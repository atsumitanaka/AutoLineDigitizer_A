"""CrossRef / DOI license helpers shared by src/app.py and src/pages/.

Kept outside app.py so Streamlit multi-page sub-pages can import the same
`_crossref_license` and get the same classification + cache contract as the
main AI extraction gate.
"""
from __future__ import annotations

import re

import requests
import streamlit as st

_UA = ("FigHarvest/0.1 (+https://github.com/starrydata/FigHarvest; "
        "mailto:atsumitanaka@nims.go.jp)")


def _extract_doi_from_text(s: str) -> str:
    """Pull the first DOI-looking token out of a filename / arbitrary string.

    Tolerates the common publisher conventions where '/' in the DOI becomes
    '_' or '-' in the saved filename (e.g. '10.1038_s41467-026-69799-x.pdf').
    Returns "" when no DOI shape is found; the caller can fall back to the
    user's manual entry.
    """
    if not s:
        return ""
    base = s.rsplit(".", 1)[0] if "." in s else s
    m = re.search(r"10\.\d{4,9}[/_][^\s/]+", base)
    if not m:
        return ""
    raw = m.group(0)
    if "/" not in raw:
        reg, _, rest = raw.partition("_")
        if rest:
            raw = f"{reg}/{rest}"
    return raw


@st.cache_data(ttl=86400, show_spinner=False)
def _crossref_license(doi: str) -> dict:
    """Resolve a DOI → license info via CrossRef's public /works endpoint.

    Returns a dict with:
      status: "cc_by"          — CC BY (any version) → safe + attribution only
              "cc0"            — CC0 / Public Domain, fully permissive
              "oa_other"       — CC BY-SA / BY-ND, OA but not fully permissive
              "oa_restricted"  — CC BY-NC*, non-commercial only
              "elsevier_tdm"   — Elsevier TDM license, publisher-specific terms
              "closed"         — publisher default/closed license URL
              "unknown"        — CrossRef returned no license entries
              "error"          — HTTP / network problem
      license_url:  the chosen license URL (or None)
      license_version:  e.g. "4.0" when the URL is .../licenses/by/4.0
      content_version: "vor" / "am" / "tdm" when CrossRef reports it
      publisher, title:  from CrossRef metadata
      raw_licenses: full list of license entries CrossRef returned
      reason:       short human-readable note (always set)

    Cached 24h per DOI so re-running the UI doesn't hammer CrossRef.
    """
    if not doi or not doi.strip():
        return {"status": "unknown", "reason": "DOI 未指定"}
    doi = doi.strip()
    try:
        r = requests.get(f"https://api.crossref.org/works/{doi}",
                          headers={"User-Agent": _UA}, timeout=10)
    except requests.RequestException as e:
        return {"status": "error",
                "reason": f"CrossRef 接続失敗: {type(e).__name__}"}
    if r.status_code == 404:
        return {"status": "unknown", "reason": "CrossRef に DOI 無し"}
    if r.status_code != 200:
        return {"status": "error",
                "reason": f"CrossRef HTTP {r.status_code}"}
    msg = (r.json() or {}).get("message", {})
    licenses = msg.get("license") or []
    publisher = msg.get("publisher") or ""
    title = (msg.get("title") or [""])[0]
    base = {
        "license_url": None, "license_version": None,
        "content_version": None,
        "publisher": publisher, "title": title,
        "raw_licenses": licenses,
    }
    if not licenses:
        return {**base, "status": "unknown",
                "reason": "CrossRef に license 情報が無い"}

    def _score(url: str) -> int:
        u = url.lower()
        if "publicdomain" in u or "/by/" in u or "/zero/" in u:
            return 0
        if "/by-sa" in u or "/by-nd" in u:
            return 1
        if "/by-nc" in u:
            return 2
        if "tdmrep-license" in u or "elsevier.com" in u:
            return 3
        return 4

    chosen = min(licenses, key=lambda lic: _score(lic.get("URL", "")))
    chosen_url = chosen.get("URL", "") or ""
    base["license_url"] = chosen_url
    base["content_version"] = chosen.get("content-version")
    # Pull version string like "4.0" from .../licenses/by/4.0/ or .../4.0
    ver_m = re.search(r"/(\d\.\d)(?:/|$)", chosen_url)
    if ver_m:
        base["license_version"] = ver_m.group(1)

    u = chosen_url.lower()
    if "creativecommons.org/publicdomain" in u or "/zero/" in u:
        return {**base, "status": "cc0", "reason": "Public Domain / CC0"}
    if "creativecommons.org/licenses/by/" in u:
        ver = base["license_version"] or "?"
        return {**base, "status": "cc_by", "reason": f"CC BY {ver}"}
    if "/by-sa" in u:
        return {**base, "status": "oa_other",
                "reason": "CC BY-SA (share-alike)"}
    if "/by-nd" in u:
        return {**base, "status": "oa_other",
                "reason": "CC BY-ND (no derivatives)"}
    if "creativecommons.org/licenses/by-nc" in u:
        return {**base, "status": "oa_restricted",
                "reason": "CC BY-NC (非商用のみ)"}
    if "tdmrep-license" in u or "elsevier.com" in u:
        return {**base, "status": "elsevier_tdm",
                "reason": "Elsevier TDM license (publisher 独自)"}
    if ("springer.com" in u or "wiley.com" in u
            or "aps.org" in u or "acs.org" in u or "aip.org" in u):
        return {**base, "status": "closed",
                "reason": f"商用出版社の terms URL: {chosen_url}"}
    return {**base, "status": "unknown",
            "reason": f"license URL が未分類: {chosen_url}"}


# Compatibility alias: the app.py version returned "oa_free" for both CC BY
# and CC0; expose a status set here that callers can map themselves.
OA_FREE_STATUSES = frozenset({"cc_by", "cc0"})


@st.cache_data(ttl=86400, show_spinner=False)
def _unpaywall_oa_pdf(doi: str) -> dict:
    """Return the best Unpaywall OA location for `doi`.

    Shape: {"url_for_pdf", "landing_url", "license", "version",
             "host_type", "is_oa", "reason"}.
    All keys always present; values may be None when Unpaywall has nothing.
    Cached 24h per DOI.
    """
    if not doi or not doi.strip():
        return {"url_for_pdf": None, "landing_url": None,
                "license": None, "version": None, "host_type": None,
                "is_oa": False, "reason": "DOI 未指定"}
    doi = doi.strip()
    try:
        r = requests.get(
            f"https://api.unpaywall.org/v2/{doi}",
            params={"email": "atsumitanaka@nims.go.jp"},
            headers={"User-Agent": _UA},
            timeout=10,
        )
    except requests.RequestException as e:
        return {"url_for_pdf": None, "landing_url": None,
                "license": None, "version": None, "host_type": None,
                "is_oa": False,
                "reason": f"Unpaywall 接続失敗: {type(e).__name__}"}
    if r.status_code == 404:
        return {"url_for_pdf": None, "landing_url": None,
                "license": None, "version": None, "host_type": None,
                "is_oa": False, "reason": "Unpaywall に DOI 無し"}
    if r.status_code != 200:
        return {"url_for_pdf": None, "landing_url": None,
                "license": None, "version": None, "host_type": None,
                "is_oa": False,
                "reason": f"Unpaywall HTTP {r.status_code}"}
    data = r.json() or {}
    if not data.get("is_oa"):
        return {"url_for_pdf": None, "landing_url": None,
                "license": None, "version": None, "host_type": None,
                "is_oa": False, "reason": "OA でない"}
    best = data.get("best_oa_location") or {}
    return {
        "url_for_pdf": best.get("url_for_pdf"),
        "landing_url": best.get("url"),
        "license": best.get("license"),
        "version": best.get("version"),  # 'publishedVersion', 'acceptedVersion', ...
        "host_type": best.get("host_type"),  # 'publisher', 'repository'
        "is_oa": True,
        "reason": "OK",
    }


@st.cache_data(ttl=86400, show_spinner=False)
def _arxiv_search_by_title(title: str, max_results: int = 3) -> dict:
    """Search arXiv for a paper by title (OR-of-words query on `ti:`).

    arXiv's export API returns Atom XML; we parse out the handful of fields
    curators actually care about (arxiv id, title, abstract snippet, PDF
    URL, authors, year, license category when present). Returns:

      {"status": "found" | "no_match" | "error",
       "entries": [{"arxiv_id", "title", "pdf_url", "abs_url",
                     "authors", "year", "match_score", "summary"}],
       "reason": short human-readable note}

    Cached 24h per (title, max_results) so re-renders don't re-hit arXiv,
    and the caller is expected to self-throttle to ~3 req/s per arXiv's
    terms of use.
    """
    if not title or not str(title).strip():
        return {"status": "error", "entries": [],
                "reason": "title 未指定"}
    import re as _re
    import xml.etree.ElementTree as _ET
    # arXiv's ti: field needs AND/OR between tokens; quote-strip punctuation
    # that confuses the search parser (brackets, slashes, colons).
    raw = str(title).strip()
    clean = _re.sub(r"[^\w\-\s]+", " ", raw, flags=_re.UNICODE)
    tokens = [t for t in clean.split() if len(t) > 2]
    if not tokens:
        return {"status": "error", "entries": [], "reason": "token なし"}
    # Take first ~12 tokens to keep the URL short; title searches with the
    # opening words usually suffice to find the preprint if one exists.
    query = " AND ".join(f"ti:{t}" for t in tokens[:12])
    try:
        r = requests.get(
            "http://export.arxiv.org/api/query",
            params={"search_query": query, "start": 0,
                    "max_results": max_results},
            headers={"User-Agent": _UA},
            timeout=15,
        )
    except requests.RequestException as e:
        return {"status": "error", "entries": [],
                "reason": f"arXiv 接続失敗: {type(e).__name__}"}
    if r.status_code != 200:
        return {"status": "error", "entries": [],
                "reason": f"arXiv HTTP {r.status_code}"}
    try:
        root = _ET.fromstring(r.content)
    except _ET.ParseError as e:
        return {"status": "error", "entries": [],
                "reason": f"arXiv XML パース失敗: {e}"}
    ns = {"a": "http://www.w3.org/2005/Atom",
          "arxiv": "http://arxiv.org/schemas/atom"}
    entries = []
    norm_target = _re.sub(r"\s+", " ", raw.lower()).strip()

    def _title_similarity(cand: str) -> float:
        """Jaccard on lowercase word sets — cheap but beats raw equality
        for titles with minor punctuation / casing drift."""
        a = set(_re.findall(r"\w+", (cand or "").lower()))
        b = set(_re.findall(r"\w+", norm_target))
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    for e in root.findall("a:entry", ns):
        aid_full = (e.findtext("a:id", default="", namespaces=ns) or "").strip()
        aid = aid_full.rsplit("/", 1)[-1] if "/" in aid_full else aid_full
        ctitle = _re.sub(r"\s+", " ",
                          (e.findtext("a:title", default="",
                                       namespaces=ns) or "")).strip()
        summary = _re.sub(r"\s+", " ",
                           (e.findtext("a:summary", default="",
                                        namespaces=ns) or "")).strip()
        published = (e.findtext("a:published", default="",
                                 namespaces=ns) or "")[:4]
        authors = [a.findtext("a:name", default="", namespaces=ns)
                   for a in e.findall("a:author", ns)]
        pdf_url = ""
        abs_url = aid_full or ""
        for link in e.findall("a:link", ns):
            if link.attrib.get("title") == "pdf":
                pdf_url = link.attrib.get("href", "")
            elif link.attrib.get("rel") == "alternate":
                abs_url = link.attrib.get("href", abs_url)
        entries.append({
            "arxiv_id": aid,
            "title": ctitle,
            "pdf_url": pdf_url,
            "abs_url": abs_url,
            "authors": [a for a in authors if a],
            "year": published,
            "match_score": round(_title_similarity(ctitle), 3),
            "summary": summary[:400],
        })
    entries.sort(key=lambda d: d.get("match_score", 0.0), reverse=True)
    if not entries:
        return {"status": "no_match", "entries": [],
                "reason": "arXiv ヒット 0 件"}
    return {"status": "found", "entries": entries,
            "reason": f"{len(entries)} 件ヒット"}


# Browser-like UA — several publishers (ScienceDirect, APS, Springer) return
# 403 to anything that looks like a script even when the paper is OA. Our
# polite academic UA is only used for metadata APIs (CrossRef, Unpaywall).
_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)


def _download_pdf_bytes(url: str, timeout: int = 60,
                         referer: str = "") -> tuple:
    """Fetch a URL expecting a PDF. Returns (bytes, filename, error).

    Tries the browser UA first because several publisher sites 403 non-
    browser clients even for OA papers. Falls back to the polite UA if
    the browser UA is also rejected (very rare). Sets Referer when the
    caller passes the landing page URL — ScienceDirect in particular
    requires it to accept the /science/article/pii/.../pdf endpoint.

    Not cached — PDFs can be big and we don't want to pin them in
    Streamlit's in-memory cache forever. The caller stores them in
    session_state after a successful download.
    """
    headers = {
        "User-Agent": _BROWSER_UA,
        "Accept": "application/pdf,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,ja;q=0.8",
    }
    if referer:
        headers["Referer"] = referer
    try:
        r = requests.get(url, headers=headers, timeout=timeout,
                          allow_redirects=True)
    except requests.RequestException as e:
        return b"", "", f"ダウンロード失敗: {type(e).__name__}: {e}"
    if r.status_code != 200:
        # Give a hint when the publisher is a known bot-blocker.
        host = url.split("/")[2] if "//" in url else url
        hint = ""
        if "sciencedirect" in host or "elsevier" in host:
            hint = (" — ScienceDirect は NIMS 認証 or VPN 経由でないと "
                    "/pdf エンドポイントを拒否します。手動 DL が確実。")
        elif "aps.org" in host or "wiley.com" in host or "springer" in host:
            hint = (f" — {host} は subscription/認証が必要な可能性あり。")
        return b"", "", f"HTTP {r.status_code}: {url}{hint}"
    body = r.content
    # Guess filename from URL or Content-Disposition
    cd = r.headers.get("Content-Disposition", "")
    fname = ""
    if "filename=" in cd:
        fname = cd.split("filename=", 1)[1].strip('"; ').strip()
    if not fname:
        from urllib.parse import urlparse
        fname = urlparse(url).path.rsplit("/", 1)[-1] or "paper.pdf"
    if not fname.lower().endswith(".pdf"):
        fname += ".pdf"
    # Sanity-check that it's actually a PDF (first 4 bytes = %PDF). Some
    # publishers answer 200 with a login-wall HTML.
    if not body[:4] == b"%PDF":
        ct = r.headers.get("Content-Type", "")
        preview = body[:120].decode("utf-8", errors="replace")
        return b"", "", (f"PDF ではないレスポンス (Content-Type: {ct}, "
                         f"先頭: {preview!r})")
    return body, fname, ""
