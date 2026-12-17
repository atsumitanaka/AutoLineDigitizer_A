"""Per-user private-GitHub mirror of FigHarvest session caches.

Design note — local session_cache (`~/Documents/FigHarvest/session_cache/
<user>/<pdf_hash>.json`) is the source of truth. This module just mirrors
the same state into a private GitHub repo so the curator can:

- reopen a paper from a different machine,
- audit what was captured per paper over time (commit history = log),
- share work with a teammate by granting them the same repo.

Layout under the repo (kept under `user/` so FigHarvest source code and
curator data stay in cleanly separated subtrees, enabling a single repo
like `starrydata/FigHarvest` to host both):
    user/
      <session_user>/
        <doi_or_hash>/
          kmds.json          KMDS extraction (pretty-printed)
          pulled_data.csv    wpd-auto pulled plot data (if any)
          session.json       lbl_overrides, pids, multi_sel, fig_tag_map,
                             provider/model used, timestamps
          meta.json          doi, title, pdf_hash, pdf_name, last_updated

Secrets:
- `github_pat` is held only in `st.session_state["_github_pat"]`. Never
  written to disk, never logged. `_push_file` sends it only in the
  Authorization header.
- The target repo should be private; this module will happily push to
  any repo it has write access to — enforcement is the curator's
  responsibility (private is the sensible default; the repo name itself
  is non-sensitive and shown in the sidebar).
"""
from __future__ import annotations

import base64
import json
import re
import time
from typing import Any

import requests

_API = "https://api.github.com"
_UA = "FigHarvest/0.1 (github-sync)"


def _slugify_paper_key(doi: str | None, pdf_hash: str) -> str:
    """Return a GitHub-path-safe folder name for one paper.

    Prefers the DOI (`10.1016/j.jmst.2026.07.117` → `10.1016_j.jmst.2026.07.117`)
    because it's human-recognizable; falls back to the sha256-16 PDF
    hash when no DOI is known yet (early uploads before KMDS runs).
    """
    if doi and str(doi).strip():
        s = str(doi).strip()
        # GitHub rejects '/' in path segments; '_' is the de-facto DOI
        # filename convention (Nature/Elsevier downloads use this).
        s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
        return s or (pdf_hash or "unknown")
    return pdf_hash or "unknown"


def _parse_repo(repo: str) -> tuple[str, str] | None:
    """`owner/name` → (owner, name). Accepts a full GitHub URL too."""
    if not repo:
        return None
    s = str(repo).strip()
    s = re.sub(r"^https?://github\.com/", "", s)
    s = s.strip("/")
    parts = s.split("/")
    if len(parts) < 2:
        return None
    return parts[0], parts[1]


def _push_file(repo: str, pat: str, path: str, content_bytes: bytes,
                message: str, branch: str = "main") -> dict:
    """Create or update a single file in the repo.

    GitHub's Contents API requires the current blob SHA when updating,
    so we fetch it first; ignore 404 (first write) and let 409/422
    bubble up as errors in the returned dict.
    """
    parsed = _parse_repo(repo)
    if parsed is None:
        return {"status": "error", "reason": "repo 形式が owner/name でない"}
    owner, name = parsed
    url = f"{_API}/repos/{owner}/{name}/contents/{path}"
    headers = {
        "Authorization": f"token {pat}",
        "Accept": "application/vnd.github+json",
        "User-Agent": _UA,
    }
    sha = None
    try:
        r = requests.get(url, headers=headers,
                         params={"ref": branch}, timeout=15)
        if r.status_code == 200:
            sha = r.json().get("sha")
        elif r.status_code not in (404,):
            return {"status": "error",
                    "reason": f"GET contents HTTP {r.status_code}: "
                              f"{r.text[:200]}"}
    except requests.RequestException as e:
        return {"status": "error",
                "reason": f"GET contents 失敗: {type(e).__name__}"}
    body: dict[str, Any] = {
        "message": message,
        "content": base64.b64encode(content_bytes).decode("ascii"),
        "branch": branch,
    }
    if sha:
        body["sha"] = sha
    try:
        r = requests.put(url, headers=headers, json=body, timeout=30)
    except requests.RequestException as e:
        return {"status": "error",
                "reason": f"PUT 失敗: {type(e).__name__}"}
    if r.status_code in (200, 201):
        return {"status": "ok",
                "commit": (r.json().get("commit") or {}).get("sha")}
    return {"status": "error",
            "reason": f"PUT HTTP {r.status_code}: {r.text[:200]}"}


def sync_paper(repo: str, pat: str, user: str, doi: str | None,
                pdf_hash: str, files: dict[str, bytes]) -> dict:
    """Upload every (filename -> bytes) in `files` under `<user>/<key>/`.

    Returns {"status":"ok"|"partial"|"error", "results": {name: {...}}}.
    One failure doesn't abort the rest — curators would rather have 3 of
    4 files synced than lose everything because pulled_data.csv was
    temporarily too large.
    """
    key = _slugify_paper_key(doi, pdf_hash)
    results = {}
    had_err = False
    for name, content in files.items():
        if not isinstance(content, (bytes, bytearray)):
            results[name] = {"status": "error",
                              "reason": "bytes でない"}
            had_err = True
            continue
        # Keep every curator-pushed artefact under `user/` so a repo
        # that also hosts source code (e.g. starrydata/FigHarvest)
        # doesn't get the two subtrees entangled.
        path = f"user/{user}/{key}/{name}"
        msg = f"figharvest: update {name} for {key} ({user})"
        res = _push_file(repo, pat, path, bytes(content), msg)
        results[name] = res
        if res["status"] != "ok":
            had_err = True
        # Light throttle between files so GitHub's secondary rate limit
        # isn't tripped when 4 files land in quick succession.
        time.sleep(0.25)
    return {
        "status": ("partial" if had_err and any(
            r.get("status") == "ok" for r in results.values())
                    else ("error" if had_err else "ok")),
        "results": results,
        "path_prefix": f"user/{user}/{key}/",
    }


def test_access(repo: str, pat: str) -> dict:
    """Quick sanity check — GET /repos/{owner}/{name} to confirm the PAT
    can see the repo. Returns {"status":"ok","private":bool,...} on 200,
    else {"status":"error","reason":...}."""
    parsed = _parse_repo(repo)
    if parsed is None:
        return {"status": "error", "reason": "repo 形式が owner/name でない"}
    owner, name = parsed
    try:
        r = requests.get(
            f"{_API}/repos/{owner}/{name}",
            headers={
                "Authorization": f"token {pat}",
                "Accept": "application/vnd.github+json",
                "User-Agent": _UA,
            },
            timeout=10,
        )
    except requests.RequestException as e:
        return {"status": "error",
                "reason": f"接続失敗: {type(e).__name__}"}
    if r.status_code == 200:
        j = r.json()
        return {"status": "ok",
                "private": j.get("private"),
                "default_branch": j.get("default_branch"),
                "full_name": j.get("full_name")}
    if r.status_code == 404:
        return {"status": "error",
                "reason": "404: repo が無いか PAT に権限なし"}
    if r.status_code == 401:
        return {"status": "error", "reason": "401: PAT が無効"}
    return {"status": "error",
            "reason": f"HTTP {r.status_code}: {r.text[:200]}"}
