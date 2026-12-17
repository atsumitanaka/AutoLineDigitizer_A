"""Scopus category filter — Streamlit app that classifies Scopus CSV exports."""
from __future__ import annotations

import io
import re

import pandas as pd
import streamlit as st

DEFAULT_COMP_PATTERNS = [
    r"\bDFT\b",
    r"density[- ]functional",
    r"first[- ]principles?",
    r"ab[- ]initio",
    r"\bVASP\b", r"Quantum ESPRESSO", r"WIEN2k", r"CASTEP",
    r"\bLAMMPS\b", r"GROMACS",
    r"molecular[- ]dynamics",
    r"Monte[- ]Carlo",
    r"phase[- ]field",
    r"\bCALPHAD\b",
    r"machine[- ]learning[- ]potential",
    r"neural[- ]network[- ]potential",
    r"tight[- ]binding",
    r"Hartree[- ]Fock",
    r"Boltzmann[- ]transport",
    r"cluster[- ]expansion",
    r"\bDMFT\b", r"\bDFPT\b",
    r"\bGGA\b", r"\bPBE\b", r"\bLDA\b", r"\bHSE\b", r"\bPBEsol\b",
    r"\bsimulat(ion|ed|ing)\b",
    r"\bcomputation(al|ally)\b",
    r"theoretical(ly)?[- ](predict|calculat|investigat|stud)",
    r"\bfinite[- ]element\b",
    r"\bNEB\b", r"nudged[- ]elastic[- ]band",
    r"\bQMC\b", r"quantum[- ]Monte[- ]Carlo",
]

DEFAULT_EXP_PATTERNS = [
    r"synthesi[sz]ed", r"synthesi[sz]ing", r"\bsynthesis\b",
    r"\bprepared\b", r"fabricat", r"\bgrown\b",
    r"\bmeasured\b", r"measurement",
    r"\bXRD\b", r"X[- ]ray[- ]diffraction",
    r"\bTEM\b", r"\bSEM\b", r"\bSTEM\b", r"\bHRTEM\b", r"\bAFM\b",
    r"\bRaman\b", r"\bFTIR\b", r"\bXPS\b", r"\bEDS\b", r"\bEDX\b", r"\bEELS\b",
    r"\bDSC\b", r"\bTGA\b", r"\bDTA\b",
    r"anneal",
    r"\bsinter",
    r"arc[- ]melt",
    r"melt[- ]spinning",
    r"spark[- ]plasma[- ]sintering", r"\bSPS\b",
    r"hot[- ]press",
    r"ball[- ]mill",
    r"Bridgman", r"Czochralski", r"zone[- ]melt",
    r"single[- ]crystal[- ]growth",
    r"chemical[- ]vapor[- ]deposition", r"\bCVD\b",
    r"physical[- ]vapor[- ]deposition", r"\bPVD\b",
    r"\bsputtering\b",
    r"\bexperimentally\b", r"\bexperiment(s|al)\b",
    r"characteri[sz]ed", r"characteri[sz]ation",
    r"Hall[- ](effect|measurement|coefficient)",
    r"Seebeck[- ]coefficient",
    r"\bresistivity[- ]measurement",
    r"as[- ]cast", r"as[- ]sintered", r"as[- ]deposited",
]


def _find_col(columns: list[str], candidates: list[str]) -> str | None:
    low = {c.strip().lower(): c for c in columns}
    for name in candidates:
        if name.lower() in low:
            return low[name.lower()]
    return None


def _count_hits(text: str, patterns: tuple[str, ...]) -> tuple[int, list[str]]:
    total = 0
    matched: list[str] = []
    for p in patterns:
        hits = re.findall(p, text, re.IGNORECASE)
        if hits:
            total += len(hits)
            matched.append(p)
    return total, matched


def _classify(exp_n: int, comp_n: int) -> str:
    if exp_n == 0 and comp_n == 0:
        return "unclear"
    if comp_n == 0:
        return "experimental"
    if exp_n == 0:
        return "computational"
    ratio = comp_n / (exp_n + comp_n)
    if ratio >= 0.7:
        return "computational"
    if ratio <= 0.3:
        return "experimental"
    return "mixed"


@st.cache_data(show_spinner="Classifying…")
def classify_csv(
    file_bytes: bytes,
    comp_patterns: tuple[str, ...],
    exp_patterns: tuple[str, ...],
) -> tuple[pd.DataFrame, str | None]:
    df = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    cols = list(df.columns)
    abs_col = _find_col(cols, ["Abstract"])
    if abs_col is None:
        return df, "Abstract column not found. Re-export from Scopus with the Abstract column included."
    title_col = _find_col(cols, ["Title"])
    akw_col = _find_col(cols, ["Author Keywords"])
    ikw_col = _find_col(cols, ["Index Keywords"])

    cats: list[str] = []
    exp_hits: list[int] = []
    comp_hits: list[int] = []
    comp_matched: list[str] = []
    for _, row in df.iterrows():
        parts = [
            row.get(title_col, "") if title_col else "",
            row.get(abs_col, ""),
            row.get(akw_col, "") if akw_col else "",
            row.get(ikw_col, "") if ikw_col else "",
        ]
        text = " ".join(p for p in parts if isinstance(p, str) and p)
        exp_n, _m = _count_hits(text, exp_patterns)
        comp_n, cm = _count_hits(text, comp_patterns)
        cats.append(_classify(exp_n, comp_n))
        exp_hits.append(exp_n)
        comp_hits.append(comp_n)
        comp_matched.append("; ".join(cm))

    df["category"] = cats
    df["exp_hits"] = exp_hits
    df["comp_hits"] = comp_hits
    df["comp_matched"] = comp_matched
    return df, None


def _init_state() -> None:
    if "comp_patterns_text" not in st.session_state:
        st.session_state.comp_patterns_text = "\n".join(DEFAULT_COMP_PATTERNS)
    if "exp_patterns_text" not in st.session_state:
        st.session_state.exp_patterns_text = "\n".join(DEFAULT_EXP_PATTERNS)


def _patterns_from_text(text: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#"))


# Guarded because this file runs both standalone (streamlit run Scopus_Filter.py)
# and as a sub-page of FigHarvest.py, where set_page_config was already called.
try:
    st.set_page_config(
        page_title="Scopus category filter",
        page_icon=":material/filter_alt:",
        layout="wide",
    )
except st.errors.StreamlitAPIException:
    pass
_init_state()

st.title(":material/filter_alt: Scopus category filter")
st.caption("Classify Scopus CSV exports into experimental, computational, mixed, or unclear.")

with st.sidebar:
    st.header("Keywords")
    st.caption("One pattern per line (Python regex); `#` for comments.")
    with st.expander("Computational keywords", expanded=False):
        st.text_area(
            "Computational",
            key="comp_patterns_text",
            height=300,
            label_visibility="collapsed",
        )
    with st.expander("Experimental keywords", expanded=False):
        st.text_area(
            "Experimental",
            key="exp_patterns_text",
            height=300,
            label_visibility="collapsed",
        )
    if st.button(":material/restart_alt: Reset to defaults", use_container_width=True):
        st.session_state.comp_patterns_text = "\n".join(DEFAULT_COMP_PATTERNS)
        st.session_state.exp_patterns_text = "\n".join(DEFAULT_EXP_PATTERNS)
        st.rerun()

uploaded = st.file_uploader(
    "Drop a Scopus CSV",
    type=["csv"],
    help="A Scopus export (Export > CSV) that includes the Abstract column.",
)

if uploaded is None:
    st.info(
        "Export from Scopus via **Export > CSV** with **Abstract & keywords** included, then upload the file here.",
        icon=":material/upload_file:",
    )
    st.stop()

comp_patterns = _patterns_from_text(st.session_state.comp_patterns_text)
exp_patterns = _patterns_from_text(st.session_state.exp_patterns_text)

df, error = classify_csv(uploaded.getvalue(), comp_patterns, exp_patterns)
if error:
    st.error(error, icon=":material/error:")
    st.stop()

total = len(df)
counts = df["category"].value_counts().to_dict()

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("total", total)
m2.metric(":material/science: experimental", int(counts.get("experimental", 0)))
m3.metric(":material/sync_alt: mixed", int(counts.get("mixed", 0)))
m4.metric(":material/calculate: computational", int(counts.get("computational", 0)))
m5.metric(":material/help: unclear", int(counts.get("unclear", 0)))

st.divider()

categories = st.pills(
    "Categories to show",
    ["experimental", "mixed", "computational", "unclear"],
    selection_mode="multi",
    default=["experimental", "mixed"],
)
filtered = df[df["category"].isin(categories)] if categories else df.iloc[0:0]

# ── CrossRef license filter ─────────────────────────────────────────
# Pull each row's DOI through license_utils._crossref_license (24h cached)
# so the user can restrict the display to Open Access papers — the common
# case is "CC BY 4.0 only" for downstream use in a commercial LLM pipeline.
st.divider()
st.subheader(":material/verified: ライセンスでさらに絞る")
st.caption(
    "CrossRef API で各論文のライセンスを取得し、Open Access / CC BY 4.0 "
    "等で絞り込みます。初回は 1 論文あたり約 0.3 秒かかります "
    "(その後は 24 時間キャッシュ)。"
)

if "DOI" not in filtered.columns:
    st.info("Scopus CSV に **DOI** 列がありません。CrossRef 問い合わせはスキップ。")
else:
    _lic_col1, _lic_col2 = st.columns([1, 3])
    with _lic_col1:
        _fetch_lic = st.button(
            ":material/download: ライセンス情報取得",
            type="primary",
            use_container_width=True,
            help="フィルタ済みの全論文 (DOI 持ち) について CrossRef を問い合わせます。",
        )
    with _lic_col2:
        st.caption(
            f"対象: **{filtered['DOI'].notna().sum()}** 論文 "
            f"(フィルタ後, DOI 無しは除外)"
        )

    if _fetch_lic:
        # Lazy import so the page loads fast when the user doesn't click.
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        from license_utils import _crossref_license as _lic_fn
        dois = [d for d in filtered["DOI"].astype(str).tolist() if d and d != "nan"]
        prog = st.progress(0.0, text=f"CrossRef 問い合わせ中 (0/{len(dois)})…")
        results = {}
        for i, d in enumerate(dois, 1):
            results[d] = _lic_fn(d.strip())
            prog.progress(i / len(dois),
                           text=f"CrossRef 問い合わせ中 ({i}/{len(dois)})…")
        prog.empty()
        st.session_state["_scopus_license_results"] = results
        st.success(f"✅ {len(results)} 論文のライセンス情報を取得")

    _lic_results = st.session_state.get("_scopus_license_results", {})
    if _lic_results:
        # Tag each row with its license status / human-readable reason.
        def _lic_status(doi):
            info = _lic_results.get(str(doi).strip() if doi else "")
            return info["status"] if info else None

        def _lic_reason(doi):
            info = _lic_results.get(str(doi).strip() if doi else "")
            return info.get("reason", "") if info else ""

        def _lic_version(doi):
            info = _lic_results.get(str(doi).strip() if doi else "")
            return (info.get("license_version") or "") if info else ""

        filtered = filtered.copy()
        filtered["license_status"] = filtered["DOI"].apply(_lic_status)
        filtered["license"] = filtered["DOI"].apply(_lic_reason)
        filtered["license_ver"] = filtered["DOI"].apply(_lic_version)

        # Summary metrics
        _lic_counts = filtered["license_status"].value_counts(dropna=False).to_dict()
        lm1, lm2, lm3, lm4, lm5, lm6 = st.columns(6)
        lm1.metric("CC BY", int(_lic_counts.get("cc_by", 0)))
        lm2.metric("CC0", int(_lic_counts.get("cc0", 0)))
        lm3.metric("CC BY-NC*", int(_lic_counts.get("oa_restricted", 0)))
        lm4.metric("CC BY-SA/ND", int(_lic_counts.get("oa_other", 0)))
        lm5.metric("Elsevier TDM", int(_lic_counts.get("elsevier_tdm", 0)))
        lm6.metric("Closed/他", int(_lic_counts.get("closed", 0))
                   + int(_lic_counts.get("unknown", 0))
                   + int(_lic_counts.get("error", 0))
                   + int(_lic_counts.get(None, 0)))

        _lic_opts = st.pills(
            "License を絞る",
            ["CC BY", "CC0 / Public Domain",
             "CC BY-SA/ND", "CC BY-NC*", "Elsevier TDM", "closed/unknown"],
            selection_mode="multi",
            default=["CC BY", "CC0 / Public Domain"],
            help="CC BY は 2.0/3.0/4.0 全バージョンを含む (core permissions は同じ)。",
        )
        if _lic_opts:
            _mask = pd.Series(False, index=filtered.index)
            if "CC BY" in _lic_opts:
                _mask |= (filtered["license_status"] == "cc_by")
            if "CC0 / Public Domain" in _lic_opts:
                _mask |= (filtered["license_status"] == "cc0")
            if "CC BY-SA/ND" in _lic_opts:
                _mask |= (filtered["license_status"] == "oa_other")
            if "CC BY-NC*" in _lic_opts:
                _mask |= (filtered["license_status"] == "oa_restricted")
            if "Elsevier TDM" in _lic_opts:
                _mask |= (filtered["license_status"] == "elsevier_tdm")
            if "closed/unknown" in _lic_opts:
                _mask |= filtered["license_status"].isin(
                    ["closed", "unknown", "error"]) | filtered["license_status"].isna()
            # Keep a snapshot of the rows the license pills kicked out so
            # the arXiv lookup below can offer a preprint route for them
            # (same work, different venue, Green OA copy).
            _excluded = filtered[~_mask].copy()
            filtered = filtered[_mask]
        else:
            _excluded = filtered.copy()
            filtered = filtered.iloc[0:0]
        st.session_state["_scopus_license_excluded"] = _excluded

st.write(f"Showing **{len(filtered)}** of **{total}** papers")

preferred_order = [
    "category", "license", "license_ver", "comp_hits", "exp_hits", "comp_matched",
    "Title", "Year", "Source title", "Authors", "DOI", "Abstract",
    "Author Keywords", "Index Keywords",
]
ordered_cols = [c for c in preferred_order if c in filtered.columns]
ordered_cols += [c for c in filtered.columns if c not in ordered_cols
                  and c != "license_status"]  # internal, don't display

column_config: dict[str, object] = {
    "category": st.column_config.TextColumn("category", width="small"),
    "license": st.column_config.TextColumn("license", width="small"),
    "license_ver": st.column_config.TextColumn("ver", width="small"),
    "comp_hits": st.column_config.NumberColumn("comp", width="small"),
    "exp_hits": st.column_config.NumberColumn("exp", width="small"),
    "comp_matched": st.column_config.TextColumn("matched patterns", width="medium"),
    "Title": st.column_config.TextColumn("Title", width="large"),
    "Abstract": st.column_config.TextColumn("Abstract", width="large"),
}
if "DOI" in filtered.columns:
    column_config["DOI"] = st.column_config.LinkColumn(
        "DOI",
        display_text=r"https?://(?:dx\.)?doi\.org/(.+)",
        help="Opens doi.org in a new tab",
    )
    display_df = filtered.copy()
    display_df["DOI"] = display_df["DOI"].apply(
        lambda v: f"https://doi.org/{v}" if v and not v.startswith("http") else v
    )
else:
    display_df = filtered

st.dataframe(
    display_df[ordered_cols],
    use_container_width=True,
    height=600,
    hide_index=True,
    column_config=column_config,
)

# ── arXiv fallback for license-excluded papers ───────────────────────
# Papers kicked out by the license pills (CC BY-NC*, closed, …) may
# still have an openly licensed preprint on arXiv. This block searches
# arXiv by title so the curator can grab the Green OA copy before giving
# up on the paper. Only visible when there's something to look up.
_excluded_df = st.session_state.get("_scopus_license_excluded")
if _excluded_df is not None and len(_excluded_df) > 0 \
        and "Title" in _excluded_df.columns:
    st.divider()
    st.subheader(
        f":material/search: License で外れた {len(_excluded_df)} 論文を "
        "arXiv で同タイトル検索"
    )
    st.caption(
        "Closed / CC BY-NC* などで除外された論文も、著者が同じ原稿を "
        "arXiv に Green OA として置いているケースが多いです。タイトルで "
        "arXiv を検索し、プレプリントが見つかったものは PDF/abs リンクを "
        "表示します (結果は 24h キャッシュ、arXiv terms に従い 1 件 3 秒 "
        "のスロットルを入れています)。"
    )

    _ax_c1, _ax_c2, _ax_c3 = st.columns([1, 1, 3])
    with _ax_c1:
        _ax_max_n = st.number_input(
            "最大検索件数",
            min_value=1,
            max_value=int(min(100, len(_excluded_df))),
            value=int(min(20, len(_excluded_df))),
            step=1,
            key="_scopus_arxiv_max_n",
            help="arXiv リクエスト回数の上限 (3 秒間隔で回すため N 件 ≒ 3N 秒)",
        )
    with _ax_c2:
        _ax_min_score = st.slider(
            "ヒット最低一致度",
            min_value=0.0, max_value=1.0, value=0.5, step=0.05,
            key="_scopus_arxiv_min_score",
            help="Jaccard (タイトル単語集合) で絞込み。別論文の混入を抑える。",
        )
    with _ax_c3:
        _ax_fetch = st.button(
            ":material/download: arXiv タイトル検索を実行",
            use_container_width=True,
            type="secondary",
        )

    if _ax_fetch:
        import sys, os, time
        sys.path.insert(0, os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        from license_utils import _arxiv_search_by_title
        _targets = _excluded_df.head(int(_ax_max_n)).copy()
        _results = {}
        prog = st.progress(0.0,
                           text=f"arXiv 検索中 (0/{len(_targets)})…")
        for i, (_, row) in enumerate(_targets.iterrows(), 1):
            title = str(row.get("Title", "") or "").strip()
            if not title:
                continue
            _results[title] = _arxiv_search_by_title(title)
            prog.progress(i / len(_targets),
                          text=f"arXiv 検索中 ({i}/{len(_targets)})…")
            # arXiv terms: no more than ~1 req / 3s per client.
            if i < len(_targets):
                time.sleep(3.0)
        prog.empty()
        st.session_state["_scopus_arxiv_results"] = _results
        st.success(f"✅ {len(_results)} タイトルの arXiv 検索完了")

    _ax_results = st.session_state.get("_scopus_arxiv_results", {})
    if _ax_results:
        import pandas as _pdax
        rows_ax = []
        for title, info in _ax_results.items():
            if (info or {}).get("status") != "found":
                rows_ax.append({
                    "Scopus Title": title[:120],
                    "arXiv status": (info or {}).get("status", "error"),
                    "arXiv title": "",
                    "match": 0.0,
                    "arxiv_id": "",
                    "year": "",
                    "abs": "",
                    "pdf": "",
                })
                continue
            best = None
            for e in info.get("entries", []):
                if (e.get("match_score") or 0.0) >= float(_ax_min_score):
                    best = e
                    break
            if best is None:
                rows_ax.append({
                    "Scopus Title": title[:120],
                    "arXiv status": "below_threshold",
                    "arXiv title": info["entries"][0].get("title", "")[:120]
                                  if info.get("entries") else "",
                    "match": (info["entries"][0].get("match_score", 0.0)
                              if info.get("entries") else 0.0),
                    "arxiv_id": (info["entries"][0].get("arxiv_id", "")
                                 if info.get("entries") else ""),
                    "year": (info["entries"][0].get("year", "")
                             if info.get("entries") else ""),
                    "abs": (info["entries"][0].get("abs_url", "")
                            if info.get("entries") else ""),
                    "pdf": (info["entries"][0].get("pdf_url", "")
                            if info.get("entries") else ""),
                })
                continue
            rows_ax.append({
                "Scopus Title": title[:120],
                "arXiv status": "match",
                "arXiv title": best.get("title", "")[:120],
                "match": best.get("match_score", 0.0),
                "arxiv_id": best.get("arxiv_id", ""),
                "year": best.get("year", ""),
                "abs": best.get("abs_url", ""),
                "pdf": best.get("pdf_url", ""),
            })
        df_ax = _pdax.DataFrame(rows_ax)
        n_match = int((df_ax["arXiv status"] == "match").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("マッチ", n_match)
        m2.metric("閾値未満", int((df_ax["arXiv status"] == "below_threshold").sum()))
        m3.metric("ヒット無し",
                   int(df_ax["arXiv status"].isin(
                       ["no_match", "error"]).sum()))
        st.dataframe(
            df_ax,
            use_container_width=True,
            height=min(500, 60 + 35 * len(df_ax)),
            hide_index=True,
            column_config={
                "Scopus Title": st.column_config.TextColumn(
                    "Scopus Title", width="large"),
                "arXiv title": st.column_config.TextColumn(
                    "arXiv title", width="large"),
                "match": st.column_config.NumberColumn(
                    "一致度", format="%.2f", width="small"),
                "abs": st.column_config.LinkColumn(
                    "abs", display_text="abs", width="small"),
                "pdf": st.column_config.LinkColumn(
                    "pdf", display_text="pdf", width="small"),
            },
        )
        st.download_button(
            ":material/download: arXiv ヒット CSV",
            data=df_ax.to_csv(index=False).encode("utf-8-sig"),
            file_name="scopus_arxiv_fallback.csv",
            mime="text/csv",
        )

_dl_col, _hv_col = st.columns(2)

csv_bytes = filtered.to_csv(index=False).encode("utf-8-sig")
with _dl_col:
    st.download_button(
        ":material/download: Download filtered CSV",
        data=csv_bytes,
        file_name="scopus_classified.csv",
        mime="text/csv",
        use_container_width=True,
    )

# ── Send filtered list to FigHarvest main page ────────────────────
# Stores the current filtered rows in st.session_state so the main
# Harvest page can show "Scopus から N 論文" queue and the curator can
# process them one by one (uploading the PDF themselves, since Scopus
# doesn't include full-text).
with _hv_col:
    _hv_disabled = ("DOI" not in filtered.columns
                    or filtered["DOI"].notna().sum() == 0)
    if st.button(
        f":material/local_florist: この {len(filtered)} 論文を FigHarvest に送る",
        type="primary",
        use_container_width=True,
        disabled=_hv_disabled,
        help="フィルタ後の論文リストを Harvest メインページのキューに追加。"
             "各論文は Claude + KMDS タブで DOI プリセット状態になり、"
             "PDF をアップロードするだけで抽出開始できます。",
    ):
        queue = []
        for _, row in filtered.iterrows():
            _doi = str(row.get("DOI", "") or "").strip()
            if not _doi or _doi.lower() == "nan":
                continue
            queue.append({
                "doi": _doi,
                "title": str(row.get("Title", "") or "")[:200],
                "year": row.get("Year"),
                "source": str(row.get("Source title", "") or "")[:100],
                "category": str(row.get("category", "") or ""),
                "license": str(row.get("license", "") or ""),
                "license_status": str(row.get("license_status", "") or ""),
            })
        st.session_state["_harvest_queue"] = queue
        st.success(
            f"✅ {len(queue)} 論文を FigHarvest キューに追加しました。"
            "  左サイドバーで **FigHarvest** ページに切り替えてください。"
        )
        # The FigHarvest page is a callable in the st.navigation() setup,
        # so switch_page needs the Page object (stashed in session_state by
        # the entry script), not a file path.
        _hv_page = st.session_state.get("_nav_harvest")
        if _hv_page is not None:
            try:
                st.switch_page(_hv_page)
            except Exception:
                st.info("自動でページ遷移できませんでした。"
                        "左サイドバーで **FigHarvest** を選んでください。")
        else:
            st.info("左サイドバーで **FigHarvest** を選んでください。")
