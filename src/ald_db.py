"""Local accumulator DB for ALD: papers / samples / measurements / curve_points.

Uses DuckDB (single file at ~/.ald_data.duckdb). Primary key for samples is
(paper_doi, sample_local_id) — no global IDs assigned locally; those come
from Starrydata when the record is pushed.
"""
from __future__ import annotations
import json
import os
from pathlib import Path

DB_PATH = os.path.expanduser("~/.ald_data.duckdb")

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    doi            TEXT PRIMARY KEY,
    title          TEXT,
    journal        TEXT,
    year           INTEGER,
    authors_json   TEXT,
    abstract       TEXT,
    source_json    TEXT,
    ingested_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS samples (
    paper_doi         TEXT,
    sample_local_id   TEXT,
    name              TEXT,
    mixing_type       TEXT,
    components_json   TEXT,
    process_json      TEXT,
    description       TEXT,
    PRIMARY KEY (paper_doi, sample_local_id)
);

CREATE TABLE IF NOT EXISTS measurements (
    paper_doi         TEXT,
    sample_local_id   TEXT,
    fig               INTEGER,
    page              INTEGER,
    series_label      TEXT,
    prop_x            TEXT,
    unit_x            TEXT,
    prop_y            TEXT,
    unit_y            TEXT,
    kmds_figure_id    TEXT,
    kmds_graph_id     TEXT,
    n_points          INTEGER,
    figure_image      BLOB,
    edited_by_user    BOOLEAN DEFAULT FALSE,
    ingested_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (paper_doi, sample_local_id, fig, series_label)
);

CREATE TABLE IF NOT EXISTS curve_points (
    paper_doi         TEXT,
    sample_local_id   TEXT,
    fig               INTEGER,
    series_label      TEXT,
    point_order       INTEGER,
    x                 DOUBLE,
    y                 DOUBLE,
    PRIMARY KEY (paper_doi, sample_local_id, fig, series_label, point_order)
);

-- Per-action audit log. Not tied to `papers` so that gated / blocked
-- events (e.g. non-OA license refusal, failed Claude call) are still
-- recorded even when no paper row ever gets written. Append-only from
-- the app side; no DELETE / UPDATE call sites.
CREATE TABLE IF NOT EXISTS extraction_log (
    ts              TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    user            TEXT,
    action          TEXT,       -- 'ai_extract_ok' | 'ai_extract_fail'
                                -- | 'license_blocked' | 'db_ingest'
                                -- | 'wpd_auto_create' | 'wpd_auto_pull'
    doi             TEXT,
    license_status  TEXT,       -- CrossRef status at time of action
    provider        TEXT,       -- 'Claude' / 'Gemini' / NULL
    model           TEXT,
    pdf_name        TEXT,
    pdf_hash        TEXT,       -- 16-char sha256 prefix
    details         TEXT,       -- free-form JSON for anything else
                                -- (elapsed_s, tokens, series_count, …)
    client_user     TEXT        -- same as `user` today; reserved for
                                -- when an upstream auth header (nginx
                                -- basic auth / SSO) supplies a trusted
                                -- identity different from the self-
                                -- declared sidebar name
);
"""


_MEAS_MIGRATIONS = [
    ("prop_x", "TEXT"),
    ("unit_x", "TEXT"),
    ("prop_y", "TEXT"),
    ("unit_y", "TEXT"),
    ("kmds_figure_id", "TEXT"),
    ("kmds_graph_id", "TEXT"),
    ("figure_image", "BLOB"),
    ("edited_by_user", "BOOLEAN DEFAULT FALSE"),
]


def _migrate(conn):
    """Add columns that were introduced after the initial schema."""
    existing = {r[1] for r in conn.execute(
        "PRAGMA table_info('measurements')").fetchall()}
    for col, typ in _MEAS_MIGRATIONS:
        if col not in existing:
            try:
                conn.execute(f"ALTER TABLE measurements ADD COLUMN {col} {typ}")
            except Exception:
                pass


def connect(db_path: str | None = None):
    import duckdb
    conn = duckdb.connect(db_path or DB_PATH)
    conn.execute(SCHEMA)
    _migrate(conn)
    return conn


def log_action(db_path: str | None, *, user: str, action: str,
               doi: str | None = None, license_status: str | None = None,
               provider: str | None = None, model: str | None = None,
               pdf_name: str | None = None, pdf_hash: str | None = None,
               details: dict | None = None,
               client_user: str | None = None) -> None:
    """Append one row to extraction_log, best-effort.

    Opens its own connection so callers that haven't opened a conn yet
    (e.g. the license-blocked path, which runs before any DB touch)
    can still log. Silently swallows errors — losing the audit trail
    is preferable to crashing the UI mid-extraction. Callers that
    already have a conn can pass the same db_path; duckdb's single-
    writer file lock is fine for the sub-second open+insert+close.
    """
    import json as _json_log
    try:
        c = connect(db_path)
        try:
            c.execute(
                "INSERT INTO extraction_log "
                "(user, action, doi, license_status, provider, model, "
                "pdf_name, pdf_hash, details, client_user) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    user, action, doi, license_status, provider, model,
                    pdf_name, pdf_hash,
                    _json_log.dumps(details or {}, ensure_ascii=False,
                                     default=str),
                    client_user or user,
                ],
            )
        finally:
            c.close()
    except Exception:
        pass


def _as_str(v, limit: int | None = None):
    if v is None:
        return None
    s = str(v)
    return s[:limit] if limit else s


def _author_names(authors):
    if not isinstance(authors, list):
        return str(authors) if authors else ""
    names = []
    for a in authors:
        if isinstance(a, str):
            names.append(a)
        elif isinstance(a, dict):
            g = a.get("given name") or a.get("given_name") or a.get("given") or ""
            f = a.get("family name") or a.get("family_name") or a.get("family") or ""
            nm = (g + " " + f).strip() or a.get("name") or ""
            names.append(nm)
    return names


def upsert_paper_from_kmds(conn, kmds: dict) -> str | None:
    """Return the paper DOI after upsert, or None if DOI missing."""
    if not isinstance(kmds, dict):
        return None

    def pick(obj, keys):
        for k in keys:
            v = obj.get(k) if isinstance(obj, dict) else None
            if v:
                return v
        return None

    # Locate publication record (support both old KMDS and new flat schema)
    pub = (kmds.get("metadata") or {}).get("publication") or kmds
    doi = pick(pub, ["DOI", "doi"])
    if not doi:
        return None
    title = pick(pub, ["title"])
    journal = pick(pub, ["journal"])
    if isinstance(journal, dict):
        journal = journal.get("name") or journal.get("abbreviation") or None
    year = pick(pub, ["year"])
    try:
        year = int(year) if year is not None else None
    except Exception:
        year = None
    authors = pick(pub, ["authors"]) or []
    abstract = pick(pub, ["abstract"])

    conn.execute("""
        INSERT INTO papers (doi, title, journal, year, authors_json,
                            abstract, source_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (doi) DO UPDATE SET
            title = EXCLUDED.title,
            journal = EXCLUDED.journal,
            year = EXCLUDED.year,
            authors_json = EXCLUDED.authors_json,
            abstract = EXCLUDED.abstract,
            source_json = EXCLUDED.source_json,
            ingested_at = now()
    """, (doi, _as_str(title), _as_str(journal), year,
          json.dumps(_author_names(authors), ensure_ascii=False),
          _as_str(abstract, 8000),
          json.dumps(kmds, ensure_ascii=False)[:2_000_000]))
    return doi


def upsert_samples_from_kmds(conn, doi: str, kmds: dict):
    # Recursively find samples[]
    out = []
    def _walk(node, depth=0):
        if depth > 8 or node is None:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(k, str) and k.lower() == "samples" \
                        and isinstance(v, list):
                    out.extend(v)
                _walk(v, depth + 1)
        elif isinstance(node, list):
            for v in node:
                _walk(v, depth + 1)
    _walk(kmds)
    for sm in out:
        if not isinstance(sm, dict):
            continue
        local_id = (sm.get("sample local id") or sm.get("sample_local_id")
                    or sm.get("id"))
        if not local_id:
            continue
        name = sm.get("name") or ""
        mix = sm.get("mixing type") or sm.get("mixing_type")
        comps = sm.get("components") or []
        proc = sm.get("process") or []
        desc = sm.get("description")
        conn.execute("""
            INSERT INTO samples
              (paper_doi, sample_local_id, name, mixing_type,
               components_json, process_json, description)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (paper_doi, sample_local_id) DO UPDATE SET
              name = EXCLUDED.name,
              mixing_type = EXCLUDED.mixing_type,
              components_json = EXCLUDED.components_json,
              process_json = EXCLUDED.process_json,
              description = EXCLUDED.description
        """, (doi, str(local_id), _as_str(name), _as_str(mix),
              json.dumps(comps, ensure_ascii=False),
              json.dumps(proc, ensure_ascii=False),
              _as_str(desc, 2000)))


def _find_figures(kmds: dict) -> list:
    """Return all figure dicts found anywhere in the KMDS JSON."""
    out = []
    def _walk(node, depth=0):
        if depth > 8 or node is None:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(k, str) and k.lower() == "figures" \
                        and isinstance(v, list):
                    out.extend(v)
                _walk(v, depth + 1)
        elif isinstance(node, list):
            for v in node:
                _walk(v, depth + 1)
    _walk(kmds)
    return out


def _flatten_quantity(q):
    """KMDS quantity can be a plain string or a dict like {"term": "...",
    "class": "..."}. Return the plain term for display + storage."""
    if isinstance(q, dict):
        return (q.get("term") or q.get("name") or q.get("label")
                or q.get("class") or str(q))
    return q


def _flatten_unit(u):
    """Same idea for units: dicts carry things like {"term": "deg"}."""
    if isinstance(u, dict):
        return (u.get("term") or u.get("symbol") or u.get("name") or str(u))
    return u


def _resolve_axes(kmds_figures, fig_index: int, series_label: str,
                  sample_local_id: str):
    """Pick the most plausible KMDS graph for this measurement, return
    (prop_x, unit_x, prop_y, unit_y, figure_id, graph_id) or Nones."""
    def _axis_pair(axes):
        pxn = pyn = ux = uy = None
        for a in axes or []:
            if not isinstance(a, dict):
                continue
            ax_name = str(a.get("axis") or "").lower()
            q = _flatten_quantity(a.get("quantity"))
            u = _flatten_unit(a.get("unit"))
            if ax_name.startswith("x"):
                pxn = q; ux = u
            elif ax_name.startswith("y"):
                pyn = q; uy = u
        return pxn, ux, pyn, uy

    if not kmds_figures:
        return (None,) * 6

    # 1. Find candidate graphs whose samples list includes this sample
    for fig in kmds_figures:
        if not isinstance(fig, dict):
            continue
        for g in (fig.get("graphs") or []):
            if not isinstance(g, dict):
                continue
            sm_list = g.get("samples") or []
            sm_ids = [str(s.get("sample local id") or s.get("sample_local_id")
                           or s) if isinstance(s, dict) else str(s)
                      for s in sm_list]
            if sample_local_id and sample_local_id in sm_ids:
                px, ux, py, uy = _axis_pair(g.get("axes"))
                return (px, ux, py, uy,
                        fig.get("figure local id"),
                        g.get("graph local id"))

    # 2. Fall back to positional: ALD fig N → kmds_figures[N-1]
    idx = int(fig_index) - 1 if fig_index else 0
    if 0 <= idx < len(kmds_figures):
        fig = kmds_figures[idx]
        if isinstance(fig, dict):
            graphs = fig.get("graphs") or []
            if graphs:
                g = graphs[0]
                px, ux, py, uy = _axis_pair(g.get("axes"))
                return (px, ux, py, uy,
                        fig.get("figure local id"),
                        g.get("graph local id"))
    return (None,) * 6


def upsert_measurements_from_df(conn, doi: str, df,
                                 kmds: dict | None = None,
                                 fig_images: dict | None = None,
                                 force_overwrite: bool = False,
                                 mark_edited: bool = False) -> dict:
    """df columns expected: fig, page, sample_id (may be ''), sample_name, x, y.

    Uses KMDS to populate prop_x/y + unit_x/y when possible.

    fig_images: optional {fig_number: png_bytes} mapping. If provided, each
      figure's PNG is stored on every measurement row of that fig (so the
      data browser can embed StarryDigitizer for point editing without
      re-extracting from the PDF).

    force_overwrite: if False (default), measurements with edited_by_user=TRUE
      are skipped (both the row itself and its curve_points) to preserve
      manual edits across re-ingests. Pass True to force replacement.

    Returns {"written": N, "skipped_locked": N} summary.
    """
    kmds_figures = _find_figures(kmds or {})
    fig_images = fig_images or {}
    written = 0
    skipped = 0

    groups = df.groupby(["fig", "sample_id", "sample_name"], dropna=False)
    for (fig, sid, label), grp in groups:
        if not sid:
            sid = f"orphan-{str(label)[:20]}"
        page = int(grp["page"].iloc[0]) if "page" in grp.columns and grp["page"].notna().any() else None
        fig = int(fig) if fig is not None else 0

        # Skip rows that the user has manually edited (unless forced).
        if not force_overwrite:
            locked = conn.execute("""
                SELECT edited_by_user FROM measurements
                WHERE paper_doi = ? AND sample_local_id = ?
                  AND fig = ? AND series_label = ?
            """, (doi, str(sid), fig, str(label))).fetchone()
            if locked and locked[0]:
                skipped += 1
                continue

        px, ux, py, uy, fig_id, graph_id = _resolve_axes(
            kmds_figures, fig, str(label), str(sid)
        )
        img_bytes = fig_images.get(fig) or fig_images.get(int(fig))
        conn.execute("""
            INSERT INTO measurements
              (paper_doi, sample_local_id, fig, page, series_label,
               prop_x, unit_x, prop_y, unit_y,
               kmds_figure_id, kmds_graph_id, n_points, figure_image,
               edited_by_user)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (paper_doi, sample_local_id, fig, series_label)
            DO UPDATE SET n_points = EXCLUDED.n_points,
                          page = EXCLUDED.page,
                          prop_x = EXCLUDED.prop_x,
                          unit_x = EXCLUDED.unit_x,
                          prop_y = EXCLUDED.prop_y,
                          unit_y = EXCLUDED.unit_y,
                          kmds_figure_id = EXCLUDED.kmds_figure_id,
                          kmds_graph_id = EXCLUDED.kmds_graph_id,
                          figure_image = COALESCE(EXCLUDED.figure_image,
                                                  measurements.figure_image),
                          edited_by_user = EXCLUDED.edited_by_user
                                           OR measurements.edited_by_user,
                          ingested_at = now()
        """, (doi, str(sid), fig, page, str(label),
              _as_str(px), _as_str(ux), _as_str(py), _as_str(uy),
              _as_str(fig_id), _as_str(graph_id), len(grp), img_bytes,
              bool(mark_edited)))
        conn.execute("""
            DELETE FROM curve_points
            WHERE paper_doi = ? AND sample_local_id = ?
              AND fig = ? AND series_label = ?
        """, (doi, str(sid), fig, str(label)))
        # Belt-and-suspenders: sort numerically by x again before writing
        # curve_points, so point_order is strictly x-monotonic.
        grp_sorted = grp.copy()
        import pandas as _pd
        grp_sorted["x"] = _pd.to_numeric(grp_sorted["x"], errors="coerce")
        grp_sorted["y"] = _pd.to_numeric(grp_sorted["y"], errors="coerce")
        grp_sorted = (grp_sorted.dropna(subset=["x", "y"])
                                .sort_values("x")
                                .reset_index(drop=True))
        for i, row in grp_sorted.iterrows():
            conn.execute("""
                INSERT INTO curve_points
                  (paper_doi, sample_local_id, fig, series_label,
                   point_order, x, y)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (doi, str(sid), fig, str(label), int(i),
                  float(row["x"]), float(row["y"])))
        written += 1

    return {"written": written, "skipped_locked": skipped}


def _wipe_paper_data(conn, doi: str, respect_locked: bool = True) -> dict:
    """Delete all measurements + curve_points for a paper. By default, rows
    with edited_by_user=TRUE are preserved. Returns the deleted counts."""
    if respect_locked:
        locked = conn.execute("""
            SELECT sample_local_id, fig, series_label
            FROM measurements
            WHERE paper_doi = ? AND COALESCE(edited_by_user, FALSE) = TRUE
        """, (doi,)).fetchall()
        locked_keys = {(sid, int(fig), lab) for sid, fig, lab in locked}
        meas = conn.execute("""
            SELECT sample_local_id, fig, series_label
            FROM measurements WHERE paper_doi = ?
        """, (doi,)).fetchall()
        n_meas = 0
        n_pts = 0
        for sid, fig, lab in meas:
            if (sid, int(fig), lab) in locked_keys:
                continue
            n_pts += conn.execute("""
                SELECT COUNT(*) FROM curve_points
                WHERE paper_doi = ? AND sample_local_id = ?
                  AND fig = ? AND series_label = ?
            """, (doi, sid, int(fig), lab)).fetchone()[0]
            conn.execute("""
                DELETE FROM curve_points
                WHERE paper_doi = ? AND sample_local_id = ?
                  AND fig = ? AND series_label = ?
            """, (doi, sid, int(fig), lab))
            conn.execute("""
                DELETE FROM measurements
                WHERE paper_doi = ? AND sample_local_id = ?
                  AND fig = ? AND series_label = ?
            """, (doi, sid, int(fig), lab))
            n_meas += 1
        return {"deleted_measurements": n_meas, "deleted_points": n_pts,
                "preserved_locked": len(locked_keys)}
    else:
        n_pts = conn.execute(
            "SELECT COUNT(*) FROM curve_points WHERE paper_doi = ?",
            (doi,)).fetchone()[0]
        n_meas = conn.execute(
            "SELECT COUNT(*) FROM measurements WHERE paper_doi = ?",
            (doi,)).fetchone()[0]
        conn.execute("DELETE FROM curve_points WHERE paper_doi = ?", (doi,))
        conn.execute("DELETE FROM measurements WHERE paper_doi = ?", (doi,))
        return {"deleted_measurements": n_meas, "deleted_points": n_pts,
                "preserved_locked": 0}


def ingest(conn, kmds: dict, pulled_df,
           fig_images: dict | None = None,
           force_overwrite: bool = False,
           replace_existing: bool = False,
           mark_edited: bool = False) -> dict:
    """Full ingest: paper + samples (from KMDS) + measurements (from pulled_df).

    fig_images: optional {fig_number: png_bytes} to persist alongside each
      measurement (enables StarryDigitizer-based point editing later).
    force_overwrite: if False, measurements marked edited_by_user=TRUE are
      preserved; pass True to replace them anyway.
    replace_existing: if True, before the ingest all existing measurements +
      curve_points for this paper are deleted (except those with
      edited_by_user=TRUE, unless force_overwrite is also True). Use this
      to clean up stale rows from earlier ingests whose sample_local_id or
      series_label changed.

    Returns a summary dict with per-paper and global counts, a
    `skipped_locked` count of manually-edited rows that were preserved,
    and (when replace_existing) `wiped_measurements` / `wiped_points`.
    """
    doi = upsert_paper_from_kmds(conn, kmds)
    if not doi:
        return {"error": "DOI not found in KMDS JSON"}
    upsert_samples_from_kmds(conn, doi, kmds)

    wiped = {"deleted_measurements": 0, "deleted_points": 0,
             "preserved_locked": 0}
    if replace_existing:
        wiped = _wipe_paper_data(conn, doi,
                                 respect_locked=not force_overwrite)

    meas_summary = {"written": 0, "skipped_locked": 0}
    if pulled_df is not None and len(pulled_df) > 0:
        meas_summary = upsert_measurements_from_df(
            conn, doi, pulled_df, kmds,
            fig_images=fig_images, force_overwrite=force_overwrite,
            mark_edited=mark_edited,
        )
    counts = conn.execute("""
        SELECT
          (SELECT COUNT(*) FROM papers WHERE doi = ?) AS this_paper,
          (SELECT COUNT(*) FROM samples WHERE paper_doi = ?) AS this_samples,
          (SELECT COUNT(*) FROM measurements WHERE paper_doi = ?) AS this_meas,
          (SELECT COUNT(*) FROM curve_points WHERE paper_doi = ?) AS this_pts,
          (SELECT COUNT(*) FROM papers) AS total_papers,
          (SELECT COUNT(*) FROM samples) AS total_samples,
          (SELECT COUNT(*) FROM curve_points) AS total_pts
    """, (doi, doi, doi, doi)).fetchone()
    return {
        "doi": doi,
        "this_samples": counts[1],
        "this_measurements": counts[2],
        "this_points": counts[3],
        "total_papers": counts[4],
        "total_samples": counts[5],
        "total_points": counts[6],
        "skipped_locked": meas_summary["skipped_locked"],
        "wiped_measurements": wiped["deleted_measurements"],
        "wiped_points": wiped["deleted_points"],
        "wipe_preserved_locked": wiped["preserved_locked"],
    }
