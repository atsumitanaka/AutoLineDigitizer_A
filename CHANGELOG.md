# Changelog

All notable changes to the Streamlit curation pipeline of `atsumitanaka/AutoLineDigitizer_A` are logged here. The packaged Flet desktop app is tracked separately in upstream releases.

## [Unreleased] — 2026-12 session

### Added

- **Local accumulator DB** (`src/ald_db.py`): DuckDB-backed store at `~/.ald_data.duckdb` with `papers`, `samples`, `measurements`, `curve_points` tables. `ingest()` upserts a paper + its samples (from KMDS) + measurements (from wpd-auto pull).
- **Data browser tab** (`data_browser_tab` in `src/app.py`): browse ingested papers, per-paper sample/measurement tables, per-fig plot, cross-paper plot grouped by `(prop_x, prop_y)` property pair.
- **Point editing round-trip** via `starry-digitizer` fork (new-tab workflow):
  - `_build_sd_zip_for_fig()` packs stored `curve_points` + `figure_image` into a StarryDigitizer-compatible ZIP with an auto-computed axis calibration (data min/max → image corners).
  - `_apply_sd_zip_to_db()` ingests a saved ZIP back, replacing the fig's points and marking `edited_by_user=TRUE`.
- **Ingest protection**:
  - `measurements.edited_by_user BOOLEAN` column added (via `_MEAS_MIGRATIONS`).
  - `ingest(force_overwrite=False)` skips rows flagged as manually edited; `replace_existing=True` wipes the paper's prior rows first (preserving locked ones); `mark_edited=True` flags all newly written rows (useful after wpd-auto hand-fix).
  - Checkboxes in the ingest UI: `🧹 既存 measurements を全削除`, `🔓 手修正済みも上書き`, `✅ fix 完了としてマーク`.
- **Orphan cleanup**: `_cleanup_orphans_for_paper()` deletes `orphan-*` measurement rows that have a non-orphan twin at the same `(fig, series_label)`. UI warning + 1-click button appears when any are detected.
- **X-axis sort guarantee**: `pd.to_numeric` applied before `sort_values` in `df_all` construction and `upsert_measurements_from_df`, preventing lexical-sort bugs on string-typed numeric columns.
- **Figure image persistence**: `measurements.figure_image BLOB` holds the fig PNG so StarryDigitizer-based editing can render the background without re-extracting from PDF.
- **KMDS schema extension** (`publication_extension_v15.2.5_nullable.json`):
  - `axis.unit_sources`: `{axis_label, caption, body}` captures the three places a unit may appear, independently, for human disambiguation.
  - `graph.sample_markers`: per-series `{sample local id, color (#rrggbb), shape, line_style}` so legend info survives the KMDS round-trip.
- **Extraction prompt updates** (`extraction_prompt.md`):
  - Per-graph axis units: fill all three source entries without cross-checking.
  - Per-graph legend marker mapping: capture color/shape/line_style for each drawn series.
- **Unit sources UI**: new "📏 グラフごとの unit 情報" table (1 row per graph, x/y columns side by side) in both Paper → wpda Step 3.5 and Data Browser; ⚠ flag when axis_label / caption / body disagree.
- **Legend marker inspection UI**: new "🎨 グラフごとの凡例マーカー" table displays extracted sample_markers with color swatches.
- **Automatic series-name assignment via color+shape**: Step 2 wpd-auto registration now consults `graph.sample_markers` and assigns matching `samples[].name` as the `datasetColl[i].name` (replaces the shape+color-hex fallback like `diamond #700`). Falls back to a paper-wide marker pool when a sub-panel shares its legend with another panel.
- **4.1 Series-to-sample assignment UI** (fallback / fix): per-fig expander showing each wpd-auto series with its color swatch and a dropdown of the fig's KMDS samples. Auto-match priority: (1) color (RGB distance < 90), (2) name substring. Selections persist in `ss["paper_wpda_series_overrides"]`.
- **Step 4.5 SI unit conversion via Pint**: `_to_si(value, unit)` uses Pint's `to_base_units()` matching SD2 (`physics_pint.py`) conventions. Includes TeX notation normalizer (`mu V K^{-1}` → `uV * K**-1`), custom `emu = 1e-3 A*m^2`, and manual CGS-EM table (Oe/kOe/G/kG → A/m or T) to bypass Pint's Gaussian-base-unit defaults. Dimensionless passthroughs for `-`, `arb. u.`, empty; `%` → `0.01 dimensionless`.
- **Section 5 Starrydata overlay** now:
  - Property-pair dropdown driven by the user's own KMDS data (not Starrydata's), so axes always match.
  - Overlay uses SI-converted `df_si` from Step 4.5.
  - `groupby(fig, sample_name)` prevents the same label from zigzagging across sub-panels.

### Changed

- `papers.source_json` keeps the raw KMDS JSON for round-trip inspection and marker display without a DB migration.
- `curve_points` ordering: `point_order` is now monotonic in `x` after the double sort (DataFrame + per-group).
- Cross-paper plot `(横断プロット)`: SELECT and groupby now include `fig`, legend labels become `doi.../fig#/series_label`.
- `from __future__ import annotations` added to `src/app.py` (Python 3.8 compatibility for PEP 585 generics in function signatures).

### Fixed

- Re-ingesting the same paper with different `sample_local_id` values (e.g., KMDS later supplied for a previously-orphaned ingest) no longer left duplicate "ghost" rows; use `replace_existing=True`.
- Starrydata comparison plot no longer draws the user's extracted data on mismatched axes (e.g., XRD data on thermoelectric axes).

### starry-digitizer fork

- `src/presentation/components/Settings/ProjectManager.vue`: `saveProject()` posts the exported ZIP (base64) to the parent via `postMessage({type:'starrydigitizer-saved', zipBase64})` when embedded; falls back to download on failure or when standalone. Deployed at <https://starry-digitizer.vercel.app/>.

---

## Earlier (not re-logged here)

See `git log` prior to the first entry above for the Flet 1.1 upgrade, NCMRD schema prep, per-fig workflow, and other upstream-fork work.
