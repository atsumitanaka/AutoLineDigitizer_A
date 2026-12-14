# 🌾 FigHarvest

A Streamlit app that turns one materials-science paper at a time into
structured records in a local database — extracting curves with
LineFormer/wpd-auto, parsing figures + metadata into KMDS, unifying
units to SI via Pint, and overlaying the result on top of the public
[Starrydata](https://github.com/starrydata) corpus for immediate
"where does this paper sit in the literature?" comparison.

Fork of [`adityaaa-IIT-BHU/AutoLineDigitizer`](https://github.com/adityaaa-IIT-BHU/AutoLineDigitizer).
Upstream ships a single-figure desktop tool; this fork has been
rewritten around a Streamlit wrapper for the full per-paper pipeline
and renamed **FigHarvest** to avoid confusion. If you want just the
extractor, use upstream.

## What it does

<!-- Screenshot of the running Streamlit app goes here. Drop a PNG at
     docs/screenshots/overview.png and un-comment the line below. -->
<!-- ![FigHarvest overview](docs/screenshots/overview.png) -->

> Screenshots: drop fresh PNGs of the Streamlit UI (Paper → wpd-auto
> tab, Data Browser tab, Section 5 Starrydata overlay) into
> `docs/screenshots/` and link them here. The upstream demo image
> that used to live in this spot was from the Flet desktop app and
> no longer reflects the Streamlit pipeline.

| Step | Where | What |
|------|-------|------|
| 1 | Paper → wpd-auto | Drop a PDF, pick figures (MinerU-first panel split) |
| 2 | Paper → wpd-auto | Auto-register each figure as a wpd-auto project; series are **named from KMDS `sample_markers` via color+shape match** (not `diamond #700` fallback) |
| 3 | wpd-auto iframe | Human reviews / fixes axes and points |
| 3.5 | Paper → wpd-auto | Per-graph unit sources (axis_label vs caption vs body), ⚠ flag on disagreements |
| 4 | Paper → wpd-auto | Bulk-pull data back from wpd-auto into one sorted, orphan-safe DataFrame |
| 4.1 | Paper → wpd-auto | Per-series KMDS-sample assignment UI (color-match + manual override) |
| 4.5 | Paper → wpd-auto | **SI unit conversion via Pint** — same base units SD2 stores (A, m, kg, s, K, mol) |
| 5 | Paper → wpd-auto | Overlay this paper on the public Starrydata cache for the matching `(prop_x, prop_y)` pair |
| — | Data Browser | Browse the local DuckDB, edit extracted points in StarryDigitizer, clean up orphan rows |
| — | Claude+KMDS | Call Claude / Gemini on the PDF to produce the KMDS JSON that drives everything above |

Everything lives in `~/Documents/FigHarvest/<user>.duckdb` +
`~/Desktop/<paper>_kmds/`;
no cloud writes are made without an explicit button.

## 🚀 チームメンバー向けセットアップガイド (日本語)

**FigHarvest はご自身の Mac にインストールしてお使いいただきます**
（共有サーバー運用はセキュリティ対策中のため、現時点では個人インストール
推奨です）。API キー・抽出した DB・編集データすべてご自身の手元に
保管されるため、他のユーザーから見られる心配はありません。

### 必要なもの

- **Mac** (Apple Silicon / Intel どちらも可)
- **NIMS イントラネット**（wpd-auto バックエンド `starryai.nims.go.jp`
  へのアクセス、または VPN）
- **Claude もしくは Gemini の API キー**（各自の Anthropic / Google
  アカウントで取得。費用はご自身の契約に請求されます）

### インストール手順（初回のみ・約 15 分）

**⚡ ワンコマンド install（推奨）**

事前準備は Homebrew / winget を入れておくだけ。あとはターミナル (Mac) /
PowerShell (Windows) に以下 1 行を貼って Enter:

**macOS / Linux**

```bash
curl -fsSL https://raw.githubusercontent.com/starrydata/FigHarvest/feature/v0.9-flet-upgrade/install.sh | bash
```

Homebrew がまだ無い場合は先に:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

**Windows 10/11 (PowerShell)**

```powershell
iwr https://raw.githubusercontent.com/starrydata/FigHarvest/feature/v0.9-flet-upgrade/install.ps1 | iex
```

スクリプトが自動で:
- `git` / `miniforge (conda)` を winget/brew で入れる
- `~/Documents/FigHarvest` に clone
- conda env `LineFormer` 作成 + 依存 pip install
- 起動方法を表示

**手動で入れたい場合** は下の「手動セットアップ (詳細)」を参照。

### 起動方法（毎回これだけ）

install が終わったら、以降は:

**macOS / Linux**

```bash
bash ~/Documents/FigHarvest/run.sh
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy Bypass -File $HOME\Documents\FigHarvest\run.ps1
```

ブラウザで自動的に <http://localhost:8502/> が開きます。停止は `Ctrl+C`。

> `run.sh` / `run.ps1` は `--server.address 127.0.0.1` で起動するので、**ご自身の
> 端末からだけ**アクセス可能です (同じ Wi-Fi の他人からは到達不可)。

### 手動セットアップ (詳細)

スクリプトが使えない環境向けに、手順を分解しておきます。

**1. ツールを揃える**（既に入っていればスキップ）

```bash
# macOS
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install miniforge git
```

```powershell
# Windows
winget install Git.Git
winget install CondaForge.Miniforge3
```

**2. FigHarvest をダウンロード**

```bash
cd ~/Documents
git clone -b feature/v0.9-flet-upgrade https://github.com/starrydata/FigHarvest.git
```

**3. Python 環境を作る**（~10 分、重めのパッケージが入ります）

```bash
cd ~/Documents/FigHarvest
conda create -n LineFormer python=3.8 -y
conda activate LineFormer
pip install -r requirements.txt
```

`requirements.txt` でエラーが出た場合は最小構成を試す:

```bash
pip install streamlit duckdb pint opencv-python pandas plotly \
            requests PyMuPDF numpy matplotlib scipy scikit-image \
            huggingface_hub transformers httpx
```

LineFormer / ChartDete の ML モデル重みは任意です。wpd-auto が
バックエンドで持っているので、ローカルで走らせない限り不要。

**4. 起動**

```bash
conda activate LineFormer
cd ~/Documents/FigHarvest
streamlit run src/FigHarvest.py --server.port 8502 --server.address 127.0.0.1
```

### 初回起動時にすること

ブラウザが開いたら、左サイドバーで以下を設定:

1. **👤 ユーザー**: 自分の名前を入力（英数 / `_` / `-` のみ）
   - ここで入れた名前で DB ファイルが自動作成されます:
     `~/Documents/FigHarvest/<あなたの名前>.duckdb`
   - Finder の「書類 → FigHarvest」で中身が確認できます
2. **🤖 AI 自動抽出**: プロバイダ (Claude / Gemini) を選んで API キーを
   入力 — ブラウザセッションのみに保持、ディスクには書きません
3. **🔗 wpd-auto バックエンド**: 下表から構成を選んで入力

| 構成 | モード | iframe URL | API URL | 用途 |
|---|---|---|---|---|
| **A. 一番簡単** | `NIMS production` | (自動) | (自動) | NIMS 本番の wpd-auto をそのまま使う。Delete Selected Datasets 等 PR 機能は使えない |
| **B. PR 機能あり (推奨)** | `Custom…` | `http://localhost:8080/wpd-auto/` | `http://localhost:8080/wpd-auto/` | 要: 後述の `dev_proxy.py` 起動 (もしくは launchd 登録)。ローカル dist 配信 + NIMS backend へ同一オリジンで中継 |
| C. フル NIMS 直叩き (非推奨) | `Harvest UI + NIMS API` | localhost:8090 | NIMS | ブラウザから直接 NIMS API を叩くため **CORS で保存不可**。proxy なしだと "Saving on the server is off" が出る |

これで Paper → wpd-auto タブに PDF をドロップすれば解析開始できます。

### ローカル wpd-auto + NIMS バックエンド (reverse proxy)

NIMS 本番の wpd-auto には未リリースの機能（Delete Selected Datasets の
マルチ選択チェックボックスなど）を使いたい場合、ローカルの
`wpd-auto-figharvest/frontend/dist` を使いつつデータは NIMS backend に
保存する構成が必要です。ただしブラウザから NIMS backend を直接叩くと
CORS でブロックされるので、**ローカルで reverse proxy を立てて同一
オリジンに見せかけます**。

**起動** (別ターミナルで):

```bash
cd ~/Documents/wpd-auto-figharvest
python3 dev_proxy.py
```

- `http://localhost:8080/wpd-auto/` でローカル dist (チェックボックス
  付き PR 版) を配信
- `/wpd-auto/api/*` は `http://starryai.nims.go.jp/wpd-auto/api/*` に
  透過転送 (`WPD_UPSTREAM` 環境変数で切替可)

FigHarvest 側サイドバー:
1. **モード** → `Custom…`
2. **iframe URL**: `http://localhost:8080/wpd-auto/`
3. **API URL**: `http://localhost:8080/wpd-auto/`

### macOS: launchd で自動起動

毎回ターミナルから 2 プロセス立ち上げるのが面倒な場合、launchd に登録
して **ログイン時に裏で自動起動** できます。設定は 1 回だけ。

**1. plist を作成** (`~/Library/LaunchAgents/jp.nims.figharvest.plist`
と `jp.nims.wpdauto-proxy.plist`)

FigHarvest 本体の plist:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>jp.nims.figharvest</string>
    <key>WorkingDirectory</key>
    <string>/Users/<YOUR_NAME>/Documents/AutoLineDigitizer_A</string>
    <key>ProgramArguments</key>
    <array>
        <string>/opt/homebrew/Caskroom/miniforge/base/envs/LineFormer/bin/streamlit</string>
        <string>run</string>
        <string>src/FigHarvest.py</string>
        <string>--server.port</string><string>8502</string>
        <string>--server.address</string><string>127.0.0.1</string>
        <string>--server.headless</string><string>true</string>
        <string>--browser.gatherUsageStats</string><string>false</string>
    </array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>/opt/homebrew/Caskroom/miniforge/base/envs/LineFormer/bin:/opt/homebrew/bin:/usr/bin:/bin</string>
        <!-- NIMS 内で動かすなら proxy 必須。launchd はシェル rc を読まない
             ので HTTPS_PROXY 等を明示しないと Claude API への接続が
             TCP reset される。CA bundle も NIMS TLS inspection 証明書を
             明示指定。 -->
        <key>HTTPS_PROXY</key>
        <string>http://proxyout.nims.go.jp:8888</string>
        <key>HTTP_PROXY</key>
        <string>http://proxyout.nims.go.jp:8888</string>
        <key>NO_PROXY</key>
        <string>localhost,127.0.0.1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,144.213.0.0/16,.nims.go.jp</string>
        <key>REQUESTS_CA_BUNDLE</key>
        <string>/Users/<YOUR_NAME>/Documents/nims_combined_cacert.pem</string>
        <key>SSL_CERT_FILE</key>
        <string>/Users/<YOUR_NAME>/Documents/nims_combined_cacert.pem</string>
    </dict>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>StandardOutPath</key>
    <string>/Users/<YOUR_NAME>/Library/Logs/figharvest.log</string>
    <key>StandardErrorPath</key>
    <string>/Users/<YOUR_NAME>/Library/Logs/figharvest.err.log</string>
</dict>
</plist>
```

wpd-auto proxy の plist (上記と同形式で `Label`、`ProgramArguments`、
`WorkingDirectory` を変える):

```xml
<key>Label</key><string>jp.nims.wpdauto-proxy</string>
<key>WorkingDirectory</key>
<string>/Users/<YOUR_NAME>/Documents/wpd-auto-figharvest</string>
<key>ProgramArguments</key>
<array>
    <string>/opt/homebrew/Caskroom/miniforge/base/bin/python3</string>
    <string>dev_proxy.py</string>
</array>
<key>EnvironmentVariables</key>
<dict>
    <key>PATH</key>
    <string>/opt/homebrew/Caskroom/miniforge/base/bin:/opt/homebrew/bin:/usr/bin:/bin</string>
    <key>PORT</key><string>8080</string>
</dict>
```

**2. 構文チェック + 登録**:

```bash
plutil -lint ~/Library/LaunchAgents/jp.nims.figharvest.plist
plutil -lint ~/Library/LaunchAgents/jp.nims.wpdauto-proxy.plist
launchctl load -w ~/Library/LaunchAgents/jp.nims.figharvest.plist
launchctl load -w ~/Library/LaunchAgents/jp.nims.wpdauto-proxy.plist
```

**3. 動作確認**:

```bash
launchctl list | grep jp.nims
# PID が入っていれば起動中
curl -s -o /dev/null -w "FigHarvest : %{http_code}\n" http://localhost:8502/
curl -s -o /dev/null -w "proxy front: %{http_code}\n" http://localhost:8080/wpd-auto/
```

両方 200 なら完了。あとは PC 再起動・ログアウト後も自動で立ち上がります。
ブラウザで <http://localhost:8502/> を開くだけ。

**運用コマンド**:

```bash
# ログ
tail -f ~/Library/Logs/figharvest.err.log
tail -f ~/Library/Logs/wpdauto-proxy.err.log

# 一時停止 / 再開
launchctl unload ~/Library/LaunchAgents/jp.nims.figharvest.plist
launchctl load   ~/Library/LaunchAgents/jp.nims.figharvest.plist

# plist 編集後の再起動
launchctl kickstart -k gui/$(id -u)/jp.nims.figharvest
```

### バージョンアップ

**ワンコマンド install を使った場合**: 再度 install スクリプトを走らせる
だけで、`git pull` + 依存の追加 install が自動で走ります:

```bash
# macOS / Linux
bash ~/Documents/FigHarvest/install.sh
```

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File $HOME\Documents\FigHarvest\install.ps1
```

**手動運用の場合**:

```bash
cd ~/Documents/FigHarvest
git pull
conda activate LineFormer && pip install -r requirements.txt
```

### 困ったとき

- **ブラウザが開かない**: 手動で <http://localhost:8502/> にアクセス
- **`conda: command not found`**: ターミナルを閉じて開き直す
- **`pip install` で失敗**: Xcode Command Line Tools の
  インストール (`xcode-select --install`) が必要なことがあります
- **wpd-auto iframe が読めない**: NIMS ネットワーク内か、
  NIMS VPN 接続中かを確認
- **その他**: この README の下部 (英語) にも記述あり、または
  チーム Slack / GitHub issue で質問してください

---

## Prerequisites (technical details)

| Thing | Why | Where |
|-------|-----|-------|
| `LineFormer` conda env (Python 3.8) | Streamlit app + pint + duckdb + opencv + requests | `conda create -n LineFormer python=3.8 && pip install -r requirements.txt` |
| wpd-auto backend | Steps 2-4 digitize via the NIMS intranet wpd-auto service at `http://starryai.nims.go.jp/wpd-auto/` | NIMS intranet only |
| Claude / Gemini API key | Claude+KMDS tab calls one of them to turn a PDF into a KMDS JSON | Settings panel in-app (session-only); optional env var `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` |
| LineFormer + ChartDete model weights | Only needed if you also want local line/axis extraction (optional — wpd-auto handles the main path) | See [upstream release page](https://github.com/adityaaa-IIT-BHU/AutoLineDigitizer/releases/latest) for `iter_3000.pth` + `checkpoint.pth` |

The data browser's point editor uses our StarryDigitizer fork
([atsumitanaka/starry-digitizer](https://github.com/atsumitanaka/starry-digitizer)),
already deployed at <https://starry-digitizer.vercel.app/>.

## Running

```bash
conda activate LineFormer
cd ~/Documents/FigHarvest
streamlit run src/FigHarvest.py --server.port 8502 --server.address 127.0.0.1
```

Open <http://localhost:8502/> in the browser. Streamlit's auto-reload
means edits to `src/FigHarvest.py` take effect on the next click — no restart.

**Why `--server.address 127.0.0.1`?** Streamlit defaults to `0.0.0.0`
(bind on all interfaces), which exposes the app to everyone on the same
Wi-Fi — they'd see the API key entered in the sidebar and could spend
your Anthropic / Google budget. Binding to `127.0.0.1` restricts the app
to your own machine.

## The data model

`src/ald_db.py` creates / migrates a DuckDB at
`~/Documents/FigHarvest/<user>.duckdb` (per-user file, name picked from
the sidebar 👤 ユーザー input) with four tables:

```
papers        (doi, title, journal, year, authors_json, abstract,
               source_json, ingested_at)
samples       (paper_doi, sample_local_id, name, mixing_type,
               components_json, process_json, description)
measurements  (paper_doi, sample_local_id, fig, page, series_label,
               prop_x, unit_x, prop_y, unit_y,
               kmds_figure_id, kmds_graph_id, n_points,
               figure_image BLOB, edited_by_user BOOLEAN,
               ingested_at)
curve_points  (paper_doi, sample_local_id, fig, series_label,
               point_order, x, y)
```

- `papers.source_json` keeps the raw KMDS JSON for round-trip
  inspection.
- `measurements.figure_image` holds the extracted PNG of the fig so
  the point editor can render the background offline.
- `measurements.edited_by_user = TRUE` locks the row against
  re-ingest unless the user explicitly opts in.

The `ingest()` entry point accepts three protection knobs:

| Flag | Default | Behavior |
|------|---------|----------|
| `replace_existing` | True (in UI) | Delete the paper's existing measurements first (locked rows preserved) |
| `force_overwrite` | False | Also replace rows with `edited_by_user=TRUE` |
| `mark_edited` | True (in UI) | Flag every row written as manually fixed |

## KMDS schema additions (this fork)

`src/publication_extension_v15.2.5_nullable.json` extends upstream
Starrydata-KMDS with two additive, per-graph fields:

### `axis.unit_sources`

```json
"unit_sources": {
  "axis_label": "mu V K^{-1}",
  "caption":    "mV K^{-1}",
  "body":       null
}
```

Captures the three places a unit may appear in a paper, **without
cross-referencing them**. Leaves `axis.unit` null when the sources
disagree, so a human reviewer can decide.

### `graph.sample_markers`

```json
"sample_markers": [
  {"sample local id": "s-001", "color": "#e41a1c", "shape": "circle", "line_style": "solid"},
  {"sample local id": "s-002", "color": "#377eb8", "shape": "triangle_down", "line_style": "solid"},
  {"sample local id": "s-003", "color": "#ff7f00", "shape": "square", "line_style": "solid"}
]
```

Records how each series in a graph is drawn so the Streamlit app can
auto-name the datasets that wpd-auto brings back (otherwise you get
`diamond #700` / `circle #700` and have to rename every series by
hand). Prompt (`src/extraction_prompt.md`) tells the LLM to fill this
whenever the legend is visible.

## SI unit conversion

Step 4.5 runs every pulled value through Pint's `to_base_units()` so
your paper's data lands in the same SI base-unit frame as Starrydata2's
backend (A, m, kg, s, K, mol — see
[SD2's physics_pint.py](https://github.com/starrydata/starrydata2/blob/main/python/physics_pint.py)
for the reference implementation).

Handled specifically:

- **KMDS TeX notation** → Pint-parseable (`mu V K^{-1}` → `uV * K**-1`;
  `W m^{-1} K^{-1}` → `W * m**-1 * K**-1`; `mu Omega cm` → `uohm * cm`).
- **`emu`** as a custom unit: `1e-3 A·m²` (matches SD2).
- **CGS electromagnetic units** (Oe / kOe / G / kG) intercepted before
  Pint so `to_base_units` returns A/m or T, not CGS-Gaussian pseudo-SI
  (`kg^0.5 / m^0.5 / s`). Mirrors SD2's manual table.
- **Non-physical labels** (`arb. u.`, `a.u.`, `-`, empty) → dimensionless.
- **`%`** → `0.01 dimensionless`.

Formulas are extracted from `axis.unit` only; `axis['SI conversion']`
is no longer evaluated (Pint derives the conversion itself).

## Point editing round-trip

From the Data Browser, picking a fig gives a `⬇ 編集用 ZIP` button.
Open <https://starry-digitizer.vercel.app/>, load the ZIP via the
folder icon, edit points, save — the saved ZIP auto-downloads, drop it
back into the uploader and the fig's `curve_points` are replaced,
flagging the rows `edited_by_user=TRUE` so the next ingest won't
clobber them.

Works even without the original figure image (a white 1000×800 is
synthesized), though with `figure_image` stored the background
matches.

## Companion fork

[`atsumitanaka/starry-digitizer`](https://github.com/atsumitanaka/starry-digitizer)
is a fork of [`t29mato/starry-digitizer`](https://github.com/t29mato/starry-digitizer)
with a `postMessage` bridge on both load (`load-project`) and save
(`starrydigitizer-saved`). Vercel deploys from `main`; production URL
<https://starry-digitizer.vercel.app/>.

## File map

```
src/
  app.py                             Streamlit app (tabs, UI, pipeline glue)
  ald_db.py                          DuckDB local accumulator + ingest()
  pdf_figures.py                     PDF figure extraction
  chartdete_infer.py                 ChartDete + EasyOCR axis detection
  marker_extractor.py                Scatter-marker extraction helpers
  starrydata3_client.py              Starrydata3 upload client
  kmds_vocab.py                      KMDS vocabulary lookup / extension
  kmds_editor.py                     Flatten / edit / re-nest KMDS records
  kmds_parallel.py                   Parallel KMDS extraction orchestrator
  vlm_verifier.py                    VLM-based KMDS field verifier
  extraction_prompt.md               Prompt for Claude/Gemini KMDS extraction
  publication_extension_v15.2.5_nullable.json
                                     KMDS extension schema (fork-local)
  ncmrd_schema_tanaka.json           Base KMDS schema (for vocab lookup)
  kmds_v15.2.4_nullable.json         Base KMDS schema (for parallel extractor)
  kmds_vocab_extensions.json         Local vocabulary extensions
  kmds_viewer.html                   Standalone KMDS JSON viewer
  mineru_runner/                     MinerU wrapper for panel-split layout
  mineru_layout/                     Shared bbox / layout helpers
local_kmds.json                      Small KMDS fixture for local testing
CHANGELOG.md                         Per-session change log
```

The Flet desktop app and related CLI scripts (`desktop_app.py`,
`batch_extract.py`, `extract_paper.py`, `make_gallery.py`,
`sweep_lineformer.py`, `evaluate*.py`, etc.) were removed from this
fork since they are not part of the Streamlit pipeline. See upstream
[`adityaaa-IIT-BHU/AutoLineDigitizer`](https://github.com/adityaaa-IIT-BHU/AutoLineDigitizer)
if you need the single-figure desktop tool.

## See also

- [CHANGELOG.md](CHANGELOG.md) — detailed per-session changes
- [`adityaaa-IIT-BHU/AutoLineDigitizer`](https://github.com/adityaaa-IIT-BHU/AutoLineDigitizer) — upstream desktop app
- [`starrydata/starrydata2`](https://github.com/starrydata/starrydata2) — Starrydata2 backend (reference for SI unit conventions)
- [`starrydata/starrydata_datasets`](https://github.com/starrydata/starrydata_datasets) — public GitHub release that Section 5 pulls

## License

MIT (unchanged from upstream — see [LICENSE](LICENSE)). Model weights
and other third-party components retain their original licenses
(LineFormer ICDAR 2023, ChartDete MIT, MMDetection Apache 2.0).
