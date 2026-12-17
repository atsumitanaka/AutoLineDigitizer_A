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
| 0 | Scopus Filter page | Classify a Scopus CSV export, CrossRef-gate on CC BY / CC0, arXiv title-fallback for non-OA hits, send the kept DOIs to the Harvest queue |
| 1 | Claude + KMDS | OA license hard-gate, then Claude / Gemini stream-extracts KMDS JSON from the PDF (paper labels like `Fig. 4a` / `fig4-a` preserved end-to-end) |
| 2 | Paper → wpd-auto | Pick detected figures (panel-aware labels editable per thumbnail), auto-register each as a wpd-auto project. Series names come from KMDS `sample_markers` via color+shape match, then from `samples[].name` for unresolved ones (no more `triangle #644` noise) |
| 3 | wpd-auto iframe | Human reviews / fixes axes and points (iframe on NIMS production, or the local dev_proxy proxy for the PR-only Delete Selected Datasets checkbox) |
| 3.5 | Paper → wpd-auto | Per-graph unit sources (axis_label vs caption vs body), ⚠ flag on disagreements |
| 4 | Paper → wpd-auto | Bulk-pull data back into one DataFrame keyed by panel label (`"Fig. 4a"` et al). sample_name overwritten with KMDS canonical. Per-series x,y CSV ready for SD2 paste |
| 4.1 | Paper → wpd-auto | Per-series KMDS-sample assignment UI (color-match + manual override) |
| 4.5 | Paper → wpd-auto | **Starrydata canonical unit conversion** via Pint `.to(target)` with `kmds_vocab.unit_of(quantity)` as the target (µV/K for Seebeck, mA·h/g for specific capacity, …). Falls back to SI base when no canonical is known |
| — | データブラウザ | Browse the per-user DuckDB + `🧾 作業ログ` (extraction_log: who did what and when) |
| — | — | Session cache (`~/Documents/FigHarvest/session_cache/<user>/<pdf_hash>.json`) — reupload the same PDF and labels / pids / KMDS / Pulled df all come back |
| — | sidebar (opt-in) | Private GitHub mirror of the session cache per paper (bridge until starryai consolidation) |

Everything lives in `~/Documents/FigHarvest/`:
`<user>.duckdb` (papers + samples + measurements + curve_points + extraction_log)
and `session_cache/<user>/*.json` (per-paper working state).
No cloud writes happen without the opt-in GitHub mirror.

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
   - `.strip()` 済なので末尾改行による `invalid x-api-key` にならない
   - env `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` からの自動読込にも対応
3. **🔗 wpd-auto バックエンド**: 2 択

| モード | iframe URL / API URL | 用途 |
|---|---|---|
| **NIMS production** | 両方とも `http://starryai.nims.go.jp/wpd-auto/` | NIMS 本番をそのまま使う。Delete Selected Datasets 等 PR 機能は使えないが追加プロセス不要 |
| **ローカル proxy (PR 機能あり)** | 両方とも `http://localhost:8080/wpd-auto/` | 下記 `dev_proxy.py` 起動が前提。ローカル dist (PR 版) 配信 + NIMS backend へ同一オリジンで中継 |

4. **☁️ GitHub バックアップ** (任意): PAT を貼ると KMDS JSON / Pulled CSV
   / session.json / meta.json が自分の private repo に自動 push される
   個人向けバックアップ。チーム集約は starryai 移行時に WS 側で行う
   予定。無くても動作に影響なし

これで Paper → wpd-auto タブに PDF をドロップすれば解析開始できます。
OA (CC BY / CC0) でない論文は商用 LLM への送信が **hard block** されます
— arXiv preprint があれば Scopus Filter ページの arXiv fallback で探すか、
別ソース (sciengine 等) で OA 版の DOI を再入力してください。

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
- **モード** → `ローカル proxy (PR 機能あり)` を選ぶだけ
- URL はこのモードに固定されているので手入力不要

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
- **Claude で `invalid x-api-key` (HTTP 401)**: サイドバーのキー欄を
  完全に空にしてから貼り直し。それでも失効なら
  <https://console.anthropic.com/settings/keys> で再発行
- **Claude で `ConnectionResetError`**: 大きい PDF + NIMS proxy の
  長時間 TLS セッション切断。コード側で streaming + retry 済みなので
  数回自動復帰、4 回失敗なら PDF サイズを下げる (`gs -dPDFSETTINGS=/ebook`)
- **wpd-auto iframe に "Saving on the server is off"**: ローカル
  proxy モード選択時に `dev_proxy.py` が起動していない。launchd 登録
  済なら `launchctl list | grep jp.nims` で PID 確認
- **LineFormer load failed (mmcv/torch)**: 旧ワークフロー専用なので
  現行の Paper → wpd-auto / Claude + KMDS には無影響。サイドバーには
  出ないが、サーバログには残る
- **その他**: この README の下部 (英語) にも記述あり、または
  チーム Slack / GitHub issue で質問してください

### セキュリティメモ

- **OA 限定**: CC BY / CC0 でない論文は Claude / Gemini への送信が
  hard block されます (`consent = False` 強制)
- **API キー**: `st.session_state["_ai_key"]` にのみ、ディスクには
  書きません。`strip()` 済なので改行による false 401 なし
- **DB**: `~/Documents/FigHarvest/<user>.duckdb` に per-user 分離
- **session_cache**: 同じく per-user 分離
  (`~/Documents/FigHarvest/session_cache/<user>/`)
- **作業ログ**: `extraction_log` テーブル (データブラウザの 🧾
  作業ログ expander) に append-only
- **GitHub mirror** (opt-in): PAT は session のみ、repo は private
  推奨。OA 以外の論文 PDF は push されない (CrossRef で事前判定)
- **Streamlit bind アドレス**: `127.0.0.1` のみ (`run.sh` / plist 両方)
  — 同じ Wi-Fi 上の他人から到達不可

---

## Prerequisites (technical details)

| Thing | Why | Where |
|-------|-----|-------|
| `LineFormer` conda env (Python 3.8) | Streamlit app + pint + duckdb + opencv + requests | `conda create -n LineFormer python=3.8 && pip install -r requirements.txt` |
| wpd-auto backend | Figure digitization in Steps 2-4 is server-side at `http://starryai.nims.go.jp/wpd-auto/` | NIMS intranet only |
| Claude / Gemini API key | Claude+KMDS tab calls one of them to stream KMDS JSON out of a PDF | Sidebar (session-only, never written to disk); optional env var `ANTHROPIC_API_KEY` / `GEMINI_API_KEY` |
| NIMS CA bundle + proxy | Required when running on NIMS LAN — launchd / systemd units need `HTTPS_PROXY=http://proxyout.nims.go.jp:8888` and `REQUESTS_CA_BUNDLE=~/Documents/nims_combined_cacert.pem` | See the launchd plist template above |
| LineFormer / ChartDete weights | **Not needed** — removed from the UI. The old Single-image and PDF Gallery tabs are gone; wpd-auto backend does the digitization | — |

GitHub mirror (optional, sidebar):
- A GitHub Classic PAT with `repo` scope on your private backup repo.
- Fine-grained PATs work too but need the org admin to approve access
  on organization-owned repos. See the sidebar "接続テスト" button
  for diagnostics.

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
the sidebar 👤 ユーザー input) with five tables:

```
papers          (doi, title, journal, year, authors_json, abstract,
                 source_json, ingested_at)
samples         (paper_doi, sample_local_id, name, mixing_type,
                 components_json, process_json, description)
measurements    (paper_doi, sample_local_id, fig, page, series_label,
                 prop_x, unit_x, prop_y, unit_y,
                 kmds_figure_id, kmds_graph_id, n_points,
                 figure_image BLOB, edited_by_user BOOLEAN,
                 ingested_at)
curve_points    (paper_doi, sample_local_id, fig, series_label,
                 point_order, x, y)
extraction_log  (ts, user, action, doi, license_status, provider, model,
                 pdf_name, pdf_hash, details JSON, client_user)
```

`extraction_log` is the append-only audit trail viewable from the
データブラウザ tab (🧾 作業ログ expander). Events recorded:

| action | when |
|---|---|
| `license_blocked` | OA gate rejected the DOI (dedup'd per (doi, status) within one session) |
| `ai_extract_ok` / `ai_extract_fail` | Claude / Gemini extraction done or failed |
| `wpd_auto_create` | Step 2 batch posted figures to wpd-auto |
| `wpd_auto_pull` | Step 4 pulled wpd-auto results back |
| `db_ingest` | Step 📥 wrote the paper into the DuckDB |

`client_user` is reserved for a future authenticated deployment (nginx
basic auth or NIMS SSO surfaces a trusted identity); for now it equals
`user`.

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

## Unit conversion

Step 4.5 converts every pulled `(x, y)` into the **Starrydata2 canonical
unit for the property** — not just the SI base — so Section 5's overlay
and any downstream DB query lines up with SD2's stored values.

For each axis:
1. Read `axis.quantity` from KMDS (e.g. `Seebeck coefficient`).
2. `kmds_vocab.unit_of(quantity)` returns the canonical unit from the
   KMDS schema (e.g. `µV K⁻¹` for Seebeck, `mA h g⁻¹` for specific
   capacity, `mA cm⁻²` for current density).
3. `_to_canonical()` calls Pint `Quantity(v, raw).to(target)` to get
   the numeric factor (`V/K → µV/K` multiplies by 1e6, `W/m/K² → µW/cm/K²`
   by 1e4, `C → mA h` by 1/3.6, …).
4. When no canonical is known for that property, falls back to
   `_to_si()` (Pint `to_base_units()`) so the value still has a
   well-defined dimension.

Handled specifically:

- **KMDS TeX notation** → Pint-parseable (`mu V K^{-1}` → `uV * K**-1`;
  `W m^{-1} K^{-1}` → `W * m**-1 * K**-1`; `mu Omega cm` → `uohm * cm`).
- **`µ` (U+00B5)** collapsed into the next token so Pint doesn't
  decode `µ V K^-1` as `micron * volt / kelvin`.
- **`emu`** as a custom unit: `1e-3 A·m²` (matches SD2).
- **CGS electromagnetic units** (Oe / kOe / G / kG) intercepted before
  Pint so conversions yield A/m or T, not CGS-Gaussian pseudo-SI.
- **Non-physical labels** (`arb. u.`, `a.u.`, `-`, empty) → dimensionless.
- **`%`** → `0.01 dimensionless`.

The conversion table shown in the UI (quantity x / unit x (raw) / unit x
(canonical) / unit x (変換後)) warns via ⚠️ when `fig_num` can't be
matched to any KMDS figure, listing the KMDS-side figure ids so you can
spot the mismatch.

## File map

```
src/
  FigHarvest.py                      Streamlit app (tabs, UI, pipeline glue)
  ald_db.py                          DuckDB local accumulator + ingest() + log_action()
  pdf_figures.py                     PDF figure extraction
  chartdete_infer.py                 ChartDete + EasyOCR axis detection (legacy)
  marker_extractor.py                Scatter-marker extraction helpers
  starrydata3_client.py              Starrydata3 upload client (CLI only)
  kmds_vocab.py                      KMDS vocabulary lookup / extension
  kmds_editor.py                     Flatten / edit / re-nest KMDS records
  kmds_parallel.py                   Parallel KMDS extraction orchestrator
  vlm_verifier.py                    VLM-based KMDS field verifier
  license_utils.py                   CrossRef / Unpaywall / arXiv helpers (shared with Scopus_Filter)
  github_sync.py                     Optional private-repo mirror (opt-in sidebar)
  extraction_prompt.md               Prompt for Claude/Gemini KMDS extraction
  publication_extension_v15.2.5_nullable.json
                                     KMDS extension schema (fork-local)
  ncmrd_schema_tanaka.json           Base KMDS schema (for vocab lookup)
  kmds_v15.2.4_nullable.json         Base KMDS schema (for parallel extractor)
  kmds_vocab_extensions.json         Local vocabulary extensions
  kmds_viewer.html                   Standalone KMDS JSON viewer
  mineru_runner/                     MinerU wrapper for panel-split layout
  mineru_layout/                     Shared bbox / layout helpers
  pages/
    Scopus_Filter.py                 Scopus CSV classifier + OA filter + arXiv fallback
.github/
  workflows/aggregate-all-data.yml   user/** → all_data/ consolidation (when GitHub mirror is on)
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
