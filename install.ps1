# FigHarvest ワンコマンド install スクリプト (Windows 10/11)
#
# 使い方 (PowerShell):
#   iwr https://raw.githubusercontent.com/starrydata/FigHarvest/feature/v0.9-flet-upgrade/install.ps1 | iex
# もしくは:
#   git clone https://github.com/starrydata/FigHarvest.git
#   cd FigHarvest
#   .\install.ps1
#
# 何をするか:
#   1. winget (Windows 10 1809+ 標準) を使う
#   2. git / miniforge (conda) を揃える
#   3. ~\Documents\FigHarvest に clone (既にあれば pull)
#   4. conda env 'LineFormer' を作って pip install
#   5. 起動方法を表示
#
# 再実行しても壊れません (idempotent)。初回は 15-20 分。

$ErrorActionPreference = "Stop"

$RepoUrl   = if ($env:REPO_URL)   { $env:REPO_URL }   else { "https://github.com/starrydata/FigHarvest.git" }
$RepoDir   = if ($env:REPO_DIR)   { $env:REPO_DIR }   else { Join-Path $HOME "Documents\FigHarvest" }
$EnvName   = if ($env:ENV_NAME)   { $env:ENV_NAME }   else { "LineFormer" }
$PythonVer = if ($env:PYTHON_VER) { $env:PYTHON_VER } else { "3.8" }
$Branch    = if ($env:BRANCH)     { $env:BRANCH }     else { "feature/v0.9-flet-upgrade" }

function Say  ($msg) { Write-Host ""; Write-Host "▶ $msg" -ForegroundColor Cyan }
function Warn ($msg) { Write-Host ""; Write-Host "⚠ $msg" -ForegroundColor Yellow }
function Die  ($msg) { Write-Host ""; Write-Host "✖ $msg" -ForegroundColor Red; exit 1 }

# ── 1. winget ──────────────────────────────────────────
if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    Die "winget が見つかりません。Windows 10 (1809+) または Windows 11 でこのスクリプトを実行してください。"
}
Say "winget: $(winget --version)"

# ── 2. git ─────────────────────────────────────────────
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Say "git をインストール…"
    winget install --id Git.Git -e --silent --accept-source-agreements --accept-package-agreements
    # 新しくインストールされた git を今のセッションの PATH に通す
    $env:Path = "C:\Program Files\Git\cmd;$env:Path"
}
Say "git: $(git --version)"

# ── 3. miniforge (conda) ───────────────────────────────
$CondaExe = Join-Path $HOME "miniforge3\Scripts\conda.exe"
$CondaHook = Join-Path $HOME "miniforge3\shell\condabin\conda-hook.ps1"

if (-not (Test-Path $CondaExe)) {
    Say "miniforge をインストール (CondaForge.Miniforge3)…"
    winget install --id CondaForge.Miniforge3 -e --silent --accept-source-agreements --accept-package-agreements
    if (-not (Test-Path $CondaExe)) {
        Die "miniforge のインストール後も conda.exe が見つかりません: $CondaExe"
    }
}
Say "conda: $(& $CondaExe --version)"

# conda の PowerShell フックを読み込む (今のセッションのみ)
if (Test-Path $CondaHook) {
    & $CondaHook | Out-Null
} else {
    Warn "conda-hook.ps1 が見つかりません: $CondaHook — conda activate が今のセッションでは動かない可能性あり"
}

# ── 4. repo clone / pull ───────────────────────────────
if (-not (Test-Path (Join-Path $RepoDir ".git"))) {
    Say "FigHarvest を $RepoDir に clone…"
    New-Item -ItemType Directory -Force -Path (Split-Path $RepoDir) | Out-Null
    git clone -b $Branch $RepoUrl $RepoDir
} else {
    Say "$RepoDir を最新版に更新…"
    git -C $RepoDir fetch origin $Branch
    git -C $RepoDir checkout $Branch
    git -C $RepoDir pull origin $Branch
}

# ── 5. conda env ───────────────────────────────────────
$envListRaw = & $CondaExe env list
$envExists = $envListRaw -split "`n" | ForEach-Object { ($_ -split "\s+")[0] } | Where-Object { $_ -eq $EnvName }
if ($envExists) {
    Say "既存の conda env '$EnvName' を使います。"
} else {
    Say "conda env '$EnvName' を作成 (約 1 分)…"
    & $CondaExe create -n $EnvName "python=$PythonVer" -y
}

# ── 6. pip install ─────────────────────────────────────
Say "Python 依存をインストール (初回 10-15 分)…"
$EnvPip = Join-Path $HOME "miniforge3\envs\$EnvName\Scripts\pip.exe"
if (-not (Test-Path $EnvPip)) {
    Die "pip.exe が見つかりません: $EnvPip"
}
& $EnvPip install --upgrade pip

$ReqFile = Join-Path $RepoDir "requirements.txt"
if (Test-Path $ReqFile) {
    try {
        & $EnvPip install -r $ReqFile
    } catch {
        Warn "一部インストールに失敗。README の 'Prerequisites' を参照して個別対応してください。"
    }
} else {
    Warn "requirements.txt が見つかりません。手動 pip install が必要です。"
}

# ── 7. 完了メッセージ ──────────────────────────────────
Write-Host ""
Write-Host "✅ インストール完了" -ForegroundColor Green
Write-Host ""
Write-Host "起動するには:"
Write-Host ""
Write-Host "  powershell -ExecutionPolicy Bypass -File $RepoDir\run.ps1"
Write-Host ""
Write-Host "または Miniforge Prompt を開いて:"
Write-Host ""
Write-Host "  conda activate $EnvName"
Write-Host "  cd $RepoDir"
Write-Host "  streamlit run src/FigHarvest.py --server.port 8502 --server.address 127.0.0.1"
Write-Host ""
Write-Host "ブラウザで http://localhost:8502/ を開きます。"
