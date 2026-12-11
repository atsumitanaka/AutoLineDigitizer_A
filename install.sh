#!/usr/bin/env bash
# FigHarvest ワンコマンド install スクリプト (macOS / Linux)
#
# 使い方:
#   curl -fsSL https://raw.githubusercontent.com/starrydata/FigHarvest/feature/v0.9-flet-upgrade/install.sh | bash
# もしくは:
#   git clone https://github.com/starrydata/FigHarvest.git && cd FigHarvest && ./install.sh
#
# 何をするか:
#   1. Homebrew があれば使う (無ければ案内)
#   2. git / miniforge (conda) を揃える
#   3. ~/Documents/FigHarvest に clone (既にあれば pull)
#   4. conda env 'LineFormer' を作って pip install
#   5. 起動方法を表示
#
# 再実行しても壊れないように (idempotent) 書いています。
# 初回: 15-20 分 (miniforge + pip 依存の DL が重い)、再実行: 1-2 分。

set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/starrydata/FigHarvest.git}"
REPO_DIR="${REPO_DIR:-$HOME/Documents/FigHarvest}"
ENV_NAME="${ENV_NAME:-LineFormer}"
PYTHON_VER="${PYTHON_VER:-3.8}"
BRANCH="${BRANCH:-feature/v0.9-flet-upgrade}"

say()  { echo ""; echo "▶ $*"; }
warn() { echo ""; echo "⚠ $*" >&2; }
die()  { echo ""; echo "✖ $*" >&2; exit 1; }

# ── 1. Homebrew ─────────────────────────────────────────
if ! command -v brew >/dev/null 2>&1; then
    warn "Homebrew が見つかりません。"
    echo "   ターミナルで下記を実行してからもう一度 install.sh を走らせてください:"
    echo ""
    echo '   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
    echo ""
    die "Homebrew 未インストール"
fi
say "Homebrew: $(brew --version | head -1)"

# ── 2. git ──────────────────────────────────────────────
if ! command -v git >/dev/null 2>&1; then
    say "git をインストール…"
    brew install git
fi
say "git: $(git --version)"

# ── 3. miniforge (conda) ────────────────────────────────
# Miniforge の既定インストール先は複数ある。順に探して見つかったものを使う。
CONDA_SH=""
for p in \
    "$HOME/miniforge3/etc/profile.d/conda.sh" \
    "/opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh" \
    "/usr/local/Caskroom/miniforge/base/etc/profile.d/conda.sh" \
    "$HOME/miniconda3/etc/profile.d/conda.sh"; do
    if [ -f "$p" ]; then CONDA_SH="$p"; break; fi
done

if [ -z "$CONDA_SH" ]; then
    say "miniforge (conda) をインストール…"
    brew install --cask miniforge
    for p in \
        "/opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh" \
        "/usr/local/Caskroom/miniforge/base/etc/profile.d/conda.sh"; do
        if [ -f "$p" ]; then CONDA_SH="$p"; break; fi
    done
    [ -n "$CONDA_SH" ] || die "miniforge のインストール後も conda.sh が見つかりません。手動で ~/.zshrc に conda の init を追加してください。"
fi

# shellcheck disable=SC1090
source "$CONDA_SH"
say "conda: $(conda --version)"

# ── 4. repo clone / pull ────────────────────────────────
if [ ! -d "$REPO_DIR/.git" ]; then
    say "FigHarvest を $REPO_DIR に clone…"
    mkdir -p "$(dirname "$REPO_DIR")"
    git clone -b "$BRANCH" "$REPO_URL" "$REPO_DIR"
else
    say "$REPO_DIR を最新版に更新…"
    git -C "$REPO_DIR" fetch origin "$BRANCH"
    git -C "$REPO_DIR" checkout "$BRANCH"
    git -C "$REPO_DIR" pull origin "$BRANCH"
fi

# ── 5. conda env ────────────────────────────────────────
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    say "既存の conda env '$ENV_NAME' を使います。"
else
    say "conda env '$ENV_NAME' を作成 (約 1 分)…"
    conda create -n "$ENV_NAME" "python=$PYTHON_VER" -y
fi

# ── 6. pip install ──────────────────────────────────────
say "Python 依存をインストール (初回 10-15 分)…"
conda activate "$ENV_NAME"
pip install --upgrade pip
if [ -f "$REPO_DIR/requirements.txt" ]; then
    pip install -r "$REPO_DIR/requirements.txt" || warn "一部インストールに失敗。README の 'Prerequisites' を参照して個別対応してください。"
else
    warn "requirements.txt が見つかりません。手動 pip install が必要です。"
fi

# ── 7. 完了メッセージ ───────────────────────────────────
echo ""
echo "✅ インストール完了"
echo ""
echo "起動するには:"
echo ""
echo "  bash $REPO_DIR/run.sh"
echo ""
echo "または手動:"
echo ""
echo "  conda activate $ENV_NAME"
echo "  cd $REPO_DIR"
echo "  streamlit run src/FigHarvest.py --server.port 8502 --server.address 127.0.0.1"
echo ""
echo "ブラウザで http://localhost:8502/ を開きます。"
