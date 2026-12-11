#!/usr/bin/env bash
# FigHarvest 起動スクリプト (macOS / Linux)
#
# 使い方:
#   bash ~/Documents/FigHarvest/run.sh
#
# ブラウザで http://localhost:8502/ を開きます。
# 停止するには Ctrl+C。

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ENV_NAME:-LineFormer}"
PORT="${PORT:-8502}"
ADDRESS="${ADDRESS:-127.0.0.1}"  # 127.0.0.1 = 自分の Mac からのみアクセス可

CONDA_SH=""
for p in \
    "$HOME/miniforge3/etc/profile.d/conda.sh" \
    "/opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh" \
    "/usr/local/Caskroom/miniforge/base/etc/profile.d/conda.sh" \
    "$HOME/miniconda3/etc/profile.d/conda.sh"; do
    if [ -f "$p" ]; then CONDA_SH="$p"; break; fi
done

if [ -z "$CONDA_SH" ]; then
    echo "✖ conda が見つかりません。install.sh を先に実行してください。" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "$CONDA_SH"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "✖ conda env '$ENV_NAME' が見つかりません。install.sh を先に実行してください。" >&2
    exit 1
fi

conda activate "$ENV_NAME"
cd "$REPO_DIR"

echo "▶ FigHarvest 起動中… http://$ADDRESS:$PORT/"
echo "  停止: Ctrl+C"
echo ""
exec streamlit run src/FigHarvest.py --server.port "$PORT" --server.address "$ADDRESS"
