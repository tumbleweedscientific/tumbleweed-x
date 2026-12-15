#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION_NAME="${TMUX_SESSION:-tumbleweed-dl}"
UV_BIN="${UV_BIN:-$(command -v uv || echo "$HOME/.local/bin/uv")}"

mkdir -p "$REPO_ROOT/logs" "$REPO_ROOT/data"

# Bootstrap lightweight .venv with download dependencies if missing
if [[ ! -x "$REPO_ROOT/.venv/bin/python" ]]; then
  echo "[setup] Creating .venv via uv..."
  "$UV_BIN" venv --python 3.12 "$REPO_ROOT/.venv"
fi

if ! "$REPO_ROOT/.venv/bin/python" -c "import huggingface_hub, datasets, pyarrow, requests, tqdm" 2>/dev/null; then
  echo "[setup] Installing download dependencies into .venv..."
  "$UV_BIN" pip install --python "$REPO_ROOT/.venv/bin/python" \
    "huggingface_hub[hf_transfer]" "hf-xet" "datasets>=3.0.0" pyarrow requests tqdm
fi

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "[tmux] Session '$SESSION_NAME' already exists. Attach with: tmux attach -t $SESSION_NAME"
  exit 0
fi

# Pass arguments cleanly without fragile nested quote expansion
tmux new-session -d -s "$SESSION_NAME" \
  bash -c '
    REPO_ROOT="$1"
    shift
    export PATH="$HOME/.local/bin:$PATH"
    export PYTHONUNBUFFERED=1
    cd "$REPO_ROOT"
    "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/scripts/download_assets.py" "$@"
    rc=$?
    echo ""
    echo "[tumbleweed-dl] Download finished (exit=$rc). Log: $REPO_ROOT/logs/download.log"
    exec bash
  ' _ "$REPO_ROOT" "$@"

echo "[tmux] Started download session '$SESSION_NAME'."
echo "  - Attach live view : tmux attach -t $SESSION_NAME"
echo "  - Tail log file    : tail -f $REPO_ROOT/logs/download.log"
