#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION_NAME="${TMUX_SESSION:-tumbleweed-dl}"
UV_BIN="${UV_BIN:-$(command -v uv || echo "$HOME/.local/bin/uv")}"

RESTART=0
PASS_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--restart" ]]; then
    RESTART=1
  else
    PASS_ARGS+=("$arg")
  fi
done

mkdir -p "$REPO_ROOT/logs" "$REPO_ROOT/data"

# Bootstrap lightweight .venv with download dependencies if missing
if [[ ! -x "$REPO_ROOT/.venv/bin/python" ]]; then
  echo "[setup] Creating .venv via uv..."
  "$UV_BIN" venv --python 3.12 "$REPO_ROOT/.venv"
fi

if ! "$REPO_ROOT/.venv/bin/python" -c "import huggingface_hub, datasets, pyarrow, requests, tqdm" 2>/dev/null; then
  echo "[setup] Installing download dependencies into .venv..."
  "$UV_BIN" pip install --python "$REPO_ROOT/.venv/bin/python" \
    "huggingface_hub" "hf-xet" "datasets>=3.0.0" pyarrow requests tqdm
fi

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  if [[ "$RESTART" -eq 1 ]]; then
    echo "[tmux] Killing existing session '$SESSION_NAME'..."
    tmux kill-session -t "$SESSION_NAME"
  else
    echo "[tmux] Session '$SESSION_NAME' already exists. Attach with: tmux attach -t $SESSION_NAME (or pass --restart)"
    exit 0
  fi
fi

# Start detached tmux session cleanly without ephemeral per-command proxy/cert leaks
tmux new-session -d -s "$SESSION_NAME" \
  bash -c '
    REPO_ROOT="$1"
    shift
    export PATH="$HOME/.local/bin:$PATH"
    export PYTHONUNBUFFERED=1

    # Strip ephemeral /tmp/proxy_cert_*.pem wrapper env that expires after launcher exits
    if [[ "${SSL_CERT_FILE:-}" == /tmp/proxy_cert_*.pem || "${REQUESTS_CA_BUNDLE:-}" == /tmp/proxy_cert_*.pem ]]; then
      unset SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE AWS_CA_BUNDLE PIP_CERT GIT_SSL_CAINFO NODE_EXTRA_CA_CERTS GRPC_DEFAULT_SSL_ROOTS_FILE_PATH
      unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
    fi

    # Also clean any stale CA paths that do not exist on disk
    for v in SSL_CERT_FILE SSL_CERT_DIR REQUESTS_CA_BUNDLE CURL_CA_BUNDLE AWS_CA_BUNDLE PIP_CERT GIT_SSL_CAINFO NODE_EXTRA_CA_CERTS; do
      val="${!v:-}"
      if [[ -n "$val" && ! -e "$val" ]]; then
        unset "$v"
      fi
    done

    cd "$REPO_ROOT"
    "$REPO_ROOT/.venv/bin/python" "$REPO_ROOT/scripts/download_assets.py" "$@"
    rc=$?
    echo ""
    echo "[tumbleweed-dl] Download finished (exit=$rc). Log: $REPO_ROOT/logs/download.log"
    exec bash
  ' _ "$REPO_ROOT" "${PASS_ARGS[@]}"

echo "[tmux] Started download session '$SESSION_NAME'."
echo "  - Attach live view : tmux attach -t $SESSION_NAME"
echo "  - Tail log file    : tail -f $REPO_ROOT/logs/download.log"
