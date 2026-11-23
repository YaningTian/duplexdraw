#!/usr/bin/env bash
set -euo pipefail

if ! command -v tmux >/dev/null 2>&1; then
  echo 'Error: tmux is not installed (conda install -c conda-forge tmux).' >&2
  exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${TMUX_SESSION:-duplexdraw-models}"
LOG_FILE="${DOWNLOAD_LOG:-$PROJECT_ROOT/download_models.log}"
PYTHON_BIN="${PYTHON_BIN:-$(python -c 'import sys; print(sys.executable)')}"
MODELS_DIR="${MODELS_DIR:-/disk/yaningtian/models}"
RETRY_SECONDS="${RETRY_SECONDS:-30}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists. Use: tmux attach -t $SESSION"
  exit 0
fi

# Quote every path so spaces and special characters are safe in the tmux shell.
printf -v cmd 'PYTHON_BIN=%q MODELS_DIR=%q RETRY_SECONDS=%q HF_ENDPOINT=%q bash %q 2>&1 | tee -a %q' \
  "$PYTHON_BIN" "$MODELS_DIR" "$RETRY_SECONDS" "$HF_ENDPOINT" \
  "$PROJECT_ROOT/scripts/download_models.sh" "$LOG_FILE"

tmux new-session -d -s "$SESSION" "$cmd"
echo "Started detached tmux session: $SESSION"
echo "Watch:  tmux attach -t $SESSION"
echo "Log:    tail -f '$LOG_FILE'"
echo "Stop:   tmux kill-session -t $SESSION"
