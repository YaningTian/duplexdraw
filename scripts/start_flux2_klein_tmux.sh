#!/usr/bin/env bash
set -euo pipefail

# Usage: conda activate duplexdraw && bash scripts/start_flux2_klein_tmux.sh
if ! command -v tmux >/dev/null 2>&1; then
    echo 'tmux is missing: conda install -c conda-forge tmux' >&2
    exit 1
fi
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${TMUX_SESSION:-duplexdraw-flux2}"
LOG_FILE="${DOWNLOAD_LOG:-$PROJECT_ROOT/download_flux2_klein.log}"
PYTHON_BIN="${PYTHON_BIN:-$(python -c 'import sys; print(sys.executable)')}"
MODELS_DIR="${MODELS_DIR:-/disk/yaningtian/models}"
RETRY_SECONDS="${RETRY_SECONDS:-30}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Session '$SESSION' already running; attach: tmux attach -t $SESSION"
    exit 0
fi
mkdir -p "$(dirname "$LOG_FILE")"
# Quote all values and retain progress in tmux AND a persistent log.
printf -v command 'export PYTHON_BIN=%q MODELS_DIR=%q RETRY_SECONDS=%q HF_ENDPOINT=%q; set -o pipefail; bash %q 2>&1 | tee -a %q' \
    "$PYTHON_BIN" "$MODELS_DIR" "$RETRY_SECONDS" "$HF_ENDPOINT" \
    "$PROJECT_ROOT/scripts/download_flux2_klein.sh" "$LOG_FILE"
printf -v wrapped 'bash -lc %q' "$command"
tmux new-session -d -s "$SESSION" "$wrapped"
echo "Started tmux session: $SESSION"
echo "Progress: tmux attach -t $SESSION"
echo "Log:      tail -f '$LOG_FILE'"
echo "Detach:   Ctrl+B, then D"
echo "Stop:     tmux kill-session -t $SESSION"
