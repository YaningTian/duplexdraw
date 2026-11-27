#!/usr/bin/env bash
set -euo pipefail

# Run with `bash scripts/download_models.sh` (foreground), or launch via
# `bash scripts/start_download_tmux.sh` (detached tmux session).
PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
MODELS_DIR="${MODELS_DIR:-/disk/yaningtian/models}"
RETRY_SECONDS="${RETRY_SECONDS:-30}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_ENDPOINT
# The large FunASR checkpoints are regular Git-LFS files. Plain HTTP is more
# reliable when the optional Xet/CAS reconstruction service is unavailable.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

mkdir -p "$MODELS_DIR"
HF_BIN="$(dirname "$PYTHON_BIN")/hf"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

# Probe the actual model repository on HF, not an unrelated public website.
hf_online() {
  "$PYTHON_BIN" - <<'PY'
import os
import sys
import urllib.request
base = os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
url = base + '/api/models/funasr/paraformer-zh-streaming'
try:
    with urllib.request.urlopen(url, timeout=10) as response:
        sys.exit(0 if 200 <= response.status < 400 else 1)
except Exception:
    sys.exit(1)
PY
}

wait_for_network() {
  until hf_online; do
    log "Cannot reach Hugging Face. Waiting ${RETRY_SECONDS}s; will retry automatically..."
    sleep "$RETRY_SECONDS"
  done
}

retry_command() {
  local label="$1"
  shift
  while true; do
    wait_for_network
    log "Starting: $label"
    if "$@"; then
      log "Completed: $label"
      return 0
    fi
    log "Failed or connection interrupted: $label. Retrying in ${RETRY_SECONDS}s..."
    sleep "$RETRY_SECONDS"
  done
}

retry_command 'Install/update huggingface_hub' \
  "$PYTHON_BIN" -m pip install -U huggingface_hub

if [[ ! -x "$HF_BIN" ]]; then
  log "ERROR: hf CLI not found at $HF_BIN after installing huggingface_hub."
  exit 1
fi

retry_command 'funasr/paraformer-zh-streaming' \
  "$HF_BIN" download funasr/paraformer-zh-streaming \
  --local-dir "$MODELS_DIR/paraformer-zh-streaming"

retry_command 'funasr/paraformer-zh' \
  "$HF_BIN" download funasr/paraformer-zh \
  --local-dir "$MODELS_DIR/paraformer-zh"

retry_command 'funasr/fsmn-vad' \
  "$HF_BIN" download funasr/fsmn-vad \
  --local-dir "$MODELS_DIR/fsmn-vad"

retry_command 'funasr/ct-punc' \
  "$HF_BIN" download funasr/ct-punc \
  --local-dir "$MODELS_DIR/ct-punc"

retry_command 'FunAudioLLM/SenseVoiceSmall' \
  "$HF_BIN" download FunAudioLLM/SenseVoiceSmall \
  --local-dir "$MODELS_DIR/SenseVoiceSmall"

retry_command 'black-forest-labs/FLUX.2-klein-4B' \
  "$HF_BIN" download black-forest-labs/FLUX.2-klein-4B \
  --local-dir "$MODELS_DIR/flux2-klein-4b"

log "All models downloaded to $MODELS_DIR"
log 'Set ASR_MODEL and IMAGE_MODEL to these local paths when starting the app.'
