#!/usr/bin/env bash
set -euo pipefail

# Worker: automatic wait for network, retry on transient failures, resume HF cache.
# Launch in tmux with scripts/start_flux2_klein_tmux.sh.
PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
MODELS_DIR="${MODELS_DIR:-/disk/yaningtian/models}"
RETRY_SECONDS="${RETRY_SECONDS:-30}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
MODEL_ID="black-forest-labs/FLUX.2-klein-4B"
MODEL_DIR="$MODELS_DIR/flux2-klein-4b"
export HF_ENDPOINT

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
mkdir -p "$MODEL_DIR"

hub_reachable() {
    "$PYTHON_BIN" - <<'PY'
import os, sys, urllib.error, urllib.request
url = os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/') + '/api/models/black-forest-labs/FLUX.2-klein-4B'
headers = {'User-Agent': 'duplexdraw-downloader/1.0'}
token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
if token:
    headers['Authorization'] = 'Bearer ' + token
try:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=12) as response:
        sys.exit(0 if 200 <= response.status < 400 else 1)
except (urllib.error.URLError, TimeoutError, OSError):
    sys.exit(1)
PY
}

wait_for_network() {
    until hub_reachable; do
        log "Hugging Face inaccessible; waiting ${RETRY_SECONDS}s before checking again..."
        sleep "$RETRY_SECONDS"
    done
}

HF_BIN="$(dirname "$PYTHON_BIN")/hf"
while [[ ! -x "$HF_BIN" ]]; do
    wait_for_network
    log 'hf CLI missing. Installing huggingface_hub in the selected Conda Python...'
    if "$PYTHON_BIN" -m pip install -U huggingface_hub; then
        HF_BIN="$(dirname "$PYTHON_BIN")/hf"
    else
        log "pip install failed. Retry in ${RETRY_SECONDS}s..."
        sleep "$RETRY_SECONDS"
    fi
done

log "Model: $MODEL_ID"
log "Destination: $MODEL_DIR"
while true; do
    wait_for_network
    log 'Network reachable; starting/resuming model download...'
    # HF keeps local-dir metadata in .cache/huggingface; retries reuse cached blobs.
    if "$HF_BIN" download "$MODEL_ID" --local-dir "$MODEL_DIR"; then
        if [[ -f "$MODEL_DIR/model_index.json" ]]; then
            log "SUCCESS: model downloaded at $MODEL_DIR"
            log "Use IMAGE_BACKEND=flux2-klein IMAGE_MODEL=$MODEL_DIR when launching DuplexDraw."
            exit 0
        fi
        log 'Download returned success but model_index.json is missing; retrying.'
    else
        log 'Download failed or connection dropped; incomplete files are retained for reuse.'
    fi
    log "Waiting ${RETRY_SECONDS}s before retry..."
    sleep "$RETRY_SECONDS"
done
