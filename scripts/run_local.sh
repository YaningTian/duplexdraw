#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# .env supplies defaults only. Values explicitly exported by the caller (for
# example `MOCK_MODE=0 PORT=8768 bash scripts/run_local.sh`) must win.
CONFIG_KEYS=(
    PROGRESSIVE_RENDER IMAGE_COMPILE IMAGE_WARMUP
    MOCK_MODE ASR_DEVICE ASR_MODEL ASR_HUB ASR_OUTPUT_MODE
    ASR_2PASS ASR_2PASS_REQUIRED ASR_FINAL_MODEL ASR_FINAL_VAD_MODEL
    ASR_PUNC_MODEL ASR_FINAL_DEVICE ASR_MIN_FINAL_CONFIDENCE
    ASR_SENSEVOICE_ENABLED ASR_SENSEVOICE_MODEL ASR_SENSEVOICE_DEVICE
    ASR_SENSEVOICE_WARMUP ASR_SENSEVOICE_REQUIRED ASR_FINAL_BACKEND
    ASR_FINALIZATION_TIMEOUT_MS
    ASR_MAX_UTTERANCE_SECONDS AUDIO_PREROLL_MS
    IMAGE_BACKEND IMAGE_MODEL IMAGE_DEVICE IMAGE_WIDTH IMAGE_HEIGHT IMAGE_STEPS
    IMAGE_GUIDANCE_SCALE FLUX_CPU_OFFLOAD SEED
    SCENE_LLM_BASE_URL SCENE_LLM_API_KEY SCENE_LLM_MODEL SCENE_LLM_TIMEOUT_SECONDS
    SPEECH_END_MS MAX_PENDING_MS SEMANTIC_STABLE_MS SEMANTIC_QUEUE_MAX
    TRANSCRIPT_MAX_CHARS SEMANTIC_LEDGER_MAX
    TURN_STATE_URL TURN_STATE_TIMEOUT_MS
    RENDER_DEBOUNCE_MS SESSION_TTL_SECONDS HOST PORT
)
declare -A CALLER_VALUE=()
declare -A CALLER_SET=()
for key in "${CONFIG_KEYS[@]}"; do
    if [[ -v $key ]]; then
        CALLER_SET["$key"]=1
        CALLER_VALUE["$key"]="${!key}"
    fi
done
if [[ -f .env ]]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi
for key in "${CONFIG_KEYS[@]}"; do
    if [[ -v "CALLER_SET[$key]" ]]; then
        export "$key=${CALLER_VALUE[$key]}"
    fi
done

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Python not found. Activate the DuplexDraw environment or set PYTHON_BIN." >&2
    exit 1
fi
if ! "$PYTHON_BIN" -c 'import fastapi, uvicorn, PIL' >/dev/null 2>&1; then
    echo "Dependencies missing. Run: $PYTHON_BIN -m pip install -r requirements.txt" >&2
    exit 1
fi

if [[ "${MOCK_MODE:-0}" != "1" ]]; then
    [[ -d "${ASR_MODEL:-/disk/yaningtian/models/paraformer-zh-streaming}" ]] || {
        echo "ASR model directory is missing." >&2; exit 1;
    }
    if [[ "${ASR_2PASS:-1}" == "1" && "${ASR_2PASS_REQUIRED:-1}" == "1" ]]; then
        for model_dir in \
            "${ASR_FINAL_MODEL:-/disk/yaningtian/models/paraformer-zh}" \
            "${ASR_FINAL_VAD_MODEL:-/disk/yaningtian/models/fsmn-vad}" \
            "${ASR_PUNC_MODEL:-/disk/yaningtian/models/ct-punc}"; do
            [[ -f "$model_dir/model.pt" ]] || {
                echo "Required 2-pass ASR weight is missing: $model_dir/model.pt" >&2
                exit 1
            }
        done
    fi
    [[ -f "${IMAGE_MODEL:-/disk/yaningtian/models/flux2-klein-4b}/model_index.json" ]] || {
        echo "Image model is missing or incomplete." >&2; exit 1;
    }
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
exec "$PYTHON_BIN" -m uvicorn app.server:app --host "$HOST" --port "$PORT"
