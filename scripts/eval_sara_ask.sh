#!/bin/bash
# Evaluate prompted or trained agents on SARA-Ask; results go to results/sara_ask/<split>/<model>/<method>/.
#   Prompted (one sample at the model's recommended sampling):
#     SPLIT=test MODEL=qwen3-8b METHODS=naive,naive_json,soi_prompt scripts/eval_sara_ask.sh
#     SPLIT=test MODEL=gpt-5.6-luna METHODS=naive,soi_prompt scripts/eval_sara_ask.sh      # API model, no server
#   Trained (N_SAMPLES samples at temperature 0.7 into <method>/sample_<i>/):
#     SPLIT=test ADAPTER_NAME=qwen3-8b-soi ADAPTER_PATH=results/checkpoints/grpo/<run>/final METHODS=soi scripts/eval_sara_ask.sh
# Env: SPLIT (train|test|test_subset, default test), METHODS (comma list), MODEL or ADAPTER_NAME+ADAPTER_PATH,
#      N_SAMPLES (trained: 4; 1 with TEMPERATURE=0 writes plain <method>/), TEMPERATURE (trained: 0.7), CONCURRENCY (8),
#      MAX_TURNS (25), N_CASES (default all), START_SERVER=0 to use a server that is already running (SOI_LOCAL_BASE_URL),
#      PORT, VLLM_BIN, ROPE_SCALING.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/serve.sh
command -v swipl > /dev/null || { echo "ERROR: swipl is required for scoring." >&2; exit 1; }

SPLIT="${SPLIT:-test}"
: "${METHODS:?set METHODS, e.g. naive,naive_json,soi_prompt or soi}"
CONCURRENCY="${CONCURRENCY:-8}"
MAX_TURNS="${MAX_TURNS:-25}"
N_CASES="${N_CASES:-}"
ADAPTER_NAME="${ADAPTER_NAME:-}"
ADAPTER_PATH="${ADAPTER_PATH:-}"
MODEL="${MODEL:-}"
TRAINED=0
[[ -n "$ADAPTER_NAME" ]] && TRAINED=1
if (( TRAINED )); then
    : "${ADAPTER_PATH:?set ADAPTER_PATH with ADAPTER_NAME}"
    MODEL="$ADAPTER_NAME"
    N_SAMPLES="${N_SAMPLES:-4}"
    TEMPERATURE="${TEMPERATURE:-0.7}"
    START_SERVER="${START_SERVER:-1}"
else
    : "${MODEL:?set MODEL (registry name or API model) or ADAPTER_NAME}"
    N_SAMPLES=1
    TEMPERATURE=""
    [[ "$MODEL" == gpt-* ]] && START_SERVER="${START_SERVER:-0}" || START_SERVER="${START_SERVER:-1}"
fi

if [[ "$START_SERVER" == "1" ]]; then
    if (( TRAINED )); then
        start_server --adapter "$ADAPTER_NAME=$ADAPTER_PATH"
    else
        start_server --model "$MODEL"
    fi
fi
if (( TRAINED )); then
    export SOI_LOCAL_MODEL_NAME="$ADAPTER_NAME"
    export SOI_LOCAL_BASE_URL="${BASE_URL:-${SOI_LOCAL_BASE_URL:?set SOI_LOCAL_BASE_URL when START_SERVER=0}}"
    export SOI_STRUCTURED_OUTPUTS="${SOI_STRUCTURED_OUTPUTS:-1}"
    [[ -n "${FAMILY:-}" ]] && export SOI_AGENT_FAMILY="$FAMILY"
fi

LIMIT=()
[[ -n "$N_CASES" ]] && LIMIT=(--n-cases "$N_CASES")
TEMP_ARGS=()
[[ -n "$TEMPERATURE" ]] && TEMP_ARGS=(--agent-temperature "$TEMPERATURE")
OUT="results/sara_ask/$SPLIT"

for METHOD in ${METHODS//,/ }; do
    for ((i = 0; i < N_SAMPLES; i++)); do
        if (( N_SAMPLES > 1 )); then
            FINAL="$OUT/$MODEL/$METHOD/sample_$i"
            ROOT="$OUT/.sample_$i"
        else
            FINAL="$OUT/$MODEL/$METHOD"
            ROOT="$OUT"
        fi
        if [[ -f "$FINAL/.eval/fact_collection_rows.json" ]]; then
            echo "--- $MODEL/$METHOD sample $i already done, skipping ---"
            continue
        fi
        echo "--- $METHOD on $SPLIT, sample $i -> $FINAL ---"
        python3 agents/run.py \
            --methods "$METHOD" \
            --split "$SPLIT" \
            --agent-model "$MODEL" \
            ${TEMP_ARGS[@]+"${TEMP_ARGS[@]}"} \
            --concurrency "$CONCURRENCY" \
            --max-turns "$MAX_TURNS" \
            ${LIMIT[@]+"${LIMIT[@]}"} \
            --output-dir "$ROOT"
        if (( N_SAMPLES > 1 )); then
            mkdir -p "$OUT/$MODEL/$METHOD"
            mv "$ROOT/$MODEL/$METHOD" "$FINAL"
            rmdir "$ROOT/$MODEL" "$ROOT" 2> /dev/null || true
        fi
    done
done
echo "done: $OUT/$MODEL"
