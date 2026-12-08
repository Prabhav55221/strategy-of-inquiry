#!/bin/bash
# Draw N_SAMPLES rollouts per case on a fixed subset of test_subset and compute pass@k on solver sufficiency.
# Samples go to results/passk/sample_<i>/<model>/<method>/; the summary is printed by evaluation/passk.py.
#   Prompted base:  MODEL=qwen3-8b METHOD=soi_prompt scripts/passk.sh
#   Trained:        ADAPTER_NAME=qwen3-8b-soi-sft ADAPTER_PATH=results/checkpoints/sft/<run>/final METHOD=soi scripts/passk.sh
# Env: METHOD, MODEL or ADAPTER_NAME+ADAPTER_PATH, N_SAMPLES (32), N_CASES (30), CASE_SEED (42), TEMPERATURE (0.7),
#      CONCURRENCY (8), MAX_TURNS (25), PORT, VLLM_BIN.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/serve.sh
command -v swipl > /dev/null || { echo "ERROR: swipl is required for scoring." >&2; exit 1; }

: "${METHOD:?set METHOD, e.g. soi or soi_prompt}"
N_SAMPLES="${N_SAMPLES:-32}"
N_CASES="${N_CASES:-30}"
CASE_SEED="${CASE_SEED:-42}"
TEMPERATURE="${TEMPERATURE:-0.7}"
CONCURRENCY="${CONCURRENCY:-8}"
MAX_TURNS="${MAX_TURNS:-25}"
ADAPTER_NAME="${ADAPTER_NAME:-}"
if [[ -n "$ADAPTER_NAME" ]]; then
    : "${ADAPTER_PATH:?set ADAPTER_PATH with ADAPTER_NAME}"
    MODEL="$ADAPTER_NAME"
    start_server --adapter "$ADAPTER_NAME=$ADAPTER_PATH"
    export SOI_LOCAL_MODEL_NAME="$ADAPTER_NAME" SOI_LOCAL_BASE_URL="$BASE_URL" SOI_AGENT_FAMILY="$FAMILY" SOI_STRUCTURED_OUTPUTS=1
else
    : "${MODEL:?set MODEL or ADAPTER_NAME}"
    [[ "$MODEL" == gpt-* ]] || start_server --model "$MODEL"
fi

for ((i = 0; i < N_SAMPLES; i++)); do
    OUT="results/passk/sample_$i"
    if [[ -f "$OUT/$MODEL/$METHOD/.eval/fact_collection_rows.json" ]]; then
        echo "--- sample $i already done, skipping ---"
        continue
    fi
    echo "--- sample $i -> $OUT ---"
    python3 agents/run.py \
        --methods "$METHOD" \
        --split test_subset \
        --n-cases "$N_CASES" \
        --seed "$CASE_SEED" \
        --agent-model "$MODEL" \
        --agent-temperature "$TEMPERATURE" \
        --concurrency "$CONCURRENCY" \
        --max-turns "$MAX_TURNS" \
        --output-dir "$OUT"
done

python3 evaluation/passk.py --agent-model "$MODEL" --method "$METHOD" --n-samples "$N_SAMPLES"
