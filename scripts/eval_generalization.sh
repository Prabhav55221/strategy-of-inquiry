#!/bin/bash
# Run and score EviMed-Derm and Ambig-SWE; results go to results/<env>/<model>/<method>/.
#   Prompted base model:    MODEL=qwen3-8b METHODS=naive,soi_prompt scripts/eval_generalization.sh
#   API model (no server):  MODEL=gpt-5.6-luna METHODS=naive,soi_prompt scripts/eval_generalization.sh
#   Trained adapters (method soi, temperature 0.7), optionally together with the prompted base model:
#     MODEL=qwen3-8b METHODS=naive ADAPTERS="qwen3-8b-soi-sft=PATH qwen3-8b-soi=PATH" scripts/eval_generalization.sh
# Env: ENVS (default evimed_derm,ambig_swe), MODEL, METHODS, ADAPTERS (space-separated NAME=PATH),
#      TEMPERATURE (trained, 0.7), CONCURRENCY (evimed_derm 50, ambig_swe 8), N_CASES, START_SERVER=0, PORT, VLLM_BIN.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/serve.sh

ENVS="${ENVS:-evimed_derm,ambig_swe}"
MODEL="${MODEL:-}"
METHODS="${METHODS:-}"
ADAPTERS="${ADAPTERS:-}"
TEMPERATURE="${TEMPERATURE:-0.7}"
N_CASES="${N_CASES:-}"
[[ -n "$MODEL" || -n "$ADAPTERS" ]] || { echo "ERROR: set MODEL and/or ADAPTERS." >&2; exit 1; }
[[ -z "$METHODS" || -n "$MODEL" ]] || { echo "ERROR: METHODS needs MODEL." >&2; exit 1; }
if [[ "$MODEL" == gpt-* && -z "$ADAPTERS" ]]; then START_SERVER="${START_SERVER:-0}"; else START_SERVER="${START_SERVER:-1}"; fi

if [[ "$START_SERVER" == "1" ]]; then
    ARGS=()
    [[ -n "$MODEL" ]] && ARGS+=(--model "$MODEL")
    for SPEC in $ADAPTERS; do ARGS+=(--adapter "$SPEC"); done
    start_server "${ARGS[@]}"
    export SOI_LOCAL_BASE_URL="$BASE_URL"
    export SOI_STRUCTURED_OUTPUTS=1
    export SOI_AGENT_FAMILY="$FAMILY"
fi

run_env() {
    local env="$1" agent="$2" method="$3" temperature="$4"
    local turns=25 concurrency="${CONCURRENCY:-50}"
    [[ "$env" == ambig_swe ]] && { turns=35; concurrency="${CONCURRENCY:-8}"; }
    local out="results/$env/$agent/$method"
    local temp_args=() limit=()
    [[ -n "$temperature" ]] && temp_args=(--temperature "$temperature")
    [[ -n "$N_CASES" ]] && limit=(--n-cases "$N_CASES")
    if [[ "$method" == soi ]]; then export SOI_LOCAL_MODEL_NAME="$agent"; else unset SOI_LOCAL_MODEL_NAME; fi
    python3 "environments/$env/run.py" \
        --agent "$agent" --family "${FAMILY:-qwen3}" --method "$method" --max-turns "$turns" --concurrency "$concurrency" \
        ${temp_args[@]+"${temp_args[@]}"} ${limit[@]+"${limit[@]}"} --out-root "results/$env"
    python3 "environments/$env/score.py" "$out"
}

for ENV in ${ENVS//,/ }; do
    for METHOD in ${METHODS//,/ }; do
        run_env "$ENV" "$MODEL" "$METHOD" ""
    done
    for SPEC in $ADAPTERS; do
        run_env "$ENV" "${SPEC%%=*}" soi "$TEMPERATURE"
    done
done
