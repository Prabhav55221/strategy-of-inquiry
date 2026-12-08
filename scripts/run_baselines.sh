#!/bin/bash
# Run the literature baselines (ProCoT, MediQ, UA-Multi, Doctor-R1) on SARA-Ask (test), EviMed-Derm and Ambig-SWE, then score.
# Results go to results/baselines/. The model is served under a non-registry name so each method keeps its own temperature.
#   MODEL=qwen3-8b METHODS=procot,mediq,ua_multi scripts/run_baselines.sh
#   MODEL=doctor-r1 METHODS=doctor_r1 scripts/run_baselines.sh
# Env: MODEL (qwen3-8b | k2-horizon-7b | doctor-r1), METHODS, DOMAINS (default sara_ask,ambig_swe,evimed_derm),
#      SPLIT (default test), CONCURRENCY (8), N_CASES (smoke test), VLLM_BIN, PORT.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/serve.sh
command -v swipl > /dev/null || { echo "ERROR: swipl is required for SARA-Ask scoring." >&2; exit 1; }

: "${MODEL:?set MODEL=qwen3-8b, k2-horizon-7b or doctor-r1}"
: "${METHODS:?set METHODS, e.g. procot,mediq,ua_multi}"
DOMAINS="${DOMAINS:-sara_ask,ambig_swe,evimed_derm}"
SPLIT="${SPLIT:-test}"
CONCURRENCY="${CONCURRENCY:-8}"
N_CASES="${N_CASES:-}"
OUT_ROOT=results/baselines
case "$MODEL" in
    qwen3-8b) REPO=Qwen/Qwen3-8B; NAME=qwen3-8b-lit; FAMILY_NAME=qwen3 ;;
    doctor-r1) REPO=unicornftk/Doctor-R1; NAME=doctor-r1; FAMILY_NAME=qwen3 ;;
    k2-horizon-7b) REPO=IFM/K2-Horizon-7B; NAME=k2-horizon-7b-lit; FAMILY_NAME=k2_horizon ;;
    *) echo "ERROR: unknown MODEL=$MODEL" >&2; exit 1 ;;
esac
echo "model=$MODEL repo=$REPO served=$NAME methods=$METHODS domains=$DOMAINS split=$SPLIT n_cases=${N_CASES:-all}"

start_server --repo "$REPO" --name "$NAME"
export SOI_LOCAL_MODEL_NAME="$NAME" SOI_LOCAL_BASE_URL="$BASE_URL"

LIMIT=()
[[ -n "$N_CASES" ]] && LIMIT=(--n-cases "$N_CASES")
mkdir -p "$OUT_ROOT/logs"
PIDS=()
for METHOD in ${METHODS//,/ }; do
    for DOMAIN in ${DOMAINS//,/ }; do
        ARGS=(--method "$METHOD" --agent "$NAME" --family "$FAMILY_NAME" --domain "$DOMAIN"
              --concurrency "$CONCURRENCY" --out-root "$OUT_ROOT" ${LIMIT[@]+"${LIMIT[@]}"})
        [[ "$DOMAIN" == sara_ask ]] && ARGS+=(--split "$SPLIT")
        python3 baselines/run.py "${ARGS[@]}" > "$OUT_ROOT/logs/${NAME}_${METHOD}_${DOMAIN}.log" 2>&1 &
        PIDS+=($!)
        echo "started $METHOD on $DOMAIN"
    done
done
FAILED=0
for P in "${PIDS[@]}"; do wait "$P" || { echo "WARN: run $P failed"; FAILED=1; }; done

for METHOD in ${METHODS//,/ }; do
    for DOMAIN in ${DOMAINS//,/ }; do
        case "$DOMAIN" in
            sara_ask)
                DIR="$OUT_ROOT/sara_ask/$SPLIT/$NAME/$METHOD"
                [[ -d "$DIR" ]] && python3 evaluation/fact_metrics.py --results-dir "$DIR" --judge-submissions --judge-concurrency 8 ;;
            *)
                DIR="$OUT_ROOT/$DOMAIN/$NAME/$METHOD"
                [[ -d "$DIR" ]] && python3 "environments/$DOMAIN/score.py" "$DIR" ;;
        esac
    done
done
exit "$FAILED"
