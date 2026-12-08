#!/bin/bash
# GRPO from an SFT adapter. One GPU: a vLLM server and the trainer share it (the server sleeps during training).
# Checkpoints go to results/checkpoints/grpo/<run>/.
#   RUN_NAME=qwen3-8b-soi INIT_ADAPTER=results/checkpoints/sft/qwen3-8b-sft/final scripts/train_grpo.sh
# Env: RUN_NAME, INIT_ADAPTER (SFT adapter dir, or none), MODEL (registry name, default qwen3-8b), MAX_STEPS (100),
#      CASE_FILE (one case id per line; default: the trainer's own selection), GPU_UTIL (0.70), PORT (8000),
#      RESUME=1, EXTRA_ARGS (extra train_grpo.py flags), VLLM_BIN,
#      VLLM_URLS (comma-separated servers you started yourself; skips the local server).
# Hyperparameters are the defaults of training/grpo/train_grpo.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v swipl > /dev/null || { echo "ERROR: swipl is required for the reward." >&2; exit 1; }

: "${RUN_NAME:?set RUN_NAME}"
: "${INIT_ADAPTER:?set INIT_ADAPTER to the SFT adapter path, or none for the base model}"
MODEL="${MODEL:-qwen3-8b}"
VLLM_BIN="${VLLM_BIN:-vllm}"
GPU_UTIL="${GPU_UTIL:-0.70}"
PORT="${PORT:-8000}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
[[ "${RESUME:-0}" == "1" ]] && EXTRA_ARGS="$EXTRA_ARGS --resume"

eval "$(python3 agents/model_registry.py "$MODEL" | grep '^HF_REPO=')"
eval "$(python3 agents/model_registry.py --repo "$HF_REPO" | grep '^FAMILY=')"
case "$FAMILY" in
    qwen3) MODEL_ARGS=(--hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":3.2,"original_max_position_embeddings":40960,"rope_theta":1000000}}' --max-model-len 131072) ;;
    k2_horizon) MODEL_ARGS=(--trust-remote-code --max-model-len 131072) ;;
    *) echo "ERROR: no GRPO setup for family $FAMILY" >&2; exit 1 ;;
esac
LORA_RANK=16
if [[ "$INIT_ADAPTER" != "none" ]]; then
    LORA_RANK=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['r'])" "$INIT_ADAPTER/adapter_config.json")
fi
echo "model=$MODEL ($HF_REPO, $FAMILY) run=$RUN_NAME init=$INIT_ADAPTER"

if [[ -z "${VLLM_URLS:-}" ]]; then
    export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
    export VLLM_SERVER_DEV_MODE=1
    "$VLLM_BIN" serve "$HF_REPO" \
        --host 0.0.0.0 --port "$PORT" \
        --enable-lora --max-lora-rank "$LORA_RANK" --max-loras 1 \
        --enable-sleep-mode \
        --logprobs-mode processed_logprobs \
        --gpu-memory-utilization "$GPU_UTIL" \
        --generation-config vllm \
        --structured-outputs-config.backend=xgrammar \
        "${MODEL_ARGS[@]}" &
    VLLM_PID=$!
    trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT
    WAITED=0
    until curl -fsS "http://localhost:$PORT/v1/models" > /dev/null 2>&1; do
        kill -0 "$VLLM_PID" 2>/dev/null || { echo "ERROR: vLLM exited during startup." >&2; exit 1; }
        sleep 5
        WAITED=$((WAITED + 5))
        (( WAITED < 1200 )) || { echo "ERROR: vLLM not ready after 20 minutes." >&2; exit 1; }
    done
    VLLM_URLS="http://localhost:$PORT"
    echo "vLLM ready after ${WAITED}s"
fi

python3 training/grpo/train_grpo.py \
    --run-name "$RUN_NAME" \
    --hf-repo "$HF_REPO" \
    --init-adapter "$INIT_ADAPTER" \
    --vllm-url "$VLLM_URLS" \
    ${CASE_FILE:+--case-file "$CASE_FILE"} \
    --output-dir results/checkpoints/grpo \
    $EXTRA_ARGS

echo "done: results/checkpoints/grpo/$RUN_NAME/final"
