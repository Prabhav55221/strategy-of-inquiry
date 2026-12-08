#!/bin/bash
# LoRA SFT on the demonstrations in data/demonstrations/jsonl/; checkpoints go to results/checkpoints/sft/<run>/.
#   MODEL=qwen3-8b RUN_NAME=qwen3-8b-sft scripts/train_sft.sh
#   MODEL=qwen3-8b RUN_NAME=qwen3-8b-sft-no-route ABLATION=no_route scripts/train_sft.sh     # field ablation
# Env: MODEL (registry name), RUN_NAME, TRAIN_JSONL (sft_train.jsonl), VAL_JSONL (sft_heldout.jsonl),
#      ABLATION (builds the ablation jsonl first and uses it), EXTRA_ARGS (extra train_sft.py flags).
# Hyperparameters are the defaults of training/sft/train_sft.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

: "${MODEL:?set MODEL, e.g. qwen3-8b}"
: "${RUN_NAME:?set RUN_NAME}"
JSONL_DIR=data/demonstrations/jsonl
if [[ -n "${ABLATION:-}" ]]; then
    python3 training/demonstrations/build_sft_jsonl.py --model "$MODEL" --ablation "$ABLATION"
    TRAIN_JSONL="${TRAIN_JSONL:-sft_train_$ABLATION.jsonl}"
    VAL_JSONL="${VAL_JSONL:-sft_heldout_$ABLATION.jsonl}"
fi
TRAIN_JSONL="${TRAIN_JSONL:-sft_train.jsonl}"
VAL_JSONL="${VAL_JSONL:-sft_heldout.jsonl}"
echo "model=$MODEL run=$RUN_NAME train=$TRAIN_JSONL val=$VAL_JSONL"

python3 training/sft/train_sft.py \
    --model "$MODEL" \
    --train-jsonl "$JSONL_DIR/$TRAIN_JSONL" \
    --val-jsonl "$JSONL_DIR/$VAL_JSONL" \
    --run-name "$RUN_NAME" \
    --output-dir results/checkpoints/sft \
    ${EXTRA_ARGS:-}

echo "done: results/checkpoints/sft/$RUN_NAME/final"
