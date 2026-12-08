#!/bin/bash
# Generic SLURM wrapper: submit any script in scripts/ with its environment variables.
#   sbatch --export=ALL,SPLIT=test,MODEL=qwen3-8b,METHODS=naive,soi_prompt scripts/example.slurm scripts/eval_sara_ask.sh
#   sbatch --export=ALL,RUN_NAME=qwen3-8b-sft,MODEL=qwen3-8b scripts/example.slurm scripts/train_sft.sh
# Fill in the placeholders for your cluster; one GPU is enough for serving and for the trainers.

#SBATCH --job-name soi
#SBATCH --partition <partition>
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --gres gpu:1
#SBATCH --time <hh:mm:ss>
#SBATCH --output logs/slurm_%x_%j.out
#SBATCH --error logs/slurm_%x_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

SCRIPT="${1:?pass the script to run, e.g. scripts/eval_sara_ask.sh}"
nvidia-smi
bash "$SCRIPT" "${@:2}"
