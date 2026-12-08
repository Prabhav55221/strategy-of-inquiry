# Training

Code for SOI-SFT and SOI (SFT followed by GRPO). Everything runs from the repo root. Generated files go under `data/` and
`results/`, which are not committed.

In the paper: 236 teacher demonstrations, 155 of which pass the sufficiency check. SFT trains on 133 and holds out 22.
GRPO continues from SOI-SFT on 252 curriculum cases, with 8 rollouts for each of 8 cases per step.

Needs: SARA-Ask built under `data/sara_ask/` (see `environments/sara_ask/`), SARA v3 statutes under `data/sara_v3/`, SWI-Prolog
(`swipl`, used by the sufficiency check and the GRPO reward), and an API key for the teacher and the simulated user.

## 1. Generate teacher demonstrations

The teacher (GPT-5.6-Terra) sees the hidden fact sheet and writes a scoreboard at every turn. The simulated user is
GPT-5.6-Luna. This makes paid API calls and does not need a GPU.

```
python training/demonstrations/generate.py --write-case-list 700   # writes data/demonstrations/cases.json
python training/demonstrations/generate.py --case-list data/demonstrations/cases.json
```

- `data/demonstrations/case_pool.json` is written the first time the case pool is built (train cases that pass the quality
  checks). `--rebuild-pool` recomputes it.
- `data/demonstrations/cases.json` lists the cases to run, written by `--write-case-list N`.
- Episodes are written to `data/demonstrations/episodes/<case>_<attempt>.json`. An episode is accepted only if it ends with
  SUBMIT and the Prolog solver reproduces the gold amount from the facts it disclosed (the sufficiency filter).
- Use `--offset` and `--limit` to run the case list in batches. Finished cases are skipped on rerun.
- `--num-cases 5` runs a small random sample for a smoke test.

## 2. Build the SFT data

```
python training/demonstrations/build_sft_jsonl.py                       # scoreboard format
python training/demonstrations/build_sft_jsonl_naive_json.py            # Naive+JSON baseline (fact list)
python training/demonstrations/build_sft_jsonl.py --ablation no_route   # a field ablation
```

Each command writes `data/demonstrations/jsonl/sft_train*.jsonl` and `sft_heldout*.jsonl`, tokenized for the chosen model
(`--model`, default `qwen3-8b`). The held-out file is a slice of the training base cases (10%) used only to monitor loss.

Loss is only on tokens of scoreboard entries that are new or changed since the previous turn, on the action, and on the end
of the turn. The unchanged entries that the agent copies every turn get no loss.

Ablations (`--ablation`): `no_parent`, `no_route`, `no_evidence`, `no_needs`, `no_parent_needs`, `no_parent_needs_route`.
Each removes those fields from every scoreboard in the demonstrations and uses the matching prompt in
`agents/prompts/trained/`.

## 3. SFT (LoRA)

```
python training/sft/train_sft.py --model qwen3-8b --run-name qwen3-8b-sft \
    --train-jsonl data/demonstrations/jsonl/sft_train.jsonl \
    --val-jsonl data/demonstrations/jsonl/sft_heldout.jsonl
```

The defaults are the paper's hyperparameters (LoRA rank 16, 4 epochs, effective batch 3, learning rate 2e-4). `--model` also accepts
`gemma4-12b` and `k2-horizon-7b`. The adapter is saved to `results/checkpoints/sft/<run>/final`. `scripts/train_sft.sh`
wraps this.

Hardware: one GPU with about 80-96 GB of memory, one node. A run takes about 12 hours at most. Sequences are long (tens of
thousands of tokens), so training uses bf16, gradient checkpointing and the fused Liger loss.

## 4. Select the GRPO curriculum

The curriculum keeps training cases that SOI-SFT solves 15-85% of the time and that are not in the SFT data.

```
python training/grpo/select_cases.py candidates --n 500 --out results/grpo_cases/candidates.txt
# run SOI-SFT on these cases several times, then score with evaluation/fact_metrics.py
python training/grpo/select_cases.py select --prefilter results/sara_ask/<split>/<model>/<method> \
    --out results/grpo_cases/case_ids.txt
```

`--prefilter` takes result directories whose `sample_*/.eval/fact_collection_rows.json` come from `fact_metrics.py`.
`--rollouts` takes `rollouts.jsonl` files from earlier GRPO runs to add their outcomes. Cases need at least 4 samples.

## 5. GRPO

GRPO needs a vLLM server for the policy, started with LoRA updating enabled (this is what `scripts/train_grpo.sh` does):

```
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen3-8B \
    --enable-lora --max-lora-rank 16 --max-loras 1 --enable-sleep-mode \
    --logprobs-mode processed_logprobs --gpu-memory-utilization 0.70 --generation-config vllm \
    --structured-outputs-config.backend=xgrammar \
    --hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":3.2,"original_max_position_embeddings":40960,"rope_theta":1000000}}' \
    --max-model-len 131072
```

Then train:

```
python training/grpo/train_grpo.py --run-name qwen3-8b-grpo \
    --init-adapter results/checkpoints/sft/qwen3-8b-sft/final \
    --case-file results/grpo_cases/case_ids.txt
```

The defaults are the paper's settings: 8 cases per step, 8 rollouts per case, 100 steps, learning rate 2e-5, and the reward
`Suf * (1 - 0.5 * actions / 25) - 0.5 * (1 - submitted_on_its_own)`. For the Naive+JSON baseline
add `--output-format naive_json` and start from its SFT adapter.

The trainer and vLLM share one GPU (vLLM sleeps during training). With several comma-separated `--vllm-url` values, the
trainer uses its GPU alone and the rollouts run on remote vLLM servers. Training uses a 48 hour budget for 100 steps on one
96 GB GPU. Checkpoints go to `results/checkpoints/grpo/<run>/` (`checkpoint-*` every 10 steps and `final`); `--resume` continues
from the latest one. The reward needs `swipl`. `scripts/train_grpo.sh` wraps the server and the trainer.

Loss in GRPO uses the same mask as SFT, so only new or changed scoreboard entries and the action get gradient.
