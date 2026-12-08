"""LoRA SFT on the scoreboard JSONL (needs a GPU).

    python training/sft/train_sft.py --model qwen3-8b --run-name qwen3-8b-sft \
        --train-jsonl data/demonstrations/jsonl/sft_train.jsonl \
        --val-jsonl data/demonstrations/jsonl/sft_heldout.jsonl
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import sys
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "agents", REPO_ROOT / "training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import model_registry
from common import TokenizedJsonlDataset, RunningStats, collate, LOSS_IGNORE

ROPE_SCALING = {"rope_type": "yarn", "factor": 3.2, "original_max_position_embeddings": 40960,
                 "rope_theta": 1000000}
MAX_MODEL_LEN = 131072


def capture_hidden_states(model):
    """Swaps the output head for a module that keeps the final hidden states and skips the full-vocab projection."""
    import torch

    class HiddenCapture(torch.nn.Module):
        def __init__(self, head):
            super().__init__()
            self.head = head
            self.hidden = None

        @property
        def weight(self):
            return self.head.weight

        def forward(self, hidden):
            self.hidden = hidden
            return hidden[..., :1]

    head = model.get_output_embeddings()
    name = next(n for n, m in model.named_modules() if m is head)
    parent, _, attr = name.rpartition(".")
    capture = HiddenCapture(head)
    setattr(model.get_submodule(parent) if parent else model, attr, capture)
    return capture


def fused_loss_trainer(capture, softcap):
    """Trainer whose loss is Liger's fused linear cross-entropy over captured hidden states."""
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    from transformers import Trainer

    loss_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=LOSS_IGNORE, softcap=softcap, reduction="sum")

    class FusedLossTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = True

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            inputs.pop("skip_logits", None)
            labels = inputs.pop("labels")
            model(**inputs)
            hidden = capture.hidden[:, :-1].reshape(-1, capture.hidden.shape[-1])
            targets = labels[:, 1:].reshape(-1).to(hidden.device)
            n_items = num_items_in_batch or (targets != LOSS_IGNORE).sum()
            loss = loss_fn(capture.weight, hidden, targets) / n_items
            return (loss, {}) if return_outputs else loss

    return FusedLossTrainer


def build_model_and_tokenizer(model_name: str, use_rope_scaling: bool, attn_impl: str,
                               lora_r: int, lora_alpha: int, lora_dropout: float, use_liger: bool):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    entry, spec = model_registry.MODELS[model_name], model_registry.family(model_name)
    hf_repo, remote = entry["hf_repo"], entry["trust_remote_code"]
    tokenizer = AutoTokenizer.from_pretrained(hf_repo, trust_remote_code=remote)

    config = AutoConfig.from_pretrained(hf_repo, trust_remote_code=remote)
    if use_rope_scaling and spec["yarn"]:
        config.rope_scaling = ROPE_SCALING
        config.max_position_embeddings = MAX_MODEL_LEN
    model = AutoModelForCausalLM.from_pretrained(hf_repo, config=config, dtype=torch.bfloat16,
                                                  attn_implementation=attn_impl or spec["attn"],
                                                  trust_remote_code=remote)

    capture, softcap = None, None
    if use_liger and spec["liger"] == "qwen3":
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3
        apply_liger_kernel_to_qwen3(model=model)
    elif use_liger:
        text_config = getattr(config, "text_config", config)
        softcap = getattr(text_config, "final_logit_softcapping", None)
        capture = capture_hidden_states(model)

    lora_config = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                             target_modules=spec["lora_targets"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model, tokenizer, capture, softcap


def print_decoded_example(tokenizer, example: dict, label: str, n: int = 60) -> None:
    """Prints the tokens around the first loss-bearing token, to eyeball the mask."""
    ids, labels = example["input_ids"], example["labels"]
    frac = sum(1 for l in labels if l != LOSS_IGNORE) / len(labels)
    print(f"=== {label}: {len(ids)} tokens total, {frac:.1%} loss-bearing ===")
    first_loss = next((i for i, l in enumerate(labels) if l != LOSS_IGNORE), None)
    if first_loss is None:
        print("  [no LOSS tokens at all - masking produced an empty example]")
        return
    lo = max(0, first_loss - n // 3)
    hi = min(len(ids), first_loss + (2 * n) // 3)
    print(f"  (window around first LOSS token, index {first_loss})")
    for tid, lab in list(zip(ids, labels))[lo:hi]:
        mark = "LOSS" if lab != LOSS_IGNORE else "    "
        print(f"  {mark}  {tokenizer.decode([tid])!r}")


def main():
    from transformers import TrainerCallback

    class RunningStatsCallback(TrainerCallback):
        """Adds RunningStats averages and peak CUDA memory to Trainer logs; times the real optimizer step."""

        def __init__(self, stats: RunningStats):
            self.stats = stats
            self.peak_mem_gb = None
            self._step_start = None

        def on_step_begin(self, args, state, control, **kwargs):
            import time
            self._step_start = time.monotonic()
            return control

        def on_step_end(self, args, state, control, **kwargs):
            import time
            import torch
            if self._step_start is not None:
                self.stats.record_step_time(time.monotonic() - self._step_start)
            if torch.cuda.is_available():
                self.peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9
                torch.cuda.reset_peak_memory_stats()
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None:
                logs.update(self.stats.pop_averages())
                if self.peak_mem_gb is not None:
                    logs["peak_mem_gb"] = self.peak_mem_gb
            return control

    class EmptyCacheCallback(TrainerCallback):
        """Empties the CUDA cache during eval so train and eval peaks don't stack."""

        def on_prediction_step(self, args, state, control, **kwargs):
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return control

        def on_evaluate(self, args, state, control, **kwargs):
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return control

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(model_registry.MODELS),
                         help="short name from model_registry.py, e.g. qwen3-8b, qwen3-32b")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--val-jsonl", required=True,
                         help="held-out loss JSONL from build_sft_jsonl.py (a slice of train base cases, "
                              "not the evaluation split)")
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "results" / "checkpoints" / "sft"))
    parser.add_argument("--run-name", required=True, help="wandb run name and checkpoint subdir (results/checkpoints/sft/<run>/)")
    parser.add_argument("--batch-size", type=int, default=1,
                         help="per-device; sequences run 17k-63k tokens")
    parser.add_argument("--grad-accum", type=int, default=3,
                         help="effective batch = batch_size * grad_accum")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03,
                         help="floored at --warmup-steps-min")
    parser.add_argument("--warmup-steps-min", type=int, default=5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-rope-scaling", action="store_true",
                         help="disable YaRN (only safe if every example fits the native 32k context)")
    parser.add_argument("--attn-impl", default=None,
                         help="override the family default from model_registry.FAMILIES (e.g. 'sdpa')")
    parser.add_argument("--no-liger", action="store_true",
                         help="disable Liger fused cross-entropy (full-vocab logits OOM at our sequence lengths)")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    print("=== config ===")
    for k, v in sorted(vars(args).items()):
        print(f"  {k}: {v}")

    model, tokenizer, capture, softcap = build_model_and_tokenizer(
        args.model, use_rope_scaling=not args.no_rope_scaling, attn_impl=args.attn_impl,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        use_liger=not args.no_liger)

    train_ds = TokenizedJsonlDataset(Path(args.train_jsonl))
    val_ds = TokenizedJsonlDataset(Path(args.val_jsonl))
    steps_per_epoch = -(-len(train_ds) // (args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(round(total_steps * args.warmup_ratio), args.warmup_steps_min)
    print(f"\ntrain: {len(train_ds)} examples, val: {len(val_ds)} examples, "
          f"~{steps_per_epoch} optimizer steps/epoch, ~{total_steps} total, {warmup_steps} warmup steps\n")

    print_decoded_example(tokenizer, train_ds[0], "sample train example")
    print_decoded_example(tokenizer, val_ds[0], "sample val (heldout) example")

    from transformers import Trainer, TrainingArguments

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    running_stats = RunningStats()

    training_args = TrainingArguments(
        output_dir=str(Path(args.output_dir) / args.run_name),
        run_name=args.run_name,
        seed=args.seed,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=True,
        gradient_checkpointing=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=1,
        prediction_loss_only=True,
        eval_accumulation_steps=1,
        report_to=["none"] if args.no_wandb else ["wandb"],
    )

    callbacks = [RunningStatsCallback(running_stats), EmptyCacheCallback()]
    trainer_cls = fused_loss_trainer(capture, softcap) if capture is not None else Trainer
    trainer = trainer_cls(
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=partial(collate, pad_token_id=pad_token_id, stats=running_stats),
        callbacks=callbacks,
    )
    trainer.train()
    trainer.save_model(str(Path(args.output_dir) / args.run_name / "final"))


if __name__ == "__main__":
    main()
