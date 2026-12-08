"""Shared SFT data loading: JSONL of pre-tokenized {case_id, input_ids, labels}."""
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

LOSS_IGNORE = -100


class TokenizedJsonlDataset(Dataset):
    """Pre-tokenized, pre-labeled rows from demonstrations/build_sft_jsonl.py."""

    def __init__(self, path: Path):
        self.rows = [json.loads(line) for line in open(path)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        return {"input_ids": row["input_ids"], "labels": row["labels"]}


class RunningStats:
    """Loss-token fraction and tokens/sec between Trainer logs.
    Step time comes from step callbacks, not collate(): DataLoader prefetch runs ahead of the GPU."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.loss_fracs = []
        self.n_tokens = []
        self.step_times = []

    def record_batch(self, labels: torch.Tensor, attention_mask: torch.Tensor):
        n_tok = int(attention_mask.sum().item())
        n_loss = int((labels != LOSS_IGNORE).sum().item())
        self.loss_fracs.append(n_loss / n_tok if n_tok else 0.0)
        self.n_tokens.append(n_tok)

    def record_step_time(self, elapsed_seconds: float):
        self.step_times.append(elapsed_seconds)

    def pop_averages(self) -> dict:
        """Averages since the last call, then resets."""
        if not self.loss_fracs:
            return {}
        out = {"loss_token_frac": sum(self.loss_fracs) / len(self.loss_fracs)}
        total_time = sum(self.step_times)
        if total_time > 0:
            out["tokens_per_sec"] = sum(self.n_tokens) / total_time
        self.reset()
        return out


def collate(batch, pad_token_id: int, stats: RunningStats = None):
    """Right-pads to the longest sequence; padding gets attention_mask=0 and labels=LOSS_IGNORE."""
    max_len = max(len(ex["input_ids"]) for ex in batch)
    input_ids, labels, attention_mask = [], [], []
    for ex in batch:
        pad_len = max_len - len(ex["input_ids"])
        input_ids.append(ex["input_ids"] + [pad_token_id] * pad_len)
        labels.append(ex["labels"] + [LOSS_IGNORE] * pad_len)
        attention_mask.append([1] * len(ex["input_ids"]) + [0] * pad_len)
    result = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "skip_logits": True,
    }
    if stats is not None:
        stats.record_batch(result["labels"], result["attention_mask"])
    return result
