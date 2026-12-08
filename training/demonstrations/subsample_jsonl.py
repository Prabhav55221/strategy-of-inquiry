"""Seeded random subsample of a tokenized SFT JSONL.

Usage:
    python training/demonstrations/subsample_jsonl.py --in-jsonl data/demonstrations/jsonl/sft_train.jsonl \
        --out-jsonl data/demonstrations/jsonl/sft_train_50.jsonl --n 50
"""
import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-jsonl", required=True)
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = [json.loads(line) for line in open(args.in_jsonl)]
    if args.n > len(rows):
        raise ValueError(f"asked for {args.n} rows, only {len(rows)} available in {args.in_jsonl}")

    random.Random(args.seed).shuffle(rows)
    Path(args.out_jsonl).write_text("\n".join(json.dumps(r) for r in rows[: args.n]) + "\n")
    print(f"wrote {args.n}/{len(rows)} rows to {args.out_jsonl}")


if __name__ == "__main__":
    main()
