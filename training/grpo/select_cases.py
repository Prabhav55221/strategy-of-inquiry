"""Picks the GRPO curriculum: training cases that SOI-SFT solves 15-85% of the time and that are not in the SFT data.

    # 1) candidate train cases (not in the SFT data) to run SOI-SFT on
    python training/grpo/select_cases.py candidates --n 500 --out results/grpo_cases/candidates.txt
    # 2) after evaluating SOI-SFT on them (evaluation/fact_metrics.py): pass rates -> case list
    python training/grpo/select_cases.py select --prefilter results/sara_ask/<split>/<model>/soi_sft \
        --out results/grpo_cases/case_ids.txt
"""
import argparse
import collections
import glob
import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "data" / "sara_ask"
EPISODES_DIR = REPO_ROOT / "data" / "demonstrations" / "episodes"


def train_pool() -> tuple:
    split = json.loads((DATASET_DIR / "split.json").read_text())
    sft = {json.loads(p.read_text())["meta"]["case_id"] for p in EPISODES_DIR.glob("*.json")}
    return set(split["train"]), sft


def outcomes(rollouts: list, prefilter: list) -> dict:
    seen = collections.defaultdict(list)
    for path in rollouts:
        for line in open(path):
            r = json.loads(line)
            seen[r["case_id"]].append(r["ss"] > 0)
    for run in prefilter:
        for path in glob.glob(f"{run}/sample_*/.eval/fact_collection_rows.json"):
            for row in json.loads(Path(path).read_text()):
                seen[row["case_id"]].append(bool(row["acquisition_solver_sufficient"]))
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["candidates", "select"])
    ap.add_argument("--rollouts", nargs="*", default=[])
    ap.add_argument("--prefilter", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--min-samples", type=int, default=4)
    ap.add_argument("--min-rate", type=float, default=0.15, help="keep cases solved at least this often")
    ap.add_argument("--max-rate", type=float, default=0.85, help="and at most this often")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    train, sft = train_pool()
    seen = outcomes(args.rollouts, args.prefilter)
    assert set(seen) <= train, f"non-train cases in inputs: {sorted(set(seen) - train)[:5]}"

    if args.mode == "candidates":
        pool = sorted(train - sft - set(seen))
        picked = sorted(random.Random(args.seed).sample(pool, min(args.n, len(pool))))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(",".join(picked) + "\n")
        print(f"{len(pool)} unseen train cases, wrote {len(picked)} candidates to {args.out}")
        return

    metadata = json.loads((DATASET_DIR / "metadata.json").read_text())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rates = {c: (sum(v), len(v)) for c, v in seen.items() if len(v) >= args.min_samples}
    mixed = sorted(c for c, (s, n) in rates.items() if 0 < s < n and args.min_rate <= s / n <= args.max_rate)
    Path(args.out).write_text("\n".join(mixed) + "\n")
    Path(args.out).with_suffix(".rates.json").write_text(
        json.dumps({c: {"solved": s, "samples": n} for c, (s, n) in sorted(rates.items())}, indent=1))
    never = sum(s == 0 for s, n in rates.values())
    always = sum(s == n for s, n in rates.values())
    print(f"{len(rates)} cases with >= {args.min_samples} samples: {len(mixed)} kept (solve rate "
          f"{args.min_rate:.0%}-{args.max_rate:.0%}), {never} never, {always} always")
    hist = collections.Counter(min(9, int(10 * s / n)) for s, n in rates.values())
    print("solve-rate histogram (0-10%, 10-20%, ...):", [hist[i] for i in range(10)])
    print("mix of selected:", dict(collections.Counter(metadata[c]["type"] for c in mixed)))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
