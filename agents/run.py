"""Runs SARA-Ask methods on a split, then scores them with evaluation/fact_metrics.py.

    python agents/run.py --split test --methods naive,soi_prompt --agent-model gpt-5.6-luna
    python agents/run.py --split test_subset --methods soi_prompt --max-turns 50
"""
import argparse
from collections import Counter
import fcntl
import random
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENTS_DIR = REPO_ROOT / "agents"
EVAL_DIR = REPO_ROOT / "evaluation"
for _p in (AGENTS_DIR, REPO_ROOT / "environments" / "sara_ask"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import shared

from dialogue import METHODS

DEFAULT_DATASET_DIR = REPO_ROOT / "data" / "sara_ask"
DEFAULT_ABLATION_CACHE = DEFAULT_DATASET_DIR / "essential_facts.json"
DEFAULT_SPLIT_PATH = DEFAULT_DATASET_DIR / "split.json"
SPLITS = ["train", "test", "test_subset"]


def split_case_ids(split_path: Path, split: str) -> list:
    return sorted(shared.load_json(split_path)[split])


def run_method(method: str, case_ids: list, args) -> None:
    cmd = [sys.executable, str(AGENTS_DIR / "dialogue.py"),
           "--agent-model", args.agent_model, "--user-model", args.user_model,
           "--method", method, "--max-turns", str(args.max_turns),
           "--case-ids", ",".join(case_ids),
           "--cases-dir", args.cases_dir, "--ablation-cache", args.ablation_cache,
           "--output-dir", args.output_dir, "--concurrency", str(args.concurrency),
           "--agent-temperature", str(args.agent_temperature)]
    if args.force:
        cmd.append("--force")
    if args.json_only:
        cmd.append("--json-only")
    print(f"=== dialogue: {method} ({len(case_ids)} cases) ===")
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def run_fact_metrics(methods: list, args) -> None:
    """Scores the requested methods and writes one JSON summary."""
    summaries = {}
    metadata_path = Path(args.cases_dir).parent / "metadata.json"
    for method in methods:
        results_dir = Path(args.output_dir) / args.agent_model / method
        cmd = [sys.executable, str(EVAL_DIR / "fact_metrics.py"),
               "--results-dir", str(results_dir), "--metadata", str(metadata_path),
               "--cases-dir", args.cases_dir, "--ablation-cache", args.ablation_cache,
               "--n-resamples", str(args.n_resamples),
               "--judge-concurrency", str(args.judge_concurrency)]
        if args.judge_submissions:
            cmd.append("--judge-submissions")
        print(f"=== fact metrics: {method} ===")
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)
        records = [shared.load_json(path) for path in sorted(results_dir.glob("*.json"))]
        summaries[method] = {
            "n_records": len(records),
            "ended_reason": dict(sorted(Counter(r["ended_reason"] for r in records).items())),
            "metrics": shared.load_json(results_dir / ".eval" / "fact_collection_metrics.json"),
        }

    path = Path(args.output_dir) / args.agent_model / "fact_collection_summary.json"
    lock_path = path.with_suffix(".lock")
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary = shared.load_json(path) if path.exists() else {
            "agent_model": args.agent_model,
            "user_model": args.user_model,
            "split": args.split,
            "n_resamples": args.n_resamples,
            "methods": {},
        }
        summary["methods"].update(summaries)
        shared.save_json(path, summary)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS, default="test",
                         help="which split of split.json to run (test_subset = the 4 base cases used for ablations)")
    parser.add_argument("--n-cases", type=int, default=None,
                         help="subsample this many cases from --split, using --seed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--case-ids", default=None,
                         help="comma-separated case IDs; overrides --split")
    parser.add_argument("--split-path", default=str(DEFAULT_SPLIT_PATH))
    parser.add_argument("--max-turns", type=int, default=50, help="shared across every method")
    parser.add_argument("--agent-temperature", type=float, default=0.0,
                         help="soi_prompt and the trained methods only, passed through to dialogue.py")
    parser.add_argument("--agent-model", default="gpt-5.6-luna")
    parser.add_argument("--user-model", default="gpt-5.6-luna")
    parser.add_argument("--cases-dir", default=str(DEFAULT_DATASET_DIR / "cases"))
    parser.add_argument("--ablation-cache", default=str(DEFAULT_ABLATION_CACHE))
    parser.add_argument("--output-dir", default=None,
                         help="default: results/sara_ask/<split>; results land in <output-dir>/<agent-model>/<method>")
    parser.add_argument("--methods", default=",".join(METHODS),
                         help="comma-separated subset of methods to run")
    parser.add_argument("--force", action="store_true", help="re-run cases that already have a saved transcript")
    parser.add_argument("--json-only", action="store_true", help="skip text transcript files")
    parser.add_argument("--concurrency", type=int, default=1, help="passed through to dialogue.py")
    parser.add_argument("--skip-metrics", action="store_true", help="run dialogues only, no fact metrics")
    parser.add_argument("--judge-submissions", action="store_true")
    parser.add_argument("--judge-concurrency", type=int, default=1)
    parser.add_argument("--n-resamples", type=int, default=10000)
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = str(REPO_ROOT / "results" / "sara_ask" / args.split)

    if args.case_ids:
        case_ids = sorted(args.case_ids.split(","))
        print(f"using {len(case_ids)} explicit case IDs")
    else:
        case_ids = split_case_ids(Path(args.split_path), args.split)
        if args.n_cases:
            case_ids = sorted(random.Random(args.seed).sample(case_ids, args.n_cases))
        print(f"using '{args.split}' split: {len(case_ids)} cases (from {args.split_path}, "
              f"seed={args.seed})")

    methods = args.methods.split(",")
    for method in methods:
        run_method(method, case_ids, args)

    if not args.skip_metrics:
        run_fact_metrics(methods, args)


if __name__ == "__main__":
    main()
