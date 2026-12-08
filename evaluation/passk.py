"""pass@k and per-case EFR variance over repeated samples of one method, scored with fact_metrics.py.

Usage:
    python evaluation/passk.py --agent-model <model> --method soi
"""
import argparse
import json
import statistics
from math import comb
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_KS = [1, 2, 4, 8, 16]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al. 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def load_samples(sample_dirs: list, agent_model: str, method: str) -> dict:
    """case_id -> list of {ss, efr} across sample dirs."""
    by_case = {}
    for d in sample_dirs:
        rows_path = d / agent_model / method / ".eval" / "fact_collection_rows.json"
        rows = json.loads(rows_path.read_text())
        for r in rows:
            by_case.setdefault(r["case_id"], []).append({
                "ss": r["acquisition_solver_sufficient"],
                "efr": r["acquisition_recall"],
            })
    return by_case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-model", required=True)
    parser.add_argument("--method", required=True, choices=["soi_prompt", "soi"])
    parser.add_argument("--results-root", default=str(REPO_ROOT / "results" / "passk"),
                        help="holds sample_<i>/<model>/<method>/ run directories")
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--ks", type=int, nargs="+", default=DEFAULT_KS)
    args = parser.parse_args()

    root = Path(args.results_root)
    sample_dirs = [root / f"sample_{i}" for i in range(args.n_samples)]
    missing = [d for d in sample_dirs if not d.exists()]
    if missing:
        raise SystemExit(f"missing sample dirs: {missing}")

    by_case = load_samples(sample_dirs, args.agent_model, args.method)

    print(f"{len(by_case)} cases, n={args.n_samples} samples each")
    pass_k_per_case = {k: [] for k in args.ks}
    efr_variances = []
    for case_id, samples in by_case.items():
        n = len(samples)
        c = sum(1 for s in samples if s["ss"])
        for k in args.ks:
            if k <= n:
                pass_k_per_case[k].append(pass_at_k(n, c, k))
        efrs = [s["efr"] for s in samples if s["efr"] is not None]
        if len(efrs) > 1:
            efr_variances.append(statistics.variance(efrs))

    print("\nmean pass@k (solver-sufficient) over cases:")
    for k in args.ks:
        vals = pass_k_per_case[k]
        if vals:
            print(f"  k={k:<3d} {statistics.mean(vals):.4f}  (n_cases={len(vals)})")

    print(f"\nmean per-case EFR variance across samples: {statistics.mean(efr_variances):.4f}")
    print(f"median per-case EFR variance: {statistics.median(efr_variances):.4f}")
    zero_var = sum(1 for v in efr_variances if v == 0.0)
    print(f"cases with zero EFR variance (identical outcome every sample): {zero_var}/{len(efr_variances)}")


if __name__ == "__main__":
    main()
