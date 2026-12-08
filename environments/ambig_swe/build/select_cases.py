"""Selects Ambig-SWE candidates: single-file fixes, short issues, stratified by repo.

Usage:
    python environments/ambig_swe/build/select_cases.py [--n 150] [--cap N]
"""
import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE = REPO_ROOT / "data" / "ambig_swe" / "source" / "LLM_underspecificity_annotation.xlsx"
OUT = REPO_ROOT / "data" / "ambig_swe" / "candidates.json"
MAX_ISSUE_CHARS = 3000


def quotas(counts: dict, n: int) -> dict:
    """Largest-remainder split of n across repos, proportional to (capped) counts."""
    total = sum(counts.values())
    raw = {r: n * c / total for r, c in counts.items()}
    out = {r: int(v) for r, v in raw.items()}
    for r in sorted(raw, key=lambda r: raw[r] - out[r], reverse=True)[:n - sum(out.values())]:
        out[r] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--cap", type=int, default=None, help="max cases per repo (default: no cap)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_excel(SOURCE).dropna(subset=["missing_information"])
    df["original_issue"] = df.original_issue.str.replace("_x000D_", "", regex=False)
    df = df[(df.patch.str.count(r"^diff --git", flags=re.M) == 1) & (df.original_issue.str.len() < MAX_ISSUE_CHARS)]
    counts = {r: min(c, args.cap or c) for r, c in df.repo.value_counts().items()}
    rng = random.Random(args.seed)
    picked = []
    for repo, k in quotas(counts, args.n).items():
        ids = sorted(df[df.repo == repo].instance_id)
        picked += rng.sample(ids, min(k, len(ids)))
    rows = df.set_index("instance_id").loc[sorted(picked)].reset_index()
    cases = [{"instance_id": r.instance_id, "repo": r.repo, "base_commit": r.base_commit, "file": re.search(r"^diff --git a/(\S+)", r.patch, re.M).group(1),
              "summary": r.problem_statement.strip(), "original_issue": r.original_issue.strip(),
              "missing_information": r.missing_information.strip(), "patch": r.patch} for r in rows.itertuples()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cases, indent=1, ensure_ascii=False))
    print(f"{len(df)} eligible -> {len(cases)} candidates -> {OUT}")
    print(pd.Series([c["repo"] for c in cases]).value_counts().to_string())


if __name__ == "__main__":
    main()
