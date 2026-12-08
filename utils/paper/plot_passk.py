"""pass@k on Suf for SOI-Prompt and SOI-SFT (Qwen3-8B), with GPT-5.6-Luna SOI-Prompt pass@1 on the same cases.
Writes results/figures/passk_solver_sufficient.pdf.

    python utils/paper/plot_passk.py
"""
import json
import statistics
import sys
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps

REPO_ROOT = Path(__file__).resolve().parents[2]
PASSK = REPO_ROOT / "results" / "passk"
SUBSET = REPO_ROOT / "results" / "sara_ask" / "test_subset"
OUT_DIR = REPO_ROOT / "results" / "figures"
CURVES = [("SOI-Prompt (Qwen3-8B)", "qwen3-8b", "soi_prompt", "#c2c2c2"),
          ("SOI-SFT (Qwen3-8B)", "qwen3-8b-soi-sft", "soi", ps.SOI)]
REFERENCE = ("gpt-5.6-luna", "soi_prompt")
KS = [1, 2, 4, 8, 16, 32]


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def rows(path):
    return json.loads((path / ".eval" / "fact_collection_rows.json").read_text())


def main():
    ps.style()
    plt.rcParams.update({"axes.grid.axis": "y"})
    curves, cases = [], set()
    for name, model, method, color in CURVES:
        by_case = {}
        for sample in sorted(PASSK.glob("sample_*")):
            for r in rows(sample / model / method):
                by_case.setdefault(r["case_id"], []).append(bool(r["acquisition_solver_sufficient"]))
        cases = set(by_case)
        curves.append((name, color, [100 * statistics.mean(pass_at_k(len(v), sum(v), k) for v in by_case.values())
                                     for k in KS]))
    ref = [r for r in rows(SUBSET / REFERENCE[0] / REFERENCE[1]) if r["case_id"] in cases]
    ref_pass1 = 100 * statistics.mean(bool(r["acquisition_solver_sufficient"]) for r in ref)

    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    x = np.arange(len(KS))
    width = 0.38
    for i, (name, color, vals) in enumerate(curves):
        xs = x + (i - 0.5) * width
        ax.bar(xs, vals, width, color=color, label=name, edgecolor="white", linewidth=0.6)
        for xi, v in zip(xs, vals):
            bbox = {"facecolor": "white", "edgecolor": "none", "pad": 0.15} if abs(v + 3 - ref_pass1) < 4 else None
            ax.text(xi, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7, zorder=4, bbox=bbox)
    ax.axhline(ref_pass1, zorder=1, color=ps.GREEN, linestyle=(0, (3, 2)), linewidth=1.2,
               label="GPT-5.6-Luna SOI-Prompt (pass@1)")
    ax.set_xticks(x, KS)
    ax.set_xlabel("k")
    ax.set_ylabel("Suf pass@k (%)")
    ax.set_ylim(0, 75)
    ax.legend(loc="upper left", handlelength=1.4, borderpad=0.5, labelspacing=0.35)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "passk_solver_sufficient.pdf")
    plt.close(fig)
    print(f"pass@k on {len(cases)} cases; reference pass@1 {ref_pass1:.1f} (n={len(ref)})")


if __name__ == "__main__":
    main()
