"""Scoreboard ablations of SOI-SFT on the test subset (Qwen3-8B, greedy): three stacked panels, mean and SE.
Writes results/figures/ablation_points.pdf.

    python utils/paper/plot_ablations.py
"""
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import results as C
from plot_style import style

OUT = C.RESULTS / "figures"
RUNS = [
    ("SOI-SFT", "qwen3-8b-soi-sft", "soi"),
    ("−Lic", "qwen3-8b-sft-no-parent", "soi_no_parent"),
    ("−Rout", "qwen3-8b-sft-no-route", "soi_no_route"),
    ("−Ans", "qwen3-8b-sft-no-evidence", "soi_no_evidence"),
    ("−Clos", "qwen3-8b-sft-no-needs", "soi_no_needs"),
    ("−Lic\n−Clos", "qwen3-8b-sft-no-parent-needs", "soi_no_parent_needs"),
    ("−Lic\n−Clos\n−Rout", "qwen3-8b-sft-no-parent-needs-route", "soi_no_parent_needs_route"),
    ("Naive\n+JSON", "qwen3-8b-naive-json-sft", "naive_json_trained"),
]
N_SINGLE = 5
PANEL_METRICS = [("efr", "Disclosed Recall", "#2e9a5c", "o"), ("fr", "Submitted Recall", "#e8891c", "s"),
                 ("ss", "Suf", "#7650c8", "D")]
XS = [i + (0.5 if i >= N_SINGLE else 0) for i in range(len(RUNS))]


def stats():
    """Per run and metric: (mean, SE) over cases."""
    out = []
    for _, model_dir, method in RUNS:
        cases = C.load(C.SUBSET, C.run_dirs(C.SUBSET, model_dir, method))
        if cases is None:
            raise SystemExit(f"missing results for {model_dir}/{method} in {C.SUBSET}")
        row = {}
        for m, *_ in PANEL_METRICS:
            xs = [c[m] for c in cases.values() if c[m] is not None]
            row[m] = (statistics.mean(xs), statistics.stdev(xs) / len(xs) ** 0.5)
        out.append(row)
    return out


def main():
    style()
    S = stats()
    fig, axes = plt.subplots(3, 1, figsize=(3.6, 4.0), sharex=True)
    for ax, (m, _, color, marker) in zip(axes, PANEL_METRICS):
        means, ses = zip(*(s[m] for s in S))
        ax.axhline(means[0], color=color, ls=(0, (3, 2)), lw=0.8, alpha=0.9, zorder=1)
        ax.axvspan(N_SINGLE - 0.25, XS[-1] + 0.5, color="#f5f5f5", lw=0, zorder=0.2)
        ax.errorbar(XS, means, yerr=ses, fmt="none", ecolor=color, elinewidth=0.9, capsize=1.8, capthick=0.9, zorder=2)
        ax.plot(XS, means, ls="", marker=marker, color=color, ms=5.5, mec="white", mew=0.7, zorder=3)
        ax.set_xlim(-0.5, XS[-1] + 0.5)
        ax.grid(True, axis="y")
        ax.grid(False, axis="x")
        lo, hi = min(a - e for a, e in zip(means, ses)), max(a + e for a, e in zip(means, ses))
        ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
        ax.tick_params(axis="y", labelsize=7.5, length=2, pad=1.5)
        ax.tick_params(axis="x", length=0)
    for ax in axes[:-1]:
        ax.spines["bottom"].set_visible(False)
    axes[-1].set_xticks(XS, [r[0] for r in RUNS], fontsize=7, linespacing=1.0)
    handles = [Line2D([], [], color=c, marker=mk, ms=5.5, mec="white", mew=0.7, ls="", label=t)
               for _, t, c, mk in PANEL_METRICS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=3, frameon=False,
               columnspacing=0.9, handlelength=1.0, handletextpad=0.3, fontsize=7.5)
    fig.tight_layout(h_pad=0.5)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "ablation_points.pdf")
    plt.close(fig)
    print(f"wrote {OUT / 'ablation_points.pdf'}")


if __name__ == "__main__":
    main()
