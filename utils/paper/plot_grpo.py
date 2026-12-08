"""GRPO appendix figures from the W&B history of a run: training dynamics (grpo_training.pdf) and the reward terms
with optimization diagnostics (grpo_reward.pdf). A run resumed across jobs is given as several segments.

    python utils/paper/plot_grpo.py --runs <entity>/<project>/<run_id>:<last_step> [...]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import GRAY, GREEN, INK, LILAC, SAND, SOI, SOI_LIGHT, NAIVE, style

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBSET = REPO_ROOT / "results" / "sara_ask" / "test_subset"
CHECKPOINTS = {0: "qwen3-8b-soi-sft", 60: "qwen3-8b-soi-cp60", 80: "qwen3-8b-soi-cp80", 100: "qwen3-8b-soi"}
VAL_METRICS = [("acquisition_solver_sufficient", "Suf", SOI), ("acquisition_recall", "Disclosed", GREEN),
               ("required_fact_recall", "Submitted", NAIVE)]
KEYS = ["train/global_step", "train/reward", "train/rollout/solver_sufficient", "train/rollout/questions",
        "train/rollout/lookups", "train/rollout/actions", "train/rollout/gen_tokens", "train/rollout/ss_contrast_groups",
        "train/rewards/r_solver/mean", "train/rewards/r_cost/mean", "train/rewards/r_submit/mean",
        "train/rollout/forced_submit", "train/clip_ratio", "train/sampling/sampling_logp_difference/mean",
        "train/sampling/importance_sampling_ratio/mean", "train/grad_norm"]


def history(segments: list) -> pd.DataFrame:
    """Each segment 'entity/project/run:last_step' covers steps after the previous segment's last step."""
    parts, start = [], 0
    for seg in segments:
        path, last = seg.rsplit(":", 1)
        df = pd.DataFrame(wandb.Api(timeout=120).run(path).scan_history(keys=KEYS))
        df = df.dropna(subset=["train/reward"]).groupby("train/global_step").last().reset_index()
        parts.append(df[(df["train/global_step"] > start) & (df["train/global_step"] <= int(last))])
        start = int(last)
    df = pd.concat(parts).sort_values("train/global_step").reset_index(drop=True)
    assert df["train/global_step"].tolist() == list(range(1, start + 1)), "missing or duplicate steps"
    return df


def validation() -> dict:
    """step -> {metric: (mean over samples, std over samples)} on the test subset, 4 samples at temperature 0.7."""
    out = {}
    for step, model_dir in CHECKPOINTS.items():
        runs = sorted((SUBSET / model_dir / "soi").glob("sample_*"))
        rows = [json.loads((r / ".eval" / "fact_collection_rows.json").read_text()) for r in runs]
        vals = {m: [100 * np.mean(xs) for rs in rows if (xs := [float(x[m]) for x in rs if x[m] is not None])]
                for m, _, _ in VAL_METRICS}
        out[step] = {m: (np.mean(v), np.std(v)) for m, v in vals.items()}
        print(f"step {step}: " + ", ".join(f"{l} {out[step][m][0]:.1f} (n={len(vals[m])})" for m, l, _ in VAL_METRICS))
    return out


def curve(ax, step, y, color, label=None, weight=0.8, lw=1.5):
    ax.plot(step, y, color=color, lw=0.7, alpha=0.28)
    ax.plot(step, y.ewm(alpha=1 - weight).mean(), color=color, lw=lw, label=label)


def label_ends(ax, items, last, gap):
    """Direct labels at the right end of each line, nudged apart by at least gap (data units)."""
    items = sorted(items, key=lambda t: t[0])
    ys = []
    for y, _, _ in items:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    for (y, text, color), yy in zip(items, ys):
        ax.text(last + 3, yy, text, color=color, fontsize=7.5, va="center", fontweight="bold")


def finish(ax, title, ylabel, last):
    ax.set_title(title, pad=4)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, last + 2)
    ax.set_xticks(range(0, last + 1, 20))
    ax.grid(axis="y", color="#ebebeb", lw=0.8)
    ax.tick_params(length=2.5, pad=2)


def save(fig, out: Path):
    for ax in fig.axes:
        ax.title.set_fontsize(9.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    print(f"-> {out}")


def training_figure(df, val, out):
    step, last = df["train/global_step"], int(df["train/global_step"].max())
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2))
    ax = axes[0, 0]
    curve(ax, step, df["train/reward"], INK)
    finish(ax, "Training reward", "mean per rollout", last)
    ax = axes[0, 1]
    curve(ax, step, df["train/rollout/solver_sufficient"] * 100, SOI)
    finish(ax, "Suf on rollouts", "% of rollouts", last)
    ax = axes[0, 2]
    curve(ax, step, df["train/rollout/questions"], SOI, "questions")
    curve(ax, step, df["train/rollout/lookups"], SAND, "lookups")
    finish(ax, "Actions per rollout", "count", last)
    ax.legend(loc="upper right", fontsize=7, handlelength=1.2)
    ax = axes[1, 0]
    curve(ax, step, df["train/rollout/gen_tokens"] / 1000, GRAY)
    finish(ax, "Generated tokens per rollout", "thousand tokens", last)
    ax = axes[1, 1]
    curve(ax, step, df["train/rollout/ss_contrast_groups"] * 100, GREEN)
    finish(ax, "Groups with mixed Suf", "% of groups", last)
    ax.set_ylim(0, 105)
    ax = axes[1, 2]
    xs = sorted(val)
    for m, label, color in VAL_METRICS:
        mean = [val[s][m][0] for s in xs]
        sd = [val[s][m][1] for s in xs]
        ax.errorbar(xs, mean, yerr=sd, color=color, lw=1.5, marker="o", ms=3.5, capsize=2, elinewidth=0.8)
    finish(ax, "Test subset (4 samples)", "%", last)
    ax.set_xticks(xs)
    ax.set_xlim(-4, last + 4)
    label_ends(ax, [(val[last][m][0], label, color) for m, label, color in VAL_METRICS], last + 2, 6)
    for ax in axes[1]:
        ax.set_xlabel("training step")
    fig.tight_layout(pad=0.4, h_pad=1.0, w_pad=1.0)
    save(fig, out)


def reward_figure(df, out):
    step, last = df["train/global_step"], int(df["train/global_step"].max())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ax = axes[0]
    ends = []
    for key, label, color in [("train/rewards/r_solver/mean", "Suf", SOI),
                              ("train/rewards/r_cost/mean", "action cost", NAIVE),
                              ("train/rewards/r_submit/mean", "no-submit", LILAC), ("train/reward", "total", INK)]:
        curve(ax, step, df[key], color)
        ends.append((df[key].ewm(alpha=0.2).mean().iloc[-1], label, color))
    ax.axhline(0, color="#9ca3af", lw=0.6)
    finish(ax, "Reward terms", "mean per rollout", last)
    label_ends(ax, ends, last, 0.11)
    ax = axes[1]
    curve(ax, step, df["train/rollout/actions"], SOI, "all rollouts")
    succ = -df["train/rewards/r_cost/mean"] / df["train/rewards/r_solver/mean"] * 25 / 0.5
    curve(ax, step, succ, GREEN, "Suf = 1 rollouts")
    finish(ax, "Actions per rollout", "count", last)
    ax.legend(loc="upper right", fontsize=7, handlelength=1.2)
    ax = axes[2]
    curve(ax, step, df["train/sampling/sampling_logp_difference/mean"] * 1000, GRAY, "|Δ log p| ×10³")
    curve(ax, step, df["train/clip_ratio"] * 1000, NAIVE, "clip ratio ×10³")
    ax.legend(loc="upper left", fontsize=7, handlelength=1.2)
    finish(ax, "vLLM vs. trainer", "", last)
    ax.set_ylim(-0.5, 1.25 * df["train/sampling/sampling_logp_difference/mean"].max() * 1000)
    for ax in axes:
        ax.set_xlabel("training step")
    fig.tight_layout(pad=0.4, w_pad=1.0)
    save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="W&B run paths with their last step, in order")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "figures"))
    args = ap.parse_args()
    style()
    df = history(args.runs)
    print(f"{len(df)} steps")
    training_figure(df, validation(), Path(args.out_dir) / "grpo_training.pdf")
    reward_figure(df, Path(args.out_dir) / "grpo_reward.pdf")


if __name__ == "__main__":
    main()
