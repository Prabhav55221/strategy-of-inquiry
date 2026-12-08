"""Step-tagging results: % of turns flagged by tag type (figure), per-annotator rates and agreement (tables), for the
hinted annotators with the LLM judge and for the plain annotators with the LLM judge.

Annotations are read from results/human_eval/annotations/{hinted,plain,llm}/*.json. Annotators are anonymized as
A1, A2, ...; every rater is scored on the items that all raters of the comparison completed.

    python utils/human_eval/tag_rates.py [--exclude NAME ...]
"""
import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
import plot_style as ps

REPO_ROOT = Path(__file__).resolve().parents[2]
ANN = REPO_ROOT / "results" / "human_eval" / "annotations"
TAGS = ["Wrong target", "Redundant", "Irrelevant", "Hard to answer"]
TAG_COLORS = {"Wrong target": "#5b84b1", "Redundant": "#c15b5b", "Irrelevant": "#de9a4f", "Hard to answer": "#ebbfa6"}
GROUPS = [("hinted", "Human$^{\\dagger}$"), ("plain", "Human"), ("llm", "LLM")]
LLM_NAMES = {"gpt-6-luna": "LLM"}
METHODS = {"naive": ("D", ps.NAIVE, "Naive"), "soi": ("o", ps.SOI, "SOI")}
N_BOOT = 2000


def load_raters(exclude=()):
    """{code: (group, records)} for every rater file; humans get anonymous codes in a fixed name-hash order."""
    raters, humans = {}, []
    for group, _ in GROUPS:
        for f in sorted((ANN / group).glob("*.json")):
            if f.stem in exclude:
                continue
            records = json.loads(f.read_text())
            if group == "llm":
                raters[LLM_NAMES.get(f.stem, f"LLM ({f.stem})")] = (group, records)
            else:
                humans.append((group, f.stem, records))
    order = {g: i for i, (g, _) in enumerate(GROUPS)}
    humans.sort(key=lambda h: (order[h[0]], hashlib.sha256(h[1].encode()).hexdigest()))
    return {f"A{i + 1}": (g, rec) for i, (g, _, rec) in enumerate(humans)} | raters


def steps(item):
    return [s["kind"] for s in item["history"]] + [item["action"]["kind"]]


def build(items, raters):
    """Per-step arrays over the items every rater completed: tags[rater][step] is a set, plus step metadata."""
    common = sorted(i for i in items if all(i in rec and not rec[i].get("skipped") for _, rec in raters.values()))
    meta = [(i, k, kind) for i in common for k, kind in enumerate(steps(items[i]))]
    tags = {c: [set(rec[i]["tags"].get(str(k), [])) for i, k, _ in meta] for c, (_, rec) in raters.items()}
    case = np.array([items[i]["case_id"] for i, _, _ in meta])
    method = np.array([items[i]["method"] for i, _, _ in meta])
    ask = np.array([kind == "ask" for _, _, kind in meta])
    return common, tags, case, method, ask


def rates(t, mask, ask):
    """% of steps flagged, each tag's share of it (multi-tag steps split evenly), per-tag rates, Hard to answer per question."""
    t = [x for x, m in zip(t, mask) if m]
    a = ask[mask]
    out = {"flagged": 100 * np.mean([bool(x) for x in t]), "share": {}, "rate": {}}
    for tag in TAGS:
        out["share"][tag] = 100 * np.mean([(tag in x) / len(x) if x else 0 for x in t])
        out["rate"][tag] = 100 * np.mean([tag in x for x in t])
    out["hard_per_q"] = 100 * np.mean([("Hard to answer" in x) for x, q in zip(t, a) if q])
    return out


def boot_flagged(tags, codes, case, method):
    """Bootstrap over cases of the group-mean % flagged per method and Naive - SOI; plus a paired sign-flip test by case."""
    cases, inv = np.unique(case, return_inverse=True)
    rng = np.random.default_rng(0)
    w = rng.multinomial(len(cases), np.ones(len(cases)) / len(cases), size=N_BOOT)[:, inv]
    flags = np.array([[bool(x) for x in tags[c]] for c in codes], dtype=float)
    out = {}
    for m in METHODS:
        mk = method == m
        reps = (w[:, mk] @ flags[:, mk].T) / w[:, mk].sum(1, keepdims=True)
        out[m] = 100 * reps.mean(1)
    out["diff"] = out["naive"] - out["soi"]
    per_case = []
    for ci in range(len(cases)):
        sel = inv == ci
        f, s = sel & (method == "naive"), sel & (method == "soi")
        if f.any() and s.any():
            per_case.append(flags[:, f].mean() - flags[:, s].mean())
    d = 100 * np.array(per_case)
    signs = rng.choice([-1, 1], size=(20000, len(d)))
    p = np.mean(np.abs((signs * d).mean(1)) >= abs(d.mean()))
    ci95 = lambda x: (np.percentile(x, 2.5), np.percentile(x, 97.5))
    return {k: ci95(v) for k, v in out.items()}, len(d), p


def cohen(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def fleiss(labels):
    """Fleiss' kappa for binary labels, shape (raters, units)."""
    x = np.asarray(labels, float)
    n = x.shape[0]
    pos = x.sum(0)
    p_unit = (pos * (pos - 1) + (n - pos) * (n - pos - 1)) / (n * (n - 1))
    p = x.mean()
    pe = p ** 2 + (1 - p) ** 2
    return float("nan") if pe == 1 else (p_unit.mean() - pe) / (1 - pe)


def labels(tags, code, tag, ask):
    """Binary labels for one rater: any flag over all steps, or one tag (Hard to answer over questions only)."""
    if tag is None:
        return [bool(x) for x in tags[code]]
    return [tag in x for x, q in zip(tags[code], ask) if q or tag != "Hard to answer"]


def agreement(tags, raters, ask):
    """Fleiss' kappa within each human set and mean Cohen's kappa of each set's annotators vs the LLM."""
    keys = [None] + TAGS
    by_group = {g: [c for c, (gg, _) in raters.items() if gg == g] for g, _ in GROUPS}
    lab = lambda c, k: labels(tags, c, k, ask)
    rows = []
    for g, name in GROUPS[:2]:
        if len(by_group[g]) >= 2:
            rows.append((name, {k: fleiss([lab(c, k) for c in by_group[g]]) for k in keys}))
    for llm in by_group["llm"]:
        for g, name in GROUPS[:2]:
            if by_group[g]:
                rows.append((f"{name} vs {llm}", {k: np.nanmean([cohen(lab(h, k), lab(llm, k)) for h in by_group[g]])
                                                  for k in keys}))
    return rows


def figure(group_rates, cis, path):
    """% of turns flagged per rater group and method, each bar split by tag type, 95% bootstrap CI over cases."""
    ps.style()
    groups = [(g, n) for g, n in GROUPS if g in group_rates]
    y = -np.arange(len(groups), dtype=float)
    offset = {"naive": 0.17, "soi": -0.17}
    fig, ax = plt.subplots(figsize=(5.0, 0.6 + 0.8 * len(groups)))
    halo = [patheffects.withStroke(linewidth=2.6, foreground="white")]
    for k, (yi, (g, _)) in enumerate(zip(y, groups)):
        if k % 2:
            ax.axhspan(yi - 0.5, yi + 0.5, color="#f6f6f6", lw=0, zorder=0)
        for m, (marker, color, _) in METHODS.items():
            r, yy, start = group_rates[g][m], yi + offset[m], 0.0
            for tag in TAGS:
                ax.barh(yy, r["share"][tag], 0.28, left=start, color=TAG_COLORS[tag], edgecolor="#4d4d4d", linewidth=0.5, zorder=2)
                start += r["share"][tag]
            lo, hi = cis[g][m]
            ax.plot([lo, hi], [yy, yy], color=ps.INK, lw=0.9, solid_capstyle="butt", path_effects=halo, zorder=3)
            ax.plot([lo, lo, np.nan, hi, hi], [yy - 0.055, yy + 0.055, np.nan, yy - 0.055, yy + 0.055], color=ps.INK, lw=0.9,
                    path_effects=halo, zorder=3)
            ax.scatter(r["flagged"], yy, marker=marker, s=34 if marker == "D" else 40, color=color, edgecolor="white",
                       linewidth=1.0, zorder=4)
            ax.text(hi + 0.8, yy, f"{r['flagged']:.1f}", va="center", ha="left", fontsize=7.5, color=ps.INK, zorder=4)
    ax.set_xlim(0, 50)
    ax.set_xlabel("Turns flagged [%]")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_yticks(y, [n for _, n in groups])
    ax.set_ylim(y[-1] - 0.5, y[0] + 0.5)
    handles = [Line2D([], [], marker=mk, ls="", color=c, markeredgecolor="white", markersize=6, label=n)
               for mk, c, n in METHODS.values()]
    handles += [Patch(facecolor=TAG_COLORS[t], edgecolor="#4d4d4d", linewidth=0.5, label=t) for t in TAGS]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=6, handlelength=1.0, handletextpad=0.4,
               columnspacing=0.9, borderpad=0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)


def rates_table(per_rater, group_rates, raters, n_items):
    """Per-rater rates as a Markdown table, with each group's mean."""
    head = ["Rater", "Method", "Flagged", "Wrong target", "Redundant", "Irrelevant", "Hard to answer"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    cells = lambda x: [round(x["flagged"], 1)] + [round(x["rate"][t], 1) for t in TAGS[:3]] + [round(x["hard_per_q"], 1)]

    def md_rows(name, r):
        for k, m in enumerate(METHODS):
            md.append(f"| {name if k == 0 else ''} | {METHODS[m][2]} | " + " | ".join(f"{v:.1f}" for v in cells(r[m])) + " |")

    for g, gname in GROUPS:
        codes = [c for c, (gg, _) in raters.items() if gg == g]
        if not codes:
            continue
        for c in codes:
            md_rows(c, per_rater[c])
        if g != "llm" and len(codes) >= 2:
            md_rows(f"{gname}, mean", group_rates[g])
    md.append(f"\n% of agent turns over {n_items} items; Hard to answer: % of questions (asks).")
    return "\n".join(md)


def agreement_table(rows):
    """Fleiss' kappa within the annotator group and mean Cohen's kappa against the LLM judge, as a Markdown table."""
    keys = [None] + TAGS
    head = ["Comparison", "Any flag"] + TAGS
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, vals in rows:
        md.append(f"| {name} | " + " | ".join(f"{vals[k]:.2f}" for k in keys) + " |")
    return "\n".join(md)


def evaluate(items, raters):
    """Per-rater and per-group rates and bootstrap CIs over the items every rater in `raters` completed."""
    common, tags, case, method, ask = build(items, raters)
    per_rater = {c: {m: rates(tags[c], method == m, ask) for m in METHODS} for c in raters}
    group_rates, cis, tests = {}, {}, {}
    for g, _ in GROUPS:
        codes = [c for c, (gg, _) in raters.items() if gg == g]
        if not codes:
            continue
        group_rates[g] = {m: {"flagged": np.mean([per_rater[c][m]["flagged"] for c in codes]),
                              "hard_per_q": np.mean([per_rater[c][m]["hard_per_q"] for c in codes]),
                              **{k: {t: np.mean([per_rater[c][m][k][t] for c in codes]) for t in TAGS} for k in ("share", "rate")}}
                          for m in METHODS}
        cis[g], n_pairs, p = boot_flagged(tags, codes, case, method)
        tests[g] = (n_pairs, p)
    return dict(common=common, tags=tags, ask=ask, n_turns=len(case), per_rater=per_rater, group_rates=group_rates,
                cis=cis, tests=tests)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="*", default=[], help="annotator file names (without .json) to leave out")
    ap.add_argument("--figures", default=str(REPO_ROOT / "results" / "figures"))
    ap.add_argument("--tables", default=str(REPO_ROOT / "results" / "tables"))
    args = ap.parse_args()
    items = {i["id"]: i for i in json.loads((ANN.parent / "items.json").read_text())["items"]}
    raters = load_raters(args.exclude)
    print(f"raters: {', '.join(f'{c} [{g}]' for c, (g, _) in raters.items())}")
    figures, tables = Path(args.figures), Path(args.tables)
    tables.mkdir(parents=True, exist_ok=True)

    for human in ("hinted", "plain"):
        sub = {c: v for c, v in raters.items() if v[0] in (human, "llm")}
        res = evaluate(items, sub)
        print(f"\n## {human}: {len(res['common'])} items, {res['n_turns']} turns")
        for g, name in GROUPS:
            if g in res["group_rates"]:
                gr, ci = res["group_rates"][g], res["cis"][g]
                n_pairs, p = res["tests"][g]
                f, s = gr["naive"]["flagged"], gr["soi"]["flagged"]
                print(f"{name}: Naive {f:.1f} [{ci['naive'][0]:.1f}, {ci['naive'][1]:.1f}]  "
                      f"SOI {s:.1f} [{ci['soi'][0]:.1f}, {ci['soi'][1]:.1f}]  "
                      f"diff {f - s:+.1f} [{ci['diff'][0]:+.1f}, {ci['diff'][1]:+.1f}], paired sign-flip p={p:.4f} ({n_pairs} cases)")
        figure(res["group_rates"], res["cis"], figures / f"human_eval_tags_{human}")
        rates_md = rates_table(res["per_rater"], res["group_rates"], sub, len(res["common"]))
        agree_md = agreement_table(agreement(res["tags"], sub, res["ask"]))
        (tables / f"human_eval_{human}_tag_rates.md").write_text(rates_md + "\n")
        (tables / f"human_eval_{human}_agreement.md").write_text(agree_md + "\n")
        print("\n" + rates_md + "\n\n" + agree_md)
    print(f"\nwrote {figures} and {tables}")


if __name__ == "__main__":
    main()
