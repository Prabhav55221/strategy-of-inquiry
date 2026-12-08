"""Submitted solver-sufficiency and luna cost on SARA-Ask for A (luna alone), B (Qwen SOI alone = hand-off k=0)
and D (hand-off, k = 1, 2). The solver runs on the opener's facts plus the fact-sheet groups the judge found in the
submission (supported raw facts), restricted to disclosed facts. Cost counts luna agent calls only, at the actual
cached / cache-write / uncached split. Intervals: 95% bootstrap; "vs A" is the paired per-case difference D - A.

    python evaluation/handoff/score.py [--splits test]
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in ("agents", "environments/sara_ask", "evaluation"):
    sys.path.insert(0, str(REPO_ROOT / p))
from ablation import query_with_fact_subset
from fact_metrics import disclosed_ids

CASES_DIR = REPO_ROOT / "data" / "sara_ask" / "cases"
OUT = REPO_ROOT / "results" / "handoff"
TABLE = REPO_ROOT / "results" / "tables" / "handoff.md"
SOI_MODEL = "qwen3-8b-soi"
PRICE = {"input": 0.20e-6, "cached": 0.02e-6, "write": 0.25e-6, "output": 1.20e-6}
N_BOOT = 2000


def runs(split: str) -> dict:
    base = REPO_ROOT / "results" / "sara_ask" / split
    return {"A": base / "gpt-5.6-luna" / "soi_prompt", "B": base / SOI_MODEL / "soi" / "sample_0"}


def split_cases(split: str) -> list:
    return sorted(set.intersection(*({p.stem for p in d.glob("*.json")} for d in runs(split).values())))


def seed_ids(record: dict) -> set:
    return {f for t in record["turns"] if t.get("seeded") for f in t["fact_ids_disclosed"]}


def covered_groups(judgment: dict) -> set:
    return {g for c in judgment.get("claims") or [] if c["supported"] and c["raw_fact"] for g in c["required_group_ids"]}


def submitted_ss(record: dict, groups: set) -> bool:
    ids = {f for g in groups for f in record["fact_sheet"][int(g[1:])]["fact_ids"]} & disclosed_ids(record)
    ids |= seed_ids(record)
    return bool(ids) and query_with_fact_subset(record["case_id"], ids, CASES_DIR)[0] == "same"


def cost(record: dict, handoff_only: bool = False) -> float:
    if not record["agent_model"].startswith("gpt-"):
        return 0.0
    total = 0.0
    for t in record["turns"]:
        a = t.get("agent_response")
        if not a or (handoff_only and not t.get("handoff")):
            continue
        cached, write = a.get("cached_tokens") or 0, a.get("cache_write_tokens") or 0
        total += ((a["prompt_tokens"] - cached - write) * PRICE["input"] + cached * PRICE["cached"]
                  + write * PRICE["write"] + a["completion_tokens"] * PRICE["output"])
    return total


def judgments(run_dir: Path) -> dict:
    return json.loads((run_dir / ".eval" / "fact_submission_judgments.json").read_text())


def run_scores(run_dir: Path, cases: list) -> dict:
    j = judgments(run_dir)
    out = {}
    for cid in cases:
        record = json.loads((run_dir / f"{cid}.json").read_text())
        out[cid] = {"ss": submitted_ss(record, covered_groups(j.get(cid, {}))), "cost": cost(record),
                    "actions": record["num_questions"] + record["num_lookups"]}
    return out


def handoff(split: str, k: int, cases: list) -> dict:
    """Qwen's judged groups plus luna's (luna is not trusted to restate the hand-off)."""
    qwen = judgments(runs(split)["B"])
    out = {}
    for cid in cases:
        path = OUT / split / f"k{k}" / f"{cid}.json"
        if path.exists():
            record = json.loads(path.read_text())
            groups = covered_groups(record["judgment"]) | covered_groups(qwen.get(cid, {}))
            out[cid] = {"ss": submitted_ss(record, groups), "cost": cost(record, handoff_only=True),
                       "actions": record["handoff_actions"]}
    return out


def interval(xs: list) -> tuple:
    rng = random.Random(0)
    boots = sorted(statistics.mean(rng.choices(xs, k=len(xs))) for _ in range(N_BOOT))
    return boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT)]


def report(title: str, rows: dict) -> dict:
    a = rows["A: luna alone"]
    summary = {}
    print(f"\n{title}{'':10} submitted-SS    D - A [95% CI]       wins/losses  actions  luna $/case  luna $ total")
    for name, s in rows.items():
        if not s:
            continue
        ss = [100 * float(v["ss"]) for v in s.values()]
        lo, hi = interval(ss)
        diff = [100 * (float(v["ss"]) - float(a[c]["ss"])) for c, v in s.items()]
        d_lo, d_hi = interval(diff)
        paired = "" if s is a else f"{statistics.mean(diff):+5.1f} [{d_lo:+5.1f}, {d_hi:+5.1f}]"
        wins = sum(v["ss"] and not a[c]["ss"] for c, v in s.items())
        losses = sum(a[c]["ss"] and not v["ss"] for c, v in s.items())
        total = sum(v["cost"] for v in s.values())
        summary[name] = {"n": len(s), "ss": statistics.mean(ss), "lo": lo, "hi": hi, "wins": wins, "losses": losses,
                         "diff": statistics.mean(diff), "d_lo": d_lo, "d_hi": d_hi, "cost": total,
                         "actions": statistics.mean(v["actions"] for v in s.values())}
        print(f"{name:22} n={len(s):3}  {statistics.mean(ss):5.1f} ±{(hi - lo) / 2:4.1f}   {paired:21}  "
              f"{wins:3} / {losses:<3}   {statistics.mean(v['actions'] for v in s.values()):5.1f}  "
              f"{total / len(s):10.4f}  {total:11.2f}")
    return summary


def write_table(summary: dict, ks: list) -> None:
    """Success and cost per setup as a Markdown table; hand-off rows show the change from GPT alone with its 95% CI."""
    a = summary["A: luna alone"]
    rows = [("SOI-Prompt", "GPT", "GPT", f"{a['ss']:.1f}", f"{a['cost']:.2f}")]
    soi = [("Qwen", "Qwen", summary["B: Qwen alone (k=0)"])]
    soi += [("Qwen", f"GPT ({k})", summary[f"D: hand-off k={k}"]) for k in ks]
    for gather, execute, s in soi:
        rows.append(("SOI", gather, execute, f"{s['ss']:.1f} ({s['diff']:+.1f} ± {(s['d_hi'] - s['d_lo']) / 2:.1f})",
                     f"{s['cost']:.2f}"))
    lines = ["| Method | Gather | Execute (K) | Success | Cost ($) |", "|---|---|---|---|---|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text("\n".join(lines) + "\n")


def main():
    global SOI_MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--soi-model", default=SOI_MODEL, help="served name of the SOI model that gathers")
    args = ap.parse_args()
    SOI_MODEL = args.soi_model
    combined, summary = {}, {}
    for split in args.splits:
        cases = split_cases(split)
        rows = {"A: luna alone": run_scores(runs(split)["A"], cases), "B: Qwen alone (k=0)": run_scores(runs(split)["B"], cases)}
        rows |= {f"D: hand-off k={k}": handoff(split, k, cases) for k in args.k}
        summary[split] = report(f"{split} ({len(cases)} cases)", rows)
        for name, s in rows.items():
            combined.setdefault(name, {}).update({(split, c): v for c, v in s.items()})
    if len(args.splits) > 1:
        summary["+".join(args.splits)] = report(f"{'+'.join(args.splits)} ({len(combined['A: luna alone'])} cases)", combined)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    write_table(summary["+".join(args.splits)] if len(args.splits) > 1 else summary[args.splits[0]], args.k)


if __name__ == "__main__":
    main()
