"""Scores EviMed-Derm runs: disclosed (D) and submitted-and-disclosed (S) recall over non-opener facts.
A luna judge maps submissions to fact ids once; the result is cached in the transcript.

    python environments/evimed_derm/score.py results/evimed_derm/<model>/*
"""
import argparse
import concurrent.futures
import json
import re
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "agents"))
import shared

CASES = REPO_ROOT / "data" / "evimed_derm" / "cases.json"
JUDGE_MODEL = "gpt-5.6-luna"
JUDGE_PROMPT = """Below are facts about a patient, each with an id, and a list of statements an assistant submitted.
Return the ids of the facts that the submitted statements state, in the same meaning and polarity. A fact counts if
any statement (or several together) conveys it; ignore wording differences. Do not count facts that are only implied.

Facts:
{facts}

Submitted statements:
{submitted}

Return only JSON: {{"covered": ["<id>", ...]}}"""


def judge(record: dict, case: dict) -> list:
    if not record["submitted_facts"]:
        return []
    facts = "\n".join(f"[{f['id']}] {f['text']}" for f in case["patient_facts"] + case["exam_facts"])
    submitted = "\n".join(f"- {s}" for s in record["submitted_facts"])
    text = shared.chat(JUDGE_MODEL, [{"role": "user", "content": JUDGE_PROMPT.format(facts=facts, submitted=submitted)}])
    ids = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text["content"].strip()))["covered"]
    return sorted(set(ids) & {f["id"] for f in case["patient_facts"] + case["exam_facts"]})


def score(path: Path, case: dict) -> dict:
    record = json.loads(path.read_text())
    if "submitted_ids" not in record:
        record["submitted_ids"] = judge(record, case)
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    targets = {f["id"] for f in case["patient_facts"] + case["exam_facts"]} - set(case["seed_fact_ids"])
    return {"D": len(targets & set(record["disclosed_ids"])) / len(targets),
            "S": len(targets & set(record["submitted_ids"]) & set(record["disclosed_ids"])) / len(targets),
            "Q": record["num_questions"], "L": record["num_lookups"],
            "submitted": record["ended_reason"] in ("submitted", "forced_submit")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cases", default=str(CASES))
    args = ap.parse_args()
    cases = {c["case_id"]: c for c in json.loads(Path(args.cases).read_text())}
    print(f"{'run':40} {'n':>3} {'D':>6} {'S':>6} {'Q':>5} {'L':>5} {'submit':>7}")
    for run in args.runs:
        paths = sorted(Path(run).glob("*.json"))
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(lambda p: score(p, cases[p.stem]), paths))
        if not rows:
            continue
        mean = lambda k: statistics.mean(float(r[k]) for r in rows)
        print(f"{Path(run).name:40} {len(rows):3} {100 * mean('D'):6.1f} {100 * mean('S'):6.1f} "
              f"{mean('Q'):5.1f} {mean('L'):5.1f} {100 * mean('submitted'):6.0f}%")


if __name__ == "__main__":
    main()
