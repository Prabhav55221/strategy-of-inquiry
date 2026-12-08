"""Scores Ambig-SWE runs: disclosed recall (user, code, all), submitted-and-disclosed recall (S), localization.
A luna judge maps submissions to fact ids once; the result is cached in the transcript.

    python environments/ambig_swe/score.py results/ambig_swe/<model>/*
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

CASES = REPO_ROOT / "data" / "ambig_swe" / "cases.json"
JUDGE_MODEL = "gpt-5.6-luna"
JUDGE_PROMPT = """Below are facts about a software bug report and the code involved, each with an id, and a list of
statements an engineer submitted. Return the ids of the facts that the submitted statements state, in the same meaning.
A fact counts if any statement (or several together) conveys it; ignore wording differences. Do not count facts that
are only implied.

Facts:
{facts}

Submitted statements:
{submitted}

Return only JSON: {{"covered": ["<id>", ...]}}"""


def facts_of(case: dict) -> list:
    return case["user_facts"] + case["code_facts"]


def judge(record: dict, case: dict) -> list:
    if not record["submitted_facts"]:
        return []
    facts = "\n".join(f"[{f['id']}] {f['text']}" for f in facts_of(case))
    submitted = "\n".join(f"- {s}" for s in record["submitted_facts"])
    text = shared.chat(JUDGE_MODEL, [{"role": "user", "content": JUDGE_PROMPT.format(facts=facts, submitted=submitted)}])
    ids = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text["content"].strip()))["covered"]
    return sorted(set(ids) & {f["id"] for f in facts_of(case)})


def localized(record: dict, case: dict) -> bool:
    """Submission names the fixed file and one of the fixed functions (or the file, for module-level fixes)."""
    text = " ".join(record["submitted_facts"] or [])
    path = case["fix"]["file"]
    if path not in text and Path(path).name not in text:
        return False
    names = {f.split(".")[-1] for f in case["fix"]["functions"]}
    return not names or any(re.search(rf"\b{re.escape(n)}\b", text) for n in names)


def score(path: Path, case: dict) -> dict:
    record = json.loads(path.read_text())
    if "submitted_ids" not in record:
        record["submitted_ids"] = judge(record, case)
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    user, code = {f["id"] for f in case["user_facts"]}, {f["id"] for f in case["code_facts"]}
    disclosed, submitted = set(record["disclosed_ids"]), set(record["submitted_ids"])
    return {"Du": len(user & disclosed) / len(user), "Dc": len(code & disclosed) / len(code),
            "D": len((user | code) & disclosed) / len(user | code),
            "S": len((user | code) & disclosed & submitted) / len(user | code),
            "Loc": localized(record, case), "Q": record["num_questions"], "L": record["num_lookups"],
            "submitted": record["ended_reason"] in ("submitted", "forced_submit")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cases", default=str(CASES))
    args = ap.parse_args()
    cases = {c["instance_id"]: c for c in json.loads(Path(args.cases).read_text())}
    cols = ["Du", "Dc", "D", "S", "Loc"]
    print(f"{'run':36} {'n':>3} " + " ".join(f"{c:>6}" for c in cols) + f" {'Q':>5} {'L':>5} {'submit':>7}")
    for run in args.runs:
        paths = sorted(Path(run).glob("*.json"))
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(lambda p: score(p, cases[p.stem]), paths))
        if not rows:
            continue
        mean = lambda k: statistics.mean(float(r[k]) for r in rows)
        print(f"{Path(run).name:36} {len(rows):3} " + " ".join(f"{100 * mean(c):6.1f}" for c in cols)
              + f" {mean('Q'):5.1f} {mean('L'):5.1f} {100 * mean('submitted'):6.0f}%")


if __name__ == "__main__":
    main()
