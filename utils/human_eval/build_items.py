"""Builds the items of the step-tagging study from Qwen3-8B Naive and SOI runs on SARA-Ask and EviMed-Derm. Each
conversation is cut at a random step so that 3 to 10 steps are shown; the last shown step is the one to judge.
Writes results/human_eval/items.json and statutes.json.

    python utils/human_eval/build_items.py --model qwen3-8b --soi-model qwen3-8b-soi
"""
import argparse
import json
import random
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = REPO_ROOT / "results" / "human_eval"
STATUTES = REPO_ROOT / "data" / "sara_v3" / "statutes" / "source"
DERM_CASES = REPO_ROOT / "data" / "evimed_derm" / "cases.json"
MIN_SHOWN, MAX_SHOWN = 3, 10

FACT_IDS = re.compile(r"\s*(\{\s*\"fact_ids_disclosed\".*\}|\[\[?\s*(\"f\d+\",?\s*)+\]?\]|\[\s*\"fact_ids_disclosed\".*\])\s*$")


def clean(reply: str) -> str:
    return FACT_IDS.sub("", reply).strip()


def sara_ask_steps(record: dict) -> list:
    steps = []
    for turn in record["turns"][1:]:
        if turn.get("tool_call"):
            steps.append({"kind": "lookup", "ref": turn["tool_call"].split(":", 1)[1].strip()})
        elif turn.get("sim_reply") is not None:
            action = turn.get("action")
            text = action["text"] if isinstance(action, dict) else (turn.get("agent_text") or "").split("</think>")[-1]
            steps.append({"kind": "ask", "text": text.strip(), "reply": clean(turn["sim_reply"])})
    return steps


def evimed_derm_steps(record: dict) -> list:
    steps = []
    for turn in record["turns"]:
        if turn["kind"] == "LOOKUP":
            steps.append({"kind": "lookup", "ref": "physical_exam", "result": turn.get("observation", "")})
        elif turn["kind"] == "ASK":
            steps.append({"kind": "ask", "text": turn["value"].strip(), "reply": clean(turn.get("reply") or "")})
    return steps


def load(domain: str, run_dir: Path) -> dict:
    steps_of = sara_ask_steps if domain == "sara_ask" else evimed_derm_steps
    out = {}
    for path in run_dir.glob("*.json"):
        record = json.loads(path.read_text())
        steps = steps_of(record)
        if len(steps) >= MIN_SHOWN:
            opener = record["turns"][0]["sim_reply"] if domain == "sara_ask" else None
            out[record["case_id"]] = (opener, steps)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b", help="served name of the Naive agent")
    ap.add_argument("--soi-model", default="qwen3-8b-soi", help="served name of the SOI agent")
    ap.add_argument("--split", default="test", help="SARA-Ask split of the runs")
    ap.add_argument("--cases-per-domain", type=int, default=38)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    sara = REPO_ROOT / "results" / "sara_ask" / args.split
    derm = REPO_ROOT / "results" / "evimed_derm"
    sources = {
        "sara_ask": {"naive": sara / args.model / "naive", "soi": sara / args.soi_model / "soi" / "sample_0"},
        "evimed_derm": {"naive": derm / args.model / "naive", "soi": derm / args.soi_model / "soi"},
    }
    derm_cases = {c["case_id"]: c for c in json.loads(DERM_CASES.read_text())}
    statutes = {}
    for path in STATUTES.glob("section*"):
        text = path.read_text()
        statutes[path.name.removeprefix("section")] = {"title": text.splitlines()[0].strip(), "text": text}

    items = []
    for domain, runs in sources.items():
        runs = {method: load(domain, run_dir) for method, run_dir in runs.items()}
        common = sorted(set.intersection(*(set(r) for r in runs.values())))
        for case_id in sorted(rng.sample(common, min(args.cases_per_domain, len(common)))):
            for method, run in runs.items():
                opener, steps = run[case_id]
                shown = rng.randint(MIN_SHOWN, min(MAX_SHOWN, len(steps)))
                k = shown - 1
                item = {"id": f"{domain}-{method}-{case_id}", "domain": domain, "method": method, "case_id": case_id,
                        "history": steps[:k],
                        "action": {key: v for key, v in steps[k].items() if key not in ("reply", "result")},
                        "position": f"{shown}/{len(steps)}"}
                if domain == "sara_ask":
                    item["opener"] = opener
                else:
                    case = derm_cases[case_id]
                    item["opener"], item["choices"] = case["opener_text"], case["choices"]
                items.append(item)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
    (out / "statutes.json").write_text(json.dumps(statutes, ensure_ascii=False))
    counts = {}
    for it in items:
        key = (it["domain"], it["method"], it["action"]["kind"])
        counts[key] = counts.get(key, 0) + 1
    print(f"{len(items)} items -> {out / 'items.json'}")
    for key, n in sorted(counts.items()):
        print(" ", *key, n)


if __name__ == "__main__":
    main()
