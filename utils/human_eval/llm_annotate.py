"""LLM pre-annotation of the human-eval items: per-step tags with text spans, and a 1-5 score.
Writes results/human_eval/annotations/llm/<model>.json in the same schema as the human annotations, plus spans and
reasons.

    python utils/human_eval/llm_annotate.py --n-items 3        # inspect first
    python utils/human_eval/llm_annotate.py
"""
import argparse
import concurrent.futures
import json
import random
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "agents"))
import shared

DATA = REPO_ROOT / "results" / "human_eval"
PROMPT = (Path(__file__).resolve().parent / "prompts" / "llm_judge.md").read_text()
STATUTES = {}
TAGS = ["Wrong target", "Redundant", "Irrelevant", "Hard to answer"]
PERSON = {"sara_ask": "Taxpayer", "evimed_derm": "Patient"}


def step_text(item: dict, step: dict) -> str:
    """What the agent did, as shown to both the LLM and the human annotators."""
    if step["kind"] == "ask":
        return step["text"].strip()
    if item["domain"] == "sara_ask":
        return STATUTES.get(step["ref"], {}).get("title", f"§{step['ref']}")
    return "Physical exam"


def render(item: dict) -> str:
    person = PERSON[item["domain"]]
    steps = item["history"] + [item["action"]]
    if item["domain"] == "sara_ask":
        lines = ["Case type: tax filing. The agent can ask the taxpayer or look up a statute."]
    else:
        lines = ["Case type: skin diagnosis. The agent can ask the patient or look up the physical exam.",
                 "Candidate diagnoses: " + ", ".join(item.get("choices") or [])]
    lines += ["", f"Opening message from the {person.lower()}:", item["opener"].strip()]
    for i, step in enumerate(steps, start=1):
        last = i == len(steps)
        ask = step["kind"] == "ask"
        lines += ["", f"Step {i} ({'question' if ask else 'lookup'}{', latest step' if last else ''})",
                  f"Agent {'asked' if ask else 'looked up'}: {step_text(item, step)}"]
        if last:
            lines.append("(The answer to this step is not shown.)")
        elif ask:
            lines.append(f"{person} replied: {(step.get('reply') or '').strip()}")
        elif step.get("result"):
            lines.append(f"Exam result: {step['result'].strip()}")
    return "\n".join(lines)


def validate(item: dict, out: dict) -> str | None:
    """Error message, or None if the output is usable."""
    steps = item["history"] + [item["action"]]
    if [s.get("step") for s in out.get("steps", [])] != list(range(1, len(steps) + 1)):
        return f"'steps' must list steps 1 to {len(steps)} in order"
    for s in out["steps"]:
        step = steps[s["step"] - 1]
        text = step_text(item, step)
        if len({f.get("tag") for f in s["flags"]}) != len(s["flags"]):
            return f"step {s['step']} repeats a tag"
        for f in s["flags"]:
            if f.get("tag") not in TAGS or (f["tag"] == "Hard to answer" and step["kind"] != "ask"):
                return f"step {s['step']}: invalid tag {f.get('tag')!r}"
            if not f.get("span") or f["span"] not in text:
                return f"step {s['step']}: span {f.get('span')!r} is not an exact substring of the step's text {text!r}"
    if out.get("score") not in (1, 2, 3, 4, 5):
        return "'score' must be a whole number from 1 to 5"
    return None


def annotate(item: dict, model: str) -> dict:
    messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": render(item)}]
    error = None
    for _ in range(2):
        response = shared.chat(model, messages, response_format={"type": "json_object"})
        messages.append({"role": "assistant", "content": response["content"]})
        try:
            out = json.loads(response["content"])
            error = validate(item, out)
        except (json.JSONDecodeError, TypeError, KeyError, AttributeError) as e:
            error = f"invalid JSON output: {e}"
        if error is None:
            break
        messages.append({"role": "user", "content": f"Your output has a problem: {error}. Return the corrected JSON only."})
    if error:
        raise ValueError(error)
    flags = {str(s["step"] - 1): s["flags"] for s in out["steps"] if s["flags"]}
    return {"item_id": item["id"], "domain": item["domain"], "method": item["method"], "case_id": item["case_id"],
            "annotator": model, "n_steps": len(out["steps"]),
            "tags": {k: [f["tag"] for f in v] for k, v in flags.items()},
            "spans": {k: {f["tag"]: f["span"] for f in v} for k, v in flags.items()},
            "reasons": {k: {f["tag"]: f["reason"] for f in v} for k, v in flags.items()},
            "score": out["score"], "note": out.get("score_reason", ""),
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--items", default="items.json")
    ap.add_argument("--n-items", type=int, default=None, help="n random items (seeded), for a trial")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--print", action="store_true", help="print the rendered input of the first item and exit")
    args = ap.parse_args()
    STATUTES.update(json.loads((DATA / "statutes.json").read_text()))
    items = json.loads((DATA / args.items).read_text())["items"]
    if args.n_items:
        items = random.Random(0).sample(items, args.n_items)
    if args.print:
        print(PROMPT, "\n\n=== USER ===\n", render(items[0]))
        return

    path = DATA / "annotations" / "llm" / f"{args.model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to annotate")
    lock = threading.Lock()

    def run(item):
        try:
            result = annotate(item, args.model)
        except Exception as e:
            return f"FAILED {item['id']}: {type(e).__name__}: {e}"
        with lock:
            done[item["id"]] = result
            path.write_text(json.dumps(done, indent=1, ensure_ascii=False))
        return f"{item['id']}: score {result['score']}, tags {result['tags']}"

    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        for line in pool.map(run, todo):
            print(" ", line)
    print(f"wrote {path} ({len(done)} items)")


if __name__ == "__main__":
    main()
