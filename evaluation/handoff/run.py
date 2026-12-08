"""Hand-off on SARA-Ask: Qwen SOI gathers and submits facts; luna gets the opener plus that fact list, may take up
to k more actions (ASK the taxpayer or LOOKUP a statute), then submits. The simulator keeps Qwen's Q&A history.

    python evaluation/handoff/run.py --splits test --k 1 2 [--n-cases 2]
"""
import argparse
import concurrent.futures
import json
from pathlib import Path

import score
from score import CASES_DIR, OUT, runs, split_cases
import dialogue
import shared
from fact_metrics import judge_submission

PROMPT = (Path(__file__).resolve().parent / "prompts" / "finisher_sara.md").read_text()


def sim_history(qwen: dict) -> list:
    messages = [{"role": "system", "content": dialogue.build_user_sim_prompt(qwen, CASES_DIR)}]
    for t in qwen["turns"]:
        if t.get("seeded"):
            messages.append({"role": "assistant", "content": t["sim_reply"]})
        elif t.get("sim_response") is not None:
            messages += [{"role": "user", "content": t["visible_to_sim"]},
                         {"role": "assistant", "content": t["sim_response"]["content"]}]
    return messages


def handoff(qwen_dir, case_id: str, k: int, model: str) -> dict:
    qwen = json.loads((qwen_dir / f"{case_id}.json").read_text())
    opener = next(t["sim_reply"] for t in qwen["turns"] if t.get("seeded"))
    facts = "\n".join(f"- {f}" for f in qwen["submitted_facts"] or []) or "(none)"
    agent = [{"role": "system", "content": PROMPT.replace("{{BUDGET}}", str(k))
                                                 .replace("{{TOOL_CATALOG}}", dialogue.render_tool_catalog())},
             {"role": "user", "content": f"Opening message from the taxpayer:\n{opener}\n\n"
                                         f"Hand-off from the junior assistant:\n{facts}"}]
    sim = sim_history(qwen)
    tokens = dict.fromkeys(["agent_prompt_tokens", "agent_completion_tokens", "sim_prompt_tokens",
                            "sim_completion_tokens"], 0)
    turns, submitted, ended = [], None, "max_actions"

    def call(messages, who):
        response = shared.chat(model, messages)
        tokens[f"{who}_prompt_tokens"] += response["prompt_tokens"]
        tokens[f"{who}_completion_tokens"] += response["completion_tokens"]
        return response

    for step in range(k + 1):
        if step == k:
            agent.append({"role": "user", "content": dialogue.FORCE_SUBMIT_NOTICE})
        response = call(agent, "agent")
        text = response["content"]
        agent.append({"role": "assistant", "content": text})
        turn = {"agent_response": response, "agent_text": text, "sim_response": None, "sim_reply": None,
                "fact_ids_disclosed": None, "handoff": True}
        turns.append(turn)
        submitted = dialogue.extract_submitted_facts(text)
        if submitted is not None:
            ended = "submitted" if step < k else "forced_submit"
            break
        if step == k:
            break
        section = dialogue.extract_lookup_request(text)
        if section is not None:
            turn["tool_call"] = f"LOOKUP:{section}"
            agent.append({"role": "user", "content": dialogue.lookup_section_text(section)})
            continue
        question, _ = dialogue.extract_ask_question(text)
        sim.append({"role": "user", "content": question})
        sim_response = call(sim, "sim")
        sim.append({"role": "assistant", "content": sim_response["content"]})
        parsed = dialogue.parse_sim_json(sim_response["content"])
        turn.update(visible_to_sim=question, sim_response=sim_response, sim_reply=parsed["reply"],
                    fact_ids_disclosed=parsed["fact_ids_disclosed"])
        agent.append({"role": "user", "content": parsed["reply"]})

    return {**qwen, "agent_model": model, "method": f"handoff_k{k}", "ended_reason": ended,
            "turns": qwen["turns"] + turns, "submitted_facts": submitted, "qwen_submitted_facts": qwen["submitted_facts"],
            "handoff_k": k, "handoff_actions": len(turns) - 1, "token_totals": tokens,
            "num_questions": sum(t["sim_response"] is not None for t in turns),
            "num_lookups": sum("tool_call" in t for t in turns)}


def run_case(split: str, case_id: str, k: int, model: str, groups: dict) -> str:
    path = OUT / split / f"k{k}" / f"{case_id}.json"
    if path.exists():
        return f"skip {case_id}"
    try:
        record = handoff(runs(split)["B"], case_id, k, model)
        record["judgment"] = judge_submission(record, groups[case_id], model)
    except Exception as error:
        return f"FAILED {split} k{k} {case_id}: {type(error).__name__}: {error}"
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    return f"{split} k{k} {case_id}: {record['ended_reason']}, {record['num_questions']}Q/{record['num_lookups']}L"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--n-cases", type=int, default=None, help="first n cases of each split")
    ap.add_argument("--model", default="gpt-5.6-luna")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--soi-model", default=score.SOI_MODEL, help="served name of the SOI model that gathers")
    args = ap.parse_args()
    score.SOI_MODEL = args.soi_model
    for split in args.splits:
        cases = split_cases(split)[:args.n_cases]
        groups = {r["case_id"]: r["required_groups"]
                  for r in json.loads((runs(split)["B"] / ".eval" / "fact_collection_rows.json").read_text())}
        for k in args.k:
            (OUT / split / f"k{k}").mkdir(parents=True, exist_ok=True)
            with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
                for result in pool.map(lambda c: run_case(split, c, k, args.model, groups), cases):
                    print(" ", result)


if __name__ == "__main__":
    main()
