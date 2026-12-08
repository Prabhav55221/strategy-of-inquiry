"""Builds the canonical episode dict from a run_scoreboard_construction result."""
import hashlib
import time


def strip_statute_text(turn: dict) -> dict:
    """Drops statute text from a turn (hydrated later by build_sft_jsonl.py)."""
    t = dict(turn)
    if "statute_text" in t:
        t["observation"] = {"section": t["action"]["section"]}
        del t["statute_text"]
    return t


def submitted_facts(turns: list) -> list:
    for t in turns:
        if t.get("action", {}).get("type") == "SUBMIT":
            return t["action"]["facts"]
    return []


def with_load_bearing(fact_sheet: list, load_bearing_ids: set) -> list:
    return [dict(e, load_bearing=bool(set(e["fact_ids"]) & load_bearing_ids)) for e in fact_sheet]


def prompt_hash(system_prompt_path) -> str:
    return hashlib.sha256(system_prompt_path.read_bytes()).hexdigest()[:12]


def build(case: dict, result: dict, suff: dict, base_case_ids: list, split: str,
          load_bearing_ids: set, attempt: int, system_prompt_path) -> dict:
    accepted = result["ended_reason"] == "submit" and suff["sufficient"]
    if accepted:
        reject_reason = None
    elif result["ended_reason"] != "submit":
        reject_reason = "no_submit"
    else:
        reject_reason = "insufficient"

    disclosed_lb = load_bearing_ids & set(result["disclosed_fact_ids"])

    return {
        "meta": {
            "case_id": case["case_id"], "base_case_ids": base_case_ids, "split": split,
            "gold_amount": case["gold_amount"],
            "constructor_model": result["constructor_model"], "sim_model": result["sim_model"],
            "system_prompt_hash": prompt_hash(system_prompt_path),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "attempt": attempt, "accepted": accepted, "reject_reason": reject_reason,
        },
        "inputs": {
            "opener": result["opener"],
            "fact_sheet": with_load_bearing(case["fact_sheet"], load_bearing_ids),
        },
        "turns": [strip_statute_text(t) for t in result["turns"]],
        "outcome": {
            "submitted_facts": submitted_facts(result["turns"]),
            "solver_outcome": suff["outcome"], "sufficient": suff["sufficient"],
            "load_bearing_disclosed": f"{len(disclosed_lb)}/{len(load_bearing_ids)}",
            "disclosed_fact_ids": result["disclosed_fact_ids"],
        },
        "tokens": {"token_totals": result["token_totals"], "call_log": result["call_log"]},
    }
