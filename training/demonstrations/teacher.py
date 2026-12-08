"""Teacher demonstrations: the teacher builds a scoreboard against a stateless taxpayer simulator."""
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "agents", REPO_ROOT / "environments" / "sara_ask"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dialogue as _dialogue
from ablation import query_with_fact_subset, case_goal

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
SYSTEM_PROMPT_PATH = PROMPTS_DIR / "teacher_system.md"
USER_PROMPT_PATH = PROMPTS_DIR / "teacher_user.md"
MAX_TURNS = 25


def build_teacher_system_prompt() -> str:
    """Case-independent system prompt with the tool catalog filled in."""
    template = SYSTEM_PROMPT_PATH.read_text()
    return template.replace("{{TOOL_CATALOG}}", _dialogue.render_tool_catalog())


def build_teacher_user_prompt(case: dict, opener: str, cases_dir: Path = None) -> str:
    """Per-case user prompt: gold fact sheet plus opener."""
    cases_dir = cases_dir or _dialogue.CASES_DIR
    person, year, _gold = case_goal(case["case_id"], cases_dir)
    template = USER_PROMPT_PATH.read_text()
    return (template.replace("{{PERSON}}", person)
                     .replace("{{YEAR}}", str(year))
                     .replace("{{OPENER}}", opener)
                     .replace("{{FACT_SHEET}}", _dialogue.render_fact_sheet_block(case["fact_sheet"])))


def parse_json_response(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def lookup_reply(section: str) -> str:
    """Verbatim statute text for a section."""
    return _dialogue.lookup_section_text(section)


def narrow_sim_reply(model: str, case: dict, question: str, cases_dir: Path) -> dict:
    """Stateless taxpayer-sim reply to one question (user_sim.md prompt, no history)."""
    import shared
    sim_prompt = _dialogue.build_user_sim_prompt(case, cases_dir)
    messages = [{"role": "system", "content": sim_prompt}, {"role": "user", "content": question}]
    response = shared.chat(model, messages)
    parsed = _dialogue.parse_sim_json(response["content"])
    return {**parsed, "prompt_tokens": response["prompt_tokens"],
            "completion_tokens": response["completion_tokens"],
            "cached_tokens": response["cached_tokens"],
            "cache_write_tokens": response["cache_write_tokens"]}


def construct_turn(model: str, agent_messages: list) -> dict:
    """One constructor call; appends its raw response to agent_messages."""
    import shared
    response = shared.chat(model, agent_messages)
    agent_messages.append({"role": "assistant", "content": response["content"]})
    try:
        parsed = parse_json_response(response["content"])
        error = None
    except (json.JSONDecodeError, TypeError) as e:
        parsed, error = None, repr(e)
    return {"parsed": parsed, "raw_content": response["content"], "parse_error": error,
            "prompt_tokens": response["prompt_tokens"], "completion_tokens": response["completion_tokens"],
            "reasoning_tokens": response["reasoning_tokens"], "cached_tokens": response["cached_tokens"],
            "cache_write_tokens": response["cache_write_tokens"]}


def run_scoreboard_construction(case: dict, opener: str, constructor_model: str, sim_model: str,
                             max_turns: int = MAX_TURNS, cases_dir: Path = None,
                             seed_fact_ids: list = None) -> dict:
    """Runs one episode until SUBMIT or max_turns. disclosed_fact_ids starts from seed_fact_ids
    (the opener's facts) and accumulates the sim's fact_ids_disclosed."""
    cases_dir = cases_dir or _dialogue.CASES_DIR
    system_prompt = build_teacher_system_prompt()
    user_prompt = build_teacher_user_prompt(case, opener, cases_dir)
    agent_messages = [{"role": "system", "content": system_prompt},
                       {"role": "user", "content": user_prompt}]

    turns, disclosed_fact_ids = [], set(seed_fact_ids or [])
    token_totals = {"constructor_prompt_tokens": 0, "constructor_completion_tokens": 0,
                     "constructor_reasoning_tokens": 0, "constructor_cached_tokens": 0,
                     "constructor_cache_write_tokens": 0, "sim_prompt_tokens": 0,
                     "sim_completion_tokens": 0, "sim_cached_tokens": 0, "sim_cache_write_tokens": 0}
    call_log = []
    ended_reason = "max_turns"

    for turn_idx in range(1, max_turns + 1):
        result = construct_turn(constructor_model, agent_messages)
        token_totals["constructor_prompt_tokens"] += result["prompt_tokens"]
        token_totals["constructor_completion_tokens"] += result["completion_tokens"]
        token_totals["constructor_reasoning_tokens"] += result["reasoning_tokens"]
        token_totals["constructor_cached_tokens"] += result["cached_tokens"]
        token_totals["constructor_cache_write_tokens"] += result["cache_write_tokens"]
        call_log.append({"turn": turn_idx, "role": "constructor", "model": constructor_model,
                          "prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
                          "cached_tokens": result["cached_tokens"], "cache_write_tokens": result["cache_write_tokens"],
                          "reasoning_tokens": result["reasoning_tokens"]})

        if result["parsed"] is None or "action" not in result["parsed"]:
            ended_reason = "parse_error"
            turns.append({"turn": turn_idx, "parse_error": result["parse_error"] or "missing 'action' key",
                          "raw_content": result["raw_content"]})
            break

        parsed = result["parsed"]
        parsed["turn"] = turn_idx
        turns.append(parsed)
        action = parsed["action"]

        if action["type"] == "SUBMIT":
            ended_reason = "submit"
            break
        elif action["type"] == "ASK":
            sim = narrow_sim_reply(sim_model, case, action["text"], cases_dir)
            token_totals["sim_prompt_tokens"] += sim["prompt_tokens"]
            token_totals["sim_completion_tokens"] += sim["completion_tokens"]
            token_totals["sim_cached_tokens"] += sim["cached_tokens"]
            token_totals["sim_cache_write_tokens"] += sim["cache_write_tokens"]
            call_log.append({"turn": turn_idx, "role": "sim", "model": sim_model,
                              "prompt_tokens": sim["prompt_tokens"], "completion_tokens": sim["completion_tokens"],
                              "cached_tokens": sim["cached_tokens"], "cache_write_tokens": sim["cache_write_tokens"],
                              "reasoning_tokens": 0})
            disclosed_fact_ids.update(sim.get("fact_ids_disclosed") or [])
            parsed["reply"] = sim["reply"]
            parsed["fact_ids_disclosed"] = sim.get("fact_ids_disclosed") or []
            parsed["sim_json_parse_error"] = sim.get("parse_error")
            agent_messages.append({"role": "user", "content": sim["reply"]})
        elif action["type"] == "LOOKUP":
            statute_text = lookup_reply(action["section"])
            parsed["statute_text"] = statute_text
            agent_messages.append({"role": "user", "content": statute_text})
        else:
            ended_reason = f"unknown_action:{action.get('type')}"
            break

    num_lookups = sum(1 for t in turns if t.get("action", {}).get("type") == "LOOKUP")
    num_questions = sum(1 for t in turns if t.get("action", {}).get("type") == "ASK")
    return {"case_id": case["case_id"], "opener": opener, "system_prompt": system_prompt,
            "user_prompt": user_prompt, "turns": turns,
            "disclosed_fact_ids": sorted(disclosed_fact_ids), "ended_reason": ended_reason,
            "num_lookups": num_lookups, "num_questions": num_questions, "token_totals": token_totals,
            "call_log": call_log, "constructor_model": constructor_model, "sim_model": sim_model}


def check_sufficiency(case_id: str, disclosed_fact_ids, cases_dir: Path = None) -> dict:
    """Whether the disclosed facts alone let the solver derive the gold amount."""
    cases_dir = cases_dir or _dialogue.CASES_DIR
    if not disclosed_fact_ids:
        return {"outcome": "no_facts_disclosed", "gold": None, "sufficient": False}
    outcome, gold = query_with_fact_subset(case_id, set(disclosed_fact_ids), cases_dir)
    return {"outcome": outcome, "gold": gold, "sufficient": (outcome == "same")}
