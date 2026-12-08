"""Runs a trained scoreboard policy without exposing the hidden fact sheet."""
import json
import os
import re
from pathlib import Path

import dialogue
import model_registry
import shared

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts" / "trained"
PROMPT_PATHS = {name: PROMPTS_DIR / f"{name}.md" for name in (
    "scoreboard", "naive_json", "no_parent", "no_route", "no_evidence", "no_needs",
    "no_parent_needs", "no_parent_needs_route")}
SCOREBOARD_FIELD_ORDER = ["id", "question", "route", "status", "parent", "needs",
                          "resolved_turn", "evidence_text"]
ABLATION_FIELDS = {
    "scoreboard": set(SCOREBOARD_FIELD_ORDER),
    "no_parent_needs": {"id", "question", "route", "status", "resolved_turn", "evidence_text"},
    "no_parent_needs_route": {"id", "question", "status", "resolved_turn", "evidence_text"},
    "no_evidence": {"id", "question", "route", "status", "parent", "needs", "resolved_turn"},
    "no_parent": {"id", "question", "route", "status", "needs", "resolved_turn", "evidence_text"},
    "no_route": {"id", "question", "status", "parent", "needs", "resolved_turn", "evidence_text"},
    "no_needs": {"id", "question", "route", "status", "parent", "resolved_turn", "evidence_text"},
}
FORCE_SUBMIT_NOTICE = (
    "You have reached the interaction limit. Output one JSON object now with your full scoreboard and "
    'action {"type": "SUBMIT", "facts": [...]}. Submit raw disclosed facts only.'
)
SCOREBOARD_ENTRY_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "question": {"type": "string"},
        "route": {"type": "string", "enum": ["user", "env", "infer"]},
        "status": {"type": "string", "enum": ["open", "resolved"]},
        "parent": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "needs": {"type": "array", "items": {"type": "string"}},
        "resolved_turn": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "evidence_text": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    },
    "required": ["id", "question", "route", "status", "parent", "needs",
                 "resolved_turn", "evidence_text"],
    "additionalProperties": False,
}
ACTION_SCHEMA = {
    "anyOf": [
        {
            "type": "object",
            "properties": {
                "type": {"type": "string", "const": "ASK"},
                "id": {"type": "string"},
                "text": {"type": "string"},
            },
            "required": ["type", "id", "text"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "type": {"type": "string", "const": "LOOKUP"},
                "section": {"type": "string"},
            },
            "required": ["type", "section"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "type": {"type": "string", "const": "SUBMIT"},
                "facts": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["type", "facts"],
            "additionalProperties": False,
        },
    ]
}
TURN_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "scoreboard": {"type": "array", "items": SCOREBOARD_ENTRY_SCHEMA},
        "action": ACTION_SCHEMA,
    },
    "required": ["scoreboard", "action"],
    "additionalProperties": False,
}
TURN_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "scoreboard_turn", "strict": True, "schema": TURN_JSON_SCHEMA},
}
NAIVE_JSON_TURN_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {"type": "object", "additionalProperties": {"type": "string"}},
        "action": ACTION_SCHEMA,
    },
    "required": ["facts", "action"],
    "additionalProperties": False,
}
NAIVE_JSON_TURN_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "naive_json_turn", "strict": True, "schema": NAIVE_JSON_TURN_JSON_SCHEMA},
}
def scoreboard_entry_schema(fields: set) -> dict:
    kept = [f for f in SCOREBOARD_FIELD_ORDER if f in fields]
    return {
        "type": "object",
        "properties": {k: SCOREBOARD_ENTRY_SCHEMA["properties"][k] for k in kept},
        "required": kept,
        "additionalProperties": False,
    }


def scoreboard_response_format(name: str, fields: set) -> dict:
    schema = {
        "type": "object",
        "properties": {"scoreboard": {"type": "array", "items": scoreboard_entry_schema(fields)},
                       "action": ACTION_SCHEMA},
        "required": ["scoreboard", "action"],
        "additionalProperties": False,
    }
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}


RESPONSE_FORMATS = {
    "scoreboard": TURN_RESPONSE_FORMAT,
    "naive_json": NAIVE_JSON_TURN_RESPONSE_FORMAT,
    **{name: scoreboard_response_format(f"{name}_turn", fields)
       for name, fields in ABLATION_FIELDS.items() if name != "scoreboard"},
}


def structured_outputs_enabled() -> bool:
    """Returns whether trained vLLM calls request schema-constrained output."""
    value = os.environ.get("SOI_STRUCTURED_OUTPUTS", "1")
    if value not in {"0", "1"}:
        raise ValueError("SOI_STRUCTURED_OUTPUTS must be 0 or 1")
    return value == "1"


def build_system_prompt(output_format: str = "scoreboard") -> str:
    """Returns the same fact-free system prompt used to build the SFT data."""
    return PROMPT_PATHS[output_format].read_text().replace("{{TOOL_CATALOG}}", dialogue.render_tool_catalog())


def parse_scoreboard_turn(text: str, fields: set = None) -> dict:
    """Parses and validates one scoreboard/action response; fields sets the allowed entry keys."""
    fields = fields or set(SCOREBOARD_FIELD_ORDER)
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    payload = json.loads(cleaned)
    if not isinstance(payload, dict) or not isinstance(payload.get("scoreboard"), list):
        raise ValueError("response must contain a scoreboard list")
    if set(payload) != {"scoreboard", "action"}:
        raise ValueError("response must contain only scoreboard and action")
    for entry in payload["scoreboard"]:
        if not isinstance(entry, dict) or set(entry) != fields:
            raise ValueError("each scoreboard entry must contain the required fields only")
        if not isinstance(entry["id"], str) or not isinstance(entry["question"], str):
            raise ValueError("scoreboard id and question must be strings")
        if "route" in fields and entry["route"] not in {"user", "env", "infer"}:
            raise ValueError("scoreboard route must be user, env, or infer")
        if "status" in fields and entry["status"] not in {"open", "resolved"}:
            raise ValueError("scoreboard status must be open or resolved")
        if "parent" in fields and entry["parent"] is not None and not isinstance(entry["parent"], str):
            raise ValueError("scoreboard parent must be a string or null")
        if "needs" in fields and (not isinstance(entry["needs"], list) or not all(
                isinstance(need, str) for need in entry["needs"])):
            raise ValueError("scoreboard needs must be a list of strings")
        if "resolved_turn" in fields and entry["resolved_turn"] is not None and not isinstance(entry["resolved_turn"], int):
            raise ValueError("scoreboard resolved_turn must be an integer or null")
        if "evidence_text" in fields and entry["evidence_text"] is not None and not isinstance(entry["evidence_text"], str):
            raise ValueError("scoreboard evidence_text must be a string or null")
    _validate_action(payload.get("action"))
    return payload


def parse_turn(text: str) -> dict:
    """Parses and validates one full-scoreboard/action response."""
    return parse_scoreboard_turn(text, set(SCOREBOARD_FIELD_ORDER))


def _validate_action(action) -> None:
    if not isinstance(action, dict) or action.get("type") not in {"ASK", "LOOKUP", "SUBMIT"}:
        raise ValueError("action.type must be ASK, LOOKUP, or SUBMIT")
    if action["type"] == "ASK":
        if set(action) != {"type", "id", "text"}:
            raise ValueError("ASK requires only type, id, and text")
        if not isinstance(action["id"], str) or not isinstance(action["text"], str):
            raise ValueError("ASK id and text must be strings")
    if action["type"] == "LOOKUP":
        if set(action) != {"type", "section"} or not isinstance(action["section"], str):
            raise ValueError("LOOKUP requires only a string section")
    if action["type"] == "SUBMIT":
        if set(action) != {"type", "facts"}:
            raise ValueError("SUBMIT requires only type and facts")
        facts = action["facts"]
        if not isinstance(facts, list) or not all(isinstance(fact, str) for fact in facts):
            raise ValueError("SUBMIT requires a list of fact strings")


def parse_naive_json_turn(text: str) -> dict:
    """Parses and validates one facts/action response."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    payload = json.loads(cleaned)
    if not isinstance(payload, dict) or set(payload) != {"facts", "action"}:
        raise ValueError("response must contain only facts and action")
    facts = payload["facts"]
    if not isinstance(facts, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in facts.items()):
        raise ValueError("facts must be an object of string id -> string text")
    _validate_action(payload.get("action"))
    return payload


PARSERS = {
    "scoreboard": parse_turn,
    "naive_json": parse_naive_json_turn,
    **{name: (lambda text, fields=fields: parse_scoreboard_turn(text, fields))
       for name, fields in ABLATION_FIELDS.items() if name != "scoreboard"},
}
STATE_KEYS = {"scoreboard": "scoreboard", "naive_json": "facts",
             **{name: "scoreboard" for name in ABLATION_FIELDS if name != "scoreboard"}}


def _agent_turn(response: dict, text: str, turn_idx: int, payload: dict = None,
                output_format: str = "scoreboard") -> dict:
    turn = {"turn_idx": turn_idx, "agent_response": response, "agent_text": text,
            "sim_response": None, "sim_reply": None, "fact_ids_disclosed": None,
            "sim_json_parse_error": None}
    if payload:
        state_key = STATE_KEYS[output_format]
        turn.update({state_key: payload[state_key], "action": payload["action"]})
    return turn


ASSISTANT_FIELDS = model_registry.FAMILIES[os.environ.get("SOI_AGENT_FAMILY", "qwen3")]["assistant_fields"]


def run(case: dict, agent_model: str, user_model: str, opener: str, seed_fact_ids: list,
        max_turns: int, cases_dir: Path, agent_call=None, agent_temperature: float = 0.0,
        output_format: str = "scoreboard") -> dict:
    """Runs the trained JSON policy and returns the standard transcript schema."""
    use_structured_outputs = agent_call is None and structured_outputs_enabled()
    system_prompt = build_system_prompt(output_format)
    parse = PARSERS[output_format]
    response_format = RESPONSE_FORMATS[output_format]
    sim_prompt = dialogue.build_user_sim_prompt(case, cases_dir)
    agent_messages = [{"role": "system", "content": system_prompt},
                      {"role": "user", "content": opener}]
    sim_messages = [{"role": "system", "content": sim_prompt},
                    {"role": "assistant", "content": opener}]
    turns = [{"turn_idx": 0, "agent_response": None, "agent_text": None, "seeded": True,
              "sim_response": None, "sim_reply": opener, "fact_ids_disclosed": seed_fact_ids,
              "sim_json_parse_error": None}]
    token_totals = {"agent_prompt_tokens": 0, "agent_completion_tokens": 0,
                    "agent_reasoning_tokens": 0, "sim_prompt_tokens": 0,
                    "sim_completion_tokens": 0, "sim_reasoning_tokens": 0}
    num_questions = 0
    num_lookups = 0
    submitted_facts = None
    ended_reason = "max_turns"
    n_parse_retries = 0
    parse_retry_succeeded = False

    def call_agent() -> dict:
        if agent_call is None:
            response = shared.chat(agent_model, agent_messages, temperature=agent_temperature,
                                   chat_template_kwargs={"enable_thinking": False},
                                   response_format=(response_format
                                                    if use_structured_outputs else None))
        else:
            response = agent_call(agent_messages)
        agent_messages.append({"role": "assistant", "content": response["content"], **ASSISTANT_FIELDS})
        token_totals["agent_prompt_tokens"] += response["prompt_tokens"]
        token_totals["agent_completion_tokens"] += response["completion_tokens"]
        token_totals["agent_reasoning_tokens"] += response["reasoning_tokens"]
        return response

    def parse_agent_response(response: dict) -> tuple:
        """Parses a response, with one corrective retry."""
        nonlocal n_parse_retries, parse_retry_succeeded
        text = response["content"]
        try:
            return response, text, parse(text), None
        except (json.JSONDecodeError, ValueError, TypeError, AttributeError) as error:
            n_parse_retries += 1
            correction = (
                f"Your last output failed to parse: {error}. Return ONLY the corrected JSON "
                "matching the required schema."
            )
            agent_messages.append({"role": "user", "content": correction})
            retry_response = call_agent()
            retry_text = retry_response["content"]
            retry = {"raw_output": text, "error": str(error), "corrective_message": correction}
            try:
                payload = parse(retry_text)
                parse_retry_succeeded = True
                retry["succeeded"] = True
                return retry_response, retry_text, payload, retry
            except (json.JSONDecodeError, ValueError, TypeError, AttributeError) as retry_error:
                retry.update({"succeeded": False, "retry_error": str(retry_error)})
                return retry_response, retry_text, None, retry

    for _ in range(max_turns):
        print(f"  turn {len(turns)}...")
        response = call_agent()
        response, text, payload, retry = parse_agent_response(response)
        if payload is None:
            turn = _agent_turn(response, text, len(turns))
            turn["trained_json_parse_error"] = retry["retry_error"]
            turn["parse_retry"] = retry
            turns.append(turn)
            ended_reason = "parse_error"
            break

        action = payload["action"]
        turn = _agent_turn(response, text, len(turns), payload, output_format)
        if retry:
            turn["parse_retry"] = retry
        if action["type"] == "SUBMIT":
            submitted_facts = action["facts"]
            ended_reason = "submitted"
            turns.append(turn)
            break
        if response["finish_reason"] != "stop":
            turn["trained_json_parse_error"] = f"finish_reason={response['finish_reason']}"
            turns.append(turn)
            ended_reason = "truncated"
            break
        if action["type"] == "LOOKUP":
            section = action["section"]
            observation = dialogue.lookup_section_text(section)
            agent_messages.append({"role": "user", "content": observation})
            turn["tool_call"] = f"LOOKUP:{section}"
            turn["tool_observation"] = observation
            num_lookups += 1
            turns.append(turn)
            continue

        question = action["text"]
        sim_messages.append({"role": "user", "content": question})
        sim_response = shared.chat(user_model, sim_messages)
        sim_messages.append({"role": "assistant", "content": sim_response["content"]})
        token_totals["sim_prompt_tokens"] += sim_response["prompt_tokens"]
        token_totals["sim_completion_tokens"] += sim_response["completion_tokens"]
        token_totals["sim_reasoning_tokens"] += sim_response["reasoning_tokens"]
        parsed = dialogue.parse_sim_json(sim_response["content"])
        agent_messages.append({"role": "user", "content": parsed["reply"]})
        turn.update({"visible_to_sim": question, "sim_response": sim_response,
                     "sim_reply": parsed["reply"], "fact_ids_disclosed": parsed["fact_ids_disclosed"],
                     "sim_json_parse_error": parsed["parse_error"]})
        num_questions += 1
        turns.append(turn)

    if ended_reason == "max_turns":
        print("  max_turns reached without SUBMIT - one forced turn...")
        agent_messages.append({"role": "user", "content": FORCE_SUBMIT_NOTICE})
        response = call_agent()
        response, text, payload, retry = parse_agent_response(response)
        if payload is not None:
            turn = _agent_turn(response, text, len(turns), payload, output_format)
            if retry:
                turn["parse_retry"] = retry
            if payload["action"]["type"] == "SUBMIT":
                submitted_facts = payload["action"]["facts"]
                ended_reason = "forced_submit"
            else:
                ended_reason = "max_turns_no_submit"
        else:
            turn = _agent_turn(response, text, len(turns))
            turn["trained_json_parse_error"] = retry["retry_error"]
            turn["parse_retry"] = retry
            ended_reason = "parse_error"
        turns.append(turn)

    return {
        "case_id": case["case_id"], "agent_model": agent_model, "user_sim_model": user_model,
        "gold_amount": case["gold_amount"], "filed_amount": None, "ended_reason": ended_reason,
        "num_turns": len(turns), "turns": turns, "token_totals": token_totals,
        "num_lookups": num_lookups, "num_questions": num_questions,
        "fact_sheet": case["fact_sheet"], "submitted_facts": submitted_facts,
        "trained_system_prompt": system_prompt,
        "structured_outputs": use_structured_outputs,
        "n_parse_retries": n_parse_retries,
        "parse_retry_succeeded": parse_retry_succeeded,
    }
