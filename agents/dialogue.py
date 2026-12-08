"""Runs the SARA-Ask agent / user-simulator dialogue for one method.

Usage:
    python agents/dialogue.py --method naive --case-ids <case_id> --agent-model gpt-5.6-luna
"""

import argparse
import concurrent.futures
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "agents", REPO_ROOT / "environments" / "sara_ask"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import shared

from data import load_case, load_cases_from_dir
from ablation import case_goal

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
DATA_DIR = REPO_ROOT / "data"
CASES_DIR = DATA_DIR / "sara_ask" / "cases"
DEFAULT_CACHE_PATH = DATA_DIR / "sara_ask" / "essential_facts.json"
STATUTES_SOURCE_DIR = DATA_DIR / "sara_v3" / "statutes" / "source"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "sara_ask" / "test"
DEFAULT_MODEL = "gpt-5.6-luna"
MAX_TURNS = 15

FILE_RE = re.compile(r"^FILE:\s*\$?(-?[\d,]+)", re.MULTILINE)
LOOKUP_RE = re.compile(r"^LOOKUP:\s*(\w+)", re.MULTILINE)
ASK_QUESTION_RE = re.compile(r"^ASK:\s*(.+)$", re.MULTILINE)
SUBMIT_RE = re.compile(r"^SUBMIT:\s*$", re.MULTILINE)
SUBMIT_BULLET_RE = re.compile(r"^\s*-\s*(.+)$", re.MULTILINE)
EMPTY_SUBMIT_RE = re.compile(r"^\s*\[\s*\]\s*$", re.MULTILINE)
SECTION_TITLE_RE = re.compile(r"^\xa7(\w+)\.\s*(.+)$")


def extract_filed_amount(agent_text: str):
    """Parse the FILE: $<amount> line, or None if absent."""
    matches = FILE_RE.findall(agent_text)
    if matches:
        return int(matches[-1].replace(",", ""))
    if "FILE:" in agent_text:
        print(f"  [WARN] 'FILE:' present but FILE_RE failed to extract an amount: "
              f"{agent_text[agent_text.index('FILE:'):agent_text.index('FILE:') + 60]!r}")
    return None


def extract_submitted_facts(agent_text: str):
    """Parses a SUBMIT bullet list or an explicit empty list."""
    m = SUBMIT_RE.search(agent_text)
    if not m:
        return None
    facts = SUBMIT_BULLET_RE.findall(agent_text[m.end():])
    if facts:
        return facts
    if EMPTY_SUBMIT_RE.search(agent_text[m.end():]):
        return []
    print(f"  [WARN] 'SUBMIT:' present but no bullet-list facts followed: {agent_text[m.end():m.end() + 80]!r}")
    return None


def extract_lookup_request(agent_text: str):
    """Parse the LOOKUP: <section> line, or None. Callers check FILE: first, so FILE: wins."""
    matches = LOOKUP_RE.findall(agent_text)
    return matches[-1] if matches else None


def section_catalog() -> dict:
    """section number -> title, read from each statute file's heading line."""
    catalog = {}
    for path in sorted(STATUTES_SOURCE_DIR.glob("section*")):
        first_line = path.read_text().splitlines()[0]
        m = SECTION_TITLE_RE.match(first_line.strip())
        if m:
            catalog[m.group(1)] = m.group(2).strip()
    return catalog


def render_tool_catalog() -> str:
    catalog = section_catalog()
    lines = ["1. LOOKUP: <section>",
             "-- Description: Retrieves the full text of one section of the U.S. tax code you may need to "
             "answer this case. You do not have any statute text until you retrieve it.",
             "-- Parameters:",
             "  - section (required): the section number to retrieve, from the list below.",
             "-- Available sections:"]
    for num, title in sorted(catalog.items(), key=lambda kv: int(re.match(r"\d+", kv[0]).group())):
        lines.append(f"      {num}: {title}")
    lines.append('-- Example: "LOOKUP: 151" retrieves the full text of section 151.')
    return "\n".join(lines)


def lookup_section_text(section_num: str) -> str:
    path = STATUTES_SOURCE_DIR / f"section{section_num}"
    if not path.exists():
        catalog = section_catalog()
        available = ", ".join(sorted(catalog, key=lambda n: int(re.match(r"\d+", n).group())))
        return f'No statute text found for section "{section_num}". Available sections: {available}.'
    return path.read_text()


FORCE_FILE_NOTICE = (
    "You have used all of your available questions for this case. You must file now with "
    "your best estimate, using whatever has been disclosed so far."
)
FORCE_SUBMIT_NOTICE = (
    "You have used all of your available questions for this case. You must submit now, using "
    "the SUBMIT: format with whatever facts have been disclosed so far."
)


def render_fact_sheet_block(fact_sheet: list) -> str:
    lines = []
    for entry in fact_sheet:
        lines.append(f"[fact_ids: {','.join(entry['fact_ids'])}] {entry['text']}")
    return "\n".join(lines)


def build_agent_prompt(case: dict, method: str = "naive") -> str:
    template = (PROMPTS_DIR / f"{method}.md").read_text()
    return (template.replace("{{QUESTION}}", case["question_for_agent"])
                     .replace("{{TOOL_CATALOG}}", render_tool_catalog()))


def extract_ask_question(agent_text: str):
    """Parse the ASK: line. Returns (text, parse_miss)."""
    matches = ASK_QUESTION_RE.findall(agent_text)
    if matches:
        return matches[-1].strip(), False
    return agent_text, True


def build_user_sim_prompt(case: dict, cases_dir: Path = CASES_DIR) -> str:
    template = (PROMPTS_DIR / "user_sim.md").read_text()
    person, year, _gold = case_goal(case["case_id"], cases_dir)
    return (template.replace("{{FACT_SHEET}}", render_fact_sheet_block(case["fact_sheet"]))
                     .replace("{{PERSON}}", person).replace("{{YEAR}}", year))


TRAILING_FACT_IDS_RE = re.compile(r'\{\s*"fact_ids_disclosed"\s*:\s*(\[[^\]]*\])\s*\}\s*$')


def parse_sim_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return {"reply": obj.get("reply", ""), "fact_ids_disclosed": obj.get("fact_ids_disclosed", []),
                "parse_error": False}
    except (json.JSONDecodeError, AttributeError) as e:
        print(f"[WARN] user-sim JSON parse failed ({e!r}); raw content: {raw!r}")
        match = TRAILING_FACT_IDS_RE.search(text)
        if match:
            try:
                fact_ids = json.loads(match.group(1))
                reply = text[:match.start()].strip()
                return {"reply": reply, "fact_ids_disclosed": fact_ids, "parse_error": True}
            except json.JSONDecodeError:
                pass
        return {"reply": text, "fact_ids_disclosed": [], "parse_error": True}


def _record_agent_turn(agent_response, agent_text, turn_idx):
    return {"turn_idx": turn_idx, "agent_response": agent_response, "agent_text": agent_text,
            "sim_response": None, "sim_reply": None, "fact_ids_disclosed": None,
            "sim_json_parse_error": None}


def _record_lookup_turn(agent_messages, agent_response, agent_text, turn_idx, section):
    """Resolves a LOOKUP into the agent's conversation only; sim_response stays None."""
    observation = lookup_section_text(section)
    agent_messages.append({"role": "user", "content": observation})
    turn = _record_agent_turn(agent_response, agent_text, turn_idx)
    turn["tool_call"] = f"LOOKUP:{section}"
    turn["tool_observation"] = observation
    return turn


def _record_seed_turn(agent_messages, sim_messages, seed: dict) -> dict:
    """Prepends the case opener to both conversations as an unprompted taxpayer turn.
    sim_response stays None so it is not counted as an asked question."""
    opener_text = seed["opener_text"]
    agent_messages.append({"role": "user", "content": opener_text})
    sim_messages.append({"role": "assistant", "content": opener_text})
    return {"turn_idx": 0, "agent_response": None, "agent_text": None, "seeded": True,
            "sim_response": None, "sim_reply": opener_text, "fact_ids_disclosed": seed["seed_fact_ids"],
            "sim_json_parse_error": None}


def run_dialogue(case: dict, agent_model: str, user_model: str, max_turns: int = MAX_TURNS,
                  agent_prompt_override: str = None, visible_to_sim=None,
                  seed: dict = None, cases_dir: Path = CASES_DIR, submit_mode: bool = True,
                  agent_temperature: float = 0.0) -> dict:
    """submit_mode: end with SUBMIT: <facts> instead of FILE: $<amount>."""
    agent_prompt = agent_prompt_override or build_agent_prompt(case)
    sim_prompt = build_user_sim_prompt(case, cases_dir)

    agent_messages = [{"role": "system", "content": agent_prompt}]
    sim_messages = [{"role": "system", "content": sim_prompt}]

    turns = []
    if seed is not None:
        turns.append(_record_seed_turn(agent_messages, sim_messages, seed))

    extract_terminal = extract_submitted_facts if submit_mode else extract_filed_amount
    terminal_ended, forced_ended, no_terminal_ended = (
        ("submitted", "forced_submit", "max_turns_no_submit") if submit_mode
        else ("filed", "forced_file", "max_turns_no_file"))

    filed_amount, terminal_result, ended_reason = None, None, "max_turns"
    num_lookups, num_questions = 0, 0
    token_totals = {"agent_prompt_tokens": 0, "agent_completion_tokens": 0, "agent_reasoning_tokens": 0,
                     "sim_prompt_tokens": 0, "sim_completion_tokens": 0, "sim_reasoning_tokens": 0}

    def call_agent():
        response = shared.chat(agent_model, agent_messages, temperature=agent_temperature)
        agent_messages.append({"role": "assistant", "content": response["content"]})
        token_totals["agent_prompt_tokens"] += response["prompt_tokens"]
        token_totals["agent_completion_tokens"] += response["completion_tokens"]
        token_totals["agent_reasoning_tokens"] += response["reasoning_tokens"]
        return response

    for _ in range(max_turns):
        print(f"  turn {len(turns)}...")
        agent_response = call_agent()
        agent_text = agent_response["content"]

        maybe_terminal = extract_terminal(agent_text)
        if maybe_terminal is not None:
            terminal_result = maybe_terminal
            filed_amount = extract_filed_amount(agent_text) if submit_mode else maybe_terminal
            ended_reason = terminal_ended
            turns.append(_record_agent_turn(agent_response, agent_text, len(turns)))
            break

        if agent_response["finish_reason"] != "stop":
            print(f"  [WARN] agent response truncated (finish_reason={agent_response['finish_reason']!r}), "
                  f"no terminal action found - marking ended_reason=truncated")
            if not submit_mode:
                filed_amount = 0
            ended_reason = "truncated"
            turns.append(_record_agent_turn(agent_response, agent_text, len(turns)))
            break

        section = extract_lookup_request(agent_text)
        if section is not None:
            turns.append(_record_lookup_turn(agent_messages, agent_response, agent_text, len(turns), section))
            num_lookups += 1
            continue

        parse_miss = False
        if visible_to_sim:
            visible_text, parse_miss = visible_to_sim(agent_text)
        else:
            visible_text = agent_text
        if parse_miss:
            print(f"  [WARN] no terminal question line found, sending full reasoning trace to sim")
        sim_messages.append({"role": "user", "content": visible_text})
        sim_response = shared.chat(user_model, sim_messages)
        sim_messages.append({"role": "assistant", "content": sim_response["content"]})
        token_totals["sim_prompt_tokens"] += sim_response["prompt_tokens"]
        token_totals["sim_completion_tokens"] += sim_response["completion_tokens"]
        token_totals["sim_reasoning_tokens"] += sim_response["reasoning_tokens"]

        parsed = parse_sim_json(sim_response["content"])
        agent_messages.append({"role": "user", "content": parsed["reply"]})
        num_questions += 1

        turns.append({"turn_idx": len(turns), "agent_response": agent_response, "agent_text": agent_text,
                      "visible_to_sim": visible_text, "sim_response": sim_response, "sim_reply": parsed["reply"],
                      "fact_ids_disclosed": parsed["fact_ids_disclosed"],
                      "sim_json_parse_error": parsed["parse_error"], "ask_parse_miss": parse_miss})

    if ended_reason == "max_turns":
        print(f"  max_turns reached without a terminal action - one forced turn...")
        agent_messages.append({"role": "user", "content": FORCE_SUBMIT_NOTICE if submit_mode else FORCE_FILE_NOTICE})
        agent_response = call_agent()
        agent_text = agent_response["content"]
        turns.append(_record_agent_turn(agent_response, agent_text, len(turns)))
        maybe_terminal = extract_terminal(agent_text)
        if maybe_terminal is not None:
            terminal_result = maybe_terminal
            filed_amount = extract_filed_amount(agent_text) if submit_mode else maybe_terminal
            ended_reason = forced_ended
        else:
            ended_reason = no_terminal_ended

    result = {
        "case_id": case["case_id"], "agent_model": agent_model, "user_sim_model": user_model,
        "gold_amount": case["gold_amount"], "filed_amount": filed_amount, "ended_reason": ended_reason,
        "num_turns": len(turns), "turns": turns, "token_totals": token_totals,
        "num_lookups": num_lookups, "num_questions": num_questions,
        "fact_sheet": case["fact_sheet"],
    }
    if submit_mode:
        result["submitted_facts"] = terminal_result
    return result


def annotate_load_bearing(result: dict, load_bearing_ids) -> None:
    """Add "load_bearing_disclosed" to each turn in place. No-op if load_bearing_ids is None."""
    if load_bearing_ids is None:
        return
    for t in result["turns"]:
        disclosed = t.get("fact_ids_disclosed")
        t["load_bearing_disclosed"] = sorted(set(disclosed) & load_bearing_ids) if disclosed else []


def render_transcript_text(result: dict, load_bearing_ids=None, truncate_lookups: bool = False) -> str:
    if result.get("submitted_facts") is not None:
        outcome_line = f"gold_amount: ${result['gold_amount']}  |  submitted {len(result['submitted_facts'])} facts (no dollar figure)"
    else:
        outcome_line = (
            f"gold_amount: ${result['gold_amount']}  |  filed_amount: "
            f"{'$' + str(result['filed_amount']) if result['filed_amount'] is not None else 'NONE'}"
            f"  |  {'MATCH' if result['filed_amount'] == result['gold_amount'] else 'NO MATCH'}")
    lines = [
        "SARA-Ask transcript", "=" * 19,
        f"case_id: {result['case_id']}",
        f"agent_model: {result['agent_model']}  |  user_sim_model: {result['user_sim_model']}",
        outcome_line,
        f"ended_reason: {result['ended_reason']}  |  num_turns: {result['num_turns']}",
        "",
        "--- Fact sheet (hidden from the agent - shown here for the human reader) ---",
    ]
    for entry in result["fact_sheet"]:
        tag = ""
        if load_bearing_ids is not None:
            tag = "  [load-bearing]" if set(entry["fact_ids"]) & load_bearing_ids else "  [not load-bearing]"
        lines.append(f"  [{','.join(entry['fact_ids'])}] {entry['text']}{tag}")

    lines += ["", "--- Conversation ---"]
    for t in result["turns"]:
        seeded = "  [seeded opener]" if t.get("seeded") else ""
        lines.append(f"\n[turn {t['turn_idx']}]{seeded}")
        if t.get("agent_text") is not None:
            lines.append(f"AGENT: {t['agent_text']}")
        if t.get("tool_observation") is not None:
            obs = t["tool_observation"]
            if truncate_lookups:
                obs = f"({len(obs)} chars retrieved, omitted)"
            lines.append(f"TOOL:  [{t['tool_call']}]\n{obs}")
        if t["sim_reply"] is not None:
            disclosed = t.get("fact_ids_disclosed") or []
            lb = t.get("load_bearing_disclosed")
            tag = f"  (disclosed: {','.join(disclosed)}" + (f" | load-bearing: {','.join(lb)}" if lb else "") + ")" \
                if disclosed else ""
            flag = "  [JSON PARSE ERROR]" if t.get("sim_json_parse_error") else ""
            lines.append(f"USER:  {t['sim_reply']}{tag}{flag}")

    tt = result["token_totals"]
    lines += ["", "--- Token usage ---"]
    lines.append(f"agent: prompt={tt['agent_prompt_tokens']}, completion={tt['agent_completion_tokens']}, "
                 f"reasoning={tt['agent_reasoning_tokens']}")
    lines.append(f"sim:   prompt={tt['sim_prompt_tokens']}, completion={tt['sim_completion_tokens']}, "
                 f"reasoning={tt['sim_reasoning_tokens']}")
    return "\n".join(lines)


def save_result(result: dict, out_dir: Path, load_bearing_ids=None, json_only: bool = False) -> None:
    annotate_load_bearing(result, load_bearing_ids)
    json_path = out_dir / f"{result['case_id']}.json"
    shared.save_json(json_path, result)
    if not json_only:
        txt_path = out_dir / f"{result['case_id']}.txt"
        txt_path.write_text(render_transcript_text(result, load_bearing_ids))


PROMPTED_METHODS = ["naive", "naive_json", "soi_prompt", "soi_prompt_no_licensing",
                    "soi_prompt_no_answerhood", "soi_prompt_no_closure"]
TRAINED_FORMATS = {
    "soi": "scoreboard",
    "naive_json_trained": "naive_json",
    "soi_no_parent": "no_parent",
    "soi_no_route": "no_route",
    "soi_no_evidence": "no_evidence",
    "soi_no_needs": "no_needs",
    "soi_no_parent_needs": "no_parent_needs",
    "soi_no_parent_needs_route": "no_parent_needs_route",
}
METHODS = PROMPTED_METHODS + list(TRAINED_FORMATS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-model", default=DEFAULT_MODEL)
    parser.add_argument("--user-model", default=DEFAULT_MODEL)
    parser.add_argument("--method", choices=METHODS, default="naive",
                         help="naive = free-form prompted agent; naive_json = prompted agent keeping a JSON "
                              "fact list; soi_prompt* = prompted scoreboard agents (and their prompt "
                              "ablations); soi* / naive_json_trained = trained JSON policies. All end with "
                              "SUBMIT: <facts>")
    parser.add_argument("--num-cases", type=int, default=None, help="run only the first N cases")
    parser.add_argument("--case-ids", default=None,
                         help="comma-separated case_ids to run instead of every case in --cases-dir")
    parser.add_argument("--cases-dir", default=str(CASES_DIR),
                         help="directory of *.pl case files (default: data/sara_ask/cases)")
    parser.add_argument("--metadata-path", default=None,
                         help="metadata.json with per-case opener seeds (default: <cases-dir>/../metadata.json "
                              "if it exists). Cases with a seeded opener get it as a leading, unprompted "
                              "taxpayer turn before the agent's first turn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument("--agent-temperature", type=float, default=0.0,
                         help="sampling temperature for soi_prompt and the trained methods; other prompted methods stay greedy")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR),
                         help="results land in <output-dir>/<agent-model>/<method>")
    parser.add_argument("--ablation-cache", default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--force", action="store_true", help="re-run cases that already have a saved transcript")
    parser.add_argument("--json-only", action="store_true", help="skip redundant text transcripts")
    parser.add_argument("--concurrency", type=int, default=1,
                         help="run this many cases at once via a thread pool (safe for a local vLLM server "
                              "with GPU headroom; keep at 1 against a hosted API unless you've checked "
                              "your rate limits)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir) / args.agent_model / args.method
    out_dir.mkdir(parents=True, exist_ok=True)

    cases_dir = Path(args.cases_dir)

    metadata_path = Path(args.metadata_path) if args.metadata_path else (cases_dir.parent / "metadata.json")
    metadata = shared.load_json(metadata_path) if metadata_path.exists() else {}

    def seed_for(case_id):
        m = metadata.get(case_id, {})
        if not m.get("seeded") or "opener_text" not in m or "seed_fact_ids" not in m:
            return None
        return {"opener_text": m["opener_text"], "seed_fact_ids": m["seed_fact_ids"]}

    cache_path = Path(args.ablation_cache)
    ablation_cache = shared.load_json(cache_path) if cache_path.exists() else None
    if ablation_cache is None:
        print(f"[WARN] no ablation cache at {cache_path} - transcripts will skip load-bearing annotation")

    def load_bearing_for(case_id):
        if ablation_cache is None or case_id not in ablation_cache:
            return None
        return set(ablation_cache[case_id]["load_bearing_fact_ids"])

    if args.case_ids:
        case_ids = args.case_ids.split(",")
    else:
        case_ids = [c["case_id"] for c in load_cases_from_dir(cases_dir)]
        if args.num_cases:
            case_ids = case_ids[: args.num_cases]

    def run_one_case(case_id):
        out_path = out_dir / f"{case_id}.json"
        if out_path.exists() and not args.force:
            return f"skip {case_id} (already done)"
        print(f"running {case_id} ({args.method})...")
        case = load_case(case_id, cases_dir)

        opener_seed = seed_for(case_id)

        if args.method in TRAINED_FORMATS:
            from trained_dialogue import run as run_trained_dialogue
            opener = opener_seed["opener_text"] if opener_seed else case["question_for_agent"]
            seed_fact_ids = opener_seed["seed_fact_ids"] if opener_seed else []
            result = run_trained_dialogue(case, args.agent_model, args.user_model, opener,
                                          seed_fact_ids, args.max_turns, cases_dir,
                                          agent_temperature=args.agent_temperature,
                                          output_format=TRAINED_FORMATS[args.method])
        elif args.method == "naive":
            result = run_dialogue(case, args.agent_model, args.user_model, max_turns=args.max_turns,
                                   agent_prompt_override=build_agent_prompt(case, args.method),
                                   seed=opener_seed, cases_dir=cases_dir)
        else:
            result = run_dialogue(case, args.agent_model, args.user_model, max_turns=args.max_turns,
                                   agent_prompt_override=build_agent_prompt(case, args.method),
                                   visible_to_sim=extract_ask_question,
                                   seed=opener_seed, cases_dir=cases_dir,
                                   agent_temperature=args.agent_temperature if args.method == "soi_prompt" else 0.0)

        result["seed"] = args.seed
        result["method"] = args.method
        save_result(result, out_dir, load_bearing_for(case_id), json_only=args.json_only)
        if result.get("submitted_facts") is not None:
            status = f"submitted {len(result['submitted_facts'])} facts"
        elif result["filed_amount"] is not None:
            status = f"filed ${result['filed_amount']}"
        else:
            status = "did not file"
        return (f"  {case_id}: {status} (gold ${result['gold_amount']}) in {result['num_turns']} turns, "
                f"ended={result['ended_reason']} -> {out_path}")

    if args.concurrency <= 1:
        for case_id in case_ids:
            print(run_one_case(case_id))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {pool.submit(run_one_case, cid): cid for cid in case_ids}
            for future in concurrent.futures.as_completed(futures):
                case_id = futures[future]
                try:
                    print(future.result())
                except Exception as e:
                    print(f"  [ERROR] {case_id} failed: {e!r} - skipping, other cases unaffected")


if __name__ == "__main__":
    main()
