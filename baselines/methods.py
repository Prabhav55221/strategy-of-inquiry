"""Method policies. Each takes the turn view and the agent's message history and returns one action in the Naive
syntax (a question, a LOOKUP: line, or a SUBMIT: list), so the domain runner parses and executes it unchanged."""
import json
import re
from pathlib import Path

import dialogue
from domains import SARA_CASES, SUBMIT_FORMAT, ambig_run, drop_section
from mediq_prompts import ANSWER, PROMPTS, QUESTION, TEMPLATE

PROMPTS_DIR = Path(__file__).parent / "prompts"
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
QUESTION_RE = re.compile(r'clarifying question is\s*["“]?(.+?)["”]?\s*$', re.IGNORECASE | re.DOTALL)
VERDICT_RE = re.compile(r"\{[^{}]*needs_clarification[^{}]*\}", re.DOTALL)


def as_action(turn, text: str) -> str:
    """Cuts a method's output down to the action the domain parser should see."""
    visible = turn.visible(text)
    m = re.search(r"SUBMIT:[ \t]*\n", visible)
    if m:
        return visible[m.start():].strip()
    lookups = [line[line.index("LOOKUP:"):].strip() for line in visible.splitlines() if "LOOKUP:" in line]
    lookups = [line for line in lookups if turn.lookup_re.match(line)]
    return lookups[-1] if lookups else visible


def _procot_history(events) -> str:
    role = {"user": "user", "agent": "system", "system": "system", "tool": "tool"}
    return ", ".join(f'"{role[r]}": "{t}"' for r, t in events)


def _procot_sample(background: str, events, same: bool = False) -> str:
    head = "The given task background is the same." if same else f'The given task background is "{background}"'
    return f"{head} The given conversation history is [{_procot_history(events)}] Please generate the response: "


def _procot_demo(domain: str) -> str:
    path = PROMPTS_DIR / "procot" / f"demo_{domain}.json"
    if not path.exists():
        return ""
    demo = json.loads(path.read_text())
    if domain == "sara_ask":
        from data import load_case
        background = _sara_background(load_case(demo["case_id"], SARA_CASES))
    else:
        case = next(c for c in json.loads(ambig_run.CASES.read_text()) if c["instance_id"] == demo["case_id"])
        background = drop_section(ambig_run.fill("naive.md", REPO=case["repo"]))
    parts = [_procot_sample(background, ex["history"], same=i > 0) + ex["response"] + " </s>"
             for i, ex in enumerate(demo["examples"])]
    return " ".join(parts)


def _sara_background(case) -> str:
    return drop_section(dialogue.build_agent_prompt(case))


_DEMOS = {}


def procot(turn, messages: list) -> str:
    if turn.domain not in _DEMOS:
        _DEMOS[turn.domain] = _procot_demo(turn.domain)
    instruction = (PROMPTS_DIR / "procot" / "instruction.md").read_text().strip().replace(
        "{{SUBMIT_FORMAT}}", SUBMIT_FORMAT[turn.domain])
    events = turn.history(messages)
    if turn.forced:
        events.append(("user", dialogue.FORCE_SUBMIT_NOTICE))
    prompt = " ".join(p for p in (instruction, _DEMOS[turn.domain], _procot_sample(turn.background, events)) if p)
    out = turn.chat([{"role": "user", "content": prompt}], 0.0, "procot")
    action = as_action(turn, out)
    if turn.kind(action) == "ASK":
        m = QUESTION_RE.search(action)
        if m:
            action = m.group(1).strip()
        else:
            turn.trace[-1]["parse_miss"] = True
    return action


MEDIQ_T, MEDIQ_SC = 0.5, 3
MEDIQ_THRESHOLD = 4.0


def parse_likert_scale(text: str) -> int:
    t = text.lower().replace(".", "").replace(",", "").replace(";", "").replace(":", "")
    for phrase, score in (("very confident", 5), ("somewhat confident", 4), ("neither confident nor unconfident", 3),
                          ("neither confident or unconfident", 3), ("somewhat unconfident", 2),
                          ("very unconfident", 1)):
        if phrase in t:
            return score
    return 0


def parse_atomic_question(text: str):
    questions = [line.split(":")[-1].strip() for line in text.split("\n") if "?" in line]
    return questions[-1].replace("'", "").replace('"', "").strip() if questions else None


def _mediq_state(turn, messages: list):
    """MediQ's patient_state: initial info and a Question/Response log (lookups logged with their result)."""
    p = PROMPTS[turn.domain]
    events = turn.history(messages)
    info = "None"
    if events and events[0][0] == "user":
        info, events = events[0][1], events[1:]
    log, i = [], 0
    while i < len(events):
        role, text = events[i]
        reply = events[i + 1] if i + 1 < len(events) and events[i + 1][0] != "agent" else None
        if role == "agent":
            word = p["result_word"] if reply and reply[0] == "tool" else p["answer_word"]
            log.append(f"{p['question_word']}: {text}" + (f"\n{word}: {reply[1]}" if reply else ""))
            i += 2 if reply else 1
        else:
            log.append(f"{p['answer_word']}: {text}")
            i += 1
    return info, "\n".join(log)


def _mediq_prompt(turn, info: str, log: str, task: str) -> list:
    p = PROMPTS[turn.domain]
    inquiry = turn.case.get("question_for_agent") or p["inquiry"]
    options = ""
    if turn.domain == "evimed_derm":
        options = "OPTIONS: " + ", ".join(f"{k}: {v}" for k, v in zip("ABCD", turn.case["choices"])) + "\n"
    user = TEMPLATE.format(starter=p["starter"], background=turn.background, info_label=p["info_label"], info=info,
                           log=log or "None", inquiry=inquiry, options=options, task=task)
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": user}]


def mediq(turn, messages: list) -> str:
    p = PROMPTS[turn.domain]
    info, log = _mediq_state(turn, messages)
    if not turn.forced:
        abstain = _mediq_prompt(turn, info, log, p["scale"])
        responses = [turn.chat(abstain, MEDIQ_T, "abstain") for _ in range(MEDIQ_SC)]
        scores = [parse_likert_scale(turn.visible(r)) for r in responses]
        confidence = sum(scores) / len(scores)
        turn.trace.append({"module": "abstain_decision", "scores": scores, "confidence": confidence,
                           "threshold": MEDIQ_THRESHOLD})
        if confidence < MEDIQ_THRESHOLD:
            closest = min(range(len(scores)), key=lambda k: abs(scores[k] - confidence))
            question = abstain + [{"role": "assistant", "content": turn.visible(responses[closest])},
                                  {"role": "user", "content": QUESTION.format(**p["question"])}]
            out = turn.visible(turn.chat(question, MEDIQ_T, "question"))
            action = as_action(turn, out)
            if turn.kind(action) == "LOOKUP":
                return action
            parsed = parse_atomic_question(out)
            if parsed is None:
                turn.trace[-1]["parse_miss"] = True
                return out
            return parsed
    answer = ANSWER.format(who=p["question"]["who"], submit_format=SUBMIT_FORMAT[turn.domain])
    out = turn.visible(turn.chat(_mediq_prompt(turn, info, log, answer), MEDIQ_T, "decision"))
    return out if re.search(r"^SUBMIT:\s*$", out, re.MULTILINE) else "SUBMIT:\n" + out


REMINDER = ("Carefully check whether all key information is provided. If there's any ambiguity or missing details "
            "that could impact the main agent's work you should return `True` for `needs_clarification`. Only skip "
            "asking questions when you are absolutely sure all relevant information is complete.")
UA_T = 0.0


def _intent_messages(turn, messages: list) -> list:
    out = [{"role": "system", "content": (PROMPTS_DIR / "ua_multi" / "intent_system.md").read_text().strip()},
           {"role": "user", "content": messages[0]["content"]}]
    for m in messages[1:] + [{"role": "user", "content": REMINDER}]:
        content = turn.visible(m["content"]) if m["role"] == "assistant" else m["content"]
        if out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n\n" + content}
        else:
            out.append({"role": m["role"], "content": content})
    return out


def _verdict(text: str) -> dict:
    for raw in reversed(VERDICT_RE.findall(text)):
        try:
            verdict = json.loads(raw)
        except json.JSONDecodeError:
            continue
        value = verdict.get("needs_clarification")
        if isinstance(value, str):
            value = value.strip().lower() == "true"
        return {"needs_clarification": bool(value), "reasons": verdict.get("reasons") or ""}
    return {"needs_clarification": False, "reasons": "", "parse_miss": True}


_UA_CLARIFIED = set()


def ua_multi(turn, messages: list) -> str:
    case = turn.case.get("case_id") or turn.case.get("instance_id")
    acted = any(m["role"] == "assistant" for m in messages[1:])
    after_clarify = (case, len(messages) - 2) in _UA_CLARIFIED
    if turn.forced or not acted or after_clarify:
        return turn.chat(messages, UA_T, "main")
    verdict = _verdict(turn.visible(turn.chat(_intent_messages(turn, messages), UA_T, "intent")))
    turn.trace.append({"module": "intent_verdict", **verdict})
    if not verdict["needs_clarification"]:
        return turn.chat(messages, UA_T, "main")
    reminder = "Before proceeding further, ask a clarifying question."
    if verdict["reasons"]:
        reminder += f"\nReason: {verdict['reasons'].strip()}"
    out = turn.chat(messages + [{"role": "system", "content": reminder}], UA_T, "main_clarify")
    if turn.kind(out) == "ASK":
        _UA_CLARIFIED.add((case, len(messages)))
    else:
        turn.trace[-1]["not_a_question"] = True
    return out


def doctor_r1(turn, messages: list) -> str:
    visible = turn.visible(turn.chat(messages, 0.0, "main"))
    m = ANSWER_RE.search(visible)
    if m:
        visible = m.group(1).strip()
    return re.sub(r"^Question:\s*", "", visible)


METHODS = {"procot": procot, "mediq": mediq, "ua_multi": ua_multi, "doctor_r1": doctor_r1}
