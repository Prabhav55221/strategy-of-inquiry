"""Per-domain episodes for the literature baselines. Simulator, lookups, forced submit and record schema come from the
existing runners unchanged; only the agent turn is replaced by a method policy."""
import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in ("agents", "environments/sara_ask", "environments/ambig_swe"):
    sys.path.insert(0, str(REPO_ROOT / _p))
import dialogue
import model_registry
import shared


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ambig_run = _load("ambig_run", REPO_ROOT / "environments" / "ambig_swe" / "run.py")
derm_run = _load("derm_run", REPO_ROOT / "environments" / "evimed_derm" / "run.py")

SARA_CASES = REPO_ROOT / "data" / "sara_ask" / "cases"
SARA_SPLIT = REPO_ROOT / "data" / "sara_ask" / "split.json"
SARA_METADATA = REPO_ROOT / "data" / "sara_ask" / "metadata.json"
SARA_CACHE = REPO_ROOT / "data" / "sara_ask" / "essential_facts.json"

SUBMIT_FORMAT = {
    "sara_ask": ("SUBMIT:\n- <raw fact you collected and relied on>\n- <raw fact you collected and relied on>\n- ...\n\n"
             "List raw disclosed facts only. Exclude calculations, tax amounts, statute rules, legal conclusions, "
             "assumptions, and invented facts."),
    "ambig_swe": ("SUBMIT:\n- <fact you collected and relied on>\n- <fact you collected and relied on>\n- ...\n\n"
                 "Include what the reporter told you (failing input, expected and actual behavior), what the code "
                 "shows, and the file and function where the change belongs. List collected facts only. No patch, "
                 "no invented details."),
    "evimed_derm": ("SUBMIT:\n- <raw fact you collected and relied on>\n- <raw fact you collected and relied on>\n- ...\n\n"
             "List raw disclosed or examined facts only. Exclude diagnoses, interpretations, and invented facts."),
}


def drop_section(prompt: str, heading: str = "## Instructions") -> str:
    """The prompt without one '## ' section: the task background a method adds its own decision rules to."""
    start = prompt.index(heading)
    nxt = prompt.find("\n## ", start + len(heading))
    return (prompt[:start] + (prompt[nxt + 1:] if nxt != -1 else "")).strip()


class Turn:
    """Shared view of an episode for the methods: agent messages, domain, forced flag, and per-turn trace."""

    def __init__(self, domain: str, model: str, family: dict, case: dict, naive_prompt: str, lookup_re):
        self.domain, self.model, self.family, self.case = domain, model, family, case
        self.naive_prompt, self.lookup_re = naive_prompt, lookup_re
        self.background = drop_section(naive_prompt)
        self.forced = False
        self.finish_reason = "stop"
        self.trace = []
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def chat(self, messages: list, temperature: float, tag: str) -> str:
        fields = self.family["assistant_fields"]
        messages = [{**fields, **m} if m["role"] == "assistant" else m for m in messages]
        response = shared.chat(self.model, messages, temperature=temperature, exact_temperature=True)
        self.finish_reason = response["finish_reason"]
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += response["prompt_tokens"]
        self.usage["completion_tokens"] += response["completion_tokens"]
        self.trace.append({"module": tag, "messages": messages, "content": response["content"],
                           "finish_reason": response["finish_reason"]})
        return response["content"] or ""

    def visible(self, text: str) -> str:
        return text.split(self.family["think_end"])[-1].strip()

    def kind(self, text: str) -> str:
        """SUBMIT, LOOKUP or ASK, by the same rules the Naive parser uses."""
        visible = self.visible(text)
        if dialogue.extract_submitted_facts(visible) is not None:
            return "SUBMIT"
        if self.lookup_re.findall(visible):
            return "LOOKUP"
        return "ASK"

    def history(self, agent_messages: list) -> list:
        """(role, text) events after the system prompt: user, agent, tool. A user message after a LOOKUP is its
        result; the forced-submit notice is left out (methods read `forced`)."""
        messages = agent_messages[1:-1] if self.forced else agent_messages[1:]
        events, last_lookup = [], False
        for m in messages:
            if m["role"] == "assistant":
                text = self.visible(m["content"])
                events.append(("agent", text))
                last_lookup = self.kind(text) == "LOOKUP"
            else:
                events.append(("tool" if last_lookup else "user", m["content"]))
                last_lookup = False
        return events


class SaraEpisode:
    """dialogue.run_dialogue in submit mode with the opener seed, with the agent call replaced by a policy."""

    def __init__(self, case: dict, args, policy, seed: dict, load_bearing):
        self.case, self.args, self.policy, self.seed, self.load_bearing = case, args, policy, seed, load_bearing
        self.family = model_registry.FAMILIES[args.family]

    def run(self) -> dict:
        case, args = self.case, self.args
        naive_prompt = dialogue.build_agent_prompt(case)
        agent_messages = [{"role": "system", "content": naive_prompt}]
        sim_messages = [{"role": "system", "content": dialogue.build_user_sim_prompt(case, SARA_CASES)}]
        turns = []
        if self.seed is not None:
            turns.append(dialogue._record_seed_turn(agent_messages, sim_messages, self.seed))
        token_totals = {"agent_prompt_tokens": 0, "agent_completion_tokens": 0, "agent_reasoning_tokens": 0,
                        "sim_prompt_tokens": 0, "sim_completion_tokens": 0, "sim_reasoning_tokens": 0}
        num_lookups, num_questions, ended_reason, submitted = 0, 0, "max_turns", None
        usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

        def call_agent(forced: bool):
            turn = Turn("sara_ask", args.agent, self.family, case, naive_prompt, dialogue.LOOKUP_RE)
            turn.forced = forced
            text = self.policy(turn, agent_messages)
            agent_messages.append({"role": "assistant", "content": text})
            for k in usage:
                usage[k] += turn.usage[k]
            token_totals["agent_prompt_tokens"] += turn.usage["prompt_tokens"]
            token_totals["agent_completion_tokens"] += turn.usage["completion_tokens"]
            response = {"content": text, "finish_reason": turn.finish_reason, "prompt_tokens": turn.usage["prompt_tokens"],
                        "completion_tokens": turn.usage["completion_tokens"], "reasoning_tokens": 0}
            return response, turn

        for _ in range(args.max_turns):
            response, turn = call_agent(False)
            text = turn.visible(response["content"])
            facts = dialogue.extract_submitted_facts(text)
            if facts is not None:
                submitted, ended_reason = facts, "submitted"
                record = dialogue._record_agent_turn(response, response["content"], len(turns))
                record["method_trace"] = turn.trace
                turns.append(record)
                break
            if response["finish_reason"] != "stop":
                ended_reason = "truncated"
                record = dialogue._record_agent_turn(response, response["content"], len(turns))
                record["method_trace"] = turn.trace
                turns.append(record)
                break
            section = dialogue.extract_lookup_request(text)
            if section is not None:
                record = dialogue._record_lookup_turn(agent_messages, response, response["content"], len(turns), section)
                record["method_trace"] = turn.trace
                turns.append(record)
                num_lookups += 1
                continue
            sim_messages.append({"role": "user", "content": text})
            sim_response = shared.chat(args.user_model, sim_messages)
            sim_messages.append({"role": "assistant", "content": sim_response["content"]})
            token_totals["sim_prompt_tokens"] += sim_response["prompt_tokens"]
            token_totals["sim_completion_tokens"] += sim_response["completion_tokens"]
            token_totals["sim_reasoning_tokens"] += sim_response["reasoning_tokens"]
            parsed = dialogue.parse_sim_json(sim_response["content"])
            agent_messages.append({"role": "user", "content": parsed["reply"]})
            num_questions += 1
            turns.append({"turn_idx": len(turns), "agent_response": response, "agent_text": response["content"],
                          "visible_to_sim": text, "sim_response": sim_response, "sim_reply": parsed["reply"],
                          "fact_ids_disclosed": parsed["fact_ids_disclosed"],
                          "sim_json_parse_error": parsed["parse_error"], "method_trace": turn.trace})

        if ended_reason == "max_turns":
            agent_messages.append({"role": "user", "content": dialogue.FORCE_SUBMIT_NOTICE})
            response, turn = call_agent(True)
            record = dialogue._record_agent_turn(response, response["content"], len(turns))
            record["method_trace"] = turn.trace
            turns.append(record)
            facts = dialogue.extract_submitted_facts(turn.visible(response["content"]))
            submitted, ended_reason = (facts, "forced_submit") if facts is not None else (None, "max_turns_no_submit")

        return {"case_id": case["case_id"], "agent_model": args.agent, "user_sim_model": args.user_model,
                "gold_amount": case["gold_amount"], "filed_amount": None, "ended_reason": ended_reason,
                "num_turns": len(turns), "turns": turns, "token_totals": token_totals,
                "num_lookups": num_lookups, "num_questions": num_questions, "fact_sheet": case["fact_sheet"],
                "submitted_facts": submitted, "method": args.method, "method_usage": usage}


def _policy_episode(base):
    """An existing runner's Episode whose agent call is a method policy; everything else is inherited."""

    class PolicyEpisode(base):
        def __init__(self, case, args, policy, domain, lookup_re):
            super().__init__(case, args)
            self.policy, self.domain, self.lookup_re = policy, domain, lookup_re
            self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

        def call_agent(self) -> str:
            turn = Turn(self.domain, self.args.agent, self.family, self.case, self.agent[0]["content"], self.lookup_re)
            turn.forced = self.agent[-1]["content"] == dialogue.FORCE_SUBMIT_NOTICE
            text = turn.visible(self.policy(turn, self.agent))
            self.agent.append({"role": "assistant", "content": text, **self.family["assistant_fields"]})
            for k in self.usage:
                self.usage[k] += turn.usage[k]
            self._trace = turn.trace
            return text

        def step(self, text: str):
            out = super().step(text)
            self.turns[-1]["method_trace"] = self._trace
            return out

        def run(self) -> dict:
            record = super().run()
            record["prompt"] = "naive"
            record["method"] = self.args.method
            record["method_usage"] = self.usage
            return record

    return PolicyEpisode


AmbigEpisode = _policy_episode(ambig_run.Episode)
DermEpisode = _policy_episode(derm_run.Episode)


def sara_cases(split: str) -> list:
    return sorted(json.loads(SARA_SPLIT.read_text())[split])


def ambig_cases() -> list:
    return [c for c in json.loads(ambig_run.CASES.read_text()) if c["keep"]]


def derm_cases() -> list:
    return json.loads(derm_run.CASES.read_text())


LOOKUP_RE = {"sara_ask": dialogue.LOOKUP_RE, "ambig_swe": ambig_run.LOOKUP_RE, "evimed_derm": dialogue.LOOKUP_RE}
