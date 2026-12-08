"""Runs naive, SOI-Prompt or trained SOI agents on EviMed-Derm with a patient simulator.

    python environments/evimed_derm/run.py --agent gpt-5.6-luna --method naive
    SOI_LOCAL_MODEL_NAME=qwen3-8b-soi SOI_LOCAL_BASE_URL=http://localhost:8000/v1 \
        python environments/evimed_derm/run.py --agent qwen3-8b-soi --method soi --temperature 0.7
"""
import argparse
import concurrent.futures
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "agents"))
import dialogue
import model_registry
import shared
import trained_dialogue

CASES = REPO_ROOT / "data" / "evimed_derm" / "cases.json"
PROMPTS = Path(__file__).parent / "prompts"
EXAM = "physical_exam"


def fill(name: str, **values) -> str:
    text = (PROMPTS / name).read_text()
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def parse_sim(raw: str) -> dict:
    reply = dialogue.parse_sim_json(raw)
    bare = re.search(r"\[([^\]]*)\]\s*$", raw.strip())
    if reply["parse_error"] and bare:
        reply = {"reply": raw.strip()[:bare.start()].strip(), "fact_ids_disclosed": re.findall(r"[pe]\d+", bare.group(1))}
    return reply


def exam_text(case: dict) -> str:
    if not case["exam_facts"]:
        return "Physical examination: no examination findings on record."
    return "Physical examination:\n" + "\n".join(f"- {f['text']}" for f in case["exam_facts"])


class Episode:
    def __init__(self, case: dict, args):
        self.case, self.args = case, args
        self.family = model_registry.FAMILIES[args.family]
        candidates = "\n".join(f"- {c}" for c in case["choices"])
        prompt = "naive.md" if args.method == "naive" else "soi_prompt.md"
        self.agent = [{"role": "system", "content": fill(prompt, CANDIDATES=candidates)},
                      {"role": "user", "content": case["opener_text"]}]
        sheet = "\n".join(f"- [{f['id']}] {f['text']}" for f in case["patient_facts"])
        self.sim = [{"role": "system", "content": fill("user_sim.md", FACT_SHEET=sheet)},
                    {"role": "assistant", "content": case["opener_text"]}]
        self.patient_ids = {f["id"] for f in case["patient_facts"]}
        self.disclosed = set(case["seed_fact_ids"])
        self.turns, self.questions, self.lookups = [], 0, 0

    def call_agent(self) -> str:
        soi = self.args.method != "naive"
        local = not self.args.agent.startswith("gpt-")
        response = shared.chat(self.args.agent, self.agent, temperature=self.args.temperature,
                               chat_template_kwargs={"enable_thinking": False} if soi and local else None,
                               response_format=trained_dialogue.TURN_RESPONSE_FORMAT if soi else None)
        self.agent.append({"role": "assistant", "content": response["content"], **self.family["assistant_fields"]})
        return response["content"]

    def parse(self, text: str):
        """Returns (kind, value): ASK/question, LOOKUP/name, SUBMIT/facts, or ERROR/message."""
        if self.args.method != "naive":
            try:
                action = trained_dialogue.parse_turn(text)["action"]
            except (json.JSONDecodeError, ValueError, TypeError, AttributeError) as error:
                return "ERROR", str(error)
            value = {"ASK": action.get("text"), "LOOKUP": action.get("section"), "SUBMIT": action.get("facts")}
            return action["type"], value[action["type"]]
        visible = text.split(self.family["think_end"])[-1].strip()
        facts = dialogue.extract_submitted_facts(visible)
        if facts is not None:
            return "SUBMIT", facts
        lookup = dialogue.extract_lookup_request(visible)
        if lookup:
            return "LOOKUP", lookup
        return "ASK", visible

    def step(self, text: str):
        kind, value = self.parse(text)
        turn = {"agent_text": text, "kind": kind, "value": value}
        self.turns.append(turn)
        if kind in ("SUBMIT", "ERROR"):
            return kind, value
        if kind == "LOOKUP":
            self.lookups += 1
            if value == EXAM:
                observation = exam_text(self.case)
                self.disclosed |= {f["id"] for f in self.case["exam_facts"]}
            else:
                observation = f"No such examination: {value}. The only examination is {EXAM}."
            turn["observation"] = observation
            self.agent.append({"role": "user", "content": observation})
            return kind, value
        self.questions += 1
        self.sim.append({"role": "user", "content": value})
        reply = parse_sim(shared.chat(self.args.user_model, self.sim, response_format={"type": "json_object"})["content"])
        self.sim.append({"role": "assistant", "content": json.dumps(
            {"reply": reply["reply"], "fact_ids_disclosed": reply["fact_ids_disclosed"]})})
        ids = [i for i in reply["fact_ids_disclosed"] if i in self.patient_ids]
        self.disclosed |= set(ids)
        turn.update({"reply": reply["reply"], "fact_ids_disclosed": ids})
        self.agent.append({"role": "user", "content": reply["reply"]})
        return kind, value

    def run(self) -> dict:
        ended, submitted = "max_turns", None
        for _ in range(self.args.max_turns):
            kind, value = self.step(self.call_agent())
            if kind == "SUBMIT":
                ended, submitted = "submitted", value
                break
            if kind == "ERROR":
                ended = "parse_error"
                break
        if ended == "max_turns":
            notice = trained_dialogue.FORCE_SUBMIT_NOTICE if self.args.method != "naive" else dialogue.FORCE_SUBMIT_NOTICE
            self.agent.append({"role": "user", "content": notice})
            kind, value = self.step(self.call_agent())
            ended, submitted = ("forced_submit", value) if kind == "SUBMIT" else ("max_turns_no_submit", None)
        return {"case_id": self.case["case_id"], "agent": self.args.agent, "method": self.args.method,
                "temperature": self.args.temperature, "user_model": self.args.user_model,
                "ended_reason": ended, "num_questions": self.questions, "num_lookups": self.lookups,
                "seed_fact_ids": self.case["seed_fact_ids"], "disclosed_ids": sorted(self.disclosed),
                "submitted_facts": submitted, "turns": self.turns}


def run_case(case: dict, args, out_dir: Path) -> str:
    path = out_dir / f"{case['case_id']}.json"
    if path.exists():
        return f"skip {case['case_id']}"
    record = Episode(case, args).run()
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    return f"{case['case_id']}: {record['ended_reason']}, {record['num_questions']}Q/{record['num_lookups']}L"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--method", choices=["naive", "soi_prompt", "soi"], required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--user-model", default="gpt-5.6-luna")
    ap.add_argument("--family", default="qwen3", choices=list(model_registry.FAMILIES),
                    help="chat format of a local agent model")
    ap.add_argument("--max-turns", type=int, default=25)
    ap.add_argument("--n-cases", type=int, default=None)
    ap.add_argument("--case-ids", nargs="*", help="e.g. derm_case_5 derm_case_100")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out-root", default=str(REPO_ROOT / "results" / "evimed_derm"))
    args = ap.parse_args()

    cases = json.loads(CASES.read_text())
    cases = [c for c in cases if not args.case_ids or c["case_id"] in args.case_ids][:args.n_cases]
    for i in range(args.samples):
        name = f"{args.agent}/{args.method}" + (f"/sample_{i}" if args.samples > 1 else "")
        out_dir = Path(args.out_root) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== {name}: {len(cases)} cases -> {out_dir}")
        with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
            futures = [pool.submit(run_case, c, args, out_dir) for c in cases]
            for future in concurrent.futures.as_completed(futures):
                print(" ", future.result())


if __name__ == "__main__":
    main()
