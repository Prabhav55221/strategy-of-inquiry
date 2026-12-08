"""Picks 1-2 random fact-sheet events per case as a first-person opening
statement, solver-verified to not leak enough to derive gold alone.

Usage:
    python environments/sara_ask/build/seed_selection.py
    python environments/sara_ask/build/seed_selection.py --naturalize   # LLM rewrite (paid)
"""
import argparse
import random
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT / "agents", REPO_ROOT / "environments" / "sara_ask",
           REPO_ROOT / "environments" / "sara_ask" / "build"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import shared

from data import ROLE_PREDS, load_pilot_cases, maybe_fmt_date, parse_fact_line, span_value
from data import EVENT_TYPE_PHRASE, event_key_types
from ablation import case_goal, query_with_fact_subset

OUTPUT_PATH = REPO_ROOT / "data" / "sara_ask" / "seed_selection.json"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
NATURALIZE_MODEL = "gpt-4.1-mini"
SEED = 42
MAX_RESAMPLE_ATTEMPTS = 20

FIRST_PERSON_PHRASE = {
    "marriage_": "I got married", "residence_": "I lived at {patient}",
    "income_": "I had income", "death_": "I passed away", "birth_": "I was born",
    "payment_": "I made a payment to {patient}", "service_": "I performed services for {patient}",
    "son_": "I am the son of {patient}", "daughter_": "I am the daughter of {patient}",
    "father_": "I am the father of {patient}", "mother_": "I am the mother of {patient}",
    "brother_": "I am the brother of {patient}", "sister_": "I am the sister of {patient}",
    "joint_return_": "I filed a joint return", "deduction_": "I took a deduction",
    "plan_": "I have a plan", "beneficiary_": "I am a beneficiary",
    "retirement_": "I retired", "disability_": "I have a disability",
    "blindness_": "I am blind", "citizenship_": "I have citizenship",
    "nonresident_alien_": "I am a nonresident alien", "incarceration_": "I was incarcerated",
    "enrollment_": "I was enrolled", "attending_classes_": "I attended classes",
    "legal_separation_": "I was legally separated", "termination_": "I was terminated",
    "migration_": "I migrated", "medical_patient_": "I was a medical patient",
    "hospital_": "I was hospitalized", "educational_institution_": "I attended an educational institution",
}


def extract_event(lines: list) -> tuple:
    """One event's lines -> (type, roles)."""
    etype, roles = None, {}
    for line in lines:
        pred, args = parse_fact_line(line)
        if pred not in ROLE_PREDS and len(args) == 1:
            etype = pred
        elif pred in ROLE_PREDS and len(args) == 2:
            roles.setdefault(pred, []).append(span_value(args[1]))
    return etype, roles


def render_first_person(etype: str, roles: dict, target_person: str, key_types: dict = None):
    """Returns a first-person sentence, or None if target_person isn't an agent."""
    key_types = key_types or {}

    def resolve(v):
        return EVENT_TYPE_PHRASE.get(key_types.get(v), str(v))

    agents = [str(v) for v in roles.get("agent_", [])]
    if target_person not in agents:
        return None
    patient = " and ".join(resolve(v) for v in roles.get("patient_", []) if str(v) != target_person) or None
    start, end = roles.get("start_", [None])[0], roles.get("end_", [None])[0]
    amount = roles.get("amount_", [None])[0]
    purpose = roles.get("purpose_", [None])[0]
    purpose = resolve(purpose) if purpose is not None else None

    if etype and etype in FIRST_PERSON_PHRASE:
        template = FIRST_PERSON_PHRASE[etype]
        if "{patient}" in template and patient is None:
            template = re.split(r"\s+(?:to|with|of|for)\s+\{patient\}", template)[0]
        base = template.format(patient=patient or "")
    elif etype:
        base = f"I {etype.rstrip('_').replace('_', ' ')}"
        if patient:
            base += f" (involving {patient})"
    else:
        base = f"I {'and ' + patient if patient else ''}".strip()

    extras = []
    if amount is not None:
        extras.append(f"amount ${amount}" if etype == "income_" and isinstance(amount, int) else f"amount {amount}")
    if purpose is not None:
        extras.append(f"for {purpose}")
    if start is not None:
        extras.append(f"starting {maybe_fmt_date(start)}")
    if end is not None:
        extras.append(f"ending {maybe_fmt_date(end)}")

    sentence = base.strip()
    sentence = (sentence[0].upper() + sentence[1:]) if sentence else sentence
    if extras:
        sentence += " (" + ", ".join(str(e) for e in extras) + ")"
    sentence += "."
    return sentence


def eligible_seed_entries(case: dict, target_person: str) -> list:
    """fact_sheet entries target_person can say in first person; multi-agent events excluded."""
    key_types = event_key_types(case["fact_lines"])
    eligible = []
    for entry in case["fact_sheet"]:
        if entry["text"].startswith("[unrendered]"):
            continue
        lines = [case["fact_lines"][int(fid[1:])] for fid in entry["fact_ids"]]
        etype, roles = extract_event(lines)
        agents = {str(v) for v in roles.get("agent_", [])}
        if len(agents) > 1:
            continue
        sentence = render_first_person(etype, roles, target_person, key_types)
        if sentence is not None:
            eligible.append({"fact_ids": entry["fact_ids"], "sentence": sentence})
    return eligible


def select_seed(case: dict, target_person: str, rng: random.Random,
                 max_resample_attempts: int = MAX_RESAMPLE_ATTEMPTS, query_fn=None) -> dict:
    """query_fn(seed_fact_ids) -> (outcome, gold); defaults to disk-backed query_with_fact_subset."""
    if query_fn is None:
        query_fn = lambda seed_fact_ids: query_with_fact_subset(case["case_id"], seed_fact_ids)

    eligible = eligible_seed_entries(case, target_person)
    if not eligible:
        return {"seeded": False, "reason": "no_eligible_first_person_events", "attempts": 0}

    for attempt in range(1, max_resample_attempts + 1):
        k = min(rng.choice([1, 2]), len(eligible))
        chosen = rng.sample(eligible, k)
        seed_fact_ids = set()
        for c in chosen:
            seed_fact_ids.update(c["fact_ids"])
        outcome, _gold = query_fn(seed_fact_ids)
        if outcome != "same":
            return {"seeded": True, "attempts": attempt, "seed_fact_ids": sorted(seed_fact_ids),
                    "opener_text": " ".join(c["sentence"] for c in chosen), "n_events_seeded": len(chosen)}

    return {"seeded": False, "reason": "all_resamples_leaked_gold", "attempts": max_resample_attempts}


def naturalize_opener(mechanical_text: str, person: str, naturalize_model: str = NATURALIZE_MODEL) -> str:
    """Rewrites a mechanically templated opener into natural first-person speech via LLM."""
    template = (PROMPTS_DIR / "naturalize_opener.md").read_text()
    prompt = template.replace("{{MECHANICAL_TEXT}}", mechanical_text).replace("{{PERSON}}", person)
    response = shared.chat(naturalize_model, [{"role": "user", "content": prompt}], temperature=0.3)
    return response["content"].strip()


def build_seeds(cases: list, naturalize: bool = False, seed: int = SEED,
                 max_resample_attempts: int = MAX_RESAMPLE_ATTEMPTS,
                 naturalize_model: str = NATURALIZE_MODEL) -> dict:
    rng = random.Random(seed)
    seeds = {}
    for case in cases:
        person, _year, _gold = case_goal(case["case_id"])
        result = select_seed(case, person, rng, max_resample_attempts)
        if result["seeded"] and naturalize:
            result["opener_text_mechanical"] = result["opener_text"]
            result["opener_text"] = naturalize_opener(result["opener_text"], person, naturalize_model)
        seeds[case["case_id"]] = result
        status = "seeded" if result["seeded"] else f"UNSEEDED ({result['reason']})"
        print(f"{case['case_id']}: {status} (attempts={result['attempts']})")
    return seeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-path", default=str(OUTPUT_PATH))
    parser.add_argument("--naturalize", action="store_true", help="rewrite openers via LLM (costs one call per seeded case)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-resample-attempts", type=int, default=MAX_RESAMPLE_ATTEMPTS)
    parser.add_argument("--naturalize-model", default=NATURALIZE_MODEL)
    args = parser.parse_args()

    cases = load_pilot_cases()
    seeds = build_seeds(cases, naturalize=args.naturalize, seed=args.seed,
                         max_resample_attempts=args.max_resample_attempts,
                         naturalize_model=args.naturalize_model)
    shared.save_json(Path(args.output_path), seeds)

    n_seeded = sum(1 for s in seeds.values() if s["seeded"])
    n_resampled = sum(1 for s in seeds.values() if s["seeded"] and s["attempts"] > 1)
    print(f"\n{n_seeded}/{len(seeds)} cases seeded ({n_resampled} needed resampling)")
    print(f"wrote {args.output_path}")


if __name__ == "__main__":
    main()
