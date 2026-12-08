"""Builds longer composed cases via pattern injection and case merging.

Usage (stub CLI; composition runs via build_dataset.py):
    python environments/sara_ask/build/compose_cases.py --dry-run
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT / "agents", REPO_ROOT / "environments" / "sara_ask",
           REPO_ROOT / "environments" / "sara_ask" / "build"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import shared

from data import load_pilot_cases, parse_fact_line, span_value, pick_names
from ablation import case_goal, query_with_injected_facts
from pattern_library import pattern_injection_lines
from pattern_library import find_entities_and_year, group_events, impersonal_entities

AUDIT_PATH = REPO_ROOT / "data" / "sara_ask" / "reachability_audit.json"
CONNECTOR_AMOUNT = 8000


def compose_via_injection(case: dict, pattern: dict, rng) -> dict:
    """Injects pattern into case; rejects if the solver doesn't move off the original gold."""
    case_events, _dropped = group_events(case["fact_lines"])
    case_entities, _year = find_entities_and_year(case_events)
    person, year, _gold = case_goal(case["case_id"])
    injected_lines = pattern_injection_lines(pattern, case["case_id"],
                                              existing_entities=set(case_entities) | {person}, rng=rng)
    outcome, gold = query_with_injected_facts(case["case_id"], injected_lines)
    if not outcome.startswith("different"):
        return {"ok": False, "reason": f"injection did not move answer (outcome={outcome})"}

    new_gold = int(outcome.split(":")[1])
    return {"ok": True, "method": "injection", "source_cases": [case["case_id"]],
            "pattern": f"{pattern['subsection_id']}_{pattern['polarity']}",
            "fact_lines": case["fact_lines"] + injected_lines, "gold_amount": new_gold,
            "original_gold": gold, "person": person, "year": year}


def rename_donor(fact_lines: list, key_prefix: str, exclude, rng, primary_person: str = None) -> tuple:
    """Renames donor event keys and entities to avoid collisions; institutions keep their phrase."""
    events, _dropped = group_events(fact_lines)
    ranked_entities, _year = find_entities_and_year(events)
    impersonal = impersonal_entities(events)
    if primary_person is not None:
        impersonal.pop(primary_person, None)
    person_entities = [e for e in ranked_entities if e not in impersonal]
    new_names = iter(pick_names(rng, len(person_entities), exclude=exclude))
    entity_map = {e: (impersonal[e] if e in impersonal else next(new_names)) for e in ranked_entities}

    key_map = {}
    for i, ev in enumerate(events):
        if not ev["lines"]:
            continue
        old_key = span_value(parse_fact_line(ev["lines"][0])[1][0])
        key_map[old_key] = f"{key_prefix}_{i}"

    new_lines = []
    for ev in events:
        for line in ev["lines"]:
            pred, args = parse_fact_line(line)
            new_args = []
            for j, arg in enumerate(args):
                val = span_value(arg)
                if j == 0:
                    new_args.append(f'span("{key_map[val]}",0,1)')
                elif val in key_map:
                    new_args.append(f'span("{key_map[val]}",0,1)')
                elif isinstance(val, str) and val in entity_map:
                    new_args.append(f'span("{entity_map[val]}",0,1)')
                else:
                    new_args.append(arg)
            new_lines.append(f'{pred}({",".join(new_args)}).')
    return new_lines, entity_map


def connector_lines(employer: str, employee: str, year: str, connector_amount: int = CONNECTOR_AMOUNT) -> list:
    return [
        'service_(span("compose_service",0,1)).',
        f'agent_(span("compose_service",0,1),span("{employee}",0,1)).',
        f'patient_(span("compose_service",0,1),span("{employer}",0,1)).',
        f'start_(span("compose_service",0,1),span({year}0101,0,1)).',
        f'end_(span("compose_service",0,1),span({year}1231,0,1)).',
        'payment_(span("compose_pay",0,1)).',
        f'agent_(span("compose_pay",0,1),span("{employer}",0,1)).',
        f'patient_(span("compose_pay",0,1),span("{employee}",0,1)).',
        f'amount_(span("compose_pay",0,1),span({connector_amount},0,1)).',
        'purpose_(span("compose_pay",0,1),span("compose_service",0,1)).',
        f'start_(span("compose_pay",0,1),span({year}0101,0,1)).',
    ]


def compose_via_merge(case_a: dict, case_b: dict, rng, connector_amount: int = CONNECTOR_AMOUNT) -> dict:
    """Merges case_b's taxpayer in as case_a's employee; same-year pairs only."""
    person_a, year_a, gold_a = case_goal(case_a["case_id"])
    person_b, year_b, gold_b = case_goal(case_b["case_id"])
    if year_a != year_b:
        return {"ok": False, "reason": f"year mismatch ({year_a} vs {year_b})"}

    a_events, _dropped = group_events(case_a["fact_lines"])
    a_entities, _year = find_entities_and_year(a_events)
    donor_lines, entity_map = rename_donor(case_b["fact_lines"], "b", set(a_entities) | {person_a}, rng,
                                            primary_person=person_b)
    if person_b not in entity_map:
        return {"ok": False, "reason": f"donor's own taxpayer {person_b!r} not found as an entity"}
    renamed_person_b = entity_map[person_b]

    connector = connector_lines(person_a, renamed_person_b, year_a, connector_amount)
    merged_lines = case_a["fact_lines"] + connector + donor_lines

    a_texts = {span_value(parse_fact_line(l)[1][0]) for l in case_a["fact_lines"] if parse_fact_line(l)}
    b_texts = {span_value(parse_fact_line(l)[1][0]) for l in donor_lines if parse_fact_line(l)}
    if a_texts & b_texts:
        return {"ok": False, "reason": f"key/entity collision after rename: {a_texts & b_texts}"}
    if len(merged_lines) != len(case_a["fact_lines"]) + len(connector) + len(donor_lines):
        return {"ok": False, "reason": "fact count mismatch after merge"}

    outcome, _ = query_with_injected_facts(case_a["case_id"], connector + donor_lines)
    if outcome in ("proof_fails", "timeout"):
        return {"ok": False, "reason": f"solver did not return a definite value ({outcome})"}
    new_gold = int(gold_a) if outcome == "same" else int(outcome.split(":")[1])
    if new_gold == int(gold_a) or new_gold == int(gold_b):
        return {"ok": False, "reason": "merged answer reproduces a parent's answer"}

    return {"ok": True, "method": "merge", "source_cases": [case_a["case_id"], case_b["case_id"]],
            "relationship": "employer_employee", "fact_lines": merged_lines, "gold_amount": new_gold,
            "person": person_a, "year": year_a}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="report results, write nothing")
    args = parser.parse_args()

    cases = load_pilot_cases()
    audit = shared.load_json(AUDIT_PATH) if AUDIT_PATH.exists() else None
    print(f"loaded {len(cases)} pilot cases" + (", audit found" if audit else " (no audit found)"))
    print("compose_cases.py wired: compose_via_injection, compose_via_merge, rename_donor, connector_lines")
    if args.dry_run:
        print("dry run - no composed cases generated")


if __name__ == "__main__":
    main()
