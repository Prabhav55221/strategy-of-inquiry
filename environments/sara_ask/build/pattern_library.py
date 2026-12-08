"""Harvests injectable ground-fact patterns from the SARA entailment cases.

Usage:
    python environments/sara_ask/build/pattern_library.py
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT / "agents", REPO_ROOT / "environments" / "sara_ask",
           REPO_ROOT / "environments" / "sara_ask" / "build"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import shared

from data import CASES_DIR, ROLE_PREDS, is_simple_facts_section, parse_fact_line
from data import parse_fact_lines, span_value, split_sections
from data import select_case_ids, pick_names, EVENT_TYPE_PHRASE, IMPERSONAL_ENTITY_TYPES
from ablation import case_goal, query_with_injected_facts

OUTPUT_PATH = REPO_ROOT / "data" / "sara_ask" / "pattern_library.json"
FILENAME_RE = re.compile(r"^(s[0-9A-Za-z_]+)_(pos|neg)$")
ENTITY_ROLE_PREDS = {"agent_", "patient_"}
VERIFY_N_CASES = 5
VERIFY_SEED = 42


def group_events(fact_lines: list) -> tuple:
    """Groups ground event/role facts by span key. Returns (events, dropped_lines)."""
    events, dropped = {}, []
    for line in fact_lines:
        parsed = parse_fact_line(line)
        if parsed is None:
            dropped.append(line)
            continue
        pred, args = parsed
        if pred not in ROLE_PREDS and len(args) == 1:
            key = args[0]
            ev = events.setdefault(key, {"type": None, "lines": []})
            ev["type"] = pred
            ev["lines"].append(line)
        elif pred in ROLE_PREDS and len(args) == 2:
            key = args[0]
            events.setdefault(key, {"type": None, "lines": []})
            events[key]["lines"].append(line)
        else:
            dropped.append(line)
    return list(events.values()), dropped


def find_entities_and_year(events: list) -> tuple:
    """Returns (entities ranked by agent_/patient_ count, modal start_/end_ year)."""
    event_key_texts = {span_value(parse_fact_line(ev["lines"][0])[1][0]) for ev in events if ev["lines"]}
    entity_counts, year_counts = Counter(), Counter()
    for ev in events:
        for line in ev["lines"]:
            pred, args = parse_fact_line(line)
            if pred in ENTITY_ROLE_PREDS and len(args) == 2:
                val = span_value(args[1])
                if val in event_key_texts:
                    continue
                if isinstance(val, str):
                    entity_counts[val] += 1
            elif pred in ("start_", "end_") and len(args) == 2:
                val = span_value(args[1])
                if isinstance(val, int) and len(str(val)) == 8:
                    year_counts[val // 10000] += 1
    ranked_entities = [name for name, _ in entity_counts.most_common()]
    year = year_counts.most_common(1)[0][0] if year_counts else None
    return ranked_entities, year


def impersonal_entities(events: list) -> dict:
    """Institution entity -> its EVENT_TYPE_PHRASE noun phrase."""
    result = {}
    for ev in events:
        if ev["type"] not in IMPERSONAL_ENTITY_TYPES:
            continue
        agents = set()
        for line in ev["lines"]:
            pred, args = parse_fact_line(line)
            if pred == "agent_" and len(args) == 2:
                agents.add(span_value(args[1]))
        if len(agents) == 1:
            result[next(iter(agents))] = EVENT_TYPE_PHRASE[ev["type"]]
    return result


def templatize(events: list, subsection_id: str, ranked_entities: list) -> list:
    """Rewrites span keys to injectable keys and entities to {person}/{other_N} placeholders."""
    placeholder = {name: ("{person}" if i == 0 else f"{{other_{i}}}") for i, name in enumerate(ranked_entities)}
    old_key_text_to_new = {}
    for i, ev in enumerate(events):
        if not ev["lines"]:
            continue
        old_key_text = span_value(parse_fact_line(ev["lines"][0])[1][0])
        old_key_text_to_new[old_key_text] = f"inj_{subsection_id}_{i}"

    result = []
    for i, ev in enumerate(events):
        new_key = f"inj_{subsection_id}_{i}"
        new_lines = []
        for line in ev["lines"]:
            pred, args = parse_fact_line(line)
            new_args = []
            for j, arg in enumerate(args):
                if j == 0:
                    new_args.append(f'span("{new_key}",0,1)')
                    continue
                val = span_value(arg)
                if val in old_key_text_to_new:
                    new_args.append(f'span("{old_key_text_to_new[val]}",0,1)')
                elif isinstance(val, str) and val in placeholder:
                    new_args.append(f'span("{placeholder[val]}",0,1)')
                else:
                    new_args.append(arg)
            new_lines.append(f'{pred}({",".join(new_args)}).')
        result.append({"type": ev["type"], "new_key": new_key, "lines": new_lines})
    return result


DATE_RE = re.compile(r"\b(\d{4})(\d{4})\b")


def shift_pattern_year(lines: list, old_year: int, new_year: int) -> list:
    """Rewrites YYYYMMDD dates matching old_year to new_year, preserving month/day."""
    def repl(m):
        year, rest = m.groups()
        return f"{new_year}{rest}" if int(year) == old_year else m.group(0)
    return [DATE_RE.sub(repl, line) for line in lines]


def harvest_file(path: Path) -> dict:
    """Pattern dict for one s*_pos/neg case file (None if the name doesn't match)."""
    m = FILENAME_RE.match(path.stem)
    if not m:
        return None
    subsection_id, polarity = m.groups()
    sections = split_sections(path.read_text())

    if not is_simple_facts_section(sections["Facts"]):
        return {
            "subsection_id": subsection_id, "section": re.match(r"s(\d+)", subsection_id).group(1),
            "polarity": polarity, "source_file": path.name, "skip_reason": "non_simple_facts_section",
            "year_in_pattern": None, "n_entities": 0, "events": [], "n_dropped_lines": 0, "dropped_lines": [],
        }

    fact_lines = parse_fact_lines(sections["Facts"])
    events, dropped = group_events(fact_lines)
    ranked_entities, year = find_entities_and_year(events)
    templated = templatize(events, f"{subsection_id}_{polarity}", ranked_entities)
    return {
        "subsection_id": subsection_id,
        "section": re.match(r"s(\d+)", subsection_id).group(1),
        "polarity": polarity,
        "source_file": path.name,
        "skip_reason": None,
        "year_in_pattern": year,
        "n_entities": len(ranked_entities),
        "events": templated,
        "n_dropped_lines": len(dropped),
        "dropped_lines": dropped,
    }


def pattern_injection_lines(pattern: dict, case_id: str, cases_dir: Path = CASES_DIR,
                             entity_prefix: str = "InjectedOther", existing_entities=None,
                             rng=None) -> list:
    """Fills a pattern's placeholders, shifts dates to case_id's tax year, returns raw fact lines."""
    if not pattern["events"]:
        return []

    person, goal_year, _gold = case_goal(case_id, cases_dir)
    fmt_kwargs = {"person": person}
    if rng is not None and existing_entities is not None:
        impersonal = impersonal_entities(pattern["events"])
        person_slots = [i for i in range(1, pattern["n_entities"]) if f"{{other_{i}}}" not in impersonal]
        other_names = iter(pick_names(rng, len(person_slots), exclude=set(existing_entities) | {person}))
        for i in range(1, pattern["n_entities"]):
            placeholder = f"{{other_{i}}}"
            fmt_kwargs[f"other_{i}"] = impersonal.get(placeholder) or next(other_names)
    else:
        for i in range(1, pattern["n_entities"]):
            fmt_kwargs[f"other_{i}"] = f"{entity_prefix}{i}"

    target_year = int(goal_year) if goal_year else pattern["year_in_pattern"]

    injected_lines = []
    for ev in pattern["events"]:
        lines = ev["lines"]
        if pattern["year_in_pattern"] is not None and target_year is not None:
            lines = shift_pattern_year(lines, pattern["year_in_pattern"], target_year)
        injected_lines.extend(l.format(**fmt_kwargs) for l in lines)
    return injected_lines


def verify_pattern(pattern: dict, sample_case_ids: list) -> list:
    """Injects the pattern into sample cases, returns the solver's outcome per case."""
    if not pattern["events"]:
        return [{"case_id": cid, "outcome": "no_facts_to_inject"} for cid in sample_case_ids]

    results = []
    for case_id in sample_case_ids:
        injected_lines = pattern_injection_lines(pattern, case_id)
        outcome, _gold = query_with_injected_facts(case_id, injected_lines)
        results.append({"case_id": case_id, "outcome": outcome})
    return results


def build_library(verify: bool = True, verify_n_cases: int = VERIFY_N_CASES,
                   verify_seed: int = VERIFY_SEED) -> dict:
    entailment_files = sorted(CASES_DIR.glob("s*_pos.pl")) + sorted(CASES_DIR.glob("s*_neg.pl"))
    sample_case_ids = select_case_ids(verify_n_cases, verify_seed) if verify else []

    patterns, by_predicate = [], {}
    for path in entailment_files:
        pattern = harvest_file(path)
        if pattern is None:
            continue
        if verify:
            pattern["verification"] = verify_pattern(pattern, sample_case_ids)
        patterns.append(pattern)
        for ev in pattern["events"]:
            if ev["type"]:
                by_predicate.setdefault(ev["type"], []).append(pattern["subsection_id"] + "_" + pattern["polarity"])

    return {"patterns": patterns, "by_predicate": by_predicate, "sample_case_ids": sample_case_ids}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-verify", action="store_true", help="skip solver verification (faster, for iterating)")
    parser.add_argument("--output-path", default=str(OUTPUT_PATH))
    parser.add_argument("--verify-n-cases", type=int, default=VERIFY_N_CASES)
    parser.add_argument("--verify-seed", type=int, default=VERIFY_SEED)
    args = parser.parse_args()

    library = build_library(verify=not args.no_verify, verify_n_cases=args.verify_n_cases,
                             verify_seed=args.verify_seed)
    shared.save_json(Path(args.output_path), library)

    n_skipped = sum(1 for p in library["patterns"] if p.get("skip_reason"))
    n_empty = sum(1 for p in library["patterns"] if not p["events"] and not p.get("skip_reason"))
    n_dropped_total = sum(p["n_dropped_lines"] for p in library["patterns"])
    print(f"harvested {len(library['patterns'])} patterns covering {len(library['by_predicate'])} distinct predicates")
    print(f"  {n_skipped} skipped (non-simple Facts section, e.g. inline helper rules)")
    print(f"  {n_empty} with no ground-fact events (pure-formula subsections)")
    print(f"dropped {n_dropped_total} derived/unmatched lines across the remaining patterns")
    print(f"wrote {args.output_path}")


if __name__ == "__main__":
    main()
