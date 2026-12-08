"""Classifies each harvested predicate as reachable or no_signal.

Usage (needs pattern_library.json):
    python environments/sara_ask/build/reachability_audit.py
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

from data import select_case_ids
from ablation import query_with_injected_facts
from pattern_library import OUTPUT_PATH as LIBRARY_PATH, pattern_injection_lines

OUTPUT_PATH = REPO_ROOT / "data" / "sara_ask" / "reachability_audit.json"
ESCALATION_CASE_SEED, ESCALATION_CASE_N = 7, 10
MAX_PATTERNS_TRIED = 8


def distinct_patterns_for(patterns_by_key: dict, subsection_keys: list) -> list:
    """Distinct non-empty patterns for a predicate, _pos and shortest first."""
    seen, ordered = set(), []
    for key in subsection_keys:
        if key in seen:
            continue
        seen.add(key)
        p = patterns_by_key[key]
        if p["events"]:
            ordered.append(p)
    ordered.sort(key=lambda p: (p["polarity"] != "pos", sum(len(ev["lines"]) for ev in p["events"])))
    return ordered


def test_pattern(pattern: dict, case_ids: list) -> list:
    results = []
    for case_id in case_ids:
        injected_lines = pattern_injection_lines(pattern, case_id)
        outcome, _gold = query_with_injected_facts(case_id, injected_lines)
        results.append({"case_id": case_id, "outcome": outcome})
    return results


def audit_predicate(candidates: list, primary_case_ids: list, escalation_case_ids: list,
                     max_patterns_tried: int = MAX_PATTERNS_TRIED) -> dict:
    if not candidates:
        return {"classification": "no_pattern"}

    primary = candidates[0]
    primary_results = test_pattern(primary, primary_case_ids)
    n_moved = sum(1 for r in primary_results if r["outcome"].startswith("different"))
    attempts = [{"pattern": f"{primary['subsection_id']}_{primary['polarity']}",
                 "n_cases_tested": len(primary_results), "n_moved": n_moved}]
    if n_moved:
        return {"classification": "reachable", "winning_pattern": attempts[0]["pattern"],
                "escalated": False, "patterns_attempted": attempts, "results": primary_results}

    for pattern in candidates[1:max_patterns_tried]:
        esc_results = test_pattern(pattern, escalation_case_ids)
        n_moved = sum(1 for r in esc_results if r["outcome"].startswith("different"))
        attempts.append({"pattern": f"{pattern['subsection_id']}_{pattern['polarity']}",
                          "n_cases_tested": len(esc_results), "n_moved": n_moved})
        if n_moved:
            return {"classification": "reachable", "winning_pattern": attempts[-1]["pattern"],
                    "escalated": True, "patterns_attempted": attempts, "results": esc_results}

    return {"classification": "no_signal", "escalated": len(attempts) > 1,
            "patterns_attempted": attempts, "results": primary_results,
            "n_patterns_available": len(candidates)}


def build_audit(library: dict, escalation_case_n: int = ESCALATION_CASE_N,
                 escalation_case_seed: int = ESCALATION_CASE_SEED,
                 max_patterns_tried: int = MAX_PATTERNS_TRIED) -> dict:
    patterns_by_key = {p["subsection_id"] + "_" + p["polarity"]: p for p in library["patterns"]}
    primary_case_ids = select_case_ids(n=None)
    escalation_case_ids = select_case_ids(escalation_case_n, escalation_case_seed)

    audit = {}
    for predicate, subsection_keys in library["by_predicate"].items():
        candidates = distinct_patterns_for(patterns_by_key, subsection_keys)
        print(f"auditing {predicate} ({len(candidates)} distinct patterns available)...")
        audit[predicate] = audit_predicate(candidates, primary_case_ids, escalation_case_ids, max_patterns_tried)

    return {"predicates": audit, "primary_case_ids": primary_case_ids, "escalation_case_ids": escalation_case_ids}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library-path", default=str(LIBRARY_PATH))
    parser.add_argument("--output-path", default=str(OUTPUT_PATH))
    parser.add_argument("--escalation-case-n", type=int, default=ESCALATION_CASE_N)
    parser.add_argument("--escalation-case-seed", type=int, default=ESCALATION_CASE_SEED)
    parser.add_argument("--max-patterns-tried", type=int, default=MAX_PATTERNS_TRIED)
    args = parser.parse_args()

    library_path = Path(args.library_path)
    assert library_path.exists(), f"{library_path} not found - run pattern_library.py first"
    library = shared.load_json(library_path)

    audit = build_audit(library, args.escalation_case_n, args.escalation_case_seed, args.max_patterns_tried)
    shared.save_json(Path(args.output_path), audit)

    by_class = {}
    for p in audit["predicates"].values():
        by_class.setdefault(p["classification"], 0)
        by_class[p["classification"]] += 1
    n_escalated = sum(1 for p in audit["predicates"].values() if p.get("escalated"))
    print(f"\n{len(audit['predicates'])} predicates classified:")
    for cls, n in sorted(by_class.items()):
        print(f"  {cls}: {n}")
    print(f"{n_escalated} predicates needed escalation beyond their first pattern")
    print(f"wrote {args.output_path}")


if __name__ == "__main__":
    main()
