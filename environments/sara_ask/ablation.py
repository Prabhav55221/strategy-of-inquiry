"""Fact-ablation cache: which fact_ids are essential per case (Prolog solver).

Usage:
    python environments/sara_ask/ablation.py
    python environments/sara_ask/ablation.py --cases-dir data/sara_ask/cases \
        --cache-path data/sara_ask/essential_facts.json --force
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "agents", REPO_ROOT / "environments" / "sara_ask"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import shared

from data import CASES_DIR, SARA_DIR, load_pilot_cases, load_cases_from_dir, split_sections

DEFAULT_CACHE_PATH = REPO_ROOT / "data" / "sara_ask" / "sara_v3_essential_facts.json"
GOAL_RE = re.compile(r'tax\("([^"]+)",\s*(\d+),\s*(\d+)\)')


def _run_query(person: str, year: str, gold: str, fact_lines, timeout: int = 15):
    query = ("% Facts\n" + "\n".join(fact_lines) + "\n% Test\n"
              f':- ( tax("{person}",{year},X) -> format("RESULT=~w~n",[X]) '
              f'; format("RESULT=NONE~n",[]) ), halt.\n')
    with tempfile.TemporaryDirectory() as tmp:
        query_path = Path(tmp) / "query.pl"
        query_path.write_text(query)
        try:
            result = subprocess.run(["swipl", str(query_path)], cwd=SARA_DIR,
                                     capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "timeout", int(gold)
    m = re.search(r"RESULT=(\S+)", result.stdout)
    value = m.group(1) if m else None
    if value is None or value == "NONE":
        return "proof_fails", int(gold)
    return ("same" if int(value) == int(gold) else f"different:{value}"), int(gold)


def case_goal(case_id: str, cases_dir: Path = CASES_DIR):
    content = (cases_dir / f"{case_id}.pl").read_text()
    return re.search(GOAL_RE, content).groups()


def query_with_fact_subset(case_id: str, keep_fact_ids, cases_dir: Path = CASES_DIR, timeout: int = 15):
    """Returns (outcome, gold); outcome in "same"/"different:<value>"/"proof_fails"/"timeout"."""
    content = (cases_dir / f"{case_id}.pl").read_text()
    sections = split_sections(content)
    person, year, gold = re.search(GOAL_RE, content).groups()
    keep_fact_ids = set(keep_fact_ids)

    kept, idx = [], 0
    for l in sections["Facts"]:
        stripped = l.strip()
        if stripped and not stripped.startswith(":-"):
            fact_id = f"f{idx}"
            idx += 1
            if fact_id not in keep_fact_ids:
                continue
        kept.append(l)

    return _run_query(person, year, gold, kept, timeout)


def query_with_fact_subset_lines(person: str, year, gold, fact_lines, keep_fact_ids, timeout: int = 15):
    """query_with_fact_subset on in-memory fact_lines, for composed cases not yet written to disk."""
    keep_fact_ids = set(keep_fact_ids)
    kept, idx = [], 0
    for l in fact_lines:
        stripped = l.strip()
        if stripped and not stripped.startswith(":-"):
            fact_id = f"f{idx}"
            idx += 1
            if fact_id not in keep_fact_ids:
                continue
        kept.append(l)
    return _run_query(person, year, gold, kept, timeout)


def query_with_injected_facts(case_id: str, injected_lines, cases_dir: Path = CASES_DIR, timeout: int = 15):
    """Full fact set for case_id plus injected_lines; returns (outcome, gold)."""
    content = (cases_dir / f"{case_id}.pl").read_text()
    sections = split_sections(content)
    person, year, gold = re.search(GOAL_RE, content).groups()

    all_lines = [l for l in sections["Facts"] if l.strip()] + list(injected_lines)
    return _run_query(person, year, gold, all_lines, timeout)


def ablate_fact(case_id: str, fact_index: int, n_facts: int, cases_dir: Path = CASES_DIR, timeout: int = 15):
    """Outcome with only fact f{fact_index} removed."""
    keep = {f"f{i}" for i in range(n_facts)} - {f"f{fact_index}"}
    outcome, _gold = query_with_fact_subset(case_id, keep, cases_dir, timeout)
    return outcome


def ablate_case(case: dict, cases_dir: Path = CASES_DIR) -> dict:
    n = len(case["fact_lines"])
    outcomes = {f"f{i}": ablate_fact(case["case_id"], i, n, cases_dir) for i in range(n)}
    load_bearing = [fid for fid, outcome in outcomes.items() if outcome != "same"]
    return {"outcomes": outcomes, "load_bearing_fact_ids": load_bearing}


def build_cache(cases: list, cache_path: Path = DEFAULT_CACHE_PATH, force: bool = False,
                 cases_dir: Path = CASES_DIR) -> dict:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = shared.load_json(cache_path) if (cache_path.exists() and not force) else {}

    for case in cases:
        if case["case_id"] in cache and not force:
            print(f"skip {case['case_id']} (already ablated)")
            continue
        print(f"ablating {case['case_id']} ({len(case['fact_lines'])} facts)...")
        cache[case["case_id"]] = ablate_case(case, cases_dir)
        shared.save_json(cache_path, cache)

    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--force", action="store_true", help="re-ablate cases already in the cache")
    parser.add_argument("--all-cases", action="store_true", help="use all 66 eligible train cases, not the 50-case sample")
    parser.add_argument("--cases-dir", default=None, help="load every *.pl in this dir instead of the SARA train pool")
    args = parser.parse_args()

    if args.cases_dir:
        cases_dir = Path(args.cases_dir)
        cases = load_cases_from_dir(cases_dir)
    else:
        cases_dir = CASES_DIR
        cases = load_pilot_cases(n=None) if args.all_cases else load_pilot_cases()

    cache = build_cache(cases, Path(args.cache_path), args.force, cases_dir)
    n_load_bearing = [len(v["load_bearing_fact_ids"]) for v in cache.values()]
    n_total = [len(v["outcomes"]) for v in cache.values()]
    print(f"\n{len(cache)} cases cached at {args.cache_path}")
    print(f"load-bearing facts per case: min={min(n_load_bearing)}, max={max(n_load_bearing)}, "
          f"mean={sum(n_load_bearing)/len(n_load_bearing):.1f} (of mean {sum(n_total)/len(n_total):.1f} total)")


if __name__ == "__main__":
    main()
