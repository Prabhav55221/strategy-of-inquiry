"""Builds the SARA-Ask dataset: pattern library, reachability audit, openers, composed cases.

Usage (build.sh sets the caps to 34/15):
    python environments/sara_ask/build/build_dataset.py --dry-run
    python environments/sara_ask/build/build_dataset.py --naturalize --output-dir data/sara_ask \
        --max-injections-per-case 34 --max-merges-per-case 15
"""
import argparse
import itertools
import random
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (REPO_ROOT / "agents", REPO_ROOT / "environments" / "sara_ask",
           REPO_ROOT / "environments" / "sara_ask" / "build"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import shared

import pattern_library
import reachability_audit
import seed_selection
import compose_cases
from data import load_pilot_cases, render_fact_sheet
from ablation import case_goal, query_with_fact_subset_lines

OUTPUT_DATASET_DIR = REPO_ROOT / "data" / "sara_ask"
COMPOSE_SEED = 42
MAX_INJECTIONS_PER_CASE = 3
MAX_MERGES_PER_CASE = 2


def load_or_build(path: Path, build_fn, force: bool):
    if path.exists() and not force:
        return shared.load_json(path)
    result = build_fn()
    shared.save_json(path, result)
    return result


def load_or_build_seeds(cases: list, naturalize: bool, force: bool, seed: int, max_resample_attempts: int,
                         naturalize_model: str) -> dict:
    """load_or_build for opener seeds; also rebuilds if --naturalize is set but the cache isn't naturalized."""
    path = seed_selection.OUTPUT_PATH
    if path.exists() and not force:
        cached = shared.load_json(path)
        cached_naturalized = any("opener_text_mechanical" in s for s in cached.values())
        if not naturalize or cached_naturalized:
            return cached
        print("cached seeds aren't naturalized but --naturalize was requested - regenerating")
    seeds = seed_selection.build_seeds(cases, naturalize=naturalize, seed=seed,
                                        max_resample_attempts=max_resample_attempts,
                                        naturalize_model=naturalize_model)
    shared.save_json(path, seeds)
    return seeds


def stage_compose(cases: list, library: dict, audit: dict, rng: random.Random, max_injections_per_case: int,
                   max_merges_per_case: int, connector_amount: int) -> list:
    """Solver-verified injections and same-year merges, capped per base case."""
    patterns_by_key = {p["subsection_id"] + "_" + p["polarity"]: p for p in library["patterns"]}
    reachable = [audit["predicates"][pred]["winning_pattern"] for pred in audit["predicates"]
                 if audit["predicates"][pred]["classification"] == "reachable"]

    composed = []
    injection_count = Counter()
    injection_attempts = list(itertools.product(cases, reachable))
    rng.shuffle(injection_attempts)
    for case, pattern_key in injection_attempts:
        if injection_count[case["case_id"]] >= max_injections_per_case:
            continue
        result = compose_cases.compose_via_injection(case, patterns_by_key[pattern_key], rng)
        if result["ok"]:
            composed.append(result)
            injection_count[case["case_id"]] += 1

    merge_count = Counter()
    by_year = {}
    for c in cases:
        _, year, _ = case_goal(c["case_id"])
        by_year.setdefault(year, []).append(c)
    merge_pairs = [pair for cs in by_year.values() for pair in itertools.combinations(cs, 2)]
    rng.shuffle(merge_pairs)
    for case_a, case_b in merge_pairs:
        if merge_count[case_a["case_id"]] >= max_merges_per_case or merge_count[case_b["case_id"]] >= max_merges_per_case:
            continue
        result = compose_cases.compose_via_merge(case_a, case_b, rng, connector_amount)
        if result["ok"]:
            composed.append(result)
            merge_count[case_a["case_id"]] += 1
            merge_count[case_b["case_id"]] += 1

    return composed


def build_composed_seeds(composed: list, naturalize: bool, seed: int, max_resample_attempts: int,
                          naturalize_model: str) -> dict:
    """Opener seeds for composed cases, solver-checked in memory."""
    rng = random.Random(seed)
    seeds = {}
    for i, c in enumerate(composed):
        case_id = f"composed_{c['method']}_{i}"
        person = c["person"]
        case = {"case_id": case_id, "fact_lines": c["fact_lines"], "fact_sheet": render_fact_sheet(c["fact_lines"])}
        query_fn = lambda seed_fact_ids, c=c: query_with_fact_subset_lines(
            c["person"], c["year"], c["gold_amount"], c["fact_lines"], seed_fact_ids)
        result = seed_selection.select_seed(case, person, rng, max_resample_attempts, query_fn=query_fn)
        if result["seeded"] and naturalize:
            result["opener_text_mechanical"] = result["opener_text"]
            result["opener_text"] = seed_selection.naturalize_opener(result["opener_text"], person, naturalize_model)
        seeds[case_id] = result
        status = "seeded" if result["seeded"] else f"UNSEEDED ({result['reason']})"
        print(f"{case_id}: {status} (attempts={result['attempts']})")
    return seeds


def write_case_file(path: Path, person: str, year: str, gold: int, fact_lines: list, text_comment: str):
    content = (
        f"% Text\n% {text_comment}\n\n"
        f"% Question\n% How much tax does {person} have to pay in {year}? ${gold}\n\n"
        f"% Facts\n:- [statutes/prolog/init].\n" + "\n".join(fact_lines) + "\n\n"
        f"% Test\n:- tax(\"{person}\",{year},{gold}).\n:- halt.\n"
    )
    path.write_text(content)


def build(output_dir: Path, naturalize: bool, dry_run: bool, force: bool,
          compose_seed: int = COMPOSE_SEED, max_injections_per_case: int = MAX_INJECTIONS_PER_CASE,
          max_merges_per_case: int = MAX_MERGES_PER_CASE, connector_amount: int = compose_cases.CONNECTOR_AMOUNT,
          verify_n_cases: int = pattern_library.VERIFY_N_CASES, verify_seed: int = pattern_library.VERIFY_SEED,
          escalation_case_n: int = reachability_audit.ESCALATION_CASE_N,
          escalation_case_seed: int = reachability_audit.ESCALATION_CASE_SEED,
          max_patterns_tried: int = reachability_audit.MAX_PATTERNS_TRIED,
          opener_seed: int = seed_selection.SEED, max_resample_attempts: int = seed_selection.MAX_RESAMPLE_ATTEMPTS,
          naturalize_model: str = seed_selection.NATURALIZE_MODEL):
    cases = load_pilot_cases(n=None)
    rng = random.Random(compose_seed)

    library = load_or_build(pattern_library.OUTPUT_PATH,
                             lambda: pattern_library.build_library(verify=True, verify_n_cases=verify_n_cases,
                                                                    verify_seed=verify_seed), force)
    audit = load_or_build(reachability_audit.OUTPUT_PATH,
                           lambda: reachability_audit.build_audit(library, escalation_case_n, escalation_case_seed,
                                                                   max_patterns_tried), force)
    seeds = load_or_build_seeds(cases, naturalize, force, opener_seed, max_resample_attempts, naturalize_model)
    composed = stage_compose(cases, library, audit, rng, max_injections_per_case, max_merges_per_case,
                              connector_amount)
    composed_seeds = build_composed_seeds(composed, naturalize, opener_seed + 1, max_resample_attempts,
                                           naturalize_model)

    metadata = {}
    for case in cases:
        seed = seeds.get(case["case_id"], {})
        metadata[case["case_id"]] = {"type": "base", "source_cases": [case["case_id"]], **seed}
    for i, c in enumerate(composed):
        case_id = f"composed_{c['method']}_{i}"
        seed = composed_seeds.get(case_id, {})
        metadata[case_id] = {"type": c["method"],
                              **{k: v for k, v in c.items() if k not in ("fact_lines", "method", "ok")},
                              **seed}

    print_stats(cases, library, audit, seeds, composed, composed_seeds)

    if dry_run:
        print("\ndry run - dataset not written")
        return

    cases_dir = output_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    for stale in cases_dir.glob("*.pl"):
        stale.unlink()
    for case in cases:
        person, year, gold = case_goal(case["case_id"])
        seed = seeds.get(case["case_id"], {})
        text = f"Base pilot case, carried into mod-v1. Opener seed: {seed.get('opener_text', 'none')}"
        write_case_file(cases_dir / f"{case['case_id']}.pl", person, year, int(gold), case["fact_lines"], text)

    for i, c in enumerate(composed):
        case_id = f"composed_{c['method']}_{i}"
        seed = composed_seeds.get(case_id, {})
        text = (f"Composed via {c['method']} from {c['source_cases']}. "
                f"Opener seed: {seed.get('opener_text', 'none')}")
        person = c.get("person") or case_goal(c["source_cases"][0])[0]
        year = c.get("year") or case_goal(c["source_cases"][0])[1]
        write_case_file(cases_dir / f"{case_id}.pl", person, year, c["gold_amount"], c["fact_lines"], text)

    shared.save_json(output_dir / "metadata.json", metadata)
    print(f"\nwrote {len(cases) + len(composed)} case files to {cases_dir}")
    print(f"wrote metadata for {len(metadata)} cases to {output_dir / 'metadata.json'}")


def print_stats(cases: list, library: dict, audit: dict, seeds: dict, composed: list, composed_seeds: dict):
    n_reachable = sum(1 for p in audit["predicates"].values() if p["classification"] == "reachable")
    n_no_signal = sum(1 for p in audit["predicates"].values() if p["classification"] == "no_signal")
    n_seeded = sum(1 for s in seeds.values() if s["seeded"])
    n_resampled = sum(1 for s in seeds.values() if s["seeded"] and s["attempts"] > 1)
    n_naturalized = sum(1 for s in seeds.values() if "opener_text_mechanical" in s)
    n_composed_seeded = sum(1 for s in composed_seeds.values() if s["seeded"])
    n_composed_naturalized = sum(1 for s in composed_seeds.values() if "opener_text_mechanical" in s)
    injections = [c for c in composed if c["method"] == "injection"]
    merges = [c for c in composed if c["method"] == "merge"]
    cases_touched_by_composition = {cid for c in composed for cid in c["source_cases"]}

    print("=== SARA-Ask generation stats ===")
    print(f"base cases: {len(cases)}")
    print(f"pattern library: {len(library['patterns'])} patterns "
          f"({sum(1 for p in library['patterns'] if p.get('skip_reason'))} skipped, "
          f"{sum(1 for p in library['patterns'] if not p['events'] and not p.get('skip_reason'))} pure-formula), "
          f"{len(library['by_predicate'])} distinct predicates")
    print(f"reachability audit: {n_reachable} reachable, {n_no_signal} no_signal, "
          f"of {len(audit['predicates'])} predicates")
    print(f"base-case seeds: {n_seeded}/{len(seeds)} seeded ({n_resampled} needed resampling, "
          f"{n_naturalized} naturalized via LLM)")
    print(f"composed cases: {len(composed)} total ({len(injections)} injection, {len(merges)} merge)")
    print(f"  base cases touched by at least one composition: {len(cases_touched_by_composition)}/{len(cases)}")
    print(f"composed-case seeds: {n_composed_seeded}/{len(composed_seeds)} seeded "
          f"({n_composed_naturalized} naturalized via LLM)")
    print(f"total dataset size: {len(cases) + len(composed)} cases")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT_DATASET_DIR))
    parser.add_argument("--naturalize", action="store_true", help="LLM-naturalize openers (costs one call/seeded case)")
    parser.add_argument("--dry-run", action="store_true", help="run every stage, report stats, write nothing")
    parser.add_argument("--force", action="store_true", help="rerun stages even if cached output exists")

    parser.add_argument("--compose-seed", type=int, default=COMPOSE_SEED,
                         help="RNG seed for shuffling injection/merge attempt order")
    parser.add_argument("--max-injections-per-case", type=int, default=MAX_INJECTIONS_PER_CASE)
    parser.add_argument("--max-merges-per-case", type=int, default=MAX_MERGES_PER_CASE)
    parser.add_argument("--connector-amount", type=int, default=compose_cases.CONNECTOR_AMOUNT,
                         help="injected employer-employee connector payment amount for merges")

    parser.add_argument("--verify-n-cases", type=int, default=pattern_library.VERIFY_N_CASES,
                         help="sample size for verifying each harvested pattern moves some case's answer")
    parser.add_argument("--verify-seed", type=int, default=pattern_library.VERIFY_SEED)

    parser.add_argument("--escalation-case-n", type=int, default=reachability_audit.ESCALATION_CASE_N,
                         help="sample size for the reachability audit's escalation re-test")
    parser.add_argument("--escalation-case-seed", type=int, default=reachability_audit.ESCALATION_CASE_SEED)
    parser.add_argument("--max-patterns-tried", type=int, default=reachability_audit.MAX_PATTERNS_TRIED,
                         help="how many distinct patterns to try per predicate before calling it no_signal")

    parser.add_argument("--opener-seed", type=int, default=seed_selection.SEED,
                         help="RNG seed for opener fact-subset selection (separate from --compose-seed)")
    parser.add_argument("--max-resample-attempts", type=int, default=seed_selection.MAX_RESAMPLE_ATTEMPTS,
                         help="how many opener candidates to try before giving up on seeding a case")
    parser.add_argument("--naturalize-model", default=seed_selection.NATURALIZE_MODEL)
    args = parser.parse_args()

    build(Path(args.output_dir), args.naturalize, args.dry_run, args.force,
          compose_seed=args.compose_seed, max_injections_per_case=args.max_injections_per_case,
          max_merges_per_case=args.max_merges_per_case, connector_amount=args.connector_amount,
          verify_n_cases=args.verify_n_cases, verify_seed=args.verify_seed,
          escalation_case_n=args.escalation_case_n, escalation_case_seed=args.escalation_case_seed,
          max_patterns_tried=args.max_patterns_tried, opener_seed=args.opener_seed,
          max_resample_attempts=args.max_resample_attempts, naturalize_model=args.naturalize_model)


if __name__ == "__main__":
    main()
