"""Generates teacher demonstrations (scoreboard episodes) on SARA-Ask. Paid API calls.

Usage:
    python training/demonstrations/generate.py --write-case-list 700
    python training/demonstrations/generate.py --num-cases 5
    python training/demonstrations/generate.py --case-list data/demonstrations/cases.json --offset 0 --limit 44
"""
import argparse
import json
import random
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
for p in (SCRIPTS_DIR, REPO_ROOT / "agents", REPO_ROOT / "environments" / "sara_ask"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import teacher
import case_pool
import episode
from data import load_case

DATASET_DIR = REPO_ROOT / "data" / "sara_ask"
ESSENTIAL_FACTS_PATH = DATASET_DIR / "essential_facts.json"
DEMO_DIR = REPO_ROOT / "data" / "demonstrations"
DEFAULT_CASE_LIST = DEMO_DIR / "cases.json"
DEFAULT_OUT_DIR = DEMO_DIR / "episodes"


def run_case(case_id, metadata, essential_facts, split_lookup, args):
    case = load_case(case_id, DATASET_DIR / "cases")
    opener = metadata[case_id]["opener_text"]
    seed_fact_ids = metadata[case_id]["seed_fact_ids"]
    load_bearing_ids = set(essential_facts[case_id]["load_bearing_fact_ids"])
    base_case_ids = metadata[case_id].get("source_cases", [case_id])

    episodes = []
    for attempt in range(1, args.attempts_per_case + 1):
        result = teacher.run_scoreboard_construction(case, opener, args.constructor_model, args.sim_model,
                                             max_turns=teacher.MAX_TURNS, cases_dir=DATASET_DIR / "cases",
                                             seed_fact_ids=seed_fact_ids)
        suff = teacher.check_sufficiency(case_id, result["disclosed_fact_ids"], DATASET_DIR / "cases")
        ep = episode.build(case, result, suff, base_case_ids, split_lookup[case_id],
                            load_bearing_ids, attempt, teacher.SYSTEM_PROMPT_PATH)
        episodes.append(ep)
    return episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-cases", type=int, help="random sample of this many cases (ignored if --case-list given)")
    parser.add_argument("--attempts-per-case", type=int, default=3)
    parser.add_argument("--constructor-model", default="gpt-5.6-terra")
    parser.add_argument("--sim-model", default="gpt-5.6-luna")
    parser.add_argument("--tier", choices=["tier1", "tier2", "both"], default="tier1",
                        help="random-sample mode only: tier1 = tax_case only, tier2 = filtered composed/injection/merged only, both = combined")
    parser.add_argument("--rebuild-pool", action="store_true", help="recompute the tier2 filter instead of using the cache")
    parser.add_argument("--case-list", help="a saved case selection (data/demonstrations/cases.json) - fixed order, tier1 then tier2_selected")
    parser.add_argument("--offset", type=int, default=0, help="--case-list only: start this far into the list")
    parser.add_argument("--limit", type=int, help="--case-list only: how many cases from --offset (default: all remaining)")
    parser.add_argument("--write-case-list", type=int, metavar="N",
                        help="write data/demonstrations/cases.json (all tier1 plus a seeded sample of tier2, N cases in total) and exit")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="skip a case if its episode files already exist in --out-dir (default on, for batched reruns)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    metadata = json.loads((DATASET_DIR / "metadata.json").read_text())
    essential_facts = json.loads(ESSENTIAL_FACTS_PATH.read_text())
    split = json.loads((DATASET_DIR / "split.json").read_text())
    split_lookup = {cid: name for name in ("train", "test") for cid in split[name]}

    if args.write_case_list:
        pool = case_pool.get(metadata, essential_facts, split, DATASET_DIR / "cases", rebuild=args.rebuild_pool)
        n_tier2 = args.write_case_list - len(pool["tier1"])
        random.seed(args.seed)
        chosen = {"tier1": pool["tier1"], "tier2_selected": sorted(random.sample(pool["tier2"], n_tier2)),
                  "total": args.write_case_list, "seed": args.seed, "tier2_pool_size": len(pool["tier2"]),
                  "target": args.write_case_list}
        DEFAULT_CASE_LIST.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_CASE_LIST.write_text(json.dumps(chosen, indent=2))
        print(f"wrote {DEFAULT_CASE_LIST}: {len(chosen['tier1'])} tier1 + {n_tier2} tier2")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.case_list:
        case_list = json.loads(Path(args.case_list).read_text())
        ordered = case_list["tier1"] + case_list["tier2_selected"]
        end = None if args.limit is None else args.offset + args.limit
        selected = ordered[args.offset:end]
        print(f"case list: {len(ordered)} total, running slice [{args.offset}:{end}] = {len(selected)} cases")
    else:
        if not args.num_cases:
            parser.error("--num-cases is required unless --case-list is given")
        pool = case_pool.get(metadata, essential_facts, split, DATASET_DIR / "cases", rebuild=args.rebuild_pool)
        candidates = {"tier1": pool["tier1"], "tier2": pool["tier2"], "both": pool["tier1"] + pool["tier2"]}[args.tier]
        print(f"pool: {len(pool['tier1'])} tier1, {len(pool['tier2'])} tier2 "
              f"(max_load_bearing={pool['max_load_bearing']}), using {args.tier}")
        random.seed(args.seed)
        selected = random.sample(candidates, min(args.num_cases, len(candidates)))

    if args.skip_existing:
        before = len(selected)
        selected = [cid for cid in selected if not (out_dir / f"{cid}_1.json").exists()]
        skipped = before - len(selected)
        if skipped:
            print(f"skipping {skipped} cases already done in {out_dir}")

    print(f"running {len(selected)} cases x {args.attempts_per_case} attempts = {len(selected) * args.attempts_per_case} episodes")

    accepted, rejected = 0, 0
    prompt_in = prompt_cached = prompt_cache_write = prompt_out = 0
    for case_id in selected:
        print(f"  {case_id}...")
        for ep in run_case(case_id, metadata, essential_facts, split_lookup, args):
            path = out_dir / f"{case_id}_{ep['meta']['attempt']}.json"
            path.write_text(json.dumps(ep, indent=2))
            accepted += ep["meta"]["accepted"]
            rejected += not ep["meta"]["accepted"]
            tt = ep["tokens"]["token_totals"]
            prompt_in += tt["constructor_prompt_tokens"] + tt["sim_prompt_tokens"]
            prompt_cached += tt["constructor_cached_tokens"] + tt["sim_cached_tokens"]
            prompt_cache_write += tt["constructor_cache_write_tokens"] + tt["sim_cache_write_tokens"]
            prompt_out += tt["constructor_completion_tokens"] + tt["sim_completion_tokens"]
            print(f"    attempt {ep['meta']['attempt']}: "
                  f"{'accepted' if ep['meta']['accepted'] else 'rejected (' + ep['meta']['reject_reason'] + ')'}")

    total = accepted + rejected
    print(f"\naccepted {accepted}/{total} ({accepted/total:.0%})" if total else "\nno episodes generated")
    print(f"tokens: in={prompt_in:,} (cached={prompt_cached:,}, {prompt_cached/prompt_in:.0%}) "
          f"cache_write={prompt_cache_write:,} out={prompt_out:,}"
          if prompt_in else "")
    print(f"wrote episodes to {out_dir}")


if __name__ == "__main__":
    main()
