"""Runs a literature baseline (ProCoT, MediQ, UA-Multi, Doctor-R1) on SARA-Ask, Ambig-SWE or EviMed-Derm. Records use
each environment's schema, so the environment scorers read them unchanged.

    SOI_LOCAL_MODEL_NAME=qwen3-8b-lit SOI_LOCAL_BASE_URL=http://localhost:8000/v1 \
        python baselines/run.py --domain sara_ask --split test_subset --method mediq --agent qwen3-8b-lit --n-cases 2
"""
import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import domains
import methods
import shared

from data import load_case

OUT_ROOT = domains.REPO_ROOT / "results" / "baselines"
MAX_TURNS = {"sara_ask": 25, "ambig_swe": 35, "evimed_derm": 25}


def run_sara(args, policy):
    metadata = shared.load_json(domains.SARA_METADATA)
    cache = shared.load_json(domains.SARA_CACHE)
    out_dir = Path(args.out_root) / "sara_ask" / args.split / args.agent / args.method
    out_dir.mkdir(parents=True, exist_ok=True)
    case_ids = args.case_ids or domains.sara_cases(args.split)[:args.n_cases]

    def one(case_id):
        if (out_dir / f"{case_id}.json").exists():
            return f"skip {case_id}"
        m = metadata.get(case_id, {})
        seed = ({"opener_text": m["opener_text"], "seed_fact_ids": m["seed_fact_ids"]}
                if m.get("seeded") and "opener_text" in m and "seed_fact_ids" in m else None)
        load_bearing = set(cache[case_id]["load_bearing_fact_ids"]) if case_id in cache else None
        try:
            result = domains.SaraEpisode(load_case(case_id, domains.SARA_CASES), args, policy, seed, load_bearing).run()
        except Exception as error:
            return f"FAILED {case_id}: {type(error).__name__}: {error}"
        result["seed"] = 42
        domains.dialogue.save_result(result, out_dir, load_bearing, json_only=True)
        return f"{case_id}: {result['ended_reason']}, {result['num_questions']}Q/{result['num_lookups']}L"

    return out_dir, case_ids, one


def run_episodes(args, policy, cases, episode, key):
    out_dir = Path(args.out_root) / args.domain / args.agent / args.method
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = [c for c in cases if not args.case_ids or c[key] in args.case_ids][:args.n_cases]
    lookup_re = domains.LOOKUP_RE[args.domain]

    def one(case):
        path = out_dir / f"{case[key]}.json"
        if path.exists():
            return f"skip {case[key]}"
        try:
            record = episode(case, args, policy, args.domain, lookup_re).run()
        except Exception as error:
            return f"FAILED {case[key]}: {type(error).__name__}: {error}"
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
        return f"{case[key]}: {record['ended_reason']}, {record['num_questions']}Q/{record['num_lookups']}L"

    return out_dir, cases, one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["sara_ask", "ambig_swe", "evimed_derm"], required=True)
    ap.add_argument("--method", choices=list(methods.METHODS), required=True)
    ap.add_argument("--agent", required=True, help="served model name (SOI_LOCAL_MODEL_NAME, so no registry sampling)")
    ap.add_argument("--family", default="qwen3", choices=list(domains.model_registry.FAMILIES))
    ap.add_argument("--split", default="test_subset", choices=["test", "test_subset"], help="SARA-Ask only")
    ap.add_argument("--user-model", default="gpt-5.6-luna")
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--n-cases", type=int, default=None)
    ap.add_argument("--case-ids", nargs="*")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--mediq-threshold", type=float, default=methods.MEDIQ_THRESHOLD)
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    args = ap.parse_args()
    args.max_turns = args.max_turns or MAX_TURNS[args.domain]
    args.prompt, args.temperature = "naive", None
    methods.MEDIQ_THRESHOLD = args.mediq_threshold
    policy = methods.METHODS[args.method]

    if args.domain == "sara_ask":
        out_dir, items, one = run_sara(args, policy)
    elif args.domain == "ambig_swe":
        out_dir, items, one = run_episodes(args, policy, domains.ambig_cases(), domains.AmbigEpisode, "instance_id")
    else:
        out_dir, items, one = run_episodes(args, policy, domains.derm_cases(), domains.DermEpisode, "case_id")
    print(f"=== {args.method} on {args.domain}: {len(items)} cases -> {out_dir}")
    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        for future in concurrent.futures.as_completed([pool.submit(one, item) for item in items]):
            print(" ", future.result())


if __name__ == "__main__":
    main()
