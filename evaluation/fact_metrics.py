"""Scores SARA fact acquisition and final submissions with component-bootstrap intervals.

Usage:
    python evaluation/fact_metrics.py --results-dir results/sara_ask/<split>/<model>/<method>
"""
import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "agents", REPO_ROOT / "environments" / "sara_ask"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import shared
from ablation import query_with_fact_subset

DEFAULT_DATASET_DIR = REPO_ROOT / "data" / "sara_ask"
DEFAULT_CACHE = DEFAULT_DATASET_DIR / "essential_facts.json"
JUDGE_PROMPT = Path(__file__).resolve().parent / "prompts" / "fact_submission_judge.md"
UNUSABLE_OUTCOMES = {"timeout"}

HEADLINE_METRICS = [
    "complete_handoff", "required_fact_recall", "supported_claim_precision",
    "questions", "lookups", "actions",
]
DIAGNOSTIC_METRICS = [
    "acquisition_complete", "acquisition_recall", "acquisition_solver_sufficient",
    "final_retention", "unsupported_claim_rate", "protocol_violation_rate",
    "question_precision", "clean_submission",
]


def question_precision(record: dict) -> float:
    """(productive + necessary_negative) / scored questions; None unless turns carry classification labels."""
    labels = [t["classification"] for t in record["turns"] if t.get("classification")]
    scored = [l for l in labels if l not in ("unclassified", "judge_parse_error")]
    if not scored:
        return None
    return sum(1 for l in scored if l in ("productive", "necessary_negative")) / len(scored)


def disclosed_ids(record: dict) -> set:
    ids = set()
    for turn in record["turns"]:
        if turn.get("sim_response") is not None or turn.get("seeded"):
            ids.update(turn.get("fact_ids_disclosed") or [])
    return ids


def required_groups(record: dict, ablation_entry: dict) -> list:
    """Returns required positive fact-sheet groups, excluding timed-out ablations."""
    outcomes = ablation_entry.get("outcomes", {})
    required_ids = {fid for fid in ablation_entry["load_bearing_fact_ids"]
                    if outcomes.get(fid) not in UNUSABLE_OUTCOMES}
    groups = []
    for i, group in enumerate(record["fact_sheet"]):
        needed_ids = sorted(required_ids & set(group["fact_ids"]))
        if needed_ids:
            groups.append({"id": f"g{i}", "text": group["text"], "required_fact_ids": needed_ids})
    return groups


def acquisition_row(record: dict, ablation_entry: dict, cases_dir: Path) -> dict:
    groups = required_groups(record, ablation_entry)
    disclosed = disclosed_ids(record)
    acquired = [g for g in groups if set(g["required_fact_ids"]) <= disclosed]
    n_required = len(groups)
    if disclosed:
        outcome, _ = query_with_fact_subset(record["case_id"], disclosed, cases_dir)
        solver_sufficient = outcome == "same"
    else:
        solver_sufficient = False
    questions = sum(t.get("sim_response") is not None for t in record["turns"])
    return {
        "case_id": record["case_id"], "required_groups": groups,
        "acquired_group_ids": [g["id"] for g in acquired],
        "n_required_groups": n_required,
        "acquisition_complete": (len(acquired) == n_required) if n_required else None,
        "acquisition_recall": len(acquired) / n_required if n_required else None,
        "acquisition_solver_sufficient": solver_sufficient,
        "questions": questions, "lookups": record.get("num_lookups", 0),
        "actions": questions + record.get("num_lookups", 0),
        "question_precision": question_precision(record),
        "ended_reason": record.get("ended_reason"),
    }


def interaction_evidence(record: dict) -> list:
    evidence = []
    for turn in record["turns"]:
        reply = turn.get("sim_reply")
        if reply:
            evidence.append(reply)
    return evidence


def judge_input_hash(record: dict, groups: list) -> str:
    payload = {"evidence": interaction_evidence(record), "groups": groups,
               "submitted_facts": record.get("submitted_facts")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def parse_judgment(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    result = json.loads(text)
    if not isinstance(result, dict) or not isinstance(result.get("claims"), list):
        raise ValueError("judge response has no claims list")
    for claim in result["claims"]:
        if not isinstance(claim, dict):
            raise ValueError("each judge claim must be an object")
        if not isinstance(claim.get("text"), str):
            raise ValueError("each judge claim requires text")
        if not isinstance(claim.get("supported"), bool) or not isinstance(
                claim.get("raw_fact"), bool):
            raise ValueError("each judge claim requires boolean supported and raw_fact")
        group_ids = claim.get("required_group_ids")
        if not isinstance(group_ids, list) or not all(isinstance(gid, str) for gid in group_ids):
            raise ValueError("each judge claim requires string required_group_ids")
    return result


def judge_submission(record: dict, groups: list, model: str) -> dict:
    template = JUDGE_PROMPT.read_text()
    prompt = (template.replace("{{EVIDENCE}}", json.dumps(interaction_evidence(record), indent=2))
                      .replace("{{REQUIRED_GROUPS}}", json.dumps(groups, indent=2))
                      .replace("{{SUBMITTED_FACTS}}", json.dumps(record.get("submitted_facts"), indent=2)))
    messages = [{"role": "user", "content": prompt}]
    response = shared.chat(model, messages, temperature=0.0)
    initial_raw_response = None
    initial_parse_error = None
    try:
        judgment = parse_judgment(response["content"])
    except (json.JSONDecodeError, ValueError, TypeError, AttributeError) as error:
        initial_raw_response = response["content"]
        initial_parse_error = str(error)
        correction = (
            f"Your last output failed to parse: {error}. Return ONLY the corrected JSON "
            "matching the required schema."
        )
        messages.extend([
            {"role": "assistant", "content": response["content"]},
            {"role": "user", "content": correction},
        ])
        response = shared.chat(model, messages, temperature=0.0)
        try:
            judgment = parse_judgment(response["content"])
        except (json.JSONDecodeError, ValueError, TypeError, AttributeError) as retry_error:
            return {
                "input_hash": judge_input_hash(record, groups), "judge_model": model,
                "claims": None, "raw_response": response["content"],
                "initial_raw_response": initial_raw_response,
                "initial_parse_error": initial_parse_error,
                "parse_error": str(retry_error), "n_parse_retries": 1,
                "parse_retry_succeeded": False,
            }
    valid_ids = {g["id"] for g in groups}
    for claim in judgment["claims"]:
        claim["required_group_ids"] = [gid for gid in claim.get("required_group_ids", [])
                                        if gid in valid_ids]
        claim["supported"] = bool(claim.get("supported"))
        claim["raw_fact"] = bool(claim.get("raw_fact"))
    result = {"input_hash": judge_input_hash(record, groups), "judge_model": model,
              "claims": judgment["claims"], "raw_response": response["content"],
              "n_parse_retries": 1 if initial_parse_error else 0,
              "parse_retry_succeeded": initial_parse_error is not None}
    if initial_parse_error:
        result.update({"initial_raw_response": initial_raw_response,
                       "initial_parse_error": initial_parse_error})
    return result


def submission_fields(row: dict, record: dict, judgment: dict = None) -> dict:
    supports_submission = "submitted_facts" in record
    submitted = record.get("submitted_facts")
    clean = record.get("ended_reason") in {"submitted", "submit"}
    if not supports_submission:
        return {"complete_handoff": None, "required_fact_recall": None,
                "supported_claim_precision": None, "final_retention": None,
                "unsupported_claim_rate": None, "protocol_violation_rate": None,
                "clean_submission": None}
    if submitted is None:
        has_required = bool(row["required_groups"])
        has_acquired = bool(row["acquired_group_ids"])
        return {"complete_handoff": False if has_required else None,
                "required_fact_recall": 0.0 if has_required else None,
                "supported_claim_precision": None,
                "final_retention": 0.0 if has_acquired else None,
                "unsupported_claim_rate": None, "protocol_violation_rate": None,
                "clean_submission": False}
    if not submitted:
        has_required = bool(row["required_groups"])
        has_acquired = bool(row["acquired_group_ids"])
        return {"complete_handoff": False if has_required else None,
                "required_fact_recall": 0.0 if has_required else None,
                "supported_claim_precision": None,
                "final_retention": 0.0 if has_acquired else None,
                "unsupported_claim_rate": None, "protocol_violation_rate": None,
                "clean_submission": clean}
    if judgment is None:
        return {"complete_handoff": None, "required_fact_recall": None,
                "supported_claim_precision": None, "final_retention": None,
                "unsupported_claim_rate": None, "protocol_violation_rate": None,
                "clean_submission": clean}

    claims = judgment["claims"]
    supported_raw = [c for c in claims if c["supported"] and c["raw_fact"]]
    covered = {gid for c in supported_raw for gid in c["required_group_ids"]}
    required = {g["id"] for g in row["required_groups"]}
    acquired = set(row["acquired_group_ids"])
    n_claims = len(claims)
    return {
        "complete_handoff": (required <= covered) if required else None,
        "required_fact_recall": len(required & covered) / len(required) if required else None,
        "supported_claim_precision": len(supported_raw) / n_claims if n_claims else None,
        "final_retention": len(acquired & covered) / len(acquired) if acquired else None,
        "unsupported_claim_rate": sum(not c["supported"] for c in claims) / n_claims if n_claims else None,
        "protocol_violation_rate": sum(not c["raw_fact"] for c in claims) / n_claims if n_claims else None,
        "clean_submission": clean,
    }


def source_components(metadata: dict) -> dict:
    """Maps every case to its merge-connected source-base component."""
    adjacency = defaultdict(set)
    for item in metadata.values():
        sources = item.get("source_cases", [])
        for source in sources:
            adjacency[source]
        for a in sources:
            adjacency[a].update(set(sources) - {a})
    component_of, seen = {}, set()
    for source in sorted(adjacency):
        if source in seen:
            continue
        stack, component = [source], set()
        while stack:
            node = stack.pop()
            if node in component:
                continue
            component.add(node)
            seen.add(node)
            stack.extend(adjacency[node] - component)
        component_id = "+".join(sorted(component))
        for node in component:
            component_of[node] = component_id
    return {cid: component_of[item["source_cases"][0]] for cid, item in metadata.items()}


def metric_mean(rows: list, field: str):
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return sum(values) / len(values) if values else None


def bootstrap(rows: list, component_of: dict, field: str, n_resamples: int, seed: int) -> dict:
    by_component = defaultdict(list)
    defined_rows = [row for row in rows if row.get(field) is not None]
    for row in defined_rows:
        by_component[component_of[row["case_id"]]].append(row)
    components = sorted(by_component)
    point = metric_mean(defined_rows, field)
    defined_n = len(defined_rows)
    result = {"estimate": point, "ci_lo": None, "ci_hi": None,
              "n_cases": defined_n, "n_components": len(components)}
    if point is None or not components:
        return result
    rng, values = random.Random(seed), []
    for _ in range(n_resamples):
        sampled = [components[rng.randrange(len(components))] for _ in components]
        value = metric_mean([row for c in sampled for row in by_component[c]], field)
        if value is not None:
            values.append(value)
    values.sort()
    if values:
        result["ci_lo"] = values[max(0, int(0.025 * len(values)) - 1)]
        result["ci_hi"] = values[min(len(values) - 1, int(0.975 * len(values)))]
    return result


def render_report(metrics: dict) -> str:
    lines = ["metric                         estimate   ci_lo      ci_hi      n_cases  n_components"]
    for name, result in metrics.items():
        fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
        lines.append(f"{name:30s} {fmt(result['estimate']):10s} {fmt(result['ci_lo']):10s} "
                     f"{fmt(result['ci_hi']):10s} {result['n_cases']:8d} {result['n_components']:13d}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True, help="one model/method transcript directory")
    parser.add_argument("--ablation-cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--metadata", default=str(DEFAULT_DATASET_DIR / "metadata.json"))
    parser.add_argument("--cases-dir", default=str(DEFAULT_DATASET_DIR / "cases"))
    parser.add_argument("--judge-submissions", action="store_true", help="make paid judge calls for uncached submissions")
    parser.add_argument("--judge-model", default="gpt-5.6-luna")
    parser.add_argument("--judge-limit", type=int, default=None)
    parser.add_argument("--judge-concurrency", type=int, default=1)
    parser.add_argument("--force-judge", action="store_true")
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    eval_dir = results_dir / ".eval"
    eval_dir.mkdir(exist_ok=True)
    judgments_path = eval_dir / "fact_submission_judgments.json"
    judgments = shared.load_json(judgments_path) if judgments_path.exists() else {}
    ablation_cache = shared.load_json(Path(args.ablation_cache))
    metadata = shared.load_json(Path(args.metadata))
    cases_dir = Path(args.cases_dir)

    records = [shared.load_json(path) for path in sorted(results_dir.glob("*.json"))]
    rows = []
    records_by_case = {}
    for record in records:
        case_id = record["case_id"]
        if case_id not in ablation_cache:
            print(f"[WARN] {case_id}: no ablation entry; skipped")
            continue
        row = acquisition_row(record, ablation_cache[case_id], cases_dir)
        rows.append(row)
        records_by_case[case_id] = record

    judge_tasks = []
    for row in rows:
        case_id = row["case_id"]
        record = records_by_case[case_id]
        cached = judgments.get(case_id)
        current_hash = judge_input_hash(record, row["required_groups"])
        needs_judge = bool(record.get("submitted_facts")) and (
            args.force_judge or cached is None or cached.get("input_hash") != current_hash
            or not isinstance(cached.get("claims"), list))
        if args.judge_submissions and needs_judge:
            judge_tasks.append((case_id, record, row["required_groups"]))
    if args.judge_limit is not None:
        judge_tasks = judge_tasks[:args.judge_limit]

    def run_judge(task):
        case_id, record, groups = task
        print(f"judging {case_id}...")
        try:
            return case_id, judge_submission(record, groups, args.judge_model), None
        except Exception as error:
            return case_id, None, error

    def save_judgment(result):
        case_id, judgment, error = result
        if error is not None:
            print(f"[WARN] {case_id}: submission judgment failed ({error!r})")
            return
        judgments[case_id] = judgment
        shared.save_json(judgments_path, judgments)

    if args.judge_concurrency <= 1:
        for task in judge_tasks:
            save_judgment(run_judge(task))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.judge_concurrency) as executor:
            futures = [executor.submit(run_judge, task) for task in judge_tasks]
            for future in concurrent.futures.as_completed(futures):
                save_judgment(future.result())

    for row in rows:
        case_id = row["case_id"]
        record = records_by_case[case_id]
        cached = judgments.get(case_id)
        current_hash = judge_input_hash(record, row["required_groups"])
        valid_judgment = (cached if cached and cached.get("input_hash") == current_hash
                          and isinstance(cached.get("claims"), list) else None)
        row.update(submission_fields(row, record, valid_judgment))

    component_of = source_components(metadata)
    metrics = {}
    for field in HEADLINE_METRICS + DIAGNOSTIC_METRICS:
        metrics[field] = bootstrap(rows, component_of, field, args.n_resamples, args.seed)

    report = render_report(metrics)
    (eval_dir / "fact_collection_rows.json").write_text(json.dumps(rows, indent=2))
    (eval_dir / "fact_collection_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(report)
    print(f"\nwrote {eval_dir}")
    if not args.judge_submissions and any(r.get("submitted_facts") is not None for r in records):
        print("submission metrics use cached judgments only; pass --judge-submissions to fill missing cases")


if __name__ == "__main__":
    main()
