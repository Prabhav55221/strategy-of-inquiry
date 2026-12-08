"""Which cases are eligible for demonstration generation."""
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SARA_ASK_DIR = REPO_ROOT / "environments" / "sara_ask"
if str(SARA_ASK_DIR) not in sys.path:
    sys.path.insert(0, str(SARA_ASK_DIR))

from ablation import query_with_fact_subset
from data import load_case, parse_fact_line, span_value, event_key_types

POOL_CACHE_PATH = REPO_ROOT / "data" / "demonstrations" / "case_pool.json"
PLACEHOLDER_RE = re.compile(r"\bsomeone\b", re.IGNORECASE)
DISSOLUTION_TYPES = {"death_", "legal_separation_"}


def well_rendered(fact_sheet: list) -> bool:
    for entry in fact_sheet:
        if entry["text"].startswith("[unrendered]") or PLACEHOLDER_RE.search(entry["text"]):
            return False
    return True


def _event_roles(fact_lines: list, pred_types: set) -> dict:
    """event key -> {type, agents, start}, for the given predicate types only."""
    key_types = event_key_types(fact_lines)
    keys = {k for k, t in key_types.items() if t in pred_types}
    events = {k: {"type": key_types[k], "agents": [], "start": None} for k in keys}
    for line in fact_lines:
        parsed = parse_fact_line(line)
        if parsed is None:
            continue
        pred, args = parsed
        if len(args) != 2:
            continue
        key = span_value(args[0])
        if key not in events:
            continue
        if pred == "agent_":
            events[key]["agents"].append(span_value(args[1]))
        elif pred == "start_":
            events[key]["start"] = span_value(args[1])
    return events


def no_unresolved_remarriage(fact_lines: list) -> bool:
    """False if a person remarries with no death/separation of either earlier spouse in between."""
    events = _event_roles(fact_lines, {"marriage_"} | DISSOLUTION_TYPES)
    marriages = [e for e in events.values() if e["type"] == "marriage_" and e["start"] is not None]
    dissolutions = [e for e in events.values() if e["type"] in DISSOLUTION_TYPES and e["start"] is not None]

    by_person = {}
    for m in marriages:
        agents = set(m["agents"])
        for a in agents:
            by_person.setdefault(a, []).append((m["start"], agents - {a}))

    for person, entries in by_person.items():
        entries.sort(key=lambda e: e[0])
        for i in range(len(entries) - 1):
            start_i, spouse_i = entries[i]
            start_next, _ = entries[i + 1]
            relevant = {person} | spouse_i
            resolved = any(set(d["agents"]) & relevant and start_i < d["start"] < start_next
                           for d in dissolutions)
            if not resolved:
                return False
    return True


def prolog_matches_gold(case_id: str, cases_dir: Path) -> bool:
    case = load_case(case_id, cases_dir)
    all_ids = {fid for e in case["fact_sheet"] for fid in e["fact_ids"]}
    outcome, gold = query_with_fact_subset(case_id, all_ids, cases_dir)
    return outcome == "same" and gold == case["gold_amount"]


def load_bearing_count(case_id: str, essential_facts: dict) -> int:
    return len(essential_facts.get(case_id, {}).get("load_bearing_fact_ids", []))


def eligible_base(cid: str, metadata: dict, essential_facts: dict, train_ids: set) -> bool:
    m = metadata.get(cid, {})
    return cid in train_ids and m.get("seeded") and "opener_text" in m and cid in essential_facts


def build(metadata: dict, essential_facts: dict, split: dict, cases_dir: Path) -> dict:
    """tier1 = train tax_cases; tier2 = train composed cases passing quality checks, capped at tier1's max load-bearing count."""
    train_ids = set(split["train"])
    tier1 = sorted(cid for cid in metadata if cid.startswith("tax_case_")
                    and eligible_base(cid, metadata, essential_facts, train_ids))
    max_lb = max((load_bearing_count(cid, essential_facts) for cid in tier1), default=0)

    tier2 = []
    for cid in metadata:
        if cid.startswith("tax_case_") or not eligible_base(cid, metadata, essential_facts, train_ids):
            continue
        if load_bearing_count(cid, essential_facts) > max_lb:
            continue
        case = load_case(cid, cases_dir)
        if not well_rendered(case["fact_sheet"]):
            continue
        if not no_unresolved_remarriage(case["fact_lines"]):
            continue
        if not prolog_matches_gold(cid, cases_dir):
            continue
        tier2.append(cid)

    return {"tier1": tier1, "tier2": sorted(tier2), "max_load_bearing": max_lb}


def get(metadata: dict, essential_facts: dict, split: dict, cases_dir: Path, rebuild: bool = False) -> dict:
    if not rebuild and POOL_CACHE_PATH.exists():
        return json.loads(POOL_CACHE_PATH.read_text())
    pool = build(metadata, essential_facts, split, cases_dir)
    POOL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    POOL_CACHE_PATH.write_text(json.dumps(pool, indent=2))
    return pool
