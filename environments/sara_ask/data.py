"""Loads and parses SARA v3 tax cases into fact lines and English fact sheets."""

import random
import re
from pathlib import Path

SARA_DIR = Path(__file__).resolve().parents[2] / "data" / "sara_v3"
CASES_DIR = SARA_DIR / "cases"

DROPPED_TIMEOUTS = {"tax_case_83", "tax_case_91"}
NUM_CASES = 50
SEED = 42

NAME_POOL = [
    "Carol", "Dave", "Erin", "Frank", "Grace", "Henry", "Ivy", "Jack", "Karen", "Leo",
    "Mia", "Nathan", "Olivia", "Peter", "Quinn", "Rachel", "Sam", "Tina", "Uma", "Victor",
    "Wendy", "Xander", "Yara", "Zane", "Amy", "Ben", "Cara", "Derek", "Ella", "Felix",
]


def pick_names(rng: random.Random, n: int, exclude=frozenset()) -> list:
    """n distinct names from NAME_POOL, none in exclude."""
    available = [name for name in NAME_POOL if name not in exclude]
    assert len(available) >= n, f"name pool exhausted: need {n}, have {len(available)} after excluding {exclude}"
    return rng.sample(available, n)


SECTION_RE = re.compile(r"^% (Text|Question|Facts|Test)\s*$")
FACT_HEAD_RE = re.compile(r"^([a-zA-Z_]\w*)\((.*)\)\.$")
SPAN_RE = re.compile(r"^span\((.*)\)$")


def split_sections(content: str) -> dict:
    sections = {"Text": [], "Question": [], "Facts": [], "Test": []}
    current = None
    for line in content.split("\n"):
        m = SECTION_RE.match(line)
        if m:
            current = m.group(1)
            continue
        if current is not None:
            sections[current].append(line)
    return sections


def clean_comment_block(lines: list) -> str:
    return " ".join(l[2:].strip() if l.startswith("% ") else l.strip() for l in lines if l.strip()).strip()


def is_simple_facts_section(lines: list) -> bool:
    """True iff every non-directive line is a complete one-line clause ending in '.'."""
    for l in lines:
        l = l.strip()
        if not l or l.startswith(":-"):
            continue
        if not l.endswith("."):
            return False
    return True


def parse_fact_lines(lines: list) -> list:
    facts = []
    for l in lines:
        l = l.strip()
        if l and not l.startswith(":-"):
            facts.append(l)
    return facts


def split_top_level_args(s: str) -> list:
    """Split a Prolog argument list on top-level commas, respecting nesting/quotes."""
    args, depth, cur, in_str = [], 0, "", False
    for ch in s:
        if ch == '"':
            in_str = not in_str
            cur += ch
            continue
        if in_str:
            cur += ch
            continue
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            args.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        args.append(cur.strip())
    return args


def parse_fact_line(line: str):
    m = FACT_HEAD_RE.match(line.strip())
    if not m:
        return None
    pred, arglist = m.groups()
    return pred, split_top_level_args(arglist)


def span_value(arg: str):
    """span("Alice",55,59) -> "Alice"; span(20170101,102,105) -> 20170101 (int)."""
    m = SPAN_RE.match(arg.strip())
    if not m:
        return arg
    val = split_top_level_args(m.group(1))[0]
    if val.startswith('"') and val.endswith('"'):
        return val[1:-1]
    try:
        return int(val)
    except ValueError:
        return val


def maybe_fmt_date(v):
    s = str(v)
    if isinstance(v, int) and len(s) == 8:
        return f"{s[4:6]}/{s[6:8]}/{s[0:4]}"
    return v


ROLE_PREDS = {"agent_", "patient_", "start_", "end_", "amount_", "purpose_", "location_",
              "reason_", "means_", "beneficiary_", "citizenship_", "country_", "type_"}

EVENT_TYPE_PHRASE = {
    "marriage_": "the marriage", "residence_": "the residence", "income_": "the income",
    "death_": "the death", "birth_": "the birth", "payment_": "a payment", "service_": "service",
    "joint_return_": "the joint return", "deduction_": "the deduction", "plan_": "the plan",
    "beneficiary_": "the beneficiary", "retirement_": "retirement", "disability_": "the disability",
    "blindness_": "blindness", "citizenship_": "citizenship",
    "nonresident_alien_": "nonresident alien status", "incarceration_": "the incarceration",
    "enrollment_": "the enrollment", "attending_classes_": "attending classes",
    "legal_separation_": "the legal separation", "termination_": "the termination",
    "migration_": "the migration", "medical_patient_": "being a medical patient",
    "hospital_": "a hospital", "international_organization_": "an international organization",
    "business_": "a business", "business_trust_": "a business trust",
    "american_employer_": "an American employer", "medical_institution_": "a medical institution",
    "penal_institution_": "a penal institution", "educational_institution_": "a school",
    "nurses_training_school_": "a nurses' training school",
    "son_": "the son", "daughter_": "the daughter", "father_": "the father", "mother_": "the mother",
    "brother_": "the brother", "sister_": "the sister",
}

IMPERSONAL_ENTITY_TYPES = {
    "hospital_", "international_organization_", "business_", "business_trust_",
    "american_employer_", "medical_institution_", "penal_institution_",
    "educational_institution_", "nurses_training_school_",
}


def event_key_types(fact_lines: list) -> dict:
    """Event key text -> event type."""
    types = {}
    for line in fact_lines:
        parsed = parse_fact_line(line)
        if parsed is None:
            continue
        pred, args = parsed
        if pred not in ROLE_PREDS and len(args) == 1:
            types[span_value(args[0])] = pred
    return types


EVENT_PHRASE = {
    "marriage_": "{agent} got married", "residence_": "{agent} lived at {patient}",
    "income_": "{agent} had income", "death_": "{agent} passed away", "birth_": "{agent} was born",
    "payment_": "{agent} made a payment to {patient}", "service_": "{agent} performed services for {patient}",
    "son_": "{agent} is the son of {patient}", "daughter_": "{agent} is the daughter of {patient}",
    "father_": "{agent} is the father of {patient}", "mother_": "{agent} is the mother of {patient}",
    "brother_": "{agent} is the brother of {patient}", "sister_": "{agent} is the sister of {patient}",
    "joint_return_": "{agent} filed a joint return", "deduction_": "{agent} took a deduction",
    "plan_": "{agent} has a plan", "beneficiary_": "{agent} is a beneficiary",
    "retirement_": "{agent} retired", "disability_": "{agent} has a disability",
    "blindness_": "{agent} is blind", "citizenship_": "{agent} has citizenship",
    "nonresident_alien_": "{agent} is a nonresident alien", "incarceration_": "{agent} was incarcerated",
    "enrollment_": "{agent} was enrolled", "attending_classes_": "{agent} attended classes",
    "legal_separation_": "{agent} was legally separated", "termination_": "{agent} was terminated",
    "migration_": "{agent} migrated", "medical_patient_": "{agent} was a medical patient",
    "hospital_": "{agent} was hospitalized", "penal_institution_": "a penal institution was involved",
    "educational_institution_": "{agent} attended an educational institution",
}


def render_fact_sheet(fact_lines: list) -> list:
    """One English sentence per event, tagged with its fact_ids ("f{i}" by position, as in ablation.py)."""
    key_types = event_key_types(fact_lines)

    def resolve(v):
        return EVENT_TYPE_PHRASE.get(key_types.get(v), str(v))

    events, unmatched = {}, []
    for i, line in enumerate(fact_lines):
        fact_id = f"f{i}"
        parsed = parse_fact_line(line)
        if parsed is None:
            unmatched.append((fact_id, line))
            continue
        pred, args = parsed
        if pred not in ROLE_PREDS and len(args) == 1:
            key = args[0]
            events.setdefault(key, {"type": None, "fact_ids": [], "roles": {}})
            events[key]["type"] = pred
            events[key]["fact_ids"].append(fact_id)
        elif pred in ROLE_PREDS and len(args) == 2:
            key = args[0]
            events.setdefault(key, {"type": None, "fact_ids": [], "roles": {}})
            events[key]["fact_ids"].append(fact_id)
            events[key]["roles"].setdefault(pred, []).append(span_value(args[1]))
        else:
            unmatched.append((fact_id, line))

    sheet = []
    for key, ev in events.items():
        roles = ev["roles"]
        etype = ev["type"]
        own_key_text = span_value(key)
        raw_agents = [str(v) for v in roles.get("agent_", [])]
        self_referential = bool(raw_agents) and all(v == own_key_text for v in raw_agents)

        agent = " and ".join(resolve(v) for v in roles.get("agent_", [])) or None
        patient = " and ".join(resolve(v) for v in roles.get("patient_", [])) or None
        start, end = roles.get("start_", [None])[0], roles.get("end_", [None])[0]
        amount = roles.get("amount_", [None])[0]
        purpose = roles.get("purpose_", [None])[0]
        purpose = resolve(purpose) if purpose is not None else None

        if self_referential and etype in IMPERSONAL_ENTITY_TYPES:
            base = f"There was {EVENT_TYPE_PHRASE[etype]}"
        elif etype and etype in EVENT_PHRASE:
            template = EVENT_PHRASE[etype]
            if "{patient}" in template and patient is None:
                template = re.split(r"\s+(?:to|with|of|for)\s+\{patient\}", template)[0]
            base = template.format(agent=agent or "someone", patient=patient or "")
        elif etype:
            base = f"{agent or 'someone'} {etype.rstrip('_').replace('_', ' ')}"
            if patient:
                base += f" (involving {patient})"
        else:
            base = f"{agent or 'someone'} {'and ' + patient if patient else ''}".strip()

        is_household_maintenance_placeholder = (
            etype == "payment_" and amount == 1 and purpose in ("house", "home"))

        extras = []
        if amount is not None and not is_household_maintenance_placeholder:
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
        sheet.append({"fact_ids": ev["fact_ids"], "text": sentence})

    for fact_id, line in unmatched:
        sheet.append({"fact_ids": [fact_id], "text": f"[unrendered] {line}"})

    return sheet


def load_case(case_id: str, cases_dir: Path = CASES_DIR) -> dict:
    content = (cases_dir / f"{case_id}.pl").read_text()
    sections = split_sections(content)
    question = clean_comment_block(sections["Question"])
    amounts = re.findall(r"\$([\d,]+)", question)
    gold_amount = int(amounts[-1].replace(",", "")) if amounts else None

    question_for_agent = re.sub(r"\$[\d,]+\s*$", "", question).strip()

    fact_lines = parse_fact_lines(sections["Facts"])
    fact_sheet = render_fact_sheet(fact_lines)

    return {
        "case_id": case_id,
        "question": question,
        "question_for_agent": question_for_agent,
        "gold_amount": gold_amount,
        "fact_lines": fact_lines,
        "fact_sheet": fact_sheet,
    }


def select_case_ids(n=NUM_CASES, seed: int = SEED) -> list:
    """Sorted sample of n eligible train cases; n=None returns all 66."""
    train_ids = set((SARA_DIR / "splits" / "train").read_text().split())
    candidates = []
    for path in sorted(CASES_DIR.glob("tax_case_*.pl"), key=lambda p: int(re.search(r"\d+", p.stem).group())):
        case_id = path.stem
        if case_id in DROPPED_TIMEOUTS or case_id not in train_ids:
            continue
        sections = split_sections(path.read_text())
        if is_simple_facts_section(sections["Facts"]):
            candidates.append(case_id)
    if n is None:
        return sorted(candidates)
    assert len(candidates) >= n, f"only {len(candidates)} usable simple train cases, need {n}"
    return sorted(random.Random(seed).sample(candidates, n))


def load_pilot_cases(n=NUM_CASES, seed: int = SEED) -> list:
    return [load_case(cid) for cid in select_case_ids(n, seed)]


def load_cases_from_dir(cases_dir: Path) -> list:
    """Loads every *.pl case in cases_dir without eligibility filtering."""
    case_ids = sorted(p.stem for p in cases_dir.glob("*.pl"))
    return [load_case(cid, cases_dir) for cid in case_ids]


if __name__ == "__main__":
    cases = load_pilot_cases()
    print(f"loaded {len(cases)} cases")
    print(f"n_facts per case: min={min(len(c['fact_lines']) for c in cases)}, "
          f"max={max(len(c['fact_lines']) for c in cases)}")
    c = cases[0]
    print(f"\n=== example: {c['case_id']} ===")
    print(f"question: {c['question']}")
    print(f"gold_amount: {c['gold_amount']}")
    for entry in c["fact_sheet"]:
        print(f"  {entry['fact_ids']}: {entry['text']}")
