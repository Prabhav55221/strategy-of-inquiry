"""Builds the EviMed-Derm cases: answer among choices, exam-like patient facts moved to exam.

Usage:
    python environments/evimed_derm/build_cases.py
"""
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "data" / "evimed" / "data" / "derm_segmented.jsonl"
OPENERS_PATH = Path(__file__).resolve().parent / "openers.json"
OUT = REPO_ROOT / "data" / "evimed_derm" / "cases.json"
EXCLUDE = {"case_108", "case_145"}

EXAM_FACT = re.compile(r"^(the )?(physical )?exam(ination)? (reveal|demonstrat|was remarkable|is remarkable|note)|"
                       r"^on (physical )?exam|\bvitals\b|biops|histolog|histopath|\bKOH\b|potassium hydroxide|"
                       r"\bcultures?\b|wood.s lamp|dermoscop|laborator|\blabs?\b|serolog|x-ray|ultrasound|\bCT\b|"
                       r"\bMRI\b|blood test|genetic test", re.I)
OPENERS = json.loads(OPENERS_PATH.read_text())


def clean(fact: str) -> str:
    return re.sub(r"^\s*\d+\.\s*", "", fact).strip()


def opener(row: dict) -> tuple:
    entry = OPENERS[row["case_id"]]
    return entry["opener"], entry["seeds"]


def build(row: dict) -> dict:
    facts = [clean(f) for f in row["atomic_facts"]["patient_facts"]]
    exam_texts = [f for f in facts if EXAM_FACT.search(f)] + [clean(f) for f in row["atomic_facts"]["exam_facts"]]
    patient = [{"id": f"p{i}", "text": f} for i, f in enumerate([f for f in facts if not EXAM_FACT.search(f)], 1)]
    exam = [{"id": f"e{i}", "text": f} for i, f in enumerate(exam_texts, 1)]
    text, seeds = opener(row)
    return {
        "case_id": f"derm_{row['case_id']}",
        "source": row["dataset"],
        "opener_text": text,
        "seed_fact_ids": seeds,
        "patient_facts": patient,
        "exam_facts": exam,
        "choices": [row[f"choice_{i}"] for i in range(1, 5)],
        "answer": row["answer"],
    }


def main():
    rows = [json.loads(line) for line in SOURCE.open()]
    cases = [build(r) for r in rows if r["case_id"] not in EXCLUDE
             and r["answer"] in [r[f"choice_{i}"] for i in range(1, 5)]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cases, indent=1, ensure_ascii=False))
    for c in cases:
        print(f"{c['case_id']:14} {c['seed_fact_ids']}  {c['opener_text']}")
    print(f"wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    main()
