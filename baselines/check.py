"""Health check of literature-baseline runs: end reasons, parse misses, MediQ confidence, UA-Multi gating, Doctor-R1 format.

    python baselines/check.py results/baselines
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/baselines")
    for run in sorted({p.parent for p in root.rglob("*.json") if ".eval" not in p.parts}):
        records = [json.loads(p.read_text()) for p in sorted(run.glob("*.json"))]
        records = [r for r in records if "method" in r]
        if not records:
            continue
        traces = [x for r in records for t in r["turns"] for x in t.get("method_trace") or []]
        modules = Counter(x["module"] for x in traces)
        line = [f"n={len(records)}", "ended=" + str(dict(Counter(r["ended_reason"] for r in records))),
                f"Q/L={statistics.mean(r['num_questions'] for r in records):.1f}/"
                f"{statistics.mean(r['num_lookups'] for r in records):.1f}",
                f"parse_miss={sum(bool(x.get('parse_miss')) for x in traces)}",
                f"not_stop={sum(x.get('finish_reason') not in (None, 'stop') for x in traces)}"]
        conf = [x for x in traces if x["module"] == "abstain_decision"]
        if conf:
            line.append(f"mediq_conf={statistics.mean(x['confidence'] for x in conf):.2f} "
                        f"unparsed_likert={sum(s == 0 for x in conf for s in x['scores'])}")
        verdicts = [x for x in traces if x["module"] == "intent_verdict"]
        if verdicts:
            line.append(f"intent={len(verdicts)} flagged={sum(x['needs_clarification'] for x in verdicts)} "
                        f"not_a_question={sum(bool(x.get('not_a_question')) for x in traces)}")
        if records[0]["method"] == "doctor_r1":
            line.append(f"answer_tags={sum('<answer>' in (x['content'] or '') for x in traces)}/{len(traces)}")
        asks = [t.get("value") or t.get("visible_to_sim") or "" for r in records for t in r["turns"]
                if t.get("kind") == "ASK" or t.get("visible_to_sim")]
        if asks:
            line.append(f"ask_len_max={max(len(a) for a in asks)}")
        print(f"{run.relative_to(root)}: " + "  ".join(line) + f"  calls={dict(modules)}")


if __name__ == "__main__":
    main()
