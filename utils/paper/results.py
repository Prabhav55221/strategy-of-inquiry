"""Paper results from results/: SARA-Ask main and prompting results, generalization, prior methods and dataset
statistics. Prints each table and writes it as Markdown to results/tables/. Values are means with a 95% bootstrap
confidence interval over cases.

    python utils/paper/results.py
"""
import json
import random
import re
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results"
DATA = REPO_ROOT / "data"
TEST = RESULTS / "sara_ask" / "test"
SUBSET = RESULTS / "sara_ask" / "test_subset"
BASELINES = RESULTS / "baselines"
DERM = RESULTS / "evimed_derm"
AMBIG = RESULTS / "ambig_swe"
DERM_CASES = DATA / "evimed_derm" / "cases.json"
AMBIG_CASES = DATA / "ambig_swe" / "cases.json"
OUT_DIR = RESULTS / "tables"
EXPECTED = {TEST: 523, SUBSET: 106, BASELINES / "sara_ask" / "test": 523}
N_BOOT = 2000
METRICS = {"efr": "acquisition_recall", "fr": "required_fact_recall", "ss": "acquisition_solver_sufficient"}

MODEL_DIRS = {"Qwen3-8B": "qwen3-8b", "Qwen3-32B": "qwen3-32b", "GPT-5.6-Luna": "gpt-5.6-luna",
              "K2-Horizon-7B": "k2-horizon-7b", "Gemma4-12B": "gemma4-12b"}
PROMPTED = {"Naive": "naive", "Naive+JSON": "naive_json", "SOI-Prompt": "soi_prompt"}
PROMPT_TABLE_MODELS = ["Qwen3-8B", "Qwen3-32B", "GPT-5.6-Luna"]
PROMPT_ABLATIONS = [("-Licensing", "soi_prompt_no_licensing"), ("-Answerhood", "soi_prompt_no_answerhood"),
                    ("-Closure", "soi_prompt_no_closure")]
TRAINED = {
    "SOI-SFT": ("soi", {"Qwen3-8B": "qwen3-8b-soi-sft", "K2-Horizon-7B": "k2-horizon-7b-soi-sft",
                        "Gemma4-12B": "gemma4-12b-soi-sft"}),
    "SOI": ("soi", {"Qwen3-8B": "qwen3-8b-soi", "K2-Horizon-7B": "k2-horizon-7b-soi"}),
    "Naive+JSON (SFT)": ("naive_json_trained", {"Qwen3-8B": "qwen3-8b-naive-json-sft"}),
    "Naive+JSON (GRPO)": ("naive_json_trained", {"Qwen3-8B": "qwen3-8b-naive-json-grpo"}),
}
MAIN_MODELS = {"Qwen3-8B": ["Naive", "Naive+JSON", "SOI-Prompt", "Naive+JSON (SFT)", "Naive+JSON (GRPO)", "SOI-SFT", "SOI"],
               "K2-Horizon-7B": ["Naive", "Naive+JSON", "SOI-Prompt", "SOI-SFT", "SOI"],
               "Gemma4-12B": ["Naive", "Naive+JSON", "SOI-Prompt", "SOI-SFT"],
               "GPT-5.6-Luna": ["Naive", "SOI-Prompt"]}
GENERALIZATION_RUNS = {
    "Qwen3-8B": {"Naive": "qwen3-8b/naive", "SOI-SFT": "qwen3-8b-soi-sft/soi", "SOI": "qwen3-8b-soi/soi"},
    "K2-Horizon-7B": {"Naive": "k2-horizon-7b/naive", "SOI-SFT": "k2-horizon-7b-soi-sft/soi", "SOI": "k2-horizon-7b-soi/soi"},
    "GPT-5.6-Luna": {"Naive": "gpt-5.6-luna/naive", "SOI-Prompt": "gpt-5.6-luna/soi_prompt"},
    "GPT-6-Luna": {"Naive": "gpt-6-luna/naive", "SOI-Prompt": "gpt-6-luna/soi_prompt"},
}
PRIOR_METHODS = [("ProCoT", "qwen3-8b-lit", "procot"), ("MediQ", "qwen3-8b-lit", "mediq"),
                 ("UA-Multi", "qwen3-8b-lit", "ua_multi"), ("Doctor-R1", "doctor-r1", "doctor_r1")]


def run_dirs(split_dir, model_dir, method):
    """Result dirs of one run: its sample_<i> dirs, or the method dir itself for a single sample."""
    base = split_dir / model_dir / method
    samples = sorted(d for d in base.glob("sample_*") if (d / ".eval" / "fact_collection_rows.json").exists())
    if samples:
        return samples
    return [base] if (base / ".eval" / "fact_collection_rows.json").exists() else []


def load(split_dir, dirs):
    """Result dirs (one per sample) of one run -> {case_id: {metric: mean over samples}}, or None if incomplete."""
    if not dirs:
        return None
    per_case = {}
    for d in dirs:
        for r in json.loads((Path(d) / ".eval" / "fact_collection_rows.json").read_text()):
            per_case.setdefault(r["case_id"], []).append(r)
    if len(per_case) < 0.97 * EXPECTED[split_dir]:
        print(f"  [incomplete] {dirs[0]}: {len(per_case)}/{EXPECTED[split_dir]} cases")
        return None
    cases = {}
    for key, rows in per_case.items():
        vals = {"q": statistics.mean(r["questions"] for r in rows), "lk": statistics.mean(r["lookups"] for r in rows)}
        for m, field in METRICS.items():
            xs = [100 * float(r[field]) for r in rows if r[field] is not None]
            vals[m] = statistics.mean(xs) if xs else None
        cases[key] = vals
    return cases


def boot_stats(cases, metrics):
    """Means of q and lk, and mean with 95% bootstrap half-width for each metric."""
    if not cases:
        return None
    s = {"q": statistics.mean(c["q"] for c in cases), "lk": statistics.mean(c["lk"] for c in cases)}
    rng = random.Random(0)
    for m in metrics:
        xs = [c[m] for c in cases if c[m] is not None]
        boots = sorted(statistics.mean(rng.choices(xs, k=len(xs))) for _ in range(N_BOOT))
        s[m] = statistics.mean(xs)
        s[m + "_ci"] = (boots[int(0.975 * N_BOOT)] - boots[int(0.025 * N_BOOT)]) / 2
    return s


def summarize(cases):
    return None if cases is None else boot_stats(list(cases.values()), METRICS)


def derm_cases(run_dir):
    """{case_id: {q, lk, efr (disclosed), fr (submitted and disclosed)}} from EviMed-Derm transcripts."""
    cases = {c["case_id"]: c for c in json.loads(DERM_CASES.read_text())}
    out = {}
    for path in sorted(run_dir.glob("*.json")):
        r, c = json.loads(path.read_text()), cases[path.stem]
        targets = {f["id"] for f in c["patient_facts"] + c["exam_facts"]} - set(c["seed_fact_ids"])
        d = targets & set(r["disclosed_ids"])
        out[path.stem] = {"q": r["num_questions"], "lk": r["num_lookups"], "efr": 100 * len(d) / len(targets),
                          "fr": 100 * len(d & set(r["submitted_ids"])) / len(targets)}
    return out


def ambig_cases(run_dir):
    """{case_id: {q, lk, efr (disclosed), fr (submitted and disclosed)}} from Ambig-SWE transcripts."""
    cases = {c["instance_id"]: c for c in json.loads(AMBIG_CASES.read_text())}
    out = {}
    for path in sorted(run_dir.glob("*.json")):
        r, c = json.loads(path.read_text()), cases[path.stem]
        facts = {f["id"] for f in c["user_facts"] + c["code_facts"]}
        d = facts & set(r["disclosed_ids"])
        out[path.stem] = {"q": r["num_questions"], "lk": r["num_lookups"], "efr": 100 * len(d) / len(facts),
                          "fr": 100 * len(d & set(r["submitted_ids"])) / len(facts)}
    return out


def value(s, m):
    return "-" if s is None else f"{s[m]:.1f} ± {s[m + '_ci']:.1f}"


def actions(s):
    return "-" if s is None else f"{s['q'] + s['lk']:.1f} ({s['q']:.1f}/{s['lk']:.1f})"


def markdown(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


def dataset_stats():
    sara = DATA / "sara_ask"
    split = json.loads((sara / "split.json").read_text())
    metadata = json.loads((sara / "metadata.json").read_text())
    essential = json.loads((sara / "essential_facts.json").read_text())

    def n_facts(case_id):
        text = (sara / "cases" / f"{case_id}.pl").read_text()
        facts = re.search(r"^% Facts\s*$(.*?)(?=^% (?:Text|Question|Test)\s*$|\Z)", text, re.S | re.M).group(1)
        return sum(1 for line in facts.splitlines() if line.strip() and not line.strip().startswith(":-"))

    cols = {}
    for name in ("train", "test"):
        ids = split[name]
        cols[name] = [str(len(ids)), str(len({metadata[c]["source_cases"][0] for c in ids})),
                      f"{statistics.mean(n_facts(c) for c in ids):.1f}",
                      f"{statistics.mean(len(essential[c]['load_bearing_fact_ids']) for c in ids):.1f}"]
    labels = ["Cases", "Base scenarios", "Facts per case (avg)", "Essential facts per case (avg)"]
    return markdown(["", "Train", "Test"], [[l, a, b] for l, a, b in zip(labels, cols["train"], cols["test"])])


def main_results():
    """Full test set (523). Prompted: one sample. Trained: per-case mean of 4 samples at temperature 0.7."""
    rows = []
    for model, order in MAIN_MODELS.items():
        for n in order:
            if n in PROMPTED:
                cases = load(TEST, run_dirs(TEST, MODEL_DIRS[model], PROMPTED[n]))
            else:
                method, runs = TRAINED[n]
                cases = load(TEST, run_dirs(TEST, runs[model], method)) if model in runs else None
            s = summarize(cases)
            rows.append([model, n, actions(s)] + [value(s, m) for m in METRICS])
    return markdown(["Model", "Method", "Actions (Q/L)", "Disclosed Recall", "Submitted Recall", "Suf"], rows)


def prompting_results():
    """Test subset (106); one sample at each model's recommended sampling."""
    rows = []
    for model in PROMPT_TABLE_MODELS:
        methods = [("Naive", "naive"), ("SOI-Prompt", "soi_prompt")]
        if model != "GPT-5.6-Luna":
            methods += PROMPT_ABLATIONS
        for n, d in methods:
            s = summarize(load(SUBSET, run_dirs(SUBSET, MODEL_DIRS[model], d)))
            rows.append([model, n, actions(s)] + [value(s, m) for m in METRICS])
    return markdown(["Model", "Method", "Actions (Q/L)", "Disclosed Recall", "Submitted Recall", "Suf"], rows)


def generalization():
    """EviMed-Derm and Ambig-SWE, on the cases every run of that environment completed."""
    span = ["efr", "fr"]
    rows, n = [], {}
    tables = {}
    for env, root, reader in (("derm", DERM, derm_cases), ("ambig", AMBIG, ambig_cases)):
        runs = {(model, m): reader(root / d) for model, methods in GENERALIZATION_RUNS.items() for m, d in methods.items()}
        runs = {k: v for k, v in runs.items() if v}
        common = sorted(set.intersection(*(set(v) for v in runs.values()))) if runs else []
        n[env] = len(common)
        tables[env] = {k: boot_stats([v[c] for c in common], span) for k, v in runs.items()}
    for model, methods in GENERALIZATION_RUNS.items():
        for m in methods:
            d, a = tables["derm"].get((model, m)), tables["ambig"].get((model, m))
            rows.append([model, m, actions(d), value(d, "efr"), value(d, "fr"), actions(a), value(a, "efr"), value(a, "fr")])
    head = ["Model", "Method", f"Derm actions (n={n['derm']})", "Derm disclosed", "Derm submitted",
            f"Ambig actions (n={n['ambig']})", "Ambig disclosed", "Ambig submitted"]
    return markdown(head, rows)


def prior_methods():
    """Methods from prior work against SOI, all on Qwen3-8B. Each run is scored on the cases it completed."""
    span = ["efr", "fr"]
    sara_split = BASELINES / "sara_ask" / "test"
    entries = [(name, run_dirs(sara_split, agent, method), sara_split, BASELINES / "evimed_derm" / agent / method,
                BASELINES / "ambig_swe" / agent / method) for name, agent, method in PRIOR_METHODS]
    method, runs = TRAINED["SOI"]
    soi = GENERALIZATION_RUNS["Qwen3-8B"]["SOI"]
    entries.append(("SOI", run_dirs(TEST, runs["Qwen3-8B"], method), TEST, DERM / soi, AMBIG / soi))
    rows = []
    for name, sara_dirs, split, derm_dir, ambig_dir in entries:
        s = summarize(load(split, sara_dirs))
        d = boot_stats(list(derm_cases(derm_dir).values()), span) if derm_dir.is_dir() else None
        a = boot_stats(list(ambig_cases(ambig_dir).values()), span) if ambig_dir.is_dir() else None
        rows.append([name] + [value(s, m) for m in METRICS] + [value(d, "efr"), value(d, "fr"), value(a, "efr"), value(a, "fr")])
    return markdown(["Method", "SARA-Ask DR", "SARA-Ask SR", "SARA-Ask Suf", "Derm DR", "Derm SR", "Ambig DR", "Ambig SR"], rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in [("dataset_stats", dataset_stats), ("main_results", main_results),
                        ("prompting_results", prompting_results), ("generalization", generalization),
                        ("prior_methods", prior_methods)]:
        try:
            table = build()
        except FileNotFoundError as error:
            print(f"skip {name}: {error}")
            continue
        (OUT_DIR / f"{name}.md").write_text(table + "\n")
        print(f"\n## {name}\n\n{table}")
    print(f"\nwrote {OUT_DIR}")


if __name__ == "__main__":
    main()
