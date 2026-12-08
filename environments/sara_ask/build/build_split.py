"""Base-case-disjoint train/test/test_subset split for SARA-Ask (merge-linked base cases stay together).

test_subset is the four base cases used for ablations, prompting ablations and pass@k; it is part of test.

Usage:
    python environments/sara_ask/build/build_split.py --dry-run
    python environments/sara_ask/build/build_split.py --dataset-dir data/sara_ask
"""
import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = REPO_ROOT / "data" / "sara_ask"
TEST_SUBSET_BASE_CASES = ["tax_case_29", "tax_case_65", "tax_case_67", "tax_case_70"]


def connected_components(metadata: dict) -> list:
    adj = defaultdict(set)
    base_ids = [cid for cid, m in metadata.items() if m["type"] == "base"]
    for b in base_ids:
        adj[b]
    for m in metadata.values():
        if m["type"] == "merge":
            a, b = m["source_cases"]
            adj[a].add(b)
            adj[b].add(a)

    seen, components = set(), []
    for node in base_ids:
        if node in seen:
            continue
        stack, comp = [node], set()
        while stack:
            n = stack.pop()
            if n in comp:
                continue
            comp.add(n)
            seen.add(n)
            stack.extend(adj[n] - comp)
        components.append(comp)
    return components


def component_case_counts(metadata: dict, components: list) -> list:
    node_to_comp = {n: i for i, c in enumerate(components) for n in c}
    counts = [0] * len(components)
    for m in metadata.values():
        counts[node_to_comp[m["source_cases"][0]]] += 1
    return counts


def choose_components(components: list, counts: list, target: int, exclude: set) -> set:
    """Components outside exclude whose case count best matches target; deterministic."""
    candidates = [i for i in range(len(components)) if i not in exclude]
    if not candidates:
        return set()

    best = None
    for r in range(1, len(candidates) + 1):
        for combo in itertools.combinations(candidates, r):
            total = sum(counts[i] for i in combo)
            key = (abs(total - target), len(combo), tuple(sorted(min(components[i]) for i in combo)))
            if best is None or key < best[0]:
                best = (key, combo)
    return set(best[1])


def build_split(metadata: dict, eval_fraction: float) -> dict:
    """Held-out components are chosen in two rounds of the same size (the second excluding the first) and
    pooled into test; the four TEST_SUBSET_BASE_CASES form test_subset and are also in test."""
    components = connected_components(metadata)
    counts = component_case_counts(metadata, components)
    total_cases = sum(counts)
    giant_idx = counts.index(max(counts))
    target = round(eval_fraction * total_cases)

    first = choose_components(components, counts, target, exclude={giant_idx})
    second = choose_components(components, counts, target, exclude={giant_idx} | first)

    test_base = set()
    for i in first | second:
        test_base |= components[i]
    subset_base = set(TEST_SUBSET_BASE_CASES)

    train_ids, test_ids, subset_ids = [], [], []
    for cid, m in metadata.items():
        base = m["source_cases"][0]
        if base in subset_base:
            subset_ids.append(cid)
            test_ids.append(cid)
        elif base in test_base:
            test_ids.append(cid)
        else:
            train_ids.append(cid)

    return {"train": sorted(train_ids), "test": sorted(test_ids), "test_subset": sorted(subset_ids)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR),
                         help="dataset to split - metadata.json in, split.json out (default: data/sara_ask)")
    parser.add_argument("--eval-fraction", type=float, default=0.10,
                         help="fraction of cases held out in each of the two selection rounds")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    dataset_dir = Path(args.dataset_dir)

    metadata = json.loads((dataset_dir / "metadata.json").read_text())
    split = build_split(metadata, args.eval_fraction)

    print(f"train: {len(split['train'])} cases  test: {len(split['test'])} cases  "
          f"test_subset: {len(split['test_subset'])} cases")

    if args.dry_run:
        print("[dry-run] not written")
        return

    out_path = dataset_dir / "split.json"
    out_path.write_text(json.dumps(split, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
