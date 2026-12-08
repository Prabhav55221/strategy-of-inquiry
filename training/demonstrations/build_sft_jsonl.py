"""Accepted demonstrations -> loss-masked SFT rows (JSONL) for the scoreboard format and its field ablations.

sft_heldout.jsonl is a slice of train base cases for loss monitoring, not the evaluation split.

Usage:
    python training/demonstrations/build_sft_jsonl.py --dry-run
    python training/demonstrations/build_sft_jsonl.py --verify 3
    python training/demonstrations/build_sft_jsonl.py                     # sft_train.jsonl + sft_heldout.jsonl
    python training/demonstrations/build_sft_jsonl.py --ablation no_route # sft_train_no_route.jsonl, ...
"""
import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
AGENTS_DIR = REPO_ROOT / "agents"
if str(AGENTS_DIR) not in sys.path:
    sys.path.insert(0, str(AGENTS_DIR))

import model_registry
from dialogue import render_tool_catalog

EPISODES_DIR = REPO_ROOT / "data" / "demonstrations" / "episodes"
STATUTES_DIR = REPO_ROOT / "data" / "sara_v3" / "statutes" / "source"
TRAINED_PROMPTS_DIR = AGENTS_DIR / "prompts" / "trained"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "demonstrations" / "jsonl"
LOSS_IGNORE = -100

SCOREBOARD_FIELD_ORDER = ["id", "question", "route", "status", "parent", "needs",
                          "resolved_turn", "evidence_text"]
ABLATIONS = {
    "scoreboard": ("scoreboard.md", set(SCOREBOARD_FIELD_ORDER)),
    "no_parent": ("no_parent.md", {"id", "question", "route", "status", "needs", "resolved_turn", "evidence_text"}),
    "no_route": ("no_route.md", {"id", "question", "status", "parent", "needs", "resolved_turn", "evidence_text"}),
    "no_evidence": ("no_evidence.md", {"id", "question", "route", "status", "parent", "needs", "resolved_turn"}),
    "no_needs": ("no_needs.md", {"id", "question", "route", "status", "parent", "resolved_turn", "evidence_text"}),
    "no_parent_needs": ("no_parent_needs.md",
                        {"id", "question", "route", "status", "resolved_turn", "evidence_text"}),
    "no_parent_needs_route": ("no_parent_needs_route.md",
                              {"id", "question", "status", "resolved_turn", "evidence_text"}),
}


def project_entry(entry: dict, fields: set) -> dict:
    """Entry restricted to fields, in SCOREBOARD_FIELD_ORDER; missing fields are skipped."""
    return {k: entry[k] for k in SCOREBOARD_FIELD_ORDER if k in fields and k in entry}


def hydrate_statute(section: str) -> str:
    path = STATUTES_DIR / f"section{section}"
    return path.read_text() if path.exists() else f"No statute text found for section {section}."


def load_accepted(episodes_dir: Path) -> list:
    episodes = []
    for f in sorted(episodes_dir.glob("*.json")):
        if f.name == "qc_flags.json":
            continue
        d = json.loads(f.read_text())
        if d["meta"]["accepted"]:
            episodes.append((f.stem, d))
    return episodes


def changed_entries(seen_by_id: dict, curr_scoreboard: list) -> list:
    """Entries new or changed since last seen."""
    return [e for e in curr_scoreboard if e["id"] not in seen_by_id or seen_by_id[e["id"]] != e]


def build_messages(ep: dict, system_prompt: str, spec: dict, fields: set = None) -> tuple:
    """Returns (messages, per-turn loss spans, scoreboard-shrinkage events)."""
    fields = fields or set(SCOREBOARD_FIELD_ORDER)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ep["inputs"]["opener"]},
    ]
    turn_spans = []
    seen_by_id = {}
    shrinkage_events = []
    for turn_number, t in enumerate(ep["turns"], start=1):
        scoreboard = [project_entry(e, fields) for e in t["scoreboard"]]
        curr_ids = {e["id"] for e in scoreboard}
        missing_ids = sorted(set(seen_by_id) - curr_ids)
        if missing_ids:
            shrinkage_events.append({"turn": turn_number, "missing_ids": missing_ids})

        payload = json.dumps({"scoreboard": scoreboard, "action": t["action"]})
        loss_substrings = [json.dumps(e) for e in changed_entries(seen_by_id, scoreboard)]
        loss_substrings.append(json.dumps(t["action"]))
        turn_spans.append({"payload": payload, "loss_substrings": loss_substrings})
        seen_by_id.update({e["id"]: e for e in scoreboard})

        messages.append({"role": "assistant", "content": spec["think_prefix"] + payload, **spec["assistant_fields"]})
        action = t["action"]
        if action["type"] == "LOOKUP":
            messages.append({"role": "user", "content": hydrate_statute(action["section"])})
        elif action["type"] == "ASK":
            messages.append({"role": "user", "content": t.get("reply") or ""})
    return messages, turn_spans, shrinkage_events


def _label_span(labels: list, offsets: list, input_ids: list, start_char: int, end_char: int) -> None:
    for i, (tok_start, tok_end) in enumerate(offsets):
        if tok_start >= start_char and tok_end <= end_char:
            labels[i] = input_ids[i]


def build_example(tokenizer, ep: dict, system_prompt: str, episode_file: str,
                  spec: dict, fields: set = None) -> dict:
    """One episode -> row with input_ids and labels. Loss on changed scoreboard entries, the action,
    end-of-turn and the family's loss_prefix."""
    messages, turn_spans, shrinkage_events = build_messages(ep, system_prompt, spec, fields)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    encoding = tokenizer(rendered, return_offsets_mapping=True, add_special_tokens=False)
    input_ids = encoding["input_ids"]
    offsets = encoding["offset_mapping"]

    labels = [LOSS_IGNORE] * len(input_ids)
    search_from = 0
    end_marker, loss_prefix = spec["end_of_turn"], spec["loss_prefix"]

    for turn_span in turn_spans:
        payload = turn_span["payload"]
        start_char = rendered.find(payload, search_from)
        if start_char == -1:
            raise ValueError(f"turn payload not found verbatim in rendered template for {ep['meta']['case_id']} - "
                              f"chat template may be escaping content unexpectedly: {payload[:80]!r}")
        end_char = start_char + len(payload)
        if loss_prefix:
            if rendered[start_char - len(loss_prefix):start_char] != loss_prefix:
                raise ValueError(f"{loss_prefix!r} does not precede the payload for {ep['meta']['case_id']}")
            _label_span(labels, offsets, input_ids, start_char - len(loss_prefix), start_char)

        local_from = start_char
        for substr in turn_span["loss_substrings"]:
            sub_start = rendered.find(substr, local_from, end_char)
            if sub_start == -1:
                raise ValueError(f"loss substring not found within its turn's payload for {ep['meta']['case_id']} - "
                                  f"{substr[:80]!r}")
            sub_end = sub_start + len(substr)
            _label_span(labels, offsets, input_ids, sub_start, sub_end)
            local_from = sub_end

        marker_char = rendered.find(end_marker, end_char)
        if marker_char != end_char:
            raise ValueError(f"{end_marker!r} does not follow the payload for {ep['meta']['case_id']}")
        _label_span(labels, offsets, input_ids, end_char, marker_char + len(end_marker))
        search_from = end_char

    return {
        "case_id": ep["meta"]["case_id"],
        "episode_file": episode_file,
        "scoreboard_shrinkage_events": shrinkage_events,
        "input_ids": input_ids,
        "labels": labels,
    }


def split_by_base_case(episodes: list, heldout_fraction: float, seed: int) -> tuple:
    """Random heldout slice of train base cases, disjoint by base_case_id."""
    base_ids = sorted({bid for _, ep in episodes for bid in ep["meta"]["base_case_ids"]})
    rng = random.Random(seed)
    rng.shuffle(base_ids)
    n_heldout = max(1, round(len(base_ids) * heldout_fraction))
    heldout_bases = set(base_ids[:n_heldout])

    train, heldout = [], []
    for cid, ep in episodes:
        (heldout if set(ep["meta"]["base_case_ids"]) & heldout_bases else train).append((cid, ep))
    return train, heldout


def subset_episodes(episodes: list, max_episodes: int | None, seed: int) -> list:
    """Seeded random subset of max_episodes episodes."""
    if max_episodes is None:
        return episodes
    if max_episodes < 1:
        raise ValueError("--max-episodes must be positive")
    if max_episodes > len(episodes):
        raise ValueError(f"--max-episodes={max_episodes}, but the train pool has {len(episodes)} episodes")
    return random.Random(seed).sample(episodes, max_episodes)


def print_verify(tokenizer, example: dict, n: int = 200) -> None:
    print(f"\n=== verify: {example['case_id']} (first {n} tokens) ===")
    for tok_id, label in zip(example["input_ids"][:n], example["labels"][:n]):
        text = tokenizer.decode([tok_id])
        mark = "LOSS" if label != LOSS_IGNORE else "    "
        print(f"  {mark}  {text!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes-dir", default=str(EPISODES_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--model", default="qwen3-8b", choices=list(model_registry.MODELS))
    parser.add_argument("--heldout-fraction", type=float, default=0.1,
                         help="fraction of train base cases held out for loss monitoring (sft_heldout.jsonl)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-episodes", type=int,
                        help="randomly cap the post-heldout training pool; writes sft_train_N.jsonl")
    parser.add_argument("--episode-seed", type=int, default=42,
                        help="seed used only for --max-episodes sampling")
    parser.add_argument("--max-length-warn", type=int, default=100000,
                         help="print a warning for any example longer than this (informational only, never truncated)")
    parser.add_argument("--verify", type=int, default=0, help="print decoded (token, label) pairs for N examples and exit")
    parser.add_argument("--dry-run", action="store_true", help="compute stats, write nothing")
    parser.add_argument("--ablation", default="scoreboard", choices=list(ABLATIONS),
                        help="restrict each scoreboard entry to the field subset for this ablation "
                             "before rendering/diffing - writes _<ablation>-suffixed files")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    entry, spec = model_registry.MODELS[args.model], model_registry.family(args.model)
    tokenizer = AutoTokenizer.from_pretrained(entry["hf_repo"], trust_remote_code=entry["trust_remote_code"])

    prompt_name, fields = ABLATIONS[args.ablation]
    system_prompt = (TRAINED_PROMPTS_DIR / prompt_name).read_text().replace("{{TOOL_CATALOG}}", render_tool_catalog())
    episodes = load_accepted(Path(args.episodes_dir))
    print(f"{len(episodes)} accepted episodes")

    if args.verify:
        for cid, ep in episodes[: args.verify]:
            example = build_example(tokenizer, ep, system_prompt, episode_file=f"{cid}.json",
                                    spec=spec, fields=fields)
            print_verify(tokenizer, example)
        return

    train_eps, heldout_eps = split_by_base_case(episodes, args.heldout_fraction, args.seed)
    full_train_size = len(train_eps)
    train_eps = subset_episodes(train_eps, args.max_episodes, args.episode_seed)
    print(f"train: {len(train_eps)}/{full_train_size} episodes, "
          f"heldout (training-loss monitor, not real eval val): {len(heldout_eps)} episodes")

    out_dir = Path(args.out_dir)
    suffix = (("" if args.ablation == "scoreboard" else f"_{args.ablation}")
              + ("" if entry["family"] == "qwen3" else f"_{entry['family']}"))
    train_name = (f"sft_train_{args.max_episodes}{suffix}.jsonl" if args.max_episodes
                  else f"sft_train{suffix}.jsonl")
    heldout_name = f"sft_heldout{suffix}.jsonl"
    qc_episode_count = 0
    qc_turn_count = 0
    qc_missing_id_count = 0
    for name, eps in ((train_name, train_eps), (heldout_name, heldout_eps)):
        lengths = []
        rows = []
        for cid, ep in eps:
            example = build_example(tokenizer, ep, system_prompt, episode_file=f"{cid}.json",
                                    spec=spec, fields=fields)
            lengths.append(len(example["input_ids"]))
            if lengths[-1] > args.max_length_warn:
                print(f"  [WARN] {cid}: {lengths[-1]} tokens, over --max-length-warn ({args.max_length_warn})")
            events = example["scoreboard_shrinkage_events"]
            if events:
                qc_episode_count += 1
                qc_turn_count += len(events)
                qc_missing_id_count += sum(len(event["missing_ids"]) for event in events)
                for event in events:
                    print(f"  [WARN] {cid}: turn {event['turn']} omits previously seen scoreboard ids "
                          f"{event['missing_ids']}")
            rows.append(example)

        if lengths:
            lengths.sort()
            print(f"{name}: n={len(lengths)}  min={lengths[0]}  median={lengths[len(lengths) // 2]}  "
                  f"p90={lengths[int(len(lengths) * 0.9)]}  max={lengths[-1]}")

        if not args.dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / name
            with open(path, "w") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
            print(f"  wrote {path}")

    print(f"scoreboard shrinkage QC: episodes={qc_episode_count}, turns={qc_turn_count}, "
          f"missing-id occurrences={qc_missing_id_count}")


if __name__ == "__main__":
    main()
