"""Accepted demonstrations -> Naive+JSON SFT rows (JSONL): the scoreboard replaced by a flat fact list.

Same trajectories as build_sft_jsonl.py; per-turn state is a {id: fact} dict of resolved entries.

Usage:
    python training/demonstrations/build_sft_jsonl_naive_json.py --verify 3
    python training/demonstrations/build_sft_jsonl_naive_json.py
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

from dialogue import render_tool_catalog

EPISODES_DIR = REPO_ROOT / "data" / "demonstrations" / "episodes"
STATUTES_DIR = REPO_ROOT / "data" / "sara_v3" / "statutes" / "source"
SYSTEM_PROMPT_PATH = AGENTS_DIR / "prompts" / "trained" / "naive_json.md"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "demonstrations" / "jsonl"
DEFAULT_TOKENIZER = "Qwen/Qwen3-8B"

THINK_PREFIX = "<think>\n\n</think>\n\n"
LOSS_IGNORE = -100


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


def resolved_facts(scoreboard: list) -> dict:
    """id -> fact text for resolved user/env entries."""
    return {e["id"]: e["question"] for e in scoreboard
            if e["status"] == "resolved" and e["route"] in ("user", "env")}


def changed_facts(seen_by_id: dict, curr_facts: dict) -> dict:
    return {id_: text for id_, text in curr_facts.items()
            if id_ not in seen_by_id or seen_by_id[id_] != text}


def kv_fragment(id_: str, text: str) -> str:
    return json.dumps({id_: text})[1:-1]


def build_messages(ep: dict, system_prompt: str) -> tuple:
    """Returns (messages, per-turn loss spans, fact-shrinkage events)."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ep["inputs"]["opener"]},
    ]
    turn_spans = []
    seen_by_id = {}
    shrinkage_events = []
    for turn_number, t in enumerate(ep["turns"], start=1):
        curr_facts = resolved_facts(t["scoreboard"])
        missing_ids = sorted(set(seen_by_id) - set(curr_facts))
        if missing_ids:
            shrinkage_events.append({"turn": turn_number, "missing_ids": missing_ids})

        payload = json.dumps({"facts": curr_facts, "action": t["action"]})
        loss_substrings = [kv_fragment(id_, text)
                            for id_, text in changed_facts(seen_by_id, curr_facts).items()]
        loss_substrings.append(json.dumps(t["action"]))
        turn_spans.append({"payload": payload, "loss_substrings": loss_substrings})
        seen_by_id.update(curr_facts)

        messages.append({"role": "assistant", "content": THINK_PREFIX + payload})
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


def build_example(tokenizer, ep: dict, system_prompt: str, episode_file: str) -> dict:
    messages, turn_spans, shrinkage_events = build_messages(ep, system_prompt)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    encoding = tokenizer(rendered, return_offsets_mapping=True, add_special_tokens=False)
    input_ids = encoding["input_ids"]
    offsets = encoding["offset_mapping"]

    labels = [LOSS_IGNORE] * len(input_ids)
    search_from = 0
    end_marker = tokenizer.eos_token or "<|im_end|>"

    for turn_span in turn_spans:
        payload = turn_span["payload"]
        start_char = rendered.find(payload, search_from)
        if start_char == -1:
            raise ValueError(f"turn payload not found verbatim in rendered template for {ep['meta']['case_id']} - "
                              f"chat template may be escaping content unexpectedly: {payload[:80]!r}")
        end_char = start_char + len(payload)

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
        if marker_char == end_char:
            _label_span(labels, offsets, input_ids, end_char, marker_char + len(end_marker))
        search_from = end_char

    return {
        "case_id": ep["meta"]["case_id"],
        "episode_file": episode_file,
        "facts_shrinkage_events": shrinkage_events,
        "input_ids": input_ids,
        "labels": labels,
    }


def split_by_base_case(episodes: list, heldout_fraction: float, seed: int) -> tuple:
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
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--heldout-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-episodes", type=int,
                        help="randomly cap the post-heldout training pool; writes sft_train_N_naive_json.jsonl")
    parser.add_argument("--episode-seed", type=int, default=42)
    parser.add_argument("--max-length-warn", type=int, default=100000)
    parser.add_argument("--verify", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    system_prompt = SYSTEM_PROMPT_PATH.read_text().replace("{{TOOL_CATALOG}}", render_tool_catalog())
    episodes = load_accepted(Path(args.episodes_dir))
    print(f"{len(episodes)} accepted episodes")

    if args.verify:
        for cid, ep in episodes[: args.verify]:
            example = build_example(tokenizer, ep, system_prompt, episode_file=f"{cid}.json")
            print_verify(tokenizer, example)
        return

    train_eps, heldout_eps = split_by_base_case(episodes, args.heldout_fraction, args.seed)
    full_train_size = len(train_eps)
    train_eps = subset_episodes(train_eps, args.max_episodes, args.episode_seed)
    print(f"train: {len(train_eps)}/{full_train_size} episodes, heldout: {len(heldout_eps)} episodes")

    out_dir = Path(args.out_dir)
    train_name = (f"sft_train_{args.max_episodes}_naive_json.jsonl" if args.max_episodes
                  else "sft_train_naive_json.jsonl")
    heldout_name = "sft_heldout_naive_json.jsonl"
    qc_episode_count = 0
    qc_turn_count = 0
    qc_missing_id_count = 0
    for name, eps in ((train_name, train_eps), (heldout_name, heldout_eps)):
        lengths = []
        rows = []
        for cid, ep in eps:
            example = build_example(tokenizer, ep, system_prompt, episode_file=f"{cid}.json")
            lengths.append(len(example["input_ids"]))
            if lengths[-1] > args.max_length_warn:
                print(f"  [WARN] {cid}: {lengths[-1]} tokens, over --max-length-warn ({args.max_length_warn})")
            events = example["facts_shrinkage_events"]
            if events:
                qc_episode_count += 1
                qc_turn_count += len(events)
                qc_missing_id_count += sum(len(event["missing_ids"]) for event in events)
                for event in events:
                    print(f"  [WARN] {cid}: turn {event['turn']} omits previously seen fact ids "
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

    print(f"fact shrinkage QC: episodes={qc_episode_count}, turns={qc_turn_count}, "
          f"missing-id occurrences={qc_missing_id_count}")


if __name__ == "__main__":
    main()
