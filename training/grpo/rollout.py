"""Multi-turn SOI episodes against a vLLM server, kept as one append-only token stream each."""
import itertools
import json
import math
import re
import sys
import threading
import time
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in ("agents", "environments/sara_ask"):
    if str(REPO_ROOT / _p) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _p))

import dialogue
import shared
import trained_dialogue
from data import load_case

FACT_IDS_RE = re.compile(r'"fact_ids_disclosed"\s*:\s*\[([^\]]*)\]')
REPLY_RE = re.compile(r'"reply"\s*:\s*"((?:[^"\\]|\\.)*)"')
TRAILING_LIST_RE = re.compile(r'\[\s*"f\d+"(?:\s*,\s*"f\d+")*\s*\]\s*$')
CHAT = {
    "qwen3": {"user": "\n<|im_start|>user\n{}<|im_end|>", "assistant": "\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
              "prompt_suffix": "", "end": "<|im_end|>"},
    "k2_horizon": {"user": "<|ifm|im_start|>user\n{}<|ifm|im_end|>", "assistant": "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>",
                   "prompt_suffix": "</ifm|think>", "end": "<|ifm|im_end|>"},
}
JSON_DECODER = json.JSONDecoder()


def byte_decoder() -> dict:
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    chars = printable[:]
    n = 0
    for b in range(256):
        if b not in printable:
            printable.append(b)
            chars.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(printable, chars)}


BYTE_DECODER = byte_decoder()


def payload_spans(text: str, state_key: str = "scoreboard") -> tuple:
    """Char spans of each state entry (a scoreboard item, or a Naive+JSON facts "id": "text" pair) and of the action, whatever the whitespace."""
    def skip(i, chars):
        while text[i] in chars:
            i += 1
        return i

    flat = state_key == "facts"
    i = skip(text.index(f'"{state_key}"') + len(state_key) + 2, " \t\n\r")
    if text[i] != ":":
        raise ValueError(f"no value for {state_key}")
    i = skip(i + 1, " \t\n\r")
    if text[i] != ("{" if flat else "["):
        raise ValueError(f"{state_key} is not the state")
    close = "}" if flat else "]"
    i += 1
    entries = []
    while True:
        i = skip(i, " \t\n\r,")
        if text[i] == close:
            break
        start = i
        if flat:
            _, i = JSON_DECODER.raw_decode(text, i)
            i = skip(i, " \t\n\r")
            if text[i] != ":":
                raise ValueError("bad facts entry")
            i = skip(i + 1, " \t\n\r")
        _, end = JSON_DECODER.raw_decode(text, i)
        entries.append((start, end))
        i = end
    j = skip(text.index(":", text.index('"action"', i)) + 1, " \t\n\r")
    _, end = JSON_DECODER.raw_decode(text, j)
    return entries, (j, end)


def normalize_question(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def parse_sim(raw: str) -> dict:
    """dialogue.parse_sim_json plus two luna failure formats: keyed ids inside broken JSON, and
    'reply text ["f1", "f2"]' with a bare trailing id list."""
    parsed = dialogue.parse_sim_json(raw)
    if not parsed["parse_error"] or parsed["fact_ids_disclosed"]:
        return parsed
    keyed = FACT_IDS_RE.search(raw)
    trailing = TRAILING_LIST_RE.search(raw.strip())
    if keyed:
        parsed["fact_ids_disclosed"] = re.findall(r"f\d+", keyed.group(1))
        reply = REPLY_RE.search(raw)
        if reply:
            parsed["reply"] = json.loads(f'"{reply.group(1)}"')
        else:
            opener = max(raw.rfind("{", 0, keyed.start()), raw.rfind("[", 0, keyed.start()))
            parsed["reply"] = raw[:opener].strip() if opener > 0 else parsed["reply"]
    elif trailing:
        parsed["fact_ids_disclosed"] = re.findall(r"f\d+", trailing.group(0))
        parsed["reply"] = raw.strip()[:trailing.start()].strip()
    return parsed


class Policy:
    def __init__(self, base_urls: list, tokenizer, cases_dir: Path, family: str = "qwen3", model_name: str = "policy",
                 user_model: str = "gpt-5.6-luna", temperature: float = 0.7, max_turns: int = 25,
                 max_turn_tokens: int = 8192, max_seq_len: int = 64000,
                 output_format: str = "scoreboard"):
        self.base_urls = [u.rstrip("/") for u in base_urls]
        self.next_url = itertools.cycle(self.base_urls).__next__
        self.chat = CHAT[family]
        self.tokenizer = tokenizer
        self.cases_dir = cases_dir
        self.model_name = model_name
        self.user_model = user_model
        self.temperature = temperature
        self.max_turns = max_turns
        self.max_turn_tokens = max_turn_tokens
        self.max_seq_len = max_seq_len
        self.system_prompt = trained_dialogue.build_system_prompt(output_format)
        self.parse = trained_dialogue.PARSERS[output_format]
        self.schema = trained_dialogue.RESPONSE_FORMATS[output_format]["json_schema"]["schema"]
        self.state_key = trained_dialogue.STATE_KEYS[output_format]
        self.im_end = tokenizer.convert_tokens_to_ids(self.chat["end"])
        self.tok_lock = threading.Lock()
        self.cases = {}
        if family != "qwen3":
            self.check_stream()

    def check_stream(self):
        """The stitched stream must equal the chat template rendering of the same dialogue (as SFT saw it)."""
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        turn = [{"role": "assistant", "content": "A", "reasoning": ""}, {"role": "user", "content": "B"}]
        stitched = self.render(msgs) + self.chat["prompt_suffix"] + "A" + self.chat["end"] + \
            self.chat["user"].format("B") + self.chat["assistant"]
        expected = self.render(msgs + turn) + self.chat["prompt_suffix"]
        assert stitched == expected, f"stream does not match chat template:\n{stitched!r}\n{expected!r}"

    def render(self, messages: list) -> str:
        with self.tok_lock:
            return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                      enable_thinking=False, tokenize=False)

    def encode(self, text: str) -> list:
        with self.tok_lock:
            return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list) -> str:
        with self.tok_lock:
            return self.tokenizer.decode(ids)

    def case(self, case_id: str) -> dict:
        if case_id not in self.cases:
            self.cases[case_id] = load_case(case_id, self.cases_dir)
        return self.cases[case_id]

    def prompt_ids(self, opener: str) -> list:
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": opener}]
        return self.encode(self.render(messages) + self.chat["prompt_suffix"])

    def generate(self, ids: list, max_tokens: int, url: str = None) -> tuple:
        body = {"model": self.model_name, "prompt": ids, "max_tokens": max_tokens,
                "temperature": self.temperature, "top_p": 1.0, "top_k": -1, "logprobs": 0,
                "return_token_ids": True, "stop_token_ids": [self.im_end],
                "structured_outputs": {"json": self.schema}}
        r = requests.post(f"{url or self.base_urls[0]}/v1/completions", json=body, timeout=3600)
        r.raise_for_status()
        choice = r.json()["choices"][0]
        logprobs = [math.nan if lp is None else lp for lp in choice["logprobs"]["token_logprobs"]]
        return choice["token_ids"], logprobs, choice["finish_reason"]

    def turn_mask(self, out: list, payload: dict, seen: dict):
        """SFT diff mask: loss only on new/changed state entries, the action, and the end-of-turn token."""
        state = payload[self.state_key]
        keyed = list(state.items()) if self.state_key == "facts" else [(e["id"], e) for e in state]
        changed = [seen.get(k) != v for k, v in keyed]
        seen.update(keyed)
        body = [t for t in out if t != self.im_end]
        with self.tok_lock:
            pieces = [bytes(BYTE_DECODER[c] for c in tok) for tok in self.tokenizer.convert_ids_to_tokens(body)]
        try:
            text = b"".join(pieces).decode("utf-8")
            entries, action = payload_spans(text, self.state_key)
        except (UnicodeDecodeError, ValueError, IndexError, KeyError):
            return None
        if len(entries) != len(keyed):
            return None
        spans = [span for span, c in zip(entries, changed) if c] + [action]
        spans = [(len(text[:s].encode()), len(text[:e].encode())) for s, e in spans]
        mask, pos = [], 0
        for piece in pieces:
            mask.append(int(any(s <= pos and pos + len(piece) <= e for s, e in spans)))
            pos += len(piece)
        return mask + [1] * (len(out) - len(body))

    def sim(self, messages: list) -> dict:
        return shared.chat(self.user_model, messages)

    def episode(self, case_id: str, opener: str, seed_ids: list) -> dict:
        start = time.time()
        case = self.case(case_id)
        url = self.next_url()
        prompt = self.prompt_ids(opener)
        sim_messages = [{"role": "system", "content": dialogue.build_user_sim_prompt(case, self.cases_dir)},
                        {"role": "assistant", "content": opener}]
        ids, logprobs, mask = [], [], []
        seen = {}
        asked_ids, asked_texts = set(), set()
        ep = {"case_id": case_id, "fact_sheet": case["fact_sheet"], "seed_ids": list(seed_ids),
              "disclosed": set(seed_ids), "turns": [], "questions": 0, "lookups": 0, "submitted": None,
              "ended": "max_turns_no_submit", "reasks": 0, "sim_parse_errors": 0, "mask_turns": 0, "mask_fallbacks": 0, "gen_tokens": 0,
              "sim_tokens": {"prompt": 0, "cached": 0, "write": 0, "completion": 0}}

        def env(texts):
            block = "".join(self.chat["user"].format(t) for t in texts) + self.chat["assistant"]
            env_ids = self.encode(block)
            ids.extend(env_ids)
            logprobs.extend([0.0] * len(env_ids))
            mask.extend([0] * len(env_ids))

        for turn in range(self.max_turns + 1):
            room = self.max_seq_len - len(prompt) - len(ids)
            if room < 1024:
                ep["ended"] = "context"
                break
            max_tokens = min(self.max_turn_tokens, room)
            out, lps, finish = self.generate(prompt + ids, max_tokens, url)
            ep["gen_tokens"] += len(out)
            turn_start = len(ids)
            ids.extend(out)
            logprobs.extend(lps)
            mask.extend([1] * len(out))
            if not out or out[-1] != self.im_end:
                ids.append(self.im_end)
                logprobs.append(0.0)
                mask.append(0)
            text = self.decode([t for t in out if t != self.im_end])
            if finish != "stop":
                ep["turns"].append({"agent": text})
                ep["ended"] = "context" if max_tokens < self.max_turn_tokens else "truncated"
                break
            try:
                payload = self.parse(text)
            except (ValueError, TypeError, AttributeError, KeyError):
                ep["turns"].append({"agent": text})
                ep["ended"] = "parse_error"
                break
            action = payload["action"]
            turn_mask = self.turn_mask(out, payload, seen)
            ep["mask_turns"] += 1
            if turn_mask is None:
                ep["mask_fallbacks"] += 1
            else:
                mask[turn_start:turn_start + len(out)] = turn_mask
            if action["type"] == "SUBMIT":
                ep["turns"].append({"agent": text})
                ep["submitted"] = action["facts"]
                ep["ended"] = "submitted" if turn < self.max_turns else "forced_submit"
                break
            if turn == self.max_turns:
                ep["turns"].append({"agent": text})
                break
            if action["type"] == "LOOKUP":
                obs = dialogue.lookup_section_text(action["section"])
                ep["lookups"] += 1
            else:
                text_key = normalize_question(action["text"])
                ep["reasks"] += action["id"] in asked_ids or text_key in asked_texts
                asked_ids.add(action["id"])
                asked_texts.add(text_key)
                sim_messages.append({"role": "user", "content": action["text"]})
                response = self.sim(sim_messages)
                sim_messages.append({"role": "assistant", "content": response["content"]})
                parsed = parse_sim(response["content"])
                obs = parsed["reply"]
                ep["disclosed"].update(parsed["fact_ids_disclosed"])
                ep["sim_parse_errors"] += parsed["parse_error"]
                ep["questions"] += 1
                ep["sim_tokens"]["prompt"] += response["prompt_tokens"]
                ep["sim_tokens"]["cached"] += response.get("cached_tokens") or 0
                ep["sim_tokens"]["write"] += response.get("cache_write_tokens") or 0
                ep["sim_tokens"]["completion"] += response["completion_tokens"]
            ep["turns"].append({"agent": text, "obs": obs})
            env([obs] + ([trained_dialogue.FORCE_SUBMIT_NOTICE] if turn == self.max_turns - 1 else []))

        ep.update({"prompt_ids": prompt, "completion_ids": ids, "logprobs": logprobs, "env_mask": mask,
                   "disclosed": sorted(ep["disclosed"]), "actions": ep["questions"] + ep["lookups"],
                   "loss_tokens": sum(mask), "seconds": time.time() - start})
        return ep
