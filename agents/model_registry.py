"""Registry of open-weight models and per-family chat, training and serving settings.

Usage:
    python agents/model_registry.py qwen3-8b               # HF_REPO/PORT/... for serving
    python agents/model_registry.py --repo Qwen/Qwen3-8B   # FAMILY and SERVE_ARGS for a trained adapter's base
"""
import json
import shlex
import sys

BASE_PORT = 8000

YARN_131K = ["--hf-overrides", json.dumps({"rope_parameters": {"rope_type": "yarn", "factor": 3.2,
              "original_max_position_embeddings": 40960, "rope_theta": 1000000}}), "--max-model-len", "131072"]
QWEN3_THINKING_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0}
GEMMA4_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
K2_HORIZON_SAMPLING = {"temperature": 1.0, "top_p": 0.95}

FAMILIES = {
    "qwen3": {"think_prefix": "<think>\n\n</think>\n\n", "assistant_fields": {}, "loss_prefix": "",
              "end_of_turn": "<|im_end|>", "think_end": "</think>", "serve_args": YARN_131K, "yarn": True, "liger": "qwen3", "attn": "flash_attention_2",
              "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
    "gemma4": {"think_prefix": "", "assistant_fields": {}, "loss_prefix": "",
               "end_of_turn": "<turn|>", "think_end": "<channel|>",
               "serve_args": ["--limit-mm-per-prompt", json.dumps({"image": 0, "audio": 0}), "--max-model-len", "131072"], "yarn": False, "liger": None, "attn": "flex_attention",
               "lora_targets": r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"},
    "k2_horizon": {"think_prefix": "", "assistant_fields": {"reasoning": ""}, "loss_prefix": "</ifm|think>",
                   "end_of_turn": "<|ifm|im_end|>", "think_end": "</ifm|think>",
                   "serve_args": ["--trust-remote-code", "--reasoning-parser", "k2_horizon", "--max-model-len", "131072",
                                  "--chat-template-content-format", "string"], "yarn": False, "liger": None, "attn": "flash_attention_2",
                   "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]},
}

MODELS = {
    "qwen3-8b": {"hf_repo": "Qwen/Qwen3-8B", "family": "qwen3", "size_b": 8, "license": "apache-2.0", "tp": 1, "sampling": QWEN3_THINKING_SAMPLING},
    "gemma4-12b": {"hf_repo": "google/gemma-4-12B-it", "family": "gemma4", "size_b": 12, "license": "apache-2.0", "tp": 1, "sampling": GEMMA4_SAMPLING, "port": 8020},
    "k2-horizon-7b": {"hf_repo": "IFM/K2-Horizon-7B", "family": "k2_horizon", "size_b": 7, "license": "apache-2.0", "tp": 1, "trust_remote_code": True, "sampling": K2_HORIZON_SAMPLING, "port": 8021},
    "qwen3-32b": {"hf_repo": "Qwen/Qwen3-32B", "family": "qwen3", "size_b": 32, "license": "apache-2.0", "tp": 1, "sampling": QWEN3_THINKING_SAMPLING},
}

for _i, _name in enumerate(sorted(n for n in MODELS if "port" not in MODELS[n])):
    MODELS[_name]["port"] = BASE_PORT + _i
for _entry in MODELS.values():
    _entry.setdefault("gated", False)
    _entry.setdefault("trust_remote_code", False)


def family(short_name: str) -> dict:
    return FAMILIES[MODELS[short_name]["family"]]


def family_of_repo(hf_repo: str) -> str:
    return next(e["family"] for e in MODELS.values() if e["hf_repo"] == hf_repo)


def base_url(short_name: str) -> str:
    return f"http://localhost:{MODELS[short_name]['port']}/v1"


if __name__ == "__main__":
    if sys.argv[1] == "--repo":
        name = family_of_repo(sys.argv[2])
        print(f"FAMILY={name}")
        print(f"SERVE_ARGS=({shlex.join(FAMILIES[name]['serve_args'])})")
        sys.exit()
    entry = MODELS[sys.argv[1]]
    print(f"HF_REPO={entry['hf_repo']}")
    print(f"PORT={entry['port']}")
    print(f"TP_SIZE={entry['tp']}")
    print(f"TRUST_REMOTE_CODE={'1' if entry['trust_remote_code'] else '0'}")
