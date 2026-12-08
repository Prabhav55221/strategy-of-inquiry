"""OpenAI/Azure chat wrapper and JSON save/load helpers."""

import json
import os
import threading
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

_default_client = None
_default_client_lock = threading.Lock()
_local_clients = {}
_local_clients_lock = threading.Lock()

DEFAULT_MAX_TOKENS = 6000
RETRY_MULTIPLIER = 4


def _client_for(model: str) -> OpenAI:
    """Returns the Azure client or a configured local vLLM client."""
    global _default_client
    import model_registry
    local_model = os.environ.get("SOI_LOCAL_MODEL_NAME")
    if model == local_model:
        base_url = os.environ.get("SOI_LOCAL_BASE_URL", "http://localhost:8000/v1")
    elif model in model_registry.MODELS:
        base_url = model_registry.base_url(model)
    else:
        if _default_client is None:
            with _default_client_lock:
                if _default_client is None:
                    _default_client = OpenAI(
                        base_url=os.environ["AZURE_ENDPOINT"], api_key=os.environ["AZURE_API_KEY"])
        return _default_client
    if model not in _local_clients:
        with _local_clients_lock:
            if model not in _local_clients:
                _local_clients[model] = OpenAI(base_url=base_url, api_key="EMPTY")
    return _local_clients[model]


def _resolve_temperature(model: str, requested: float) -> float:
    """GPT-5/6-series models only support temperature=1."""
    if model.startswith(("gpt-5", "gpt-6")):
        return 1.0
    return requested


def _sampling_override(model: str) -> dict:
    """Registry sampling params for a local model, or None."""
    if model == os.environ.get("SOI_LOCAL_MODEL_NAME"):
        return None
    import model_registry
    entry = model_registry.MODELS.get(model)
    return entry.get("sampling") if entry else None


def _assistant_fields(model: str) -> dict:
    """Extra fields a registry model's chat template needs on assistant turns (K2: an empty thinking field)."""
    import model_registry
    entry = model_registry.MODELS.get(model)
    return model_registry.FAMILIES.get(entry["family"], {}).get("assistant_fields", {}) if entry else {}


def _call(model: str, messages: list, max_tokens: int, temperature: float,
          chat_template_kwargs: dict = None, response_format: dict = None,
          exact_temperature: bool = False):
    client = _client_for(model)
    fields = _assistant_fields(model)
    if fields:
        messages = [{**fields, **m} if m["role"] == "assistant" else m for m in messages]
    kwargs = dict(model=model, messages=messages, max_completion_tokens=max_tokens)
    if not exact_temperature:
        temperature = _resolve_temperature(model, temperature)

    extra_body = {}
    sampling = _sampling_override(model)
    if sampling:
        temperature = sampling.get("temperature", temperature)
        if "top_p" in sampling:
            kwargs["top_p"] = sampling["top_p"]
        extra_body.update({k: v for k, v in sampling.items() if k not in ("temperature", "top_p")})
    if chat_template_kwargs:
        extra_body["chat_template_kwargs"] = chat_template_kwargs
    if response_format:
        kwargs["response_format"] = response_format
    if extra_body:
        kwargs["extra_body"] = extra_body

    try:
        return client.chat.completions.create(temperature=temperature, **kwargs)
    except Exception as e:
        if exact_temperature:
            raise
        print(f"[WARN] {model}: call with temperature={temperature} failed ({e!r}); retrying without it")
        return client.chat.completions.create(**kwargs)


def chat(model: str, messages: list, max_tokens: int = DEFAULT_MAX_TOKENS, temperature: float = 0.0,
         chat_template_kwargs: dict = None, response_format: dict = None,
         exact_temperature: bool = False) -> dict:
    """One chat completion, retried once with a bigger token budget if it does not finish.
    Returns content, finish_reason, token counts, and api_calls."""
    info = None
    api_calls = 0
    for tokens in (max_tokens, max_tokens * RETRY_MULTIPLIER):
        api_calls += 1
        response = _call(model, messages, tokens, temperature, chat_template_kwargs, response_format,
                         exact_temperature)
        choice = response.choices[0]
        completion_details = getattr(response.usage, "completion_tokens_details", None)
        prompt_details = getattr(response.usage, "prompt_tokens_details", None)
        info = {
            "content": choice.message.content,
            "finish_reason": choice.finish_reason,
            "reasoning_tokens": getattr(completion_details, "reasoning_tokens", 0) if completion_details else 0,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "cached_tokens": getattr(prompt_details, "cached_tokens", 0) if prompt_details else 0,
            "cache_write_tokens": getattr(prompt_details, "cache_write_tokens", 0) if prompt_details else 0,
            "api_calls": api_calls,
        }
        if choice.finish_reason == "stop":
            return info
        print(f"[WARN] {model}: finish_reason={info['finish_reason']!r} at max_tokens={tokens} "
              f"(reasoning_tokens={info['reasoning_tokens']}, content={info['content']!r})")

    print(f"[WARN] {model}: did not finish cleanly even after retrying at {max_tokens * RETRY_MULTIPLIER} tokens "
          f"(finish_reason={info['finish_reason']!r}) - returning truncated content, caller decides what to do")
    return info


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def load_json(path: Path):
    return json.loads(path.read_text())
