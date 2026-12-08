"""GRPO for SOI on SARA-Ask. Rollouts come from separate `vllm serve` processes; this process never imports vLLM.
One --vllm-url: vLLM shares this GPU and sleeps during training. Several (comma-separated): remote servers, no sleep.

Usage (vLLM already serving on --vllm-url, see scripts/train_grpo.sh):
    python training/grpo/train_grpo.py --run-name qwen3-8b-grpo --init-adapter results/checkpoints/sft/<run>/final
    python training/grpo/train_grpo.py --run-name k2-grpo --hf-repo IFM/K2-Horizon-7B --init-adapter ... --vllm-url http://host1:8000,http://host2:8000
"""
import sys

sys.modules["vllm"] = None

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
import concurrent.futures
import json
import random
import time
from pathlib import Path

import requests
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (Path(__file__).resolve().parent, REPO_ROOT / "agents"):
    sys.path.insert(0, str(_p))
from reward import Reward
from rollout import Policy
import model_registry

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

DATASET_DIR = REPO_ROOT / "data" / "sara_ask"
EPISODES_DIR = REPO_ROOT / "data" / "demonstrations" / "episodes"
ESSENTIAL_FACTS = DATASET_DIR / "essential_facts.json"
ROPE_SCALING = {"rope_type": "yarn", "factor": 3.2, "original_max_position_embeddings": 40960,
                "rope_theta": 1000000}
FAMILIES = ("qwen3", "k2_horizon")


def proportional_quota(sizes: dict, n: int, rng: random.Random) -> dict:
    total = sum(sizes.values())
    quota = {k: size * min(n, total) / total for k, size in sizes.items()}
    take = {k: int(q) for k, q in quota.items()}
    leftover = sorted(sizes, key=lambda k: (quota[k] - take[k], rng.random()), reverse=True)
    for k in leftover[:min(n, total) - sum(take.values())]:
        take[k] += 1
    return take


def select_cases(n: int, seed: int) -> list:
    """Unseen train cases, proportional by case type, then by source-case group within each type."""
    split = json.loads((DATASET_DIR / "split.json").read_text())
    metadata = json.loads((DATASET_DIR / "metadata.json").read_text())
    sft_cases = {json.loads(p.read_text())["meta"]["case_id"] for p in EPISODES_DIR.glob("*.json")}
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for case_id in sorted(set(split["train"]) - sft_cases):
        entry = metadata[case_id]
        groups[entry["type"]][tuple(sorted(entry["source_cases"]))].append(case_id)
    rng = random.Random(seed)
    per_type = proportional_quota({t: sum(map(len, g.values())) for t, g in groups.items()}, n, rng)
    chosen = []
    for case_type in sorted(groups):
        by_base = groups[case_type]
        take = proportional_quota({b: len(c) for b, c in by_base.items()}, per_type[case_type], rng)
        for base in sorted(by_base):
            chosen += rng.sample(by_base[base], take[base])
    rng.shuffle(chosen)
    return chosen


def case_rows(case_ids: list, policy: Policy) -> list:
    metadata = json.loads((DATASET_DIR / "metadata.json").read_text())
    rows = []
    for case_id in case_ids:
        entry = metadata[case_id]
        seeded = entry.get("seeded") and "opener_text" in entry
        opener = entry["opener_text"] if seeded else policy.case(case_id)["question_for_agent"]
        seed_ids = entry.get("seed_fact_ids", []) if seeded else []
        rows.append({"prompt": [{"role": "user", "content": opener, "case_id": case_id}], "case_id": case_id,
                     "seed_ids": seed_ids})
    return rows


def load_model(hf_repo: str, init_adapter: str, lora_r: int, lora_alpha: int):
    spec = model_registry.FAMILIES[model_registry.family_of_repo(hf_repo)]
    remote = next(e["trust_remote_code"] for e in model_registry.MODELS.values() if e["hf_repo"] == hf_repo)
    tokenizer = AutoTokenizer.from_pretrained(hf_repo, trust_remote_code=remote)
    config = AutoConfig.from_pretrained(hf_repo, trust_remote_code=remote)
    if spec["yarn"]:
        config.rope_scaling = ROPE_SCALING
        config.max_position_embeddings = 131072
    model = AutoModelForCausalLM.from_pretrained(hf_repo, config=config, dtype=torch.bfloat16,
                                                 attn_implementation=spec["attn"], trust_remote_code=remote)
    if spec["liger"] == "qwen3":
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3
        apply_liger_kernel_to_qwen3(model=model)
    if init_adapter == "none":
        model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0,
                                                 target_modules=spec["lora_targets"], task_type="CAUSAL_LM"))
    else:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model, tokenizer


class ServerSync:
    """Stands in for TRL's vllm_generation: pushes the current LoRA to every server before each rollout.
    The adapter is written to the shared filesystem, so remote servers load it by path."""

    def __init__(self, model, base_urls: list, adapter_dir: Path, sleep: bool, lora_name: str = "policy"):
        self.model = model
        self.base_urls = [u.rstrip("/") for u in base_urls]
        self.adapter_dir = adapter_dir
        self.sleep = sleep
        self.lora_name = lora_name
        self.n = 0

    def post(self, url: str, path: str, **kwargs):
        r = requests.post(url + path, timeout=1800, **kwargs)
        r.raise_for_status()

    def sync_weights(self):
        torch.cuda.empty_cache()
        path = self.adapter_dir / f"slot{self.n % 2}"
        self.n += 1
        self.model.save_pretrained(str(path))
        for url in self.base_urls:
            if self.sleep:
                self.post(url, "/wake_up")
            requests.post(url + "/v1/unload_lora_adapter", json={"lora_name": self.lora_name}, timeout=600)
            self.post(url, "/v1/load_lora_adapter", json={"lora_name": self.lora_name, "lora_path": str(path)})
            self.post(url, "/reset_prefix_cache")

    def sleep_server(self):
        if not self.sleep:
            return
        for url in self.base_urls:
            self.post(url, "/sleep", params={"level": 1})
            for _ in range(120):
                if requests.get(url + "/is_sleeping", timeout=60).json()["is_sleeping"]:
                    break
                time.sleep(1)


class SOIGRPOTrainer(GRPOTrainer):
    """No-grad logprob passes go hidden state -> lm_head in chunks, so full-vocab logits (37k x 152k) never exist."""

    logp_chunk = 4096

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep,
                                           batch_size=None, compute_entropy=False, **kwargs):
        if torch.is_grad_enabled() or compute_entropy or kwargs.get("compute_aux_loss") or \
                kwargs.get("pixel_values") is not None:
            return super()._get_per_token_logps_and_entropies(model, input_ids, attention_mask, logits_to_keep,
                                                              batch_size, compute_entropy, **kwargs)
        unwrapped = self.accelerator.unwrap_model(model)
        lm_head = unwrapped.get_output_embeddings()
        batch_size = batch_size or input_ids.size(0)
        rows = []
        for i in range(0, input_ids.size(0), batch_size):
            ids = input_ids[i:i + batch_size]
            hidden = self._get_last_hidden_state(unwrapped, ids, attention_mask[i:i + batch_size], logits_to_keep)
            targets = ids[:, -logits_to_keep:]
            chunks = []
            for c in range(0, logits_to_keep, self.logp_chunk):
                logits = lm_head(hidden[:, c:c + self.logp_chunk]).float() / self.temperature
                chunks.append(logits.log_softmax(-1).gather(-1, targets[:, c:c + self.logp_chunk, None]).squeeze(-1))
            rows.append(torch.cat(chunks, dim=1))
        return torch.cat(rows), None, None


class PeakMemoryCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and torch.cuda.is_available():
            logs["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()
        return control


def r_solver(completions, ss, **kwargs):
    return ss


def r_facts(completions, phi_gain, **kwargs):
    return phi_gain


def r_cost(completions, action_cost, **kwargs):
    return action_cost


def r_reask(completions, reask_cost, **kwargs):
    return reask_cost


def r_submit(completions, submit_penalty, **kwargs):
    return submit_penalty


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--init-adapter", required=True, help="SFT adapter dir, or 'none' for a fresh LoRA on the base model")
    parser.add_argument("--hf-repo", default="Qwen/Qwen3-8B")
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "results" / "checkpoints" / "grpo"))
    parser.add_argument("--vllm-url", default="http://localhost:8000",
                        help="comma-separated for several remote servers (no sleep mode); one = colocated with sleep mode")
    parser.add_argument("--user-model", default="gpt-5.6-luna")
    parser.add_argument("--num-cases", type=int, default=200)
    parser.add_argument("--case-seed", type=int, default=42)
    parser.add_argument("--case-ids", default="", help="comma-separated; overrides --num-cases")
    parser.add_argument("--case-file", default="", help="one case id per line; overrides --num-cases and --case-ids")
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-turns", type=int, default=25)
    parser.add_argument("--max-turn-tokens", type=int, default=8192)
    parser.add_argument("--max-seq-len", type=int, default=64000)
    parser.add_argument("--output-format", default="scoreboard", choices=["scoreboard", "naive_json"],
                        help="turn format the init adapter was trained on: SOI scoreboard, or the Naive+JSON fact list")
    parser.add_argument("--ss-weight", type=float, default=1.0)
    parser.add_argument("--facts-weight", type=float, default=0.0, help="weight on phi_end - phi_start; 0 = outcome-only")
    parser.add_argument("--action-cost", type=float, default=0.5, help="cost of the full action budget")
    parser.add_argument("--reask-cost", type=float, default=0.0, help="per ASK reusing an asked scoreboard id or question text")
    parser.add_argument("--no-submit-penalty", type=float, default=0.5, help="episodes that do not choose to SUBMIT")
    parser.add_argument("--gate-cost-on-success", action=argparse.BooleanOptionalAction, default=True,
                        help="action cost only on solver-sufficient episodes: reward = ss * (1 - cost) when facts/reask are 0")
    parser.add_argument("--scale-rewards", default="batch", choices=["group", "batch", "none"])
    parser.add_argument("--save-steps", type=int, default=10)
    parser.add_argument("--rollout-workers", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="continue from the latest checkpoint in the run dir")
    parser.add_argument("--resume-from", default="", help="continue from this checkpoint path (may be another run's)")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    family = model_registry.family_of_repo(args.hf_repo)
    if family not in FAMILIES:
        parser.error(f"no GRPO stream format for family {family}")
    vllm_urls = args.vllm_url.split(",")

    print("=== config ===")
    for k, v in sorted(vars(args).items()):
        print(f"  {k}: {v}")

    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model(args.hf_repo, args.init_adapter, args.lora_r, args.lora_alpha)

    policy = Policy(vllm_urls, tokenizer, DATASET_DIR / "cases", family=family, user_model=args.user_model,
                    temperature=args.temperature, max_turns=args.max_turns,
                    max_turn_tokens=args.max_turn_tokens, max_seq_len=args.max_seq_len,
                    output_format=args.output_format)
    reward = Reward(DATASET_DIR / "cases", json.loads(ESSENTIAL_FACTS.read_text()), action_cost=args.action_cost,
                    reask_cost=args.reask_cost, no_submit_penalty=args.no_submit_penalty,
                    action_budget=args.max_turns, gate_cost_on_success=args.gate_cost_on_success)
    if args.case_file:
        case_ids = Path(args.case_file).read_text().split()
    else:
        case_ids = args.case_ids.split(",") if args.case_ids else select_cases(args.num_cases, args.case_seed)
    (run_dir / "case_ids.txt").write_text("\n".join(case_ids) + "\n")
    rows = case_rows(case_ids, policy)
    seeds = {r["case_id"]: r["seed_ids"] for r in rows}
    print(f"{len(rows)} cases")

    sync = ServerSync(model, vllm_urls, run_dir / "adapter_sync", sleep=len(vllm_urls) == 1)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=args.rollout_workers)
    rollout_log = open(run_dir / "rollouts.jsonl", "a")

    print("=== warmup (main thread) ===")
    sync.sync_weights()
    for url in vllm_urls:
        warm = policy.generate(policy.prompt_ids(rows[0]["prompt"][0]["content"]), 16, url)
        print(f"warmup {url}: {len(warm[0])} tokens, finish={warm[2]}, text={policy.decode(warm[0])!r}")
    policy.sim([{"role": "user", "content": "Say ok."}])
    reward.solver_sufficient(rows[0]["case_id"], ["f0"])
    print("warmup ok")
    sync.sleep_server()

    def run_one(prompt):
        case_id = prompt[0]["case_id"]
        for attempt in range(3):
            try:
                ep = policy.episode(case_id, prompt[0]["content"], seeds[case_id])
                break
            except Exception as e:
                if attempt == 2:
                    raise
                print(f"[WARN] {case_id}: episode failed ({e!r}), retrying")
                time.sleep(30 * (attempt + 1))
        ep.update(reward.score(case_id, ep["fact_sheet"], ep["seed_ids"], ep["disclosed"], ep["actions"],
                               ep["reasks"], ep["ended"] == "submitted"))
        return ep

    def free_gb():
        return torch.cuda.mem_get_info()[0] / 1e9

    def rollout_func(prompts, trainer):
        g = args.num_generations
        assert len(prompts) % g == 0 and all(prompts[i] == prompts[i - i % g] for i in range(len(prompts)))
        start = time.time()
        free_awake = free_gb()
        episodes = list(executor.map(run_one, prompts))
        sync.sleep_server()
        free_asleep = free_gb()
        step = trainer.state.global_step
        metrics = trainer._metrics["train"]
        n = len(episodes)
        ends = collections.Counter(ep["ended"] for ep in episodes)
        ss_by_group = [[ep["ss"] for ep in episodes[i:i + g]] for i in range(0, n, g)]
        for key, value in {
            "rollout/solver_sufficient": sum(ep["ss"] for ep in episodes) / n,
            "rollout/phi_end": sum(ep["phi_end"] for ep in episodes) / n,
            "rollout/phi_start": sum(ep["phi_start"] for ep in episodes) / n,
            "rollout/actions": sum(ep["actions"] for ep in episodes) / n,
            "rollout/questions": sum(ep["questions"] for ep in episodes) / n,
            "rollout/reasks": sum(ep["reasks"] for ep in episodes) / n,
            "rollout/lookups": sum(ep["lookups"] for ep in episodes) / n,
            "rollout/submitted": (ends["submitted"] + ends["forced_submit"]) / n,
            "rollout/forced_submit": ends["forced_submit"] / n,
            "rollout/context_limit": ends["context"] / n,
            "rollout/turn_truncated": ends["truncated"] / n,
            "rollout/parse_error": ends["parse_error"] / n,
            "rollout/no_submit": ends["max_turns_no_submit"] / n,
            "rollout/sim_parse_errors": sum(ep["sim_parse_errors"] for ep in episodes) / n,
            "rollout/ss_contrast_groups": sum(0 < sum(s) < g for s in ss_by_group) / len(ss_by_group),
            "rollout/seq_len": sum(len(ep["prompt_ids"]) + len(ep["completion_ids"]) for ep in episodes) / n,
            "rollout/seq_len_max": max(len(ep["prompt_ids"]) + len(ep["completion_ids"]) for ep in episodes),
            "rollout/gen_tokens": sum(ep["gen_tokens"] for ep in episodes) / n,
            "rollout/loss_tokens": sum(ep["loss_tokens"] for ep in episodes) / n,
            "rollout/diff_mask_fallback": sum(ep["mask_fallbacks"] for ep in episodes) / max(1, sum(ep["mask_turns"] for ep in episodes)),
            "rollout/sim_prompt_tokens": sum(ep["sim_tokens"]["prompt"] for ep in episodes) / n,
            "rollout/sim_cached_tokens": sum(ep["sim_tokens"]["cached"] for ep in episodes) / n,
            "rollout/sim_completion_tokens": sum(ep["sim_tokens"]["completion"] for ep in episodes) / n,
            "rollout/seconds": time.time() - start,
            "rollout/solver_calls": reward.solver_calls,
            "gpu/free_gb_vllm_awake": free_awake,
            "gpu/free_gb_vllm_asleep": free_asleep,
        }.items():
            metrics[key].append(value)
        for ep in episodes:
            rollout_log.write(json.dumps({"step": step, **{k: ep[k] for k in (
                "case_id", "ended", "ss", "phi_start", "phi_end", "action_cost", "reask_cost", "submit_penalty",
                "questions", "reasks", "lookups",
                "disclosed", "submitted", "sim_tokens", "loss_tokens", "seconds", "turns")}}) + "\n")
        rollout_log.flush()
        return {"prompt_ids": [ep["prompt_ids"] for ep in episodes],
                "completion_ids": [ep["completion_ids"] for ep in episodes],
                "logprobs": [ep["logprobs"] for ep in episodes],
                "env_mask": [ep["env_mask"] for ep in episodes],
                "ss": [ep["ss"] for ep in episodes],
                "phi_gain": [ep["phi_gain"] for ep in episodes],
                "action_cost": [ep["action_cost"] for ep in episodes],
                "reask_cost": [ep["reask_cost"] for ep in episodes],
                "submit_penalty": [ep["submit_penalty"] for ep in episodes]}

    rollouts_per_step = args.num_generations * args.prompts_per_step
    config = GRPOConfig(
        output_dir=str(run_dir), run_name=args.run_name, seed=args.seed,
        max_steps=args.max_steps, learning_rate=args.lr, lr_scheduler_type="constant_with_warmup",
        warmup_steps=args.warmup_steps,
        per_device_train_batch_size=1, gradient_accumulation_steps=rollouts_per_step,
        num_generations=args.num_generations, num_iterations=1,
        beta=0.0, loss_type="dapo", scale_rewards=args.scale_rewards, reward_weights=[args.ss_weight, args.facts_weight, 1.0, 1.0, 1.0],
        temperature=args.temperature, max_completion_length=args.max_seq_len,
        use_vllm=False, vllm_importance_sampling_correction=True,
        vllm_importance_sampling_mode="token_truncate",
        use_liger_kernel=True, disable_dropout=True,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1, save_strategy="steps", save_steps=args.save_steps,
        report_to=["none"] if args.no_wandb else ["wandb"],
    )
    trainer = SOIGRPOTrainer(model=model, reward_funcs=[r_solver, r_facts, r_cost, r_reask, r_submit], args=config,
                             train_dataset=Dataset.from_list(rows), processing_class=tokenizer,
                             rollout_func=rollout_func, callbacks=[PeakMemoryCallback()])
    trainer.liger_loss.compiled = False
    trainer.use_vllm = True
    trainer.vllm_generation = sync
    trainer._last_loaded_step = -1

    checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if args.resume and not args.resume_from and not checkpoints:
        raise SystemExit(f"--resume set but no checkpoint-* in {run_dir}")
    resume_from = args.resume_from or (str(checkpoints[-1]) if args.resume else None)
    print(f"resume from: {resume_from}")
    trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model(str(run_dir / "final"))
    rollout_log.close()
    executor.shutdown()


if __name__ == "__main__":
    main()
