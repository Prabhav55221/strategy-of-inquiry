# Literature baselines

ProCoT, MediQ, UA-Multi and Doctor-R1 on SARA-Ask, Ambig-SWE and EviMed-Derm. Only the agent's turn is replaced.
The user simulator, lookups, turn budgets, forced submit and record format come from the environment
runners, so `evaluation/fact_metrics.py` and the environment `score.py` scripts score the records unchanged. Every
model call of a method is logged per turn under `method_trace`.

Run (see `scripts/run_baselines.sh`):

```
SOI_LOCAL_MODEL_NAME=qwen3-8b-lit SOI_LOCAL_BASE_URL=http://localhost:8000/v1 \
    python baselines/run.py --domain sara_ask --split test --method mediq --agent qwen3-8b-lit
python baselines/check.py results/baselines
```

Output:

```
results/baselines/sara_ask/<split>/<model>/<method>/
results/baselines/{ambig_swe,evimed_derm}/<model>/<method>/
```

Models are served under a name that is not in the model registry (for example `qwen3-8b-lit`), so the registry's
sampling settings do not override each method's own temperature. Thinking stays at each model's default.

## ProCoT (Deng et al., 2023)
One prompt per turn: the clarification instruction, a one-shot demonstration, and the sample, as in the original
code. T=0. "Ambiguous / answer" becomes "sufficient / submit", and a LOOKUP action is added. The task background is
the Naive prompt without its Instructions section. Demonstrations: SARA-Ask `composed_injection_1`, Ambig-SWE
`astropy__astropy-13236`. EviMed-Derm has no case outside evaluation, so it runs zero-shot. The 128-token cap is
dropped because submissions are longer.

## MediQ (Li et al., 2024)
Expert with Scale + RG + SC: the abstention prompt is sampled 3 times, the Likert scores are averaged, and below the
threshold (4.0) the question module asks one atomic question; otherwise a decision call follows. T=0.5, top_p=1.
EviMed-Derm keeps the medical prompts verbatim; the other two swap the domain nouns (`mediq_prompts.py`). The decision
returns our SUBMIT list, and the question module may return a LOOKUP line. `--mediq-threshold` changes the threshold.

## UA-Multi (Edwards and Schuster, 2026)
The main agent runs the Naive prompt. From the second turn on, an intent agent reads the history and returns
`needs_clarification`; if true, the main agent is told to ask a question for that turn. T=0. There is no tool calling,
so the verdict is parsed from a JSON reply, and a non-question after a forced ask is flagged `not_a_question` in the
trace.

## Doctor-R1 (Lai et al., 2026)
The released weights (huggingface.co/unicornftk/Doctor-R1, Qwen3-8B base) under the Naive prompt, T=0. The reply format
is `<think>...</think><answer>Question: ...</answer>`, and the `<answer>` body is taken as the action.
