<div align="center">

# [Strategy of Inquiry: Operationalizing Discourse Theory for Learning to Ask](https://arxiv.org/abs/2612.10285)

**Authors:** Prabhav Singh, Elias Stengel-Eskin, Junyi Jessy Li

The University of Texas at Austin

[![arXiv](https://img.shields.io/badge/arXiv-2612.10285-b31b1b.svg)](https://arxiv.org/abs/2612.10285)

</div>

Agents working on underspecified tasks have to gather the information they are missing before they can act. Strategy of
Inquiry (SOI) gives the agent an explicit model of the conversation, borrowed from discourse theory. At every turn the
agent writes a **scoreboard**: a tree of potential questions, each with a route (ask the user, look something up, or
infer it), a status, the question that raised it, the questions it depends on, and the evidence that resolved it. Then
it takes one action: ask, look up, or submit the facts it has gathered.

We train small models to keep this scoreboard. First with SFT on demonstrations from a frontier model, then with GRPO
using a reward that a Prolog solver computes exactly. Trained on tax-filing conversations only, Qwen3-8B triples how
often it gathers all the information a case needs and transfers to medical history taking and coding issues.

![PQ tree and scoreboard](utils/assets/overview.png)

## What is in this repo

| folder | what it does |
|---|---|
| `agents/` | The agent loop on SARA-Ask, the scoreboard format and its parser, prompts, the LLM client and the model registry. |
| `environments/` | The three environments: SARA-Ask (built here from SARA v3), EviMed-Derm and Ambig-SWE. Each has a README on how to build it from the original data. |
| `training/` | Teacher demonstrations, SFT data, LoRA SFT, the GRPO curriculum and GRPO. |
| `evaluation/` | Disclosed Recall, Submitted Recall and sufficiency (Suf), pass@k, and the hand-off experiment. |
| `baselines/` | Methods from prior work: ProCoT, MediQ, UA-Multi and Doctor-R1. |
| `utils/` | Scripts for plots, paper figure etc. |
| `scripts/` | Shell entry points that serve a model with vLLM, run evaluations and train. |

Data goes to `data/` and outputs to `results/`. Neither is committed.

## Setup

```
conda create -n soi python=3.11 && conda activate soi
pip install -r requirements.txt          # running agents, scoring, baselines, results and plots
pip install -r requirements-train.txt    # also needed for training and for serving local models
cp .env.example .env                     # then fill in your API key and endpoint
```

You also need [SWI-Prolog](https://www.swi-prolog.org/) (`swipl` on your PATH). SARA-Ask uses it to check whether a set
of facts determines the tax owed.

The simulated user, the fact judge and the API models (GPT-5.6-Luna, GPT-6-Luna, GPT-5.6-Terra as the teacher) are called
through `agents/shared.py`, which reads `AZURE_API_KEY` and `AZURE_ENDPOINT`. Open models are served locally with vLLM by
the scripts in `scripts/`.

## Data

Each environment folder explains how to build its data from the original sources:

- `environments/sara_ask/README.md`: SARA-Ask from SARA v3 (1553 train, 523 test cases).

Some build steps call an LLM, so a rebuild will be close to, but not exactly, the data used in the paper.

## Quick start

Run a prompted agent on a few SARA-Ask test cases and score it:

```
python agents/run.py --split test --n-cases 5 --methods naive,soi_prompt --agent-model gpt-5.6-luna --judge-submissions
```

Transcripts and metrics go to `results/sara_ask/test/gpt-5.6-luna/<method>/`.

## Citation

```bibtex
@article{singh2026strategy,
  title   = {Strategy of Inquiry: Operationalizing Discourse Theory for Learning to Ask},
  author  = {Singh, Prabhav and Stengel-Eskin, Elias and Li, Junyi Jessy},
  journal = {arXiv preprint arXiv:2612.10285},
  year    = {2026}
}
```

## License

MIT. See `LICENSE`. The datasets this code builds on (SARA v3, EviMed, Ambig-SWE) have their own licenses.
