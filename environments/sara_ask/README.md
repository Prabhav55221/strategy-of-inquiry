# SARA-Ask

SARA-Ask turns the numerical tax cases of SARA v3 into a conversational task. A user simulator holds the fact sheet,
the agent sees only an opener, and a Prolog solver tells us which facts are essential to the gold tax amount. This
folder holds the SARA v3 loader and solver wrapper (`data.py`, `ablation.py`) and the build pipeline (`build/`).
The construction is described in the paper's appendix, "Environment Construction".

## Requirements

- SWI-Prolog (`swipl` on your PATH). The solver is called once per fact per case.
- Python dependencies from the top-level `requirements.txt`.
- An LLM key in `.env` (see the top-level README). Only the opener rewriting step uses it.

## Get SARA v3

SARA v3 is from Holzenberger and Van Durme (2023), "Connecting Symbolic Statutory Reasoning with Legal Information
Extraction", NLLP Workshop: <https://aclanthology.org/2023.nllp-1.12/>. Download the SARA v3 release linked from the
paper and put it at `data/sara_v3/`, so that you have:

```
data/sara_v3/
  cases/                 tax_case_*.pl and the entailment cases
  statutes/source/       section* (statute text)
  statutes/prolog/       the statutes as Prolog
  splits/                train and test id lists
```

The SARA releases are also listed at <https://nlp.jhu.edu/law/>. The build reads `splits/train` and the case and
statute files in the layout above.

## Build

Run from anywhere:

```
environments/sara_ask/build/build.sh
```

This runs the following steps in order, and everything is written to `data/sara_ask/`:

| step | script | produces |
|---|---|---|
| 1 | `build/pattern_library.py` | `pattern_library.json`: ground-fact patterns harvested from the entailment cases, each checked to change some case's answer |
| 2 | `build/reachability_audit.py` | `reachability_audit.json`: which predicates can be injected into a case so that the gold amount moves |
| 3 | `build/seed_selection.py --naturalize` | `seed_selection.json`: one or two facts per base case as an opener, checked not to leak the answer, then rewritten as natural speech (LLM call) |
| 4 | `build/build_dataset.py` | `cases/*.pl` and `metadata.json`: base cases plus composed cases (injection and merging), with openers |
| 5 | `ablation.py` | `sara_v3_essential_facts.json` (for the base cases) and `essential_facts.json` (for SARA-Ask): per case, the facts whose removal changes the gold amount |
| 6 | `build/build_split.py` | `split.json` with `train`, `test`, `test_subset` |

The caps on composed cases per base case (34 injections, 15 merges) can be changed with `MAX_INJECTIONS_PER_CASE` and
`MAX_MERGES_PER_CASE`. `build.sh` refuses to run if `data/sara_ask/cases` already exists.

## Expected counts

| split | cases |
|---|---|
| train | 1553 |
| test | 523 |
| test_subset | 106 |

`test_subset` is part of `test`. It is built from four base cases (`tax_case_29`, `tax_case_65`, `tax_case_67`,
`tax_case_70`) and is used for the ablations, the prompting ablations and pass@k. The other 417 test cases come from 16
other base cases. Train and test never share a base case, and base cases linked by a merge stay together.

## A note on rebuilding

Step 3 rewrites each opener with an LLM (`gpt-4.1-mini` by default), so a rebuild gives openers that differ in
wording from the ones used in the paper. The other steps use fixed random seeds, but expect a dataset close to, not
identical to, the paper's.
