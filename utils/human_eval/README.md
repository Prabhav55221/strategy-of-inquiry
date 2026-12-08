# Human evaluation of steps

Annotators tag individual agent steps (a question or a lookup) from Naive and SOI conversations on SARA-Ask and
EviMed-Derm. Tags: Wrong target, Redundant, Irrelevant, Hard to answer. Instructions for annotators are in
`ui/instructions.md`. All files below live under `results/human_eval/`.

1. Build the items from the Qwen3-8B Naive and SOI runs:

   ```
   python utils/human_eval/build_items.py --model qwen3-8b --soi-model qwen3-8b-soi
   ```

   This writes `items.json` and `statutes.json`.

2. Run the annotation app. Annotators log in with users from `.streamlit/secrets.toml`; a user with `highlights = true`
   sees the LLM judge's spans as hints and is saved under `annotations/hinted/`, any other user under
   `annotations/plain/`.

   ```
   pip install -r utils/human_eval/ui/requirements.txt
   streamlit run utils/human_eval/ui/app.py
   ```

   ```toml
   [users.alice]
   password = "..."
   highlights = false
   ```

3. Run the LLM judge (writes `annotations/llm/<model>.json`; use `--n-items 3` first to inspect):

   ```
   python utils/human_eval/llm_annotate.py --model gpt-6-luna
   ```

   Run it before the hinted group, since the hints come from `annotations/llm/gpt-6-luna.json`.

4. Compute tag rates and agreement for the hinted and plain groups, each with the LLM judge:

   ```
   python utils/human_eval/tag_rates.py [--exclude NAME ...]
   ```

   Figures go to `results/figures/human_eval_tags_{plain,hinted}.{pdf,png}`, and tables to
   `results/tables/human_eval_{plain,hinted}_{tag_rates,agreement}.md`. Annotators are anonymized as A1, A2, ...
   Each rater is scored on the items that all raters of that comparison completed.
