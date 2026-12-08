#!/usr/bin/env bash
# Builds SARA-Ask from data/sara_v3 into data/sara_ask. Run from anywhere; needs swipl, and an LLM
# endpoint configured in .env for the opener rewriting step.
#
#   environments/sara_ask/build/build.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."

OUT_DIR="data/sara_ask"
MAX_INJECTIONS_PER_CASE="${MAX_INJECTIONS_PER_CASE:-34}"
MAX_MERGES_PER_CASE="${MAX_MERGES_PER_CASE:-15}"
EVAL_FRACTION="${EVAL_FRACTION:-0.10}"

if [ ! -d data/sara_v3/cases ]; then
    echo "ERROR: data/sara_v3/cases not found - download SARA v3 first (see environments/sara_ask/README.md)." >&2
    exit 1
fi
if [ -e "$OUT_DIR/cases" ]; then
    echo "ERROR: $OUT_DIR/cases already exists - remove $OUT_DIR yourself if you really mean to rebuild." >&2
    exit 1
fi

echo "=== 1/6 pattern library ==="
python3 environments/sara_ask/build/pattern_library.py

echo "=== 2/6 reachability audit ==="
python3 environments/sara_ask/build/reachability_audit.py

echo "=== 3/6 seed selection (openers, LLM-naturalized) ==="
python3 environments/sara_ask/build/seed_selection.py --naturalize

echo "=== 4/6 compose cases and write dataset ==="
python3 environments/sara_ask/build/build_dataset.py --naturalize --output-dir "$OUT_DIR" \
    --max-injections-per-case "$MAX_INJECTIONS_PER_CASE" --max-merges-per-case "$MAX_MERGES_PER_CASE"

echo "=== 5/6 essential facts ==="
python3 environments/sara_ask/ablation.py --all-cases
python3 environments/sara_ask/ablation.py --cases-dir "$OUT_DIR/cases" --cache-path "$OUT_DIR/essential_facts.json" --force

echo "=== 6/6 train/test/test_subset split ==="
python3 environments/sara_ask/build/build_split.py --dataset-dir "$OUT_DIR" --eval-fraction "$EVAL_FRACTION"

echo "=== done: $OUT_DIR ==="
