#!/bin/bash
# Convert locally downloaded HF code datasets to verl parquet format.
#
# Official sources:
#   LiveCodeBench: https://huggingface.co/datasets/livecodebench/code_generation_lite
#   HumanEval:     https://huggingface.co/datasets/openai/openai_humaneval
#   Eurus-2 RL:    https://huggingface.co/datasets/PRIME-RL/Eurus-2-RL-Data
#
# Expected local layout:
#   datasets/code_task/livecodebench/code_generation_lite
#   datasets/code_task/openai/openai_humaneval
#   datasets/code_task/PRIME-RL/Eurus-2-RL-Data
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

DATA_ROOT="${DATA_ROOT:-datasets/code_task}"
OUTPUT_DIR="${OUTPUT_DIR:-datasets}"
TASKS="${TASKS:-eurus2,lcb_v6,humaneval}"
# LiveCodeBench v6 test: HF revision refs/pr/6 (2025-02+)
LCB_TEST_REVISION="${LCB_TEST_REVISION:-refs/pr/6}"

ARGS=(
    --data-root "$DATA_ROOT"
    --output-dir "$OUTPUT_DIR"
    --tasks "$TASKS"
    --lcb-path "${LCB_PATH:-livecodebench/code_generation_lite}"
    --lcb-test-revision "$LCB_TEST_REVISION"
    --humaneval-path "${HUMANEVAL_PATH:-openai/openai_humaneval}"
    --eurus2-path "${EURUS2_PATH:-PRIME-RL/Eurus-2-RL-Data}"
)


# Force hub download when local Eurus-2 parquet has the wrong schema:
#   EURUS2_PATH= TASKS=eurus2 bash scripts/run_preprocess_code_datasets.sh


python3 scripts/preprocess_code_datasets.py "${ARGS[@]}"

echo ""
echo "Done."
echo "  Train (Eurus-2 code): ${OUTPUT_DIR}/eurus2-code-train.parquet  # if TASKS includes eurus2"
echo "  Test:                 ${OUTPUT_DIR}/code/{LCB_v6,HumanEval,Eurus2_code}/test.parquet"
