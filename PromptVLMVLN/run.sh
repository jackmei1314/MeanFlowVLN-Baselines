#!/bin/bash
set -e

# Usage:
#   bash run.sh eval deepseek [EXTRA_ARGS...]   # Zero-shot evaluation with DeepSeek VLM API
#   bash run.sh eval qwen [EXTRA_ARGS...]       # Zero-shot evaluation with Qwen VLM API
#
# Environment variables:
#   DATASET_DIR   Dataset root (default: ../../datasets)
#   VLM_SPLIT     Split to evaluate: val_seen | val_unseen | t_unseen (default: val_unseen)
#   DEEPSEEK_API_KEY / DASHSCOPE_API_KEY (for API calls)

MODE="${1:-eval}"
MODEL="${2:-deepseek}"
shift 2 2>/dev/null || true

DATASET_DIR="${DATASET_DIR:-../../datasets}"
DATASET_TYPE="${DATASET_TYPE:-traj}"
VLM_SPLIT="${VLM_SPLIT:-val_unseen}"

if [ "${MODE}" != "eval" ]; then
    echo "PromptVLMVLN is a zero-shot VLM baseline (eval only). Use: bash run.sh eval [deepseek|qwen]"
    exit 1
fi

python eval_promptvlm.py \
    --root_dir "${DATASET_DIR}" \
    --dataset_type "${DATASET_TYPE}" \
    --nav_model "${MODEL}" \
    --vlm_split "${VLM_SPLIT}" \
    "$@"
