#!/bin/bash
set -e

# Usage (recommended conda env: swiftvln-runner for eval, swiftvln-train for train):
#   bash run.sh eval [ADAPTER_DIR]   # Evaluate SatNav/SwiftVLN LoRA (default: ../weights/SatNav/checkpoint-7584)
#   bash run.sh train                # Train SatNav/SwiftVLN 7-action LoRA
#
# Environment variables:
#   GPU_ID       GPU index (default: 0)
#   SPLIT        val_seen | val_unseen | t_unseen (default: val_unseen)
#   BASE_MODEL   Base Qwen2.5-VL-3B SatNav model path or HF repo
#                (default: Eku127/swiftvln-satnav-3b-1ep-f32s4-overlap0-pf-h8-pool-s2-noembed)

MODE="${1:-eval}"
GPU_ID="${GPU_ID:-0}"
SPLIT="${SPLIT:-val_unseen}"
DEFAULT_ADAPTER="../weights/SatNav/checkpoint-7584"
BASE_MODEL="${BASE_MODEL:-Eku127/swiftvln-satnav-3b-1ep-f32s4-overlap0-pf-h8-pool-s2-noembed}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}/src:${SCRIPT_DIR}/third_party/SatNav${PYTHONPATH:+:$PYTHONPATH}"

if [ "${MODE}" = "eval" ]; then
    ADAPTER="${2:-${DEFAULT_ADAPTER}}"
    CUDA_VISIBLE_DEVICES=${GPU_ID} python output/eval_trajnew_lora.py \
        --model "${BASE_MODEL}" \
        --adapter "${ADAPTER}" \
        --split "${SPLIT}" \
        --env-type satnav7 \
        --output-dir "./logs_eval_${SPLIT}" \
        "${@:3}"
elif [ "${MODE}" = "train" ]; then
    export MODEL="${BASE_MODEL}"
    export ENV_TYPE="${ENV_TYPE:-satnav7}"
    export EPOCHS="${EPOCHS:-10}"
    export BATCH="${BATCH:-8}"
    export LR="${LR:-1e-4}"
    export LORA_RANK="${LORA_RANK:-64}"
    export LORA_ALPHA="${LORA_ALPHA:-128}"
    CUDA_VISIBLE_DEVICES=${GPU_ID} bash output/train_trajnew_lora.sh "${@:2}"
else
    echo "Unknown mode: ${MODE}. Use 'eval' or 'train'."
    exit 1
fi
