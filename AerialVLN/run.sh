#!/bin/bash
set -e

# Usage:
#   bash run.sh eval [CKPT]   # Evaluate checkpoint (default: ../weights/AerialVLN/best_val_unseen)
#   bash run.sh train         # Train AerialVLN from scratch

MODE="${1:-eval}"
GPU_ID="${GPU_ID:-0}"
DATASET_DIR="${DATASET_DIR:-../../datasets}"
EVAL_SPLITS="${EVAL_SPLITS:-val_seen,val_unseen,t_unseen}"
DEFAULT_CKPT="../weights/AerialVLN/best_val_unseen"

COMMON_ARGS="
  --root_dir ${DATASET_DIR}
  --dataset_type traj
  --world_size 1
  --seed 0
  --device_id 0
  --feedback student
  --max_action_len 10
  --max_instr_len 100
  --iou_thresheld 0.6
  --ml_weight 0.2
  --dropout_full_connect 0.1
  --dropout_transformer_encoder 0.1
  --nss_w 0.1
  --nss_r 0
  --end_epoch 150
  --warmup_epochs 10
  --min_lr 1e-6
  --lr 1e-5
  --batch_size 4
  --optim adamW
  --accumulation_steps 1
  --demb 256
  --vision_demb 512
  --encoder_heads 12
"

if [ "${MODE}" = "eval" ]; then
    CKPT="${2:-${DEFAULT_CKPT}}"
    CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py \
        --output_dir ./logs_eval \
        --resume_file "${CKPT}" \
        --eval_splits "${EVAL_SPLITS}" \
        --inference \
        ${COMMON_ARGS}
elif [ "${MODE}" = "train" ]; then
    CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py \
        --output_dir ./logs_train \
        ${COMMON_ARGS}
else
    echo "Unknown mode: ${MODE}. Use 'eval' or 'train'."
    exit 1
fi
