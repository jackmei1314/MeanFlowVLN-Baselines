#!/bin/bash
set -e

# Usage:
#   bash run.sh eval [CKPT]   # Evaluate HETT (default: ../weights/HETT/best_val_unseen)
#   bash run.sh train         # Train HETT on HA-DenseVLN

MODE="${1:-eval}"
GPU_ID="${GPU_ID:-0}"
DATASET_DIR="${DATASET_DIR:-../../datasets}"
WEIGHTS_DIR="${WEIGHTS_DIR:-../weights/pretrained_weights}"
DEFAULT_CKPT="../weights/HETT/best_val_unseen"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export REMOTE_UAV_ROOT="$(cd "${SCRIPT_DIR}" && cd "${DATASET_DIR}" && pwd)"
export REMOTE_UAV_DATASET_TYPE="${DATASET_TYPE:-traj}"
export PYTHONPATH="${SCRIPT_DIR}/multiagent:${SCRIPT_DIR}${PYTHONPATH:+:$PYTHONPATH}"

cd "${SCRIPT_DIR}/multiagent"

if [ "${MODE}" = "eval" ]; then
    CKPT="${2:-${SCRIPT_DIR}/${DEFAULT_CKPT}}"
    CUDA_VISIBLE_DEVICES=${GPU_ID} python main_remoteuav.py \
        --mode eval \
        --batch_size "${BATCH_SIZE:-2}" \
        --grid_size "${GRID_SIZE:-5}" \
        --map_size "${MAP_SIZE:-240}" \
        --max_action_len "${MAX_ACTION_LEN:-20}" \
        --move_iteration "${MOVE_ITERATION:-10}" \
        --checkpoint "${CKPT}" \
        --eval_episode_sample_size "${EVAL_EPISODE_SAMPLE_SIZE:--1}" \
        --landmark_mode none \
        --predict_altitude \
        --altitude_loss_weight 0.1 \
        --tokenizer_path "${BERT_DIR:-bert-base-uncased}" \
        --darknet_model_file "${SCRIPT_DIR}/${WEIGHTS_DIR}/yolo_v3.cfg" \
        --darknet_weight_file "${SCRIPT_DIR}/${WEIGHTS_DIR}/best.pt"
elif [ "${MODE}" = "train" ]; then
    export REMOTEUAV_CHECKPOINT_DIR="${CHECKPOINT_DIR:-${SCRIPT_DIR}/checkpoints/remoteuav}"
    CUDA_VISIBLE_DEVICES=${GPU_ID} python -m torch.distributed.run \
        --nproc_per_node="${NGPUS:-1}" \
        --master_port="${MASTER_PORT:-29571}" \
        main_remoteuav.py \
        --mode train \
        --world_size "${NGPUS:-1}" \
        --batch_size "${BATCH_SIZE:-2}" \
        --grid_size "${GRID_SIZE:-5}" \
        --max_action_len "${MAX_ACTION_LEN:-20}" \
        --map_size "${MAP_SIZE:-240}" \
        --epochs "${EPOCHS:-50}" \
        --learning_rate "${LR:-1e-4}" \
        --move_iteration "${MOVE_ITERATION:-10}" \
        --feedback student \
        --log_every 1 \
        --eval_every 1 \
        --train_episode_sample_size "${TRAIN_EPISODE_SAMPLE_SIZE:--1}" \
        --eval_episode_sample_size "${TRAIN_EVAL_SAMPLE_SIZE:--1}" \
        --landmark_mode none \
        --predict_altitude \
        --altitude_loss_weight 0.1 \
        --tokenizer_path "${BERT_DIR:-bert-base-uncased}" \
        --darknet_model_file "${SCRIPT_DIR}/${WEIGHTS_DIR}/yolo_v3.cfg" \
        --darknet_weight_file "${SCRIPT_DIR}/${WEIGHTS_DIR}/best.pt"
else
    echo "Unknown mode: ${MODE}. Use 'eval' or 'train'."
    exit 1
fi
