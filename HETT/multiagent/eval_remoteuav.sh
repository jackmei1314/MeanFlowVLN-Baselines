#!/bin/bash
# HETT evaluation on RemoteUAV with meanflowVLN success rule (inscribed-circle IoU >= 0.6).
# Usage: bash eval_remoteuav.sh
#        CHECKPOINT=../checkpoints/remoteuav/latest EVAL_EPISODE_SAMPLE_SIZE=20 bash eval_remoteuav.sh
set -e
cd "$(dirname "$0")"
HETT_ROOT="$(cd .. && pwd)"
export PYTHONPATH="$(pwd):${HETT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

PYTHON=${PYTHON:-/home/my123/anaconda3/envs/Detectron2/bin/python}
BERT_DIR=${BERT_DIR:-/home/my123/.cache/huggingface/hub/models--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594}
WEIGHTS_DIR=${WEIGHTS_DIR:-/home/my123/Documents/RemoteUAV/datasets/pretrained_weights}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export CUDA_VISIBLE_DEVICES

MAP_SIZE=${MAP_SIZE:-240}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$HETT_ROOT/checkpoints/remoteuav_c2f}
export REMOTEUAV_CHECKPOINT_DIR="$CHECKPOINT_DIR"
DEFAULT_CKPT=$CHECKPOINT_DIR/best_val_unseen
if [ ! -f "$DEFAULT_CKPT" ]; then DEFAULT_CKPT=$CHECKPOINT_DIR/latest; fi
CHECKPOINT=${CHECKPOINT:-$DEFAULT_CKPT}
EVAL_EPISODE_SAMPLE_SIZE=${EVAL_EPISODE_SAMPLE_SIZE:--1}
LANDMARK_MODE=${LANDMARK_MODE:-none}
PREDICT_ALTITUDE=${PREDICT_ALTITUDE:-1}
ALT_ARGS=()
if [ "$PREDICT_ALTITUDE" = "1" ]; then
  ALT_ARGS+=(--predict_altitude)
fi
USE_GOAL_REFINER=${USE_GOAL_REFINER:-1}
GOAL_REFINER_CROP_M=${GOAL_REFINER_CROP_M:-350}
GOAL_REFINER_TOPK=${GOAL_REFINER_TOPK:-2}
GOAL_REFINE_LOSS_WEIGHT=${GOAL_REFINE_LOSS_WEIGHT:-0.1}
GOAL_REFINER_TEACHER_FORCING=${GOAL_REFINER_TEACHER_FORCING:-0.5}
REFINER_ARGS=()
if [ "$USE_GOAL_REFINER" = "1" ]; then
  REFINER_ARGS+=(--use_goal_refiner --goal_refiner_crop_m "$GOAL_REFINER_CROP_M" --goal_refiner_topk "$GOAL_REFINER_TOPK" --goal_refine_loss_weight "$GOAL_REFINE_LOSS_WEIGHT" --goal_refiner_teacher_forcing "$GOAL_REFINER_TEACHER_FORCING")
fi

echo "HETT/RemoteUAV eval: map_size=$MAP_SIZE checkpoint=$CHECKPOINT sample=$EVAL_EPISODE_SAMPLE_SIZE"
"$PYTHON" main_remoteuav.py \
  --mode eval --batch_size "${BATCH_SIZE:-2}" --grid_size "${GRID_SIZE:-5}" --map_size "$MAP_SIZE" \
  --max_action_len "${MAX_ACTION_LEN:-20}" --move_iteration "${MOVE_ITERATION:-10}" \
  --checkpoint "$CHECKPOINT" \
  --eval_episode_sample_size "$EVAL_EPISODE_SAMPLE_SIZE" \
  --landmark_mode "$LANDMARK_MODE" \
  --altitude_loss_weight "${ALTITUDE_LOSS_WEIGHT:-0.1}" \
  "${ALT_ARGS[@]}" \
  "${REFINER_ARGS[@]}" \
  --tokenizer_path "$BERT_DIR" \
  --darknet_model_file "$WEIGHTS_DIR/yolo_v3.cfg" \
  --darknet_weight_file "$WEIGHTS_DIR/best.pt"
