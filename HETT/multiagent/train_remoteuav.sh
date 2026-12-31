#!/bin/bash
# HETT training on RemoteUAV (meanflowVLN data protocol).
# Usage: bash train_remoteuav.sh            # 1 GPU (default), 50 epochs, full train split
#        NGPUS=1 EPOCHS=1 TRAIN_EPISODE_SAMPLE_SIZE=200 bash train_remoteuav.sh   # quick smoke
set -e
cd "$(dirname "$0")"
HETT_ROOT="$(cd .. && pwd)"
export PYTHONPATH="$(pwd):${HETT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

PYTHON=${PYTHON:-/home/my123/anaconda3/envs/Detectron2/bin/python}
BERT_DIR=${BERT_DIR:-/home/my123/.cache/huggingface/hub/models--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594}
WEIGHTS_DIR=${WEIGHTS_DIR:-/home/my123/Documents/RemoteUAV/datasets/pretrained_weights}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export CUDA_VISIBLE_DEVICES

NGPUS=${NGPUS:-1}
MASTER_PORT=${MASTER_PORT:-29571}
BATCH_SIZE=${BATCH_SIZE:-2}
GRID_SIZE=${GRID_SIZE:-5}
MAX_ACTION_LEN=${MAX_ACTION_LEN:-20}
MAP_SIZE=${MAP_SIZE:-240}
EPOCHS=${EPOCHS:-50}
LR=${LR:-1e-4}
MOVE_ITERATION=${MOVE_ITERATION:-10}
LANDMARK_MODE=${LANDMARK_MODE:-none}
PREDICT_ALTITUDE=${PREDICT_ALTITUDE:-1}
ALTITUDE_LOSS_WEIGHT=${ALTITUDE_LOSS_WEIGHT:-0.1}
USE_GOAL_REFINER=${USE_GOAL_REFINER:-1}
GOAL_REFINER_CROP_M=${GOAL_REFINER_CROP_M:-350}
GOAL_REFINER_TOPK=${GOAL_REFINER_TOPK:-2}
GOAL_REFINE_LOSS_WEIGHT=${GOAL_REFINE_LOSS_WEIGHT:-0.1}
GOAL_REFINER_TEACHER_FORCING=${GOAL_REFINER_TEACHER_FORCING:-0.5}
TRAIN_EPISODE_SAMPLE_SIZE=${TRAIN_EPISODE_SAMPLE_SIZE:--1}
# episodes per val split used for the per-epoch sanity evaluation (-1 = full val)
TRAIN_EVAL_SAMPLE_SIZE=${TRAIN_EVAL_SAMPLE_SIZE:--1}
CHECKPOINT=${CHECKPOINT:-}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$HETT_ROOT/checkpoints/remoteuav_c2f}
export REMOTEUAV_CHECKPOINT_DIR="$CHECKPOINT_DIR"

EXTRA_ARGS=()
if [ -n "$CHECKPOINT" ]; then
  EXTRA_ARGS+=(--checkpoint "$CHECKPOINT")
fi
if [ "$PREDICT_ALTITUDE" = "1" ]; then
  EXTRA_ARGS+=(--predict_altitude)
fi
if [ "$USE_GOAL_REFINER" = "1" ]; then
  EXTRA_ARGS+=(--use_goal_refiner --goal_refiner_crop_m "$GOAL_REFINER_CROP_M" --goal_refiner_topk "$GOAL_REFINER_TOPK" --goal_refine_loss_weight "$GOAL_REFINE_LOSS_WEIGHT" --goal_refiner_teacher_forcing "$GOAL_REFINER_TEACHER_FORCING")
fi

echo "HETT/RemoteUAV training: ngpus=$NGPUS batch=$BATCH_SIZE map_size=$MAP_SIZE grid=$GRID_SIZE max_action_len=$MAX_ACTION_LEN epochs=$EPOCHS sample=$TRAIN_EPISODE_SAMPLE_SIZE predict_altitude=$PREDICT_ALTITUDE goal_refiner=$USE_GOAL_REFINER ckpt_dir=$CHECKPOINT_DIR"
"$PYTHON" -m torch.distributed.run --nproc_per_node="$NGPUS" --master_port="$MASTER_PORT" main_remoteuav.py \
  --mode train --world_size "$NGPUS" \
  --batch_size "$BATCH_SIZE" --grid_size "$GRID_SIZE" --max_action_len "$MAX_ACTION_LEN" --map_size "$MAP_SIZE" \
  --epochs "$EPOCHS" --learning_rate "$LR" --move_iteration "$MOVE_ITERATION" \
  --feedback student --log_every 1 --eval_every 1 \
  --train_episode_sample_size "$TRAIN_EPISODE_SAMPLE_SIZE" \
  --eval_episode_sample_size "$TRAIN_EVAL_SAMPLE_SIZE" \
  --landmark_mode "$LANDMARK_MODE" \
  --altitude_loss_weight "$ALTITUDE_LOSS_WEIGHT" \
  --tokenizer_path "$BERT_DIR" \
  --darknet_model_file "$WEIGHTS_DIR/yolo_v3.cfg" \
  --darknet_weight_file "$WEIGHTS_DIR/best.pt" \
  "${EXTRA_ARGS[@]}"
