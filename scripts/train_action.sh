#!/bin/bash

# Universal action-conditioned training script wrapper
# Supports both DROID and LeRobot datasets

set -e

# Default values
DATASET_TYPE="${DATASET_TYPE:-lerobot}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-100}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
FINAL_LR="${FINAL_LR:-1e-6}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-10}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
NUM_FRAMES="${NUM_FRAMES:-16}"
RESOLUTION="${RESOLUTION:-224}"
FRAMESKIP="${FRAMESKIP:-2}"
PRED_DEPTH="${PRED_DEPTH:-6}"
PRED_EMBED_DIM="${PRED_EMBED_DIM:-384}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-1000}"
OUTPUT_DIR="${OUTPUT_DIR:-output_action_training}"
USE_WANDB="${USE_WANDB:-false}"
WANDB_PROJECT="${WANDB_PROJECT:-vjepa2-mlx-action}"
VERBOSE="${VERBOSE:-false}"

# Build command
CMD="python train_action_universal.py"

# Dataset type
CMD="$CMD --dataset-type $DATASET_TYPE"

# DROID-specific arguments
if [ ! -z "$TRAIN_FILE" ]; then
    CMD="$CMD --train-file $TRAIN_FILE"
fi
if [ ! -z "$VAL_FILE" ]; then
    CMD="$CMD --val-file $VAL_FILE"
fi
if [ ! -z "$DATA_DIR" ]; then
    CMD="$CMD --data-dir $DATA_DIR"
fi
if [ ! -z "$CAMERA_VIEWS" ]; then
    CMD="$CMD --camera-views $CAMERA_VIEWS"
fi
if [ "$CAMERA_FRAME" = "true" ]; then
    CMD="$CMD --camera-frame"
fi

# LeRobot-specific arguments
if [ ! -z "$REPO_ID" ]; then
    CMD="$CMD --repo-id $REPO_ID"
fi
if [ ! -z "$TRAIN_EPISODES" ]; then
    CMD="$CMD --train-episodes $TRAIN_EPISODES"
fi
if [ ! -z "$VAL_EPISODES" ]; then
    CMD="$CMD --val-episodes $VAL_EPISODES"
fi
if [ ! -z "$STATE_KEY" ]; then
    CMD="$CMD --state-key $STATE_KEY"
fi
if [ ! -z "$ACTION_KEY" ]; then
    CMD="$CMD --action-key $ACTION_KEY"
fi
if [ "$USE_DELTA_ACTIONS" = "true" ]; then
    CMD="$CMD --use-delta-actions"
fi

# Model arguments
if [ ! -z "$ENCODER_CHECKPOINT" ]; then
    CMD="$CMD --encoder-checkpoint $ENCODER_CHECKPOINT"
fi
if [ ! -z "$PREDICTOR_CHECKPOINT" ]; then
    CMD="$CMD --predictor-checkpoint $PREDICTOR_CHECKPOINT"
fi
CMD="$CMD --num-frames $NUM_FRAMES"
CMD="$CMD --resolution $RESOLUTION"
CMD="$CMD --frameskip $FRAMESKIP"
CMD="$CMD --pred-depth $PRED_DEPTH"
CMD="$CMD --pred-embed-dim $PRED_EMBED_DIM"
if [ "$USE_EXTRINSICS" = "true" ]; then
    CMD="$CMD --use-extrinsics"
fi

# Training arguments
CMD="$CMD --batch-size $BATCH_SIZE"
CMD="$CMD --num-epochs $NUM_EPOCHS"
CMD="$CMD --lr $LEARNING_RATE"
CMD="$CMD --final-lr $FINAL_LR"
CMD="$CMD --warmup-epochs $WARMUP_EPOCHS"
CMD="$CMD --weight-decay $WEIGHT_DECAY"
CMD="$CMD --save-every-steps $SAVE_EVERY_STEPS"

# Output arguments
CMD="$CMD --output-dir $OUTPUT_DIR"
if [ "$USE_WANDB" = "true" ]; then
    CMD="$CMD --use-wandb"
fi
CMD="$CMD --wandb-project $WANDB_PROJECT"
if [ ! -z "$WANDB_RUN_NAME" ]; then
    CMD="$CMD --wandb-run-name $WANDB_RUN_NAME"
fi
if [ "$VERBOSE" = "true" ]; then
    CMD="$CMD --verbose"
fi

# Print and run command
echo "Running: $CMD"
echo ""
eval $CMD
