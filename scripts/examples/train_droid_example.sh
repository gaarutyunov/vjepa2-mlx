#!/bin/bash

# Example: Train on DROID dataset

DATASET_TYPE=droid \
TRAIN_FILE="data/droid/train_trajectories.txt" \
VAL_FILE="data/droid/val_trajectories.txt" \
DATA_DIR="data/droid" \
CAMERA_VIEWS="left_mp4_path right_mp4_path" \
CAMERA_FRAME=true \
ENCODER_CHECKPOINT="weights/vjepa2_vitl.npz" \
BATCH_SIZE=4 \
NUM_EPOCHS=100 \
LEARNING_RATE=1e-4 \
OUTPUT_DIR="output_droid_action" \
USE_WANDB=false \
VERBOSE=true \
./scripts/train_action.sh
