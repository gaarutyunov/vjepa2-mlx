#!/bin/bash

# Example: Train on LeRobot PushT dataset

DATASET_TYPE=lerobot \
REPO_ID="lerobot/pusht" \
ENCODER_CHECKPOINT="weights/vjepa2_vitl.npz" \
BATCH_SIZE=4 \
NUM_EPOCHS=50 \
LEARNING_RATE=1e-4 \
OUTPUT_DIR="output_pusht_action" \
USE_WANDB=false \
VERBOSE=true \
./scripts/train_action.sh
