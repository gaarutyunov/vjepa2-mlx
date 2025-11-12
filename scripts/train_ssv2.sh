#!/bin/bash
# Training script for SSv2 classifier with sensible defaults

# Default paths (update these to match your setup)
VIDEOS_DIR="${VIDEOS_DIR:-videos/20bn-something-something-v2}"
LABELS_DIR="${LABELS_DIR:-videos/labels}"
WEIGHTS_PATH="${WEIGHTS_PATH:-weights/vitl_mlx.safetensors}"
OUTPUT_DIR="${OUTPUT_DIR:-output_ssv2_classifier}"

# Training configuration
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
LEARNING_RATE="${LEARNING_RATE:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-1000}"

# Dataset configuration
SUBSET_SIZE="${SUBSET_SIZE:-}"  # Leave empty for full dataset
FRAMES_PER_CLIP="${FRAMES_PER_CLIP:-16}"
RESOLUTION="${RESOLUTION:-224}"

# Model configuration
NUM_PROBE_BLOCKS="${NUM_PROBE_BLOCKS:-1}"
NUM_HEADS="${NUM_HEADS:-16}"

# Wandb configuration
USE_WANDB="${USE_WANDB:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-vjepa2-ssv2-classifier}"

# Construct the command
CMD="python train_ssv2_classifier.py \
    --videos-dir $VIDEOS_DIR \
    --labels-dir $LABELS_DIR \
    --pretrained-weights $WEIGHTS_PATH \
    --output-dir $OUTPUT_DIR \
    --batch-size $BATCH_SIZE \
    --num-epochs $NUM_EPOCHS \
    --learning-rate $LEARNING_RATE \
    --weight-decay $WEIGHT_DECAY \
    --gradient-accumulation-steps $GRADIENT_ACCUMULATION_STEPS \
    --save-every-steps $SAVE_EVERY_STEPS \
    --frames-per-clip $FRAMES_PER_CLIP \
    --resolution $RESOLUTION \
    --num-probe-blocks $NUM_PROBE_BLOCKS \
    --num-heads $NUM_HEADS"

# Add subset size if specified
if [ -n "$SUBSET_SIZE" ]; then
    CMD="$CMD --subset-size $SUBSET_SIZE"
fi

# Add wandb if enabled
if [ "$USE_WANDB" = "true" ]; then
    CMD="$CMD --use-wandb --wandb-project $WANDB_PROJECT"
fi

# Add verbose flag if requested
if [ "$VERBOSE" = "true" ]; then
    CMD="$CMD --verbose"
fi

echo "Running command:"
echo "$CMD"
echo ""

# Run the training
eval $CMD
