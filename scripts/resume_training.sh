#!/bin/bash
# Helper script to resume training from the latest checkpoint

# Check if output directory is provided
OUTPUT_DIR="${1:-output_ssv2_classifier}"

if [ ! -d "$OUTPUT_DIR" ]; then
    echo "Error: Output directory '$OUTPUT_DIR' not found"
    echo "Usage: $0 [output_directory]"
    exit 1
fi

# Find the latest step checkpoint
LATEST_CHECKPOINT=$(ls -t "$OUTPUT_DIR"/classifier_step_*.safetensors 2>/dev/null | head -1)

if [ -z "$LATEST_CHECKPOINT" ]; then
    echo "Error: No step checkpoints found in '$OUTPUT_DIR'"
    echo "Looking for files matching: classifier_step_*.safetensors"
    exit 1
fi

echo "Found latest checkpoint: $LATEST_CHECKPOINT"

# Extract step number from filename
STEP=$(basename "$LATEST_CHECKPOINT" | sed 's/classifier_step_\([0-9]*\).safetensors/\1/')
echo "Resuming from step: $STEP"

# Get other configuration from environment or use defaults
VIDEOS_DIR="${VIDEOS_DIR:-videos/20bn-something-something-v2}"
LABELS_DIR="${LABELS_DIR:-videos/labels}"
WEIGHTS_PATH="${WEIGHTS_PATH:-videos/weights/vitl_mlx.safetensors}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-10}"
LEARNING_RATE="${LEARNING_RATE:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-1000}"
FRAMES_PER_CLIP="${FRAMES_PER_CLIP:-16}"
RESOLUTION="${RESOLUTION:-224}"
NUM_PROBE_BLOCKS="${NUM_PROBE_BLOCKS:-1}"
NUM_HEADS="${NUM_HEADS:-16}"
USE_WANDB="${USE_WANDB:-false}"
WANDB_PROJECT="${WANDB_PROJECT:-vjepa2-ssv2-classifier}"

# Construct the command
CMD="python train_ssv2_classifier.py \
    --videos-dir $VIDEOS_DIR \
    --labels-dir $LABELS_DIR \
    --pretrained-weights $WEIGHTS_PATH \
    --output-dir $OUTPUT_DIR \
    --resume-from $LATEST_CHECKPOINT \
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

# Add wandb if enabled
if [ "$USE_WANDB" = "true" ]; then
    CMD="$CMD --use-wandb --wandb-project $WANDB_PROJECT"
fi

# Add verbose flag if requested
if [ "$VERBOSE" = "true" ]; then
    CMD="$CMD --verbose"
fi

echo ""
echo "Resuming training with command:"
echo "$CMD"
echo ""

# Run the training
eval $CMD
