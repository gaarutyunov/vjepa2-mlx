#!/bin/bash
# Wrapper script to run multithreaded SSv2 evaluation

# Default values
NUM_WORKERS=${NUM_WORKERS:-10}
SUBSET_SIZE=${SUBSET_SIZE:-}
LOG_LEVEL=${LOG_LEVEL:-INFO}

# Project paths
VIDEOS_DIR="videos/20bn-something-something-v2"
TEST_CSV="videos/labels/test-answers.csv"
LABELS_JSON="videos/labels/labels.json"
ENCODER_WEIGHTS="weights/vitl_mlx.safetensors"
CLASSIFIER_WEIGHTS="output_ssv2_classifier/best_classifier.safetensors"
OUTPUT_DIR="evaluation_results"

# Build command
CMD="python3 evaluate_ssv2_multithreaded.py \
    --videos-dir $VIDEOS_DIR \
    --test-csv $TEST_CSV \
    --labels-json $LABELS_JSON \
    --encoder-weights $ENCODER_WEIGHTS \
    --classifier-weights $CLASSIFIER_WEIGHTS \
    --output-dir $OUTPUT_DIR \
    --num-workers $NUM_WORKERS \
    --log-level $LOG_LEVEL"

# Add subset size if specified
if [ ! -z "$SUBSET_SIZE" ]; then
    CMD="$CMD --subset-size $SUBSET_SIZE"
fi

echo "Running multithreaded evaluation..."
echo "Workers: $NUM_WORKERS"
echo "Log level: $LOG_LEVEL"
if [ ! -z "$SUBSET_SIZE" ]; then
    echo "Subset size: $SUBSET_SIZE"
fi
echo ""

# Run with conda environment
conda run -n vjepa2-mlx $CMD
