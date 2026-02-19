#!/bin/bash

# Check if results directory is provided
if [ -z "$1" ]; then
    echo "Usage: $0 <results_dir> [size]"
    echo "Example: $0 results/sample_config-faef36ee"
    echo "Example: $0 results/sample_config-faef36ee 64"
    exit 1
fi

RESULTS_DIR="$1"
SIZE="$2"  # Optional: dataset size override (e.g., 16, 32, 64, 128, 256)

# Check if results directory exists
if [ ! -d "$RESULTS_DIR" ]; then
    echo "✗ Results directory not found: $RESULTS_DIR"
    exit 1
fi

echo "========================================="
echo "Running inference"
echo "========================================="
echo "Results directory: $RESULTS_DIR"
echo ""

# Find the latest checkpoint
LATEST_CKPT=$(ls -v "$RESULTS_DIR"/*/ckpt/*.ckpt 2>/dev/null | tail -1)

if [ -z "$LATEST_CKPT" ]; then
    echo "✗ No checkpoint found in $RESULTS_DIR"
    exit 1
fi

echo "Using checkpoint: $LATEST_CKPT"

# Remove posenc_GPSE tag section from the config
CONFIG_FILE="$RESULTS_DIR/config.yaml"
echo "Modifying config file: $CONFIG_FILE"

# Matches lines like: "tag: '1.0'" with any leading/trailing spaces
pattern="^[[:space:]]*tag:[[:space:]]*'1\.0'[[:space:]]*$"

# Count matches first
count=$(grep -E -c "$pattern" "$CONFIG_FILE" || true)

if [ "$count" -gt 0 ]; then
  # Delete matching lines in place
  sed -i -E "/$pattern/d" "$CONFIG_FILE"
  echo "Removed $count line(s) matching: tag: '1.0'"
else
  echo "No matching \"tag: '1.0'\" line found — nothing to remove."
fi

#make sure config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "✗ Config file not found: $CONFIG_FILE"
    exit 1
fi

echo "Running inference..."
echo ""

# Build dataset and out_dir override if size is specified
DATASET_OVERRIDE=""
if [ -n "$SIZE" ]; then
    MODEL_NAME=$(basename "$RESULTS_DIR")
    DATASET_OVERRIDE="dataset.name lrim_${SIZE}_0.6_10k out_dir results/table_sizes_${SIZE}/${MODEL_NAME}"
    echo "Dataset override: lrim_${SIZE}_0.6_10k"
    echo "Output dir override: results/table_sizes_${SIZE}/${MODEL_NAME}"
fi

apptainer exec --nv -B $(pwd):/workspace --pwd /workspace lrim_train_env.sif \
    python3.9 main.py --cfg "$CONFIG_FILE" train.mode inference-only pretrained_exact.model_dir "$LATEST_CKPT" wandb.use False $DATASET_OVERRIDE

# Write dataset.txt to track which dataset was used
MODEL_NAME=$(basename "$RESULTS_DIR")
if [ -n "$SIZE" ]; then
    TEST_DIR=$(find "results/table_sizes_${SIZE}/$MODEL_NAME" -type d -name "test" 2>/dev/null | head -1)
else
    TEST_DIR=$(find "results/$MODEL_NAME" -type d -name "test" 2>/dev/null | head -1)
fi
if [ -d "$TEST_DIR" ]; then
    if [ -n "$SIZE" ]; then
        echo "lrim_${SIZE}_0.6_10k" > "$TEST_DIR/dataset.txt"
    else
        # Extract dataset name from config
        DATASET_NAME=$(grep "^  name:" "$CONFIG_FILE" | head -1 | awk '{print $2}')
        echo "$DATASET_NAME" > "$TEST_DIR/dataset.txt"
    fi
    echo "Wrote dataset marker: $TEST_DIR/dataset.txt"
fi

echo ""
echo "Inference complete!"
