#!/bin/bash

# Check if config path is provided
if [ -z "$1" ]; then
    echo "Usage: $0 <config_path> [additional_args...]"
    echo "Example: $0 lrim_configs/sample_config.yaml"
    echo "Example: $0 lrim_configs/sample_config.yaml seed 200 optim.max_epoch 100"
    exit 1
fi

CONFIG_PATH="$1"
shift  # Remove first argument, keep the rest

# Check if config file exists
if [ ! -f "$CONFIG_PATH" ]; then
    echo "✗ Config file not found: $CONFIG_PATH"
    exit 1
fi

echo "========================================="
echo "Starting training"
echo "========================================="
echo "Config: $CONFIG_PATH"
if [ $# -gt 0 ]; then
    echo "Additional args: $@"
fi
echo ""

apptainer exec --nv -B $(pwd):/workspace --pwd /workspace lrim_train_env.sif \
    python3.9 main.py --cfg "$CONFIG_PATH" "$@"

echo ""
echo "Training complete!"
