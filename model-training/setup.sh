#!/bin/bash

echo "========================================="
echo "LRIM Training Environment Setup"
echo "========================================="
echo ""

# Ensure helper scripts are executable
chmod +x run_training.sh run_inference.sh verify_checkpoints.sh

# Step 1: Build container
echo "Step 1: Building container image"
echo "-----------------------------------------"

if [ -f "lrim_train_env.sif" ]; then
    echo "Container image 'lrim_train_env.sif' already exists."
    read -t 10 -p "Do you want to rebuild it? (y/N, default N in 10s): " rebuild
    if [ $? -gt 128 ]; then
        echo ""
        echo "Timeout reached. Using default (N)."
        rebuild="n"
    fi
    if [[ ! "$rebuild" =~ ^[Yy]$ ]]; then
        echo "Skipping build."
        echo ""
    else
        echo "Removing old container..."
        rm lrim_train_env.sif
    fi
fi

if [ ! -f "lrim_train_env.sif" ]; then
    echo "Building container image..."
    echo "This may take 15-30 minutes (downloads CUDA base + installs PyTorch)..."
    echo ""

    if command -v apptainer &> /dev/null; then
        apptainer build lrim_train_env.sif lrim_train_env.def

        if [ $? -eq 0 ]; then
            echo ""
            echo "✓ Container built successfully: lrim_train_env.sif"
        else
            echo ""
            echo "✗ Container build failed"
            exit 1
        fi
    else
        echo "✗ Apptainer not found"
        echo "Please install Apptainer to build the container"
        exit 1
    fi
fi

# Step 2: Start training
echo ""
echo "Step 2: Starting training with sample_config"
echo "-----------------------------------------"

./run_training.sh lrim_configs/sample_config.yaml

# Step 3: Run inference
echo ""
echo "Step 3: Running inference with trained model"
echo "-----------------------------------------"

# Find the results directory (most recent sample_config run)
RESULTS_DIR=$(ls -td results/sample_config-* 2>/dev/null | head -1)

if [ -z "$RESULTS_DIR" ]; then
    echo "✗ No results directory found for sample_config"
    exit 1
fi

./run_inference.sh "$RESULTS_DIR"

echo ""
echo "========================================="
echo "Setup Complete!"
echo "========================================="