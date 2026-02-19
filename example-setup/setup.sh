#!/bin/bash

echo "========================================="
echo "LRIM Model Training Setup"
echo "========================================="
echo ""

# Check if container already exists
if [ -f "training_image.sif" ]; then
    echo "Container image 'training_image.sif' already exists."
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
        rm training_image.sif
    fi
fi

# Build container if it doesn't exist
if [ ! -f "training_image.sif" ]; then
    echo "Building container image..."
    echo "This may take 5-10 minutes..."
    echo ""
    
    if command -v apptainer &> /dev/null; then
        apptainer build training_image.sif training_image.def
        
        if [ $? -eq 0 ]; then
            echo ""
            echo "✓ Container built successfully: training_image.sif"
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

echo ""
echo "========================================="
echo "Running Training"
echo "========================================="
echo ""

# Run the training with current directory bound to /workspace
# This allows the container to access local data files and save outputs
apptainer run --bind $(pwd):/workspace --pwd /workspace training_image.sif

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Training completed successfully!"
else
    echo ""
    echo "✗ Training failed"
    exit 1
fi
