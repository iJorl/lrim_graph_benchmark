#!/bin/bash

# Usage: ./lrim_cleanup.sh TARGET_FOLDER
# Example: ./lrim_cleanup.sh collected_data

TARGET="lrim_generated_data"

echo "========================================="
echo "LRIM Dataset Cleanup and Collection"
echo "========================================="
echo ""

# Step 1: Run lrim_check.sh to process any incomplete folders
echo "Step 1: Checking for missing .pt files..."
echo "-----------------------------------------"
./lrim_check.sh

if [ $? -ne 0 ]; then
    echo "Error: lrim_check.sh failed"
    exit 1
fi

echo ""
echo "Step 2: Gathering all .pt files..."
echo "-----------------------------------------"
./lrim_gather_datasets.sh "$TARGET"

if [ $? -ne 0 ]; then
    echo "Error: lrim_gather_datasets.sh failed"
    exit 1
fi

echo ""
echo "========================================="
echo "Cleanup and collection complete!"
echo "========================================="
