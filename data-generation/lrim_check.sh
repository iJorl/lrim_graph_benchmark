#!/bin/bash

# Usage: ./lrim_check.sh lrim_gen
# Example: ./lrim_check.sh lrim_gen

INPUT_FOLDER="lrim_gen"

# Check if the input folder exists
if [ ! -d "$INPUT_FOLDER" ]; then
    echo "ERROR: Folder '$INPUT_FOLDER' does not exist"
    exit 1
fi

echo "Checking subfolders in '$INPUT_FOLDER'..."
echo ""

# Loop through all subdirectories in the input folder
for subfolder in "$INPUT_FOLDER"/*; do
    # Check if it's actually a directory
    if [ -d "$subfolder" ]; then
        folder_name=$(basename "$subfolder")
        
        # Check if any .pt files exist in this subfolder
        if ls "$subfolder"/*.pt 1> /dev/null 2>&1; then
            echo "✓ $folder_name: .pt file found, skipping"
        else
            echo "✗ $folder_name: No .pt file found, calling lrim_collector.sh"
            ./lrim_collector.sh "$subfolder"
        fi
    fi
done

echo ""
echo "Finished checking all subfolders."