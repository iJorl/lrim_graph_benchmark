#!/bin/bash

# Usage: ./lrim_gather_datasets.sh TARGET_FOLDER
# Example: ./lrim_gather_datasets.sh collected_data

if [ $# -ne 1 ]; then
    echo "Usage: $0 <TARGET_FOLDER>"
    echo "Example: $0 collected_data"
    exit 1
fi

TARGET=$1

# Create target directory if it doesn't exist
mkdir -p "$TARGET"

echo "Collecting .pt files from lrim_gen/"
echo "Target directory: $TARGET"
echo ""

# Counter for collected files
COUNT=0

# Find all .pt files in lrim_gen subdirectories
for pt_file in lrim_gen/*/*.pt; do
    # Check if file exists (handles case when no matches found)
    if [ -f "$pt_file" ]; then
        # Extract just the filename
        filename=$(basename "$pt_file")

        # Copy to target directory
        cp "$pt_file" "$TARGET/"

        echo "Copied: $pt_file -> $TARGET/$filename"
        COUNT=$((COUNT + 1))
    fi
done

echo ""
echo "Collection complete! Copied $COUNT .pt files to $TARGET/"
