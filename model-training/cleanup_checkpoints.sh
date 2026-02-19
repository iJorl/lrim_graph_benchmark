#!/bin/bash

# Cleanup checkpoint directories for HuggingFace upload
# Keeps only: config.yaml and */ckpt/*.ckpt
# Removes: logging.log, train/, val/, test/, agg/ folders

usage() {
    echo "Usage: $0 <checkpoint_dir> [--dry-run]"
    echo ""
    echo "Cleans up checkpoint directory, keeping only files needed for inference:"
    echo "  - config.yaml"
    echo "  - */ckpt/*.ckpt"
    echo ""
    echo "Options:"
    echo "  --dry-run    Show what would be deleted without actually deleting"
    echo ""
    echo "Example:"
    echo "  $0 table_inference/best-LRIM-16-easy"
    echo "  $0 table_inference/best-LRIM-16-easy --dry-run"
    exit 1
}

if [ -z "$1" ]; then
    usage
fi

CHECKPOINT_DIR="$1"
DRY_RUN=false

if [ "$2" == "--dry-run" ]; then
    DRY_RUN=true
fi

if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "Error: Directory not found: $CHECKPOINT_DIR"
    exit 1
fi

echo "========================================="
echo "Checkpoint Cleanup"
echo "========================================="
echo "Directory: $CHECKPOINT_DIR"
if [ "$DRY_RUN" = true ]; then
    echo "Mode: DRY RUN (no files will be deleted)"
fi
echo ""

# Calculate size before
SIZE_BEFORE=$(du -sh "$CHECKPOINT_DIR" | cut -f1)
echo "Size before: $SIZE_BEFORE"
echo ""

# Find and remove unnecessary files/folders
PATTERNS=(
    "logging.log"
    "train"
    "val"
    "test"
    "agg"
)

TOTAL_DELETED=0

for model_dir in "$CHECKPOINT_DIR"/*; do
    if [ -d "$model_dir" ]; then
        model_name=$(basename "$model_dir")
        echo "Processing: $model_name"

        for pattern in "${PATTERNS[@]}"; do
            # Find matching files/dirs recursively
            while IFS= read -r -d '' item; do
                if [ -e "$item" ]; then
                    item_size=$(du -sh "$item" 2>/dev/null | cut -f1)
                    if [ "$DRY_RUN" = true ]; then
                        echo "  Would delete: $item ($item_size)"
                    else
                        echo "  Deleting: $item ($item_size)"
                        rm -rf "$item"
                    fi
                    ((TOTAL_DELETED++))
                fi
            done < <(find "$model_dir" -name "$pattern" -print0 2>/dev/null)
        done
    fi
done

echo ""
echo "========================================="

if [ "$DRY_RUN" = true ]; then
    echo "Dry run complete. $TOTAL_DELETED items would be deleted."
    echo "Run without --dry-run to actually delete."
else
    SIZE_AFTER=$(du -sh "$CHECKPOINT_DIR" | cut -f1)
    echo "Cleanup complete!"
    echo "Size before: $SIZE_BEFORE"
    echo "Size after:  $SIZE_AFTER"
    echo "Items deleted: $TOTAL_DELETED"
fi
