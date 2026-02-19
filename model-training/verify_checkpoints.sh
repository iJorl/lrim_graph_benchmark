#!/bin/bash

# Usage function
usage() {
    echo "Usage: $0 --config <option> [--skip-inference]"
    echo ""
    echo "Options:"
    echo "  --config <option>   Required. One of:"
    echo "                        table_16_easy  - LRIM 16-node easy benchmark"
    echo "                        table_16_hard  - LRIM 16-node hard benchmark"
    echo "                        table_32_easy  - LRIM 32-node easy benchmark"
    echo "                        table_32_hard  - LRIM 32-node hard benchmark"
    echo "                        table_scaling  - Scaling experiment (layers/dim grid)"
    echo "                        table_sizes    - Graph size generalization benchmark"
    echo "  --skip-inference    Skip running inference, only aggregate results"
    echo "  --skip-existing     Skip models where results already exist"
    echo "  --size <N>          Dataset size override for table_sizes (16,32,64,128,256)"
    echo "  --help              Show this help message"
    exit 1
}

# Parse arguments
SKIP_INFERENCE=false
SKIP_EXISTING=false
CONFIG=""
SIZE=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --skip-inference)
            SKIP_INFERENCE=true
            shift
            ;;
        --skip-existing)
            SKIP_EXISTING=true
            shift
            ;;
        --size)
            SIZE="$2"
            shift 2
            ;;
        --help|-h)
            usage
            ;;
        *)
            echo "Unknown option: $1"
            usage
            ;;
    esac
done

# Require config
if [ -z "$CONFIG" ]; then
    echo "Error: --config is required"
    usage
fi

# Set CHECKPOINT_DIR and HF_FILE based on config
HF_REPO="jmathys/lrim_graph_benchmark"

case $CONFIG in
    table_16_easy)
        CHECKPOINT_DIR="table_inference/best-LRIM-16-easy"
        HF_FILE="checkpoints/best-LRIM-16-easy.zip"
        ;;
    table_16_hard)
        CHECKPOINT_DIR="table_inference/best-LRIM-16-hard"
        HF_FILE="checkpoints/best-LRIM-16-hard.zip"
        ;;
    table_32_easy)
        CHECKPOINT_DIR="table_inference/best-LRIM-32-easy"
        HF_FILE="checkpoints/best-LRIM-32-easy.zip"
        ;;
    table_32_hard)
        CHECKPOINT_DIR="table_inference/best-LRIM-32-hard"
        HF_FILE="checkpoints/best-LRIM-32-hard.zip"
        ;;
    table_sizes)
        CHECKPOINT_DIR="table_sizes"
        HF_FILE="checkpoints/table_sizes.zip"
        ;;
    table_scaling)
        CHECKPOINT_DIR="table_scaling/best-lrim_32_0.6_10k"
        HF_FILE="checkpoints/best-lrim_32_0.6_10k.zip"
        ;;
    *)
        echo "Error: Unknown config '$CONFIG'"
        usage
        ;;
esac

if [ "$SKIP_INFERENCE" = true ]; then
    echo "Skipping inference, will only aggregate results"
fi

echo "========================================="
echo "Checkpoint Verification: $CONFIG"
echo "========================================="
echo "Checkpoint dir: $CHECKPOINT_DIR"
echo "HF file: $HF_FILE"
echo ""

# Step 1: Download checkpoints if needed
if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "Step 1: Downloading checkpoints from HuggingFace"
    echo "-----------------------------------------"
    echo "Downloading $HF_FILE from $HF_REPO..."

    apptainer exec --nv -B "$(pwd)":/workspace --pwd /workspace --env HF_REPO="${HF_REPO}" --env HF_FILE="${HF_FILE}" lrim_train_env.sif /bin/bash << 'EOF'
set -euo pipefail

# If needed: apt-get update && apt-get install -y unzip
command -v unzip >/dev/null || { echo "unzip not found"; exit 1; }

echo "Downloading from HuggingFace inside container..."
echo "Variables are: HF_REPO=$HF_REPO, HF_FILE=$HF_FILE"
huggingface-cli download \
  "$HF_REPO" "$HF_FILE" \
  --repo-type dataset \
  --local-dir . \
  --local-dir-use-symlinks False

if [ -f "$HF_FILE" ]; then
    echo "Extracting $HF_FILE..."
    unzip -q "$HF_FILE"
    rm "$HF_FILE"
    echo "✓ Checkpoints downloaded and extracted"
else
    echo "✗ Download failed (file not found after download)"
    exit 1
fi
EOF
fi

echo ""

# Step 2: Run inference for each subfolder
if [ "$SKIP_INFERENCE" = false ]; then
    echo "Step 2: Running inference for all checkpoints"
    echo "-----------------------------------------"

    for model_dir in "$CHECKPOINT_DIR"/*; do
        if [ -d "$model_dir" ]; then
            model_name=$(basename "$model_dir")

            # Skip if results exist and --skip-existing is set
            if [ "$SKIP_EXISTING" = true ]; then
                if [ -n "$SIZE" ]; then
                    # For size-specific runs, check in size-specific directory
                    existing_stats=$(find "results/table_sizes_${SIZE}/$model_name" -path "*/test/stats.json" 2>/dev/null | head -1)
                else
                    existing_stats=$(find "results/$model_name" -path "*/test/stats.json" 2>/dev/null | head -1)
                fi
                if [ -f "$existing_stats" ]; then
                    echo "Skipping $model_name (results exist)"
                    continue
                fi
            fi

            echo ""
            echo "Running inference for: $model_name"
            echo "---"

            if [ -n "$SIZE" ]; then
                ./run_inference.sh "$model_dir" "$SIZE"
            else
                ./run_inference.sh "$model_dir"
            fi

            if [ $? -ne 0 ]; then
                echo "✗ Inference failed for $model_name"
                exit 1
            fi
        fi
    done

    echo ""
    echo "✓ All inference runs completed"
fi

# Step 3: Aggregate results
echo ""
echo "Step 3: Aggregating test results"
echo "-----------------------------------------"
echo ""

# Create temporary file for results
TEMP_RESULTS=$(mktemp)

if [ "$CONFIG" = "table_scaling" ]; then
    # Scaling-specific: extract layers and dim_hidden
    for model_dir in "$CHECKPOINT_DIR"/*; do
        if [ -d "$model_dir" ]; then
            model_name=$(basename "$model_dir")
            config_file="$CHECKPOINT_DIR/$model_name/config.yaml"

            model_info=$(apptainer exec -B $(pwd):/workspace --pwd /workspace lrim_train_env.sif python3.9 -c "
import yaml
with open('$config_file') as f:
    cfg = yaml.safe_load(f)
print(f\"{cfg['gt']['layers']},{cfg['gt']['dim_hidden']}\")
")

            stats_file=$(find "results/$model_name" -path "*/test/stats.json" 2>/dev/null | head -1)

            if [ -f "$stats_file" ]; then
                logmse=$(grep -o '"logmse": [^,}]*' "$stats_file" | sed 's/"logmse": //')
                if [ ! -z "$logmse" ]; then
                    echo "$model_info,$logmse" >> "$TEMP_RESULTS"
                else
                    echo "⚠ Could not extract logmse from $stats_file"
                fi
            else
                echo "⚠ Stats file not found for $model_name"
            fi
        fi
    done

    echo ""
    echo "Scaling Results:"
    echo "========================================================================"
    printf "%8s %8s %12s\n" "Layers" "Dim" "LogMSE"
    echo "========================================================================"

    apptainer exec --nv -B $(pwd):/workspace --pwd /workspace lrim_train_env.sif python3.9 << EOF
with open('$TEMP_RESULTS', 'r') as f:
    results = []
    for line in f:
        layers, dim, logmse = line.strip().split(',')
        results.append((int(layers), int(dim), float(logmse)))

for layers, dim, logmse in sorted(results, key=lambda x: (x[0], x[1])):
    print(f"{layers:>8} {dim:>8} {logmse:>12.3f}")
EOF

else
    # Standard: extract model type
    for model_dir in "$CHECKPOINT_DIR"/*; do
        if [ -d "$model_dir" ]; then
            model_name=$(basename "$model_dir")
            config_file="$CHECKPOINT_DIR/$model_name/config.yaml"

            model_info=$(apptainer exec -B $(pwd):/workspace --pwd /workspace lrim_train_env.sif python3.9 -c "
import yaml
with open('$config_file') as f:
    cfg = yaml.safe_load(f)

layer = cfg['gt']['layer_type']
if cfg.get('posenc_RWSE', {}).get('enable', False):
    posenc = 'RWSE'
elif cfg.get('posenc_LapPE', {}).get('enable', False):
    posenc = 'LapPE'
else:
    posenc = 'None'

name_map = {
    ('GIN+None', 'None'): 'GIN',
    ('CustomGatedGCN+None', 'None'): 'GatedGCN',
    ('CustomGatedGCNVN+None', 'None'): 'GatedGCN-VN_G',
    ('CustomGatedGCN+Transformer', 'None'): 'GPS-Base',
    ('CustomGatedGCN+Transformer', 'RWSE'): 'GPS-RWSE',
    ('CustomGatedGCN+Transformer', 'LapPE'): 'GPS-LapPE',
}
display_name = name_map.get((layer, posenc), f'{layer}_{posenc}')
print(f\"{cfg['dataset']['name']},{display_name}\")
")

            if [ -n "$SIZE" ]; then
                stats_file=$(find "results/table_sizes_${SIZE}/$model_name" -path "*/test/stats.json" 2>/dev/null | head -1)
            else
                stats_file=$(find "results/$model_name" -path "*/test/stats.json" 2>/dev/null | head -1)
            fi

            if [ -f "$stats_file" ]; then
                logmse=$(grep -o '"logmse": [^,}]*' "$stats_file" | sed 's/"logmse": //')
                if [ ! -z "$logmse" ]; then
                    echo "$model_info,$logmse" >> "$TEMP_RESULTS"
                else
                    echo "⚠ Could not extract logmse from $stats_file"
                fi
            else
                echo "⚠ Stats file not found for $model_name"
            fi
        fi
    done

    echo ""
    echo "Results Summary:"
    echo "========================================================================"
    printf "%-25s %-20s %12s %12s\n" "Dataset" "Model Type" "Mean LogMSE" "Std LogMSE"
    echo "========================================================================"

    apptainer exec --nv -B $(pwd):/workspace --pwd /workspace lrim_train_env.sif python3.9 << EOF
import sys
from collections import defaultdict
import statistics

results = defaultdict(list)

with open('$TEMP_RESULTS', 'r') as f:
    for line in f:
        dataset, model_type, logmse = line.strip().split(',')
        results[(dataset, model_type)].append(float(logmse))

model_order = ['GIN', 'GatedGCN', 'GatedGCN-VN_G', 'GPS-Base', 'GPS-RWSE', 'GPS-LapPE']
def sort_key(key):
    dataset, model = key
    try:
        return (dataset, model_order.index(model))
    except ValueError:
        return (dataset, len(model_order))

for (dataset, model_type) in sorted(results.keys(), key=sort_key):
    values = results[(dataset, model_type)]
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    print(f"{dataset:<25} {model_type:<20} {mean:>12.3f} {std:>12.3f}")
EOF

fi

echo "========================================================================"

# Cleanup
rm "$TEMP_RESULTS"

echo ""
echo "========================================="
echo "Verification Complete!"
echo "========================================="
