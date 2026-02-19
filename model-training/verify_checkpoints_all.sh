#!/bin/bash

# Run verify_checkpoints.sh for all configurations

# Pass through flags to verify_checkpoints.sh
EXTRA_ARGS=""
for arg in "$@"; do
    case $arg in
        --skip-inference|--skip-existing)
            EXTRA_ARGS="$EXTRA_ARGS $arg"
            ;;
    esac
done

CONFIGS=(
    "table_16_easy"
    "table_16_hard"
    "table_32_easy"
    "table_32_hard"
    "table_scaling"
    "table_sizes"
)

FAILED=()

echo "========================================="
echo "Running verification for all configs"
echo "========================================="
echo ""

for config in "${CONFIGS[@]}"; do
    if [ "$config" = "table_sizes" ]; then
        # Run for each size separately
        for size in 16 32 64 128 256; do
            echo ""
            echo ">>> Starting: $config (size=$size)"
            echo ""

            ./verify_checkpoints.sh --config "$config" --size "$size" $EXTRA_ARGS

            if [ $? -ne 0 ]; then
                echo ">>> FAILED: $config (size=$size)"
                FAILED+=("$config (size=$size)")
            else
                echo ">>> PASSED: $config (size=$size)"
            fi
        done
    else
        echo ""
        echo ">>> Starting: $config"
        echo ""

        ./verify_checkpoints.sh --config "$config" $EXTRA_ARGS

        if [ $? -ne 0 ]; then
            echo ">>> FAILED: $config"
            FAILED+=("$config")
        else
            echo ">>> PASSED: $config"
        fi
    fi
done

echo ""
echo "========================================="
echo "All Configurations Summary"
echo "========================================="

if [ ${#FAILED[@]} -eq 0 ]; then
    echo "All ${#CONFIGS[@]} configurations passed!"
else
    echo "Failed configurations (${#FAILED[@]}/${#CONFIGS[@]}):"
    for f in "${FAILED[@]}"; do
        echo "  - $f"
    done
    exit 1
fi
