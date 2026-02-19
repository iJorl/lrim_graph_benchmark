#!/bin/bash

# This wrapper converts wandb's arg=value format to space-separated format
# Usage: ./run_sweep.sh cfg=config.yaml arg1=val1 arg2=val2

cmd="python3.9 main.py"

for arg in "$@"; do
    if [[ $arg == --cfg=* ]]; then
        # Handle arguments that need double dashes
        key="${arg%%=*}"
        value="${arg#*=}"
        cmd="$cmd $key $value"
    else
        # Handle other arguments as space-separated
        key="${arg%%=*}"
        value="${arg#*=}"
        # if key has -- prefix, remove it
        if [[ $key == --* ]]; then
            key="${key:2}"
        fi
        cmd="$cmd $key $value"
    fi
done

echo "Running: $cmd"
eval $cmd