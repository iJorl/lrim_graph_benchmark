#!/bin/bash

# Usage: ./lrim_gen.sh SYSTEM_SIZE SYSTEM_SIGMA NR_SAMPLES
# Example: ./lrim_gen.sh 16 0.6 100000

if [ $# -ne 3 ]; then
    echo "Usage: $0 <SYSTEM_SIZE> <SYSTEM_SIGMA> <NR_SAMPLES>"
    echo "Example: $0 16 0.6 100000"
    exit 1
fi

SIZE=$1
SIGMA=$2
SIZE2=$3
SEED=42
JOBS=100

# Temperature lookup based on SIZE and SIGMA
get_temp() {
    local size=$1
    local sigma=$2
    
    if [ "$sigma" = "0.6" ]; then
        case $size in
            16)  echo "8.8787" ;;
            32)  echo "10.2499" ;;
            64)  echo "11.0049" ;;
            128) echo "11.5098" ;;
            256) echo "11.9062" ;;
            *)   echo "ERROR: No temperature defined for SIZE=$size SIGMA=$sigma" >&2; exit 1 ;;
        esac

        # if sigma is 1.5 then we specify other temperatures
    elif [ "$sigma" = "1.5" ]; then
        case $size in
            16)  echo "5.4141" ;;
            32)  echo "5.5126" ;;
            64)  echo "5.5561" ;;
            128) echo "5.5972" ;;
            256) echo "5.6014" ;;
            *)   echo "ERROR: No temperature defined for SIZE=$size SIGMA=$sigma" >&2; exit 1 ;;
        esac
    else
        echo "ERROR: No temperature defined for SIGMA=$sigma" >&2
        exit 1
    fi
}

TEMP=$(get_temp $SIZE $SIGMA)

# Convert SIZE2 to k format (e.g., 100000 -> 100k)
SIZE2_K=$((SIZE2 / 1000))k

# NEW PARAM nr of steps between samples that should be 20 for sizes < 64 and 100 for sizes >= 64
SIM_STEPS=20
EQ_STEPS=500
if [ $SIZE -ge 64 ]; then
    SIM_STEPS=100
    EQ_STEPS=5000
fi

# Construct the directory path
DIR_PATH="lrim_gen/lrim_${SIZE}_${SIGMA}_${SIZE2_K}"

# Submit the job
echo "Job parameters:"
echo "  SIZE: $SIZE"
echo "  TEMP: $TEMP"
echo "  SIGMA: $SIGMA"
echo "  SEED: $SEED (fixed)"
echo "  SIZE2: $SIZE2"
echo "  JOBS: $JOBS (fixed)"
echo "  DIR_PATH: $DIR_PATH"
echo "  SIM_STEPS: $SIM_STEPS"
echo "  EQ_STEPS: $EQ_STEPS"
echo ""

# Check if SLURM is available
if command -v sbatch &> /dev/null; then
    echo "SLURM detected - submitting batch job"
    echo "sbatch lrim_slurm.sh $SIZE $TEMP $SIGMA $SEED $SIZE2 $JOBS $DIR_PATH $SIM_STEPS $EQ_STEPS"
    sbatch lrim_slurm.sh $SIZE $TEMP $SIGMA $SEED $SIZE2 $JOBS $DIR_PATH $SIM_STEPS $EQ_STEPS
else
    echo "SLURM not available - running locally with lrim_slurm.sh"
    # Run jobs sequentially without SLURM
    for TASK_ID in $(seq 0 $((JOBS - 1))); do
        echo "Running job $((TASK_ID + 1))/$JOBS"
        SLURM_ARRAY_TASK_ID=$TASK_ID SLURM_ARRAY_TASK_COUNT=$JOBS bash lrim_slurm.sh $SIZE $TEMP $SIGMA $SEED $SIZE2 $JOBS $DIR_PATH $SIM_STEPS $EQ_STEPS
    done
    echo "All jobs completed!"
fi
