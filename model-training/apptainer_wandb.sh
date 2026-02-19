#!/bin/bash

# ==============================================================================
# Phase 2: Run the Apptainer container, setup WANDB and TEMP directories
# ==============================================================================

WANDB_SUFFIX=$1

# Path to the Python script
PROJECT_PATH="/itet-stor/jmathys/net_scratch/lrim_graph_benchmark/model-training"
APPTAINER_FILE="$PROJECT_PATH/lrim_train_env.sif"

echo "Using WANDB_SUFFIX: $WANDB_SUFFIX"

# Start the container, bind the directories and set wandb_suffix as a variable
apptainer exec --env wandbid="$WANDB_SUFFIX"  --nv -B "$PROJECT_PATH":/mnt/project  -B /scratch/:/mnt/scratch "$APPTAINER_FILE" /bin/bash << 'EOF'

# random number between 1000 and 9999
num=$((RANDOM % 9000 + 1000))

# Inside the container
WANDB_DIR=/mnt/scratch/$USER/wandb_dir_${num}_${wandbid}
WANDB_CACHE_DIR=$WANDB_DIR/.cache
export WANDB_DIR WANDB_CACHE_DIR

# Create the WANDB cache directory
mkdir -vp $WANDB_CACHE_DIR

echo $USER

mkdir -vp /mnt/scratch/$USER/tmp_${num}_${wandbid}

# create a temporary directory for the job also in scratch
TMPDIR=$(mktemp -d --tmpdir=/mnt/scratch/$USER/tmp_${num}_${wandbid})
if [[ ! -d ${TMPDIR} ]]; then
echo 'Failed to create temp directory' >&2
exit 1
fi
trap "exit 1" HUP INT TERM
trap 'rm -rf "${TMPDIR}"' EXIT
export TMPDIR


echo "Temporary directory created at: $TMPDIR"
echo "WANDB_DIR set to: $WANDB_DIR"
echo "WANDB_CACHE_DIR set to: $WANDB_CACHE_DIR"
echo "Current user: $USER"
echo "Current working directory: $(pwd)"
echo "start python section ..."
# ==============================================================================
# Phase 3: Start the Python script
# ==============================================================================

# Change to the directory where the Python script is located
cd /mnt/project/Benchmarking-PEs || { echo "Failed to change directory to /mnt/project/Benchmarking-PEs"; exit 1; }

# Execute the Python script

sweep_id="ijorl/lrim-benchmark/$wandbid" 
echo "Running wandb agent for sweep ID: $sweep_id"
wandb agent "$sweep_id" 
#&> "$WANDB_DIR/agent.log"

# ==============================================================================
# Phase 4: Clean up and save data
# ==============================================================================


# At the end of the job, clean up the WANDB cache and archive the directory
#rm -r $WANDB_CACHE_DIR #&&
#tar -czf /itet-stor/$USER/net_scratch/wandb_$SLURM_JOB_ID.tar.gz $WANDB_DIR &&
#rm -r $WANDB_DIR

EOF
