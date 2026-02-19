#!/bin/bash
#SBATCH --mail-type=NONE # mail configuration: NONE, BEGIN, END, FAIL, REQUEUE, ALL
#SBATCH --output=/itet-stor/jmathys/net_scratch/lrim_graph_benchmark/data-generation/jobs/%A-%a.out # where to store the output (%j is the JOBID), subdirectory "jobs" must exist
#SBATCH --error=/itet-stor/jmathys/net_scratch/lrim_graph_benchmark/data-generation/jobs/%A-%a.err # where to store error messages
#SBATCH --mem=20G
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --array=0-99%100 # run array jobs, adjust range and concurrency as needed
#SBATCH --exclude=artongpu[01-02],tikgpu[02-10]


# LRIM Array Job Parameters - passed as command line arguments
# Usage: sbatch --array=0-N slurm_lrim_array.sh <L> <temperature> <sigma> <base_seed> <total_samples> <max_jobs> <output_folder> <executable_path>

# Check if all required arguments are provided
if [ $# -ne 9 ]; then
    echo "Usage: sbatch --array=0-N $0 <L> <temperature> <sigma> <base_seed> <total_samples> <max_jobs> <output_folder>"
    echo "Example: sbatch --array=0-9 $0 64 10.79 0.6 42 1000 10 LRIM_results"

    # print what was provided instead and how many arguments were provided
    echo "Provided arguments: $@"
    echo "Number of arguments: $#"

    exit 1
fi

# Parse command line arguments
L=$1
TEMPERATURE=$2
SIGMA=$3
BASE_SEED=$4
TOTAL_SAMPLES=$5
MAX_JOBS=$6
OUTPUT_FOLDER=$7
SIM_STEPS=$8
EQ_STEPS=$9

# echo all the input parameters anyway
echo "Input parameters:"
echo "provided arguments: $@"

echo Output folder: $OUTPUT_FOLDER
echo SIM_STEPS: $SIM_STEPS
echo EQ_STEPS: $EQ_STEPS

echo "========================================="


# Detect if running under SLURM or locally
if [ -n "$SLURM_JOB_ID" ]; then
    IS_SLURM=true
    # ETH Configuration for SLURM
    PROJECT_NAME=lrim_graph_benchmark/data-generation
    DIRECTORY=/itet-stor/jmathys/net_scratch/${PROJECT_NAME}
else
    IS_SLURM=false
    # Local configuration
    DIRECTORY=$(pwd)
    # Generate pseudo job IDs for local execution
    SLURM_JOB_ID="local_$$"
    SLURM_ARRAY_JOB_ID="local_$$"
fi

# Create necessary directories
mkdir -p ${DIRECTORY}/jobs
mkdir -p ${DIRECTORY}/jobs/arrayjob-${SLURM_ARRAY_JOB_ID}
mkdir -p ${DIRECTORY}/${OUTPUT_FOLDER}

# Exit on errors
set -o errexit

# Set a directory for temporary files unique to the job with automatic removal at job termination
TMPDIR=$(mktemp -d)
if [[ ! -d ${TMPDIR} ]]; then
    echo 'Failed to create temp directory' >&2
    exit 1
fi
trap "exit 1" HUP INT TERM
trap 'rm -rf "${TMPDIR}"' EXIT
export TMPDIR

# Change the current directory to the location where you want to store temporary files, exit if changing didn't succeed.
# Adapt this to your personal preference
cd "${TMPDIR}" || exit 1

# Send some noteworthy information to the output log
cd ${DIRECTORY}
echo "Running on node: $(hostname)"
echo "In directory: $(pwd)"
echo "Starting on: $(date)"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"
echo "SLURM_ARRAY_TASK_ID: ${SLURM_ARRAY_TASK_ID}"
echo "SLURM_ARRAY_JOB_ID: ${SLURM_ARRAY_JOB_ID}"
echo "========================================"
echo "LRIM Array Job ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}"
echo "========================================"

# Validate max_jobs matches array size
if [ -z "$SLURM_ARRAY_TASK_COUNT" ]; then
    echo "Error: This script must be run as a SLURM array job!"
    exit 1
fi

if [ "$SLURM_ARRAY_TASK_COUNT" -ne "$MAX_JOBS" ]; then
    echo "Error: Array size ($SLURM_ARRAY_TASK_COUNT) doesn't match max_jobs ($MAX_JOBS)"
    exit 1
fi

# Calculate samples per job
SAMPLES_PER_JOB=$((TOTAL_SAMPLES / MAX_JOBS))
REMAINDER=$((TOTAL_SAMPLES % MAX_JOBS))


SAMPLES_THIS_JOB=$SAMPLES_PER_JOB


# Calculate seed for this job
JOB_SEED=$((BASE_SEED + SLURM_ARRAY_TASK_ID))

# Create output directory structure
JOB_OUTPUT_DIR="${DIRECTORY}/${OUTPUT_FOLDER}/raw"
mkdir -p "$JOB_OUTPUT_DIR"

# Print job information
echo "Parameters:"
echo "  L: $L"
echo "  Temperature: $TEMPERATURE"
echo "  Sigma: $SIGMA"
echo "  Seed: $JOB_SEED (base: $BASE_SEED)"
echo "  Samples: $SAMPLES_THIS_JOB"
echo "  Output: $JOB_OUTPUT_DIR"
echo "========================================"

# Change to job output directory
cd "$JOB_OUTPUT_DIR" || { echo "Failed to change directory to $JOB_OUTPUT_DIR"; exit 1; }

# Record job start time
START_TIME=$(date)
echo "Job started at: $START_TIME"


# ==============================================================================
# Phase 2: Run the Apptainer container, setup WANDB and TEMP directories
# ==============================================================================

echo "Running outside SLURM environment"
PROJECT_PATH="$DIRECTORY"
APPTAINER_FILE="$PROJECT_PATH/lrim_simulation_image.sif"


# Start the container, bind the directories and set wandb_suffix as a variable
apptainer exec --env direc="${OUTPUT_FOLDER}/raw" --env executable="/opt/ising_sim" --env temperature="$TEMPERATURE" --env l="$L" --env sigma="$SIGMA" --env samples="$SAMPLES_THIS_JOB" --env simsteps="$SIM_STEPS" --env eqsteps="$EQ_STEPS" --env seed="$JOB_SEED" -B "$PROJECT_PATH":/mnt/project "$APPTAINER_FILE" /bin/bash << 'EOF'

cd /mnt/project/${direc}
echo "Current working directory: $(pwd)"
# ==============================================================================
# Phase 3: Start the script
# ==============================================================================

echo "Current working directory: $(pwd)"
echo "Executable path: $executable"
echo "Checking if executable exists: $(ls -la $executable)"

echo "Running simulation"
echo $executable
$executable -T "$temperature" -L "$l" -seed "$seed" -sigma "$sigma" -samples "$samples" -every "$simsteps" -equpdates "$eqsteps"

EOF

# Run the LRIM simulation

# Check if simulation completed successfully
if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Simulation completed successfully!"
    
    # Record completion time
    END_TIME=$(date)
    echo "Job completed at: $END_TIME"
    
    # Create a job summary file
    echo "LRIM Array Job Summary" > job_summary.txt
    echo "=====================" >> job_summary.txt
    echo "Job ID: $SLURM_JOB_ID" >> job_summary.txt
    echo "Array Task ID: $SLURM_ARRAY_TASK_ID" >> job_summary.txt
    echo "Array Job ID: $SLURM_ARRAY_JOB_ID" >> job_summary.txt
    echo "Node: $(hostname)" >> job_summary.txt
    echo "Parameters:" >> job_summary.txt
    echo "  L: $L" >> job_summary.txt
    echo "  Temperature: $TEMPERATURE" >> job_summary.txt
    echo "  Sigma: $SIGMA" >> job_summary.txt
    echo "  Seed: $JOB_SEED" >> job_summary.txt
    echo "  Samples: $SAMPLES_THIS_JOB" >> job_summary.txt
    echo "Start Time: $START_TIME" >> job_summary.txt
    echo "End Time: $END_TIME" >> job_summary.txt
    echo "Status: COMPLETED" >> job_summary.txt
    echo "Working Directory: $JOB_OUTPUT_DIR" >> job_summary.txt
    echo "Executable: ${DIRECTORY}/${EXECUTABLE}" >> job_summary.txt
    
   
else
    echo ""
    echo "✗ Simulation failed!"
    exit 1
fi

# Send more noteworthy information to the output log
echo "Finished at: $(date)"

# Move log files to organized folders (following your template pattern)
mv ${DIRECTORY}/jobs/${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}.out ${DIRECTORY}/jobs/arrayjob-${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}-L${L}-T${TEMPERATURE}-S${SIGMA}-samples${SAMPLES_THIS_JOB}.out
mv ${DIRECTORY}/jobs/${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}.err ${DIRECTORY}/jobs/arrayjob-${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}-L${L}-T${TEMPERATURE}-S${SIGMA}-samples${SAMPLES_THIS_JOB}.err

echo ""
echo "Array job ${SLURM_ARRAY_TASK_ID} completed!"

# End the script with exit code 0
exit 0
