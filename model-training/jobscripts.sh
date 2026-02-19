#!/bin/bash
#SBATCH --mail-type=NONE # mail configuration: NONE, BEGIN, END, FAIL, REQUEUE, ALL
#SBATCH --output=/itet-stor/jmathys/net_scratch/lrim-graph_benchmark/model-training/jobs/%A-%a.out # where to store the output (%j is the JOBID), subdirectory "log" must exist
#SBATCH --error=/itet-stor/jmathys/net_scratch/lrim-graph_benchmark/model-training/jobs/%A-%a.err # where to store error messages
#SBATCH --mem=40G
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --array=0-0% # run 10 jobs in parallel, but only 2 at a time
#SBATCH --exclude=artongpu[01-07],tikgpu[02-06],tikgpu10,tikgpu09,tikgpu07
#CommentSBATCH --nodelist=tikgpu07 # Specify that it should run on this particular node
#CommentSBATCH --account=tik-internal
#CommentSBATCH --constraint='titan_rtx|tesla_v100|titan_xp|a100_80gb'



WANDB_SWEEP_ID=$1

# Check if the WANDB_SWEEP_ID is provided
if [ -z "$WANDB_SWEEP_ID" ]; then
    echo "Usage: $0 <WANDB_SWEEP_ID>"
    exit 1
fi

ETH_USERNAME=jmathys
PROJECT_NAME=lrim-graph_benchmark/model-training
DIRECTORY=/itet-stor/${ETH_USERNAME}/net_scratch/${PROJECT_NAME}

mkdir -p ${DIRECTORY}/jobs
mkdir -p ${DIRECTORY}/jobs/arrayjob-${SLURM_ARRAY_JOB_ID}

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

cd ${DIRECTORY} || { echo "Failed to change directory to /mnt/project/"; exit 1; }

# Execute your code
# Here you want to use a different configuration depending on $SLUM_ARRAY_TASK_ID
config_index_task=$((SLURM_ARRAY_TASK_ID))

# exeecute the apptainer_wandb.sh script

./apptainer_wandb.sh ${WANDB_SWEEP_ID}


# Send more noteworthy information to the output log
echo "Finished at: $(date)"
mv ${DIRECTORY}/jobs/${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}.out ${DIRECTORY}/jobs/arrayjob-${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}-${config_array[$config_index]}-${config_run}.out
mv ${DIRECTORY}/jobs/${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}.err ${DIRECTORY}/jobs/arrayjob-${SLURM_ARRAY_JOB_ID}/${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}-${config_array[$config_index]}-${config_run}.err

# End the script with exit code 0
exit 0
