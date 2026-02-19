# LRIM Data Generation Pipeline

This directory contains scripts for generating Long-Range Ising Model (LRIM) datasets using either SLURM or local execution.

## Quick Start

### 0. Initial Setup

Run the setup script to prepare everything:

```bash
./setup.sh
```

This will:
- Make all shell scripts executable
- Check if Apptainer is installed
- Build the container image (`lrim_simulation_image.sif`)

### 1. Generate Data

Run the generation script with your desired parameters:

```bash
./lrim_gen.sh <SYSTEM_SIZE> <SIGMA> <NR_SAMPLES>
```

**Example:**
```bash
./lrim_gen.sh 16 0.6 100000
```

**Parameters:**
- `SYSTEM_SIZE`: 16, 32, 64, 128, 256
- `SIGMA`: 0.6 (hard) or 1.5 (easy)
- `NR_SAMPLES`: Total number of samples to generate

The script automatically:
- Detects if SLURM is available
- Sets the appropriate temperature for the given size and sigma
- Distributes work across 100 jobs
- Creates output in `lrim_gen/lrim_<SIZE>_<SIGMA>_<SAMPLES>k/`

### 2. Cleanup and Collect Results

After generation completes, collect all `.pt` files:

```bash
./lrim_cleanup.sh
```

## Script Reference

### `setup.sh`
Initial setup script that makes all scripts executable, checks for Apptainer, and builds the container image.

### `lrim_simulation_image.def`
Apptainer definition file that builds the container with all dependencies and compiles the C++ simulation code.

### `lrim_gen.sh`
Main generation script. Detects SLURM availability and submits jobs accordingly.

### `lrim_slurm.sh`
SLURM array job script. Handles individual simulation runs.

### `lrim_check.sh`
Checks for missing `.pt` files in generated datasets and processes incomplete folders.

### `lrim_gather_datasets.sh`
Collects all `.pt` files from subdirectories into a single target folder.

### `lrim_cleanup.sh`
Convenience script that runs `lrim_check.sh` followed by `lrim_gather_datasets.sh`.


