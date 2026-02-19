# LRIM Model Training

This directory contains the training infrastructure for models trained on the LRIM Graph Benchmark, mainly building on the GPS/+MPNN architectures.

## Quick Start

### Initial Setup

Run the setup script to build the Apptainer container and run a sample training:

```bash
./setup.sh
```

This will:
1. Build the Apptainer container image (`lrim_train_env.sif`)
2. Run training with the sample configuration
3. Run inference on the trained sample model

## Training

### Basic Training

To train a model with a configuration file:

```bash
./run_training.sh lrim_configs/sample_config.yaml
```

### Training with Custom Parameters

You can override config parameters via command line:

```bash
./run_training.sh lrim_configs/sample_config.yaml seed 200 optim.max_epoch 100
```

### Available Configurations

- `lrim_configs/sample_config.yaml` - Sample configuration with 5 layers (quick training)
- `lrim_configs/best_configs/` - Best performing configurations for different dataset variants

## Inference

### Running Inference

To run inference on a trained model:

```bash
./run_inference.sh results/sample_config-<hash>
```

The script will:
1. Find the latest checkpoint in the results directory
2. Clean the config file (remove incompatible fields)
3. Run inference-only mode

### Important Notes

 **Performance Optimizations:**
- **Training set is not evaluated** during inference to reduce computation time
- **Positional encodings (LapPE, RWSE) are reused** for graphs with the same topology, avoiding redundant preprocessing

## Verifying Results

### Checkpoint Verification

Verify model performance against reference checkpoints:

```bash
# Verify a specific config
./verify_checkpoints.sh --config table_16_easy

# Verify all configs
./verify_checkpoints_all.sh

# Skip models with existing results
./verify_checkpoints_all.sh --skip-existing
```

Available configs:
- `table_16_easy` / `table_16_hard` - 16-node benchmarks
- `table_32_easy` / `table_32_hard` - 32-node benchmarks
- `table_scaling` - Scaling experiment (layers/dim grid)
- `table_sizes` - Size generalization (16→32→64→128→256)

Checkpoints are automatically downloaded from HuggingFace on first run.

### Manual Container Usage

```bash
# Interactive shell
apptainer shell --nv lrim_train_env.sif

# Run custom command
apptainer exec --nv -B $(pwd):/workspace --pwd /workspace lrim_train_env.sif python3.9 main.py --cfg <config>
```