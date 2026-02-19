#!/bin/bash

echo "========================================="
echo "LRIM Data Generation Setup"
echo "========================================="
echo ""

# Step 1: Make all shell scripts executable
echo "Step 1: Making shell scripts executable..."
chmod +x lrim_gen.sh
chmod +x lrim_slurm.sh
chmod +x lrim_check.sh
chmod +x lrim_collector.sh
chmod +x lrim_gather_datasets.sh
chmod +x lrim_cleanup.sh
echo "✓ All scripts are now executable"
echo ""


OVERWRITE=0
SKIP=0

if [ -f "lrim_simulation_image.sif" ]; then
    read -p "Warning: lrim_simulation_image.sif already exists. Overwrite? (y/N) " choice
    case "$choice" in
        y|Y ) 
            echo "Overwriting existing lrim_simulation_image.sif..."
            rm -f lrim_simulation_image.sif
            OVERWRITE=1
            ;;
        ""|n|N )   # empty input OR n/N
            echo "Skipping overwrite."
            SKIP=1
            ;;
        * ) 
            echo "Invalid choice. Skipping overwrite."
            SKIP=1
            ;;
    esac
fi

# Later in your script you can check:
if [ $OVERWRITE -eq 1 ]; then
    echo "Proceeding with fresh build..."
elif [ $SKIP -eq 1 ]; then
    echo "Skipping build steps..."
fi

# if not skipping, proceed with checks and build
if [ $SKIP -eq 0 ]; then
    # Step 2: Check if Apptainer is installed
    echo "Step 2: Checking for Apptainer installation..."
    if command -v apptainer &> /dev/null; then
        echo "✓ Apptainer found: $(apptainer --version)"
        echo ""
        
        # Step 3: Build the container image
        echo "Step 3: Building container image..."
        echo "This may take 10-15 minutes..."
        echo ""
        
        if [ -f "lrim_simulation_image.def" ]; then
            apptainer build lrim_simulation_image.sif lrim_simulation_image.def
            
            if [ $? -eq 0 ]; then
                echo ""
                echo "✓ Container built successfully: lrim_simulation_image.sif"
            else
                echo ""
                echo "✗ Container build failed"
                exit 1
            fi
        else
            echo "✗ Error: lrim_simulation_image.def not found"
            exit 1
        fi
    else
        echo "✗ Apptainer not found"
        echo ""
        echo "Please install Apptainer/Singularity:"
        echo "  - Ubuntu/Debian: https://apptainer.org/docs/admin/main/installation.html"
        echo "  - Other systems: https://apptainer.org/docs/user/main/quick_start.html"
        echo ""
        echo "Scripts have been made executable, but container build skipped."
        exit 1
    fi
fi

echo ""
echo "========================================="
echo "Setup Complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "  1. Generate data: ./lrim_gen.sh <SIZE> <SIGMA> <SAMPLES>"
echo "  2. Collect results: ./lrim_cleanup.sh <TARGET_FOLDER>"
