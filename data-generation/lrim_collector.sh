#!/bin/bash

# LRIM Results Cleanup Script for Apptainer-based Array Jobs
# Processes results using apptainer - minimal version

OUTPUT_FOLDER="$1"

# set directory to current path
DIRECTORY=$(pwd)
PROJECT_PATH=$DIRECTORY
APPTAINER_FILE="$PROJECT_PATH/lrim_simulation_image.sif"

# Check if output folder exists
OUTPUT_PATH="${DIRECTORY}/${OUTPUT_FOLDER}"
if [ ! -d "$OUTPUT_PATH" ]; then
    echo "Error: Output folder '$OUTPUT_PATH' not found!"
    exit 1
fi


echo "LRIM Array Job Result Cleanup"
echo "============================="
echo "Processing folder: $OUTPUT_PATH"
echo ""

# Process with read_lrim.py using apptainer
echo "Processing with read_lrim.py using apptainer..."

# Check if apptainer file exists
if [ ! -f "$APPTAINER_FILE" ]; then
    echo "Error: Apptainer file '$APPTAINER_FILE' not found!"
    exit 1
fi
    
# Use apptainer to run the python script
apptainer exec --env direc="$OUTPUT_FOLDER" -B "$PROJECT_PATH":/mnt/project "$APPTAINER_FILE" /bin/bash << 'EOF'
cd /mnt/project/$direc/raw
echo "Current working directory: $(pwd)"
echo "Running read_lrim.py on folder: $direc"

# Check if python script exists
if [ -f "/opt/read_lrim.py" ]; then
    python3 /opt/read_lrim.py "auto" .
    echo "Python processing completed"
    mv *.pt ../$(basename "$direc").pt
else
    echo "Error: read_lrim.py not found in /mnt/project"
    exit 1
fi
EOF

if [ $? -eq 0 ]; then
    echo "✓ Python processing completed"
    
    # Check if .pt files were generated
    if ls "$OUTPUT_PATH"/*.pt 1> /dev/null 2>&1; then
        echo "✓ Generated .pt files:"
        ls -la "$OUTPUT_PATH"/*.pt
    fi
else
    echo "✗ Python processing failed"
    exit 1
fi

echo ""
echo "✓ Result processing completed!"
echo "Results in: $OUTPUT_PATH"