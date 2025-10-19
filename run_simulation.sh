#!/bin/bash

# Compile the CUDA code
echo "Compiling colloid_ovito.cu..."
nvcc -o colloid_ovito colloid_ovito.cu -lcurand

# Check if compilation was successful
if [ $? -eq 0 ]; then
    echo "Compilation successful!"
    echo "Running simulation with 40 runs..."
    ./colloid_ovito
    echo "Simulation completed!"
    echo "Generating plot..."
    python3 myMSD.py
    echo "Plot generated!"
else
    echo "Compilation failed!"
    exit 1
fi
