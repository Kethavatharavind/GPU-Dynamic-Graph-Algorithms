#!/bin/bash
# ==============================================================================
# Bhavani HPC Slurm Job Script: GPU-Accelerated Dynamic Graph Algorithms
# Group 16: Arun Shyam, D. Lakshmi Harsha, K. Aravind, B. Lepakshi Kalyan
# ==============================================================================
#SBATCH --job-name=group16_dga
#SBATCH --partition=gpu01         # Configurable: change to your cluster's GPU partition
#SBATCH --gres=gpu:1              # Request 1 GPU
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4         # Request 4 CPU cores
#SBATCH --nodes=1
#SBATCH --mem=16G                 # 16 GB system memory
#SBATCH --time=00:20:00           # 20 minutes limit
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err

set -e

# Change to submission directory
if [ -n "$SLURM_SUBMIT_DIR" ]; then
    cd "$SLURM_SUBMIT_DIR"
else
    cd "$(dirname "$0")"
fi

# Ensure required directories exist
mkdir -p data results logs

echo "=== [1/6] Environment Setup ==="
# Load environment modules (configured for Bhavani HPC: GCC 12 + CUDA 11.3)
# To inspect available modules on login node, run: module avail
if command -v module >/dev/null 2>&1; then
    module load gnu12
    module load cuda/11.3
fi

# Display hardware and compiler versions
nvidia-smi
nvcc --version

echo "=== [2/6] Checking / Compiling Binaries ==="
# Note: On Bhavani HPC, compute nodes may not have /usr/include development headers.
# Therefore, binaries should preferably be built on the login node prior to sbatch:
#   make all ARCH=sm_80
if [ ! -f "./group_project" ] || [ ! -f "./gen_graph" ] || [ ! -f "./cpu_test" ]; then
    echo "Compiling binaries with make all..."
    make all ARCH=${ARCH:-sm_80}
fi
ls -lh gen_graph cpu_test group_project

echo "=== [3/6] Generating Datasets ==="
./gen_graph data

echo "=== [4/6] Running CPU Correctness Tests ==="
./cpu_test data

echo "=== [5/6] Running GPU Edge-Case Tests & Full Benchmarks ==="
./group_project bench --data data --out results/benchmark.csv

echo "=== [6/6] Running Detailed Verification (Skewed Graph) ==="
./group_project both --graph data/skewed.el --updates data/skewed.upd --batch 50

# Optional Nsight Systems profiling if nsys is available on cluster
NSYS=/opt/nvidia/nsight-systems/2023.1.2/target-linux-x64/nsys
if [ -f "$NSYS" ]; then
    echo "=== Running Nsight Systems Profiler ==="
    "$NSYS" profile \
        --trace=cuda \
        --force-overwrite=true \
        --output="results/report_${SLURM_JOB_ID}" \
        ./group_project both --graph data/large.el --updates data/large.upd --batch 100
fi

echo "Job completed successfully."
