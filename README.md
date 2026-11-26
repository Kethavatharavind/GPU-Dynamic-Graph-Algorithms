# GPU-Accelerated Dynamic Graph Algorithms

Group 16 - GPU Programming Project
- Arun Shyam (142301007)
- D. Lakshmi Harsha (142301008)
- K. Aravind (112301017)
- B. Lepakshi Kalyan (112301003)

This project implements CPU and CUDA GPU versions of two dynamic graph algorithms supporting batch edge insertions (`I u v`) and deletions (`D u v`):
1. **Dynamic Triangle Counting (TC)**
2. **Dynamic Connected Components (CC)**

## Files

- `src/graph.h` - CSR graph, dynamic adjacency list, batch deduplication, file I/O
- `src/cpu_algo.h` - CPU reference implementations (TC and Union-Find CC)
- `src/cuda_util.cuh` - CUDA error checking macro and GPU info helper
- `src/triangle.cuh` - CUDA kernels for static and dynamic triangle counting
- `src/components.cuh` - CUDA kernels for Shiloach-Vishkin connected components
- `src/gen_graph.cpp` - Generates synthetic `.el` graphs and `.upd` update streams
- `src/cpu_test.cpp` - CPU unit tests and dataset checks
- `src/main.cu` - Main CLI driver, correctness verification, and CSV benchmark
- `data/` - Graph (`.el`) and update (`.upd`) files
- `results/benchmark.csv` - Benchmark results from Bhavani HPC
- `run_bhavani.sh` - Slurm job script for Bhavani HPC

## Requirements

- Linux with `g++` (C++17) and `nvcc` (CUDA 11.0+)
- NVIDIA GPU (default `ARCH=sm_80` for A30; change `ARCH` if using another GPU)

## How to Build and Run

### 1. Compile

```bash
make all ARCH=sm_80
```

This builds `gen_graph`, `cpu_test`, and `group_project`.

### 2. Generate Data and Run Tests

```bash
make data
make test
```

### 3. Run Individual Commands

```bash
# Run edge-case tests
./group_project test

# Run dynamic triangle counting
./group_project tc --graph data/medium.el --updates data/medium.upd --batch 25

# Run dynamic connected components
./group_project cc --graph data/clustered.el --updates data/clustered.upd --batch 20

# Run both on a graph
./group_project both --graph data/large.el --updates data/large.upd --batch 100

# Run full benchmark suite and save CSV
./group_project bench --data data --out results/benchmark.csv
```

### 4. Running on Bhavani HPC

Load the compiler and CUDA modules, build on the login node, and submit the Slurm script:

```bash
module load gnu12
module load cuda/11.3
mkdir -p logs results data
make all ARCH=sm_80
sbatch run_bhavani.sh
```

Check job status and output:

```bash
squeue -u $USER
cat logs/job_<JOB_ID>.out
cat results/benchmark.csv
```
