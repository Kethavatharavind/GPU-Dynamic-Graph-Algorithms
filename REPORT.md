# Group 16 Project Report: GPU-Accelerated Dynamic Graph Algorithms

**Course:** GPU Programming (4th-Year CSE Project)  
**Group Members:**
- Arun Shyam (142301007)
- D. Lakshmi Harsha (142301008)
- K. Aravind (112301017)
- B. Lepakshi Kalyan (112301003)

---

## 1. Overview

Graphs used in social networks, routing, and web analysis change over time as edges are added and removed. Recomputing properties from scratch after every small batch of edge updates is slow on large graphs.

In this project, we implemented and compared sequential CPU and CUDA GPU versions of two dynamic graph algorithms:
1. **Dynamic Triangle Counting (TC):** Maintains the triangle count across batches of edge insertions and deletions.
2. **Dynamic Connected Components (CC):** Maintains connected components and vertex component memberships across edge insertions and deletions.

We compare CPU time against both GPU kernel time (measured with CUDA events) and GPU end-to-end time (including host-to-device memory copies and allocations), and verify every batch on the Bhavani HPC cluster (NVIDIA A30).

---

## 2. Graph Representation & Batch Handling

- **CPU Graph (`dyn_graph` in `src/graph.h`):** Uses sorted `std::vector<std::vector<int>>` adjacency lists. Keeping neighbor lists sorted allows $O(\log(\text{deg}(u)))$ edge lookup and two-pointer intersections.
- **GPU Graph (`csr_graph` in `src/graph.h`):** Uses Compressed Sparse Row (CSR) format with `row` (size $n+1$) and `col` (size $2m$), storing undirected edges in both directions for contiguous memory access on the GPU.
- **Batch Cleanup (`resolve_batch`):** Real update streams can contain self-loops ($u = v$), out-of-range vertices, duplicate insertions, deletions of missing edges, or an edge inserted and deleted in the same batch. `resolve_batch` normalizes each edge key as $(\min(u, v) \ll 32) \mid \max(u, v)$ and produces clean sorted `net_del` and `net_ins` lists before running any kernel.

---

## 3. Implementation Details

### 3.1 Dynamic Triangle Counting (`src/triangle.cuh`, `src/cpu_algo.h`)

**CPU (`cpu_static_tc`, `cpu_dynamic_tc`):**
- Static counting uses degree orientation ($u \prec v$ when $\text{deg}(u) < \text{deg}(v)$, breaking ties by $u < v$) so each triangle is counted once.
- For dynamic updates, inserting $(u, v)$ adds $|N(u) \cap N(v)|$ triangles (counted before insertion), and deleting $(u, v)$ subtracts $|N(u) \cap N(v)|$ (counted before deletion).

**GPU (`tc_static_warp_kernel`, `tc_batch_delta_kernel`):**
- `tc_static_warp_kernel` assigns one warp (32 threads) per degree-oriented edge $(u, v)$. Threads in the warp stride over $u$'s neighbors, binary-search $v$'s neighbor list, and reduce the count using `__shfl_down_sync` before adding to the global sum with `atomicAdd`.
- `tc_batch_delta_kernel` processes deletions on the pre-batch CSR and insertions on the post-batch CSR, again using one warp per batch edge.
- If 2 or 3 edges of the same triangle appear in the same batch, naive counting would double- or triple-count that triangle. We avoid this by checking if the other edges of the triangle are also in the sorted batch; only the edge with the smallest batch index counts the triangle.

### 3.2 Dynamic Connected Components (`src/components.cuh`, `src/cpu_algo.h`)

**CPU (`cpu_static_cc`, `cpu_dynamic_cc`):**
- Static CC uses Union-Find with path compression and union-by-rank.
- Insertion-only updates call `uf.unite(u, v)` directly. When a batch contains deletions, the CPU recomputes Union-Find from the updated graph so component splits are always exact.

**GPU (`components.cuh`):**
- Static CC uses the Shiloach-Vishkin algorithm:
  1. `cc_init_kernel` initializes `comp[u] = u`.
  2. `cc_hook_csr_kernel` hooks higher component roots to lower ones using `atomicMin(&comp[hi], lo)`.
  3. `cc_jump_kernel` flattens trees via pointer jumping (`comp_out[u] = comp_in[comp_in[u]]`) until `changed == 0`.
- For insertion-only batches, `cc_hook_edges_kernel` runs only on the new edges followed by pointer jumping.
- For batches with deletions, `cc_mark_affected_kernel` and `cc_reset_affected_kernel` reset only the components touched by deleted edges, then re-run CSR hooking and pointer jumping.

---

## 4. Correctness Checking

Comparing only the component count is not enough because two different partitions can have the same number of components, and CPU Union-Find and GPU Shiloach-Vishkin can pick different root IDs. We use `normalize_components` to scan vertices $0 \dots n-1$ and assign canonical IDs ($0, 1, 2, \dots$) in order of first appearance, then compare the full arrays after every batch.

In addition to dataset tests, `src/cpu_test.cpp` and `./group_project test` check edge cases including empty graphs ($n=0$), single-vertex graphs ($n=1$), edgeless graphs, self-loops, complete graphs ($K_{80}$), bridge vs. cycle deletions, and 200 rounds of random fuzzing against brute-force triangle counting and BFS.

---

## 5. Cluster Environment

- **Cluster:** Bhavani HPC (`node001`)
- **GPU:** NVIDIA A30 (Ampere `sm_80`, 24 GB VRAM)
- **Software:** Linux, GCC 12.2.0 (`gnu12`), CUDA 11.3 (`cuda/11.3`), Driver 530.30.02
- **Build flags:** `nvcc -O2 -std=c++17 -arch=sm_80 -allow-unsupported-compiler`

---

## 6. Benchmark Results (Job `16281`, `results/benchmark.csv`)

### 6.1 Static Execution

| Algorithm | Dataset | $n$ | $m$ | CPU (ms) | GPU Kernel (ms) | GPU E2E (ms) | Kernel Speedup | E2E Speedup | GPU Mem | Status |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| TC | `small` | 20 | 19 | 0.001 | 0.011 | 0.130 | 0.06x | 0.01x | 0.57 KB | PASS |
| CC | `small` | 20 | 19 | 0.001 | 0.043 | 0.233 | 0.02x | 0.003x | 0.64 KB | PASS |
| TC | `medium` | 2,000 | 20,000 | 3.986 | 0.033 | 0.408 | 120.78x | 9.77x | 0.62 MB | PASS |
| CC | `medium` | 2,000 | 20,000 | 0.117 | 0.085 | 0.309 | 1.38x | 0.38x | 0.34 MB | PASS |
| TC | `skewed` | 10,000 | 49,985 | 3.364 | 0.066 | 0.583 | 50.97x | 5.77x | 1.56 MB | PASS |
| CC | `skewed` | 10,000 | 49,985 | 0.319 | 0.303 | 0.571 | 1.05x | 0.56x | 0.92 MB | PASS |
| TC | `clustered` | 5,000 | 24,273 | 2.325 | 0.037 | 0.486 | 62.84x | 4.78x | 0.58 MB | PASS |
| CC | `clustered` | 5,000 | 24,273 | 0.201 | 0.084 | 0.353 | 2.39x | 0.57x | 0.45 MB | PASS |
| TC | `large` | 20,000 | 200,000 | 42.297 | 0.259 | 2.858 | 163.31x | 14.80x | 6.18 MB | PASS |
| CC | `large` | 20,000 | 200,000 | 1.211 | 0.121 | 0.505 | 10.01x | 2.40x | 3.36 MB | PASS |

### 6.2 Dynamic Batch Updates (`large`: $n=20,000$, $m=200,000$, 1,000 updates)

| Algo | Batch Size | CPU Dyn (ms) | GPU Kernel (ms) | GPU E2E (ms) | Kernel Speedup | E2E Speedup | GPU Kernel Throughput | GPU E2E Throughput | Status |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| TC | 10 | 0.404 | 1.924 | 72.878 | 0.21x | 0.01x | 519,725 upd/s | 13,721 upd/s | PASS |
| TC | 50 | 0.375 | 0.440 | 15.237 | 0.85x | 0.02x | 2,271,080 upd/s | 65,629 upd/s | PASS |
| TC | 200 | 0.361 | 0.132 | 4.213 | 2.73x | 0.09x | 7,570,250 upd/s | 237,364 upd/s | PASS |
| CC | 10 | 121.145 | 12.042 | 93.647 | 10.06x | 1.29x | 83,041 upd/s | 10,678 upd/s | PASS |
| CC | 50 | 24.359 | 2.393 | 19.119 | 10.18x | 1.27x | 417,870 upd/s | 52,303 upd/s | PASS |
| CC | 200 | 6.433 | 0.598 | 5.165 | 10.76x | 1.25x | 1,672,200 upd/s | 193,614 upd/s | PASS |

---

## 7. Observations

1. **Static TC Speedup:** On `large`, static triangle counting drops from 42.297 ms on CPU to 0.259 ms GPU kernel time (163.31x kernel speedup, 14.80x end-to-end). On `small`, CPU is faster because the graph is tiny and kernel launch + PCIe transfer dominate.
2. **Effect of Batch Size:** With a small batch size (10), kernel launch and H2D/D2H transfer overhead dominate. Increasing the batch size from 10 to 200 improves GPU kernel throughput from 519,725 to 7,570,250 upd/s for TC and from 83,041 to 1,672,200 upd/s for CC.
3. **CC Deletions:** Because deletions require resetting affected components and re-hooking, larger batches reduce how often recomputation runs. The GPU Shiloach-Vishkin implementation stays around 10x faster than CPU at the kernel level across all batch sizes and ~1.25x-1.29x faster end-to-end on `large`.
4. **Memory Usage:** Both implementations use $O(n + m)$ memory, taking 6.18 MB (TC) and 3.36 MB (CC) on `large`.

---

## 8. Limitations & Future Work

- **Host-side CSR rebuilds:** Currently the updated CSR is rebuilt on the CPU and copied to the GPU each batch, which limits end-to-end speedup on dynamic TC. Maintaining a dynamic CSR or slab allocator on the GPU would cut down PCIe transfers.
- **Deletion handling in CC:** Using a dynamic spanning forest / Euler-tour tree on the GPU would avoid resetting whole affected components on edge deletions.
