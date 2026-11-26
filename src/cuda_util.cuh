#ifndef CUDA_UTIL_CUH
#define CUDA_UTIL_CUH

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define cuda_check(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "cuda error at %s:%d -> %s\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(err));              \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

inline void print_gpu_info() {
    int dev = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        printf("gpu: %s (sm_%d%d, %.1f MB free / %.1f MB total)\n",
               prop.name, prop.major, prop.minor,
               free_b / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0));
    }
}

#endif

