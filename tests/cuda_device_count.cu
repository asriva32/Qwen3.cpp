#include <cuda_runtime.h>

#include "cuda_kernels.h"

int CudaDeviceCount() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

bool CudaTensorCores() {
    return bf16_matmul_cuda();
}
