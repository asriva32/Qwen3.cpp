#include <cuda_runtime.h>

// Lets the parity test skip, instead of aborting, on a machine without a GPU.
int CudaDeviceCount() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}
