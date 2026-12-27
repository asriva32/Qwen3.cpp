#include "cuda_backend.h"

#include "cuda_kernels.h"

CudaBackend::CudaBackend() {
    set_cuda_device(0);
}

auto CudaBackend::Allocate(std::size_t size) -> Buffer {
    return Buffer(allocate_cuda_zeroed(size), size, free_cuda);
}

auto CudaBackend::Upload(const void* host, std::size_t size) -> Buffer {
    return Buffer(upload_cuda(host, size), size, free_cuda);
}

auto CudaBackend::Download(void* host, const void* device, std::size_t size) -> void {
    download_cuda(host, device, size);
}

auto CudaBackend::Synchronize() -> void {
    synchronize_cuda();
}
