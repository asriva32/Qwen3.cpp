#ifndef CUDA_KERNELS_H
#define CUDA_KERNELS_H
#include <cstddef>

extern "C" void* upload_cuda(const void* host, size_t size);
extern "C" void* allocate_cuda_zeroed(size_t size);
extern "C" void free_cuda(void* device);
extern "C" void set_cuda_device(int device);
extern "C" void download_cuda(void* host, const void* device, size_t size);
extern "C" void synchronize_cuda();
bool cuda_backend_available() noexcept;

#endif
