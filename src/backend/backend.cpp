#include "backend.h"

#include <stdexcept>
#include <utility>

#include "cpu_backend.h"
#include "cuda_backend.h"
#include "cuda_kernels.h"

Buffer::Buffer(void* data, std::size_t size, FreeFunction free) noexcept
    : data_(data), size_(size), free_(free) {}

Buffer::~Buffer() {
    Release();
}

Buffer::Buffer(Buffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      free_(std::exchange(other.free_, nullptr)) {}

auto Buffer::operator=(Buffer&& other) noexcept -> Buffer& {
    if (this != &other) {
        Release();
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        free_ = std::exchange(other.free_, nullptr);
    }
    return *this;
}

auto Buffer::Release() noexcept -> void {
    if (data_ != nullptr && free_ != nullptr) {
        free_(data_);
    }
    data_ = nullptr;
    size_ = 0;
    free_ = nullptr;
}

auto CreateBackend(Device device) -> std::unique_ptr<Backend> {
    if (device == Device::GPU) {
        if (!cuda_backend_available()) {
            throw std::runtime_error(
                "GPU inference is unavailable in this CPU-only build"
            );
        }
        return std::make_unique<CudaBackend>();
    }
    return std::make_unique<CpuBackend>();
}
