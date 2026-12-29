#include "backend.h"

#include <stdexcept>
#include <string>
#include <utility>

#include "cpu_backend.h"
#if QWEN3_HAS_CUDA
#include "cuda_backend.h"
#endif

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

auto CheckInputCount(std::size_t count, std::size_t limit) -> void {
    if (count == 0 || count > limit) {
        throw std::invalid_argument("a forward pass takes 1 to " + std::to_string(limit) + " tokens");
    }
}

auto Backend::RunDecode() -> void {
    if (!decode_) {
        throw std::logic_error("RunDecode needs PrepareDecode first");
    }
    decode_();
}

auto CreateBackend(Device device) -> std::unique_ptr<Backend> {
    if (device == Device::GPU) {
#if QWEN3_HAS_CUDA
        return std::make_unique<CudaBackend>();
#else
        throw std::runtime_error("GPU inference is unavailable in this CPU-only build");
#endif
    }
    return std::make_unique<CpuBackend>();
}
