#include "cpu_backend.h"

#include <cstdlib>
#include <cstring>
#include <new>

namespace {

void FreeHost(void* data) {
    std::free(data);
}

}  // namespace

auto CpuBackend::Allocate(std::size_t size) -> Buffer {
    if (size == 0) {
        return {};
    }
    void* data = std::calloc(size, 1);
    if (data == nullptr) {
        throw std::bad_alloc();
    }
    return Buffer(data, size, FreeHost);
}

auto CpuBackend::Upload(const void* host, std::size_t size) -> Buffer {
    if (size == 0) {
        return {};
    }
    void* data = std::malloc(size);
    if (data == nullptr) {
        throw std::bad_alloc();
    }
    std::memcpy(data, host, size);
    return Buffer(data, size, FreeHost);
}

auto CpuBackend::Download(void* host, const void* device, std::size_t size) -> void {
    if (size != 0) {
        std::memcpy(host, device, size);
    }
}

auto CpuBackend::Synchronize() -> void {}
