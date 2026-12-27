#ifndef BACKEND_H
#define BACKEND_H
#include <cstddef>
#include <memory>
#include "utils.h"

class Buffer {
public:
    using FreeFunction = void (*)(void*);

    Buffer() noexcept = default;
    Buffer(void* data, std::size_t size, FreeFunction free) noexcept;
    ~Buffer();

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    template <typename T>
    T* Get() const noexcept {
        return static_cast<T*>(data_);
    }

    void* Data() const noexcept {
        return data_;
    }

    std::size_t Size() const noexcept {
        return size_;
    }

private:
    void Release() noexcept;

    void* data_ = nullptr;
    std::size_t size_ = 0;
    FreeFunction free_ = nullptr;
};

class Backend {
public:
    virtual ~Backend() = default;

    virtual Buffer Allocate(std::size_t size) = 0;
    virtual Buffer Upload(const void* host, std::size_t size) = 0;
    virtual void Download(void* host, const void* device, std::size_t size) = 0;
    virtual void Synchronize() = 0;
};

std::unique_ptr<Backend> CreateBackend(Device device);

#endif
