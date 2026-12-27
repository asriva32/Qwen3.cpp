#ifndef CUDA_BACKEND_H
#define CUDA_BACKEND_H
#include "backend.h"

class CudaBackend final : public Backend {
public:
    CudaBackend();

    Buffer Allocate(std::size_t size) override;
    Buffer Upload(const void* host, std::size_t size) override;
    void Download(void* host, const void* device, std::size_t size) override;
    void Synchronize() override;
};

#endif
