#ifndef CPU_BACKEND_H
#define CPU_BACKEND_H
#include "backend.h"

class CpuBackend final : public Backend {
public:
    Buffer Allocate(std::size_t size) override;
    Buffer Upload(const void* host, std::size_t size) override;
    void Download(void* host, const void* device, std::size_t size) override;
    void Synchronize() override;
};

#endif
