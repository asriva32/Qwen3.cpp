#ifndef CUDA_BACKEND_H
#define CUDA_BACKEND_H
#include <memory>
#include "backend.h"

class CudaBackend final : public Backend {
public:
    CudaBackend();

    Buffer Allocate(std::size_t size) override;
    Buffer Upload(const void* host, std::size_t size) override;
    void Download(void* host, const void* device, std::size_t size) override;
    void Synchronize() override;

    void SetInputs(std::span<const std::int32_t> tokens, int pos) override;
    void PrepareDecode(std::function<void()> operations) override;
    void RunDecode() override;
    void Embedding(
        float* out, const std::bfloat16_t* table, int dim, int batch_size
    ) override;
    void RmsNorm(
        float* out, const float* x, const std::bfloat16_t* weight,
        float eps, int dim, int batch_size
    ) override;
    void Matmul(
        float* out, const float* x, const std::bfloat16_t* weight,
        int n, int m, int batch_size
    ) override;
    void QkNormRopeAndUpdateCache(
        float* q, float* k, const float* v,
        std::bfloat16_t* cache_k, std::bfloat16_t* cache_v,
        const std::bfloat16_t* q_norm, const std::bfloat16_t* k_norm,
        int n_heads, int n_kv_heads, int head_dim,
        float eps, float theta, int rotary_dim, int batch_size
    ) override;
    void Attention(
        float* out, float* scores, const float* q,
        const std::bfloat16_t* cache_k, const std::bfloat16_t* cache_v,
        int head_dim, int n_heads, int n_kv_heads,
        int max_seq_len, int batch_size
    ) override;
    void FeedForward(
        float* out, float* lin1, float* lin2, const float* x,
        const std::bfloat16_t* w1, const std::bfloat16_t* w2, const std::bfloat16_t* w3,
        int hidden_dim, int dim, int batch_size
    ) override;
    void Add(float* destination, const float* source, std::size_t count) override;
    std::int32_t Argmax(const float* values, int count) override;

private:
    Buffer argmax_result_;
    Buffer inputs_;
    Buffer staged_inputs_;
    std::unique_ptr<void, void (*)(void*)> inputs_copied_;
    std::unique_ptr<void, void (*)(void*)> decode_graph_;
};

#endif
