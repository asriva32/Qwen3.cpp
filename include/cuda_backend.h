#ifndef CUDA_BACKEND_H
#define CUDA_BACKEND_H
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include "backend.h"

class CudaBackend final : public Backend {
public:
    CudaBackend();

    Buffer Allocate(std::size_t size) override;
    Buffer Upload(const void* host, std::size_t size) override;
    void Download(void* host, const void* device, std::size_t size) override;
    void Synchronize() override;

    std::size_t PromptChunk() const override;
    std::size_t AttentionScoreRows(int head_dim) const override;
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
    void MatmulAdd(
        float* x, float* scratch, const float* in, const std::bfloat16_t* weight,
        int n, int m, int batch_size
    ) override;
    void ProjectQkv(
        float* q, float* k, float* v, const float* x,
        const std::bfloat16_t* wq, const std::bfloat16_t* wk, const std::bfloat16_t* wv,
        int q_dim, int kv_dim, int m, int batch_size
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
        float* x, float* scratch, float* lin1, float* lin2, const float* in,
        const std::bfloat16_t* w1, const std::bfloat16_t* w2, const std::bfloat16_t* w3,
        int hidden_dim, int dim, int batch_size
    ) override;
    void SelectToken(const float* logits, int count) override;
    std::int32_t ReadToken() override;
    const float* SelectedLogits() override;

private:
    using Handle = std::unique_ptr<void, void (*)(void*)>;

    void Selected();
    bool PromptAttention(int head_dim) const;
    std::bfloat16_t* Rounded(std::size_t count);

    // The start of rounded_ holds the first `count` values of `from` rounded to BF16. Valid for
    // the next backend call only: every entry point that can write or allocate memory takes it
    // first.
    struct RoundedCopy {
        const float* from = nullptr;
        std::size_t count = 0;
    };
    RoundedCopy TakeCopy() { return std::exchange(copy_, {}); }
    // rounded_ with room for size values; sets x to null when copy already holds its first count.
    std::bfloat16_t* RoundedInput(
        const float*& x, std::size_t count, std::size_t size, RoundedCopy copy
    );

    Buffer inputs_;
    Buffer selection_;
    Buffer read_tokens_;
    Buffer selected_logits_;
    std::vector<Handle> tokens_ready_;
    std::uint64_t selected_ = 0;
    std::uint64_t read_ = 0;
    bool recording_ = false;
    int recorded_selections_ = 0;
    Buffer staged_inputs_;
    Handle inputs_copied_;
    Handle decode_graph_;
    Buffer rounded_;
    RoundedCopy copy_;
    bool tensor_cores_ = false;
};

#endif
