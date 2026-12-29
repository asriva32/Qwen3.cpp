#ifndef PROFILING_BACKEND_H
#define PROFILING_BACKEND_H
#include <array>
#include <chrono>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include "backend.h"

enum class ProfilePhase {
    Prefill,
    Decode
};

struct ProfileEntry {
    std::string operation;
    std::size_t calls = 0;
    double seconds = 0.0;
};

class ProfilingBackend final : public Backend {
public:
    explicit ProfilingBackend(std::unique_ptr<Backend> inner);

    void Reset();
    void BeginPhase(ProfilePhase phase);
    void EndPhase();
    std::vector<ProfileEntry> Entries(ProfilePhase phase) const;

    Buffer Allocate(std::size_t size) override;
    Buffer Upload(const void* host, std::size_t size) override;
    void Download(void* host, const void* device, std::size_t size) override;
    void Synchronize() override;

    std::size_t PromptChunk() const override;
    std::size_t AttentionScoreRows(int head_dim) const override;
    void SetInputs(std::span<const std::int32_t> tokens, int pos) override;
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

private:
    template <typename Operation>
    auto Time(std::string_view operation, Operation run) -> decltype(run());
    void Record(std::string_view operation, std::chrono::steady_clock::time_point start);

    std::unique_ptr<Backend> inner_;
    std::optional<ProfilePhase> phase_;
    std::array<std::map<std::string, ProfileEntry, std::less<>>, 2> entries_;
};

#endif
