#include "cpu_backend.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>
#include <span>
#include <stdexcept>

#include "cpu_kernels.h"
#include "sampler.h"

namespace {

void FreeHost(void* data) {
    std::free(data);
}

void AddInto(float* destination, const float* source, std::size_t count) {
    #pragma omp parallel for
    for (std::size_t i = 0; i < count; ++i) {
        destination[i] += source[i];
    }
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

auto CpuBackend::SetInputs(std::span<const std::int32_t> tokens, int pos) -> void {
    CheckInputCount(tokens.size(), PromptChunk());
    tokens_.assign(tokens.begin(), tokens.end());
    pos_ = pos;
}

auto CpuBackend::Embedding(
    float* out, const std::bfloat16_t* table, int dim, int batch_size
) -> void {
    const auto width = static_cast<size_t>(dim);
    for (size_t t = 0; t < static_cast<size_t>(batch_size); ++t) {
        const auto row = static_cast<size_t>(tokens_[t]);
        std::copy_n(table + row * width, width, out + t * width);
    }
}

auto CpuBackend::RmsNorm(
    float* out, const float* x, const std::bfloat16_t* weight,
    float eps, int dim, int batch_size
) -> void {
    rmsnorm_cpu(out, x, weight, eps, dim, batch_size);
}

auto CpuBackend::Matmul(
    float* out, const float* x, const std::bfloat16_t* weight,
    int n, int m, int batch_size
) -> void {
    matmul_cpu(out, x, weight, n, m, batch_size);
}

auto CpuBackend::MatmulAdd(
    float* x, float* scratch, const float* in, const std::bfloat16_t* weight,
    int n, int m, int batch_size
) -> void {
    matmul_cpu(scratch, in, weight, n, m, batch_size);
    AddInto(x, scratch, static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(n));
}

auto CpuBackend::ProjectQkv(
    float* q, float* k, float* v, const float* x,
    const std::bfloat16_t* wq, const std::bfloat16_t* wk, const std::bfloat16_t* wv,
    int q_dim, int kv_dim, int m, int batch_size
) -> void {
    matmul_cpu(q, x, wq, q_dim, m, batch_size);
    matmul_cpu(k, x, wk, kv_dim, m, batch_size);
    matmul_cpu(v, x, wv, kv_dim, m, batch_size);
}

auto CpuBackend::QkNormRopeAndUpdateCache(
    float* q, float* k, const float* v,
    std::bfloat16_t* cache_k, std::bfloat16_t* cache_v,
    const std::bfloat16_t* q_norm, const std::bfloat16_t* k_norm,
    int n_heads, int n_kv_heads, int head_dim,
    float eps, float theta, int rotary_dim, int batch_size
) -> void {
    const int pos = pos_;
    const auto num_tokens = static_cast<size_t>(batch_size);
    const auto q_dim = n_heads * head_dim;
    const auto kv_dim = n_kv_heads * head_dim;

    #pragma omp parallel for collapse(2)
    for (size_t t = 0; t < num_tokens; ++t) {
        for (int head = 0; head < n_heads; ++head) {
            auto* q_head = q + t * q_dim + head * head_dim;
            rmsnorm_cpu(q_head, q_head, q_norm, eps, head_dim);
        }
    }

    #pragma omp parallel for collapse(2)
    for (size_t t = 0; t < num_tokens; ++t) {
        for (int head = 0; head < n_kv_heads; ++head) {
            auto* k_head = k + t * kv_dim + head * head_dim;
            rmsnorm_cpu(k_head, k_head, k_norm, eps, head_dim);
        }
    }

    #pragma omp parallel for
    for (size_t t = 0; t < num_tokens; ++t) {
        const auto token_pos = pos + static_cast<int>(t);
        rope_cpu(q + t * q_dim, q_dim, head_dim, token_pos, theta, rotary_dim);
        rope_cpu(k + t * kv_dim, kv_dim, head_dim, token_pos, theta, rotary_dim);
    }

    const auto start = static_cast<size_t>(pos);
    #pragma omp parallel for
    for (size_t t = 0; t < num_tokens; ++t) {
        const auto kv_pos = start + t;
        const float* k_token = k + t * kv_dim;
        const float* v_token = v + t * kv_dim;
        auto* k_slot = cache_k + kv_pos * kv_dim;
        auto* v_slot = cache_v + kv_pos * kv_dim;

        for (int i = 0; i < kv_dim; ++i) {
            k_slot[i] = static_cast<std::bfloat16_t>(k_token[i]);
            v_slot[i] = static_cast<std::bfloat16_t>(v_token[i]);
        }
    }
}

auto CpuBackend::Attention(
    float* out, float* scores, const float* q,
    const std::bfloat16_t* cache_k, const std::bfloat16_t* cache_v,
    int head_dim, int n_heads, int n_kv_heads,
    int max_seq_len, int batch_size
) -> void {
    const int pos = pos_;
    const auto num_tokens = static_cast<size_t>(batch_size);
    const auto q_dim = n_heads * head_dim;
    const int queries_per_kv_head = n_heads / n_kv_heads;

    // Each query attends only through its own position, preserving causality even
    // though the complete chunk has already been written to the KV cache.
    #pragma omp parallel for collapse(2)
    for (size_t t = 0; t < num_tokens; ++t) {
        for (int head = 0; head < n_heads; ++head) {
            const int kv_head = head / queries_per_kv_head;
            const auto kv_len = pos + static_cast<int>(t) + 1;
            attn_cpu(
                out + t * q_dim + head * head_dim,
                scores + (t * n_heads + head) * max_seq_len,
                q + t * q_dim + head * head_dim,
                cache_k + kv_head * head_dim,
                cache_v + kv_head * head_dim,
                head_dim,
                n_kv_heads,
                kv_len
            );
        }
    }
}

auto CpuBackend::FeedForward(
    float* x, float* scratch, float* lin1, float* lin2, const float* in,
    const std::bfloat16_t* w1, const std::bfloat16_t* w2, const std::bfloat16_t* w3,
    int hidden_dim, int dim, int batch_size
) -> void {
    ffn_cpu(scratch, lin1, lin2, in, w1, w2, w3, hidden_dim, dim, batch_size);
    AddInto(x, scratch, static_cast<std::size_t>(batch_size) * static_cast<std::size_t>(dim));
}

auto CpuBackend::SelectToken(const float* logits, int count) -> void {
    const auto token =
        Sampler::Greedy(std::span<const float>(logits, static_cast<std::size_t>(count)));
    pos_ += static_cast<int>(tokens_.size());
    tokens_.assign(1, token);
    selected_.push_back(token);
}

auto CpuBackend::ReadToken() -> std::int32_t {
    if (selected_.empty()) {
        throw std::logic_error("ReadToken has no selected token to read");
    }
    const auto token = selected_.front();
    selected_.pop_front();
    return token;
}
