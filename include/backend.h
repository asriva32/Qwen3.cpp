#ifndef BACKEND_H
#define BACKEND_H
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdfloat>
#include <utility>
#include "utils.h"

void CheckInputCount(std::size_t count, std::size_t limit);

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

    virtual std::size_t PromptChunk() const {
        return 128;
    }
    // Rows of attention scores a pass needs, for State to size its buffer.
    virtual std::size_t AttentionScoreRows(int head_dim) const {
        static_cast<void>(head_dim);
        return PromptChunk();
    }
    virtual void SetInputs(std::span<const std::int32_t> tokens, int pos) = 0;
    virtual void PrepareDecode(std::function<void()> operations) {
        decode_ = std::move(operations);
    }
    virtual void RunDecode();
    virtual void Embedding(
        float* out, const std::bfloat16_t* table, int dim, int batch_size
    ) = 0;
    virtual void RmsNorm(
        float* out, const float* x, const std::bfloat16_t* weight,
        float eps, int dim, int batch_size
    ) = 0;
    virtual void Matmul(
        float* out, const float* x, const std::bfloat16_t* weight,
        int n, int m, int batch_size
    ) = 0;
    virtual void MatmulAdd(
        float* x, float* scratch, const float* in, const std::bfloat16_t* weight,
        int n, int m, int batch_size
    ) = 0;
    virtual void ProjectQkv(
        float* q, float* k, float* v, const float* x,
        const std::bfloat16_t* wq, const std::bfloat16_t* wk, const std::bfloat16_t* wv,
        int q_dim, int kv_dim, int m, int batch_size
    ) = 0;
    virtual void QkNormRopeAndUpdateCache(
        float* q, float* k, const float* v,
        std::bfloat16_t* cache_k, std::bfloat16_t* cache_v,
        const std::bfloat16_t* q_norm, const std::bfloat16_t* k_norm,
        int n_heads, int n_kv_heads, int head_dim,
        float eps, float theta, int rotary_dim, int batch_size
    ) = 0;
    virtual void Attention(
        float* out, float* scores, const float* q,
        const std::bfloat16_t* cache_k, const std::bfloat16_t* cache_v,
        int head_dim, int n_heads, int n_kv_heads,
        int max_seq_len, int batch_size
    ) = 0;
    virtual void FeedForward(
        float* x, float* scratch, float* lin1, float* lin2, const float* in,
        const std::bfloat16_t* w1, const std::bfloat16_t* w2, const std::bfloat16_t* w3,
        int hidden_dim, int dim, int batch_size
    ) = 0;
    virtual void SelectToken(const float* logits, int count) = 0;
    virtual std::int32_t ReadToken() = 0;
    // The logits behind the last token ReadToken returned, kept while the next step runs.
    virtual const float* SelectedLogits() {
        return nullptr;
    }

private:
    std::function<void()> decode_;
};

std::unique_ptr<Backend> CreateBackend(Device device);

#endif
