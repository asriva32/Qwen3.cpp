#include "cuda_backend.h"

#include "cuda_kernels.h"

CudaBackend::CudaBackend() {
    set_cuda_device(0);
    argmax_result_ = Allocate(sizeof(std::int32_t));
}

auto CudaBackend::Allocate(std::size_t size) -> Buffer {
    return Buffer(allocate_cuda_zeroed(size), size, free_cuda);
}

auto CudaBackend::Upload(const void* host, std::size_t size) -> Buffer {
    return Buffer(upload_cuda(host, size), size, free_cuda);
}

auto CudaBackend::Download(void* host, const void* device, std::size_t size) -> void {
    download_cuda(host, device, size);
}

auto CudaBackend::Synchronize() -> void {
    synchronize_cuda();
}

auto CudaBackend::Embedding(float* out, const std::bfloat16_t* row, int dim) -> void {
    embedding_gpu(out, row, dim);
}

auto CudaBackend::RmsNorm(
    float* out, const float* x, const std::bfloat16_t* weight,
    float eps, int dim, int batch_size
) -> void {
    rmsnorm_gpu(out, x, weight, eps, dim, batch_size);
}

auto CudaBackend::Matmul(
    float* out, const float* x, const std::bfloat16_t* weight,
    int n, int m, int batch_size
) -> void {
    matmul_gpu(out, x, weight, n, m, batch_size);
}

auto CudaBackend::QkNormRopeAndUpdateCache(
    float* q, float* k, const float* v,
    std::bfloat16_t* cache_k, std::bfloat16_t* cache_v,
    const std::bfloat16_t* q_norm, const std::bfloat16_t* k_norm,
    int n_heads, int n_kv_heads, int head_dim, int pos,
    float eps, float theta, int rotary_dim, int batch_size
) -> void {
    qk_norm_rope_and_update_cache(
        q, k, v, cache_k, cache_v, q_norm, k_norm,
        n_heads, n_kv_heads, head_dim, pos, pos,
        eps, theta, rotary_dim, batch_size
    );
}

auto CudaBackend::Attention(
    float* out, float* scores, const float* q,
    const std::bfloat16_t* cache_k, const std::bfloat16_t* cache_v,
    int head_dim, int n_heads, int n_kv_heads, int pos,
    int max_seq_len, int batch_size
) -> void {
    attn_gpu(
        out, scores, q, cache_k, cache_v,
        head_dim, n_heads, n_kv_heads, pos + 1, max_seq_len, batch_size
    );
}

auto CudaBackend::FeedForward(
    float* out, float* lin1, float* lin2, const float* x,
    const std::bfloat16_t* w1, const std::bfloat16_t* w2, const std::bfloat16_t* w3,
    int hidden_dim, int dim, int batch_size
) -> void {
    ffn_gpu(out, lin1, lin2, x, w1, w2, w3, hidden_dim, dim, batch_size);
}

auto CudaBackend::Add(float* destination, const float* source, std::size_t count) -> void {
    add_gpu(destination, source, count);
}

auto CudaBackend::Argmax(const float* values, int count) -> std::int32_t {
    auto* result = argmax_result_.Get<std::int32_t>();
    argmax_gpu(result, values, count);
    std::int32_t token = 0;
    download_cuda(&token, result, sizeof(token));
    return token;
}
