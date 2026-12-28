#include "cuda_backend.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "cuda_kernels.h"

namespace {

constexpr std::size_t kInputsSize = (1 + kPrefillBatchSize) * sizeof(std::int32_t);

}  // namespace

CudaBackend::CudaBackend()
    : inputs_copied_(nullptr, destroy_event_cuda), decode_graph_(nullptr, destroy_graph_cuda) {
    set_cuda_device(0);
    load_kernels_cuda();
    argmax_result_ = Allocate(sizeof(std::int32_t));
    inputs_ = Allocate(kInputsSize);
    staged_inputs_ = Buffer(allocate_pinned_cuda(kInputsSize), kInputsSize, free_pinned_cuda);
    inputs_copied_.reset(create_event_cuda());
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

auto CudaBackend::SetInputs(std::span<const std::int32_t> tokens, int pos) -> void {
    CheckInputCount(tokens.size());
    wait_event_cuda(inputs_copied_.get());
    auto* staged = staged_inputs_.Get<std::int32_t>();
    staged[0] = pos;
    std::ranges::copy(tokens, staged + 1);
    upload_async_cuda(
        inputs_.Data(), staged, (1 + tokens.size()) * sizeof(std::int32_t), inputs_copied_.get()
    );
}

auto CudaBackend::PrepareDecode(std::function<void()> operations) -> void {
    decode_graph_.reset();
    begin_capture_cuda();
    try {
        operations();
    } catch (...) {
        abort_capture_cuda();
        throw;
    }
    decode_graph_.reset(end_capture_cuda());
}

auto CudaBackend::RunDecode() -> void {
    if (!decode_graph_) {
        throw std::logic_error("RunDecode needs PrepareDecode first");
    }
    launch_graph_cuda(decode_graph_.get());
}

auto CudaBackend::Embedding(
    float* out, const std::bfloat16_t* table, int dim, int batch_size
) -> void {
    embedding_gpu(out, table, inputs_.Get<std::int32_t>() + 1, dim, batch_size);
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
    int n_heads, int n_kv_heads, int head_dim,
    float eps, float theta, int rotary_dim, int batch_size
) -> void {
    qk_norm_rope_and_update_cache(
        q, k, v, cache_k, cache_v, q_norm, k_norm,
        n_heads, n_kv_heads, head_dim, inputs_.Get<std::int32_t>(),
        eps, theta, rotary_dim, batch_size
    );
}

auto CudaBackend::Attention(
    float* out, float* scores, const float* q,
    const std::bfloat16_t* cache_k, const std::bfloat16_t* cache_v,
    int head_dim, int n_heads, int n_kv_heads,
    int max_seq_len, int batch_size
) -> void {
    attn_gpu(
        out, scores, q, cache_k, cache_v,
        head_dim, n_heads, n_kv_heads, inputs_.Get<std::int32_t>(), max_seq_len, batch_size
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
