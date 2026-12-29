#include "cuda_backend.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "cuda_kernels.h"

namespace {

constexpr std::size_t kLargestChunk = 512;
constexpr std::size_t kInputsSize = (2 + kLargestChunk) * sizeof(std::int32_t);
constexpr int kTokenRing = 8;
constexpr std::size_t kTokenRingSize = kTokenRing * sizeof(std::int32_t);

struct Selection {
    float partial_values[kSelectBlocks];
    std::int32_t partial_indices[kSelectBlocks];
    std::int32_t tokens[kTokenRing];
    std::uint32_t count;
};

}  // namespace

CudaBackend::CudaBackend()
    : inputs_copied_(nullptr, destroy_event_cuda), decode_graph_(nullptr, destroy_graph_cuda) {
    set_cuda_device(0);
    load_kernels_cuda();
    tensor_cores_ = bf16_matmul_cuda();
    inputs_ = Allocate(kInputsSize);
    selection_ = Allocate(sizeof(Selection));
    staged_inputs_ = Buffer(allocate_pinned_cuda(kInputsSize), kInputsSize, free_pinned_cuda);
    read_tokens_ = Buffer(allocate_pinned_cuda(kTokenRingSize), kTokenRingSize, free_pinned_cuda);
    inputs_copied_.reset(create_event_cuda());
    for (int i = 0; i < kTokenRing; ++i) {
        tokens_ready_.emplace_back(create_event_cuda(), destroy_event_cuda);
    }
}

auto CudaBackend::Allocate(std::size_t size) -> Buffer {
    TakeCopy();
    return Buffer(allocate_cuda_zeroed(size), size, free_cuda);
}

auto CudaBackend::Upload(const void* host, std::size_t size) -> Buffer {
    TakeCopy();
    return Buffer(upload_cuda(host, size), size, free_cuda);
}

auto CudaBackend::Download(void* host, const void* device, std::size_t size) -> void {
    TakeCopy();
    download_cuda(host, device, size);
}

auto CudaBackend::Synchronize() -> void {
    synchronize_cuda();
}

auto CudaBackend::PromptChunk() const -> std::size_t {
    return tensor_cores_ ? kLargestChunk : 128;
}

auto CudaBackend::AttentionScoreRows(int head_dim) const -> std::size_t {
    return PromptAttention(head_dim) ? 1 : PromptChunk();
}

auto CudaBackend::PromptAttention(int head_dim) const -> bool {
    return tensor_cores_ && head_dim <= kPromptAttentionMaxHeadDim;
}

auto CudaBackend::SetInputs(std::span<const std::int32_t> tokens, int pos) -> void {
    TakeCopy();
    CheckInputCount(tokens.size(), PromptChunk());
    wait_event_cuda(inputs_copied_.get());
    auto* staged = staged_inputs_.Get<std::int32_t>();
    staged[0] = pos;
    staged[1] = static_cast<std::int32_t>(tokens.size());
    std::ranges::copy(tokens, staged + 2);
    upload_async_cuda(
        inputs_.Data(), staged, (2 + tokens.size()) * sizeof(std::int32_t), inputs_copied_.get()
    );
}

auto CudaBackend::PrepareDecode(std::function<void()> operations) -> void {
    TakeCopy();
    decode_graph_.reset();
    recorded_selections_ = 0;
    begin_capture_cuda();
    recording_ = true;
    try {
        operations();
    } catch (...) {
        TakeCopy();
        recording_ = false;
        abort_capture_cuda();
        throw;
    }
    TakeCopy();
    recording_ = false;
    decode_graph_.reset(end_capture_cuda());
}

auto CudaBackend::RunDecode() -> void {
    TakeCopy();
    if (!decode_graph_) {
        throw std::logic_error("RunDecode needs PrepareDecode first");
    }
    if (selected_ - read_ + recorded_selections_ > kTokenRing) {
        throw std::logic_error("Too many selected tokens are unread");
    }
    launch_graph_cuda(decode_graph_.get());
    for (int i = 0; i < recorded_selections_; ++i) {
        Selected();
    }
}

auto CudaBackend::Embedding(
    float* out, const std::bfloat16_t* table, int dim, int batch_size
) -> void {
    TakeCopy();
    embedding_gpu(out, table, inputs_.Get<std::int32_t>() + 2, dim, batch_size);
}

auto CudaBackend::RmsNorm(
    float* out, const float* x, const std::bfloat16_t* weight,
    float eps, int dim, int batch_size
) -> void {
    TakeCopy();
    if (batch_size > 1 && tensor_cores_) {
        const auto count = static_cast<std::size_t>(batch_size) * dim;
        rmsnorm_bf16_gpu(out, Rounded(count), x, weight, eps, dim, batch_size);
        copy_ = {out, count};
        return;
    }
    rmsnorm_gpu(out, x, weight, eps, dim, batch_size);
}

auto CudaBackend::Matmul(
    float* out, const float* x, const std::bfloat16_t* weight,
    int n, int m, int batch_size
) -> void {
    TakeCopy();
    matmul_gpu(out, x, weight, n, m, batch_size);
}

auto CudaBackend::MatmulAdd(
    float* x, float* scratch, const float* in, const std::bfloat16_t* weight,
    int n, int m, int batch_size
) -> void {
    const auto copy = TakeCopy();
    if (batch_size > 1 && tensor_cores_) {
        const auto count = static_cast<std::size_t>(batch_size) * m;
        auto* rounded = RoundedInput(in, count, count, copy);
        matmul_add_bf16_gpu(x, rounded, in, weight, n, m, batch_size);
        return;
    }
    matmul_add_gpu(x, scratch, in, weight, n, m, batch_size);
}

auto CudaBackend::ProjectQkv(
    float* q, float* k, float* v, const float* x,
    const std::bfloat16_t* wq, const std::bfloat16_t* wk, const std::bfloat16_t* wv,
    int q_dim, int kv_dim, int m, int batch_size
) -> void {
    const auto copy = TakeCopy();
    if (batch_size > 1 && tensor_cores_) {
        const auto count = static_cast<std::size_t>(batch_size) * m;
        auto* rounded = RoundedInput(x, count, count, copy);
        project_qkv_bf16_gpu(q, k, v, rounded, x, wq, wk, wv, q_dim, kv_dim, m, batch_size);
        return;
    }
    project_qkv_gpu(q, k, v, x, wq, wk, wv, q_dim, kv_dim, m, batch_size);
}

auto CudaBackend::QkNormRopeAndUpdateCache(
    float* q, float* k, const float* v,
    std::bfloat16_t* cache_k, std::bfloat16_t* cache_v,
    const std::bfloat16_t* q_norm, const std::bfloat16_t* k_norm,
    int n_heads, int n_kv_heads, int head_dim,
    float eps, float theta, int rotary_dim, int batch_size
) -> void {
    TakeCopy();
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
    TakeCopy();
    if (batch_size > 1 && PromptAttention(head_dim)) {
        const auto count = static_cast<std::size_t>(batch_size) * n_heads * head_dim;
        attn_prompt_bf16_gpu(
            out, Rounded(count), q, cache_k, cache_v, head_dim, n_heads, n_kv_heads,
            inputs_.Get<std::int32_t>(), batch_size
        );
        copy_ = {out, count};
        return;
    }
    attn_gpu(
        out, scores, q, cache_k, cache_v,
        head_dim, n_heads, n_kv_heads, inputs_.Get<std::int32_t>(), max_seq_len, batch_size
    );
}

auto CudaBackend::FeedForward(
    float* x, float* scratch, float* lin1, float* lin2, const float* in,
    const std::bfloat16_t* w1, const std::bfloat16_t* w2, const std::bfloat16_t* w3,
    int hidden_dim, int dim, int batch_size
) -> void {
    const auto copy = TakeCopy();
    if (batch_size > 1 && tensor_cores_) {
        auto* rounded = RoundedInput(
            in, static_cast<std::size_t>(batch_size) * dim,
            ffn_bf16_rounded_count(hidden_dim, dim, batch_size), copy
        );
        ffn_add_bf16_gpu(x, rounded, lin1, lin2, in, w1, w2, w3, hidden_dim, dim, batch_size);
        return;
    }
    ffn_add_gpu(x, scratch, lin1, lin2, in, w1, w2, w3, hidden_dim, dim, batch_size);
}

auto CudaBackend::Rounded(std::size_t count) -> std::bfloat16_t* {
    const auto size = count * sizeof(std::bfloat16_t);
    if (rounded_.Size() < size) {
        synchronize_cuda();
        rounded_ = Allocate(size);
    }
    return rounded_.Get<std::bfloat16_t>();
}

auto CudaBackend::RoundedInput(
    const float*& x, std::size_t count, std::size_t size, RoundedCopy copy
) -> std::bfloat16_t* {
    const bool kept = rounded_.Size() >= size * sizeof(std::bfloat16_t);
    if (kept && copy.from == x && copy.count == count) {
        x = nullptr;
    }
    return Rounded(size);
}

auto CudaBackend::SelectToken(const float* logits, int count) -> void {
    TakeCopy();
    if (selected_ - read_ >= kTokenRing) {
        throw std::logic_error("Too many selected tokens are unread");
    }
    const auto copy_size = 2 * static_cast<std::size_t>(count) * sizeof(float);
    if (selected_logits_.Size() < copy_size) {
        if (decode_graph_ || selected_ != read_) {
            throw std::logic_error("SelectToken cannot grow its logits copies now");
        }
        selected_logits_ = Buffer(allocate_cuda_uncaptured(copy_size), copy_size, free_cuda);
    }
    auto* selection = selection_.Get<Selection>();
    select_token_gpu(
        selection->tokens, &selection->count, kTokenRing, inputs_.Get<std::int32_t>(),
        selection->partial_values, selection->partial_indices, logits, count,
        selected_logits_.Get<float>(), selected_logits_.Size() / (2 * sizeof(float))
    );
    download_async_cuda(read_tokens_.Data(), selection->tokens, kTokenRingSize);
    if (recording_) {
        ++recorded_selections_;
    } else {
        Selected();
    }
}

auto CudaBackend::Selected() -> void {
    record_event_cuda(tokens_ready_[selected_ % kTokenRing].get());
    ++selected_;
}

auto CudaBackend::SelectedLogits() -> const float* {
    if (read_ == 0) {
        return nullptr;
    }
    const auto stride = selected_logits_.Size() / (2 * sizeof(float));
    return selected_logits_.Get<float>() + ((read_ - 1) % 2) * stride;
}

auto CudaBackend::ReadToken() -> std::int32_t {
    if (read_ == selected_) {
        throw std::logic_error("ReadToken has no selected token to read");
    }
    const auto slot = read_ % kTokenRing;
    wait_event_cuda(tokens_ready_[slot].get());
    ++read_;
    return read_tokens_.Get<std::int32_t>()[slot];
}
