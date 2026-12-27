#include "layers.h"

#include <stdexcept>

Block::Block(Config* config, Backend& backend)
    : backend_(&backend), config(config) {
    if (config == nullptr) {
        throw std::invalid_argument("Block config must not be null");
    }

    const size_t cache_bytes =
        static_cast<size_t>(config->max_seq_len) *
        static_cast<size_t>(config->n_kv_heads) *
        static_cast<size_t>(config->head_dim) *
        sizeof(std::bfloat16_t);
    k_ = backend.Allocate(cache_bytes);
    v_ = backend.Allocate(cache_bytes);
}

auto Block::ForwardGPU(
    float* x,
    size_t num_tokens,
    int pos,
    State& state
) -> void {
    if (!x) {
        throw std::invalid_argument("Block input must not be null");
    }
    if (num_tokens == 0) {
        throw std::invalid_argument("Prefill requires at least one token");
    }
    if (pos < 0) {
        throw std::out_of_range("Token position must not be negative");
    }
    const auto start = static_cast<size_t>(pos);
    const auto context_length = static_cast<size_t>(config->max_seq_len);
    if (start > context_length || num_tokens > context_length - start) {
        throw std::out_of_range("Prefill chunk exceeds maximum context length");
    }
    if (num_tokens > state.batch_capacity) {
        throw std::length_error("Prefill chunk exceeds CPU batch capacity");
    }
    const auto batch_size = static_cast<int>(num_tokens);
    auto* q = state.q.Get<float>();
    auto* k = state.k.Get<float>();
    auto* v = state.v.Get<float>();
    auto* norm_buffer = state.norm_buffer.Get<float>();
    auto* attn_scores = state.attn_scores.Get<float>();
    auto* attn_output = state.attn_output.Get<float>();
    auto* projected = state.projected.Get<float>();
    auto* cache_k = k_.Get<std::bfloat16_t>();
    auto* cache_v = v_.Get<std::bfloat16_t>();
    const auto q_dim = config->n_heads * config->head_dim;
    const auto kv_dim = config->n_kv_heads * config->head_dim;
    const auto residual_count = num_tokens * static_cast<size_t>(config->dim);

    backend_->RmsNorm(
        norm_buffer, x, attn_norm_.Get<std::bfloat16_t>(),
        config->norm_eps, config->dim, batch_size
    );
    backend_->Matmul(q, norm_buffer, wq_.Get<std::bfloat16_t>(), q_dim, config->dim, batch_size);
    backend_->Matmul(k, norm_buffer, wk_.Get<std::bfloat16_t>(), kv_dim, config->dim, batch_size);
    backend_->Matmul(v, norm_buffer, wv_.Get<std::bfloat16_t>(), kv_dim, config->dim, batch_size);
    backend_->QkNormRopeAndUpdateCache(
        q, k, v, cache_k, cache_v,
        q_norm_.Get<std::bfloat16_t>(), k_norm_.Get<std::bfloat16_t>(),
        config->n_heads, config->n_kv_heads, config->head_dim, pos,
        config->norm_eps, config->rope_theta, config->rotary_dim, batch_size
    );
    backend_->Attention(
        attn_output, attn_scores, q, cache_k, cache_v,
        config->head_dim, config->n_heads, config->n_kv_heads, pos,
        config->max_seq_len, batch_size
    );
    backend_->Matmul(
        projected, attn_output, wo_.Get<std::bfloat16_t>(), config->dim, q_dim, batch_size
    );
    backend_->Add(x, projected, residual_count);

    backend_->RmsNorm(
        norm_buffer, x, mlp_norm_.Get<std::bfloat16_t>(),
        config->norm_eps, config->dim, batch_size
    );
    backend_->FeedForward(
        projected, state.lin1.Get<float>(), state.lin2.Get<float>(), norm_buffer,
        w1_.Get<std::bfloat16_t>(), w2_.Get<std::bfloat16_t>(), w3_.Get<std::bfloat16_t>(),
        config->hidden_dim, config->dim, batch_size
    );
    backend_->Add(x, projected, residual_count);
}

auto Block::ForwardCPU(
    float* x,
    size_t num_tokens,
    int pos,
    State& state
) -> void {
    if (!x) {
        throw std::invalid_argument("Block input must not be null");
    }
    if (num_tokens == 0) {
        throw std::invalid_argument("Prefill requires at least one token");
    }

    const auto start = static_cast<size_t>(pos);
    const auto context_length = static_cast<size_t>(config->max_seq_len);
    if (start > context_length || num_tokens > context_length - start) {
        throw std::out_of_range("Prefill chunk exceeds maximum context length");
    }
    if (num_tokens > state.batch_capacity) {
        throw std::length_error("Prefill chunk exceeds CPU batch capacity");
    }
    const auto batch_size = static_cast<int>(num_tokens);
    auto* q = state.q.Get<float>();
    auto* k = state.k.Get<float>();
    auto* v = state.v.Get<float>();
    auto* norm_buffer = state.norm_buffer.Get<float>();
    auto* attn_scores = state.attn_scores.Get<float>();
    auto* attn_output = state.attn_output.Get<float>();
    auto* projected = state.projected.Get<float>();
    auto* cache_k = k_.Get<std::bfloat16_t>();
    auto* cache_v = v_.Get<std::bfloat16_t>();
    const auto q_dim = config->n_heads * config->head_dim;
    const auto kv_dim = config->n_kv_heads * config->head_dim;
    const auto residual_count = num_tokens * static_cast<size_t>(config->dim);

    backend_->RmsNorm(
        norm_buffer, x, attn_norm_.Get<std::bfloat16_t>(),
        config->norm_eps, config->dim, batch_size
    );
    backend_->Matmul(q, norm_buffer, wq_.Get<std::bfloat16_t>(), q_dim, config->dim, batch_size);
    backend_->Matmul(k, norm_buffer, wk_.Get<std::bfloat16_t>(), kv_dim, config->dim, batch_size);
    backend_->Matmul(v, norm_buffer, wv_.Get<std::bfloat16_t>(), kv_dim, config->dim, batch_size);
    backend_->QkNormRopeAndUpdateCache(
        q, k, v, cache_k, cache_v,
        q_norm_.Get<std::bfloat16_t>(), k_norm_.Get<std::bfloat16_t>(),
        config->n_heads, config->n_kv_heads, config->head_dim, pos,
        config->norm_eps, config->rope_theta, config->rotary_dim, batch_size
    );
    backend_->Attention(
        attn_output, attn_scores, q, cache_k, cache_v,
        config->head_dim, config->n_heads, config->n_kv_heads, pos,
        config->max_seq_len, batch_size
    );
    backend_->Matmul(
        projected, attn_output, wo_.Get<std::bfloat16_t>(), config->dim, q_dim, batch_size
    );
    backend_->Add(x, projected, residual_count);

    backend_->RmsNorm(
        norm_buffer, x, mlp_norm_.Get<std::bfloat16_t>(),
        config->norm_eps, config->dim, batch_size
    );
    backend_->FeedForward(
        projected, state.lin1.Get<float>(), state.lin2.Get<float>(), norm_buffer,
        w1_.Get<std::bfloat16_t>(), w2_.Get<std::bfloat16_t>(), w3_.Get<std::bfloat16_t>(),
        config->hidden_dim, config->dim, batch_size
    );
    backend_->Add(x, projected, residual_count);
}
