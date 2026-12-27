#include "layers.h"

auto Block::ForwardGPU(
    float *x,
    size_t num_tokens,
    int pos,
    State &state
) -> void 
{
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
    // x is [num_tokens, dim]
    // norm_buffer is [num_tokens, dim]
    auto* q = state.q.Get<float>();
    auto* k = state.k.Get<float>();
    auto* v = state.v.Get<float>();
    auto* norm_buffer = state.norm_buffer.Get<float>();
    auto* attn_scores = state.attn_scores.Get<float>();
    auto* attn_output = state.attn_output.Get<float>();
    auto* projected = state.projected.Get<float>();

    const auto q_dim = config->n_heads * config->head_dim;
    const auto kv_dim = config->n_kv_heads * config->head_dim;

    rmsnorm_gpu(
        norm_buffer,
        x,
        attn_norm_.Get<std::bfloat16_t>(),
        config->norm_eps,
        config->dim,
        batch_size
    );

    // Batched Q/K/V projections over row-major token inputs.
    matmul_gpu(
        q,
        norm_buffer,
        wq_.Get<std::bfloat16_t>(),
        q_dim,
        config->dim,
        batch_size
    );

    matmul_gpu(
        k,
        norm_buffer,
        wk_.Get<std::bfloat16_t>(),
        kv_dim,
        config->dim,
        batch_size
    );

    matmul_gpu(
        v,
        norm_buffer,
        wv_.Get<std::bfloat16_t>(),
        kv_dim,
        config->dim,
        batch_size
    );

    // Normalize Q/K, apply RoPE, and update the contiguous KV-cache chunk.
    qk_norm_rope_and_update_cache(
        q,
        k,
        v,
        k_.Get<std::bfloat16_t>(),
        v_.Get<std::bfloat16_t>(),
        q_norm_.Get<std::bfloat16_t>(),
        k_norm_.Get<std::bfloat16_t>(),
        config->n_heads,
        config->n_kv_heads,
        config->head_dim,
        pos,
        static_cast<int>(start),
        config->norm_eps,
        config->rope_theta,
        config->rotary_dim,
        batch_size
    );

    // Each query attends only through its own position, preserving causality even
    // though the complete chunk has already been written to the KV cache.

    attn_gpu(
        attn_output,
        attn_scores,
        q,
        k_.Get<std::bfloat16_t>(),
        v_.Get<std::bfloat16_t>(),
        config->head_dim,
        config->n_heads,
        config->n_kv_heads,
        pos + 1,
        config->max_seq_len,
        batch_size
    );

    // output projection

    matmul_gpu(
        projected,
        attn_output,
        wo_.Get<std::bfloat16_t>(),
        config->dim,
        q_dim,
        batch_size
    );

    // Residual
    add_gpu(x, projected, num_tokens * static_cast<size_t>(config->dim));

    // MLP

    rmsnorm_gpu(
        norm_buffer,
        x,
        mlp_norm_.Get<std::bfloat16_t>(),
        config->norm_eps,
        config->dim,
        batch_size
    );


    // batched ffn
    ffn_gpu(
        projected,
        state.lin1.Get<float>(),
        state.lin2.Get<float>(),
        norm_buffer,
        w1_.Get<std::bfloat16_t>(),
        w2_.Get<std::bfloat16_t>(),
        w3_.Get<std::bfloat16_t>(),
        config->hidden_dim,
        config->dim,
        batch_size
    );

    // Final residual
    add_gpu(x, projected, num_tokens * static_cast<size_t>(config->dim));
}

auto Block::ForwardCPU(
    float *x,
    size_t num_tokens,
    int pos,
    State &state
) -> void 
{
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
    // x is [num_tokens, dim]
    // norm_buffer is [num_tokens, dim]
    auto* q = state.q.Get<float>();
    auto* k = state.k.Get<float>();
    auto* v = state.v.Get<float>();
    auto* norm_buffer = state.norm_buffer.Get<float>();
    auto* attn_scores = state.attn_scores.Get<float>();
    auto* attn_output = state.attn_output.Get<float>();
    auto* projected = state.projected.Get<float>();

    const auto q_dim = config->n_heads * config->head_dim;
    const auto kv_dim = config->n_kv_heads * config->head_dim;

    rmsnorm_cpu(
        norm_buffer,
        x,
        attn_norm_.Get<std::bfloat16_t>(),
        config->norm_eps,
        config->dim,
        batch_size
    );

    // Batched Q/K/V projections over row-major token inputs.
    matmul_cpu(
        q,
        norm_buffer,
        wq_.Get<std::bfloat16_t>(),
        q_dim,
        config->dim,
        batch_size
    );
    matmul_cpu(
        k,
        norm_buffer,
        wk_.Get<std::bfloat16_t>(),
        kv_dim,
        config->dim,
        batch_size
    );

    matmul_cpu(
        v,
        norm_buffer,
        wv_.Get<std::bfloat16_t>(),
        kv_dim,
        config->dim,
        batch_size
    );

    // Q/K norm
    #pragma omp parallel for collapse(2)
    for (size_t t = 0; t < num_tokens; ++t) {
        for (int head = 0; head < config->n_heads; ++head) {
            auto* q_head = q + t * q_dim + head * config->head_dim;
            rmsnorm_cpu(q_head, q_head, q_norm_.Get<std::bfloat16_t>(), config->norm_eps,
                    config->head_dim);
        }
    }

    #pragma omp parallel for collapse(2)
    for (size_t t = 0; t < num_tokens; ++t) {
        for (int head = 0; head < config->n_kv_heads; ++head) {
            auto* k_head = k + t * kv_dim + head * config->head_dim;
            rmsnorm_cpu(k_head, k_head, k_norm_.Get<std::bfloat16_t>(), config->norm_eps,
                    config->head_dim);
        }
    }

    // Rope

    #pragma omp parallel for
    for (size_t t = 0; t < num_tokens; ++t) {
        const auto token_pos = pos + static_cast<int>(t);

        rope_cpu(
            q + t * q_dim,
            q_dim,
            config->head_dim,
            token_pos,
            config->rope_theta,
            config->rotary_dim
        );

        rope_cpu(
            k + t * kv_dim,
            kv_dim,
            config->head_dim,
            token_pos,
            config->rope_theta,
            config->rotary_dim
        );
    }

    // Prefill is bounded by the context length, so cache positions are contiguous.
    #pragma omp parallel for
    for (size_t t = 0; t < num_tokens; ++t) {
        const auto kv_pos = start + t;
        const float* k_token = k + t * kv_dim;
        const float* v_token = v + t * kv_dim;
        auto* cache_k = k_.Get<std::bfloat16_t>() + kv_pos * kv_dim;
        auto* cache_v = v_.Get<std::bfloat16_t>() + kv_pos * kv_dim;

        for (int i = 0; i < kv_dim; ++i) {
            cache_k[i] = static_cast<std::bfloat16_t>(k_token[i]);
            cache_v[i] = static_cast<std::bfloat16_t>(v_token[i]);
        }
    }

    // Each query attends only through its own position, preserving causality even
    // though the complete chunk has already been written to the KV cache.

    const int queries_per_kv_head = config->n_heads / config->n_kv_heads;

    #pragma omp parallel for collapse(2)
    for (size_t t = 0; t < num_tokens; ++t) {
        for (int head = 0; head < config->n_heads; ++head) {
            const int kv_head = head / queries_per_kv_head;

            const auto kv_len = pos + static_cast<int>(t) + 1;
            attn_cpu(
                attn_output + t * q_dim + head * config->head_dim,
                attn_scores + (t * config->n_heads + head) * config->max_seq_len,
                q + t * q_dim + head * config->head_dim,
                k_.Get<std::bfloat16_t>() + kv_head * config->head_dim,
                v_.Get<std::bfloat16_t>() + kv_head * config->head_dim,
                config->head_dim,
                config->n_kv_heads,
                kv_len
            );
        }
    }

    // output projection

    matmul_cpu(
        projected,
        attn_output,
        wo_.Get<std::bfloat16_t>(),
        config->dim,
        q_dim,
        batch_size
    );

    // Residual
    #pragma omp parallel for collapse(2)
    for (size_t t = 0; t < num_tokens; ++t) {
        for (int i = 0; i < config->dim; ++i) {
            x[t * config->dim + i] += projected[t * config->dim + i];
        }
    }

    // MLP

    rmsnorm_cpu(
        norm_buffer,
        x,
        mlp_norm_.Get<std::bfloat16_t>(),
        config->norm_eps,
        config->dim,
        batch_size
    );


    // batched ffn
    ffn_cpu(
        projected,
        state.lin1.Get<float>(),
        state.lin2.Get<float>(),
        norm_buffer,
        w1_.Get<std::bfloat16_t>(),
        w2_.Get<std::bfloat16_t>(),
        w3_.Get<std::bfloat16_t>(),
        config->hidden_dim,
        config->dim,
        batch_size
    );

    // Final residual
    #pragma omp parallel for collapse(2)
    for (size_t t = 0; t < num_tokens; ++t) {
        for (int i = 0; i < config->dim; ++i) {
            x[t * config->dim + i] += projected[t * config->dim + i];
        }
    }
}
