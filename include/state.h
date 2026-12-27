#ifndef STATE_H
#define STATE_H
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include "backend.h"
#include "config.h"

inline constexpr size_t kPrefillBatchSize = 128;

struct State {
    Buffer lin1;
    Buffer lin2;
    Buffer norm_buffer;
    Buffer q;
    Buffer k;
    Buffer v;
    Buffer attn_output;
    Buffer projected;
    Buffer attn_scores;
    Buffer sampled_token;
    size_t batch_capacity = 0;

    explicit State(const Config* c, Backend& backend)
        : batch_capacity(std::min(
            kPrefillBatchSize,
            static_cast<size_t>(c->max_seq_len)
        )) {
        const auto q_dim = static_cast<size_t>(c->n_heads) * c->head_dim;
        const auto kv_dim = static_cast<size_t>(c->n_kv_heads) * c->head_dim;
        const auto allocate = [&](size_t count) {
            return backend.Allocate(batch_capacity * count * sizeof(float));
        };
        lin1        = allocate(static_cast<size_t>(c->hidden_dim));
        lin2        = allocate(static_cast<size_t>(c->hidden_dim));
        norm_buffer = allocate(static_cast<size_t>(c->dim));
        q           = allocate(q_dim);
        k           = allocate(kv_dim);
        v           = allocate(kv_dim);
        attn_output = allocate(q_dim);
        projected   = allocate(static_cast<size_t>(c->dim));
        attn_scores = allocate(static_cast<size_t>(c->n_heads) * c->max_seq_len);
        sampled_token = backend.Allocate(sizeof(std::int32_t));
    }
};

#endif
