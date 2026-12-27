#ifndef LAYERS_H
#define LAYERS_H
#include <stdfloat>
#include <vector>
#include "backend.h"
#include "config.h"
#include "state.h"

class Block {
friend class Model;

public:
    void ForwardCPU(float* x, size_t num_tokens, int pos, State& state);
    void ForwardGPU(float* x, size_t num_tokens, int pos, State& state);

    Block(Config* config, Backend& backend);

    Config* GetConfig() {
        return config;
    }

private:
    Buffer k_; // (seq_len, n_kv_heads * head_dim)
    Buffer v_; // (seq_len, n_kv_heads * head_dim)
    Buffer attn_norm_;
    Buffer q_norm_;
    Buffer k_norm_;
    Buffer wq_;
    Buffer wk_;
    Buffer wv_;
    Buffer wo_;
    Buffer mlp_norm_;
    Buffer w1_;
    Buffer w2_;
    Buffer w3_;
    Backend* backend_ = nullptr;
    Config* config = nullptr;
};

#endif
