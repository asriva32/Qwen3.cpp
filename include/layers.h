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
    Config* config = nullptr;
};
// cpu impl
void  rmsnorm_cpu(float *out, const float *x, const std::bfloat16_t *weights, float eps, int n, int batch_size = 1);
void  softmax_cpu(float *out, const float *x, int n);
float silu_cpu(float x);
void  matmul_cpu(float *out, const float *x, const std::bfloat16_t *y, int n, int m, int batch_size = 1);
void  rope_cpu(float *out, int d, int head_dim, int pos, float theta, int rotary_dim);
void  ffn_cpu(float *out, float *lin1, float *lin2, const float *x, const std::bfloat16_t *w1, const std::bfloat16_t *w2, const std::bfloat16_t *w3, int hidden_dim, int dim, int batch_size = 1);
void  attn_cpu(float *out, float *atth, const float *q, const std::bfloat16_t *k, const std::bfloat16_t *v, int head_dim, int n_kv_heads, int kv_len);
// gpu impl
void  rmsnorm_gpu(float *out, const float *x, const std::bfloat16_t *weights, float eps, int n, int batch_size = 1);
void  matmul_gpu(float *out, const float *x, const std::bfloat16_t *y, int n, int m, int batch_size = 1);
void  qk_norm_rope_and_update_cache(float *q, float *k, const float *v, std::bfloat16_t *cache_k, std::bfloat16_t *cache_v, const std::bfloat16_t *q_norm, const std::bfloat16_t *k_norm, int n_heads, int n_kv_heads, int head_dim, int pos, int kv_pos, float norm_eps, float theta, int rotary_dim, int batch_size = 1);
void  ffn_gpu(float *out, float *lin1, float *lin2, const float *x, const std::bfloat16_t *w1, const std::bfloat16_t *w2, const std::bfloat16_t *w3, int hidden_dim, int dim, int batch_size = 1);
void  attn_gpu(float *out, float *atth, const float *q, const std::bfloat16_t *k, const std::bfloat16_t *v, int head_dim, int n_heads, int n_kv_heads, int kv_len_start, int max_seq_len, int batch_size = 1);
void  add_gpu(float *destination, const float *source, size_t count);
void  embedding_gpu(float *out, const std::bfloat16_t *embedding_row, int dim);
void  argmax_gpu(std::int32_t *out, const float *values, int count);

#endif
