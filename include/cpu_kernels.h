#ifndef CPU_KERNELS_H
#define CPU_KERNELS_H
#include <stdfloat>

void  rmsnorm_cpu(float *out, const float *x, const std::bfloat16_t *weights, float eps, int n, int batch_size = 1);
void  softmax_cpu(float *out, const float *x, int n);
float silu_cpu(float x);
void  matmul_cpu(float *out, const float *x, const std::bfloat16_t *y, int n, int m, int batch_size = 1);
void  rope_cpu(float *out, int d, int head_dim, int pos, float theta, int rotary_dim);
void  ffn_cpu(float *out, float *lin1, float *lin2, const float *x, const std::bfloat16_t *w1, const std::bfloat16_t *w2, const std::bfloat16_t *w3, int hidden_dim, int dim, int batch_size = 1);
void  attn_cpu(float *out, float *atth, const float *q, const std::bfloat16_t *k, const std::bfloat16_t *v, int head_dim, int n_kv_heads, int kv_len);

#endif
