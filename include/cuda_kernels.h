#ifndef CUDA_KERNELS_H
#define CUDA_KERNELS_H
#include <cstddef>
#include <cstdint>
#include <stdfloat>

inline constexpr int kSelectBlocks = 128;

extern "C" void* upload_cuda(const void* host, size_t size);
extern "C" void* allocate_cuda_zeroed(size_t size);
extern "C" void* allocate_cuda_uncaptured(size_t size);
extern "C" void free_cuda(void* device);
extern "C" void set_cuda_device(int device);
extern "C" void load_kernels_cuda();
extern "C" void download_cuda(void* host, const void* device, size_t size);
extern "C" void synchronize_cuda();
extern "C" void* allocate_pinned_cuda(size_t size);
extern "C" void free_pinned_cuda(void* host);
extern "C" void* create_event_cuda();
extern "C" void destroy_event_cuda(void* event);
extern "C" void wait_event_cuda(void* event);
extern "C" void download_async_cuda(void* host, const void* device, size_t size);
extern "C" void record_event_cuda(void* event);
extern "C" void upload_async_cuda(void* device, const void* host, size_t size, void* copied);
extern "C" void begin_capture_cuda();
extern "C" void* end_capture_cuda();
extern "C" void abort_capture_cuda();
extern "C" void launch_graph_cuda(void* exec);
extern "C" void destroy_graph_cuda(void* exec);

void  rmsnorm_gpu(float *out, const float *x, const std::bfloat16_t *weights, float eps, int n, int batch_size = 1);
void  rmsnorm_bf16_gpu(float *out, std::bfloat16_t *rounded, const float *x, const std::bfloat16_t *weights, float eps, int n, int batch_size);
void  matmul_gpu(float *out, const float *x, const std::bfloat16_t *y, int n, int m, int batch_size = 1);
void  matmul_add_gpu(float *out, float *scratch, const float *x, const std::bfloat16_t *weights, int n, int m, int batch_size = 1);
void  project_qkv_gpu(float *q, float *k, float *v, const float *x, const std::bfloat16_t *wq, const std::bfloat16_t *wk, const std::bfloat16_t *wv, int q_dim, int kv_dim, int m, int batch_size = 1);
void  qk_norm_rope_and_update_cache(float *q, float *k, const float *v, std::bfloat16_t *cache_k, std::bfloat16_t *cache_v, const std::bfloat16_t *q_norm, const std::bfloat16_t *k_norm, int n_heads, int n_kv_heads, int head_dim, const std::int32_t *start, float norm_eps, float theta, int rotary_dim, int batch_size = 1);
void  ffn_gpu(float *out, float *lin1, float *lin2, const float *x, const std::bfloat16_t *w1, const std::bfloat16_t *w2, const std::bfloat16_t *w3, int hidden_dim, int dim, int batch_size = 1);
void  attn_gpu(float *out, float *atth, const float *q, const std::bfloat16_t *k, const std::bfloat16_t *v, int head_dim, int n_heads, int n_kv_heads, const std::int32_t *start, int max_seq_len, int batch_size = 1);
void  ffn_add_gpu(float *out, float *scratch, float *lin1, float *lin2, const float *x, const std::bfloat16_t *w1, const std::bfloat16_t *w2, const std::bfloat16_t *w3, int hidden_dim, int dim, int batch_size = 1);
inline constexpr int kPromptAttentionMaxHeadDim = 128;
// rounded may be null; otherwise it also gets out rounded to BF16.
void  attn_prompt_bf16_gpu(float *out, std::bfloat16_t *rounded, const float *q, const std::bfloat16_t *k, const std::bfloat16_t *v, int head_dim, int n_heads, int n_kv_heads, const std::int32_t *start, int batch_size);
bool  bf16_matmul_cuda();
void  round_bf16_gpu(std::bfloat16_t *out, const float *x, size_t count);
// BF16 prompt matmuls of at most this many tokens use 32x32 WMMA tiles, longer ones 64x128 tiles.
constexpr int kMatmulSwitch = 96;
void  matmul_bf16_gpu(float *out, const std::bfloat16_t *x, const std::bfloat16_t *weights, int n, int m, int batch_size, bool accumulate = false);
// With x null, the next three take their input already rounded.
void  project_qkv_bf16_gpu(float *q, float *k, float *v, std::bfloat16_t *rounded, const float *x, const std::bfloat16_t *wq, const std::bfloat16_t *wk, const std::bfloat16_t *wv, int q_dim, int kv_dim, int m, int batch_size);
void  matmul_add_bf16_gpu(float *out, std::bfloat16_t *rounded, const float *x, const std::bfloat16_t *weights, int n, int m, int batch_size);
// rounded holds ffn_bf16_rounded_count elements: the rounded input, then silu(gate) * up.
size_t ffn_bf16_rounded_count(int hidden_dim, int dim, int batch_size);
void  ffn_add_bf16_gpu(float *out, std::bfloat16_t *rounded, float *lin1, float *lin2, const float *x, const std::bfloat16_t *w1, const std::bfloat16_t *w2, const std::bfloat16_t *w3, int hidden_dim, int dim, int batch_size);
void  add_gpu(float *destination, const float *source, size_t count);
void  embedding_gpu(float *out, const std::bfloat16_t *table, const std::int32_t *tokens, int dim, int batch_size);
void  argmax_gpu(std::int32_t *out, const float *values, int count);
void  select_token_gpu(std::int32_t *tokens, std::uint32_t *selections, int ring_size, std::int32_t *inputs, float *partial_values, std::int32_t *partial_indices, const float *values, int count, float *copies = nullptr, size_t copy_stride = 0);

#endif
