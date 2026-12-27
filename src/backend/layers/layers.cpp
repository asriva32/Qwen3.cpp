#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <memory>
#include "layers.h"

namespace {
auto Reduce(__m256 value) -> float {
    const __m128 low  = _mm256_extractf128_ps(value, 0);
    const __m128 high = _mm256_extractf128_ps(value, 1);

    __m128 sum = _mm_add_ps(low, high);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);

    return _mm_cvtss_f32(sum);
}

auto LoadBF16(const std::bfloat16_t *p) -> __m256 {
    const __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m256i wide = _mm256_cvtepu16_epi32(tmp);
    wide = _mm256_slli_epi32(wide, 16);
    return _mm256_castsi256_ps(wide);
}

auto FastDotProduct(const std::bfloat16_t *w_row, const float *x, int m) -> float {
    __m256 sum_low = _mm256_setzero_ps();
    __m256 sum_high = _mm256_setzero_ps();
    int j = 0;
    for (; j + 16 <= m; j += 16) {
        __m256 wv_low = LoadBF16(w_row + j);
        __m256 wv_high = LoadBF16(w_row + j + 8);
        __m256 xv_low = _mm256_loadu_ps(x + j);
        __m256 xv_high = _mm256_loadu_ps(x + j + 8);

        sum_low = _mm256_fmadd_ps(wv_low, xv_low, sum_low);
        sum_high = _mm256_fmadd_ps(wv_high, xv_high, sum_high);
    }
    float sum = Reduce(_mm256_add_ps(sum_low, sum_high));
    for (; j < m; j++) {
        sum += static_cast<float>(w_row[j]) * x[j];
    }
    return sum;
}

auto RmsNormHelper(
    float *out,
    const float *x, 
    const std::bfloat16_t *w, 
    float eps,
    int n
) -> void 
{
    
    __m256 rms_vec = _mm256_setzero_ps();
    auto i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(x + i);
        rms_vec = _mm256_fmadd_ps(x_vec, x_vec, rms_vec);
    }
    auto rms = Reduce(rms_vec);
    for (; i < n; i++) {
        rms += x[i] * x[i];
    }
    rms = sqrtf(rms / n + eps);
    
    const auto inverse_rms = 1.0f / rms;
    __m256 inverse_rms_vec = _mm256_set1_ps(inverse_rms);
    auto j = 0;
    for (; j + 8 <= n; j += 8) {
        __m256 value  = _mm256_setzero_ps();
        __m256 w_vec  = LoadBF16(w + j);
        __m256 x_vec  = _mm256_loadu_ps(x + j);

        value = _mm256_mul_ps(x_vec, inverse_rms_vec);
        value = _mm256_mul_ps(value, w_vec);
        _mm256_storeu_ps(out + j, value);
    }
    for (; j < n; j++) {
        out[j] = x[j] * inverse_rms * static_cast<float>(w[j]);
    }

}

}

// Transformer Block
Block::Block(Config* config, Backend& backend) : config(config) {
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

// Layers

auto rmsnorm_cpu(
    float* out,
    const float* x,
    const std::bfloat16_t* weight,
    float eps,
    int dim,
    int batch_size
) -> void 
{
    if (batch_size == 1) {
        RmsNormHelper(out, x, weight, eps, dim);
        return;
    }
    #pragma omp parallel for
    for (int t = 0; t < batch_size; ++t) {
        RmsNormHelper(
            out + static_cast<size_t>(t) * dim,
            x   + static_cast<size_t>(t) * dim,
            weight,
            eps,
            dim
        );
    }
}

auto softmax_cpu(
    float *out,
    const float *x, 
    int n
) -> void 
{

    auto mx_score = std::numeric_limits<float>::lowest();
    for (int i = 0; i < n; i++) {
        mx_score = std::max(mx_score, x[i]);
    }
    auto score = 0.0f;

    for (auto i = 0; i < n; i++) {
        out[i] = expf(x[i] - mx_score);
        score += out[i];
    }

    for (auto i = 0; i < n; i++) {
        out[i] /= score;
    }

}

auto silu_cpu(float x) -> float {
    return x / (1.0f + expf(-x));
}

auto matmul_cpu(
    float *out,
    const float* x, 
    const std::bfloat16_t* w,
    int n,
    int m,
    int batch_size
) -> void {
    // (n, m) x (m, ) = (n, )
    if (batch_size == 1) {
        int i;
        #pragma omp parallel for private(i)
        for (i = 0; i < n; i++) {
            const auto *w_row = w + static_cast<size_t>(i) * m;
            out[i] = FastDotProduct(w_row, x, m);
        }
        return;
    }

    #pragma omp parallel for collapse(2)
    for (int b = 0; b < batch_size; b++) {
        for (int i = 0; i < n; i++) {
            const auto* x_row = x + static_cast<size_t>(b) * m;
            const auto *w_row = w + static_cast<size_t>(i) * m;
            out[b * n + i] = FastDotProduct(w_row, x_row, m);
        }
    }
}

auto rope_cpu(
    float *out,
    int d,
    int head_dim,
    int pos,
    float theta,
    int rotary_dim
) -> void {
    for (int i = 0; i < d; i += 2) {
        const auto head_index = i % head_dim;
        const auto freq = head_index >= rotary_dim
            ? 0.0f
            : 1.0f / powf(theta, 1.0f * head_index / rotary_dim);
        const auto angle = pos * freq;
        const auto cosine = cosf(angle);
        const auto sine = sinf(angle);
        const auto first = out[i];
        const auto second = out[i + 1];
        out[i] = first * cosine - second * sine;
        out[i + 1] = first * sine + second * cosine;
    }
}

auto ffn_cpu(
    float *out,
    float *lin1,
    float *lin2,
    const float *x,
    const std::bfloat16_t *w1,
    const std::bfloat16_t *w2,
    const std::bfloat16_t *w3,
    int hidden_dim,
    int dim,
    int batch_size
) -> void {
    
    matmul_cpu(lin1, x, w1, hidden_dim, dim, batch_size);
    matmul_cpu(lin2, x, w3, hidden_dim, dim, batch_size);
    
    const auto count = batch_size * hidden_dim;
    for (auto i = 0; i < count; i++) {
        lin1[i] = silu_cpu(lin1[i]) * lin2[i];
    }

    matmul_cpu(out, lin1, w2, dim, hidden_dim, batch_size);
    
}

auto attn_cpu(
    float *out, // (dim, )
    float *atth, // (kv_len, ) - to hold attn scores
    const float *q, // (head_dim, )
    const std::bfloat16_t *k, // (kv_len, n_kv_heads, head_dim)
    const std::bfloat16_t *v, // (kv_len, n_kv_heads, head_dim)
    int head_dim,
    int n_kv_heads,
    int kv_len
) -> void {
    const auto stride = n_kv_heads * head_dim;
    const auto sqrt_head_dim = sqrtf(head_dim);
    for (auto i = 0; i < kv_len; i++) {
        const auto *k_row = k + static_cast<size_t>(i) * stride;  
        auto score = FastDotProduct(k_row, q, head_dim);
        score /= sqrt_head_dim;
        atth[i] = score;
    }

    softmax_cpu(atth, atth, kv_len);
    for (auto i = 0; i < head_dim; i++) {
        out[i] = 0.0f;
    }

    for (auto token = 0; token < kv_len; ++token) {
        const float score = atth[token];
        const auto* value = v + token * stride;
        __m256 score_vec = _mm256_set1_ps(score);

        auto i = 0;
        for (; i + 8 <= head_dim; i += 8) {
            __m256 value_vec = LoadBF16(value + i);
            __m256 out_vec = _mm256_loadu_ps(out + i);
            out_vec = _mm256_add_ps(_mm256_mul_ps(value_vec, score_vec), out_vec);
            _mm256_storeu_ps(out + i, out_vec);
        }

        for (; i < head_dim; ++i) {
            out[i] += score * static_cast<float>(value[i]);
        }
    }
}
