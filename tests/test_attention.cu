#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_kernels.h"

namespace {

constexpr int kSkipped = 77;

void Check(cudaError_t error, const char* expression) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(expression) + ": " + cudaGetErrorString(error));
    }
}

#define CHECK_CUDA(expression) Check((expression), #expression)

// Copies of the one-block-per-row attention kernels, the reference for exact results.
__global__ void reference_scores_kernel(
    float* scores, const float* q, const __nv_bfloat16* k, int head_dim, int n_heads,
    int n_kv_heads, const std::int32_t* start, int max_seq_len, int batch_size
) {
    const int row = blockIdx.x;
    const int batch = row / n_heads;
    const int head = row % n_heads;
    if (batch >= batch_size) {
        return;
    }
    const int kv_head = head / (n_heads / n_kv_heads);
    const int kv_len = *start + 1 + batch;
    const int cache_stride = n_kv_heads * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float* query = q + static_cast<size_t>(row) * head_dim;
    float* row_scores = scores + static_cast<size_t>(row) * max_seq_len;

    const int warp_in_block = threadIdx.x / warpSize;
    const int lane = threadIdx.x % warpSize;
    const int warps = blockDim.x / warpSize;
    for (int token = warp_in_block; token < kv_len; token += warps) {
        const auto* key = k + static_cast<size_t>(token) * cache_stride + kv_head * head_dim;
        float sum = 0.0f;
        for (int i = lane; i < head_dim; i += warpSize) {
            sum += query[i] * __bfloat162float(key[i]);
        }
        for (int offset = warpSize / 2; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        if (lane == 0) {
            row_scores[token] = sum * scale;
        }
    }
}

__global__ void reference_softmax_kernel(
    float* scores, int n_heads, const std::int32_t* start, int max_seq_len, int batch_size
) {
    const int row = blockIdx.x;
    const int batch = row / n_heads;
    if (batch >= batch_size) {
        return;
    }
    const int kv_len = *start + 1 + batch;
    float* row_scores = scores + static_cast<size_t>(row) * max_seq_len;
    extern __shared__ float scratch[];

    float local_max = -FLT_MAX;
    for (int token = threadIdx.x; token < kv_len; token += blockDim.x) {
        local_max = fmaxf(local_max, row_scores[token]);
    }
    scratch[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float maximum = scratch[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int token = threadIdx.x; token < kv_len; token += blockDim.x) {
        const float value = expf(row_scores[token] - maximum);
        row_scores[token] = value;
        local_sum += value;
    }
    scratch[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inverse_sum = 1.0f / scratch[0];
    for (int token = threadIdx.x; token < kv_len; token += blockDim.x) {
        row_scores[token] *= inverse_sum;
    }
}

__global__ void reference_output_kernel(
    float* out, const float* scores, const __nv_bfloat16* v, int head_dim, int n_heads,
    int n_kv_heads, const std::int32_t* start, int max_seq_len, int batch_size
) {
    const auto index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto count = static_cast<size_t>(batch_size) * n_heads * head_dim;
    if (index >= count) {
        return;
    }
    const int component = index % head_dim;
    const int row = index / head_dim;
    const int batch = row / n_heads;
    const int head = row % n_heads;
    const int kv_head = head / (n_heads / n_kv_heads);
    const int kv_len = *start + 1 + batch;
    const int cache_stride = n_kv_heads * head_dim;
    const float* row_scores = scores + static_cast<size_t>(row) * max_seq_len;

    float sum = 0.0f;
    for (int token = 0; token < kv_len; ++token) {
        const auto value_index =
            static_cast<size_t>(token) * cache_stride + kv_head * head_dim + component;
        sum += row_scores[token] * __bfloat162float(v[value_index]);
    }
    out[index] = sum;
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) : count_(count) {
        CHECK_CUDA(cudaMalloc(&data_, count * sizeof(T)));
        CHECK_CUDA(cudaMemset(data_, 0, count * sizeof(T)));
    }
    DeviceBuffer(const std::vector<T>& values) : DeviceBuffer(values.size()) {
        CHECK_CUDA(cudaMemcpy(data_, values.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~DeviceBuffer() { cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const { return data_; }
    std::vector<T> Read() const {
        std::vector<T> values(count_);
        CHECK_CUDA(cudaMemcpy(values.data(), data_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
        return values;
    }

private:
    T* data_ = nullptr;
    size_t count_;
};

float Value(std::uint64_t index, std::uint64_t seed) {
    auto x = (index + 1) * 0x9E3779B97F4A7C15ull ^ seed * 0xBF58476D1CE4E5B9ull;
    x ^= x >> 31;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 29;
    return static_cast<float>(x % 20001) / 10000.0f - 1.0f;
}

std::vector<std::uint16_t> Bfloat16Values(size_t count, std::uint64_t seed) {
    std::vector<std::uint16_t> values(count);
    for (size_t i = 0; i < count; ++i) {
        std::uint32_t bits;
        const float value = Value(i, seed);
        std::memcpy(&bits, &value, sizeof(bits));
        values[i] = static_cast<std::uint16_t>(bits >> 16);
    }
    return values;
}

void CheckAttention(
    int head_dim, int n_heads, int n_kv_heads, int pos, int batch_size, int max_seq_len
) {
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int rows = batch_size * n_heads;
    std::vector<float> q(static_cast<size_t>(batch_size) * q_dim);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = 4.0f * Value(i, 1);
    }
    const DeviceBuffer<float> device_q(q);
    const DeviceBuffer<std::uint16_t> k(Bfloat16Values(static_cast<size_t>(max_seq_len) * kv_dim, 2));
    const DeviceBuffer<std::uint16_t> v(Bfloat16Values(static_cast<size_t>(max_seq_len) * kv_dim, 3));
    const DeviceBuffer<std::int32_t> start(std::vector<std::int32_t>{pos});
    const DeviceBuffer<float> scores(static_cast<size_t>(rows) * max_seq_len);
    const DeviceBuffer<float> expected_scores(static_cast<size_t>(rows) * max_seq_len);
    const DeviceBuffer<float> out(static_cast<size_t>(rows) * head_dim);
    const DeviceBuffer<float> expected(static_cast<size_t>(rows) * head_dim);
    const auto* keys = reinterpret_cast<const __nv_bfloat16*>(k.get());
    const auto* values = reinterpret_cast<const __nv_bfloat16*>(v.get());

    reference_scores_kernel<<<rows, 256>>>(
        expected_scores.get(), device_q.get(), keys, head_dim, n_heads, n_kv_heads, start.get(),
        max_seq_len, batch_size
    );
    reference_softmax_kernel<<<rows, 256, 256 * sizeof(float)>>>(
        expected_scores.get(), n_heads, start.get(), max_seq_len, batch_size
    );
    const auto count = static_cast<unsigned int>(rows * head_dim);
    reference_output_kernel<<<(count + 255) / 256, 256>>>(
        expected.get(), expected_scores.get(), values, head_dim, n_heads, n_kv_heads,
        start.get(), max_seq_len, batch_size
    );
    CHECK_CUDA(cudaGetLastError());
    attn_gpu(
        out.get(), scores.get(), device_q.get(),
        reinterpret_cast<const std::bfloat16_t*>(k.get()),
        reinterpret_cast<const std::bfloat16_t*>(v.get()), head_dim, n_heads, n_kv_heads,
        start.get(), max_seq_len, batch_size
    );
    CHECK_CUDA(cudaDeviceSynchronize());

    const auto name = std::format(
        "head_dim {}, {} heads, {} kv heads, pos {}, batch {}, context {}", head_dim, n_heads,
        n_kv_heads, pos, batch_size, max_seq_len
    );
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    if (!same(scores.Read(), expected_scores.Read())) {
        throw std::runtime_error(name + ": attention weights differ from the reference");
    }
    if (!same(out.Read(), expected.Read())) {
        throw std::runtime_error(name + ": attention output differs from the reference");
    }
}

}  // namespace

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::cout << "Skipping attention tests: no CUDA device found\n";
        const char* require = std::getenv("QWEN3_REQUIRE_CUDA");
        return require != nullptr && std::string(require) == "1" ? 1 : kSkipped;
    }
    try {
        CHECK_CUDA(cudaSetDevice(0));
        int cases = 0;
        for (const int length : {1, 2, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 223, 224, 225,
                                 255, 256, 257, 316, 447, 448, 449, 511, 512, 513, 897, 1025}) {
            CheckAttention(128, 16, 8, length - 1, 1, 1100);
            ++cases;
        }
        CheckAttention(128, 16, 8, 4095, 1, 8192);
        CheckAttention(128, 16, 8, 0, 128, 512);
        CheckAttention(128, 16, 8, 188, 128, 512);
        CheckAttention(128, 16, 8, 256, 60, 512);
        CheckAttention(64, 8, 2, 70, 3, 200);
        CheckAttention(40, 6, 3, 130, 5, 300);
        CheckAttention(16, 4, 2, 20, 7, 64);
        CheckAttention(96, 4, 4, 300, 2, 320);
        CheckAttention(128, 16, 8, 10, 2, 512);
        CheckAttention(128, 16, 8, 600, 2, 1100);
        CheckAttention(64, 8, 2, 70, 1, 200);
        CheckAttention(40, 6, 3, 130, 1, 300);
        CheckAttention(16, 4, 2, 20, 1, 64);
        CheckAttention(96, 4, 4, 300, 1, 320);
        cases += 14;
        std::cout << cases << " attention cases match the reference exactly\n";
    } catch (const std::exception& error) {
        std::cerr << "attention test failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
