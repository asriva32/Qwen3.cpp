#include <cuda_runtime.h>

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
        CHECK_CUDA(cudaDeviceSynchronize());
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

std::vector<float> Floats(size_t count, std::uint64_t seed, float scale = 1.0f) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = scale * Value(i, seed);
    }
    return values;
}

class Weights {
public:
    Weights(size_t count, std::uint64_t seed) : bits_(Bits(count, seed)) {}
    const std::bfloat16_t* get() const {
        return reinterpret_cast<const std::bfloat16_t*>(bits_.get());
    }

private:
    static std::vector<std::uint16_t> Bits(size_t count, std::uint64_t seed) {
        std::vector<std::uint16_t> values(count);
        for (size_t i = 0; i < count; ++i) {
            std::uint32_t bits;
            const float value = 0.1f * Value(i, seed);
            std::memcpy(&bits, &value, sizeof(bits));
            values[i] = static_cast<std::uint16_t>(bits >> 16);
        }
        return values;
    }

    DeviceBuffer<std::uint16_t> bits_;
};

void ExpectSame(
    const std::string& name, const DeviceBuffer<float>& actual, const DeviceBuffer<float>& expected
) {
    const auto a = actual.Read();
    const auto b = expected.Read();
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
        throw std::runtime_error(name + " differs from the separate kernels");
    }
}

int cases = 0;

void CheckProjectQkv(int q_dim, int kv_dim, int m, int batch_size) {
    const auto rows = static_cast<size_t>(batch_size);
    const DeviceBuffer<float> x(Floats(rows * m, 1));
    const Weights wq(static_cast<size_t>(q_dim) * m, 2);
    const Weights wk(static_cast<size_t>(kv_dim) * m, 3);
    const Weights wv(static_cast<size_t>(kv_dim) * m, 4);
    const DeviceBuffer<float> q(rows * q_dim), k(rows * kv_dim), v(rows * kv_dim);
    const DeviceBuffer<float> eq(rows * q_dim), ek(rows * kv_dim), ev(rows * kv_dim);
    matmul_gpu(eq.get(), x.get(), wq.get(), q_dim, m, batch_size);
    matmul_gpu(ek.get(), x.get(), wk.get(), kv_dim, m, batch_size);
    matmul_gpu(ev.get(), x.get(), wv.get(), kv_dim, m, batch_size);
    project_qkv_gpu(
        q.get(), k.get(), v.get(), x.get(), wq.get(), wk.get(), wv.get(), q_dim, kv_dim, m,
        batch_size
    );
    const auto name = std::format("project_qkv {} {} {} batch {}", q_dim, kv_dim, m, batch_size);
    ExpectSame(name + " q", q, eq);
    ExpectSame(name + " k", k, ek);
    ExpectSame(name + " v", v, ev);
    ++cases;
}

void CheckMatmulAdd(int n, int m, int batch_size) {
    const auto rows = static_cast<size_t>(batch_size);
    const auto residual = Floats(rows * n, 5, 2.0f);
    const DeviceBuffer<float> x(Floats(rows * m, 6));
    const Weights w(static_cast<size_t>(n) * m, 7);
    const DeviceBuffer<float> out(residual), scratch(rows * n);
    const DeviceBuffer<float> expected(residual), projected(rows * n);
    matmul_gpu(projected.get(), x.get(), w.get(), n, m, batch_size);
    add_gpu(expected.get(), projected.get(), rows * n);
    matmul_add_gpu(out.get(), scratch.get(), x.get(), w.get(), n, m, batch_size);
    ExpectSame(std::format("matmul_add {}x{} batch {}", n, m, batch_size), out, expected);
    ++cases;
}

void CheckFeedForward(int hidden_dim, int dim, int batch_size) {
    const auto rows = static_cast<size_t>(batch_size);
    const auto residual = Floats(rows * dim, 8, 2.0f);
    const DeviceBuffer<float> x(Floats(rows * dim, 9));
    const Weights w1(static_cast<size_t>(hidden_dim) * dim, 10);
    const Weights w2(static_cast<size_t>(dim) * hidden_dim, 11);
    const Weights w3(static_cast<size_t>(hidden_dim) * dim, 12);
    const DeviceBuffer<float> out(residual), scratch(rows * dim);
    const DeviceBuffer<float> lin1(rows * hidden_dim), lin2(rows * hidden_dim);
    const DeviceBuffer<float> expected(residual), projected(rows * dim);
    const DeviceBuffer<float> expected_lin1(rows * hidden_dim), expected_lin2(rows * hidden_dim);
    ffn_gpu(
        projected.get(), expected_lin1.get(), expected_lin2.get(), x.get(), w1.get(), w2.get(),
        w3.get(), hidden_dim, dim, batch_size
    );
    add_gpu(expected.get(), projected.get(), rows * dim);
    ffn_add_gpu(
        out.get(), scratch.get(), lin1.get(), lin2.get(), x.get(), w1.get(), w2.get(), w3.get(),
        hidden_dim, dim, batch_size
    );
    const auto name = std::format("feed_forward {}x{} batch {}", hidden_dim, dim, batch_size);
    ExpectSame(name + " hidden", lin1, expected_lin1);
    ExpectSame(name, out, expected);
    ++cases;
}

}  // namespace

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::cout << "Skipping fused kernel tests: no CUDA device found\n";
        const char* require = std::getenv("QWEN3_REQUIRE_CUDA");
        return require != nullptr && std::string(require) == "1" ? 1 : kSkipped;
    }
    try {
        CHECK_CUDA(cudaSetDevice(0));
        for (const int batch_size : {1, 2, 19, 128}) {
            CheckProjectQkv(2048, 1024, 1024, batch_size);
            CheckProjectQkv(4096, 1024, 2560, batch_size);
            CheckProjectQkv(36, 12, 40, batch_size);
            CheckProjectQkv(13, 5, 97, batch_size);
            CheckMatmulAdd(1024, 2048, batch_size);
            CheckMatmulAdd(2560, 4096, batch_size);
            CheckMatmulAdd(1024, 3072, batch_size);
            CheckMatmulAdd(97, 40, batch_size);
            CheckFeedForward(3072, 1024, batch_size);
            CheckFeedForward(9728, 2560, batch_size);
            CheckFeedForward(100, 40, batch_size);
            CheckFeedForward(13, 97, batch_size);
        }
        std::cout << cases << " fused cases match the separate kernels exactly\n";
    } catch (const std::exception& error) {
        std::cerr << "fused kernel test failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
