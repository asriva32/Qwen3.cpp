#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <optional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cuda_kernels.h"

namespace {

constexpr int kSkipped = 77;
// Per output, against a double-precision sum of the same BF16 inputs. Simulating tensor cores
// that truncate each f32 partial sum gives at most 8.5e-5 on these shapes.
constexpr double kTolerance = 2e-4;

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
    std::vector<T> Read(size_t count) const {
        std::vector<T> values(count);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(values.data(), data_, count * sizeof(T), cudaMemcpyDeviceToHost));
        return values;
    }
    std::vector<T> Read() const { return Read(count_); }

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

std::uint16_t RoundBits(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

float FromBits(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

std::vector<float> FromBits(const std::vector<std::uint16_t>& bits) {
    std::vector<float> values(bits.size());
    std::ranges::transform(bits, values.begin(), [](std::uint16_t b) { return FromBits(b); });
    return values;
}

std::vector<std::uint16_t> RoundAll(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    std::ranges::transform(values, bits.begin(), RoundBits);
    return bits;
}

class Weights {
public:
    // Scaled by 1/sqrt(columns), so outputs stay of order 1 at every width.
    Weights(int rows, int columns, std::uint64_t seed)
        : bits_(RoundAll(Floats(
              static_cast<size_t>(rows) * columns, seed, 3.2f / std::sqrt(static_cast<float>(columns))
          ))),
          values_(FromBits(bits_)),
          device_(bits_) {}
    const std::bfloat16_t* get() const {
        return reinterpret_cast<const std::bfloat16_t*>(device_.get());
    }
    const std::vector<float>& values() const { return values_; }

private:
    std::vector<std::uint16_t> bits_;
    std::vector<float> values_;
    DeviceBuffer<std::uint16_t> device_;
};

std::bfloat16_t* AsBf16(const DeviceBuffer<std::uint16_t>& buffer) {
    return reinterpret_cast<std::bfloat16_t*>(buffer.get());
}

// out[b][o] = base[b][o] + sum over k of x[b][k] * w[o][k], in double.
std::vector<double> Reference(
    const std::vector<float>& x, const std::vector<float>& w, int n, int m, int batch_size,
    const std::vector<float>* base = nullptr
) {
    std::vector<double> out(static_cast<size_t>(batch_size) * n);
    for (int b = 0; b < batch_size; ++b) {
        const float* row = x.data() + static_cast<size_t>(b) * m;
        for (int o = 0; o < n; ++o) {
            const float* weights = w.data() + static_cast<size_t>(o) * m;
            double sum = base ? (*base)[static_cast<size_t>(b) * n + o] : 0.0;
            for (int k = 0; k < m; ++k) {
                sum += static_cast<double>(row[k]) * weights[k];
            }
            out[static_cast<size_t>(b) * n + o] = sum;
        }
    }
    return out;
}

double worst = 0.0;
int cases = 0;

void ExpectNear(
    const std::string& name, const std::vector<float>& actual, const std::vector<double>& expected
) {
    double error = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double difference = std::fabs(actual[i] - expected[i]);
        if (!(difference <= kTolerance)) {
            throw std::runtime_error(std::format(
                "{}: index {} expected {} got {} (tolerance {})", name, i, expected[i], actual[i],
                kTolerance
            ));
        }
        error = std::max(error, difference);
    }
    worst = std::max(worst, error);
}

void ExpectBits(
    const std::string& name, const std::vector<std::uint16_t>& actual,
    const std::vector<std::uint16_t>& expected
) {
    for (size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != expected[i]) {
            throw std::runtime_error(std::format(
                "{}: index {} expected bits {:#06x} got {:#06x}", name, i, expected[i], actual[i]
            ));
        }
    }
}

void ExpectSameFloats(
    const std::string& name, const std::vector<float>& actual, const std::vector<float>& expected
) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(
            std::format("{}: {} values, expected {}", name, actual.size(), expected.size())
        );
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(expected[i])) {
            throw std::runtime_error(
                std::format("{}: index {} expected {} got {}", name, i, expected[i], actual[i])
            );
        }
    }
}

void CheckRound() {
    auto values = Floats(4099, 20, 3.0f);
    for (const std::uint32_t bits :
         {0x3F808000u, 0x3F818000u, 0xBF808000u, 0x3F807FFFu, 0x3F808001u, 0x00000000u, 0x80000000u,
          0x7F7FFFFFu, 0x00012345u}) {
        values.push_back(std::bit_cast<float>(bits));
    }
    const DeviceBuffer<float> x(values);
    const DeviceBuffer<std::uint16_t> out(values.size());
    round_bf16_gpu(AsBf16(out), x.get(), values.size());
    ExpectBits("round_bf16", out.Read(), RoundAll(values));
    ++cases;
}

void CheckMatmul(int n, int m, int batch_size, int offset) {
    const auto rows = static_cast<size_t>(batch_size);
    const auto rounded = RoundAll(Floats(rows * m + offset, 21));
    const DeviceBuffer<std::uint16_t> x(rounded);
    const Weights w(n, m, 22);
    const DeviceBuffer<float> out(rows * n);
    matmul_bf16_gpu(out.get(), AsBf16(x) + offset, w.get(), n, m, batch_size);
    const auto values = FromBits(rounded);
    const std::vector<float> inputs(values.begin() + offset, values.end());
    ExpectNear(
        std::format("matmul {}x{} batch {} offset {}", n, m, batch_size, offset), out.Read(),
        Reference(inputs, w.values(), n, m, batch_size)
    );
    ++cases;
}

// Each output must not depend on the batch size, and so on the kernel it selects, or on whether
// the input rows allow 16-byte loads.
void CheckMatmulPaths(int n, int m, int batch_size, int prefix) {
    const auto rows = static_cast<size_t>(batch_size);
    const auto rounded = RoundAll(Floats(rows * m, 23));
    std::vector<std::uint16_t> shifted(1);
    shifted.insert(shifted.end(), rounded.begin(), rounded.end());
    const DeviceBuffer<std::uint16_t> aligned(rounded), unaligned(shifted);
    const Weights w(n, m, 24);
    const DeviceBuffer<float> full(rows * n), part(static_cast<size_t>(prefix) * n), slow(rows * n);
    matmul_bf16_gpu(full.get(), AsBf16(aligned), w.get(), n, m, batch_size);
    matmul_bf16_gpu(part.get(), AsBf16(aligned), w.get(), n, m, prefix);
    matmul_bf16_gpu(slow.get(), AsBf16(unaligned) + 1, w.get(), n, m, batch_size);
    const auto expected = full.Read();
    const auto name = std::format("matmul paths {}x{} batch {}", n, m, batch_size);
    ExpectSameFloats(
        name + " prefix", part.Read(),
        std::vector<float>(expected.begin(), expected.begin() + static_cast<size_t>(prefix) * n)
    );
    ExpectSameFloats(name + " unaligned", slow.Read(), expected);
    ++cases;
}

void CheckProjectQkv(int q_dim, int kv_dim, int m, int batch_size) {
    const auto rows = static_cast<size_t>(batch_size);
    const auto input = Floats(rows * m, 1);
    const DeviceBuffer<float> x(input);
    const Weights wq(q_dim, m, 2);
    const Weights wk(kv_dim, m, 3);
    const Weights wv(kv_dim, m, 4);
    const DeviceBuffer<float> q(rows * q_dim), k(rows * kv_dim), v(rows * kv_dim);
    const DeviceBuffer<std::uint16_t> rounded(rows * m);
    project_qkv_bf16_gpu(
        q.get(), k.get(), v.get(), AsBf16(rounded), x.get(), wq.get(), wk.get(), wv.get(), q_dim,
        kv_dim, m, batch_size
    );
    const auto name = std::format("project_qkv {} {} {} batch {}", q_dim, kv_dim, m, batch_size);
    const auto bits = RoundAll(input);
    ExpectBits(name + " rounded input", rounded.Read(), bits);
    const auto values = FromBits(bits);
    ExpectNear(name + " q", q.Read(), Reference(values, wq.values(), q_dim, m, batch_size));
    ExpectNear(name + " k", k.Read(), Reference(values, wk.values(), kv_dim, m, batch_size));
    ExpectNear(name + " v", v.Read(), Reference(values, wv.values(), kv_dim, m, batch_size));

    const DeviceBuffer<float> q2(rows * q_dim), k2(rows * kv_dim), v2(rows * kv_dim);
    project_qkv_bf16_gpu(
        q2.get(), k2.get(), v2.get(), AsBf16(rounded), nullptr, wq.get(), wk.get(), wv.get(),
        q_dim, kv_dim, m, batch_size
    );
    ExpectSameFloats(name + " q from the rounded input", q2.Read(), q.Read());
    ExpectSameFloats(name + " k from the rounded input", k2.Read(), k.Read());
    ExpectSameFloats(name + " v from the rounded input", v2.Read(), v.Read());
    ++cases;
}

void CheckMatmulAdd(int n, int m, int batch_size) {
    const auto rows = static_cast<size_t>(batch_size);
    const auto residual = Floats(rows * n, 5, 2.0f);
    const auto input = Floats(rows * m, 6);
    const DeviceBuffer<float> x(input);
    const Weights w(n, m, 7);
    const DeviceBuffer<float> out(residual);
    const DeviceBuffer<std::uint16_t> rounded(rows * m);
    matmul_add_bf16_gpu(out.get(), AsBf16(rounded), x.get(), w.get(), n, m, batch_size);
    const auto name = std::format("matmul_add {}x{} batch {}", n, m, batch_size);
    const auto bits = RoundAll(input);
    ExpectBits(name + " rounded input", rounded.Read(), bits);
    const auto result = out.Read();
    ExpectNear(name, result, Reference(FromBits(bits), w.values(), n, m, batch_size, &residual));

    const DeviceBuffer<float> out2(residual);
    matmul_add_bf16_gpu(out2.get(), AsBf16(rounded), nullptr, w.get(), n, m, batch_size);
    ExpectSameFloats(name + " from the rounded input", out2.Read(), result);
    ++cases;
}

int silu_flips = 0;

void CheckFeedForward(int hidden_dim, int dim, int batch_size) {
    const auto rows = static_cast<size_t>(batch_size);
    const auto residual = Floats(rows * dim, 8, 2.0f);
    const auto input = Floats(rows * dim, 9);
    const DeviceBuffer<float> x(input);
    const Weights w1(hidden_dim, dim, 10);
    const Weights w2(dim, hidden_dim, 11);
    const Weights w3(hidden_dim, dim, 12);
    const DeviceBuffer<float> out(residual);
    const auto count = ffn_bf16_rounded_count(hidden_dim, dim, batch_size);
    const DeviceBuffer<std::uint16_t> rounded(count);
    const DeviceBuffer<float> scratch(2 * rows * hidden_dim);
    ffn_add_bf16_gpu(
        out.get(), AsBf16(rounded), scratch.get(), scratch.get() + rows * hidden_dim, x.get(),
        w1.get(), w2.get(), w3.get(), hidden_dim, dim, batch_size
    );
    const auto name = std::format("feed_forward {}x{} batch {}", hidden_dim, dim, batch_size);
    const auto bits = RoundAll(input);
    const auto all = rounded.Read();
    ExpectBits(
        name + " rounded input", std::vector<std::uint16_t>(all.begin(), all.begin() + rows * dim),
        bits
    );
    // Both feed-forward paths sum gate and up in the same order as the plain matmul.
    const DeviceBuffer<std::uint16_t> inputs_bits(bits);
    const DeviceBuffer<float> lin1(rows * hidden_dim), lin2(rows * hidden_dim);
    matmul_bf16_gpu(lin1.get(), AsBf16(inputs_bits), w1.get(), hidden_dim, dim, batch_size);
    matmul_bf16_gpu(lin2.get(), AsBf16(inputs_bits), w3.get(), hidden_dim, dim, batch_size);
    const auto inputs = FromBits(bits);
    const auto gate = lin1.Read();
    const auto up = lin2.Read();
    ExpectNear(name + " gate", gate, Reference(inputs, w1.values(), hidden_dim, dim, batch_size));
    ExpectNear(name + " up", up, Reference(inputs, w3.values(), hidden_dim, dim, batch_size));

    // The GPU's expf may differ from the host's in the last bit, which can move the BF16
    // rounding by one step; anything further is a bug.
    const std::vector<std::uint16_t> hidden(all.end() - rows * hidden_dim, all.end());
    for (size_t i = 0; i < hidden.size(); ++i) {
        const float value = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
        const auto expected = RoundBits(value);
        if (hidden[i] != expected) {
            const auto steps = std::abs(static_cast<int>(hidden[i]) - static_cast<int>(expected));
            if (steps > 1 || ((hidden[i] ^ expected) & 0x8000u) != 0) {
                throw std::runtime_error(std::format(
                    "{} hidden: index {} expected bits {:#06x} got {:#06x}", name, i, expected,
                    hidden[i]
                ));
            }
            ++silu_flips;
        }
    }
    ExpectNear(
        name, out.Read(),
        Reference(FromBits(hidden), w2.values(), dim, hidden_dim, batch_size, &residual)
    );

    const DeviceBuffer<float> out2(residual);
    ffn_add_bf16_gpu(
        out2.get(), AsBf16(rounded), scratch.get(), scratch.get() + rows * hidden_dim, nullptr,
        w1.get(), w2.get(), w3.get(), hidden_dim, dim, batch_size
    );
    ExpectSameFloats(name + " from the rounded input", out2.Read(), out.Read());
    ++cases;
}

void CheckRmsNorm(int dim, int batch_size) {
    const auto rows = static_cast<size_t>(batch_size);
    const DeviceBuffer<float> x(Floats(rows * dim, 13, 3.0f));
    const DeviceBuffer<std::uint16_t> weight(RoundAll(Floats(dim, 14, 2.0f)));
    const DeviceBuffer<float> expected(rows * dim), out(rows * dim);
    const DeviceBuffer<std::uint16_t> rounded(rows * dim);
    rmsnorm_gpu(expected.get(), x.get(), AsBf16(weight), 1e-6f, dim, batch_size);
    rmsnorm_bf16_gpu(out.get(), AsBf16(rounded), x.get(), AsBf16(weight), 1e-6f, dim, batch_size);
    const auto name = std::format("rmsnorm {} batch {}", dim, batch_size);
    const auto values = expected.Read();
    ExpectSameFloats(name, out.Read(), values);
    ExpectBits(name + " rounded", rounded.Read(), RoundAll(values));
    ++cases;
}

long long ambiguous_weights = 0;
long long all_weights = 0;

// The kernel rounds each weight exp(score - running maximum) to BF16 per tile of 64 keys.
// Where the exact weight lies within kWindow of a BF16 midpoint, the GPU's FP32 score may round
// the other way; such weights add their one-step difference to that output's tolerance.
// Simulated tensor-core scores (f32 sums of 16 products, truncated) err by at most 1.5e-6 here
// and 5.4e-6 with the 4x query scale, so a weight's relative error stays below 1.1e-5 plus
// the error of expf. A case fails if more than 1% of its weights are flagged.
void CheckPromptAttention(
    int head_dim, int n_heads, int n_kv_heads, int pos, int batch_size, float query_scale = 4.0f
) {
    constexpr int kTile = 64;
    constexpr double kWindow = 1.5e-5;
    long long flagged = 0;
    long long weights_checked = 0;
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int kv_len = pos + batch_size;
    const int capacity = kv_len + 3;
    const auto query = Floats(static_cast<size_t>(batch_size) * q_dim, 30, query_scale);
    auto key_bits = RoundAll(Floats(static_cast<size_t>(capacity) * kv_dim, 31));
    auto value_bits = RoundAll(Floats(static_cast<size_t>(capacity) * kv_dim, 32));
    std::fill(key_bits.begin() + static_cast<size_t>(kv_len) * kv_dim, key_bits.end(), 0x7FC0);
    std::fill(value_bits.begin() + static_cast<size_t>(kv_len) * kv_dim, value_bits.end(), 0x7FC0);
    const DeviceBuffer<float> q(query);
    const DeviceBuffer<std::uint16_t> k(key_bits), v(value_bits);
    const DeviceBuffer<std::int32_t> start(std::vector<std::int32_t>{pos});
    const DeviceBuffer<float> out(static_cast<size_t>(batch_size) * q_dim);
    attn_prompt_bf16_gpu(
        out.get(), nullptr, q.get(), AsBf16(k), AsBf16(v), head_dim, n_heads, n_kv_heads,
        start.get(), batch_size
    );
    const auto actual = out.Read();
    const DeviceBuffer<float> out2(static_cast<size_t>(batch_size) * q_dim);
    const DeviceBuffer<std::uint16_t> rounded(static_cast<size_t>(batch_size) * q_dim);
    attn_prompt_bf16_gpu(
        out2.get(), AsBf16(rounded), q.get(), AsBf16(k), AsBf16(v), head_dim, n_heads,
        n_kv_heads, start.get(), batch_size
    );
    const auto keys = FromBits(key_bits);
    const auto values = FromBits(value_bits);
    const auto rounded_query = FromBits(RoundAll(query));
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    const auto name = std::format(
        "prompt attention head_dim {}, {} heads, {} kv heads, pos {}, batch {}", head_dim,
        n_heads, n_kv_heads, pos, batch_size
    );
    ExpectSameFloats(name + " with a rounded copy", out2.Read(), actual);
    ExpectBits(name + " rounded copy", rounded.Read(), RoundAll(actual));

    double error = 0.0;
    std::vector<double> scores(kTile), output(head_dim), slack(head_dim);
    for (int token = 0; token < batch_size; ++token) {
        for (int head = 0; head < n_heads; ++head) {
            const int kv_head = head / (n_heads / n_kv_heads);
            const float* row = rounded_query.data() + static_cast<size_t>(token) * q_dim +
                head * head_dim;
            const int visible = pos + token + 1;
            double maximum = -INFINITY;
            double total = 0.0;
            std::ranges::fill(output, 0.0);
            std::ranges::fill(slack, 0.0);
            for (int base = 0; base < visible; base += kTile) {
                const int count = std::min(kTile, visible - base);
                double tile_maximum = -INFINITY;
                for (int j = 0; j < count; ++j) {
                    const float* key = keys.data() + static_cast<size_t>(base + j) * kv_dim +
                        kv_head * head_dim;
                    double sum = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        sum += static_cast<double>(row[d]) * key[d];
                    }
                    scores[j] = sum * scale;
                    tile_maximum = std::max(tile_maximum, scores[j]);
                }
                const double next = std::max(maximum, tile_maximum);
                const double factor = std::exp(maximum - next);
                total *= factor;
                for (int d = 0; d < head_dim; ++d) {
                    output[d] *= factor;
                    slack[d] *= factor;
                }
                for (int j = 0; j < count; ++j) {
                    const double weight = std::exp(scores[j] - next);
                    total += weight;
                    const auto bits = RoundBits(static_cast<float>(weight));
                    const double rounded = FromBits(bits);
                    const double other = FromBits(
                        static_cast<std::uint16_t>(weight > rounded ? bits + 1 : bits - 1)
                    );
                    const bool ambiguous =
                        std::fabs(weight - (rounded + other) / 2) <= kWindow * weight;
                    flagged += ambiguous;
                    ++weights_checked;
                    const float* value = values.data() +
                        static_cast<size_t>(base + j) * kv_dim + kv_head * head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        output[d] += rounded * value[d];
                        if (ambiguous) {
                            slack[d] += std::fabs((other - rounded) * value[d]);
                        }
                    }
                }
                maximum = next;
            }
            for (int d = 0; d < head_dim; ++d) {
                const auto index = static_cast<size_t>(token) * q_dim + head * head_dim + d;
                const double expected = output[d] / total;
                const double difference = std::fabs(actual[index] - expected);
                if (!(difference <= kTolerance + slack[d] / total)) {
                    throw std::runtime_error(std::format(
                        "{}: token {} head {} component {} expected {} got {} (tolerance {})",
                        name, token, head, d, expected, actual[index],
                        kTolerance + slack[d] / total
                    ));
                }
                error = std::max(error, difference);
            }
        }
    }
    if (flagged * 100 > weights_checked) {
        throw std::runtime_error(std::format(
            "{}: {} of {} weights near a BF16 midpoint, over 1%", name, flagged, weights_checked
        ));
    }
    ambiguous_weights += flagged;
    all_weights += weights_checked;
    worst = std::max(worst, error);
    ++cases;
}

// Whether this build and device should take the tensor-core path; nullopt when the
// architecture list (such as "native") does not say.
std::optional<bool> ExpectTensorCores() {
    int device = 0;
    cudaDeviceProp properties{};
    CHECK_CUDA(cudaGetDevice(&device));
    CHECK_CUDA(cudaGetDeviceProperties(&properties, device));
    const int capability = properties.major * 10 + properties.minor;
    std::cout << std::format(
        "device sm_{}, built for {}: tensor-core path {}\n", capability, QWEN3_CUDA_ARCHITECTURES,
        bf16_matmul_cuda() ? "on" : "off"
    );
    bool built = false;
    std::string_view architectures = QWEN3_CUDA_ARCHITECTURES;
    while (!architectures.empty()) {
        const auto end = architectures.find(',');
        const auto entry = architectures.substr(0, end);
        int architecture = 0;
        if (std::from_chars(entry.data(), entry.data() + entry.size(), architecture).ec != std::errc{}) {
            return std::nullopt;
        }
        built |= architecture >= 80 && architecture <= capability;
        architectures = end == std::string_view::npos ? "" : architectures.substr(end + 1);
    }
    return capability >= 80 && built;
}

}  // namespace

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::cout << "Skipping tensor-core tests: no CUDA device found\n";
        const char* require = std::getenv("QWEN3_REQUIRE_CUDA");
        return require != nullptr && std::string(require) == "1" ? 1 : kSkipped;
    }
    try {
        CHECK_CUDA(cudaSetDevice(0));
        const auto expected = ExpectTensorCores();
        if (expected && *expected != bf16_matmul_cuda()) {
            throw std::runtime_error("the tensor-core path was selected wrongly for this device");
        }
        if (!bf16_matmul_cuda()) {
            std::cout << "FP32 prompt kernels selected, as expected; BF16 kernels not run\n";
            return 0;
        }
        CheckRound();
        for (const int batch_size : {2, 17, 129}) {
            CheckRmsNorm(40, batch_size);
            CheckRmsNorm(1024, batch_size);
        }
        for (const int batch_size : {2, 17, 32, 33, 63, 64, 65, 96, 97, 127, 128, 129, 511, 512, 513, 1025}) {
            CheckProjectQkv(36, 12, 40, batch_size);
            CheckProjectQkv(13, 5, 97, batch_size);
            CheckProjectQkv(256, 64, 1024, batch_size);
            CheckMatmulAdd(97, 40, batch_size);
            CheckMatmulAdd(40, 48, batch_size);
            CheckMatmulAdd(128, 2048, batch_size);
            CheckFeedForward(72, 40, batch_size);
            CheckFeedForward(13, 97, batch_size);
            CheckFeedForward(1536, 128, batch_size);
            CheckMatmul(33, 40, batch_size, 1);
        }
        for (const int batch_size : {kMatmulSwitch, kMatmulSwitch + 1}) {
            CheckMatmul(200, 1024, batch_size, 0);
            CheckFeedForward(1536, 128, batch_size);
        }
        CheckMatmulPaths(200, 1024, kMatmulSwitch + 1, kMatmulSwitch);
        CheckMatmulPaths(1024, 3072, kMatmulSwitch + 1, kMatmulSwitch);
        CheckMatmulPaths(200, 1024, 129, 17);
        CheckMatmulPaths(1024, 3072, 316, 33);
        for (const int batch_size : {17, 128}) {
            CheckProjectQkv(2048, 1024, 1024, batch_size);
            CheckMatmulAdd(1024, 2048, batch_size);
            CheckFeedForward(3072, 1024, batch_size);
        }
        for (const int length : {2, 17, 63, 64, 65, 127, 128, 129, 511, 512, 513, 1025}) {
            const int batch_size = std::min(length, 512);
            CheckPromptAttention(128, 16, 8, length - batch_size, batch_size);
        }
        CheckPromptAttention(128, 16, 8, 188, 128);
        CheckPromptAttention(128, 16, 8, 100, 17);
        CheckPromptAttention(128, 4, 2, 0, 65, 16.0f);
        CheckPromptAttention(128, 4, 1, 40, 2, 16.0f);
        CheckPromptAttention(96, 4, 4, 300, 65);
        CheckPromptAttention(64, 8, 2, 70, 3);
        CheckPromptAttention(40, 6, 3, 130, 5);
        CheckPromptAttention(16, 4, 2, 20, 7);
        CheckPromptAttention(12, 4, 2, 9, 129);
        for (const int batch_size : {127, 128, 129}) {
            CheckPromptAttention(12, 4, 2, 0, batch_size);
        }
        CheckProjectQkv(4096, 1024, 2560, 2);
        CheckMatmulAdd(2560, 4096, 2);
        CheckFeedForward(9728, 2560, 2);
        std::cout << std::format(
            "{} tensor-core cases within {} of the BF16-rounded reference (max error {:.3g}); {} "
            "hidden values one BF16 step from the host's SiLU; {} of {} attention weights near a "
            "BF16 midpoint\n",
            cases, kTolerance, worst, silu_flips, ambiguous_weights, all_weights
        );
    } catch (const std::exception& error) {
        std::cerr << "tensor-core test failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
