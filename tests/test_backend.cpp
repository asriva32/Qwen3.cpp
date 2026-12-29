#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <utility>
#include <vector>

#include "backend.h"
#include "config.h"
#include "state.h"

#if QWEN3_HAS_CUDA
int CudaDeviceCount();
bool CudaTensorCores();
#endif

namespace {

constexpr int kSkipped = 77;
constexpr int kDim = 256;
constexpr int kHiddenDim = 768;
constexpr int kHeads = 4;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 64;
constexpr int kMaxSeqLen = 64;
constexpr int kVocab = 37;
constexpr float kEps = 1e-6f;
constexpr float kTheta = 1000000.0f;
constexpr float kRelativeFloor = 1e-3f;

struct Tolerance {
    float absolute;
    float relative;
};

constexpr Tolerance kExact{0.0f, 0.0f};
constexpr Tolerance kRmsNorm{5e-6f, 0.0f};
constexpr Tolerance kMatmul{4e-5f, 0.0f};
constexpr Tolerance kQkNormRope{5e-6f, 0.0f};
constexpr Tolerance kCacheK{5e-7f, 8e-3f};
constexpr Tolerance kAttention{1e-5f, 0.0f};
constexpr Tolerance kFeedForward{1e-5f, 0.0f};
// On sm_80+ GPUs a multi-token feed-forward rounds silu(gate) * up to BF16; with
// these shapes that moves outputs by up to 2.0e-3 in simulation.
constexpr Tolerance kFeedForwardBf16{3e-3f, 0.0f};
// Multi-token attention there rounds the query and the softmax weights to BF16; with these
// shapes that moves outputs by up to 1.0e-2 in simulation.
constexpr Tolerance kAttentionBf16{2e-2f, 0.0f};

std::mt19937 generator(20260101);

std::vector<float> RandomFloats(size_t count, float low, float high) {
    std::uniform_real_distribution<float> distribution(low, high);
    std::vector<float> values(count);
    for (auto& value : values) value = distribution(generator);
    return values;
}

std::vector<std::bfloat16_t> RandomBfloats(size_t count, float low, float high) {
    const auto floats = RandomFloats(count, low, high);
    std::vector<std::bfloat16_t> values(count);
    std::ranges::transform(floats, values.begin(), [](float value) {
        return static_cast<std::bfloat16_t>(value);
    });
    return values;
}

std::vector<float> ToFloats(const std::vector<std::bfloat16_t>& values) {
    std::vector<float> floats(values.size());
    std::ranges::transform(values, floats.begin(), [](std::bfloat16_t value) {
        return static_cast<float>(value);
    });
    return floats;
}

// Exact in BF16, so the GPU's BF16 rounding of multi-token matmul inputs is lossless.
std::vector<float> RandomBf16Floats(size_t count, float low, float high) {
    return ToFloats(RandomBfloats(count, low, high));
}

bool tensor_cores = false;

struct Pair {
    Buffer cpu;
    Buffer cuda;
};

class Backends {
public:
    Backends() : cpu_(CreateBackend(Device::CPU)), cuda_(CreateBackend(Device::GPU)) {}

    template <typename T>
    Pair Upload(const std::vector<T>& values) {
        const auto size = values.size() * sizeof(T);
        return {cpu_->Upload(values.data(), size), cuda_->Upload(values.data(), size)};
    }

    Pair Allocate(size_t size) {
        return {cpu_->Allocate(size), cuda_->Allocate(size)};
    }

    template <typename T>
    std::pair<std::vector<T>, std::vector<T>> Download(const Pair& pair, size_t count) {
        std::vector<T> cpu(count);
        std::vector<T> cuda(count);
        cpu_->Download(cpu.data(), pair.cpu.Data(), count * sizeof(T));
        cuda_->Synchronize();
        cuda_->Download(cuda.data(), pair.cuda.Data(), count * sizeof(T));
        return {std::move(cpu), std::move(cuda)};
    }

    Backend& Cpu() { return *cpu_; }
    Backend& Cuda() { return *cuda_; }

private:
    std::unique_ptr<Backend> cpu_;
    std::unique_ptr<Backend> cuda_;
};

const Buffer& OnCpu(const Pair& pair) { return pair.cpu; }
const Buffer& OnCuda(const Pair& pair) { return pair.cuda; }

template <typename Operation>
void RunOnBoth(Backends& backends, Operation operation) {
    operation(backends.Cpu(), OnCpu);
    operation(backends.Cuda(), OnCuda);
}

int failures = 0;

bool Mismatch(float cpu, float cuda, Tolerance tolerance) {
    return !std::isfinite(cpu) || !std::isfinite(cuda) ||
        std::abs(cpu - cuda) > tolerance.absolute + tolerance.relative * std::abs(cpu);
}

void CheckMismatchDetectsNonFinite() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();
    const bool detected = Mismatch(nan, 1.0f, kExact) && Mismatch(1.0f, nan, kExact) &&
        Mismatch(nan, nan, kExact) && Mismatch(infinity, infinity, kExact) &&
        Mismatch(-infinity, 1.0f, kMatmul) && !Mismatch(1.0f, 1.0f, kExact);
    if (!detected) {
        throw std::runtime_error("Compare does not reject non-finite values");
    }
}

void Compare(
    const std::string& op,
    int batch_size,
    const std::vector<float>& cpu,
    const std::vector<float>& cuda,
    Tolerance tolerance
) {
    float max_absolute = 0.0f;
    float max_relative = 0.0f;
    size_t mismatches = 0;
    for (size_t i = 0; i < cpu.size(); ++i) {
        const float difference = std::abs(cpu[i] - cuda[i]);
        if (Mismatch(cpu[i], cuda[i], tolerance)) {
            ++mismatches;
        }
        max_absolute = std::max(max_absolute, difference);
        if (std::abs(cpu[i]) >= kRelativeFloor) {
            max_relative = std::max(max_relative, difference / std::abs(cpu[i]));
        }
    }
    std::cout << "backend-err " << op << ' ' << batch_size
              << " abs=" << max_absolute << " rel=" << max_relative << '\n';
    if (mismatches != 0) {
        std::cout << "FAILED " << op << ' ' << batch_size << ": " << mismatches
                  << " of " << cpu.size() << " values exceed the tolerance\n";
        ++failures;
    }
}

void CompareFloats(
    Backends& backends, const std::string& op, int batch_size,
    const Pair& pair, size_t count, Tolerance tolerance
) {
    const auto [cpu, cuda] = backends.Download<float>(pair, count);
    Compare(op, batch_size, cpu, cuda, tolerance);
}

void SetInputs(Backends& backends, const std::vector<std::int32_t>& tokens, int pos) {
    backends.Cpu().SetInputs(tokens, pos);
    backends.Cuda().SetInputs(tokens, pos);
}

void TestEmbedding(Backends& backends, int batch_size) {
    std::uniform_int_distribution<std::int32_t> distribution(0, kVocab - 1);
    std::vector<std::int32_t> tokens(static_cast<size_t>(batch_size));
    for (auto& token : tokens) token = distribution(generator);
    SetInputs(backends, tokens, 0);
    const size_t count = static_cast<size_t>(batch_size) * kDim;
    const auto table =
        backends.Upload(RandomBfloats(static_cast<size_t>(kVocab) * kDim, -1.0f, 1.0f));
    const auto out = backends.Allocate(count * sizeof(float));
    RunOnBoth(backends, [&](Backend& backend, auto on) {
        backend.Embedding(
            on(out).template Get<float>(), on(table).template Get<std::bfloat16_t>(),
            kDim, batch_size
        );
    });
    CompareFloats(backends, "embedding", batch_size, out, count, kExact);
}

void TestRmsNorm(Backends& backends, int batch_size) {
    const size_t count = static_cast<size_t>(batch_size) * kDim;
    const auto x = backends.Upload(RandomFloats(count, -2.0f, 2.0f));
    const auto weight = backends.Upload(RandomBfloats(kDim, 0.5f, 1.5f));
    const auto out = backends.Allocate(count * sizeof(float));
    RunOnBoth(backends, [&](Backend& backend, auto on) {
        backend.RmsNorm(
            on(out).template Get<float>(), on(x).template Get<float>(),
            on(weight).template Get<std::bfloat16_t>(), kEps, kDim, batch_size
        );
    });
    CompareFloats(backends, "rmsnorm", batch_size, out, count, kRmsNorm);
}

void TestMatmul(Backends& backends, int n, int m, int batch_size) {
    const auto x = backends.Upload(RandomFloats(static_cast<size_t>(batch_size) * m, -1.0f, 1.0f));
    const auto weight = backends.Upload(RandomBfloats(static_cast<size_t>(n) * m, -0.1f, 0.1f));
    const size_t count = static_cast<size_t>(batch_size) * n;
    const auto out = backends.Allocate(count * sizeof(float));
    RunOnBoth(backends, [&](Backend& backend, auto on) {
        backend.Matmul(
            on(out).template Get<float>(), on(x).template Get<float>(),
            on(weight).template Get<std::bfloat16_t>(), n, m, batch_size
        );
    });
    CompareFloats(
        backends, "matmul_" + std::to_string(n) + "x" + std::to_string(m),
        batch_size, out, count, kMatmul
    );
}

void TestMatmulAdd(Backends& backends, int n, int m, int batch_size) {
    const size_t count = static_cast<size_t>(batch_size) * n;
    const auto in = backends.Upload(RandomBf16Floats(static_cast<size_t>(batch_size) * m, -1.0f, 1.0f));
    const auto weight = backends.Upload(RandomBfloats(static_cast<size_t>(n) * m, -0.1f, 0.1f));
    const auto x = backends.Upload(RandomFloats(count, -2.0f, 2.0f));
    const auto scratch = backends.Allocate(count * sizeof(float));
    RunOnBoth(backends, [&](Backend& backend, auto on) {
        backend.MatmulAdd(
            on(x).template Get<float>(), on(scratch).template Get<float>(),
            on(in).template Get<float>(), on(weight).template Get<std::bfloat16_t>(),
            n, m, batch_size
        );
    });
    CompareFloats(
        backends, "matmul_add_" + std::to_string(n) + "x" + std::to_string(m),
        batch_size, x, count, kMatmul
    );
}

void TestProjectQkv(Backends& backends, int q_dim, int kv_dim, int m, int batch_size) {
    const auto rows = static_cast<size_t>(batch_size);
    const auto x = backends.Upload(RandomBf16Floats(rows * m, -1.0f, 1.0f));
    const auto wq = backends.Upload(RandomBfloats(static_cast<size_t>(q_dim) * m, -0.1f, 0.1f));
    const auto wk = backends.Upload(RandomBfloats(static_cast<size_t>(kv_dim) * m, -0.1f, 0.1f));
    const auto wv = backends.Upload(RandomBfloats(static_cast<size_t>(kv_dim) * m, -0.1f, 0.1f));
    const auto q = backends.Allocate(rows * q_dim * sizeof(float));
    const auto k = backends.Allocate(rows * kv_dim * sizeof(float));
    const auto v = backends.Allocate(rows * kv_dim * sizeof(float));
    RunOnBoth(backends, [&](Backend& backend, auto on) {
        backend.ProjectQkv(
            on(q).template Get<float>(), on(k).template Get<float>(), on(v).template Get<float>(),
            on(x).template Get<float>(), on(wq).template Get<std::bfloat16_t>(),
            on(wk).template Get<std::bfloat16_t>(), on(wv).template Get<std::bfloat16_t>(),
            q_dim, kv_dim, m, batch_size
        );
    });
    const auto suffix = "_" + std::to_string(q_dim) + "_" + std::to_string(kv_dim) + "x" +
        std::to_string(m);
    CompareFloats(backends, "project_q" + suffix, batch_size, q, rows * q_dim, kMatmul);
    CompareFloats(backends, "project_k" + suffix, batch_size, k, rows * kv_dim, kMatmul);
    CompareFloats(backends, "project_v" + suffix, batch_size, v, rows * kv_dim, kMatmul);
}

void TestQkNormRopeAndUpdateCache(Backends& backends, int batch_size, int pos) {
    const size_t q_count = static_cast<size_t>(batch_size) * kHeads * kHeadDim;
    const size_t kv_count = static_cast<size_t>(batch_size) * kKvHeads * kHeadDim;
    const size_t cache_count = static_cast<size_t>(kMaxSeqLen) * kKvHeads * kHeadDim;
    const auto q = backends.Upload(RandomFloats(q_count, -2.0f, 2.0f));
    const auto k = backends.Upload(RandomFloats(kv_count, -2.0f, 2.0f));
    const auto v = backends.Upload(RandomFloats(kv_count, -2.0f, 2.0f));
    const auto q_norm = backends.Upload(RandomBfloats(kHeadDim, 0.5f, 1.5f));
    const auto k_norm = backends.Upload(RandomBfloats(kHeadDim, 0.5f, 1.5f));
    const auto cache_k = backends.Allocate(cache_count * sizeof(std::bfloat16_t));
    const auto cache_v = backends.Allocate(cache_count * sizeof(std::bfloat16_t));
    SetInputs(backends, std::vector<std::int32_t>(static_cast<size_t>(batch_size)), pos);
    RunOnBoth(backends, [&](Backend& backend, auto on) {
        backend.QkNormRopeAndUpdateCache(
            on(q).template Get<float>(), on(k).template Get<float>(),
            on(v).template Get<float>(),
            on(cache_k).template Get<std::bfloat16_t>(),
            on(cache_v).template Get<std::bfloat16_t>(),
            on(q_norm).template Get<std::bfloat16_t>(),
            on(k_norm).template Get<std::bfloat16_t>(),
            kHeads, kKvHeads, kHeadDim, kEps, kTheta, kHeadDim, batch_size
        );
    });
    const auto suffix = "_pos" + std::to_string(pos);
    CompareFloats(backends, "qk_norm_rope_q" + suffix, batch_size, q, q_count, kQkNormRope);
    CompareFloats(backends, "qk_norm_rope_k" + suffix, batch_size, k, kv_count, kQkNormRope);
    const auto [cpu_k, cuda_k] = backends.Download<std::bfloat16_t>(cache_k, cache_count);
    Compare("cache_k" + suffix, batch_size, ToFloats(cpu_k), ToFloats(cuda_k), kCacheK);
    const auto [cpu_v, cuda_v] = backends.Download<std::bfloat16_t>(cache_v, cache_count);
    Compare("cache_v" + suffix, batch_size, ToFloats(cpu_v), ToFloats(cuda_v), kExact);
}

void TestAttention(Backends& backends, int batch_size, int pos) {
    const size_t q_count = static_cast<size_t>(batch_size) * kHeads * kHeadDim;
    const size_t cache_count = static_cast<size_t>(kMaxSeqLen) * kKvHeads * kHeadDim;
    const size_t score_count = static_cast<size_t>(batch_size) * kHeads * kMaxSeqLen;
    const auto q = backends.Upload(RandomFloats(q_count, -2.0f, 2.0f));
    const auto cache_k = backends.Upload(RandomBfloats(cache_count, -2.0f, 2.0f));
    const auto cache_v = backends.Upload(RandomBfloats(cache_count, -2.0f, 2.0f));
    const auto scores = backends.Allocate(score_count * sizeof(float));
    const auto out = backends.Allocate(q_count * sizeof(float));
    SetInputs(backends, std::vector<std::int32_t>(static_cast<size_t>(batch_size)), pos);
    RunOnBoth(backends, [&](Backend& backend, auto on) {
        backend.Attention(
            on(out).template Get<float>(), on(scores).template Get<float>(),
            on(q).template Get<float>(),
            on(cache_k).template Get<std::bfloat16_t>(),
            on(cache_v).template Get<std::bfloat16_t>(),
            kHeadDim, kHeads, kKvHeads, kMaxSeqLen, batch_size
        );
    });
    CompareFloats(
        backends, "attention_pos" + std::to_string(pos), batch_size, out, q_count,
        tensor_cores && batch_size > 1 ? kAttentionBf16 : kAttention
    );
}

void TestAttentionWithState(Backends& backends, int head_dim, int batch_size, int pos) {
    const Config config(std::format(
        R"({{"act_type":"silu","arch":"Qwen3ForCausalLM","attention_bias":false,"bos_token_id":1,)"
        R"("dim":{},"dtype":"bf16","eos_token_id":2,"head_dim":{},"hidden_dim":{},)"
        R"("max_seq_len":{},"n_heads":{},"n_kv_heads":{},"n_layers":1,"norm_eps":0.000001,)"
        R"("qk_norm":true,"rope_theta":1000000.0,"rotary_dim":{},"tie_word_embeddings":true,)"
        R"("vocab_size":{}}})",
        kDim, head_dim, kHiddenDim, kMaxSeqLen, kHeads, kKvHeads, head_dim, kVocab
    ));
    const State cpu_state(&config, backends.Cpu());
    const State cuda_state(&config, backends.Cuda());
    const bool prompt_kernel = tensor_cores && head_dim <= 128;
    const size_t rows = prompt_kernel ? 1 : std::min<size_t>(kMaxSeqLen, tensor_cores ? 512 : 128);
    const size_t expected_size = rows * kHeads * kMaxSeqLen * sizeof(float);
    const auto name = "attention_state_head_dim" + std::to_string(head_dim);
    if (cuda_state.attn_scores.Size() != expected_size) {
        std::cout << "FAILED " << name << ": score buffer of " << cuda_state.attn_scores.Size()
                  << " bytes, expected " << expected_size << '\n';
        ++failures;
    }
    const size_t q_count = static_cast<size_t>(batch_size) * kHeads * head_dim;
    const size_t cache_count = static_cast<size_t>(kMaxSeqLen) * kKvHeads * head_dim;
    const auto q = backends.Upload(RandomFloats(q_count, -2.0f, 2.0f));
    const auto cache_k = backends.Upload(RandomBfloats(cache_count, -2.0f, 2.0f));
    const auto cache_v = backends.Upload(RandomBfloats(cache_count, -2.0f, 2.0f));
    const auto out = backends.Allocate(q_count * sizeof(float));
    SetInputs(backends, std::vector<std::int32_t>(static_cast<size_t>(batch_size)), pos);
    RunOnBoth(backends, [&](Backend& backend, auto on) {
        const State& state = &backend == &backends.Cpu() ? cpu_state : cuda_state;
        backend.Attention(
            on(out).template Get<float>(), state.attn_scores.Get<float>(),
            on(q).template Get<float>(),
            on(cache_k).template Get<std::bfloat16_t>(),
            on(cache_v).template Get<std::bfloat16_t>(),
            head_dim, kHeads, kKvHeads, kMaxSeqLen, batch_size
        );
    });
    CompareFloats(
        backends, name, batch_size, out, q_count, prompt_kernel ? kAttentionBf16 : kAttention
    );
}

void TestFeedForward(Backends& backends, int batch_size) {
    const size_t count = static_cast<size_t>(batch_size) * kDim;
    const size_t hidden_count = static_cast<size_t>(batch_size) * kHiddenDim;
    const auto in = backends.Upload(RandomBf16Floats(count, -1.0f, 1.0f));
    const auto w1 = backends.Upload(RandomBfloats(static_cast<size_t>(kHiddenDim) * kDim, -0.1f, 0.1f));
    const auto w2 = backends.Upload(RandomBfloats(static_cast<size_t>(kDim) * kHiddenDim, -0.1f, 0.1f));
    const auto w3 = backends.Upload(RandomBfloats(static_cast<size_t>(kHiddenDim) * kDim, -0.1f, 0.1f));
    const auto lin1 = backends.Allocate(hidden_count * sizeof(float));
    const auto lin2 = backends.Allocate(hidden_count * sizeof(float));
    const auto x = backends.Upload(RandomFloats(count, -2.0f, 2.0f));
    const auto scratch = backends.Allocate(count * sizeof(float));
    RunOnBoth(backends, [&](Backend& backend, auto on) {
        backend.FeedForward(
            on(x).template Get<float>(), on(scratch).template Get<float>(),
            on(lin1).template Get<float>(), on(lin2).template Get<float>(),
            on(in).template Get<float>(), on(w1).template Get<std::bfloat16_t>(),
            on(w2).template Get<std::bfloat16_t>(), on(w3).template Get<std::bfloat16_t>(),
            kHiddenDim, kDim, batch_size
        );
    });
    CompareFloats(
        backends, "feed_forward", batch_size, x, count,
        tensor_cores && batch_size > 1 ? kFeedForwardBf16 : kFeedForward
    );
}

void TestSelectToken(Backends& backends, int count, bool tie) {
    auto values = RandomFloats(static_cast<size_t>(count), -10.0f, 10.0f);
    if (tie) {
        const float maximum = *std::ranges::max_element(values) + 1.0f;
        values[static_cast<size_t>(count) / 3] = maximum;
        values[static_cast<size_t>(count) * 2 / 3] = maximum;
        values[static_cast<size_t>(count) - 1] = maximum;
    }
    const auto expected = static_cast<std::int32_t>(
        std::ranges::max_element(values) - values.begin()
    );
    const auto uploaded = backends.Upload(values);
    const std::vector<std::int32_t> inputs{3, 1, 4};
    RunOnBoth(backends, [&](Backend& backend, auto on) {
        backend.SetInputs(inputs, 5);
        backend.SelectToken(on(uploaded).template Get<float>(), count);
    });
    const auto cpu = backends.Cpu().ReadToken();
    const auto cuda = backends.Cuda().ReadToken();
    const auto op = std::string(tie ? "select_token_tie" : "select_token");
    std::cout << "backend-err " << op << ' ' << count << " cpu=" << cpu
              << " cuda=" << cuda << " expected=" << expected << '\n';
    if (cpu != expected || cuda != expected) {
        std::cout << "FAILED " << op << ' ' << count << '\n';
        ++failures;
    }
}

void TestSelectedTokenIsNextInput(Backends& backends) {
    const auto table =
        backends.Upload(RandomBfloats(static_cast<size_t>(kVocab) * kDim, -1.0f, 1.0f));
    auto first = RandomFloats(kVocab, -1.0f, 1.0f);
    auto second = RandomFloats(kVocab, -1.0f, 1.0f);
    first[11] = 5.0f;
    second[29] = 5.0f;
    const auto first_logits = backends.Upload(first);
    const auto second_logits = backends.Upload(second);
    const auto out = backends.Allocate(static_cast<size_t>(kDim) * sizeof(float));
    const std::vector<std::int32_t> prompt{1, 2, 3, 4};
    RunOnBoth(backends, [&](Backend& backend, auto on) {
        backend.SetInputs(prompt, 0);
        backend.SelectToken(on(first_logits).template Get<float>(), kVocab);
        backend.SelectToken(on(second_logits).template Get<float>(), kVocab);
        backend.Embedding(
            on(out).template Get<float>(), on(table).template Get<std::bfloat16_t>(), kDim, 1
        );
    });
    const auto selected_logits = [&](Backend& backend) {
        std::vector<float> logits(kVocab);
        backend.Download(logits.data(), backend.SelectedLogits(), kVocab * sizeof(float));
        return logits;
    };
    for (Backend* backend : {&backends.Cpu(), &backends.Cuda()}) {
        const auto first_token = backend->ReadToken();
        const bool first_kept =
            backend == &backends.Cpu() || selected_logits(*backend) == first;
        const auto second_token = backend->ReadToken();
        const bool second_kept =
            backend == &backends.Cpu() || selected_logits(*backend) == second;
        if (!first_kept || !second_kept) {
            std::cout << "FAILED selected_logits\n";
            ++failures;
        }
        bool rejected = false;
        try {
            backend->ReadToken();
        } catch (const std::logic_error&) {
            rejected = true;
        }
        if (first_token != 11 || second_token != 29 || !rejected) {
            std::cout << "FAILED read_token order " << first_token << ' ' << second_token
                      << " rejected=" << rejected << '\n';
            ++failures;
        }
    }
    CompareFloats(backends, "selected_embedding", 1, out, kDim, kExact);
    std::vector<std::bfloat16_t> row(kDim);
    backends.Cpu().Download(
        row.data(), table.cpu.Get<std::bfloat16_t>() + 29 * kDim, kDim * sizeof(std::bfloat16_t)
    );
    std::vector<float> actual(kDim);
    backends.Cpu().Download(actual.data(), out.cpu.Data(), kDim * sizeof(float));
    if (actual != ToFloats(row)) {
        std::cout << "FAILED selected token is not the next input\n";
        ++failures;
    }
}

void TestDecodeGraph(Backends& backends) {
    Backend& cuda = backends.Cuda();
    bool rejected = false;
    try {
        cuda.RunDecode();
    } catch (const std::logic_error&) {
        rejected = true;
    }
    const auto destination = backends.Upload(std::vector<float>(kDim, 0.0f));
    const auto scratch = backends.Allocate(kDim * sizeof(float));
    const auto one = backends.Upload(std::vector<float>{1.0f});
    const auto weight = backends.Upload(std::vector<std::bfloat16_t>(kDim, 1.0bf16));
    cuda.PrepareDecode([&] {
        cuda.MatmulAdd(
            destination.cuda.Get<float>(), scratch.cuda.Get<float>(), one.cuda.Get<float>(),
            weight.cuda.Get<std::bfloat16_t>(), kDim, 1, 1
        );
    });
    std::vector<float> after_prepare(kDim);
    cuda.Synchronize();
    cuda.Download(after_prepare.data(), destination.cuda.Data(), kDim * sizeof(float));
    cuda.RunDecode();
    cuda.RunDecode();
    std::vector<float> after_runs(kDim);
    cuda.Synchronize();
    cuda.Download(after_runs.data(), destination.cuda.Data(), kDim * sizeof(float));
    const bool recorded = std::ranges::all_of(after_prepare, [](float v) { return v == 0.0f; });
    const bool replayed = std::ranges::all_of(after_runs, [](float v) { return v == 2.0f; });
    std::cout << "backend-err decode_graph rejected=" << rejected << " recorded=" << recorded
              << " replayed=" << replayed << '\n';
    if (!rejected || !recorded || !replayed) {
        std::cout << "FAILED decode_graph\n";
        ++failures;
    }
}

void RunAll() {
    Backends backends;
#if QWEN3_HAS_CUDA
    tensor_cores = CudaTensorCores();
#endif
    for (const int batch_size : {1, 19}) {
        TestEmbedding(backends, batch_size);
        TestRmsNorm(backends, batch_size);
        TestMatmul(backends, 384, kDim, batch_size);
        TestMatmul(backends, kDim, kHiddenDim, batch_size);
        TestMatmul(backends, 97, 40, batch_size);
        TestProjectQkv(backends, kHeads * kHeadDim, kKvHeads * kHeadDim, kDim, batch_size);
        TestMatmulAdd(backends, kDim, kHeads * kHeadDim, batch_size);
        TestMatmulAdd(backends, 97, 40, batch_size);
        TestProjectQkv(backends, 13, 5, 97, batch_size);
        for (const int pos : {0, 7}) {
            TestQkNormRopeAndUpdateCache(backends, batch_size, pos);
            TestAttention(backends, batch_size, pos);
        }
        TestFeedForward(backends, batch_size);
    }
    TestAttentionWithState(backends, kHeadDim, 19, 7);
    TestAttentionWithState(backends, 144, 40, 20);
    TestSelectToken(backends, 151936, false);
    TestSelectToken(backends, 151936, true);
    TestSelectToken(backends, 97, true);
    TestSelectedTokenIsNextInput(backends);
    TestDecodeGraph(backends);
}

}  // namespace

int main() {
    try {
        CheckMismatchDetectsNonFinite();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::string reason;
#if QWEN3_HAS_CUDA
    if (CudaDeviceCount() == 0) reason = "no CUDA device found";
#else
    reason = "this build has no CUDA backend";
#endif
    if (!reason.empty()) {
        const char* require = std::getenv("QWEN3_REQUIRE_CUDA");
        const bool required = require && std::string(require) == "1";
        std::cout << (required ? "FAIL: " : "SKIPPED: ") << reason << '\n';
        return required ? 1 : kSkipped;
    }
    try {
        RunAll();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "PASSED" : "FAILED") << " backend parity\n";
    return failures == 0 ? 0 : 1;
}
