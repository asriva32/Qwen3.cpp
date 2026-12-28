#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"

namespace {

using Counts = std::map<std::string, std::size_t>;

constexpr int kContextLength = 256;

struct Case {
    std::string name;
    std::size_t prompt_tokens;
    std::size_t generated_tokens;
    float temperature;
};

std::string MatmulName(int n, int m) {
    return std::format("matmul {}x{}", n, m);
}

void AddForwards(
    Counts& counts, const Config& config, std::size_t forwards, std::size_t with_logits
) {
    if (forwards == 0) {
        return;
    }
    const auto layers = static_cast<std::size_t>(config.n_layers);
    const int q_dim = config.n_heads * config.head_dim;
    const int kv_dim = config.n_kv_heads * config.head_dim;
    counts["rmsnorm"] += forwards * 2 * layers + with_logits;
    counts[MatmulName(q_dim, config.dim)] += forwards * layers;
    counts[MatmulName(kv_dim, config.dim)] += forwards * layers * 2;
    counts[MatmulName(config.dim, q_dim)] += forwards * layers;
    counts[MatmulName(config.vocab_size, config.dim)] += with_logits;
    counts["qk_norm_rope_cache"] += forwards * layers;
    counts["attention"] += forwards * layers;
    counts["feed_forward"] += forwards * layers;
    counts["add"] += forwards * layers * 2;
}

Counts Actual(const ProfilingBackend& profiler, ProfilePhase phase) {
    Counts counts;
    for (const auto& entry : profiler.Entries(phase)) {
        counts[entry.operation] = entry.calls;
    }
    return counts;
}

std::string Show(const Counts& counts) {
    std::string text;
    for (const auto& [operation, calls] : counts) {
        text += std::format("\n    {}: {}", operation, calls);
    }
    return text;
}

void ExpectCounts(const std::string& name, const Counts& expected, const Counts& actual) {
    if (expected != actual) {
        throw std::runtime_error(
            name + " call counts differ\n  expected:" + Show(expected) +
            "\n  actual:" + Show(actual)
        );
    }
}

void Check(const std::string& path, const Case& c) {
    std::vector<std::int32_t> prompt(c.prompt_tokens);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<std::int32_t>(2 + i % 90);
    }
    const auto generate = [&](Model& model) {
        return model.Generate(prompt, c.generated_tokens, false, c.temperature, 7).tokens;
    };

    Model plain(path, kContextLength);
    if (plain.GetProfiler() != nullptr) {
        throw std::runtime_error("A model without profiling created a profiler");
    }
    Model profiled(path, kContextLength, Device::CPU, true);
    const auto expected_tokens = generate(plain);
    const auto& config = profiled.GetInferenceConfig();
    const auto* profiler = profiled.GetProfiler();

    const std::size_t batch = std::min(c.prompt_tokens, kPrefillBatchSize);
    const std::size_t chunks = (c.prompt_tokens + batch - 1) / batch;
    Counts prefill{
        {"embedding", chunks},
        {"synchronize", 1},
        {"select_token", 1},
    };
    AddForwards(prefill, config, chunks, 1);

    const std::size_t decode_forwards = c.generated_tokens - 1;
    Counts decode;
    if (decode_forwards > 0) {
        decode["embedding"] = decode_forwards;
        decode["select_token"] = decode_forwards;
    }
    AddForwards(decode, config, decode_forwards, decode_forwards);
    decode["read_token"] = c.generated_tokens;
    if (c.temperature != 0.0f) {
        decode["download"] = c.generated_tokens;
    }

    for (const std::string run : {"first", "second"}) {
        const auto name = c.name + ", " + run + " Generate";
        if (generate(profiled) != expected_tokens) {
            throw std::runtime_error(name + ": profiling changed the generated tokens");
        }
        ExpectCounts(name + " prefill", prefill, Actual(*profiler, ProfilePhase::Prefill));
        ExpectCounts(name + " decode", decode, Actual(*profiler, ProfilePhase::Decode));
    }

    std::cout << "PASSED " << c.name << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: qwen3_profile_tests MODEL\n";
        return 2;
    }
    try {
        for (const Case& c : {
                 Case{"two prompt chunks, greedy", 130, 4, 0.0f},
                 Case{"one-token prompt, sampled", 1, 3, 0.8f},
                 Case{"one generated token", 5, 1, 0.0f},
             }) {
            Check(argv[1], c);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
