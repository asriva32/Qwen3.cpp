#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "backend.h"
#include "cpu_backend.h"
#include "model.h"
#include "cpu_kernels.h"
#include "block.h"
#include "sampler.h"
#include "tokenizer.h"

namespace {

std::vector<std::bfloat16_t> MakeValues(size_t count, float scale) {
    std::vector<std::bfloat16_t> values(count);
    for (size_t i = 0; i < count; ++i) {
        const auto centered = static_cast<int>(i % 7) - 3;
        values[i] = static_cast<std::bfloat16_t>(scale * centered);
    }
    return values;
}

static_assert(!std::is_copy_constructible_v<Block>);
static_assert(!std::is_copy_assignable_v<Block>);
static_assert(std::is_nothrow_move_constructible_v<Block>);
static_assert(std::is_nothrow_move_assignable_v<Block>);
static_assert(!std::is_copy_constructible_v<State>);
static_assert(!std::is_copy_assignable_v<State>);
static_assert(std::is_nothrow_move_constructible_v<State>);
static_assert(std::is_nothrow_move_assignable_v<State>);

void TestBatchedMatmulMatchesSequentialMatmul() {
    constexpr int batch_size = 3;
    constexpr int n = 5;
    constexpr int m = 4;

    const std::array<float, batch_size * m> input{
        0.2f, -0.3f, 0.5f, 0.7f,
        -0.4f, 0.1f, 0.8f, -0.2f,
        0.3f, -0.8f, 0.6f, -0.1f,
    };
    const auto weights = MakeValues(n * m, 0.07f);
    std::array<float, batch_size * n> batched{};
    std::array<float, batch_size * n> sequential{};

    matmul_cpu(
        batched.data(), input.data(), weights.data(), n, m, batch_size
    );
    for (int batch = 0; batch < batch_size; ++batch) {
        matmul_cpu(
            sequential.data() + batch * n,
            input.data() + batch * m,
            weights.data(),
            n,
            m
        );
    }

    for (size_t i = 0; i < batched.size(); ++i) {
        if (std::abs(batched[i] - sequential[i]) > 1e-5f) {
            throw std::runtime_error(
                "batched matmul differs from sequential matmul at element " +
                std::to_string(i)
            );
        }
    }
}

void TestRopeUsesAdjacentPairs() {
    std::array<float, 12> values{
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f,
    };

    rope_cpu(values.data(), values.size(), 6, 1, 1.0f, 4);

    const auto cosine = std::cos(1.0f);
    const auto sine = std::sin(1.0f);
    const std::array<float, 12> expected{
        1.0f * cosine - 2.0f * sine, 2.0f * cosine + 1.0f * sine,
        3.0f * cosine - 4.0f * sine, 4.0f * cosine + 3.0f * sine,
        5.0f, 6.0f,
        7.0f * cosine - 8.0f * sine, 8.0f * cosine + 7.0f * sine,
        9.0f * cosine - 10.0f * sine, 10.0f * cosine + 9.0f * sine,
        11.0f, 12.0f,
    };
    for (size_t i = 0; i < values.size(); ++i) {
        if (std::abs(values[i] - expected[i]) > 1e-5f) {
            throw std::runtime_error(
                "RoPE did not rotate adjacent pairs at element " +
                std::to_string(i)
            );
        }
    }
}

void TestBlockMoveTransfersCacheOwnership() {
    const std::string config_json =
        R"({"act_type":"silu","arch":"Qwen3ForCausalLM","attention_bias":false,"bos_token_id":1,"dim":4,"dtype":"bf16","eos_token_id":2,"head_dim":2,"hidden_dim":6,"max_seq_len":8,"n_heads":2,"n_kv_heads":1,"n_layers":1,"norm_eps":0.000001,"qk_norm":true,"rope_theta":10000.0,"rotary_dim":2,"tie_word_embeddings":true,"vocab_size":16})";
    Config config(config_json);
    CpuBackend backend;
    Block source(&config, backend);
    Block moved(std::move(source));
    Block assigned(&config, backend);
    assigned = std::move(moved);
    if (assigned.GetConfig() != &config) {
        throw std::runtime_error("Block move assignment lost its config");
    }
}

void TestStateMoveTransfersBufferOwnership() {
    const std::string config_json =
        R"({"act_type":"silu","arch":"Qwen3ForCausalLM","attention_bias":false,"bos_token_id":1,"dim":4,"dtype":"bf16","eos_token_id":2,"head_dim":2,"hidden_dim":6,"max_seq_len":8,"n_heads":2,"n_kv_heads":1,"n_layers":1,"norm_eps":0.000001,"qk_norm":true,"rope_theta":10000.0,"rotary_dim":2,"tie_word_embeddings":true,"vocab_size":16})";
    Config config(config_json);
    CpuBackend backend;
    State source(&config, backend);
    auto* const source_buffer = source.lin1.Data();

    State moved(std::move(source));
    if (moved.lin1.Data() != source_buffer || source.lin1.Data() != nullptr) {
        throw std::runtime_error("State move construction did not transfer ownership");
    }

    State assigned(&config, backend);
    assigned = std::move(moved);
    if (assigned.lin1.Data() != source_buffer || moved.lin1.Data() != nullptr) {
        throw std::runtime_error("State move assignment did not transfer ownership");
    }
}

int buffer_frees = 0;

void CountFree(void* data) {
    ++buffer_frees;
    delete static_cast<int*>(data);
}

void ExpectFrees(int expected, const std::string& when) {
    if (buffer_frees != expected) {
        throw std::runtime_error(
            "Buffer freed " + std::to_string(buffer_frees) + " times " + when +
            ", expected " + std::to_string(expected)
        );
    }
}

void TestBufferFreesOnce() {
    {
        Buffer first(new int(1), sizeof(int), CountFree);
        Buffer moved(std::move(first));
        if (first.Data() != nullptr || first.Size() != 0 || moved.Size() != sizeof(int)) {
            throw std::runtime_error("Buffer move construction did not transfer ownership");
        }
        ExpectFrees(0, "after move construction");

        Buffer assigned(new int(2), sizeof(int), CountFree);
        assigned = std::move(moved);
        ExpectFrees(1, "after move assignment");
        if (moved.Data() != nullptr || *assigned.Get<int>() != 1) {
            throw std::runtime_error("Buffer move assignment did not transfer ownership");
        }

        Buffer last;
        last = std::move(assigned);
        ExpectFrees(1, "after moving into an empty Buffer");
    }
    ExpectFrees(2, "after destruction");

    Buffer outlives_backend;
    {
        const auto backend = CreateBackend(Device::CPU);
        outlives_backend = backend->Allocate(64);
    }
    outlives_backend.Get<char>()[63] = 1;
}

void TestGpuUnavailableInCpuOnlyBuild() {
#if !QWEN3_HAS_CUDA
    try {
        (void)CreateBackend(Device::GPU);
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()) != "GPU inference is unavailable in this CPU-only build") {
            throw std::runtime_error(std::string("wrong GPU error: ") + error.what());
        }
        return;
    }
    throw std::runtime_error("CPU-only build created a GPU backend");
#endif
}

void TestDecodeRunsPreparedOperations() {
    CpuBackend backend;
    try {
        backend.RunDecode();
        throw std::runtime_error("RunDecode ran before PrepareDecode");
    } catch (const std::logic_error&) {
    }
    int runs = 0;
    backend.PrepareDecode([&] { ++runs; });
    if (runs != 0) {
        throw std::runtime_error("PrepareDecode ran the CPU decode operations");
    }
    backend.RunDecode();
    backend.RunDecode();
    if (runs != 2) {
        throw std::runtime_error("RunDecode did not run the prepared operations once per call");
    }
}

void TestDecodeRateCountsStepsBetweenTokens() {
    GenerationStats stats;
    stats.generated_tokens = 1;
    stats.decode_seconds = 1.0;
    if (stats.DecodeTokensPerSecond() != 0.0) {
        throw std::runtime_error("One token has no decode rate");
    }
    stats.generated_tokens = 5;
    stats.first_to_last_token_seconds = 0.5;
    if (stats.DecodeTokensPerSecond() != 8.0) {
        throw std::runtime_error("Decode rate is not (n - 1) / (t_last - t_first)");
    }
}

void TestConfigParsing() {
    const std::string metadata =
        R"({"act_type":"silu","arch":"Qwen3ForCausalLM","attention_bias":false,"bos_token_id":1,"dim":16,"dtype":"bf16","eos_token_id":2,"head_dim":8,"hidden_dim":32,"max_seq_len":128,"n_heads":2,"n_kv_heads":1,"n_layers":1,"norm_eps":0.000001,"qk_norm":true,"rope_theta":1000000.0,"rotary_dim":8,"tie_word_embeddings":true,"vocab_size":32})";
    const Config config(metadata);
    if (config.arch != "Qwen3ForCausalLM" || config.dim != 16 ||
        config.n_layers != 1 || config.max_seq_len != 128) {
        throw std::runtime_error("model config was parsed incorrectly");
    }
}

void TestGreedySampler() {
    const std::array logits{-2.0f, 4.0f, 1.0f};
    if (Sampler::Greedy(logits) != 1) {
        throw std::runtime_error("greedy sampler selected the wrong token");
    }
}

void TestTemperatureSampler() {
    const std::array logits{0.0f, 1.0f, 2.0f};
    Sampler first(0.6f, 12345);
    Sampler second(0.6f, 12345);
    bool sampled_non_argmax = false;
    for (int i = 0; i < 32; ++i) {
        const auto first_token = first.Sample(logits);
        if (first_token != second.Sample(logits)) {
            throw std::runtime_error("seeded sampling is not reproducible");
        }
        sampled_non_argmax |= first_token != 2;
    }
    if (!sampled_non_argmax) {
        throw std::runtime_error("temperature sampler never explored another token");
    }

    Sampler greedy(0.0f, 12345);
    if (greedy.Sample(logits) != 2) {
        throw std::runtime_error("zero-temperature sampling is not greedy");
    }
}

// "\u0120" is the space byte in the GPT-2 byte alphabet.
constexpr std::string_view kTinyTokenizerJson = R"({
  "version": "1.0",
  "added_tokens": [{"id": 6, "content": "<|special|>", "single_word": false,
                    "lstrip": false, "rstrip": false, "normalized": false,
                    "special": true}],
  "normalizer": null,
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                    "trim_offsets": false, "use_regex": true},
  "post_processor": null,
  "decoder": {"type": "ByteLevel", "add_prefix_space": false,
              "trim_offsets": false, "use_regex": true},
  "model": {"type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": {"a": 0, "b": 1, "c": 2, "bc": 3, "abc": 4, "\u0120": 5},
            "merges": [["b", "c"], ["a", "bc"]]}
})";

const std::vector<std::string> kTinyVocabulary{"a", "b", "c", "bc", "abc", " ", "<|special|>"};

void TestTokenizer() {
    const Tokenizer tokenizer(kTinyVocabulary, kTinyTokenizerJson);
    const auto encoded = tokenizer.Encode("abc a<|special|>");
    const std::vector<std::int32_t> expected{4, 5, 0, 6};
    if (encoded != expected) {
        throw std::runtime_error("tokenizer did not apply ranked BPE merges");
    }
    if (tokenizer.Decode(encoded) != "abc a<|special|>") {
        throw std::runtime_error("tokenizer round trip failed");
    }
    if (!tokenizer.Encode("").empty()) {
        throw std::runtime_error("empty text did not encode to no tokens");
    }
    if (FormatChatPrompt("Hello") !=
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n") {
        throw std::runtime_error("chat prompt formatting failed");
    }
}

void TestTokenizerIgnoresTruncationAndPadding() {
    const std::string json(kTinyTokenizerJson);
    const auto with = [&](std::string_view settings) {
        const std::string version = R"("version": "1.0",)";
        auto patched = json;
        patched.insert(patched.find(version) + version.size(), settings);
        return patched;
    };
    const std::string text = "abc a<|special|> abc abc";
    const auto expected = Tokenizer(kTinyVocabulary, json).Encode(text);
    if (expected.size() != 8) {
        throw std::runtime_error("unexpected token count for the truncation test");
    }

    const Tokenizer truncating(kTinyVocabulary, with(R"(
  "truncation": {"direction": "Right", "max_length": 3, "strategy": "LongestFirst",
                 "stride": 0},)"));
    if (truncating.Encode(text) != expected) {
        throw std::runtime_error("tokenizer.json truncation shortened the prompt");
    }

    const Tokenizer padding(kTinyVocabulary, with(R"(
  "padding": {"strategy": {"Fixed": 16}, "direction": "Right",
              "pad_to_multiple_of": null, "pad_id": 6, "pad_type_id": 0,
              "pad_token": "<|special|>"},)"));
    if (padding.Encode(text) != expected) {
        throw std::runtime_error("tokenizer.json padding added pad tokens to the prompt");
    }
}

void TestTokenizerErrors() {
    const std::string bad_json[] = {"", "{", "not json", "{}", "[1, 2]",
                                    R"({"model": {"type": "BPE"}})", "{\"\xff\": 1}"};
    for (const auto& json : bad_json) {
        try {
            const Tokenizer tokenizer(kTinyVocabulary, json);
            throw std::logic_error("malformed tokenizer JSON was accepted: " + json);
        } catch (const std::runtime_error&) {
        }
    }

    const Tokenizer tokenizer(kTinyVocabulary, kTinyTokenizerJson);
    for (const std::string text :
         {std::string("\xff"), std::string("a\xc3"), std::string("\xed\xa0\x80"),
          std::string("a\0\xfe", 3)}) {
        try {
            (void)tokenizer.Encode(text);
            throw std::logic_error("invalid UTF-8 was accepted");
        } catch (const std::runtime_error&) {
        }
    }
}

}  // namespace

int main() {
    try {
        TestConfigParsing();
        TestBatchedMatmulMatchesSequentialMatmul();
        TestRopeUsesAdjacentPairs();
        TestBufferFreesOnce();
        TestGpuUnavailableInCpuOnlyBuild();
        TestDecodeRunsPreparedOperations();
        TestDecodeRateCountsStepsBetweenTokens();
        TestBlockMoveTransfersCacheOwnership();
        TestStateMoveTransfersBufferOwnership();
        TestGreedySampler();
        TestTemperatureSampler();
        TestTokenizer();
        TestTokenizerErrors();
        TestTokenizerIgnoresTruncationAndPadding();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
