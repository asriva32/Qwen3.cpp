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

#include "model.h"
#include "layers.h"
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
    Block source(&config, Device::CPU);
    source.ResetCache();

    Block moved(std::move(source));
    moved.ResetCache();

    Block assigned(&config, Device::CPU);
    assigned = std::move(moved);
    assigned.ResetCache();
}

void TestStateMoveTransfersBufferOwnership() {
    const std::string config_json =
        R"({"act_type":"silu","arch":"Qwen3ForCausalLM","attention_bias":false,"bos_token_id":1,"dim":4,"dtype":"bf16","eos_token_id":2,"head_dim":2,"hidden_dim":6,"max_seq_len":8,"n_heads":2,"n_kv_heads":1,"n_layers":1,"norm_eps":0.000001,"qk_norm":true,"rope_theta":10000.0,"rotary_dim":2,"tie_word_embeddings":true,"vocab_size":16})";
    Config config(config_json);
    State source(&config, Device::CPU);
    auto* const source_buffer = source.lin1;

    State moved(std::move(source));
    if (moved.lin1 != source_buffer || source.lin1 != nullptr) {
        throw std::runtime_error("State move construction did not transfer ownership");
    }

    State assigned(&config, Device::CPU);
    assigned = std::move(moved);
    if (assigned.lin1 != source_buffer || moved.lin1 != nullptr) {
        throw std::runtime_error("State move assignment did not transfer ownership");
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

// Byte-level BPE in tokenizer.json form: vocabulary keys use the GPT-2 byte
// alphabet ("\u0120" is the space byte).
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

// Truncation and padding saved in a tokenizer.json must not change the
// prompt: Encode returns exactly the IDs of the same tokenizer without them.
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

// Bad input reaches the Rust library; it must come back as a C++ exception
// rather than abort the process.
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
