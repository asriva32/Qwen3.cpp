// The CPU path must reject token IDs outside the vocabulary and context lengths
// outside [1, model maximum].
//
// Usage: qwen3_validation_tests MODEL (the tiny parity model)
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"

namespace {

// Properties of tests/parity/tiny.qwen3model.
constexpr int kVocabSize = 97;
constexpr int kModelMaxContext = 4096;

int failures = 0;

// Runs body and records a failure unless it throws std::out_of_range with a
// message containing expected.
template <typename Body>
void ExpectOutOfRange(const std::string& name, const std::string& expected, Body body) {
    std::cout << name << ": " << std::flush;
    try {
        body();
        std::cout << "FAIL, accepted\n";
    } catch (const std::out_of_range& error) {
        if (std::string(error.what()).find(expected) != std::string::npos) {
            std::cout << "ok\n";
            return;
        }
        std::cout << "FAIL, wrong message: " << error.what() << '\n';
    } catch (const std::exception& error) {
        std::cout << "FAIL, wrong exception: " << error.what() << '\n';
    }
    ++failures;
}

void Generate(const std::string& path, const std::vector<std::int32_t>& prompt) {
    Model model(path, 256);
    model.Generate(prompt, 1, /*stop_on_eos=*/false, /*temperature=*/0.0f);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: qwen3_validation_tests MODEL\n";
        return 2;
    }
    const std::string path = argv[1];
    try {
        for (const int length : {0, -1, kModelMaxContext + 1}) {
            ExpectOutOfRange(
                "context length " + std::to_string(length), "Context length",
                [&] { Model model(path, length); });
        }
        // Valid limits, including the constructor's and CLI's default of 512.
        Model smallest(path, 1);
        Model usual(path);
        Model largest(path, kModelMaxContext);
        if (usual.GetConfig()->vocab_size != kVocabSize ||
            usual.GetConfig()->max_seq_len != 512) {
            std::cerr << "FAIL: unexpected test model config\n";
            return 1;
        }
        Generate(path, {0, kVocabSize - 1});

        const std::string message = "is outside the vocabulary of 97 tokens";
        for (const std::int32_t token : {-1, kVocabSize, 2000000000}) {
            ExpectOutOfRange(
                "token " + std::to_string(token), message,
                [&] { Generate(path, {5, token}); });
        }
        // In the second prefill chunk.
        std::vector<std::int32_t> prompt(130, 5);
        prompt.back() = kVocabSize;
        ExpectOutOfRange("bad token at position 129", message,
                         [&] { Generate(path, prompt); });
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
