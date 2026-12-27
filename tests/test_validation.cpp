// Usage: qwen3_validation_tests tests/parity/tiny.qwen3model
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"

namespace {

constexpr int kVocabSize = 97;
constexpr int kModelMaxContext = 4096;

int failures = 0;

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
#if !QWEN3_HAS_CUDA
        std::cout << "GPU in a CPU-only build: ";
        try {
            Model gpu(path, 256, Device::GPU);
            std::cout << "FAIL, accepted\n";
            ++failures;
        } catch (const std::runtime_error& error) {
            const std::string expected = "GPU inference is unavailable in this CPU-only build";
            const bool matches = error.what() == expected;
            std::cout << (matches ? "ok" : "FAIL, wrong message: " + std::string(error.what()))
                      << '\n';
            failures += matches ? 0 : 1;
        }
#endif
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
