// Model-level parity test: greedy generation on a tiny committed model, comparing
// the full logit vector after prefill and after every decode step.
//
// Usage: qwen3_parity_tests (cpu|cuda) FIXTURE_DIR
//
// reference_logits.txt comes from Hugging Face Transformers. The same binary
// also checks that generation stops with an error at the context length.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "model.h"

#if QWEN3_HAS_CUDA
int CudaDeviceCount();
#endif

namespace {

constexpr int kSkipped = 77;

// Largest allowed |actual - expected| for any single logit (logits here reach a
// magnitude of about 3). The reference already rounds K/V to BF16 like the
// engine, so what remains is f32 summation order and libm differences, measured
// at about 3e-6 on CPU. The margin up to 1e-3 is for CUDA, where reductions run
// in a different order and can round a cached BF16 value the other way. It is
// still about 10x below the error from caching in the wrong precision. See
// tests/parity/README.md.
constexpr float kTolerance = 1e-3f;

struct Step {
    std::int32_t token = 0;
    std::vector<float> logits;
};

struct Case {
    std::string name;
    int context_length = 0;
    std::vector<std::int32_t> prompt;
    std::vector<Step> steps;
};

std::vector<Case> ReadCases(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open " + path);
    }
    std::vector<Case> cases;
    std::string keyword;
    while (in >> keyword) {
        if (keyword != "case") {
            throw std::runtime_error("Malformed golden file: " + path);
        }
        Case c;
        std::size_t prompt_size = 0;
        std::size_t step_count = 0;
        std::size_t vocab_size = 0;
        in >> c.name >> c.context_length >> prompt_size >> step_count >> vocab_size;
        c.prompt.resize(prompt_size);
        for (auto& token : c.prompt) in >> token;
        c.steps.resize(step_count);
        for (auto& step : c.steps) {
            in >> step.token;
            step.logits.resize(vocab_size);
            for (auto& value : step.logits) in >> value;
        }
        if (!in || prompt_size == 0 || step_count == 0 || vocab_size == 0) {
            throw std::runtime_error("Truncated golden file: " + path);
        }
        cases.push_back(std::move(c));
    }
    if (cases.empty()) {
        throw std::runtime_error("No cases in " + path);
    }
    return cases;
}

std::vector<Step> Run(const std::string& fixture, const Case& c, Device device) {
    Model model(fixture + "/tiny.qwen3model", c.context_length, device);
    std::vector<Step> steps;
    model.Generate(
        c.prompt, c.steps.size(), /*stop_on_eos=*/false, /*temperature=*/0.0f,
        /*seed=*/1,
        [&](std::int32_t token) {
            steps.push_back({token, model.CopyLogits()});
        });
    return steps;
}

bool Check(const Case& c, const std::vector<Step>& actual) {
    if (actual.size() != c.steps.size()) {
        std::cout << "FAIL " << c.name << ": expected " << c.steps.size()
                  << " steps, got " << actual.size() << '\n';
        return false;
    }
    float worst = 0.0f;
    std::string failure;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto& expected = c.steps[i];
        if (actual[i].logits.size() != expected.logits.size()) {
            std::cout << "FAIL " << c.name << ": vocabulary size mismatch\n";
            return false;
        }
        for (std::size_t v = 0; v < expected.logits.size(); ++v) {
            const float error = std::abs(actual[i].logits[v] - expected.logits[v]);
            // Written so that a NaN fails.
            if (!(error <= kTolerance) && failure.empty()) {
                failure = "first at step " + std::to_string(i) + " logit " +
                    std::to_string(v) + ": expected " +
                    std::to_string(expected.logits[v]) + ", got " +
                    std::to_string(actual[i].logits[v]);
            }
            worst = std::max(worst, error);
        }
        if (actual[i].token != expected.token) {
            // Later steps would follow a different sequence.
            if (failure.empty()) {
                failure = "wrong token at step " + std::to_string(i);
            }
            break;
        }
    }
    std::cout << (failure.empty() ? "ok   " : "FAIL ") << c.name
              << ": max logit error " << worst << " (tolerance " << kTolerance
              << ")";
    if (!failure.empty()) std::cout << ", " << failure;
    std::cout << '\n';
    return failure.empty();
}

std::vector<std::int32_t> OverflowPrompt(int length) {
    std::vector<std::int32_t> prompt;
    for (int i = 0; i < length; ++i) prompt.push_back((i * 37 + 11) % 97);
    return prompt;
}

// A prompt of P tokens in a context of C leaves room for C - P forward passes,
// so C - P + 1 tokens: the last sampled token needs none. That exact fit must
// succeed and match a run with room to spare; one token more must fail with
// std::out_of_range after the first C - P + 1 tokens.
bool CheckContextLimit(const std::string& fixture, int context_length,
                       int prompt_length, Device device) {
    const std::string name = "context_" + std::to_string(context_length) +
        "_prompt_" + std::to_string(prompt_length);
    const auto fit = static_cast<std::size_t>(context_length - prompt_length + 1);

    Case roomy;
    roomy.name = name + "_exact_fit";
    roomy.context_length = 256;
    roomy.prompt = OverflowPrompt(prompt_length);
    roomy.steps.resize(fit);
    roomy.steps = Run(fixture, roomy, device);

    Case exact = roomy;
    exact.context_length = context_length;
    std::vector<Step> actual;
    try {
        actual = Run(fixture, exact, device);
    } catch (const std::exception& error) {
        std::cout << "FAIL " << exact.name << ": " << error.what() << '\n';
        return false;
    }
    if (!Check(exact, actual)) return false;

    const std::string past = name + "_one_past";
    Model model(fixture + "/tiny.qwen3model", context_length, device);
    std::size_t generated = 0;
    try {
        model.Generate(exact.prompt, fit + 1, /*stop_on_eos=*/false,
                       /*temperature=*/0.0f, /*seed=*/1,
                       [&](std::int32_t) { ++generated; });
        std::cout << "FAIL " << past << ": generated " << generated
                  << " tokens without an error\n";
        return false;
    } catch (const std::out_of_range& error) {
        const std::string message = error.what();
        const std::string expected =
            "context length of " + std::to_string(context_length) + " tokens";
        if (message.find(expected) == std::string::npos ||
            message.find("--context-length") == std::string::npos) {
            std::cout << "FAIL " << past << ": wrong message: " << message << '\n';
            return false;
        }
        if (generated != fit) {
            std::cout << "FAIL " << past << ": error after " << generated
                      << " tokens, expected " << fit << '\n';
            return false;
        }
        std::cout << "ok   " << past << ": " << message << '\n';
        return true;
    }
}

// A prompt longer than the context fails up front, before any token, with a
// message naming both lengths and --context-length.
bool CheckPromptTooLong(const std::string& fixture, int context_length, Device device) {
    const std::string name = "context_" + std::to_string(context_length) + "_prompt_" +
        std::to_string(context_length + 1) + "_too_long";
    Model model(fixture + "/tiny.qwen3model", context_length, device);
    std::size_t generated = 0;
    try {
        model.Generate(OverflowPrompt(context_length + 1), 1, /*stop_on_eos=*/false,
                       /*temperature=*/0.0f, /*seed=*/1,
                       [&](std::int32_t) { ++generated; });
        std::cout << "FAIL " << name << ": no error\n";
        return false;
    } catch (const std::out_of_range& error) {
        const std::string message = error.what();
        const std::string expected = "Prompt of " + std::to_string(context_length + 1) +
            " tokens exceeds the context length of " + std::to_string(context_length) +
            " tokens; use a larger --context-length";
        if (message != expected || generated != 0) {
            std::cout << "FAIL " << name << ": " << message << " (after " << generated
                      << " tokens)\n";
            return false;
        }
        std::cout << "ok   " << name << ": " << message << '\n';
        return true;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: qwen3_parity_tests (cpu|cuda) DIR\n";
        return 2;
    }
    const std::string mode = argv[1];
    const std::string fixture = argv[2];
    try {
        if (mode != "cpu" && mode != "cuda") {
            throw std::invalid_argument("Unknown mode: " + mode);
        }
        Device device = Device::CPU;
        if (mode == "cuda") {
            std::string reason;
#if QWEN3_HAS_CUDA
            if (CudaDeviceCount() == 0) reason = "no CUDA device found";
#else
            reason = "this build has no CUDA backend";
#endif
            if (!reason.empty()) {
                // Set QWEN3_REQUIRE_CUDA=1 on a GPU machine to forbid skipping.
                const char* require = std::getenv("QWEN3_REQUIRE_CUDA");
                const bool required = require && std::string(require) == "1";
                std::cout << (required ? "FAIL: " : "SKIPPED: ") << reason << '\n';
                return required ? 1 : kSkipped;
            }
            device = Device::GPU;
        }

        const auto cases = ReadCases(fixture + "/reference_logits.txt");
        bool passed = true;
        for (const auto& c : cases) {
            passed &= Check(c, Run(fixture, c, device));
        }
        // Context and prompt lengths: decode only, a prompt that fills the
        // context, and a prompt in two prefill chunks.
        for (const auto [context_length, prompt_length] :
             {std::pair{16, 12}, std::pair{16, 16}, std::pair{130, 129}}) {
            passed &= CheckContextLimit(fixture, context_length, prompt_length, device);
        }
        passed &= CheckPromptTooLong(fixture, 16, device);
        std::cout << (passed ? "PASSED " : "FAILED ") << mode << " parity\n";
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
