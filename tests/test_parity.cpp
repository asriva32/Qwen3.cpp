// Usage: qwen3_parity_tests (cpu|cuda) FIXTURE_DIR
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
bool CudaTensorCores();
#endif

namespace {

constexpr int kSkipped = 77;

// Per logit (magnitudes up to about 3). The reference rounds K/V to BF16 like
// the engine, so only f32 summation order and libm differ: measured at most
// 2.9e-6 (CPU) and 1.9e-6 (CUDA), over 30x below this and about 140x below the
// 0.014 from caching in the wrong precision. See tests/parity/README.md.
constexpr float kTolerance = 1e-4f;
// With tensor cores, prompt chunks round matmul inputs to BF16, and an input near a rounding
// midpoint can round the other way on the GPU; the fixture's noise model moves the chosen
// prompts by up to 3.9e-4.
constexpr float kBf16Tolerance = 5e-4f;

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

bool Check(const Case& c, const std::vector<Step>& actual, float tolerance) {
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
            if (!(error <= tolerance) && failure.empty()) {
                failure = "first at step " + std::to_string(i) + " logit " +
                    std::to_string(v) + ": expected " +
                    std::to_string(expected.logits[v]) + ", got " +
                    std::to_string(actual[i].logits[v]);
            }
            worst = std::max(worst, error);
        }
        if (actual[i].token != expected.token) {
            if (failure.empty()) {
                failure = "wrong token at step " + std::to_string(i);
            }
            break;
        }
    }
    std::cout << (failure.empty() ? "ok   " : "FAIL ") << c.name
              << ": max logit error " << worst << " (tolerance " << tolerance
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

// A prompt of P tokens in a context of C fits C - P + 1 generated tokens: the
// last sampled token needs no forward pass.
bool CheckContextLimit(const std::string& fixture, int context_length,
                       int prompt_length, Device device) {
    const std::string name = "context_" + std::to_string(context_length) +
        "_prompt_" + std::to_string(prompt_length);
    const auto fit = static_cast<std::size_t>(context_length - prompt_length + 1);

    Case roomy;
    roomy.name = name + "_exact_fit";
    roomy.context_length = std::max(256, 2 * context_length);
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
    if (!Check(exact, actual, kTolerance)) return false;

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
        bool tensor_cores = false;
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
#if QWEN3_HAS_CUDA
            tensor_cores = CudaTensorCores();
#endif
        }

        const auto cases = ReadCases(
            fixture + (tensor_cores ? "/reference_logits_bf16.txt" : "/reference_logits.txt"));
        bool passed = true;
        for (const auto& c : cases) {
            const float tolerance =
                tensor_cores && c.prompt.size() > 1 ? kBf16Tolerance : kTolerance;
            passed &= Check(c, Run(fixture, c, device), tolerance);
        }
        // Decode only, a prompt that fills the context, two prefill chunks.
        for (const auto [context_length, prompt_length] :
             {std::pair{16, 12}, std::pair{16, 16}, std::pair{130, 129}, std::pair{536, 530}}) {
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
