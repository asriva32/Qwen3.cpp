// Model-level parity test: greedy generation on a tiny committed model, comparing
// the full logit vector after prefill and after every decode step.
//
// Usage: qwen3_parity_tests (cpu|cuda) FIXTURE_DIR
//        qwen3_parity_tests record-wraparound FIXTURE_DIR
//
// reference_logits.txt comes from Hugging Face Transformers.
// wraparound_cpu_logits.txt is a CHARACTERIZATION of this engine's own CPU
// output past the context length, where Transformers has no equivalent. It pins
// current behavior (CPU against itself, CUDA against CPU). It does not show that
// the behavior is correct.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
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

void RecordWraparound(const std::string& fixture) {
    // Context of 16, prompt of 12, 20 generated tokens: the last 15 forward
    // passes are past the context length.
    Case c;
    c.name = "wraparound_characterization";
    c.context_length = 16;
    for (int i = 0; i < 12; ++i) c.prompt.push_back((i * 37 + 11) % 97);
    c.steps.resize(20);
    const auto steps = Run(fixture, c, Device::CPU);

    std::ofstream out(fixture + "/wraparound_cpu_logits.txt");
    out << "case " << c.name << ' ' << c.context_length << ' ' << c.prompt.size()
        << ' ' << steps.size() << ' ' << steps.front().logits.size() << '\n';
    for (std::size_t i = 0; i < c.prompt.size(); ++i) {
        out << (i ? " " : "") << c.prompt[i];
    }
    out << '\n' << std::setprecision(9);
    for (const auto& step : steps) {
        out << step.token;
        for (const float value : step.logits) out << ' ' << value;
        out << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: qwen3_parity_tests (cpu|cuda|record-wraparound) DIR\n";
        return 2;
    }
    const std::string mode = argv[1];
    const std::string fixture = argv[2];
    try {
        if (mode == "record-wraparound") {
            RecordWraparound(fixture);
            return 0;
        }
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

        auto cases = ReadCases(fixture + "/reference_logits.txt");
        for (auto& c : ReadCases(fixture + "/wraparound_cpu_logits.txt")) {
            cases.push_back(std::move(c));
        }
        bool passed = true;
        for (const auto& c : cases) {
            passed &= Check(c, Run(fixture, c, device));
        }
        std::cout << (passed ? "PASSED " : "FAILED ") << mode << " parity\n";
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
