#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"

#if QWEN3_HAS_CUDA
int CudaDeviceCount();
bool CudaTensorCores();
#endif

namespace {

constexpr int kSkipped = 77;
constexpr float kTolerance = 1e-4f;
constexpr int kContextLength = 256;

bool Compare(const std::string& name, const std::vector<float>& expected,
             const std::vector<float>& actual) {
    float worst = 0.0f;
    bool close = expected.size() == actual.size();
    for (std::size_t i = 0; close && i < expected.size(); ++i) {
        const float error = std::fabs(actual[i] - expected[i]);
        if (!(error <= kTolerance)) close = false;
        worst = std::max(worst, error);
    }
    std::cout << (close ? "ok   " : "FAIL ") << name << ": max error " << worst << '\n';
    return close;
}

std::string Name(Device device) { return device == Device::CPU ? "CPU" : "GPU"; }

// With tensor cores a GPU prompt rounds matmul inputs to BF16 and decode does not,
// so decode is checked against the CPU's f32 prompt.
bool CheckDecodeMatchesPrefill(const std::string& path, Device device, Device prompt_device) {
    Model model(path, kContextLength, device);
    std::optional<Model> separate;
    Model& prompter =
        prompt_device == device ? model : separate.emplace(path, kContextLength, prompt_device);
    const std::vector<int> steps{1, 2, 7, 127, 128, 129, 200};
    const std::int32_t first = 11;

    std::vector<std::int32_t> generated;
    std::vector<std::vector<float>> decode_logits;
    model.Generate({first}, static_cast<std::size_t>(steps.back()) + 1,
                   /*stop_on_eos=*/false, /*temperature=*/0.0f, /*seed=*/1,
                   [&](std::int32_t token) {
                       generated.push_back(token);
                       decode_logits.push_back(model.CopyLogits());
                   });

    bool passed = true;
    for (const int k : steps) {
        std::vector<std::int32_t> prompt{first};
        prompt.insert(prompt.end(), generated.begin(), generated.begin() + k);
        std::vector<float> prefill_logits;
        prompter.Generate(prompt, 1, /*stop_on_eos=*/false, /*temperature=*/0.0f, /*seed=*/1,
                          [&](std::int32_t) { prefill_logits = prompter.CopyLogits(); });
        passed &= Compare("step " + std::to_string(k) + " vs " + Name(prompt_device) +
                              " prompt of " + std::to_string(prompt.size()),
                          decode_logits[k], prefill_logits);
    }
    return passed;
}

bool CheckSampledDecodeMatchesPrefill(const std::string& path, Device device,
                                      Device prompt_device) {
    Model model(path, kContextLength, device);
    std::optional<Model> separate;
    Model& prompter =
        prompt_device == device ? model : separate.emplace(path, kContextLength, prompt_device);
    const std::vector<int> steps{1, 2, 7, 40};
    const std::int32_t first = 11;

    std::vector<std::int32_t> sampled;
    std::vector<std::vector<float>> decode_logits;
    model.Generate({first}, static_cast<std::size_t>(steps.back()) + 1,
                   /*stop_on_eos=*/false, /*temperature=*/1.5f, /*seed=*/7,
                   [&](std::int32_t token) {
                       sampled.push_back(token);
                       decode_logits.push_back(model.CopyLogits());
                   });

    bool passed = true;
    for (const int k : steps) {
        std::vector<std::int32_t> prompt{first};
        prompt.insert(prompt.end(), sampled.begin(), sampled.begin() + k);
        std::vector<float> prefill_logits;
        prompter.Generate(prompt, 1, /*stop_on_eos=*/false, /*temperature=*/0.0f, /*seed=*/1,
                          [&](std::int32_t) { prefill_logits = prompter.CopyLogits(); });
        passed &= Compare("sampled step " + std::to_string(k) + " vs " + Name(prompt_device) +
                              " prompt of " + std::to_string(prompt.size()),
                          decode_logits[k], prefill_logits);
    }
    return passed;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: qwen3_decode_tests (cpu|cuda) MODEL\n";
        return 2;
    }
    const std::string mode = argv[1];
    try {
        if (mode != "cpu" && mode != "cuda") {
            throw std::invalid_argument("Unknown mode: " + mode);
        }
        Device device = Device::CPU;
        Device prompt_device = Device::CPU;
        if (mode == "cuda") {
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
            device = Device::GPU;
            prompt_device = Device::GPU;
#if QWEN3_HAS_CUDA
            if (CudaTensorCores()) prompt_device = Device::CPU;
#endif
        }
        const bool greedy = CheckDecodeMatchesPrefill(argv[2], device, prompt_device);
        const bool passed =
            CheckSampledDecodeMatchesPrefill(argv[2], device, prompt_device) && greedy;
        std::cout << (passed ? "PASSED " : "FAILED ") << mode << " decode\n";
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
