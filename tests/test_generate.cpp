#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <functional>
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
constexpr int kContextLength = 64;

struct Run {
    std::vector<std::int32_t> tokens;
    std::vector<std::vector<float>> logits;
    bool stopped_on_eos = false;
    bool context_error = false;
};

struct Request {
    std::vector<std::int32_t> prompt;
    std::size_t count = 12;
    bool stop_on_eos = false;
    float temperature = 0.0f;
    std::size_t throw_at = SIZE_MAX;
};

std::vector<std::int32_t> Prompt(std::size_t count, int offset) {
    std::vector<std::int32_t> prompt(count);
    for (std::size_t i = 0; i < count; ++i) {
        prompt[i] = static_cast<std::int32_t>(2 + (i * 7 + static_cast<std::size_t>(offset)) % 90);
    }
    return prompt;
}

struct CallbackError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

Run Generate(Model& model, const Request& request) {
    Run run;
    try {
        const auto result = model.Generate(
            request.prompt, request.count, request.stop_on_eos, request.temperature, 7,
            [&](std::int32_t token) {
                run.tokens.push_back(token);
                run.logits.push_back(model.CopyLogits());
                if (run.tokens.size() == request.throw_at) {
                    throw CallbackError("stop from on_token");
                }
            }
        );
        if (result.tokens != run.tokens) {
            throw std::runtime_error("Generate returned tokens that on_token did not see");
        }
        run.stopped_on_eos = result.stats.stopped_on_eos;
        const auto span = result.stats.first_to_last_token_seconds;
        if (span < 0.0 || span > result.stats.decode_seconds ||
            (result.tokens.size() >= 2) != (result.stats.DecodeTokensPerSecond() > 0.0)) {
            throw std::runtime_error("the first-to-last token time is out of range");
        }
    } catch (const CallbackError&) {
    } catch (const std::out_of_range& error) {
        if (!std::string(error.what()).contains("context length")) {
            throw;
        }
        run.context_error = true;
    }
    return run;
}

class Pair {
public:
    Pair(const std::string& path, Device device, int context_length)
        : model_(path, context_length, device), reference_(path, context_length, device, true) {}

    Run Check(const std::string& name, const Request& request) {
        const auto run = Generate(model_, request);
        const auto expected = Generate(reference_, request);
        if (run.tokens != expected.tokens || run.stopped_on_eos != expected.stopped_on_eos ||
            run.context_error != expected.context_error) {
            throw std::runtime_error(name + ": tokens or stop reason differ from the reference");
        }
        for (std::size_t step = 0; step < run.logits.size(); ++step) {
            if (run.logits[step] != expected.logits[step]) {
                throw std::runtime_error(std::format("{}: logits differ at step {}", name, step));
            }
        }
        std::cout << "ok   " << name << ": " << run.tokens.size() << " tokens identical\n";
        return run;
    }

    void Reject(const std::string& name, const Request& request) {
        for (Model* model : {&model_, &reference_}) {
            try {
                Generate(*model, request);
            } catch (const std::invalid_argument&) {
                continue;
            }
            throw std::runtime_error(name + ": Generate did not throw invalid_argument");
        }
        std::cout << "ok   " << name << ": rejected\n";
    }

    std::int32_t Eos() {
        return model_.GetInferenceConfig().eos_token_id;
    }

    void SetEos(std::int32_t token) {
        model_.GetInferenceConfig().eos_token_id = token;
        reference_.GetInferenceConfig().eos_token_id = token;
    }

private:
    Model model_;
    Model reference_;
};

void Expect(bool condition, const std::string& what) {
    if (!condition) {
        throw std::runtime_error(what);
    }
}

void CheckStoppingRules(const std::string& path, Device device) {
    Pair pair(path, device, kContextLength);
    const auto limit = pair.Check("token limit", {Prompt(5, 0), 12});
    Expect(limit.tokens.size() == 12, "the token limit did not stop at 12 tokens");
    pair.Check("second Generate on the same model", {Prompt(9, 1), 12});

    pair.Check("no generated tokens", {Prompt(4, 2), 0});
    pair.Check("Generate after no generated tokens", {Prompt(6, 3), 8});

    std::size_t stop = limit.tokens.size() - 1;
    while (stop > 0 &&
           std::ranges::find(limit.tokens.begin(), limit.tokens.begin() + stop,
                             limit.tokens[stop]) != limit.tokens.begin() + stop) {
        --stop;
    }
    const auto eos_token = pair.Eos();
    pair.SetEos(limit.tokens[stop]);
    const auto eos = pair.Check("stop on EOS", {Prompt(5, 0), 12, true});
    Expect(eos.stopped_on_eos && eos.tokens.size() == stop, "Generate did not stop on EOS");
    pair.Check("EOS after a one-token prompt", {Prompt(1, 0), 12, true});
    pair.SetEos(eos_token);
    pair.Check("Generate after an EOS stop", {Prompt(7, 4), 12});

    pair.Check("sampling after greedy", {Prompt(9, 5), 12, false, 0.8f});
    pair.Check("greedy after sampling", {Prompt(9, 5), 12});

    const auto first = pair.Check("on_token throws", {Prompt(8, 6), 12, false, 0.0f, 3});
    Expect(first.tokens.size() == 3, "the on_token exception did not stop Generate");
    pair.Check("Generate after on_token threw", {Prompt(8, 7), 12});

    const auto before = pair.Check("greedy before a negative temperature", {Prompt(6, 9), 12});
    pair.Reject("negative temperature", {Prompt(6, 8), 12, false, -1.0f});
    const auto after = pair.Check("Generate after a negative temperature", {Prompt(6, 9), 12});
    Expect(after.tokens == before.tokens && after.logits == before.logits,
           "Generate after a negative temperature differs from the same run before it");
}

void CheckContextLimit(const std::string& path, Device device) {
    constexpr int kSmallContext = 24;
    Pair pair(path, device, kSmallContext);
    const auto full = pair.Check("context limit", {Prompt(20, 0), 40});
    Expect(full.context_error && full.tokens.size() == kSmallContext - 20 + 1,
           "the context limit did not stop after C - P + 1 tokens");
    const auto exact = pair.Check("token limit at the context limit", {Prompt(20, 1), 5});
    Expect(!exact.context_error && exact.tokens.size() == 5,
           "C - P + 1 tokens did not fit in the context");
    pair.Check("full context prompt", {Prompt(kSmallContext, 2), 3});
    pair.Check("Generate after the context limit", {Prompt(3, 3), 12});
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: qwen3_generate_tests (cpu|cuda) MODEL\n";
        return 2;
    }
    const std::string mode = argv[1];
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
                const char* require = std::getenv("QWEN3_REQUIRE_CUDA");
                const bool required = require && std::string(require) == "1";
                std::cout << (required ? "FAIL: " : "SKIPPED: ") << reason << '\n';
                return required ? 1 : kSkipped;
            }
            device = Device::GPU;
        }
        CheckStoppingRules(argv[2], device);
        CheckContextLimit(argv[2], device);
        std::cout << "PASSED " << mode << " generate\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
