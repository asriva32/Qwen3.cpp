#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.h"

#if QWEN3_HAS_CUDA
int CudaDeviceCount();
#endif

namespace {

constexpr int kSkipped = 77;
constexpr int kContextLength = 256;

struct Run {
    std::vector<std::int32_t> tokens;
    std::vector<std::vector<float>> logits;
};

std::vector<std::int32_t> Prompt(std::size_t count) {
    std::vector<std::int32_t> prompt(count);
    for (std::size_t i = 0; i < count; ++i) {
        prompt[i] = static_cast<std::int32_t>(2 + (i * 7) % 90);
    }
    return prompt;
}

Run Generate(
    Model& model, const std::vector<std::int32_t>& prompt, std::size_t count,
    float temperature
) {
    Run run;
    run.tokens = model.Generate(
        prompt, count, false, temperature, 7,
        [&](std::int32_t) { run.logits.push_back(model.CopyLogits()); }
    ).tokens;
    return run;
}

void ExpectSame(const std::string& name, const Run& graph, const Run& direct) {
    if (graph.tokens != direct.tokens) {
        throw std::runtime_error(name + ": the graph generated different tokens");
    }
    if (graph.logits.size() != direct.logits.size()) {
        throw std::runtime_error(name + ": different numbers of steps");
    }
    for (std::size_t step = 0; step < graph.logits.size(); ++step) {
        if (graph.logits[step] != direct.logits[step]) {
            throw std::runtime_error(std::format("{}: logits differ at step {}", name, step));
        }
    }
    std::cout << "ok   " << name << ": " << graph.logits.size() << " steps identical\n";
}

void CheckProfile(const Model& model, std::size_t decode_forwards) {
    const auto entries = model.GetProfiler()->Entries(ProfilePhase::Decode);
    const auto embedding = std::ranges::find(entries, "embedding", &ProfileEntry::operation);
    if (embedding == entries.end() || embedding->calls != decode_forwards) {
        throw std::runtime_error("--profile no longer times every decode operation");
    }
    std::cout << "ok   profile: " << entries.size() << " decode operations\n";
}

void CheckContextLengthError(const std::string& path) {
    Model model(path, 8, Device::GPU);
    try {
        model.Generate(Prompt(3), 20, false, 0.0f, 7);
    } catch (const std::out_of_range& error) {
        if (!std::string(error.what()).contains("context length")) {
            throw;
        }
        const auto after = model.Generate(Prompt(3), 5, false, 0.0f, 7);
        if (after.tokens.size() != 5) {
            throw std::runtime_error("Generate failed after the context-length error");
        }
        std::cout << "ok   context-length error\n";
        return;
    }
    throw std::runtime_error("Generation past the context length did not throw");
}

void CheckGraphMatchesDirectLaunches(const std::string& path) {
    Model graph(path, kContextLength, Device::GPU);
    Model direct(path, kContextLength, Device::GPU, true);
    const auto compare = [&](const std::string& name, std::size_t prompt_tokens,
                             std::size_t count, float temperature) {
        const auto prompt = Prompt(prompt_tokens);
        const auto graph_run = Generate(graph, prompt, count, temperature);
        const auto direct_run = Generate(direct, prompt, count, temperature);
        ExpectSame(name, graph_run, direct_run);
    };
    compare("one-token prompt, greedy", 1, 40, 0.0f);
    compare("second Generate, greedy", 5, 40, 0.0f);
    CheckProfile(direct, 39);
    compare("129-token prompt", 129, 20, 0.0f);
    compare("sampling with a fixed seed", 9, 40, 0.8f);
}

double Milliseconds(std::chrono::steady_clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

void Time(const std::string& path, std::size_t steps) {
    const auto prompt = Prompt(32);
    {
        Model warm_up(path, 1024, Device::GPU, true);
        warm_up.Generate(prompt, 3, false, 0.0f, 7);
    }
    Model model(path, 1024, Device::GPU);
    std::vector<std::chrono::steady_clock::time_point> times;
    model.Generate(prompt, steps + 1, false, 0.0f, 7, [&](std::int32_t) {
        times.push_back(std::chrono::steady_clock::now());
    });
    std::vector<double> later;
    for (std::size_t i = 2; i < times.size(); ++i) {
        later.push_back(Milliseconds(times[i] - times[i - 1]));
    }
    if (later.empty()) {
        throw std::invalid_argument("--timing needs at least 2 steps");
    }
    std::ranges::sort(later);
    const double first = Milliseconds(times[1] - times[0]);
    const double median = later[later.size() / 2];
    std::cout << std::format(
        "first decode step {:.3f} ms, median of {} later steps {:.3f} ms, "
        "first-step overhead about {:.3f} ms\n",
        first, later.size(), median, first - median
    );
}

}  // namespace

int main(int argc, char** argv) {
    const bool timing = argc >= 2 && std::string(argv[1]) == "--timing";
    if ((timing && argc != 3 && argc != 4) || (!timing && argc != 2)) {
        std::cerr << "usage: qwen3_cuda_graph_tests MODEL\n"
                     "       qwen3_cuda_graph_tests --timing MODEL [STEPS]\n";
        return 2;
    }
    try {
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
        if (timing) {
            Time(argv[2], argc == 4 ? std::stoul(argv[3]) : 64);
            return 0;
        }
        CheckGraphMatchesDirectLaunches(argv[1]);
        CheckContextLengthError(argv[1]);
        std::cout << "PASSED cuda graph\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
