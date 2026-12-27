#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <omp.h>

#include "cpu_cores.h"
#include "model.h"
#include "model_file.h"
#include "sampler.h"
#include "tokenizer.h"

namespace {

struct Options {
    std::vector<std::int32_t> tokens;
    std::optional<std::string> prompt;
    std::optional<std::uint64_t> seed;
    std::string model_path;
    std::string device = "cpu";
    std::size_t max_tokens = 128;
    int context_length = 512;
    float temperature = Sampler::kDefaultTemperature;
    int threads = 0;
    bool stop_on_eos = true;
    bool raw_prompt = false;
    bool profile = false;
};

void PrintUsage(std::ostream& out) {
    out << "Usage: qwen3 --model PATH (--prompt TEXT | --tokens ID[,ID...]) [options]\n"
           "\n"
           "Options:\n"
           "  --prompt TEXT       Text prompt to tokenize\n"
           "  --tokens IDS       Pre-tokenized comma-separated token IDs\n"
           "  --raw               Do not apply the Qwen chat template to --prompt\n"
           "  --context-length N  Runtime context length (default: 512)\n"
           "  --max-tokens N      Maximum generated tokens (default: 128)\n"
           "  --temperature N     Sampling temperature (default: 0.6)\n"
           "  --seed N            Random seed for reproducible sampling\n"
           "  --greedy            Use deterministic argmax sampling\n"
           "  --threads N         OpenMP thread count (default: OMP_NUM_THREADS if set,\n"
           "                      otherwise one per physical core available)\n"
           "  --device DEVICE     Inference device: cpu or gpu (default: cpu)\n"
           "  --no-eos            Ignore EOS and generate exactly --max-tokens\n"
           "  --profile           Print the time spent in each backend operation\n"
           "  -h, --help          Show this help\n";
}

template <typename T>
T ParseInteger(std::string_view text, std::string_view option) {
    T value{};
    const auto [end, error] =
        std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument(std::string(option) + " requires an integer");
    }
    return value;
}

std::vector<std::int32_t> ParseTokens(std::string_view text) {
    if (text.empty()) {
        throw std::invalid_argument("--tokens requires at least one token ID");
    }

    std::vector<std::int32_t> result;
    while (!text.empty()) {
        const auto separator = text.find(',');
        const auto item = text.substr(0, separator);
        if (item.empty()) {
            throw std::invalid_argument("--tokens contains an empty token ID");
        }
        result.push_back(ParseInteger<std::int32_t>(item, "--tokens"));
        if (separator == std::string_view::npos) {
            break;
        }
        text.remove_prefix(separator + 1);
    }
    return result;
}

Options ParseOptions(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option = argv[i];
        const auto value = [&]() -> std::string_view {
            if (++i >= argc) {
                throw std::invalid_argument(std::string(option) + " requires a value");
            }
            return argv[i];
        };

        if (option == "--model") {
            options.model_path = value();
        } else if (option == "--prompt") {
            options.prompt = value();
        } else if (option == "--tokens") {
            options.tokens = ParseTokens(value());
        } else if (option == "--context-length") {
            options.context_length = ParseInteger<int>(value(), option);
        } else if (option == "--max-tokens") {
            options.max_tokens = ParseInteger<std::size_t>(value(), option);
        } else if (option == "--temperature") {
            options.temperature = ParseInteger<float>(value(), option);
        } else if (option == "--seed") {
            options.seed = ParseInteger<std::uint64_t>(value(), option);
        } else if (option == "--greedy") {
            options.temperature = 0.0f;
        } else if (option == "--threads") {
            options.threads = ParseInteger<int>(value(), option);
        } else if (option == "--no-eos") {
            options.stop_on_eos = false;
        } else if (option == "--profile") {
            options.profile = true;
        } else if (option == "--raw") {
            options.raw_prompt = true;
        } else if (option == "--device") {
            options.device = value();
        } else if (option == "-h" || option == "--help") {
            PrintUsage(std::cout);
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown option: " + std::string(option));
        }
    }

    if (options.model_path.empty()) {
        throw std::invalid_argument("--model is required");
    }
    if (options.prompt.has_value() == !options.tokens.empty()) {
        throw std::invalid_argument("Provide exactly one of --prompt or --tokens");
    }
    if (options.context_length <= 0) {
        throw std::invalid_argument("--context-length must be greater than zero");
    }
    if (options.threads < 0) {
        throw std::invalid_argument("--threads must not be negative");
    }

    if (options.device != "cpu" && options.device != "gpu") {
        throw std::invalid_argument("--device must be either cpu or gpu");
    }
    return options;
}

void PrintProfile(
    std::ostream& out, std::string_view name, const ProfilingBackend& profiler,
    ProfilePhase phase, double phase_seconds
) {
    const double total_ms = phase_seconds * 1000.0;
    const auto percent = [&](double ms) { return total_ms > 0.0 ? 100.0 * ms / total_ms : 0.0; };
    out << std::format("\nprofile {}: {:.2f} ms\n", name, total_ms)
        << std::format("  {:<28}{:>8}{:>12}{:>8}\n", "operation", "calls", "total ms", "%");
    double covered_ms = 0.0;
    for (const auto& entry : profiler.Entries(phase)) {
        const double ms = entry.seconds * 1000.0;
        covered_ms += ms;
        out << std::format(
            "  {:<28}{:>8}{:>12.2f}{:>8.1f}\n", entry.operation, entry.calls, ms, percent(ms)
        );
    }
    const double uncovered_ms = total_ms - covered_ms;
    out << std::format(
        "  {:<28}{:>8}{:>12.2f}{:>8.1f}\n",
        "(outside operations)", "", uncovered_ms, percent(uncovered_ms)
    );
}

}  // namespace

int main(int argc, char** argv) {
    bool generating = false;
    bool printed = false;
    try {
        const Options options = ParseOptions(argc, argv);
        if (const auto threads = ChooseThreadCount(
                options.threads, std::getenv("OMP_NUM_THREADS"),
                omp_get_proc_bind() != omp_proc_bind_false, CountUsablePhysicalCores())) {
            omp_set_num_threads(*threads);
        }
        Device device = (options.device == "gpu" ? Device::GPU : Device::CPU);
        const ModelFile file(options.model_path);
        const Tokenizer tokenizer(file.LoadVocabulary(), file.LoadTokenizerJson());
        Model model(file, options.context_length, device, options.profile);
        const auto prompt_tokens = options.prompt
            ? tokenizer.Encode(
                  options.raw_prompt ? *options.prompt : FormatChatPrompt(*options.prompt)
              )
            : options.tokens;

        generating = true;
        const GenerationResult result = model.Generate(
            prompt_tokens,
            options.max_tokens,
            options.stop_on_eos,
            options.temperature,
            options.seed,
            [&](std::int32_t token) {
                printed = true;
                std::cout << tokenizer.Token(token) << std::flush;
            }
        );

        std::cout << '\n';
        std::cout << '\n' << std::fixed << std::setprecision(2)
                  << "prefill: " << result.stats.prompt_tokens << " tokens, "
                  << result.stats.PrefillTokensPerSecond() << " tok/s\n"
                  << "decode: " << result.stats.generated_tokens << " tokens, "
                  << result.stats.DecodeTokensPerSecond() << " tok/s\n"
                  << "stop_reason: "
                  << (result.stats.stopped_on_eos ? "eos" : "token_limit") << '\n';
        if (const auto* profiler = model.GetProfiler()) {
            PrintProfile(std::cout, "prefill", *profiler, ProfilePhase::Prefill,
                         result.stats.prefill_seconds);
            PrintProfile(std::cout, "decode", *profiler, ProfilePhase::Decode,
                         result.stats.decode_seconds);
        }
    } catch (const std::exception& error) {
        if (generating) {
            if (printed) std::cout << std::endl;
            std::cerr << "error: " << error.what() << '\n';
            return 1;
        }
        std::cerr << "error: " << error.what() << '\n';
        PrintUsage(std::cerr);
        return 1;
    }
    return 0;
}
