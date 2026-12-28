#ifndef MODEL_H
#define MODEL_H
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdfloat>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "backend.h"
#include "config.h"
#include "block.h"
#include "model_file.h"
#include "profiling_backend.h"
#include "state.h"
#include "utils.h"


class Model {
public:
    using TokenCallback = std::function<void(std::int32_t)>;
    explicit Model(
        const ModelFile& file, int context_length = 512,
        Device device = Device::CPU, bool profile = false
    );
    explicit Model(
        const std::string& path, int context_length = 512,
        Device device = Device::CPU, bool profile = false
    );

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) = delete;
    Model& operator=(Model&&) = delete;

    const Config* GetConfig() const noexcept;
    // In Generate's on_token callback: the logits that produced that token.
    std::vector<float> CopyLogits() const;

    GenerationResult Generate(
        const std::vector<std::int32_t>& prompt_tokens,
        size_t max_generated_tokens = 512,
        bool stop_on_eos = true,
        float temperature = 0.6f,
        std::optional<std::uint64_t> seed = std::nullopt,
        const TokenCallback& on_token = {}
    );

    const ProfilingBackend* GetProfiler() const noexcept {
        return profiler_;
    }

    const Config& GetInferenceConfig() const noexcept {
        return *inference_config_;
    }

    Config& GetInferenceConfig() noexcept {
        return *inference_config_;
    }

private:
    void InitializeInference(const ModelFile& file, int context_length);
    void Forward(std::span<const std::int32_t> tokens, int pos, bool last);
    void Layers(std::size_t num_tokens, bool select);

    std::shared_ptr<Config> inference_config_;
    int model_max_seq_len_ = 0;
    std::unique_ptr<Backend> backend_;
    ProfilingBackend* profiler_ = nullptr;
    std::vector<Block> blocks_;
    using bf16 = std::bfloat16_t;
    Buffer embedding_;
    Buffer final_norm_;
    Buffer output_;
    Buffer hidden_state_;
    Buffer normalized_state_;
    Buffer logits_;
    std::optional<State> state_;
    Device device_;
    bool launch_ahead_ = false;
    bool inference_mode_ = false;
};

#endif
