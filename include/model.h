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
#include "config.h"
#include "layers.h"
#include "model_file.h"
#include "state.h"
#include "utils.h"


class Model {
public:
    using TokenCallback = std::function<void(std::int32_t)>;
    explicit Model(const ModelFile& file, int context_length = 512, Device device = Device::CPU);
    explicit Model(const std::string& path, int context_length = 512, Device device = Device::CPU);
    ~Model();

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

    const Config& GetInferenceConfig() const noexcept {
        return *inference_config_;
    }

    Config& GetInferenceConfig() noexcept {
        return *inference_config_;
    }

private:
    void InitializeInference(const ModelFile& file, int context_length);
    void PrefillCPU(const std::span<const std::int32_t> tokens, int pos, State &state);
    void ForwardTokenCPU(std::int32_t token, int pos, State &state);
    void PrefillGPU(const std::span<const std::int32_t> tokens, int pos, State &state);
    void ForwardTokenGPU(std::int32_t token, int pos, State &state);
    void ReleaseInference() noexcept;

    std::shared_ptr<Config> inference_config_;
    int model_max_seq_len_ = 0;
    std::vector<Block> blocks_;
    using bf16 = std::bfloat16_t;
    WeightTensor embedding_;
    WeightTensor final_norm_;
    WeightTensor output_;
    float* hidden_state_ = nullptr;
    float* normalized_state_ = nullptr;
    float* logits_ = nullptr;
    Device device;
    bool inference_mode_ = false;
};

#endif
