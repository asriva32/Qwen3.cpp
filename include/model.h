#ifndef MODEL_H
#define MODEL_H
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdfloat>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "config.h"
#include "layers.h"
#include "state.h"
#include "utils.h"


class Model {
public:
    using TokenCallback = std::function<void(std::int32_t)>;
    // loads all tensors
    explicit Model(const std::string& path, int context_length = 512, Device device = Device::CPU);
    ~Model();

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) = delete;
    Model& operator=(Model&&) = delete;

    const Config* GetConfig() const noexcept;
    // Host copy of the logits of the most recent forward pass. During Generate,
    // the on_token callback sees the logits that produced that token.
    std::vector<float> CopyLogits() const;
    const std::unordered_map<std::string, TensorInfo>& GetTensorIndex() const noexcept;
    
    void InitializeInference(int context_length = 512);

    template <SupportedTensorElement T>
    Tensor<T> LoadTensor(const std::string& name) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Tensor not found: " + name);
        }

        const TensorInfo& info = it->second;
        const std::vector<std::byte> bytes = LoadTensorBytes(
            model_path_, info, ExpectedDType<T>(), sizeof(T));

        std::vector<T> data(bytes.size() / sizeof(T));
        std::memcpy(data.data(), bytes.data(), bytes.size());
        return Tensor<T>{info, std::move(data)};
    }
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
    template <SupportedTensorElement T>
    auto LoadTensorData(const std::string& name) const -> std::vector<T> {
        return LoadTensor<T>(name).data;
    }

    void PrefillCPU(const std::span<const std::int32_t> tokens, int pos, State &state);
    void ForwardTokenCPU(std::int32_t token, int pos, State &state);
    void PrefillGPU(const std::span<const std::int32_t> tokens, int pos, State &state);
    void ForwardTokenGPU(std::int32_t token, int pos, State &state);
    void ReleaseInference() noexcept;

    std::string model_path_;
    std::unordered_map<std::string, TensorInfo> tensors_;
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
