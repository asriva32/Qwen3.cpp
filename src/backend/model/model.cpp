#include "model.h"
#include "sampler.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

std::bfloat16_t* CopyTensorData(std::bfloat16_t *a, size_t size) {
    std::bfloat16_t* out = new std::bfloat16_t[size];
    memcpy(out, a, size * sizeof(std::bfloat16_t));
    return out;
}

// can improve this later
void BuildWeightTensor(WeightTensor& weights, std::vector<std::bfloat16_t>& from, Device device) {
    weights.size = from.size();
    if (device == Device::GPU) {
        weights.data = static_cast<std::bfloat16_t*>(
            upload_cuda(from.data(), weights.size * sizeof(std::bfloat16_t))
        );
    } else {
        weights.data = CopyTensorData(from.data(), weights.size);
    }
}

auto BuildDeviceArray(float*& a, size_t size, Device device) -> void {
    if (device == Device::GPU) {
        a = static_cast<float*>(allocate_cuda_zeroed(size * sizeof(float)));
    } else {
        a = new float[size];
    }
}

auto DTypeName(TensorDType dtype) -> std::string_view {
    switch (dtype) {
        case TensorDType::Float32:
            return "f32";
        case TensorDType::BFloat16:
            return "bf16";
        case TensorDType::UInt8:
            return "u8";
        case TensorDType::Int32:
            return "i32";
    }
    return "unknown";
}

auto CheckWeights(const ModelFile& file) -> void {
    const auto& config = file.GetConfig();
    const auto dim = static_cast<size_t>(config.dim);
    const auto hidden_dim = static_cast<size_t>(config.hidden_dim);
    const auto head_dim = static_cast<size_t>(config.head_dim);
    const auto q_dim = static_cast<size_t>(config.n_heads) * head_dim;
    const auto kv_dim = static_cast<size_t>(config.n_kv_heads) * head_dim;
    const auto vocab_size = static_cast<size_t>(config.vocab_size);

    const auto& tensors = file.GetTensorIndex();
    const auto require = [&](const std::string& name, const std::vector<size_t>& shape) {
        const auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("Missing tensor " + name + ", expected shape " +
                                     FormatShape(shape));
        }
        const TensorInfo& info = it->second;
        if (info.dtype != TensorDType::BFloat16) {
            throw std::runtime_error("Tensor " + name + " has dtype " +
                                     std::string(DTypeName(info.dtype)) + ", expected bf16");
        }
        if (info.shape != shape) {
            throw std::runtime_error("Tensor " + name + " has shape " +
                                     FormatShape(info.shape) + ", expected " +
                                     FormatShape(shape));
        }
    };

    require("model.embed.weight", {vocab_size, dim});
    require("model.norm.weight", {dim});
    if (!config.tie_word_embeddings) {
        require("model.output.weight", {vocab_size, dim});
    }
    for (auto layer{0}; layer < config.n_layers; ++layer) {
        const std::string prefix = "model.layers." + std::to_string(layer);
        require(prefix + ".attn.norm.weight", {dim});
        require(prefix + ".attn.q_norm.weight", {head_dim});
        require(prefix + ".attn.k_norm.weight", {head_dim});
        require(prefix + ".attn.wq.weight", {q_dim, dim});
        require(prefix + ".attn.wk.weight", {kv_dim, dim});
        require(prefix + ".attn.wv.weight", {kv_dim, dim});
        require(prefix + ".attn.wo.weight", {dim, q_dim});
        require(prefix + ".mlp.norm.weight", {dim});
        require(prefix + ".mlp.w1.weight", {hidden_dim, dim});
        require(prefix + ".mlp.w2.weight", {dim, hidden_dim});
        require(prefix + ".mlp.w3.weight", {hidden_dim, dim});
    }
}

auto CheckTokenId(std::int32_t token, std::int32_t vocab_size) -> void {
    if (token < 0 || token >= vocab_size) {
        throw std::out_of_range(
            "Token id " + std::to_string(token) +
            " is outside the vocabulary of " + std::to_string(vocab_size) +
            " tokens"
        );
    }
}

} // namespace

auto Model::GetConfig() const noexcept -> const Config* {
    return inference_config_.get();
}

auto Model::CopyLogits() const -> std::vector<float> {
    std::vector<float> logits(inference_config_->vocab_size);
    if (device == Device::GPU) {
        download_cuda(logits.data(), logits_, logits.size() * sizeof(float));
    } else {
        std::copy_n(logits_, logits.size(), logits.data());
    }
    return logits;
}

Model::Model(const ModelFile& file, int context_length, Device device)
    : inference_config_(std::make_shared<Config>(file.GetConfig())),
      model_max_seq_len_(file.GetConfig().max_seq_len),
      device(device) {
    if (device == Device::GPU && !cuda_backend_available()) {
        throw std::runtime_error(
            "GPU inference is unavailable in this CPU-only build"
        );
    }
    if (device == Device::GPU) {
        set_cuda_device(0);
    }
    InitializeInference(file, context_length);
}

Model::Model(const std::string& path, int context_length, Device device)
    : Model(ModelFile(path), context_length, device) {}

auto Model::InitializeInference(const ModelFile& file, int context_length) -> void {
    if (inference_mode_) {
        return;
    }
    auto& config = GetInferenceConfig();
    if (context_length <= 0 || context_length > model_max_seq_len_) {
        throw std::out_of_range(
            "Context length " + std::to_string(context_length) +
            " must be between 1 and the model maximum of " +
            std::to_string(model_max_seq_len_)
        );
    }
    config.max_seq_len = context_length;
    CheckWeights(file);
    using bf16 = std::bfloat16_t;

    auto embedding  = file.LoadTensor<bf16>("model.embed.weight").data;
    auto final_norm = file.LoadTensor<bf16>("model.norm.weight").data;
    BuildWeightTensor(embedding_, embedding, device);
    BuildWeightTensor(final_norm_, final_norm, device);
    if (!config.tie_word_embeddings) {
        auto output = file.LoadTensor<bf16>("model.output.weight").data;
        BuildWeightTensor(output_, output, device);
    }

    const auto dim = static_cast<size_t>(config.dim);
    const auto vocab_size = static_cast<size_t>(config.vocab_size);

    blocks_.reserve(config.n_layers);
    for (auto layer{0}; layer < config.n_layers; ++layer) {
        const std::string prefix = "model.layers." + std::to_string(layer);
        Block block(&GetInferenceConfig(), device);
        auto attn_norm = file.LoadTensor<bf16>(prefix + ".attn.norm.weight").data;
        auto q_norm    = file.LoadTensor<bf16>(prefix + ".attn.q_norm.weight").data;
        auto k_norm    = file.LoadTensor<bf16>(prefix + ".attn.k_norm.weight").data;
        auto wq        = file.LoadTensor<bf16>(prefix + ".attn.wq.weight").data;
        auto wk        = file.LoadTensor<bf16>(prefix + ".attn.wk.weight").data;
        auto wv        = file.LoadTensor<bf16>(prefix + ".attn.wv.weight").data;
        auto wo        = file.LoadTensor<bf16>(prefix + ".attn.wo.weight").data;
        auto mlp_norm  = file.LoadTensor<bf16>(prefix + ".mlp.norm.weight").data;
        auto w1        = file.LoadTensor<bf16>(prefix + ".mlp.w1.weight").data;
        auto w2        = file.LoadTensor<bf16>(prefix + ".mlp.w2.weight").data;
        auto w3        = file.LoadTensor<bf16>(prefix + ".mlp.w3.weight").data;

        BuildWeightTensor(block.attn_norm_, attn_norm, device);
        BuildWeightTensor(block.q_norm_, q_norm, device);
        BuildWeightTensor(block.k_norm_, k_norm, device);
        BuildWeightTensor(block.wq_, wq, device);
        BuildWeightTensor(block.wk_, wk, device);
        BuildWeightTensor(block.wv_, wv, device);
        BuildWeightTensor(block.wo_, wo, device);
        BuildWeightTensor(block.mlp_norm_, mlp_norm, device);
        BuildWeightTensor(block.w1_, w1, device);
        BuildWeightTensor(block.w2_, w2, device);
        BuildWeightTensor(block.w3_, w3, device);
        blocks_.push_back(std::move(block));
    }

    const auto prefill_capacity = std::min(kPrefillBatchSize, static_cast<size_t>(config.max_seq_len));
    BuildDeviceArray(hidden_state_, prefill_capacity * dim, device);
    BuildDeviceArray(normalized_state_, prefill_capacity * dim, device);
    BuildDeviceArray(logits_, config.vocab_size, device);
    inference_mode_ = true;
}

Model::~Model() {
    ReleaseInference();
}

auto Model::ReleaseInference() noexcept -> void {
    blocks_.clear();
    const auto release_weight = [this](WeightTensor& weight) {
        if (device == Device::GPU) {
            free_cuda(weight.data);
        } else {
            delete[] weight.data;
        }
        weight = {};
    };
    release_weight(embedding_);
    release_weight(final_norm_);
    release_weight(output_);

    const auto release_float = [this](float*& pointer) {
        if (device == Device::GPU) {
            free_cuda(pointer);
        } else {
            delete[] pointer;
        }
        pointer = nullptr;
    };
    release_float(hidden_state_);
    release_float(normalized_state_);
    release_float(logits_);
}

// -- GPU --

auto Model::ForwardTokenGPU(std::int32_t token, int pos, State& state) -> void {
    const auto& config = GetInferenceConfig();

    const auto* embedding_row =
        embedding_.data + static_cast<size_t>(token) * config.dim;
    embedding_gpu(hidden_state_, embedding_row, config.dim);

    constexpr int kAttentionSinks = 4;
    const auto context_length = config.max_seq_len;
    const auto num_sink = pos >= context_length
        ? std::min(kAttentionSinks, context_length - 1)
        : 0;
    const auto kv_pos = pos < context_length
        ? pos
        : num_sink + (pos - num_sink) % (context_length - num_sink);
    const auto kv_len = std::min(pos + 1, context_length);

    for (Block& block : blocks_) {
        block.ForwardGPU(hidden_state_, pos, num_sink, kv_pos, kv_len, state);
    }

    rmsnorm_gpu(
        normalized_state_,
        hidden_state_,
        final_norm_.data,
        config.norm_eps,
        config.dim
    );
    const auto classifier = config.tie_word_embeddings
        ? embedding_.data
        : output_.data;
    matmul_gpu(
        logits_,
        normalized_state_,
        classifier,
        config.vocab_size,
        config.dim
    );
}

auto Model::PrefillGPU(
    std::span<const std::int32_t> tokens,
    int pos,
    State& state
) -> void {
    const auto num_tokens = tokens.size();
    const auto& config = GetInferenceConfig();

    const auto start = static_cast<size_t>(pos);
    const auto context_length = static_cast<size_t>(config.max_seq_len);
    if (start > context_length || num_tokens > context_length - start) {
        throw std::out_of_range("Prefill chunk exceeds maximum context length");
    }

    for (auto t{0uz}; t < num_tokens; ++t) {
        const auto token = tokens[t];
        CheckTokenId(token, config.vocab_size);
        const auto* embedding_row =
            embedding_.data + static_cast<size_t>(token) * config.dim;
        auto* destination =
            hidden_state_ + static_cast<size_t>(t) * config.dim;
        embedding_gpu(destination, embedding_row, config.dim);
    }

    for (Block& block : blocks_) {
        block.ForwardPrefillGPU(hidden_state_, num_tokens, pos, state);
    }

    rmsnorm_gpu(
        normalized_state_,
        hidden_state_,
        final_norm_.data,
        config.norm_eps,
        config.dim,
        static_cast<int>(num_tokens)
    );
    const auto classifier = config.tie_word_embeddings
        ? embedding_.data
        : output_.data;
    const auto* last_hidden =
        normalized_state_ + static_cast<size_t>(num_tokens - 1) * config.dim;
    matmul_gpu(
        logits_,
        last_hidden,
        classifier,
        config.vocab_size,
        config.dim
    );
}

// -- CPU --

auto Model::ForwardTokenCPU(std::int32_t token, int pos, State& state) -> void {
    const auto& config = GetInferenceConfig();

    const auto* embedding_row =
        embedding_.data + static_cast<size_t>(token) * config.dim;
    std::copy_n(embedding_row, config.dim, hidden_state_);

    constexpr int kAttentionSinks = 4;
    const auto context_length = config.max_seq_len;
    const auto num_sink = pos >= context_length
        ? std::min(kAttentionSinks, context_length - 1)
        : 0;
    const auto kv_pos = pos < context_length
        ? pos
        : num_sink + (pos - num_sink) % (context_length - num_sink);
    const auto kv_len = std::min(pos + 1, context_length);

    for (Block& block : blocks_) {
        block.ForwardCPU(hidden_state_, pos, num_sink, kv_pos, kv_len, state);
    }

    rmsnorm_cpu(
        normalized_state_,
        hidden_state_,
        final_norm_.data,
        config.norm_eps,
        config.dim
    );
    const auto classifier = config.tie_word_embeddings
        ? embedding_.data
        : output_.data;
    matmul_cpu(
        logits_,
        normalized_state_,
        classifier,
        config.vocab_size,
        config.dim
    );
}

auto Model::PrefillCPU(
    std::span<const std::int32_t> tokens,
    int pos,
    State& state
) -> void {
    const auto num_tokens = tokens.size();
    const auto& config = GetInferenceConfig();

    const auto start = static_cast<size_t>(pos);
    const auto context_length = static_cast<size_t>(config.max_seq_len);
    if (start > context_length || num_tokens > context_length - start) {
        throw std::out_of_range("Prefill chunk exceeds maximum context length");
    }

    for (auto t{0uz}; t < num_tokens; ++t) {
        const auto token = tokens[t];
        CheckTokenId(token, config.vocab_size);
        const auto* embedding_row =
            embedding_.data + static_cast<size_t>(token) * config.dim;
        auto* destination =
            hidden_state_ + static_cast<size_t>(t) * config.dim;
        std::copy_n(embedding_row, config.dim, destination);
    }

    for (Block& block : blocks_) {
        block.ForwardPrefillCPU(hidden_state_, num_tokens, pos, state);
    }

    rmsnorm_cpu(
        normalized_state_,
        hidden_state_,
        final_norm_.data,
        config.norm_eps,
        config.dim,
        static_cast<int>(num_tokens)
    );
    const auto classifier = config.tie_word_embeddings
        ? embedding_.data
        : output_.data;
    const auto* last_hidden =
        normalized_state_ + static_cast<size_t>(num_tokens - 1) * config.dim;
    matmul_cpu(
        logits_,
        last_hidden,
        classifier,
        config.vocab_size,
        config.dim
    );
}

auto Model::Generate(
    const std::vector<std::int32_t>& prompt_tokens,
    size_t max_generated_tokens,
    bool stop_on_eos,
    float temperature,
    std::optional<std::uint64_t> seed,
    const TokenCallback& on_token
) -> GenerationResult {
    GenerationResult result;
    result.stats.prompt_tokens = prompt_tokens.size();
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("Prompt must contain at least one token");
    }
    const auto& config = GetInferenceConfig();
    if (prompt_tokens.size() > static_cast<size_t>(config.max_seq_len)) {
        throw std::out_of_range(
            "Prompt of " + std::to_string(prompt_tokens.size()) +
            " tokens exceeds the context length of " +
            std::to_string(config.max_seq_len) + " tokens; use a larger --context-length"
        );
    }
    for (const auto token : prompt_tokens) {
        CheckTokenId(token, config.vocab_size);
    }
    const size_t batch_size = std::min(prompt_tokens.size(), kPrefillBatchSize);

    const auto prefill_start = std::chrono::steady_clock::now();
    State state(&GetInferenceConfig(), device);
    const std::span<const std::int32_t> tokens{prompt_tokens};
    for (auto i{0uz}; i < prompt_tokens.size(); i += batch_size) {
        const auto batch_tokens = tokens.subspan(
            i, std::min(batch_size, prompt_tokens.size() - i));

        // branch predictor should deal with this
        if (device == Device::CPU) {
            PrefillCPU(batch_tokens, static_cast<int>(i), state); 
        } else {
            PrefillGPU(batch_tokens, static_cast<int>(i), state);
        }
    }
    if (device == Device::GPU) {
        synchronize_cuda();
    }
    const auto prefill_end = std::chrono::steady_clock::now();
    result.stats.prefill_seconds =
        std::chrono::duration<double>(prefill_end - prefill_start).count();

    const auto decode_start = std::chrono::steady_clock::now();
    Sampler sampler(temperature, seed);
    std::vector<float> host_logits;
    if (device == Device::GPU) {
        host_logits.resize(config.vocab_size);
    }
    auto pos = static_cast<int>(prompt_tokens.size());
    while (result.tokens.size() < max_generated_tokens) {
        std::int32_t token;
        if (device == Device::GPU && temperature == 0.0f) {
            argmax_gpu(state.sampled_token, logits_, config.vocab_size);
            download_cuda(
                &token,
                state.sampled_token,
                sizeof(token)
            );
        } else {
            const float* sampling_logits = logits_;
            if (device == Device::GPU) {
                download_cuda(
                    host_logits.data(),
                    logits_,
                    host_logits.size() * sizeof(float)
                );
                sampling_logits = host_logits.data();
            }
            token = sampler.Sample(
                std::span<const float>(sampling_logits, config.vocab_size)
            );
        }
        if (stop_on_eos && token == config.eos_token_id) {
            result.stats.stopped_on_eos = true;
            break;
        }
        result.tokens.push_back(token);
        if (on_token) {
            on_token(token);
        }
        if (result.tokens.size() == max_generated_tokens) {
            break;
        }
        // The sampled token needs a cache slot at pos; past the context there is none.
        if (pos >= config.max_seq_len) {
            throw std::out_of_range(
                "Generation reached the context length of " +
                std::to_string(config.max_seq_len) +
                " tokens; use a larger --context-length"
            );
        }
        if (device == Device::CPU) {
            ForwardTokenCPU(token, pos++, state);    
        } else {
            ForwardTokenGPU(token, pos++, state);
        }
        
    }
    const auto decode_end = std::chrono::steady_clock::now();
    result.stats.generated_tokens = result.tokens.size();
    result.stats.reached_token_limit =
        !result.stats.stopped_on_eos &&
        result.tokens.size() == max_generated_tokens;
    result.stats.decode_seconds =
        std::chrono::duration<double>(decode_end - decode_start).count();
    return result;
}
