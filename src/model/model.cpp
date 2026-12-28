#include "model.h"
#include "sampler.h"
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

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
    const float* source = launch_ahead_ ? backend_->SelectedLogits() : logits_.Get<float>();
    backend_->Download(logits.data(), source, logits.size() * sizeof(float));
    return logits;
}

Model::Model(const ModelFile& file, int context_length, Device device, bool profile)
    : inference_config_(std::make_shared<Config>(file.GetConfig())),
      model_max_seq_len_(file.GetConfig().max_seq_len),
      backend_(CreateBackend(device)),
      device_(device) {
    if (profile) {
        auto profiler = std::make_unique<ProfilingBackend>(std::move(backend_));
        profiler_ = profiler.get();
        backend_ = std::move(profiler);
    }
    InitializeInference(file, context_length);
}

Model::Model(const std::string& path, int context_length, Device device, bool profile)
    : Model(ModelFile(path), context_length, device, profile) {}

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

    const auto upload = [this, &file](const std::string& name) {
        const auto weights = file.LoadTensor<bf16>(name).data;
        return backend_->Upload(weights.data(), weights.size() * sizeof(bf16));
    };
    embedding_ = upload("model.embed.weight");
    final_norm_ = upload("model.norm.weight");
    if (!config.tie_word_embeddings) {
        output_ = upload("model.output.weight");
    }

    const auto dim = static_cast<size_t>(config.dim);
    const auto vocab_size = static_cast<size_t>(config.vocab_size);

    blocks_.reserve(config.n_layers);
    for (auto layer{0}; layer < config.n_layers; ++layer) {
        const std::string prefix = "model.layers." + std::to_string(layer);
        Block block(&GetInferenceConfig(), *backend_);
        block.attn_norm_ = upload(prefix + ".attn.norm.weight");
        block.q_norm_    = upload(prefix + ".attn.q_norm.weight");
        block.k_norm_    = upload(prefix + ".attn.k_norm.weight");
        block.wq_        = upload(prefix + ".attn.wq.weight");
        block.wk_        = upload(prefix + ".attn.wk.weight");
        block.wv_        = upload(prefix + ".attn.wv.weight");
        block.wo_        = upload(prefix + ".attn.wo.weight");
        block.mlp_norm_  = upload(prefix + ".mlp.norm.weight");
        block.w1_        = upload(prefix + ".mlp.w1.weight");
        block.w2_        = upload(prefix + ".mlp.w2.weight");
        block.w3_        = upload(prefix + ".mlp.w3.weight");
        blocks_.push_back(std::move(block));
    }

    const auto prefill_capacity = std::min(backend_->PromptChunk(), static_cast<size_t>(config.max_seq_len));
    hidden_state_ = backend_->Allocate(prefill_capacity * dim * sizeof(float));
    normalized_state_ = backend_->Allocate(prefill_capacity * dim * sizeof(float));
    logits_ = backend_->Allocate(vocab_size * sizeof(float));
    state_.emplace(&GetInferenceConfig(), *backend_);
    backend_->PrepareDecode([this] { Layers(1, true); });
    inference_mode_ = true;
}

auto Model::Forward(std::span<const std::int32_t> tokens, int pos, bool last) -> void {
    const auto num_tokens = tokens.size();
    const auto& config = GetInferenceConfig();

    const auto start = static_cast<size_t>(pos);
    const auto context_length = static_cast<size_t>(config.max_seq_len);
    if (start > context_length || num_tokens > context_length - start) {
        throw std::out_of_range("Tokens exceed the maximum context length");
    }

    for (const auto token : tokens) {
        CheckTokenId(token, config.vocab_size);
    }

    backend_->SetInputs(tokens, pos);
    if (num_tokens == 1 && last) {
        backend_->RunDecode();
    } else {
        Layers(num_tokens, last);
    }
}

auto Model::Layers(std::size_t num_tokens, bool last) -> void {
    const auto& config = GetInferenceConfig();
    backend_->Embedding(
        hidden_state_.Get<float>(), embedding_.Get<bf16>(), config.dim,
        static_cast<int>(num_tokens)
    );

    for (Block& block : blocks_) {
        block.Forward(hidden_state_.Get<float>(), num_tokens, *state_);
    }
    if (!last) {
        return;
    }

    backend_->RmsNorm(
        normalized_state_.Get<float>(),
        hidden_state_.Get<float>(),
        final_norm_.Get<bf16>(),
        config.norm_eps,
        config.dim,
        static_cast<int>(num_tokens)
    );
    const auto classifier = config.tie_word_embeddings
        ? embedding_.Get<bf16>()
        : output_.Get<bf16>();
    const auto* last_hidden =
        normalized_state_.Get<float>() + static_cast<size_t>(num_tokens - 1) * config.dim;
    backend_->Matmul(
        logits_.Get<float>(),
        last_hidden,
        classifier,
        config.vocab_size,
        config.dim,
        1
    );
    backend_->SelectToken(logits_.Get<float>(), config.vocab_size);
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
    const size_t batch_size = std::min(prompt_tokens.size(), backend_->PromptChunk());
    Sampler sampler(temperature, seed);
    std::vector<float> host_logits(config.vocab_size);
    struct Unread {
        Backend& backend;
        std::size_t count = 0;
        ~Unread() {
            try {
                for (; count > 0; --count) {
                    backend.ReadToken();
                }
            } catch (...) {
            }
        }
    } unread{*backend_};

    if (profiler_) {
        profiler_->Reset();
        profiler_->BeginPhase(ProfilePhase::Prefill);
    }
    const auto prefill_start = std::chrono::steady_clock::now();
    const std::span<const std::int32_t> tokens{prompt_tokens};
    for (auto i{0uz}; i < prompt_tokens.size(); i += batch_size) {
        const auto batch_tokens = tokens.subspan(
            i, std::min(batch_size, prompt_tokens.size() - i));

        const bool last = i + batch_size >= prompt_tokens.size();
        Forward(batch_tokens, static_cast<int>(i), last);
        unread.count = last ? 1 : 0;
    }
    backend_->Synchronize();
    const auto prefill_end = std::chrono::steady_clock::now();
    result.stats.prefill_seconds =
        std::chrono::duration<double>(prefill_end - prefill_start).count();

    if (profiler_) {
        profiler_->BeginPhase(ProfilePhase::Decode);
    }
    const auto decode_start = std::chrono::steady_clock::now();
    auto pos = static_cast<int>(prompt_tokens.size());
    std::chrono::steady_clock::time_point first_token;
    std::chrono::steady_clock::time_point last_token;
    launch_ahead_ = device_ == Device::GPU && profiler_ == nullptr && temperature == 0.0f;
    while (result.tokens.size() < max_generated_tokens) {
        if (launch_ahead_ && result.tokens.size() + 1 < max_generated_tokens &&
            pos < config.max_seq_len) {
            backend_->RunDecode();
            ++unread.count;
        }
        auto token = backend_->ReadToken();
        --unread.count;
        if (temperature != 0.0f) {
            backend_->Download(
                host_logits.data(),
                logits_.Get<float>(),
                host_logits.size() * sizeof(float)
            );
            token = sampler.Sample(host_logits);
        }
        if (stop_on_eos && token == config.eos_token_id) {
            result.stats.stopped_on_eos = true;
            break;
        }
        const auto now = std::chrono::steady_clock::now();
        if (result.tokens.empty()) {
            first_token = now;
        }
        last_token = now;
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
        if (!launch_ahead_) {
            if (temperature != 0.0f) {
                backend_->SetInputs(std::span(&token, 1), pos);
            }
            backend_->RunDecode();
            ++unread.count;
        }
        ++pos;
    }
    const auto decode_end = std::chrono::steady_clock::now();
    if (profiler_) {
        profiler_->EndPhase();
    }
    result.stats.generated_tokens = result.tokens.size();
    result.stats.reached_token_limit =
        !result.stats.stopped_on_eos &&
        result.tokens.size() == max_generated_tokens;
    result.stats.decode_seconds =
        std::chrono::duration<double>(decode_end - decode_start).count();
    result.stats.first_to_last_token_seconds =
        std::chrono::duration<double>(last_token - first_token).count();
    for (; unread.count > 0; --unread.count) {
        backend_->ReadToken();
    }
    return result;
}
