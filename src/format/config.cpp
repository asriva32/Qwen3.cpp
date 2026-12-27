#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "config.h"
#include "utils.h"

namespace {

auto JsonValue(const std::string& json, const std::string& key) -> std::string {
    const auto quoted_key = std::string{"\"" + key + "\":"};
    const auto key_pos = json.find(quoted_key);
    if (key_pos == std::string::npos) {
        throw std::runtime_error("Missing metadata key: " + key);
    }
    auto pos = key_pos + quoted_key.size();
    while (pos < json.size() && json[pos] == ' ') {
        ++pos;
    }
    if (pos >= json.size()) {
        throw std::runtime_error("Malformed metadata value for: " + key);
    }

    if (json[pos] == '"') {
        const auto end = json.find('"', pos + 1);
        if (end == std::string::npos) {
            throw std::runtime_error("Unterminated string metadata value for: " + key);
        }
        return json.substr(pos + 1, end - pos - 1);
    }

    const auto end = json.find_first_of(",}", pos);
    if (end == std::string::npos) {
        throw std::runtime_error("Unterminated metadata value for: " + key);
    }
    return json.substr(pos, end - pos);
}

template<SupportedJsonValue T>
auto GetJsonValue(const std::string &json, const std::string& key) -> T {
    const auto value = JsonValue(json, key);
    if constexpr (std::same_as<T, float>) {
        return std::stof(JsonValue(json, key));
    } else if constexpr (std::same_as<T, bool>) {
        if (value == "true") {
            return true;
        }
        if (value == "false") {
            return false;
        }
        throw std::runtime_error("Metadata value is not bool for: " + key);
    } else if constexpr (std::same_as<T, std::int32_t>) {
        return std::stoi(JsonValue(json, key));
    } else if constexpr (std::same_as<T, std::string>) {
        return value;
    }
}

}  // namespace

Config::Config(const std::string& json) {
    arch                = GetJsonValue<std::string>(json, "arch");
    dtype               = GetJsonValue<std::string>(json, "dtype");
    act_type            = GetJsonValue<std::string>(json, "act_type");
    dim                 = GetJsonValue<std::int32_t>(json, "dim");
    hidden_dim          = GetJsonValue<std::int32_t>(json, "hidden_dim");
    head_dim            = GetJsonValue<std::int32_t>(json, "head_dim");
    n_layers            = GetJsonValue<std::int32_t>(json, "n_layers");
    n_heads             = GetJsonValue<std::int32_t>(json, "n_heads");
    n_kv_heads          = GetJsonValue<std::int32_t>(json, "n_kv_heads");
    vocab_size          = GetJsonValue<std::int32_t>(json, "vocab_size");
    max_seq_len         = GetJsonValue<std::int32_t>(json, "max_seq_len");
    bos_token_id        = GetJsonValue<std::int32_t>(json, "bos_token_id");
    eos_token_id        = GetJsonValue<std::int32_t>(json, "eos_token_id");
    rotary_dim          = GetJsonValue<std::int32_t>(json, "rotary_dim");
    rope_theta          = GetJsonValue<float>(json, "rope_theta");
    norm_eps            = GetJsonValue<float>(json, "norm_eps");
    tie_word_embeddings = GetJsonValue<bool>(json, "tie_word_embeddings");
    attention_bias      = GetJsonValue<bool>(json, "attention_bias");
    qk_norm             = GetJsonValue<bool>(json, "qk_norm");
    ValidateConfig();
}
