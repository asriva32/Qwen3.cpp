#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "model_file.h"

auto ModelFile::LoadVocabulary() const -> std::vector<std::string> {
    const auto bytes = LoadTensor<std::uint8_t>("tokenizer.tokens").data;
    const auto offsets = LoadTensor<std::int32_t>("tokenizer.offsets").data;
    std::vector<std::string> vocabulary;
    vocabulary.reserve(offsets.size());

    for (const auto offset : offsets) {
        if (offset < 0 || static_cast<std::size_t>(offset) >= bytes.size()) {
            throw std::runtime_error("Tokenizer offset is outside the token table");
        }
        const auto begin = bytes.begin() + offset;
        const auto end = std::find(begin, bytes.end(), std::uint8_t{0});
        if (end == bytes.end()) {
            throw std::runtime_error("Tokenizer token is missing its terminator");
        }
        std::string token;
        token.reserve(static_cast<std::size_t>(end - begin));
        for (auto it = begin; it != end; ++it) {
            if (*it != 7) {
                token.push_back(static_cast<char>(*it));
                continue;
            }

            const auto escaped = std::next(it);
            if (escaped != end && (*escaped == 7 || *escaped == 8)) {
                token.push_back(static_cast<char>(*escaped == 7 ? 7 : 0));
                it = escaped;
            } else {
                // Files written by the original format used a lone byte 7 for NUL.
                token.push_back('\0');
            }
        }
        vocabulary.push_back(std::move(token));
    }
    if (vocabulary.size() != static_cast<std::size_t>(config_.vocab_size)) {
        throw std::runtime_error("Tokenizer vocabulary size does not match model config");
    }
    return vocabulary;
}

auto ModelFile::LoadTokenizerJson() const -> std::string {
    const auto json = LoadTensor<std::uint8_t>("tokenizer.json").data;
    return std::string(json.begin(), json.end());
}
