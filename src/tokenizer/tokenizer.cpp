#include "tokenizer.h"

#include <stdexcept>
#include <utility>

#include <qwen3_tokenizer_ffi.h>

namespace {

void Check(char* error) {
    if (error == nullptr) return;
    std::string message = error;
    qwen3_tokenizer_free_error(error);
    throw std::runtime_error("Tokenizer: " + message);
}

}  // namespace

struct Tokenizer::Library {
    Qwen3Tokenizer* handle = nullptr;

    Library() = default;
    Library(const Library&) = delete;
    Library& operator=(const Library&) = delete;
    ~Library() { qwen3_tokenizer_free(handle); }
};

Tokenizer::Tokenizer(std::vector<std::string> vocabulary, std::string_view tokenizer_json)
    : vocabulary_(std::move(vocabulary)), library_(std::make_unique<Library>()) {
    Check(qwen3_tokenizer_load(reinterpret_cast<const std::uint8_t*>(tokenizer_json.data()),
                               tokenizer_json.size(), &library_->handle));
}

Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

std::vector<std::int32_t> Tokenizer::Encode(std::string_view text) const {
    std::uint32_t* ids = nullptr;
    std::size_t count = 0;
    Check(qwen3_tokenizer_encode(library_->handle,
                                 reinterpret_cast<const std::uint8_t*>(text.data()),
                                 text.size(), &ids, &count));
    std::vector<std::int32_t> result(ids, ids + count);
    qwen3_tokenizer_free_ids(ids, count);
    for (const auto id : result) {
        if (id < 0 || static_cast<std::size_t>(id) >= vocabulary_.size()) {
            throw std::runtime_error("Tokenizer produced an ID outside the vocabulary");
        }
    }
    return result;
}

std::string Tokenizer::Decode(std::span<const std::int32_t> tokens) const {
    std::string result;
    for (const auto id : tokens) result.append(Token(id));
    return result;
}

std::string_view Tokenizer::Token(std::int32_t id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= vocabulary_.size()) {
        throw std::out_of_range("Token ID is outside the vocabulary");
    }
    return vocabulary_[id];
}

std::size_t Tokenizer::VocabSize() const noexcept {
    return vocabulary_.size();
}

std::string FormatChatPrompt(std::string_view prompt) {
    return "<|im_start|>user\n" + std::string(prompt) +
           "<|im_end|>\n<|im_start|>assistant\n";
}
