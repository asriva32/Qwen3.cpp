#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

class Model;

// Encodes with the Hugging Face tokenizers library (tokenizer_ffi/) from the
// tokenizer.json in the model file. Decodes with the model file's raw-byte
// token table, so each token can be streamed even when it ends inside a
// multi-byte character.
class Tokenizer {
public:
    explicit Tokenizer(const Model& model);
    // vocabulary[id] holds the raw bytes of token id.
    Tokenizer(std::vector<std::string> vocabulary, std::string_view tokenizer_json);
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

    // Throws std::runtime_error if text is not valid UTF-8.
    [[nodiscard]] std::vector<std::int32_t> Encode(std::string_view text) const;
    [[nodiscard]] std::string Decode(std::span<const std::int32_t> tokens) const;
    [[nodiscard]] std::string_view Token(std::int32_t id) const;
    [[nodiscard]] std::size_t VocabSize() const noexcept;

private:
    struct Library;

    std::vector<std::string> vocabulary_;
    std::unique_ptr<Library> library_;
};

[[nodiscard]] std::string FormatChatPrompt(std::string_view prompt);

#endif
