#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

class ModelFile;

// Decodes from the model file's token bytes, not the library, so a token that
// ends inside a character (split emoji) still streams correctly.
class Tokenizer {
public:
    explicit Tokenizer(const ModelFile& file);
    // vocabulary[id] holds raw bytes, not byte-level BPE strings.
    Tokenizer(std::vector<std::string> vocabulary, std::string_view tokenizer_json);
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;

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
