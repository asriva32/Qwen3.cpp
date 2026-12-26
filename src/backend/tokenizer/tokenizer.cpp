#include "tokenizer.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <iterator>
#include <limits>
#include <stdexcept>

#include "model.h"

namespace {

class JsonCursor {
public:
    explicit JsonCursor(std::string_view json) : json_(json) {}

    void SeekToKey(std::string_view key) {
        const auto marker = '"' + std::string(key) + '"';
        position_ = json_.find(marker, position_);
        if (position_ == std::string_view::npos) {
            throw std::runtime_error("Missing tokenizer JSON key: " + std::string(key));
        }
        position_ += marker.size();
        SkipWhitespace();
        Expect(':');
    }

    void SkipWhitespace() {
        while (position_ < json_.size() &&
               std::isspace(static_cast<unsigned char>(json_[position_]))) {
            ++position_;
        }
    }

    bool Consume(char value) {
        SkipWhitespace();
        if (position_ < json_.size() && json_[position_] == value) {
            ++position_;
            return true;
        }
        return false;
    }

    void Expect(char value) {
        if (!Consume(value)) {
            throw std::runtime_error("Malformed tokenizer JSON");
        }
    }

    std::int32_t Integer() {
        SkipWhitespace();
        std::int32_t value = 0;
        const auto [end, error] = std::from_chars(
            json_.data() + position_, json_.data() + json_.size(), value);
        if (error != std::errc{}) {
            throw std::runtime_error("Invalid tokenizer JSON integer");
        }
        position_ = static_cast<std::size_t>(end - json_.data());
        return value;
    }

    bool Boolean() {
        SkipWhitespace();
        for (const std::string_view literal : {"true", "false"}) {
            if (json_.substr(position_, literal.size()) == literal) {
                position_ += literal.size();
                return literal == "true";
            }
        }
        throw std::runtime_error("Invalid tokenizer JSON boolean");
    }

    // Calls member(key) for each member of an object. member must consume the
    // value and return false to stop early.
    template <typename Member>
    void Object(Member member) {
        Expect('{');
        if (Consume('}')) return;
        while (true) {
            const auto key = String();
            Expect(':');
            if (!member(key) || Consume('}')) return;
            Expect(',');
        }
    }

    // Calls element() for each element of an array. element must consume it.
    template <typename Element>
    void Array(Element element) {
        Expect('[');
        if (Consume(']')) return;
        while (true) {
            element();
            if (Consume(']')) return;
            Expect(',');
        }
    }

    void SkipValue() {
        SkipWhitespace();
        if (position_ >= json_.size()) {
            throw std::runtime_error("Truncated tokenizer JSON");
        }
        if (json_[position_] == '"') {
            String();
        } else if (json_[position_] == '{') {
            Object([this](const std::string&) { SkipValue(); return true; });
        } else if (json_[position_] == '[') {
            Array([this] { SkipValue(); });
        } else {
            while (position_ < json_.size() && json_[position_] != ',' &&
                   json_[position_] != '}' && json_[position_] != ']') {
                ++position_;
            }
        }
    }

    std::string String() {
        SkipWhitespace();
        Expect('"');
        std::string result;
        while (position_ < json_.size()) {
            const char value = json_[position_++];
            if (value == '"') return result;
            if (value != '\\') {
                result.push_back(value);
                continue;
            }
            if (position_ >= json_.size()) break;
            const char escaped = json_[position_++];
            switch (escaped) {
                case '"': result.push_back('"'); break;
                case '\\': result.push_back('\\'); break;
                case '/': result.push_back('/'); break;
                case 'b': result.push_back('\b'); break;
                case 'f': result.push_back('\f'); break;
                case 'n': result.push_back('\n'); break;
                case 'r': result.push_back('\r'); break;
                case 't': result.push_back('\t'); break;
                case 'u': AppendUnicodeEscape(result); break;
                default: throw std::runtime_error("Invalid tokenizer JSON escape");
            }
        }
        throw std::runtime_error("Unterminated tokenizer JSON string");
    }

private:
    static int Hex(char value) {
        if (value >= '0' && value <= '9') return value - '0';
        if (value >= 'a' && value <= 'f') return value - 'a' + 10;
        if (value >= 'A' && value <= 'F') return value - 'A' + 10;
        throw std::runtime_error("Invalid tokenizer Unicode escape");
    }

    std::uint32_t UnicodeEscape() {
        if (position_ + 4 > json_.size()) {
            throw std::runtime_error("Truncated tokenizer Unicode escape");
        }
        std::uint32_t codepoint = 0;
        for (int i = 0; i < 4; ++i) codepoint = codepoint * 16 + Hex(json_[position_++]);
        return codepoint;
    }

    static void AppendUtf8(std::string& output, std::uint32_t codepoint) {
        if (codepoint <= 0x7f) {
            output.push_back(static_cast<char>(codepoint));
        } else if (codepoint <= 0x7ff) {
            output.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
            output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
        } else if (codepoint <= 0xffff) {
            output.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
            output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
            output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
        } else {
            output.push_back(static_cast<char>(0xf0 | (codepoint >> 18)));
            output.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f)));
            output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
            output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
        }
    }

    void AppendUnicodeEscape(std::string& output) {
        auto codepoint = UnicodeEscape();
        if (codepoint >= 0xd800 && codepoint <= 0xdbff &&
            position_ + 6 <= json_.size() && json_[position_] == '\\' &&
            json_[position_ + 1] == 'u') {
            position_ += 2;
            const auto low = UnicodeEscape();
            if (low < 0xdc00 || low > 0xdfff) {
                throw std::runtime_error("Invalid tokenizer surrogate pair");
            }
            codepoint = 0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00);
        }
        AppendUtf8(output, codepoint);
    }

    std::string_view json_;
    std::size_t position_ = 0;
};

std::vector<std::string> LoadVocabulary(const Model& model) {
    const auto bytes = model.LoadTensor<std::uint8_t>("tokenizer.tokens").data;
    const auto offsets = model.LoadTensor<std::int32_t>("tokenizer.offsets").data;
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
    return vocabulary;
}

std::uint32_t NextCodepoint(std::string_view text, std::size_t& offset) {
    const auto first = static_cast<std::uint8_t>(text[offset++]);
    if (first < 0x80) return first;
    int continuation_count = 0;
    std::uint32_t codepoint = 0;
    if ((first & 0xe0) == 0xc0) {
        continuation_count = 1;
        codepoint = first & 0x1f;
    } else if ((first & 0xf0) == 0xe0) {
        continuation_count = 2;
        codepoint = first & 0x0f;
    } else if ((first & 0xf8) == 0xf0) {
        continuation_count = 3;
        codepoint = first & 0x07;
    } else {
        throw std::runtime_error("Invalid UTF-8 in tokenizer merge table");
    }
    for (int i = 0; i < continuation_count; ++i) {
        if (offset >= text.size()) {
            throw std::runtime_error("Truncated UTF-8 in tokenizer merge table");
        }
        const auto byte = static_cast<std::uint8_t>(text[offset++]);
        if ((byte & 0xc0) != 0x80) {
            throw std::runtime_error("Invalid UTF-8 continuation byte");
        }
        codepoint = (codepoint << 6) | (byte & 0x3f);
    }
    return codepoint;
}

std::array<int, 512> ByteDecoder() {
    std::array<int, 512> decoder;
    decoder.fill(-1);
    std::array<bool, 256> direct{};
    for (int byte = 33; byte <= 126; ++byte) direct[byte] = true;
    for (int byte = 161; byte <= 172; ++byte) direct[byte] = true;
    for (int byte = 174; byte <= 255; ++byte) direct[byte] = true;
    for (int byte = 0; byte < 256; ++byte) {
        if (direct[byte]) decoder[byte] = byte;
    }
    int extra = 0;
    for (int byte = 0; byte < 256; ++byte) {
        if (!direct[byte]) decoder[256 + extra++] = byte;
    }
    return decoder;
}

std::string DecodeByteAlphabet(std::string_view encoded) {
    static const auto decoder = ByteDecoder();
    std::string result;
    for (std::size_t offset = 0; offset < encoded.size();) {
        const auto codepoint = NextCodepoint(encoded, offset);
        if (codepoint >= decoder.size() || decoder[codepoint] < 0) {
            throw std::runtime_error("Unexpected symbol in tokenizer merge table");
        }
        result.push_back(static_cast<char>(decoder[codepoint]));
    }
    return result;
}

std::vector<Tokenizer::Merge> LoadMerges(const Model& model) {
    const auto json_bytes = model.LoadTensor<std::uint8_t>("tokenizer.json").data;
    const std::string_view json(
        reinterpret_cast<const char*>(json_bytes.data()), json_bytes.size());
    JsonCursor cursor(json);
    cursor.SeekToKey("merges");
    cursor.Expect('[');

    std::vector<Tokenizer::Merge> merges;
    while (true) {
        if (cursor.Consume(']')) break;
        cursor.Expect('[');
        auto left = DecodeByteAlphabet(cursor.String());
        cursor.Expect(',');
        auto right = DecodeByteAlphabet(cursor.String());
        cursor.Expect(']');
        merges.emplace_back(std::move(left), std::move(right));
        if (cursor.Consume(']')) break;
        cursor.Expect(',');
    }
    return merges;
}

struct AddedToken {
    std::string content;
    std::int32_t id = -1;
    bool normalized = false;
};

// Tokens listed under added_tokens (control tokens such as <|im_end|>, and also
// <think> or <tool_call>, which are not flagged "special") are matched whole.
// Returns nothing if the list is absent. As in Hugging Face, tokens with
// normalized=false are matched in the raw input first and tokens with
// normalized=true (the default for tokens added with add_tokens()) in the
// normalized text between them. lstrip, rstrip and single_word change what a
// token matches; they are not supported and are an error naming the token
// rather than a silent ID mismatch. Qwen3 sets none of them.
std::vector<AddedToken> LoadAddedTokens(const Model& model) {
    const auto json_bytes = model.LoadTensor<std::uint8_t>("tokenizer.json").data;
    JsonCursor cursor(std::string_view(
        reinterpret_cast<const char*>(json_bytes.data()), json_bytes.size()));

    std::vector<AddedToken> added;
    cursor.Object([&](const std::string& key) {
        if (key != "added_tokens") {
            cursor.SkipValue();
            return true;
        }
        cursor.Array([&] {
            AddedToken token;
            std::vector<std::string> unsupported;
            cursor.Object([&](const std::string& field) {
                if (field == "content") {
                    token.content = cursor.String();
                } else if (field == "id") {
                    token.id = cursor.Integer();
                } else if (field == "normalized") {
                    token.normalized = cursor.Boolean();
                } else if (field == "lstrip" || field == "rstrip" || field == "single_word") {
                    if (cursor.Boolean()) unsupported.push_back(field);
                } else {
                    cursor.SkipValue();
                }
                return true;
            });
            if (token.content.empty() || token.id < 0 ||
                token.id >= model.GetConfig()->vocab_size) {
                throw std::runtime_error("Invalid added token in tokenizer JSON");
            }
            if (!unsupported.empty()) {
                throw std::runtime_error(
                    "Unsupported option " + unsupported.front() + "=true on added token \"" +
                    token.content + "\" in tokenizer JSON");
            }
            added.push_back(std::move(token));
        });
        return false;
    });
    return added;
}

void SortLongestFirst(std::vector<std::pair<std::string, std::int32_t>>& tokens) {
    std::stable_sort(tokens.begin(), tokens.end(), [](const auto& a, const auto& b) {
        return a.first.size() > b.first.size();
    });
}

// Splits text at whole-token matches: leftmost first, and the longest at equal
// offsets since tokens is sorted longest first. Calls on_text for each (possibly
// empty) stretch between matches and on_token with the ID of each match.
template <typename OnText, typename OnToken>
void SplitOnTokens(std::string_view text,
                   const std::vector<std::pair<std::string, std::int32_t>>& tokens,
                   OnText on_text, OnToken on_token) {
    // Next occurrence of each token at or after the last search start. Only
    // occurrences that fall behind the current offset are searched again.
    std::vector<std::size_t> next(tokens.size(), 0);
    std::vector<bool> searched(tokens.size(), false);
    for (std::size_t offset = 0; offset < text.size();) {
        auto match_offset = std::string_view::npos;
        const std::pair<std::string, std::int32_t>* match = nullptr;
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            if (!searched[i] || next[i] < offset) {
                next[i] = text.find(tokens[i].first, offset);
                searched[i] = true;
            }
            if (next[i] < match_offset) {
                match_offset = next[i];
                match = &tokens[i];
            }
        }
        if (match == nullptr) {
            on_text(text.substr(offset));
            return;
        }
        on_text(text.substr(offset, match_offset - offset));
        on_token(match->second);
        offset = match_offset + match->first.size();
    }
}

// Character classes of the pre-tokenizer regex: \p{L}, \p{N} and \s.
enum class CharClass : std::uint8_t { kOther, kLetter, kNumber, kSpace };

#include "unicode_tables.inc"

// Bytes that are not valid UTF-8 cannot reach the Hugging Face tokenizer (it
// takes Rust strings). Here each such byte becomes one unit of its own, outside
// the Unicode range: it is left unchanged by NFC and counts as punctuation.
constexpr std::uint32_t kInvalidByte = 0x110000;

std::uint32_t DecodeUtf8(std::string_view text, std::size_t& offset) {
    const auto first = static_cast<std::uint8_t>(text[offset]);
    if (first < 0x80) {
        ++offset;
        return first;
    }
    int length = 0;
    std::uint32_t code_point = 0;
    std::uint32_t minimum = 0;
    if (first >= 0xc2 && first <= 0xdf) {
        length = 2;
        code_point = first & 0x1f;
        minimum = 0x80;
    } else if ((first & 0xf0) == 0xe0) {
        length = 3;
        code_point = first & 0x0f;
        minimum = 0x800;
    } else if (first >= 0xf0 && first <= 0xf4) {
        length = 4;
        code_point = first & 0x07;
        minimum = 0x10000;
    }
    if (length == 0 || offset + length > text.size()) {
        ++offset;
        return kInvalidByte + first;
    }
    for (int i = 1; i < length; ++i) {
        const auto byte = static_cast<std::uint8_t>(text[offset + i]);
        if ((byte & 0xc0) != 0x80) {
            ++offset;
            return kInvalidByte + first;
        }
        code_point = (code_point << 6) | (byte & 0x3f);
    }
    if (code_point < minimum || code_point > 0x10ffff ||
        (code_point >= 0xd800 && code_point <= 0xdfff)) {
        ++offset;
        return kInvalidByte + first;
    }
    offset += length;
    return code_point;
}

void AppendUtf8(std::string& output, std::uint32_t code_point) {
    if (code_point >= kInvalidByte) {
        output.push_back(static_cast<char>(code_point - kInvalidByte));
    } else if (code_point <= 0x7f) {
        output.push_back(static_cast<char>(code_point));
    } else if (code_point <= 0x7ff) {
        output.push_back(static_cast<char>(0xc0 | (code_point >> 6)));
        output.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    } else if (code_point <= 0xffff) {
        output.push_back(static_cast<char>(0xe0 | (code_point >> 12)));
        output.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    } else {
        output.push_back(static_cast<char>(0xf0 | (code_point >> 18)));
        output.push_back(static_cast<char>(0x80 | ((code_point >> 12) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | ((code_point >> 6) & 0x3f)));
        output.push_back(static_cast<char>(0x80 | (code_point & 0x3f)));
    }
}

// Finds the entry of a table sorted by first whose [first, last] holds
// code_point.
template <typename Range, std::size_t N>
const Range* FindRange(const std::array<Range, N>& table, std::uint32_t code_point) {
    const auto it = std::upper_bound(
        table.begin(), table.end(), code_point,
        [](std::uint32_t value, const Range& range) { return value < range.first; });
    if (it == table.begin()) return nullptr;
    const auto& range = *std::prev(it);
    return code_point <= range.last ? &range : nullptr;
}

CharClass Classify(std::uint32_t code_point) {
    if (code_point < 0x80) {
        if ((code_point >= 'a' && code_point <= 'z') || (code_point >= 'A' && code_point <= 'Z')) {
            return CharClass::kLetter;
        }
        if (code_point >= '0' && code_point <= '9') return CharClass::kNumber;
        if (code_point == ' ' || (code_point >= '\t' && code_point <= '\r')) {
            return CharClass::kSpace;
        }
        return CharClass::kOther;
    }
    const auto* range = FindRange(kClassRanges, code_point);
    return range == nullptr ? CharClass::kOther : range->value;
}

// -- NFC (Unicode Standard Annex #15) --

constexpr std::uint32_t kHangulSBase = 0xac00;
constexpr std::uint32_t kHangulLBase = 0x1100;
constexpr std::uint32_t kHangulVBase = 0x1161;
constexpr std::uint32_t kHangulTBase = 0x11a7;
constexpr std::uint32_t kHangulLCount = 19;
constexpr std::uint32_t kHangulVCount = 21;
constexpr std::uint32_t kHangulTCount = 28;
constexpr std::uint32_t kHangulNCount = kHangulVCount * kHangulTCount;
constexpr std::uint32_t kHangulSCount = kHangulLCount * kHangulNCount;

std::uint8_t CombiningClass(std::uint32_t code_point) {
    if (code_point < 0x300) return 0;
    const auto* range = FindRange(kCombiningRanges, code_point);
    return range == nullptr ? 0 : range->value;
}

void Decompose(std::uint32_t code_point, std::vector<std::uint32_t>& out) {
    if (code_point >= kHangulSBase && code_point < kHangulSBase + kHangulSCount) {
        const auto index = code_point - kHangulSBase;
        out.push_back(kHangulLBase + index / kHangulNCount);
        out.push_back(kHangulVBase + (index % kHangulNCount) / kHangulTCount);
        if (index % kHangulTCount != 0) out.push_back(kHangulTBase + index % kHangulTCount);
        return;
    }
    const auto it = std::lower_bound(
        kDecompositions.begin(), kDecompositions.end(), code_point,
        [](const Decomposition& entry, std::uint32_t value) { return entry.code_point < value; });
    if (code_point < 0xc0 || it == kDecompositions.end() || it->code_point != code_point) {
        out.push_back(code_point);
        return;
    }
    Decompose(it->first, out);
    if (it->second != 0) Decompose(it->second, out);
}

// The primary composite of first and second, or 0 if there is none.
std::uint32_t Compose(std::uint32_t first, std::uint32_t second) {
    if (first >= kHangulLBase && first < kHangulLBase + kHangulLCount &&
        second >= kHangulVBase && second < kHangulVBase + kHangulVCount) {
        return kHangulSBase +
               ((first - kHangulLBase) * kHangulVCount + (second - kHangulVBase)) * kHangulTCount;
    }
    if (first >= kHangulSBase && first < kHangulSBase + kHangulSCount &&
        (first - kHangulSBase) % kHangulTCount == 0 &&
        second > kHangulTBase && second < kHangulTBase + kHangulTCount) {
        return first + (second - kHangulTBase);
    }
    const auto it = std::lower_bound(
        kCompositions.begin(), kCompositions.end(), std::pair{first, second},
        [](const Composition& entry, const std::pair<std::uint32_t, std::uint32_t>& value) {
            return std::pair{entry.first, entry.second} < value;
        });
    if (it == kCompositions.end() || it->first != first || it->second != second) return 0;
    return it->composite;
}

std::string NormalizeNfc(std::string_view text) {
    if (std::all_of(text.begin(), text.end(),
                    [](char byte) { return static_cast<unsigned char>(byte) < 0x80; })) {
        return std::string(text);
    }

    // Canonical decomposition.
    std::vector<std::uint32_t> code_points;
    code_points.reserve(text.size());
    for (std::size_t offset = 0; offset < text.size();) {
        Decompose(DecodeUtf8(text, offset), code_points);
    }

    // Canonical ordering: stable sort of each run of non-starters by class.
    for (std::size_t start = 0; start < code_points.size();) {
        if (CombiningClass(code_points[start]) == 0) {
            ++start;
            continue;
        }
        auto end = start;
        while (end < code_points.size() && CombiningClass(code_points[end]) != 0) ++end;
        std::stable_sort(
            code_points.begin() + static_cast<std::ptrdiff_t>(start),
            code_points.begin() + static_cast<std::ptrdiff_t>(end),
            [](std::uint32_t a, std::uint32_t b) { return CombiningClass(a) < CombiningClass(b); });
        start = end;
    }

    // Canonical composition. A character combines with the last starter unless
    // a character between them has a class of 0 or at least its own.
    std::vector<std::uint32_t> composed;
    composed.reserve(code_points.size());
    std::size_t starter = 0;
    int last_class = -1;  // No starter yet.
    for (const auto code_point : code_points) {
        const int code_class = CombiningClass(code_point);
        if (last_class != -1 && (last_class < code_class || last_class == 0) &&
            (last_class != 0 || starter + 1 == composed.size())) {
            if (const auto composite = Compose(composed[starter], code_point); composite != 0) {
                composed[starter] = composite;
                continue;
            }
        }
        if (code_class == 0) {
            starter = composed.size();
            last_class = 0;
        } else if (last_class != -1) {
            last_class = code_class;
        }
        composed.push_back(code_point);
    }

    std::string result;
    result.reserve(text.size());
    for (const auto code_point : composed) AppendUtf8(result, code_point);
    return result;
}

// -- Pre-tokenization --

// Splits text as the Qwen pre-tokenizer regex does:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
//    ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string_view> PreTokenize(std::string_view text) {
    struct Unit {
        std::size_t offset;
        std::uint32_t code_point;
        CharClass value;
    };
    std::vector<Unit> units;
    units.reserve(text.size() + 1);
    for (std::size_t offset = 0; offset < text.size();) {
        const auto start = offset;
        const auto code_point = DecodeUtf8(text, offset);
        units.push_back({start, code_point, Classify(code_point)});
    }
    const auto count = units.size();
    units.push_back({text.size(), 0, CharClass::kOther});

    const auto is = [&](std::size_t i, CharClass value) {
        return i < count && units[i].value == value;
    };
    const auto is_letter = [&](std::size_t i) { return is(i, CharClass::kLetter); };
    const auto is_number = [&](std::size_t i) { return is(i, CharClass::kNumber); };
    const auto is_space = [&](std::size_t i) { return is(i, CharClass::kSpace); };
    const auto is_other = [&](std::size_t i) { return is(i, CharClass::kOther); };
    const auto is_newline = [&](std::size_t i) {
        return i < count && (units[i].code_point == '\r' || units[i].code_point == '\n');
    };
    // Case-insensitive contractions. Under Unicode case folding, U+017F LATIN
    // SMALL LETTER LONG S also matches s.
    const auto contraction_length = [&](std::size_t i) -> std::size_t {
        if (units[i].code_point != '\'') return 0;
        static constexpr std::array<std::string_view, 7> contractions{
            "s", "t", "re", "ve", "m", "ll", "d"};
        for (const auto contraction : contractions) {
            auto matches = i + contraction.size() < count;
            for (std::size_t k = 0; matches && k < contraction.size(); ++k) {
                auto code_point = units[i + 1 + k].code_point;
                if (code_point >= 'A' && code_point <= 'Z') code_point += 'a' - 'A';
                if (code_point == 0x17f) code_point = 's';
                matches = code_point == static_cast<std::uint32_t>(contraction[k]);
            }
            if (matches) return contraction.size() + 1;
        }
        return 0;
    };

    std::vector<std::string_view> pieces;
    for (std::size_t start = 0; start < count;) {
        auto end = start;
        if (const auto contraction = contraction_length(start); contraction != 0) {
            end += contraction;
        } else if (is_letter(start) ||
                   (!is_newline(start) && !is_number(start) && is_letter(start + 1))) {
            if (!is_letter(start)) ++end;
            while (is_letter(end)) ++end;
        } else if (is_number(start)) {
            ++end;
        } else if (is_other(start) || (units[start].code_point == ' ' && is_other(start + 1))) {
            if (!is_other(start)) ++end;
            while (is_other(end)) ++end;
            while (is_newline(end)) ++end;
        } else {
            auto whitespace_end = end;
            auto last_newline = count;
            while (is_space(whitespace_end)) {
                if (is_newline(whitespace_end)) last_newline = whitespace_end;
                ++whitespace_end;
            }
            if (last_newline != count) {
                end = last_newline + 1;
            } else if (whitespace_end < count && whitespace_end - end > 1) {
                end = whitespace_end - 1;
            } else {
                end = whitespace_end;
            }
        }
        if (end == start) ++end;
        pieces.push_back(text.substr(units[start].offset, units[end].offset - units[start].offset));
        start = end;
    }
    return pieces;
}

}  // namespace

Tokenizer::Tokenizer(const Model& model)
    : Tokenizer(LoadVocabulary(model), LoadMerges(model)) {
    if (VocabSize() != static_cast<std::size_t>(model.GetConfig()->vocab_size)) {
        throw std::runtime_error("Tokenizer vocabulary size does not match model config");
    }
    if (auto added = LoadAddedTokens(model); !added.empty()) {
        special_tokens_.clear();
        for (auto& token : added) {
            if (token.normalized) {
                // Matched in normalized text, so normalized like it.
                normalized_tokens_.emplace_back(NormalizeNfc(token.content), token.id);
            } else {
                special_tokens_.emplace_back(std::move(token.content), token.id);
            }
        }
        SortLongestFirst(special_tokens_);
        SortLongestFirst(normalized_tokens_);
    }
}

Tokenizer::Tokenizer(std::vector<std::string> vocabulary, std::vector<Merge> merges)
    : vocabulary_(std::move(vocabulary)) {
    Initialize(std::move(merges));
}

std::size_t Tokenizer::PairHash::operator()(const Merge& pair) const noexcept {
    const auto left = std::hash<std::string>{}(pair.first);
    const auto right = std::hash<std::string>{}(pair.second);
    return left ^ (right + 0x9e3779b97f4a7c15ULL + (left << 6) + (left >> 2));
}

void Tokenizer::Initialize(std::vector<Merge> merges) {
    for (std::size_t id = 0; id < vocabulary_.size(); ++id) {
        if (!vocabulary_[id].empty()) {
            token_ids_.try_emplace(vocabulary_[id], static_cast<std::int32_t>(id));
        }
        if (vocabulary_[id].starts_with("<|") && vocabulary_[id].ends_with("|>")) {
            special_tokens_.emplace_back(vocabulary_[id], static_cast<std::int32_t>(id));
        }
    }
    SortLongestFirst(special_tokens_);
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        merge_ranks_.try_emplace(std::move(merges[rank]), rank);
    }
}

void Tokenizer::EncodePiece(std::string_view piece, std::vector<std::int32_t>& out) const {
    std::vector<std::string> symbols;
    symbols.reserve(piece.size());
    for (const char byte : piece) symbols.emplace_back(1, byte);

    while (symbols.size() > 1) {
        auto best_rank = std::numeric_limits<std::size_t>::max();
        Merge best_pair;
        for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
            const auto rank = merge_ranks_.find({symbols[i], symbols[i + 1]});
            if (rank != merge_ranks_.end() && rank->second < best_rank) {
                best_rank = rank->second;
                best_pair = rank->first;
            }
        }
        if (best_rank == std::numeric_limits<std::size_t>::max()) break;

        std::vector<std::string> merged;
        merged.reserve(symbols.size());
        for (std::size_t i = 0; i < symbols.size();) {
            if (i + 1 < symbols.size() && symbols[i] == best_pair.first &&
                symbols[i + 1] == best_pair.second) {
                merged.push_back(symbols[i] + symbols[i + 1]);
                i += 2;
            } else {
                merged.push_back(std::move(symbols[i++]));
            }
        }
        symbols = std::move(merged);
    }

    for (const auto& symbol : symbols) {
        const auto token = token_ids_.find(symbol);
        if (token == token_ids_.end()) {
            throw std::runtime_error("BPE produced a symbol absent from the vocabulary");
        }
        out.push_back(token->second);
    }
}

void Tokenizer::EncodeOrdinary(std::string_view text, std::vector<std::int32_t>& out) const {
    // Normalized per segment between the normalized=false added tokens, as
    // Hugging Face does. Added tokens with normalized=true are matched in the
    // normalized text; the pieces around them are pre-tokenized separately.
    const auto normalized = NormalizeNfc(text);
    SplitOnTokens(
        normalized, normalized_tokens_,
        [&](std::string_view part) {
            for (const auto piece : PreTokenize(part)) EncodePiece(piece, out);
        },
        [&](std::int32_t id) { out.push_back(id); });
}

std::vector<std::int32_t> Tokenizer::Encode(std::string_view text) const {
    std::vector<std::int32_t> result;
    SplitOnTokens(
        text, special_tokens_,
        [&](std::string_view part) { EncodeOrdinary(part, result); },
        [&](std::int32_t id) { result.push_back(id); });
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
