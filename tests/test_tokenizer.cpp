// Encodes each committed text and compares the IDs with the ones the Hugging
// Face tokenizer produced (tests/tokenizer/generate_fixture.py).
//
// Usage: qwen3_tokenizer_tests MODEL CASES
// Each line of CASES is the UTF-8 text in hex, then the expected IDs.
//
// Or: qwen3_tokenizer_tests --token-options MODEL SCRATCH_FILE
// Sets lstrip, rstrip and single_word in turn on the added token <custom> of
// MODEL, written to SCRATCH_FILE, and compares the IDs with the ones from
// tests/tokenizer/token_options.py (tokenizers 0.23.2).
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "model.h"
#include "tokenizer.h"

namespace {

int CheckTokenOptions(const char* model_path, const char* scratch_path) {
    std::ifstream in(model_path, std::ios::binary);
    const std::string original{std::istreambuf_iterator<char>(in), {}};
    const auto token = original.find(R"("content":"<custom>")");
    if (token == std::string::npos) {
        std::cout << "FAIL: no added token <custom> in " << model_path << '\n';
        return 1;
    }
    // From tests/tokenizer/token_options.py.
    const std::string text = "a <custom> b<custom>c <custom>";
    const std::vector<std::pair<std::string, std::vector<std::int32_t>>> cases{
        {"lstrip", {64, 358, 220, 65, 358, 66, 358}},
        {"rstrip", {64, 220, 358, 65, 358, 66, 220, 358}},
        {"single_word", {64, 220, 358, 220, 65, 27, 302, 29, 66, 220, 358}},
    };
    int failures = 0;
    for (const auto& [option, expected] : cases) {
        // "true " has the length of "false", so no offsets in the file move.
        const auto field = original.find('"' + option + "\":false", token);
        if (field == std::string::npos) {
            std::cout << "FAIL " << option << ": field not found\n";
            ++failures;
            continue;
        }
        auto patched = original;
        patched.replace(field + option.size() + 3, 5, "true ");
        std::ofstream(scratch_path, std::ios::binary | std::ios::trunc) << patched;

        const Model model(scratch_path, 1);
        const Tokenizer tokenizer(model);
        if (tokenizer.Encode(text) == expected) {
            std::cout << "ok   " << option << '\n';
        } else {
            std::cout << "FAIL " << option << ": IDs differ from Hugging Face\n";
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "--token-options") {
        try {
            return CheckTokenOptions(argv[2], argv[3]);
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc != 3) {
        std::cerr << "usage: qwen3_tokenizer_tests MODEL CASES\n";
        return 2;
    }
    try {
        const Model model(argv[1], 1);
        const Tokenizer tokenizer(model);
        std::ifstream in(argv[2]);
        std::string line;
        int cases = 0;
        int failures = 0;
        while (std::getline(in, line)) {
            std::istringstream fields(line);
            std::string hex;
            fields >> hex;
            std::string text;
            for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
                text.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
            }
            std::vector<std::int32_t> expected;
            for (std::int32_t id; fields >> id;) expected.push_back(id);
            ++cases;
            const auto actual = tokenizer.Encode(text);
            if (actual == expected) continue;
            if (++failures > 10) continue;
            std::cout << "FAIL case " << cases << " \"" << text << "\"\n  expected:";
            for (const auto id : expected) std::cout << ' ' << id;
            std::cout << "\n  got:     ";
            for (const auto id : actual) std::cout << ' ' << id;
            std::cout << '\n';
        }
        std::cout << cases - failures << " of " << cases << " cases match\n";

        // Hugging Face takes only UTF-8 text: other bytes must give a C++
        // exception, not an abort in the Rust code.
        for (const std::string text : {"\xff", "a\xc3", "\xc3(x", "\xe2\x82 \xed\xa0\x80",
                                       "\xf4\x90\x80\x80'\x80", "\xc0\xaf\xf0\x9f\x98"}) {
            try {
                (void)tokenizer.Encode(text);
                std::cout << "FAIL: invalid UTF-8 was accepted\n";
                ++failures;
            } catch (const std::runtime_error&) {
            }
        }
        return cases > 0 && failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
