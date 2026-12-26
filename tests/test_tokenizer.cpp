// Encodes each committed text and compares the IDs with the ones the Hugging
// Face tokenizer produced (tests/tokenizer/generate_fixture.py).
//
// Usage: qwen3_tokenizer_tests MODEL CASES
// Each line of CASES is the UTF-8 text in hex, then the expected IDs.
//
// Or: qwen3_tokenizer_tests --unsupported-options MODEL SCRATCH_FILE
// Sets lstrip, rstrip and single_word in turn on the added token <custom> of
// MODEL, written to SCRATCH_FILE, and expects loading to fail naming the token.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "model.h"
#include "tokenizer.h"

namespace {

int CheckUnsupportedOptions(const char* model_path, const char* scratch_path) {
    std::ifstream in(model_path, std::ios::binary);
    const std::string original{std::istreambuf_iterator<char>(in), {}};
    const auto token = original.find(R"("content":"<custom>")");
    if (token == std::string::npos) {
        std::cout << "FAIL: no added token <custom> in " << model_path << '\n';
        return 1;
    }
    int failures = 0;
    for (const std::string option : {"lstrip", "rstrip", "single_word"}) {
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

        const std::string expected = "Unsupported option " + option +
            "=true on added token \"<custom>\" in tokenizer JSON";
        try {
            const Model model(scratch_path, 1);
            const Tokenizer tokenizer(model);
            std::cout << "FAIL " << option << ": loaded without an error\n";
            ++failures;
        } catch (const std::exception& error) {
            if (error.what() == expected) {
                std::cout << "ok   " << option << ": " << error.what() << '\n';
            } else {
                std::cout << "FAIL " << option << ": wrong error: " << error.what() << '\n';
                ++failures;
            }
        }
    }
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "--unsupported-options") {
        return CheckUnsupportedOptions(argv[2], argv[3]);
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

        // Bytes that are not UTF-8 never reach the reference tokenizer; they
        // must still encode without error and decode back unchanged.
        for (const std::string text : {"\xff", "a\xc3", "\xc3(x", "\xe2\x82 \xed\xa0\x80",
                                       "\xf4\x90\x80\x80'\x80", "\xc0\xaf\xf0\x9f\x98"}) {
            const auto ids = tokenizer.Encode(text);
            if (tokenizer.Decode(ids) != text) {
                std::cout << "FAIL: invalid UTF-8 does not round-trip\n";
                ++failures;
            }
        }
        return cases > 0 && failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
