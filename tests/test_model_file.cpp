// Usage: qwen3_model_file_tests tests/parity/tiny.qwen3model SCRATCH_FILE
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "model.h"

namespace {

struct Record {
    std::string name;
    std::uint32_t dtype = 0;
    std::vector<std::uint64_t> shape;
    std::uint64_t byte_size = 0;
    std::string payload;
};

struct File {
    std::string metadata;
    std::vector<Record> records;

    Record& Find(const std::string& name) {
        const auto it = std::ranges::find(records, name, &Record::name);
        if (it == records.end()) throw std::runtime_error("no tensor " + name + " in test model");
        return *it;
    }
};

class Reader {
public:
    explicit Reader(std::string data) : data_(std::move(data)) {}

    template <typename T>
    T Value() {
        T value;
        std::memcpy(&value, Bytes(sizeof(T)).data(), sizeof(T));
        return value;
    }

    std::string Bytes(std::size_t size) {
        if (size > data_.size() - pos_) throw std::runtime_error("test model is truncated");
        pos_ += size;
        return data_.substr(pos_ - size, size);
    }

private:
    std::string data_;
    std::size_t pos_ = 0;
};

const char kHeader[] = "QWEN3CP\0\1\0\0\0";
constexpr std::size_t kHeaderSize = sizeof(kHeader) - 1;

File Read(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    Reader reader{std::string(std::istreambuf_iterator<char>(in), {})};
    if (reader.Bytes(kHeaderSize) != std::string(kHeader, kHeaderSize)) {
        throw std::runtime_error("unexpected test model header");
    }
    File file;
    file.metadata = reader.Bytes(reader.Value<std::uint64_t>());
    const auto count = reader.Value<std::uint64_t>();
    for (std::uint64_t i = 0; i < count; ++i) {
        Record record;
        record.name = reader.Bytes(reader.Value<std::uint32_t>());
        record.dtype = reader.Value<std::uint32_t>();
        record.shape.resize(reader.Value<std::uint32_t>());
        for (auto& dim : record.shape) dim = reader.Value<std::uint64_t>();
        record.byte_size = reader.Value<std::uint64_t>();
        record.payload = reader.Bytes(record.byte_size);
        file.records.push_back(std::move(record));
    }
    return file;
}

void Write(const File& file, const std::string& path) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const auto put = [&](auto value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    out.write(kHeader, kHeaderSize);
    put(static_cast<std::uint64_t>(file.metadata.size()));
    out << file.metadata;
    put(static_cast<std::uint64_t>(file.records.size()));
    for (const auto& record : file.records) {
        put(static_cast<std::uint32_t>(record.name.size()));
        out << record.name;
        put(record.dtype);
        put(static_cast<std::uint32_t>(record.shape.size()));
        for (const auto dim : record.shape) put(dim);
        put(record.byte_size);
        out << record.payload;
    }
}

int failures = 0;

std::vector<std::int32_t> Greedy(const std::string& path) {
    Model model(path, 16);
    return model.Generate({5, 17, 42}, 4, /*stop_on_eos=*/false, /*temperature=*/0.0f).tokens;
}

void ExpectRejected(const std::string& name, const File& original, const std::string& scratch,
                    const std::function<void(File&)>& change,
                    const std::vector<std::string>& expected, std::uintmax_t cut = 0) {
    std::cout << name << ": " << std::flush;
    File file = original;
    change(file);
    Write(file, scratch);
    std::filesystem::resize_file(scratch, std::filesystem::file_size(scratch) - cut);
    try {
        Model model(scratch, 16);
        std::cout << "FAIL, accepted\n";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        const bool all = std::ranges::all_of(expected, [&](const std::string& part) {
            return message.find(part) != std::string::npos;
        });
        if (all) {
            std::cout << "ok\n";
            return;
        }
        std::cout << "FAIL, wrong message: " << message << '\n';
    } catch (const std::exception& error) {
        std::cout << "FAIL, wrong exception: " << error.what() << '\n';
    }
    ++failures;
}

void ExpectAccepted(const std::string& name, const File& original, const std::string& scratch,
                    const std::function<void(File&)>& change,
                    const std::vector<std::int32_t>& expected_tokens) {
    std::cout << name << ": " << std::flush;
    File file = original;
    change(file);
    Write(file, scratch);
    try {
        if (Greedy(scratch) == expected_tokens) {
            std::cout << "ok\n";
            return;
        }
        std::cout << "FAIL, different tokens\n";
    } catch (const std::exception& error) {
        std::cout << "FAIL, rejected: " << error.what() << '\n';
    }
    ++failures;
}

Record& Halve(Record& record) {
    record.payload.resize(record.payload.size() / 2);
    record.byte_size = record.payload.size();
    return record;
}

void Replace(std::string& text, const std::string& from, const std::string& to) {
    const auto pos = text.find(from);
    if (pos == std::string::npos) throw std::runtime_error("no " + from + " in test model");
    text.replace(pos, from.size(), to);
}

void Untie(File& file) {
    Replace(file.metadata, "\"tie_word_embeddings\":true", "\"tie_word_embeddings\":false");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: qwen3_model_file_tests MODEL SCRATCH_FILE\n";
        return 2;
    }
    const std::string scratch = argv[2];
    try {
        const File original = Read(argv[1]);
        const auto expected_tokens = Greedy(argv[1]);
        constexpr std::uint32_t kF32 = 1;

        ExpectRejected("swapped matrix dims", original, scratch, [](File& file) {
            std::ranges::reverse(file.Find("model.layers.0.attn.wq.weight").shape);
        }, {"model.layers.0.attn.wq.weight", "shape [40, 48], expected [48, 40]"});

        ExpectRejected("final norm cut in half", original, scratch, [](File& file) {
            Halve(file.Find("model.norm.weight")).shape = {20};
        }, {"model.norm.weight", "shape [20], expected [40]"});

        ExpectRejected("byte size below shape", original, scratch, [](File& file) {
            Halve(file.Find("model.norm.weight"));
        }, {"model.norm.weight", "40 bytes", "shape [40]", "needs 80"});

        ExpectRejected("truncated last tensor", original, scratch, [](File&) {},
                       {"tokenizer.offsets", "past the end of the file"}, 3);

        ExpectRejected("missing tensor", original, scratch, [](File& file) {
            std::erase_if(file.records, [](const Record& record) {
                return record.name == "model.layers.1.mlp.w2.weight";
            });
        }, {"Missing tensor model.layers.1.mlp.w2.weight", "expected shape [40, 72]"});

        ExpectRejected("20,000,000 layers in the config", original, scratch, [](File& file) {
            Replace(file.metadata, "\"n_layers\":2,", "\"n_layers\":20000000,");
        }, {"Missing tensor model.layers.2.attn.norm.weight", "expected shape [40]"});

        ExpectRejected("unknown dtype", original, scratch, [](File& file) {
            file.Find("model.layers.0.attn.wk.weight").dtype = 7;
        }, {"model.layers.0.attn.wk.weight", "unknown dtype 7"});

        ExpectRejected("f32 weight", original, scratch, [](File& file) {
            Record& norm = file.Find("model.norm.weight");
            norm.dtype = kF32;
            norm.shape = {20};
        }, {"model.norm.weight", "dtype f32, expected bf16"});

        ExpectRejected("untied without output weight", original, scratch, [](File& file) {
            Untie(file);
        }, {"Missing tensor model.output.weight", "expected shape [97, 40]"});

        ExpectAccepted("untied with output weight", original, scratch, [](File& file) {
            Untie(file);
            Record output = file.Find("model.embed.weight");
            output.name = "model.output.weight";
            file.records.push_back(std::move(output));
        }, expected_tokens);

        ExpectAccepted("extra tensors", original, scratch, [](File& file) {
            file.records.push_back({"model.extra.scale", kF32, {3}, 12, std::string(12, '\1')});
            Record output = file.Find("model.embed.weight");
            output.name = "model.output.weight";
            std::ranges::fill(output.payload, '\0');
            file.records.push_back(std::move(output));
        }, expected_tokens);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
