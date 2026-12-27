#include "model_file.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>


namespace {

constexpr char kMagic[8] = {'Q', 'W', 'E', 'N', '3', 'C', 'P', '\0'};
constexpr std::uint32_t kVersion = 1;

template <typename T>
auto ReadValue(std::istream& in) -> T {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        throw std::runtime_error("Unexpected end of Qwen3.bin");
    }
    return value;
}

auto ReadString(std::istream& in, std::size_t size) -> std::string {
    std::string value(static_cast<size_t>(size), '\0');
    in.read(value.data(), static_cast<std::streamsize>(value.size()));
    if (!in) {
        throw std::runtime_error("Unexpected end of Qwen3.bin while reading string");
    }
    return value;
}

auto SkipBytes(std::istream& in, size_t bytes) -> void {
    in.seekg(static_cast<std::streamoff>(bytes), std::ios::cur);
    if (!in) {
        throw std::runtime_error("Unexpected end of Qwen3.bin while skipping tensor payload");
    }
}

auto DTypeSize(TensorDType dtype) -> size_t {
    switch (dtype) {
        case TensorDType::Float32:
            return 4;
        case TensorDType::Int32:
            return 4;
        case TensorDType::BFloat16:
            return 2;
        case TensorDType::UInt8:
            return 1;
    }
    std::unreachable();
}

auto IsKnownDType(TensorDType dtype) -> bool {
    switch (dtype) {
        case TensorDType::Float32:
        case TensorDType::BFloat16:
        case TensorDType::UInt8:
        case TensorDType::Int32:
            return true;
    }
    return false;
}

auto ShapeElementCount(const std::vector<size_t>& shape) -> size_t {
    auto count{1uz};
    for (const auto dim : shape) {
        if (dim != 0 && count > std::numeric_limits<size_t>::max() / dim) {
            throw std::runtime_error("Tensor shape element count overflow");
        }
        count *= dim;
    }
    return count;
}

auto ValidateTensorByteSize(const TensorInfo& info) -> void {
    const auto element_count = ShapeElementCount(info.shape);
    const auto dtype_size = DTypeSize(info.dtype);
    if (element_count > std::numeric_limits<size_t>::max() / dtype_size) {
        throw std::runtime_error("Tensor byte size overflow for " + info.name);
    }
    const auto expected = element_count * dtype_size;
    if (expected != info.byte_size) {
        throw std::runtime_error(
            "Tensor " + info.name + " has " + std::to_string(info.byte_size) +
            " bytes, but shape " + FormatShape(info.shape) + " needs " +
            std::to_string(expected));
    }
}

auto ReadTensorInfo(std::istream& in) -> TensorInfo {
    auto info = TensorInfo{};
    const auto name_size = ReadValue<std::uint32_t>(in);
    info.name = ReadString(in, name_size);
    info.dtype = static_cast<TensorDType>(ReadValue<std::uint32_t>(in));

    const auto ndim = ReadValue<std::uint32_t>(in);
    info.shape.reserve(ndim);
    for (auto i{0uz}; i < ndim; ++i) {
        info.shape.push_back(ReadValue<size_t>(in));
    }

    info.byte_size = ReadValue<size_t>(in);

    auto CheckedTell = [](std::istream& in) {
        const auto pos = in.tellg();
        if (pos < 0) {
            throw std::runtime_error("Failed to query input position");
        }
        return static_cast<size_t>(pos);
    };
    
    info.data_offset = CheckedTell(in);
    if (!IsKnownDType(info.dtype)) {
        throw std::runtime_error(
            "Tensor " + info.name + " has unknown dtype " +
            std::to_string(static_cast<std::uint32_t>(info.dtype)));
    }
    ValidateTensorByteSize(info);
    return info;
}

auto ValidateSupportedTensorType(const TensorInfo& info) -> void {
    auto IsTokenizerTensor = [](std::string_view name) -> bool {
        return name == "tokenizer.json" || name == "tokenizer.tokens" || name == "tokenizer.offsets";
    };

    if (IsTokenizerTensor(info.name)) {
        if (info.name == "tokenizer.json" && info.dtype == TensorDType::UInt8) {
            return;
        }
        if (info.name == "tokenizer.tokens" && info.dtype == TensorDType::UInt8) {
            return;
        }
        if (info.name == "tokenizer.offsets" && info.dtype == TensorDType::Int32) {
            return;
        }
        throw std::runtime_error("Unsupported tokenizer tensor dtype for " + info.name);
    }
}

auto ReadPayload(
    const std::string& path,
    const TensorInfo& info,
    size_t element_size
) -> std::vector<std::byte> {
    if (element_size == 0 || info.byte_size % element_size != 0) {
        throw std::runtime_error("Tensor byte size is not aligned: " + info.name);
    }

    if (info.data_offset > static_cast<size_t>(std::numeric_limits<std::streamoff>::max()) ||
        info.byte_size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("Tensor is too large to read: " + info.name);
    }

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open model file: " + path);
    }
    in.seekg(static_cast<std::streamoff>(info.data_offset), std::ios::beg);
    if (!in) {
        throw std::runtime_error("Failed to seek to tensor: " + info.name);
    }
    std::vector<std::byte> data(info.byte_size);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(info.byte_size));
    if (!in) {
        throw std::runtime_error("Failed to read tensor payload: " + info.name);
    }
    return data;
}

}  // namespace

auto FormatShape(const std::vector<size_t>& shape) -> std::string {
    std::string text = "[";
    for (auto i{0uz}; i < shape.size(); ++i) {
        text += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
    }
    return text + "]";
}

struct ModelFile::Header {
    Config config;
    std::unordered_map<std::string, TensorInfo> tensors;
};

auto ModelFile::ReadHeader(const std::string& path) -> Header {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open model file: " + path);
    }
    const auto file_size = static_cast<size_t>(std::filesystem::file_size(path));

    char magic[8] = {};
    in.read(magic, sizeof(magic));
    if (!in || !std::equal(std::begin(magic), std::end(magic), std::begin(kMagic))) {
        throw std::runtime_error("Invalid Qwen3 model file magic");
    }

    const auto version = ReadValue<std::uint32_t>(in);
    if (version != kVersion) {
        throw std::runtime_error("Unsupported Qwen3 model file version");
    }

    const auto metadata_size = ReadValue<std::size_t>(in);
    const auto metadata_json = ReadString(in, metadata_size);
    Header header{Config(metadata_json), {}};
    if (header.config.dtype != "bf16") {
        throw std::runtime_error("Only bf16 Qwen3.bin files are supported");
    }

    const auto tensor_count = ReadValue<std::size_t>(in);
    for (auto i{0uz}; i < tensor_count; ++i) {
        TensorInfo info = ReadTensorInfo(in);
        if (info.data_offset > file_size || info.byte_size > file_size - info.data_offset) {
            throw std::runtime_error(
                "Tensor " + info.name + " has " + std::to_string(info.byte_size) +
                " bytes at offset " + std::to_string(info.data_offset) +
                ", past the end of the file (" + std::to_string(file_size) + " bytes)");
        }
        ValidateSupportedTensorType(info);
        if (!header.tensors.emplace(info.name, info).second) {
            throw std::runtime_error("Duplicate tensor record: " + info.name);
        }
        SkipBytes(in, info.byte_size);
    }
    return header;
}

ModelFile::ModelFile(const std::string& path) : ModelFile(path, ReadHeader(path)) {}

ModelFile::ModelFile(const std::string& path, Header header)
    : path_(path), config_(std::move(header.config)), tensors_(std::move(header.tensors)) {}

auto ModelFile::GetPath() const noexcept -> const std::string& {
    return path_;
}

auto ModelFile::GetConfig() const noexcept -> const Config& {
    return config_;
}

auto ModelFile::GetTensorIndex() const noexcept
    -> const std::unordered_map<std::string, TensorInfo>& {
    return tensors_;
}

auto ModelFile::GetTensorInfo(const std::string& name) const -> const TensorInfo& {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Tensor not found: " + name);
    }
    return it->second;
}

auto ModelFile::ReadTensorBytes(
    const TensorInfo& info,
    TensorDType expected_dtype,
    size_t element_size
) const -> std::vector<std::byte> {
    if (info.dtype != expected_dtype) {
        throw std::runtime_error("Tensor dtype mismatch: " + info.name);
    }
    return ReadPayload(path_, info, element_size);
}
