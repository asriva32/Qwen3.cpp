#ifndef MODEL_FILE_H
#define MODEL_FILE_H
#include <cstddef>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "config.h"
#include "utils.h"

std::string FormatShape(const std::vector<size_t>& shape);

class ModelFile {
public:
    explicit ModelFile(const std::string& path);

    const std::string& GetPath() const noexcept;
    const Config& GetConfig() const noexcept;
    const std::unordered_map<std::string, TensorInfo>& GetTensorIndex() const noexcept;

    std::vector<std::string> LoadVocabulary() const;
    std::string LoadTokenizerJson() const;

    template <SupportedTensorElement T>
    Tensor<T> LoadTensor(const std::string& name) const {
        const TensorInfo& info = GetTensorInfo(name);
        const std::vector<std::byte> bytes = ReadTensorBytes(info, ExpectedDType<T>(), sizeof(T));
        std::vector<T> data(bytes.size() / sizeof(T));
        std::memcpy(data.data(), bytes.data(), bytes.size());
        return Tensor<T>{info, std::move(data)};
    }

private:
    struct Header;
    static Header ReadHeader(const std::string& path);
    ModelFile(const std::string& path, Header header);

    const TensorInfo& GetTensorInfo(const std::string& name) const;
    std::vector<std::byte> ReadTensorBytes(
        const TensorInfo& info, TensorDType expected_dtype, size_t element_size) const;

    std::string path_;
    Config config_;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

#endif
