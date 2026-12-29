#include "profiling_backend.h"

#include <algorithm>
#include <format>
#include <type_traits>
#include <utility>

namespace {

std::size_t Index(ProfilePhase phase) {
    return phase == ProfilePhase::Prefill ? 0 : 1;
}

}  // namespace

ProfilingBackend::ProfilingBackend(std::unique_ptr<Backend> inner)
    : inner_(std::move(inner)) {}

auto ProfilingBackend::Reset() -> void {
    phase_.reset();
    for (auto& entries : entries_) {
        entries.clear();
    }
}

auto ProfilingBackend::BeginPhase(ProfilePhase phase) -> void {
    phase_ = phase;
}

auto ProfilingBackend::EndPhase() -> void {
    phase_.reset();
}

auto ProfilingBackend::Entries(ProfilePhase phase) const -> std::vector<ProfileEntry> {
    std::vector<ProfileEntry> result;
    for (const auto& [name, entry] : entries_[Index(phase)]) {
        result.push_back(entry);
    }
    std::ranges::stable_sort(result, std::ranges::greater{}, &ProfileEntry::seconds);
    return result;
}

template <typename Operation>
auto ProfilingBackend::Time(std::string_view operation, Operation run) -> decltype(run()) {
    if (!phase_) {
        return run();
    }
    inner_->Synchronize();
    const auto start = std::chrono::steady_clock::now();
    if constexpr (std::is_void_v<decltype(run())>) {
        run();
        inner_->Synchronize();
        Record(operation, start);
    } else {
        auto result = run();
        inner_->Synchronize();
        Record(operation, start);
        return result;
    }
}

auto ProfilingBackend::Record(
    std::string_view operation, std::chrono::steady_clock::time_point start
) -> void {
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    auto& entries = entries_[Index(*phase_)];
    auto entry = entries.find(operation);
    if (entry == entries.end()) {
        entry = entries.emplace(
            std::string(operation), ProfileEntry{std::string(operation)}
        ).first;
    }
    ++entry->second.calls;
    entry->second.seconds += elapsed.count();
}

auto ProfilingBackend::Allocate(std::size_t size) -> Buffer {
    return Time("allocate", [&] { return inner_->Allocate(size); });
}

auto ProfilingBackend::Upload(const void* host, std::size_t size) -> Buffer {
    return Time("upload", [&] { return inner_->Upload(host, size); });
}

auto ProfilingBackend::Download(void* host, const void* device, std::size_t size) -> void {
    Time("download", [&] { inner_->Download(host, device, size); });
}

auto ProfilingBackend::Synchronize() -> void {
    Time("synchronize", [&] { inner_->Synchronize(); });
}

auto ProfilingBackend::PromptChunk() const -> std::size_t {
    return inner_->PromptChunk();
}

auto ProfilingBackend::AttentionScoreRows(int head_dim) const -> std::size_t {
    return inner_->AttentionScoreRows(head_dim);
}

auto ProfilingBackend::SetInputs(std::span<const std::int32_t> tokens, int pos) -> void {
    inner_->SetInputs(tokens, pos);
}

auto ProfilingBackend::Embedding(
    float* out, const std::bfloat16_t* table, int dim, int batch_size
) -> void {
    Time("embedding", [&] { inner_->Embedding(out, table, dim, batch_size); });
}

auto ProfilingBackend::RmsNorm(
    float* out, const float* x, const std::bfloat16_t* weight,
    float eps, int dim, int batch_size
) -> void {
    Time("rmsnorm", [&] { inner_->RmsNorm(out, x, weight, eps, dim, batch_size); });
}

auto ProfilingBackend::Matmul(
    float* out, const float* x, const std::bfloat16_t* weight,
    int n, int m, int batch_size
) -> void {
    const auto run = [&] { inner_->Matmul(out, x, weight, n, m, batch_size); };
    if (!phase_) {
        run();
        return;
    }
    Time(std::format("matmul {}x{}", n, m), run);
}

auto ProfilingBackend::MatmulAdd(
    float* x, float* scratch, const float* in, const std::bfloat16_t* weight,
    int n, int m, int batch_size
) -> void {
    Time("matmul_add", [&] { inner_->MatmulAdd(x, scratch, in, weight, n, m, batch_size); });
}

auto ProfilingBackend::ProjectQkv(
    float* q, float* k, float* v, const float* x,
    const std::bfloat16_t* wq, const std::bfloat16_t* wk, const std::bfloat16_t* wv,
    int q_dim, int kv_dim, int m, int batch_size
) -> void {
    Time("project_qkv", [&] {
        inner_->ProjectQkv(q, k, v, x, wq, wk, wv, q_dim, kv_dim, m, batch_size);
    });
}

auto ProfilingBackend::QkNormRopeAndUpdateCache(
    float* q, float* k, const float* v,
    std::bfloat16_t* cache_k, std::bfloat16_t* cache_v,
    const std::bfloat16_t* q_norm, const std::bfloat16_t* k_norm,
    int n_heads, int n_kv_heads, int head_dim,
    float eps, float theta, int rotary_dim, int batch_size
) -> void {
    Time("qk_norm_rope_cache", [&] {
        inner_->QkNormRopeAndUpdateCache(
            q, k, v, cache_k, cache_v, q_norm, k_norm,
            n_heads, n_kv_heads, head_dim, eps, theta, rotary_dim, batch_size
        );
    });
}

auto ProfilingBackend::Attention(
    float* out, float* scores, const float* q,
    const std::bfloat16_t* cache_k, const std::bfloat16_t* cache_v,
    int head_dim, int n_heads, int n_kv_heads,
    int max_seq_len, int batch_size
) -> void {
    Time("attention", [&] {
        inner_->Attention(
            out, scores, q, cache_k, cache_v,
            head_dim, n_heads, n_kv_heads, max_seq_len, batch_size
        );
    });
}

auto ProfilingBackend::FeedForward(
    float* x, float* scratch, float* lin1, float* lin2, const float* in,
    const std::bfloat16_t* w1, const std::bfloat16_t* w2, const std::bfloat16_t* w3,
    int hidden_dim, int dim, int batch_size
) -> void {
    Time("feed_forward", [&] {
        inner_->FeedForward(x, scratch, lin1, lin2, in, w1, w2, w3, hidden_dim, dim, batch_size);
    });
}

auto ProfilingBackend::SelectToken(const float* logits, int count) -> void {
    Time("select_token", [&] { inner_->SelectToken(logits, count); });
}

auto ProfilingBackend::ReadToken() -> std::int32_t {
    return Time("read_token", [&] { return inner_->ReadToken(); });
}
