#ifndef CPU_CORES_H
#define CPU_CORES_H
#include <filesystem>
#include <optional>
#include <span>

std::optional<int> CountPhysicalCores(
    const std::filesystem::path& cpu_root, std::span<const int> cpus
);
std::optional<int> CountUsablePhysicalCores();
std::optional<int> ChooseThreadCount(
    int threads_option, const char* omp_num_threads, bool openmp_binds_threads,
    std::optional<int> physical_cores
);

#endif
