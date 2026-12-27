#include "cpu_cores.h"

#include <sched.h>

#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace {

std::optional<std::string> ReadCoreCpus(const std::filesystem::path& topology) {
    for (const char* name : {"core_cpus_list", "thread_siblings_list"}) {
        std::ifstream file(topology / name);
        std::string cpus;
        if (file && std::getline(file, cpus) && !cpus.empty()) {
            return cpus;
        }
    }
    return std::nullopt;
}

}  // namespace

std::optional<int> CountPhysicalCores(
    const std::filesystem::path& cpu_root, std::span<const int> cpus
) {
    if (cpus.empty()) {
        return std::nullopt;
    }
    std::set<std::string> cores;
    for (const int cpu : cpus) {
        const auto core = ReadCoreCpus(cpu_root / ("cpu" + std::to_string(cpu)) / "topology");
        if (!core) {
            return std::nullopt;
        }
        cores.insert(*core);
    }
    return static_cast<int>(cores.size());
}

std::optional<int> CountUsablePhysicalCores() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return std::nullopt;
    }
    std::vector<int> cpus;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &allowed)) {
            cpus.push_back(cpu);
        }
    }
    return CountPhysicalCores("/sys/devices/system/cpu", cpus);
}

std::optional<int> ChooseThreadCount(
    int threads_option, const char* omp_num_threads, bool openmp_binds_threads,
    std::optional<int> physical_cores
) {
    if (threads_option > 0) {
        return threads_option;
    }
    if ((omp_num_threads != nullptr && *omp_num_threads != '\0') || openmp_binds_threads) {
        return std::nullopt;
    }
    return physical_cores;
}
