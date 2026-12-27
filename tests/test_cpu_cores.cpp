#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu_cores.h"

namespace {

namespace fs = std::filesystem;

struct Cpu {
    int id;
    std::optional<std::string> core_cpus_list;
    std::optional<std::string> thread_siblings_list;
};

fs::path MakeLayout(const fs::path& root, const std::vector<Cpu>& cpus) {
    fs::remove_all(root);
    for (const auto& cpu : cpus) {
        const auto topology = root / ("cpu" + std::to_string(cpu.id)) / "topology";
        fs::create_directories(topology);
        if (cpu.core_cpus_list) {
            std::ofstream(topology / "core_cpus_list") << *cpu.core_cpus_list << '\n';
        }
        if (cpu.thread_siblings_list) {
            std::ofstream(topology / "thread_siblings_list") << *cpu.thread_siblings_list << '\n';
        }
    }
    return root;
}

std::vector<Cpu> WithCoreLists(const std::vector<std::string>& lists) {
    std::vector<Cpu> cpus;
    for (size_t i = 0; i < lists.size(); ++i) {
        cpus.push_back({static_cast<int>(i), lists[i], lists[i]});
    }
    return cpus;
}

void Expect(std::optional<int> actual, std::optional<int> expected, const std::string& name) {
    if (actual != expected) {
        const auto show = [](std::optional<int> value) {
            return value ? std::to_string(*value) : std::string("none");
        };
        throw std::runtime_error(
            name + ": expected " + show(expected) + ", got " + show(actual)
        );
    }
}

void TestLayouts(const fs::path& scratch) {
    const auto no_smt = MakeLayout(scratch / "no_smt", WithCoreLists({"0", "1", "2", "3"}));
    Expect(CountPhysicalCores(no_smt, std::vector{0, 1, 2, 3}), 4, "without SMT");

    const auto smt = MakeLayout(
        scratch / "smt",
        WithCoreLists({"0,4", "1,5", "2,6", "3,7", "0,4", "1,5", "2,6", "3,7"})
    );
    Expect(CountPhysicalCores(smt, std::vector{0, 1, 2, 3, 4, 5, 6, 7}), 4, "with SMT");
    Expect(CountPhysicalCores(smt, std::vector{0, 4, 1}), 2, "restricted to siblings");
    Expect(CountPhysicalCores(smt, std::vector{0, 1, 2}), 3, "restricted to one thread per core");
    Expect(CountPhysicalCores(smt, std::vector{5}), 1, "restricted to one CPU");

    const auto adjacent = MakeLayout(
        scratch / "adjacent", WithCoreLists({"0-1", "0-1", "2-3", "2-3", "4", "5"})
    );
    Expect(
        CountPhysicalCores(adjacent, std::vector{0, 1, 2, 3, 4, 5}), 4,
        "adjacent siblings and single-thread cores"
    );

    const auto siblings_only = MakeLayout(
        scratch / "siblings_only",
        {{0, std::nullopt, "0,2"}, {1, std::nullopt, "1,3"},
         {2, std::nullopt, "0,2"}, {3, std::nullopt, "1,3"}}
    );
    Expect(
        CountPhysicalCores(siblings_only, std::vector{0, 1, 2, 3}), 2,
        "thread_siblings_list fallback"
    );

    Expect(CountPhysicalCores(no_smt, std::vector{0, 4}), std::nullopt, "CPU missing from sysfs");
    Expect(CountPhysicalCores(no_smt, std::vector<int>{}), std::nullopt, "no allowed CPUs");
    Expect(
        CountPhysicalCores(scratch / "does_not_exist", std::vector{0}), std::nullopt,
        "missing sysfs root"
    );
    const auto no_lists = MakeLayout(
        scratch / "no_lists", {{0, "0", "0"}, {1, std::nullopt, std::nullopt}}
    );
    Expect(CountPhysicalCores(no_lists, std::vector{0, 1}), std::nullopt, "missing core lists");
    const auto empty_list = MakeLayout(scratch / "empty_list", {{0, "", ""}});
    Expect(CountPhysicalCores(empty_list, std::vector{0}), std::nullopt, "empty core list");
}

void TestThreadPrecedence() {
    Expect(ChooseThreadCount(3, "5", false, 8), 3, "--threads wins over OMP_NUM_THREADS");
    Expect(ChooseThreadCount(3, nullptr, false, std::nullopt), 3, "--threads without a layout");
    Expect(ChooseThreadCount(3, nullptr, true, 1), 3, "--threads wins over thread binding");
    Expect(
        ChooseThreadCount(0, "5", false, 8), std::nullopt,
        "OMP_NUM_THREADS wins over the default"
    );
    Expect(ChooseThreadCount(0, nullptr, false, 8), 8, "physical cores by default");
    Expect(ChooseThreadCount(0, "", false, 8), 8, "empty OMP_NUM_THREADS is ignored");
    Expect(ChooseThreadCount(0, nullptr, false, std::nullopt), std::nullopt, "unknown layout");
    Expect(ChooseThreadCount(0, nullptr, true, 1), std::nullopt, "OpenMP binds threads");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: qwen3_cpu_cores_tests SCRATCH_DIR\n";
        return 2;
    }
    try {
        TestLayouts(argv[1]);
        TestThreadPrecedence();
        const auto usable = CountUsablePhysicalCores();
        if (usable && *usable <= 0) {
            throw std::runtime_error("CountUsablePhysicalCores returned no cores");
        }
        std::cout << "usable physical cores: "
                  << (usable ? std::to_string(*usable) : std::string("unknown")) << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "PASSED cpu cores\n";
    return 0;
}
