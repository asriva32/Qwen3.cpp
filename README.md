# Qwen3.cpp

Qwen3.cpp is a C++23 inference engine for Qwen3 dense models
## Requirements

- Linux or WSL2 on an x86-64 CPU with AVX2 and FMA
- GCC 14 or newer, or a compatible recent Clang/libstdc++ toolchain
- CMake 3.20 or newer
- A Rust toolchain with `cargo` (for example from https://rustup.rs), used to
  build the tokenizer library in `tokenizer_ffi/`. The first build downloads
  its crates from crates.io; see below for offline builds
- An OpenMP development runtime
- Optional: NVIDIA CUDA Toolkit 13.4 or newer, including an `nvcc` compiler
  with C++23 support, for GPU inference

## Build and test

```sh
cmake -S . -B build/cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build/cmake
ctest --test-dir build/cmake --output-on-failure
```

If `/usr/local/cuda/bin/nvcc` is not the CUDA 13.4+
compiler on your system, replace it with the path reported by
`command -v nvcc`. Use a new build directory when switching CUDA compiler
versions.

The CUDA build targets compute capabilities 7.5, 8.0 and 8.9. On 8.0 and newer,
prompt chunks of two or more tokens round matmul inputs to BF16 and use tensor
cores; older GPUs keep f32 matmuls. To test the f32 path on a newer GPU, build
for 7.5 only with `-DCMAKE_CUDA_ARCHITECTURES=75` in a separate build directory.

CUDA is enabled when a CUDA compiler is available. For a CPU-only build that
does not require the CUDA toolkit, configure with:

```sh
cmake -S . -B build/cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DQWEN3_ENABLE_CUDA=OFF
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
```

The tokenizer is the Hugging Face `tokenizers` crate (pinned in
`tokenizer_ffi/Cargo.lock`), built by CMake through cargo. To build without
network access, vendor the crates once and configure with
`-DQWEN3_CARGO_OFFLINE=ON`:

```sh
# With network access, once:
mkdir -p tokenizer_ffi/.cargo
cargo vendor --locked --manifest-path tokenizer_ffi/Cargo.toml "$PWD/tokenizer_ffi/vendor" \
  > tokenizer_ffi/.cargo/config.toml
# Then, offline:
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DQWEN3_CARGO_OFFLINE=ON
```

Add `-DQWEN3_NATIVE_ARCH=ON` to optimize for the build machine. The resulting
binary may then require CPU features unavailable on other machines.

## Run inference

Prompts are encoded by the Hugging Face tokenizers library from the
tokenizer.json stored in the model file, and Qwen's chat template is applied
by default:

```sh
./build/cmake/qwen3 \
  --model Qwen3.bin \
  --prompt "Hello" \
  --context-length 512 \
  --max-tokens 128 \
  --temperature 0.6 \
  --device cpu \
  --threads 8
```

The executable streams decoded text token by token, then writes prefill and
decode statistics.
Use `--raw` to skip the chat template, `--tokens` to supply exact input token
IDs, or `--no-eos` to run exactly the requested number of decode steps.

Temperature sampling is enabled by default at the Qwen-recommended value of
`0.6`. Use `--seed N` for reproducible output or `--greedy` for argmax decoding.
The inference device defaults to `cpu`; CUDA-enabled builds also support
`--device gpu`.

`--threads N` sets the number of CPU threads. Without it, `OMP_NUM_THREADS` is
used if set; otherwise Qwen3.cpp runs one thread per physical core that the
process may use, so SMT siblings and CPUs excluded by `taskset` or a cpuset
are not counted. If OpenMP binds threads to CPUs (`OMP_PROC_BIND`,
`OMP_PLACES` or `GOMP_CPU_AFFINITY` is set), or the CPU topology cannot be read
from `/sys/devices/system/cpu`, OpenMP chooses the thread count. One thread per
physical core decoded close to the fastest on the PC we tested, but long prompts
with short replies can run faster with more threads, for example `--threads 20`
on a 12-core, 24-thread CPU.

`--profile` adds a table after the statistics with the calls, total time and
share of each backend operation, separately for prompt processing and
decoding. Matrix multiplications are listed per shape. Profiling synchronizes
the device around every operation, which can slow down GPU generation.

Run `./build/cmake/qwen3 --help` for all options.

## Benchmarks

CPU: On an AMD Ryzen AI 9 HX 370 with 32 GB DDR5-7500, using BF16 weights and eight
threads:

| Engine | Model | Prefill | Decode |
| --- | --- | ---: | ---: |
| Qwen3.cpp | Qwen3-0.6B | 207.59 tok/s | 51.93 tok/s |

Both rows report the median results from five runs of a 91-token prompt followed
by 16 fixed greedy decode steps. The binary was built with
`CMAKE_BUILD_TYPE=Release` and `QWEN3_NATIVE_ARCH=ON`; generation used
`--context-length 512 --max-tokens 16 --no-eos --greedy --threads 8`.

These figures predate the current decode statistic. They divide all generated
tokens by the whole decode phase. The executable now divides the steps between
the first and last generated token by the time between them.

## License

MIT. See [LICENSE](LICENSE).
