#include <cstdio>
#include <cstdlib>
#include <cfloat>
#include <algorithm>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "cuda_kernels.h"

inline constexpr int kTileSize = 16;

namespace {
void check_cuda(cudaError_t result, const char* expression, const char* file, int line) {
    if (result == cudaSuccess) {
        return;
    }
    std::fprintf(
        stderr,
        "CUDA error at %s:%d while evaluating %s: %s\n",
        file,
        line,
        expression,
        cudaGetErrorString(result)
    );
    std::abort();
}
}  // namespace

#define CUDA_CHECK(expression) do {                \
    check_cuda((expression), #expression, __FILE__, __LINE__); \
} while(0)

extern "C" void set_cuda_device(int device) {
    CUDA_CHECK(cudaSetDevice(device));
}

extern "C" void* upload_cuda(const void* host, size_t size) {
    void* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, size));
    CUDA_CHECK(cudaMemcpy(device, host, size, cudaMemcpyHostToDevice));
    return device;
}

extern "C" void* allocate_cuda_zeroed(size_t size) {
    void* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, size));
    CUDA_CHECK(cudaMemset(device, 0, size));
    return device;
}

extern "C" void* allocate_cuda_uncaptured(size_t size) {
    auto mode = cudaStreamCaptureModeRelaxed;
    CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    void* device = nullptr;
    const cudaError_t allocated = cudaMalloc(&device, size);
    CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    CUDA_CHECK(allocated);
    return device;
}

extern "C" void free_cuda(void* device) {
    if (device == nullptr) {
        return;
    }
    CUDA_CHECK(cudaFree(device));
}

extern "C" void download_cuda(void* host, const void* device, size_t size) {
    CUDA_CHECK(cudaMemcpy(host, device, size, cudaMemcpyDeviceToHost));
}

extern "C" void synchronize_cuda() {
    CUDA_CHECK(cudaDeviceSynchronize());
}

extern "C" void* allocate_pinned_cuda(size_t size) {
    void* host = nullptr;
    CUDA_CHECK(cudaMallocHost(&host, size));
    return host;
}

extern "C" void free_pinned_cuda(void* host) {
    if (host == nullptr) {
        return;
    }
    CUDA_CHECK(cudaFreeHost(host));
}

extern "C" void* create_event_cuda() {
    cudaEvent_t event = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
}

extern "C" void destroy_event_cuda(void* event) {
    if (event == nullptr) {
        return;
    }
    CUDA_CHECK(cudaEventDestroy(static_cast<cudaEvent_t>(event)));
}

extern "C" void wait_event_cuda(void* event) {
    CUDA_CHECK(cudaEventSynchronize(static_cast<cudaEvent_t>(event)));
}

extern "C" void begin_capture_cuda() {
    CUDA_CHECK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal));
}

extern "C" void* end_capture_cuda() {
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    cudaGraphExec_t exec = nullptr;
    const cudaError_t instantiated = cudaGraphInstantiate(&exec, graph, 0);
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(instantiated);
    return exec;
}

extern "C" void abort_capture_cuda() {
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(cudaStreamPerThread, &graph) == cudaSuccess && graph != nullptr) {
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    static_cast<void>(cudaGetLastError());
}

extern "C" void launch_graph_cuda(void* exec) {
    CUDA_CHECK(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), cudaStreamPerThread));
}

extern "C" void destroy_graph_cuda(void* exec) {
    if (exec == nullptr) {
        return;
    }
    CUDA_CHECK(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec)));
}

extern "C" void download_async_cuda(void* host, const void* device, size_t size) {
    CUDA_CHECK(cudaMemcpyAsync(host, device, size, cudaMemcpyDeviceToHost, 0));
}

extern "C" void record_event_cuda(void* event) {
    CUDA_CHECK(cudaEventRecord(static_cast<cudaEvent_t>(event), 0));
}

extern "C" void upload_async_cuda(void* device, const void* host, size_t size, void* copied) {
    CUDA_CHECK(cudaMemcpyAsync(device, host, size, cudaMemcpyHostToDevice, 0));
    CUDA_CHECK(cudaEventRecord(static_cast<cudaEvent_t>(copied), 0));
}

__device__ inline float to_float(__nv_bfloat16 val) {
    return __bfloat162float(val);
}

__device__ inline __nv_bfloat16 to_bfloat(float val) {
    return __float2bfloat16(val);
}

template <int kTokensPerThread, int kOutputsPerThread>
__global__ void matmul_tiled(
    const float* x,
    const __nv_bfloat16* weights,
    float* out,
    int n,
    int m,
    int batch_size
) {
    constexpr int kTokenTile = kTileSize * kTokensPerThread;
    constexpr int kOutputTile = kTileSize * kOutputsPerThread;
    __shared__ float x_tile[kTokenTile][kTileSize + 1];
    __shared__ float weight_tile[kOutputTile][kTileSize + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int first_batch = blockIdx.y * kTokenTile;
    const int first_output = blockIdx.x * kOutputTile;

    float sums[kTokensPerThread][kOutputsPerThread] = {};
    for (int tile_start = 0; tile_start < m; tile_start += kTileSize) {
        const int column = tile_start + tx;
#pragma unroll
        for (int i = 0; i < kTokensPerThread; ++i) {
            const int row = ty + i * kTileSize;
            const int batch = first_batch + row;
            x_tile[row][tx] = batch < batch_size && column < m
                ? x[static_cast<size_t>(batch) * m + column]
                : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < kOutputsPerThread; ++i) {
            const int row = ty + i * kTileSize;
            const int output = first_output + row;
            weight_tile[row][tx] = output < n && column < m
                ? to_float(weights[static_cast<size_t>(output) * m + column])
                : 0.0f;
        }

        __syncthreads();

#pragma unroll
        for (int j = 0; j < kTileSize; ++j) {
            float x_values[kTokensPerThread];
            float weight_values[kOutputsPerThread];
#pragma unroll
            for (int b = 0; b < kTokensPerThread; ++b) {
                x_values[b] = x_tile[ty + b * kTileSize][j];
            }
#pragma unroll
            for (int o = 0; o < kOutputsPerThread; ++o) {
                weight_values[o] = weight_tile[tx + o * kTileSize][j];
            }
#pragma unroll
            for (int b = 0; b < kTokensPerThread; ++b) {
#pragma unroll
                for (int o = 0; o < kOutputsPerThread; ++o) {
                    sums[b][o] += x_values[b] * weight_values[o];
                }
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (int b = 0; b < kTokensPerThread; ++b) {
        const int batch = first_batch + ty + b * kTileSize;
#pragma unroll
        for (int o = 0; o < kOutputsPerThread; ++o) {
            const int output = first_output + tx + o * kTileSize;
            if (batch < batch_size && output < n) {
                out[static_cast<size_t>(batch) * n + output] = sums[b][o];
            }
        }
    }
}

template <int kTokensPerThread, int kOutputsPerThread>
void launch_matmul_tiled(
    float* out,
    const float* x,
    const __nv_bfloat16* weights,
    int n,
    int m,
    int batch_size
) {
    constexpr int kTokenTile = kTileSize * kTokensPerThread;
    constexpr int kOutputTile = kTileSize * kOutputsPerThread;
    const dim3 block(kTileSize, kTileSize);
    const dim3 grid(
        (n + kOutputTile - 1) / kOutputTile,
        (batch_size + kTokenTile - 1) / kTokenTile
    );
    matmul_tiled<kTokensPerThread, kOutputsPerThread><<<grid, block>>>(
        x, weights, out, n, m, batch_size
    );
}

constexpr int kMmaThreads = 128;
constexpr int kMmaSize = 16;
constexpr int kMaxTargets = 3;
constexpr int kMatmulTokens = 64;
constexpr int kMatmulOutputs = 128;
constexpr int kMatmulWarpsM = 2;
constexpr int kMatmulWarpsN = 2;
constexpr int kMatmulThreads = kMatmulWarpsM * kMatmulWarpsN * 32;
constexpr int kMatmulStages = 3;
constexpr int kMatmulStep = 32;
constexpr int kMatmulRow = kMatmulStep + 8;
constexpr int kMatmulStage = (kMatmulTokens + kMatmulOutputs) * kMatmulRow;
constexpr int kMatmulSharedBytes = kMatmulStages * kMatmulStage * sizeof(__nv_bfloat16);
static_assert(
    kMatmulSharedBytes <= 48 * 1024,
    "more dynamic shared memory needs cudaFuncAttributeMaxDynamicSharedMemorySize"
);

struct MatmulTargets {
    const __nv_bfloat16 *weights[kMaxTargets];
    float *out[kMaxTargets];
    int n[kMaxTargets];
    int tiles[kMaxTargets];
};

__device__ inline uint4 load_eight(
    const __nv_bfloat16 *rows, int row, int rows_count, int column, int m, bool vector
) {
    uint4 values = make_uint4(0, 0, 0, 0);
    if (row >= rows_count || column >= m) {
        return values;
    }
    const auto *source = rows + static_cast<size_t>(row) * m + column;
    if (vector) {
        return *reinterpret_cast<const uint4*>(source);
    }
    unsigned int words[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int low = column + 2 * i < m ? __bfloat16_as_ushort(source[2 * i]) : 0;
        const unsigned int high =
            column + 2 * i + 1 < m ? __bfloat16_as_ushort(source[2 * i + 1]) : 0;
        words[i] = low | high << 16;
    }
    return make_uint4(words[0], words[1], words[2], words[3]);
}

__host__ __device__ inline bool aligned_rows(const void *rows, int m) {
    return m % 8 == 0 && reinterpret_cast<uintptr_t>(rows) % sizeof(uint4) == 0;
}

template <int kWarpTokens, int kWarpOutputs, int kStep>
__global__ void __launch_bounds__(kMmaThreads) matmul_bf16_mma(
    MatmulTargets targets,
    const __nv_bfloat16 *x,
    int m,
    int batch_size,
    bool accumulate
) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int kTokenTile = 2 * kWarpTokens * kMmaSize;
    constexpr int kOutputTile = 2 * kWarpOutputs * kMmaSize;
    constexpr int kStride = kStep + 8;
    constexpr int kOutStride = kOutputTile + 4;
    constexpr int kChunks = kStep / 8;
    constexpr int kTokenLoads = kTokenTile * kChunks / kMmaThreads;
    constexpr int kWeightLoads = kOutputTile * kChunks / kMmaThreads;
    constexpr int kTileBytes = (kTokenTile + kOutputTile) * kStride * sizeof(__nv_bfloat16);
    constexpr int kOutBytes = kTokenTile * kOutStride * sizeof(float);
    __shared__ __align__(128) unsigned char shared[kTileBytes > kOutBytes ? kTileBytes : kOutBytes];
    auto *x_tile = reinterpret_cast<__nv_bfloat16*>(shared);
    auto *weight_tile = x_tile + kTokenTile * kStride;
    auto *out_tile = reinterpret_cast<float*>(shared);

    int target = 0;
    int tile = blockIdx.x;
    if (tile >= targets.tiles[0]) {
        tile -= targets.tiles[0];
        target = tile >= targets.tiles[1] ? 2 : 1;
        tile -= target == 2 ? targets.tiles[1] : 0;
    }
    const __nv_bfloat16 *weights = target == 0 ? targets.weights[0]
        : target == 1 ? targets.weights[1] : targets.weights[2];
    float *out = target == 0 ? targets.out[0] : target == 1 ? targets.out[1] : targets.out[2];
    const int n = target == 0 ? targets.n[0] : target == 1 ? targets.n[1] : targets.n[2];
    const int first_output = tile * kOutputTile;
    const int first_token = blockIdx.y * kTokenTile;
    const bool x_vector = aligned_rows(x, m);
    const bool weight_vector = aligned_rows(weights, m);

    const int warp = threadIdx.x / warpSize;
    const int warp_token = (warp / 2) * kWarpTokens * kMmaSize;
    const int warp_output = (warp % 2) * kWarpOutputs * kMmaSize;

    wmma::fragment<wmma::accumulator, kMmaSize, kMmaSize, kMmaSize, float> sums[kWarpTokens][kWarpOutputs];
#pragma unroll
    for (int b = 0; b < kWarpTokens; ++b) {
#pragma unroll
        for (int o = 0; o < kWarpOutputs; ++o) {
            wmma::fill_fragment(sums[b][o], 0.0f);
        }
    }

    uint4 staged_x[kTokenLoads];
    uint4 staged_weights[kWeightLoads];
    const auto load = [&](int base) {
#pragma unroll
        for (int i = 0; i < kTokenLoads; ++i) {
            const int chunk = threadIdx.x + i * kMmaThreads;
            staged_x[i] = load_eight(
                x, first_token + chunk / kChunks, batch_size, base + (chunk % kChunks) * 8, m, x_vector
            );
        }
#pragma unroll
        for (int i = 0; i < kWeightLoads; ++i) {
            const int chunk = threadIdx.x + i * kMmaThreads;
            staged_weights[i] = load_eight(
                weights, first_output + chunk / kChunks, n, base + (chunk % kChunks) * 8, m,
                weight_vector
            );
        }
    };

    load(0);
    for (int base = 0; base < m; base += kStep) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kTokenLoads; ++i) {
            const int chunk = threadIdx.x + i * kMmaThreads;
            *reinterpret_cast<uint4*>(x_tile + (chunk / kChunks) * kStride + (chunk % kChunks) * 8) =
                staged_x[i];
        }
#pragma unroll
        for (int i = 0; i < kWeightLoads; ++i) {
            const int chunk = threadIdx.x + i * kMmaThreads;
            *reinterpret_cast<uint4*>(weight_tile + (chunk / kChunks) * kStride + (chunk % kChunks) * 8) =
                staged_weights[i];
        }
        __syncthreads();
        if (base + kStep < m) {
            load(base + kStep);
        }
#pragma unroll
        for (int k = 0; k < kStep; k += kMmaSize) {
            wmma::fragment<wmma::matrix_a, kMmaSize, kMmaSize, kMmaSize, __nv_bfloat16, wmma::row_major>
                x_values[kWarpTokens];
            wmma::fragment<wmma::matrix_b, kMmaSize, kMmaSize, kMmaSize, __nv_bfloat16, wmma::col_major>
                weight_values[kWarpOutputs];
#pragma unroll
            for (int b = 0; b < kWarpTokens; ++b) {
                wmma::load_matrix_sync(
                    x_values[b], x_tile + (warp_token + b * kMmaSize) * kStride + k, kStride
                );
            }
#pragma unroll
            for (int o = 0; o < kWarpOutputs; ++o) {
                wmma::load_matrix_sync(
                    weight_values[o], weight_tile + (warp_output + o * kMmaSize) * kStride + k, kStride
                );
            }
#pragma unroll
            for (int b = 0; b < kWarpTokens; ++b) {
#pragma unroll
                for (int o = 0; o < kWarpOutputs; ++o) {
                    wmma::mma_sync(sums[b][o], x_values[b], weight_values[o], sums[b][o]);
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int b = 0; b < kWarpTokens; ++b) {
#pragma unroll
        for (int o = 0; o < kWarpOutputs; ++o) {
            wmma::store_matrix_sync(
                out_tile + (warp_token + b * kMmaSize) * kOutStride + warp_output + o * kMmaSize,
                sums[b][o], kOutStride, wmma::mem_row_major
            );
        }
    }
    __syncthreads();
    for (int element = threadIdx.x; element < kTokenTile * kOutputTile; element += kMmaThreads) {
        const int row = element / kOutputTile;
        const int column = element % kOutputTile;
        const int token = first_token + row;
        const int output = first_output + column;
        if (token < batch_size && output < n) {
            const float sum = out_tile[row * kOutStride + column];
            auto &destination = out[static_cast<size_t>(token) * n + output];
            destination = accumulate ? destination + sum : sum;
        }
    }
#endif
}

template <int kWarpTokens, int kWarpOutputs, int kStep>
void launch_matmul_bf16(
    MatmulTargets targets, int count, const __nv_bfloat16 *x, int m, int batch_size, bool accumulate
) {
    constexpr int kTokenTile = 2 * kWarpTokens * kMmaSize;
    constexpr int kOutputTile = 2 * kWarpOutputs * kMmaSize;
    int tiles = 0;
    for (int i = 0; i < kMaxTargets; ++i) {
        targets.tiles[i] = i < count ? (targets.n[i] + kOutputTile - 1) / kOutputTile : 0;
        tiles += targets.tiles[i];
    }
    const dim3 grid(tiles, (batch_size + kTokenTile - 1) / kTokenTile);
    matmul_bf16_mma<kWarpTokens, kWarpOutputs, kStep><<<grid, kMmaThreads>>>(
        targets, x, m, batch_size, accumulate
    );
}

__device__ inline unsigned int shared_address(const void *pointer) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(pointer));
}

__device__ inline __nv_bfloat16 silu_multiply(float gate, float up) {
    return to_bfloat(gate / (1.0f + expf(-gate)) * up);
}

// kSilu: targets.weights[0] and [1] are the gate and up weights; each warp's first half of
// outputs is gate rows and its second half the matching up rows, and silu(gate) * up goes to
// hidden as BF16.
template <bool kVector, bool kSilu>
__global__ void __launch_bounds__(kMatmulThreads) matmul_bf16_async(
    MatmulTargets targets,
    const __nv_bfloat16 *x,
    int m,
    int batch_size,
    bool accumulate,
    __nv_bfloat16 *hidden
) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int kWarpTokens = kMatmulTokens / kMatmulWarpsM;
    constexpr int kWarpOutputs = kMatmulOutputs / kMatmulWarpsN;
    constexpr int kTokenFragments = kWarpTokens / 16;
    constexpr int kOutputFragments = kWarpOutputs / 8;
    constexpr int kChunks = kMatmulStep / 8;
    constexpr int kTokenLoads = kMatmulTokens * kChunks / kMatmulThreads;
    constexpr int kWeightLoads = kMatmulOutputs * kChunks / kMatmulThreads;
    extern __shared__ __align__(128) unsigned char matmul_shared[];
    auto *tiles = reinterpret_cast<__nv_bfloat16*>(matmul_shared);

    int target = 0;
    int tile = blockIdx.y;
    if (tile >= targets.tiles[0]) {
        tile -= targets.tiles[0];
        target = tile >= targets.tiles[1] ? 2 : 1;
        tile -= target == 2 ? targets.tiles[1] : 0;
    }
    const __nv_bfloat16 *weights = target == 0 ? targets.weights[0]
        : target == 1 ? targets.weights[1] : targets.weights[2];
    float *out = target == 0 ? targets.out[0] : target == 1 ? targets.out[1] : targets.out[2];
    const int n = target == 0 ? targets.n[0] : target == 1 ? targets.n[1] : targets.n[2];
    constexpr int kHalf = kWarpOutputs / 2;
    const int first_output = tile * (kSilu ? kMatmulOutputs / 2 : kMatmulOutputs);
    const int first_token = blockIdx.x * kMatmulTokens;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int warp_token = (warp / kMatmulWarpsN) * kWarpTokens;
    const int warp_output = (warp % kMatmulWarpsN) * kWarpOutputs;

    const auto copy_chunk = [&](__nv_bfloat16 *destination, const __nv_bfloat16 *rows, int index,
                                int count, int column) {
        if constexpr (kVector) {
            const bool valid = index < count && column < m;
            const auto *source = rows + (valid ? static_cast<size_t>(index) * m + column : 0);
            asm volatile(
                "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                :: "r"(shared_address(destination)), "l"(source), "r"(valid ? 16 : 0)
            );
        } else {
            *reinterpret_cast<uint4*>(destination) =
                load_eight(rows, index, count, column, m, false);
        }
    };
    const auto load = [&](int stage, int step) {
        __nv_bfloat16 *x_tile = tiles + stage * kMatmulStage;
        __nv_bfloat16 *weight_tile = x_tile + kMatmulTokens * kMatmulRow;
        const int base = step * kMatmulStep;
#pragma unroll
        for (int i = 0; i < kTokenLoads; ++i) {
            const int chunk = threadIdx.x + i * kMatmulThreads;
            const int row = chunk / kChunks;
            const int part = (chunk % kChunks) * 8;
            copy_chunk(
                x_tile + row * kMatmulRow + part, x, first_token + row, batch_size, base + part
            );
        }
#pragma unroll
        for (int i = 0; i < kWeightLoads; ++i) {
            const int chunk = threadIdx.x + i * kMatmulThreads;
            const int row = chunk / kChunks;
            const int part = (chunk % kChunks) * 8;
            const __nv_bfloat16 *rows = weights;
            int index = first_output + row;
            if constexpr (kSilu) {
                rows = row % kWarpOutputs < kHalf ? targets.weights[0] : targets.weights[1];
                index = first_output + row / kWarpOutputs * kHalf + row % kHalf;
            }
            copy_chunk(weight_tile + row * kMatmulRow + part, rows, index, n, base + part);
        }
    };

    float sums[kTokenFragments][kOutputFragments][4] = {};
    const int steps = (m + kMatmulStep - 1) / kMatmulStep;
#pragma unroll
    for (int stage = 0; stage < kMatmulStages - 1; ++stage) {
        if (stage < steps) {
            load(stage, stage);
        }
        asm volatile("cp.async.commit_group;\n");
    }
    for (int step = 0; step < steps; ++step) {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(kMatmulStages - 2));
        __syncthreads();
        if (step + kMatmulStages - 1 < steps) {
            load((step + kMatmulStages - 1) % kMatmulStages, step + kMatmulStages - 1);
        }
        asm volatile("cp.async.commit_group;\n");
        const __nv_bfloat16 *x_tile = tiles + (step % kMatmulStages) * kMatmulStage;
        const __nv_bfloat16 *weight_tile = x_tile + kMatmulTokens * kMatmulRow;
#pragma unroll
        for (int k = 0; k < kMatmulStep; k += 16) {
            unsigned int a[kTokenFragments][4];
            unsigned int b[kOutputFragments][2];
#pragma unroll
            for (int t = 0; t < kTokenFragments; ++t) {
                const int row = warp_token + t * 16 + lane % 16;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a[t][0]), "=r"(a[t][1]), "=r"(a[t][2]), "=r"(a[t][3])
                    : "r"(shared_address(x_tile + row * kMatmulRow + k + (lane / 16) * 8))
                );
            }
#pragma unroll
            for (int o = 0; o < kOutputFragments; o += 2) {
                const int row = warp_output + o * 8 + lane % 8 + (lane / 16) * 8;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(b[o][0]), "=r"(b[o][1]), "=r"(b[o + 1][0]), "=r"(b[o + 1][1])
                    : "r"(shared_address(weight_tile + row * kMatmulRow + k + ((lane / 8) % 2) * 8))
                );
            }
#pragma unroll
            for (int t = 0; t < kTokenFragments; ++t) {
#pragma unroll
                for (int o = 0; o < kOutputFragments; ++o) {
                    float (&c)[4] = sums[t][o];
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                        : "r"(a[t][0]), "r"(a[t][1]), "r"(a[t][2]), "r"(a[t][3]),
                          "r"(b[o][0]), "r"(b[o][1])
                    );
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n");

    if constexpr (kSilu) {
        const bool pairs =
            n % 2 == 0 && reinterpret_cast<uintptr_t>(hidden) % sizeof(__nv_bfloat162) == 0;
#pragma unroll
        for (int t = 0; t < kTokenFragments; ++t) {
#pragma unroll
            for (int o = 0; o < kOutputFragments / 2; ++o) {
                const int output = first_output + warp_output / 2 + o * 8 + 2 * (lane % 4);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int token = first_token + warp_token + t * 16 + lane / 4 + 8 * half;
                    if (token >= batch_size || output >= n) {
                        continue;
                    }
                    const float *gate = sums[t][o] + 2 * half;
                    const float *up = sums[t][o + kOutputFragments / 2] + 2 * half;
                    __nv_bfloat16 *destination = hidden + static_cast<size_t>(token) * n + output;
                    const __nv_bfloat16 first = silu_multiply(gate[0], up[0]);
                    if (pairs) {
                        *reinterpret_cast<__nv_bfloat162*>(destination) =
                            __halves2bfloat162(first, silu_multiply(gate[1], up[1]));
                    } else {
                        destination[0] = first;
                        if (output + 1 < n) {
                            destination[1] = silu_multiply(gate[1], up[1]);
                        }
                    }
                }
            }
        }
        return;
    }
    const bool pairs = n % 2 == 0 && reinterpret_cast<uintptr_t>(out) % sizeof(float2) == 0;
#pragma unroll
    for (int t = 0; t < kTokenFragments; ++t) {
#pragma unroll
        for (int o = 0; o < kOutputFragments; ++o) {
            const int output = first_output + warp_output + o * 8 + 2 * (lane % 4);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int token = first_token + warp_token + t * 16 + lane / 4 + 8 * half;
                if (token >= batch_size || output >= n) {
                    continue;
                }
                float *destination = out + static_cast<size_t>(token) * n + output;
                float2 sum = make_float2(sums[t][o][2 * half], sums[t][o][2 * half + 1]);
                if (pairs) {
                    if (accumulate) {
                        const float2 previous = *reinterpret_cast<const float2*>(destination);
                        sum.x = previous.x + sum.x;
                        sum.y = previous.y + sum.y;
                    }
                    *reinterpret_cast<float2*>(destination) = sum;
                } else {
                    destination[0] = accumulate ? destination[0] + sum.x : sum.x;
                    if (output + 1 < n) {
                        destination[1] = accumulate ? destination[1] + sum.y : sum.y;
                    }
                }
            }
        }
    }
#endif
}

template <bool kVector, bool kSilu>
void launch_matmul_bf16_async(
    const MatmulTargets &targets, int tiles, const __nv_bfloat16 *x, int m, int batch_size,
    bool accumulate, __nv_bfloat16 *hidden
) {
    const dim3 grid((batch_size + kMatmulTokens - 1) / kMatmulTokens, tiles);
    matmul_bf16_async<kVector, kSilu><<<grid, kMatmulThreads, kMatmulSharedBytes>>>(
        targets, x, m, batch_size, accumulate, hidden
    );
}

void matmul_bf16_targets(
    MatmulTargets targets, int count, const std::bfloat16_t *x, int m, int batch_size,
    bool accumulate
) {
    const auto *rows = reinterpret_cast<const __nv_bfloat16*>(x);
    if (batch_size <= kMatmulSwitch) {
        launch_matmul_bf16<1, 1, 64>(targets, count, rows, m, batch_size, accumulate);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    bool vector = aligned_rows(rows, m);
    int tiles = 0;
    for (int i = 0; i < kMaxTargets; ++i) {
        targets.tiles[i] = i < count ? (targets.n[i] + kMatmulOutputs - 1) / kMatmulOutputs : 0;
        tiles += targets.tiles[i];
        vector = vector && (i >= count || aligned_rows(targets.weights[i], m));
    }
    if (vector) {
        launch_matmul_bf16_async<true, false>(
            targets, tiles, rows, m, batch_size, accumulate, nullptr
        );
    } else {
        launch_matmul_bf16_async<false, false>(
            targets, tiles, rows, m, batch_size, accumulate, nullptr
        );
    }
    CUDA_CHECK(cudaGetLastError());
}

void matmul_silu_bf16(
    __nv_bfloat16 *hidden, const std::bfloat16_t *x, const std::bfloat16_t *gate,
    const std::bfloat16_t *up, int hidden_dim, int m, int batch_size
) {
    const auto *rows = reinterpret_cast<const __nv_bfloat16*>(x);
    MatmulTargets targets{};
    targets.weights[0] = reinterpret_cast<const __nv_bfloat16*>(gate);
    targets.weights[1] = reinterpret_cast<const __nv_bfloat16*>(up);
    targets.n[0] = hidden_dim;
    const int tiles = (hidden_dim + kMatmulOutputs / 2 - 1) / (kMatmulOutputs / 2);
    targets.tiles[0] = tiles;
    if (aligned_rows(rows, m) && aligned_rows(gate, m) && aligned_rows(up, m)) {
        launch_matmul_bf16_async<true, true>(targets, tiles, rows, m, batch_size, false, hidden);
    } else {
        launch_matmul_bf16_async<false, true>(targets, tiles, rows, m, batch_size, false, hidden);
    }
    CUDA_CHECK(cudaGetLastError());
}

__global__ void round_bf16_kernel(__nv_bfloat16 *out, const float *x, size_t count) {
    const auto index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        out[index] = to_bfloat(x[index]);
    }
}

__global__ void silu_multiply_round_kernel(
    __nv_bfloat16 *out, const float *first, const float *second, size_t count
) {
    const auto index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        out[index] = silu_multiply(first[index], second[index]);
    }
}

__global__ void matvec_warp(
    const float *x,
    const __nv_bfloat16 *weights,
    float *out,
    int n,
    int m
) {
    const int warp_in_block = threadIdx.x / warpSize;
    const int lane = threadIdx.x % warpSize;
    const int output = blockIdx.x * (blockDim.x / warpSize) + warp_in_block;
    if (output >= n) {
        return;
    }

    const auto *weight_row = weights + static_cast<size_t>(output) * m;
    float sum = 0.0f;
    for (int column = lane; column < m; column += warpSize) {
        sum += x[column] * to_float(weight_row[column]);
    }
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
        out[output] = sum;
    }
}

__device__ float warp_dot(const float *x, const __nv_bfloat16 *weight_row, int m, int lane) {
    float sum = 0.0f;
    for (int column = lane; column < m; column += warpSize) {
        sum += x[column] * to_float(weight_row[column]);
    }
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    return sum;
}

__global__ void matvec_add_warp(
    const float *x,
    const __nv_bfloat16 *weights,
    float *out,
    int n,
    int m
) {
    const int warp_in_block = threadIdx.x / warpSize;
    const int lane = threadIdx.x % warpSize;
    const int output = blockIdx.x * (blockDim.x / warpSize) + warp_in_block;
    if (output >= n) {
        return;
    }
    const float sum = warp_dot(x, weights + static_cast<size_t>(output) * m, m, lane);
    if (lane == 0) {
        out[output] += sum;
    }
}

__global__ void swiglu_warp(
    const float *x,
    const __nv_bfloat16 *w1,
    const __nv_bfloat16 *w3,
    float *out,
    int n,
    int m
) {
    const int warp_in_block = threadIdx.x / warpSize;
    const int lane = threadIdx.x % warpSize;
    const int output = blockIdx.x * (blockDim.x / warpSize) + warp_in_block;
    if (output >= n) {
        return;
    }
    const auto *gate_row = w1 + static_cast<size_t>(output) * m;
    const auto *up_row = w3 + static_cast<size_t>(output) * m;
    float gate = 0.0f;
    float up = 0.0f;
    for (int column = lane; column < m; column += warpSize) {
        const float value = x[column];
        gate += value * to_float(gate_row[column]);
        up += value * to_float(up_row[column]);
    }
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        gate += __shfl_down_sync(0xffffffff, gate, offset);
        up += __shfl_down_sync(0xffffffff, up, offset);
    }
    if (lane == 0) {
        out[output] = gate / (1.0f + expf(-gate)) * up;
    }
}

__global__ void project_qkv_warp(
    const float *x,
    const __nv_bfloat16 *wq,
    const __nv_bfloat16 *wk,
    const __nv_bfloat16 *wv,
    float *q,
    float *k,
    float *v,
    int q_dim,
    int kv_dim,
    int m
) {
    const int warp_in_block = threadIdx.x / warpSize;
    const int lane = threadIdx.x % warpSize;
    int output = blockIdx.x * (blockDim.x / warpSize) + warp_in_block;
    const __nv_bfloat16 *weights = wq;
    float *out = q;
    if (output >= q_dim) {
        output -= q_dim;
        weights = wk;
        out = k;
        if (output >= kv_dim) {
            output -= kv_dim;
            weights = wv;
            out = v;
            if (output >= kv_dim) {
                return;
            }
        }
    }
    const float sum = warp_dot(x, weights + static_cast<size_t>(output) * m, m, lane);
    if (lane == 0) {
        out[output] = sum;
    }
}

template <bool kRound>
__global__
void rmsnorm(
    const float * x,
    const __nv_bfloat16 *weights,
    float *out,
    float eps,
    int n,
    int batch_size,
    __nv_bfloat16 *rounded
) {
    // n * row is the inner
    int row = blockIdx.x;
    int tx = threadIdx.x;

    if (row >= batch_size){
        return;
    }

    const size_t offset = row * n;

    float sum_sq = 0.0f;

    for (int col = tx; col < n; col += blockDim.x) {
        sum_sq += x[offset + col] * x[offset + col];
    }

    extern __shared__ float shared_sum[];
    shared_sum[tx] = sum_sq;
    __syncthreads();

    // blockDim.x must be a power of two.
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tx < stride){
            shared_sum[tx] += shared_sum[tx + stride];
        }
        __syncthreads();
    }

    const float inv_rms =
        rsqrtf(shared_sum[0] / static_cast<float>(n) + eps);

    for (int col = tx; col < n; col += blockDim.x) {
        const float weight = to_float(weights[col]);
        const float value = x[offset + col] * inv_rms * weight;
        out[offset + col] = value;
        if constexpr (kRound) {
            rounded[offset + col] = to_bfloat(value);
        }
    }
}

__device__ inline void rotate_rope_pair(
    float& first,
    float& second,
    int rotary_index,
    int pos,
    float theta,
    int rotary_dim
) {
    const auto freq = 1.0f / powf(
        theta,
        static_cast<float>(rotary_index) / static_cast<float>(rotary_dim)
    );
    const auto angle = static_cast<float>(pos) * freq;
    float sine;
    float cosine;
    sincosf(angle, &sine, &cosine);

    const auto original_first = first;
    first = original_first * cosine - second * sine;
    second = original_first * sine + second * cosine;
}

__global__ void qk_norm_rope_cache_kernel(
    float *q,
    float *k,
    const float *v,
    __nv_bfloat16 *cache_k,
    __nv_bfloat16 *cache_v,
    const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    const std::int32_t *start,
    float norm_eps,
    float theta,
    int rotary_dim,
    int batch_size
) {
    const int pos = *start;
    const int row = blockIdx.x;
    const int q_rows = batch_size * n_heads;
    const bool is_query = row < q_rows;
    const int row_in_type = is_query ? row : row - q_rows;
    const int heads = is_query ? n_heads : n_kv_heads;
    const int token = row_in_type / heads;
    const int head = row_in_type % heads;
    const int token_dim = heads * head_dim;
    float *values = (is_query ? q : k) +
        static_cast<size_t>(token) * token_dim + head * head_dim;
    const auto *norm = is_query ? q_norm : k_norm;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        sum_sq += values[i] * values[i];
    }
    extern __shared__ float shared_sum[];
    shared_sum[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inverse_rms = rsqrtf(
        shared_sum[0] / static_cast<float>(head_dim) + norm_eps
    );
    const int position = pos + token;

    for (int pair = threadIdx.x; pair < head_dim / 2; pair += blockDim.x) {
        const int first_index = 2 * pair;
        const int second_index = first_index + 1;
        float first = values[first_index] * inverse_rms *
            to_float(norm[first_index]);
        float second = values[second_index] * inverse_rms *
            to_float(norm[second_index]);
        if (first_index < rotary_dim) {
            rotate_rope_pair(
                first, second, first_index, position, theta, rotary_dim
            );
        }
        values[first_index] = first;
        values[second_index] = second;

        if (!is_query) {
            const int kv_dim = n_kv_heads * head_dim;
            const auto cache_base =
                (static_cast<size_t>(pos) + token) * kv_dim +
                head * head_dim;
            cache_k[cache_base + first_index] = to_bfloat(first);
            cache_k[cache_base + second_index] = to_bfloat(second);
            const auto value_base = static_cast<size_t>(token) * kv_dim +
                head * head_dim;
            cache_v[cache_base + first_index] =
                to_bfloat(v[value_base + first_index]);
            cache_v[cache_base + second_index] =
                to_bfloat(v[value_base + second_index]);
        }
    }

    if ((head_dim & 1) != 0 && threadIdx.x == 0) {
        const int last = head_dim - 1;
        const float normalized = values[last] * inverse_rms * to_float(norm[last]);
        values[last] = normalized;
        if (!is_query) {
            const int kv_dim = n_kv_heads * head_dim;
            const auto cache_index =
                (static_cast<size_t>(pos) + token) * kv_dim +
                head * head_dim + last;
            cache_k[cache_index] = to_bfloat(normalized);
            cache_v[cache_index] = to_bfloat(
                v[static_cast<size_t>(token) * kv_dim + head * head_dim + last]
            );
        }
    }
}

__global__ void attention_scores_kernel(
    float *scores,
    const float *q,
    const __nv_bfloat16 *k,
    int head_dim,
    int n_heads,
    int n_kv_heads,
    const std::int32_t *start,
    int max_seq_len,
    int batch_size
) {
    const int row = blockIdx.x;
    const int batch = row / n_heads;
    const int head = row % n_heads;
    if (batch >= batch_size) {
        return;
    }
    const int kv_head = head / (n_heads / n_kv_heads);
    const int kv_len = *start + 1 + batch;
    const int cache_stride = n_kv_heads * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float *query = q + static_cast<size_t>(row) * head_dim;
    float *row_scores = scores + static_cast<size_t>(row) * max_seq_len;

    const int warps = blockDim.x / warpSize;
    const int lane = threadIdx.x % warpSize;
    for (int token = blockIdx.y * warps + threadIdx.x / warpSize; token < kv_len;
         token += gridDim.y * warps) {
        const auto *key = k + static_cast<size_t>(token) * cache_stride +
            kv_head * head_dim;
        float sum = 0.0f;
        for (int i = lane; i < head_dim; i += warpSize) {
            sum += query[i] * to_float(key[i]);
        }
        for (int offset = warpSize / 2; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        if (lane == 0) {
            row_scores[token] = sum * scale;
        }
    }
}

constexpr int kScoreTokens = 4;
constexpr int kScoreChunk = 4;
constexpr int kScoreThreads = 256;

__global__ void __launch_bounds__(kScoreThreads) attention_scores_decode_kernel(
    float *scores,
    const float *q,
    const __nv_bfloat16 *k,
    int head_dim,
    int n_heads,
    int n_kv_heads,
    const std::int32_t *start,
    int max_seq_len
) {
    const int head = blockIdx.x;
    const int kv_head = head / (n_heads / n_kv_heads);
    const int kv_len = *start + 1;
    const int cache_stride = n_kv_heads * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float *query = q + static_cast<size_t>(head) * head_dim;
    float *row_scores = scores + static_cast<size_t>(head) * max_seq_len;

    const int warps = blockDim.x / warpSize;
    const int lane = threadIdx.x % warpSize;
    const int step = gridDim.y * warps;
    for (int token = blockIdx.y * warps + threadIdx.x / warpSize; token < kv_len;
         token += kScoreTokens * step) {
        const __nv_bfloat16 *keys[kScoreTokens];
        float sums[kScoreTokens];
#pragma unroll
        for (int u = 0; u < kScoreTokens; ++u) {
            keys[u] = k + static_cast<size_t>(min(token + u * step, kv_len - 1)) * cache_stride +
                kv_head * head_dim;
            sums[u] = 0.0f;
        }
        for (int base = lane; base < head_dim; base += warpSize * kScoreChunk) {
            float query_values[kScoreChunk];
            float key_values[kScoreTokens][kScoreChunk];
#pragma unroll
            for (int c = 0; c < kScoreChunk; ++c) {
                const int i = base + c * warpSize;
                query_values[c] = i < head_dim ? query[i] : 0.0f;
#pragma unroll
                for (int u = 0; u < kScoreTokens; ++u) {
                    key_values[u][c] = i < head_dim ? to_float(keys[u][i]) : 0.0f;
                }
            }
#pragma unroll
            for (int c = 0; c < kScoreChunk; ++c) {
                if (base + c * warpSize < head_dim) {
#pragma unroll
                    for (int u = 0; u < kScoreTokens; ++u) {
                        sums[u] += query_values[c] * key_values[u][c];
                    }
                }
            }
        }
        for (int offset = warpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
            for (int u = 0; u < kScoreTokens; ++u) {
                sums[u] += __shfl_down_sync(0xffffffff, sums[u], offset);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int u = 0; u < kScoreTokens; ++u) {
                if (token + u * step < kv_len) {
                    row_scores[token + u * step] = sums[u] * scale;
                }
            }
        }
    }
}

__global__ void softmax_rows_kernel(
    float *scores,
    int n_heads,
    const std::int32_t *start,
    int max_seq_len,
    int batch_size
) {
    const int row = blockIdx.x;
    const int batch = row / n_heads;
    if (batch >= batch_size) {
        return;
    }
    const int kv_len = *start + 1 + batch;
    float *row_scores = scores + static_cast<size_t>(row) * max_seq_len;
    extern __shared__ float scratch[];

    float local_max = -FLT_MAX;
    for (int token = threadIdx.x; token < kv_len; token += blockDim.x) {
        local_max = fmaxf(local_max, row_scores[token]);
    }
    scratch[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] =
                fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float maximum = scratch[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int token = threadIdx.x; token < kv_len; token += blockDim.x) {
        const float value = expf(row_scores[token] - maximum);
        row_scores[token] = value;
        local_sum += value;
    }
    scratch[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float inverse_sum = 1.0f / scratch[0];
    for (int token = threadIdx.x; token < kv_len; token += blockDim.x) {
        row_scores[token] *= inverse_sum;
    }
}

__global__ void attention_output_kernel(
    float *out,
    const float *scores,
    const __nv_bfloat16 *v,
    int head_dim,
    int n_heads,
    int n_kv_heads,
    const std::int32_t *start,
    int max_seq_len,
    int batch_size
) {
    const auto index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto count =
        static_cast<size_t>(batch_size) * n_heads * head_dim;
    if (index >= count) {
        return;
    }
    const int component = index % head_dim;
    const int row = index / head_dim;
    const int batch = row / n_heads;
    const int head = row % n_heads;
    const int kv_head = head / (n_heads / n_kv_heads);
    const int kv_len = *start + 1 + batch;
    const int cache_stride = n_kv_heads * head_dim;
    const float *row_scores = scores + static_cast<size_t>(row) * max_seq_len;

    float sum = 0.0f;
    for (int token = 0; token < kv_len; ++token) {
        const auto value_index = static_cast<size_t>(token) * cache_stride +
            kv_head * head_dim + component;
        sum += row_scores[token] * to_float(v[value_index]);
    }
    out[index] = sum;
}

constexpr int kOutputThreads = 256;
constexpr int kOutputSlice = 32;
constexpr int kOutputTile = 128;
constexpr int kOutputLoads = kOutputTile * kOutputSlice / kOutputThreads;

__global__ void __launch_bounds__(kOutputThreads) attention_output_tiled_kernel(
    float *out,
    const float *scores,
    const __nv_bfloat16 *v,
    int head_dim,
    int n_heads,
    int n_kv_heads,
    const std::int32_t *start,
    int max_seq_len
) {
    const int slices = (head_dim + kOutputSlice - 1) / kOutputSlice;
    const int row = blockIdx.x / slices;
    const int first = (blockIdx.x % slices) * kOutputSlice;
    const int kv_head = row / (n_heads / n_kv_heads);
    const int kv_len = *start + 1;
    const int cache_stride = n_kv_heads * head_dim;
    const int width = min(kOutputSlice, head_dim - first);
    const float *row_scores = scores + static_cast<size_t>(row) * max_seq_len;
    const __nv_bfloat16 *values = v + kv_head * head_dim + first;

    __shared__ float tile_values[kOutputTile][kOutputSlice];
    __shared__ float tile_scores[kOutputTile];
    constexpr int kRowsPerPass = kOutputThreads / kOutputSlice;
    const int lane_row = threadIdx.x / kOutputSlice;
    const int component = threadIdx.x % kOutputSlice;
    __nv_bfloat16 staged[kOutputLoads];
    float staged_score = 0.0f;
    const auto load = [&](int base) {
        const __nv_bfloat16 *source =
            values + static_cast<size_t>(base + lane_row) * cache_stride + component;
#pragma unroll
        for (int i = 0; i < kOutputLoads; ++i) {
            const int token = base + lane_row + i * kRowsPerPass;
            staged[i] = token < kv_len && component < width
                ? source[static_cast<size_t>(i) * kRowsPerPass * cache_stride]
                : __ushort_as_bfloat16(0);
        }
        if (threadIdx.x < kOutputTile && base + threadIdx.x < kv_len) {
            staged_score = row_scores[base + threadIdx.x];
        }
    };

    float sum = 0.0f;
    load(0);
    for (int base = 0; base < kv_len; base += kOutputTile) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kOutputLoads; ++i) {
            tile_values[lane_row + i * kRowsPerPass][component] = to_float(staged[i]);
        }
        if (threadIdx.x < kOutputTile) {
            tile_scores[threadIdx.x] = staged_score;
        }
        __syncthreads();
        if (base + kOutputTile < kv_len) {
            load(base + kOutputTile);
        }
        if (threadIdx.x < kOutputSlice) {
            const int count = min(kOutputTile, kv_len - base);
            for (int token = 0; token < count; ++token) {
                sum += tile_scores[token] * tile_values[token][threadIdx.x];
            }
        }
    }
    if (threadIdx.x < width) {
        out[static_cast<size_t>(row) * head_dim + first + threadIdx.x] = sum;
    }
}

constexpr int kFlashThreads = 128;
constexpr int kFlashTile = 64;
constexpr int kFlashScoreStride = kFlashTile + 4;

template <int kDimTiles>
constexpr int kFlashStride = kDimTiles * 16 + 8;

template <int kDimTiles>
constexpr int flash_shared_bytes() {
    constexpr int values = kFlashTile * kFlashStride<kDimTiles> * 2;
    constexpr int scores = kFlashTile * kFlashScoreStride * 4;
    return (values > scores ? values : scores) + values + kFlashTile * 4;
}

__device__ void load_flash_tile(
    __nv_bfloat16 *tile,
    const __nv_bfloat16 *source,
    int rows,
    int head_dim,
    int padded_dim,
    int stride,
    int row_stride
) {
    if (head_dim % 8 == 0) {
        const int chunks = padded_dim / 8;
        for (int i = threadIdx.x; i < kFlashTile * chunks; i += kFlashThreads) {
            const int row = i / chunks;
            const int column = (i % chunks) * 8;
            uint4 packed = make_uint4(0, 0, 0, 0);
            if (row < rows && column < head_dim) {
                packed = *reinterpret_cast<const uint4*>(
                    source + static_cast<size_t>(row) * row_stride + column
                );
            }
            *reinterpret_cast<uint4*>(tile + row * stride + column) = packed;
        }
        return;
    }
    for (int i = threadIdx.x; i < kFlashTile * padded_dim; i += kFlashThreads) {
        const int row = i / padded_dim;
        const int column = i % padded_dim;
        tile[row * stride + column] = row < rows && column < head_dim
            ? source[static_cast<size_t>(row) * row_stride + column]
            : __float2bfloat16(0.0f);
    }
}

template <int kDimTiles>
__global__ void __launch_bounds__(kFlashThreads) attention_prompt_bf16_kernel(
    float *out,
    __nv_bfloat16 *rounded,
    const float *q,
    const __nv_bfloat16 *cache_k,
    const __nv_bfloat16 *cache_v,
    int head_dim,
    int n_heads,
    int n_kv_heads,
    const std::int32_t *start,
    int batch_size
) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int kDims = kDimTiles * 16;
    constexpr int kStride = kFlashStride<kDimTiles>;
    constexpr int kValues = kFlashTile * kStride * 2;
    constexpr int kScores = kFlashTile * kFlashScoreStride * 4;
    using Accumulator = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
    constexpr int kFlashWeightStride = kFlashTile + 8;

    extern __shared__ __align__(128) unsigned char flash_shared[];
    auto *keys = reinterpret_cast<__nv_bfloat16*>(flash_shared);
    auto *values = reinterpret_cast<__nv_bfloat16*>(
        flash_shared + (kValues > kScores ? kValues : kScores)
    );
    auto *row_factor = reinterpret_cast<float*>(
        flash_shared + (kValues > kScores ? kValues : kScores) + kValues
    );

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int first = (gridDim.x - 1 - blockIdx.x) * kFlashTile;
    const int head = blockIdx.y;
    const int kv_head = head / (n_heads / n_kv_heads);
    const int pos = *start;
    const int queries = min(kFlashTile, batch_size - first);
    const int kv_len = pos + first + queries;
    const int q_stride = n_heads * head_dim;
    const int kv_stride = n_kv_heads * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));
    auto *warp_scores = reinterpret_cast<float*>(flash_shared) + warp * 16 * kFlashScoreStride;
    auto *warp_weights = reinterpret_cast<__nv_bfloat16*>(warp_scores);

    for (int i = lane; i < 16 * 16; i += 32) {
        warp_scores[(i / 16) * kFlashScoreStride + i % 16] = static_cast<float>(i / 16);
    }
    __syncwarp();
    Accumulator layout;
    wmma::load_matrix_sync(layout, warp_scores, kFlashScoreStride, wmma::mem_row_major);
    int fragment_row[Accumulator::num_elements];
    for (int i = 0; i < Accumulator::num_elements; ++i) {
        fragment_row[i] = warp * 16 + static_cast<int>(layout.x[i]);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < kFlashTile * kDims; i += kFlashThreads) {
        const int row = i / kDims;
        const int column = i % kDims;
        float value = 0.0f;
        if (row < queries && column < head_dim) {
            value = q[static_cast<size_t>(first + row) * q_stride + head * head_dim + column];
        }
        keys[row * kStride + column] = __float2bfloat16(value);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> query[kDimTiles];
    for (int d = 0; d < kDimTiles; ++d) {
        wmma::load_matrix_sync(query[d], keys + warp * 16 * kStride + d * 16, kStride);
    }
    Accumulator output[kDimTiles];
    for (int d = 0; d < kDimTiles; ++d) {
        wmma::fill_fragment(output[d], 0.0f);
    }

    const int row = lane / 2;
    const int half = lane % 2;
    const int query_position = pos + first + warp * 16 + row;
    const bool active = first + warp * 16 + row < batch_size;
    float maximum = -FLT_MAX;
    float total = 0.0f;
    const auto *key_source = cache_k + kv_head * head_dim;
    const auto *value_source = cache_v + kv_head * head_dim;

    for (int base = 0; base < kv_len; base += kFlashTile) {
        const int rows = min(kFlashTile, kv_len - base);
        __syncthreads();
        load_flash_tile(
            keys, key_source + static_cast<size_t>(base) * kv_stride, rows, head_dim, kDims,
            kStride, kv_stride
        );
        load_flash_tile(
            values, value_source + static_cast<size_t>(base) * kv_stride, rows, head_dim,
            kDims, kStride, kv_stride
        );
        __syncthreads();

        Accumulator scores[kFlashTile / 16];
        for (int j = 0; j < kFlashTile / 16; ++j) {
            wmma::fill_fragment(scores[j], 0.0f);
            for (int d = 0; d < kDimTiles; ++d) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> key;
                wmma::load_matrix_sync(key, keys + j * 16 * kStride + d * 16, kStride);
                wmma::mma_sync(scores[j], query[d], key, scores[j]);
            }
        }
        __syncthreads();
        for (int j = 0; j < kFlashTile / 16; ++j) {
            wmma::store_matrix_sync(
                warp_scores + j * 16, scores[j], kFlashScoreStride, wmma::mem_row_major
            );
        }
        __syncwarp();

        float weights[kFlashTile / 2];
        float tile_maximum = -FLT_MAX;
        for (int i = 0; i < kFlashTile / 2; ++i) {
            const int column = half * (kFlashTile / 2) + i;
            const bool visible = active && base + column <= query_position;
            weights[i] = visible ? warp_scores[row * kFlashScoreStride + column] * scale : -FLT_MAX;
            tile_maximum = fmaxf(tile_maximum, weights[i]);
        }
        tile_maximum = fmaxf(tile_maximum, __shfl_xor_sync(0xffffffff, tile_maximum, 1));
        const float next = fmaxf(maximum, tile_maximum);
        const float factor = next == -FLT_MAX ? 1.0f : expf(maximum - next);
        float sum = 0.0f;
        for (int i = 0; i < kFlashTile / 2; ++i) {
            weights[i] = weights[i] == -FLT_MAX ? 0.0f : expf(weights[i] - next);
            sum += weights[i];
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        total = total * factor + sum;
        maximum = next;
        __syncwarp();
        for (int i = 0; i < kFlashTile / 2; ++i) {
            warp_weights[row * kFlashWeightStride + half * (kFlashTile / 2) + i] =
                __float2bfloat16(weights[i]);
        }
        if (half == 0) {
            row_factor[warp * 16 + row] = factor;
        }
        __syncwarp();

        for (int d = 0; d < kDimTiles; ++d) {
            for (int i = 0; i < Accumulator::num_elements; ++i) {
                output[d].x[i] *= row_factor[fragment_row[i]];
            }
        }
        for (int j = 0; j < kFlashTile / 16; ++j) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> weight;
            wmma::load_matrix_sync(weight, warp_weights + j * 16, kFlashWeightStride);
            for (int d = 0; d < kDimTiles; ++d) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> value;
                wmma::load_matrix_sync(value, values + j * 16 * kStride + d * 16, kStride);
                wmma::mma_sync(output[d], weight, value, output[d]);
            }
        }
    }

    __syncwarp();
    if (half == 0) {
        row_factor[warp * 16 + row] = total > 0.0f ? 1.0f / total : 0.0f;
    }
    __syncwarp();
    for (int d = 0; d < kDimTiles; ++d) {
        for (int i = 0; i < Accumulator::num_elements; ++i) {
            output[d].x[i] *= row_factor[fragment_row[i]];
        }
    }
    constexpr int kGroup = kDimTiles < 4 ? kDimTiles : 4;
    for (int group = 0; group < kDimTiles; group += kGroup) {
        __syncwarp();
        for (int d = 0; d < kGroup; ++d) {
            wmma::store_matrix_sync(
                warp_scores + d * 16, output[group + d], kFlashScoreStride, wmma::mem_row_major
            );
        }
        __syncwarp();
        for (int i = lane; i < 16 * kGroup * 16; i += 32) {
            const int r = i / (kGroup * 16);
            const int column = group * 16 + i % (kGroup * 16);
            const int token = first + warp * 16 + r;
            if (token < batch_size && column < head_dim) {
                const auto index = static_cast<size_t>(token) * q_stride + head * head_dim + column;
                const float value = warp_scores[r * kFlashScoreStride + column - group * 16];
                out[index] = value;
                if (rounded != nullptr) {
                    rounded[index] = to_bfloat(value);
                }
            }
        }
    }
#endif
}

__global__ void silu_multiply_kernel(float *first, const float *second, size_t count) {
    const auto index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        const float value = first[index];
        first[index] = value / (1.0f + expf(-value)) * second[index];
    }
}

__global__ void add_kernel(float *destination, const float *source, size_t count) {
    const auto index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        destination[index] += source[index];
    }
}

__global__ void embedding_kernel(
    float *out,
    const __nv_bfloat16 *table,
    const std::int32_t *tokens,
    int dim
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < dim) {
        const auto *row = table + static_cast<size_t>(tokens[blockIdx.y]) * dim;
        out[static_cast<size_t>(blockIdx.y) * dim + index] = to_float(row[index]);
    }
}

__device__ inline void keep_greater(
    float& maximum, int& index, float other_maximum, int other_index
) {
    if (other_maximum > maximum || (other_maximum == maximum && other_index < index)) {
        maximum = other_maximum;
        index = other_index;
    }
}

template <int kThreads>
__device__ void reduce_greatest(float maximum, int index, float* maxima, int* indices) {
    maxima[threadIdx.x] = maximum;
    indices[threadIdx.x] = index;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            keep_greater(
                maxima[threadIdx.x], indices[threadIdx.x],
                maxima[threadIdx.x + stride], indices[threadIdx.x + stride]
            );
        }
        __syncthreads();
    }
}

constexpr int kSelectThreads = 256;

__global__ void select_partial_kernel(
    float *partial_values,
    std::int32_t *partial_indices,
    const float *values,
    int count,
    float *copies,
    size_t copy_stride,
    const std::uint32_t *selections
) {
    __shared__ float maxima[kSelectThreads];
    float *copy = copies ? copies + (*selections % 2) * copy_stride : nullptr;
    __shared__ int indices[kSelectThreads];
    float local_max = -FLT_MAX;
    int local_index = 0;
    for (int index = blockIdx.x * kSelectThreads + threadIdx.x; index < count;
         index += gridDim.x * kSelectThreads) {
        const float value = values[index];
        if (copy) {
            copy[index] = value;
        }
        keep_greater(local_max, local_index, value, index);
    }
    reduce_greatest<kSelectThreads>(local_max, local_index, maxima, indices);
    if (threadIdx.x == 0) {
        partial_values[blockIdx.x] = maxima[0];
        partial_indices[blockIdx.x] = indices[0];
    }
}

__global__ void select_final_kernel(
    std::int32_t *tokens,
    std::uint32_t *selections,
    int ring_size,
    std::int32_t *inputs,
    const float *partial_values,
    const std::int32_t *partial_indices
) {
    __shared__ float maxima[kSelectBlocks];
    __shared__ int indices[kSelectBlocks];
    reduce_greatest<kSelectBlocks>(
        partial_values[threadIdx.x], partial_indices[threadIdx.x], maxima, indices
    );
    if (threadIdx.x == 0) {
        const std::int32_t token = indices[0];
        const std::uint32_t selection = selections ? *selections : 0;
        tokens[selection % ring_size] = token;
        if (selections) {
            *selections = selection + 1;
        }
        if (inputs) {
            inputs[0] += inputs[1];
            inputs[1] = 1;
            inputs[2] = token;
        }
    }
}

__device__
float silu(float x) {
    return x / (1.0f + expf(-x));
}

void matmul_gpu(
    float* out,
    const float* x,
    const std::bfloat16_t* weights,
    int n,
    int m,
    int batch_size
) {
    const auto* bf16_weights = reinterpret_cast<const __nv_bfloat16*>(weights);
    if (batch_size == 1) {
        constexpr int threads = 256;
        constexpr int outputs_per_block = threads / 32;
        const int blocks = (n + outputs_per_block - 1) / outputs_per_block;
        matvec_warp<<<blocks, threads>>>(x, bf16_weights, out, n, m);
    } else if (batch_size <= 32) {
        launch_matmul_tiled<2, 2>(out, x, bf16_weights, n, m, batch_size);
    } else {
        launch_matmul_tiled<4, 4>(out, x, bf16_weights, n, m, batch_size);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_gpu(
    float *out,
    const float *x,
    const std::bfloat16_t *weights,
    float eps,
    int n,
    int batch_size
) {
    int threads = 256;
    size_t shared_bytes = threads * sizeof(float);
    rmsnorm<false><<<batch_size, threads, shared_bytes>>>(
        x, reinterpret_cast<const __nv_bfloat16*>(weights), out, eps, n, batch_size, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_bf16_gpu(
    float *out,
    std::bfloat16_t *rounded,
    const float *x,
    const std::bfloat16_t *weights,
    float eps,
    int n,
    int batch_size
) {
    int threads = 256;
    size_t shared_bytes = threads * sizeof(float);
    rmsnorm<true><<<batch_size, threads, shared_bytes>>>(
        x, reinterpret_cast<const __nv_bfloat16*>(weights), out, eps, n, batch_size,
        reinterpret_cast<__nv_bfloat16*>(rounded)
    );
    CUDA_CHECK(cudaGetLastError());
}

void qk_norm_rope_and_update_cache(
    float *q,
    float *k,
    const float *v,
    std::bfloat16_t *cache_k,
    std::bfloat16_t *cache_v,
    const std::bfloat16_t *q_norm,
    const std::bfloat16_t *k_norm,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    const std::int32_t *start,
    float norm_eps,
    float theta,
    int rotary_dim,
    int batch_size
) {
    constexpr int threads = 256;
    const int blocks = batch_size * (n_heads + n_kv_heads);
    qk_norm_rope_cache_kernel<<<blocks, threads, threads * sizeof(float)>>>(
        q,
        k,
        v,
        reinterpret_cast<__nv_bfloat16*>(cache_k),
        reinterpret_cast<__nv_bfloat16*>(cache_v),
        reinterpret_cast<const __nv_bfloat16*>(q_norm),
        reinterpret_cast<const __nv_bfloat16*>(k_norm),
        n_heads,
        n_kv_heads,
        head_dim,
        start,
        norm_eps,
        theta,
        rotary_dim,
        batch_size
    );
    CUDA_CHECK(cudaGetLastError());
}

namespace {

constexpr int kScoreWarps = kScoreThreads / 32;

int attention_score_slots() {
    static const int slots = [] {
        int device = 0;
        int processors = 0;
        int per_processor = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(
            &processors, cudaDevAttrMultiProcessorCount, device
        ));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_processor, attention_scores_decode_kernel, kScoreThreads, 0
        ));
        return processors * per_processor;
    }();
    return slots;
}

}  // namespace

void attn_gpu(
    float *out,
    float *atth,
    const float *q,
    const std::bfloat16_t *k,
    const std::bfloat16_t *v,
    int head_dim,
    int n_heads,
    int n_kv_heads,
    const std::int32_t *start,
    int max_seq_len,
    int batch_size
) {
    constexpr int threads = 256;
    const int rows = batch_size * n_heads;
    if (batch_size == 1) {
        const int most = (max_seq_len + kScoreWarps - 1) / kScoreWarps;
        const int spread = std::clamp(attention_score_slots() / rows, 1, most);
        attention_scores_decode_kernel<<<dim3(rows, spread), kScoreThreads>>>(
            atth,
            q,
            reinterpret_cast<const __nv_bfloat16*>(k),
            head_dim,
            n_heads,
            n_kv_heads,
            start,
            max_seq_len
        );
    } else {
        attention_scores_kernel<<<rows, threads>>>(
            atth,
            q,
            reinterpret_cast<const __nv_bfloat16*>(k),
            head_dim,
            n_heads,
            n_kv_heads,
            start,
            max_seq_len,
            batch_size
        );
    }
    CUDA_CHECK(cudaGetLastError());
    softmax_rows_kernel<<<rows, threads, threads * sizeof(float)>>>(
        atth, n_heads, start, max_seq_len, batch_size
    );
    CUDA_CHECK(cudaGetLastError());
    if (batch_size == 1) {
        const int slices = (head_dim + kOutputSlice - 1) / kOutputSlice;
        attention_output_tiled_kernel<<<rows * slices, kOutputThreads>>>(
            out,
            atth,
            reinterpret_cast<const __nv_bfloat16*>(v),
            head_dim,
            n_heads,
            n_kv_heads,
            start,
            max_seq_len
        );
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const auto count = static_cast<size_t>(rows) * head_dim;
    const auto blocks = static_cast<unsigned int>((count + threads - 1) / threads);
    attention_output_kernel<<<blocks, threads>>>(
        out,
        atth,
        reinterpret_cast<const __nv_bfloat16*>(v),
        head_dim,
        n_heads,
        n_kv_heads,
        start,
        max_seq_len,
        batch_size
    );
    CUDA_CHECK(cudaGetLastError());
}

void ffn_gpu(
    float *out,
    float *lin1,
    float *lin2,
    const float *x,
    const std::bfloat16_t *w1,
    const std::bfloat16_t *w2,
    const std::bfloat16_t *w3,
    int hidden_dim,
    int dim,
    int batch_size
) {
    matmul_gpu(lin1, x, w1, hidden_dim, dim, batch_size);
    matmul_gpu(lin2, x, w3, hidden_dim, dim, batch_size);
    constexpr int threads = 256;
    const auto count = static_cast<size_t>(batch_size) * hidden_dim;
    const auto blocks = static_cast<unsigned int>((count + threads - 1) / threads);
    silu_multiply_kernel<<<blocks, threads>>>(lin1, lin2, count);
    CUDA_CHECK(cudaGetLastError());
    matmul_gpu(out, lin1, w2, dim, hidden_dim, batch_size);
}

void project_qkv_gpu(
    float *q,
    float *k,
    float *v,
    const float *x,
    const std::bfloat16_t *wq,
    const std::bfloat16_t *wk,
    const std::bfloat16_t *wv,
    int q_dim,
    int kv_dim,
    int m,
    int batch_size
) {
    if (batch_size != 1) {
        matmul_gpu(q, x, wq, q_dim, m, batch_size);
        matmul_gpu(k, x, wk, kv_dim, m, batch_size);
        matmul_gpu(v, x, wv, kv_dim, m, batch_size);
        return;
    }
    constexpr int threads = 256;
    constexpr int outputs_per_block = threads / 32;
    const int outputs = q_dim + 2 * kv_dim;
    const int blocks = (outputs + outputs_per_block - 1) / outputs_per_block;
    project_qkv_warp<<<blocks, threads>>>(
        x, reinterpret_cast<const __nv_bfloat16*>(wq), reinterpret_cast<const __nv_bfloat16*>(wk),
        reinterpret_cast<const __nv_bfloat16*>(wv), q, k, v, q_dim, kv_dim, m
    );
    CUDA_CHECK(cudaGetLastError());
}

void matmul_add_gpu(
    float *out,
    float *scratch,
    const float *x,
    const std::bfloat16_t *weights,
    int n,
    int m,
    int batch_size
) {
    if (batch_size != 1) {
        matmul_gpu(scratch, x, weights, n, m, batch_size);
        add_gpu(out, scratch, static_cast<size_t>(batch_size) * n);
        return;
    }
    constexpr int threads = 256;
    constexpr int outputs_per_block = threads / 32;
    const int blocks = (n + outputs_per_block - 1) / outputs_per_block;
    matvec_add_warp<<<blocks, threads>>>(
        x, reinterpret_cast<const __nv_bfloat16*>(weights), out, n, m
    );
    CUDA_CHECK(cudaGetLastError());
}

void ffn_add_gpu(
    float *out,
    float *scratch,
    float *lin1,
    float *lin2,
    const float *x,
    const std::bfloat16_t *w1,
    const std::bfloat16_t *w2,
    const std::bfloat16_t *w3,
    int hidden_dim,
    int dim,
    int batch_size
) {
    if (batch_size != 1) {
        ffn_gpu(scratch, lin1, lin2, x, w1, w2, w3, hidden_dim, dim, batch_size);
        add_gpu(out, scratch, static_cast<size_t>(batch_size) * dim);
        return;
    }
    constexpr int threads = 256;
    constexpr int outputs_per_block = threads / 32;
    const int blocks = (hidden_dim + outputs_per_block - 1) / outputs_per_block;
    swiglu_warp<<<blocks, threads>>>(
        x, reinterpret_cast<const __nv_bfloat16*>(w1), reinterpret_cast<const __nv_bfloat16*>(w3),
        lin1, hidden_dim, dim
    );
    CUDA_CHECK(cudaGetLastError());
    matmul_add_gpu(out, scratch, lin1, w2, dim, hidden_dim, 1);
}

template <int kDimTiles>
void launch_attention_prompt_bf16(
    float *out, __nv_bfloat16 *rounded, const float *q, const __nv_bfloat16 *k,
    const __nv_bfloat16 *v, int head_dim, int n_heads, int n_kv_heads, const std::int32_t *start,
    int batch_size
) {
    const dim3 grid((batch_size + kFlashTile - 1) / kFlashTile, n_heads);
    attention_prompt_bf16_kernel<kDimTiles>
        <<<grid, kFlashThreads, flash_shared_bytes<kDimTiles>()>>>(
            out, rounded, q, k, v, head_dim, n_heads, n_kv_heads, start, batch_size
        );
    CUDA_CHECK(cudaGetLastError());
}

void attn_prompt_bf16_gpu(
    float *out,
    std::bfloat16_t *rounded,
    const float *q,
    const std::bfloat16_t *k,
    const std::bfloat16_t *v,
    int head_dim,
    int n_heads,
    int n_kv_heads,
    const std::int32_t *start,
    int batch_size
) {
    const auto *keys = reinterpret_cast<const __nv_bfloat16*>(k);
    const auto *values = reinterpret_cast<const __nv_bfloat16*>(v);
    auto *copy = reinterpret_cast<__nv_bfloat16*>(rounded);
    const int tiles = (head_dim + 15) / 16;
    if (tiles <= 1) {
        launch_attention_prompt_bf16<1>(
            out, copy, q, keys, values, head_dim, n_heads, n_kv_heads, start, batch_size
        );
    } else if (tiles <= 2) {
        launch_attention_prompt_bf16<2>(
            out, copy, q, keys, values, head_dim, n_heads, n_kv_heads, start, batch_size
        );
    } else if (tiles <= 4) {
        launch_attention_prompt_bf16<4>(
            out, copy, q, keys, values, head_dim, n_heads, n_kv_heads, start, batch_size
        );
    } else if (tiles * 16 <= kPromptAttentionMaxHeadDim) {
        static_assert(kPromptAttentionMaxHeadDim == 8 * 16);
        launch_attention_prompt_bf16<8>(
            out, copy, q, keys, values, head_dim, n_heads, n_kv_heads, start, batch_size
        );
    } else {
        fprintf(
            stderr, "prompt attention supports head_dim up to %d, got %d\n",
            kPromptAttentionMaxHeadDim, head_dim
        );
        std::abort();
    }
}

bool bf16_matmul_cuda() {
    static const bool available = [] {
        int device = 0;
        int major = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, matmul_bf16_async<true, false>));
        return major >= 8 && attributes.ptxVersion >= 80;
    }();
    return available;
}

void round_bf16_gpu(std::bfloat16_t *out, const float *x, size_t count) {
    if (count == 0) {
        return;
    }
    constexpr int threads = 256;
    const auto blocks = static_cast<unsigned int>((count + threads - 1) / threads);
    round_bf16_kernel<<<blocks, threads>>>(reinterpret_cast<__nv_bfloat16*>(out), x, count);
    CUDA_CHECK(cudaGetLastError());
}

void matmul_bf16_gpu(
    float *out,
    const std::bfloat16_t *x,
    const std::bfloat16_t *weights,
    int n,
    int m,
    int batch_size,
    bool accumulate
) {
    MatmulTargets targets{};
    targets.weights[0] = reinterpret_cast<const __nv_bfloat16*>(weights);
    targets.out[0] = out;
    targets.n[0] = n;
    matmul_bf16_targets(targets, 1, x, m, batch_size, accumulate);
}

void project_qkv_bf16_gpu(
    float *q,
    float *k,
    float *v,
    std::bfloat16_t *rounded,
    const float *x,
    const std::bfloat16_t *wq,
    const std::bfloat16_t *wk,
    const std::bfloat16_t *wv,
    int q_dim,
    int kv_dim,
    int m,
    int batch_size
) {
    if (x != nullptr) {
        round_bf16_gpu(rounded, x, static_cast<size_t>(batch_size) * m);
    }
    MatmulTargets targets{};
    const std::bfloat16_t *weights[] = {wq, wk, wv};
    float *outs[] = {q, k, v};
    const int dims[] = {q_dim, kv_dim, kv_dim};
    for (int i = 0; i < 3; ++i) {
        targets.weights[i] = reinterpret_cast<const __nv_bfloat16*>(weights[i]);
        targets.out[i] = outs[i];
        targets.n[i] = dims[i];
    }
    matmul_bf16_targets(targets, 3, rounded, m, batch_size, false);
}

void matmul_add_bf16_gpu(
    float *out,
    std::bfloat16_t *rounded,
    const float *x,
    const std::bfloat16_t *weights,
    int n,
    int m,
    int batch_size
) {
    if (x != nullptr) {
        round_bf16_gpu(rounded, x, static_cast<size_t>(batch_size) * m);
    }
    matmul_bf16_gpu(out, rounded, weights, n, m, batch_size, true);
}

size_t ffn_bf16_rounded_count(int hidden_dim, int dim, int batch_size) {
    const auto rows = static_cast<size_t>(batch_size);
    return (rows * dim + 7) / 8 * 8 + rows * hidden_dim;
}

void ffn_add_bf16_gpu(
    float *out,
    std::bfloat16_t *rounded,
    float *lin1,
    float *lin2,
    const float *x,
    const std::bfloat16_t *w1,
    const std::bfloat16_t *w2,
    const std::bfloat16_t *w3,
    int hidden_dim,
    int dim,
    int batch_size
) {
    if (x != nullptr) {
        round_bf16_gpu(rounded, x, static_cast<size_t>(batch_size) * dim);
    }
    const auto count = static_cast<size_t>(batch_size) * hidden_dim;
    std::bfloat16_t *hidden =
        rounded + ffn_bf16_rounded_count(hidden_dim, dim, batch_size) - count;
    if (batch_size > kMatmulSwitch) {
        matmul_silu_bf16(
            reinterpret_cast<__nv_bfloat16*>(hidden), rounded, w1, w3, hidden_dim, dim, batch_size
        );
    } else {
        MatmulTargets targets{};
        targets.weights[0] = reinterpret_cast<const __nv_bfloat16*>(w1);
        targets.weights[1] = reinterpret_cast<const __nv_bfloat16*>(w3);
        targets.out[0] = lin1;
        targets.out[1] = lin2;
        targets.n[0] = hidden_dim;
        targets.n[1] = hidden_dim;
        matmul_bf16_targets(targets, 2, rounded, dim, batch_size, false);
        constexpr int threads = 256;
        const auto blocks = static_cast<unsigned int>((count + threads - 1) / threads);
        silu_multiply_round_kernel<<<blocks, threads>>>(
            reinterpret_cast<__nv_bfloat16*>(hidden), lin1, lin2, count
        );
        CUDA_CHECK(cudaGetLastError());
    }
    matmul_bf16_gpu(out, hidden, w2, dim, hidden_dim, batch_size, true);
}

void add_gpu(float *destination, const float *source, size_t count) {
    if (count == 0) {
        return;
    }
    constexpr int threads = 256;
    const auto blocks = static_cast<unsigned int>((count + threads - 1) / threads);
    add_kernel<<<blocks, threads>>>(destination, source, count);
    CUDA_CHECK(cudaGetLastError());
}

void embedding_gpu(
    float *out,
    const std::bfloat16_t *table,
    const std::int32_t *tokens,
    int dim,
    int batch_size
) {
    constexpr int threads = 256;
    const dim3 blocks((dim + threads - 1) / threads, batch_size);
    embedding_kernel<<<blocks, threads>>>(
        out,
        reinterpret_cast<const __nv_bfloat16*>(table),
        tokens,
        dim
    );
    CUDA_CHECK(cudaGetLastError());
}

void select_token_gpu(
    std::int32_t *tokens,
    std::uint32_t *selections,
    int ring_size,
    std::int32_t *inputs,
    float *partial_values,
    std::int32_t *partial_indices,
    const float *values,
    int count,
    float *copies,
    size_t copy_stride
) {
    select_partial_kernel<<<kSelectBlocks, kSelectThreads>>>(
        partial_values, partial_indices, values, count,
        selections ? copies : nullptr, copy_stride, selections
    );
    CUDA_CHECK(cudaGetLastError());
    select_final_kernel<<<1, kSelectBlocks>>>(
        tokens, selections, ring_size, inputs, partial_values, partial_indices
    );
    CUDA_CHECK(cudaGetLastError());
}

__device__ float argmax_partial_values[kSelectBlocks];
__device__ std::int32_t argmax_partial_indices[kSelectBlocks];

void argmax_gpu(std::int32_t *out, const float *values, int count) {
    void* partial_values = nullptr;
    void* partial_indices = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress(&partial_values, argmax_partial_values));
    CUDA_CHECK(cudaGetSymbolAddress(&partial_indices, argmax_partial_indices));
    select_token_gpu(
        out, nullptr, 1, nullptr, static_cast<float*>(partial_values),
        static_cast<std::int32_t*>(partial_indices), values, count
    );
}

namespace {

template <typename... Kernels>
void load_kernels(Kernels... kernels) {
    for (const void* kernel : {reinterpret_cast<const void*>(kernels)...}) {
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    }
}

}  // namespace

extern "C" void load_kernels_cuda() {
    attention_score_slots();
    load_kernels(
        matmul_tiled<2, 2>,
        matmul_tiled<4, 4>,
        matmul_bf16_mma<1, 1, 64>,
        matmul_bf16_async<true, false>,
        matmul_bf16_async<false, false>,
        matmul_bf16_async<true, true>,
        matmul_bf16_async<false, true>,
        round_bf16_kernel,
        silu_multiply_round_kernel,
        matvec_warp,
        project_qkv_warp,
        matvec_add_warp,
        swiglu_warp,
        rmsnorm<false>,
        rmsnorm<true>,
        qk_norm_rope_cache_kernel,
        attention_scores_kernel,
        attention_scores_decode_kernel,
        softmax_rows_kernel,
        attention_output_kernel,
        attention_output_tiled_kernel,
        attention_prompt_bf16_kernel<1>,
        attention_prompt_bf16_kernel<2>,
        attention_prompt_bf16_kernel<4>,
        attention_prompt_bf16_kernel<8>,
        silu_multiply_kernel,
        add_kernel,
        embedding_kernel,
        select_partial_kernel,
        select_final_kernel
    );
}
#undef CUDA_CHECK
