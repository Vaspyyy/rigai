// RESEARCH.md §2.1, §4.2, §5.3: Direct RTX 3070 (GA104 SM 8.6) microbenchmarks.
// Measures on this exact card:
//   1. Sustained GDDR6 bandwidth vs 4 MB L2-pinned persisting bandwidth (cudaAccessPolicyWindow)
//   2. 46-SM wave-quantization penalty (46 vs 48 vs 64 CTAs)
//   3. Register-unpacked W4A16 vs W2A16 GEMV on Qwen-1.5B shapes & lm_head (152k vs 32k vocab!)
//
// Build: nvcc -O3 -arch=sm_86 kernels/bench_ga104.cu -o build/bench_ga104

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(x)                                                         \
    do {                                                                      \
        cudaError_t err__ = (x);                                              \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err__));                               \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// 1. Streaming read bandwidth kernel (128-bit vectorized loads)
__global__ void stream_read_u4(const uint4* __restrict__ data, size_t n_vec, float* __restrict__ out) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = idx; i < n_vec; i += stride) {
        uint4 v = __ldg(data + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) out[0] = (float)acc;
}

// 2. Repeated L2-resident read kernel (simulates MoR / L2-pinned small core)
__global__ void l2_repeat_read_u4(const uint4* __restrict__ data, size_t n_vec, int reps, float* __restrict__ out) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (int r = 0; r < reps; ++r) {
        for (size_t i = idx; i < n_vec; i += stride) {
            uint4 v = data[i];
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (acc == 0xdeadbeefu) out[0] = (float)acc;
}

// 3. W4A16 register-unpacked GEMV (batch=1): M rows, K cols packed as K/8 uint32 words
__global__ void gemv_w4a16(
    const uint32_t* __restrict__ W_q4,   // [M, K/8]
    const half* __restrict__ scales,     // [M]
    const half* __restrict__ x,          // [K]
    half* __restrict__ y,                // [M]
    int M, int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = (gridDim.x * blockDim.x) >> 5;
    int K_words = K >> 3;

    for (int row = warp_id; row < M; row += total_warps) {
        const uint32_t* w_row = W_q4 + (size_t)row * K_words;
        float sum = 0.0f;
        for (int kw = lane; kw < K_words; kw += 32) {
            uint32_t packed = __ldg(w_row + kw);
            int k0 = kw << 3;
            const half2* x2 = reinterpret_cast<const half2*>(x + k0);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __half22float2(x2[p]);
                int q0 = (int)((packed >> (p * 8)) & 0xFu) - 8;
                int q1 = (int)((packed >> (p * 8 + 4)) & 0xFu) - 8;
                sum = fmaf((float)q0, xf.x, sum);
                sum = fmaf((float)q1, xf.y, sum);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) {
            y[row] = __float2half(sum * __half2float(scales[row]));
        }
    }
}

// 4. W2A16 register-unpacked GEMV (batch=1): M rows, K cols packed as K/16 uint32 words (2 bits/weight)
__global__ void gemv_w2a16(
    const uint32_t* __restrict__ W_q2,   // [M, K/16]
    const half* __restrict__ scales,     // [M]
    const half* __restrict__ x,          // [K]
    half* __restrict__ y,                // [M]
    int M, int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = (gridDim.x * blockDim.x) >> 5;
    int K_words = K >> 4;

    for (int row = warp_id; row < M; row += total_warps) {
        const uint32_t* w_row = W_q2 + (size_t)row * K_words;
        float sum = 0.0f;
        for (int kw = lane; kw < K_words; kw += 32) {
            uint32_t packed = __ldg(w_row + kw);
            int k0 = kw << 4;
            const half2* x2 = reinterpret_cast<const half2*>(x + k0);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                float2 xf = __half22float2(x2[p]);
                int q0 = (int)((packed >> (p * 4)) & 0x3u) - 1;       // {-1, 0, +1, +2}
                int q1 = (int)((packed >> (p * 4 + 2)) & 0x3u) - 1;
                sum = fmaf((float)q0, xf.x, sum);
                sum = fmaf((float)q1, xf.y, sum);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) {
            y[row] = __float2half(sum * __half2float(scales[row]));
        }
    }
}

static float bench_event(void (*fn)(cudaStream_t, void*), void* ctx, int warmup, int iters) {
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreate(&st));
    for (int i = 0; i < warmup; ++i) fn(st, ctx);
    CUDA_CHECK(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, st));
    for (int i = 0; i < iters; ++i) fn(st, ctx);
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(st));
    return ms / (float)iters;
}

struct GemvCtx {
    uint32_t* W;
    half* scales;
    half* x;
    half* y;
    int M, K, grid, block;
    bool is_w2;
};

static void run_gemv(cudaStream_t st, void* p) {
    auto* c = (GemvCtx*)p;
    if (c->is_w2) {
        gemv_w2a16<<<c->grid, c->block, 0, st>>>(c->W, c->scales, c->x, c->y, c->M, c->K);
    } else {
        gemv_w4a16<<<c->grid, c->block, 0, st>>>(c->W, c->scales, c->x, c->y, c->M, c->K);
    }
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s | SMs: %d | L2: %.2f MiB | GlobalMem: %.2f GiB\n",
           prop.name, prop.multiProcessorCount,
           prop.l2CacheSize / (1024.0 * 1024.0),
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, 16));

    // --- 1. GDDR6 sustained streaming bandwidth (64 MiB) ---
    size_t big_bytes = 64ull * 1024 * 1024;
    uint4* d_big = nullptr;
    CUDA_CHECK(cudaMalloc(&d_big, big_bytes));
    CUDA_CHECK(cudaMemset(d_big, 1, big_bytes));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    // Warmup GPU boost clocks from P8 idle -> P0 steady-state (~150ms)
    for (int i = 0; i < 400; ++i) stream_read_u4<<<prop.multiProcessorCount * 4, 256>>>(d_big, big_bytes / 16, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < 50; ++i) stream_read_u4<<<prop.multiProcessorCount * 4, 256>>>(d_big, big_bytes / 16, d_out);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_big = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_big, e0, e1));
    double gddr_gbs = (big_bytes * 50.0) / (ms_big * 1e6);
    printf("GDDR6 Sustained Read (64 MiB):       %.1f GB/s (%.3f ms)\n", gddr_gbs, ms_big / 50.0f);
    CUDA_CHECK(cudaFree(d_big));

    // --- 2. L2-pinned bandwidth (inside persistingL2CacheMaxSize via cudaAccessPolicyWindow) ---
    printf("Persisting L2 Max Size: %.2f MiB (max accessPolicyWindow: %.2f MiB)\n",
           prop.persistingL2CacheMaxSize / (1024.0 * 1024.0),
           prop.accessPolicyMaxWindowSize / (1024.0 * 1024.0));
    size_t l2_bytes = prop.persistingL2CacheMaxSize > 0
        ? (size_t)(prop.persistingL2CacheMaxSize * 3 / 4)
        : (1024ull * 1024);
    l2_bytes = (l2_bytes / 16) * 16;
    uint4* d_l2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_l2, l2_bytes));
    CUDA_CHECK(cudaMemset(d_l2, 2, l2_bytes));
    if (prop.persistingL2CacheMaxSize > 0) {
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, prop.persistingL2CacheMaxSize));
    }
    cudaStream_t st_l2;
    CUDA_CHECK(cudaStreamCreate(&st_l2));
    if (prop.persistingL2CacheMaxSize > 0) {
        cudaStreamAttrValue attr = {};
        attr.accessPolicyWindow.base_ptr = d_l2;
        attr.accessPolicyWindow.num_bytes = l2_bytes;
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        CUDA_CHECK(cudaStreamSetAttribute(st_l2, cudaStreamAttributeAccessPolicyWindow, &attr));
    }

    int reps = 64;
    for (int i = 0; i < 5; ++i) l2_repeat_read_u4<<<prop.multiProcessorCount * 2, 256, 0, st_l2>>>(d_l2, l2_bytes / 16, reps, d_out);
    CUDA_CHECK(cudaStreamSynchronize(st_l2));
    CUDA_CHECK(cudaEventRecord(e0, st_l2));
    for (int i = 0; i < 20; ++i) l2_repeat_read_u4<<<prop.multiProcessorCount * 2, 256, 0, st_l2>>>(d_l2, l2_bytes / 16, reps, d_out);
    CUDA_CHECK(cudaEventRecord(e1, st_l2));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_l2 = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_l2, e0, e1));
    double l2_gbs = (l2_bytes * (double)reps * 20.0) / (ms_l2 * 1e6);
    printf("L2-Pinned Repeated Read (2.5 MiB):   %.1f GB/s (%.2fx GDDR6)\n", l2_gbs, l2_gbs / gddr_gbs);
    CUDA_CHECK(cudaStreamDestroy(st_l2));
    CUDA_CHECK(cudaFree(d_l2));

    // --- 3. W4A16 vs W2A16 GEMV + 46-SM grid wave comparison ---
    struct Shape { const char* name; int M; int K; };
    Shape shapes[] = {
        {"FFN_gate_1.5B [8960 x 1536]", 8960, 1536},
        {"LM_head_152k  [151936 x 1536]", 151936, 1536},
        {"LM_head_32k   [32768 x 1536]", 32768, 1536},
        {"LM_head_16k   [16384 x 1536]", 16384, 1536},
    };
    int grids[] = {46 * 4, 64 * 4}; // 46-SM aligned vs power-of-two

    for (auto& sh : shapes) {
        size_t w4_bytes = (size_t)sh.M * (sh.K / 2);
        size_t w2_bytes = (size_t)sh.M * (sh.K / 4);
        uint32_t *d_w4 = nullptr, *d_w2 = nullptr;
        half *d_s = nullptr, *d_x = nullptr, *d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w4, w4_bytes));
        CUDA_CHECK(cudaMalloc(&d_w2, w2_bytes));
        CUDA_CHECK(cudaMalloc(&d_s, sh.M * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x, sh.K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_y, sh.M * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_w4, 0x55, w4_bytes));
        CUDA_CHECK(cudaMemset(d_w2, 0x55, w2_bytes));
        CUDA_CHECK(cudaMemset(d_s, 0, sh.M * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_x, 0, sh.K * sizeof(half)));

        for (int g : grids) {
            GemvCtx c4{d_w4, d_s, d_x, d_y, sh.M, sh.K, g, 256, false};
            GemvCtx c2{d_w2, d_s, d_x, d_y, sh.M, sh.K, g, 256, true};
            float t4 = bench_event(run_gemv, &c4, 10, 60);
            float t2 = bench_event(run_gemv, &c2, 10, 60);
            printf("%-30s grid=%3d | W4A16: %.3f ms (%.0f GB/s) | W2A16: %.3f ms (%.0f GB/s) | W2 speedup: %.2fx\n",
                   sh.name, g, t4, w4_bytes / (t4 * 1e6), t2, w2_bytes / (t2 * 1e6), t4 / t2);
        }
        CUDA_CHECK(cudaFree(d_w4));
        CUDA_CHECK(cudaFree(d_w2));
        CUDA_CHECK(cudaFree(d_s));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y));
    }

    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
