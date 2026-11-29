#include "bwref_flush.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

struct bwref_ctx {
    int device = 0;
    size_t n_bytes = 128ULL << 20; // 128 MiB (> 20x 6 MiB L2 on RTX 3090)
    uint4 * buf_a = nullptr;
    uint4 * buf_b = nullptr;
    unsigned long long * sink = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop  = nullptr;
};

static __global__ void k_bwref_flush(const uint4 * __restrict__ src, size_t n_vec, unsigned long long * sink) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long acc = 0ULL;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec; i += stride) {
        const uint4 v = src[i];
        acc ^= static_cast<unsigned long long>(v.x) ^ (static_cast<unsigned long long>(v.y) << 1) ^
               static_cast<unsigned long long>(v.z) ^ static_cast<unsigned long long>(v.w);
    }
    if (acc == 0xDEADBEEFCAFEBABEULL) {
        *sink = acc;
    }
}

static __global__ void k_bwref_copy(const uint4 * __restrict__ src, uint4 * __restrict__ dst, size_t n_vec) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec; i += stride) {
        dst[i] = src[i];
    }
}

bwref_ctx * bwref_init(int device) {
    cudaSetDevice(device);
    auto * ctx = new bwref_ctx();
    ctx->device = device;
    cudaMalloc(&ctx->buf_a, ctx->n_bytes);
    cudaMalloc(&ctx->buf_b, ctx->n_bytes);
    cudaMalloc(&ctx->sink, sizeof(unsigned long long));
    cudaMemset(ctx->buf_a, 0x5A, ctx->n_bytes);
    cudaMemset(ctx->buf_b, 0xA5, ctx->n_bytes);
    cudaMemset(ctx->sink, 0, sizeof(unsigned long long));
    cudaEventCreate(&ctx->ev_start);
    cudaEventCreate(&ctx->ev_stop);
    cudaDeviceSynchronize();
    return ctx;
}

void bwref_free(bwref_ctx * ctx) {
    if (!ctx) {
        return;
    }
    cudaSetDevice(ctx->device);
    cudaEventDestroy(ctx->ev_start);
    cudaEventDestroy(ctx->ev_stop);
    cudaFree(ctx->buf_a);
    cudaFree(ctx->buf_b);
    cudaFree(ctx->sink);
    delete ctx;
}

void bwref_flush_l2(bwref_ctx * ctx, void * cuda_stream) {
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const size_t n_vec = ctx->n_bytes / sizeof(uint4);
    k_bwref_flush<<<512, 256, 0, stream>>>(ctx->buf_a, n_vec, ctx->sink);
}

double bwref_measure_gbps(bwref_ctx * ctx, int iters) {
    cudaSetDevice(ctx->device);
    const size_t n_vec = ctx->n_bytes / sizeof(uint4);
    k_bwref_copy<<<512, 256>>>(ctx->buf_a, ctx->buf_b, n_vec);
    cudaDeviceSynchronize();

    std::vector<double> samples;
    samples.reserve((size_t) iters);
    for (int i = 0; i < iters; ++i) {
        bwref_flush_l2(ctx, nullptr);
        cudaEventRecord(ctx->ev_start, nullptr);
        k_bwref_copy<<<512, 256>>>(ctx->buf_a, ctx->buf_b, n_vec);
        cudaEventRecord(ctx->ev_stop, nullptr);
        cudaEventSynchronize(ctx->ev_stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_stop);
        samples.push_back((2.0 * static_cast<double>(ctx->n_bytes)) / (ms * 1e6));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void bwref_print_device(int device) {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device);
    std::printf("CUDA Device %d: %s (SM %d.%d, %d SMs, L2=%.1f MiB)\n",
                device, prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));
}

void bwref_timer_start(bwref_ctx * ctx, void * cuda_stream) {
    cudaEventRecord(ctx->ev_start, static_cast<cudaStream_t>(cuda_stream));
}

double bwref_timer_stop_us(bwref_ctx * ctx, void * cuda_stream) {
    cudaEventRecord(ctx->ev_stop, static_cast<cudaStream_t>(cuda_stream));
    cudaEventSynchronize(ctx->ev_stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_stop);
    return static_cast<double>(ms) * 1000.0;
}
