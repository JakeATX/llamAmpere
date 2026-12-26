// See poison-smem.cuh
#include "poison-smem.cuh"

#include <atomic>
#include <cstdlib>

static constexpr uint32_t POISON       = 0x7fc07fc0u; // NaN as F32, twice as F16, twice as BF16
static constexpr int      POISON_BYTES = 98304;       // a block per SM

static __global__ void poison_smem_kernel(const int words) {
    extern __shared__ uint32_t mem[];
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
        mem[i] = POISON;
    }
    __syncthreads();
    // keeps the block, and with it the SM, long enough for the others to go elsewhere, and the writes alive
    uint32_t n = 0;
    for (int k = 0; k < 4; ++k) {
        for (int i = threadIdx.x; i < words; i += blockDim.x) {
            n += ((volatile uint32_t *) mem)[i] == POISON;
        }
    }
    if (n == 0xffffffffu) {
        __trap();
    }
}

static __global__ void poison_smem_look(const int words, uint32_t * hits) {
    extern __shared__ uint32_t mem[];
    uint32_t n = 0;
    for (int i = threadIdx.x; i < words; i += blockDim.x) {
        n += ((volatile uint32_t *) mem)[i] == POISON;
    }
    atomicAdd(hits, n);
}

bool ggml_cuda_poison_smem_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_POISON_SMEM");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

static int poison_smem_blocks(const ggml_backend_cuda_context & ctx) {
    static int sms[GGML_CUDA_MAX_DEVICES] = {};
    int & n = sms[ctx.device];
    if (n == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, ctx.device));
    }
    return n;
}

void ggml_cuda_poison_smem(ggml_backend_cuda_context & ctx) {
    CUDA_SET_SHARED_MEMORY_LIMIT(poison_smem_kernel, POISON_BYTES);
    poison_smem_kernel<<<2*poison_smem_blocks(ctx), 256, POISON_BYTES, ctx.stream()>>>(POISON_BYTES/4);
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capturing));
    if (capturing == cudaStreamCaptureStatusNone && !logged.test_and_set()) {
        GGML_LOG_WARN("[POISON_SMEM] shared memory is filled with NaN in front of every node; a kernel with 16, 48 and 96 KB finds %.0f%%, %.0f%% and %.0f%% of it\n",
                100*ggml_cuda_poison_smem_share(ctx, 16384), 100*ggml_cuda_poison_smem_share(ctx, 49152), 100*ggml_cuda_poison_smem_share(ctx, POISON_BYTES));
        poison_smem_kernel<<<2*poison_smem_blocks(ctx), 256, POISON_BYTES, ctx.stream()>>>(POISON_BYTES/4);
        CUDA_CHECK(cudaGetLastError());
    }
}

double ggml_cuda_poison_smem_share(ggml_backend_cuda_context & ctx, const size_t bytes) {
    ggml_cuda_pool_alloc<uint32_t> hits(ctx.pool(), 1);
    const int blocks = poison_smem_blocks(ctx);
    uint32_t  n      = 0;
    CUDA_SET_SHARED_MEMORY_LIMIT(poison_smem_kernel, POISON_BYTES);
    CUDA_SET_SHARED_MEMORY_LIMIT(poison_smem_look,   bytes);
    poison_smem_kernel<<<2*blocks, 256, POISON_BYTES, ctx.stream()>>>(POISON_BYTES/4);
    CUDA_CHECK(cudaMemsetAsync(hits.get(), 0, sizeof(n), ctx.stream()));
    poison_smem_look<<<blocks, 256, bytes, ctx.stream()>>>((int) (bytes/4), hits.get());
    CUDA_CHECK(cudaMemcpyAsync(&n, hits.get(), sizeof(n), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    return n/((double) blocks*(bytes/4));
}

int ggml_cuda_poison_pool_on() {
    static const int on = [] {
        const char * e = getenv("GGML_CUDA_POISON_POOL");
        return e ? atoi(e) : 0;
    }();
    return on;
}

void ggml_cuda_poison_pool(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    constexpr size_t bytes = (size_t) 512 << 20;
    if (ggml_cuda_poison_pool_on() & 1) {
        ggml_cuda_pool_alloc<char> all(ctx.pool(), bytes); // the allocations of the node begin at the same place
        CUDA_CHECK(cudaMemsetAsync(all.get(), 0xFF, bytes, ctx.stream()));
    }
    if ((ggml_cuda_poison_pool_on() & 2) && node != nullptr && node->view_src == nullptr) {
        const size_t used = ggml_nbytes(node), all = ggml_backend_buffer_get_alloc_size(node->buffer, node);
        if (all > used) {
            CUDA_CHECK(cudaMemsetAsync((char *) node->data + used, 0xFF, all - used, ctx.stream()));
        }
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capturing));
    if ((ggml_cuda_poison_pool_on() & 1) && capturing == cudaStreamCaptureStatusNone && !logged.test_and_set()) {
        uint32_t w[2] = {};
        ggml_cuda_pool_alloc<uint32_t> look(ctx.pool(), 1 << 20);
        CUDA_CHECK(cudaMemcpyAsync(&w[0], look.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx.stream()));
        CUDA_CHECK(cudaMemcpyAsync(&w[1], look.get() + (1 << 20) - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx.stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        GGML_LOG_WARN("[POISON_POOL] free pool memory is filled with 0xFF in front of every node; the next allocation of 4 MiB begins with %08x and ends with %08x\n", w[0], w[1]);
    }
}
