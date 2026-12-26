#pragma once

// Pipelined q8_0 warm-ring reader of the fast SJ-KVaRN kernels (fattn-sjkvarn-fast.cu). The exact strips are copied
// raw with cp.async into a ring of 3 half-strip slots (K and V of a strip are separate slots, two slots in flight
// while one is read), and the MMA fragments decode q8_0 from shared memory. Decode is d*q in half, as
// fattn_sj_kvarn_ring_pair_warp, so the output is bit-identical to the synchronous reader.
// GGML_SJKVARN_RING_PIPE=0 restores the synchronous reader; LLAMA_DEFAULTS=legacy does too when the switch is not set.

#include "common.cuh"
#include "fattn-mma-f16.cuh" // cp-async.cuh (no include guard of its own)
#include "ggml-defaults.h"

#include <atomic>
#include <cstdlib>

constexpr int SJ_RQ8_ROW_BYTES  = 8*34;                  // D = 256: 8 blocks of q8_0
constexpr int SJ_RQ8_ROW_CHUNKS = SJ_RQ8_ROW_BYTES/16;   // 17
constexpr int SJ_RQ8_SLOT_BYTES = 16*SJ_RQ8_ROW_BYTES;   // 4352 B per K or V half-strip
constexpr int SJ_RQ8_NSLOT      = 3;

static __device__ int fattn_sj_kvarn_ring_pipe_dev = 1;

static bool ggml_cuda_fattn_sj_kvarn_ring_pipe_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_SJKVARN_RING_PIPE");
        if (e != nullptr && e[0] != '\0') {
            return atoi(e) != 0;
        }
        return !ggml_defaults_legacy();
    }();
    return on;
}

// the device copy starts at 1; only the kill switch writes it (async on the op stream, so it is legal under graph capture)
static void ggml_cuda_fattn_sj_kvarn_ring_pipe_init(const int device, cudaStream_t stream) {
    static std::atomic<bool> done[GGML_CUDA_MAX_DEVICES] = {};
    if (ggml_cuda_fattn_sj_kvarn_ring_pipe_enabled() || done[device].load(std::memory_order_acquire)) {
        return;
    }
    static const int off = 0;
    CUDA_CHECK(cudaMemcpyToSymbolAsync(fattn_sj_kvarn_ring_pipe_dev, &off, sizeof(off), 0, cudaMemcpyHostToDevice, stream));
    done[device].store(true, std::memory_order_release);
}

// 16 consecutive cache rows of one head (row stride nb) -> one slot, 16-byte chunks spread over the split's threads
static __device__ __forceinline__ void fattn_sj_kvarn_rq8_issue(
        const uint32_t dst_s, const char * __restrict__ rows, const size_t nb, const int tid, const int nthr) {
    for (int q = tid; q < 16*SJ_RQ8_ROW_CHUNKS; q += nthr) {
        const int r = q / SJ_RQ8_ROW_CHUNKS;
        const int j = q - r*SJ_RQ8_ROW_CHUNKS;
        cp_async_cg_16<0>(dst_s + r*SJ_RQ8_ROW_BYTES + 16*j, rows + (size_t) r*nb + 16*j);
    }
}

// channels 2*cp and 2*cp + 1 of row r: (1024 + (q ^ 0x80)) - 1152 = q exactly in half, then one rounding of d*q
static __device__ __forceinline__ half2 fattn_sj_kvarn_rq8_pair(const char * __restrict__ slot, const int r, const int cp) {
    const char *   row = slot + r*SJ_RQ8_ROW_BYTES + 34*(cp >> 4);
    const half     d   = *(const half *) row;
    const uint32_t v   = (uint32_t) *(const uint16_t *) (row + 2 + 2*(cp & 15)) ^ 0x8080u;
    const uint32_t w   = __byte_perm(v, 0x64646464u, 0x4140);
    half2 q;
    memcpy(&q, &w, sizeof(q));
    return __hmul2(__half2half2(d), __hsub2(q, make_half2(1152.0f, 1152.0f)));
}
