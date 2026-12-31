#pragma once

// =================================================================================================
// Non-cooperative Split-K helpers and fused H256 FP32->INT8 warp transform for Vernier low-bit
// Ampere (SM >= 8.0) decode/verify kernels (N = 1..16).
//   - dim3(tiles_m, 1, ksplit) with L2-coherent __stcg/__ldcg float4 partials (no grid.sync()).
//   - Self-resetting GPU-scope acq_rel atomic counter per output tile (persistent zero-init buffer
//     per (device, stream); safe for CUDA graph replay without per-call cudaMemsetAsync).
//   - Kill switches:
//       GGML_CUDA_AITVL_SPLITK=0     (default 1 = ON where verified faster on GPU)
//       GGML_CUDA_AITVL_KSPLIT=<n>   (default 0 = auto structural heuristic; >0 forces exact ksplit)
//       GGML_CUDA_AITVL_FUSED_PREP=0/1 (default 0 = OFF; separate prep + prep-cache is faster)
//       GGML_CUDA_AITVL_V0961_OPT=0/1  (default 1 = ON; v0.9.6.1 TC-factored / cp.async.ef / 1w-prep)
// =================================================================================================

#include "common.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace aitvl_sk {

static constexpr int MAX_KSPLIT = 16;
static constexpr size_t LOCKS_INIT_CAP = 16384u; // 64 KiB, covers M <= 262,144 rows (16 rows/slab)
static constexpr int MAX_LOCK_SLOTS = 64;
static constexpr size_t MAX_PARTIALS_BYTES = 16u << 20; // cap per-call partial scratch at 16 MiB
static constexpr int AUTO_MAX_SLABS = 1024; // above 1024 slabs (M >= 16,384), SMs are already saturated

inline bool env_enabled() {
    static const bool v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_SPLITK");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

inline int env_ksplit_override() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_KSPLIT");
        if (!e || !e[0]) return 0;
        const int n = std::atoi(e);
        return (n > 0) ? std::min(n, MAX_KSPLIT) : 0;
    }();
    return v;
}

// -1 = auto (GPU-verified default: OFF for N=1..16 where separate prep + prep-cache beats L2 re-read)
inline int env_fused_prep_mode() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_FUSED_PREP");
        if (!e || !e[0]) return 0;
        if (e[0] == '0' && e[1] == '\0') return 0;
        if (e[0] == '1' && e[1] == '\0') return 1;
        return 0;
    }();
    return v;
}

inline bool v0961_fast_enabled() {
    static const bool v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_V0961_OPT");
        if (e && e[0] != '\0') {
            return std::atoi(e) != 0;
        }
        const char * d = std::getenv("LLAMA_DEFAULTS");
        return !(d && std::strcmp(d, "legacy") == 0);
    }();
    return v;
}

// Smallest shared-memory carveout that preserves maximum CTAs/SM (keeps remainder as L1 cache for __ldg).
template <typename KernelT>
inline void set_l1_preserving_carveout(KernelT kern, int threads, std::atomic<uint32_t> & done_mask, cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) dev;
    if ((done_mask.load(std::memory_order_acquire) & bit) != 0u) {
        return;
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        return;
    }
    const void * fn = reinterpret_cast<const void *>(kern);
    (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
    cudaFuncAttributes attr{};
    int ctas_max = 0, smem_sm = 0, reserved = 0;
    if (cudaFuncGetAttributes(&attr, fn) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas_max, kern, threads, 0) == cudaSuccess &&
            cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev) == cudaSuccess) {
        const int64_t need = (int64_t) ctas_max * ((int64_t) attr.sharedSizeBytes + (int64_t) reserved);
        if (smem_sm > 0 && need < smem_sm) {
            const int pct = (int) ((need * 100 + smem_sm - 1) / smem_sm);
            (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
            int ctas = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kern, threads, 0) == cudaSuccess && ctas < ctas_max) {
                (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
            }
        }
    }
    done_mask.fetch_or(bit, std::memory_order_release);
}

inline int get_dev_sm_count(int dev) {
    static std::atomic<int> cache[GGML_CUDA_MAX_DEVICES];
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
        int cached = cache[dev].load(std::memory_order_relaxed);
        if (cached == 0) {
            int sms = 0;
            if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
                cache[dev].store(sms, std::memory_order_relaxed);
                return sms;
            }
            return 82;
        }
        return cached;
    }
    return 82;
}

inline size_t align256(size_t x) {
    constexpr size_t mask = size_t(255);
    if (x > std::numeric_limits<size_t>::max() - mask) return 0;
    return (x + mask) & ~mask;
}

inline int pad_n_cols(int n) {
    if (n <= 1) return 1;
    if (n <= 8) return 8;
    return 16;
}

// Bytes reserved after base prep scratch for Split-K partials (0 when N > 16 or M huge).
inline size_t partials_reserve_bytes(int64_t M, int64_t N, int64_t K) {
    if (!env_enabled() || N <= 0 || N > 16 || M <= 0 || K <= 0) return 0;
    const int64_t n_slabs = (M + 15) >> 4;
    if (n_slabs > AUTO_MAX_SLABS && env_ksplit_override() == 0) return 0;
    const int n_pad = pad_n_cols((int) N);
    const int64_t slabs_pad = (n_slabs + 3) & ~int64_t(3); // room for M_TILES up to 4
    const size_t per_k = (size_t) slabs_pad * 16u * (size_t) n_pad * sizeof(float);
    const int max_k_by_k = (int) std::min<int64_t>(MAX_KSPLIT, std::max<int64_t>(1, K >> 8));
    const int max_k_by_mem = (int) std::max<size_t>(1u, MAX_PARTIALS_BYTES / std::max<size_t>(1u, per_k));
    const int max_k = std::min(max_k_by_k, max_k_by_mem);
    if (max_k <= 1) return 0;
    return align256(per_k * (size_t) max_k);
}

// Cap ksplit by available scratch bytes (returns >= 1).
inline int cap_ksplit_by_scratch(size_t avail_bytes, int tiles_m, int tile_m, int n_pad) {
    const size_t per_k = (size_t) tiles_m * (size_t) tile_m * (size_t) n_pad * sizeof(float);
    if (per_k == 0) return 1;
    return (int) std::min<size_t>((size_t) MAX_KSPLIT, avail_bytes / per_k);
}

// Structural ksplit selector targeting full waves of SM count with minimal tail waste.
// max_auto_k limits automatic ksplit (sweep override ignores it up to MAX_KSPLIT).
inline int pick_ksplit(int dev, int tiles_m, int n_k_units, int occ_per_sm, size_t avail_bytes,
                       int tile_m, int n_pad, int max_auto_k) {
    if (!env_enabled() || tiles_m <= 0 || n_k_units <= 1) return 1;
    const int cap_mem = cap_ksplit_by_scratch(avail_bytes, tiles_m, tile_m, n_pad);
    const int hard_cap = std::min(n_k_units, std::min(MAX_KSPLIT, cap_mem));
    if (hard_cap <= 1) return 1;

    const int ov = env_ksplit_override();
    if (ov > 0) {
        return std::max(1, std::min(ov, hard_cap));
    }
    const int cap = std::min(hard_cap, std::max(1, max_auto_k));
    if (cap <= 1) return 1;

    const int sms = get_dev_sm_count(dev);
    const int wave = std::max(1, sms * std::max(1, occ_per_sm));

    // Evaluate candidate ksplits for wave fill vs reduction overhead.
    // Effective cost per unit weight ~= waves / efficiency + small ksplit partial penalty.
    int best_k = 1;
    double best_score = 1e30;
    for (int k = 1; k <= cap; ++k) {
        // Avoid tiny slices (< 4 blocks/CTA) unless k == 1.
        if (k > 1 && (n_k_units / k) < 4) continue;
        const int ctas = tiles_m * k;
        const int n_waves = (ctas + wave - 1) / wave;
        // Also penalize slight under-fill of a single wave on small shapes.
        const double waste = (double) (n_waves * wave - ctas) / (double) ctas;
        // Each extra ksplit adds partial write+read overhead (weighted ~0.045 per k-1).
        const double overhead = (k == 1) ? 0.0 : (0.045 * (double) (k - 1) + 0.02);
        const double score = waste + overhead;
        if (score < best_score) {
            best_score = score;
            best_k = k;
        }
    }
    return best_k;
}

// Persistent per-(device, stream) zero-initialized atomic lock array.
// CONTRACT (CUDA-graph safety): any graph captured on stream S embeds S's lock buffer pointer and
// MUST be replayed serialized on stream S (as in ggml-cuda backend replay). Ambiguous stream
// sentinels (cudaStreamPerThread, and default stream nullptr during capture) bypass Split-K.
// Never allocates/frees/memsets while the stream is capturing a CUDA graph.
// Old buffers (on rare resize) are retired without freeing so any previously captured graph remains valid.
inline uint32_t * get_locks(int dev, cudaStream_t stream, size_t need_tiles) {
    if (need_tiles == 0 || stream == cudaStreamPerThread) return nullptr;
    struct lock_slot {
        int          dev    = -1;
        cudaStream_t stream = nullptr;
        uint32_t *   ptr    = nullptr;
        size_t       cap    = 0;
    };
    static std::mutex mtx;
    static lock_slot slots[MAX_LOCK_SLOTS];
    static int n_slots = 0;
    static std::vector<uint32_t *> retired;

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_st);
    const bool capturing = (cap_err != cudaSuccess || cap_st != cudaStreamCaptureStatusNone);
    if (capturing && stream == nullptr) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lk(mtx);
    int idx = -1;
    for (int i = 0; i < n_slots; ++i) {
        if (slots[i].dev == dev && slots[i].stream == stream) {
            idx = i;
            break;
        }
    }
    if (idx >= 0 && slots[idx].ptr != nullptr && slots[idx].cap >= need_tiles) {
        return slots[idx].ptr;
    }
    if (capturing) {
        return nullptr; // Do not allocate or memset during graph capture; caller falls back to ksplit=1.
    }
    if (idx < 0) {
        if (n_slots >= MAX_LOCK_SLOTS) return nullptr;
        idx = n_slots++;
        slots[idx].dev = dev;
        slots[idx].stream = stream;
    }
    const size_t new_cap = std::max(need_tiles, LOCKS_INIT_CAP);
    if (new_cap > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) return nullptr;
    uint32_t * new_ptr = nullptr;
    const cudaError_t alloc_err = cudaMalloc(&new_ptr, new_cap * sizeof(uint32_t));
    if (alloc_err != cudaSuccess || new_ptr == nullptr) {
        if (alloc_err == cudaErrorMemoryAllocation) (void) cudaGetLastError();
        return nullptr;
    }
    const cudaError_t mem_err = cudaMemsetAsync(new_ptr, 0, new_cap * sizeof(uint32_t), stream);
    if (mem_err != cudaSuccess) {
        if (mem_err == cudaErrorMemoryAllocation) (void) cudaGetLastError();
        (void) cudaFree(new_ptr);
        return nullptr;
    }
    if (slots[idx].ptr != nullptr) {
        retired.push_back(slots[idx].ptr);
    }
    slots[idx].ptr = new_ptr;
    slots[idx].cap = new_cap;
    return new_ptr;
}

// Acquire device id, lock pointer, and aligned partials base; returns effective ksplit (1 on fallback).
// target_auto_k specifies the GPU-verified default ksplit for this (format, shape, N) cell;
// GGML_CUDA_AITVL_KSPLIT=<n> overrides it for sweeps, and GGML_CUDA_AITVL_SPLITK=0 forces 1.
inline int prepare_launch_exact(
        int tiles_m, int tile_m, int n_pad, int n_k_units, int target_auto_k,
        uint8_t * scratch_base, size_t scratch_bytes, size_t partials_off,
        cudaStream_t stream, float *& out_partials, uint32_t *& out_locks, int & out_dev) {
    out_partials = nullptr;
    out_locks = nullptr;
    out_dev = 0;
    if (cudaGetDevice(&out_dev) != cudaSuccess) out_dev = 0;
    if (!env_enabled() || scratch_base == nullptr || scratch_bytes <= partials_off) return 1;
    const size_t off_al = align256(partials_off);
    if (off_al == 0 || scratch_bytes <= off_al) return 1;
    const size_t avail = scratch_bytes - off_al;
    if ((reinterpret_cast<uintptr_t>(scratch_base + off_al) & 15u) != 0u) return 1;

    const int ov = env_ksplit_override();
    const int cap_mem = cap_ksplit_by_scratch(avail, tiles_m, tile_m, n_pad);
    const int hard_cap = std::min(n_k_units, std::min(MAX_KSPLIT, cap_mem));
    const int want = (ov > 0) ? ov : target_auto_k;
    const int k = std::max(1, std::min(want, hard_cap));
    if (k <= 1) return 1;
    uint32_t * locks = get_locks(out_dev, stream, (size_t) tiles_m);
    if (locks == nullptr) return 1;
    out_partials = reinterpret_cast<float *>(scratch_base + off_al);
    out_locks = locks;
    return k;
}

inline int prepare_launch(
        int tiles_m, int tile_m, int n_pad, int n_k_units, int occ_per_sm, int max_auto_k,
        uint8_t * scratch_base, size_t scratch_bytes, size_t partials_off,
        cudaStream_t stream, float *& out_partials, uint32_t *& out_locks, int & out_dev) {
    (void) occ_per_sm;
    return prepare_launch_exact(tiles_m, tile_m, n_pad, n_k_units, max_auto_k,
                                scratch_base, scratch_bytes, partials_off,
                                stream, out_partials, out_locks, out_dev);
}

// ---- Device helpers: L2-coherent loads/stores, evict-first hints, acq_rel arrival, fused warp H256 ----
#if defined(__CUDA_ARCH__)

static __device__ __forceinline__ uint64_t l2_evict_first_pol() {
#if __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ void cp_cg16_ef(uint32_t sm_addr, const void * src, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(sm_addr), "l"(src) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(sm_addr), "l"(src), "l"(pol) : "memory");
#endif
#else
    (void) sm_addr; (void) src; (void) pol;
#endif
}

static __device__ __forceinline__ uint4 ld_cs_u4_ef(const void * ptr, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
#else
    return *reinterpret_cast<const uint4 *>(ptr);
#endif
}

static __device__ __forceinline__ uint32_t ld_cs_u32_ef(const void * ptr, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    return *reinterpret_cast<const uint32_t *>(ptr);
#endif
}

static __device__ __forceinline__ void st_cg_f32(float * p, float v) {
#if __CUDA_ARCH__ >= 800
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#else
    *p = v;
#endif
}

static __device__ __forceinline__ float ld_cg_f32(const float * p) {
#if __CUDA_ARCH__ >= 800
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
#else
    return *p;
#endif
}

static __device__ __forceinline__ void st_cg_f4(float * p, float4 v) {
#if __CUDA_ARCH__ >= 800
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *reinterpret_cast<float4 *>(p) = v;
#endif
}

static __device__ __forceinline__ float4 ld_cg_f4(const float * p) {
#if __CUDA_ARCH__ >= 800
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
#else
    return *reinterpret_cast<const float4 *>(p);
#endif
}

// Barrier + GPU-scope acq_rel ticket arrival. Returns true for all threads in the last CTA.
// Immediately resets lock to 0 for next invocation on the same stream (zero per-call cudaMemsetAsync).
static __device__ __forceinline__ bool arrive_is_last(uint32_t * lock, uint32_t ksplit) {
    __shared__ int s_last;
    __syncthreads();
    if (threadIdx.x == 0) {
#if __CUDA_ARCH__ >= 800
        uint32_t old = 0u;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(lock) : "memory");
        const bool last = (old == (ksplit - 1u));
        if (last) {
            asm volatile("st.global.cg.u32 [%0], 0;" :: "l"(lock) : "memory");
        }
        s_last = last ? 1 : 0;
#else
        __threadfence();
        const uint32_t old = atomicAdd(lock, 1u);
        const bool last = (old == (ksplit - 1u));
        if (last) {
            *lock = 0u;
        }
        s_last = last ? 1 : 0;
#endif
    }
    __syncthreads();
    return s_last != 0;
}

// Bit-exact warp-only H256 FP32 -> INT8 transform (matches k_prep_h256_f32_q8 with 0 B SMEM).
// Lane l holds elements [8*l .. 8*l+7] of the 256-element block.
static __device__ __forceinline__ void h256_warp_f32_to_q8(
        const float * __restrict__ X_h256,
        const uint32_t * __restrict__ sign_bits,
        int lane,
        uint32_t & q0, uint32_t & q1,
        float & d_x, float & s_x) {
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(X_h256 + (lane << 3)));
    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(X_h256 + (lane << 3) + 4));
    const uint32_t sw = sign_bits[lane >> 2];
    const int sb = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;
    float v[8] = {
        f0.x * (((sw >> (sb + 0)) & 1u) ? -nrm : nrm),
        f0.y * (((sw >> (sb + 1)) & 1u) ? -nrm : nrm),
        f0.z * (((sw >> (sb + 2)) & 1u) ? -nrm : nrm),
        f0.w * (((sw >> (sb + 3)) & 1u) ? -nrm : nrm),
        f1.x * (((sw >> (sb + 4)) & 1u) ? -nrm : nrm),
        f1.y * (((sw >> (sb + 5)) & 1u) ? -nrm : nrm),
        f1.z * (((sw >> (sb + 6)) & 1u) ? -nrm : nrm),
        f1.w * (((sw >> (sb + 7)) & 1u) ? -nrm : nrm)
    };
    float t0, t1;
    t0=v[0]+v[1];t1=v[0]-v[1];v[0]=t0;v[1]=t1; t0=v[2]+v[3];t1=v[2]-v[3];v[2]=t0;v[3]=t1;
    t0=v[4]+v[5];t1=v[4]-v[5];v[4]=t0;v[5]=t1; t0=v[6]+v[7];t1=v[6]-v[7];v[6]=t0;v[7]=t1;
    t0=v[0]+v[2];t1=v[0]-v[2];v[0]=t0;v[2]=t1; t0=v[1]+v[3];t1=v[1]-v[3];v[1]=t0;v[3]=t1;
    t0=v[4]+v[6];t1=v[4]-v[6];v[4]=t0;v[6]=t1; t0=v[5]+v[7];t1=v[5]-v[7];v[5]=t0;v[7]=t1;
    t0=v[0]+v[4];t1=v[0]-v[4];v[0]=t0;v[4]=t1; t0=v[1]+v[5];t1=v[1]-v[5];v[1]=t0;v[5]=t1;
    t0=v[2]+v[6];t1=v[2]-v[6];v[2]=t0;v[6]=t1; t0=v[3]+v[7];t1=v[3]-v[7];v[3]=t0;v[7]=t1;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    d_x = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int sum_q = 0;
    uint32_t out0 = 0u, out1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int qi = max(-127, min(127, __float2int_rn(v[k] * inv_s)));
        sum_q += qi;
        out0 |= ((uint32_t) (uint8_t) (int8_t) qi) << (k << 3);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int qi = max(-127, min(127, __float2int_rn(v[k + 4] * inv_s)));
        sum_q += qi;
        out1 |= ((uint32_t) (uint8_t) (int8_t) qi) << (k << 3);
    }
    q0 = out0;
    q1 = out1;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    }
    s_x = (float) sum_q * d_x;
}

#endif // __CUDA_ARCH__

static __device__ __forceinline__ uint32_t default_sign_word(int idx) {
    switch (idx & 7) {
        case 0: return 0x9e3779b9u;
        case 1: return 0x7f4a7c15u;
        case 2: return 0xf39cc060u;
        case 3: return 0x5ced2a1bu;
        case 4: return 0x6a09e667u;
        case 5: return 0xbb67ae85u;
        case 6: return 0x3c6ef372u;
        default: return 0xa54ff53au;
    }
}

// 0-SMEM 1-warp-per-CTA H256 FP32 -> INT8 prep for small N (lights up 56-78 SMs on K=14336..19968).
static __global__ void __launch_bounds__(32) k_prep_h256_f32_q8_1w(
        const float * __restrict__ X,
        int8_t * __restrict__ Xq,
        float * __restrict__ Xd,
        float * __restrict__ Xs,
        int K) {
#if defined(__CUDA_ARCH__)
    const int lane = threadIdx.x;
    const int n_h256 = K >> 8;
    const int hb = blockIdx.x;
    if (hb >= n_h256) return;
    const int64_t row = (int64_t) blockIdx.y * K + (hb << 8);
    const int64_t job = (int64_t) blockIdx.y * n_h256 + hb;
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(X + row + (lane << 3)));
    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(X + row + (lane << 3) + 4));
    const uint32_t sw = default_sign_word(lane >> 2);
    const int sb = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;
    float v[8] = {
        f0.x * (((sw >> (sb + 0)) & 1u) ? -nrm : nrm),
        f0.y * (((sw >> (sb + 1)) & 1u) ? -nrm : nrm),
        f0.z * (((sw >> (sb + 2)) & 1u) ? -nrm : nrm),
        f0.w * (((sw >> (sb + 3)) & 1u) ? -nrm : nrm),
        f1.x * (((sw >> (sb + 4)) & 1u) ? -nrm : nrm),
        f1.y * (((sw >> (sb + 5)) & 1u) ? -nrm : nrm),
        f1.z * (((sw >> (sb + 6)) & 1u) ? -nrm : nrm),
        f1.w * (((sw >> (sb + 7)) & 1u) ? -nrm : nrm)
    };
    float t0, t1;
    t0=v[0]+v[1];t1=v[0]-v[1];v[0]=t0;v[1]=t1; t0=v[2]+v[3];t1=v[2]-v[3];v[2]=t0;v[3]=t1;
    t0=v[4]+v[5];t1=v[4]-v[5];v[4]=t0;v[5]=t1; t0=v[6]+v[7];t1=v[6]-v[7];v[6]=t0;v[7]=t1;
    t0=v[0]+v[2];t1=v[0]-v[2];v[0]=t0;v[2]=t1; t0=v[1]+v[3];t1=v[1]-v[3];v[1]=t0;v[3]=t1;
    t0=v[4]+v[6];t1=v[4]-v[6];v[4]=t0;v[6]=t1; t0=v[5]+v[7];t1=v[5]-v[7];v[5]=t0;v[7]=t1;
    t0=v[0]+v[4];t1=v[0]-v[4];v[0]=t0;v[4]=t1; t0=v[1]+v[5];t1=v[1]-v[5];v[1]=t0;v[5]=t1;
    t0=v[2]+v[6];t1=v[2]-v[6];v[2]=t0;v[6]=t1; t0=v[3]+v[7];t1=v[3]-v[7];v[3]=t0;v[7]=t1;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    const float d_x = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int sum_q = 0;
    uint32_t q0 = 0u, q1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int qi = max(-127, min(127, __float2int_rn(v[k] * inv_s)));
        sum_q += qi;
        q0 |= ((uint32_t) (uint8_t) (int8_t) qi) << (k << 3);
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int qi = max(-127, min(127, __float2int_rn(v[k + 4] * inv_s)));
        sum_q += qi;
        q1 |= ((uint32_t) (uint8_t) (int8_t) qi) << (k << 3);
    }
    *reinterpret_cast<uint2 *>(Xq + row + (lane << 3)) = make_uint2(q0, q1);
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    }
    if (lane == 0) {
        Xd[job] = d_x;
        Xs[job] = (float) sum_q * d_x;
    }
#else
    (void) X; (void) Xq; (void) Xd; (void) Xs; (void) K;
#endif
}

} // namespace aitvl_sk
