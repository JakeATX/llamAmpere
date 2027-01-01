#include "allreduce.cuh"
#include "whole-graph.cuh"
#include "allreduce-l2pf.cuh"
#include "allreduce-lockstep.cuh"
#include "allreduce-fuse-norm.cuh"
#include "allreduce-tag3.cuh"
#include "allreduce-wire-q8.cuh"
#include "allreduce-p2p.cuh"
#include "allreduce-mapped.cuh"
#include "cuda-device-guard.cuh"

#if !defined(GGML_USE_MUSA)

#include "allreduce-fuse.cuh"
#include "convert.cuh"
#include "../ggml-runtime-switch.h"
#include "ggml-impl.h"
#include "q8p.cuh"

#include <cmath>
#include <vector>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across two GPUs (CUDA or
// ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on two GPUs
// in the same process.  Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the AR call number) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// There is exactly one writer (the owning GPU) and one reader (the peer), so
// we don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached consumer GPUs without NVLink, so the volatile path is the
// portable choice.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(p), "r"(token) : "memory");
#else
    __threadfence_system();
    *(volatile int *)p = token;
    __threadfence_system();
#endif
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    int val;
    asm volatile("ld.relaxed.sys.global.s32 %0, [%1];" : "=r"(val) : "l"(p));
    return val;
#else
    return *(const volatile int *)p;
#endif
}
static __device__ __forceinline__ void ggml_cuda_ar_acquire_sys() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
    __threadfence_system();
#endif
}

template <int nbytes>
static __device__ __forceinline__ void ggml_cuda_ar_load_cv(void * __restrict__ dst, const void * __restrict__ src) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    if constexpr (nbytes == 16) {
        uint4 v;
        asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(src));
        memcpy(dst, &v, 16);
    } else if constexpr (nbytes == 8) {
        uint2 v;
        asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(src));
        memcpy(dst, &v, 8);
    } else if constexpr (nbytes == 4) {
        uint32_t v;
        asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(src));
        memcpy(dst, &v, 4);
    } else if constexpr (nbytes == 2) {
        uint16_t v;
        asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(src));
        memcpy(dst, &v, 2);
    } else {
        ggml_cuda_memcpy_1<nbytes>(dst, src);
    }
#else
    ggml_cuda_memcpy_1<nbytes>(dst, src);
#endif
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = 8;

static_assert(GGML_CUDA_AR_LOCKSTEP_ARRIVAL_STRIDE == GGML_CUDA_AR_ARRIVAL_STRIDE, "arrival stride mismatch");
static_assert(GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS     == GGML_CUDA_AR_KERNEL_BLOCKS,  "kernel block count mismatch");

static_assert(GGML_CUDA_AR_FUSE_ARRIVAL_STRIDE == GGML_CUDA_AR_ARRIVAL_STRIDE, "arrival stride mismatch");
static_assert(GGML_CUDA_AR_FUSE_KERNEL_BLOCKS  == GGML_CUDA_AR_KERNEL_BLOCKS,  "kernel block count mismatch");

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, supports float, half, and bfloat16.
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine / host_other
// carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//   Phase 2 (thread 0):    release-store token to arrival_mine; spin until
//                          arrival_other == token; acquire-fence system scope
//                          before releasing the block via __syncthreads().
//   Phase 3 (all threads): read T_wire vectors from host_other, cast
//                          each element to T_dst, and sum with the local
//                          sendbuf value (also rounded through T_wire so that
//                          both GPUs truncate identically -- this guarantees
//                          bit-equivalent results across the two devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire, bool L2PF = false>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token,
        uint64_t                    timeout_ns,
        uint32_t *                  err_mine,
        int                         n_ar_blocks,
        ggml_cuda_ar_l2pf_desc      pf_desc) {

    const int bid = blockIdx.x;
    if constexpr (L2PF) {
        if (bid >= n_ar_blocks) {
            ggml_cuda_ar_l2pf_run(pf_desc, bid - n_ar_blocks, gridDim.x - n_ar_blocks);
            return;
        }
    }

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+).  Each phase-1 iter writes one vector to host memory;
    // each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = (L2PF ? n_ar_blocks : (int) gridDim.x) * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            alignas(16) T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    // Wait for all threads in this block to issue Phase 1 stores before thread 0 releases them.
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot from peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.  A bounded wait
    // (GGML_CUDA_AR_TIMEOUT_MS) that expires skips Phase 3 for the block.
    __shared__ int s_timed_out;
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);

        int            timed_out = 0;
        const uint64_t t0        = timeout_ns != 0 ? ggml_cuda_ar_wall_ns() : 0;
        while (ggml_cuda_ar_signal_get(other_slot) != token) {
            if (ggml_cuda_ar_wait_expired(t0, timeout_ns, err_mine, GGML_CUDA_AR_ERR_CHUNKED)) {
                timed_out = 1;
                break;
            }
#ifdef GGML_USE_HIP
            // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#else
            NO_DEVICE_CODE;
#endif // GGML_USE_HIP
        }

        // Acquire peer's host_other writes strictly before __syncthreads() so
        // every thread in this block causally observes them in Phase 3.
        ggml_cuda_ar_acquire_sys();
        s_timed_out = timed_out;
    }

    __syncthreads();

    if (s_timed_out) {
        return; // peer never arrived: recvbuf keeps the local partial, host aborts on the error word
    }

    // Phase 3: read peer's T_wire vector, cast both sides through T_wire for
    // bit-equivalence, sum in T_dst precision, and write back to recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            alignas(16) T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_ar_load_cv<sizeof(wire)>(wire, &host_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
            }
        }
        if (bid == 0 && tid < count - tail) {
            T_wire peer_val;
            ggml_cuda_ar_load_cv<sizeof(T_wire)>(&peer_val, &host_other[tail + tid]);
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) +
                ggml_cuda_cast<float>(peer_val));
        }
    }
}

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

// ---------------------------------------------------------------------------
// Tagged-word kernel AllReduce (GGML_CUDA_AR_TAGGED=1, default off) -- 2 GPUs,
// F32 data on the BF16 wire only, stock (non-lockstep) chunked path only.
//
// Each 64-bit word on the wire carries two BF16 values (low 32 bits) and the
// call's 32-bit token (high 32 bits).  An aligned 8-byte store is single-copy
// atomic, so a reader that sees the expected token in a word also sees that
// word's payload: the token is its own valid flag.  This drops the stock
// kernel's per-block arrival int, its release store / acquire fence and the
// __syncthreads() hops around them.  Every thread writes its own words, then
// spins on the peer's words at the same indices and sums them.  The wire
// bytes equal FP32 bytes (2 x 16 bit payload + 32 bit tag per 2 values), so
// this only pays on small (decode) reductions where latency, not bytes, rules.
//
// Arithmetic is the stock BF16 path's: recv = float(bf16(mine)) +
// float(bf16(peer)), so results are bit-identical to GGML_CUDA_AR_TAGGED=0 at
// the same wire (both cards compute the same sum, IEEE add is commutative).
//
// Staging: tagged words live in their own pinned region (host_tag, same slot
// layout as host_buf), never shared with the stock kernels, so every word a
// reader can see was written by a tagged call (review t5 r0 #1: a stock call on
// the same slot leaves untagged payload whose top bits could equal a token).
// Slot reuse: the 2+ slot ring is reused only after both cards finished the
// call that last used the slot (host cudaEventSynchronize or the async slot
// wait), and a card cannot start call N+1 before its peer wrote call N+1's
// words, which the peer does only after finishing call N.  Tag = call token | 1:
// never 0 (host_tag is zeroed at init), and two calls on one slot have tokens
// >= pool_size >= 2 apart, so their tags differ (|1 only merges N and N+1).
// ---------------------------------------------------------------------------
static __device__ __forceinline__ uint64_t ggml_cuda_ar_tag_word(float a, float b, uint32_t tag) {
    const nv_bfloat16 ha = __float2bfloat16(a);
    const nv_bfloat16 hb = __float2bfloat16(b);
    const uint32_t lo = (uint32_t) __bfloat16_as_ushort(ha) | ((uint32_t) __bfloat16_as_ushort(hb) << 16);
    return ((uint64_t) tag << 32) | lo;
}

static __device__ __forceinline__ float ggml_cuda_ar_tag_lo(uint64_t w) {
    return __bfloat162float(__ushort_as_bfloat16((unsigned short) (w & 0xffffu)));
}
static __device__ __forceinline__ float ggml_cuda_ar_tag_hi(uint64_t w) {
    return __bfloat162float(__ushort_as_bfloat16((unsigned short) ((w >> 16) & 0xffffu)));
}

static __global__ void ggml_cuda_ar_tagged_kernel(
        const float *    sendbuf,
        float *          recvbuf,
        uint64_t *       host_mine,
        const uint64_t * host_other,
        int              count,
        uint32_t         token,
        uint64_t         timeout_ns,
        uint32_t *       err_mine) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    const int gtid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int gnt     = gridDim.x * blockDim.x;
    const int n_words = (count + 1) / 2;   // 2 values per word, last value padded with 0
    const int n_vec   = count / 4;         // whole 2-word vectors (16 B, 4 values); the 1-2 words after them are tail words
    const uint64_t tag = (uint64_t) token << 32;

    // One thread owns words [2i, 2i+1] (values 4i..4i+3), block 0 thread 0 also the tail
    // words, in both phases, so a thread only ever waits for the peer's copy of its own words.
    for (int i = gtid; i < n_vec; i += gnt) {
        const float4 v = *reinterpret_cast<const float4 *>(sendbuf + 4 * i);
        const uint64_t w0 = ggml_cuda_ar_tag_word(v.x, v.y, token);
        const uint64_t w1 = ggml_cuda_ar_tag_word(v.z, v.w, token);
        asm volatile("st.volatile.global.v2.u64 [%0], {%1, %2};" :: "l"(host_mine + 2 * i), "l"(w0), "l"(w1) : "memory");
    }
    const bool tail_owner = gtid == 0;
    if (tail_owner) {
        for (int k = 2 * n_vec; k < n_words; ++k) {
            const int e = 2 * k;
            const float b = e + 1 < count ? sendbuf[e + 1] : 0.0f;
            const uint64_t w = ggml_cuda_ar_tag_word(sendbuf[e], b, token);
            asm volatile("st.volatile.global.u64 [%0], %1;" :: "l"(host_mine + k), "l"(w) : "memory");
        }
    }

    const uint64_t t0 = timeout_ns != 0 ? ggml_cuda_ar_wall_ns() : 0;
    for (int i = gtid; i < n_vec; i += gnt) {
        uint64_t w0, w1;
        for (;;) {
            asm volatile("ld.volatile.global.v2.u64 {%0, %1}, [%2];" : "=l"(w0), "=l"(w1) : "l"(host_other + 2 * i) : "memory");
            if ((w0 & 0xffffffff00000000ull) == tag && (w1 & 0xffffffff00000000ull) == tag) {
                break;
            }
            if (ggml_cuda_ar_wait_expired(t0, timeout_ns, err_mine, GGML_CUDA_AR_ERR_CHUNKED)) {
                return; // peer never arrived: recvbuf keeps the local partial, host aborts on the error word
            }
            __nanosleep(64);
        }
        const float4 v = *reinterpret_cast<const float4 *>(sendbuf + 4 * i);
        float4 r;
        r.x = __bfloat162float(__float2bfloat16(v.x)) + ggml_cuda_ar_tag_lo(w0);
        r.y = __bfloat162float(__float2bfloat16(v.y)) + ggml_cuda_ar_tag_hi(w0);
        r.z = __bfloat162float(__float2bfloat16(v.z)) + ggml_cuda_ar_tag_lo(w1);
        r.w = __bfloat162float(__float2bfloat16(v.w)) + ggml_cuda_ar_tag_hi(w1);
        *reinterpret_cast<float4 *>(recvbuf + 4 * i) = r;
    }
    for (int k = 2 * n_vec; tail_owner && k < n_words; ++k) {
        const int e = 2 * k;
        uint64_t w;
        for (;;) {
            asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(w) : "l"(host_other + k) : "memory");
            if ((w & 0xffffffff00000000ull) == tag) {
                break;
            }
            if (ggml_cuda_ar_wait_expired(t0, timeout_ns, err_mine, GGML_CUDA_AR_ERR_CHUNKED)) {
                return;
            }
            __nanosleep(64);
        }
        const float a = sendbuf[e];
        const float b = e + 1 < count ? sendbuf[e + 1] : 0.0f;
        recvbuf[e] = __bfloat162float(__float2bfloat16(a)) + ggml_cuda_ar_tag_lo(w);
        if (e + 1 < count) {
            recvbuf[e + 1] = __bfloat162float(__float2bfloat16(b)) + ggml_cuda_ar_tag_hi(w);
        }
    }
#else
    GGML_UNUSED_VARS(sendbuf, recvbuf, host_mine, host_other, count, token, timeout_ns, err_mine);
    NO_DEVICE_CODE;
#endif
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Maximum chunk size (bytes per GPU) handled by one chunked kernel launch.
// Larger tensors are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB

// Cap chunked staging at 32 MiB per device (matching COPY_MAX_BYTES) -> max 32 slots.
static constexpr size_t GGML_CUDA_AR_POOL_MAX_BYTES_PER_DEV = 32 * 1024 * 1024;

// Number of slots in the event / arrival ring. GGML_CUDA_TS_AR_POOL=<n> (default 0 = opt-in; measured only on 1-slot qwen4exp -sm tensor): n staging slots with non-blocking
// cudaStreamWaitEvent slot reuse; 0 (or off/no/false) = legacy 2-slot ring guarded by a host cudaEventSynchronize.
// Lockstep keeps its 3-slot staging and device counter ring (the pool only sizes its counters).
static constexpr int GGML_CUDA_AR_POOL_SIZE_STOCK = 2;
static constexpr int GGML_CUDA_AR_POOL_SIZE_MAX   =
    static_cast<int>(GGML_CUDA_AR_POOL_MAX_BYTES_PER_DEV / GGML_CUDA_AR_MAX_BYTES);
static_assert(GGML_CUDA_AR_POOL_SIZE_MAX >= GGML_CUDA_AR_POOL_SIZE_STOCK, "pool size");
static_assert(GGML_CUDA_AR_POOL_SIZE_MAX >= GGML_CUDA_AR_LOCKSTEP_POOL_SIZE, "pool size");

// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB

// AR wire size at which the copy-engine path takes over from the chunked-
// kernel path.  Override via GGML_CUDA_AR_COPY_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB
// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    cudaEvent_t ker = nullptr;  // AllReduce kernel complete
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

// CUDA graphs captured with P2P AllReduce nodes, process-wide (a P2P kill must not let them replay)
static std::atomic<int> g_ggml_cuda_ar_p2p_graphs{0};

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    int      pool_size;
    bool     async_slot_wait; // GGML_CUDA_TS_AR_POOL>0: guard slot reuse with cudaStreamWaitEvent (no host sync)
    bool     test_ab_last_async = true; // [TSP35-TESTAB] last mode logged by the test-only A/B switch
    bool     lockstep;
    int      lockstep_last_slot;
    int      lockstep_saved_last_slot;
    int      lockstep_capture_n;
    int      lockstep_capture_idx;
    size_t   buf_bytes;    // bytes per device in host_buf[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    bool     use_q8;         // GGML_CUDA_AR_Q8=1: compress reductions via block-32 Q8_0 SoA wire
    size_t   q8_threshold;   // minimum input tensor size (bytes) to use Q8_0 wire
    bool     q8_logged;
    int      p2p_mode;       // GGML_CUDA_AR_P2P: 0=off (default), 1=auto, 2=require, 3=sized (auto + full canary, size gate)
    bool     p2p_pipe;       // GGML_CUDA_AR_P2P_PIPE (default on, =0 off): chunked P2P copy+add overlap
    int      mapped_mode;    // GGML_CUDA_AR_MAPPED: 0=off (default), 1=opt-in (non-P2P), 2=force mapped
    size_t   p2p_min_bytes;  // mode 3: P2P only for reductions whose input is >= this many bytes (GGML_CUDA_AR_P2P_MIN_BYTES,
                             // default 1 MiB); host-staged below. 0 (modes 1/2) = P2P for every reduction, as before.
    bool     p2p_call;       // per-call: this reduction may use P2P (set at the top of ggml_cuda_ar_allreduce)
    uint64_t n_p2p_calls;    // calls that took the P2P path (test hook)
    int      n_p2p_graphs = 0; // graphs captured with P2P AllReduce nodes on this pipeline
    uint64_t n_host_calls;   // calls that took the host-staged path (test hook)
    uint64_t call_count;
    uint64_t timeout_ns;   // GGML_CUDA_AR_TIMEOUT_MS * 1e6; 0 = unbounded peer wait (default)
    bool     tagged;       // GGML_CUDA_AR_TAGGED=1: BF16-wire chunked ARs use tagged words (no arrival int / fence)
    bool     tagged_logged; // first tagged launch logged (engagement proof for tests)
    bool     l2pf;         // GGML_CUDA_AR_L2PF=1: extra AR CTAs pre-warm next MUL_MAT weights into L2
    bool     l2pf_logged;  // first active L2PF launch logged (engagement proof for tests)
    size_t   l2pf_budget_bytes[GGML_CUDA_MAX_DEVICES];
    bool     fuse_norm;    // GGML_CUDA_AR_FUSE_NORM=1: fused BF16 AR+ADD+RMSNorm*gamma
    bool     fuse_norm_logged;
    bool     tag3;         // GGML_CUDA_AR_TAG3=1: compact 1.33x 3xBF16+16b-tag one-way push (sm_80+ CUDA)
    bool     tag3_logged;

    // Untagged 3-slot mapped-host device-counter ring for standalone fuse_norm when
    // !tag3 && !lockstep && !p2p.enabled.
    bool                      fn_ring_ready;
    int                       fn_last_slot;
    int                       fn_saved_last_slot;
    ggml_cuda_ar_host_mapping fn_host_buf[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_ar_host_mapping fn_arrival;
    uint32_t *                fn_dev_counter[GGML_CUDA_MAX_DEVICES];

    // Compact 1.33x 3xBF16+16b-tag one-way push 3-slot rings (host mapped RAM or P2P VRAM).
    // Normal decode AR ring (0.75 MiB/GPU, allocated when tag3 is on):
    bool                      tag3_ar_ready;
    int                       tag3_ar_last_slot;
    int                       tag3_ar_saved_last_slot;
    uint64_t                  tag3_ar_epoch_uses[GGML_CUDA_AR_TAG3_POOL_SIZE];
    ggml_cuda_ar_host_mapping tag3_ar_host[GGML_CUDA_MAX_DEVICES];
    uint8_t *                 tag3_ar_dev[GGML_CUDA_MAX_DEVICES];
    uint32_t *                tag3_ar_counter[GGML_CUDA_MAX_DEVICES];

    // Fused AR+ADD+RMSNorm tag3 ring (1.00 MiB/GPU, allocated when tag3 && fuse_norm):
    bool                      tag3_fn_ready;
    int                       tag3_fn_last_slot;
    int                       tag3_fn_saved_last_slot;
    uint64_t                  tag3_fn_epoch_uses[GGML_CUDA_AR_TAG3_POOL_SIZE];
    ggml_cuda_ar_host_mapping tag3_fn_host[GGML_CUDA_MAX_DEVICES];
    uint8_t *                 tag3_fn_dev[GGML_CUDA_MAX_DEVICES];
    uint32_t *                tag3_fn_counter[GGML_CUDA_MAX_DEVICES];

    ggml_cuda_ar_p2p_state    p2p;
    ggml_cuda_ar_mapped_state mapped;

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    ggml_cuda_ar_host_mapping host_tag[GGML_CUDA_MAX_DEVICES];   // pinned staging (tagged kernel only; allocated when tagged)
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    uint32_t *                dev_counter[GGML_CUDA_MAX_DEVICES]; // per-(slot, block) monotonic counter in VRAM (lockstep)
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    // Duplex wire (default without P2P, GGML_CUDA_AR_DUPLEX): second non-blocking stream per
    // device that carries the copy-engine H2Ds, so streams[i] carries only the
    // D2Hs.  Unused when duplex is off.
    cudaStream_t             streams_h2d[GGML_CUDA_MAX_DEVICES];
    bool                     duplex;
    bool                     fuse_add;
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE_MAX];

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on the stream that
    // carries the H2Ds (streams[i], or streams_h2d[i] with the duplex wire)
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and cudaMemset.
    // Use ggml_cuda_ar_arrival_ptr() to index.
    ggml_cuda_ar_host_mapping arrival;

    // Bounded-wait error words (only when timeout_ns > 0): one 64-byte line per
    // rank in mapped pinned host memory; the kernels write, the host reads.
    ggml_cuda_ar_host_mapping err;
};

static constexpr size_t GGML_CUDA_AR_ERR_STRIDE = 64;

static uint32_t * ggml_cuda_ar_err_ptr(const ggml_cuda_ar_pipeline * p, int rank) {
    return p->timeout_ns ? reinterpret_cast<uint32_t *>(p->err.dev + (size_t) rank * GGML_CUDA_AR_ERR_STRIDE) : nullptr;
}

// Base pointer for the (slot, rank) per-block token block.  The kernel adds
// blockIdx.x * (ARRIVAL_STRIDE/sizeof(int)) internally to land on its own slot.
static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}

static uint32_t * ggml_cuda_ar_lockstep_counter_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    return p->dev_counter[rank] + (size_t) slot * GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS;
}

static uint32_t * ggml_cuda_ar_fn_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t) slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<uint32_t *>(p->fn_arrival.dev + offset);
}

static uint32_t * ggml_cuda_ar_fn_counter_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    return p->fn_dev_counter[rank] + (size_t) slot * GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS;
}

static std::atomic<uint64_t> g_ar_fuse_norm_launches{0};
static std::atomic<uint64_t> g_ar_tag3_ar_launches{0};
static std::atomic<uint64_t> g_ar_tag3_fn_launches{0};
static std::atomic<uint64_t> g_ar_tag3_epoch_resets{0};

static bool ggml_cuda_ar_streams_capturing(const ggml_cuda_ar_pipeline * p, ggml_backend_t * backends) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    for (int i = 0; i < p->n_devices; ++i) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cuda_ctx->stream(), &st) == cudaSuccess &&
                st == cudaStreamCaptureStatusActive) {
            return true;
        }
    }
    return false;
#else
    GGML_UNUSED_VARS(p, backends);
    return false;
#endif
}

// Per-tensor Q8 wire selection by size. p->use_q8 only says the pipeline MAY compress; a given tensor is compressed
// only when it is big enough (input bytes >= GGML_CUDA_AR_Q8_THRESHOLD, or, with no threshold, its Q8 wire >= the copy
// threshold). Every decision that depends on "does this reduction use the 8-bit wire" must use this helper, not p->use_q8,
// or small decode tensors lose their BF16/tag/fused paths whenever the opt-in wire is on for prefill.
static inline bool ggml_cuda_ar_q8_size_selected(const ggml_cuda_ar_pipeline * p, size_t input_nbytes, size_t ne) {
    return p->use_q8 &&
        (p->q8_threshold > 0
            ? input_nbytes >= p->q8_threshold
            : (p->copy_threshold > 0 && ggml_cuda_ar_q8_wire_bytes(ne) >= p->copy_threshold));
}

// Fast capture check: avoids per-call cudaStreamIsCapturing() driver mutex stalls on eager calls.
// All whole-graph and lockstep captures set lockstep_capture_n > 0 or whole_graph_is_capturing();
// only raw mapped-mode capture tests require querying cudaStreamIsCapturing() on large/Q8 calls.
static inline bool ggml_cuda_ar_fast_capturing(
        const ggml_cuda_ar_pipeline * p, ggml_backend_t * backends, bool need_raw_check) {
    if (p->lockstep_capture_n > 0 ||
            ggml_cuda_whole_graph_is_capturing(p->devices[0]) ||
            ggml_cuda_whole_graph_is_capturing(p->devices[1])) {
        return true;
    }
    return need_raw_check ? ggml_cuda_ar_streams_capturing(p, backends) : false;
}

static int ggml_cuda_ar_ring3_next_slot(ggml_cuda_ar_pipeline * p, int & last_slot, bool capturing) {
    int slot = 0;
    if (p->lockstep_capture_n > 0) {
        GGML_ASSERT(p->lockstep_capture_idx < p->lockstep_capture_n);
        slot = ggml_cuda_ar_lockstep_graph_slot(p->lockstep_capture_idx, p->lockstep_capture_n);
        p->lockstep_capture_idx++;
    } else if (capturing) {
        slot = (last_slot + 1) % GGML_CUDA_AR_TAG3_POOL_SIZE;
    } else {
        // Keep eager calls in slots {1, 2} so slot 0 stays clear for graph start
        // and consecutive eager calls always alternate slots.
        slot = (last_slot == 1) ? 2 : 1;
    }
    last_slot = slot;
    return slot;
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

static int64_t ggml_cuda_ar_env_i64(const char * name, int64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const long long parsed = strtoll(value, &end, 10);
    return end != value ? (int64_t) parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int  slot;
    int  token;
    bool pool_lapped;
    bool async_wait; // guard slot reuse on device (event-wait pool) instead of the host sync done here
};

static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p, bool force_async_wait = false) {
    bool async_wait = p->async_slot_wait || force_async_wait;
    int  pool_size  = p->pool_size;
    if (p->async_slot_wait) {
        // [TSP35-TESTAB] test-only (GGML_RUNTIME_SWITCH_FILE set, see ggml-runtime-switch.h): a file value GGML_CUDA_TS_AR_POOL=0
        // runs this call as the stock 2-slot ring with the host wait, inside the same process (slots 0-1 of the allocated pool).
        // Production never reads the switch. Switching either way keeps every slot's reuse guarded: both modes wait on the
        // slot's latest ker record, and a slot s < 2 used at call c is next used at c' >= c + 2 in either mode (c' and c are
        // both = s mod 2), so the arrival tokens of two uses of one slot still differ by >= 2.
        static const bool rs_live = [] {
            const char * f = getenv("GGML_RUNTIME_SWITCH_FILE");
            const bool live = f != nullptr && f[0] != '\0';
            if (live) {
                GGML_LOG_WARN("[TSP35-TESTAB] test-only A/B switch live (GGML_RUNTIME_SWITCH_FILE=%s): AllReduce pool mode per call\n", f);
            }
            return live;
        }();
        if (rs_live && p->pool_size % 2 == 0) { // the token-distance argument below needs an even pool (n = 8 in all gates)
            if (ggml_rs_get_int("GGML_CUDA_TS_AR_POOL", 1) <= 0) {
                async_wait = false;
                pool_size  = GGML_CUDA_AR_POOL_SIZE_STOCK;
            }
            if (async_wait != p->test_ab_last_async) {
                p->test_ab_last_async = async_wait;
                GGML_LOG_WARN("[TSP35-TESTAB] AllReduce pool -> %s at call %llu\n", async_wait ? "8-slot event wait" : "2-slot host wait",
                              (unsigned long long) p->call_count);
            }
        }
    }
    const int  slot        = static_cast<int>(p->call_count % (uint64_t) pool_size);
    const bool pool_lapped = p->call_count >= (uint64_t) pool_size;
    p->call_count++;

    if (pool_lapped && !async_wait) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventSynchronize(p->ev_pool[i][slot].ker));
        }
    }

    return { slot, (int) p->call_count, pool_lapped, async_wait };
}

// Device-side guard for slot reuse when async_slot_wait is enabled: enqueue
// waits on both devices' prior ev_pool[*][slot].ker before either device reuses
// slot or re-records ev_pool[*][slot].ker.
static void ggml_cuda_ar_wait_slot_async(
        ggml_cuda_ar_pipeline * p,
        cudaStream_t            streams[GGML_CUDA_MAX_DEVICES],
        int                     slot) {
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        for (int j = 0; j < p->n_devices; ++j) {
            CUDA_CHECK(cudaStreamWaitEvent(streams[i], p->ev_pool[j][slot].ker));
        }
    }
}

static int ggml_cuda_ar_lockstep_next_slot(ggml_cuda_ar_pipeline * p) {
    int slot = 0;
    if (p->lockstep_capture_n > 0) {
        GGML_ASSERT(p->lockstep_capture_idx < p->lockstep_capture_n);
        slot = ggml_cuda_ar_lockstep_graph_slot(p->lockstep_capture_idx, p->lockstep_capture_n);
        p->lockstep_capture_idx++;
    } else {
        // Keep eager lockstep ARs in slots {1, 2} so they never end on slot 0
        // (every captured graph starts on slot 0) and never reuse the prior slot.
        slot = (p->lockstep_last_slot == 1) ? 2 : 1;
    }
    p->lockstep_last_slot = slot;
    return slot;
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)).
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

// P2P for the reduction in flight: verified at init AND allowed for this call's size (mode 3 size gate).
static inline bool ggml_cuda_ar_p2p_active(const ggml_cuda_ar_pipeline * p) {
    // the process-wide kill also stops pipelines whose own canary passed earlier (folded into p2p_call per call)
    return p->p2p.enabled && p->p2p_call;
}

static inline bool ggml_cuda_ar_peer_copy_allowed(const ggml_cuda_ar_pipeline * p) {
#if defined(GGML_CUDA_NO_PEER_COPY)
    GGML_UNUSED(p);
    return false;
#else
    return ggml_cuda_ar_p2p_active(p);
#endif
}

static size_t ggml_cuda_ar_effective_copy_bytes(const ggml_cuda_ar_pipeline * p) {
    return ggml_cuda_ar_peer_copy_allowed(p) ? p->p2p.copy_bytes : p->copy_bytes;
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {
    const ggml_cuda_device_guard dev_guard;

    const int64_t req_ar_p2p    = ggml_cuda_ar_env_i64("GGML_CUDA_AR_P2P", 0);
    const int64_t req_ar_mapped = ggml_cuda_ar_env_i64("GGML_CUDA_AR_MAPPED", 0);

    if (req_ar_p2p == 2 && req_ar_mapped == 2) {
        GGML_ABORT("Conflicting GGML_CUDA_AR_P2P=2 and GGML_CUDA_AR_MAPPED=2");
    }

    if (n_devices != 2) {
        if (req_ar_p2p == 2) {
            GGML_ABORT("GGML_CUDA_AR_P2P=2 requested, but internal AllReduce requires n_devices=2 (got %zu)", n_devices);
        }
        if (req_ar_mapped == 2) {
            GGML_ABORT("GGML_CUDA_AR_MAPPED=2 requested, but internal AllReduce requires n_devices=2 (got %zu)", n_devices);
        }
        GGML_LOG_DEBUG("%s: internal AllReduce only supports n_devices=2 (got %zu); "
                       "falling back\n", __func__, n_devices);
        return nullptr;
    }

    // The chunked kernel uses __nanosleep (NVIDIA, sm70+) or
    // __builtin_amdgcn_s_sleep (AMD).
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_VOLTA) {
            if (req_ar_p2p == 2) {
                GGML_ABORT("GGML_CUDA_AR_P2P=2 requested, but device %d has compute capability %d < %d",
                           devices[i], cc, GGML_CUDA_CC_VOLTA);
            }
            if (req_ar_mapped == 2) {
                GGML_ABORT("GGML_CUDA_AR_MAPPED=2 requested, but device %d has compute capability %d < %d",
                           devices[i], cc, GGML_CUDA_CC_VOLTA);
            }
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_VOLTA, devices[i], cc);
            return nullptr;
        }
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->lockstep         = ggml_cuda_ar_env_u64("GGML_CUDA_AR_LOCKSTEP", 0) != 0;
    const int     min_pool = p->lockstep ? GGML_CUDA_AR_LOCKSTEP_POOL_SIZE : GGML_CUDA_AR_POOL_SIZE_STOCK;
    // [TSP35-POOL8] GGML_CUDA_TS_AR_POOL=<n>: n-slot event-wait pool (cudaStreamWaitEvent slot guard, no host wait); unset or
    // 0/off = legacy 2-slot ring whose host cudaEventSynchronize blocks on every AllReduce once it wraps. opt-in in v0.8.3 (set 8 for
    // one-slot Qwen4 MoE (qwen4exp) -sm tensor, where that host wait capped how far the host could queue ahead
    // (PROF35: 140 host event syncs per round). Not a default: 27B 24dense read -2.5% with it (one copy-heavy screen seed).
    const int64_t req_pool = [] {
        const char * v = getenv("GGML_CUDA_TS_AR_POOL");
        if (v != nullptr && (strcmp(v, "off") == 0 || strcmp(v, "no") == 0 || strcmp(v, "false") == 0)) {
            return (int64_t) 0;
        }
        return ggml_cuda_ar_env_i64("GGML_CUDA_TS_AR_POOL", 0);
    }();
    p->async_slot_wait     = req_pool > 0;
    p->pool_size           = p->async_slot_wait
        ? static_cast<int>(std::min<int64_t>(GGML_CUDA_AR_POOL_SIZE_MAX, std::max<int64_t>(min_pool, req_pool)))
        : min_pool;
    p->lockstep_last_slot       = -1;
    p->lockstep_saved_last_slot = -1;
    p->lockstep_capture_n       = 0;
    p->lockstep_capture_idx     = 0;
    p->fn_last_slot             = -1;
    p->fn_saved_last_slot       = -1;
    p->tag3_ar_last_slot        = -1;
    p->tag3_ar_saved_last_slot  = -1;
    p->tag3_fn_last_slot        = -1;
    p->tag3_fn_saved_last_slot  = -1;
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    p->copy_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT);
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    // Default 1: every reduce takes the BF16 round-trip (half the bytes, not exact), as before TSPLIT08.
    // GGML_CUDA_AR_BF16_THRESHOLD=0 sends F32 inputs as F32, so the wire adds no rounding to a tensor-split
    // reduce (TSPLIT08 FP32 wire; default flip waits for its speed gate); a larger value uses BF16 only for
    // inputs of at least that many bytes. LLAMA_INK_TSPLIT=1 (Inkling 2 under tensor split, held to the
    // exact wire) makes 0 the default; the env still wins.
    {
        const char * ink = getenv("LLAMA_INK_TSPLIT");
        const bool ink_tsplit = (ink && atoi(ink) != 0);
        p->bf16_threshold = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", ink_tsplit ? 0 : 1);
        // MCARD083 flag-off: the Q8_0 wire rounds every partial sum (not lossless); opt-in GGML_CUDA_AR_Q8=1 until its KLD + speed gate
        p->use_q8         = ggml_cuda_ar_env_u64("GGML_CUDA_AR_Q8", 0) != 0;
    }
    {
        const char * qt = getenv("GGML_CUDA_AR_Q8_THRESHOLD");
        p->q8_threshold = (qt && qt[0] != '\0') ? ggml_cuda_ar_env_u64("GGML_CUDA_AR_Q8_THRESHOLD", 0) : 0;
    }
    const char * ar_p2p_env   = getenv("GGML_CUDA_AR_P2P");
    const bool   p2p_explicit = ar_p2p_env != nullptr && ar_p2p_env[0] != '\0';
    {
        const char * gl_p2p = getenv("GGML_CUDA_P2P");
        if (gl_p2p && strcmp(gl_p2p, "0") == 0) {
            if (p2p_explicit && atoi(ar_p2p_env) == 2) {
                GGML_ABORT("Conflicting GGML_CUDA_P2P=0 and GGML_CUDA_AR_P2P=2");
            }
            p->p2p_mode = 0;
        } else if (p2p_explicit) {
            p->p2p_mode = static_cast<int>(ggml_cuda_ar_env_i64("GGML_CUDA_AR_P2P", 0));
        } else {
            // Default auto-verify (mode 1): stays 100% OFF with zero peer calls unless the host is
            // explicitly confirmed (GGML_CUDA_P2P_CONFIRMED=1 or ~/.config/llama/p2p-confirmed),
            // has full ReBAR (BAR1 >= VRAM), and passes the full 64 KiB bidirectional SM+CE canary.
            // Kill switch: GGML_CUDA_AR_P2P=0 (or GGML_CUDA_P2P=0).
            p->p2p_mode = 1;
        }
    }
    if (p->p2p_mode < 0 || p->p2p_mode > 3) {
        GGML_LOG_WARN("%s: invalid GGML_CUDA_AR_P2P=%d (expected 0, 1, 2, or 3); treating as 0 (off)\n",
                      __func__, p->p2p_mode);
        p->p2p_mode = 0;
    }
    p->p2p_pipe = ggml_cuda_ar_env_u64("GGML_CUDA_AR_P2P_PIPE", 1) != 0;
    const char * ar_mapped_env   = getenv("GGML_CUDA_AR_MAPPED");
    const bool   mapped_explicit = ar_mapped_env != nullptr && ar_mapped_env[0] != '\0';
    {
        if (mapped_explicit) {
            p->mapped_mode = static_cast<int>(ggml_cuda_ar_env_i64("GGML_CUDA_AR_MAPPED", 0));
            if (p->mapped_mode > 0 && !p2p_explicit) {
                p->p2p_mode = 0; // explicit GGML_CUDA_AR_MAPPED=1/2 takes precedence over default P2P auto
            }
        } else {
            // Auto-mapped for GGML_CUDA_WHOLE_GRAPH=1 is resolved after ggml_cuda_ar_p2p_init so
            // unconfirmed hosts (where default P2P auto stays off) still get zero-copy mapped AR.
            p->mapped_mode = 0;
        }
        if (p->mapped_mode < 0 || p->mapped_mode > 2) {
            GGML_LOG_WARN("%s: invalid GGML_CUDA_AR_MAPPED=%d (expected 0, 1, or 2); treating as 0 (off)\n",
                          __func__, p->mapped_mode);
            p->mapped_mode = 0;
        }
    }
    // Flag-off: GGML_CUDA_AR_P2P=3 = P2P only for large (prefill) reductions, host-staged for small (decode)
    // ones; P2P costs ~17% more per decode-size sync on PCIe 3090s but is 1.6-1.7x faster at prefill sizes (measured on 2x RTX 3090).
    p->p2p_min_bytes = 0;
    if (p->p2p_mode == 3) {
        p->p2p_min_bytes = std::max<uint64_t>(1, ggml_cuda_ar_env_u64("GGML_CUDA_AR_P2P_MIN_BYTES", 1024 * 1024));
    }
    p->p2p_call = true;
    p->n_p2p_calls = 0;
    p->n_host_calls = 0;
    // Duplex wire: the H2Ds get their own stream, so the two directions of the
    // link run at the same time.  With one shared stream a device uploads
    // nothing until all of its downloads are queued behind it.
    // Default: on when reductions are host-staged (no P2P; resolved after
    // ggml_cuda_ar_p2p_init below), CUDA only.  GGML_CUDA_AR_DUPLEX=0/1 forces it.
    const char * duplex_env      = getenv("GGML_CUDA_AR_DUPLEX");
    const bool   duplex_explicit = duplex_env != nullptr && duplex_env[0] != '\0';
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    p->duplex           = ggml_cuda_ar_env_u64("GGML_CUDA_AR_DUPLEX", 0) != 0;
#else
    p->duplex           = ggml_cuda_ar_env_u64("GGML_CUDA_AR_DUPLEX", 1) != 0;
#endif
    // Default off: GGML_CUDA_AR_FUSE_ADD=1 enables the fused AllReduce +
    // replicated-residual ADD epilogue entry point (FP32 wire only).
    p->fuse_add         = ggml_cuda_ar_env_u64("GGML_CUDA_AR_FUSE_ADD", 0) != 0;
    p->timeout_ns       = std::min<uint64_t>(ggml_cuda_ar_env_u64("GGML_CUDA_AR_TIMEOUT_MS", 0), 86400000ull) * 1000000ull; // cap 1 day
    p->tagged           = ggml_cuda_ar_env_u64("GGML_CUDA_AR_TAGGED", 0) != 0;
    // GGML_CUDA_AR_FUSE_SANDWICH=1 (Gemma sandwich norms) uses the same fused-norm rings.
    p->fuse_norm        = (ggml_cuda_ar_env_u64("GGML_CUDA_AR_FUSE_NORM", 0) != 0 ||
                           ggml_cuda_ar_env_u64("GGML_CUDA_AR_FUSE_SANDWICH", 0) != 0) && !p->tagged;
    const char * tag3_env      = getenv("GGML_CUDA_AR_TAG3");
    const bool   tag3_explicit = tag3_env != nullptr && tag3_env[0] != '\0';
    p->tag3 = tag3_explicit ? (ggml_cuda_ar_env_u64("GGML_CUDA_AR_TAG3", 0) != 0 && !p->tagged) : false;
    p->l2pf             = ggml_cuda_ar_env_u64("GGML_CUDA_AR_L2PF", 0) != 0;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    if (p->tagged) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_TAGGED is CUDA only; ignored on HIP/MUSA\n", __func__);
        p->tagged = false;
    }
    if (p->fuse_norm) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_FUSE_NORM is CUDA only; ignored on HIP/MUSA\n", __func__);
        p->fuse_norm = false;
    }
    if (p->tag3) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_TAG3 is CUDA only; ignored on HIP/MUSA\n", __func__);
        p->tag3 = false;
    }
    if (p->l2pf) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_L2PF is CUDA only; ignored on HIP/MUSA\n", __func__);
        p->l2pf = false;
    }
    if (p->timeout_ns) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_TIMEOUT_MS is CUDA only; ignored on HIP/MUSA\n", __func__);
        p->timeout_ns = 0;
    }
    if (p->mapped_mode > 0) {
        if (p->mapped_mode == 2) {
            GGML_ABORT("GGML_CUDA_AR_MAPPED=2 requested, but mapped-host AllReduce is CUDA-only");
        }
        GGML_LOG_WARN("%s: GGML_CUDA_AR_MAPPED is CUDA only; ignored on HIP/MUSA\n", __func__);
        p->mapped_mode = 0;
    }
#else
    if (p->tag3) {
        for (size_t i = 0; i < n_devices; ++i) {
            const int cc = ggml_cuda_info().devices[devices[i]].cc;
            if (cc < GGML_CUDA_CC_AMPERE) {
                GGML_LOG_WARN("%s: GGML_CUDA_AR_TAG3 requires compute capability >= %d (device %d has cc=%d); disabling\n",
                              __func__, GGML_CUDA_CC_AMPERE, devices[i], cc);
                p->tag3 = false;
                break;
            }
        }
    }
#endif
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
        p->l2pf_budget_bytes[i] = p->l2pf ? ggml_cuda_ar_l2pf_budget_bytes(devices[i]) : 0;
    }

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        if (p->duplex) {
            cudaStream_t stream_h2d = nullptr;
            if (cudaStreamCreateWithFlags(&stream_h2d, cudaStreamNonBlocking) != cudaSuccess) {
                GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags (duplex H2D) failed for device %d\n",
                               __func__, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            p->streams_h2d[i] = stream_h2d;
        }

        for (int s = 0; s < p->pool_size; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].ker, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Arrival ring: cache-line padded so each GPU's int is on its own line.
    const size_t arrival_bytes =
        (size_t) p->pool_size * n_devices *
        GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    ggml_cuda_set_device(p->devices[0]);
    if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    if (p->timeout_ns) {
        const size_t err_bytes = (size_t) n_devices * GGML_CUDA_AR_ERR_STRIDE;
        if (p->err.alloc(err_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for AR error words failed (%zu bytes)\n", __func__, err_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        memset(p->err.host, 0, err_bytes);
        GGML_LOG_WARN("%s: AR_TIMEOUT engaged: peer wait bounded at %llu ms (error -> abort)\n",
                      __func__, (unsigned long long) (p->timeout_ns / 1000000ull));
    }

    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;

    // Initialize P2P and Mapped-Host paths BEFORE allocating fallback host_buf/host_large/dev_tmp
    // so mapped mode can skip the host-staged buffers and strict mutual exclusion holds between P2P and Mapped-Host.
    // Sized mode mixes P2P and host-staged calls; the lockstep slot ring shares lockstep_last_slot with the P2P path, so
    // the two are not combined (lockstep is opt-in and off by default).
    if (p->p2p_mode == 3 && p->lockstep) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_P2P=3 (sized) is not supported with GGML_CUDA_AR_LOCKSTEP=1; P2P off\n", __func__);
        p->p2p_mode = 0;
    }
    char p2p_diag[256] = {};
    const int eff_p2p_mode = (p->mapped_mode == 2) ? 0 : p->p2p_mode;
    const bool p2p_ok = ggml_cuda_ar_p2p_init(&p->p2p, p->devices, p->buf_bytes, p->copy_bytes, eff_p2p_mode, p2p_diag, sizeof(p2p_diag));
    if (!p2p_ok && ggml_cuda_p2p_killed() && g_ggml_cuda_ar_p2p_graphs.load() > 0) {
        // Eager calls of earlier pipelines now take the host path, but CUDA graphs captured with P2P AllReduce nodes
        // (opt-in lockstep / test capture only; the server runs the AllReduce eagerly) would replay peer writes.
        GGML_ABORT("P2P data canary failed while %d CUDA graph(s) with P2P AllReduce nodes exist; stopping instead of "
                   "replaying peer writes on a platform that failed the check (see docs/p2p-unlock.md)",
                   (int) g_ggml_cuda_ar_p2p_graphs.load());
    }
    if (p2p_ok) {
        if (p->p2p_mode == 3) {
            GGML_LOG_WARN("%s: P2P_AR=ON sized (P2P for reductions >= %zu B, host-staged below; %s; GGML_CUDA_AR_P2P=0 disables)\n",
                          __func__, p->p2p_min_bytes, p2p_diag);
        } else {
            GGML_LOG_WARN("%s: P2P_AR=ON (%s; GGML_CUDA_AR_P2P=0 disables)\n", __func__, p2p_diag);
        }
    } else if (p->p2p_mode == 3) {
        GGML_LOG_WARN("%s: P2P_AR=OFF (sized mode: %s; host-staged for the whole run)\n", __func__, p2p_diag);
    } else {
        if (p->p2p_mode == 2) {
            ggml_cuda_ar_pipeline_free(p);
            GGML_ABORT("GGML_CUDA_AR_P2P=2 (require, test/gate mode) requested but P2P was refused: %s. "
                       "See docs/p2p-unlock.md ('Before you turn it on'); modes 1 and 3 fall back to host-staged instead", p2p_diag);
        }
        GGML_LOG_WARN("%s: P2P_AR=OFF (%s; using host-staged fallback)\n", __func__, p2p_diag);
    }

    // Opt-in whole-step in-graph zero-copy mapped-host AllReduce (GGML_CUDA_AR_MAPPED=1 or 2).
    // When GGML_CUDA_WHOLE_GRAPH=1 is active and GGML_CUDA_AR_MAPPED was unset, auto-enable mapped
    // host AR whenever P2P is off (e.g. unconfirmed host) or in sized mode (P2P=3).
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!mapped_explicit && ggml_cuda_whole_graph_enabled() &&
            (!p->p2p.enabled || p->p2p_mode == 3) && !p->lockstep &&
            !(tag3_explicit && p->tag3)) {
        p->mapped_mode = 1;
    }
#endif
    // Allowed alongside GGML_CUDA_AR_P2P=3 (sized mode) so small decode reductions run in-graph
    // over mapped host while large prefill reductions use direct P2P copy-engine.
    if (p->mapped_mode > 0 && (!p->p2p.enabled || p->p2p_mode == 3)) {
        char mapped_diag[256] = {};
        if (ggml_cuda_ar_mapped_init(&p->mapped, p->devices, p->buf_bytes, mapped_diag, sizeof(mapped_diag))) {
            // Raise default copy-engine threshold to 2 MiB when caller did not override it (unless
            // P2P=3 is active, where >= 1 MiB should still take the fast P2P copy-engine path).
            const char * ct_env = getenv("GGML_CUDA_AR_COPY_THRESHOLD");
            if ((ct_env == nullptr || ct_env[0] == '\0') && !(p->p2p.enabled && p->p2p_mode == 3)) {
                p->copy_threshold = std::max<size_t>(p->copy_threshold, 2u * 1024u * 1024u);
            }
            if (p->lockstep) {
                // Mapped mode handles graph capture natively via device-side generation counters;
                // disable lockstep scheduling so capture_begin/end never conflict.
                p->lockstep = false;
            }
            GGML_LOG_WARN("%s: MAPPED_AR=ON (%s; GGML_CUDA_AR_MAPPED=0 disables)\n", __func__, mapped_diag);
        } else {
            if (p->mapped_mode == 2) {
                ggml_cuda_ar_pipeline_free(p);
                GGML_ABORT("GGML_CUDA_AR_MAPPED=2 requested but mapped-host AllReduce init failed: %s", mapped_diag);
            }
            GGML_LOG_WARN("%s: MAPPED_AR=OFF (%s; falling back to stock AllReduce)\n", __func__, mapped_diag);
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Auto-enable compact 3xBF16+16b-tag one-way P2P push on Ampere+ when P2P is active for
    // chunked decode sizes and BF16 wire is active (eliminates arrival flag RTT and system fence).
    // Disabled if caller explicitly set GGML_CUDA_AR_TAG3=0, or when WHOLE_GRAPH / L2PF / MAPPED is active.
    if (!tag3_explicit && p->p2p.enabled && p->bf16_threshold > 0 && !p->tagged && !p->l2pf &&
            !p->mapped.enabled && !ggml_cuda_whole_graph_enabled() &&
            (p->p2p_mode != 3 || p->p2p_min_bytes < p->copy_threshold)) {
        bool all_ampere = true;
        for (size_t i = 0; i < n_devices; ++i) {
            if (ggml_cuda_info().devices[devices[i]].cc < GGML_CUDA_CC_AMPERE) {
                all_ampere = false;
                break;
            }
        }
        if (all_ampere) {
            p->tag3 = true;
        }
    }
#endif

    if (p->lockstep) {
        const size_t counter_bytes =
            (size_t) p->pool_size * GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS * sizeof(uint32_t);
        for (size_t i = 0; i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (cudaMalloc(reinterpret_cast<void **>(&p->dev_counter[i]), counter_bytes) != cudaSuccess ||
                    cudaMemset(p->dev_counter[i], 0, counter_bytes) != cudaSuccess ||
                    cudaStreamSynchronize(nullptr) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc/init for lockstep counter failed (%zu bytes) on device %d\n",
                               __func__, counter_bytes, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }
    }

    // Per-device pinned staging buffers -- allocated only when a host-staged chunked kernel
    // (stock, lockstep, tagged, or Q8 over host_buf) can be dispatched.
    const int    host_buf_slots = p->lockstep ? GGML_CUDA_AR_LOCKSTEP_POOL_SIZE : p->pool_size;
    const size_t host_buf_total = (size_t) host_buf_slots * p->buf_bytes;
    // With P2P on, the host-staged path stays allocated: sized mode (GGML_CUDA_AR_P2P=3) sends small reductions through it,
    // and a process-wide P2P kill (failed data canary) moves every pipeline to it mid-run.
    const bool   need_host_buf  = !p->mapped.enabled || p->use_q8;
    if (need_host_buf) {
        for (size_t i = 0; i < n_devices; ++i) {
            if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                               __func__, host_buf_total);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            if (p->tagged && !p->mapped.enabled) {
                if (p->host_tag[i].alloc(host_buf_total) != cudaSuccess) {
                    GGML_LOG_ERROR("%s: alloc for tagged staging failed (%zu bytes)\n", __func__, host_buf_total);
                    ggml_cuda_ar_pipeline_free(p);
                    return nullptr;
                }
                memset(p->host_tag[i].host, 0, host_buf_total); // tag 0 never matches (tags are token | 1)
            }
        }
    }

    // Copy-engine path.
    // P2P peer-copy calls use p2p.copy_bytes (<= copy_bytes) of dev_tmp; host-staged calls (sized mode below the size gate,
    // or after a P2P kill) need the full copy_bytes scratch and host_large, so both are sized for the host path.
    const size_t dev_tmp_bytes  = p->copy_bytes;
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                           __func__, p->copy_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), dev_tmp_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                           __func__, dev_tmp_bytes, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    if (p->async_slot_wait) {
        GGML_LOG_WARN("%s: TS_AR_POOL engaged: pool_size=%d (requested=%lld, cap=%d), "
                      "sync=cudaStreamWaitEvent, chunked_staging=%zu MiB/GPU, lockstep=%d%s; GGML_CUDA_TS_AR_POOL=0 disables\n",
                      __func__, p->pool_size, (long long) req_pool, GGML_CUDA_AR_POOL_SIZE_MAX,
                      need_host_buf ? (host_buf_total >> 20) : (size_t) 0, p->lockstep ? 1 : 0,
                      p->lockstep ? " (lockstep 3-slot ring handles chunked ARs; pool+event-wait applies to copy-engine)" : "");
    }

    if (p->tagged) {
        GGML_LOG_WARN("%s: AR_TAGGED engaged: BF16-wire chunked ARs use tagged 64-bit words%s\n",
                      __func__, (p->lockstep || p->mapped.enabled || p->p2p.enabled) ? " (inactive: superseded by lockstep/mapped/p2p)" : "");
    }
    if (p->l2pf) {
        GGML_LOG_WARN("%s: AR_L2PF enabled: extra AR CTAs pre-warm next MUL_MAT weights (budget dev0=%zu KiB, dev1=%zu KiB; GGML_CUDA_AR_L2PF=0 disables)\n",
                      __func__, p->l2pf_budget_bytes[0] >> 10, p->l2pf_budget_bytes[1] >> 10);
    }

    if (p->lockstep) {
        static std::atomic<int> logged_lockstep{-1};
        if (ggml_log_once(logged_lockstep)) {
            GGML_LOG_WARN("%s: AR_LOCKSTEP engaged: slots %d, blocks 1 (auto up to %d)\n",
                          __func__, p->pool_size, GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS);
        }
    }

    if (p->use_q8) {
        const size_t eff_thresh = p->q8_threshold > 0 ? p->q8_threshold : p->copy_threshold;
        GGML_LOG_WARN("%s: TSPLIT_WIRE_Q8=ON (GGML_CUDA_AR_Q8=1, %s=%zu B, 1.88x compressed Q8_0 SoA wire vs BF16; GGML_CUDA_AR_Q8=0 disables; rot32=%d via GGML_CUDA_AR_Q8_ROT)\n",
                      __func__, p->q8_threshold > 0 ? "input_threshold" : "wire_copy_threshold", eff_thresh,
                      ggml_cuda_ar_q8_rot_enabled() ? 1 : 0);
    }

    // Allocate compact 1.33x 3xBF16+16b-tag one-way push 3-slot rings when GGML_CUDA_AR_TAG3=1.
    // Uses private P2P VRAM when P2P_AR=ON, otherwise mapped pinned host RAM.
    if (p->tag3) {
        const size_t ar_stage_total = static_cast<size_t>(GGML_CUDA_AR_TAG3_POOL_SIZE) * GGML_CUDA_AR_TAG3_SLOT_BYTES;
        const size_t ar_cnt_bytes   = static_cast<size_t>(GGML_CUDA_AR_TAG3_POOL_SIZE) * GGML_CUDA_AR_TAG3_BLOCKS * sizeof(uint32_t);
        bool tag3_ar_ok = true;
        for (size_t i = 0; i < n_devices && tag3_ar_ok; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (cudaMalloc(reinterpret_cast<void **>(&p->tag3_ar_counter[i]), ar_cnt_bytes) != cudaSuccess ||
                    cudaMemset(p->tag3_ar_counter[i], 0, ar_cnt_bytes) != cudaSuccess) {
                tag3_ar_ok = false;
                break;
            }
            if (p->p2p.enabled) {
                if (cudaMalloc(reinterpret_cast<void **>(&p->tag3_ar_dev[i]), ar_stage_total) != cudaSuccess ||
                        cudaMemset(p->tag3_ar_dev[i], 0, ar_stage_total) != cudaSuccess) {
                    tag3_ar_ok = false;
                    break;
                }
            } else {
                if (p->tag3_ar_host[i].alloc(ar_stage_total) != cudaSuccess) {
                    tag3_ar_ok = false;
                    break;
                }
                memset(p->tag3_ar_host[i].host, 0, ar_stage_total);
            }
            if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
                tag3_ar_ok = false;
                break;
            }
        }
        if (tag3_ar_ok) {
            p->tag3_ar_ready = true;
            GGML_LOG_WARN("%s: AR_TAG3=ON (1.33x 3xBF16+16b-tag one-way push, %s ring, %zu KiB/GPU; GGML_CUDA_AR_TAG3=0 disables)\n",
                          __func__, p->p2p.enabled ? "P2P VRAM" : "mapped host", ar_stage_total >> 10);
        } else {
            for (size_t i = 0; i < n_devices; ++i) {
                ggml_cuda_set_device(p->devices[i]);
                if (p->tag3_ar_counter[i]) { (void) cudaFree(p->tag3_ar_counter[i]); p->tag3_ar_counter[i] = nullptr; }
                if (p->tag3_ar_dev[i])     { (void) cudaFree(p->tag3_ar_dev[i]);     p->tag3_ar_dev[i]     = nullptr; }
                p->tag3_ar_host[i].free();
            }
            p->tag3 = false;
            GGML_LOG_WARN("%s: AR_TAG3 ring alloc failed; disabling GGML_CUDA_AR_TAG3\n", __func__);
        }
    }

    if (p->tag3 && p->fuse_norm) {
        const size_t fn_stage_total = static_cast<size_t>(GGML_CUDA_AR_TAG3_POOL_SIZE) * GGML_CUDA_AR_TAG3_FN_SLOT_BYTES;
        const size_t fn_cnt_bytes   = static_cast<size_t>(GGML_CUDA_AR_TAG3_POOL_SIZE) * GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS * sizeof(uint32_t);
        bool tag3_fn_ok = true;
        for (size_t i = 0; i < n_devices && tag3_fn_ok; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (cudaMalloc(reinterpret_cast<void **>(&p->tag3_fn_counter[i]), fn_cnt_bytes) != cudaSuccess ||
                    cudaMemset(p->tag3_fn_counter[i], 0, fn_cnt_bytes) != cudaSuccess) {
                tag3_fn_ok = false;
                break;
            }
            if (p->p2p.enabled) {
                if (cudaMalloc(reinterpret_cast<void **>(&p->tag3_fn_dev[i]), fn_stage_total) != cudaSuccess ||
                        cudaMemset(p->tag3_fn_dev[i], 0, fn_stage_total) != cudaSuccess) {
                    tag3_fn_ok = false;
                    break;
                }
            } else {
                if (p->tag3_fn_host[i].alloc(fn_stage_total) != cudaSuccess) {
                    tag3_fn_ok = false;
                    break;
                }
                memset(p->tag3_fn_host[i].host, 0, fn_stage_total);
            }
            if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
                tag3_fn_ok = false;
                break;
            }
        }
        if (tag3_fn_ok) {
            p->tag3_fn_ready = true;
            GGML_LOG_WARN("%s: AR_FUSE_NORM=ON (BF16 tag3 1-way AR+ADD+RMSNorm*gamma, %s ring, %zu KiB/GPU; GGML_CUDA_AR_FUSE_NORM=0 / GGML_CUDA_AR_FUSE_SANDWICH=0 disables; default on for 1-slot Qwen 3.5 and for Gemma 4 on -sm tensor)\n",
                          __func__, p->p2p.enabled ? "P2P VRAM" : "mapped host", fn_stage_total >> 10);
        } else {
            for (size_t i = 0; i < n_devices; ++i) {
                ggml_cuda_set_device(p->devices[i]);
                if (p->tag3_fn_counter[i]) { (void) cudaFree(p->tag3_fn_counter[i]); p->tag3_fn_counter[i] = nullptr; }
                if (p->tag3_fn_dev[i])     { (void) cudaFree(p->tag3_fn_dev[i]);     p->tag3_fn_dev[i]     = nullptr; }
                p->tag3_fn_host[i].free();
            }
            GGML_LOG_WARN("%s: AR_FUSE_NORM tag3 ring alloc failed; falling back to untagged ring\n", __func__);
        }
    }

    // Allocate isolated 3-slot mapped-pinned-host device-counter ring for untagged
    // standalone fuse_norm when host-staged fuse_norm can be dispatched (non-P2P, or P2P=3 sized mode
    // where decode reductions < p2p_min_bytes run over host RAM).
    const bool need_fn_host_ring = p->fuse_norm && !p->lockstep &&
        ((!p->tag3_fn_ready && !p->p2p.enabled) || (p->p2p.enabled && p->p2p_mode == 3));
    if (need_fn_host_ring) {
        const size_t fn_arrival_bytes =
            static_cast<size_t>(GGML_CUDA_AR_LOCKSTEP_POOL_SIZE) * n_devices *
            GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
        const size_t fn_counter_bytes =
            static_cast<size_t>(GGML_CUDA_AR_LOCKSTEP_POOL_SIZE) * GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS * sizeof(uint32_t);
        const size_t fn_host_total = static_cast<size_t>(GGML_CUDA_AR_LOCKSTEP_POOL_SIZE) * p->buf_bytes;
        bool fn_ok = (p->fn_arrival.alloc(fn_arrival_bytes) == cudaSuccess);
        if (fn_ok) {
            ggml_cuda_set_device(p->devices[0]);
            fn_ok = (cudaMemset(p->fn_arrival.dev, 0, fn_arrival_bytes) == cudaSuccess &&
                     cudaStreamSynchronize(nullptr) == cudaSuccess);
        }
        for (size_t i = 0; i < n_devices && fn_ok; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (p->fn_host_buf[i].alloc(fn_host_total) != cudaSuccess ||
                    cudaMalloc(reinterpret_cast<void **>(&p->fn_dev_counter[i]), fn_counter_bytes) != cudaSuccess ||
                    cudaMemset(p->fn_dev_counter[i], 0, fn_counter_bytes) != cudaSuccess ||
                    cudaStreamSynchronize(nullptr) != cudaSuccess) {
                fn_ok = false;
            }
        }
        if (fn_ok) {
            p->fn_ring_ready = true;
            GGML_LOG_WARN("%s: AR_FUSE_NORM=ON (BF16 device-counter AR+ADD+RMSNorm*gamma, mapped host ring; GGML_CUDA_AR_FUSE_NORM=0 / GGML_CUDA_AR_FUSE_SANDWICH=0 disables; default on for 1-slot Qwen 3.5 and for Gemma 4 on -sm tensor)\n",
                          __func__);
        } else {
            for (size_t i = 0; i < n_devices; ++i) {
                p->fn_host_buf[i].free();
                if (p->fn_dev_counter[i]) {
                    ggml_cuda_set_device(p->devices[i]);
                    (void) cudaFree(p->fn_dev_counter[i]);
                    p->fn_dev_counter[i] = nullptr;
                }
            }
            p->fn_arrival.free();
            p->fuse_norm = false;
            GGML_LOG_WARN("%s: AR_FUSE_NORM ring alloc failed; disabling\n", __func__);
        }
    } else if (p->fuse_norm && !p->tag3_fn_ready) {
        GGML_LOG_WARN("%s: AR_FUSE_NORM=ON (BF16 device-counter AR+ADD+RMSNorm*gamma, %s ring; GGML_CUDA_AR_FUSE_NORM=0 / GGML_CUDA_AR_FUSE_SANDWICH=0 disables; default on for 1-slot Qwen 3.5 and for Gemma 4 on -sm tensor)\n",
                      __func__, p->p2p.enabled ? "P2P" : "AR_LOCKSTEP");
    }

    {
        static std::atomic<int> logged_init{-1};
        if (ggml_log_once(logged_init)) {
            GGML_LOG_WARN("%s: initialized AllReduce pipeline: %zu GPUs, "
                          "%zu KB chunked kernel staging + %zu MB copy-engine staging per GPU, "
                          "copy_threshold=%zu KB, bf16_threshold=%zu B, lockstep=%d, p2p=%d, mapped=%d, q8_wire=%d\n",
                          __func__, n_devices,
                          need_host_buf ? (p->buf_bytes >> 10) : (size_t) 0,
                          p->copy_bytes >> 20,
                          p->copy_threshold >> 10, p->bf16_threshold, p->lockstep ? 1 : 0,
                          p->p2p.enabled ? 1 : 0, p->mapped.enabled ? 1 : 0, p->use_q8 ? 1 : 0);
        }
    }
    if (p->p2p.enabled && !duplex_explicit) {
        p->duplex = false; // default: P2P hosts keep the single-stream wire for their small host-staged reductions
    }
    if (p->duplex) {
        GGML_LOG_INFO("%s: duplex wire on (GGML_CUDA_AR_DUPLEX=0 disables): copy-engine H2D on its own stream\n", __func__);
    }
    if (p->fuse_add) {
        GGML_LOG_INFO("%s: fused residual add epilogue on (GGML_CUDA_AR_FUSE_ADD)\n", __func__);
    }

    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }
    const ggml_cuda_device_guard dev_guard(/*best_effort=*/ true);
    if (p->n_p2p_graphs > 0) {
        g_ggml_cuda_ar_p2p_graphs.fetch_sub(p->n_p2p_graphs);
        p->n_p2p_graphs = 0;
    }

    // Drain all in-flight kernels before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->lockstep || p->async_slot_wait || p->p2p.enabled || p->mapped.enabled || p->tag3 || p->fuse_norm) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaDeviceSynchronize());
        } else if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        }
        if (p->streams_h2d[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams_h2d[i]));
        }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        p->host_buf[i].free();
        p->host_tag[i].free();
        p->host_large[i].free();
        p->fn_host_buf[i].free();
        p->tag3_ar_host[i].free();
        p->tag3_fn_host[i].free();
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_tmp[i]));
        }
        if (p->dev_counter[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_counter[i]));
        }
        if (p->fn_dev_counter[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->fn_dev_counter[i]));
        }
        if (p->tag3_ar_dev[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->tag3_ar_dev[i]));
        }
        if (p->tag3_ar_counter[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->tag3_ar_counter[i]));
        }
        if (p->tag3_fn_dev[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->tag3_fn_dev[i]));
        }
        if (p->tag3_fn_counter[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->tag3_fn_counter[i]));
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < p->pool_size; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
        if (p->streams_h2d[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams_h2d[i]));
        }
    }
    ggml_cuda_ar_p2p_free(&p->p2p);
    p->fn_arrival.free();
    ggml_cuda_ar_mapped_free(&p->mapped);
    p->arrival.free();
    if (const uint32_t err = ggml_cuda_ar_pipeline_error(p); err != 0) {
        GGML_LOG_ERROR("%s: AllReduce pipeline freed with a peer-wait timeout recorded (err=0x%x)\n", __func__, err);
    }
    p->err.free();
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes,
        const T_dst * const     res_buf[GGML_CUDA_MAX_DEVICES] = nullptr,
        T_dst * const           out_buf[GGML_CUDA_MAX_DEVICES] = nullptr,
        ggml_type               q8_dst_type = GGML_TYPE_COUNT) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= ggml_cuda_ar_effective_copy_bytes(p));
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    const bool   peer_copy   = ggml_cuda_ar_peer_copy_allowed(p);
    const auto   slot_info   = ggml_cuda_ar_acquire_slot(p, /*force_async_wait=*/ peer_copy);
    const int    slot        = slot_info.slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    if (slot_info.async_wait && slot_info.pool_lapped) {
        ggml_cuda_ar_wait_slot_async(p, p->streams, slot);
    }

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    if (peer_copy) {
        // Direct GPU-to-GPU copy engine via cudaMemcpyPeerAsync using cudaMalloc send buffers
        // (dev_send[i], guaranteed VMM-independent peer access even without GGML_CUDA_P2P=1).
        // Uses async event-wait slot reuse (zero host cudaEventSynchronize stalls) and, for
        // non-Q8 flat element buffers >= 2 MiB, pipelines chunked P2P copies with add kernels.
        void * p2p_send_ptrs[2] = { p->p2p.dev_send[0], p->p2p.dev_send[1] };
        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);
            if (slot_info.pool_lapped) {
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[peer][slot].ker));
            }
            if constexpr (std::is_same_v<T_src, uint8_t>) {
                if (reinterpret_cast<const void *>(src_buf[i]) != p2p_send_ptrs[i]) {
                    CUDA_CHECK(cudaMemcpyAsync(p2p_send_ptrs[i], src_buf[i], nbytes,
                                               cudaMemcpyDeviceToDevice, cuda_ctx[i]->stream()));
                }
            } else {
                if (!compute[i]) {
                    CUDA_CHECK(cudaMemsetAsync(p2p_send_ptrs[i], 0, nbytes, cuda_ctx[i]->stream()));
                    // Native P2P add accumulates dst_buf[i] += dev_tmp[i]; zero inactive dst_buf too.
                    if constexpr (std::is_same_v<T_src, T_dst>) {
                        CUDA_CHECK(cudaMemsetAsync(dst_buf[i], 0, (size_t) ne * sizeof(T_dst), cuda_ctx[i]->stream()));
                    }
                } else if (reinterpret_cast<const void *>(src_buf[i]) != p2p_send_ptrs[i]) {
                    CUDA_CHECK(cudaMemcpyAsync(p2p_send_ptrs[i], src_buf[i], nbytes,
                                               cudaMemcpyDeviceToDevice, cuda_ctx[i]->stream()));
                }
            }
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].app, cuda_ctx[i]->stream()));
        }

        // Choose chunked copy+add overlap for flat element arrays >= 2 MiB (Q8 SoA has scales at end).
        const bool p2p_pipe = !std::is_same_v<T_src, uint8_t> && p->p2p_pipe && nbytes >= (2u * 1024u * 1024u);
        size_t p2p_chunk_elems = static_cast<size_t>(ne);
        size_t p2p_n_chunks    = 1;
        if (p2p_pipe) {
            size_t target_bytes = p->copy_chunk_bytes > 0
                ? p->copy_chunk_bytes
                : std::max<size_t>(1024u * 1024u, (nbytes + 3u) / 4u);
            target_bytes = (target_bytes + 4095u) & ~size_t(4095u);
            p2p_chunk_elems = std::max<size_t>(1, target_bytes / sizeof(T_src));
            p2p_n_chunks    = ((size_t) ne + p2p_chunk_elems - 1u) / p2p_chunk_elems;
            if (p2p_n_chunks > (size_t) GGML_CUDA_AR_COPY_MAX_CHUNKS) {
                p2p_chunk_elems = ((size_t) ne + (size_t) GGML_CUDA_AR_COPY_MAX_CHUNKS - 1u) /
                                  (size_t) GGML_CUDA_AR_COPY_MAX_CHUNKS;
                p2p_n_chunks    = ((size_t) ne + p2p_chunk_elems - 1u) / p2p_chunk_elems;
            }
        }

        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[i][slot].app));
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].app));
            if (p->dev_tmp_kernel_done_valid) {
                CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
            }
            if (p2p_pipe && p2p_n_chunks > 1) {
                for (size_t c = 0; c < p2p_n_chunks; ++c) {
                    const size_t elem_off   = c * p2p_chunk_elems;
                    const size_t chunk_ne   = std::min(p2p_chunk_elems, (size_t) ne - elem_off);
                    const size_t byte_off   = elem_off * sizeof(T_src);
                    const size_t this_bytes = chunk_ne * sizeof(T_src);
                    CUDA_CHECK(cudaMemcpyPeerAsync(
                        p->dev_tmp[i] + byte_off, p->devices[i],
                        static_cast<const char *>(p2p_send_ptrs[peer]) + byte_off, p->devices[peer],
                        this_bytes, p->streams[i]));
                    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
                }
            } else {
                const size_t single_chunk = p->copy_chunk_bytes > 0
                    ? p->copy_chunk_bytes
                    : std::max<size_t>(nbytes, chunk_bytes);
                ggml_cuda_ar_p2p_copy_peer_chunks(
                    p->devices[i], p->dev_tmp[i],
                    p->devices[peer], p2p_send_ptrs[peer],
                    nbytes, single_chunk, p->streams[i]);
            }
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        }

        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            if constexpr (std::is_same_v<T_src, uint8_t>) {
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[peer][slot].h2d));
                ggml_cuda_ar_q8_add_launch(
                    q8_dst_type, dst_buf[i], p2p_send_ptrs[i], p->dev_tmp[i],
                    static_cast<size_t>(ne), cuda_ctx[i]->stream());
            } else if (p2p_pipe && p2p_n_chunks > 1) {
                for (size_t c = 0; c < p2p_n_chunks; ++c) {
                    const size_t elem_off = c * p2p_chunk_elems;
                    const size_t chunk_ne = std::min(p2p_chunk_elems, (size_t) ne - elem_off);
                    CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].cpy[c]));
                    bool launched_fused = false;
                    if constexpr (std::is_same_v<T_dst, float> && std::is_same_v<T_src, float>) {
                        if (res_buf != nullptr) {
                            ggml_cuda_ar_launch_add_fuse(
                                out_buf[i] + elem_off, dst_buf[i] + elem_off,
                                reinterpret_cast<const float *>(p->dev_tmp[i]) + elem_off,
                                res_buf[i] + elem_off, (int) chunk_ne,
                                ggml_cuda_info().devices[p->devices[i]].nsm,
                                cuda_ctx[i]->stream());
                            launched_fused = true;
                        }
                    } else {
                        GGML_UNUSED(res_buf);
                        GGML_UNUSED(out_buf);
                    }
                    if (!launched_fused) {
                        const int block_size = 256;
                        int n_blocks = (int) ((chunk_ne + block_size - 1) / block_size);
                        if (n_blocks > 1024) {
                            n_blocks = 1024;
                        }
                        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
                            dst_buf[i] + elem_off,
                            reinterpret_cast<const T_src *>(p->dev_tmp[i]) + elem_off,
                            (int) chunk_ne);
                    }
                    CUDA_CHECK(cudaGetLastError());
                }
                // Wait for peer to finish reading dev_send[i] before compute stream moves on.
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[peer][slot].h2d));
            } else {
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[peer][slot].h2d));
                bool launched_fused = false;
                if constexpr (std::is_same_v<T_dst, float> && std::is_same_v<T_src, float>) {
                    if (res_buf != nullptr) {
                        ggml_cuda_ar_launch_add_fuse(
                            out_buf[i], dst_buf[i],
                            reinterpret_cast<const float *>(p->dev_tmp[i]),
                            res_buf[i], (int) ne,
                            ggml_cuda_info().devices[p->devices[i]].nsm,
                            cuda_ctx[i]->stream());
                        launched_fused = true;
                    }
                } else {
                    GGML_UNUSED(res_buf);
                    GGML_UNUSED(out_buf);
                }
                if (!launched_fused) {
                    const int block_size = 256;
                    int n_blocks = (int) ((ne + block_size - 1) / block_size);
                    if (n_blocks > 1024) {
                        n_blocks = 1024;
                    }
                    ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
                        dst_buf[i],
                        reinterpret_cast<const T_src *>(p->dev_tmp[i]),
                        (int) ne);
                }
                CUDA_CHECK(cudaGetLastError());
            }

            CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
        }
        p->dev_tmp_kernel_done_valid = true;
        return true;
    }

    // Host-staged Copy-Engine fallback (no P2P): D2H -> host_large -> H2D -> add.
    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        const cudaStream_t h2d_stream = p->duplex ? p->streams_h2d[i] : p->streams[i];

        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(h2d_stream, p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(h2d_stream, p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, h2d_stream));
        }

        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], h2d_stream));

        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, h2d_stream));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));
        if (p->duplex) {
            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].cpy[copy_chunks - 1]));
        }

        if constexpr (std::is_same_v<T_src, uint8_t>) {
            ggml_cuda_ar_q8_add_launch(
                q8_dst_type, dst_buf[i], src_buf[i], p->dev_tmp[i],
                static_cast<size_t>(ne), cuda_ctx[i]->stream());
        } else {
            bool launched_fused = false;
            if constexpr (std::is_same_v<T_dst, float> && std::is_same_v<T_src, float>) {
                if (res_buf != nullptr) {
                    ggml_cuda_ar_launch_add_fuse(
                        out_buf[i],
                        dst_buf[i],
                        reinterpret_cast<const float *>(p->dev_tmp[i]),
                        res_buf[i],
                        (int) ne,
                        ggml_cuda_info().devices[p->devices[i]].nsm,
                        cuda_ctx[i]->stream());
                    launched_fused = true;
                }
            } else {
                GGML_UNUSED(res_buf);
                GGML_UNUSED(out_buf);
            }
            if (!launched_fused) {
                const int block_size = 256;
                int n_blocks = (int) ((ne + block_size - 1) / block_size);
                if (n_blocks > 1024) {
                    n_blocks = 1024;
                }
                ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
                    dst_buf[i],
                    reinterpret_cast<const T_src *>(p->dev_tmp[i]),
                    (int) ne);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

template <typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_q8_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor          ** tensors,
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const size_t max_elems = ggml_cuda_ar_q8_max_elems(ggml_cuda_ar_effective_copy_bytes(p));
    GGML_ASSERT(max_elems > 0);
    const ggml_type input_type = tensors[0]->type;

    const int64_t alloc_elems = std::min<int64_t>(ne, static_cast<int64_t>(max_elems));
    const size_t  alloc_bytes = ggml_cuda_ar_q8_wire_bytes(static_cast<size_t>(alloc_elems));

    ggml_cuda_pool_alloc<uint8_t> q8_src[GGML_CUDA_MAX_DEVICES];
    uint8_t * src_ptrs[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < p->n_devices; ++i) {
        if (ggml_cuda_ar_peer_copy_allowed(p)) {
            src_ptrs[i] = p->p2p.dev_send[i];
        } else {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            q8_src[i].pool = &cuda_ctx->pool();
            q8_src[i].alloc(alloc_bytes);
            src_ptrs[i] = q8_src[i].get();
        }
    }

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += static_cast<int64_t>(max_elems)) {
        const int64_t outer_ne    = std::min<int64_t>(static_cast<int64_t>(max_elems), ne - outer_start);
        const size_t  wire_nbytes = ggml_cuda_ar_q8_wire_bytes(static_cast<size_t>(outer_ne));

        T_dst * dst_ptrs[GGML_CUDA_MAX_DEVICES]      = {};
        bool    inner_compute[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            ggml_cuda_set_device(p->devices[i]);
            dst_ptrs[i] = static_cast<T_dst *>(tensors[i]->data) + outer_start;
            if (compute[i]) {
                ggml_cuda_ar_q8_quantize_launch(
                    input_type, dst_ptrs[i], src_ptrs[i],
                    static_cast<size_t>(outer_ne), cuda_ctx->stream());
            } else {
                CUDA_CHECK(cudaMemsetAsync(src_ptrs[i], 0, wire_nbytes, cuda_ctx->stream()));
            }
            inner_compute[i] = true;
        }
        ok = ggml_cuda_ar_allreduce_copy_impl<uint8_t, T_dst>(
            p, backends, src_ptrs, dst_ptrs, inner_compute, outer_ne, wire_nbytes,
            nullptr, nullptr, input_type);
    }
    return ok;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        const T_dst * const     res_buf[GGML_CUDA_MAX_DEVICES] = nullptr,
        T_dst * const           out_buf[GGML_CUDA_MAX_DEVICES] = nullptr) {
    const int64_t outer_max_elems = (int64_t) (ggml_cuda_ar_effective_copy_bytes(p) / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src       * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst       * dst[GGML_CUDA_MAX_DEVICES] = {};
        const T_dst * res[GGML_CUDA_MAX_DEVICES] = {};
        T_dst       * out[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
            if (res_buf != nullptr) {
                res[i] = res_buf[i] + outer_start;
                out[i] = out_buf[i] + outer_start;
            }
        }
        ok = ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(
            p, backends, src, dst, compute, outer_ne, outer_nbytes,
            res_buf != nullptr ? res : nullptr,
            out_buf != nullptr ? out : nullptr);
    }
    return ok;
}

static void ggml_cuda_ar_abort_on_timeout(const ggml_cuda_ar_pipeline * p) {
    if (p->timeout_ns) {
        if (const uint32_t err = ggml_cuda_ar_pipeline_error(p); err != 0) {
            GGML_ABORT("AllReduce peer wait timed out (GGML_CUDA_AR_TIMEOUT_MS=%llu, err=0x%x: "
                       "bits 0-7 chunked rank, 8-15 lockstep rank, 16-23 mapped rank): the other GPU never arrived "
                       "(peer stalled or out of step; host-side waits are not bounded)",
                       (unsigned long long) (p->timeout_ns / 1000000ull), err);
        }
    }
}

// Eager-only epoch reset for a tag3 slot before its 16-bit sequence tag (1..65535)
// can wrap back to 1. Synchronizes both compute streams, zeroes the slot's staging
// buffers and per-(slot, block/row) device counters on both GPUs, and syncs again
// before returning so no stale tag from a prior epoch can ever match if count grows.
static void ggml_cuda_ar_tag3_reset_slot(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        bool                    is_fn,
        int                     slot) {
    ggml_cuda_ar_abort_on_timeout(p);
    const int prev_dev = ggml_cuda_get_device();

    for (int i = 0; i < p->n_devices; ++i) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    }
    ggml_cuda_ar_abort_on_timeout(p);

    if (is_fn) {
        const size_t slot_bytes = GGML_CUDA_AR_TAG3_FN_SLOT_BYTES;
        const size_t cnt_bytes  = static_cast<size_t>(GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS) * sizeof(uint32_t);
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaMemset(
                p->tag3_fn_counter[i] + static_cast<size_t>(slot) * GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS,
                0, cnt_bytes));
            if (p->p2p.enabled) {
                CUDA_CHECK(cudaMemset(p->tag3_fn_dev[i] + static_cast<size_t>(slot) * slot_bytes, 0, slot_bytes));
            } else {
                memset(p->tag3_fn_host[i].host + static_cast<size_t>(slot) * slot_bytes, 0, slot_bytes);
            }
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        }
        p->tag3_fn_epoch_uses[slot] = 0;
    } else {
        const size_t slot_bytes = GGML_CUDA_AR_TAG3_SLOT_BYTES;
        const size_t cnt_bytes  = static_cast<size_t>(GGML_CUDA_AR_TAG3_BLOCKS) * sizeof(uint32_t);
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaMemset(
                p->tag3_ar_counter[i] + static_cast<size_t>(slot) * GGML_CUDA_AR_TAG3_BLOCKS,
                0, cnt_bytes));
            if (p->p2p.enabled) {
                CUDA_CHECK(cudaMemset(p->tag3_ar_dev[i] + static_cast<size_t>(slot) * slot_bytes, 0, slot_bytes));
            } else {
                memset(p->tag3_ar_host[i].host + static_cast<size_t>(slot) * slot_bytes, 0, slot_bytes);
            }
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
        }
        p->tag3_ar_epoch_uses[slot] = 0;
    }

    if (prev_dev >= 0) {
        ggml_cuda_set_device(prev_dev);
    }
    g_ar_tag3_epoch_resets.fetch_add(1, std::memory_order_relaxed);
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    return ggml_cuda_ar_allreduce_l2pf(p, backends, tensors, nullptr);
}

bool ggml_cuda_ar_allreduce_l2pf(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        ggml_tensor           ** next_mm) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n == 2);

    // A peer-wait timeout seen by an earlier AR leaves the two cards out of
    // step; stop here with a named error instead of reducing on stale data.
    // The read does not sync, so it fires at the first AR issued after the
    // error became visible (usually the next token).
    ggml_cuda_ar_abort_on_timeout(p);

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t   input_nbytes = ggml_nbytes(tensors[0]);
    // the process-wide kill is read ONCE per call here, so one call never mixes P2P and host-staged decisions
    p->p2p_call = (p->p2p_min_bytes == 0 || input_nbytes >= p->p2p_min_bytes) && !ggml_cuda_p2p_killed();
    if (ggml_cuda_ar_p2p_active(p)) { p->n_p2p_calls++; } else { p->n_host_calls++; }

    // Detect active CUDA graph capture up-front without paying per-call cudaStreamIsCapturing()
    // driver mutex stalls on eager decode calls (ggml_cuda_ar_fast_capturing checks lockstep/WG
    // flags in O(1) and only queries the driver for raw mapped-mode capture of large/Q8 payloads).
    const bool need_raw_cap  = p->mapped.enabled &&
                               ((p->copy_threshold > 0 && input_nbytes >= p->copy_threshold) ||
                                ggml_cuda_ar_q8_size_selected(p, input_nbytes, static_cast<size_t>(ne)));
    const bool any_capturing = ggml_cuda_ar_fast_capturing(p, backends, need_raw_cap);

    const bool use_q8 =
        !(any_capturing && p->mapped.enabled && !p->p2p.enabled) &&
        ggml_cuda_ar_q8_size_selected(p, input_nbytes, static_cast<size_t>(ne));

    // BF16 round-trip: F32 inputs >= bf16_threshold are converted to BF16 for
    // the reduction (chunked or copy-engine), halving on-wire bytes. Skipped
    // when compressed Q8 wire is selected so tensors quantize once cleanly.
    const bool use_bf16 =
        !use_q8 &&
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;

    const ggml_type kernel_type = use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= (use_q8 ? GGML_CUDA_AR_Q8_BLOCK_BYTES : type_size));
    const size_t    nbytes      = use_q8 ? ggml_cuda_ar_q8_wire_bytes(static_cast<size_t>(ne)) : (size_t) ne * type_size;

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    if (use_q8 && !p->q8_logged) {
        p->q8_logged = true;
        GGML_LOG_WARN("%s: TSPLIT_WIRE_Q8 engaged (ne=%lld, wire=%zu B vs %zu B input, p2p=%d)\n",
                      __func__, (long long) ne, nbytes, input_nbytes, ggml_cuda_ar_p2p_active(p) ? 1 : 0);
    }

    // Decide between copy-engine and chunked kernel paths based on the working
    // type's actual byte count.  No upper bound: copy_outer slices reductions
    // larger than copy_bytes into copy_bytes-sized pieces.
    const bool use_copy_engine =
        !any_capturing &&
        p->copy_threshold > 0 &&
        nbytes >= p->copy_threshold;

    // BF16 inactive-shard zeroing: when use_bf16 is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    // Pre-convert F32 -> BF16 into bf16_tmp ONLY for the host-staged copy_engine + use_bf16
    // path; P2P copy_engine writes each outer slice directly into p->p2p.dev_send[i] (zero
    // pool allocation and zero redundant D2D copy for any tensor size).
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};
    const bool p2p_direct_bf16 = use_copy_engine && use_bf16 && ggml_cuda_ar_peer_copy_allowed(p);

    if (use_copy_engine && use_bf16 && !p2p_direct_bf16) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            bf16_tmp[i].pool = &cuda_ctx->pool();
            bf16_tmp[i].alloc(ne);
            nv_bfloat16 * dst_bf16 = bf16_tmp[i].get();
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_bf16(tensors[i]->data, dst_bf16, ne, cuda_ctx->stream());
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemsetAsync(dst_bf16, 0, nbytes, cuda_ctx->stream()));
            }
            copy_src_ptr[i] = dst_bf16;
        }
    }

    bool ok = true;
    if (use_copy_engine && use_q8) {
        switch (input_type) {
            case GGML_TYPE_F32:  ok = ggml_cuda_ar_allreduce_copy_q8_outer<float>(p, backends, tensors, compute_flag, ne); break;
            case GGML_TYPE_F16:  ok = ggml_cuda_ar_allreduce_copy_q8_outer<half>(p, backends, tensors, compute_flag, ne); break;
            case GGML_TYPE_BF16: ok = ggml_cuda_ar_allreduce_copy_q8_outer<nv_bfloat16>(p, backends, tensors, compute_flag, ne); break;
            default: GGML_ASSERT(false);
        }
    } else if (p2p_direct_bf16) {
        GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        const int64_t outer_max_elems = (int64_t) (p->p2p.copy_bytes / sizeof(nv_bfloat16));
        GGML_ASSERT(outer_max_elems > 0);
        bool all_true[GGML_CUDA_MAX_DEVICES] = {};
        nv_bfloat16 * send_ptrs[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < n; ++i) {
            all_true[i]  = true;
            send_ptrs[i] = reinterpret_cast<nv_bfloat16 *>(p->p2p.dev_send[i]);
        }
        for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
            const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
            const size_t  outer_nbytes = (size_t) outer_ne * sizeof(nv_bfloat16);
            float * dst_ptrs[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                dst_ptrs[i] = static_cast<float *>(tensors[i]->data) + outer_start;
                if (compute_flag[i]) {
                    to_bf16(dst_ptrs[i], send_ptrs[i], outer_ne, cuda_ctx->stream());
                    CUDA_CHECK(cudaGetLastError());
                } else {
                    CUDA_CHECK(cudaMemsetAsync(send_ptrs[i], 0, outer_nbytes, cuda_ctx->stream()));
                }
            }
            ok = ggml_cuda_ar_allreduce_copy_impl<nv_bfloat16, float>(
                p, backends, send_ptrs, dst_ptrs, all_true, outer_ne, outer_nbytes);
        }
    } else if (use_copy_engine) {
        // After up-front BF16 conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_bf16 ? true : compute_flag[i];
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_bf16
        // is on, the wire type is BF16 (src = bf16_tmp) and the accumulator
        // is F32 (dst = tensors[i]->data); the combined add kernel rounds dst
        // through BF16 for bit-equivalence and writes F32 directly, so no
        // post-conversion is needed.  Otherwise src == dst (same native type).
        if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                p, backends, src, dst, inner_compute, ne);
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // host_buf carries T_wire-typed data; max_chunk_elems is the count that
        // fits in one host_buf at the wire size.
        // Tagged words (stock path, BF16 wire): 8 bytes per 2 values = 4 bytes per value on the wire;
        // keep chunks a multiple of 4 values so each float4 / 16-byte word pair stays aligned.
        // The kernel moves values as float4: needs 16-byte aligned data on both cards (the backend entry point
        // already requires it; a direct caller with unaligned data keeps the stock kernel).
        const bool   use_tag3        = !use_q8 && p->tag3 && p->tag3_ar_ready && use_bf16 &&
                                       input_type == GGML_TYPE_F32 && !p->tagged && !p->mapped.enabled &&
                                       (!p->p2p.enabled || ggml_cuda_ar_p2p_active(p)); // P2P staging only while P2P is allowed for this call
        const bool   use_tagged      = !use_q8 && !use_tag3 && !ggml_cuda_ar_p2p_active(p) && !p->mapped.enabled && p->tagged && use_bf16 && !p->lockstep &&
                                       ((uintptr_t) tensors[0]->data & 0xF) == 0 && ((uintptr_t) tensors[1]->data & 0xF) == 0;
        const size_t max_chunk_elems = use_q8 ? ggml_cuda_ar_q8_max_elems(p->buf_bytes)
                                              : (use_tag3 ? GGML_CUDA_AR_TAG3_MAX_CHUNK_ELEMS
                                                          : (use_tagged ? (p->buf_bytes / 4) & ~(size_t) 3 : p->buf_bytes / type_size));
        const size_t input_type_size = ggml_type_size(input_type);

        // Plan optional layout-matched L2 weight prefetch once per AR call (default off).
        ggml_cuda_ar_l2pf_desc pf_desc[GGML_CUDA_MAX_DEVICES];
        bool                   pf_ready[GGML_CUDA_MAX_DEVICES] = {};
        if (p->l2pf && next_mm != nullptr && !use_q8 && !use_tagged) {
            for (int i = 0; i < n; ++i) {
                pf_ready[i] = ggml_cuda_ar_l2pf_plan(
                    p->devices[i], backends[i], next_mm[i], p->l2pf_budget_bytes[i], &pf_desc[i]);
            }
        }

        // Chunked kernel path runs entirely on the caller's compute stream:
        // since AR is a barrier here, same-stream ordering subsumes any
        // cross-stream event handshake that the copy-engine path needs, and
        // skips the cross-stream scheduling overhead that was hurting the
        // small-tensor (tg) latency on the AR-stream variant.  Only ev.ker is
        // still recorded at end-of-AR for acquire_slot's pool-wraparound check.
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes  = chunk_elems * input_type_size;
            const bool   is_last_chunk    = remaining_elems <= max_chunk_elems;

            if (use_tag3) {
                // Compact 1.33x 3xBF16+16b-tag one-way push (host mapped RAM or direct P2P VRAM).
                const bool capturing = ggml_cuda_ar_fast_capturing(p, backends, /*need_raw_check=*/ false);
                const int  slot      = ggml_cuda_ar_ring3_next_slot(p, p->tag3_ar_last_slot, capturing);
                if (!capturing) {
                    if (p->tag3_ar_epoch_uses[slot] >= GGML_CUDA_AR_TAG3_EPOCH_LIMIT) {
                        ggml_cuda_ar_tag3_reset_slot(p, backends, /*is_fn=*/ false, slot);
                    }
                    p->tag3_ar_epoch_uses[slot]++;
                }
                for (int i = 0; i < n; ++i) {
                    const int peer = 1 - i;
                    ggml_cuda_set_device(p->devices[i]);
                    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                    GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                    cudaStream_t stream = cuda_ctx->stream();

                    float * data = reinterpret_cast<float *>(
                        static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size);

                    uint64_t * stage_out = reinterpret_cast<uint64_t *>(
                        (p->p2p.enabled ? p->tag3_ar_dev[peer] : p->tag3_ar_host[i].dev) +
                        static_cast<size_t>(slot) * GGML_CUDA_AR_TAG3_SLOT_BYTES);
                    const uint64_t * stage_in = reinterpret_cast<const uint64_t *>(
                        (p->p2p.enabled ? p->tag3_ar_dev[i] : p->tag3_ar_host[peer].dev) +
                        static_cast<size_t>(slot) * GGML_CUDA_AR_TAG3_SLOT_BYTES);
                    uint32_t * counter = p->tag3_ar_counter[i] + static_cast<size_t>(slot) * GGML_CUDA_AR_TAG3_BLOCKS;

                    ggml_cuda_ar_tag3_bf16_launch(
                        data,
                        data,
                        stage_out,
                        stage_in,
                        static_cast<int>(chunk_elems),
                        counter,
                        p->timeout_ns,
                        ggml_cuda_ar_err_ptr(p, i),
                        stream,
                        /*is_p2p=*/ p->p2p.enabled);
                }
                g_ar_tag3_ar_launches.fetch_add(1, std::memory_order_relaxed);
                if (!p->tag3_logged) {
                    p->tag3_logged = true;
                    GGML_LOG_WARN("%s: AR_TAG3 engaged (ne=%zu p2p=%d capture=%d)\n",
                                  __func__, chunk_elems, p->p2p.enabled ? 1 : 0, capturing ? 1 : 0);
                }
            } else if (ggml_cuda_ar_p2p_active(p)) {
                // Direct 1-stage P2P posted peer-push into peer VRAM + local VRAM arrival spin.
                // Capture-safe 3-slot device counter ring eliminates host cudaEventSynchronize/Record.
                const int slot = ggml_cuda_ar_p2p_next_slot(&p->p2p, p->lockstep_capture_n, &p->lockstep_capture_idx);
                if (p->lockstep || ggml_cuda_ar_p2p_active(p)) {
                    p->lockstep_last_slot = slot;
                }

                int ls_ar_blocks = 1, ls_threads = 256;
                if (!use_q8) {
                    ggml_cuda_ar_lockstep_grid(chunk_elems, type_size, &ls_ar_blocks, &ls_threads, /*is_p2p=*/ true);
                }

                for (int i = 0; i < n; ++i) {
                    const int peer = 1 - i;
                    ggml_cuda_set_device(p->devices[i]);
                    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                    GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                    cudaStream_t stream = cuda_ctx->stream();

                    char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                    if (!compute_flag[i] && !use_bf16) {
                        CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                    }

                    uint8_t        * stage_out   = p->p2p.dev_stage[peer] + (size_t) slot * p->buf_bytes;
                    const uint8_t  * stage_in    = p->p2p.dev_stage[i]    + (size_t) slot * p->buf_bytes;
                    uint32_t       * arrival_out = ggml_cuda_ar_p2p_arrival_ptr(&p->p2p, slot, peer);
                    const uint32_t * arrival_in  = ggml_cuda_ar_p2p_arrival_ptr(&p->p2p, slot, i);
                    uint32_t       * counter     = ggml_cuda_ar_p2p_counter_ptr(&p->p2p, slot, i);

                    if (use_q8) {
                        ggml_cuda_ar_q8_launch(
                            input_type,
                            data,
                            data,
                            stage_out,
                            stage_in,
                            static_cast<int>(chunk_elems),
                            counter,
                            0u,
                            arrival_out,
                            arrival_in,
                            p->timeout_ns,
                            ggml_cuda_ar_err_ptr(p, i),
                            stream);
                    } else {
                        const int n_pf_blocks = (is_last_chunk && pf_ready[i])
                            ? ggml_cuda_ar_l2pf_extra_blocks(p->devices[i], ls_ar_blocks)
                            : 0;
                        if (n_pf_blocks > 0 && !p->l2pf_logged) {
                            p->l2pf_logged = true;
                            GGML_LOG_WARN("%s: AR_L2PF engaged (path=p2p, mode=%s, w_bytes=%zu KiB, budget=%zu KiB, ar_blocks=%d, pf_blocks=%d)\n",
                                          __func__, ggml_cuda_ar_l2pf_mode_name(pf_desc[i].mode),
                                          pf_desc[i].total_bytes >> 10, pf_desc[i].budget_bytes >> 10,
                                          ls_ar_blocks, n_pf_blocks);
                        }
                        ggml_cuda_ar_lockstep_launch_l2pf(
                            input_type,
                            use_bf16,
                            data,
                            data,
                            stage_out,
                            stage_in,
                            static_cast<int>(chunk_elems),
                            counter,
                            arrival_out,
                            arrival_in,
                            p->timeout_ns,
                            ggml_cuda_ar_err_ptr(p, i),
                            n_pf_blocks > 0 ? &pf_desc[i] : nullptr,
                            n_pf_blocks,
                            stream,
                            /*is_p2p=*/ true);
                    }
                }
            } else if (p->mapped.enabled && !use_q8) {
                // Zero-copy mapped-pinned-host in-graph AllReduce (GGML_CUDA_AR_MAPPED=1):
                // 4-slot device-generation-indexed ring, zero host sync, works on Windows & Linux without P2P.
                for (int i = 0; i < n; ++i) {
                    ggml_cuda_set_device(p->devices[i]);
                    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                    GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                    cudaStream_t stream = cuda_ctx->stream();

                    char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                    if (!compute_flag[i] && !use_bf16) {
                        CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                    }

                    ggml_cuda_ar_mapped_launch(
                        &p->mapped,
                        i,
                        input_type,
                        use_bf16,
                        data,
                        data,
                        static_cast<int>(chunk_elems),
                        p->timeout_ns,
                        ggml_cuda_ar_err_ptr(p, i),
                        stream);
                }
            } else if (p->lockstep) {
                // Capture-safe lockstep path: 3-slot ring, device-side per-slot
                // monotonic counters, zero host cudaEventSynchronize/Record.
                const int slot = ggml_cuda_ar_lockstep_next_slot(p);

                int ls_ar_blocks = 1, ls_threads = 256;
                if (!use_q8) {
                    ggml_cuda_ar_lockstep_grid(chunk_elems, type_size, &ls_ar_blocks, &ls_threads);
                }

                for (int i = 0; i < n; ++i) {
                    const int peer = 1 - i;  // valid for n == 2 only
                    ggml_cuda_set_device(p->devices[i]);
                    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                    GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                    cudaStream_t stream = cuda_ctx->stream();

                    char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                    if (!compute_flag[i] && !use_bf16) {
                        CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                    }

                    if (use_q8) {
                        ggml_cuda_ar_q8_launch(
                            input_type,
                            data,
                            data,
                            p->host_buf[i].dev + (size_t) slot * p->buf_bytes,
                            p->host_buf[peer].dev + (size_t) slot * p->buf_bytes,
                            static_cast<int>(chunk_elems),
                            ggml_cuda_ar_lockstep_counter_ptr(p, slot, i),
                            0u,
                            reinterpret_cast<uint32_t *>(ggml_cuda_ar_arrival_ptr(p, slot, i)),
                            reinterpret_cast<const uint32_t *>(ggml_cuda_ar_arrival_ptr(p, slot, peer)),
                            p->timeout_ns,
                            ggml_cuda_ar_err_ptr(p, i),
                            stream);
                    } else {
                        const int n_pf_blocks = (is_last_chunk && pf_ready[i])
                            ? ggml_cuda_ar_l2pf_extra_blocks(p->devices[i], ls_ar_blocks)
                            : 0;
                        if (n_pf_blocks > 0 && !p->l2pf_logged) {
                            p->l2pf_logged = true;
                            GGML_LOG_WARN("%s: AR_L2PF engaged (path=lockstep, mode=%s, w_bytes=%zu KiB, budget=%zu KiB, ar_blocks=%d, pf_blocks=%d)\n",
                                          __func__, ggml_cuda_ar_l2pf_mode_name(pf_desc[i].mode),
                                          pf_desc[i].total_bytes >> 10, pf_desc[i].budget_bytes >> 10,
                                          ls_ar_blocks, n_pf_blocks);
                        }
                        ggml_cuda_ar_lockstep_launch_l2pf(
                            input_type,
                            use_bf16,
                            data,
                            data,
                            p->host_buf[i].dev + (size_t) slot * p->buf_bytes,
                            p->host_buf[peer].dev + (size_t) slot * p->buf_bytes,
                            static_cast<int>(chunk_elems),
                            ggml_cuda_ar_lockstep_counter_ptr(p, slot, i),
                            reinterpret_cast<uint32_t *>(ggml_cuda_ar_arrival_ptr(p, slot, i)),
                            reinterpret_cast<const uint32_t *>(ggml_cuda_ar_arrival_ptr(p, slot, peer)),
                            p->timeout_ns,
                            ggml_cuda_ar_err_ptr(p, i),
                            n_pf_blocks > 0 ? &pf_desc[i] : nullptr,
                            n_pf_blocks,
                            stream);
                    }
                }
            } else {
                const auto slot_info = ggml_cuda_ar_acquire_slot(p);
                const int  slot      = slot_info.slot;
                const int  token     = slot_info.token;

                cudaStream_t compute_streams[GGML_CUDA_MAX_DEVICES] = {};
                for (int i = 0; i < n; ++i) {
                    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                    GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                    compute_streams[i] = cuda_ctx->stream();
                }
                if (slot_info.async_wait && slot_info.pool_lapped) {
                    ggml_cuda_ar_wait_slot_async(p, compute_streams, slot);
                }

                for (int i = 0; i < n; ++i) {
                    const int peer = 1 - i;  // valid for n == 2 only
                    ggml_cuda_set_device(p->devices[i]);
                    cudaStream_t stream = compute_streams[i];

                    char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                    // Match NCCL/meta-backend semantics: inactive shards contribute
                    // zeros.  On the BF16 path the F32 tensor data was already
                    // zeroed up-front (above), so per-chunk zeroing isn't needed.
                    if (!compute_flag[i] && !use_bf16) {
                        CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                    }

                    const int n_pf_blocks = (is_last_chunk && !use_q8 && !use_tagged && pf_ready[i])
                        ? ggml_cuda_ar_l2pf_extra_blocks(p->devices[i], GGML_CUDA_AR_KERNEL_BLOCKS)
                        : 0;
                    const ggml_cuda_ar_l2pf_desc l2pf_arg = n_pf_blocks > 0 ? pf_desc[i] : ggml_cuda_ar_l2pf_desc{};
                    const int grid_blocks = GGML_CUDA_AR_KERNEL_BLOCKS + n_pf_blocks;
                    if (n_pf_blocks > 0 && !p->l2pf_logged) {
                        p->l2pf_logged = true;
                        GGML_LOG_WARN("%s: AR_L2PF engaged (path=stock, mode=%s, w_bytes=%zu KiB, budget=%zu KiB, ar_blocks=%d, pf_blocks=%d)\n",
                                      __func__, ggml_cuda_ar_l2pf_mode_name(pf_desc[i].mode),
                                      pf_desc[i].total_bytes >> 10, pf_desc[i].budget_bytes >> 10,
                                      GGML_CUDA_AR_KERNEL_BLOCKS, n_pf_blocks);
                    }

#define LAUNCH_AR_KERNEL_IMPL(T_dst, T_wire, L2PF_FLAG) \
                    ggml_cuda_ar_kernel<T_dst, T_wire, L2PF_FLAG><<<dim3(grid_blocks), dim3(256), 0, stream>>>( \
                        reinterpret_cast<const T_dst *>(data), \
                        reinterpret_cast<T_dst *>(data), \
                        reinterpret_cast<T_wire *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes), \
                        reinterpret_cast<const T_wire *>(p->host_buf[peer].dev + (size_t) slot * p->buf_bytes), \
                        static_cast<int>(chunk_elems), \
                        ggml_cuda_ar_arrival_ptr(p, slot, i), \
                        ggml_cuda_ar_arrival_ptr(p, slot, peer), \
                        token, \
                        p->timeout_ns, \
                        ggml_cuda_ar_err_ptr(p, i), \
                        GGML_CUDA_AR_KERNEL_BLOCKS, \
                        l2pf_arg)

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                    do { \
                        if (n_pf_blocks > 0) { \
                            LAUNCH_AR_KERNEL_IMPL(T_dst, T_wire, true); \
                        } else { \
                            LAUNCH_AR_KERNEL_IMPL(T_dst, T_wire, false); \
                        } \
                    } while (0)

                    if (use_q8) {
                        ggml_cuda_ar_q8_launch(
                            input_type,
                            data,
                            data,
                            p->host_buf[i].dev + (size_t) slot * p->buf_bytes,
                            p->host_buf[peer].dev + (size_t) slot * p->buf_bytes,
                            static_cast<int>(chunk_elems),
                            nullptr,
                            static_cast<uint32_t>(token),
                            reinterpret_cast<uint32_t *>(ggml_cuda_ar_arrival_ptr(p, slot, i)),
                            reinterpret_cast<const uint32_t *>(ggml_cuda_ar_arrival_ptr(p, slot, peer)),
                            p->timeout_ns,
                            ggml_cuda_ar_err_ptr(p, i),
                            stream);
                    } else if (use_tagged) {
                        GGML_ASSERT(input_type == GGML_TYPE_F32);
                        if (!p->tagged_logged && i == n - 1) {
                            p->tagged_logged = true;
                            GGML_LOG_WARN("%s: AR_TAGGED first tagged AllReduce launched (%zu values per chunk)\n", __func__, chunk_elems);
                        }
                        ggml_cuda_ar_tagged_kernel<<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>(
                            reinterpret_cast<const float *>(data),
                            reinterpret_cast<float *>(data),
                            reinterpret_cast<uint64_t *>(p->host_tag[i].dev + (size_t) slot * p->buf_bytes),
                            reinterpret_cast<const uint64_t *>(p->host_tag[peer].dev + (size_t) slot * p->buf_bytes),
                            static_cast<int>(chunk_elems),
                            (uint32_t) token | 1u,
                            p->timeout_ns,
                            ggml_cuda_ar_err_ptr(p, i));
                    } else if (use_bf16) {
                        GGML_ASSERT(input_type == GGML_TYPE_F32);
                        LAUNCH_AR_KERNEL(float, nv_bfloat16);
                    } else {
                        switch (input_type) {
                            case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                            case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                            case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                            default: GGML_ASSERT(false);
                        }
                    }

#undef LAUNCH_AR_KERNEL
#undef LAUNCH_AR_KERNEL_IMPL
                    CUDA_CHECK(cudaGetLastError());

                    // Record completion on every chunk so multi-chunk pool
                    // wraparound synchronizes on this slot's kernel, not stale
                    // state from an earlier call.
                    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
                }
            }
        }
    }

    return ok;
}

bool ggml_cuda_ar_pipeline_is_lockstep(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr && p->lockstep;
}

void ggml_cuda_ar_pipeline_path_counts(const ggml_cuda_ar_pipeline * p, uint64_t * n_p2p, uint64_t * n_host) {
    *n_p2p  = p ? p->n_p2p_calls  : 0;
    *n_host = p ? p->n_host_calls : 0;
}

bool ggml_cuda_ar_pipeline_is_p2p(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr && p->p2p.enabled && !ggml_cuda_p2p_killed();
}

bool ggml_cuda_ar_pipeline_is_q8(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr && p->use_q8;
}

bool ggml_cuda_ar_pipeline_is_mapped(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr && p->mapped.enabled;
}

size_t ggml_cuda_ar_pipeline_p2p_vram_bytes(const ggml_cuda_ar_pipeline * p) {
    if (p == nullptr || !p->p2p.enabled) {
        return 0;
    }
    // P2P-owned scratch only: the peer-copy share of dev_tmp (p2p.copy_bytes). dev_tmp itself is allocated at the full
    // host-staged copy size (sized mode below the gate and the post-kill fallback use it); that part is not P2P scratch.
    const size_t dev_tmp_p2p = p->dev_tmp[0] ? std::min(p->p2p.copy_bytes, p->copy_bytes) : 0;
    return ggml_cuda_ar_p2p_vram_bytes(&p->p2p) + dev_tmp_p2p;
}

bool ggml_cuda_ar_pipeline_is_l2pf(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr && p->l2pf;
}

bool ggml_cuda_ar_pipeline_is_fuse_norm(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr && p->fuse_norm && (p->tag3_fn_ready || p->fn_ring_ready || p->lockstep || p->p2p.enabled);
}

bool ggml_cuda_ar_pipeline_is_fuse_add(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr && p->fuse_add;
}

bool ggml_cuda_ar_pipeline_is_p2p_sized(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr && p->p2p.enabled && p->p2p_mode == 3;
}

size_t ggml_cuda_ar_pipeline_p2p_min_bytes(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr ? p->p2p_min_bytes : 0;
}

int ggml_cuda_ar_pipeline_pool_size(const ggml_cuda_ar_pipeline * p) {
    return p ? (p->async_slot_wait ? p->pool_size : -p->pool_size) : 0;
}

bool ggml_cuda_ar_pipeline_is_tag3(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr && p->tag3 && p->tag3_ar_ready;
}

size_t ggml_cuda_ar_pipeline_buf_bytes(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr ? p->buf_bytes : 0;
}

size_t ggml_cuda_ar_pipeline_copy_threshold(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr ? p->copy_threshold : 0;
}

uint64_t ggml_cuda_ar_fuse_norm_launch_count() {
    return g_ar_fuse_norm_launches.load(std::memory_order_relaxed);
}

void ggml_cuda_ar_fuse_norm_reset_launch_count() {
    g_ar_fuse_norm_launches.store(0, std::memory_order_relaxed);
}

uint64_t ggml_cuda_ar_tag3_ar_launch_count() {
    return g_ar_tag3_ar_launches.load(std::memory_order_relaxed);
}

void ggml_cuda_ar_tag3_ar_reset_launch_count() {
    g_ar_tag3_ar_launches.store(0, std::memory_order_relaxed);
}

uint64_t ggml_cuda_ar_tag3_fn_launch_count() {
    return g_ar_tag3_fn_launches.load(std::memory_order_relaxed);
}

void ggml_cuda_ar_tag3_fn_reset_launch_count() {
    g_ar_tag3_fn_launches.store(0, std::memory_order_relaxed);
}

uint64_t ggml_cuda_ar_tag3_epoch_reset_count() {
    return g_ar_tag3_epoch_resets.load(std::memory_order_relaxed);
}

void ggml_cuda_ar_tag3_epoch_reset_reset_count() {
    g_ar_tag3_epoch_resets.store(0, std::memory_order_relaxed);
}

void ggml_cuda_ar_tag3_set_wrap_test_state(
        ggml_cuda_ar_pipeline * p,
        uint32_t                counter_val,
        uint64_t                host_epoch_uses,
        bool                    clear_stage) {
    if (!p || !p->tag3) {
        return;
    }
    const int prev_dev = ggml_cuda_get_device();
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if (p->tag3_ar_ready) {
        std::vector<uint32_t> vals(static_cast<size_t>(GGML_CUDA_AR_TAG3_POOL_SIZE) * GGML_CUDA_AR_TAG3_BLOCKS, counter_val);
        const size_t total_stage = static_cast<size_t>(GGML_CUDA_AR_TAG3_POOL_SIZE) * GGML_CUDA_AR_TAG3_SLOT_BYTES;
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaMemcpy(p->tag3_ar_counter[i], vals.data(), vals.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            if (clear_stage) {
                if (p->p2p.enabled) {
                    CUDA_CHECK(cudaMemset(p->tag3_ar_dev[i], 0, total_stage));
                } else {
                    memset(p->tag3_ar_host[i].host, 0, total_stage);
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        for (int s = 0; s < GGML_CUDA_AR_TAG3_POOL_SIZE; ++s) {
            p->tag3_ar_epoch_uses[s] = host_epoch_uses;
        }
    }
    if (p->tag3_fn_ready) {
        std::vector<uint32_t> vals(static_cast<size_t>(GGML_CUDA_AR_TAG3_POOL_SIZE) * GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS, counter_val);
        const size_t total_stage = static_cast<size_t>(GGML_CUDA_AR_TAG3_POOL_SIZE) * GGML_CUDA_AR_TAG3_FN_SLOT_BYTES;
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaMemcpy(p->tag3_fn_counter[i], vals.data(), vals.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            if (clear_stage) {
                if (p->p2p.enabled) {
                    CUDA_CHECK(cudaMemset(p->tag3_fn_dev[i], 0, total_stage));
                } else {
                    memset(p->tag3_fn_host[i].host, 0, total_stage);
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        for (int s = 0; s < GGML_CUDA_AR_TAG3_POOL_SIZE; ++s) {
            p->tag3_fn_epoch_uses[s] = host_epoch_uses;
        }
    }
    if (prev_dev >= 0) {
        ggml_cuda_set_device(prev_dev);
    }
}

uint32_t ggml_cuda_ar_pipeline_error(const ggml_cuda_ar_pipeline * p) {
    if (p == nullptr || p->timeout_ns == 0 || p->err.host == nullptr) {
        return 0;
    }
    uint32_t mask = 0;
    for (int i = 0; i < p->n_devices; ++i) {
        const uint32_t code = *(const volatile uint32_t *) (p->err.host + (size_t) i * GGML_CUDA_AR_ERR_STRIDE);
        if (code & GGML_CUDA_AR_ERR_CHUNKED)  { mask |= 1u << i; }
        if (code & GGML_CUDA_AR_ERR_LOCKSTEP) { mask |= 1u << (8 + i); }
        if (code & GGML_CUDA_AR_ERR_MAPPED)   { mask |= 1u << (16 + i); }
    }
    return mask;
}

void ggml_cuda_ar_lockstep_capture_begin(ggml_cuda_ar_pipeline * p, int n_ar) {
    if (!p || (!p->lockstep && !p->p2p.enabled && !p->tag3 && !p->fn_ring_ready)) {
        return;
    }
    // Sized P2P (mode 3) only supports CUDA graph capture alongside mapped-host AllReduce
    // (where every captured decode boundary stays < p2p_min_bytes on the mapped / fn_host_buf rings).
    const bool sized_mapped_capture = p->p2p.enabled && p->p2p_mode == 3 && p->mapped.enabled;
    GGML_ASSERT((!(p->p2p.enabled && p->p2p_mode == 3) || sized_mapped_capture) &&
                "GGML_CUDA_AR_P2P=3 (sized) only supports CUDA graph capture alongside mapped-host AllReduce");
    if (!p->lockstep && p->p2p.enabled && !sized_mapped_capture && ggml_cuda_p2p_killed()) {
        // after a P2P kill this pipeline's AllReduce runs host-staged, whose slot waits are not capture-safe
        GGML_ABORT("P2P was disabled for this process after a data-canary failure; this P2P AllReduce pipeline can no "
                   "longer be captured into a CUDA graph (run eagerly, or GGML_CUDA_AR_LOCKSTEP=1; see docs/p2p-unlock.md)");
    }
    GGML_ASSERT(p->lockstep_capture_n == 0);
    GGML_ASSERT(n_ar >= 2);
    p->lockstep_saved_last_slot = p->lockstep_last_slot;
    p->p2p.saved_last_slot      = p->p2p.last_slot;
    p->fn_saved_last_slot       = p->fn_last_slot;
    p->tag3_ar_saved_last_slot  = p->tag3_ar_last_slot;
    p->tag3_fn_saved_last_slot  = p->tag3_fn_last_slot;
    p->lockstep_capture_n       = n_ar;
    p->lockstep_capture_idx     = 0;
}

void ggml_cuda_ar_lockstep_capture_end(ggml_cuda_ar_pipeline * p) {
    if (!p || (!p->lockstep && !p->p2p.enabled && !p->tag3 && !p->fn_ring_ready)) {
        return;
    }
    GGML_ASSERT(p->lockstep_capture_n >= 2);
    GGML_ASSERT(p->lockstep_capture_idx == p->lockstep_capture_n);
    // Counted only when non-sized P2P was live for this capture; sized mode (P2P=3 + mapped)
    // only captures host-staged decode boundaries (< p2p_min_bytes) and never captures P2P nodes.
    if (p->p2p.enabled && p->p2p_mode != 3 && !ggml_cuda_p2p_killed()) {
        p->n_p2p_graphs++;
        g_ggml_cuda_ar_p2p_graphs.fetch_add(1);
    }
    p->lockstep_capture_n   = 0;
    p->lockstep_capture_idx = 0;
    p->lockstep_last_slot   = p->lockstep_saved_last_slot;
    p->p2p.last_slot        = p->p2p.saved_last_slot;
    p->fn_last_slot         = p->fn_saved_last_slot;
    p->tag3_ar_last_slot    = p->tag3_ar_saved_last_slot;
    p->tag3_fn_last_slot    = p->tag3_fn_saved_last_slot;
}

void ggml_cuda_ar_lockstep_capture_abort(ggml_cuda_ar_pipeline * p) {
    if (!p || p->lockstep_capture_n == 0) {
        return;
    }
    p->lockstep_capture_n   = 0;
    p->lockstep_capture_idx = 0;
    p->lockstep_last_slot   = p->lockstep_saved_last_slot;
    p->p2p.last_slot        = p->p2p.saved_last_slot;
    p->fn_last_slot         = p->fn_saved_last_slot;
    p->tag3_ar_last_slot    = p->tag3_ar_saved_last_slot;
    p->tag3_fn_last_slot    = p->tag3_fn_saved_last_slot;
}

int ggml_cuda_ar_lockstep_capture_idx(const ggml_cuda_ar_pipeline * p) {
    return p != nullptr ? p->lockstep_capture_idx : 0;
}

void ggml_cuda_ar_lockstep_note_graph_replay(ggml_cuda_ar_pipeline * p, int n_ar) {
    if (!p || (!p->lockstep && !p->p2p.enabled && !p->tag3 && !p->fn_ring_ready)) {
        return;
    }
    GGML_ASSERT(n_ar >= 2);
    const int last = ggml_cuda_ar_lockstep_graph_slot(n_ar - 1, n_ar);
    p->lockstep_last_slot = last;
    p->p2p.last_slot      = last;
    p->fn_last_slot       = last;
    p->tag3_ar_last_slot  = last;
    p->tag3_fn_last_slot  = last;
    // Conservatively account for in-graph tag3 counter advances so any subsequent
    // eager call triggers an epoch reset before a 16-bit counter can wrap.
    if (p->tag3_ar_ready) {
        for (int s = 0; s < GGML_CUDA_AR_TAG3_POOL_SIZE; ++s) {
            p->tag3_ar_epoch_uses[s] += static_cast<uint64_t>(n_ar);
        }
    }
    if (p->tag3_fn_ready) {
        for (int s = 0; s < GGML_CUDA_AR_TAG3_POOL_SIZE; ++s) {
            p->tag3_fn_epoch_uses[s] += static_cast<uint64_t>(n_ar);
        }
    }
}

cudaStream_t ggml_cuda_ar_backend_stream(ggml_backend_t backend) {
    GGML_ASSERT(backend != nullptr && backend->context != nullptr);
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    return cuda_ctx->stream();
}

static bool ggml_cuda_ar_ranges_disjoint(const void * a, const void * b, size_t nbytes) {
    const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
    const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
    return ua <= ub ? (ub - ua >= nbytes) : (ua - ub >= nbytes);
}

static bool ggml_cuda_ar_ranges_same_or_disjoint(const void * a, const void * b, size_t nbytes) {
    return a == b || ggml_cuda_ar_ranges_disjoint(a, b, nbytes);
}

bool ggml_cuda_ar_allreduce_add(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** partials,
        ggml_tensor           ** residuals,
        ggml_tensor           ** dsts) {
    // The lockstep ring (GGML_CUDA_AR_LOCKSTEP) has its own slot schedule and arrival counters: decline to the
    // stock allreduce + ADD there (cand9 merge glue).
    if (p == nullptr || !p->fuse_add || p->lockstep || p->p2p.enabled || p->mapped.enabled || p->tag3 || p->n_devices != 2 ||
        backends == nullptr || partials == nullptr || residuals == nullptr || dsts == nullptr) {
        return false;
    }

    if (partials[0] == nullptr || residuals[0] == nullptr || dsts[0] == nullptr) {
        return false;
    }

    const int64_t ne = ggml_nelements(partials[0]);
    if (ne <= 0 || ne > std::numeric_limits<int>::max()) {
        return false;
    }

    const size_t nbytes = (size_t) ne * sizeof(float);

    // Wire must stay FP32 and exact: decline whenever compressed Q8 or BF16 wire is selected.
    const bool ar_add_q8 = ggml_cuda_ar_q8_size_selected(p, nbytes, static_cast<size_t>(ne));
    if (ar_add_q8 || (p->bf16_threshold > 0 && nbytes >= p->bf16_threshold)) {
        return false;
    }

    for (int i = 0; i < 2; ++i) {
        if (backends[i] == nullptr || !ggml_backend_is_cuda(backends[i]) ||
            partials[i] == nullptr || residuals[i] == nullptr || dsts[i] == nullptr) {
            return false;
        }
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        if (cuda_ctx == nullptr || cuda_ctx->device != p->devices[i]) {
            return false;
        }
        // Inactive shards (zeroing path) decline to stock allreduce + ADD.
        if ((partials[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        const ggml_tensor * ts[3] = { partials[i], residuals[i], dsts[i] };
        for (int k = 0; k < 3; ++k) {
            const ggml_tensor * t = ts[k];
            if (t->type != GGML_TYPE_F32 ||
                t->data == nullptr ||
                !ggml_are_same_shape(partials[0], t) ||
                !ggml_is_contiguous(t) ||
                !ggml_is_contiguously_allocated(t) ||
                ((uintptr_t) t->data & 0xF) != 0) {
                return false;
            }
        }
        // P and X must be disjoint (X is replicated, P is partial).
        // R may alias P or X exactly, or be disjoint, never partially overlap either.
        if (!ggml_cuda_ar_ranges_disjoint(partials[i]->data, residuals[i]->data, nbytes) ||
            !ggml_cuda_ar_ranges_same_or_disjoint(dsts[i]->data, partials[i]->data, nbytes) ||
            !ggml_cuda_ar_ranges_same_or_disjoint(dsts[i]->data, residuals[i]->data, nbytes)) {
            return false;
        }
    }

    const bool use_copy_engine =
        p->copy_threshold > 0 &&
        nbytes >= p->copy_threshold;

    if (use_copy_engine) {
        float       * p_buf[GGML_CUDA_MAX_DEVICES] = {};
        const float * x_buf[GGML_CUDA_MAX_DEVICES] = {};
        float       * r_buf[GGML_CUDA_MAX_DEVICES] = {};
        bool          all_compute[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < 2; ++i) {
            p_buf[i]       = static_cast<float *>(partials[i]->data);
            x_buf[i]       = static_cast<const float *>(residuals[i]->data);
            r_buf[i]       = static_cast<float *>(dsts[i]->data);
            all_compute[i] = true;
        }
        return ggml_cuda_ar_allreduce_copy_outer<float, float>(
            p, backends, p_buf, p_buf, all_compute, ne, x_buf, r_buf);
    }

    // Chunked kernel path (FP32 wire, fused residual ADD in phase 3).
    GGML_ASSERT(p->buf_bytes >= sizeof(float));
    const size_t max_chunk_elems = p->buf_bytes / sizeof(float);

    for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
        const size_t remaining_elems = (size_t) (ne - chunk_start);
        const size_t chunk_elems     = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;

        const auto slot_info = ggml_cuda_ar_acquire_slot(p);
        const int  slot      = slot_info.slot;
        const int  token     = slot_info.token;

        cudaStream_t compute_streams[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < 2; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            compute_streams[i] = cuda_ctx->stream();
        }
        if (slot_info.async_wait && slot_info.pool_lapped) {
            ggml_cuda_ar_wait_slot_async(p, compute_streams, slot);
        }

        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            cudaStream_t stream = compute_streams[i];

            const float * p_own = static_cast<const float *>(partials[i]->data) + chunk_start;
            const float * x_res = static_cast<const float *>(residuals[i]->data) + chunk_start;
            float       * r_dst = static_cast<float *>(dsts[i]->data) + chunk_start;

            ggml_cuda_ar_launch_chunk_fuse_add(
                p_own,
                x_res,
                r_dst,
                reinterpret_cast<float *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes),
                reinterpret_cast<const float *>(p->host_buf[peer].dev + (size_t) slot * p->buf_bytes),
                static_cast<int>(chunk_elems),
                ggml_cuda_ar_arrival_ptr(p, slot, i),
                ggml_cuda_ar_arrival_ptr(p, slot, peer),
                token,
                stream);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
        }
    }

    return true;
}

static bool ggml_cuda_ar_rms_norm_vec_enabled() {
    const char * e = getenv("GGML_CUDA_RMS_NORM_VEC");
    return e != nullptr && atoi(e) != 0;
}

bool ggml_cuda_ar_fuse_norm_fits(
        const ggml_cuda_ar_pipeline * p,
        ggml_tensor * const         * partials,
        ggml_tensor * const         * residuals,
        ggml_tensor * const         * res_dsts,
        ggml_tensor * const         * rms_norms,
        ggml_tensor * const         * gammas,
        ggml_tensor * const         * norm_dsts) {
    if (!ggml_cuda_ar_pipeline_is_fuse_norm(p) || p->n_devices != 2 ||
            partials == nullptr || residuals == nullptr || res_dsts == nullptr ||
            rms_norms == nullptr || gammas == nullptr || norm_dsts == nullptr) {
        return false;
    }
    if (ggml_cuda_ar_rms_norm_vec_enabled()) {
        return false;
    }
    if (partials[0] == nullptr || residuals[0] == nullptr || res_dsts[0] == nullptr ||
            rms_norms[0] == nullptr || gammas[0] == nullptr || norm_dsts[0] == nullptr) {
        return false;
    }

    const int64_t ncols = partials[0]->ne[0];
    const int64_t nrows = ggml_nrows(partials[0]);
    const int64_t ne    = ggml_nelements(partials[0]);
    if (ncols <= 0 || ncols > GGML_CUDA_AR_FUSE_NORM_MAX_COLS ||
            nrows <= 0 || nrows > GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS ||
            ne <= 0 || ne > std::numeric_limits<int>::max()) {
        return false;
    }
    // The 8-bit wire is per tensor: only a reduction big enough to be compressed (same test as the allreduce itself and
    // ar_add_q8) leaves the fused BF16/tag path; small decode tensors keep it while the opt-in wire is on for prefill.
    if (ggml_cuda_ar_q8_size_selected(p, static_cast<size_t>(ne) * sizeof(float), static_cast<size_t>(ne))) {
        return false;
    }
    // Route fused norm over P2P when P2P is active for this size, or over the allocated host ring
    // (fn_ring_ready / lockstep) in sized mode (P2P=3) for decode reductions < p2p_min_bytes.
    if (p->p2p.enabled) {
        const size_t in_bytes = (size_t) ne * ggml_type_size(partials[0]->type);
        const bool p2p_fn_allowed = !ggml_cuda_p2p_killed() &&
            (p->p2p_min_bytes == 0 || in_bytes >= p->p2p_min_bytes);
        if (!p2p_fn_allowed && !p->fn_ring_ready && !p->lockstep) {
            return false;
        }
    }

    // Must match active BF16 wire (F32 input >= bf16_threshold, chunked path).
    const size_t input_nbytes = static_cast<size_t>(ne) * sizeof(float);
    const size_t bf16_nbytes  = static_cast<size_t>(ne) * sizeof(nv_bfloat16);
    if (p->bf16_threshold == 0 || input_nbytes < p->bf16_threshold) {
        return false;
    }
    if (p->copy_threshold > 0 && bf16_nbytes >= p->copy_threshold) {
        return false;
    }
    if (!p->tag3_fn_ready) {
        const size_t row_stride_bytes = ggml_cuda_ar_fuse_norm_row_stride(static_cast<int>(ncols)) * sizeof(nv_bfloat16);
        if (static_cast<size_t>(nrows) * row_stride_bytes > p->buf_bytes) {
            return false;
        }
    }

    float eps0 = 0.0f;
    memcpy(&eps0, rms_norms[0]->op_params, sizeof(float));
    if (!std::isfinite(eps0) || eps0 < 0.0f) {
        return false;
    }

    const size_t gamma_bytes = static_cast<size_t>(ncols) * sizeof(float);
    for (int i = 0; i < 2; ++i) {
        const ggml_tensor * tp = partials[i];
        const ggml_tensor * tx = residuals[i];
        const ggml_tensor * tr = res_dsts[i];
        const ggml_tensor * tn = rms_norms[i];
        const ggml_tensor * tg = gammas[i];
        const ggml_tensor * tm = norm_dsts[i];
        if (!tp || !tx || !tr || !tn || !tg || !tm) {
            return false;
        }
        if ((tp->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (tp->type != GGML_TYPE_F32 || tx->type != GGML_TYPE_F32 ||
                tr->type != GGML_TYPE_F32 || tn->type != GGML_TYPE_F32 ||
                tg->type != GGML_TYPE_F32 || tm->type != GGML_TYPE_F32) {
            return false;
        }
        if (!ggml_is_contiguous(tp) || !ggml_is_contiguous(tx) ||
                !ggml_is_contiguous(tr) || !ggml_is_contiguous(tn) ||
                !ggml_is_contiguous(tg) || !ggml_is_contiguous(tm)) {
            return false;
        }
        if (!ggml_are_same_shape(tp, tx) || !ggml_are_same_shape(tp, tr) ||
                !ggml_are_same_shape(tp, tn) || !ggml_are_same_shape(tp, tm)) {
            return false;
        }
        if (i == 1 && !ggml_are_same_shape(partials[0], tp)) {
            return false;
        }
        if (tg->ne[0] != ncols || tg->ne[1] != 1 || tg->ne[2] != 1 || tg->ne[3] != 1) {
            return false;
        }
        if (!tp->data || !tx->data || !tr->data || !tg->data || !tm->data) {
            return false;
        }
        if (ggml_cuda_q8p_buffer_device(tp->buffer) != p->devices[i] ||
                ggml_cuda_q8p_buffer_device(tx->buffer) != p->devices[i] ||
                ggml_cuda_q8p_buffer_device(tr->buffer) != p->devices[i] ||
                ggml_cuda_q8p_buffer_device(tg->buffer) != p->devices[i] ||
                ggml_cuda_q8p_buffer_device(tm->buffer) != p->devices[i]) {
            return false;
        }
        float epsi = 0.0f;
        memcpy(&epsi, tn->op_params, sizeof(float));
        if (memcmp(&epsi, &eps0, sizeof(float)) != 0) {
            return false;
        }
        // Aliasing rules:
        // - P and X must be disjoint.
        // - R and M must be disjoint (both outputs are live).
        // - R may alias P or X exactly; M may alias P or X exactly; never partial overlap.
        // - Gamma must be disjoint from R and M.
        if (!ggml_cuda_ar_ranges_disjoint(tp->data, tx->data, input_nbytes) ||
                !ggml_cuda_ar_ranges_disjoint(tr->data, tm->data, input_nbytes) ||
                !ggml_cuda_ar_ranges_same_or_disjoint(tr->data, tp->data, input_nbytes) ||
                !ggml_cuda_ar_ranges_same_or_disjoint(tr->data, tx->data, input_nbytes) ||
                !ggml_cuda_ar_ranges_same_or_disjoint(tm->data, tp->data, input_nbytes) ||
                !ggml_cuda_ar_ranges_same_or_disjoint(tm->data, tx->data, input_nbytes)) {
            return false;
        }
        const uintptr_t ug = reinterpret_cast<uintptr_t>(tg->data);
        const uintptr_t ur = reinterpret_cast<uintptr_t>(tr->data);
        const uintptr_t um = reinterpret_cast<uintptr_t>(tm->data);
        if ((ug < ur + input_nbytes && ur < ug + gamma_bytes) ||
                (ug < um + input_nbytes && um < ug + gamma_bytes)) {
            return false;
        }
    }

    return true;
}

// sw: nullptr for the plain fused epilogue, else per-device sandwich-norm args (GGML_CUDA_AR_FUSE_SANDWICH).
// The caller has checked ggml_cuda_ar_fuse_norm_fits.
static bool ggml_cuda_ar_allreduce_add_rms_norm_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** partials,
        ggml_tensor           ** residuals,
        ggml_tensor           ** res_dsts,
        ggml_tensor           ** rms_norms,
        ggml_tensor           ** gammas,
        ggml_tensor           ** norm_dsts,
        const ggml_cuda_ar_sandwich_args * sw) {
    ggml_cuda_ar_abort_on_timeout(p);

    const int ncols = static_cast<int>(partials[0]->ne[0]);
    const int nrows = static_cast<int>(ggml_nrows(partials[0]));
    float eps = 0.0f;
    memcpy(&eps, rms_norms[0]->op_params, sizeof(float));

    const size_t in_bytes   = static_cast<size_t>(ggml_nelements(partials[0])) * sizeof(float);
    const bool   use_p2p_fn = p->p2p.enabled && !ggml_cuda_p2p_killed() &&
                              (p->p2p_min_bytes == 0 || in_bytes >= p->p2p_min_bytes);
    if (!use_p2p_fn && !p->fn_ring_ready && !p->lockstep && !(p->tag3_fn_ready && !p->p2p.enabled)) {
        return false; // e.g. process-wide P2P kill raced with fuse_norm_fits on a non-sized P2P pipeline
    }
    if (use_p2p_fn) { p->n_p2p_calls++; } else { p->n_host_calls++; }

    const bool capturing = ggml_cuda_ar_fast_capturing(p, backends, /*need_raw_check=*/ false);

    if (p->tag3_fn_ready && (!p->p2p.enabled || use_p2p_fn)) {
        const int slot = ggml_cuda_ar_ring3_next_slot(p, p->tag3_fn_last_slot, capturing);
        if (!capturing) {
            if (p->tag3_fn_epoch_uses[slot] >= GGML_CUDA_AR_TAG3_EPOCH_LIMIT) {
                ggml_cuda_ar_tag3_reset_slot(p, backends, /*is_fn=*/ true, slot);
            }
            p->tag3_fn_epoch_uses[slot]++;
        }

        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            cudaStream_t stream = cuda_ctx->stream();

            uint64_t * stage_out = reinterpret_cast<uint64_t *>(
                (use_p2p_fn ? p->tag3_fn_dev[peer] : p->tag3_fn_host[i].dev) +
                static_cast<size_t>(slot) * GGML_CUDA_AR_TAG3_FN_SLOT_BYTES);
            const uint64_t * stage_in = reinterpret_cast<const uint64_t *>(
                (use_p2p_fn ? p->tag3_fn_dev[i] : p->tag3_fn_host[peer].dev) +
                static_cast<size_t>(slot) * GGML_CUDA_AR_TAG3_FN_SLOT_BYTES);
            uint32_t * counter = p->tag3_fn_counter[i] + static_cast<size_t>(slot) * GGML_CUDA_AR_LOCKSTEP_MAX_BLOCKS;

            ggml_cuda_ar_fuse_norm_tag3_launch(
                static_cast<const float *>(partials[i]->data),
                static_cast<const float *>(residuals[i]->data),
                static_cast<float *>(res_dsts[i]->data),
                static_cast<const float *>(gammas[i]->data),
                static_cast<float *>(norm_dsts[i]->data),
                stage_out,
                stage_in,
                ncols,
                nrows,
                eps,
                counter,
                p->timeout_ns,
                ggml_cuda_ar_err_ptr(p, i),
                stream,
                sw != nullptr ? &sw[i] : nullptr,
                /*is_p2p=*/ use_p2p_fn);
        }

        g_ar_fuse_norm_launches.fetch_add(1, std::memory_order_relaxed);
        g_ar_tag3_fn_launches.fetch_add(1, std::memory_order_relaxed);
        if (!p->fuse_norm_logged) {
            p->fuse_norm_logged = true;
            GGML_LOG_WARN("%s: AR_FUSE_NORM%s engaged (ncols=%d nrows=%d p2p=%d tag3=1 capture=%d)\n",
                          __func__, sw != nullptr ? " SANDWICH" : "", ncols, nrows, use_p2p_fn ? 1 : 0, capturing ? 1 : 0);
        }
        return true;
    }

    int slot = 0;
    if (use_p2p_fn) {
        slot = ggml_cuda_ar_p2p_next_slot(&p->p2p, p->lockstep_capture_n, &p->lockstep_capture_idx);
        p->lockstep_last_slot = slot;
    } else if (p->lockstep) {
        slot = ggml_cuda_ar_lockstep_next_slot(p);
    } else {
        GGML_ASSERT(p->fn_ring_ready);
        slot = ggml_cuda_ar_ring3_next_slot(p, p->fn_last_slot, capturing);
    }

    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
        cudaStream_t stream = cuda_ctx->stream();

        void           * stage_out   = nullptr;
        const void     * stage_in    = nullptr;
        uint32_t       * arrival_out = nullptr;
        const uint32_t * arrival_in  = nullptr;
        uint32_t       * counter     = nullptr;

        if (use_p2p_fn) {
            stage_out   = p->p2p.dev_stage[peer] + static_cast<size_t>(slot) * p->buf_bytes;
            stage_in    = p->p2p.dev_stage[i]    + static_cast<size_t>(slot) * p->buf_bytes;
            arrival_out = ggml_cuda_ar_p2p_arrival_ptr(&p->p2p, slot, peer);
            arrival_in  = ggml_cuda_ar_p2p_arrival_ptr(&p->p2p, slot, i);
            counter     = ggml_cuda_ar_p2p_counter_ptr(&p->p2p, slot, i);
        } else if (p->lockstep) {
            stage_out   = p->host_buf[i].dev    + static_cast<size_t>(slot) * p->buf_bytes;
            stage_in    = p->host_buf[peer].dev + static_cast<size_t>(slot) * p->buf_bytes;
            arrival_out = reinterpret_cast<uint32_t *>(ggml_cuda_ar_arrival_ptr(p, slot, i));
            arrival_in  = reinterpret_cast<const uint32_t *>(ggml_cuda_ar_arrival_ptr(p, slot, peer));
            counter     = ggml_cuda_ar_lockstep_counter_ptr(p, slot, i);
        } else {
            stage_out   = p->fn_host_buf[i].dev    + static_cast<size_t>(slot) * p->buf_bytes;
            stage_in    = p->fn_host_buf[peer].dev + static_cast<size_t>(slot) * p->buf_bytes;
            arrival_out = ggml_cuda_ar_fn_arrival_ptr(p, slot, i);
            arrival_in  = ggml_cuda_ar_fn_arrival_ptr(p, slot, peer);
            counter     = ggml_cuda_ar_fn_counter_ptr(p, slot, i);
        }

        ggml_cuda_ar_fuse_norm_launch(
            static_cast<const float *>(partials[i]->data),
            static_cast<const float *>(residuals[i]->data),
            static_cast<float *>(res_dsts[i]->data),
            static_cast<const float *>(gammas[i]->data),
            static_cast<float *>(norm_dsts[i]->data),
            stage_out,
            stage_in,
            ncols,
            nrows,
            eps,
            counter,
            arrival_out,
            arrival_in,
            p->timeout_ns,
            ggml_cuda_ar_err_ptr(p, i),
            stream,
            sw != nullptr ? &sw[i] : nullptr,
            /*is_p2p=*/ use_p2p_fn);
    }

    g_ar_fuse_norm_launches.fetch_add(1, std::memory_order_relaxed);
    if (!p->fuse_norm_logged) {
        p->fuse_norm_logged = true;
        GGML_LOG_WARN("%s: AR_FUSE_NORM%s engaged (ncols=%d nrows=%d p2p=%d tag3=0 capture=%d)\n",
                      __func__, sw != nullptr ? " SANDWICH" : "", ncols, nrows, use_p2p_fn ? 1 : 0, capturing ? 1 : 0);
    }
    return true;
}

bool ggml_cuda_ar_allreduce_add_rms_norm(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** partials,
        ggml_tensor           ** residuals,
        ggml_tensor           ** res_dsts,
        ggml_tensor           ** rms_norms,
        ggml_tensor           ** gammas,
        ggml_tensor           ** norm_dsts) {
    if (p == nullptr || backends == nullptr ||
            !ggml_cuda_ar_fuse_norm_fits(p, partials, residuals, res_dsts, rms_norms, gammas, norm_dsts)) {
        return false;
    }
    return ggml_cuda_ar_allreduce_add_rms_norm_impl(p, backends, partials, residuals, res_dsts, rms_norms, gammas,
        norm_dsts, nullptr);
}

static bool ggml_cuda_ar_sandwich_norm_validate(
        const ggml_cuda_ar_pipeline * p,
        ggml_tensor * const         * partials,
        ggml_tensor * const         * gammas_post,
        ggml_tensor * const         * residuals,
        ggml_tensor * const         * out_scales,
        ggml_tensor * const         * res_dsts,
        ggml_tensor * const         * rms_posts,
        ggml_tensor * const         * rms_pres,
        ggml_tensor * const         * gammas_pre,
        ggml_tensor * const         * norm_dsts,
        ggml_cuda_ar_sandwich_args  * sw_out) {
    if (p == nullptr || gammas_post == nullptr || out_scales == nullptr || rms_posts == nullptr ||
            !ggml_cuda_ar_fuse_norm_fits(p, partials, residuals, res_dsts, rms_pres, gammas_pre, norm_dsts)) {
        return false;
    }
    const int64_t ncols       = partials[0]->ne[0];
    const size_t  row_bytes   = static_cast<size_t>(ggml_nelements(partials[0])) * sizeof(float);
    const size_t  gamma_bytes = static_cast<size_t>(ncols) * sizeof(float);
    ggml_cuda_ar_sandwich_args sw[2];
    for (int i = 0; i < 2; ++i) {
        const ggml_tensor * tg = gammas_post[i];
        const ggml_tensor * ts = out_scales[i];
        const ggml_tensor * tn = rms_posts[i];
        if (tg == nullptr || tn == nullptr || (ts == nullptr) != (out_scales[0] == nullptr)) {
            return false;
        }
        if (tg->type != GGML_TYPE_F32 || !ggml_is_contiguous(tg) || tg->data == nullptr ||
                tg->ne[0] != ncols || tg->ne[1] != 1 || tg->ne[2] != 1 || tg->ne[3] != 1 ||
                ggml_cuda_q8p_buffer_device(tg->buffer) != p->devices[i]) {
            return false;
        }
        if (ts != nullptr && (ts->type != GGML_TYPE_F32 || ggml_nelements(ts) != 1 || ts->data == nullptr ||
                ggml_cuda_q8p_buffer_device(ts->buffer) != p->devices[i])) {
            return false;
        }
        float eps_post = 0.0f;
        memcpy(&eps_post, tn->op_params, sizeof(float));
        if (!std::isfinite(eps_post) || eps_post < 0.0f) {
            return false;
        }
        // the extra inputs are read while R and M are written: they must not overlap them
        const ggml_tensor * extra[2] = { tg, ts };
        for (const ggml_tensor * t : extra) {
            if (t == nullptr) {
                continue;
            }
            const uintptr_t ut = reinterpret_cast<uintptr_t>(t->data);
            const size_t    nt = t == tg ? gamma_bytes : sizeof(float);
            const uintptr_t ur = reinterpret_cast<uintptr_t>(res_dsts[i]->data);
            const uintptr_t um = reinterpret_cast<uintptr_t>(norm_dsts[i]->data);
            if ((ut < ur + row_bytes && ur < ut + nt) || (ut < um + row_bytes && um < ut + nt)) {
                return false;
            }
        }
        sw[i].gamma_post = static_cast<const float *>(tg->data);
        sw[i].out_scale  = ts != nullptr ? static_cast<const float *>(ts->data) : nullptr;
        sw[i].eps_post   = eps_post;
    }
    if (memcmp(&sw[0].eps_post, &sw[1].eps_post, sizeof(float)) != 0) {
        return false;
    }
    if (sw_out != nullptr) {
        sw_out[0] = sw[0];
        sw_out[1] = sw[1];
    }
    return true;
}

bool ggml_cuda_ar_sandwich_norm_fits(
        const ggml_cuda_ar_pipeline * p,
        ggml_tensor * const         * partials,
        ggml_tensor * const         * gammas_post,
        ggml_tensor * const         * residuals,
        ggml_tensor * const         * out_scales,
        ggml_tensor * const         * res_dsts,
        ggml_tensor * const         * rms_posts,
        ggml_tensor * const         * rms_pres,
        ggml_tensor * const         * gammas_pre,
        ggml_tensor * const         * norm_dsts) {
    return ggml_cuda_ar_sandwich_norm_validate(
        p, partials, gammas_post, residuals, out_scales, res_dsts, rms_posts, rms_pres, gammas_pre, norm_dsts, nullptr);
}

bool ggml_cuda_ar_allreduce_sandwich_norm(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** partials,
        ggml_tensor           ** gammas_post,
        ggml_tensor           ** residuals,
        ggml_tensor           ** out_scales,
        ggml_tensor           ** res_dsts,
        ggml_tensor           ** rms_posts,
        ggml_tensor           ** rms_pres,
        ggml_tensor           ** gammas_pre,
        ggml_tensor           ** norm_dsts) {
    ggml_cuda_ar_sandwich_args sw[2];
    if (backends == nullptr || !ggml_cuda_ar_sandwich_norm_validate(
            p, partials, gammas_post, residuals, out_scales, res_dsts, rms_posts, rms_pres, gammas_pre, norm_dsts, sw)) {
        return false;
    }
    return ggml_cuda_ar_allreduce_add_rms_norm_impl(p, backends, partials, residuals, res_dsts, rms_pres, gammas_pre,
        norm_dsts, sw);
}

#else // defined(GGML_USE_MUSA)

// MUSA lacks the host-mapped pinned-memory APIs (cudaHostAllocPortable
// / cudaHostAllocMapped / cudaHostGetDevicePointer) and a device-side
// sleep intrinsic that this implementation relies on, so the internal
// AllReduce is unavailable there. The dispatcher in ggml-cuda.cu treats
// a nullptr pipeline as "init failed" and silently falls back to the meta
// backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
bool ggml_cuda_ar_allreduce_l2pf(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **, ggml_tensor **) {
    return false;
}
bool ggml_cuda_ar_pipeline_is_lockstep(const ggml_cuda_ar_pipeline *) {
    return false;
}
void ggml_cuda_ar_pipeline_path_counts(const ggml_cuda_ar_pipeline *, uint64_t * n_p2p, uint64_t * n_host) {
    *n_p2p = 0;
    *n_host = 0;
}

bool ggml_cuda_ar_pipeline_is_p2p(const ggml_cuda_ar_pipeline *) {
    return false;
}
bool ggml_cuda_ar_pipeline_is_q8(const ggml_cuda_ar_pipeline *) {
    return false;
}
bool ggml_cuda_ar_pipeline_is_mapped(const ggml_cuda_ar_pipeline *) {
    return false;
}
size_t ggml_cuda_ar_pipeline_p2p_vram_bytes(const ggml_cuda_ar_pipeline *) {
    return 0;
}
bool ggml_cuda_ar_pipeline_is_l2pf(const ggml_cuda_ar_pipeline *) {
    return false;
}
bool ggml_cuda_ar_pipeline_is_fuse_norm(const ggml_cuda_ar_pipeline *) {
    return false;
}
bool ggml_cuda_ar_pipeline_is_fuse_add(const ggml_cuda_ar_pipeline *) {
    return false;
}
bool ggml_cuda_ar_pipeline_is_p2p_sized(const ggml_cuda_ar_pipeline *) {
    return false;
}
size_t ggml_cuda_ar_pipeline_p2p_min_bytes(const ggml_cuda_ar_pipeline *) {
    return 0;
}
int ggml_cuda_ar_pipeline_pool_size(const ggml_cuda_ar_pipeline *) {
    return 0;
}

bool ggml_cuda_ar_pipeline_is_tag3(const ggml_cuda_ar_pipeline *) {
    return false;
}
size_t ggml_cuda_ar_pipeline_buf_bytes(const ggml_cuda_ar_pipeline *) {
    return 0;
}
size_t ggml_cuda_ar_pipeline_copy_threshold(const ggml_cuda_ar_pipeline *) {
    return 0;
}
uint64_t ggml_cuda_ar_fuse_norm_launch_count() {
    return 0;
}
void ggml_cuda_ar_fuse_norm_reset_launch_count() {
}
uint64_t ggml_cuda_ar_tag3_ar_launch_count() {
    return 0;
}
void ggml_cuda_ar_tag3_ar_reset_launch_count() {
}
uint64_t ggml_cuda_ar_tag3_fn_launch_count() {
    return 0;
}
void ggml_cuda_ar_tag3_fn_reset_launch_count() {
}
uint64_t ggml_cuda_ar_tag3_epoch_reset_count() {
    return 0;
}
void ggml_cuda_ar_tag3_epoch_reset_reset_count() {
}
void ggml_cuda_ar_tag3_set_wrap_test_state(ggml_cuda_ar_pipeline *, uint32_t, uint64_t, bool) {
}
uint32_t ggml_cuda_ar_pipeline_error(const ggml_cuda_ar_pipeline *) {
    return 0;
}
void ggml_cuda_ar_lockstep_capture_begin(ggml_cuda_ar_pipeline *, int) {
}
void ggml_cuda_ar_lockstep_capture_end(ggml_cuda_ar_pipeline *) {
}
void ggml_cuda_ar_lockstep_capture_abort(ggml_cuda_ar_pipeline *) {
}
int ggml_cuda_ar_lockstep_capture_idx(const ggml_cuda_ar_pipeline *) {
    return 0;
}
void ggml_cuda_ar_lockstep_note_graph_replay(ggml_cuda_ar_pipeline *, int) {
}
cudaStream_t ggml_cuda_ar_backend_stream(ggml_backend_t) {
    return nullptr;
}
bool ggml_cuda_ar_allreduce_add(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **, ggml_tensor **, ggml_tensor **) {
    return false;
}
bool ggml_cuda_ar_fuse_norm_fits(
        const ggml_cuda_ar_pipeline *,
        ggml_tensor * const *, ggml_tensor * const *, ggml_tensor * const *,
        ggml_tensor * const *, ggml_tensor * const *, ggml_tensor * const *) {
    return false;
}
bool ggml_cuda_ar_allreduce_add_rms_norm(
        ggml_cuda_ar_pipeline *, ggml_backend_t *,
        ggml_tensor **, ggml_tensor **, ggml_tensor **,
        ggml_tensor **, ggml_tensor **, ggml_tensor **) {
    return false;
}
bool ggml_cuda_ar_sandwich_norm_fits(
        const ggml_cuda_ar_pipeline *,
        ggml_tensor * const *, ggml_tensor * const *, ggml_tensor * const *, ggml_tensor * const *, ggml_tensor * const *,
        ggml_tensor * const *, ggml_tensor * const *, ggml_tensor * const *, ggml_tensor * const *) {
    return false;
}
bool ggml_cuda_ar_allreduce_sandwich_norm(
        ggml_cuda_ar_pipeline *, ggml_backend_t *,
        ggml_tensor **, ggml_tensor **, ggml_tensor **, ggml_tensor **, ggml_tensor **,
        ggml_tensor **, ggml_tensor **, ggml_tensor **, ggml_tensor **) {
    return false;
}

#endif // !defined(GGML_USE_MUSA)
