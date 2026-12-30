#pragma once

// [L2HINT] GGML_CUDA_L2_HINTS=<mask> (default 0 = off), sm_80+ L2 cache hints in existing kernels. They change where
// lines live in L2, never what a kernel reads or writes, so outputs are the same with the flag on or off.
//   1: discard (no write-back) the L2 lines of split partials once their last reader has read them: the flash-attention
//      combine (VKQ parts + meta) and the AI+ split-K reduce. Only whole 128 B lines inside the reader's own range are
//      discarded; the buffers are pool scratch that is always written before it is read again.
//   2: evict-first on the AI+ decode weight tiles (mmv), which are streamed once per token.
// No ggml dependencies (ai4-kern.cuh includes it for the standalone bench too).

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

inline int ggml_cuda_l2_hints() { // one value and one log line for the whole library
    static const int v = [] {
        const char * s = getenv("GGML_CUDA_L2_HINTS");
        const int m = s ? (atoi(s) & 3) : 0;
        if (m != 0) {
            fprintf(stderr, "[L2HINT] GGML_CUDA_L2_HINTS=%d: discard dead split partials %s, AI+ decode weights evict-first %s\n",
                    m, (m & 1) ? "on" : "off", (m & 2) ? "on" : "off");
        }
        return m;
    }();
    return v;
}

static inline bool ggml_cuda_l2_discard_on()     { return (ggml_cuda_l2_hints() & 1) != 0; }
static inline bool ggml_cuda_l2_weight_ef_on()   { return (ggml_cuda_l2_hints() & 2) != 0; }

// Engagement counters (host, touched only while GGML_CUDA_L2_HINTS is set): one per hinted launch site and phase, counted
// when the hinted kernel is launched (or captured into a CUDA graph: a replay does not reach the host, so a count is "the
// site is on the path", not a launch total). Phase = decode when the launch's token count (Q->ne[1] for the fattn
// combine, N for the ai4 sites) is <= 8 (decode and draft verify), else prefill. The first hinted launch of a site in a
// phase logs "[L2HINT] first hinted launch: <site> phase=<decode|prefill>"; the totals print at exit as
// "[L2HINT] counts (decode/prefill): ...". The decode_fast_unit entry counts the unhinted AI+ decode kernel that runs
// before mmv (N <= 8), under its own labels ("[L2HINT] first unhinted launch (report only)", "unhinted report:"), so a zero
// mmv count next to it shows which kernel the decode path took.
enum ggml_cuda_l2_site {
    GGML_CUDA_L2S_FA_COMBINE = 0,   // bit 1: fattn-common.cuh flash_attn_combine_results
    GGML_CUDA_L2S_FA_COMBINE_SJ,    // bit 1: fattn-sjkvarn-lowbits-common.cuh flash_attn_combine_results
    GGML_CUDA_L2S_SPLITK_SMALL,     // bit 1: ai4.cu split_k_reduce, small-split layouts
    GGML_CUDA_L2S_SPLITK_AI23,      // bit 1: ai4.cu split_k_reduce, AI23 split layouts
    GGML_CUDA_L2S_SPLITK_PORT3,     // bit 1: ai4.cu split_k_reduce, port 3
    GGML_CUDA_L2S_SPLITK_MIDT,      // bit 1: ai4.cu split_k_reduce, midt
    GGML_CUDA_L2S_MMV,              // bit 2: ai4-kern.cuh launch_mmv
    GGML_CUDA_L2S_MMV_GRP,          // bit 2: ai4-kern.cuh launch_mmv_grp
    GGML_CUDA_L2S_DECODE_FAST,      // report: unhinted ai4 decode_fast_unit kernel (runs before mmv)
    GGML_CUDA_L2S_COUNT,
};

// launches with at most this many tokens count as decode (decode, draft verify)
#define GGML_CUDA_L2_DECODE_MAX_TOKENS 8

struct ggml_cuda_l2_counts {
    std::atomic<uint64_t> n[GGML_CUDA_L2S_COUNT][2]; // [site][0 = decode, 1 = prefill]
    static const char * name(int i) {
        static const char * k[GGML_CUDA_L2S_COUNT] = { "fa_combine", "fa_combine_sjkvarn", "splitk_small", "splitk_ai23",
            "splitk_port3", "splitk_midt", "mmv", "mmv_grp", "decode_fast_unit" };
        return k[i];
    }
    static void print() {
        auto & c = get();
        fprintf(stderr, "[L2HINT] counts (decode/prefill; bit 1 sites: fa_combine fa_combine_sjkvarn splitk_*; bit 2: mmv mmv_grp):");
        for (int i = 0; i < GGML_CUDA_L2S_DECODE_FAST; ++i) {
            fprintf(stderr, " %s=%llu/%llu", name(i), (unsigned long long) c.n[i][0].load(), (unsigned long long) c.n[i][1].load());
        }
        fprintf(stderr, " | unhinted report: %s=%llu/%llu\n", name(GGML_CUDA_L2S_DECODE_FAST),
                (unsigned long long) c.n[GGML_CUDA_L2S_DECODE_FAST][0].load(), (unsigned long long) c.n[GGML_CUDA_L2S_DECODE_FAST][1].load());
    }
    // one object for the whole library (inline function, external linkage: shared by every translation unit)
    static ggml_cuda_l2_counts & get() {
        static ggml_cuda_l2_counts * c = [] {
            auto * p = new ggml_cuda_l2_counts();
            for (auto & x : p->n) {
                x[0].store(0);
                x[1].store(0);
            }
            atexit(print);
            return p;
        }();
        return *c;
    }
};

// n_tokens: the launch's token count (decode when <= GGML_CUDA_L2_DECODE_MAX_TOKENS)
inline void ggml_cuda_l2_count(int site, int64_t n_tokens) {
    if (ggml_cuda_l2_hints() == 0) {
        return;
    }
    const int ph = n_tokens <= GGML_CUDA_L2_DECODE_MAX_TOKENS ? 0 : 1;
    if (ggml_cuda_l2_counts::get().n[site][ph].fetch_add(1) == 0) {
        fprintf(stderr, "[L2HINT] %s: %s phase=%s\n",
                site == GGML_CUDA_L2S_DECODE_FAST ? "first unhinted launch (report only)" : "first hinted launch",
                ggml_cuda_l2_counts::name(site), ph == 0 ? "decode" : "prefill");
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_L2_HINTS_DEVICE 1
#endif

// Discard the whole 128 B lines inside [p, p + nbytes); threads tid = 0..nthreads-1 split the lines. The caller makes
// sure every read of the range is done first (a __syncthreads() / __syncwarp() after the last use).
static __device__ __forceinline__ void ggml_cuda_l2_discard_range(const void * p, int64_t nbytes, int tid, int nthreads) {
#ifdef GGML_CUDA_L2_HINTS_DEVICE
    const uintptr_t b = (uintptr_t) p;
    const uintptr_t first = (b + 127) & ~(uintptr_t) 127;
    const uintptr_t end   = (b + (uintptr_t) nbytes) & ~(uintptr_t) 127;
    for (uintptr_t a = first + (uintptr_t) tid*128; a < end; a += (uintptr_t) nthreads*128) {
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(a) : "memory");
    }
#else
    (void) p; (void) nbytes; (void) tid; (void) nthreads;
#endif
}

static __device__ __forceinline__ uint64_t ggml_cuda_l2_policy_evict_first() {
    uint64_t pol = 0;
#ifdef GGML_CUDA_L2_HINTS_DEVICE
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

// cp.async of 16 B with an L2 cache policy (the plain cp.async16 of the caller otherwise)
static __device__ __forceinline__ void ggml_cuda_cp_async16_policy(void * smem, const void * gmem, uint64_t pol) {
#ifdef GGML_CUDA_L2_HINTS_DEVICE
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(smem);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(gmem));
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(gmem), "l"(pol));
#endif
#else
    (void) smem; (void) gmem; (void) pol;
#endif
}
