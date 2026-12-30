#pragma once

#include "common.cuh"
#include "lsa-page-sum.cuh"

// radix select primitives shared by the block select kernels (lsa-select.cu) and the prefilter

// Bin search of one radix pass: threads 0..255 (8 warps) scan the histogram from the top bin down (one bin per thread,
// conflict-free reads, warp shuffles + 8 warp totals); the bin where the running count reaches rem gives the digit, the
// rank inside it and whether the bin is taken whole. wsum holds >= 8 entries. NT >= 256.
template <int NT>
static __device__ __forceinline__ void lsa_radix_scan(const uint32_t * hist, uint32_t * wsum, const uint32_t rem,
        uint32_t * digit, uint32_t * rem_out, uint32_t * whole) {
    static_assert(NT >= 256 && NT % 256 == 0, "one bin per thread");
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    uint32_t h = 0, incl = 0;
    if (tid < 256) {
        h    = hist[255 - tid];
        incl = h;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) {
                incl += y;
            }
        }
        if (lane == 31) {
            wsum[wid] = incl;
        }
    }
    __syncthreads();
    if (tid < 256) {
        uint32_t base = 0;
#pragma unroll
        for (int w = 0; w < 7; ++w) {
            base += w < wid ? wsum[w] : 0u;
        }
        incl += base;
        const uint32_t excl = incl - h;
        if (excl < rem && rem <= incl) {
            *digit   = 255 - tid;
            *rem_out = rem - excl;
            *whole   = incl == rem;
        }
    }
    __syncthreads();
}

struct lsa_sel_smem {
    uint32_t hist[256];
    uint32_t warp_cnt[32];
    uint32_t n_el, digit, rem, run, whole;
};

// top-k of keys[0, nbs) (0 = ineligible, eligible >= 1; n_el eligible), ties to the lowest index; the 0/1 mask is
// written to n_out rows out + r*nbs. Block-uniform call.
template <int NT>
static __device__ void lsa_sel_radix(const uint32_t * keys, const int nbs, const uint32_t n_el, const uint32_t kb,
        const bool fast, lsa_sel_smem & sm, float * __restrict__ out, const int n_out) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const uint32_t k = min(kb, n_el);
    if (k == 0 || k == n_el) { // fork: an empty or full eligible set needs no score order or tie break
        for (int b = tid; b < nbs; b += NT) {
            const float v = k != 0 && keys[b] != 0 ? 1.0f : 0.0f;
            for (int r = 0; r < n_out; ++r) {
                out[(size_t) r*nbs + b] = v;
            }
        }
        return;
    }

    uint32_t prefix = 0, pmask = 0, rem = k;
    bool whole = false; // fast: the boundary bin is taken whole, so every key >= prefix is kept
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += NT) {
            sm.hist[i] = 0;
        }
        __syncthreads();
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
        if (fast) {
            // nearby scores share a few top-byte bins: one add per distinct bin per warp instead of up to 32
            for (int base = 0; base < nbs; base += NT) {
                const int b = base + tid;
                const uint32_t key = b < nbs ? keys[b] : 0;
                const bool on = b < nbs && (key & pmask) == prefix;
                const uint32_t bin = on ? (key >> shift) & 255u : 256u;
                const uint32_t grp = __match_any_sync(0xffffffffu, bin);
                if (on && lane == __ffs(grp) - 1) {
                    atomicAdd(&sm.hist[bin], (uint32_t) __popc(grp));
                }
            }
        } else
#endif // __match_any_sync needs Volta+; older archs always take the plain adds
        {
            for (int b = tid; b < nbs; b += NT) {
                const uint32_t key = keys[b];
                if ((key & pmask) == prefix) {
                    atomicAdd(&sm.hist[(key >> shift) & 255u], 1u);
                }
            }
        }
        __syncthreads();
        lsa_radix_scan<NT>(sm.hist, sm.warp_cnt, rem, &sm.digit, &sm.rem, &sm.whole);
        prefix |= sm.digit << shift;
        pmask  |= 255u << shift;
        rem     = sm.rem;
        // the last pass's whole bin = every key equal to the threshold is kept: no ordered tie walk either
        whole   = fast && sm.whole;
        if (whole) {
            break; // block-uniform (shared flag); hist is cleared after the scan's barrier next pass
        }
    }
    if (whole) {
        // keys above the boundary bin and the whole bin are kept: key >= prefix (lower bytes zero); prefix >= 1
        // because the k-th largest key is eligible (k <= number of eligible keys)
        for (int b = tid; b < nbs; b += NT) {
            const float v = keys[b] >= prefix ? 1.0f : 0.0f;
            for (int r = 0; r < n_out; ++r) {
                out[(size_t) r*nbs + b] = v;
            }
        }
        return;
    }
    const uint32_t thr     = prefix;
    const uint32_t need_eq = rem;

    if (tid == 0) {
        sm.run = 0;
    }
    for (int base = 0; base < nbs; base += NT) {
        const int b = base + tid;
        const uint32_t key = b < nbs ? keys[b] : 0;
        const bool eq = key == thr;
        const uint32_t bal = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) {
            sm.warp_cnt[wid] = __popc(bal);
        }
        __syncthreads();
        uint32_t before = sm.run, total = 0;
#pragma unroll
        for (int w = 0; w < NT/32; ++w) {
            before += w < wid ? sm.warp_cnt[w] : 0;
            total  += sm.warp_cnt[w];
        }
        before += __popc(bal & ((1u << lane) - 1u));
        if (b < nbs) {
            const float v = (key > thr || (eq && before < need_eq)) ? 1.0f : 0.0f;
            for (int r = 0; r < n_out; ++r) {
                out[(size_t) r*nbs + b] = v;
            }
        }
        __syncthreads();
        if (tid == 0) {
            sm.run += total;
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ uint32_t lsa_sel_key(float v) {
    v = v == 0.0f ? 0.0f : v; // -0 and +0 tie, as the float compare does on the CPU
    uint32_t u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return max(u, 1u);
}

// eligibility of block b for row t: outside the dense window and the sinks, and kept by the gate. cpos holds one
// position per block (cps = 1, compact) or per cell (cps = B, first cell of the block).
static __device__ __forceinline__ bool lsa_sel_elig(const float * __restrict__ cpos, const int cps, const float qp,
        const int B, const int window, const int sinks, const float * __restrict__ gate, const int gate_ld,
        const int gate_div, const int t, const int b) {
    const float p = cpos[(size_t) b*cps];
    const bool inwin = (p - qp) + ((float) window - 0.5f) > 0.0f;
    const bool insnk = -p + ((float) (sinks - B) + 0.5f) > 0.0f;
    const bool gated = gate && gate[(size_t) t*gate_ld + b/gate_div] <= 0.5f;
    return !inwin && !insnk && !gated;
}


// GGML_LSA_SEL_PRETHRESH: exact top-k of the block select op through a two-threshold prefilter. A sample of 1024 keys
// per row brackets the k-th largest key between hi and lo (z standard deviations of the sample rank); keys above hi are
// kept, keys in [lo, hi] go to a band that one CTA ranks exactly ((key, -index) composite, so ties go to the lower
// index), keys below lo are dropped. When the bracket misses (fewer than k keys >= lo, more than k above hi, band
// overflow) the row falls back on device to the full radix select over all its keys. Output identical to
// k_lsa_block_select. shared: 0 per row, 1 row-summed scores (shared = 2 is not handled here).
// sub8 != nullptr: the scores are the sub-page page scores computed inside the kernels (no score tensor).
void ggml_cuda_lsa_prethresh_select(ggml_backend_cuda_context & ctx, const float * S, const float * cpos, int cps,
        const float * qpos, float * out, int nbs, int T, int B, int window, int sinks, int kb, int shared,
        const float * gate, int gate_ld, int gate_div, bool fast, float z, const uint32_t * ps_sub8, int ps_ldw,
        const lsa_sub8_q * sub8);

// rows that took the exact fallback since the last call (test hook; synchronizes the stream)
uint32_t ggml_cuda_lsa_prethresh_fallbacks(cudaStream_t stream);
