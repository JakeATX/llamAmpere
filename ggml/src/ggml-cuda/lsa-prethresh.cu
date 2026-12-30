#include "lsa-prethresh.cuh"

#define LSA_PT_SAMPLES 1024 // sampled keys per row (one per thread of the threshold kernel)
#define LSA_PT_CHUNK   2048 // keys per classify CTA
#define LSA_PT_THREADS 256

struct lsa_pt_state {
    uint32_t lo, hi;         // band [lo, hi]; keys > hi are kept
    uint32_t n_el, c_hi, n_band;
    uint32_t pad[3];
};

static __device__ uint32_t g_lsa_pt_fallbacks = 0;

// precomputed scores S [nbs, T]; shared = 1: the row sum in the CPU op's order
struct lsa_pt_src_s {
    const float * S;
    int nbs, T, shared;
    __device__ __forceinline__ float operator()(const int t, const int b) const {
        if (shared && T > 1) {
            float v = 0.0f;
            for (int r = 0; r < T; ++r) {
                v += S[(size_t) r*nbs + b];
            }
            return v;
        }
        return S[(size_t) t*nbs + b];
    }
};

// sub-page page scores, computed here (same values as k_lsa_sub8_score)
struct lsa_pt_src_sub8 {
    const uint32_t * ps;
    int ldw, T, shared;
    lsa_sub8_q q;
    __device__ __forceinline__ float row(const int r, const int b) const {
        const int best = lsa_sub8_best((const uint4 *) (ps + (size_t) b*ldw), q.q8w + 16*r);
        return __fmul_rn((float) (best - q.qoff[r]), q.sf[r]);
    }
    __device__ __forceinline__ float operator()(const int t, const int b) const {
        if (shared && T > 1) {
            float v = 0.0f;
            for (int r = 0; r < T; ++r) {
                v += row(r, b);
            }
            return v;
        }
        return row(t, b);
    }
};

struct lsa_pt_elig {
    const float * cpos;
    const float * qpos;
    const float * gate;
    int cps, B, window, sinks, gate_ld, gate_div;
    __device__ __forceinline__ bool operator()(const int t, const int b) const {
        return lsa_sel_elig(cpos, cps, qpos[t], B, window, sinks, gate, gate_ld, gate_div, t, b);
    }
};

// stage 1: per row, sort the sampled keys (descending, bitonic) and place the band around the expected rank of the
// k-th largest key: rank k/n_el of the m eligible samples +- (z standard deviations + 2)
template <typename src_t>
static __global__ void __launch_bounds__(LSA_PT_SAMPLES/2) k_lsa_pt_sample(
        const src_t src, const lsa_pt_elig el, const int nbs, const int kb, const float z, lsa_pt_state * __restrict__ st) {
    __shared__ uint32_t s[LSA_PT_SAMPLES];
    const int t = blockIdx.x, tid = threadIdx.x;
    int m_own = 0;
#pragma unroll 1
    for (int e = 0; e < 2; ++e) {
        const int i = tid + e*(LSA_PT_SAMPLES/2);
        const int b = (int) (((long long) i*nbs)/LSA_PT_SAMPLES);
        const uint32_t key = el(t, b) ? lsa_sel_key(src(t, b)) : 0u;
        s[i] = key;
        m_own += key != 0;
    }
    const int m = __syncthreads_count(m_own > 0) + __syncthreads_count(m_own > 1);
    // bitonic sort, descending: thread p compares the pair (i, i | j) with bit j of i clear
    for (int k = 2; k <= LSA_PT_SAMPLES; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            const int o = i | j;
            const uint32_t x = s[i], y = s[o];
            const bool desc = (i & k) == 0;
            if (desc ? x < y : x > y) {
                s[i] = y;
                s[o] = x;
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        lsa_pt_state r = {};
        r.lo = 1u;
        r.hi = 0xffffffffu;
        if (m > 0) {
            const float n_est = (float) m*(float) nbs/(float) LSA_PT_SAMPLES;
            const float k_est = fminf((float) kb, n_est);
            const float p     = fminf(1.0f, k_est/n_est);
            const float pos   = p*(float) m;
            // the host passes a validated z; clamp again so no z or rounding can index s[] outside [0, m)
            const float zc    = isfinite(z) && z >= 0.0f ? fminf(z, 100.0f) : 0.0f;
            const float mrg   = zc*sqrtf((float) m*p*(1.0f - p)) + 2.0f;
            const int hi_i = (int) fminf(fmaxf(floorf(pos - mrg) - 1.0f, -1.0f), (float) (m - 1));
            const int lo_i = (int) fminf(fmaxf(ceilf(pos + mrg), 0.0f), (float) m);
            r.hi = hi_i >= 0 ? s[hi_i] : 0xffffffffu; // no sample clearly above: single threshold (band from lo up)
            r.lo = lo_i < m ? max(s[lo_i], 1u) : 1u;
        }
        st[t] = r;
    }
}

// stage 2: keys (kept for the fallback), keys > hi marked, band keys compacted (warp-aggregated append)
template <typename src_t>
static __global__ void __launch_bounds__(LSA_PT_THREADS) k_lsa_pt_classify(
        const src_t src, const lsa_pt_elig el, const int nbs, lsa_pt_state * __restrict__ st, uint32_t * __restrict__ gk,
        uint2 * __restrict__ band, const int cap, float * __restrict__ out) {
    __shared__ uint32_t s_el, s_hi;
    const int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    if (tid == 0) {
        s_el = 0;
        s_hi = 0;
    }
    __syncthreads();
    const uint32_t lo = st[t].lo, hi = st[t].hi;
    uint32_t n_el = 0, n_hi = 0;
    const int b0 = blockIdx.x*LSA_PT_CHUNK, b1 = min(b0 + LSA_PT_CHUNK, nbs);
    for (int base = b0; base < b1; base += LSA_PT_THREADS) {
        const int b = base + tid;
        uint32_t key = 0;
        if (b < b1) {
            key = el(t, b) ? lsa_sel_key(src(t, b)) : 0u;
            gk[(size_t) t*nbs + b]  = key;
            out[(size_t) t*nbs + b] = key > hi ? 1.0f : 0.0f;
            n_el += key != 0;
            n_hi += key > hi;
        }
        const bool inb = key >= lo && key <= hi && key != 0;
        const uint32_t bal = __ballot_sync(0xffffffffu, inb);
        if (bal) {
            uint32_t at = 0;
            if (lane == __ffs(bal) - 1) {
                at = atomicAdd(&st[t].n_band, (uint32_t) __popc(bal));
            }
            at = __shfl_sync(0xffffffffu, at, __ffs(bal) - 1) + __popc(bal & ((1u << lane) - 1u));
            if (inb && at < (uint32_t) cap) {
                band[(size_t) t*cap + at] = make_uint2(key, (uint32_t) b);
            }
        }
    }
    n_el = (uint32_t) warp_reduce_sum((int) n_el);
    n_hi = (uint32_t) warp_reduce_sum((int) n_hi);
    if (lane == 0) {
        atomicAdd(&s_el, n_el);
        atomicAdd(&s_hi, n_hi);
    }
    __syncthreads();
    if (tid == 0) {
        atomicAdd(&st[t].n_el, s_el);
        atomicAdd(&st[t].c_hi, s_hi);
    }
}

// stage 3: exact rank of the band, or the on-device fallback over all keys of the row
template <int NT>
static __global__ void __launch_bounds__(NT) k_lsa_pt_finish(
        const lsa_pt_state * __restrict__ st, const uint32_t * __restrict__ gk, const uint2 * __restrict__ band,
        const int cap, const int nbs, const int kb, const bool fast, float * __restrict__ out) {
    __shared__ lsa_sel_smem sm;
    const int t = blockIdx.x, tid = threadIdx.x;
    const lsa_pt_state r = st[t];
    const uint32_t k = min((uint32_t) kb, r.n_el);
    float * o = out + (size_t) t*nbs;
    if (k == 0) {
        return; // no eligible key: classify wrote zeros
    }
    const bool hit = k < r.n_el && r.c_hi <= k && k <= r.c_hi + r.n_band && r.n_band <= (uint32_t) cap;
    if (!hit) {
        if (tid == 0 && k < r.n_el) {
            atomicAdd(&g_lsa_pt_fallbacks, 1u);
        }
        lsa_sel_radix<NT>(gk + (size_t) t*nbs, nbs, r.n_el, (uint32_t) kb, fast, sm, o, 1);
        return;
    }
    uint32_t rem = k - r.c_hi;
    if (rem == 0) {
        return;
    }
    // composite key (key, ~index): unique, larger = better, so the last radix pass always takes its bin whole
    const uint2 * bd = band + (size_t) t*cap;
    const int n = (int) r.n_band;
    auto comp = [&](const int i) -> unsigned long long {
        const uint2 e = bd[i];
        return ((unsigned long long) e.x << 32) | (unsigned long long) (0xffffffffu - e.y);
    };
    unsigned long long prefix = 0, pmask = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += NT) {
            sm.hist[i] = 0;
        }
        __syncthreads();
        for (int i = tid; i < n; i += NT) {
            const unsigned long long c = comp(i);
            if ((c & pmask) == prefix) {
                atomicAdd(&sm.hist[(c >> shift) & 255u], 1u);
            }
        }
        __syncthreads();
        lsa_radix_scan<NT>(sm.hist, sm.warp_cnt, rem, &sm.digit, &sm.rem, &sm.whole);
        prefix |= (unsigned long long) sm.digit << shift;
        pmask  |= 255ull << shift;
        rem     = sm.rem;
        if (sm.whole) {
            break;
        }
    }
    for (int i = tid; i < n; i += NT) {
        if (comp(i) >= prefix) {
            o[bd[i].y] = 1.0f;
        }
    }
}

template <typename src_t>
static void lsa_pt_run(ggml_backend_cuda_context & ctx, const src_t & src, const lsa_pt_elig & el, float * out, int nbs,
        int T, int kb, bool fast, float z) {
    cudaStream_t stream = ctx.stream();
    const int cap = std::max(1024, nbs/4);
    ggml_cuda_pool_alloc<lsa_pt_state> st(ctx.pool(), T);
    ggml_cuda_pool_alloc<uint32_t>     gk(ctx.pool(), (size_t) nbs*T);
    ggml_cuda_pool_alloc<uint2>        band(ctx.pool(), (size_t) cap*T);
    k_lsa_pt_sample<src_t><<<T, LSA_PT_SAMPLES/2, 0, stream>>>(src, el, nbs, kb, z, st.get());
    CUDA_CHECK(cudaGetLastError());
    const dim3 grid((nbs + LSA_PT_CHUNK - 1)/LSA_PT_CHUNK, T);
    k_lsa_pt_classify<src_t><<<grid, LSA_PT_THREADS, 0, stream>>>(src, el, nbs, st.get(), gk.get(), band.get(), cap, out);
    CUDA_CHECK(cudaGetLastError());
    k_lsa_pt_finish<1024><<<T, 1024, 0, stream>>>(st.get(), gk.get(), band.get(), cap, nbs, kb, fast, out);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_lsa_prethresh_select(ggml_backend_cuda_context & ctx, const float * S, const float * cpos, int cps,
        const float * qpos, float * out, int nbs, int T, int B, int window, int sinks, int kb, int shared,
        const float * gate, int gate_ld, int gate_div, bool fast, float z, const uint32_t * ps_sub8, int ps_ldw,
        const lsa_sub8_q * sub8) {
    GGML_ASSERT(shared == 0 || shared == 1);
    const lsa_pt_elig el = { cpos, qpos, gate, cps, B, window, sinks, gate_ld, gate_div };
    if (sub8) {
        const lsa_pt_src_sub8 src = { ps_sub8, ps_ldw, T, shared, *sub8 };
        lsa_pt_run(ctx, src, el, out, nbs, T, kb, fast, z);
    } else {
        const lsa_pt_src_s src = { S, nbs, T, shared };
        lsa_pt_run(ctx, src, el, out, nbs, T, kb, fast, z);
    }
}

uint32_t ggml_cuda_lsa_prethresh_fallbacks(cudaStream_t stream) {
    uint32_t n = 0;
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpyFromSymbol(&n, g_lsa_pt_fallbacks, sizeof(n)));
    const uint32_t zero = 0;
    CUDA_CHECK(cudaMemcpyToSymbol(g_lsa_pt_fallbacks, &zero, sizeof(zero)));
    return n;
}
