// INKNVFP4K: NVFP4 MoE decode launches (kernels in nvfp4moe-kern.cuh, graph matcher in ggml-cuda.cu)
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "nvfp4moe-kern.cuh"
#else
#include "nvfp4moe.cuh"
#endif

#include "nvfp4mt.cuh"
#include "nvfp4mt-group.cuh"
#include "nk-nvfp4-tc.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

bool ggml_cuda_lowbit_ink() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_LOWBIT_INK");
        // default off (cand kernel paths) until the lowbit in-kernel swaps pass their speed gate; GGML_CUDA_LOWBIT_INK=1 opts in
        const bool v = e && atoi(e) != 0;
        if (v) {
            fprintf(stderr, "[lowbit-ink-on] GGML_CUDA_LOWBIT_INK=1: NVFP4 MoE kernels use the in-kernel lowbit swaps (2a+2c, 3b)\n");
        }
        return v;
    }();
    return on;
}

bool ggml_cuda_nvfp4moe_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_NVFP4MOE"); return !e || atoi(e) != 0; }();
    return on;
}

int ggml_cuda_nvfp4moe_f32act() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_NVFP4MOE_ACT");
        return !e ? 0 : strcmp(e, "f32") == 0 ? 1 : strcmp(e, "f16") == 0 ? 2 : 0;
    }();
    return m;
}

// fork MTSPLIT: the <= 8-token NVFP4MT chunks for 9..32 tokens (ggml_cuda_nvfp4moe_launch). Default ON (lossless gate
// MTSPLIT-FLIP 11-29: KLD +0.000042, 2u warm tok/wall x1.14-1.19, 1u not slower). Kill switch GGML_CUDA_NVFP4MT_SPLIT=0
// (max tokens 8 by default, as the base); unset or any non-zero value = on.
bool ggml_cuda_nvfp4mt_split_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_NVFP4MT_SPLIT"); return !e || atoi(e) != 0; }();
    return on;
}

int ggml_cuda_nvfp4moe_max_tok() {
    // default 32 with MTSPLIT on (the verify batch of 2-4 users x 5 tokens stays on NVFP4MT instead of mul_mat_q), else 8
    static const int n = [] {
        const char * e = getenv("GGML_CUDA_NVFP4MOE_MAXT");
        // PREQ=0: no xq slot, so nvfp4mt_split_launch always refuses; keep T > 8 on mul_mat_q as with MTSPLIT off (ADVREV F4)
        // NVMOEGRP (default on, =0 off) also takes 9..32 tokens (with MTSPLIT off too)
        const bool split = (ggml_cuda_nvfp4mt_split_enabled() || ggml_cuda_nvfp4mt_group_enabled()) && ggml_cuda_nvfp4mt_enabled() && ggml_cuda_nvfp4moe_gord() &&
            ggml_cuda_nvfp4moe_exact() && ggml_cuda_nvfp4moe_preq();
        const int cap = split ? NVFP4MT_SPLIT_MAX_TOK : NVFP4MOE_MAX_TOK;
        const int v = e ? atoi(e) : split ? NVFP4MT_SPLIT_MAX_TOK : 8;
        return v < 1 ? 1 : v > cap ? cap : v;
    }();
    return n;
}

bool ggml_cuda_nvfp4moe_preq() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_NVFP4MOE_PREQ"); return !e || atoi(e) != 0; }();
    return on;
}

bool ggml_cuda_nvfp4moe_gord() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_NVFP4MOE_GORD"); return !e || atoi(e) != 0; }();
    return on;
}

bool ggml_cuda_nvfp4moe_exact() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_NVFP4MOE_EXACT"); return !e || atoi(e) != 0; }();
    return on;
}

bool ggml_cuda_nvfp4moe_supported(int cc, int64_t K, int64_t F, int64_t n_used) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(cc); GGML_UNUSED(K); GGML_UNUSED(F); GGML_UNUSED(n_used);
    return false;  // NVIDIA only (__byte_perm, 32-lane warps)
#else
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_HOPPER &&
           K == 2304 && F == 1152 && n_used == 8;
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int MAXM, bool GO, bool CK>
static void nvfp4moe_launch_mg(const nvfp4moe_params & P, cudaStream_t stream) {
    const dim3 grid_gu(P.F/32, P.T*P.n_used);
    const size_t smem_gu = MAXM*(P.K/QK8_1)*sizeof(block_q8_1);
    if constexpr (MAXM == 1) {
        k_nvfp4moe_gu1w<8, CK><<<dim3(P.F/64, P.T*P.n_used), 256, 0, stream>>>(P);
    } else if (P.xq) {
        k_nvfp4moe_xq<<<(P.T*(P.K/QK8_1) + 7)/8, 256, 0, stream>>>(P);
        CUDA_CHECK(cudaGetLastError());
        k_nvfp4moe_gu<MAXM, 9, true, GO, CK><<<grid_gu, 256, smem_gu, stream>>>(P);
    } else {
        k_nvfp4moe_gu<MAXM, 9, false, GO, CK><<<grid_gu, 256, smem_gu, stream>>>(P);
    }
    CUDA_CHECK(cudaGetLastError());
    if constexpr (MAXM == 1) {
        k_nvfp4moe_dn1<CK><<<P.K/8, 256, 0, stream>>>(P);
    } else {
        const dim3 grid_dn(P.K/64, P.T*P.n_used);
        k_nvfp4moe_dnm<MAXM, GO, CK><<<grid_dn, 256, MAXM*(P.F/QK8_1)*sizeof(block_q8_1), stream>>>(P);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int MAXM, bool CK>
static void nvfp4moe_launch_mk(const nvfp4moe_params & P, cudaStream_t stream) {
    if (MAXM > 1 && ggml_cuda_nvfp4moe_gord()) {
        nvfp4moe_launch_mg<MAXM, true, CK>(P, stream);
    } else {
        nvfp4moe_launch_mg<MAXM, false, CK>(P, stream);
    }
}

// GGML_CUDA_LOWBIT_INK=0: the cand kernels (CK = true)
template <int MAXM>
static void nvfp4moe_launch_m(const nvfp4moe_params & P, cudaStream_t stream) {
    if (!ggml_cuda_lowbit_ink()) {
        nvfp4moe_launch_mk<MAXM, true>(P, stream);
        return;
    }
    nvfp4moe_launch_mk<MAXM, false>(P, stream);
}

// T = 1 f16 / f32 activation kernels
template <bool CK>
static void nvfp4moe_launch_act(const nvfp4moe_params & P, cudaStream_t stream) {
    if (P.f32act == 2) {
        GGML_ASSERT(P.T == 1 && P.acth);
        k_nvfp4moe_gu1h<8, CK><<<dim3(P.F/64, P.n_used), 256, 0, stream>>>(P);
        CUDA_CHECK(cudaGetLastError());
        k_nvfp4moe_dn1h<CK><<<P.K/8, 256, 0, stream>>>(P);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    GGML_ASSERT(P.T == 1 && P.actf);
    k_nvfp4moe_gu1f<8, CK><<<dim3(P.F/64, P.n_used), 256, 0, stream>>>(P);
    CUDA_CHECK(cudaGetLastError());
    k_nvfp4moe_dn1f<CK><<<P.K/8, 256, 0, stream>>>(P);
    CUDA_CHECK(cudaGetLastError());
}

// rows [t0, t0 + tc) of a T-token call: x, ids, act, xq, e_out and out advance by t0 tokens; e_out only (the caller sums)
static nvfp4moe_params nvfp4moe_chunk(const nvfp4moe_params & P, int t0, int tc) {
    nvfp4moe_params C = P;
    C.T         = tc;
    C.write_sum = 0;  // T > 1: e_out only, the caller sums
    C.x         = P.x + (int64_t) t0*P.x_s2;
    C.ids       = P.ids + (int64_t) t0*P.ids_s1;
    C.rw        = P.rw ? P.rw + (int64_t) t0*P.rw_s2 : nullptr;
    C.act       = P.act + (int64_t) t0*P.n_used*(P.F/QK8_1);
    C.xq        = P.xq ? P.xq + (int64_t) t0*(P.K/QK8_1) : nullptr;
    C.e_out     = P.e_out + (int64_t) t0*P.n_used*P.K;
    C.out       = P.out ? P.out + (int64_t) t0*P.K : nullptr;
    C.actf      = nullptr;
    C.acth      = nullptr;
    return C;
}

// MTSPLIT: 9..32 tokens (the verify batch of several users) as balanced NVFP4MT launches of <= 8 tokens (10 -> 5 + 5,
// 20 -> 6 + 7 + 7) instead of mul_mat_q or the older 16-token kernel. A token's sums run in the same order as in a
// <= 8-token batch (GORD), so every token gets the same result it gets there. The weights of an expert that two chunks
// share are read twice (one user's 5 tokens per chunk: about one decode visit each).
static bool nvfp4mt_split_launch(const nvfp4moe_params & P, cudaStream_t stream) {
    if (!ggml_cuda_nvfp4mt_split_enabled() || P.T <= 8 || P.T > NVFP4MT_SPLIT_MAX_TOK) {
        return false;
    }
    // engage check (ADVREV F3): one line the first time a 9..32-token batch is split, one the first time it is refused.
    // WARN, not INFO: llama-perplexity (default verbosity) drops ggml INFO lines, so INFO hid the engage proof (MU2SLOT4)
    static std::atomic<bool> said_on{false}, said_ref{false};
    if (P.f32act || !P.xq) {
        if (!said_ref.exchange(true)) {
            GGML_LOG_WARN("%s: MTSPLIT refused T=%d: no PREQ xq slot or f32 activations (older 16-token kernel runs)\n", __func__, P.T);
        }
        return false;
    }
    const int nc = (P.T + 7)/8;
    nvfp4moe_params C[NVFP4MT_SPLIT_MAX_TOK/8];
    for (int c = 0, t0 = 0; c < nc; ++c) {
        const int tc = (P.T - t0)/(nc - c);
        C[c] = nvfp4moe_chunk(P, t0, tc);
        if (tc < 2 || !ggml_cuda_nvfp4mt_accepts(C[c])) {
            if (!said_ref.exchange(true)) {
                GGML_LOG_WARN("%s: MTSPLIT refused T=%d (chunk %d of %d, %d tokens): NVFP4MT does not accept it\n", __func__, P.T, c, nc, tc);
            }
            return false;
        }
        t0 += tc;
    }
    for (int c = 0; c < nc; ++c) {
        ggml_cuda_nvfp4mt_launch(C[c], stream);
    }
    if (!said_on.exchange(true)) {
        GGML_LOG_WARN("%s: MTSPLIT engaged: T=%d NVFP4 MoE rows as %d NVFP4MT launches of <= 8 tokens\n", __func__, P.T, nc);
    }
    return true;
}

void ggml_cuda_nvfp4moe_launch(const nvfp4moe_params & P, cudaStream_t stream) {
    GGML_ASSERT(P.T >= 1 && P.T <= NVFP4MT_SPLIT_MAX_TOK && P.n_used == 8 && P.K == 2304 && P.F == 1152);
    if (P.f32act) {
        if (!ggml_cuda_lowbit_ink()) {
            nvfp4moe_launch_act<true>(P, stream);
        } else {
            nvfp4moe_launch_act<false>(P, stream);
        }
        return;
    }
    if (ggml_cuda_nk_nvfp4_tc_launch(P, stream)) {
        return;  // NEONKERN: sm_86 int8 tensor-core NVFP4 MoE for T = 1..8 (GGML_CUDA_NK_NVFP4_TC=1)
    }
    if (P.T == 1) {
        if (!ggml_cuda_nvfp4mt_launch(P, stream)) {  // NVFP4MT at one token: only without write_sum (e_out, caller sums)
            nvfp4moe_launch_m<1>(P, stream);
        }
    } else if (ggml_cuda_nvfp4mt_launch(P, stream)) {
        return;  // NVFP4MT: 2..8 tokens, weights streamed once per visit
    } else if (ggml_cuda_nvfp4mt_group_launch(P, stream)) {
        return;  // NVMOEGRP (default on, GGML_CUDA_NVFP4MT_GROUP=0 off): 9..32 tokens in one launch pair, each expert's weights read once
    } else if (nvfp4mt_split_launch(P, stream)) {
        return;  // MTSPLIT: 9..32 tokens in <= 8-token NVFP4MT launches
    } else if (P.T > NVFP4MOE_MAX_TOK) {
        // past the older kernel's 16 tokens (only reached when the chunks were refused): <= 16-token halves of it
        const int h = (P.T + 1)/2;
        nvfp4moe_launch_m<16>(nvfp4moe_chunk(P, 0, h), stream);
        nvfp4moe_launch_m<16>(nvfp4moe_chunk(P, h, P.T - h), stream);
    } else if (ggml_cuda_nvfp4moe_exact() && P.T <= 8) {
        switch (P.T) {
            case 2: nvfp4moe_launch_m<2>(P, stream); break;
            case 3: nvfp4moe_launch_m<3>(P, stream); break;
            case 4: nvfp4moe_launch_m<4>(P, stream); break;
            case 5: nvfp4moe_launch_m<5>(P, stream); break;
            case 6: nvfp4moe_launch_m<6>(P, stream); break;
            case 7: nvfp4moe_launch_m<7>(P, stream); break;
            default: nvfp4moe_launch_m<8>(P, stream); break;
        }
    } else if (P.T <= 2) {
        nvfp4moe_launch_m<2>(P, stream);
    } else if (P.T <= 4) {
        nvfp4moe_launch_m<4>(P, stream);
    } else if (P.T <= 8) {
        nvfp4moe_launch_m<8>(P, stream);
    } else {
        nvfp4moe_launch_m<16>(P, stream);
    }
}
#else
void ggml_cuda_nvfp4moe_launch(const nvfp4moe_params &, cudaStream_t) {
    GGML_ABORT("NVFP4MOE: NVIDIA only");
}
#endif
