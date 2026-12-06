// fork NVMOEGRP: one-launch NVFP4 MoE for 9..32 tokens (see nvfp4mt-group.cuh / nvfp4mt-group-kern.cuh)
#include "nvfp4mt-group.cuh"
#include "nvfp4mt.cuh"

#include <atomic>
#include <cstdlib>

static std::atomic<int64_t> g_nvfp4mt_group_launches{0};

bool ggml_cuda_nvfp4mt_group_enabled() {
    // default ON (lossless: KLD 0.000000 at widths 10/20 on RC28); GGML_CUDA_NVFP4MT_GROUP=0 = kill switch (MTSPLIT or older path)
    static const bool on = [] { const char * e = getenv("GGML_CUDA_NVFP4MT_GROUP"); return e == nullptr || !*e || atoi(e) != 0; }();
    return on;
}

static int nvfp4mt_group_ncap() {
    static const int n = [] {
        const char * e = getenv("GGML_CUDA_NVFP4MT_GROUP_NCAP");
        const int v = e ? atoi(e) : 0;
        return v == 8 || v == 16 ? v : 10;
    }();
    return n;
}

int64_t ggml_cuda_nvfp4mt_group_count() {
    return g_nvfp4mt_group_launches.load(std::memory_order_relaxed);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "nvfp4mt-group-kern.cuh"

// gate_up as the T = 6..8 NVFP4MT kernels (4 warps x 8 features, ring depth 2), down as them (4 warps x 8 steps, depth 3)
template <int NCAP, bool CK>
static void nvfp4mg_launch_k(const nvfp4moe_params & P, cudaStream_t stream) {
    constexpr int NW = 4, FPW = 8, DG = 2, SPW = 8, DD = 3;
    constexpr size_t sg = nvfp4mg_gu_smem<NCAP, NW, FPW, DG, CK>(), sd = nvfp4mg_dn_smem<NCAP, NW, SPW, DD, CK>();
    static_assert(sg <= 99*1024 && sd <= 99*1024, "NVFP4MG shared memory");
    static bool init[GGML_CUDA_MAX_DEVICES] = {};  // the attribute is per device
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (!init[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(k_nvfp4mg_gu<NCAP, NW, FPW, DG, CK>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sg));
        CUDA_CHECK(cudaFuncSetAttribute(k_nvfp4mg_dn<NCAP, NW, SPW, DD, CK>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sd));
        init[dev] = true;
    }
    k_nvfp4moe_xq<<<(P.T*(P.K/QK8_1) + 7)/8, 256, 0, stream>>>(P);
    CUDA_CHECK(cudaGetLastError());
    k_nvfp4mg_gu<NCAP, NW, FPW, DG, CK><<<dim3(P.F/(NW*FPW), P.T*P.n_used), NW*32, sg, stream>>>(P);
    CUDA_CHECK(cudaGetLastError());
    k_nvfp4mg_dn<NCAP, NW, SPW, DD, CK><<<dim3(P.K/(NW*SPW*4), P.T*P.n_used), NW*32, sd, stream>>>(P);
    CUDA_CHECK(cudaGetLastError());
}

template <int NCAP>
static void nvfp4mg_launch_n(const nvfp4moe_params & P, cudaStream_t stream) {
    if (!ggml_cuda_lowbit_ink()) {
        nvfp4mg_launch_k<NCAP, true>(P, stream);  // GGML_CUDA_LOWBIT_INK=0: the cand scale path, as NVFP4MT
    } else {
        nvfp4mg_launch_k<NCAP, false>(P, stream);
    }
}

// the NVFP4MT accept rules (ggml_cuda_nvfp4mt_accepts) for 9..32 tokens
static bool nvfp4mg_accepts(const nvfp4moe_params & P) {
    return ggml_cuda_nvfp4mt_enabled() && ggml_cuda_nvfp4moe_gord() && ggml_cuda_nvfp4moe_exact() &&
        P.T >= 9 && P.T <= NVFP4MG_MAX_TOK && P.xq && !P.f32act && P.n_used == 8 && P.K == 2304 && P.F == 1152 &&
        P.gu_nb1 == NVFP4MT_ROW_GU && P.dn_nb1 == NVFP4MT_ROW_DN && P.gu_nb2 % 16 == 0 && P.dn_nb2 % 16 == 0 &&
        (uintptr_t) P.w_gu % 16 == 0 && (uintptr_t) P.w_dn % 16 == 0 && (uintptr_t) P.act % 4 == 0 && (uintptr_t) P.xq % 4 == 0;
}

bool ggml_cuda_nvfp4mt_group_launch(const nvfp4moe_params & P, cudaStream_t stream) {
    if (!ggml_cuda_nvfp4mt_group_enabled() || P.T <= 8 || P.T > NVFP4MG_MAX_TOK) {
        return false;
    }
    // engage check: WARN (llama-perplexity drops ggml INFO at default verbosity)
    static std::atomic<bool> said_on{false}, said_ref{false};
    if (!nvfp4mg_accepts(P)) {
        if (!said_ref.exchange(true)) {
            GGML_LOG_WARN("%s: NVFP4MT_GROUP refused T=%d (needs PREQ xq, q8 activations, NVFP4MT on, Inkling shapes); MTSPLIT or older path runs\n",
                __func__, P.T);
        }
        return false;
    }
    switch (nvfp4mt_group_ncap()) {
        case 8:  nvfp4mg_launch_n<8>(P, stream);  break;
        case 16: nvfp4mg_launch_n<16>(P, stream); break;
        default: nvfp4mg_launch_n<10>(P, stream); break;
    }
    g_nvfp4mt_group_launches.fetch_add(1, std::memory_order_relaxed);
    if (!said_on.exchange(true)) {
        GGML_LOG_WARN("%s: NVFP4MT_GROUP engaged: T=%d NVFP4 MoE rows in one launch pair (NCAP=%d)\n", __func__, P.T, nvfp4mt_group_ncap());
    }
    return true;
}
#else
bool ggml_cuda_nvfp4mt_group_launch(const nvfp4moe_params &, cudaStream_t) {
    return false;
}
#endif
