// Fast SM 8.6 NVFP4 MoE multi-token kernels (bit-identical to nvfp4mt-kern.cuh).
// See nvfp4mt-fast.cuh for design summary.

#include "nvfp4mt-fast.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "nvfp4mt-kern.cuh"
#endif

#include <atomic>
#include <cstdlib>

namespace {

static int nvfp4mt_fast_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_NVFP4MT_FAST");
        return e && *e ? atoi(e) : 0;
    }();
    return m;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ uint64_t nvf_evict_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

template <bool EVICT>
static __device__ __forceinline__ void nvf_cp16(void * s, const void * g, const uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    if constexpr (EVICT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
            :: "r"(sa), "l"(g) : "memory");
#else
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
            :: "r"(sa), "l"(g), "l"(policy) : "memory");
#endif
    } else {
        GGML_UNUSED(policy);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
            :: "r"(sa), "l"(g) : "memory");
    }
#else
    GGML_UNUSED(policy);
    *(int4 *) s = *(const int4 *) g;
#endif
}

// Bit-exact branchless UE4M3 -> FP32 (verified 0 mismatches vs ggml_cuda_ue4m3_to_fp32 for all 0..255).
static __device__ __forceinline__ float nvf_ue4m3(const uint32_t x) {
    const uint32_t u = x & 0x7Fu;
    const float norm = __uint_as_float((u << 20) + 0x3B800000u);
    const float sub  = (float) u * (1.0f / 1024.0f);
    const float r    = (u < 8u) ? sub : norm;
    return (x == 0x7Fu) ? 0.0f : r;
}

static __device__ __forceinline__ nvfp4moe_hbd nvf_hb(const char * row, const int h) {
    const char * blk = row + 36 * (h >> 1);
    const uint32_t * cp = reinterpret_cast<const uint32_t *>(blk + 4 + 16 * (h & 1));
    const uint4 c = make_uint4(cp[0], cp[1], cp[2], cp[3]);
    const uint32_t sc = *reinterpret_cast<const uint16_t *>(blk + 2 * (h & 1));
    nvfp4moe_hbd r;
    const int2 a0 = nvfp4moe_lut(c.x, 0x03020100, 0x0C080604, 0xFDFEFF00, 0xF4F8FAFC);
    const int2 a1 = nvfp4moe_lut(c.y, 0x03020100, 0x0C080604, 0xFDFEFF00, 0xF4F8FAFC);
    const int2 b0 = nvfp4moe_lut(c.z, 0x03020100, 0x0C080604, 0xFDFEFF00, 0xF4F8FAFC);
    const int2 b1 = nvfp4moe_lut(c.w, 0x03020100, 0x0C080604, 0xFDFEFF00, 0xF4F8FAFC);
    r.v[0] = a0.x; r.v[1] = a0.y; r.v[2] = a1.x; r.v[3] = a1.y;
    r.v[4] = b0.x; r.v[5] = b0.y; r.v[6] = b1.x; r.v[7] = b1.y;
    r.da = nvf_ue4m3(sc & 0xFFu);
    r.db = nvf_ue4m3((sc >> 8) & 0xFFu);
    return r;
}

template <typename F>
static __device__ __forceinline__ void nvf_load_q8_h(int4 * lo, int4 * hi, half * d, const int n_rows, const int nb,
        const F & src_row) {
    for (int i = threadIdx.x; i < n_rows * nb; i += blockDim.x) {
        const int r = i / nb, b = i - r * nb;
        const block_q8_1 * src = src_row(r) + b;
        const int * q = (const int *) src->qs;
        lo[i] = make_int4(q[0], q[1], q[2], q[3]);
        hi[i] = make_int4(q[4], q[5], q[6], q[7]);
        d[i]  = __low2half(src->ds);
    }
}

template <int T, int NW, int FPW, int D, int NT, bool EVICT>
static __device__ __forceinline__ void nvf_gu_body(const nvfp4moe_params & P, char * myring, const int4 * xlo,
        const int4 * xhi, const half * xd, float * act_s, const float scale, const int fl0,
        const char * wg, const int fb, const uint64_t l2p) {
    constexpr int ROW = NVFP4MT_ROW_GU, NBK = 72, FC = NW * FPW;
    const int lane = threadIdx.x & 31, h = lane >> 4, j = lane & 15;
    for (int i = 0; i < FPW; ++i) {
        nvfp4mt_wait<D - 2>();
        __syncwarp();
        {
            const int n = i + D - 1;
            if (n < FPW) {
                const char * rg = wg + (int64_t) (fb + n) * P.gu_nb1;
                const char * ru = rg + (int64_t) P.F * P.gu_nb1;
                char * dst = myring + (n % D) * NVFP4MT_STEP;
                for (int c = lane; c < 2 * ROW / 16; c += 32) {
                    const int u = c >= ROW / 16, cc = c - u * (ROW / 16);
                    nvf_cp16<EVICT>(dst + u * ROW + cc * 16, (u ? ru : rg) + cc * 16, l2p);
                }
            }
            nvfp4mt_commit();
        }
        const char * row = myring + (i % D) * NVFP4MT_STEP + h * ROW;
        float acc[NT][2];
#pragma unroll
        for (int q = 0; q < 5; ++q) {
            const int hb = j + 16 * q;
            if (q < 4 || j < 8) {
                const nvfp4moe_hbd w = nvf_hb(row, hb);
#pragma unroll
                for (int m = 0; m < NT; ++m) {
                    const float p = nvfp4mt_dot(w, xlo[m * NBK + hb], xhi[m * NBK + hb], __half2float(xd[m * NBK + hb]));
                    if (q < 2) {
                        acc[m][q] = 0.0f + p;
                    } else {
                        acc[m][q & 1] += p;
                    }
                }
            }
        }
        float v[NT];
        int id[NT];
#pragma unroll
        for (int m = 0; m < NT; ++m) {
            v[m]  = acc[m][0] + acc[m][1];
            id[m] = m;
        }
        nvfp4mt_red<NT, 8>::run(v, id, lane);
        constexpr int NF = nvfp4mt_nf(NT, 8);
#pragma unroll
        for (int q = 0; q < NF; ++q) {
            const float mine  = P.s_gu ? v[q] * scale : v[q];
            const float other = __shfl_xor_sync(0xffffffff, mine, 16, 32);
            if (h == 0) {
                act_s[id[q] * FC + fl0 + i] = nvfp4moe_situ(mine, other, P.situ);
            }
        }
    }
}

template <int T, int NW, int FPW, int D, int MINB, bool EVICT>
static __global__ void __launch_bounds__(NW * 32, MINB) k_nvfp4mt_fast_gu(const nvfp4moe_params P) {
    constexpr int NBK = 72, FC = NW * FPW;
    static_assert(FC % 32 == 0 && D >= 2, "NVFP4MT fast gu tile");
    extern __shared__ __align__(16) char smem_mt[];
    int4  * xlo   = (int4 *) smem_mt;
    int4  * xhi   = xlo + T * NBK;
    char  * ring  = (char *) (xhi + T * NBK);
    float * act_s = (float *) (ring + NW * D * NVFP4MT_STEP);
    half  * xd    = (half *) (act_s + T * FC);

    int e;
    const uint64_t mem = nvfp4mt_members(P, e);
    if (!mem) {
        return;
    }
    const int n = __popcll((long long) mem);
    if (n > T) {
        __trap();
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int fl0 = warp * FPW, fb = blockIdx.x * FC + fl0;
    const char * wg = P.w_gu + e * P.gu_nb2;
    char * myring = ring + warp * D * NVFP4MT_STEP;
    const uint64_t l2p = EVICT ? nvf_evict_policy() : 0ull;
#pragma unroll
    for (int s = 0; s < D - 1; ++s) {
        if (s < FPW) {
            const char * rg = wg + (int64_t) (fb + s) * P.gu_nb1;
            const char * ru = rg + (int64_t) P.F * P.gu_nb1;
            char * dst = myring + s * NVFP4MT_STEP;
            for (int c = lane; c < 2 * NVFP4MT_ROW_GU / 16; c += 32) {
                const int u = c >= NVFP4MT_ROW_GU / 16, cc = c - u * (NVFP4MT_ROW_GU / 16);
                nvf_cp16<EVICT>(dst + u * NVFP4MT_ROW_GU + cc * 16, (u ? ru : rg) + cc * 16, l2p);
            }
        }
        nvfp4mt_commit();
    }
    const float scale = P.s_gu ? P.s_gu[e] : 1.0f;
    nvf_load_q8_h(xlo, xhi, xd, n, NBK, [&](const int r) { return P.xq + (nvfp4mt_slot(mem, r) >> 3) * NBK; });
    __syncthreads();
    switch (n) {
        case 1: nvf_gu_body<T, NW, FPW, D, 1, EVICT>(P, myring, xlo, xhi, xd, act_s, scale, fl0, wg, fb, l2p); break;
        case 2: if constexpr (T >= 2) nvf_gu_body<T, NW, FPW, D, 2, EVICT>(P, myring, xlo, xhi, xd, act_s, scale, fl0, wg, fb, l2p); break;
        case 3: if constexpr (T >= 3) nvf_gu_body<T, NW, FPW, D, 3, EVICT>(P, myring, xlo, xhi, xd, act_s, scale, fl0, wg, fb, l2p); break;
        case 4: if constexpr (T >= 4) nvf_gu_body<T, NW, FPW, D, 4, EVICT>(P, myring, xlo, xhi, xd, act_s, scale, fl0, wg, fb, l2p); break;
        case 5: if constexpr (T >= 5) nvf_gu_body<T, NW, FPW, D, 5, EVICT>(P, myring, xlo, xhi, xd, act_s, scale, fl0, wg, fb, l2p); break;
        case 6: if constexpr (T >= 6) nvf_gu_body<T, NW, FPW, D, 6, EVICT>(P, myring, xlo, xhi, xd, act_s, scale, fl0, wg, fb, l2p); break;
        case 7: if constexpr (T >= 7) nvf_gu_body<T, NW, FPW, D, 7, EVICT>(P, myring, xlo, xhi, xd, act_s, scale, fl0, wg, fb, l2p); break;
        default: if constexpr (T >= 8) nvf_gu_body<T, NW, FPW, D, 8, EVICT>(P, myring, xlo, xhi, xd, act_s, scale, fl0, wg, fb, l2p); break;
    }
    nvfp4mt_wait<0>();
    __syncthreads();
    const int nb_f = P.F / QK8_1;
    for (int b = warp; b < n * (FC / 32); b += NW) {
        const int m = b / (FC / 32), c = b - m * (FC / 32);
        const int s = nvfp4mt_slot(mem, m);
        nvfp4moe_quant_block(act_s[m * FC + 32 * c + lane],
            P.act + (int64_t) ((s >> 3) * P.n_used + (s & 7)) * nb_f + blockIdx.x * (FC / 32) + c, lane);
    }
}

template <int T, int NW, int SPW, int D, int NT, bool EVICT>
static __device__ __forceinline__ void nvf_dn_body(const nvfp4moe_params & P, char * myring, const int4 * alo,
        const int4 * ahi, const half * ad, const float scale, const char * wd, const int r0,
        const uint64_t mem, const uint64_t l2p) {
    constexpr int ROW = NVFP4MT_ROW_DN, NBF = 36;
    const int lane = threadIdx.x & 31, rq = lane >> 3, j = lane & 7;
    uint64_t sl_pack = 0;
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        sl_pack |= ((uint64_t) (uint32_t) nvfp4mt_slot(mem, m)) << (8 * m);
    }
    for (int i = 0; i < SPW; ++i) {
        nvfp4mt_wait<D - 2>();
        __syncwarp();
        {
            const int n = i + D - 1;
            if (n < SPW) {
                const char * src = wd + (int64_t) (r0 + 4 * n) * P.dn_nb1;
                char * dst = myring + (n % D) * NVFP4MT_STEP;
                for (int c = lane; c < NVFP4MT_STEP / 16; c += 32) {
                    nvf_cp16<EVICT>(dst + c * 16, src + c * 16, l2p);
                }
            }
            nvfp4mt_commit();
        }
        const char * row = myring + (i % D) * NVFP4MT_STEP + rq * ROW;
        float acc[NT][4];
#pragma unroll
        for (int q = 0; q < 5; ++q) {
            const int hb = q < 4 ? j + 8 * q : j + 32;
            if (q < 4 || j < 4) {
                const nvfp4moe_hbd w = nvf_hb(row, hb);
#pragma unroll
                for (int m = 0; m < NT; ++m) {
                    const float p = nvfp4mt_dot(w, alo[m * NBF + hb], ahi[m * NBF + hb], __half2float(ad[m * NBF + hb]));
                    if (q < 4) {
                        acc[m][q] = 0.0f + p;
                    } else {
                        acc[m][0] += p;
                    }
                }
            }
        }
        float v[NT];
        int id[NT];
#pragma unroll
        for (int m = 0; m < NT; ++m) {
            v[m]  = (acc[m][0] + acc[m][2]) + (acc[m][1] + acc[m][3]);
            id[m] = m;
        }
        nvfp4mt_red<NT, 4>::run(v, id, lane);
        constexpr int NF = nvfp4mt_nf(NT, 4);
        const int r = r0 + 4 * i + rq;
#pragma unroll
        for (int q = 0; q < NF; ++q) {
            const int s = (int) ((sl_pack >> (8 * id[q])) & 0xFFu);
            P.e_out[(int64_t) ((s >> 3) * P.n_used + (s & 7)) * P.K + r] = P.s_dn ? v[q] * scale : v[q];
        }
    }
}

template <int T, int NW, int SPW, int D, int MINB, bool EVICT>
static __global__ void __launch_bounds__(NW * 32, MINB) k_nvfp4mt_fast_dn(const nvfp4moe_params P) {
    constexpr int NBF = 36;
    static_assert(D >= 2, "NVFP4MT fast dn ring");
    extern __shared__ __align__(16) char smem_mt[];
    int4 * alo  = (int4 *) smem_mt;
    int4 * ahi  = alo + T * NBF;
    char * ring = (char *) (ahi + T * NBF);
    half * ad   = (half *) (ring + NW * D * NVFP4MT_STEP);

    int e;
    const uint64_t mem = nvfp4mt_members(P, e);
    if (!mem) {
        return;
    }
    const int n = __popcll((long long) mem);
    if (n > T) {
        __trap();
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * NW + warp) * SPW * 4;
    const char * wd = P.w_dn + e * P.dn_nb2;
    char * myring = ring + warp * D * NVFP4MT_STEP;
    const uint64_t l2p = EVICT ? nvf_evict_policy() : 0ull;
#pragma unroll
    for (int s = 0; s < D - 1; ++s) {
        if (s < SPW) {
            const char * src = wd + (int64_t) (r0 + 4 * s) * P.dn_nb1;
            char * dst = myring + s * NVFP4MT_STEP;
            for (int c = lane; c < NVFP4MT_STEP / 16; c += 32) {
                nvf_cp16<EVICT>(dst + c * 16, src + c * 16, l2p);
            }
        }
        nvfp4mt_commit();
    }
    const float scale = P.s_dn ? P.s_dn[e] : 1.0f;
    nvf_load_q8_h(alo, ahi, ad, n, NBF, [&](const int r) {
        const int s = nvfp4mt_slot(mem, r);
        return P.act + (int64_t) ((s >> 3) * P.n_used + (s & 7)) * NBF;
    });
    __syncthreads();
    switch (n) {
        case 1: nvf_dn_body<T, NW, SPW, D, 1, EVICT>(P, myring, alo, ahi, ad, scale, wd, r0, mem, l2p); break;
        case 2: if constexpr (T >= 2) nvf_dn_body<T, NW, SPW, D, 2, EVICT>(P, myring, alo, ahi, ad, scale, wd, r0, mem, l2p); break;
        case 3: if constexpr (T >= 3) nvf_dn_body<T, NW, SPW, D, 3, EVICT>(P, myring, alo, ahi, ad, scale, wd, r0, mem, l2p); break;
        case 4: if constexpr (T >= 4) nvf_dn_body<T, NW, SPW, D, 4, EVICT>(P, myring, alo, ahi, ad, scale, wd, r0, mem, l2p); break;
        case 5: if constexpr (T >= 5) nvf_dn_body<T, NW, SPW, D, 5, EVICT>(P, myring, alo, ahi, ad, scale, wd, r0, mem, l2p); break;
        case 6: if constexpr (T >= 6) nvf_dn_body<T, NW, SPW, D, 6, EVICT>(P, myring, alo, ahi, ad, scale, wd, r0, mem, l2p); break;
        case 7: if constexpr (T >= 7) nvf_dn_body<T, NW, SPW, D, 7, EVICT>(P, myring, alo, ahi, ad, scale, wd, r0, mem, l2p); break;
        default: if constexpr (T >= 8) nvf_dn_body<T, NW, SPW, D, 8, EVICT>(P, myring, alo, ahi, ad, scale, wd, r0, mem, l2p); break;
    }
    nvfp4mt_wait<0>();
}

template <int T, int NW, int FPW, int D>
static constexpr size_t nvf_gu_smem() {
    return (size_t) T * 72 * 32 + (size_t) NW * D * NVFP4MT_STEP + (size_t) T * NW * FPW * 4 + (size_t) T * 72 * 2;
}
template <int T, int NW, int SPW, int D>
static constexpr size_t nvf_dn_smem() {
    return (size_t) T * 36 * 32 + (size_t) NW * D * NVFP4MT_STEP + (size_t) T * 36 * 2;
}

template <int T, int D, int MINB_G, int MINB_D, bool EVICT>
static void nvf_launch_t(const nvfp4moe_params & P, cudaStream_t stream) {
    constexpr int NW = 4, FPW = 8, SPW = 8;
    constexpr size_t sg = nvf_gu_smem<T, NW, FPW, D>();
    constexpr size_t sd = nvf_dn_smem<T, NW, SPW, D>();
    static_assert(sg <= 99 * 1024 && sd <= 99 * 1024, "NVFP4MT fast shared memory");
    static bool init[GGML_CUDA_MAX_DEVICES] = {};
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (!init[dev]) {
        CUDA_CHECK(cudaFuncSetAttribute(k_nvfp4mt_fast_gu<T, NW, FPW, D, MINB_G, EVICT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sg));
        CUDA_CHECK(cudaFuncSetAttribute(k_nvfp4mt_fast_dn<T, NW, SPW, D, MINB_D, EVICT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sd));
        init[dev] = true;
    }
    k_nvfp4moe_xq<<<(T * (P.K / QK8_1) + 7) / 8, 256, 0, stream>>>(P);
    CUDA_CHECK(cudaGetLastError());
    k_nvfp4mt_fast_gu<T, NW, FPW, D, MINB_G, EVICT><<<dim3(P.F / (NW * FPW), T * P.n_used), NW * 32, sg, stream>>>(P);
    CUDA_CHECK(cudaGetLastError());
    k_nvfp4mt_fast_dn<T, NW, SPW, D, MINB_D, EVICT><<<dim3(P.K / (NW * SPW * 4), T * P.n_used), NW * 32, sd, stream>>>(P);
    CUDA_CHECK(cudaGetLastError());
}

#endif

} // namespace

bool ggml_cuda_nvfp4mt_fast_launch(const nvfp4moe_params & P, cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int mode = nvfp4mt_fast_mode();
    if (mode == 0) {
        return false;
    }
    static std::atomic_flag engaged = ATOMIC_FLAG_INIT;
    if (!engaged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("ENGAGED GGML_CUDA_NVFP4MT_FAST: k_nvfp4mt_fast first launch T=%d K=%d F=%d mode=%d\n",
            P.T, P.K, P.F, mode);
    }
    if (mode == 2) {
        switch (P.T) {
            case 1:  nvf_launch_t<1, 2, 3, 3, true>(P, stream); break;
            case 2:  nvf_launch_t<2, 3, 2, 2, true>(P, stream); break;
            case 3:  nvf_launch_t<3, 3, 2, 2, true>(P, stream); break;
            case 4:  nvf_launch_t<4, 3, 2, 2, true>(P, stream); break;
            case 5:  nvf_launch_t<5, 3, 2, 2, true>(P, stream); break;
            case 6:  nvf_launch_t<6, 2, 2, 3, true>(P, stream); break;
            case 7:  nvf_launch_t<7, 2, 2, 3, true>(P, stream); break;
            default: nvf_launch_t<8, 2, 2, 3, true>(P, stream); break;
        }
    } else if (mode == 3) {
        // D=2, 3 CTAs/SM, plain cp.async.cg (no L2::evict_first) for A/B
        switch (P.T) {
            case 1:  nvf_launch_t<1, 2, 3, 3, false>(P, stream); break;
            case 2:  nvf_launch_t<2, 2, 3, 3, false>(P, stream); break;
            case 3:  nvf_launch_t<3, 2, 3, 3, false>(P, stream); break;
            case 4:  nvf_launch_t<4, 2, 3, 3, false>(P, stream); break;
            case 5:  nvf_launch_t<5, 2, 3, 3, false>(P, stream); break;
            case 6:  nvf_launch_t<6, 2, 2, 3, false>(P, stream); break;
            case 7:  nvf_launch_t<7, 2, 2, 3, false>(P, stream); break;
            default: nvf_launch_t<8, 2, 2, 3, false>(P, stream); break;
        }
    } else {
        switch (P.T) {
            case 1:  nvf_launch_t<1, 2, 3, 3, true>(P, stream); break;
            case 2:  nvf_launch_t<2, 2, 3, 3, true>(P, stream); break;
            case 3:  nvf_launch_t<3, 2, 3, 3, true>(P, stream); break;
            case 4:  nvf_launch_t<4, 2, 3, 3, true>(P, stream); break;
            case 5:  nvf_launch_t<5, 2, 3, 3, true>(P, stream); break;
            case 6:  nvf_launch_t<6, 2, 2, 3, true>(P, stream); break;
            case 7:  nvf_launch_t<7, 2, 2, 3, true>(P, stream); break;
            default: nvf_launch_t<8, 2, 2, 3, true>(P, stream); break;
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(P, stream);
    return false;
#endif
}
