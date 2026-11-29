// INKTSPLIT A1: split-shard fused NVFP4 MoE decode/verify kernels and launcher.
// Reuses k_nvfp4moe_gu1w<4>, k_nvfp4moe_xq, k_nvfp4mt_gu, and k_nvfp4moe_gu from nvfp4moe-kern.cuh / nvfp4mt-kern.cuh.
// Adds runtime-F down kernels with a fused fixed-order (slot 0..7) weighted expert partial-sum epilogue.
#include "nvfp4moe-split.cuh"

#include <atomic>
#include <cstdint>
#include <cstdlib>

static std::atomic<int64_t> g_nvfp4moe_split_launches{0};

bool ggml_cuda_nvfp4moe_split_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NVFP4MOE_SPLIT");
        return e && atoi(e) != 0;
    }();
    return on;
}

int64_t ggml_cuda_nvfp4moe_split_count() {
    return g_nvfp4moe_split_launches.load(std::memory_order_relaxed);
}

bool ggml_cuda_nvfp4moe_split_supported(int cc, int64_t K, int64_t F, int64_t n_used) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(cc); GGML_UNUSED(K); GGML_UNUSED(F); GGML_UNUSED(n_used);
    return false;
#else
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_HOPPER &&
           K == 2304 && n_used == 8 && F >= 64 && F < 1152 && (F % 64 == 0);
#endif
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "nvfp4mt-kern.cuh"

// ---------------------------------------------------------------------------------------------------------------------
// T = 1 down + scale + fixed-order weighted expert sum for shard widths F % 64 == 0 (nb_f = F / 32 in 2..34).
// Grid K/8 = 288 CTAs, 256 threads (8 warps = 8 output rows; lane = 4*k + j, 4 lanes per expert slot k in 0..7).
// Dynamic SMEM: aq[8 * nb_f] block_q8_1 (always 16-byte multiple since 8 * 36 = 288 = 18 * 16).
template <int MAX_NHB, int MIN_BLOCKS>
static __global__ void __launch_bounds__(256, MIN_BLOCKS) k_nvfp4split_dn1(const nvfp4moe_params P) {
    extern __shared__ __align__(16) char smem_dn1[];
    __shared__ float ue4m3[256];
    block_q8_1 * aq = (block_q8_1 *) smem_dn1;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int k = lane >> 2, j = lane & 3;
    const int r = blockIdx.x * 8 + warp;
    const int nb_f = P.F / QK8_1;
    const int e = P.ids[k];

    const char * row = P.w_dn + (int64_t) e * P.dn_nb2 + (int64_t) r * P.dn_nb1;
    uint4 c[MAX_NHB];
    uint32_t sc[MAX_NHB];
#pragma unroll
    for (int m = 0; m < MAX_NHB; ++m) {
        const int hb = j + 4 * m;
        if (hb < nb_f) {
            nvfp4moe_load_hb(row, hb, c[m], sc[m]);
        }
    }
    const float scale = P.s_dn ? P.s_dn[e] : 1.0f;
    const float w = P.rw[k * P.rw_s1];

    ue4m3[tid] = ggml_cuda_ue4m3_to_fp32((uint8_t) tid);
    {
        const int n_v4 = (8 * nb_f * (int) sizeof(block_q8_1)) / 16;
        const uint4 * src = (const uint4 *) P.act;
        uint4 * dst = (uint4 *) aq;
        for (int i = tid; i < n_v4; i += 256) {
            dst[i] = src[i];
        }
    }
    __syncthreads();

    const uint32_t t0 = 0x03020100, t1 = 0x0C080604, t2 = 0xFDFEFF00, t3 = 0xF4F8FAFC;
    const block_q8_1 * ab = aq + k * nb_f;
    float p[MAX_NHB];
#pragma unroll
    for (int m = 0; m < MAX_NHB; ++m) {
        const int hb = j + 4 * m;
        if (hb < nb_f) {
            const block_q8_1 * yb = ab + hb;
            const int * q = (const int *) yb->qs;
            int qv[8];
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                qv[l] = q[l];
            }
            p[m] = nvfp4moe_hb_dot(c[m], sc[m], qv, __low2float(yb->ds), t0, t1, t2, t3, ue4m3); // CK=false: branchless UE4M3 (cand default)
        } else {
            p[m] = 0.0f;
        }
    }
    // Generic 32-lane MMVQ reduction order on nb_f half-blocks (lane l holds 0 + p[l] (+ p[l+32]), xor 16..1)
    float s[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    constexpr int S_LIM = MAX_NHB < 8 ? MAX_NHB : 8;
#pragma unroll
    for (int a = 0; a < S_LIM; ++a) {
        if (j + 4 * a < nb_f) {
            s[a] = 0.0f + p[a];
        }
    }
    if constexpr (MAX_NHB > 8) {
        if (j + 32 < nb_f) {
            s[0] += p[8];
        }
    }
    const float t16_0 = s[0] + s[4], t16_1 = s[1] + s[5], t16_2 = s[2] + s[6], t16_3 = s[3] + s[7];
    const float u0 = t16_0 + t16_2, u1 = t16_1 + t16_3;
    float v = u0 + u1;
    v += __shfl_xor_sync(0xffffffff, v, 2, 32);
    v += __shfl_xor_sync(0xffffffff, v, 1, 32);
    if (P.s_dn) {
        v *= scale;
    }
    // Fixed slot-0..7 weighted expert sum matching k_ink_moe_wsum: ((0+4)+(2+6)) + ((1+5)+(3+7))
    float x = 0.0f + __fmul_rn(v, w);
    x += __shfl_xor_sync(0xffffffff, x, 16, 32);  // k ^ 4
    x += __shfl_xor_sync(0xffffffff, x,  8, 32);  // k ^ 2
    x += __shfl_xor_sync(0xffffffff, x,  4, 32);  // k ^ 1
    if (lane == 0) {
        P.out[r] = x;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// T = 2..8 down + scale + fused fixed-order weighted expert sum for shard widths F % 64 == 0.
// Grid K/8 = 288 CTAs, 128 threads (4 warps). Each CTA owns 8 contiguous output rows across all unique routed experts;
// warps split the unique experts, streaming 4-row weight slabs (4 * dn_nb1 = (F/64)*144 B, always 16B aligned) through
// a 2-stage cp.async.cg ring while reading P.act through the 64 KB L1 cache. No per-expert [K, 8, T] write-back.
static constexpr int NVFP4SPLIT_SPART_STRIDE = 65;  // padded from 64 to avoid epilogue bank conflicts

static __device__ __forceinline__ float nvfp4split_hbd_dot_ldg(const nvfp4moe_hbd & w, const block_q8_1 * __restrict__ yb) {
    const int * __restrict__ q = (const int *) yb->qs;
    const uint16_t d8_u = __ldg((const uint16_t *) &yb->ds);
    const float d8 = __half2float(__ushort_as_half(d8_u));
    float sum = 0.0f;
    int sumi = ggml_cuda_dp4a(w.v[0], __ldg(q + 0), 0);
    sumi = ggml_cuda_dp4a(w.v[1], __ldg(q + 2), sumi);
    sumi = ggml_cuda_dp4a(w.v[2], __ldg(q + 1), sumi);
    sumi = ggml_cuda_dp4a(w.v[3], __ldg(q + 3), sumi);
    sum += (w.da * d8) * float(sumi);
    sumi = ggml_cuda_dp4a(w.v[4], __ldg(q + 4), 0);
    sumi = ggml_cuda_dp4a(w.v[5], __ldg(q + 6), sumi);
    sumi = ggml_cuda_dp4a(w.v[6], __ldg(q + 5), sumi);
    sumi = ggml_cuda_dp4a(w.v[7], __ldg(q + 7), sumi);
    sum += (w.db * d8) * float(sumi);
    return sum;
}

template <int NT, bool USE_CPASYNC>
static __device__ __forceinline__ void nvfp4split_dn_body(
        const nvfp4moe_params & P, const char * __restrict__ slab_or_wd, const float * __restrict__ ue,
        const float * __restrict__ s_rw, float * __restrict__ s_part, const int nb_f,
        const int r_base, const int sl, const float scale, const uint64_t mem) {
    const int lane = threadIdx.x & 31, rq = lane >> 3, j = lane & 7;
    int sl_idx[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        sl_idx[m] = nvfp4mt_slot(mem, m);
    }
    const char * row_ptr = USE_CPASYNC
        ? (slab_or_wd + (int64_t) rq * P.dn_nb1)
        : (slab_or_wd + (int64_t) (r_base + sl * 4 + rq) * P.dn_nb1);
    float acc[NT][4];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
    }
#pragma unroll
    for (int q = 0; q < 5; ++q) {
        if (q * 8 >= nb_f) {
            break;
        }
        const int hb = j + 8 * q;
        if (hb < nb_f) {
            nvfp4moe_hbd w;
            if constexpr (USE_CPASYNC) {
                w = nvfp4mt_hb(row_ptr, hb, ue);
            } else {
                const uint32_t t0 = 0x03020100, t1 = 0x0C080604, t2 = 0xFDFEFF00, t3 = 0xF4F8FAFC;
                uint4 wc;
                uint32_t wsc;
                nvfp4moe_load_hb(row_ptr, hb, wc, wsc);
                w = nvfp4moe_decode(wc, wsc, t0, t1, t2, t3, ue); // CK=false like nvfp4mt_hb above (ue unused)
            }
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                const float p = nvfp4split_hbd_dot_ldg(w, P.act + (int64_t) sl_idx[m] * nb_f + hb);
                if (q < 4) {
                    acc[m][q] = 0.0f + p;
                } else {
                    acc[m][0] += p;
                }
            }
        }
    }
    float v[NT];
    int   id[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        v[m]  = (acc[m][0] + acc[m][2]) + (acc[m][1] + acc[m][3]);  // generic xor 16, xor 8
        id[m] = m;
    }
    nvfp4mt_red<NT, 4>::run(v, id, lane);
    constexpr int NF = nvfp4mt_nf(NT, 4);
    static_assert(NF == 1, "NVFP4SPLIT dn: NT <= 8");
    const int my_id = id[0];
    int s = sl_idx[0];
#pragma unroll
    for (int m = 1; m < NT; ++m) {
        s = (my_id == m) ? sl_idx[m] : s;
    }
    const float val = P.s_dn ? (v[0] * scale) : v[0];
    const float weighted = 0.0f + __fmul_rn(val, s_rw[s]);
    const int r_loc = sl * 4 + rq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t peers = __match_any_sync(0xffffffff, (rq << 4) | my_id);
    if (lane == __ffs((int) peers) - 1) {
        s_part[r_loc * NVFP4SPLIT_SPART_STRIDE + s] = weighted;
    }
#else
    s_part[r_loc * NVFP4SPLIT_SPART_STRIDE + s] = weighted;
#endif
}

static __device__ __forceinline__ void nvfp4split_cp_slab(
        const nvfp4moe_params & P, const int * __restrict__ s_exp, char * __restrict__ myring,
        const int warp, const int lane, const int r_base, const int slab_bytes, const int st) {
    const int u_st  = warp + (st >> 1) * 4;
    const int sl_st = st & 1;
    const int e_st  = s_exp[u_st];
    const char * src = P.w_dn + (int64_t) e_st * P.dn_nb2 + (int64_t) (r_base + sl_st * 4) * P.dn_nb1;
    char * dst = myring + (st & 1) * slab_bytes;
    const int slab_v4 = slab_bytes >> 4;
    for (int c = lane; c < slab_v4; c += 32) {
        nvfp4mt_cp16(dst + c * 16, src + c * 16);
    }
}

template <int T, bool USE_CPASYNC>
static __global__ void __launch_bounds__(128, 4) k_nvfp4split_dn(const nvfp4moe_params P) {
    constexpr int NW = 4;
    constexpr int NS = T * 8;
    extern __shared__ __align__(16) char smem_sp[];
    __shared__ float    ue4m3[256];
    __shared__ float    s_part[8 * NVFP4SPLIT_SPART_STRIDE];
    __shared__ float    s_rw[64];
    __shared__ int      s_exp[64];
    __shared__ uint64_t s_mem[64];
    __shared__ int      s_n_uniq;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r_base = blockIdx.x * 8;
    const int nb_f = P.F / QK8_1;

    for (int i = tid; i < 256; i += 128) {
        ue4m3[i] = ggml_cuda_ue4m3_to_fp32((uint8_t) i);
    }
    for (int i = tid; i < 8 * NVFP4SPLIT_SPART_STRIDE; i += 128) {
        s_part[i] = 0.0f;
    }
    if (tid < NS) {
        s_rw[tid] = P.rw[(int64_t) (tid >> 3) * P.rw_s2 + (int64_t) (tid & 7) * P.rw_s1];
    }
    // Warp 0 deduplicates the T*8 <= 64 routing slots into unique (expert, member-mask) entries
    if (warp == 0) {
        const int a = lane, b = lane + 32;
        const int ea = a < NS ? P.ids[(int64_t) (a >> 3) * P.ids_s1 + (a & 7)] : -1;
        const int eb = b < NS ? P.ids[(int64_t) (b >> 3) * P.ids_s1 + (b & 7)] : -1;
        int u = 0;
        uint64_t rem = (NS == 64) ? ~0ull : ((1ull << NS) - 1ull);
        while (rem) {
            const int s0 = __ffsll((long long) rem) - 1;
            const int e  = __shfl_sync(0xffffffff, s0 < 32 ? ea : eb, s0 & 31);
            if (e < 0) {
                rem &= ~(1ull << s0);
                continue;
            }
            uint64_t m = ((uint64_t) __ballot_sync(0xffffffff, eb == e) << 32) |
                          (uint64_t) __ballot_sync(0xffffffff, ea == e);
            m &= rem;
            rem &= ~m;
            while (m) {
                uint64_t chunk = m;
                if (__popcll((unsigned long long) chunk) > T) {
                    chunk = 0;
                    uint64_t tmp = m;
                    for (int c = 0; c < T; ++c) {
                        const uint64_t bit = tmp & (~tmp + 1ull);
                        chunk |= bit;
                        tmp ^= bit;
                    }
                }
                if (lane == 0) {
                    s_exp[u] = e;
                    s_mem[u] = chunk;
                }
                ++u;
                m &= ~chunk;
            }
        }
        if (lane == 0) {
            s_n_uniq = u;
        }
    }
    __syncthreads();

    const int n_uniq = s_n_uniq;
    const int n_my = (n_uniq > warp) ? ((n_uniq - 1 - warp) / NW + 1) : 0;
    const int n_steps = n_my * 2;  // 2 slabs of 4 rows per unique expert
    const int slab_bytes = 4 * (int) P.dn_nb1;
    char * myring = USE_CPASYNC ? (smem_sp + warp * 2 * slab_bytes) : nullptr;

    if constexpr (USE_CPASYNC) {
        if (n_steps > 0) {
            nvfp4split_cp_slab(P, s_exp, myring, warp, lane, r_base, slab_bytes, 0);
        }
        nvfp4mt_commit();
    }

    for (int step = 0; step < n_steps; ++step) {
        if constexpr (USE_CPASYNC) {
            nvfp4mt_wait<0>();
            __syncwarp();
            if (step + 1 < n_steps) {
                nvfp4split_cp_slab(P, s_exp, myring, warp, lane, r_base, slab_bytes, step + 1);
            }
            nvfp4mt_commit();
        }
        const int u  = warp + (step >> 1) * NW;
        const int sl = step & 1;
        const int e  = s_exp[u];
        const uint64_t mem = s_mem[u];
        const int n_m = __popcll((unsigned long long) mem);
        const float scale = P.s_dn ? P.s_dn[e] : 1.0f;
        const char * ptr = USE_CPASYNC ? (myring + (step & 1) * slab_bytes) : (P.w_dn + (int64_t) e * P.dn_nb2);
        switch (n_m) {
            case 1: nvfp4split_dn_body<1, USE_CPASYNC>(P, ptr, ue4m3, s_rw, s_part, nb_f, r_base, sl, scale, mem); break;
            case 2: if constexpr (T >= 2) nvfp4split_dn_body<2, USE_CPASYNC>(P, ptr, ue4m3, s_rw, s_part, nb_f, r_base, sl, scale, mem); break;
            case 3: if constexpr (T >= 3) nvfp4split_dn_body<3, USE_CPASYNC>(P, ptr, ue4m3, s_rw, s_part, nb_f, r_base, sl, scale, mem); break;
            case 4: if constexpr (T >= 4) nvfp4split_dn_body<4, USE_CPASYNC>(P, ptr, ue4m3, s_rw, s_part, nb_f, r_base, sl, scale, mem); break;
            case 5: if constexpr (T >= 5) nvfp4split_dn_body<5, USE_CPASYNC>(P, ptr, ue4m3, s_rw, s_part, nb_f, r_base, sl, scale, mem); break;
            case 6: if constexpr (T >= 6) nvfp4split_dn_body<6, USE_CPASYNC>(P, ptr, ue4m3, s_rw, s_part, nb_f, r_base, sl, scale, mem); break;
            case 7: if constexpr (T >= 7) nvfp4split_dn_body<7, USE_CPASYNC>(P, ptr, ue4m3, s_rw, s_part, nb_f, r_base, sl, scale, mem); break;
            default: if constexpr (T >= 8) nvfp4split_dn_body<8, USE_CPASYNC>(P, ptr, ue4m3, s_rw, s_part, nb_f, r_base, sl, scale, mem); break;
        }
    }
    if constexpr (USE_CPASYNC) {
        nvfp4mt_wait<0>();
    }
    __syncthreads();

    // Fixed slot-0..7 weighted expert sum matching k_ink_moe_wsum: ((0+4)+(2+6)) + ((1+5)+(3+7))
    if (tid < NS) {
        const int r_loc = tid & 7;
        const int t     = tid >> 3;
        const float * p = s_part + r_loc * NVFP4SPLIT_SPART_STRIDE + t * 8;
        const float a0 = p[0] + p[4];
        const float a1 = p[1] + p[5];
        const float a2 = p[2] + p[6];
        const float a3 = p[3] + p[7];
        P.out[(int64_t) t * P.K + r_base + r_loc] = (a0 + a2) + (a1 + a3);
    }
}

template <int T, int D_GU>
static void nvfp4moe_split_launch_mt(const nvfp4moe_params & P, int device, cudaStream_t stream) {
    constexpr size_t sg = nvfp4mt_gu_smem<T, 4, 8, D_GU>();
    static_assert(sg <= 99 * 1024, "NVFP4MOE_SPLIT gu shared memory");
    const bool gu_cp = (uintptr_t) P.w_gu % 16 == 0 && P.gu_nb2 % 16 == 0;
    const bool dn_cp = (uintptr_t) P.w_dn % 16 == 0 && P.dn_nb2 % 16 == 0;

    static std::atomic<uint64_t> init_mask{0};
    const uint64_t dev_bit = (device >= 0 && device < 64) ? (uint64_t(1) << device) : 0;
    if (dev_bit && (init_mask.load(std::memory_order_relaxed) & dev_bit) == 0) {
        CUDA_CHECK(cudaFuncSetAttribute(k_nvfp4mt_gu<T, 4, 8, D_GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sg));
        if (cudaFuncSetAttribute(k_nvfp4mt_gu<T, 4, 8, D_GU>, cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
            (void) cudaGetLastError();
        }
        // 50% carveout (64 KB SMEM + 64 KB L1 on sm_86): fits 4 CTAs/SM for Fl <= 640 and keeps all P.act in L1
        if (cudaFuncSetAttribute(k_nvfp4split_dn<T, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 50) != cudaSuccess) {
            (void) cudaGetLastError();
        }
        init_mask.fetch_or(dev_bit, std::memory_order_relaxed);
    }

    k_nvfp4moe_xq<<<(T * (P.K / QK8_1) + 7) / 8, 256, 0, stream>>>(P);
    CUDA_CHECK(cudaGetLastError());
    if (gu_cp) {
        k_nvfp4mt_gu<T, 4, 8, D_GU><<<dim3(P.F / 32, T * P.n_used), 128, sg, stream>>>(P);
    } else {
        const size_t smem_gu_fb = (size_t) T * (P.K / QK8_1) * sizeof(block_q8_1);
        k_nvfp4moe_gu<T, 9, true, true><<<dim3(P.F / 32, T * P.n_used), 256, smem_gu_fb, stream>>>(P);
    }
    CUDA_CHECK(cudaGetLastError());
    if (dn_cp) {
        const size_t smem_dn = (size_t) (4 * 2 * 4 * P.dn_nb1);
        k_nvfp4split_dn<T, true><<<P.K / 8, 128, smem_dn, stream>>>(P);
    } else {
        k_nvfp4split_dn<T, false><<<P.K / 8, 128, 0, stream>>>(P);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void nvfp4moe_split_launch_le8(const nvfp4moe_params & P, int device, cudaStream_t stream) {
    if (P.T == 1) {
        k_nvfp4moe_gu1w<4><<<dim3(P.F / 32, P.n_used), 256, 0, stream>>>(P);
        CUDA_CHECK(cudaGetLastError());
        const int nb_f = P.F / QK8_1;
        const size_t smem_dn1 = (size_t) (8 * nb_f) * sizeof(block_q8_1);
        if (nb_f <= 20) {
            k_nvfp4split_dn1<5, 4><<<P.K / 8, 256, smem_dn1, stream>>>(P);
        } else {
            k_nvfp4split_dn1<9, 2><<<P.K / 8, 256, smem_dn1, stream>>>(P);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    switch (P.T) {
        case 2: nvfp4moe_split_launch_mt<2, 3>(P, device, stream); break;
        case 3: nvfp4moe_split_launch_mt<3, 3>(P, device, stream); break;
        case 4: nvfp4moe_split_launch_mt<4, 3>(P, device, stream); break;
        case 5: nvfp4moe_split_launch_mt<5, 3>(P, device, stream); break;
        case 6: nvfp4moe_split_launch_mt<6, 2>(P, device, stream); break;
        case 7: nvfp4moe_split_launch_mt<7, 2>(P, device, stream); break;
        default: nvfp4moe_split_launch_mt<8, 2>(P, device, stream); break;
    }
}

void ggml_cuda_nvfp4moe_split_launch(ggml_backend_cuda_context & ctx, const nvfp4moe_params & P, bool out_alias_inputs) {
    GGML_ASSERT(P.T >= 1 && P.T <= NVFP4MT_SPLIT_MAX_TOK && P.n_used == 8 && P.K == 2304 &&
                P.F >= 64 && P.F < 1152 && (P.F % 64 == 0));
    cudaStream_t stream = ctx.stream();
    const int nc = (P.T + 7) / 8;
    const int max_tc = (P.T + nc - 1) / nc;

    ggml_cuda_pool_alloc<block_q8_1> scratch_act(ctx.pool(), (size_t) max_tc * P.n_used * (P.F / QK8_1));
    ggml_cuda_pool_alloc<block_q8_1> scratch_xq(ctx.pool());
    if (P.T > 1) {
        scratch_xq.alloc((size_t) max_tc * (P.K / QK8_1));
    }
    ggml_cuda_pool_alloc<float> scratch_out(ctx.pool());
    float * out_dst = P.out;
    if (out_alias_inputs) {
        scratch_out.alloc((size_t) P.K * P.T);
        out_dst = scratch_out.get();
    }

    for (int c = 0, t0 = 0; c < nc; ++c) {
        const int tc = (P.T - t0) / (nc - c);
        nvfp4moe_params C = P;
        C.T         = tc;
        C.write_sum = 1;
        C.x         = P.x + (int64_t) t0 * P.x_s2;
        C.ids       = P.ids + (int64_t) t0 * P.ids_s1;
        C.rw        = P.rw + (int64_t) t0 * P.rw_s2;
        C.act       = scratch_act.get();
        C.xq        = tc > 1 ? scratch_xq.get() : nullptr;
        C.e_out     = nullptr;
        C.out       = out_dst + (int64_t) t0 * P.K;
        C.actf      = nullptr;
        C.acth      = nullptr;
        C.f32act    = 0;
        nvfp4moe_split_launch_le8(C, ctx.device, stream);
        t0 += tc;
    }

    if (out_alias_inputs) {
        CUDA_CHECK(cudaMemcpyAsync(P.out, out_dst, (size_t) P.K * P.T * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    if (g_nvfp4moe_split_launches.fetch_add(1, std::memory_order_relaxed) == 0) {
        GGML_LOG_WARN("%s: [INKTSPLIT] A1 nvfp4moe_split engaged (K=%d, F=%d, n_used=%d, T=%d, dev=%d)\n",
                __func__, P.K, P.F, P.n_used, P.T, ctx.device);
    }
}
#else
void ggml_cuda_nvfp4moe_split_launch(ggml_backend_cuda_context &, const nvfp4moe_params &, bool) {
    GGML_ABORT("NVFP4MOE_SPLIT: NVIDIA only");
}
#endif
