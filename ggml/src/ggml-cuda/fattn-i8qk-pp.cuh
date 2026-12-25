// [#210] I8QK attention with two ping-ponging warp groups: kernel, host side, flag and dispatch hook.
// Included by fattn-i8qk.cu after i8qk_launch_attn (it uses that file's helpers, i8qk_smem and launch arguments).
//
// GGML_CUDA_FA_I8QK_PP: default ON (bit-identical, prefill +3.9% on the 24 GB gate); GGML_CUDA_FA_I8QK_PP=0 = kill switch
// (the base kernel); =1 or unset = ping-pong kernel. Only the exact value "0" turns it off (house style, as
// GGML_CUDA_FA_SPARSE_FIRST): an empty value, "false", "off" or "00" all leave the ping-pong kernel ON.
//
// Warps 0-3 (group 0, query rows 0-63) lead and warps 4-7 (group 1, rows 64-127) trail by about one softmax, so one
// group's softmax runs under the other group's Q.K / P.V MMAs. K_j and V_j keep one shared buffer each and the groups
// hand them over with named barriers (bar.arrive by the signaling side, bar.sync by the waiting side); group 1 issues
// every cp.async inside the loop because it is the last reader of each buffer:
//
//   group 0, tile j:  [sync KFULL] QK_j [arrive KFREE] softmax_j [sync VFULL] PV_j [arrive VFREE]
//   group 1, tile j:  QK_j wait(V_j) [arrive VFULL] [sync KFREE] load K_jn softmax_j wait(K_jn) [arrive KFULL]
//                     PV_j [sync VFREE] load V_jn
//
// Group 1's bar.sync(VFREE, 256) sits between wait(K_jn) and the next iteration's QK_jn, making K_jn / Kss_jn visible
// to all threads of group 1 without an extra intra-group barrier before PV_j. Every row executes i8qk_flash_attn's
// exact math in the exact same order (Q quantization, per-group S = Q.K MMAs and dequantization, mask, online softmax,
// PV16 / f32 P.V MMAs, epilogue), so the output is bit-identical to i8qk_flash_attn<D, PV16, NS, false, false>.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifndef I8QK_PP_KERNEL
#define I8QK_PP_KERNEL 1
#endif

#define I8QK_BAR_KFULL 1
#define I8QK_BAR_KFREE 2
#define I8QK_BAR_VFULL 3
#define I8QK_BAR_VFREE 4
#define I8QK_BAR_START 5

static __device__ __forceinline__ void i8qk_bar_sync(const int id, const int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory");
#else
    GGML_UNUSED(id); GGML_UNUSED(n);
#endif
}

static __device__ __forceinline__ void i8qk_bar_arrive(const int id, const int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory");
#else
    GGML_UNUSED(id); GGML_UNUSED(n);
#endif
}

static bool ggml_cuda_fattn_i8qk_pp() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_FA_I8QK_PP");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0'); // default on; only exact "0" turns it off (empty/false/off = on)
    }();
    return v;
}

static std::atomic<uint64_t> g_i8qk_pp_fires{0};
extern "C" GGML_BACKEND_API uint64_t ggml_cuda_fattn_i8qk_pp_fire_count(void) {
    return g_i8qk_pp_fires.load(std::memory_order_relaxed);
}

#if !I8QK_PP_KERNEL
// not a template: one notice per process, whatever the number of <D, PV16, NS> instantiations
static void i8qk_pp_no_kernel_notice() {
    static std::atomic<bool> told{false};
    if (!told.exchange(true)) {
        GGML_LOG_WARN("%s: GGML_CUDA_FA_I8QK_PP on but the ping-pong kernel is not built in (I8QK_PP_KERNEL=0): base kernel runs\n", __func__);
    }
}
#endif

// Ping-pong warp-group attention kernel; exact same parameter list, smem layout and launch bounds as i8qk_flash_attn.
// Host-enforced scope: n_kv % I8QK_BN == 0, mask_ne2 == 1, sinks == nullptr, lse == nullptr, Q2L = false, KBF = false.
// SEG: the key tiles are split into nblk ranges, one block each (blockIdx.z). dst then takes the undivided sums of P.V [D, heads, n_q, nblk] and
// lse (as float2) the log2 row maximum and the row sum of P [heads, n_q, nblk]; amp_fa_merge (amp-fa-kernel.cuh) puts them together.
template <int D, bool PV16, int NS, bool SEG>
__launch_bounds__(I8QK_NW*WARP_SIZE, 1)
static __global__ void i8qk_flash_attn_pp(
        const char * __restrict__ Q, const int64_t q_nb1, const int64_t q_nb2,
        const int8_t * __restrict__ Kq, const float * __restrict__ Ksc,
        const char * __restrict__ V, const int64_t v_nb1, const int64_t v_nb2,
        const half * __restrict__ mask, const int64_t mask_s1, const int64_t mask_nb2, const int mask_ne2,
        const uint8_t * __restrict__ flags, const int n_qtiles, const int n_ktiles,
        float * __restrict__ dst, const int64_t dst_s_head, const int64_t dst_s_q,
        const float * __restrict__ sinks, float * __restrict__ lse, const int64_t lse_s_q,
        const int head0, const int n_q, const int n_kv, const int n_kv_pad, const int gqa, const float scale_log2,
        const float * __restrict__ kmean, const int blk_tiles, const int nblk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(I8QK_NW == 8, "i8qk pp: two groups of 4 warps");
    static_assert(NS == 1 || NS == D/128, "i8qk pp: NS must be 1 or D/128");
    constexpr int GT     = i8qk_nthreads/2; // 128 threads per warp group
    constexpr int KS_PER = (D/32)/NS;       // k32 steps per scale group
    static_assert(I8QK_BN*NS/4 <= GT, "i8qk pp: K scales must fit in one warp group");

    GGML_UNUSED_VARS(mask_nb2, mask_ne2, n_qtiles, sinks, lse, lse_s_q, head0, kmean, blk_tiles, nblk);
    int j_begin = 0, j_end = n_ktiles;
    if constexpr (SEG) {
        j_begin = (int) ((int64_t) n_ktiles*blockIdx.z/nblk);
        j_end   = (int) ((int64_t) n_ktiles*(blockIdx.z + 1)/nblk);
    }

    using L = i8qk_smem<D, NS>;
    extern __shared__ __align__(16) char smem[];
    int8_t * Qs  = (int8_t *) (smem + L::q_off);
    int8_t * Ks  = (int8_t *) (smem + L::k_off);
    char   * Vs  =            (smem + L::v_off);
    float  * Kss = (float  *) (smem + L::ks_off);
    float  * Qss = (float  *) (smem + L::qs_off);

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int grp  = warp / (I8QK_NW/2); // warp-uniform: 0 = warps 0-3, 1 = warps 4-7
    const int gtid = tid % GT;
    const int g    = lane / 4;
    const int t    = lane % 4;
    const int qt   = blockIdx.x;
    const int h    = blockIdx.y;
    const int kvh  = h / gqa;
    const int q0   = qt*I8QK_BM;

    const uint8_t * fl    = flags + (size_t) qt*n_ktiles;
    const int8_t  * Kq_h  = Kq  + (size_t) kvh*n_kv*D;
    const float   * Ksc_h = Ksc + (size_t) kvh*n_kv_pad*NS;
    const char    * V_h   = V   + kvh*v_nb2;

    // Whole 64-key KV tiles (n_kv % I8QK_BN == 0): prologue uses all 256 threads, loop uses group 1 (128 threads).
    auto load_K = [&](const int j, const int i0, const int nthr) {
        constexpr int chunks_row = D/16;
        const int k_base = j*I8QK_BN;
        for (int i = i0; i < I8QK_BN*chunks_row; i += nthr) {
            const int row = i / chunks_row;
            const int c   = i % chunks_row;
            i8qk_cp_async_16(Ks + row*L::k_stride + c*16, Kq_h + ((size_t) k_base + row)*D + c*16);
        }
        if (i0 < I8QK_BN*NS/4) {
            i8qk_cp_async_16(Kss + i0*4, Ksc_h + (size_t) j*I8QK_BN*NS + i0*4);
        }
    };
    auto load_V = [&](const int j, const int i0, const int nthr) {
        constexpr int chunks_row = 2*D/16;
        const int k_base = j*I8QK_BN;
        for (int i = i0; i < I8QK_BN*chunks_row; i += nthr) {
            const int row = i / chunks_row;
            const int c   = i % chunks_row;
            i8qk_cp_async_16(Vs + row*L::v_stride + c*16, V_h + ((int64_t) k_base + row)*v_nb1 + c*16);
        }
    };
    auto next_tile = [&](int j) {
        for (++j; j < j_end; ++j) {
            if (fl[j] != 0) {
                return j;
            }
        }
        return -1;
    };

    int j = next_tile(j_begin - 1);
    if (j >= 0) {
        load_K(j, tid, i8qk_nthreads);
        load_V(j, tid, i8qk_nthreads);
    }
    i8qk_cp_async_commit();

    const int8_t * Qw = Qs + (warp*16)*L::q_stride;
    const int lrow = lane % 8;
    const int lmat = lane / 8;

    // Q tile -> int8 rows in shared memory, NS f32 scales per row (matches i8qk_flash_attn bit-for-bit).
    for (int r = 0; r < 16; ++r) {
        const int row = warp*16 + r;
        const int q   = q0 + row;
        float4 x[D/128];
        float amax[D/128];
#pragma unroll
        for (int i = 0; i < D/128; ++i) {
            amax[i] = 0.0f;
        }
        if (q < n_q) {
            const float * Qr = (const float *) (Q + q*q_nb1 + h*q_nb2);
#pragma unroll
            for (int i = 0; i < D/128; ++i) {
                x[i] = *(const float4 *) (Qr + i*128 + lane*4);
                amax[NS == 1 ? 0 : i] = fmaxf(amax[NS == 1 ? 0 : i],
                    fmaxf(fmaxf(fabsf(x[i].x), fabsf(x[i].y)), fmaxf(fabsf(x[i].z), fabsf(x[i].w))));
            }
        } else {
#pragma unroll
            for (int i = 0; i < D/128; ++i) {
                x[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
#pragma unroll
        for (int i = 0; i < NS; ++i) {
#pragma unroll
            for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
                amax[i] = fmaxf(amax[i], __shfl_xor_sync(0xFFFFFFFF, amax[i], o));
            }
        }
#pragma unroll
        for (int i = 0; i < D/128; ++i) {
            const float am  = amax[NS == 1 ? 0 : i];
            const float inv = am > 0.0f ? 127.0f/am : 0.0f;
            const uint32_t pk = i8qk_pack_s8(i8qk_q8(x[i].x, inv), i8qk_q8(x[i].y, inv), i8qk_q8(x[i].z, inv), i8qk_q8(x[i].w, inv));
            *(uint32_t *) (Qs + row*L::q_stride + i*128 + lane*4) = pk;
        }
#pragma unroll
        for (int i = 0; i < NS; ++i) {
            if (lane == i) {
                Qss[row*NS + i] = (amax[i]/127.0f)*scale_log2;
            }
        }
    }
    i8qk_cp_async_wait<0>();
    __syncthreads(); // Q, K_j0, V_j0 landed

    float sq0[NS], sq1[NS];
#pragma unroll
    for (int i = 0; i < NS; ++i) {
        sq0[i] = Qss[(warp*16 + g)*NS + i];
        sq1[i] = Qss[(warp*16 + g + 8)*NS + i];
    }

    float    O  [PV16 ? 1 : D/8][4];
    uint32_t O16[PV16 ? D/8 : 1][2];
    GGML_UNUSED(O); GGML_UNUSED(O16);
    if constexpr (PV16) {
#pragma unroll
        for (int i = 0; i < D/8; ++i) {
            O16[i][0] = O16[i][1] = 0u;
        }
    } else {
#pragma unroll
        for (int i = 0; i < D/8; ++i) {
            O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.0f;
        }
    }
    float m0 = -INFINITY, m1 = -INFINITY; // running row max (log2 domain), rows g and g + 8
    float l0 = 0.0f,      l1 = 0.0f;      // per-thread partial row sums

    bool first = true;
    while (j >= 0) {
        const int jn = next_tile(j);
        const uint8_t flag = fl[j];

        if (grp == 0) {
            if (!first) {
                i8qk_bar_sync(I8QK_BAR_KFULL, i8qk_nthreads); // K_j / Kss_j landed
            }
        } else if (first) {
            i8qk_bar_sync(I8QK_BAR_START, i8qk_nthreads); // trail group 0 by its first Q.K
        }

        // S = Q K^T (int8 MMA, int32 accumulation per scale group), dequantized before releasing Ks / Kss.
        float Sf[I8QK_BN/8][4];
#pragma unroll
        for (int sg = 0; sg < NS; ++sg) {
            int S[I8QK_BN/8][4];
#pragma unroll
            for (int i = 0; i < I8QK_BN/8; ++i) {
                S[i][0] = S[i][1] = S[i][2] = S[i][3] = 0;
            }
#pragma unroll
            for (int ks = sg*KS_PER; ks < (sg + 1)*KS_PER; ++ks) {
                int A[4];
                i8qk_ldmatrix_x4(A, Qw + (lrow + (lmat & 1)*8)*L::q_stride + ks*32 + (lmat >> 1)*16);
#pragma unroll
                for (int np = 0; np < I8QK_BN/16; ++np) {
                    int B[4];
                    i8qk_ldmatrix_x4(B, Ks + (np*16 + lrow + (lmat >> 1)*8)*L::k_stride + ks*32 + (lmat & 1)*16);
                    i8qk_mma_s8(S[2*np + 0], A, B[0], B[1]);
                    i8qk_mma_s8(S[2*np + 1], A, B[2], B[3]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < I8QK_BN/8; ++nt) {
                const int col = nt*8 + 2*t;
                const float sk0 = Kss[(col + 0)*NS + sg];
                const float sk1 = Kss[(col + 1)*NS + sg];
                if (sg == 0) {
                    Sf[nt][0] = float(S[nt][0])*sq0[sg]*sk0;
                    Sf[nt][1] = float(S[nt][1])*sq0[sg]*sk1;
                    Sf[nt][2] = float(S[nt][2])*sq1[sg]*sk0;
                    Sf[nt][3] = float(S[nt][3])*sq1[sg]*sk1;
                } else {
                    Sf[nt][0] += float(S[nt][0])*sq0[sg]*sk0;
                    Sf[nt][1] += float(S[nt][1])*sq0[sg]*sk1;
                    Sf[nt][2] += float(S[nt][2])*sq1[sg]*sk0;
                    Sf[nt][3] += float(S[nt][3])*sq1[sg]*sk1;
                }
            }
        }

        if (grp == 0) {
            if (first) {
                i8qk_bar_arrive(I8QK_BAR_START, i8qk_nthreads);
            }
            i8qk_bar_arrive(I8QK_BAR_KFREE, i8qk_nthreads);
        } else {
            i8qk_cp_async_wait<0>(); // my part of V_j (issued after PV_{j-1}; already landed for j0)
            i8qk_bar_arrive(I8QK_BAR_VFULL, i8qk_nthreads);
            i8qk_bar_sync(I8QK_BAR_KFREE, i8qk_nthreads); // both groups done with K_j; all group 1 V_j copies visible
            if (jn >= 0) {
                load_K(jn, gtid, GT);
            }
            i8qk_cp_async_commit();
        }

        // mask, online softmax (log2 domain)
        float mx0 = -INFINITY, mx1 = -INFINITY;
        const int qa     = q0 + warp*16 + g;
        const int qb     = qa + 8;
        const int k_base = j*I8QK_BN;
#pragma unroll
        for (int nt = 0; nt < I8QK_BN/8; ++nt) {
            if (flag == 2) {
                const int k = k_base + nt*8 + 2*t;
                if (qa < n_q) {
                    const float2 mk = i8qk_mask_pair(mask, mask_s1, qa, k);
                    Sf[nt][0] += mk.x*1.4426950408889634f;
                    Sf[nt][1] += mk.y*1.4426950408889634f;
                }
                if (qb < n_q) {
                    const float2 mk = i8qk_mask_pair(mask, mask_s1, qb, k);
                    Sf[nt][2] += mk.x*1.4426950408889634f;
                    Sf[nt][3] += mk.y*1.4426950408889634f;
                }
            }
            mx0 = fmaxf(mx0, fmaxf(Sf[nt][0], Sf[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(Sf[nt][2], Sf[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFF, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFF, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFF, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFF, mx1, 2));

        const float mn0 = fmaxf(m0, mx0);
        const float mn1 = fmaxf(m1, mx1);
        const float mu0 = mn0 == -INFINITY ? 0.0f : mn0;
        const float mu1 = mn1 == -INFINITY ? 0.0f : mn1;
        const float a0  = exp2f(m0 - mu0);
        const float a1  = exp2f(m1 - mu1);
        m0 = mn0;
        m1 = mn1;
        l0 *= a0;
        l1 *= a1;
        if constexpr (PV16) {
            const half2 a0h = __float2half2_rn(a0);
            const half2 a1h = __float2half2_rn(a1);
#pragma unroll
            for (int i = 0; i < D/8; ++i) {
                *(half2 *) &O16[i][0] = __hmul2(*(const half2 *) &O16[i][0], a0h);
                *(half2 *) &O16[i][1] = __hmul2(*(const half2 *) &O16[i][1], a1h);
            }
        } else {
#pragma unroll
            for (int i = 0; i < D/8; ++i) {
                O[i][0] *= a0;
                O[i][1] *= a0;
                O[i][2] *= a1;
                O[i][3] *= a1;
            }
        }

        uint32_t P[I8QK_BN/16][4];
#pragma unroll
        for (int nt = 0; nt < I8QK_BN/8; ++nt) {
            const float p0 = exp2f(Sf[nt][0] - mu0);
            const float p1 = exp2f(Sf[nt][1] - mu0);
            const float p2 = exp2f(Sf[nt][2] - mu1);
            const float p3 = exp2f(Sf[nt][3] - mu1);
            l0 += p0 + p1;
            l1 += p2 + p3;
            P[nt/2][(nt % 2)*2 + 0] = i8qk_pack_h2(p0, p1);
            P[nt/2][(nt % 2)*2 + 1] = i8qk_pack_h2(p2, p3);
        }

        if (grp == 0) {
            i8qk_bar_sync(I8QK_BAR_VFULL, i8qk_nthreads); // V_j landed
        } else {
            i8qk_cp_async_wait<0>(); // my part of K_jn / Kss_jn
            if (jn >= 0) {
                i8qk_bar_arrive(I8QK_BAR_KFULL, i8qk_nthreads);
            }
        }

        // O += P V (f16 MMA; f32 accumulation, or f16 accumulation with PV16)
#pragma unroll
        for (int kc = 0; kc < I8QK_BN/16; ++kc) {
#pragma unroll
            for (int dp = 0; dp < D/16; ++dp) {
                int B[4];
                i8qk_ldmatrix_x4_trans(B, Vs + (kc*16 + lrow + (lmat & 1)*8)*L::v_stride + (dp*16 + (lmat >> 1)*8)*2);
                if constexpr (PV16) {
                    i8qk_mma_f16_h(O16[2*dp + 0], P[kc], B[0], B[1]);
                    i8qk_mma_f16_h(O16[2*dp + 1], P[kc], B[2], B[3]);
                } else {
                    i8qk_mma_f16(O[2*dp + 0], P[kc], B[0], B[1]);
                    i8qk_mma_f16(O[2*dp + 1], P[kc], B[2], B[3]);
                }
            }
        }

        if (grp == 0) {
            i8qk_bar_arrive(I8QK_BAR_VFREE, i8qk_nthreads);
        } else {
            i8qk_bar_sync(I8QK_BAR_VFREE, i8qk_nthreads); // both groups done with V_j; all group 1 K_jn copies visible
            if (jn >= 0) {
                load_V(jn, gtid, GT);
            }
            i8qk_cp_async_commit();
        }
        first = false;
        j = jn;
    }
    i8qk_cp_async_wait<0>();

    l0 += __shfl_xor_sync(0xFFFFFFFF, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFF, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFF, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFF, l1, 2);
    float il0 = l0 > 0.0f ? 1.0f/l0 : 0.0f;
    float il1 = l1 > 0.0f ? 1.0f/l1 : 0.0f;

    const int qa = q0 + warp*16 + g;
    const int qb = qa + 8;
    if constexpr (SEG) {
        il0 = il1 = 1.0f;
        const int64_t rows = dst_s_q/dst_s_head; // query heads of this launch
        float2 * ml = (float2 *) lse + (int64_t) blockIdx.z*n_q*rows + h;
        if (t == 0 && qa < n_q) {
            ml[qa*rows] = make_float2(m0, l0);
        }
        if (t == 0 && qb < n_q) {
            ml[qb*rows] = make_float2(m1, l1);
        }
        dst += (int64_t) blockIdx.z*n_q*dst_s_q;
    }
    if (qa < n_q) {
        float * o = dst + qa*dst_s_q + h*dst_s_head;
#pragma unroll
        for (int i = 0; i < D/8; ++i) {
            if constexpr (PV16) {
                const float2 v = __half22float2(*(const half2 *) &O16[i][0]);
                *(float2 *) (o + i*8 + 2*t) = make_float2(v.x*il0, v.y*il0);
            } else {
                *(float2 *) (o + i*8 + 2*t) = make_float2(O[i][0]*il0, O[i][1]*il0);
            }
        }
    }
    if (qb < n_q) {
        float * o = dst + qb*dst_s_q + h*dst_s_head;
#pragma unroll
        for (int i = 0; i < D/8; ++i) {
            if constexpr (PV16) {
                const float2 v = __half22float2(*(const half2 *) &O16[i][1]);
                *(float2 *) (o + i*8 + 2*t) = make_float2(v.x*il1, v.y*il1);
            } else {
                *(float2 *) (o + i*8 + 2*t) = make_float2(O[i][2]*il1, O[i][3]*il1);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, q_nb1, q_nb2, Kq, Ksc, V, v_nb1, v_nb2, mask, mask_s1, mask_nb2, mask_ne2, flags, n_qtiles,
                     n_ktiles, dst, dst_s_head, dst_s_q, sinks, lse, lse_s_q, head0, n_q, n_kv, n_kv_pad, gqa,
                     scale_log2, kmean, blk_tiles, nblk);
    NO_DEVICE_CODE;
#endif
}

// Launches the ping-pong kernel in its scope and returns true; false = the caller runs the base kernel.
// Scope: whole 64-key KV tiles, one mask plane, no sinks, no LSE output (the base kernel keeps every other case).
template <int D, bool PV16, int NS>
static bool i8qk_pp_try_launch(const ggml_tensor * dst, const char * Qp, const int8_t * Kq, const float * ksc,
                               const char * Vp, const int64_t v_nb1, const int64_t v_nb2, const uint8_t * flags,
                               const int n_qtiles, const int n_ktiles, float * dstp, const float * sinksp,
                               float * lsep, const int64_t lse_s_q, const int head0, const int heads, const int gqa,
                               const int n_q, const int n_kv, const int n_kv_pad, const float scale_log2,
                               const float * kmean, char * part, const size_t part_bytes, cudaStream_t stream) {
    const ggml_tensor * mask = dst->src[3];
    const int mask_ne2 = mask ? (int) mask->ne[2] : 1;
    if (!ggml_cuda_fattn_i8qk_pp() || sinksp != nullptr || lsep != nullptr || mask_ne2 != 1 || n_kv % I8QK_BN != 0) {
        return false;
    }
#if I8QK_PP_KERNEL
    const ggml_tensor * Q = dst->src[0];
    const int    id     = ggml_cuda_get_device();
    const size_t nbytes = i8qk_smem<D, NS>::bytes;
    static bool smem_raised[GGML_CUDA_MAX_DEVICES] = {false};
    if (!smem_raised[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(i8qk_flash_attn_pp<D, PV16, NS, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nbytes));
        CUDA_CHECK(cudaFuncSetAttribute(i8qk_flash_attn_pp<D, PV16, NS, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nbytes));
        smem_raised[id] = true;
    }
    const int64_t mask_nb2 = mask ? mask->nb[2] : 0;
    const int64_t mask_s1  = mask ? (mask->type == GGML_TYPE_I32 ? -int64_t(mask->nb[1]/sizeof(uint32_t)) : int64_t(mask->nb[1]/sizeof(half))) : 0;
    // rows split by keys when that fills the card better and the caller has room for the partial sums (GGML_CUDA_FA_I8QK_SEG=0: never)
    static const bool seg_on = [] {
        const char * e = getenv("GGML_CUDA_FA_I8QK_SEG");
        return e && e[0] ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    const int64_t rows = (int64_t) n_q*heads*gqa, seg_bytes = rows*(D*sizeof(float) + sizeof(float2));
    const int segs = !seg_on || part == nullptr ? 1 :
        ggml_cuda_amp_fa_segs((int64_t) n_qtiles*heads*gqa, std::max(1, ggml_cuda_info().devices[id].nsm), n_ktiles, seg_bytes, (int64_t) part_bytes);
    if (segs > 1) {
        amp_fa_args a{};
        a.dst     = dstp;
        a.dst_h   = dst->nb[1]/sizeof(float);
        a.dst_q   = dst->nb[2]/sizeof(float);
        a.n_q     = n_q;
        a.segs    = segs;
        a.part    = (float *) part;
        a.part_ml = (float2 *) (a.part + segs*rows*D);
        i8qk_flash_attn_pp<D, PV16, NS, true><<<dim3(n_qtiles, heads*gqa, segs), i8qk_nthreads, nbytes, stream>>>(
            Qp, Q->nb[1], Q->nb[2], Kq, ksc, Vp, v_nb1, v_nb2,
            mask ? (const half *) mask->data : nullptr, mask_s1, mask_nb2, mask_ne2,
            flags, n_qtiles, n_ktiles, a.part, D, (int64_t) heads*gqa*D,
            nullptr, (float *) a.part_ml, 0, head0, n_q, n_kv, n_kv_pad, gqa, scale_log2, kmean, 0, segs);
        CUDA_CHECK(cudaGetLastError());
        amp_fa::amp_fa_merge<D><<<(unsigned) ((rows + 7)/8), dim3(32, 8, 1), 0, stream>>>(a, heads*gqa);
        CUDA_CHECK(cudaGetLastError());
        static std::atomic_flag logged = ATOMIC_FLAG_INIT;
        if (!logged.test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_WARN("[I8QK_SEG] int8 prompt attention: rows split into %d key ranges (%d query tiles x %d heads, %d cells); GGML_CUDA_FA_I8QK_SEG=0 turns it off\n",
                    segs, n_qtiles, heads*gqa, n_kv);
        }
    } else
    i8qk_flash_attn_pp<D, PV16, NS, false><<<dim3(n_qtiles, heads*gqa), i8qk_nthreads, nbytes, stream>>>(
        Qp, Q->nb[1], Q->nb[2], Kq, ksc, Vp, v_nb1, v_nb2,
        mask ? (const half *) mask->data : nullptr, mask_s1, mask_nb2, mask_ne2,
        flags, n_qtiles, n_ktiles, dstp, (int64_t) (dst->nb[1]/sizeof(float)), (int64_t) (dst->nb[2]/sizeof(float)),
        sinksp, lsep, lse_s_q, head0, n_q, n_kv, n_kv_pad, gqa, scale_log2, kmean, 0, 1);
    CUDA_CHECK(cudaGetLastError());
    if (g_i8qk_pp_fires.fetch_add(1, std::memory_order_relaxed) == 0) {
        // printed at the first real launch (never at graph build or reserve)
        fprintf(stderr, "I8QKPP ENGAGED first launch D=%d PV16=%d NS=%d n_q=%d n_kv=%d\n", D, PV16 ? 1 : 0, NS, n_q, n_kv);
    }
    return true;
#else
    GGML_UNUSED(Qp); GGML_UNUSED(Kq); GGML_UNUSED(ksc); GGML_UNUSED(Vp); GGML_UNUSED(v_nb1); GGML_UNUSED(v_nb2);
    GGML_UNUSED(flags); GGML_UNUSED(n_qtiles); GGML_UNUSED(n_ktiles); GGML_UNUSED(dstp); GGML_UNUSED(lse_s_q);
    GGML_UNUSED(head0); GGML_UNUSED(heads); GGML_UNUSED(gqa); GGML_UNUSED(n_q); GGML_UNUSED(n_kv_pad);
    GGML_UNUSED(scale_log2); GGML_UNUSED(kmean); GGML_UNUSED(stream); GGML_UNUSED(part); GGML_UNUSED(part_bytes);
    i8qk_pp_no_kernel_notice();
    return false;
#endif
}
