// [I8V] opt-in variants of the int8-QK attention kernel, ported from the I8V snapshot (9c7b23697) onto the v2 kernel.
// Included by fattn-i8qk.cu after the main kernel (uses its device helpers, i8qk_smem and the mask readers). The default
// kernels (i8qk_flash_attn, i8qk_flash_attn_pp) are not touched: these are separate template instances behind their own
// flags, and with every flag here unset nothing in this file is launched.
//
//   GGML_CUDA_FA_I8QK_VDEC=1 (#208): a turbo4 V is decoded to f16 inside the attention kernel (the raw rows ride with
//       K_j, one smem decode per tile, under the Q.K MMAs) instead of a whole-V turbo4 -> f16 pass before it. The f16
//       values are the converter's (half(centroid * norm), round to nearest), so the output is bit-identical to the
//       same kernel on pre-decoded V. D 256 only (132-byte raw rows are whole 4-byte words). Replaces the #210 PP kernel
//       for the ops it takes (no PP form of VDEC yet).
//
// Scope: one scale per row (NS 1), no Q2L, no KBLK=n; out of scope the op keeps the default route.

#pragma once

static bool ggml_cuda_fattn_i8qk_vdec() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_FA_I8QK_VDEC");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return v;
}

static __device__ __forceinline__ void i8qk_cp_async_4_pred(void * smem, const void * gmem, const bool pred) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE)
    const int src_size = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(i8qk_smem_u32(smem)), "l"(gmem), "r"(src_size));
#else
    GGML_UNUSED(smem); GGML_UNUSED(gmem); GGML_UNUSED(pred);
#endif
}

// i8qk_smem<D, 1> plus the VDEC raw V tile and the centroid table behind it.
template <int D, bool VDEC>
struct i8qk_i8v_smem : i8qk_smem<D, 1> {
    using B = i8qk_smem<D, 1>;
    static constexpr int vr_row = (D/QK_TURBO4)*int(sizeof(block_turbo4_0)); // raw turbo4 bytes per key
    static constexpr int vr_off = B::bytes;
    static constexpr int ct_off = vr_off + (VDEC ? I8QK_BN*vr_row : 0);    // 16 f32 centroids
    static constexpr int bytes  = ct_off + (VDEC ? 16*int(sizeof(float)) : 0);
};

// [#208] Raw turbo4 V tile (64 keys x RB bytes, packed rows) -> f16 V tile in the kernel's row layout. Thread ->
// (key = tid % 64, 64-element half of one 128-element block); per key row the raw bytes are norm (f16) + 64 nibble bytes
// per block, blocks back to back (66 bytes each), so qs of an even block starts 2 bytes off a word: 9 aligned words are
// read and funnel-shifted. Each value is __float2half_rn(centroid * norm), as k_dequantize_turbo_f16. Keys >= n_valid
// are written as +0 (the zero fill of the default V load).
template <int D, int NT = i8qk_nthreads>
static __device__ __forceinline__ void i8qk_vdec_tile(const char * __restrict__ raw, char * __restrict__ Vs,
                                                      const float * __restrict__ cent, const int tid, const int n_valid) {
    constexpr int RB     = (D/QK_TURBO4)*int(sizeof(block_turbo4_0));
    constexpr int VSTR   = i8qk_smem<D, 1>::v_stride;
    constexpr int NPARTS = 2*(D/QK_TURBO4);
    static_assert(RB % 4 == 0, "i8qk vdec: raw turbo4 rows must be whole words");
    static_assert(NPARTS*I8QK_BN % NT == 0, "i8qk vdec: whole passes");
#pragma unroll
    for (int it = 0; it < NPARTS*I8QK_BN/NT; ++it) {
        const int idx  = it*NT + tid;
        const int key  = idx % I8QK_BN;
        const int part = idx / I8QK_BN; // warp-uniform
        const int blk  = part / 2;
        const int hf   = part % 2;
        char * dst = Vs + key*VSTR + (blk*QK_TURBO4 + hf*(QK_TURBO4/2))*2;
        if (key >= n_valid) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                *(uint4 *) (dst + k*16) = make_uint4(0u, 0u, 0u, 0u);
            }
            continue;
        }
        const char * row = raw + key*RB;
        const int nb = blk*int(sizeof(block_turbo4_0));                // norm byte offset
        const int sb = nb + int(sizeof(ggml_half)) + hf*(QK_TURBO4/4); // first qs byte of this half
        const uint32_t nw = *(const uint32_t *) (row + (nb & ~3));
        const float norm = __half2float(__ushort_as_half((unsigned short) ((nb & 2) ? (nw >> 16) : (nw & 0xFFFF))));
        const uint32_t * wp = (const uint32_t *) (row + (sb & ~3));
        uint32_t w[8];
        if (sb & 2) {
            uint32_t prev = wp[0];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t nx = wp[k + 1];
                w[k] = __funnelshift_r(prev, nx, 16);
                prev = nx;
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                w[k] = wp[k];
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t o[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t byte = (w[k] >> (8*b)) & 0xFF;
                const float lo = __fmul_rn(cent[byte & 0xF], norm);
                const float hi = __fmul_rn(cent[byte >> 4],  norm);
                const half2 hh = __floats2half2_rn(lo, hi);
                o[b] = *(const uint32_t *) &hh;
            }
            *(uint4 *) (dst + k*16) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
}

// The v2 kernel at NS 1, !Q2L, !KBF (i8qk_flash_attn<D, PV16, 1, false, false>) with the I8V variants. VDEC: V is the raw
// turbo4 cache (v_nb1 / v_nb2 its byte strides).
template <int D, bool PV16, bool VDEC>
__launch_bounds__(I8QK_NW*WARP_SIZE, 1)
static __global__ void i8qk_flash_attn_i8v(
        const char * __restrict__ Q, const int64_t q_nb1, const int64_t q_nb2,
        const int8_t * __restrict__ Kq, const float * __restrict__ Ksc,
        const char * __restrict__ V, const int64_t v_nb1, const int64_t v_nb2,
        const half * __restrict__ mask, const int64_t mask_s1, const int64_t mask_nb2, const int mask_ne2,
        const uint8_t * __restrict__ flags, const int n_qtiles, const int n_ktiles,
        float * __restrict__ dst, const int64_t dst_s_head, const int64_t dst_s_q,
        const float * __restrict__ sinks, float * __restrict__ lse, const int64_t lse_s_q,
        const int head0, const int n_q, const int n_kv, const int n_kv_pad, const int gqa, const float scale_log2,
        const float * __restrict__ kmean) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(!VDEC || D % (2*QK_TURBO4) == 0, "i8qk vdec: whole-word raw rows (D 256)");
    using L = i8qk_i8v_smem<D, VDEC>;
    extern __shared__ __align__(16) char smem[];
    int8_t * Qs  = (int8_t *) (smem + L::q_off);
    int8_t * Ks  = (int8_t *) (smem + L::k_off);
    char   * Vs  =            (smem + L::v_off);
    float  * Kss = (float  *) (smem + L::ks_off);
    float  * Qss = (float  *) (smem + L::qs_off);
    float  * Kcs = (float  *) (smem + L::kcs_off);
    char   * Vr  =            (smem + L::vr_off); // [#208] raw turbo4 V_j
    float  * Ct  = (float  *) (smem + L::ct_off); // [#208] centroids
    GGML_UNUSED(Vr); GGML_UNUSED(Ct);

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int g    = lane / 4;
    const int t    = lane % 4;
    const int qt   = blockIdx.x;
    const int h    = blockIdx.y;      // query head within the launched group
    const int kvh  = h / gqa;
    const int q0   = qt*I8QK_BM;
    const int mh   = mask_ne2 > 1 ? (head0 + h)%mask_ne2 : 0;

    const half    * mask_h = mask ? (const half *) ((const char *) mask + (int64_t) mh*mask_nb2) : nullptr;
    const uint8_t * fl     = flags + ((size_t) mh*n_qtiles + qt)*n_ktiles;

    const int8_t * Kq_h  = Kq  + (size_t) kvh*n_kv*D;
    const float  * Ksc_h = Ksc + (size_t) kvh*n_kv_pad;
    const char   * V_h   = V   + kvh*v_nb2;

    auto load_K = [&](const int j) {
        constexpr int chunks_row = D/16;
        const int k_base = j*I8QK_BN;
        if (k_base + I8QK_BN <= n_kv) {
            for (int i = tid; i < I8QK_BN*chunks_row; i += i8qk_nthreads) {
                const int row = i / chunks_row;
                const int c   = i % chunks_row;
                i8qk_cp_async_16(Ks + row*L::k_stride + c*16, Kq_h + ((size_t) k_base + row)*D + c*16);
            }
        } else {
            for (int i = tid; i < I8QK_BN*chunks_row; i += i8qk_nthreads) {
                const int row = i / chunks_row;
                const int c   = i % chunks_row;
                const bool ok = k_base + row < n_kv;
                const int  kr = ok ? k_base + row : 0;
                i8qk_cp_async_16_pred(Ks + row*L::k_stride + c*16, Kq_h + (size_t) kr*D + c*16, ok);
            }
        }
        if (tid < I8QK_BN/4) {
            i8qk_cp_async_16(Kss + tid*4, Ksc_h + (size_t) j*I8QK_BN + tid*4);
        }
        if constexpr (VDEC) { // [#208] the raw turbo4 V_j (rows packed, 4-byte copies: 66-byte blocks) rides with K_j
            constexpr int RW = L::vr_row/4;
            for (int i = tid; i < I8QK_BN*RW; i += i8qk_nthreads) {
                const int row = i / RW;
                const int c   = i % RW;
                const bool ok = k_base + row < n_kv;
                const int  kr = ok ? k_base + row : 0;
                i8qk_cp_async_4_pred(Vr + row*L::vr_row + c*4, V_h + (int64_t) kr*v_nb1 + c*4, ok);
            }
        }
    };
    auto load_V = [&](const int j) {
        constexpr int chunks_row = 2*D/16;
        const int k_base = j*I8QK_BN;
        if (k_base + I8QK_BN <= n_kv) {
            for (int i = tid; i < I8QK_BN*chunks_row; i += i8qk_nthreads) {
                const int row = i / chunks_row;
                const int c   = i % chunks_row;
                i8qk_cp_async_16(Vs + row*L::v_stride + c*16, V_h + ((int64_t) k_base + row)*v_nb1 + c*16);
            }
        } else {
            for (int i = tid; i < I8QK_BN*chunks_row; i += i8qk_nthreads) {
                const int row = i / chunks_row;
                const int c   = i % chunks_row;
                const bool ok = k_base + row < n_kv;
                const int  kr = ok ? k_base + row : 0;
                i8qk_cp_async_16_pred(Vs + row*L::v_stride + c*16, V_h + (int64_t) kr*v_nb1 + c*16, ok);
            }
        }
    };
    auto next_tile = [&](int j) {
        for (++j; j < n_ktiles; ++j) {
            if (fl[j] != 0) {
                return j;
            }
        }
        return -1;
    };

    int j = next_tile(-1);
    if (j >= 0) {
        load_K(j);
    }
    i8qk_cp_async_commit();
    if constexpr (VDEC) {
        if (tid < 16) {
            Ct[tid] = TURBO_CENTROIDS_4BIT[tid]; // published by the barrier after the Q quantization
        }
    }

    const int8_t * Qw = Qs + (warp*16)*L::q_stride;
    const int lrow = lane % 8;
    const int lmat = lane / 8;

    const bool kmean_corr = kmean != nullptr && (sinks != nullptr || lse != nullptr);

    // Q tile -> int8 rows in shared memory, one f32 scale per row (softmax scale and log2(e) folded in)
    for (int r = 0; r < 16; ++r) {
        const int row = warp*16 + r;
        const int q   = q0 + row;
        float4 x[D/128];
        float amax = 0.0f;
        if (q < n_q) {
            const float * Qr = (const float *) (Q + q*q_nb1 + h*q_nb2);
#pragma unroll
            for (int i = 0; i < D/128; ++i) {
                x[i] = *(const float4 *) (Qr + i*128 + lane*4);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(x[i].x), fabsf(x[i].y)), fmaxf(fabsf(x[i].z), fabsf(x[i].w))));
            }
        } else {
#pragma unroll
            for (int i = 0; i < D/128; ++i) {
                x[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (kmean_corr) {
            float qmu = 0.0f;
            if (q < n_q) {
                const float * mb = kmean + (size_t) kvh*D;
#pragma unroll
                for (int i = 0; i < D/128; ++i) {
                    const float4 mv = *(const float4 *) (mb + i*128 + lane*4);
                    qmu += x[i].x*mv.x + x[i].y*mv.y + x[i].z*mv.z + x[i].w*mv.w;
                }
            }
#pragma unroll
            for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
                qmu += __shfl_xor_sync(0xFFFFFFFF, qmu, o);
            }
            if (lane == 0) {
                Kcs[row] = qmu*scale_log2;
            }
        }
#pragma unroll
        for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o));
        }
        const float inv = amax > 0.0f ? 127.0f/amax : 0.0f;
#pragma unroll
        for (int i = 0; i < D/128; ++i) {
            *(uint32_t *) (Qs + row*L::q_stride + i*128 + lane*4) =
                i8qk_pack_s8(i8qk_q8(x[i].x, inv), i8qk_q8(x[i].y, inv), i8qk_q8(x[i].z, inv), i8qk_q8(x[i].w, inv));
        }
        if (lane == 0) {
            Qss[row] = amax/127.0f*scale_log2;
        }
    }
    __syncthreads();
    const float sq0 = Qss[warp*16 + g];
    const float sq1 = Qss[warp*16 + g + 8];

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

    while (j >= 0) {
        const int jn = next_tile(j);
        const uint8_t flag = fl[j];

        i8qk_cp_async_wait<0>();
        __syncthreads(); // K_j (VDEC: and raw V_j) landed; every warp is done with V_{j-1}
        if constexpr (!VDEC) {
            load_V(j);
            i8qk_cp_async_commit();
        }

        // S = Q K^T (int8 MMA, int32 accumulation), dequantized by the row x token scales
        float Sf[I8QK_BN/8][4];
        {
            int S[I8QK_BN/8][4];
#pragma unroll
            for (int i = 0; i < I8QK_BN/8; ++i) {
                S[i][0] = S[i][1] = S[i][2] = S[i][3] = 0;
            }
#pragma unroll
            for (int ks = 0; ks < D/32; ++ks) {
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
                const float sk0 = Kss[col + 0];
                const float sk1 = Kss[col + 1];
                Sf[nt][0] = float(S[nt][0])*sq0*sk0;
                Sf[nt][1] = float(S[nt][1])*sq0*sk1;
                Sf[nt][2] = float(S[nt][2])*sq1*sk0;
                Sf[nt][3] = float(S[nt][3])*sq1*sk1;
            }
        }
        if constexpr (VDEC) {
            // [#208] decode V_j behind the Q.K MMAs; Vs is free (top barrier), Vr is rewritten only after the barrier below
            i8qk_vdec_tile<D>(Vr, Vs, Ct, tid, n_kv - j*I8QK_BN);
        }

        // mask, online softmax (log2 domain)
        float mx0 = -INFINITY, mx1 = -INFINITY;
        const int qa = q0 + warp*16 + g;
        const int qb = qa + 8;
        const int  k_base    = j*I8QK_BN;
        const bool partial_k = k_base + I8QK_BN > n_kv;
#pragma unroll
        for (int nt = 0; nt < I8QK_BN/8; ++nt) {
            const int k = k_base + nt*8 + 2*t;
            if (partial_k && k >= n_kv) {
                Sf[nt][0] = -INFINITY;
                Sf[nt][1] = -INFINITY;
                Sf[nt][2] = -INFINITY;
                Sf[nt][3] = -INFINITY;
            } else {
                if (flag == 2) {
                    if (qa < n_q) {
                        const float2 mk = i8qk_mask_pair_safe(mask_h, mask_s1, qa, k, n_kv);
                        Sf[nt][0] += mk.x*1.4426950408889634f;
                        Sf[nt][1] += mk.y*1.4426950408889634f;
                    }
                    if (qb < n_q) {
                        const float2 mk = i8qk_mask_pair_safe(mask_h, mask_s1, qb, k, n_kv);
                        Sf[nt][2] += mk.x*1.4426950408889634f;
                        Sf[nt][3] += mk.y*1.4426950408889634f;
                    }
                }
                if (partial_k && k + 1 >= n_kv) {
                    Sf[nt][1] = -INFINITY;
                    Sf[nt][3] = -INFINITY;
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
        const float mu0 = mn0 == -INFINITY ? 0.0f : mn0; // fully masked so far: keep every term at exp2(-inf) = 0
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

        __syncthreads(); // every warp is done with K_j (VDEC: and has written its part of the f16 V_j)
        if (jn >= 0) {
            load_K(jn);
        }
        i8qk_cp_async_commit();
        if constexpr (!VDEC) {
            i8qk_cp_async_wait<1>();
            __syncthreads(); // V_j landed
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
        j = jn;
    }
    i8qk_cp_async_wait<0>();

    l0 += __shfl_xor_sync(0xFFFFFFFF, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFF, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFF, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFF, l1, 2);
    float il0 = l0 > 0.0f ? 1.0f/l0 : 0.0f;
    float il1 = l1 > 0.0f ? 1.0f/l1 : 0.0f;
    if (kmean_corr) {
        const int rb = warp*16 + g;
        if (m0 != -INFINITY) {
            m0 += Kcs[rb];
        }
        if (m1 != -INFINITY) {
            m1 += Kcs[rb + 8];
        }
    }
    if (sinks != nullptr) {
        const float s2    = sinks[h]*1.4426950408889634f;
        const float mn0   = fmaxf(m0, s2);
        const float mn1   = fmaxf(m1, s2);
        const float sa0   = (m0 == -INFINITY || mn0 == -INFINITY) ? 0.0f : exp2f(m0 - mn0);
        const float sa1   = (m1 == -INFINITY || mn1 == -INFINITY) ? 0.0f : exp2f(m1 - mn1);
        const float sadd0 = (s2 == -INFINITY || mn0 == -INFINITY) ? 0.0f : exp2f(s2 - mn0);
        const float sadd1 = (s2 == -INFINITY || mn1 == -INFINITY) ? 0.0f : exp2f(s2 - mn1);
        l0  = l0*sa0 + sadd0;
        l1  = l1*sa1 + sadd1;
        m0  = mn0;
        m1  = mn1;
        il0 = l0 > 0.0f ? sa0/l0 : 0.0f;
        il1 = l1 > 0.0f ? sa1/l1 : 0.0f;
    }

    const int qa = q0 + warp*16 + g;
    const int qb = qa + 8;
    constexpr float I8QK_LN2 = 0.6931471805599453f;
    if (lse != nullptr && t == 0) {
        if (qa < n_q) {
            lse[(int64_t) qa*lse_s_q + h] = l0 > 0.0f ? (m0*I8QK_LN2 + logf(l0)) : -INFINITY;
        }
        if (qb < n_q) {
            lse[(int64_t) qb*lse_s_q + h] = l1 > 0.0f ? (m1*I8QK_LN2 + logf(l1)) : -INFINITY;
        }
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
                     scale_log2, kmean);
    NO_DEVICE_CODE;
#endif
}

// [#208] VDEC applies: flag on, NS 1 / no Q2L / no KBLK=n (the kernel's scope), turbo4 V, D 256, 4-byte aligned raw rows.
template <int D>
static bool i8qk_vdec_applies(const ggml_tensor * V, const int first, const int ns, const bool q2l, const bool kbf) {
    if (!ggml_cuda_fattn_i8qk_vdec() || ns != 1 || q2l || kbf || V->type != GGML_TYPE_TURBO4_0 || D % (2*QK_TURBO4) != 0) {
        return false;
    }
    const uintptr_t base = (uintptr_t) V->data + (size_t) first*V->nb[2];
    return base % 4 == 0 && V->nb[1] % 4 == 0 && V->nb[2] % 4 == 0 &&
           V->nb[1] >= (size_t) (D/QK_TURBO4)*sizeof(block_turbo4_0);
}

template <int D, bool PV16, bool VDEC>
static void i8qk_i8v_launch(const ggml_tensor * dst, const char * Qp, const int8_t * Kq, const float * ksc,
                            const char * Vp, const int64_t v_nb1, const int64_t v_nb2, const uint8_t * flags,
                            const int n_qtiles, const int n_ktiles, float * dstp, const float * sinksp,
                            float * lsep, const int64_t lse_s_q, const int head0, const int heads, const int gqa,
                            const int n_q, const int n_kv, const int n_kv_pad, const float scale_log2,
                            const float * kmean, cudaStream_t stream) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    const int    id     = ggml_cuda_get_device();
    const size_t nbytes = i8qk_i8v_smem<D, VDEC>::bytes;
    static bool smem_raised[GGML_CUDA_MAX_DEVICES] = {false};
    if (!smem_raised[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(i8qk_flash_attn_i8v<D, PV16, VDEC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nbytes));
        smem_raised[id] = true;
        GGML_LOG_INFO("%s: [i8v] engaged D=%d pv16=%d vdec=%d (smem %zu B)\n", __func__, D, (int) PV16, (int) VDEC, nbytes);
    }
    const int mask_ne2 = mask ? (int) mask->ne[2] : 1;
    const int64_t mask_nb2 = mask ? mask->nb[2] : 0;
    const int64_t mask_s1  = mask ? (mask->type == GGML_TYPE_I32 ? -int64_t(mask->nb[1]/sizeof(uint32_t)) : int64_t(mask->nb[1]/sizeof(half))) : 0;
    i8qk_flash_attn_i8v<D, PV16, VDEC><<<dim3(n_qtiles, heads*gqa), i8qk_nthreads, nbytes, stream>>>(
        Qp, Q->nb[1], Q->nb[2], Kq, ksc, Vp, v_nb1, v_nb2,
        mask ? (const half *) mask->data : nullptr, mask_s1, mask_nb2, mask_ne2,
        flags, n_qtiles, n_ktiles, dstp, (int64_t) (dst->nb[1]/sizeof(float)), (int64_t) (dst->nb[2]/sizeof(float)),
        sinksp, lsep, lse_s_q, head0, n_q, n_kv, n_kv_pad, gqa, scale_log2, kmean);
    CUDA_CHECK(cudaGetLastError());
}
