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
//   GGML_CUDA_FA_I8QK_PV8=1 (#211): P.V on int8 tensor cores too. V (the f16 the route already makes) is smoothed by its
//       per-channel mean and stored int8 with one f32 scale per token, transposed per 64-key tile; the token scale is
//       folded into P (P' = P * scale), P' is stored u8 with one scale per row per tile (row max / 255), and the channel
//       mean comes back exactly as l * mean at the end. Lossy (needs a KLD gate), f32 O. D 128 and 256. Extra pool VRAM
//       per op: n_kv_pad*D*heads bytes (int8 V) + scales and means. Wins over VDEC when both are set.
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

static bool ggml_cuda_fattn_i8qk_pv8() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_FA_I8QK_PV8");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return v;
}

// D (16x8 s32) += A (16x32 u8, row) * B (32x8 s8, col)
static __device__ __forceinline__ void i8qk_mma_u8s8(int (&d)[4], const uint32_t (&a)[4], const int b0, const int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void i8qk_cp_async_4_pred(void * smem, const void * gmem, const bool pred) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE)
    const int src_size = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(i8qk_smem_u32(smem)), "l"(gmem), "r"(src_size));
#else
    GGML_UNUSED(smem); GGML_UNUSED(gmem); GGML_UNUSED(pred);
#endif
}

// i8qk_smem<D, 1> plus the VDEC raw V tile and the centroid table, then the PV8 V token scales. PV8 keeps its int8 V
// tile ([D channels][64 keys], vt_stride bytes per channel) in the f16 V region, which is larger.
template <int D, bool VDEC, bool PV8 = false>
struct i8qk_i8v_smem : i8qk_smem<D, 1> {
    using B = i8qk_smem<D, 1>;
    static constexpr int vr_row    = (D/QK_TURBO4)*int(sizeof(block_turbo4_0)); // raw turbo4 bytes per key
    static constexpr int vt_stride = I8QK_BN + 16;                              // [#211] bytes per int8 V channel row
    static constexpr int vr_off = B::bytes;
    static constexpr int ct_off = vr_off + (VDEC ? I8QK_BN*vr_row : 0);    // 16 f32 centroids
    static constexpr int vs_off = ct_off + (VDEC ? 16*int(sizeof(float)) : 0); // [#211] 1/scale, log2 scale per key
    static constexpr int bytes  = vs_off + (PV8 ? 2*I8QK_BN*int(sizeof(float)) : 0);
    static_assert(!PV8 || D*vt_stride <= I8QK_BN*B::v_stride, "i8qk pv8: int8 V tile fits the f16 V region");
};

// [#211] Smoothed int8 V, transposed per KV tile: Vq[head][tile][channel][64 keys] with the keys of each 16-key group in
// the order the u8 P fragment holds them (k = 4t + i <-> key 2t + i for i < 2, 8 + 2t + i - 2 otherwise), so a
// non-transposed ldmatrix of a channel row gives the m16n8k32 B fragment. One f32 scale per token, stored as
// Vsc[head][tile][0][key] = 1/scale and [1][key] = log2 scale. Keys >= n_kv are zero rows. grid (n_ktiles, heads),
// block 256 (one warp per 8 keys).
template <int D>
static __global__ void i8qk_v_quant(const half * __restrict__ V, const int64_t s_tok, const int64_t s_head,
                                    const float * __restrict__ mean, const int n_kv, const int n_ktiles,
                                    int8_t * __restrict__ Vq, float * __restrict__ Vsc) {
    constexpr int E  = D/WARP_SIZE;
    constexpr int RS = D + 16; // smem row stride (bytes) of the [64 keys][D] staging
    __shared__ __align__(16) int8_t st[I8QK_BN*RS];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int kt   = blockIdx.x;
    const int head = blockIdx.y;
    const float * mu = mean + head*D + lane*E;
    for (int r = 0; r < I8QK_BN/I8QK_NW; ++r) {
        const int key = warp*(I8QK_BN/I8QK_NW) + r;
        const int tok = kt*I8QK_BN + key;
        float x[E];
#pragma unroll
        for (int i = 0; i < E; ++i) {
            x[i] = 0.0f;
        }
        if (tok < n_kv) {
            const half * src = V + head*s_head + tok*s_tok + lane*E;
#pragma unroll
            for (int i = 0; i < E/2; ++i) {
                const float2 f = __half22float2(((const half2 *) src)[i]);
                x[2*i + 0] = f.x - mu[2*i + 0];
                x[2*i + 1] = f.y - mu[2*i + 1];
            }
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            amax = fmaxf(amax, fabsf(x[i]));
        }
#pragma unroll
        for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o));
        }
        const bool  fin = isfinite(amax);
        // scale floor 1e-30: P' = P*scale and P = P'/scale stay finite for an all-mean (or non-finite, zeroed) row
        const float sc  = fin ? fmaxf(amax/127.0f, 1e-30f) : 1e-30f;
        const float inv = fin && amax > 0.0f ? 127.0f/amax : 0.0f;
#pragma unroll
        for (int i = 0; i < E/4; ++i) {
            *(uint32_t *) (st + key*RS + lane*E + 4*i) = i8qk_pack_s8(i8qk_q8(x[4*i + 0], inv), i8qk_q8(x[4*i + 1], inv),
                                                                     i8qk_q8(x[4*i + 2], inv), i8qk_q8(x[4*i + 3], inv));
        }
        if (lane == 0) {
            float * vs = Vsc + ((size_t) head*n_ktiles + kt)*2*I8QK_BN + key;
            vs[0]       = 1.0f/sc;   // the kernel recovers P = P' / scale for the row sum
            vs[I8QK_BN] = log2f(sc); // and forms P' = exp2(S + log2 scale - m)
        }
    }
    __syncthreads();
    // transposed write: thread -> (channel, 16-key chunk), 16 bytes per store
    int8_t * dst = Vq + ((size_t) head*n_ktiles + kt)*D*I8QK_BN;
    for (int i = threadIdx.x; i < D*(I8QK_BN/16); i += blockDim.x) {
        const int c  = i / (I8QK_BN/16);
        const int k0 = (i % (I8QK_BN/16))*16; // k slots k0..k0+15
        uint32_t w[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t v = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int k   = k0 + 4*q + b;
                const int t   = (k & 15) >> 2;
                const int ii  = k & 3;
                const int key = (k & ~15) + (ii < 2 ? 2*t + ii : 8 + 2*t + ii - 2);
                v |= (uint32_t) (uint8_t) st[key*RS + c] << (8*b);
            }
            w[q] = v;
        }
        *(uint4 *) (dst + (size_t) c*I8QK_BN + k0) = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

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
// turbo4 cache (v_nb1 / v_nb2 its byte strides). PV8: V is Vq (i8qk_v_quant), Vsc its scales, Vmean the smoothing mean.
template <int D, bool PV16, bool VDEC, bool PV8>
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
        const float * __restrict__ kmean, const float * __restrict__ Vsc, const float * __restrict__ Vmean) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(!VDEC || D % (2*QK_TURBO4) == 0, "i8qk vdec: whole-word raw rows (D 256)");
    static_assert(!(PV8 && (PV16 || VDEC)), "i8qk pv8: f32 O on the f16 V the route makes");
    using L = i8qk_i8v_smem<D, VDEC, PV8>;
    extern __shared__ __align__(16) char smem[];
    int8_t * Qs  = (int8_t *) (smem + L::q_off);
    int8_t * Ks  = (int8_t *) (smem + L::k_off);
    char   * Vs  =            (smem + L::v_off);
    float  * Kss = (float  *) (smem + L::ks_off);
    float  * Qss = (float  *) (smem + L::qs_off);
    float  * Kcs = (float  *) (smem + L::kcs_off);
    char   * Vr  =            (smem + L::vr_off); // [#208] raw turbo4 V_j
    float  * Ct  = (float  *) (smem + L::ct_off); // [#208] centroids
    float  * Vss = (float  *) (smem + L::vs_off); // [#211] 1/scale, log2 scale of V_j's tokens
    GGML_UNUSED(Vr); GGML_UNUSED(Ct); GGML_UNUSED(Vss);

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
        if constexpr (PV8) { // [#211] the V token scales ride with K: P' is formed before V_j lands
            if (tid >= 32 && tid < 32 + 2*I8QK_BN/4) {
                i8qk_cp_async_16(Vss + (tid - 32)*4, Vsc + ((size_t) kvh*n_ktiles + j)*2*I8QK_BN + (tid - 32)*4);
            }
        }
    };
    auto load_V = [&](const int j) {
        if constexpr (PV8) { // [#211] int8 V tile, [D channels][64 keys], zero rows past n_kv already
            constexpr int chunks_ch = I8QK_BN/16;
            const int8_t * src = (const int8_t *) V + ((size_t) kvh*n_ktiles + j)*D*I8QK_BN;
            for (int i = tid; i < D*chunks_ch; i += i8qk_nthreads) {
                const int ch = i / chunks_ch;
                const int c  = i % chunks_ch;
                i8qk_cp_async_16(Vs + ch*L::vt_stride + c*16, src + (size_t) ch*I8QK_BN + c*16);
            }
            return;
        }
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
        float pf0 = 0.0f, pf1 = 0.0f; // [#211] u8 P' dequant factor per row (row max / 255)
        GGML_UNUSED(pf0); GGML_UNUSED(pf1);
        if constexpr (PV8) {
            // P' = P * V token scale = exp2(S + log2 scale - m), u8 per row per tile with the exact row max of P' (found
            // first, on S + log2 scale in place), packed as it is made; the row sum takes P = P' / scale. Fragment of
            // k-chunk kc (32 keys, n-tiles 4kc..4kc+3): a0/a1 = rows g/g+8 of n-tiles 4kc, 4kc+1; a2/a3 = n-tiles 4kc+2,
            // 4kc+3 (the V layout matches)
            const float * Vis = Vss;           // 1 / scale
            const float * Vsl = Vss + I8QK_BN; // log2 scale
            float r0 = -INFINITY, r1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < I8QK_BN/8; ++nt) {
                const float2 ls = *(const float2 *) (Vsl + nt*8 + 2*t);
                Sf[nt][0] += ls.x;
                Sf[nt][1] += ls.y;
                Sf[nt][2] += ls.x;
                Sf[nt][3] += ls.y;
                r0 = fmaxf(r0, fmaxf(Sf[nt][0], Sf[nt][1]));
                r1 = fmaxf(r1, fmaxf(Sf[nt][2], Sf[nt][3]));
            }
            r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFF, r0, 1));
            r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFF, r0, 2));
            r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFF, r1, 1));
            r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFF, r1, 2));
            const float x0 = exp2f(r0 - mu0); // row max of P' (0 when the row has no visible key)
            const float x1 = exp2f(r1 - mu1);
            // keep 255/x finite so 0 * inf cannot reach __float2uint_rn (ADVREV 08-210 F3)
            const float i0 = x0 > 1e-35f ? 255.0f/x0 : 0.0f;
            const float i1 = x1 > 1e-35f ? 255.0f/x1 : 0.0f;
            pf0 = x0 > 1e-35f ? x0*(1.0f/255.0f) : 0.0f;
            pf1 = x1 > 1e-35f ? x1*(1.0f/255.0f) : 0.0f;
#pragma unroll
            for (int nt = 0; nt < I8QK_BN/8; ++nt) {
                const float2 is = *(const float2 *) (Vis + nt*8 + 2*t);
                const float p0 = exp2f(Sf[nt][0] - mu0);
                const float p1 = exp2f(Sf[nt][1] - mu0);
                const float p2 = exp2f(Sf[nt][2] - mu1);
                const float p3 = exp2f(Sf[nt][3] - mu1);
                l0 += p0*is.x + p1*is.y;
                l1 += p2*is.x + p3*is.y;
                const uint32_t qa = min(255u, __float2uint_rn(p0*i0)) | (min(255u, __float2uint_rn(p1*i0)) << 8);
                const uint32_t qb = min(255u, __float2uint_rn(p2*i1)) | (min(255u, __float2uint_rn(p3*i1)) << 8);
                const int kc = nt/4;
                const int hh = (nt % 4)/2;
                if (nt % 2 == 0) {
                    P[kc][2*hh + 0] = qa;
                    P[kc][2*hh + 1] = qb;
                } else {
                    P[kc][2*hh + 0] |= qa << 16;
                    P[kc][2*hh + 1] |= qb << 16;
                }
            }
        } else {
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

        if constexpr (PV8) {
            // [#211] O += P' V (u8 x s8 MMA, s32 accumulation per 16 channels, then one FMA per output into the f32 O)
#pragma unroll
            for (int dp = 0; dp < D/16; ++dp) {
                int R[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
                for (int kc = 0; kc < I8QK_BN/32; ++kc) {
                    int B[4];
                    i8qk_ldmatrix_x4(B, Vs + (dp*16 + (lmat >> 1)*8 + lrow)*L::vt_stride + kc*32 + (lmat & 1)*16);
                    i8qk_mma_u8s8(R[0], P[kc], B[0], B[1]);
                    i8qk_mma_u8s8(R[1], P[kc], B[2], B[3]);
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    O[2*dp + e][0] += float(R[e][0])*pf0;
                    O[2*dp + e][1] += float(R[e][1])*pf0;
                    O[2*dp + e][2] += float(R[e][2])*pf1;
                    O[2*dp + e][3] += float(R[e][3])*pf1;
                }
            }
            j = jn;
            continue;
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
    if constexpr (PV8) { // [#211] the smoothing mean comes back exactly: sum_j P_j (mu + V~_j) = l*mu + sum_j P_j V~_j
        const float * mu = Vmean + (size_t) kvh*D;
#pragma unroll
        for (int i = 0; i < D/8; ++i) {
            const float2 m = *(const float2 *) (mu + i*8 + 2*t);
            O[i][0] += l0*m.x;
            O[i][1] += l0*m.y;
            O[i][2] += l1*m.x;
            O[i][3] += l1*m.y;
        }
    }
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
                     scale_log2, kmean, Vsc, Vmean);
    NO_DEVICE_CODE;
#endif
}

// [#211] PV8 applies: flag on and the i8v kernel's scope (NS 1, no Q2L, no KBLK=n)
static bool i8qk_pv8_applies(const int ns, const bool q2l, const bool kbf) {
    return ggml_cuda_fattn_i8qk_pv8() && ns == 1 && !q2l && !kbf;
}

// [#208] VDEC applies (not with PV8): flag on, NS 1 / no Q2L / no KBLK=n (the kernel's scope), turbo4 V, D 256, 4-byte aligned raw rows.
template <int D>
static bool i8qk_vdec_applies(const ggml_tensor * V, const int first, const int ns, const bool q2l, const bool kbf) {
    if (!ggml_cuda_fattn_i8qk_vdec() || i8qk_pv8_applies(ns, q2l, kbf) || ns != 1 || q2l || kbf || V->type != GGML_TYPE_TURBO4_0 || D % (2*QK_TURBO4) != 0) {
        return false;
    }
    const uintptr_t base = (uintptr_t) V->data + (size_t) first*V->nb[2];
    return base % 4 == 0 && V->nb[1] % 4 == 0 && V->nb[2] % 4 == 0 &&
           V->nb[1] >= (size_t) (D/QK_TURBO4)*sizeof(block_turbo4_0);
}

template <int D, bool PV16, bool VDEC, bool PV8>
static void i8qk_i8v_launch(const ggml_tensor * dst, const char * Qp, const int8_t * Kq, const float * ksc,
                            const char * Vp, const int64_t v_nb1, const int64_t v_nb2, const uint8_t * flags,
                            const int n_qtiles, const int n_ktiles, float * dstp, const float * sinksp,
                            float * lsep, const int64_t lse_s_q, const int head0, const int heads, const int gqa,
                            const int n_q, const int n_kv, const int n_kv_pad, const float scale_log2,
                            const float * kmean, const float * vsc, const float * vmean, cudaStream_t stream) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    const int    id     = ggml_cuda_get_device();
    const size_t nbytes = i8qk_i8v_smem<D, VDEC, PV8>::bytes;
    static bool smem_raised[GGML_CUDA_MAX_DEVICES] = {false};
    if (!smem_raised[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(i8qk_flash_attn_i8v<D, PV16, VDEC, PV8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nbytes));
        smem_raised[id] = true;
        GGML_LOG_INFO("%s: [i8v] engaged D=%d pv16=%d vdec=%d pv8=%d (smem %zu B)\n", __func__, D, (int) PV16, (int) VDEC,
                      (int) PV8, nbytes);
    }
    const int mask_ne2 = mask ? (int) mask->ne[2] : 1;
    const int64_t mask_nb2 = mask ? mask->nb[2] : 0;
    const int64_t mask_s1  = mask ? (mask->type == GGML_TYPE_I32 ? -int64_t(mask->nb[1]/sizeof(uint32_t)) : int64_t(mask->nb[1]/sizeof(half))) : 0;
    i8qk_flash_attn_i8v<D, PV16, VDEC, PV8><<<dim3(n_qtiles, heads*gqa), i8qk_nthreads, nbytes, stream>>>(
        Qp, Q->nb[1], Q->nb[2], Kq, ksc, Vp, v_nb1, v_nb2,
        mask ? (const half *) mask->data : nullptr, mask_s1, mask_nb2, mask_ne2,
        flags, n_qtiles, n_ktiles, dstp, (int64_t) (dst->nb[1]/sizeof(float)), (int64_t) (dst->nb[2]/sizeof(float)),
        sinksp, lsep, lse_s_q, head0, n_q, n_kv, n_kv_pad, gqa, scale_log2, kmean, vsc, vmean);
    CUDA_CHECK(cudaGetLastError());
}
