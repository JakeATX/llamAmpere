// [Q4P-QKNR] Ampere fused Q/K per-head RMS-norm + RoPE (+ KV cache store) (GGML_CUDA_Q4P_QKNR=1|check, default off).
//
// Targets the 10 full-attention (QSA) layers + MTP layer at T = 1..8 tokens:
//   - Fuses Q (strided view of Qcur_full, 256 x 16 x T) + K (256 x 2 x T) per-head RMS-norm + weight mul +
//     IMRoPE (sections [11, 11, 10, 0], rope dim 64 of head 256) + cpy_k + cpy_v (F16/F32 or SJ-KVaRN ROT256
//     TQ6_0 + F16 sink mirror) into 1 kernel launch (20*T CTAs of 256 threads: 1 wave on 84 SMs at T = 1..8).
//   - Also fuses indexer_q (128 x 4 x T) RMS-norm + mul + IMRoPE into 1 launch, MTP catch-up K + cpy_k + cpy_v
//     into 1 launch, and standalone cpy_k + cpy_v pairs into 1 launch.
//   - Preserves exact block_reduce<SUM, 256> norm order, exact rope_yarn/rope_multi expressions, exact F16 cast,
//     and exact SJ-KVaRN 256-pt WHT + TQ6_0 packing -> bit-identical (0 ULP) to unfused CUDA ops.

#include "qknr-q4p.cuh"
#include "amp-qkp.cuh"
#include "convert.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "set-rows.cuh"
#include "set-rows-sjkvarn-rot.cuh"
#include "turbo-quant.cuh"
#include "turbo-wht.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

static constexpr int Q4P_QKNR_MAX_T   = 8;
static constexpr int Q4P_QKNR_THREADS = 256;
static constexpr int Q4P_QKNR_SJ_GRP  = 256;

enum q4p_qknr_kv_kind : int32_t {
    Q4P_QKNR_KV_NONE     = 0,
    Q4P_QKNR_KV_F16      = 1,
    Q4P_QKNR_KV_F32      = 2,
    Q4P_QKNR_KV_SJKV256  = 3,
};

struct q4p_qknr_nr_desc {
    const ggml_tensor * rms       = nullptr;
    const ggml_tensor * mul       = nullptr;
    const ggml_tensor * w         = nullptr;
    ggml_tensor *       rope      = nullptr;
    ggml_tensor *       wht       = nullptr; // optional fused trailing TURBO_WHT(plain256) on Q
    bool                write_dst = true;
};

struct q4p_qknr_kv_desc {
    ggml_tensor *    sr   = nullptr;
    q4p_qknr_kv_kind kind = Q4P_QKNR_KV_NONE;
};

struct q4p_qknr_launch_desc {
    q4p_qknr_nr_desc q;
    q4p_qknr_nr_desc k;
    q4p_qknr_kv_desc kv_k;
    q4p_qknr_kv_desc kv_v;
};

struct q4p_qknr_match {
    q4p_qknr_launch_desc desc;
    int                  last_idx = -1;
};

static std::atomic<int64_t> g_q4p_qknr_count{0};

int ggml_cuda_q4p_qknr_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_Q4P_QKNR");
        if (e == nullptr || e[0] == '\0') {
            return 1; // q4/perf-int: default ON (gate g1n3 PASS: identity 8/8, KLD 0); GGML_CUDA_Q4P_QKNR=0 turns it off
        }
        if (strcmp(e, "check") == 0) {
            return 2;
        }
        return atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

static bool q4p_qknr_prefill_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_Q4P_QKNR_PREFILL");
        if (e == nullptr || e[0] == '\0') {
            return true; // Wave 3 prefill glue: default ON; GGML_CUDA_Q4P_QKNR_PREFILL=0 disables
        }
        return atoi(e) != 0;
    }();
    return on;
}

static int q4_qknr_qwht_mode() {
    static const int m = [] {
        const char * e = getenv("GGML_CUDA_Q4_QKNR_QWHT");
        if (e == nullptr || e[0] == '\0') {
            return -1; // auto: OFF for decode T <= 8, ON for prefill T > 8 when GGML_CUDA_Q4P_QKNR_PREFILL=1
        }
        if (strcmp(e, "0") == 0 || strcmp(e, "off") == 0) {
            return 0;
        }
        return strcmp(e, "2") == 0 ? 2 : 1;
    }();
    return m;
}

static bool q4_qknr_qwht_on_for_tok(const int64_t n_tok) {
    const int m = q4_qknr_qwht_mode();
    if (m >= 0) {
        return m > 0;
    }
    return n_tok > Q4P_QKNR_MAX_T && q4p_qknr_prefill_enabled();
}

int64_t ggml_cuda_q4p_qknr_count() {
    return g_q4p_qknr_count.load(std::memory_order_relaxed);
}

struct q4p_rope_kargs {
    const int32_t * pos;
    const float   * freq_factors;
    int32_t         n_dims;
    int32_t         mode;       // 0 = NORM, 1 = NEOX, 2 = MROPE, 3 = IMROPE
    float           freq_scale;
    float           ext_factor;
    float           attn_factor;
    float           corr_dims_0;
    float           corr_dims_1;
    float           theta_scale;
    int32_t         sec0, sec1, sec2, sec3;
};

struct q4p_nr_kargs {
    const float *  x;
    const float *  mul;
    float       *  dst;         // nullptr when F32 Kcur output is elided (consumed only by fused cpy_k)
    int32_t        ncols;       // 2..256, even
    int32_t        n_heads;     // ne[1]
    int32_t        n_tok;       // ne[2] (1..8)
    int64_t        sx1;         // x->nb[1] / 4 (or 0 when rms is [ncols, T, 1])
    int64_t        sx2;         // x->nb[2] / 4 (or x->nb[1] / 4 when rms is [ncols, T, 1])
    int64_t        sd1;         // dst->nb[1] / 4
    int64_t        sd2;         // dst->nb[2] / 4
    float          eps;
    bool           do_wht256;   // apply exact k_turbo_wht_f32_plain256 before storing Q row
    q4p_rope_kargs rope;
};

struct q4p_kv_kargs {
    const float * src0;         // source F32 rows for standalone store (ignored for K when fused with K norm+rope)
    const void  * src1;         // row indices (int64_t or int32_t)
    char        * dst;          // KV cache base pointer
    char        * sink;         // SJ-KVaRN F16 sink base pointer (or nullptr)
    int32_t       sink_rows;
    int64_t       sink_rows_per_stream;
    size_t        sink_stream_bytes;
    int32_t       ne00;         // total row width in elements (= n_head_kv * head_dim)
    int32_t       chunk_cols;   // elements per CTA (= K.ncols when fused, else 256)
    int32_t       n_chunks;     // CTAs per token (= n_head_kv when fused, else ceil(ne00 / 256))
    int32_t       n_tok;        // T (1..8)
    int64_t       s01;          // src0 row stride in floats
    int64_t       s10;          // src1 stride in elements of idx_t
    int64_t       dst_nb1;      // cache row stride in bytes
    int32_t       kind;         // q4p_qknr_kv_kind
    bool          idx_i64;      // true = int64_t, false = int32_t
};

static __device__ __forceinline__ float q4p_rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

static __device__ __forceinline__ void q4p_rope_yarn_fwd(
        const float theta_extrap, const float freq_scale,
        const float corr0, const float corr1, const int i0,
        const float ext_factor, float mscale,
        float & cos_theta, float & sin_theta) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float ramp_mix = q4p_rope_yarn_ramp(corr0, corr1, i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
}

// Per-head RMS-norm + weight mul + RoPE on one 256-thread CTA (1 thread per element, ncols <= 256).
// Reduction order matches rms_norm_f32<256> and rms_norm_rows_f32 bit-for-bit; RoPE math matches
// rope_multi / rope_neox / rope_norm bit-for-bit.
static __device__ __forceinline__ float q4p_norm_rope_row(
        const q4p_nr_kargs & a,
        const int            head,
        const int            tok,
        float *              s_sum,
        float *              x_s) {
    const int t     = threadIdx.x;
    const int ncols = a.ncols;
    const float * xc = a.x + (int64_t) tok * a.sx2 + (int64_t) head * a.sx1;

    float xi  = 0.0f;
    float tmp = 0.0f;
    if (t < ncols) {
        xi  = xc[t];
        tmp = xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, Q4P_QKNR_THREADS>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + a.eps);

    float val = 0.0f;
    if (t < ncols) {
        val = scale * xi * a.mul[t];
    }

    const int n_dims = a.rope.n_dims;
    if (t < n_dims) {
        x_s[t] = val;
    }
    __syncthreads();

    if (t < n_dims) {
        int  pair_idx;
        int  ix0;
        int  ix1;
        bool is_second;
        if (a.rope.mode == 0) {
            pair_idx  = t >> 1;
            ix0       = pair_idx * 2;
            ix1       = ix0 + 1;
            is_second = (t & 1) != 0;
        } else {
            const int half_d = n_dims >> 1;
            is_second = t >= half_d;
            pair_idx  = is_second ? (t - half_d) : t;
            ix0       = pair_idx;
            ix1       = pair_idx + half_d;
        }

        const int i0 = 2 * pair_idx;
        int pos_idx = tok;
        if (a.rope.mode >= 2) {
            const int sect_dims = a.rope.sec0 + a.rope.sec1 + a.rope.sec2 + a.rope.sec3;
            const int sector    = pair_idx % sect_dims;
            if (a.rope.mode == 3) {
                // IMRoPE (same branch order as rope_multi)
                if (sector % 3 == 1 && sector < 3 * a.rope.sec1) {
                    pos_idx += a.n_tok * 1;
                } else if (sector % 3 == 2 && sector < 3 * a.rope.sec2) {
                    pos_idx += a.n_tok * 2;
                } else if (sector % 3 == 0 && sector < 3 * a.rope.sec0) {
                    // axis 0
                } else {
                    pos_idx += a.n_tok * 3;
                }
            } else {
                // MRoPE (same branch order as rope_multi)
                const int sec_w = a.rope.sec0 + a.rope.sec1;
                if (sector < a.rope.sec0) {
                    // axis 0
                } else if (sector < sec_w) {
                    pos_idx += a.n_tok * 1;
                } else if (sector < sec_w + a.rope.sec2) {
                    pos_idx += a.n_tok * 2;
                } else {
                    pos_idx += a.n_tok * 3;
                }
            }
        }

        const float theta_base   = a.rope.pos[pos_idx] * powf(a.rope.theta_scale, i0 / 2.0f);
        const float theta_extrap = a.rope.freq_factors != nullptr ? (theta_base / a.rope.freq_factors[pair_idx]) : theta_base;

        float cos_theta;
        float sin_theta;
        q4p_rope_yarn_fwd(theta_extrap, a.rope.freq_scale,
                          a.rope.corr_dims_0, a.rope.corr_dims_1, i0,
                          a.rope.ext_factor, a.rope.attn_factor,
                          cos_theta, sin_theta);

        const float x0 = x_s[ix0];
        const float x1 = x_s[ix1];
        val = is_second ? (x0 * sin_theta + x1 * cos_theta)
                        : (x0 * cos_theta - x1 * sin_theta);
    }

    return val;
}

static __device__ __forceinline__ int64_t q4p_load_dst_row(const q4p_kv_kargs & kv, const int tok) {
    if (kv.idx_i64) {
        return ((const int64_t *) kv.src1)[(int64_t) tok * kv.s10];
    }
    return (int64_t) ((const int32_t *) kv.src1)[(int64_t) tok * kv.s10];
}

static __device__ __forceinline__ void q4p_store_plain_elem(
        const q4p_kv_kargs & kv,
        const int            tok,
        const int            col,
        const float          val) {
    const int64_t dst_row = q4p_load_dst_row(kv, tok);
    if (kv.kind == Q4P_QKNR_KV_F16) {
        half * row_p = (half *) (kv.dst + dst_row * kv.dst_nb1);
        row_p[col] = ggml_cuda_cast<half>(val);
    } else {
        float * row_p = (float *) (kv.dst + dst_row * kv.dst_nb1);
        row_p[col] = val;
    }
}

// Exact k_set_rows_tq6_sj_kvarn_rot<idx_t, 256> body on an in-register float `val` (256 threads = 1 group).
static __device__ __forceinline__ void q4p_store_sj_kvarn256(
        const q4p_kv_kargs & kv,
        const int            i_grp,
        const int            tok,
        float                val,
        float *              x_s,
        float *              warp_accum,
        float *              warp_accum_rc,
        float *              s_norm_sq,
        float *              s_recon_sq,
        const bool           sync_before_xs) {
    constexpr int GROUP   = Q4P_QKNR_SJ_GRP;
    constexpr int NB      = GROUP / QK_TQ6;
    constexpr int n_warps = QK_TQ6 / WARP_SIZE;

    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int b    = t / QK_TQ6;
    const int j    = t % QK_TQ6;

    const int64_t dst_row = q4p_load_dst_row(kv, tok);
    block_tq6_0 * blk = (block_tq6_0 *) (kv.dst + dst_row * kv.dst_nb1) + i_grp * NB + b;

#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        const float o = __shfl_xor_sync(0xffffffff, val, h, WARP_SIZE);
        val = (lane & h) ? (o - val) : (val + o);
    }
    if (sync_before_xs) {
        __syncthreads();
    }
    x_s[t] = val;
    __syncthreads();

#pragma unroll
    for (int h = 32; h < GROUP; h <<= 1) {
        if (t % (2 * h) < h) {
            const float a = x_s[t], c = x_s[t + h];
            x_s[t]     = a + c;
            x_s[t + h] = a - c;
        }
        __syncthreads();
    }

    constexpr float inv_sqrt_256 = 0.0625f;
    const float r = x_s[t] * inv_sqrt_256;

    if (kv.sink != nullptr && dst_row >= 0) {
        int64_t srow = dst_row;
        char * sbase = kv.sink;
        if (kv.sink_rows_per_stream > 0) {
            const int64_t s = srow / kv.sink_rows_per_stream;
            srow  -= s * kv.sink_rows_per_stream;
            sbase += s * kv.sink_stream_bytes;
        }
        if (srow < kv.sink_rows) {
            ((half *) sbase)[srow * (int64_t) kv.ne00 + i_grp * GROUP + t] = __float2half(r);
        }
    }

    float v2 = r * r;
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v2 += __shfl_xor_sync(0xffffffff, v2, offset, WARP_SIZE);
    }
    if (j % WARP_SIZE == 0) {
        warp_accum[t / WARP_SIZE] = v2;
    }
    __syncthreads();

    if (j == 0) {
        float total = 0.0f;
        for (int w = 0; w < n_warps; w++) {
            total += warp_accum[b * n_warps + w];
        }
        s_norm_sq[b] = total;
    }
    __syncthreads();
    const float grp_norm = sqrtf(s_norm_sq[b]);
    const float inv_norm = (grp_norm > 1e-10f) ? 1.0f / grp_norm : 0.0f;

    const float   rv  = r * inv_norm;
    const uint8_t idx = tq6_nearest_centroid(rv);

    const uint8_t my_nibble      = idx & 0xF;
    const uint8_t my_high        = (idx >> 4) & 0x3;
    const uint8_t partner_nibble = __shfl_sync(0xffffffff, my_nibble, lane ^ 1, WARP_SIZE);
    if (j % 2 == 0) {
        blk->qs[j / 2] = my_nibble | (partner_nibble << 4);
    }

    const int     quad = lane & ~3;
    const uint8_t h0   = __shfl_sync(0xffffffff, my_high, quad + 0, WARP_SIZE);
    const uint8_t h1   = __shfl_sync(0xffffffff, my_high, quad + 1, WARP_SIZE);
    const uint8_t h2   = __shfl_sync(0xffffffff, my_high, quad + 2, WARP_SIZE);
    const uint8_t h3   = __shfl_sync(0xffffffff, my_high, quad + 3, WARP_SIZE);
    if (j % 4 == 0) {
        blk->qh[j / 4] = h0 | (h1 << 2) | (h2 << 4) | (h3 << 6);
    }

    const float c = TQ6_CENTROIDS[idx];
    float rc = c * c;
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        rc += __shfl_xor_sync(0xffffffff, rc, offset, WARP_SIZE);
    }
    if (j % WARP_SIZE == 0) {
        warp_accum_rc[t / WARP_SIZE] = rc;
    }
    __syncthreads();

    if (j == 0) {
        float total = 0.0f;
        for (int w = 0; w < n_warps; w++) {
            total += warp_accum_rc[b * n_warps + w];
        }
        s_recon_sq[b] = total;
    }
    __syncthreads();
    const float recon_norm     = sqrtf(s_recon_sq[b]);
    const float corrected_norm = (recon_norm > 1e-10f) ? grp_norm / recon_norm : grp_norm;

    if (j == 0) {
        blk->norm = __float2half(corrected_norm);
    }
}

// Exact 0-ULP match to k_turbo_wht_f32_plain256 (turbo-wht.cu): warp 0 loads 8 consecutive floats per lane
// from x_s[256], runs the 3 register + 5 warp XOR butterflies, scales by 0.0625f, and stores 2 float4s.
static __device__ __forceinline__ void q4p_store_wht256_row(float * dst_row, float val, float * x_s, int t) {
    __syncthreads();
    x_s[t] = val;
    __syncthreads();
    if (t < 32) {
        const int lane = t;
        float x[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            x[j] = x_s[8 * lane + j];
        }
#pragma unroll
        for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
            for (int i = 0; i < 8; i += 2 * h) {
#pragma unroll
                for (int j = i; j < i + h; ++j) {
                    const float a = x[j], b = x[j + h];
                    x[j]     = a + b;
                    x[j + h] = a - b;
                }
            }
        }
#pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
            const bool hi = (lane & m) != 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float p = __shfl_xor_sync(0xffffffffu, x[j], m);
                x[j] = hi ? p - x[j] : x[j] + p;
            }
        }
        constexpr float inv_sqrt = 0.0625f;
        float4 a, b;
        a.x = x[0] * inv_sqrt; a.y = x[1] * inv_sqrt; a.z = x[2] * inv_sqrt; a.w = x[3] * inv_sqrt;
        b.x = x[4] * inv_sqrt; b.y = x[5] * inv_sqrt; b.z = x[6] * inv_sqrt; b.w = x[7] * inv_sqrt;
        *((float4 *) dst_row + 2 * lane)     = a;
        *((float4 *) dst_row + 2 * lane + 1) = b;
    }
}

// Unified plain kernel: handles Q norm+rope, K norm+rope (+ optional F16/F32 cpy_k), and F16/F32 cpy_v
// (as well as standalone norm+rope like indexer_q, K + cpy_k + cpy_v, and standalone cpy_k + cpy_v).
// Block partition (100% block-uniform):
//   [0, n_q)               : Q norm + mul + rope
//   [n_q, n_q + n_k)       : K norm + mul + rope (+ optional F16/F32 cpy_k), OR standalone F16/F32 cpy_k
//   [n_q + n_k, total)     : F16/F32 cpy_v
static __global__ void __launch_bounds__(Q4P_QKNR_THREADS, 2) k_q4p_qknr_plain(
        const q4p_nr_kargs q,
        const q4p_nr_kargs k,
        const q4p_kv_kargs kv_k,
        const q4p_kv_kargs kv_v,
        const int          n_q,
        const int          n_k,
        const bool         has_k_nr) {
    __shared__ float s_sum[Q4P_QKNR_THREADS / WARP_SIZE];
    __shared__ float x_s[Q4P_QKNR_THREADS];

    const int blk = blockIdx.x;
    const int t   = threadIdx.x;

    if (blk < n_q) {
        const int tok  = blk / q.n_heads;
        const int head = blk - tok * q.n_heads;
        const float val = q4p_norm_rope_row(q, head, tok, s_sum, x_s);
        if (q.do_wht256) {
            q4p_store_wht256_row(q.dst + (int64_t) tok * q.sd2 + (int64_t) head * q.sd1, val, x_s, t);
        } else if (t < q.ncols) {
            q.dst[(int64_t) tok * q.sd2 + (int64_t) head * q.sd1 + t] = val;
        }
    } else if (blk < n_q + n_k) {
        const int kb = blk - n_q;
        if (has_k_nr) {
            const int tok  = kb / k.n_heads;
            const int head = kb - tok * k.n_heads;
            const float val = q4p_norm_rope_row(k, head, tok, s_sum, x_s);
            if (t < k.ncols) {
                if (k.dst != nullptr) {
                    k.dst[(int64_t) tok * k.sd2 + (int64_t) head * k.sd1 + t] = val;
                }
                if (kv_k.kind != Q4P_QKNR_KV_NONE) {
                    q4p_store_plain_elem(kv_k, tok, head * k.ncols + t, val);
                }
            }
        } else {
            const int tok   = kb / kv_k.n_chunks;
            const int chunk = kb - tok * kv_k.n_chunks;
            const int col   = chunk * Q4P_QKNR_THREADS + t;
            if (col < kv_k.ne00) {
                const float val = kv_k.src0[(int64_t) tok * kv_k.s01 + col];
                q4p_store_plain_elem(kv_k, tok, col, val);
            }
        }
    } else {
        const int vb    = blk - n_q - n_k;
        const int tok   = vb / kv_v.n_chunks;
        const int chunk = vb - tok * kv_v.n_chunks;
        const int col   = chunk * Q4P_QKNR_THREADS + t;
        if (col < kv_v.ne00) {
            const float val = kv_v.src0[(int64_t) tok * kv_v.s01 + col];
            q4p_store_plain_elem(kv_v, tok, col, val);
        }
    }
}

// Unified SJ-KVaRN ROT256 kernel: handles Q norm+rope + K norm+rope + SJ-KVaRN ROT256 TQ6_0 cpy_k
// (+ F16 sink) + SJ-KVaRN ROT256 TQ6_0 cpy_v (+ F16 sink) in one launch.
static __global__ void __launch_bounds__(Q4P_QKNR_THREADS, 2) k_q4p_qknr_sjkvarn(
        const q4p_nr_kargs q,
        const q4p_nr_kargs k,
        const q4p_kv_kargs kv_k,
        const q4p_kv_kargs kv_v,
        const int          n_q,
        const int          n_k,
        const bool         has_k_nr) {
    constexpr int NB      = Q4P_QKNR_SJ_GRP / QK_TQ6;
    constexpr int n_warps = QK_TQ6 / WARP_SIZE;

    __shared__ float s_sum[Q4P_QKNR_THREADS / WARP_SIZE];
    __shared__ float x_s[Q4P_QKNR_SJ_GRP];
    __shared__ float warp_accum[NB * n_warps];
    __shared__ float warp_accum_rc[NB * n_warps];
    __shared__ float s_norm_sq[NB];
    __shared__ float s_recon_sq[NB];

    const int blk = blockIdx.x;
    const int t   = threadIdx.x;

    if (blk < n_q) {
        const int tok  = blk / q.n_heads;
        const int head = blk - tok * q.n_heads;
        const float val = q4p_norm_rope_row(q, head, tok, s_sum, x_s);
        if (q.do_wht256) {
            q4p_store_wht256_row(q.dst + (int64_t) tok * q.sd2 + (int64_t) head * q.sd1, val, x_s, t);
        } else if (t < q.ncols) {
            q.dst[(int64_t) tok * q.sd2 + (int64_t) head * q.sd1 + t] = val;
        }
    } else if (blk < n_q + n_k) {
        const int kb = blk - n_q;
        if (has_k_nr) {
            const int tok  = kb / k.n_heads;
            const int head = kb - tok * k.n_heads;
            const float val = q4p_norm_rope_row(k, head, tok, s_sum, x_s);
            if (k.dst != nullptr) {
                k.dst[(int64_t) tok * k.sd2 + (int64_t) head * k.sd1 + t] = val;
            }
            q4p_store_sj_kvarn256(kv_k, head, tok, val, x_s, warp_accum, warp_accum_rc, s_norm_sq, s_recon_sq, true);
        } else {
            const int tok   = kb / kv_k.n_chunks;
            const int i_grp = kb - tok * kv_k.n_chunks;
            const float val = kv_k.src0[(int64_t) tok * kv_k.s01 + i_grp * Q4P_QKNR_SJ_GRP + t];
            q4p_store_sj_kvarn256(kv_k, i_grp, tok, val, x_s, warp_accum, warp_accum_rc, s_norm_sq, s_recon_sq, false);
        }
    } else {
        const int vb    = blk - n_q - n_k;
        const int tok   = vb / kv_v.n_chunks;
        const int i_grp = vb - tok * kv_v.n_chunks;
        const float val = kv_v.src0[(int64_t) tok * kv_v.s01 + i_grp * Q4P_QKNR_SJ_GRP + t];
        q4p_store_sj_kvarn256(kv_v, i_grp, tok, val, x_s, warp_accum, warp_accum_rc, s_norm_sq, s_recon_sq, false);
    }
}

// ---- Host-side validation & launch ----

static q4p_qknr_kv_kind q4p_qknr_kv_kind_of(const ggml_tensor * sr, const bool any_width) {
    if (sr == nullptr || sr->op != GGML_OP_SET_ROWS || !(sr->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return Q4P_QKNR_KV_NONE;
    }
    const ggml_tensor * src0 = sr->src[0];
    const ggml_tensor * src1 = sr->src[1];
    if (src0 == nullptr || src1 == nullptr) {
        return Q4P_QKNR_KV_NONE;
    }
    if (src0->type != GGML_TYPE_F32 || src0->nb[0] != sizeof(float) || (src0->nb[1] % sizeof(float)) != 0 ||
            src0->ne[0] <= 0 || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return Q4P_QKNR_KV_NONE;
    }
    const int64_t n_tok = src0->ne[1];
    if (n_tok < 1 || (!any_width && n_tok > Q4P_QKNR_MAX_T)) {
        return Q4P_QKNR_KV_NONE;
    }
    if (src1->type != GGML_TYPE_I64 && src1->type != GGML_TYPE_I32) {
        return Q4P_QKNR_KV_NONE;
    }
    const size_t idx_sz = ggml_type_size(src1->type);
    if (src1->ne[0] != n_tok || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            (src1->nb[0] % idx_sz) != 0) {
        return Q4P_QKNR_KV_NONE;
    }
    if (sr->ne[0] != src0->ne[0] || sr->ne[2] != 1 || sr->ne[3] != 1) {
        return Q4P_QKNR_KV_NONE;
    }
    if (ggml_cuda_set_rows_is_sj_kvarn_rot(sr)) {
        if (sr->type != GGML_TYPE_TQ6_0 || ggml_get_op_params_i32(sr, 1) != GGML_SET_ROWS_SJKVARN_ROT256 ||
                (src0->ne[0] % Q4P_QKNR_SJ_GRP) != 0) {
            return Q4P_QKNR_KV_NONE;
        }
        const int     sink_rows            = ggml_get_op_params_i32(sr, 2);
        const int64_t sink_rows_per_stream = ggml_get_op_params_i32(sr, 4);
        if (sink_rows > 0) {
            const size_t offset = (size_t) ggml_get_op_params_i32(sr, 3) * sr->nb[1];
            const size_t bytes  = offset + (size_t) sink_rows * (size_t) src0->ne[0] * sizeof(half);
            if (bytes > ggml_nbytes(sr) || (sink_rows_per_stream != 0 &&
                    (bytes > (size_t) sink_rows_per_stream * sr->nb[1] ||
                     ((size_t) sink_rows_per_stream * sr->nb[1]) % sizeof(half) != 0))) {
                return Q4P_QKNR_KV_NONE;
            }
        }
        return Q4P_QKNR_KV_SJKV256;
    }
    if (sr->type == GGML_TYPE_F16) {
        if (sr->nb[0] != sizeof(half) || (sr->nb[1] % sizeof(half)) != 0) {
            return Q4P_QKNR_KV_NONE;
        }
        return Q4P_QKNR_KV_F16;
    }
    if (sr->type == GGML_TYPE_F32) {
        if (sr->nb[0] != sizeof(float) || (sr->nb[1] % sizeof(float)) != 0) {
            return Q4P_QKNR_KV_NONE;
        }
        return Q4P_QKNR_KV_F32;
    }
    return Q4P_QKNR_KV_NONE;
}

static bool q4p_qknr_nr_supported(
        const ggml_tensor * rms,
        const ggml_tensor * mul,
        const ggml_tensor * w,
        const ggml_tensor * rope,
        const bool          any_width) {
    if (rms == nullptr || mul == nullptr || w == nullptr || rope == nullptr) {
        return false;
    }
    if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }
    const ggml_tensor * x = rms->src[0];
    if (x == nullptr || x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || (x->nb[1] % sizeof(float)) != 0 || (x->nb[2] % sizeof(float)) != 0 ||
            x->ne[3] != 1) {
        return false;
    }
    const int64_t ncols = x->ne[0];
    if (ncols < 2 || ncols > Q4P_QKNR_THREADS || (ncols % 2) != 0) {
        return false;
    }
    if (!ggml_are_same_shape(x, rms) || !ggml_are_same_shape(rms, mul) ||
            !ggml_is_contiguous(mul) || !ggml_is_contiguous(rope) || rope->view_src != nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(w) || w->ne[0] != ncols || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (rope->ne[0] != ncols || rope->ne[3] != 1) {
        return false;
    }
    const bool same_3d = (rms->ne[1] == rope->ne[1] && rms->ne[2] == rope->ne[2]);
    const bool flat_2d = (rope->ne[1] == 1 && rms->ne[2] == 1 && rms->ne[1] == rope->ne[2]);
    if (!same_3d && !flat_2d) {
        return false;
    }
    const int64_t n_heads = rope->ne[1];
    const int64_t n_tok   = rope->ne[2];
    if (n_heads < 1 || n_tok < 1 || (!any_width && n_tok > Q4P_QKNR_MAX_T)) {
        return false;
    }
    if (n_heads > INT32_MAX || n_tok > INT32_MAX || n_heads * n_tok > INT32_MAX) {
        return false;
    }

    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    if (eps < 0.0f) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    const int mode   = ((const int32_t *) rope->op_params)[2];
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0 || n_dims <= 0 || n_dims > ncols || (n_dims % 2) != 0) {
        return false;
    }
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
            mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }
    const bool is_multi = (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE);
    const ggml_tensor * pos = rope->src[1];
    if (pos == nullptr || pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos)) {
        return false;
    }
    if (is_multi) {
        if (pos->ne[0] / 4 < n_tok) {
            return false;
        }
        int64_t sec_sum = 0;
        for (int s = 0; s < 4; ++s) {
            const int sv = ((const int32_t *) rope->op_params)[11 + s];
            if (sv < 0 || sv > INT_MAX / 3) {
                return false;
            }
            sec_sum += sv;
        }
        const int s0 = ((const int32_t *) rope->op_params)[11];
        const int s1 = ((const int32_t *) rope->op_params)[12];
        const int s2 = ((const int32_t *) rope->op_params)[13];
        if (sec_sum <= 0 || sec_sum > INT_MAX || (s0 <= 0 && s1 <= 0 && s2 <= 0)) {
            return false;
        }
    } else {
        if (pos->ne[0] < n_tok) {
            return false;
        }
    }

    const ggml_tensor * ff = rope->src[2];
    if (ff != nullptr && (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff) || ff->ne[0] < n_dims / 2)) {
        return false;
    }

    return true;
}

static q4p_nr_kargs q4p_make_nr_kargs(const q4p_qknr_nr_desc & d) {
    q4p_nr_kargs a{};
    if (d.rms == nullptr) {
        return a;
    }
    const ggml_tensor * x    = d.rms->src[0];
    const ggml_tensor * rope = d.rope;

    a.x         = (const float *) x->data;
    a.mul       = (const float *) d.w->data;
    a.dst       = d.wht != nullptr ? (float *) d.wht->data : (d.write_dst ? (float *) rope->data : nullptr);
    a.do_wht256 = (d.wht != nullptr);
    a.ncols     = (int32_t) x->ne[0];
    a.n_heads   = (int32_t) rope->ne[1];
    a.n_tok     = (int32_t) rope->ne[2];

    const bool flat_2d = (rope->ne[1] == 1 && d.rms->ne[2] == 1 && d.rms->ne[1] == rope->ne[2]);
    if (flat_2d) {
        a.sx1 = 0;
        a.sx2 = (int64_t) (x->nb[1] / sizeof(float));
    } else {
        a.sx1 = (int64_t) (x->nb[1] / sizeof(float));
        a.sx2 = (int64_t) (x->nb[2] / sizeof(float));
    }
    if (d.wht != nullptr) {
        a.sd1 = 256;
        a.sd2 = (int64_t) rope->ne[1] * 256;
    } else {
        a.sd1 = (int64_t) (rope->nb[1] / sizeof(float));
        a.sd2 = (int64_t) (rope->nb[2] / sizeof(float));
    }

    memcpy(&a.eps, d.rms->op_params, sizeof(float));

    const int32_t * rp = (const int32_t *) rope->op_params;
    const int n_dims     = rp[1];
    const int raw_mode   = rp[2];
    const int n_ctx_orig = rp[4];

    float freq_base   = 0.0f;
    float freq_scale  = 0.0f;
    float ext_factor  = 0.0f;
    float attn_factor = 0.0f;
    float beta_fast   = 0.0f;
    float beta_slow   = 0.0f;
    memcpy(&freq_base,   rp +  5, sizeof(float));
    memcpy(&freq_scale,  rp +  6, sizeof(float));
    memcpy(&ext_factor,  rp +  7, sizeof(float));
    memcpy(&attn_factor, rp +  8, sizeof(float));
    memcpy(&beta_fast,   rp +  9, sizeof(float));
    memcpy(&beta_slow,   rp + 10, sizeof(float));

    float corr[2] = { 0.0f, 0.0f };
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), corr);

    a.rope.pos          = (const int32_t *) rope->src[1]->data;
    a.rope.freq_factors = rope->src[2] != nullptr ? (const float *) rope->src[2]->data : nullptr;
    a.rope.n_dims       = n_dims;
    a.rope.mode         = raw_mode == GGML_ROPE_TYPE_IMROPE ? 3
                        : raw_mode == GGML_ROPE_TYPE_MROPE  ? 2
                        : (raw_mode & GGML_ROPE_TYPE_NEOX)  ? 1 : 0;
    a.rope.freq_scale   = freq_scale;
    a.rope.ext_factor   = ext_factor;
    a.rope.attn_factor  = attn_factor;
    a.rope.corr_dims_0  = corr[0];
    a.rope.corr_dims_1  = corr[1];
    a.rope.theta_scale  = powf(freq_base, -2.0f / n_dims);
    a.rope.sec0         = rp[11];
    a.rope.sec1         = rp[12];
    a.rope.sec2         = rp[13];
    a.rope.sec3         = rp[14];
    return a;
}

static q4p_kv_kargs q4p_make_kv_kargs(const q4p_qknr_kv_desc & d, const int32_t fused_chunk_cols) {
    q4p_kv_kargs a{};
    if (d.sr == nullptr || d.kind == Q4P_QKNR_KV_NONE) {
        return a;
    }
    const ggml_tensor * sr   = d.sr;
    const ggml_tensor * src0 = sr->src[0];
    const ggml_tensor * src1 = sr->src[1];
    const bool          i64  = (src1->type == GGML_TYPE_I64);
    const size_t        isz  = i64 ? sizeof(int64_t) : sizeof(int32_t);

    a.src0    = (const float *) src0->data;
    a.src1    = src1->data;
    a.dst     = (char *) sr->data;
    a.ne00    = (int32_t) src0->ne[0];
    a.n_tok   = (int32_t) src0->ne[1];
    a.s01     = (int64_t) (src0->nb[1] / sizeof(float));
    a.s10     = (int64_t) (src1->nb[0] / isz);
    a.dst_nb1 = (int64_t) sr->nb[1];
    a.kind    = (int32_t) d.kind;
    a.idx_i64 = i64;

    if (fused_chunk_cols > 0) {
        a.chunk_cols = fused_chunk_cols;
        a.n_chunks   = a.ne00 / fused_chunk_cols;
    } else if (d.kind == Q4P_QKNR_KV_SJKV256) {
        a.chunk_cols = Q4P_QKNR_SJ_GRP;
        a.n_chunks   = a.ne00 / Q4P_QKNR_SJ_GRP;
    } else {
        a.chunk_cols = Q4P_QKNR_THREADS;
        a.n_chunks   = (a.ne00 + Q4P_QKNR_THREADS - 1) / Q4P_QKNR_THREADS;
    }

    if (d.kind == Q4P_QKNR_KV_SJKV256) {
        a.sink_rows            = ggml_get_op_params_i32(sr, 2);
        a.sink_rows_per_stream = ggml_get_op_params_i32(sr, 4);
        a.sink = a.sink_rows > 0 ? (char *) sr->data + (size_t) ggml_get_op_params_i32(sr, 3) * sr->nb[1] : nullptr;
        a.sink_stream_bytes    = (size_t) a.sink_rows_per_stream * sr->nb[1];
    }
    return a;
}

// Prompt batches with F16 cache rows: amp-qkp.cu
static bool q4p_qknr_amp(
        ggml_backend_cuda_context &  ctx,
        const q4p_qknr_launch_desc & desc,
        const q4p_nr_kargs &         q,
        const q4p_nr_kargs &         k,
        const q4p_kv_kargs &         kv_k,
        const q4p_kv_kargs &         kv_v) {
    ggml_cuda_amp_qkp_rows part[3] = {};
    const auto normed = [](ggml_cuda_amp_qkp_rows & p, const q4p_nr_kargs & a) {
        p.x = a.x; p.sx1 = a.sx1; p.sx2 = a.sx2; p.gamma = a.mul; p.eps = a.eps; p.dst = a.dst; p.sd1 = a.sd1; p.sd2 = a.sd2;
        p.D = a.ncols; p.H = a.n_heads; p.n = a.n_tok;
        p.pos = a.rope.pos; p.freq_factors = a.rope.freq_factors; p.mode = a.rope.mode;
        p.sec[0] = a.rope.sec0; p.sec[1] = a.rope.sec1; p.sec[2] = a.rope.sec2; p.sec[3] = a.rope.sec3;
        p.freq_scale = a.rope.freq_scale; p.ext_factor = a.rope.ext_factor; p.attn_factor = a.rope.attn_factor;
        p.corr0 = a.rope.corr_dims_0; p.corr1 = a.rope.corr_dims_1; p.theta_scale = a.rope.theta_scale;
        return a.rope.n_dims == a.ncols && !a.do_wht256;
    };
    const auto stored = [](ggml_cuda_amp_qkp_rows & p, const q4p_kv_kargs & a) {
        p.cache = a.dst; p.cache_nb = a.dst_nb1; p.idx = a.src1; p.idx_step = a.s10; p.idx_i64 = a.idx_i64;
        return a.kind == Q4P_QKNR_KV_F16;
    };
    const bool has_kv_k = desc.kv_k.sr != nullptr, has_kv_v = desc.kv_v.sr != nullptr;
    if ((desc.q.rms && !normed(part[0], q)) || (desc.k.rms && (!normed(part[1], k) || (has_kv_k && !stored(part[1], kv_k)))) || (!desc.q.rms && !desc.k.rms)) {
        return false;
    }
    const int D = desc.k.rms ? k.ncols : q.ncols;
    const auto plain = [&](ggml_cuda_amp_qkp_rows & p, const q4p_kv_kargs & a) {
        p.x = a.src0; p.sx1 = D; p.sx2 = a.s01; p.D = D; p.H = a.ne00/D; p.n = a.n_tok; p.mode = 1;
        return a.ne00 % D == 0 && stored(p, a);
    };
    if ((!desc.k.rms && has_kv_k && !plain(part[1], kv_k)) || (has_kv_v && !plain(part[2], kv_v))) {
        return false;
    }
    return ggml_cuda_amp_qkp(ctx, part);
}

static bool q4p_qknr_launch(
        ggml_backend_cuda_context &  ctx,
        const q4p_qknr_launch_desc & desc) {
    const bool has_q    = desc.q.rms != nullptr;
    const bool has_k_nr = desc.k.rms != nullptr;
    const bool has_kv_k = desc.kv_k.sr != nullptr && desc.kv_k.kind != Q4P_QKNR_KV_NONE;
    const bool has_kv_v = desc.kv_v.sr != nullptr && desc.kv_v.kind != Q4P_QKNR_KV_NONE;

    const bool is_sj = (has_kv_k && desc.kv_k.kind == Q4P_QKNR_KV_SJKV256) ||
                       (has_kv_v && desc.kv_v.kind == Q4P_QKNR_KV_SJKV256);
    if (is_sj) {
        if ((has_kv_k && desc.kv_k.kind != Q4P_QKNR_KV_SJKV256) ||
                (has_kv_v && desc.kv_v.kind != Q4P_QKNR_KV_SJKV256)) {
            return false;
        }
        if (has_k_nr && (!has_kv_k || desc.k.rms->src[0]->ne[0] != Q4P_QKNR_SJ_GRP)) {
            return false;
        }
    }

    const q4p_nr_kargs q_a  = q4p_make_nr_kargs(desc.q);
    const q4p_nr_kargs k_a  = q4p_make_nr_kargs(desc.k);
    const q4p_kv_kargs kk_a = q4p_make_kv_kargs(desc.kv_k, has_k_nr ? k_a.ncols : 0);
    const q4p_kv_kargs kv_a = q4p_make_kv_kargs(desc.kv_v, 0);

    const int64_t n_q = has_q ? (int64_t) q_a.n_heads * q_a.n_tok : 0;
    const int64_t n_k = has_k_nr ? (int64_t) k_a.n_heads * k_a.n_tok
                      : has_kv_k ? (int64_t) kk_a.n_chunks * kk_a.n_tok : 0;
    const int64_t n_v = has_kv_v ? (int64_t) kv_a.n_chunks * kv_a.n_tok : 0;
    const int64_t total_blks = n_q + n_k + n_v;
    if (total_blks <= 0 || total_blks > INT_MAX) {
        return false;
    }

    if (!is_sj && ggml_cuda_q4p_qknr_mode() != 2 && q4p_qknr_amp(ctx, desc, q_a, k_a, kk_a, kv_a)) {
        g_q4p_qknr_count.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    cudaStream_t stream = ctx.stream();
    if (is_sj) {
        k_q4p_qknr_sjkvarn<<<(int) total_blks, Q4P_QKNR_THREADS, 0, stream>>>(
            q_a, k_a, kk_a, kv_a, (int) n_q, (int) n_k, has_k_nr);
    } else {
        k_q4p_qknr_plain<<<(int) total_blks, Q4P_QKNR_THREADS, 0, stream>>>(
            q_a, k_a, kk_a, kv_a, (int) n_q, (int) n_k, has_k_nr);
    }
    CUDA_CHECK(cudaGetLastError());

    if (desc.q.wht != nullptr) {
        static std::atomic<bool> logged_qwht{false};
        if (!logged_qwht.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_WARN("[Q4_QKNR_QWHT] engaged (mode=%d, nq=%d, T=%d)\n",
                    q4_qknr_qwht_mode(), q_a.n_heads, q_a.n_tok);
        }
    }
    g_q4p_qknr_count.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        const char * kv_tag = is_sj ? "SJ-KVaRN"
            : (has_kv_k && desc.kv_k.kind == Q4P_QKNR_KV_F16) ? "F16"
            : (has_kv_k && desc.kv_k.kind == Q4P_QKNR_KV_F32) ? "F32" : "none";
        GGML_LOG_INFO("[Q4P-QKNR] active (Q=%d K=%d KV_K=%s KV_V=%d, head=%d, nq=%d, nk=%d, T=%d, blks=%lld, mode=%s)\n",
                has_q ? 1 : 0, has_k_nr ? 1 : 0, kv_tag, has_kv_v ? 1 : 0,
                has_q ? q_a.ncols : (has_k_nr ? k_a.ncols : kk_a.ne00),
                has_q ? q_a.n_heads : 0, has_k_nr ? k_a.n_heads : 0,
                has_q ? q_a.n_tok : (has_k_nr ? k_a.n_tok : kk_a.n_tok),
                (long long) total_blks, ggml_cuda_q4p_qknr_mode() == 2 ? "check" : "on");
    }
    return true;
}

// ---- On-GPU 0-ULP bit-identity verification helpers (GGML_CUDA_Q4P_QKNR=check only) ----

static __global__ void k_q4p_qknr_bitcheck_u8(
        const uint8_t * actual,
        const uint8_t * reference,
        const size_t    nbytes) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nbytes && actual[i] != reference[i]) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        asm volatile("trap;");
#endif
    }
}

static void q4p_qknr_bitcheck_u8(
        const void * actual,
        const void * reference,
        const size_t nbytes,
        cudaStream_t stream) {
    if (nbytes == 0) {
        return;
    }
    const int threads = 256;
    const int blocks  = (int) ((nbytes + threads - 1) / threads);
    k_q4p_qknr_bitcheck_u8<<<blocks, threads, 0, stream>>>(
        (const uint8_t *) actual, (const uint8_t *) reference, nbytes);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void k_q4p_qknr_gather_kv_rows(
        const q4p_kv_kargs kv,
        const size_t       row_bytes,
        uint8_t *          out_rows,
        uint8_t *          out_sink) {
    const int tok = blockIdx.x;
    const int64_t dst_row = q4p_load_dst_row(kv, tok);
    const uint8_t * src_r = (const uint8_t *) (kv.dst + dst_row * kv.dst_nb1);
    uint8_t       * dst_r = out_rows + (size_t) tok * row_bytes;
    for (size_t b = threadIdx.x; b < row_bytes; b += blockDim.x) {
        dst_r[b] = src_r[b];
    }
    if (out_sink != nullptr && kv.sink != nullptr && dst_row >= 0) {
        int64_t srow = dst_row;
        const char * sbase = kv.sink;
        if (kv.sink_rows_per_stream > 0) {
            const int64_t s = srow / kv.sink_rows_per_stream;
            srow  -= s * kv.sink_rows_per_stream;
            sbase += s * kv.sink_stream_bytes;
        }
        const size_t sink_row_bytes = (size_t) kv.ne00 * sizeof(half);
        uint8_t * ds = out_sink + (size_t) tok * sink_row_bytes;
        if (srow < kv.sink_rows) {
            const uint8_t * ss = (const uint8_t *) (sbase + (size_t) srow * sink_row_bytes);
            for (size_t b = threadIdx.x; b < sink_row_bytes; b += blockDim.x) {
                ds[b] = ss[b];
            }
        }
    }
}

static __global__ void k_q4p_qknr_bitcheck_kv_rows(
        const q4p_kv_kargs kv,
        const size_t       row_bytes,
        const uint8_t *    saved_rows,
        const uint8_t *    saved_sink) {
    const int tok = blockIdx.x;
    const int64_t dst_row = q4p_load_dst_row(kv, tok);
    const uint8_t * ref_r = (const uint8_t *) (kv.dst + dst_row * kv.dst_nb1);
    const uint8_t * act_r = saved_rows + (size_t) tok * row_bytes;
    for (size_t b = threadIdx.x; b < row_bytes; b += blockDim.x) {
        if (act_r[b] != ref_r[b]) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            asm volatile("trap;");
#endif
        }
    }
    if (saved_sink != nullptr && kv.sink != nullptr && dst_row >= 0) {
        int64_t srow = dst_row;
        const char * sbase = kv.sink;
        if (kv.sink_rows_per_stream > 0) {
            const int64_t s = srow / kv.sink_rows_per_stream;
            srow  -= s * kv.sink_rows_per_stream;
            sbase += s * kv.sink_stream_bytes;
        }
        if (srow < kv.sink_rows) {
            const size_t sink_row_bytes = (size_t) kv.ne00 * sizeof(half);
            const uint8_t * ref_s = (const uint8_t *) (sbase + (size_t) srow * sink_row_bytes);
            const uint8_t * act_s = saved_sink + (size_t) tok * sink_row_bytes;
            for (size_t b = threadIdx.x; b < sink_row_bytes; b += blockDim.x) {
                if (act_s[b] != ref_s[b]) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                    asm volatile("trap;");
#endif
                }
            }
        }
    }
}

static void q4p_qknr_gather_kv_rows(
        const ggml_tensor * sr,
        void *              dst_rows_buf,
        void *              dst_sink_buf,
        cudaStream_t        stream) {
    const q4p_qknr_kv_kind kind = q4p_qknr_kv_kind_of(sr, /*any_width =*/ true);
    GGML_ASSERT(kind != Q4P_QKNR_KV_NONE);
    q4p_qknr_kv_desc d{ const_cast<ggml_tensor *>(sr), kind };
    const q4p_kv_kargs kv = q4p_make_kv_kargs(d, 0);
    const size_t row_bytes = ggml_row_size(sr->type, sr->ne[0]);
    k_q4p_qknr_gather_kv_rows<<<kv.n_tok, 256, 0, stream>>>(
        kv, row_bytes, (uint8_t *) dst_rows_buf, (uint8_t *) dst_sink_buf);
    CUDA_CHECK(cudaGetLastError());
}

static void q4p_qknr_bitcheck_kv_rows(
        const ggml_tensor * sr,
        const void *        saved_rows_buf,
        const void *        saved_sink_buf,
        cudaStream_t        stream) {
    const q4p_qknr_kv_kind kind = q4p_qknr_kv_kind_of(sr, /*any_width =*/ true);
    GGML_ASSERT(kind != Q4P_QKNR_KV_NONE);
    q4p_qknr_kv_desc d{ const_cast<ggml_tensor *>(sr), kind };
    const q4p_kv_kargs kv = q4p_make_kv_kargs(d, 0);
    const size_t row_bytes = ggml_row_size(sr->type, sr->ne[0]);
    k_q4p_qknr_bitcheck_kv_rows<<<kv.n_tok, 256, 0, stream>>>(
        kv, row_bytes, (const uint8_t *) saved_rows_buf, (const uint8_t *) saved_sink_buf);
    CUDA_CHECK(cudaGetLastError());
}

// ---- Graph matching, dispatch, alloc_deps, and [QKVSIDE] extension ----

static const ggml_tensor * q4p_qknr_base(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static bool q4p_qknr_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_nbytes(a);
    const char * b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static int q4p_qknr_next_real(
        const ggml_cgraph *    cgraph,
        int                    j,
        q4p_qknr_tensor_pred_t is_view_or_noop) {
    while (j < cgraph->n_nodes && is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    return j;
}

static bool q4p_qknr_views_of_zero(const ggml_tensor * s, const ggml_tensor * target) {
    int hops = 0;
    while (s != nullptr && s != target && hops < 4) {
        if ((s->op != GGML_OP_VIEW && s->op != GGML_OP_RESHAPE) || s->view_offs != 0 || !ggml_is_contiguous(s)) {
            return false;
        }
        s = s->src[0];
        ++hops;
    }
    return s == target;
}

static bool q4p_qknr_match_nr_chain(
        const ggml_cgraph * cgraph,
        const ggml_cgraph * full_g,
        const int           idx,
        const bool          any_width,
        q4p_qknr_nr_desc &  out,
        int &               out_last) {
    if (idx + 2 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * rms = cgraph->nodes[idx];
    if (rms->op != GGML_OP_RMS_NORM || (rms->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(full_g, idx) != 1) {
        return false;
    }
    const int idx_mul = idx + 1;
    ggml_tensor * mul = cgraph->nodes[idx_mul];
    if (mul->op != GGML_OP_MUL || (mul->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(full_g, idx_mul) != 1) {
        return false;
    }
    const ggml_tensor * w = nullptr;
    if (mul->src[0] == rms) {
        w = mul->src[1];
    } else if (mul->src[1] == rms) {
        w = mul->src[0];
    } else {
        return false;
    }

    const ggml_tensor * cur = mul;
    int j = idx_mul + 1;
    while (j < cgraph->n_nodes && j <= idx_mul + 2 &&
            (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW)) {
        const ggml_tensor * v = cgraph->nodes[j];
        if (v->src[0] != cur || v->view_offs != 0 || !ggml_is_contiguous(v) ||
                (v->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(full_g, j) != 1) {
            return false;
        }
        cur = v;
        ++j;
    }
    if (j >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * rope = cgraph->nodes[j];
    if (rope->op != GGML_OP_ROPE || rope->src[0] != cur || !(rope->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return false;
    }
    if (!q4p_qknr_nr_supported(rms, mul, w, rope, any_width)) {
        return false;
    }

    out.rms       = rms;
    out.mul       = mul;
    out.w         = w;
    out.rope      = rope;
    out.write_dst = true;
    out_last      = j;
    return true;
}

static bool q4p_qknr_match_kv_for_k(
        const ggml_cgraph *    cgraph,
        const ggml_cgraph *    full_g,
        const ggml_tensor *    k_rope,
        const int              k_rope_idx,
        const bool             any_width,
        q4p_qknr_tensor_pred_t is_view_or_noop,
        q4p_qknr_tensor_pred_t is_kv_stream,
        q4p_qknr_kv_desc &     out,
        int &                  out_last,
        bool &                 out_k_dead) {
    int j = k_rope_idx + 1;
    int view_hops = 0;
    while (j < cgraph->n_nodes && view_hops < 4 && is_view_or_noop(cgraph->nodes[j])) {
        ++j;
        ++view_hops;
    }
    if (j >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * sr = cgraph->nodes[j];
    if (sr->op != GGML_OP_SET_ROWS || is_kv_stream(sr)) {
        return false;
    }
    const q4p_qknr_kv_kind kind = q4p_qknr_kv_kind_of(sr, any_width);
    if (kind == Q4P_QKNR_KV_NONE) {
        return false;
    }
    if (kind == Q4P_QKNR_KV_SJKV256 && k_rope->ne[0] != Q4P_QKNR_SJ_GRP) {
        return false;
    }
    const ggml_tensor * s0 = sr->src[0];
    if (!q4p_qknr_views_of_zero(s0, k_rope) ||
            s0->ne[0] != k_rope->ne[0] * k_rope->ne[1] || s0->ne[1] != k_rope->ne[2]) {
        return false;
    }

    // Kcur F32 output can be elided only if k_rope and every intermediate view hop to s0 have use_count == 1
    // in the full graph and are not flagged OUTPUT.
    bool k_dead = !(k_rope->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(full_g, k_rope_idx) == 1;
    const ggml_tensor * cur_v = s0;
    while (k_dead && cur_v != k_rope) {
        bool found_v = false;
        for (int v = k_rope_idx + 1; v < j; ++v) {
            if (cgraph->nodes[v] == cur_v) {
                found_v = !(cur_v->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(full_g, v) == 1;
                break;
            }
        }
        k_dead = found_v;
        cur_v  = cur_v->src[0];
    }

    out.sr     = sr;
    out.kind   = kind;
    out_last   = j;
    out_k_dead = k_dead;
    return true;
}

static bool q4p_qknr_match_kv_after(
        const ggml_cgraph *    cgraph,
        const int              start_idx,
        const bool             any_width,
        q4p_qknr_tensor_pred_t is_view_or_noop,
        q4p_qknr_tensor_pred_t is_kv_stream,
        q4p_qknr_kv_desc &     out,
        int &                  out_last) {
    int j = start_idx;
    int view_hops = 0;
    while (j < cgraph->n_nodes && view_hops < 4 && is_view_or_noop(cgraph->nodes[j])) {
        ++j;
        ++view_hops;
    }
    if (j >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * sr = cgraph->nodes[j];
    if (sr->op != GGML_OP_SET_ROWS || is_kv_stream(sr)) {
        return false;
    }
    const q4p_qknr_kv_kind kind = q4p_qknr_kv_kind_of(sr, any_width);
    if (kind == Q4P_QKNR_KV_NONE) {
        return false;
    }
    out.sr   = sr;
    out.kind = kind;
    out_last = j;
    return true;
}

static bool q4p_qknr_match_at(
        const ggml_cgraph *    cgraph,
        const int              i,
        q4p_qknr_match &       m,
        const bool             allow_prefill,
        const bool             at_eval_time,
        const ggml_cgraph *    full_g,
        q4p_qknr_tensor_pred_t is_view_or_noop,
        q4p_qknr_tensor_pred_t is_kv_stream) {
    const bool any_width = allow_prefill;
    m = q4p_qknr_match{};
    if (full_g == nullptr) {
        full_g = cgraph;
    }
    if (i < 0 || i >= cgraph->n_nodes) {
        return false;
    }
    const ggml_op op0 = cgraph->nodes[i]->op;
    if (op0 == GGML_OP_RMS_NORM) {
        q4p_qknr_nr_desc nr0;
        int last0 = -1;
        if (!q4p_qknr_match_nr_chain(cgraph, full_g, i, any_width, nr0, last0)) {
            return false;
        }

        // Check for a second norm+rope chain (K following Q, separated only by zero-cost views/reshapes)
        const int j1 = q4p_qknr_next_real(cgraph, last0 + 1, is_view_or_noop);
        q4p_qknr_nr_desc nr1;
        int last1 = -1;
        bool has_nr1 = false;
        if (j1 < cgraph->n_nodes && j1 <= last0 + 6 && cgraph->nodes[j1]->op == GGML_OP_RMS_NORM &&
                q4p_qknr_match_nr_chain(cgraph, full_g, j1, any_width, nr1, last1) &&
                q4p_qknr_base(nr1.rms->src[0]) != q4p_qknr_base(nr0.rope)) {
            has_nr1 = true;
        }

        if (has_nr1) {
            m.desc.q   = nr0;
            m.desc.k   = nr1;
            m.last_idx = last1;

            q4p_qknr_kv_desc kk;
            int last_kk = -1;
            bool k_dead = false;
            if (q4p_qknr_match_kv_for_k(cgraph, full_g, nr1.rope, last1, any_width,
                    is_view_or_noop, is_kv_stream, kk, last_kk, k_dead)) {
                m.desc.kv_k        = kk;
                m.desc.k.write_dst = !k_dead;
                m.last_idx         = last_kk;

                q4p_qknr_kv_desc kv;
                int last_kv = -1;
                if (q4p_qknr_match_kv_after(cgraph, last_kk + 1, any_width,
                        is_view_or_noop, is_kv_stream, kv, last_kv) &&
                        ((kk.kind == Q4P_QKNR_KV_SJKV256) == (kv.kind == Q4P_QKNR_KV_SJKV256)) &&
                        q4p_qknr_base(kv.sr) != q4p_qknr_base(kk.sr) &&
                        q4p_qknr_base(kv.sr->src[0]) != q4p_qknr_base(nr0.rope) &&
                        q4p_qknr_base(kv.sr->src[0]) != q4p_qknr_base(nr1.rope)) {
                    m.desc.kv_v = kv;
                    m.last_idx  = last_kv;
                }
            }
        } else {
            // Single norm+rope chain: check if followed by cpy_k [+ cpy_v] (MTP catch-up or standalone K)
            q4p_qknr_kv_desc kk;
            int last_kk = -1;
            bool k_dead = false;
            if (q4p_qknr_match_kv_for_k(cgraph, full_g, nr0.rope, last0, any_width,
                    is_view_or_noop, is_kv_stream, kk, last_kk, k_dead)) {
                m.desc.k           = nr0;
                m.desc.k.write_dst = !k_dead;
                m.desc.kv_k        = kk;
                m.last_idx         = last_kk;

                q4p_qknr_kv_desc kv;
                int last_kv = -1;
                if (q4p_qknr_match_kv_after(cgraph, last_kk + 1, any_width,
                        is_view_or_noop, is_kv_stream, kv, last_kv) &&
                        ((kk.kind == Q4P_QKNR_KV_SJKV256) == (kv.kind == Q4P_QKNR_KV_SJKV256)) &&
                        q4p_qknr_base(kv.sr) != q4p_qknr_base(kk.sr) &&
                        q4p_qknr_base(kv.sr->src[0]) != q4p_qknr_base(nr0.rope)) {
                    m.desc.kv_v = kv;
                    m.last_idx  = last_kv;
                }
            } else {
                // Standalone RMS_NORM + MUL + ROPE (e.g. indexer_q, standalone Qcur or Kcur)
                m.desc.q   = nr0;
                m.last_idx = last0;
                // [Q4_QKNR_QWHT] Fuse trailing TURBO_WHT(plain256) on standalone Q (q_sj_kvarn_rot).
                // At alloc-deps time (!at_eval_time), match width-independently when prefill QKNR is on so reserved
                // prefill and decode graphs have identical alloc-dep node topology.
                const bool want_qwht = at_eval_time
                    ? q4_qknr_qwht_on_for_tok(nr0.rope->ne[2])
                    : (q4_qknr_qwht_mode() > 0 || (q4_qknr_qwht_mode() < 0 && q4p_qknr_prefill_enabled()));
                if (want_qwht && nr0.rope->ne[0] == 256 && ggml_is_contiguous(nr0.rope) &&
                        (nr0.rope->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_node_get_use_count(full_g, last0) == 1) {
                    const int j_wht = q4p_qknr_next_real(cgraph, last0 + 1, is_view_or_noop);
                    if (j_wht < cgraph->n_nodes && j_wht <= last0 + 4 && cgraph->nodes[j_wht]->op == GGML_OP_TURBO_WHT) {
                        ggml_tensor * wht = cgraph->nodes[j_wht];
                        int grp = 0;
                        memcpy(&grp, wht->op_params + sizeof(int), sizeof(int));
                        bool views_ok = (wht->src[0] != nullptr) && q4p_qknr_views_of_zero(wht->src[0], nr0.rope);
                        for (int vj = last0 + 1; vj < j_wht && views_ok; ++vj) {
                            const ggml_tensor * vt = cgraph->nodes[vj];
                            if ((vt->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                                    ggml_node_get_use_count(full_g, vj) != 1 ||
                                    !q4p_qknr_views_of_zero(vt, nr0.rope)) {
                                views_ok = false;
                            }
                        }
                        const bool ptr_ok = !at_eval_time || (((uintptr_t) wht->data & 15u) == 0u);
                        if (views_ok && ptr_ok && (wht->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                                wht->src[1] == nullptr && grp == 256 &&
                                wht->type == GGML_TYPE_F32 && ggml_is_contiguous(wht) &&
                                wht->ne[0] == 256 && ggml_nelements(wht) == ggml_nelements(nr0.rope)) {
                            m.desc.q.wht = wht;
                            m.last_idx   = j_wht;
                        }
                    }
                }
            }
        }
    } else if (op0 == GGML_OP_SET_ROWS) {
        // Standalone cpy_k + cpy_v pair
        if (is_kv_stream(cgraph->nodes[i])) {
            return false;
        }
        const q4p_qknr_kv_kind k0 = q4p_qknr_kv_kind_of(cgraph->nodes[i], any_width);
        if (k0 == Q4P_QKNR_KV_NONE) {
            return false;
        }
        q4p_qknr_kv_desc kv1;
        int last1 = -1;
        if (!q4p_qknr_match_kv_after(cgraph, i + 1, any_width,
                is_view_or_noop, is_kv_stream, kv1, last1) ||
                ((k0 == Q4P_QKNR_KV_SJKV256) != (kv1.kind == Q4P_QKNR_KV_SJKV256)) ||
                q4p_qknr_base(kv1.sr) == q4p_qknr_base(cgraph->nodes[i])) {
            return false;
        }
        m.desc.kv_k = { cgraph->nodes[i], k0 };
        m.desc.kv_v = kv1;
        m.last_idx  = last1;
    } else {
        return false;
    }

    // Verify no output aliases any input or another output (when pointers are allocated at eval time)
    if (at_eval_time) {
        const ggml_tensor * outs[4] = {
            m.desc.q.rms != nullptr ? (m.desc.q.wht != nullptr ? m.desc.q.wht : m.desc.q.rope) : nullptr,
            (m.desc.k.rms != nullptr && m.desc.k.write_dst) ? m.desc.k.rope : nullptr,
            m.desc.kv_k.sr,
            m.desc.kv_v.sr,
        };
        const ggml_tensor * ins[12] = {
            m.desc.q.rms ? m.desc.q.rms->src[0] : nullptr,
            m.desc.q.w,
            m.desc.q.rope ? m.desc.q.rope->src[1] : nullptr,
            m.desc.q.rope ? m.desc.q.rope->src[2] : nullptr,
            m.desc.k.rms ? m.desc.k.rms->src[0] : nullptr,
            m.desc.k.w,
            m.desc.k.rope ? m.desc.k.rope->src[1] : nullptr,
            m.desc.k.rope ? m.desc.k.rope->src[2] : nullptr,
            (m.desc.kv_k.sr && !m.desc.k.rms) ? m.desc.kv_k.sr->src[0] : nullptr,
            m.desc.kv_k.sr ? m.desc.kv_k.sr->src[1] : nullptr,
            m.desc.kv_v.sr ? m.desc.kv_v.sr->src[0] : nullptr,
            m.desc.kv_v.sr ? m.desc.kv_v.sr->src[1] : nullptr,
        };
        for (int a = 0; a < 4; ++a) {
            if (!outs[a]) {
                continue;
            }
            const ggml_tensor * ob = q4p_qknr_base(outs[a]);
            for (int b = a + 1; b < 4; ++b) {
                if (outs[b] && q4p_qknr_overlap(ob, q4p_qknr_base(outs[b]))) {
                    return false;
                }
            }
            for (const ggml_tensor * in : ins) {
                if (in && q4p_qknr_overlap(ob, q4p_qknr_base(in))) {
                    return false;
                }
            }
        }
    }
    return true;
}

int ggml_cuda_try_fuse_q4p_qknr(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph *               cgraph,
        const int                   i,
        const ggml_cgraph *         full_g,
        q4p_qknr_tensor_pred_t      is_view_or_noop,
        q4p_qknr_tensor_pred_t      is_kv_stream) {
    const int mode = ggml_cuda_q4p_qknr_mode();
    if (mode == 0 || !ctx.stream_context().concurrent_events.empty()) {
        return -1;
    }
    const ggml_op op0 = cgraph->nodes[i]->op;
    if (op0 != GGML_OP_RMS_NORM && op0 != GGML_OP_SET_ROWS) {
        return -1;
    }
    q4p_qknr_match m;
    if (!q4p_qknr_match_at(cgraph, i, m, q4p_qknr_prefill_enabled(), /*at_eval_time =*/ true, full_g, is_view_or_noop, is_kv_stream)) {
        return -1;
    }

    const bool run_check = (mode == 2) || (m.desc.q.wht != nullptr && q4_qknr_qwht_mode() == 2);
    if (run_check) {
        // On-GPU 0-ULP bit-identity check: run fused kernel into real outputs, snapshot them into pool
        // scratch, run the exact unfused CUDA ops (using scratch for intermediate mul/k_rope), and trap on
        // any 1-bit difference across Qcur, Kcur, KV cache rows, and SJ-KVaRN F16 sink rows.
        if (!q4p_qknr_launch(ctx, m.desc)) {
            return -1;
        }
        cudaStream_t stream = ctx.stream();

        const ggml_tensor * q_final = m.desc.q.wht != nullptr ? m.desc.q.wht : m.desc.q.rope;
        const size_t q_bytes = m.desc.q.rms ? ggml_nbytes(q_final) : 0;
        const size_t k_bytes = (m.desc.k.rms && m.desc.k.write_dst) ? ggml_nbytes(m.desc.k.rope) : 0;
        const size_t kk_row_bytes = m.desc.kv_k.sr
            ? ggml_row_size(m.desc.kv_k.sr->type, m.desc.kv_k.sr->ne[0]) * (size_t) m.desc.kv_k.sr->src[0]->ne[1] : 0;
        const size_t kv_row_bytes = m.desc.kv_v.sr
            ? ggml_row_size(m.desc.kv_v.sr->type, m.desc.kv_v.sr->ne[0]) * (size_t) m.desc.kv_v.sr->src[0]->ne[1] : 0;
        const size_t kk_sink_bytes = (m.desc.kv_k.kind == Q4P_QKNR_KV_SJKV256 && ggml_get_op_params_i32(m.desc.kv_k.sr, 2) > 0)
            ? (size_t) m.desc.kv_k.sr->src[0]->ne[0] * (size_t) m.desc.kv_k.sr->src[0]->ne[1] * sizeof(half) : 0;
        const size_t kv_sink_bytes = (m.desc.kv_v.kind == Q4P_QKNR_KV_SJKV256 && ggml_get_op_params_i32(m.desc.kv_v.sr, 2) > 0)
            ? (size_t) m.desc.kv_v.sr->src[0]->ne[0] * (size_t) m.desc.kv_v.sr->src[0]->ne[1] * sizeof(half) : 0;

        ggml_cuda_pool_alloc<uint8_t> snap_q(ctx.pool(), q_bytes);
        ggml_cuda_pool_alloc<uint8_t> snap_k(ctx.pool(), k_bytes);
        ggml_cuda_pool_alloc<uint8_t> snap_kk(ctx.pool(), kk_row_bytes);
        ggml_cuda_pool_alloc<uint8_t> snap_kv(ctx.pool(), kv_row_bytes);
        ggml_cuda_pool_alloc<uint8_t> snap_kk_s(ctx.pool(), kk_sink_bytes);
        ggml_cuda_pool_alloc<uint8_t> snap_kv_s(ctx.pool(), kv_sink_bytes);

        if (q_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(snap_q.get(), q_final->data, q_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        if (k_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(snap_k.get(), m.desc.k.rope->data, k_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        if (m.desc.kv_k.sr != nullptr) {
            q4p_qknr_gather_kv_rows(m.desc.kv_k.sr, snap_kk.get(), kk_sink_bytes ? snap_kk_s.get() : nullptr, stream);
        }
        if (m.desc.kv_v.sr != nullptr) {
            q4p_qknr_gather_kv_rows(m.desc.kv_v.sr, snap_kv.get(), kv_sink_bytes ? snap_kv_s.get() : nullptr, stream);
        }

        // Unfused reference: Q (+ optional TURBO_WHT)
        if (m.desc.q.rms != nullptr) {
            ggml_cuda_pool_alloc<uint8_t> tmp_mul_b(ctx.pool(), ggml_nbytes(m.desc.q.mul));
            ggml_cuda_pool_alloc<uint8_t> tmp_qr_b(ctx.pool(), m.desc.q.wht != nullptr ? ggml_nbytes(m.desc.q.rope) : 0);
            ggml_tensor tmp_rms = *m.desc.q.rms;
            ggml_tensor tmp_mul = *m.desc.q.mul;
            if (tmp_mul.src[0] == m.desc.q.rms) { tmp_mul.src[0] = &tmp_rms; }
            else                                { tmp_mul.src[1] = &tmp_rms; }
            tmp_mul.data = tmp_mul_b.get();
            ggml_cuda_op_rms_norm_fused(ctx, &tmp_rms, &tmp_mul);

            ggml_tensor tmp_rsrc = *m.desc.q.rope->src[0];
            tmp_rsrc.data      = tmp_mul_b.get();
            tmp_rsrc.view_src  = nullptr;
            tmp_rsrc.view_offs = 0;
            ggml_tensor tmp_rope = *m.desc.q.rope;
            tmp_rope.src[0] = &tmp_rsrc;
            if (m.desc.q.wht != nullptr) {
                tmp_rope.data = tmp_qr_b.get();
            }
            ggml_cuda_op_rope(ctx, &tmp_rope);
            if (m.desc.q.wht != nullptr) {
                ggml_tensor tmp_wsrc = *m.desc.q.wht->src[0];
                tmp_wsrc.data      = tmp_qr_b.get();
                tmp_wsrc.view_src  = nullptr;
                tmp_wsrc.view_offs = 0;
                ggml_tensor tmp_wht = *m.desc.q.wht;
                tmp_wht.src[0] = &tmp_wsrc;
                ggml_cuda_turbo_wht(ctx, &tmp_wht);
            }
        }

        // Unfused reference: K (+ cpy_k)
        ggml_cuda_pool_alloc<uint8_t> tmp_kr_b(ctx.pool(), (m.desc.k.rms && !m.desc.k.write_dst) ? ggml_nbytes(m.desc.k.rope) : 0);
        if (m.desc.k.rms != nullptr) {
            ggml_cuda_pool_alloc<uint8_t> tmp_mul_b(ctx.pool(), ggml_nbytes(m.desc.k.mul));
            ggml_tensor tmp_rms = *m.desc.k.rms;
            ggml_tensor tmp_mul = *m.desc.k.mul;
            if (tmp_mul.src[0] == m.desc.k.rms) { tmp_mul.src[0] = &tmp_rms; }
            else                                { tmp_mul.src[1] = &tmp_rms; }
            tmp_mul.data = tmp_mul_b.get();
            ggml_cuda_op_rms_norm_fused(ctx, &tmp_rms, &tmp_mul);

            ggml_tensor tmp_rsrc = *m.desc.k.rope->src[0];
            tmp_rsrc.data      = tmp_mul_b.get();
            tmp_rsrc.view_src  = nullptr;
            tmp_rsrc.view_offs = 0;
            ggml_tensor tmp_rope = *m.desc.k.rope;
            tmp_rope.src[0] = &tmp_rsrc;
            if (!m.desc.k.write_dst) {
                tmp_rope.data = tmp_kr_b.get();
            }
            ggml_cuda_op_rope(ctx, &tmp_rope);

            if (m.desc.kv_k.sr != nullptr) {
                ggml_tensor tmp_s0 = *m.desc.kv_k.sr->src[0];
                tmp_s0.data      = m.desc.k.write_dst ? m.desc.k.rope->data : (void *) tmp_kr_b.get();
                tmp_s0.view_src  = nullptr;
                tmp_s0.view_offs = 0;
                ggml_tensor tmp_sr = *m.desc.kv_k.sr;
                tmp_sr.src[0] = &tmp_s0;
                ggml_cuda_op_set_rows(ctx, &tmp_sr);
            }
        } else if (m.desc.kv_k.sr != nullptr) {
            ggml_cuda_op_set_rows(ctx, m.desc.kv_k.sr);
        }

        // Unfused reference: cpy_v
        if (m.desc.kv_v.sr != nullptr) {
            ggml_cuda_op_set_rows(ctx, m.desc.kv_v.sr);
        }

        // Bit-compare every output on GPU
        if (q_bytes > 0) {
            q4p_qknr_bitcheck_u8(snap_q.get(), q_final->data, q_bytes, stream);
        }
        if (k_bytes > 0) {
            q4p_qknr_bitcheck_u8(snap_k.get(), m.desc.k.rope->data, k_bytes, stream);
        }
        if (m.desc.kv_k.sr != nullptr) {
            q4p_qknr_bitcheck_kv_rows(m.desc.kv_k.sr, snap_kk.get(), kk_sink_bytes ? snap_kk_s.get() : nullptr, stream);
        }
        if (m.desc.kv_v.sr != nullptr) {
            q4p_qknr_bitcheck_kv_rows(m.desc.kv_v.sr, snap_kv.get(), kv_sink_bytes ? snap_kv_s.get() : nullptr, stream);
        }
        return m.last_idx - i;
    }

    if (!q4p_qknr_launch(ctx, m.desc)) {
        return -1;
    }
    return m.last_idx - i;
}

void ggml_cuda_q4p_qknr_add_alloc_deps(
        const ggml_cgraph *      cgraph,
        void *                   user_data,
        q4p_qknr_add_alloc_dep_t add_alloc_dep,
        q4p_qknr_tensor_pred_t   is_view_or_noop,
        q4p_qknr_tensor_pred_t   is_kv_stream) {
    if (ggml_cuda_q4p_qknr_mode() == 0) {
        return;
    }
    q4p_qknr_match m;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_op op0 = cgraph->nodes[i]->op;
        if ((op0 != GGML_OP_RMS_NORM && op0 != GGML_OP_SET_ROWS) ||
                !q4p_qknr_match_at(cgraph, i, m, /*allow_prefill =*/ true, /*at_eval_time =*/ false, cgraph, is_view_or_noop, is_kv_stream)) {
            continue;
        }
        ggml_tensor * until = cgraph->nodes[m.last_idx];
        auto keep = [&](const ggml_tensor * t) {
            if (t == nullptr) {
                return;
            }
            const ggml_tensor * base = q4p_qknr_base(t);
            if (t->data == nullptr) {
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(t), until);
            }
            if (base != t && base->data == nullptr) {
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(base), until);
            }
        };
        if (m.desc.q.rms != nullptr) {
            keep(m.desc.q.rms->src[0]);
            keep(m.desc.q.w);
            keep(m.desc.q.rope->src[1]);
            keep(m.desc.q.rope->src[2]);
            if (m.desc.q.wht == nullptr && m.desc.q.rope != until) {
                keep(m.desc.q.rope);
            }
        }
        if (m.desc.k.rms != nullptr) {
            keep(m.desc.k.rms->src[0]);
            keep(m.desc.k.w);
            keep(m.desc.k.rope->src[1]);
            keep(m.desc.k.rope->src[2]);
            if (m.desc.k.write_dst && m.desc.k.rope != until) {
                keep(m.desc.k.rope);
            }
        }
        if (m.desc.kv_k.sr != nullptr) {
            if (!m.desc.k.rms) {
                keep(m.desc.kv_k.sr->src[0]);
            }
            keep(m.desc.kv_k.sr->src[1]);
        }
        if (m.desc.kv_v.sr != nullptr) {
            keep(m.desc.kv_v.sr->src[0]);
            keep(m.desc.kv_v.sr->src[1]);
        }
        i = m.last_idx;
    }
}

void ggml_cuda_q4p_qknr_extend_qkv_side(
        const ggml_cgraph *                                  g,
        const std::unordered_map<const ggml_tensor *, int> & idx,
        const std::unordered_map<const ggml_tensor *, int> & n_use,
        const int                                            q_seed,
        const int                                            k_seed,
        const int                                            v_seed,
        const int                                            gate_seed,
        std::vector<int> &                                   nodes,
        std::vector<const ggml_tensor *> &                   ext,
        int &                                                insert_at,
        int &                                                first_use,
        q4p_qknr_tensor_pred_t                               is_view_or_noop,
        q4p_qknr_tensor_pred_t                               is_kv_stream,
        q4p_qknr_tensor_pred_t                               side_input_needs_keep) {
    if (ggml_cuda_q4p_qknr_mode() == 0 || g->nodes[gate_seed]->ne[1] > Q4P_QKNR_MAX_T) {
        return;
    }
    if (nodes.empty() || nodes.back() != k_seed ||
            nodes.back() - nodes.front() + 1 != (int) nodes.size()) {
        return;
    }
    const ggml_tensor * Kcur = g->nodes[k_seed];
    const ggml_tensor * Vcur = g->nodes[v_seed];
    const auto uk = n_use.find(Kcur);
    const auto uv = n_use.find(Vcur);
    if (uk == n_use.end() || uk->second != 1 || (Kcur->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            uv == n_use.end() || uv->second != 1 || (Vcur->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return;
    }

    // Match immediately following cpy_k (0..3 views + SET_ROWS reading Kcur) and cpy_v (0..3 views + SET_ROWS reading Vcur)
    int j = k_seed + 1;
    int hops = 0;
    while (j < g->n_nodes && hops < 4 && is_view_or_noop(g->nodes[j])) {
        ++j;
        ++hops;
    }
    if (j >= g->n_nodes) {
        return;
    }
    const int j_sk = j;
    const ggml_tensor * sk = g->nodes[j_sk];
    if (sk->op != GGML_OP_SET_ROWS || (sk->flags & GGML_TENSOR_FLAG_OUTPUT) || is_kv_stream(sk)) {
        return;
    }
    const auto usk = n_use.find(sk);
    if (usk != n_use.end() && usk->second > 0) {
        return;
    }
    const q4p_qknr_kv_kind kind_k = q4p_qknr_kv_kind_of(sk, /*any_width =*/ false);
    if (kind_k == Q4P_QKNR_KV_NONE || !q4p_qknr_views_of_zero(sk->src[0], Kcur)) {
        return;
    }
    if (kind_k == Q4P_QKNR_KV_SJKV256 && Kcur->ne[0] != Q4P_QKNR_SJ_GRP) {
        return;
    }

    j = j_sk + 1;
    hops = 0;
    while (j < g->n_nodes && hops < 4 && is_view_or_noop(g->nodes[j])) {
        ++j;
        ++hops;
    }
    if (j >= g->n_nodes) {
        return;
    }
    const int j_sv = j;
    const ggml_tensor * sv = g->nodes[j_sv];
    if (sv->op != GGML_OP_SET_ROWS || (sv->flags & GGML_TENSOR_FLAG_OUTPUT) || is_kv_stream(sv)) {
        return;
    }
    const auto usv = n_use.find(sv);
    if (usv != n_use.end() && usv->second > 0) {
        return;
    }
    const q4p_qknr_kv_kind kind_v = q4p_qknr_kv_kind_of(sv, /*any_width =*/ false);
    if (kind_v == Q4P_QKNR_KV_NONE ||
            ((kind_k == Q4P_QKNR_KV_SJKV256) != (kind_v == Q4P_QKNR_KV_SJKV256)) ||
            !q4p_qknr_views_of_zero(sv->src[0], Vcur)) {
        return;
    }

    const ggml_tensor * k_base = q4p_qknr_base(sk);
    const ggml_tensor * v_base = q4p_qknr_base(sv);
    if (k_base == v_base) {
        return;
    }

    // Check every intermediate view in [k_seed + 1 .. j_sv] has no outside readers
    std::unordered_set<const ggml_tensor *> in_ext;
    for (const int n : nodes) {
        in_ext.insert(g->nodes[n]);
    }
    for (int k = k_seed + 1; k <= j_sv; ++k) {
        in_ext.insert(g->nodes[k]);
        if (k != j_sk && k != j_sv) {
            const ggml_tensor * tv = g->nodes[k];
            const auto utv = n_use.find(tv);
            if ((tv->flags & GGML_TENSOR_FLAG_OUTPUT) || utv == n_use.end() || utv->second != 1) {
                return;
            }
        }
    }

    // External inputs of [k_seed + 1 .. j_sv]
    int new_insert_at = insert_at;
    std::vector<const ggml_tensor *> ext_add;
    for (int k = k_seed + 1; k <= j_sv; ++k) {
        const ggml_tensor * t = g->nodes[k];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src == nullptr || in_ext.count(src)) {
                continue;
            }
            for (const ggml_tensor * x : { src, (const ggml_tensor *) src->view_src }) {
                if (x == nullptr || in_ext.count(x)) {
                    continue;
                }
                const auto xi = idx.find(x);
                if (xi != idx.end()) {
                    new_insert_at = std::max(new_insert_at, xi->second + 1);
                    if (std::find(ext.begin(), ext.end(), x) == ext.end() &&
                            std::find(ext_add.begin(), ext_add.end(), x) == ext_add.end()) {
                        ext_add.push_back(x);
                    }
                } else if (side_input_needs_keep(x) &&
                        std::find(ext.begin(), ext.end(), x) == ext.end() &&
                        std::find(ext_add.begin(), ext_add.end(), x) == ext_add.end()) {
                    ext_add.push_back(x);
                }
            }
        }
    }
    if (new_insert_at > nodes.front()) {
        return;
    }

    // Find the first outside consumer of Qcur, gate_seed, K_cache, or V_cache after j_sv
    int new_first_use = -1;
    const ggml_tensor * q_t = g->nodes[q_seed];
    const ggml_tensor * g_t = g->nodes[gate_seed];
    for (int k = j_sv + 1; k < g->n_nodes && new_first_use < 0; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (t->op == GGML_OP_NONE || in_ext.count(t)) {
            continue;
        }
        if (q4p_qknr_base(t) == k_base || q4p_qknr_base(t) == v_base) {
            new_first_use = k;
            break;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (!src) {
                continue;
            }
            if (src == q_t || src->view_src == q_t || src == g_t || src->view_src == g_t ||
                    q4p_qknr_base(src) == k_base || q4p_qknr_base(src) == v_base) {
                new_first_use = k;
                break;
            }
        }
    }
    if (new_first_use < 0) {
        return;
    }

    // Confirm nothing in [new_insert_at, new_first_use) outside the extended group touches K/V caches or ext inputs
    for (int k = new_insert_at; k < new_first_use; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (in_ext.count(t) || t->op == GGML_OP_NONE) {
            continue;
        }
        if (q4p_qknr_base(t) == k_base || q4p_qknr_base(t) == v_base) {
            return;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] && (q4p_qknr_base(t->src[s]) == k_base || q4p_qknr_base(t->src[s]) == v_base)) {
                return;
            }
        }
        if (!is_view_or_noop(t) && t->view_src != nullptr) {
            if (std::find(ext.begin(), ext.end(), t->view_src) != ext.end() ||
                    std::find(ext_add.begin(), ext_add.end(), t->view_src) != ext_add.end()) {
                return;
            }
        }
    }

    for (int k = k_seed + 1; k <= j_sv; ++k) {
        nodes.push_back(k);
    }
    for (const ggml_tensor * x : ext_add) {
        ext.push_back(x);
    }
    insert_at = new_insert_at;
    first_use = new_first_use;

    static std::atomic<bool> logged_ext{false};
    if (!logged_ext.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[Q4P-QKNR] [QKVSIDE] extended Q/K/V side group with cpy_k + cpy_v (%s, join=%s)\n",
                kind_k == Q4P_QKNR_KV_SJKV256 ? "SJ-KVaRN" : ggml_type_name(sk->type),
                g->nodes[new_first_use]->name);
    }
}
