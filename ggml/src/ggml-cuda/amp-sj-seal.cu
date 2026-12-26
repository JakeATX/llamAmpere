// See amp-sj-seal.cuh
#include "amp-sj-seal.cuh"
#include "amp-sj.cuh"
#include "ggml-sjkvarn.h"
#include "turbo-quant.cuh"
#include "../ggml-sjkvarn-fp32.h"

#include <atomic>

namespace sj = ggml_sj_kvarn;
namespace fp = ggml_sj_kvarn::fp32;

static constexpr int SEAL_WARPS = 16;
static constexpr int SEAL_T     = fp::TOKENS;
static constexpr int SEAL_NG    = SEAL_T/fp::GROUP;

struct amp_seal_args : ggml_cuda_amp_sj_seal {
    size_t rec_bytes, payload[2], scale[2], zero[2], column[2]; // of K and V
};

struct amp_seal_smem {
    half   tile[SEAL_T*256];     // [token][channel]
    float4 part[2][SEAL_NG][64]; // per group of 16 tokens and 4 channels: sums and sums of squares, or minima and maxima
    float  ch[256], ich[256];    // scales and their inverses
    float  tok[SEAL_T], itok[SEAL_T];
    float  lo[256], istep[256];  // of a row
};

static __device__ __forceinline__ float amp_seal_xor(const float x, const int o) {
    return __shfl_xor_sync(0xffffffffu, x, o);
}

// Eight reductions over the lanes of a warp, neighbours first. Afterwards a lane holds one of them, the same one in all lanes with equal lane % 8: amp_seal_row()
template <typename F>
static __device__ __forceinline__ float amp_seal_reduce8(float (&a)[8], const F & f) {
    const int lane = threadIdx.x;
#pragma unroll
    for (int n = 4, o = 1; n >= 1; n >>= 1, o <<= 1) {
        const bool up = lane & o;
#pragma unroll
        for (int j = 0; j < n; ++j) {
            const float send = up ? a[j] : a[j + n];
            const float keep = up ? a[j + n] : a[j];
            a[j] = f(keep, amp_seal_xor(send, o));
        }
    }
    a[0] = f(a[0], amp_seal_xor(a[0], 8));
    return f(a[0], amp_seal_xor(a[0], 16));
}

static __device__ __forceinline__ int amp_seal_row(const int lane) { // which of the eight
    return ((lane & 1) << 2) | (lane & 2) | ((lane >> 2) & 1);
}

static __device__ __forceinline__ float4 amp_seal_load4(const half * p) { // four neighbouring channels
    const uint2 u = *(const uint2 *) p;
    half2 a, b;
    memcpy(&a, &u.x, 4);
    memcpy(&b, &u.y, 4);
    const float2 x = __half22float2(a), y = __half22float2(b);
    return make_float4(x.x, x.y, y.x, y.y);
}

// ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))
static __device__ __forceinline__ float amp_seal_pairs8(const float (&x)[8]) {
    return __fadd_rn(__fadd_rn(__fadd_rn(x[0], x[1]), __fadd_rn(x[2], x[3])), __fadd_rn(__fadd_rn(x[4], x[5]), __fadd_rn(x[6], x[7])));
}

struct amp_seal_add { __device__ __forceinline__ float operator()(const float a, const float b) const { return __fadd_rn(a, b); } };
struct amp_seal_min { __device__ __forceinline__ float operator()(const float a, const float b) const { return fminf(a, b); } };
struct amp_seal_max { __device__ __forceinline__ float operator()(const float a, const float b) const { return fmaxf(a, b); } };

// scales of the tokens, eight per warp (fp32::token_pass)
template <int D>
static __device__ __forceinline__ void amp_seal_token_pass(amp_seal_smem & s, const int warp, const int lane) {
    constexpr int H = D/128;
    float4 ic[H];
#pragma unroll
    for (int h = 0; h < H; ++h) {
        ic[h] = *(const float4 *) (s.ich + 128*h + 4*lane);
    }
    float4 x[8][H];
    float  p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = 0.0f;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float4 m = amp_seal_load4(s.tile + (warp + SEAL_WARPS*i)*D + 128*h + 4*lane);
            x[i][h] = make_float4(__fmul_rn(m.x, ic[h].x), __fmul_rn(m.y, ic[h].y), __fmul_rn(m.z, ic[h].z), __fmul_rn(m.w, ic[h].w));
            p[i]    = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(p[i], x[i][h].x), x[i][h].y), x[i][h].z), x[i][h].w);
        }
    }
    float mean[8];
    const float mine = __fmul_rn(amp_seal_reduce8(p, amp_seal_add()), 1.0f/D);
#pragma unroll
    for (int i = 0; i < 8; ++i) { // lanes 0 .. 7 hold all of them
        mean[i] = __shfl_sync(0xffffffffu, mine, amp_seal_row(i));
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = 0.0f;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float a = __fsub_rn(x[i][h].x, mean[i]), b = __fsub_rn(x[i][h].y, mean[i]), c = __fsub_rn(x[i][h].z, mean[i]), d = __fsub_rn(x[i][h].w, mean[i]);
            p[i] = __fmaf_rn(d, d, __fmaf_rn(c, c, __fmaf_rn(b, b, __fmaf_rn(a, a, p[i]))));
        }
    }
    const float v = fp::scale(amp_seal_reduce8(p, amp_seal_add()), D);
    if (lane < 8) {
        const int t = warp + SEAL_WARPS*amp_seal_row(lane);
        s.tok[t]  = v;
        s.itok[t] = __fdiv_rn(1.0f, v);
    }
}

// scales of the channels (fp32::channel_pass): a warp takes 16 tokens and 128 channels, then every thread puts the groups of one channel together
template <int D>
static __device__ __forceinline__ void amp_seal_channel_pass(amp_seal_smem & s, const int warp, const int lane, const int tid) {
    constexpr int H = D/128;
    const int h = warp % H, g = warp/H;
    if (g < SEAL_NG) {
        const half * m  = s.tile + 128*h + 4*lane;
        const float4 m0 = amp_seal_load4(m);
        const float  i0 = s.itok[0];
        const float4 x0 = make_float4(__fmul_rn(m0.x, i0), __fmul_rn(m0.y, i0), __fmul_rn(m0.z, i0), __fmul_rn(m0.w, i0));
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), q = a;
#pragma unroll 4
        for (int i = 0; i < fp::GROUP; ++i) {
            const int    t  = fp::GROUP*g + i;
            const float4 v  = amp_seal_load4(m + t*D);
            const float  it = s.itok[t];
            const float4 x  = make_float4(__fsub_rn(__fmul_rn(v.x, it), x0.x), __fsub_rn(__fmul_rn(v.y, it), x0.y), __fsub_rn(__fmul_rn(v.z, it), x0.z), __fsub_rn(__fmul_rn(v.w, it), x0.w));
            a = make_float4(__fadd_rn(a.x, x.x), __fadd_rn(a.y, x.y), __fadd_rn(a.z, x.z), __fadd_rn(a.w, x.w));
            q = make_float4(__fmaf_rn(x.x, x.x, q.x), __fmaf_rn(x.y, x.y, q.y), __fmaf_rn(x.z, x.z, q.z), __fmaf_rn(x.w, x.w, q.w));
        }
        s.part[0][g][32*h + lane] = a;
        s.part[1][g][32*h + lane] = q;
    }
    __syncthreads();
    if (tid < D) {
        float a[8], q[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = ((const float *) s.part[0][i])[tid];
            q[i] = ((const float *) s.part[1][i])[tid];
        }
        const float sum = amp_seal_pairs8(a);
        const float v   = fp::scale(__fsub_rn(amp_seal_pairs8(q), __fmul_rn(__fmul_rn(sum, sum), 1.0f/SEAL_T)), SEAL_T);
        s.ch[tid]  = v;
        s.ich[tid] = __fdiv_rn(1.0f, v);
    }
}

static __device__ __forceinline__ void amp_seal_row_out(amp_seal_smem & s, const amp_seal_args & a, uint8_t * rec, const bool is_V, const int r, float lo, const float hi, const float scale) {
    lo = __fadd_rn(lo, 0.0f);
    const float st = fp::step(lo, hi);
    const int   ri = is_V ? r : sj::k_ch_idx(r, a.D, SEAL_T, 4);
    s.lo[r]    = lo;
    s.istep[r] = __fdiv_rn(1.0f, st);
    ((half *) (rec + a.scale[is_V]))[ri] = __float2half_rn(__fmul_rn(scale, st));
    ((half *) (rec + a.zero[is_V]))[ri]  = __float2half_rn(__fmul_rn(scale, lo));
}

template <int D, bool is_V>
static __device__ __forceinline__ void amp_seal_half(const amp_seal_args & a, amp_seal_smem & s, uint8_t * rec) {
    constexpr int H = D/128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    if (tid < 256) {
        s.ich[tid] = 1.0f;
    }
    if (tid < SEAL_T) {
        s.itok[tid] = 1.0f;
    }
    __syncthreads();
    for (int it = 0; it < a.iters; ++it) {
        if constexpr (is_V) {
            amp_seal_channel_pass<D>(s, warp, lane, tid);
            __syncthreads();
            amp_seal_token_pass<D>(s, warp, lane);
        } else {
            amp_seal_token_pass<D>(s, warp, lane);
            __syncthreads();
            amp_seal_channel_pass<D>(s, warp, lane, tid);
        }
        __syncthreads();
    }

    // range of every row: tokens of V, channels of K
    if constexpr (is_V) {
        float lo[8], hi[8];
        float4 ic[H];
#pragma unroll
        for (int h = 0; h < H; ++h) {
            ic[h] = *(const float4 *) (s.ich + 128*h + 4*lane);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int   t  = warp + SEAL_WARPS*i;
            const float it = s.itok[t];
            lo[i] = INFINITY;
            hi[i] = -INFINITY;
#pragma unroll
            for (int h = 0; h < H; ++h) {
                const float4 m = amp_seal_load4(s.tile + t*D + 128*h + 4*lane);
                const float  x = __fmul_rn(__fmul_rn(m.x, ic[h].x), it), y = __fmul_rn(__fmul_rn(m.y, ic[h].y), it), z = __fmul_rn(__fmul_rn(m.z, ic[h].z), it), w = __fmul_rn(__fmul_rn(m.w, ic[h].w), it);
                lo[i] = fminf(lo[i], fminf(fminf(x, y), fminf(z, w)));
                hi[i] = fmaxf(hi[i], fmaxf(fmaxf(x, y), fmaxf(z, w)));
            }
        }
        const float l = amp_seal_reduce8(lo, amp_seal_min()), u = amp_seal_reduce8(hi, amp_seal_max());
        if (lane < 8) {
            const int t = warp + SEAL_WARPS*amp_seal_row(lane);
            amp_seal_row_out(s, a, rec, true, t, l, u, s.tok[t]);
        }
        if (tid < D) {
            ((half *) (rec + a.column[1]))[sj::v_ch_idx(tid, D, SEAL_T, 4)] = __float2half_rn(s.ch[tid]);
        }
    } else {
        const int h = warp % H, g = warp/H;
        if (g < SEAL_NG) {
            const half * m  = s.tile + 128*h + 4*lane;
            const float4 ic = *(const float4 *) (s.ich + 128*h + 4*lane);
            float4 lo = make_float4(INFINITY, INFINITY, INFINITY, INFINITY), hi = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
#pragma unroll 4
            for (int i = 0; i < fp::GROUP; ++i) {
                const int    t  = fp::GROUP*g + i;
                const float4 v  = amp_seal_load4(m + t*D);
                const float  it = s.itok[t];
                const float4 x  = make_float4(__fmul_rn(__fmul_rn(v.x, it), ic.x), __fmul_rn(__fmul_rn(v.y, it), ic.y), __fmul_rn(__fmul_rn(v.z, it), ic.z), __fmul_rn(__fmul_rn(v.w, it), ic.w));
                lo = make_float4(fminf(lo.x, x.x), fminf(lo.y, x.y), fminf(lo.z, x.z), fminf(lo.w, x.w));
                hi = make_float4(fmaxf(hi.x, x.x), fmaxf(hi.y, x.y), fmaxf(hi.z, x.z), fmaxf(hi.w, x.w));
            }
            s.part[0][g][32*h + lane] = lo;
            s.part[1][g][32*h + lane] = hi;
        }
        __syncthreads();
        if (tid < D) {
            float l = INFINITY, u = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                l = fminf(l, ((const float *) s.part[0][i])[tid]);
                u = fmaxf(u, ((const float *) s.part[1][i])[tid]);
            }
            amp_seal_row_out(s, a, rec, false, tid, l, u, s.ch[tid]);
        }
        if (tid < SEAL_T) {
            ((half *) (rec + a.column[0]))[tid] = __float2half_rn(s.tok[tid]);
        }
    }
    __syncthreads();

    // the codes in the order of the tensor core fragments, a word of eight per thread and step: sj::code_bit
    uint32_t * out = (uint32_t *) (rec + a.payload[is_V]);
    const int row  = lane >> 2, col = 2*(lane & 3);
    for (int w = warp; w < SEAL_T*D/256; w += SEAL_WARPS) { // line of 32 words
        const int c = 16*(w % (D/16)), b = 16*(w/(D/16)); // first channel, first token
        uint32_t word = 0;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int i = row + 8*(n & 1), j = col + 8*(n >> 1);
            if constexpr (is_V) {
                const int   d  = c + i;
                const float ic = s.ich[d];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int t = b + j + e;
                    word |= fp::code(__fmul_rn(__fmul_rn(__half2float(s.tile[t*D + d]), ic), s.itok[t]), s.lo[t], s.istep[t]) << (4*n + 16*e);
                }
            } else {
                const int    t  = b + i;
                const int    d  = c + j;
                const float  it = s.itok[t];
                const float2 m  = __half22float2(*(const half2 *) (s.tile + t*D + d));
                const float2 ic = *(const float2 *) (s.ich + d), lo = *(const float2 *) (s.lo + d), is = *(const float2 *) (s.istep + d);
                word |= fp::code(__fmul_rn(__fmul_rn(m.x, it), ic.x), lo.x, is.x) << (4*n);
                word |= fp::code(__fmul_rn(__fmul_rn(m.y, it), ic.y), lo.y, is.y) << (4*n + 16);
            }
        }
        out[32*w + lane] = word;
    }
}

// the head's part of a token's row into the tile, eight channels per lane and step
template <int D>
static __device__ __forceinline__ void amp_seal_load(half * tile, const char * src, const size_t nb1, const int type) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int CH = D/8; // 16 or 32 lanes
    if (lane >= CH) {
        return;
    }
    for (int t = warp; t < SEAL_T; t += SEAL_WARPS) {
        half * dst = tile + t*D + 8*lane;
        const char * p = src + (size_t) t*nb1;
        if (type == GGML_TYPE_F16) {
            *(uint4 *) dst = *(const uint4 *) (p + 16*lane);
        } else if (type == GGML_TYPE_Q8_0) {
            const block_q8_0 & b = ((const block_q8_0 *) p)[lane >> 2];
            const float d = __half2float(*(const half *) &b.d);
            half2 v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t q = *(const uint16_t *) (b.qs + (lane & 3)*8 + 2*j);
                v[j] = __floats2half2_rn(__fmul_rn(d, (float) (int8_t) (q & 0xff)), __fmul_rn(d, (float) (int8_t) (q >> 8)));
            }
            *(uint4 *) dst = *(const uint4 *) v;
        } else {
            const block_tq6_0 * b = (const block_tq6_0 *) p + 8*lane/QK_TQ6;
            const float norm = __half2float(b->norm);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dst[j] = __float2half_rn(tq6_dequant_element(b, (8*lane + j) % QK_TQ6, norm));
            }
        }
    }
}

template <int D>
static __global__ void __launch_bounds__(32*SEAL_WARPS, 1) amp_sj_seal_kernel(const amp_seal_args a) {
    __shared__ __align__(16) amp_seal_smem s;
    const bool is_V = blockIdx.x & 1;
    int rec = blockIdx.x >> 1, row0;
    const int h = rec % a.hkv, g = rec/a.hkv;
    if (a.desc == nullptr) {
        row0 = g*SEAL_T;
    } else {
        const int S = a.desc[GGML_SJKVARN_DESC_S], cap = a.desc[GGML_SJKVARN_DESC_CAP], B = a.desc[GGML_SJKVARN_DESC_B], old = a.desc[GGML_SJKVARN_DESC_B_OLD];
        if (g >= (B - old)/SEAL_T) {
            return;
        }
        row0 = S + (old + g*SEAL_T - S) % cap; // cap is a multiple of the group: it never wraps
        const int l = (old - S)/SEAL_T + g;    // a paged pool maps it to a record
        rec = (a.desc[GGML_SJKVARN_DESC_TABLE] ? a.desc[GGML_SJKVARN_DESC_N_ENTRIES + l] : l)*a.hkv + h;
    }
    const int    type  = is_V ? a.type_v : a.type_k;
    const size_t nb1   = is_V ? a.v_nb1 : a.k_nb1;
    const size_t bytes = type == GGML_TYPE_TQ6_0 ? (D/QK_TQ6)*sizeof(block_tq6_0) : type == GGML_TYPE_Q8_0 ? (D/QK8_0)*sizeof(block_q8_0) : D*sizeof(half);
    amp_seal_load<D>(s.tile, (is_V ? a.v : a.k) + (size_t) row0*nb1 + h*bytes, nb1, type);
    uint8_t * out = a.body + (size_t) rec*a.rec_bytes;
    if (is_V) {
        amp_seal_half<D, true>(a, s, out);
    } else {
        amp_seal_half<D, false>(a, s, out);
    }
}

bool ggml_cuda_amp_sj_seal_fits(const int device, const int D, const int G, const int bits_k, const int bits_v) {
    const int cc = ggml_cuda_info().devices[device].cc;
    static_assert(sizeof(amp_seal_smem) <= 100*1024, "more shared memory than a block of an Ampere card can have");
    return fp::fits(D, G, bits_k, bits_v) && cc >= 800 && ggml_cuda_amp_sj_balanced();
}

void ggml_cuda_amp_sj_seal_launch(const ggml_cuda_amp_sj_seal & s, cudaStream_t stream) {
    amp_seal_args a{};
    (ggml_cuda_amp_sj_seal &) a = s;
    const sj::layout l = sj::make_layout(s.D, SEAL_T, 4, 4);
    a.rec_bytes  = l.bytes;
    a.payload[0] = l.k_payload; a.payload[1] = l.v_payload;
    a.scale[0]   = l.k_scale;   a.scale[1]   = l.v_scale;
    a.zero[0]    = l.k_zero;    a.zero[1]    = l.v_zero;
    a.column[0]  = l.k_tok;     a.column[1]  = l.v_ch;
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_SJ_SEAL] SJ-KVaRN 4/4 records are sealed in float arithmetic (heads of %d); GGML_SJKVARN_SEAL_FP32=0 brings the sums in double back\n", s.D);
    }
    const ggml_cuda_kernel_launch_params lp(dim3(2*s.hkv*s.groups, 1, 1), dim3(32*SEAL_WARPS, 1, 1), 0, stream);
    if (s.D == 256) {
        ggml_cuda_kernel_launch(amp_sj_seal_kernel<256>, lp, a);
    } else {
        ggml_cuda_kernel_launch(amp_sj_seal_kernel<128>, lp, a);
    }
    CUDA_CHECK(cudaGetLastError());
}
