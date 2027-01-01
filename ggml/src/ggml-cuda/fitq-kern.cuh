#pragma once
// FITQ products on the GPU, no ggml dependencies (fitq.cu is the ggml side, tests/test-fitq-cuda.cu the test).
//
// One path for every code, matrix size and number of tokens, dense and mixture of experts:
//   group  (experts only) sorts the (token, expert) pairs by expert into slots and lists the jobs
//   prep   signs, Hadamard blocks and rounding of the activations, one row per slot
//   mm     integer products of the tiles, decoded straight into the 16x16 operand of the s8 tensor cores; no shared memory
//   out    sums the K splits, applies centre and row scales, Hadamard blocks and signs, writes the result
//
// y = V^T diag(s_row) unit (sum_b scale_b acc_b - centre sum_b scale_b suma_b), acc_b exact in 32-bit integers.
// Without input rotation (and for 8-bit weights) activations have 16 bits: x = scale*(256*hi + lo), both signed bytes, which
// are two columns of the same integer product.
#include "fitq-dec.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>

struct fitq_op {
    // matrix; sizes and rotations are the same for all experts
    const uint8_t * data;      // blob on the device
    int  N, K, n_exp;
    int  rot_in, rot_out;
    int  a8_block;             // 0 = whole token
    bool a16;                  // 16-bit activations
    uint32_t codes;            // bit per code in use, FITQ_BIT_BYTES for 8-bit weights
    // activations: row of pair p = tok*n_used + u is x + tok*x_tok + u*x_used (floats)
    const float * x;
    size_t x_tok, x_used;
    // result: row of pair p is y + p*N
    float * y;
    int  n_tok, n_used;
    const int32_t * ids;       // expert of pair p is ids[tok*ids_tok + u], null = one matrix
    size_t ids_tok;
};
static constexpr uint32_t FITQ_BIT_BYTES = 1u << 31;

// ---------------------------------------------------------------------------------------------------------------------
struct fitq_run { // everything the kernels need, passed by value
    const uint8_t * data;
    const float * x;
    size_t x_tok, x_used;
    float * y;
    const int32_t * ids;
    size_t ids_tok;
    int N, K, n_exp, rot_in, rot_out, n_used, n_pairs;
    int cw;       // slots per group of 8 columns: 8, or 4 with 16-bit activations
    int n_groups; // groups allocated
    int n_slots;  // n_groups*cw
    int nb;       // groups per job
    int n_jobs;
    int bs;       // activation block of the product (16..128)
    int bx;       // activation block of the format if it is larger than bs, else 0
    int nblk;     // blocks of bs per token
    int ks;       // splits over K
    int ch_in, nch_in, ch_out, nch_out;
    float norm_in, norm_out; // 1/sqrt(rotation)
    // scratch
    int2     * slots; // pair (-1 = empty), expert; null: slot s is pair s of the only matrix
    int4     * jobs;  // expert, first group, groups
    uint32_t * xq;    // [group][K/16][8 columns][16 bytes]: one line of 128 bytes is the operand of one product
    float    * sc;    // [group][block][8 columns]
    float    * xs;    // [slot][chunk]: sum of scale*activation
    float    * part;  // [split][slot][N]
    float    * tmp;   // [slot][K], only if the rotation or activation block does not fit a chunk
    uint32_t * amax;  // [slot][K/bx], float bits
};

static __device__ __forceinline__ const ggml_fitq_hdr * fitq_rec(const uint8_t * data, const int e) {
    const uint64_t * off = (const uint64_t *) (data + sizeof(ggml_fitq_table));
    return (const ggml_fitq_hdr *) (data + off[e]);
}

static __device__ __forceinline__ bool fitq_slot(const fitq_run & a, const int s, int & pair, int & expert) {
    if (a.slots) {
        const int2 v = a.slots[s];
        pair   = v.x;
        expert = v.y;
        return pair >= 0;
    }
    pair   = s;
    expert = 0;
    return s < a.n_pairs;
}

static __device__ __forceinline__ float fitq_flip(const float v, const uint32_t bit) {
    return __uint_as_float(__float_as_uint(v) ^ (bit << 31));
}

// weights u8, activations s8: the PTX documentation allows any mix of .u8 and .s8 here, so no code needs its values shifted
static __device__ __forceinline__ void fitq_mma(int (&d)[4], const uint32_t a0, const uint32_t a1, const uint32_t b) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(b));
#else // never launched there, see ggml_cuda_fitq_supported
    (void) d; (void) a0; (void) a1; (void) b;
    __trap();
#endif
}

// Magnitudes are compared as the bits of non-negative floats: the same order as the floats, and unlike in fmaxf a NaN is the
// largest of all, so that it reaches the scale and the output as it does on the CPU.
static __device__ __forceinline__ uint32_t fitq_mag(const float v) { return __float_as_uint(v) & 0x7FFFFFFFu; }

// Hadamard stages below 128 on the four values lane + 32*j of a warp
static __device__ __forceinline__ void fitq_had_warp(float (&v)[4], const int lane, const int rot) {
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        if (rot > m) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
                v[j] = lane & m ? o - v[j] : v[j] + o;
            }
        }
    }
    if (rot > 32) {
        const float a = v[0], b = v[2];
        v[0] = a + v[1]; v[1] = a - v[1];
        v[2] = b + v[3]; v[3] = b - v[3];
    }
    if (rot > 64) {
        const float a = v[0], b = v[1];
        v[0] = a + v[2]; v[2] = a - v[2];
        v[1] = b + v[3]; v[3] = b - v[3];
    }
}

// Hadamard stages from 128 on in shared memory (256 threads), len a multiple of rot
static __device__ __forceinline__ void fitq_had_smem(float * s, const int len, const int rot, const int tid) {
    int h = 128;
    for (; 2*h < rot; h *= 4) {
        for (int i = tid; i < len/4; i += 256) {
            const int p = (i & (h - 1)) + (i & ~(h - 1))*4;
            const float a = s[p], b = s[p + h], c = s[p + 2*h], d = s[p + 3*h];
            const float ab = a + b, amb = a - b, cd = c + d, cmd = c - d;
            s[p]       = ab + cd;
            s[p + h]   = amb + cmd;
            s[p + 2*h] = ab - cd;
            s[p + 3*h] = amb - cmd;
        }
        __syncthreads();
    }
    if (h < rot) {
        for (int i = tid; i < len/2; i += 256) {
            const int p = (i & (h - 1)) + (i & ~(h - 1))*2;
            const float a = s[p], b = s[p + h];
            s[p]     = a + b;
            s[p + h] = a - b;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
static constexpr int FITQ_MAX_EXPERTS = 2048;

static __global__ void __launch_bounds__(256) fitq_group_kernel(const fitq_run a) {
    __shared__ int cnt[FITQ_MAX_EXPERTS];
    __shared__ int first[FITQ_MAX_EXPERTS];
    const int tid = threadIdx.x;
    const auto expert = [&](const int p) { return a.ids[size_t(p/a.n_used)*a.ids_tok + p % a.n_used]; };
    for (int e = tid; e < a.n_exp; e += 256) {
        cnt[e] = 0;
    }
    for (int s = tid; s < a.n_slots; s += 256) {
        a.slots[s] = make_int2(-1, 0);
    }
    for (int j = tid; j < a.n_jobs; j += 256) {
        a.jobs[j] = make_int4(0, 0, 0, 0);
    }
    __syncthreads();
    for (int p = tid; p < a.n_pairs; p += 256) {
        const int e = expert(p);
        if (e >= 0 && e < a.n_exp) {
            atomicAdd(&cnt[e], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int g = 0, nj = 0;
        for (int e = 0; e < a.n_exp; ++e) {
            const int ng = (cnt[e] + a.cw - 1)/a.cw;
            first[e] = g*a.cw;
            for (int j = 0; j < ng; j += a.nb) {
                a.jobs[nj++] = make_int4(e, g + j, min(a.nb, ng - j), 0);
            }
            g += ng;
        }
    }
    __syncthreads();
    for (int p = tid; p < a.n_pairs; p += 256) {
        const int e = expert(p);
        if (e >= 0 && e < a.n_exp) {
            a.slots[atomicAdd(&first[e], 1)] = make_int2(p, e);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// FROM_TMP: the rotated row is in a.tmp. TO_TMP: write the rotated row there (stages up to a chunk) and stop.
template <bool A16, bool FROM_TMP, bool TO_TMP>
static __global__ void __launch_bounds__(256) fitq_prep_kernel(const fitq_run a) {
    extern __shared__ float sm[];
    __shared__ float wsum[8];
    const int slot = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int pair, expert;
    if (!fitq_slot(a, slot, pair, expert)) {
        return;
    }
    const int c0 = blockIdx.x*a.ch_in, len = min(a.ch_in, a.K - c0);
    const float * x = FROM_TMP ? a.tmp + size_t(slot)*a.K
                               : a.x + size_t(pair/a.n_used)*a.x_tok + size_t(pair % a.n_used)*a.x_used;
    const uint32_t * sign = nullptr;
    if (!FROM_TMP && a.rot_in > 1) {
        const ggml_fitq_hdr * h = fitq_rec(a.data, expert);
        if (h->off_sign_in) {
            sign = (const uint32_t *) ((const uint8_t *) h + h->off_sign_in);
        }
    }
    const int   rot  = FROM_TMP ? 1 : min(a.rot_in, a.ch_in);
    const float norm = FROM_TMP ? 1.0f : a.norm_in;

    const auto first = [&](float (&v)[4], const int i0) { // signs and the stages inside a warp
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = i0 + lane + 32*j, c = c0 + i;
            float t = 0.0f;
            if (i < len) {
                t = x[c];
                if (sign) {
                    t = fitq_flip(t, (sign[c >> 5] >> (c & 31)) & 1u);
                }
            }
            v[j] = t*norm;
        }
        if (rot > 1) {
            fitq_had_warp(v, lane, rot);
        }
    };
    if (rot > 128) {
        for (int i0 = 128*warp; i0 < len; i0 += 1024) {
            float v[4];
            first(v, i0);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sm[i0 + lane + 32*j] = v[j];
            }
        }
        __syncthreads();
        fitq_had_smem(sm, len, rot, tid);
    }

    const int KT = a.K/16, group = slot/a.cw, col = slot % a.cw;
    float xsum = 0.0f;
    for (int i0 = 128*warp; i0 < len; i0 += 1024) {
        float v[4];
        if (rot > 128) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = sm[i0 + lane + 32*j];
            }
        } else {
            first(v, i0);
        }
        if (TO_TMP) {
            float * t = a.tmp + size_t(slot)*a.K + c0 + i0 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (i0 + lane + 32*j < len) {
                    t[32*j] = v[j];
                }
            }
            continue;
        }
        // largest magnitude of every activation block; a warp has whole blocks
        uint32_t m[4];
        if (a.bx) {
            const uint32_t t = a.amax[size_t(slot)*(a.K/a.bx) + (c0 + i0)/a.bx];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                m[j] = t;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                m[j] = fitq_mag(v[j]);
#pragma unroll
                for (int k = 1; k < 32; k <<= 1) {
                    if (k < a.bs) {
                        m[j] = max(m[j], __shfl_xor_sync(0xffffffffu, m[j], k));
                    }
                }
            }
            if (a.bs >= 64) {
                m[0] = m[1] = max(m[0], m[1]);
                m[2] = m[3] = max(m[2], m[3]);
            }
            if (a.bs >= 128) {
                m[0] = m[1] = m[2] = m[3] = max(m[0], m[2]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = i0 + lane + 32*j, c = c0 + i;
            if (i >= len) {
                continue;
            }
            constexpr float qmax = A16 ? 32512.0f : 127.0f; // 256*127: the high byte stays in -127 .. 127
            const float amax  = __uint_as_float(max(m[j], __float_as_uint(1e-8f)));
            const float scale = __fdiv_rn(amax, qmax);
            const int   q     = int(fminf(fmaxf(rintf(v[j]*__fdiv_rn(qmax, amax)), -qmax), qmax));
            int8_t * o = (int8_t *) (a.xq + (size_t(group)*KT + (c >> 4))*32) + (c & 15);
            if (A16) {
                const int lo = int8_t(q & 255);
                o[32*col]      = int8_t((q - lo) >> 8);
                o[32*col + 16] = int8_t(lo);
            } else {
                o[16*col] = int8_t(q);
            }
            xsum += float(q)*scale;
            if ((c & (a.bs - 1)) == 0) {
                float * s = a.sc + (size_t(group)*a.nblk + c/a.bs)*8;
                if (A16) {
                    s[2*col]     = 256.0f*scale;
                    s[2*col + 1] = scale;
                } else {
                    s[col] = scale;
                }
            }
        }
    }
    if (TO_TMP) {
        return;
    }
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) {
        xsum += __shfl_down_sync(0xffffffffu, xsum, k);
    }
    if (lane == 0) {
        wsum[warp] = xsum;
    }
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < 8; ++w) {
            xsum += wsum[w];
        }
        a.xs[size_t(slot)*a.nch_in + blockIdx.x] = xsum;
    }
}

// Hadamard stages above a chunk: R values that are ch apart. OUT: in place in the result, output signs last
template <int R, bool OUT>
static __global__ void __launch_bounds__(256) fitq_far_kernel(const fitq_run a) {
    const int slot = blockIdx.y;
    int pair, expert;
    if (!fitq_slot(a, slot, pair, expert)) {
        return;
    }
    const int ch = OUT ? a.ch_out : a.ch_in, len = OUT ? a.N : a.K;
    float * v = OUT ? a.y + size_t(pair)*a.N : a.tmp + size_t(slot)*a.K;
    const uint32_t * sign = nullptr;
    if (OUT) {
        const ggml_fitq_hdr * h = fitq_rec(a.data, expert);
        if (h->off_out_signs) {
            sign = (const uint32_t *) ((const uint8_t *) h + h->off_out_signs);
        }
    }
    const int i = blockIdx.x*256 + threadIdx.x; // butterfly
    if (i >= len/R) {
        return;
    }
    const int p = (i/ch)*ch*R + i % ch;
    float r[R];
#pragma unroll
    for (int k = 0; k < R; ++k) {
        r[k] = v[p + k*ch];
    }
#pragma unroll
    for (int m = 1; m < R; m <<= 1) {
#pragma unroll
        for (int k = 0; k < R; ++k) {
            if (!(k & m)) {
                const float s = r[k], t = r[k | m];
                r[k]     = s + t;
                r[k | m] = s - t;
            }
        }
    }
#pragma unroll
    for (int k = 0; k < R; ++k) {
        const int c = p + k*ch;
        v[c] = sign ? fitq_flip(r[k], (sign[c >> 5] >> (c & 31)) & 1u) : r[k];
    }
}

// activation blocks larger than 128 or whole tokens
static __global__ void __launch_bounds__(256) fitq_amax_kernel(const fitq_run a) {
    __shared__ uint32_t wmax[8];
    const int slot = blockIdx.y, tid = threadIdx.x;
    int pair, expert;
    if (!fitq_slot(a, slot, pair, expert)) {
        return;
    }
    const float * v = a.tmp + size_t(slot)*a.K + size_t(blockIdx.x)*a.bx;
    uint32_t m = 0;
    for (int i = tid; i < a.bx; i += 256) {
        m = max(m, fitq_mag(v[i]));
    }
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) {
        m = max(m, __shfl_down_sync(0xffffffffu, m, k));
    }
    if ((tid & 31) == 0) {
        wmax[tid >> 5] = m;
    }
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < 8; ++w) {
            m = max(m, wmax[w]);
        }
        a.amax[size_t(slot)*(a.K/a.bx) + blockIdx.x] = m;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the sums of a split: rows row and row + 8, columns 2*tg and 2*tg + 1 of every group
template <int NB>
static __device__ __forceinline__ void fitq_mm_store(const fitq_run & a, const float (&f)[NB][4], const int g0, const int ng, const int row, const int tg) {
#pragma unroll
    for (int g = 0; g < NB; ++g) {
        if (g < ng) {
            float * p = a.part + (size_t(blockIdx.z)*a.n_slots + size_t(g0 + g)*a.cw)*a.N + row;
            if (a.cw == 4) { // columns 2*tg and 2*tg + 1 are the two bytes of one activation
                p += size_t(tg)*a.N;
                p[0] = f[g][0] + f[g][1];
                p[8] = f[g][2] + f[g][3];
            } else {
                p += size_t(2*tg)*a.N;
                p[0]       = f[g][0];
                p[a.N]     = f[g][1];
                p[8]       = f[g][2];
                p[a.N + 8] = f[g][3];
            }
        }
    }
}

// A warp has one row of tiles and NB groups of 8 columns. AHEAD: the words of the next tile are requested before the
// current one is decoded (few tokens: the product waits for memory, not for the tensor cores).
template <int CODE, int NB, bool AHEAD>
static __global__ void __launch_bounds__(256) fitq_mm_kernel(const fitq_run a) {
    using D = fitq_tile_lane<CODE>;
    constexpr bool BYTES = CODE == FITQ_BYTES;
    const int lane = threadIdx.x & 31, tg = lane & 3;
    const int rt = blockIdx.x*8 + (threadIdx.x >> 5), NT = a.N/16, KT = a.K/16;
    if (rt >= NT) {
        return;
    }
    int expert = 0, g0 = blockIdx.y*NB, ng = min(NB, a.n_groups - g0);
    if (a.jobs) {
        const int4 j = a.jobs[blockIdx.y];
        expert = j.x;
        g0     = j.y;
        ng     = j.z;
    }
    if (ng <= 0) {
        return;
    }
    const ggml_fitq_hdr * h = fitq_rec(a.data, expert);
    if (h->code != CODE) {
        return;
    }
    const int b0 = int(int64_t(a.nblk)*blockIdx.z/a.ks), b1 = int(int64_t(a.nblk)*(blockIdx.z + 1)/a.ks), bt = a.bs/16;

    D dec;
    const uint32_t * w = (const uint32_t *) ((const uint8_t *) h + h->off_streams);
    size_t step, row8 = 0;
    if constexpr (BYTES) { // u8 [N][K]
        w   += (size_t(rt*16 + (lane >> 2))*a.K + b0*a.bs)/4 + tg;
        row8 = size_t(8)*a.K/4;
        step = 4;
    } else {               // u32 [K/16][N/16][W]
        dec.init(lane);
        step = size_t(NT)*fitq_ct<CODE>::W;
        w   += size_t(b0*bt)*step + size_t(rt)*fitq_ct<CODE>::W;
    }
    const auto load = [&](uint32_t (&r)[D::NW], const uint32_t * p) {
        if constexpr (BYTES) {
            r[0] = p[0];
            r[1] = p[row8];
        } else {
            dec.load(r, p);
        }
    };

    const uint32_t * xq = a.xq + (size_t(g0)*KT + b0*bt)*32 + lane;
    const float2   * sc = (const float2 *) (a.sc + (size_t(g0)*a.nblk + b0)*8) + tg;
    const size_t xstep = size_t(KT)*32, sstep = size_t(a.nblk)*4;

    float f[NB][4];
#pragma unroll
    for (int g = 0; g < NB; ++g) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[g][i] = 0.0f;
        }
    }
    uint32_t r[D::NW], n[D::NW];
    int left = (b1 - b0)*bt;
    if (AHEAD) {
        load(n, w);
    }
    for (int b = b0; b < b1; ++b, sc += 4) {
        int d[NB][4];
#pragma unroll
        for (int g = 0; g < NB; ++g) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                d[g][i] = 0;
            }
        }
        for (int t = 0; t < bt; ++t, xq += 32) {
            if (AHEAD) {
#pragma unroll
                for (int i = 0; i < D::NW; ++i) {
                    r[i] = n[i];
                }
                w += step;
                if (--left > 0) {
                    load(n, w);
                }
            } else {
                load(r, w);
                w += step;
            }
            uint32_t a0, a1;
            if constexpr (BYTES) {
                a0 = r[0];
                a1 = r[1];
            } else {
                dec.decode(a0, a1, r);
            }
#pragma unroll
            for (int g = 0; g < NB; ++g) {
                if (NB == 1 || g < ng) {
                    const uint32_t bq = xq[g*xstep];
                    fitq_mma(d[g], a0, a1, bq);
                }
            }
        }
#pragma unroll
        for (int g = 0; g < NB; ++g) {
            if (NB == 1 || g < ng) {
                const float2 s = sc[g*sstep];
                f[g][0] += s.x*float(d[g][0]);
                f[g][1] += s.y*float(d[g][1]);
                f[g][2] += s.x*float(d[g][2]);
                f[g][3] += s.y*float(d[g][3]);
            }
        }
    }
    fitq_mm_store<NB>(a, f, g0, ng, rt*16 + (lane >> 2), tg);
}

// The same product with FITQ_RING tiles in flight per warp. fitq_mm_kernel waits for the memory once per tile; here a tile on its way
// takes one or two registers (every word is read once, by one lane, and handed on with shuffles), so that several fit. The activations
// of the next tile are on their way, too. Same products and same order of the sums, so the same bits.
// For activation blocks of 64 and 128 values: the tiles of a block are a multiple of FITQ_RING.
static constexpr int FITQ_RING = 4;

template <int CODE, int NB>
static __global__ void __launch_bounds__(256) fitq_mm_ring_kernel(const fitq_run a) {
    using D = fitq_tile_lane<CODE>;
    using T = fitq_tile_warp<CODE>;
    const int lane = threadIdx.x & 31, tg = lane & 3;
    const int rt = blockIdx.x*8 + (threadIdx.x >> 5), NT = a.N/16, KT = a.K/16;
    if (rt >= NT) {
        return;
    }
    int expert = 0, g0 = blockIdx.y*NB, ng = min(NB, a.n_groups - g0);
    if (a.jobs) {
        const int4 j = a.jobs[blockIdx.y];
        expert = j.x;
        g0     = j.y;
        ng     = j.z;
    }
    if (ng <= 0) {
        return;
    }
    const ggml_fitq_hdr * h = fitq_rec(a.data, expert);
    if (h->code != CODE) {
        return;
    }
    const int b0 = int(int64_t(a.nblk)*blockIdx.z/a.ks), b1 = int(int64_t(a.nblk)*(blockIdx.z + 1)/a.ks), bt = a.bs/16;

    D dec;
    const uint32_t * w = (const uint32_t *) ((const uint8_t *) h + h->off_streams);
    size_t step, second; // from tile to tile, from the first register to the second
    if constexpr (T::BYTES) { // u8 [N][K]
        w     += (size_t(rt*16 + (lane >> 2))*a.K + b0*a.bs)/4 + tg;
        second = size_t(8)*a.K/4;
        step   = 4;
    } else {                  // u32 [K/16][N/16][W]
        dec.init(lane);
        step   = size_t(NT)*fitq_ct<CODE>::W;
        w     += size_t(b0*bt)*step + size_t(rt)*fitq_ct<CODE>::W + T::word(lane);
        second = T::OFF;
    }
    const uint32_t * xq = a.xq + (size_t(g0)*KT + b0*bt)*32 + lane;
    const float2   * sc = (const float2 *) (a.sc + (size_t(g0)*a.nblk + b0)*8) + tg;
    const size_t xstep = size_t(KT)*32, sstep = size_t(a.nblk)*4;

    float f[NB][4];
#pragma unroll
    for (int g = 0; g < NB; ++g) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[g][i] = 0.0f;
        }
    }
    uint32_t q[FITQ_RING][T::NL], x[NB];
    const auto load = [&](const int u) {
        q[u][0] = w[0];
        if constexpr (T::NL == 2) {
            q[u][1] = w[second];
        }
        w += step;
    };
    int left = (b1 - b0)*bt/FITQ_RING; // rounds
    if (left > 0) {
#pragma unroll
        for (int u = 0; u < FITQ_RING; ++u) {
            load(u);
        }
#pragma unroll
        for (int g = 0; g < NB; ++g) {
            if (NB == 1 || g < ng) {
                x[g] = xq[g*xstep];
            }
        }
    }
    for (int b = b0; b < b1; ++b, sc += 4) {
        int d[NB][4];
#pragma unroll
        for (int g = 0; g < NB; ++g) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                d[g][i] = 0;
            }
        }
        for (int t = 0; t < bt; t += FITQ_RING) {
            const bool more = --left > 0;
#pragma unroll
            for (int u = 0; u < FITQ_RING; ++u) {
                uint32_t a0, a1;
                if constexpr (T::BYTES) {
                    a0 = q[u][0];
                    a1 = q[u][1];
                } else {
                    uint32_t r[D::NW];
                    T::gather(dec, r, [&](const int p, const int l) { return __shfl_sync(0xffffffffu, q[u][p], l); });
                    dec.decode(a0, a1, r);
                }
                if (more) { // the tile of the next round takes the place of this one
                    load(u);
                }
                xq += 32;
                const bool next = more || u + 1 < FITQ_RING;
#pragma unroll
                for (int g = 0; g < NB; ++g) {
                    if (NB == 1 || g < ng) {
                        fitq_mma(d[g], a0, a1, x[g]);
                        if (next) {
                            x[g] = xq[g*xstep];
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < NB; ++g) {
            if (NB == 1 || g < ng) {
                const float2 s = sc[g*sstep];
                f[g][0] += s.x*float(d[g][0]);
                f[g][1] += s.y*float(d[g][1]);
                f[g][2] += s.x*float(d[g][2]);
                f[g][3] += s.y*float(d[g][3]);
            }
        }
    }
    fitq_mm_store<NB>(a, f, g0, ng, rt*16 + (lane >> 2), tg);
}

// ---------------------------------------------------------------------------------------------------------------------
// keeps -use_fast_math from joining or reordering sums; no instruction
static __device__ __forceinline__ float fitq_opaque(float v) {
#if defined(__CUDA_ARCH__)
    asm volatile("" : "+f"(v));
#endif
    return v;
}

// MANY: the partial sums of 4 splits and 4 rows are on their way at once, else one after the other. Added in the same order.
template <bool MANY>
static __global__ void __launch_bounds__(256) fitq_out_kernel(const fitq_run a) {
    extern __shared__ float sm[];
    const int slot = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int pair, expert;
    if (!fitq_slot(a, slot, pair, expert)) {
        return;
    }
    const ggml_fitq_hdr * h = fitq_rec(a.data, expert);
    const uint8_t * rec = (const uint8_t *) h;
    const float * srow = (const float *) (rec + h->off_srow);
    const half  * srowh = (const half *) srow;
    const bool    f16  = h->kind == GGML_FITQ_INT8ROW;
    const float   unit = h->kind == GGML_FITQ_PACKED ? h->unit : 1.0f;
    const uint32_t * sign = h->off_out_signs && a.rot_out > 1 ? (const uint32_t *) (rec + h->off_out_signs) : nullptr;
    float xsum = 0.0f;
    for (int c = 0; c < a.nch_in; ++c) {
        xsum += a.xs[size_t(slot)*a.nch_in + c];
    }
    const float centre = (h->kind == GGML_FITQ_PACKED ? h->centre : 128.0f)*xsum;
    const float norm   = unit*a.norm_out;
    const int   rot    = min(a.rot_out, a.ch_out);
    const int   c0     = blockIdx.x*a.ch_out, len = min(a.ch_out, a.N - c0);
    const float * part = a.part + size_t(slot)*a.N + c0;
    float * y = a.y + size_t(pair)*a.N + c0;
    const bool flip = sign && a.rot_out <= a.ch_out; // else fitq_far_kernel applies the signs

    for (int i0 = 128*warp; i0 < len; i0 += 1024) {
        float v[4], sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (MANY) {
            const size_t zstep = size_t(a.n_slots)*a.N;
            for (int z = 0; z < a.ks; z += 4) {
                float p[4][4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int i = i0 + lane + 32*j;
                        p[k][j] = z + k < a.ks && i < len ? part[size_t(z + k)*zstep + i] : 0.0f; // a sum that began at +0 is never -0: + 0 keeps its bits
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sum[j] = fitq_opaque(sum[j] + p[k][j]);
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = i0 + lane + 32*j;
            float t = sum[j];
            if (i < len) {
                for (int z = 0; !MANY && z < a.ks; ++z) {
                    t += part[size_t(z)*a.n_slots*a.N + i];
                }
                t = (t - centre)*(norm*(f16 ? __half2float(srowh[c0 + i]) : srow[c0 + i]));
            }
            v[j] = t;
        }
        if (rot > 1) {
            fitq_had_warp(v, lane, rot);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = i0 + lane + 32*j;
            if (i < len) {
                if (rot > 128) {
                    sm[i] = v[j];
                } else {
                    y[i] = flip ? fitq_flip(v[j], (sign[(c0 + i) >> 5] >> ((c0 + i) & 31)) & 1u) : v[j];
                }
            }
        }
    }
    if (rot > 128) {
        __syncthreads();
        fitq_had_smem(sm, len, rot, tid);
        for (int i = tid; i < len; i += 256) {
            y[i] = flip ? fitq_flip(sm[i], (sign[(c0 + i) >> 5] >> ((c0 + i) & 31)) & 1u) : sm[i];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// table rows: y[i] = row ids[i] of an INT8ROW or PACKEDROW record
template <int CODE>
static __global__ void __launch_bounds__(256) fitq_rows_kernel(const uint8_t * data, const int32_t * ids, float * y, const int n_ids) {
    const int i = blockIdx.x;
    const ggml_fitq_hdr * h = fitq_rec(data, 0);
    const uint8_t * rec = (const uint8_t *) h;
    const int d = h->K, r = ids[i];
    y += size_t(i)*d;
    if (r < 0 || r >= int(h->N)) {
        for (int c = threadIdx.x; c < d; c += 256) {
            y[c] = 0.0f;
        }
        return;
    }
    const float s = __half2float(((const half *) (rec + h->off_srow))[r]);
    if constexpr (CODE == FITQ_BYTES) {
        const uint8_t * q = rec + h->off_streams + size_t(r)*d;
        for (int c = threadIdx.x; c < d; c += 256) {
            y[c] = float(int(q[c]) - 128)*s;
        }
    } else {
        const uint32_t * w = (const uint32_t *) (rec + h->off_streams) + size_t(r)*h->W;
        const float unit = h->unit, centre = h->centre;
        for (int iq = threadIdx.x; iq < d/4; iq += 256) {
            const int piece = iq >> 6, nv = min(256, d - 256*piece);
            const uint32_t v = fitq_ring_quad<CODE>(w + piece*fitq_ct<CODE>::W, nv, iq & 63);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                y[4*iq + k] = ((float((v >> (8*k)) & 255u) - centre)*unit)*s;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// host side
#define FITQ_FOR_CODES(X) \
    X(FITQ_FQ0P5) X(FITQ_FQ0P75) X(FITQ_FQ1) X(FITQ_FQ1P25) X(FITQ_FQ1P5) X(FITQ_FQ1P75) X(FITQ_FQ2) X(FITQ_FQ2P5) \
    X(FITQ_FQ3) X(FITQ_FQ3P5) X(FITQ_FQ4) X(FITQ_FQ4P5) X(FITQ_FQ5) X(FITQ_FQ5P5) X(FITQ_FQ6) \
    X(FITQ_T2) X(FITQ_T2P5) X(FITQ_T3) X(FITQ_T6)

struct fitq_tune { // 0 = automatic
    int ks = 0;    // splits over K
    int nb = 0;    // groups per job
    int ahead = -1; // 0, 1: fitq_mm_kernel without or with look-ahead
    int ring  = -1; // 0, 1: never, or wherever fitq_mm_ring_kernel is valid, not fitq_mm_kernel
    int many  = -1; // 0, 1: fitq_out_kernel reads the splits one after the other, or 16 sums at a time
};

static constexpr int FITQ_CHUNK_MAX = 4096; // values of a rotation in shared memory
static constexpr int FITQ_MAX_PAIRS = 4096; // per pass

static inline int fitq_low_bit(const int v) { return v & -v; }

// null if this matrix can be multiplied here, else why not
static const char * fitq_op_check(const fitq_op & o) {
    const auto pow2 = [](const int v) { return v >= 1 && (v & (v - 1)) == 0; };
    if (o.N < 16 || o.K < 16 || o.N % 16 || o.K % 16)            return "sizes are not multiples of 16";
    if (!pow2(o.rot_in) || !pow2(o.rot_out))                     return "rotation size is not a power of two";
    if (o.K % o.rot_in || o.N % o.rot_out)                       return "rotation size does not divide the matrix";
    if (o.rot_in > 16*FITQ_CHUNK_MAX || o.rot_out > 16*FITQ_CHUNK_MAX) return "rotation size above 65536";
    if (o.a8_block && (!pow2(o.a8_block) || o.a8_block < 16))    return "bad activation block";
    if (o.n_exp > FITQ_MAX_EXPERTS)                              return "too many experts";
    if (o.n_used < 1 || o.n_used > FITQ_MAX_PAIRS)               return "bad number of experts per token";
    return nullptr;
}

// sizes of one pass over n_tok tokens; returns the scratch bytes and, with a base pointer, sets the scratch pointers
static size_t fitq_plan(const fitq_op & o, const int n_tok, const int n_sm, const fitq_tune & tune, uint8_t * base, fitq_run & a) {
    a = {};
    a.data = o.data; a.x = o.x; a.x_tok = o.x_tok; a.x_used = o.x_used; a.y = o.y; a.ids = o.ids; a.ids_tok = o.ids_tok;
    a.N = o.N; a.K = o.K; a.n_exp = o.n_exp; a.rot_in = o.rot_in; a.rot_out = o.rot_out; a.n_used = o.n_used;
    a.n_pairs = n_tok*o.n_used;
    a.cw      = o.a16 ? 4 : 8;
    const int per = o.ids ? std::min(a.n_pairs, o.n_exp) : 1;       // experts that can be hit
    const int avg = (a.n_pairs/per + a.cw - 1)/a.cw;                // groups of an average one
    a.n_groups = o.ids ? a.n_pairs/a.cw + per : (a.n_pairs + a.cw - 1)/a.cw;
    a.n_slots  = a.n_groups*a.cw;
    a.nb       = tune.nb ? tune.nb : avg <= 1 ? 1 : avg <= 2 ? 2 : avg <= 4 ? 4 : 8;
    a.n_jobs   = o.ids ? a.n_groups/a.nb + per : (a.n_groups + a.nb - 1)/a.nb;

    const int bk   = std::min(128, fitq_low_bit(o.K));              // largest block the product can use
    const int want = o.a16 ? bk : o.a8_block == 0 ? o.K : std::min(o.a8_block, fitq_low_bit(o.K));
    a.bs   = std::min(want, bk);
    a.bx   = want > bk ? want : 0;
    a.nblk = o.K/a.bs;

    a.ch_in   = std::min(FITQ_CHUNK_MAX, std::max(o.rot_in, 1024));
    a.nch_in  = (o.K + a.ch_in - 1)/a.ch_in;
    a.ch_out  = std::min(FITQ_CHUNK_MAX, std::max(o.rot_out, 512));
    a.nch_out = (o.N + a.ch_out - 1)/a.ch_out;

    a.norm_in  = float(1.0/std::sqrt(double(o.rot_in)));
    a.norm_out = float(1.0/std::sqrt(double(o.rot_out)));

    const int rb = (o.N + 127)/128;
    // enough blocks to fill the card evenly when there are few rows and tokens
    const int jobs = o.ids ? std::max(1, std::min(a.n_jobs, a.n_pairs)) : a.n_jobs;
    a.ks = tune.ks ? tune.ks : (6*n_sm + rb*jobs - 1)/(rb*jobs);
    a.ks = std::max(1, std::min({a.ks, a.nblk, tune.ks ? INT_MAX : 16}));

    size_t used = 0;
    const auto take = [&](const size_t bytes) {
        uint8_t * p = base ? base + used : nullptr;
        used += (bytes + 255) & ~size_t(255);
        return p;
    };
    const size_t slots = a.n_slots;
    if (o.ids) {
        a.slots = (int2 *) take(slots*sizeof(int2));
        a.jobs  = (int4 *) take(size_t(a.n_jobs)*sizeof(int4));
    }
    a.xq   = (uint32_t *) take(size_t(a.n_groups)*o.K*8);
    a.sc   = (float *)    take(size_t(a.n_groups)*a.nblk*8*sizeof(float));
    a.xs   = (float *)    take(slots*a.nch_in*sizeof(float));
    a.part = (float *)    take(size_t(a.ks)*slots*o.N*sizeof(float));
    if (o.rot_in > a.ch_in || a.bx) {
        a.tmp = (float *) take(slots*o.K*sizeof(float));
    }
    if (a.bx) {
        a.amax = (uint32_t *) take(slots*(o.K/a.bx)*sizeof(uint32_t));
    }
    return used;
}

static int fitq_pass_tokens(const fitq_op & o) { // tokens per pass
    // dense: at most 64 MiB of partial sums, in whole jobs of 8 groups; N up to 16384 keeps 1024 tokens
    const int most = o.ids ? std::max(1, FITQ_MAX_PAIRS/o.n_used) : std::min(1024, std::max(64, (1 << 24)/o.N/64*64));
    return std::min(o.n_tok, most);
}

static size_t fitq_scratch(const fitq_op & o, const int n_sm, const fitq_tune & tune = {}) {
    fitq_run a;
    const int n = fitq_pass_tokens(o);
    size_t most = fitq_plan(o, n, n_sm, tune, nullptr, a);
    if (o.n_tok % n) { // a short last pass can split K more often
        most = std::max(most, fitq_plan(o, o.n_tok % n, n_sm, tune, nullptr, a));
    }
    return most;
}

// Measured on a 3090, N 4096 K 14336, product time ring/old: 1-2 groups 0.53-0.94 on every code; 4 groups faster only fq0p5..fq2p5, fq5, t2; 8 only fq4.
static constexpr bool fitq_ring_pays(const int code, const int nb) {
    return nb <= 2 || (nb == 4 ? code <= FITQ_FQ2P5 || code == FITQ_FQ5 || code == FITQ_T2 : code == FITQ_FQ4);
}

static bool fitq_use_ring(const fitq_run & a, const fitq_tune & tune, const int code) {
    const bool valid = tune.ahead < 0 && a.bs/16 % FITQ_RING == 0;
    return valid && (tune.ring < 0 ? fitq_ring_pays(code, a.nb) : tune.ring != 0);
}

// automatic: from 2 splits on (512 tokens: 11-13 us of the output step saved on every packed code)
static bool fitq_use_many(const fitq_run & a, const fitq_tune & tune) {
    return tune.many < 0 ? a.ks >= 2 : tune.many != 0;
}

template <int CODE>
static void fitq_launch_mm(const fitq_run & a, const fitq_tune & tune, cudaStream_t st) {
    const dim3 grid((a.N + 127)/128, a.n_jobs, a.ks);
    if (fitq_use_ring(a, tune, CODE)) {
        switch (a.nb) {
            case 1:  fitq_mm_ring_kernel<CODE, 1><<<grid, 256, 0, st>>>(a); break;
            case 2:  fitq_mm_ring_kernel<CODE, 2><<<grid, 256, 0, st>>>(a); break;
            case 4:  fitq_mm_ring_kernel<CODE, 4><<<grid, 256, 0, st>>>(a); break;
            default: fitq_mm_ring_kernel<CODE, 8><<<grid, 256, 0, st>>>(a); break;
        }
        return;
    }
    if (tune.ahead < 0 ? a.nb <= 2 : tune.ahead != 0) {
        switch (a.nb) {
            case 1:  fitq_mm_kernel<CODE, 1, true><<<grid, 256, 0, st>>>(a); return;
            case 2:  fitq_mm_kernel<CODE, 2, true><<<grid, 256, 0, st>>>(a); return;
            default: break;
        }
    }
    switch (a.nb) {
        case 1:  fitq_mm_kernel<CODE, 1, false><<<grid, 256, 0, st>>>(a); break;
        case 2:  fitq_mm_kernel<CODE, 2, false><<<grid, 256, 0, st>>>(a); break;
        case 4:  fitq_mm_kernel<CODE, 4, false><<<grid, 256, 0, st>>>(a); break;
        default: fitq_mm_kernel<CODE, 8, false><<<grid, 256, 0, st>>>(a); break;
    }
}

template <bool OUT>
static void fitq_launch_far(const fitq_run & a, const int r, cudaStream_t st) {
    const dim3 grid(((OUT ? a.N : a.K)/r + 255)/256, a.n_slots);
    switch (r) {
        case 2:  fitq_far_kernel< 2, OUT><<<grid, 256, 0, st>>>(a); break;
        case 4:  fitq_far_kernel< 4, OUT><<<grid, 256, 0, st>>>(a); break;
        case 8:  fitq_far_kernel< 8, OUT><<<grid, 256, 0, st>>>(a); break;
        default: fitq_far_kernel<16, OUT><<<grid, 256, 0, st>>>(a); break;
    }
}

template <bool A16>
static void fitq_launch_prep(const fitq_run & a, cudaStream_t st) {
    const dim3 grid(a.nch_in, a.n_slots);
    const size_t smem = a.rot_in > 128 ? size_t(a.ch_in)*sizeof(float) : 0;
    if (!a.tmp) {
        fitq_prep_kernel<A16, false, false><<<grid, 256, smem, st>>>(a);
        return;
    }
    fitq_prep_kernel<A16, false, true><<<grid, 256, smem, st>>>(a);
    if (a.rot_in > a.ch_in) {
        fitq_launch_far<false>(a, a.rot_in/a.ch_in, st);
    }
    if (a.bx) {
        fitq_amax_kernel<<<dim3(a.K/a.bx, a.n_slots), 256, 0, st>>>(a);
    }
    fitq_prep_kernel<A16, true, false><<<grid, 256, 0, st>>>(a);
}

struct fitq_timing_hook { // the test times the product alone with it
    void (*fn)(void * user, int stage) = nullptr;
    void * user = nullptr;
};

// scratch: fitq_scratch() bytes, 256-byte aligned. The caller has run fitq_op_check().
static void fitq_mul(const fitq_op & o, uint8_t * scratch, const int n_sm, cudaStream_t st, const fitq_tune & tune = {},
                     const fitq_timing_hook & hook = {}) {
    const int pass = fitq_pass_tokens(o);
    for (int t0 = 0; t0 < o.n_tok; t0 += pass) {
        fitq_op p = o;
        p.x += size_t(t0)*o.x_tok;
        p.y += size_t(t0)*o.n_used*o.N;
        if (p.ids) {
            p.ids += size_t(t0)*o.ids_tok;
        }
        fitq_run a;
        fitq_plan(p, std::min(pass, o.n_tok - t0), n_sm, tune, scratch, a);
        if (a.slots) {
            fitq_group_kernel<<<1, 256, 0, st>>>(a);
        }
        if (o.a16) {
            fitq_launch_prep<true>(a, st);
        } else {
            fitq_launch_prep<false>(a, st);
        }
        if (hook.fn) hook.fn(hook.user, 0);
#define FITQ_CASE(C) if (o.codes & (1u << C)) { fitq_launch_mm<C>(a, tune, st); }
        FITQ_FOR_CODES(FITQ_CASE)
#undef FITQ_CASE
        if (o.codes & FITQ_BIT_BYTES) {
            fitq_launch_mm<FITQ_BYTES>(a, tune, st);
        }
        if (hook.fn) hook.fn(hook.user, 1);
        const dim3   out(a.nch_out, a.n_slots);
        const size_t smem = a.rot_out > 128 ? size_t(a.ch_out)*sizeof(float) : 0;
        if (fitq_use_many(a, tune)) {
            fitq_out_kernel<true><<<out, 256, smem, st>>>(a);
        } else {
            fitq_out_kernel<false><<<out, 256, smem, st>>>(a);
        }
        if (a.rot_out > a.ch_out) {
            fitq_launch_far<true>(a, a.rot_out/a.ch_out, st);
        }
    }
}

// code: of the record, GGML_FITQ_CODE_NONE for bytes. false: unknown code
static bool fitq_get_rows(const uint8_t * data, const int code, const int32_t * ids, const int n_ids, float * y, cudaStream_t st) {
    switch (code) {
#define FITQ_CASE(C) case C: fitq_rows_kernel<C><<<n_ids, 256, 0, st>>>(data, ids, y, n_ids); return true;
        FITQ_FOR_CODES(FITQ_CASE)
        FITQ_CASE(FITQ_BYTES)
#undef FITQ_CASE
        default: return false;
    }
}
