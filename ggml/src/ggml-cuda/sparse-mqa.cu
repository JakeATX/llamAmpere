// GGML_OP_SPARSE_MQA (lane M5-ATTN, Mistral 5 Nano sparse attention). UNCOMPILED when committed: this lane may not build.
//
// Per query token: the picks are sorted by position (kernel 1), then each CTA walks a slice of the sorted picks in chunks of
// 8 rows. A warp decodes one pick's K and V row (lane owns 8 channels: the SJ-KVaRN fragment-order words are read straight
// from the record, or the exact F16 / Q8_0 row from the sink or ring), so each row is decoded once for all 16 heads. The
// 16 heads x 8 rows of scores, the online softmax and the PV sum run out of shared memory (kernel 2). With several CTAs per
// query (decode) the partial softmax states are merged by kernel 3.
//
// Why sort the picks by address: (a) the K payload of a 16-token strip and the V payload words are shared by neighbouring
// tokens, so adjacent picks hit the same 32-byte sectors; (b) the per-record metadata (Kscale/Kzero/Vch, 1.5 KB) stays in L1
// across a run of picks in one record; (c) the fp32 summation order no longer depends on the order top-k returned the picks
// (arbitrary at ties), so a run is repeatable and comparable with the CPU reference.
//
// Positions: p < S sink row p; S <= p < B sealed record (p-S)/G (paged through desc TABLE), token (p-S)%G;
// p >= B ring row S + (p-S) % cap. Same resolution as the flash attention SJ-KVaRN kernels (fattn-sjkvarn-direct.cuh).

#ifndef SMQA_HOST_EMU // tests/sparse-mqa-host-emu.cpp includes this file with emulated CUDA, see there
#include "sparse-mqa.cuh"
#include "smqa-prefill-tc.cuh"
#include "nano-smqa-coop.cuh"
#include "nano-smqa-fast.cuh"
#include "../ggml-sparse-mqa.h"
#endif

#if !defined(SMQA_HOST_EMU) && (defined(GGML_USE_HIP) || defined(GGML_USE_MUSA))

void ggml_cuda_sparse_mqa(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("GGML_OP_SPARSE_MQA is CUDA (NVIDIA) only");
}

bool ggml_cuda_sparse_mqa_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(device, dst);
    return false;
}

#else // NVIDIA CUDA

#include <algorithm>
#include <climits>
#include <cstring>
#include <cstdint>

#define SMQA_D        256   // head size of q, k and v
#define SMQA_H        16    // query heads sharing the K/V head
#define SMQA_CH       8     // picks per chunk (one per warp)
#define SMQA_THREADS  256
#define SMQA_QSTRIDE  260   // padded row strides (floats) of the q and K tiles in shared memory: 8 rows land on distinct banks
#define SMQA_KSTRIDE  260
#define SMQA_MAX_TOPK 4096
#define SMQA_PART     (SMQA_H*SMQA_D + 2*SMQA_H) // floats of one partial state: acc[16][256], m[16], l[16]

namespace {

struct smqa_params {
    const char * q;    size_t nbq1, nbq2, nbq3;
    const char * k;    size_t nbk1, nbk3;
    const char * v;    size_t nbv1, nbv3;
    const char * body;                          // sealed records, or nullptr
    const char * idx;  size_t nbi1, nbi3;       // I32 [topk, T, 1, ns]
    const char * desc; size_t nbd1;             // I32 [desc_len, ns]
    char       * dst;  size_t nbo1, nbo2, nbo3;
    float scale;
    int   T, topk, type_kv;                     // type_kv: GGML_TYPE_F16 or GGML_TYPE_Q8_0 (ring rows)
    // real sizes, for the bounds checks
    int   desc_len;                             // ints per desc row (page table entries = desc_len - GGML_SJKVARN_DESC_N_ENTRIES)
    int   n_rec;                                // records in the body pool
    int   k_rows;                               // rows of k (and v) per stream
    int64_t k_span, v_span;                     // bytes of one stream that really belong to k / v: (rows - 1)*nb1 + one row
    int   group;                                // G the op was built for (128)
    int   rec_bytes;                            // expected record bytes for D = 256, G, 4/4
};

// Descriptor sanity of one stream, once per query (in the sort kernel; ~40 integer operations, one thread). False: the
// stream's output is zeros and nothing is read outside k, v, body and desc. Per pick the kernels add one unsigned compare
// of the page-table entry against n_rec (about 2 instructions against roughly 1,000 for decoding a row).
static __device__ __forceinline__ bool smqa_stream_ok(const smqa_params & prm, const int32_t * dd) {
    const int64_t S = dd[GGML_SJKVARN_DESC_S], cap = dd[GGML_SJKVARN_DESC_CAP], B = dd[GGML_SJKVARN_DESC_B], N = dd[GGML_SJKVARN_DESC_N];
    // N > B + cap: positions B..N-1 would not fit the ring and the oldest would read what a newer one overwrote
    if (S < 0 || cap < 0 || B < S || N < 0 || S + cap > prm.k_rows || N > B + cap) {
        return false;
    }
    if (S > 0 && dd[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16) { // F16 sink block appended after the ring
        // against the real span of the tensor, not rows * stride: the last row has no trailing stride padding
        if ((S + cap)*(int64_t) prm.nbk1 + S*SMQA_D*2 > prm.k_span ||
            (S + cap)*(int64_t) prm.nbv1 + S*SMQA_D*2 > prm.v_span) {
            return false;
        }
    }
    if (B > S) {
        if (prm.body == nullptr || dd[GGML_SJKVARN_DESC_G] != prm.group || dd[GGML_SJKVARN_DESC_D] != SMQA_D ||
            (B - S) % prm.group != 0 || dd[GGML_SJKVARN_DESC_BODY_TYPE] != 0 || dd[GGML_SJKVARN_DESC_RECBYTES] != prm.rec_bytes) {
            return false;
        }
        const int64_t n_groups = (B - S)/prm.group;
        if (dd[GGML_SJKVARN_DESC_TABLE] ? n_groups > (int64_t) prm.desc_len - GGML_SJKVARN_DESC_N_ENTRIES : n_groups > prm.n_rec) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// kernel 1: causal filter + ascending sort of one query's picks. One block per (token, stream), P = pow2 >= topk.
// out[(s*T + t)*P + i] = i-th smallest valid pick (INT_MAX past the count), counts[s*T + t] = number of valid picks.
// valid = 0 <= p < min(N, QPOS0 + t + 1). Dynamic shared memory: P ints.
// ---------------------------------------------------------------------------------------------------------------------
static __global__ void __launch_bounds__(1024) smqa_sort_kernel(
        const smqa_params prm, int32_t * __restrict__ out, int32_t * __restrict__ counts, const int P) {
#ifdef SMQA_HOST_EMU
    static int32_t keys[SMQA_MAX_TOPK];
#else
    extern __shared__ int32_t keys[];
#endif
    __shared__ int n_valid;
    __shared__ int ok_stream;

    const int t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, nth = blockDim.x;
    const int32_t * dd = (const int32_t *) (prm.desc + (size_t) s*prm.nbd1);
    // causal bound in 64-bit (QPOS0 + t + 1 can pass INT_MAX); the result is <= N, so it narrows safely (negative: no pick valid)
    const int limit = (int) min((int64_t) dd[GGML_SJKVARN_DESC_N], (int64_t) dd[GGML_SJKVARN_DESC_QPOS0] + t + 1);
    const int32_t * pi = (const int32_t *) (prm.idx + (size_t) t*prm.nbi1 + (size_t) s*prm.nbi3);

    if (tid == 0) {
        n_valid = 0;
        ok_stream = smqa_stream_ok(prm, dd);
    }
    __syncthreads();
    for (int i = tid; i < P; i += nth) {
        const int p = i < prm.topk ? pi[i] : -1;
        keys[i] = (ok_stream && p >= 0 && p < limit) ? p : INT_MAX;
    }
    __syncthreads();

    // bitonic sort, ascending
    for (int kk = 2; kk <= P; kk <<= 1) {
        for (int j = kk >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < P; i += nth) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int a = keys[i], b = keys[ixj];
                    const bool up = (i & kk) == 0;
                    if ((a > b) == up) {
                        keys[i]   = b;
                        keys[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    int32_t * o = out + (size_t) (s*prm.T + t)*P;
    for (int i = tid; i < P; i += nth) {
        o[i] = keys[i];
        if (keys[i] != INT_MAX) {
            atomicAdd(&n_valid, 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        counts[s*prm.T + t] = n_valid;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// one pick's K and V row, 8 channels per lane (channels 8*lane .. 8*lane+7), rotated-domain fp32 values
// ---------------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ void smqa_ring_row8(
        const char * row, const int type, const int lane, float (&out)[8]) {
    if (type == GGML_TYPE_F16) {
        const half2 * h = (const half2 *) (row + 16*lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h[i]);
            out[2*i]     = f.x;
            out[2*i + 1] = f.y;
        }
    } else { // Q8_0: 34-byte blocks of 32 channels, the lane's 8 channels sit inside one block
        const char * blk = row + 34*(lane >> 2);
        const float d = __half2float(*(const half *) blk);
        const int8_t * qs = (const int8_t *) (blk + 2 + 8*(lane & 3));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = d*(float) qs[i];
        }
    }
}

// Fragment-order 4-bit record, token tk (ggml-sjkvarn.h code_bit / k_ch_idx / v_ch_idx for D = 256):
//   K: lane = 2c + h owns channels 16c + 8h + (0..7); its codes are nibbles l and l + 4 (l = (tk>>3) + 2h) of the 4 words
//      (strip*16 + c)*32 + 4*(tk&7) + j, channel 8*lane + 2j + e <- word j, nibble l + 4e;
//      Kscale/Kzero index j*64 + 4c + 2h + e, value = (code*Kscale + Kzero) * Ktok[tk]
//   V: channel 8*lane + i <- word (strip*16 + c)*32 + 4i + ((tk>>1)&3), nibble h + 2*(tk>>3) + 4*(tk&1);
//      Vch index i*32 + 2c + h, value = (code*Vscale[tk] + Vzero[tk]) * Vch
static __device__ __forceinline__ void smqa_body_row8(
        const char * rec, const int G, const int tk, const int lane, float (&kf)[8], float (&vf)[8]) {
    const int c = lane >> 1, h = lane & 1;
    const int strip = tk >> 4, tt = tk & 15;

    const int v_payload = SMQA_D/2*G;
    const int k_scale   = v_payload + SMQA_D/2*G;
    const int k_zero    = k_scale + 2*SMQA_D;
    const int k_tok     = k_zero  + 2*SMQA_D;
    const int v_ch      = k_tok   + 2*G;
    const int v_scale   = v_ch    + 2*SMQA_D;
    const int v_zero    = v_scale + 2*G;

    // K
    {
        const uint32_t * w = (const uint32_t *) (rec + 4*((size_t) (strip*(SMQA_D/16) + c)*32 + 4*(tt & 7)));
        const int l = (tt >> 3) + 2*h;
        const float ktok = __half2float(*(const half *) (rec + k_tok + 2*tk));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wj = w[j];
            const half2 sc = *(const half2 *) (rec + k_scale + 2*(j*(SMQA_D/4) + 4*c + 2*h));
            const half2 zp = *(const half2 *) (rec + k_zero  + 2*(j*(SMQA_D/4) + 4*c + 2*h));
            const float q0 = (float) ((wj >> (4*l)) & 15u);
            const float q1 = (float) ((wj >> (4*(l + 4))) & 15u);
            kf[2*j]     = (q0*__low2float(sc)  + __low2float(zp))  * ktok;
            kf[2*j + 1] = (q1*__high2float(sc) + __high2float(zp)) * ktok;
        }
    }
    // V
    {
        const uint32_t * w = (const uint32_t *) (rec + v_payload) + (strip*(SMQA_D/16) + c)*32 + ((tt >> 1) & 3);
        const int nib = h + 2*(tt >> 3) + 4*(tt & 1);
        const float vs = __half2float(*(const half *) (rec + v_scale + 2*tk));
        const float vz = __half2float(*(const half *) (rec + v_zero  + 2*tk));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float q  = (float) ((w[4*i] >> (4*nib)) & 15u);
            const float ch = __half2float(*(const half *) (rec + v_ch + 2*(i*(SMQA_D/8) + 2*c + h)));
            vf[i] = (q*vs + vz) * ch;
        }
    }
}

static __device__ __forceinline__ bool smqa_load_row(
        const smqa_params & prm, const int32_t * dd, const int s, const int p, const int lane,
        float (&kf)[8], float (&vf)[8]) {
    const int S = dd[GGML_SJKVARN_DESC_S], cap = dd[GGML_SJKVARN_DESC_CAP], B = dd[GGML_SJKVARN_DESC_B];
    if (p >= S && p < B) {
        const int G  = dd[GGML_SJKVARN_DESC_G];
        const int g  = (p - S) / G;
        const int tk = (p - S) - g*G;
        const int rec_i = dd[GGML_SJKVARN_DESC_TABLE] ? dd[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
        if ((unsigned) rec_i >= (unsigned) prm.n_rec) { // page-table entry past the pool (stream_ok bounded g)
            return false;
        }
        const char * rec = prm.body + (size_t) rec_i*(size_t) dd[GGML_SJKVARN_DESC_RECBYTES];
        smqa_body_row8(rec, G, tk, lane, kf, vf);
        return true;
    }
    const bool f16_sink = p < S && dd[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16;
    const int  r = p < S ? p : S + (p - S) % cap;
    const char * kr = f16_sink ? prm.k + (size_t) (S + cap)*prm.nbk1 + (size_t) s*prm.nbk3 + (size_t) p*SMQA_D*sizeof(half)
                               : prm.k + (size_t) r*prm.nbk1 + (size_t) s*prm.nbk3;
    const char * vr = f16_sink ? prm.v + (size_t) (S + cap)*prm.nbv1 + (size_t) s*prm.nbv3 + (size_t) p*SMQA_D*sizeof(half)
                               : prm.v + (size_t) r*prm.nbv1 + (size_t) s*prm.nbv3;
    const int type = f16_sink ? GGML_TYPE_F16 : prm.type_kv;
    smqa_ring_row8(kr, type, lane, kf);
    smqa_ring_row8(vr, type, lane, vf);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// kernel 2: grid (nsplit, T, ns), 256 threads. CTA (j, t, s) handles picks [j*per, (j+1)*per) of query (t, s).
// nsplit == 1 writes the normalised output, otherwise an unnormalised partial state (acc[16][256], m[16], l[16]).
// ---------------------------------------------------------------------------------------------------------------------
static __global__ void __launch_bounds__(SMQA_THREADS, 2) smqa_attn_kernel(
        const smqa_params prm, const int32_t * __restrict__ sorted, const int32_t * __restrict__ counts,
        const int P, const int nsplit, float * __restrict__ part) {
    const int split = blockIdx.x, t = blockIdx.y, s = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    __shared__ __align__(16) float qs[SMQA_H*SMQA_QSTRIDE];
    __shared__ __align__(16) float Ks[SMQA_CH*SMQA_KSTRIDE];
    __shared__ __align__(16) float Vs[SMQA_CH*SMQA_D];
    __shared__ float Sc[SMQA_H*SMQA_CH];
    __shared__ float Pm[SMQA_H*SMQA_CH];
    __shared__ float Al[SMQA_H];
    __shared__ float Ls[SMQA_H];
    __shared__ int   rv[SMQA_CH];

    const int32_t * dd = (const int32_t *) (prm.desc + (size_t) s*prm.nbd1);
    const int cnt = counts[s*prm.T + t];
    const int per = (((cnt + nsplit - 1)/nsplit) + SMQA_CH - 1)/SMQA_CH*SMQA_CH;
    const int begin = split*per;
    const int end   = min(cnt, begin + per);
    const int32_t * pk = sorted + (size_t) (s*prm.T + t)*P;

    // q: 16 heads x 256, thread = (head tid>>4, 16 channels)
    {
        const int h = tid >> 4, d0 = (tid & 15)*16;
        const float4 * src = (const float4 *) (prm.q + (size_t) h*prm.nbq1 + (size_t) t*prm.nbq2 + (size_t) s*prm.nbq3) + (d0 >> 2);
        float4 * dstq = (float4 *) (qs + h*SMQA_QSTRIDE + d0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dstq[i] = src[i];
        }
    }

    float acc[SMQA_H];
#pragma unroll
    for (int h = 0; h < SMQA_H; ++h) {
        acc[h] = 0.0f;
    }
    float m_run = -INFINITY, l_run = 0.0f; // meaningful in threads 0..15 (head = tid)

    for (int c0 = begin; c0 < end; c0 += SMQA_CH) {
        // decode: warp w -> pick c0 + w
        {
            const int i = c0 + warp;
            // sorted picks: deduplicate adjacent repeats (including across split boundaries) so each key counts once, matching masked FA
            bool valid = i < end && (i == 0 || pk[i] != pk[i - 1]);
            float kf[8], vf[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kf[e] = 0.0f;
                vf[e] = 0.0f;
            }
            if (valid) {
                valid = smqa_load_row(prm, dd, s, pk[i], lane, kf, vf);
                if (!valid) { // unreadable pick: dropped, as if it had not been picked
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        kf[e] = 0.0f;
                        vf[e] = 0.0f;
                    }
                }
            }
            float4 * kd = (float4 *) (Ks + warp*SMQA_KSTRIDE + 8*lane);
            float4 * vd = (float4 *) (Vs + warp*SMQA_D + 8*lane);
            kd[0] = make_float4(kf[0], kf[1], kf[2], kf[3]);
            kd[1] = make_float4(kf[4], kf[5], kf[6], kf[7]);
            vd[0] = make_float4(vf[0], vf[1], vf[2], vf[3]);
            vd[1] = make_float4(vf[4], vf[5], vf[6], vf[7]);
            if (lane == 0) {
                rv[warp] = valid;
            }
        }
        __syncthreads();

        // scores: thread = (head, pick, half of the channels), partner = tid ^ 1
        {
            const int h = tid >> 4, r = (tid & 15) >> 1, dh = tid & 1;
            const float4 * qp = (const float4 *) (qs + h*SMQA_QSTRIDE + 128*dh);
            const float4 * kp = (const float4 *) (Ks + r*SMQA_KSTRIDE + 128*dh);
            float a = 0.0f;
#pragma unroll 8
            for (int i = 0; i < 32; ++i) {
                const float4 x = qp[i], y = kp[i];
                a += x.x*y.x + x.y*y.y + x.z*y.z + x.w*y.w;
            }
            a += __shfl_xor_sync(0xffffffffu, a, 1);
            if (dh == 0) {
                Sc[h*SMQA_CH + r] = rv[r] ? a*prm.scale : -INFINITY;
            }
        }
        __syncthreads();

        // online softmax, one thread per head
        if (tid < SMQA_H) {
            float sv[SMQA_CH];
            float mx = -INFINITY;
#pragma unroll
            for (int r = 0; r < SMQA_CH; ++r) {
                sv[r] = Sc[tid*SMQA_CH + r];
                mx = fmaxf(mx, sv[r]);
            }
            const float m_new = fmaxf(m_run, mx);
            float alpha = 1.0f, ls = 0.0f;
            if (m_new == -INFINITY) { // nothing valid so far
#pragma unroll
                for (int r = 0; r < SMQA_CH; ++r) {
                    Pm[tid*SMQA_CH + r] = 0.0f;
                }
            } else {
                alpha = m_run == -INFINITY ? 0.0f : expf(m_run - m_new);
#pragma unroll
                for (int r = 0; r < SMQA_CH; ++r) {
                    const float p = sv[r] == -INFINITY ? 0.0f : expf(sv[r] - m_new);
                    Pm[tid*SMQA_CH + r] = p;
                    ls += p;
                }
            }
            l_run = l_run*alpha + ls;
            m_run = m_new;
            Al[tid] = alpha;
        }
        __syncthreads();

        // PV: thread = channel
        {
            float vv[SMQA_CH];
#pragma unroll
            for (int r = 0; r < SMQA_CH; ++r) {
                vv[r] = Vs[r*SMQA_D + tid];
            }
#pragma unroll
            for (int h = 0; h < SMQA_H; ++h) {
                float a = acc[h]*Al[h];
#pragma unroll
                for (int r = 0; r < SMQA_CH; ++r) {
                    a += Pm[h*SMQA_CH + r]*vv[r];
                }
                acc[h] = a;
            }
        }
        __syncthreads();
    }

    if (part == nullptr) { // single CTA per query: normalised output
        if (tid < SMQA_H) {
            Ls[tid] = l_run;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < SMQA_H; ++h) {
            const float inv = Ls[h] == 0.0f ? 0.0f : 1.0f/Ls[h]; // no valid pick: zeros
            *(float *) (prm.dst + (size_t) h*prm.nbo1 + (size_t) t*prm.nbo2 + (size_t) s*prm.nbo3 + (size_t) tid*sizeof(float)) = acc[h]*inv;
        }
    } else {
        float * base = part + ((size_t) (s*prm.T + t)*nsplit + split)*SMQA_PART;
#pragma unroll
        for (int h = 0; h < SMQA_H; ++h) {
            base[h*SMQA_D + tid] = acc[h];
        }
        if (tid < SMQA_H) {
            base[SMQA_H*SMQA_D + tid]         = m_run;
            base[SMQA_H*SMQA_D + SMQA_H + tid] = l_run;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// kernel 3: merge the nsplit partial states of a query. Grid (T, ns), 256 threads (channel).
// ---------------------------------------------------------------------------------------------------------------------
static __global__ void __launch_bounds__(SMQA_THREADS) smqa_merge_kernel(
        const smqa_params prm, const float * __restrict__ part, const int nsplit) {
    const int t = blockIdx.x, s = blockIdx.y, d = threadIdx.x;
    const float * base = part + (size_t) (s*prm.T + t)*nsplit*SMQA_PART;
    for (int h = 0; h < SMQA_H; ++h) {
        float M = -INFINITY;
        for (int j = 0; j < nsplit; ++j) {
            M = fmaxf(M, base[(size_t) j*SMQA_PART + SMQA_H*SMQA_D + h]);
        }
        float num = 0.0f, den = 0.0f;
        if (M != -INFINITY) {
            for (int j = 0; j < nsplit; ++j) {
                const float * pj = base + (size_t) j*SMQA_PART;
                const float mj = pj[SMQA_H*SMQA_D + h];
                if (mj != -INFINITY) {
                    const float w = expf(mj - M);
                    num += w*pj[h*SMQA_D + d];
                    den += w*pj[SMQA_H*SMQA_D + SMQA_H + h];
                }
            }
        }
        *(float *) (prm.dst + (size_t) h*prm.nbo1 + (size_t) t*prm.nbo2 + (size_t) s*prm.nbo3 + (size_t) d*sizeof(float)) =
            den > 0.0f ? num/den : 0.0f;
    }
}

} // namespace

#ifndef SMQA_HOST_EMU

void ggml_cuda_sparse_mqa(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * idx  = dst->src[3];
    const ggml_tensor * desc = dst->src[4];
    const ggml_tensor * body = dst->src[5];

    GGML_ASSERT(ggml_cuda_sparse_mqa_supported(ctx.device, dst)); // every shape check lives there and in ggml_sparse_mqa_valid

    if (ggml_cuda_smqa_prefill_tc_try(ctx, dst)) {
        return;
    }

    if (ggml_cuda_nano_smqa_coop_try(ctx, dst)) {
        return;
    }

    const int T  = (int) q->ne[2];
    const int ns = (int) q->ne[3];
    const int topk = (int) idx->ne[0];

    smqa_params prm;
    prm.q    = (const char *) q->data;    prm.nbq1 = q->nb[1]; prm.nbq2 = q->nb[2]; prm.nbq3 = q->nb[3];
    prm.k    = (const char *) k->data;    prm.nbk1 = k->nb[1]; prm.nbk3 = k->nb[3];
    prm.v    = (const char *) v->data;    prm.nbv1 = v->nb[1]; prm.nbv3 = v->nb[3];
    prm.body = body ? (const char *) body->data : nullptr;
    prm.idx  = (const char *) idx->data;  prm.nbi1 = idx->nb[1]; prm.nbi3 = idx->nb[3];
    prm.desc = (const char *) desc->data; prm.nbd1 = desc->nb[1];
    prm.dst  = (char *) dst->data;        prm.nbo1 = dst->nb[1]; prm.nbo2 = dst->nb[2]; prm.nbo3 = dst->nb[3];
    memcpy(&prm.scale, (const float *) dst->op_params + 0, sizeof(float));
    prm.T = T;
    prm.topk = topk;
    prm.type_kv = k->type;
    prm.desc_len = (int) desc->ne[0];
    prm.k_rows   = (int) k->ne[1];
    prm.k_span   = (int64_t) (k->ne[1] - 1)*(int64_t) k->nb[1] + (int64_t) ggml_row_size(k->type, SMQA_D);
    prm.v_span   = (int64_t) (v->ne[1] - 1)*(int64_t) v->nb[1] + (int64_t) ggml_row_size(v->type, SMQA_D);
    prm.group    = body ? dst->op_params[4] : 0;
    prm.rec_bytes = body ? (int) ggml_sj_kvarn_rec_bytes(SMQA_D, prm.group, 4, 4) : 0;
    prm.n_rec    = body ? (int) std::min<int64_t>(INT_MAX, (int64_t) ggml_nbytes(body)/prm.rec_bytes) : 0;

    cudaStream_t stream = ctx.stream();

    int P = 2;
    while (P < topk) {
        P <<= 1;
    }

    ggml_cuda_pool_alloc<int32_t> sorted(ctx.pool(), (size_t) ns*T*P);
    ggml_cuda_pool_alloc<int32_t> counts(ctx.pool(), (size_t) ns*T);

    ggml_cuda_nano_smqa_params nprm;
    static_assert(sizeof(nprm) == sizeof(prm), "nano_smqa_params layout mismatch");
    std::memcpy(&nprm, &prm, sizeof(nprm));

    {
        if (!ggml_cuda_nano_smqa_sort_try(ctx, nprm, sorted.get(), counts.get(), P, ns, stream)) {
            const int nth = std::min(1024, std::max(32, P/2));
            smqa_sort_kernel<<<dim3(T, ns), nth, (size_t) P*sizeof(int32_t), stream>>>(prm, sorted.get(), counts.get(), P);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    // decode (few queries): split the picks of a query over several CTAs; prefill (many queries): one CTA each
    // (2 CTAs per SM: 34 KB of shared memory each); at least 64 picks per CTA, at most 32 CTAs per query
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int Q   = T*ns;
    int nsplit = 1;
    if (Q < 2*nsm) {
        nsplit = std::min(32, (2*nsm + Q - 1)/Q);
        nsplit = std::min(nsplit, std::max(1, topk/64));
    }

    ggml_cuda_pool_alloc<float> part(ctx.pool());
    if (nsplit > 1) {
        part.alloc((size_t) Q*nsplit*SMQA_PART);
    }

    if (!ggml_cuda_nano_smqa_attn_try(
            ctx, nprm, sorted.get(), counts.get(), P, nsplit, ns, nsplit > 1 ? part.get() : nullptr, stream)) {
        smqa_attn_kernel<<<dim3(nsplit, T, ns), SMQA_THREADS, 0, stream>>>(
            prm, sorted.get(), counts.get(), P, nsplit, nsplit > 1 ? part.get() : nullptr);
        CUDA_CHECK(cudaGetLastError());
    }

    if (nsplit > 1) {
        if (!ggml_cuda_nano_smqa_merge_try(ctx, nprm, part.get(), nsplit, ns, stream)) {
            smqa_merge_kernel<<<dim3(T, ns), SMQA_THREADS, 0, stream>>>(prm, part.get(), nsplit);
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

// Every shape, stride, alignment, span and body check is ggml-sparse-mqa.h (shared with the CPU reference and the emulation test).
bool ggml_cuda_sparse_mqa_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
    return ggml_sparse_mqa_cuda_ok(dst);
}

#endif // SMQA_HOST_EMU

#endif // NVIDIA CUDA
