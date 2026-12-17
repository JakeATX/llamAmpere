// [M5-MOE] Mistral 5 Nano routed experts on CUDA (sm_80+, written for sm_86).
//
// Per route (token t, slot r, expert e = ids[r, t]):   y = down_e . act(up_e . x_t)      up 768 -> 4096, down 4096 -> 768
//   act(z) = relu(limit * tanh(z / limit))^2           limit = 16 (squared_relu_tanh_clamp_scale: a SOFT clamp, no gate matrix)
// The router, latent_down / latent_up, the shared expert and the residual stay graph ops. Maths: tests/m5_moe_ref.py.
//
// THREE MODES of GGML_OP_M5_MOE (ggml.h):
//   EXPERTS  one ticketed kernel: up + activation + Q8_1 requantisation of the 4096-vector, then down, for ALL routes of
//            1..8 tokens and for BOTH groups (hot and cold bucket of a layer) in ONE launch. MXFP4 weights; NVFP4 only with
//            LLAMA_M5_MOE_NVFP4=1 (see "rounding" below). Writes the unweighted per-route outputs Y [768, R, T].
//   ACT      elementwise activation (prefill: plain mul_mat_id -> ACT -> plain mul_mat_id, the proven grouped kernels).
//   REDUCE   out[:, t] = rms_norm(sum_r w[r, t] * (y0 + y1)) * norm_w  (both groups, optional norm), one block per token.
//
// WHY ONE LAUNCH FOR BOTH GROUPS (the estimate behind it, not a measurement): a decode token reads ~10 routes x 1.7-3.3 MB, so
// the layer is a few tens of microseconds of bytes per card and the launch + tail of a second kernel (about 2 us each, 28
// layers) is a visible share. Two group-launches would also each fill the 82 SMs of a 3090 only partly (10 routes x 64 up
// tiles is 640 items, 10 x 48 down tiles 480, mixed over two launches they leave a tail each). The group of a route is a
// per-route field, so one work list covers both; the cost is a runtime switch on the format per item (4 template
// instances, uniform per block). LLAMA_M5_MOE_SPLIT=1 runs the same code as two launches (up items, then down items).
//
// TICKET SCHEDULE (the fusion of up and down in one launch). Items are numbered: all up items first, then all down items.
// A block claims its next item with atomicAdd on a counter, so every up item has been claimed (by a block that is
// resident and runs to completion) before any down item is claimed; a down item waits on the counter of its route, which
// only up items increase: no deadlock whatever the grid size or the SM count. The counters are reset by a memset node in
// front of the launch. The same schedule is emulated in tests/m5_moe_ref.py (random interleavings, mutation checked).
//   up item   (route leader q, tile of 64 of the 4096 rows): dot of 64 expert rows against the Q8_1 of x for every token
//             that picked this expert, activation, Q8_1 of the 64 results (two 32-blocks) into the h buffer.
//   down item (route leader q, tile of 16 of the 768 rows): waits for the 64 up tiles of q, loads the Q8_1 h vectors of the
//             followers into shared memory, dots 16 expert rows, writes Y.
// DEDUPE: a route is a LEADER when no earlier route of the batch has the same (group, expert); the leader item serves all
// followers (every token that picked that expert, up to 16, in passes of 4) with one read of the weights. Followers have no
// items. Multi-user batches and draft verification (tokens of different sequences) are just tokens: nothing here knows sequences.
//
// ROUNDING (any change of rounding has its own switch, LLAMA_M5_MOE_FUSED is the master and the default is off = the old path
// exactly): the dot products use the stock vec_dot_mxfp4_q8_1 / vec_dot_nvfp4_q8_1 on Q8_1 activations quantised exactly like
// quantize_q8_1, so every integer sum is the same as the plain mmvq path; only the float summation order over blocks differs
// (one warp per row here), and REDUCE adds the routes in ascending order. NVFP4 is OFF in this kernel by default
// (LLAMA_M5_MOE_NVFP4=1): the fork's own NVFP4 decode kernels (nvfp4moe*) may use f32/f16 activations and per-expert scale
// tricks, so an NVFP4 hot group takes the plain kernels unless asked. Squared ReLU runs in the order of the unfused ops.
//
// CUDA GRAPHS: no host sync, fixed grids, scratch from the context pool, counters reset by a memset node.
//
// UNCOMPILED: written without nvcc (the coordinator arranges the build). Self-reviewed twice against tests/m5_moe_ref.py.

#include "m5-moe.cuh"
#include "vecdotq.cuh"
#include "nvfp4-planar.cuh"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_m5_moe_supported(const ggml_tensor *, int) { return false; }
void ggml_cuda_m5_moe(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("M5_MOE is NVIDIA-only"); }
uint64_t ggml_cuda_m5_moe_dispatch_count(int, int) { return 0; }

#else

static constexpr int M5_FMT_MXFP4 = 0;
static constexpr int M5_FMT_NVFP4 = 1;

static constexpr int M5_NTHR    = 128;   // 4 warps
static constexpr int M5_NW      = M5_NTHR / 32;
static constexpr int M5_UT      = 64;    // up rows per item (4 warps x 16 rows) = two Q8_1 blocks of h
static constexpr int M5_DT      = 16;    // down rows per item (4 warps x 4 rows)
static constexpr int M5_FC      = 4;     // followers per pass
static constexpr int M5_MAX_FOL = 16;    // followers per leader (a token routes one expert once, so <= tokens <= 8)
static constexpr int M5_MAX_TOK = 8;
static constexpr int M5_NBX_MAX = 48;    // Q8_1 blocks of x: K1 <= 1536
static constexpr int M5_NBH_MAX = 128;   // Q8_1 blocks of h: F <= 4096
static constexpr int M5_K1_MAX  = 1536;
static constexpr int M5_F_MAX   = 4096;
static constexpr int M5_XQ_BYTES = M5_FC * M5_NBX_MAX * (int) sizeof(block_q8_1);   // 6912
static constexpr int M5_SMEM_BYTES = M5_FC * M5_NBH_MAX * (int) sizeof(block_q8_1); // 18432 (down items; up items use 7936)
static_assert(M5_XQ_BYTES + M5_FC * M5_UT * 4 <= M5_SMEM_BYTES, "up item smem exceeds the union");
static_assert(M5_UT == 2 * QK8_1 && M5_NTHR == 128, "tile geometry");

struct m5_grp {
    const char    * up;  int64_t up_nb1, up_nb2;
    const char    * dn;  int64_t dn_nb1, dn_nb2;
    const int32_t * ids; int64_t ids_nb0, ids_nb1;   // bytes
    const float   * rs;                               // [R, T, 2] contiguous or nullptr
    const float   * map;                              // logical id -> group-local slot (-1: not this group's), or nullptr
    int up_fmt, dn_fmt, n_e, map_n;
};

struct m5_params {
    m5_grp g[2];
    int    ng;
    const float * x;           // [K1, T] contiguous
    float       * y;           // [K1, R, T] contiguous
    block_q8_1  * hq;          // [Q][F/32] Q8_1 of act(up) per route
    int         * ticket;      // [2] item counters (index 1 only in the split mode)
    int         * done;        // [Q] up tiles finished per leader
    int K1, F, R, T, Q, nU, nD;
    float limit, inv_limit;
};

// ------------------------------------------------------------------------------------------------ formats
template <int FMT> struct m5_fmt;
template <> struct m5_fmt<M5_FMT_MXFP4> {
    static constexpr int QK  = QK_MXFP4;                 // weights per block
    static constexpr int QI  = QI_MXFP4;
    static constexpr int VDR = VDR_MXFP4_Q8_1_MMVQ;
    static __device__ __forceinline__ float dot(const void * row, const block_q8_1 * y, int kbx, int iqs) {
        return vec_dot_mxfp4_q8_1(row, y, kbx, iqs);
    }
};
template <> struct m5_fmt<M5_FMT_NVFP4> {
    static constexpr int QK  = QK_NVFP4;
    static constexpr int QI  = QI_NVFP4;
    static constexpr int VDR = VDR_NVFP4_Q8_1_MMVQ;
    static __device__ __forceinline__ float dot(const void * row, const block_q8_1 * y, int kbx, int iqs) {
        return vec_dot_nvfp4_q8_1(row, y, kbx, iqs);
    }
};

static int m5_fmt_of(enum ggml_type t, bool nvfp4_ok) {
    if (t == GGML_TYPE_MXFP4) { return M5_FMT_MXFP4; }
    if (t == GGML_TYPE_NVFP4 && nvfp4_ok) { return M5_FMT_NVFP4; }
    return -1;
}

// ------------------------------------------------------------------------------------------------ device helpers
static __device__ __forceinline__ float m5_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float m5_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// one 32-value block, one value per lane: the arithmetic of quantize_q8_1 (d = amax / 127, q = roundf(x / d), ds = half2(d, sum x))
static __device__ __forceinline__ void m5_quant32(const float v, block_q8_1 * dst, const int lane) {
    const float amax = m5_warp_max(fabsf(v));
    const float sum  = m5_warp_sum(v);
    const float d    = amax / 127.0f;
    dst->qs[lane] = amax == 0.0f ? (int8_t) 0 : (int8_t) roundf(v / d);
    if (lane == 0) {
        dst->ds = __floats2half2_rn(d, sum);
    }
}

// relu(limit * tanh(z * (1 / limit)))^2 in the order of the unfused ops (scale, tanh, scale, relu, sqr)
static __device__ __forceinline__ float m5_act(const float z, const float limit, const float inv_limit) {
    float v = tanhf(z * inv_limit) * limit;
    v = v > 0.0f ? v : 0.0f;
    return v * v;
}

// group and expert of route q (q = t * R + r), packed (g << 28) | e; -1 when no group owns the route (id < 0 or out of range);
// group 0 wins when both do
static __device__ __forceinline__ int m5_route_code(const m5_params & P, const int q) {
    const int t = q / P.R;
    const int r = q - t * P.R;
    for (int g = 0; g < P.ng; ++g) {
        const m5_grp & G = P.g[g];
        int id = *(const int32_t *) ((const char *) G.ids + (int64_t) r * G.ids_nb0 + (int64_t) t * G.ids_nb1);
        if (G.map != nullptr) {
            id = (id >= 0 && id < G.map_n) ? (int) G.map[id] : -1;            // the B2 bucket maps: no remap nodes in the graph
        }
        if (id >= 0 && id < G.n_e) {
            return (g << 28) | id;
        }
    }
    return -1;
}

// Warp 0 scans the routes of the batch: status -1 = no expert (zero row), 0 = a follower (an earlier route has the same
// expert: no work), 1 = leader; for a leader the list of its routes q2 >= q with the same (group, expert), in ascending
// order (q itself first). All threads leave with the results in shared memory.
static __device__ __forceinline__ void m5_scan(const m5_params & P, const int q, int * s_status, int * s_nf, int * s_code, int * s_list) {
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        const int me   = m5_route_code(P, q);
        int  nf      = 0;
        bool earlier = false;
        if (me >= 0) {
            for (int base = 0; base < P.Q; base += 32) {
                const int  q2   = base + lane;
                const bool same = q2 < P.Q && m5_route_code(P, q2) == me;
                const unsigned m_before = __ballot_sync(0xffffffffu, same && q2 < q);
                const bool     fol      = same && q2 >= q;
                const unsigned m_fol    = __ballot_sync(0xffffffffu, fol);
                earlier = earlier || m_before != 0u;
                if (fol) {
                    const int idx = nf + __popc(m_fol & ((1u << lane) - 1u));
                    if (idx < M5_MAX_FOL) {
                        s_list[idx] = q2;
                    }
                }
                nf += __popc(m_fol);
            }
        }
        if (lane == 0) {
            *s_status = me < 0 ? -1 : (earlier ? 0 : 1);
            *s_nf     = nf < M5_MAX_FOL ? nf : M5_MAX_FOL;
            *s_code   = me;
        }
    }
    __syncthreads();
}

// one warp, one weight row against nc activation vectors held as Q8_1 in shared memory (ystride blocks apart). The thread
// mapping is the one of mul_mat_vec_q: QI / VDR threads per weight block, 32 / (QI / VDR) blocks per step.
template <int FMT>
static __device__ __forceinline__ void m5_dot_row(const char * row, const block_q8_1 * y, const int ystride, const int nblk,
        const int nc, const int lane, float (&acc)[M5_FC]) {
    using F = m5_fmt<FMT>;
    constexpr int TPB      = F::QI / F::VDR;
    constexpr int PER_ITER = 32 / TPB;
    const int iqs = F::VDR * (lane % TPB);
    for (int kbx = lane / TPB; kbx < nblk; kbx += PER_ITER) {
        const int kby = kbx * (F::QK / QK8_1);
#pragma unroll
        for (int j = 0; j < M5_FC; ++j) {
            if (j < nc) {
                acc[j] += F::dot(row, y + j * ystride + kby, kbx, iqs);
            }
        }
    }
}

template <int UF>
static __device__ void m5_up_item(const m5_params & P, const m5_grp & G, const int e, const int tile, const int * s_list,
        const int nf, unsigned char * s_raw, const int q_lead) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    block_q8_1 * xq = (block_q8_1 *) s_raw;                       // [FC][NBX_MAX]
    float      * hf = (float *) (s_raw + M5_XQ_BYTES);            // [FC][UT]
    const int nbx = P.K1 / QK8_1;
    const int nblk = P.K1 / m5_fmt<UF>::QK;
    const char * up_e = G.up + (int64_t) e * G.up_nb2;

    for (int pass = 0; pass < nf; pass += M5_FC) {
        const int nc = nf - pass < M5_FC ? nf - pass : M5_FC;

        for (int b = warp; b < nc * nbx; b += M5_NW) {
            const int j   = b / nbx;
            const int blk = b - j * nbx;
            const int tok = s_list[pass + j] / P.R;
            m5_quant32(P.x[(size_t) tok * P.K1 + blk * QK8_1 + lane], xq + j * M5_NBX_MAX + blk, lane);
        }
        __syncthreads();

        for (int i = 0; i < M5_UT / M5_NW; ++i) {
            const int lr = warp * (M5_UT / M5_NW) + i;
            const char * row = up_e + (int64_t) (tile * M5_UT + lr) * G.up_nb1;
            float acc[M5_FC] = { 0.0f, 0.0f, 0.0f, 0.0f };
            m5_dot_row<UF>(row, xq, M5_NBX_MAX, nblk, nc, lane, acc);
#pragma unroll
            for (int j = 0; j < M5_FC; ++j) {
                if (j < nc) {                                      // warp-uniform: skip the shuffles of unused followers
                    acc[j] = m5_warp_sum(acc[j]);
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < M5_FC; ++j) {
                    if (j < nc) {
                        const float s_up = G.rs ? G.rs[s_list[pass + j]] : 1.0f;      // rs [R, T, 2]: index c * Q + q
                        hf[j * M5_UT + lr] = m5_act(acc[j] * s_up, P.limit, P.inv_limit);
                    }
                }
            }
        }
        __syncthreads();

        for (int idx = warp; idx < nc * 2; idx += M5_NW) {
            const int j = idx >> 1;
            const int b = idx & 1;
            const int fq = s_list[pass + j];
            m5_quant32(hf[j * M5_UT + b * QK8_1 + lane], P.hq + (size_t) fq * (P.F / QK8_1) + tile * 2 + b, lane);
        }
        __syncthreads();                                           // xq / hf are reused by the next pass
    }
    __threadfence();                                               // h writes visible before the counter moves
    __syncthreads();
    if (tid == 0) {
        atomicAdd(&P.done[q_lead], 1);
    }
}

template <int DF>
static __device__ void m5_down_item(const m5_params & P, const m5_grp & G, const int e, const int tile, const int * s_list,
        const int nf, unsigned char * s_raw, const int q_lead, const bool wait) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (wait) {
        if (tid == 0) {
            while (*(volatile const int *) &P.done[q_lead] < P.nU) {
                __nanosleep(40);
            }
        }
        __syncthreads();
        __threadfence();                                           // acquire: the h blocks below are read after the counter
    }
    block_q8_1 * hq = (block_q8_1 *) s_raw;                        // [FC][NBH_MAX]
    const int nbh  = P.F / QK8_1;
    const int nblk = P.F / m5_fmt<DF>::QK;
    const char * dn_e = G.dn + (int64_t) e * G.dn_nb2;

    for (int pass = 0; pass < nf; pass += M5_FC) {
        const int nc = nf - pass < M5_FC ? nf - pass : M5_FC;
        for (int j = 0; j < nc; ++j) {
            const int * src = (const int *) (P.hq + (size_t) s_list[pass + j] * nbh);
            int * dst = (int *) (hq + j * M5_NBH_MAX);
            const int n_int = nbh * (int) (sizeof(block_q8_1) / sizeof(int));
            for (int i = tid; i < n_int; i += M5_NTHR) {
                dst[i] = __ldcg(src + i);
            }
        }
        __syncthreads();

        for (int i = 0; i < M5_DT / M5_NW; ++i) {
            const int row = tile * M5_DT + warp * (M5_DT / M5_NW) + i;
            const char * rowp = dn_e + (int64_t) row * G.dn_nb1;
            float acc[M5_FC] = { 0.0f, 0.0f, 0.0f, 0.0f };
            m5_dot_row<DF>(rowp, hq, M5_NBH_MAX, nblk, nc, lane, acc);
#pragma unroll
            for (int j = 0; j < M5_FC; ++j) {
                if (j < nc) {                                      // warp-uniform: skip the shuffles of unused followers
                    acc[j] = m5_warp_sum(acc[j]);
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < M5_FC; ++j) {
                    if (j < nc) {
                        const int fq = s_list[pass + j];
                        const float s_dn = G.rs ? G.rs[P.Q + fq] : 1.0f;
                        P.y[(size_t) fq * P.K1 + row] = acc[j] * s_dn;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// phase 0: one launch, all items, down items wait for their up tiles. Split mode: phase 1 = up items, phase 2 = down items
// (a kernel boundary orders them; no wait, own ticket counter).
__global__ void __launch_bounds__(M5_NTHR, 4)
k_m5_moe_fused(const m5_params P, const int phase) {
    __shared__ int s_item, s_status, s_nf, s_code;
    __shared__ int s_list[M5_MAX_FOL];
    __shared__ __align__(16) unsigned char s_raw[M5_SMEM_BYTES];

    const int nUI   = P.Q * P.nU;
    const int total = nUI + P.Q * P.nD;
    const int end   = phase == 1 ? nUI : total;
    int * const ticket = P.ticket + (phase == 2 ? 1 : 0);

    for (;;) {
        if (threadIdx.x == 0) {
            s_item = atomicAdd(ticket, 1) + (phase == 2 ? nUI : 0);
        }
        __syncthreads();
        const int item = s_item;
        __syncthreads();                                           // s_item is rewritten next round
        if (item >= end) {
            break;
        }
        const bool is_up = item < nUI;
        const int  j     = is_up ? item : item - nUI;
        const int  nt    = is_up ? P.nU : P.nD;
        const int  q     = j / nt;
        const int  tile  = j - q * nt;

        m5_scan(P, q, &s_status, &s_nf, &s_code, s_list);          // ends with __syncthreads
        const int status = s_status;
        const int code   = s_code;
        const int nf     = s_nf;

        if (status == 1) {
            const m5_grp & G = P.g[code >> 28];
            const int e = code & 0x0fffffff;
            if (is_up) {
                if (G.up_fmt == M5_FMT_MXFP4) { m5_up_item<M5_FMT_MXFP4>(P, G, e, tile, s_list, nf, s_raw, q); }
                else                          { m5_up_item<M5_FMT_NVFP4>(P, G, e, tile, s_list, nf, s_raw, q); }
            } else {
                if (G.dn_fmt == M5_FMT_MXFP4) { m5_down_item<M5_FMT_MXFP4>(P, G, e, tile, s_list, nf, s_raw, q, phase == 0); }
                else                          { m5_down_item<M5_FMT_NVFP4>(P, G, e, tile, s_list, nf, s_raw, q, phase == 0); }
            }
        } else if (status == -1 && !is_up) {
            if (threadIdx.x < M5_DT) {
                P.y[(size_t) q * P.K1 + tile * M5_DT + threadIdx.x] = 0.0f;   // a route no group owns: a zero row
            }
        }
        __syncthreads();                                           // s_raw / s_list are rewritten next round
    }
}

__global__ void k_m5_act(const float * a, float * y, const int64_t n, const float limit, const float inv_limit) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        y[i] = m5_act(a[i], limit, inv_limit);
    }
}

// one block per token, 256 threads, up to 16 values per thread (K1 <= 4096)
__global__ void __launch_bounds__(256)
k_m5_reduce(const float * y0, const float * y1, const float * wts, const float * nw, float * out,
        const int K1, const int R, const float eps) {
    __shared__ float s_red[8];
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i] = 0.0f;
    }
    for (int r = 0; r < R; ++r) {
        const float w = wts[(size_t) t * R + r];
        const float * a = y0 + ((size_t) t * R + r) * K1;
        const float * b = y1 ? y1 + ((size_t) t * R + r) * K1 : nullptr;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int d = tid + i * 256;
            if (d < K1) {
                acc[i] += w * (b ? a[d] + b[d] : a[d]);
            }
        }
    }
    float scale = 1.0f;
    if (nw) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            ss += acc[i] * acc[i];                                 // acc[i] = 0 where d >= K1
        }
        ss = m5_warp_sum(ss);
        if ((tid & 31) == 0) {
            s_red[tid >> 5] = ss;
        }
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            tot += s_red[i];
        }
        scale = rsqrtf(tot / (float) K1 + eps);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int d = tid + i * 256;
        if (d < K1) {
            out[(size_t) t * K1 + d] = nw ? (acc[i] * scale) * nw[d] : acc[i];
        }
    }
}

// ------------------------------------------------------------------------------------------------ host
static bool m5_env_on(const char * name) {
    const char * e = getenv(name);
    return e != nullptr && *e != '\0' && atoi(e) != 0;
}

static bool m5_nvfp4_allowed() { static const bool v = m5_env_on("LLAMA_M5_MOE_NVFP4"); return v; }
static bool m5_split_mode()    { static const bool v = m5_env_on("LLAMA_M5_MOE_SPLIT");  return v; }

static std::atomic<uint64_t> g_m5_launches[GGML_CUDA_MAX_DEVICES][3];
static std::atomic<bool>     g_m5_logged{false};

uint64_t ggml_cuda_m5_moe_dispatch_count(int device, int mode) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || mode < 0 || mode > 2) {
        return 0;
    }
    return g_m5_launches[device][mode].load(std::memory_order_relaxed);
}

static bool m5_mat_ok(const ggml_tensor * w, const bool nvfp4_ok) {
    if (w == nullptr || m5_fmt_of(w->type, nvfp4_ok) < 0 || w->ne[3] != 1 || w->nb[0] != ggml_type_size(w->type)) {
        return false;
    }
    if (w->nb[1] != ggml_row_size(w->type, w->ne[0]) || w->nb[2] < w->nb[1] * (size_t) w->ne[1] || w->nb[2] % 4 != 0) {
        return false;
    }
    if (w->type == GGML_TYPE_NVFP4 && ggml_cuda_nvfp4_planar_any(w)) {
        return false;                                              // planar layout is read by its own kernels only
    }
    if (w->buffer != nullptr && ggml_backend_buffer_is_host(w->buffer)) {
        return false;                                              // host experts: the CPU or the MoE cache bank, not this kernel
    }
    return w->data == nullptr || ((uintptr_t) w->data % 4) == 0;
}

static bool m5_group_ok(const ggml_tensor * x, const ggml_tensor * const * s, const bool nvfp4_ok) {
    const ggml_tensor * ids = s[0];
    const ggml_tensor * map = s[1];
    const ggml_tensor * up  = s[2];
    const ggml_tensor * dn  = s[3];
    const ggml_tensor * rs  = s[4];
    if (ids == nullptr || up == nullptr || dn == nullptr || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
            ids->nb[1] % sizeof(int32_t) != 0) {
        return false;
    }
    if (map != nullptr && (map->type != GGML_TYPE_F32 || !ggml_is_contiguous(map))) {
        return false;
    }
    if (!m5_mat_ok(up, nvfp4_ok) || !m5_mat_ok(dn, nvfp4_ok)) {
        return false;
    }
    const int64_t K1 = x->ne[0];
    const int64_t F  = up->ne[1];
    if (K1 % 64 != 0 || K1 > M5_K1_MAX || F % M5_UT != 0 || F > M5_F_MAX || K1 % M5_DT != 0) {
        return false;
    }
    if (up->ne[0] != K1 || dn->ne[0] != F || dn->ne[1] != K1 || up->ne[2] != dn->ne[2] || up->ne[2] >= (1 << 28)) {
        return false;
    }
    return rs == nullptr || (rs->type == GGML_TYPE_F32 && ggml_is_contiguous(rs));
}

bool ggml_cuda_m5_moe_supported(const ggml_tensor * op, int cc) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || op->type != GGML_TYPE_F32) {
        return false;
    }
    switch (ggml_m5_moe_mode(op)) {
        case GGML_M5_MOE_ACT:
            return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op);
        case GGML_M5_MOE_REDUCE: {
            const ggml_tensor * y0 = op->src[0];
            const ggml_tensor * y1 = op->src[3];
            return y0 != nullptr && op->src[1] != nullptr && y0->ne[0] <= 16 * 256 && ggml_is_contiguous(y0) &&
                   ggml_is_contiguous(op->src[1]) && (y1 == nullptr || ggml_is_contiguous(y1)) && ggml_is_contiguous(op) &&
                   (op->src[2] == nullptr || ggml_is_contiguous(op->src[2]));
        }
        case GGML_M5_MOE_EXPERTS: {
            const ggml_tensor * x = op->src[0];
            const bool nv = m5_nvfp4_allowed();
            if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[1] > M5_MAX_TOK ||
                    !ggml_is_contiguous(op)) {
                return false;
            }
            if (!m5_group_ok(x, op->src + 1, nv)) {
                return false;
            }
            if (op->src[6] != nullptr && (!m5_group_ok(x, op->src + 6, nv) || op->src[8]->ne[1] != op->src[3]->ne[1])) {
                return false;
            }
            // every route has its own Q8_1 h vector (F/32 blocks of 36 bytes) in the scratch; keep it small
            return (int64_t) op->ne[1] * op->ne[2] <= M5_MAX_TOK * 16;
        }
        default:
            return false;
    }
}

static void m5_log_engaged(const char * what, const ggml_tensor * dst) {
    bool expected = false;
    if (!g_m5_logged.compare_exchange_strong(expected, true)) {
        return;
    }
    if (ggml_m5_moe_mode(dst) == GGML_M5_MOE_EXPERTS) {
        const ggml_tensor * u1 = dst->src[8];
        fprintf(stderr, "[M5-MOE] ENGAGED fused Nano expert path (LLAMA_M5_MOE_FUSED): first op %s, %d token(s) x %d routes, "
                        "group 0 %s%s%s, %s mode (LLAMA_M5_MOE_SPLIT=1 splits the launch, LLAMA_M5_MOE_NVFP4=1 allows NVFP4)\n",
                what, (int) dst->ne[2], (int) dst->ne[1], ggml_type_name(dst->src[3]->type),
                u1 ? ", group 1 " : "", u1 ? ggml_type_name(u1->type) : "", m5_split_mode() ? "split" : "single-launch");
    } else {
        fprintf(stderr, "[M5-MOE] ENGAGED fused Nano expert path (LLAMA_M5_MOE_FUSED): first op %s (prefill / plain-kernel "
                        "composition: the matmuls stay mul_mat_id)\n", what);
    }
}

static void m5_experts(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const bool nv = m5_nvfp4_allowed();
    cudaStream_t stream = ctx.stream();

    m5_params P = {};
    P.ng = dst->src[6] != nullptr ? 2 : 1;
    for (int g = 0; g < P.ng; ++g) {
        const ggml_tensor * ids = dst->src[1 + 5 * g];
        const ggml_tensor * map = dst->src[2 + 5 * g];
        const ggml_tensor * up  = dst->src[3 + 5 * g];
        const ggml_tensor * dn  = dst->src[4 + 5 * g];
        const ggml_tensor * rs  = dst->src[5 + 5 * g];
        m5_grp & G = P.g[g];
        G.up = (const char *) up->data; G.up_nb1 = (int64_t) up->nb[1]; G.up_nb2 = (int64_t) up->nb[2];
        G.dn = (const char *) dn->data; G.dn_nb1 = (int64_t) dn->nb[1]; G.dn_nb2 = (int64_t) dn->nb[2];
        G.ids = (const int32_t *) ids->data; G.ids_nb0 = (int64_t) ids->nb[0]; G.ids_nb1 = (int64_t) ids->nb[1];
        G.rs = rs ? (const float *) rs->data : nullptr;
        G.map = map ? (const float *) map->data : nullptr;
        G.map_n = map ? (int) ggml_nelements(map) : 0;
        G.up_fmt = m5_fmt_of(up->type, nv);
        G.dn_fmt = m5_fmt_of(dn->type, nv);
        G.n_e = (int) up->ne[2];
    }
    P.x = (const float *) x->data;
    P.y = (float *) dst->data;
    P.K1 = (int) x->ne[0];
    P.T  = (int) x->ne[1];
    P.R  = (int) dst->ne[1];
    P.Q  = P.R * P.T;
    P.F  = (int) dst->src[3]->ne[1];
    P.nU = P.F / M5_UT;
    P.nD = P.K1 / M5_DT;
    P.limit     = ggml_get_op_params_f32(dst, 1);
    P.inv_limit = 1.0f / P.limit;

    ggml_cuda_pool_alloc<block_q8_1> hq(ctx.pool(), (size_t) P.Q * (P.F / QK8_1));
    ggml_cuda_pool_alloc<int>        ctr(ctx.pool(), (size_t) P.Q + 2);
    P.hq     = hq.get();
    P.ticket = ctr.get();
    P.done   = ctr.get() + 2;
    CUDA_CHECK(cudaMemsetAsync(ctr.get(), 0, ((size_t) P.Q + 2) * sizeof(int), stream));

    const int nsm        = ggml_cuda_info().devices[ctx.device].nsm;
    const int max_blocks = nsm * 5;
    const int nUI        = P.Q * P.nU;
    const int nDI        = P.Q * P.nD;
    int launches = 0;
    if (m5_split_mode()) {
        k_m5_moe_fused<<<std::min(nUI, max_blocks), M5_NTHR, 0, stream>>>(P, 1);
        CUDA_CHECK(cudaGetLastError());
        k_m5_moe_fused<<<std::min(nDI, max_blocks), M5_NTHR, 0, stream>>>(P, 2);
        CUDA_CHECK(cudaGetLastError());
        launches = 2;
    } else {
        k_m5_moe_fused<<<std::min(nUI + nDI, max_blocks), M5_NTHR, 0, stream>>>(P, 0);
        CUDA_CHECK(cudaGetLastError());
        launches = 1;
    }
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        g_m5_launches[ctx.device][GGML_M5_MOE_EXPERTS].fetch_add(launches, std::memory_order_relaxed);
    }
    m5_log_engaged("experts", dst);
}

static void m5_act_mode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t n = ggml_nelements(dst);
    const float limit = ggml_get_op_params_f32(dst, 1);
    const int64_t blocks = std::min<int64_t>((n + 255) / 256, (int64_t) 1 << 20);
    k_m5_act<<<(unsigned) blocks, 256, 0, ctx.stream()>>>((const float *) dst->src[0]->data, (float *) dst->data, n, limit, 1.0f / limit);
    CUDA_CHECK(cudaGetLastError());
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        g_m5_launches[ctx.device][GGML_M5_MOE_ACT].fetch_add(1, std::memory_order_relaxed);
    }
    m5_log_engaged("act", dst);
}

static void m5_reduce_mode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * y0 = dst->src[0];
    const ggml_tensor * y1 = dst->src[3];
    k_m5_reduce<<<(unsigned) y0->ne[2], 256, 0, ctx.stream()>>>(
        (const float *) y0->data, y1 ? (const float *) y1->data : nullptr, (const float *) dst->src[1]->data,
        dst->src[2] ? (const float *) dst->src[2]->data : nullptr, (float *) dst->data,
        (int) y0->ne[0], (int) y0->ne[1], ggml_get_op_params_f32(dst, 2));
    CUDA_CHECK(cudaGetLastError());
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        g_m5_launches[ctx.device][GGML_M5_MOE_REDUCE].fetch_add(1, std::memory_order_relaxed);
    }
    m5_log_engaged("reduce", dst);
}

void ggml_cuda_m5_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_m5_moe_supported(dst, ggml_cuda_info().devices[ctx.device].cc));
    switch (ggml_m5_moe_mode(dst)) {
        case GGML_M5_MOE_EXPERTS: m5_experts(ctx, dst);     break;
        case GGML_M5_MOE_ACT:     m5_act_mode(ctx, dst);    break;
        case GGML_M5_MOE_REDUCE:  m5_reduce_mode(ctx, dst); break;
        default: GGML_ABORT("M5_MOE: unknown mode");
    }
}

#endif // NVIDIA
