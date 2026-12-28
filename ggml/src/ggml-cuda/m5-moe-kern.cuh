#pragma once
// [M5-MOE] Device code of the fused Nano expert kernel, shared by m5-moe.cu and by tests/m5-moe-host-emu.cpp (which defines
// M5_MOE_HOST_EMU and shims for the CUDA names and the two stock vec_dot functions, and runs one OS thread per CUDA thread).
// Design and the schedule: m5-moe.cu. UNCOMPILED on a GPU.

#ifndef M5_MOE_HOST_EMU
#include "common.cuh"
#include "spin-guard.cuh"
#include "vecdotq.cuh"
#endif

static constexpr int M5_FMT_MXFP4 = 0;
static constexpr int M5_FMT_NVFP4 = 1;

static constexpr int M5_NTHR    = 128;   // 4 warps
static constexpr int M5_NW      = M5_NTHR / 32;
static constexpr int M5_UT      = 64;    // up rows per item (4 warps x 16 rows) = two Q8_1 blocks of h
static constexpr int M5_DT      = 16;    // down rows per item (4 warps x 4 rows)
static constexpr int M5_FC      = 4;     // followers per pass (any number of followers is served, FC at a time)
static constexpr int M5_MAX_ROUTES = 1024; // R * T the kernel takes (scratch: one Q8_1 h vector per route)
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

// block shared memory (the kernel declares one of these __shared__; the host emulation one per emulated block)
struct m5_smem {
    int item, status, code, n, cur;
    int list[M5_FC];
    alignas(16) unsigned char raw[M5_SMEM_BYTES];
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

// ------------------------------------------------------------------------------------------------ device helpers
// Cross-block protocol: every writer thread fences, the block barriers, thread 0 adds with RELEASE semantics at device scope;
// the waiter polls with an ACQUIRE load at device scope (both PTX, sm_70+; the host emulation uses the compiler atomics).
// Below sm_70 nothing here runs (supports() requires Ampere); the fallbacks only keep the translation unit compiling.
static __device__ __forceinline__ void m5_signal(int * p) {
#if defined(M5_MOE_HOST_EMU)
    __atomic_fetch_add(p, 1, __ATOMIC_RELEASE);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int old;
    asm volatile("atom.add.release.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
    (void) old;
#else
    atomicAdd(p, 1);
#endif
}

static __device__ __forceinline__ int m5_ld_acquire(const int * p) {
#if defined(M5_MOE_HOST_EMU)
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int v;
    asm volatile("ld.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return *(volatile const int *) p;
#endif
}

static __device__ __forceinline__ void m5_pause() {
#if defined(M5_MOE_HOST_EMU)
    std::this_thread::yield();
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(40);
#endif
}

static __device__ __forceinline__ void m5_wait_ge(const int * p, const int target) {
    if (m5_ld_acquire(p) >= target) {
        return;
    }
#if !defined(M5_MOE_HOST_EMU)
    const uint32_t t0 = ggml_cuda_spin_start();
#endif
    do {
        m5_pause();
#if !defined(M5_MOE_HOST_EMU)
        ggml_cuda_spin_check(t0);
#endif
    } while (m5_ld_acquire(p) < target);
}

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

// Warp 0: status of route q: -1 = no expert (zero row), 0 = follower (an earlier route has the same (group, expert): no
// work), 1 = leader. Ends with __syncthreads.
static __device__ __forceinline__ void m5_status(const m5_params & P, const int q, m5_smem & S) {
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        const int me   = m5_route_code(P, q);
        bool earlier = false;
        if (me >= 0) {
            for (int base = 0; base < q && !earlier; base += 32) {
                const int q2 = base + lane;
                earlier = __ballot_sync(0xffffffffu, q2 < q && m5_route_code(P, q2) == me) != 0u;
            }
        }
        if (lane == 0) {
            S.status = me < 0 ? -1 : (earlier ? 0 : 1);
            S.code   = me;
        }
    }
    __syncthreads();
}

// Warp 0: the next (up to FC) routes q2 >= cursor with the same (group, expert) as `code`, ascending, into S.list; S.n of them,
// S.cur = where the next call starts. Any number of followers is served, FC per call. Ends with __syncthreads.
static __device__ __forceinline__ void m5_gather(const m5_params & P, const int code, const int cursor, m5_smem & S) {
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        int n = 0;
        int cur = P.Q;
        for (int base = cursor & ~31; base < P.Q && n < M5_FC; base += 32) {
            const int q2 = base + lane;
            unsigned m = __ballot_sync(0xffffffffu, q2 >= cursor && q2 < P.Q && m5_route_code(P, q2) == code);
            while (m != 0u && n < M5_FC) {
                const int b = __ffs((int) m) - 1;
                if (lane == 0) {
                    S.list[n] = base + b;
                }
                ++n;
                cur = base + b + 1;
                m &= m - 1u;
            }
        }
        if (n < M5_FC) {
            cur = P.Q;                                             // exhausted
        }
        if (lane == 0) {
            S.n   = n;
            S.cur = cur;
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
static __device__ void m5_up_item(const m5_params & P, const m5_grp & G, const int e, const int tile, m5_smem & S, const int q_lead) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    block_q8_1 * xq = (block_q8_1 *) S.raw;                       // [FC][NBX_MAX]
    float      * hf = (float *) (S.raw + M5_XQ_BYTES);            // [FC][UT]
    const int nbx = P.K1 / QK8_1;
    const int nblk = P.K1 / m5_fmt<UF>::QK;
    const char * up_e = G.up + (int64_t) e * G.up_nb2;
    const int code = S.code;

    int cursor = q_lead;
    for (;;) {
        m5_gather(P, code, cursor, S);                            // next FC routes of this expert
        const int nc = S.n;
        if (nc == 0) {
            break;
        }
        cursor = S.cur;

        for (int b = warp; b < nc * nbx; b += M5_NW) {
            const int j   = b / nbx;
            const int blk = b - j * nbx;
            const int tok = S.list[j] / P.R;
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
                        const float s_up = G.rs ? G.rs[S.list[j]] : 1.0f;      // rs [R, T, 2]: index c * Q + q
                        hf[j * M5_UT + lr] = m5_act(acc[j] * s_up, P.limit, P.inv_limit);
                    }
                }
            }
        }
        __syncthreads();

        for (int idx = warp; idx < nc * 2; idx += M5_NW) {
            const int j = idx >> 1;
            const int b = idx & 1;
            const int fq = S.list[j];
            m5_quant32(hf[j * M5_UT + b * QK8_1 + lane], P.hq + (size_t) fq * (P.F / QK8_1) + tile * 2 + b, lane);
        }
        __syncthreads();                                           // xq / hf / S.list are reused by the next pass
    }
    __threadfence();                                               // every writer: its h blocks before the barrier
    __syncthreads();
    if (tid == 0) {
        m5_signal(&P.done[q_lead]);                                // release, device scope
    }
}

template <int DF>
static __device__ void m5_down_item(const m5_params & P, const m5_grp & G, const int e, const int tile, m5_smem & S,
        const int q_lead, const bool wait) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (wait) {
        if (tid == 0) {
            m5_wait_ge(&P.done[q_lead], P.nU);                     // acquire, device scope
        }
        __syncthreads();
        __threadfence();
    }
    block_q8_1 * hq = (block_q8_1 *) S.raw;                        // [FC][NBH_MAX]
    const int nbh  = P.F / QK8_1;
    const int nblk = P.F / m5_fmt<DF>::QK;
    const char * dn_e = G.dn + (int64_t) e * G.dn_nb2;
    const int code = S.code;

    int cursor = q_lead;
    for (;;) {
        m5_gather(P, code, cursor, S);
        const int nc = S.n;
        if (nc == 0) {
            break;
        }
        cursor = S.cur;
        for (int j = 0; j < nc; ++j) {
            const int * src = (const int *) (P.hq + (size_t) S.list[j] * nbh);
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
                if (j < nc) {
                    acc[j] = m5_warp_sum(acc[j]);
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < M5_FC; ++j) {
                    if (j < nc) {
                        const int fq = S.list[j];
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
//
// DEADLOCK FREEDOM (any grid size, any number of resident blocks): a block gets an item only through atomicAdd on the ticket
// counter and executes it at once. Ticket values are unique and increasing, up items have the lowest numbers, so when a block
// holds a down item every up item has already been taken by some block that is RUNNING (not merely launched: it holds a
// ticket). Up items wait for nothing, so every one of them finishes whatever the other blocks do; a down item therefore
// always sees its counter complete. Blocks that are not resident hold no ticket and nobody waits for them.
static __device__ void m5_block_body(const m5_params & P, const int phase, m5_smem & S) {
    const int nUI   = P.Q * P.nU;
    const int total = nUI + P.Q * P.nD;
    const int end   = phase == 1 ? nUI : total;
    int * const ticket = P.ticket + (phase == 2 ? 1 : 0);

    for (;;) {
        if (threadIdx.x == 0) {
            S.item = atomicAdd(ticket, 1) + (phase == 2 ? nUI : 0);
        }
        __syncthreads();
        const int item = S.item;
        __syncthreads();                                           // S.item is rewritten next round
        if (item >= end) {
            break;
        }
        const bool is_up = item < nUI;
        const int  j     = is_up ? item : item - nUI;
        const int  nt    = is_up ? P.nU : P.nD;
        const int  q     = j / nt;
        const int  tile  = j - q * nt;

        m5_status(P, q, S);                                        // ends with __syncthreads
        const int status = S.status;
        const int code   = S.code;

        if (status == 1) {
            const m5_grp & G = P.g[code >> 28];
            const int e = code & 0x0fffffff;
            if (is_up) {
                if (G.up_fmt == M5_FMT_MXFP4) { m5_up_item<M5_FMT_MXFP4>(P, G, e, tile, S, q); }
                else                          { m5_up_item<M5_FMT_NVFP4>(P, G, e, tile, S, q); }
            } else {
                if (G.dn_fmt == M5_FMT_MXFP4) { m5_down_item<M5_FMT_MXFP4>(P, G, e, tile, S, q, phase == 0); }
                else                          { m5_down_item<M5_FMT_NVFP4>(P, G, e, tile, S, q, phase == 0); }
            }
        } else if (status == -1 && !is_up) {
            if (threadIdx.x < M5_DT) {
                P.y[(size_t) q * P.K1 + tile * M5_DT + threadIdx.x] = 0.0f;   // a route no group owns: a zero row
            }
        }
        __syncthreads();                                           // S is rewritten next round
    }
}
