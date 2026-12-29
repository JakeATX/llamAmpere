// Clean-room Ampere (sm_86) variable-tile {128, 64, 32} grouped MoE prefill kernels:
//   Pillar A (AIT3_U / AIT4_U):
//     - Fused separate gate + up + SwiGLU (+ L2-warm 2-CTA H256 int8 epilogue) for F % 256 == 0 (F=512)
//     - Variable-tile {128, 64, 32} grouped down_exps reusing cached routing + pre-quantized H256 int8
//   Pillar B (IQ4_XS / Q4_K):
//     - Compact block-32 Q8_1 quantization (1x per layer)
//     - Fused separate IQ4_XS gate + up + SwiGLU -> block-32 Q8_1 epilogue (0.0000 KLD drift)
//     - Variable-tile {128, 64, 32} grouped Q4_K down_exps reading pre-quantized Q8_1 + cached routing
// Kill switch: GGML_CUDA_MOE_PREFILL_VAR=0 (default ON).
// Sub-knobs:   GGML_CUDA_MOE_PREFILL_VAR_AI4=0, GGML_CUDA_MOE_PREFILL_VAR_MMQ=0.

#include "moe-prefill-var.cuh"
#include "amp-ids.cuh"
#include "amp-mx.cuh"
#include "quantize.cuh"
#include "ai4-kern.cuh"
#include "ai4-mm.cuh"
#include "prefill-glue.cuh"
#include "ggml-impl.h"
#include "unary.cuh"
#include "wstable.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

static bool mpv_env_is_off(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    char lo[8] = {};
    for (size_t i = 0; e[i] != '\0' && i + 1 < sizeof(lo); ++i) {
        const char c = e[i];
        lo[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
    }
    if (std::strcmp(lo, "off") == 0 || std::strcmp(lo, "false") == 0 || std::strcmp(lo, "no") == 0) {
        return true;
    }
    char * end = nullptr;
    const long v = std::strtol(e, &end, 10);
    return end != e && *end == '\0' && v == 0;
}

static bool mpv_ai4_enabled() {
    static const bool on = [] {
        if (!ggml_cuda_moe_prefill_var_enabled()) {
            return false;
        }
        return !mpv_env_is_off(std::getenv("GGML_CUDA_MOE_PREFILL_VAR_AI4"));
    }();
    return on;
}

static bool mpv_mmq_enabled() {
    static const bool on = [] {
        if (!ggml_cuda_moe_prefill_var_enabled()) {
            return false;
        }
        return !mpv_env_is_off(std::getenv("GGML_CUDA_MOE_PREFILL_VAR_MMQ"));
    }();
    return on;
}

} // namespace

bool ggml_cuda_moe_prefill_var_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_MOE_PREFILL_VAR");
        if (e == nullptr || e[0] == '\0') {
            return true; // default ON
        }
        return !mpv_env_is_off(e);
    }();
    return on;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

void ggml_cuda_moe_prefill_var_free(ggml_backend_cuda_context *) {
}

int ggml_cuda_try_fuse_moe_prefill_var_gu(
        ggml_backend_cuda_context *, const ggml_cgraph *, int, moe_prefill_var_is_local_fn) {
    return 0;
}

bool ggml_cuda_try_moe_prefill_var_id(
        ggml_backend_cuda_context &, const ggml_tensor *, moe_prefill_var_is_local_fn) {
    return false;
}

#else // NVIDIA CUDA

namespace moe_pf_var {

using rq4::cp_async16;
using rq4::cp_async4;
using rq4::cp_async_commit;
using rq4::cp_async_wait;
using rq4::mma_s8;
using rq4::magic_i2f;

static constexpr int MAX_EXPERTS = 1024;

struct var_idmap {
    const int * hdr;       // [0]=n_active, [1]=n_t128, [2]=n_t64, [3]=n_t32, [4]=n_skipped
    const int * exps;      // [n_expert]
    const int * off;       // [n_expert + 1]
    const int * rows;      // [n_pairs]
    const int * cols;      // [n_pairs]
    const int * tiles128;  // [2 * max_t128] -> (active_idx, pair_off_in_expert)
    const int * tiles64;   // [2 * max_t64]
    const int * tiles32;   // [2 * max_t32]
    int         max_t128;
    int         max_t64;
    int         max_t32;
    int64_t     nb02;
    int64_t     nb02_up;
};

static inline int var_max_t128(int64_t n_pairs) {
    return (int) (n_pairs / 65) + 1;
}
static inline int var_max_t64(int n_expert, int64_t n_pairs) {
    return (int) std::min<int64_t>(n_expert, n_pairs / 33) + 1;
}
static inline int var_max_t32(int n_expert, int64_t n_pairs) {
    return (int) std::min<int64_t>(n_expert, n_pairs) + 1;
}
static inline int64_t var_routing_ints(int n_expert, int64_t n_pairs, int mt128, int mt64, int mt32) {
    return 5 + n_expert + (n_expert + 1) + 2 * n_pairs + 2 * (int64_t) (mt128 + mt64 + mt32);
}

static __device__ __forceinline__ float4 ld_cg_f4(const float * p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

// Per-context persistent buffers (routing cache, 2-CTA H256 arrival counters, Q8_1 down cache).
// Persistent cudaMalloc per context avoids any ggml_cuda_pool aliasing across fused nodes.
struct ctx_state {
    int            device      = -1;
    // Cached variable-tile routing buffer (one-shot handoff from gate+up -> down within same layer)
    int               * d_route          = nullptr;
    size_t              route_cap        = 0;
    uint64_t            route_epoch      = 0;
    cudaStream_t        route_stream     = nullptr;
    const ggml_tensor * route_ids_tensor = nullptr;
    const void        * route_ids_data   = nullptr;
    int64_t             route_nb0        = 0;
    int64_t             route_nb1        = 0;
    int                 route_n_tok      = 0;
    int                 route_n_used     = 0;
    int                 route_n_exp      = 0;
    var_idmap           route_idm{};
    bool                route_valid      = false;

    // 2-CTA H256 arrival counter buffer (always returns to 0 after every launch)
    unsigned int * d_arrive    = nullptr;
    size_t         arrive_cap  = 0;

    // Cached block-32 Q8_1 activation produced by fused IQ4_XS gate+up+SwiGLU for Q4_K down_exps
    int8_t            * d_q8_xq       = nullptr;
    float2            * d_q8_xds      = nullptr;
    size_t              q8_xq_cap     = 0;
    size_t              q8_xds_cap    = 0;
    uint64_t            q8_epoch      = 0;
    cudaStream_t        q8_stream     = nullptr;
    const ggml_tensor * q8_src_tensor = nullptr;
    const void        * q8_src_ptr    = nullptr;
    int                 q8_rows       = 0;
    int                 q8_K          = 0;
    bool                q8_valid      = false;

    // Retired device pointers freed only on context reset/teardown (CUDA graph replay safe).
    std::vector<void *> retired;
};

static std::mutex g_state_mu;
static std::unordered_map<const ggml_backend_cuda_context *, ctx_state> g_states;

static void free_state_bufs(ctx_state & st) {
    if (st.device >= 0) {
        ggml_cuda_set_device(st.device);
    }
    if (st.d_route)  { cudaFree(st.d_route);  st.d_route  = nullptr; st.route_cap  = 0; }
    if (st.d_arrive) { cudaFree(st.d_arrive); st.d_arrive = nullptr; st.arrive_cap = 0; }
    if (st.d_q8_xq)  { cudaFree(st.d_q8_xq);  st.d_q8_xq  = nullptr; st.q8_xq_cap  = 0; }
    if (st.d_q8_xds) { cudaFree(st.d_q8_xds); st.d_q8_xds = nullptr; st.q8_xds_cap = 0; }
    for (void * p : st.retired) {
        if (p != nullptr) {
            cudaFree(p);
        }
    }
    st.retired.clear();
    st.route_valid = false;
    st.q8_valid    = false;
}

static ctx_state & get_state_locked(const ggml_backend_cuda_context & ctx) {
    auto & st = g_states[&ctx];
    if (st.device != ctx.device) {
        free_state_bufs(st);
        st.device = ctx.device;
    }
    return st;
}

template <typename T>
static bool ensure_buf(
        int device, std::vector<void *> & retired,
        T * & ptr, size_t & cap, size_t need, bool zero_init, cudaStream_t stream) {
    if (need <= cap && ptr != nullptr) {
        return true;
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }
    ggml_cuda_set_device(device);
    T * new_ptr = nullptr;
    if (cudaMalloc((void **) &new_ptr, need * sizeof(T)) != cudaSuccess || new_ptr == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    if (zero_init) {
        if (cudaMemsetAsync(new_ptr, 0, need * sizeof(T), stream) != cudaSuccess) {
            cudaFree(new_ptr);
            (void) cudaGetLastError();
            return false;
        }
    }
    if (ptr != nullptr) {
        retired.push_back((void *) ptr);
    }
    ptr = new_ptr;
    cap = need;
    return true;
}

static bool ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t pa = (uintptr_t) a->data;
    const uintptr_t pb = (uintptr_t) b->data;
    return pa < pb + ggml_nbytes(b) && pb < pa + ggml_nbytes(a);
}

// =================================================================================================
// 1. Variable-Tile {128, 64, 32} Routing Helper (single CTA, 512 threads, n_expert <= 1024)
// =================================================================================================

static __device__ __forceinline__ int mpv_reserve(int * cnt, const int e) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned peers = __match_any_sync(__activemask(), e);
    const int lane   = threadIdx.x & 31;
    const int leader = __ffs(peers) - 1;
    int base = 0;
    if (lane == leader) {
        base = atomicAdd(cnt + e, __popc(peers));
    }
    base = __shfl_sync(peers, base, leader);
    return base + __popc(peers & ((1u << lane) - 1));
#else
    return atomicAdd(cnt + e, 1);
#endif
}

static __global__ void __launch_bounds__(512) k_moe_var_ids_helper(
        const char * __restrict__ ids,
        const int64_t             ids_nb0,
        const int64_t             ids_nb1,
        const int                 n_used,
        const int                 n_tok,
        const int                 ne11,
        const int                 n_expert,
        const int                 max_t128,
        const int                 max_t64,
        const int                 max_t32,
        int * __restrict__        out) {
    constexpr int THREADS = 512;
    constexpr int WARPS   = THREADS / 32; // 16
    __shared__ int cnt[MAX_EXPERTS];
    __shared__ int wsum[5][WARPS]; // 0=pairs, 1=active, 2=t128, 3=t64, 4=t32

    const int     tid     = threadIdx.x;
    const int     lane    = tid & 31;
    const int     warp    = tid >> 5;
    const int64_t n_pairs = (int64_t) n_used * n_tok;

    int * hdr      = out;
    int * exps     = hdr + 5;
    int * off      = exps + n_expert;
    int * rows     = off + n_expert + 1;
    int * cols     = rows + n_pairs;
    int * tiles128 = cols + n_pairs;
    int * tiles64  = tiles128 + 2 * max_t128;
    int * tiles32  = tiles64  + 2 * max_t64;

    for (int e = tid; e < n_expert; e += THREADS) {
        cnt[e] = 0;
    }
    __syncthreads();

    for (int64_t p = tid; p < n_pairs; p += THREADS) {
        const int u = (int) (p % n_used);
        const int t = (int) (p / n_used);
        const int e = *(const int *) (ids + (int64_t) u * ids_nb0 + (int64_t) t * ids_nb1);
        if (e >= 0 && e < n_expert) {
            mpv_reserve(cnt, e);
        }
    }
    __syncthreads();

    // 2 experts per thread (covers up to 1024 experts)
    int c[2], a[2], t128[2], t64[2], t32[2];
    int sc = 0, sa = 0, s128 = 0, s64 = 0, s32 = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = tid * 2 + i;
        c[i] = (e < n_expert) ? cnt[e] : 0;
        a[i] = c[i] > 0 ? 1 : 0;
        const int q128 = c[i] >> 7;
        const int rem  = c[i] & 127;
        t128[i] = q128 + (rem > 64 ? 1 : 0);
        t64[i]  = (rem > 32 && rem <= 64) ? 1 : 0;
        t32[i]  = (rem > 0  && rem <= 32) ? 1 : 0;
        sc   += c[i];
        sa   += a[i];
        s128 += t128[i];
        s64  += t64[i];
        s32  += t32[i];
    }

    int ic = sc, ia = sa, i128 = s128, i64 = s64, i32 = s32;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const int oc   = __shfl_up_sync(0xffffffffu, ic,   m);
        const int oa   = __shfl_up_sync(0xffffffffu, ia,   m);
        const int o128 = __shfl_up_sync(0xffffffffu, i128, m);
        const int o64  = __shfl_up_sync(0xffffffffu, i64,  m);
        const int o32  = __shfl_up_sync(0xffffffffu, i32,  m);
        if (lane >= m) { ic += oc; ia += oa; i128 += o128; i64 += o64; i32 += o32; }
    }
    if (lane == 31) {
        wsum[0][warp] = ic;
        wsum[1][warp] = ia;
        wsum[2][warp] = i128;
        wsum[3][warp] = i64;
        wsum[4][warp] = i32;
    }
    __syncthreads();
    if (warp == 0) {
        int vc   = lane < WARPS ? wsum[0][lane] : 0;
        int va   = lane < WARPS ? wsum[1][lane] : 0;
        int v128 = lane < WARPS ? wsum[2][lane] : 0;
        int v64  = lane < WARPS ? wsum[3][lane] : 0;
        int v32  = lane < WARPS ? wsum[4][lane] : 0;
#pragma unroll
        for (int m = 1; m < 16; m <<= 1) {
            const int oc   = __shfl_up_sync(0xffffffffu, vc,   m);
            const int oa   = __shfl_up_sync(0xffffffffu, va,   m);
            const int o128 = __shfl_up_sync(0xffffffffu, v128, m);
            const int o64  = __shfl_up_sync(0xffffffffu, v64,  m);
            const int o32  = __shfl_up_sync(0xffffffffu, v32,  m);
            if (lane >= m) { vc += oc; va += oa; v128 += o128; v64 += o64; v32 += o32; }
        }
        if (lane < WARPS) {
            wsum[0][lane] = vc;
            wsum[1][lane] = va;
            wsum[2][lane] = v128;
            wsum[3][lane] = v64;
            wsum[4][lane] = v32;
        }
    }
    __syncthreads();

    int bc   = (ic   - sc)   + (warp > 0 ? wsum[0][warp - 1] : 0);
    int ba   = (ia   - sa)   + (warp > 0 ? wsum[1][warp - 1] : 0);
    int b128 = (i128 - s128) + (warp > 0 ? wsum[2][warp - 1] : 0);
    int b64  = (i64  - s64)  + (warp > 0 ? wsum[3][warp - 1] : 0);
    int b32  = (i32  - s32)  + (warp > 0 ? wsum[4][warp - 1] : 0);
    const int tot_c   = wsum[0][WARPS - 1];
    const int tot_a   = wsum[1][WARPS - 1];
    const int tot_128 = wsum[2][WARPS - 1];
    const int tot_64  = wsum[3][WARPS - 1];
    const int tot_32  = wsum[4][WARPS - 1];
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = tid * 2 + i;
        if (e < n_expert) {
            cnt[e] = bc; // scatter cursor
        }
        if (a[i]) {
            exps[ba] = e;
            off[ba]  = bc;
            for (int j = 0; j < t128[i] && b128 + j < max_t128; ++j) {
                tiles128[2 * (b128 + j) + 0] = ba;
                tiles128[2 * (b128 + j) + 1] = j * 128;
            }
            if (t64[i] && b64 < max_t64) {
                tiles64[2 * b64 + 0] = ba;
                tiles64[2 * b64 + 1] = t128[i] * 128;
            }
            if (t32[i] && b32 < max_t32) {
                tiles32[2 * b32 + 0] = ba;
                tiles32[2 * b32 + 1] = t128[i] * 128;
            }
        }
        bc   += c[i];
        ba   += a[i];
        b128 += t128[i];
        b64  += t64[i];
        b32  += t32[i];
    }
    if (tid == 0) {
        hdr[0] = tot_a;
        hdr[1] = min(tot_128, max_t128);
        hdr[2] = min(tot_64,  max_t64);
        hdr[3] = min(tot_32,  max_t32);
        hdr[4] = (int) (n_pairs - tot_c);
        off[tot_a] = tot_c;
    }
    __syncthreads();

    for (int64_t p = tid; p < n_pairs; p += THREADS) {
        const int u = (int) (p % n_used);
        const int t = (int) (p / n_used);
        const int e = *(const int *) (ids + (int64_t) u * ids_nb0 + (int64_t) t * ids_nb1);
        if (e >= 0 && e < n_expert) {
            const int k = mpv_reserve(cnt, e);
            rows[k] = t * ne11 + (u % ne11);
            cols[k] = t * n_used + u;
        }
    }
}

static __global__ void __launch_bounds__(256) k_moe_var_zero_skipped_f32(
        const int  * __restrict__ hdr,
        const char * __restrict__ ids, int64_t nb0, int64_t nb1,
        int n_used, int n_tok, int n_expert, int M,
        float * __restrict__ Y, int8_t * __restrict__ xq_out, float * __restrict__ xs_out, int xsh_out,
        float2 * __restrict__ xds_out) {
    if (hdr[4] == 0) {
        return;
    }
    const int n_sc = (xs_out != nullptr) ? (M >> (7 + xsh_out)) : 0;
    const int n_sb = (xds_out != nullptr) ? (M >> 5) : 0;
    for (int t = (int) blockIdx.x; t < n_tok; t += (int) gridDim.x) {
        for (int u = 0; u < n_used; ++u) {
            const int e = *(const int *) (ids + (int64_t) u * nb0 + (int64_t) t * nb1);
            if (e >= 0 && e < n_expert) {
                continue;
            }
            const int64_t pair = (int64_t) t * n_used + u;
            float * y = Y + pair * M;
            for (int i = (int) threadIdx.x; i < M; i += (int) blockDim.x) {
                y[i] = 0.0f;
            }
            if (xq_out != nullptr) {
                int8_t * q = xq_out + pair * M;
                for (int i = (int) threadIdx.x; i < M; i += (int) blockDim.x) {
                    q[i] = 0;
                }
            }
            if (xs_out != nullptr) {
                float * s = xs_out + pair * n_sc;
                for (int i = (int) threadIdx.x; i < n_sc; i += (int) blockDim.x) {
                    s[i] = 0.0f;
                }
            }
            if (xds_out != nullptr) {
                float2 * ds = xds_out + pair * n_sb;
                for (int i = (int) threadIdx.x; i < n_sb; i += (int) blockDim.x) {
                    ds[i] = make_float2(0.0f, 0.0f);
                }
            }
        }
    }
}

static bool build_or_reuse_route(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * ids,
        int                         n_used,
        int                         n_tok,
        int                         ne11,
        int                         n_expert,
        int64_t                     nb02,
        int64_t                     nb02_up,
        var_idmap                 & out_idm,
        bool                      & hit_cache) {
    hit_cache = false;
    const int64_t n_pairs = (int64_t) n_used * n_tok;
    const int mt128 = var_max_t128(n_pairs);
    const int mt64  = var_max_t64(n_expert, n_pairs);
    const int mt32  = var_max_t32(n_expert, n_pairs);
    if (mt128 > 65535 || mt64 > 65535 || mt32 > 65535) {
        return false;
    }

    std::lock_guard<std::mutex> lock(g_state_mu);
    ctx_state & st = get_state_locked(ctx);

    // Only reuse cached route for downstream down_exps (ne11 == n_used) matching the exact ids tensor pointer.
    // Every gate+up (ne11 == 1) starts a new MoE layer and always rebuilds the route from fresh ids->data.
    if (ne11 == n_used &&
        st.route_valid &&
        st.route_epoch      == ctx.graph_epoch &&
        st.route_stream     == ctx.stream() &&
        st.route_ids_tensor == ids &&
        st.route_ids_data   == ids->data &&
        st.route_nb0        == (int64_t) ids->nb[0] &&
        st.route_nb1        == (int64_t) ids->nb[1] &&
        st.route_n_tok      == n_tok &&
        st.route_n_used     == n_used &&
        st.route_n_exp      == n_expert) {
        out_idm         = st.route_idm;
        out_idm.nb02    = nb02;
        out_idm.nb02_up = nb02_up;
        // Down projection reads [F, n_used, n_tok]: row == t * n_used + u == cols!
        out_idm.rows    = st.route_idm.cols;
        st.route_valid  = false; // one-shot consume
        hit_cache       = true;
        return true;
    }

    const int64_t need = var_routing_ints(n_expert, n_pairs, mt128, mt64, mt32);
    if (!ensure_buf(ctx.device, st.retired, st.d_route, st.route_cap, (size_t) (need + ggml_cuda_amp_ids_scratch(n_expert)), false, ctx.stream())) {
        st.route_valid = false;
        return false;
    }

    if (!ggml_cuda_amp_ids(ctx, { (const char *) ids->data, (int64_t) ids->nb[0], (int64_t) ids->nb[1], n_used, n_tok, ne11, n_expert, { mt128, mt64, mt32 },
            st.d_route, st.d_route + need })) {
        k_moe_var_ids_helper<<<1, 512, 0, ctx.stream()>>>(
            (const char *) ids->data, ids->nb[0], ids->nb[1],
            n_used, n_tok, ne11, n_expert, mt128, mt64, mt32, st.d_route);
        CUDA_CHECK(cudaGetLastError());
    }

    int * base = st.d_route;
    var_idmap m{};
    m.hdr      = base;
    m.exps     = base + 5;
    m.off      = m.exps + n_expert;
    m.rows     = m.off + n_expert + 1;
    m.cols     = m.rows + n_pairs;
    m.tiles128 = m.cols + n_pairs;
    m.tiles64  = m.tiles128 + 2 * mt128;
    m.tiles32  = m.tiles64  + 2 * mt64;
    m.max_t128 = mt128;
    m.max_t64  = mt64;
    m.max_t32  = mt32;
    m.nb02     = nb02;
    m.nb02_up  = nb02_up;

    // Cache when built with ne11 == 1 (gate+up); down (ne11 == n_used) consumes one-shot above.
    if (ne11 == 1) {
        st.route_epoch      = ctx.graph_epoch;
        st.route_stream     = ctx.stream();
        st.route_ids_tensor = ids;
        st.route_ids_data   = ids->data;
        st.route_nb0        = ids->nb[0];
        st.route_nb1        = ids->nb[1];
        st.route_n_tok      = n_tok;
        st.route_n_used     = n_used;
        st.route_n_exp      = n_expert;
        st.route_idm        = m;
        st.route_valid      = true;
    } else {
        st.route_valid      = false;
    }
    out_idm = m;
    return true;
}

// =================================================================================================
// 2. Pillar A: AIT3_U / AIT4_U Variable-Tile {128, 64, 32} Fused Gate+Up+SwiGLU (+ H256 Epilogue)
// =================================================================================================

template <int BN, int LAY>
static constexpr __host__ __device__ int ai4_gu_stage_bytes() {
    return 2 * ai4k::GEMM_SLABS * (ai4k::ch_bytes<LAY>() + ai4k::GSC_BYTES) + BN * ai4k::X_STRIDE + BN * 4;
}

template <int BN, int STAGES, int LAY, int XSH_IN, int BUCKET, bool FUSE_H256>
static __global__ void __launch_bounds__(256, (BN == 32 && LAY != ai4k::LAY_AIT5_U) ? 2 : 1) k_ai4_var_gate_up_swiglu(
        const uint8_t * __restrict__ W_gate,
        const uint8_t * __restrict__ W_up,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y_glu,
        int8_t        * __restrict__ xq_out,
        float         * __restrict__ xs_out,
        unsigned int  * __restrict__ arrive,
        const int                    F,
        const int                    K,
        const int                    tile_id_base,
        const var_idmap              idm) {
    static_assert(LAY == ai4k::LAY_AIT5_U || LAY == ai4k::LAY_AIT3_U || LAY == ai4k::LAY_AIT4_U ||
                  LAY == ai4k::LAY_AIT2_U2_512 || LAY == ai4k::LAY_AIT3_U2_512 || LAY == ai4k::LAY_AIT4_U2_512,
                  "AIT3/4/5_U or AIT2/3/4_U2_512");
    static_assert(BN == 128 || BN == 64 || BN == 32, "BN in {128, 64, 32}");
    static_assert(BUCKET >= 1 && BUCKET <= 3, "BUCKET 1=128, 2=64, 3=32");

    constexpr int SLABS       = ai4k::GEMM_SLABS; // 8 slabs = 128 rows per CTA
    constexpr int THREADS     = 256;
    constexpr int NTI         = BN / 8;           // 16, 8, or 4
    constexpr int CHB         = ai4k::ch_bytes<LAY>();
    constexpr int CHP         = CHB / 16;         // 48 (AIT3_U) or 64 (AIT4_U)
    constexpr int GSC         = ai4k::GSC_BYTES;
    constexpr int XS          = ai4k::X_STRIDE;
    constexpr int WSB         = 2 * SLABS * (CHB + GSC);
    constexpr int SB          = ai4_gu_stage_bytes<BN, LAY>();
    constexpr int EPI_COLS    = BN < 64 ? BN : 64;
    constexpr int SGLU_STRIDE = 132;

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int srow[BN];
    __shared__ int scol[BN];
    __shared__ int s_go;

    if ((int) blockIdx.y >= idm.hdr[BUCKET]) {
        return;
    }

    const int * tile_arr = (BUCKET == 1) ? idm.tiles128 : ((BUCKET == 2) ? idm.tiles64 : idm.tiles32);
    const int   a        = tile_arr[2 * blockIdx.y + 0];
    const int   nt_tile  = tile_arr[2 * blockIdx.y + 1];
    const int   o        = idm.off[a];
    const int   exp_id   = idm.exps[a];
    const int   N        = min(BN, idm.off[a + 1] - o - nt_tile);

    W_gate += (int64_t) exp_id * idm.nb02;
    W_up   += (int64_t) exp_id * idm.nb02_up;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int mw   = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int     blk    = (int) blockIdx.x;
    const int     slab0  = blk * SLABS;
    const int     nk     = K / RQ4_CHUNK;
    const int     XSN    = K >> (7 + XSH_IN);
    const int64_t sbytes = ai4k::slab_bytes_l<LAY>(K);

    for (int i = tid; i < BN; i += THREADS) {
        srow[i] = i < N ? idm.rows[o + nt_tile + i] : 0;
        scol[i] = i < N ? idm.cols[o + nt_tile + i] : 0;
    }
    __syncthreads();

    auto load_stage = [&](int kc) {
        uint8_t * st = smem + (kc % STAGES) * SB;
        const int64_t coff = ai4k::chunk_off<LAY>(kc);
        const int64_t soff = ai4k::sc_off<LAY>(kc);

        for (int i = tid; i < 2 * SLABS * CHP; i += THREADS) {
            const int s = i / CHP;
            const int p = i % CHP;
            const uint8_t * base_w = (s < SLABS) ? W_gate : W_up;
            const int slab = slab0 + (s < SLABS ? s : (s - SLABS));
            cp_async16(st + s * CHB + p * 16, base_w + (int64_t) slab * sbytes + coff + p * 16, true);
        }
        if (tid < 2 * SLABS * 2) {
            const int s = tid >> 1;
            const int p = tid & 1;
            const uint8_t * base_w = (s < SLABS) ? W_gate : W_up;
            const int slab = slab0 + (s < SLABS ? s : (s - SLABS));
            cp_async16(st + 2 * SLABS * CHB + s * GSC + p * 16,
                       base_w + (int64_t) slab * sbytes + soff + p * 16, true);
        }

        uint8_t * sx  = st + WSB;
        float   * sxd = (float *) (sx + BN * XS);
        for (int i = tid; i < BN * 8; i += THREADS) {
            const int  c  = i >> 3;
            const int  p  = i & 7;
            const bool ok = c < N;
            const int8_t * src = Xq + (ok ? (int64_t) srow[c] : 0) * K + (int64_t) kc * RQ4_CHUNK + p * 16;
            cp_async16(sx + c * XS + p * 16, src, ok);
        }
        for (int i = tid; i < BN; i += THREADS) {
            const bool ok = i < N;
            cp_async4(sxd + i, Xs + (ok ? (int64_t) srow[i] : 0) * XSN + (kc >> XSH_IN), ok);
        }
    };

    const ai4k::k5win k5a = ai4k::lay_win<LAY>(g, t & 1);
    const ai4k::k5win k5b = ai4k::lay_win<LAY>(g + 8, t & 1);

    float acc_g[NTI][4];
    float acc_u[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc_g[nt][i] = 0.0f;
            acc_u[nt][i] = 0.0f;
        }
    }

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) {
            load_stage(s);
        }
        cp_async_commit();
    }

    for (int kc = 0; kc < nk; ++kc) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kc + STAGES - 1 < nk) {
            load_stage(kc + STAGES - 1);
        }
        cp_async_commit();

        const uint8_t  * st   = smem + (kc % STAGES) * SB;
        const uint32_t * tw_g = (const uint32_t *) (st + mw * CHB);
        const uint32_t * tw_u = (const uint32_t *) (st + (SLABS + mw) * CHB);
        const half     * sd_g = (const half *)     (st + 2 * SLABS * CHB + mw * GSC);
        const half     * sd_u = (const half *)     (st + 2 * SLABS * CHB + (SLABS + mw) * GSC);
        const uint8_t  * sx   = st + WSB;
        const float    * sxd  = (const float *) (sx + BN * XS);

        auto run_half = [&](const uint32_t * tw, const half * sd, float (&acc)[NTI][4]) {
            uint32_t a_reg[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ai4k::a_regs_lay<LAY>(tw, j, g, t, k5a, k5b, a_reg[j]);
            }
            const float d0 = __half2float(sd[g]);
            const float d1 = __half2float(sd[g + 8]);

#pragma unroll
            for (int nb = 0; nb < NTI; nb += 4) {
                if constexpr (BN == 128) {
                    if (nb * 8 >= N) {
                        continue;
                    }
                }
                int p[4][4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        p[u][i] = 0;
                    }
                }
                uint4 xf[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int c = (nb + u) * 8 + g;
                    xf[u] = *(const uint4 *) (sx + c * XS + (2 * t) * 16);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    mma_s8(p[u], a_reg[0], xf[u].x, xf[u].y);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    mma_s8(p[u], a_reg[1], xf[u].z, xf[u].w);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int c = (nb + u) * 8 + g;
                    xf[u] = *(const uint4 *) (sx + c * XS + (2 * t + 1) * 16);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    mma_s8(p[u], a_reg[2], xf[u].x, xf[u].y);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    mma_s8(p[u], a_reg[3], xf[u].z, xf[u].w);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float dx0 = sxd[(nb + u) * 8 + 2 * t + 0];
                    const float dx1 = sxd[(nb + u) * 8 + 2 * t + 1];
                    acc[nb + u][0] += magic_i2f(p[u][0]) * (d0 * dx0);
                    acc[nb + u][1] += magic_i2f(p[u][1]) * (d0 * dx1);
                    acc[nb + u][2] += magic_i2f(p[u][2]) * (d1 * dx0);
                    acc[nb + u][3] += magic_i2f(p[u][3]) * (d1 * dx1);
                }
            }
        };

        run_half(tw_g, sd_g, acc_g);
        run_half(tw_u, sd_u, acc_u);
    }

    cp_async_wait<0>();
    __syncthreads();

    // Coalesced SwiGLU epilogue via SMEM staging
    float * s_glu = (float *) smem;
    const int r_loc = mw * 16 + g;
    const int hw    = tid >> 4;
    const int l     = tid & 15;

#pragma unroll
    for (int c0 = 0; c0 < BN; c0 += EPI_COLS) {
        if (c0 > 0) {
            if (c0 >= N) {
                break;
            }
            __syncthreads();
        }
        const int nt0 = c0 / 8;
#pragma unroll
        for (int nt = 0; nt < EPI_COLS / 8; ++nt) {
            const int c = c0 + nt * 8 + 2 * t;
            if (c < N) {
                s_glu[(c - c0) * SGLU_STRIDE + r_loc]     = ggml_cuda_op_silu_single(acc_g[nt0 + nt][0]) * acc_u[nt0 + nt][0];
                s_glu[(c - c0) * SGLU_STRIDE + r_loc + 8] = ggml_cuda_op_silu_single(acc_g[nt0 + nt][2]) * acc_u[nt0 + nt][2];
            }
            if (c + 1 < N) {
                s_glu[(c + 1 - c0) * SGLU_STRIDE + r_loc]     = ggml_cuda_op_silu_single(acc_g[nt0 + nt][1]) * acc_u[nt0 + nt][1];
                s_glu[(c + 1 - c0) * SGLU_STRIDE + r_loc + 8] = ggml_cuda_op_silu_single(acc_g[nt0 + nt][3]) * acc_u[nt0 + nt][3];
            }
        }
        __syncthreads();

#pragma unroll
        for (int cc = hw; cc < EPI_COLS; cc += 16) {
            const int col = c0 + cc;
            if (col < N) {
                const int tok = scol[col];
                const float * sr = s_glu + cc * SGLU_STRIDE + l * 8;
                float * yr = Y_glu + (int64_t) tok * F + blk * 128 + l * 8;
                *(float4 *) yr       = *(const float4 *) sr;
                *(float4 *) (yr + 4) = *(const float4 *) (sr + 4);
            }
        }
    }

    // L2-warm 2-CTA arrival for H256 int8 activation quantization (F % 256 == 0)
    if constexpr (FUSE_H256) {
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            const int hb = blk >> 1;
            const int n_hb = F >> 8;
            const int pair_idx = (tile_id_base + (int) blockIdx.y) * n_hb + hb;
            const unsigned int prev = atomicAdd(&arrive[pair_idx], 1u);
            if (prev == 1u) {
                atomicExch(&arrive[pair_idx], 0u);
                s_go = 1;
            } else {
                s_go = 0;
            }
        }
        __syncthreads();
        if (s_go == 0) {
            return;
        }
        const int hb = blk >> 1;
        for (int col = mw; col < N; col += 8) {
            const int tok = scol[col];
            const float * yr = Y_glu + (int64_t) tok * F + hb * RQ4_HB + lane * 8;
            const float4 u0 = ld_cg_f4(yr);
            const float4 u1 = ld_cg_f4(yr + 4);
            float v[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };
            rq4::quantize_act_regs<false, false, false>(v, hb, xq_out, xs_out, F, tok);
        }
    }
}

// Pillar A2: Variable-Tile {128, 64, 32} AIT3_U / AIT4_U grouped down GEMM
template <int BN, int LAY>
static constexpr __host__ __device__ int ai4_dn_stage_bytes() {
    return ai4k::GEMM_SLABS * (ai4k::ch_bytes<LAY>() + ai4k::GSC_BYTES) + BN * ai4k::X_STRIDE + BN * 4;
}

template <int BN, int STAGES, int LAY, int XSH, int BUCKET>
static __global__ void __launch_bounds__(256, BN == 128 ? 1 : 2) k_ai4_var_down_gemm(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        const int                    M,
        const int                    K,
        const var_idmap              idm) {
    static_assert(LAY == ai4k::LAY_AIT5_U || LAY == ai4k::LAY_AIT3_U || LAY == ai4k::LAY_AIT4_U ||
                  LAY == ai4k::LAY_AIT2_U2_512 || LAY == ai4k::LAY_AIT3_U2_512 || LAY == ai4k::LAY_AIT4_U2_512,
                  "AIT3/4/5_U or AIT2/3/4_U2_512");
    static_assert(BN == 128 || BN == 64 || BN == 32, "BN in {128, 64, 32}");
    static_assert(BUCKET >= 1 && BUCKET <= 3, "BUCKET 1=128, 2=64, 3=32");

    constexpr int SLABS   = ai4k::GEMM_SLABS;
    constexpr int THREADS = 256;
    constexpr int NTI     = BN / 8;
    constexpr int CHB     = ai4k::ch_bytes<LAY>();
    constexpr int CHP     = CHB / 16;
    constexpr int GSC     = ai4k::GSC_BYTES;
    constexpr int XS      = ai4k::X_STRIDE;
    constexpr int WSB     = SLABS * (CHB + GSC);
    constexpr int SB      = ai4_dn_stage_bytes<BN, LAY>();

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int srow[BN];
    __shared__ int scol[BN];

    if ((int) blockIdx.y >= idm.hdr[BUCKET]) {
        return;
    }

    const int * tile_arr = (BUCKET == 1) ? idm.tiles128 : ((BUCKET == 2) ? idm.tiles64 : idm.tiles32);
    const int   a        = tile_arr[2 * blockIdx.y + 0];
    const int   nt_tile  = tile_arr[2 * blockIdx.y + 1];
    const int   o        = idm.off[a];
    const int   exp_id   = idm.exps[a];
    const int   N        = min(BN, idm.off[a + 1] - o - nt_tile);
    W += (int64_t) exp_id * idm.nb02;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int mw   = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int     slab0  = (int) blockIdx.x * SLABS;
    const int     nslab  = M >> 4;
    const int     nk     = K / RQ4_CHUNK;
    const int     XSN    = K >> (7 + XSH);
    const int64_t sbytes = ai4k::slab_bytes_l<LAY>(K);

    for (int i = tid; i < BN; i += THREADS) {
        srow[i] = i < N ? idm.rows[o + nt_tile + i] : 0;
        scol[i] = i < N ? idm.cols[o + nt_tile + i] : 0;
    }
    __syncthreads();

    auto load_stage = [&](int kc) {
        uint8_t * st = smem + (kc % STAGES) * SB;
        const int64_t coff = ai4k::chunk_off<LAY>(kc);
        const int64_t soff = ai4k::sc_off<LAY>(kc);
        for (int i = tid; i < SLABS * CHP; i += THREADS) {
            const int  s  = i / CHP;
            const int  p  = i % CHP;
            const bool ok = slab0 + s < nslab;
            cp_async16(st + s * CHB + p * 16,
                       W + (ok ? (int64_t) (slab0 + s) * sbytes + coff + p * 16 : 0), ok);
        }
        if (tid < SLABS * 2) {
            const int  s  = tid >> 1;
            const int  p  = tid & 1;
            const bool ok = slab0 + s < nslab;
            cp_async16(st + SLABS * CHB + s * GSC + p * 16,
                       W + (ok ? (int64_t) (slab0 + s) * sbytes + soff + p * 16 : 0), ok);
        }
        uint8_t * sx  = st + WSB;
        float   * sxd = (float *) (sx + BN * XS);
        for (int i = tid; i < BN * 8; i += THREADS) {
            const int  c  = i >> 3;
            const int  p  = i & 7;
            const bool ok = c < N;
            cp_async16(sx + c * XS + p * 16,
                       Xq + (ok ? (int64_t) srow[c] : 0) * K + (int64_t) kc * RQ4_CHUNK + p * 16, ok);
        }
        for (int i = tid; i < BN; i += THREADS) {
            const bool ok = i < N;
            cp_async4(sxd + i, Xs + (ok ? (int64_t) srow[i] : 0) * XSN + (kc >> XSH), ok);
        }
    };

    const ai4k::k5win k5a = ai4k::lay_win<LAY>(g, t & 1);
    const ai4k::k5win k5b = ai4k::lay_win<LAY>(g + 8, t & 1);

    float acc[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[nt][i] = 0.0f;
        }
    }

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) {
            load_stage(s);
        }
        cp_async_commit();
    }

    for (int kc = 0; kc < nk; ++kc) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kc + STAGES - 1 < nk) {
            load_stage(kc + STAGES - 1);
        }
        cp_async_commit();

        const uint8_t  * st  = smem + (kc % STAGES) * SB;
        const uint32_t * tw  = (const uint32_t *) (st + mw * CHB);
        const half     * sd  = (const half *)     (st + SLABS * CHB + mw * GSC);
        const uint8_t  * sx  = st + WSB;
        const float    * sxd = (const float *) (sx + BN * XS);

        uint32_t a_reg[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ai4k::a_regs_lay<LAY>(tw, j, g, t, k5a, k5b, a_reg[j]);
        }
        const float d0 = __half2float(sd[g]);
        const float d1 = __half2float(sd[g + 8]);

#pragma unroll
        for (int nb = 0; nb < NTI; nb += 4) {
            if constexpr (BN == 128) {
                if (nb * 8 >= N) {
                    continue;
                }
            }
            int p[4][4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    p[u][i] = 0;
                }
            }
            uint4 xf[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int c = (nb + u) * 8 + g;
                xf[u] = *(const uint4 *) (sx + c * XS + (2 * t) * 16);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                mma_s8(p[u], a_reg[0], xf[u].x, xf[u].y);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                mma_s8(p[u], a_reg[1], xf[u].z, xf[u].w);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int c = (nb + u) * 8 + g;
                xf[u] = *(const uint4 *) (sx + c * XS + (2 * t + 1) * 16);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                mma_s8(p[u], a_reg[2], xf[u].x, xf[u].y);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                mma_s8(p[u], a_reg[3], xf[u].z, xf[u].w);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float dx0 = sxd[(nb + u) * 8 + 2 * t + 0];
                const float dx1 = sxd[(nb + u) * 8 + 2 * t + 1];
                acc[nb + u][0] += magic_i2f(p[u][0]) * (d0 * dx0);
                acc[nb + u][1] += magic_i2f(p[u][1]) * (d0 * dx1);
                acc[nb + u][2] += magic_i2f(p[u][2]) * (d1 * dx0);
                acc[nb + u][3] += magic_i2f(p[u][3]) * (d1 * dx1);
            }
        }
    }
    cp_async_wait<0>();

    if (slab0 + mw >= nslab) {
        return;
    }
    const int r = (slab0 + mw) * 16 + g;
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
        const int c = nt * 8 + 2 * t;
        if (c < N) {
            const int64_t y = scol[c];
            Y[y * M + r]     = acc[nt][0];
            Y[y * M + r + 8] = acc[nt][2];
        }
        if (c + 1 < N) {
            const int64_t y = scol[c + 1];
            Y[y * M + r]     = acc[nt][1];
            Y[y * M + r + 8] = acc[nt][3];
        }
    }
}

// =================================================================================================
// 3. Pillar B: Block-32 Q8_1 Quantizer + Fused IQ4_XS Gate+Up+SwiGLU + Variable-Tile Q4_K Down
// =================================================================================================

static __device__ __forceinline__ int32_t iq4nl_init_lane_lut(const int lane) {
    static constexpr uint8_t lut[16] = {
        (uint8_t) (int8_t) -127, (uint8_t) (int8_t) -104, (uint8_t) (int8_t) -83, (uint8_t) (int8_t) -65,
        (uint8_t) (int8_t) -49,  (uint8_t) (int8_t) -35,  (uint8_t) (int8_t) -22, (uint8_t) (int8_t) -10,
        (uint8_t) (int8_t)  1,   (uint8_t) (int8_t)  13,  (uint8_t) (int8_t)  25, (uint8_t) (int8_t)  38,
        (uint8_t) (int8_t)  53,  (uint8_t) (int8_t)  69,  (uint8_t) (int8_t)  89, (uint8_t) (int8_t)  113
    };
    return (int32_t) lut[lane & 15];
}

static __device__ __forceinline__ uint32_t iq4nl_pack4_lo(const uint32_t q4, const int32_t lut_reg) {
    const uint32_t b0 = (uint32_t) __shfl_sync(0xffffffffu, lut_reg, (int) ((q4 >>  0) & 0x0Fu));
    const uint32_t b1 = (uint32_t) __shfl_sync(0xffffffffu, lut_reg, (int) ((q4 >>  8) & 0x0Fu));
    const uint32_t b2 = (uint32_t) __shfl_sync(0xffffffffu, lut_reg, (int) ((q4 >> 16) & 0x0Fu));
    const uint32_t b3 = (uint32_t) __shfl_sync(0xffffffffu, lut_reg, (int) ((q4 >> 24) & 0x0Fu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static __device__ __forceinline__ uint32_t iq4nl_pack4_hi(const uint32_t q4, const int32_t lut_reg) {
    const uint32_t b0 = (uint32_t) __shfl_sync(0xffffffffu, lut_reg, (int) ((q4 >>  4) & 0x0Fu));
    const uint32_t b1 = (uint32_t) __shfl_sync(0xffffffffu, lut_reg, (int) ((q4 >> 12) & 0x0Fu));
    const uint32_t b2 = (uint32_t) __shfl_sync(0xffffffffu, lut_reg, (int) ((q4 >> 20) & 0x0Fu));
    const uint32_t b3 = (uint32_t) __shfl_sync(0xffffffffu, lut_reg, (int) ((q4 >> 28) & 0x0Fu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Quantize contiguous [K, n_rows] FP32 -> compact block-32 Q8_1 (xq [n_rows][K], xds [n_rows][K/32] = {d, sum}).
template <bool ROUND_HALF2>
static __global__ void __launch_bounds__(256) k_moe_var_quant_q8_1(
        const float * __restrict__ x,
        int8_t      * __restrict__ xq,
        float2      * __restrict__ xds,
        const int                  K,
        const int                  n_rows,
        const bool                 qsum) {
    const int n_sb = K >> 5;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int sb   = (int) blockIdx.x * 8 + warp;
    if (sb >= n_sb) {
        return;
    }
    for (int row = (int) blockIdx.y; row < n_rows; row += (int) gridDim.y) {
        const float v = __ldg(x + (int64_t) row * K + sb * 32 + lane);
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        }
        float sum = 0.0f;
        if constexpr (ROUND_HALF2) {
            // Exact float4 reduction tree matching quantize_mmq_q8_1 with GGML_CUDA_MMQ_QSUM=0: ((x0+x1)+x2)+x3, then xor 4,2,1 (lanes 16,8,4)
            const float v1 = __shfl_down_sync(0xffffffffu, v, 1);
            const float v2 = __shfl_down_sync(0xffffffffu, v, 2);
            const float v3 = __shfl_down_sync(0xffffffffu, v, 3);
            sum = ((v + v1) + v2) + v3;
            sum += __shfl_xor_sync(0xffffffffu, sum, 16);
            sum += __shfl_xor_sync(0xffffffffu, sum, 8);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        }
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const float d  = amax > 0.0f ? (1.0f / id) : 0.0f;
        const int8_t qv = (int8_t) roundf(v * id);
        xq[(int64_t) row * K + sb * 32 + lane] = qv;
        if constexpr (ROUND_HALF2) {
            // [MMQ_QSUM] sum of the quantized values (upstream #31247), as quantize_mmq_q8_1 unless GGML_CUDA_MMQ_QSUM=0
            if (qsum) {
                int sum_q = qv;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
                }
                sum = d * float(sum_q);
            }
        }
        if (lane == 0) {
            if constexpr (ROUND_HALF2) {
                xds[(int64_t) row * n_sb + sb] = __half22float2(__floats2half2_rn(d, sum));
            } else {
                xds[(int64_t) row * n_sb + sb] = make_float2(d, 0.0f);
            }
        }
    }
}

// Pillar B1: Variable-Tile {128, 64, 32} Fused IQ4_XS gate + up + SwiGLU -> block-32 Q8_1 epilogue.
// Each CTA owns 128 output rows (8 warps x 16 rows) of gate + up; K_STEP = 64 (2 sub-blocks of 32).
// Double-buffered cp.async16 activation SMEM (no weight SMEM needed: each warp owns its own 16 rows!).
template <int BN, int BUCKET, bool FUSE_Q8_OUT>
static __global__ void __launch_bounds__(256, BN == 128 ? 1 : 2) k_iq4xs_var_gate_up_swiglu(
        const char   * __restrict__ W_gate,
        const char   * __restrict__ W_up,
        const int8_t * __restrict__ Xq,
        const float2 * __restrict__ Xds,
        float        * __restrict__ Y_glu,
        int8_t       * __restrict__ xq_out,
        float2       * __restrict__ xds_out,
        const int                   F,
        const int                   K,
        const var_idmap             idm,
        const bool                  qsum) {
    static_assert(BN == 128 || BN == 64 || BN == 32, "BN in {128, 64, 32}");
    static_assert(BUCKET >= 1 && BUCKET <= 3, "BUCKET");

    constexpr int THREADS     = 256;
    constexpr int NTI         = BN / 8;
    constexpr int XQ_STRIDE   = 80; // 64 bytes + 16 pad (bank-conflict-free)
    constexpr int SB_BYTES    = BN * XQ_STRIDE + BN * 16; // 64B xq + 2*float2 xds per col
    constexpr int EPI_COLS    = BN < 64 ? BN : 64;
    constexpr int SGLU_STRIDE = 132;

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int srow[BN];
    __shared__ int scol[BN];

    if ((int) blockIdx.y >= idm.hdr[BUCKET]) {
        return;
    }

    const int * tile_arr = (BUCKET == 1) ? idm.tiles128 : ((BUCKET == 2) ? idm.tiles64 : idm.tiles32);
    const int   a        = tile_arr[2 * blockIdx.y + 0];
    const int   nt_tile  = tile_arr[2 * blockIdx.y + 1];
    const int   o        = idm.off[a];
    const int   exp_id   = idm.exps[a];
    const int   N        = min(BN, idm.off[a + 1] - o - nt_tile);

    const int nb_k       = K / QK_K; // K / 256
    const int n_sb_k     = K >> 5;   // K / 32
    const int64_t row_b  = (int64_t) nb_k * sizeof(block_iq4_xs);
    W_gate += (int64_t) exp_id * idm.nb02;
    W_up   += (int64_t) exp_id * idm.nb02_up;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int mw   = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int blk  = (int) blockIdx.x;
    const int r0   = blk * 128 + mw * 16 + g;
    const int32_t lut_reg = iq4nl_init_lane_lut(lane);

    for (int i = tid; i < BN; i += THREADS) {
        srow[i] = i < N ? idm.rows[o + nt_tile + i] : 0;
        scol[i] = i < N ? idm.cols[o + nt_tile + i] : 0;
    }
    __syncthreads();

    auto load_x_stage = [&](int step) {
        uint8_t * st   = smem + (step & 1) * SB_BYTES;
        uint8_t * sxq  = st;
        float2  * sxds = (float2 *) (st + BN * XQ_STRIDE);
        const int k0   = step * 64;
        const int sb0  = step * 2;
        // BN * 4 x 16B = BN * 64 B
        for (int i = tid; i < BN * 4; i += THREADS) {
            const int  c  = i >> 2;
            const int  p  = i & 3;
            const bool ok = c < N;
            cp_async16(sxq + c * XQ_STRIDE + p * 16,
                       Xq + (ok ? (int64_t) srow[c] : 0) * K + k0 + p * 16, ok);
        }
        // BN * 1 x 16B (2 x float2 = 16 B)
        for (int i = tid; i < BN; i += THREADS) {
            const bool ok = i < N;
            cp_async16(sxds + i * 2, Xds + (ok ? (int64_t) srow[i] : 0) * n_sb_k + sb0, ok);
        }
    };

    float acc_g[NTI][4];
    float acc_u[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc_g[nt][i] = 0.0f;
            acc_u[nt][i] = 0.0f;
        }
    }

    const int n_steps = K >> 6; // K / 64
    load_x_stage(0);
    cp_async_commit();

    for (int step = 0; step < n_steps; ++step) {
        cp_async_wait<0>();
        __syncthreads();
        if (step + 1 < n_steps) {
            load_x_stage(step + 1);
            cp_async_commit();
        }

        const uint8_t * st   = smem + (step & 1) * SB_BYTES;
        const uint8_t * sxq  = st;
        const float2  * sxds = (const float2 *) (st + BN * XQ_STRIDE);
        const int       kb   = step >> 2;        // super-block index (0..K/256-1)
        const int       pair = step & 3;         // 0..3 inside super-block

        auto run_iq4xs_half = [&](const char * W_base, float (&acc)[NTI][4]) {
            const block_iq4_xs * b0 = (const block_iq4_xs *) (W_base + (int64_t) (r0    ) * row_b) + kb;
            const block_iq4_xs * b1 = (const block_iq4_xs *) (W_base + (int64_t) (r0 + 8) * row_b) + kb;
            const float d0_sup = __half2float(__ldg(&b0->d));
            const float d1_sup = __half2float(__ldg(&b1->d));
            const uint16_t sh0 = __ldg(&b0->scales_h);
            const uint16_t sh1 = __ldg(&b1->scales_h);
            const uint8_t  sl0 = __ldg(&b0->scales_l[pair]);
            const uint8_t  sl1 = __ldg(&b1->scales_l[pair]);

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int sb = pair * 2 + sub;
                const int ls0 = ((sl0 >> (4 * sub)) & 0x0F) | (((sh0 >> (2 * sb)) & 0x03) << 4);
                const int ls1 = ((sl1 >> (4 * sub)) & 0x0F) | (((sh1 >> (2 * sb)) & 0x03) << 4);
                const float df0 = d0_sup * (float) (ls0 - 32);
                const float df1 = d1_sup * (float) (ls1 - 32);

                const uint32_t q4_0 = __ldg((const uint32_t *) (b0->qs + sb * 16 + 4 * t));
                const uint32_t q4_1 = __ldg((const uint32_t *) (b1->qs + sb * 16 + 4 * t));
                uint32_t a_reg[4];
                a_reg[0] = iq4nl_pack4_lo(q4_0, lut_reg);
                a_reg[1] = iq4nl_pack4_lo(q4_1, lut_reg);
                a_reg[2] = iq4nl_pack4_hi(q4_0, lut_reg);
                a_reg[3] = iq4nl_pack4_hi(q4_1, lut_reg);

#pragma unroll
                for (int nb = 0; nb < NTI; nb += 4) {
                    if constexpr (BN == 128) {
                        if (nb * 8 >= N) {
                            continue;
                        }
                    }
                    uint32_t x0[4], x1[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int c = (nb + u) * 8 + g;
                        x0[u] = *(const uint32_t *) (sxq + c * XQ_STRIDE + sub * 32 + 4 * t);
                        x1[u] = *(const uint32_t *) (sxq + c * XQ_STRIDE + sub * 32 + 16 + 4 * t);
                    }
                    int p[4][4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        p[u][0] = 0; p[u][1] = 0; p[u][2] = 0; p[u][3] = 0;
                        mma_s8(p[u], a_reg, x0[u], x1[u]);
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float dx0 = sxds[((nb + u) * 8 + 2 * t + 0) * 2 + sub].x;
                        const float dx1 = sxds[((nb + u) * 8 + 2 * t + 1) * 2 + sub].x;
                        acc[nb + u][0] += (magic_i2f(p[u][0]) * df0) * dx0;
                        acc[nb + u][1] += (magic_i2f(p[u][1]) * df0) * dx1;
                        acc[nb + u][2] += (magic_i2f(p[u][2]) * df1) * dx0;
                        acc[nb + u][3] += (magic_i2f(p[u][3]) * df1) * dx1;
                    }
                }
            }
        };

        run_iq4xs_half(W_gate, acc_g);
        run_iq4xs_half(W_up,   acc_u);
    }
    cp_async_wait<0>();
    __syncthreads();

    // Coalesced SwiGLU epilogue + direct in-CTA block-32 Q8_1 quantization (4 complete 32-elem blocks per 128 rows!)
    float * s_glu = (float *) smem;
    const int r_loc = mw * 16 + g;
    const int n_sb_f = F >> 5;

#pragma unroll
    for (int c0 = 0; c0 < BN; c0 += EPI_COLS) {
        if (c0 > 0) {
            if (c0 >= N) {
                break;
            }
            __syncthreads();
        }
        const int nt0 = c0 / 8;
#pragma unroll
        for (int nt = 0; nt < EPI_COLS / 8; ++nt) {
            const int c = c0 + nt * 8 + 2 * t;
            if (c < N) {
                s_glu[(c - c0) * SGLU_STRIDE + r_loc]     = ggml_cuda_op_silu_single(acc_g[nt0 + nt][0]) * acc_u[nt0 + nt][0];
                s_glu[(c - c0) * SGLU_STRIDE + r_loc + 8] = ggml_cuda_op_silu_single(acc_g[nt0 + nt][2]) * acc_u[nt0 + nt][2];
            }
            if (c + 1 < N) {
                s_glu[(c + 1 - c0) * SGLU_STRIDE + r_loc]     = ggml_cuda_op_silu_single(acc_g[nt0 + nt][1]) * acc_u[nt0 + nt][1];
                s_glu[(c + 1 - c0) * SGLU_STRIDE + r_loc + 8] = ggml_cuda_op_silu_single(acc_g[nt0 + nt][3]) * acc_u[nt0 + nt][3];
            }
        }
        __syncthreads();

        // 8 warps process EPI_COLS columns x 4 sub-blocks of 32 elements
        const int n_col_now = min(EPI_COLS, N - c0);
        const int total_jobs = n_col_now * 4;
        for (int job = mw; job < total_jobs; job += 8) {
            const int cc     = job >> 2;
            const int sb_loc = job & 3;
            const int tok    = scol[c0 + cc];
            const float v    = s_glu[cc * SGLU_STRIDE + sb_loc * 32 + lane];
            Y_glu[(int64_t) tok * F + blk * 128 + sb_loc * 32 + lane] = v;
            if constexpr (FUSE_Q8_OUT) {
                float amax = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                }
                const float v1 = __shfl_down_sync(0xffffffffu, v, 1);
                const float v2 = __shfl_down_sync(0xffffffffu, v, 2);
                const float v3 = __shfl_down_sync(0xffffffffu, v, 3);
                float sum = ((v + v1) + v2) + v3;
                sum += __shfl_xor_sync(0xffffffffu, sum, 16);
                sum += __shfl_xor_sync(0xffffffffu, sum, 8);
                sum += __shfl_xor_sync(0xffffffffu, sum, 4);
                const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
                const float d  = amax > 0.0f ? (1.0f / id) : 0.0f;
                const int8_t qv = (int8_t) roundf(v * id);
                xq_out[(int64_t) tok * F + blk * 128 + sb_loc * 32 + lane] = qv;
                // [MMQ_QSUM] sum of the quantized values unless GGML_CUDA_MMQ_QSUM=0 (qsum is uniform per launch)
                if (qsum) {
                    int sum_q = qv;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, o);
                    }
                    sum = d * float(sum_q);
                }
                if (lane == 0) {
                    xds_out[(int64_t) tok * n_sb_f + blk * 4 + sb_loc] = __half22float2(__floats2half2_rn(d, sum));
                }
            }
        }
    }
}

// Unpack 6-bit scale and min for sub-block sb (0..7) from pre-loaded 12-byte scales (3 x uint32_t).
static __device__ __forceinline__ void q4k_get_scale_min_reg(
        const uint32_t sc_u[3], const int sb, uint8_t & sc, uint8_t & m) {
    const uint8_t * scales = (const uint8_t *) sc_u;
    if (sb < 4) {
        sc = scales[sb] & 63u;
        m  = scales[sb + 4] & 63u;
    } else {
        sc = (scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4);
        m  = (scales[sb + 4] >> 4)    | ((scales[sb]     >> 6) << 4);
    }
}

// Pillar B2: Variable-Tile {128, 64, 32} Q4_K grouped down_exps GEMM at exact block-32 Q8_1 precision.
template <int BN, int BUCKET>
static __global__ void __launch_bounds__(256, BN == 128 ? 1 : 2) k_q4k_var_down_gemm(
        const char   * __restrict__ W,
        const int8_t * __restrict__ Xq,
        const float2 * __restrict__ Xds,
        float        * __restrict__ Y,
        const int                   M,
        const int                   K,
        const var_idmap             idm) {
    static_assert(BN == 128 || BN == 64 || BN == 32, "BN in {128, 64, 32}");
    static_assert(BUCKET >= 1 && BUCKET <= 3, "BUCKET");

    constexpr int THREADS   = 256;
    constexpr int NTI       = BN / 8;
    constexpr int XQ_STRIDE = 80;
    constexpr int SB_BYTES  = BN * XQ_STRIDE + BN * 16;

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int srow[BN];
    __shared__ int scol[BN];

    if ((int) blockIdx.y >= idm.hdr[BUCKET]) {
        return;
    }

    const int * tile_arr = (BUCKET == 1) ? idm.tiles128 : ((BUCKET == 2) ? idm.tiles64 : idm.tiles32);
    const int   a        = tile_arr[2 * blockIdx.y + 0];
    const int   nt_tile  = tile_arr[2 * blockIdx.y + 1];
    const int   o        = idm.off[a];
    const int   exp_id   = idm.exps[a];
    const int   N        = min(BN, idm.off[a + 1] - o - nt_tile);

    const int nb_k      = K / QK_K;
    const int n_sb_k    = K >> 5;
    const int64_t row_b = (int64_t) nb_k * sizeof(block_q4_K);
    W += (int64_t) exp_id * idm.nb02;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int mw   = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int r0   = (int) blockIdx.x * 128 + mw * 16 + g;
    const bool r_live = ((int) blockIdx.x * 128 + mw * 16) < M;

    for (int i = tid; i < BN; i += THREADS) {
        srow[i] = i < N ? idm.rows[o + nt_tile + i] : 0;
        scol[i] = i < N ? idm.cols[o + nt_tile + i] : 0;
    }
    __syncthreads();

    auto load_x_stage = [&](int step) {
        uint8_t * st   = smem + (step & 1) * SB_BYTES;
        uint8_t * sxq  = st;
        float2  * sxds = (float2 *) (st + BN * XQ_STRIDE);
        const int k0   = step * 64;
        const int sb0  = step * 2;
        for (int i = tid; i < BN * 4; i += THREADS) {
            const int  c  = i >> 2;
            const int  p  = i & 3;
            const bool ok = c < N;
            cp_async16(sxq + c * XQ_STRIDE + p * 16,
                       Xq + (ok ? (int64_t) srow[c] : 0) * K + k0 + p * 16, ok);
        }
        for (int i = tid; i < BN; i += THREADS) {
            const bool ok = i < N;
            cp_async16(sxds + i * 2, Xds + (ok ? (int64_t) srow[i] : 0) * n_sb_k + sb0, ok);
        }
    };

    float acc[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[nt][i] = 0.0f;
        }
    }

    const int n_steps = K >> 6;
    load_x_stage(0);
    cp_async_commit();

    for (int step = 0; step < n_steps; ++step) {
        cp_async_wait<0>();
        __syncthreads();
        if (step + 1 < n_steps) {
            load_x_stage(step + 1);
            cp_async_commit();
        }
        if (!r_live) {
            continue;
        }

        const uint8_t * st   = smem + (step & 1) * SB_BYTES;
        const uint8_t * sxq  = st;
        const float2  * sxds = (const float2 *) (st + BN * XQ_STRIDE);
        const int       kb   = step >> 2;
        const int       pair = step & 3;

        const block_q4_K * b0 = (const block_q4_K *) (W + (int64_t) (r0    ) * row_b) + kb;
        const block_q4_K * b1 = (const block_q4_K *) (W + (int64_t) (r0 + 8) * row_b) + kb;
        const half2 dm0_w = __hmul2(__ldg(&b0->dm), make_half2(1.0f, -1.0f));
        const half2 dm1_w = __hmul2(__ldg(&b1->dm), make_half2(1.0f, -1.0f));
        const uint32_t sc0_u[3] = {
            __ldg((const uint32_t *) b0->scales + 0),
            __ldg((const uint32_t *) b0->scales + 1),
            __ldg((const uint32_t *) b0->scales + 2),
        };
        const uint32_t sc1_u[3] = {
            __ldg((const uint32_t *) b1->scales + 0),
            __ldg((const uint32_t *) b1->scales + 1),
            __ldg((const uint32_t *) b1->scales + 2),
        };

        // Read 64 nibbles once for both sub-blocks (low nibbles = 2*pair, high nibbles = 2*pair + 1)
        const uint32_t w0_lo = __ldg((const uint32_t *) (b0->qs + pair * 32 + 4 * t));
        const uint32_t w0_hi = __ldg((const uint32_t *) (b0->qs + pair * 32 + 16 + 4 * t));
        const uint32_t w1_lo = __ldg((const uint32_t *) (b1->qs + pair * 32 + 4 * t));
        const uint32_t w1_hi = __ldg((const uint32_t *) (b1->qs + pair * 32 + 16 + 4 * t));

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int sb = pair * 2 + sub;
            uint8_t sc0, m0, sc1, m1;
            q4k_get_scale_min_reg(sc0_u, sb, sc0, m0);
            q4k_get_scale_min_reg(sc1_u, sb, sc1, m1);
            const float2 dm0_sb = __half22float2(__hmul2(dm0_w, make_half2((float) sc0, (float) m0)));
            const float2 dm1_sb = __half22float2(__hmul2(dm1_w, make_half2((float) sc1, (float) m1)));

            uint32_t a_reg[4];
            if (sub == 0) {
                a_reg[0] = w0_lo & 0x0F0F0F0Fu;
                a_reg[1] = w1_lo & 0x0F0F0F0Fu;
                a_reg[2] = w0_hi & 0x0F0F0F0Fu;
                a_reg[3] = w1_hi & 0x0F0F0F0Fu;
            } else {
                a_reg[0] = (w0_lo >> 4) & 0x0F0F0F0Fu;
                a_reg[1] = (w1_lo >> 4) & 0x0F0F0F0Fu;
                a_reg[2] = (w0_hi >> 4) & 0x0F0F0F0Fu;
                a_reg[3] = (w1_hi >> 4) & 0x0F0F0F0Fu;
            }

#pragma unroll
            for (int nb = 0; nb < NTI; nb += 4) {
                if constexpr (BN == 128) {
                    if (nb * 8 >= N) {
                        continue;
                    }
                }
                uint32_t x0[4], x1[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int c = (nb + u) * 8 + g;
                    x0[u] = *(const uint32_t *) (sxq + c * XQ_STRIDE + sub * 32 + 4 * t);
                    x1[u] = *(const uint32_t *) (sxq + c * XQ_STRIDE + sub * 32 + 16 + 4 * t);
                }
                int p[4][4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    p[u][0] = 0; p[u][1] = 0; p[u][2] = 0; p[u][3] = 0;
                    mma_s8(p[u], a_reg, x0[u], x1[u]);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float2 ds0 = sxds[((nb + u) * 8 + 2 * t + 0) * 2 + sub];
                    const float2 ds1 = sxds[((nb + u) * 8 + 2 * t + 1) * 2 + sub];
                    acc[nb + u][0] += (dm0_sb.x * ds0.x) * magic_i2f(p[u][0]);
                    acc[nb + u][0] += dm0_sb.y * ds0.y;
                    acc[nb + u][1] += (dm0_sb.x * ds1.x) * magic_i2f(p[u][1]);
                    acc[nb + u][1] += dm0_sb.y * ds1.y;
                    acc[nb + u][2] += (dm1_sb.x * ds0.x) * magic_i2f(p[u][2]);
                    acc[nb + u][2] += dm1_sb.y * ds0.y;
                    acc[nb + u][3] += (dm1_sb.x * ds1.x) * magic_i2f(p[u][3]);
                    acc[nb + u][3] += dm1_sb.y * ds1.y;
                }
            }
        }
    }
    cp_async_wait<0>();

    if (!r_live) {
        return;
    }
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
        const int c = nt * 8 + 2 * t;
        if (c < N) {
            const int64_t y = scol[c];
            Y[y * M + r0]     = acc[nt][0];
            Y[y * M + r0 + 8] = acc[nt][2];
        }
        if (c + 1 < N) {
            const int64_t y = scol[c + 1];
            Y[y * M + r0]     = acc[nt][1];
            Y[y * M + r0 + 8] = acc[nt][3];
        }
    }
}

// Launch helpers with dynamic SMEM opt-in
template <int BN, int STAGES, int LAY, int XSH_IN, int BUCKET, bool FUSE_H256>
static void launch_ai4_gu_bucket(
        const uint8_t * wg, const uint8_t * wu, const int8_t * xq, const float * xs,
        float * y_glu, int8_t * xq_out, float * xs_out, unsigned int * arrive,
        int F, int K, int tile_base, const var_idmap & idm, int max_tiles, int dev, cudaStream_t stream) {
    constexpr int epi_smem = (BN < 64 ? BN : 64) * 132 * (int) sizeof(float);
    constexpr int stg_smem = STAGES * ai4_gu_stage_bytes<BN, LAY>();
    constexpr int smem     = stg_smem > epi_smem ? stg_smem : epi_smem;
    static std::atomic<bool> attr_set[64]{};
    if (!attr_set[dev & 63].load(std::memory_order_acquire)) {
        CUDA_CHECK(cudaFuncSetAttribute(
            k_ai4_var_gate_up_swiglu<BN, STAGES, LAY, XSH_IN, BUCKET, FUSE_H256>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_set[dev & 63].store(true, std::memory_order_release);
    }
    const dim3 grid((unsigned) (F / 128), (unsigned) max_tiles, 1);
    k_ai4_var_gate_up_swiglu<BN, STAGES, LAY, XSH_IN, BUCKET, FUSE_H256><<<grid, 256, smem, stream>>>(
        wg, wu, xq, xs, y_glu, xq_out, xs_out, arrive, F, K, tile_base, idm);
}

template <int BN, int STAGES, int LAY, int XSH, int BUCKET>
static void launch_ai4_dn_bucket(
        const uint8_t * w, const int8_t * xq, const float * xs, float * y,
        int M, int K, const var_idmap & idm, int max_tiles, int dev, cudaStream_t stream) {
    constexpr int smem = STAGES * ai4_dn_stage_bytes<BN, LAY>();
    static std::atomic<bool> attr_set[64]{};
    if (!attr_set[dev & 63].load(std::memory_order_acquire)) {
        CUDA_CHECK(cudaFuncSetAttribute(
            k_ai4_var_down_gemm<BN, STAGES, LAY, XSH, BUCKET>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_set[dev & 63].store(true, std::memory_order_release);
    }
    const dim3 grid((unsigned) ((M + 127) / 128), (unsigned) max_tiles, 1);
    k_ai4_var_down_gemm<BN, STAGES, LAY, XSH, BUCKET><<<grid, 256, smem, stream>>>(
        w, xq, xs, y, M, K, idm);
}

template <int BN, int BUCKET, bool FUSE_Q8_OUT>
static void launch_iq4xs_gu_bucket(
        const char * wg, const char * wu, const int8_t * xq, const float2 * xds,
        float * y_glu, int8_t * xq_out, float2 * xds_out,
        int F, int K, const var_idmap & idm, int max_tiles, int dev, cudaStream_t stream) {
    constexpr int stg_smem = 2 * (BN * 80 + BN * 16);
    constexpr int epi_smem = (BN < 64 ? BN : 64) * 132 * (int) sizeof(float);
    constexpr int smem     = stg_smem > epi_smem ? stg_smem : epi_smem;
    static std::atomic<bool> attr_set[64]{};
    if (!attr_set[dev & 63].load(std::memory_order_acquire)) {
        CUDA_CHECK(cudaFuncSetAttribute(
            k_iq4xs_var_gate_up_swiglu<BN, BUCKET, FUSE_Q8_OUT>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_set[dev & 63].store(true, std::memory_order_release);
    }
    const dim3 grid((unsigned) (F / 128), (unsigned) max_tiles, 1);
    k_iq4xs_var_gate_up_swiglu<BN, BUCKET, FUSE_Q8_OUT><<<grid, 256, smem, stream>>>(
        wg, wu, xq, xds, y_glu, xq_out, xds_out, F, K, idm, ggml_cuda_mmq_qsum());
}

template <int BN, int BUCKET>
static void launch_q4k_dn_bucket(
        const char * w, const int8_t * xq, const float2 * xds, float * y,
        int M, int K, const var_idmap & idm, int max_tiles, int dev, cudaStream_t stream) {
    constexpr int smem = 2 * (BN * 80 + BN * 16);
    static std::atomic<bool> attr_set[64]{};
    if (!attr_set[dev & 63].load(std::memory_order_acquire)) {
        CUDA_CHECK(cudaFuncSetAttribute(
            k_q4k_var_down_gemm<BN, BUCKET>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_set[dev & 63].store(true, std::memory_order_release);
    }
    const dim3 grid((unsigned) ((M + 127) / 128), (unsigned) max_tiles, 1);
    k_q4k_var_down_gemm<BN, BUCKET><<<grid, 256, smem, stream>>>(
        w, xq, xds, y, M, K, idm);
}

} // namespace moe_pf_var

void ggml_cuda_moe_prefill_var_free(ggml_backend_cuda_context * ctx) {
    if (ctx == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(moe_pf_var::g_state_mu);
    auto it = moe_pf_var::g_states.find(ctx);
    if (it != moe_pf_var::g_states.end()) {
        moe_pf_var::free_state_bufs(it->second);
        moe_pf_var::g_states.erase(it);
    }
}

int ggml_cuda_try_fuse_moe_prefill_var_gu(
        ggml_backend_cuda_context * ctx,
        const ggml_cgraph         * cgraph,
        int                         i,
        moe_prefill_var_is_local_fn is_local) {
    if (!ggml_cuda_moe_prefill_var_enabled() || cgraph == nullptr || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * n0  = cgraph->nodes[i];
    const ggml_tensor * n1  = cgraph->nodes[i + 1];
    const ggml_tensor * glu = cgraph->nodes[i + 2];

    if (n0->op != GGML_OP_MUL_MAT_ID || n1->op != GGML_OP_MUL_MAT_ID ||
        glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
        ggml_get_op_params_i32(glu, 1) != 0) {
        return 0;
    }
    // Decline if route_skip (src[3]) is attached
    if (n0->src[3] != nullptr || n1->src[3] != nullptr) {
        return 0;
    }

    const ggml_tensor * gate_n = nullptr;
    const ggml_tensor * up_n   = nullptr;
    if (glu->src[0] == n0 && glu->src[1] == n1) {
        gate_n = n0; up_n = n1;
    } else if (glu->src[0] == n1 && glu->src[1] == n0) {
        gate_n = n1; up_n = n0;
    } else {
        return 0;
    }

    const ggml_tensor * w_gate = gate_n->src[0];
    const ggml_tensor * w_up   = up_n->src[0];
    const ggml_tensor * x      = gate_n->src[1];
    const ggml_tensor * ids    = gate_n->src[2];
    if (!w_gate || !w_up || !x || !ids || up_n->src[1] != x || up_n->src[2] != ids) {
        return 0;
    }
    if (w_gate->type != w_up->type) {
        return 0;
    }
    static const bool ait5_optin_override = [] {
        const char * e1 = getenv("GGML_CUDA_AI5_LOWREG_ID");
        const char * e2 = getenv("GGML_CUDA_AI5_COOP128");
        return (e1 && *e1 && atoi(e1) != 0) || (e2 && *e2 && atoi(e2) != 0);
    }();
    const bool is_ai4   = ((w_gate->type == GGML_TYPE_AIT5_U && !ait5_optin_override) ||
                           w_gate->type == GGML_TYPE_AIT4_U || w_gate->type == GGML_TYPE_AIT3_U ||
                           w_gate->type == GGML_TYPE_AIT4_U2_512 || w_gate->type == GGML_TYPE_AIT3_U2_512 ||
                           w_gate->type == GGML_TYPE_AIT2_U2_512) && mpv_ai4_enabled();
    const bool is_iq4xs = (w_gate->type == GGML_TYPE_IQ4_XS) && mpv_mmq_enabled();
    if (!is_ai4 && !is_iq4xs) {
        return 0;
    }

    const int64_t K        = w_gate->ne[0];
    const int64_t F        = w_gate->ne[1];
    const int64_t n_expert = w_gate->ne[2];
    const int64_t ne11     = x->ne[1];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];

    if (w_up->ne[0] != K || w_up->ne[1] != F || w_up->ne[2] != n_expert ||
        w_gate->ne[3] != 1 || w_up->ne[3] != 1 || x->ne[0] != K || x->ne[2] != n_tok || x->ne[3] != 1 ||
        ne11 != 1 || n_tok <= 0 || (ctx != nullptr && n_tok < 64) || n_tok > INT32_MAX ||
        n_expert <= 0 || n_expert > moe_pf_var::MAX_EXPERTS || n_used <= 0 || n_used > 64) {
        return 0;
    }
    if (K <= 0 || K > INT32_MAX || (K % 256) != 0 ||
        (ggml_ai4v2_rate(w_gate->type) != 0 && (K % 512) != 0) ||
        F < 256 || F > INT32_MAX || (F % 256) != 0) {
        return 0;
    }
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        ids->type != GGML_TYPE_I32 ||
        glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
        glu->ne[0] != F || glu->ne[1] != n_used || glu->ne[2] != n_tok || glu->ne[3] != 1) {
        return 0;
    }
    if ((n0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (n1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return 0;
    }
    for (int j = i + 3; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * nd = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (nd->src[s] == gate_n || nd->src[s] == up_n) {
                return 0;
            }
        }
    }

    // Dry-run structural match (graph_optimize alloc-dep registration)
    if (ctx == nullptr) {
        return 2;
    }

    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE ||
        ctx->curr_stream_no != 0 || ctx->scratch_borrowed ||
        !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    if (is_ai4 && (ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_DENSE_AI) || ggml_cuda_ai4_id_needs_sync(cc, w_gate->type) ||
                   !ggml_cuda_ai4_supported(gate_n) || !ggml_cuda_ai4_supported(up_n))) {
        return 0;
    }
    if (is_local == nullptr || !is_local(*ctx, w_gate) || !is_local(*ctx, w_up) ||
        !is_local(*ctx, x) || !is_local(*ctx, ids) || !is_local(*ctx, glu)) {
        return 0;
    }
    if (!w_gate->data || !w_up->data || !x->data || !ids->data || !glu->data ||
        ((uintptr_t) x->data & 15) != 0 || ((uintptr_t) glu->data & 15) != 0 ||
        (((uintptr_t) ids->data | ids->nb[0] | ids->nb[1]) & 3u) != 0u) {
        return 0;
    }
    if (is_ai4 && ((((uintptr_t) w_gate->data | (uintptr_t) w_up->data | w_gate->nb[2] | w_up->nb[2]) & 15u) != 0u)) {
        return 0;
    }
    if (is_iq4xs) {
        const size_t row_sz = ggml_row_size(GGML_TYPE_IQ4_XS, K);
        if (w_gate->nb[0] != sizeof(block_iq4_xs) || w_up->nb[0] != sizeof(block_iq4_xs) ||
            w_gate->nb[1] != row_sz || w_up->nb[1] != row_sz ||
            w_gate->nb[2] < row_sz * (size_t) F || w_up->nb[2] < row_sz * (size_t) F ||
            ((((uintptr_t) w_gate->data | (uintptr_t) w_up->data | w_gate->nb[2] | w_up->nb[2]) & 3u) != 0u)) {
            return 0;
        }
    }
    if (moe_pf_var::ranges_overlap(glu, w_gate) || moe_pf_var::ranges_overlap(glu, w_up) ||
        moe_pf_var::ranges_overlap(glu, x) || moe_pf_var::ranges_overlap(glu, ids)) {
        return 0;
    }
    const int64_t n_pairs = n_used * n_tok;
    if (n_pairs <= 0 || n_pairs > INT32_MAX) {
        return 0;
    }

    cudaStream_t stream = ctx->stream();

    // Build (and cache!) variable-tile {128, 64, 32} routing map
    moe_pf_var::var_idmap idm{};
    bool route_hit = false;
    if (!moe_pf_var::build_or_reuse_route(
            *ctx, ids, (int) n_used, (int) n_tok, 1, (int) n_expert,
            w_gate->nb[2], w_up->nb[2], idm, route_hit)) {
        return 0;
    }

    if (is_ai4) {
        // Quantize x once (or take from prefill activation cache)
        const int8_t * xq = nullptr;
        const float  * xs = nullptr;
        ggml_cuda_pool_alloc<int8_t> qa(ctx->pool());
        ggml_cuda_pool_alloc<float>  sa(ctx->pool());
        if (!ggml_cuda_prefill_ai4_take(*ctx, x, n_tok, (int) K, /*xsh=*/1, /*variant=*/0, xq, xs)) {
            qa.alloc((size_t) n_tok * K);
            sa.alloc((size_t) n_tok * (K >> 8));
            rq4::launch_quantize_act((const float *) x->data, (int) K, qa.get(), sa.get(), (int) K, (int) n_tok, stream);
            xq = qa.get();
            xs = sa.get();
        }

        // Reserve downstream H256 prefill activation cache slot for ffn_down_exps
        int8_t * xq_out = nullptr;
        float  * xs_out = nullptr;
        unsigned int * d_arrive = nullptr;
        bool fuse_h256 = false;
        if (ggml_cuda_prefill_ai4_swiglu_epi_reserve_ex(*ctx, cgraph, i + 2, glu, /*xsh=*/1, xq_out, xs_out)) {
            const size_t need_arr = (size_t) (idm.max_t128 + idm.max_t64 + idm.max_t32) * (size_t) (F >> 8);
            bool arr_ok = false;
            {
                std::lock_guard<std::mutex> lock(moe_pf_var::g_state_mu);
                auto & st = moe_pf_var::get_state_locked(*ctx);
                if (moe_pf_var::ensure_buf(ctx->device, st.retired, st.d_arrive, st.arrive_cap, need_arr, /*zero_init=*/true, stream)) {
                    d_arrive  = st.d_arrive;
                    fuse_h256 = true;
                    arr_ok    = true;
                }
            }
            if (!arr_ok) {
                // Drop the reserved cache entry so downstream down_exps never consumes unwritten VRAM.
                ggml_cuda_prefill_invalidate_ptr(*ctx, glu->data, ggml_nbytes(glu));
                xq_out = nullptr;
                xs_out = nullptr;
            }
        }

        // Zero any out-of-range skipped expert slots (no-op fast return when hdr[4] == 0)
        const int z_blocks = (int) std::min<int64_t>(n_tok, 65535);
        moe_pf_var::k_moe_var_zero_skipped_f32<<<z_blocks, 256, 0, stream>>>(
            idm.hdr, (const char *) ids->data, ids->nb[0], ids->nb[1],
            (int) n_used, (int) n_tok, (int) n_expert, (int) F,
            (float *) glu->data, fuse_h256 ? xq_out : nullptr, fuse_h256 ? xs_out : nullptr, 1, nullptr);

        auto dispatch_lay = [&](auto lay_tag, auto h256_tag) {
            constexpr int  LAY  = decltype(lay_tag)::value;
            constexpr bool H256 = decltype(h256_tag)::value;
            moe_pf_var::launch_ai4_gu_bucket<128, 2, LAY, 1, 1, H256>(
                (const uint8_t *) w_gate->data, (const uint8_t *) w_up->data, xq, xs,
                (float *) glu->data, xq_out, xs_out, d_arrive,
                (int) F, (int) K, 0, idm, idm.max_t128, ctx->device, stream);
            moe_pf_var::launch_ai4_gu_bucket<64, 2, LAY, 1, 2, H256>(
                (const uint8_t *) w_gate->data, (const uint8_t *) w_up->data, xq, xs,
                (float *) glu->data, xq_out, xs_out, d_arrive,
                (int) F, (int) K, idm.max_t128, idm, idm.max_t64, ctx->device, stream);
            moe_pf_var::launch_ai4_gu_bucket<32, 2, LAY, 1, 3, H256>(
                (const uint8_t *) w_gate->data, (const uint8_t *) w_up->data, xq, xs,
                (float *) glu->data, xq_out, xs_out, d_arrive,
                (int) F, (int) K, idm.max_t128 + idm.max_t64, idm, idm.max_t32, ctx->device, stream);
        };

        if (w_gate->type == GGML_TYPE_AIT5_U) {
            if (fuse_h256) dispatch_lay(std::integral_constant<int, ai4k::LAY_AIT5_U>{}, std::true_type{});
            else           dispatch_lay(std::integral_constant<int, ai4k::LAY_AIT5_U>{}, std::false_type{});
        } else if (w_gate->type == GGML_TYPE_AIT4_U) {
            if (fuse_h256) dispatch_lay(std::integral_constant<int, ai4k::LAY_AIT4_U>{}, std::true_type{});
            else           dispatch_lay(std::integral_constant<int, ai4k::LAY_AIT4_U>{}, std::false_type{});
        } else if (w_gate->type == GGML_TYPE_AIT3_U) {
            if (fuse_h256) dispatch_lay(std::integral_constant<int, ai4k::LAY_AIT3_U>{}, std::true_type{});
            else           dispatch_lay(std::integral_constant<int, ai4k::LAY_AIT3_U>{}, std::false_type{});
        } else if (w_gate->type == GGML_TYPE_AIT4_U2_512) {
            if (fuse_h256) dispatch_lay(std::integral_constant<int, ai4k::LAY_AIT4_U2_512>{}, std::true_type{});
            else           dispatch_lay(std::integral_constant<int, ai4k::LAY_AIT4_U2_512>{}, std::false_type{});
        } else if (w_gate->type == GGML_TYPE_AIT3_U2_512) {
            if (fuse_h256) dispatch_lay(std::integral_constant<int, ai4k::LAY_AIT3_U2_512>{}, std::true_type{});
            else           dispatch_lay(std::integral_constant<int, ai4k::LAY_AIT3_U2_512>{}, std::false_type{});
        } else {
            if (fuse_h256) dispatch_lay(std::integral_constant<int, ai4k::LAY_AIT2_U2_512>{}, std::true_type{});
            else           dispatch_lay(std::integral_constant<int, ai4k::LAY_AIT2_U2_512>{}, std::false_type{});
        }
        CUDA_CHECK(cudaGetLastError());

        static std::atomic<bool> logged_ai4{false};
        if (!logged_ai4.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_INFO("[MOE-PREFILL-VAR] AI+ fused var-tile {128,64,32} gate+up+SwiGLU engaged (type=%s, K=%lld, F=%lld, T=%lld, h256_epi=%d)\n",
                ggml_type_name(w_gate->type), (long long) K, (long long) F, (long long) n_tok, fuse_h256 ? 1 : 0);
        }
        return 2;
    }

    // Pillar B: IQ4_XS fused gate+up+SwiGLU -> block-32 Q8_1 epilogue (only when a local Q4_K MUL_MAT_ID consumes glu)
    bool has_q4k_consumer = false;
    for (int j = i + 3; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * nd = cgraph->nodes[j];
        if (nd->op == GGML_OP_MUL_MAT_ID && nd->src[1] == glu && nd->src[0] != nullptr &&
            nd->src[0]->type == GGML_TYPE_Q4_K && is_local(*ctx, nd->src[0])) {
            has_q4k_consumer = true;
            break;
        }
    }
    ggml_cuda_pool_alloc<int8_t> in_xq_alloc(ctx->pool(), (size_t) n_tok * K);
    ggml_cuda_pool_alloc<float2> in_xds_alloc(ctx->pool(), (size_t) n_tok * (K >> 5));
    int8_t * in_xq  = in_xq_alloc.get();
    float2 * in_xds = in_xds_alloc.get();
    int8_t * out_xq = nullptr;
    float2 * out_xds = nullptr;
    bool fuse_q8_out = false;
    if (has_q4k_consumer) {
        std::lock_guard<std::mutex> lock(moe_pf_var::g_state_mu);
        auto & st = moe_pf_var::get_state_locked(*ctx);
        if (moe_pf_var::ensure_buf(ctx->device, st.retired, st.d_q8_xq,  st.q8_xq_cap,  (size_t) n_pairs * F,        false, stream) &&
            moe_pf_var::ensure_buf(ctx->device, st.retired, st.d_q8_xds, st.q8_xds_cap, (size_t) n_pairs * (F >> 5), false, stream)) {
            out_xq           = st.d_q8_xq;
            out_xds          = st.d_q8_xds;
            st.q8_epoch      = ctx->graph_epoch;
            st.q8_stream     = stream;
            st.q8_src_tensor = glu;
            st.q8_src_ptr    = glu->data;
            st.q8_rows       = (int) n_pairs;
            st.q8_K          = (int) F;
            st.q8_valid      = true;
            fuse_q8_out      = true;
        }
    }

    const dim3 qg((unsigned) (((K >> 5) + 7) / 8), (unsigned) std::min<int64_t>(n_tok, 65535));
    moe_pf_var::k_moe_var_quant_q8_1<false><<<qg, 256, 0, stream>>>((const float *) x->data, in_xq, in_xds, (int) K, (int) n_tok, false);

    const int z_blocks = (int) std::min<int64_t>(n_tok, 65535);
    moe_pf_var::k_moe_var_zero_skipped_f32<<<z_blocks, 256, 0, stream>>>(
        idm.hdr, (const char *) ids->data, ids->nb[0], ids->nb[1],
        (int) n_used, (int) n_tok, (int) n_expert, (int) F,
        (float *) glu->data, fuse_q8_out ? out_xq : nullptr, nullptr, 0, fuse_q8_out ? out_xds : nullptr);

    if (fuse_q8_out) {
        moe_pf_var::launch_iq4xs_gu_bucket<128, 1, true>(
            (const char *) w_gate->data, (const char *) w_up->data, in_xq, in_xds,
            (float *) glu->data, out_xq, out_xds, (int) F, (int) K, idm, idm.max_t128, ctx->device, stream);
        moe_pf_var::launch_iq4xs_gu_bucket<64, 2, true>(
            (const char *) w_gate->data, (const char *) w_up->data, in_xq, in_xds,
            (float *) glu->data, out_xq, out_xds, (int) F, (int) K, idm, idm.max_t64, ctx->device, stream);
        moe_pf_var::launch_iq4xs_gu_bucket<32, 3, true>(
            (const char *) w_gate->data, (const char *) w_up->data, in_xq, in_xds,
            (float *) glu->data, out_xq, out_xds, (int) F, (int) K, idm, idm.max_t32, ctx->device, stream);
    } else {
        moe_pf_var::launch_iq4xs_gu_bucket<128, 1, false>(
            (const char *) w_gate->data, (const char *) w_up->data, in_xq, in_xds,
            (float *) glu->data, nullptr, nullptr, (int) F, (int) K, idm, idm.max_t128, ctx->device, stream);
        moe_pf_var::launch_iq4xs_gu_bucket<64, 2, false>(
            (const char *) w_gate->data, (const char *) w_up->data, in_xq, in_xds,
            (float *) glu->data, nullptr, nullptr, (int) F, (int) K, idm, idm.max_t64, ctx->device, stream);
        moe_pf_var::launch_iq4xs_gu_bucket<32, 3, false>(
            (const char *) w_gate->data, (const char *) w_up->data, in_xq, in_xds,
            (float *) glu->data, nullptr, nullptr, (int) F, (int) K, idm, idm.max_t32, ctx->device, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    static std::atomic<bool> logged_iq4{false};
    if (!logged_iq4.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[MOE-PREFILL-VAR] IQ4_XS fused var-tile {128,64,32} gate+up+SwiGLU engaged (K=%lld, F=%lld, T=%lld, q8_epi=%d)\n",
            (long long) K, (long long) F, (long long) n_tok, fuse_q8_out ? 1 : 0);
    }
    return 2;
}

bool ggml_cuda_try_moe_prefill_var_id(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * dst,
        moe_prefill_var_is_local_fn is_local) {
    if (!ggml_cuda_moe_prefill_var_enabled() || dst == nullptr || dst->op != GGML_OP_MUL_MAT_ID ||
        dst->src[3] != nullptr) {
        return false;
    }
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * x   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    if (!w || !x || !ids) {
        return false;
    }
    static const bool ait5_optin_override = [] {
        const char * e1 = getenv("GGML_CUDA_AI5_LOWREG_ID");
        const char * e2 = getenv("GGML_CUDA_AI5_COOP128");
        return (e1 && *e1 && atoi(e1) != 0) || (e2 && *e2 && atoi(e2) != 0);
    }();
    const bool is_ai4 = ((w->type == GGML_TYPE_AIT5_U && !ait5_optin_override) ||
                         w->type == GGML_TYPE_AIT4_U || w->type == GGML_TYPE_AIT3_U ||
                         w->type == GGML_TYPE_AIT4_U2_512 || w->type == GGML_TYPE_AIT3_U2_512 ||
                         w->type == GGML_TYPE_AIT2_U2_512) && mpv_ai4_enabled();
    const bool is_q4k = (w->type == GGML_TYPE_Q4_K) && mpv_mmq_enabled();
    if (!is_ai4 && !is_q4k) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE ||
        ctx.curr_stream_no != 0 || ctx.scratch_borrowed ||
        !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }
    if (is_ai4 && (ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_DENSE_AI) || ggml_cuda_ai4_id_needs_sync(cc, w->type) ||
                   !ggml_cuda_ai4_supported(dst))) {
        return false;
    }

    const int64_t K        = w->ne[0];
    const int64_t M        = w->ne[1];
    const int64_t n_expert = w->ne[2];
    const int64_t ne11     = x->ne[1];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];

    if (w->ne[3] != 1 || x->ne[0] != K || x->ne[2] != n_tok || x->ne[3] != 1 ||
        n_tok < 64 || n_tok > INT32_MAX ||
        n_expert <= 0 || n_expert > moe_pf_var::MAX_EXPERTS || n_used <= 0 || n_used > 64 ||
        (ne11 != 1 && ne11 != n_used)) {
        return false;
    }
    if (K <= 0 || K > INT32_MAX || (K % 256) != 0 ||
        (ggml_ai4v2_rate(w->type) != 0 && (K % 512) != 0) ||
        M < 128 || M > INT32_MAX || (M % 128) != 0) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        ids->type != GGML_TYPE_I32 ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[0] != M || dst->ne[1] != n_used || dst->ne[2] != n_tok || dst->ne[3] != 1) {
        return false;
    }
    if (is_local != nullptr && (!is_local(ctx, w) || !is_local(ctx, x) || !is_local(ctx, ids) || !is_local(ctx, dst))) {
        return false;
    }
    if (!w->data || !x->data || !ids->data || !dst->data || ((uintptr_t) x->data & 15) != 0 ||
        (((uintptr_t) ids->data | ids->nb[0] | ids->nb[1]) & 3u) != 0u) {
        return false;
    }
    if (is_ai4 && ((((uintptr_t) w->data | w->nb[2]) & 15u) != 0u)) {
        return false;
    }
    if (is_q4k) {
        if (ggml_cuda_moe_few_rows(n_used, n_tok, n_expert)) {
            return false;
        }
        const size_t row_sz = ggml_row_size(GGML_TYPE_Q4_K, K);
        if (w->nb[0] != sizeof(block_q4_K) || w->nb[1] != row_sz || w->nb[2] < row_sz * (size_t) M ||
            ((((uintptr_t) w->data | w->nb[2]) & 3u) != 0u)) {
            return false;
        }
    }
    if (moe_pf_var::ranges_overlap(dst, w) || moe_pf_var::ranges_overlap(dst, x) ||
        moe_pf_var::ranges_overlap(dst, ids)) {
        return false;
    }

    const int64_t n_pairs = n_used * n_tok;
    const int64_t n_rows  = ne11 * n_tok;
    if (n_pairs <= 0 || n_pairs > INT32_MAX || n_rows <= 0 || n_rows > INT32_MAX) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    moe_pf_var::var_idmap idm{};
    bool route_hit = false;
    if (!moe_pf_var::build_or_reuse_route(
            ctx, ids, (int) n_used, (int) n_tok, (int) ne11, (int) n_expert,
            w->nb[2], 0, idm, route_hit)) {
        return false;
    }

    const int z_blocks = (int) std::min<int64_t>(n_tok, 65535);
    moe_pf_var::k_moe_var_zero_skipped_f32<<<z_blocks, 256, 0, stream>>>(
        idm.hdr, (const char *) ids->data, ids->nb[0], ids->nb[1],
        (int) n_used, (int) n_tok, (int) n_expert, (int) M,
        (float *) dst->data, nullptr, nullptr, 0, nullptr);

    if (is_ai4) {
        const int8_t * xq = nullptr;
        const float  * xs = nullptr;
        ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
        ggml_cuda_pool_alloc<float>  sa(ctx.pool());
        if (!ggml_cuda_prefill_ai4_take(ctx, x, n_rows, (int) K, /*xsh=*/1, /*variant=*/0, xq, xs)) {
            qa.alloc((size_t) n_rows * K);
            sa.alloc((size_t) n_rows * (K >> 8));
            rq4::launch_quantize_act((const float *) x->data, (int) K, qa.get(), sa.get(), (int) K, (int) n_rows, stream);
            xq = qa.get();
            xs = sa.get();
        }

        auto dispatch_dn = [&](auto lay_tag) {
            constexpr int LAY = decltype(lay_tag)::value;
            moe_pf_var::launch_ai4_dn_bucket<128, 3, LAY, 1, 1>(
                (const uint8_t *) w->data, xq, xs, (float *) dst->data,
                (int) M, (int) K, idm, idm.max_t128, ctx.device, stream);
            moe_pf_var::launch_ai4_dn_bucket<64, 2, LAY, 1, 2>(
                (const uint8_t *) w->data, xq, xs, (float *) dst->data,
                (int) M, (int) K, idm, idm.max_t64, ctx.device, stream);
            moe_pf_var::launch_ai4_dn_bucket<32, 2, LAY, 1, 3>(
                (const uint8_t *) w->data, xq, xs, (float *) dst->data,
                (int) M, (int) K, idm, idm.max_t32, ctx.device, stream);
        };
        if (w->type == GGML_TYPE_AIT5_U) {
            dispatch_dn(std::integral_constant<int, ai4k::LAY_AIT5_U>{});
        } else if (w->type == GGML_TYPE_AIT4_U) {
            dispatch_dn(std::integral_constant<int, ai4k::LAY_AIT4_U>{});
        } else if (w->type == GGML_TYPE_AIT3_U) {
            dispatch_dn(std::integral_constant<int, ai4k::LAY_AIT3_U>{});
        } else if (w->type == GGML_TYPE_AIT4_U2_512) {
            dispatch_dn(std::integral_constant<int, ai4k::LAY_AIT4_U2_512>{});
        } else if (w->type == GGML_TYPE_AIT3_U2_512) {
            dispatch_dn(std::integral_constant<int, ai4k::LAY_AIT3_U2_512>{});
        } else {
            dispatch_dn(std::integral_constant<int, ai4k::LAY_AIT2_U2_512>{});
        }
        CUDA_CHECK(cudaGetLastError());

        static std::atomic<bool> logged_dn{false};
        if (!logged_dn.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_INFO("[MOE-PREFILL-VAR] AI+ var-tile {128,64,32} down engaged (type=%s, K=%lld, M=%lld, T=%lld, route_hit=%d)\n",
                ggml_type_name(w->type), (long long) K, (long long) M, (long long) n_tok, route_hit ? 1 : 0);
        }
        return true;
    }

    // Pillar B2: Q4_K var-tile down_exps
    const int8_t * xq  = nullptr;
    const float2 * xds = nullptr;
    ggml_cuda_pool_alloc<int8_t> tmp_xq(ctx.pool());
    ggml_cuda_pool_alloc<float2> tmp_xds(ctx.pool());
    bool q8_hit = false;
    {
        std::lock_guard<std::mutex> lock(moe_pf_var::g_state_mu);
        auto & st = moe_pf_var::get_state_locked(ctx);
        if (st.q8_valid && st.q8_epoch == ctx.graph_epoch && st.q8_stream == stream &&
            st.q8_src_tensor == x && st.q8_src_ptr == x->data &&
            st.q8_rows == (int) n_rows && st.q8_K == (int) K) {
            xq          = st.d_q8_xq;
            xds         = st.d_q8_xds;
            st.q8_valid = false; // one-shot consume
            q8_hit      = true;
        }
    }
    if (!q8_hit) {
        tmp_xq.alloc((size_t) n_rows * K);
        tmp_xds.alloc((size_t) n_rows * (K >> 5));
        const dim3 qg((unsigned) (((K >> 5) + 7) / 8), (unsigned) std::min<int64_t>(n_rows, 65535));
        moe_pf_var::k_moe_var_quant_q8_1<true><<<qg, 256, 0, stream>>>((const float *) x->data, tmp_xq.get(), tmp_xds.get(), (int) K, (int) n_rows, ggml_cuda_mmq_qsum());
        xq  = tmp_xq.get();
        xds = tmp_xds.get();
    }

    moe_pf_var::launch_q4k_dn_bucket<128, 1>(
        (const char *) w->data, xq, xds, (float *) dst->data,
        (int) M, (int) K, idm, idm.max_t128, ctx.device, stream);
    moe_pf_var::launch_q4k_dn_bucket<64, 2>(
        (const char *) w->data, xq, xds, (float *) dst->data,
        (int) M, (int) K, idm, idm.max_t64, ctx.device, stream);
    moe_pf_var::launch_q4k_dn_bucket<32, 3>(
        (const char *) w->data, xq, xds, (float *) dst->data,
        (int) M, (int) K, idm, idm.max_t32, ctx.device, stream);
    CUDA_CHECK(cudaGetLastError());

    static std::atomic<bool> logged_q4k{false};
    if (!logged_q4k.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[MOE-PREFILL-VAR] Q4_K var-tile {128,64,32} down engaged (K=%lld, M=%lld, T=%lld, route_hit=%d, q8_hit=%d)\n",
            (long long) K, (long long) M, (long long) n_tok, route_hit ? 1 : 0, q8_hit ? 1 : 0);
    }
    return true;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_moe_route_get(ggml_backend_cuda_context & ctx, const ggml_tensor * ids, const int ne11, const int n_expert, ggml_cuda_moe_route & route) {
    moe_pf_var::var_idmap m{};
    bool hit = false;
    if (n_expert > moe_pf_var::MAX_EXPERTS ||
            !moe_pf_var::build_or_reuse_route(ctx, ids, (int) ids->ne[0], (int) ids->ne[1], ne11, n_expert, 0, 0, m, hit)) {
        return false;
    }
    route = { m.hdr, m.exps, m.off, m.rows, m.cols, { m.tiles128, m.tiles64, m.tiles32 }, { m.max_t128, m.max_t64, m.max_t32 } };
    return true;
}

void ggml_cuda_moe_route_zero_skipped(const ggml_cuda_moe_route & route, const ggml_tensor * ids, const int n_expert, const int m, float * y, cudaStream_t stream) {
    moe_pf_var::k_moe_var_zero_skipped_f32<<<(int) std::min<int64_t>(ids->ne[1], 65535), 256, 0, stream>>>(
        route.hdr, (const char *) ids->data, ids->nb[0], ids->nb[1], (int) ids->ne[0], (int) ids->ne[1], n_expert, m, y, nullptr, nullptr, 0, nullptr);
    CUDA_CHECK(cudaGetLastError());
}
