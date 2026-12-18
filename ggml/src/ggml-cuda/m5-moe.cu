// [M5-MOE] Mistral 5 Nano routed experts on CUDA (sm_80+, written for sm_86).
//
// Per route (token t, slot r, expert e = ids[r, t]):   y = down_e . act(up_e . x_t)      up 768 -> 4096, down 4096 -> 768
//   act(z) = relu(limit * tanh(z / limit))^2           limit = 16 (squared_relu_tanh_clamp_scale: a SOFT clamp, no gate matrix)
// The router, latent_down / latent_up, the shared expert and the residual stay graph ops. Maths: tests/m5_moe_ref.py.
//
// THREE MODES of GGML_OP_M5_MOE (ggml.h):
//   EXPERTS  one ticketed kernel: up + activation + Q8_1 requantisation of the 4096-vector, then down, for ALL routes of
//            any batch (up to 1024 routes) and for BOTH groups (hot and cold bucket of a layer) in ONE launch. MXFP4 weights; NVFP4 only with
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
// only up items increase: no deadlock whatever the grid size or the SM count (proof in m5-moe-kern.cuh). The completion counter
// is signalled with a release add and polled with an acquire load, both device scope. The counters are reset by a memset node in
// front of the launch. The same schedule is emulated in tests/m5_moe_ref.py (random interleavings, mutation checked).
//   up item   (route leader q, tile of 64 of the 4096 rows): dot of 64 expert rows against the Q8_1 of x for every token
//             that picked this expert, activation, Q8_1 of the 64 results (two 32-blocks) into the h buffer.
//   down item (route leader q, tile of 16 of the 768 rows): waits for the 64 up tiles of q, loads the Q8_1 h vectors of the
//             followers into shared memory, dots 16 expert rows, writes Y.
// DEDUPE: a route is a LEADER when no earlier route of the batch has the same (group, expert); the leader item serves all
// followers (every token that picked that expert, any number, in passes of 4 found by a warp-0 scan: no cap) with one read of the weights. Followers have no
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
#include "m5-moe-kern.cuh"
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

static int m5_fmt_of(enum ggml_type t, bool nvfp4_ok) {
    if (t == GGML_TYPE_MXFP4) { return M5_FMT_MXFP4; }
    if (t == GGML_TYPE_NVFP4 && nvfp4_ok) { return M5_FMT_NVFP4; }
    return -1;
}

__global__ void __launch_bounds__(M5_NTHR, 4)
k_m5_moe_fused(const m5_params P, const int phase) {
    __shared__ m5_smem S;
    m5_block_body(P, phase, S);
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
static std::atomic<bool>     g_m5_logged[GGML_CUDA_MAX_DEVICES][2]; // [device][0 = fused EXPERTS kernel, 1 = ACT / REDUCE composition]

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
    if (map != nullptr && (map->type != GGML_TYPE_F32 || !ggml_is_contiguous(map) || map->ne[1] != 1 || map->ne[2] != 1 || map->ne[3] != 1)) {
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
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || !ggml_m5_moe_valid(op)) {
        return false;            // shared validator first (sources, types, dims > 0, extents, dst shape; RPC graphs skip the constructors)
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
            if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
                    !ggml_is_contiguous(op)) {
                return false;
            }
            if (!m5_group_ok(x, op->src + 1, nv)) {
                return false;
            }
            if (op->src[6] != nullptr && (!m5_group_ok(x, op->src + 6, nv) || op->src[8]->ne[1] != op->src[3]->ne[1])) {
                return false;
            }
            // every route has its own Q8_1 h vector (F/32 blocks of 36 bytes) in the scratch; keep it bounded
            return (int64_t) op->ne[1] * op->ne[2] <= M5_MAX_ROUTES;
        }
        default:
            return false;
    }
}

// One line per device and kind, printed when the launch is ENQUEUED (or recorded into a CUDA graph capture, before it ever
// executes): it shows which path the graph took, it is not proof that the kernel ran. The tests count the EXPERTS line.
static void m5_log_engaged(const char * what, const ggml_tensor * dst, const int device) {
    const int kind = ggml_m5_moe_mode(dst) == GGML_M5_MOE_EXPERTS ? 0 : 1;
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    bool expected = false;
    if (!g_m5_logged[device][kind].compare_exchange_strong(expected, true)) {
        return;
    }
    if (kind == 0) {
        const ggml_tensor * u1 = dst->src[8];
        fprintf(stderr, "[M5-MOE] ENGAGED fused Nano expert kernel (LLAMA_M5_MOE_FUSED) device %d: EXPERTS enqueued, %d token(s) x %d routes, "
                        "group 0 %s%s%s, %s mode (LLAMA_M5_MOE_SPLIT=1 splits the launch, LLAMA_M5_MOE_NVFP4=1 allows NVFP4)\n",
                device, (int) dst->ne[2], (int) dst->ne[1], ggml_type_name(dst->src[3]->type),
                u1 ? ", group 1 " : "", u1 ? ggml_type_name(u1->type) : "", m5_split_mode() ? "split" : "single-launch");
    } else {
        fprintf(stderr, "[M5-MOE] ENGAGED Nano expert composition (LLAMA_M5_MOE_FUSED) device %d: first %s enqueued "
                        "(the matmuls stay mul_mat_id; prefill or a format the fused kernel does not take)\n", device, what);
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
        G.map_n = map ? (int) map->ne[0] : 0;                // one-dimensional (checked in supports)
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
    m5_log_engaged("experts", dst, ctx.device);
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
    m5_log_engaged("act", dst, ctx.device);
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
    m5_log_engaged("reduce", dst, ctx.device);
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
