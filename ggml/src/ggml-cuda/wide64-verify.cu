// Wide verify kernels (N = 17..64) for GGML_TYPE_AIT5V_U2_512 and the per-row-count CUDA graph cache, see wide64-verify.cuh.

#include "wide64-verify.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool     ggml_cuda_wide64_verify_enabled(void) { return false; }
bool     ggml_cuda_wide64_graph_enabled(void) { return false; }
uint64_t ggml_cuda_wide64_fire_count(int) { return 0; }
void     ggml_cuda_wide64_reset_fire_count(void) {}
void     ggml_cuda_wide64_graph_stats(struct ggml_cuda_wide64_graph_stats_t * out) {
    if (out) {
        *out = {};
    }
}
void     ggml_cuda_wide64_graph_clear(void) {}

void ggml_cuda_wide64_ait5v_mul_mat_raw(const uint8_t *, const int8_t *, const float *, const float *, float *, int64_t, int64_t,
        int64_t, int64_t, int, cudaStream_t) {
    GGML_ABORT("GGML_TYPE_AIT5V_U2_512 CUDA kernels require NVIDIA SM >= 8.0");
}

bool ggml_cuda_wide64_ait5v_verify_try(const uint8_t *, const int8_t *, const float *, const float *, float *, int64_t, int64_t,
        int64_t, int64_t, int, int, cudaStream_t) {
    return false;
}

#else // NVIDIA CUDA

#include "ait5v-kern.cuh"
#if !defined(GGML_WIDE64_STANDALONE)
#include "ait5v.cuh"
#endif

#define WIDE64_CUDA_CHECK(x)                                                                                    \
    do {                                                                                                        \
        const cudaError_t err_ = (x);                                                                           \
        if (err_ != cudaSuccess) {                                                                              \
            std::fprintf(stderr, "wide64: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(err_), __FILE__, __LINE__); \
            std::abort();                                                                                       \
        }                                                                                                       \
    } while (0)

#define WIDE64_REQUIRE(cond)                                                                    \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "wide64: requirement failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

namespace wide64_kern {

using namespace ait5v_kern;

// NT n8 tiles per token group, NH token groups of 4 warps that share one staged weight block
template <int NT, int NH>
struct wide_cfg {
    static constexpr int THREADS  = 128 * NH;
    static constexpr int MIN_CTAS = NH == 2 ? 2 : NT == 1 ? 6 : NT == 2 ? 5 : 4;
    static constexpr int RING_B   = 2 * BLK_B;
    static constexpr int RED_B    = NH * 3 * NT * 128 * (int) sizeof(float); // partials of K-warps 1..3 per group
    static constexpr int SMEM_B   = RING_B > RED_B ? RING_B : RED_B;
};

// One CTA per 16-row slab. Warp w: K role w & 3 (H256 (w & 3) >> 1, groups 0..3 or 4..7 of it, exactly as the warps of
// k_ait5v_verify_imma), tokens (w >> 2) * NT * 8 + 0 .. NT * 8 - 1.
template <int NT, int NH, bool USE_U8_MMA>
static __global__ void __launch_bounds__(wide_cfg<NT, NH>::THREADS, wide_cfg<NT, NH>::MIN_CTAS) k_wide64_verify(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy,
        int M,
        int N,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NT >= 1 && NT <= 4 && (NH == 1 || NH == 2), "1..4 n8 tiles, 1 or 2 token groups");
    using cfg = wide_cfg<NT, NH>;

    const int slab = blockIdx.x;
    if (slab * 16 >= M) {
        return;
    }

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int kw       = warp & 3;
    const int nh       = warp >> 2;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int n_blk    = K >> 9;
    const int n_h256   = K >> 8;
    const int col_base = nh * (NT * 8);
    const uint8_t * slab_ptr = W + (int64_t) slab * n_blk * BLK_B;

    // double-buffered raw block ring, reused for the cross-warp reduction at the end
    __shared__ __align__(16) uint8_t s_mem[cfg::SMEM_B];

    const uint32_t k0_t   = c_k0[t];
    const uint32_t k1_t   = c_k1[t];
    const uint32_t perm_t = 0x1234u + 0x1111u * (uint32_t) t;
    constexpr float neg_c = neg_centre_eff<3, USE_U8_MMA>();
    // weights are read once per step; keep the activations (re-read by every slab) in L2 instead
    const uint64_t pol = l2_evict_first_pol();

    auto stage = [&](int buf, int blk) {
        const uint32_t  sm  = (uint32_t) __cvta_generic_to_shared(s_mem + buf * BLK_B);
        const uint8_t * src = slab_ptr + (int64_t) blk * BLK_B;
        for (int i = tid; i < BLK_B / 16; i += cfg::THREADS) {
            cp_async_cg16_ef(sm + (uint32_t) (i * 16), src + i * 16, pol);
        }
    };

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int h256   = kw >> 1;
    const int sub    = kw & 1;
    const int g_base = h256 * 8 + sub * 4;

    int buf = 0;
    if (n_blk > 0) {
        stage(0, 0);
        cp_async_commit();
    }

    for (int blk = 0; blk < n_blk; ++blk) {
        cp_async_wait<0>();
        __syncthreads();
        if (blk + 1 < n_blk) {
            stage(buf ^ 1, blk + 1);
            cp_async_commit();
        }

        const uint8_t  * cur = s_mem + buf * BLK_B;
        const __half   * sd  = reinterpret_cast<const __half *>(cur + SC_OFF);
        const uint32_t * cw0 = reinterpret_cast<const uint32_t *>(cur + CW_OFF) + g * 32;
        const uint32_t * cw1 = cw0 + 8 * 32;
        const uint32_t * fw0 = reinterpret_cast<const uint32_t *>(cur + FW_OFF) + g * 48;
        const uint32_t * fw1 = fw0 + 8 * 48;

        const float d_lo = __half2float(sd[g]);
        const float d_hi = __half2float(sd[g + 8]);

        uint32_t wp0 = cw0[(g_base * 2 - 1) & 31];
        uint32_t wp1 = cw1[(g_base * 2 - 1) & 31];

        // 4 MMAs = 128 products per H256 quarter, |sum| <= 2^22: the float-bias I2F below is exact
        int c_int[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            c_int[nt][0] = 0x4B400000; c_int[nt][1] = 0x4B400000; c_int[nt][2] = 0x4B400000; c_int[nt][3] = 0x4B400000;
        }

#pragma unroll 2
        for (int j_loc = 0; j_loc < 4; ++j_loc) {
            const int grp = g_base + j_loc;
            const uint32_t w0_a = cw0[grp * 2 + 0], w0_b = cw0[grp * 2 + 1];
            const uint32_t w1_a = cw1[grp * 2 + 0], w1_b = cw1[grp * 2 + 1];
            uint32_t f0_lo, f0_hi, f1_lo, f1_hi;
            unpack_fine_pair_sh3(fw0[grp * 3 + 0], fw0[grp * 3 + 1], fw0[grp * 3 + 2], t, f0_lo, f0_hi);
            unpack_fine_pair_sh3(fw1[grp * 3 + 0], fw1[grp * 3 + 1], fw1[grp * 3 + 2], t, f1_lo, f1_hi);

            uint32_t a[4];
            a[0] = decode_q4<3, USE_U8_MMA>(wp0,  w0_a, perm_t, k0_t, k1_t, f0_lo);
            a[1] = decode_q4<3, USE_U8_MMA>(wp1,  w1_a, perm_t, k0_t, k1_t, f1_lo);
            a[2] = decode_q4<3, USE_U8_MMA>(w0_a, w0_b, perm_t, k0_t, k1_t, f0_hi);
            a[3] = decode_q4<3, USE_U8_MMA>(w1_a, w1_b, perm_t, k0_t, k1_t, f1_hi);
            wp0 = w0_b;
            wp1 = w1_b;

            const int k_off = blk * 512 + grp * 32;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (col_base + nt * 8 >= N) {
                    continue; // warp-uniform: the whole tile is past N and its columns are never written
                }
                const int tok = col_base + nt * 8 + g;
                uint32_t b0 = 0u, b1 = 0u;
                if (tok < N) {
                    const uint32_t * xp = reinterpret_cast<const uint32_t *>(Xq + (int64_t) tok * K + k_off);
                    b0 = __ldg(xp + t);
                    b1 = __ldg(xp + 4 + t);
                }
                mma_m16n8k32<USE_U8_MMA>(c_int[nt], a, b0, b1);
            }
        }

        const int h_idx = blk * 2 + h256;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col0 = col_base + nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < N) {
                const float xd0 = __ldg(Xd + (int64_t) col0 * n_h256 + h_idx);
                const float c0  = (sub == 0) ? (__ldg(Xs + (int64_t) col0 * n_h256 + h_idx) * neg_c) : 0.0f;
                acc[nt][0] = fmaf(d_lo, fmaf(__fsub_rn(__int_as_float(c_int[nt][0]), 12582912.0f), xd0, c0), acc[nt][0]);
                acc[nt][2] = fmaf(d_hi, fmaf(__fsub_rn(__int_as_float(c_int[nt][2]), 12582912.0f), xd0, c0), acc[nt][2]);
            }
            if (col1 < N) {
                const float xd1 = __ldg(Xd + (int64_t) col1 * n_h256 + h_idx);
                const float c1  = (sub == 0) ? (__ldg(Xs + (int64_t) col1 * n_h256 + h_idx) * neg_c) : 0.0f;
                acc[nt][1] = fmaf(d_lo, fmaf(__fsub_rn(__int_as_float(c_int[nt][1]), 12582912.0f), xd1, c1), acc[nt][1]);
                acc[nt][3] = fmaf(d_hi, fmaf(__fsub_rn(__int_as_float(c_int[nt][3]), 12582912.0f), xd1, c1), acc[nt][3]);
            }
        }
        buf ^= 1;
    }

    // ((w0 + w1) + w2) + w3 per token group, the order of k_ait5v_verify_imma; K-warp 0 keeps its partial in registers
    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_mem);
    constexpr int PART = NT * 128;
    if (kw != 0) {
        float * dst = s_red + (nh * 3 + kw - 1) * PART;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            *reinterpret_cast<float4 *>(dst + nt * 128 + lane * 4) = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
        }
    }
    __syncthreads();
    if (kw == 0) {
        const float * src = s_red + nh * 3 * PART;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int base = nt * 128 + lane * 4;
            const float4 p1 = *reinterpret_cast<const float4 *>(src + base);
            const float4 p2 = *reinterpret_cast<const float4 *>(src + PART + base);
            const float4 p3 = *reinterpret_cast<const float4 *>(src + 2 * PART + base);
            const float r0 = acc[nt][0] + p1.x + p2.x + p3.x;
            const float r1 = acc[nt][1] + p1.y + p2.y + p3.y;
            const float r2 = acc[nt][2] + p1.z + p2.z + p3.z;
            const float r3 = acc[nt][3] + p1.w + p2.w + p3.w;
            const int col0 = col_base + nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < N) {
                Y[(int64_t) col0 * ldy + slab * 16 + g]     = r0;
                Y[(int64_t) col0 * ldy + slab * 16 + g + 8] = r2;
            }
            if (col1 < N) {
                Y[(int64_t) col1 * ldy + slab * 16 + g]     = r1;
                Y[(int64_t) col1 * ldy + slab * 16 + g + 8] = r3;
            }
        }
    }
#else
    (void)W; (void)Xq; (void)Xd; (void)Xs; (void)Y; (void)ldy; (void)M; (void)N; (void)K;
#endif
}

struct launch_args {
    const uint8_t * W;
    const int8_t  * Xq;
    const float   * Xd;
    const float   * Xs;
    float         * Y;
    int64_t M, N, K, ldy;
    cudaStream_t stream;
};

template <int NT, int NH, bool USE_U8_MMA>
static void launch_one(const launch_args & a, bool prepare_only) {
    using cfg = wide_cfg<NT, NH>;
    static std::atomic<uint32_t> carveout_done{0};
    set_l1_preserving_carveout(k_wide64_verify<NT, NH, USE_U8_MMA>, cfg::THREADS, carveout_done);
    if (prepare_only) {
        return;
    }
    k_wide64_verify<NT, NH, USE_U8_MMA><<<(unsigned) (a.M / 16), cfg::THREADS, 0, a.stream>>>(
        a.W, a.Xq, a.Xd, a.Xs, a.Y, a.ldy, (int) a.M, (int) a.N, (int) a.K);
}

template <int NT, int NH>
static void launch_shape(const launch_args & a, int mode, bool prepare_only) {
    if (mode == 0) {
        launch_one<NT, NH, true>(a, prepare_only);
    } else {
        launch_one<NT, NH, false>(a, prepare_only);
    }
}

// prepare_only: set the kernel attributes outside of any stream capture
static void launch_wide(const launch_args & a, int mode, bool prepare_only) {
#if defined(GGML_WIDE64_STANDALONE)
    if (a.N <= 8) {
        launch_shape<1, 1>(a, mode, prepare_only);
        return;
    }
    if (a.N <= 16) {
        launch_shape<2, 1>(a, mode, prepare_only);
        return;
    }
#endif
    if (a.N <= 24) {
        launch_shape<3, 1>(a, mode, prepare_only);
    } else if (a.N <= 32) {
        launch_shape<4, 1>(a, mode, prepare_only);
    } else if (a.N <= 48) {
        launch_shape<3, 2>(a, mode, prepare_only);
    } else {
        launch_shape<4, 2>(a, mode, prepare_only);
    }
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

static std::atomic<uint64_t> g_fire[65];

static void count_fire(int64_t N) {
    if (N >= 1 && N <= 64) {
        g_fire[N].fetch_add(1, std::memory_order_relaxed);
    }
}

static bool env_flag(const char * name, bool def) {
    const char * e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return def;
    }
    return std::atoi(e) != 0;
}

static bool device_is_ampere_plus(int device) {
    static std::atomic<int8_t> known[64];
    if (device >= 0 && device < 64) {
        const int8_t v = known[device].load(std::memory_order_relaxed);
        if (v != 0) {
            return v > 0;
        }
    }
    int major = 0;
    const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major >= 8;
    if (device >= 0 && device < 64) {
        known[device].store(ok ? 1 : -1, std::memory_order_relaxed);
    }
    return ok;
}

// the cache of verify_try; never destroyed, so no graph is torn down after the CUDA runtime unloads at exit
static wide64_graph_cache & global_cache() {
    static wide64_graph_cache * c = new wide64_graph_cache(1, 64);
    return *c;
}

} // namespace wide64_kern

//
// graph cache
//

size_t wide64_graph_cache::key_hash::operator()(const key_t & k) const {
    uint64_t h = wide64_kern::mix64(k.tag ^ 0x9e3779b97f4a7c15ull);
    h = wide64_kern::mix64(h ^ (uint64_t) reinterpret_cast<uintptr_t>(k.stream));
    h = wide64_kern::mix64(h ^ (((uint64_t) (uint32_t) k.device << 32) | (uint32_t) k.row_bucket));
    return (size_t) h;
}

wide64_graph_cache::wide64_graph_cache(int32_t row_step_, size_t max_graphs_)
    : row_step(std::max(1, row_step_)), max_graphs(std::max<size_t>(1, max_graphs_)) {}

wide64_graph_cache::~wide64_graph_cache() {
    clear();
}

void wide64_graph_cache::set_enabled(bool v) {
    std::lock_guard<std::mutex> lk(mtx);
    on = v;
}

bool wide64_graph_cache::enabled() const {
    std::lock_guard<std::mutex> lk(mtx);
    return on;
}

void wide64_graph_cache::evict_lru_locked() {
    auto lru = graphs.end();
    for (auto it = graphs.begin(); it != graphs.end(); ++it) {
        if (lru == graphs.end() || it->second.last_use < lru->second.last_use) {
            lru = it;
        }
    }
    if (lru != graphs.end()) {
        (void) cudaGraphExecDestroy(lru->second.exec);
        graphs.erase(lru);
        st.evictions++;
    }
}

cudaError_t wide64_graph_cache::replay_or_capture(int device, cudaStream_t stream, uint64_t tag, int32_t rows,
        const std::function<void()> & launch) {
    auto direct = [&]() {
        launch();
        return cudaGetLastError();
    };

    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    bool capturing = false;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess) {
        (void) cudaGetLastError();
        capturing = true; // cannot tell: do not nest a capture
    } else {
        capturing = cs != cudaStreamCaptureStatusNone;
    }

    const key_t key = { device, stream, tag, (std::max(rows, 0) + row_step - 1) / row_step };
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (!on || capturing) {
            st.direct++;
        } else {
            auto it = graphs.find(key);
            if (it != graphs.end()) {
                it->second.last_use = ++clock;
                st.hits++;
                // under the lock: an eviction by another thread cannot destroy the exec while it is being launched
                return cudaGraphLaunch(it->second.exec, stream);
            }
        }
    }
    if (!on || capturing) {
        return direct();
    }

    // miss: capture outside the lock (other streams may replay meanwhile); the kernels run when the graph is launched
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err == cudaSuccess) {
        launch();
        const cudaError_t err_launch = cudaGetLastError();
        err = cudaStreamEndCapture(stream, &graph);
        if (err == cudaSuccess && err_launch != cudaSuccess) {
            err = err_launch;
        }
    }
    cudaGraphExec_t exec = nullptr;
    if (err == cudaSuccess && graph != nullptr) {
        err = cudaGraphInstantiateWithFlags(&exec, graph, 0);
    }
    if (graph != nullptr) {
        (void) cudaGraphDestroy(graph);
    }
    if (err != cudaSuccess || exec == nullptr) {
        // e.g. cudaErrorMemoryAllocation from the instantiate: run eagerly now, try to capture again next time
        (void) cudaGetLastError();
        if (exec != nullptr) {
            (void) cudaGraphExecDestroy(exec);
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            st.fallbacks++;
        }
        return direct();
    }

    err = cudaGraphLaunch(exec, stream);
    std::lock_guard<std::mutex> lk(mtx);
    st.captures++;
    if (graphs.find(key) != graphs.end()) {
        // another thread stored this key meanwhile; an in-flight exec is freed when its launch completes
        (void) cudaGraphExecDestroy(exec);
    } else {
        if (graphs.size() >= max_graphs) {
            evict_lru_locked();
        }
        graphs.emplace(key, entry_t{ exec, ++clock });
    }
    st.live_graphs = graphs.size();
    return err;
}

void wide64_graph_cache::invalidate_tag(uint64_t tag) {
    std::lock_guard<std::mutex> lk(mtx);
    for (auto it = graphs.begin(); it != graphs.end();) {
        if (it->first.tag == tag) {
            (void) cudaGraphExecDestroy(it->second.exec);
            it = graphs.erase(it);
        } else {
            ++it;
        }
    }
    st.live_graphs = graphs.size();
}

void wide64_graph_cache::clear() {
    std::lock_guard<std::mutex> lk(mtx);
    for (auto & kv : graphs) {
        (void) cudaGraphExecDestroy(kv.second.exec);
    }
    graphs.clear();
    st.live_graphs = 0;
}

wide64_graph_cache::stats_t wide64_graph_cache::stats() const {
    std::lock_guard<std::mutex> lk(mtx);
    stats_t s = st;
    s.live_graphs = graphs.size();
    return s;
}

//
// exported
//

bool ggml_cuda_wide64_verify_enabled(void) {
    // explicit GGML_CUDA_WIDE64_VERIFY wins (0 = off, nonzero = on); unset follows LLAMA_SPEC_WIDE64 (unset = off)
    static const bool v = [] {
        const char * e = std::getenv("GGML_CUDA_WIDE64_VERIFY");
        if (e != nullptr && e[0] != '\0') {
            return std::atoi(e) != 0;
        }
        return wide64_kern::env_flag("LLAMA_SPEC_WIDE64", false);
    }();
    return v;
}

bool ggml_cuda_wide64_graph_enabled(void) {
    static const bool v = wide64_kern::env_flag("GGML_CUDA_WIDE64_GRAPH", false);
    return v;
}

uint64_t ggml_cuda_wide64_fire_count(int n) {
    if (n > 64) {
        return 0;
    }
    if (n >= 1) {
        return wide64_kern::g_fire[n].load(std::memory_order_relaxed);
    }
    uint64_t s = 0;
    for (int i = 1; i <= 64; ++i) {
        s += wide64_kern::g_fire[i].load(std::memory_order_relaxed);
    }
    return s;
}

void ggml_cuda_wide64_reset_fire_count(void) {
    for (int i = 0; i <= 64; ++i) {
        wide64_kern::g_fire[i].store(0, std::memory_order_relaxed);
    }
}

void ggml_cuda_wide64_graph_stats(struct ggml_cuda_wide64_graph_stats_t * out) {
    if (out == nullptr) {
        return;
    }
    const wide64_graph_cache::stats_t s = wide64_kern::global_cache().stats();
    out->hits        = s.hits;
    out->captures    = s.captures;
    out->fallbacks   = s.fallbacks;
    out->evictions   = s.evictions;
    out->live_graphs = s.live_graphs;
    out->direct      = s.direct;
}

void ggml_cuda_wide64_graph_clear(void) {
    wide64_kern::global_cache().clear();
}

void ggml_cuda_wide64_ait5v_mul_mat_raw(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    WIDE64_REQUIRE(N <= 64 && (M % 16) == 0 && (K % 512) == 0 && M <= INT_MAX && K <= INT_MAX && (mode == 0 || mode == 1));
    wide64_kern::count_fire(N);
#if !defined(GGML_WIDE64_STANDALONE)
    if (N <= 16) {
        ggml_cuda_ait5v_mul_mat_raw(W, Xq, Xd, Xs, Y, M, N, K, ldy, mode, stream);
        return;
    }
#endif
    const wide64_kern::launch_args a = { W, Xq, Xd, Xs, Y, M, N, K, ldy, stream };
    wide64_kern::launch_wide(a, mode, false);
    WIDE64_CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_wide64_ait5v_verify_try(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, int device, cudaStream_t stream) {
    if (!ggml_cuda_wide64_verify_enabled()) {
        return false;
    }
    if (N < 17 || N > 64 || M <= 0 || (M % 16) != 0 || M > INT_MAX || K <= 0 || (K % 512) != 0 || K > INT_MAX ||
            ldy < M || (mode != 0 && mode != 1)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u || (reinterpret_cast<uintptr_t>(Xq) & 3u) != 0u) {
        return false;
    }
    if (!wide64_kern::device_is_ampere_plus(device)) {
        return false;
    }

    const wide64_kern::launch_args a = { W, Xq, Xd, Xs, Y, M, N, K, ldy, stream };
    wide64_kern::launch_wide(a, mode, true);
    if (ggml_cuda_wide64_graph_enabled()) {
        uint64_t tag = wide64_kern::mix64(reinterpret_cast<uintptr_t>(W));
        tag = wide64_kern::mix64(tag ^ reinterpret_cast<uintptr_t>(Xq));
        tag = wide64_kern::mix64(tag ^ reinterpret_cast<uintptr_t>(Xd));
        tag = wide64_kern::mix64(tag ^ reinterpret_cast<uintptr_t>(Xs));
        tag = wide64_kern::mix64(tag ^ reinterpret_cast<uintptr_t>(Y));
        tag = wide64_kern::mix64(tag ^ (uint64_t) M ^ ((uint64_t) K << 32));
        tag = wide64_kern::mix64(tag ^ (uint64_t) ldy ^ ((uint64_t) mode << 62));
        WIDE64_CUDA_CHECK(wide64_kern::global_cache().replay_or_capture(device, stream, tag, (int32_t) N,
                [&]() { wide64_kern::launch_wide(a, mode, false); }));
    } else {
        wide64_kern::launch_wide(a, mode, false);
        WIDE64_CUDA_CHECK(cudaGetLastError());
    }
    wide64_kern::count_fire(N);
    return true;
}

#endif // NVIDIA CUDA
