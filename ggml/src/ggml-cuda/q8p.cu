// [Q8P] Bit-identical row-local planar Q8_0 decode GEMV, fused T=1 MMVQ, zero-copy planar prefill (MMQ + cuBLAS
// dequant), centralized eligibility with G1 compatibility, and pointer-range per-device registry (GGML_CUDA_Q8P=1).

#include "q8p.cuh"
#include "amp-q8s.cuh"
#include "q8a16.cuh"
#include "gdn-gates-q4p.cuh"
#include "gdn-gates-fast.cuh"
#include "bf16-det.cuh"
#include "dflash2-sel.cuh"
#include "head2.cuh"
#include "head-topk.cuh"
#include "hc-q8-exact.cuh"
#include "nk-dense-tc.cuh"
#include "ggml-impl.h"
#include "ggml-nano-q8mv.h"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "q8p-kern.cuh"
#include "mmq.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

bool ggml_cuda_q8p_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_Q8P");
        return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
    }();
    return on;
#endif
}

static bool q8p_env_nonzero(const char * name) {
    const char * e = getenv(name);
    return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
}

// GGML_CUDA_Q8P_GDNG_KEEP=1 (default 0, opt-in): the Q8P repack skips the GDN gate matrices whenever the Q4P GDN gate kernel is
// on, not only when GGML_CUDA_Q4P_GDNG is set explicitly. GGML_CUDA_GDNG_FAST on implies it. Off = the pre-switch behaviour.
static bool q8p_gdng_keep_plain() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_Q8P_GDNG_KEEP");
        const bool keep = (e != nullptr && e[0] != '\0' && atoi(e) != 0) || ggml_cuda_gdng_fast_enabled();
        if (keep) {
            GGML_LOG_INFO("ENGAGED GGML_CUDA_Q8P_GDNG_KEEP: Q8P repack leaves the GDN gate matrices plain (GDNG_FAST=%d)\n",
                          ggml_cuda_gdng_fast_mode());
        }
        return keep;
    }();
    return on;
}

const char * ggml_cuda_q8p_excl_name(ggml_cuda_q8p_excl reason) {
    switch (reason) {
        case GGML_CUDA_Q8P_ELIGIBLE:           return "eligible";
        case GGML_CUDA_Q8P_EXCL_SWITCH_OFF:    return "switch_off";
        case GGML_CUDA_Q8P_EXCL_NON_CUDA:      return "non_cuda_or_non_weights";
        case GGML_CUDA_Q8P_EXCL_ARCH:          return "unsupported_arch";
        case GGML_CUDA_Q8P_EXCL_VIEW_OR_OP:    return "view_or_non_leaf";
        case GGML_CUDA_Q8P_EXCL_DIMS_3D:       return "dims_3d";
        case GGML_CUDA_Q8P_EXCL_ALIGN_OR_SHAPE:return "align_or_shape";
        case GGML_CUDA_Q8P_EXCL_EMBEDDING:     return "embedding";
        case GGML_CUDA_Q8P_EXCL_HEAD_CLAIMED:  return "head_claimed";
        case GGML_CUDA_Q8P_EXCL_G1_HC:         return "g1_hc_compat";
        case GGML_CUDA_Q8P_EXCL_G1_GDNG:       return "g1_gdng_compat";
        case GGML_CUDA_Q8P_EXCL_BF16_DET:      return "bf16_det";
        default:                               return "unknown";
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

struct q8p_entry {
    uintptr_t             base_ptr;
    size_t                nbytes;
    ggml_backend_buffer_t buffer;
    int                   device;
    int64_t               nb;        // blocks per row (K / 32, nb % 8 == 0)
    int64_t               nrows;     // total rows across ne[1] * ne[2] * ne[3]
    size_t                row_bytes; // 34 * nb
};

std::mutex                                  g_q8p_mu;
std::map<uintptr_t, q8p_entry>              g_q8p_reg[GGML_CUDA_MAX_DEVICES];
std::atomic<uintptr_t>                      g_q8p_lo_ptr[GGML_CUDA_MAX_DEVICES];
std::atomic<uintptr_t>                      g_q8p_hi_ptr[GGML_CUDA_MAX_DEVICES];
std::atomic<int64_t>                        g_q8p_active_count{0};
std::atomic<uint64_t>                       g_q8p_generation{0};
std::atomic<int64_t>                        g_q8p_decode_launches{0};
std::atomic<int64_t>                        g_q8p_fused_t1_launches{0};
std::atomic<int64_t>                        g_q8p_mmq_launches{0};
std::atomic<int64_t>                        g_q8p_dequant_launches{0};
std::atomic<int64_t>                        g_q8p_classify_locks{0};
std::atomic<int64_t>                        g_q4f_q8p_nospill_launches{0};

constexpr size_t Q8P_SMEM_ROW_MAX = 45056; // 44 KiB <= 48 KiB default SMEM per CTA (K <= 42240)

static const ggml_tensor * q8p_root_tensor(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static int q8p_tensor_device(const ggml_tensor * t) {
    if (t == nullptr) {
        return -1;
    }
    const ggml_tensor * root = q8p_root_tensor(t);
    ggml_backend_buffer_t buf = root->buffer != nullptr ? root->buffer : t->buffer;
    if (buf != nullptr) {
        return ggml_cuda_q8p_buffer_device(buf);
    }
    return ggml_cuda_get_device();
}

// Caller holds g_q8p_mu. Maintains a lock-free [lo, hi) address envelope per device so
// pointers outside the registered planar span avoid acquiring g_q8p_mu. Pointers inside [lo, hi)
// (including gaps between disjoint planar buffers) still acquire g_q8p_mu and are counted in g_q8p_classify_locks.
static void q8p_update_bounds_locked(const int dev) {
    const auto & m = g_q8p_reg[dev];
    if (m.empty()) {
        g_q8p_hi_ptr[dev].store(0, std::memory_order_release);
        g_q8p_lo_ptr[dev].store(0, std::memory_order_release);
        return;
    }
    const uintptr_t lo = m.begin()->second.base_ptr;
    uintptr_t hi = 0;
    for (const auto & kv : m) {
        const uintptr_t end = kv.second.base_ptr + kv.second.nbytes;
        if (end > hi) {
            hi = end;
        }
    }
    const uintptr_t prev_hi = g_q8p_hi_ptr[dev].load(std::memory_order_relaxed);
    const uintptr_t prev_lo = g_q8p_lo_ptr[dev].load(std::memory_order_relaxed);
    if (prev_hi == 0 || lo < prev_lo) {
        g_q8p_lo_ptr[dev].store(lo, std::memory_order_release);
        g_q8p_hi_ptr[dev].store(hi, std::memory_order_release);
    } else {
        g_q8p_hi_ptr[dev].store(hi, std::memory_order_release);
        g_q8p_lo_ptr[dev].store(lo, std::memory_order_release);
    }
}

static inline bool q8p_ptr_maybe_in_range(const int dev, const uintptr_t ptr) {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES || ptr == 0) {
        return false;
    }
    const uintptr_t hi = g_q8p_hi_ptr[dev].load(std::memory_order_acquire);
    if (hi == 0 || ptr >= hi) {
        return false;
    }
    const uintptr_t lo = g_q8p_lo_ptr[dev].load(std::memory_order_acquire);
    return ptr >= lo;
}

// Caller holds g_q8p_mu.
static const q8p_entry * q8p_find_locked(const int dev, const uintptr_t ptr) {
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES || ptr == 0) {
        return nullptr;
    }
    const auto & m = g_q8p_reg[dev];
    if (m.empty()) {
        return nullptr;
    }
    auto it = m.upper_bound(ptr);
    if (it == m.begin()) {
        return nullptr;
    }
    --it;
    const q8p_entry & e = it->second;
    if (ptr >= e.base_ptr && ptr < e.base_ptr + e.nbytes) {
        return &e;
    }
    return nullptr;
}

static dim3 q8p_row_grid(const int64_t nrows) {
    constexpr int64_t max_x = 65535;
    if (nrows <= max_x) {
        return dim3((uint32_t) nrows, 1, 1);
    }
    const int64_t gy = (nrows + max_x - 1) / max_x;
    return dim3((uint32_t) max_x, (uint32_t) gy, 1);
}

static void q8p_pack_buffer_device(char * data, const int64_t nrows, const int nb, const size_t row_bytes, cudaStream_t stream) {
    if (row_bytes <= Q8P_SMEM_ROW_MAX) {
        k_q8p_pack_rows_smem<<<q8p_row_grid(nrows), 256, row_bytes, stream>>>(data, nrows, nb, (int64_t) row_bytes);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int64_t chunk_rows = std::max<int64_t>(1, std::min<int64_t>(nrows, (int64_t) ((16u << 20) / row_bytes)));
    char * tmp = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp, (size_t) chunk_rows * row_bytes));
    for (int64_t r0 = 0; r0 < nrows; r0 += chunk_rows) {
        const int64_t rn = std::min<int64_t>(chunk_rows, nrows - r0);
        char * dst = data + (size_t) r0 * row_bytes;
        CUDA_CHECK(cudaMemcpyAsync(tmp, dst, (size_t) rn * row_bytes, cudaMemcpyDeviceToDevice, stream));
        k_q8p_pack_rows_oop<<<q8p_row_grid(rn), 256, 0, stream>>>(tmp, dst, rn, nb, (int64_t) row_bytes);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
}

static void q8p_unpack_buffer_device(char * data, const int64_t nrows, const int nb, const size_t row_bytes, cudaStream_t stream) {
    if (row_bytes <= Q8P_SMEM_ROW_MAX) {
        k_q8p_unpack_rows_smem<<<q8p_row_grid(nrows), 256, row_bytes, stream>>>(data, nrows, nb, (int64_t) row_bytes);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int64_t chunk_rows = std::max<int64_t>(1, std::min<int64_t>(nrows, (int64_t) ((16u << 20) / row_bytes)));
    char * tmp = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp, (size_t) chunk_rows * row_bytes));
    for (int64_t r0 = 0; r0 < nrows; r0 += chunk_rows) {
        const int64_t rn = std::min<int64_t>(chunk_rows, nrows - r0);
        char * dst = data + (size_t) r0 * row_bytes;
        CUDA_CHECK(cudaMemcpyAsync(tmp, dst, (size_t) rn * row_bytes, cudaMemcpyDeviceToDevice, stream));
        k_q8p_unpack_rows_oop<<<q8p_row_grid(rn), 256, 0, stream>>>(tmp, dst, rn, nb, (int64_t) row_bytes);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
}

static bool q8p_name_is_hc_down_inject(const char * name) {
    return name != nullptr && strstr(name, "hc_") != nullptr && strstr(name, "_down_inject") != nullptr;
}

static bool q8p_name_is_hc_any_proj(const char * name) {
    if (name == nullptr || strstr(name, "hc_") == nullptr) {
        return false;
    }
    return strstr(name, "_down") != nullptr || strstr(name, "_inject") != nullptr || strstr(name, "_up") != nullptr;
}

static bool q8p_name_is_gdn_gates(const char * name) {
    if (name == nullptr) {
        return false;
    }
    return strstr(name, "ssm_beta_alpha") != nullptr ||
           strstr(name, "ssm_alpha") != nullptr ||
           strstr(name, "ssm_beta") != nullptr;
}

static bool q8p_name_is_output_head(const char * name) {
    return name != nullptr && (strcmp(name, "output.weight") == 0 || strstr(name, "shared_head.head") != nullptr);
}

template <int T, int RW, int NW, int HOIST, int MIN_BLKS>
static void q8p_launch_one(q8a16_args & a, const int nb, cudaStream_t stream) {
    uint32_t blk = 0;
    for (int k = 0; k < a.n; ++k) {
        blk += (uint32_t) ((a.nrows[k] + RW * NW - 1) / (RW * NW));
        a.blk_end[k] = blk;
    }
    k_q8p_mmv<T, RW, NW, HOIST, MIN_BLKS><<<blk, 32 * NW, 0, stream>>>(a, nb);
}

template <int T>
static void q8p_set_l1_carveout_t() {
    auto set_l1 = [](const void * fn) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    };
    // Regime 1 (small M <= 768)
    set_l1((const void *) k_q8p_mmv<T, 1, 1, 8, 16>);
    if constexpr (T >= 6) {
        set_l1((const void *) k_q8p_mmv<T, 1, 1, 2, 16>);
    }
    // Regime 2a (medium M <= 3072) & Regime 2b (large M > 3072)
    if constexpr (T <= 2) {
        set_l1((const void *) k_q8p_mmv<T, 2, 1, 2, 16>);
        set_l1((const void *) k_q8p_mmv<T, 2, 2, 2, 16>);
        if constexpr (T == 2) {
            set_l1((const void *) k_q8p_mmv<2, 2, 2, 2, 12>);
        }
    } else if constexpr (T <= 4) {
        set_l1((const void *) k_q8p_mmv<T, 3, 1, 2, 16>);
        set_l1((const void *) k_q8p_mmv<T, 3, 2, 1, 12>);
        if constexpr (T == 4) {
            set_l1((const void *) k_q8p_mmv<4, 3, 2, 1, 10>);
        }
    } else {
        set_l1((const void *) k_q8p_mmv<T, 3, 1, 2, 16>);
        set_l1((const void *) k_q8p_mmv<T, 3, 2, 1, 10>);
        if constexpr (T >= 6) {
            set_l1((const void *) k_q8p_mmv<T, 2, 1, 2, 16>);
            set_l1((const void *) k_q8p_mmv<T, 2, 2, 1, 8>);
        }
    }
}

// Called once per device during load-time repack (outside CUDA graph capture):
// gives 100% of Ampere's 128 KB unified L1/SMEM cache to L1 so activations stay L1-resident (even K=8192, T=4 = 128 KB).
static void q8p_configure_l1_carveout(const int dev) {
    static bool done[GGML_CUDA_MAX_DEVICES] = {};
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES || done[dev]) {
        return;
    }
    q8p_set_l1_carveout_t<1>();
    q8p_set_l1_carveout_t<2>();
    q8p_set_l1_carveout_t<3>();
    q8p_set_l1_carveout_t<4>();
    q8p_set_l1_carveout_t<5>();
    q8p_set_l1_carveout_t<6>();
    q8p_set_l1_carveout_t<7>();
    q8p_set_l1_carveout_t<8>();
    done[dev] = true;
}

template <int T>
static void q8p_launch_cfg(q8a16_args & a, const int nb, const int64_t total_rows, cudaStream_t stream) {
    // Per-(shape class, T) configuration tuned for sm_86 (84 SMs, 64K regs/SM, 16 blocks/SM cap):
    // - Small M (<= 768: 64x2048, 260x8192, 512x2048): RW=1, NW=1, HOIST=8 rolling prefetch -> max active SMs & >= 6 KB/SM in flight.
    // - Medium M (769..3072: 2048x512, 2048x2048, 2048x4096): NW=1 (1.00 wave, zero tail), HOIST=2, RW=2 (T=1..2) / RW=3 (T=3..8).
    // - Large M (> 3072: 8192x2048): NW=2 (unlocks 20-32 warps/SM past 16-block/SM cap), RW=2 H=2 (T=1..2) / RW=3 H=1 (T=3..8).
    if (ggml_cuda_amp_q8s_launch(T, a, nb, total_rows, stream)) {
        return;
    }
    const bool nospill = ggml_cuda_q4f_q8p_nospill_enabled();
    if (total_rows <= 768) {
        if constexpr (T >= 6) {
            if (nospill) {
                q8p_launch_one<T, 1, 1, 2, 16>(a, nb, stream);
                g_q4f_q8p_nospill_launches.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
        q8p_launch_one<T, 1, 1, 8, 16>(a, nb, stream);
    } else if (total_rows <= 3072) {
        if constexpr (T <= 2) {
            q8p_launch_one<T, 2, 1, 2, 16>(a, nb, stream);
        } else if constexpr (T >= 6) {
            if (nospill) {
                q8p_launch_one<T, 2, 1, 2, 16>(a, nb, stream);
                g_q4f_q8p_nospill_launches.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            q8p_launch_one<T, 3, 1, 2, 16>(a, nb, stream);
        } else {
            q8p_launch_one<T, 3, 1, 2, 16>(a, nb, stream);
        }
    } else {
        if constexpr (T == 2) {
            if (nospill) {
                q8p_launch_one<2, 2, 2, 2, 12>(a, nb, stream);
                g_q4f_q8p_nospill_launches.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            q8p_launch_one<2, 2, 2, 2, 16>(a, nb, stream);
        } else if constexpr (T == 1) {
            q8p_launch_one<1, 2, 2, 2, 16>(a, nb, stream);
        } else if constexpr (T == 4) {
            if (nospill) {
                q8p_launch_one<4, 3, 2, 1, 10>(a, nb, stream);
                g_q4f_q8p_nospill_launches.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            q8p_launch_one<4, 3, 2, 1, 12>(a, nb, stream);
        } else if constexpr (T == 3) {
            q8p_launch_one<3, 3, 2, 1, 12>(a, nb, stream);
        } else if constexpr (T >= 7) {
            if (nospill) {
                q8p_launch_one<T, 2, 2, 1, 8>(a, nb, stream);
                g_q4f_q8p_nospill_launches.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            q8p_launch_one<T, 3, 2, 1, 10>(a, nb, stream);
        } else {
            q8p_launch_one<T, 3, 2, 1, 10>(a, nb, stream);
        }
    }
}

} // namespace

bool ggml_cuda_q8p_active() {
    return g_q8p_active_count.load(std::memory_order_acquire) > 0;
}

uint64_t ggml_cuda_q8p_generation() {
    return g_q8p_generation.load(std::memory_order_acquire);
}

ggml_cuda_q8p_state ggml_cuda_q8p_classify(const ggml_tensor * t) {
    if (!ggml_cuda_q8p_active() || t == nullptr) {
        return GGML_CUDA_Q8P_NONE;
    }
    const int dev = q8p_tensor_device(t);
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return GGML_CUDA_Q8P_NONE;
    }
    const ggml_tensor * root = q8p_root_tensor(t);
    const uintptr_t ptr      = (uintptr_t) t->data;
    const uintptr_t root_ptr = (root != t && root != nullptr) ? (uintptr_t) root->data : (uintptr_t) 0;
    if (!q8p_ptr_maybe_in_range(dev, ptr) && !q8p_ptr_maybe_in_range(dev, root_ptr)) {
        return GGML_CUDA_Q8P_NONE;
    }
    g_q8p_classify_locks.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(g_q8p_mu);
    const q8p_entry * e = ptr != 0 ? q8p_find_locked(dev, ptr) : nullptr;
    const bool root_in = (e == nullptr && root_ptr != 0 && q8p_find_locked(dev, root_ptr) != nullptr);
    const ggml_q8p_geom_state gs = ggml_q8p_classify_matched_entry(
        t, e != nullptr, root_in,
        e != nullptr ? e->base_ptr  : 0,
        e != nullptr ? e->nbytes    : 0,
        e != nullptr ? e->nb        : 0,
        e != nullptr ? e->row_bytes : 0);
    return gs == GGML_Q8P_GEOM_PLANAR   ? GGML_CUDA_Q8P_PLANAR
         : gs == GGML_Q8P_GEOM_INCOMPAT ? GGML_CUDA_Q8P_INCOMPAT
         : GGML_CUDA_Q8P_NONE;
}

bool ggml_cuda_q8p_is_planar(const ggml_tensor * t) {
    return ggml_cuda_q8p_classify(t) == GGML_CUDA_Q8P_PLANAR;
}

bool ggml_cuda_q8p_touches(const ggml_tensor * t) {
    return ggml_cuda_q8p_classify(t) != GGML_CUDA_Q8P_NONE;
}

bool ggml_cuda_q8p_op_touches(const ggml_tensor * dst) {
    if (!ggml_cuda_q8p_active() || dst == nullptr) {
        return false;
    }
    if (ggml_cuda_q8p_touches(dst)) {
        return true;
    }
    for (int k = 0; k < GGML_MAX_SRC; ++k) {
        if (dst->src[k] != nullptr && ggml_cuda_q8p_touches(dst->src[k])) {
            return true;
        }
    }
    return false;
}

ggml_cuda_q8p_excl ggml_cuda_q8p_check_eligible(const ggml_tensor * w, int * out_device, const bool allow_non_weights) {
    if (out_device != nullptr) {
        *out_device = -1;
    }
    if ((!allow_non_weights && !ggml_cuda_q8p_enabled()) || !ggml_cuda_q8a16_enabled()) {
        return GGML_CUDA_Q8P_EXCL_SWITCH_OFF;
    }
    if (w == nullptr || w->type != GGML_TYPE_Q8_0) {
        return GGML_CUDA_Q8P_EXCL_ALIGN_OR_SHAPE;
    }
    if (w->view_src != nullptr || w->op != GGML_OP_NONE) {
        return GGML_CUDA_Q8P_EXCL_VIEW_OR_OP;
    }
    if (w->buffer == nullptr || w->data == nullptr) {
        return GGML_CUDA_Q8P_EXCL_NON_CUDA;
    }
    const int dev = ggml_cuda_q8p_buffer_device(w->buffer);
    if (dev < 0 || dev >= ggml_cuda_info().device_count) {
        return GGML_CUDA_Q8P_EXCL_NON_CUDA;
    }
    const ggml_backend_buffer_usage usage = ggml_backend_buffer_get_usage(w->buffer);
    if (allow_non_weights ? (usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE) : (usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
        return GGML_CUDA_Q8P_EXCL_NON_CUDA;
    }
    const int cc        = ggml_cuda_info().devices[dev].cc;
    const int warp_size = ggml_cuda_info().devices[dev].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != 32) {
        return GGML_CUDA_Q8P_EXCL_ARCH;
    }
    if (w->ne[2] != 1 || w->ne[3] != 1) { // expert matrices: not every kernel of MUL_MAT_ID knows the planar layout
        return GGML_CUDA_Q8P_EXCL_DIMS_3D;
    }

    // 16-byte alignment for every row requires 34 * nb % 16 == 0 <=> nb % 8 == 0 (K % 256 == 0) and base % 16 == 0.
    const int64_t K  = w->ne[0];
    const int64_t M  = w->ne[1];
    const int64_t nb = K / QK8_0;
    const size_t  row_bytes = (size_t) nb * sizeof(block_q8_0);
    if (K <= 0 || (K % (8 * QK8_0)) != 0 || M <= 0 || M > INT_MAX || w->ne[2] <= 0 ||
            w->nb[0] != sizeof(block_q8_0) || w->nb[1] != row_bytes ||
            (w->ne[2] > 1 && w->nb[2] != row_bytes * (size_t) M) ||
            ((uintptr_t) w->data % 16u) != 0) {
        return GGML_CUDA_Q8P_EXCL_ALIGN_OR_SHAPE;
    }

    // Output heads claimed by HEAD2, HEAD_TOPK, DFLASH2_HEAD_TOPK, or NK_DENSE_TC stay in GGUF layout.
    if ((ggml_cuda_head2_active() && q8p_name_is_output_head(w->name)) ||
            (ggml_cuda_head_topk_mode() >= 2 && q8p_name_is_output_head(w->name)) ||
            (ggml_cuda_dflash2_head_topk_enabled() && strcmp(w->name, "draft_vocab_compact") == 0) ||
            (!allow_non_weights && ggml_cuda_nk_dense_tc_takes_rows(M))) {
        return GGML_CUDA_Q8P_EXCL_HEAD_CLAIMED;
    }

    // Lane G1 / Q4_HC_AIPREP / Q4_HC_Q8_EXACT compatibility: fused hyper-connection reads native Q8_0 blocks directly on all HC projections.
    if ((q8p_env_nonzero("GGML_CUDA_Q4P_HC") || q8p_env_nonzero("GGML_CUDA_Q4_HC_AIPREP") || ggml_cuda_q4_hc_q8_exact_enabled()) &&
            q8p_name_is_hc_any_proj(w->name)) {
        return GGML_CUDA_Q8P_EXCL_G1_HC;
    }
    if ((q8p_env_nonzero("LLAMA_HC_FUSED") || q8p_env_nonzero("GGML_CUDA_HC_Q8W")) && q8p_name_is_hc_any_proj(w->name)) {
        return GGML_CUDA_Q8P_EXCL_G1_HC;
    }

    // Lane G1 compatibility: fused GDN gate kernel reads ssm_beta_alpha (and split ssm_alpha/ssm_beta) blocks directly.
    // Stock: only an explicit nonzero GGML_CUDA_Q4P_GDNG keeps the gates plain (the kernel's own default is ON when the env is
    // unset, so stock repacked them anyway and the kernel declined). GGML_CUDA_Q8P_GDNG_KEEP=1 follows the kernel's real mode
    // instead (opt-in); GGML_CUDA_GDNG_FAST on needs plain Q8_0 gates and implies it.
    if (q8p_gdng_keep_plain() ? ggml_cuda_q4p_gdng_mode() != 0 : q8p_env_nonzero("GGML_CUDA_Q4P_GDNG")) {
        if (q8p_name_is_gdn_gates(w->name)) {
            return GGML_CUDA_Q8P_EXCL_G1_GDNG;
        }
    }

    // Batch-invariant small-M kernel (GGML_CUDA_BF16_DET) reads native block_q8_0 directly.
    if (ggml_cuda_bf16_det_enabled() && ggml_cuda_bf16_det_takes(w)) {
        return GGML_CUDA_Q8P_EXCL_BF16_DET;
    }

    if (out_device != nullptr) {
        *out_device = dev;
    }
    return GGML_CUDA_Q8P_ELIGIBLE;
}

static bool q8p_repack_one_unlocked(ggml_tensor * w, const int dev, const bool sync_now) {
    if (w->ne[2] != 1 || w->ne[3] != 1) { // whoever calls: two to eight tokens would read planar experts as blocks
        return false;
    }
    const int64_t nb        = w->ne[0] / QK8_0;
    const int64_t nrows     = w->ne[1] * w->ne[2] * w->ne[3];
    const size_t  row_bytes = (size_t) nb * sizeof(block_q8_0);
    const size_t  nbytes    = (size_t) nrows * row_bytes;
    const uintptr_t ptr     = (uintptr_t) w->data;

    {
        std::lock_guard<std::mutex> lock(g_q8p_mu);
        if (q8p_find_locked(dev, ptr) != nullptr) {
            return false; // already planar (e.g. shared tensor pointer)
        }
    }

    const int prev_dev = ggml_cuda_get_device();
    if (prev_dev != dev) {
        ggml_cuda_set_device(dev);
    }

    if (sync_now) {
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    q8p_configure_l1_carveout(dev);
    q8p_pack_buffer_device((char *) w->data, nrows, (int) nb, row_bytes, cudaStreamPerThread);
    if (sync_now) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }

    if (prev_dev != dev) {
        ggml_cuda_set_device(prev_dev);
    }

    {
        std::lock_guard<std::mutex> lock(g_q8p_mu);
        g_q8p_reg[dev][ptr] = q8p_entry{ ptr, nbytes, w->buffer, dev, nb, nrows, row_bytes };
        q8p_update_bounds_locked(dev);
        g_q8p_active_count.fetch_add(1, std::memory_order_release);
        g_q8p_generation.fetch_add(1, std::memory_order_release);
    }
    return true;
}

void ggml_cuda_q8p_prepare_tensors(ggml_tensor * const * tensors, const size_t n_tensors) {
    if (!ggml_cuda_q8p_enabled()) {
        return;
    }

    int    n_repacked = 0;
    size_t b_repacked = 0;
    int    excl_cnt[GGML_CUDA_Q8P_EXCL_COUNT]   = {};
    size_t excl_bytes[GGML_CUDA_Q8P_EXCL_COUNT] = {};
    bool   dev_touched[GGML_CUDA_MAX_DEVICES]   = {};

    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_tensor * w = tensors[i];
        if (w == nullptr || w->type != GGML_TYPE_Q8_0) {
            continue;
        }
        int dev = -1;
        const ggml_cuda_q8p_excl reason = ggml_cuda_q8p_check_eligible(w, &dev, /*allow_non_weights=*/ false);
        if (reason != GGML_CUDA_Q8P_ELIGIBLE) {
            if (reason < GGML_CUDA_Q8P_EXCL_COUNT) {
                excl_cnt[reason]++;
                excl_bytes[reason] += ggml_nbytes(w);
            }
            continue;
        }
        if (q8p_repack_one_unlocked(w, dev, /*sync_now=*/ false)) {
            dev_touched[dev] = true;
            n_repacked++;
            b_repacked += ggml_nbytes(w);
        }
    }

    if (n_repacked > 0) { // without a card the device query below aborts
        const int prev_dev = ggml_cuda_get_device();
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            if (dev_touched[d]) {
                ggml_cuda_set_device(d);
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            }
        }
        if (prev_dev >= 0 && prev_dev < ggml_cuda_info().device_count) {
            ggml_cuda_set_device(prev_dev);
        }
    }

    GGML_LOG_INFO("[Q8P] planar Q8_0: %d matrices, %.2f MiB, +0 MiB\n",
                  n_repacked, (double) b_repacked / (1024.0 * 1024.0));
    for (int r = 1; r < GGML_CUDA_Q8P_EXCL_COUNT; ++r) {
        if (excl_cnt[r] > 0) {
            GGML_LOG_INFO("[Q8P] excluded (%s): %d matrices, %.2f MiB\n",
                          ggml_cuda_q8p_excl_name((ggml_cuda_q8p_excl) r),
                          excl_cnt[r], (double) excl_bytes[r] / (1024.0 * 1024.0));
        }
    }
}

bool ggml_cuda_q8p_repack_test(ggml_tensor * w, const int device) {
    int dev = -1;
    const ggml_cuda_q8p_excl reason = ggml_cuda_q8p_check_eligible(w, &dev, /*allow_non_weights=*/ true);
    if (reason != GGML_CUDA_Q8P_ELIGIBLE) {
        return false;
    }
    if (device >= 0 && dev != device) {
        return false;
    }
    return q8p_repack_one_unlocked(w, dev, /*sync_now=*/ true);
}

void ggml_cuda_q8p_ensure_blocks(const ggml_tensor * t) {
    if (!ggml_cuda_q8p_active() || t == nullptr) {
        return;
    }
    const int dev = q8p_tensor_device(t);
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    const ggml_tensor * root = q8p_root_tensor(t);
    std::lock_guard<std::mutex> lock(g_q8p_mu);
    auto & m = g_q8p_reg[dev];
    if (m.empty()) {
        return;
    }
    const uintptr_t cand[2] = {
        (uintptr_t) t->data,
        (root != nullptr && root != t) ? (uintptr_t) root->data : (uintptr_t) 0
    };
    for (int c = 0; c < 2; ++c) {
        const uintptr_t ptr = cand[c];
        if (ptr == 0) {
            continue;
        }
        auto it = m.upper_bound(ptr);
        if (it == m.begin()) {
            continue;
        }
        --it;
        if (ptr < it->second.base_ptr || ptr >= it->second.base_ptr + it->second.nbytes) {
            continue;
        }
        const q8p_entry e = it->second;
        m.erase(it);
        q8p_update_bounds_locked(dev);
        g_q8p_active_count.fetch_sub(1, std::memory_order_release);
        g_q8p_generation.fetch_add(1, std::memory_order_release);

        const int prev_dev = ggml_cuda_get_device();
        if (prev_dev != e.device) {
            ggml_cuda_set_device(e.device);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        q8p_unpack_buffer_device((char *) e.base_ptr, e.nrows, (int) e.nb, e.row_bytes, cudaStreamPerThread);
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        if (prev_dev != e.device) {
            ggml_cuda_set_device(prev_dev);
        }
        return;
    }
}

void ggml_cuda_q8p_restore_for_graph(const ggml_cgraph * cgraph) {
    if (!ggml_cuda_q8p_active()) {
        return;
    }
    auto restore = [](const ggml_tensor * t) {
        if (t != nullptr && ggml_cuda_q8p_touches(t)) {
            ggml_cuda_q8p_ensure_blocks(t);
        }
    };
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_NONE || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE ||
                n->op == GGML_OP_PERMUTE || ggml_is_empty(n)) {
            continue;
        }
        const bool mm = n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID;
        // a matmul keeps its planar weight (src0) unless the view of it cannot be read planar
        if (!mm || (n->src[0] != nullptr && ggml_cuda_q8p_classify(n->src[0]) == GGML_CUDA_Q8P_INCOMPAT)) {
            restore(n->src[0]);
        }
        for (int s = 1; s < GGML_MAX_SRC; ++s) {
            restore(n->src[s]);
        }
        restore(n);
    }
}

static void q8p_purge_buffer(ggml_backend_buffer_t buffer) {
    if (!ggml_cuda_q8p_active() || buffer == nullptr) {
        return;
    }
    const int dev = ggml_cuda_q8p_buffer_device(buffer);
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_q8p_mu);
    auto & m = g_q8p_reg[dev];
    bool changed = false;
    for (auto it = m.begin(); it != m.end(); ) {
        if (it->second.buffer == buffer) {
            it = m.erase(it);
            g_q8p_active_count.fetch_sub(1, std::memory_order_release);
            changed = true;
        } else {
            ++it;
        }
    }
    if (changed) {
        q8p_update_bounds_locked(dev);
        g_q8p_generation.fetch_add(1, std::memory_order_release);
    }
}

void ggml_cuda_q8p_on_buffer_clear(ggml_backend_buffer_t buffer) {
    q8p_purge_buffer(buffer);
}

void ggml_cuda_q8p_on_buffer_free(ggml_backend_buffer_t buffer) {
    q8p_purge_buffer(buffer);
}

bool ggml_cuda_q8p_launch_a16(const q8a16_args & a_in, const int T, const int nb, cudaStream_t stream) {
    if (T < 1 || T > Q8A16_MAX_COLS || nb <= 0 || (nb % 8) != 0) {
        return false;
    }
    q8a16_args a = a_in;
    int64_t total_rows = 0;
    for (int k = 0; k < a.n; ++k) {
        total_rows += a.nrows[k];
    }
    switch (T) {
        case 1: q8p_launch_cfg<1>(a, nb, total_rows, stream); break;
        case 2: q8p_launch_cfg<2>(a, nb, total_rows, stream); break;
        case 3: q8p_launch_cfg<3>(a, nb, total_rows, stream); break;
        case 4: q8p_launch_cfg<4>(a, nb, total_rows, stream); break;
        case 5: q8p_launch_cfg<5>(a, nb, total_rows, stream); break;
        case 6: q8p_launch_cfg<6>(a, nb, total_rows, stream); break;
        case 7: q8p_launch_cfg<7>(a, nb, total_rows, stream); break;
        case 8: q8p_launch_cfg<8>(a, nb, total_rows, stream); break;
        default: GGML_ABORT("q8p: invalid batch width T=%d", T);
    }
    CUDA_CHECK(cudaGetLastError());
    g_q8p_decode_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool ggml_cuda_q8p_mmvq_fused_t1(const ggml_tensor * src0, const ggml_tensor * gate,
                                 const void * vy_q8_1, ggml_tensor * dst,
                                 const ggml_cuda_mm_fusion_args_device & fusion,
                                 cudaStream_t stream) {
    const bool up_planar   = ggml_cuda_q8p_is_planar(src0);
    const bool gate_planar = gate != nullptr && ggml_cuda_q8p_is_planar(gate);
    if (!up_planar && !gate_planar) {
        return false;
    }
    const int nb    = (int) (src0->ne[0] / QK8_0);
    const int nrows = (int) src0->ne[1];
    const int64_t srow_x    = (int64_t) src0->nb[1];
    const int64_t srow_gate = gate != nullptr ? (int64_t) gate->nb[1] : 0;
    const char * vx = (const char *) src0->data;
    const char * vg = gate != nullptr ? (const char *) gate->data : nullptr;
    const block_q8_1 * vy = (const block_q8_1 *) vy_q8_1;
    const float * x_bias    = (const float *) fusion.x_bias;
    const float * gate_bias = (const float *) fusion.gate_bias;
    const dim3 blocks((uint32_t) nrows, 1, 1);
    const dim3 threads(32, 4, 1);

    if (gate == nullptr) {
        k_q8p_mmvq_fused_t1<true, false, false><<<blocks, threads, 0, stream>>>(
            vx, nullptr, vy, (float *) dst->data, x_bias, nullptr, fusion.glu_op, fusion.glu_limit,
            nb, srow_x, 0, nrows);
    } else if (up_planar && gate_planar) {
        k_q8p_mmvq_fused_t1<true, true, true><<<blocks, threads, 0, stream>>>(
            vx, vg, vy, (float *) dst->data, x_bias, gate_bias, fusion.glu_op, fusion.glu_limit,
            nb, srow_x, srow_gate, nrows);
    } else if (up_planar) {
        k_q8p_mmvq_fused_t1<true, true, false><<<blocks, threads, 0, stream>>>(
            vx, vg, vy, (float *) dst->data, x_bias, gate_bias, fusion.glu_op, fusion.glu_limit,
            nb, srow_x, srow_gate, nrows);
    } else {
        k_q8p_mmvq_fused_t1<false, true, true><<<blocks, threads, 0, stream>>>(
            vx, vg, vy, (float *) dst->data, x_bias, gate_bias, fusion.glu_op, fusion.glu_limit,
            nb, srow_x, srow_gate, nrows);
    }
    CUDA_CHECK(cudaGetLastError());
    g_q8p_fused_t1_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void ggml_cuda_mul_mat_q_q8p(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    mul_mat_q_case_planar_q8(ctx, args, stream);
    g_q8p_mmq_launches.fetch_add(1, std::memory_order_relaxed);
}

void ggml_cuda_q8p_dequantize(const ggml_tensor * src0, void * dst, const ggml_type dst_type, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_q8p_is_planar(src0));
    const int nb = (int) (src0->ne[0] / QK8_0);
    const int64_t total_rows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const dim3 grid = q8p_row_grid(total_rows);
    switch (dst_type) {
        case GGML_TYPE_F16:
            k_q8p_dequant<half><<<grid, 256, 0, stream>>>(
                (const char *) src0->data, (half *) dst, nb,
                src0->ne[1], src0->ne[2], src0->ne[3],
                (int64_t) src0->nb[1], (int64_t) src0->nb[2], (int64_t) src0->nb[3]);
            break;
        case GGML_TYPE_BF16:
            k_q8p_dequant<nv_bfloat16><<<grid, 256, 0, stream>>>(
                (const char *) src0->data, (nv_bfloat16 *) dst, nb,
                src0->ne[1], src0->ne[2], src0->ne[3],
                (int64_t) src0->nb[1], (int64_t) src0->nb[2], (int64_t) src0->nb[3]);
            break;
        case GGML_TYPE_F32:
            k_q8p_dequant<float><<<grid, 256, 0, stream>>>(
                (const char *) src0->data, (float *) dst, nb,
                src0->ne[1], src0->ne[2], src0->ne[3],
                (int64_t) src0->nb[1], (int64_t) src0->nb[2], (int64_t) src0->nb[3]);
            break;
        default:
            GGML_ABORT("q8p: unsupported cuBLAS dequant destination type %s for %s",
                       ggml_type_name(dst_type), src0->name);
    }
    CUDA_CHECK(cudaGetLastError());
    g_q8p_dequant_launches.fetch_add(1, std::memory_order_relaxed);
}

ggml_cuda_q8p_counters ggml_cuda_q8p_get_counters() {
    ggml_cuda_q8p_counters c{};
    c.decode_launches   = g_q8p_decode_launches.load(std::memory_order_relaxed);
    c.fused_t1_launches = g_q8p_fused_t1_launches.load(std::memory_order_relaxed);
    c.mmq_launches      = g_q8p_mmq_launches.load(std::memory_order_relaxed);
    c.dequant_launches  = g_q8p_dequant_launches.load(std::memory_order_relaxed);
    c.active_tensors    = g_q8p_active_count.load(std::memory_order_acquire);
    return c;
}

void ggml_cuda_q8p_note_decode_launch() {
    g_q8p_decode_launches.fetch_add(1, std::memory_order_relaxed);
}

int64_t ggml_cuda_q8p_classify_lock_count() {
    return g_q8p_classify_locks.load(std::memory_order_relaxed);
}

bool ggml_cuda_q4f_q8p_nospill_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_Q4F_Q8P_NOSPILL");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

int64_t ggml_cuda_q4f_q8p_nospill_count() {
    return g_q4f_q8p_nospill_launches.load(std::memory_order_relaxed);
}

#else // HIP / MUSA stubs

bool     ggml_cuda_q8p_active() { return false; }
uint64_t ggml_cuda_q8p_generation() { return 0; }
ggml_cuda_q8p_state ggml_cuda_q8p_classify(const ggml_tensor *) { return GGML_CUDA_Q8P_NONE; }
bool     ggml_cuda_q8p_is_planar(const ggml_tensor *) { return false; }
bool     ggml_cuda_q8p_touches(const ggml_tensor *) { return false; }
bool     ggml_cuda_q8p_op_touches(const ggml_tensor *) { return false; }
ggml_cuda_q8p_excl ggml_cuda_q8p_check_eligible(const ggml_tensor *, int * out_device, bool) {
    if (out_device) { *out_device = -1; }
    return GGML_CUDA_Q8P_EXCL_ARCH;
}
void ggml_cuda_q8p_prepare_tensors(ggml_tensor * const *, size_t) {}
bool ggml_cuda_q8p_repack_test(ggml_tensor *, int) { return false; }
void ggml_cuda_q8p_ensure_blocks(const ggml_tensor *) {}
void ggml_cuda_q8p_restore_for_graph(const ggml_cgraph *) {}
void ggml_cuda_q8p_on_buffer_clear(ggml_backend_buffer_t) {}
void ggml_cuda_q8p_on_buffer_free(ggml_backend_buffer_t) {}
bool ggml_cuda_q8p_launch_a16(const q8a16_args &, int, int, cudaStream_t) { return false; }
bool ggml_cuda_q8p_mmvq_fused_t1(const ggml_tensor *, const ggml_tensor *, const void *, ggml_tensor *,
                                 const ggml_cuda_mm_fusion_args_device &, cudaStream_t) { return false; }
void ggml_cuda_mul_mat_q_q8p(ggml_backend_cuda_context &, const mmq_args &, cudaStream_t) {
    GGML_ABORT("q8p: unsupported on HIP/MUSA");
}
void ggml_cuda_q8p_dequantize(const ggml_tensor *, void *, ggml_type, cudaStream_t) {
    GGML_ABORT("q8p: unsupported on HIP/MUSA");
}
ggml_cuda_q8p_counters ggml_cuda_q8p_get_counters() { return {}; }
void ggml_cuda_q8p_note_decode_launch() {}
int64_t ggml_cuda_q8p_classify_lock_count() { return 0; }
bool    ggml_cuda_q4f_q8p_nospill_enabled() { return false; }
int64_t ggml_cuda_q4f_q8p_nospill_count() { return 0; }

#endif
