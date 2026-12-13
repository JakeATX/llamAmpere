#include "allreduce-l2pf.cuh"

#include <algorithm>
#include <cstdlib>
#include <limits>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static constexpr size_t GGML_CUDA_AR_L2PF_DEFAULT_BYTES = 4608u * 1024u; // 4.5 MiB (safely < 6 MiB L2)
static constexpr size_t GGML_CUDA_AR_L2PF_MIN_WEIGHT    = 64u * 1024u;   // skip tiny weights (e.g. routers)
static constexpr int    GGML_CUDA_AR_L2PF_MAX_BLOCKS    = 64;

static size_t ggml_cuda_ar_l2pf_query_l2_bytes(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    int l2_bytes = 0;
    if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device) != cudaSuccess || l2_bytes <= 0) {
        return 0;
    }
    return (size_t) l2_bytes;
}

size_t ggml_cuda_ar_l2pf_budget_bytes(int device) {
    const size_t l2_bytes = ggml_cuda_ar_l2pf_query_l2_bytes(device);
    if (l2_bytes < 256u * 1024u) {
        return 0;
    }

    const size_t auto_cap = std::min<size_t>(GGML_CUDA_AR_L2PF_DEFAULT_BYTES, (l2_bytes * 3u) / 4u);
    const size_t hard_cap = (l2_bytes * 7u) / 8u;

    const char * env = getenv("GGML_CUDA_AR_L2PF_KB");
    if (env != nullptr && env[0] != '\0') {
        char * end = nullptr;
        const unsigned long long kb = strtoull(env, &end, 10);
        if (end != env && kb > 0) {
            const size_t req = (kb > (std::numeric_limits<size_t>::max() >> 10))
                ? hard_cap
                : (size_t) (kb << 10);
            return std::min<size_t>(req, hard_cap) & ~(size_t) 127u;
        }
    }
    return auto_cap & ~(size_t) 127u;
}

int ggml_cuda_ar_l2pf_extra_blocks(int device, int n_ar_blocks) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || n_ar_blocks <= 0) {
        return 0;
    }
    const int nsm = ggml_cuda_info().devices[device].nsm;
    if (nsm <= n_ar_blocks) {
        return 0;
    }
    return std::min<int>(GGML_CUDA_AR_L2PF_MAX_BLOCKS, nsm - n_ar_blocks);
}

bool ggml_cuda_ar_l2pf_plan(
        int                      device,
        ggml_backend_t           backend,
        const ggml_tensor      * next_mm,
        size_t                   budget_cap_bytes,
        ggml_cuda_ar_l2pf_desc * out) {
    if (out == nullptr) {
        return false;
    }
    *out = ggml_cuda_ar_l2pf_desc{};

    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || backend == nullptr ||
        next_mm == nullptr || budget_cap_bytes < 128u) {
        return false;
    }
    if (next_mm->op != GGML_OP_MUL_MAT ||
        (next_mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        next_mm->src[0] == nullptr ||
        next_mm->src[1] == nullptr) {
        return false;
    }

    const ggml_tensor * w = next_mm->src[0];
    const ggml_tensor * x = next_mm->src[1];
    if (w->data == nullptr || w->buffer == nullptr || ggml_backend_buffer_is_host(w->buffer)) {
        return false;
    }
    if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(w->buffer);
    if (buft == nullptr || ggml_backend_buft_get_device(buft) != ggml_backend_get_device(backend)) {
        return false;
    }

    const size_t w_bytes = ggml_nbytes(w);
    if (w_bytes < GGML_CUDA_AR_L2PF_MIN_WEIGHT) {
        return false;
    }

    // Strict buffer bounds check so prefetch instructions never address past the allocation.
    const uintptr_t buf_base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(w->buffer));
    const size_t    buf_size = ggml_backend_buffer_get_size(w->buffer);
    const uintptr_t w_addr   = reinterpret_cast<uintptr_t>(w->data);
    if (buf_base == 0 || w_addr < buf_base || (w_addr - buf_base) > buf_size ||
        w_bytes > buf_size - (w_addr - buf_base)) {
        return false;
    }

    const size_t budget = std::min<size_t>(budget_cap_bytes, w_bytes) & ~(size_t) 127u;
    if (budget < 128u) {
        return false;
    }

    out->base         = reinterpret_cast<const uint8_t *>(w->data);
    out->total_bytes  = w_bytes;
    out->budget_bytes = budget;

    // If the full weight tensor fits inside the L2 budget, contiguous prefetch warms 100% of it.
    if (w_bytes <= budget) {
        out->mode = GGML_CUDA_AR_L2PF_CONTIG;
        return true;
    }

    // AIT2/3/4/2P with T in [1..8]: match k_ait_mmv's exact per-warp strided item ranges.
    const int k = ggml_ait_rate(w->type);
    if (k >= 2 && k <= 4) {
        const int     code = ggml_ait_code(w->type);
        const int64_t K    = w->ne[0];
        const int64_t M    = w->ne[1];
        const int64_t T    = x->ne[1] * x->ne[2] * x->ne[3];
        if (T >= 1 && T <= 8 &&
            K > 0 && M >= 1024 && (K % 1024) == 0 && (M % 32) == 0 &&
            K <= std::numeric_limits<int>::max() && M <= std::numeric_limits<int>::max()) {
            const int total_warps = ggml_cuda_ait_mmv_dispatch_warps(device, (int) M, (int) K, (int) T, k, code);
            if (total_warps > 0) {
                const int64_t items64      = (M / 32) * (K / 512);
                const int     cs           = ggml_cuda_ait_mmv_chunk_stride(k);
                const size_t  expect_bytes = items64 > 0 ? (size_t) items64 * (size_t) cs : 0;
                if (items64 > 0 && items64 <= std::numeric_limits<int32_t>::max() && expect_bytes == w_bytes) {
                    const int    items          = (int) items64;
                    const int    active_warps   = std::min<int>(items, total_warps);
                    const size_t max_lines      = budget >> 7;
                    const size_t max_warp_items = (size_t) ((items + total_warps - 1) / total_warps);
                    const size_t cap_warp_lines = (max_warp_items * (size_t) cs + 127u) >> 7;
                    const size_t warp_lines     = std::min<size_t>(max_lines / (size_t) active_warps, cap_warp_lines);
                    if (warp_lines >= 1 && warp_lines <= (size_t) std::numeric_limits<int32_t>::max()) {
                        out->items        = items;
                        out->total_warps  = total_warps;
                        out->chunk_stride = cs;
                        out->warp_lines   = (int32_t) warp_lines;
                        out->mode         = GGML_CUDA_AR_L2PF_AIT_WARP_STRIDED;
                        return true;
                    }
                }
            }
        }
    }

    // AIT5_U (k_ai5_verify_imma) and other row/slab-major weights: contiguous from byte 0.
    out->mode = GGML_CUDA_AR_L2PF_CONTIG;
    return true;
}

const char * ggml_cuda_ar_l2pf_mode_name(uint8_t mode) {
    switch (mode) {
        case GGML_CUDA_AR_L2PF_CONTIG:           return "contig";
        case GGML_CUDA_AR_L2PF_AIT_WARP_STRIDED: return "ait_warp_strided";
        default:                                 return "none";
    }
}

#else // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

size_t ggml_cuda_ar_l2pf_budget_bytes(int) {
    return 0;
}

int ggml_cuda_ar_l2pf_extra_blocks(int, int) {
    return 0;
}

bool ggml_cuda_ar_l2pf_plan(int, ggml_backend_t, const ggml_tensor *, size_t, ggml_cuda_ar_l2pf_desc * out) {
    if (out != nullptr) {
        *out = ggml_cuda_ar_l2pf_desc{};
    }
    return false;
}

const char * ggml_cuda_ar_l2pf_mode_name(uint8_t) {
    return "none";
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
