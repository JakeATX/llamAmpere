// [Q4-GDN-FAST-COMMIT] 1-launch batched recurrent state commit and ping-pong zero-snapshot verify replay.
// Clean-room Ampere sm_86 kernels preserving exact 0-ULP FP32 bitwise parity across all layers.

#include "q4-gdn-fast-commit.cuh"
#include "common.cuh"
#include "convert.cuh"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

static bool q4_gdn_env_default_on(const char * name) {
    const char * e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return true;
    }
    if (e[0] == '0' && e[1] == '\0') {
        return false;
    }
    std::string w(e);
    for (char & c : w) {
        c = (char) std::tolower((unsigned char) c);
    }
    return !(w == "0" || w == "off" || w == "false" || w == "no");
}

static bool q4_gdn_env_default_off(const char * name) {
    const char * e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return false;
    }
    if (e[0] == '0' && e[1] == '\0') {
        return false;
    }
    std::string w(e);
    for (char & c : w) {
        c = (char) std::tolower((unsigned char) c);
    }
    return !(w == "0" || w == "off" || w == "false" || w == "no");
}

static bool q4_gdn_fast_commit_warpsum4_enabled() {
    static const bool on = q4_gdn_env_default_on("GGML_CUDA_Q4_GDN_WARPSUM4");
    return on;
}

static constexpr int Q4_GDN_MAX_COPY_OPS    = 120;
static constexpr int Q4_GDN_MAX_CONV_LAYERS = 64;
static constexpr int Q4_GDN_MAX_SSM_LAYERS  = 64;
static constexpr int Q4_GDN_MAX_SNAP        = 16;
static constexpr int Q4_GDN_MAX_STEPS       = 64;
static constexpr int Q4_GDN_MAX_R_IDXS      = 64;
static constexpr int Q4_GDN_MAX_P_IDXS      = 256;

struct q4_gdn_copy_desc {
    char       * dst;
    const char * src;
    uint32_t     bytes_per_row;
    uint32_t     n_rows;
    uint32_t     dst_stride;
    uint32_t     src_stride;
};

struct q4_gdn_batch_copy_args {
    q4_gdn_copy_desc ops[Q4_GDN_MAX_COPY_OPS];
    int32_t          n_ops;
};

static_assert(sizeof(q4_gdn_batch_copy_args) <= 4096, "q4_gdn_batch_copy_args exceeds 4096 B CUDA param limit");

struct q4_gdn_conv_layer_desc {
    void        * dst;
    const float * src;
    uint32_t      dst_row_elems;
    uint32_t      src_row_elems;
    uint32_t      conv_ch;
    uint16_t      n_keep;
    uint8_t       dst_type; // 0 = F32, 1 = F16, 2 = BF16
    uint8_t       is_ple;
};

struct q4_gdn_conv_commit_args {
    q4_gdn_conv_layer_desc layers[Q4_GDN_MAX_CONV_LAYERS];
    uint32_t               dst_rows[Q4_GDN_MAX_SNAP];
    int32_t                r_idxs[Q4_GDN_MAX_R_IDXS];
    int32_t                p_idxs[Q4_GDN_MAX_P_IDXS];
    int32_t                n_layers;
    int32_t                n_snap;
};

static_assert(sizeof(q4_gdn_conv_commit_args) <= 4096, "q4_gdn_conv_commit_args exceeds 4096 B CUDA param limit");

struct q4_gdn_ssm_layer_desc {
    const float * s_in;
    const float * ingr;
    float       * s_out_base;
    float       * s_ckpt;
    float       * ingr_dst;
    uint32_t      s_out_row_floats;
    uint16_t      hv;
    uint16_t      ingr_w;
};

struct q4_gdn_ssm_commit_args {
    q4_gdn_ssm_layer_desc layers[Q4_GDN_MAX_SSM_LAYERS];
    int32_t               step_rows[Q4_GDN_MAX_STEPS];
    uint32_t              snap_rows[Q4_GDN_MAX_SNAP];
    int32_t               n_layers;
    int32_t               n_steps;
    int32_t               n_snap;
    int32_t               k_ckpt_step;
    int32_t               k_emit_ingr;
    int32_t               ingr_off_b;
};

static_assert(sizeof(q4_gdn_ssm_commit_args) <= 4096, "q4_gdn_ssm_commit_args exceeds 4096 B CUDA param limit");

template <typename T>
static __device__ __forceinline__ void q4_gdn_copy_row_disjoint(
        char * __restrict__ dst_ptr, const char * __restrict__ src_ptr,
        const size_t n_units, const uint32_t tid, const uint32_t stride) {
    T * __restrict__       d = (T *) dst_ptr;
    const T * __restrict__ s = (const T *) src_ptr;
    for (size_t i = tid; i < n_units; i += stride) {
        d[i] = s[i];
    }
}

template <typename T>
static __device__ __forceinline__ void q4_gdn_copy_row_overlap(
        char * dst_ptr, const char * src_ptr, const size_t n_units,
        const uint32_t tid, const uint32_t stride, const bool reverse) {
    T *       d = (T *) dst_ptr;
    const T * s = (const T *) src_ptr;
    if (reverse) {
        size_t end = n_units;
        while (end > 0) {
            const size_t beg = end > stride ? end - stride : 0;
            const size_t idx = beg + tid;
            const bool   act = idx < end;
            T            val{};
            if (act) {
                val = s[idx];
            }
            __syncthreads();
            if (act) {
                d[idx] = val;
            }
            __syncthreads();
            end = beg;
        }
    } else {
        for (size_t beg = 0; beg < n_units; beg += stride) {
            const size_t idx = beg + tid;
            const bool   act = idx < n_units;
            T            val{};
            if (act) {
                val = s[idx];
            }
            __syncthreads();
            if (act) {
                d[idx] = val;
            }
            __syncthreads();
        }
    }
}

static __global__ __launch_bounds__(256, 4) void k_q4_gdn_fast_commit_copies(const q4_gdn_batch_copy_args args) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    NO_DEVICE_CODE;
    GGML_UNUSED(args);
#else
    const int idx = (int) blockIdx.x;
    if (idx >= args.n_ops) {
        return;
    }
    const q4_gdn_copy_desc & op = args.ops[idx];
    if (op.dst == op.src && (op.n_rows == 1 || op.dst_stride == op.src_stride)) {
        return;
    }

    const uint32_t tid    = (uint32_t) threadIdx.x;
    const uint32_t stride = (uint32_t) blockDim.x;

    const uintptr_t d_beg = (uintptr_t) op.dst;
    const uintptr_t s_beg = (uintptr_t) op.src;
    const size_t    d_span = op.n_rows > 1 ? (size_t) (op.n_rows - 1) * op.dst_stride + op.bytes_per_row : op.bytes_per_row;
    const size_t    s_span = op.n_rows > 1 ? (size_t) (op.n_rows - 1) * op.src_stride + op.bytes_per_row : op.bytes_per_row;
    // For multi-row overlapping copies, upfront host validation already guarantees ds == ss >= bpr
    // (or complete disjointness), so forward (d <= s) and reverse (d > s) traversal are strictly safe.
    const bool      overlap = (d_beg < s_beg + s_span) && (s_beg < d_beg + d_span);
    const bool      reverse = d_beg > s_beg;

    const bool align16 = ((d_beg | s_beg | op.bytes_per_row) & 15u) == 0u &&
                         (op.n_rows == 1 || ((op.dst_stride | op.src_stride) & 15u) == 0u);
    const bool align4  = !align16 && ((d_beg | s_beg | op.bytes_per_row) & 3u) == 0u &&
                         (op.n_rows == 1 || ((op.dst_stride | op.src_stride) & 3u) == 0u);

    for (uint32_t step = 0; step < op.n_rows; ++step) {
        const uint32_t r = (overlap && reverse) ? (op.n_rows - 1u - step) : step;
        char       * dr = op.dst + (size_t) r * op.dst_stride;
        const char * sr = op.src + (size_t) r * op.src_stride;
        if (overlap) {
            const bool row_ovl = ((uintptr_t) dr < (uintptr_t) sr + op.bytes_per_row) &&
                                 ((uintptr_t) sr < (uintptr_t) dr + op.bytes_per_row);
            if (align16) {
                if (row_ovl) { q4_gdn_copy_row_overlap<uint4>(dr, sr, op.bytes_per_row >> 4, tid, stride, reverse); }
                else         { q4_gdn_copy_row_disjoint<uint4>(dr, sr, op.bytes_per_row >> 4, tid, stride); __syncthreads(); }
            } else if (align4) {
                if (row_ovl) { q4_gdn_copy_row_overlap<uint32_t>(dr, sr, op.bytes_per_row >> 2, tid, stride, reverse); }
                else         { q4_gdn_copy_row_disjoint<uint32_t>(dr, sr, op.bytes_per_row >> 2, tid, stride); __syncthreads(); }
            } else {
                if (row_ovl) { q4_gdn_copy_row_overlap<uint8_t>(dr, sr, op.bytes_per_row, tid, stride, reverse); }
                else         { q4_gdn_copy_row_disjoint<uint8_t>(dr, sr, op.bytes_per_row, tid, stride); __syncthreads(); }
            }
        } else {
            if (align16) {
                q4_gdn_copy_row_disjoint<uint4>(dr, sr, op.bytes_per_row >> 4, tid, stride);
            } else if (align4) {
                q4_gdn_copy_row_disjoint<uint32_t>(dr, sr, op.bytes_per_row >> 2, tid, stride);
            } else {
                q4_gdn_copy_row_disjoint<uint8_t>(dr, sr, op.bytes_per_row, tid, stride);
            }
        }
    }
#endif
}

static __global__ __launch_bounds__(256, 4) void k_q4_gdn_fast_commit_conv(const q4_gdn_conv_commit_args args) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    NO_DEVICE_CODE;
    GGML_UNUSED(args);
#else
    const int layer_idx = (int) blockIdx.x;
    const int g         = (int) blockIdx.y;
    if (layer_idx >= args.n_layers || g >= args.n_snap) {
        return;
    }

    const q4_gdn_conv_layer_desc & l = args.layers[layer_idx];
    const uint32_t n_keep  = l.n_keep;
    const uint32_t conv_ch = l.conv_ch;
    const size_t   n_elems = (size_t) n_keep * conv_ch;
    const int32_t * idxs   = (l.is_ple ? args.p_idxs : args.r_idxs) + g * (int) n_keep;

    const size_t dst_base = (size_t) args.dst_rows[g] * l.dst_row_elems;

    for (size_t e = threadIdx.x; e < n_elems; e += blockDim.x) {
        const size_t ch  = e / n_keep;
        const size_t j   = e % n_keep;
        const int32_t col = idxs[j];
        const float   val = l.src[ch * l.src_row_elems + (size_t) col];
        if (l.dst_type == 0) {
            ((float *) l.dst)[dst_base + e] = val;
        } else if (l.dst_type == 1) {
            ((half *) l.dst)[dst_base + e] = ggml_cuda_cast<half>(val);
        } else {
            ((nv_bfloat16 *) l.dst)[dst_base + e] = ggml_cuda_cast<nv_bfloat16>(val);
        }
    }
#endif
}

static __device__ __forceinline__ float q4_gdn_ssm_ldg(const float * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ float q4_gdn_ssm_ldcs(const float * p) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    return __ldcs(p);
#else
    return *p;
#endif
}

static __device__ __forceinline__ void q4_gdn_ssm_stcs(float * p, float v) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    __stcs(p, v);
#else
    *p = v;
#endif
}

// 4-way XOR butterfly reducing NC=4 columns in 6 shuffles (10 total with broadcast vs 20),
// preserving exact bit-for-bit IEEE-754 addition order on all 32 lanes.
static __device__ __forceinline__ float q4_gdn_warpsum4_quarter(const float (&v)[4], const int lane) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__)
    const bool  hi16 = (lane & 16) != 0;
    const float m0   = hi16 ? v[2] : v[0];
    const float m1   = hi16 ? v[3] : v[1];
    const float p0   = __shfl_xor_sync(0xffffffffu, hi16 ? v[0] : v[2], 16, 32);
    const float p1   = __shfl_xor_sync(0xffffffffu, hi16 ? v[1] : v[3], 16, 32);
    const float k0   = hi16 ? (p0 + m0) : (m0 + p0);
    const float k1   = hi16 ? (p1 + m1) : (m1 + p1);
    const bool  odd8 = (lane & 8) != 0;
    const float km   = odd8 ? k1 : k0;
    const float kp   = __shfl_xor_sync(0xffffffffu, odd8 ? k0 : k1, 8, 32);
    float       val  = odd8 ? (kp + km) : (km + kp);
    val += __shfl_xor_sync(0xffffffffu, val, 4, 32);
    val += __shfl_xor_sync(0xffffffffu, val, 2, 32);
    val += __shfl_xor_sync(0xffffffffu, val, 1, 32);
    return val;
#else
    GGML_UNUSED_VARS(v, lane);
    return 0.0f;
#endif
}

template <bool warpsum4_t>
static __global__ void __launch_bounds__(128, 2) k_q4_gdn_fast_commit_ssm(const q4_gdn_ssm_commit_args args) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    NO_DEVICE_CODE;
    GGML_UNUSED(args);
#else
    constexpr int S_v = 128;
    constexpr int NW  = 4;
    constexpr int NC  = 4;

    const int h_idx     = (int) blockIdx.x;
    const int layer_idx = (int) blockIdx.y;
    const int lane      = (int) threadIdx.x;
    const int col0      = ((int) blockIdx.z * NW + (int) threadIdx.y) * NC;

    if (layer_idx >= args.n_layers) {
        return;
    }
    const q4_gdn_ssm_layer_desc & l = args.layers[layer_idx];
    if (h_idx >= (int) l.hv) {
        return;
    }

    const int     hv     = (int) l.hv;
    const int     ingr_w = (int) l.ingr_w;
    const int64_t h_off  = (int64_t) h_idx * S_v * S_v;

    float s_shard[NC][4];
    const float * s_in_col = l.s_in + h_off + (int64_t) col0 * S_v;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_shard[c][r] = q4_gdn_ssm_ldcs(s_in_col + (int64_t) c * S_v + r * 32 + lane);
        }
    }

    auto store_state = [&](float * dst_row_base) {
        float * dst_col = dst_row_base + h_off + (int64_t) col0 * S_v;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                q4_gdn_ssm_stcs(dst_col + (int64_t) c * S_v + r * 32 + lane, s_shard[c][r]);
            }
        }
    };

    if (args.k_ckpt_step == -2 && l.s_ckpt != nullptr) {
        store_state(l.s_ckpt);
    }

    for (int t = 0; t < args.n_steps; ++t) {
        const float * slot = l.ingr + (int64_t) args.step_rows[t] * (int64_t) (ingr_w * hv) + (int64_t) h_idx * ingr_w;

        if (l.ingr_dst != nullptr && args.k_emit_ingr > 0 && t >= args.n_steps - args.k_emit_ingr && col0 == 0) {
            const int dst_slot = t - (args.n_steps - args.k_emit_ingr);
            float   * dst_p    = l.ingr_dst + ((int64_t) dst_slot * hv + h_idx) * ingr_w;
            for (int i = lane; i < ingr_w; i += 32) {
                dst_p[i] = q4_gdn_ssm_ldg(slot + i);
            }
        }

        const float g_val    = expf(q4_gdn_ssm_ldg(slot + 2 * S_v));
        const float beta_val = q4_gdn_ssm_ldg(slot + args.ingr_off_b);

        float k_reg[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            k_reg[r] = q4_gdn_ssm_ldg(slot + r * 32 + lane);
        }
        float v_val[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            v_val[c] = q4_gdn_ssm_ldg(slot + S_v + col0 + c);
        }

        float kv_col[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc += s_shard[c][r] * k_reg[r];
            }
            kv_col[c] = acc;
        }
        if constexpr (warpsum4_t) {
            const float kv_q = q4_gdn_warpsum4_quarter(kv_col, lane);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                kv_col[c] = __shfl_sync(0xffffffffu, kv_q, c * 8, 32);
            }
        } else {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    kv_col[c] += __shfl_xor_sync(0xffffffffu, kv_col[c], offset, 32);
                }
            }
        }

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float delta_col = (v_val[c] - g_val * kv_col[c]) * beta_val;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
            }
        }

        if (args.n_snap > 1) {
            const int target_slot = args.n_steps - 1 - t;
            if (target_slot >= 0 && target_slot < args.n_snap) {
                store_state(l.s_out_base + (size_t) args.snap_rows[target_slot] * l.s_out_row_floats);
            }
        }
        if (args.k_ckpt_step >= 0 && t == args.k_ckpt_step && l.s_ckpt != nullptr) {
            store_state(l.s_ckpt);
        }
    }

    if (args.n_snap == 1) {
        store_state(l.s_out_base + (size_t) args.snap_rows[0] * l.s_out_row_floats);
    }
#endif
}

static bool validate_cuda_tensor(
        const ggml_tensor * t, ggml_backend_dev_t be_dev, ggml_backend_buffer_type_t dev_buft) {
    if (!t || !t->data || !t->buffer || ggml_backend_buffer_is_host(t->buffer)) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    return buft == dev_buft && ggml_backend_buft_get_device(buft) == be_dev;
}

static bool check_byte_range(const ggml_tensor * t, size_t off, size_t row_bytes, size_t row_stride, uint32_t n_rows) {
    if (!t || row_bytes == 0 || n_rows == 0) {
        return false;
    }
    if (n_rows > 1 && row_stride < row_bytes) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(t);
    if (off > nbytes) {
        return false;
    }
    const size_t avail = nbytes - off;
    if (row_bytes > avail) {
        return false;
    }
    if (n_rows > 1) {
        if ((size_t) (n_rows - 1) > (avail - row_bytes) / row_stride) {
            return false;
        }
    }
    return true;
}

static bool ranges_overlap(const void * a, size_t a_bytes, const void * b, size_t b_bytes) {
    const uintptr_t a0 = (uintptr_t) a;
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b0 = (uintptr_t) b;
    const uintptr_t b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

} // namespace

bool ggml_cuda_q4_gdn_fast_commit_enabled() {
    static const bool on = q4_gdn_env_default_off("GGML_CUDA_Q4_GDN_FAST_COMMIT");
    return on;
}

void ggml_cuda_q4_gdn_fast_commit_log_engaged(const char * detail) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[Q4-GDN-FAST-COMMIT] engaged (%s)\n", detail ? detail : "active");
    }
}

bool ggml_backend_cuda_q4_gdn_fast_commit_enabled() {
    return ggml_cuda_q4_gdn_fast_commit_enabled();
}

bool ggml_backend_cuda_q4_gdn_fast_commit_copies(
        ggml_backend_t        backend,
        ggml_tensor * const * dst_tensors,
        const size_t        * dst_offs,
        const size_t        * dst_strides,
        ggml_tensor * const * src_tensors,
        const size_t        * src_offs,
        const size_t        * src_strides,
        const size_t        * bytes_per_row,
        const uint32_t      * n_rows,
        int                   n_ops) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(backend, dst_tensors, dst_offs, dst_strides, src_tensors, src_offs, src_strides, bytes_per_row, n_rows, n_ops);
    return false;
#else
    if (!ggml_cuda_q4_gdn_fast_commit_enabled()) {
        return false;
    }
    if (!backend || !ggml_backend_is_cuda(backend) || !dst_tensors || !dst_offs || !dst_strides ||
            !src_tensors || !src_offs || !src_strides || !bytes_per_row || !n_rows || n_ops <= 0) {
        return false;
    }

    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_backend_dev_t be_dev = ggml_backend_get_device(backend);
    if (!ctx || !be_dev) {
        return false;
    }
    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(be_dev);

    for (int i = 0; i < n_ops; ++i) {
        if (!validate_cuda_tensor(dst_tensors[i], be_dev, dev_buft) ||
                !validate_cuda_tensor(src_tensors[i], be_dev, dev_buft)) {
            return false;
        }
        const size_t   bpr = bytes_per_row[i];
        const uint32_t nr  = n_rows[i];
        const size_t   ds  = dst_strides[i];
        const size_t   ss  = src_strides[i];
        if (bpr == 0 || bpr > (size_t) UINT32_MAX || nr == 0) {
            return false;
        }
        if (nr > 1 && (ds > (size_t) UINT32_MAX || ss > (size_t) UINT32_MAX)) {
            return false;
        }
        if (!check_byte_range(dst_tensors[i], dst_offs[i], bpr, ds, nr) ||
                !check_byte_range(src_tensors[i], src_offs[i], bpr, ss, nr)) {
            return false;
        }
        if (nr > 1 && ds != ss) {
            const size_t d_span = (size_t) (nr - 1u) * ds + bpr;
            const size_t s_span = (size_t) (nr - 1u) * ss + bpr;
            const void * dp = (const char *) dst_tensors[i]->data + dst_offs[i];
            const void * sp = (const char *) src_tensors[i]->data + src_offs[i];
            if (ranges_overlap(dp, d_span, sp, s_span)) {
                return false;
            }
        }
    }

    // Disjointness across distinct CTAs: two ops in one batched launch cannot write overlapping bytes
    // or have one op write bytes read by another op (read-read overlap across ops is safe).
    for (int i = 0; i < n_ops; ++i) {
        const size_t nr_i   = n_rows[i];
        const size_t d_span = nr_i > 1 ? (nr_i - 1u) * dst_strides[i] + bytes_per_row[i] : bytes_per_row[i];
        const size_t s_span = nr_i > 1 ? (nr_i - 1u) * src_strides[i] + bytes_per_row[i] : bytes_per_row[i];
        const void * di     = (const char *) dst_tensors[i]->data + dst_offs[i];
        const void * si     = (const char *) src_tensors[i]->data + src_offs[i];
        for (int j = i + 1; j < n_ops; ++j) {
            const size_t nr_j   = n_rows[j];
            const size_t d_sp_j = nr_j > 1 ? (nr_j - 1u) * dst_strides[j] + bytes_per_row[j] : bytes_per_row[j];
            const size_t s_sp_j = nr_j > 1 ? (nr_j - 1u) * src_strides[j] + bytes_per_row[j] : bytes_per_row[j];
            const void * dj     = (const char *) dst_tensors[j]->data + dst_offs[j];
            const void * sj     = (const char *) src_tensors[j]->data + src_offs[j];
            if (ranges_overlap(di, d_span, dj, d_sp_j) ||
                    ranges_overlap(di, d_span, sj, s_sp_j) ||
                    ranges_overlap(dj, d_sp_j, si, s_span)) {
                return false;
            }
        }
    }

    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();
    ggml_cuda_q4_gdn_fast_commit_log_engaged("1-launch batched recurrent copy");

    for (int i0 = 0; i0 < n_ops; i0 += Q4_GDN_MAX_COPY_OPS) {
        const int n = std::min(Q4_GDN_MAX_COPY_OPS, n_ops - i0);
        q4_gdn_batch_copy_args args = {};
        args.n_ops = n;
        for (int k = 0; k < n; ++k) {
            const int idx = i0 + k;
            args.ops[k].dst           = (char *) dst_tensors[idx]->data + dst_offs[idx];
            args.ops[k].src           = (const char *) src_tensors[idx]->data + src_offs[idx];
            args.ops[k].bytes_per_row = (uint32_t) bytes_per_row[idx];
            args.ops[k].n_rows        = n_rows[idx];
            args.ops[k].dst_stride    = n_rows[idx] > 1 ? (uint32_t) dst_strides[idx] : 0u;
            args.ops[k].src_stride    = n_rows[idx] > 1 ? (uint32_t) src_strides[idx] : 0u;
        }
        k_q4_gdn_fast_commit_copies<<<(unsigned) n, 256u, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
#endif
}

bool ggml_backend_cuda_q4_gdn_fast_commit_conv(
        ggml_backend_t        backend,
        ggml_tensor * const * dst_tensors,
        ggml_tensor * const * src_tensors,
        const uint32_t      * conv_ch,
        const uint32_t      * n_keep,
        const uint8_t       * is_ple,
        int                   n_layers,
        const uint32_t      * dst_rows,
        int                   n_snap,
        const int32_t       * r_conv_idxs,
        int                   n_r_idxs,
        const int32_t       * p_conv_idxs,
        int                   n_p_idxs) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(backend, dst_tensors, src_tensors, conv_ch, n_keep, is_ple, n_layers,
                     dst_rows, n_snap, r_conv_idxs, n_r_idxs, p_conv_idxs, n_p_idxs);
    return false;
#else
    if (!ggml_cuda_q4_gdn_fast_commit_enabled()) {
        return false;
    }
    if (!backend || !ggml_backend_is_cuda(backend) || !dst_tensors || !src_tensors || !conv_ch ||
            !n_keep || !is_ple || !dst_rows || n_layers <= 0 || n_snap <= 0 || n_snap > Q4_GDN_MAX_SNAP) {
        return false;
    }
    if (n_r_idxs < 0 || n_r_idxs > Q4_GDN_MAX_R_IDXS || n_p_idxs < 0 || n_p_idxs > Q4_GDN_MAX_P_IDXS) {
        return false;
    }

    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_backend_dev_t be_dev = ggml_backend_get_device(backend);
    if (!ctx || !be_dev) {
        return false;
    }
    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(be_dev);

    for (int i = 0; i < n_layers; ++i) {
        const ggml_tensor * dst = dst_tensors[i];
        const ggml_tensor * src = src_tensors[i];
        if (!validate_cuda_tensor(dst, be_dev, dev_buft) || !validate_cuda_tensor(src, be_dev, dev_buft)) {
            return false;
        }
        if (src->type != GGML_TYPE_F32 || src->nb[0] != sizeof(float) || src->ne[1] != (int64_t) conv_ch[i] ||
                src->nb[1] < (size_t) src->ne[0] * sizeof(float) || (src->nb[1] % sizeof(float)) != 0 ||
                (src->nb[1] / sizeof(float)) > (size_t) UINT32_MAX) {
            return false;
        }
        if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) {
            return false;
        }
        const size_t es = ggml_type_size(dst->type);
        const uint64_t n_embd = (uint64_t) conv_ch[i] * n_keep[i];
        if (n_keep[i] == 0 || n_keep[i] > UINT16_MAX || conv_ch[i] == 0 ||
                dst->ne[0] != (int64_t) n_embd || dst->nb[0] != es ||
                dst->nb[1] < (size_t) n_embd * es || (dst->nb[1] % es) != 0 ||
                (dst->nb[1] / es) > (size_t) UINT32_MAX) {
            return false;
        }
        for (int g = 0; g < n_snap; ++g) {
            if ((int64_t) dst_rows[g] >= dst->ne[1] ||
                    !check_byte_range(dst, (size_t) dst_rows[g] * dst->nb[1], (size_t) n_embd * es, dst->nb[1], 1)) {
                return false;
            }
        }
        const int32_t * idxs   = is_ple[i] ? p_conv_idxs : r_conv_idxs;
        const int       n_idxs = is_ple[i] ? n_p_idxs : n_r_idxs;
        const int       need   = n_snap * (int) n_keep[i];
        if (!idxs || n_idxs < need) {
            return false;
        }
        for (int k = 0; k < need; ++k) {
            if (idxs[k] < 0 || (int64_t) idxs[k] >= src->ne[0]) {
                return false;
            }
        }
        if (ranges_overlap(dst->data, ggml_nbytes(dst), src->data, ggml_nbytes(src))) {
            return false;
        }
    }

    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();
    ggml_cuda_q4_gdn_fast_commit_log_engaged("1-launch all-layer conv commit");

    for (int i0 = 0; i0 < n_layers; i0 += Q4_GDN_MAX_CONV_LAYERS) {
        const int n = std::min(Q4_GDN_MAX_CONV_LAYERS, n_layers - i0);
        q4_gdn_conv_commit_args args = {};
        args.n_layers = n;
        args.n_snap   = n_snap;
        for (int g = 0; g < n_snap; ++g) {
            args.dst_rows[g] = dst_rows[g];
        }
        if (r_conv_idxs && n_r_idxs > 0) {
            std::memcpy(args.r_idxs, r_conv_idxs, (size_t) n_r_idxs * sizeof(int32_t));
        }
        if (p_conv_idxs && n_p_idxs > 0) {
            std::memcpy(args.p_idxs, p_conv_idxs, (size_t) n_p_idxs * sizeof(int32_t));
        }
        for (int k = 0; k < n; ++k) {
            const int idx = i0 + k;
            const ggml_tensor * dst = dst_tensors[idx];
            const ggml_tensor * src = src_tensors[idx];
            args.layers[k].dst           = dst->data;
            args.layers[k].src           = (const float *) src->data;
            args.layers[k].dst_row_elems = (uint32_t) (dst->nb[1] / ggml_type_size(dst->type));
            args.layers[k].src_row_elems = (uint32_t) (src->nb[1] / sizeof(float));
            args.layers[k].conv_ch       = conv_ch[idx];
            args.layers[k].n_keep        = (uint16_t) n_keep[idx];
            args.layers[k].dst_type      = dst->type == GGML_TYPE_F32 ? 0 : (dst->type == GGML_TYPE_F16 ? 1 : 2);
            args.layers[k].is_ple        = is_ple[idx] ? 1 : 0;
        }
        const dim3 grid((unsigned) n, (unsigned) n_snap);
        k_q4_gdn_fast_commit_conv<<<grid, 256u, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
#endif
}

bool ggml_backend_cuda_q4_gdn_fast_commit_ssm(
        ggml_backend_t        backend,
        ggml_tensor * const * s_in_tensors,
        const size_t        * s_in_offs,
        ggml_tensor * const * ingr_tensors,
        const size_t        * ingr_offs,
        ggml_tensor * const * s_out_tensors,
        ggml_tensor * const * s_ckpt_tensors,
        const size_t        * s_ckpt_offs,
        ggml_tensor * const * ingr_dst_tensors,
        const size_t        * ingr_dst_offs,
        const uint32_t      * hv_per_layer,
        const uint32_t      * ingr_w_per_layer,
        int                   n_layers,
        const int32_t       * step_rows,
        int                   n_steps,
        const uint32_t      * snap_rows,
        int                   n_snap,
        int                   k_ckpt_step,
        int                   k_emit_ingr,
        int                   ingr_off_b) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(backend, s_in_tensors, s_in_offs, ingr_tensors, ingr_offs, s_out_tensors,
                     s_ckpt_tensors, s_ckpt_offs, ingr_dst_tensors, ingr_dst_offs, hv_per_layer,
                     ingr_w_per_layer, n_layers, step_rows, n_steps, snap_rows, n_snap,
                     k_ckpt_step, k_emit_ingr, ingr_off_b);
    return false;
#else
    if (!ggml_cuda_q4_gdn_fast_commit_enabled()) {
        return false;
    }
    if (!backend || !ggml_backend_is_cuda(backend) || !s_in_tensors || !s_in_offs ||
            !s_out_tensors || !hv_per_layer || !ingr_w_per_layer ||
            !snap_rows || n_layers <= 0 || n_steps < 0 || n_steps > Q4_GDN_MAX_STEPS ||
            n_snap <= 0 || n_snap > Q4_GDN_MAX_SNAP) {
        return false;
    }
    if (n_steps > 0 && (!ingr_tensors || !ingr_offs || !step_rows)) {
        return false;
    }
    if (n_steps == 0 && (n_snap != 1 || k_emit_ingr != 0 || k_ckpt_step >= 0)) {
        return false;
    }
    if (n_snap > 1 && (k_ckpt_step != -1 || ingr_dst_tensors != nullptr)) {
        return false;
    }
    if (k_ckpt_step < -2 || k_ckpt_step >= std::max(0, n_steps)) {
        return false;
    }
    if (k_emit_ingr < 0 || k_emit_ingr > n_steps) {
        return false;
    }

    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_backend_dev_t be_dev = ggml_backend_get_device(backend);
    if (!ctx || !be_dev) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ctx->device];
    if (dev.warp_size != 32 || dev.cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(be_dev);

    constexpr size_t S_v = 128;
    int32_t max_step_row = 0;
    for (int t = 0; t < n_steps; ++t) {
        if (step_rows[t] < 0) {
            return false;
        }
        max_step_row = std::max(max_step_row, step_rows[t]);
    }

    for (int i = 0; i < n_layers; ++i) {
        const uint32_t hv     = hv_per_layer[i];
        const uint32_t ingr_w = ingr_w_per_layer[i];
        if (hv == 0 || hv > UINT16_MAX || ingr_w < 2 * S_v + 2 || ingr_w > UINT16_MAX ||
                ingr_off_b < (int) (2 * S_v + 1) || ingr_off_b >= (int) ingr_w) {
            return false;
        }
        const size_t state_floats = (size_t) hv * S_v * S_v;
        const size_t state_bytes  = state_floats * sizeof(float);

        const ggml_tensor * sin  = s_in_tensors[i];
        const ggml_tensor * ing  = n_steps > 0 ? ingr_tensors[i] : nullptr;
        const ggml_tensor * sout = s_out_tensors[i];
        if (!validate_cuda_tensor(sin, be_dev, dev_buft) || !validate_cuda_tensor(sout, be_dev, dev_buft) ||
                (n_steps > 0 && !validate_cuda_tensor(ing, be_dev, dev_buft))) {
            return false;
        }
        if (sin->type != GGML_TYPE_F32 || sout->type != GGML_TYPE_F32 ||
                (n_steps > 0 && ing->type != GGML_TYPE_F32)) {
            return false;
        }
        if ((s_in_offs[i] % sizeof(float)) != 0 ||
                !check_byte_range(sin, s_in_offs[i], state_bytes, state_bytes, 1)) {
            return false;
        }
        const size_t ingr_row_bytes = (size_t) ingr_w * hv * sizeof(float);
        const char * ing_p          = nullptr;
        size_t       ing_bytes      = 0;
        if (n_steps > 0) {
            if ((ingr_offs[i] % sizeof(float)) != 0 ||
                    !check_byte_range(ing, ingr_offs[i], ingr_row_bytes, ingr_row_bytes, (uint32_t) (max_step_row + 1))) {
                return false;
            }
            ing_p     = (const char *) ing->data + ingr_offs[i];
            ing_bytes = (size_t) (max_step_row + 1) * ingr_row_bytes;
        }
        if (sout->nb[0] != sizeof(float) || sout->nb[1] < state_bytes ||
                (sout->nb[1] % sizeof(float)) != 0 || (sout->nb[1] / sizeof(float)) > (size_t) UINT32_MAX) {
            return false;
        }
        for (int g = 0; g < n_snap; ++g) {
            if ((int64_t) snap_rows[g] >= sout->ne[1] ||
                    !check_byte_range(sout, (size_t) snap_rows[g] * sout->nb[1], state_bytes, sout->nb[1], 1)) {
                return false;
            }
            const void * out_p = (const char *) sout->data + (size_t) snap_rows[g] * sout->nb[1];
            if (ing_bytes > 0 && ranges_overlap(out_p, state_bytes, ing_p, ing_bytes)) {
                return false;
            }
        }
        if (s_ckpt_tensors && s_ckpt_tensors[i]) {
            const ggml_tensor * sc = s_ckpt_tensors[i];
            if (!validate_cuda_tensor(sc, be_dev, dev_buft) || sc->type != GGML_TYPE_F32 || !s_ckpt_offs ||
                    (s_ckpt_offs[i] % sizeof(float)) != 0 ||
                    !check_byte_range(sc, s_ckpt_offs[i], state_bytes, state_bytes, 1)) {
                return false;
            }
            const void * ckpt_p = (const char *) sc->data + s_ckpt_offs[i];
            if (ing_bytes > 0 && ranges_overlap(ckpt_p, state_bytes, ing_p, ing_bytes)) {
                return false;
            }
            for (int g = 0; g < n_snap; ++g) {
                const void * out_p = (const char *) sout->data + (size_t) snap_rows[g] * sout->nb[1];
                if (ranges_overlap(ckpt_p, state_bytes, out_p, state_bytes)) {
                    return false;
                }
            }
        }
        if (ingr_dst_tensors && ingr_dst_tensors[i]) {
            if (k_emit_ingr <= 0 || !ingr_dst_offs) {
                return false;
            }
            const ggml_tensor * idst = ingr_dst_tensors[i];
            if (!validate_cuda_tensor(idst, be_dev, dev_buft) || idst->type != GGML_TYPE_F32 ||
                    (ingr_dst_offs[i] % sizeof(float)) != 0 ||
                    !check_byte_range(idst, ingr_dst_offs[i], (size_t) k_emit_ingr * ingr_row_bytes,
                                      (size_t) k_emit_ingr * ingr_row_bytes, 1)) {
                return false;
            }
            const void * idst_p     = (const char *) idst->data + ingr_dst_offs[i];
            const size_t idst_bytes = (size_t) k_emit_ingr * ingr_row_bytes;
            if (ing_bytes > 0 && ranges_overlap(idst_p, idst_bytes, ing_p, ing_bytes)) {
                return false;
            }
            for (int g = 0; g < n_snap; ++g) {
                const void * out_p = (const char *) sout->data + (size_t) snap_rows[g] * sout->nb[1];
                if (ranges_overlap(idst_p, idst_bytes, out_p, state_bytes)) {
                    return false;
                }
            }
            if (s_ckpt_tensors && s_ckpt_tensors[i]) {
                const void * ckpt_p = (const char *) s_ckpt_tensors[i]->data + s_ckpt_offs[i];
                if (ranges_overlap(idst_p, idst_bytes, ckpt_p, state_bytes)) {
                    return false;
                }
            }
        }
    }

    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();
    const bool warpsum4 = q4_gdn_fast_commit_warpsum4_enabled();
    ggml_cuda_q4_gdn_fast_commit_log_engaged("1-launch all-layer SSM replay/commit");

    for (int i0 = 0; i0 < n_layers; i0 += Q4_GDN_MAX_SSM_LAYERS) {
        const int n = std::min(Q4_GDN_MAX_SSM_LAYERS, n_layers - i0);
        q4_gdn_ssm_commit_args args = {};
        args.n_layers    = n;
        args.n_steps     = n_steps;
        args.n_snap      = n_snap;
        args.k_ckpt_step = k_ckpt_step;
        args.k_emit_ingr = k_emit_ingr;
        args.ingr_off_b  = ingr_off_b;
        for (int t = 0; t < n_steps; ++t) {
            args.step_rows[t] = step_rows[t];
        }
        for (int g = 0; g < n_snap; ++g) {
            args.snap_rows[g] = snap_rows[g];
        }

        uint32_t max_hv = 1u;
        for (int k = 0; k < n; ++k) {
            const int idx = i0 + k;
            max_hv = std::max(max_hv, hv_per_layer[idx]);
            args.layers[k].s_in             = (const float *) ((const char *) s_in_tensors[idx]->data + s_in_offs[idx]);
            args.layers[k].ingr             = n_steps > 0
                ? (const float *) ((const char *) ingr_tensors[idx]->data + ingr_offs[idx])
                : nullptr;
            args.layers[k].s_out_base       = (float *) s_out_tensors[idx]->data;
            args.layers[k].s_ckpt           = (s_ckpt_tensors && s_ckpt_tensors[idx])
                ? (float *) ((char *) s_ckpt_tensors[idx]->data + s_ckpt_offs[idx])
                : nullptr;
            args.layers[k].ingr_dst         = (ingr_dst_tensors && ingr_dst_tensors[idx])
                ? (float *) ((char *) ingr_dst_tensors[idx]->data + ingr_dst_offs[idx])
                : nullptr;
            args.layers[k].s_out_row_floats = (uint32_t) (s_out_tensors[idx]->nb[1] / sizeof(float));
            args.layers[k].hv               = (uint16_t) hv_per_layer[idx];
            args.layers[k].ingr_w           = (uint16_t) ingr_w_per_layer[idx];
        }

        const dim3 grid((unsigned) max_hv, (unsigned) n, (unsigned) (S_v / 16));
        const dim3 block(32u, 4u, 1u);
        if (warpsum4) {
            k_q4_gdn_fast_commit_ssm<true><<<grid, block, 0, stream>>>(args);
        } else {
            k_q4_gdn_fast_commit_ssm<false><<<grid, block, 0, stream>>>(args);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
#endif
}
