// MMVQ host entrypoints, caches, grouped kernels, and type-family dispatcher.
// Heavy per-type instantiations live in mmvq_types_{legacy,k,iq}.cu;
// MoE cache/table/fused kernels live in mmvq_moe.cu.

#include "mmvq_internal.cuh"
#include "amp-me.cuh"
#include "amp-mt.cuh"
#include "amp-mv.cuh"
#include "lsa-idx-q4-dot.cuh"

// fork AIPNEXTK BANKSKIP: the shared all-zero block that the MoE cache tables point at for the always-resident bank
// experts (moe-cache.cu; the bank call computes those experts). The filtered hit/miss kernels return early for such
// routes and write their own zeros instead of multiplying zeros. Null: off. The address is a
// host-side value per device, passed to the kernels as an argument (a device global failed with "invalid device
// symbol" once the expert pool held the card).
static const void * g_moe_bank_zero_host[GGML_CUDA_MAX_DEVICES] = {};
void ggml_cuda_moe_set_bank_zero(const void * zero) {
    g_moe_bank_zero_host[ggml_cuda_get_device()] = zero;
}
// fork AIPFIX P1CONC: while set, the zero-block pointer goes out with its low bit set and the kernels skip bank
// routes without writing them (the bank pass on a second stream writes those rows at the same time).
static bool g_moe_bank_zero_nowrite[GGML_CUDA_MAX_DEVICES] = {};
void ggml_cuda_moe_set_bank_zero_nowrite(bool on) {
    g_moe_bank_zero_nowrite[ggml_cuda_get_device()] = on;
}
bool ggml_cuda_moe_bank_zero_active() {
    return g_moe_bank_zero_host[ggml_cuda_get_device()] != nullptr;
}
static const void * moe_bank_zero_cur() {
    const int dev = ggml_cuda_get_device();
    const void * z = g_moe_bank_zero_host[dev];
    return z && g_moe_bank_zero_nowrite[dev] ? (const void *) ((uintptr_t) z | 1) : z;
}

namespace mmvq_detail {

MMVQ_INTERNAL const void * moe_bank_zero_cur() {
    return ::moe_bank_zero_cur();
}
MMVQ_INTERNAL bool sm86_iq4_reuse() {
    static const bool value = [] {
        const char * env = getenv("GGML_CUDA_SM86_IQ4_REUSE");
        return env == nullptr || env[0] != '0';
    }();
    return value;
}
MMVQ_INTERNAL bool sm86_q5_0_reuse() {
    static const bool value = [] {
        const char * env = getenv("GGML_CUDA_SM86_Q5_0_REUSE");
        return env == nullptr || env[0] != '0';
    }();
    return value;
}
MMVQ_INTERNAL bool qc4_nw1() {
    static const bool value = [] {
        const char * env = getenv("GGML_CUDA_QC4_NW1");
        return env != nullptr && env[0] == '1';
    }();
    return value;
}
MMVQ_INTERNAL int sm86_iq3_smem_grid_max_ncols(ggml_type type) {
    static const int value = [] {
        const char * env = getenv("GGML_CUDA_SM86_IQ3_SMEM_GRID");
        if (env == nullptr) {
            return -1;
        }
        const int n = atoi(env);
        return n == 1 ? MMVQ_MAX_BATCH_SIZE : (n <= 0 ? 0 : (n > MMVQ_MAX_BATCH_SIZE ? MMVQ_MAX_BATCH_SIZE : n));
    }();
    GGML_UNUSED(type);
    return value >= 0 ? value : 4;
}
MMVQ_INTERNAL int sm86_iq2_smem_grid_env() {
    static const int value = [] {
        const char * env = getenv("GGML_CUDA_SM86_IQ2_SMEM_GRID");
        if (env == nullptr) {
            return -1;
        }
        const int n = atoi(env);
        return n == 1 ? MMVQ_MAX_BATCH_SIZE : (n < 0 ? 0 : (n > MMVQ_MAX_BATCH_SIZE ? MMVQ_MAX_BATCH_SIZE : n));
    }();
    return value;
}
MMVQ_INTERNAL bool sm86_ptq1_reuse() {
    static const bool value = [] {
        const char * env = getenv("GGML_CUDA_SM86_PTQ1_REUSE");
        return env == nullptr || env[0] != '0';
    }();
    return value;
}
MMVQ_INTERNAL bool sm86_exact_reuse() {
    static const bool value = [] {
        const char * env = getenv("GGML_CUDA_SM86_EXACT_REUSE");
        return env == nullptr || env[0] != '0';
    }();
    return value;
}
MMVQ_INTERNAL bool lowbit_vdr2() {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_MMVQ_LOWBIT_VDR2");
        if (env == nullptr || env[0] == '\0') {
            return 0;
        }
        return env[0] == '1' ? 1 : 0;
    }();
    if (mode == 1) {
        static std::atomic_flag logged = ATOMIC_FLAG_INIT;
        if (!logged.test_and_set()) {
            GGML_LOG_INFO("%s: GGML_CUDA_MMVQ_LOWBIT_VDR2=1 (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL use vdr=2 on MMVQ; non-bit-exact)\n", __func__);
        }
    }
    return mode == 1;
}
MMVQ_INTERNAL int smallm_max_rows() {
    static const int value = [] {
        const char * env = getenv("GGML_CUDA_MMVQ_SMALLM");
        const int n = env == nullptr ? 0 : atoi(env);
        return n < 0 ? 0 : n;
    }();
    return value;
}

MMVQ_INTERNAL int smallm_rpb() {
    static const int value = [] {
        const char * env = getenv("GGML_CUDA_MMVQ_SMALLM");
        const char * c = env ? strchr(env, ':') : nullptr;
        const int r = c ? atoi(c + 1) : 2;
        return r == 1 ? 1 : 2;
    }();
    return value;
}

MMVQ_INTERNAL int thin_max_rows() {
    static const int value = [] {
        const char * env = getenv("GGML_CUDA_MMVQ_THIN");
        const int n = env == nullptr ? 0 : atoi(env);
        return n < 0 ? 0 : n;
    }();
    return value;
}

MMVQ_INTERNAL int thin_nwarps() {
    static const int value = [] {
        const char * env = getenv("GGML_CUDA_MMVQ_THIN_NWARPS");
        return env != nullptr && atoi(env) == 8 ? 8 : 4;
    }();
    return value;
}

MMVQ_INTERNAL bool moe_rank_major_env() {
    static const bool value = [] { const char * e = getenv("GGML_MOE_MMV_RANK_MAJOR"); return e && atoi(e) != 0; }();
    return value;
}

MMVQ_INTERNAL void switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, bool allow_small_k) {
    if (switch_type_legacy(vx, type_x, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst,
            stride_row_x, stride_col_y, stride_col_dst, nchannels_x, nchannels_y, nchannels_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_x, nsamples_dst,
            stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k)) {
        return;
    }
    if (switch_type_k(vx, type_x, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst,
            stride_row_x, stride_col_y, stride_col_dst, nchannels_x, nchannels_y, nchannels_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_x, nsamples_dst,
            stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k)) {
        return;
    }
    if (switch_type_iq(vx, type_x, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst,
            stride_row_x, stride_col_y, stride_col_dst, nchannels_x, nchannels_y, nchannels_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_x, nsamples_dst,
            stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k)) {
        return;
    }
    GGML_ABORT("fatal error");
}

} // namespace mmvq_detail

static inline void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, bool allow_small_k = true) {
    mmvq_detail::switch_type(vx, type_x, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst,
        stride_row_x, stride_col_y, stride_col_dst, nchannels_x, nchannels_y, nchannels_dst,
        stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_x, nsamples_dst,
        stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, allow_small_k);
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type) || ggml_type_is_exl3_nt(type)) {
        return false;
    }
#if !defined(GGML_USE_HIP)
    if (type == GGML_TYPE_PTQ1_0 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING) {
        return ne11 <= 8; // the V6 reuse lane kernel beats the MMQ tile at width 8 too
    }
#endif
    // Per-type MMVQ width ceiling override for kernel tuning sweeps, e.g.
    // GGML_MMVQ_NMAX="q6_K=5,iq4_xs=8" (batches above the ceiling go to MMQ when it
    // supports the type). Read once; unset = no override.
    {
        static const std::string spec = [] { const char * e = getenv("GGML_MMVQ_NMAX"); return std::string(e ? e : ""); }();
        if (!spec.empty()) {
            const char * tn = ggml_type_name(type);
            const size_t tl = strlen(tn);
            size_t pos = 0;
            while (pos < spec.size()) {
                size_t end = spec.find(',', pos); if (end == std::string::npos) end = spec.size();
                size_t eq = spec.find('=', pos);
                if (eq != std::string::npos && eq < end && eq - pos == tl && spec.compare(pos, tl, tn) == 0) {
                    return ne11 <= atoll(spec.c_str() + eq + 1);
                }
                pos = end + 1;
            }
        }
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 3090 Ti (m=4096 k=14336 sweep, W58 width-5..8 MMVQ cells vs MMQ):
                        // MMQ at widths 5..8 costs the same as its width-9 tile, and for the K-quants that is
                        // already below the width-5 MMVQ cell (q5_K +8%, q6_K +7%, q4_K +2%); iq4_xs/q5_0 keep MMVQ
                        // through width 8 (MMQ 10-20% slower there).
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_NVFP4: // RTX 3090 3-way ABCCBA: MMQ beats NVFP4 MMVQ by 1.73x-5.70x at widths 5..8 (GGML_MMVQ_NMAX=nvfp4=8 restores)
                return ne11 <= 4; // [KQROWS] widths 5..8 can still reach MMVQ through ggml_cuda_kqrows_wants (route)
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DGX_SPARK) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.

template <ggml_type type, bool small_k>
__launch_bounds__(calc_nwarps(type, 1, get_device_table_id(), small_k, false, false)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_group(const mmvq_group_args g, const uint32_t ncols_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint3 one_fd) {
    const uint32_t b = blockIdx.x;
    int      k  = 0;
    uint32_t b0 = 0;
    while (k < g.n - 1 && b >= g.blk_end[k]) {
        b0 = g.blk_end[k];
        ++k;
    }
    const ggml_cuda_mm_fusion_args_device fusion{};
    mul_mat_vec_q_body<type, 1, false, small_k, false, false, false, false, true, 0>(
        g.vx[k], g.vy[k], nullptr, fusion, g.dst[k], ncols_x, make_uint3(0, 0, 0), stride_row_x, stride_col_y, g.nrows[k],
        one_fd, 0, 0, 0, one_fd, 0, 0, 0, g.nrows[k], b - b0);
}

// fork (INKGLUE MMGV): the same grouping at verify widths 5..8: each member runs the plain ncols_dst 5..8 kernel body
// (mul_mat_vec_q<type, NC, false> with the default flags, as mul_mat_vec_q_switch_ncols_dst cases 5..8 launch it) on its
// own row blocks, so every output is bit-identical to the separate launches. Kernel next to the body it must share.
// check_rows as the separate launch picks it (false when every member's rows fill whole row blocks): the guarded loop
// keeps the compiler from sharing each row's weight loads across the NC columns (measured 2.5x slower at NC 5).
template <ggml_type type, int NC, bool check_rows>
__launch_bounds__(calc_nwarps(type, NC, get_device_table_id(), false, false, false)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_group_nc(const mmvq_group_args g, const uint32_t ncols_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint3 one_fd) {
    const uint32_t b = blockIdx.x;
    int      k  = 0;
    uint32_t b0 = 0;
    while (k < g.n - 1 && b >= g.blk_end[k]) {
        b0 = g.blk_end[k];
        ++k;
    }
    const ggml_cuda_mm_fusion_args_device fusion{};
    mul_mat_vec_q_body<type, NC, false, false, false, false, false, false, check_rows, 0>(
        g.vx[k], g.vy[k], nullptr, fusion, g.dst[k], ncols_x, make_uint3(0, 0, 0), stride_row_x, stride_col_y, g.nrows[k],
        one_fd, 0, 0, 0, one_fd, 0, 0, 0, g.nrows[k], b - b0);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int ncols>
static void mul_mat_vec_q5_K_batch_head_launch(
        const void * vx, const block_q8_1 * y, float * dst, int nrows, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const auto dims = calc_launch_params<GGML_TYPE_Q5_K>(ncols, nrows, 1, 1, warp_size, MMVQ_PARAMETERS_GENERIC);
    const ggml_cuda_kernel_launch_params launch(dims.first, dims.second, 0, stream);
    const uint3 one = init_fastdiv_values(1);
    const ggml_cuda_mm_fusion_args_device fusion{};
    auto launch_rows = [&](auto check_rows_tag) {
        constexpr bool check_rows = decltype(check_rows_tag)::value;
        ggml_cuda_kernel_launch(mul_mat_vec_q<GGML_TYPE_Q5_K, ncols, false, false, false, true, false, false, check_rows>, launch,
                vx, y, nullptr, fusion, dst, 2560, make_uint3(0, 0, 0), 10, 80, nrows,
                one, 0, 0, 0, one, 0, 0, 0, nrows);
    };
    const int rows_per_block = calc_rows_per_block(GGML_TYPE_Q5_K, ncols, MMVQ_PARAMETERS_GENERIC, false, dims.second.y);
    if (nrows % rows_per_block == 0) {
        launch_rows(std::false_type{});
    } else {
        launch_rows(std::true_type{});
    }
}
#endif

bool ggml_cuda_q8_cacheable(const ggml_backend_cuda_context & ctx, size_t q8_bytes) {
    static const bool q8_cache_disabled = getenv("GGML_CUDA_Q8CACHE") != nullptr && atoi(getenv("GGML_CUDA_Q8CACHE")) == 0;
    // Main stream only: a sibling stream could consume the buffer with no cross-stream ordering.
    return !ctx.scratch_borrowed && !q8_cache_disabled && q8_bytes <= (1u << 20) && ctx.curr_stream_no == 0;
}

// The q8_1 layout depends on the weight type only through the IQ4_XS swizzle (quantize_row_q8_1_cuda), so the
// cache keys on that layout, not on the type (#89a).
static bool ggml_cuda_q8_cache_swizzle(ggml_type type_src0) {
    return type_src0 == GGML_TYPE_IQ4_XS;
}

static ggml_backend_cuda_context::q8_cache_entry * ggml_cuda_q8_cache_find(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
                                                                           ggml_type type_src0, size_t q8_bytes, int64_t ne10_padded) {
    const bool swizzle = ggml_cuda_q8_cache_swizzle(type_src0);
    for (auto & e : ctx.q8_cache.entries) {
        if (e.epoch == ctx.graph_epoch && e.src1 == src1 && e.data == src1->data && e.size == q8_bytes &&
            e.ne10_padded == ne10_padded && e.swizzle_iq4 == swizzle && e.dev == ctx.device) {
            return &e;
        }
    }
    return nullptr;
}

// [MOEGAP Q8SHARE] lookup only: the cached buffer of (src1, layout) in this graph eval, or nullptr
char * ggml_cuda_q8_cache_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type_src0,
                                 size_t q8_bytes, int64_t ne10_padded) {
    ggml_backend_cuda_context::q8_cache_entry * qe = ggml_cuda_q8_cache_find(ctx, src1, type_src0, q8_bytes, ne10_padded);
    if (qe == nullptr) {
        return nullptr;
    }
    qe->last_use = ++ctx.q8_cache.tick;
    ctx.fusion_stats.q8_cache_hits++;
    return qe->ptr;
}

char * ggml_cuda_q8_cache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type_src0,
                                size_t q8_bytes, int64_t ne10_padded) {
    auto & qc = ctx.q8_cache;
    ggml_backend_cuda_context::q8_cache_entry * qe = ggml_cuda_q8_cache_find(ctx, src1, type_src0, q8_bytes, ne10_padded);
    if (qe == nullptr) {
        // replace an entry from an older graph eval first, else the least recently used one
        qe = &qc.entries[0];
        for (int k = 0; k < qc.n; ++k) {
            auto & e = qc.entries[k];
            if (e.epoch != ctx.graph_epoch) {
                qe = &e;
                break;
            }
            if (e.last_use < qe->last_use) {
                qe = &e;
            }
        }
    }
    qe->last_use = ++qc.tick;
    if (qe->dev != ctx.device || qe->cap < q8_bytes) {
        // Never free a buffer here: a CUDA graph captured earlier may still replay
        // kernels that point at it (several graphs per context with --n-cpu-moe splits).
        // Retire it and release everything at context teardown instead.
        if (qe->ptr != nullptr) {
            qc.retired.push_back({ qe->ptr, qe->cap, qe->dev });
        }
        // Plain device memory, not pool memory: the pool frees strict LIFO, and this
        // buffer is taken while transient pool allocations sit below it. CUDA graph
        // capture runs in relaxed mode, which allows cudaMalloc during capture.
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &qe->ptr, q8_bytes, ctx.device));
        qe->cap = q8_bytes;
        qe->dev = ctx.device;
    }
    qe->src1        = src1;
    qe->data        = src1->data;
    qe->epoch       = ctx.graph_epoch;
    qe->size        = q8_bytes;
    qe->ne10_padded = ne10_padded;
    qe->swizzle_iq4 = ggml_cuda_q8_cache_swizzle(type_src0);
    return qe->ptr;
}

// [Q4P_SIDE / Q4-AUX-STREAM] Stream-1 shared-quantize cache (default ON under GGML_CUDA_Q4_AUX_STREAM=1):
// disjoint device buffers from ctx.q8_cache so side-stream GEMVs sharing one src1 (e.g. Q/K/V or shared
// expert gate/up) quantize src1 once per side run with no cross-stream aliasing and no common.cuh edit.
static bool ggml_cuda_mmvq_env_bool_default(const char * name, bool default_val) {
    const char * e = getenv(name);
    if (e == nullptr || *e == '\0') {
        return default_val;
    }
    if (isdigit((unsigned char) e[0]) || ((e[0] == '-' || e[0] == '+') && isdigit((unsigned char) e[1]))) {
        return atoi(e) != 0;
    }
    auto ieq = [](const char * a, const char * b) {
        while (*a && *b) {
            if (tolower((unsigned char) *a) != tolower((unsigned char) *b)) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (ieq(e, "off") || ieq(e, "false") || ieq(e, "no")) {
        return false;
    }
    if (ieq(e, "on") || ieq(e, "true") || ieq(e, "yes")) {
        return true;
    }
    return default_val;
}

static bool ggml_cuda_q4p_side_q8_enabled() {
    static const bool on = [] {
        return ggml_cuda_mmvq_env_bool_default("GGML_CUDA_Q4_AUX_STREAM", true) &&
               ggml_cuda_mmvq_env_bool_default("GGML_CUDA_Q4P_SIDE", true);
    }();
    return on;
}

struct ggml_cuda_q8_side_cache_state {
    ggml_backend_cuda_context::q8_cache_entry entries[2];
    uint64_t tick = 0;
    std::vector<ggml_backend_cuda_context::retired_buf> retired;
};

static std::mutex g_q8_side_cache_mtx;
static std::unordered_map<const ggml_backend_cuda_context *, ggml_cuda_q8_side_cache_state> g_q8_side_cache;

void ggml_cuda_q8_cache_side_free(const ggml_backend_cuda_context * ctx) {
    ggml_cuda_q8_side_cache_state st;
    {
        std::lock_guard<std::mutex> lock(g_q8_side_cache_mtx);
        auto it = g_q8_side_cache.find(ctx);
        if (it == g_q8_side_cache.end()) {
            return;
        }
        st = std::move(it->second);
        g_q8_side_cache.erase(it);
    }
    auto free_buf = [](char * ptr, int dev) {
        if (ptr != nullptr) {
            ggml_cuda_set_device(dev);
            CUDA_CHECK(cudaFree(ptr));
        }
    };
    for (const auto & e : st.entries) {
        free_buf(e.ptr, e.dev);
    }
    for (const auto & r : st.retired) {
        free_buf(r.ptr, r.dev);
    }
}

static bool ggml_cuda_q8_side_cacheable(const ggml_backend_cuda_context & ctx, size_t q8_bytes) {
    static const bool q8_cache_disabled = getenv("GGML_CUDA_Q8CACHE") != nullptr && atoi(getenv("GGML_CUDA_Q8CACHE")) == 0;
    return ggml_cuda_q4p_side_q8_enabled() && !ctx.scratch_borrowed && !q8_cache_disabled &&
           q8_bytes <= (1u << 20) && ctx.curr_stream_no == 1 &&
           ctx.concurrent_stream_context.concurrent_events.empty();
}

static char * ggml_cuda_q8_side_cache_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
                                             ggml_type type_src0, size_t q8_bytes, int64_t ne10_padded) {
    const bool swizzle = ggml_cuda_q8_cache_swizzle(type_src0);
    std::lock_guard<std::mutex> lock(g_q8_side_cache_mtx);
    auto it = g_q8_side_cache.find(&ctx);
    if (it == g_q8_side_cache.end()) {
        return nullptr;
    }
    auto & qc = it->second;
    for (auto & e : qc.entries) {
        if (e.ptr != nullptr && e.epoch == ctx.graph_epoch && e.src1 == src1 && e.data == src1->data &&
            e.size == q8_bytes && e.ne10_padded == ne10_padded && e.swizzle_iq4 == swizzle && e.dev == ctx.device) {
            e.last_use = ++qc.tick;
            ctx.fusion_stats.q8_cache_hits++;
            return e.ptr;
        }
    }
    return nullptr;
}

static char * ggml_cuda_q8_side_cache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
                                            ggml_type type_src0, size_t q8_bytes, int64_t ne10_padded) {
    const bool swizzle = ggml_cuda_q8_cache_swizzle(type_src0);
    std::lock_guard<std::mutex> lock(g_q8_side_cache_mtx);
    auto & qc = g_q8_side_cache[&ctx];
    ggml_backend_cuda_context::q8_cache_entry * qe = nullptr;
    for (auto & e : qc.entries) {
        if (e.epoch == ctx.graph_epoch && e.src1 == src1 && e.data == src1->data && e.size == q8_bytes &&
            e.ne10_padded == ne10_padded && e.swizzle_iq4 == swizzle && e.dev == ctx.device) {
            qe = &e;
            break;
        }
    }
    if (qe == nullptr) {
        qe = &qc.entries[0];
        for (auto & e : qc.entries) {
            if (e.epoch != ctx.graph_epoch) {
                qe = &e;
                break;
            }
            if (e.last_use < qe->last_use) {
                qe = &e;
            }
        }
    }
    if (qe->ptr == nullptr || qe->dev != ctx.device || qe->cap < q8_bytes) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 10000
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(ctx.stream(), &cap_st) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (cap_st != cudaStreamCaptureStatusNone) {
            // Never call cudaMalloc during capture (required for cudaStreamCaptureModeGlobal); caller uses pool scratch.
            return nullptr;
        }
#endif
        const size_t alloc_bytes = std::max<size_t>(q8_bytes, 256u << 10);
        if (qe->ptr != nullptr) {
            qc.retired.push_back({ qe->ptr, qe->cap, qe->dev });
        }
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &qe->ptr, alloc_bytes, ctx.device));
        qe->cap = alloc_bytes;
        qe->dev = ctx.device;
    }
    qe->last_use    = ++qc.tick;
    qe->src1        = src1;
    qe->data        = src1->data;
    qe->epoch       = ctx.graph_epoch;
    qe->size        = q8_bytes;
    qe->ne10_padded = ne10_padded;
    qe->swizzle_iq4 = swizzle;
    return qe->ptr;
}

int ggml_cuda_iq4xs_wide_max_ncols() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ggml_cuda_iq4xs_wide_mr() == 0) {
        return 0;
    }
    return ggml_cuda_iq4xs_wide_48_enabled() ? IQ4XS_WIDE_MAX_N_EXT : IQ4XS_WIDE_MAX_N;
#else
    return 0;
#endif
}

bool ggml_cuda_mul_mat_iq4xs_wide_try(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (src0->type != GGML_TYPE_IQ4_XS || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            ggml_cuda_iq4xs_wide_mr() == 0) {
        return false;
    }
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne11 = src1->ne[1];
    const int max_n = ggml_cuda_iq4xs_wide_48_enabled() ? IQ4XS_WIDE_MAX_N_EXT : IQ4XS_WIDE_MAX_N;
    if (ne11 < IQ4XS_WIDE_MIN_N || ne11 > max_n ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            ne00 <= 0 || ne00 % QK_K != 0 || ne00 > std::numeric_limits<int>::max() || src1->ne[0] != ne00 ||
            ne01 <= 0 || ne01 % 16 != 0 || ne01 > std::numeric_limits<int>::max() ||
            src0->nb[1] % ggml_type_size(src0->type) != 0 || src1->nb[0] != sizeof(float) || src1->nb[1] % sizeof(float) != 0 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 ||
            (uintptr_t) src0->data % alignof(uint2) != 0 || src0->nb[1] % alignof(uint2) != 0) {
        return false;
    }
    // 21-32 columns with a long K (the FFN down projection): MMQ measured equal or faster (102 vs 108 us at 5120x17408, w24)
    if (ne11 > 20 && ne11 <= IQ4XS_WIDE_MAX_N && ne00 >= 16384) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    ggml_cuda_mul_mat_iq4xs_wide(ctx, src0->data, (const float *) src1->data, (float *) dst->data,
                                 (int) ne00, (int) ne01, (int) ne11,
                                 src0->nb[1] / ggml_type_size(src0->type), src1->nb[1] / sizeof(float), dst->nb[1] / sizeof(float));
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
#endif
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, bool convrot) {
    if (g15_q4u_s4_active() && (g15_q4u_s4_touches(src0) || (fusion && fusion->gate && g15_q4u_s4_touches(fusion->gate)))) {
        GGML_ABORT("%s: Q4U-packed tensor reached unhooked mmvq (%s)", __func__, src0->name);
    }
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);
    GGML_ASSERT(!convrot || (!ids && !fusion));

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(ids || dst->ne[1] == 1 || (dst->ne[1] <= 8 && fusion->gate &&
                !fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale &&
                (src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_Q4_K)));
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // NANO-CLIMB unit A: batch-1 Q8_0 x F32 dense mat-vec (LLAMA_NANO_Q8MV=1, default off)
    if (src0->type == GGML_TYPE_Q8_0 && !ids && !fusion && !convrot &&
            ggml_cuda_q8dense_mul_mat(ctx, src0, src1, dst)) {
        return;
    }

    // NEONKERN NK_DENSE_TC: Ampere int8 dense Q8_0 matmul, weights with >= 16385 rows at T=4..8 (default ON, GGML_CUDA_NK_DENSE_TC=0 = off)
    if (src0->type == GGML_TYPE_Q8_0 && !ids && !fusion && !convrot &&
            ggml_cuda_nk_dense_tc_mul_mat(ctx, src0, src1, dst)) {
        return;
    }

    // INKNVFP4K Q8A16: plain Q8_0 decode products on f32 activations, no q8_1 quantize (GGML_CUDA_Q8A16=0 = off)
    if (src0->type == GGML_TYPE_Q8_0 && !fusion && !convrot &&
            (ids ? (ids->ne[1] == 1 ? ggml_cuda_q8a16_mul_mat_id(ctx, src0, src1, ids, dst)
                                    : ggml_cuda_q8a16_moe_mul_mat_id(ctx, src0, src1, ids, dst)) // INKNVFP4K T = 2..8, deduped
                 : ggml_cuda_q8a16_wanted(ctx, src0, src1->ne[1]) && ggml_cuda_q8a16_mul_mat(ctx, src0, src1, dst))) {
        return;
    }

    if (src0->type == GGML_TYPE_Q8_0 && !ids && !fusion && !convrot && src1->ne[1] > 1) {
        ctx.fusion_stats.verify_mmvq++;
    }

    bool q8p_src0 = false;
    bool q8p_gate = false;
    bool q8p_sh   = false;
    if (ggml_cuda_q8p_active()) {
        const ggml_cuda_q8p_state st_src0 = ggml_cuda_q8p_classify(src0);
        const ggml_cuda_q8p_state st_gate = (fusion && fusion->gate) ? ggml_cuda_q8p_classify(fusion->gate) : GGML_CUDA_Q8P_NONE;
        const ggml_cuda_q8p_state st_su   = (fusion && fusion->shared_up) ? ggml_cuda_q8p_classify(fusion->shared_up) : GGML_CUDA_Q8P_NONE;
        const ggml_cuda_q8p_state st_sg   = (fusion && fusion->shared_gate) ? ggml_cuda_q8p_classify(fusion->shared_gate) : GGML_CUDA_Q8P_NONE;
        if (st_src0 == GGML_CUDA_Q8P_INCOMPAT || st_gate == GGML_CUDA_Q8P_INCOMPAT ||
                st_su == GGML_CUDA_Q8P_INCOMPAT || st_sg == GGML_CUDA_Q8P_INCOMPAT ||
                ggml_cuda_q8p_touches(src1) || ggml_cuda_q8p_touches(dst)) {
            GGML_ABORT("q8p: incompatible view of planar Q8_0 tensor reached MMVQ ('%s')", src0->name);
        }
        q8p_src0 = st_src0 == GGML_CUDA_Q8P_PLANAR;
        q8p_gate = st_gate == GGML_CUDA_Q8P_PLANAR;
        q8p_sh   = st_su == GGML_CUDA_Q8P_PLANAR || st_sg == GGML_CUDA_Q8P_PLANAR;
    }
    if (q8p_src0 || q8p_gate || q8p_sh) {
        const bool q8p_fused_ok = fusion != nullptr && !q8p_sh && !ids && !convrot &&
            src0->type == GGML_TYPE_Q8_0 && ne11 == 1 && ne02 == 1 && ne03 == 1 &&
            ne12 == 1 && ne13 == 1 && ne2 == 1 && ne3 == 1 &&
            fusion->x_scale == nullptr && fusion->gate_scale == nullptr;
        if (!q8p_fused_ok) {
            GGML_ABORT("q8p: unsupported MMVQ path on planar Q8_0 tensor '%s' (fusion=%d, ids=%d, ne11=%lld)",
                src0->name, fusion != nullptr ? 1 : 0, ids != nullptr ? 1 : 0, (long long) ne11);
        }
    }

    // [AMP_MV] one-column plain weights on Ampere (amp-mv.cuh; GGML_CUDA_AMP_MV=0 = off)
    if (!ids && !convrot && ne11 == 1 && !q8p_src0 && !q8p_gate && !q8p_sh && ggml_cuda_amp_mv_try(ctx, src0, src1, dst, fusion)) {
        return;
    }
    // [AMP_MT] 2 to 8 columns of plain K-quant weights on Ampere (amp-mt.cuh; GGML_CUDA_AMP_MT=0 = off)
    if (!ids && !convrot && ne11 > 1 && ggml_cuda_amp_mt_try(ctx, src0, src1, dst, fusion)) {
        return;
    }

    // [AMP_ME] the selected experts of 1 to 8 tokens (amp-me.cuh; GGML_CUDA_AMP_ME=0 = off)
    if (ids && !convrot && !q8p_src0 && !q8p_gate && !q8p_sh && ggml_cuda_amp_me_try(ctx, src0, src1, ids, dst, fusion)) {
        return;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Other types, fused/batched ops and unsupported layouts keep the existing MMVQ route.
    if (src0->type == GGML_TYPE_IQ4_XS && ggml_cuda_iq4xs_k4_variant() != IQ4XS_K4_OFF &&
            !ids && !fusion && !convrot && ne1 >= ggml_cuda_iq4xs_k4_min_n() && ne1 <= 8 &&
            ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            ne00 > 0 && ne00 % QK_K == 0 && ne00 <= std::numeric_limits<int>::max() &&
            ne01 > 0 && ne01 % IQ4XS_TC_ROWS == 0 && ne01 <= std::numeric_limits<int>::max() &&
            nb01 % ts_src0 == 0 && nb11 % ts_src1 == 0 && nb1 % ts_dst == 0 &&
            (uintptr_t) src0->data % alignof(uint2) == 0) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE) {
            if (ggml_cuda_iq4xs_k4_variant() == IQ4XS_K4A) {
                ggml_cuda_mul_mat_iq4xs_k4<true>(ctx, src0->data, src1_d, dst_d, ne00, ne01, ne1,
                                               nb01 / ts_src0, nb11 / ts_src1, nb1 / ts_dst);
            } else {
                ggml_cuda_mul_mat_iq4xs_k4<false>(ctx, src0->data, src1_d, dst_d, ne00, ne01, ne1,
                                                nb01 / ts_src0, nb11 / ts_src1, nb1 / ts_dst);
            }
            return;
        }
    }
#endif

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    // [Q4P-MOEG] Opt-in device-hit-list grouped MoE GEMV for IQ4_XS gate/up and Q4_K down (GGML_CUDA_Q4P_MOEG=1|check).
    ggml_cuda_pool_alloc<float> moeg_check_buf(ctx.pool());
    bool moeg_check_active = false;
    if (ids != nullptr && !convrot && ggml_cuda_q4p_moeg_mode() != 0) {
        if (ggml_cuda_q4p_moeg_mode() == 2) {
            if ((src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_Q4_K) &&
                    ne2 >= 1 && ne2 <= 8 && ne1 >= 1 && ne1 * ne2 <= 64 && ne3 == 1) {
                moeg_check_buf.alloc((size_t) ne01 * ne1 * ne2);
                moeg_check_active = ggml_cuda_q4p_moeg_try_mmid(ctx, src0, src1, ids, dst, fusion, moeg_check_buf.ptr);
            }
        } else if (ggml_cuda_q4p_moeg_try_mmid(ctx, src0, src1, ids, dst, fusion, nullptr)) {
            return;
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_bytes = ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1;

    // Shared-quantize cache: reuse an earlier quantization when the same src1 tensor is
    // consumed again in this graph eval with the same layout (see q8_cache in common.cuh).
    // The layout depends on src0->type only through the IQ4_XS swizzle (quantize_row_q8_1_cuda).
    // ConvRot types and MUL_MAT_ID stay uncached; oversized batches fall back too.
    auto & qc = ctx.q8_cache;
    const bool q8_cacheable      = !convrot && ids == nullptr && ggml_cuda_q8_cacheable(ctx, q8_bytes);
    const bool q8_side_cacheable = !q8_cacheable && !convrot && ids == nullptr && ggml_cuda_q8_side_cacheable(ctx, q8_bytes);
    ggml_backend_cuda_context::q8_cache_entry * qe =
        q8_cacheable ? ggml_cuda_q8_cache_find(ctx, src1, src0->type, q8_bytes, ne10_padded) : nullptr;
    char * side_hit =
        q8_side_cacheable ? ggml_cuda_q8_side_cache_lookup(ctx, src1, src0->type, q8_bytes, ne10_padded) : nullptr;
    const bool q8_hit = qe != nullptr || side_hit != nullptr;
    if (qe != nullptr) {
        qe->last_use = ++qc.tick;
    }

    ggml_cuda_pool_alloc<char> src1_q8_1_local(ctx.pool());
    char * src1_q8_1 = nullptr;

    // [FUSED_RELU2_Q8] the relu^2 producer right before this MUL_MAT_ID already wrote this exact layout
    char * fused_q8 = ids != nullptr && !convrot ? ggml_cuda_moe_fused_act_lookup(ctx, dst,
            src0->type == GGML_TYPE_IQ4_XS ? MOE_FUSED_LAYOUT_AOS_IQ4 : MOE_FUSED_LAYOUT_AOS, q8_bytes) : nullptr;

    if (fused_q8 != nullptr) {
        src1_q8_1 = fused_q8;
    } else if (q8_hit) {
        if (qe != nullptr) {
            ctx.fusion_stats.q8_cache_hits++;
            src1_q8_1 = qe->ptr;
        } else {
            src1_q8_1 = side_hit;
        }
    } else {
        if (q8_cacheable) {
            src1_q8_1 = ggml_cuda_q8_cache_claim(ctx, src1, src0->type, q8_bytes, ne10_padded);
        } else if (q8_side_cacheable) {
            src1_q8_1 = ggml_cuda_q8_side_cache_claim(ctx, src1, src0->type, q8_bytes, ne10_padded);
        }
        if (src1_q8_1 == nullptr) {
            src1_q8_1 = src1_q8_1_local.alloc(q8_bytes);
        }

        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        if (convrot) {
            ggml_cuda_convrot_quantize_q8_1(
                src1_d, src1_q8_1, ne10, s11, s12, s13,
                ne10_padded, ne11, ne12, ne13, stream);
        } else {
            quantize_row_q8_1_cuda(
                src1_d, nullptr, src1_q8_1, src0->type, ne10, s11, s12, s13,
                ne10_padded, ne11, ne12, ne13, stream);
        }
    }

    if (q8p_src0 || q8p_gate) {
        if (!ggml_cuda_q8p_mmvq_fused_t1(src0, fusion->gate, src1_q8_1, dst, fusion_local, stream)) {
            GGML_ABORT("q8p: planar Q8_0 fused T=1 MMVQ failed on tensor '%s'", src0->name);
        }
        return;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // [VGEMV] grouped Ampere routed-expert IQ4_XS/Q4_K GEMV reusing src1_q8_1 (GGML_CUDA_VGEMV_EXP=1, default off)
    if (ids && !convrot && ggml_cuda_vgemv_exp_try(ctx, src0, src1, src1_q8_1, ids, dst, fusion,
            stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, ids_stride)) {
        return;
    }
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // fork: restrict full-head column reuse to the helper graph's explicit output name.
    constexpr bool batch_head_warps = calc_nwarps(GGML_TYPE_Q5_K, 1, MMVQ_PARAMETERS_GENERIC) == 4 &&
                                     calc_nwarps(GGML_TYPE_Q5_K, 3, MMVQ_PARAMETERS_GENERIC) == 4 &&
                                     calc_nwarps(GGML_TYPE_Q5_K, 4, MMVQ_PARAMETERS_GENERIC) == 4;
    constexpr char batch_head_prefix[] = "mtp_chain_full_logits";
    if (batch_head_warps && src0->type == GGML_TYPE_Q5_K && !ids && !fusion && !convrot &&
            ne00 == 2560 && ne10 == 2560 && ne01 >= 65536 && ne01 <= std::numeric_limits<int>::max() / 10 &&
            (ne11 == 3 || ne11 == 4) && ne1 == ne11 &&
            ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 && ne2 == 1 && ne3 == 1 &&
            ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
            strncmp(dst->name, batch_head_prefix, sizeof(batch_head_prefix) - 1) == 0 &&
            ggml_cuda_info().devices[ctx.device].cc == 860) {
        const char * env = getenv("GGML_CUDA_MTP_Q5_BATCH_HEAD");
        if (env && strcmp(env, "1") == 0) {
            if (ne11 == 3) {
                mul_mat_vec_q5_K_batch_head_launch<3>(src0->data, (const block_q8_1 *) src1_q8_1, dst_d, ne01, stream);
            } else {
                mul_mat_vec_q5_K_batch_head_launch<4>(src0->data, (const block_q8_1 *) src1_q8_1, dst_d, ne01, stream);
            }
            return;
        }
    }
#endif

    // [KQROWS] plain 2D K-quant products at 2..8 columns on the row kernel (GGML_CUDA_KQ_ROWS=1, default off)
    {
        const bool any_fusion = fusion_local.gate || fusion_local.x_bias || fusion_local.gate_bias ||
                                fusion_local.x_scale || fusion_local.gate_scale || fusion_local.shared_up;
        if (!ids && !any_fusion && !convrot && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                ggml_cuda_kqrows_try(src0->type, src0->data, src1_q8_1, dst_d, ne00, ne01, ncols_dst, s01,
                    stride_col_y, stride_col_dst, ggml_cuda_info().devices[ctx.device].cc, stream)) {
            return;
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // [LSA_IDX_Q4] Q4_0 K=64 index scans (GGML_LSA_IDX_Q4_FAST=1, default off, bit-exact)
    if (!ids && !fusion && !convrot && ne10 == 64 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            ggml_cuda_lsa_idx_q4_dot_try(src0, src1_q8_1, dst_d, ncols_dst, stride_col_y, stride_col_dst, stream)) {
        return;
    }
#endif

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
    if (moeg_check_active) {
        ggml_cuda_q4p_moeg_bits_check(dst_d, moeg_check_buf.ptr, ne01, nchannels_dst, ncols_dst,
            stride_channel_dst, stride_col_dst, stream);
    }
}

// fork (INKGLUE): grouped single-column MMVQ (see mul_mat_vec_q_group). dsts[k] = MUL_MAT(src0_k, src1) with the same
// src1 and src0 type for every k; the caller (ggml_cuda_ink_mmgroup in ggml-cuda.cu) checks the layout. Takes the plain
// n = 1 route of ggml_cuda_mul_mat_vec_q (no ids, fusion or convrot), the same q8_1 activation (shared-quantize cache
// included) and the same kernel parameters, so each output is bit-identical. Returns false to fall back.
// one launch for n Q8_0 matvecs of width ne10 (member k reads the q8_1 activation vy[k]); the body, block shapes and
// small_k choice are mul_mat_vec_q's at ncols_dst 1, so every output is bit-identical to its own launch
static bool mmvq_group_launch(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n, const void * const * vy) {
    if (n < 1 || n > MMVQ_GROUP_MAX) {
        return false;
    }
    // NANO-CLIMB unit A: batch-1 Q8_0 x F32 dense group (LLAMA_NANO_Q8MV=1, default off; reads f32 src1, vy unused)
    if (ggml_cuda_q8dense_group(ctx, dsts, n, vy == nullptr)) {
        return true;
    }
    // NEONKERN NK_DENSE_TC: int8 TC group (default ON, GGML_CUDA_NK_DENSE_TC=0 = off; head-only unless MIN_ROWS is lowered) (reads each member's f32 src1; vy unused)
    if (ggml_cuda_nk_dense_tc_group(ctx, dsts, n, vy == nullptr)) {
        return true;
    }
    // INKNVFP4K Q8A16: f32-activation group (reads each member's f32 src1; vy unused)
    if (ggml_cuda_q8a16_group(ctx, dsts, n, vy == nullptr)) {
        return true;
    }
    for (int k = 0; k < n; ++k) {
        if (ggml_cuda_q8p_touches(dsts[k]->src[0])) {
            if (vy != nullptr) {
                GGML_ABORT("q8p: planar Q8_0 tensor '%s' reached native mmvq_group_launch", dsts[k]->src[0]->name);
            }
            return false;
        }
    }
    const ggml_type type = GGML_TYPE_Q8_0;
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const mmvq_parameter_table_id table_id = get_device_table_id(cc);
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || table_id == MMVQ_PARAMETERS_GB10) {
        return false; // should_halve_iters is GB10-only; keep the plain shapes
    }
    const int64_t ne10 = dsts[0]->src[1]->ne[0];
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * src0 = dsts[k]->src[0];
        if (src0->type != type || src0->ne[0] != ne10 || dsts[k]->src[1]->ne[0] != ne10 ||
                ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
    }
    if (vy == nullptr) {
        return true; // support check only
    }
    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    auto launch = [&](auto small_k_tag) {
        constexpr bool c_small_k = decltype(small_k_tag)::value;
        constexpr ggml_type t = GGML_TYPE_Q8_0;
        mmvq_group_args g{};
        g.n = n;
        uint32_t blk = 0;
        dim3 block_dims;
        for (int k = 0; k < n; ++k) {
            const int nrows = (int) dsts[k]->src[0]->ne[1];
            const std::pair<dim3, dim3> dims = calc_launch_params<t>(1, nrows, 1, 1, warp_size, table_id, c_small_k, false);
            blk += dims.first.x;
            block_dims  = dims.second;
            g.vx[k]     = dsts[k]->src[0]->data;
            g.vy[k]     = vy[k];
            g.dst[k]    = (float *) dsts[k]->data;
            g.blk_end[k] = blk;
            g.nrows[k]  = (uint32_t) nrows;
        }
        const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), block_dims, 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_group<t, c_small_k>, lp, g, (uint32_t) ne10,
            (uint32_t) (ne10 / ggml_blck_size(t)), (uint32_t) (ne10_padded / QK8_1), init_fastdiv_values(1));
    };

    // should_use_small_k of mul_mat_vec_q_switch_ncols_dst at ncols_dst 1 (Q8_0 is in none of its slow-type lists)
    constexpr int qk = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qk;
    constexpr int qi = ggml_cuda_type_traits<GGML_TYPE_Q8_0>::qi;
    constexpr int vdr = get_vdr_mmvq(GGML_TYPE_Q8_0);
    const int nwarps = calc_nwarps(GGML_TYPE_Q8_0, 1, table_id);
    const bool small_k = !GGML_CUDA_CC_IS_RDNA(cc) && nwarps > 1 && ne10/qk < nwarps * (vdr * warp_size / qi);
    if (small_k) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_mul_mat_vec_q_group_pre(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n, const void * const * vy) {
    return mmvq_group_launch(ctx, dsts, n, vy);
}

bool ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n) {
    if (n < 2 || n > MMVQ_GROUP_MAX) {
        return false;
    }
    const ggml_tensor * src1 = dsts[0]->src[1];
    const ggml_type     type = dsts[0]->src[0]->type;
    if (type != GGML_TYPE_Q8_0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || get_device_table_id(cc) == MMVQ_PARAMETERS_GB10) {
        return false;
    }
    const int64_t ne10 = src1->ne[0];
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * src0 = dsts[k]->src[0];
        if (dsts[k]->src[1] != src1 || src0->type != type || src0->ne[0] != ne10 ||
                ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
    }

    if (ggml_cuda_q8dense_group(ctx, dsts, n, false)) {
        return true; // NANO-CLIMB unit A: LLAMA_NANO_Q8MV=1 (no q8_1 copy needed)
    }
    if (ggml_cuda_nk_dense_tc_group(ctx, dsts, n, false)) {
        return true; // NEONKERN NK_DENSE_TC: no q8_1 copy needed
    }
    if (ggml_cuda_q8a16_group(ctx, dsts, n, false)) {
        return true; // INKNVFP4K Q8A16: no q8_1 copy needed
    }
    for (int k = 0; k < n; ++k) {
        if (ggml_cuda_q8p_touches(dsts[k]->src[0])) {
            return false;
        }
    }
    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_bytes    = ne10_padded * sizeof(block_q8_1)/QK8_1;

    // same as ggml_cuda_mul_mat_vec_q: reuse or fill the shared-quantize cache
    auto & qc = ctx.q8_cache;
    const bool q8_cacheable      = ggml_cuda_q8_cacheable(ctx, q8_bytes);
    const bool q8_side_cacheable = !q8_cacheable && ggml_cuda_q8_side_cacheable(ctx, q8_bytes);
    ggml_backend_cuda_context::q8_cache_entry * qe =
        q8_cacheable ? ggml_cuda_q8_cache_find(ctx, src1, type, q8_bytes, ne10_padded) : nullptr;
    char * side_hit =
        q8_side_cacheable ? ggml_cuda_q8_side_cache_lookup(ctx, src1, type, q8_bytes, ne10_padded) : nullptr;
    ggml_cuda_pool_alloc<char> src1_q8_1_local(ctx.pool());
    char * src1_q8_1 = nullptr;
    if (qe) {
        qe->last_use = ++qc.tick;
        ctx.fusion_stats.q8_cache_hits++;
        src1_q8_1 = qe->ptr;
    } else if (side_hit) {
        src1_q8_1 = side_hit;
    } else {
        src1_q8_1 = q8_cacheable      ? ggml_cuda_q8_cache_claim(ctx, src1, type, q8_bytes, ne10_padded)
                  : q8_side_cacheable ? ggml_cuda_q8_side_cache_claim(ctx, src1, type, q8_bytes, ne10_padded)
                                      : nullptr;
        if (src1_q8_1 == nullptr) {
            src1_q8_1 = src1_q8_1_local.alloc(q8_bytes);
        }
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const int64_t s12 = src1->nb[2] / sizeof(float);
        const int64_t s13 = src1->nb[3] / sizeof(float);
        quantize_row_q8_1_cuda((const float *) src1->data, nullptr, src1_q8_1, type, ne10, s11, s12, s13,
            ne10_padded, 1, 1, 1, stream);
    }
    const void * vy[MMVQ_GROUP_MAX];
    for (int k = 0; k < n; ++k) {
        vy[k] = src1_q8_1;
    }
    return mmvq_group_launch(ctx, dsts, n, vy);
}

// fork (INKGLUE MMGV): n (1..8) Q8_0 products of f32 src1s with 5..8 columns (a verify batch) in one launch, each member on
// the plain ncols_dst 5..8 body and launch shape (bit-identical). vy[k] = member k's q8_1 activation in
// ggml_cuda_mul_mat_vec_q's layout (column stride ne10_padded/QK8_1 blocks); vy == nullptr = support check only.
static bool mmvq_group_nc_launch(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n, const void * const * vy) {
    if (n < 1 || n > MMVQ_GROUP_MAX) {
        return false;
    }
    // NEONKERN NK_DENSE_TC: int8 TC group (default ON, GGML_CUDA_NK_DENSE_TC=0 = off; head-only unless MIN_ROWS is lowered) at verify widths (reads each member's f32 src1; vy unused)
    if (ggml_cuda_nk_dense_tc_group(ctx, dsts, n, vy == nullptr)) {
        return true;
    }
    // INKNVFP4K Q8A16: f32-activation group at the verify width (reads each member's f32 src1; vy unused)
    if (ggml_cuda_q8a16_group(ctx, dsts, n, vy == nullptr)) {
        return true;
    }
    for (int k = 0; k < n; ++k) {
        if (ggml_cuda_q8p_touches(dsts[k]->src[0])) {
            if (vy != nullptr) {
                GGML_ABORT("q8p: planar Q8_0 tensor '%s' reached native mmvq_group_nc_launch", dsts[k]->src[0]->name);
            }
            return false;
        }
    }
    constexpr ggml_type type = GGML_TYPE_Q8_0;
    const int NC = (int) dsts[0]->src[1]->ne[1];
    const int64_t ne10 = dsts[0]->src[1]->ne[0];
    if (NC < 5 || NC > 8) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const mmvq_parameter_table_id table_id = get_device_table_id(cc);
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || table_id != MMVQ_PARAMETERS_GENERIC) {
        return false;
    }
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * src0 = dsts[k]->src[0];
        const ggml_tensor * src1 = dsts[k]->src[1];
        const ggml_tensor * dst  = dsts[k];
        if (src1->type != GGML_TYPE_F32 || src1->ne[0] != ne10 || src1->ne[1] != NC || src1->ne[2] != 1 || src1->ne[3] != 1 ||
                src0->type != type || src0->ne[0] != ne10 || src0->ne[1] > INT_MAX ||
                src0->ne[2] != 1 || src0->ne[3] != 1 || !ggml_is_contiguous(src0) ||
                dst->type != GGML_TYPE_F32 || dst->ne[0] != src0->ne[1] || dst->ne[1] != NC || !ggml_is_contiguous(dst) ||
                ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
                (int64_t) ggml_cuda_mmvq_thin_max_rows() >= src0->ne[1]) {
            return false; // (the last: the [#45] thin launch would take this member)
        }
    }
    if (vy == nullptr) {
        return true;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    auto launch = [&](auto nc_tag) {
        constexpr int c_nc = decltype(nc_tag)::value;
        mmvq_group_args g{};
        g.n = n;
        uint32_t blk = 0;
        dim3 block_dims;
        for (int k = 0; k < n; ++k) {
            const int nrows = (int) dsts[k]->src[0]->ne[1];
            const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_nc, nrows, 1, 1, warp_size, table_id);
            blk += dims.first.x;
            block_dims   = dims.second;
            g.vx[k]      = dsts[k]->src[0]->data;
            g.vy[k]      = vy[k];
            g.dst[k]     = (float *) dsts[k]->data;
            g.blk_end[k] = blk;
            g.nrows[k]   = (uint32_t) nrows;
        }
        const int rpb = calc_rows_per_block(type, c_nc, table_id, false, block_dims.y, 0);
        bool full = true;
        for (int k = 0; k < n; ++k) {
            full = full && g.nrows[k] % rpb == 0;
        }
        const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), block_dims, 0, stream);
        if (full) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_group_nc<type, c_nc, false>, lp, g, (uint32_t) ne10,
                (uint32_t) (ne10 / ggml_blck_size(type)), (uint32_t) (ne10_padded / QK8_1), init_fastdiv_values(1));
        } else {
            ggml_cuda_kernel_launch(mul_mat_vec_q_group_nc<type, c_nc, true>, lp, g, (uint32_t) ne10,
                (uint32_t) (ne10 / ggml_blck_size(type)), (uint32_t) (ne10_padded / QK8_1), init_fastdiv_values(1));
        }
    };
    switch (NC) {
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        default: launch(std::integral_constant<int, 8>{}); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_mul_mat_vec_q_group_nc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n, const void * const * vy) {
    return mmvq_group_nc_launch(ctx, dsts, n, vy);
}

// GGML_CUDA_INKGLUE_MMGV=0 = off (checked by the caller). All members share one src1: one quantization, through the same
// shared-quantize cache entry ggml_cuda_mul_mat_vec_q would use.
bool ggml_cuda_mul_mat_vec_q_group_nc(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n) {
    if (n < 2 || n > MMVQ_GROUP_MAX) {
        return false;
    }
    const ggml_tensor * src1 = dsts[0]->src[1];
    constexpr ggml_type type = GGML_TYPE_Q8_0;
    for (int k = 0; k < n; ++k) {
        if (dsts[k]->src[1] != src1) {
            return false;
        }
    }
    if (!ggml_is_contiguous(src1) || !mmvq_group_nc_launch(ctx, dsts, n, nullptr)) {
        return false;
    }
    if (ggml_cuda_nk_dense_tc_group(ctx, dsts, n, false)) {
        return true; // NEONKERN NK_DENSE_TC: no q8_1 copy needed
    }
    if (ggml_cuda_q8a16_group(ctx, dsts, n, false)) {
        return true; // INKNVFP4K Q8A16: no q8_1 copy needed
    }
    for (int k = 0; k < n; ++k) {
        if (ggml_cuda_q8p_touches(dsts[k]->src[0])) {
            return false;
        }
    }
    const int NC = (int) src1->ne[1];
    const int64_t ne10 = src1->ne[0];
    cudaStream_t stream = ctx.stream();
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_bytes    = NC * ne10_padded * sizeof(block_q8_1)/QK8_1;

    auto & qc = ctx.q8_cache;
    const bool q8_cacheable      = ggml_cuda_q8_cacheable(ctx, q8_bytes);
    const bool q8_side_cacheable = !q8_cacheable && ggml_cuda_q8_side_cacheable(ctx, q8_bytes);
    ggml_backend_cuda_context::q8_cache_entry * qe =
        q8_cacheable ? ggml_cuda_q8_cache_find(ctx, src1, type, q8_bytes, ne10_padded) : nullptr;
    char * side_hit =
        q8_side_cacheable ? ggml_cuda_q8_side_cache_lookup(ctx, src1, type, q8_bytes, ne10_padded) : nullptr;
    ggml_cuda_pool_alloc<char> src1_q8_1_local(ctx.pool());
    char * src1_q8_1 = nullptr;
    if (qe) {
        qe->last_use = ++qc.tick;
        ctx.fusion_stats.q8_cache_hits++;
        src1_q8_1 = qe->ptr;
    } else if (side_hit) {
        src1_q8_1 = side_hit;
    } else {
        src1_q8_1 = q8_cacheable      ? ggml_cuda_q8_cache_claim(ctx, src1, type, q8_bytes, ne10_padded)
                  : q8_side_cacheable ? ggml_cuda_q8_side_cache_claim(ctx, src1, type, q8_bytes, ne10_padded)
                                      : nullptr;
        if (src1_q8_1 == nullptr) {
            src1_q8_1 = src1_q8_1_local.alloc(q8_bytes);
        }
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const int64_t s12 = src1->nb[2] / sizeof(float);
        const int64_t s13 = src1->nb[3] / sizeof(float);
        quantize_row_q8_1_cuda((const float *) src1->data, nullptr, src1_q8_1, type, ne10, s11, s12, s13,
            ne10_padded, NC, 1, 1, stream);
    }
    const void * vy[MMVQ_GROUP_MAX];
    for (int k = 0; k < n; ++k) {
        vy[k] = src1_q8_1;
    }
    return mmvq_group_nc_launch(ctx, dsts, n, vy);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
