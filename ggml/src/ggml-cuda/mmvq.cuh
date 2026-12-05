#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

// Shared-quantize cache (q8_cache in common.cuh). ggml_cuda_q8_cacheable: whether a q8_1 activation of q8_bytes may be
// cached on the current stream. ggml_cuda_q8_cache_claim: keys the cache on (src1, type_src0, layout) for this graph
// eval and returns its buffer; the caller must fill it with quantize_row_q8_1_cuda's layout for type_src0 before any
// consumer runs (stream order). Used by ggml_cuda_mul_mat_vec_q and the fused ADD + RMS_NORM + MUL prefill [#46].
bool   ggml_cuda_q8_cacheable(const ggml_backend_cuda_context & ctx, size_t q8_bytes);
char * ggml_cuda_q8_cache_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type_src0,
                                size_t q8_bytes, int64_t ne10_padded);
// [MOEGAP Q8SHARE] the cached buffer of (src1, layout) in this graph eval, or nullptr (no claim)
char * ggml_cuda_q8_cache_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type_src0,
                                 size_t q8_bytes, int64_t ne10_padded);
// [Q4P_SIDE] release the per-context Stream-1 q8_1 cache on context teardown
void   ggml_cuda_q8_cache_side_free(const ggml_backend_cuda_context * ctx);
// [Q8PROD] producer claim: populates q8_cache with producer metadata and optional side-stream read/pin flags
char * ggml_cuda_q8_cache_claim_prod(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type_src0,
                                     size_t q8_bytes, int64_t ne10_padded, bool side_readable, bool side_pinned);

// [PARW] IQ4_XS x f32 at 9..32 columns (multi-slot speculative verify) on the int8 tensor-core path; returns false
// (caller keeps MMQ) when the shape, layout, device or GGML_CUDA_IQ4XS_WIDE=0 rules it out.
bool ggml_cuda_mul_mat_iq4xs_wide_try(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// [PARW] widest src1 column count the IQ4_XS wide kernel takes (0 = PARW off); its narrowest is MMVQ_MAX_BATCH_SIZE + 1
int ggml_cuda_iq4xs_wide_max_ncols();

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion = nullptr, bool convrot = false);

// fork (INKGLUE): n single-column products sharing one src1 in one launch, bit-identical (mmvq.cu)
bool ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);
// fork (INKGLUE MMGV): the same for a 5..8-column src1 (verify batch), bit-identical (mmvq.cu)
bool ggml_cuda_mul_mat_vec_q_group_nc(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);
// fork (INKGLUE NORMQV): the same with each member's q8_1 activation given (vy == nullptr = support check only)
bool ggml_cuda_mul_mat_vec_q_group_nc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n, const void * const * vy);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

// Runs one batched matvec over slot-pool experts selected by device-side IDs.
// Output row c is W[ids[c]] times activation row act_ids[c].
// slot_stride_bytes is the original tensor nb[2], and act_q8 uses the padded q8_1 layout from quantize_row_q8_1_cuda.
void ggml_cuda_moe_cache_mmv(
    const void * pool, ggml_type type0, const char * act_q8,
    const int32_t * ids_dev, const int32_t * act_ids_dev,
    float * dst_dev, int64_t n_in, int64_t n_out, int64_t n_slots,
    int64_t slot_stride_bytes, int64_t n_hits, int64_t act_rows, cudaStream_t stream);

// Runs up * GLU(gate) for rows whose two independently cached experts are resident.
void ggml_cuda_moe_cache_mmv_fused(
    const void * up_pool, const void * gate_pool, ggml_type type0,
    const char * act_q8, const int32_t * up_ids_dev,
    const int32_t * gate_ids_dev, const int32_t * act_ids_dev,
    float * dst_dev, int64_t n_in, int64_t n_out,
    int64_t slot_stride_bytes, int64_t n_hits, int64_t act_rows,
    float up_min, float up_max, float gate_min, float gate_max,
    cudaStream_t stream);

// fork: fixed addresses preserve device routing for cached and mapped experts.
void ggml_cuda_moe_table_mmv(const void * const * table, ggml_type type,
        const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens,
        int64_t act_channels, int64_t ids_stride, cudaStream_t stream);

// fork (missjoin hit-first): launch only the routes whose expert has (route_want_hot=1) or lacks (0)
// a resident copy per route_hot. Returns false, launching nothing, for types without an instantiation.
bool ggml_cuda_moe_table_mmv_filtered_supported(ggml_type type);
bool ggml_cuda_moe_table_mmv_filtered(const void * const * table, ggml_type type,
        const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens,
        int64_t act_channels, int64_t ids_stride, const uint8_t * route_hot, int route_want_hot, cudaStream_t stream);

void ggml_cuda_moe_table_mmv_fused(const void * const * up_table, const void * const * gate_table, ggml_type type,
        const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens,
        int64_t act_channels, int64_t ids_stride, cudaStream_t stream);

// fork: exact route grouping for narrow table MMV; false keeps the independent-route kernel.
bool ggml_cuda_moe_table_mmv_grouped_try(ggml_backend_cuda_context & ctx,
        const void * const * table, const void * const * gate_table, ggml_type type,
        const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens, int64_t channels, int64_t ids_stride);
// [VBEAT D1] decode-once expert kernel (GGML_MOE_MMV_D1); bitwise the plain table kernel. route_hot == nullptr runs
// every route, otherwise only the routes whose residency matches route_want_hot. false launches nothing.
// [MOEGAP MISSLIST] compact miss-pass work list, written by the hit-first plan kernel (moe-cache.cu): the
// distinct experts the card computes in a miss pass and, per expert, the bit mask of its routes (route = token *
// n_ids + rank, at most 64 routes). List 0/1/2 = up/gate/down, list 3 = fused gate+up (experts in list 0 or 1).
#define MOE_MISS_LIST_MAX 64
struct moe_miss_list {
    int n;
    int expert[MOE_MISS_LIST_MAX];
    unsigned long long routes[MOE_MISS_LIST_MAX];
};
// one launch over the list: gate_table null = one projection (dst = its rows), else up * silu(gate)
void ggml_cuda_moe_table_mmv_list(ggml_backend_cuda_context & ctx, const moe_miss_list * list,
        const void * const * table, const void * const * gate_table, ggml_type type, const char * act_q8, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens, int64_t channels);
// [MOEGAP DOWNSW] true when GGML_MOE_DOWN_SW routes this (down) type to the sub-warp rows kernel
bool ggml_cuda_moe_down_sw_on(ggml_type type);
unsigned long long ggml_cuda_moe_down_sw_count();   // issue-time count of DOWN_SW passes
// bit compare of two float buffers (traps on the first difference); for the check modes
void ggml_cuda_moe_bits_check(const float * reference, const float * actual, int64_t count, cudaStream_t stream);
bool ggml_cuda_moe_table_mmv_list_supported(ggml_type type, bool fused, int64_t n_in, int64_t n_ids, int64_t n_tokens,
        int64_t channels);

// [MOEGAP HITG] fused gate + up + SwiGLU expert pass (GGML_MOE_HIT_FUSED, see mmvq.cu)
int ggml_cuda_moe_hit_fused_mode();
// fork AIPNEXTK BANKSKIP: filtered MoE table kernels skip routes whose table entry is this address (null: off)
void ggml_cuda_moe_set_bank_zero(const void * zero);
void ggml_cuda_moe_set_bank_zero_nowrite(bool on);
bool ggml_cuda_moe_bank_zero_active();
bool ggml_cuda_moe_table_mmv_hitg_supported(ggml_type type, int64_t n_in, int64_t n_out, int64_t n_ids,
        int64_t n_tokens, int64_t channels, int64_t ids_stride);
void ggml_cuda_moe_table_mmv_hitg(ggml_backend_cuda_context & ctx,
        const void * const * up_table, const void * const * gate_table, ggml_type type, const char * act_q8,
        const int32_t * ids, float * dst, int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens,
        int64_t channels, int64_t ids_stride, const uint8_t * m0, const uint8_t * m1, int want);
bool ggml_cuda_moe_table_mmv_d1_try(ggml_backend_cuda_context & ctx,
        const void * const * table, ggml_type type, const char * act_q8, const int32_t * ids, float * dst,
        int64_t n_in, int64_t n_out, int64_t n_ids, int64_t n_tokens, int64_t channels, int64_t ids_stride,
        const uint8_t * route_hot, int route_want_hot);
// Selected-expert decode down projection and router-weighted reduction.
bool ggml_cuda_moe_sum_type_supported(ggml_type type);

void ggml_cuda_mul_mat_vec_q_moe_sum(ggml_backend_cuda_context & ctx,
    const ggml_tensor * matrix, const ggml_tensor * activation, const ggml_tensor * ids,
    const ggml_tensor * weights, const ggml_tensor * scales, ggml_tensor * dst);
