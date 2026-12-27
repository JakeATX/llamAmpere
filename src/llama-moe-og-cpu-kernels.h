#pragma once

// Runtime multi-ISA CPU SIMD kernels (AVX-512 VBMI+VNNI, AVX2+FMA, scalar reference)
// for host-in-place MoE expert execution across MXFP4, AIF25_V3/AIF25_V3_128, Q4_K, and IQ4_XS.
// Designed for portable builds (GGML_NATIVE=OFF): ISA selection happens once at runtime via CPUID/XGETBV.

#include <cstddef>
#include <cstdint>

struct alignas(1) llama_moe_cs_mxfp4_blk {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(llama_moe_cs_mxfp4_blk) == 17, "MXFP4 block size");

struct alignas(2) llama_moe_cs_q4k_blk {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(llama_moe_cs_q4k_blk) == 144, "Q4_K block size");

struct alignas(2) llama_moe_cs_iq4xs_blk {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
static_assert(sizeof(llama_moe_cs_iq4xs_blk) == 136, "IQ4_XS block size");

// 64-byte aligned Q8_K activation block (256 elements) for Q4_K and IQ4_XS.
struct alignas(64) llama_moe_cs_q8k_blk {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};

enum llama_moe_cs_isa {
    LLAMA_MOE_CS_ISA_SCALAR = 0,
    LLAMA_MOE_CS_ISA_AVX2   = 1, // AVX2 + FMA
    LLAMA_MOE_CS_ISA_AVX512 = 2, // AVX-512 F/BW/VL/DQ/VBMI/VNNI
};

// Maximum tokens processed simultaneously per weight load (amortizes RAM bandwidth up to 8x).
static constexpr int LLAMA_MOE_CS_MAX_NT = 8;

// Runtime CPU capability query (CPUID + OS XCR0 state).
bool llama_moe_cs_isa_supported(llama_moe_cs_isa isa);

// Select highest supported ISA capped by optional environment variable (auto|avx512|avx2|scalar|ref|0).
llama_moe_cs_isa llama_moe_cs_isa_select(const char * env_name);

const char * llama_moe_cs_isa_label(llama_moe_cs_isa isa);

// Shared precomputed 0.5 * 2^(e - 127) lookup table matching ggml_e8m0_to_fp32_half.
const float * llama_moe_cs_e8m0_half_lut();

// Quantize n (multiple of 32) FP32 elements into contiguous SoA Q8_0:
//   qs_out[n] (int8_t in [-127..127], ideally 64-byte aligned) and df_out[n/32] (FP16-rounded scale).
void llama_moe_cs_quant_q8_0(
        llama_moe_cs_isa isa,
        const float * x,
        int8_t * qs_out,
        float * df_out,
        int64_t n);

// Quantize n (multiple of 256) FP32 elements into Q8_K blocks (matching quantize_row_q8_K_ref).
void llama_moe_cs_quant_q8_k(
        llama_moe_cs_isa isa,
        const float * x,
        llama_moe_cs_q8k_blk * y_out,
        int64_t n);

// Rotate + Q8_1 quantize + pack K (multiple of span in {128, 256}) FP32 elements for AIF25_V3*.
void llama_moe_cs_aif25_prep(
        llama_moe_cs_isa isa,
        int span,
        const float * x,
        int64_t K,
        int8_t * xq_out,
        float * xd_out,
        float * xs_out);

// Gate-less Nano clamped ReLU^2 activation in-place: y[i] = relu(limit * tanh(y[i] / limit))^2 (or relu^2 if limit <= 0).
void llama_moe_cs_act_relu2_clamp(float * y, int64_t n, float limit);

// Fused SwiGLU activation: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i].
void llama_moe_cs_act_swiglu(const float * gate, const float * up, float * out, int64_t n);

// Multi-token (nt in [1..8]) grouped MXFP4 x Q8_0(SoA) dot product for rows [r0, r1).
void llama_moe_cs_dot_mxfp4(
        llama_moe_cs_isa isa,
        const char * w_base,
        size_t row_bytes,
        int64_t r0,
        int64_t r1,
        int64_t K,
        int nt,
        const int8_t * const * yq,
        const float * const * ydf,
        const float * e8m0_lut,
        float * const * out,
        bool skip_zero);

// Multi-token (nt in [1..8]) grouped AIF25_V3 / AIF25_V3_128 16-row slab dot product.
void llama_moe_cs_dot_aif25(
        llama_moe_cs_isa isa,
        int span,
        const uint8_t * slab,
        int64_t K,
        int nt,
        const int8_t * const * xq,
        const float * const * xd,
        const float * const * xs,
        float * const * out,
        bool skip_zero);

// Multi-token (nt in [1..8]) grouped Q4_K x Q8_K dot product for rows [r0, r1).
void llama_moe_cs_dot_q4_k(
        llama_moe_cs_isa isa,
        const char * w_base,
        size_t row_bytes,
        int64_t r0,
        int64_t r1,
        int64_t K,
        int nt,
        const llama_moe_cs_q8k_blk * const * y,
        float * const * out,
        bool skip_zero);

// Multi-token (nt in [1..8]) grouped IQ4_XS x Q8_K dot product for rows [r0, r1).
void llama_moe_cs_dot_iq4_xs(
        llama_moe_cs_isa isa,
        const char * w_base,
        size_t row_bytes,
        int64_t r0,
        int64_t r1,
        int64_t K,
        int nt,
        const llama_moe_cs_q8k_blk * const * y,
        float * const * out,
        bool skip_zero);

// =================================================================================================
// Channel-major plane view for exact-zero activation-sparse down projections (MXFP4 and Q4_0)
// =================================================================================================
//
// A row-major expert [n_out rows x K inputs] with G = K / 32 blocks per row is regrouped per input
// block g into one contiguous region:
//   MXFP4: [ e plane (n_out B) | 16 nibble-pair planes (16 x n_out B) ]   = 17 * n_out bytes
//   Q4_0 : [ d plane (n_out FP16) | 16 nibble-pair planes (16 x n_out B) ] = 18 * n_out bytes
// Plane p of block g holds qs[p] of every output row in order: its low nibble weights input
// 32*g + p and its high nibble weights input 32*g + p + 16. The view has the same size as the
// row-major tensor.
//
// The sparse kernels accumulate in FP32 directly on the activation h (no Q8 step):
//   s_g   = sum over pairs p (ascending) of fma(w_lo, h[32g+p], .) then fma(w_hi, h[32g+p+16], .)
//   out_r = sum over blocks g (ascending) of fma(scale_g, s_g, .)
// with MXFP4 w = kvalues_mxfp4 (doubled E2M1) and scale = ggml_e8m0_to_fp32_half(e), and Q4_0
// w = q - 8 and scale = d. w is an integer, so s_g is never -0 and a pair whose two inputs are
// +-0 for every token can be skipped without changing s_g. A skipped block can differ from the
// dense sum only by the sign of a zero out_r (fma(scale, s, .) may underflow to -0), so every
// output is stored as out_r + 0.0f and the result is bit-identical to the dense sequence (for
// finite scales). All ISAs use the same per-row FMA sequence and agree bit for bit.

static constexpr size_t LLAMA_MOE_CS_PV_MXFP4_GROUP = 17; // bytes per output row per input block
static constexpr size_t LLAMA_MOE_CS_PV_Q4_0_GROUP  = 18;

// Bytes of one expert plane view (n_in must be a multiple of 32).
size_t llama_moe_cs_plane_view_nbytes(bool q4_0, int64_t n_out, int64_t n_in);

// Build the channel-major plane view of one row-major expert (rows n_out, row stride row_bytes).
void llama_moe_cs_plane_view_build_mxfp4(
        llama_moe_cs_isa isa,
        const char * w_rows,
        size_t row_bytes,
        int64_t n_out,
        int64_t n_in,
        uint8_t * view_out);

void llama_moe_cs_plane_view_build_q4_0(
        llama_moe_cs_isa isa,
        const char * w_rows,
        size_t row_bytes,
        int64_t n_out,
        int64_t n_in,
        uint8_t * view_out);

// Inverse of the builders (used by tests and debugging).
void llama_moe_cs_plane_view_unpack(
        bool q4_0,
        const uint8_t * view,
        int64_t n_out,
        int64_t n_in,
        char * w_rows_out,
        size_t row_bytes);

// Emit the ascending list of active pairs (32*g block, plane p) as (g * 16 + p) for nt in [1..8]
// FP32 rows of length n_in (multiple of 32). A pair is active when any token has a non-zero
// (compare NEQ_UQ, so NaN counts) value at input 32*g + p or 32*g + p + 16. pairs_out needs
// n_in / 2 entries. Returns the number of active pairs.
int llama_moe_cs_scan_active_pairs(
        llama_moe_cs_isa isa,
        int nt,
        const float * const * h,
        int64_t n_in,
        uint16_t * pairs_out);

// Sparse plane-view dot products for output rows [r0, r1), nt in [1..8], writing out[t][r - r0].
void llama_moe_cs_dot_mxfp4_sparse_planes(
        llama_moe_cs_isa isa,
        const uint8_t * view,
        int64_t n_out,
        int64_t r0,
        int64_t r1,
        int nt,
        const float * const * h,
        const uint16_t * pairs,
        int n_pairs,
        const float * e8m0_lut,
        float * const * out);

void llama_moe_cs_dot_q4_0_sparse_planes(
        llama_moe_cs_isa isa,
        const uint8_t * view,
        int64_t n_out,
        int64_t r0,
        int64_t r1,
        int nt,
        const float * const * h,
        const uint16_t * pairs,
        int n_pairs,
        float * const * out);
