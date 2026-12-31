#pragma once
// [Q8P] Bit-identical row-local planar Q8_0 decode GEMV and zero-copy planar prefill (GGML_CUDA_Q8P=1, default off).
//
// Each eligible Q8_0 weight matrix (nb = K / 32, nb % 8 == 0, 16-byte aligned base) is repacked once at load time
// in place (+0 MiB lasting VRAM, outside CUDA graph capture). Within each row's unchanged 34*nb bytes:
//   - bytes [0, 32*nb):      natural block-linear int8 weight plane (8-block iteration = 256 contiguous 16B-aligned
//                            bytes: decode reads uint2/lane = 256B coalesced; MMQ prefill reads 16 threads/row x uint4)
//   - bytes [32*nb, 34*nb):  natural block-linear fp16 scale plane (8-block iteration = 16 contiguous 16B-aligned
//                            bytes; 8 iterations = 128B: decode reads 1 uint32/lane + __shfl_sync; MMQ reads uint2)
// Row-local storage keeps row strides, row views, tensor-split row shards, and MUL_MAT_ID expert strides valid.
// Every planar tensor is tracked in a pointer-range per-device registry; every CUDA Q8_0 reader is either planar-aware
// (0 ULP bit-identical), excluded by the single eligibility function, or guarded by a loud GGML_ABORT.

#include "common.cuh"

#include <cstddef>
#include <cstdint>

struct q8a16_args;
struct mmq_args;
struct ggml_cuda_mm_fusion_args_device;

enum ggml_cuda_q8p_excl {
    GGML_CUDA_Q8P_ELIGIBLE = 0,
    GGML_CUDA_Q8P_EXCL_SWITCH_OFF,
    GGML_CUDA_Q8P_EXCL_NON_CUDA,
    GGML_CUDA_Q8P_EXCL_ARCH,
    GGML_CUDA_Q8P_EXCL_VIEW_OR_OP,
    GGML_CUDA_Q8P_EXCL_DIMS_3D,
    GGML_CUDA_Q8P_EXCL_ALIGN_OR_SHAPE,
    GGML_CUDA_Q8P_EXCL_EMBEDDING,
    GGML_CUDA_Q8P_EXCL_HEAD_CLAIMED,
    GGML_CUDA_Q8P_EXCL_G1_HC,
    GGML_CUDA_Q8P_EXCL_G1_GDNG,
    GGML_CUDA_Q8P_EXCL_BF16_DET,
    GGML_CUDA_Q8P_EXCL_COUNT
};

// Switch and fast-path state (zero mutex acquisitions when off or no planar tensors active).
bool     ggml_cuda_q8p_enabled();
bool     ggml_cuda_q8p_active();
uint64_t ggml_cuda_q8p_generation();

// Defined in ggml-cuda.cu: returns the CUDA device id for a plain CUDA buffer, or -1 for any other buffer type.
int ggml_cuda_q8p_buffer_device(ggml_backend_buffer_t buffer);

// Pointer-range per-device registry queries.
// classify:  per-device classification (NONE / PLANAR / INCOMPAT) with a lock-free [lo, hi) pointer-span fast reject
//            for addresses outside the registered planar envelope. Pointers inside [lo, hi) (including gaps between
//            disjoint planar buffers and repeated matcher + MMVQ checks) acquire g_q8p_mu and increment
//            ggml_cuda_q8p_classify_lock_count().
// is_planar: true iff tensor's data range lies within a registered planar Q8_0 allocation at a valid row-aligned offset
//            with matching K, block stride, and row stride.
// touches:   true iff tensor (or its view_src) points anywhere inside a registered planar Q8_0 allocation.
// op_touches: true iff dst or any src[k] of dst touches a registered planar Q8_0 allocation.
enum ggml_cuda_q8p_state {
    GGML_CUDA_Q8P_NONE     = 0,
    GGML_CUDA_Q8P_PLANAR   = 1,
    GGML_CUDA_Q8P_INCOMPAT = 2,
};
ggml_cuda_q8p_state ggml_cuda_q8p_classify(const ggml_tensor * t);
static inline bool  ggml_cuda_q8p_is_incompat(const ggml_tensor * t) {
    return ggml_cuda_q8p_classify(t) == GGML_CUDA_Q8P_INCOMPAT;
}
bool ggml_cuda_q8p_is_planar(const ggml_tensor * t);
bool ggml_cuda_q8p_touches(const ggml_tensor * t);
bool ggml_cuda_q8p_op_touches(const ggml_tensor * dst);

// Compatibility helpers.
static inline bool ggml_cuda_q8p_is(const ggml_tensor * t)  { return ggml_cuda_q8p_is_planar(t); }
static inline bool ggml_cuda_q8p_any(const ggml_tensor * t) { return ggml_cuda_q8p_touches(t); }

// Single centralized eligibility rule (one function with explicit reason per exclusion).
ggml_cuda_q8p_excl ggml_cuda_q8p_check_eligible(const ggml_tensor * w, int * out_device = nullptr, bool allow_non_weights = false);
const char *       ggml_cuda_q8p_excl_name(ggml_cuda_q8p_excl reason);

// Load-time repack entry point (called once after model upload completes, outside CUDA graph capture).
void ggml_cuda_q8p_prepare_tensors(ggml_tensor * const * tensors, size_t n_tensors);
// before a graph runs (outside capture): a planar weight that any op other than a matmul reads goes back to blocks
void ggml_cuda_q8p_restore_for_graph(const ggml_cgraph * cgraph);

// Test-only repack entry point using the exact same in-place pack kernel and registry.
bool ggml_cuda_q8p_repack_test(ggml_tensor * w, int device);

// Buffer lifecycle hooks: restore GGUF block_q8_0 bytes before any host read/write/copy; purge on clear/free.
void ggml_cuda_q8p_ensure_blocks(const ggml_tensor * t);
void ggml_cuda_q8p_on_buffer_clear(ggml_backend_buffer_t buffer);
void ggml_cuda_q8p_on_buffer_free(ggml_backend_buffer_t buffer);

// Decode GEMV entry point (dispatched from q8a16.cu for single, grouped, and MUL_MAT_ID; 0 ULP vs k_q8a16).
bool ggml_cuda_q8p_launch_a16(const q8a16_args & a, int T, int nb, cudaStream_t stream);

// Decode fused T=1 MMVQ entry point (dispatched from mmvq.cu for Q8_0 GLU / bias fusion at T=1; 0 ULP vs mul_mat_vec_q).
bool ggml_cuda_q8p_mmvq_fused_t1(const ggml_tensor * src0, const ggml_tensor * gate,
                                 const void * vy_q8_1, ggml_tensor * dst,
                                 const ggml_cuda_mm_fusion_args_device & fusion,
                                 cudaStream_t stream);

// Prefill MMQ entry point (dispatched from mmq.cu; 0 ULP vs mul_mat_q<GGML_TYPE_Q8_0>).
void ggml_cuda_mul_mat_q_q8p(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);

// Prefill / fallback cuBLAS dequantization (0 ULP vs convert.cu for F16, BF16, F32; contiguous or strided).
void ggml_cuda_q8p_dequantize(const ggml_tensor * src0, void * dst, ggml_type dst_type, cudaStream_t stream);

// Telemetry counters for engage verification in tests.
struct ggml_cuda_q8p_counters {
    int64_t decode_launches;
    int64_t fused_t1_launches;
    int64_t mmq_launches;
    int64_t dequant_launches;
    int64_t active_tensors;
};
ggml_cuda_q8p_counters ggml_cuda_q8p_get_counters();
void ggml_cuda_q8p_note_decode_launch();
int64_t ggml_cuda_q8p_classify_lock_count();

// [Q4F-Q8P-NOSPILL] Opt-in spill-free launch bounds for k_q8p_mmv (GGML_CUDA_Q4F_Q8P_NOSPILL=1, default off).
bool    ggml_cuda_q4f_q8p_nospill_enabled();
int64_t ggml_cuda_q4f_q8p_nospill_count();
