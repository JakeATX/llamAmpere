#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  ifdef AMP_TRAIN_BUILD_DLL
#    define AMP_TRAIN_API __declspec(dllexport)
#  else
#    define AMP_TRAIN_API __declspec(dllimport)
#  endif
#else
#  define AMP_TRAIN_API __attribute__((visibility("default")))
#endif

typedef enum amp_status_t {
    AMP_OK                   = 0,
    AMP_ERR_INVALID_ARG      = 1,
    AMP_ERR_IO               = 2,
    AMP_ERR_FORMAT           = 3,
    AMP_ERR_UNSUPPORTED_TYPE = 4,
    AMP_ERR_OOM              = 5,
    AMP_ERR_CUDA             = 6,
    AMP_ERR_NO_FREE_SLOT     = 7,
    AMP_ERR_STATE            = 8,
    AMP_ERR_INTERNAL         = 9,
} amp_status_t;

typedef enum amp_dtype_t {
    AMP_DTYPE_F32  = 0,
    AMP_DTYPE_F16  = 1,
    AMP_DTYPE_BF16 = 2,
    AMP_DTYPE_F64  = 3,
} amp_dtype_t;

typedef struct amp_tensor_info_t {
    const char * name;
    int32_t      ggml_type;
    int32_t      n_dims;
    int64_t      ne[4];
    uint64_t     offset_bytes;
    uint64_t     nbytes;
    int32_t      is_ai_plus;
    int32_t      rot_block;
    int32_t      slab_rows;
    int32_t      default_tile_dtype;
} amp_tensor_info_t;

typedef struct amp_offload_plan_t {
    uint64_t total_base_bytes;
    uint64_t resident_base_bytes;
    uint64_t offloaded_base_bytes;
    uint64_t double_buffer_bytes;
    uint64_t max_offloaded_unit_bytes;
    uint64_t peak_vram_bytes;
    int32_t  n_resident_units;
    int32_t  n_offloaded_units;
    int32_t  fits_budget;
} amp_offload_plan_t;

typedef struct amp_lora_tensor_desc_t {
    const char * base_name;    // exact tensor name from base GGUF (e.g. "blk.0.attn_q.weight")
    int32_t      n_dims;       // 2 for linear/embedding, 3 for MoE expert stack
    int64_t      ne_a[4];      // ggml shape of .lora_a (ne[0] innermost)
    int64_t      ne_b[4];      // ggml shape of .lora_b (ne[0] innermost)
    amp_dtype_t  src_dtype;    // F32, F16, or BF16 of host buffers below
    amp_dtype_t  export_dtype; // F32, F16, or BF16 written into GGUF
    const void * data_a;       // contiguous host buffer in ggml element order
    const void * data_b;       // contiguous host buffer in ggml element order
} amp_lora_tensor_desc_t;

typedef struct amp_gguf_handle     amp_gguf_handle;
typedef struct amp_streamer_handle amp_streamer_handle;

// Thread-local last error message (never NULL).
AMP_TRAIN_API const char * amp_last_error(void);

// Runtime capabilities.
AMP_TRAIN_API int32_t amp_has_cuda(void);
AMP_TRAIN_API int32_t amp_cuda_runtime_version(void); // e.g. 12040 for CUDA 12.4, 0 if CPU-only

// Format metadata & validation helpers.
AMP_TRAIN_API int32_t     amp_type_is_supported(int32_t ggml_type);
AMP_TRAIN_API int32_t     amp_type_is_ai_plus(int32_t ggml_type);
AMP_TRAIN_API int32_t     amp_type_rot_block(int32_t ggml_type, int64_t K);
AMP_TRAIN_API int32_t     amp_type_slab_rows(int32_t ggml_type);
AMP_TRAIN_API uint64_t    amp_type_slice_nbytes(int32_t ggml_type, int64_t K, int64_t M);
AMP_TRAIN_API amp_dtype_t amp_type_default_tile_dtype(int32_t ggml_type);
AMP_TRAIN_API const char * amp_type_name(int32_t ggml_type);

// Direct read-only mmap GGUF reader (validates AI+ format contracts fail-closed).
AMP_TRAIN_API amp_status_t amp_gguf_open(const char * path, amp_gguf_handle ** out_handle);
AMP_TRAIN_API void         amp_gguf_close(amp_gguf_handle * handle);
AMP_TRAIN_API const char * amp_gguf_arch(const amp_gguf_handle * handle);
AMP_TRAIN_API int64_t      amp_gguf_n_tensors(const amp_gguf_handle * handle);
AMP_TRAIN_API int64_t      amp_gguf_find_tensor(const amp_gguf_handle * handle, const char * name);
AMP_TRAIN_API amp_status_t amp_gguf_tensor_info(const amp_gguf_handle * handle, int64_t idx, amp_tensor_info_t * out_info);
AMP_TRAIN_API amp_status_t amp_gguf_tensor_data(const amp_gguf_handle * handle, int64_t idx, const void ** out_ptr, size_t * out_nbytes);
AMP_TRAIN_API amp_status_t amp_gguf_copy_tensor_bytes(const amp_gguf_handle * handle, int64_t idx, void * dst, size_t dst_nbytes);
AMP_TRAIN_API int32_t      amp_gguf_has_kv(const amp_gguf_handle * handle, const char * key);
AMP_TRAIN_API amp_status_t amp_gguf_kv_str(const amp_gguf_handle * handle, const char * key, const char ** out_str);
AMP_TRAIN_API amp_status_t amp_gguf_kv_u32(const amp_gguf_handle * handle, const char * key, uint32_t * out_val);
AMP_TRAIN_API amp_status_t amp_gguf_kv_i64(const amp_gguf_handle * handle, const char * key, int64_t * out_val);
AMP_TRAIN_API amp_status_t amp_gguf_kv_f32(const amp_gguf_handle * handle, const char * key, float * out_val);

// CPU dequantization, FWHT, and tiled rotated-domain linear ops.
// base_data points to the start of the full tensor (or 3D expert stack); slice_idx selects 2D slice (0 for 2D).
// row_start / row_count must align to slab_rows for AI+ types (or 1 for standard types).
AMP_TRAIN_API amp_status_t amp_dequant_rows_cpu(
    int32_t      ggml_type,
    const void * base_data,
    size_t       base_nbytes,
    int64_t      K,
    int64_t      M,
    int64_t      slice_idx,
    int64_t      row_start,
    int64_t      row_count,
    int32_t      unrotate,
    amp_dtype_t  out_dtype,
    void *       out_buf);

// Apply AI+ sign+FWHT forward (inverse=0: Q x) or inverse (inverse=1: Q^T x) along K for N rows.
AMP_TRAIN_API amp_status_t amp_fwht_rows_cpu(
    const float * src,
    float *       dst,
    int64_t       N,
    int64_t       K,
    int32_t       rb,
    int32_t       inverse);

// Tiled CPU base forward: Y[N, M] = X[N, K] @ W[M, K]^T (supports F32 and F64).
AMP_TRAIN_API amp_status_t amp_linear_forward_cpu(
    int32_t      ggml_type,
    const void * base_data,
    size_t       base_nbytes,
    int64_t      K,
    int64_t      M,
    int64_t      slice_idx,
    const void * x_buf,
    amp_dtype_t  x_dtype,
    int64_t      N,
    void *       y_buf,
    amp_dtype_t  y_dtype,
    int64_t      tile_rows);

// Tiled CPU base backward: dX[N, K] = dY[N, M] @ W[M, K] (supports F32 and F64).
AMP_TRAIN_API amp_status_t amp_linear_backward_dx_cpu(
    int32_t      ggml_type,
    const void * base_data,
    size_t       base_nbytes,
    int64_t      K,
    int64_t      M,
    int64_t      slice_idx,
    const void * dy_buf,
    amp_dtype_t  dy_dtype,
    int64_t      N,
    void *       dx_buf,
    amp_dtype_t  dx_dtype,
    int64_t      tile_rows);

// CUDA dequantization, FWHT, and tiled GEMM (uses caller-owned device workspace, zero cudaMalloc for weights/ws).
AMP_TRAIN_API amp_status_t amp_dequant_rows_cuda(
    int32_t      ggml_type,
    const void * dev_base,
    size_t       base_nbytes,
    int64_t      K,
    int64_t      M,
    int64_t      slice_idx,
    int64_t      row_start,
    int64_t      row_count,
    int32_t      unrotate,
    amp_dtype_t  out_dtype,
    void *       dev_out,
    void *       cuda_stream);

AMP_TRAIN_API amp_status_t amp_fwht_rows_cuda(
    const float * dev_src,
    float *       dev_dst,
    int64_t       N,
    int64_t       K,
    int32_t       rb,
    int32_t       inverse,
    void *        cuda_stream);

AMP_TRAIN_API amp_status_t amp_linear_forward_cuda(
    int32_t      ggml_type,
    const void * dev_base,
    size_t       base_nbytes,
    int64_t      K,
    int64_t      M,
    int64_t      slice_idx,
    const void * dev_x,
    amp_dtype_t  x_dtype,
    int64_t      N,
    void *       dev_y,
    amp_dtype_t  y_dtype,
    amp_dtype_t  tile_dtype,
    void *       dev_workspace,
    size_t       workspace_bytes,
    void *       cuda_stream);

AMP_TRAIN_API amp_status_t amp_linear_backward_dx_cuda(
    int32_t      ggml_type,
    const void * dev_base,
    size_t       base_nbytes,
    int64_t      K,
    int64_t      M,
    int64_t      slice_idx,
    const void * dev_dy,
    amp_dtype_t  dy_dtype,
    int64_t      N,
    void *       dev_dx,
    amp_dtype_t  dx_dtype,
    amp_dtype_t  tile_dtype,
    void *       dev_workspace,
    size_t       workspace_bytes,
    void *       cuda_stream);

// Deterministic VRAM-budgeted hybrid placement planner & host RAM guard.
AMP_TRAIN_API amp_status_t amp_offload_plan(
    const uint64_t *   unit_bytes,
    const int32_t *    unit_priority, // lower value = kept resident first (NULL => natural order 0..n-1)
    int32_t            n_units,
    uint64_t           fixed_resident_bytes,
    uint64_t           non_base_vram_bytes,
    uint64_t           vram_budget_bytes,
    amp_offload_plan_t * out_plan,
    int32_t *          out_is_resident);

AMP_TRAIN_API amp_status_t amp_host_mem_available_bytes(uint64_t * out_avail_bytes);

// Race-free double-buffered (or k-buffered) hybrid layer streamer.
// All GPU/CPU slot buffers are owned by the caller (e.g. PyTorch tensors) and registered via register_slot().
AMP_TRAIN_API amp_status_t amp_streamer_create(
    int32_t                n_units,
    int32_t                n_slots,
    int32_t                use_cuda,
    int32_t                device_id,
    int32_t                poison_on_evict,
    amp_streamer_handle ** out_handle);

AMP_TRAIN_API void amp_streamer_destroy(amp_streamer_handle * handle);

AMP_TRAIN_API amp_status_t amp_streamer_register_slot(
    amp_streamer_handle * handle,
    int32_t               slot_idx,
    void *                slot_ptr,
    size_t                slot_bytes);

AMP_TRAIN_API amp_status_t amp_streamer_register_unit(
    amp_streamer_handle * handle,
    int32_t               unit_id,
    int32_t               is_resident,
    void *                resident_ptr,
    const void *          host_ptr,
    size_t                nbytes);

AMP_TRAIN_API amp_status_t amp_streamer_prefetch_hint(
    amp_streamer_handle * handle,
    int32_t               unit_id);

AMP_TRAIN_API amp_status_t amp_streamer_acquire(
    amp_streamer_handle * handle,
    int32_t               unit_id,
    void *                compute_stream,
    void **               out_dev_ptr,
    int32_t *             out_slot_idx,
    uint64_t *            out_generation);

AMP_TRAIN_API amp_status_t amp_streamer_release(
    amp_streamer_handle * handle,
    int32_t               slot_idx,
    uint64_t              generation,
    void *                compute_stream);

AMP_TRAIN_API amp_status_t amp_streamer_get_stats(
    const amp_streamer_handle * handle,
    uint64_t *                  out_copies_issued,
    uint64_t *                  out_cache_hits);

// Native llama.cpp LoRA GGUF exporter (exact match to src/llama-adapter.cpp).
AMP_TRAIN_API amp_status_t amp_lora_export_gguf(
    const char *                   out_path,
    const char *                   arch,
    float                          alpha,
    const amp_lora_tensor_desc_t * tensors,
    int32_t                        n_tensors,
    const uint32_t *               alora_tokens,
    int32_t                        n_alora_tokens,
    int32_t                        is_tied_embeddings);

#ifdef __cplusplus
}
#endif
