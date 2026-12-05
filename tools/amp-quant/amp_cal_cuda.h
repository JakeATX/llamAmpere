#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace amp {

// Pure-CPU exact FP64 upper-triangle SYRK accumulator:
//   X is row-major [N_tok, K] with row stride `lda` floats (in ggml terms: ne[0]=K, ne[1]=N_tok, nb[1]=lda*4).
//   Accumulates H_triu[r, c] += sum_t X[t, r] * X[t, c] for 0 <= r <= c < K, plus diag_acc[r].
bool amp_cal_cpu_syrk_upper(
        const float * X_host,
        int64_t K,
        int64_t N_tok,
        int64_t lda,
        double * H_triu_acc_f64,
        double * diag_acc_f64,
        int n_threads = 0);

// Pure-CPU MoE routed diagonal + token counts accumulator.
bool amp_cal_cpu_moe_diag(
        const float * src1_host,
        const int32_t * ids_host,
        int64_t K,
        int64_t src1_ne1,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_top_k,
        int64_t n_tok,
        int64_t ids_nb1_i,
        int64_t n_experts,
        double * diag_acc_f64,
        uint64_t * counts_acc);

// Pure-CPU MoE per-expert small-K full upper-triangle SYRK accumulator (+ pooled upper-triangle).
bool amp_cal_cpu_moe_small_k_full(
        const float * src1_host,
        const int32_t * ids_host,
        int64_t K,
        int64_t src1_ne1,
        int64_t src1_nb1_f,
        int64_t src1_nb2_f,
        int64_t n_top_k,
        int64_t n_tok,
        int64_t ids_nb1_i,
        int64_t n_experts,
        double * pooled_triu_acc_f64,
        double * expert_triu_acc_f64,
        uint64_t * counts_acc);

#ifdef GGML_USE_CUDA
class AmpCalCudaCtx {
public:
    AmpCalCudaCtx() = default;
    ~AmpCalCudaCtx();

    AmpCalCudaCtx(const AmpCalCudaCtx &) = delete;
    AmpCalCudaCtx & operator=(const AmpCalCudaCtx &) = delete;

    // Initialize cuBLAS handle (PEDANTIC_MATH exact FP32) and tiled GPU scratch (<= 64 MiB VRAM!).
    bool init(int device_id = -1, std::string * err = nullptr);
    void destroy();
    bool is_ready() const { return ready_; }

    // GPU-direct exact FP32 tiled SYRK/GEMM upper-triangle accumulator into FP64 host buffer.
    // Works on BOTH device-resident src1->data (zero PCIe activation copy!) and host-resident src1->data.
    bool accumulate_syrk_upper(
            const float * X_ptr,
            bool is_device_ptr,
            int64_t K,
            int64_t N_tok,
            int64_t lda,
            double * H_triu_acc_f64,
            double * diag_acc_f64,
            int64_t tile_size_override = 0);

    // GPU-direct MoE routed per-expert diagonal + token count accumulation (for MUL_MAT_ID).
    bool accumulate_moe_diag(
            const float * src1_ptr,
            bool src1_is_dev,
            const int32_t * ids_ptr,
            bool ids_is_dev,
            int64_t K,
            int64_t src1_ne1,
            int64_t src1_nb1_f,
            int64_t src1_nb2_f,
            int64_t n_top_k,
            int64_t n_tok,
            int64_t ids_nb1_i,
            int64_t n_experts,
            double * diag_acc_f64,
            uint64_t * counts_acc);

    // GPU-direct MoE small-K (K <= 1024) per-expert full upper-triangle SYRK + pooled SYRK.
    bool accumulate_moe_small_k_full(
            const float * src1_ptr,
            bool src1_is_dev,
            const int32_t * ids_ptr,
            bool ids_is_dev,
            int64_t K,
            int64_t src1_ne1,
            int64_t src1_nb1_f,
            int64_t src1_nb2_f,
            int64_t n_top_k,
            int64_t n_tok,
            int64_t ids_nb1_i,
            int64_t n_experts,
            double * pooled_triu_acc_f64,
            double * expert_triu_acc_f64,
            uint64_t * counts_acc);

private:
    bool ensure_x_scratch(size_t n_floats);
    bool ensure_tile_scratch(size_t n_floats);
    bool ensure_ids_scratch(size_t n_ints);
    bool ensure_moe_diag_scratch(size_t n_experts, size_t K);

    bool     ready_          = false;
    int      device_id_      = 0;
    void *   cublas_handle_  = nullptr; // cublasHandle_t
    float *  d_x_scratch_    = nullptr;
    size_t   d_x_cap_        = 0;
    float *  d_tile_         = nullptr; // max 4096*4096 floats = 64 MiB
    size_t   d_tile_cap_     = 0;
    float *  h_tile_pinned_  = nullptr; // pinned host staging matching d_tile_
    size_t   h_tile_cap_     = 0;
    int32_t * d_ids_scratch_ = nullptr;
    size_t   d_ids_cap_      = 0;
    float *  d_moe_diag_     = nullptr;
    size_t   d_moe_diag_cap_ = 0;
    uint32_t * d_moe_cnt_    = nullptr;
    size_t   d_moe_cnt_cap_  = 0;
};
#endif

} // namespace amp
