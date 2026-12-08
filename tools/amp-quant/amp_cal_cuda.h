#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace amp {

static constexpr int64_t AMP_CAL_MAX_CUDA_TILE = 4096; // 4096*4096*4 B = 64 MiB VRAM cap per device

// Pure-CPU exact FP64 upper-triangle SYRK accumulator:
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
// Multi-GPU safe CUDA calibration context: maintains per-device cuBLAS handles (CUBLAS_PEDANTIC_MATH)
// and per-device scratch buffers, resolving pointer ownership via cudaPointerGetAttributes + RAII cudaSetDevice.
class AmpCalCudaCtx {
public:
    AmpCalCudaCtx() = default;
    ~AmpCalCudaCtx();

    AmpCalCudaCtx(const AmpCalCudaCtx &) = delete;
    AmpCalCudaCtx & operator=(const AmpCalCudaCtx &) = delete;

    bool init(int default_device_id = -1, std::string * err = nullptr);
    void destroy();
    bool is_ready() const { return ready_; }

    bool accumulate_syrk_upper(
            const float * X_ptr,
            bool is_device_ptr,
            int64_t K,
            int64_t N_tok,
            int64_t lda,
            double * H_triu_acc_f64,
            double * diag_acc_f64,
            int64_t tile_size_override = 0);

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
    struct DevState {
        int        dev_id         = 0;
        void *     cublas_handle  = nullptr; // cublasHandle_t
        float *    d_x_scratch    = nullptr;
        size_t     d_x_cap        = 0;
        float *    d_tile         = nullptr;
        size_t     d_tile_cap     = 0;
        int32_t *  d_ids_scratch  = nullptr;
        size_t     d_ids_cap      = 0;
        float *    d_moe_diag     = nullptr;
        size_t     d_moe_diag_cap = 0;
        uint32_t * d_moe_cnt      = nullptr;
        size_t     d_moe_cnt_cap  = 0;
    };

    DevState * get_or_create_dev(int dev_id);
    int        resolve_ptr_device(const void * ptr, bool is_dev) const;
    bool       ensure_x_scratch(DevState & ds, size_t n_floats);
    bool       ensure_tile_scratch(DevState & ds, size_t n_floats);
    bool       ensure_ids_scratch(DevState & ds, size_t n_ints);
    bool       ensure_moe_diag_scratch(DevState & ds, size_t n_experts, size_t K);

    bool                            ready_         = false;
    int                             default_dev_   = 0;
    std::unordered_map<int, DevState> devs_;
    float *                         h_tile_pinned_ = nullptr;
    size_t                          h_tile_cap_    = 0;
};
#endif

} // namespace amp
