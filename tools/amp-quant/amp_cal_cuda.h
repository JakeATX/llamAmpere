#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace amp {

static constexpr int64_t AMP_CAL_MAX_CUDA_TILE    = 4096;               // 4096*4096*4 B = 64 MiB VRAM cap per device
static constexpr size_t  AMP_CAL_TRIU_SLOT_FLOATS = 1572864u;           // 6 MiB/slot -> 12 MiB total for 2-slot async triu double-buffer
static constexpr size_t  AMP_CAL_GATHER_CHUNK_BYTES = 8u * 1024u * 1024u; // 8 MiB chunk cap for on-device HESSDOWN row gather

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

    // Gather only selected MoE routed rows (subset_slot_of[ex] >= 0) on-device using k_amp_gather_rows
    // and copy only those selected rows to host (bounded <= AMP_CAL_GATHER_CHUNK_BYTES = 8 MiB VRAM chunking).
    // Rows with ex < 0 || ex >= n_experts are skipped.
    // If non_selected_counts is non-null (must have length >= n_experts), it is incremented by 1 for each
    // routed event whose expert is in [0, n_experts) with subset_slot_of[ex] < 0; selected rows are NOT
    // counted there so callers can drop non-finite rows before updating expert_counts via out_expert_ids.
    // Outputs (gathered_out [n_sel * K], out_slots [n_sel], out_expert_ids [n_sel]) preserve (tok, rk) order.
    bool gather_selected_rows_to_host(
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
            const int32_t * subset_slot_of,
            std::vector<float> & gathered_out,
            std::vector<int32_t> & out_slots,
            std::vector<int32_t> & out_expert_ids,
            std::vector<uint64_t> * non_selected_counts = nullptr);

private:
    struct DevState {
        int        dev_id           = 0;
        void *     cublas_handle    = nullptr; // cublasHandle_t
        void *     stream_cal       = nullptr; // cudaStream_t
        void *     stream_d2h       = nullptr; // cudaStream_t
        void *     ev_pack_done[2]  = { nullptr, nullptr }; // cudaEvent_t
        void *     ev_d2h_done[2]   = { nullptr, nullptr }; // cudaEvent_t
        float *    d_x_scratch      = nullptr;
        size_t     d_x_cap          = 0;
        float *    d_tile           = nullptr;
        size_t     d_tile_cap       = 0;
        float *    d_triu[2]        = { nullptr, nullptr };
        size_t     d_triu_cap       = 0;       // floats per slot (<= AMP_CAL_TRIU_SLOT_FLOATS)
        int32_t *  d_ids_scratch    = nullptr;
        size_t     d_ids_cap        = 0;
        float *    d_moe_diag       = nullptr;
        size_t     d_moe_diag_cap   = 0;
        uint32_t * d_moe_cnt        = nullptr;
        size_t     d_moe_cnt_cap    = 0;
    };

    DevState * get_or_create_dev(int dev_id);
    int        resolve_ptr_device(const void * ptr, bool is_dev) const;
    bool       ensure_streams(DevState & ds);
    bool       ensure_x_scratch(DevState & ds, size_t n_floats);
    bool       ensure_d_tile_scratch(DevState & ds, size_t n_floats);
    bool       ensure_h_tile_pinned(size_t n_floats);
    bool       ensure_tile_scratch(DevState & ds, size_t n_floats);
    bool       ensure_triu_scratch(DevState & ds, size_t n_floats_per_slot);
    bool       ensure_ids_scratch(DevState & ds, size_t n_ints);
    bool       ensure_moe_diag_scratch(DevState & ds, size_t n_experts, size_t K);
    bool       pack_d2h_acc_triu_banded(
            DevState & ds,
            const float * d_tile,
            int64_t r0,
            int64_t mr,
            int64_t K,
            double * dst_triu_f64,
            double * dst_diag_f64,
            bool allow_parallel_host,
            uint64_t * d2h_bytes_out,
            double * wait_sec_out,
            double * host_add_sec_out);

    bool                            ready_            = false;
    int                             default_dev_      = 0;
    std::unordered_map<int, DevState> devs_;
    float *                         h_tile_pinned_    = nullptr;
    size_t                          h_tile_cap_       = 0;
    float *                         h_triu_pinned_[2] = { nullptr, nullptr };
    size_t                          h_triu_cap_       = 0;
};
#endif

} // namespace amp
