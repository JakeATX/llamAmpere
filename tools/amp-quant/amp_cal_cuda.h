#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace amp {

static constexpr int64_t AMP_CAL_MAX_CUDA_TILE      = 4096;               // 4096*4096*4 B = 64 MiB VRAM cap per device
static constexpr size_t  AMP_CAL_TRIU_SLOT_FLOATS   = 1572864u;           // 6 MiB/slot -> 24 MiB total for 4-slot async ring buffer
static constexpr int     AMP_CAL_RING_SLOTS         = 4;
static constexpr size_t  AMP_CAL_GATHER_CHUNK_BYTES = 8u * 1024u * 1024u; // 8 MiB chunk cap for on-device HESSDOWN row gather

// Environment kill-switch helpers (shared by amp_cal_cuda.cu and amp_cal_engine.cpp plan_string).
#ifdef GGML_USE_CUDA
bool amp_cal_pedantic_math_env();
bool amp_cal_host_acc_env();
#else
inline bool amp_cal_pedantic_math_env() {
    const char * pm = std::getenv("AMP_CAL_PEDANTIC_MATH");
    if (pm && (std::strcmp(pm, "1") == 0 || std::strcmp(pm, "true") == 0)) {
        return true;
    }
    const char * cm = std::getenv("AMP_CAL_CUBLAS_MATH");
    if (cm && std::strcmp(cm, "pedantic") == 0) {
        return true;
    }
    return false;
}

inline bool amp_cal_host_acc_env() {
    const char * e = std::getenv("AMP_CAL_HOST_ACC");
    return e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0);
}
#endif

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
// Multi-GPU safe CUDA calibration context:
// - TF32 Tensor Cores by default (AMP_CAL_PEDANTIC_MATH=1 kill switch); tiny-K (<=16) stays FP32 pedantic.
// - Dynamic VRAM-budgeted GPU-resident FP64 Hessian accumulators, flushed D2H only on checkpoint / end of Pass-1.
// - Lazy 4-slot async pinned ring buffer + persistent host worker pool when accumulators exceed free VRAM
//   (or AMP_CAL_HOST_ACC=1). Zero per-tile std::thread spawn/join and zero mid-graph syncs while slots are free.
class AmpCalCudaCtx {
public:
    AmpCalCudaCtx() = default;
    ~AmpCalCudaCtx();

    AmpCalCudaCtx(const AmpCalCudaCtx &) = delete;
    AmpCalCudaCtx & operator=(const AmpCalCudaCtx &) = delete;

    bool init(int default_device_id = -1, std::string * err = nullptr);
    void destroy();
    bool is_ready() const { return ready_; }

    // Flush all pending async ring-buffer additions and copy dirty GPU-resident accumulators D2H into their
    // exact host buffers. When release==true, frees all GPU accumulator allocations (e.g. before allocating a
    // larger deep-context KV cache or switching layers in --stream-layers).
    bool flush_gpu_acc(
            bool release,
            bool * nonfinite_out = nullptr,
            uint64_t * gate_nonfinite_out = nullptr,
            uint64_t * diag_bad_rows_out = nullptr);

    // Optional: check if a host pointer is currently resident on GPU.
    bool is_gpu_resident(const void * host_ptr) const;

    bool accumulate_syrk_upper(
            const float * X_ptr,
            bool is_device_ptr,
            int64_t K,
            int64_t N_tok,
            int64_t lda,
            double * H_triu_acc_f64,
            double * diag_acc_f64,
            int64_t tile_size_override = 0,
            const float * sqrt_w_host = nullptr);

    bool accumulate_diag_only(
            const float * X_ptr,
            bool is_device_ptr,
            int64_t K,
            int64_t N_tok,
            int64_t lda,
            const float * sqrt_w_host,
            double * diag_acc_f64,
            uint64_t * counts_acc,
            double * w_sum_acc = nullptr,
            double * w2_sum_acc = nullptr);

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
            uint64_t * counts_acc,
            const float * sqrt_w_host = nullptr,
            double * w_sum_acc = nullptr,
            double * w2_sum_acc = nullptr,
            bool * w_sums_done_out = nullptr);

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
            uint64_t * counts_acc,
            const float * sqrt_w_host = nullptr,
            double * w_sum_acc = nullptr,
            double * w2_sum_acc = nullptr,
            bool * w_sums_done_out = nullptr);

    // Fused GPU MoE router gate-mass capture: stash top-k ids D2D on ffn_moe_topk-<il>, then accumulate
    // hits/sum/sq/events/nonfinite on GPU at ffn_moe_weighted-<il> (D2H only on flush_gpu_acc).
    bool stash_gate_ids(
            int layer_idx,
            const int32_t * ids_dev,
            int64_t n_used,
            int64_t n_tok,
            size_t nb0_b,
            size_t nb1_b,
            int64_t n_expert);

    bool accumulate_gate_mass(
            int layer_idx,
            const float * wt_dev,
            int64_t n_used,
            int64_t n_tok,
            size_t nb1_b,
            size_t nb2_b,
            uint64_t * hits_host,
            double * sum_host,
            double * sq_host,
            uint64_t * events_host,
            uint64_t * nonfinite_host,
            bool * matched_out = nullptr);

    void clear_gate_stash(int layer_idx);
    bool flush_and_release_gate_acc(int layer_idx);

    // Gather only selected MoE routed rows (subset_slot_of[ex] >= 0) on-device using k_amp_gather_rows
    // and copy only those selected rows to host (bounded <= AMP_CAL_GATHER_CHUNK_BYTES = 8 MiB VRAM chunking).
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
    struct GpuAccSlot {
        int    dev_id   = 0;
        void * d_ptr    = nullptr;
        void * host_ptr = nullptr;
        size_t n_bytes  = 0;
        bool   dirty    = false;
    };

    struct GateStashDev {
        int       dev_id    = 0;
        int32_t * d_ids     = nullptr;
        size_t    cap_ints  = 0;
        int64_t   n_used    = 0;
        int64_t   n_tok     = 0;
        int64_t   n_expert  = 0;
        bool      valid     = false;
    };

    struct GateAccGpu {
        int                  dev_id      = 0;
        int64_t              n_expert    = 0;
        unsigned long long * d_hits      = nullptr;
        double *             d_sum       = nullptr;
        double *             d_sq        = nullptr;
        unsigned long long * d_events    = nullptr;
        unsigned long long * d_nonfinite = nullptr;
        uint64_t *           h_hits      = nullptr;
        double *             h_sum       = nullptr;
        double *             h_sq        = nullptr;
        uint64_t *           h_events    = nullptr;
        uint64_t *           h_nonfinite = nullptr;
        bool                 dirty       = false;
    };

    struct DevState {
        int                  dev_id           = 0;
        void *               cublas_handle    = nullptr; // cublasHandle_t
        int                  cur_math_mode    = -1;      // cublasMath_t cached to avoid redundant calls
        void *               stream_cal       = nullptr; // cudaStream_t
        void *               stream_d2h       = nullptr; // cudaStream_t
        void *               ev_x_consumed    = nullptr; // cudaEvent_t (Wait-after-read for ggml buffer reuse safety)
        void *               ev_gate          = nullptr; // cudaEvent_t
        void *               ev_pack_done[AMP_CAL_RING_SLOTS] = {}; // cudaEvent_t
        void *               ev_d2h_done[AMP_CAL_RING_SLOTS]  = {}; // cudaEvent_t
        float *              d_x_scratch      = nullptr;
        size_t               d_x_cap          = 0;
        float *              d_tile           = nullptr;
        size_t               d_tile_cap       = 0;
        float *              d_triu[AMP_CAL_RING_SLOTS] = {};
        size_t               d_triu_cap       = 0;       // floats per slot (<= AMP_CAL_TRIU_SLOT_FLOATS)
        int32_t *            d_ids_scratch    = nullptr;
        size_t               d_ids_cap        = 0;
        float *              d_sqrt_w         = nullptr;
        size_t               d_sqrt_w_cap     = 0;
        double *             d_moe_diag       = nullptr;
        size_t               d_moe_diag_cap   = 0;
        uint32_t *           d_moe_cnt        = nullptr;
        size_t               d_moe_cnt_cap    = 0;
        uint32_t *           d_bad_flag       = nullptr;
        unsigned long long * d_diag_bad_rows  = nullptr;
        int                  acc_spill_warned = 0;
        std::unordered_map<int, GateStashDev> gate_stash;
        std::unordered_map<int, GateAccGpu>   gate_acc;
    };

    DevState * get_or_create_dev(int dev_id);
    int        resolve_ptr_device(const void * ptr, bool is_dev) const;
    bool       set_cublas_math_for_k(DevState & ds, int64_t K);
    bool       ensure_streams(DevState & ds);
    bool       ensure_flags(DevState & ds);
    bool       ensure_x_scratch(DevState & ds, size_t n_floats);
    bool       ensure_d_tile_scratch(DevState & ds, size_t n_floats);
    bool       ensure_h_tile_pinned(size_t n_floats);
    bool       ensure_triu_ring_scratch(DevState & ds, size_t n_floats_per_slot);
    bool       ensure_ids_scratch(DevState & ds, size_t n_ints);
    bool       ensure_sqrt_w(DevState & ds, const float * sqrt_w_host, int64_t n_tok, const float ** d_out);
    bool       ensure_moe_diag_scratch(DevState & ds, size_t n_experts, size_t K);

    // Dynamic VRAM-budgeted GPU accumulator slot lookup / promotion (returns nullptr when spilled to host).
    void *     ensure_gpu_acc_slot(DevState & ds, void * host_ptr, size_t n_bytes, bool * failed_out = nullptr);
    bool       flush_single_slot(const void * host_ptr, bool release);
    bool       drain_ring_queue();

    bool       ring_enqueue_triu_banded(
            DevState & ds,
            const float * d_tile,
            int64_t r0,
            int64_t mr,
            int64_t K,
            double * dst_triu_f64,
            double * dst_diag_f64,
            bool allow_parallel_host,
            uint64_t * d2h_bytes_out);

    bool       ring_enqueue_rect_banded(
            DevState & ds,
            const float * d_tile,
            int64_t r0,
            int64_t mr,
            int64_t c0,
            int64_t mc,
            int64_t K,
            double * dst_triu_f64,
            bool allow_parallel_host,
            uint64_t * d2h_bytes_out);

    bool       ring_enqueue_full_triu_fast(
            DevState & ds,
            const float * d_tile,
            int64_t K,
            double * dst_triu_f64,
            uint64_t * d2h_bytes_out);

    struct RingImpl;

    bool                                        ready_            = false;
    int                                         default_dev_      = 0;
    bool                                        use_gpu_acc_      = true;
    size_t                                      acc_headroom_b_   = 1536u * 1024u * 1024u;
    size_t                                      acc_hard_cap_b_   = 0; // 0 = bounded only by free VRAM - headroom
    size_t                                      acc_used_b_       = 0;
    std::unordered_map<int, DevState>           devs_;
    std::unordered_map<const void *, GpuAccSlot> acc_slots_;
    float *                                     h_tile_pinned_    = nullptr;
    size_t                                      h_tile_cap_       = 0;
    float *                                     h_triu_pinned_[AMP_CAL_RING_SLOTS] = {};
    size_t                                      h_triu_cap_       = 0;
    RingImpl *                                  ring_             = nullptr;

    // Persistent scratch buffers (eliminates per-call std::vector heap allocs in hot callbacks).
    std::vector<float>                          h_src1_tmp_;
    std::vector<int32_t>                        h_ids_tmp_;
    std::vector<double>                         h_diag_tmp_;
    std::vector<uint32_t>                       h_cnt_tmp_;
    std::vector<int32_t>                        h_ptok_tmp_;
    std::vector<int32_t>                        h_pi11_tmp_;
    std::vector<int64_t>                        h_exp_off_tmp_;
    std::vector<std::vector<int32_t>>           h_btok_tmp_;
    std::vector<std::vector<int32_t>>           h_bi11_tmp_;
    std::vector<float>                          h_gather_tmp_;
};
#endif

} // namespace amp
