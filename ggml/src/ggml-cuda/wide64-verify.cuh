#pragma once

// Wide verify for GGML_TYPE_AIT5V_U2_512 at N = 17..64 tokens (tree verify of up to 64 rows), NVIDIA SM >= 8.0.
//
// One CTA per 16-row slab streams each 16 x 512 weight block into shared memory once and runs it against every token:
// 4 warps split the block's K (as k_ait5v_verify_imma does), and at N > 32 a second group of 4 warps reads the same
// staged block for tokens 32..63, so the weight traffic of a 64-row verify is that of one row. Per column the integer
// sums, the FP32 epilogue and the cross-warp sum order are those of k_ait5v_verify_imma, so a column's output is
// bit-identical to what the N <= 16 verify kernel gives for it.
//
//   N  17..24: 128 threads, 3 n8 tiles      N 33..48: 256 threads, 2 x 3 n8 tiles
//   N  25..32: 128 threads, 4 n8 tiles      N 49..64: 256 threads, 2 x 4 n8 tiles
//
// Switches (everything off by default):
//   GGML_CUDA_WIDE64_VERIFY  1 = ggml_cuda_wide64_ait5v_verify_try takes N = 17..64; 0 = off (always wins);
//                            unset = follows LLAMA_SPEC_WIDE64 (on only when that is set to a nonzero number)
//   GGML_CUDA_WIDE64_GRAPH   1 = verify_try replays per-row-count CUDA graphs (wide64_graph_cache) on streams that
//                            are not already being captured; unset or 0 = direct launches
//
// Build GGML_WIDE64_STANDALONE (tests/test-wide64-verify.cu) to compile without the rest of ggml-cuda; N <= 16 then runs
// the same kernel family with 1 or 2 n8 tiles instead of ggml_cuda_ait5v_mul_mat_raw.

#if defined(GGML_WIDE64_STANDALONE)
#include <cuda_runtime.h>
#else
#include "common.cuh"
#endif

#include <cstddef>
#include <cstdint>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <functional>
#include <mutex>
#include <unordered_map>

// Per-row-count CUDA graph cache. Key = (device, stream, tag, row bucket); the caller's tag must change whenever the
// pointers or shapes baked into launch() change. row_step 1 = one graph per exact row count; row_step > 1 groups rows
// into buckets and is only correct when launch() runs the bucket's padded size.
class wide64_graph_cache {
public:
    struct stats_t {
        uint64_t hits        = 0;
        uint64_t captures    = 0;
        uint64_t fallbacks   = 0; // capture or instantiate failed: launched directly (retried on the next call)
        uint64_t evictions   = 0;
        uint64_t live_graphs = 0;
        uint64_t direct      = 0; // cache off or stream already capturing: launched directly
    };

    explicit wide64_graph_cache(int32_t row_step = 1, size_t max_graphs = 64);
    ~wide64_graph_cache();
    wide64_graph_cache(const wide64_graph_cache &) = delete;
    wide64_graph_cache & operator=(const wide64_graph_cache &) = delete;

    // Replays the graph of this key, or captures launch() into one and launches it. Returns the first CUDA error of the
    // final launch path (capture and instantiate errors are absorbed by falling back to a direct launch).
    cudaError_t replay_or_capture(int device, cudaStream_t stream, uint64_t tag, int32_t rows,
            const std::function<void()> & launch);

    void    invalidate_tag(uint64_t tag);
    void    clear();
    stats_t stats() const;
    void    set_enabled(bool on);
    bool    enabled() const;

private:
    struct key_t {
        int          device;
        cudaStream_t stream;
        uint64_t     tag;
        int32_t      row_bucket;
        bool operator==(const key_t & o) const {
            return device == o.device && stream == o.stream && tag == o.tag && row_bucket == o.row_bucket;
        }
    };
    struct key_hash {
        size_t operator()(const key_t & k) const;
    };
    struct entry_t {
        cudaGraphExec_t exec     = nullptr;
        uint64_t        last_use = 0;
    };

    void evict_lru_locked();

    mutable std::mutex mtx;
    std::unordered_map<key_t, entry_t, key_hash> graphs;
    stats_t  st;
    uint64_t clock      = 0;
    int32_t  row_step   = 1;
    size_t   max_graphs = 64;
    bool     on         = true;
};
#endif // !GGML_USE_HIP && !GGML_USE_MUSA

struct ggml_cuda_wide64_graph_stats_t {
    uint64_t hits;
    uint64_t captures;
    uint64_t fallbacks;
    uint64_t evictions;
    uint64_t live_graphs;
    uint64_t direct;
};

extern "C" {
bool     ggml_cuda_wide64_verify_enabled(void);   // GGML_CUDA_WIDE64_VERIFY / LLAMA_SPEC_WIDE64, see above
bool     ggml_cuda_wide64_graph_enabled(void);    // GGML_CUDA_WIDE64_GRAPH
uint64_t ggml_cuda_wide64_fire_count(int n);      // wide launches with N = n (1..64); n <= 0 = all
void     ggml_cuda_wide64_reset_fire_count(void);
void     ggml_cuda_wide64_graph_stats(struct ggml_cuda_wide64_graph_stats_t * out); // the cache of verify_try
void     ggml_cuda_wide64_graph_clear(void);
}

// Y[n*ldy + m] = W x activations prepped by ggml_cuda_ait5v_prep_q8 (same contract as ggml_cuda_ait5v_mul_mat_raw),
// N = 1..64, M % 16 == 0, K % 512 == 0, W 16-B aligned. mode 0 = u8 x s8 IMMA, 1 = s8 x s8 control. N <= 16 delegates
// to ggml_cuda_ait5v_mul_mat_raw (standalone: the 1/2-tile kernels). Ignores the env switches and the graph cache.
void ggml_cuda_wide64_ait5v_mul_mat_raw(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, cudaStream_t stream);

// The hook of ggml_cuda_op_mul_mat_ait5v: false (nothing launched) when the switch is off, N is outside 17..64, the
// shape or alignment does not fit or the device is below SM 8.0; else launches (graph replay when enabled) and returns
// true.
bool ggml_cuda_wide64_ait5v_verify_try(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, int device, cudaStream_t stream);
