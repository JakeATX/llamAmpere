#pragma once

// Wide verify for GGML_TYPE_AIT5V_U2_512 at N = 17..64 tokens (tree verify of up to 64 rows), NVIDIA SM >= 8.0:
// single MUL_MATs, groups of MUL_MATs that read one activation, and the fused {ffn_gate, ffn_up, GLU}.
//
//   N 17..32  one CTA per 16-row slab, 128 threads: each 16 x 512 weight block is staged into shared memory once and run
//             against every token; 4 warps split the block's K. The integer sums, the FP32 epilogue and the cross-warp sum
//             order are those of k_ait5v_verify_imma, so a column is bit-identical to the N <= 16 verify kernel.
//             The fused GLU alternates gate and up blocks through the same 2-slot ring.
//   N 33..64  one CTA per 64-row x 48 / 64-token tile, 256 threads = 4 row warps x 2 token warps: the activations of one
//             H256 block are staged once for all rows (and for both gate and up), the weights are decoded once for all
//             tokens. Every warp covers all of K with the epilogue of k_ait5v_prefill_imma in the same H256 order, so
//             the output is bit-identical to that kernel (and not to the N <= 16 one, whose sum order differs).
//
// A grouped or fused output is bit-identical to the single launches of the same N (before the GLU).
//
// Switches (everything off by default):
//   GGML_CUDA_WIDE64_VERIFY  1 = the *_try entries below take N = 17..64; 0 = off (always wins);
//                            unset = follows LLAMA_SPEC_WIDE64 (on only when that is set to a nonzero number)
//   GGML_CUDA_WIDE64_GRAPH   1 = the *_try entries replay per-row-count CUDA graphs (wide64_graph_cache) on streams
//                            that are not already being captured; unset or 0 = direct launches
// GGML_CUDA_AIT5V_GLU=0 and GGML_CUDA_AIT5V_GROUP=0 keep the fused / grouped callers in ait5v-glu.cu off as before.
//
// Build GGML_WIDE64_STANDALONE (tests/test-wide64-verify.cu) to compile without the rest of ggml-cuda; N <= 16 then runs
// the same kernel family with 1 or 2 n8 tiles instead of ggml_cuda_ait5v_mul_mat_raw.

#if defined(GGML_WIDE64_STANDALONE)
#include <cuda_runtime.h>
// same values as ait5v-glu.cuh
#define GGML_CUDA_AIT5V_GRP_MAX 8
enum ggml_cuda_ait5v_glu_op {
    GGML_CUDA_AIT5V_GLU_SWIGLU       = 0,
    GGML_CUDA_AIT5V_GLU_GEGLU        = 1,
    GGML_CUDA_AIT5V_GLU_SWIGLU_OAI   = 2,
    GGML_CUDA_AIT5V_GLU_SWIGLU_CLAMP = 3,
};
#else
#include "common.cuh"
#include "ait5v-glu.cuh"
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
// launches with N = n (1..64); n <= 0 = all
uint64_t ggml_cuda_wide64_fire_count(int n);       // single MUL_MATs
uint64_t ggml_cuda_wide64_group_fire_count(int n); // grouped MUL_MATs, one per group
uint64_t ggml_cuda_wide64_glu_fire_count(int n);   // fused GLUs
void     ggml_cuda_wide64_reset_fire_count(void);  // all three
void     ggml_cuda_wide64_graph_stats(struct ggml_cuda_wide64_graph_stats_t * out); // the cache of the *_try entries
void     ggml_cuda_wide64_graph_clear(void);
}

// Y[n*ldy + m] = W x activations prepped by ggml_cuda_ait5v_prep_q8 (same contract as ggml_cuda_ait5v_mul_mat_raw),
// N = 1..64, M % 16 == 0, K % 512 == 0, W (and at N > 32 Xq) 16-B aligned. mode 0 = u8 x s8 IMMA, 1 = s8 x s8 control. N <= 16 delegates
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

// Y[i][n*ldy[i] + m] = W[i] x for n members (1..GGML_CUDA_AIT5V_GRP_MAX) with row length K, u8 x s8 IMMA. raw: N = 1..64,
// N <= 16 delegates to ggml_cuda_ait5v_mm_small (standalone: 1/2-tile kernels), ignores the env switches and the graph
// cache. try: same gates and return value as ggml_cuda_wide64_ait5v_verify_try.
void ggml_cuda_wide64_ait5v_group_raw(
        const uint8_t * const * W, float * const * Y, const int64_t * ldy, const int64_t * M, int n,
        int64_t N, int64_t K, const int8_t * Xq, const float * Xd, const float * Xs, cudaStream_t stream);
bool ggml_cuda_wide64_ait5v_group_try(
        const uint8_t * const * W, float * const * Y, const int64_t * ldy, const int64_t * M, int n,
        int64_t N, int64_t K, const int8_t * Xq, const float * Xd, const float * Xs, int device, cudaStream_t stream);

// Y[n*ldy + m] = glu(Wg x, Wu x), glu_op = ggml_cuda_ait5v_glu_op. raw / try as above (N <= 16: ggml_cuda_ait5v_glu_small).
void ggml_cuda_wide64_ait5v_glu_raw(
        const uint8_t * Wg, const uint8_t * Wu, float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        const int8_t * Xq, const float * Xd, const float * Xs, int glu_op, float alpha, float limit, cudaStream_t stream);
bool ggml_cuda_wide64_ait5v_glu_try(
        const uint8_t * Wg, const uint8_t * Wu, float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        const int8_t * Xq, const float * Xd, const float * Xs, int glu_op, float alpha, float limit,
        int device, cudaStream_t stream);
