#pragma once

// Low-rank full-vocabulary screen for speculative draft heads.
//
// A draft head only has to find the best few tokens of each row, so it does not need to read all of output.weight:
//   stage 1a  x [T, width] is projected on an orthonormal basis P [rank, width] and quantized to Q8_0
//   stage 1b  every vocabulary row is scored in that basis, S = head * P^T [n_vocab, rank] in Q4_0 or Q8_0
//   stage 1c  the best `pick` tokens per row are selected
//   stage 2   only those rows of the original head are scored exactly (FP32), the best top_k are returned
//
// A token the screen misses costs draft acceptance only, verification always uses the full head.

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

constexpr int DRAFT_HEAD_PCA_MAX_ROWS  = 8;        // rows of x per launch
constexpr int DRAFT_HEAD_PCA_MAX_RANK  = 1024;     // multiple of 256
constexpr int DRAFT_HEAD_PCA_MAX_WIDTH = 8192;     // multiple of 256
constexpr int DRAFT_HEAD_PCA_MAX_VOCAB = 262144;
constexpr int DRAFT_HEAD_PCA_MAX_PICK  = 512;
constexpr int DRAFT_HEAD_PCA_MAX_TOP_K = 64;

enum draft_head_pca_screen_type {
    DRAFT_HEAD_PCA_SCREEN_Q4_0,
    DRAFT_HEAD_PCA_SCREEN_Q8_0,
};

enum draft_head_pca_head_type {
    DRAFT_HEAD_PCA_HEAD_Q4_K,
    DRAFT_HEAD_PCA_HEAD_Q6_K,
    DRAFT_HEAD_PCA_HEAD_Q8_0,
    DRAFT_HEAD_PCA_HEAD_F16,
};

struct draft_head_pca_args {
    int n_rows;
    int width;
    int rank;
    int n_vocab;
    int pick;   // candidates per row for stage 2, top_k..512
    int top_k;

    draft_head_pca_screen_type screen_type;
    draft_head_pca_head_type   head_type;

    float logit_scale; // 0 = off
    float softcap;     // 0 = off

    const float * x;             // [n_rows][width]
    const void  * basis;         // [rank][width] FP16, orthonormal rows
    const void  * screen_codes;  // [n_vocab][rank/2 or rank] bytes, see draft_head_pca_split_screen
    const void  * screen_scales; // [n_vocab][rank/32] FP16
    const void  * head;          // [n_vocab] contiguous ggml rows, 16-byte aligned
    void        * scratch;       // draft_head_pca_scratch_size bytes, 256-byte aligned

    int32_t * out_ids;    // [n_rows][top_k], best first, -1 when the row has fewer candidates
    float   * out_scores; // [n_rows][top_k], -INFINITY for id -1
};

struct draft_head_pca_scratch {
    float   * part;  // [n_rows][width/256][rank]
    int8_t  * low_q; // [n_rows][rank]
    float   * low_d; // [n_rows][rank/32]
    int     * low_s; // [n_rows][rank/32], sums of the codes
    float   * z;     // [n_rows][n_vocab padded to 128], stage 1 scores
    float   * gmax;  // [n_rows][n_vocab padded to 128, /64], best score of each group of 64 tokens
    int32_t * cand;  // [n_rows][DRAFT_HEAD_PCA_MAX_PICK], unordered
    int32_t * cnt;   // [n_rows]
    float   * exact; // [n_rows][DRAFT_HEAD_PCA_MAX_PICK], stage 2 scores of cand
};

bool   draft_head_pca_supported   (const draft_head_pca_args & args);
size_t draft_head_pca_scratch_size(const draft_head_pca_args & args);
size_t draft_head_pca_code_bytes  (draft_head_pca_screen_type type, int rank); // per vocabulary row

draft_head_pca_scratch draft_head_pca_scratch_view(const draft_head_pca_args & args);

// ggml Q4_0/Q8_0 rows [n_vocab][rank] -> the aligned code and scale planes read by stage 1b (same total size)
void draft_head_pca_split_screen(draft_head_pca_screen_type type, const void * rows, int64_t n_vocab, int rank, void * codes, void * scales);

void draft_head_pca_stage1_score(const draft_head_pca_args & args, cudaStream_t stream); // 1a + 1b
void draft_head_pca_stage1_pick (const draft_head_pca_args & args, cudaStream_t stream); // 1c
void draft_head_pca_stage2      (const draft_head_pca_args & args, cudaStream_t stream);

// all stages, returns false without launching anything when the shapes are not supported
bool draft_head_pca_launch(const draft_head_pca_args & args, cudaStream_t stream);

#endif
