#pragma once

struct ggml_cuda_mm_id_tile_spec {
    int32_t expert;
    int32_t col_low;
    int32_t col_high;

    int32_t padding;
};
static_assert(sizeof(ggml_cuda_mm_id_tile_spec) == 16, "bad ggml_cuda_mm_id_tile_spec size");

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream,
        struct ggml_cuda_pool * pool = nullptr); // pool enables the opt-in GGML_CUDA_MMID_PAR helper

// [EP2C] MUL_MAT_ID skipped routes: zero the dst row (ne0 floats at dst + it*s2 + iex*s1) of every token slot whose
// id is < 0 ("computed on the other card"). ids[it*si1 + iex]. Writes nothing when all ids are >= 0.
void ggml_cuda_mm_ids_zero_skipped(
        const int32_t * ids, int si1, int n_tokens, int n_expert_used,
        float * dst, int64_t ne0, int64_t s1, int64_t s2, cudaStream_t stream);
