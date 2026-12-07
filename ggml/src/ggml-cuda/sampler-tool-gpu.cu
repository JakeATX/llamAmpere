#include "sampler-tool-gpu.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>

// Warp-coalesced packed 32-bit grammar bitmask apply:
// Each warp (32 lanes) processes one 32-bit bitmask word = 32 consecutive FP32 logits (128 bytes).
// All-zero words skip global logit loads completely and emit a single coalesced 128-byte -INF store.
static __global__ void k_sampler_grammar_bitmask_f32(
        const float * __restrict__ src,
        const uint32_t * __restrict__ bitmask,
        float * __restrict__ dst,
        const int64_t n_vocab,
        const int64_t src_ne1,
        const int64_t src_s1,
        const int64_t dst_s1,
        const int64_t bm_s1) {
    const int64_t row      = blockIdx.y;
    const int64_t col      = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t word_idx = col >> 5;
    const uint32_t lane    = (uint32_t) (threadIdx.x & 31);

    const uint32_t * bm_row = bitmask + row * bm_s1;
    const int64_t n_words   = (n_vocab + 31) >> 5;
    if (word_idx >= n_words) {
        return;
    }

    uint32_t word = 0u;
    if (lane == 0u) {
        word = bm_row[word_idx];
    }
    word = __shfl_sync(0xFFFFFFFFu, word, 0);

    if (col >= n_vocab) {
        return;
    }

    float * dst_row = dst + row * dst_s1;
    if (word == 0u) {
        dst_row[col] = -INFINITY;
        return;
    }

    const float * src_row = src + (row % src_ne1) * src_s1;
    if (word == 0xFFFFFFFFu) {
        dst_row[col] = src_row[col];
        return;
    }

    dst_row[col] = ((word >> lane) & 1u) ? src_row[col] : -INFINITY;
}

// Multi-row exact sparse penalties apply:
// Applies exact IEEE-754 F32 repeat / frequency / presence penalties to each row r in [0, n_rows),
// incorporating draft additions and ring-buffer evictions from steps 1..r.
// Base token IDs and extra draft IDs are guaranteed unique, so each modified logit is touched once.
static constexpr int SAMPLER_PEN_SMEM_ROWS = 64;

static __global__ void k_sampler_penalties_rows_f32(
        float * __restrict__ dst,
        const int32_t * __restrict__ step_meta,
        const int32_t * __restrict__ base_table,
        const int64_t n_vocab,
        const int64_t n_rows,
        const int64_t dst_s1,
        const int32_t cap_base,
        const float repeat,
        const float freq,
        const float present) {
    const int64_t r = blockIdx.x;
    if (r >= n_rows) {
        return;
    }

    __shared__ int32_t s_n_base;
    __shared__ int32_t s_n_extra;
    __shared__ int32_t s_add[SAMPLER_PEN_SMEM_ROWS];
    __shared__ int32_t s_evict[SAMPLER_PEN_SMEM_ROWS];

    if (threadIdx.x == 0) {
        int32_t nb = step_meta[3];
        if (nb < 0) { nb = 0; }
        if (nb > cap_base) { nb = cap_base; }
        s_n_base = nb;

        int32_t ne = (n_rows > 1) ? step_meta[4 + 3] : 0;
        if (ne < 0) { ne = 0; }
        if (ne > (int32_t) n_rows) { ne = (int32_t) n_rows; }
        s_n_extra = ne;
    }

    const int32_t smem_lim = (int32_t) (r < SAMPLER_PEN_SMEM_ROWS ? r : (SAMPLER_PEN_SMEM_ROWS - 1));
    for (int32_t s = (int32_t) threadIdx.x + 1; s <= smem_lim; s += (int32_t) blockDim.x) {
        s_add[s]   = step_meta[s * 4 + 0];
        s_evict[s] = step_meta[s * 4 + 1];
    }
    __syncthreads();

    const int32_t n_base  = s_n_base;
    const int32_t n_extra = s_n_extra;
    const int32_t total   = n_base + n_extra;
    float * dst_row       = dst + r * dst_s1;

    for (int32_t i = (int32_t) threadIdx.x; i < total; i += (int32_t) blockDim.x) {
        int32_t tok;
        int32_t cnt;
        if (i < n_base) {
            tok = base_table[2 * i];
            cnt = base_table[2 * i + 1];
        } else {
            tok = step_meta[(i - n_base) * 4 + 2];
            cnt = 0;
        }

        for (int32_t s = 1; s <= smem_lim; ++s) {
            if (s_add[s]   == tok) { ++cnt; }
            if (s_evict[s] == tok) { --cnt; }
        }
        for (int64_t s = smem_lim + 1; s <= r; ++s) {
            if (step_meta[s * 4 + 0] == tok) { ++cnt; }
            if (step_meta[s * 4 + 1] == tok) { --cnt; }
        }

        if (cnt > 0 && tok >= 0 && (int64_t) tok < n_vocab) {
            float l = dst_row[tok];
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (l <= 0.0f) {
                l = __fmul_rn(l, repeat);
            } else {
                l = __fdiv_rn(l, repeat);
            }
            const float pen = __fadd_rn(__fmul_rn((float) cnt, freq), present);
            dst_row[tok] = __fsub_rn(l, pen);
#else
            if (l <= 0.0f) {
                l *= repeat;
            } else {
                l /= repeat;
            }
            dst_row[tok] = l - ((float) cnt * freq + present);
#endif
        }
    }
}

// Fallback row copy kernel when src/dst rows are non-contiguous across dim 1
static __global__ void k_sampler_copy_rows_f32(
        const float * __restrict__ src,
        float * __restrict__ dst,
        const int64_t n_vocab,
        const int64_t src_s1,
        const int64_t dst_s1) {
    const int64_t row = blockIdx.y;
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (col < n_vocab) {
        dst[row * dst_s1 + col] = src[row * src_s1 + col];
    }
}

static float sampler_tool_op_param_f32(const ggml_tensor * dst, int idx) {
    float v = 0.0f;
    std::memcpy(&v, dst->op_params + idx, sizeof(float));
    return v;
}

void ggml_cuda_op_sampler_tool(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t mode = dst->op_params[0];
    cudaStream_t stream = ctx.stream();

    if (mode == 1) {
        const ggml_tensor * logits  = dst->src[0];
        const ggml_tensor * bitmask = dst->src[1];

        GGML_ASSERT(dst->type == GGML_TYPE_F32 && logits->type == GGML_TYPE_F32);
        GGML_ASSERT(bitmask->type == GGML_TYPE_I32);
        GGML_ASSERT(dst->nb[0] == sizeof(float) && logits->nb[0] == sizeof(float) && bitmask->nb[0] == sizeof(int32_t));

        const int64_t n_vocab = logits->ne[0];
        const int64_t n_rows  = ggml_nrows(dst);
        if (n_vocab <= 0 || n_rows <= 0) {
            return;
        }

        constexpr int BLOCK = 256;
        const dim3 block_dims(BLOCK, 1, 1);
        const dim3 grid_dims((unsigned int) ((n_vocab + BLOCK - 1) / BLOCK), (unsigned int) n_rows, 1);

        k_sampler_grammar_bitmask_f32<<<grid_dims, block_dims, 0, stream>>>(
            (const float *)    logits->data,
            (const uint32_t *) bitmask->data,
            (float *)          dst->data,
            n_vocab,
            logits->ne[1],
            logits->nb[1]  / (int64_t) sizeof(float),
            dst->nb[1]     / (int64_t) sizeof(float),
            bitmask->nb[1] / (int64_t) sizeof(int32_t));
        return;
    }

    if (mode == 2) {
        const ggml_tensor * logits     = dst->src[0];
        const ggml_tensor * step_meta  = dst->src[1];
        const ggml_tensor * base_table = dst->src[3];

        GGML_ASSERT(dst->type == GGML_TYPE_F32 && logits->type == GGML_TYPE_F32);
        GGML_ASSERT(step_meta->type == GGML_TYPE_I32 && base_table->type == GGML_TYPE_I32);
        GGML_ASSERT(dst->nb[0] == sizeof(float) && logits->nb[0] == sizeof(float));

        const int64_t n_vocab  = logits->ne[0];
        const int64_t n_rows   = ggml_nrows(dst);
        const int32_t cap_base = (int32_t) base_table->ne[1];
        if (n_vocab <= 0 || n_rows <= 0) {
            return;
        }

        const float repeat  = sampler_tool_op_param_f32(dst, 1);
        const float freq    = sampler_tool_op_param_f32(dst, 2);
        const float present = sampler_tool_op_param_f32(dst, 3);

        const int64_t src_s1 = logits->nb[1] / (int64_t) sizeof(float);
        const int64_t dst_s1 = dst->nb[1]    / (int64_t) sizeof(float);

        if (dst->data != logits->data) {
            if (src_s1 == n_vocab && dst_s1 == n_vocab) {
                CUDA_CHECK(cudaMemcpyAsync(
                    dst->data, logits->data, (size_t) (n_rows * n_vocab) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream));
            } else {
                constexpr int CPY_BLOCK = 256;
                const dim3 cpy_grid((unsigned int) ((n_vocab + CPY_BLOCK - 1) / CPY_BLOCK), (unsigned int) n_rows, 1);
                k_sampler_copy_rows_f32<<<cpy_grid, CPY_BLOCK, 0, stream>>>(
                    (const float *) logits->data, (float *) dst->data, n_vocab, src_s1, dst_s1);
            }
        }

        constexpr int PEN_BLOCK = 256;
        k_sampler_penalties_rows_f32<<<(unsigned int) n_rows, PEN_BLOCK, 0, stream>>>(
            (float *)         dst->data,
            (const int32_t *) step_meta->data,
            (const int32_t *) base_table->data,
            n_vocab,
            n_rows,
            dst_s1,
            cap_base,
            repeat,
            freq,
            present);
        return;
    }

    GGML_ABORT("ggml_cuda_op_sampler_tool: unsupported op_params[0] mode %d", mode);
}
