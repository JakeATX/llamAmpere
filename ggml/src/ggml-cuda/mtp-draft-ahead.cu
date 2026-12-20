// GPU Tail Speculative Draft-Ahead preparation kernels (LLAMA_MTP_DRAFT_AHEAD=1, default OFF).
//
// Runs directly at the tail of target GPU verification on the draft stream (ordered after
// verify via CUDA event wait, zero host sync):
//   1. k_mtp_ahead_prep (1 CTA, 256 threads):
//      - Reads device verify_ids[0..n_draft] and draft_ids[0..n_draft-1].
//      - Computes exact accepted_count k in [0..n_draft], next_anchor_token = verify_ids[k],
//        draft_pos = base_pos + k + 1, kv_len = base_pos + k + 1.
//      - Writes private scratch metadata (d_meta), scratch tokens (d_tokens[0..n_draft+1]),
//        scratch hidden rows (d_h[0..n_draft+1] = [carry_h, verify_h[0..n_draft-1], verify_h[k]]),
//        and optionally gathers/dequantizes token embeddings (F32/F16/BF16/Q8_0) from GPU or
//        mapped pinned host memory into d_embd[0..n_draft+1].
//   2. k_mtp_ahead_fill_mask (multi-CTA vectorized uint4):
//      - Reads accepted_count directly from d_meta on device and fills F16 mask [n_kv, n_draft+2]
//        with causal rows [0..n_draft] and exact accepted-prefix + scratch_cell row [n_draft+1].

#include "mtp-draft-ahead.cuh"
#include "common.cuh"
#include "ggml-backend-impl.h"

#include <atomic>
#include <cstdint>

static std::atomic<int64_t> g_mtp_ahead_launches{0};

int64_t ggml_cuda_mtp_draft_ahead_launch_count() {
    return g_mtp_ahead_launches.load(std::memory_order_relaxed);
}

static __device__ __forceinline__ void mtp_ahead_copy_row_f32(
        float * __restrict__ dst, const float * __restrict__ src, int32_t n_embd) {
    if ((((uintptr_t) dst | (uintptr_t) src) & 15u) == 0u) {
        const int32_t n4 = n_embd >> 2;
        float4 * __restrict__ d4       = (float4 *) dst;
        const float4 * __restrict__ s4 = (const float4 *) src;
        for (int32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            d4[i] = s4[i];
        }
        for (int32_t i = (n4 << 2) + threadIdx.x; i < n_embd; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        for (int32_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

static __device__ __forceinline__ void mtp_ahead_gather_embd_row(
        float * __restrict__ dst,
        const uint8_t * __restrict__ src_base,
        int32_t tok_id,
        int32_t n_embd,
        int32_t tok_type,
        int64_t nb1) {
    const uint8_t * row_ptr = src_base + (int64_t) tok_id * nb1;
    if (tok_type == GGML_TYPE_F32) {
        mtp_ahead_copy_row_f32(dst, (const float *) row_ptr, n_embd);
    } else if (tok_type == GGML_TYPE_F16) {
        const half * src_h = (const half *) row_ptr;
        for (int32_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
            dst[i] = __half2float(src_h[i]);
        }
    } else if (tok_type == GGML_TYPE_BF16) {
        const uint16_t * src_b = (const uint16_t *) row_ptr;
        for (int32_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
            dst[i] = __uint_as_float(((uint32_t) src_b[i]) << 16);
        }
    } else if (tok_type == GGML_TYPE_Q8_0) {
        const block_q8_0 * blocks = (const block_q8_0 *) row_ptr;
        for (int32_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
            const int32_t b = i >> 5;
            const int32_t q = i & 31;
            const float d = __half2float(*(const half *) &blocks[b].d);
            dst[i] = d * (float) blocks[b].qs[q];
        }
    } else {
        for (int32_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
            dst[i] = 0.0f;
        }
    }
}

static __global__ void k_mtp_ahead_prep(
        const ggml_mtp_ahead_params params,
        const int32_t * __restrict__ d_verify_ids,
        const float * __restrict__ d_verify_h,
        const float * __restrict__ d_carry_h,
        const uint8_t * __restrict__ d_tok_embd,
        int32_t * __restrict__ dst_tokens,
        float * __restrict__ dst_embd,
        float * __restrict__ dst_h,
        ggml_mtp_ahead_meta * __restrict__ d_meta) {
    __shared__ int32_t s_acc;
    __shared__ int32_t s_toks[GGML_MTP_AHEAD_MAX_ROWS];

    const int32_t n_draft = params.n_draft;
    const int32_t n_rows  = n_draft + 2;

    if (threadIdx.x == 0) {
        int32_t acc    = 0;
        int32_t anchor = 0;
        const bool ok = ggml_mtp_ahead_compute_accept(
                d_verify_ids, params.draft_ids, n_draft, params.n_vocab, acc, anchor);

        s_acc = acc;

        d_meta->valid             = ok ? 1 : 0;
        d_meta->accepted_count    = acc;
        d_meta->next_anchor_token = anchor;
        d_meta->draft_pos         = params.base_pos + acc + 1;
        d_meta->kv_len            = params.base_pos + acc + 1;
        d_meta->base_pos          = params.base_pos;
        d_meta->n_draft           = n_draft;
        d_meta->scratch_cell      = params.scratch_cell;
        for (int32_t j = 0; j <= GGML_MTP_AHEAD_MAX_DRAFT; ++j) {
            d_meta->verify_ids[j] = (j <= n_draft) ? d_verify_ids[j] : 0;
        }
        for (int32_t j = 0; j < 7; ++j) {
            d_meta->reserved[j] = 0;
        }

        const int32_t t0 = (params.tok_0 >= 0 && params.tok_0 < params.n_vocab) ? params.tok_0 : 0;
        s_toks[0] = t0;
        for (int32_t j = 0; j < n_draft; ++j) {
            const int32_t dj = params.draft_ids[j];
            s_toks[j + 1] = (dj >= 0 && dj < params.n_vocab) ? dj : 0;
        }
        s_toks[n_draft + 1] = anchor;

        if (dst_tokens != nullptr) {
            for (int32_t r = 0; r < n_rows; ++r) {
                dst_tokens[r] = s_toks[r];
            }
        }
    }
    __syncthreads();

    const int32_t acc    = s_acc;
    const int32_t n_embd = params.n_embd;

    // Populate hidden states for all (n_draft + 2) rows in private scratch:
    //   row 0           <- previous round's committed carry h
    //   rows 1..n_draft <- verify_h[0..n_draft-1]
    //   row n_draft + 1 <- verify_h[accepted_count]
    mtp_ahead_copy_row_f32(dst_h, d_carry_h, n_embd);
    for (int32_t r = 1; r <= n_draft; ++r) {
        mtp_ahead_copy_row_f32(
                dst_h + (int64_t) r * n_embd,
                d_verify_h + (int64_t) (r - 1) * n_embd,
                n_embd);
    }
    mtp_ahead_copy_row_f32(
            dst_h + (int64_t) (n_draft + 1) * n_embd,
            d_verify_h + (int64_t) acc * n_embd,
            n_embd);

    // Optional GPU / mapped-host embedding gather directly into dst_embd.
    if (params.has_embd_gather != 0 && dst_embd != nullptr && d_tok_embd != nullptr) {
        for (int32_t r = 0; r < n_rows; ++r) {
            mtp_ahead_gather_embd_row(
                    dst_embd + (int64_t) r * n_embd,
                    d_tok_embd,
                    s_toks[r],
                    n_embd,
                    params.tok_embd_type,
                    params.tok_embd_nb1);
        }
    }
}

static __device__ __forceinline__ uint32_t mtp_ahead_pack_half2(
        int32_t row, int32_t col, int32_t base_pos, int32_t n_draft, int32_t acc, int32_t scratch_cell) {
    const uint32_t lo = ggml_mtp_ahead_mask_visible(row, col + 0, base_pos, n_draft, acc, scratch_cell)
            ? GGML_MTP_AHEAD_F16_KEEP : GGML_MTP_AHEAD_F16_DROP;
    const uint32_t hi = ggml_mtp_ahead_mask_visible(row, col + 1, base_pos, n_draft, acc, scratch_cell)
            ? GGML_MTP_AHEAD_F16_KEEP : GGML_MTP_AHEAD_F16_DROP;
    return lo | (hi << 16);
}

static __global__ void k_mtp_ahead_fill_mask(
        half * __restrict__ dst,
        const ggml_mtp_ahead_meta * __restrict__ d_meta,
        int32_t n_kv,
        int32_t base_pos,
        int32_t n_draft,
        int32_t scratch_cell) {
    const int32_t row    = (int32_t) blockIdx.y;
    const int32_t n_rows = n_draft + 2;
    if (row >= n_rows) {
        return;
    }

    const int32_t acc = d_meta->accepted_count;
    half * __restrict__ r_dst = dst + (int64_t) row * n_kv;
    const __half_raw keep_raw = { (unsigned short) GGML_MTP_AHEAD_F16_KEEP };
    const __half_raw drop_raw = { (unsigned short) GGML_MTP_AHEAD_F16_DROP };
    const half keep = half(keep_raw);
    const half drop = half(drop_raw);

    const int32_t tid    = (int32_t) (blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t stride = (int32_t) (gridDim.x * blockDim.x);

    // Prefix end (exclusive) of the contiguous visible prefix [0, prefix_end).
    const int32_t prefix_end = (row <= n_draft)
            ? (base_pos + row + 1)
            : (base_pos + acc + 1);
    const bool has_scratch_dot = (row == n_draft + 1);

    if ((((uintptr_t) r_dst) & 15u) == 0u) {
        const int32_t n_vec = n_kv >> 3;
        const uint4 v_keep = make_uint4(0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u);
        const uint4 v_drop = make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
        uint4 * __restrict__ rv = (uint4 *) r_dst;

        for (int32_t idx = tid; idx < n_vec; idx += stride) {
            const int32_t j0 = idx << 3;
            const int32_t j1 = j0 + 8;
            if (j1 <= prefix_end) {
                rv[idx] = v_keep;
            } else if (j0 >= prefix_end && (!has_scratch_dot || scratch_cell < j0 || scratch_cell >= j1)) {
                rv[idx] = v_drop;
            } else {
                rv[idx] = make_uint4(
                        mtp_ahead_pack_half2(row, j0 + 0, base_pos, n_draft, acc, scratch_cell),
                        mtp_ahead_pack_half2(row, j0 + 2, base_pos, n_draft, acc, scratch_cell),
                        mtp_ahead_pack_half2(row, j0 + 4, base_pos, n_draft, acc, scratch_cell),
                        mtp_ahead_pack_half2(row, j0 + 6, base_pos, n_draft, acc, scratch_cell));
            }
        }
        if (blockIdx.x == 0) {
            for (int32_t j = (n_vec << 3) + (int32_t) threadIdx.x; j < n_kv; j += (int32_t) blockDim.x) {
                r_dst[j] = ggml_mtp_ahead_mask_visible(row, j, base_pos, n_draft, acc, scratch_cell) ? keep : drop;
            }
        }
    } else {
        for (int32_t j = tid; j < n_kv; j += stride) {
            r_dst[j] = ggml_mtp_ahead_mask_visible(row, j, base_pos, n_draft, acc, scratch_cell) ? keep : drop;
        }
    }
}

bool ggml_backend_cuda_mtp_draft_ahead_prep(
        ggml_backend_t                backend_dft,
        const ggml_mtp_ahead_params * params,
        const int32_t *               d_verify_ids,
        const float *                 d_verify_h,
        const float *                 d_carry_h,
        const void *                  tok_embd_ptr,
        bool                          tok_embd_is_host,
        ggml_tensor *                 t_dst_tokens,
        ggml_tensor *                 t_dst_embd,
        ggml_tensor *                 t_dst_h,
        ggml_tensor *                 t_dst_mask,
        ggml_mtp_ahead_meta *         d_meta,
        ggml_mtp_ahead_meta *         h_meta_pinned) {
    if (!backend_dft || !ggml_backend_is_cuda(backend_dft) || !params ||
            !d_verify_ids || !d_verify_h || !d_carry_h ||
            !t_dst_h || !t_dst_h->data || t_dst_h->type != GGML_TYPE_F32 ||
            !t_dst_mask || !t_dst_mask->data || t_dst_mask->type != GGML_TYPE_F16 ||
            !d_meta || !h_meta_pinned) {
        return false;
    }
    if (params->n_draft < 1 || params->n_draft > GGML_MTP_AHEAD_MAX_DRAFT ||
            params->n_kv <= 0 || params->n_embd <= 0 || params->n_vocab <= 0 ||
            params->base_pos < 0 || params->scratch_cell < params->base_pos + params->n_draft + 1 ||
            params->scratch_cell >= params->n_kv) {
        return false;
    }
    const int32_t n_rows = params->n_draft + 2;
    if (t_dst_h->ne[0] != params->n_embd || t_dst_h->ne[1] < n_rows || !ggml_is_contiguous(t_dst_h) ||
            t_dst_mask->ne[0] != params->n_kv || t_dst_mask->ne[1] < n_rows || !ggml_is_contiguous(t_dst_mask)) {
        return false;
    }

    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend_dft->context);
    ggml_cuda_set_device(ctx->device);
    cudaStream_t stream = ctx->stream();

    const uint8_t * d_tok_embd = nullptr;
    if (params->has_embd_gather != 0) {
        if (!tok_embd_ptr || !t_dst_embd || !t_dst_embd->data || t_dst_embd->type != GGML_TYPE_F32 ||
                t_dst_embd->ne[0] != params->n_embd || t_dst_embd->ne[1] < n_rows || !ggml_is_contiguous(t_dst_embd)) {
            return false;
        }
        if (params->tok_embd_type != GGML_TYPE_F32 && params->tok_embd_type != GGML_TYPE_F16 &&
                params->tok_embd_type != GGML_TYPE_BF16 && params->tok_embd_type != GGML_TYPE_Q8_0) {
            return false;
        }
        if (tok_embd_is_host) {
            void * mapped = nullptr;
            if (cudaHostGetDevicePointer(&mapped, const_cast<void *>(tok_embd_ptr), 0) != cudaSuccess || !mapped) {
                (void) cudaGetLastError();
                return false;
            }
            d_tok_embd = (const uint8_t *) mapped;
        } else {
            d_tok_embd = (const uint8_t *) tok_embd_ptr;
        }
    } else {
        if (!t_dst_tokens || !t_dst_tokens->data || t_dst_tokens->type != GGML_TYPE_I32 ||
                t_dst_tokens->ne[0] < n_rows || !ggml_is_contiguous(t_dst_tokens)) {
            return false;
        }
    }

    int32_t * dst_tokens = (t_dst_tokens && t_dst_tokens->data) ? (int32_t *) t_dst_tokens->data : nullptr;
    float *   dst_embd   = (t_dst_embd   && t_dst_embd->data)   ? (float *)   t_dst_embd->data   : nullptr;

    k_mtp_ahead_prep<<<1, 256, 0, stream>>>(
            *params,
            d_verify_ids,
            d_verify_h,
            d_carry_h,
            d_tok_embd,
            dst_tokens,
            dst_embd,
            (float *) t_dst_h->data,
            d_meta);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    const int32_t n_vec    = (params->n_kv + 7) >> 3;
    const int32_t blocks_x = std::max(1, std::min(32, (n_vec + 255) / 256));
    const dim3    grid((unsigned int) blocks_x, (unsigned int) n_rows, 1u);
    k_mtp_ahead_fill_mask<<<grid, 256, 0, stream>>>(
            (half *) t_dst_mask->data,
            d_meta,
            params->n_kv,
            params->base_pos,
            params->n_draft,
            params->scratch_cell);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    if (cudaMemcpyAsync(h_meta_pinned, d_meta, sizeof(ggml_mtp_ahead_meta), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }

    g_mtp_ahead_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}
