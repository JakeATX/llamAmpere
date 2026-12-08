// Fused QSA k-pool update (GGML_OP_QSA_POOL_UPDATE):
// Replaces per-layer GET_ROWS + slice views + add loop + scale + RMSNorm + weight mul + RoPE + VIEW + SET_ROWS
// with a single cooperative block-per-pool kernel and an early < 0 dst_row exit (zero PCIe reads when n_new == 0).

#include "qsa-pool-update.cuh"

#include <cstring>

struct qsa_rope_corr_dims {
    float v[2];
};

struct qsa_mrope_sections {
    int v[4];
};

static __device__ __forceinline__ float qsa_rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

static __device__ __forceinline__ void qsa_rope_yarn(
        const float theta_extrap,
        const float freq_scale,
        const qsa_rope_corr_dims corr_dims,
        const int64_t i0,
        const float ext_factor,
        float mscale,
        float & cos_theta,
        float & sin_theta) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float ramp_mix = qsa_rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
}

// Orthonormal 128-point Sylvester Walsh-Hadamard transform across 32 lanes (4 floats/lane).
static __device__ __forceinline__ void qsa_wht128_warp(float4 & v, const int lane) {
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float a2 = v.z + v.w;
    const float a3 = v.z - v.w;
    v.x = a0 + a2;
    v.y = a1 + a3;
    v.z = a0 - a2;
    v.w = a1 - a3;
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        const bool  hi = (lane & off) != 0;
        const float ox = __shfl_xor_sync(0xffffffffu, v.x, off);
        const float oy = __shfl_xor_sync(0xffffffffu, v.y, off);
        const float oz = __shfl_xor_sync(0xffffffffu, v.z, off);
        const float ow = __shfl_xor_sync(0xffffffffu, v.w, off);
        v.x = hi ? (ox - v.x) : (v.x + ox);
        v.y = hi ? (oy - v.y) : (v.y + oy);
        v.z = hi ? (oz - v.z) : (v.z + oz);
        v.w = hi ? (ow - v.w) : (v.w + ow);
    }
    constexpr float inv_sqrt128 = 0.08838834764831844f;
    v.x *= inv_sqrt128;
    v.y *= inv_sqrt128;
    v.z *= inv_sqrt128;
    v.w *= inv_sqrt128;
}

template <ggml_type RAW_TYPE, ggml_type POOL_TYPE, bool HAS_FF, bool WHT_ROT = false>
static __global__ void __launch_bounds__(256) k_qsa_pool_update(
        const char * __restrict__    raw,
        const size_t                 nb_raw1,
        const float * __restrict__   norm_w,
        const int32_t * __restrict__ src_idxs,
        const size_t                 nb_sidx1,
        const int64_t * __restrict__ dst_rows,
        const int32_t * __restrict__ pos,
        const float * __restrict__   freq_factors,
        char * __restrict__          pooled,
        const size_t                 nb_pool1,
        const int                    idx_dim,
        const int                    kpool,
        const int                    n_new_g,
        const int64_t                n_raw_rows,
        const int64_t                n_pool_rows,
        const float                  eps_norm,
        const int                    n_dims,
        const int                    n_offs,
        const int                    mode,
        const float                  freq_scale,
        const float                  ext_factor,
        const float                  attn_factor,
        const qsa_rope_corr_dims     corr_dims,
        const float                  theta_scale,
        const qsa_mrope_sections     sections) {
    const int p    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int n_t  = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (p >= n_new_g) {
        return;
    }
    const int64_t dst_row = dst_rows[p];
    if (dst_row < 0 || dst_row >= n_pool_rows) {
        return;
    }

    extern __shared__ float s_x[];
    __shared__ float s_warp[8];
    __shared__ float s_inv_rms;

    const int32_t * pool_members = (const int32_t *) ((const char *) src_idxs + (size_t) p * nb_sidx1);
    const float inv_k = 1.0f / (float) kpool;

    float ss = 0.0f;
    for (int d = tid; d < idx_dim; d += n_t) {
        float acc = 0.0f;
        for (int m = 0; m < kpool; ++m) {
            const int64_t r = (int64_t) pool_members[m];
            float v = 0.0f;
            if (r >= 0 && r < n_raw_rows) {
                const char * rptr = raw + (size_t) r * nb_raw1;
                if constexpr (RAW_TYPE == GGML_TYPE_F16) {
                    v = __half2float(((const half *) rptr)[d]);
                } else {
                    const block_q8_0 * bx = (const block_q8_0 *) rptr;
                    v = __half2float(bx[d >> 5].d) * (float) bx[d >> 5].qs[d & 31];
                }
            }
            acc += v;
        }
        const float mean_v = acc * inv_k;
        s_x[d] = mean_v;
        ss += mean_v * mean_v;
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, o);
    }
    if (lane == 0) {
        s_warp[warp] = ss;
    }
    __syncthreads();

    if (warp == 0) {
        const int n_warps = n_t >> 5;
        float bsum = (lane < n_warps) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            bsum += __shfl_xor_sync(0xffffffffu, bsum, o);
        }
        if (lane == 0) {
            s_inv_rms = rsqrtf(bsum / (float) idx_dim + eps_norm);
        }
    }
    __syncthreads();

    const float scale = s_inv_rms;
    for (int d = tid; d < idx_dim; d += n_t) {
        const float w = norm_w != nullptr ? norm_w[d] : 1.0f;
        s_x[d] = (s_x[d] * scale) * w;
    }
    __syncthreads();

    if (n_dims > 0) {
        const bool is_neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
        const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
        const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
        const bool half_pair = is_neox || is_mrope;
        const int sect_dims  = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
        const int sec_w      = sections.v[1] + sections.v[0];

        for (int iw = 2 * tid; iw < n_dims; iw += 2 * n_t) {
            float theta_base;
            const float freq_p = powf(theta_scale, iw / 2.0f);
            if (is_mrope) {
                const int sector = (iw / 2) % sect_dims;
                if (is_imrope) {
                    if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
                        theta_base = pos[p + n_new_g * 1] * freq_p;
                    } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
                        theta_base = pos[p + n_new_g * 2] * freq_p;
                    } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
                        theta_base = pos[p] * freq_p;
                    } else {
                        theta_base = pos[p + n_new_g * 3] * freq_p;
                    }
                } else {
                    if (sector < sections.v[0]) {
                        theta_base = pos[p] * freq_p;
                    } else if (sector < sec_w) {
                        theta_base = pos[p + n_new_g * 1] * freq_p;
                    } else if (sector < sec_w + sections.v[2]) {
                        theta_base = pos[p + n_new_g * 2] * freq_p;
                    } else {
                        theta_base = pos[p + n_new_g * 3] * freq_p;
                    }
                }
            } else {
                theta_base = pos[p] * freq_p;
            }
            const float ff = HAS_FF ? freq_factors[iw / 2] : 1.0f;
            float cos_t, sin_t;
            qsa_rope_yarn(theta_base / ff, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_t, sin_t);

            const int i0 = half_pair ? (n_offs + iw / 2) : (n_offs + iw);
            const int i1 = half_pair ? (n_offs + iw / 2 + n_dims / 2) : (n_offs + iw + 1);
            const float x0 = s_x[i0];
            const float x1 = s_x[i1];
            s_x[i0] = x0 * cos_t - x1 * sin_t;
            s_x[i1] = x0 * sin_t + x1 * cos_t;
        }
        __syncthreads();
    }

    if constexpr (WHT_ROT && POOL_TYPE == GGML_TYPE_Q8_0) {
        if (idx_dim == 128) {
            if (warp == 0) {
                float4 v = ((const float4 *) s_x)[lane];
                qsa_wht128_warp(v, lane);
                ((float4 *) s_x)[lane] = v;
            }
            __syncthreads();
        }
    }

    char * dst_ptr = pooled + (size_t) dst_row * nb_pool1;
    if constexpr (POOL_TYPE == GGML_TYPE_F16) {
        half * out = (half *) dst_ptr;
        for (int d = tid; d < idx_dim; d += n_t) {
            out[d] = __float2half(s_x[d]);
        }
    } else {
        block_q8_0 * out = (block_q8_0 *) dst_ptr;
        const int n_blks  = idx_dim >> 5;
        const int n_warps = n_t >> 5;
        for (int ib = warp; ib < n_blks; ib += n_warps) {
            const float val = s_x[(ib << 5) + lane];
            float amax = fabsf(val);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            }
            const float d  = amax / 127.0f;
            const float id = d ? 1.0f / d : 0.0f;
            if (lane == 0) {
                out[ib].d = __float2half(d);
            }
            out[ib].qs[lane] = (int8_t) roundf(val * id);
        }
    }
}

bool ggml_cuda_qsa_pool_update_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_QSA_POOL_UPDATE) {
        return false;
    }
    const ggml_tensor * raw      = op->src[0];
    const ggml_tensor * norm_w   = op->src[1];
    const ggml_tensor * src_idxs = op->src[2];
    const ggml_tensor * dst_rows = op->src[3];
    const ggml_tensor * pos      = op->src[4];
    const ggml_tensor * pooled   = op->src[5];
    const ggml_tensor * ff       = op->src[6];
    if (!raw || !src_idxs || !dst_rows || !pos || !pooled) {
        return false;
    }
    const int mode = ggml_get_op_params_i32(op, 2);
    if (mode == GGML_ROPE_TYPE_VISION) {
        return false;
    }
    if ((raw->type != GGML_TYPE_F16 && raw->type != GGML_TYPE_Q8_0) ||
        (pooled->type != GGML_TYPE_F16 && pooled->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    if (norm_w != nullptr && norm_w->type != GGML_TYPE_F32) {
        return false;
    }
    if (ff != nullptr && ff->type != GGML_TYPE_F32) {
        return false;
    }
    if (src_idxs->type != GGML_TYPE_I32 || dst_rows->type != GGML_TYPE_I64 || pos->type != GGML_TYPE_I32) {
        return false;
    }
    const int64_t idx_dim = raw->ne[0];
    if (idx_dim <= 0 || idx_dim > 4096 || (idx_dim % 2) != 0 || raw->ne[0] != pooled->ne[0]) {
        return false;
    }
    if (raw->ne[2] != 1 || raw->ne[3] != 1 || pooled->ne[2] != 1 || pooled->ne[3] != 1 ||
        src_idxs->ne[2] != 1 || src_idxs->ne[3] != 1 || dst_rows->ne[0] != src_idxs->ne[1] ||
        !ggml_is_contiguous_rows(raw) || !ggml_is_contiguous_rows(pooled) ||
        !ggml_is_contiguous_rows(src_idxs) || !ggml_is_contiguous(dst_rows) || !ggml_is_contiguous(pos)) {
        return false;
    }
    if (pooled->type == GGML_TYPE_Q8_0 && (idx_dim % QK8_0) != 0) {
        return false;
    }
    const bool wht_rot = (ggml_get_op_params_i32(op, 3) & 2) != 0;
    if (wht_rot && (pooled->type != GGML_TYPE_Q8_0 || idx_dim != 128)) {
        return false;
    }
    if (raw->type == GGML_TYPE_Q8_0 && (idx_dim % QK8_0) != 0) {
        return false;
    }
    const int n_dims = ggml_get_op_params_i32(op, 1);
    const int n_offs = ggml_get_op_params_i32(op, 15);
    if (n_dims < 0 || (n_dims % 2) != 0 || n_offs < 0 || (n_offs % 2) != 0 || n_offs + n_dims > idx_dim) {
        return false;
    }
    if (n_dims > 0 && (mode & GGML_ROPE_TYPE_MROPE) != 0) {
        const int sect = ggml_get_op_params_i32(op, 11) + ggml_get_op_params_i32(op, 12) +
                           ggml_get_op_params_i32(op, 13) + ggml_get_op_params_i32(op, 14);
        if (sect <= 0) {
            return false;
        }
    }
    return true;
}

template <ggml_type RAW_TYPE, ggml_type POOL_TYPE>
static void launch_qsa_pool_update(
        const ggml_tensor * raw,
        const ggml_tensor * norm_w,
        const ggml_tensor * src_idxs,
        const ggml_tensor * dst_rows,
        const ggml_tensor * pos,
        const ggml_tensor * freq_factors,
        ggml_tensor *       pooled,
        const float         eps_norm,
        const int           n_dims,
        const int           n_offs,
        const int           mode,
        const float         freq_scale,
        const float         ext_factor,
        const float         attn_factor,
        const qsa_rope_corr_dims & corr_dims,
        const float         theta_scale,
        const qsa_mrope_sections & sections,
        const bool          wht_rot,
        cudaStream_t        stream) {
    const int idx_dim = (int) raw->ne[0];
    const int kpool   = (int) src_idxs->ne[0];
    const int n_new_g = (int) dst_rows->ne[0];
    if (n_new_g <= 0) {
        return;
    }
    const int n_t = std::min(256, std::max(32, ((idx_dim + 31) / 32) * 32));
    const size_t smem_bytes = (size_t) idx_dim * sizeof(float);

    const char *    raw_d   = (const char *)    raw->data;
    const float *   nw_d    = norm_w ? (const float *) norm_w->data : nullptr;
    const int32_t * sidx_d  = (const int32_t *) src_idxs->data;
    const int64_t * drow_d  = (const int64_t *) dst_rows->data;
    const int32_t * pos_d   = (const int32_t *) pos->data;
    const float *   ff_d    = freq_factors ? (const float *) freq_factors->data : nullptr;
    char *          pool_d  = (char *)          pooled->data;

    if (wht_rot && POOL_TYPE == GGML_TYPE_Q8_0) {
        if (ff_d != nullptr) {
            k_qsa_pool_update<RAW_TYPE, POOL_TYPE, true, true><<<n_new_g, n_t, smem_bytes, stream>>>(
                raw_d, raw->nb[1], nw_d, sidx_d, src_idxs->nb[1], drow_d, pos_d, ff_d, pool_d, pooled->nb[1],
                idx_dim, kpool, n_new_g, raw->ne[1], pooled->ne[1], eps_norm, n_dims, n_offs, mode,
                freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        } else {
            k_qsa_pool_update<RAW_TYPE, POOL_TYPE, false, true><<<n_new_g, n_t, smem_bytes, stream>>>(
                raw_d, raw->nb[1], nw_d, sidx_d, src_idxs->nb[1], drow_d, pos_d, nullptr, pool_d, pooled->nb[1],
                idx_dim, kpool, n_new_g, raw->ne[1], pooled->ne[1], eps_norm, n_dims, n_offs, mode,
                freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        }
    } else if (ff_d != nullptr) {
        k_qsa_pool_update<RAW_TYPE, POOL_TYPE, true, false><<<n_new_g, n_t, smem_bytes, stream>>>(
            raw_d, raw->nb[1], nw_d, sidx_d, src_idxs->nb[1], drow_d, pos_d, ff_d, pool_d, pooled->nb[1],
            idx_dim, kpool, n_new_g, raw->ne[1], pooled->ne[1], eps_norm, n_dims, n_offs, mode,
            freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
    } else {
        k_qsa_pool_update<RAW_TYPE, POOL_TYPE, false, false><<<n_new_g, n_t, smem_bytes, stream>>>(
            raw_d, raw->nb[1], nw_d, sidx_d, src_idxs->nb[1], drow_d, pos_d, nullptr, pool_d, pooled->nb[1],
            idx_dim, kpool, n_new_g, raw->ne[1], pooled->ne[1], eps_norm, n_dims, n_offs, mode,
            freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_qsa_pool_update(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_qsa_pool_update_supported(dst));

    const ggml_tensor * raw          = dst->src[0];
    const ggml_tensor * norm_w       = dst->src[1];
    const ggml_tensor * src_idxs     = dst->src[2];
    const ggml_tensor * dst_rows     = dst->src[3];
    const ggml_tensor * pos          = dst->src[4];
    ggml_tensor *       pooled       = dst->src[5];
    const ggml_tensor * freq_factors = dst->src[6];

    const int32_t * p = dst->op_params;
    float eps_norm, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    qsa_mrope_sections sections;
    memcpy(&eps_norm,    p +  0, sizeof(float));
    const int n_dims     = p[1];
    const int mode       = p[2];
    const bool truncate  = (p[3] & 1) == 0;
    const bool wht_rot   = (p[3] & 2) != 0;
    const int n_ctx_orig = p[4];
    memcpy(&freq_base,   p +  5, sizeof(float));
    memcpy(&freq_scale,  p +  6, sizeof(float));
    memcpy(&ext_factor,  p +  7, sizeof(float));
    memcpy(&attn_factor, p +  8, sizeof(float));
    memcpy(&beta_fast,   p +  9, sizeof(float));
    memcpy(&beta_slow,   p + 10, sizeof(float));
    memcpy(&sections.v,  p + 11, sizeof(int) * 4);
    const int n_offs     = p[15];

    const float theta_scale = n_dims > 0 ? powf(freq_base, -2.0f / (float) n_dims) : 1.0f;
    qsa_rope_corr_dims corr_dims = {};
    if (n_dims > 0) {
        ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, truncate, corr_dims.v);
    }

    cudaStream_t stream = ctx.stream();
    if (raw->type == GGML_TYPE_F16 && pooled->type == GGML_TYPE_F16) {
        launch_qsa_pool_update<GGML_TYPE_F16, GGML_TYPE_F16>(
            raw, norm_w, src_idxs, dst_rows, pos, freq_factors, pooled,
            eps_norm, n_dims, n_offs, mode, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, false, stream);
    } else if (raw->type == GGML_TYPE_F16 && pooled->type == GGML_TYPE_Q8_0) {
        launch_qsa_pool_update<GGML_TYPE_F16, GGML_TYPE_Q8_0>(
            raw, norm_w, src_idxs, dst_rows, pos, freq_factors, pooled,
            eps_norm, n_dims, n_offs, mode, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, wht_rot, stream);
    } else if (raw->type == GGML_TYPE_Q8_0 && pooled->type == GGML_TYPE_F16) {
        launch_qsa_pool_update<GGML_TYPE_Q8_0, GGML_TYPE_F16>(
            raw, norm_w, src_idxs, dst_rows, pos, freq_factors, pooled,
            eps_norm, n_dims, n_offs, mode, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, false, stream);
    } else if (raw->type == GGML_TYPE_Q8_0 && pooled->type == GGML_TYPE_Q8_0) {
        launch_qsa_pool_update<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(
            raw, norm_w, src_idxs, dst_rows, pos, freq_factors, pooled,
            eps_norm, n_dims, n_offs, mode, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections, wht_rot, stream);
    } else {
        GGML_ABORT("unsupported QSA_POOL_UPDATE types");
    }
}
