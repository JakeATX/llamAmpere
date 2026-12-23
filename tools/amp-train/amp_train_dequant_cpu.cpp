#include "amp_train_internal.h"

#include "ggml-ai4-decode.h"
#include "ggml-ai4.h"
#include "ggml-ai8h.h"
#include "ggml-aif175.h"
#include "ggml-aif25.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-ait.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

void aif25_dequantize_slab_rotated_impl(const uint8_t * src, float * dst, int64_t K, int chunks_per_scale) {
    for (int64_t u = 0; u < K / 128; ++u) {
        const uint8_t * block = src + (u / chunks_per_scale) * (32 + chunks_per_scale * 640);
        const uint8_t * tiles = block + 32 + (u % chunks_per_scale) * 640;
        float scales[16];
        for (int r = 0; r < 16; ++r) {
            const uint16_t h = (uint16_t) block[2 * r] | ((uint16_t) block[2 * r + 1] << 8);
            scales[r] = ai4_fp16_to_fp32(h);
        }
        for (int tile = 0; tile < 16; ++tile) {
            const uint8_t * packed = tiles + tile * 40;
            uint32_t words[10];
            for (int w = 0; w < 10; ++w) {
                const uint8_t * a = packed + 4 * w;
                words[w] = (uint32_t) a[0] | ((uint32_t) a[1] << 8) | ((uint32_t) a[2] << 16) | ((uint32_t) a[3] << 24);
            }
            for (int r = 0; r < 16; ++r) {
                float * row = dst + (int64_t) r * K + u * 128 + 8 * tile;
                const uint32_t states = aif25_state_quad(words, r);
                for (int p = 0; p < 4; ++p) {
                    const uint32_t state = (states >> (15 - 5 * p)) & 0xFFFFu;
                    row[2 * p]     = scales[r] * (float) aik_level_c(state, AIF25_MUL);
                    row[2 * p + 1] = scales[r] * (float) aik_level_c(state, (uint32_t) ((uint64_t) AIF25_MUL * AIF25_MUL));
                }
            }
        }
    }
}

void aif175_dequantize_slab_rotated_impl(const uint8_t * src, float * dst, int64_t K) {
    for (int64_t b = 0; b < K / 512; ++b) {
        const uint8_t * block = src + b * AIF175_BLOCK_BYTES;
        float scales[16];
        int rows[16], begins[16], n_rows = 0;
        for (int r = 0; r < 16; ++r) {
            const uint16_t h = (uint16_t) block[2 * r] | ((uint16_t) block[2 * r + 1] << 8);
            scales[r] = ai4_fp16_to_fp32(h);
            if (scales[r] == 0.0f) {
                float * row = dst + (int64_t) r * K + b * 512;
                for (int k = 0; k < 512; ++k) {
                    row[k] = 0.0f;
                }
            } else {
                begins[n_rows] = (14 * (r + 1) + 224 - 27) % 224;
                rows[n_rows++] = r;
            }
        }
        if (n_rows == 0) {
            continue;
        }
        for (int tile = 0; tile < 64; ++tile) {
            const uint8_t * packed = block + 32 + tile * AIF175_TILE_BYTES;
            uint32_t words[7];
            for (int w = 0; w < 7; ++w) {
                const uint8_t * a = packed + 4 * w;
                words[w] = (uint32_t) a[0] | ((uint32_t) a[1] << 8) | ((uint32_t) a[2] << 16) | ((uint32_t) a[3] << 24);
            }
            for (int i = 0; i < n_rows; ++i) {
                const int r = rows[i];
                float * row = dst + (int64_t) r * K + b * 512 + 8 * tile;
                const uint32_t states = aif175_state_window(words, begins[i]);
                for (int p = 0; p < 4; ++p) {
                    const int shift = 11 - 7 * (p / 2) - 4 * (p % 2);
                    const uint32_t state = (states >> shift) & 0xFFFFu;
                    row[2 * p]     = scales[r] * (float) aif175_level_state(state, AIF175_MUL);
                    row[2 * p + 1] = scales[r] * (float) aif175_level_state(state, (uint32_t) ((uint64_t) AIF175_MUL * AIF175_MUL));
                }
            }
        }
    }
}

void rotate_row_f32(const float * src, float * dst, int64_t K, int rb) {
    if (dst != src) {
        std::memcpy(dst, src, (size_t) K * sizeof(float));
    }
    const float s = ai4_rot_norm(rb);
    for (int64_t b = 0; b < K; b += rb) {
        float * x = dst + b;
        for (int i = 0; i < rb; ++i) {
            if (ai4_sign_neg(i)) {
                x[i] = -x[i];
            }
        }
        ai4_fwht_n(x, rb);
        for (int i = 0; i < rb; ++i) {
            x[i] *= s;
        }
    }
}

void unrotate_row_f32(const float * src, float * dst, int64_t K, int rb) {
    if (dst != src) {
        std::memcpy(dst, src, (size_t) K * sizeof(float));
    }
    for (int64_t b = 0; b < K; b += rb) {
        ai4_unrotate_n(dst + b, rb);
    }
}

void rotate_row_f64(const double * src, double * dst, int64_t K, int rb) {
    if (dst != src) {
        std::memcpy(dst, src, (size_t) K * sizeof(double));
    }
    const double s = (rb == 256) ? (1.0 / 16.0) : (1.0 / std::sqrt(128.0));
    for (int64_t b = 0; b < K; b += rb) {
        double * x = dst + b;
        for (int i = 0; i < rb; ++i) {
            if (ai4_sign_neg(i)) {
                x[i] = -x[i];
            }
        }
        for (int h = 1; h < rb; h <<= 1) {
            for (int i = 0; i < rb; i += 2 * h) {
                for (int j = i; j < i + h; ++j) {
                    const double u = x[j], v = x[j + h];
                    x[j]     = u + v;
                    x[j + h] = u - v;
                }
            }
        }
        for (int i = 0; i < rb; ++i) {
            x[i] *= s;
        }
    }
}

void unrotate_row_f64(const double * src, double * dst, int64_t K, int rb) {
    if (dst != src) {
        std::memcpy(dst, src, (size_t) K * sizeof(double));
    }
    const double s = (rb == 256) ? (1.0 / 16.0) : (1.0 / std::sqrt(128.0));
    for (int64_t b = 0; b < K; b += rb) {
        double * x = dst + b;
        for (int h = 1; h < rb; h <<= 1) {
            for (int i = 0; i < rb; i += 2 * h) {
                for (int j = i; j < i + h; ++j) {
                    const double u = x[j], v = x[j + h];
                    x[j]     = u + v;
                    x[j + h] = u - v;
                }
            }
        }
        for (int i = 0; i < rb; ++i) {
            x[i] *= ai4_sign_neg(i) ? -s : s;
        }
    }
}

bool dequant_ai_slab_f32(ggml_type type, const uint8_t * slice_base, int64_t K, int64_t g, int unrotate, float * dst) {
    if (type == GGML_TYPE_AI8H) {
        return unrotate
            ? ggml_ai8h_dequantize_slab(slice_base, K, g, dst)
            : ggml_ai8h_dequantize_slab_rotated(slice_base, K, g, dst);
    }
    if (type == GGML_TYPE_AIF25_V3 || type == GGML_TYPE_AIF25_V3_128) {
        return unrotate
            ? ggml_aif25_v3_dequantize_slab(type, slice_base, K, g, dst)
            : ggml_aif25_v3_dequantize_slab_rotated(type, slice_base, K, g, dst);
    }
    if (type == GGML_TYPE_AIF35_V3 || type == GGML_TYPE_AIF35_V3_128) {
        return unrotate
            ? ggml_aif35_v3_dequantize_slab(type, slice_base, K, g, dst)
            : ggml_aif35_v3_dequantize_slab_rotated(type, slice_base, K, g, dst);
    }
    if (type == GGML_TYPE_AI65NL) {
        return unrotate
            ? ggml_ai4_dequantize_slab(type, slice_base, K, g, dst)
            : ggml_ai65nl_dequantize_slab_rot(slice_base, K, g, dst);
    }
    if (type == GGML_TYPE_AIF25_U) {
        const size_t sb = (size_t) (K / 128) * (size_t) AIF25_UNIT_BYTES;
        const uint8_t * slab = slice_base + (size_t) g * sb;
        if (unrotate) {
            aif25_dequantize_slab(slab, dst, K);
        } else {
            aif25_dequantize_slab_rotated_impl(slab, dst, K, 1);
        }
        return true;
    }
    if (type == GGML_TYPE_AIF25_U2 || type == GGML_TYPE_AIF25_U2_512 || type == GGML_TYPE_AIF175_U2) {
        if (unrotate) {
            return ggml_ai4_dequantize_slab(type, slice_base, K, g, dst);
        }
        const size_t sb = ggml_ai4_slab_nbytes(type, K);
        if (sb == 0) {
            return false;
        }
        const uint8_t * slab = slice_base + (size_t) g * sb;
        if (!ggml_validate_row_data(type, slab, sb)) {
            return false;
        }
        if (type == GGML_TYPE_AIF175_U2) {
            aif175_dequantize_slab_rotated_impl(slab, dst, K);
        } else if (type == GGML_TYPE_AIF25_U2_512) {
            aif25_dequantize_slab_rotated_impl(slab, dst, K, 4);
        } else {
            aif25_dequantize_slab_rotated_impl(slab, dst, K, 5);
        }
        return true;
    }
    if (ggml_ait_rate(type) != 0) {
        if (unrotate) {
            return ggml_ai4_dequantize_slab(type, slice_base, K, g, dst);
        }
        const int k = ggml_ait_rate(type);
        const int code = ggml_ait_code(type);
        for (int r = 0; r < 16; ++r) {
            float * yr = dst + (int64_t) r * K;
            const int64_t m = 16 * g + r;
            for (int64_t c = 0; c < K; ++c) {
                yr[c] = ait_weight_rot_c(slice_base, K, k, code, m, c);
            }
        }
        return true;
    }
    if (ggml_ai4v2_rate(type) != 0) {
        if (unrotate) {
            return ggml_ai4_dequantize_slab(type, slice_base, K, g, dst);
        }
        const size_t sb = ggml_ai4_slab_nbytes(type, K);
        if (sb == 0) {
            return false;
        }
        const int k = ggml_ai4_rate(type);
        const uint32_t C = ggml_ai4_trellis_mul(type);
        const int units = ggml_ai4v2_chunks(type);
        const int64_t bk = (int64_t) units * AI4U_UK;
        const uint8_t * slab = slice_base + (size_t) g * sb;
        for (int64_t b = 0; b < K / bk; ++b) {
            aik_dequantize_block_v2_rotated(k, C, slab + b * AI4V2_BLOCK_BYTES_N(k, units), dst + b * bk, K, units);
        }
        return true;
    }
    if (ggml_ai4_rate(type) != 0) {
        if (unrotate) {
            return ggml_ai4_dequantize_slab(type, slice_base, K, g, dst);
        }
        const size_t sb = ggml_ai4_slab_nbytes(type, K);
        if (sb == 0) {
            return false;
        }
        const uint8_t * slab = slice_base + (size_t) g * sb;
        aik_dequantize_slab_rotated_c(ggml_ai4_rate(type), ggml_ai4_trellis_mul(type), slab, dst, K);
        return true;
    }
    return false;
}

void convert_f32_to_out(const float * src, size_t n, amp_dtype_t out_dtype, void * out_buf) {
    if (out_dtype == AMP_DTYPE_F32) {
        if (out_buf != src) {
            std::memcpy(out_buf, src, n * sizeof(float));
        }
    } else if (out_dtype == AMP_DTYPE_F16) {
        uint16_t * dst = (uint16_t *) out_buf;
        for (size_t i = 0; i < n; ++i) {
            dst[i] = amp_train::f32_to_f16_rn(src[i]);
        }
    } else if (out_dtype == AMP_DTYPE_BF16) {
        uint16_t * dst = (uint16_t *) out_buf;
        for (size_t i = 0; i < n; ++i) {
            dst[i] = amp_train::f32_to_bf16_rn(src[i]);
        }
    } else if (out_dtype == AMP_DTYPE_F64) {
        double * dst = (double *) out_buf;
        for (size_t i = 0; i < n; ++i) {
            dst[i] = (double) src[i];
        }
    }
}

} // namespace

extern "C" {

amp_status_t amp_dequant_rows_cpu(
    int32_t      ggml_type_i,
    const void * base_data,
    size_t       base_nbytes,
    int64_t      K,
    int64_t      M,
    int64_t      slice_idx,
    int64_t      row_start,
    int64_t      row_count,
    int32_t      unrotate,
    amp_dtype_t  out_dtype,
    void *       out_buf) {
    try {
        amp_train::clear_err();
        if (!base_data || (!out_buf && row_count > 0)) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_dequant_rows_cpu: null buffer");
        }
        if (amp_train::dtype_nbytes(out_dtype) == 0) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_dequant_rows_cpu: invalid out_dtype %d", (int) out_dtype);
        }
        size_t slice_bytes = 0;
        const amp_status_t vst = amp_train::validate_slice_and_rows(
            ggml_type_i, base_nbytes, K, M, slice_idx, row_start, row_count, &slice_bytes);
        if (vst != AMP_OK) {
            return vst;
        }
        if (row_count == 0) {
            return AMP_OK;
        }

        const ggml_type t = (ggml_type) ggml_type_i;
        const uint8_t * slice_base = (const uint8_t *) base_data + (size_t) slice_idx * slice_bytes;

        if (amp_train::is_ai_plus_type(t)) {
            const int64_t g0 = row_start / 16;
            const int64_t ng = row_count / 16;
            std::vector<float> tmp;
            if (out_dtype != AMP_DTYPE_F32) {
                tmp.resize((size_t) 16 * (size_t) K);
            }
            const size_t elem_b = amp_train::dtype_nbytes(out_dtype);
            uint8_t * out_u8 = (uint8_t *) out_buf;
            for (int64_t i = 0; i < ng; ++i) {
                float * dst_f32 = (out_dtype == AMP_DTYPE_F32)
                    ? ((float *) out_buf + (size_t) (i * 16) * (size_t) K)
                    : tmp.data();
                const bool f64_unrot = (out_dtype == AMP_DTYPE_F64 && unrotate != 0);
                if (!dequant_ai_slab_f32(t, slice_base, K, g0 + i, (unrotate && !f64_unrot) ? 1 : 0, dst_f32)) {
                    return amp_train::set_err(AMP_ERR_FORMAT,
                        "amp_dequant_rows_cpu: AI+ slab decode failed for type %s slab %lld",
                        ggml_type_name(t), (long long) (g0 + i));
                }
                if (out_dtype != AMP_DTYPE_F32) {
                    uint8_t * dst_slab = out_u8 + (size_t) (i * 16) * (size_t) K * elem_b;
                    convert_f32_to_out(tmp.data(), (size_t) 16 * (size_t) K, out_dtype, dst_slab);
                    if (f64_unrot) {
                        const int32_t rb = amp_type_rot_block(ggml_type_i, K);
                        double * d64 = (double *) dst_slab;
                        for (int r = 0; r < 16; ++r) {
                            unrotate_row_f64(d64 + (size_t) r * (size_t) K, d64 + (size_t) r * (size_t) K, K, rb);
                        }
                    }
                }
            }
            return AMP_OK;
        }

        // Standard non-rotated allowlisted GGUF types.
        const size_t row_b = ggml_row_size(t, K);
        const ggml_type_traits * traits = ggml_get_type_traits(t);
        std::vector<float> row_f32;
        if (out_dtype != AMP_DTYPE_F32) {
            row_f32.resize((size_t) K);
        }
        const size_t elem_b = amp_train::dtype_nbytes(out_dtype);
        uint8_t * out_u8 = (uint8_t *) out_buf;
        for (int64_t r = 0; r < row_count; ++r) {
            const uint8_t * src_row = slice_base + (size_t) (row_start + r) * row_b;
            float * dst_f32 = (out_dtype == AMP_DTYPE_F32)
                ? ((float *) out_buf + (size_t) r * (size_t) K)
                : row_f32.data();
            if (t == GGML_TYPE_F32) {
                std::memcpy(dst_f32, src_row, (size_t) K * sizeof(float));
            } else {
                if (!traits || !traits->to_float) {
                    return amp_train::set_err(AMP_ERR_UNSUPPORTED_TYPE,
                        "amp_dequant_rows_cpu: missing to_float for type %s", ggml_type_name(t));
                }
                traits->to_float(src_row, dst_f32, K);
            }
            if (out_dtype != AMP_DTYPE_F32) {
                convert_f32_to_out(row_f32.data(), (size_t) K, out_dtype, out_u8 + (size_t) r * (size_t) K * elem_b);
            }
        }
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_dequant_rows_cpu exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_dequant_rows_cpu unknown exception");
    }
}

amp_status_t amp_fwht_rows_cpu(
    const float * src,
    float *       dst,
    int64_t       N,
    int64_t       K,
    int32_t       rb,
    int32_t       inverse) {
    try {
        amp_train::clear_err();
        if (!src || !dst || N < 0 || K <= 0 || (rb != 128 && rb != 256) || (K % rb) != 0) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG,
                "amp_fwht_rows_cpu: invalid args N=%lld K=%lld rb=%d", (long long) N, (long long) K, rb);
        }
        for (int64_t n = 0; n < N; ++n) {
            if (inverse) {
                unrotate_row_f32(src + (size_t) n * (size_t) K, dst + (size_t) n * (size_t) K, K, rb);
            } else {
                rotate_row_f32(src + (size_t) n * (size_t) K, dst + (size_t) n * (size_t) K, K, rb);
            }
        }
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_fwht_rows_cpu exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_fwht_rows_cpu unknown exception");
    }
}

amp_status_t amp_linear_forward_cpu(
    int32_t      ggml_type_i,
    const void * base_data,
    size_t       base_nbytes,
    int64_t      K,
    int64_t      M,
    int64_t      slice_idx,
    const void * x_buf,
    amp_dtype_t  x_dtype,
    int64_t      N,
    void *       y_buf,
    amp_dtype_t  y_dtype,
    int64_t      tile_rows) {
    try {
        amp_train::clear_err();
        if (!base_data || (!x_buf && N > 0) || (!y_buf && N > 0) || N < 0) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_linear_forward_cpu: null arg");
        }
        if ((x_dtype != AMP_DTYPE_F32 && x_dtype != AMP_DTYPE_F64) || y_dtype != x_dtype) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG,
                "amp_linear_forward_cpu: CPU path expects matching F32 or F64 dtypes");
        }
        size_t slice_bytes = 0;
        const amp_status_t vst = amp_train::validate_slice_and_rows(
            ggml_type_i, base_nbytes, K, M, slice_idx, 0, M, &slice_bytes);
        if (vst != AMP_OK) {
            return vst;
        }
        if (N == 0) {
            return AMP_OK;
        }

        const int32_t slab_r = std::max<int32_t>(1, amp_type_slab_rows(ggml_type_i));
        if (tile_rows <= 0) {
            tile_rows = 256;
        }
        tile_rows = std::max<int64_t>(slab_r, (tile_rows / slab_r) * slab_r);
        if (tile_rows > M) {
            tile_rows = M;
        }

        const int32_t rb = amp_type_rot_block(ggml_type_i, K);
        // rotate X when M >= N (fewer butterflies), else unrotate W tile directly.
        const bool use_rot = (rb > 0 && M >= N);

        if (x_dtype == AMP_DTYPE_F32) {
            const float * x = (const float *) x_buf;
            float * y = (float *) y_buf;
            std::vector<float> x_rot;
            const float * x_eff = x;
            if (use_rot) {
                x_rot.resize((size_t) N * (size_t) K);
                for (int64_t n = 0; n < N; ++n) {
                    rotate_row_f32(x + (size_t) n * (size_t) K, x_rot.data() + (size_t) n * (size_t) K, K, rb);
                }
                x_eff = x_rot.data();
            }
            std::vector<float> w_tile((size_t) tile_rows * (size_t) K);
            for (int64_t r0 = 0; r0 < M; r0 += tile_rows) {
                const int64_t mt = std::min<int64_t>(tile_rows, M - r0);
                const amp_status_t dst = amp_dequant_rows_cpu(
                    ggml_type_i, base_data, base_nbytes, K, M, slice_idx,
                    r0, mt, use_rot ? 0 : 1, AMP_DTYPE_F32, w_tile.data());
                if (dst != AMP_OK) {
                    return dst;
                }
                for (int64_t n = 0; n < N; ++n) {
                    const float * xn = x_eff + (size_t) n * (size_t) K;
                    float * yn = y + (size_t) n * (size_t) M + r0;
                    for (int64_t m = 0; m < mt; ++m) {
                        const float * wm = w_tile.data() + (size_t) m * (size_t) K;
                        double acc = 0.0;
                        for (int64_t k = 0; k < K; ++k) {
                            acc += (double) xn[k] * (double) wm[k];
                        }
                        yn[m] = (float) acc;
                    }
                }
            }
            return AMP_OK;
        }

        // FP64 path for exact torch.autograd.gradcheck.
        const double * x = (const double *) x_buf;
        double * y = (double *) y_buf;
        std::vector<double> x_rot;
        const double * x_eff = x;
        if (use_rot) {
            x_rot.resize((size_t) N * (size_t) K);
            for (int64_t n = 0; n < N; ++n) {
                rotate_row_f64(x + (size_t) n * (size_t) K, x_rot.data() + (size_t) n * (size_t) K, K, rb);
            }
            x_eff = x_rot.data();
        }
        std::vector<double> w_tile((size_t) tile_rows * (size_t) K);
        for (int64_t r0 = 0; r0 < M; r0 += tile_rows) {
            const int64_t mt = std::min<int64_t>(tile_rows, M - r0);
            const amp_status_t dst = amp_dequant_rows_cpu(
                ggml_type_i, base_data, base_nbytes, K, M, slice_idx,
                r0, mt, use_rot ? 0 : 1, AMP_DTYPE_F64, w_tile.data());
            if (dst != AMP_OK) {
                return dst;
            }
            for (int64_t n = 0; n < N; ++n) {
                const double * xn = x_eff + (size_t) n * (size_t) K;
                double * yn = y + (size_t) n * (size_t) M + r0;
                for (int64_t m = 0; m < mt; ++m) {
                    const double * wm = w_tile.data() + (size_t) m * (size_t) K;
                    double acc = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        acc += xn[k] * wm[k];
                    }
                    yn[m] = acc;
                }
            }
        }
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_linear_forward_cpu exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_linear_forward_cpu unknown exception");
    }
}

amp_status_t amp_linear_backward_dx_cpu(
    int32_t      ggml_type_i,
    const void * base_data,
    size_t       base_nbytes,
    int64_t      K,
    int64_t      M,
    int64_t      slice_idx,
    const void * dy_buf,
    amp_dtype_t  dy_dtype,
    int64_t      N,
    void *       dx_buf,
    amp_dtype_t  dx_dtype,
    int64_t      tile_rows) {
    try {
        amp_train::clear_err();
        if (!base_data || (!dy_buf && N > 0) || (!dx_buf && N > 0) || N < 0) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG, "amp_linear_backward_dx_cpu: null arg");
        }
        if ((dy_dtype != AMP_DTYPE_F32 && dy_dtype != AMP_DTYPE_F64) || dx_dtype != dy_dtype) {
            return amp_train::set_err(AMP_ERR_INVALID_ARG,
                "amp_linear_backward_dx_cpu: CPU path expects matching F32 or F64 dtypes");
        }
        size_t slice_bytes = 0;
        const amp_status_t vst = amp_train::validate_slice_and_rows(
            ggml_type_i, base_nbytes, K, M, slice_idx, 0, M, &slice_bytes);
        if (vst != AMP_OK) {
            return vst;
        }
        if (N == 0) {
            return AMP_OK;
        }

        const int32_t slab_r = std::max<int32_t>(1, amp_type_slab_rows(ggml_type_i));
        if (tile_rows <= 0) {
            tile_rows = 256;
        }
        tile_rows = std::max<int64_t>(slab_r, (tile_rows / slab_r) * slab_r);
        if (tile_rows > M) {
            tile_rows = M;
        }

        const int32_t rb = amp_type_rot_block(ggml_type_i, K);
        const bool use_rot = (rb > 0 && M >= N);

        if (dy_dtype == AMP_DTYPE_F32) {
            const float * dy = (const float *) dy_buf;
            float * dx = (float *) dx_buf;
            std::vector<double> acc((size_t) N * (size_t) K, 0.0);
            std::vector<float> w_tile((size_t) tile_rows * (size_t) K);
            for (int64_t r0 = 0; r0 < M; r0 += tile_rows) {
                const int64_t mt = std::min<int64_t>(tile_rows, M - r0);
                const amp_status_t dst = amp_dequant_rows_cpu(
                    ggml_type_i, base_data, base_nbytes, K, M, slice_idx,
                    r0, mt, use_rot ? 0 : 1, AMP_DTYPE_F32, w_tile.data());
                if (dst != AMP_OK) {
                    return dst;
                }
                for (int64_t n = 0; n < N; ++n) {
                    const float * dyn = dy + (size_t) n * (size_t) M + r0;
                    double * an = acc.data() + (size_t) n * (size_t) K;
                    for (int64_t m = 0; m < mt; ++m) {
                        const double g = (double) dyn[m];
                        if (g == 0.0) {
                            continue;
                        }
                        const float * wm = w_tile.data() + (size_t) m * (size_t) K;
                        for (int64_t k = 0; k < K; ++k) {
                            an[k] += g * (double) wm[k];
                        }
                    }
                }
            }
            for (int64_t n = 0; n < N; ++n) {
                float * dxn = dx + (size_t) n * (size_t) K;
                const double * an = acc.data() + (size_t) n * (size_t) K;
                for (int64_t k = 0; k < K; ++k) {
                    dxn[k] = (float) an[k];
                }
                if (use_rot) {
                    unrotate_row_f32(dxn, dxn, K, rb);
                }
            }
            return AMP_OK;
        }

        // FP64 path for exact torch.autograd.gradcheck.
        const double * dy = (const double *) dy_buf;
        double * dx = (double *) dx_buf;
        std::fill(dx, dx + (size_t) N * (size_t) K, 0.0);
        std::vector<double> w_tile((size_t) tile_rows * (size_t) K);
        for (int64_t r0 = 0; r0 < M; r0 += tile_rows) {
            const int64_t mt = std::min<int64_t>(tile_rows, M - r0);
            const amp_status_t dst = amp_dequant_rows_cpu(
                ggml_type_i, base_data, base_nbytes, K, M, slice_idx,
                r0, mt, use_rot ? 0 : 1, AMP_DTYPE_F64, w_tile.data());
            if (dst != AMP_OK) {
                return dst;
            }
            for (int64_t n = 0; n < N; ++n) {
                const double * dyn = dy + (size_t) n * (size_t) M + r0;
                double * dxn = dx + (size_t) n * (size_t) K;
                for (int64_t m = 0; m < mt; ++m) {
                    const double g = dyn[m];
                    if (g == 0.0) {
                        continue;
                    }
                    const double * wm = w_tile.data() + (size_t) m * (size_t) K;
                    for (int64_t k = 0; k < K; ++k) {
                        dxn[k] += g * wm[k];
                    }
                }
            }
        }
        if (use_rot) {
            for (int64_t n = 0; n < N; ++n) {
                double * dxn = dx + (size_t) n * (size_t) K;
                unrotate_row_f64(dxn, dxn, K, rb);
            }
        }
        return AMP_OK;
    } catch (const std::exception & e) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_linear_backward_dx_cpu exception: %s", e.what());
    } catch (...) {
        return amp_train::set_err(AMP_ERR_INTERNAL, "amp_linear_backward_dx_cpu unknown exception");
    }
}

#ifndef AMP_TRAIN_HAS_CUDA

int32_t amp_has_cuda(void) { return 0; }
int32_t amp_cuda_runtime_version(void) { return 0; }

amp_status_t amp_dequant_rows_cuda(
    int32_t, const void *, size_t, int64_t, int64_t, int64_t,
    int64_t, int64_t, int32_t, amp_dtype_t, void *, void *) {
    return amp_train::set_err(AMP_ERR_CUDA, "libamp_train_cpu built without CUDA support");
}

amp_status_t amp_fwht_rows_cuda(const float *, float *, int64_t, int64_t, int32_t, int32_t, void *) {
    return amp_train::set_err(AMP_ERR_CUDA, "libamp_train_cpu built without CUDA support");
}

amp_status_t amp_linear_forward_cuda(
    int32_t, const void *, size_t, int64_t, int64_t, int64_t,
    const void *, amp_dtype_t, int64_t, void *, amp_dtype_t, amp_dtype_t,
    void *, size_t, void *) {
    return amp_train::set_err(AMP_ERR_CUDA, "libamp_train_cpu built without CUDA support");
}

amp_status_t amp_linear_backward_dx_cuda(
    int32_t, const void *, size_t, int64_t, int64_t, int64_t,
    const void *, amp_dtype_t, int64_t, void *, amp_dtype_t, amp_dtype_t,
    void *, size_t, void *) {
    return amp_train::set_err(AMP_ERR_CUDA, "libamp_train_cpu built without CUDA support");
}

#endif // !AMP_TRAIN_HAS_CUDA

} // extern "C"
