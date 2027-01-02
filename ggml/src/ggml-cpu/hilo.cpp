#include "hilo.h"

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "ggml-ai4-decode.h"
#include "vec.h"

#include <cstdint>
#include <cstring>

// Tier row sources:
//   SLAB : AI+ 16-row slab formats, decoded one slab at a time to f32 in the original basis (ggml_ai4_dequantize_slab)
//   DOT  : row formats with a CPU vec_dot; the activations are converted once per tier to the type's vec_dot_type
//   FLOAT: row formats with only a to_float; rows decoded to f32
// Packed row p of the op is row p of .hi for p < M_hi, else row p - M_hi of .lo; its result goes to logical row
// row_perm[p] (row_perm + e * M_packed for a per-expert map), and -1 rows are skipped.

namespace {

enum hilo_kind { HILO_NONE = 0, HILO_SLAB, HILO_DOT, HILO_FLOAT };

bool hilo_row_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

hilo_kind hilo_kind_of(ggml_type t, int64_t K) {
    if (ggml_ai4_slab_nbytes(t, K) != 0) {
        return HILO_SLAB;
    }
    if (!hilo_row_type(t)) {
        return HILO_NONE;
    }
    const ggml_type_traits_cpu * tc = ggml_get_type_traits_cpu(t);
    if (tc->vec_dot != nullptr &&
            (tc->vec_dot_type == GGML_TYPE_F32 || ggml_get_type_traits_cpu(tc->vec_dot_type)->from_float != nullptr)) {
        return HILO_DOT;
    }
    return ggml_get_type_traits(t)->to_float != nullptr ? HILO_FLOAT : HILO_NONE;
}

struct hilo_layout {
    size_t off_conv[2] = { SIZE_MAX, SIZE_MAX }; // SIZE_MAX: the tier reads the f32 activations in place
    size_t off_wbuf    = 0;                      // per-thread [16][K] f32 decode buffer
    size_t off_route   = 0;                      // routed form: per-expert slot lists
    size_t total       = 0;
};

constexpr size_t HILO_ALIGN = 64;

size_t hilo_pad(size_t n) {
    return (n + HILO_ALIGN - 1) / HILO_ALIGN * HILO_ALIGN;
}

hilo_layout hilo_plan(const ggml_tensor * dst, int nth) {
    const bool          is_id = dst->op == GGML_OP_MUL_MAT_HILO_ID;
    const ggml_tensor * x     = dst->src[2];
    const int64_t       K     = x->ne[0];
    const int64_t       ncols = x->ne[1] * x->ne[2] * x->ne[3];

    hilo_layout L;
    size_t off = 0;
    for (int t = 0; t < 2; ++t) {
        const ggml_tensor * w = dst->src[t];
        if (hilo_kind_of(w->type, K) != HILO_DOT) {
            continue;
        }
        const ggml_type vdt = ggml_get_type_traits_cpu(w->type)->vec_dot_type;
        if (vdt != GGML_TYPE_F32) {
            L.off_conv[t] = off;
            off += hilo_pad(ggml_row_size(vdt, K) * (size_t) ncols);
        }
    }
    L.off_wbuf = off;
    off += hilo_pad((size_t) nth * 16 * (size_t) K * sizeof(float));
    if (is_id) {
        const ggml_tensor * ids = dst->src[3];
        const int64_t E = dst->src[0]->ne[2];
        L.off_route = off;
        off += hilo_pad((size_t) (2 * (E + 1) + ids->ne[0] * ids->ne[1]) * sizeof(int64_t));
    }
    L.total = off + HILO_ALIGN; // the work buffer base is aligned up front
    return L;
}

struct hilo_tier {
    const ggml_tensor * w        = nullptr;
    hilo_kind           kind     = HILO_NONE;
    ggml_vec_dot_t      vec_dot  = nullptr;
    ggml_to_float_t     to_float = nullptr;
    char *              conv     = nullptr; // converted activations (DOT with vdt != F32)
    size_t              vrow     = 0;       // bytes of one converted activation row
    int64_t             rows     = 0;
    int64_t             perm_off = 0;       // packed row of the tier's first row
};

// rows [16g, 16g + nr) of one weight matrix (wbase: its first row) into wbuf as f32 (SLAB / FLOAT only)
void hilo_decode_chunk(const hilo_tier & tc, const char * wbase, int64_t g, int64_t nr, int64_t K, float * wbuf) {
    if (tc.kind == HILO_SLAB) {
        const bool ok = ggml_ai4_dequantize_slab(tc.w->type, wbase, K, g, wbuf);
        GGML_ASSERT(ok);
    } else if (tc.kind == HILO_FLOAT) {
        for (int64_t r = 0; r < nr; ++r) {
            tc.to_float(wbase + (size_t) (16 * g + r) * tc.w->nb[1], wbuf + r * K, K);
        }
    }
}

// dot of chunk row r (packed tier row 16g + r) with activation column col (f32 xf, converted row index col)
float hilo_dot(const hilo_tier & tc, const char * wbase, int64_t g, int64_t r, const float * wbuf,
               const float * xf, int64_t col, int64_t K) {
    float v = 0.0f;
    if (tc.kind == HILO_DOT) {
        const char * wrow = wbase + (size_t) (16 * g + r) * tc.w->nb[1];
        const void * xv   = tc.conv ? (const void *) (tc.conv + (size_t) col * tc.vrow) : (const void *) xf;
        tc.vec_dot((int) K, &v, 0, wrow, 0, xv, 0, 1);
    } else {
        ggml_vec_dot_f32((int) K, &v, 0, wbuf + r * K, 0, xf, 0, 1);
    }
    return v;
}

} // namespace

bool ggml_cpu_hilo_supports(const ggml_tensor * dst) {
    const bool is_id = dst->op == GGML_OP_MUL_MAT_HILO_ID;
    const ggml_tensor * w_hi = dst->src[0];
    const ggml_tensor * w_lo = dst->src[1];
    const ggml_tensor * x    = dst->src[2];
    const ggml_tensor * ids  = is_id ? dst->src[3] : nullptr;
    const ggml_tensor * perm = is_id ? dst->src[4] : dst->src[3];
    if (w_hi == nullptr || w_lo == nullptr || x == nullptr || perm == nullptr || (is_id && ids == nullptr)) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t K = x->ne[0];
    for (const ggml_tensor * w : { w_hi, w_lo }) {
        const hilo_kind kind = hilo_kind_of(w->type, K);
        if (kind == HILO_NONE || w->ne[0] != K || K % ggml_blck_size(w->type) != 0 || w->ne[1] <= 0 ||
                w->nb[0] != ggml_type_size(w->type) || w->nb[1] != ggml_row_size(w->type, K) ||
                w->nb[2] < w->nb[1] * (size_t) w->ne[1] || w->nb[3] < w->nb[2] * (size_t) w->ne[2]) {
            return false;
        }
        if (kind == HILO_SLAB && w->ne[1] % 16 != 0) {
            return false;
        }
    }
    if (w_hi->ne[2] != w_lo->ne[2] || w_hi->ne[3] != w_lo->ne[3]) {
        return false;
    }
    const int64_t m_packed = w_hi->ne[1] + w_lo->ne[1];
    if (perm->type != GGML_TYPE_I32 || perm->ne[0] != m_packed || perm->ne[2] != 1 || perm->ne[3] != 1 ||
            perm->nb[0] != sizeof(int32_t) || dst->ne[0] <= 0 || dst->ne[0] > m_packed) {
        return false;
    }
    if (is_id) {
        return ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) && w_hi->ne[3] == 1 && x->ne[3] == 1 &&
               (perm->ne[1] == 1 || perm->ne[1] == w_hi->ne[2]) &&
               ids->ne[1] == x->ne[2] && x->ne[1] > 0 && ids->ne[0] % x->ne[1] == 0 &&
               dst->ne[1] == ids->ne[0] && dst->ne[2] == ids->ne[1];
    }
    return perm->ne[1] == 1 && x->ne[2] % w_hi->ne[2] == 0 && x->ne[3] % w_hi->ne[3] == 0 &&
           dst->ne[1] == x->ne[1] && dst->ne[2] == x->ne[2] && dst->ne[3] == x->ne[3];
}

size_t ggml_cpu_hilo_work_size(const ggml_tensor * dst, int n_threads) {
    return hilo_plan(dst, n_threads).total;
}

void ggml_cpu_hilo_compute(const ggml_compute_params * params, ggml_tensor * dst) {
    const bool          is_id = dst->op == GGML_OP_MUL_MAT_HILO_ID;
    const ggml_tensor * x     = dst->src[2];
    const ggml_tensor * ids   = is_id ? dst->src[3] : nullptr;
    const ggml_tensor * perm  = is_id ? dst->src[4] : dst->src[3];

    const int     ith = params->ith;
    const int     nth = params->nth;
    const int64_t K   = x->ne[0];
    const int64_t ne11 = x->ne[1], ne12 = x->ne[2], ne13 = x->ne[3];
    const int64_t m_logical = dst->ne[0];
    const int64_t m_packed  = dst->src[0]->ne[1] + dst->src[1]->ne[1];

    const hilo_layout L = hilo_plan(dst, nth);
    GGML_ASSERT(params->wsize >= L.total);
    char * base = (char *) params->wdata;
    base += (HILO_ALIGN - ((uintptr_t) base % HILO_ALIGN)) % HILO_ALIGN;

    hilo_tier tiers[2];
    for (int t = 0; t < 2; ++t) {
        hilo_tier & tc = tiers[t];
        tc.w        = dst->src[t];
        tc.kind     = hilo_kind_of(tc.w->type, K);
        tc.rows     = tc.w->ne[1];
        tc.perm_off = t == 0 ? 0 : dst->src[0]->ne[1];
        GGML_ASSERT(tc.kind != HILO_NONE);
        if (tc.kind == HILO_DOT) {
            const ggml_type_traits_cpu * tcpu = ggml_get_type_traits_cpu(tc.w->type);
            tc.vec_dot = tcpu->vec_dot;
            if (L.off_conv[t] != SIZE_MAX) {
                tc.conv = base + L.off_conv[t];
                tc.vrow = ggml_row_size(tcpu->vec_dot_type, K);
            }
        } else if (tc.kind == HILO_FLOAT) {
            tc.to_float = ggml_get_type_traits(tc.w->type)->to_float;
        }
    }

    auto x_col = [&](int64_t i11, int64_t i12, int64_t i13) {
        return (const float *) ((const char *) x->data + i11 * x->nb[1] + i12 * x->nb[2] + i13 * x->nb[3]);
    };

    // phase 1: activations in each DOT tier's vec_dot type; routed form: zero the skipped slots, list each expert's slots
    const int64_t ncols = ne11 * ne12 * ne13;
    for (int t = 0; t < 2; ++t) {
        hilo_tier & tc = tiers[t];
        if (tc.conv == nullptr) {
            continue;
        }
        const ggml_from_float_t from_float = ggml_get_type_traits_cpu(ggml_get_type_traits_cpu(tc.w->type)->vec_dot_type)->from_float;
        for (int64_t col = ith; col < ncols; col += nth) {
            const int64_t i11 = col % ne11, i12 = (col / ne11) % ne12, i13 = col / (ne11 * ne12);
            from_float(x_col(i11, i12, i13), (void *) (tc.conv + (size_t) col * tc.vrow), K);
        }
    }

    int64_t * route_cnt  = nullptr; // [E]
    int64_t * route_off  = nullptr; // [E + 1]
    int64_t * route_list = nullptr; // [n_pairs]: slot j = s + n_used * tok, grouped by expert
    const int64_t E = dst->src[0]->ne[2];
    if (is_id) {
        const int64_t n_used = ids->ne[0], n_tok = ids->ne[1];
        route_cnt  = (int64_t *) (base + L.off_route);
        route_off  = route_cnt + E;
        route_list = route_off + E + 1;
        auto id_at = [&](int64_t s, int64_t tok) {
            return *(const int32_t *) ((const char *) ids->data + s * ids->nb[0] + tok * ids->nb[1]);
        };
        for (int64_t j = ith; j < n_used * n_tok; j += nth) {
            const int64_t s = j % n_used, tok = j / n_used;
            if (id_at(s, tok) < 0) {
                memset((char *) dst->data + s * dst->nb[1] + tok * dst->nb[2], 0, (size_t) m_logical * sizeof(float));
            }
        }
        if (ith == 0) {
            memset(route_cnt, 0, (size_t) E * sizeof(int64_t));
            for (int64_t j = 0; j < n_used * n_tok; ++j) {
                const int32_t e = id_at(j % n_used, j / n_used);
                GGML_ASSERT(e < E);
                if (e >= 0) {
                    route_cnt[e]++;
                }
            }
            route_off[0] = 0;
            for (int64_t e = 0; e < E; ++e) {
                route_off[e + 1] = route_off[e] + route_cnt[e];
                route_cnt[e] = 0;
            }
            for (int64_t j = 0; j < n_used * n_tok; ++j) {
                const int32_t e = id_at(j % n_used, j / n_used);
                if (e >= 0) {
                    route_list[route_off[e] + route_cnt[e]++] = j;
                }
            }
        }
    }

    ggml_barrier(params->threadpool);

    // phase 2: threads take 16-row chunks of the two tiers (of every routed expert)
    float * wbuf = (float *) (base + L.off_wbuf) + (size_t) ith * 16 * (size_t) K;
    const int64_t nch[2] = { (tiers[0].rows + 15) / 16, (tiers[1].rows + 15) / 16 };

    auto store = [&](const int32_t * pm, const hilo_tier & tc, const char * wbase, int64_t g, int64_t nr,
                     const float * xf, int64_t col, char * dcol) {
        for (int64_t r = 0; r < nr; ++r) {
            const int32_t lr = pm[tc.perm_off + 16 * g + r];
            if (lr < 0 || lr >= m_logical) {
                continue;
            }
            ((float *) dcol)[lr] = hilo_dot(tc, wbase, g, r, wbuf, xf, col, K);
        }
    };

    if (!is_id) {
        const int32_t * pm = (const int32_t *) perm->data;
        const ggml_tensor * w0 = tiers[0].w;
        const int64_t r2 = ne12 / w0->ne[2], r3 = ne13 / w0->ne[3];
        const int64_t n_units = nch[0] + nch[1];
        for (int64_t u = ith; u < n_units; u += nth) {
            const int       t  = u < nch[0] ? 0 : 1;
            const int64_t   g  = t == 0 ? u : u - nch[0];
            const hilo_tier & tc = tiers[t];
            const int64_t   nr = tc.rows - 16 * g < 16 ? tc.rows - 16 * g : 16;
            const char * decoded = nullptr;
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    const char * wbase = (const char *) tc.w->data + (i12 / r2) * tc.w->nb[2] + (i13 / r3) * tc.w->nb[3];
                    if (tc.kind != HILO_DOT && wbase != decoded) {
                        hilo_decode_chunk(tc, wbase, g, nr, K, wbuf);
                        decoded = wbase;
                    }
                    for (int64_t i11 = 0; i11 < ne11; ++i11) {
                        const int64_t col = i11 + ne11 * (i12 + ne12 * i13);
                        char * dcol = (char *) dst->data + i11 * dst->nb[1] + i12 * dst->nb[2] + i13 * dst->nb[3];
                        store(pm, tc, wbase, g, nr, x_col(i11, i12, i13), col, dcol);
                    }
                }
            }
        }
        GGML_UNUSED(m_packed);
        return;
    }

    const int64_t n_used = ids->ne[0];
    int64_t unit = 0;
    for (int64_t e = 0; e < E; ++e) {
        const int64_t n_e = route_off[e + 1] - route_off[e];
        if (n_e == 0) {
            continue;
        }
        const int32_t * pm = (const int32_t *) ((const char *) perm->data + (perm->ne[1] > 1 ? e * perm->nb[1] : 0));
        for (int t = 0; t < 2; ++t) {
            const hilo_tier & tc = tiers[t];
            const char * wbase = (const char *) tc.w->data + e * tc.w->nb[2];
            for (int64_t g = 0; g < nch[t]; ++g, ++unit) {
                if (unit % nth != ith) {
                    continue;
                }
                const int64_t nr = tc.rows - 16 * g < 16 ? tc.rows - 16 * g : 16;
                if (tc.kind != HILO_DOT) {
                    hilo_decode_chunk(tc, wbase, g, nr, K, wbuf);
                }
                for (int64_t k = 0; k < n_e; ++k) {
                    const int64_t j = route_list[route_off[e] + k];
                    const int64_t s = j % n_used, tok = j / n_used;
                    const int64_t i11 = s % ne11;
                    const int64_t col = i11 + ne11 * tok;
                    char * dcol = (char *) dst->data + s * dst->nb[1] + tok * dst->nb[2];
                    store(pm, tc, wbase, g, nr, x_col(i11, tok, 0), col, dcol);
                }
            }
        }
    }
    GGML_UNUSED(m_packed);
}
