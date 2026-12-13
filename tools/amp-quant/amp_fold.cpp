#include "amp_fold.h"
#include "amp_portability.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace amp {

namespace {

static bool read_gguf_tensor_f32_slice(
        std::ifstream & fin,
        size_t data_off_in,
        struct gguf_context * gf_in,
        const ggml_tensor * t,
        int64_t tid,
        int64_t row_start,
        int64_t n_rows,
        std::vector<float> & out_f32) {
    const int64_t K = t->ne[0];
    const size_t row_bytes = ggml_row_size(t->type, K);
    const uint64_t off = (uint64_t) data_off_in + (uint64_t) gguf_get_tensor_offset(gf_in, tid) + (uint64_t) row_start * (uint64_t) row_bytes;
    const size_t nbytes = (size_t) n_rows * row_bytes;

    std::vector<uint8_t> raw(nbytes);
    fin.seekg((std::streamoff) off, std::ios::beg);
    fin.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) nbytes);
    if (!fin || (size_t) fin.gcount() != nbytes) return false;

    out_f32.resize((size_t) n_rows * (size_t) K);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out_f32.data(), raw.data(), nbytes);
        return true;
    }
    if (t->type == GGML_TYPE_F16) {
        for (int64_t r = 0; r < n_rows; ++r) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data() + (size_t) r * row_bytes),
                                   out_f32.data() + (size_t) r * (size_t) K, K);
        }
        return true;
    }
    if (t->type == GGML_TYPE_BF16) {
        for (int64_t r = 0; r < n_rows; ++r) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw.data() + (size_t) r * row_bytes),
                                   out_f32.data() + (size_t) r * (size_t) K, K);
        }
        return true;
    }
    const auto * tr = ggml_get_type_traits(t->type);
    if (!tr || !tr->to_float) return false;
    for (int64_t r = 0; r < n_rows; ++r) {
        tr->to_float(raw.data() + (size_t) r * row_bytes, out_f32.data() + (size_t) r * (size_t) K, K);
    }
    return true;
}

static bool is_float_source_type(ggml_type tt) {
    return tt == GGML_TYPE_F32 || tt == GGML_TYPE_F16 || tt == GGML_TYPE_BF16;
}

// Single-entry cache of the most recently loaded Hessian group. The MoE SwiGLU fold asks for the
// same ffn_down group once per expert (256x per layer); without the cache every call re-reads and
// re-verifies the whole group from the .ampcal. Reset at the start of every fold plan.
static struct {
    const AmpCalReader * reader = nullptr;
    uint32_t             gid    = UINT32_MAX;
    AmpHessGroupData     data;
} s_fold_hess_cache;

static void fold_hess_cache_reset() {
    s_fold_hess_cache.reader = nullptr;
    s_fold_hess_cache.gid    = UINT32_MAX;
    s_fold_hess_cache.data   = AmpHessGroupData{};
}

static bool load_cal_diag_for_tensor(
        const AmpCalReader * cal_reader,
        const std::string & tensor_name,
        int64_t K,
        int64_t expert_idx,
        std::vector<double> & diag_out) {
    diag_out.clear();
    if (!cal_reader) return false;
    const uint32_t gid = cal_reader->find_group_for_tensor(tensor_name);
    if (gid == UINT32_MAX) return false;

    if (s_fold_hess_cache.reader != cal_reader || s_fold_hess_cache.gid != gid) {
        AmpHessGroupData loaded;
        if (!cal_reader->load_hess_group(gid, loaded)) {
            fold_hess_cache_reset();
            return false;
        }
        s_fold_hess_cache.data   = std::move(loaded);
        s_fold_hess_cache.reader = cal_reader;
        s_fold_hess_cache.gid    = gid;
    }
    const AmpHessGroupData & g = s_fold_hess_cache.data;
    if (g.K != K) return false;

    if (g.kind == AMP_HESS_FULL_TRIU && (int64_t) g.diag_f64.size() == K) {
        diag_out = g.diag_f64;
        return true;
    }
    if (g.kind == AMP_HESS_DIAG_ONLY && (int64_t) g.diag_f64.size() >= g.n_experts * K) {
        if (expert_idx >= 0 && expert_idx < g.n_experts) {
            diag_out.assign(g.diag_f64.begin() + (size_t) expert_idx * (size_t) K,
                            g.diag_f64.begin() + (size_t) (expert_idx + 1) * (size_t) K);
            return true;
        }
        // Pool across all experts weighted by routing count (instead of using expert 0 only).
        diag_out.assign((size_t) K, 0.0);
        double w_sum = 0.0;
        for (int64_t e = 0; e < g.n_experts; ++e) {
            const double w = ((size_t) e < g.expert_counts.size() && g.expert_counts[(size_t) e] > 0)
                ? (double) g.expert_counts[(size_t) e] : 1.0;
            w_sum += w;
            const double * de = g.diag_f64.data() + (size_t) e * (size_t) K;
            for (int64_t c = 0; c < K; ++c) diag_out[(size_t) c] += w * std::max(0.0, de[c]);
        }
        if (w_sum > 0.0) {
            for (double & v : diag_out) v /= w_sum;
        }
        return true;
    }
    if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        if (expert_idx >= 0 && expert_idx < g.n_experts && g.expert_counts[(size_t) expert_idx] > 0) {
            diag_out.assign(g.diag_f64.begin() + (size_t) expert_idx * (size_t) K,
                            g.diag_f64.begin() + (size_t) (expert_idx + 1) * (size_t) K);
            return true;
        }
        // Extract shared diagonal from packed upper triangle
        diag_out.resize((size_t) K, 0.0);
        size_t pos = 0;
        for (int64_t r = 0; r < K; ++r) {
            diag_out[(size_t) r] = std::max(0.0, (double) g.shared_triu_f32[pos]);
            pos += (size_t) (K - r);
        }
        return true;
    }
    if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
        const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
        const bool use_exp = (expert_idx >= 0 && expert_idx < g.n_experts && g.expert_counts[(size_t) expert_idx] > 0);
        const float * tri = use_exp ? (g.expert_triu_f32.data() + (size_t) expert_idx * n_tri) : g.shared_triu_f32.data();
        diag_out.resize((size_t) K, 0.0);
        size_t pos = 0;
        for (int64_t r = 0; r < K; ++r) {
            diag_out[(size_t) r] = std::max(0.0, (double) tri[pos]);
            pos += (size_t) (K - r);
        }
        return true;
    }
    return false;
}

} // namespace

std::vector<float> amp_compute_balanced_pis(
        const std::vector<double> & col_sq,
        const std::vector<double> * h_diag_opt,
        int64_t dim,
        int64_t block_size,
        double clip_min,
        double clip_max) {
    std::vector<float> pis((size_t) dim, 1.0f);
    if (dim <= 0 || (int64_t) col_sq.size() != dim) return pis;

    int64_t rb = block_size;
    if (rb <= 0) {
        if ((dim % 256) == 0) rb = 256;
        else if ((dim % 128) == 0) rb = 128;
        else rb = dim;
    }
    if (rb <= 0 || (dim % rb) != 0) rb = dim;

    std::vector<double> hi((size_t) dim, 1.0);
    double eps = 1e-12;
    if (h_diag_opt && (int64_t) h_diag_opt->size() == dim) {
        double mean_h = 0.0;
        for (int64_t c = 0; c < dim; ++c) {
            hi[(size_t) c] = std::max(0.0, (*h_diag_opt)[(size_t) c]);
            mean_h += hi[(size_t) c];
        }
        mean_h /= (double) dim;
        eps = std::max(1e-12, 1e-6 * mean_h);
    }

    std::vector<double> p64((size_t) dim, 1.0);
    for (int64_t c = 0; c < dim; ++c) {
        const double a = std::max(0.0, col_sq[(size_t) c]);
        p64[(size_t) c] = std::clamp(std::pow((a + 1e-18) / (hi[(size_t) c] + eps), 0.25), clip_min, clip_max);
    }

    // Two-pass block geometric-mean normalization guarantees prod(p_blk) == 1.0 within [clip_min, clip_max].
    for (int64_t b0 = 0; b0 < dim; b0 += rb) {
        double ls = 0.0;
        for (int64_t c = 0; c < rb; ++c) ls += std::log(std::max(p64[(size_t) (b0 + c)], 1e-12));
        const double inv_gm = std::exp(-ls / (double) rb);
        double ls2 = 0.0;
        for (int64_t c = 0; c < rb; ++c) {
            p64[(size_t) (b0 + c)] = std::clamp(p64[(size_t) (b0 + c)] * inv_gm, clip_min, clip_max);
            ls2 += std::log(std::max(p64[(size_t) (b0 + c)], 1e-12));
        }
        const double inv_gm2 = std::exp(-ls2 / (double) rb);
        for (int64_t c = 0; c < rb; ++c) {
            const double v = p64[(size_t) (b0 + c)] * inv_gm2;
            pis[(size_t) (b0 + c)] = std::isfinite(v) && v > 0.0 ? (float) v : 1.0f;
        }
    }
    return pis;
}

bool amp_compute_fold_plan(
        const std::string & in_gguf_path,
        struct gguf_context * gf_in,
        struct ggml_context * ggml_in,
        const AmpCalReader * cal_reader,
        const AmpTopology & topology,
        const std::unordered_map<std::string, ggml_type> & target_types,
        const AmpFoldOptions & opts,
        AmpFoldPlan & out,
        std::string * err) {
    out = AmpFoldPlan{};
    fold_hess_cache_reset();
    if (!gf_in || !ggml_in) {
        if (err) *err = "null gguf/ggml context in amp_compute_fold_plan";
        return false;
    }

    std::ifstream fin(std::filesystem::path(in_gguf_path), std::ios::binary);
    if (!fin) {
        if (err) *err = "cannot open '" + in_gguf_path + "' for folding";
        return false;
    }
    const size_t data_off_in = gguf_get_data_offset(gf_in);

    auto find_tid = [&](const std::string & name) -> int64_t {
        return gguf_find_tensor(gf_in, name.c_str());
    };
    auto is_quantized_target = [&](const std::string & name, const ggml_tensor * t) -> bool {
        auto it = target_types.find(name);
        if (it == target_types.end()) return false;
        return it->second != t->type && it->second != GGML_TYPE_COUNT;
    };

    PortableRng rng(20261205ULL);

    // ---------------------------------------------------------------------------------------------
    // 1. Shared RMSNorm -> Consumer Linears (PIS)
    // ---------------------------------------------------------------------------------------------
    if (opts.fold_pis) {
        for (const auto & pg : topology.pis_groups) {
            const int64_t norm_tid = find_tid(pg.norm_name);
            if (norm_tid < 0) continue;
            const ggml_tensor * norm_t = ggml_get_tensor(ggml_in, pg.norm_name.c_str());
            if (!norm_t || !is_float_source_type(norm_t->type)) continue;
            const int64_t K = norm_t->ne[0];
            if (K <= 0 || (K % 128) != 0) continue;

            // Validate ALL consumers exist, match K, aren't embeddings (tied lm_head!), aren't already claimed, and at least one is quantized.
            bool ok_group = true;
            bool any_quant = false;
            for (const auto & cn : pg.consumer_names) {
                const int64_t ctid = find_tid(cn);
                if (ctid < 0) { ok_group = false; break; }
                const ggml_tensor * ct = ggml_get_tensor(ggml_in, cn.c_str());
                if (!ct || ct->ne[0] != K || out.col_div_by_tensor.count(cn)) {
                    ok_group = false; break;
                }
                if (amp_classify_tensor_role(cn, ct->ne[0], ct->ne[1], ct->ne[2]) & AMP_ROLE_EMBED) {
                    ok_group = false; break;
                }
                if (!is_float_source_type(ct->type) && !is_quantized_target(cn, ct)) {
                    ok_group = false; break;
                }
                if (is_quantized_target(cn, ct)) any_quant = true;
            }
            if (!ok_group || !any_quant) continue;

            // Pool column squared L2 norms across all consumers in the group (streaming chunked rows).
            std::vector<double> col_sq((size_t) K, 0.0);
            std::vector<float> buf;
            for (const auto & cn : pg.consumer_names) {
                const int64_t ctid = find_tid(cn);
                const ggml_tensor * ct = ggml_get_tensor(ggml_in, cn.c_str());
                const int64_t M_tot = ct->ne[1] * ct->ne[2];
                for (int64_t r0 = 0; r0 < M_tot; r0 += 4096) {
                    const int64_t nr = std::min<int64_t>(4096, M_tot - r0);
                    if (!read_gguf_tensor_f32_slice(fin, data_off_in, gf_in, ct, ctid, r0, nr, buf)) {
                        if (err) *err = "failed reading consumer '" + cn + "' during PIS fold";
                        return false;
                    }
                    for (int64_t r = 0; r < nr; ++r) {
                        const float * wr = buf.data() + (size_t) r * (size_t) K;
                        for (int64_t c = 0; c < K; ++c) {
                            const double v = (double) wr[c];
                            col_sq[(size_t) c] += v * v;
                        }
                    }
                }
            }

            std::vector<double> h_diag;
            const bool has_h = load_cal_diag_for_tensor(cal_reader, pg.consumer_names.front(), K, -1, h_diag);
            const std::vector<float> pis = amp_compute_balanced_pis(col_sq, has_h ? &h_diag : nullptr, K, 0, 0.1, 10.0);

            std::vector<float> norm_f32;
            if (!read_gguf_tensor_f32_slice(fin, data_off_in, gf_in, norm_t, norm_tid, 0, 1, norm_f32)) {
                if (err) *err = "failed reading norm '" + pg.norm_name + "'";
                return false;
            }
            std::vector<float> norm_new((size_t) K);
            std::vector<float> pis_eff = pis;
            bool finite_ok = true;
            for (int64_t c = 0; c < K; ++c) {
                const float raw_n = norm_f32[(size_t) c] * pis[(size_t) c];
                if (!std::isfinite(raw_n)) { finite_ok = false; break; }
                // Quantize stored norm to exact destination dtype (BF16/F16) and compute exact p_eff = round(g*p)/g!
                float stored_n = raw_n;
                if (norm_t->type == GGML_TYPE_BF16) {
                    ggml_bf16_t b = ggml_fp32_to_bf16(raw_n);
                    stored_n = ggml_bf16_to_fp32(b);
                } else if (norm_t->type == GGML_TYPE_F16) {
                    ggml_fp16_t h = ggml_fp32_to_fp16(raw_n);
                    stored_n = ggml_fp16_to_fp32(h);
                }
                norm_new[(size_t) c] = stored_n;
                if (std::abs(norm_f32[(size_t) c]) > 1e-12f && std::abs(stored_n) > 1e-12f) {
                    const float pe = stored_n / norm_f32[(size_t) c];
                    if (std::isfinite(pe) && pe > 0.05f && pe < 20.0f) {
                        pis_eff[(size_t) c] = pe;
                    }
                }
            }
            if (!finite_ok) continue;

            // Algebraic invariance check on first consumer's first 16 rows with random probe vector x.
            if (opts.verify_invar) {
                const int64_t ctid = find_tid(pg.consumer_names.front());
                const ggml_tensor * ct = ggml_get_tensor(ggml_in, pg.consumer_names.front().c_str());
                const int64_t nr = std::min<int64_t>(16, ct->ne[1]);
                std::vector<float> w_sub;
                if (read_gguf_tensor_f32_slice(fin, data_off_in, gf_in, ct, ctid, 0, nr, w_sub)) {
                    std::vector<double> x((size_t) K);
                    for (int64_t c = 0; c < K; ++c) x[(size_t) c] = (double) rng.next_normal_f32();
                    double num = 0.0, den = 0.0;
                    for (int64_t r = 0; r < nr; ++r) {
                        double y_orig = 0.0, y_fold = 0.0;
                        const float * wr = w_sub.data() + (size_t) r * (size_t) K;
                        for (int64_t c = 0; c < K; ++c) {
                            const double xc = x[(size_t) c];
                            y_orig += (double) wr[c] * ((double) norm_f32[(size_t) c] * xc);
                            y_fold += ((double) wr[c] / (double) pis_eff[(size_t) c]) * ((double) norm_new[(size_t) c] * xc);
                        }
                        const double d = y_orig - y_fold;
                        num += d * d;
                        den += y_orig * y_orig;
                    }
                    const double rel_err = std::sqrt(num / std::max(den, 1e-30));
                    out.max_invariance_err = std::max(out.max_invariance_err, rel_err);
                    if (!std::isfinite(rel_err) || rel_err > 1e-4) {
                        if (err) *err = "PIS invariance check failed on '" + pg.norm_name + "'";
                        return false;
                    }
                }
            }

            out.norm_overrides_f32[pg.norm_name] = std::move(norm_new);
            for (const auto & cn : pg.consumer_names) {
                out.col_div_by_tensor[cn] = pis_eff;
            }
            ++out.n_pis_folded;
        }
    }

    // ---------------------------------------------------------------------------------------------
    // 2. Unbiased SwiGLU ffn_up -> ffn_down (works for both dense 2D and MoE 3D _exps!)
    // ---------------------------------------------------------------------------------------------
    if (opts.fold_swiglu) {
        for (const auto & sw : topology.swiglu_triplets) {
            if (sw.up_has_bias) continue;
            const int64_t up_tid = find_tid(sw.up_name);
            const int64_t dn_tid = find_tid(sw.down_name);
            if (up_tid < 0 || dn_tid < 0) continue;

            const ggml_tensor * ut = ggml_get_tensor(ggml_in, sw.up_name.c_str());
            const ggml_tensor * dt = ggml_get_tensor(ggml_in, sw.down_name.c_str());
            if (!ut || !dt) continue;
            const int64_t n_ff = dt->ne[0];
            const int64_t E    = dt->ne[2];
            if (ut->ne[1] != n_ff || ut->ne[2] != E || (n_ff % 128) != 0) continue;
            if (out.row_mul_by_tensor.count(sw.up_name) || out.col_div_by_tensor.count(sw.down_name)) continue;
            if (!is_quantized_target(sw.down_name, dt) && !is_quantized_target(sw.up_name, ut)) continue;

            std::vector<float> p_all((size_t) E * (size_t) n_ff, 1.0f);
            std::vector<float> up_slice, dn_slice;
            for (int64_t e = 0; e < E; ++e) {
                const int64_t K_up = ut->ne[0];
                const int64_t M_dn = dt->ne[1];
                if (!read_gguf_tensor_f32_slice(fin, data_off_in, gf_in, ut, up_tid, e * n_ff, n_ff, up_slice) ||
                    !read_gguf_tensor_f32_slice(fin, data_off_in, gf_in, dt, dn_tid, e * M_dn, M_dn, dn_slice)) {
                    if (err) *err = "failed reading SwiGLU pair '" + sw.up_name + "' / '" + sw.down_name + "'";
                    return false;
                }

                std::vector<double> dn_col_sq((size_t) n_ff, 0.0);
                for (int64_t r = 0; r < M_dn; ++r) {
                    const float * wr = dn_slice.data() + (size_t) r * (size_t) n_ff;
                    for (int64_t c = 0; c < n_ff; ++c) {
                        const double v = (double) wr[c];
                        dn_col_sq[(size_t) c] += v * v;
                    }
                }
                std::vector<double> up_row_sq((size_t) n_ff, 0.0);
                for (int64_t r = 0; r < n_ff; ++r) {
                    const float * wr = up_slice.data() + (size_t) r * (size_t) K_up;
                    double s2 = 0.0;
                    for (int64_t c = 0; c < K_up; ++c) {
                        const double v = (double) wr[c];
                        s2 += v * v;
                    }
                    up_row_sq[(size_t) r] = s2 / (double) std::max<int64_t>(1, K_up);
                }
                std::vector<double> tmp_med = up_row_sq;
                std::nth_element(tmp_med.begin(), tmp_med.begin() + (size_t) (n_ff / 2), tmp_med.end());
                const double up_med = tmp_med[(size_t) (n_ff / 2)] + 1e-18;

                std::vector<double> A_eff((size_t) n_ff, 0.0);
                for (int64_t c = 0; c < n_ff; ++c) {
                    A_eff[(size_t) c] = dn_col_sq[(size_t) c] * std::sqrt(up_med / std::max(up_row_sq[(size_t) c], 1e-18));
                }

                std::vector<double> h_diag;
                const bool has_h = load_cal_diag_for_tensor(cal_reader, sw.down_name, n_ff, (E > 1 ? e : -1), h_diag);
                const std::vector<float> pe = amp_compute_balanced_pis(A_eff, has_h ? &h_diag : nullptr, n_ff, 0, 0.2, 5.0);
                std::memcpy(p_all.data() + (size_t) e * (size_t) n_ff, pe.data(), (size_t) n_ff * sizeof(float));
            }

            out.row_mul_by_tensor[sw.up_name]   = p_all;
            out.col_div_by_tensor[sw.down_name] = std::move(p_all);
            ++out.n_swiglu_folded;
        }
    }

    // ---------------------------------------------------------------------------------------------
    // 3. Per-Head Norm -> Consumer Linear (e.g. GDN ssm_norm -> ssm_out)
    // ---------------------------------------------------------------------------------------------
    if (opts.fold_head_norm) {
        for (const auto & hf : topology.head_norm_folds) {
            const int64_t norm_tid = find_tid(hf.norm_name);
            const int64_t cons_tid = find_tid(hf.consumer_name);
            if (norm_tid < 0 || cons_tid < 0) continue;
            const ggml_tensor * nt = ggml_get_tensor(ggml_in, hf.norm_name.c_str());
            const ggml_tensor * ct = ggml_get_tensor(ggml_in, hf.consumer_name.c_str());
            if (!nt || !ct || !is_float_source_type(nt->type)) continue;
            if (out.norm_overrides_f32.count(hf.norm_name) || out.col_div_by_tensor.count(hf.consumer_name)) continue;
            if (!is_quantized_target(hf.consumer_name, ct)) continue;

            const int64_t hd = hf.head_dim;
            const int64_t K  = ct->ne[0];
            if (hd <= 0 || K <= hd || (K % hd) != 0 || nt->ne[0] != hd || nt->ne[1] != 1 || nt->ne[2] != 1) continue;
            const int64_t n_heads = K / hd;

            std::vector<double> A_pool((size_t) hd, 0.0);
            std::vector<float> buf;
            const int64_t M_tot = ct->ne[1] * ct->ne[2];
            for (int64_t r0 = 0; r0 < M_tot; r0 += 4096) {
                const int64_t nr = std::min<int64_t>(4096, M_tot - r0);
                if (!read_gguf_tensor_f32_slice(fin, data_off_in, gf_in, ct, cons_tid, r0, nr, buf)) return false;
                for (int64_t r = 0; r < nr; ++r) {
                    const float * wr = buf.data() + (size_t) r * (size_t) K;
                    for (int64_t h = 0; h < n_heads; ++h) {
                        for (int64_t d = 0; d < hd; ++d) {
                            const double v = (double) wr[h * hd + d];
                            A_pool[(size_t) d] += v * v;
                        }
                    }
                }
            }

            std::vector<double> h_diag_full, H_pool((size_t) hd, 0.0);
            const bool has_h = load_cal_diag_for_tensor(cal_reader, hf.consumer_name, K, -1, h_diag_full);
            if (has_h) {
                for (int64_t h = 0; h < n_heads; ++h) {
                    for (int64_t d = 0; d < hd; ++d) {
                        H_pool[(size_t) d] += std::max(0.0, h_diag_full[(size_t) (h * hd + d)]);
                    }
                }
            }
            const std::vector<float> p_head = amp_compute_balanced_pis(A_pool, has_h ? &H_pool : nullptr, hd, hd, 0.1, 10.0);

            std::vector<float> norm_f32;
            if (!read_gguf_tensor_f32_slice(fin, data_off_in, gf_in, nt, norm_tid, 0, 1, norm_f32)) return false;
            for (int64_t d = 0; d < hd; ++d) norm_f32[(size_t) d] *= p_head[(size_t) d];

            std::vector<float> p_rep((size_t) K);
            for (int64_t h = 0; h < n_heads; ++h) {
                std::memcpy(p_rep.data() + (size_t) h * (size_t) hd, p_head.data(), (size_t) hd * sizeof(float));
            }
            out.norm_overrides_f32[hf.norm_name] = std::move(norm_f32);
            out.col_div_by_tensor[hf.consumer_name] = std::move(p_rep);
            ++out.n_head_norm_folded;
        }
    }

    return true;
}

void amp_apply_fold_to_slice(
        const AmpFoldPlan & plan,
        const std::string & tensor_name,
        int64_t expert_idx,
        int64_t M,
        int64_t K,
        float * W_f32,
        double * H_full_f64_opt,
        double * h_diag_f64_opt) {
    if (!W_f32 || M <= 0 || K <= 0) return;

    auto cit = plan.col_div_by_tensor.find(tensor_name);
    if (cit != plan.col_div_by_tensor.end()) {
        const auto & pv = cit->second;
        const size_t off = (expert_idx >= 0 && pv.size() >= (size_t) (expert_idx + 1) * (size_t) K)
            ? (size_t) expert_idx * (size_t) K
            : 0u;
        if (off + (size_t) K <= pv.size()) {
            const float * p = pv.data() + off;
            for (int64_t r = 0; r < M; ++r) {
                float * wr = W_f32 + (size_t) r * (size_t) K;
                for (int64_t c = 0; c < K; ++c) wr[c] /= p[c];
            }
            if (H_full_f64_opt) {
                for (int64_t r = 0; r < K; ++r) {
                    const double pr = (double) p[r];
                    double * hr = H_full_f64_opt + (size_t) r * (size_t) K;
                    for (int64_t c = 0; c < K; ++c) hr[c] *= pr * (double) p[c];
                }
            }
            if (h_diag_f64_opt) {
                for (int64_t c = 0; c < K; ++c) {
                    const double pc = (double) p[c];
                    h_diag_f64_opt[c] *= pc * pc;
                }
            }
        }
    }

    auto rit = plan.row_mul_by_tensor.find(tensor_name);
    if (rit != plan.row_mul_by_tensor.end()) {
        const auto & pv = rit->second;
        const size_t off = (expert_idx >= 0 && pv.size() >= (size_t) (expert_idx + 1) * (size_t) M)
            ? (size_t) expert_idx * (size_t) M
            : 0u;
        if (off + (size_t) M <= pv.size()) {
            const float * p = pv.data() + off;
            for (int64_t r = 0; r < M; ++r) {
                const float pr = p[r];
                float * wr = W_f32 + (size_t) r * (size_t) K;
                for (int64_t c = 0; c < K; ++c) wr[c] *= pr;
            }
        }
    }
}

} // namespace amp
