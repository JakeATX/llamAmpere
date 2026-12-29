#include "amp_fold.h"
#include "amp_portability.h"
#include "amp_yaqa.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace amp {

namespace {

static bool read_gguf_tensor_f32_slice(
        std::vector<std::ifstream> & fins,
        size_t data_off_in,
        const AmpGgufShardMap * shard_map_opt,
        struct gguf_context * gf_in,
        const ggml_tensor * t,
        int64_t tid,
        int64_t row_start,
        int64_t n_rows,
        std::vector<float> & out_f32) {
    const int64_t K = t->ne[0];
    const size_t row_bytes = ggml_row_size(t->type, K);
    size_t shard_idx = 0;
    uint64_t base_off = (uint64_t) data_off_in + (uint64_t) gguf_get_tensor_offset(gf_in, tid);
    if (shard_map_opt && !shard_map_opt->tensor_loc.empty()) {
        const char * tname = gguf_get_tensor_name(gf_in, tid);
        auto it = tname ? shard_map_opt->tensor_loc.find(tname) : shard_map_opt->tensor_loc.end();
        if (it == shard_map_opt->tensor_loc.end()) return false;
        shard_idx = (size_t) it->second.shard_idx;
        base_off  = it->second.file_off;
    }
    if (shard_idx >= fins.size()) return false;
    std::ifstream & fin = fins[shard_idx];
    const uint64_t off = base_off + (uint64_t) row_start * (uint64_t) row_bytes;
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

// The consumer must invert the scale actually representable in the stored norm.
static bool fold_norm_scales(ggml_type type, std::vector<float> & norm, std::vector<float> & scales) {
    if (norm.size() != scales.size()) return false;
    for (size_t i = 0; i < norm.size(); ++i) {
        if (!std::isfinite(norm[i])) return false;
        float stored = norm[i] * scales[i];
        if (type == GGML_TYPE_BF16) {
            stored = ggml_bf16_to_fp32(ggml_fp32_to_bf16(stored));
        } else if (type == GGML_TYPE_F16) {
            stored = ggml_fp16_to_fp32(ggml_fp32_to_fp16(stored));
        }
        const float effective = norm[i] == 0.0f ? 1.0f : stored / norm[i];
        if (!std::isfinite(stored) || !(effective > 0.05f && effective < 20.0f)) {
            scales[i] = 1.0f;
            continue;
        }
        norm[i] = stored;
        scales[i] = effective;
    }
    return true;
}

static bool is_dequantizable_weight_type(ggml_type tt) {
    if (is_float_source_type(tt)) return true;
    const auto * tr = ggml_get_type_traits(tt);
    return tr != nullptr && tr->to_float != nullptr;
}

// Single-entry cache of the most recently loaded Hessian group. The MoE SwiGLU fold asks for the
// same ffn_down group once per expert (256x per layer); without the cache every call re-reads and
// re-verifies the whole group from the .ampcal. Reset at the start of every fold plan.
static struct {
    const AmpCalReader * reader = nullptr;
    uint32_t             gid    = UINT32_MAX;
    AmpHessGroupData     data;
} s_fold_hess_cache;

static struct {
    const AmpYaqaReader * reader = nullptr;
    std::string           name;
    AmpYaqaFactor         factor;
    bool                  valid  = false;
} s_fold_yaqa_cache;

static void fold_hess_cache_reset() {
    s_fold_hess_cache.reader = nullptr;
    s_fold_hess_cache.gid    = UINT32_MAX;
    s_fold_hess_cache.data   = AmpHessGroupData{};
    s_fold_yaqa_cache.reader = nullptr;
    s_fold_yaqa_cache.name.clear();
    s_fold_yaqa_cache.factor = AmpYaqaFactor{};
    s_fold_yaqa_cache.valid  = false;
}

static bool load_yaqa_row_weights_for_tensor(
        const AmpYaqaReader * yaqa_reader,
        const std::string & tensor_name,
        int64_t M,
        int64_t expert_idx,
        std::vector<double> & row_w_out) {
    row_w_out.clear();
    if (!yaqa_reader || M <= 0 || !yaqa_reader->has_tensor(tensor_name)) return false;
    if (const char * e = std::getenv("AMP_YAQA_FOLD")) {
        if (std::atoi(e) == 0) return false; // fold planning ignores YAQA
    }

    if (s_fold_yaqa_cache.reader != yaqa_reader || s_fold_yaqa_cache.name != tensor_name) {
        AmpYaqaFactor yf;
        s_fold_yaqa_cache.reader = yaqa_reader;
        s_fold_yaqa_cache.name   = tensor_name;
        s_fold_yaqa_cache.valid  = yaqa_reader->load_factor(tensor_name, yf);
        s_fold_yaqa_cache.factor = std::move(yf);
    }
    if (!s_fold_yaqa_cache.valid) return false;
    const AmpYaqaFactor & f = s_fold_yaqa_cache.factor;
    if (f.M != M) return false;

    row_w_out.assign((size_t) M, 0.0);
    if (f.a_is_moe_diag) {
        if (f.E <= 0 || (int64_t) f.A_triu_f32.size() < f.E * M) {
            row_w_out.clear();
            return false;
        }
        if (expert_idx >= f.E) {
            row_w_out.clear();
            return false;
        }
        if (expert_idx >= 0) {
            const float * src = f.A_triu_f32.data() + (size_t) expert_idx * (size_t) M;
            for (int64_t r = 0; r < M; ++r) {
                row_w_out[(size_t) r] = std::isfinite(src[(size_t) r]) ? std::max(0.0, (double) src[(size_t) r]) : 0.0;
            }
        } else {
            const double inv_e = 1.0 / (double) f.E;
            for (int64_t e = 0; e < f.E; ++e) {
                const float * src = f.A_triu_f32.data() + (size_t) e * (size_t) M;
                for (int64_t r = 0; r < M; ++r) {
                    if (std::isfinite(src[(size_t) r])) row_w_out[(size_t) r] += std::max(0.0, (double) src[(size_t) r]) * inv_e;
                }
            }
        }
    } else if (f.a_is_diag) {
        if ((int64_t) f.A_triu_f32.size() < M) {
            row_w_out.clear();
            return false;
        }
        for (int64_t r = 0; r < M; ++r) {
            row_w_out[(size_t) r] = std::isfinite(f.A_triu_f32[(size_t) r]) ? std::max(0.0, (double) f.A_triu_f32[(size_t) r]) : 0.0;
        }
    } else {
        const size_t n_tri = (size_t) M * (size_t) (M + 1) / 2u;
        if (f.A_triu_f32.size() < n_tri) {
            row_w_out.clear();
            return false;
        }
        size_t pos = 0;
        for (int64_t r = 0; r < M; ++r) {
            const float v = f.A_triu_f32[pos];
            row_w_out[(size_t) r] = std::isfinite(v) ? std::max(0.0, (double) v) : 0.0;
            pos += (size_t) (M - r);
        }
    }

    // Fold planning uses the same convex-shrunk output weights as the encoder (mean 1 when the shrink is off).
    if (!amp_shrink_output_diag_weights(row_w_out.data(), M, nullptr, amp_output_shrink_cfg_from_env())) {
        row_w_out.clear();
        return false;
    }
    return true;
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
        std::string herr;
        if (!cal_reader->load_hess_group(gid, loaded, &herr)) {
            fprintf(stderr, "[amp-fold] WARNING: failed to load Hessian group %u for '%s': %s\n",
                    gid, tensor_name.c_str(), herr.c_str());
            fold_hess_cache_reset();
            return false;
        }
        s_fold_hess_cache.data   = std::move(loaded);
        s_fold_hess_cache.reader = cal_reader;
        s_fold_hess_cache.gid    = gid;
    }
    const AmpHessGroupData & g = s_fold_hess_cache.data;
    if (g.K != K) return false;
    return AmpCalReader::reconstruct_slice_diag(g, expert_idx, diag_out);
}

} // namespace

static bool shrink_env_double(const char * name, double lo, double hi, double & out) {
    const char * e = std::getenv(name);
    if (!e || !e[0]) return false;
    char * end = nullptr;
    const double v = std::strtod(e, &end);
    if (end == e || !std::isfinite(v)) return false;
    out = std::clamp(v, lo, hi);
    return true;
}

AmpOutputShrinkCfg amp_output_shrink_cfg_from_env() {
    AmpOutputShrinkCfg cfg;
    if (const char * e = std::getenv("AMP_YAQA_CONVEX_SHRINK")) {
        if (e[0]) cfg.on = std::atoi(e) != 0;
    }
    (void) shrink_env_double("AMP_YAQA_RHO_MAX", 0.0, 1.0, cfg.rho_max);
    (void) shrink_env_double("AMP_YAQA_RHO", 0.0, 1.0, cfg.rho_override);
    (void) shrink_env_double("AMP_YAQA_PR_TARGET", 0.01, 0.95, cfg.pr_target);
    (void) shrink_env_double("AMP_YAQA_DIAG_CAP", 1.5, 1000.0, cfg.diag_cap);
    return cfg;
}

std::string amp_output_shrink_tag() {
    const AmpOutputShrinkCfg cfg = amp_output_shrink_cfg_from_env();
    if (!cfg.on) return "oshrink-v1:off";
    char buf[192];
    snprintf(buf, sizeof(buf), "oshrink-v1:rho_max=%.17g;rho=%.17g;pr=%.17g;cap=%.17g",
             cfg.rho_max, cfg.rho_override, cfg.pr_target, cfg.diag_cap);
    return std::string(buf);
}

// amp_matrix_participation_ratio is defined in amp_cal_format.cpp.

double amp_compute_convex_rho(double pr, int64_t M, const AmpOutputShrinkCfg & cfg) {
    if (!cfg.on) return 1.0;
    if (cfg.rho_override >= 0.0) return std::clamp(cfg.rho_override, 0.0, 1.0);
    if (M <= 1) return std::clamp(cfg.rho_max, 0.0, 1.0);
    const double inv_m = 1.0 / (double) M;
    const double num = std::max(0.0, 1.0 / (cfg.pr_target * (double) M) - inv_m);
    const double den = std::max(1e-12, 1.0 / std::max(pr, 1.0) - inv_m);
    const double rho = std::sqrt(num / den);
    return std::clamp(std::isfinite(rho) ? rho : cfg.rho_max, 0.0, std::clamp(cfg.rho_max, 0.0, 1.0));
}

double amp_shrink_output_hessian_full(
        double * A,
        int64_t M,
        const AmpOutputShrinkCfg & cfg,
        double * pr_raw_out,
        double * pr_shrunk_out) {
    if (!A || M <= 0) return -1.0;
    double tr = 0.0;
    for (int64_t i = 0; i < M; ++i) tr += A[(size_t) i * (size_t) M + (size_t) i];
    const double mean_d = tr / (double) M;
    if (!(mean_d > 1e-30) || !std::isfinite(mean_d)) return -1.0;
    const double inv = 1.0 / mean_d;
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = i; j < M; ++j) {
            const double v = 0.5 * (A[(size_t) i * (size_t) M + (size_t) j] + A[(size_t) j * (size_t) M + (size_t) i]) * inv;
            A[(size_t) i * (size_t) M + (size_t) j] = v;
            A[(size_t) j * (size_t) M + (size_t) i] = v;
        }
    }
    const double pr_raw = amp_matrix_participation_ratio(A, M);
    const double rho = amp_compute_convex_rho(pr_raw, M, cfg);
    if (rho < 1.0) {
        for (int64_t i = 0; i < M; ++i) {
            double * ai = A + (size_t) i * (size_t) M;
            for (int64_t j = 0; j < M; ++j) ai[j] *= rho;
            ai[i] += 1.0 - rho;
        }
    }
    if (pr_raw_out) *pr_raw_out = pr_raw;
    if (pr_shrunk_out) *pr_shrunk_out = (rho < 1.0) ? amp_matrix_participation_ratio(A, M) : pr_raw;
    return rho;
}

bool amp_shrink_output_diag_weights(
        double * fis,
        int64_t M,
        const float * row_mul_opt,
        const AmpOutputShrinkCfg & cfg,
        double * rho_out,
        double * pr_out) {
    if (!fis || M <= 0) return false;
    auto renorm = [&](std::vector<double> & v) -> bool {
        double sum = 0.0;
        for (double x : v) sum += x;
        const double mean = sum / (double) M;
        if (!(mean > 1e-30) || !std::isfinite(mean)) return false;
        const double inv = 1.0 / mean;
        for (double & x : v) x *= inv;
        return true;
    };
    std::vector<double> a((size_t) M);
    for (int64_t r = 0; r < M; ++r) a[(size_t) r] = std::isfinite(fis[r]) ? std::max(0.0, fis[r]) : 0.0;
    if (!renorm(a)) return false;
    double rho = 1.0;
    double pr  = (double) M;
    if (cfg.on) {
        // Water-fill cap at mean 1: capped rows sit at diag_cap, the rest are rescaled to keep the mean, repeated until
        // no rescaled row crosses the cap (diag_cap > 1, so at least one row stays uncapped).
        std::vector<char> at_cap((size_t) M, 0);
        for (int64_t it = 0; it < M && cfg.diag_cap > 1.0; ++it) {
            bool grew = false;
            for (int64_t r = 0; r < M; ++r) {
                if (!at_cap[(size_t) r] && a[(size_t) r] > cfg.diag_cap) { at_cap[(size_t) r] = 1; grew = true; }
            }
            if (!grew) break;
            int64_t n_cap = 0;
            double free_sum = 0.0;
            for (int64_t r = 0; r < M; ++r) {
                if (at_cap[(size_t) r]) ++n_cap; else free_sum += a[(size_t) r];
            }
            const double free_mass = (double) M - cfg.diag_cap * (double) n_cap;
            const int64_t n_free = M - n_cap;
            for (int64_t r = 0; r < M; ++r) {
                double & x = a[(size_t) r];
                if (at_cap[(size_t) r]) x = cfg.diag_cap;
                else x = (free_sum > 0.0) ? x * (free_mass / free_sum) : free_mass / (double) n_free;
            }
        }
        double sq = 0.0;
        for (double x : a) sq += x * x;
        pr  = (sq > 0.0) ? std::clamp((double) M * (double) M / sq, 1.0, (double) M) : (double) M;
        rho = amp_compute_convex_rho(pr, M, cfg);
        for (double & x : a) x = (1.0 - rho) + rho * x;
    }
    if (row_mul_opt) {
        for (int64_t r = 0; r < M; ++r) {
            const double p = (double) row_mul_opt[r];
            double f = (std::isfinite(p) && p != 0.0) ? 1.0 / (p * p) : 1.0;
            if (!(f >= 1e-3 && f <= 1000.0)) f = std::isfinite(f) ? std::clamp(f, 1e-3, 1000.0) : 1.0;
            a[(size_t) r] *= f;
        }
    }
    if (!renorm(a)) return false;
    for (int64_t r = 0; r < M; ++r) fis[r] = a[(size_t) r];
    if (rho_out) *rho_out = rho;
    if (pr_out) *pr_out = pr;
    return true;
}

std::vector<float> amp_compute_balanced_pis(
        const std::vector<double> & col_sq,
        const std::vector<double> * h_diag_opt,
        int64_t dim,
        int64_t block_size,
        double clip_min,
        double clip_max) {
    if (dim <= 0) return {};
    std::vector<float> pis((size_t) dim, 1.0f);
    if ((int64_t) col_sq.size() != dim) return pis;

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

    std::vector<double> x64((size_t) dim, 0.0);
    for (int64_t c = 0; c < dim; ++c) {
        const double a = std::max(0.0, col_sq[(size_t) c]);
        x64[(size_t) c] = 0.25 * std::log((a + 1e-18) / (hi[(size_t) c] + eps));
    }

    const double c_lo = std::max(clip_min, 1e-6);
    const double c_hi = std::max(c_lo, clip_max);
    const double log_lo = std::log(c_lo);
    const double log_hi = std::log(c_hi);

    // Exact monotonic log-space bisection: finds gamma per Hadamard block such that
    // sum_{c in blk} clamp(x[c] - gamma, log_lo, log_hi) == 0,
    // guaranteeing BOTH geometric-mean == 1.0 AND strict membership inside [clip_min, clip_max].
    for (int64_t b0 = 0; b0 < dim; b0 += rb) {
        double x_min = x64[(size_t) b0], x_max = x64[(size_t) b0];
        for (int64_t c = 1; c < rb; ++c) {
            x_min = std::min(x_min, x64[(size_t) (b0 + c)]);
            x_max = std::max(x_max, x64[(size_t) (b0 + c)]);
        }
        double g_lo = x_min - log_hi - 1.0;
        double g_hi = x_max - log_lo + 1.0;
        if (log_lo <= 0.0 && log_hi >= 0.0) {
            for (int it = 0; it < 64; ++it) {
                const double g_mid = 0.5 * (g_lo + g_hi);
                double sum = 0.0;
                for (int64_t c = 0; c < rb; ++c) {
                    sum += std::clamp(x64[(size_t) (b0 + c)] - g_mid, log_lo, log_hi);
                }
                if (sum > 0.0) g_lo = g_mid;
                else           g_hi = g_mid;
            }
        }
        const double gamma = 0.5 * (g_lo + g_hi);
        for (int64_t c = 0; c < rb; ++c) {
            const double lv = std::clamp(x64[(size_t) (b0 + c)] - gamma, log_lo, log_hi);
            const double v  = std::exp(lv);
            pis[(size_t) (b0 + c)] = (std::isfinite(v) && v > 0.0) ? (float) v : 1.0f;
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
        std::string * err,
        const AmpYaqaReader * yaqa_reader_opt,
        const AmpGgufShardMap * shard_map_opt) {
    out = AmpFoldPlan{};
    fold_hess_cache_reset();
    if (!gf_in || !ggml_in) {
        if (err) *err = "null gguf/ggml context in amp_compute_fold_plan";
        return false;
    }

    std::vector<std::ifstream> fins;
    if (shard_map_opt && !shard_map_opt->shard_paths.empty()) {
        fins.resize(shard_map_opt->shard_paths.size());
        for (size_t s = 0; s < shard_map_opt->shard_paths.size(); ++s) {
            fins[s].open(std::filesystem::path(shard_map_opt->shard_paths[s]), std::ios::binary);
            if (!fins[s]) {
                if (err) *err = "cannot open shard '" + shard_map_opt->shard_paths[s] + "' for folding";
                return false;
            }
        }
    } else {
        fins.resize(1);
        fins[0].open(std::filesystem::path(in_gguf_path), std::ios::binary);
        if (!fins[0]) {
            if (err) *err = "cannot open '" + in_gguf_path + "' for folding";
            return false;
        }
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
            if (norm_tid < 0 || pg.consumer_names.empty() || out.norm_overrides_f32.count(pg.norm_name)) continue;
            const ggml_tensor * norm_t = ggml_get_tensor(ggml_in, pg.norm_name.c_str());
            if (!norm_t || !is_float_source_type(norm_t->type) || ggml_nrows(norm_t) != 1) continue;
            const int64_t K = norm_t->ne[0];
            if (K <= 0 || (K % 128) != 0) continue;

            // Validate ALL consumers exist, match K, aren't embeddings (tied lm_head!), aren't already claimed, and at least one is quantized.
            bool ok_group = true;
            bool any_quant = false;
            for (const auto & cn : pg.consumer_names) {
                const int64_t ctid = find_tid(cn);
                if (ctid < 0) { ok_group = false; break; }
                const ggml_tensor * ct = ggml_get_tensor(ggml_in, cn.c_str());
                if (!ct || ct->ne[0] != K || ct->ne[3] != 1 || out.col_div_by_tensor.count(cn)) {
                    ok_group = false; break;
                }
                if (amp_classify_tensor_role(cn, ct->ne[0], ct->ne[1], ct->ne[2]) & AMP_ROLE_EMBED) {
                    ok_group = false; break;
                }
                if (!is_dequantizable_weight_type(ct->type)) {
                    ok_group = false; break;
                }
                if (!is_float_source_type(ct->type) && !is_quantized_target(cn, ct)) {
                    ok_group = false; break;
                }
                if (is_quantized_target(cn, ct)) any_quant = true;
            }
            if (!ok_group || !any_quant) continue;

            // Pool column squared L2 norms across all consumers (weighted by YAQA diag(H_out) when present).
            std::vector<double> col_sq((size_t) K, 0.0);
            std::vector<float> buf;
            std::vector<double> h_o;
            for (const auto & cn : pg.consumer_names) {
                const int64_t ctid = find_tid(cn);
                const ggml_tensor * ct = ggml_get_tensor(ggml_in, cn.c_str());
                const int64_t M_slice = ct->ne[1];
                const int64_t E_slice = std::max<int64_t>(1, ct->ne[2]);
                const int64_t M_tot = M_slice * E_slice;
                int64_t cur_ex = -1;
                bool has_ho = false;
                if (E_slice == 1) {
                    has_ho = load_yaqa_row_weights_for_tensor(yaqa_reader_opt, cn, M_slice, -1, h_o);
                }
                for (int64_t r0 = 0; r0 < M_tot; r0 += 4096) {
                    const int64_t nr = std::min<int64_t>(4096, M_tot - r0);
                    if (!read_gguf_tensor_f32_slice(fins, data_off_in, shard_map_opt, gf_in, ct, ctid, r0, nr, buf)) {
                        if (err) *err = "failed reading consumer '" + cn + "' during PIS fold";
                        return false;
                    }
                    for (int64_t r = 0; r < nr; ++r) {
                        const int64_t gr = r0 + r;
                        double rw = 1.0;
                        if (E_slice > 1) {
                            const int64_t ex = gr / M_slice;
                            if (ex != cur_ex) {
                                cur_ex = ex;
                                has_ho = load_yaqa_row_weights_for_tensor(yaqa_reader_opt, cn, M_slice, cur_ex, h_o);
                            }
                            if (has_ho) rw = h_o[(size_t) (gr % M_slice)];
                        } else if (has_ho) {
                            rw = h_o[(size_t) gr];
                        }
                        const float * wr = buf.data() + (size_t) r * (size_t) K;
                        for (int64_t c = 0; c < K; ++c) {
                            const double v = (double) wr[c];
                            col_sq[(size_t) c] += rw * v * v;
                        }
                    }
                }
            }

            std::vector<double> h_diag;
            bool has_h = false;
            for (const auto & name : pg.consumer_names) {
                has_h = load_cal_diag_for_tensor(cal_reader, name, K, -1, h_diag);
                if (has_h) break;
            }
            std::vector<float> pis_eff = amp_compute_balanced_pis(col_sq, has_h ? &h_diag : nullptr, K, 0, 0.1, 10.0);

            std::vector<float> norm_f32;
            if (!read_gguf_tensor_f32_slice(fins, data_off_in, shard_map_opt, gf_in, norm_t, norm_tid, 0, 1, norm_f32)) {
                if (err) *err = "failed reading norm '" + pg.norm_name + "'";
                return false;
            }
            std::vector<float> norm_new = norm_f32;
            if (!fold_norm_scales(norm_t->type, norm_new, pis_eff)) continue;

            // Algebraic invariance check on first consumer's first 16 rows with random probe vector x.
            if (opts.verify_invar) {
                const int64_t ctid = find_tid(pg.consumer_names.front());
                const ggml_tensor * ct = ggml_get_tensor(ggml_in, pg.consumer_names.front().c_str());
                const int64_t nr = std::min<int64_t>(16, ct->ne[1]);
                std::vector<float> w_sub;
                if (read_gguf_tensor_f32_slice(fins, data_off_in, shard_map_opt, gf_in, ct, ctid, 0, nr, w_sub)) {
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
            if (!ut || !dt || ut->ne[3] != 1 || dt->ne[3] != 1) continue;
            const int64_t n_ff = dt->ne[0];
            const int64_t E    = dt->ne[2];
            if (ut->ne[1] != n_ff || ut->ne[2] != E || (n_ff % 128) != 0) continue;
            if (!is_dequantizable_weight_type(ut->type) || !is_dequantizable_weight_type(dt->type)) continue;
            // Never force lossy re-encoding on a preserved quantized tensor (e.g. --preserve-nvfp4)
            if (!is_float_source_type(ut->type) && !is_quantized_target(sw.up_name, ut)) continue;
            if (!is_float_source_type(dt->type) && !is_quantized_target(sw.down_name, dt)) continue;
            if (out.row_mul_by_tensor.count(sw.up_name) || out.col_div_by_tensor.count(sw.down_name)) continue;
            if (!is_quantized_target(sw.down_name, dt) && !is_quantized_target(sw.up_name, ut)) continue;

            auto map_it = opts.expert_id_maps.find(amp_parse_layer_idx(sw.down_name));
            if (map_it == opts.expert_id_maps.end()) map_it = opts.expert_id_maps.find(-1);
            const bool mapped = sw.is_moe_3d && map_it != opts.expert_id_maps.end();
            // a map that does not cover every local expert would pair experts with another expert's curvature
            if (mapped && (int64_t) map_it->second.size() != E) continue;
            const auto up_div = out.col_div_by_tensor.find(sw.up_name);
            std::vector<float> p_all((size_t) E * (size_t) n_ff, 1.0f);
            std::vector<float> up_slice, dn_slice;
            for (int64_t e = 0; e < E; ++e) {
                const int64_t K_up = ut->ne[0];
                const int64_t M_dn = dt->ne[1];
                if (!read_gguf_tensor_f32_slice(fins, data_off_in, shard_map_opt, gf_in, ut, up_tid, e * n_ff, n_ff, up_slice) ||
                    !read_gguf_tensor_f32_slice(fins, data_off_in, shard_map_opt, gf_in, dt, dn_tid, e * M_dn, M_dn, dn_slice)) {
                    if (err) *err = "failed reading SwiGLU pair '" + sw.up_name + "' / '" + sw.down_name + "'";
                    return false;
                }

                std::vector<double> h_o_dn;
                const bool has_ho_dn = load_yaqa_row_weights_for_tensor(yaqa_reader_opt, sw.down_name, M_dn, (E > 1 ? e : -1), h_o_dn);
                std::vector<double> dn_col_sq((size_t) n_ff, 0.0);
                for (int64_t r = 0; r < M_dn; ++r) {
                    const double rw = has_ho_dn ? h_o_dn[(size_t) r] : 1.0;
                    const float * wr = dn_slice.data() + (size_t) r * (size_t) n_ff;
                    for (int64_t c = 0; c < n_ff; ++c) {
                        const double v = (double) wr[c];
                        dn_col_sq[(size_t) c] += rw * v * v;
                    }
                }
                std::vector<double> up_row_sq((size_t) n_ff, 0.0);
                for (int64_t r = 0; r < n_ff; ++r) {
                    const float * wr = up_slice.data() + (size_t) r * (size_t) K_up;
                    double s2 = 0.0;
                    for (int64_t c = 0; c < K_up; ++c) {
                        const double div = up_div != out.col_div_by_tensor.end() ? up_div->second[c] : 1.0;
                        const double v = wr[c] / div;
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
                const int64_t expert = mapped ? map_it->second[e] : (E > 1 ? e : -1);
                const bool has_h = load_cal_diag_for_tensor(cal_reader, sw.down_name, n_ff, expert, h_diag);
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
            if (!nt || !ct || !is_float_source_type(nt->type) || !is_dequantizable_weight_type(ct->type)) continue;
            if (out.norm_overrides_f32.count(hf.norm_name) || out.col_div_by_tensor.count(hf.consumer_name)) continue;
            if (!is_quantized_target(hf.consumer_name, ct)) continue;

            const int64_t hd = hf.head_dim;
            const int64_t K  = ct->ne[0];
            if (hd <= 0 || K <= hd || (K % hd) != 0 || nt->ne[0] != hd || ggml_nrows(nt) != 1 || ct->ne[3] != 1) continue;
            const int64_t n_heads = K / hd;

            std::vector<double> A_pool((size_t) hd, 0.0);
            std::vector<double> h_o_hn;
            const bool has_ho_hn = (ct->ne[2] == 1) && load_yaqa_row_weights_for_tensor(yaqa_reader_opt, hf.consumer_name, ct->ne[1], -1, h_o_hn);
            std::vector<float> buf;
            const int64_t M_tot = ct->ne[1] * ct->ne[2];
            for (int64_t r0 = 0; r0 < M_tot; r0 += 4096) {
                const int64_t nr = std::min<int64_t>(4096, M_tot - r0);
                if (!read_gguf_tensor_f32_slice(fins, data_off_in, shard_map_opt, gf_in, ct, cons_tid, r0, nr, buf)) return false;
                for (int64_t r = 0; r < nr; ++r) {
                    const double rw = has_ho_hn ? h_o_hn[(size_t) (r0 + r)] : 1.0;
                    const float * wr = buf.data() + (size_t) r * (size_t) K;
                    for (int64_t h = 0; h < n_heads; ++h) {
                        for (int64_t d = 0; d < hd; ++d) {
                            const double v = (double) wr[h * hd + d];
                            A_pool[(size_t) d] += rw * v * v;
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
            std::vector<float> p_head_eff = amp_compute_balanced_pis(A_pool, has_h ? &H_pool : nullptr, hd, hd, 0.1, 10.0);

            std::vector<float> norm_new;
            if (!read_gguf_tensor_f32_slice(fins, data_off_in, shard_map_opt, gf_in, nt, norm_tid, 0, 1, norm_new)) return false;
            if (!fold_norm_scales(nt->type, norm_new, p_head_eff)) continue;

            std::vector<float> p_rep((size_t) K);
            for (int64_t h = 0; h < n_heads; ++h) {
                std::memcpy(p_rep.data() + (size_t) h * (size_t) hd, p_head_eff.data(), (size_t) hd * sizeof(float));
            }
            out.norm_overrides_f32[hf.norm_name] = std::move(norm_new);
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

std::vector<float> amp_fold_row_weights(const float * p, int64_t M) {
    std::vector<float> out;
    if (!p || M <= 0) return out;
    std::vector<double> w((size_t) M, 1.0);
    double sum = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        const double pr = (std::isfinite(p[r]) && std::abs(p[r]) > 1e-12f) ? (double) p[r] : 1.0;
        w[(size_t) r] = 1.0 / (pr * pr);
        sum += w[(size_t) r];
    }
    const double mean = sum / (double) M;
    if (!(mean > 1e-30) || !std::isfinite(mean)) return out;
    double csum = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        w[(size_t) r] = std::clamp(w[(size_t) r] / mean, 1e-3, 1000.0);
        csum += w[(size_t) r];
    }
    const double inv = csum > 0.0 ? (double) M / csum : 1.0;
    out.resize((size_t) M);
    for (int64_t r = 0; r < M; ++r) out[(size_t) r] = (float) (w[(size_t) r] * inv);
    return out;
}

static double env_double_clamped(const char * name, double def_val, double lo, double hi) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) return def_val;
    char * endp = nullptr;
    const double d = std::strtod(v, &endp);
    if (!endp || endp == v || !std::isfinite(d)) return def_val;
    return std::clamp(d, lo, hi);
}

AmpRowWShrink amp_row_w_shrink_cfg() {
    AmpRowWShrink cfg;
    const char * v = std::getenv("AMP_RW_SHRINK");
    if (v && v[0] == '0') {
        cfg.on = false;
        return cfg;
    }
    cfg.on    = true;
    cfg.alpha = env_double_clamped("AMP_RW_ALPHA", 0.5, 0.0, 1.0);
    cfg.lo    = env_double_clamped("AMP_RW_LO",    0.5, 0.05, 1.0);
    cfg.hi    = env_double_clamped("AMP_RW_HI",    2.0, 1.0, 16.0);
    if (cfg.hi < cfg.lo) cfg.hi = cfg.lo;
    return cfg;
}

std::string amp_row_w_shrink_tag(const AmpRowWShrink & cfg) {
    if (!cfg.on) return "|rws=0";
    char buf[96];
    std::snprintf(buf, sizeof(buf), "|rws=1:%.4g:%.4g:%.4g", cfg.alpha, cfg.lo, cfg.hi);
    return buf;
}

std::vector<float> amp_row_weights_shrunk(
        const double * fisher_diag,
        int64_t M,
        const float * row_mul_opt,
        const AmpRowWShrink & cfg) {
    std::vector<float> out;
    if (!fisher_diag || M <= 0) return out;
    double f_sum = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        const double fv = std::isfinite(fisher_diag[r]) ? std::max(0.0, fisher_diag[r]) : 0.0;
        f_sum += fv;
    }
    const double f_mean = f_sum / (double) M;
    if (!(f_mean > 1e-30) || !std::isfinite(f_mean)) return out;

    std::vector<double> w((size_t) M, 1.0);
    double w_sum = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        const double fv = std::isfinite(fisher_diag[r]) ? std::max(0.0, fisher_diag[r]) : 0.0;
        const double ratio = fv / f_mean;
        const double f_wt = cfg.on
            ? std::clamp((1.0 - cfg.alpha) + cfg.alpha * std::sqrt(std::max(0.0, ratio)), cfg.lo, cfg.hi)
            : std::clamp(ratio, 1e-3, 1000.0);
        const double pr = (row_mul_opt && std::isfinite(row_mul_opt[r]) && std::abs(row_mul_opt[r]) > 1e-12f)
            ? (double) row_mul_opt[r] : 1.0;
        const double fold_wt = std::clamp(1.0 / (pr * pr), 1e-3, 1000.0);
        const double comb = f_wt * fold_wt;
        w[(size_t) r] = comb;
        w_sum += comb;
    }
    if (!(w_sum > 1e-30) || !std::isfinite(w_sum)) return out;
    const double inv_mean = (double) M / w_sum;
    out.resize((size_t) M);
    for (int64_t r = 0; r < M; ++r) out[(size_t) r] = (float) (w[(size_t) r] * inv_mean);
    return out;
}

double amp_pr_damp_out(double pr, int64_t M, double base_damp_out) {
    const char * v = std::getenv("AMP_YAQA_PR_DAMP");
    if (v && v[0] == '0') return base_damp_out;
    if (M <= 0 || !(pr > 0.0) || !std::isfinite(pr)) return base_damp_out;
    const double pr_frac = env_double_clamped("AMP_YAQA_PR_FRAC", 0.10, 0.001, 1.0);
    const double pr_lo   = env_double_clamped("AMP_YAQA_PR_LO",   0.35, 0.05,  0.50);
    const double frac = pr / (double) M;
    if (frac >= pr_frac) return base_damp_out;
    const double boosted = std::clamp(0.5 * (1.0 - frac), pr_lo, 0.50);
    return std::max(base_damp_out, boosted);
}

std::string amp_pr_damp_tag() {
    const char * v = std::getenv("AMP_YAQA_PR_DAMP");
    if (v && v[0] == '0') return "|prd=0";
    const double pr_frac = env_double_clamped("AMP_YAQA_PR_FRAC", 0.10, 0.001, 1.0);
    const double pr_lo   = env_double_clamped("AMP_YAQA_PR_LO",   0.35, 0.05,  0.50);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "|prd=1:%.4g:%.4g", pr_frac, pr_lo);
    return buf;
}

} // namespace amp
