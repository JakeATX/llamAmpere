#include "amp_hilo.h"

#include "amp_floor_meter.h"
#include "gguf.h"
#include "../../src/llama-hilo.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <set>
#include <sstream>
#include <thread>

namespace amp {

ggml_type amp_hilo_parse_type(const std::string & s) {
    for (int ti = 0; ti < (int) GGML_TYPE_COUNT; ++ti) {
        const char * tn = ggml_type_name((ggml_type) ti);
        if (tn == nullptr || std::strlen(tn) != s.size()) {
            continue;
        }
        bool eq = true;
        for (size_t i = 0; i < s.size() && eq; ++i) {
            eq = std::tolower((unsigned char) s[i]) == std::tolower((unsigned char) tn[i]);
        }
        if (eq) {
            return (ggml_type) ti;
        }
    }
    return GGML_TYPE_COUNT;
}

bool amp_hilo_parse_spec(const std::string & s, AmpHiloSpec & out, std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = "bad HiLo spec '" + s + "': " + m + " (expected hilo:<type_hi>:<rows|pct%>:<type_lo>)";
        return false;
    };
    std::vector<std::string> parts;
    std::stringstream ss(s);
    std::string p;
    while (std::getline(ss, p, ':')) {
        parts.push_back(p);
    }
    if (parts.size() != 4 || parts[0] != "hilo") {
        return fail("wrong field count");
    }
    AmpHiloSpec r;
    r.type_hi = amp_hilo_parse_type(parts[1]);
    r.type_lo = amp_hilo_parse_type(parts[3]);
    if (r.type_hi == GGML_TYPE_COUNT || r.type_lo == GGML_TYPE_COUNT) {
        return fail("unknown type");
    }
    if (r.type_hi == r.type_lo) {
        return fail("both tiers have one type");
    }
    const std::string & rows = parts[2];
    if (rows.empty()) {
        return fail("empty row count");
    }
    char * end = nullptr;
    if (rows.back() == '%') {
        const std::string num = rows.substr(0, rows.size() - 1);
        const double v = std::strtod(num.c_str(), &end);
        if (num.empty() || end == nullptr || *end != '\0' || !(v > 0.0) || !(v < 100.0)) {
            return fail("percent must be in (0, 100)");
        }
        r.pct = v;
    } else {
        const long long v = std::strtoll(rows.c_str(), &end, 10);
        if (end == nullptr || *end != '\0' || v < 16 || v % 16 != 0) {
            return fail("row count must be a positive multiple of 16");
        }
        r.m_hi = v;
    }
    out = r;
    return true;
}

std::string amp_hilo_spec_str(ggml_type type_hi, int64_t m_hi, ggml_type type_lo) {
    return std::string("hilo:") + ggml_type_name(type_hi) + ":" + std::to_string((long long) m_hi) + ":" + ggml_type_name(type_lo);
}

int64_t amp_hilo_spec_rows(const AmpHiloSpec & spec, int64_t M_logical) {
    if (M_logical <= 0) {
        return 0;
    }
    const int64_t M_packed = (M_logical + LLAMA_HILO_ROWS - 1) / LLAMA_HILO_ROWS * LLAMA_HILO_ROWS;
    if (M_packed < 2 * LLAMA_HILO_ROWS) {
        return 0;
    }
    int64_t m = spec.m_hi;
    if (m < 0) {
        m = (int64_t) std::llround(spec.pct / 100.0 * (double) M_logical / (double) LLAMA_HILO_ROWS) * LLAMA_HILO_ROWS;
    }
    return std::max<int64_t>(LLAMA_HILO_ROWS, std::min<int64_t>(m, M_packed - LLAMA_HILO_ROWS));
}

const char * amp_hilo_rank_source_name(AmpHiloRankSource s) {
    switch (s) {
        case AMP_HILO_RANK_MEASURED: return "measured";
        case AMP_HILO_RANK_HESSIAN:  return "hessian";
        case AMP_HILO_RANK_CURVATURE: return "curvature";
        default:                     return "row-norm";
    }
}

static void amp_hilo_parallel_rows(int64_t M, int n_threads, const std::function<void(int64_t, int64_t)> & fn) {
    const int nt = (int) std::max<int64_t>(1, std::min<int64_t>(std::max(1, n_threads), M));
    if (nt == 1) {
        fn(0, M);
        return;
    }
    std::vector<std::thread> th;
    const int64_t chunk = (M + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        const int64_t r0 = (int64_t) t * chunk;
        const int64_t r1 = std::min<int64_t>(M, r0 + chunk);
        if (r0 < r1) {
            th.emplace_back(fn, r0, r1);
        }
    }
    for (auto & t : th) {
        t.join();
    }
}

std::vector<double> amp_hilo_rank_rows_curvature(const float * W, int64_t K, int64_t M, const double * h_diag, const double * a_diag,
        AmpHiloRankSource * src_out) {
    std::vector<double> s((size_t) std::max<int64_t>(0, M), 0.0);
    for (int64_t r = 0; r < M; ++r) {
        const float * w = W + (size_t) r * (size_t) K;
        double acc = 0.0;
        for (int64_t j = 0; j < K; ++j) {
            const double v = (double) w[j] * (double) w[j];
            acc += (h_diag != nullptr && std::isfinite(h_diag[j])) ? std::max(0.0, h_diag[j]) * v : v;
        }
        if (a_diag != nullptr) acc *= std::isfinite(a_diag[r]) ? std::max(0.0, a_diag[r]) : 0.0;
        s[(size_t) r] = std::isfinite(acc) ? acc : 0.0;
    }
    if (src_out) {
        *src_out = a_diag != nullptr ? AMP_HILO_RANK_CURVATURE : (h_diag != nullptr ? AMP_HILO_RANK_HESSIAN : AMP_HILO_RANK_ROW_NORM);
    }
    return s;
}

std::vector<double> amp_hilo_rank_rows_2d(const float * W, int64_t K, int64_t M, const double * row_sens,
        const double * H_full, const double * h_diag, AmpHiloRankSource * src_out, int n_threads) {
    std::vector<double> s((size_t) M, 0.0);
    if (row_sens != nullptr) {
        for (int64_t r = 0; r < M; ++r) {
            s[(size_t) r] = std::isfinite(row_sens[r]) ? std::max(0.0, row_sens[r]) : 0.0;
        }
        if (src_out) *src_out = AMP_HILO_RANK_MEASURED;
        return s;
    }
    if (H_full != nullptr) {
        amp_hilo_parallel_rows(M, n_threads, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const float * w = W + (size_t) r * (size_t) K;
                double acc = 0.0;
                for (int64_t i = 0; i < K; ++i) {
                    const double * h = H_full + (size_t) i * (size_t) K;
                    double t = 0.0;
                    for (int64_t j = 0; j < K; ++j) {
                        t += h[j] * (double) w[j];
                    }
                    acc += (double) w[i] * t;
                }
                s[(size_t) r] = std::isfinite(acc) ? std::max(0.0, acc) : 0.0;
            }
        });
        if (src_out) *src_out = AMP_HILO_RANK_HESSIAN;
        return s;
    }
    for (int64_t r = 0; r < M; ++r) {
        const float * w = W + (size_t) r * (size_t) K;
        double acc = 0.0;
        for (int64_t i = 0; i < K; ++i) {
            const double v = (double) w[i] * (double) w[i];
            acc += h_diag != nullptr ? std::max(0.0, h_diag[i]) * v : v;
        }
        s[(size_t) r] = std::isfinite(acc) ? acc : 0.0;
    }
    if (src_out) *src_out = h_diag != nullptr ? AMP_HILO_RANK_HESSIAN : AMP_HILO_RANK_ROW_NORM;
    return s;
}

std::vector<double> amp_hilo_rank_rows_3d(const float * W, int64_t K, int64_t M, int64_t E, bool per_expert,
        const double * row_sens, size_t n_row_sens, const double * H_full, const double * h_diag, bool h_per_expert,
        AmpHiloRankSource * src_out, int n_threads) {
    std::vector<double> out(per_expert ? (size_t) (E * M) : (size_t) M, 0.0);
    AmpHiloRankSource src = AMP_HILO_RANK_ROW_NORM;
    for (int64_t e = 0; e < E; ++e) {
        const double * rs = nullptr;
        if (row_sens != nullptr) {
            rs = n_row_sens >= (size_t) (E * M) ? row_sens + (size_t) e * (size_t) M : row_sens;
        }
        const double * hf = H_full ? H_full + (h_per_expert ? (size_t) e * (size_t) K * (size_t) K : 0) : nullptr;
        const double * hd = h_diag ? h_diag + (h_per_expert ? (size_t) e * (size_t) K : 0) : nullptr;
        std::vector<double> s = amp_hilo_rank_rows_2d(W + (size_t) e * (size_t) M * (size_t) K, K, M, rs, hf, hd, &src, n_threads);
        if (per_expert) {
            std::copy(s.begin(), s.end(), out.begin() + (size_t) e * (size_t) M);
            continue;
        }
        const double tot = std::accumulate(s.begin(), s.end(), 0.0);
        const double inv = tot > 0.0 ? 1.0 / tot : 0.0;
        for (int64_t r = 0; r < M; ++r) {
            out[(size_t) r] += s[(size_t) r] * inv;
        }
    }
    if (src_out) *src_out = src;
    return out;
}

bool amp_hilo_build_partition(const std::vector<double> & scores, int64_t K, int64_t M_logical, int64_t E, bool per_expert,
        int64_t m_hi, AmpHiloPartition & out, std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = m;
        return false;
    };
    if (K <= 0 || M_logical <= 0 || E <= 0) {
        return fail("HiLo partition: invalid shape");
    }
    const int64_t M_packed = (M_logical + LLAMA_HILO_ROWS - 1) / LLAMA_HILO_ROWS * LLAMA_HILO_ROWS;
    const int64_t m_lo = M_packed - m_hi;
    if (m_hi < LLAMA_HILO_ROWS || m_hi % LLAMA_HILO_ROWS != 0 || m_lo < LLAMA_HILO_ROWS) {
        return fail("HiLo partition: M_hi = " + std::to_string((long long) m_hi) + " is not a multiple of 16 leaving >= 16 rows of " +
                std::to_string((long long) M_packed));
    }
    const int64_t n_maps = per_expert ? E : 1;
    if ((int64_t) scores.size() != n_maps * M_logical) {
        return fail("HiLo partition: " + std::to_string(scores.size()) + " scores, expected " + std::to_string((long long) (n_maps * M_logical)));
    }
    AmpHiloPartition p;
    p.K = K;
    p.M_logical = M_logical;
    p.M_packed = M_packed;
    p.m_hi = m_hi;
    p.m_lo = m_lo;
    p.E = E;
    p.per_expert = per_expert;
    p.row_perm.assign((size_t) (n_maps * M_packed), -1);
    std::vector<int32_t> idx((size_t) M_logical);
    for (int64_t m = 0; m < n_maps; ++m) {
        const double * sc = scores.data() + (size_t) m * (size_t) M_logical;
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
            const double sa = std::isfinite(sc[a]) ? sc[a] : -1.0;
            const double sb = std::isfinite(sc[b]) ? sc[b] : -1.0;
            return sa > sb;
        });
        std::sort(idx.begin(), idx.begin() + m_hi);
        std::sort(idx.begin() + m_hi, idx.end());
        int32_t * perm = p.row_perm.data() + (size_t) m * (size_t) M_packed;
        std::copy(idx.begin(), idx.end(), perm);
    }
    out = std::move(p);
    return true;
}

static const int32_t * amp_hilo_perm_of(const AmpHiloPartition & p, int64_t e) {
    return p.row_perm.data() + (p.per_expert ? (size_t) e * (size_t) p.M_packed : 0);
}

void amp_hilo_pack_slice(const AmpHiloPartition & p, int64_t e, const float * W, float * W_hi, float * W_lo) {
    const int32_t * perm = amp_hilo_perm_of(p, e);
    const size_t K = (size_t) p.K;
    for (int64_t i = 0; i < p.M_packed; ++i) {
        float * dst = i < p.m_hi ? W_hi + (size_t) i * K : W_lo + (size_t) (i - p.m_hi) * K;
        const int32_t r = perm[i];
        if (r < 0) {
            std::memset(dst, 0, K * sizeof(float));
        } else {
            std::memcpy(dst, W + (size_t) r * K, K * sizeof(float));
        }
    }
}

void amp_hilo_pack_row_values(const AmpHiloPartition & p, int64_t e, const float * v, float pad_value, float * v_hi, float * v_lo) {
    const int32_t * perm = amp_hilo_perm_of(p, e);
    for (int64_t i = 0; i < p.M_packed; ++i) {
        const int32_t r = perm[i];
        (i < p.m_hi ? v_hi[i] : v_lo[i - p.m_hi]) = r < 0 ? pad_value : v[r];
    }
}

bool amp_hilo_slice_output_full(const AmpHiloPartition & p, const std::vector<double> & A, std::vector<double> & A_hi, std::vector<double> & A_lo) {
    const size_t M = (size_t) p.M_logical;
    if (p.E != 1 || p.M_logical <= 0 || A.size() != M * M) {
        return false;
    }
    const int32_t * perm = amp_hilo_perm_of(p, 0);
    for (int tier = 0; tier < 2; ++tier) {
        const int32_t * rows = tier == 0 ? perm : perm + p.m_hi;
        const size_t m = (size_t) (tier == 0 ? p.m_hi : p.m_lo);
        std::vector<double> & out = tier == 0 ? A_hi : A_lo;
        out.assign(m * m, 0.0);
        double tr = 0.0;
        size_t n_real = 0;
        for (size_t i = 0; i < m; ++i) {
            if (rows[i] < 0) {
                continue;
            }
            const double * src = A.data() + (size_t) rows[i] * M;
            for (size_t j = 0; j < m; ++j) {
                if (rows[j] >= 0) {
                    out[i * m + j] = src[rows[j]];
                }
            }
            tr += src[rows[i]];
            ++n_real;
        }
        for (size_t i = 0; i < m; ++i) {
            if (rows[i] < 0) {
                out[i * m + i] = n_real > 0 ? tr / (double) n_real : 0.0;
            }
        }
    }
    return true;
}

bool amp_hilo_slice_output_diag(const AmpHiloPartition & p, const std::vector<float> & a, int64_t n_slices, std::vector<float> & a_hi, std::vector<float> & a_lo) {
    const size_t M = (size_t) p.M_logical;
    if (n_slices <= 0 || n_slices > p.E || p.M_logical <= 0 || a.size() != (size_t) n_slices * M) {
        return false;
    }
    a_hi.assign((size_t) (n_slices * p.m_hi), 0.0f);
    a_lo.assign((size_t) (n_slices * p.m_lo), 0.0f);
    for (int64_t e = 0; e < n_slices; ++e) {
        const float * src = a.data() + (size_t) e * M;
        const int32_t * perm = amp_hilo_perm_of(p, e);
        for (int tier = 0; tier < 2; ++tier) {
            const int32_t * rows = tier == 0 ? perm : perm + p.m_hi;
            const int64_t m = tier == 0 ? p.m_hi : p.m_lo;
            float * dst = (tier == 0 ? a_hi.data() : a_lo.data()) + (size_t) (e * m);
            double sum = 0.0;
            int64_t n_real = 0;
            for (int64_t i = 0; i < m; ++i) {
                if (rows[i] >= 0) {
                    dst[i] = src[rows[i]];
                    sum += dst[i];
                    ++n_real;
                }
            }
            for (int64_t i = 0; i < m; ++i) {
                if (rows[i] < 0) {
                    dst[i] = n_real > 0 ? (float) (sum / (double) n_real) : 0.0f;
                }
            }
        }
    }
    return true;
}

double amp_hilo_partition_share(const AmpHiloPartition & p, const std::vector<double> & scores) {
    const int64_t n_maps = p.per_expert ? p.E : 1;
    double hi = 0.0, tot = 0.0;
    for (int64_t m = 0; m < n_maps; ++m) {
        const int32_t * perm = amp_hilo_perm_of(p, m);
        const double * sc = scores.data() + (size_t) m * (size_t) p.M_logical;
        for (int64_t i = 0; i < p.M_packed; ++i) {
            if (perm[i] < 0) {
                continue;
            }
            const double v = std::isfinite(sc[perm[i]]) ? std::max(0.0, sc[perm[i]]) : 0.0;
            tot += v;
            if (i < p.m_hi) {
                hi += v;
            }
        }
    }
    return tot > 0.0 ? hi / tot : (double) p.m_hi / (double) p.M_packed;
}

bool amp_hilo_invert_perm(const int32_t * row_perm, int64_t M_packed, int64_t M_logical, int32_t * inv_perm) {
    return llama_hilo_invert_perm(row_perm, M_packed, M_logical, inv_perm);
}

bool amp_hilo_sketch_twins(ggml_type type_hi, ggml_type type_lo, int64_t K, ggml_type & twin_hi, ggml_type & twin_lo, ggml_type & mono) {
    const ggml_type th = amp_scalar_sketch_twin(type_hi, K);
    const ggml_type tl = amp_scalar_sketch_twin(type_lo, K);
    twin_hi = th == GGML_TYPE_COUNT ? type_hi : th;
    twin_lo = tl == GGML_TYPE_COUNT ? type_lo : tl;
    if (twin_hi == twin_lo) {
        mono = twin_hi;
        return false;
    }
    mono = GGML_TYPE_COUNT;
    return true;
}

bool amp_hilo_load_row_sens(const std::string & path, std::unordered_map<std::string, std::vector<double>> & out, std::string * err) {
    std::ifstream f(path);
    if (!f) {
        if (err) *err = "cannot open row sensitivity file '" + path + "'";
        return false;
    }
    struct entry { int64_t e; int64_t r; double v; };
    std::unordered_map<std::string, std::vector<entry>> raw;
    std::string line;
    size_t ln = 0;
    while (std::getline(f, line)) {
        ++ln;
        const size_t h = line.find('#');
        if (h != std::string::npos) line.resize(h);
        std::istringstream ls(line);
        std::string name;
        if (!(ls >> name)) {
            continue;
        }
        long long e = 0, r = 0;
        double v = 0.0;
        std::string extra;
        if (!(ls >> e >> r >> v) || (ls >> extra) || e < -1 || r < 0 || !std::isfinite(v) || v < 0.0) {
            if (err) *err = "row sensitivity file '" + path + "' line " + std::to_string(ln) + ": expected <tensor> <expert|-1> <row> <score>=0+";
            return false;
        }
        raw[name].push_back({ (int64_t) e, (int64_t) r, v });
    }
    out.clear();
    for (auto & [name, es] : raw) {
        int64_t M = 0, E = 0;
        bool any_e = false, any_shared = false;
        for (const auto & x : es) {
            M = std::max(M, x.r + 1);
            E = std::max(E, x.e + 1);
            any_e = any_e || x.e >= 0;
            any_shared = any_shared || x.e < 0;
        }
        if (any_e && any_shared) {
            if (err) *err = "row sensitivity file '" + path + "': tensor '" + name + "' mixes per-expert and shared rows";
            return false;
        }
        std::vector<double> v((size_t) (any_e ? E * M : M), 0.0);
        for (const auto & x : es) {
            v[(size_t) ((any_e ? x.e * M : 0) + x.r)] = x.v;
        }
        out.emplace(name, std::move(v));
    }
    return true;
}

bool amp_hilo_validate_gguf(const std::string & path, std::vector<AmpHiloGgufTensor> * out, std::string * err) {
    auto fail = [&](const std::string & m) {
        if (err) *err = path + ": " + m;
        return false;
    };
    ggml_context * meta = nullptr;
    gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ &meta };
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (g == nullptr) {
        return fail("cannot read GGUF");
    }
    struct guard { gguf_context * g; ggml_context * m; ~guard() { if (m) ggml_free(m); gguf_free(g); } } gd{ g, meta };

    auto ends_with = [](const std::string & s, const char * suf) {
        const size_t n = std::strlen(suf);
        return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
    };
    std::set<std::string> bases;
    const int64_t n_t = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < n_t; ++i) {
        const std::string n = gguf_get_tensor_name(g, i);
        for (const char * suf : { ".hi", ".lo", ".row_perm" }) {
            if (ends_with(n, suf)) {
                bases.insert(n.substr(0, n.size() - std::strlen(suf)));
            }
        }
    }
    const int64_t kver = gguf_find_key(g, "amp.hilo.version");
    const int64_t kcnt = gguf_find_key(g, "amp.hilo.count");
    if (bases.empty()) {
        if (kcnt >= 0 && gguf_get_kv_type(g, kcnt) == GGUF_TYPE_UINT32 && gguf_get_val_u32(g, kcnt) != 0) {
            return fail("amp.hilo.count is set but the file has no HiLo tensors");
        }
        if (out) out->clear();
        return true;
    }
    if (kver < 0 || gguf_get_kv_type(g, kver) != GGUF_TYPE_UINT32 || gguf_get_val_u32(g, kver) != 1) {
        return fail("HiLo tensors without amp.hilo.version = 1");
    }
    if (kcnt < 0 || gguf_get_kv_type(g, kcnt) != GGUF_TYPE_UINT32 || gguf_get_val_u32(g, kcnt) != bases.size()) {
        return fail("amp.hilo.count does not match the " + std::to_string(bases.size()) + " HiLo tensors");
    }
    const std::string lr_prefix = "amp.hilo.logical_rows.";
    for (int64_t k = 0; k < gguf_get_n_kv(g); ++k) {
        const std::string key = gguf_get_key(g, k);
        if (key.rfind(lr_prefix, 0) == 0 && bases.count(key.substr(lr_prefix.size())) == 0) {
            return fail("'" + key + "' names no HiLo tensor");
        }
    }

    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        return fail("cannot open for reading");
    }
    const size_t data_off = gguf_get_data_offset(g);
    std::vector<AmpHiloGgufTensor> res;
    for (const std::string & base : bases) {
        const ggml_tensor * hi   = ggml_get_tensor(meta, llama_hilo_name(base, "hi").c_str());
        const ggml_tensor * lo   = ggml_get_tensor(meta, llama_hilo_name(base, "lo").c_str());
        const ggml_tensor * perm = ggml_get_tensor(meta, llama_hilo_name(base, "row_perm").c_str());
        if (hi == nullptr || lo == nullptr || perm == nullptr) {
            return fail("HiLo tensor '" + base + "' has only some of .hi / .lo / .row_perm");
        }
        const int64_t m_packed = hi->ne[1] + lo->ne[1];
        int64_t m_logical = m_packed;
        const int64_t klr = gguf_find_key(g, llama_hilo_logical_rows_key(base).c_str());
        if (klr >= 0) {
            if (gguf_get_kv_type(g, klr) != GGUF_TYPE_UINT32) {
                return fail(llama_hilo_logical_rows_key(base) + " must be a uint32");
            }
            m_logical = gguf_get_val_u32(g, klr);
        }
        const bool base_present = gguf_find_tensor(g, base.c_str()) >= 0;
        std::string e = llama_hilo_validate_meta(base, base_present, hi->type, hi->ne, lo->type, lo->ne, perm->type, perm->ne, m_logical);
        if (!e.empty()) {
            return fail(e);
        }
        const int64_t tid = gguf_find_tensor(g, perm->name);
        std::vector<int32_t> pv((size_t) ggml_nelements(perm));
        fin.seekg((std::streamoff) (data_off + gguf_get_tensor_offset(g, tid)), std::ios::beg);
        fin.read(reinterpret_cast<char *>(pv.data()), (std::streamsize) (pv.size() * sizeof(int32_t)));
        if (!fin) {
            return fail("short read on '" + std::string(perm->name) + "'");
        }
        bool sorted = false;
        e = llama_hilo_validate_perm(pv.data(), hi->ne[1], m_packed, perm->ne[1], m_logical, &sorted);
        if (!e.empty()) {
            return fail(base + ": " + e);
        }
        AmpHiloGgufTensor t;
        t.base = base;
        t.type_hi = hi->type;
        t.type_lo = lo->type;
        t.K = hi->ne[0];
        t.m_hi = hi->ne[1];
        t.m_lo = lo->ne[1];
        t.E = hi->ne[2];
        t.m_logical = m_logical;
        t.per_expert = perm->ne[1] > 1;
        t.sorted = sorted;
        res.push_back(t);
    }
    if (out) *out = std::move(res);
    return true;
}

} // namespace amp
