#include "amp_hessdown.h"
#include "amp_portability.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <system_error>
#include <thread>

namespace amp {

// ---- selection file ---------------------------------------------------------------------------------------------------------------

bool hd_write_selection(const std::string & path, const HdSelection & sel, std::string * err) {
    std::ostringstream os;
    os << "HESSDOWN-SEL 1\n";
    os << "model " << (sel.model_hex.empty() ? "none" : sel.model_hex) << "\n";
    os << "cal " << (sel.cal_hex.empty() ? "none" : sel.cal_hex) << "\n";
    os << "tensor ffn_down_exps\n";
    os << "K " << sel.K << "\n";
    os << "n " << sel.entries.size() << "\n";
    char line[128];
    for (size_t r = 0; r < sel.entries.size(); ++r) {
        std::snprintf(line, sizeof(line), "%zu %d %d %.9g\n", r, (int) sel.entries[r].layer, (int) sel.entries[r].expert, sel.entries[r].score);
        os << line;
    }
    os << "end\n";
    const auto tmp = make_unique_tmp_path(path);
    FILE * f = std::fopen(tmp.string().c_str(), "wbx");
    if (!f) { if (err) *err = "cannot create '" + tmp.string() + "'"; return false; }
    const auto data = os.str();
    const bool written = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    if (std::fclose(f) != 0 || !written || !atomic_replace_file(tmp, path)) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        if (err) *err = "cannot publish selection '" + path + "'";
        return false;
    }
    return true;
}

bool hd_read_selection(const std::string & path, HdSelection & sel, std::string * err) {
    sel = HdSelection{};
    std::ifstream f(path);
    if (!f) { if (err) *err = "cannot open selection '" + path + "'"; return false; }
    auto fail = [&](const std::string & m) { if (err) *err = "selection '" + path + "': " + m; return false; };
    std::string line, key;
    if (!std::getline(f, line) || line != "HESSDOWN-SEL 1") return fail("not a HESSDOWN-SEL 1 file");
    size_t n = 0;
    bool have_n = false, have_end = false, have_tensor = false;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream is(line);
        if (line == "end") { have_end = true; break; }
        if (std::isdigit((unsigned char) line[0])) {
            size_t r = 0; int L = -1, E = -1; double s = 0.0;
            if (!(is >> r >> L >> E >> s) || r != sel.entries.size() || L < 0 || E < 0 || !std::isfinite(s)) return fail("bad entry line '" + line + "'");
            sel.entries.push_back({ (int32_t) L, (int32_t) E, s });
            continue;
        }
        is >> key;
        if (key == "model") is >> sel.model_hex;
        else if (key == "cal") is >> sel.cal_hex;
        else if (key == "K") is >> sel.K;
        else if (key == "n") { is >> n; have_n = true; }
        else if (key == "tensor") { std::string t; is >> t; if (t != "ffn_down_exps") return fail("tensor '" + t + "' is not supported (ffn_down_exps only)"); have_tensor = true; }
        else return fail("unknown line '" + line + "'");
        if (!is) return fail("bad line '" + line + "'");
    }
    if (!have_end) return fail("truncated (no 'end' line)");
    if (!have_n || n != sel.entries.size()) return fail("entry count does not match the 'n' line");
    if (!have_tensor) return fail("no 'tensor' line");
    if (sel.K <= 0 || sel.K > AMPCAL_MAX_K) return fail("no valid K");
    for (const auto & hex : { sel.model_hex, sel.cal_hex }) {
        if (hex.size() != 64 || hex.find_first_not_of("0123456789abcdef") != std::string::npos) return fail("invalid model or calibration fingerprint");
    }
    if (sel.entries.empty()) return fail("no entries");
    std::map<int32_t, std::vector<int32_t>> by;
    std::string e2;
    if (!hd_by_layer(sel, by, &e2)) return fail(e2);
    return true;
}

HdSelection hd_shard(const HdSelection & sel, int i, int n) {
    HdSelection out = sel;
    out.entries.clear();
    if (n <= 1) { out.entries = sel.entries; return out; }
    for (size_t r = 0; r < sel.entries.size(); ++r) if ((int) (r % (size_t) n) == i) out.entries.push_back(sel.entries[r]);
    return out;
}

std::string hd_selection_digest(const HdSelection & sel) {
    std::vector<std::pair<int32_t, int32_t>> v;
    for (const auto & e : sel.entries) v.emplace_back(e.layer, e.expert);
    std::sort(v.begin(), v.end());
    std::string canon = sel.model_hex + ":" + sel.cal_hex + ":" + std::to_string(sel.K) + ";";
    for (const auto & p : v) canon += std::to_string(p.first) + ":" + std::to_string(p.second) + ";";
    Sha256 sha;
    sha.update(canon.data(), canon.size());
    return std::to_string(v.size()) + "-" + Sha256::to_hex(sha.finish());
}

bool hd_by_layer(const HdSelection & sel, std::map<int32_t, std::vector<int32_t>> & out, std::string * err) {
    out.clear();
    std::set<std::pair<int32_t, int32_t>> seen;
    for (const auto & e : sel.entries) {
        if (e.layer < 0 || e.expert < 0) { if (err) *err = "negative layer/expert id"; return false; }
        if (!seen.insert({ e.layer, e.expert }).second) {
            if (err) *err = "duplicate entry layer " + std::to_string(e.layer) + " expert " + std::to_string(e.expert);
            return false;
        }
        out[e.layer].push_back(e.expert);
    }
    for (auto & kv : out) std::sort(kv.second.begin(), kv.second.end());
    return true;
}

// ---- accumulator --------------------------------------------------------------------------------------------------------------------

bool hd_rank_update_f32(float * triu, int64_t K, const float * rows, int64_t n_rows, int n_threads) {
    if (!triu || !rows || K <= 0 || K > AMPCAL_MAX_K || n_rows < 0 ||
        hd_bytes_per_expert(K) > SIZE_MAX || (uint64_t) n_rows > SIZE_MAX / sizeof(float) / (uint64_t) K) return false;
    if (n_rows == 0) return true;
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    int nt = (n_threads > 0) ? std::min(n_threads, hw) : std::min(8, hw);
    const int64_t n_blk = (K + 3) / 4;   // output rows in blocks of 4: one load of x feeds 4 FMAs
    if (K < 256) nt = 1;
    nt = (int) std::min<int64_t>(nt, n_blk);
    auto row_off = [K](int64_t r) -> size_t { return (size_t) r * (size_t) K - (size_t) r * (size_t) (r - 1) / 2u; };

    const size_t stride = 4u * (size_t) K;
    if ((size_t) nt > SIZE_MAX / sizeof(float) / stride) return false;
    std::vector<float> scratch(stride * (size_t) nt);
    auto worker = [&](int tid) {
        float * tmp = scratch.data() + stride * (size_t) tid;
        for (int64_t b = tid; b < n_blk; b += nt) {
            const int64_t r0  = b * 4;
            const int64_t nr  = std::min<int64_t>(4, K - r0);
            const int64_t len = K - r0;            // columns r0 .. K-1
            float * t0 = tmp;
            float * t1 = t0 + K;
            float * t2 = t1 + K;
            float * t3 = t2 + K;
            std::fill_n(tmp, stride, 0.0f);
            bool any = false;
            for (int64_t i = 0; i < n_rows; ++i) {
                const float * x  = rows + (size_t) i * (size_t) K;
                const float a0 = x[r0];
                const float a1 = nr > 1 ? x[r0 + 1] : 0.0f;
                const float a2 = nr > 2 ? x[r0 + 2] : 0.0f;
                const float a3 = nr > 3 ? x[r0 + 3] : 0.0f;
                if (a0 == 0.0f && a1 == 0.0f && a2 == 0.0f && a3 == 0.0f) continue;
                any = true;
                const float * xs = x + r0;
                for (int64_t c = 0; c < len; ++c) {
                    const float v = xs[c];
                    t0[c] += a0 * v;
                    t1[c] += a1 * v;
                    t2[c] += a2 * v;
                    t3[c] += a3 * v;
                }
            }
            if (!any) continue;
            float * tk[4] = { t0, t1, t2, t3 };
            for (int64_t k = 0; k < nr; ++k) {
                const int64_t r = r0 + k;
                float * dst = triu + row_off(r);       // dst[j] = H[r][r + j]
                const float * src = tk[k] + k;         // tmp column index c = (r + j) - r0
                for (int64_t j = 0; j < K - r; ++j) dst[j] += src[j];
            }
        }
    };
    std::vector<std::thread> pool;
    pool.reserve((size_t) nt - 1);
    int tid = 1;
    try {
        for (; tid < nt; ++tid) pool.emplace_back(worker, tid);
    } catch (const std::system_error &) {
        // Keep the partition fixed while earlier workers are running.
        for (; tid < nt; ++tid) worker(tid);
    }
    worker(0);
    for (auto & th : pool) th.join();
    return true;
}

// ---- ranking --------------------------------------------------------------------------------------------------------------------------

double hd_energy_diag(const float * W, int64_t M, int64_t K, const double * d) {
    double e = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        const float * w = W + (size_t) r * (size_t) K;
        for (int64_t c = 0; c < K; ++c) e += d[c] * (double) w[c] * (double) w[c];
    }
    return e;
}

void hd_rank(std::vector<HdRankRow> & rows) {
    std::stable_sort(rows.begin(), rows.end(), [](const HdRankRow & a, const HdRankRow & b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
}

size_t hd_select_count(const std::vector<HdRankRow> & ranked, int64_t K, uint64_t budget_bytes, int64_t top_n) {
    if (K <= 0 || K > AMPCAL_MAX_K) return 0;
    const uint64_t per = hd_bytes_per_expert(K);
    size_t n = 0;
    uint64_t used = 0;
    for (const auto & r : ranked) {
        (void) r;
        if (top_n > 0 && (int64_t) n >= top_n) break;
        if (budget_bytes > 0 && per > budget_bytes - used) break;
        used += per;
        ++n;
    }
    return n;
}

// ---- encoder overlay ------------------------------------------------------------------------------------------------------------------

bool hd_parse_paths(const std::string & list, std::vector<std::string> & paths) {
    if (list.empty() || list.front() == ',' || list.back() == ',' || list.find(",,") != std::string::npos) return false;
    std::istringstream in(list);
    std::string path;
    while (std::getline(in, path, ',')) paths.push_back(path);
    return true;
}

bool hd_parse_shrink(const std::string & value, double & alpha) {
    char * end = nullptr;
    errno = 0;
    alpha = std::strtod(value.c_str(), &end);
    return end != value.c_str() && *end == 0 && errno != ERANGE && std::isfinite(alpha) && alpha >= 0;
}

bool HdOverlay::open(const std::vector<std::string> & paths, const std::array<uint8_t, 32> & expect_model, std::string * err,
                     bool allow_degraded, uint64_t expect_model_size) {
    readers_.clear(); paths_.clear(); by_name_.clear(); cached_name_.clear(); cached_.clear();
    n_hits_ = 0;
    n_count_mismatches_ = 0;
    any_degraded_ = false;
    for (const auto & p : paths) {
        auto r = std::make_unique<AmpCalReader>();
        std::string e;
        if (!r->open(p, &e)) { if (err) *err = "--hess-down-full '" + p + "': " + e; return false; }
        if (r->meta().model_sha256 != expect_model || (expect_model_size != 0 && r->meta().model_file_size != expect_model_size)) {
            if (err) *err = "--hess-down-full '" + p + "' was calibrated on another model (fingerprint " + Sha256::to_hex(r->meta().model_sha256) +
                            " size " + std::to_string((unsigned long long) r->meta().model_file_size) +
                            ", main calibration " + Sha256::to_hex(expect_model) +
                            (expect_model_size != 0 ? (" size " + std::to_string((unsigned long long) expect_model_size)) : std::string()) + ")";
            return false;
        }
        if (!amp_check_degraded_cal(r->meta(), p, "HESSDOWN overlay", allow_degraded, &e)) {
            if (err) *err = "--hess-down-full: " + e;
            return false;
        }
        any_degraded_ = any_degraded_ || r->meta().degraded;
        size_t n5 = 0;
        for (const auto & te : r->meta().hess_toc) {
            if (te.kind != AMP_HESS_MOE_SUBSET_FULL) continue;
            if (!hd_is_down_weight(te.rep_name)) {
                if (err) *err = "--hess-down-full: unexpected subset tensor '" + te.rep_name + "'";
                return false;
            }
            by_name_[te.rep_name].push_back({ readers_.size(), te.group_id });
            ++n5;
        }
        if (n5 == 0) { if (err) *err = "--hess-down-full '" + p + "' holds no MOE_SUBSET_FULL group (not a --hessdown-select output)"; return false; }
        readers_.push_back(std::move(r));
        paths_.push_back(p);
    }
    return true;
}

std::string HdOverlay::identity() const {
    std::string id;
    for (const auto & r : readers_) id += Sha256::to_hex(r->meta_toc_sha256()) + ",";
    return id;
}

bool HdOverlay::expected_targets(std::set<std::pair<std::string, int32_t>> & out, std::string * err) const {
    out.clear();
    for (const auto & kv : by_name_) {
        const std::string & tname = kv.first;
        for (const auto & c : kv.second) {
            std::vector<int32_t> ids;
            std::string e;
            if (!readers_[c.reader]->load_hess_subset_ids(c.gid, ids, &e)) {
                if (err) *err = "--hess-down-full '" + paths_[c.reader] + "' group " + std::to_string(c.gid) + ": " + e;
                return false;
            }
            for (int32_t id : ids) {
                if (!out.emplace(tname, id).second) {
                    if (err) *err = "--hess-down-full: '" + tname + "' expert " + std::to_string(id) + " is held by two overlay files (a shard given twice?)";
                    return false;
                }
            }
        }
    }
    return true;
}

int HdOverlay::lookup(const std::string & tensor_name, int64_t K, int64_t n_experts, int64_t expert, double shrink_alpha,
                      std::vector<double> & H_full, std::vector<double> & h_diag, std::string * err,
                      const std::vector<uint64_t> * main_raw_counts,
                      uint64_t * overlay_eff_count) {
    H_full.clear();
    h_diag.clear();
    if (overlay_eff_count) *overlay_eff_count = 0;
    if (readers_.empty()) return 0;
    if (tensor_name != cached_name_) {
        cached_.clear();
        cached_name_ = tensor_name;
        auto it = by_name_.find(tensor_name);
        if (it != by_name_.end()) {
            for (const auto & c : it->second) {
                AmpHessGroupData g;
                std::string e;
                if (!readers_[c.reader]->load_hess_group(c.gid, g, &e)) {
                    if (err) *err = "--hess-down-full '" + paths_[c.reader] + "' group " + std::to_string(c.gid) + ": " + e;
                    cached_name_.clear(); cached_.clear();
                    return -1;
                }
                if (g.K != K || g.n_experts != n_experts) {
                    if (err) *err = "--hess-down-full '" + paths_[c.reader] + "': group '" + g.rep_name + "' is K=" + std::to_string(g.K) + " E=" +
                                    std::to_string(g.n_experts) + ", the tensor is K=" + std::to_string(K) + " E=" + std::to_string(n_experts);
                    cached_name_.clear(); cached_.clear();
                    return -1;
                }
                cached_.push_back(std::move(g));
            }
        }
    }
    int found = -1;
    for (size_t i = 0; i < cached_.size(); ++i) {
        if (cached_[i].K != K || cached_[i].n_experts != n_experts) {
            if (err) *err = "--hess-down-full: cached shape mismatch for '" + tensor_name + "'";
            return -1;
        }
        if (AmpCalReader::subset_slot(cached_[i], expert) < 0) continue;
        if (found >= 0) {
            if (err) *err = "--hess-down-full: '" + tensor_name + "' expert " + std::to_string(expert) + " is held by two overlay files (a shard given twice?)";
            return -1;
        }
        found = (int) i;
    }
    if (found < 0) return 0;
    if (!AmpCalReader::reconstruct_subset_full(cached_[(size_t) found], expert, shrink_alpha, H_full, h_diag)) {
        if (err) *err = "--hess-down-full: '" + tensor_name + "' expert " + std::to_string(expert) + ": full Hessian unusable (no samples or non-finite)";
        return -1;
    }
    if (main_raw_counts && expert >= 0 && (size_t) expert < main_raw_counts->size() &&
        (size_t) expert < cached_[(size_t) found].raw_expert_counts.size()) {
        const uint64_t ov_raw   = cached_[(size_t) found].raw_expert_counts[(size_t) expert];
        const uint64_t main_raw = (*main_raw_counts)[(size_t) expert];
        if (ov_raw != main_raw) {
            ++n_count_mismatches_;
            if (n_count_mismatches_ <= 5u) {
                fprintf(stderr, "WARNING: HESSDOWN overlay raw count mismatch on '%s' expert %lld (overlay=%llu, main cal=%llu; different corpus or token count?)\n",
                        tensor_name.c_str(), (long long) expert, (unsigned long long) ov_raw, (unsigned long long) main_raw);
            }
        }
    }
    if (overlay_eff_count) {
        *overlay_eff_count = cached_[(size_t) found].expert_counts[(size_t) expert];
    }
    ++n_hits_;
    return 1;
}

} // namespace amp
