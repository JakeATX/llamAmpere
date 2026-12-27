// llama-m5-scan: per-expert measurements on the NATIVE (MXFP4) NemoChonk GGUF, before any encode.
//
// --mode nvfp4 : for every expert matrix, can its MXFP4 block scales be held exactly by NVFP4 (one UE4M3
// scale per 16, optional per-expert power-of-two shift)? Writes the per-expert verdict.
// --mode proxy : a cheap Hessian-weighted error estimate per expert for the lower tiers (uniform group-of-32
// round-to-nearest at the tier's data bits, weighted by the calibration diagonal when --cal
// is given). It RANKS experts; it does not predict the real encoder's error, and says so.
//
// Output (TSV, one row per expert matrix; llama-m5-plan reads columns 1-4, rows of one expert are averaged):
// layer  expert  tier  rel_mse  matrix  exact  scale_spread  shift_pow2  flushed  saturated
//
// (one expert matrix at a time, ~1.7 MB), never the whole tensor, so RAM stays under ~200 MB per thread.

#include "amp_cal_format.h"
#include "amp_m5_tiers.h"
#include "amp_portability.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Args {
    std::string model, out, mode = "nvfp4", shift = "pow2", cal;
    std::vector<std::string> tiers;   // proxy tiers
    int layer_lo = 0, layer_hi = 1 << 20;
    int threads  = 4;
    bool subnormal = true;
    bool allow_unweighted = false; // explicit: proxy rows may be unweighted when --cal cannot supply a diagonal
};

void usage() {
    printf("llama-m5-scan -m native.gguf --out scan.tsv [--mode nvfp4|proxy] [--shift none|pow2] [--no-subnormal]\n"
           "              [--tiers aif25,ait2] [--cal model.ampcal] [--layers a-b] [-t threads]\n"
           "              [--allow-unweighted-proxy]  (EXPLICIT: with --cal, experts whose Hessian diagonal is missing are scanned unweighted and marked weighted=0)\n");
}

bool parse(int argc, char ** argv, Args & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto nx = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : nullptr; };
        if (k == "-m")                   { const char * v = nx(); if (!v) return false; a.model = v; }
        else if (k == "--out")           { const char * v = nx(); if (!v) return false; a.out = v; }
        else if (k == "--mode")          { const char * v = nx(); if (!v) return false; a.mode = v; }
        else if (k == "--shift")         { const char * v = nx(); if (!v) return false; a.shift = v; }
        else if (k == "--cal")           { const char * v = nx(); if (!v) return false; a.cal = v; }
        else if (k == "--no-subnormal")  a.subnormal = false;
        else if (k == "--allow-unweighted-proxy") a.allow_unweighted = true;
        else if (k == "-t") {
            const char * v = nx();
            if (!v || !v[0] || std::isspace((unsigned char) v[0])) return false;
            errno = 0; char * endp = nullptr;
            const long tv = std::strtol(v, &endp, 10);
            if (!endp || endp == v || *endp != '\0' || errno == ERANGE || tv < 1 || tv > INT32_MAX) return false;
            a.threads = (int) tv;
        } else if (k == "--layers") {
            const char * v = nx();
            if (!v || !v[0] || std::isspace((unsigned char) v[0])) return false;
            const char * dash = std::strchr(v, '-');
            if (!dash || dash == v || !dash[1]) return false;
            errno = 0; char * e0 = nullptr; char * e1 = nullptr;
            const long lo = std::strtol(v, &e0, 10);
            const long hi = std::strtol(dash + 1, &e1, 10);
            if (errno == ERANGE || e0 != dash || !e1 || *e1 != '\0' || lo < 0 || hi < lo || hi > INT32_MAX) return false;
            a.layer_lo = (int) lo;
            a.layer_hi = (int) hi;
        }
        else if (k == "--tiers") {
            const char * v = nx(); if (!v) return false;
            std::string s = v, cur;
            for (char c : s + ",") { if (c == ',') { if (!cur.empty()) a.tiers.push_back(cur); cur.clear(); } else cur += c; }
        } else return false;
    }
    return !a.model.empty() && !a.out.empty() && (a.mode == "nvfp4" || a.mode == "proxy") && (a.shift == "none" || a.shift == "pow2");
}

// Uniform symmetric group-of-32 round-to-nearest with a real-valued level count; returns the weighted relative error.
double proxy_rel_mse(const std::vector<float> & W, int64_t K, int64_t M, double data_bits, const std::vector<double> * h_diag) {
    const double L = std::max(2.0, std::pow(2.0, data_bits));
    double num = 0.0, den = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        const float * w = W.data() + (size_t) r * (size_t) K;
        for (int64_t g = 0; g < K; g += 32) {
            float amax = 0.0f;
            for (int64_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(w[g + j]));
            const double step = amax > 0.0f ? 2.0 * (double) amax / (L - 1.0) : 1.0;
            for (int64_t j = 0; j < 32; ++j) {
                const double x = w[g + j];
                const double q = amax > 0.0f ? std::round(x / step) * step : 0.0;
                const double hc = h_diag ? (*h_diag)[(size_t) (g + j)] : 1.0;
                num += hc * (x - q) * (x - q);
                den += hc * x * x;
            }
        }
    }
    return den > 0.0 ? num / den : 0.0;
}

} // namespace

// Same rule as llama-amp-quantize: weakly_canonical (symlinks) + fs::equivalent (hard links) + lexical.
static bool paths_alias(const std::string & x, const std::string & y) {
    if (x.empty() || y.empty()) return false;
    std::error_code e1, e2, e3;
    const fs::path px = fs::weakly_canonical(fs::path(x), e1), py = fs::weakly_canonical(fs::path(y), e2);
    if (!e1 && !e2 && px == py) return true;
    if (fs::exists(x, e1) && fs::exists(y, e2) && fs::equivalent(x, y, e3)) return true;
    return fs::path(x).lexically_normal() == fs::path(y).lexically_normal();
}

int main(int argc, char ** argv) {
    Args a;
    if (!parse(argc, argv, a)) { usage(); return 2; }
    if (paths_alias(a.out, a.model) || paths_alias(a.out, a.cal)) {
        fprintf(stderr, "ERROR: --out '%s' aliases the model or the calibration file; refusing to truncate an input\n", a.out.c_str());
        return 2;
    }

    struct gguf_init_params gp = { /*no_alloc=*/true, nullptr };
    struct ggml_context * meta_ctx = nullptr;
    gp.ctx = &meta_ctx;
    struct gguf_context * gf = gguf_init_from_file(a.model.c_str(), gp);
    if (!gf) { fprintf(stderr, "ERROR: cannot read GGUF '%s'\n", a.model.c_str()); return 2; }
    const size_t data_off = gguf_get_data_offset(gf);

    amp::AmpCalReader cal;
    const bool have_cal = !a.cal.empty();
    if (have_cal) {
        std::string err;
        if (!cal.open(a.cal, &err)) { fprintf(stderr, "ERROR: --cal: %s\n", err.c_str()); return 2; }
        if (cal.has_subset_groups()) {
            fprintf(stderr, "ERROR: --cal '%s' is a HESSDOWN overlay (MOE_SUBSET_FULL); pass the full main calibration instead\n", a.cal.c_str());
            return 2;
        }
        std::array<uint8_t, 32> mfp{}; uint64_t msz = 0;
        if (!amp::fingerprint_gguf_header(a.model, mfp, msz) || mfp != cal.meta().model_sha256) {
            fprintf(stderr, "ERROR: --cal '%s' was taken from a different model than '%s' (fingerprint mismatch): a Hessian from another model would weight the wrong columns\n", a.cal.c_str(), a.model.c_str());
            return 2;
        }
        if (a.mode != "proxy") { fprintf(stderr, "ERROR: --cal only applies to --mode proxy\n"); return 2; }
    }
    std::array<uint8_t, 32> model_fp{}; uint64_t model_fp_sz = 0;
    if (!amp::fingerprint_gguf_header(a.model, model_fp, model_fp_sz)) { fprintf(stderr, "ERROR: cannot fingerprint '%s'\n", a.model.c_str()); return 2; }
    if (a.allow_unweighted && have_cal) printf("[llama-m5-scan] WARNING: --allow-unweighted-proxy: experts without a usable Hessian diagonal are scanned UNWEIGHTED (weighted=0 in the TSV)\n");
    if (a.mode == "proxy" && !have_cal) printf("[llama-m5-scan] NOTE: no --cal: every proxy row is UNWEIGHTED (weighted=0 in the TSV)\n");
    std::vector<amp::AmpM5Tier> tiers;
    if (a.mode == "proxy") {
        if (a.tiers.empty()) { fprintf(stderr, "ERROR: --mode proxy needs --tiers (e.g. aif25,ait2)\n"); return 2; }
        for (const auto & n : a.tiers) {
            amp::AmpM5Tier t; std::string err;
            if (!amp::amp_m5_find_tier(n, t, &err)) { fprintf(stderr, "ERROR: %s\n", err.c_str()); return 2; }
            tiers.push_back(t);
        }
    }

    const fs::path out_tmp = amp::make_unique_tmp_path(fs::path(a.out));
    std::ofstream out(out_tmp, std::ios::binary | std::ios::trunc);   // LF line ends on every platform
    if (!out) { fprintf(stderr, "ERROR: cannot write '%s'\n", out_tmp.string().c_str()); return 2; }
    out << "# model_fingerprint " << amp::Sha256::to_hex(model_fp) << "\n";
    out << "# mode " << a.mode << (a.mode == "proxy" ? (have_cal ? (a.allow_unweighted ? " cal-weighted-or-explicitly-unweighted" : " cal-weighted") : " unweighted") : "") << "\n";
    out << "# layer\texpert\ttier\trel_mse\tmatrix\texact\tscale_spread\tshift_pow2\tflushed\tsaturated\tweighted\n";

    const ggml_type_traits * mx = ggml_get_type_traits(GGML_TYPE_MXFP4);
    std::ifstream fin(a.model, std::ios::binary);
    if (!fin) { fprintf(stderr, "ERROR: cannot open '%s'\n", a.model.c_str()); return 2; }

    // trunk inventory shared with llama-m5-plan: trailing NextN/MTP blocks are never scanned (no calibration group, no plan entry; the encoder keeps them native)
    uint32_t scan_n_blocks = 0, scan_n_nextn = 0;
    {
        const int64_t ka = gguf_find_key(gf, "general.architecture");
        if (ka >= 0 && gguf_get_kv_type(gf, ka) == GGUF_TYPE_STRING) {
            const std::string arch = gguf_get_val_str(gf, ka);
            auto u32 = [&](const std::string & key) -> uint32_t {
                const int64_t k = gguf_find_key(gf, key.c_str());
                if (k < 0) return 0;
                switch (gguf_get_kv_type(gf, k)) {
                    case GGUF_TYPE_UINT32: return gguf_get_val_u32(gf, k);
                    case GGUF_TYPE_INT32:  return gguf_get_val_i32(gf, k) > 0 ? (uint32_t) gguf_get_val_i32(gf, k) : 0u;
                    default: return 0;
                }
            };
            scan_n_blocks = u32(arch + ".block_count"); scan_n_nextn = u32(arch + ".nextn_predict_layers");
        }
    }
    std::set<int> scan_mtp_skipped;
    std::mutex out_mu;
    uint64_t n_rows = 0, n_inexact = 0, n_matrices = 0;
    const int64_t n_tensors = gguf_get_n_tensors(gf);
    for (int64_t tid = 0; tid < n_tensors; ++tid) {
        const char * cname = gguf_get_tensor_name(gf, tid);
        const std::string name = cname;
        const bool is_up = name.find(".ffn_up_exps.weight") != std::string::npos;
        const bool is_dn = name.find(".ffn_down_exps.weight") != std::string::npos;
        if (!is_up && !is_dn) continue;
        const int layer = amp::amp_parse_layer_idx(name);
        if (layer < a.layer_lo || layer > a.layer_hi) continue;
        if (layer >= 0 && scan_n_nextn > 0 && scan_n_blocks > scan_n_nextn && (uint32_t) layer >= scan_n_blocks - scan_n_nextn) { scan_mtp_skipped.insert(layer); continue; }
        const ggml_tensor * t = ggml_get_tensor(meta_ctx, cname);
        if (!t || t->type != GGML_TYPE_MXFP4 || t->ne[2] < 2) {
            fprintf(stderr, "ERROR: '%s' is not a 3D MXFP4 expert tensor (type %s); run this on the NATIVE file\n", cname, t ? ggml_type_name(t->type) : "?");
            return 2;
        }
        const int64_t K = t->ne[0], M = t->ne[1], E = t->ne[2];
        const size_t slice = (size_t) M * ggml_row_size(t->type, K);
        const uint64_t base = (uint64_t) data_off + (uint64_t) gguf_get_tensor_offset(gf, tid);

        amp::AmpHessGroupData hg;
        bool have_h = false;
        if (have_cal && a.mode == "proxy") {
            const uint32_t gid = cal.find_group_for_tensor(name);
            have_h = gid != UINT32_MAX && cal.load_hess_group(gid, hg) && hg.K == K && hg.n_experts == E;
        }

        std::atomic<int64_t> next{0};
        std::mutex io_mu;
        auto worker = [&]() {
            std::ifstream f(a.model, std::ios::binary);
            std::vector<uint8_t> buf(slice);
            std::vector<float> W;
            for (;;) {
                const int64_t e = next.fetch_add(1);
                if (e >= E) break;
                f.seekg((std::streamoff) (base + (uint64_t) e * slice), std::ios::beg);
                f.read(reinterpret_cast<char *>(buf.data()), (std::streamsize) slice);
                if (!f) { std::lock_guard<std::mutex> lk(io_mu); fprintf(stderr, "ERROR: short read on %s expert %lld\n", cname, (long long) e); std::exit(3); }
                char line[512];
                if (a.mode == "nvfp4") {
                    amp::AmpM5RepackReport rep; std::string err;
                    if (!amp::amp_m5_mxfp4_analyze(buf.data(), K, M, a.shift == "pow2" ? amp::AMP_M5_SHIFT_POW2 : amp::AMP_M5_SHIFT_NONE, a.subnormal, rep, &err)) {
                        std::lock_guard<std::mutex> lk(io_mu); fprintf(stderr, "ERROR: %s expert %lld: %s\n", cname, (long long) e, err.c_str()); std::exit(3);
                    }
                    std::snprintf(line, sizeof(line), "%d\t%lld\tnv4\t%.6g\t%s\t%d\t%d\t%d\t%llu\t%llu\t-\n", layer, (long long) e, rep.energy_lost_rel,
                                  is_up ? "up" : "down", rep.exact ? 1 : 0, rep.spread, rep.shift_pow2,
                                  (unsigned long long) rep.n_flushed, (unsigned long long) rep.n_saturated);
                    std::lock_guard<std::mutex> lk(out_mu);
                    out << line;
                    ++n_rows; ++n_matrices; if (!rep.exact) ++n_inexact;
                } else {
                    W.resize((size_t) (M * K));
                    mx->to_float(buf.data(), W.data(), M * K);
                    std::vector<double> hd;
                    if (have_h && amp::AmpCalReader::reconstruct_slice_diag(hg, e, hd) && (int64_t) hd.size() == K) { /* weighted */ } else hd.clear();
                    if (have_cal && hd.empty() && !a.allow_unweighted) {
                        std::lock_guard<std::mutex> lk(io_mu);
                        fprintf(stderr, "ERROR: %s expert %lld: --cal was given but its Hessian diagonal is %s; refusing to write an unweighted row. Fix the calibration, or pass --allow-unweighted-proxy (explicit, marked weighted=0)\n",
                                cname, (long long) e, have_h ? "not reconstructable for this expert" : "missing, failed its checksum or has another shape (group K / expert count)");
                        std::exit(3);
                    }
                    const char * wflag = hd.empty() ? "0" : "1";
                    for (const auto & tr : tiers) {
                        const double bits = std::max(1.25, tr.nominal_bits - 0.5); // data bits without block overhead
                        const double r = proxy_rel_mse(W, K, M, bits, hd.empty() ? nullptr : &hd);
                        std::snprintf(line, sizeof(line), "%d\t%lld\t%s\t%.6g\t%s\t-\t-\t-\t-\t-\t%s\n", layer, (long long) e, tr.name.c_str(), r, is_up ? "up" : "down", wflag);
                        std::lock_guard<std::mutex> lk(out_mu);
                        out << line;
                        ++n_rows;
                    }
                    std::lock_guard<std::mutex> lk(out_mu);
                    ++n_matrices;
                }
            }
        };
        std::vector<std::thread> pool;
        for (int i = 0; i < a.threads; ++i) pool.emplace_back(worker);
        for (auto & th : pool) th.join();
        printf("[llama-m5-scan] %s: %lld experts done\n", cname, (long long) E);
        fflush(stdout);
    }
    out.close();
    if (!scan_mtp_skipped.empty()) printf("[llama-m5-scan] %zu trailing NextN/MTP routed layer(s) skipped (not part of the trunk inventory)\n", scan_mtp_skipped.size());
    if (n_matrices == 0) {
        std::error_code rec; fs::remove(out_tmp, rec);
        fprintf(stderr, "ERROR: no routed expert matrices were scanned (check --layers and that this is the native NemoChonk file); nothing written\n");
        return 3;
    }
    if (!out || !amp::atomic_replace_file(out_tmp, fs::path(a.out))) { fprintf(stderr, "ERROR: could not finish writing '%s'\n", a.out.c_str()); return 3; }
    printf("[llama-m5-scan] mode=%s matrices=%llu rows=%llu", a.mode.c_str(), (unsigned long long) n_matrices, (unsigned long long) n_rows);
    if (a.mode == "nvfp4") printf(" inexact=%llu (%.2f%%)", (unsigned long long) n_inexact, n_matrices ? 100.0 * (double) n_inexact / (double) n_matrices : 0.0);
    printf(" -> %s\n", a.out.c_str());
    if (a.mode == "proxy") printf("[llama-m5-scan] NOTE: proxy errors rank experts; they are not the real encoder's error. Spot-check with a sample encode.\n");
    gguf_free(gf);
    if (meta_ctx) ggml_free(meta_ctx);
    return 0;
}
