// ai4-v3-slice-bench: byte-compare and stage-timing harness for the AITk / v3 GPU encoder.
//
// Reads expert slices straight out of a GGUF (any ggml type with a to_float, e.g. Q8_0), builds a Hessian plan, encodes each
// slice with ai4_v3_cuda_encode_tensor_ex() exactly the way llama-amp-quantize does (plan -> encode -> CPU verify), writes the
// concatenated encoded bytes to --out (compare with sha256sum) and prints per-stage wall time.
//
// Without --cal the Hessian is generated from a seed:
// full : H = Dh * (sum_i s_i u_i u_i^T + eps I) * Dh   (low-rank decaying spectrum, log-normal channel energies, a few outliers)
// diag : the diagonal of that same H
// none : unweighted (no plan)
// A fixed seed gives the same H for old and new binaries, so the output bytes are comparable.
//
// [HESSDOWN] --cal FILE uses the calibration's own slice Hessian (full or diagonal, as llama-amp-quantize does, with its initial
// and rare-expert damping). --hess-down-full a.ampcal[,b] (+ --hess-down-shrink alpha) replaces it with the overlay's full Hessian
// for the experts it holds. Every slice also reports its TRUE weighted error tr(E H E^T) / tr(W H W^T) under the overlay's RAW
// full Hessian (alpha 0) when one exists, so a diag arm and a full arm can be compared on the same metric:
//   ai4-v3-slice-bench --cal main.ampcal --hess-down-full sub.ampcal --tensor blk.18.ffn_down_exps.weight --slices 5,295 ...  (full arm)
//   ai4-v3-slice-bench --cal main.ampcal --eval-full sub.ampcal      --tensor ...                                             (diag arm)
#include "ai4_v3_encode.h"
#include "../amp-quant/amp_cal_format.h"
#include "../amp-quant/amp_hessdown.h"
#include "../amp-quant/amp_encfix_c.h"
#include "../amp-quant/amp_portability.h"
#include "ggml-ai4-decode.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;
static double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

static bool parse_slices(const std::string & s, std::vector<int> & slices) {
    slices.clear();
    if (s.empty()) return false;
    const char * p = s.data();
    const char * end = p + s.size();
    while (p <= end) {
        const char * comma = std::find(p, end, ',');
        if (comma == p || *p < '0' || *p > '9') return false;
        int id = -1;
        const auto result = std::from_chars(p, comma, id);
        if (result.ec != std::errc() || result.ptr != comma || id < 0) return false;
        slices.push_back(id);
        if (comma == end) break;
        p = comma + 1;
        if (p == end) return false;
    }
    return !slices.empty();
}

// Deterministic synthetic Hessian (see header comment). H is [K,K] row-major FP64.
static void make_hessian(int64_t K, uint64_t seed, std::vector<double> & H, std::vector<double> & hd) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> scale((size_t) K);
    for (int64_t i = 0; i < K; ++i) scale[(size_t) i] = std::exp(0.8 * nd(rng));
    for (int j = 0; j < 4; ++j) scale[(size_t) (rng() % (uint64_t) K)] *= 25.0; // outlier channels
    const int R = 48;
    std::vector<double> U((size_t) R * (size_t) K);
    for (auto & x : U) x = nd(rng);
    std::vector<double> s((size_t) R);
    for (int i = 0; i < R; ++i) s[(size_t) i] = 4.0 / std::pow(1.0 + i, 0.9);
    H.assign((size_t) K * (size_t) K, 0.0);
    for (int i = 0; i < R; ++i) {
        const double * u = &U[(size_t) i * (size_t) K];
        for (int64_t a = 0; a < K; ++a) {
            const double sa = s[(size_t) i] * u[a];
            double * row = &H[(size_t) a * (size_t) K];
            for (int64_t b = 0; b < K; ++b) row[b] += sa * u[b];
        }
    }
    for (int64_t a = 0; a < K; ++a) {
        H[(size_t) a * (size_t) K + (size_t) a] += 0.5;
        for (int64_t b = 0; b < K; ++b) H[(size_t) a * (size_t) K + (size_t) b] *= scale[(size_t) a] * scale[(size_t) b];
    }
    hd.resize((size_t) K);
    for (int64_t a = 0; a < K; ++a) hd[(size_t) a] = H[(size_t) a * (size_t) K + (size_t) a];
}

int main(int argc, char ** argv) {
    const auto proc_t0 = clk::now();
    std::string gguf_path, tensor, fmt = "ait3_u", mode_s = "auto", hess_s = "full", out_path, slices_s = "0,1";
    std::string cal_path;
    std::vector<std::string> hd_list, eval_list;
    bool have_shrink = false;
    bool allow_degraded_cal = false;
    double hd_alpha = 1.0;
    double damp_arg = 0.05;
    bool damp_explicit = false;
    double damp_floor = 0.025;
    bool damp_floor_explicit = false;
    bool mm_reuse_seam = false;
    bool mm_on_subblk = false;
    int lookahead = 16;
    uint64_t seed = 1234;
    int verify = 1, warmup = 1, reps = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--gguf") gguf_path = next();
        else if (a == "--cal") { cal_path = next(); if (cal_path.empty()) return 2; }
        else if (a == "--hess-down-full" || a == "--eval-full") {
            if (!amp::hd_parse_paths(next(), a == "--eval-full" ? eval_list : hd_list)) {
                fprintf(stderr, "%s needs a nonempty list of file paths\n", a.c_str());
                return 2;
            }
        }
        else if (a == "--hess-down-shrink") {
            have_shrink = true;
            if (!amp::hd_parse_shrink(next(), hd_alpha)) { fprintf(stderr, "invalid shrink alpha\n"); return 2; }
        }
        else if (a == "--allow-degraded-cal") allow_degraded_cal = true;
        else if (a == "--tensor") tensor = next();
        else if (a == "--fmt") fmt = next();
        else if (a == "--slices") slices_s = next();
        else if (a == "--mode") mode_s = next();
        else if (a == "--hess") hess_s = next();
        else if (a == "--out") out_path = next();
        else if (a == "--seed") seed = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--damp") {
            const std::string v = next();
            char * ep = nullptr;
            damp_arg = std::strtod(v.c_str(), &ep);
            if (v.empty() || !ep || *ep != '\0' || !std::isfinite(damp_arg) || damp_arg < 0.0) {
                fprintf(stderr, "invalid --damp '%s'\n", v.c_str());
                return 2;
            }
            damp_explicit = true;
        }
        else if (a == "--damp-floor") {
            const std::string v = next();
            char * ep = nullptr;
            damp_floor = std::strtod(v.c_str(), &ep);
            if (v.empty() || !ep || *ep != '\0' || !std::isfinite(damp_floor) || damp_floor < 0.0) {
                fprintf(stderr, "invalid --damp-floor '%s'\n", v.c_str());
                return 2;
            }
            damp_floor_explicit = true;
        }
        else if (a == "--mm-reuse-seam") mm_reuse_seam = true;
        else if (a == "--mm-on-subblk") mm_on_subblk = true;
        else if (a == "--lookahead") {
            lookahead = std::atoi(next().c_str());
            if (lookahead < 1 || lookahead > 64) { fprintf(stderr, "invalid --lookahead (expected 1..64)\n"); return 2; }
        }
        else if (a == "--verify") verify = std::atoi(next().c_str());
        else if (a == "--warmup") warmup = std::atoi(next().c_str());
        else if (a == "--reps") reps = std::atoi(next().c_str());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (gguf_path.empty() || tensor.empty()) {
        fprintf(stderr, "usage: %s --gguf F --tensor NAME --fmt ait3_u --slices 0,1 [--mode auto|blk8|auto_blk8|mm|sub8|sub16|sub32] [--hess full|diag|none | --cal F [--hess-down-full A[,B]] [--hess-down-shrink a] [--eval-full A[,B]] [--allow-degraded-cal]] "
                        "[--seed N] [--damp D] [--damp-floor F] [--mm-reuse-seam] [--mm-on-subblk] [--lookahead N] [--verify 0|1] [--warmup 0|1] [--reps N] [--out FILE]\n"
                        "env:   AMP_GGUF_FP_CACHE=<path>  opt-in cross-process (basename, size, mtime_ns) -> sha256 cache file to avoid re-hashing large GGUFs across invocations (off by default)\n", argv[0]);
        return 2;
    }
    std::vector<int> slices;
    if (!parse_slices(slices_s, slices)) {
        fprintf(stderr, "--slices requires comma-separated nonnegative decimal expert IDs (e.g. 0,1)\n");
        return 2;
    }
    const ggml_type type = ai4_v3_parse_type(fmt.c_str());
    if (!ai4_v3_is_v3_type(type)) { fprintf(stderr, "bad fmt %s\n", fmt.c_str()); return 2; }
    ai4_v3_encode_opts o;
    if (mode_s == "auto") o.ldlq_mode = AI4_V3_LDLQ_AUTO;
    else if (mode_s == "blk8") o.ldlq_mode = AI4_V3_LDLQ_BLK8;
    else if (mode_s == "auto_blk8") o.ldlq_mode = AI4_V3_LDLQ_AUTO_BLK8;
    else if (mode_s == "mm") o.ldlq_mode = AI4_V3_LDLQ_MM_VITERBI;
    else if (mode_s == "sub8") o.ldlq_mode = AI4_V3_LDLQ_SUBBLK8;
    else if (mode_s == "sub16") o.ldlq_mode = AI4_V3_LDLQ_SUBBLK16;
    else if (mode_s == "sub32") o.ldlq_mode = AI4_V3_LDLQ_SUBBLK32;
    else { fprintf(stderr, "bad mode\n"); return 2; }
    o.hess_scale = true;
    o.refine_passes = 2;
    o.mm_iters = 2;
    o.mm_reuse_seam = mm_reuse_seam;
    o.mm_on_subblk = mm_on_subblk;
    o.sub16_lookahead = lookahead;
    o.n_threads = 4;

    struct ggml_context * ctx = nullptr;
    gguf_init_params gp = { /*no_alloc=*/true, &ctx };
    gguf_context * gf = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gf) { fprintf(stderr, "cannot open %s\n", gguf_path.c_str()); return 2; }
    const int64_t tid = gguf_find_tensor(gf, tensor.c_str());
    ggml_tensor * t = ggml_get_tensor(ctx, tensor.c_str());
    if (tid < 0 || !t) { fprintf(stderr, "tensor %s not found\n", tensor.c_str()); return 2; }
    const int64_t K = t->ne[0], M = t->ne[1], E = std::max<int64_t>(1, t->ne[2]);
    for (int e : slices) {
        if (e >= E) {
            fprintf(stderr, "expert ID %d out of range for %lld experts\n", e, (long long) E);
            return 2;
        }
    }
    const size_t row_bytes = ggml_row_size(t->type, K);
    const size_t slice_bytes = row_bytes * (size_t) M;
    const uint64_t base = (uint64_t) gguf_get_data_offset(gf) + (uint64_t) gguf_get_tensor_offset(gf, tid);
    const auto * tr = ggml_get_type_traits(t->type);
    if (!tr || !tr->to_float) { fprintf(stderr, "no to_float for source type\n"); return 2; }
    const size_t enc_bytes = ai4_v3_tensor_nbytes(type, M, K);
    const int rb = ai4_v3_rot_size(type, K);
    if (!cal_path.empty()) hess_s = "cal";
    printf("tid=%lld shard56=%lld tensor %s K=%lld M=%lld E=%lld src=%s fmt=%s mode=%s hess=%s rb=%d enc_bytes/slice=%zu\n", (long long) tid, (long long) (tid % 56), tensor.c_str(), (long long) K,
           (long long) M, (long long) E, ggml_type_name(t->type), fmt.c_str(), mode_s.c_str(), hess_s.c_str(), rb, enc_bytes);

    if (have_shrink && hd_list.empty()) { fprintf(stderr, "--hess-down-shrink needs --hess-down-full\n"); return 2; }
    std::string fp_cache_path;
    if (const char * fce = std::getenv("AMP_GGUF_FP_CACHE"); fce && fce[0] != '\0' && std::strcmp(fce, "0") != 0) {
        if (std::strcmp(fce, "1") == 0) {
            fprintf(stderr, "WARNING: AMP_GGUF_FP_CACHE expects a cache file path (got '1'); hashing directly\n");
        } else {
            fp_cache_path = fce;
        }
    }
    std::vector<amp::AmpPathRole> inputs = { { "--gguf", gguf_path }, { "--cal", cal_path } };
    for (const auto & path : hd_list) inputs.push_back({ "--hess-down-full", path });
    for (const auto & path : eval_list) inputs.push_back({ "--eval-full", path });
    std::vector<amp::AmpPathRole> outputs = { { "--out", out_path } };
    if (!fp_cache_path.empty()) outputs.push_back({ "AMP_GGUF_FP_CACHE", fp_cache_path });
    const auto clash = amp::amp_find_path_alias(outputs, inputs);
    if (!clash.empty()) { fprintf(stderr, "ERROR: %s\n", clash.c_str()); return 2; }
    amp::AmpHessGroupData group;
    amp::HdOverlay hd_ov, eval_only;
    auto & ev_ov = (eval_list.empty() || eval_list == hd_list) ? hd_ov : eval_only;
    if (!cal_path.empty()) {
        amp::AmpCalReader reader;
        std::string err;
        if (!reader.open(cal_path, &err) || reader.has_subset_groups() || !reader.load_hess_group(reader.find_group_for_tensor(tensor), group, &err) || group.K != K || group.n_experts != E) {
            fprintf(stderr, "missing or incompatible calibration for %s %s\n", tensor.c_str(), err.c_str());
            return 2;
        }
        std::array<uint8_t, 32> fingerprint{};
        uint64_t file_size = 0;
        bool fp_cache_hit = false;
        std::string fp_warn;
        if (!amp::fingerprint_gguf_header_cached(gguf_path, fp_cache_path, fingerprint, file_size, &fp_cache_hit, &fp_warn) ||
                fingerprint != reader.meta().model_sha256 || file_size != reader.meta().model_file_size) {
            fprintf(stderr, "model fingerprint mismatch\n");
            return 2;
        }
        if (!fp_warn.empty()) fprintf(stderr, "WARNING: %s\n", fp_warn.c_str());
        if (!fp_cache_path.empty()) {
            printf("gguf fingerprint: cache %s (%s)\n", fp_cache_hit ? "HIT" : "MISS -> updated", fp_cache_path.c_str());
        }
        if (!amp::amp_check_degraded_cal(reader.meta(), cal_path, "calibration", allow_degraded_cal, &err)) {
            fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
        if (type == GGML_TYPE_AIF25_V3 || type == GGML_TYPE_AIF25_V3_128) o.min_cos = 0.90;
        if (!hd_list.empty() && !hd_ov.open(hd_list, reader.meta().model_sha256, &err, allow_degraded_cal, reader.meta().model_file_size)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
        if (!eval_list.empty() && eval_list != hd_list && !eval_only.open(eval_list, reader.meta().model_sha256, &err, allow_degraded_cal, reader.meta().model_file_size)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
        hess_s = hd_list.empty() ? "cal" : "cal+hessdown";
        printf("hessian from %s%s (shrink alpha %.3g)\n", cal_path.c_str(), hd_list.empty() ? "" : " + overlay", hd_alpha);
    } else if (!hd_list.empty() || !eval_list.empty()) {
        fprintf(stderr, "--hess-down-full / --eval-full need --cal\n");
        return 2;
    }
    std::vector<double> H, hd;
    if (cal_path.empty() && hess_s != "none") {
        auto t0 = clk::now();
        make_hessian(K, seed, H, hd);
        printf("hessian synthetic seed=%llu gen_ms=%.0f\n", (unsigned long long) seed, ms_since(t0));
        if (hess_s == "diag") { H.clear(); H.shrink_to_fit(); }
    }

    if (slices.empty() || reps < 1 || slices.size() > (size_t) (INT32_MAX - 1) / reps || enc_bytes == 0) return 2;
    double sum_werr = 0.0; int n_werr = 0;
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) return 2;
    std::vector<uint8_t> raw(slice_bytes);
    std::vector<float> W((size_t) M * (size_t) K);
    std::vector<uint8_t> enc(enc_bytes);
    std::ofstream fout;
    if (!out_path.empty()) {
        fout.open(out_path, std::ios::binary | std::ios::trunc);
        if (!fout) { fprintf(stderr, "cannot open output '%s'\n", out_path.c_str()); return 2; }
    }

    double sum_load = 0, sum_plan = 0, sum_enc = 0, sum_gpu = 0, sum_ver = 0;
    int n_run = 0;
    clk::time_point timed_t0{};
    bool timed_started = false;
    const int total_iters = (warmup ? 1 : 0) + (int) slices.size() * reps;
    for (int it = 0; it < total_iters; ++it) {
        const bool is_warm = warmup && it == 0;
        if (!is_warm && !timed_started) { timed_t0 = clk::now(); timed_started = true; }
        const int e = is_warm ? slices[0] : slices[(size_t) (it - (warmup ? 1 : 0)) % slices.size()];
        const bool write_out = !is_warm && ((it - (warmup ? 1 : 0)) < (int) slices.size());
        auto t0 = clk::now();
        fin.seekg((std::streamoff) (base + (uint64_t) e * slice_bytes), std::ios::beg);
        if (!fin.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) slice_bytes)) {
            fprintf(stderr, "read failed\n");
            return 2;
        }
        for (int64_t r = 0; r < M; ++r) tr->to_float(raw.data() + (size_t) r * row_bytes, W.data() + (size_t) r * (size_t) K, K);
        const double t_load = ms_since(t0);

        auto t1 = clk::now();
        ai4_v3_hess_plan plan;
        const ai4_v3_hess_plan * plan_ptr = nullptr;
        bool from_overlay = false;
        double damp = damp_floor_explicit ? std::max(damp_arg, damp_floor) : damp_arg;
        if (!cal_path.empty()) {
            std::string err;
            uint64_t ov_eff_cnt = 0;
            const int hr = hd_ov.empty() ? 0 : hd_ov.lookup(tensor, K, E, e, hd_alpha, H, hd, &err, &group.raw_expert_counts, &ov_eff_cnt);
            if (hr < 0) { fprintf(stderr, "%s\n", err.c_str()); return 3; }
            if (hr == 0 && !amp::AmpCalReader::reconstruct_slice_hess(group, E > 1 ? e : -1, H, hd)) {
                H.clear();
                if (!amp::AmpCalReader::reconstruct_slice_diag(group, E > 1 ? e : 0, hd)) { fprintf(stderr, "no Hessian for slice %d\n", e); return 3; }
            }
            from_overlay = hr == 1;
            if (damp_explicit) {
                damp = damp_floor_explicit ? std::max(damp_arg, damp_floor) : damp_arg;
            } else {
                // llama-amp-quantize's first rung: max(damp_floor, 0.025 when max/median <= 500 else 0.05); raised for rare experts
                // using the evidence count of the Hessian actually used (overlay vs main calibration).
                damp = std::max(amp::amp_initial_damp(hd), damp_floor);
                if (from_overlay) {
                    damp = amp::amp_moe_expert_init_damp(damp, ov_eff_cnt, K, true);
                } else if (E > 1 && (size_t) e < group.expert_counts.size()) {
                    damp = amp::amp_moe_expert_init_damp(damp, group.expert_counts[(size_t) e], K, true);
                }
            }
        }
        if (hess_s != "none") {
            bool ok;
            if (!H.empty()) ok = ai4_v3_build_hess_plan_gpu_fp64(H.data(), K, rb, type, damp, nullptr, plan);
            else            ok = ai4_v3_build_hess_plan_diag_fp64(hd.data(), K, rb, type, damp, nullptr, plan);
            if (!ok) { fprintf(stderr, "plan build failed\n"); return 3; }
            plan_ptr = &plan;
            if (type == GGML_TYPE_AIF25_V3) {
                const auto sub = std::count_if(plan.intra_gain_db.begin(), plan.intra_gain_db.end(), [](float g) { return g > 0.45f; });
                printf("slice %d damp=%.6f auto_sub16=%lld/%zu\n", e, damp, (long long) sub, plan.intra_gain_db.size());
            }
        }
        const double t_plan = ms_since(t1);

        ai4_v3_encode_opts oo = o;
        oo.ldlq_damp = damp;
        auto t2 = clk::now();
        float gpu_ms = 0.0f;
        std::fill(enc.begin(), enc.end(), (uint8_t) 0);
        const int rc = ai4_v3_cuda_encode_tensor_ex(type, W.data(), M, K, plan_ptr, nullptr, oo, enc.data(), enc.size(), &gpu_ms);
        const double t_enc = ms_since(t2);
        if (rc != 0) { fprintf(stderr, "encode rc=%d\n", rc); return 4; }

        double t_ver = 0.0, cosmin = -1.0, sqnr = 0.0;
        if (verify) {
            auto t3 = clk::now();
            ai4_v3_verify_stats vs = ai4_v3_verify_dequant_cpu(type, W.data(), enc.data(), enc.size(), M, K, oo.min_cos, true);
            if (!cal_path.empty() && (!vs.ok || vs.nan_count != 0)) {
                fprintf(stderr, "slice %d failed verification at damping %.4g (min_cos %.4g, nonfinite %lld)\n", e, damp, vs.min_cos, (long long) vs.nan_count);
                return 4;
            }
            t_ver = ms_since(t3);
            cosmin = vs.min_cos;
            sqnr = vs.sqnr_db;
        }
        // [HESSDOWN] true weighted error under the overlay's RAW full Hessian (same metric for both arms)
        double werr = -1.0;
        if (!ev_ov.empty() && !is_warm) {
            std::vector<double> He, hde;
            std::string err;
            const int er = ev_ov.lookup(tensor, K, E, e, 0.0, He, hde, &err, &group.raw_expert_counts);
            if (er < 0) { fprintf(stderr, "%s\n", err.c_str()); return 3; }
            if (er == 0 && !eval_list.empty()) { fprintf(stderr, "missing evaluation Hessian for slice %d\n", e); return 3; }
            if (er == 1) {
                if (M <= 0 || M % 16 != 0 || enc.size() % (size_t) (M / 16) != 0) {
                    fprintf(stderr, "fullH_werr requires M > 0 and M %% 16 == 0 (got M=%lld)\n", (long long) M);
                    return 3;
                }
                std::vector<float> Wq((size_t) M * (size_t) K);
                const size_t slab_b = enc.size() / (size_t) (M / 16);
                for (int64_t g = 0; g < M / 16; ++g)
                    if (!ggml_ai4_dequantize_slab(type, enc.data() + (size_t) g * slab_b, K, 0, Wq.data() + (size_t) (g * 16 * K))) { fprintf(stderr, "dequant failed\n"); return 3; }
                std::vector<double> row_num((size_t) M, 0.0), row_den((size_t) M, 0.0);
#ifdef _OPENMP
#pragma omp parallel
#endif
                {
                    std::vector<double> ev((size_t) K), wv((size_t) K);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (int64_t r = 0; r < M; ++r) {
                        for (int64_t c = 0; c < K; ++c) { wv[(size_t) c] = W[(size_t) (r * K + c)]; ev[(size_t) c] = wv[(size_t) c] - (double) Wq[(size_t) (r * K + c)]; }
                        double rn = 0.0, rd = 0.0;
                        for (int64_t a2 = 0; a2 < K; ++a2) {
                            const double * hr2 = He.data() + (size_t) a2 * (size_t) K;
                            double se = 0.0, sw = 0.0;
                            for (int64_t b2 = 0; b2 < K; ++b2) { se += hr2[b2] * ev[(size_t) b2]; sw += hr2[b2] * wv[(size_t) b2]; }
                            rn += ev[(size_t) a2] * se; rd += wv[(size_t) a2] * sw;
                        }
                        row_num[(size_t) r] = rn;
                        row_den[(size_t) r] = rd;
                    }
                }
                double num = 0.0, den = 0.0;
                for (int64_t r = 0; r < M; ++r) { num += row_num[(size_t) r]; den += row_den[(size_t) r]; }
                werr = den > 0.0 ? num / den : -1.0;
                if (!std::isfinite(werr) || werr < 0.0) { fprintf(stderr, "invalid full-H error for slice %d\n", e); return 3; }
                sum_werr += werr;
                ++n_werr;
            }
        }
        if (write_out && fout.is_open() && !fout.write(reinterpret_cast<const char *>(enc.data()), (std::streamsize) enc.size()).flush()) return 2;
        printf("%s slice %d load=%.1f plan=%.1f enc=%.1f (gpu_events=%.1f) verify=%.1f ms  min_cos=%.4f sqnr=%.2f dB  h=%s damp=%.4f fullH_werr=%.6f\n",
               is_warm ? "warm" : "run ", e, t_load, t_plan, t_enc, (double) gpu_ms, t_ver, cosmin, sqnr,
               from_overlay ? "overlay-full" : (H.empty() ? (hd.empty() ? "none" : "diag") : "cal-full"), damp, werr);
        if (!is_warm) { sum_load += t_load; sum_plan += t_plan; sum_enc += t_enc; sum_gpu += gpu_ms; sum_ver += t_ver; ++n_run; }
    }
    if (!hd_ov.empty() && hd_ov.n_hits() == 0) {
        fprintf(stderr, "no selected slice used the requested HESSDOWN overlay\n");
        return 3;
    }
    if (hd_ov.n_count_mismatches() > 0 || (&ev_ov != &hd_ov && ev_ov.n_count_mismatches() > 0)) {
        fprintf(stderr, "WARNING: HESSDOWN overlay raw routing counts differed from main calibration on %llu lookup(s)\n",
                (unsigned long long) (hd_ov.n_count_mismatches() + (&ev_ov != &hd_ov ? ev_ov.n_count_mismatches() : 0u)));
    }
    if (n_werr > 0) printf("HESSDOWN mean fullH_werr over %d slice(s) = %.6f (%s)\n", n_werr, sum_werr / n_werr, hd_ov.empty() ? "calibration arm" : "overlay arm");
    const double stages_ms = sum_load + sum_plan + sum_enc + sum_ver;
    const double loop_wall_ms = timed_started ? ms_since(timed_t0) : stages_ms;
    const double proc_wall_ms = ms_since(proc_t0);
    printf("SUMMARY n=%d wall_ms=%.1f stages_ms=%.1f proc_wall_ms=%.1f load=%.1f plan=%.1f enc_call=%.1f gpu_events=%.1f verify=%.1f  (enc_call share %.1f%%, gpu_events share %.1f%%)\n",
           n_run, loop_wall_ms, stages_ms, proc_wall_ms, sum_load, sum_plan, sum_enc, sum_gpu, sum_ver,
           100.0 * sum_enc / std::max(1e-9, loop_wall_ms), 100.0 * sum_gpu / std::max(1e-9, loop_wall_ms));
    gguf_free(gf);
    ggml_free(ctx);
    return 0;
}
