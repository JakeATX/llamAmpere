// ai4-v3-slice-bench: byte-compare and stage-timing harness for the AITk / v3 GPU encoder.
//
// Reads expert slices straight out of a GGUF (any ggml type with a to_float, e.g. Q8_0), builds a Hessian plan, encodes each
// slice with ai4_v3_cuda_encode_tensor_ex() exactly the way llama-amp-quantize does (plan -> encode -> CPU verify), writes the
// concatenated encoded bytes to --out (compare with sha256sum) and prints per-stage wall time.
//
// Without --cal the Hessian is generated from a seed:
//   full : H = Dh * (sum_i s_i u_i u_i^T + eps I) * Dh   (low-rank decaying spectrum, log-normal channel energies, a few outliers)
//   diag : the diagonal of that same H
//   none : unweighted (no plan)
// A fixed seed gives the same H for old and new binaries, so the output bytes are comparable.
#include "ai4_v3_encode.h"
#include "../amp-quant/amp_cal_format.h"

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

static bool parse_slices(const std::string & s, std::array<int, 2> & slices) {
    const char * begin = s.data();
    const char * end = begin + s.size();
    const auto comma = std::find(begin, end, ',');
    if (comma == end) return false;
    auto parse_id = [](const char * first, const char * last, int & id) {
        if (first == last || *first < '0' || *first > '9') return false;
        const auto result = std::from_chars(first, last, id);
        return result.ec == std::errc() && result.ptr == last;
    };
    return parse_id(begin, comma, slices[0]) && parse_id(comma + 1, end, slices[1]) && slices[0] != slices[1];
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
    std::string cal_path;
    std::string gguf_path, tensor, fmt = "ait3_u", mode_s = "auto", hess_s = "full", out_path, slices_s = "0,1";
    double damp = 0.05;
    uint64_t seed = 1234;
    int verify = 1, warmup = 1, reps = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--gguf") gguf_path = next();
        else if (a == "--cal") cal_path = next();
        else if (a == "--tensor") tensor = next();
        else if (a == "--fmt") fmt = next();
        else if (a == "--slices") slices_s = next();
        else if (a == "--mode") mode_s = next();
        else if (a == "--hess") hess_s = next();
        else if (a == "--out") out_path = next();
        else if (a == "--seed") seed = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--damp") damp = std::atof(next().c_str());
        else if (a == "--verify") verify = std::atoi(next().c_str());
        else if (a == "--warmup") warmup = std::atoi(next().c_str());
        else if (a == "--reps") reps = std::atoi(next().c_str());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (gguf_path.empty() || tensor.empty()) {
        fprintf(stderr, "usage: %s --gguf F --tensor NAME --fmt ait3_u --slices 0,1 [--mode auto|blk8|auto_blk8|mm|sub16] [--cal FILE | --hess full|diag|none] "
                        "[--seed N] [--damp D] [--verify 0|1] [--warmup 0|1] [--reps N] [--out FILE]\n", argv[0]);
        return 2;
    }
    std::array<int, 2> slices;
    if (!parse_slices(slices_s, slices)) {
        fprintf(stderr, "--slices requires two distinct nonnegative decimal expert IDs (e.g. 0,1)\n");
        return 2;
    }
    const ggml_type type = ai4_v3_parse_type(fmt.c_str());
    if (!ai4_v3_is_v3_type(type)) { fprintf(stderr, "bad fmt %s\n", fmt.c_str()); return 2; }
    ai4_v3_encode_opts o;
    if (mode_s == "auto") o.ldlq_mode = AI4_V3_LDLQ_AUTO;
    else if (mode_s == "blk8") o.ldlq_mode = AI4_V3_LDLQ_BLK8;
    else if (mode_s == "auto_blk8") o.ldlq_mode = AI4_V3_LDLQ_AUTO_BLK8;
    else if (mode_s == "mm") o.ldlq_mode = AI4_V3_LDLQ_MM_VITERBI;
    else if (mode_s == "sub16") o.ldlq_mode = AI4_V3_LDLQ_SUBBLK16;
    else { fprintf(stderr, "bad mode\n"); return 2; }
    o.hess_scale = true;
    o.refine_passes = 2;
    o.mm_iters = 2;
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

    std::vector<double> H, hd;
    amp::AmpHessGroupData group;
    if (!cal_path.empty()) {
        amp::AmpCalReader reader;
        std::string err;
        if (!reader.open(cal_path, &err) || !reader.load_hess_group(reader.find_group_for_tensor(tensor), group, &err) ||
            group.K != K || group.n_experts != E) {
            fprintf(stderr, "missing or incompatible calibration for %s %s\n", tensor.c_str(), err.c_str());
            return 2;
        }
    } else if (hess_s != "none") {
        auto t0 = clk::now();
        make_hessian(K, seed, H, hd);
        printf("hessian synthetic seed=%llu gen_ms=%.0f\n", (unsigned long long) seed, ms_since(t0));
        if (hess_s == "diag") { H.clear(); H.shrink_to_fit(); }
    }

    if (reps < 1 || enc_bytes == 0) return 2;
    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) return 2;
    std::vector<uint8_t> raw(slice_bytes);
    std::vector<float> W((size_t) M * (size_t) K);
    std::vector<uint8_t> enc(enc_bytes);
    std::ofstream fout;
    if (!out_path.empty()) {
        fout.open(out_path, std::ios::binary | std::ios::trunc);
        if (!fout) return 2;
    }

    double sum_load = 0, sum_plan = 0, sum_enc = 0, sum_gpu = 0, sum_ver = 0;
    int n_run = 0;
    const int total_iters = (warmup ? 1 : 0) + (int) slices.size() * reps;
    for (int it = 0; it < total_iters; ++it) {
        const bool is_warm = warmup && it == 0;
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
        if (hess_s != "none") {
            if (!cal_path.empty()) {
                if (!amp::AmpCalReader::reconstruct_slice_hess(group, E > 1 ? e : -1, H, hd)) return 3;
                damp = amp::amp_initial_damp(hd);
                if (E > 1 && (size_t) e < group.expert_counts.size()) {
                    damp = amp::amp_moe_expert_init_damp(damp, group.expert_counts[e], K, true);
                }
            }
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
            ai4_v3_verify_stats vs = ai4_v3_verify_dequant_cpu(type, W.data(), enc.data(), enc.size(), M, K, 0.93, true);
            t_ver = ms_since(t3);
            cosmin = vs.min_cos;
            sqnr = vs.sqnr_db;
        }
        if (write_out && fout.is_open() && !fout.write(reinterpret_cast<const char *>(enc.data()), (std::streamsize) enc.size()).flush()) return 2;
        printf("%s slice %d load=%.1f plan=%.1f enc=%.1f (gpu_events=%.1f) verify=%.1f ms  min_cos=%.4f sqnr=%.2f dB\n",
               is_warm ? "warm" : "run ", e, t_load, t_plan, t_enc, (double) gpu_ms, t_ver, cosmin, sqnr);
        if (!is_warm) { sum_load += t_load; sum_plan += t_plan; sum_enc += t_enc; sum_gpu += gpu_ms; sum_ver += t_ver; ++n_run; }
    }
    const double tot = sum_load + sum_plan + sum_enc + sum_ver;
    printf("SUMMARY n=%d wall_ms=%.1f load=%.1f plan=%.1f enc_call=%.1f gpu_events=%.1f verify=%.1f  (enc_call share %.1f%%, gpu_events share %.1f%%)\n",
           n_run, tot, sum_load, sum_plan, sum_enc, sum_gpu, sum_ver, 100.0 * sum_enc / std::max(1e-9, tot), 100.0 * sum_gpu / std::max(1e-9, tot));
    gguf_free(gf);
    ggml_free(ctx);
    return 0;
}
