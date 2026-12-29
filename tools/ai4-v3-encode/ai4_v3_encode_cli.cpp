#include "ai4_v3_encode.h"
#include "ggml-ai4-decode.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

static bool cli_parse_i64(const char * s, int64_t & out) {
    if (!s || !s[0] || std::isspace((unsigned char) s[0])) return false;
    errno = 0; char * endp = nullptr;
    const long long v = std::strtoll(s, &endp, 10);
    if (!endp || endp == s || *endp != '\0' || errno == ERANGE) return false;
    out = (int64_t) v;
    return true;
}

static bool cli_parse_int(const char * s, int & out) {
    int64_t v = 0;
    if (!cli_parse_i64(s, v) || v < INT_MIN || v > INT_MAX) return false;
    out = (int) v;
    return true;
}

static bool cli_parse_f64(const char * s, double & out) {
    if (!s || !s[0] || std::isspace((unsigned char) s[0])) return false;
    errno = 0; char * endp = nullptr;
    const double v = std::strtod(s, &endp);
    if (!endp || endp == s || *endp != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

static void print_usage(const char * prog) {
    printf("Usage:\n"
           "  %s --in <f32_or_bf16.bin> --out <encoded.bin> --M <rows> --K <cols> --fmt <fmt>\n"
           "       [--in-dtype f32|bf16] [--hess <f64_KxK.bin>] [--hess-triu <f32_triu.bin>]\n"
           "       [--imatrix-diag <f32_or_f64_K.bin>] [--pis <f32_K.bin>]\n"
           "       [--ldlq-mode auto|blk128|blk8|auto_blk8|mm|sub8|sub16|sub32] [--mm-iters <n>] [--mm-on-subblk] [--mm-reuse-seam] [--lookahead <n>] [--refine-passes <1|2>]\n"
           "       [--dead-mask <u8_K.bin>] [--live-only-ridge]\n"
           "       [--psp | --no-psp] [--no-hess-scale] [--damp <float>] [--damp-floor <float>] [--no-auto-damp] [--cos-guard <float>]\n"
           "       [--gdn-name <gguf_tensor_name>] [--cpu-only] [--no-verify] [--verify-all-slabs] [--min-cos <float>]\n"
           "  %s --bench [--M <rows>] [--K <cols>] [--iters <n>]\n"
           "  %s --parity-check [--M <rows>] [--K <cols>]\n"
           "\n"
           "Formats: ait2_u, ait3_u, ait4_u, ait5_u, ait2_u2, ait3_u2, ait4_u2,\n"
           "         ait2_u2_512, ait3_u2_512, ait4_u2_512, aif25_v3, aif25_v3_128, aif35_v3, aif35_v3_128, ai65nl, q8_0, q6_k\n",
           prog, prog, prog);
}

static size_t get_file_size(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    return f ? (size_t) f.tellg() : 0u;
}

static bool read_file_exact(const std::string & path, void * dst, size_t nbytes) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "ERROR: cannot open %s for reading\n", path.c_str()); return false; }
    const std::streamoff fsz_off = f.tellg();
    if (fsz_off < 0 || (size_t) fsz_off != nbytes) {
        fprintf(stderr, "ERROR: size mismatch on %s (file=%lld B, expected=%zu B)\n",
                path.c_str(), (long long) fsz_off, nbytes);
        return false;
    }
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char *>(dst), (std::streamsize) nbytes);
    if ((size_t) f.gcount() != nbytes) {
        fprintf(stderr, "ERROR: short read on %s (got %zu, expected %zu)\n", path.c_str(), (size_t) f.gcount(), nbytes);
        return false;
    }
    return true;
}

static bool write_file_exact(const std::string & path, const void * src, size_t nbytes) {
    namespace fs = std::filesystem;
    const fs::path dst(path);
    const fs::path tmp = dst.string() + ".tmp." + std::to_string((unsigned long long) std::hash<std::string>{}(path)) + ".part";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { fprintf(stderr, "ERROR: cannot open %s for writing\n", tmp.string().c_str()); return false; }
        f.write(reinterpret_cast<const char *>(src), (std::streamsize) nbytes);
        f.flush();
        f.close();
        if (!f) {
            std::error_code ec;
            fs::remove(tmp, ec);
            fprintf(stderr, "ERROR: write failed on %s\n", tmp.string().c_str());
            return false;
        }
    }
    std::error_code ec;
    fs::rename(tmp, dst, ec);
    if (ec) {
        std::error_code ec_rm;
        fs::remove(tmp, ec_rm);
        fprintf(stderr, "ERROR: atomic rename %s -> %s failed: %s\n", tmp.string().c_str(), path.c_str(), ec.message().c_str());
        return false;
    }
    return true;
}

static bool parse_ldlq_mode(const std::string & s, ai4_v3_ldlq_mode & out) {
    if (s == "auto")      { out = AI4_V3_LDLQ_AUTO;       return true; }
    if (s == "blk128")    { out = AI4_V3_LDLQ_BLK128;     return true; }
    if (s == "blk8")      { out = AI4_V3_LDLQ_BLK8;       return true; }
    if (s == "auto_blk8") { out = AI4_V3_LDLQ_AUTO_BLK8;  return true; }
    if (s == "mm")        { out = AI4_V3_LDLQ_MM_VITERBI; return true; }
    if (s == "sub8")      { out = AI4_V3_LDLQ_SUBBLK8;    return true; }
    if (s == "sub16")     { out = AI4_V3_LDLQ_SUBBLK16;   return true; }
    if (s == "sub32")     { out = AI4_V3_LDLQ_SUBBLK32;   return true; }
    return false;
}

static double eval_hess_sqnr_db(
        ggml_type t, const float * W, const uint8_t * buf,
        int64_t M, int64_t K, const double * H_full) {
    std::vector<float> deq((size_t) M * (size_t) K, 0.0f);
    for (int64_t g = 0; g < M / 16; ++g) {
        if (!ggml_ai4_dequantize_slab(t, buf, K, g, deq.data() + (size_t) g * 16u * (size_t) K)) {
            return -1e9;
        }
    }
    double sig = 0.0, err = 0.0;
    std::vector<double> hw((size_t) K), he((size_t) K);
    for (int64_t r = 0; r < M; ++r) {
        const float * wr = W + (size_t) r * (size_t) K;
        const float * dr = deq.data() + (size_t) r * (size_t) K;
        for (int64_t i = 0; i < K; ++i) {
            const double * Hi = H_full + (size_t) i * (size_t) K;
            double sw = 0.0, se = 0.0;
            for (int64_t j = 0; j < K; ++j) {
                const double hij = Hi[j];
                sw += hij * (double) wr[j];
                se += hij * ((double) wr[j] - (double) dr[j]);
            }
            sig += (double) wr[i] * sw;
            err += ((double) wr[i] - (double) dr[i]) * se;
        }
    }
    return 10.0 * std::log10(sig / std::max(err, 1e-30));
}

int main(int argc, char ** argv) {
    std::string in_path, out_path, fmt_str, hess_path, hess_triu_path, imat_diag_path, pis_path, gdn_name, dead_mask_path;
    std::string in_dtype = "f32";
    std::string mode_str = "auto";
    int64_t M = 0, K = 0;
    int iters = 5;
    ai4_v3_encode_opts opts;
    double damp_floor = 0.025;
    bool damp_floor_explicit = false;
    bool cpu_only = false;
    bool allow_unweighted = false;
    bool bench_mode = false;
    bool parity_mode = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else if (a == "--in" && i + 1 < argc)            in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc)           out_path = argv[++i];
        else if (a == "--fmt" && i + 1 < argc)           fmt_str = argv[++i];
        else if (a == "--in-dtype" && i + 1 < argc)      in_dtype = argv[++i];
        else if (a == "--hess" && i + 1 < argc)          hess_path = argv[++i];
        else if (a == "--hess-triu" && i + 1 < argc)     hess_triu_path = argv[++i];
        else if (a == "--imatrix-diag" && i + 1 < argc)  imat_diag_path = argv[++i];
        else if (a == "--pis" && i + 1 < argc)           pis_path = argv[++i];
        else if (a == "--gdn-name" && i + 1 < argc)      gdn_name = argv[++i];
        else if (a == "--ldlq-mode" && i + 1 < argc)     mode_str = argv[++i];
        else if (a == "--mm-iters" && i + 1 < argc)      { if (!cli_parse_int(argv[++i], opts.mm_iters) || opts.mm_iters < 0) { fprintf(stderr, "ERROR: bad --mm-iters '%s'\n", argv[i]); return 1; } }
        else if (a == "--mm-on-subblk")                  opts.mm_on_subblk = true;
        else if (a == "--mm-reuse-seam")                 opts.mm_reuse_seam = true;
        else if (a == "--lookahead" && i + 1 < argc)     { if (!cli_parse_int(argv[++i], opts.sub16_lookahead) || opts.sub16_lookahead < 1 || opts.sub16_lookahead > 64) { fprintf(stderr, "ERROR: bad --lookahead '%s' (expected 1..64)\n", argv[i]); return 1; } }
        else if (a == "--dead-mask" && i + 1 < argc)     dead_mask_path = argv[++i];
        else if (a == "--live-only-ridge")               opts.live_only_ridge = true;
        else if (a == "--refine-passes" && i + 1 < argc) { if (!cli_parse_int(argv[++i], opts.refine_passes) || opts.refine_passes < 0) { fprintf(stderr, "ERROR: bad --refine-passes '%s'\n", argv[i]); return 1; } }
        else if (a == "--psp")                           opts.use_psp = true;
        else if (a == "--no-psp")                        opts.use_psp = false;
        else if (a == "--no-hess-scale")                 opts.hess_scale = false;
        else if (a == "--M" && i + 1 < argc)             { if (!cli_parse_i64(argv[++i], M) || M <= 0) { fprintf(stderr, "ERROR: bad --M '%s'\n", argv[i]); return 1; } }
        else if (a == "--K" && i + 1 < argc)             { if (!cli_parse_i64(argv[++i], K) || K <= 0) { fprintf(stderr, "ERROR: bad --K '%s'\n", argv[i]); return 1; } }
        else if (a == "--iters" && i + 1 < argc)         { if (!cli_parse_int(argv[++i], iters) || iters <= 0) { fprintf(stderr, "ERROR: bad --iters '%s'\n", argv[i]); return 1; } }
        else if (a == "--damp" && i + 1 < argc)          { if (!cli_parse_f64(argv[++i], opts.ldlq_damp) || opts.ldlq_damp < 0.0) { fprintf(stderr, "ERROR: bad --damp '%s'\n", argv[i]); return 1; } }
        else if (a == "--damp-floor" && i + 1 < argc)    { if (!cli_parse_f64(argv[++i], damp_floor) || damp_floor < 0.0) { fprintf(stderr, "ERROR: bad --damp-floor '%s'\n", argv[i]); return 1; } damp_floor_explicit = true; }
        else if (a == "--no-auto-damp")                  opts.auto_damp = false;
        else if (a == "--allow-unweighted")              allow_unweighted = true;
        else if (a == "--cos-guard" && i + 1 < argc)     { if (!cli_parse_f64(argv[++i], opts.cos_guard) || opts.cos_guard < 0.0 || opts.cos_guard > 1.0) { fprintf(stderr, "ERROR: bad --cos-guard '%s'\n", argv[i]); return 1; } }
        else if (a == "--min-cos" && i + 1 < argc)       { if (!cli_parse_f64(argv[++i], opts.min_cos) || opts.min_cos < 0.0 || opts.min_cos > 1.0) { fprintf(stderr, "ERROR: bad --min-cos '%s'\n", argv[i]); return 1; } }
        else if (a == "--cpu-only")                      cpu_only = true;
        else if (a == "--no-verify")                     opts.verify_cpu = false;
        else if (a == "--verify-all-slabs")              opts.verify_all_slabs = true;
        else if (a == "--bench")                         bench_mode = true;
        else if (a == "--parity-check")                  parity_mode = true;
        else {
            fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }
#ifndef GGML_USE_CUDA
    (void) iters; (void) cpu_only; // CUDA-only options
#endif
    if (!parse_ldlq_mode(mode_str, opts.ldlq_mode)) {
        fprintf(stderr, "ERROR: unknown --ldlq-mode '%s' (expected auto|blk128|blk8|auto_blk8|mm|sub8|sub16|sub32)\n",
                mode_str.c_str());
        return 1;
    }

    if (bench_mode) {
#ifdef GGML_USE_CUDA
        if (M <= 0) M = 2304;
        if (K <= 0) K = 2304;
        return ai4_v3_cuda_self_bench(M, K, iters);
#else
        fprintf(stderr, "ERROR: --bench requires CUDA build\n");
        return 1;
#endif
    }

    if (parity_mode) {
#ifdef GGML_USE_CUDA
        if (M <= 0) M = 64;
        if (K <= 0) K = 512;
        std::vector<float> W((size_t) M * (size_t) K);
        for (size_t i = 0; i < W.size(); ++i) {
            const uint32_t x = (uint32_t) (i * 2654435761u + 17u);
            W[i] = (((float) (x & 0xFFFFu) / 32768.0f) - 1.0f) * 0.08f;
        }
        const ggml_type fmts[] = {
            GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128, GGML_TYPE_AIF35_V3, GGML_TYPE_AIF35_V3_128,
            GGML_TYPE_AIT4_U, GGML_TYPE_AIT4_U2, GGML_TYPE_AIT4_U2_512, GGML_TYPE_AIT5_U, GGML_TYPE_AI65NL,
        };
        int failures = 0;
        for (ggml_type t : fmts) {
            const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
            if (nb == 0) {
                printf("PARITY %-12s | SKIP (M=%lld, K=%lld)\n", ggml_type_name(t), (long long) M, (long long) K);
                continue;
            }
            std::vector<uint8_t> c_buf(nb), g_buf(nb), g_buf2(nb);
            if (!ai4_v3_cpu_encode_tensor(t, W.data(), M, K, nullptr, nullptr, c_buf.data(), nb)) { ++failures; continue; }
            float ms = 0.0f, ms2 = 0.0f;
            if (ai4_v3_cuda_encode_tensor(t, W.data(), M, K, nullptr, nullptr, g_buf.data(), nb, &ms) != 0) { ++failures; continue; }
            if (ai4_v3_cuda_encode_tensor(t, W.data(), M, K, nullptr, nullptr, g_buf2.data(), nb, &ms2) != 0) { ++failures; continue; }
            const bool det = (memcmp(g_buf.data(), g_buf2.data(), nb) == 0);
            const auto st_c = ai4_v3_verify_dequant_cpu(t, W.data(), c_buf.data(), nb, M, K, 0.93, true);
            const auto st_g = ai4_v3_verify_dequant_cpu(t, W.data(), g_buf.data(), nb, M, K, 0.93, true);
            const bool ok = det && st_c.ok && st_g.ok && std::abs(st_c.sqnr_db - st_g.sqnr_db) < 0.25;
            printf("PARITY %-12s (unwt) | CPU=%.2f dB (cos=%.5f) | GPU=%.2f dB (cos=%.5f, %.2f ms) | det2x=%s | %s\n",
                   ggml_type_name(t), st_c.sqnr_db, st_c.min_cos, st_g.sqnr_db, st_g.min_cos, ms,
                   det ? "EXACT" : "DIFF", ok ? "PASS" : "FAIL");
            if (!ok) ++failures;
        }
        // Comprehensive Full-Hessian LDLQ GPU<->CPU parity across multi-span U2 (K=1280), U2_512 (K=1024),
        // plain _U, AI65NL, and AIF25_V3* in blk128, blk8 (k=2/3/4/5), AND production AUTO+MM polish!
        {
            const int64_t M_p = std::max<int64_t>(16, std::min<int64_t>(M, 64));
            struct parity_suite {
                int64_t K_p;
                int64_t span_off;
                std::vector<ggml_type> types;
            };
            const std::vector<parity_suite> suites = {
                { 1280, 640, { GGML_TYPE_AIT2_U2, GGML_TYPE_AIT3_U2, GGML_TYPE_AIT4_U2, GGML_TYPE_AIT3_U, GGML_TYPE_AIT4_U, GGML_TYPE_AIT5_U, GGML_TYPE_AI65NL, GGML_TYPE_AIF25_V3_128, GGML_TYPE_AIF35_V3_128 } },
                { 1024, 512, { GGML_TYPE_AIT2_U2_512, GGML_TYPE_AIT3_U2_512, GGML_TYPE_AIT4_U2_512, GGML_TYPE_AIF25_V3, GGML_TYPE_AIF35_V3 } },
            };
            for (const auto & su : suites) {
                const int64_t Kp = su.K_p;
                std::vector<float> Wp((size_t) M_p * (size_t) Kp);
                for (size_t i = 0; i < Wp.size(); ++i) {
                    const uint32_t h = (uint32_t) (i * 2654435761u ^ 0xA5A55A5Au);
                    Wp[i] = ((float) (h & 0xFFFFu) / 32768.0f - 1.0f) * 0.04f;
                }
                const int64_t r_rank = 16;
                std::vector<double> H_full((size_t) Kp * (size_t) Kp, 0.0);
                for (int64_t i = 0; i < Kp; ++i) H_full[(size_t) i * (size_t) Kp + (size_t) i] = 1.0;
                for (int64_t k = 0; k < r_rank; ++k) {
                    std::vector<double> v((size_t) Kp);
                    for (int64_t i = 0; i < Kp; ++i) {
                        const uint32_t h = (uint32_t) ((k * 1315423911u + i * 2654435761u) ^ 0x9E3779B9u);
                        v[(size_t) i] = (((double) (h & 0xFFFFu) / 32768.0) - 1.0) * (k < 4 ? 10.0 : 2.5);
                    }
                    for (int64_t i = 0; i < Kp; ++i) {
                        const double vi = v[(size_t) i];
                        double * Hi = H_full.data() + (size_t) i * (size_t) Kp;
                        for (int64_t j = 0; j < Kp; ++j) Hi[j] += vi * v[(size_t) j];
                    }
                }
                // Inject 50,000x single-channel outlier + cross-span coupling so blk8 AND U2 cross-span are exercised!
                const int64_t c0 = 173;
                const int64_t c1 = c0 + su.span_off;
                H_full[(size_t) c0 * (size_t) Kp + (size_t) c0] += 50000.0;
                H_full[(size_t) c0 * (size_t) Kp + (size_t) c1] += 200.0;
                H_full[(size_t) c1 * (size_t) Kp + (size_t) c0] += 200.0;
                H_full[(size_t) c1 * (size_t) Kp + (size_t) c1] += 10.0;
                // Quantize H_full through float32 to match exact production --hess-triu (.triu.f32) input precision.
                for (double & hv : H_full) hv = (double) (float) hv;

                for (ggml_type t : su.types) {
                    const size_t nb = ai4_v3_tensor_nbytes(t, M_p, Kp);
                    if (nb == 0) {
                        fprintf(stderr, "ERROR: parity format %s invalid at M=%lld K=%lld\n",
                                ggml_type_name(t), (long long) M_p, (long long) Kp);
                        ++failures;
                        continue;
                    }
                    ai4_v3_hess_plan plan, plan_gpu;
                    if (!ai4_v3_build_hess_plan_fp64(H_full.data(), Kp, ai4_v3_rot_size(t, Kp), t, 0.05, nullptr, plan) ||
                        !ai4_v3_build_hess_plan_gpu_fp64(H_full.data(), Kp, ai4_v3_rot_size(t, Kp), t, 0.05, nullptr, plan_gpu)) {
                        ++failures; continue;
                    }
                    // Verify GPU FP64 plan builder matches CPU FP64 plan builder on U_rot, G_sub8, and S_ch!
                    float max_u_diff = 0.0f, max_g8_diff = 0.0f, max_s_rel = 0.0f;
                    if (plan.U_rot.size() == plan_gpu.U_rot.size()) {
                        for (size_t ui = 0; ui < plan.U_rot.size(); ++ui)
                            max_u_diff = std::max(max_u_diff, std::abs(plan.U_rot[ui] - plan_gpu.U_rot[ui]));
                    } else { max_u_diff = 1e9f; }
                    if (plan.G_sub8.size() == plan_gpu.G_sub8.size()) {
                        for (size_t gi = 0; gi < plan.G_sub8.size(); ++gi)
                            max_g8_diff = std::max(max_g8_diff, std::abs(plan.G_sub8[gi] - plan_gpu.G_sub8[gi]));
                    } else { max_g8_diff = 1e9f; }
                    if (plan.S_ch.size() == plan_gpu.S_ch.size()) {
                        for (size_t si = 0; si < plan.S_ch.size(); ++si) {
                            const float denom = std::max(1.0f, std::abs(plan.S_ch[si]));
                            max_s_rel = std::max(max_s_rel, std::abs(plan.S_ch[si] - plan_gpu.S_ch[si]) / denom);
                        }
                    } else { max_s_rel = 1e9f; }
                    if (max_u_diff > 1e-3f || max_g8_diff > 1e-3f || max_s_rel > 1e-3f) {
                        fprintf(stderr, "FAIL: GPU vs CPU plan mismatch on %s K=%lld (max_U=%.3e max_Gsub8=%.3e max_S_rel=%.3e)\n",
                                ggml_type_name(t), (long long) Kp, max_u_diff, max_g8_diff, max_s_rel);
                        ++failures;
                    }
                    struct mode_cfg { const char * tag; ai4_v3_ldlq_mode md; int mm; bool psp; };
                    std::vector<mode_cfg> cfgs;
                    if (ai4_v3_is_aitk_type(t)) {
                        cfgs = {
                            { "blk128",    AI4_V3_LDLQ_BLK128,    0, false },
                            { "blk8-nopsp",AI4_V3_LDLQ_BLK8,      0, false },
                            { "blk8-psp",  AI4_V3_LDLQ_BLK8,      0, true  },
                            { "auto_blk8", AI4_V3_LDLQ_AUTO_BLK8, 2, true  },
                            { "auto+mm",   AI4_V3_LDLQ_AUTO,      2, true  },
                        };
                    } else {
                        cfgs = { { "auto+mm", AI4_V3_LDLQ_AUTO, 2, true } };
                    }
                    double hdb_blk128_g = -1e9;
                    for (const auto & mc : cfgs) {
                        ai4_v3_encode_opts o;
                        o.ldlq_mode = mc.md; o.mm_iters = mc.mm; o.refine_passes = 2; o.hess_scale = true; o.use_psp = mc.psp;
                        std::vector<uint8_t> c_buf(nb), g_buf(nb), g_buf2(nb), g_cp_buf(nb);
                        float ms = 0.0f, ms2 = 0.0f, ms_cp = 0.0f;
                        if (!ai4_v3_cpu_encode_tensor_ex(t, Wp.data(), M_p, Kp, &plan, nullptr, o, c_buf.data(), nb) ||
                            ai4_v3_cuda_encode_tensor_ex(t, Wp.data(), M_p, Kp, &plan_gpu, nullptr, o, g_buf.data(), nb, &ms) != 0 ||
                            ai4_v3_cuda_encode_tensor_ex(t, Wp.data(), M_p, Kp, &plan_gpu, nullptr, o, g_buf2.data(), nb, &ms2) != 0 ||
                            ai4_v3_cuda_encode_tensor_ex(t, Wp.data(), M_p, Kp, &plan, nullptr, o, g_cp_buf.data(), nb, &ms_cp) != 0) {
                            ++failures; continue;
                        }
                        const bool det = (memcmp(g_buf.data(), g_buf2.data(), nb) == 0);
                        size_t byte_diffs = 0, same_plan_diffs = 0;
                        for (size_t bi = 0; bi < nb; ++bi) {
                            if (c_buf[bi] != g_buf[bi]) ++byte_diffs;
                            if (c_buf[bi] != g_cp_buf[bi]) ++same_plan_diffs;
                        }
                        const double min_c_floor = (t == GGML_TYPE_AIT2_U2 || t == GGML_TYPE_AIT2_U2_512 || t == GGML_TYPE_AIT2_U) ? 0.90 : 0.93;
                        const auto st_c = ai4_v3_verify_dequant_cpu(t, Wp.data(), c_buf.data(), nb, M_p, Kp, min_c_floor, true);
                        const auto st_g = ai4_v3_verify_dequant_cpu(t, Wp.data(), g_buf.data(), nb, M_p, Kp, min_c_floor, true);
                        const double h_c = eval_hess_sqnr_db(t, Wp.data(), c_buf.data(), M_p, Kp, H_full.data());
                        const double h_g = eval_hess_sqnr_db(t, Wp.data(), g_buf.data(), M_p, Kp, H_full.data());
                        const double h_cp = eval_hess_sqnr_db(t, Wp.data(), g_cp_buf.data(), M_p, Kp, H_full.data());
                        if (mc.md == AI4_V3_LDLQ_BLK128) hdb_blk128_g = h_g;
                        const bool ok = det && st_c.ok && st_g.ok
                                        && std::abs(st_c.sqnr_db - st_g.sqnr_db) < 0.25
                                        && std::abs(h_c - h_g) < 0.25
                                        && std::abs(h_c - h_cp) < 0.10;
                        char gain_str[48] = "";
                        if ((mc.md == AI4_V3_LDLQ_BLK8 || mc.md == AI4_V3_LDLQ_AUTO_BLK8) && hdb_blk128_g > -1e8) {
                            snprintf(gain_str, sizeof(gain_str), " (vs_blk128=%+.2f dB)", h_g - hdb_blk128_g);
                        }
                        printf("PARITY %-12s K=%-4lld %-9s | H_SQNR: CPU=%.2f GPU=%.2f (cp=%.2f) dB%s | unwt: CPU=%.2f GPU=%.2f dB (cos=%.5f) | diffs=%zu/%zu (same_plan=%zu/%zu) | det2x=%s | %.2f ms | %s\n",
                               ggml_type_name(t), (long long) Kp, mc.tag, h_c, h_g, h_cp, gain_str,
                               st_c.sqnr_db, st_g.sqnr_db, st_g.min_cos, byte_diffs, nb, same_plan_diffs, nb,
                               det ? "EXACT" : "DIFF", ms, ok ? "PASS" : "FAIL");
                        if (!ok) ++failures;
                    }
                }
            }
        }
        // Also verify Hessian-LDLQ GPU<->CPU parity on AIF25_V3 with realistic aperiodic outliers!
        std::vector<double> h_diag((size_t) K, 1.0);
        for (int64_t b = 0; b < K; b += 256) {
            if (b + 3 < K)   h_diag[(size_t) (b + 3)]   = 500.0;
            if (b + 41 < K)  h_diag[(size_t) (b + 41)]  = 250.0;
            if (b + 137 < K) h_diag[(size_t) (b + 137)] = 400.0;
            if (b + 219 < K) h_diag[(size_t) (b + 219)] = 180.0;
        }
        for (ggml_type t : { GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128, GGML_TYPE_AIF35_V3, GGML_TYPE_AIF35_V3_128 }) {
            const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
            if (nb == 0) continue;
            ai4_v3_hess_plan plan;
            const double pdamp = 0.05;
            ai4_v3_build_hess_plan_diag_fp64(h_diag.data(), K, ai4_v3_rot_size(t, K), t, pdamp, nullptr, plan);
            struct diag_cfg { const char * tag; ai4_v3_ldlq_mode m; bool mm_sub; bool reuse_seam; int la; };
            const diag_cfg dcfgs[] = {
                { "mm",       AI4_V3_LDLQ_MM_VITERBI, false, false, 16 },
                { "sub16",    AI4_V3_LDLQ_SUBBLK16,   false, false, 16 },
                { "sub8+mm",  AI4_V3_LDLQ_SUBBLK8,    true,  false, 16 },
                { "mm+seam",  AI4_V3_LDLQ_MM_VITERBI, false, true,  16 },
            };
            for (const auto & dc : dcfgs) {
                ai4_v3_encode_opts o;
                o.ldlq_mode = dc.m; o.mm_iters = 2; o.refine_passes = 2; o.hess_scale = true;
                o.mm_on_subblk = dc.mm_sub; o.mm_reuse_seam = dc.reuse_seam; o.sub16_lookahead = dc.la;
                std::vector<uint8_t> c_buf(nb), g_buf(nb);
                float ms = 0.0f;
                if (!ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, o, c_buf.data(), nb) ||
                    ai4_v3_cuda_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, o, g_buf.data(), nb, &ms) != 0) {
                    ++failures; continue;
                }
                const auto st_c = ai4_v3_verify_dequant_cpu(t, W.data(), c_buf.data(), nb, M, K, 0.93, true);
                const auto st_g = ai4_v3_verify_dequant_cpu(t, W.data(), g_buf.data(), nb, M, K, 0.93, true);
                const bool ok = st_c.ok && st_g.ok && std::abs(st_c.sqnr_db - st_g.sqnr_db) < 0.35;
                printf("PARITY %-12s (H-%-7s) | CPU=%.2f dB (cos=%.5f) | GPU=%.2f dB (cos=%.5f, %.2f ms) | %s\n",
                       ggml_type_name(t), dc.tag, st_c.sqnr_db, st_c.min_cos, st_g.sqnr_db, st_g.min_cos, ms, ok ? "PASS" : "FAIL");
                if (!ok) ++failures;
            }
        }
        return failures == 0 ? 0 : 4;
#else
        fprintf(stderr, "ERROR: --parity-check requires CUDA build\n");
        return 1;
#endif
    }

    if (in_path.empty() || out_path.empty() || fmt_str.empty() || M <= 0 || K <= 0) {
        print_usage(argv[0]);
        return 1;
    }

    ggml_type type = ai4_v3_parse_type(fmt_str.c_str());
    if (type == GGML_TYPE_AIF25_V3 && (K % 256) != 0 && (K % 128) == 0) {
        type = GGML_TYPE_AIF25_V3_128;
    }
    if (type == GGML_TYPE_AIF35_V3 && (K % 256) != 0 && (K % 128) == 0) {
        type = GGML_TYPE_AIF35_V3_128;
    }
    if (type == GGML_TYPE_COUNT) {
        fprintf(stderr, "ERROR: unsupported format '%s'\n", fmt_str.c_str());
        return 1;
    }

    const size_t n_elems = (size_t) M * (size_t) K;
    std::vector<float> W(n_elems);
    if (in_dtype == "bf16") {
        std::vector<uint16_t> raw(n_elems);
        if (!read_file_exact(in_path, raw.data(), n_elems * sizeof(uint16_t))) return 2;
        for (size_t i = 0; i < n_elems; ++i) {
            const uint32_t u = ((uint32_t) raw[i]) << 16;
            memcpy(&W[i], &u, sizeof(float));
        }
    } else {
        if (!read_file_exact(in_path, W.data(), n_elems * sizeof(float))) return 2;
    }

    if (!gdn_name.empty()) {
        if (!ai4_v3_permute_qwen35_gdn_f32(gdn_name.c_str(), W.data(), W.data(), M, K)) {
            fprintf(stderr, "ERROR: Qwen 3.5 GDN permutation failed for %s (%lldx%lld)\n",
                    gdn_name.c_str(), (long long) M, (long long) K);
            return 2;
        }
    }

    std::vector<float> pis;
    if (!pis_path.empty()) {
        pis.resize((size_t) K);
        if (!read_file_exact(pis_path, pis.data(), (size_t) K * sizeof(float))) return 2;
    }

    std::vector<uint8_t> dead_mask;
    if (!dead_mask_path.empty()) {
        dead_mask.resize((size_t) K);
        if (!read_file_exact(dead_mask_path, dead_mask.data(), (size_t) K)) return 2;
        opts.dead_col_mask = dead_mask.data();
    }
    if (opts.live_only_ridge && dead_mask.empty()) {
        fprintf(stderr, "ERROR: --live-only-ridge requires --dead-mask <u8_K.bin>\n");
        return 2;
    }

    // Load optional full Hessian (f64 or compact triu f32) OR diagonal imatrix (f32 or f64)
    std::vector<double> H_full;
    std::vector<double> h_diag;
    const bool has_full_h = !hess_path.empty() || !hess_triu_path.empty();
    const bool has_diag_h = !has_full_h && !imat_diag_path.empty();

    if (!hess_path.empty()) {
        H_full.resize((size_t) K * (size_t) K);
        if (!read_file_exact(hess_path, H_full.data(), (size_t) K * (size_t) K * sizeof(double))) return 2;
    } else if (!hess_triu_path.empty()) {
        const size_t n_triu = (size_t) K * ((size_t) K + 1u) / 2u;
        std::vector<float> triu(n_triu);
        if (!read_file_exact(hess_triu_path, triu.data(), n_triu * sizeof(float))) return 2;
        H_full.resize((size_t) K * (size_t) K);
        size_t p = 0;
        for (int64_t i = 0; i < K; ++i) {
            for (int64_t j = i; j < K; ++j) {
                const double v = (double) triu[p++];
                H_full[(size_t) i * (size_t) K + (size_t) j] = v;
                H_full[(size_t) j * (size_t) K + (size_t) i] = v;
            }
        }
    } else if (has_diag_h) {
        const size_t fsz = get_file_size(imat_diag_path);
        h_diag.resize((size_t) K);
        if (fsz == (size_t) K * sizeof(double)) {
            if (!read_file_exact(imat_diag_path, h_diag.data(), fsz)) return 2;
        } else if (fsz == (size_t) K * sizeof(float)) {
            std::vector<float> tmp((size_t) K);
            if (!read_file_exact(imat_diag_path, tmp.data(), fsz)) return 2;
            for (int64_t c = 0; c < K; ++c) h_diag[(size_t) c] = (double) tmp[(size_t) c];
        } else {
            fprintf(stderr, "ERROR: --imatrix-diag %s size %zu != %zu (f32) or %zu (f64)\n",
                    imat_diag_path.c_str(), fsz, (size_t) K * 4u, (size_t) K * 8u);
            return 2;
        }
    }

    // Optional h-weighted diagonal vector in W_ref coordinates (scaled by pis^2 when PIS is active).
    std::vector<double> h_diag_ver;
    if (has_full_h || has_diag_h) {
        h_diag_ver.resize((size_t) K, 0.0);
        for (int64_t c = 0; c < K; ++c) {
            const double hv = has_full_h ? H_full[(size_t) c * (size_t) K + (size_t) c] : h_diag[(size_t) c];
            const double p = pis.empty() ? 1.0 : (double) pis[(size_t) c];
            h_diag_ver[(size_t) c] = (std::isfinite(hv) && hv > 0.0) ? (hv * p * p) : 0.0;
        }
    }

    const size_t out_bytes = ai4_v3_tensor_nbytes(type, M, K);
    if (out_bytes == 0) {
        fprintf(stderr, "ERROR: invalid shape (%lldx%lld) for format %s\n", (long long) M, (long long) K, ggml_type_name(type));
        return 2;
    }
    std::vector<uint8_t> encoded(out_bytes);

    std::vector<float> W_ref;
    const float * ref_ptr = W.data();
    if (!pis.empty()) {
        W_ref.resize(n_elems);
        for (int64_t r = 0; r < M; ++r)
            for (int64_t c = 0; c < K; ++c)
                W_ref[(size_t) r * (size_t) K + (size_t) c] = W[(size_t) r * (size_t) K + (size_t) c] / pis[(size_t) c];
        ref_ptr = W_ref.data();
    }

    // Build adaptive damping ladder (e.g. [damp, 0.10, 0.20, 0.40, 0.80]; unweighted fallback only with --allow-unweighted)
    if (damp_floor_explicit) {
        opts.ldlq_damp = std::max(opts.ldlq_damp, damp_floor);
    }
    std::vector<double> damp_ladder;
    if (has_full_h || has_diag_h) {
        damp_ladder.push_back(opts.ldlq_damp);
        if (opts.auto_damp) {
            for (double d_step : { 0.10, 0.20, 0.40, 0.50, 0.80, 1.00 }) {
                if (d_step > opts.ldlq_damp + 1e-6) damp_ladder.push_back(d_step);
            }
            if (allow_unweighted) {
                damp_ladder.push_back(-1.0);
            }
        }
    } else {
        damp_ladder.push_back(-1.0);
    }

    const int rb = ai4_v3_rot_size(type, K);
    float gpu_ms = 0.0f;
    double used_damp = -1.0;
    bool did_encode = false;
    std::string resolved_mode = mode_str;
    ai4_v3_verify_stats st;

    for (size_t attempt = 0; attempt < damp_ladder.size(); ++attempt) {
        const double cur_damp = damp_ladder[attempt];
        ai4_v3_hess_plan plan;
        const ai4_v3_hess_plan * plan_ptr = nullptr;

        if (cur_damp >= 0.0) {
            bool pok = false;
            if (has_full_h) {
#ifdef GGML_USE_CUDA
                if (!cpu_only) {
                    pok = ai4_v3_build_hess_plan_gpu_fp64(H_full.data(), K, rb, type, cur_damp, pis.empty() ? nullptr : pis.data(), plan);
                } else
#endif
                {
                    pok = ai4_v3_build_hess_plan_fp64(H_full.data(), K, rb, type, cur_damp, pis.empty() ? nullptr : pis.data(), plan);
                }
            } else if (has_diag_h) {
                pok = ai4_v3_build_hess_plan_diag_fp64(
                    h_diag.data(), K, rb, type, cur_damp, pis.empty() ? nullptr : pis.data(), plan,
                    opts.dead_col_mask, opts.live_only_ridge);
            }
            if (!pok) {
                fprintf(stderr, "[ai4-v3-encode] WARN: Hessian plan build failed at damp=%.3f, stepping up...\n", cur_damp);
                continue;
            }
            plan_ptr = &plan;
            if (ai4_v3_is_aitk_type(type)) {
                const bool use_b8 = ai4_v3_plan_prefers_aitk_blk8(plan_ptr, opts);
                if (opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8) {
                    resolved_mode = use_b8 ? "auto_blk8->blk8" : (opts.mm_iters > 0 ? "auto_blk8->mm" : "auto_blk8->blk128");
                } else if (opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK16 || opts.ldlq_mode == AI4_V3_LDLQ_SUBBLK32) {
                    resolved_mode = "blk128";
                } else {
                    resolved_mode = mode_str;
                }
                if (attempt == 0 && use_b8) {
                    float max_g8 = 0.0f;
                    for (float g : plan.intra_gain_blk8_db) max_g8 = std::max(max_g8, g);
                    fprintf(stderr, "[ai4-v3-encode] AITk intra-128 blk8 LDLQ engaged (%s, H_diag max/med=%.1fx, max_g8=%.2f dB)\n",
                            resolved_mode.c_str(), plan.h_diag_max_over_med, max_g8);
                }
            } else {
                if (opts.ldlq_mode == AI4_V3_LDLQ_BLK8) {
                    resolved_mode = "blk128";
                } else if (opts.ldlq_mode == AI4_V3_LDLQ_AUTO_BLK8) {
                    resolved_mode = "auto";
                } else {
                    resolved_mode = mode_str;
                }
            }
        } else {
            resolved_mode = "unwt";
        }

        gpu_ms = 0.0f;
#ifdef GGML_USE_CUDA
        if (!cpu_only && ai4_v3_is_v3_type(type)) {
            const int rc = ai4_v3_cuda_encode_tensor_ex(
                type, W.data(), M, K, plan_ptr, pis.empty() ? nullptr : pis.data(), opts, encoded.data(), out_bytes, &gpu_ms);
            if (rc != 0) {
                fprintf(stderr, "ERROR: GPU encode failed (rc=%d)\n", rc);
                return 3;
            }
        } else
#endif
        {
            if (!ai4_v3_cpu_encode_tensor_ex(
                    type, W.data(), M, K, plan_ptr, pis.empty() ? nullptr : pis.data(), opts, encoded.data(), out_bytes)) {
                fprintf(stderr, "ERROR: CPU encode failed\n");
                return 3;
            }
        }

        did_encode = true;
        used_damp = cur_damp;
        if (!opts.verify_cpu) { st.ok = true; break; }

        const double guard = (cur_damp >= 0.0 && opts.auto_damp && attempt + 1 < damp_ladder.size())
                             ? std::max(opts.min_cos, opts.cos_guard)
                             : opts.min_cos;
        const double * h_ver = (cur_damp >= 0.0 && !h_diag_ver.empty()) ? h_diag_ver.data() : nullptr;
        const double unwt_floor = h_ver ? std::min(guard, 0.90) : guard;
        st = ai4_v3_verify_dequant_cpu(type, ref_ptr, encoded.data(), out_bytes, M, K, guard, opts.verify_all_slabs, h_ver, 1e-7, unwt_floor);
        if (st.ok) break;

        if (attempt + 1 < damp_ladder.size()) {
            if (st.used_weighted_verify) {
                fprintf(stderr, "[ai4-v3-encode] ADAPTIVE_DAMP: damp=%.3f gave w_min_cos=%.5f min_cos=%.5f < guard=%.3f (unwt>=%.3f) -> retrying next damp...\n",
                        cur_damp, st.w_min_cos, st.min_cos, guard, unwt_floor);
            } else {
                fprintf(stderr, "[ai4-v3-encode] ADAPTIVE_DAMP: damp=%.3f gave min_cos=%.5f < guard=%.3f -> retrying next damp...\n",
                        cur_damp, st.min_cos, guard);
            }
        }
    }

    if (!did_encode) {
        fprintf(stderr, "ERROR: all encode attempts failed (Hessian plan failed for every damping step); refusing to write zero weights\n");
        return 3;
    }

    if (opts.verify_cpu) {
        const char * htag = (used_damp < 0.0) ? "unwt" : (has_full_h ? "fullH" : "diagH");
        if (st.used_weighted_verify) {
            printf("[ai4-v3-encode] %s %lldx%lld (%s d=%.3f m=%s) -> %zu B (%.2f ms) | SQNR=%.2f dB | w_SQNR=%.2f dB | rel_rmse=%.4f | min_cos=%.5f | w_min_cos=%.5f | NaNs=%lld | %s\n",
                   ggml_type_name(type), (long long) M, (long long) K, htag, std::max(0.0, used_damp), resolved_mode.c_str(),
                   out_bytes, gpu_ms, st.sqnr_db, st.w_sqnr_db, st.rel_rmse, st.min_cos, st.w_min_cos, (long long) st.nan_count, st.ok ? "PASS" : "FAIL");
        } else {
            printf("[ai4-v3-encode] %s %lldx%lld (%s d=%.3f m=%s) -> %zu B (%.2f ms) | SQNR=%.2f dB | rel_rmse=%.4f | min_cos=%.5f | NaNs=%lld | %s\n",
                   ggml_type_name(type), (long long) M, (long long) K, htag, std::max(0.0, used_damp), resolved_mode.c_str(),
                   out_bytes, gpu_ms, st.sqnr_db, st.rel_rmse, st.min_cos, (long long) st.nan_count, st.ok ? "PASS" : "FAIL");
        }
        if (!st.ok) {
            fprintf(stderr, "ERROR: CPU roundtrip verification FAILED (min_cos=%.5f w_min_cos=%.5f thresh=%.3f or NaNs=%lld)\n",
                    st.min_cos, st.w_min_cos, opts.min_cos, (long long) st.nan_count);
            return 4;
        }
    }

    if (!write_file_exact(out_path, encoded.data(), out_bytes)) return 5;
    return 0;
}
