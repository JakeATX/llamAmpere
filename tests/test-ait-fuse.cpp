// Unit test for fused AIT activation-prep kernels (ggml/src/ggml-cuda/ait-fuse.cu):
//   1. {UNARY(SILU), MUL} -> MUL_MAT(AIT3/AIT4) under CUDA graph capture + replay (NT = 1, 4, 8, 12, 24)
//   2. {ADD, RMS_NORM, MUL} -> MUL_MAT(AIT4 gate) + MUL_MAT(AIT3 up) under CUDA graph capture + replay
// Compares fused GPU graph (GGML_CUDA_AIT_FUSE_ACT=1) against unfused GPU graph (GGML_CUDA_AIT_FUSE_ACT=0)
// via subprocess isolation so static env latches are tested cleanly in both modes.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-ait.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

static void fill_ait_random(std::vector<uint8_t> & buf, ggml_type type, int64_t K, int64_t M, uint32_t seed) {
    const size_t nbytes = ggml_row_size(type, K) * (size_t) M;
    buf.resize(nbytes);
    std::mt19937 rng(seed);
    const int k = ggml_ait_rate(type);
    const int64_t S = K / 512;
    const int64_t n_tiles = M / 32;
    const int64_t chunk_b = AIT_CHUNK_BYTES(k);
    const int64_t trellis_b = AIT_TRELLIS_BYTES(k);
    for (int64_t rt = 0; rt < n_tiles; ++rt) {
        for (int64_t ks = 0; ks < S; ++ks) {
            uint8_t * ch = buf.data() + (rt * S + ks) * chunk_b;
            for (int64_t i = 0; i < trellis_b; i += 4) {
                uint32_t r = rng();
                std::memcpy(ch + i, &r, 4);
            }
            // Reasonable non-zero fp16 row/col scales in [0.25, 1.5]
            uint16_t * sc = reinterpret_cast<uint16_t *>(ch + trellis_b);
            for (int i = 0; i < 32; ++i) {
                const float val = 0.25f + (float) (rng() % 1250) * 0.001f;
                sc[i] = ggml_fp32_to_fp16(val);
            }
        }
    }
}

static bool run_case(ggml_backend_t be, int NT, int K_norm, int K_down, int M_ffn, bool use_glu_op,
                     const std::string & dump_path, const std::string & ref_path, bool is_ref) {
    constexpr int M_out = 1024;
    std::mt19937 rng(42 + NT * 17);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> h_a((size_t) NT * K_norm);
    std::vector<float> h_b((size_t) NT * K_norm);
    std::vector<float> h_gamma((size_t) K_norm);
    for (auto & v : h_a) v = dist(rng);
    for (auto & v : h_b) v = dist(rng);
    for (auto & v : h_gamma) v = 0.5f + 0.5f * std::fabs(dist(rng));

    std::vector<uint8_t> h_wg, h_wu, h_wd;
    fill_ait_random(h_wg, GGML_TYPE_AIT4, K_norm, M_ffn, 101 + NT);
    fill_ait_random(h_wu, GGML_TYPE_AIT3, K_norm, M_ffn, 202 + NT);
    fill_ait_random(h_wd, GGML_TYPE_AIT4, K_down, M_out, 303 + NT);

    ggml_init_params ip = { 64u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_norm, NT);
    ggml_tensor * tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K_norm, NT);
    ggml_tensor * tg = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K_norm);
    ggml_tensor * wg = ggml_new_tensor_2d(ctx, GGML_TYPE_AIT4, K_norm, M_ffn);
    ggml_tensor * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_AIT3, K_norm, M_ffn);
    ggml_tensor * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_AIT4, K_down, M_out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(ta, h_a.data(), 0, ggml_nbytes(ta));
    ggml_backend_tensor_set(tb, h_b.data(), 0, ggml_nbytes(tb));
    ggml_backend_tensor_set(tg, h_gamma.data(), 0, ggml_nbytes(tg));
    ggml_backend_tensor_set(wg, h_wg.data(), 0, ggml_nbytes(wg));
    ggml_backend_tensor_set(wu, h_wu.data(), 0, ggml_nbytes(wu));
    ggml_backend_tensor_set(wd, h_wd.data(), 0, ggml_nbytes(wd));

    ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph(gctx);

    ggml_tensor * sum  = ggml_add(gctx, ta, tb);
    ggml_tensor * rms  = ggml_rms_norm(gctx, sum, 1e-6f);
    ggml_tensor * norm = ggml_mul(gctx, rms, tg);
    ggml_tensor * gate = ggml_mul_mat(gctx, wg, norm);
    ggml_tensor * up   = ggml_mul_mat(gctx, wu, norm);
    ggml_tensor * glu  = use_glu_op ? ggml_swiglu_split(gctx, gate, up)
                                    : ggml_mul(gctx, ggml_silu(gctx, gate), up);
    ggml_tensor * out  = ggml_mul_mat(gctx, wd, glu);
    ggml_tensor * res  = ggml_add(gctx, sum, ggml_view_2d(gctx, out, K_norm <= M_out ? K_norm : M_out, NT, out->nb[1], 0));
    (void) res;

    ggml_set_output(sum);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, sum);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(alloc, gf)) {
        fprintf(stderr, "FAIL: alloc_graph NT=%d\n", NT);
        return false;
    }

    // Run 4 times to exercise warmup + CUDA graph capture + CUDA graph replay!
    for (int iter = 0; iter < 4; ++iter) {
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FAIL: graph_compute NT=%d iter=%d\n", NT, iter);
            return false;
        }
    }
    ggml_backend_synchronize(be);

    std::vector<float> h_sum((size_t) NT * K_norm);
    std::vector<float> h_out((size_t) NT * M_out);
    ggml_backend_tensor_get(sum, h_sum.data(), 0, ggml_nbytes(sum));
    ggml_backend_tensor_get(out, h_out.data(), 0, ggml_nbytes(out));

    bool ok = true;
    const std::string tag = std::string(use_glu_op ? "_glu_nt" : "_mul_nt") + std::to_string(NT);
    if (is_ref) {
        FILE * f = fopen((dump_path + tag).c_str(), "wb");
        if (!f) return false;
        fwrite(h_sum.data(), sizeof(float), h_sum.size(), f);
        fwrite(h_out.data(), sizeof(float), h_out.size(), f);
        fclose(f);
    } else {
        FILE * f = fopen((ref_path + tag).c_str(), "rb");
        if (!f) {
            fprintf(stderr, "FAIL: missing ref %s\n", (ref_path + tag).c_str());
            return false;
        }
        std::vector<float> r_sum(h_sum.size()), r_out(h_out.size());
        size_t n1 = fread(r_sum.data(), sizeof(float), r_sum.size(), f);
        size_t n2 = fread(r_out.data(), sizeof(float), r_out.size(), f);
        fclose(f);
        if (n1 != r_sum.size() || n2 != r_out.size()) {
            fprintf(stderr, "FAIL: short ref read NT=%d\n", NT);
            return false;
        }
        int sum_ulp_diffs = 0;
        for (size_t i = 0; i < h_sum.size(); ++i) {
            if (std::memcmp(&h_sum[i], &r_sum[i], sizeof(float)) != 0) sum_ulp_diffs++;
        }
        double max_abs = 0.0, max_rel = 0.0;
        int n_nan = 0;
        for (size_t i = 0; i < h_out.size(); ++i) {
            if (!std::isfinite(h_out[i])) { n_nan++; continue; }
            double d = std::fabs((double) h_out[i] - (double) r_out[i]);
            double denom = std::max(1.0, std::fabs((double) r_out[i]));
            max_abs = std::max(max_abs, d);
            max_rel = std::max(max_rel, d / denom);
        }
        printf("NT=%2d (%s) K=%d M_ffn=%d: sum_exact=%s max_abs=%.6g max_rel=%.6g n_nan=%d\n",
               NT, use_glu_op ? "GLU" : "MUL", K_norm, M_ffn, sum_ulp_diffs == 0 ? "0-ULP" : "DIFF", max_abs, max_rel, n_nan);
        if (sum_ulp_diffs != 0 || n_nan != 0 || max_rel > 2e-3) {
            fprintf(stderr, "FAIL NT=%d: sum_ulp=%d n_nan=%d max_rel=%.6g\n", NT, sum_ulp_diffs, n_nan, max_rel);
            ok = false;
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool run_gdn_case(ggml_backend_t be, int NT, const std::string & dump_path,
                         const std::string & ref_path, bool is_ref) {
    constexpr int D = 128, H = 48;
    const size_t n_el = (size_t) D * H * NT;
    std::mt19937 rng(777 + NT * 31);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> h_x(n_el), h_z(n_el), h_w(D);
    for (auto & v : h_x) v = dist(rng);
    for (auto & v : h_z) v = dist(rng);
    for (auto & v : h_w) v = 0.5f + 0.5f * std::fabs(dist(rng));

    ggml_init_params ip = { 32u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tx = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, NT, 1);
    ggml_tensor * tz = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, NT, 1);
    ggml_tensor * tw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(tx, h_x.data(), 0, ggml_nbytes(tx));
    ggml_backend_tensor_set(tz, h_z.data(), 0, ggml_nbytes(tz));
    ggml_backend_tensor_set(tw, h_w.data(), 0, ggml_nbytes(tw));

    ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph(gctx);

    ggml_tensor * rms  = ggml_rms_norm(gctx, tx, 1e-6f);
    ggml_tensor * mul1 = ggml_mul(gctx, rms, tw);
    ggml_tensor * silu = ggml_silu(gctx, tz);
    ggml_tensor * out  = ggml_mul(gctx, mul1, silu);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    if (!ggml_gallocr_alloc_graph(alloc, gf)) {
        fprintf(stderr, "FAIL: gdn alloc_graph NT=%d\n", NT);
        return false;
    }
    for (int iter = 0; iter < 4; ++iter) {
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FAIL: gdn graph_compute NT=%d iter=%d\n", NT, iter);
            return false;
        }
    }
    ggml_backend_synchronize(be);

    std::vector<float> h_out(n_el);
    ggml_backend_tensor_get(out, h_out.data(), 0, ggml_nbytes(out));

    bool ok = true;
    const std::string tag = "_gdn_nt" + std::to_string(NT);
    if (is_ref) {
        FILE * f = fopen((dump_path + tag).c_str(), "wb");
        if (!f) return false;
        fwrite(h_out.data(), sizeof(float), h_out.size(), f);
        fclose(f);
    } else {
        FILE * f = fopen((ref_path + tag).c_str(), "rb");
        if (!f) return false;
        std::vector<float> r_out(n_el);
        size_t n1 = fread(r_out.data(), sizeof(float), r_out.size(), f);
        fclose(f);
        if (n1 != r_out.size()) return false;
        double max_abs = 0.0, max_rel = 0.0;
        int n_nan = 0;
        for (size_t i = 0; i < h_out.size(); ++i) {
            if (!std::isfinite(h_out[i])) { n_nan++; continue; }
            double d = std::fabs((double) h_out[i] - (double) r_out[i]);
            double denom = std::max(1.0, std::fabs((double) r_out[i]));
            max_abs = std::max(max_abs, d);
            max_rel = std::max(max_rel, d / denom);
        }
        printf("NT=%2d (GDN) D=128 H=48: max_abs=%.6g max_rel=%.6g n_nan=%d\n", NT, max_abs, max_rel, n_nan);
        if (n_nan != 0 || max_rel > 1e-5) {
            fprintf(stderr, "FAIL GDN NT=%d: n_nan=%d max_rel=%.6g\n", NT, n_nan, max_rel);
            ok = false;
        }
    }

    ggml_gallocr_free(alloc);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool run_ref_subprocess(const char * exe, const std::string & prefix) {
#ifdef _WIN32
    _putenv_s("GGML_CUDA_AIT_FUSE_ACT", "0");
    std::string q_exe = std::string("\"") + exe + "\"";
    std::string q_pfx = std::string("\"") + prefix + "\"";
    const char * args[] = { q_exe.c_str(), "--ref", "--prefix", q_pfx.c_str(), nullptr };
    return _spawnvp(_P_WAIT, exe, args) == 0;
#else
    const pid_t pid = fork();
    if (pid < 0) {
        return false;
    }
    if (pid == 0) {
        setenv("GGML_CUDA_AIT_FUSE_ACT", "0", 1);
        char * const args[] = {
            const_cast<char *>(exe),
            const_cast<char *>("--ref"),
            const_cast<char *>("--prefix"),
            const_cast<char *>(prefix.c_str()),
            nullptr
        };
        execvp(exe, args);
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
}

int main(int argc, char ** argv) {
    bool is_ref = false;
    bool custom_prefix = false;
    std::string ref_prefix = (std::filesystem::temp_directory_path() / "test_ait_fuse_ref").string();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ref") == 0) is_ref = true;
        else if (std::strcmp(argv[i], "--prefix") == 0 && i + 1 < argc) {
            ref_prefix = argv[++i];
            custom_prefix = true;
        }
    }
    if (!is_ref && !custom_prefix) {
        // Default ctest invocation: generate isolated unfused reference in a subprocess before enabling fused path.
        if (ggml_backend_cuda_get_device_count() <= 0) {
            printf("test-ait-fuse: SKIP (no CUDA device)\n");
            return 77;
        }
        ref_prefix += "_" + std::to_string(
#ifdef _WIN32
                _getpid()
#else
                getpid()
#endif
        );
        if (!run_ref_subprocess(argv[0], ref_prefix)) {
            fprintf(stderr, "test-ait-fuse: reference subprocess failed\n");
            return 1;
        }
#ifdef _WIN32
        _putenv_s("GGML_CUDA_AIT_FUSE_ACT", "1");
#else
        setenv("GGML_CUDA_AIT_FUSE_ACT", "1", 1);
#endif
    }
    if (ggml_backend_cuda_get_device_count() <= 0) {
        printf("test-ait-fuse: SKIP (no CUDA device)\n");
        return 77;
    }
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) {
        fprintf(stderr, "test-ait-fuse: failed to init CUDA0\n");
        return 1;
    }

    const int nts[] = { 1, 4, 8, 12, 24 };
    bool all_ok = true;
    for (int nt : nts) {
        // Test exact 27B K_norm=5120, M_ffn=K_down=4096 (multiple of 1024; tests both AIT3 and AIT4 + SwiGLU!)
        if (!run_case(be, nt, 5120, 4096, 4096, false, ref_prefix, ref_prefix, is_ref)) {
            all_ok = false;
        }
        if (!run_case(be, nt, 5120, 4096, 4096, true, ref_prefix, ref_prefix, is_ref)) {
            all_ok = false;
        }
        if (!run_gdn_case(be, nt, ref_prefix, ref_prefix, is_ref)) {
            all_ok = false;
        }
        if (!is_ref && !custom_prefix) {
            for (const char * suf : { "_mul_nt", "_glu_nt", "_gdn_nt" }) {
                std::error_code ec;
                std::filesystem::remove(ref_prefix + suf + std::to_string(nt), ec);
            }
        }
    }
    ggml_backend_free(be);
    if (!all_ok) {
        return 1;
    }
    if (!is_ref) {
        printf("test-ait-fuse: PASS (all NT=1,4,8,12,24 verified under CUDA graph capture + replay)\n");
    }
    return 0;
}
