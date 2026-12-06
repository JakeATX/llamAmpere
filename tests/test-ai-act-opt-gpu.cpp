// Real-GPU silicon parity & physical dead-FP32-store skip proof for exp/v08-act-opt-cand12:
//   --mode fuse-base --out <path>   : runs 4 multi-op AI65NL prefill graphs with GGML_CUDA_AI_PREFILL_FUSE=0
//   --mode fuse-on   --ref <path>   : pre-poisons intermediate FP32 buffers with NaN, runs with
//                                     GGML_CUDA_AI_PREFILL_FUSE=1, asserts bit-identical outputs (memcmp==0)
//                                     AND verifies poisoned FP32 buffers remain untouched NaN!
//   --mode outlier                  : runs AI65NL dense MUL_MAT (K=2560 rot256 & K=1152 rot128, T=32) with
//                                     Gaussian + 200x coherent-H256 + 100x spikes + sigma=3.5 10-spike
//                                     tightening, verifying GPU-vs-CPU parity, >90% GPU MSE reduction on
//                                     spikes, and bit-exact 2-run GPU determinism (memcmp==0).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ai-act-outlier-ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        g_failures++; \
    } \
} while (0)

static ggml_backend_t init_cuda_backend() {
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (!reg) {
        std::fprintf(stderr, "[FAIL] CUDA backend registry not found\n");
        return nullptr;
    }
    if (ggml_backend_reg_dev_count(reg) == 0) {
        std::fprintf(stderr, "[FAIL] No CUDA devices visible\n");
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        std::fprintf(stderr, "[FAIL] Failed to init CUDA0 backend\n");
    }
    return backend;
}

static void quantize_ai65nl_matrix(
        const std::vector<float> & wf, int M, int K,
        std::vector<uint8_t> & W_out,
        std::vector<float> * W_rot_out = nullptr) {
    const size_t sb = ai65nl_slab_bytes(K);
    W_out.resize(sb * (size_t) (M / 16));
    if (W_rot_out) {
        W_rot_out->resize((size_t) M * K);
    }
    for (int s = 0; s < M / 16; ++s) {
        ai65nl_quantize_slab(wf.data() + (size_t) s * 16 * K, K, W_out.data() + (size_t) s * sb);
        if (W_rot_out) {
            ai65nl_dequantize_slab_rotated(W_out.data() + (size_t) s * sb, W_rot_out->data() + (size_t) s * 16 * K, K);
        }
    }
}

// Inverse of ai_act_rotate_row_cpu: given desired rotated vector x_rot, produce x such that rotate(x) == x_rot.
static void ai_act_inv_rotate_row_cpu(const float * x_rot, float * x_out, int K) {
    const int rb = ((K & 255) == 0) ? 256 : 128;
    const float nrm = (rb == 256) ? 0.0625f : 0.08838834764831845f;
    std::vector<float> tmp(rb);
    for (int b = 0; b < K; b += rb) {
        std::memcpy(tmp.data(), x_rot + b, (size_t) rb * sizeof(float));
        ai_act_fwht_inplace_cpu(tmp.data(), rb);
        for (int i = 0; i < rb; ++i) {
            const uint32_t sw = ai4_sign_bits[i >> 5];
            const bool neg = ((sw >> (i & 31)) & 1u) != 0;
            x_out[b + i] = tmp[i] * (neg ? -nrm : nrm);
        }
    }
}

static bool all_bits_equal_u32(const std::vector<uint32_t> & buf, uint32_t expected) {
    for (uint32_t v : buf) {
        if (v != expected) {
            return false;
        }
    }
    return !buf.empty();
}

struct FuseCaseOutput {
    std::string name;
    std::vector<float> y;
    std::vector<float> extra_add; // non-empty for RMSNorm+ADD residual check
};

static std::vector<FuseCaseOutput> run_fuse_suite(ggml_backend_t cuda, bool expect_f32_skipped) {
    std::vector<FuseCaseOutput> results;
    std::mt19937 rng(20261129);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr uint32_t NAN_SENTINEL = 0x7fc01234u;

    auto gen_vec = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (float & x : v) x = nd(rng) * scale;
        return v;
    };

    // Helper: run one graph with dedicated backend buffers (each tensor has its own non-aliased allocation
    // so NaN poisoning intermediate prod_out directly observes whether the producer wrote FP32 HBM!)
    auto run_graph_with_poison = [&](
            const char * label,
            int K, int M, int T,
            int kind /* 0=norm1, 1=norm_add_qkv, 2=swiglu1 */) {
        ggml_init_params ip{ 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);

        ggml_tensor * prod_out = nullptr;
        ggml_tensor * add_out  = nullptr;
        ggml_tensor * final_out = nullptr;

        ggml_tensor * x = nullptr, * r = nullptr, * gw = nullptr, * gate = nullptr, * up = nullptr;
        ggml_tensor * w0 = nullptr, * w1 = nullptr, * w2 = nullptr, * res = nullptr;

        if (kind == 0) {
            x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            gw  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
            w0  = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, K, M);
            res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, T);
            ggml_tensor * nrm = ggml_rms_norm(ctx, x, 1e-5f);
            ggml_tensor * mul = ggml_mul(ctx, nrm, gw);
            ggml_tensor * mm  = ggml_mul_mat(ctx, w0, mul);
            ggml_tensor * out = ggml_add(ctx, mm, res);
            prod_out  = mul;
            final_out = out;
            ggml_build_forward_expand(gf, out);
        } else if (kind == 1) {
            x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            r   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            gw  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
            w0  = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, K, M);
            w1  = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, K, M);
            w2  = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, K, M);
            ggml_tensor * add = ggml_add(ctx, x, r);
            ggml_tensor * nrm = ggml_rms_norm(ctx, add, 1e-5f);
            ggml_tensor * mul = ggml_mul(ctx, nrm, gw);
            ggml_tensor * q   = ggml_mul_mat(ctx, w0, mul);
            ggml_tensor * k   = ggml_mul_mat(ctx, w1, mul);
            ggml_tensor * v   = ggml_mul_mat(ctx, w2, mul);
            ggml_tensor * s1  = ggml_add(ctx, q, k);
            ggml_tensor * out = ggml_add(ctx, s1, v);
            add_out   = add;
            prod_out  = mul;
            final_out = out;
            ggml_build_forward_expand(gf, q);
            ggml_build_forward_expand(gf, k);
            ggml_build_forward_expand(gf, v);
            ggml_build_forward_expand(gf, out);
        } else {
            gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
            w0   = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, K, M);
            res  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, T);
            ggml_tensor * glu = ggml_swiglu_split(ctx, gate, up);
            ggml_tensor * mm  = ggml_mul_mat(ctx, w0, glu);
            ggml_tensor * out = ggml_add(ctx, mm, res);
            prod_out  = glu;
            final_out = out;
            ggml_build_forward_expand(gf, out);
        }

        // Allocate all tensors cleanly in one CUDA backend buffer (zero address aliasing!)
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        CHECK(buf != nullptr, "CUDA tensor buffer allocation");

        // Upload deterministic inputs & real quantized AI65NL weights
        if (x) {
            auto vx = gen_vec((size_t) K * T, 1.0f);
            ggml_backend_tensor_set(x, vx.data(), 0, vx.size() * sizeof(float));
        }
        if (r) {
            auto vr = gen_vec((size_t) K * T, 0.5f);
            ggml_backend_tensor_set(r, vr.data(), 0, vr.size() * sizeof(float));
        }
        if (gw) {
            auto vgw = gen_vec((size_t) K, 0.25f);
            for (float & v : vgw) v += 1.0f;
            ggml_backend_tensor_set(gw, vgw.data(), 0, vgw.size() * sizeof(float));
        }
        if (gate) {
            auto vg = gen_vec((size_t) K * T, 1.0f);
            auto vu = gen_vec((size_t) K * T, 1.0f);
            ggml_backend_tensor_set(gate, vg.data(), 0, vg.size() * sizeof(float));
            ggml_backend_tensor_set(up,   vu.data(), 0, vu.size() * sizeof(float));
        }
        if (res) {
            auto vres = gen_vec((size_t) M * T, 0.2f);
            ggml_backend_tensor_set(res, vres.data(), 0, vres.size() * sizeof(float));
        }
        for (ggml_tensor * wt : { w0, w1, w2 }) {
            if (!wt) continue;
            auto wf = gen_vec((size_t) M * K, 0.03f);
            std::vector<uint8_t> Wq;
            quantize_ai65nl_matrix(wf, M, K, Wq);
            ggml_backend_tensor_set(wt, Wq.data(), 0, Wq.size());
        }

        // Pre-poison prod_out's FP32 device buffer with sentinel NaN!
        const size_t n_prod = (size_t) ggml_nelements(prod_out);
        std::vector<uint32_t> poison(n_prod, NAN_SENTINEL);
        ggml_backend_tensor_set(prod_out, poison.data(), 0, n_prod * sizeof(uint32_t));
        if (add_out) {
            std::vector<uint32_t> poison_add((size_t) ggml_nelements(add_out), NAN_SENTINEL);
            ggml_backend_tensor_set(add_out, poison_add.data(), 0, poison_add.size() * sizeof(uint32_t));
        }

        const enum ggml_status st = ggml_backend_graph_compute(cuda, gf);
        CHECK(st == GGML_STATUS_SUCCESS, "ggml_backend_graph_compute success");

        // Read back final output & poisoned intermediate FP32 buffer
        FuseCaseOutput co;
        co.name = label;
        co.y.resize((size_t) ggml_nelements(final_out));
        ggml_backend_tensor_get(final_out, co.y.data(), 0, co.y.size() * sizeof(float));
        for (float v : co.y) {
            if (!std::isfinite(v)) {
                CHECK(false, "non-finite GPU output");
                break;
            }
        }
        if (add_out) {
            co.extra_add.resize((size_t) ggml_nelements(add_out));
            ggml_backend_tensor_get(add_out, co.extra_add.data(), 0, co.extra_add.size() * sizeof(float));
        }

        std::vector<uint32_t> prod_after(n_prod, 0u);
        ggml_backend_tensor_get(prod_out, prod_after.data(), 0, n_prod * sizeof(uint32_t));
        const bool stayed_poisoned = all_bits_equal_u32(prod_after, NAN_SENTINEL);
        if (expect_f32_skipped) {
            CHECK(stayed_poisoned, "prod_out FP32 HBM buffer MUST stay untouched NaN when write_f32=false!");
        } else {
            CHECK(!stayed_poisoned, "prod_out FP32 HBM buffer MUST be written in baseline mode!");
        }
        std::printf("  [%s] K=%d M=%d T=%d | fp32_skipped_physically=%s\n",
            label, K, M, T, stayed_poisoned ? "YES (NaN intact)" : "NO (FP32 written)");

        results.push_back(std::move(co));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    run_graph_with_poison("norm_ai65_rot256",     2560, 128, 32, 0);
    run_graph_with_poison("norm_add_qkv_rot128",  1152, 128, 32, 1);
    run_graph_with_poison("swiglu_ai65_rot256",   2560, 128, 32, 2);
    run_graph_with_poison("swiglu_ai65_rot128",   1152, 128, 64, 2);

    return results;
}

static bool save_fuse_outputs(const std::string & path, const std::vector<FuseCaseOutput> & outs) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t n = (uint32_t) outs.size();
    f.write(reinterpret_cast<const char *>(&n), sizeof(n));
    for (const auto & o : outs) {
        uint64_t ny = o.y.size();
        uint64_t na = o.extra_add.size();
        f.write(reinterpret_cast<const char *>(&ny), sizeof(ny));
        f.write(reinterpret_cast<const char *>(o.y.data()), (std::streamsize) (ny * sizeof(float)));
        f.write(reinterpret_cast<const char *>(&na), sizeof(na));
        if (na > 0) {
            f.write(reinterpret_cast<const char *>(o.extra_add.data()), (std::streamsize) (na * sizeof(float)));
        }
    }
    return f.good();
}

static bool load_and_compare_fuse_outputs(const std::string & path, const std::vector<FuseCaseOutput> & outs) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[FAIL] cannot open ref file %s\n", path.c_str());
        return false;
    }
    uint32_t n = 0;
    f.read(reinterpret_cast<char *>(&n), sizeof(n));
    if (n != outs.size()) {
        std::fprintf(stderr, "[FAIL] ref case count mismatch (%u vs %zu)\n", n, outs.size());
        return false;
    }
    bool all_ok = true;
    for (size_t i = 0; i < outs.size(); ++i) {
        uint64_t ny = 0, na = 0;
        f.read(reinterpret_cast<char *>(&ny), sizeof(ny));
        std::vector<float> ref_y((size_t) ny);
        f.read(reinterpret_cast<char *>(ref_y.data()), (std::streamsize) (ny * sizeof(float)));
        f.read(reinterpret_cast<char *>(&na), sizeof(na));
        std::vector<float> ref_a((size_t) na);
        if (na > 0) {
            f.read(reinterpret_cast<char *>(ref_a.data()), (std::streamsize) (na * sizeof(float)));
        }
        const bool y_exact = (ny == outs[i].y.size()) &&
            (std::memcmp(ref_y.data(), outs[i].y.data(), (size_t) ny * sizeof(float)) == 0);
        const bool a_exact = (na == outs[i].extra_add.size()) &&
            (na == 0 || std::memcmp(ref_a.data(), outs[i].extra_add.data(), (size_t) na * sizeof(float)) == 0);
        if (!y_exact || !a_exact) {
            float max_diff = 0.0f;
            for (size_t k = 0; k < std::min(ref_y.size(), outs[i].y.size()); ++k) {
                max_diff = std::max(max_diff, std::fabs(ref_y[k] - outs[i].y[k]));
            }
            std::fprintf(stderr, "[FAIL] %s bit-identity mismatch! y_exact=%d a_exact=%d max_diff=%.6g\n",
                outs[i].name.c_str(), (int) y_exact, (int) a_exact, (double) max_diff);
            all_ok = false;
        } else {
            std::printf("  [%s] BIT-IDENTICAL vs baseline (0 byte diffs across %llu floats)\n",
                outs[i].name.c_str(), (unsigned long long) (ny + na));
        }
    }
    return all_ok;
}

static void run_outlier_gpu_parity(ggml_backend_t cuda, float sigma) {
    std::mt19937 rng(20261130);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int K : { 2560, 1152 }) {
        const int M = 128;
        const int T = 32;

        std::vector<float> wf((size_t) M * K);
        for (float & v : wf) v = nd(rng) * 0.03f;
        std::vector<uint8_t> Wq;
        std::vector<float>   W_rot;
        quantize_ai65nl_matrix(wf, M, K, Wq, &W_rot);

        // Build T=32 activations:
        //   0..15 : Gaussian N(0,1)
        //   16..23: Coherent Walsh-Hadamard 200x mode in original basis (survives rotation!)
        //   24..31: Inverse-rotated 100x spikes (and at sigma<=3.6, 10-spike tightening pattern in group 0)
        std::vector<float> X((size_t) T * K);
        const int rb = ((K & 255) == 0) ? 256 : 128;
        const float inv_sq = (rb == 256) ? 0.0625f : 0.08838834764831845f;
        for (int t = 0; t < T; ++t) {
            float * row = X.data() + (size_t) t * K;
            for (int k = 0; k < K; ++k) row[k] = nd(rng);
            if (t >= 16 && t < 24) {
                for (int i = 0; i < rb; ++i) {
                    const uint32_t sw = ai4_sign_bits[i >> 5];
                    const bool neg = ((sw >> (i & 31)) & 1u) != 0;
                    row[i] += (neg ? -1.0f : 1.0f) * (200.0f * inv_sq);
                }
            } else if (t >= 24) {
                std::vector<float> xr(K);
                ai_act_rotate_row_cpu(row, xr.data(), K);
                if (sigma <= 3.6f && t == 31) {
                    std::fill(xr.begin(), xr.begin() + 128, 0.0f);
                    for (int i = 0; i < 7; ++i) xr[i * 3] = 10.0f;
                    xr[50] = 10.5f; xr[80] = -10.6f; xr[110] = 10.7f;
                } else {
                    for (int k = 17; k < K; k += 512) {
                        xr[k] = ((k & 512) ? -100.0f : 100.0f);
                    }
                }
                ai_act_inv_rotate_row_cpu(xr.data(), row, K);
            }
        }

        // Run MUL_MAT(W, X) TWICE on CUDA0 to prove bit-exact determinism (m7 ATOM=0)
        ggml_init_params ip{ 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
        ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, K, M);
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
        ggml_build_forward_expand(gf, ty);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        CHECK(buf != nullptr, "outlier test CUDA buffer alloc");
        ggml_backend_tensor_set(tw, Wq.data(), 0, Wq.size());
        ggml_backend_tensor_set(tx, X.data(),  0, X.size() * sizeof(float));

        std::vector<float> y_gpu1((size_t) T * M), y_gpu2((size_t) T * M);
        CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS, "outlier GPU run 1");
        ggml_backend_tensor_get(ty, y_gpu1.data(), 0, y_gpu1.size() * sizeof(float));
        CHECK(ggml_backend_graph_compute(cuda, gf) == GGML_STATUS_SUCCESS, "outlier GPU run 2");
        ggml_backend_tensor_get(ty, y_gpu2.data(), 0, y_gpu2.size() * sizeof(float));

        CHECK(std::memcmp(y_gpu1.data(), y_gpu2.data(), y_gpu1.size() * sizeof(float)) == 0,
              "outlier GPU 2-run bit-exact determinism (ATOM=0)");

        // Compare vs CPU FP64 exact, CPU standard INT8, and CPU outlier-split reference
        double mse_std_spike = 0.0, mse_gpu_spike = 0.0;
        double diff_gpu_cpu_sq = 0.0, ref_cpu_sq = 0.0;
        size_t total_cpu_outliers = 0;

        for (int t = 0; t < T; ++t) {
            std::vector<float> x_rot(K);
            ai_act_rotate_row_cpu(X.data() + (size_t) t * K, x_rot.data(), K);

            std::vector<int8_t> q_std(K), q_spl(K);
            std::vector<float>  s_std(K >> 7), s_spl(K >> 7);
            std::vector<ai_act_outlier_entry> out_empty, out_spl;
            ai_act_s128_split_row_cpu(x_rot.data(), K, sigma, false, q_std.data(), s_std.data(), out_empty);
            ai_act_s128_split_row_cpu(x_rot.data(), K, sigma, true,  q_spl.data(), s_spl.data(), out_spl);
            total_cpu_outliers += out_spl.size();

            std::vector<float> y_fp64(M), y_std(M), y_spl(M);
            for (int m = 0; m < M; ++m) {
                double acc64 = 0.0;
                float a_std = 0.0f, a_spl = 0.0f;
                for (int u = 0; u < (K >> 7); ++u) {
                    float u_std = 0.0f, u_spl = 0.0f;
                    for (int i = 0; i < 128; ++i) {
                        const int k = u * 128 + i;
                        const float w = W_rot[(size_t) m * K + k];
                        acc64 += (double) w * (double) x_rot[k];
                        u_std += w * (float) q_std[k];
                        u_spl += w * (float) q_spl[k];
                    }
                    a_std = std::fmaf(u_std, s_std[u], a_std);
                    a_spl = std::fmaf(u_spl, s_spl[u], a_spl);
                }
                y_fp64[m] = (float) acc64;
                y_std[m]  = a_std;
                y_spl[m]  = a_spl;
            }
            ai_act_ai65nl_sparse_epilogue_row_cpu(Wq.data(), M, K, out_spl, y_spl.data());

            for (int m = 0; m < M; ++m) {
                const float yg = y_gpu1[(size_t) t * M + m];
                CHECK(std::isfinite(yg), "finite GPU outlier output");
                const double dg = (double) yg - (double) y_spl[m];
                diff_gpu_cpu_sq += dg * dg;
                ref_cpu_sq      += (double) y_spl[m] * (double) y_spl[m];
                if (t >= 16 && t < 24) {
                    const double e_std = (double) y_std[m] - (double) y_fp64[m];
                    const double e_gpu = (double) yg       - (double) y_fp64[m];
                    mse_std_spike += e_std * e_std;
                    mse_gpu_spike += e_gpu * e_gpu;
                }
            }
        }

        const double rel_l2 = std::sqrt(diff_gpu_cpu_sq / std::max(ref_cpu_sq, 1e-12));
        const double err_red_pct = 100.0 * (mse_gpu_spike - mse_std_spike) / std::max(mse_std_spike, 1e-12);
        std::printf("  [outlier GPU sigma=%.2f K=%4d] cpu_outliers=%zu | rel_L2(GPU vs CPU-split)=%.3e | 200x-spike MSE reduction=%.2f%% | 2-run deterministic=PASS\n",
            (double) sigma, K, total_cpu_outliers, rel_l2, err_red_pct);
        CHECK(total_cpu_outliers > 0, "expected nonzero outliers in spike test");
        CHECK(rel_l2 < 2e-3, "GPU outlier split matches CPU reference within 2e-3 rel L2");
        CHECK(err_red_pct < -90.0, "GPU outlier split achieves >90% MSE reduction on 200x coherent spikes");

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
}

static void fill_ai4_unit_random(ggml_type w_type, int M, int K, std::mt19937 & rng, std::vector<uint8_t> & out) {
    size_t unit_bytes = 0;
    int k_per_unit = 0;
    if (w_type == GGML_TYPE_AIT4_U2_512) {
        unit_bytes = 4128;
        k_per_unit = 512;
    } else if (w_type == GGML_TYPE_AIT5_U) {
        unit_bytes = 1312;
        k_per_unit = 128;
    } else if (w_type == GGML_TYPE_AIT4_U2) {
        unit_bytes = 5152;
        k_per_unit = 640;
    } else {
        CHECK(false, "unsupported type in fill_ai4_unit_random");
        return;
    }
    const size_t n_units = static_cast<size_t>(M / 16) * static_cast<size_t>(K / k_per_unit);
    out.resize(n_units * unit_bytes);
    std::uniform_real_distribution<float> sd(0.002f, 0.02f);
    for (size_t u = 0; u < n_units; ++u) {
        uint8_t * p = out.data() + u * unit_bytes;
        ggml_fp16_t * sc = reinterpret_cast<ggml_fp16_t *>(p);
        for (int r = 0; r < 16; ++r) {
            sc[r] = ggml_fp32_to_fp16(sd(rng));
        }
        uint32_t * w = reinterpret_cast<uint32_t *>(p + 32);
        const size_t n_words = (unit_bytes - 32) / 4;
        for (size_t i = 0; i < n_words; ++i) {
            w[i] = rng();
        }
    }
}

static std::vector<FuseCaseOutput> run_prefill_v2_suite(ggml_backend_t cuda) {
    struct CaseSpec {
        const char * name;
        ggml_type w_type;
        int M;
        int K;
        int N;
    };
    const CaseSpec cases[] = {
        // AIT4_U2_512 (XSH=1, K%512==0): BN=128 tails, BN=256 tails, Qwen27B N=2048, multi-strip, N<512 guard
        { "ait4_u2_512_m144_k512_n513",     GGML_TYPE_AIT4_U2_512,   144,  512,  513 },
        { "ait4_u2_512_m1040_k1024_n513",   GGML_TYPE_AIT4_U2_512,  1040, 1024,  513 },
        { "ait4_u2_512_m1024_k5120_n2048",  GGML_TYPE_AIT4_U2_512,  1024, 5120, 2048 },
        { "ait4_u2_512_m10240_k5120_n513",  GGML_TYPE_AIT4_U2_512, 10240, 5120,  513 },
        { "ait4_u2_512_m144_k512_n8_guard", GGML_TYPE_AIT4_U2_512,   144,  512,    8 },
        // AIT5_U (XSH=0 & XSH=1): BN=128 XSH=0 tails, BN=256 XSH=0 tails, Qwen27B N=512, multi-strip non-128 M, N<512 guard
        { "ait5_u_m144_k640_n513_xsh0",     GGML_TYPE_AIT5_U,        144,  640,  513 },
        { "ait5_u_m1040_k1152_n513_xsh0",   GGML_TYPE_AIT5_U,       1040, 1152,  513 },
        { "ait5_u_m1024_k5120_n512_xsh1",   GGML_TYPE_AIT5_U,       1024, 5120,  512 },
        { "ait5_u_m10256_k5120_n513_strip", GGML_TYPE_AIT5_U,      10256, 5120,  513 },
        { "ait5_u_m144_k640_n1_guard",      GGML_TYPE_AIT5_U,        144,  640,    1 },
        // AIT4_U2 (XSH=0 & XSH=1, K%640==0): BN=128 XSH=0, BN=256 XSH=1, multi-strip, N<512 specDecode guard
        { "ait4_u2_m144_k640_n513_xsh0",    GGML_TYPE_AIT4_U2,       144,  640,  513 },
        { "ait4_u2_m1040_k1280_n513_xsh1",  GGML_TYPE_AIT4_U2,      1040, 1280,  513 },
        { "ait4_u2_m10240_k5120_n512_strp", GGML_TYPE_AIT4_U2,     10240, 5120,  512 },
        { "ait4_u2_m144_k640_n32_guard",    GGML_TYPE_AIT4_U2,       144,  640,   32 },
    };

    std::vector<FuseCaseOutput> results;
    results.reserve(sizeof(cases) / sizeof(cases[0]));
    std::mt19937 rng(20261130u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (const auto & cs : cases) {
        ggml_init_params ip{ 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);

        ggml_tensor * tw = ggml_new_tensor_2d(ctx, cs.w_type, cs.K, cs.M);
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cs.K, cs.N);
        ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
        ggml_build_forward_expand(gf, ty);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cuda);
        CHECK(buf != nullptr, "prefill_v2 CUDA buffer alloc");

        std::vector<uint8_t> Wq;
        fill_ai4_unit_random(cs.w_type, cs.M, cs.K, rng, Wq);
        CHECK(ggml_nbytes(tw) == Wq.size(), "prefill_v2 weight byte size match");

        std::vector<float> X(static_cast<size_t>(cs.N) * static_cast<size_t>(cs.K));
        for (float & v : X) {
            v = nd(rng);
        }

        ggml_backend_tensor_set(tw, Wq.data(), 0, Wq.size());
        ggml_backend_tensor_set(tx, X.data(),  0, X.size() * sizeof(float));

        const enum ggml_status st = ggml_backend_graph_compute(cuda, gf);
        CHECK(st == GGML_STATUS_SUCCESS, "prefill_v2 graph_compute success");

        FuseCaseOutput co;
        co.name = cs.name;
        co.y.resize(static_cast<size_t>(cs.N) * static_cast<size_t>(cs.M));
        ggml_backend_tensor_get(ty, co.y.data(), 0, co.y.size() * sizeof(float));
        bool all_fin = true;
        for (float v : co.y) {
            if (!std::isfinite(v)) {
                all_fin = false;
                break;
            }
        }
        CHECK(all_fin, "prefill_v2 output finite");
        std::printf("  [%s] M=%d K=%d N=%d finite=%s\n", cs.name, cs.M, cs.K, cs.N, all_fin ? "YES" : "NO");

        results.push_back(std::move(co));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    return results;
}

int main(int argc, char ** argv) {
    std::string mode, out_path, ref_path;
    float sigma = 6.0f;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--ref") == 0 && i + 1 < argc) {
            ref_path = argv[++i];
        } else if (std::strcmp(argv[i], "--sigma") == 0 && i + 1 < argc) {
            sigma = std::strtof(argv[++i], nullptr);
        }
    }

    ggml_backend_t cuda = init_cuda_backend();
    if (!cuda) {
        return 2;
    }

    if (mode == "fuse-base") {
        std::printf("[test-ai-act-opt-gpu] mode=fuse-base\n");
        auto outs = run_fuse_suite(cuda, /*expect_f32_skipped=*/false);
        CHECK(!out_path.empty() && save_fuse_outputs(out_path, outs), "save baseline fuse outputs");
    } else if (mode == "fuse-on") {
        std::printf("[test-ai-act-opt-gpu] mode=fuse-on\n");
        auto outs = run_fuse_suite(cuda, /*expect_f32_skipped=*/true);
        CHECK(!ref_path.empty() && load_and_compare_fuse_outputs(ref_path, outs), "compare fuse outputs bit-identically vs baseline");
    } else if (mode == "outlier") {
        std::printf("[test-ai-act-opt-gpu] mode=outlier sigma=%.2f\n", (double) sigma);
        run_outlier_gpu_parity(cuda, sigma);
    } else if (mode == "prefill-v2-base") {
        std::printf("[test-ai-act-opt-gpu] mode=prefill-v2-base\n");
        auto outs = run_prefill_v2_suite(cuda);
        CHECK(!out_path.empty() && save_fuse_outputs(out_path, outs), "save baseline prefill_v2 outputs");
    } else if (mode == "prefill-v2-on") {
        std::printf("[test-ai-act-opt-gpu] mode=prefill-v2-on\n");
        auto outs = run_prefill_v2_suite(cuda);
        CHECK(!ref_path.empty() && load_and_compare_fuse_outputs(ref_path, outs), "compare prefill_v2 outputs bit-identically vs baseline");
    } else {
        std::fprintf(stderr, "Usage: %s --mode fuse-base --out <file> | --mode fuse-on --ref <file> | --mode outlier [--sigma 6.0] | --mode prefill-v2-base --out <file> | --mode prefill-v2-on --ref <file>\n", argv[0]);
        ggml_backend_free(cuda);
        return 2;
    }

    ggml_backend_free(cuda);
    if (g_failures == 0) {
        std::printf("[test-ai-act-opt-gpu] PASSED (mode=%s, failures=0)\n", mode.c_str());
        return 0;
    }
    std::fprintf(stderr, "[test-ai-act-opt-gpu] FAILED (mode=%s, failures=%d)\n", mode.c_str(), g_failures);
    return 1;
}
