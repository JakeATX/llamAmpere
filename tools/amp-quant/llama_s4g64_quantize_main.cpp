#include "ai4_v3_encode.h"
#include "amp_cal_format.h"
#include "amp_fold.h"
#include "amp_mckp_alloc.h"
#include "amp_portability.h"
#include "ggml-s4g64-impl.h"
#include "s4g64_gptq_cuda.h"
#include "s4g64_mix_recipe.h"

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

static void print_usage(const char * prog) {
    printf("Usage: %s -m <model-bf16.gguf> -o <out.gguf> --mode <mode> [options]\n\n"
           "Modes:\n"
           "  s4g64-gptq   : Native S4G64 (4.25 bpw, D*H64) with full-Hessian 64-col block GPTQ/LDLQ\n"
           "  s4g64-rtn    : Native S4G64 (4.25 bpw, D*H64) with MSE-optimal RTN (no Hessian required)\n"
           "  nvfp4-gptq   : Fair NVFP4 (4.50 bpw + F32 scalar .scale) with identical full-Hessian GPTQ\n"
           "  nvfp4-rtn    : Fair NVFP4 (4.50 bpw + F32 scalar .scale) RTN\n\n"
           "Options:\n"
           "  --cal <file.ampcal>      Precomputed .ampcal calibration file (repeatable or comma-separated for layer shards)\n"
           "  --mix-recipe <file>      Opt-in regex mix recipe (<regex> <s4g64|q4u_g256|ai65nl|ai8h|ait2_u2_512|ait3_u2_512|ait4_u2_512|aif25_v3[_128]|aif35_v3[_128]|nvfp4|q8_0|q6_k|q4_0|f16|bf16|f32|keep>)\n"
           "  --sym7                   Use [-7, 7] instead of [-8, 7] for S4G64 (G4 A/B)\n"
           "  --damp <float>           Relative trace damping (default: 0.01)\n"
           "  --damp-floor <float>     Opt-in floor applied to relative trace damping: eff_damp = max(damp, damp_floor) (default: 0)\n"
           "  --no-intra               Disable intra-64 column Cholesky error compensation\n"
           "  --fold / --no-fold       Toggle on-the-fly PIS/SwiGLU/head-norm folding (default: ON for nvfp4 with --cal, OFF for s4g64)\n"
           "  --embd-fmt <q8_0|q6_k|keep>   Token embedding format (default: q8_0)\n"
           "  --output-fmt <q6_k|q8_0|keep> Output lm_head format (default: q6_k)\n"
           "  --dry-run-budget         Print exact per-type bytes, trunk bpw, GiB, and 1M-ctx KV headroom without loading weights\n"
           "  --tensor-list <file>     Text list '<name> <K> <M> [E] [src_fmt]' for --dry-run-budget without a GGUF file\n"
           "  --kv-ctx <N>             Context length for --dry-run-budget KV projection (default: 1048576)\n"
           "  --kv-ubatch <N>          Microbatch size for --dry-run-budget ring sizing (default: 4096)\n"
           "  --kv-tail <N>            Unsealed tail rows for --dry-run-budget ring sizing (default: 4096)\n"
           "  --kv-full-layers <N>     Override full-attention layer count for --dry-run-budget\n"
           "  --kv-swa-layers <N>      Override SWA layer count for --dry-run-budget\n"
           "  --kv-swa-win <N>         Override SWA window for --dry-run-budget\n"
           "  --kv-hkv <N>             Override KV head count for --dry-run-budget\n"
           "  --kv-head-dim <N>        Override KV head dim for --dry-run-budget\n"
           "  --drafter-gib <float>    Drafter VRAM footprint for --dry-run-budget (default: 1.755)\n"
           "  --vram-gib <float>       Usable GPU VRAM budget for --dry-run-budget (default: 23.0)\n"
           "  --allow-unweighted       Allow *-gptq without --cal (falls back to RTN)\n"
           "  --ai4-refine-passes <N>  Scale+Viterbi refine passes for AITk/AIF25 (1 or 2, default: 2)\n"
           "  --ai4-mm-iters <N>       MM-Viterbi proximal iterations for AITk/AIF25 (0..4, default: 2)\n"
           "  --ai4-no-psp             Disable per-survivor intra-8 prefix carry in AITk/AIF25\n"
           "  --only-tensor <substr>   Smoke-encode matching trunk tensor(s) only, print timing + FNV-64 hash, discard output\n"
           "  --cpu-only               Run pure CPU path without CUDA\n"
           "  -v, --verbose            Verbose per-tensor stats\n"
           "  -h, --help               Show help\n",
           prog);
}

static ggml_type parse_aux_fmt(const std::string & s, ggml_type src_type) {
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q6_k") return GGML_TYPE_Q6_K;
    if (s == "keep") return src_type;
    return GGML_TYPE_COUNT;
}

static bool is_sensitive_excluded_name(const std::string & name) {
    return name.find("ssm_conv1d") != std::string::npos ||
           name.find("shortconv.conv.weight") != std::string::npos ||
           name.find("ssm_alpha.weight") != std::string::npos ||
           name.find("ssm_beta.weight") != std::string::npos ||
           name.find("ssm_ba.weight") != std::string::npos ||
           name.find("ssm_beta_alpha.weight") != std::string::npos ||
           name.find("ple_conv1d.weight") != std::string::npos ||
           name.find("ffn_gate_inp.weight") != std::string::npos ||
           name.find("ffn_gate_inp_shexp.weight") != std::string::npos ||
           name.find("attn_sinks.weight") != std::string::npos ||
           name.find("attn_sink_proj.weight") != std::string::npos ||
           name.find("indexer.") != std::string::npos ||
           name.find("cls.") == 0 ||
           name.find("a.") == 0 ||
           name.find("mm.") == 0 ||
           name.find(".patch_") != std::string::npos;
}

static bool convert_raw_slice_to_f32(ggml_type src_type, const uint8_t * src, int64_t M, int64_t K, std::vector<float> & out) {
    out.resize((size_t) M * (size_t) K);
    const size_t row_bytes = ggml_row_size(src_type, K);
    if (src_type == GGML_TYPE_F32) {
        std::memcpy(out.data(), src, (size_t) M * (size_t) K * sizeof(float));
        return true;
    }
    if (src_type == GGML_TYPE_F16) {
        #pragma omp parallel for schedule(static) if (M * K >= 262144)
        for (int64_t r = 0; r < M; ++r) {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src + (size_t) r * row_bytes),
                                   out.data() + (size_t) r * (size_t) K, K);
        }
        return true;
    }
    if (src_type == GGML_TYPE_BF16) {
        #pragma omp parallel for schedule(static) if (M * K >= 262144)
        for (int64_t r = 0; r < M; ++r) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src + (size_t) r * row_bytes),
                                   out.data() + (size_t) r * (size_t) K, K);
        }
        return true;
    }
    const auto * tr = ggml_get_type_traits(src_type);
    if (!tr || !tr->to_float) return false;
    for (int64_t r = 0; r < M; ++r) {
        tr->to_float(src + (size_t) r * row_bytes, out.data() + (size_t) r * (size_t) K, K);
    }
    return true;
}

static bool encode_std_raw_type(const float * src, int64_t n_rows, int64_t K, ggml_type dst_type, const float * imat_w, std::vector<uint8_t> & out) {
    if (dst_type == GGML_TYPE_F32) {
        out.resize((size_t) n_rows * (size_t) K * sizeof(float));
        std::memcpy(out.data(), src, out.size());
        return true;
    }
    if (dst_type == GGML_TYPE_F16) {
        out.resize((size_t) n_rows * (size_t) K * sizeof(ggml_fp16_t));
        ggml_fp32_to_fp16_row(src, reinterpret_cast<ggml_fp16_t *>(out.data()), n_rows * K);
        return true;
    }
    if (dst_type == GGML_TYPE_BF16) {
        out.resize((size_t) n_rows * (size_t) K * sizeof(ggml_bf16_t));
        ggml_fp32_to_bf16_row_ref(src, reinterpret_cast<ggml_bf16_t *>(out.data()), n_rows * K);
        return true;
    }
    const int64_t blck = ggml_blck_size(dst_type);
    if (blck <= 0 || (K % blck) != 0) return false;
    const size_t row_sz = ggml_row_size(dst_type, K);
    out.resize((size_t) n_rows * row_sz);
    ggml_quantize_init(dst_type);
    const float * eff_imat = (dst_type == GGML_TYPE_Q8_0) ? nullptr : imat_w;
    if (n_rows >= 256) {
        std::atomic<bool> ok{ true };
        const int64_t chunk_rows = 256;
        const int64_t n_chunks = (n_rows + chunk_rows - 1) / chunk_rows;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int64_t ci = 0; ci < n_chunks; ++ci) {
            const int64_t r0 = ci * chunk_rows;
            const int64_t nr = std::min<int64_t>(chunk_rows, n_rows - r0);
            const size_t got = ggml_quantize_chunk(
                dst_type,
                src + (size_t) r0 * (size_t) K,
                out.data() + (size_t) r0 * row_sz,
                0, nr, K, eff_imat);
            if (got != (size_t) nr * row_sz) ok.store(false, std::memory_order_relaxed);
        }
        return ok.load(std::memory_order_relaxed);
    }
    const size_t got = ggml_quantize_chunk(dst_type, src, out.data(), 0, n_rows, K, eff_imat);
    return got == out.size();
}

static bool write_padding_zeros(std::ofstream & fout, size_t nbytes) {
    static const char zeros[4096] = {};
    while (nbytes > 0) {
        const size_t chunk = std::min(nbytes, sizeof(zeros));
        fout.write(zeros, (std::streamsize) chunk);
        if (!fout.good()) return false;
        nbytes -= chunk;
    }
    return true;
}

static std::string make_scale_tensor_name(const std::string & wname) {
    static constexpr const char * SUF = ".weight";
    const size_t sl = std::strlen(SUF);
    if (wname.size() > sl && wname.compare(wname.size() - sl, sl, SUF) == 0) {
        return wname.substr(0, wname.size() - sl) + ".scale";
    }
    return wname + ".scale";
}

// Uniform-G256 Q4_K encoder (s[0..7]=1, m[0..7]=1, full FP16 d and dmin, exact 144 B/block).
// Compatible with fast bit-sliced m16n8k64.s4 in-place repack; supports unrotated full-Hessian GPTQ/LDLQ.
static bool q4u_g256_encode_matrix(
        const float * W_f32,
        int64_t M,
        int64_t K,
        const s4g64_hess_plan * plan_opt,
        const double * H_orig_opt,
        bool enable_gptq,
        bool intra_gptq,
        uint8_t * dst_bytes,
        size_t dst_nbytes,
        s4g64_quant_stats * stats_out) {
    if (!W_f32 || !dst_bytes || M <= 0 || K <= 0 || (K % 256) != 0 || (M % 16) != 0) return false;
    const int64_t nb256 = K / 256;
    const int64_t nu64  = K / 64;
    const size_t expect = (size_t) M * (size_t) nb256 * 144u;
    if (dst_nbytes != expect) return false;

    const bool do_gptq = enable_gptq && plan_opt != nullptr && plan_opt->is_nvfp4 &&
                         plan_opt->K == K && plan_opt->U_rot.size() == (size_t) K * (size_t) K;
    std::vector<float> Y(W_f32, W_f32 + (size_t) M * (size_t) K);
    std::vector<float> err_blk(do_gptq ? (size_t) M * 64u : 0u, 0.0f);

    // Precompute diagonal curvature weights for clip-grid search & LS scale refit.
    std::vector<float> h_wt((size_t) K, 1.0f);
    if (H_orig_opt != nullptr) {
        double mean_d = 0.0;
        for (int64_t c = 0; c < K; ++c) mean_d += std::max(0.0, H_orig_opt[(size_t) c * (size_t) K + (size_t) c]);
        mean_d = std::max(1e-30, mean_d / (double) K);
        for (int64_t c = 0; c < K; ++c) {
            const double d = std::max(0.0, H_orig_opt[(size_t) c * (size_t) K + (size_t) c]);
            h_wt[(size_t) c] = (float) std::max(1e-6, d / mean_d);
        }
    } else if (do_gptq && plan_opt->D_sub64.size() == (size_t) K) {
        double mean_d = 0.0;
        for (int64_t c = 0; c < K; ++c) mean_d += std::max(0.0f, plan_opt->D_sub64[(size_t) c]);
        mean_d = std::max(1e-30, mean_d / (double) K);
        for (int64_t c = 0; c < K; ++c) {
            h_wt[(size_t) c] = (float) std::max(1e-6, (double) std::max(0.0f, plan_opt->D_sub64[(size_t) c]) / mean_d);
        }
    }

    auto pick_dm_q4u = [&](const float * y256, int64_t c0, uint16_t & out_d, uint16_t & out_m) {
        float wmin = 0.0f, wmax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float v = std::isfinite(y256[i]) ? y256[i] : 0.0f;
            if (i == 0) { wmin = wmax = v; }
            else { if (v < wmin) wmin = v; if (v > wmax) wmax = v; }
        }
        // Keep m >= 0 (wmin_eff <= 0) for standard Q4_K sign convention.
        const float lo_base = std::min(0.0f, wmin);
        const float hi_base = std::max(0.0f, wmax);
        if (hi_base - lo_base <= 1e-30f) {
            out_d = 0u;
            out_m = 0u;
            return;
        }
        static constexpr float CLIPS[6] = { 1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f };
        double best_err = 1e300;
        uint16_t best_dh = 0u, best_mh = 0u;
        for (int ci = 0; ci < 6; ++ci) {
            const float lo = lo_base * CLIPS[ci];
            const float hi = hi_base * CLIPS[ci];
            float d = (hi - lo) / 15.0f;
            float m = -lo;
            if (!(d > 0.0f)) continue;
            // 2-step weighted least-squares refit of (d, m) minimizing sum wt * (d*q - m - y)^2.
            for (int it = 0; it < 2; ++it) {
                const float inv_d = 1.0f / d;
                double sw = 0.0, sq = 0.0, sqq = 0.0, sy = 0.0, sqy = 0.0;
                for (int i = 0; i < 256; ++i) {
                    const double wt = (double) h_wt[(size_t) (c0 + i)];
                    const double y  = std::isfinite(y256[i]) ? (double) y256[i] : 0.0;
                    const double q  = (double) std::clamp((int) std::llrint((y + m) * inv_d), 0, 15);
                    sw  += wt;
                    sq  += wt * q;
                    sqq += wt * q * q;
                    sy  += wt * y;
                    sqy += wt * q * y;
                }
                const double det = sqq * sw - sq * sq;
                if (det > 1e-24) {
                    const double d_new = (sw * sqy - sq * sy) / det;
                    const double m_new = (sq * sqy - sqq * sy) / det; // note: w = d*q - m -> normal eq
                    if (std::isfinite(d_new) && d_new > 0.0 && std::isfinite(m_new) && m_new >= 0.0) {
                        d = (float) d_new;
                        m = (float) m_new;
                    }
                }
            }
            const uint16_t dh = s4g64_fp32_to_fp16(d);
            const uint16_t mh = s4g64_fp32_to_fp16(std::max(0.0f, m));
            const float d16 = s4g64_fp16_to_fp32(dh);
            const float m16 = s4g64_fp16_to_fp32(mh);
            if (!(d16 > 0.0f) || !std::isfinite(d16) || !std::isfinite(m16)) continue;
            const float inv16 = 1.0f / d16;
            double err = 0.0;
            for (int i = 0; i < 256; ++i) {
                const double wt = (double) h_wt[(size_t) (c0 + i)];
                const double y  = std::isfinite(y256[i]) ? (double) y256[i] : 0.0;
                const double q  = (double) std::clamp((int) std::llrint((y + m16) * inv16), 0, 15);
                const double df = (d16 * q - m16) - y;
                err += wt * df * df;
            }
            if (err < best_err) {
                best_err = err;
                best_dh = dh;
                best_mh = mh;
            }
        }
        out_d = best_dh;
        out_m = best_mh;
    };

    const size_t row_bytes = (size_t) nb256 * 144u;
    std::vector<uint16_t> dh_blk((size_t) M, 0u), mh_blk((size_t) M, 0u);

    for (int64_t bk = 0; bk < nu64; ++bk) {
        const int64_t col0 = bk * 64;
        const int64_t gb   = bk / 4;
        const int64_t sub  = bk & 3; // 0..3 inside the 256-col Q4_K block
        const float * U_sub = (do_gptq && intra_gptq && plan_opt->U_sub64.size() == (size_t) nu64 * 4096u)
            ? (plan_opt->U_sub64.data() + (size_t) bk * 4096u) : nullptr;

        if (sub == 0) {
            #pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < M; ++r) {
                pick_dm_q4u(Y.data() + (size_t) r * (size_t) K + (size_t) (gb * 256), gb * 256, dh_blk[(size_t) r], mh_blk[(size_t) r]);
                uint8_t * blk = dst_bytes + (size_t) r * row_bytes + (size_t) gb * 144u;
                std::memcpy(blk + 0, &dh_blk[(size_t) r], 2);
                std::memcpy(blk + 2, &mh_blk[(size_t) r], 2);
                // Uniform G256 scales: s[0..7] = 1, m[0..7] = 1 (accepted by fast S4 packer).
                for (int j = 0; j < 8; ++j) blk[4 + j] = 1u;
                for (int j = 0; j < 4; ++j) blk[12 + j] = 0x11u;
                std::memset(blk + 16, 0, 128);
            }
        }

        #pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < M; ++r) {
            const float d16 = (dh_blk[(size_t) r] & 0x7FFFu) ? s4g64_fp16_to_fp32(dh_blk[(size_t) r]) : 0.0f;
            const float m16 = s4g64_fp16_to_fp32(mh_blk[(size_t) r]);
            const float inv16 = (d16 > 0.0f) ? (1.0f / d16) : 0.0f;
            const float * y0 = Y.data() + (size_t) r * (size_t) K + (size_t) col0;
            const float * w0 = W_f32 + (size_t) r * (size_t) K + (size_t) col0;
            uint8_t * qs = dst_bytes + (size_t) r * row_bytes + (size_t) gb * 144u + 16u + (size_t) sub * 32u;

            float y_cur[64];
            for (int c = 0; c < 64; ++c) y_cur[c] = std::isfinite(y0[c]) ? y0[c] : 0.0f;
            float * ed = do_gptq ? (err_blk.data() + (size_t) r * 64u) : nullptr;
            for (int c = 0; c < 64; ++c) {
                const int q = (d16 > 0.0f) ? std::clamp((int) std::llrint((y_cur[c] + m16) * inv16), 0, 15) : 0;
                const float wh = (float) q * d16 - m16;
                if (c < 32) qs[c] = (uint8_t) (qs[c] & 0xF0u) | (uint8_t) q;
                else        qs[c - 32] = (uint8_t) (qs[c - 32] & 0x0Fu) | (uint8_t) (q << 4);
                const float y_orig = std::isfinite(y0[c]) ? y0[c] : 0.0f;
                const float w_orig = std::isfinite(w0[c]) ? w0[c] : 0.0f;
                if (ed) ed[c] = w_orig - wh;
                if (U_sub && c + 1 < 64) {
                    const float e_i = y_orig - wh;
                    const float * urow = U_sub + c * 64;
                    for (int c2 = c + 1; c2 < 64; ++c2) y_cur[c2] += e_i * urow[c2];
                }
            }
        }

        if (do_gptq && col0 + 64 < K) {
            const int64_t col_next = col0 + 64;
            const int64_t rem = K - col_next;
            #pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < M; ++r) {
                const float * ed = err_blk.data() + (size_t) r * 64u;
                float * yrem = Y.data() + (size_t) r * (size_t) K + (size_t) col_next;
                for (int b = 0; b < 64; ++b) {
                    const float e = ed[b];
                    if (e == 0.0f) continue;
                    const float * ub = plan_opt->U_rot.data() + (size_t) (col0 + b) * (size_t) K + (size_t) col_next;
                    for (int64_t c = 0; c < rem; ++c) yrem[c] += e * ub[c];
                }
            }
        }
    }

    // Roundtrip verification using exact ggml dequantize_row_q4_K.
    const auto * tr = ggml_get_type_traits(GGML_TYPE_Q4_K);
    if (!tr || !tr->to_float) return false;
    double dot = 0.0, nw = 0.0, nq = 0.0, sse = 0.0;
    int64_t nans = 0;
    std::vector<float> dq((size_t) K);
    for (int64_t r = 0; r < M; ++r) {
        tr->to_float(dst_bytes + (size_t) r * row_bytes, dq.data(), K);
        const float * wr = W_f32 + (size_t) r * (size_t) K;
        for (int64_t c = 0; c < K; ++c) {
            const float wv = wr[c], qv = dq[(size_t) c];
            if (!std::isfinite(qv)) ++nans;
            dot += (double) wv * (double) qv;
            nw  += (double) wv * (double) wv;
            nq  += (double) qv * (double) qv;
            const double d = (double) wv - (double) qv;
            sse += d * d;
        }
    }
    if (stats_out) {
        stats_out->ok = (nans == 0);
        stats_out->nan_count = nans;
        stats_out->damp_used = do_gptq ? plan_opt->damp_used : 0.0;
        stats_out->h_diag_max_over_med = do_gptq ? plan_opt->h_diag_max_over_med : 1.0;
        stats_out->cos_sim = (nw > 0.0 && nq > 0.0) ? (dot / std::sqrt(nw * nq)) : 1.0;
        stats_out->rel_w_rmse = (nw > 0.0) ? std::sqrt(sse / nw) : 0.0;
        stats_out->weighted_rel_err = stats_out->rel_w_rmse;
    }
    return nans == 0;
}

} // namespace

int main(int argc, char ** argv) {
    const auto t_start = std::chrono::steady_clock::now();

    std::string model_path;
    std::string out_path;
    std::vector<std::string> cal_paths;
    std::string mode_str;
    std::string mix_recipe_path;
    std::string tensor_list_path;
    std::string embd_fmt = "q8_0";
    std::string out_fmt  = "q6_k";
    bool allow_neg8     = true;
    bool intra_gptq     = true;
    bool fold_opt       = true;
    bool fold_set       = false;
    bool allow_unwt     = false;
    bool cpu_only       = false;
    bool verbose        = false;
    bool dry_run_budget = false;
    int  ai4_refine_passes = 2;
    int  ai4_mm_iters      = 2;
    bool ai4_use_psp       = true;
    std::string only_tensor;
    double damp         = 0.01;
    double damp_floor   = 0.0;
    s4q_mix::BudgetParams bparams;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "-o" || a == "--out")   && i + 1 < argc) out_path   = argv[++i];
        else if (a == "--cal"  && i + 1 < argc) {
            std::string cerr;
            if (!s4q_mix::append_cal_paths(argv[++i], cal_paths, &cerr)) {
                fprintf(stderr, "ERROR: %s\n", cerr.c_str());
                return 2;
            }
        }
        else if (a == "--mode" && i + 1 < argc) mode_str = argv[++i];
        else if (a == "--mix-recipe" && i + 1 < argc) mix_recipe_path = argv[++i];
        else if (a == "--tensor-list" && i + 1 < argc) tensor_list_path = argv[++i];
        else if (a == "--dry-run-budget")       dry_run_budget = true;
        else if (a == "--sym7")                 allow_neg8 = false;
        else if (a == "--damp" && i + 1 < argc) damp = std::atof(argv[++i]);
        else if (a == "--damp-floor" && i + 1 < argc) damp_floor = std::atof(argv[++i]);
        else if (a == "--kv-ctx" && i + 1 < argc)         bparams.kv_ctx = std::atoll(argv[++i]);
        else if (a == "--kv-ubatch" && i + 1 < argc)      bparams.n_ubatch = std::atoll(argv[++i]);
        else if (a == "--kv-tail" && i + 1 < argc)        bparams.sj_tail = std::atoll(argv[++i]);
        else if (a == "--kv-full-layers" && i + 1 < argc) bparams.full_layers = std::atoll(argv[++i]);
        else if (a == "--kv-swa-layers" && i + 1 < argc)  bparams.swa_layers = std::atoll(argv[++i]);
        else if (a == "--kv-swa-win" && i + 1 < argc)     bparams.swa_window = std::atoll(argv[++i]);
        else if (a == "--kv-hkv" && i + 1 < argc)         bparams.n_head_kv = std::atoll(argv[++i]);
        else if (a == "--kv-head-dim" && i + 1 < argc)    bparams.head_dim = std::atoll(argv[++i]);
        else if (a == "--drafter-gib" && i + 1 < argc)    bparams.drafter_gib = std::atof(argv[++i]);
        else if (a == "--vram-gib" && i + 1 < argc)       bparams.vram_gib = std::atof(argv[++i]);
        else if (a == "--no-intra")             intra_gptq = false;
        else if (a == "--fold")                 { fold_opt = true;  fold_set = true; }
        else if (a == "--no-fold")              { fold_opt = false; fold_set = true; }
        else if (a == "--embd-fmt" && i + 1 < argc)   embd_fmt = argv[++i];
        else if (a == "--output-fmt" && i + 1 < argc) out_fmt  = argv[++i];
        else if (a == "--allow-unweighted")     allow_unwt = true;
        else if (a == "--ai4-refine-passes" && i + 1 < argc) ai4_refine_passes = std::atoi(argv[++i]);
        else if (a == "--ai4-mm-iters" && i + 1 < argc)      ai4_mm_iters      = std::atoi(argv[++i]);
        else if (a == "--ai4-no-psp")           ai4_use_psp = false;
        else if (a == "--only-tensor" && i + 1 < argc)       only_tensor       = argv[++i];
        else if (a == "--cpu-only")             cpu_only = true;
        else if (a == "-v" || a == "--verbose") verbose = true;
        else {
            fprintf(stderr, "ERROR: unknown argument '%s'\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (damp_floor < 0.0 || !std::isfinite(damp_floor) || !std::isfinite(damp) || damp < 0.0) {
        fprintf(stderr, "ERROR: --damp and --damp-floor must be finite and >= 0\n");
        return 2;
    }
    if (ai4_refine_passes < 1 || ai4_refine_passes > 2 || ai4_mm_iters < 0 || ai4_mm_iters > 4) {
        fprintf(stderr, "ERROR: --ai4-refine-passes must be 1..2 and --ai4-mm-iters must be 0..4\n");
        return 2;
    }
    const double eff_damp = std::max(damp, damp_floor);

    s4q_mix::MixRecipe mix_recipe;
    bool have_mix_recipe = false;
    if (!mix_recipe_path.empty()) {
        std::string rerr;
        if (!mix_recipe.load_file(mix_recipe_path, &rerr)) {
            fprintf(stderr, "ERROR: %s\n", rerr.c_str());
            return 2;
        }
        have_mix_recipe = true;
    }

    if (dry_run_budget) {
        if (mode_str.empty()) mode_str = "s4g64-rtn";
    } else if (model_path.empty() || out_path.empty() || mode_str.empty()) {
        fprintf(stderr, "ERROR: -m, -o, and --mode are required\n");
        print_usage(argv[0]);
        return 1;
    }

    bool use_nvfp4 = false;
    bool use_gptq  = false;
    if (mode_str == "s4g64-gptq")      { use_nvfp4 = false; use_gptq = true; }
    else if (mode_str == "s4g64-rtn")  { use_nvfp4 = false; use_gptq = false; }
    else if (mode_str == "nvfp4-gptq") { use_nvfp4 = true;  use_gptq = true; }
    else if (mode_str == "nvfp4-rtn")  { use_nvfp4 = true;  use_gptq = false; }
    else {
        fprintf(stderr, "ERROR: invalid --mode '%s'\n", mode_str.c_str());
        return 2;
    }

    // Metadata-only --dry-run-budget using a plain text tensor list (zero GGUF/GPU needed).
    if (dry_run_budget && !tensor_list_path.empty()) {
        std::vector<s4q_mix::TensorDesc> tds;
        std::string terr;
        if (!s4q_mix::load_tensor_list_file(tensor_list_path, tds, &terr)) {
            fprintf(stderr, "ERROR: %s\n", terr.c_str());
            return 2;
        }
        const s4q_mix::MixFmt trunk_mfmt = use_nvfp4 ? s4q_mix::MixFmt::NVFP4 : s4q_mix::MixFmt::S4G64;
        for (auto & td : tds) {
            const uint32_t role = amp::amp_classify_tensor_role(td.name, td.K, td.M, td.E);
            const bool is_1d = (td.M <= 1);
            td.is_trunk = !is_1d && !(role & (amp::AMP_ROLE_EMBED | amp::AMP_ROLE_OUTPUT)) &&
                          td.name != "token_embd.weight" && td.name != "output.weight";
            s4q_mix::MixFmt mf = td.src_fmt;
            if (have_mix_recipe && mix_recipe.match(td.name, mf)) {
                if (mf == s4q_mix::MixFmt::KEEP) mf = td.src_fmt;
                std::string verr;
                if (!s4q_mix::validate_shape(mf, td.K, td.M, td.E, &verr)) {
                    fprintf(stderr, "ERROR: mix recipe rule for '%s': %s\n", td.name.c_str(), verr.c_str());
                    return 2;
                }
            } else if (is_1d) {
                mf = td.src_fmt;
            } else if (role & amp::AMP_ROLE_EMBED) {
                mf = (embd_fmt == "q6_k") ? s4q_mix::MixFmt::Q6_K : (embd_fmt == "keep" ? td.src_fmt : s4q_mix::MixFmt::Q8_0);
            } else if (role & amp::AMP_ROLE_OUTPUT) {
                mf = (out_fmt == "q8_0") ? s4q_mix::MixFmt::Q8_0 : (out_fmt == "keep" ? td.src_fmt : s4q_mix::MixFmt::Q6_K);
            } else if (is_sensitive_excluded_name(td.name) ||
                       (role & (amp::AMP_ROLE_STRUCTURAL | amp::AMP_ROLE_MOE_ROUTER | amp::AMP_ROLE_MTP))) {
                mf = td.src_fmt;
            } else if ((td.K % 64) == 0 && (td.M % 16) == 0) {
                mf = trunk_mfmt;
            } else {
                mf = s4q_mix::MixFmt::Q8_0;
            }
            td.dst_fmt = mf;
            td.raw_bytes = s4q_mix::exact_tensor_nbytes(mf, td.K, td.M, td.E);
        }
        const auto sum = s4q_mix::compute_budget_summary(tds, bparams);
        s4q_mix::print_budget_report(sum, bparams, "tensor-list=" + tensor_list_path + (have_mix_recipe ? " recipe=" + mix_recipe_path : ""));
        return 0;
    }

    if (dry_run_budget && model_path.empty()) {
        fprintf(stderr, "ERROR: --dry-run-budget requires either -m <model.gguf> or --tensor-list <file>\n");
        return 1;
    }

    if (!dry_run_budget && use_gptq && cal_paths.empty() && !allow_unwt) {
        fprintf(stderr, "ERROR: mode '%s' requires --cal <.ampcal> (or pass --allow-unweighted)\n", mode_str.c_str());
        return 2;
    }
    if (!fold_set) fold_opt = (!cal_paths.empty() && use_nvfp4 && cal_paths.size() == 1u);

    std::array<uint8_t, 32> model_sha{};
    uint64_t model_file_size = 0;
    if (!dry_run_budget && !amp::fingerprint_gguf_header(model_path, model_sha, model_file_size)) {
        fprintf(stderr, "ERROR: cannot fingerprint '%s'\n", model_path.c_str());
        return 2;
    }

    struct ggml_context * ggml_in = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&ggml_in };
    struct gguf_context * gf_in = gguf_init_from_file(model_path.c_str(), gp);
    if (!gf_in || !ggml_in) {
        fprintf(stderr, "ERROR: failed opening GGUF '%s'\n", model_path.c_str());
        if (gf_in) gguf_free(gf_in);
        if (ggml_in) ggml_free(ggml_in);
        return 2;
    }

    const int64_t n_in = gguf_get_n_tensors(gf_in);
    std::string arch = "unknown";
    if (const int64_t kid = gguf_find_key(gf_in, "general.architecture"); kid >= 0 && gguf_get_kv_type(gf_in, kid) == GGUF_TYPE_STRING) {
        arch = gguf_get_val_str(gf_in, kid);
    }
    int64_t n_layers = -1;
    int64_t n_nextn  = 0;
    if (!arch.empty() && arch != "unknown") {
        auto read_u32_or_i32 = [&](const std::string & key, int64_t & out_v) {
            const int64_t kid = gguf_find_key(gf_in, key.c_str());
            if (kid < 0) return;
            if (gguf_get_kv_type(gf_in, kid) == GGUF_TYPE_UINT32) out_v = (int64_t) gguf_get_val_u32(gf_in, kid);
            else if (gguf_get_kv_type(gf_in, kid) == GGUF_TYPE_INT32) out_v = (int64_t) gguf_get_val_i32(gf_in, kid);
        };
        read_u32_or_i32(arch + ".block_count", n_layers);
        read_u32_or_i32(arch + ".nextn_predict_layers", n_nextn);
    }
    const int64_t n_main_layers = (n_layers > 0 && n_nextn > 0 && n_nextn < n_layers) ? (n_layers - n_nextn) : -1;

    std::vector<std::unique_ptr<amp::AmpCalReader>> cal_readers;
    std::unordered_map<std::string, amp::AmpTensorRecord> cal_topo;
    std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> tensor_cal_owner; // name -> (shard_idx, gid)
    bool have_cal = false;
    if (!dry_run_budget && !cal_paths.empty()) {
        for (size_t si = 0; si < cal_paths.size(); ++si) {
            auto reader = std::make_unique<amp::AmpCalReader>();
            std::string err;
            if (!reader->open(cal_paths[si], &err)) {
                fprintf(stderr, "ERROR: failed opening --cal '%s': %s\n", cal_paths[si].c_str(), err.c_str());
                gguf_free(gf_in); ggml_free(ggml_in);
                return 2;
            }
            if (reader->meta().model_sha256 != model_sha || reader->meta().model_file_size != model_file_size) {
                fprintf(stderr, "ERROR: calibration '%s' was created for a different GGUF\n", cal_paths[si].c_str());
                gguf_free(gf_in); ggml_free(ggml_in);
                return 2;
            }
            if (!cal_readers.empty() &&
                (reader->meta().ple_sha256 != cal_readers[0]->meta().ple_sha256 ||
                 reader->meta().ple_file_size != cal_readers[0]->meta().ple_file_size)) {
                fprintf(stderr, "ERROR: calibration shard '%s' PLE fingerprint disagrees with '%s'\n",
                        cal_paths[si].c_str(), cal_paths[0].c_str());
                gguf_free(gf_in); ggml_free(ggml_in);
                return 2;
            }
            std::unordered_set<uint32_t> shard_gids;
            for (const auto & te : reader->meta().hess_toc) {
                shard_gids.insert(te.group_id);
            }
            for (const auto & r : reader->meta().topology.tensors) {
                auto it = cal_topo.find(r.name);
                if (it == cal_topo.end() ||
                    (it->second.hess_group_id == UINT32_MAX && r.hess_group_id != UINT32_MAX)) {
                    cal_topo[r.name] = r;
                }
                const uint32_t gid = reader->find_group_for_tensor(r.name);
                if (gid != UINT32_MAX && shard_gids.count(gid)) {
                    auto oit = tensor_cal_owner.find(r.name);
                    if (oit != tensor_cal_owner.end() && oit->second.first != (uint32_t) si) {
                        fprintf(stderr, "ERROR: duplicate Hessian group for tensor '%s' across --cal shards '%s' and '%s'\n",
                                r.name.c_str(), cal_paths[oit->second.first].c_str(), cal_paths[si].c_str());
                        gguf_free(gf_in); ggml_free(ggml_in);
                        return 2;
                    }
                    tensor_cal_owner[r.name] = { (uint32_t) si, gid };
                }
            }
            cal_readers.push_back(std::move(reader));
        }
        have_cal = true;
        printf("[llama-s4g64-quantize] Loaded %zu .ampcal shard(s): %zu tensors with Hessian groups\n",
               cal_readers.size(), tensor_cal_owner.size());
    }
    if (fold_opt && cal_readers.size() > 1u) {
        fprintf(stderr, "ERROR: --fold requires a single .ampcal file (pass --no-fold with multi-shard --cal)\n");
        gguf_free(gf_in); ggml_free(ggml_in);
        return 2;
    }

    const ggml_type trunk_type = use_nvfp4 ? GGML_TYPE_NVFP4 : GGML_TYPE_S4G64;
    std::unordered_map<std::string, ggml_type> target_types;
    std::unordered_set<std::string> q4u_targets;
    std::vector<std::string> in_names((size_t) n_in);
    std::unordered_map<ggml_type, uint32_t> type_counts;

    for (int64_t tid = 0; tid < n_in; ++tid) {
        const char * cname = gguf_get_tensor_name(gf_in, tid);
        const ggml_tensor * t = ggml_get_tensor(ggml_in, cname);
        in_names[(size_t) tid] = cname;

        const uint32_t role = cal_topo.count(cname)
            ? cal_topo[cname].role_flags
            : amp::amp_classify_tensor_role(cname, t->ne[0], t->ne[1], t->ne[2]);

        const int32_t layer_idx = amp::amp_parse_layer_idx(cname);
        const bool is_mtp_layer = (n_main_layers > 0 && layer_idx >= n_main_layers);

        ggml_type dt = t->type;
        s4q_mix::MixFmt rule_fmt = s4q_mix::MixFmt::INVALID;
        if (have_mix_recipe && mix_recipe.match(cname, rule_fmt)) {
            if (!s4q_mix::validate_shape(rule_fmt, t->ne[0], std::max<int64_t>(1, t->ne[1]), std::max<int64_t>(1, t->ne[2]))) {
                std::string verr;
                s4q_mix::validate_shape(rule_fmt, t->ne[0], std::max<int64_t>(1, t->ne[1]), std::max<int64_t>(1, t->ne[2]), &verr);
                fprintf(stderr, "ERROR: mix recipe rule for '%s': %s\n", cname, verr.c_str());
                gguf_free(gf_in); ggml_free(ggml_in);
                return 2;
            }
            dt = s4q_mix::fmt_to_ggml_type(rule_fmt, t->type);
            if (rule_fmt == s4q_mix::MixFmt::Q4U_G256) q4u_targets.insert(cname);
        } else if (t->ne[3] != 1 || t->ne[1] <= 1) {
            dt = t->type;
        } else if (role & amp::AMP_ROLE_EMBED) {
            dt = parse_aux_fmt(embd_fmt, t->type);
        } else if (role & amp::AMP_ROLE_OUTPUT) {
            dt = parse_aux_fmt(out_fmt, t->type);
        } else if (is_mtp_layer || is_sensitive_excluded_name(cname) ||
                   (role & (amp::AMP_ROLE_STRUCTURAL | amp::AMP_ROLE_MOE_ROUTER | amp::AMP_ROLE_MTP))) {
            dt = t->type;
        } else if (have_cal && !cal_topo.count(cname)) {
            // Unobserved MTP / unused weights stay untouched BF16
            dt = t->type;
        } else if (t->ne[0] > 0 && (t->ne[0] % 64) == 0 && t->ne[1] > 0 && (t->ne[1] % 16) == 0) {
            dt = trunk_type;
        } else {
            dt = GGML_TYPE_Q8_0;
        }
        if (dt == GGML_TYPE_COUNT) {
            fprintf(stderr, "ERROR: invalid aux format option\n");
            gguf_free(gf_in); ggml_free(ggml_in);
            return 2;
        }
        target_types[cname] = dt;
        type_counts[dt]++;
    }

    if (dry_run_budget) {
        bparams.alignment = gguf_get_alignment(gf_in);
        if (bparams.n_head_kv <= 0 && !arch.empty() && arch != "unknown") {
            auto read_i64_kv = [&](const std::string & key, int64_t & dst_v) {
                const int64_t kid = gguf_find_key(gf_in, key.c_str());
                if (kid < 0) return;
                const auto kt = gguf_get_kv_type(gf_in, kid);
                if (kt == GGUF_TYPE_UINT32) dst_v = (int64_t) gguf_get_val_u32(gf_in, kid);
                else if (kt == GGUF_TYPE_INT32) dst_v = (int64_t) gguf_get_val_i32(gf_in, kid);
                else if (kt == GGUF_TYPE_UINT64) dst_v = (int64_t) gguf_get_val_u64(gf_in, kid);
                else if (kt == GGUF_TYPE_INT64) dst_v = gguf_get_val_i64(gf_in, kid);
            };
            read_i64_kv(arch + ".attention.head_count_kv", bparams.n_head_kv);
            if (bparams.n_head_kv <= 0) {
                const int64_t hkid = gguf_find_key(gf_in, (arch + ".attention.head_count_kv").c_str());
                if (hkid >= 0 && gguf_get_kv_type(gf_in, hkid) == GGUF_TYPE_ARRAY && gguf_get_arr_n(gf_in, hkid) > 0) {
                    const auto at = gguf_get_arr_type(gf_in, hkid);
                    if (at == GGUF_TYPE_UINT32) bparams.n_head_kv = (int64_t) static_cast<const uint32_t *>(gguf_get_arr_data(gf_in, hkid))[0];
                    else if (at == GGUF_TYPE_INT32) bparams.n_head_kv = (int64_t) static_cast<const int32_t *>(gguf_get_arr_data(gf_in, hkid))[0];
                }
            }
            read_i64_kv(arch + ".attention.key_length", bparams.head_dim);
            read_i64_kv(arch + ".attention.sliding_window", bparams.swa_window);
            const int64_t n_blk = (n_main_layers > 0) ? n_main_layers : std::max<int64_t>(0, n_layers);
            if (bparams.full_layers == 0 && bparams.swa_layers == 0 && n_blk > 0) {
                if (bparams.swa_window <= 0) {
                    bparams.full_layers = n_blk;
                } else {
                    const int64_t pkid = gguf_find_key(gf_in, (arch + ".attention.sliding_window_pattern").c_str());
                    if (pkid >= 0 && gguf_get_kv_type(gf_in, pkid) == GGUF_TYPE_ARRAY) {
                        const size_t n_arr = gguf_get_arr_n(gf_in, pkid);
                        const auto at = gguf_get_arr_type(gf_in, pkid);
                        for (int64_t L = 0; L < n_blk && (size_t) L < n_arr; ++L) {
                            bool is_swa = false;
                            if (at == GGUF_TYPE_BOOL) is_swa = static_cast<const int8_t *>(gguf_get_arr_data(gf_in, pkid))[L] != 0;
                            else if (at == GGUF_TYPE_UINT32) is_swa = static_cast<const uint32_t *>(gguf_get_arr_data(gf_in, pkid))[L] != 0;
                            else if (at == GGUF_TYPE_INT32) is_swa = static_cast<const int32_t *>(gguf_get_arr_data(gf_in, pkid))[L] != 0;
                            if (is_swa) ++bparams.swa_layers;
                            else        ++bparams.full_layers;
                        }
                    } else {
                        int64_t pat = (arch == "muse-glimmer" || arch == "afmoe" || arch == "llama4" ||
                                       arch == "cohere2" || arch == "olmo2" || arch == "exaone4") ? 4 : 1;
                        read_i64_kv(arch + ".attention.sliding_window_pattern", pat);
                        if (pat <= 1) {
                            bparams.full_layers = n_blk;
                        } else {
                            for (int64_t L = 0; L < n_blk; ++L) {
                                if (((L + 1) % pat) == 0) ++bparams.full_layers;
                                else                       ++bparams.swa_layers;
                            }
                        }
                    }
                }
            }
        }
        std::vector<s4q_mix::TensorDesc> tds;
        tds.reserve((size_t) n_in);
        for (int64_t tid = 0; tid < n_in; ++tid) {
            const std::string & name = in_names[(size_t) tid];
            const ggml_tensor * t = ggml_get_tensor(ggml_in, name.c_str());
            const ggml_type dt = target_types.at(name);
            const uint32_t role = amp::amp_classify_tensor_role(name, t->ne[0], t->ne[1], t->ne[2]);
            s4q_mix::TensorDesc td;
            td.name = name;
            td.K = t->ne[0];
            td.M = std::max<int64_t>(1, t->ne[1]);
            td.E = std::max<int64_t>(1, t->ne[2]);
            td.src_fmt = s4q_mix::ggml_type_to_fmt(t->type);
            td.dst_fmt = s4q_mix::ggml_type_to_fmt(dt);
            td.raw_bytes = amp::amp_exact_tensor_nbytes(dt, td.K, td.M, td.E);
            td.is_trunk = (t->ne[1] > 1) && !(role & (amp::AMP_ROLE_EMBED | amp::AMP_ROLE_OUTPUT)) &&
                          name != "token_embd.weight" && name != "output.weight";
            tds.push_back(std::move(td));
        }
        const auto sum = s4q_mix::compute_budget_summary(tds, bparams);
        s4q_mix::print_budget_report(sum, bparams, "model=" + model_path + " arch=" + arch + (have_mix_recipe ? " recipe=" + mix_recipe_path : ""));
        gguf_free(gf_in);
        ggml_free(ggml_in);
        return 0;
    }

    printf("[llama-s4g64-quantize] mode=%s arch=%s tensors=%lld sym=%s gptq=%d intra=%d damp=%.4f damp_floor=%.4f fold=%d recipe=%s\n",
           mode_str.c_str(), arch.c_str(), (long long) n_in,
           allow_neg8 ? "[-8,7]" : "[-7,7]", use_gptq ? 1 : 0, intra_gptq ? 1 : 0,
           damp, damp_floor, (fold_opt && have_cal) ? 1 : 0,
           have_mix_recipe ? mix_recipe_path.c_str() : "none");
    printf("[llama-s4g64-quantize] Tensor type plan:");
    for (const auto & kv : type_counts) {
        printf(" %s=%u", ggml_type_name(kv.first), kv.second);
    }
    printf("\n");
    fflush(stdout);

    amp::AmpFoldPlan fold_plan;
    if (fold_opt && have_cal) {
        amp::AmpFoldOptions fopts;
        std::string ferr;
        if (!amp::amp_compute_fold_plan(model_path, gf_in, ggml_in, cal_readers[0].get(),
                                        cal_readers[0]->meta().topology, target_types, fopts, fold_plan, &ferr)) {
            fprintf(stderr, "ERROR: folding failed: %s\n", ferr.c_str());
            gguf_free(gf_in); ggml_free(ggml_in);
            return 2;
        }
        printf("[llama-s4g64-quantize] Folded in-memory: %u PIS norms, %u SwiGLU pairs, %u head-norms (max inv err=%.2e)\n",
               fold_plan.n_pis_folded, fold_plan.n_swiglu_folded, fold_plan.n_head_norm_folded, fold_plan.max_invariance_err);
    }

    // Prepare output GGUF metadata (plus F32 scalar .scale tensors when use_nvfp4)
    struct gguf_context * gf_out = gguf_init_empty();
    gguf_set_kv(gf_out, gf_in);
    const size_t align_out = gguf_get_alignment(gf_out);
    if (gguf_find_key(gf_out, "general.alignment") >= 0) {
        gguf_set_val_u32(gf_out, "general.alignment", (uint32_t) align_out);
    }
    gguf_set_val_u32(gf_out, "general.quantization_version", GGML_QNT_VERSION);
    gguf_remove_key(gf_out, "split.no");
    gguf_remove_key(gf_out, "split.count");
    gguf_remove_key(gf_out, "split.tensors.count");
    gguf_set_val_u32(gf_out, "general.file_type",
                     use_nvfp4 ? (uint32_t) LLAMA_FTYPE_MOSTLY_NVFP4 : (uint32_t) LLAMA_FTYPE_MOSTLY_S4G64);

    // Scratch context to hold metadata descriptors for any added NVFP4 .scale tensors
    struct ScaleEntry {
        std::string weight_name;
        std::string scale_name;
        int64_t     E = 1;
    };
    std::vector<ScaleEntry> scale_entries;
    struct ggml_init_params sp = { /*mem_size=*/1024u * 1024u, /*mem_buffer=*/nullptr, /*no_alloc=*/true };
    struct ggml_context * ggml_scale_ctx = ggml_init(sp);

    const int64_t out_base_scale = (int64_t) n_in;
    // Pass 1: add all original/quantized tensors first so GGUF offsets match writing order!
    for (int64_t tid = 0; tid < n_in; ++tid) {
        const std::string & name = in_names[(size_t) tid];
        const ggml_tensor * t = ggml_get_tensor(ggml_in, name.c_str());
        const ggml_type dt = target_types.at(name);
        gguf_add_tensor(gf_out, t);
        if (dt != t->type) gguf_set_tensor_type(gf_out, name.c_str(), dt);
    }
    // Pass 2: append NVFP4 F32 scalar .scale tensors in exact declaration order
    for (int64_t tid = 0; tid < n_in; ++tid) {
        const std::string & name = in_names[(size_t) tid];
        const ggml_tensor * t = ggml_get_tensor(ggml_in, name.c_str());
        const ggml_type dt = target_types.at(name);
        if (dt == GGML_TYPE_NVFP4) {
            const std::string sname = make_scale_tensor_name(name);
            const int64_t E = std::max<int64_t>(1, t->ne[2]);
            struct ggml_tensor * st = ggml_new_tensor_1d(ggml_scale_ctx, GGML_TYPE_F32, E);
            ggml_set_name(st, sname.c_str());
            gguf_add_tensor(gf_out, st);
            scale_entries.push_back({ name, sname, E });
        }
    }
    (void) out_base_scale;

    const size_t meta_size = gguf_get_meta_size(gf_out);
    const fs::path tmp_out_p = amp::make_unique_tmp_path(fs::path(out_path));
    const size_t data_off_in = gguf_get_data_offset(gf_in);

    std::ifstream fin(fs::path(model_path), std::ios::binary);
    std::ofstream fout(tmp_out_p, std::ios::binary | std::ios::trunc);
    if (!fin || !fout || !write_padding_zeros(fout, meta_size)) {
        fprintf(stderr, "ERROR: cannot write output '%s'\n", tmp_out_p.string().c_str());
        gguf_free(gf_out); ggml_free(ggml_scale_ctx); gguf_free(gf_in); ggml_free(ggml_in);
        return 3;
    }

    auto fail_write = [&](const std::string & msg) -> int {
        fprintf(stderr, "ERROR: %s\n", msg.c_str());
        fout.close();
        std::error_code ec;
        fs::remove(tmp_out_p, ec);
        gguf_free(gf_out); ggml_free(ggml_scale_ctx); gguf_free(gf_in); ggml_free(ggml_in);
        return 3;
    };

    size_t out_cursor = 0;
    std::unordered_map<std::string, std::vector<float>> scale_payloads;
    std::vector<uint8_t> raw_in, enc_all;
    std::vector<float> W_slice;

    uint32_t cached_shard = UINT32_MAX;
    uint32_t cached_gid   = UINT32_MAX;
    amp::AmpHessGroupData cached_hess;

    // Cache up to 4 factored Hessian plans so interleaved siblings (e.g. q/k/v split by attn_output) reuse Cholesky!
    struct PlanCacheEntry {
        uint32_t shard_idx = UINT32_MAX;
        uint32_t gid = UINT32_MAX;
        int64_t  exp = -1;
        bool     is_nvfp4 = false;
        int64_t  K = 0;
        std::vector<float> pcol;
        s4g64_hess_plan plan;
    };
    std::vector<PlanCacheEntry> plan_cache;

    struct AiPlanCacheEntry {
        uint32_t  shard_idx = UINT32_MAX;
        uint32_t  gid = UINT32_MAX;
        int64_t   exp = -1;
        ggml_type dt  = GGML_TYPE_COUNT;
        int       rb  = 256;
        int64_t   K   = 0;
        std::vector<float> pcol;
        ai4_v3_hess_plan plan;
    };
    std::vector<AiPlanCacheEntry> ai_plan_cache;

    double min_cos_all = 1.0;
    double sum_cos = 0.0;
    int64_t n_trunk = 0;
    int64_t tot_subnormals = 0;
    int64_t tot_nans = 0;
    int64_t tot_neg8 = 0;
    std::vector<std::pair<double, std::string>> h_ratios;

    for (int64_t tid = 0; tid < n_in; ++tid) {
        const std::string & name = in_names[(size_t) tid];
        const ggml_tensor * t = ggml_get_tensor(ggml_in, name.c_str());
        const ggml_type dt = target_types.at(name);
        const int64_t K = t->ne[0];
        const int64_t M = std::max<int64_t>(1, t->ne[1]);
        const int64_t E = std::max<int64_t>(1, t->ne[2]);
        const size_t raw_bytes = ggml_nbytes(t);
        const uint64_t in_off = (uint64_t) data_off_in + (uint64_t) gguf_get_tensor_offset(gf_in, tid);

        const bool has_norm_ov = (fold_plan.norm_overrides_f32.count(name) > 0);
        const bool has_col_div = (fold_plan.col_div_by_tensor.count(name) > 0);
        const bool has_row_mul = (fold_plan.row_mul_by_tensor.count(name) > 0);
        if (!only_tensor.empty() && name.find(only_tensor) == std::string::npos) {
            continue;
        }

        if (dt == t->type && !has_norm_ov && !has_col_div && !has_row_mul) {
            if (!only_tensor.empty()) continue;
            raw_in.resize(raw_bytes);
            fin.seekg((std::streamoff) in_off, std::ios::beg);
            fin.read(reinterpret_cast<char *>(raw_in.data()), (std::streamsize) raw_bytes);
            if (!fin || (size_t) fin.gcount() != raw_bytes) return fail_write("short read on " + name);
            const int64_t out_tid = gguf_find_tensor(gf_out, name.c_str());
            if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) return fail_write("offset mismatch on " + name);
            const size_t pad = GGML_PAD(raw_bytes, align_out) - raw_bytes;
            fout.write(reinterpret_cast<const char *>(raw_in.data()), (std::streamsize) raw_bytes);
            if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on " + name);
            out_cursor += raw_bytes + pad;
            continue;
        }

        if (has_norm_ov) {
            const auto & nf = fold_plan.norm_overrides_f32.at(name);
            std::vector<uint8_t> nb;
            if (!encode_std_raw_type(nf.data(), 1, K, dt, nullptr, nb)) return fail_write("norm encode failed on " + name);
            const int64_t out_tid = gguf_find_tensor(gf_out, name.c_str());
            if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) return fail_write("offset mismatch on norm " + name);
            const size_t pad = GGML_PAD(nb.size(), align_out) - nb.size();
            fout.write(reinterpret_cast<const char *>(nb.data()), (std::streamsize) nb.size());
            if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on norm " + name);
            out_cursor += nb.size() + pad;
            continue;
        }

        raw_in.resize(raw_bytes);
        fin.seekg((std::streamoff) in_off, std::ios::beg);
        fin.read(reinterpret_cast<char *>(raw_in.data()), (std::streamsize) raw_bytes);
        if (!fin || (size_t) fin.gcount() != raw_bytes) return fail_write("short read on " + name);

        uint32_t shard_idx = UINT32_MAX;
        uint32_t gid = UINT32_MAX;
        if (have_cal) {
            const auto oit = tensor_cal_owner.find(name);
            if (oit != tensor_cal_owner.end()) {
                shard_idx = oit->second.first;
                gid       = oit->second.second;
            }
        }
        bool has_group_h = false;
        if (shard_idx != UINT32_MAX && gid != UINT32_MAX) {
            if (shard_idx != cached_shard || gid != cached_gid) {
                std::string herr;
                if (!cal_readers[shard_idx]->load_hess_group(gid, cached_hess, &herr)) {
                    return fail_write("failed loading Hessian group for " + name + " from '" +
                                      cal_paths[shard_idx] + "': " + herr);
                }
                cached_shard = shard_idx;
                cached_gid   = gid;
            }
            has_group_h = (cached_hess.K == K);
        }

        const bool is_q4u_target = (q4u_targets.count(name) > 0);
        const bool is_s4_target = (dt == GGML_TYPE_S4G64 || dt == GGML_TYPE_NVFP4);
        const bool is_ai_target = ai4_v3_is_v3_type(dt);
        const bool is_trunk_target = is_s4_target || is_ai_target || is_q4u_target;
        if (use_gptq && (is_s4_target || is_ai_target) && have_cal && !has_group_h && !allow_unwt) {
            return fail_write("missing Hessian in .ampcal for '" + name + "'");
        }

        const size_t slice_in_bytes  = (size_t) M * ggml_row_size(t->type, K);
        const size_t out_total_bytes = amp::amp_exact_tensor_nbytes(dt, K, M, E);
        if (out_total_bytes == 0 || (out_total_bytes % (size_t) E) != 0) {
            return fail_write("incompatible output byte size for '" + name + "' -> " + ggml_type_name(dt));
        }
        const size_t slice_out_bytes = out_total_bytes / (size_t) E;
        enc_all.resize(out_total_bytes);

        if (dt == GGML_TYPE_NVFP4) scale_payloads[name].resize((size_t) E, 1.0f);

        for (int64_t e = 0; e < E; ++e) {
            if (!convert_raw_slice_to_f32(t->type, raw_in.data() + (size_t) e * slice_in_bytes, M, K, W_slice)) {
                return fail_write("dequant failed on " + name);
            }
            std::vector<float> cur_pcol;
            if (has_col_div) {
                const auto & pv = fold_plan.col_div_by_tensor.at(name);
                const size_t off = (E > 1 && e >= 0 && pv.size() >= (size_t) (e + 1) * (size_t) K) ? (size_t) e * (size_t) K : 0u;
                if (off + (size_t) K <= pv.size()) cur_pcol.assign(pv.data() + off, pv.data() + off + K);
            }
            const s4g64_hess_plan * cached_plan_ptr = nullptr;
            const ai4_v3_hess_plan * cached_ai_plan_ptr = nullptr;
            const bool dt_is_nvfp4 = (dt == GGML_TYPE_NVFP4);
            const bool dt_unrot_hess = (dt == GGML_TYPE_NVFP4 || is_q4u_target);
            const int ai_rb = is_ai_target ? ai4_v3_rot_size(dt, K) : 0;
            if ((is_s4_target || is_q4u_target) && use_gptq && has_group_h) {
                for (size_t ci = 0; ci < plan_cache.size(); ++ci) {
                    const auto & ce = plan_cache[ci];
                    if (ce.shard_idx == shard_idx && ce.gid == gid && ce.exp == (E > 1 ? e : -1) &&
                        ce.is_nvfp4 == dt_unrot_hess && ce.K == K && ce.pcol == cur_pcol) {
                        cached_plan_ptr = &ce.plan;
                        break;
                    }
                }
            } else if (is_ai_target && use_gptq && has_group_h) {
                for (size_t ci = 0; ci < ai_plan_cache.size(); ++ci) {
                    const auto & ce = ai_plan_cache[ci];
                    if (ce.shard_idx == shard_idx && ce.gid == gid && ce.exp == (E > 1 ? e : -1) &&
                        ce.dt == dt && ce.rb == ai_rb && ce.K == K && ce.pcol == cur_pcol) {
                        cached_ai_plan_ptr = &ce.plan;
                        break;
                    }
                }
            }
            const bool plan_cache_hit = (cached_plan_ptr != nullptr) || (cached_ai_plan_ptr != nullptr);

            std::vector<double> H_full, h_diag;
            if (has_group_h && (!plan_cache_hit && (use_gptq || has_col_div || dt == GGML_TYPE_Q6_K))) {
                if (!amp::AmpCalReader::reconstruct_slice_hess(cached_hess, (E > 1 ? e : -1), H_full, h_diag)) {
                    H_full.clear();
                    h_diag.clear();
                    if (use_gptq && is_trunk_target && !allow_unwt) {
                        return fail_write("non-finite Hessian on '" + name + "' slice " + std::to_string(e));
                    }
                }
            }

            if (has_col_div || has_row_mul) {
                amp::amp_apply_fold_to_slice(
                    fold_plan, name, (E > 1 ? e : -1), M, K,
                    W_slice.data(),
                    H_full.empty() ? nullptr : H_full.data(),
                    h_diag.empty() ? nullptr : h_diag.data());
            }

            uint8_t * dst_slice = enc_all.data() + (size_t) e * slice_out_bytes;

            if (!is_trunk_target) {
                std::vector<float> imat_f32;
                if (!h_diag.empty() && dt == GGML_TYPE_Q6_K) {
                    imat_f32.resize((size_t) K);
                    for (int64_t c = 0; c < K; ++c) imat_f32[(size_t) c] = (float) std::max(0.0, h_diag[(size_t) c]);
                }
                std::vector<uint8_t> tmp_std;
                if (!encode_std_raw_type(W_slice.data(), M, K, dt, imat_f32.empty() ? nullptr : imat_f32.data(), tmp_std) ||
                    tmp_std.size() != slice_out_bytes) {
                    return fail_write("aux encode failed on " + name);
                }
                std::memcpy(dst_slice, tmp_std.data(), slice_out_bytes);
                continue;
            }

            if (is_ai_target) {
                const ai4_v3_hess_plan * ai_plan_ptr = cached_ai_plan_ptr;
                if (use_gptq && !plan_cache_hit && (!H_full.empty() || !h_diag.empty())) {
                    ai4_v3_hess_plan new_ai_plan;
                    bool ok_p = false;
                    if (!H_full.empty()) {
#ifdef GGML_USE_CUDA
                        if (!cpu_only) {
                            ok_p = ai4_v3_build_hess_plan_gpu_fp64(H_full.data(), K, ai_rb, dt, eff_damp, nullptr, new_ai_plan);
                        } else
#endif
                        {
                            ok_p = ai4_v3_build_hess_plan_fp64(H_full.data(), K, ai_rb, dt, eff_damp, nullptr, new_ai_plan);
                        }
                    } else if (!h_diag.empty()) {
                        ok_p = ai4_v3_build_hess_plan_diag_fp64(h_diag.data(), K, ai_rb, dt, eff_damp, nullptr, new_ai_plan);
                    }
                    if (!ok_p) {
                        return fail_write("ai4_v3 Hessian factorization failed on '" + name + "' -> " + ggml_type_name(dt));
                    }
                    if (ai_plan_cache.size() >= 4u) ai_plan_cache.erase(ai_plan_cache.begin());
                    ai_plan_cache.push_back({ shard_idx, gid, (E > 1 ? e : -1), dt, ai_rb, K, std::move(cur_pcol), std::move(new_ai_plan) });
                    ai_plan_ptr = &ai_plan_cache.back().plan;
                }

                const double min_cos_req = (ai4_v3_is_aitk_type(dt) && ai4_v3_aitk_k(dt) <= 2) ? 0.80 :
                                           (dt == GGML_TYPE_AIF25_V3 || dt == GGML_TYPE_AIF25_V3_128) ? 0.85 : 0.90;
                ai4_v3_encode_opts aopts;
                aopts.use_ldlq      = use_gptq && (ai_plan_ptr != nullptr);
                aopts.ldlq_damp     = eff_damp;
                aopts.auto_damp     = true;
                aopts.refine_passes = ai4_refine_passes;
                aopts.mm_iters      = ai4_mm_iters;
                aopts.use_psp       = ai4_use_psp;
                aopts.verify_cpu    = false;
                aopts.min_cos       = min_cos_req;

                const auto t_ai0 = std::chrono::steady_clock::now();
                bool enc_ok = false;
#ifdef GGML_USE_CUDA
                if (!cpu_only) {
                    float gpu_ms = 0.0f;
                    enc_ok = (ai4_v3_cuda_encode_tensor_ex(dt, W_slice.data(), M, K, ai_plan_ptr, nullptr, aopts,
                                                           dst_slice, slice_out_bytes, &gpu_ms) == 0);
                } else
#endif
                {
                    enc_ok = ai4_v3_cpu_encode_tensor_ex(dt, W_slice.data(), M, K, ai_plan_ptr, nullptr, aopts,
                                                         dst_slice, slice_out_bytes);
                }
                const double ai_elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ai0).count();
                if (!enc_ok) {
                    return fail_write("ai4_v3 encode failed on '" + name + "' -> " + ggml_type_name(dt));
                }
                const ai4_v3_verify_stats vst = ai4_v3_verify_dequant_cpu(
                    dt, W_slice.data(), dst_slice, slice_out_bytes, M, K, min_cos_req, /*check_all_slabs=*/false);
                if (!vst.ok || vst.nan_count > 0) {
                    return fail_write("ai4_v3 verify failed on '" + name + "' (cos=" + std::to_string(vst.min_cos) +
                                      ", nans=" + std::to_string(vst.nan_count) + ")");
                }
                min_cos_all = std::min(min_cos_all, vst.min_cos);
                sum_cos += vst.min_cos;
                ++n_trunk;
                tot_nans += vst.nan_count;
                if (e == 0 && ai_plan_ptr) {
                    h_ratios.push_back({ ai_plan_ptr->h_diag_max_over_med, name });
                }
                if (!only_tensor.empty()) {
                    uint64_t h = 14695981039346656037ULL;
                    for (size_t bi = 0; bi < slice_out_bytes; ++bi) { h ^= dst_slice[bi]; h *= 1099511628211ULL; }
                    printf("ONLY_TENSOR_DONE name=%s dt=%s K=%lld M=%lld bytes=%zu elapsed_s=%.3f refine=%d mm=%d psp=%d cos=%.6f rmse=%.6f damp=%.4f fnv64=%016llx\n",
                           name.c_str(), ggml_type_name(dt), (long long) K, (long long) M, slice_out_bytes,
                           ai_elapsed_s, ai4_refine_passes, ai4_mm_iters, ai4_use_psp ? 1 : 0,
                           vst.min_cos, vst.rel_rmse, ai_plan_ptr ? ai_plan_ptr->damp_used : 0.0,
                           (unsigned long long) h);
                    fflush(stdout);
                } else if (verbose || (n_trunk <= 8 || (n_trunk % 64) == 0)) {
                    printf("  [%3lld/%3lld] %-36s [%5lld x %5lld] -> %-6s | cos=%.4f rmse=%.4f damp=%.3f\n",
                           (long long) (tid + 1), (long long) n_in, name.c_str(), (long long) K, (long long) M,
                           ggml_type_name(dt), vst.min_cos, vst.rel_rmse, ai_plan_ptr ? ai_plan_ptr->damp_used : 0.0);
                    fflush(stdout);
                }
                continue;
            }

            const s4g64_hess_plan * plan_ptr = cached_plan_ptr;
            if (use_gptq && !plan_cache_hit && !H_full.empty()) {
                s4g64_hess_plan new_plan;
                if (!s4g64_build_hess_plan(H_full.data(), K, dt_unrot_hess, eff_damp, cpu_only, new_plan)) {
                    return fail_write("Cholesky/Hessian factorization failed on '" + name + "'");
                }
                if (plan_cache.size() >= 4u) plan_cache.erase(plan_cache.begin());
                plan_cache.push_back({ shard_idx, gid, (E > 1 ? e : -1), dt_unrot_hess, K, std::move(cur_pcol), std::move(new_plan) });
                plan_ptr = &plan_cache.back().plan;
            }

            if (is_q4u_target) {
                s4g64_quant_stats qst;
                if (!q4u_g256_encode_matrix(
                        W_slice.data(), M, K, plan_ptr, H_full.empty() ? nullptr : H_full.data(),
                        use_gptq && (plan_ptr != nullptr), intra_gptq,
                        dst_slice, slice_out_bytes, &qst) || !qst.ok) {
                    return fail_write("q4u_g256 quantize failed on '" + name + "' (cos=" + std::to_string(qst.cos_sim) +
                                      ", nans=" + std::to_string(qst.nan_count) + ")");
                }
                min_cos_all = std::min(min_cos_all, qst.cos_sim);
                sum_cos += qst.cos_sim;
                ++n_trunk;
                tot_nans += qst.nan_count;
                if (e == 0 && plan_ptr) {
                    h_ratios.push_back({ qst.h_diag_max_over_med, name });
                }
                if (verbose || (n_trunk <= 8 || (n_trunk % 64) == 0)) {
                    printf("  [%3lld/%3lld] %-36s [%5lld x %5lld] -> q4u256 | cos=%.4f rmse=%.4f damp=%.3f%s\n",
                           (long long) (tid + 1), (long long) n_in, name.c_str(), (long long) K, (long long) M,
                           qst.cos_sim, qst.rel_w_rmse, qst.damp_used, (plan_ptr ? "" : " (rtn)"));
                    fflush(stdout);
                }
                continue;
            }

            s4g64_quant_opts qopts;
            qopts.allow_neg8  = allow_neg8;
            qopts.enable_gptq = use_gptq && (plan_ptr != nullptr);
            qopts.intra_gptq  = intra_gptq;
            qopts.use_nvfp4   = dt_is_nvfp4;
            qopts.cpu_only    = cpu_only;
            qopts.damp        = eff_damp;

            s4g64_quant_stats qst;
            if (!s4g64_encode_matrix(W_slice.data(), M, K, plan_ptr, H_full.empty() ? nullptr : H_full.data(),
                                     qopts, dst_slice, slice_out_bytes, &qst) || !qst.ok) {
                return fail_write("quantize failed on '" + name + "' (cos=" + std::to_string(qst.cos_sim) +
                                  ", nans=" + std::to_string(qst.nan_count) + ")");
            }

            if (dt == GGML_TYPE_NVFP4) {
                scale_payloads[name][(size_t) e] = qst.tensor_scale;
            }
            min_cos_all = std::min(min_cos_all, qst.cos_sim);
            sum_cos += qst.cos_sim;
            ++n_trunk;
            tot_subnormals += qst.n_subnormals;
            tot_nans += qst.nan_count;
            tot_neg8 += qst.n_neg8_used;
            if (e == 0 && plan_ptr) {
                h_ratios.push_back({ qst.h_diag_max_over_med, name });
            }
            if (verbose || (n_trunk <= 8 || (n_trunk % 64) == 0)) {
                printf("  [%3lld/%3lld] %-36s [%5lld x %5lld] -> %-6s | cos=%.4f rmse=%.4f wr=%.4f ts=%.3e sub=%lld damp=%.3f\n",
                       (long long) (tid + 1), (long long) n_in, name.c_str(), (long long) K, (long long) M,
                       ggml_type_name(dt), qst.cos_sim, qst.rel_w_rmse, qst.weighted_rel_err,
                       qst.tensor_scale, (long long) qst.n_subnormals, qst.damp_used);
                fflush(stdout);
            }
        }

        if (!only_tensor.empty()) continue;
        const int64_t out_tid = gguf_find_tensor(gf_out, name.c_str());
        if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) return fail_write("offset mismatch on " + name);
        const size_t pad = GGML_PAD(enc_all.size(), align_out) - enc_all.size();
        fout.write(reinterpret_cast<const char *>(enc_all.data()), (std::streamsize) enc_all.size());
        if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on " + name);
        out_cursor += enc_all.size() + pad;
    }

    if (!only_tensor.empty()) {
        fout.close();
        std::error_code ec;
        fs::remove(tmp_out_p, ec);
        gguf_free(gf_out);
        ggml_free(ggml_scale_ctx);
        gguf_free(gf_in);
        ggml_free(ggml_in);
        s4g64_release_cuda_cache();
#ifdef GGML_USE_CUDA
        ai4_v3_cuda_release_thread_cache();
#endif
        printf("[llama-s4g64-quantize] ONLY_TENSOR smoke complete: matched=%lld\n", (long long) n_trunk);
        return n_trunk > 0 ? 0 : 2;
    }

    // Write appended NVFP4 .scale tensors in exact GGUF declaration order
    for (const auto & se : scale_entries) {
        const auto & spv = scale_payloads.at(se.weight_name);
        const size_t sbytes = spv.size() * sizeof(float);
        const int64_t out_tid = gguf_find_tensor(gf_out, se.scale_name.c_str());
        if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
            return fail_write("offset mismatch on scale tensor " + se.scale_name);
        }
        const size_t pad = GGML_PAD(sbytes, align_out) - sbytes;
        fout.write(reinterpret_cast<const char *>(spv.data()), (std::streamsize) sbytes);
        if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on scale " + se.scale_name);
        out_cursor += sbytes + pad;
    }

    std::vector<uint8_t> meta_buf(meta_size);
    gguf_get_meta_data(gf_out, meta_buf.data());
    fout.seekp(0, std::ios::beg);
    fout.write(reinterpret_cast<const char *>(meta_buf.data()), (std::streamsize) meta_size);
    fout.flush();
    const bool write_ok = fout.good();
    fout.close();

    gguf_free(gf_out);
    ggml_free(ggml_scale_ctx);
    gguf_free(gf_in);
    ggml_free(ggml_in);

    if (!write_ok) {
        std::error_code ec;
        fs::remove(tmp_out_p, ec);
        fprintf(stderr, "ERROR: failed flushing output GGUF\n");
        return 3;
    }
    std::string rerr;
    if (!amp::atomic_replace_file(tmp_out_p, out_path, &rerr)) {
        fprintf(stderr, "ERROR: failed renaming '%s' -> '%s': %s\n", tmp_out_p.string().c_str(), out_path.c_str(), rerr.c_str());
        return 4;
    }

    std::sort(h_ratios.rbegin(), h_ratios.rend());
    if (!h_ratios.empty()) {
        printf("[llama-s4g64-quantize] Top pre-rotation Hessian max/median ratios (outlier monitor):\n");
        for (size_t i = 0; i < std::min<size_t>(5, h_ratios.size()); ++i) {
            printf("  %zu. %-38s max/med = %.1f\n", i + 1, h_ratios[i].second.c_str(), h_ratios[i].first);
        }
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    s4g64_release_cuda_cache();
#ifdef GGML_USE_CUDA
    ai4_v3_cuda_release_thread_cache();
#endif
    printf("[llama-s4g64-quantize] DONE in %.1f s | trunk=%lld min_cos=%.4f mean_cos=%.4f subnormals=%lld nans=%lld neg8=%lld -> %s (%.2f GiB)\n",
           elapsed, (long long) n_trunk, min_cos_all, n_trunk > 0 ? sum_cos / (double) n_trunk : 1.0,
           (long long) tot_subnormals, (long long) tot_nans, (long long) tot_neg8,
           out_path.c_str(), (double) (meta_size + out_cursor) / (1024.0 * 1024.0 * 1024.0));
    return 0;
}
