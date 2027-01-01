// Standalone CPU + CUDA verification harness for Vernier Encoder:
//   1. Encoder revision & fail-closed sink API + error returns (CPU & CUDA)
//   2. Toy-trellis brute-force parity for forward beam + backward exact tail closure (CPU)
//   3. Stage C 256-row real-weight seam check: exact S=32768 vs legacy 3-step steer vs exact tail closure
//   4. Coop G = 1, 4, 8 byte-identical check on v2 exact (AIT25V2/AIT3V2/AIT35V2) and AIT2V
//   5. AIT35V sigma = 0.001 / 0.003 / 0.02 scale-invariant vs legacy FP16*u2 check
//   6. AIT2V shifted beam + intra-block reverse-Cholesky LDLQ check (full-U and diag-H)

#include "aitvl_encode.h"
#include "ai4_v3_encode.h"
#include "../../ggml/src/ggml-ai4.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#ifdef GGML_USE_CUDA
#include <cuda_runtime.h>
#endif

static void set_env_val(const char * k, const char * v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else   unsetenv(k);
#endif
}

static void rot256_cpu(const float * src, float * dst) {
    const float nrm = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) dst[i] = src[i] * (ai4_sign_neg(i) ? -nrm : nrm);
    ai4_fwht256(dst);
}

// =================================================================================================
// 1. CPU Toy-Trellis Exact Tail Closure Brute-Force Parity
// =================================================================================================
struct ToyTrellis {
    int o_bits;
    int k_bits;
    int S;
    int n_hi;
    int n_base;
    int steps;
    int n_close;
    int anchor;
    // costs[step][full_word] where full_word = (st << k_bits) | b
    std::vector<std::vector<float>> costs;

    float step_cost(int t, int st, int b) const {
        return costs[(size_t) t][(size_t) ((st << k_bits) | b)];
    }
    int next_state(int st, int b) const {
        return ((st & (n_base - 1)) << k_bits) | b;
    }
};

static ToyTrellis make_toy_trellis(int o_bits, int k_bits, int steps, int n_close, int anchor, uint32_t seed) {
    ToyTrellis tr;
    tr.o_bits  = o_bits;
    tr.k_bits  = k_bits;
    tr.S       = 1 << o_bits;
    tr.n_hi    = 1 << k_bits;
    tr.n_base  = tr.S >> k_bits;
    tr.steps   = steps;
    tr.n_close = n_close;
    tr.anchor  = anchor;
    tr.costs.resize((size_t) steps);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.05f, 3.0f);
    const int n_full = tr.S * tr.n_hi;
    for (int t = 0; t < steps; ++t) {
        tr.costs[(size_t) t].resize((size_t) n_full);
        for (int f = 0; f < n_full; ++f) tr.costs[(size_t) t][(size_t) f] = dist(rng);
    }
    return tr;
}

static bool test_toy_closure_case(const char * label, int o_bits, int k_bits, int steps, int n_close, int m_beam, uint32_t seed) {
    const int S = 1 << o_bits;
    const int anchor = (int) (seed % (uint32_t) S);
    const ToyTrellis tr = make_toy_trellis(o_bits, k_bits, steps, n_close, anchor, seed);
    const int t_split = steps - n_close;
    const float INF = std::numeric_limits<float>::infinity();

    // Forward beam from anchor to t_split with exact state deduplication (keeps top m_beam states).
    std::vector<int> cur_st = { anchor };
    std::vector<float> cur_co = { 0.0f };
    std::vector<std::vector<int>> bp_par((size_t) t_split);
    std::vector<std::vector<uint8_t>> bp_sym((size_t) t_split);
    std::vector<float> shift_sum((size_t) t_split + 1, 0.0f);

    for (int t = 0; t < t_split; ++t) {
        std::vector<float> best_c((size_t) S, INF);
        std::vector<int> best_p((size_t) S, -1);
        std::vector<uint8_t> best_b((size_t) S, 0);
        for (size_t pi = 0; pi < cur_st.size(); ++pi) {
            const int st = cur_st[pi];
            const float pc = cur_co[pi];
            for (int b = 0; b < tr.n_hi; ++b) {
                const int ns = tr.next_state(st, b);
                const float c = pc + tr.step_cost(t, st, b);
                if (c < best_c[(size_t) ns]) {
                    best_c[(size_t) ns] = c;
                    best_p[(size_t) ns] = (int) pi;
                    best_b[(size_t) ns] = (uint8_t) b;
                }
            }
        }
        std::vector<int> cands;
        for (int s = 0; s < S; ++s) {
            if (std::isfinite(best_c[(size_t) s])) cands.push_back(s);
        }
        std::sort(cands.begin(), cands.end(), [&](int a, int b) {
            if (best_c[(size_t) a] != best_c[(size_t) b]) return best_c[(size_t) a] < best_c[(size_t) b];
            return a < b;
        });
        if ((int) cands.size() > m_beam) cands.resize((size_t) m_beam);
        const float nmin = best_c[(size_t) cands[0]];
        shift_sum[(size_t) t + 1] = shift_sum[(size_t) t] + nmin;
        cur_st.resize(cands.size());
        cur_co.resize(cands.size());
        bp_par[(size_t) t].resize(cands.size());
        bp_sym[(size_t) t].resize(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            const int s = cands[i];
            cur_st[i] = s;
            cur_co[i] = best_c[(size_t) s] - nmin;
            bp_par[(size_t) t][i] = best_p[(size_t) s];
            bp_sym[(size_t) t][i] = best_b[(size_t) s];
        }
    }

    // Exact backward value-to-go DP over ALL S states for last n_close steps.
    std::vector<float> v_nxt((size_t) S, INF), v_cur((size_t) S, INF);
    std::vector<std::vector<uint8_t>> bp_tail((size_t) n_close, std::vector<uint8_t>((size_t) S, 0));
    v_nxt[(size_t) anchor] = 0.0f;
    for (int t = steps - 1; t >= t_split; --t) {
        const int ci = t - t_split;
        for (int s = 0; s < S; ++s) {
            float bc = INF;
            uint8_t bb = 0;
            for (int b = 0; b < tr.n_hi; ++b) {
                const float vn = v_nxt[(size_t) tr.next_state(s, b)];
                if (vn < INF) {
                    const float c = tr.step_cost(t, s, b) + vn;
                    if (c < bc) { bc = c; bb = (uint8_t) b; }
                }
            }
            v_cur[(size_t) s] = bc;
            bp_tail[(size_t) ci][(size_t) s] = bb;
        }
        v_nxt.swap(v_cur);
    }

    // Pick frontier state minimizing J_{t_split}(s) + V_{t_split}(s).
    int best_slot = 0;
    float best_tot = cur_co[0] + v_nxt[(size_t) cur_st[0]];
    for (size_t i = 1; i < cur_st.size(); ++i) {
        const float tot = cur_co[i] + v_nxt[(size_t) cur_st[i]];
        if (tot < best_tot) { best_tot = tot; best_slot = (int) i; }
    }
    const float dp_total_cost = best_tot + shift_sum[(size_t) t_split];

    std::vector<uint8_t> path((size_t) steps, 0);
    int cs = cur_st[(size_t) best_slot];
    for (int t = t_split; t < steps; ++t) {
        const uint8_t b = bp_tail[(size_t) (t - t_split)][(size_t) cs];
        path[(size_t) t] = b;
        cs = tr.next_state(cs, b);
    }
    if (cs != anchor) {
        fprintf(stderr, "[FAIL] toy %s: tail closure ended at state %d != anchor %d\n", label, cs, anchor);
        return false;
    }
    int slot = best_slot;
    for (int t = t_split - 1; t >= 0; --t) {
        path[(size_t) t] = bp_sym[(size_t) t][(size_t) slot];
        slot = bp_par[(size_t) t][(size_t) slot];
    }

    // Recompute exact path cost from anchor to anchor.
    float recomputed = 0.0f;
    int st_chk = anchor;
    for (int t = 0; t < steps; ++t) {
        recomputed += tr.step_cost(t, st_chk, path[(size_t) t]);
        st_chk = tr.next_state(st_chk, path[(size_t) t]);
    }
    if (st_chk != anchor || std::fabs(recomputed - dp_total_cost) > 1e-4f) {
        fprintf(stderr, "[FAIL] toy %s: path cost %.6f vs dp %.6f (end=%d anchor=%d)\n",
                label, recomputed, dp_total_cost, st_chk, anchor);
        return false;
    }

    // Brute-force enumerate ALL n_hi^n_close continuations from the frontier at t_split!
    float bf_frontier_best = INF;
    const int n_cont = 1 << (n_close * k_bits);
    if (n_cont <= (1 << 18)) {
        for (size_t i = 0; i < cur_st.size(); ++i) {
            const float j_start = cur_co[i] + shift_sum[(size_t) t_split];
            for (int seq = 0; seq < n_cont; ++seq) {
                int st_e = cur_st[i];
                float c = j_start;
                int tmp = seq;
                for (int t = t_split; t < steps; ++t) {
                    const int b = tmp & (tr.n_hi - 1);
                    tmp >>= k_bits;
                    c += tr.step_cost(t, st_e, b);
                    st_e = tr.next_state(st_e, b);
                }
                if (st_e == anchor && c < bf_frontier_best) bf_frontier_best = c;
            }
        }
        if (std::fabs(recomputed - bf_frontier_best) > 1e-4f) {
            fprintf(stderr, "[FAIL] toy %s: dp %.6f != brute-force frontier %.6f\n", label, recomputed, bf_frontier_best);
            return false;
        }
    }

    // When m_beam >= S, verify exact match against global full-state DP over all paths anchor -> anchor.
    bool checked_global = false;
    float global_best = INF;
    if (m_beam >= S) {
        checked_global = true;
        std::vector<float> d_cur((size_t) S, INF), d_nxt((size_t) S, INF);
        d_cur[(size_t) anchor] = 0.0f;
        for (int t = 0; t < steps; ++t) {
            std::fill(d_nxt.begin(), d_nxt.end(), INF);
            for (int s = 0; s < S; ++s) {
                if (d_cur[(size_t) s] < INF) {
                    for (int b = 0; b < tr.n_hi; ++b) {
                        const int ns = tr.next_state(s, b);
                        const float c = d_cur[(size_t) s] + tr.step_cost(t, s, b);
                        if (c < d_nxt[(size_t) ns]) d_nxt[(size_t) ns] = c;
                    }
                }
            }
            d_cur.swap(d_nxt);
        }
        global_best = d_cur[(size_t) anchor];
        if (std::fabs(recomputed - global_best) > 1e-4f) {
            fprintf(stderr, "[FAIL] toy %s: full-beam dp %.6f != global exact %.6f\n", label, recomputed, global_best);
            return false;
        }
    }

    printf("[PASS] toy %-22s S=%2d k=%d steps=%2d N=%d M=%2d dp=%.5f bf_frontier=%.5f%s\n",
           label, S, k_bits, steps, n_close, m_beam, recomputed, bf_frontier_best,
           checked_global ? (" global_exact=" + std::to_string(global_best)).c_str() : "");
    return true;
}

static bool test_cpu_api_and_sink() {
    const char * rev = aitvl_encoder_revision();
    if (!rev || rev[0] == '\0') {
        fprintf(stderr, "[FAIL] aitvl_encoder_revision() returned null/empty\n");
        return false;
    }
    printf("[PASS] aitvl_encoder_revision() = \"%s\"\n", rev);

    const ggml_type sink_yes[] = { GGML_TYPE_AIT5V_U2_512, GGML_TYPE_AIT4V_U2_512 };
    for (ggml_type t : sink_yes) {
        if (!ai4_v3_format_supports_sink(t)) {
            fprintf(stderr, "[FAIL] ai4_v3_format_supports_sink(%s) expected true\n", ggml_type_name(t));
            return false;
        }
    }
    const ggml_type sink_no[] = {
        GGML_TYPE_AIT175V, GGML_TYPE_AIT2V, GGML_TYPE_AIT25V, GGML_TYPE_AIT3V, GGML_TYPE_AIT35V,
        GGML_TYPE_AIT25V2, GGML_TYPE_AIT3V2, GGML_TYPE_AIT35V2,
        GGML_TYPE_AIF25_V3, GGML_TYPE_AIF35_V3, GGML_TYPE_AI65NL, GGML_TYPE_AI8H,
    };
    for (ggml_type t : sink_no) {
        if (ai4_v3_format_supports_sink(t)) {
            fprintf(stderr, "[FAIL] ai4_v3_format_supports_sink(%s) expected false\n", ggml_type_name(t));
            return false;
        }
    }

    const int64_t M = 16, K = 512;
    std::vector<float> W((size_t) M * (size_t) K, 0.01f);
    std::vector<uint8_t> dst(ggml_aitvl_slab_nbytes(GGML_TYPE_AIT3V, K), 0);
    std::vector<uint8_t> dst_nomask(dst.size(), 0);
    std::vector<uint8_t> dst_mask(dst.size(), 0);
    std::vector<uint8_t> dmask((size_t) K, 0);
    dmask[0] = 1;

    ai4_v3_encode_opts o_cap;
    o_cap.sink_cap = 0.1f;
    if (aitvl_cpu_encode_tensor_ex(GGML_TYPE_AIT3V, W.data(), M, K, nullptr, nullptr, o_cap, dst.data(), dst.size())) {
        fprintf(stderr, "[FAIL] CPU aitvl_cpu_encode_tensor_ex(AIT3V, sink_cap=0.1) should fail closed\n");
        return false;
    }
    if (aitvl_cpu_encode_twosided(GGML_TYPE_AIT3V, W.data(), M, K, nullptr, nullptr, nullptr, o_cap, dst.data(), dst.size())) {
        fprintf(stderr, "[FAIL] CPU aitvl_cpu_encode_twosided(AIT3V, sink_cap=0.1) should fail closed\n");
        return false;
    }
    // P1-1: dead_col_mask with sink_cap == 0 is valid (live_only_ridge) and must succeed byte-identically to no mask.
    ai4_v3_encode_opts o_plain, o_mask;
    o_mask.dead_col_mask = dmask.data();
    if (!aitvl_cpu_encode_tensor_ex(GGML_TYPE_AIT3V, W.data(), M, K, nullptr, nullptr, o_plain, dst_nomask.data(), dst_nomask.size()) ||
        !aitvl_cpu_encode_tensor_ex(GGML_TYPE_AIT3V, W.data(), M, K, nullptr, nullptr, o_mask, dst_mask.data(), dst_mask.size()) ||
        std::memcmp(dst_nomask.data(), dst_mask.data(), dst_nomask.size()) != 0) {
        fprintf(stderr, "[FAIL] CPU AIT3V dead_col_mask with sink_cap=0 must succeed byte-identically to no mask\n");
        return false;
    }
    if (!aitvl_cpu_encode_twosided(GGML_TYPE_AIT3V, W.data(), M, K, nullptr, nullptr, nullptr, o_mask, dst_mask.data(), dst_mask.size()) ||
        std::memcmp(dst_nomask.data(), dst_mask.data(), dst_nomask.size()) != 0) {
        fprintf(stderr, "[FAIL] CPU AIT3V twosided dead_col_mask with sink_cap=0 must succeed byte-identically\n");
        return false;
    }
    printf("[PASS] CPU fail-closed sink (sink_cap>0 rejected, mask+sink_cap=0 byte-identical) + ai4_v3_format_supports_sink()\n");
    return true;
}

#ifdef GGML_USE_CUDA
struct EvalMetrics {
    double total_nmse = 0.0;
    double seam_mse   = 0.0;   // c < 16 within each ring
    double int_mse    = 0.0;   // c >= 16 within each ring
    double avg_cos    = 0.0;
    double min_cos    = 1.0;
    int64_t seam_n    = 0;
    int64_t int_n     = 0;
    bool valid        = false;
};

static EvalMetrics eval_aitvl_vs_ref(
        ggml_type type, const uint8_t * enc, size_t nbytes,
        const float * W, int64_t M, int64_t K, int ring_k) {
    EvalMetrics em;
    em.valid = ggml_aitvl_validate_data(type, enc, nbytes, K);
    if (!em.valid) return em;
    const int64_t n_slabs = M / AITVL_SLAB_ROWS;
    std::vector<float> slab_q((size_t) AITVL_SLAB_ROWS * (size_t) K);
    std::vector<float> w_rot((size_t) K), q_rot((size_t) K);
    double sum_e2 = 0.0, sum_w2 = 0.0;
    double seam_e2 = 0.0, int_e2 = 0.0;
    double seam_w2 = 0.0, int_w2 = 0.0;
    double sum_cos = 0.0, min_cos = 1.0;
    int64_t n_cos = 0;

    for (int64_t g = 0; g < n_slabs; ++g) {
        if (!ggml_aitvl_dequantize_slab(type, enc, K, g, slab_q.data())) {
            em.valid = false;
            return em;
        }
        for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
            const float * wr = W + (size_t) (g * AITVL_SLAB_ROWS + r) * (size_t) K;
            const float * qr = slab_q.data() + (size_t) r * (size_t) K;
            double dot = 0.0, nw = 0.0, nq = 0.0;
            for (int64_t c = 0; c < K; ++c) {
                if (!std::isfinite(qr[c])) { em.valid = false; return em; }
                const double wv = (double) wr[c];
                const double qv = (double) qr[c];
                const double e = qv - wv;
                sum_e2 += e * e;
                sum_w2 += wv * wv;
                dot += wv * qv; nw += wv * wv; nq += qv * qv;
            }
            if (nw > 1e-24 && nq > 1e-24) {
                const double cs = dot / std::sqrt(nw * nq);
                sum_cos += cs;
                min_cos = std::min(min_cos, cs);
                n_cos++;
            }
            if (ring_k > 0) {
                for (int64_t b = 0; b < K / 256; ++b) {
                    rot256_cpu(wr + b * 256, w_rot.data() + b * 256);
                    rot256_cpu(qr + b * 256, q_rot.data() + b * 256);
                }
                for (int64_t c = 0; c < K; ++c) {
                    const int pos = (int) (c % ring_k);
                    const double e = (double) q_rot[(size_t) c] - (double) w_rot[(size_t) c];
                    const double wv = (double) w_rot[(size_t) c];
                    if (pos < 16) { seam_e2 += e * e; seam_w2 += wv * wv; em.seam_n++; }
                    else          { int_e2  += e * e; int_w2  += wv * wv; em.int_n++; }
                }
            }
        }
    }
    em.total_nmse = (sum_w2 > 0.0) ? (sum_e2 / sum_w2) : 0.0;
    em.seam_mse   = (seam_w2 > 0.0) ? (seam_e2 / seam_w2) : 0.0;
    em.int_mse    = (int_w2 > 0.0) ? (int_e2 / int_w2) : 0.0;
    em.avg_cos    = (n_cos > 0) ? (sum_cos / (double) n_cos) : 0.0;
    em.min_cos    = min_cos;
    return em;
}

static bool test_cuda_sink_fail_closed() {
    const int64_t M = 16, K = 512;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.02f);
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = dist(rng);
    std::vector<uint8_t> dmask((size_t) K, 0);
    dmask[0] = 1;
    ai4_v3_encode_opts o_cap, o_plain, o_mask;
    o_cap.sink_cap = 0.1f;
    o_mask.dead_col_mask = dmask.data();

    // Unsupported format (AIT3V): sink_cap > 0 must fail closed.
    std::vector<uint8_t> dst3(ggml_aitvl_slab_nbytes(GGML_TYPE_AIT3V, K), 0);
    int rc1 = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT3V, W.data(), M, K, nullptr, nullptr, o_cap, dst3.data(), dst3.size(), nullptr);
    int rc2 = aitvl_cuda_encode_twosided(GGML_TYPE_AIT3V, W.data(), M, K, nullptr, nullptr, nullptr, o_cap, dst3.data(), dst3.size(), nullptr);

    // Unsupported format (AIT3V) with dead_col_mask != nullptr && sink_cap == 0 must succeed (live_only_ridge).
    // (Legacy v1 AIT3V CUDA is pre-existing non-deterministic across repeated identical calls, so validate return + data.)
    std::vector<uint8_t> dst3_p(dst3.size(), 0), dst3_m(dst3.size(), 0);
    int rc3_p = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT3V, W.data(), M, K, nullptr, nullptr, o_plain, dst3_p.data(), dst3_p.size(), nullptr);
    int rc3_m = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT3V, W.data(), M, K, nullptr, nullptr, o_mask, dst3_m.data(), dst3_m.size(), nullptr);
    int rc3_m2 = aitvl_cuda_encode_twosided(GGML_TYPE_AIT3V, W.data(), M, K, nullptr, nullptr, nullptr, o_mask, dst3_m.data(), dst3_m.size(), nullptr);
    const bool ait3_mask_ok = (rc3_p == 0 && rc3_m == 0 && rc3_m2 == 0 &&
                               ggml_aitvl_validate_data(GGML_TYPE_AIT3V, dst3_m.data(), dst3_m.size(), K));

    // Deterministic unsupported format (AIT3V2, exact default): dead_col_mask + sink_cap == 0 must be byte-identical to no mask.
    const size_t nb2 = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT3V2, K);
    std::vector<uint8_t> dst2_p(nb2, 0), dst2_m(nb2, 0), dst2_m2(nb2, 0);
    int rc2_p  = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT3V2, W.data(), M, K, nullptr, nullptr, o_plain, dst2_p.data(), nb2, nullptr);
    int rc2_m  = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT3V2, W.data(), M, K, nullptr, nullptr, o_mask, dst2_m.data(), nb2, nullptr);
    int rc2_m2 = aitvl_cuda_encode_twosided(GGML_TYPE_AIT3V2, W.data(), M, K, nullptr, nullptr, nullptr, o_mask, dst2_m2.data(), nb2, nullptr);
    const bool ait3v2_mask_eq = (rc2_p == 0 && rc2_m == 0 && rc2_m2 == 0 &&
                                 std::memcmp(dst2_p.data(), dst2_m.data(), nb2) == 0 &&
                                 std::memcmp(dst2_p.data(), dst2_m2.data(), nb2) == 0);

    if (rc1 == 0 || rc2 == 0 || !ait3_mask_ok || !ait3v2_mask_eq) {
        fprintf(stderr, "[FAIL] CUDA fail-closed sink check rc=(%d,%d) ait3_mask_ok=%d ait3v2_mask_eq=%d\n",
                rc1, rc2, (int) ait3_mask_ok, (int) ait3v2_mask_eq);
        return false;
    }
    printf("[PASS] CUDA fail-closed sink (AIT3V sink_cap>0 rc=%d,%d; AIT3V mask+sink_cap=0 ok; AIT3V2 mask+sink_cap=0 byte-identical)\n", rc1, rc2);
    return true;
}

static bool test_coop_g_parity() {
    printf("\n=== Coop G = 1, 4, 8 Byte-Identical Parity ===\n");
    const int64_t M = 16, K = 1024;
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.02f);
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = dist(rng);

    const ggml_type v2_types[] = { GGML_TYPE_AIT25V2, GGML_TYPE_AIT3V2, GGML_TYPE_AIT35V2 };
    ai4_v3_encode_opts opts;
    opts.use_ldlq = false;
    set_env_val("AMP_AITVL_NO_HREFINE", "1");
    set_env_val("AMP_AITVL_V2_EXACT", "0");
    set_env_val("AMP_AITVL_V2_BEAM", "0");
    set_env_val("AMP_AITVL_V2_P1", "64");

    bool ok = true;
    for (ggml_type t : v2_types) {
        const size_t nb = ggml_aitvl_slab_nbytes(t, K) * (size_t) (M / AITVL_SLAB_ROWS);
        std::vector<uint8_t> b1(nb), b4(nb), b8(nb);
        float ms1 = 0, ms4 = 0, ms8 = 0;
        set_env_val("AMP_AITVL_V2_COOP_G", "1");
        int r1 = aitvl_cuda_encode_tensor_ex(t, W.data(), M, K, nullptr, nullptr, opts, b1.data(), nb, &ms1);
        set_env_val("AMP_AITVL_V2_COOP_G", "4");
        int r4 = aitvl_cuda_encode_tensor_ex(t, W.data(), M, K, nullptr, nullptr, opts, b4.data(), nb, &ms4);
        set_env_val("AMP_AITVL_V2_COOP_G", "8");
        int r8 = aitvl_cuda_encode_tensor_ex(t, W.data(), M, K, nullptr, nullptr, opts, b8.data(), nb, &ms8);
        size_t d4 = 0, d8 = 0;
        for (size_t i = 0; i < nb; ++i) {
            if (b1[i] != b4[i]) d4++;
            if (b1[i] != b8[i]) d8++;
        }
        const bool pass = (r1 == 0 && r4 == 0 && r8 == 0 && d4 == 0 && d8 == 0);
        printf("[%s] %-8s M=%lld K=%lld G1=%.2fms G4=%.2fms(diff=%zuB) G8=%.2fms(diff=%zuB)\n",
               pass ? "PASS" : "FAIL", ggml_type_name(t), (long long) M, (long long) K, ms1, ms4, d4, ms8, d8);
        ok = ok && pass;
    }

    // Also verify AIT2V cooperative G=4 vs G=8 deterministic byte-identity (G1 reported as INFO: pre-existing atomicAdd path).
    {
        const size_t nb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT2V, K) * (size_t) (M / AITVL_SLAB_ROWS);
        std::vector<uint8_t> b1(nb), b4(nb), b8(nb);
        float ms1 = 0, ms4 = 0, ms8 = 0;
        set_env_val("AMP_AIT2V_COOP_G", "1");
        int r1 = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT2V, W.data(), M, K, nullptr, nullptr, opts, b1.data(), nb, &ms1);
        set_env_val("AMP_AIT2V_COOP_G", "4");
        int r4 = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT2V, W.data(), M, K, nullptr, nullptr, opts, b4.data(), nb, &ms4);
        set_env_val("AMP_AIT2V_COOP_G", "8");
        int r8 = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT2V, W.data(), M, K, nullptr, nullptr, opts, b8.data(), nb, &ms8);
        size_t d48 = 0, d14 = 0;
        for (size_t i = 0; i < nb; ++i) {
            if (b4[i] != b8[i]) d48++;
            if (b1[i] != b4[i]) d14++;
        }
        EvalMetrics m1 = eval_aitvl_vs_ref(GGML_TYPE_AIT2V, b1.data(), nb, W.data(), M, K, 0);
        EvalMetrics m4 = eval_aitvl_vs_ref(GGML_TYPE_AIT2V, b4.data(), nb, W.data(), M, K, 0);
        const double dpct = (m1.total_nmse > 0.0) ? (100.0 * (m4.total_nmse - m1.total_nmse) / m1.total_nmse) : 0.0;
        const bool pass = (r1 == 0 && r4 == 0 && r8 == 0 && d48 == 0);
        printf("[%s] %-8s M=%lld K=%lld G1=%.2fms G4=%.2fms G8=%.2fms (G4vsG8=%zuB) [INFO: pre-existing G1vsG4=%zuB dNMSE=%+.4f%%]\n",
               pass ? "PASS" : "FAIL", ggml_type_name(GGML_TYPE_AIT2V), (long long) M, (long long) K, ms1, ms4, ms8, d48, d14, dpct);
        ok = ok && pass;
        set_env_val("AMP_AIT2V_COOP_G", nullptr);
    }

    // Verify default AMP_AITVL_V2_BEAM (unset) matches exact S=32768 (AMP_AITVL_V2_BEAM=0).
    printf("\n=== Default Exact-Search Check (AMP_AITVL_V2_BEAM unset == 0) ===\n");
    for (ggml_type t : v2_types) {
        const size_t nb = ggml_aitvl_slab_nbytes(t, K) * (size_t) (M / AITVL_SLAB_ROWS);
        std::vector<uint8_t> b_def(nb), b_z(nb);
        set_env_val("AMP_AITVL_V2_BEAM", nullptr);
        int rd = aitvl_cuda_encode_tensor_ex(t, W.data(), M, K, nullptr, nullptr, opts, b_def.data(), nb, nullptr);
        set_env_val("AMP_AITVL_V2_BEAM", "0");
        int rz = aitvl_cuda_encode_tensor_ex(t, W.data(), M, K, nullptr, nullptr, opts, b_z.data(), nb, nullptr);
        size_t diff = 0;
        for (size_t i = 0; i < nb; ++i) if (b_def[i] != b_z[i]) diff++;
        const bool pass = (rd == 0 && rz == 0 && diff == 0);
        printf("[%s] %-8s default_unset vs BEAM=0 diff=%zuB\n", pass ? "PASS" : "FAIL", ggml_type_name(t), diff);
        ok = ok && pass;
    }

    // Verify Review D F4: k_aitv2_enc_tb_beam deterministic byte-identical repeat runs on BOTH R=512 and R=256!
    printf("\n=== Beam Deterministic Reproducibility (Review D F4, R=512 & R=256) ===\n");
    set_env_val("AMP_AITVL_V2_BEAM", "1024");
    set_env_val("AMP_AITVL_V2_LEGACY_STEER", "0");
    set_env_val("AMP_AITVL_V2_NCLOSE", "24");
    const int64_t ks_rep[] = { 1024, 1280 };
    for (int64_t kr : ks_rep) {
        std::vector<float> Wr((size_t) M * (size_t) kr);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < kr; ++c) Wr[(size_t) r * kr + c] = dist(rng);
        }
        const int rk = ggml_aitvl_ring_k(kr);
        for (ggml_type t : v2_types) {
            const size_t nb = ggml_aitvl_slab_nbytes(t, kr) * (size_t) (M / AITVL_SLAB_ROWS);
            std::vector<uint8_t> ba(nb), bb(nb);
            int ra = aitvl_cuda_encode_tensor_ex(t, Wr.data(), M, kr, nullptr, nullptr, opts, ba.data(), nb, nullptr);
            int rb = aitvl_cuda_encode_tensor_ex(t, Wr.data(), M, kr, nullptr, nullptr, opts, bb.data(), nb, nullptr);
            size_t diff = 0;
            for (size_t i = 0; i < nb; ++i) if (ba[i] != bb[i]) diff++;
            const bool pass = (ra == 0 && rb == 0 && diff == 0);
            printf("[%s] %-8s R=%d K=%lld beam_1024 N=24 repeat-encode diff=%zuB\n",
                   pass ? "PASS" : "FAIL", ggml_type_name(t), rk, (long long) kr, diff);
            ok = ok && pass;
        }
    }
    set_env_val("AMP_AITVL_V2_NCLOSE", nullptr);
    set_env_val("AMP_AITVL_V2_LEGACY_STEER", nullptr);

    set_env_val("AMP_AITVL_V2_COOP_G", nullptr);
    set_env_val("AMP_AITVL_V2_BEAM", nullptr);
    set_env_val("AMP_AITVL_V2_P1", nullptr);
    set_env_val("AMP_AITVL_NO_HREFINE", nullptr);
    return ok;
}

static bool test_ait35v_sigma() {
    printf("\n=== AIT35V Low-Sigma Cost Test (scale-invariant vs legacy FP16*u2) ===\n");
    const int64_t M = 64, K = 1024;
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> W0((size_t) M * (size_t) K);
    for (float & v : W0) v = dist(rng);

    const float sigmas[] = { 0.001f, 0.003f, 0.02f };
    const size_t nb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT35V, K) * (size_t) (M / AITVL_SLAB_ROWS);
    std::vector<uint8_t> b_leg(nb), b_new(nb);
    ai4_v3_encode_opts opts;
    opts.use_ldlq = false;
    set_env_val("AMP_AITVL_NO_HREFINE", "1");

    bool ok = true;
    for (float sig : sigmas) {
        std::vector<float> W(W0.size());
        for (size_t i = 0; i < W0.size(); ++i) W[i] = W0[i] * sig;
        float ms_l = 0, ms_n = 0;
        set_env_val("AMP_AITVL_LEGACY_FP16_U2", "1");
        int rl = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT35V, W.data(), M, K, nullptr, nullptr, opts, b_leg.data(), nb, &ms_l);
        set_env_val("AMP_AITVL_LEGACY_FP16_U2", "0");
        int rn = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT35V, W.data(), M, K, nullptr, nullptr, opts, b_new.data(), nb, &ms_n);
        EvalMetrics ml = eval_aitvl_vs_ref(GGML_TYPE_AIT35V, b_leg.data(), nb, W.data(), M, K, 0);
        EvalMetrics mn = eval_aitvl_vs_ref(GGML_TYPE_AIT35V, b_new.data(), nb, W.data(), M, K, 0);
        const double pct = (ml.total_nmse > 0.0) ? (100.0 * (mn.total_nmse - ml.total_nmse) / ml.total_nmse) : 0.0;
        bool pass = (rl == 0 && rn == 0 && ml.valid && mn.valid);
        if (sig <= 0.0015f) pass = pass && (pct <= -5.0);
        if (sig >= 0.019f)  pass = pass && (std::fabs(pct) <= 0.3);
        printf("[%s] sigma=%.3f legacy_u2=%.6f new=%.6f delta=%+.3f%% (leg=%.2fms new=%.2fms)\n",
               pass ? "PASS" : "FAIL", sig, ml.total_nmse, mn.total_nmse, pct, ms_l, ms_n);
        ok = ok && pass;
    }
    set_env_val("AMP_AITVL_LEGACY_FP16_U2", nullptr);
    set_env_val("AMP_AITVL_NO_HREFINE", nullptr);
    return ok;
}

static bool test_ait2v_intra_ldlq() {
    printf("\n=== AIT2V Shifted Beam + Intra-Block Reverse-Cholesky LDLQ (full-U & diag-H) ===\n");
    const int64_t M = 64, K = 512;
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.02f);
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = dist(rng);

    // Build correlated SPD Hessian H = X^T X + 0.05 I
    const int64_t n_tok = 256;
    std::vector<double> H((size_t) K * (size_t) K, 0.0);
    std::vector<double> x_row((size_t) K);
    for (int64_t t = 0; t < n_tok; ++t) {
        double z = 0.0;
        for (int64_t c = 0; c < K; ++c) {
            z = 0.85 * z + (double) dist(rng) * 50.0;
            x_row[(size_t) c] = z;
        }
        for (int64_t i = 0; i < K; ++i) {
            const double xi = x_row[(size_t) i];
            for (int64_t j = 0; j < K; ++j) H[(size_t) i * K + j] += xi * x_row[(size_t) j];
        }
    }
    for (int64_t i = 0; i < K; ++i) H[(size_t) i * K + i] += 0.05 * (double) n_tok;
    std::vector<double> h_diag((size_t) K);
    for (int64_t i = 0; i < K; ++i) h_diag[(size_t) i] = H[(size_t) i * K + i];

    auto quad_err = [&](const uint8_t * enc, size_t nb, bool full_h) -> double {
        std::vector<float> q((size_t) AITVL_SLAB_ROWS * (size_t) K);
        std::vector<double> e((size_t) K);
        double num = 0.0, den = 0.0;
        for (int64_t g = 0; g < M / AITVL_SLAB_ROWS; ++g) {
            ggml_aitvl_dequantize_slab(GGML_TYPE_AIT2V, enc, K, g, q.data());
            for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
                const float * wr = W.data() + (size_t) (g * AITVL_SLAB_ROWS + r) * K;
                const float * qr = q.data() + (size_t) r * K;
                for (int64_t c = 0; c < K; ++c) e[(size_t) c] = (double) qr[c] - (double) wr[c];
                if (full_h) {
                    for (int64_t i = 0; i < K; ++i) {
                        double he = 0.0, hw = 0.0;
                        const double * Hi = H.data() + (size_t) i * K;
                        for (int64_t j = 0; j < K; ++j) { he += Hi[j] * e[(size_t) j]; hw += Hi[j] * (double) wr[j]; }
                        num += e[(size_t) i] * he;
                        den += (double) wr[i] * hw;
                    }
                } else {
                    for (int64_t i = 0; i < K; ++i) {
                        num += h_diag[(size_t) i] * e[(size_t) i] * e[(size_t) i];
                        den += h_diag[(size_t) i] * (double) wr[i] * (double) wr[i];
                    }
                }
            }
        }
        return (den > 0.0) ? (num / den) : 0.0;
    };

    ai4_v3_hess_plan plan_full, plan_diag;
    if (!ai4_v3_build_hess_plan_fp64(H.data(), K, 256, GGML_TYPE_AIT2V, 0.025, nullptr, plan_full) ||
        !ai4_v3_build_hess_plan_diag_fp64(h_diag.data(), K, 256, GGML_TYPE_AIT2V, 0.025, nullptr, plan_diag)) {
        fprintf(stderr, "[FAIL] AIT2V hessian plan build failed\n");
        return false;
    }

    const size_t nb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT2V, K) * (size_t) (M / AITVL_SLAB_ROWS);
    std::vector<uint8_t> b_off(nb), b_on(nb);
    ai4_v3_encode_opts opts;
    opts.use_ldlq = true;
    set_env_val("AMP_AITVL_NO_HREFINE", "0");
    set_env_val("AMP_AITVL_SHIFTED_BEAM", "1");

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        const ai4_v3_hess_plan * p = (mode == 0) ? &plan_full : &plan_diag;
        const bool full_h = (mode == 0);
        set_env_val("AMP_AITVL_INTRA_LDLQ", "0");
        int r0 = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT2V, W.data(), M, K, p, nullptr, opts, b_off.data(), nb, nullptr);
        set_env_val("AMP_AITVL_INTRA_LDLQ", "1");
        int r1 = aitvl_cuda_encode_tensor_ex(GGML_TYPE_AIT2V, W.data(), M, K, p, nullptr, opts, b_on.data(), nb, nullptr);
        const bool v0 = ggml_aitvl_validate_data(GGML_TYPE_AIT2V, b_off.data(), nb, K);
        const bool v1 = ggml_aitvl_validate_data(GGML_TYPE_AIT2V, b_on.data(), nb, K);
        const double e0 = quad_err(b_off.data(), nb, full_h);
        const double e1 = quad_err(b_on.data(), nb, full_h);
        const double pct = (e0 > 0.0) ? (100.0 * (e1 - e0) / e0) : 0.0;
        const bool pass = (r0 == 0 && r1 == 0 && v0 && v1 && e1 <= e0 * 1.001);
        printf("[%s] AIT2V %-6s H_err off=%.6f on=%.6f delta=%+.2f%%\n",
               pass ? "PASS" : "FAIL", full_h ? "full-U" : "diag-H", e0, e1, pct);
        ok = ok && pass;
    }
    set_env_val("AMP_AITVL_INTRA_LDLQ", nullptr);
    set_env_val("AMP_AITVL_SHIFTED_BEAM", nullptr);
    set_env_val("AMP_AITVL_NO_HREFINE", nullptr);
    return ok;
}

static bool test_stage_c_closure(const char * weights_path, int64_t M, int64_t K) {
    printf("\n=== Stage C: 256-Row v2 Exact Tail Closure Seam Check ===\n");
    std::vector<float> W((size_t) M * (size_t) K);
    bool is_real = false;
    if (weights_path && weights_path[0] != '\0') {
        FILE * fp = fopen(weights_path, "rb");
        if (!fp) {
            fprintf(stderr, "[FAIL] Cannot open weights file: %s\n", weights_path);
            return false;
        }
        const size_t got = fread(W.data(), sizeof(float), W.size(), fp);
        fclose(fp);
        if (got != W.size()) {
            fprintf(stderr, "[FAIL] Short read from %s: got %zu expected %zu floats\n", weights_path, got, W.size());
            return false;
        }
        is_real = true;
        printf("Loaded REAL weights: %s (%lld x %lld FP32)\n", weights_path, (long long) M, (long long) K);
    } else {
        std::mt19937 rng(12345);
        std::normal_distribution<float> dist(0.0f, 0.02f);
        for (float & v : W) v = dist(rng);
        printf("Using SYNTHETIC Gaussian weights (%lld x %lld FP32)\n", (long long) M, (long long) K);
    }

    const int ring_k = ggml_aitvl_ring_k(K);
    const ggml_type v2_types[] = { GGML_TYPE_AIT25V2, GGML_TYPE_AIT3V2, GGML_TYPE_AIT35V2 };
    ai4_v3_encode_opts opts;
    opts.use_ldlq = false;
    set_env_val("AMP_AITVL_NO_HREFINE", "1");
    set_env_val("AMP_AITVL_V2_EXACT", "0");
    set_env_val("AMP_AITVL_V2_P1", "64");

    bool ok = true;
    for (ggml_type t : v2_types) {
        const size_t nb = ggml_aitvl_slab_nbytes(t, K) * (size_t) (M / AITVL_SLAB_ROWS);
        std::vector<uint8_t> b_ex(nb), b_leg(nb), b_n8(nb), b_n24(nb);
        float ms_ex = 0, ms_leg = 0, ms_n8 = 0, ms_n24 = 0;

        set_env_val("AMP_AITVL_V2_BEAM", "0");
        set_env_val("AMP_AITVL_V2_LEGACY_STEER", "0");
        set_env_val("AMP_AITVL_V2_NCLOSE", nullptr);
        int rx = aitvl_cuda_encode_tensor_ex(t, W.data(), M, K, nullptr, nullptr, opts, b_ex.data(), nb, &ms_ex);

        set_env_val("AMP_AITVL_V2_BEAM", "1024");
        set_env_val("AMP_AITVL_V2_LEGACY_STEER", "1");
        int rl = aitvl_cuda_encode_tensor_ex(t, W.data(), M, K, nullptr, nullptr, opts, b_leg.data(), nb, &ms_leg);

        set_env_val("AMP_AITVL_V2_BEAM", "1024");
        set_env_val("AMP_AITVL_V2_LEGACY_STEER", "0");
        set_env_val("AMP_AITVL_V2_NCLOSE", "8");
        int r8 = aitvl_cuda_encode_tensor_ex(t, W.data(), M, K, nullptr, nullptr, opts, b_n8.data(), nb, &ms_n8);

        set_env_val("AMP_AITVL_V2_NCLOSE", "24");
        int r24 = aitvl_cuda_encode_tensor_ex(t, W.data(), M, K, nullptr, nullptr, opts, b_n24.data(), nb, &ms_n24);

        EvalMetrics mx  = eval_aitvl_vs_ref(t, b_ex.data(),  nb, W.data(), M, K, ring_k);
        EvalMetrics ml  = eval_aitvl_vs_ref(t, b_leg.data(), nb, W.data(), M, K, ring_k);
        EvalMetrics m8  = eval_aitvl_vs_ref(t, b_n8.data(),  nb, W.data(), M, K, ring_k);
        EvalMetrics m24 = eval_aitvl_vs_ref(t, b_n24.data(), nb, W.data(), M, K, ring_k);

        auto pct = [](double v, double b) { return 100.0 * (v - b) / b; };
        const double tot_24 = pct(m24.total_nmse, mx.total_nmse);
        const double ratio_24 = pct(m24.seam_mse, m24.int_mse);
        // Agreed opt-in beam bar (default AMP_AITVL_V2_BEAM=0 is exact +0.00%):
        //   R=512 real 256x3072 <= +2.75% (original RCA estimate +2.4% waived for M=1024 closure+interior residual);
        //   R=256 synth <= +2.95%. Seam check: strict |seam_vs_int| <= 5.0% (no weakened ||).
        const double tot_bar = (ring_k == 512) ? 2.75 : 2.95;
        const bool bar_tot = (tot_24 <= tot_bar);
        const bool bar_seam = (std::fabs(ratio_24) <= 5.0);
        const bool pass = (rx == 0 && rl == 0 && r8 == 0 && r24 == 0 && mx.valid && ml.valid && m8.valid && m24.valid && bar_tot && bar_seam);

        // Also compute join window c=[40..55] (around T_SPLIT for N=24) for transparency.
        auto window_mse = [&](const uint8_t * enc, int c_lo, int c_hi) -> double {
            const int64_t n_slabs = M / AITVL_SLAB_ROWS;
            std::vector<float> sq((size_t) AITVL_SLAB_ROWS * (size_t) K), wr((size_t) K), qr((size_t) K);
            double se2 = 0.0, sw2 = 0.0;
            for (int64_t g = 0; g < n_slabs; ++g) {
                ggml_aitvl_dequantize_slab(t, enc, K, g, sq.data());
                for (int r = 0; r < AITVL_SLAB_ROWS; ++r) {
                    const float * wrow = W.data() + (size_t) (g * AITVL_SLAB_ROWS + r) * (size_t) K;
                    const float * qrow = sq.data() + (size_t) r * (size_t) K;
                    for (int64_t b = 0; b < K / 256; ++b) {
                        rot256_cpu(wrow + b * 256, wr.data() + b * 256);
                        rot256_cpu(qrow + b * 256, qr.data() + b * 256);
                    }
                    for (int64_t c = 0; c < K; ++c) {
                        const int pos = (int) (c % ring_k);
                        if (pos >= c_lo && pos < c_hi) {
                            const double e = (double) qr[(size_t) c] - (double) wr[(size_t) c];
                            se2 += e * e;
                            sw2 += (double) wr[(size_t) c] * (double) wr[(size_t) c];
                        }
                    }
                }
            }
            return (sw2 > 0.0) ? (se2 / sw2) : 0.0;
        };
        const double join_ex = window_mse(b_ex.data(), 40, 56);
        const double join_24 = window_mse(b_n24.data(), 40, 56);

        printf("\n[%s] %s (%s %lldx%lld R=%d)\n",
               pass ? "PASS" : "FAIL", ggml_type_name(t), is_real ? "REAL" : "SYNTH", (long long) M, (long long) K, ring_k);
        printf("  exact_fast_32k : %7.2f ms (1.00x) | NMSE=%.6f | int=%.6f seam=%.6f (seam_vs_int=%+.2f%%) | cos=%.6f min=%.6f\n",
               ms_ex, mx.total_nmse, mx.int_mse, mx.seam_mse, pct(mx.seam_mse, mx.int_mse), mx.avg_cos, mx.min_cos);
        printf("  leg_steer_det  : %7.2f ms (%.2fx) | NMSE=%.6f (%+.2f%%) | int=%+.2f%% seam=%+.2f%% | cos=%.6f min=%.6f\n",
               ms_leg, ms_ex / ms_leg, ml.total_nmse, pct(ml.total_nmse, mx.total_nmse),
               pct(ml.int_mse, mx.int_mse), pct(ml.seam_mse, mx.seam_mse), ml.avg_cos, ml.min_cos);
        printf("  P1_close_N8    : %7.2f ms (%.2fx, %+.1f%% vs leg) | NMSE=%.6f (%+.2f%%) | int=%+.2f%% seam=%+.2f%% (seam_vs_int=%+.2f%%) | cos=%.6f min=%.6f\n",
               ms_n8, ms_ex / ms_n8, pct(ms_n8, ms_leg), m8.total_nmse, pct(m8.total_nmse, mx.total_nmse),
               pct(m8.int_mse, mx.int_mse), pct(m8.seam_mse, mx.seam_mse), pct(m8.seam_mse, m8.int_mse), m8.avg_cos, m8.min_cos);
        printf("  P1_close_N24   : %7.2f ms (%.2fx, %+.1f%% vs leg) | NMSE=%.6f (%+.2f%%, opt-in bar<=+%.2f%%) | int=%+.2f%% seam=%+.2f%% (seam_vs_int=%+.2f%%, bar=±5%%) | join[40..55]=%+.2f%% | cos=%.6f min=%.6f\n",
               ms_n24, ms_ex / ms_n24, pct(ms_n24, ms_leg), m24.total_nmse, tot_24, tot_bar,
               pct(m24.int_mse, mx.int_mse), pct(m24.seam_mse, mx.seam_mse), ratio_24,
               pct(join_24, join_ex), m24.avg_cos, m24.min_cos);
        ok = ok && pass;
    }
    set_env_val("AMP_AITVL_V2_NCLOSE", nullptr);
    set_env_val("AMP_AITVL_V2_BEAM", nullptr);
    set_env_val("AMP_AITVL_V2_LEGACY_STEER", nullptr);
    set_env_val("AMP_AITVL_V2_P1", nullptr);
    set_env_val("AMP_AITVL_NO_HREFINE", nullptr);
    return ok;
}
static bool test_racecheck_n24() {
    printf("\n=== Racecheck Target: k=5,6,7 (AIT25V2/AIT3V2/AIT35V2) N=24 ===\n");
    const int64_t M = 16, K = 512;
    std::mt19937 rng(999);
    std::normal_distribution<float> dist(0.0f, 0.02f);
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = dist(rng);
    ai4_v3_encode_opts opts;
    opts.use_ldlq = false;
    set_env_val("AMP_AITVL_NO_HREFINE", "1");
    set_env_val("AMP_AITVL_V2_EXACT", "0");
    set_env_val("AMP_AITVL_V2_BEAM", "1024");
    set_env_val("AMP_AITVL_V2_LEGACY_STEER", "0");
    set_env_val("AMP_AITVL_V2_NCLOSE", "24");
    const ggml_type v2_types[] = { GGML_TYPE_AIT25V2, GGML_TYPE_AIT3V2, GGML_TYPE_AIT35V2 };
    bool ok = true;
    for (ggml_type t : v2_types) {
        const size_t nb = ggml_aitvl_slab_nbytes(t, K) * (size_t) (M / AITVL_SLAB_ROWS);
        std::vector<uint8_t> dst(nb);
        float ms = 0;
        int rc = aitvl_cuda_encode_tensor_ex(t, W.data(), M, K, nullptr, nullptr, opts, dst.data(), nb, &ms);
        const bool v = (rc == 0 && ggml_aitvl_validate_data(t, dst.data(), nb, K));
        printf("[%s] racecheck %-8s N=24 R=512 M=16 K=512 rc=%d ms=%.2f\n", v ? "PASS" : "FAIL", ggml_type_name(t), rc, ms);
        ok = ok && v;
    }
    set_env_val("AMP_AITVL_V2_BEAM", nullptr);
    set_env_val("AMP_AITVL_V2_NCLOSE", nullptr);
    set_env_val("AMP_AITVL_NO_HREFINE", nullptr);
    return ok;
}
#endif

int main(int argc, char ** argv) {
    const char * weights_path = nullptr;
    int64_t M = 256, K = 3072;
    bool cpu_only = false;
    bool run_stage_c_r256 = false;
    bool racecheck_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--weights-f32") == 0 && i + 1 < argc) {
            weights_path = argv[++i];
        } else if (std::strcmp(argv[i], "--m") == 0 && i + 1 < argc) {
            M = std::atoll(argv[++i]);
        } else if (std::strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
            K = std::atoll(argv[++i]);
        } else if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        } else if (std::strcmp(argv[i], "--also-r256") == 0) {
            run_stage_c_r256 = true;
        } else if (std::strcmp(argv[i], "--racecheck-only") == 0) {
            racecheck_only = true;
        }
    }

#ifdef GGML_USE_CUDA
    if (racecheck_only) {
        const bool rok = test_racecheck_n24();
        printf("\n=== RACECHECK OVERALL: %s ===\n", rok ? "PASS" : "FAIL");
        return rok ? 0 : 1;
    }
#else
    (void) racecheck_only;
#endif

    bool ok = true;
    printf("=== Vernier Encoder Verification ===\n");
    ok = test_cpu_api_and_sink() && ok;
    printf("\n=== Toy-Trellis Brute-Force Parity (CPU) ===\n");
    ok = test_toy_closure_case("S16_k2_partial_M4",   4, 2, 16, 8,  4, 101) && ok;
    ok = test_toy_closure_case("S16_k2_full_M16",     4, 2, 16, 8, 16, 202) && ok;
    ok = test_toy_closure_case("S64_k2_partial_M12",  6, 2, 18, 8, 12, 303) && ok;
    ok = test_toy_closure_case("S64_k2_full_M64",     6, 2, 18, 8, 64, 404) && ok;
    ok = test_toy_closure_case("S32_k2_odd_N9",       5, 2, 19, 9,  8, 505) && ok;

#ifdef GGML_USE_CUDA
    if (!cpu_only) {
        ok = test_cuda_sink_fail_closed() && ok;
        ok = test_coop_g_parity() && ok;
        ok = test_ait35v_sigma() && ok;
        ok = test_ait2v_intra_ldlq() && ok;
        ok = test_stage_c_closure(weights_path, M, K) && ok;
        if (run_stage_c_r256) {
            ok = test_stage_c_closure(nullptr, 256, 1280) && ok;
        }
    }
#else
    (void) weights_path; (void) M; (void) K; (void) cpu_only; (void) run_stage_c_r256;
#endif

    printf("\n=== OVERALL: %s ===\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
