// 2-GPU tensor-split numerical parity and KLD localization test (TSPMAX-B2 / Q1).
// Compares 1-card GPU0 against 2-card Meta(GPU0, GPU1) across:
//   1) AIT4 AXIS_0 K-split (ffn_down 17408 -> 8192 + 9216, M=5120) at T=512 and T=1
//   2) AIT4 multi-segment AXIS_1 + AXIS_0 (attn_gate + ssm_out, {{2048, 3}}) at T=512
//   3) AIT4_U AXIS_0 K-split (17408 -> 8192 + 9216) and full FFN at T=512 and T=1
//   4) Q8_0, Q6_K, F16, BF16 AXIS_0 K-split (17408 -> 8192 + 9216, M=5120) at T=512
//   5) 64-layer synthetic 27B FFN stack (AIT4 and AIT4_U) + scaled Q6_K LM head (sigma ~ 4) -> logit KLD + rel_rms
//   6) GDN conv/norm/segmented-out block (SSM_CONV + SILU + V RMS_NORM + AIT4 ssm_out) at T=512
//
// Exits 77 if fewer than 2 GPU devices are available.
// Uses only public ggml/ggml-backend APIs so it builds cleanly on all CUDA configurations.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-ait.h"
#include "ggml-ai4.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

struct SplitMap {
    std::map<std::string, ggml_backend_meta_split_state> entries;
};

static ggml_backend_meta_split_state make_mirrored() {
    ggml_backend_meta_split_state ss{};
    ss.axis       = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    ss.n_segments = 1;
    ss.nr[0]      = 1;
    return ss;
}

static ggml_backend_meta_split_state make_split_1seg(ggml_backend_meta_split_axis axis, int64_t n0, int64_t n1) {
    ggml_backend_meta_split_state ss{};
    ss.axis       = axis;
    ss.n_segments = 1;
    ss.nr[0]      = 1;
    ss.ne[0]      = n0;
    ss.ne[1]      = n1;
    return ss;
}

static ggml_backend_meta_split_state make_split_rep(ggml_backend_meta_split_axis axis, int64_t seg0, int64_t seg1, uint32_t nr) {
    ggml_backend_meta_split_state ss{};
    ss.axis       = axis;
    ss.n_segments = 1;
    ss.nr[0]      = nr;
    ss.ne[0]      = seg0;
    ss.ne[1]      = seg1;
    return ss;
}

static ggml_backend_meta_split_state split_state_cb(const ggml_tensor * tensor, void * ud) {
    const auto * sm = static_cast<const SplitMap *>(ud);
    if (tensor != nullptr && tensor->name[0] != '\0') {
        auto it = sm->entries.find(tensor->name);
        if (it != sm->entries.end()) {
            return it->second;
        }
    }
    return make_mirrored();
}

// Synthesize a valid GGML_TYPE_AIT4 weight matrix [K, M] with matching column scales
// across every 32-row-tile group (as enforced by ggml_backend_meta_ait_check_col_scales).
static std::vector<uint8_t> synth_ait4(int64_t K, int64_t M, uint32_t seed) {
    GGML_ASSERT(K % 1024 == 0 && M % 1024 == 0);
    const int64_t S = K / 512;
    const int64_t G = M / 32;
    const size_t cb = (size_t) AIT_CHUNK_BYTES(4);
    const size_t tb = (size_t) AIT_TRELLIS_BYTES(4);
    std::vector<uint8_t> buf((size_t) G * (size_t) S * cb, 0);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> rs_dist(0.015f, 0.035f);
    std::uniform_real_distribution<float> cs_dist(0.80f, 1.25f);

    // One shared col-scale table per (rt % 32, ks) group of 16 fp16 entries.
    std::vector<ggml_fp16_t> cs_tab((size_t) 32 * (size_t) S * 16);
    for (auto & v : cs_tab) {
        v = ggml_fp32_to_fp16(cs_dist(rng));
    }

    for (int64_t rt = 0; rt < G; ++rt) {
        for (int64_t ks = 0; ks < S; ++ks) {
            uint8_t * chunk = buf.data() + ((size_t) rt * (size_t) S + (size_t) ks) * cb;
            // Trellis words (4-byte chunks).
            uint32_t * tw = reinterpret_cast<uint32_t *>(chunk);
            for (size_t w = 0; w < tb / 4; ++w) {
                tw[w] = rng();
            }
            // 16 fp16 row scales.
            auto * rs = reinterpret_cast<ggml_fp16_t *>(chunk + tb);
            for (int i = 0; i < 16; ++i) {
                rs[i] = ggml_fp32_to_fp16(rs_dist(rng));
            }
            // 16 fp16 col scales (shared across rt % 32).
            const ggml_fp16_t * cs_src = cs_tab.data() + ((size_t) (rt % 32) * (size_t) S + (size_t) ks) * 16;
            std::memcpy(chunk + tb + 32, cs_src, 32);
        }
    }
    return buf;
}

// Synthesize a valid GGML_TYPE_AIT4_U weight matrix [K, M] (16-row x 128-K units).
static std::vector<uint8_t> synth_ait4_u(int64_t K, int64_t M, uint32_t seed) {
    GGML_ASSERT(K % 256 == 0 && M % 16 == 0);
    const int64_t n_slabs = M / AI4_TR;
    const int64_t n_units = K / AI4U_UK;
    const size_t ub = (size_t) AI4U_UNIT_BYTES(4);
    std::vector<uint8_t> buf((size_t) n_slabs * (size_t) n_units * ub, 0);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> rs_dist(0.015f, 0.035f);

    for (int64_t sl = 0; sl < n_slabs; ++sl) {
        for (int64_t u = 0; u < n_units; ++u) {
            uint8_t * unit = buf.data() + ((size_t) sl * (size_t) n_units + (size_t) u) * ub;
            auto * rs = reinterpret_cast<ggml_fp16_t *>(unit);
            for (int i = 0; i < AI4_TR; ++i) {
                rs[i] = ggml_fp32_to_fp16(rs_dist(rng));
            }
            uint32_t * tw = reinterpret_cast<uint32_t *>(unit + AI4U_SCALE_BYTES);
            const size_t n_words = (ub - AI4U_SCALE_BYTES) / 4;
            for (size_t w = 0; w < n_words; ++w) {
                tw[w] = rng();
            }
        }
    }
    return buf;
}

static std::vector<uint8_t> synth_quant_weight(ggml_type type, int64_t K, int64_t M, uint32_t seed) {
    if (type == GGML_TYPE_AIT4) {
        return synth_ait4(K, M, seed);
    }
    if (type == GGML_TYPE_AIT4_U) {
        return synth_ait4_u(K, M, seed);
    }
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt((float) K));
    std::vector<float> f32((size_t) K * (size_t) M);
    for (float & v : f32) {
        v = dist(rng);
    }
    const size_t nbytes = ggml_row_size(type, K) * (size_t) M;
    std::vector<uint8_t> out(nbytes);
    const size_t written = ggml_quantize_chunk(type, f32.data(), out.data(), 0, M, K, nullptr);
    GGML_ASSERT(written == nbytes);
    return out;
}

static std::vector<float> synth_f32(size_t n, float scale, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> out(n);
    for (float & v : out) {
        v = dist(rng);
    }
    return out;
}

struct DiffStats {
    double   max_abs = 0.0;
    double   rms     = 0.0;
    double   rel_rms = 0.0;
    uint64_t bitdiff = 0;
};

static DiffStats compare_f32(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    DiffStats st{};
    double sum_d2 = 0.0;
    double sum_a2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            st.bitdiff++;
        }
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > st.max_abs) {
            st.max_abs = d;
        }
        sum_d2 += d * d;
        sum_a2 += (double) a[i] * (double) a[i];
    }
    st.rms     = std::sqrt(sum_d2 / std::max<size_t>(1, a.size()));
    st.rel_rms = sum_a2 > 0.0 ? std::sqrt(sum_d2 / sum_a2) : 0.0;
    return st;
}

struct KldStats {
    double mean_kld = 0.0;
    double max_kld  = 0.0;
    double same_top = 0.0;
};

static KldStats compute_kld(const std::vector<float> & base, const std::vector<float> & cand, int64_t V, int64_t T) {
    GGML_ASSERT((int64_t) base.size() == V * T && (int64_t) cand.size() == V * T);
    KldStats ks{};
    double sum_kld = 0.0;
    int64_t top_match = 0;
    std::vector<double> p((size_t) V), q((size_t) V);
    for (int64_t t = 0; t < T; ++t) {
        const float * lb = base.data() + t * V;
        const float * lc = cand.data() + t * V;
        float mb = lb[0], mc = lc[0];
        int64_t tb = 0, tc = 0;
        for (int64_t v = 1; v < V; ++v) {
            if (lb[v] > mb) { mb = lb[v]; tb = v; }
            if (lc[v] > mc) { mc = lc[v]; tc = v; }
        }
        if (tb == tc) {
            top_match++;
        }
        double sb = 0.0, sc = 0.0;
        for (int64_t v = 0; v < V; ++v) {
            p[(size_t) v] = std::exp((double) (lb[v] - mb));
            q[(size_t) v] = std::exp((double) (lc[v] - mc));
            sb += p[(size_t) v];
            sc += q[(size_t) v];
        }
        const double log_sb = std::log(sb);
        const double log_sc = std::log(sc);
        double kld = 0.0;
        for (int64_t v = 0; v < V; ++v) {
            const double pv = p[(size_t) v] / sb;
            if (pv > 0.0) {
                const double log_p = (double) (lb[v] - mb) - log_sb;
                const double log_q = (double) (lc[v] - mc) - log_sc;
                kld += pv * (log_p - log_q);
            }
        }
        sum_kld += kld;
        if (kld > ks.max_kld) {
            ks.max_kld = kld;
        }
    }
    ks.mean_kld = sum_kld / (double) std::max<int64_t>(1, T);
    ks.same_top = 100.0 * (double) top_match / (double) std::max<int64_t>(1, T);
    return ks;
}

static std::vector<float> run_backend_graph(
        ggml_backend_t be,
        ggml_backend_t be_cpu,
        ggml_cgraph * gf,
        ggml_tensor * out) {
    ggml_backend_t backends[2] = { be, be_cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 16384, false, true);
    GGML_ASSERT(sched != nullptr);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched, gf));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_sched_synchronize(sched);

    std::vector<float> res(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    ggml_backend_sched_free(sched);
    return res;
}

// Test 1 & 4: single AXIS_0 (K-split) matmul with GPU AllReduce via + zero_mirrored.
static bool test_single_axis0(
        const char * label,
        ggml_type w_type,
        int64_t K, int64_t K0, int64_t K1,
        int64_t M, int64_t T,
        ggml_backend_t be_1, ggml_backend_t be_2, ggml_backend_t be_cpu,
        SplitMap & sm, uint32_t seed) {
    GGML_ASSERT(K0 + K1 == K);
    const std::vector<uint8_t> w_bytes = synth_quant_weight(w_type, K, M, seed);
    const std::vector<float>   x_vals  = synth_f32((size_t) K * (size_t) T, 1.0f, seed + 1u);
    const std::vector<float>   z_vals((size_t) M * (size_t) T, 0.0f);

    auto run_one = [&](ggml_backend_t be) -> std::vector<float> {
        sm.entries.clear();
        sm.entries["w"] = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_0, K0, K1);
        sm.entries["x"] = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_0, K0, K1);
        sm.entries["z"] = make_mirrored();

        ggml_context * ctx_w = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * w = ggml_new_tensor_2d(ctx_w, w_type, K, M);
        ggml_tensor * x = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, T);
        ggml_tensor * z = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, M, T);
        ggml_set_name(w, "w");
        ggml_set_name(x, "x");
        ggml_set_name(z, "z");
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, be);
        GGML_ASSERT(buf_w != nullptr);
        GGML_ASSERT(w_bytes.size() == ggml_nbytes(w));
        ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());
        ggml_backend_tensor_set(x, x_vals.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(z, z_vals.data(), 0, ggml_nbytes(z));

        ggml_context * ctx_g = ggml_init({ 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_tensor * mm  = ggml_mul_mat(ctx_g, w, x);
        ggml_tensor * out = ggml_add(ctx_g, mm, z); // triggers GPU AllReduce on Meta
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        std::vector<float> res = run_backend_graph(be, be_cpu, gf, out);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
        return res;
    };

    const std::vector<float> y1 = run_one(be_1);
    const std::vector<float> y2 = run_one(be_2);
    const DiffStats st = compare_f32(y1, y2);
    std::printf("SINGLE %-22s type=%-6s K=%lld(%lld+%lld) M=%lld T=%lld | max_abs=%.3e rms=%.3e rel_rms=%.3e bitdiff=%llu\n",
                label, ggml_type_name(w_type), (long long) K, (long long) K0, (long long) K1,
                (long long) M, (long long) T, st.max_abs, st.rms, st.rel_rms, (unsigned long long) st.bitdiff);
    std::fflush(stdout);
    return st.rel_rms < 1e-4;
}

// Test 2: segmented AXIS_1 -> SiLU -> segmented AXIS_0 (exact GDN attn_gate -> ssm_out pattern).
static bool test_segmented_pair(
        const char * label,
        ggml_type w_type,
        int64_t n_embd, int64_t seg_dim, uint32_t nr, int64_t T,
        ggml_backend_t be_1, ggml_backend_t be_2, ggml_backend_t be_cpu,
        SplitMap & sm, uint32_t seed) {
    const int64_t mid = seg_dim * (int64_t) nr;
    const std::vector<uint8_t> wg_bytes = synth_quant_weight(w_type, n_embd, mid, seed);
    const std::vector<uint8_t> wo_bytes = synth_quant_weight(w_type, mid, n_embd, seed + 1u);
    const std::vector<float>   x_vals   = synth_f32((size_t) n_embd * (size_t) T, 1.0f, seed + 2u);
    const std::vector<float>   z_vals((size_t) n_embd * (size_t) T, 0.0f);

    auto run_one = [&](ggml_backend_t be) -> std::vector<float> {
        sm.entries.clear();
        sm.entries["x"]  = make_mirrored();
        sm.entries["wg"] = make_split_rep(GGML_BACKEND_SPLIT_AXIS_1, seg_dim / 2, seg_dim / 2, nr);
        sm.entries["wo"] = make_split_rep(GGML_BACKEND_SPLIT_AXIS_0, seg_dim / 2, seg_dim / 2, nr);
        sm.entries["z"]  = make_mirrored();

        ggml_context * ctx_w = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * x  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_embd, T);
        ggml_tensor * wg = ggml_new_tensor_2d(ctx_w, w_type, n_embd, mid);
        ggml_tensor * wo = ggml_new_tensor_2d(ctx_w, w_type, mid, n_embd);
        ggml_tensor * z  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_embd, T);
        ggml_set_name(x, "x");
        ggml_set_name(wg, "wg");
        ggml_set_name(wo, "wo");
        ggml_set_name(z, "z");
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, be);
        GGML_ASSERT(buf_w != nullptr);
        ggml_backend_tensor_set(x,  x_vals.data(),   0, ggml_nbytes(x));
        ggml_backend_tensor_set(wg, wg_bytes.data(), 0, wg_bytes.size());
        ggml_backend_tensor_set(wo, wo_bytes.data(), 0, wo_bytes.size());
        ggml_backend_tensor_set(z,  z_vals.data(),   0, ggml_nbytes(z));

        ggml_context * ctx_g = ggml_init({ 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_tensor * h   = ggml_silu(ctx_g, ggml_mul_mat(ctx_g, wg, x));
        ggml_tensor * out = ggml_add(ctx_g, ggml_mul_mat(ctx_g, wo, h), z);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        std::vector<float> res = run_backend_graph(be, be_cpu, gf, out);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
        return res;
    };

    const std::vector<float> y1 = run_one(be_1);
    const std::vector<float> y2 = run_one(be_2);
    const DiffStats st = compare_f32(y1, y2);
    std::printf("SEGMNT %-22s type=%-6s embd=%lld mid=%lld(nr=%u) T=%lld | max_abs=%.3e rms=%.3e rel_rms=%.3e bitdiff=%llu\n",
                label, ggml_type_name(w_type), (long long) n_embd, (long long) mid, nr, (long long) T,
                st.max_abs, st.rms, st.rel_rms, (unsigned long long) st.bitdiff);
    std::fflush(stdout);
    return st.rel_rms < 1e-4;
}

// Test 5: 64-layer synthetic 27B FFN stack + Q6_K LM head -> full logit KLD.
// Cycles 4 distinct FFN weight sets across 64 layers to keep VRAM < 1 GiB while
// running 64 RMS_NORMs, 64 SwiGLUs (prefill-glue eligible), 192 matmuls, and 64 AllReduces.
static bool test_ffn_stack_64l(
        const char * label,
        ggml_type w_type,
        int64_t K, int64_t FF, int64_t FF0, int64_t FF1, int64_t V, int64_t T,
        ggml_backend_t be_1, ggml_backend_t be_2, ggml_backend_t be_cpu,
        SplitMap & sm, uint32_t seed) {
    static constexpr int N_UNIQ = 4;
    static constexpr int N_LAYERS = 64;

    std::vector<std::vector<uint8_t>> wg_b(N_UNIQ), wu_b(N_UNIQ), wd_b(N_UNIQ);
    std::vector<std::vector<float>>   nw_b(N_UNIQ);
    for (int l = 0; l < N_UNIQ; ++l) {
        wg_b[l] = synth_quant_weight(w_type, K,  FF, seed + 10u * l + 1u);
        wu_b[l] = synth_quant_weight(w_type, K,  FF, seed + 10u * l + 2u);
        wd_b[l] = synth_quant_weight(w_type, FF, K,  seed + 10u * l + 3u);
        nw_b[l].assign((size_t) K, 1.0f);
    }
    const std::vector<uint8_t> head_b = synth_quant_weight(GGML_TYPE_Q6_K, K, V, seed + 900u);
    const std::vector<float>   out_nw((size_t) K, 1.0f);
    const std::vector<float>   x_vals = synth_f32((size_t) K * (size_t) T, 0.5f, seed + 999u);

    auto run_one = [&](ggml_backend_t be) -> std::vector<float> {
        sm.entries.clear();
        sm.entries["x_in"]   = make_mirrored();
        sm.entries["out_nw"] = make_mirrored();
        sm.entries["head_w"] = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, V / 2, V / 2);
        for (int l = 0; l < N_UNIQ; ++l) {
            sm.entries["nw_" + std::to_string(l)] = make_mirrored();
            sm.entries["wg_" + std::to_string(l)] = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, FF0, FF1);
            sm.entries["wu_" + std::to_string(l)] = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_1, FF0, FF1);
            sm.entries["wd_" + std::to_string(l)] = make_split_1seg(GGML_BACKEND_SPLIT_AXIS_0, FF0, FF1);
        }

        ggml_context * ctx_w = ggml_init({ 64 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * x_in   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, T);
        ggml_tensor * out_n  = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, K);
        ggml_tensor * head_w = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q6_K, K, V);
        ggml_set_name(x_in, "x_in");
        ggml_set_name(out_n, "out_nw");
        ggml_set_name(head_w, "head_w");

        ggml_tensor * nw[N_UNIQ], * wg[N_UNIQ], * wu[N_UNIQ], * wd[N_UNIQ];
        for (int l = 0; l < N_UNIQ; ++l) {
            nw[l] = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, K);
            wg[l] = ggml_new_tensor_2d(ctx_w, w_type, K, FF);
            wu[l] = ggml_new_tensor_2d(ctx_w, w_type, K, FF);
            wd[l] = ggml_new_tensor_2d(ctx_w, w_type, FF, K);
            ggml_set_name(nw[l], ("nw_" + std::to_string(l)).c_str());
            ggml_set_name(wg[l], ("wg_" + std::to_string(l)).c_str());
            ggml_set_name(wu[l], ("wu_" + std::to_string(l)).c_str());
            ggml_set_name(wd[l], ("wd_" + std::to_string(l)).c_str());
        }
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, be);
        GGML_ASSERT(buf_w != nullptr);
        ggml_backend_tensor_set(x_in,   x_vals.data(), 0, ggml_nbytes(x_in));
        ggml_backend_tensor_set(out_n,  out_nw.data(), 0, ggml_nbytes(out_n));
        ggml_backend_tensor_set(head_w, head_b.data(), 0, head_b.size());
        for (int l = 0; l < N_UNIQ; ++l) {
            ggml_backend_tensor_set(nw[l], nw_b[l].data(), 0, ggml_nbytes(nw[l]));
            ggml_backend_tensor_set(wg[l], wg_b[l].data(), 0, wg_b[l].size());
            ggml_backend_tensor_set(wu[l], wu_b[l].data(), 0, wu_b[l].size());
            ggml_backend_tensor_set(wd[l], wd_b[l].data(), 0, wd_b[l].size());
        }

        ggml_context * ctx_g = ggml_init({ 2048 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph_custom(ctx_g, 4096, false);
        ggml_tensor * h = x_in;
        for (int il = 0; il < N_LAYERS; ++il) {
            const int l = il % N_UNIQ;
            ggml_tensor * nrm  = ggml_mul(ctx_g, ggml_rms_norm(ctx_g, h, 1e-6f), nw[l]);
            ggml_tensor * gate = ggml_mul_mat(ctx_g, wg[l], nrm);
            ggml_tensor * up   = ggml_mul_mat(ctx_g, wu[l], nrm);
            ggml_tensor * act  = ggml_swiglu_split(ctx_g, gate, up);
            ggml_tensor * down = ggml_mul_mat(ctx_g, wd[l], act);
            // Scale residual contribution so 64 layers have realistic growth without damping drift.
            h = ggml_add(ctx_g, ggml_scale(ctx_g, down, 0.25f), h);
        }
        ggml_tensor * h_norm = ggml_mul(ctx_g, ggml_rms_norm(ctx_g, h, 1e-6f), out_n);
        // Scale logits to realistic LLM spread (sigma ~ 4) so a 27B-size logit drift fails KLD loudly.
        ggml_tensor * logits = ggml_scale(ctx_g, ggml_mul_mat(ctx_g, head_w, h_norm), 4.0f);
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);

        std::vector<float> res = run_backend_graph(be, be_cpu, gf, logits);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
        return res;
    };

    const std::vector<float> l1 = run_one(be_1);
    const std::vector<float> l2 = run_one(be_2);
    const DiffStats st = compare_f32(l1, l2);
    const KldStats  ks = compute_kld(l1, l2, V, T);
    double sum_sq = 0.0;
    for (float v : l1) {
        sum_sq += (double) v * (double) v;
    }
    const double logit_std = std::sqrt(sum_sq / (double) std::max<size_t>(1, l1.size()));
    std::printf("STACK64 %-21s type=%-6s T=%lld V=%lld std=%.2f | max_abs=%.3e rms=%.3e rel_rms=%.3e | mean_kld=%.7f max_kld=%.7f same_top=%.3f%%\n",
                label, ggml_type_name(w_type), (long long) T, (long long) V, logit_std,
                st.max_abs, st.rms, st.rel_rms, ks.mean_kld, ks.max_kld, ks.same_top);
    std::fflush(stdout);
    return st.rel_rms < 1e-4 && ks.mean_kld < 1e-4;
}

// Test 6: GDN conv + silu + view Q/K/V + V RMS_NORM + segmented AIT4 ssm_out (T=512).
// Exercises qwen35.cpp:1058-1160 view_offs scaling and {{2048,5}}/{{2048,3}} segmenting.
static bool test_gdn_conv_segmented(
        int64_t T,
        ggml_backend_t be_1, ggml_backend_t be_2, ggml_backend_t be_cpu,
        SplitMap & sm, uint32_t seed) {
    constexpr int64_t n_embd      = 5120;
    constexpr int64_t head_dim    = 128;
    constexpr int64_t n_k_heads   = 16;
    constexpr int64_t n_v_heads   = 48;
    constexpr int64_t key_dim     = head_dim * n_k_heads;   // 2048
    constexpr int64_t val_dim     = head_dim * n_v_heads;   // 6144
    constexpr int64_t conv_dim    = 2 * key_dim + val_dim;  // 10240
    constexpr int64_t d_conv      = 4;

    const std::vector<uint8_t> wqkv_b = synth_quant_weight(GGML_TYPE_AIT4, n_embd, conv_dim, seed + 1u);
    const std::vector<uint8_t> wout_b = synth_quant_weight(GGML_TYPE_AIT4, val_dim, n_embd, seed + 2u);
    const std::vector<float>   cw_b   = synth_f32((size_t) d_conv * (size_t) conv_dim, 0.25f, seed + 3u);
    const std::vector<float>   x_b    = synth_f32((size_t) n_embd * (size_t) T, 1.0f, seed + 4u);
    const std::vector<float>   rs_b   = synth_f32((size_t) (d_conv - 1) * (size_t) conv_dim, 0.5f, seed + 5u);
    const std::vector<float>   z_b((size_t) n_embd * (size_t) T, 0.0f);

    auto run_one = [&](ggml_backend_t be) -> std::vector<float> {
        sm.entries.clear();
        sm.entries["x"]    = make_mirrored();
        sm.entries["wqkv"] = make_split_rep(GGML_BACKEND_SPLIT_AXIS_1, key_dim / 2, key_dim / 2, 5);
        sm.entries["cw"]   = make_split_rep(GGML_BACKEND_SPLIT_AXIS_1, key_dim / 2, key_dim / 2, 5);
        sm.entries["rs"]   = make_split_rep(GGML_BACKEND_SPLIT_AXIS_1, key_dim / 2, key_dim / 2, 5);
        sm.entries["wout"] = make_split_rep(GGML_BACKEND_SPLIT_AXIS_0, key_dim / 2, key_dim / 2, 3);
        sm.entries["z"]    = make_mirrored();

        ggml_context * ctx_w = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * x    = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_embd, T);
        ggml_tensor * wqkv = ggml_new_tensor_2d(ctx_w, GGML_TYPE_AIT4, n_embd, conv_dim);
        ggml_tensor * cw   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, d_conv, conv_dim);
        ggml_tensor * rs   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, d_conv - 1, conv_dim);
        ggml_tensor * wout = ggml_new_tensor_2d(ctx_w, GGML_TYPE_AIT4, val_dim, n_embd);
        ggml_tensor * z    = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_embd, T);
        ggml_set_name(x, "x");
        ggml_set_name(wqkv, "wqkv");
        ggml_set_name(cw, "cw");
        ggml_set_name(rs, "rs");
        ggml_set_name(wout, "wout");
        ggml_set_name(z, "z");
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, be);
        GGML_ASSERT(buf_w != nullptr);
        ggml_backend_tensor_set(x,    x_b.data(),    0, ggml_nbytes(x));
        ggml_backend_tensor_set(wqkv, wqkv_b.data(), 0, wqkv_b.size());
        ggml_backend_tensor_set(cw,   cw_b.data(),   0, ggml_nbytes(cw));
        ggml_backend_tensor_set(rs,   rs_b.data(),   0, ggml_nbytes(rs));
        ggml_backend_tensor_set(wout, wout_b.data(), 0, wout_b.size());
        ggml_backend_tensor_set(z,    z_b.data(),    0, ggml_nbytes(z));

        ggml_context * ctx_g = ggml_init({ 128 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_tensor * qkv_proj = ggml_mul_mat(ctx_g, wqkv, x); // [conv_dim, T]
        ggml_tensor * conv_in  = ggml_concat(ctx_g, rs, ggml_transpose(ctx_g, qkv_proj), 0); // [T + 3, conv_dim]
        ggml_tensor * conv_out = ggml_silu(ctx_g, ggml_ssm_conv(ctx_g, conv_in, cw)); // [conv_dim, T]

        const size_t nb1 = ggml_row_size(conv_out->type, conv_dim);
        ggml_tensor * v_view = ggml_view_4d(ctx_g, conv_out, head_dim, n_v_heads, T, 1,
                ggml_row_size(conv_out->type, head_dim), nb1, nb1 * T,
                ggml_row_size(conv_out->type, 2 * key_dim));
        ggml_tensor * v_norm = ggml_rms_norm(ctx_g, ggml_cont(ctx_g, v_view), 1e-6f);
        ggml_tensor * v_flat = ggml_reshape_2d(ctx_g, v_norm, val_dim, T);
        ggml_tensor * out    = ggml_add(ctx_g, ggml_mul_mat(ctx_g, wout, v_flat), z);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        std::vector<float> res = run_backend_graph(be, be_cpu, gf, out);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
        return res;
    };

    const std::vector<float> y1 = run_one(be_1);
    const std::vector<float> y2 = run_one(be_2);
    const DiffStats st = compare_f32(y1, y2);
    std::printf("GDNBLK gdn_conv_view_ssm_out T=%lld | max_abs=%.3e rms=%.3e rel_rms=%.3e bitdiff=%llu\n",
                (long long) T, st.max_abs, st.rms, st.rel_rms, (unsigned long long) st.bitdiff);
    std::fflush(stdout);
    return st.rel_rms < 1e-4;
}

int main() {
    ggml_backend_load_all();
    std::vector<ggml_backend_dev_t> gpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpus.push_back(dev);
        }
    }
    if (gpus.size() < 2) {
        std::fprintf(stderr, "SKIP: need >= 2 GPU devices (found %zu)\n", gpus.size());
        return 77;
    }

    std::printf("INFO gpu0=%s gpu1=%s bf16_thresh=%s prefill_glu=%s prefill_norm=%s ait_mmq=%s ai4_ref=%s\n",
                ggml_backend_dev_name(gpus[0]),
                ggml_backend_dev_name(gpus[1]),
                std::getenv("GGML_CUDA_AR_BF16_THRESHOLD") ? std::getenv("GGML_CUDA_AR_BF16_THRESHOLD") : "(default)",
                std::getenv("GGML_CUDA_PREFILL_FUSE_GLU_ACTQ") ? std::getenv("GGML_CUDA_PREFILL_FUSE_GLU_ACTQ") : "(default)",
                std::getenv("GGML_CUDA_PREFILL_FUSE_NORM_ACTQ") ? std::getenv("GGML_CUDA_PREFILL_FUSE_NORM_ACTQ") : "(default)",
                std::getenv("GGML_CUDA_AIT_MMQ") ? std::getenv("GGML_CUDA_AIT_MMQ") : "(default)",
                std::getenv("GGML_CUDA_AI4_REF") ? std::getenv("GGML_CUDA_AI4_REF") : "(default)");
    std::fflush(stdout);

    SplitMap sm;
    ggml_backend_dev_t pair_devs[2] = { gpus[0], gpus[1] };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(pair_devs, 2, split_state_cb, &sm);
    GGML_ASSERT(meta_dev != nullptr);

    ggml_backend_t be_1   = ggml_backend_dev_init(gpus[0], nullptr);
    ggml_backend_t be_2   = ggml_backend_dev_init(meta_dev, nullptr);
    ggml_backend_t be_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(be_1 != nullptr && be_2 != nullptr && be_cpu != nullptr);

    bool ok = true;
    // 1) AIT4 K-split at 27B ffn_down shape (asymmetric 8192 + 9216), prefill T=512 and decode T=1.
    ok &= test_single_axis0("ait4_ffn_down_512",   GGML_TYPE_AIT4,   17408, 8192, 9216, 5120, 512, be_1, be_2, be_cpu, sm, 1001u);
    ok &= test_single_axis0("ait4_ffn_down_1",     GGML_TYPE_AIT4,   17408, 8192, 9216, 5120,   1, be_1, be_2, be_cpu, sm, 1002u);
    ok &= test_single_axis0("ait4_attn_out_512",   GGML_TYPE_AIT4,    6144, 3072, 3072, 5120, 512, be_1, be_2, be_cpu, sm, 1003u);

    // 2) AIT4 multi-segment AXIS_1 + AXIS_0 (exact GDN {{2048, 3}} pattern).
    ok &= test_segmented_pair("ait4_gdn_seg3_512", GGML_TYPE_AIT4, 5120, 2048, 3, 512, be_1, be_2, be_cpu, sm, 2001u);

    // 3) AIT4_U K-split (ffn_down 8192 + 9216) at T=512 and T=1.
    ok &= test_single_axis0("ait4u_ffn_down_512",  GGML_TYPE_AIT4_U, 17408, 8192, 9216, 5120, 512, be_1, be_2, be_cpu, sm, 3001u);
    ok &= test_single_axis0("ait4u_ffn_down_1",    GGML_TYPE_AIT4_U, 17408, 8192, 9216, 5120,   1, be_1, be_2, be_cpu, sm, 3002u);

    // 4) Non-AI4 types at 27B ffn_down shape (MMQ stream-K & cuBLAS K-split).
    ok &= test_single_axis0("q8_0_ffn_down_512",   GGML_TYPE_Q8_0,   17408, 8192, 9216, 5120, 512, be_1, be_2, be_cpu, sm, 4001u);
    ok &= test_single_axis0("q6_k_ffn_down_512",   GGML_TYPE_Q6_K,   17408, 8192, 9216, 5120, 512, be_1, be_2, be_cpu, sm, 4002u);
    ok &= test_single_axis0("f16_ffn_down_512",    GGML_TYPE_F16,    17408, 8192, 9216, 5120, 512, be_1, be_2, be_cpu, sm, 4003u);
    ok &= test_single_axis0("bf16_ffn_down_512",   GGML_TYPE_BF16,   17408, 8192, 9216, 5120, 512, be_1, be_2, be_cpu, sm, 4004u);

    // 5) 64-layer synthetic 27B FFN stack + Q6_K LM head -> full logit KLD at T=512.
    ok &= test_ffn_stack_64l("ffn64_ait4_512",     GGML_TYPE_AIT4,   5120, 17408, 8192, 9216, 16384, 512, be_1, be_2, be_cpu, sm, 5001u);
    ok &= test_ffn_stack_64l("ffn64_ait4u_512",    GGML_TYPE_AIT4_U, 5120, 17408, 8192, 9216, 16384, 512, be_1, be_2, be_cpu, sm, 5002u);

    // 6) GDN conv + silu + view_offs scaling + segmented AIT4 ssm_out at T=512.
    ok &= test_gdn_conv_segmented(512, be_1, be_2, be_cpu, sm, 6001u);

    ggml_backend_free(be_cpu);
    ggml_backend_free(be_2);
    ggml_backend_free(be_1);

    std::printf("SUMMARY status=%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
