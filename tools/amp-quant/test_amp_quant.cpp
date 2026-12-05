#include "amp_cal_cuda.h"
#include "amp_cal_format.h"
#include "amp_default_calib.h"
#include "amp_graph_inspect.h"
#include "amp_portability.h"

#include "ggml.h"

#ifdef GGML_USE_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static int g_failures = 0;

#define AMP_CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

static void test_sha256() {
    auto hash_str = [](const char * s) {
        amp::Sha256 h;
        h.update(s, std::strlen(s));
        return amp::Sha256::to_hex(h.finish());
    };
    AMP_CHECK(hash_str("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 empty");
    AMP_CHECK(hash_str("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
    AMP_CHECK(hash_str("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "sha256 2-block");
    printf("  [PASS] test_sha256\n");
}

static void test_default_corpus() {
    const std::string c1 = amp::build_default_calibration_corpus(65536);
    const std::string c2 = amp::build_default_calibration_corpus(65536);
    AMP_CHECK(c1.size() >= 65536, "corpus meets min_bytes");
    AMP_CHECK(c1 == c2, "corpus deterministic");
    AMP_CHECK(c1.find("SpscRingBuffer") != std::string::npos, "corpus contains code");
    AMP_CHECK(c1.find("<tool_call>") != std::string::npos, "corpus contains agentic tool call");
    AMP_CHECK(c1.find("Block Reverse Cholesky") != std::string::npos, "corpus contains math");
    printf("  [PASS] test_default_corpus (%zu bytes)\n", c1.size());
}

static void test_ampcal_roundtrip_and_moe_shrinkage() {
    const fs::path tmp_path = fs::temp_directory_path() / "test_amp_quant_rt.ampcal";
    std::error_code ec;
    fs::remove(tmp_path, ec);

    amp::AmpCalMetadata meta;
    meta.arch            = "qwen4exp";
    meta.model_file_size = 123456789ULL;
    meta.n_tokens_cal    = 4096ULL;
    meta.n_chunks        = 8u;
    meta.n_layers        = 2u;
    for (size_t i = 0; i < 32; ++i) meta.model_sha256[i] = (uint8_t) (i * 7 + 3);

    amp::AmpTensorRecord tr0;
    tr0.name = "blk.0.attn_q.weight"; tr0.ne[0] = 64; tr0.ne[1] = 128; tr0.ne[2] = 1; tr0.ne[3] = 1;
    tr0.layer_idx = 0; tr0.hess_group_id = 0; tr0.role_flags = amp::AMP_ROLE_ATTN;
    amp::AmpTensorRecord tr1;
    tr1.name = "blk.0.ffn_gate_exps.weight"; tr1.ne[0] = 64; tr1.ne[1] = 32; tr1.ne[2] = 4; tr1.ne[3] = 1;
    tr1.layer_idx = 0; tr1.hess_group_id = 1; tr1.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN; tr1.is_moe_3d = 1;
    amp::AmpTensorRecord tr2;
    tr2.name = "blk.0.ffn_down_exps.weight"; tr2.ne[0] = 32; tr2.ne[1] = 64; tr2.ne[2] = 4; tr2.ne[3] = 1;
    tr2.layer_idx = 0; tr2.hess_group_id = 2; tr2.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN; tr2.is_moe_3d = 1;
    meta.topology.tensors = { tr0, tr1, tr2 };

    amp::AmpProbeRecord pr;
    pr.tensor_name = "blk.0.attn_q.weight"; pr.probe_rel_mse = 0.015; pr.delta_kld = 0.0042; pr.probe_tokens = 512; pr.layer_idx = 0; pr.is_measured = 1;
    meta.probes.push_back(pr);

    // Group 0: dense FULL_TRIU K=64
    amp::AmpHessGroupData g0;
    g0.group_id = 0; g0.rep_name = tr0.name; g0.K = 64; g0.n_experts = 1; g0.kind = amp::AMP_HESS_FULL_TRIU; g0.shared_ntok = 4096.0;
    const size_t ntri64 = 64u * 65u / 2u;
    g0.shared_triu_f32.resize(ntri64, 0.0f);
    g0.diag_f64.resize(64, 0.0);
    {
        size_t pos = 0;
        for (int r = 0; r < 64; ++r) {
            for (int c = r; c < 64; ++c) {
                const float v = (r == c) ? (2.0f + 0.1f * (float) r) : (0.05f / (1.0f + (float) (c - r)));
                g0.shared_triu_f32[pos++] = v;
                if (r == c) g0.diag_f64[(size_t) r] = (double) v;
            }
        }
    }

    // Group 1: MoE SHARED_PLUS_DIAG K=64 E=4
    amp::AmpHessGroupData g1;
    g1.group_id = 1; g1.rep_name = tr1.name; g1.K = 64; g1.n_experts = 4; g1.kind = amp::AMP_HESS_MOE_SHARED_PLUS_DIAG; g1.shared_ntok = 4096.0;
    g1.shared_triu_f32 = g0.shared_triu_f32;
    g1.diag_f64.assign(4 * 64, 4.0);
    g1.expert_counts = { 1000u, 10u, 0u, 500u };

    // Group 2: MoE PER_EXPERT_FULL K=32 E=4
    amp::AmpHessGroupData g2;
    g2.group_id = 2; g2.rep_name = tr2.name; g2.K = 32; g2.n_experts = 4; g2.kind = amp::AMP_HESS_MOE_PER_EXPERT_FULL; g2.shared_ntok = 4096.0;
    const size_t ntri32 = 32u * 33u / 2u;
    g2.shared_triu_f32.assign(ntri32, 0.0f);
    g2.expert_triu_f32.assign(4 * ntri32, 0.0f);
    {
        size_t pos = 0;
        for (int r = 0; r < 32; ++r) {
            for (int c = r; c < 32; ++c) {
                g2.shared_triu_f32[pos] = (r == c) ? 1.0f : 0.0f;
                for (int e = 0; e < 4; ++e) {
                    g2.expert_triu_f32[(size_t) e * ntri32 + pos] = (r == c) ? (float) (2 + e) : 0.0f;
                }
                ++pos;
            }
        }
    }
    g2.expert_counts = { 3200u, 32u, 0u, 96u };

    std::string err;
    amp::AmpCalWriter writer;
    AMP_CHECK(writer.open(tmp_path.string(), meta, &err), "writer open");
    AMP_CHECK(writer.write_hess_group(g0, &err), "write g0");
    AMP_CHECK(writer.write_hess_group(g1, &err), "write g1");
    AMP_CHECK(writer.write_hess_group(g2, &err), "write g2");
    AMP_CHECK(writer.finalize(meta, &err), "writer finalize");

    amp::AmpCalReader reader;
    AMP_CHECK(reader.open(tmp_path.string(), &err), "reader open");
    AMP_CHECK(reader.meta().arch == "qwen4exp", "arch matches");
    AMP_CHECK(reader.meta().n_tokens_cal == 4096ULL, "n_tokens_cal matches");
    AMP_CHECK(reader.meta().probes.size() == 1 && std::abs(reader.meta().probes[0].delta_kld - 0.0042) < 1e-9, "probe roundtrip");
    AMP_CHECK(reader.find_group_for_tensor("blk.0.ffn_down_exps.weight") == 2u, "tensor->group lookup");

    amp::AmpHessGroupData rg2;
    AMP_CHECK(reader.load_hess_group(2u, rg2, &err), "random-access load g2");
    std::vector<double> H_cold, d_cold, H_hot, d_hot, H_zero, d_zero;
    AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(rg2, 0, H_hot, d_hot), "reconstruct hot expert");
    AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(rg2, 1, H_cold, d_cold), "reconstruct cold expert");
    AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(rg2, 2, H_zero, d_zero), "reconstruct zero-count expert");
    // Zero-count expert falls back strictly to pooled diagonal 1.0; cold expert (count=32, K=32 -> lam=0.5) blends 0.5*3.0 + 0.5*1.0 = 2.0.
    AMP_CHECK(std::abs(d_zero[0] - 1.0) < 1e-5, "zero-count expert uses pooled H");
    AMP_CHECK(std::abs(d_cold[0] - 2.0) < 1e-5, "cold expert empirical Bayes shrinkage exact");
    AMP_CHECK(d_hot[0] > 1.98 && d_hot[0] < 2.01, "hot expert near expert H");

    fs::remove(tmp_path, ec);
    printf("  [PASS] test_ampcal_roundtrip_and_moe_shrinkage\n");
}

static void test_graph_inspector_dag() {
    struct ggml_init_params params = { 64u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
    struct ggml_context * ctx = ggml_init(params);
    AMP_CHECK(ctx != nullptr, "ggml_init");

    const int64_t K = 64, N = 16, F = 128, E = 4;
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);

    // 1. Clean RMSNorm -> 3 linear consumers (attn_q, attn_k, attn_v) sharing src1!
    ggml_tensor * norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_set_name(norm_w, "blk.0.attn_norm.weight");
    ggml_tensor * x_n = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), norm_w);

    ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, K); ggml_set_name(wq, "blk.0.attn_q.weight");
    ggml_tensor * wk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, K); ggml_set_name(wk, "blk.0.attn_k.weight");
    ggml_tensor * wv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, K); ggml_set_name(wv, "blk.0.attn_v.weight");
    ggml_tensor * q = ggml_mul_mat(ctx, wq, x_n);
    ggml_tensor * k = ggml_mul_mat(ctx, wk, x_n);
    ggml_tensor * v = ggml_mul_mat(ctx, wv, x_n);

    // 2. Dirty RMSNorm with escaping residual ADD branch -> MUST be rejected (fail-closed)!
    ggml_tensor * bad_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_set_name(bad_norm, "blk.0.bad_norm.weight");
    ggml_tensor * bad_n = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), bad_norm);
    ggml_tensor * w_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, K); ggml_set_name(w_bad, "blk.0.bad_proj.weight");
    ggml_tensor * bad_mm = ggml_mul_mat(ctx, w_bad, bad_n);
    ggml_tensor * bad_res = ggml_add(ctx, bad_mm, bad_n); // bad_n escapes to ADD!

    // 3. Clean SwiGLU triplet (ffn_gate, ffn_up -> ffn_down, no bias)
    ggml_tensor * ffn_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_set_name(ffn_norm, "blk.0.ffn_norm.weight");
    ggml_tensor * ffn_in = ggml_mul(ctx, ggml_rms_norm(ctx, bad_res, 1e-6f), ffn_norm);
    ggml_tensor * wg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wg, "blk.0.ffn_gate.weight");
    ggml_tensor * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wu, "blk.0.ffn_up.weight");
    ggml_tensor * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, K); ggml_set_name(wd, "blk.0.ffn_down.weight");
    ggml_tensor * sw_mid = ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, wg, ffn_in)), ggml_mul_mat(ctx, wu, ffn_in));
    ggml_tensor * sw_out = ggml_mul_mat(ctx, wd, sw_mid);

    // 4. Biased SwiGLU triplet (must detect up_has_bias == 1!)
    ggml_tensor * wg1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wg1, "blk.1.ffn_gate.weight");
    ggml_tensor * wu1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wu1, "blk.1.ffn_up.weight");
    ggml_tensor * bu1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, F);    ggml_set_name(bu1, "blk.1.ffn_up.bias");
    ggml_tensor * wd1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, K); ggml_set_name(wd1, "blk.1.ffn_down.weight");
    ggml_tensor * up1_b = ggml_add(ctx, ggml_mul_mat(ctx, wu1, sw_out), bu1);
    ggml_tensor * sw1_out = ggml_mul_mat(ctx, wd1, ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, wg1, sw_out)), up1_b));

    // 5. Per-head GDN norm (head_dim=32 -> ssm_out K=128)
    ggml_tensor * ssm_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 4, N);
    ggml_tensor * ssm_nw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32); ggml_set_name(ssm_nw, "blk.0.ssm_norm.weight");
    ggml_tensor * ssm_n = ggml_mul(ctx, ggml_rms_norm(ctx, ssm_x, 1e-6f), ssm_nw);
    ggml_tensor * ssm_flat = ggml_reshape_2d(ctx, ssm_n, 128, N);
    ggml_tensor * w_ssm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, K); ggml_set_name(w_ssm, "blk.0.ssm_out.weight");
    ggml_tensor * ssm_out = ggml_mul_mat(ctx, w_ssm, ssm_flat);

    // 6. MoE MUL_MAT_ID
    ggml_tensor * w_exp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, F, E); ggml_set_name(w_exp, "blk.2.ffn_gate_exps.weight");
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, N);
    ggml_tensor * moe_in = ggml_reshape_3d(ctx, sw1_out, K, 1, N);
    ggml_tensor * moe_out = ggml_mul_mat_id(ctx, w_exp, moe_in, ids);

    // Tie all outputs into one graph
    ggml_tensor * sink = ggml_add(ctx, ggml_add(ctx, ggml_add(ctx, q, k), ggml_add(ctx, v, ssm_out)), sw1_out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, sink);
    ggml_build_forward_expand(gf, moe_out);

    amp::GraphInspector gi;
    gi.inspect_cgraph(gf);
    const amp::AmpTopology topo = gi.finalize();

    // Check shared-input dedup: attn_q, attn_k, attn_v MUST have the exact same hess_group_id!
    const auto & w2g = gi.weight_to_group();
    AMP_CHECK(w2g.count("blk.0.attn_q.weight") && w2g.count("blk.0.attn_k.weight") && w2g.count("blk.0.attn_v.weight"), "q/k/v found");
    AMP_CHECK(w2g.at("blk.0.attn_q.weight") == w2g.at("blk.0.attn_k.weight") &&
              w2g.at("blk.0.attn_q.weight") == w2g.at("blk.0.attn_v.weight"), "q/k/v deduplicated to 1 Hessian group");

    // Check PIS norms: attn_norm and ffn_norm MUST be accepted; bad_norm MUST be rejected!
    bool found_attn_pis = false, found_ffn_pis = false, found_bad_pis = false;
    for (const auto & pg : topo.pis_groups) {
        if (pg.norm_name == "blk.0.attn_norm.weight") found_attn_pis = (pg.consumer_names.size() == 3);
        if (pg.norm_name == "blk.0.ffn_norm.weight")  found_ffn_pis  = (pg.consumer_names.size() == 2);
        if (pg.norm_name == "blk.0.bad_norm.weight")  found_bad_pis  = true;
    }
    AMP_CHECK(found_attn_pis, "attn_norm PIS discovered with 3 consumers");
    AMP_CHECK(found_ffn_pis,  "ffn_norm PIS discovered with 2 consumers");
    AMP_CHECK(!found_bad_pis, "bad_norm with residual branch rejected (fail-closed)");

    // Check SwiGLU triplets: blk.0 clean (up_has_bias==0), blk.1 biased (up_has_bias==1)
    bool sw0_ok = false, sw1_ok = false;
    for (const auto & sw : topo.swiglu_triplets) {
        if (sw.down_name == "blk.0.ffn_down.weight") {
            sw0_ok = (sw.gate_name == "blk.0.ffn_gate.weight" && sw.up_name == "blk.0.ffn_up.weight" && sw.up_has_bias == 0);
        }
        if (sw.down_name == "blk.1.ffn_down.weight") {
            sw1_ok = (sw.gate_name == "blk.1.ffn_gate.weight" && sw.up_name == "blk.1.ffn_up.weight" && sw.up_has_bias == 1);
        }
    }
    AMP_CHECK(sw0_ok, "blk.0 SwiGLU triplet discovered (foldable)");
    AMP_CHECK(sw1_ok, "blk.1 biased SwiGLU triplet discovered (non-foldable, bit-paired)");

    // Check head-norm fold
    AMP_CHECK(topo.head_norm_folds.size() == 1 &&
              topo.head_norm_folds[0].norm_name == "blk.0.ssm_norm.weight" &&
              topo.head_norm_folds[0].consumer_name == "blk.0.ssm_out.weight" &&
              topo.head_norm_folds[0].head_dim == 32,
              "GDN ssm_norm head-norm fold discovered");

    // Check MoE 3D expert tensor discovered
    bool found_moe = false;
    for (const auto & tr : topo.tensors) {
        if (tr.name == "blk.2.ffn_gate_exps.weight") {
            found_moe = (tr.is_moe_3d == 1 && tr.ne[2] == E && (tr.role_flags & amp::AMP_ROLE_MOE_EXPERT));
        }
    }
    AMP_CHECK(found_moe, "MoE 3D expert tensor discovered");

    ggml_free(ctx);
    printf("  [PASS] test_graph_inspector_dag\n");
}

static void test_syrk_and_moe_math(bool cpu_only) {
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Dense SYRK (K=192, N_tok=64, padded lda=208)
    const int64_t K = 192, N = 64, lda = 208;
    std::vector<float> X((size_t) N * (size_t) lda, 0.0f);
    for (int64_t t = 0; t < N; ++t) {
        for (int64_t c = 0; c < K; ++c) {
            const float scale = (c == 17 || c == 141) ? 25.0f : 1.0f; // outlier channels
            X[(size_t) t * (size_t) lda + (size_t) c] = nd(rng) * scale;
        }
    }

    const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
    std::vector<double> H_cpu(n_tri, 0.0), d_cpu((size_t) K, 0.0);
    AMP_CHECK(amp::amp_cal_cpu_syrk_upper(X.data(), K, N, lda, H_cpu.data(), d_cpu.data(), 4), "cpu syrk");

    // Verify against direct scalar reference on sample entries
    double ref_0_17 = 0.0, ref_141_141 = 0.0;
    for (int64_t t = 0; t < N; ++t) {
        ref_0_17    += (double) X[(size_t) t * (size_t) lda + 0] * (double) X[(size_t) t * (size_t) lda + 17];
        ref_141_141 += (double) X[(size_t) t * (size_t) lda + 141] * (double) X[(size_t) t * (size_t) lda + 141];
    }
    AMP_CHECK(std::abs(H_cpu[17] - ref_0_17) < 1e-8, "cpu syrk offdiag exact");
    AMP_CHECK(std::abs(d_cpu[141] - ref_141_141) < 1e-8, "cpu syrk diag exact");

    // 2. MoE diag & small-K full CPU reference (E=8, top_k=2, K=64, N=32)
    const int64_t Km = 64, Nm = 32, Em = 8, topk = 2;
    std::vector<float> Xm((size_t) Nm * (size_t) topk * (size_t) Km);
    for (float & v : Xm) v = nd(rng);
    std::vector<int32_t> ids((size_t) Nm * (size_t) topk);
    for (int64_t t = 0; t < Nm; ++t) {
        ids[(size_t) t * 2 + 0] = (int32_t) ((t * 3 + 1) % Em);
        ids[(size_t) t * 2 + 1] = (int32_t) ((t * 5 + 2) % Em);
    }

    std::vector<double> m_diag_cpu((size_t) Em * (size_t) Km, 0.0);
    std::vector<uint64_t> m_cnt_cpu((size_t) Em, 0u);
    AMP_CHECK(amp::amp_cal_cpu_moe_diag(
        Xm.data(), ids.data(), Km, topk, Km, topk * Km, topk, Nm, topk, Em,
        m_diag_cpu.data(), m_cnt_cpu.data()), "cpu moe diag");

    const size_t n_trim = (size_t) Km * (size_t) (Km + 1) / 2u;
    std::vector<double> m_pool_cpu(n_trim, 0.0), m_exp_cpu((size_t) Em * n_trim, 0.0);
    std::vector<uint64_t> m_cnt2_cpu((size_t) Em, 0u);
    AMP_CHECK(amp::amp_cal_cpu_moe_small_k_full(
        Xm.data(), ids.data(), Km, topk, Km, topk * Km, topk, Nm, topk, Em,
        m_pool_cpu.data(), m_exp_cpu.data(), m_cnt2_cpu.data()), "cpu moe small_k full");
    AMP_CHECK(m_cnt_cpu == m_cnt2_cpu, "cpu moe counts match");

#ifdef GGML_USE_CUDA
    if (!cpu_only) {
        amp::AmpCalCudaCtx cu;
        std::string cu_err;
        if (cu.init(-1, &cu_err)) {
            // Test BOTH un-tiled (host X) AND multi-tile (device X with tile_size_override=64 on K=192)!
            std::vector<double> H_gpu_tiled(n_tri, 0.0), d_gpu_tiled((size_t) K, 0.0);
            float * d_X = nullptr;
            AMP_CHECK(cudaMalloc(&d_X, X.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_X");
            AMP_CHECK(cudaMemcpy(d_X, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D d_X");
            AMP_CHECK(cu.accumulate_syrk_upper(d_X, true, K, N, lda, H_gpu_tiled.data(), d_gpu_tiled.data(), /*tile=*/64),
                      "gpu tiled syrk");
            cudaFree(d_X);

            double max_rel = 0.0;
            for (size_t i = 0; i < n_tri; ++i) {
                const double denom = std::max(1.0, std::abs(H_cpu[i]));
                max_rel = std::max(max_rel, std::abs(H_cpu[i] - H_gpu_tiled[i]) / denom);
            }
            AMP_CHECK(max_rel < 1e-5, "gpu tiled syrk matches cpu fp64 (< 1e-5)");

            // GPU MoE diag parity
            std::vector<double> m_diag_gpu((size_t) Em * (size_t) Km, 0.0);
            std::vector<uint64_t> m_cnt_gpu((size_t) Em, 0u);
            AMP_CHECK(cu.accumulate_moe_diag(
                Xm.data(), false, ids.data(), false, Km, topk, Km, topk * Km, topk, Nm, topk, Em,
                m_diag_gpu.data(), m_cnt_gpu.data()), "gpu moe diag");
            AMP_CHECK(m_cnt_gpu == m_cnt_cpu, "gpu moe diag counts exact");
            double max_d_rel = 0.0;
            for (size_t i = 0; i < m_diag_cpu.size(); ++i) {
                max_d_rel = std::max(max_d_rel, std::abs(m_diag_cpu[i] - m_diag_gpu[i]) / std::max(1.0, std::abs(m_diag_cpu[i])));
            }
            AMP_CHECK(max_d_rel < 1e-5, "gpu moe diag matches cpu (< 1e-5)");

            // GPU MoE small-K full parity (on device pointers!)
            float * d_Xm = nullptr;
            int32_t * d_ids = nullptr;
            AMP_CHECK(cudaMalloc(&d_Xm, Xm.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_Xm");
            AMP_CHECK(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)) == cudaSuccess, "cudaMalloc d_ids");
            AMP_CHECK(cudaMemcpy(d_Xm, Xm.data(), Xm.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D d_Xm");
            AMP_CHECK(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "H2D d_ids");

            std::vector<double> m_pool_gpu(n_trim, 0.0), m_exp_gpu((size_t) Em * n_trim, 0.0);
            std::vector<uint64_t> m_cnt2_gpu((size_t) Em, 0u);
            AMP_CHECK(cu.accumulate_moe_small_k_full(
                d_Xm, true, d_ids, true, Km, topk, Km, topk * Km, topk, Nm, topk, Em,
                m_pool_gpu.data(), m_exp_gpu.data(), m_cnt2_gpu.data()), "gpu moe small_k full");
            cudaFree(d_Xm);
            cudaFree(d_ids);

            double max_e_rel = 0.0;
            for (size_t i = 0; i < m_exp_cpu.size(); ++i) {
                max_e_rel = std::max(max_e_rel, std::abs(m_exp_cpu[i] - m_exp_gpu[i]) / std::max(1.0, std::abs(m_exp_cpu[i])));
            }
            AMP_CHECK(m_cnt2_gpu == m_cnt2_cpu && max_e_rel < 1e-5, "gpu moe small_k full matches cpu (< 1e-5)");
            printf("  [PASS] test_syrk_and_moe_math (CPU + CUDA tiled/MoE parity: max_rel=%.2e)\n", std::max(max_rel, max_e_rel));
            return;
        } else {
            printf("  [INFO] CUDA init skipped (%s), verified CPU path only\n", cu_err.c_str());
        }
    }
#else
    (void) cpu_only;
#endif
    printf("  [PASS] test_syrk_and_moe_math (CPU-only)\n");
}

int main(int argc, char ** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--cpu-only") cpu_only = true;
    }

    printf("=== test-amp-quant (mode=%s) ===\n", cpu_only ? "cpu-only" : "cpu+cuda");
    test_sha256();
    test_default_corpus();
    test_ampcal_roundtrip_and_moe_shrinkage();
    test_graph_inspector_dag();
    test_syrk_and_moe_math(cpu_only);

    if (g_failures == 0) {
        printf("=== ALL TESTS PASSED ===\n");
        return 0;
    }
    fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
    return 1;
}
