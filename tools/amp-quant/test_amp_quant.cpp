#include "ai4_v3_encode.h"
#include "ait5v_encode.h"
#include "amp_cal_cuda.h"
#include "amp_cal_engine.h"
#include "amp_cal_format.h"
#ifdef GGML_USE_CUDA
#include "s4g64_gptq_cuda.h"
#include "../ggml/src/ggml-s4g64-impl.h"
#endif
#include "amp_default_calib.h"
#include "amp_encode_provenance.h"
#include "amp_floor_meter.h"
#include "amp_global_alloc.h"
#include "amp_hilo.h"
#include "../../src/llama-hilo.h"
#include "amp_fold.h"
#include "amp_graph_inspect.h"
#include "amp_kl_polish.h"
#include "amp_m5_alloc.h"
#include "amp_m5_tiers.h"
#include "amp_mckp_alloc.h"
#include "amp_portability.h"
#include "amp_tmask.h"
#include "amp_tui.h"
#include "amp_yaqa.h"
#include "kld-topk.h"

#include "common.h"
#include "ggml-ai4-decode.h"
#include "ggml-ait5v.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#ifdef GGML_USE_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

// cmd.exe strips the first and last quote of a command line that starts with a quoted path: wrap the whole line once more.
static int run_cmd(const char * cmd) {
#if defined(_WIN32)
    return std::system((std::string("\"") + cmd + "\"").c_str());
#else
    return std::system(cmd);
#endif
}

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
    AMP_CHECK(amp::fnv1a_64_str("") == 0xcbf29ce484222325ULL, "fnv1a empty");
    AMP_CHECK(amp::fnv1a_64_str("foobar") == 0x85944171f73967e8ULL, "fnv1a foobar");

    amp::PortableRng r1(12345ULL), r2(12345ULL);
    double sum = 0.0, sum2 = 0.0;
    bool bit_exact = true;
    for (int i = 0; i < 4096; ++i) {
        const float a = r1.next_normal_f32();
        const float b = r2.next_normal_f32();
        if (a != b || !std::isfinite(a)) bit_exact = false;
        sum  += (double) a;
        sum2 += (double) a * (double) a;
    }
    const double mean = sum / 4096.0;
    const double var  = sum2 / 4096.0 - mean * mean;
    AMP_CHECK(bit_exact && std::abs(mean) < 0.08 && var > 0.85 && var < 1.15, "PortableRng deterministic N(0,1)");
    printf("  [PASS] test_sha256 + fnv1a + PortableRng\n");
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

    amp::AmpHessGroupData g1;
    g1.group_id = 1; g1.rep_name = tr1.name; g1.K = 64; g1.n_experts = 4; g1.kind = amp::AMP_HESS_MOE_SHARED_PLUS_DIAG; g1.shared_ntok = 4096.0;
    g1.shared_triu_f32 = g0.shared_triu_f32;
    g1.diag_f64.assign(4 * 64, 4.0);
    g1.expert_counts = { 1000u, 10u, 0u, 500u };

    amp::AmpHessGroupData g2;
    g2.group_id = 2; g2.rep_name = tr2.name; g2.K = 32; g2.n_experts = 4; g2.kind = amp::AMP_HESS_MOE_PER_EXPERT_FULL; g2.shared_ntok = 4096.0;
    const size_t ntri32 = 32u * 33u / 2u;
    g2.shared_triu_f32.assign(ntri32, 0.0f);
    g2.expert_triu_f32.assign(4 * ntri32, 0.0f);
    {
        size_t pos = 0;
        for (int r = 0; r < 32; ++r) {
            for (int c = r; c < 32; ++c) {
                g2.shared_triu_f32[pos] = (r == c) ? 1.0f : 0.75f; // Big non-zero cross-expert off-diagonal MUST NOT leak into unaligned ffn_down_exps!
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

    amp::AmpHessGroupData rg1, rg2;
    AMP_CHECK(reader.load_hess_group(1u, rg1, &err), "random-access load g1");
    AMP_CHECK(reader.load_hess_group(2u, rg2, &err), "random-access load g2");
    std::vector<double> H_cold, d_cold, H_hot, d_hot, H_zero, d_zero;
    AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(rg2, 0, H_hot, d_hot), "reconstruct hot expert");
    AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(rg2, 1, H_cold, d_cold), "reconstruct cold expert");
    AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(rg2, 2, H_zero, d_zero), "reconstruct zero-count expert");
    AMP_CHECK(std::abs(d_zero[0] - 1.0) < 1e-5, "zero-count ffn_down_exps uses pooled scalar mean");
    AMP_CHECK(std::abs(H_zero[0 * 32 + 1]) < 1e-12 && std::abs(H_cold[0 * 32 + 1]) < 1e-12,
              "unaligned ffn_down_exps shrinks toward isotropic diagonal with ZERO cross-expert H_pool off-diagonal leakage");
    const double expect_d1_iso = 0.5 * 3.0 + 0.5 * ((32.0 * 3.0 + 64.0 * 1.0) / 96.0);
    AMP_CHECK(std::abs(d_cold[0] - expect_d1_iso) < 1e-5, "cold unaligned ffn_down_exps empirical Bayes isotropic shrinkage exact");
    AMP_CHECK(d_hot[0] > 1.98 && d_hot[0] < 2.02, "hot expert near expert H");

    // Aligned ffn_gate_exps still pools H_pool correlations; corrupted SHARED_PLUS_DIAG ffn_down_exps refuses H_pool!
    std::vector<double> H_al_cold, d_al_cold, H_bad_dn, d_bad_dn;
    AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(rg1, 1, H_al_cold, d_al_cold), "reconstruct aligned ffn_gate_exps cold");
    AMP_CHECK(H_al_cold.size() == 64u * 64u && std::abs(H_al_cold[0 * 64 + 1]) > 1e-3,
              "aligned ffn_gate_exps retains pooled cross-expert correlation");
    amp::AmpHessGroupData bad_dn = rg1;
    bad_dn.rep_name = "blk.0.ffn_down_exps.weight";
    AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(bad_dn, 1, H_bad_dn, d_bad_dn), "legacy mis-tagged ffn_down_exps recovers safely");
    AMP_CHECK(H_bad_dn.empty() && d_bad_dn.size() == 64u && d_bad_dn[0] > 0.0,
              "legacy SHARED_PLUS_DIAG ffn_down_exps drops cross-expert H_pool & returns valid diagonal");

    // DIAG_ONLY zero-count expert falls back cleanly to non-zero pooled mean (not 0.0)
    amp::AmpHessGroupData g_diag;
    g_diag.group_id = 3; g_diag.rep_name = "blk.0.ffn_down_exps.weight";
    g_diag.K = 32; g_diag.n_experts = 2; g_diag.kind = amp::AMP_HESS_DIAG_ONLY;
    g_diag.diag_f64.assign(64u, 0.0);
    for (int c = 0; c < 32; ++c) g_diag.diag_f64[(size_t) c] = 2.5;
    g_diag.expert_counts = { 128u, 0u };
    std::vector<double> d_only_zero;
    AMP_CHECK(amp::AmpCalReader::reconstruct_slice_diag(g_diag, 1, d_only_zero) && d_only_zero.size() == 32u &&
              std::abs(d_only_zero[0] - 2.5) < 1e-6,
              "DIAG_ONLY cold zero-count expert falls back to pooled scalar diag (non-zero)");

    // B6 corruption check 1: flip 1 byte inside group 0 payload (at offset 192, after 128B fixed header) ->
    // open() succeeds, group 2 still loads cleanly, group 0 MUST fail SHA-256!
    {
        std::fstream cf(tmp_path, std::ios::binary | std::ios::in | std::ios::out);
        const std::streamoff payload_off = 192;
        cf.seekg(payload_off, std::ios::beg);
        char byte = 0;
        cf.read(&byte, 1);
        byte ^= 0x5A;
        cf.seekp(payload_off, std::ios::beg);
        cf.write(&byte, 1);
        cf.close();

        amp::AmpCalReader bad_reader;
        std::string berr;
        AMP_CHECK(bad_reader.open(tmp_path.string(), &berr), "corrupt group-0 payload header/TOC still opens");
        amp::AmpHessGroupData bad_g0, ok_g2;
        AMP_CHECK(!bad_reader.load_hess_group(0u, bad_g0, &berr), "B6 SHA-256 rejects corrupted group 0 payload");
        AMP_CHECK(bad_reader.load_hess_group(2u, ok_g2, &berr), "B6 untouched group 2 still loads cleanly");
    }

    // B6 corruption check 2: flip 1 byte inside tail TOC -> open() MUST fail meta_toc_sha256!
    {
        std::fstream cf(tmp_path, std::ios::binary | std::ios::in | std::ios::out);
        cf.seekg(0, std::ios::end);
        const std::streamoff toc_off = static_cast<std::streamoff>(cf.tellg()) - 16;
        cf.seekg(toc_off, std::ios::beg);
        char byte = 0;
        cf.read(&byte, 1);
        byte ^= 0xFF;
        cf.seekp(toc_off, std::ios::beg);
        cf.write(&byte, 1);
        cf.close();

        amp::AmpCalReader bad_meta_reader;
        std::string berr;
        AMP_CHECK(!bad_meta_reader.open(tmp_path.string(), &berr), "B6 SHA-256 rejects corrupted metadata/TOC");
    }

    fs::remove(tmp_path, ec);
    printf("  [PASS] test_ampcal_roundtrip_and_moe_shrinkage (+ B6 tamper detection)\n");
}

static void test_graph_inspector_dag() {
    struct ggml_init_params params = { 64u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
    struct ggml_context * ctx = ggml_init(params);
    AMP_CHECK(ctx != nullptr, "ggml_init");

    const int64_t K = 64, N = 16, F = 128, E = 4;
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);

    ggml_tensor * norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_set_name(norm_w, "blk.0.attn_norm.weight");
    ggml_tensor * x_n = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), norm_w);

    ggml_tensor * wq = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, K); ggml_set_name(wq, "blk.0.attn_q.weight");
    ggml_tensor * wk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, K); ggml_set_name(wk, "blk.0.attn_k.weight");
    ggml_tensor * wv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, K); ggml_set_name(wv, "blk.0.attn_v.weight");
    ggml_tensor * q = ggml_mul_mat(ctx, wq, x_n);
    ggml_tensor * k = ggml_mul_mat(ctx, wk, x_n);
    ggml_tensor * v = ggml_mul_mat(ctx, wv, x_n);

    ggml_tensor * bad_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_set_name(bad_norm, "blk.0.bad_norm.weight");
    ggml_tensor * bad_n = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), bad_norm);
    ggml_tensor * w_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, K); ggml_set_name(w_bad, "blk.0.bad_proj.weight");
    ggml_tensor * bad_mm = ggml_mul_mat(ctx, w_bad, bad_n);
    ggml_tensor * bad_res = ggml_add(ctx, bad_mm, bad_n);

    ggml_tensor * ffn_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
    ggml_set_name(ffn_norm, "blk.0.ffn_norm.weight");
    ggml_tensor * ffn_in = ggml_mul(ctx, ggml_rms_norm(ctx, bad_res, 1e-6f), ffn_norm);
    ggml_tensor * wg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wg, "blk.0.ffn_gate.weight");
    ggml_tensor * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wu, "blk.0.ffn_up.weight");
    ggml_tensor * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, K); ggml_set_name(wd, "blk.0.ffn_down.weight");
    ggml_tensor * sw_mid = ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, wg, ffn_in)), ggml_mul_mat(ctx, wu, ffn_in));
    ggml_tensor * sw_out = ggml_mul_mat(ctx, wd, sw_mid);

    ggml_tensor * wg1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wg1, "blk.1.ffn_gate.weight");
    ggml_tensor * wu1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wu1, "blk.1.ffn_up.weight");
    ggml_tensor * bu1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, F);    ggml_set_name(bu1, "blk.1.ffn_up.bias");
    ggml_tensor * wd1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, K); ggml_set_name(wd1, "blk.1.ffn_down.weight");
    ggml_tensor * up1_b = ggml_add(ctx, ggml_mul_mat(ctx, wu1, sw_out), bu1);
    ggml_tensor * sw1_out = ggml_mul_mat(ctx, wd1, ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, wg1, sw_out)), up1_b));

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

    // 7. Tied embedding head: output_norm -> MUL_MAT(token_embd.weight) while GET_ROWS also reads token_embd.weight -> MUST be rejected!
    ggml_tensor * tok_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 128); ggml_set_name(tok_embd, "token_embd.weight");
    ggml_tensor * tok_ids  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
    ggml_tensor * emb_rows = ggml_get_rows(ctx, tok_embd, tok_ids);
    ggml_tensor * out_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K); ggml_set_name(out_norm, "output_norm.weight");
    ggml_tensor * out_n    = ggml_mul(ctx, ggml_rms_norm(ctx, emb_rows, 1e-6f), out_norm);
    ggml_tensor * logits   = ggml_mul_mat(ctx, tok_embd, out_n);

    // 8. B5 shared norm weight across 2 sites (looped model): site 1 clean, site 2 escapes to ADD -> MUST blacklist globally!
    ggml_tensor * sh_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K); ggml_set_name(sh_norm, "blk.9.shared_norm.weight");
    ggml_tensor * sh_w1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, K); ggml_set_name(sh_w1, "blk.9.p1.weight");
    ggml_tensor * sh_w2   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, K); ggml_set_name(sh_w2, "blk.9.p2.weight");
    ggml_tensor * sh_n1   = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), sh_norm);
    ggml_tensor * sh_o1   = ggml_mul_mat(ctx, sh_w1, sh_n1);
    ggml_tensor * sh_n2   = ggml_mul(ctx, ggml_rms_norm(ctx, sh_o1, 1e-6f), sh_norm);
    ggml_tensor * sh_o2   = ggml_add(ctx, ggml_mul_mat(ctx, sh_w2, sh_n2), sh_n2);

    // 9. B5 non-linear GLU (SWIGLU_OAI) -> paired, NOT algebraically folded (up_has_bias == 1)!
    ggml_tensor * wgo = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wgo, "blk.3.ffn_gate.weight");
    ggml_tensor * wuo = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wuo, "blk.3.ffn_up.weight");
    ggml_tensor * wdo = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, K); ggml_set_name(wdo, "blk.3.ffn_down.weight");
    ggml_tensor * oai_mid = ggml_swiglu_oai(ctx, ggml_mul_mat(ctx, wgo, sh_o2), ggml_mul_mat(ctx, wuo, sh_o2), 1.702f, 7.0f);
    ggml_tensor * oai_out = ggml_mul_mat(ctx, wdo, oai_mid);

    // 10. Looped SwiGLU (pass 1 clean, pass 2 adds LoRA delta to `up` output) -> MUST NOT fold (up_has_bias == 1)!
    ggml_tensor * wgl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wgl, "blk.10.ffn_gate.weight");
    ggml_tensor * wul = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wul, "blk.10.ffn_up.weight");
    ggml_tensor * wdl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, K); ggml_set_name(wdl, "blk.10.ffn_down.weight");
    ggml_tensor * lora_d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, N);
    // Loop pass 1: clean
    ggml_tensor * lp1 = ggml_mul_mat(ctx, wdl, ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, wgl, oai_out)), ggml_mul_mat(ctx, wul, oai_out)));
    // Loop pass 2: adds LoRA delta to up output before multiplying -> breaks algebraic scale invariance!
    ggml_tensor * lp2_up = ggml_add(ctx, ggml_mul_mat(ctx, wul, lp1), lora_d);
    ggml_tensor * lp2 = ggml_mul_mat(ctx, wdl, ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, wgl, lp1)), lp2_up));

    // 11. Looped PIS consumer weight used BOTH after norm AND directly on raw x -> MUST NOT fold PIS!
    ggml_tensor * lp_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K); ggml_set_name(lp_norm, "blk.11.attn_norm.weight");
    ggml_tensor * lp_wq   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, K); ggml_set_name(lp_wq, "blk.11.attn_q.weight");
    ggml_tensor * lp_q1   = ggml_mul_mat(ctx, lp_wq, ggml_mul(ctx, ggml_rms_norm(ctx, lp2, 1e-6f), lp_norm));
    ggml_tensor * lp_q2   = ggml_mul_mat(ctx, lp_wq, lp2); // direct use without lp_norm!

    ggml_tensor * sink = ggml_add(ctx, ggml_add(ctx, ggml_add(ctx, q, k), ggml_add(ctx, v, ssm_out)),
                                  ggml_add(ctx, sw1_out, ggml_add(ctx, lp_q1, lp_q2)));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, sink);
    ggml_build_forward_expand(gf, moe_out);
    ggml_build_forward_expand(gf, logits);

    amp::GraphInspector gi;
    gi.reset(/*require_weights_buffer=*/false); // synthetic no_alloc graph test
    gi.inspect_cgraph(gf);
    const amp::AmpTopology topo = gi.finalize();

    const auto & w2g = gi.weight_to_group();
    AMP_CHECK(w2g.at("blk.0.attn_q.weight") == w2g.at("blk.0.attn_k.weight") &&
              w2g.at("blk.0.attn_q.weight") == w2g.at("blk.0.attn_v.weight"), "q/k/v deduplicated to 1 Hessian group");

    bool found_attn_pis = false, found_ffn_pis = false, found_bad_pis = false, found_tied_out_pis = false;
    bool found_shared_pis = false, found_looped_pis = false;
    for (const auto & pg : topo.pis_groups) {
        if (pg.norm_name == "blk.0.attn_norm.weight") found_attn_pis = (pg.consumer_names.size() == 3);
        if (pg.norm_name == "blk.0.ffn_norm.weight")  found_ffn_pis  = (pg.consumer_names.size() == 2);
        if (pg.norm_name == "blk.0.bad_norm.weight")  found_bad_pis  = true;
        if (pg.norm_name == "output_norm.weight")     found_tied_out_pis = true;
        if (pg.norm_name == "blk.9.shared_norm.weight") found_shared_pis = true;
        if (pg.norm_name == "blk.11.attn_norm.weight")  found_looped_pis = true;
    }
    AMP_CHECK(found_attn_pis && found_ffn_pis && !found_bad_pis && !found_tied_out_pis && !found_shared_pis && !found_looped_pis,
              "fail-closed PIS discovery (incl. tied-embedding, shared-norm, and looped consumer)");

    bool sw0_ok = false, sw1_ok = false, sw3_oai_ok = false, sw10_loop_ok = false;
    for (const auto & sw : topo.swiglu_triplets) {
        if (sw.down_name == "blk.0.ffn_down.weight")  sw0_ok = (sw.up_has_bias == 0);
        if (sw.down_name == "blk.1.ffn_down.weight")  sw1_ok = (sw.up_has_bias == 1);
        if (sw.down_name == "blk.3.ffn_down.weight")  sw3_oai_ok = (sw.up_has_bias == 1);
        if (sw.down_name == "blk.10.ffn_down.weight") sw10_loop_ok = (sw.up_has_bias == 1);
    }
    AMP_CHECK(sw0_ok && sw1_ok && sw3_oai_ok && sw10_loop_ok,
              "SwiGLU clean vs biased vs SWIGLU_OAI vs looped LoRA aggregation");
    AMP_CHECK(topo.head_norm_folds.size() == 1 && topo.head_norm_folds[0].head_dim == 32, "head-norm fold discovered");

    // 12. Non-WEIGHTS buffer leaf (KV/compute) AND WEIGHTS-tagged moe_cache.* bank MUST BOTH be rejected!
    {
        struct ggml_init_params p2 = { 16u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
        struct ggml_context * c2 = ggml_init(p2);
        ggml_tensor * kv_leaf   = ggml_new_tensor_2d(c2, GGML_TYPE_F32, 32, 32); ggml_set_name(kv_leaf, "cache_k_l0");
        ggml_tensor * w_real    = ggml_new_tensor_2d(c2, GGML_TYPE_F32, 32, 32); ggml_set_name(w_real, "blk.0.attn_q.weight");
        ggml_tensor * w_exps    = ggml_new_tensor_3d(c2, GGML_TYPE_F32, 32, 32, 4); ggml_set_name(w_exps, "blk.0.ffn_gate_exps.weight");
        ggml_tensor * moe_cache = ggml_new_tensor_3d(c2, GGML_TYPE_F32, 32, 32, 4); ggml_set_name(moe_cache, "moe_cache.0.blk.0.ffn_gate_exps.weight");
        ggml_tensor * act_in    = ggml_new_tensor_2d(c2, GGML_TYPE_F32, 32, 8);
        ggml_tensor * act_moe   = ggml_new_tensor_3d(c2, GGML_TYPE_F32, 32, 1, 8);
        ggml_tensor * ids_t     = ggml_new_tensor_2d(c2, GGML_TYPE_I32, 2, 8);
        ggml_backend_buffer_t b_comp = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 65536);
        ggml_backend_buffer_t b_wght = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 65536);
        ggml_backend_buffer_set_usage(b_comp, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        ggml_backend_buffer_set_usage(b_wght, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        kv_leaf->buffer   = b_comp;
        w_real->buffer    = b_wght;
        w_exps->buffer    = b_wght;
        moe_cache->buffer = b_wght; // moe_cache banks sit in WEIGHTS-tagged buffers in llama.cpp!
        act_in->buffer    = b_comp;
        act_moe->buffer   = b_comp;
        ids_t->buffer     = b_comp;

        ggml_tensor * mm_kv  = ggml_mul_mat(c2, kv_leaf, act_in);
        ggml_tensor * mm_w   = ggml_mul_mat(c2, w_real, act_in);
        ggml_tensor * mm_exp = ggml_mul_mat_id(c2, w_exps, act_moe, ids_t);
        ggml_tensor * mm_mc  = ggml_mul_mat_id(c2, moe_cache, act_moe, ids_t);
        ggml_cgraph * g2 = ggml_new_graph(c2);
        ggml_build_forward_expand(g2, ggml_add(c2, mm_kv, mm_w));
        ggml_build_forward_expand(g2, mm_exp);
        ggml_build_forward_expand(g2, mm_mc);

        amp::GraphInspector gi2;
        gi2.reset(/*require_weights_buffer=*/true);
        gi2.set_allowed_weight_names({ "blk.0.attn_q.weight", "blk.0.ffn_gate_exps.weight" });
        gi2.inspect_cgraph(g2);
        const amp::AmpTopology topo2 = gi2.finalize();
        bool saw_q = false, saw_exp = false, saw_cache = false, saw_kv = false;
        for (const auto & tr : topo2.tensors) {
            if (tr.name == "blk.0.attn_q.weight") saw_q = true;
            if (tr.name == "blk.0.ffn_gate_exps.weight") saw_exp = true;
            if (tr.name.find("moe_cache") != std::string::npos) saw_cache = true;
            if (tr.name.find("cache_k") != std::string::npos) saw_kv = true;
        }
        AMP_CHECK(saw_q && saw_exp && !saw_cache && !saw_kv && topo2.tensors.size() == 2,
                  "admits real _exps & rejects KV/compute + WEIGHTS-tagged moe_cache.* banks");
        ggml_backend_buffer_free(b_comp);
        ggml_backend_buffer_free(b_wght);
        ggml_free(c2);
    }

    // 13. Deep looped-graph stress test (20,000-node chain -> verifies iterative observe_node never overflows stack!).
    {
        constexpr int kDepth = 20000;
        struct ggml_init_params p3 = { 64u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
        struct ggml_context * c3 = ggml_init(p3);
        ggml_tensor * w_deep = ggml_new_tensor_2d(c3, GGML_TYPE_F32, 16, 16);
        ggml_set_name(w_deep, "blk.0.deep_w.weight");
        ggml_tensor * cur = ggml_new_tensor_2d(c3, GGML_TYPE_F32, 16, 4);
        cur = ggml_mul_mat(c3, w_deep, cur);
        for (int i = 0; i < kDepth; ++i) {
            cur = ggml_scale(c3, cur, 1.0f);
        }
        amp::GraphInspector gi_deep;
        gi_deep.reset(/*require_weights_buffer=*/false);
        // Observe the tail node directly so DFS must traverse all 20,000+ edges without recursion.
        gi_deep.observe_node(cur);
        const amp::AmpTopology topo_deep = gi_deep.finalize();
        AMP_CHECK(topo_deep.tensors.size() == 1 && topo_deep.tensors[0].name == "blk.0.deep_w.weight",
                  "20,000-node deep graph observed iteratively without stack overflow");
        ggml_free(c3);
    }

    ggml_free(ctx);
    printf("  [PASS] test_graph_inspector_dag (+ B1/B5 guards + 20k deep chain)\n");
}

static void test_mckp_allocator_guardrails() {
    std::vector<amp::AmpAllocTensorInfo> tensors;
    auto add_t = [&](const std::string & name, int64_t K, int64_t M, int64_t E, bool lin) {
        amp::AmpAllocTensorInfo info;
        info.name       = name;
        info.ne[0]      = K;
        info.ne[1]      = M;
        info.ne[2]      = E;
        info.ne[3]      = 1;
        info.src_type   = GGML_TYPE_BF16;
        info.layer_idx  = amp::amp_parse_layer_idx(name);
        info.role_flags = amp::amp_classify_tensor_role(name, K, M, E);
        info.is_moe_3d  = (E > 1 && name.find("_exps") != std::string::npos);
        info.is_linear  = lin;
        tensors.push_back(std::move(info));
    };

    // Synthetic 16-layer hybrid dense + MoE + HC + head + embd model
    add_t("token_embd.weight", 1024, 32000, 1, true);
    add_t("output_norm.weight", 1024, 1, 1, false);
    add_t("output.weight", 1024, 32000, 1, true);

    std::vector<amp::AmpProbeRecord> probes;
    for (int L = 0; L < 16; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        add_t(p + "attn_norm.weight", 1024, 1, 1, false);
        add_t(p + "hc_attn_up.weight", 256, 1024, 1, true);
        add_t(p + "attn_q.weight", 1024, 2048, 1, true);
        add_t(p + "attn_output.weight", 2048, 1024, 1, true);
        add_t(p + "ffn_gate.weight", 1024, 4096, 1, true);
        add_t(p + "ffn_up.weight", 1024, 4096, 1, true);
        add_t(p + "ffn_down.weight", 4096, 1024, 1, true);
        add_t(p + "ffn_gate_inp.weight", 1024, 16, 1, true);
        add_t(p + "ffn_gate_exps.weight", 1024, 512, 16, true);
        add_t(p + "ffn_up_exps.weight", 1024, 512, 16, true);
        add_t(p + "ffn_down_exps.weight", 512, 1024, 16, true);

        // Give blk.5.attn_q a massive sensitivity spike (mimicking Qwen27B blk.15.attn_q!)
        amp::AmpProbeRecord pr;
        pr.tensor_name = p + "attn_q.weight";
        pr.probe_rel_mse = 0.015;
        pr.delta_kld = (L == 5) ? 0.05 : 0.0005;
        pr.layer_idx = L;
        pr.is_measured = 1;
        probes.push_back(pr);
    }

    amp::AmpAllocOptions aopts;
    aopts.target_bpw       = 3.8;
    aopts.n_layers_total   = 16;
    aopts.allow_exp_formats = true; // legacy 4/5-bit dense ladder guardrail test
    const auto res = amp::amp_allocate_mixed_precision(tensors, nullptr, &probes, aopts);
    AMP_CHECK(res.ok, "MCKP allocation succeeded");
    AMP_CHECK(res.total_bytes <= res.budget_bytes + 4096ULL, "MCKP respects byte budget");

    // Verify EVERY guardrail!
    AMP_CHECK(res.target_types.at("token_embd.weight") == GGML_TYPE_Q8_0, "token_embd locked to Q8_0 (never slab16)");
    AMP_CHECK(res.target_types.at("output_norm.weight") == GGML_TYPE_BF16, "1D norm kept in BF16");
    AMP_CHECK(res.target_types.at("blk.0.hc_attn_up.weight") == GGML_TYPE_Q8_0, "hyper-connection locked to Q8_0");
    AMP_CHECK(res.target_types.at("blk.0.ffn_gate_inp.weight") == GGML_TYPE_Q8_0, "MoE router locked to Q8_0");
    AMP_CHECK(amp::amp_format_eff_bpw(res.target_types.at("output.weight")) >= 5.0, "output head >= 5-bit");
    AMP_CHECK(amp::amp_format_eff_bpw(res.target_types.at("blk.0.ffn_down.weight")) >= 4.0, "blk.0 protected >= 4-bit");
    AMP_CHECK(amp::amp_format_eff_bpw(res.target_types.at("blk.5.attn_q.weight")) >= 5.0, "high-probe blk.5.attn_q promoted >= 5-bit");

    for (int L = 0; L < 16; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        AMP_CHECK(res.target_types.at(p + "ffn_gate.weight") == res.target_types.at(p + "ffn_up.weight"), "dense SwiGLU paired");
        AMP_CHECK(res.target_types.at(p + "ffn_gate_exps.weight") == res.target_types.at(p + "ffn_up_exps.weight"), "MoE SwiGLU paired");
        const ggml_type ex_t = res.target_types.at(p + "ffn_gate_exps.weight");
        AMP_CHECK(ex_t != GGML_TYPE_AIT2_U2 && ex_t != GGML_TYPE_AIT3_U2 && ex_t != GGML_TYPE_AIT4_U2,
                  "3D MoE experts never assigned 640-K U2 format (512-K U2_512 allowed when K % 512 == 0)");
    }
    // [B1] Verify 3D MoE U2_512 resolution & shared amp_is_type_compatible_for_shape predicate
    AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIT4_U2_512, 2048, 512, 256, GGML_TYPE_BF16, /*allow_exp_formats=*/false) == GGML_TYPE_AIT4_U2_512,
              "3D MoE K=2048 keeps qualified AIT4_U2_512 by default");
    AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIT3_U2_512,  512, 2048, 256, GGML_TYPE_BF16, /*allow_exp_formats=*/false) == GGML_TYPE_AIT3_U2_512,
              "3D MoE K=512 keeps AIT3_U2_512");
    AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIT2_U2_512, 2048, 512, 256, GGML_TYPE_BF16, /*allow_exp_formats=*/false) == GGML_TYPE_AIT2_U2_512,
              "3D MoE K=2048 keeps AIT2_U2_512");
    AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIT4_U2_512,  640, 512, 256, GGML_TYPE_BF16, /*allow_exp_formats=*/false) == GGML_TYPE_COUNT,
              "3D MoE K=640 (%512 != 0) refuses degrading AIT4_U2_512 -> dead AIT4_U (117)");
    AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIT4_U2_512,  640, 512, 256, GGML_TYPE_BF16, /*allow_exp_formats=*/true, "inkling2") == GGML_TYPE_AIT4_U,
              "3D MoE K=640 downgrades AIT4_U2_512 -> AIT4_U only with Inkling arch + allow_exp_formats=true");
    AMP_CHECK(amp::amp_is_type_compatible_for_shape(GGML_TYPE_AIT3_U2_512, 512, 64, 8),
              "P0-I1: shared predicate allows AIT3_U2_512 on 3D MoE when K % 512 == 0");
    AMP_CHECK(!amp::amp_is_type_compatible_for_shape(GGML_TYPE_AIT3_U2, 640, 64, 8),
              "P0-I1: shared predicate rejects 640-K AIT3_U2 on 3D MoE");

    // [B2] Verify static 2-bucket fixed-stride hot/cold expert split planner + bijection + naming
    {
        {
            std::string why;
            std::vector<double> good(8, 1.0); good[3] = 9.0;
            AMP_CHECK(amp::amp_expert_scores_rank(good, 8, &why), "rank: varied scores rank");
            AMP_CHECK(!amp::amp_expert_scores_rank({}, 8, &why) && why.find("missing") != std::string::npos, "rank: absent scores refused");
            AMP_CHECK(!amp::amp_expert_scores_rank(std::vector<double>(8, 0.0), 8, &why) && why == "all zero", "rank: all-zero refused");
            AMP_CHECK(!amp::amp_expert_scores_rank(std::vector<double>(8, 5.0), 8, &why) && why.find("flat") != std::string::npos, "rank: flat refused");
            std::vector<double> nan_v = good; nan_v[2] = std::nan("");
            AMP_CHECK(!amp::amp_expert_scores_rank(nan_v, 8, &why), "rank: NaN refused");
            AMP_CHECK(!amp::amp_expert_scores_rank(good, 9, &why), "rank: wrong length refused");
        }
        std::vector<double> scores(256, 1.0);
        for (int i = 0; i < 64; ++i) scores[(size_t) (i * 4)] = 100.0 + (double) i;
        amp::AmpMoeBucketPlan bp;
        std::string berr;
        AMP_CHECK(amp::amp_plan_moe_2bucket_split(7, 256, scores, 0.25, GGML_TYPE_AIT4_U2_512, GGML_TYPE_AIF25_V3, bp, &berr),
                  "B2: 2-bucket split plan succeeded");
        AMP_CHECK(bp.n_hot == 64 && bp.n_cold == 192 && bp.perm.size() == 256u, "B2: exact 64/192 hot/cold counts");
        std::vector<int> seen_h(64, 0), seen_c(192, 0);
        for (int e = 0; e < 256; ++e) {
            const uint16_t p = bp.perm[(size_t) e];
            const bool cold = (p & 0x8000u) != 0u;
            const int slot  = (int) (p & 0x7FFFu);
            if (!cold) {
                AMP_CHECK(slot >= 0 && slot < 64 && (e % 4) == 0, "B2: top-scored experts assigned to hot bucket");
                seen_h[(size_t) slot]++;
            } else {
                AMP_CHECK(slot >= 0 && slot < 192 && (e % 4) != 0, "B2: low-scored experts assigned to cold bucket");
                seen_c[(size_t) slot]++;
            }
        }
        for (int v : seen_h) AMP_CHECK(v == 1, "B2: hot slots form exact bijection");
        for (int v : seen_c) AMP_CHECK(v == 1, "B2: cold slots form exact bijection");
        std::string hn, cn, pn;
        AMP_CHECK(amp::amp_bucket_split_tensor_names("blk.7.ffn_down_exps.weight", hn, cn, pn) &&
                  hn == "blk.7.ffn_down_exps_hot.weight" &&
                  cn == "blk.7.ffn_down_exps_cold.weight" &&
                  pn == "blk.7.ffn_exps_perm.weight",
                  "B2: tensor naming matches runtime loader contract");
    }

    // [B3] Verify AIF35_V3 (3.5625 bpw) / AIF35_V3_128 (3.6250 bpw) sizing and resolution
    {
        AMP_CHECK(amp::amp_exact_tensor_nbytes(GGML_TYPE_AIF35_V3,     2048, 512, 1) == (size_t) (512 / 16) * (2048 / 256) * 1824u,
                  "B3: exact AIF35_V3 slab bytes");
        AMP_CHECK(amp::amp_exact_tensor_nbytes(GGML_TYPE_AIF35_V3_128,  640, 512, 1) == (size_t) (512 / 16) * (640 / 128) * 928u,
                  "B3: exact AIF35_V3_128 slab bytes");
        AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIF35_V3, 2048, 512, 256, GGML_TYPE_BF16, /*allow_exp_formats=*/false) == GGML_TYPE_AIF35_V3,
                  "B3: K=2048 keeps AIF35_V3");
        AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIF35_V3,  640, 512, 256, GGML_TYPE_BF16, /*allow_exp_formats=*/false) == GGML_TYPE_AIF35_V3_128,
                  "B3: K=640 (%256 != 0, %128 == 0) resolves AIF35_V3 -> AIF35_V3_128");
        AMP_CHECK(std::fabs(amp::amp_format_eff_bpw(GGML_TYPE_AIF35_V3) - 3.5625) < 1e-9,
                  "B3: AIF35_V3 eff_bpw == 3.5625");
        AMP_CHECK(std::fabs(amp::amp_format_eff_bpw(GGML_TYPE_AIF35_V3_128) - 3.6250) < 1e-9,
                  "B3: AIF35_V3_128 eff_bpw == 3.6250");
    }

    // Verify blk.0..7 (ALL 8 early layers, not n_layers/8) stay >= 4-bit even on a 16-layer model at 3.3 bpw!
    {
        amp::AmpAllocOptions eopts;
        eopts.target_bpw     = 3.3;
        eopts.n_layers_total = 16;
        const auto eres = amp::amp_allocate_mixed_precision(tensors, nullptr, &probes, eopts);
        AMP_CHECK(eres.ok, "3.3 bpw allocation succeeded");
        for (int L = 0; L < 8; ++L) {
            const std::string nm = "blk." + std::to_string(L) + ".ffn_down.weight";
            AMP_CHECK(amp::amp_format_eff_bpw(eres.target_types.at(nm)) >= 4.0, "blk.0..7 >= 4-bit at 3.3 bpw");
        }
    }

    // --always-on-ai8h (v2): structural -> AI8H (only if M%16==0), calibrated non-expert linears choose AI65NL/AI8H by sensitivity,
    // calibrated experts trimmed last, unobserved MTP tensors never BF16 and never in the ladder, byte cap honoured, off => no AI8H.
    {
        auto t8 = tensors;
        auto add8 = [&](const std::string & nm, int64_t K, int64_t M, int64_t E, bool observed) {
            amp::AmpAllocTensorInfo info;
            info.name = nm; info.ne[0] = K; info.ne[1] = M; info.ne[2] = E; info.ne[3] = 1;
            info.src_type = GGML_TYPE_BF16; info.layer_idx = amp::amp_parse_layer_idx(nm);
            info.role_flags = amp::amp_classify_tensor_role(nm, K, M, E);
            info.is_moe_3d = (E > 1 && nm.find("_exps") != std::string::npos);
            info.is_linear = true; info.observed = observed;
            t8.push_back(std::move(info));
        };
        add8("blk.3.hc_odd_fn.weight", 1024, 24, 1, true);                 // M=24: AI8H would assert -> must not be AI8H
        add8("blk.40.ffn_gate_exps.weight", 1024, 512, 16, false);          // unobserved routed experts -> plain AI65NL
        add8("blk.40.attn_q.weight", 1024, 2048, 1, false);                 // unobserved attention -> AI8H
        add8("blk.40.nextn.hnorm.weight", 1024, 4, 1, false);               // 2D norm -> MUST stay BF16 (never Q8_0/AI8H)
        add8("blk.3.attn_res_query.weight", 1024, 3, 1, false);             // 2D residual query -> MUST stay BF16 (never Q8_0)
        amp::AmpAllocOptions a8;
        a8.target_bpw = 8.0; a8.n_layers_total = 16; a8.always_on_ai8h = true;
        const auto r8 = amp::amp_allocate_mixed_precision(t8, nullptr, &probes, a8);
        AMP_CHECK(r8.ok, "always-on AI8H allocation succeeded");
        AMP_CHECK(r8.target_types.at("blk.3.hc_attn_up.weight") == GGML_TYPE_AI8H, "hc_attn_up (K=256 M=1024) structural -> AI8H");
        AMP_CHECK(r8.target_types.at("blk.3.hc_odd_fn.weight") != GGML_TYPE_AI8H, "M % 16 != 0 never gets AI8H");
        AMP_CHECK(r8.target_types.at("token_embd.weight") == GGML_TYPE_Q8_0, "token_embd stays Q8_0");
        AMP_CHECK(r8.target_types.at("blk.3.ffn_gate_inp.weight") == GGML_TYPE_Q8_0, "router stays Q8_0");
        for (const char * nm : { "output.weight", "blk.3.attn_q.weight", "blk.3.attn_output.weight" }) {
            const ggml_type ty = r8.target_types.at(nm);
            AMP_CHECK(ty == GGML_TYPE_AI8H || ty == GGML_TYPE_AI65NL, "calibrated always-on linear only AI65NL or AI8H");
        }
        AMP_CHECK(r8.target_types.at("blk.3.ffn_gate_exps.weight") != GGML_TYPE_AI8H, "calibrated experts never AI8H");
        AMP_CHECK(r8.target_types.at("blk.40.ffn_gate_exps.weight") == GGML_TYPE_AI65NL, "unobserved experts -> AI65NL");
        AMP_CHECK(r8.target_types.at("blk.40.attn_q.weight") == GGML_TYPE_AI8H, "unobserved attention -> AI8H");
        AMP_CHECK(!amp::amp_unobserved_encodable_name("blk.40.nextn.embed_tokens.weight"), "lookup tensors never encodable");
        AMP_CHECK(!amp::amp_unobserved_encodable_name("blk.40.nextn.hnorm.weight"), "2D nextn.hnorm never encodable");
        AMP_CHECK(!amp::amp_unobserved_encodable_name("blk.3.attn_res_query.weight"), "attn_res_query never encodable");
        AMP_CHECK(amp::amp_unobserved_encodable_name("blk.40.ffn_up_exps.weight"), "MTP experts encodable");
        AMP_CHECK(r8.target_types.at("blk.40.nextn.hnorm.weight") == GGML_TYPE_BF16, "2D nextn.hnorm stays BF16");
        AMP_CHECK(r8.target_types.at("blk.3.attn_res_query.weight") == GGML_TYPE_BF16, "attn_res_query stays BF16");
        // tight cap: always-on tensors must be trimmed to AI65NL before any calibrated expert tensor leaves AI65NL
        amp::AmpAllocOptions a9 = a8;
        a9.target_total_bytes = r8.total_bytes - (r8.total_bytes / 200);
        const auto r9 = amp::amp_allocate_mixed_precision(t8, nullptr, &probes, a9);
        AMP_CHECK(r9.ok && r9.total_bytes <= a9.target_total_bytes, "hard byte cap honoured with always-on AI8H");
        size_t n_trim_always = 0, n_exp_not65 = 0;
        for (const auto & kv : r9.target_types) {
            if (kv.first.find("blk.40.") != std::string::npos && kv.first.find("_exps") != std::string::npos) continue;
            if (kv.first.find("_exps.weight") != std::string::npos && kv.second != GGML_TYPE_AI65NL && r8.target_types.at(kv.first) == GGML_TYPE_AI65NL) ++n_exp_not65;
            if (kv.first.find("_exps") == std::string::npos &&
                kv.second == GGML_TYPE_AI65NL && r8.target_types.at(kv.first) == GGML_TYPE_AI8H) ++n_trim_always;
        }
        AMP_CHECK(n_trim_always > 0 && n_exp_not65 == 0, "small cap: always-on trimmed AI8H->AI65NL first, no calibrated expert dropped");
        amp::AmpAllocOptions a0; a0.target_bpw = 6.0; a0.n_layers_total = 16;
        const auto r0 = amp::amp_allocate_mixed_precision(t8, nullptr, &probes, a0);
        bool non_out_ai8h = false;
        for (const auto & kv : r0.target_types) {
            if (kv.first != "output.weight" && kv.second == GGML_TYPE_AI8H) non_out_ai8h = true;
        }
        AMP_CHECK(r0.ok && !non_out_ai8h && r0.target_types.at("output.weight") == GGML_TYPE_AI8H,
                  "non-output tensors never choose AI8H when --always-on-ai8h is off, while output.weight reaches AI8H");

        // --experts-ai8h: allows AI8H on calibrated MoE experts + enforces M%16==0 in amp_exact_tensor_nbytes
        AMP_CHECK(amp::amp_exact_tensor_nbytes(GGML_TYPE_AI8H, 1024, 24, 1) == 0, "AI8H nbytes rejects M % 16 != 0");
        AMP_CHECK(amp::amp_exact_tensor_nbytes(GGML_TYPE_AI8H, 1024, 32, 4) > 0, "AI8H nbytes accepts 3D aligned tensor");
        amp::AmpAllocOptions ae = a8;
        ae.experts_ai8h = true;
        ae.target_bpw = 8.5;
        const auto re = amp::amp_allocate_mixed_precision(t8, nullptr, &probes, ae);
        AMP_CHECK(re.ok && re.target_types.at("blk.3.ffn_gate_exps.weight") == GGML_TYPE_AI8H,
                  "--experts-ai8h allows AI8H on calibrated MoE experts");

        // Regression test for HQ bimodal split: steep 100x early-to-late expert sensitivity gradient
        // must NEVER downgrade late experts below AI65NL to fund AI8H on early experts.
        {
            std::vector<amp::AmpAllocTensorInfo> t_hq;
            std::vector<amp::AmpProbeRecord> p_hq;
            auto push_t = [&](const std::string & nm, int64_t K, int64_t M, int64_t E, double dkld) {
                amp::AmpAllocTensorInfo info;
                info.name = nm; info.ne[0] = K; info.ne[1] = M; info.ne[2] = E; info.ne[3] = 1;
                info.src_type = GGML_TYPE_BF16; info.layer_idx = amp::amp_parse_layer_idx(nm);
                info.role_flags = amp::amp_classify_tensor_role(nm, K, M, E);
                info.is_moe_3d = (E > 1 && nm.find("_exps") != std::string::npos);
                info.is_linear = true; info.observed = true;
                t_hq.push_back(info);
                if (dkld > 0.0) {
                    amp::AmpProbeRecord pr;
                    pr.tensor_name = nm; pr.delta_kld = dkld; pr.probe_rel_mse = 0.015;
                    pr.layer_idx = info.layer_idx; pr.is_measured = 1u;
                    p_hq.push_back(pr);
                }
            };
            push_t("token_embd.weight", 2048, 4096, 1, 0.0);
            push_t("output.weight", 2048, 4096, 1, 0.015);
            for (int L = 0; L < 10; ++L) {
                const double s = 0.020 * std::pow(0.01, (double) L / 9.0); // 100x early-to-late gradient
                const std::string pfx = "blk." + std::to_string(L) + ".";
                push_t(pfx + "attn_q.weight", 2048, 2048, 1, s);
                push_t(pfx + "ffn_gate_exps.weight", 2048, 512, 16, s);
                push_t(pfx + "ffn_up_exps.weight",   2048, 512, 16, s);
                push_t(pfx + "ffn_down_exps.weight", 512, 2048, 16, s);
            }
            // Reference exact size of all-experts AI65NL + all-always-on AI8H (no --experts-ai8h)
            amp::AmpAllocOptions o_ref;
            o_ref.target_bpw = 8.0; o_ref.n_layers_total = 10; o_ref.always_on_ai8h = true; o_ref.experts_ai8h = false;
            const auto r_ref = amp::amp_allocate_mixed_precision(t_hq, nullptr, &p_hq, o_ref);
            AMP_CHECK(r_ref.ok, "hq regression ref allocation succeeded");

            // Case 1: Exact all-AI65NL + always-on AI8H budget with --experts-ai8h -> 0 experts drop to AIT5_U
            amp::AmpAllocOptions o_exact = o_ref;
            o_exact.experts_ai8h = true;
            o_exact.target_total_bytes = r_ref.total_bytes + 16ULL * 1024ULL * 1024ULL;
            const auto r_exact = amp::amp_allocate_mixed_precision(t_hq, nullptr, &p_hq, o_exact);
            AMP_CHECK(r_exact.ok, "hq exact budget allocation succeeded");
            size_t n_sub65_exact = 0;
            for (const auto & kv : r_exact.target_types) {
                if (kv.first.find("_exps.weight") != std::string::npos &&
                    amp::amp_format_eff_bpw(kv.second) < amp::amp_format_eff_bpw(GGML_TYPE_AI65NL) - 1e-6) {
                    ++n_sub65_exact;
                }
            }
            AMP_CHECK(n_sub65_exact == 0, "--experts-ai8h at all-AI65NL budget downgrades 0 experts below AI65NL");

            // Case 2: Below all-AI65NL budget with --experts-ai8h -> 0 experts upgraded to AI8H
            amp::AmpAllocOptions o_below = o_ref;
            o_below.experts_ai8h = true;
            o_below.target_total_bytes = r_ref.total_bytes - (r_ref.total_bytes / 10);
            const auto r_below = amp::amp_allocate_mixed_precision(t_hq, nullptr, &p_hq, o_below);
            AMP_CHECK(r_below.ok && r_below.total_bytes <= o_below.target_total_bytes, "hq below-65 budget succeeded");
            size_t n_exp_ai8h_below = 0;
            for (const auto & kv : r_below.target_types) {
                if (kv.first.find("_exps.weight") != std::string::npos && kv.second == GGML_TYPE_AI8H) {
                    ++n_exp_ai8h_below;
                }
            }
            AMP_CHECK(n_exp_ai8h_below == 0, "--experts-ai8h below all-AI65NL budget assigns 0 experts to AI8H");

            // Case 3: Surplus budget above all-AI65NL -> 0 experts below AI65NL AND top early experts get AI8H
            amp::AmpAllocOptions o_surp = o_ref;
            o_surp.experts_ai8h = true;
            o_surp.target_total_bytes = r_ref.total_bytes + 16ULL * 1024ULL * 1024ULL + (r_ref.total_bytes / 12);
            const auto r_surp = amp::amp_allocate_mixed_precision(t_hq, nullptr, &p_hq, o_surp);
            AMP_CHECK(r_surp.ok && r_surp.total_bytes <= o_surp.target_total_bytes, "hq surplus budget succeeded");
            size_t n_sub65_surp = 0, n_ai8h_surp = 0;
            for (const auto & kv : r_surp.target_types) {
                if (kv.first.find("_exps.weight") != std::string::npos) {
                    if (amp::amp_format_eff_bpw(kv.second) < amp::amp_format_eff_bpw(GGML_TYPE_AI65NL) - 1e-6) ++n_sub65_surp;
                    if (kv.second == GGML_TYPE_AI8H) ++n_ai8h_surp;
                }
            }
            AMP_CHECK(n_sub65_surp == 0 && n_ai8h_surp > 0, "--experts-ai8h with surplus keeps all experts >= AI65NL and upgrades top experts to AI8H");
            AMP_CHECK(r_surp.target_types.at("blk.0.ffn_down_exps.weight") == GGML_TYPE_AI8H,
                      "--experts-ai8h surplus upgrades most-sensitive early expert first");

            // Case 4: Exact tier65_bytes boundary (-1, 0, +1) accounting for fixed_bytes + 16 MiB header headroom
            amp::AmpAllocOptions o_all65 = o_ref;
            o_all65.always_on_ai8h = false;
            o_all65.experts_ai8h = false;
            o_all65.target_bpw = 8.0; // without AI8H, top rung of every allocatable item is AI65NL -> exact tier65_bytes!
            const auto r_all65 = amp::amp_allocate_mixed_precision(t_hq, nullptr, &p_hq, o_all65);
            AMP_CHECK(r_all65.ok, "hq all65 reference succeeded");
            const uint64_t exact_t65_budget = r_all65.total_bytes + 16ULL * 1024ULL * 1024ULL;
            for (int64_t delta : { -1LL, 0LL, +1LL }) {
                amp::AmpAllocOptions ob = o_ref;
                ob.experts_ai8h = true;
                ob.target_total_bytes = (uint64_t) ((int64_t) exact_t65_budget + delta);
                const auto rb = amp::amp_allocate_mixed_precision(t_hq, nullptr, &p_hq, ob);
                AMP_CHECK(rb.ok && rb.total_bytes <= ob.target_total_bytes, "tier65 boundary allocation succeeded");
                size_t n_sub65 = 0, n_exp8 = 0;
                for (const auto & kv : rb.target_types) {
                    if (kv.first.find("_exps.weight") != std::string::npos) {
                        if (amp::amp_format_eff_bpw(kv.second) < amp::amp_format_eff_bpw(GGML_TYPE_AI65NL) - 1e-6) ++n_sub65;
                        if (kv.second == GGML_TYPE_AI8H) ++n_exp8;
                    }
                }
                if (delta < 0) {
                    AMP_CHECK(n_exp8 == 0, "tier65_bytes - 1 strips AI8H from experts");
                } else {
                    AMP_CHECK(n_sub65 == 0, "tier65_bytes (+0/+1) keeps 0 experts below AI65NL");
                }
            }

            // Case 5: Infeasible explicit byte budget with --experts-ai8h still fails loudly
            amp::AmpAllocOptions o_inf = o_ref;
            o_inf.experts_ai8h = true;
            o_inf.target_total_bytes = r_all65.fixed_bytes + 16ULL * 1024ULL * 1024ULL + 1024ULL;
            const auto r_inf = amp::amp_allocate_mixed_precision(t_hq, nullptr, &p_hq, o_inf);
            AMP_CHECK(!r_inf.ok, "infeasible explicit budget with --experts-ai8h fails loudly");

            // Case 6: No expert AI8H candidate (dense / native Q8_0 source) -> guardrail is a no-op
            std::vector<amp::AmpAllocTensorInfo> t_dense;
            std::vector<amp::AmpProbeRecord> p_dense;
            auto push_d = [&](const std::string & nm, ggml_type st, double dkld) {
                amp::AmpAllocTensorInfo info;
                info.name = nm; info.ne[0] = 2048; info.ne[1] = 2048; info.ne[2] = 1; info.ne[3] = 1;
                info.src_type = st; info.layer_idx = amp::amp_parse_layer_idx(nm);
                info.role_flags = amp::amp_classify_tensor_role(nm, 2048, 2048, 1);
                info.is_linear = true; info.observed = true;
                t_dense.push_back(info);
                amp::AmpProbeRecord pr;
                pr.tensor_name = nm; pr.delta_kld = dkld; pr.probe_rel_mse = 0.015;
                pr.layer_idx = info.layer_idx; pr.is_measured = 1u;
                p_dense.push_back(pr);
            };
            push_d("blk.8.attn_q.weight", GGML_TYPE_Q8_0, 0.100);
            push_d("blk.9.attn_q.weight", GGML_TYPE_BF16, 0.001);
            amp::AmpAllocOptions o_d0, o_d1;
            o_d0.target_bpw = 6.625; o_d0.n_layers_total = 10; o_d0.always_on_ai8h = false; o_d0.experts_ai8h = false;
            o_d1 = o_d0; o_d1.experts_ai8h = true;
            const auto rd0 = amp::amp_allocate_mixed_precision(t_dense, nullptr, &p_dense, o_d0);
            const auto rd1 = amp::amp_allocate_mixed_precision(t_dense, nullptr, &p_dense, o_d1);
            AMP_CHECK(rd0.ok && rd1.ok &&
                      rd0.target_types.at("blk.8.attn_q.weight") == rd1.target_types.at("blk.8.attn_q.weight") &&
                      rd0.target_types.at("blk.9.attn_q.weight") == rd1.target_types.at("blk.9.attn_q.weight"),
                      "--experts-ai8h guardrail is a no-op when no expert offers an AI8H upgrade");
        }

        // --no-ait3 + --quant-unobserved (without --always-on-ai8h): zero <4-bit tensors, MTP blk.40 quantized (not BF16)
        amp::AmpAllocOptions an;
        an.target_bpw = 4.2;
        an.n_layers_total = 16;
        an.allow_ait3 = false;
        an.quant_unobserved = true;
        const auto rn = amp::amp_allocate_mixed_precision(t8, nullptr, &probes, an);
        AMP_CHECK(rn.ok, "--no-ait3 + --quant-unobserved allocation succeeded");
        bool any_sub4 = false;
        for (const auto & kv : rn.target_types) {
            if (kv.second == GGML_TYPE_AIT3_U || kv.second == GGML_TYPE_AIT3_U2_512 ||
                kv.second == GGML_TYPE_AIT2_U || kv.second == GGML_TYPE_AIT2_U2_512 ||
                kv.second == GGML_TYPE_AIF25_V3 || kv.second == GGML_TYPE_AIF25_V3_128 ||
                kv.second == GGML_TYPE_AIF35_V3 || kv.second == GGML_TYPE_AIF35_V3_128) {
                any_sub4 = true;
            }
        }
        AMP_CHECK(!any_sub4, "--no-ait3 produces zero <4-bit tensors");
        AMP_CHECK(rn.target_types.at("blk.40.ffn_gate_exps.weight") == GGML_TYPE_AI65NL,
                  "--quant-unobserved encodes unobserved experts to AI65NL");
        AMP_CHECK(rn.target_types.at("blk.40.attn_q.weight") == GGML_TYPE_Q8_0,
                  "--quant-unobserved encodes unobserved non-experts to Q8_0 when always-on-ai8h is off");

        // Dense 27B-style HQ allocation: --embd-q6k + --always-on-ai8h + --quant-unobserved + --unpair-swiglu-hi + protect_final
        {
            std::vector<amp::AmpAllocTensorInfo> td;
            std::vector<amp::AmpProbeRecord> pd;
            auto add_d = [&](const std::string & nm, int64_t K, int64_t M, bool obs, double dkld) {
                amp::AmpAllocTensorInfo info;
                info.name = nm; info.ne[0] = K; info.ne[1] = M; info.ne[2] = 1; info.ne[3] = 1;
                info.src_type = GGML_TYPE_BF16; info.layer_idx = amp::amp_parse_layer_idx(nm);
                info.role_flags = amp::amp_classify_tensor_role(nm, K, M, 1);
                info.is_linear = true; info.observed = obs;
                td.push_back(info);
                if (dkld > 0.0) {
                    amp::AmpProbeRecord pr;
                    pr.tensor_name = nm; pr.delta_kld = dkld; pr.probe_rel_mse = 0.015;
                    pr.layer_idx = info.layer_idx; pr.is_measured = 1u;
                    pd.push_back(pr);
                }
            };
            add_d("token_embd.weight", 2048, 8192, true, 0.0);
            add_d("output.weight", 2048, 8192, true, 0.025);
            for (int L = 0; L < 12; ++L) {
                const std::string pfx = "blk." + std::to_string(L) + ".";
                // Give layers 8..9 (beyond early_layer_cap=8!) asymmetric ffn_gate (low) vs ffn_up (high),
                // and give final trunk layers (L=10..11) tiny probes to verify protect_final guardrail.
                const bool mid = (L >= 8 && L <= 9);
                const bool fin = (L >= 10);
                add_d(pfx + "attn_q.weight", 2048, 2048, true, fin ? 0.0001 : 0.006);
                add_d(pfx + "ssm_out.weight", 2048, 2048, true, fin ? 0.0001 : 0.008);
                add_d(pfx + "ffn_gate.weight", 2048, 6144, true, mid ? 0.00005 : (fin ? 0.0001 : 0.005));
                add_d(pfx + "ffn_up.weight",   2048, 6144, true, mid ? 0.012   : (fin ? 0.0001 : 0.005));
                add_d(pfx + "ffn_down.weight", 6144, 2048, true, fin ? 0.0001  : 0.007);
            }
            // Non-bulk FFN projections (latent/routed) must remain on always-on AI65NL/AI8H ladder (M1 negative test)
            add_d("blk.5.ffn_latent_down.weight", 2048, 2048, true, 0.004);
            add_d("blk.5.ffn_routed_up.weight",   2048, 2048, true, 0.004);
            // Unobserved dense MTP layer blk.12 (with realistic n_layers_total = 13 including MTP!)
            add_d("blk.12.ffn_gate.weight", 2048, 6144, false, 0.0);
            add_d("blk.12.ffn_up.weight",   2048, 6144, false, 0.0);
            add_d("blk.12.ffn_down.weight", 6144, 2048, false, 0.0);
            add_d("blk.12.attn_q.weight",   2048, 2048, false, 0.0);
            add_d("blk.12.nextn.eh_proj.weight", 4096, 2048, false, 0.0);
            add_d("blk.12.nextn.hnorm.weight", 2048, 4, false, 0.0);

            amp::AmpAllocOptions od;
            od.target_bpw       = 5.6;
            od.n_layers_total   = 13; // realistic GGUF block_count = 12 trunk + 1 MTP!
            od.embd_q6k         = true;
            od.always_on_ai8h   = true;
            od.allow_exp_formats = true; // legacy 4/5-bit ladder needed for asymmetric 4b/5b unpair test
            od.quant_unobserved = true;
            od.unpair_swiglu_hi = true;
            const auto rd = amp::amp_allocate_mixed_precision(td, nullptr, &pd, od);
            AMP_CHECK(rd.ok, "dense HQ allocation with --embd-q6k/--always-on-ai8h/--unpair-swiglu-hi succeeded");
            AMP_CHECK(rd.target_types.at("token_embd.weight") == GGML_TYPE_Q6_K, "--embd-q6k quantizes token_embd to Q6_K");
            AMP_CHECK(amp::amp_format_eff_bpw(rd.target_types.at("output.weight")) >= amp::amp_format_eff_bpw(GGML_TYPE_AI65NL),
                      "output.weight never below token_embd / AI65NL");
            // Non-bulk FFN projections stay on AI65NL/AI8H under --always-on-ai8h
            for (const char * nm : { "blk.5.ffn_latent_down.weight", "blk.5.ffn_routed_up.weight" }) {
                const ggml_type lt = rd.target_types.at(nm);
                AMP_CHECK(lt == GGML_TYPE_AI65NL || lt == GGML_TYPE_AI8H, "non-bulk latent/routed FFN projections stay on AI65NL/AI8H");
            }
            // Unobserved dense MTP blk.12: FFN -> AI65NL, attn/eh_proj -> AI8H, 2D hnorm -> BF16
            AMP_CHECK(rd.target_types.at("blk.12.ffn_gate.weight") == GGML_TYPE_AI65NL, "unobserved dense MTP ffn_gate -> AI65NL");
            AMP_CHECK(rd.target_types.at("blk.12.ffn_down.weight") == GGML_TYPE_AI65NL, "unobserved dense MTP ffn_down -> AI65NL");
            AMP_CHECK(rd.target_types.at("blk.12.attn_q.weight") == GGML_TYPE_AI8H, "unobserved dense MTP attn_q -> AI8H");
            AMP_CHECK(rd.target_types.at("blk.12.nextn.eh_proj.weight") == GGML_TYPE_AI8H, "unobserved dense MTP eh_proj -> AI8H");
            AMP_CHECK(rd.target_types.at("blk.12.nextn.hnorm.weight") == GGML_TYPE_BF16, "unobserved 2D hnorm stays BF16");
            // Final 2 trunk layers (blk.10..11, NOT shifted by blk.12 MTP!) protected even with tiny probes
            for (int L : { 10, 11 }) {
                const std::string pfx = "blk." + std::to_string(L) + ".";
                AMP_CHECK(amp::amp_format_eff_bpw(rd.target_types.at(pfx + "ffn_down.weight")) >= 6.5,
                          "protect_final keeps blk.N_trunk-2..N_trunk-1 ffn_down >= AI65NL with MTP present");
                AMP_CHECK(amp::amp_format_eff_bpw(rd.target_types.at(pfx + "ssm_out.weight")) >= 6.5,
                          "protect_final keeps blk.N_trunk-2..N_trunk-1 ssm_out >= AI65NL with MTP present");
                AMP_CHECK(amp::amp_format_eff_bpw(rd.target_types.at(pfx + "ffn_gate.weight")) >= 5.0,
                          "protect_final keeps blk.N_trunk-2..N_trunk-1 ffn_gate >= 5-bit with MTP present");
            }
            // --unpair-swiglu-hi allows asymmetric layers 8..9 ffn_gate < ffn_up (and independently enforces >= 4-bit)
            bool any_asymmetric = false;
            for (int L = 8; L <= 9; ++L) {
                const std::string pfx = "blk." + std::to_string(L) + ".";
                const ggml_type tg = rd.target_types.at(pfx + "ffn_gate.weight");
                const ggml_type tu = rd.target_types.at(pfx + "ffn_up.weight");
                AMP_CHECK(amp::amp_format_eff_bpw(tg) >= 4.0 && amp::amp_format_eff_bpw(tu) >= 4.0,
                          "--unpair-swiglu-hi never drops ffn_gate/ffn_up below 4-bit");
                if (amp::amp_format_eff_bpw(tg) < amp::amp_format_eff_bpw(tu) - 1e-6) any_asymmetric = true;
            }
            AMP_CHECK(any_asymmetric, "--unpair-swiglu-hi drops insensitive mid-layer ffn_gate independently of ffn_up");

            // Below 4.0 bpw, --unpair-swiglu-hi keeps SwiGLU paired AND protects final trunk layers >= 4-bit!
            amp::AmpAllocOptions od_lo = od;
            od_lo.target_bpw     = 3.4;
            od_lo.always_on_ai8h = false;
            const auto rd_lo = amp::amp_allocate_mixed_precision(td, nullptr, &pd, od_lo);
            AMP_CHECK(rd_lo.ok, "low-bpw allocation with --unpair-swiglu-hi succeeded");
            for (int L = 8; L <= 9; ++L) {
                const std::string pfx = "blk." + std::to_string(L) + ".";
                AMP_CHECK(rd_lo.target_types.at(pfx + "ffn_gate.weight") == rd_lo.target_types.at(pfx + "ffn_up.weight"),
                          "--unpair-swiglu-hi preserves SwiGLU pairing when target bpw < 4.0");
            }
            AMP_CHECK(amp::amp_format_eff_bpw(rd_lo.target_types.at("blk.10.ffn_down.weight")) >= 4.0 &&
                      amp::amp_format_eff_bpw(rd_lo.target_types.at("blk.11.ffn_down.weight")) >= 4.0,
                      "protect_final protects blk.10..11 >= 4-bit at 3.4 bpw even with MTP blk.12");

            // M2 regression: pair_swiglu=false + unpair_swiglu_hi=true at 3.4 bpw must NOT impose a 4-bit floor on blk.8..9
            amp::AmpAllocOptions od_m2 = od_lo;
            od_m2.pair_swiglu = false;
            const auto rd_m2 = amp::amp_allocate_mixed_precision(td, nullptr, &pd, od_m2);
            AMP_CHECK(rd_m2.ok && amp::amp_format_eff_bpw(rd_m2.target_types.at("blk.8.ffn_gate.weight")) < 4.0,
                      "pair_swiglu=false + unpair_swiglu_hi=true below 4.0 bpw does not impose spurious 4-bit floor");

            // Non-256-aligned token_embd (K=1152) with --embd-q6k falls back cleanly to Q8_0
            auto td_unaligned = td;
            td_unaligned[0].ne[0] = 1152;
            const auto rd_ua = amp::amp_allocate_mixed_precision(td_unaligned, nullptr, &pd, od);
            AMP_CHECK(rd_ua.ok && rd_ua.target_types.at("token_embd.weight") == GGML_TYPE_Q8_0,
                      "--embd-q6k falls back to Q8_0 when K % 256 != 0");

            // Exact threshold boundaries (3.2, 4.0, 5.0, 5.2 bpw) + explicit n_layers_trunk override
            {
                amp::AmpAllocOptions o52 = od;
                o52.target_bpw = 5.2;
                o52.always_on_ai8h = false;
                o52.n_layers_trunk = 12;
                const auto r52 = amp::amp_allocate_mixed_precision(td, nullptr, &pd, o52);
                AMP_CHECK(r52.ok &&
                          amp::amp_format_eff_bpw(r52.target_types.at("blk.10.ffn_down.weight")) >= 6.5 &&
                          amp::amp_format_eff_bpw(r52.target_types.at("blk.11.ffn_down.weight")) >= 6.5 &&
                          amp::amp_format_eff_bpw(r52.target_types.at("output.weight")) >= 6.5,
                          "exact 5.2 bpw threshold activates protect_final >= 6.5 and protect_head >= 6.5");

                amp::AmpAllocOptions o50 = o52;
                o50.target_bpw = 5.0;
                const auto r50 = amp::amp_allocate_mixed_precision(td, nullptr, &pd, o50);
                AMP_CHECK(r50.ok && amp::amp_format_eff_bpw(r50.target_types.at("output.weight")) >= 6.5,
                          "exact 5.0 bpw threshold activates output.weight >= 6.5 with --embd-q6k");

                amp::AmpAllocOptions o40 = o52;
                o40.target_bpw = 4.0;
                const auto r40 = amp::amp_allocate_mixed_precision(td, nullptr, &pd, o40);
                AMP_CHECK(r40.ok &&
                          amp::amp_format_eff_bpw(r40.target_types.at("blk.8.ffn_gate.weight")) >= 4.0 &&
                          amp::amp_format_eff_bpw(r40.target_types.at("blk.8.ffn_up.weight")) >= 4.0,
                          "exact 4.0 bpw threshold activates --unpair-swiglu-hi 4-bit floor");

                amp::AmpAllocOptions o32 = o52;
                o32.target_bpw = 3.2;
                const auto r32 = amp::amp_allocate_mixed_precision(td, nullptr, &pd, o32);
                AMP_CHECK(r32.ok &&
                          amp::amp_format_eff_bpw(r32.target_types.at("blk.10.ffn_down.weight")) >= 4.0 &&
                          amp::amp_format_eff_bpw(r32.target_types.at("blk.11.ffn_down.weight")) >= 4.0,
                          "exact 3.2 bpw threshold activates protect_final >= 4.0");

                // Explicit n_layers_trunk=10 differing from inferred 12 protects blk.8..9 instead of blk.10..11
                amp::AmpAllocOptions o_tr = o52;
                o_tr.n_layers_trunk = 10;
                const auto r_tr = amp::amp_allocate_mixed_precision(td, nullptr, &pd, o_tr);
                AMP_CHECK(r_tr.ok &&
                          amp::amp_format_eff_bpw(r_tr.target_types.at("blk.8.ffn_gate.weight")) >= 5.0 &&
                          amp::amp_format_eff_bpw(r_tr.target_types.at("blk.9.ffn_down.weight")) >= 6.5,
                          "explicit n_layers_trunk override shifts protect_final to blk.8..9");

                // Topology-only nonstandard SwiGLU pair (vis_gate/vis_up) gets 4-bit floor even with pair_swiglu=false + unpair_swiglu_hi=true at 4.0 bpw
                auto td_vis = td;
                auto add_vis = [&](const std::string & nm, double dkld) {
                    amp::AmpAllocTensorInfo info;
                    info.name = nm; info.ne[0] = 2048; info.ne[1] = 2048; info.ne[2] = 1; info.ne[3] = 1;
                    info.src_type = GGML_TYPE_BF16; info.layer_idx = 8;
                    info.role_flags = amp::AMP_ROLE_NONE; info.is_linear = true; info.observed = true;
                    td_vis.push_back(info);
                    amp::AmpProbeRecord pr;
                    pr.tensor_name = nm; pr.delta_kld = dkld; pr.probe_rel_mse = 0.015; pr.layer_idx = 8; pr.is_measured = 1u;
                    pd.push_back(pr);
                };
                add_vis("blk.8.vis_gate.weight", 0.00001);
                add_vis("blk.8.vis_up.weight",   0.00001);
                amp::AmpTopology topo_vis;
                topo_vis.swiglu_triplets.push_back({ "blk.8.vis_gate.weight", "blk.8.vis_up.weight", "blk.8.ffn_down.weight", 0u, 0u });
                amp::AmpAllocOptions o_vis = o40;
                o_vis.pair_swiglu = false;
                o_vis.unpair_swiglu_hi = true;
                const auto r_vis = amp::amp_allocate_mixed_precision(td_vis, &topo_vis, &pd, o_vis);
                AMP_CHECK(r_vis.ok &&
                          amp::amp_format_eff_bpw(r_vis.target_types.at("blk.8.vis_gate.weight")) >= 4.0 &&
                          amp::amp_format_eff_bpw(r_vis.target_types.at("blk.8.vis_up.weight")) >= 4.0,
                          "topology-only SwiGLU pair gets 4-bit floor when pair_swiglu=false + unpair_swiglu_hi=true at 4.0 bpw");
            }
        }
    }

    // amp_merge_calibrations: disjoint merge succeeds, overlapping or incomplete merge fails loudly
    {
        const fs::path mdir = fs::temp_directory_path() / "amp_test_merge_cal";
        std::error_code ec;
        fs::remove_all(mdir, ec);
        fs::create_directories(mdir, ec);

        amp::AmpCalMetadata meta;
        meta.model_sha256.fill(0x5Au);
        meta.model_file_size = 123456;
        meta.arch = "qwen4";
        meta.n_tokens_cal = 1024;
        meta.n_layers = 2;
        for (uint32_t g = 0; g < 2; ++g) {
            amp::AmpTensorRecord tr;
            tr.name = "blk." + std::to_string(g) + ".attn_q.weight";
            tr.ne[0] = 16; tr.ne[1] = 16; tr.ne[2] = 1; tr.ne[3] = 1;
            tr.layer_idx = (int32_t) g;
            tr.hess_group_id = g;
            meta.topology.tensors.push_back(tr);
        }

        auto make_grp = [](uint32_t gid, float diag_v) {
            amp::AmpHessGroupData g;
            g.group_id = gid;
            g.rep_name = "blk." + std::to_string(gid) + ".attn_q.weight";
            g.K = 16;
            g.n_experts = 1;
            g.kind = amp::AMP_HESS_DIAG_ONLY;
            g.shared_ntok = 1024.0;
            g.diag_f64.assign(16, (double) diag_v);
            g.expert_counts.assign(1, 1024u);
            return g;
        };

        const std::string p0 = (mdir / "p0.ampcal").string();
        const std::string p1 = (mdir / "p1.ampcal").string();
        const std::string pm = (mdir / "merged.ampcal").string();
        {
            amp::AmpCalMetadata m0 = meta;
            amp::AmpProbeRecord pr; pr.tensor_name = "blk.0.attn_q.weight"; pr.delta_kld = 0.01; pr.is_measured = 1;
            m0.probes.push_back(pr);
            amp::AmpCalWriter w0;
            std::string err;
            AMP_CHECK(w0.open(p0, m0, &err) && w0.write_hess_group(make_grp(0, 1.5f), &err) && w0.finalize(m0, &err),
                      "merge test: write part 0");
        }
        {
            amp::AmpCalMetadata m1 = meta;
            amp::AmpProbeRecord pr1; pr1.tensor_name = "blk.1.attn_q.weight"; pr1.delta_kld = 0.02; pr1.is_measured = 1;
            m1.probes.push_back(pr1);
            amp::AmpCalWriter w1;
            std::string err;
            AMP_CHECK(w1.open(p1, m1, &err) && w1.write_hess_group(make_grp(1, 2.5f), &err) && w1.finalize(m1, &err),
                      "merge test: write part 1");
        }
        std::string merr;
        AMP_CHECK(amp::amp_merge_calibrations({ p0, p1 }, pm, &merr), "amp_merge_calibrations disjoint merge succeeded");
        amp::AmpCalReader r;
        AMP_CHECK(r.open(pm, &merr) && r.meta().hess_toc.size() == 2 && r.meta().probes.size() == 2,
                  "merged .ampcal opens cleanly with all groups and merged probes from all parts");
        amp::AmpHessGroupData g1;
        AMP_CHECK(r.load_hess_group(1, g1, &merr) && g1.diag_f64.size() == 16 && std::abs(g1.diag_f64[0] - 2.5) < 1e-9,
                  "merged .ampcal group 1 values preserved");
        AMP_CHECK(!amp::amp_merge_calibrations({ p0, p0 }, (mdir / "bad.ampcal").string(), &merr),
                  "amp_merge_calibrations rejects overlapping groups");
        fs::remove_all(mdir, ec);
    }

    // Fused MoE gate_up_exps (Inkling 2 Mini / Qwen4 layout: 24 layers x 2 _exps tensors = 48, not 72!)
    {
        std::vector<amp::AmpAllocTensorInfo> fused_tensors;
        auto add_ft = [&](const std::string & name, int64_t K, int64_t M, int64_t E, bool lin) {
            amp::AmpAllocTensorInfo info;
            info.name       = name;
            info.ne[0]      = K; info.ne[1] = M; info.ne[2] = E; info.ne[3] = 1;
            info.src_type   = GGML_TYPE_BF16;
            info.layer_idx  = amp::amp_parse_layer_idx(name);
            info.role_flags = amp::amp_classify_tensor_role(name, K, M, E);
            info.is_moe_3d  = (E > 1 && name.find("_exps") != std::string::npos);
            info.is_linear  = lin;
            fused_tensors.push_back(std::move(info));
        };
        add_ft("token_embd.weight", 2304, 32768, 1, true);
        add_ft("output.weight", 2304, 32768, 1, true);
        for (int L = 0; L < 24; ++L) {
            const std::string p = "blk." + std::to_string(L) + ".";
            add_ft(p + "ffn_gate_inp.weight", 2304, 128, 1, true);
            add_ft(p + "ffn_gate_up_exps.weight", 2304, 2304, 128, true);
            add_ft(p + "ffn_down_exps.weight", 1152, 2304, 128, true);
        }
        amp::AmpAllocOptions fopts;
        fopts.target_bpw     = 3.8;
        fopts.n_layers_total = 24;
        const auto fres = amp::amp_allocate_mixed_precision(fused_tensors, nullptr, nullptr, fopts);
        AMP_CHECK(fres.ok, "fused gate_up_exps 24-layer MoE allocation succeeded");
        AMP_CHECK(fres.target_types.at("token_embd.weight") == GGML_TYPE_Q8_0, "fused MoE token_embd locked to Q8_0");
        AMP_CHECK(fres.target_types.at("blk.0.ffn_gate_inp.weight") == GGML_TYPE_Q8_0, "fused MoE router locked to Q8_0");
        size_t n_exps_planned = 0;
        for (const auto & kv : fres.target_types) {
            if (kv.first.find("_exps.weight") != std::string::npos) {
                ++n_exps_planned;
                AMP_CHECK(kv.second != GGML_TYPE_AIT2_U2 &&
                          kv.second != GGML_TYPE_AIT3_U2 &&
                          kv.second != GGML_TYPE_AIT4_U2 &&
                          kv.second != GGML_TYPE_AIT2_U2_512 &&
                          kv.second != GGML_TYPE_AIT3_U2_512 &&
                          kv.second != GGML_TYPE_AIT4_U2_512,
                          "fused 3D MoE experts never assigned U2 format");
            }
        }
        AMP_CHECK(n_exps_planned == 48u, "24-layer fused gate_up_exps + down_exps plans exactly 48 _exps tensors");
    }

    // Hybrid GDN/SWA/MLA GGUF KV profile test (64 layers, 1:4 full_attention_interval -> 16 KV layers, NOT 64!)
    {
        struct gguf_context * gf_hyb = gguf_init_empty();
        gguf_set_val_str(gf_hyb, "general.architecture", "qwen35");
        gguf_set_val_u32(gf_hyb, "qwen35.block_count", 64u);
        gguf_set_val_u32(gf_hyb, "qwen35.full_attention_interval", 4u);
        gguf_set_val_u32(gf_hyb, "qwen35.attention.head_count_kv", 4u);
        gguf_set_val_u32(gf_hyb, "qwen35.attention.key_length", 256u);
        gguf_set_val_u32(gf_hyb, "qwen35.attention.value_length", 256u);
        const auto kp = amp::amp_inspect_gguf_kv_profile(gf_hyb, 262144u);
        gguf_free(gf_hyb);
        AMP_CHECK(kp.n_layers_kv == 16u && kp.n_layers_recr == 48u, "1:4 hybrid yields 16 KV + 48 recurrent layers");
        const double kv_gib = (double) kp.kv_cache_bytes / (1024.0 * 1024.0 * 1024.0);
        AMP_CHECK(kv_gib > 4.2 && kv_gib < 5.2, "64L 1:4 hybrid 256K KV is ~4.7 GiB (not 18 GiB!)");

        // Per-layer head_count_kv array + SWA test
        struct gguf_context * gf_arr = gguf_init_empty();
        gguf_set_val_str(gf_arr, "general.architecture", "gemma3");
        gguf_set_val_u32(gf_arr, "gemma3.block_count", 4u);
        const uint32_t hkv_a[4] = { 0u, 4u, 4u, 4u };
        gguf_set_arr_data(gf_arr, "gemma3.attention.head_count_kv", GGUF_TYPE_UINT32, hkv_a, 4);
        gguf_set_val_u32(gf_arr, "gemma3.attention.key_length", 128u);
        gguf_set_val_u32(gf_arr, "gemma3.attention.sliding_window", 4096u);
        gguf_set_val_u32(gf_arr, "gemma3.attention.sliding_window_pattern", 4u);
        const auto kp_arr = amp::amp_inspect_gguf_kv_profile(gf_arr, 262144u);
        gguf_free(gf_arr);
        AMP_CHECK(kp_arr.n_layers_kv == 3u && kp_arr.n_layers_recr == 1u && kp_arr.n_layers_swa_kv == 2u && kp_arr.n_layers_full_kv == 1u,
                  "per-layer head_count_kv array + SWA pattern exact");

        // B-1: Gemma-3 with sliding_window and NO sliding_window_pattern key -> default pattern=6 (1 full per 6 layers!)
        struct gguf_context * gf_g3 = gguf_init_empty();
        gguf_set_val_str(gf_g3, "general.architecture", "gemma3");
        gguf_set_val_u32(gf_g3, "gemma3.block_count", 18u);
        gguf_set_val_u32(gf_g3, "gemma3.attention.head_count_kv", 4u);
        gguf_set_val_u32(gf_g3, "gemma3.attention.key_length", 256u);
        gguf_set_val_u32(gf_g3, "gemma3.attention.sliding_window", 1024u);
        const auto kp_g3 = amp::amp_inspect_gguf_kv_profile(gf_g3, 131072u);
        gguf_free(gf_g3);
        AMP_CHECK(kp_g3.n_layers_full_kv == 3u && kp_g3.n_layers_swa_kv == 15u,
                  "B-1: Gemma-3 default SWA pattern=6 without pattern key (3 full + 15 SWA)");

        // B-1: gpt-oss with sliding_window and NO sliding_window_pattern key -> default pattern=2 (half full, half SWA!)
        struct gguf_context * gf_gpt = gguf_init_empty();
        gguf_set_val_str(gf_gpt, "general.architecture", "gpt-oss");
        gguf_set_val_u32(gf_gpt, "gpt-oss.block_count", 24u);
        gguf_set_val_u32(gf_gpt, "gpt-oss.attention.head_count_kv", 8u);
        gguf_set_val_u32(gf_gpt, "gpt-oss.attention.key_length", 64u);
        gguf_set_val_u32(gf_gpt, "gpt-oss.attention.sliding_window", 128u);
        const auto kp_gpt = amp::amp_inspect_gguf_kv_profile(gf_gpt, 131072u);
        gguf_free(gf_gpt);
        AMP_CHECK(kp_gpt.n_layers_full_kv == 12u && kp_gpt.n_layers_swa_kv == 12u,
                  "B-1: gpt-oss default SWA pattern=2 without pattern key (12 full + 12 SWA)");

        // B-1: Unknown arch with sliding_window and NO pattern key -> conservatively charges ALL layers at full ctx!
        struct gguf_context * gf_unk = gguf_init_empty();
        gguf_set_val_str(gf_unk, "general.architecture", "future_unknown_arch");
        gguf_set_val_u32(gf_unk, "future_unknown_arch.block_count", 16u);
        gguf_set_val_u32(gf_unk, "future_unknown_arch.attention.head_count_kv", 4u);
        gguf_set_val_u32(gf_unk, "future_unknown_arch.attention.key_length", 128u);
        gguf_set_val_u32(gf_unk, "future_unknown_arch.attention.sliding_window", 4096u);
        const auto kp_unk = amp::amp_inspect_gguf_kv_profile(gf_unk, 131072u);
        gguf_free(gf_unk);
        AMP_CHECK(kp_unk.n_layers_full_kv == 16u && kp_unk.n_layers_swa_kv == 0u,
                  "B-1: unknown arch without SWA pattern key conservatively charges all layers full ctx");

        // B-1: Legacy DeepSeek (kv_lora_rank present WITHOUT key_length_mla/value_length_mla) -> NOT treated as compressed MLA!
        struct gguf_context * gf_ds_leg = gguf_init_empty();
        gguf_set_val_str(gf_ds_leg, "general.architecture", "deepseek2");
        gguf_set_val_u32(gf_ds_leg, "deepseek2.block_count", 8u);
        gguf_set_val_u32(gf_ds_leg, "deepseek2.attention.head_count_kv", 16u);
        gguf_set_val_u32(gf_ds_leg, "deepseek2.attention.key_length", 192u);
        gguf_set_val_u32(gf_ds_leg, "deepseek2.attention.value_length", 128u);
        gguf_set_val_u32(gf_ds_leg, "deepseek2.attention.kv_lora_rank", 512u);
        const auto kp_leg = amp::amp_inspect_gguf_kv_profile(gf_ds_leg, 32768u);
        gguf_free(gf_ds_leg);
        // Full GQA KV = 8 * 32768 * 16 * (192+128) * 0.5625 = 754 MiB (whereas compressed MLA would be ~85 MiB)
        AMP_CHECK(kp_leg.kv_lora_rank == 0u && kp_leg.kv_cache_bytes > 700ULL * 1024ULL * 1024ULL,
                  "B-1: legacy DeepSeek without key_length_mla charges full non-MLA KV");
    }

    // Infeasible --target-vram MUST fail loudly with shortfall message (never silently fall back)!
    {
        amp::AmpAllocOptions bad_v;
        bad_v.vram_target_mib = 2048u; // 2 GB VRAM cannot fit 256K KV + model
        bad_v.target_ctx      = 262144u;
        bad_v.n_layers_total  = 16u;
        bad_v.n_layers_kv     = 16u;
        bad_v.n_head_kv       = 4u;
        bad_v.head_dim        = 128u;
        const auto bad_res = amp::amp_allocate_mixed_precision(tensors, nullptr, &probes, bad_v);
        AMP_CHECK(!bad_res.ok && bad_res.error_msg.find("shortfall") != std::string::npos,
                  "infeasible --target-vram returns error with exact MiB shortfall");
    }

    // Also verify VRAM target budgeting math (12 GB headed at 250K ctx)
    amp::AmpAllocOptions vopts;
    vopts.vram_target_mib = 12288u;
    vopts.target_ctx      = 256000u;
    vopts.headed          = true;
    vopts.n_layers_kv     = 16u;
    vopts.n_head_kv       = 4u;
    vopts.head_dim        = 128u;
    const uint64_t wb = amp::amp_compute_vram_weight_budget(vopts);
    AMP_CHECK(wb > 6ULL * 1024ULL * 1024ULL * 1024ULL && wb < 11ULL * 1024ULL * 1024ULL * 1024ULL,
              "12GB headed 250K VRAM weight budget reasonable");
    printf("  [PASS] test_mckp_allocator_guardrails (+ hybrid KV, infeasible, blk.0..7)\n");
}

static void test_fold_invariance_on_gguf() {
    const fs::path tmp_gguf = fs::temp_directory_path() / "test_amp_fold_src.gguf";
    std::error_code ec;
    fs::remove(tmp_gguf, ec);

    // Build a tiny real F32 GGUF with RMSNorm + Q/K + SwiGLU (gate/up/down) + ssm_norm/ssm_out
    struct ggml_init_params mp = { 32u * 1024u * 1024u, nullptr, false };
    struct ggml_context * mctx = ggml_init(mp);
    const int64_t K = 256, F = 256;

    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    auto make_t = [&](const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = (ne1 == 1) ? ggml_new_tensor_1d(mctx, GGML_TYPE_F32, ne0)
                                     : ggml_new_tensor_2d(mctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        float * p = reinterpret_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) p[i] = (ne1 == 1) ? (1.0f + 0.2f * nd(rng)) : nd(rng);
        // Inject a strong channel scale outlier to force non-trivial balancing p != 1
        if (ne1 > 1) {
            for (int64_t r = 0; r < ne1; ++r) p[r * ne0 + 13] *= 15.0f;
        }
        return t;
    };

    ggml_tensor * tn  = make_t("blk.0.attn_norm.weight", K, 1);
    ggml_tensor * tq  = make_t("blk.0.attn_q.weight", K, K);
    ggml_tensor * tk  = make_t("blk.0.attn_k.weight", K, K);
    ggml_tensor * tg  = make_t("blk.0.ffn_gate.weight", K, F);
    ggml_tensor * tu  = make_t("blk.0.ffn_up.weight", K, F);
    ggml_tensor * td  = make_t("blk.0.ffn_down.weight", F, K);
    ggml_tensor * tsn = make_t("blk.0.ssm_norm.weight", 128, 1);
    ggml_tensor * tso = make_t("blk.0.ssm_out.weight", 256, K);

    struct gguf_context * gf = gguf_init_empty();
    gguf_set_val_str(gf, "general.architecture", "llama");
    for (ggml_tensor * t : { tn, tq, tk, tg, tu, td, tsn, tso }) gguf_add_tensor(gf, t);
    gguf_write_to_file(gf, tmp_gguf.string().c_str(), false);
    gguf_free(gf);

    // Reload via gguf_init_from_file(no_alloc=true) and run amp_compute_fold_plan!
    struct ggml_context * ggml_in = nullptr;
    struct gguf_init_params gp = { true, &ggml_in };
    struct gguf_context * gf_in = gguf_init_from_file(tmp_gguf.string().c_str(), gp);
    AMP_CHECK(gf_in && ggml_in, "reload synthetic gguf");

    amp::AmpTopology topo;
    topo.pis_groups.push_back({ "blk.0.attn_norm.weight", { "blk.0.attn_q.weight", "blk.0.attn_k.weight" }, K });
    topo.swiglu_triplets.push_back({ "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", 0u, 0u });
    topo.head_norm_folds.push_back({ "blk.0.ssm_norm.weight", "blk.0.ssm_out.weight", 128 });

    std::unordered_map<std::string, ggml_type> target_types = {
        { "blk.0.attn_q.weight",   GGML_TYPE_AIT4_U },
        { "blk.0.attn_k.weight",   GGML_TYPE_AIT4_U },
        { "blk.0.ffn_gate.weight", GGML_TYPE_AIT4_U },
        { "blk.0.ffn_up.weight",   GGML_TYPE_AIT4_U },
        { "blk.0.ffn_down.weight", GGML_TYPE_AIT4_U },
        { "blk.0.ssm_out.weight",  GGML_TYPE_AIT4_U },
    };

    amp::AmpFoldPlan plan;
    amp::AmpFoldOptions fopts;
    std::string ferr;
    AMP_CHECK(amp::amp_compute_fold_plan(tmp_gguf.string(), gf_in, ggml_in, nullptr, topo, target_types, fopts, plan, &ferr),
              "amp_compute_fold_plan succeeded");
    AMP_CHECK(plan.n_pis_folded == 1 && plan.n_swiglu_folded == 1 && plan.n_head_norm_folded == 1,
              "all 3 algebraic fold types executed");
    AMP_CHECK(plan.max_invariance_err < 1e-5, "PIS algebraic invariance exact (< 1e-5)");

    // Verify SwiGLU (W_down' * (W_up' * x)) == (W_down * (W_up * x))!
    std::vector<float> W_up_f(reinterpret_cast<float *>(tu->data), reinterpret_cast<float *>(tu->data) + F * K);
    std::vector<float> W_dn_f(reinterpret_cast<float *>(td->data), reinterpret_cast<float *>(td->data) + K * F);
    amp::amp_apply_fold_to_slice(plan, "blk.0.ffn_up.weight", -1, F, K, W_up_f.data(), nullptr, nullptr);
    amp::amp_apply_fold_to_slice(plan, "blk.0.ffn_down.weight", -1, K, F, W_dn_f.data(), nullptr, nullptr);

    std::vector<double> x((size_t) K);
    for (int64_t i = 0; i < K; ++i) x[(size_t) i] = nd(rng) * 10.0;
    std::vector<double> h_orig((size_t) F, 0.0), h_fold((size_t) F, 0.0);
    const float * wu0 = reinterpret_cast<const float *>(tu->data);
    const float * wd0 = reinterpret_cast<const float *>(td->data);
    for (int64_t r = 0; r < F; ++r) {
        for (int64_t c = 0; c < K; ++c) {
            h_orig[(size_t) r] += (double) wu0[r * K + c] * x[(size_t) c];
            h_fold[(size_t) r] += (double) W_up_f[(size_t) r * (size_t) K + (size_t) c] * x[(size_t) c];
        }
    }
    double num = 0.0, den = 0.0;
    for (int64_t r = 0; r < K; ++r) {
        double yo = 0.0, yf = 0.0;
        for (int64_t c = 0; c < F; ++c) {
            yo += (double) wd0[r * F + c] * h_orig[(size_t) c];
            yf += (double) W_dn_f[(size_t) r * (size_t) F + (size_t) c] * h_fold[(size_t) c];
        }
        num += (yo - yf) * (yo - yf);
        den += yo * yo;
    }
    const double sw_rel = std::sqrt(num / std::max(den, 1e-30));
    AMP_CHECK(sw_rel < 1e-5, "SwiGLU algebraic fold exact (< 1e-5)");

    gguf_free(gf_in);
    ggml_free(ggml_in);
    ggml_free(mctx);
    fs::remove(tmp_gguf, ec);
    printf("  [PASS] test_fold_invariance_on_gguf (pis_err=%.2e, swiglu_err=%.2e)\n",
           plan.max_invariance_err, sw_rel);
}

static void test_syrk_and_moe_math(bool cpu_only) {
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    const int64_t K = 192, N = 64, lda = 208;
    std::vector<float> X((size_t) N * (size_t) lda, 0.0f);
    for (int64_t t = 0; t < N; ++t) {
        for (int64_t c = 0; c < K; ++c) {
            const float scale = (c == 17 || c == 141) ? 25.0f : 1.0f;
            X[(size_t) t * (size_t) lda + (size_t) c] = nd(rng) * scale;
        }
    }

    const size_t n_tri = (size_t) K * (size_t) (K + 1) / 2u;
    std::vector<double> H_cpu(n_tri, 0.0), d_cpu((size_t) K, 0.0);
    AMP_CHECK(amp::amp_cal_cpu_syrk_upper(X.data(), K, N, lda, H_cpu.data(), d_cpu.data(), 4), "cpu syrk");

    double ref_0_17 = 0.0, ref_141_141 = 0.0;
    for (int64_t t = 0; t < N; ++t) {
        ref_0_17    += (double) X[(size_t) t * (size_t) lda + 0] * (double) X[(size_t) t * (size_t) lda + 17];
        ref_141_141 += (double) X[(size_t) t * (size_t) lda + 141] * (double) X[(size_t) t * (size_t) lda + 141];
    }
    AMP_CHECK(std::abs(H_cpu[17] - ref_0_17) < 1e-8, "cpu syrk offdiag exact");
    AMP_CHECK(std::abs(d_cpu[141] - ref_141_141) < 1e-8, "cpu syrk diag exact");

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

    // Test src1_ne1 == 1 MoE layout (ffn_gate/up_exps) + strided ids (ids_nb1_i > topk)!
    {
        const int64_t ids_stride = topk + 2;
        std::vector<float> Xm1((size_t) Nm * (size_t) Km);
        for (float & v : Xm1) v = nd(rng);
        std::vector<int32_t> ids_s((size_t) Nm * (size_t) ids_stride, -1);
        for (int64_t t = 0; t < Nm; ++t) {
            ids_s[(size_t) t * (size_t) ids_stride + 0] = (int32_t) ((t * 3 + 1) % Em);
            ids_s[(size_t) t * (size_t) ids_stride + 1] = (int32_t) ((t * 5 + 2) % Em);
        }
        std::vector<double> d1((size_t) Em * (size_t) Km, 0.0);
        std::vector<uint64_t> c1((size_t) Em, 0u);
        AMP_CHECK(amp::amp_cal_cpu_moe_diag(
            Xm1.data(), ids_s.data(), Km, /*src1_ne1=*/1, Km, Km, topk, Nm, ids_stride, Em,
            d1.data(), c1.data()), "cpu moe ne1==1 strided ids diag");
        std::vector<double> p1(n_trim, 0.0), e1((size_t) Em * n_trim, 0.0);
        std::vector<uint64_t> c2((size_t) Em, 0u);
        AMP_CHECK(amp::amp_cal_cpu_moe_small_k_full(
            Xm1.data(), ids_s.data(), Km, /*src1_ne1=*/1, Km, Km, topk, Nm, ids_stride, Em,
            p1.data(), e1.data(), c2.data()), "cpu moe ne1==1 strided ids full");
        AMP_CHECK(c1 == c2 && c1 == m_cnt_cpu, "cpu moe ne1==1 counts match");
        // Verify expert diag extracted from e1 matches d1 exactly
        double max_diff = 0.0;
        for (int64_t ex = 0; ex < Em; ++ex) {
            size_t pos = 0;
            for (int64_t r = 0; r < Km; ++r) {
                max_diff = std::max(max_diff, std::abs(e1[(size_t) ex * n_trim + pos] - d1[(size_t) ex * (size_t) Km + (size_t) r]));
                pos += (size_t) (Km - r);
            }
        }
        AMP_CHECK(max_diff < 1e-8, "cpu moe ne1==1 diag matches full upper tri diag");
    }

    // B3 non-contiguous / permuted 3D src1 gather test (nb0 != sizeof(float) AND nb2 != ne1*nb1)
    {
        // Underlying storage [A=5, B=7, C=4] floats; view transposed as [K=4, ne1=5, ne2=3] with gaps!
        const int64_t A = 5, B = 7, C = 4;
        std::vector<float> raw((size_t) (A * B * C));
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = (float) i * 0.25f - 3.0f;
        const size_t nb0 = sizeof(float);             // stride along C
        const size_t nb1 = (size_t) (B * C) * sizeof(float); // stride along A (non-adjacent!)
        const size_t nb2 = (size_t) C * sizeof(float);       // stride along B (permuted!)
        std::vector<float> gathered;
        AMP_CHECK(amp::amp_cal_gather_strided_f32(
            reinterpret_cast<const char *>(raw.data()), raw.size() * sizeof(float),
            /*K=*/C, /*ne1=*/A, /*ne2=*/3, /*ne3=*/1, nb0, nb1, nb2, 0, gathered), "B3 strided gather succeeds");
        bool exact = (gathered.size() == (size_t) (A * 3 * C));
        for (int64_t i2 = 0; i2 < 3 && exact; ++i2) {
            for (int64_t i1 = 0; i1 < A && exact; ++i1) {
                for (int64_t i0 = 0; i0 < C && exact; ++i0) {
                    const float expected = raw[(size_t) ((i1 * B + i2) * C + i0)];
                    const float got = gathered[(size_t) ((i2 * A + i1) * C + i0)];
                    if (got != expected) exact = false;
                }
            }
        }
        AMP_CHECK(exact, "B3 permuted 3D src1 gather exact");
    }

#ifdef GGML_USE_CUDA
    if (!cpu_only) {
        amp::AmpCalCudaCtx cu;
        std::string cu_err;
        if (cu.init(-1, &cu_err)) {
            std::vector<double> H_gpu_tiled(n_tri, 0.0), d_gpu_tiled((size_t) K, 0.0);
            float * d_X = nullptr;
            AMP_CHECK(cudaMalloc(&d_X, X.size() * sizeof(float)) == cudaSuccess, "cudaMalloc d_X");
            AMP_CHECK(cudaMemcpy(d_X, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D d_X");
            AMP_CHECK(cu.accumulate_syrk_upper(d_X, true, K, N, lda, H_gpu_tiled.data(), d_gpu_tiled.data(), 64),
                      "gpu tiled syrk");
            cudaFree(d_X);

            double max_rel = 0.0;
            for (size_t i = 0; i < n_tri; ++i) {
                max_rel = std::max(max_rel, std::abs(H_cpu[i] - H_gpu_tiled[i]) / std::max(1.0, std::abs(H_cpu[i])));
            }
            // cuBLAS SGEMM runs in FP32 while CPU ref accumulates in FP64 (with 25x outlier channels, ~2e-5 is expected FP32 precision).
            AMP_CHECK(max_rel < 1e-4, "gpu tiled syrk matches cpu fp64 (< 1e-4)");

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

static void test_quantize_e2e_cli(const std::string & self_exe, bool cpu_only) {
    const fs::path bin_dir = fs::path(self_exe).parent_path();
    fs::path q_exe = bin_dir / "llama-amp-quantize";
#if defined(_WIN32)
    q_exe = bin_dir / "llama-amp-quantize.exe";
#endif
    if (!fs::exists(q_exe)) {
        printf("  [SKIP] test_quantize_e2e_cli (%s not found alongside test binary)\n", q_exe.string().c_str());
        return;
    }

    const fs::path tmp_dir = fs::temp_directory_path() / "test_amp_quant_e2e";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    const fs::path src_gguf = tmp_dir / "tiny_src.gguf";
    const fs::path out_gguf = tmp_dir / "tiny_out.gguf";

    // Build a synthetic multi-tensor F32 GGUF with embd, output head, norms, hyper-connection, and SwiGLU MLP.
    struct ggml_init_params mp = { 64u * 1024u * 1024u, nullptr, false };
    struct ggml_context * mctx = ggml_init(mp);
    std::mt19937 rng(2026u);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    auto make_t = [&](const char * name, int64_t K, int64_t M) {
        ggml_tensor * t = (M == 1) ? ggml_new_tensor_1d(mctx, GGML_TYPE_F32, K)
                                   : ggml_new_tensor_2d(mctx, GGML_TYPE_F32, K, M);
        ggml_set_name(t, name);
        float * p = reinterpret_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) p[i] = (M == 1) ? 1.0f : nd(rng);
        return t;
    };

    struct gguf_context * gf = gguf_init_empty();
    gguf_set_val_str(gf, "general.architecture", "llama");
    gguf_set_val_u32(gf, "llama.block_count", 2u);
    gguf_set_val_u32(gf, "llama.attention.head_count_kv", 4u);
    gguf_set_val_u32(gf, "llama.attention.key_length", 128u);

    gguf_add_tensor(gf, make_t("token_embd.weight", 512, 256));
    gguf_add_tensor(gf, make_t("output_norm.weight", 512, 1));
    gguf_add_tensor(gf, make_t("output.weight", 512, 256));
    for (int L = 0; L < 2; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        gguf_add_tensor(gf, make_t((p + "attn_norm.weight").c_str(), 512, 1));
        gguf_add_tensor(gf, make_t((p + "hc_attn_up.weight").c_str(), 512, 128));
        gguf_add_tensor(gf, make_t((p + "ffn_gate.weight").c_str(), 512, 256));
        gguf_add_tensor(gf, make_t((p + "ffn_up.weight").c_str(), 512, 256));
        gguf_add_tensor(gf, make_t((p + "ffn_down.weight").c_str(), 256, 512));
    }
    gguf_write_to_file(gf, src_gguf.string().c_str(), false);
    gguf_free(gf);
    ggml_free(mctx);

    // User-supplied --work-dir containing a user sentinel file MUST NEVER be deleted!
    const fs::path user_work = tmp_dir / "user_existing_dir";
    fs::create_directories(user_work, ec);
    const fs::path sentinel_file = user_work / "user_important.txt";
    {
        std::ofstream sf(sentinel_file);
        sf << "do not delete me\n";
    }
    const fs::path log1 = tmp_dir / "run1.log";
    const fs::path log2 = tmp_dir / "run2.log";
    const fs::path log3 = tmp_dir / "run3.log";

    auto read_all = [](const fs::path & p) -> std::string {
        std::ifstream f(p);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };

    auto run_shell = [](const std::string & cmd) -> int {
        return run_cmd(cmd.c_str());
    };

    // Run 1: full encode + keep checkpoint shards
    const std::string base_cmd = "\"" + q_exe.string() + "\" -m \"" + src_gguf.string() + "\" -o \"" + out_gguf.string() +
                                 "\" --work-dir \"" + user_work.string() +
                                 "\" --bpw 4.0 --no-cal --allow-unweighted --quality fast --draft-encode --smoke-tokens 0" +
                                 (cpu_only ? " --cpu-only -t 16" : "");
    const int rc1 = run_shell(base_cmd + " --keep-work > \"" + log1.string() + "\" 2>&1");
    AMP_CHECK(rc1 == 0, "llama-amp-quantize Run 1 exited 0");
    AMP_CHECK(fs::exists(sentinel_file), "sentinel file intact after Run 1");

    // Run 2: identical options -> instant checkpoint resume (keeping work for Run 3 mismatch check)
    const int rc2 = run_shell(base_cmd + " --keep-work > \"" + log2.string() + "\" 2>&1");
    const std::string out2 = read_all(log2);
    AMP_CHECK(rc2 == 0 && out2.find("resumed=10") != std::string::npos,
              "identical-config Run 2 resumes all 10 shards");

    // Run 3: changed option (--no-fold) WITHOUT --keep-work -> MUST reject stale shards (resumed=0) AND preserve user_work sentinel!
    const int rc3 = run_shell(base_cmd + " --no-fold > \"" + log3.string() + "\" 2>&1");
    const std::string out3 = read_all(log3);
    AMP_CHECK(rc3 == 0 && out3.find("resumed=0") != std::string::npos,
              "changed-config Run 3 rejects stale shards and re-encodes");
    AMP_CHECK(fs::exists(sentinel_file), "user-supplied --work-dir sentinel file preserved after cleanup");

    // Inspect output GGUF metadata & tensor types!
    struct ggml_context * ggml_out = nullptr;
    struct gguf_init_params gp = { true, &ggml_out };
    struct gguf_context * gf_out = gguf_init_from_file(out_gguf.string().c_str(), gp);
    AMP_CHECK(gf_out && ggml_out, "output GGUF opens cleanly");
    if (gf_out && ggml_out) {
        const ggml_tensor * te = ggml_get_tensor(ggml_out, "token_embd.weight");
        const ggml_tensor * th = ggml_get_tensor(ggml_out, "blk.0.hc_attn_up.weight");
        const ggml_tensor * to = ggml_get_tensor(ggml_out, "output.weight");
        const ggml_tensor * tg = ggml_get_tensor(ggml_out, "blk.0.ffn_gate.weight");
        const ggml_tensor * tu = ggml_get_tensor(ggml_out, "blk.0.ffn_up.weight");
        AMP_CHECK(te && te->type == GGML_TYPE_Q8_0, "e2e token_embd == Q8_0");
        AMP_CHECK(th && th->type == GGML_TYPE_Q8_0, "e2e hc_attn_up == Q8_0");
        AMP_CHECK(to && ai4_v3_is_v3_type(to->type) && amp::amp_format_eff_bpw(to->type) >= 5.0, "e2e output.weight >= 5-bit AmpInt+");
        AMP_CHECK(tg && tu && tg->type == tu->type && tg->type == GGML_TYPE_Q8_0, "e2e small-tensor structural guardrail + SwiGLU paired");
        if (to && (int) to->type >= 110 && (int) to->type <= 117) {
            const int64_t vid = gguf_find_key(gf_out, "ait.format_version");
            AMP_CHECK(vid >= 0 && gguf_get_val_u32(gf_out, vid) == 2u, "e2e ait.format_version == 2 emitted");
            const std::string mk = "ait.multiplier." + std::to_string((int) to->type);
            const int64_t mid = gguf_find_key(gf_out, mk.c_str());
            AMP_CHECK(mid >= 0 && gguf_get_val_u32(gf_out, mid) == ai4_v3_aitk_mul(to->type), "e2e ait.multiplier emitted");
        }
        gguf_free(gf_out);
        ggml_free(ggml_out);
    }

    // --shard-worker: 2 workers share one work dir, then a normal pass assembles; result must equal a plain single-process encode byte for byte.
    {
        const fs::path ref_out = tmp_dir / "ref_out.gguf", par_out = tmp_dir / "par_out.gguf";
        const fs::path w_ref = tmp_dir / "w_ref", w_par = tmp_dir / "w_par";
        const std::string common = " --bpw 4.0 --no-cal --allow-unweighted --quality fast --draft-encode --smoke-tokens 0" + std::string(cpu_only ? " --cpu-only -t 16" : "");
        const std::string qb = "\"" + q_exe.string() + "\" -m \"" + src_gguf.string() + "\"";
        const int rr = run_shell(qb + " -o \"" + ref_out.string() + "\" --work-dir \"" + w_ref.string() + "\"" + common + " > \"" + (tmp_dir / "ref.log").string() + "\" 2>&1");
        const fs::path w_a = tmp_dir / "w_a", w_b = tmp_dir / "w_b";
        // two workers at the SAME time, each with its own work dir (the per-work-dir lock forbids sharing)
        const std::string wcmd0 = qb + " -o \"" + (tmp_dir / "w0.gguf").string() + "\" --work-dir \"" + w_a.string() + "\" --keep-work --shard-worker 2 0" + common + " > \"" + (tmp_dir / "w0.log").string() + "\" 2>&1";
        const std::string wcmd1 = qb + " -o \"" + (tmp_dir / "w1.gguf").string() + "\" --work-dir \"" + w_b.string() + "\" --keep-work --shard-worker 2 1" + common + " > \"" + (tmp_dir / "w1.log").string() + "\" 2>&1";
        int w0 = -1, w1 = -1;
        std::thread th0([&]() { w0 = run_shell(wcmd0); });
        std::thread th1([&]() { w1 = run_shell(wcmd1); });
        th0.join(); th1.join();
        AMP_CHECK(w0 == 0 && w1 == 0, "two concurrent shard workers (own work dirs) both exit 0");
        // merge both workers' shards into the assembling pass's work dir
        fs::create_directories(w_par, ec);
        size_t n_sh = 0;
        for (const auto & wd : { w_a, w_b }) {
            for (const auto & e : fs::recursive_directory_iterator(wd, ec)) {
                if (e.is_regular_file() && e.path().extension() == ".shard") {
                    const fs::path rel = fs::relative(e.path(), wd);
                    fs::create_directories((w_par / rel).parent_path(), ec);
                    fs::copy_file(e.path(), w_par / rel, fs::copy_options::skip_existing, ec);
                    ++n_sh;
                }
            }
        }
        AMP_CHECK(n_sh > 0, "workers produced shards");
        const int wa = run_shell(qb + " -o \"" + par_out.string() + "\" --work-dir \"" + w_par.string() + "\" --keep-work" + common + " > \"" + (tmp_dir / "wa.log").string() + "\" 2>&1");
        AMP_CHECK(rr == 0 && wa == 0, "shard-worker: reference and assembling pass exit 0");
        AMP_CHECK(!fs::exists(tmp_dir / "w0.gguf") && !fs::exists(tmp_dir / "w1.gguf"), "shard-worker leaves no scratch output");
        const std::string a = read_all(ref_out), b = read_all(par_out);
        AMP_CHECK(!a.empty() && a == b, "shard-worker pipeline output is byte-identical to a single-process encode");
        AMP_CHECK(read_all(tmp_dir / "wa.log").find("encoded=0") != std::string::npos, "assembling pass resumed every encoded tensor from worker shards");
    }

    fs::remove_all(tmp_dir, ec);
    printf("  [PASS] test_quantize_e2e_cli (encode + resume + AIT format-2 metadata verified)\n");
}

static void test_v10_presets_and_plan_cli(const std::string & self_exe) {
    // 1. Test mckp_allow_passthrough_fp4 scoring on synthetic NVFP4 tensor
    {
        std::vector<amp::AmpAllocTensorInfo> ts;
        amp::AmpAllocTensorInfo t0;
        t0.name = "blk.0.ffn_down.weight"; t0.ne[0] = 2048; t0.ne[1] = 2048; t0.ne[2] = 1;
        t0.src_type = GGML_TYPE_NVFP4; t0.layer_idx = 0; t0.is_linear = true;
        ts.push_back(t0);

        amp::AmpAllocOptions o_pass;
        o_pass.target_bpw = 4.6;
        o_pass.mckp_allow_passthrough_fp4 = true;
        const amp::AmpAllocResult r_pass = amp::amp_allocate_mixed_precision(ts, nullptr, nullptr, o_pass);
        AMP_CHECK(r_pass.ok && r_pass.target_types.at(t0.name) == GGML_TYPE_NVFP4,
                  "mckp_allow_passthrough_fp4 selects verbatim NVFP4 at 0.0 error");
        AMP_CHECK(r_pass.est_total_kld == 0.0, "NVFP4 passthrough contributes 0.0 estimated KLD");
    }

    // 2. Test --preset + overrides + --dump-plan / --plan-file CLI behavior
    const fs::path bin_dir = fs::path(self_exe).parent_path();
    fs::path q_exe = bin_dir / "llama-amp-quantize";
#if defined(_WIN32)
    q_exe = bin_dir / "llama-amp-quantize.exe";
#endif
    if (!fs::exists(q_exe)) {
        printf("  [PASS] test_v10_presets_and_plan_cli (allocator passthrough ok; CLI binary skipped)\n");
        return;
    }

    const fs::path tmp_dir = fs::temp_directory_path() / "test_amp_v10_presets";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    const fs::path src_gguf = tmp_dir / "preset_src.gguf";

    struct ggml_init_params mp = { 64u * 1024u * 1024u, nullptr, false };
    struct ggml_context * mctx = ggml_init(mp);
    auto make_t = [&](const char * name, int64_t K, int64_t M) {
        ggml_tensor * t = (M == 1) ? ggml_new_tensor_1d(mctx, GGML_TYPE_F32, K)
                                   : ggml_new_tensor_2d(mctx, GGML_TYPE_F32, K, M);
        ggml_set_name(t, name);
        float * p = reinterpret_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) p[i] = (M == 1) ? 1.0f : 0.01f * (float) ((i % 7) - 3);
        return t;
    };
    struct gguf_context * gf = gguf_init_empty();
    gguf_set_val_str(gf, "general.architecture", "llama");
    gguf_set_val_u32(gf, "llama.block_count", 2u);
    gguf_set_val_u32(gf, "llama.attention.head_count_kv", 4u);
    gguf_set_val_u32(gf, "llama.attention.key_length", 128u);
    gguf_add_tensor(gf, make_t("token_embd.weight", 512, 256));
    gguf_add_tensor(gf, make_t("output_norm.weight", 512, 1));
    gguf_add_tensor(gf, make_t("output.weight", 512, 256));
    gguf_add_tensor(gf, make_t("blk.0.attn_norm.weight", 512, 1));
    gguf_add_tensor(gf, make_t("blk.0.hc_attn_up.weight", 512, 128));
    gguf_add_tensor(gf, make_t("blk.0.ffn_gate.weight", 1024, 2048));
    gguf_add_tensor(gf, make_t("blk.0.ffn_up.weight", 1024, 2048));
    gguf_add_tensor(gf, make_t("blk.0.ffn_down.weight", 2048, 1024));
    gguf_write_to_file(gf, src_gguf.string().c_str(), false);
    gguf_free(gf);
    ggml_free(mctx);

    auto read_all = [](const fs::path & p) -> std::string {
        std::ifstream f(p);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };
    const std::string qb = "\"" + q_exe.string() + "\" -m \"" + src_gguf.string() + "\" --no-cal --allow-unweighted --dry-run";
    const fs::path plan_p = tmp_dir / "plan.txt";
    const fs::path plan2_p = tmp_dir / "plan2.txt";

    const int rc1 = run_cmd((qb + " --preset balanced46 --dump-plan \"" + plan_p.string() + "\" > \"" + (tmp_dir / "l1.txt").string() + "\" 2>&1").c_str());
    const std::string l1 = read_all(tmp_dir / "l1.txt");
    const std::string p1 = read_all(plan_p);
    AMP_CHECK(rc1 == 0 &&
              l1.find("Preset 'balanced46': bpw=4.60 always_on_ai8h=OFF quant_unobs=ON agentic_protect=ON unpair_hi=ON embd=q8_0 cal_w=1.5/1.5") != std::string::npos,
              "--preset balanced46 resolves exact defaults (q8_0 embd + 1.5/1.5 weights)");
    AMP_CHECK(p1.find("token_embd.weight q8_0") != std::string::npos &&
              p1.find("output.weight ai8h") != std::string::npos,
              "--dump-plan writes token_embd.weight q8_0 and output.weight ai8h at balanced46");

    const int rc2 = run_cmd((qb + " --preset hq65 > \"" + (tmp_dir / "l2.txt").string() + "\" 2>&1").c_str());
    const std::string l2 = read_all(tmp_dir / "l2.txt");
    AMP_CHECK(rc2 == 0 &&
              l2.find("Preset 'hq65': bpw=6.50 always_on_ai8h=ON quant_unobs=ON agentic_protect=ON unpair_hi=ON embd=q8_0 cal_w=1.5/1.5") != std::string::npos,
              "--preset hq65 selects ai8h + q8_0 embedding + 1.5/1.5 weights");

    const int rc_ag = run_cmd((qb + " --preset agentic > \"" + (tmp_dir / "lag.txt").string() + "\" 2>&1").c_str());
    const std::string lag = read_all(tmp_dir / "lag.txt");
    AMP_CHECK(rc_ag == 0 &&
              lag.find("Preset 'agentic': bpw=4.60 always_on_ai8h=OFF quant_unobs=ON agentic_protect=ON unpair_hi=ON embd=q8_0 cal_w=4.0/3.0") != std::string::npos,
              "--preset agentic opts into 4.0/3.0 structural/entropy weights");

    const int rc3 = run_cmd((qb + " --preset dense55 --bpw 4.8 --no-always-on-ai8h --embd-fmt keep > \"" + (tmp_dir / "l3.txt").string() + "\" 2>&1").c_str());
    const std::string l3 = read_all(tmp_dir / "l3.txt");
    AMP_CHECK(rc3 == 0 &&
              l3.find("Preset 'dense55': bpw=4.80 always_on_ai8h=OFF quant_unobs=ON agentic_protect=ON unpair_hi=ON embd=keep cal_w=1.5/1.5") != std::string::npos,
              "explicit CLI overrides beat --preset defaults");

    // Verify --plan-file valid overrides round-trip cleanly into --dump-plan (case-insensitive type parsing)
    {
        std::ofstream pof(plan_p, std::ios::binary | std::ios::trunc);
        pof << "# custom plan override\n";
        pof << "token_embd.weight q6_k # allow explicit q6_k embed\n";
        pof << "blk.0.ffn_gate.weight q6_k\n";
    }
    const int rc4 = run_cmd((qb + " --bpw 4.0 --plan-file \"" + plan_p.string() + "\" --dump-plan \"" + plan2_p.string() + "\" > \"" + (tmp_dir / "l4.txt").string() + "\" 2>&1").c_str());
    const std::string p2 = read_all(plan2_p);
    AMP_CHECK(rc4 == 0 &&
              p2.find("token_embd.weight q6_K") != std::string::npos &&
              p2.find("blk.0.ffn_gate.weight q6_K") != std::string::npos,
              "--plan-file valid overrides applied into --dump-plan");

    // Verify --plan-file strict error rejections & --force-plan bypasses
    auto run_plan_case = [&](const char * name, const std::string & content, const std::string & extra_flags, int tag) -> int {
        (void) name;
        const fs::path pp = tmp_dir / ("bad_plan_" + std::to_string(tag) + ".txt");
        {
            std::ofstream pof(pp, std::ios::binary | std::ios::trunc);
            pof << content;
        }
        return run_cmd((qb + " " + extra_flags + " --plan-file \"" + pp.string() + "\" > \"" +
                            (tmp_dir / ("lp_" + std::to_string(tag) + ".txt")).string() + "\" 2>&1").c_str());
    };
    AMP_CHECK(run_plan_case("dup", "blk.0.ffn_gate.weight q8_0\nblk.0.ffn_gate.weight q6_k\n", "--bpw 4.0", 1) != 0,
              "--plan-file rejects duplicate tensor keys");
    AMP_CHECK(run_plan_case("unk", "blk.99.does_not_exist.weight q8_0\n", "--bpw 4.0", 2) != 0,
              "--plan-file rejects unknown tensor names");
    AMP_CHECK(run_plan_case("extra", "blk.0.ffn_gate.weight q8_0 junk_tok\n", "--bpw 4.0", 3) != 0,
              "--plan-file rejects trailing extra tokens");
    AMP_CHECK(run_plan_case("embd_slab16", "token_embd.weight AIT4_U2_512\n", "--bpw 4.0 --force-plan", 4) != 0,
              "--plan-file always rejects slab16 on token_embd even with --force-plan");
    AMP_CHECK(run_plan_case("norm1d", "output_norm.weight q8_0\n", "--bpw 4.0 --force-plan", 5) != 0,
              "--plan-file always rejects requantizing 1D norm even with --force-plan");
    AMP_CHECK(run_plan_case("floor_block", "output.weight aif35_v3\n", "--bpw 4.6", 6) != 0,
              "--plan-file rejects output.weight downgrade below 5.0 floor without --force-plan");
    AMP_CHECK(run_plan_case("floor_force", "output.weight aif35_v3\n", "--bpw 4.6 --force-plan", 7) == 0,
              "--force-plan allows --plan-file guardrail floor override with qualified format");
    AMP_CHECK(run_plan_case("dead_117", "output.weight AIT4_U\n", "--bpw 4.6 --force-plan --allow-exp-formats", 71) != 0,
              "--plan-file rejects dead format 117 (AIT4_U) on non-Inkling arch even with --force-plan --allow-exp-formats");
    AMP_CHECK(run_plan_case("fixed_block", "blk.0.hc_attn_up.weight ai65nl\n", "--bpw 4.6", 8) != 0,
              "--plan-file rejects fixed structural tensor override without --force-plan");
    AMP_CHECK(run_plan_case("fixed_force", "blk.0.hc_attn_up.weight ai65nl\n", "--bpw 4.6 --force-plan", 9) == 0,
              "--force-plan allows fixed structural tensor override");
    {
        const int rc_alias = run_cmd((qb + " --bpw 4.0 --dump-plan \"" + src_gguf.string() + "\" > \"" + (tmp_dir / "lalias.txt").string() + "\" 2>&1").c_str());
        AMP_CHECK(rc_alias != 0 && fs::file_size(src_gguf) > 1000u,
                  "--dump-plan rejects aliasing -m model path without clobbering");
        // 6M allocatable FFN params: ~2.6 MiB base + 16 MiB header = ~18.6 MiB < 19.5 MiB, while Q8_0 gate+up pushes to ~21.5 MiB!
        const uint64_t tight_bytes = 19500000ULL;
        const std::string over_flags = "--target-bytes " + std::to_string(tight_bytes);
        AMP_CHECK(run_plan_case("budget_block", "blk.0.ffn_gate.weight q8_0\nblk.0.ffn_up.weight q8_0\n", over_flags, 10) != 0,
                  "--plan-file rejects exceeding explicit --target-bytes without --force-plan");
        AMP_CHECK(run_plan_case("budget_force", "blk.0.ffn_gate.weight q8_0\nblk.0.ffn_up.weight q8_0\n", over_flags + " --force-plan", 11) == 0,
                  "--force-plan allows --plan-file exceeding explicit --target-bytes");
    }

    fs::remove_all(tmp_dir, ec);
    printf("  [PASS] test_v10_presets_and_plan_cli (presets + agentic + dump/load plan + strict validation/--force-plan)\n");
}

static void test_mixed_nvfp4_q8_bf16_calibration_and_quant(const std::string & self_exe, bool cpu_only) {
    // 1. Verify calibratable-weight predicate covers F32, F16, BF16, Q8_0, NVFP4, MXFP4
    AMP_CHECK(amp::amp_type_is_calibratable_weight(GGML_TYPE_F32),   "F32 calibratable");
    AMP_CHECK(amp::amp_type_is_calibratable_weight(GGML_TYPE_F16),   "F16 calibratable");
    AMP_CHECK(amp::amp_type_is_calibratable_weight(GGML_TYPE_BF16),  "BF16 calibratable");
    AMP_CHECK(amp::amp_type_is_calibratable_weight(GGML_TYPE_Q8_0),  "Q8_0 calibratable");
    AMP_CHECK(amp::amp_type_is_calibratable_weight(GGML_TYPE_NVFP4), "NVFP4 calibratable");
    AMP_CHECK(amp::amp_type_is_calibratable_weight(GGML_TYPE_MXFP4), "MXFP4 calibratable");

    // 2. Perturbation roundtrip on BF16, Q8_0, NVFP4, MXFP4 (0 NaNs, finite delta)
    const int64_t K = 256, M = 32;
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = nd(rng);

    const ggml_type test_types[] = { GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_NVFP4, GGML_TYPE_MXFP4 };
    for (ggml_type tt : test_types) {
        const size_t row_b = ggml_row_size(tt, K);
        std::vector<uint8_t> clean((size_t) M * row_b);
        if (tt == GGML_TYPE_BF16) {
            ggml_fp32_to_bf16_row_ref(W.data(), reinterpret_cast<ggml_bf16_t *>(clean.data()), M * K);
        } else {
            ggml_quantize_init(tt);
            const size_t got = ggml_quantize_chunk(tt, W.data(), clean.data(), 0, M, K, nullptr);
            AMP_CHECK(got == clean.size(), "quantize synthetic source weight");
        }
        std::vector<uint8_t> noisy;
        AMP_CHECK(amp::amp_cal_perturb_raw_tensor((int32_t) tt, "blk.0.ffn_gate.weight", K, M, 1, 1, clean, nullptr, 0.015, noisy),
                  "perturb_raw_tensor succeeds for mixed precision dtype");
        AMP_CHECK(noisy.size() == clean.size() && noisy != clean, "perturbed bytes differ from clean");

        const auto * tr = ggml_get_type_traits(tt);
        std::vector<float> deq((size_t) K);
        size_t nans = 0;
        for (int64_t r = 0; r < M; ++r) {
            if (tt == GGML_TYPE_BF16) ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(noisy.data() + (size_t) r * row_b), deq.data(), K);
            else tr->to_float(noisy.data() + (size_t) r * row_b, deq.data(), K);
            for (float v : deq) if (!std::isfinite(v)) ++nans;
        }
        AMP_CHECK(nans == 0, "0 NaNs after mixed-dtype perturbation");
    }

    // 3. Allocator checks: NVFP4/MXFP4 never upsampled above source precision, and --preserve-nvfp4 keeps verbatim
    std::vector<amp::AmpAllocTensorInfo> inv;
    auto add_info = [&](const char * nm, int64_t k, int64_t m, ggml_type st, uint32_t role, int32_t layer) {
        amp::AmpAllocTensorInfo ti;
        ti.name = nm; ti.ne[0] = k; ti.ne[1] = m; ti.ne[2] = 1; ti.ne[3] = 1;
        ti.src_type = st; ti.role_flags = role; ti.layer_idx = layer; ti.is_linear = (m > 1);
        inv.push_back(ti);
    };
    add_info("token_embd.weight", 512, 256, GGML_TYPE_Q8_0, amp::AMP_ROLE_EMBED, -1);
    add_info("output.weight",     512, 256, GGML_TYPE_BF16, amp::AMP_ROLE_OUTPUT, -1);
    add_info("blk.0.attn_q.weight", 512, 512, GGML_TYPE_Q8_0,  amp::AMP_ROLE_ATTN, 0);
    add_info("blk.0.ffn_gate.weight", 512, 512, GGML_TYPE_NVFP4, amp::AMP_ROLE_FFN, 0);
    add_info("blk.0.ffn_up.weight",   512, 512, GGML_TYPE_NVFP4, amp::AMP_ROLE_FFN, 0);
    add_info("blk.0.ffn_down.weight", 512, 512, GGML_TYPE_NVFP4, amp::AMP_ROLE_FFN, 0);

    {
        amp::AmpAllocOptions aopt;
        aopt.target_bpw = 4.0;
        const auto res = amp::amp_allocate_mixed_precision(inv, nullptr, nullptr, aopt);
        AMP_CHECK(res.ok, "mixed BF16+Q8+NVFP4 allocation ok");
        AMP_CHECK(amp::amp_format_eff_bpw(res.target_types.at("blk.0.ffn_down.weight")) <= 4.5 + 1e-6,
                  "native NVFP4 tensor never upsampled above 4.5 bpw");
    }
    {
        amp::AmpAllocOptions aopt;
        aopt.target_bpw = 3.5;
        aopt.preserve_native_fp4 = true;
        const auto res = amp::amp_allocate_mixed_precision(inv, nullptr, nullptr, aopt);
        AMP_CHECK(res.ok && res.target_types.at("blk.0.ffn_down.weight") == GGML_TYPE_NVFP4,
                  "--preserve-nvfp4 keeps native NVFP4 verbatim");
    }

    // 4. End-to-end CLI quantization of a mixed BF16 + Q8_0 + NVFP4 GGUF
    const fs::path bin_dir = fs::path(self_exe).parent_path();
    fs::path q_exe = bin_dir / "llama-amp-quantize";
#if defined(_WIN32)
    q_exe = bin_dir / "llama-amp-quantize.exe";
#endif
    if (fs::exists(q_exe)) {
        const fs::path tmp_dir = fs::temp_directory_path() / "test_amp_mixed_nvfp4";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir, ec);
        const fs::path src_gguf = tmp_dir / "mixed_src.gguf";
        const fs::path out_gguf = tmp_dir / "mixed_out.gguf";

        struct ggml_init_params mp = { 64u * 1024u * 1024u, nullptr, false };
        struct ggml_context * mctx = ggml_init(mp);
        auto make_typed = [&](const char * name, int64_t k, int64_t m, ggml_type tt) {
            ggml_tensor * t = (m == 1) ? ggml_new_tensor_1d(mctx, tt, k) : ggml_new_tensor_2d(mctx, tt, k, m);
            ggml_set_name(t, name);
            std::vector<float> fv((size_t) k * (size_t) m);
            for (size_t i = 0; i < fv.size(); ++i) fv[i] = (m == 1) ? 1.0f : nd(rng);
            if (tt == GGML_TYPE_F32) std::memcpy(t->data, fv.data(), fv.size() * sizeof(float));
            else if (tt == GGML_TYPE_BF16) ggml_fp32_to_bf16_row_ref(fv.data(), reinterpret_cast<ggml_bf16_t *>(t->data), k * m);
            else {
                ggml_quantize_init(tt);
                ggml_quantize_chunk(tt, fv.data(), t->data, 0, m, k, nullptr);
            }
            return t;
        };

        struct gguf_context * gf = gguf_init_empty();
        gguf_set_val_str(gf, "general.architecture", "llama");
        gguf_set_val_u32(gf, "llama.block_count", 1u);
        gguf_set_val_u32(gf, "llama.attention.head_count_kv", 4u);
        gguf_set_val_u32(gf, "llama.attention.key_length", 128u);
        gguf_add_tensor(gf, make_typed("token_embd.weight",     512, 256, GGML_TYPE_Q8_0));
        gguf_add_tensor(gf, make_typed("output_norm.weight",    512,   1, GGML_TYPE_F32));
        gguf_add_tensor(gf, make_typed("output.weight",         512, 256, GGML_TYPE_BF16));
        gguf_add_tensor(gf, make_typed("blk.0.attn_norm.weight",512,   1, GGML_TYPE_F32));
        gguf_add_tensor(gf, make_typed("blk.0.attn_q.weight",   512, 512, GGML_TYPE_Q8_0));
        gguf_add_tensor(gf, make_typed("blk.0.ffn_gate.weight", 512, 512, GGML_TYPE_NVFP4));
        gguf_add_tensor(gf, make_typed("blk.0.ffn_up.weight",   512, 512, GGML_TYPE_NVFP4));
        gguf_add_tensor(gf, make_typed("blk.0.ffn_down.weight", 512, 512, GGML_TYPE_NVFP4));
        gguf_write_to_file(gf, src_gguf.string().c_str(), false);
        gguf_free(gf);
        ggml_free(mctx);

        const std::string cmd = "\"" + q_exe.string() + "\" -m \"" + src_gguf.string() + "\" -o \"" + out_gguf.string() +
                                "\" --bpw 3.0 --no-cal --allow-unweighted --quality fast --draft-encode --smoke-tokens 0" +
                                (cpu_only ? " --cpu-only -t 8" : "") + " > \"" + (tmp_dir / "mix.log").string() + "\" 2>&1";
        const int rc = run_cmd(cmd.c_str());
        AMP_CHECK(rc == 0 && fs::exists(out_gguf), "e2e mixed BF16+Q8+NVFP4 quantization succeeded");
        fs::remove_all(tmp_dir, ec);
    }
    printf("  [PASS] test_mixed_nvfp4_q8_bf16_calibration_and_quant\n");
}

static void test_calib_mix_v2_and_deep100k() {
    amp::AmpCalibMixRecipe r_v2;
    const auto segs_v2 = amp::build_calibration_segments(512u * 1024u, r_v2);
    size_t b_code = 0, b_agent = 0, b_know = 0, b_rag = 0, b_deep = 0, n_deep = 0;
    for (const auto & s : segs_v2) {
        if (s.is_deep) { b_deep += s.text.size(); ++n_deep; }
        else if (s.domain == "coding")    b_code  += s.text.size();
        else if (s.domain == "agentic")   b_agent += s.text.size();
        else if (s.domain == "knowledge") b_know  += s.text.size();
        else if (s.domain == "rag")       b_rag   += s.text.size();
    }
    const double s_tot = (double) (b_code + b_agent + b_know + b_rag);
    AMP_CHECK(n_deep == 2 && b_deep > 32768u, "v2 mix builds 2 continuous deep docs (coding + agentic)");
    AMP_CHECK(b_code / s_tot > 0.35 && b_code / s_tot < 0.45, "v2 mix coding share ~40%");
    AMP_CHECK(b_agent / s_tot > 0.20 && b_agent / s_tot < 0.30, "v2 mix agentic share ~25%");
    AMP_CHECK(b_know / s_tot > 0.15 && b_know / s_tot < 0.25, "v2 mix knowledge share ~20%");
    AMP_CHECK(b_rag / s_tot > 0.10 && b_rag / s_tot < 0.20, "v2 mix rag share ~15%");

    amp::AmpCalibMixRecipe r_leg;
    r_leg.legacy_uniform = true;
    const auto segs_leg = amp::build_calibration_segments(256u * 1024u, r_leg);
    size_t leg_deep = 0;
    for (const auto & s : segs_leg) if (s.is_deep) ++leg_deep;
    AMP_CHECK(leg_deep == 0 && !segs_leg.empty(), "legacy mix has 0 deep segments");

    // Verify native multi-turn chat structure, turns 5-20 tool recovery traces, template formatting, & parse_special tokenization!
    size_t max_agentic_turns = 0;
    for (const auto & s : segs_v2) {
        AMP_CHECK(s.chat_turns.size() >= 3u && s.chat_turns[0].role == "system",
                  "every calib segment starts with system turn");
        AMP_CHECK(s.chat_turns.back().role == "assistant", "every calib segment ends cleanly on assistant turn");
        for (size_t ti = 1; ti < s.chat_turns.size(); ++ti) {
            const char * expect_role = ((ti & 1u) == 1u) ? "user" : "assistant";
            AMP_CHECK(s.chat_turns[ti].role == expect_role, "strict user/assistant alternation in calib chat_turns");
        }
        if (s.domain == "agentic") max_agentic_turns = std::max(max_agentic_turns, s.chat_turns.size());
    }
    AMP_CHECK(max_agentic_turns >= 12u, "agentic calib segments include multi-turn (>=12 turns) tool-recovery traces");

    // Format test with ChatML, Llama-3, and null-template fallback
    const auto agent_it = std::find_if(segs_v2.begin(), segs_v2.end(),
        [](const amp::AmpCalibSegment & s) { return s.domain == "agentic" && s.chat_turns.size() >= 12u; });
    AMP_CHECK(agent_it != segs_v2.end(), "found multi-turn agentic segment");
    if (agent_it != segs_v2.end()) {
        bool used_chatml = false, used_llama3 = false, used_null = true;
        const std::string r_chatml = amp::amp_format_chat_template("chatml", agent_it->chat_turns, false, agent_it->text, &used_chatml);
        const std::string r_llama3 = amp::amp_format_chat_template("llama3", agent_it->chat_turns, false, agent_it->text, &used_llama3);
        const std::string r_null   = amp::amp_format_chat_template(nullptr,  agent_it->chat_turns, false, agent_it->text, &used_null);
        AMP_CHECK(used_chatml && r_chatml.find("<|im_start|>assistant") != std::string::npos &&
                  r_chatml.find("<|im_end|>") != std::string::npos, "chatml template emits real ChatML delimiters");
        AMP_CHECK(used_llama3 && r_llama3.find("<|start_header_id|>assistant<|end_header_id|>") != std::string::npos &&
                  r_llama3.find("<|eot_id|>") != std::string::npos, "llama3 template emits real Llama-3 delimiters");
        AMP_CHECK(!used_null && r_null == agent_it->text, "null template cleanly falls back to seg.text");
    }

    // Live vocab_only synthetic GGUF test: verify parse_special=true tokenizes <|im_start|>/<think> as single control IDs without double BOS!
    {
        const fs::path tmp_voc = fs::temp_directory_path() / "test_amp_chat_vocab.gguf";
        struct gguf_context * gf = gguf_init_empty();
        gguf_set_val_str(gf, "general.architecture", "llama");
        gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
        gguf_set_val_u32(gf, "llama.block_count", 1u);
        gguf_set_val_u32(gf, "llama.embedding_length", 16u);
        gguf_set_val_u32(gf, "llama.feed_forward_length", 32u);
        gguf_set_val_u32(gf, "llama.attention.head_count", 2u);
        gguf_set_val_u32(gf, "llama.attention.head_count_kv", 2u);
        gguf_set_val_u32(gf, "llama.context_length", 128u);

        std::vector<std::string> tok_strs = { "<unk>", "<s>", "</s>" };
        std::vector<int32_t> tok_types = { 2, 3, 3 };
        for (int b = 0; b < 256; ++b) {
            char bname[16];
            snprintf(bname, sizeof(bname), "<0x%02X>", b);
            tok_strs.push_back(bname);
            tok_types.push_back(6); // BYTE
        }
        const int32_t id_im_start = (int32_t) tok_strs.size(); tok_strs.push_back("<|im_start|>"); tok_types.push_back(3);
        const int32_t id_im_end   = (int32_t) tok_strs.size(); tok_strs.push_back("<|im_end|>");   tok_types.push_back(3);
        const int32_t id_think    = (int32_t) tok_strs.size(); tok_strs.push_back("<think>");      tok_types.push_back(3);
        const int32_t id_dthink   = (int32_t) tok_strs.size(); tok_strs.push_back("</think>");     tok_types.push_back(3);
        const int32_t id_sot      = (int32_t) tok_strs.size(); tok_strs.push_back("<start_of_turn>"); tok_types.push_back(3);
        std::vector<const char *> tok_c;
        tok_c.reserve(tok_strs.size());
        for (const auto & s : tok_strs) tok_c.push_back(s.c_str());
        std::vector<float> scores(tok_strs.size(), 0.0f);

        gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tok_c.data(), tok_c.size());
        gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), tok_types.size());
        gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        gguf_set_val_u32(gf, "tokenizer.ggml.unknown_token_id", 0u);
        gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1u);
        gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2u);
        gguf_set_val_bool(gf, "tokenizer.ggml.add_bos_token", true);
        gguf_set_val_str(gf, "tokenizer.chat_template", "chatml");
        gguf_write_to_file(gf, tmp_voc.string().c_str(), false);
        gguf_free(gf);

        llama_model_params vp = llama_model_default_params();
        vp.vocab_only = true;
        llama_model * vmod = llama_model_load_from_file(tmp_voc.string().c_str(), vp);
        AMP_CHECK(vmod != nullptr, "vocab_only synthetic GGUF loaded");
        if (vmod) {
            const llama_vocab * vocab = llama_model_get_vocab(vmod);
            const char * tmpl = llama_model_chat_template(vmod, nullptr);
            amp::AmpCalibSegment demo;
            demo.domain = "agentic";
            demo.text = "User: hi\nAgent: ok";
            demo.chat_turns = {
                { "system", "sys" },
                { "user", "hi" },
                { "assistant", "<think>ok</think>hi" },
            };
            bool used = false;
            const auto tks = amp::amp_tokenize_calib_segment(vocab, tmpl, demo, &used);
            AMP_CHECK(used && !tks.empty(), "amp_tokenize_calib_segment applied template");
            AMP_CHECK(tks[0] == 1 && (tks.size() < 2 || tks[1] != 1), "single leading BOS without double BOS");
            AMP_CHECK(std::find(tks.begin(), tks.end(), id_im_start) != tks.end(), "<|im_start|> parsed as real control ID");
            AMP_CHECK(std::find(tks.begin(), tks.end(), id_im_end)   != tks.end(), "<|im_end|> parsed as real control ID");
            AMP_CHECK(std::find(tks.begin(), tks.end(), id_think)    != tks.end(), "<think> parsed as real control ID");
            AMP_CHECK(std::find(tks.begin(), tks.end(), id_dthink)   != tks.end(), "</think> parsed as real control ID");

            // Verify Gemma template which emits <bos> / <start_of_turn> works cleanly too
            amp::AmpCalibSegment gemma_seg = demo;
            gemma_seg.chat_turns = { { "user", "<s>hi" }, { "assistant", "ok" } };
            const auto gtks = amp::amp_tokenize_calib_segment(vocab, "gemma", gemma_seg, &used);
            AMP_CHECK(used && std::find(gtks.begin(), gtks.end(), id_sot) != gtks.end(), "gemma template control delimiter tokenized");
            llama_model_free(vmod);
        }
        std::error_code ec;
        fs::remove(tmp_voc, ec);
    }

    const auto sgp = amp::get_self_gen_seed_prompts();
    AMP_CHECK(sgp.size() >= 12, "self-gen seed prompts populated");
    printf("  [PASS] test_calib_mix_v2_and_deep100k (40/25/20/15 + 10%% deep + chatml/llama3/gemma parse_special + %zu self-gen seeds)\n", sgp.size());
}

static void test_yaqa_kronecker_and_twosided_wavefront(bool cpu_only) {
    // 1. Kronecker ALS math (token + seq levels): symmetry, PSD, mean(diag(A)) == 1.0
    const int64_t T = 32, M = 32, K = 32;
    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> G((size_t) T * (size_t) M), X((size_t) T * (size_t) K);
    for (float & v : G) v = nd(rng);
    for (float & v : X) v = nd(rng);

    std::vector<double> A0((size_t) M * (size_t) M, 0.0), B0((size_t) K * (size_t) K, 0.0);
    for (int64_t i = 0; i < M; ++i) A0[(size_t) i * (size_t) M + (size_t) i] = 1.0;
    for (int64_t i = 0; i < K; ++i) B0[(size_t) i * (size_t) K + (size_t) i] = 1.0;

    for (amp::AmpYaqaLevel lv : { amp::AMP_YAQA_TOKEN, amp::AMP_YAQA_SEQ }) {
        std::vector<double> A_acc((size_t) M * (size_t) M, 0.0), B_acc((size_t) K * (size_t) K, 0.0);
        AMP_CHECK(amp::amp_kron_accumulate_cpu(G.data(), T, M, X.data(), K, A0.data(), B0.data(), lv, A_acc.data(), B_acc.data()),
                  "kron_accumulate_cpu ok");
        std::vector<double> A1, B1;
        AMP_CHECK(amp::amp_kron_finalize_cpu(A_acc.data(), B_acc.data(), M, K, (lv == amp::AMP_YAQA_SEQ) ? 1.0 : (double) T,
                                             A0.data(), B0.data(), A1, B1),
                  "kron_finalize_cpu ok");
        double tr = 0.0, max_asym = 0.0;
        for (int64_t i = 0; i < M; ++i) {
            tr += A1[(size_t) i * (size_t) M + (size_t) i];
            for (int64_t j = 0; j < M; ++j) {
                max_asym = std::max(max_asym, std::abs(A1[(size_t) i * (size_t) M + (size_t) j] - A1[(size_t) j * (size_t) M + (size_t) i]));
            }
        }
        AMP_CHECK(std::abs(tr / (double) M - 1.0) < 1e-9 && max_asym < 1e-12, "kron_finalize mean diag(A)==1 & symmetric");
    }

    // 1b. Multi-iteration Kronecker ALS scale-stability check under 1e8 scale mismatch (B_0 = 1000*I, X scaled 1e-2):
    {
        std::vector<float> X_small = X;
        for (float & v : X_small) v *= 1e-2f;
        std::vector<double> A_it = A0, B_it = B0;
        for (double & v : B_it) v *= 1000.0;
        double tr_b_iter1 = 0.0, tr_b_iter2 = 0.0, tr_b_iter3 = 0.0;
        for (int it = 0; it < 3; ++it) {
            std::vector<double> A_acc((size_t) M * (size_t) M, 0.0), B_acc((size_t) K * (size_t) K, 0.0);
            AMP_CHECK(amp::amp_kron_accumulate_cpu(G.data(), T, M, X_small.data(), K, A_it.data(), B_it.data(),
                                                   amp::AMP_YAQA_TOKEN, A_acc.data(), B_acc.data()),
                      "kron scale-mismatch accum");
            std::vector<double> A_next, B_next;
            AMP_CHECK(amp::amp_kron_finalize_cpu(A_acc.data(), B_acc.data(), M, K, (double) T,
                                                 A_it.data(), B_it.data(), A_next, B_next),
                      "kron scale-mismatch finalize");
            double tr_b = 0.0;
            for (int64_t i = 0; i < K; ++i) tr_b += B_next[(size_t) i * (size_t) K + (size_t) i];
            if (it == 0) tr_b_iter1 = tr_b;
            if (it == 1) tr_b_iter2 = tr_b;
            if (it == 2) tr_b_iter3 = tr_b;
            A_it = std::move(A_next);
            B_it = std::move(B_next);
        }
        // Without the s_prev fix, tr(B) oscillates by ~10^6 between iterations; with s_prev, ratio stays close to 1!
        const double ratio12 = tr_b_iter2 / std::max(tr_b_iter1, 1e-30);
        const double ratio23 = tr_b_iter3 / std::max(tr_b_iter2, 1e-30);
        AMP_CHECK(ratio12 > 0.2 && ratio12 < 5.0 && ratio23 > 0.5 && ratio23 < 2.0,
                  "kron_finalize scale-mismatch stability (no 1e6 oscillation)");
    }

    // 1c. Closed-form 1-pass fixed-B formula (B_tilde = B / mean(diag(B)), w_t = x_t^T B_tilde x_t, A* normalized to mean(diag)=1)
    // MUST match amp_kron_accumulate_cpu + amp_kron_finalize_cpu at fixed B to float32 precision!
    {
        std::vector<double> B_spd((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i)
            for (int64_t j = 0; j < K; ++j)
                B_spd[(size_t) i * (size_t) K + (size_t) j] = 1e4 * std::pow(0.75, (double) std::abs(i - j));

        std::vector<double> A_acc_ref((size_t) M * (size_t) M, 0.0), B_acc_ref((size_t) K * (size_t) K, 0.0);
        AMP_CHECK(amp::amp_kron_accumulate_cpu(G.data(), T, M, X.data(), K, A0.data(), B_spd.data(),
                                               amp::AMP_YAQA_TOKEN, A_acc_ref.data(), B_acc_ref.data()),
                  "fixed-B ref accum ok");
        std::vector<double> A_ref, B_ref;
        AMP_CHECK(amp::amp_kron_finalize_cpu(A_acc_ref.data(), B_acc_ref.data(), M, K, (double) T,
                                             A0.data(), B_spd.data(), A_ref, B_ref),
                  "fixed-B ref finalize ok");

        double tr_b = 0.0;
        for (int64_t c = 0; c < K; ++c) tr_b += B_spd[(size_t) c * (size_t) K + (size_t) c];
        const double inv_b = (double) K / tr_b;
        std::vector<float> B_f32((size_t) K * (size_t) K);
        for (size_t i = 0; i < B_f32.size(); ++i) B_f32[i] = (float) (B_spd[i] * inv_b);

        std::vector<double> A_fast((size_t) M * (size_t) M, 0.0);
        for (int64_t t = 0; t < T; ++t) {
            double wt = 0.0;
            for (int64_t i = 0; i < K; ++i) {
                double s = 0.0;
                for (int64_t j = 0; j < K; ++j) s += (double) B_f32[(size_t) i * (size_t) K + (size_t) j] * (double) X[(size_t) t * (size_t) K + (size_t) j];
                wt += (double) X[(size_t) t * (size_t) K + (size_t) i] * s;
            }
            const double w = std::max(0.0, wt);
            const float * gt = G.data() + (size_t) t * (size_t) M;
            for (int64_t r = 0; r < M; ++r)
                for (int64_t c = 0; c < M; ++c)
                    A_fast[(size_t) r * (size_t) M + (size_t) c] += w * (double) gt[r] * (double) gt[c];
        }
        double tr_a = 0.0;
        for (int64_t r = 0; r < M; ++r) tr_a += A_fast[(size_t) r * (size_t) M + (size_t) r];
        const double inv_a = (double) M / tr_a;
        for (double & v : A_fast) v *= inv_a;

        const double rel_diff = amp::amp_kron_rel_change(A_fast.data(), A_ref.data(), A_fast.size());
        AMP_CHECK(rel_diff < 1e-5, "fixed-B 1-pass closed form matches coupled ALS pass 1");
    }

    // 2. Two-Sided Wavefront LDLQ: (a) identity when H_O = I, (b) strict reduction in tr(E^T H_O E H_I) when H_O correlated!
    const int64_t Mw = 64, Kw = 256;
    std::vector<float> W((size_t) Mw * (size_t) Kw);
    std::normal_distribution<float> wnd(0.0f, 0.05f);
    for (float & v : W) v = wnd(rng);

    // Correlated SPD H_I (Kw x Kw) and H_O (Mw x Mw)
    std::vector<double> H_I((size_t) Kw * (size_t) Kw, 0.0), H_O((size_t) Mw * (size_t) Mw, 0.0), H_O_id((size_t) Mw * (size_t) Mw, 0.0);
    for (int64_t i = 0; i < Kw; ++i)
        for (int64_t j = 0; j < Kw; ++j)
            H_I[(size_t) i * (size_t) Kw + (size_t) j] = std::pow(0.85, (double) std::abs(i - j));
    for (int64_t i = 0; i < Mw; ++i) {
        H_O_id[(size_t) i * (size_t) Mw + (size_t) i] = 1.0;
        for (int64_t j = 0; j < Mw; ++j) {
            H_O[(size_t) i * (size_t) Mw + (size_t) j] = std::pow(0.92, (double) std::abs(i - j));
        }
    }

    const ggml_type qt = GGML_TYPE_AIT3_U;
    ai4_v3_hess_plan col_plan;
    AMP_CHECK(ai4_v3_build_hess_plan_fp64(H_I.data(), Kw, 256, qt, 0.05, nullptr, col_plan), "build col_plan");
    ai4_v3_row_hess_plan row_id, row_corr;
    AMP_CHECK(ai4_v3_build_row_hess_plan_fp64(H_O_id.data(), Mw, 16, 0.05, row_id),   "build identity row_plan");
    AMP_CHECK(ai4_v3_build_row_hess_plan_fp64(H_O.data(),    Mw, 16, 0.05, row_corr), "build correlated row_plan");

    ai4_v3_encode_opts eopt;
    eopt.ldlq_mode = AI4_V3_LDLQ_MM_VITERBI;
    eopt.mm_iters = 1;
    eopt.refine_passes = 2;

    const size_t nbytes = ai4_v3_tensor_nbytes(qt, Mw, Kw);
    std::vector<uint8_t> enc_os(nbytes), enc_ts_id(nbytes), enc_ts_corr(nbytes);
    AMP_CHECK(ai4_v3_cpu_encode_tensor_ex(qt, W.data(), Mw, Kw, &col_plan, nullptr, eopt, enc_os.data(), nbytes), "cpu one-sided");
    AMP_CHECK(ai4_v3_cpu_encode_tensor_twosided(qt, W.data(), Mw, Kw, &col_plan, &row_id, nullptr, eopt, enc_ts_id.data(), nbytes), "cpu two-sided id");
    AMP_CHECK(ai4_v3_cpu_encode_tensor_twosided(qt, W.data(), Mw, Kw, &col_plan, &row_corr, nullptr, eopt, enc_ts_corr.data(), nbytes), "cpu two-sided corr");

    AMP_CHECK(enc_os == enc_ts_id, "two-sided with H_O=I is 100% bit-identical to one-sided");

    auto deq_all = [&](const std::vector<uint8_t> & enc) {
        std::vector<float> out((size_t) Mw * (size_t) Kw);
        for (int64_t g = 0; g < Mw / 16; ++g) {
            ggml_ai4_dequantize_slab(qt, enc.data(), Kw, g, out.data() + (size_t) g * 16u * (size_t) Kw);
        }
        return out;
    };
    const auto W_os   = deq_all(enc_os);
    const auto W_corr = deq_all(enc_ts_corr);
    const double err_os   = ai4_v3_eval_twosided_werr_cpu(W.data(), W_os.data(),   H_I.data(), H_O.data(), Mw, Kw);
    const double err_corr = ai4_v3_eval_twosided_werr_cpu(W.data(), W_corr.data(), H_I.data(), H_O.data(), Mw, Kw);
    AMP_CHECK(err_corr < err_os, "two-sided wavefront LDLQ strictly reduces two-sided quadratic error vs one-sided");

#ifdef GGML_USE_CUDA
    if (!cpu_only) {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
            std::vector<uint8_t> g_os(nbytes), g_ts_id(nbytes), g_ts_corr(nbytes);
            AMP_CHECK(ai4_v3_cuda_encode_tensor_ex(qt, W.data(), Mw, Kw, &col_plan, nullptr, eopt, g_os.data(), nbytes) == 0, "gpu one-sided");
            AMP_CHECK(ai4_v3_cuda_encode_tensor_twosided(qt, W.data(), Mw, Kw, &col_plan, &row_id, nullptr, eopt, g_ts_id.data(), nbytes) == 0, "gpu two-sided id");
            AMP_CHECK(ai4_v3_cuda_encode_tensor_twosided(qt, W.data(), Mw, Kw, &col_plan, &row_corr, nullptr, eopt, g_ts_corr.data(), nbytes) == 0, "gpu two-sided corr");
            AMP_CHECK(g_os == g_ts_id, "GPU two-sided with H_O=I is 100% bit-identical to GPU one-sided");
            const auto W_g_os   = deq_all(g_os);
            const auto W_g_corr = deq_all(g_ts_corr);
            const double ge_os   = ai4_v3_eval_twosided_werr_cpu(W.data(), W_g_os.data(),   H_I.data(), H_O.data(), Mw, Kw);
            const double ge_corr = ai4_v3_eval_twosided_werr_cpu(W.data(), W_g_corr.data(), H_I.data(), H_O.data(), Mw, Kw);
            AMP_CHECK(ge_corr < ge_os, "GPU two-sided wavefront LDLQ strictly reduces two-sided error vs GPU one-sided");
            printf("  [PASS] test_yaqa_kronecker_and_twosided_wavefront (CPU err %.5f->%.5f | GPU err %.5f->%.5f, -%.1f%%)\n",
                   err_os, err_corr, ge_os, ge_corr, 100.0 * (ge_os - ge_corr) / std::max(ge_os, 1e-12));
            return;
        }
    }
#else
    (void) cpu_only;
#endif
    printf("  [PASS] test_yaqa_kronecker_and_twosided_wavefront (CPU err %.5f -> %.5f, -%.1f%% error)\n",
           err_os, err_corr, 100.0 * (err_os - err_corr) / std::max(err_os, 1e-12));
}

static void test_kl_polish_inplace_scale_patch() {
    const int64_t M = 32, K = 256;
    std::mt19937 rng(999u);
    std::normal_distribution<float> nd(0.0f, 0.06f);
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = nd(rng);
    std::vector<float> row_mul((size_t) M);
    for (int64_t r = 0; r < M; ++r) row_mul[(size_t) r] = 0.85f + 0.30f * ((float) r / (float) (M - 1));

    const ggml_type formats[] = { GGML_TYPE_AIT4_U, GGML_TYPE_AIF25_V3, GGML_TYPE_AI65NL, GGML_TYPE_AI8H };
    ai4_v3_encode_opts eopt;
    eopt.refine_passes = 1;
    eopt.mm_iters = 0;

    for (ggml_type ft : formats) {
        const size_t nb = ai4_v3_tensor_nbytes(ft, M, K);
        std::vector<uint8_t> enc(nb);
        AMP_CHECK(ai4_v3_cpu_encode_tensor_ex(ft, W.data(), M, K, nullptr, nullptr, eopt, enc.data(), nb), "encode for scale patch");

        std::vector<uint16_t> ai8h_subscales_before;
        if (ft == GGML_TYPE_AI8H) {
            const size_t nch = (size_t) (K / 128);
            const size_t slab_b = ggml_ai4_slab_nbytes(ft, K);
            for (int64_t g = 0; g < M / 16; ++g) {
                for (size_t ch = 0; ch < nch; ++ch) {
                    const uint32_t * ds = reinterpret_cast<const uint32_t *>(enc.data() + (size_t) g * slab_b + ch * 2112u);
                    for (int r = 0; r < 16; ++r) ai8h_subscales_before.push_back((uint16_t) (ds[r] >> 16));
                }
            }
        }

        std::vector<float> d_before((size_t) M * (size_t) K), d_after((size_t) M * (size_t) K);
        for (int64_t g = 0; g < M / 16; ++g) ggml_ai4_dequantize_slab(ft, enc.data(), K, g, d_before.data() + (size_t) g * 16u * (size_t) K);

        AMP_CHECK(amp::amp_scale_v3_tensor_rows_inplace(ft, M, K, enc.data(), nb, row_mul.data()), "in-place FP16 row scale patch ok");
        AMP_CHECK(enc.size() == nb, "zero extra bytes after scale patch");

        if (ft == GGML_TYPE_AI8H) {
            const size_t nch = (size_t) (K / 128);
            const size_t slab_b = ggml_ai4_slab_nbytes(ft, K);
            size_t si = 0;
            for (int64_t g = 0; g < M / 16; ++g) {
                for (size_t ch = 0; ch < nch; ++ch) {
                    const uint32_t * ds = reinterpret_cast<const uint32_t *>(enc.data() + (size_t) g * slab_b + ch * 2112u);
                    for (int r = 0; r < 16; ++r) {
                        AMP_CHECK((uint16_t) (ds[r] >> 16) == ai8h_subscales_before[si++],
                                  "AI8H scale patch preserves [31:16] sub-scale nibbles bit-for-bit");
                    }
                }
            }
        }

        for (int64_t g = 0; g < M / 16; ++g) ggml_ai4_dequantize_slab(ft, enc.data(), K, g, d_after.data() + (size_t) g * 16u * (size_t) K);

        double num = 0.0, den = 0.0;
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < K; ++c) {
                const double expect = (double) d_before[(size_t) r * (size_t) K + (size_t) c] * (double) row_mul[(size_t) r];
                const double got    = (double) d_after[(size_t) r * (size_t) K + (size_t) c];
                AMP_CHECK(std::isfinite(got), "finite dequant after scale patch");
                num += (expect - got) * (expect - got);
                den += expect * expect;
            }
        }
        const double rel = std::sqrt(num / std::max(den, 1e-20));
        AMP_CHECK(rel < 2e-3, "in-place FP16 scale patch matches exact scaling within FP16 precision");
    }
    // Also verify 3D MoE [K, M, E=4] row-scale patching across all slab formats with distinct per-expert scaling
    {
        const int64_t E = 4, M_m = 32, K_m = 256;
        const ggml_type moe_formats[] = {
            GGML_TYPE_AIT3_U, GGML_TYPE_AIT4_U, GGML_TYPE_AIF25_V3, GGML_TYPE_AI65NL, GGML_TYPE_AI8H
        };
        std::vector<float> W3((size_t) E * (size_t) M_m * (size_t) K_m);
        for (float & v : W3) v = nd(rng);
        std::vector<float> mul3((size_t) E * (size_t) M_m);
        for (int64_t e = 0; e < E; ++e) {
            for (int64_t r = 0; r < M_m; ++r) {
                mul3[(size_t) (e * M_m + r)] = 0.78f + 0.08f * (float) e + 0.20f * ((float) r / (float) (M_m - 1));
            }
        }
        for (ggml_type ft : moe_formats) {
            const size_t slice_b = ai4_v3_tensor_nbytes(ft, M_m, K_m);
            const size_t total_b = slice_b * (size_t) E;
            std::vector<uint8_t> enc3(total_b);
            for (int64_t e = 0; e < E; ++e) {
                AMP_CHECK(ai4_v3_cpu_encode_tensor_ex(
                    ft, W3.data() + (size_t) e * (size_t) M_m * (size_t) K_m, M_m, K_m,
                    nullptr, nullptr, eopt, enc3.data() + (size_t) e * slice_b, slice_b),
                    "encode 3D MoE slice for scale patch");
            }
            std::vector<uint16_t> ai8h_sub3_before;
            if (ft == GGML_TYPE_AI8H) {
                const size_t nch = (size_t) (K_m / 128);
                const size_t slab_b = ggml_ai4_slab_nbytes(ft, K_m);
                for (int64_t e = 0; e < E; ++e) {
                    const uint8_t * ep = enc3.data() + (size_t) e * slice_b;
                    for (int64_t g = 0; g < M_m / 16; ++g) {
                        for (size_t ch = 0; ch < nch; ++ch) {
                            const uint32_t * ds = reinterpret_cast<const uint32_t *>(ep + (size_t) g * slab_b + ch * 2112u);
                            for (int r = 0; r < 16; ++r) ai8h_sub3_before.push_back((uint16_t) (ds[r] >> 16));
                        }
                    }
                }
            }

            std::vector<float> d_before3((size_t) E * (size_t) M_m * (size_t) K_m);
            std::vector<float> d_after3((size_t) E * (size_t) M_m * (size_t) K_m);
            for (int64_t e = 0; e < E; ++e) {
                for (int64_t g = 0; g < M_m / 16; ++g) {
                    ggml_ai4_dequantize_slab(ft, enc3.data() + (size_t) e * slice_b, K_m, g,
                                             d_before3.data() + ((size_t) e * (size_t) M_m + (size_t) g * 16u) * (size_t) K_m);
                }
            }
            AMP_CHECK(amp::amp_scale_v3_tensor_rows_inplace(ft, M_m, K_m, enc3.data(), enc3.size(), mul3.data(), E),
                      "3D MoE in-place FP16 row scale patch ok");
            AMP_CHECK(enc3.size() == total_b, "3D MoE scale patch keeps exact byte count");

            if (ft == GGML_TYPE_AI8H) {
                const size_t nch = (size_t) (K_m / 128);
                const size_t slab_b = ggml_ai4_slab_nbytes(ft, K_m);
                size_t si = 0;
                for (int64_t e = 0; e < E; ++e) {
                    const uint8_t * ep = enc3.data() + (size_t) e * slice_b;
                    for (int64_t g = 0; g < M_m / 16; ++g) {
                        for (size_t ch = 0; ch < nch; ++ch) {
                            const uint32_t * ds = reinterpret_cast<const uint32_t *>(ep + (size_t) g * slab_b + ch * 2112u);
                            for (int r = 0; r < 16; ++r) {
                                AMP_CHECK((uint16_t) (ds[r] >> 16) == ai8h_sub3_before[si++],
                                          "3D MoE AI8H scale patch preserves [31:16] sub-scales");
                            }
                        }
                    }
                }
            }

            for (int64_t e = 0; e < E; ++e) {
                for (int64_t g = 0; g < M_m / 16; ++g) {
                    ggml_ai4_dequantize_slab(ft, enc3.data() + (size_t) e * slice_b, K_m, g,
                                             d_after3.data() + ((size_t) e * (size_t) M_m + (size_t) g * 16u) * (size_t) K_m);
                }
            }
            double num = 0.0, den = 0.0;
            for (int64_t e = 0; e < E; ++e) {
                for (int64_t r = 0; r < M_m; ++r) {
                    const double mr = (double) mul3[(size_t) (e * M_m + r)];
                    for (int64_t c = 0; c < K_m; ++c) {
                        const size_t off = ((size_t) e * (size_t) M_m + (size_t) r) * (size_t) K_m + (size_t) c;
                        const double expect = (double) d_before3[off] * mr;
                        const double got    = (double) d_after3[off];
                        AMP_CHECK(std::isfinite(got), "finite 3D MoE dequant after scale patch");
                        num += (expect - got) * (expect - got);
                        den += expect * expect;
                    }
                }
            }
            AMP_CHECK(std::sqrt(num / std::max(den, 1e-20)) < 2e-3, "3D MoE scale patch matches exact per-expert scaling");
        }
    }
    printf("  [PASS] test_kl_polish_inplace_scale_patch (2D + 3D MoE E=4 across AIT3_U, AIT4_U, AIF25_V3, AI65NL, AI8H — 0 extra bytes)\n");
}

static void test_tui_non_interactive_smoke() {
    amp::AmpTuiConfig cfg;
    cfg.model_path = "/models/my model.gguf";
    cfg.out_path   = "/models/out.gguf";
    amp::amp_tui_apply_preset(cfg, 0);
    AMP_CHECK(cfg.vram_mib == 24576 && cfg.target_ctx == 262144, "TUI preset 24G HQ");
    amp::amp_tui_apply_preset(cfg, 1);
    AMP_CHECK(cfg.vram_mib == 24576 && cfg.target_ctx == 1048576, "TUI preset 24G 1M");
    amp::amp_tui_apply_preset(cfg, 5);
    AMP_CHECK(cfg.vram_mib == 8192 && cfg.target_ctx == 204800, "TUI preset 8G");

    cfg.enable_yaqa = true;
    cfg.enable_kl_polish = true;
    const std::string cmd = amp::amp_tui_build_cli_command("llama-amp-quantize", cfg);
    AMP_CHECK(cmd.find("--yaqa") != std::string::npos && cmd.find("--kl-polish") != std::string::npos &&
              cmd.find("--self-gen") != std::string::npos && cmd.find("\"/models/my model.gguf\"") != std::string::npos,
              "TUI builds exact quoted CLI command");

    const std::string bar = amp::amp_tui_render_progress_bar("calibrate", 0.50, 12.0, "524288/1048576 tok");
    AMP_CHECK(bar.find("50.0%") != std::string::npos && bar.find("ETA 12s") != std::string::npos,
              "TUI progress bar renders percentage and ETA");

    const auto hw = amp::amp_tui_detect_hardware();
    AMP_CHECK(!hw.gpu_summary.empty(), "TUI hardware detection returns summary");
    printf("  [PASS] test_tui_non_interactive_smoke (%s)\n", bar.c_str());
}

static void test_ear_polish_objectives_and_gradients() {
    const int32_t V = 64;
    std::vector<float> z_teacher((size_t) V), z_student((size_t) V);
    for (int32_t v = 0; v < V; ++v) {
        // Monotonic teacher logits with realistic spacing across top-20, cutoff 15..30, and tail
        z_teacher[(size_t) v] = 4.0f - 0.12f * (float) v + 0.03f * std::sin((float) v * 1.7f);
        z_student[(size_t) v] = z_teacher[(size_t) v] + 0.22f * std::cos((float) v * 0.9f);
    }
    // Deliberately swap ranks near cutoff k=20 (rank 19 down, rank 21 up) while keeping distinct student rank 20/21
    z_student[19] -= 0.65f;
    z_student[21] += 0.65f;

    const amp::AmpTeacherPosCache teacher = amp::amp_extract_teacher_pos(z_teacher.data(), V, 64);
    AMP_CHECK(teacher.ids.size() == (size_t) V, "teacher cache size matches V");
    for (size_t i = 1; i < teacher.logits_shifted.size(); ++i) {
        AMP_CHECK(teacher.logits_shifted[i] <= teacher.logits_shifted[i - 1] + 1e-6f, "teacher logits sorted descending");
    }

    const amp::AmpPolishLoss losses[] = {
        amp::AMP_POLISH_KL,
        amp::AMP_POLISH_EAR100,
        amp::AMP_POLISH_EAR50,
        amp::AMP_POLISH_SAMPLER_KL,
        amp::AMP_POLISH_SOFT_EAR20,
        amp::AMP_POLISH_KL_P999,
        amp::AMP_POLISH_KL_EAR100,
    };

    for (amp::AmpPolishLoss lt : losses) {
        amp::AmpKlPolishOptions opts;
        opts.loss_type       = lt;
        opts.sampler_top_k   = 20;
        opts.sampler_temp    = (lt == amp::AMP_POLISH_SAMPLER_KL) ? 0.85 : 1.0;
        opts.sampler_top_p   = 0.95;
        opts.sampler_min_p   = 0.0;
        opts.ear_smooth_eps  = 1e-3;
        opts.soft_topk_beta  = 4.0;
        opts.cutoff_margin_w = 0.25;
        opts.anti_collapse_kl = 0.10;

        std::vector<float> grad_ana((size_t) V, 0.0f);
        const double l0 = amp::amp_compute_polish_loss_and_grad(z_student.data(), V, teacher, opts, grad_ana.data());
        AMP_CHECK(std::isfinite(l0) && l0 >= 0.0, "polish objective finite and non-negative");

        const float h = 1e-3f;
        double err2 = 0.0, ref2 = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            std::vector<float> zp = z_student, zm = z_student;
            zp[(size_t) v] += h;
            zm[(size_t) v] -= h;
            const double lp = amp::amp_compute_polish_loss_and_grad(zp.data(), V, teacher, opts, nullptr);
            const double lm = amp::amp_compute_polish_loss_and_grad(zm.data(), V, teacher, opts, nullptr);
            const double g_num = (lp - lm) / (2.0 * (double) h);
            const double diff  = (double) grad_ana[(size_t) v] - g_num;
            err2 += diff * diff;
            ref2 += g_num * g_num;
        }
        const double rel_err = std::sqrt(err2 / std::max(ref2, 1e-18));
        AMP_CHECK(rel_err < 2e-3, "analytical gradient matches central finite differences");

        // Zero-bias stationarity check: at z_student == z_teacher, gradient MUST be identically zero (no sharpening bias!)
        std::vector<float> grad_zero((size_t) V, 0.0f);
        const double l_eq = amp::amp_compute_polish_loss_and_grad(z_teacher.data(), V, teacher, opts, grad_zero.data());
        double max_g_eq = 0.0;
        for (float g : grad_zero) max_g_eq = std::max(max_g_eq, (double) std::fabs(g));
        AMP_CHECK(std::isfinite(l_eq) && l_eq < 1e-5, "zero loss at z_student == z_teacher");
        AMP_CHECK(max_g_eq < 1e-5, "zero gradient at z_student == z_teacher (unbiased!)");
    }

    // Verify gradient descent under soft-ear20 strictly improves exact independent sampler-aware EAR@20
    amp::AmpKlPolishOptions sopt;
    sopt.loss_type     = amp::AMP_POLISH_SOFT_EAR20;
    sopt.sampler_top_k = 20;
    sopt.sampler_temp  = 1.0;
    sopt.sampler_top_p = 0.95;
    sopt.sampler_min_p = 0.0;

    kld_topk::sampler_params sp;
    sp.top_k = 20; sp.temp = 1.0; sp.top_p = 0.95; sp.min_p = 0.0;
    const auto dp = kld_topk::apply_sampler(z_teacher.data(), V, sp);
    const double ear_before = kld_topk::sampler_ear(dp, kld_topk::apply_sampler(z_student.data(), V, sp));

    std::vector<float> z_opt = z_student;
    std::vector<float> gz((size_t) V);
    for (int step = 0; step < 60; ++step) {
        amp::amp_compute_polish_loss_and_grad(z_opt.data(), V, teacher, sopt, gz.data());
        for (int32_t v = 0; v < V; ++v) z_opt[(size_t) v] -= 0.5f * gz[(size_t) v];
    }
    const double ear_after = kld_topk::sampler_ear(dp, kld_topk::apply_sampler(z_opt.data(), V, sp));
    AMP_CHECK(ear_after > ear_before + 0.05, "soft-ear20 gradient descent strictly improves exact sampler-aware EAR@20");

    // Verify kl-p999 is strictly invariant to reshuffling tokens inside the bottom-0.1% lumped tail
    {
        std::vector<float> z_sharp((size_t) V);
        for (int32_t v = 0; v < V; ++v) z_sharp[(size_t) v] = 8.0f - 0.35f * (float) v;
        const amp::AmpTeacherPosCache t_sharp = amp::amp_extract_teacher_pos(z_sharp.data(), V, V);
        std::vector<float> z_s1 = z_sharp, z_s2 = z_sharp;
        z_s1[0] -= 0.15f; z_s2[0] -= 0.15f;
        // Swap two deep-tail tokens (ranks 55 and 60, well below 99.9% cumulative mass)
        std::swap(z_s2[55], z_s2[60]);
        amp::AmpKlPolishOptions p999_opt;
        p999_opt.loss_type = amp::AMP_POLISH_KL_P999;
        const double l1 = amp::amp_compute_polish_loss_and_grad(z_s1.data(), V, t_sharp, p999_opt, nullptr);
        const double l2 = amp::amp_compute_polish_loss_and_grad(z_s2.data(), V, t_sharp, p999_opt, nullptr);
        AMP_CHECK(std::fabs(l1 - l2) < 1e-12, "kl-p999 invariant to swaps inside bottom-0.1% lumped tail");
    }

    printf("  [PASS] test_ear_polish_objectives_and_gradients (7 objectives FD+zero-bias checked; sampEAR@20 %.2f%% -> %.2f%%)\n",
           100.0 * ear_before, 100.0 * ear_after);
}

static void test_w2b_polish_klmass_margin_norm_bias_guard() {
    // 1. AMP_POLISH_KL_TOPK_MASS: central FD, zero-bias stationarity, tail-leakage gradient sign, truncation invariance
    const int32_t V = 64;
    std::vector<float> z_teacher((size_t) V), z_student((size_t) V);
    for (int32_t v = 0; v < V; ++v) {
        z_teacher[(size_t) v] = 5.0f - 0.16f * (float) v + 0.02f * std::sin((float) v * 1.3f);
        z_student[(size_t) v] = z_teacher[(size_t) v] + 0.25f * std::cos((float) v * 0.7f);
    }
    const amp::AmpTeacherPosCache teacher = amp::amp_extract_teacher_pos(z_teacher.data(), V, V);

    struct KlMassCase { int32_t topk; double mass; double margin_w; };
    const KlMassCase cases[] = {
        { 20,  0.99, 0.0 },
        { 100, 0.99, 0.0 },
        { 100, 0.95, 0.0 },
        { 64,  1.00, 0.0 },
        { 20,  0.95, 0.5 },
    };
    for (const auto & tc : cases) {
        amp::AmpKlPolishOptions opts;
        opts.loss_type = amp::AMP_POLISH_KL_TOPK_MASS;
        opts.kl_topk   = tc.topk;
        opts.kl_mass   = tc.mass;
        opts.margin_w  = tc.margin_w;

        std::vector<float> z_s = z_student;
        if (tc.margin_w > 0.0) {
            // Narrow top-1 margin (push rival up past teacher gap) so margin hinge is strictly active.
            z_s[teacher.ids[0]] -= 0.4f;
            z_s[teacher.ids[2]] += 0.9f;
        }
        std::vector<float> grad_ana((size_t) V, 0.0f);
        const double l0 = amp::amp_compute_polish_loss_and_grad(z_s.data(), V, teacher, opts, grad_ana.data());
        AMP_CHECK(std::isfinite(l0) && l0 >= 0.0, "w2b kl-mass objective finite and non-negative");

        const float h = 1e-3f;
        double err2 = 0.0, ref2 = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            std::vector<float> zp = z_s, zm = z_s;
            zp[(size_t) v] += h;
            zm[(size_t) v] -= h;
            const double lp = amp::amp_compute_polish_loss_and_grad(zp.data(), V, teacher, opts, nullptr);
            const double lm = amp::amp_compute_polish_loss_and_grad(zm.data(), V, teacher, opts, nullptr);
            const double g_num = (lp - lm) / (2.0 * (double) h);
            const double diff  = (double) grad_ana[(size_t) v] - g_num;
            err2 += diff * diff;
            ref2 += g_num * g_num;
        }
        const double rel_err = std::sqrt(err2 / std::max(ref2, 1e-18));
        AMP_CHECK(rel_err < 2e-3, "w2b kl-mass (+margin) analytical gradient matches central FD");

        std::vector<float> grad_eq((size_t) V, 0.0f);
        const double l_eq = amp::amp_compute_polish_loss_and_grad(z_teacher.data(), V, teacher, opts, grad_eq.data());
        double max_g_eq = 0.0;
        for (float g : grad_eq) max_g_eq = std::max(max_g_eq, (double) std::fabs(g));
        AMP_CHECK(std::isfinite(l_eq) && l_eq < 1e-6, "w2b kl-mass zero loss at p == q");
        AMP_CHECK(max_g_eq < 1e-5, "w2b kl-mass zero gradient at p == q");
    }

    // Tail-leakage gradient sign + top-K truncation invariance
    {
        amp::AmpKlPolishOptions opts;
        opts.loss_type = amp::AMP_POLISH_KL_TOPK_MASS;
        opts.kl_topk   = 20;
        opts.kl_mass   = 0.9999; // hits top-20 cap before mass

        std::vector<float> z_leak = z_teacher;
        const int32_t tail_tok_a = teacher.ids[40];
        const int32_t tail_tok_b = teacher.ids[50];
        z_leak[(size_t) tail_tok_a] += 4.0f; // leak mass into dropped tail
        std::vector<float> g_leak((size_t) V, 0.0f);
        const double l_leak = amp::amp_compute_polish_loss_and_grad(z_leak.data(), V, teacher, opts, g_leak.data());
        AMP_CHECK(l_leak > 1e-4, "w2b kl-mass penalizes mass leakage into dropped tail");
        AMP_CHECK(g_leak[(size_t) tail_tok_a] > 0.0f, "w2b kl-mass tail-leakage gradient pushes leaked token down (>0)");

        std::vector<float> z_swap = z_leak;
        std::swap(z_swap[(size_t) teacher.ids[35]], z_swap[(size_t) tail_tok_b]);
        const double l_swap = amp::amp_compute_polish_loss_and_grad(z_swap.data(), V, teacher, opts, nullptr);
        AMP_CHECK(std::fabs(l_leak - l_swap) < 1e-12, "w2b kl-mass top-K truncation invariant to swaps in tail");
    }

    // Nucleus mass truncation invariance
    {
        std::vector<float> z_peaked((size_t) V);
        for (int32_t v = 0; v < V; ++v) z_peaked[(size_t) v] = 8.0f - 0.6f * (float) v;
        const amp::AmpTeacherPosCache t_peak = amp::amp_extract_teacher_pos(z_peaked.data(), V, V);
        amp::AmpKlPolishOptions opts;
        opts.loss_type = amp::AMP_POLISH_KL_TOPK_MASS;
        opts.kl_topk   = 100;
        opts.kl_mass   = 0.95;
        int32_t nuc_m = 0;
        double cum = 0.0;
        while (nuc_m < V && cum < 0.95) { cum += (double) t_peak.probs[(size_t) nuc_m]; ++nuc_m; }
        AMP_CHECK(nuc_m < 15, "w2b peaked teacher hits 0.95 nucleus well below top-100");
        std::vector<float> z_a = z_peaked, z_b = z_peaked;
        z_a[(size_t) t_peak.ids[0]] -= 0.1f;
        z_b[(size_t) t_peak.ids[0]] -= 0.1f;
        std::swap(z_b[(size_t) t_peak.ids[(size_t) nuc_m + 3]], z_b[(size_t) t_peak.ids[(size_t) nuc_m + 10]]);
        const double la = amp::amp_compute_polish_loss_and_grad(z_a.data(), V, t_peak, opts, nullptr);
        const double lb = amp::amp_compute_polish_loss_and_grad(z_b.data(), V, t_peak, opts, nullptr);
        AMP_CHECK(std::fabs(la - lb) < 1e-12, "w2b kl-mass nucleus truncation invariant to swaps beyond mass cutoff");
    }

    // 2. Multiplicative RMSNorm update: zero sign flips & bounded relative steps across [1e-7, 2550]
    {
        const std::vector<float> w0 = {
            0.0f, -0.0f, 1e-7f, -1e-7f, 5e-5f, -5e-5f, 1e-2f, -1e-2f, 1.0f, -1.0f, 128.0f, -128.0f, 2550.0f, -2550.0f
        };
        const std::vector<float> grad = {
            100.0f, -100.0f, 1e4f, -1e4f, 1e4f, -1e4f, 50.0f, -50.0f, 10.0f, -10.0f, 5.0f, -5.0f, 5.0f, -5.0f
        };
        const float max_d = 0.25f;
        const float hi_ratio = std::exp(max_d) + 1e-5f;
        const float lo_ratio = std::exp(-max_d) - 1e-5f;

        std::vector<float> w_m = w0, d_m(w0.size(), 0.0f), m_m(w0.size(), 0.0f), v_m(w0.size(), 0.0f);
        std::vector<float> w_a = w0, d_a, m_a(w0.size(), 0.0f), v_a(w0.size(), 0.0f);
        for (int step = 1; step <= 100; ++step) {
            const float bc1 = 1.0f - std::pow(0.9f, (float) step);
            const float bc2 = 1.0f - std::pow(0.999f, (float) step);
            amp::amp_apply_norm_adam_step(w0, w_m, d_m, grad, m_m, v_m, 1.0f, 5e-4f, 1.8e-3f, 0.9f, 0.999f, bc1, bc2, 1e-8f, max_d, true);
            amp::amp_apply_norm_adam_step(w0, w_a, d_a, grad, m_a, v_a, 1.0f, 5e-4f, 1.8e-3f, 0.9f, 0.999f, bc1, bc2, 1e-8f, max_d, false);
        }
        int mult_flips = 0, add_flips = 0;
        for (size_t i = 0; i < w0.size(); ++i) {
            if (std::fabs(w0[i]) == 0.0f) {
                AMP_CHECK(w_m[i] == w0[i] && d_m[i] == 0.0f, "w2b mult norm safely skips zero weights");
                continue;
            }
            if ((w0[i] > 0.0f && w_m[i] <= 0.0f) || (w0[i] < 0.0f && w_m[i] >= 0.0f)) ++mult_flips;
            if ((w0[i] > 0.0f && w_a[i] <= 0.0f) || (w0[i] < 0.0f && w_a[i] >= 0.0f)) ++add_flips;
            const float ratio = w_m[i] / w0[i];
            AMP_CHECK(ratio >= lo_ratio && ratio <= hi_ratio, "w2b mult norm step strictly bounded by exp(+/-max_delta)");
        }
        AMP_CHECK(mult_flips == 0, "w2b mult norm causes zero sign flips across [1e-7, 2550]");
        AMP_CHECK(add_flips > 0, "w2b legacy add norm reproduces sign flips on tiny 1e-7 channels");
    }

    // 3. Opt-in --polish-biases / --polish-bias-pattern matching + zero-byte-growth GGUF patching (F32/F16/BF16)
    {
        struct ggml_init_params gp = { 16 * 1024 * 1024, nullptr, true };
        struct ggml_context * ctx = ggml_init(gp);
        ggml_tensor * t_f32  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
        ggml_tensor * t_f16  = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 8);
        ggml_tensor * t_bf16 = ggml_new_tensor_1d(ctx, GGML_TYPE_BF16, 8);
        ggml_tensor * t_q8   = ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, 32);
        ggml_tensor * t_2d   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
        ggml_tensor * t_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);

        AMP_CHECK(amp::amp_polish_is_bias_tensor("blk.0.attn_q.bias", t_f32, ""), "w2b bias matches 1D F32 .bias");
        AMP_CHECK(amp::amp_polish_is_bias_tensor("blk.0.ffn_gate.bias", t_f16, ""), "w2b bias matches 1D F16 .bias");
        AMP_CHECK(amp::amp_polish_is_bias_tensor("blk.0.ffn_exp_probs_b", t_bf16, ""), "w2b bias matches 1D BF16 ffn_exp_probs_b");
        AMP_CHECK(amp::amp_polish_is_bias_tensor("blk.0.indexer_q_norm.bias", t_f32, ""), "w2b bias matches LayerNorm .bias");
        AMP_CHECK(!amp::amp_polish_is_bias_tensor("blk.0.attn_norm.weight", t_norm, ""), "w2b bias excludes 1D norm weights");
        AMP_CHECK(!amp::amp_polish_is_bias_tensor("blk.0.attn_q.bias", t_q8, ""), "w2b bias excludes quantized tensors");
        AMP_CHECK(!amp::amp_polish_is_bias_tensor("blk.0.attn_q.bias", t_2d, ""), "w2b bias excludes 2D tensors");
        AMP_CHECK(amp::amp_polish_is_bias_tensor("blk.0.ffn_exp_probs_b", t_bf16, "ffn_exp_probs_b"), "w2b bias pattern matches ffn_exp_probs_b");
        AMP_CHECK(!amp::amp_polish_is_bias_tensor("blk.0.attn_q.bias", t_f32, "ffn_exp_probs_b"), "w2b bias pattern skips non-matching tensor");
        AMP_CHECK(amp::amp_polish_is_bias_tensor("blk.0.attn_q.bias", t_f32, "ffn_exp_probs_b, attn_q.bias"), "w2b bias CSV pattern matches second entry");

        // Zero-byte-growth atomic GGUF patch test for 1D F32/F16/BF16 bias tensors
        const fs::path tmp_gguf = fs::temp_directory_path() / "amp_w2b_bias_patch.gguf";
        std::error_code ec;
        fs::remove(tmp_gguf, ec);

        std::vector<float> b_f32(8, 0.25f), b_f16_f(8, -0.5f), b_bf16_f(8, 1.25f), n_f32(8, 2.0f);
        std::vector<ggml_fp16_t> b_f16(8);
        std::vector<ggml_bf16_t> b_bf16(8);
        ggml_fp32_to_fp16_row(b_f16_f.data(), b_f16.data(), 8);
        ggml_fp32_to_bf16_row_ref(b_bf16_f.data(), b_bf16.data(), 8);
        t_f32->data  = b_f32.data();  ggml_set_name(t_f32,  "blk.0.attn_q.bias");
        t_f16->data  = b_f16.data();  ggml_set_name(t_f16,  "blk.0.ffn_gate.bias");
        t_bf16->data = b_bf16.data(); ggml_set_name(t_bf16, "blk.0.ffn_exp_probs_b");
        t_norm->data = n_f32.data();  ggml_set_name(t_norm, "blk.0.attn_norm.weight");

        struct gguf_context * gw = gguf_init_empty();
        gguf_add_tensor(gw, t_f32);
        gguf_add_tensor(gw, t_f16);
        gguf_add_tensor(gw, t_bf16);
        gguf_add_tensor(gw, t_norm);
        AMP_CHECK(gguf_write_to_file(gw, tmp_gguf.string().c_str(), false), "w2b write temp bias GGUF");
        gguf_free(gw);
        ggml_free(ctx);

        const uintmax_t sz_before = fs::file_size(tmp_gguf, ec);
        std::vector<float> p_f32(8, 0.75f), p_f16_f(8, 1.5f), p_bf16_f(8, -0.75f);
        std::vector<ggml_fp16_t> p_f16(8);
        std::vector<ggml_bf16_t> p_bf16(8);
        ggml_fp32_to_fp16_row(p_f16_f.data(), p_f16.data(), 8);
        ggml_fp32_to_bf16_row_ref(p_bf16_f.data(), p_bf16.data(), 8);

        std::unordered_map<std::string, std::vector<uint8_t>> patches;
        patches["blk.0.attn_q.bias"].assign(reinterpret_cast<uint8_t *>(p_f32.data()), reinterpret_cast<uint8_t *>(p_f32.data()) + 8 * sizeof(float));
        patches["blk.0.ffn_gate.bias"].assign(reinterpret_cast<uint8_t *>(p_f16.data()), reinterpret_cast<uint8_t *>(p_f16.data()) + 8 * sizeof(ggml_fp16_t));
        patches["blk.0.ffn_exp_probs_b"].assign(reinterpret_cast<uint8_t *>(p_bf16.data()), reinterpret_cast<uint8_t *>(p_bf16.data()) + 8 * sizeof(ggml_bf16_t));
        std::string perr;
        AMP_CHECK(amp::amp_polish_patch_gguf_1d_atomic(tmp_gguf.string(), patches, &perr), "w2b atomic bias patch ok");
        const uintmax_t sz_after = fs::file_size(tmp_gguf, ec);
        AMP_CHECK(sz_before == sz_after, "w2b atomic bias patch has zero extra output bytes");

        struct ggml_context * rctx = nullptr;
        struct gguf_init_params rgp = { false, &rctx };
        struct gguf_context * rf = gguf_init_from_file(tmp_gguf.string().c_str(), rgp);
        AMP_CHECK(rf != nullptr && rctx != nullptr, "w2b reload patched bias GGUF");
        if (rf && rctx) {
            const float * r_f32 = reinterpret_cast<const float *>(ggml_get_tensor(rctx, "blk.0.attn_q.bias")->data);
            const ggml_fp16_t * r_f16 = reinterpret_cast<const ggml_fp16_t *>(ggml_get_tensor(rctx, "blk.0.ffn_gate.bias")->data);
            const ggml_bf16_t * r_bf16 = reinterpret_cast<const ggml_bf16_t *>(ggml_get_tensor(rctx, "blk.0.ffn_exp_probs_b")->data);
            const float * r_norm = reinterpret_cast<const float *>(ggml_get_tensor(rctx, "blk.0.attn_norm.weight")->data);
            float chk_f16[8], chk_bf16[8];
            ggml_fp16_to_fp32_row(r_f16, chk_f16, 8);
            ggml_bf16_to_fp32_row(r_bf16, chk_bf16, 8);
            AMP_CHECK(std::fabs(r_f32[0] - 0.75f) < 1e-6f && std::fabs(chk_f16[0] - 1.5f) < 1e-3f &&
                      std::fabs(chk_bf16[0] + 0.75f) < 1e-2f && std::fabs(r_norm[0] - 2.0f) < 1e-6f,
                      "w2b patched F32/F16/BF16 biases round-trip cleanly and leave untouched norm intact");
            gguf_free(rf);
            ggml_free(rctx);
        }
        fs::remove(tmp_gguf, ec);
    }

    // 4. --guard-val-kl-tol accept/reject checks
    {
        AMP_CHECK(amp::amp_polish_val_kl_ok(0.20, 0.10, false, 0.0), "w2b unguarded accepts any KL");
        AMP_CHECK(amp::amp_polish_val_kl_ok(0.10, 0.10, true, 0.0), "w2b strict guard accepts equal KL");
        AMP_CHECK(!amp::amp_polish_val_kl_ok(0.101, 0.10, true, 0.0), "w2b strict guard rejects +1% KL");
        AMP_CHECK(amp::amp_polish_val_kl_ok(0.1015, 0.10, true, 0.02), "w2b 2% tol guard accepts +1.5% KL");
        AMP_CHECK(amp::amp_polish_val_kl_ok(0.1020, 0.10, true, 0.02), "w2b 2% tol guard accepts +2.0% KL");
        AMP_CHECK(!amp::amp_polish_val_kl_ok(0.1025, 0.10, true, 0.02), "w2b 2% tol guard rejects +2.5% KL");
        AMP_CHECK(amp::amp_polish_val_kl_ok(0.104, 0.10, false, 0.05), "w2b tol-only enables guard (+4% ok)");
        AMP_CHECK(!amp::amp_polish_val_kl_ok(0.106, 0.10, false, 0.05), "w2b tol-only rejects +6%");
        AMP_CHECK(!amp::amp_polish_val_kl_ok(NAN, 0.10, true, 0.02), "w2b guard rejects NaN KL");
        AMP_CHECK(!amp::amp_polish_val_kl_ok(INFINITY, 0.10, true, 0.02), "w2b guard rejects Inf KL");
    }

    printf("  [PASS] test_w2b_polish_klmass_margin_norm_bias_guard (kl-mass FD/tail/trunc, margin FD, mult norm, F32/F16/BF16 bias 0B patch, val-KL tol)\n");
}

static void test_cuda_polish_kernels_vs_cpu(bool cpu_only) {
#ifdef GGML_USE_CUDA
    if (cpu_only) {
        printf("  [SKIP] test_cuda_polish_kernels_vs_cpu (cpu-only)\n");
        return;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        printf("  [SKIP] test_cuda_polish_kernels_vs_cpu (no CUDA device)\n");
        return;
    }

    std::mt19937 rng(20261209u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 1. W0 FP16 cache + row_mul scaled backward GEMM vs exact CPU
    {
        const int64_t T = 16, M = 64, K = 128;
        std::vector<float> W((size_t) (M * K)), G((size_t) (T * M)), mul((size_t) M);
        for (float & v : W) v = nd(rng);
        for (float & v : G) v = nd(rng);
        for (int64_t r = 0; r < M; ++r) mul[(size_t) r] = 0.8f + 0.4f * (float) r / (float) M;

        const void * key = reinterpret_cast<const void *>(0x12345678ULL);
        AMP_CHECK(amp::amp_yaqa_cuda_wcache_put_f32_as_fp16(key, W.data(), M, K), "wcache put ok");
        AMP_CHECK(amp::amp_yaqa_cuda_wcache_has(key), "wcache has key");
        std::vector<float> gin_gpu((size_t) (T * K), 0.0f), gin_cpu((size_t) (T * K), 0.0f);
        AMP_CHECK(amp::amp_yaqa_cuda_wcache_mul_mat_bwd(key, G.data(), mul.data(), T, M, K, gin_gpu.data()), "wcache mul_mat bwd ok");
        amp::amp_yaqa_cuda_wcache_clear();

        double err2 = 0.0, ref2 = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t c = 0; c < K; ++c) {
                double acc = 0.0;
                for (int64_t r = 0; r < M; ++r) acc += (double) G[(size_t) (t * M + r)] * (double) mul[(size_t) r] * (double) W[(size_t) (r * K + c)];
                const double diff = (double) gin_gpu[(size_t) (t * K + c)] - acc;
                err2 += diff * diff; ref2 += acc * acc;
            }
        }
        AMP_CHECK(std::sqrt(err2 / std::max(ref2, 1e-18)) < 2e-3, "wcache FP16 scaled backward matches CPU");
    }

    // 2. Fused GPU logit_grad (mode=0 KL and mode=1 smooth EAR) + Q8_0 lm_head backward vs exact CPU
    {
        const int32_t T = 8, V = 128;
        const int64_t K = 64;
        std::vector<float> z_t((size_t) T * (size_t) V), z_s((size_t) T * (size_t) V);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t v = 0; v < V; ++v) {
                z_t[(size_t) (t * V + v)] = 3.5f - 0.09f * (float) ((v + t * 7) % V) + 0.1f * nd(rng);
                z_s[(size_t) (t * V + v)] = z_t[(size_t) (t * V + v)] + 0.25f * nd(rng);
            }
        }
        std::vector<float> W_lm((size_t) V * (size_t) K);
        for (float & v : W_lm) v = nd(rng);
        const size_t q8_bytes = (size_t) V * ggml_row_size(GGML_TYPE_Q8_0, K);
        std::vector<uint8_t> W_q8(q8_bytes);
        ggml_quantize_init(GGML_TYPE_Q8_0);
        AMP_CHECK(ggml_quantize_chunk(GGML_TYPE_Q8_0, W_lm.data(), W_q8.data(), 0, V, K, nullptr) == q8_bytes, "quantize Q8_0 lm_head");
        std::vector<float> W_q8_deq((size_t) V * (size_t) K);
        const auto * tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
        for (int32_t v = 0; v < V; ++v) {
            tr->to_float(W_q8.data() + (size_t) v * ggml_row_size(GGML_TYPE_Q8_0, K), W_q8_deq.data() + (size_t) v * (size_t) K, K);
        }
        void * d_w_q8 = nullptr;
        AMP_CHECK(cudaMalloc(&d_w_q8, q8_bytes) == cudaSuccess, "cudaMalloc Q8_0 lm_head");
        AMP_CHECK(cudaMemcpy(d_w_q8, W_q8.data(), q8_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "cudaMemcpy Q8_0 lm_head");

        std::vector<const float *> lptrs((size_t) T);
        for (int32_t t = 0; t < T; ++t) lptrs[(size_t) t] = z_s.data() + (size_t) t * (size_t) V;

        for (int mode = 0; mode <= 2; ++mode) {
            amp::AmpReverseTape::CudaLogitTargets ctg;
            ctg.n_tok = T; ctg.n_vocab = V; ctg.mode = mode; ctg.inv_temp = 1.0; ctg.smooth_eps = 1e-3;
            ctg.hybrid_ear_w = 1.0; ctg.hybrid_ear_n = 100;
            ctg.offsets.assign((size_t) T + 1u, 0);
            ctg.p_tail.resize((size_t) T, 0.0f);
            if (mode == 2) ctg.kl_counts.resize((size_t) T, 0);

            amp::AmpKlPolishOptions popts;
            popts.loss_type = (mode == 0) ? amp::AMP_POLISH_KL_P999
                            : (mode == 1) ? amp::AMP_POLISH_EAR50
                                          : amp::AMP_POLISH_KL_EAR100;
            popts.ear_smooth_eps = 1e-3;
            popts.hybrid_ear_w   = 1.0;

            std::vector<float> gz_cpu((size_t) T * (size_t) V, 0.0f);
            double loss_cpu = 0.0;
            for (int32_t t = 0; t < T; ++t) {
                const auto tp = amp::amp_extract_teacher_pos(z_t.data() + (size_t) t * (size_t) V, V, V);
                loss_cpu += amp::amp_compute_polish_loss_and_grad(lptrs[(size_t) t], V, tp, popts, gz_cpu.data() + (size_t) t * (size_t) V);
                ctg.offsets[(size_t) t] = (int32_t) ctg.ids.size();
                if (mode == 0 || mode == 2) {
                    double mass = 0.0;
                    int32_t m = 0;
                    while (m < (int32_t) tp.probs.size()) {
                        mass += (double) tp.probs[(size_t) m];
                        ++m;
                        if (mass >= 0.999) break;
                    }
                    const int32_t n_store = (mode == 2)
                        ? std::max<int32_t>(m, std::min<int32_t>(100, (int32_t) tp.probs.size()))
                        : m;
                    for (int32_t i = 0; i < n_store; ++i) {
                        ctg.ids.push_back(tp.ids[(size_t) i]);
                        ctg.probs.push_back(tp.probs[(size_t) i]);
                    }
                    ctg.p_tail[(size_t) t] = (float) std::max(0.0, 1.0 - mass);
                    if (mode == 2) ctg.kl_counts[(size_t) t] = m;
                } else {
                    const int32_t N = std::min<int32_t>(50, (int32_t) tp.probs.size());
                    double mass = 0.0;
                    for (int32_t i = 0; i < N; ++i) {
                        ctg.ids.push_back(tp.ids[(size_t) i]);
                        ctg.probs.push_back(tp.probs[(size_t) i]);
                        mass += (double) tp.probs[(size_t) i];
                    }
                    ctg.p_tail[(size_t) t] = (float) std::max(0.0, 1.0 - mass);
                }
            }
            ctg.offsets[(size_t) T] = (int32_t) ctg.ids.size();

            std::vector<float> ge_gpu((size_t) T * (size_t) K, 0.0f);
            double loss_gpu = 0.0;
            AMP_CHECK(amp::amp_yaqa_cuda_logit_grad_and_lm_head(lptrs.data(), ctg, (int) GGML_TYPE_Q8_0, d_w_q8, K, ge_gpu.data(), &loss_gpu),
                      "GPU fused logit_grad + Q8_0 lm_head ok");
            AMP_CHECK(std::fabs(loss_gpu - loss_cpu) / std::max(std::fabs(loss_cpu), 1e-9) < 1e-4, "GPU fused loss matches CPU");

            double err2 = 0.0, ref2 = 0.0;
            for (int32_t t = 0; t < T; ++t) {
                for (int64_t c = 0; c < K; ++c) {
                    double acc = 0.0;
                    for (int32_t v = 0; v < V; ++v) acc += (double) gz_cpu[(size_t) (t * V + v)] * (double) W_q8_deq[(size_t) (v * K + c)];
                    const double diff = (double) ge_gpu[(size_t) (t * K + c)] - acc;
                    err2 += diff * diff; ref2 += acc * acc;
                }
            }
            AMP_CHECK(std::sqrt(err2 / std::max(ref2, 1e-18)) < 2e-3, "GPU fused G_embd matches CPU");

            // EXTREV-MTOKLOSS: per-token weights (0 = context position, 2 = model-written) on the fused path
            {
                amp::AmpReverseTape::CudaLogitTargets ctw = ctg;
                ctw.token_w.resize((size_t) T);
                for (int32_t t = 0; t < T; ++t) ctw.token_w[(size_t) t] = (t % 3 == 0) ? 0.0f : 2.0f;
                std::vector<float> ge_w((size_t) T * (size_t) K, 0.0f);
                double loss_w = 0.0, loss_w_ref = 0.0;
                AMP_CHECK(amp::amp_yaqa_cuda_logit_grad_and_lm_head(lptrs.data(), ctw, (int) GGML_TYPE_Q8_0, d_w_q8, K, ge_w.data(), &loss_w),
                          "tmask: GPU fused path with token weights ok");
                for (int32_t t = 0; t < T; ++t) {
                    const auto tp = amp::amp_extract_teacher_pos(z_t.data() + (size_t) t * (size_t) V, V, V);
                    loss_w_ref += (double) ctw.token_w[(size_t) t] * amp::amp_compute_polish_loss_and_grad(lptrs[(size_t) t], V, tp, popts, nullptr);
                }
                AMP_CHECK(std::fabs(loss_w - loss_w_ref) / std::max(std::fabs(loss_w_ref), 1e-9) < 1e-4, "tmask: GPU weighted loss matches CPU");
                double e2 = 0.0, r2 = 0.0, z2 = 0.0;
                for (int32_t t = 0; t < T; ++t) {
                    const double wt = (double) ctw.token_w[(size_t) t];
                    for (int64_t c = 0; c < K; ++c) {
                        double acc = 0.0;
                        for (int32_t v = 0; v < V; ++v) acc += (double) gz_cpu[(size_t) (t * V + v)] * (double) W_q8_deq[(size_t) (v * K + c)];
                        const double g = (double) ge_w[(size_t) (t * K + c)];
                        if (wt == 0.0) { z2 += g * g; continue; }
                        e2 += (g - wt * acc) * (g - wt * acc); r2 += wt * wt * acc * acc;
                    }
                }
                AMP_CHECK(z2 == 0.0 && std::sqrt(e2 / std::max(r2, 1e-18)) < 2e-3,
                          "tmask: GPU weighted G_embd = w * CPU rows, exact zeros at masked rows");
            }
        }
        cudaFree(d_w_q8);
    }

    // 3. GPU FLASH_ATTN_EXT backward with GQA + pos_off > 0 + causal mask vs exact CPU
    {
        const int64_t T = 16, kv_len = 48, pos_off = 24, n_h = 4, n_h_kv = 2, d = 64, dv = 64;
        const float scale = 1.0f / std::sqrt((float) d);
        std::vector<float> Q((size_t) (n_h * T * d)), K((size_t) (n_h_kv * kv_len * d)), V((size_t) (n_h_kv * kv_len * dv));
        std::vector<float> go((size_t) (T * n_h * dv)), mask((size_t) (T * kv_len), 0.0f);
        for (float & v : Q) v = nd(rng);
        for (float & v : K) v = nd(rng);
        for (float & v : V) v = nd(rng);
        for (float & v : go) v = nd(rng);
        for (int64_t qi = 0; qi < T; ++qi)
            for (int64_t kj = pos_off + qi + 1; kj < kv_len; ++kj)
                mask[(size_t) (qi * kv_len + kj)] = -INFINITY;

        std::vector<float> gq_gpu(Q.size(), 0.0f), gk_gpu(K.size(), 0.0f), gv_gpu(V.size(), 0.0f);
        AMP_CHECK(amp::amp_yaqa_cuda_flash_attn_bwd(
            Q.data(), K.data(), V.data(), mask.data(), go.data(),
            T, kv_len, n_h, n_h_kv, d, dv, scale, pos_off,
            gq_gpu.data(), gk_gpu.data(), gv_gpu.data()), "GPU flash_attn_bwd ok");

        std::vector<float> gq_cpu(Q.size(), 0.0f), gk_cpu(K.size(), 0.0f), gv_cpu(V.size(), 0.0f);
        const int64_t gqa = n_h / n_h_kv;
        std::vector<float> pr((size_t) kv_len), dpr((size_t) kv_len);
        for (int64_t hkv = 0; hkv < n_h_kv; ++hkv) {
            for (int64_t g = 0; g < gqa; ++g) {
                const int64_t h = hkv * gqa + g;
                for (int64_t qi = 0; qi < T; ++qi) {
                    const int64_t kj_end = std::min<int64_t>(kv_len - 1, pos_off + qi);
                    float mx = -1e30f;
                    for (int64_t kj = 0; kj <= kj_end; ++kj) {
                        float dot = 0.0f;
                        for (int64_t c = 0; c < d; ++c) dot += Q[(size_t) ((h * T + qi) * d + c)] * K[(size_t) ((hkv * kv_len + kj) * d + c)];
                        pr[(size_t) kj] = dot * scale;
                        if (pr[(size_t) kj] > mx) mx = pr[(size_t) kj];
                    }
                    double se = 0.0;
                    for (int64_t kj = 0; kj <= kj_end; ++kj) { pr[(size_t) kj] = std::exp(pr[(size_t) kj] - mx); se += pr[(size_t) kj]; }
                    for (int64_t kj = 0; kj <= kj_end; ++kj) pr[(size_t) kj] /= (float) se;
                    double pdp = 0.0;
                    for (int64_t kj = 0; kj <= kj_end; ++kj) {
                        float dp = 0.0f;
                        for (int64_t c = 0; c < dv; ++c) {
                            const float dv_o = go[(size_t) ((qi * n_h + h) * dv + c)];
                            dp += dv_o * V[(size_t) ((hkv * kv_len + kj) * dv + c)];
                            if (kj >= pos_off) gv_cpu[(size_t) ((hkv * kv_len + kj) * dv + c)] += pr[(size_t) kj] * dv_o;
                        }
                        dpr[(size_t) kj] = dp;
                        pdp += (double) pr[(size_t) kj] * (double) dp;
                    }
                    for (int64_t kj = 0; kj <= kj_end; ++kj) {
                        const float ds = pr[(size_t) kj] * (dpr[(size_t) kj] - (float) pdp) * scale;
                        for (int64_t c = 0; c < d; ++c) {
                            gq_cpu[(size_t) ((h * T + qi) * d + c)] += ds * K[(size_t) ((hkv * kv_len + kj) * d + c)];
                            if (kj >= pos_off) gk_cpu[(size_t) ((hkv * kv_len + kj) * d + c)] += ds * Q[(size_t) ((h * T + qi) * d + c)];
                        }
                    }
                }
            }
        }
        auto check_vec = [&](const std::vector<float> & a, const std::vector<float> & b, const char * msg) {
            double e2 = 0.0, r2 = 0.0;
            for (size_t i = 0; i < a.size(); ++i) { const double df = (double) a[i] - (double) b[i]; e2 += df * df; r2 += (double) b[i] * (double) b[i]; }
            AMP_CHECK(std::sqrt(e2 / std::max(r2, 1e-18)) < 2e-4, msg);
        };
        check_vec(gq_gpu, gq_cpu, "GPU flash_attn gq matches CPU");
        check_vec(gk_gpu, gk_cpu, "GPU flash_attn gk matches CPU");
        check_vec(gv_gpu, gv_cpu, "GPU flash_attn gv matches CPU");
    }

    // 4. GPU Pass-A teacher top-K extraction & Val batch evaluator vs exact CPU
    {
        const int32_t T = 8, V = 4096, Kcap = 256, sk = 20;
        std::vector<float> z_t((size_t) T * (size_t) V), z_s((size_t) T * (size_t) V);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t v = 0; v < V; ++v) {
                const int32_t r = (v + t * 37) % V;
                z_t[(size_t) (t * V + v)] = (r < 64) ? (6.0f - 0.14f * (float) r) : (-6.0f - 0.003f * (float) r);
                z_s[(size_t) (t * V + v)] = z_t[(size_t) (t * V + v)] + 0.18f * nd(rng);
            }
        }
        std::vector<const float *> pt((size_t) T), ps((size_t) T);
        for (int32_t t = 0; t < T; ++t) {
            pt[(size_t) t] = z_t.data() + (size_t) t * (size_t) V;
            ps[(size_t) t] = z_s.data() + (size_t) t * (size_t) V;
        }
        amp::AmpCudaTeacherTopKOut tk;
        AMP_CHECK(amp::amp_yaqa_cuda_extract_teacher_topk(pt.data(), T, V, Kcap, tk), "GPU extract_teacher_topk ok");

        amp::AmpReverseTape::CudaLogitTargets ltg;
        ltg.n_tok = T; ltg.n_vocab = V; ltg.mode = 2; ltg.inv_temp = 1.0; ltg.smooth_eps = 1e-3;
        ltg.hybrid_ear_w = 0.5; ltg.hybrid_ear_n = 100;
        ltg.offsets.assign((size_t) T + 1u, 0);
        ltg.kl_counts.resize((size_t) T, 0);
        ltg.p_tail.resize((size_t) T, 0.0f);
        std::vector<int32_t> kl_off((size_t) T + 1u, 0), kl_ids, t_i50((size_t) T * 50u, 0), t_n50((size_t) T, 0);
        std::vector<float> kl_prb, kl_pt((size_t) T, 0.0f), t_ls50((size_t) T * 50u, -1e30f);

        std::vector<amp::AmpTeacherPosCache> tcache((size_t) T);
        for (int32_t t = 0; t < T; ++t) {
            AMP_CHECK(tk.overflow[(size_t) t] == 0u && tk.cand_counts[(size_t) t] >= Kcap, "GPU topk no overflow");
            const auto ref = amp::amp_extract_teacher_pos(pt[(size_t) t], V, Kcap);
            tcache[(size_t) t] = ref;
            // Verify top-10 IDs and probs from GPU candidates match CPU ref
            std::vector<std::pair<float, int32_t>> cb((size_t) tk.cand_counts[(size_t) t]);
            const size_t base = (size_t) t * (size_t) tk.max_cand;
            for (int32_t i = 0; i < tk.cand_counts[(size_t) t]; ++i) cb[(size_t) i] = { tk.cand_vals[base + (size_t) i], tk.cand_ids[base + (size_t) i] };
            std::sort(cb.begin(), cb.end(), [](auto a, auto b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            for (int32_t i = 0; i < 20; ++i) {
                AMP_CHECK(cb[(size_t) i].second == ref.ids[(size_t) i], "GPU topk ID matches CPU");
                const double pg = std::exp((double) cb[(size_t) i].first - (double) tk.mx[(size_t) t]) * tk.inv_se[(size_t) t];
                AMP_CHECK(std::fabs(pg - (double) ref.probs[(size_t) i]) < 1e-5, "GPU topk prob matches CPU");
            }
            ltg.offsets[(size_t) t] = (int32_t) ltg.ids.size();
            double mk = 0.0; int32_t m = 0;
            while (m < (int32_t) ref.probs.size()) { mk += ref.probs[(size_t) m]; ++m; if (mk >= 0.999) break; }
            const int32_t ns = std::max<int32_t>(m, std::min<int32_t>(100, (int32_t) ref.probs.size()));
            for (int32_t i = 0; i < ns; ++i) { ltg.ids.push_back(ref.ids[(size_t) i]); ltg.probs.push_back(ref.probs[(size_t) i]); }
            ltg.p_tail[(size_t) t] = (float) ((m == (int32_t) ref.probs.size()) ? ref.tail_prob : std::max(0.0, 1.0 - mk));
            ltg.kl_counts[(size_t) t] = m;

            kl_off[(size_t) t] = (int32_t) kl_ids.size();
            for (int32_t i = 0; i < (int32_t) ref.probs.size(); ++i) { kl_ids.push_back(ref.ids[(size_t) i]); kl_prb.push_back(ref.probs[(size_t) i]); }
            kl_pt[(size_t) t] = (float) ref.tail_prob;
            t_n50[(size_t) t] = 50;
            for (int32_t i = 0; i < 50; ++i) { t_ls50[(size_t) t * 50u + (size_t) i] = ref.logits_shifted[(size_t) i]; t_i50[(size_t) t * 50u + (size_t) i] = ref.ids[(size_t) i]; }
        }
        ltg.offsets[(size_t) T] = (int32_t) ltg.ids.size();
        kl_off[(size_t) T] = (int32_t) kl_ids.size();

        amp::AmpCudaValBatchOut vout;
        AMP_CHECK(amp::amp_yaqa_cuda_eval_val_batch(ps.data(), ltg, kl_off, kl_ids, kl_prb, kl_pt, t_ls50, t_i50, t_n50, sk, vout),
                  "GPU eval_val_batch ok");
        amp::AmpKlPolishOptions popts, kopts;
        popts.loss_type = amp::AMP_POLISH_KL_EAR100; popts.ear_smooth_eps = 1e-3; popts.hybrid_ear_w = 0.5;
        kopts.loss_type = amp::AMP_POLISH_KL;
        kld_topk::sampler_params sp; sp.top_k = sk; sp.temp = 1.0; sp.top_p = 0.95; sp.min_p = 0.0;
        for (int32_t t = 0; t < T; ++t) {
            const double l_ref = amp::amp_compute_polish_loss_and_grad(ps[(size_t) t], V, tcache[(size_t) t], popts, nullptr);
            const double k_ref = amp::amp_compute_polish_loss_and_grad(ps[(size_t) t], V, tcache[(size_t) t], kopts, nullptr);
            AMP_CHECK(std::fabs(vout.loss[(size_t) t] - l_ref) < 1e-4, "GPU val loss matches CPU");
            AMP_CHECK(std::fabs(vout.kl[(size_t) t]   - k_ref) < 1e-4, "GPU val kl matches CPU");
            AMP_CHECK(vout.stu_overflow[(size_t) t] == 0u, "GPU val student topk no overflow");
            std::vector<double> sv((size_t) sk);
            for (int i = 0; i < sk; ++i) sv[(size_t) i] = (double) vout.stu_top_vals[(size_t) t * (size_t) sk + (size_t) i];
            const auto dq_gpu = kld_topk::apply_sampler_from_sorted(vout.stu_top_ids.data() + (size_t) t * (size_t) sk, sv.data(), sk, sp);
            const auto dq_cpu = kld_topk::apply_sampler(ps[(size_t) t], V, sp);
            AMP_CHECK(dq_gpu.n == dq_cpu.n && std::fabs(kld_topk::sampler_ear(dq_gpu, dq_cpu) - 1.0) < 1e-6, "GPU val student sampler exact match");
        }
    }

    // 5. GPU elementwise backward kernels (RMS_NORM, GLU_SPLIT, MUL_EQ, MUL_1D) vs exact CPU
    {
        const int64_t R = 16, K = 128, nel = R * K;
        std::vector<float> x((size_t) nel), y((size_t) nel), go((size_t) nel), w((size_t) K);
        for (float & v : x)  v = nd(rng);
        for (float & v : y)  v = nd(rng);
        for (float & v : go) v = nd(rng);
        for (float & v : w)  v = 1.0f + 0.2f * nd(rng);

        std::vector<float> gx_gpu((size_t) nel), gx_cpu((size_t) nel);
        AMP_CHECK(amp::amp_yaqa_cuda_rms_norm_bwd(x.data(), go.data(), R, K, 1e-6f, gx_gpu.data()), "GPU rms_norm_bwd ok");
        for (int64_t r = 0; r < R; ++r) {
            double s2 = 0.0, dot = 0.0;
            for (int64_t c = 0; c < K; ++c) { s2 += (double) x[r*K+c]*x[r*K+c]; dot += (double) go[r*K+c]*x[r*K+c]; }
            const double ir = 1.0 / std::sqrt(s2 / K + 1e-6), cf = ir*ir*ir * dot / K;
            for (int64_t c = 0; c < K; ++c) gx_cpu[r*K+c] = (float) (ir * go[r*K+c] - cf * x[r*K+c]);
        }
        std::vector<float> g0g((size_t) nel), g1g((size_t) nel), gwg((size_t) K);
        AMP_CHECK(amp::amp_yaqa_cuda_mul_eq_bwd(x.data(), y.data(), go.data(), nel, g0g.data(), g1g.data()), "GPU mul_eq_bwd ok");
        AMP_CHECK(amp::amp_yaqa_cuda_mul_1d_bwd(x.data(), w.data(), go.data(), R, K, g0g.data(), gwg.data()), "GPU mul_1d_bwd ok");
        AMP_CHECK(amp::amp_yaqa_cuda_glu_split_bwd(x.data(), y.data(), go.data(), nel, (int) GGML_GLU_OP_SWIGLU, g0g.data(), g1g.data()), "GPU glu_split_bwd ok");
        double e2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < (size_t) nel; ++i) { double d = gx_gpu[i] - gx_cpu[i]; e2 += d*d; r2 += gx_cpu[i]*gx_cpu[i]; }
        AMP_CHECK(std::sqrt(e2 / std::max(r2, 1e-18)) < 1e-4, "GPU rms_norm_bwd matches CPU");
    }

    // 6. GPU direct_mul_mat_bwd & direct_mul_mat_id_bwd for ALL v3 formats (both device VRAM and host RAM pointers)
    {
        struct V3BwdCase {
            ggml_type type;
            int64_t   K;
            const char * label;
        };
        const V3BwdCase cases[] = {
            { GGML_TYPE_AIT2_U,      256, "AIT2_U(256)" },
            { GGML_TYPE_AIT2P_U,     256, "AIT2P_U(256)" },
            { GGML_TYPE_AIT3_U,      256, "AIT3_U(256)" },
            { GGML_TYPE_AIT4_U2_512, 512, "AIT4_U2_512(512)" },
            { GGML_TYPE_AIT5_U,      256, "AIT5_U(256)" },
            { GGML_TYPE_AIF25_V3,    256, "AIF25_V3(256)" },
            { GGML_TYPE_AIF25_V3_128,128, "AIF25_V3_128(128)" },
            { GGML_TYPE_AIF25_V3_128,256, "AIF25_V3_128(256)" },
            { GGML_TYPE_AIF25_V3_128,512, "AIF25_V3_128(512)" },
            { GGML_TYPE_AIF25_V3_128,1024,"AIF25_V3_128(1024)" },
            { GGML_TYPE_AIF35_V3,    256, "AIF35_V3(256)" },
            { GGML_TYPE_AIF35_V3,    512, "AIF35_V3(512)" },
            { GGML_TYPE_AIF35_V3_128,128, "AIF35_V3_128(128)" },
            { GGML_TYPE_AIF35_V3_128,256, "AIF35_V3_128(256)" },
            { GGML_TYPE_AIF35_V3_128,512, "AIF35_V3_128(512)" },
            { GGML_TYPE_AI65NL,      256, "AI65NL(256)" },
            { GGML_TYPE_AI65NL,      128, "AI65NL(128)" },
            { GGML_TYPE_AI8H,        256, "AI8H(256)" },
            { GGML_TYPE_AI8H,        128, "AI8H(128)" },
        };
        ai4_v3_encode_opts eopt;
        eopt.refine_passes = 1;
        eopt.mm_iters = 0;

        for (const auto & tc : cases) {
            const int64_t M = 32, T = 8, K = tc.K;
            const int64_t E = 6;
            const size_t slice_b = amp::amp_exact_tensor_nbytes(tc.type, K, M, 1);
            AMP_CHECK(slice_b > 0, tc.label);
            std::vector<float> W_f32((size_t) E * (size_t) M * (size_t) K);
            for (float & v : W_f32) v = 0.08f * nd(rng);
            std::vector<uint8_t> W_enc((size_t) E * slice_b);
            std::vector<float>   W_deq((size_t) E * (size_t) M * (size_t) K);
            // AIT2P_U shares the exact 544 B/unit slab layout (hdr+streams) with AIT2_U, decoded with C=0 pair table.
            const ggml_type enc_type = (tc.type == GGML_TYPE_AIT2P_U) ? GGML_TYPE_AIT2_U : tc.type;
            for (int64_t e = 0; e < E; ++e) {
                AMP_CHECK(ai4_v3_cpu_encode_tensor_ex(
                    enc_type, W_f32.data() + (size_t) e * (size_t) M * (size_t) K, M, K,
                    nullptr, nullptr, eopt, W_enc.data() + (size_t) e * slice_b, slice_b),
                    "encode v3 tensor for GPU direct backward test");
                for (int64_t g = 0; g < M / 16; ++g) {
                    AMP_CHECK(ggml_ai4_dequantize_slab(
                        tc.type, W_enc.data() + (size_t) e * slice_b, K, g,
                        W_deq.data() + ((size_t) e * (size_t) M + (size_t) g * 16u) * (size_t) K),
                        "dequantize v3 ref");
                }
            }

            void * d_w = nullptr;
            AMP_CHECK(cudaMalloc(&d_w, W_enc.size()) == cudaSuccess, "cudaMalloc v3 tensor");
            AMP_CHECK(cudaMemcpy(d_w, W_enc.data(), W_enc.size(), cudaMemcpyHostToDevice) == cudaSuccess, "cudaMemcpy v3 tensor");

            // 6A. direct_mul_mat_bwd (expert 0 slice) from both GPU VRAM and Host RAM
            {
                std::vector<float> G((size_t) T * (size_t) M);
                for (float & v : G) v = nd(rng);
                std::vector<float> gin_ref((size_t) T * (size_t) K, 0.0f);
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t c = 0; c < K; ++c) {
                        double acc = 0.0;
                        for (int64_t r = 0; r < M; ++r) acc += (double) G[(size_t) (t * M + r)] * (double) W_deq[(size_t) (r * K + c)];
                        gin_ref[(size_t) (t * K + c)] = (float) acc;
                    }
                }
                for (int from_host = 0; from_host < 2; ++from_host) {
                    const void * wptr = from_host ? static_cast<const void *>(W_enc.data()) : d_w;
                    std::vector<float> gin_gpu((size_t) T * (size_t) K, 0.0f);
                    AMP_CHECK(amp::amp_yaqa_cuda_direct_mul_mat_bwd((int) tc.type, wptr, G.data(), T, M, K, gin_gpu.data()),
                              "direct_mul_mat_bwd v3 ok");
                    double e2 = 0.0, r2 = 0.0;
                    for (size_t i = 0; i < gin_ref.size(); ++i) {
                        const double df = (double) gin_gpu[i] - (double) gin_ref[i];
                        e2 += df * df;
                        r2 += (double) gin_ref[i] * (double) gin_ref[i];
                    }
                    AMP_CHECK(std::sqrt(e2 / std::max(r2, 1e-18)) < 2e-4, "direct_mul_mat_bwd v3 matches CPU");
                }
            }

            // 6B. direct_mul_mat_id_bwd across non-contiguous active experts {1, 4} from both GPU VRAM and Host RAM
            {
                const int32_t active_exps[2] = { 1, 4 };
                const int64_t exp_offsets[3] = { 0, 3, 8 };
                const int64_t total_ns = 8;
                std::vector<float> g_ex((size_t) total_ns * (size_t) M);
                for (float & v : g_ex) v = nd(rng);
                std::vector<float> gin_ref((size_t) total_ns * (size_t) K, 0.0f);
                for (int ai = 0; ai < 2; ++ai) {
                    const int32_t ex = active_exps[ai];
                    for (int64_t s = exp_offsets[ai]; s < exp_offsets[ai + 1]; ++s) {
                        for (int64_t c = 0; c < K; ++c) {
                            double acc = 0.0;
                            for (int64_t r = 0; r < M; ++r) {
                                acc += (double) g_ex[(size_t) (s * M + r)] *
                                       (double) W_deq[(size_t) ((ex * M + r) * K + c)];
                            }
                            gin_ref[(size_t) (s * K + c)] = (float) acc;
                        }
                    }
                }
                for (int from_host = 0; from_host < 2; ++from_host) {
                    const void * wptr = from_host ? static_cast<const void *>(W_enc.data()) : d_w;
                    std::vector<float> gin_gpu((size_t) total_ns * (size_t) K, 0.0f);
                    AMP_CHECK(amp::amp_yaqa_cuda_direct_mul_mat_id_bwd(
                        (int) tc.type, wptr, M, K, E, slice_b,
                        active_exps, exp_offsets, 2, g_ex.data(), gin_gpu.data()),
                        "direct_mul_mat_id_bwd v3 ok");
                    double e2 = 0.0, r2 = 0.0;
                    for (size_t i = 0; i < gin_ref.size(); ++i) {
                        const double df = (double) gin_gpu[i] - (double) gin_ref[i];
                        e2 += df * df;
                        r2 += (double) gin_ref[i] * (double) gin_ref[i];
                    }
                    AMP_CHECK(std::sqrt(e2 / std::max(r2, 1e-18)) < 2e-4, "direct_mul_mat_id_bwd v3 matches CPU");
                }
            }
            cudaFree(d_w);
        }
    }

    printf("  [PASS] test_cuda_polish_kernels_vs_cpu (wcache FP16, fused KL/EAR+Q8_0 lm_head, GQA flash_attn, PassA topk, Val eval, elem bwd, v3 GPU/Host mm+mmid)\n");
#else
    (void) cpu_only;
#endif
}

static void test_cuda_v3_encoder_parity(bool cpu_only) {
#ifdef GGML_USE_CUDA
    if (cpu_only) {
        printf("  [SKIP] test_cuda_v3_encoder_parity (cpu-only)\n");
        return;
    }
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        printf("  [SKIP] test_cuda_v3_encoder_parity (no CUDA device)\n");
        return;
    }
    std::mt19937 rng(20261219u);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    const int64_t M = 16, K = 512, R = 24;
    std::vector<float> W((size_t) M * (size_t) K);
    for (float & v : W) v = nd(rng);
    std::vector<double> X((size_t) R * (size_t) K);
    for (double & v : X) v = (double) nd(rng) * 15.0;
    std::vector<double> H((size_t) K * (size_t) K, 0.0);
    for (int64_t i = 0; i < K; ++i) {
        H[(size_t) i * (size_t) K + (size_t) i] = 0.02;
        for (int64_t j = 0; j < K; ++j) {
            double s = 0.0;
            for (int64_t r = 0; r < R; ++r) s += X[(size_t) r * (size_t) K + (size_t) i] * X[(size_t) r * (size_t) K + (size_t) j];
            H[(size_t) i * (size_t) K + (size_t) j] += s / (double) R;
        }
    }
    auto eval_wsqnr = [&](const std::vector<float> & W_hat) {
        double sig = 0.0, err = 0.0;
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t i = 0; i < K; ++i) {
                double hw = 0.0, he = 0.0;
                for (int64_t j = 0; j < K; ++j) {
                    const double hij = H[(size_t) i * (size_t) K + (size_t) j];
                    hw += hij * (double) W[(size_t) r * (size_t) K + (size_t) j];
                    he += hij * ((double) W[(size_t) r * (size_t) K + (size_t) j] - (double) W_hat[(size_t) r * (size_t) K + (size_t) j]);
                }
                sig += (double) W[(size_t) r * (size_t) K + (size_t) i] * hw;
                err += ((double) W[(size_t) r * (size_t) K + (size_t) i] - (double) W_hat[(size_t) r * (size_t) K + (size_t) i]) * he;
            }
        }
        return 10.0 * std::log10(sig / std::max(err, 1e-30));
    };

    for (ggml_type t : { GGML_TYPE_AIT3_U, GGML_TYPE_AIF25_V3, GGML_TYPE_AI8H }) {
        ai4_v3_hess_plan plan;
        AMP_CHECK(ai4_v3_build_hess_plan_fp64(H.data(), K, ai4_v3_rot_size(t, K), t, 0.05, nullptr, plan), "parity plan ok");
        const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
        std::vector<uint8_t> b_cpu(nb), b_gpu(nb);
        ai4_v3_encode_opts opts;
        opts.ldlq_mode = AI4_V3_LDLQ_AUTO_BLK8; opts.mm_iters = 2; opts.refine_passes = 2; opts.use_psp = true;
        AMP_CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, opts, b_cpu.data(), nb), "cpu enc parity ok");
        AMP_CHECK(ai4_v3_cuda_encode_tensor_ex(t, W.data(), M, K, &plan, nullptr, opts, b_gpu.data(), nb, nullptr) == 0, "cuda enc parity ok");
        std::vector<float> dq_cpu((size_t) M * (size_t) K), dq_gpu((size_t) M * (size_t) K);
        AMP_CHECK(ggml_ai4_dequantize_slab(t, b_cpu.data(), K, 0, dq_cpu.data()), "deq cpu parity ok");
        AMP_CHECK(ggml_ai4_dequantize_slab(t, b_gpu.data(), K, 0, dq_gpu.data()), "deq gpu parity ok");
        const double db_c = eval_wsqnr(dq_cpu), db_g = eval_wsqnr(dq_gpu);
        AMP_CHECK(std::fabs(db_c - db_g) < 0.35, "CPU vs CUDA H-weighted SQNR within 0.35 dB");
    }
    for (int64_t tK : { 256LL, 512LL, 1024LL }) {
        std::vector<double> Ht((size_t) tK * (size_t) tK, 0.0);
        for (int64_t i = 0; i < tK; ++i) Ht[(size_t) i * (size_t) tK + (size_t) i] = 1.0 + 0.01 * (double) (i % 17);
        for (int64_t i = 0; i + 1 < tK; i += 2) { Ht[(size_t) i * (size_t) tK + (size_t) (i + 1)] = 0.25; Ht[(size_t) (i + 1) * (size_t) tK + (size_t) i] = 0.25; }
        std::vector<float> Wt((size_t) M * (size_t) tK);
        for (float & v : Wt) v = nd(rng);
        ai4_v3_hess_plan pt;
        AMP_CHECK(ai4_v3_build_hess_plan_fp64(Ht.data(), tK, ai4_v3_rot_size(GGML_TYPE_AIF25_V3_128, tK), GGML_TYPE_AIF25_V3_128, 0.05, nullptr, pt),
                  "AIF25_V3_128 parity plan ok");
        const size_t nbt = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3_128, M, tK);
        std::vector<uint8_t> bc(nbt), bg(nbt);
        ai4_v3_encode_opts optt;
        optt.ldlq_mode = AI4_V3_LDLQ_AUTO_BLK8; optt.mm_iters = 2; optt.refine_passes = 2; optt.use_psp = true;
        AMP_CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3_128, Wt.data(), M, tK, &pt, nullptr, optt, bc.data(), nbt), "AIF25_V3_128 cpu ok");
        AMP_CHECK(ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIF25_V3_128, Wt.data(), M, tK, &pt, nullptr, optt, bg.data(), nbt, nullptr) == 0, "AIF25_V3_128 gpu ok");
        std::vector<float> dqc((size_t) M * (size_t) tK), dqg((size_t) M * (size_t) tK);
        AMP_CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3_128, bc.data(), tK, 0, dqc.data()), "deq cpu 128");
        AMP_CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3_128, bg.data(), tK, 0, dqg.data()), "deq gpu 128");
        double e_diff = 0.0, e_norm = 0.0;
        for (size_t idx = 0; idx < dqc.size(); ++idx) {
            const double d = (double) dqc[idx] - (double) dqg[idx];
            e_diff += d * d;
            e_norm += (double) Wt[idx] * (double) Wt[idx];
        }
        AMP_CHECK(e_diff / std::max(e_norm, 1e-18) < 0.02, "AIF25_V3_128 K=256/512/1024 CPU/CUDA dequant parity");
    }

    printf("  [PASS] test_cuda_v3_encoder_parity (AIT3_U, AIF25_V3, AIF25_V3_128[256..1024], AI8H CPU/CUDA parity)\n");
#else
    (void) cpu_only;
#endif
}

static void test_sprint1_cuda_p0_regressions(bool cpu_only) {
#ifdef GGML_USE_CUDA
    if (cpu_only) {
        printf("  [SKIP] test_sprint1_cuda_p0_regressions (cpu-only)\n");
        return;
    }
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        printf("  [SKIP] test_sprint1_cuda_p0_regressions (no CUDA device)\n");
        return;
    }

    // 1. P0-1: Forced 2nd-pass AIF25_V3 wins at K=512,1024 -> 5x repeated GPU runs must be 100% deterministic & race-free!
    std::mt19937 rng(20261224u);
    std::normal_distribution<float> nd(0.0f, 0.06f);
    for (int64_t K : { 512LL, 1024LL }) {
        const int64_t M = 64, R = 8;
        std::vector<double> X((size_t) R * (size_t) K);
        for (double & v : X) v = (double) nd(rng) * 20.0;
        std::vector<double> H((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i) {
            H[(size_t) i * (size_t) K + (size_t) i] = 0.01;
            for (int64_t j = 0; j < K; ++j) {
                double s = 0.0;
                for (int64_t r = 0; r < R; ++r) s += X[(size_t) r * (size_t) K + (size_t) i] * X[(size_t) r * (size_t) K + (size_t) j];
                H[(size_t) i * (size_t) K + (size_t) j] += s / (double) R;
            }
        }
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);

        ai4_v3_hess_plan plan;
        AMP_CHECK(ai4_v3_build_hess_plan_gpu_fp64(H.data(), K, ai4_v3_rot_size(GGML_TYPE_AIF25_V3, K), GGML_TYPE_AIF25_V3, 0.05, nullptr, plan),
                  "GPU hess plan for AIF25 pass-select regression");
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
        std::vector<uint8_t> b_p1(nb), b_p2_ref(nb), b_p2_rep(nb);
        ai4_v3_encode_opts o1, o2;
        o1.ldlq_mode = AI4_V3_LDLQ_BLK128; o1.mm_iters = 0; o1.refine_passes = 1; o1.use_psp = true;
        o2 = o1; o2.refine_passes = 2;

        AMP_CHECK(ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o1, b_p1.data(), nb, nullptr) == 0,
                  "GPU AIF25 pass1 encode ok");
        AMP_CHECK(ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o2, b_p2_ref.data(), nb, nullptr) == 0,
                  "GPU AIF25 pass2 encode ok");
        AMP_CHECK(std::memcmp(b_p1.data(), b_p2_ref.data(), nb) != 0,
                  "AIF25 pass2 wins over pass1 on at least one row (exercises k_v3_aif25_pass_select)");

        for (int rep = 0; rep < 5; ++rep) {
            AMP_CHECK(ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan, nullptr, o2, b_p2_rep.data(), nb, nullptr) == 0,
                      "repeated GPU AIF25 pass2 encode ok");
            AMP_CHECK(std::memcmp(b_p2_ref.data(), b_p2_rep.data(), nb) == 0,
                      "repeated GPU AIF25 pass2 encodes are bit-identical (zero inter-warp race)");
        }

        // Check independent deserialization SQNR retention (pass2 >= pass1)
        std::vector<float> dq1((size_t) M * (size_t) K), dq2((size_t) M * (size_t) K);
        for (int64_t g = 0; g < M / 16; ++g) {
            AMP_CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3, b_p1.data(), K, g, dq1.data() + (size_t) g * 16u * (size_t) K), "deq p1");
            AMP_CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIF25_V3, b_p2_ref.data(), K, g, dq2.data() + (size_t) g * 16u * (size_t) K), "deq p2");
        }
        auto werr = [&](const std::vector<float> & W_hat) {
            double e = 0.0;
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t i = 0; i < K; ++i) {
                    double he = 0.0;
                    const double * Hi = H.data() + (size_t) i * (size_t) K;
                    for (int64_t j = 0; j < K; ++j) {
                        he += Hi[j] * ((double) W[(size_t) r * (size_t) K + (size_t) j] - (double) W_hat[(size_t) r * (size_t) K + (size_t) j]);
                    }
                    e += ((double) W[(size_t) r * (size_t) K + (size_t) i] - (double) W_hat[(size_t) r * (size_t) K + (size_t) i]) * he;
                }
            }
            return e;
        };
        AMP_CHECK(werr(dq2) <= werr(dq1) + 1e-6, "AIF25 GPU pass2 weighted error <= pass1 across repeated deserialization");
    }

    // 2. P0-6 + P1-11 + P1-2: Error propagation, sentinel safety, RAII cleanup on error, & thread cache release!
    {
        const int64_t M = 32, K = 512;
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
        std::vector<float> W((size_t) M * (size_t) K, 0.05f);
        std::vector<double> H_err((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i) {
            H_err[(size_t) i * (size_t) K + (size_t) i] = 1.0 + 0.01 * (double) (i % 13);
            if (i + 1 < K) {
                H_err[(size_t) i * (size_t) K + (size_t) (i + 1)] = 0.2;
                H_err[(size_t) (i + 1) * (size_t) K + (size_t) i] = 0.2;
            }
        }
        ai4_v3_hess_plan plan_err;
        AMP_CHECK(ai4_v3_build_hess_plan_gpu_fp64(
            H_err.data(), K, ai4_v3_rot_size(GGML_TYPE_AIF25_V3, K), GGML_TYPE_AIF25_V3, 0.05, nullptr, plan_err),
            "GPU hess plan for error-injection regression");

        std::vector<uint8_t> out_buf(nb, 0xA5u);
        ai4_v3_encode_opts o;
        o.ldlq_mode = AI4_V3_LDLQ_BLK128; o.mm_iters = 0; o.refine_passes = 2; o.use_psp = true;

        // Warm once with real Hessian plan (engages run_ldlq_128_range & thread cache), then snapshot free VRAM
        AMP_CHECK(ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan_err, nullptr, o, out_buf.data(), nb, nullptr) == 0,
                  "CUDA warmup before error-injection ok");
        size_t free_before = 0, total_mem = 0;
        AMP_CHECK(cudaMemGetInfo(&free_before, &total_mem) == cudaSuccess, "cudaMemGetInfo before error injection");

        for (int it = 0; it < 4; ++it) {
            std::fill(out_buf.begin(), out_buf.end(), 0xA5u);
            ai4_v3_cuda_set_test_fail_next_ldlq(it + 1);
            const int rc = ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan_err, nullptr, o, out_buf.data(), nb, nullptr);
            bool sentinel_intact = true;
            for (uint8_t b : out_buf) { if (b != 0xA5u) { sentinel_intact = false; break; } }
            AMP_CHECK(rc != 0 && sentinel_intact,
                      "CUDA LDLQ failure aborts immediately without overwriting caller sentinel buffer");
        }
        ai4_v3_cuda_set_test_fail_next_ldlq(0);
        size_t free_after_fail = 0;
        AMP_CHECK(cudaMemGetInfo(&free_after_fail, &total_mem) == cudaSuccess, "cudaMemGetInfo after error injection");
        AMP_CHECK(free_before <= free_after_fail + (1ULL << 20),
                  "repeated CUDA failure paths do not leak per-call allocations/events");

        // Subsequent normal call still succeeds cleanly, and thread cache release frees VRAM
        AMP_CHECK(ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, &plan_err, nullptr, o, out_buf.data(), nb, nullptr) == 0,
                  "CUDA encode recovers cleanly after injected failure");
        ai4_v3_cuda_release_thread_cache();
        size_t free_after_rel = 0;
        AMP_CHECK(cudaMemGetInfo(&free_after_rel, &total_mem) == cudaSuccess && free_after_rel >= free_after_fail,
                  "ai4_v3_cuda_release_thread_cache cleanly frees device cache");
    }

    printf("  [PASS] test_sprint1_cuda_p0_regressions (AIF25 pass-select race, error sentinel/RAII, cache release)\n");
#else
    (void) cpu_only;
#endif
}

static void test_gdn_and_ssm_conv_backward_fd() {
    std::mt19937 rng(20261211u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // 1. Exact SSM_CONV backward finite-difference check (nr=72 >= 64 exercises multithreading + 1t vs 4t parity)
    {
        const int64_t nc = 4, nr = 72, n_t = 5, n_s = 2, ncs = nc - 1 + n_t;
        std::vector<float> s0((size_t) (ncs * nr * n_s)), ck((size_t) (nc * nr)), gout((size_t) (nr * n_t * n_s));
        for (float & v : s0)   v = nd(rng);
        for (float & v : ck)   v = nd(rng);
        for (float & v : gout) v = nd(rng);

        auto fwd_loss = [&](const std::vector<float> & x) -> double {
            double L = 0.0;
            for (int64_t i3 = 0; i3 < n_s; ++i3) {
                for (int64_t i2 = 0; i2 < n_t; ++i2) {
                    for (int64_t i1 = 0; i1 < nr; ++i1) {
                        double acc = 0.0;
                        for (int64_t i0 = 0; i0 < nc; ++i0) {
                            acc += (double) x[(size_t) ((i3 * nr + i1) * ncs + (i2 + i0))] *
                                   (double) ck[(size_t) (i1 * nc + i0)];
                        }
                        L += acc * (double) gout[(size_t) ((i3 * n_t + i2) * nr + i1)];
                    }
                }
            }
            return L;
        };

        std::vector<float> gs0_1t(s0.size(), 0.0f), gs0_ana(s0.size(), 0.0f);
        AMP_CHECK(amp::amp_ssm_conv_bwd_cpu(gout.data(), ck.data(), nc, ncs, nr, n_t, n_s, gs0_1t.data(), 1),
                  "amp_ssm_conv_bwd_cpu 1t ok");
        AMP_CHECK(amp::amp_ssm_conv_bwd_cpu(gout.data(), ck.data(), nc, ncs, nr, n_t, n_s, gs0_ana.data(), 4),
                  "amp_ssm_conv_bwd_cpu 4t ok");
        AMP_CHECK(gs0_1t == gs0_ana, "SSM_CONV 1-thread vs 4-thread bit-identical");

        const float h = 1e-3f;
        double e2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < s0.size(); ++i) {
            std::vector<float> xp = s0, xm = s0;
            xp[i] += h; xm[i] -= h;
            const double gn = (fwd_loss(xp) - fwd_loss(xm)) / (2.0 * (double) h);
            const double d  = (double) gs0_ana[i] - gn;
            e2 += d * d;
            r2 += gn * gn;
        }
        AMP_CHECK(std::sqrt(e2 / std::max(r2, 1e-18)) < 2e-4, "SSM_CONV analytical grad matches FD");
    }

    // 2. Exact GATED_DELTA_NET backward finite-difference check (scalar GQA, vector KDA, AND H_q!=H_k + B_q<B broadcast!)
    struct GdnCase { int64_t S_v, H, H_q, H_k, T, B, B_q, B_k, G_d; const char * label; };
    const GdnCase cases[] = {
        { 6, 4, 2, 2, 5, 1, 1, 1, 1, "scalar_g_gqa" },
        { 6, 2, 2, 2, 4, 2, 2, 2, 6, "vector_kda_b2" },
        { 4, 4, 2, 1, 4, 2, 1, 2, 1, "scalar_g_hq_ne_hk_bq_bcast" },
    };

    for (const auto & tc : cases) {
        const size_t ss = (size_t) (tc.S_v * tc.S_v);
        std::vector<float> q((size_t) (tc.S_v * tc.H_q * tc.T * tc.B_q));
        std::vector<float> k((size_t) (tc.S_v * tc.H_k * tc.T * tc.B_k));
        std::vector<float> v((size_t) (tc.S_v * tc.H   * tc.T * tc.B));
        std::vector<float> g((size_t) (tc.G_d * tc.H   * tc.T * tc.B));
        std::vector<float> beta((size_t) (tc.H * tc.T * tc.B));
        std::vector<float> s0((size_t) (tc.S_v * tc.S_v * tc.H * tc.B));
        std::vector<float> dy((size_t) (tc.S_v * tc.H * tc.T * tc.B));

        for (float & x : q)    x = nd(rng);
        for (float & x : k)    x = nd(rng);
        for (float & x : v)    x = nd(rng);
        for (float & x : g)    x = -0.1f - std::fabs(nd(rng)); // negative log-decay
        for (float & x : beta) x = 0.2f + 0.6f * (1.0f / (1.0f + std::exp(-nd(rng))));
        for (float & x : s0)   x = 0.2f * nd(rng);
        for (float & x : dy)   x = nd(rng);

        auto gdn_loss = [&](const std::vector<float> & qx, const std::vector<float> & kx,
                            const std::vector<float> & vx, const std::vector<float> & gx,
                            const std::vector<float> & bx, const std::vector<float> & sx) -> double {
            const double scale = 1.0 / std::sqrt((double) tc.S_v);
            const bool kda = (tc.G_d == tc.S_v);
            const int64_t rq3 = tc.B / tc.B_q, rk3 = tc.B / tc.B_k;
            double L = 0.0;
            for (int64_t b = 0; b < tc.B; ++b) {
                for (int64_t h = 0; h < tc.H; ++h) {
                    const int64_t iq1 = h % tc.H_q, ik1 = h % tc.H_k;
                    const int64_t iq3 = b / rq3,    ik3 = b / rk3;
                    std::vector<double> M(ss);
                    for (size_t idx = 0; idx < ss; ++idx) M[idx] = (double) sx[(size_t) (b * tc.H + h) * ss + idx];
                    for (int64_t t = 0; t < tc.T; ++t) {
                        const float * qt = qx.data() + (size_t) (((iq3 * tc.T + t) * tc.H_q + iq1) * tc.S_v);
                        const float * kt = kx.data() + (size_t) (((ik3 * tc.T + t) * tc.H_k + ik1) * tc.S_v);
                        const float * vt = vx.data() + (size_t) (((b   * tc.T + t) * tc.H   + h  ) * tc.S_v);
                        const float * gt = gx.data() + (size_t) (((b   * tc.T + t) * tc.H   + h  ) * tc.G_d);
                        const double  bt = (double) bx[(size_t) ((b * tc.T + t) * tc.H + h)];
                        const float * dyt = dy.data() + (size_t) (((b * tc.T + t) * tc.H + h) * tc.S_v);

                        std::vector<double> del((size_t) tc.S_v);
                        for (int64_t j = 0; j < tc.S_v; ++j) {
                            double pred = 0.0;
                            for (int64_t i = 0; i < tc.S_v; ++i) {
                                const double a = std::exp((double) (kda ? gt[i] : gt[0]));
                                M[(size_t) (j * tc.S_v + i)] *= a;
                                pred += M[(size_t) (j * tc.S_v + i)] * (double) kt[i];
                            }
                            del[(size_t) j] = ((double) vt[j] - pred) * bt;
                        }
                        for (int64_t j = 0; j < tc.S_v; ++j) {
                            double yj = 0.0;
                            for (int64_t i = 0; i < tc.S_v; ++i) {
                                M[(size_t) (j * tc.S_v + i)] += del[(size_t) j] * (double) kt[i];
                                yj += M[(size_t) (j * tc.S_v + i)] * (double) qt[i];
                            }
                            L += scale * yj * (double) dyt[j];
                        }
                    }
                }
            }
            return L;
        };

        std::vector<float> gq1(q.size()), gk1(k.size()), gv1(v.size()), gg1(g.size()), gbeta1(beta.size()), gs01(s0.size());
        AMP_CHECK(amp::amp_gdn_bwd_cpu(
                      q.data(), k.data(), v.data(), g.data(), beta.data(), s0.data(), dy.data(),
                      tc.S_v, tc.H, tc.H_q, tc.H_k, tc.T, tc.B, tc.B_q, tc.B_k, tc.G_d,
                      gq1.data(), gk1.data(), gv1.data(), gg1.data(), gbeta1.data(), gs01.data(), 1),
                  "amp_gdn_bwd_cpu 1t ok");

        std::vector<float> gq(q.size()), gk(k.size()), gv(v.size()), gg(g.size()), gbeta(beta.size()), gs0(s0.size());
        AMP_CHECK(amp::amp_gdn_bwd_cpu(
                      q.data(), k.data(), v.data(), g.data(), beta.data(), s0.data(), dy.data(),
                      tc.S_v, tc.H, tc.H_q, tc.H_k, tc.T, tc.B, tc.B_q, tc.B_k, tc.G_d,
                      gq.data(), gk.data(), gv.data(), gg.data(), gbeta.data(), gs0.data(), 4),
                  "amp_gdn_bwd_cpu 4t ok");

        auto check_par = [&](const std::vector<float> & a, const std::vector<float> & b) {
            double max_d = 0.0;
            for (size_t i = 0; i < a.size(); ++i) max_d = std::max(max_d, (double) std::fabs(a[i] - b[i]));
            AMP_CHECK(max_d < 1e-5, "GDN 1-thread vs 4-thread parity");
        };
        check_par(gq1, gq); check_par(gk1, gk); check_par(gv1, gv);
        check_par(gg1, gg); check_par(gbeta1, gbeta); check_par(gs01, gs0);

        auto check_fd = [&](std::vector<float> & vec, const std::vector<float> & ana, const char * tag) {
            const float h = 1e-3f;
            double e2 = 0.0, r2 = 0.0;
            for (size_t i = 0; i < vec.size(); ++i) {
                const float orig = vec[i];
                vec[i] = orig + h;
                const double lp = gdn_loss(q, k, v, g, beta, s0);
                vec[i] = orig - h;
                const double lm = gdn_loss(q, k, v, g, beta, s0);
                vec[i] = orig;
                const double gn = (lp - lm) / (2.0 * (double) h);
                const double d  = (double) ana[i] - gn;
                e2 += d * d;
                r2 += gn * gn;
            }
            const double rel = std::sqrt(e2 / std::max(r2, 1e-18));
            if (!(rel < 5e-4)) {
                fprintf(stderr, "GDN FD mismatch on %s/%s: rel=%.6e\n", tc.label, tag, rel);
            }
            AMP_CHECK(rel < 5e-4, "GDN analytical grad matches central FD");
        };

        check_fd(q,    gq,    "q");
        check_fd(k,    gk,    "k");
        check_fd(v,    gv,    "v");
        check_fd(g,    gg,    "g");
        check_fd(beta, gbeta, "beta");
        check_fd(s0,   gs0,   "state_init");
    }

    printf("  [PASS] test_gdn_and_ssm_conv_backward_fd (SSM_CONV + scalar-gate GQA GDN + vector-gate KDA GDN all <5e-4 FD)\n");
}

static void test_moe_rare_expert_damping() {
    const int64_t K = 2048;
    // Kill switch returns base_init_d verbatim
    AMP_CHECK(amp::amp_moe_expert_init_damp(0.025, 0, K, false) == 0.025, "moe rare damp kill switch=0 keeps 0.025");
    AMP_CHECK(amp::amp_moe_expert_init_damp(0.05, 10, K, false) == 0.05,  "moe rare damp kill switch=0 keeps 0.05");

    // Well-sampled experts (>= K) stay untouched
    AMP_CHECK(amp::amp_moe_expert_init_damp(0.025, (uint64_t) K, K, true) == 0.025, "well-sampled expert cnt==K unchanged");
    AMP_CHECK(amp::amp_moe_expert_init_damp(0.05,  (uint64_t) (4 * K), K, true) == 0.05, "well-sampled expert cnt==4K unchanged");

    // Rare experts ramp monotonically up to 0.10 at cnt==0
    const double d0   = amp::amp_moe_expert_init_damp(0.025, 0,   K, true);
    const double d25  = amp::amp_moe_expert_init_damp(0.025, 512, K, true);
    const double d50  = amp::amp_moe_expert_init_damp(0.025, 1024, K, true);
    const double d100 = amp::amp_moe_expert_init_damp(0.025, 2048, K, true);
    AMP_CHECK(std::fabs(d0 - 0.10) < 1e-12, "zero-count expert starts at 0.10");
    AMP_CHECK(d0 > d25 && d25 > d50 && d50 > d100, "rare-expert damping strictly monotonic in expert count");
    AMP_CHECK(std::fabs(d50 - 0.0625) < 1e-12, "half-K expert midpoint exact");
    AMP_CHECK(amp::amp_moe_expert_init_damp(0.15, 0, K, true) == 0.15, "higher base_init_d never lowered");

    printf("  [PASS] test_moe_rare_expert_damping (d0=%.4f > d25=%.4f > d50=%.4f > d100=%.4f)\n", d0, d25, d50, d100);
}

static void test_agentic_task_retention_upgrades() {
    // 1. Decision & structural token classifier
    AMP_CHECK(amp::amp_classify_structural_token_piece("<think>"), "classifier marks <think> structural");
    AMP_CHECK(amp::amp_classify_structural_token_piece("</think>"), "classifier marks </think> structural");
    AMP_CHECK(amp::amp_classify_structural_token_piece("<tool_call>"), "classifier marks <tool_call> structural");
    AMP_CHECK(amp::amp_classify_structural_token_piece("<|start_header_id|>"), "classifier marks <|start_header_id|> structural");
    AMP_CHECK(amp::amp_classify_structural_token_piece("<|eot_id|>"), "classifier marks <|eot_id|> structural");
    AMP_CHECK(amp::amp_classify_structural_token_piece("<start_of_turn>"), "classifier marks <start_of_turn> structural");
    AMP_CHECK(amp::amp_classify_structural_token_piece("<|channel|>"), "classifier marks <|channel|> structural");
    AMP_CHECK(amp::amp_classify_structural_token_piece("{\"name\":"), "classifier marks JSON syntax structural");
    AMP_CHECK(amp::amp_classify_structural_token_piece("def"), "classifier marks code keyword 'def' structural");
    AMP_CHECK(amp::amp_classify_structural_token_piece("return"), "classifier marks code keyword 'return' structural");
    AMP_CHECK(amp::amp_classify_structural_token_piece(" =>"), "classifier marks arrow syntax structural");
    AMP_CHECK(!amp::amp_classify_structural_token_piece("hello"), "classifier leaves prose word 'hello' unweighted");
    AMP_CHECK(!amp::amp_classify_structural_token_piece("default"), "classifier does not false-positive on 'default'");
    AMP_CHECK(!amp::amp_classify_structural_token_piece(" world"), "classifier leaves prose word ' world' unweighted");
    AMP_CHECK(!amp::amp_classify_structural_token_piece("   "), "classifier leaves plain whitespace unweighted");
    AMP_CHECK(!amp::amp_classify_structural_token_piece(""), "classifier leaves empty piece unweighted");

    // 1b. amp_compute_token_weights clamping & exact per-token weights
    {
        const std::vector<std::string> pcs = { "hello", " def", "{", "default", "<think>" };
        const auto w4 = amp::amp_compute_token_weights(pcs, 4.0);
        AMP_CHECK(w4.size() == 5u && std::fabs(w4[0] - 1.0f) < 1e-6f && std::fabs(w4[1] - 4.0f) < 1e-6f &&
                  std::fabs(w4[2] - 4.0f) < 1e-6f && std::fabs(w4[3] - 1.0f) < 1e-6f && std::fabs(w4[4] - 4.0f) < 1e-6f,
                  "amp_compute_token_weights boosts exact structural tokens");
        const auto w_hi = amp::amp_compute_token_weights(pcs, 99.0);
        AMP_CHECK(std::fabs(w_hi[2] - 16.0f) < 1e-6f, "amp_compute_token_weights clamps upper bound to 16.0");
        const auto w_lo = amp::amp_compute_token_weights(pcs, 0.25);
        AMP_CHECK(std::fabs(w_lo[2] - 1.0f) < 1e-6f, "amp_compute_token_weights clamps lower bound to 1.0");
    }

    // 2. Compounding-drift protection in MCKP allocator (Qwen 4 + hybrid GDN synthetic layout)
    {
        std::vector<amp::AmpAllocTensorInfo> tlist;
        auto add_t = [&](const std::string & name, int64_t K, int64_t M, int64_t E,
                         ggml_type stype, bool obs, bool force_zero_role = false) {
            amp::AmpAllocTensorInfo ti;
            ti.name       = name;
            ti.ne[0]      = K; ti.ne[1] = M; ti.ne[2] = E; ti.ne[3] = 1;
            ti.src_type   = stype;
            ti.layer_idx  = amp::amp_parse_layer_idx(name);
            ti.role_flags = force_zero_role ? 0u : amp::amp_classify_tensor_role(name, K, M, E);
            ti.is_moe_3d  = (E > 1 && name.find("_exps") != std::string::npos);
            ti.observed   = obs;
            ti.is_linear  = true;
            tlist.push_back(std::move(ti));
        };

        add_t("token_embd.weight", 2048, 32768, 1, GGML_TYPE_BF16, true);
        add_t("output.weight",     2048, 32768, 1, GGML_TYPE_BF16, true);
        for (int L = 0; L < 12; ++L) {
            const std::string p = "blk." + std::to_string(L) + ".";
            add_t(p + "ffn_gate_inp.weight",    2048, 64,   1,  GGML_TYPE_F32,  true);
            // H3 regression: large indexer (>= 2M elems) with legacy role_flags == 0 on layer 5
            add_t(p + "indexer.k_proj.weight",  2048, 2048, 1,  GGML_TYPE_BF16, true, (L == 5));
            add_t(p + "indexer.q_proj.weight",  2048, 512,  1,  GGML_TYPE_BF16, true);
            // M4 regression: already-Q8_0 source hc_in & shexp on layer 6
            add_t(p + "hc_in.weight",           2048, 2048, 1,  (L == 6) ? GGML_TYPE_Q8_0 : GGML_TYPE_BF16, true);
            add_t(p + "ffn_down_shexp.weight",  2048, 2048, 1,  (L == 6) ? GGML_TYPE_Q8_0 : GGML_TYPE_BF16, true);
            if (L % 4 != 3) {
                // Recurrent/GDN layer (H4: includes attn_qkv + attn_gate + ssm_out)
                add_t(p + "attn_qkv.weight",    2048, 2048, 1,  GGML_TYPE_BF16, true);
                add_t(p + "attn_gate.weight",   2048, 2048, 1,  GGML_TYPE_BF16, true);
                add_t(p + "ssm_out.weight",     2048, 2048, 1,  GGML_TYPE_BF16, true);
            } else {
                // Full-attention layer (no ssm_*)
                add_t(p + "attn_q.weight",      2048, 2048, 1,  GGML_TYPE_BF16, true);
                add_t(p + "attn_output.weight", 2048, 2048, 1,  GGML_TYPE_BF16, true);
            }
            add_t(p + "ffn_gate_up_exps.weight",2048, 2048, 32, GGML_TYPE_BF16, true);
            add_t(p + "ffn_down_exps.weight",   1024, 2048, 32, GGML_TYPE_BF16, true);
        }
        // Unobserved MTP layer (blk.12)
        add_t("blk.12.indexer.k_proj.weight",   2048, 512,  1,  GGML_TYPE_BF16, false);
        add_t("blk.12.ffn_down_shexp.weight",   2048, 2048, 1,  GGML_TYPE_BF16, false);
        add_t("blk.12.ffn_down_exps.weight",    1024, 2048, 32, GGML_TYPE_BF16, false);

        amp::AmpAllocOptions aopts;
        aopts.target_bpw       = 4.5;
        aopts.n_layers_total   = 13;
        aopts.n_layers_trunk   = 12;
        aopts.always_on_ai8h   = true;
        aopts.quant_unobserved = true;
        aopts.protect_agentic  = true;

        const auto res = amp::amp_allocate_mixed_precision(tlist, nullptr, nullptr, aopts);
        AMP_CHECK(res.ok, "agentic-protected allocation succeeded");
        AMP_CHECK(res.target_types.at("blk.0.ffn_gate_inp.weight") == GGML_TYPE_F32,
                  "agentic-protect keeps MoE router in F32");
        AMP_CHECK(res.target_types.at("blk.5.indexer.k_proj.weight") == GGML_TYPE_BF16,
                  "H3: agentic-protect keeps large legacy-role indexer.k_proj in BF16");
        AMP_CHECK(res.target_types.at("blk.5.indexer.q_proj.weight") == GGML_TYPE_BF16,
                  "agentic-protect keeps Qwen4 indexer.q_proj in BF16");
        AMP_CHECK(res.target_types.at("blk.5.hc_in.weight") == GGML_TYPE_Q8_0,
                  "agentic-protect keeps large hc_* in Q8_0 fast path under --always-on-ai8h");
        AMP_CHECK(res.target_types.at("blk.5.ffn_down_shexp.weight") == GGML_TYPE_Q8_0,
                  "agentic-protect keeps large _shexp in Q8_0 fast path under --always-on-ai8h");
        AMP_CHECK(res.target_types.at("blk.6.hc_in.weight") == GGML_TYPE_Q8_0,
                  "M4: already-Q8_0 hc_in preserved as Q8_0 (not requantized to AI8H)");
        AMP_CHECK(res.target_types.at("blk.6.ffn_down_shexp.weight") == GGML_TYPE_Q8_0,
                  "M4: already-Q8_0 _shexp preserved as Q8_0 (not requantized to AI8H)");
        auto is_hi_prec = [](ggml_type t) {
            return t == GGML_TYPE_AI65NL || t == GGML_TYPE_AI8H || t == GGML_TYPE_Q8_0 ||
                   t == GGML_TYPE_BF16 || t == GGML_TYPE_F16 || t == GGML_TYPE_F32;
        };
        AMP_CHECK(is_hi_prec(res.target_types.at("blk.5.ssm_out.weight")),
                  "agentic-protect keeps mid-layer ssm_out >= 6.5 bpw");
        AMP_CHECK(is_hi_prec(res.target_types.at("blk.5.attn_qkv.weight")),
                  "H4: agentic-protect keeps recurrent-layer attn_qkv >= 6.5 bpw");
        AMP_CHECK(is_hi_prec(res.target_types.at("blk.5.attn_gate.weight")),
                  "H4: agentic-protect keeps recurrent-layer attn_gate >= 6.5 bpw");
        AMP_CHECK(res.target_types.at("blk.12.indexer.k_proj.weight") == GGML_TYPE_BF16,
                  "agentic-protect keeps unobserved MTP indexer in BF16");
        AMP_CHECK(res.target_types.at("blk.12.ffn_down_shexp.weight") == GGML_TYPE_Q8_0,
                  "agentic-protect keeps unobserved MTP _shexp in Q8_0 fast path");
        AMP_CHECK(res.target_types.at("blk.12.ffn_down_exps.weight") == GGML_TYPE_AI65NL,
                  "unobserved MTP experts still quantize to AI65NL");

        // Also test SSM_GDN floor WITHOUT --always-on-ai8h (pure --agentic-protect at 4.5 bpw)
        amp::AmpAllocOptions aopts_plain = aopts;
        aopts_plain.always_on_ai8h = false;
        const auto res_plain = amp::amp_allocate_mixed_precision(tlist, nullptr, nullptr, aopts_plain);
        AMP_CHECK(res_plain.ok, "agentic-protect without --always-on-ai8h succeeded");
        AMP_CHECK(is_hi_prec(res_plain.target_types.at("blk.5.ssm_out.weight")),
                  "agentic-protect enforces ssm_out >= 6.5 bpw even without --always-on-ai8h");
        AMP_CHECK(is_hi_prec(res_plain.target_types.at("blk.5.attn_qkv.weight")),
                  "H4: agentic-protect enforces recurrent attn_qkv >= 6.5 bpw without --always-on-ai8h");
        AMP_CHECK(is_hi_prec(res_plain.target_types.at("blk.5.attn_gate.weight")),
                  "H4: agentic-protect enforces recurrent attn_gate >= 6.5 bpw without --always-on-ai8h");
        AMP_CHECK(res_plain.target_types.at("blk.5.ffn_gate_inp.weight") == GGML_TYPE_F32,
                  "agentic-protect keeps router in F32 without --always-on-ai8h");
        AMP_CHECK(res_plain.target_types.at("blk.5.indexer.k_proj.weight") == GGML_TYPE_BF16,
                  "H3: agentic-protect keeps legacy-role indexer in BF16 without --always-on-ai8h");
    }

    // 3. Fast encoder gate metrics: top-k expert-routing agreement & output-length inflation ratio
    {
        std::vector<amp::AmpRoutingSample> ref_r(2), q_r(2);
        // Layer 0: top_k = 4, 2 tokens. Tok 0 exact match (different order), Tok 1 2/4 overlap -> 6/8 = 0.75
        ref_r[0] = amp::AmpRoutingSample{ "blk.0", 4, { 1, 3, 5, 7,   2, 4, 6, 8 } };
        q_r[0]   = amp::AmpRoutingSample{ "blk.0", 4, { 7, 5, 3, 1,   2, 4, 9, 10 } };
        // Layer 1: top_k = 4, 2 tokens. Tok 0 4/4, Tok 1 4/4 -> 8/8 = 1.00
        ref_r[1] = amp::AmpRoutingSample{ "blk.1", 4, { 0, 1, 2, 3,   4, 5, 6, 7 } };
        q_r[1]   = amp::AmpRoutingSample{ "blk.1", 4, { 3, 2, 1, 0,   7, 6, 5, 4 } };
        // Overall: 14 / 16 = 0.875
        uint64_t toks_cmp = 0;
        uint32_t layers_cmp = 0;
        const double agree = amp::amp_compute_routing_agreement(ref_r, q_r, &toks_cmp, &layers_cmp);
        AMP_CHECK(layers_cmp == 2u && toks_cmp == 4u, "routing agreement compared 2 layers x 2 tokens (4 token-layer slots)");
        AMP_CHECK(std::fabs(agree - 0.875) < 1e-9, "routing agreement exact order-invariant set overlap (0.875)");

        // L1 regression: duplicate IDs use true set intersection ([1,1] vs [1,2] -> 1/2 = 0.5, not 1.0)
        std::vector<amp::AmpRoutingSample> dup_r = { amp::AmpRoutingSample{ "blk.0", 2, { 1, 1 } } };
        std::vector<amp::AmpRoutingSample> dup_q = { amp::AmpRoutingSample{ "blk.0", 2, { 1, 2 } } };
        AMP_CHECK(std::fabs(amp::amp_compute_routing_agreement(dup_r, dup_q) - 0.5) < 1e-9,
                  "L1: routing agreement deduplicates repeated expert IDs (0.5)");

        // Mismatched top_k, unequal lengths, or empty -> -1.0
        std::vector<amp::AmpRoutingSample> bad_r(1);
        bad_r[0] = amp::AmpRoutingSample{ "blk.0", 2, { 1, 2 } };
        AMP_CHECK(amp::amp_compute_routing_agreement(ref_r, bad_r) < 0.0, "routing agreement returns -1 on top_k mismatch");
        std::vector<amp::AmpRoutingSample> short_q = { amp::AmpRoutingSample{ "blk.0", 4, { 1, 3, 5, 7 } } };
        AMP_CHECK(amp::amp_compute_routing_agreement(ref_r, short_q) < 0.0, "routing agreement returns -1 on unequal length");
        AMP_CHECK(amp::amp_compute_routing_agreement({}, {}) < 0.0, "routing agreement returns -1 on empty input");

        // Length-inflation ratio (student / ref)
        AMP_CHECK(std::fabs(amp::amp_compute_length_inflation_ratio(115u, 100u) - 1.15) < 1e-9,
                  "length inflation ratio 115/100 == 1.15");
        AMP_CHECK(amp::amp_compute_length_inflation_ratio(50u, 0u) < 0.0,
                  "length inflation ratio returns -1 when ref==0");
    }

    printf("  [PASS] test_agentic_task_retention_upgrades (token weighting + compounding-drift protection + routing/length gates)\n");
}

static void test_protect_early_moe_decoupling() {
    std::vector<amp::AmpAllocTensorInfo> tm;
    std::vector<amp::AmpProbeRecord> pm;
    auto add_m = [&](const std::string & nm, int64_t K, int64_t M, int64_t E, ggml_type st, double dkld) {
        amp::AmpAllocTensorInfo ti;
        ti.name = nm;
        ti.ne[0] = K; ti.ne[1] = M; ti.ne[2] = E; ti.ne[3] = 1;
        ti.src_type = st;
        ti.layer_idx = amp::amp_parse_layer_idx(nm);
        ti.role_flags = amp::amp_classify_tensor_role(nm, K, M, E);
        ti.is_moe_3d = (E > 1 && nm.find("_exps") != std::string::npos);
        ti.is_linear = true;
        ti.observed = true;
        tm.push_back(std::move(ti));
        if (dkld > 0.0) {
            amp::AmpProbeRecord pr;
            pr.tensor_name = nm;
            pr.delta_kld = dkld;
            pr.probe_rel_mse = 0.015;
            pr.layer_idx = amp::amp_parse_layer_idx(nm);
            pr.is_measured = 1u;
            pm.push_back(std::move(pr));
        }
    };

    add_m("token_embd.weight", 2048, 32768, 1, GGML_TYPE_BF16, 0.0);
    add_m("output.weight",     2048, 32768, 1, GGML_TYPE_BF16, 0.02);
    for (int L = 0; L < 36; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        add_m(p + "ffn_gate_inp.weight", 2048, 32, 1, GGML_TYPE_F32, 0.0);
        add_m(p + "attn_q.weight",       2048, 2048, 1, GGML_TYPE_BF16, 0.004);
        add_m(p + "ssm_out.weight",      2048, 2048, 1, GGML_TYPE_BF16, 0.005);
        add_m(p + "ffn_down_shexp.weight", 2048, 2048, 1, GGML_TYPE_BF16, 0.004);
        const bool is_deep = (L >= 20 && L <= 34);
        const bool is_early = (L < 8);
        const double k_gu = is_deep ? 0.0050 : (is_early ? 0.0005 : 0.0015);
        const double k_dn = is_deep ? 0.0110 : (is_early ? 0.0010 : 0.0035);
        add_m(p + "ffn_gate_exps.weight", 2048, 1024, 32, GGML_TYPE_BF16, k_gu);
        add_m(p + "ffn_up_exps.weight",   2048, 1024, 32, GGML_TYPE_BF16, k_gu);
        add_m(p + "ffn_down_exps.weight", 1024, 2048, 32, GGML_TYPE_BF16, k_dn);
    }

    amp::AmpAllocOptions o_dec;
    o_dec.target_bpw = 3.4;
    o_dec.n_layers_total = 36;
    o_dec.protect_early = true;
    o_dec.protect_early_moe = false;
    const auto r_dec = amp::amp_allocate_mixed_precision(tm, nullptr, &pm, o_dec);
    AMP_CHECK(r_dec.ok, "decoupled protect_early MoE allocation at 3.4 bpw succeeded");

    amp::AmpAllocOptions o_old = o_dec;
    o_old.protect_early_moe = true;
    const auto r_old = amp::amp_allocate_mixed_precision(tm, nullptr, &pm, o_old);
    AMP_CHECK(r_old.ok, "legacy --protect-early-moe allocation at 3.4 bpw succeeded");

    double dec_early_exp = 0.0, dec_deep_exp = 0.0, old_deep_exp = 0.0;
    for (int L = 0; L < 8; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        AMP_CHECK(amp::amp_format_eff_bpw(r_dec.target_types.at(p + "attn_q.weight")) >= 4.0,
                  "decoupled protect_early keeps blk.0..7 attention >= 4.0 bpw");
        AMP_CHECK(amp::amp_format_eff_bpw(r_dec.target_types.at(p + "ssm_out.weight")) >= 4.0,
                  "decoupled protect_early keeps blk.0..7 GDN/SSM >= 4.0 bpw");
        AMP_CHECK(amp::amp_format_eff_bpw(r_dec.target_types.at(p + "ffn_down_shexp.weight")) >= 4.0,
                  "decoupled protect_early keeps blk.0..7 shared experts >= 4.0 bpw");
        const double b_g = amp::amp_format_eff_bpw(r_dec.target_types.at(p + "ffn_gate_exps.weight"));
        const double b_d = amp::amp_format_eff_bpw(r_dec.target_types.at(p + "ffn_down_exps.weight"));
        AMP_CHECK(b_g >= 2.5 && b_g <= 3.15, "blk.0..7 routed gate/up experts decouple down to 2.5-3.1 bpw at 3.4 bpw");
        dec_early_exp += (b_g + b_d) * 0.5;
        AMP_CHECK(amp::amp_format_eff_bpw(r_old.target_types.at(p + "ffn_gate_exps.weight")) >= 4.0 &&
                  amp::amp_format_eff_bpw(r_old.target_types.at(p + "ffn_down_exps.weight")) >= 4.0,
                  "--protect-early-moe forces blk.0..7 routed MoE experts >= 4.0 bpw");
    }
    for (int L = 20; L <= 34; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        dec_deep_exp += amp::amp_format_eff_bpw(r_dec.target_types.at(p + "ffn_gate_exps.weight")) +
                        amp::amp_format_eff_bpw(r_dec.target_types.at(p + "ffn_down_exps.weight"));
        old_deep_exp += amp::amp_format_eff_bpw(r_old.target_types.at(p + "ffn_gate_exps.weight")) +
                        amp::amp_format_eff_bpw(r_old.target_types.at(p + "ffn_down_exps.weight"));
    }
    AMP_CHECK(dec_deep_exp > old_deep_exp + 1e-6,
              "decoupling blk.0..7 MoE experts shifts bit budget into deep reasoning layers L20..L34");
    AMP_CHECK((dec_deep_exp / 30.0) > (dec_early_exp / 8.0),
              "deep L20..L34 experts allocate higher average bpw than blk.0..7 experts");

    // Fallback (--no-probe) prior also shifts bits toward L20..L34 and ffn_down_exps
    const auto r_noprobe = amp::amp_allocate_mixed_precision(tm, nullptr, nullptr, o_dec);
    AMP_CHECK(r_noprobe.ok, "decoupled protect_early MoE fallback (--no-probe) succeeded");
    double np_early_g = 0.0, np_deep_d = 0.0;
    for (int L = 0; L < 8; ++L) {
        np_early_g += amp::amp_format_eff_bpw(r_noprobe.target_types.at("blk." + std::to_string(L) + ".ffn_gate_exps.weight"));
    }
    for (int L = 20; L <= 34; ++L) {
        np_deep_d += amp::amp_format_eff_bpw(r_noprobe.target_types.at("blk." + std::to_string(L) + ".ffn_down_exps.weight"));
    }
    AMP_CHECK((np_deep_d / 15.0) > (np_early_g / 8.0),
              "--no-probe prior allocates higher bpw to L20..L34 ffn_down_exps than blk.0..7 gate/up experts");

    // At 4.5 bpw (accounting for 5.03125 bpw AIT5V_U2_512 savings on deep layers), blk.0..7 routed MoE experts stay
    // decoupled (<4.0, >=3.0) while shifting more bits to L20..L34; --protect-early-moe restores blk.0..7 >= 4.0 floor,
    // and protect_final exempts final-2 routed MoE experts.
    amp::AmpAllocOptions o_hi = o_dec;
    o_hi.target_bpw = 4.5;
    const auto r_hi = amp::amp_allocate_mixed_precision(tm, nullptr, &pm, o_hi);
    amp::AmpAllocOptions o_hi_old = o_hi;
    o_hi_old.protect_early_moe = true;
    const auto r_hi_old = amp::amp_allocate_mixed_precision(tm, nullptr, &pm, o_hi_old);
    const double hi_early_b = amp::amp_format_eff_bpw(r_hi.target_types.at("blk.0.ffn_gate_exps.weight"));
    AMP_CHECK(r_hi.ok && r_hi_old.ok && hi_early_b >= 3.0 && hi_early_b < 4.0 &&
              amp::amp_format_eff_bpw(r_hi_old.target_types.at("blk.0.ffn_gate_exps.weight")) >= 4.0,
              "at 4.5 bpw, blk.0..7 routed MoE experts stay decoupled (<4.0, >=3.0) unless --protect-early-moe");
    double hi_deep = 0.0, hi_old_deep = 0.0;
    for (int L = 20; L <= 33; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        hi_deep     += amp::amp_format_eff_bpw(r_hi.target_types.at(p + "ffn_gate_exps.weight")) +
                       amp::amp_format_eff_bpw(r_hi.target_types.at(p + "ffn_down_exps.weight"));
        hi_old_deep += amp::amp_format_eff_bpw(r_hi_old.target_types.at(p + "ffn_gate_exps.weight")) +
                       amp::amp_format_eff_bpw(r_hi_old.target_types.at(p + "ffn_down_exps.weight"));
    }
    AMP_CHECK(hi_deep >= hi_old_deep - 1e-6, "4.6 bpw early MoE decoupling preserves/boosts L20..L33 budget");
    const double b35_exp = 0.5 * (amp::amp_format_eff_bpw(r_hi.target_types.at("blk.35.ffn_gate_exps.weight")) +
                                  amp::amp_format_eff_bpw(r_hi.target_types.at("blk.35.ffn_down_exps.weight")));
    const double b25_exp = 0.5 * (amp::amp_format_eff_bpw(r_hi.target_types.at("blk.25.ffn_gate_exps.weight")) +
                                  amp::amp_format_eff_bpw(r_hi.target_types.at("blk.25.ffn_down_exps.weight")));
    AMP_CHECK(b35_exp < b25_exp &&
              amp::amp_format_eff_bpw(r_hi.target_types.at("blk.35.attn_q.weight")) >= 4.0,
              "protect_final protects final-2 non-MoE layers while exempting low-sensitivity final-2 routed MoE experts");

    printf("  [PASS] test_protect_early_moe_decoupling (all-tier early MoE decouple + final-2 MoE exemption + --protect-early-moe)\n");
}

static bool write_test_ampyaqa_file(
        const fs::path & path,
        const std::array<uint8_t, 32> & model_sha,
        uint64_t model_size,
        const std::vector<amp::AmpYaqaFactor> & factors,
        uint32_t version = 2u) {
    struct Hdr {
        char     magic[8];
        uint32_t version;
        uint32_t endian_magic;
        uint64_t model_file_size;
        uint8_t  model_sha256[32];
        uint64_t toc_off;
        uint64_t toc_size;
        uint64_t toc_count;
        uint8_t  toc_sha256[32];
    } hdr{};
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    uint64_t cursor = sizeof(hdr);

    struct Entry {
        std::string name;
        int64_t M = 0, K = 0, E = 1;
        uint8_t a_is_diag = 0;
        double raw_trace = 0.0;
        uint64_t off = 0, size = 0;
        std::array<uint8_t, 32> sha{};
    };
    std::vector<Entry> toc;
    for (const auto & f : factors) {
        std::vector<float> payload = f.A_triu_f32;
        if (version >= 3u && f.a_is_moe_diag) {
            for (int64_t ex = 0; ex < f.E; ++ex) {
                payload.push_back((size_t) ex < f.expert_trace_f32.size() ? f.expert_trace_f32[(size_t) ex] : 1.0f);
            }
            for (int64_t ex = 0; ex < f.E; ++ex) {
                payload.push_back((size_t) ex < f.expert_freq_f32.size() ? f.expert_freq_f32[(size_t) ex] : (1.0f / (float) f.E));
            }
        }
        if (!f.B_triu_f32.empty()) {
            payload.insert(payload.end(), f.B_triu_f32.begin(), f.B_triu_f32.end());
        }
        amp::Sha256 sha;
        sha.update(payload.data(), payload.size() * sizeof(float));
        Entry e;
        e.name      = f.tensor_name;
        e.M         = f.M;
        e.K         = f.K;
        e.E         = f.E;
        e.a_is_diag = f.a_is_moe_diag ? 2u : (f.a_is_diag ? 1u : 0u);
        e.raw_trace = f.raw_trace;
        e.off       = cursor;
        e.size      = (uint64_t) payload.size() * sizeof(float);
        e.sha       = sha.finish();

        ofs.write(reinterpret_cast<const char *>(payload.data()), (std::streamsize) e.size);
        cursor += e.size;
        toc.push_back(std::move(e));
    }

    std::vector<char> toc_bytes;
    auto push_b = [&](const void * src, size_t n) {
        const size_t o = toc_bytes.size();
        toc_bytes.resize(o + n);
        std::memcpy(toc_bytes.data() + o, src, n);
    };
    for (const auto & e : toc) {
        const uint32_t slen = (uint32_t) e.name.size();
        push_b(&slen, 4);
        if (slen > 0) push_b(e.name.data(), slen);
        push_b(&e.M, 8);
        push_b(&e.K, 8);
        push_b(&e.E, 8);
        push_b(&e.a_is_diag, 1);
        if (version >= 3u) push_b(&e.raw_trace, 8);
        push_b(&e.off, 8);
        push_b(&e.size, 8);
        push_b(e.sha.data(), 32);
    }
    const uint64_t toc_off = cursor;
    ofs.write(toc_bytes.data(), (std::streamsize) toc_bytes.size());

    std::memcpy(hdr.magic, "AMPYAQ01", 8);
    hdr.version         = version;
    hdr.endian_magic    = amp::AMPCAL_ENDIAN_LE;
    hdr.model_file_size = model_size;
    std::memcpy(hdr.model_sha256, model_sha.data(), 32);
    hdr.toc_off   = toc_off;
    hdr.toc_size  = (uint64_t) toc_bytes.size();
    hdr.toc_count = (uint64_t) toc.size();
    amp::Sha256 tsha;
    tsha.update(toc_bytes.data(), toc_bytes.size());
    const auto tdig = tsha.finish();
    std::memcpy(hdr.toc_sha256, tdig.data(), 32);

    ofs.seekp(0, std::ios::beg);
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    ofs.flush();
    return ofs.good();
}

static void test_yaqa_v2_moe_diag_and_kld_diag_cli(const std::string & self_exe) {
    // 1. Multi-draw Fisher independent-draw outer-product estimator: zero 1/D trace bias, ~0.5x Fisher variance,
    // and exact 0 variance on 50/50 decision tokens (full softmax + sparse sampler)
    {
        const int32_t V = 32;
        std::vector<float> logits((size_t) V);
        for (int32_t v = 0; v < V; ++v) logits[(size_t) v] = -0.18f * (float) v;

        double max_l = logits[0], se = 0.0;
        std::vector<double> p_exact((size_t) V);
        for (int32_t v = 0; v < V; ++v) se += std::exp((double) logits[(size_t) v] - max_l);
        double tr_exact = 1.0;
        for (int32_t v = 0; v < V; ++v) {
            p_exact[(size_t) v] = std::exp((double) logits[(size_t) v] - max_l) / se;
            tr_exact -= p_exact[(size_t) v] * p_exact[(size_t) v];
        }

        std::vector<double> proj_v((size_t) V);
        for (int32_t v = 0; v < V; ++v) proj_v[(size_t) v] = (v % 2 == 0) ? 1.0 : -0.7;

        const int N_MC = 20000;
        std::vector<double> mean1((size_t) V, 0.0), mean2a((size_t) V, 0.0), mean2b((size_t) V, 0.0);
        double tr1_sum = 0.0, tr2_sum = 0.0;
        double f1_v_sum = 0.0, f1_v2_sum = 0.0;
        double f2_v_sum = 0.0, f2_v2_sum = 0.0;
        std::vector<float> gz1((size_t) V), gz2((size_t) (2 * V));
        for (int s = 0; s < N_MC; ++s) {
            const uint64_t seed = 0x55550000ULL + (uint64_t) s * 1315423911ULL;
            const double nll1 = amp::amp_yaqa_sample_fisher_grad_full(logits.data(), V, 1, seed, gz1.data());
            const double nll2 = amp::amp_yaqa_sample_fisher_grad_full(logits.data(), V, 2, seed, gz2.data());
            AMP_CHECK(nll1 >= 0.0 && nll2 >= 0.0, "full fisher draws return finite non-negative NLL");
            double s1 = 0.0, s2a = 0.0, s2b = 0.0;
            double z1 = 0.0, z2a = 0.0, z2b = 0.0;
            double q1 = 0.0, q2a = 0.0, q2b = 0.0;
            for (int32_t v = 0; v < V; ++v) {
                const double g1 = (double) gz1[(size_t) v];
                const double ga = (double) gz2[(size_t) v];
                const double gb = (double) gz2[(size_t) (V + v)];
                mean1[(size_t) v]  += g1;
                mean2a[(size_t) v] += ga;
                mean2b[(size_t) v] += gb;
                s1  += g1; s2a += ga; s2b += gb;
                q1  += g1 * g1; q2a += ga * ga; q2b += gb * gb;
                z1  += proj_v[(size_t) v] * g1;
                z2a += proj_v[(size_t) v] * ga;
                z2b += proj_v[(size_t) v] * gb;
            }
            AMP_CHECK(std::fabs(s1) < 1e-4 && std::fabs(s2a) < 1e-4 && std::fabs(s2b) < 1e-4,
                      "every independent full fisher draw row sums to 0");
            const double f1_quad = z1 * z1;
            const double f2_quad = 0.5 * (z2a * z2a + z2b * z2b);
            tr1_sum += q1;
            tr2_sum += 0.5 * (q2a + q2b);
            f1_v_sum  += f1_quad;
            f1_v2_sum += f1_quad * f1_quad;
            f2_v_sum  += f2_quad;
            f2_v2_sum += f2_quad * f2_quad;
        }
        const double tr1_mean = tr1_sum / (double) N_MC;
        const double tr2_mean = tr2_sum / (double) N_MC;
        const double fvar1 = f1_v2_sum / (double) N_MC - (f1_v_sum / (double) N_MC) * (f1_v_sum / (double) N_MC);
        const double fvar2 = f2_v2_sum / (double) N_MC - (f2_v_sum / (double) N_MC) * (f2_v_sum / (double) N_MC);
        double max_abs_m2 = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            max_abs_m2 = std::max(max_abs_m2, std::fabs(mean2a[(size_t) v] / (double) N_MC));
            max_abs_m2 = std::max(max_abs_m2, std::fabs(mean2b[(size_t) v] / (double) N_MC));
        }
        const double ratio_full = fvar2 / std::max(fvar1, 1e-12);
        AMP_CHECK(max_abs_m2 < 0.015, "2-draw full fisher rows unbiased zero-mean");
        AMP_CHECK(std::fabs(tr1_mean - tr_exact) < 0.03 && std::fabs(tr2_mean - tr_exact) < 0.03 &&
                  std::fabs(tr2_mean - tr1_mean) < 0.02,
                  "2-draw outer-product Fisher preserves exact unbiased trace (zero 1/D shrinkage)");
        AMP_CHECK(ratio_full > 0.44 && ratio_full < 0.56,
                  "2-draw independent Fisher halves second-moment variance vs 1-draw");

        // Sparse sampler 2-draw independent rows: unbiased trace & ~0.5x second-moment variance
        double sf1_sum = 0.0, sf1_2_sum = 0.0, sf2_sum = 0.0, sf2_2_sum = 0.0, str1 = 0.0, str2 = 0.0;
        std::vector<double> smean2((size_t) V, 0.0);
        for (int s = 0; s < N_MC; ++s) {
            const uint64_t seed = 0x99990000ULL + (uint64_t) s * 2654435761ULL;
            const double nl1 = amp::amp_yaqa_sample_fisher_grad_sparse(
                logits.data(), V, amp::AMP_YAQA_TARGET_SAMPLER20, 12, 1.0, 0.95, 0.0, 1, seed, gz1.data());
            const double nl2 = amp::amp_yaqa_sample_fisher_grad_sparse(
                logits.data(), V, amp::AMP_YAQA_TARGET_SAMPLER20, 12, 1.0, 0.95, 0.0, 2, seed, gz2.data());
            AMP_CHECK(nl1 >= 0.0 && nl2 >= 0.0, "sparse fisher returns finite non-negative NLL");
            double z1 = 0.0, z2a = 0.0, z2b = 0.0, q1 = 0.0, q2a = 0.0, q2b = 0.0;
            for (int32_t v = 0; v < V; ++v) {
                const double g1 = (double) gz1[(size_t) v];
                const double ga = (double) gz2[(size_t) v];
                const double gb = (double) gz2[(size_t) (V + v)];
                smean2[(size_t) v] += ga;
                q1 += g1 * g1; q2a += ga * ga; q2b += gb * gb;
                z1  += proj_v[(size_t) v] * g1;
                z2a += proj_v[(size_t) v] * ga;
                z2b += proj_v[(size_t) v] * gb;
            }
            const double sq1 = z1 * z1, sq2 = 0.5 * (z2a * z2a + z2b * z2b);
            str1 += q1; str2 += 0.5 * (q2a + q2b);
            sf1_sum += sq1; sf1_2_sum += sq1 * sq1;
            sf2_sum += sq2; sf2_2_sum += sq2 * sq2;
        }
        const double svar1 = sf1_2_sum / (double) N_MC - (sf1_sum / (double) N_MC) * (sf1_sum / (double) N_MC);
        const double svar2 = sf2_2_sum / (double) N_MC - (sf2_sum / (double) N_MC) * (sf2_sum / (double) N_MC);
        double smax_m2 = 0.0;
        for (int32_t v = 0; v < V; ++v) smax_m2 = std::max(smax_m2, std::fabs(smean2[(size_t) v] / (double) N_MC));
        const double ratio_sp = svar2 / std::max(svar1, 1e-12);
        AMP_CHECK(smax_m2 < 0.015 && std::fabs((str2 - str1) / (double) N_MC) < 0.02 &&
                  ratio_sp > 0.44 && ratio_sp < 0.56,
                  "2-draw sparse fisher preserves trace & ~0.5x Fisher variance");

        // Decisive 50/50 decision token check (p = (0.5, 0.5)): independent Fisher F_{00} = 0.25 with ZERO variance!
        std::vector<float> fifty_logits = { 0.0f, 0.0f };
        std::vector<float> f50(4u);
        for (int s = 0; s < 128; ++s) {
            amp::amp_yaqa_sample_fisher_grad_full(fifty_logits.data(), 2, 2, 0x12340000ULL + (uint64_t) s, f50.data());
            const double est_f00 = 0.5 * ((double) f50[0] * (double) f50[0] + (double) f50[2] * (double) f50[2]);
            AMP_CHECK(std::fabs(est_f00 - 0.25) < 1e-6, "50/50 decision token yields exact F00=0.25 with 0 variance");
        }

        // Same token drawn twice when top logit dominates (must NOT subtract twice before reading py!)
        std::vector<float> peak_logits = { 25.0f, -10.0f, -10.0f, -10.0f };
        gz2.resize(8u);
        const double peak_nll = amp::amp_yaqa_sample_fisher_grad_full(peak_logits.data(), 4, 2, 12345ULL, gz2.data());
        AMP_CHECK(std::isfinite(peak_nll) && peak_nll >= 0.0 && peak_nll < 1e-5 &&
                  std::fabs(gz2[0]) < 1e-5f && std::fabs(gz2[4]) < 1e-5f,
                  "repeated same-token 2-draw yields exact NLL~0 & gz~0 in both draw rows");

        std::vector<float> bad_logits = { 1.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f };
        AMP_CHECK(amp::amp_yaqa_sample_fisher_grad_full(bad_logits.data(), 3, 2, 1ULL, gz2.data()) < 0.0,
                  "full fisher rejects non-finite logits");
        AMP_CHECK(amp::amp_yaqa_sample_fisher_grad_sparse(bad_logits.data(), 3, amp::AMP_YAQA_TARGET_EAR50, 50, 1.0, 1.0, 0.0, 2, 1ULL, gz2.data()) < 0.0,
                  "sparse fisher rejects non-finite logits");
    }

    // 2. amp_yaqa_finalize_moe_diag_rows: raw normalization + empirical-Bayes shrinkage + alignment + trace/freq preservation
    {
        const int64_t E = 4, M = 4;
        std::vector<double> A_acc = {
            1.0, 2.0, 3.0, 4.0,   // Expert 0 (hits=100) -> mean=2.5 -> [0.4, 0.8, 1.2, 1.6]
            99.0, 1.0, 1.0, 1.0,  // Expert 1 (hits=0)   -> UNHIT! garbage ignored
            3.0, 1.0, 1.0, 1.0,   // Expert 2 (hits=200) -> mean=1.5 -> [2.0, 0.6667, 0.6667, 0.6667]
            0.0, 0.0, 0.0, 0.0    // Expert 3 (hits=50)  -> ALL ZEROS -> fallback to prior!
        };
        std::vector<uint64_t> hits = { 100u, 0u, 200u, 50u };
        std::vector<float> out_em, ex_tr, ex_fr;

        // 2a) Unshrunk baseline check (prior_weight=0.0)
        amp::amp_yaqa_finalize_moe_diag_rows(E, M, A_acc, hits, out_em, /*align=*/true, /*tau=*/0.0, 1, &ex_tr, &ex_fr);
        AMP_CHECK(out_em.size() == (size_t) (E * M), "moe diag finalized size E*M");
        for (int64_t e = 0; e < E; ++e) {
            double mean_row = 0.0;
            for (int64_t r = 0; r < M; ++r) mean_row += (double) out_em[(size_t) e * (size_t) M + (size_t) r];
            mean_row /= (double) M;
            AMP_CHECK(std::fabs(mean_row - 1.0) < 1e-4, "every MoE diag row normalized to mean 1.0");
        }
        AMP_CHECK(std::fabs(out_em[0] - 0.4f) < 1e-5f && std::fabs(out_em[3] - 1.6f) < 1e-5f,
                  "hit expert 0 normalized exact when tau=0");
        AMP_CHECK(std::fabs(out_em[1 * M + 0] - out_em[3 * M + 0]) < 1e-5f &&
                  out_em[1 * M + 0] > 1.4f && out_em[1 * M + 0] < 1.55f,
                  "unhit and degenerate experts shrink cleanly to hit-weighted pooled profile");
        double sum_ex_fr = 0.0;
        for (float f : ex_fr) sum_ex_fr += (double) f;
        AMP_CHECK(ex_tr[0] > ex_tr[2] * 1.4f && std::fabs(ex_fr[2] - (200.0f / 350.0f)) < 1e-5f &&
                  sum_ex_fr <= 1.0001,
                  "expert_trace preserves hot-vs-cold Fisher trace ratio & routing frequency normalizes over total_routing_hits (sum<=1)");

        // 2b) Continuous empirical-Bayes shrinkage (tau=64, 2-draw -> n_eff = hits/2):
        // A 1-hit noisy expert (hits=2, n_eff=1) with an extreme [100,1,1,1] chi^2_1 spike MUST shrink cleanly!
        std::vector<double> A_spike = {
            200.0, 200.0, 200.0, 200.0, // Expert 0 (hits=2000, n_eff=1000) -> flat normalizer
            100.0, 0.01,  0.01,  0.01,  // Expert 1 (hits=2,    n_eff=1)    -> 1-hit spike [3.999, ...]
            100.0, 100.0, 100.0, 100.0, // Expert 2 (hits=2000)
            100.0, 100.0, 100.0, 100.0
        };
        std::vector<uint64_t> hits_sp = { 2000u, 2u, 2000u, 2000u };
        amp::amp_yaqa_finalize_moe_diag_rows(E, M, A_spike, hits_sp, out_em, /*align=*/false, /*tau=*/64.0, /*draws=*/2, &ex_tr, &ex_fr);
        AMP_CHECK(out_em[1 * M + 0] < 1.10f && out_em[1 * M + 1] > 0.90f,
                  "empirical-Bayes shrinkage (tau=64, draws=2) tames 1-hit chi^2 spike (< 1.10 instead of 4.0)");
        // Unaligned ffn_gate_exps: unhit expert 1 shrinks toward UNIFORM 1.0 (not pooled spiked profile!)
        std::vector<double> A_unal = {
            10.0, 0.1, 0.1, 0.1,
            0.0,  0.0, 0.0, 0.0,
            10.0, 0.1, 0.1, 0.1,
            10.0, 0.1, 0.1, 0.1
        };
        std::vector<uint64_t> hits_un = { 500u, 0u, 500u, 500u };
        amp::amp_yaqa_finalize_moe_diag_rows(E, M, A_unal, hits_un, out_em, /*align=*/false, /*tau=*/64.0, 1);
        AMP_CHECK(std::fabs(out_em[1 * M + 0] - 1.0f) < 1e-5f && std::fabs(out_em[1 * M + 3] - 1.0f) < 1e-5f,
                  "unaligned ffn_gate/up_exps shrinks unhit experts to uniform 1.0f (never cross-expert pool)");

        std::vector<uint64_t> no_hits = { 0u, 0u, 0u, 0u };
        amp::amp_yaqa_finalize_moe_diag_rows(E, M, A_acc, no_hits, out_em);
        bool all_one = !out_em.empty();
        for (float v : out_em) if (std::fabs(v - 1.0f) > 1e-6f) all_one = false;
        AMP_CHECK(all_one, "0-hit MoE experts fall back to uniform 1.0");
    }

    // 3. .ampyaqa v2 [E, M] MoE + 2D roundtrip, tamper check, & amp_compute_fold_plan integration
    {
        const fs::path tmp_dir = fs::temp_directory_path() / "test_amp_yaqa_v2";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir, ec);
        const fs::path tmp_gguf = tmp_dir / "tiny_moe.gguf";
        const fs::path tmp_yaqa = tmp_dir / "tiny_moe.ampyaqa";
        const fs::path bad_yaqa = tmp_dir / "bad_moe.ampyaqa";

        const int64_t K = 256, F = 256, E = 2;
        struct ggml_init_params mp = { 32u * 1024u * 1024u, nullptr, false };
        struct ggml_context * mctx = ggml_init(mp);
        std::mt19937 rng(909u);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        auto make_3d = [&](const char * name, int64_t ne0, int64_t ne1, int64_t ne2) {
            ggml_tensor * t = ggml_new_tensor_3d(mctx, GGML_TYPE_F32, ne0, ne1, ne2);
            ggml_set_name(t, name);
            float * p = reinterpret_cast<float *>(t->data);
            const int64_t n = ggml_nelements(t);
            for (int64_t i = 0; i < n; ++i) p[i] = (ne1 == 1) ? 1.0f : nd(rng);
            if (ne1 > 1) {
                for (int64_t r = 0; r < ne1 * ne2; ++r) p[r * ne0 + 19] *= 10.0f;
            }
            return t;
        };
        ggml_tensor * t_fn  = make_3d("blk.0.ffn_norm.weight", K, 1, 1);
        ggml_tensor * t_ge  = make_3d("blk.0.ffn_gate_exps.weight", K, F, E);
        ggml_tensor * t_ue  = make_3d("blk.0.ffn_up_exps.weight", K, F, E);
        ggml_tensor * t_de  = make_3d("blk.0.ffn_down_exps.weight", F, K, E);
        // Give row 0 of blk.0.ffn_down_exps expert 0 a clear col-7 signal BEFORE writing GGUF
        float * de_p = reinterpret_cast<float *>(t_de->data);
        for (int64_t c = 0; c < F; ++c) de_p[0 * F + c] *= 0.05f;
        de_p[0 * F + 7] = 1.2f;

        struct gguf_context * gf = gguf_init_empty();
        gguf_set_val_str(gf, "general.architecture", "llama");
        for (ggml_tensor * t : { t_fn, t_ge, t_ue, t_de }) gguf_add_tensor(gf, t);
        gguf_write_to_file(gf, tmp_gguf.string().c_str(), false);
        gguf_free(gf);

        std::array<uint8_t, 32> msha{};
        uint64_t msz = 0;
        AMP_CHECK(amp::fingerprint_gguf_header(tmp_gguf.string(), msha, msz), "fingerprint tiny_moe.gguf");

        amp::AmpYaqaFactor f_norm_cons;
        f_norm_cons.tensor_name   = "blk.0.ffn_gate_exps.weight";
        f_norm_cons.M             = F;
        f_norm_cons.K             = K;
        f_norm_cons.E             = E;
        f_norm_cons.a_is_diag     = true;
        f_norm_cons.a_is_moe_diag = true;
        f_norm_cons.A_triu_f32.assign((size_t) (E * F), 1.0f);

        amp::AmpYaqaFactor f_dn;
        f_dn.tensor_name   = "blk.0.ffn_down_exps.weight";
        f_dn.M             = K;
        f_dn.K             = F;
        f_dn.E             = E;
        f_dn.a_is_diag     = true;
        f_dn.a_is_moe_diag = true;
        f_dn.A_triu_f32.assign((size_t) (E * K), 0.1f);
        f_dn.A_triu_f32[0] = 500.0f; // Expert 0 row 0 strongly emphasized!

        amp::AmpYaqaFactor f_2d;
        f_2d.tensor_name   = "blk.0.dense_diag.weight";
        f_2d.M             = 16;
        f_2d.K             = 128;
        f_2d.E             = 1;
        f_2d.a_is_diag     = true;
        f_2d.a_is_moe_diag = false;
        f_2d.A_triu_f32.assign(16u, 1.5f);

        AMP_CHECK(write_test_ampyaqa_file(tmp_yaqa, msha, msz, { f_norm_cons, f_dn, f_2d }, 2u), "write .ampyaqa v2 ok");

        amp::AmpYaqaReader yr;
        std::string yerr;
        AMP_CHECK(yr.open(tmp_yaqa.string(), &yerr), "open .ampyaqa v2 ok");
        AMP_CHECK(yr.tensor_has_moe_diag_a("blk.0.ffn_down_exps.weight") &&
                  yr.tensor_has_diag_a("blk.0.ffn_down_exps.weight") &&
                  !yr.tensor_has_full_a("blk.0.ffn_down_exps.weight") &&
                  yr.tensor_n_experts("blk.0.ffn_down_exps.weight") == E,
                  "AmpYaqaReader reports MoE diag flags & E accurately");
        AMP_CHECK(yr.tensor_has_diag_a("blk.0.dense_diag.weight") &&
                  !yr.tensor_has_moe_diag_a("blk.0.dense_diag.weight") &&
                  yr.tensor_n_experts("blk.0.dense_diag.weight") == 1,
                  "AmpYaqaReader distinguishes 2D diag vs 3D MoE diag");

        amp::AmpYaqaFactor loaded_dn;
        AMP_CHECK(yr.load_factor("blk.0.ffn_down_exps.weight", loaded_dn, &yerr) &&
                  loaded_dn.E == E && loaded_dn.a_is_moe_diag &&
                  loaded_dn.A_triu_f32.size() == (size_t) (E * K) &&
                  std::fabs(loaded_dn.A_triu_f32[0] - 500.0f) < 1e-4f,
                  "load_factor roundtrips exact [E, M] MoE diag payload");

        // Tamper payload byte (after 112-byte YaqaFileHdr) -> open succeeds, load_factor must fail SHA-256 verification cleanly
        {
            std::ifstream src_if(tmp_yaqa, std::ios::binary);
            std::vector<char> raw((std::istreambuf_iterator<char>(src_if)), std::istreambuf_iterator<char>());
            AMP_CHECK(raw.size() > 116u, "synthetic .ampyaqa v2 larger than header");
            raw[112] ^= 0x55; // flip first payload byte
            std::ofstream dst_of(bad_yaqa, std::ios::binary | std::ios::trunc);
            dst_of.write(raw.data(), (std::streamsize) raw.size());
        }
        amp::AmpYaqaReader yr_bad;
        amp::AmpYaqaFactor bad_f;
        AMP_CHECK(yr_bad.open(bad_yaqa.string(), &yerr) && !yr_bad.load_factor("blk.0.ffn_gate_exps.weight", bad_f, &yerr),
                  "tampered .ampyaqa factor fails SHA-256 verification");
        {
            std::ifstream src_if(tmp_yaqa, std::ios::binary);
            std::vector<char> raw((std::istreambuf_iterator<char>(src_if)), std::istreambuf_iterator<char>());
            raw[96] ^= 0x55; // flip header TOC SHA-256 -> open fails cleanly
            std::ofstream dst_of(bad_yaqa, std::ios::binary | std::ios::trunc);
            dst_of.write(raw.data(), (std::streamsize) raw.size());
        }
        amp::AmpYaqaReader yr_bad_hdr;
        AMP_CHECK(!yr_bad_hdr.open(bad_yaqa.string(), &yerr),
                  "tampered .ampyaqa header TOC SHA-256 fails open");

        // Fold plan with vs without yr: verify invariance AND shift on col 7 of ffn_down_exps expert 0!
        struct ggml_context * ggml_in = nullptr;
        struct gguf_init_params gp = { true, &ggml_in };
        struct gguf_context * gf_in = gguf_init_from_file(tmp_gguf.string().c_str(), gp);
        AMP_CHECK(gf_in && ggml_in, "reload tiny_moe.gguf");

        amp::AmpTopology topo;
        topo.swiglu_triplets.push_back({ "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight", 0u, 1u });
        std::unordered_map<std::string, ggml_type> ttypes = {
            { "blk.0.ffn_gate_exps.weight", GGML_TYPE_AIT3_U },
            { "blk.0.ffn_up_exps.weight",   GGML_TYPE_AIT3_U },
            { "blk.0.ffn_down_exps.weight", GGML_TYPE_AIT3_U },
        };
        amp::AmpFoldOptions fopts;
        amp::AmpFoldPlan p_unw, p_yaq;
        std::string ferr;
        AMP_CHECK(amp::amp_compute_fold_plan(tmp_gguf.string(), gf_in, ggml_in, nullptr, topo, ttypes, fopts, p_unw, &ferr, nullptr),
                  "unweighted MoE fold plan ok");
        AMP_CHECK(amp::amp_compute_fold_plan(tmp_gguf.string(), gf_in, ggml_in, nullptr, topo, ttypes, fopts, p_yaq, &ferr, &yr),
                  "YAQA MoE diag-weighted fold plan ok");
        const float col7_unw = p_unw.col_div_by_tensor.at("blk.0.ffn_down_exps.weight")[7];
        const float col7_yaq = p_yaq.col_div_by_tensor.at("blk.0.ffn_down_exps.weight")[7];
        //Wait: also check row 0 spike shifts col 7 divisor higher relative to unweighted because row 0 dominates dn_col_sq[7]!
        const float col7_norm_unw = col7_unw / std::max(p_unw.col_div_by_tensor.at("blk.0.ffn_down_exps.weight")[0], 1e-6f);
        const float col7_norm_yaq = col7_yaq / std::max(p_yaq.col_div_by_tensor.at("blk.0.ffn_down_exps.weight")[0], 1e-6f);
        AMP_CHECK(col7_norm_yaq > col7_norm_unw * 1.15f,
                  "MoE diag(H_out) fold shifts SwiGLU scaling toward high-Fisher row weights");

        // Verify SwiGLU algebraic invariance under YAQA MoE fold
        std::vector<float> W_up0(reinterpret_cast<float *>(t_ue->data), reinterpret_cast<float *>(t_ue->data) + F * K);
        std::vector<float> W_dn0(reinterpret_cast<float *>(t_de->data), reinterpret_cast<float *>(t_de->data) + K * F);
        amp::amp_apply_fold_to_slice(p_yaq, "blk.0.ffn_up_exps.weight",   0, F, K, W_up0.data(), nullptr, nullptr);
        amp::amp_apply_fold_to_slice(p_yaq, "blk.0.ffn_down_exps.weight", 0, K, F, W_dn0.data(), nullptr, nullptr);
        std::vector<double> h0((size_t) F, 0.0), hf((size_t) F, 0.0), x((size_t) K, 0.25);
        for (int64_t r = 0; r < F; ++r) {
            for (int64_t c = 0; c < K; ++c) {
                h0[(size_t) r] += (double) reinterpret_cast<const float *>(t_ue->data)[r * K + c] * x[(size_t) c];
                hf[(size_t) r] += (double) W_up0[(size_t) r * (size_t) K + (size_t) c] * x[(size_t) c];
            }
        }
        double inv_num = 0.0, inv_den = 0.0;
        for (int64_t r = 0; r < K; ++r) {
            double yo = 0.0, yf = 0.0;
            for (int64_t c = 0; c < F; ++c) {
                yo += (double) reinterpret_cast<const float *>(t_de->data)[r * F + c] * h0[(size_t) c];
                yf += (double) W_dn0[(size_t) r * (size_t) F + (size_t) c] * hf[(size_t) c];
            }
            inv_num += (yo - yf) * (yo - yf);
            inv_den += yo * yo;
        }
        AMP_CHECK(std::sqrt(inv_num / std::max(inv_den, 1e-30)) < 1e-5,
                  "MoE YAQA SwiGLU fold preserves exact algebraic invariance");

        gguf_free(gf_in);
        ggml_free(ggml_in);
        ggml_free(mctx);
        fs::remove_all(tmp_dir, ec);
    }

    // 3b. .ampyaqa v3 roundtrip (raw_trace + expert_trace + expert_freq), MCKP YAQA trace routing,
    // direct row_w-weighted AITk encoding, amp_compute_balanced_pis bisection, and fold_head_norm invariance!
    {
        const fs::path tmp_v3 = fs::temp_directory_path() / "test_amp_yaqa_v3_b";
        std::error_code ec;
        fs::remove_all(tmp_v3, ec);
        fs::create_directories(tmp_v3, ec);
        const fs::path v3_yaqa = tmp_v3 / "v3.ampyaqa";
        std::array<uint8_t, 32> sha{}; sha[0] = 0x42;

        amp::AmpYaqaFactor fx_lo, fx_mid, fx_hi;
        fx_lo.tensor_name = "blk.1.ffn_down_exps.weight";
        fx_lo.M = 64; fx_lo.K = 128; fx_lo.E = 2;
        fx_lo.a_is_diag = true; fx_lo.a_is_moe_diag = true;
        fx_lo.raw_trace = 0.05;
        fx_lo.A_triu_f32.assign(128u, 1.0f);
        fx_lo.expert_trace_f32 = { 0.8f, 1.2f };
        fx_lo.expert_freq_f32  = { 0.6f, 0.4f };

        fx_mid = fx_lo;
        fx_mid.tensor_name = "blk.2.ffn_down_exps.weight";
        fx_mid.raw_trace = 0.40;

        fx_hi = fx_lo;
        fx_hi.tensor_name = "blk.3.ffn_down_exps.weight";
        fx_hi.raw_trace = 1.60; // 32x higher Fisher energy -> MCKP boosts blk.3 over blk.1!

        AMP_CHECK(write_test_ampyaqa_file(v3_yaqa, sha, 4096ULL, { fx_lo, fx_mid, fx_hi }, 3u), "write .ampyaqa v3 ok");
        amp::AmpYaqaReader yr3;
        std::string yerr3;
        AMP_CHECK(yr3.open(v3_yaqa.string(), &yerr3) && yr3.version() == 3u, "open .ampyaqa v3 ok");
        AMP_CHECK(std::fabs(yr3.tensor_raw_trace("blk.3.ffn_down_exps.weight") - 1.60) < 1e-9,
                  "v3 TOC raw_trace preserved accurately");
        amp::AmpYaqaFactor rf_hi;
        AMP_CHECK(yr3.load_factor("blk.3.ffn_down_exps.weight", rf_hi, &yerr3) &&
                  rf_hi.expert_trace_f32.size() == 2u && std::fabs(rf_hi.expert_trace_f32[1] - 1.2f) < 1e-6f &&
                  rf_hi.expert_freq_f32.size() == 2u && std::fabs(rf_hi.expert_freq_f32[0] - 0.6f) < 1e-6f,
                  "v3 MoE payload preserves exact expert_trace & expert_freq");

        // MCKP allocates strictly higher bpw to blk.3 vs blk.1 when YAQA trace drives allocation
        std::vector<amp::AmpAllocTensorInfo> tlist;
        for (int L = 1; L <= 3; ++L) {
            amp::AmpAllocTensorInfo ti;
            ti.name = "blk." + std::to_string(L) + ".ffn_down_exps.weight";
            ti.ne[0] = 512; ti.ne[1] = 256; ti.ne[2] = 4; ti.ne[3] = 1;
            ti.src_type = GGML_TYPE_BF16; ti.layer_idx = L;
            ti.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN;
            ti.is_moe_3d = true; ti.is_linear = true; ti.observed = true;
            tlist.push_back(ti);
        }
        amp::AmpAllocOptions mopts;
        mopts.target_bpw = 3.5;
        mopts.n_layers_total = 16; mopts.n_layers_trunk = 16;
        mopts.protect_early = false; mopts.protect_final = false;
        const auto mres = amp::amp_allocate_mixed_precision(tlist, nullptr, nullptr, mopts, &yr3);
        AMP_CHECK(mres.ok, "MCKP with v3 YAQA reader succeeds");
        const double b1 = amp::amp_format_eff_bpw(mres.target_types.at("blk.1.ffn_down_exps.weight"));
        const double b3 = amp::amp_format_eff_bpw(mres.target_types.at("blk.3.ffn_down_exps.weight"));
        AMP_CHECK(b3 > b1 + 1e-3, "YAQA raw_trace shifts MCKP bits toward higher-Fisher MoE layer");

        // Direct row_w-weighted AIT3_U2 CPU encode prioritizes high-weight rows cleanly
        const int64_t rM = 32, rK = 640;
        std::mt19937 wrng(777u);
        std::normal_distribution<float> wnd(0.0f, 0.06f);
        std::vector<float> W((size_t) rM * (size_t) rK);
        for (float & v : W) v = wnd(wrng);
        const size_t nbytes = ai4_v3_tensor_nbytes(GGML_TYPE_AIT3_U2, rM, rK);
        std::vector<uint8_t> dst_unw(nbytes), dst_rw(nbytes);
        ai4_v3_encode_opts o_unw, o_rw;
        o_unw.ldlq_mode = AI4_V3_LDLQ_BLK128; o_unw.mm_iters = 0; o_unw.refine_passes = 2;
        o_rw = o_unw;
        std::vector<float> rw((size_t) rM, 0.05f);
        rw[0] = 100.0f; rw[1] = 100.0f;
        o_rw.row_w = rw.data(); o_rw.row_w_len = rM;
        AMP_CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIT3_U2, W.data(), rM, rK, nullptr, nullptr, o_unw, dst_unw.data(), nbytes),
                  "unweighted AIT3_U2 encode ok");
        AMP_CHECK(ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIT3_U2, W.data(), rM, rK, nullptr, nullptr, o_rw, dst_rw.data(), nbytes),
                  "row_w-weighted AIT3_U2 encode ok");
        std::vector<float> dq_unw((size_t) rM * (size_t) rK), dq_rw((size_t) rM * (size_t) rK);
        for (int64_t g = 0; g < rM / 16; ++g) {
            AMP_CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIT3_U2, dst_unw.data(), rK, g, dq_unw.data() + (size_t) g * 16u * (size_t) rK), "deq unw");
            AMP_CHECK(ggml_ai4_dequantize_slab(GGML_TYPE_AIT3_U2, dst_rw.data(),  rK, g, dq_rw.data()  + (size_t) g * 16u * (size_t) rK), "deq rw");
        }
        double err_hi_unw = 0.0, err_hi_rw = 0.0;
        for (int64_t r = 0; r < 2; ++r) {
            for (int64_t c = 0; c < rK; ++c) {
                const double e0 = (double) W[(size_t) r * (size_t) rK + (size_t) c] - (double) dq_unw[(size_t) r * (size_t) rK + (size_t) c];
                const double e1 = (double) W[(size_t) r * (size_t) rK + (size_t) c] - (double) dq_rw[(size_t) r * (size_t) rK + (size_t) c];
                err_hi_unw += e0 * e0;
                err_hi_rw  += e1 * e1;
            }
        }
        AMP_CHECK(err_hi_rw < err_hi_unw * 0.90,
                  "row_w-weighted AITk Viterbi substantially reduces MSE on high-Fisher MoE rows");

        // amp_compute_balanced_pis strict [clip_min, clip_max] + exact geometric-mean = 1.0 even with extreme outliers!
        std::vector<double> col_sq(128, 1.0);
        col_sq[0] = 1e12; col_sq[1] = 1e12; col_sq[2] = 1e-12;
        const auto pis_b = amp::amp_compute_balanced_pis(col_sq, nullptr, 128, 128, 0.25, 4.0);
        double log_sum = 0.0;
        bool in_bounds = true;
        for (float v : pis_b) {
            if (v < 0.25f - 1e-5f || v > 4.0f + 1e-5f || !std::isfinite(v)) in_bounds = false;
            log_sum += std::log((double) v);
        }
        const double gmean = std::exp(log_sum / 128.0);
        AMP_CHECK(in_bounds && std::fabs(gmean - 1.0) < 1e-4,
                  "amp_compute_balanced_pis log-bisection strictly respects [clip_min, clip_max] AND gmean==1.0");

        // fold_head_norm BF16 quantization invariance check
        const fs::path hn_gguf = tmp_v3 / "head_norm.gguf";
        struct ggml_init_params hp = { 16u * 1024u * 1024u, nullptr, false };
        struct ggml_context * hctx = ggml_init(hp);
        ggml_tensor * t_sn = ggml_new_tensor_1d(hctx, GGML_TYPE_BF16, 128);
        ggml_set_name(t_sn, "blk.0.ssm_norm.weight");
        ggml_bf16_t * sn_p = reinterpret_cast<ggml_bf16_t *>(t_sn->data);
        for (int i = 0; i < 128; ++i) sn_p[i] = ggml_fp32_to_bf16(0.5f + 0.02f * (float) (i % 17));
        const std::vector<ggml_bf16_t> orig_norm_bf16(sn_p, sn_p + 128);
        ggml_tensor * t_so = ggml_new_tensor_2d(hctx, GGML_TYPE_F32, 256, 32);
        ggml_set_name(t_so, "blk.0.ssm_out.weight");
        float * so_p = reinterpret_cast<float *>(t_so->data);
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 256; ++c)
                so_p[r * 256 + c] = wnd(wrng) * ((c % 128 < 4) ? 25.0f : 1.0f);
        struct gguf_context * hgf = gguf_init_empty();
        gguf_set_val_str(hgf, "general.architecture", "qwen35");
        gguf_add_tensor(hgf, t_sn);
        gguf_add_tensor(hgf, t_so);
        gguf_write_to_file(hgf, hn_gguf.string().c_str(), false);
        gguf_free(hgf);
        ggml_free(hctx);

        struct ggml_context * hg_in = nullptr;
        struct gguf_init_params gp_hn = { true, &hg_in };
        struct gguf_context * hgf_in = gguf_init_from_file(hn_gguf.string().c_str(), gp_hn);
        AMP_CHECK(hgf_in && hg_in, "reload head_norm.gguf");
        amp::AmpTopology htopo;
        htopo.head_norm_folds.push_back({ "blk.0.ssm_norm.weight", "blk.0.ssm_out.weight", 128 });
        amp::AmpFoldPlan hplan;
        std::string hferr;
        AMP_CHECK(amp::amp_compute_fold_plan(
            hn_gguf.string(), hgf_in, hg_in, nullptr, htopo,
            { { "blk.0.ssm_out.weight", GGML_TYPE_AIT4_U2_512 } }, amp::AmpFoldOptions{}, hplan, &hferr),
            "fold_head_norm plan ok");
        const auto & hn_new = hplan.norm_overrides_f32.at("blk.0.ssm_norm.weight");
        const auto & cd_new = hplan.col_div_by_tensor.at("blk.0.ssm_out.weight");
        double max_hn_drift = 0.0;
        for (int c = 0; c < 256; ++c) {
            const float orig_n = ggml_bf16_to_fp32(orig_norm_bf16[(size_t) (c % 128)]);
            const float eff = hn_new[(size_t) (c % 128)] / cd_new[(size_t) c];
            max_hn_drift = std::max(max_hn_drift, (double) std::fabs(eff - orig_n) / std::max((double) std::fabs(orig_n), 1e-6));
        }
        AMP_CHECK(max_hn_drift < 1e-5, "fold_head_norm accounts for BF16 rounding (zero invariance drift)");
        gguf_free(hgf_in);
        ggml_free(hg_in);
        fs::remove_all(tmp_v3, ec);
    }

    // 4. amp_compute_kld_diag: trim1_kld & flip_p90_rate
    {
        std::vector<double> klds(100, 0.01);
        std::vector<float>  p_top(100, 0.50f);
        std::vector<uint8_t> same(100, 1u);
        klds[42] = 100.0; // Single 1% extreme tail spike
        for (int i = 0; i < 10; ++i) {
            p_top[(size_t) i] = 0.95f;
            if (i < 3) same[(size_t) i] = 0u; // 3 / 10 = 0.30 confident flips
        }
        for (int i = 10; i < 55; ++i) same[(size_t) i] = 0u; // Low-confidence flips ignored by flip_p90

        const amp::AmpProbeDiagMetrics dm = amp::amp_compute_kld_diag(klds, p_top, same);
        AMP_CHECK(dm.n_positions == 100u && dm.n_trimmed == 1u &&
                  std::fabs(dm.trim1_kld - 0.01) < 1e-12 && dm.mean_kld > 1.0,
                  "trim1_kld drops single 1% extreme spike cleanly");
        AMP_CHECK(dm.n_p90 == 10u && dm.n_p90_flips == 3u &&
                  std::fabs(dm.flip_p90_rate - 0.30) < 1e-12,
                  "flip_p90_rate scores strictly base_p_top >= 0.90 positions");
    }

    // 5. CLI checks: --cal-tier moe4m|flagship, --yaqa-draws, --no-yaqa-moe-diag, llama-amp-cal --help
    {
        const fs::path bin_dir = fs::path(self_exe).parent_path();
        const fs::path q_exe = bin_dir / "llama-amp-quantize";
        const fs::path c_exe = bin_dir / "llama-amp-cal";
        if (fs::exists(q_exe)) {
            const fs::path tmp_cli = fs::temp_directory_path() / "test_amp_cal_tier_cli";
            std::error_code ec;
            fs::remove_all(tmp_cli, ec);
            fs::create_directories(tmp_cli, ec);
            const fs::path src_gguf = tmp_cli / "cli_src.gguf";

            struct ggml_init_params mp = { 8u * 1024u * 1024u, nullptr, false };
            struct ggml_context * mctx = ggml_init(mp);
            auto make_2d = [&](const char * nm, int64_t K, int64_t M) {
                ggml_tensor * t = (M == 1) ? ggml_new_tensor_1d(mctx, GGML_TYPE_F32, K)
                                           : ggml_new_tensor_2d(mctx, GGML_TYPE_F32, K, M);
                ggml_set_name(t, nm);
                float * p = reinterpret_cast<float *>(t->data);
                for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = 0.01f;
                return t;
            };
            struct gguf_context * gf = gguf_init_empty();
            gguf_set_val_str(gf, "general.architecture", "llama");
            gguf_set_val_u32(gf, "llama.block_count", 1u);
            gguf_set_val_u32(gf, "llama.attention.head_count_kv", 4u);
            gguf_set_val_u32(gf, "llama.attention.key_length", 128u);
            gguf_add_tensor(gf, make_2d("token_embd.weight", 256, 128));
            gguf_add_tensor(gf, make_2d("output_norm.weight", 256, 1));
            gguf_add_tensor(gf, make_2d("output.weight", 256, 128));
            gguf_write_to_file(gf, src_gguf.string().c_str(), false);
            gguf_free(gf);
            ggml_free(mctx);

            auto read_all = [](const fs::path & p) -> std::string {
                std::ifstream f(p);
                return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            };
            const std::string qb = "\"" + q_exe.string() + "\" -m \"" + src_gguf.string() + "\" --no-cal --allow-unweighted --dry-run";
            const int rc1 = run_cmd((qb + " --cal-tier moe4m > \"" + (tmp_cli / "o1.txt").string() + "\" 2>&1").c_str());
            const std::string o1 = read_all(tmp_cli / "o1.txt");
            AMP_CHECK(rc1 == 0 && o1.find("Calibration tier 'moe4m': cal_tokens=4194304 yaqa_tokens=1048576 yaqa_draws=2 moe_diag=ON") != std::string::npos,
                      "--cal-tier moe4m resolves 4M cal & 1M yaqa tokens");

            const int rc2 = run_cmd((qb + " --cal-tokens 2097152 --cal-tier flagship --yaqa-draws 4 --no-yaqa-moe-diag > \"" + (tmp_cli / "o2.txt").string() + "\" 2>&1").c_str());
            const std::string o2 = read_all(tmp_cli / "o2.txt");
            AMP_CHECK(rc2 == 0 && o2.find("Calibration tier 'flagship': cal_tokens=2097152 yaqa_tokens=1048576 yaqa_draws=4 moe_diag=OFF") != std::string::npos,
                      "explicit --cal-tokens overrides --cal-tier flagship + yaqa draws/moe_diag");

            const int rc_bad = run_cmd((qb + " --yaqa-draws 9 > \"" + (tmp_cli / "o3.txt").string() + "\" 2>&1").c_str());
            AMP_CHECK(rc_bad != 0, "invalid --yaqa-draws 9 fails loudly");

            if (fs::exists(c_exe)) {
                const int rc_cal = run_cmd(("\"" + c_exe.string() + "\" --help > \"" + (tmp_cli / "ch.txt").string() + "\" 2>&1").c_str());
                const std::string ch = read_all(tmp_cli / "ch.txt");
                AMP_CHECK(rc_cal == 0 && ch.find("--cal-tier") != std::string::npos,
                          "llama-amp-cal --help advertises --cal-tier");
            }
            fs::remove_all(tmp_cli, ec);
        }
    }

    printf("  [PASS] test_yaqa_v2_moe_diag_and_kld_diag_cli (2-draw Fisher + MoE diag .ampyaqa v2 + fold + trim1/flip_p90 + CLI)\n");
}

static void test_tape_strided_moe_and_op_adjoint_fd(bool cpu_only) {
    (void) cpu_only;
    ggml_backend_t cpu_be = ggml_backend_cpu_init();
    AMP_CHECK(cpu_be != nullptr, "ggml_backend_cpu_init ok for tape regression suite");
    ggml_backend_cpu_set_n_threads(cpu_be, 2);

    // Helper: run central finite difference on one input vector vs eval_cgraph_backward analytical gradient
    auto verify_fd = [&](const char * label,
                         const std::vector<float> & base_w,
                         std::vector<float> & cur_w,
                         const std::vector<float> & v_dir,
                         double analytical_dot,
                         auto && eval_scalar_loss,
                         const double eps = 1e-3,
                         const double tol = 1e-2,
                         const std::vector<float> * anal_grad = nullptr) {
        const size_t n = base_w.size();
        for (size_t i = 0; i < n; ++i) cur_w[i] = (float) ((double) base_w[i] + eps * (double) v_dir[i]);
        const double l_p = eval_scalar_loss();
        for (size_t i = 0; i < n; ++i) cur_w[i] = (float) ((double) base_w[i] - eps * (double) v_dir[i]);
        const double l_m = eval_scalar_loss();
        for (size_t i = 0; i < n; ++i) cur_w[i] = base_w[i];
        const double fd = (l_p - l_m) / (2.0 * eps);
        const double denom = std::max({ 1.0, std::fabs(analytical_dot), std::fabs(fd) });
        const double rel_err = std::fabs(analytical_dot - fd) / denom;
        if (rel_err >= tol) {
            fprintf(stderr, "FD MISMATCH [%s]: analytical=%.6f vs fd=%.6f (rel_err=%.3e) n=%zu\n",
                    label, analytical_dot, fd, rel_err, n);
            for (size_t i = 0; i < std::min<size_t>(n, 48); ++i) {
                cur_w[i] = (float) ((double) base_w[i] + eps);
                const double lp = eval_scalar_loss();
                cur_w[i] = (float) ((double) base_w[i] - eps);
                const double lm = eval_scalar_loss();
                cur_w[i] = base_w[i];
                const double fdi = (lp - lm) / (2.0 * eps);
                const double gi = (anal_grad && i < anal_grad->size()) ? (double) (*anal_grad)[i] : 0.0;
                if (std::fabs(gi - fdi) > 1e-2) {
                    fprintf(stderr, "  elem[%zu]: anal=%.6f fd_i=%.6f\n", i, gi, fdi);
                }
            }
        }
        AMP_CHECK(rel_err < tol, label);
    };

    // 1. P0-1: Real GGML graph with strided ggml_argsort_top_k() VIEW (E=256, k=8, T=3)
    {
        const int64_t E = 256, k = 8, T = 3, K = 16, M = 8;
        ggml_init_params gp_w = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx_w = ggml_init(gp_w);
        ggml_tensor * w = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, K, M, E);
        ggml_set_name(w, "blk.0.ffn_gate_exps.weight");
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, cpu_be);
        ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_context * ctx_in = ggml_init(gp_w);
        ggml_tensor * x = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, K, 1, T);
        ggml_tensor * logits = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, E, T);
        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, cpu_be);

        std::mt19937 rng(42u);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        std::vector<float> w_dat((size_t) (E * M * K)), x_dat((size_t) (T * K));
        for (float & v : w_dat) v = nd(rng);
        for (float & v : x_dat) v = nd(rng);
        std::vector<float> scores((size_t) (E * T), -50.0f);
        std::vector<std::vector<int32_t>> expected_ids((size_t) T, std::vector<int32_t>((size_t) k));
        std::unordered_map<int32_t, uint64_t> expected_hist;
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t rk = 0; rk < k; ++rk) {
                const int32_t eid = (int32_t) ((t * 73 + rk * 29 + 5) % E);
                expected_ids[(size_t) t][(size_t) rk] = eid;
                expected_hist[eid] += 1u;
                scores[(size_t) (t * E + eid)] = 100.0f - (float) rk; // strict descending unique scores
            }
        }
        ggml_backend_tensor_set(w, w_dat.data(), 0, w_dat.size() * sizeof(float));
        ggml_backend_tensor_set(x, x_dat.data(), 0, x_dat.size() * sizeof(float));
        ggml_backend_tensor_set(logits, scores.data(), 0, scores.size() * sizeof(float));

        ggml_init_params gp_g = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx_g = ggml_init(gp_g);
        ggml_tensor * topk_ids = ggml_argsort_top_k(ctx_g, logits, (int32_t) k);
        AMP_CHECK(!ggml_is_contiguous(topk_ids) && topk_ids->nb[1] == (size_t) E * sizeof(int32_t),
                  "ggml_argsort_top_k view is genuinely non-contiguous strided");
        ggml_tensor * out = ggml_mul_mat_id(ctx_g, w, x, topk_ids);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, out);

        ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu_be, nullptr, 1, 512, false, false);
        std::vector<float> gy((size_t) (M * k * T));
        for (float & v : gy) v = nd(rng);

        amp::AmpReverseTape tape;
        tape.set_use_cuda(false);
        tape.set_n_threads(2);
        tape.set_strict_unhandled(true);

        std::unordered_map<int32_t, uint64_t> got_hist;
        uint64_t total_routed = 0;
        std::vector<double> scale_grad((size_t) (E * M), 0.0);
        double max_y_err = 0.0;
        amp::AmpBackwardHooks hooks;
        hooks.on_moe_linear = [&](const std::string &, const ggml_tensor *, int32_t ex,
                                  const float * x_ex, const float * y_ex, const float * g_ex,
                                  int64_t ns, int64_t m_got, int64_t k_got) {
            if (m_got == M && k_got == K) {
                got_hist[ex] += (uint64_t) ns;
                total_routed += (uint64_t) ns;
                AMP_CHECK(x_ex != nullptr && y_ex != nullptr && g_ex != nullptr, "on_moe_linear provides X_ex, Y_ex, and G_ex");
                for (int64_t s = 0; s < ns; ++s) {
                    for (int64_t m = 0; m < M; ++m) {
                        double y_ref = 0.0;
                        for (int64_t c = 0; c < K; ++c) {
                            y_ref += (double) x_ex[(size_t) s * (size_t) K + (size_t) c] *
                                     (double) w_dat[(size_t) ((ex * M + m) * K + c)];
                        }
                        max_y_err = std::max(max_y_err, std::fabs((double) y_ex[(size_t) s * (size_t) M + (size_t) m] - y_ref));
                        scale_grad[(size_t) ex * (size_t) M + (size_t) m] +=
                            (double) g_ex[(size_t) s * (size_t) M + (size_t) m] *
                            (double) y_ex[(size_t) s * (size_t) M + (size_t) m];
                    }
                }
            }
        };
        std::unordered_map<const ggml_tensor *, std::vector<float>> grads;
        std::string berr;
        AMP_CHECK(tape.eval_cgraph_backward(sched, gf, { { out, gy } }, hooks, grads, &berr),
                  "eval_cgraph_backward succeeded on real strided ggml_argsort_top_k graph");
        AMP_CHECK(tape.n_dropped_ops() == 0u && berr.empty(), "strided MoE graph dropped zero ops");
        AMP_CHECK(total_routed == 24u, "24/24 routed slots captured across E=256,k=8,T=3");
        AMP_CHECK(got_hist == expected_hist, "captured strided routing histogram matches exact top-k experts");
        AMP_CHECK(max_y_err < 1e-4, "captured strided MUL_MAT_ID Y_ex matches dense reference (<1e-4)");

        // FD verify MoE KL-polish row-scale gradient sum_s G_ex[s, m] * Y_ex[s, m] on an active expert row
        {
            const int32_t probe_ex = expected_ids[0][0];
            const int64_t probe_m  = 3;
            const double eps_s = 1e-3;
            std::vector<float> w_pert = w_dat;
            auto eval_scaled_dot = [&](double mult) -> double {
                std::fill(w_pert.begin(), w_pert.end(), 0.0f);
                w_pert = w_dat;
                for (int64_t c = 0; c < K; ++c) {
                    w_pert[(size_t) ((probe_ex * M + probe_m) * K + c)] =
                        (float) ((double) w_dat[(size_t) ((probe_ex * M + probe_m) * K + c)] * mult);
                }
                ggml_backend_tensor_set(w, w_pert.data(), 0, w_pert.size() * sizeof(float));
                ggml_backend_sched_graph_compute(sched, gf);
                ggml_backend_sched_synchronize(sched);
                std::vector<float> out_v((size_t) (M * k * T));
                ggml_backend_tensor_get(out, out_v.data(), 0, out_v.size() * sizeof(float));
                double dot = 0.0;
                for (size_t i = 0; i < out_v.size(); ++i) dot += (double) out_v[i] * (double) gy[i];
                return dot;
            };
            const double lp = eval_scaled_dot(std::exp(eps_s));
            const double lm = eval_scaled_dot(std::exp(-eps_s));
            ggml_backend_tensor_set(w, w_dat.data(), 0, w_dat.size() * sizeof(float));
            const double fd_s   = (lp - lm) / (2.0 * eps_s);
            const double anal_s = scale_grad[(size_t) probe_ex * (size_t) M + (size_t) probe_m];
            AMP_CHECK(std::fabs(anal_s - fd_s) / std::max({ 1.0, std::fabs(anal_s), std::fabs(fd_s) }) < 1e-2,
                      "3D MoE Y_ex*G_ex row-scale gradient matches finite differences (<1e-2)");
        }

        // Dense reference input adjoint: g_x_ref[t, c] = sum_{rk} sum_{m} W[e_{t,rk}, m, c] * gy[t, rk, m]
        std::vector<float> gx_ref((size_t) (T * K), 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t rk = 0; rk < k; ++rk) {
                const int32_t eid = expected_ids[(size_t) t][(size_t) rk];
                for (int64_t m = 0; m < M; ++m) {
                    const float gm = gy[(size_t) ((t * k + rk) * M + m)];
                    for (int64_t c = 0; c < K; ++c) {
                        gx_ref[(size_t) (t * K + c)] += gm * w_dat[(size_t) ((eid * M + m) * K + c)];
                    }
                }
            }
        }
        const auto & gx_got = grads.at(x);
        double max_diff = 0.0;
        for (size_t i = 0; i < gx_ref.size(); ++i) max_diff = std::max(max_diff, std::fabs((double) gx_got[i] - (double) gx_ref[i]));
        AMP_CHECK(max_diff < 1e-4, "strided MUL_MAT_ID input adjoint matches dense reference (<1e-4)");

        // Negative test: unavailable/uncaptured routing IDs (nel > 1M capture cap, valid forward IDs=0) must fail loudly!
        {
            const int64_t E_b = 2, k_b = 8, T_b = 131073; // k_b * T_b = 1,048,584 > 1,048,576 capture limit (~4 MiB)
            ggml_init_params gp_bw = { 8u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx_bw = ggml_init(gp_bw);
            ggml_tensor * w_b    = ggml_new_tensor_3d(ctx_bw, GGML_TYPE_F32, 1, 1, E_b);
            ggml_tensor * x_b    = ggml_new_tensor_3d(ctx_bw, GGML_TYPE_F32, 1, 1, T_b);
            ggml_tensor * bad_ids = ggml_new_tensor_2d(ctx_bw, GGML_TYPE_I32, k_b, T_b);
            ggml_backend_buffer_t buf_bw = ggml_backend_alloc_ctx_tensors(ctx_bw, cpu_be);
            AMP_CHECK(buf_bw != nullptr, "negative MUL_MAT_ID test buffer alloc ok");
            std::vector<float> wb_d((size_t) E_b, 1.0f), xb_d((size_t) T_b, 1.0f), gy_b((size_t) (k_b * T_b), 0.1f);
            std::vector<int32_t> bad_id_v((size_t) (k_b * T_b), 0); // Valid forward IDs so forward succeeds cleanly!
            ggml_backend_tensor_set(w_b, wb_d.data(), 0, wb_d.size() * sizeof(float));
            ggml_backend_tensor_set(x_b, xb_d.data(), 0, xb_d.size() * sizeof(float));
            ggml_backend_tensor_set(bad_ids, bad_id_v.data(), 0, bad_id_v.size() * sizeof(int32_t));

            ggml_context * ctx_bg = ggml_init(gp_bw);
            ggml_tensor * bad_y = ggml_mul_mat_id(ctx_bg, w_b, x_b, bad_ids);
            ggml_cgraph * gf_bad = ggml_new_graph(ctx_bg);
            ggml_build_forward_expand(gf_bad, bad_y);
            ggml_backend_sched_t sched_bad = ggml_backend_sched_new(&cpu_be, nullptr, 1, 512, false, false);
            std::string neg_err;
            std::unordered_map<const ggml_tensor *, std::vector<float>> bad_grads;
            const bool bad_ok = tape.eval_cgraph_backward(sched_bad, gf_bad, { { bad_y, gy_b } }, {}, bad_grads, &neg_err);
            AMP_CHECK(!bad_ok && !neg_err.empty(), "missing/uncaptured MUL_MAT_ID routing IDs fail explicitly");

            ggml_backend_sched_free(sched_bad);
            ggml_free(ctx_bg);
            ggml_backend_buffer_free(buf_bw);
            ggml_free(ctx_bw);
        }
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_in);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
    }

    // 2. P0-2 FD suite: DSV4_HC_DOWN + DSV4_HC_UP + DSV4_HC_PRE (gated & ungated) + DSV4_HC_POST + DSV4_HC_COMB
    {
        const int64_t n_embd = 8, hc = 4, T = 2, R = 4;
        const int64_t hc_dim = n_embd * hc, hc_mix_dim = (2 + hc) * hc;
        std::mt19937 rng(777u);
        std::normal_distribution<float> nd(0.0f, 0.4f);

        for (int gated_mode = 0; gated_mode < 2; ++gated_mode) {
            const bool gated = (gated_mode == 1);
            ggml_init_params gp_w = { 8u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx_w = ggml_init(gp_w);
            ggml_tensor * x      = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, n_embd, hc, T);
            ggml_tensor * w_norm = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_embd, hc);
            ggml_tensor * w_di   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_BF16, hc_dim, R + hc); // merged view_2d check!
            ggml_tensor * w_up   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_BF16, R, hc_dim);
            ggml_tensor * gate_t = gated ? ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, n_embd, hc, T)
                                         : ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, hc, T);
            ggml_tensor * mixes  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, hc_mix_dim, T);
            ggml_tensor * sc_t   = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, 4);
            ggml_tensor * base_t = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, hc_mix_dim);
            ggml_tensor * post_t = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, hc, T);
            ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, cpu_be);

            std::vector<float> x_d(n_embd * hc * T), wn_d(n_embd * hc), gate_d(ggml_nelements(gate_t));
            std::vector<float> mix_d(hc_mix_dim * T), sc_d = { 0.3f, 0.4f, 0.7f, 0.1f }, base_d(hc_mix_dim);
            std::vector<float> post_d(hc * T), seed_d(n_embd * hc * T);
            std::vector<ggml_bf16_t> wdi_bf((size_t) ((R + hc) * hc_dim)), wup_bf((size_t) (hc_dim * R));
            for (float & v : x_d) v = nd(rng);
            for (float & v : wn_d) v = 0.8f + 0.3f * nd(rng);
            for (float & v : gate_d) v = nd(rng);
            for (float & v : mix_d) v = nd(rng);
            for (float & v : base_d) v = nd(rng);
            for (float & v : post_d) v = nd(rng);
            for (float & v : seed_d) v = nd(rng);
            for (auto & v : wdi_bf) v = ggml_fp32_to_bf16(nd(rng));
            for (auto & v : wup_bf) v = ggml_fp32_to_bf16(nd(rng));

            ggml_backend_tensor_set(w_di, wdi_bf.data(), 0, wdi_bf.size() * sizeof(ggml_bf16_t));
            ggml_backend_tensor_set(w_up, wup_bf.data(), 0, wup_bf.size() * sizeof(ggml_bf16_t));
            ggml_backend_tensor_set(sc_t, sc_d.data(), 0, sc_d.size() * sizeof(float));
            ggml_backend_tensor_set(base_t, base_d.data(), 0, base_d.size() * sizeof(float));
            ggml_backend_tensor_set(post_t, post_d.data(), 0, post_d.size() * sizeof(float));
            ggml_backend_tensor_set(mixes, mix_d.data(), 0, mix_d.size() * sizeof(float));
            ggml_backend_tensor_set(gate_t, gate_d.data(), 0, gate_d.size() * sizeof(float));
            ggml_backend_tensor_set(w_norm, wn_d.data(), 0, wn_d.size() * sizeof(float));
            ggml_backend_tensor_set(x, x_d.data(), 0, x_d.size() * sizeof(float));

            ggml_init_params gp_g = { 8u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx_g = ggml_init(gp_g);
            ggml_tensor * w_down_v = ggml_view_2d(ctx_g, w_di, hc_dim, R, w_di->nb[1], 0);
            ggml_tensor * w_inj_v  = ggml_view_2d(ctx_g, w_di, hc_dim, hc, w_di->nb[1], (size_t) R * w_di->nb[1]);
            ggml_tensor * dn   = ggml_dsv4_hc_down(ctx_g, x, w_norm, w_down_v, w_inj_v, 1e-5f, 0.25f, 0.25f);
            ggml_tensor * inj  = ggml_view_2d(ctx_g, dn, hc, T, (size_t) hc * sizeof(float), (size_t) (R * T) * sizeof(float));
            ggml_tensor * up   = ggml_dsv4_hc_up(ctx_g, x, w_norm, dn, w_up, 0.25f);
            ggml_tensor * pre  = gated ? ggml_dsv4_hc_pre_gated(ctx_g, x, gate_t, 0.25f)
                                       : ggml_dsv4_hc_pre(ctx_g, x, gate_t);
            ggml_tensor * comb = gated ? ggml_dsv4_hc_comb(ctx_g, mixes, sc_t, base_t, 1e-4f, 4) : nullptr;
            ggml_tensor * blk_out = ggml_add(ctx_g, up, pre);
            ggml_tensor * post = ggml_dsv4_hc_post(ctx_g, blk_out, x, inj, comb);
            ggml_cgraph * gf   = ggml_new_graph(ctx_g);
            ggml_build_forward_expand(gf, post);

            ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu_be, nullptr, 1, 512, false, false);
            amp::AmpReverseTape tape;
            tape.set_use_cuda(false);
            tape.set_strict_unhandled(true);

            std::unordered_map<const ggml_tensor *, std::vector<float>> grads;
            std::string berr;
            AMP_CHECK(tape.eval_cgraph_backward(sched, gf, { { post, seed_d } }, {}, grads, &berr),
                      "fused HC full graph backward succeeded with 0 dropped ops");
            AMP_CHECK(tape.n_dropped_ops() == 0u && berr.empty(), "fused HC graph has 0 dropped ops");

            auto run_loss = [&]() -> double {
                ggml_backend_tensor_set(x, x_d.data(), 0, x_d.size() * sizeof(float));
                ggml_backend_tensor_set(w_norm, wn_d.data(), 0, wn_d.size() * sizeof(float));
                ggml_backend_tensor_set(gate_t, gate_d.data(), 0, gate_d.size() * sizeof(float));
                ggml_backend_tensor_set(mixes, mix_d.data(), 0, mix_d.size() * sizeof(float));
                ggml_backend_tensor_set(sc_t, sc_d.data(), 0, sc_d.size() * sizeof(float));
                ggml_backend_tensor_set(base_t, base_d.data(), 0, base_d.size() * sizeof(float));
                ggml_backend_sched_graph_compute(sched, gf);
                std::vector<float> y_out(seed_d.size());
                ggml_backend_tensor_get(post, y_out.data(), 0, y_out.size() * sizeof(float));
                double dot = 0.0;
                for (size_t i = 0; i < seed_d.size(); ++i) dot += (double) y_out[i] * (double) seed_d[i];
                return dot;
            };
            auto dir_and_dot = [&](const ggml_tensor * t, std::vector<float> & dir_out) -> double {
                const auto & gvec = grads.at(t);
                dir_out.resize(gvec.size());
                double dot = 0.0;
                for (size_t i = 0; i < gvec.size(); ++i) {
                    dir_out[i] = nd(rng);
                    dot += (double) gvec[i] * (double) dir_out[i];
                }
                return dot;
            };

            std::vector<float> dx_dir, dwn_dir, dgate_dir, dmix_dir, dsc_dir, dbase_dir;
            const double dx_dot = dir_and_dot(x, dx_dir);
            const double dwn_dot = dir_and_dot(w_norm, dwn_dir);
            const double dg_dot = dir_and_dot(gate_t, dgate_dir);
            const std::vector<float> x_b = x_d, wn_b = wn_d, gate_b = gate_d;
            verify_fd(gated ? "FD fused HC gated x" : "FD fused HC ungated x", x_b, x_d, dx_dir, dx_dot, run_loss);
            verify_fd(gated ? "FD fused HC gated w_norm" : "FD fused HC ungated w_norm", wn_b, wn_d, dwn_dir, dwn_dot, run_loss);
            verify_fd(gated ? "FD fused HC pre_gated gate" : "FD fused HC pre weights", gate_b, gate_d, dgate_dir, dg_dot, run_loss);
            if (gated) {
                const double dm_dot = dir_and_dot(mixes, dmix_dir);
                const double ds_dot = dir_and_dot(sc_t, dsc_dir);
                const double db_dot = dir_and_dot(base_t, dbase_dir);
                const std::vector<float> mix_b = mix_d, sc_b = sc_d, base_b = base_d;
                verify_fd("FD DSV4_HC_COMB mixes", mix_b, mix_d, dmix_dir, dm_dot, run_loss);
                verify_fd("FD DSV4_HC_COMB scale", sc_b, sc_d, dsc_dir, ds_dot, run_loss);
                verify_fd("FD DSV4_HC_COMB base",  base_b, base_d, dbase_dir, db_dot, run_loss);
            }

            ggml_backend_sched_free(sched);
            ggml_backend_buffer_free(buf_w);
            ggml_free(ctx_g);
            ggml_free(ctx_w);
        }
    }

    // 3. P0-2 FD suite: QWEN4_ATTN_GATE_MUL + SWIGLU_CLAMP + batched MUL_MAT + MoE router/loop-RMS ops + negative unhandled check
    {
        std::mt19937 rng(303u);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        const int64_t hd = 4, T = 3, E = 6, k = 2;

        ggml_init_params gp_w = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx_w = ggml_init(gp_w);
        ggml_tensor * cur    = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, hd * 2, T);
        ggml_tensor * qf     = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, hd * 4, T);
        ggml_tensor * up_t   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, hd * 2, T);
        ggml_tensor * bm_a   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, hd * 2, hd * 2, 1);
        ggml_tensor * bm_b   = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, hd * 2, T, 2); // batched r2=2!
        ggml_tensor * r_log  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, E, T);
        ggml_tensor * ids_t  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, k, T);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, cpu_be);

        std::vector<float> cur_d(hd * 2 * T), qf_d(hd * 4 * T), up_d(hd * 2 * T), bma_d(hd * 2 * hd * 2), bmb_d(hd * 2 * T * 2), rlog_d(E * T);
        for (float & v : cur_d) v = nd(rng);
        for (float & v : qf_d) v = nd(rng);
        for (float & v : up_d) v = nd(rng);
        for (float & v : bma_d) v = nd(rng);
        for (float & v : bmb_d) v = nd(rng);
        for (float & v : rlog_d) v = nd(rng);
        std::vector<int32_t> id_d = { 0, 2, 1, 3, 4, 5 };

        ggml_backend_tensor_set(cur,   cur_d.data(), 0, cur_d.size() * sizeof(float));
        ggml_backend_tensor_set(qf,    qf_d.data(),  0, qf_d.size()  * sizeof(float));
        ggml_backend_tensor_set(up_t,  up_d.data(),  0, up_d.size()  * sizeof(float));
        ggml_backend_tensor_set(bm_a,  bma_d.data(), 0, bma_d.size() * sizeof(float));
        ggml_backend_tensor_set(bm_b,  bmb_d.data(), 0, bmb_d.size() * sizeof(float));
        ggml_backend_tensor_set(r_log, rlog_d.data(), 0, rlog_d.size() * sizeof(float));
        ggml_backend_tensor_set(ids_t, id_d.data(),  0, id_d.size()  * sizeof(int32_t));

        ggml_init_params gp_g = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx_g = ggml_init(gp_g);
        ggml_tensor * ag  = ggml_qwen4_attn_gate_mul(ctx_g, cur, qf, (int32_t) hd);
        ggml_tensor * glu = ggml_swiglu_clamp(ctx_g, ag, up_t, 5.0f);
        ggml_tensor * bmm = ggml_mul_mat(ctx_g, bm_a, bm_b); // [hd*2, T, 2]
        ggml_tensor * bms = ggml_reshape_2d(ctx_g, ggml_sum_rows(ctx_g, bmm), T, 2); // [T, 2]
        // Router probs chain: softmax -> reshape_3d -> get_rows -> sum_rows -> scale_bias -> clamp -> div
        ggml_tensor * r_sm  = ggml_soft_max(ctx_g, r_log);
        ggml_tensor * r_w0  = ggml_get_rows(ctx_g, ggml_reshape_3d(ctx_g, r_sm, 1, E, T), ids_t); // [1, k, T]
        ggml_tensor * r_w2d = ggml_reshape_2d(ctx_g, r_w0, k, T);
        ggml_tensor * r_sum = ggml_clamp(ctx_g, ggml_scale_bias(ctx_g, ggml_sum_rows(ctx_g, r_w2d), 1.0f, 1e-4f), 1e-5f, 100.0f);
        ggml_tensor * r_wn  = ggml_div(ctx_g, r_w2d, r_sum); // [k, T]
        // Loop RMS normalization chain: d / sqrt(mean(sqr(glu)) + eps)
        ggml_tensor * rms_v = ggml_sqrt(ctx_g, ggml_scale_bias(ctx_g, ggml_mean(ctx_g, ggml_sqr(ctx_g, glu)), 1.0f, 1e-4f));
        ggml_tensor * d_nrm = ggml_div(ctx_g, glu, rms_v); // [hd*2, T]
        ggml_tensor * pad_r = ggml_pad(ctx_g, r_wn, 0, 0, 0, 0);
        ggml_tensor * d_fin = ggml_add(ctx_g, d_nrm, ggml_reshape_2d(ctx_g, ggml_repeat_4d(ctx_g, ggml_reshape_2d(ctx_g, ggml_sum_rows(ctx_g, pad_r), 1, T), hd * 2, T, 1, 1), hd * 2, T));
        ggml_tensor * final_out = ggml_add(ctx_g, d_fin, ggml_repeat_4d(ctx_g, ggml_reshape_2d(ctx_g, ggml_view_1d(ctx_g, bms, T, 0), 1, T), hd * 2, T, 1, 1));
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, final_out);

        std::vector<float> seed_d((size_t) (hd * 2 * T));
        for (float & v : seed_d) v = nd(rng);

        ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu_be, nullptr, 1, 512, false, false);
        amp::AmpReverseTape tape;
        tape.set_use_cuda(false);
        tape.set_strict_unhandled(true);
        std::unordered_map<const ggml_tensor *, std::vector<float>> grads;
        std::string berr;
        AMP_CHECK(tape.eval_cgraph_backward(sched, gf, { { final_out, seed_d } }, {}, grads, &berr),
                  "Qwen4 attn gate + SwiGLU clamp + batched MUL_MAT + router/loop-RMS backward ok");
        AMP_CHECK(tape.n_dropped_ops() == 0u && berr.empty(), "combined op graph dropped 0 ops");

        auto run_loss = [&]() -> double {
            ggml_backend_tensor_set(cur,   cur_d.data(),  0, cur_d.size()  * sizeof(float));
            ggml_backend_tensor_set(qf,    qf_d.data(),   0, qf_d.size()   * sizeof(float));
            ggml_backend_tensor_set(up_t,  up_d.data(),   0, up_d.size()   * sizeof(float));
            ggml_backend_tensor_set(bm_a,  bma_d.data(),  0, bma_d.size()  * sizeof(float));
            ggml_backend_tensor_set(bm_b,  bmb_d.data(),  0, bmb_d.size()  * sizeof(float));
            ggml_backend_tensor_set(r_log, rlog_d.data(), 0, rlog_d.size() * sizeof(float));
            ggml_backend_sched_graph_compute(sched, gf);
            std::vector<float> y_out(seed_d.size());
            ggml_backend_tensor_get(final_out, y_out.data(), 0, y_out.size() * sizeof(float));
            double dot = 0.0;
            for (size_t i = 0; i < seed_d.size(); ++i) dot += (double) y_out[i] * (double) seed_d[i];
            return dot;
        };
        auto check_t = [&](const char * nm, const ggml_tensor * t, const std::vector<float> & base, std::vector<float> & live) {
            const auto & g = grads.at(t);
            std::vector<float> dir(g.size());
            double dot = 0.0;
            for (size_t i = 0; i < g.size(); ++i) {
                dir[i] = nd(rng);
                dot += (double) g[i] * (double) dir[i];
            }
            verify_fd(nm, base, live, dir, dot, run_loss, 1e-3, 1e-2, &g);
        };
        const std::vector<float> cur_b = cur_d, qf_b = qf_d, up_b = up_d, bma_b = bma_d, bmb_b = bmb_d, rlog_b = rlog_d;
        check_t("FD QWEN4_ATTN_GATE_MUL cur",   cur,   cur_b,  cur_d);
        check_t("FD QWEN4_ATTN_GATE_MUL q_full", qf,   qf_b,   qf_d);
        check_t("FD SWIGLU_CLAMP + loop RMS up", up_t, up_b,   up_d);
        check_t("FD batched MUL_MAT A",         bm_a,  bma_b,  bma_d);
        check_t("FD batched MUL_MAT B",         bm_b,  bmb_b,  bmb_d);
        check_t("FD MoE router prob chain",     r_log, rlog_b, rlog_d);

        // Negative unhandled op allowlist test: GGML_OP_COS preserves shape; strict mode must fail & NOT identity-bypass!
        ggml_context * ctx_un = ggml_init(gp_g);
        ggml_tensor * cos_out = ggml_cos(ctx_un, cur);
        ggml_cgraph * gf_un   = ggml_new_graph(ctx_un);
        ggml_build_forward_expand(gf_un, cos_out);
        ggml_backend_sched_t sched_un = ggml_backend_sched_new(&cpu_be, nullptr, 1, 128, false, false);
        ggml_backend_tensor_set(cur, cur_d.data(), 0, cur_d.size() * sizeof(float));
        std::unordered_map<const ggml_tensor *, std::vector<float>> grads_un;
        std::string uerr;
        const bool ok_un = tape.eval_cgraph_backward(sched_un, gf_un, { { cos_out, seed_d } }, {}, grads_un, &uerr);
        AMP_CHECK(!ok_un && tape.n_dropped_ops() == 1u && grads_un.count(cur) == 0u && !uerr.empty(),
                  "unhandled shape-preserving op fails strict allowlist instead of silent identity bypass");

        // P1-4: permissive mode records exactly 1 dropped op (never double-counted!)
        tape.set_strict_unhandled(false);
        grads_un.clear();
        uerr.clear();
        const bool ok_perm = tape.eval_cgraph_backward(sched_un, gf_un, { { cos_out, seed_d } }, {}, grads_un, &uerr);
        AMP_CHECK(ok_perm && tape.n_dropped_ops() == 1u,
                  "permissive unhandled op increments n_dropped_ops once (never double-counts)");
        tape.set_strict_unhandled(true);

        ggml_backend_sched_free(sched_un);
        ggml_free(ctx_un);
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
    }

    // 3b. NemoChonk ops: LayerNorm backward (indexer q/k norms) and LEFT padding (query padded on the update axis).
    // Not run when written (no builds allowed); finite-difference against the analytical tape like the cases above.
    {
        std::mt19937 rng_m5(20261217u);
        std::normal_distribution<float> nd_m5(0.0f, 0.6f);
        const int64_t D = 8, T = 3;
        ggml_init_params gp_w = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx_w = ggml_init(gp_w);
        ggml_tensor * nx = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, D, T);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, cpu_be);
        std::vector<float> nx_d((size_t) (D * T));
        for (float & v : nx_d) v = nd_m5(rng_m5);
        ggml_backend_tensor_set(nx, nx_d.data(), 0, nx_d.size() * sizeof(float));

        ggml_context * ctx_g = ggml_init(gp_w);
        ggml_tensor * y   = ggml_norm(ctx_g, nx, 1e-5f);
        ggml_tensor * y4  = ggml_reshape_4d(ctx_g, y, D, 1, T, 1);
        ggml_tensor * pad = ggml_pad_ext(ctx_g, y4, 0, 0, 0, 0, 2, 1, 0, 0); // left 2, right 1 on the third axis: [D, 1, T + 3, 1]
        ggml_tensor * out = ggml_sqr(ctx_g, pad);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, out);
        std::vector<float> seed((size_t) (D * (T + 3)));
        for (float & v : seed) v = nd_m5(rng_m5);

        ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu_be, nullptr, 1, 256, false, false);
        { // switch OFF (AMP_YAQA_M5_OPS unset): the previous behaviour, LayerNorm has no handler and strict mode says so
#ifdef _WIN32
            _putenv_s("AMP_YAQA_M5_OPS", "");
#else
            unsetenv("AMP_YAQA_M5_OPS");
#endif
            amp::AmpReverseTape tape_off;
            tape_off.set_use_cuda(false);
            tape_off.set_strict_unhandled(true);
            std::unordered_map<const ggml_tensor *, std::vector<float>> g_off;
            std::string e_off;
            AMP_CHECK(!tape_off.eval_cgraph_backward(sched, gf, { { out, seed } }, {}, g_off, &e_off) && e_off.find("NORM") != std::string::npos,
                      "M5: with the switch off the LayerNorm graph still fails strict mode exactly as before");
        }
#ifdef _WIN32
        _putenv_s("AMP_YAQA_M5_OPS", "1");
#else
        setenv("AMP_YAQA_M5_OPS", "1", 1);
#endif
        amp::AmpReverseTape tape;
        tape.set_use_cuda(false);
        tape.set_strict_unhandled(true);
        std::unordered_map<const ggml_tensor *, std::vector<float>> grads;
        std::string berr;
        AMP_CHECK(tape.eval_cgraph_backward(sched, gf, { { out, seed } }, {}, grads, &berr) && tape.n_dropped_ops() == 0u,
                  "M5: LayerNorm + left PAD + SQR backward ok under strict mode (no dropped ops)");
        auto run_loss = [&]() -> double {
            ggml_backend_tensor_set(nx, nx_d.data(), 0, nx_d.size() * sizeof(float));
            ggml_backend_sched_graph_compute(sched, gf);
            std::vector<float> yo(seed.size());
            ggml_backend_tensor_get(out, yo.data(), 0, yo.size() * sizeof(float));
            double dot = 0.0;
            for (size_t i = 0; i < seed.size(); ++i) dot += (double) yo[i] * (double) seed[i];
            return dot;
        };
        if (grads.count(nx)) {
            const auto & g = grads.at(nx);
            std::vector<float> dir(g.size());
            double dot = 0.0;
            for (size_t i = 0; i < g.size(); ++i) { dir[i] = nd_m5(rng_m5); dot += (double) g[i] * (double) dir[i]; }
            const std::vector<float> base = nx_d;
            verify_fd("FD M5 LayerNorm + left PAD", base, nx_d, dir, dot, run_loss, 1e-3, 1e-2, &g);
        } else {
            AMP_CHECK(false, "M5: no gradient reached the LayerNorm input");
        }
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_g);
        ggml_free(ctx_w);
#ifdef _WIN32
        _putenv_s("AMP_YAQA_M5_OPS", "");
#else
        unsetenv("AMP_YAQA_M5_OPS");
#endif
    }

    // 3c. A masked attention whose mask was not captured must fail strict backward when AMP_YAQA_REQUIRE_MASK=1, and pass
    // when the cap is raised (both sides of the limit).
    {
        const int64_t d = 8, T = 4, KV = 8, NH = 2;
        auto run_case = [&](const char * max_elems, bool expect_ok, const char * label, int64_t mask_planes = 1, const char * expect_msg = "mask not captured") {
#ifdef _WIN32
            _putenv_s("AMP_YAQA_REQUIRE_MASK", "1");
            _putenv_s("AMP_YAQA_MAX_MASK_ELEMS", max_elems);
#else
            setenv("AMP_YAQA_REQUIRE_MASK", "1", 1);
            setenv("AMP_YAQA_MAX_MASK_ELEMS", max_elems, 1);
#endif
            ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * cw = ggml_init(gp);
            ggml_tensor * q = ggml_new_tensor_4d(cw, GGML_TYPE_F32, d, T, NH, 1);
            ggml_tensor * k = ggml_new_tensor_4d(cw, GGML_TYPE_F16, d, KV, 1, 1);
            ggml_tensor * v = ggml_new_tensor_4d(cw, GGML_TYPE_F16, d, KV, 1, 1);
            ggml_tensor * m = ggml_new_tensor_4d(cw, GGML_TYPE_F16, KV, GGML_PAD(T, 64), mask_planes, 1);
            ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, cpu_be);
            std::vector<float> qd((size_t) (d * T * NH)), kd((size_t) (d * KV)), vd((size_t) (d * KV));
            std::mt19937 r2(5u);
            std::normal_distribution<float> n2(0.0f, 0.5f);
            for (float & x : qd) x = n2(r2);
            std::vector<ggml_fp16_t> kh(kd.size()), vh(vd.size()), mh((size_t) (KV * GGML_PAD(T, 64) * mask_planes), ggml_fp32_to_fp16(0.0f));
            for (size_t i = 0; i < kh.size(); ++i) { kh[i] = ggml_fp32_to_fp16(n2(r2)); vh[i] = ggml_fp32_to_fp16(n2(r2)); }
            for (int64_t qi = 0; qi < T; ++qi) for (int64_t kj = qi + 1; kj < KV; ++kj) mh[(size_t) (qi * KV + kj)] = ggml_fp32_to_fp16(-INFINITY); // a real mask, not all zeros
            ggml_backend_tensor_set(q, qd.data(), 0, qd.size() * sizeof(float));
            ggml_backend_tensor_set(k, kh.data(), 0, kh.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(v, vh.data(), 0, vh.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(m, mh.data(), 0, mh.size() * sizeof(ggml_fp16_t));
            ggml_context * cg = ggml_init(gp);
            ggml_tensor * fa = ggml_flash_attn_ext(cg, q, k, v, m, 1.0f / std::sqrt((float) d), 0.0f, 0.0f);
            ggml_cgraph * gf = ggml_new_graph(cg);
            ggml_build_forward_expand(gf, fa);
            std::vector<float> seed((size_t) ggml_nelements(fa), 1.0f);
            ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu_be, nullptr, 1, 256, false, false);
            amp::AmpReverseTape tape; // reads the environment at construction
            tape.set_use_cuda(false);
            tape.set_strict_unhandled(true);
            std::unordered_map<const ggml_tensor *, std::vector<float>> grads;
            std::string berr;
            const bool ok = tape.eval_cgraph_backward(sched, gf, { { fa, seed } }, {}, grads, &berr);
            AMP_CHECK(ok == expect_ok, label);
            if (!expect_ok) AMP_CHECK(berr.find(expect_msg) != std::string::npos, "M5: the refusal names the mask problem");
            ggml_backend_sched_free(sched);
            ggml_backend_buffer_free(bw);
            ggml_free(cg);
            ggml_free(cw);
        };
        run_case("64", false, "M5: strict backward refuses a mask over the capture cap (512 > 64 elements)");
        run_case("100000", true, "M5: the same graph passes when the cap covers the mask");
        run_case("100000", false, "M5: a mask with per-head planes is refused (the backward indexes one plane)", 2, "per-head or per-sequence planes");
#ifdef _WIN32
        _putenv_s("AMP_YAQA_REQUIRE_MASK", "");
        _putenv_s("AMP_YAQA_MAX_MASK_ELEMS", "");
#else
        unsetenv("AMP_YAQA_REQUIRE_MASK");
        unsetenv("AMP_YAQA_MAX_MASK_ELEMS");
#endif
    }

    // 4. External --ple / split inspection + cache-key invalidation tests
    {
        const fs::path tmp_dir = fs::temp_directory_path() / "test_amp_ple_cache";
        std::error_code ec;
        fs::remove_all(tmp_dir, ec);
        fs::create_directories(tmp_dir, ec);

        const fs::path f_base = tmp_dir / "base.gguf";
        const fs::path f_ple  = tmp_dir / "ple.gguf";
        const fs::path f_cal  = tmp_dir / "cal_corpus.txt";

        struct ggml_init_params mp = { 8u * 1024u * 1024u, nullptr, false };
        struct ggml_context * mctx = ggml_init(mp);
        auto make_t = [&](const char * name, int64_t n0, int64_t n1) {
            ggml_tensor * t = (n1 == 1) ? ggml_new_tensor_1d(mctx, GGML_TYPE_F32, n0)
                                        : ggml_new_tensor_2d(mctx, GGML_TYPE_F32, n0, n1);
            ggml_set_name(t, name);
            float * p = reinterpret_cast<float *>(t->data);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = 0.01f * (float) ((i % 7) - 3);
            return t;
        };
        {
            struct gguf_context * gb = gguf_init_empty();
            gguf_set_val_str(gb, "general.architecture", "llama");
            gguf_add_tensor(gb, make_t("token_embd.weight", 64, 32));
            gguf_add_tensor(gb, make_t("blk.0.ffn_down.weight", 64, 64));
            gguf_write_to_file(gb, f_base.string().c_str(), false);
            gguf_free(gb);
        }
        {
            struct gguf_context * gp = gguf_init_empty();
            gguf_set_val_str(gp, "general.architecture", "llama");
            gguf_add_tensor(gp, make_t("per_layer_token_embd.weight", 64, 32));
            gguf_write_to_file(gp, f_ple.string().c_str(), false);
            gguf_free(gp);
        }

        // Case A: base lacks PLE -> both skip=false and skip=true append f_ple!
        amp::AmpModelSource s1, s2;
        std::string ierr;
        AMP_CHECK(amp::amp_inspect_model_sources(f_base.string(), f_ple.string(), s1, &ierr, false) &&
                  s1.split_paths.size() == 2u && s1.tensor_names.count("per_layer_token_embd.weight") > 0u,
                  "amp_inspect_model_sources appends external PLE when missing from base");
        AMP_CHECK(amp::amp_inspect_model_sources(f_base.string(), f_ple.string(), s2, &ierr, true) &&
                  s2.split_paths.size() == 2u,
                  "amp_inspect_model_sources(skip_if_present=true) still appends PLE when missing from base");

        // Case B: quantized student ALREADY contains per_layer_token_embd.weight -> skip=true skips f_ple!
        const fs::path f_merged = tmp_dir / "merged.gguf";
        {
            struct gguf_context * gm = gguf_init_empty();
            gguf_set_val_str(gm, "general.architecture", "llama");
            gguf_add_tensor(gm, make_t("token_embd.weight", 64, 32));
            gguf_add_tensor(gm, make_t("per_layer_token_embd.weight", 64, 32));
            gguf_write_to_file(gm, f_merged.string().c_str(), false);
            gguf_free(gm);
        }
        amp::AmpModelSource s3;
        AMP_CHECK(amp::amp_inspect_model_sources(f_merged.string(), f_ple.string(), s3, &ierr, true) &&
                  s3.split_paths.size() == 1u,
                  "amp_inspect_model_sources(skip_if_present=true) avoids duplicate PLE when merged in student");

        // Cache key invalidation: >64 KiB corpus tail edit + PLE mutation + yaqa_draws change!
        {
            std::string body(72000u, 'A');
            { std::ofstream cof(f_cal, std::ios::binary | std::ios::trunc); cof.write(body.data(), (std::streamsize) body.size()); }
            std::array<uint8_t, 32> msha{}; msha.fill(0x11u);
            std::array<uint8_t, 32> tsha{}; tsha.fill(0x22u);

            amp::AmpCalOptions co1; co1.ple_path = f_ple.string(); co1.calib_text_path = f_cal.string();
            amp::AmpYaqaOptions yo1; yo1.ple_path = f_ple.string(); yo1.calib_text_path = f_cal.string(); yo1.yaqa_draws = 2;
            const std::string c_h1 = amp::amp_compute_cal_cache_hex(msha, co1);
            const std::string y_h1 = amp::amp_compute_yaqa_cache_hex(msha, tsha, yo1);

            // Modify byte 70,000 (> 64 KiB boundary) without changing file size!
            body[70000] = 'Z';
            { std::ofstream cof(f_cal, std::ios::binary | std::ios::trunc); cof.write(body.data(), (std::streamsize) body.size()); }
            const std::string c_h2 = amp::amp_compute_cal_cache_hex(msha, co1);
            const std::string y_h2 = amp::amp_compute_yaqa_cache_hex(msha, tsha, yo1);
            AMP_CHECK(c_h1 != c_h2 && y_h1 != y_h2,
                      "cal and YAQA cache keys invalidate when calibration file tail (>64 KiB) changes at identical size");

            // Change yaqa_draws
            amp::AmpYaqaOptions yo2 = yo1; yo2.yaqa_draws = 1;
            AMP_CHECK(amp::amp_compute_yaqa_cache_hex(msha, tsha, yo2) != y_h2,
                      "YAQA cache key invalidates on yaqa_draws change");

            // Rewrite PLE content -> must invalidate BOTH cal & YAQA cache keys
            ggml_tensor * ple_t = make_t("per_layer_token_embd.weight", 64, 32);
            reinterpret_cast<float *>(ple_t->data)[5] = 42.0f;
            {
                struct gguf_context * gp2 = gguf_init_empty();
                gguf_set_val_str(gp2, "general.architecture", "llama");
                gguf_add_tensor(gp2, ple_t);
                gguf_write_to_file(gp2, f_ple.string().c_str(), false);
                gguf_free(gp2);
            }
            const std::string c_h3 = amp::amp_compute_cal_cache_hex(msha, co1);
            const std::string y_h3 = amp::amp_compute_yaqa_cache_hex(msha, tsha, yo1);
            AMP_CHECK(c_h3 != c_h2 && y_h3 != y_h2,
                      "cal and YAQA cache keys invalidate when external PLE tensor bytes change");
        }

        ggml_free(mctx);
        fs::remove_all(tmp_dir, ec);
    }

    ggml_backend_free(cpu_be);
    printf("  [PASS] test_tape_strided_moe_and_op_adjoint_fd (strided argsort_top_k + FD HC/Qwen4/MoE + strict allowlist + PLE/cache keys)\n");
}

static void test_v10_sprint1_alloc_corpus_and_kld_cli(const std::string & self_exe) {
    // 1. Empirical distortion curve: role-aware gamma prioritizes residual/down/output over gate/up at equal probe
    {
        std::vector<amp::AmpAllocTensorInfo> ts;
        std::vector<amp::AmpProbeRecord> ps;
        auto add_t = [&](const std::string & nm, int64_t K, int64_t M, int64_t E, double dkld) {
            amp::AmpAllocTensorInfo ti;
            ti.name = nm; ti.ne[0] = K; ti.ne[1] = M; ti.ne[2] = E; ti.ne[3] = 1;
            ti.src_type = GGML_TYPE_BF16; ti.layer_idx = amp::amp_parse_layer_idx(nm);
            ti.role_flags = amp::amp_classify_tensor_role(nm, K, M, E);
            ti.is_moe_3d = (E > 1 && nm.find("_exps") != std::string::npos);
            ti.is_linear = true; ti.observed = true;
            ts.push_back(ti);
            if (dkld > 0.0) {
                amp::AmpProbeRecord pr;
                pr.tensor_name = nm; pr.delta_kld = dkld; pr.probe_rel_mse = 0.015;
                pr.layer_idx = ti.layer_idx; pr.is_measured = 1u;
                ps.push_back(pr);
            }
        };
        add_t("token_embd.weight", 1024, 4096, 1, 0.0);
        add_t("output.weight",     1024, 4096, 1, 0.02);
        for (int L = 0; L < 10; ++L) {
            const std::string p = "blk." + std::to_string(L) + ".";
            add_t(p + "ffn_gate_inp.weight", 1024, 8, 1, 0.0);
            if (L % 2 == 0) {
                add_t(p + "attn_qkv.weight",  1024, 1024, 1, 0.004);
                add_t(p + "attn_gate.weight", 1024, 1024, 1, 0.004);
                add_t(p + "ssm_out.weight",   1024, 1024, 1, 0.005);
            } else {
                add_t(p + "attn_q.weight",      1024, 1024, 1, 0.004);
                add_t(p + "attn_output.weight", 1024, 1024, 1, 0.005);
            }
            add_t(p + "ffn_down_shexp.weight", 1024, 1024, 1, 0.004);
            add_t(p + "ffn_gate_exps.weight",  1024, 512, 8, 0.004);
            add_t(p + "ffn_up_exps.weight",    1024, 512, 8, 0.004);
            add_t(p + "ffn_down_exps.weight",  512, 1024, 8, 0.004);
        }

        amp::AmpAllocOptions o_emp;
        o_emp.target_bpw = 3.05; o_emp.n_layers_total = 10;
        o_emp.protect_early = false; o_emp.protect_final = false; o_emp.protect_agentic = false;
        const auto r_emp = amp::amp_allocate_mixed_precision(ts, nullptr, &ps, o_emp);
        AMP_CHECK(r_emp.ok &&
                  amp::amp_format_eff_bpw(r_emp.target_types.at("blk.5.ffn_down_exps.weight")) >=
                  amp::amp_format_eff_bpw(r_emp.target_types.at("blk.5.ffn_gate_exps.weight")),
                  "empirical curve gives equal-probe ffn_down_exps >= ffn_gate_exps at ~3 bpw");

        amp::AmpAllocOptions o_34;
        o_34.target_bpw = 3.4; o_34.n_layers_total = 10; o_34.protect_agentic = true;
        const auto r_34 = amp::amp_allocate_mixed_precision(ts, nullptr, &ps, o_34);
        AMP_CHECK(r_34.ok &&
                  amp::amp_format_eff_bpw(r_34.target_types.at("blk.4.ssm_out.weight")) >= 5.0 &&
                  amp::amp_format_eff_bpw(r_34.target_types.at("blk.4.attn_qkv.weight")) >= 5.0 &&
                  amp::amp_format_eff_bpw(r_34.target_types.at("blk.5.attn_q.weight")) >= 5.0 &&
                  amp::amp_format_eff_bpw(r_34.target_types.at("blk.5.ffn_down_shexp.weight")) >= 5.0 &&
                  amp::amp_format_eff_bpw(r_34.target_types.at("output.weight")) >= 6.5,
                  "agentic-protect >=5.0 on GDN/QSA/shared-exp at 3.4 bpw & output.weight >=6.5 at [3.2,4.5)");

        amp::AmpAllocOptions o_45 = o_34;
        o_45.target_bpw = 4.6;
        const auto r_45 = amp::amp_allocate_mixed_precision(ts, nullptr, &ps, o_45);
        AMP_CHECK(r_45.ok &&
                  r_45.target_types.at("output.weight") == GGML_TYPE_AI8H &&
                  amp::amp_format_eff_bpw(r_45.target_types.at("blk.4.ssm_out.weight")) >= 6.5 &&
                  amp::amp_format_eff_bpw(r_45.target_types.at("blk.5.ffn_down_shexp.weight")) >= 6.5,
                  "output.weight reaches AI8H at >=4.5 bpw without --always-on-ai8h & GDN/shared-exp >=6.5");
    }

    // 2. Document splitter + --probe-file cache invalidation + n_p90==0 diag
    {
        const std::string mixed_docs = "doc1 alpha\n\n\ndoc2 beta<|endoftext|>doc3 gamma";
        const auto s_docs = amp::amp_split_calib_text_docs(mixed_docs);
        AMP_CHECK(s_docs.size() == 3u && s_docs[1] == "doc2 beta",
                  "amp_split_calib_text_docs splits <|endoftext|> and \\n\\n\\n cleanly");

        std::string para_blob;
        for (int p = 0; p < 16; ++p) para_blob += std::string(1200u, (char) ('a' + (p % 10))) + "\n\n";
        const auto p_docs = amp::amp_split_calib_text_docs(para_blob);
        AMP_CHECK(p_docs.size() >= 3u, "amp_split_calib_text_docs falls back to paragraph grouping when explicit markers < 8");

        const char * env_cal = std::getenv("AMP_TEST_CALIB_FILE");
        if (env_cal && env_cal[0]) {
            const fs::path real_4m(env_cal);
            if (fs::exists(real_4m)) {
                std::ifstream cf(real_4m, std::ios::binary);
                std::string body((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
                const auto rdocs = amp::amp_split_calib_text_docs(body);
                size_t n_long = 0;
                for (const auto & d : rdocs) if (d.size() >= 60000u) ++n_long;
                AMP_CHECK(rdocs.size() > 3000u && n_long >= 4u,
                          "optional external calib file splits into >3000 docs while keeping >=4 long spans intact");
            }
        }

        const fs::path pdir = fs::temp_directory_path() / "test_amp_probe_cache";
        std::error_code ec;
        fs::remove_all(pdir, ec);
        fs::create_directories(pdir, ec);
        const fs::path pfile = pdir / "probe.txt";
        std::string pbody(70000u, 'P');
        { std::ofstream pf(pfile, std::ios::binary | std::ios::trunc); pf.write(pbody.data(), (std::streamsize) pbody.size()); }
        std::array<uint8_t, 32> msha{}; msha.fill(0x33u);
        amp::AmpCalOptions co; co.probe_text_path = pfile.string();
        const std::string h1 = amp::amp_compute_cal_cache_hex(msha, co);
        pbody[69000] = 'Q';
        { std::ofstream pf(pfile, std::ios::binary | std::ios::trunc); pf.write(pbody.data(), (std::streamsize) pbody.size()); }
        const std::string h2 = amp::amp_compute_cal_cache_hex(msha, co);
        AMP_CHECK(h1 != h2, "cal cache key invalidates when --probe-file tail mutates at identical size");
        fs::remove_all(pdir, ec);

        const auto diag0 = amp::amp_compute_kld_diag({ 0.01, 0.02 }, { 0.4f, 0.6f }, { 1u, 1u });
        AMP_CHECK(diag0.n_p90 == 0u && diag0.n_p90_flips == 0u && diag0.flip_p90_rate == 0.0,
                  "amp_compute_kld_diag handles n_p90==0 cleanly");
    }

    // 3. End-to-end CPU llama-kld-depth smoke verifying exact base_margin CSV column & flip_p90% N/A print
    const fs::path bin_dir = fs::path(self_exe).parent_path();
    fs::path kd_exe = bin_dir / "llama-kld-depth";
    fs::path cal_exe = bin_dir / "llama-amp-cal";
#if defined(_WIN32)
    kd_exe = bin_dir / "llama-kld-depth.exe";
    cal_exe = bin_dir / "llama-amp-cal.exe";
#endif
    if (fs::exists(kd_exe)) {
        const fs::path kdir = fs::temp_directory_path() / "test_kld_depth_cpu_v10";
        std::error_code ec;
        fs::remove_all(kdir, ec);
        fs::create_directories(kdir, ec);
        const fs::path tiny_m = kdir / "tiny_llama.gguf";

        const int64_t D = 32, FF = 64, V = 259;
        struct ggml_init_params mp = { 16u * 1024u * 1024u, nullptr, false };
        struct ggml_context * mctx = ggml_init(mp);
        std::mt19937 rng(2026u);
        std::normal_distribution<float> nd(0.0f, 0.02f);
        auto mk = [&](const char * nm, int64_t ne0, int64_t ne1) {
            ggml_tensor * t = (ne1 == 1) ? ggml_new_tensor_1d(mctx, GGML_TYPE_F32, ne0)
                                         : ggml_new_tensor_2d(mctx, GGML_TYPE_F32, ne0, ne1);
            ggml_set_name(t, nm);
            float * p = reinterpret_cast<float *>(t->data);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = (ne1 == 1) ? 1.0f : nd(rng);
            return t;
        };
        struct gguf_context * gf = gguf_init_empty();
        gguf_set_val_str(gf, "general.architecture", "llama");
        gguf_set_val_u32(gf, "general.file_type", LLAMA_FTYPE_ALL_F32);
        gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
        gguf_set_val_u32(gf, "llama.context_length", 64u);
        gguf_set_val_u32(gf, "llama.embedding_length", (uint32_t) D);
        gguf_set_val_u32(gf, "llama.feed_forward_length", (uint32_t) FF);
        gguf_set_val_u32(gf, "llama.block_count", 1u);
        gguf_set_val_u32(gf, "llama.attention.head_count", 2u);
        gguf_set_val_u32(gf, "llama.attention.head_count_kv", 2u);
        gguf_set_val_u32(gf, "llama.rope.dimension_count", 16u);
        gguf_set_val_f32(gf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);

        std::vector<std::string> tok_strs = { "<unk>", "<s>", "</s>" };
        std::vector<int32_t> tok_types = { 2, 3, 3 };
        for (int b = 0; b < 256; ++b) {
            char bn[16];
            snprintf(bn, sizeof(bn), "<0x%02X>", b);
            tok_strs.push_back(bn);
            tok_types.push_back(6);
        }
        std::vector<const char *> tok_c;
        for (const auto & s : tok_strs) tok_c.push_back(s.c_str());
        std::vector<float> tscores(tok_strs.size(), 0.0f);
        gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tok_c.data(), tok_c.size());
        gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), tok_types.size());
        gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tscores.data(), tscores.size());
        gguf_set_val_u32(gf, "tokenizer.ggml.unknown_token_id", 0u);
        gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1u);
        gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2u);
        gguf_set_val_bool(gf, "tokenizer.ggml.add_bos_token", true);

        gguf_add_tensor(gf, mk("token_embd.weight", D, V));
        gguf_add_tensor(gf, mk("output_norm.weight", D, 1));
        gguf_add_tensor(gf, mk("output.weight", D, V));
        gguf_add_tensor(gf, mk("blk.0.attn_norm.weight", D, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_q.weight", D, D));
        gguf_add_tensor(gf, mk("blk.0.attn_k.weight", D, D));
        gguf_add_tensor(gf, mk("blk.0.attn_v.weight", D, D));
        gguf_add_tensor(gf, mk("blk.0.attn_output.weight", D, D));
        gguf_add_tensor(gf, mk("blk.0.ffn_norm.weight", D, 1));
        gguf_add_tensor(gf, mk("blk.0.ffn_gate.weight", D, FF));
        gguf_add_tensor(gf, mk("blk.0.ffn_up.weight", D, FF));
        gguf_add_tensor(gf, mk("blk.0.ffn_down.weight", FF, D));
        gguf_write_to_file(gf, tiny_m.string().c_str(), false);
        gguf_free(gf);
        ggml_free(mctx);

        const fs::path kbase = kdir / "base.kld2";
        const fs::path kcsv  = kdir / "out.csv";
        const fs::path klog  = kdir / "read.log";
        auto read_str = [](const fs::path & p) -> std::string {
            std::ifstream ifs(p);
            return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        };
#if !defined(_WIN32)
        const std::string common_args = " -m \"" + tiny_m.string() + "\" -ngl 0 -c 64 -b 32 -ub 32 -p \"abcdefghij klmnop qrstuv wxyz\"";
        const int rbw = run_cmd(("KLD_MODE=write KLD_BASE=\"" + kbase.string() + "\" KLD_FULL_VOCAB=1 KLD_CONTRACT=unit_v10 KLD_STRIDE=2 \"" +
                                     kd_exe.string() + "\"" + common_args + " > \"" + (kdir / "write.log").string() + "\" 2>&1").c_str());
        const int rbr = run_cmd(("KLD_MODE=read KLD_BASE=\"" + kbase.string() + "\" KLD_OUT=\"" + kcsv.string() +
                                     "\" KLD_FULL_VOCAB=1 KLD_CONTRACT=unit_v10 KLD_STRIDE=2 KLD_FLIP_DIAG=1 \"" +
                                     kd_exe.string() + "\"" + common_args + " > \"" + klog.string() + "\" 2>&1").c_str());
        const std::string csv_txt = read_str(kcsv);
        const std::string log_txt = read_str(klog);
        AMP_CHECK(rbw == 0 && rbr == 0 &&
                  csv_txt.find(",base_p_top,flip_p90,base_margin") != std::string::npos &&
                  log_txt.find(" N/A ") != std::string::npos,
                  "CPU llama-kld-depth emits base_margin CSV column and N/A for flip_p90% when n_p90==0");

        if (fs::exists(cal_exe)) {
            const int rch = run_cmd(("\"" + cal_exe.string() + "\" --help > \"" + (kdir / "calh.txt").string() + "\" 2>&1").c_str());
            AMP_CHECK(rch == 0 && read_str(kdir / "calh.txt").find("--probe-file") != std::string::npos,
                      "llama-amp-cal --help advertises --probe-file");
        }
#endif
        fs::remove_all(kdir, ec);
    }

    printf("  [PASS] test_v10_sprint1_alloc_corpus_and_kld_cli (empirical curve + agentic>=3.0 + splitter + kld-depth base_margin/N/A)\n");
}

static void test_sprint1_p0_p1_p2_remediations(const std::string & self_exe) {
    const fs::path work = fs::temp_directory_path() / "test_amp_sprint1_remed";
    std::error_code ec;
    {
        std::vector<float> dummy_w(32u * 256u, 0.1f);
        const size_t nb2p = amp::amp_exact_tensor_nbytes(GGML_TYPE_AIT2P_U, 256, 32, 1);
        std::vector<uint8_t> out2p(nb2p, 0u);
        ai4_v3_encode_opts eo2p;
        AMP_CHECK(nb2p == ai4_v3_tensor_nbytes(GGML_TYPE_AIT2_U, 32, 256) &&
                  !ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIT2P_U, dummy_w.data(), 32, 256, nullptr, nullptr, eo2p, out2p.data(), nb2p),
                  "ai4_v3_cpu_encode_tensor_ex returns false cleanly on decode-only slab type AIT2P_U without aborting");
    }

    fs::remove_all(work, ec);
    fs::create_directories(work, ec);

    // 1. Direct P1-1: Sparse sampler Fisher draws multiply by 1/T (T=0.5 & T=2.0 FD + exact 50/50 analytic check)
    {
        std::vector<float> fifty = { 0.0f, 0.0f, -100.0f, -100.0f };
        std::vector<float> gz(8u, 0.0f);
        for (int s = 0; s < 64; ++s) {
            amp::amp_yaqa_sample_fisher_grad_sparse(
                fifty.data(), 4, amp::AMP_YAQA_TARGET_SAMPLER20, 50, 0.5, 1.0, 0.0, 2, 0x7000ULL + (uint64_t) s, gz.data());
            const double f00 = 0.5 * ((double) gz[0] * (double) gz[0] + (double) gz[4] * (double) gz[4]);
            AMP_CHECK(std::fabs(f00 - 1.0) < 1e-5, "50/50 2-logit token at T=0.5 yields exact diagonal Fisher F00=1.0");
        }

        // Exact FD verification of temperature-scaled score function gz = d/dz [-log p_T(y; z)] for T=0.5 & T=2.0
        std::vector<float> z_base = { 1.4f, 0.9f, 0.2f, -0.5f, -1.2f, -2.0f };
        std::vector<float> dir    = { 0.3f, -0.5f, 0.7f, -0.2f, 0.4f, -0.6f };
        for (double temp : { 0.5, 2.0 }) {
            for (int seed_i = 0; seed_i < 6; ++seed_i) {
                std::vector<float> gz_sp(6u, 0.0f);
                const uint64_t sd = 0x991100ULL + (uint64_t) seed_i;
                amp::amp_yaqa_sample_fisher_grad_sparse(
                    z_base.data(), 6, amp::AMP_YAQA_TARGET_SAMPLER20, 20, temp, 1.0, 0.0, 1, sd, gz_sp.data());
                // Recover drawn index y where gz[y] = p[y]/T - 1/T < 0 while other gz[i] >= 0
                int drawn_y = -1;
                for (int i = 0; i < 6; ++i) {
                    if (gz_sp[(size_t) i] < -1e-4f) { drawn_y = i; break; }
                }
                AMP_CHECK(drawn_y >= 0, "sparse Fisher recovered sampled class index");
                auto eval_nll_temp = [&](double eps) -> double {
                    double mx = -1e30;
                    std::vector<double> sc(6u);
                    for (int i = 0; i < 6; ++i) {
                        sc[(size_t) i] = ((double) z_base[(size_t) i] + eps * (double) dir[(size_t) i]) / temp;
                        if (sc[(size_t) i] > mx) mx = sc[(size_t) i];
                    }
                    double se = 0.0;
                    for (double v : sc) se += std::exp(v - mx);
                    return (mx + std::log(se)) - sc[(size_t) drawn_y];
                };
                const double fd = (eval_nll_temp(1e-4) - eval_nll_temp(-1e-4)) / 2e-4;
                double dot = 0.0;
                for (int i = 0; i < 6; ++i) dot += (double) gz_sp[(size_t) i] * (double) dir[(size_t) i];
                AMP_CHECK(std::fabs(dot - fd) < 1e-3, "sparse Fisher temperature-scaled gradient matches finite difference");
            }
        }
    }

    // 2. Direct P1-2 & P0-3: seq-level counterexample (x=[1,1], g=[1,-1]) & exact empirical raw_trace c^2 scaling
    {
        const int64_t T = 2, M = 2, K = 2;
        std::vector<float> X = { 1.0f, 0.0f, 1.0f, 0.0f };
        std::vector<float> G = { 1.0f, 0.0f, -1.0f, 0.0f };
        std::vector<double> A_seq_f(4u, 0.0), A_seq_d(2u, 0.0), A_tok_d(2u, 0.0);
        double tr_seq_f = 0.0, tr_seq_d = 0.0, tr_tok_d = 0.0;
        AMP_CHECK(amp::amp_kron_seq_pass0_full_cpu(G.data(), T, M, X.data(), K, A_seq_f.data(), &tr_seq_f), "seq full pass0 ok");
        AMP_CHECK(amp::amp_kron_accumulate_diag_cpu(G.data(), T, M, X.data(), K, nullptr, nullptr, nullptr, false,
                                                    amp::AMP_YAQA_SEQ, A_seq_d.data(), nullptr, &tr_seq_d, 1), "seq diag pass0 ok");
        AMP_CHECK(amp::amp_kron_accumulate_diag_cpu(G.data(), T, M, X.data(), K, nullptr, nullptr, nullptr, false,
                                                    amp::AMP_YAQA_TOKEN, A_tok_d.data(), nullptr, &tr_tok_d, 1), "tok diag pass0 ok");
        AMP_CHECK(std::fabs(A_seq_f[0]) < 1e-12 && std::fabs(A_seq_d[0]) < 1e-12 && std::fabs(tr_seq_d) < 1e-12,
                  "AMP_YAQA_SEQ counterexample x=[1,1],g=[1,-1] gives exact zero seq Fisher");
        AMP_CHECK(std::fabs(A_tok_d[0] - 2.0) < 1e-12 && std::fabs(tr_tok_d - 2.0) < 1e-12,
                  "AMP_YAQA_TOKEN preserves token-level sum");

        // P0-3 quadratic scaling unit check: x=2, g=1 across M=K=2 -> ||g||^2 ||x||^2 / (M*K*T) == 4.0 (2 -> 20 => 100x)
        std::vector<float> X2 = { 2.0f, 2.0f, 2.0f, 2.0f }, G1 = { 1.0f, 1.0f, 1.0f, 1.0f };
        std::vector<float> X20 = { 20.0f, 20.0f, 20.0f, 20.0f };
        std::vector<double> A_tmp(2u, 0.0);
        double emp2 = 0.0, emp20 = 0.0;
        amp::amp_kron_accumulate_diag_cpu(G1.data(), T, M, X2.data(), K, nullptr, nullptr, nullptr, false,
                                          amp::AMP_YAQA_TOKEN, A_tmp.data(), nullptr, &emp2, 1);
        amp::amp_kron_accumulate_diag_cpu(G1.data(), T, M, X20.data(), K, nullptr, nullptr, nullptr, false,
                                          amp::AMP_YAQA_TOKEN, A_tmp.data(), nullptr, &emp20, 1);
        const double raw_2  = emp2  / (double) (T * M * K);
        const double raw_20 = emp20 / (double) (T * M * K);
        AMP_CHECK(std::fabs(raw_2 - 4.0) < 1e-12 && std::fabs(raw_20 - 400.0) < 1e-9,
                  "empirical raw_trace equals exact E[||g||^2 ||x||^2]/(M*K) and scales quadratically");
    }

    // 3. Direct P1-3: Routing frequency normalizes by total routing hits even when Fisher energy is zero
    {
        std::vector<double> A_acc = { 2.0, 2.0, 0.0, 0.0 };
        std::vector<uint64_t> hits = { 80u, 20u };
        std::vector<float> out_em, ex_tr, ex_fr;
        amp::amp_yaqa_finalize_moe_diag_rows(2, 2, A_acc, hits, out_em, false, 0.0, 1, &ex_tr, &ex_fr);
        AMP_CHECK(ex_fr.size() == 2u && std::fabs(ex_fr[0] - 0.8f) < 1e-6f && std::fabs(ex_fr[1] - 0.2f) < 1e-6f &&
                  (ex_fr[0] + ex_fr[1]) <= 1.0001f,
                  "routing frequency uses total routing hits (sum <= 1.0) even with zero Fisher energy on expert 1");
    }

    // 4. Direct P1-6: amp_fold rejects FP16 overflow and nonzero-to-zero underflow cleanly
    {
        const fs::path f_fold = work / "bad_fold.gguf";
        struct ggml_init_params mp = { 16u * 1024u * 1024u, nullptr, false };
        struct ggml_context * ctx = ggml_init(mp);
        ggml_tensor * t_hn = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 128);
        ggml_set_name(t_hn, "blk.0.ssm_norm.weight");
        ggml_fp16_t * hnp = reinterpret_cast<ggml_fp16_t *>(t_hn->data);
        for (int i = 0; i < 128; ++i) hnp[i] = ggml_fp32_to_fp16(45000.0f);
        ggml_tensor * t_so = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 32);
        ggml_set_name(t_so, "blk.0.ssm_out.weight");
        float * sop = reinterpret_cast<float *>(t_so->data);
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 256; ++c)
                sop[r * 256 + c] = 0.01f * ((c % 128 < 4) ? 20.0f : 1.0f);

        ggml_tensor * t_pn = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 128);
        ggml_set_name(t_pn, "blk.0.attn_norm.weight");
        ggml_fp16_t * pnp = reinterpret_cast<ggml_fp16_t *>(t_pn->data);
        for (int i = 0; i < 128; ++i) pnp[i] = ggml_fp32_to_fp16(6e-8f); // min nonzero F16 subnormal -> p_min=0.1 underflows to 0!
        ggml_tensor * t_aq = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 32);
        ggml_set_name(t_aq, "blk.0.attn_q.weight");
        float * aqp = reinterpret_cast<float *>(t_aq->data);
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 128; ++c)
                aqp[r * 128 + c] = (c < 64) ? 20.0f : 0.002f;

        struct gguf_context * gf = gguf_init_empty();
        gguf_set_val_str(gf, "general.architecture", "qwen35");
        gguf_add_tensor(gf, t_hn);
        gguf_add_tensor(gf, t_so);
        gguf_add_tensor(gf, t_pn);
        gguf_add_tensor(gf, t_aq);
        gguf_write_to_file(gf, f_fold.string().c_str(), false);
        gguf_free(gf);
        ggml_free(ctx);

        struct ggml_context * g_in = nullptr;
        struct gguf_init_params gp = { true, &g_in };
        struct gguf_context * gf_in = gguf_init_from_file(f_fold.string().c_str(), gp);
        AMP_CHECK(gf_in && g_in, "open bad_fold.gguf ok");
        amp::AmpTopology topo;
        topo.head_norm_folds.push_back({ "blk.0.ssm_norm.weight", "blk.0.ssm_out.weight", 128 });
        topo.pis_groups.push_back({ "blk.0.attn_norm.weight", { "blk.0.attn_q.weight" } });
        std::unordered_map<std::string, ggml_type> tt = {
            { "blk.0.ssm_out.weight", GGML_TYPE_AIT4_U2_512 },
            { "blk.0.attn_q.weight",  GGML_TYPE_AIT4_U },
        };
        amp::AmpFoldPlan fplan;
        std::string ferr;
        AMP_CHECK(amp::amp_compute_fold_plan(f_fold.string(), gf_in, g_in, nullptr, topo, tt, amp::AmpFoldOptions{}, fplan, &ferr),
                  "amp_compute_fold_plan completes safely");
        AMP_CHECK(fplan.n_head_norm_folded == 0u && fplan.n_pis_folded == 0u,
                  "amp_fold rejects BOTH FP16 overflow on head-norm AND nonzero-to-zero underflow on PIS");
        gguf_free(gf_in);
        ggml_free(g_in);
    }

    // 5. Direct P1-8, P1-10, P1-13, P2 shared-exp gamma
    {
        // P1-8: Single 20K doc yields 1 sequence of length 20K (never wraps to 100K!); 3x30K docs join once via sep_tok
        std::vector<std::vector<llama_token>> single_20k = { std::vector<llama_token>(20000u, 7) };
        const auto pk1 = amp::amp_pack_deep_context_sequences(single_20k, 100000u, 2, nullptr, 0u);
        AMP_CHECK(pk1.size() == 1u && pk1[0].size() == 20000u,
                  "amp_pack_deep_context_sequences never wraps a single 20K doc into 100K");

        std::vector<std::vector<llama_token>> three_30k = {
            std::vector<llama_token>(30000u, 11),
            std::vector<llama_token>(30000u, 12),
            std::vector<llama_token>(30000u, 13),
        };
        const auto pk3 = amp::amp_pack_deep_context_sequences(three_30k, 100000u, 2, nullptr, 0u);
        AMP_CHECK(pk3.size() == 1u && pk3[0].size() == 90002u && pk3[0][30000] == 2 && pk3[0][60001] == 2,
                  "amp_pack_deep_context_sequences joins distinct docs once with sep_tok without repeating");

        // P1-10: 16 x 256 chunks with max_pos_budget=100 yields total_positions <= 100 (NOT 112!), and 600 chunks <= 512!
        std::vector<size_t> c16(16u);
        for (size_t i = 0; i < 16u; ++i) c16[i] = i * 256u;
        const auto sc100 = amp::amp_plan_probe_schedule(c16, 256, 4096u, 1, 100);
        int64_t sum100 = 0;
        for (const auto & v : sc100.chunk_positions) sum100 += (int64_t) v.size();
        AMP_CHECK(sc100.total_positions == sum100 && sc100.total_positions > 0 && sc100.total_positions <= 100,
                  "amp_plan_probe_schedule enforces hard quota <= 100 across 16x256 chunks");

        std::vector<size_t> c600(600u);
        for (size_t i = 0; i < 600u; ++i) c600[i] = i * 256u;
        const auto sc512 = amp::amp_plan_probe_schedule(c600, 256, 600u * 256u, 1, 512);
        AMP_CHECK(sc512.total_positions <= 512 && sc512.chunk_starts.size() <= 512u,
                  "amp_plan_probe_schedule reduces chunk count when > 512 chunks so total <= 512");

        // P1-13: .ampcal v3 separates raw_expert_counts from Kish n_eff expert_counts
        const fs::path f_cal_v3 = work / "v3_counts.ampcal";
        amp::AmpCalMetadata meta;
        meta.arch = "qwen3moe"; meta.model_file_size = 1024; meta.n_tokens_cal = 1000; meta.n_layers = 1;
        amp::AmpTensorRecord tr;
        tr.name = "blk.0.ffn_down_exps.weight"; tr.ne[0] = 32; tr.ne[1] = 32; tr.ne[2] = 2; tr.ne[3] = 1;
        tr.layer_idx = 0; tr.hess_group_id = 0; tr.is_moe_3d = 1;
        meta.topology.tensors = { tr };
        amp::AmpHessGroupData g;
        g.group_id = 0; g.rep_name = tr.name; g.K = 32; g.n_experts = 2; g.kind = amp::AMP_HESS_DIAG_ONLY;
        g.diag_f64.assign(64u, 1.0);
        g.expert_counts     = { 74u, 80u };  // Kish n_eff
        g.raw_expert_counts = { 100u, 80u }; // Raw routing counts (expert 0 hotter in routing!)
        amp::AmpCalWriter w;
        std::string ioerr;
        AMP_CHECK(w.open(f_cal_v3.string(), meta, &ioerr) && w.write_hess_group(g, &ioerr) && w.finalize(meta, &ioerr),
                  "write .ampcal v3 with raw_expert_counts ok");
        amp::AmpCalReader r;
        amp::AmpHessGroupData rg;
        AMP_CHECK(r.open(f_cal_v3.string(), &ioerr) && r.version() == amp::AMPCAL_VERSION &&
                  r.load_hess_group(0u, rg, &ioerr), "read .ampcal v3 ok");
        AMP_CHECK(rg.expert_counts.size() == 2u && rg.expert_counts[0] == 74u && rg.expert_counts[1] == 80u &&
                  rg.raw_expert_counts.size() == 2u && rg.raw_expert_counts[0] == 100u && rg.raw_expert_counts[1] == 80u,
                  "P1-13 .ampcal v3 preserves raw routing popularity (100>80) separately from Kish n_eff (74<80)");

        // P2: Shared expert role exponent gamma == 1.00 across gate/up/down_shexp
        auto mk_ti = [&](const char * nm) {
            amp::AmpAllocTensorInfo t;
            t.name = nm;
            t.ne[0] = 128; t.ne[1] = 128; t.ne[2] = (std::string(nm).find("_exps") != std::string::npos) ? 4 : 1; t.ne[3] = 1;
            t.role_flags = amp::amp_classify_tensor_role(nm, t.ne[0], t.ne[1], t.ne[2]);
            return t;
        };
        AMP_CHECK(std::fabs(amp::amp_mckp_role_gamma(mk_ti("blk.0.ffn_gate_shexp.weight")) - 1.00) < 1e-9 &&
                  std::fabs(amp::amp_mckp_role_gamma(mk_ti("blk.0.ffn_up_shexp.weight"))   - 1.00) < 1e-9 &&
                  std::fabs(amp::amp_mckp_role_gamma(mk_ti("blk.0.ffn_down_shexp.weight")) - 1.00) < 1e-9 &&
                  std::fabs(amp::amp_mckp_role_gamma(mk_ti("blk.0.ffn_down_exps.weight"))  - 1.12) < 1e-9 &&
                  std::fabs(amp::amp_mckp_role_gamma(mk_ti("blk.0.ffn_gate_exps.weight"))  - 0.88) < 1e-9 &&
                  std::fabs(amp::amp_mckp_role_gamma(mk_ti("blk.0.ffn_up_exps.weight"))    - 0.88) < 1e-9,
                  "shared-expert role_gamma is 1.00 on all 3 _shexp projections while _exps retains 1.12/0.88");
    }

    // 6. Real tiny qwen3moe E2E regressions:
    // P0-3 (raw_trace B_cal invariance & keep_cal_b parity)
    // P0-4 (ffn_down_exps basis permutation keeps expert 1 invariant & emits A-only under coupled-ALS)
    // P0-5 (capture_tensor_f32 >16.77M, missing Y_ex explicit failure, & 3D MoE KL-polish scale counts)
    // P1-3b (read-only --ple untouched during KL polish)
    // P1-2 (real MoE/dense AMP_YAQA_SEQ run)
    // P1-7 (8 MiB mid-file --ple byte edit invalidates cal/yaqa hashes & rejects stale .ampcal/.ampyaqa)
    // P1-9 (<|endoftext|> delimiter preserved identically to common_tokenize)
    {
        const int64_t D = 1024, M_q = 2048, M_kv = 128, FF = 1024, E = 2, V = 260;
        const fs::path f_moe_a   = work / "tiny_moe_a.gguf";
        const fs::path f_moe_b   = work / "tiny_moe_b.gguf";
        const fs::path f_ple_big = work / "ple_16m.gguf";
        const fs::path f_cal_txt = work / "tiny_cal.txt";

        std::normal_distribution<float> nd(0.0f, 0.04f);

        auto write_tiny_moe = [&](const fs::path & path, bool perm_exp0) {
            struct ggml_init_params mp = { 96u * 1024u * 1024u, nullptr, false };
            struct ggml_context * ctx = ggml_init(mp);
            std::mt19937 lrng(20261225u);
            auto mk123 = [&](const char * nm, int64_t n0, int64_t n1, int64_t n2) {
                ggml_tensor * t = (n2 > 1) ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2)
                                           : ((n1 > 1) ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1)
                                                       : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0));
                ggml_set_name(t, nm);
                float * p = reinterpret_cast<float *>(t->data);
                const int64_t nel = ggml_nelements(t);
                for (int64_t i = 0; i < nel; ++i) p[i] = (n1 == 1 && n2 == 1) ? 1.0f : nd(lrng);
                if (perm_exp0 && n2 == E) {
                    const std::string sn(nm);
                    if (sn.find("ffn_gate_exps") != std::string::npos || sn.find("ffn_up_exps") != std::string::npos) {
                        // Reverse rows [0..n1-1] of expert 0 only
                        std::vector<float> e0(p, p + n0 * n1);
                        for (int64_t r = 0; r < n1; ++r) {
                            std::memcpy(p + r * n0, e0.data() + (n1 - 1 - r) * n0, (size_t) n0 * sizeof(float));
                        }
                    } else if (sn.find("ffn_down_exps") != std::string::npos) {
                        // Reverse cols [0..n0-1] of expert 0 only (preserves exact forward network function!)
                        for (int64_t r = 0; r < n1; ++r) {
                            float * row = p + r * n0;
                            std::reverse(row, row + n0);
                        }
                    }
                }
                return t;
            };
            struct gguf_context * gf = gguf_init_empty();
            gguf_set_val_str(gf, "general.architecture", "qwen3moe");
            gguf_set_val_u32(gf, "general.file_type", LLAMA_FTYPE_ALL_F32);
            gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
            gguf_set_val_u32(gf, "qwen3moe.context_length", 512u);
            gguf_set_val_u32(gf, "qwen3moe.embedding_length", (uint32_t) D);
            gguf_set_val_u32(gf, "qwen3moe.feed_forward_length", (uint32_t) FF);
            gguf_set_val_u32(gf, "qwen3moe.expert_feed_forward_length", (uint32_t) FF);
            gguf_set_val_u32(gf, "qwen3moe.block_count", 1u);
            gguf_set_val_u32(gf, "qwen3moe.attention.head_count", 32u);
            gguf_set_val_u32(gf, "qwen3moe.attention.head_count_kv", 2u);
            gguf_set_val_u32(gf, "qwen3moe.attention.key_length", 64u);
            gguf_set_val_u32(gf, "qwen3moe.attention.value_length", 64u);
            gguf_set_val_u32(gf, "qwen3moe.rope.dimension_count", 64u);
            gguf_set_val_f32(gf, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-5f);
            gguf_set_val_u32(gf, "qwen3moe.expert_count", (uint32_t) E);
            gguf_set_val_u32(gf, "qwen3moe.expert_used_count", 1u);

            std::vector<std::string> toks = { "<unk>", "<s>", "</s>", "<|endoftext|>" };
            std::vector<int32_t> ttypes = { 2, 3, 3, 3 };
            for (int b = 0; b < 256; ++b) {
                char bn[16];
                std::snprintf(bn, sizeof(bn), "<0x%02X>", b);
                toks.emplace_back(bn);
                ttypes.push_back(6);
            }
            std::vector<const char *> tc;
            for (const auto & s : toks) tc.push_back(s.c_str());
            std::vector<float> tscores(toks.size(), 0.0f);
            gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tc.data(), tc.size());
            gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), ttypes.size());
            gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tscores.data(), tscores.size());
            gguf_set_val_u32(gf, "tokenizer.ggml.unknown_token_id", 0u);
            gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1u);
            gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2u);
            gguf_set_val_bool(gf, "tokenizer.ggml.add_bos_token", true);

            gguf_add_tensor(gf, mk123("token_embd.weight", D, V, 1));
            gguf_add_tensor(gf, mk123("output_norm.weight", D, 1, 1));
            gguf_add_tensor(gf, mk123("output.weight", D, V, 1));
            gguf_add_tensor(gf, mk123("blk.0.attn_norm.weight", D, 1, 1));
            gguf_add_tensor(gf, mk123("blk.0.attn_q.weight", D, M_q, 1));
            gguf_add_tensor(gf, mk123("blk.0.attn_k.weight", D, M_kv, 1));
            gguf_add_tensor(gf, mk123("blk.0.attn_v.weight", D, M_kv, 1));
            gguf_add_tensor(gf, mk123("blk.0.attn_output.weight", M_q, D, 1));
            gguf_add_tensor(gf, mk123("blk.0.attn_q_norm.weight", 64, 1, 1));
            gguf_add_tensor(gf, mk123("blk.0.attn_k_norm.weight", 64, 1, 1));
            gguf_add_tensor(gf, mk123("blk.0.ffn_norm.weight", D, 1, 1));
            gguf_add_tensor(gf, mk123("blk.0.ffn_gate_inp.weight", D, E, 1));
            gguf_add_tensor(gf, mk123("blk.0.ffn_gate_exps.weight", D, FF, E));
            gguf_add_tensor(gf, mk123("blk.0.ffn_up_exps.weight", D, FF, E));
            gguf_add_tensor(gf, mk123("blk.0.ffn_down_exps.weight", FF, D, E));
            gguf_write_to_file(gf, path.string().c_str(), false);
            gguf_free(gf);
            ggml_free(ctx);
        };
        write_tiny_moe(f_moe_a, false);
        write_tiny_moe(f_moe_b, true);

        {
            std::ofstream tf(f_cal_txt, std::ios::binary | std::ios::trunc);
            for (int r = 0; r < 16; ++r) {
                tf << "document alpha sequence " << r << " verifying token parity<|endoftext|>"
                   << "second segment " << (r * 7) << "\n\n\n";
            }
        }

        // P1-9 check on tiny_moe_a's real vocab: preserved <|endoftext|> matches common_tokenize!
        {
            llama_model_params lp = llama_model_default_params();
            lp.n_gpu_layers = 0;
            llama_model * lm = llama_model_load_from_file(f_moe_a.string().c_str(), lp);
            AMP_CHECK(lm != nullptr, "load tiny_moe_a.gguf ok");
            if (lm) {
                const llama_vocab * vocab = llama_model_get_vocab(lm);
                const std::string s = "alpha beta<|endoftext|>gamma delta";
                const auto splits = amp::amp_split_calib_text_docs_with_delims(s);
                std::vector<std::vector<llama_token>> docs;
                std::vector<llama_token> flat, direct;
                amp::amp_tokenize_calib_docs_preserving_controls(vocab, splits, docs, flat);
                direct = common_tokenize(vocab, s, /*add_special=*/false, /*parse_special=*/true);
                const bool has_ctrl = std::find(flat.begin(), flat.end(), 3) != flat.end();
                AMP_CHECK(docs.size() == 2u && has_ctrl && flat == direct,
                          "P1-9 preserved <|endoftext|> token once & matches direct common_tokenize(..., false, true)");
                llama_model_free(lm);
            }
        }

        // Calibration A & B (compact=false first for P0-3, plus compact=true to force coupled-ALS for P0-4)
        const fs::path f_cal_a  = work / "cal_a.ampcal";
        const fs::path f_cal_a4 = work / "cal_a_4x.ampcal";
        const fs::path f_cal_b  = work / "cal_b.ampcal";
        auto run_cal = [&](const fs::path & mpath, const fs::path & out_cal, bool compact, const std::string & ple_p) {
            amp::AmpCalOptions co;
            co.model_path      = mpath.string();
            co.ple_path        = ple_p;
            co.out_path        = out_cal.string();
            co.calib_text_path = f_cal_txt.string();
            co.n_tokens        = 128;
            co.chunk_size      = 64;
            co.legacy_mix      = true;
            co.run_probe       = false;
            co.compact_cal     = compact;
            co.cpu_only        = true;
            return amp::amp_run_calibration(co);
        };
        const auto csum_a = run_cal(f_moe_a, f_cal_a, false, "");
        AMP_CHECK(csum_a.ok, "calibration on tiny_moe_a ok");

        // Build 4x scaled B_cal .ampcal copy for P0-3 invariance check
        {
            amp::AmpCalReader cr;
            std::string cerr;
            AMP_CHECK(cr.open(f_cal_a.string(), &cerr), "open cal_a ok");
            amp::AmpCalWriter cw;
            amp::AmpCalMetadata mm = cr.meta();
            mm.hess_toc.clear();
            AMP_CHECK(cw.open(f_cal_a4.string(), mm, &cerr), "open cal_a_4x writer ok");
            for (const auto & te : cr.meta().hess_toc) {
                amp::AmpHessGroupData hg;
                AMP_CHECK(cr.load_hess_group(te.group_id, hg, &cerr), "load hess for 4x clone");
                for (float & v : hg.shared_triu_f32) v *= 4.0f;
                for (double & v : hg.diag_f64)       v *= 4.0;
                for (float & v : hg.expert_triu_f32) v *= 4.0f;
                AMP_CHECK(cw.write_hess_group(hg, &cerr), "write 4x hess group");
            }
            AMP_CHECK(cw.finalize(mm, &cerr), "finalize cal_a_4x ok");
        }

        const fs::path f_yq_1x  = work / "yq_1x.ampyaqa";
        const fs::path f_yq_4x  = work / "yq_4x.ampyaqa";
        const fs::path f_yq_als = work / "yq_als_a.ampyaqa";
        const fs::path f_yq_b   = work / "yq_als_b.ampyaqa";
        const fs::path f_yq_seq = work / "yq_seq.ampyaqa";

        auto run_yq = [&](const fs::path & mpath, const fs::path & cpath, const fs::path & out_y,
                          bool keep_b, amp::AmpYaqaLevel lv, const std::string & ple_p,
                          int32_t max_m = 16384, int64_t n_tok = 64) {
            amp::AmpYaqaOptions yo;
            yo.model_path       = mpath.string();
            yo.ple_path         = ple_p;
            yo.cal_path         = cpath.string();
            yo.out_path         = out_y.string();
            yo.calib_text_path  = f_cal_txt.string();
            yo.level            = lv;
            yo.iters            = 1;
            yo.n_tokens         = n_tok;
            yo.seq_len          = 32;
            yo.yaqa_draws       = 1;
            yo.keep_cal_b       = keep_b;
            yo.include_moe_diag = true;
            yo.enable_gdn_grad  = true;
            yo.strict_tape      = true;
            yo.max_yaqa_m       = max_m;
            yo.cpu_only         = true;
            yo.seed             = 1234ULL;
            return amp::amp_run_yaqa_collection(yo);
        };

        const auto ys_1x  = run_yq(f_moe_a, f_cal_a,  f_yq_1x,  true,  amp::AMP_YAQA_TOKEN, "");
        const auto ys_4x  = run_yq(f_moe_a, f_cal_a4, f_yq_4x,  true,  amp::AMP_YAQA_TOKEN, "");
        const auto ys_als = run_yq(f_moe_a, f_cal_a,  f_yq_als, false, amp::AMP_YAQA_TOKEN, "");
        const auto ys_seq = run_yq(f_moe_a, f_cal_a,  f_yq_seq, false, amp::AMP_YAQA_SEQ,   "", 1024, 32);
        if (!ys_1x.ok || !ys_4x.ok || !ys_als.ok || !ys_seq.ok) {
            fprintf(stderr, "  YAQA errors: 1x='%s' 4x='%s' als='%s' seq='%s'\n",
                    ys_1x.error_msg.c_str(), ys_4x.error_msg.c_str(),
                    ys_als.error_msg.c_str(), ys_seq.error_msg.c_str());
        }
        AMP_CHECK(ys_1x.ok && ys_4x.ok && ys_als.ok && ys_seq.ok,
                  "YAQA fixed-B, 4x-B, coupled-ALS, and AMP_YAQA_SEQ MoE/dense runs all succeed under strict tape");

        {
            amp::AmpYaqaReader y1, y4, ya;
            std::string ye;
            AMP_CHECK(y1.open(f_yq_1x.string(), &ye) && y4.open(f_yq_4x.string(), &ye) && ya.open(f_yq_als.string(), &ye),
                      "open YAQA P0-3 readers ok");
            const double rt1 = y1.tensor_raw_trace("blk.0.attn_q.weight");
            const double rt4 = y4.tensor_raw_trace("blk.0.attn_q.weight");
            const double rta = ya.tensor_raw_trace("blk.0.attn_q.weight");
            AMP_CHECK(rt1 > 0.0 && std::fabs(rt1 - rt4) / std::max(rt1, 1e-12) < 1e-8,
                      "P0-3 fixed-cal-B raw_trace is 100% invariant to 4x B_cal scaling (no c^4 bug)");
            AMP_CHECK(std::fabs(rt1 - rta) / std::max(rta, 1e-12) < 1e-4,
                      "P0-3 fixed-cal-B raw_trace matches coupled-ALS empirical raw_trace");
        }

        // P0-4: Permuted expert 0 on tiny_moe_b in coupled-ALS mode leaves expert 1 invariant & emits A-only!
        const auto csum_b = run_cal(f_moe_b, f_cal_b, false, "");
        AMP_CHECK(csum_b.ok, "calibration on permuted tiny_moe_b ok");
        const auto ys_b = run_yq(f_moe_b, f_cal_b, f_yq_b, false, amp::AMP_YAQA_TOKEN, "");
        if (!ys_b.ok) {
            fprintf(stderr, "  YAQA ys_b error: '%s'\n", ys_b.error_msg.c_str());
        }
        AMP_CHECK(ys_b.ok, "YAQA coupled-ALS on permuted tiny_moe_b ok");
        {
            amp::AmpYaqaReader ya, yb;
            amp::AmpYaqaFactor fa_dn, fb_dn;
            std::string ye;
            AMP_CHECK(ya.open(f_yq_als.string(), &ye) && yb.open(f_yq_b.string(), &ye), "open P0-4 readers ok");
            AMP_CHECK(ya.load_factor("blk.0.ffn_down_exps.weight", fa_dn, &ye) &&
                      yb.load_factor("blk.0.ffn_down_exps.weight", fb_dn, &ye), "load ffn_down_exps factors ok");
            AMP_CHECK(fa_dn.B_triu_f32.empty() && fb_dn.B_triu_f32.empty(),
                      "P0-4 unaligned ffn_down_exps emits A-only (empty B_triu_f32) even in coupled-ALS mode");

            const bool ex1_ready = ((int64_t) fa_dn.A_triu_f32.size() == E * D &&
                                    (int64_t) fb_dn.A_triu_f32.size() == E * D);
            AMP_CHECK(ex1_ready, "P0-4 A_triu_f32 has expected [E * D] size");
            if (ex1_ready) {
                double max_ex1_diff = 0.0;
                for (int64_t r = 0; r < D; ++r) {
                    const float va = fa_dn.A_triu_f32[(size_t) D + (size_t) r];
                    const float vb = fb_dn.A_triu_f32[(size_t) D + (size_t) r];
                    max_ex1_diff = std::max(max_ex1_diff, (double) std::fabs(va - vb));
                }
                AMP_CHECK(max_ex1_diff < 1e-4,
                          "P0-4 permuting expert 0 intermediate basis leaves expert 1 output Fisher invariant");
            }

            amp::AmpCalReader ca, cb;
            amp::AmpHessGroupData ha_dn, hb_dn;
            AMP_CHECK(ca.open(f_cal_a.string(), &ye) && cb.open(f_cal_b.string(), &ye), "open cal A/B ok");
            const uint32_t gid_dn = ca.find_group_for_tensor("blk.0.ffn_down_exps.weight");
            AMP_CHECK(ca.load_hess_group(gid_dn, ha_dn, &ye) && cb.load_hess_group(gid_dn, hb_dn, &ye), "load cal dn");
            std::vector<double> Ha1, da1, Hb1, db1;
            AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(ha_dn, 1, Ha1, da1) &&
                      amp::AmpCalReader::reconstruct_slice_hess(hb_dn, 1, Hb1, db1) &&
                      !da1.empty() && da1.size() == db1.size(), "reconstruct ex1 hess ok");
            if (!da1.empty() && da1.size() == db1.size()) {
                double max_h_diff = 0.0;
                for (size_t i = 0; i < da1.size(); ++i) max_h_diff = std::max(max_h_diff, std::fabs(da1[i] - db1[i]));
                AMP_CHECK(max_h_diff < 1e-5, "P0-4 permuting expert 0 leaves expert 1 reconstructed .ampcal Hessian invariant");
            }
        }

        // P0-5 (>16.77M Y_ex capture + missing Y_ex explicit failure) + P1-3b (read-only --ple untouched)
        {
            ggml_backend_t cpu_be = ggml_backend_cpu_init();
            AMP_CHECK(cpu_be != nullptr, "cpu backend init for P0-5 Y_ex capture cap test");
            if (cpu_be) {
                auto run_wide_mmid = [&](int64_t M_w, int64_t T_w, bool expect_ok, const char * lbl) {
                    ggml_init_params gp_w = { 8u * 1024u * 1024u, nullptr, true };
                    ggml_context * ctx_w = ggml_init(gp_w);
                    ggml_tensor * w = ggml_new_tensor_3d(ctx_w, GGML_TYPE_F32, 1, M_w, 1);
                    ggml_set_name(w, "blk.0.ffn_down_exps.weight");
                    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(ctx_w, cpu_be);
                    ggml_context * ctx_in = ggml_init(gp_w);
                    ggml_tensor * x  = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, 1, 1, T_w);
                    ggml_tensor * id = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, 1, T_w);
                    ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, cpu_be);
                    AMP_CHECK(bw != nullptr && buf_in != nullptr, "wide mmid buffer alloc ok");
                    if (bw && buf_in) {
                        ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                        std::vector<float> wv((size_t) M_w, 1.0f), xv((size_t) T_w, 0.5f), gy((size_t) M_w * (size_t) T_w, 0.01f);
                        std::vector<int32_t> iv((size_t) T_w, 0);
                        ggml_backend_tensor_set(w, wv.data(), 0, wv.size() * sizeof(float));
                        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
                        ggml_backend_tensor_set(id, iv.data(), 0, iv.size() * sizeof(int32_t));
                        ggml_context * ctx_g = ggml_init(gp_w);
                        ggml_tensor * y = ggml_mul_mat_id(ctx_g, w, x, id);
                        ggml_cgraph * gf = ggml_new_graph(ctx_g);
                        ggml_build_forward_expand(gf, y);
                        ggml_backend_sched_t sc = ggml_backend_sched_new(&cpu_be, nullptr, 1, 512, false, false);
                        amp::AmpReverseTape tp;
                        tp.set_use_cuda(false); tp.set_n_threads(1); tp.set_strict_unhandled(true);
                        bool got_y = false;
                        tp.set_need_linear_y_fn([](const std::string &, const ggml_tensor *) { return true; });
                        amp::AmpBackwardHooks hk;
                        hk.on_moe_linear = [&](const std::string &, const ggml_tensor *, int32_t,
                                               const float *, const float * y_ex, const float *, int64_t, int64_t, int64_t) {
                            if (y_ex != nullptr) got_y = true;
                        };
                        std::unordered_map<const ggml_tensor *, std::vector<float>> grads;
                        std::string err;
                        const bool ok = tp.eval_cgraph_backward(sc, gf, { { y, gy } }, hk, grads, &err);
                        AMP_CHECK(ok == expect_ok && (!expect_ok || got_y) && (expect_ok || !err.empty()), lbl);
                        ggml_backend_sched_free(sc);
                        ggml_free(ctx_g);
                    }
                    if (buf_in) ggml_backend_buffer_free(buf_in);
                    if (bw)     ggml_backend_buffer_free(bw);
                    ggml_free(ctx_in);
                    ggml_free(ctx_w);
                };
                run_wide_mmid(16384, 1025, true,  "P0-5 capture_tensor_f32 handles >16.77M (16.79M) Y_ex cleanly");
                run_wide_mmid(16384, 4097, false, "P0-5 uncapturable Y_ex (>67.1M val_cap) fails explicitly instead of silently dropping");
                ggml_backend_free(cpu_be);
            }
        }

        // P0-5: 3D MoE + dense KL polish on tiny_moe_a (fast AI8H/AI65NL plan -> <0.3s even on CPU!)
        {
            const fs::path q_exe = fs::path(self_exe).parent_path() / "llama-amp-quantize";
            if (fs::exists(q_exe)) {
                const fs::path f_plan_moe = work / "plan_moe_fast.txt";
                {
                    std::ofstream pof(f_plan_moe, std::ios::binary | std::ios::trunc);
                    pof << "blk.0.attn_q.weight ai8h\n"
                        << "blk.0.attn_output.weight ai65nl\n"
                        << "blk.0.ffn_gate_exps.weight ai8h\n"
                        << "blk.0.ffn_up_exps.weight ai65nl\n"
                        << "blk.0.ffn_down_exps.weight ai65nl\n";
                }
                const fs::path f_stud = work / "student.gguf";
                const std::string qcmd = "\"" + q_exe.string() + "\" -m \"" + f_moe_a.string() + "\" -o \"" + f_stud.string() +
                    "\" --bpw 6.5 --always-on-ai8h --plan-file \"" + f_plan_moe.string() +
                    "\" --force-plan --no-cal --allow-unweighted --quality fast --draft-encode --smoke-tokens 0 -t 16 --cpu-only --no-verify > \"" +
                    (work / "qstud.log").string() + "\" 2>&1";
                AMP_CHECK(run_cmd(qcmd.c_str()) == 0 && fs::exists(f_stud), "quantized student tiny_moe_a ok");

                amp::AmpKlPolishOptions ko;
                ko.teacher_model_path = f_moe_a.string();
                ko.student_gguf_path  = f_stud.string();
                ko.calib_text_path    = f_cal_txt.string();
                ko.n_steps            = 2;
                ko.seqs_per_step      = 1;
                ko.seq_len            = 32;
                ko.train_tokens       = 64;
                ko.val_tokens         = 32;
                ko.polish_norms       = true;
                ko.polish_row_scales  = true;
                ko.strict_tape        = true;
                ko.cpu_only           = true;
                const amp::AmpKlPolishSummary ksum = amp::amp_run_kl_polish(ko);
                if (!ksum.ok) {
                    fprintf(stderr, "  KL polish tiny_moe_a error: '%s'\n", ksum.error_msg.c_str());
                }
                AMP_CHECK(ksum.ok && ksum.n_scales_requested >= 5u && ksum.n_scales_captured == ksum.n_scales_requested &&
                          ksum.n_scales_updated == ksum.n_scales_requested &&
                          ksum.n_norms_requested > 0u && ksum.n_norms_captured == ksum.n_norms_requested &&
                          ksum.n_norms_patched == ksum.n_norms_requested,
                          "P0-5: KL polish captures 100% requested 3D MoE + dense row-scale and norm gradients cleanly");

                // EXTREV-MTOKLOSS: --tmask end to end on the tiny model (masked probe, masked YAQA, masked polish)
                const fs::path f_tm_txt = work / "tiny_tmask.txt";
                {
                    std::ofstream tf(f_tm_txt, std::ios::binary | std::ios::trunc);
                    for (int r = 0; r < 24; ++r) {
                        tf << "<|amp_doc|>[user] please check item " << r << " in the build log and fix it\n"
                           << "<|amp_tgt|>[assistant] calling read_file on item " << r << "<|endoftext|><|/amp_tgt|>"
                           << "[tool] contents of file " << (r * 13) << ": alpha beta gamma delta epsilon zeta eta theta\n"
                           << "<|amp_tgt|>[assistant] fixed item " << r << " by editing line " << (r * 3) << "<|endoftext|><|/amp_tgt|>";
                    }
                }
                {
                    amp::AmpCalOptions co;
                    co.model_path = f_moe_a.string();
                    co.out_path = (work / "cal_tmask.ampcal").string();
                    co.calib_text_path = f_tm_txt.string();
                    co.probe_text_path = f_tm_txt.string();
                    co.n_tokens = 128; co.chunk_size = 64; co.legacy_mix = true;
                    co.run_probe = true; co.probe_tokens = 256; co.probe_chunk = 64; co.probe_stride = 2;
                    co.cpu_only = true; co.tmask = true;
                    const auto cs_tm = amp::amp_run_calibration(co);
                    if (!cs_tm.ok) fprintf(stderr, "  tmask cal error: '%s'\n", cs_tm.error_msg.c_str());
                    AMP_CHECK(cs_tm.ok && cs_tm.n_probes > 0u, "tmask: masked calibration + masked probe run on tiny_moe_a");

                    amp::AmpCalOptions cbad = co;
                    cbad.out_path = (work / "cal_tmask_bad.ampcal").string();
                    cbad.calib_text_path = f_cal_txt.string(); // unmarked text
                    cbad.probe_text_path.clear();
                    AMP_CHECK(!amp::amp_run_calibration(cbad).ok, "tmask: --tmask on an unmarked corpus fails closed");
                }
                {
                    amp::AmpYaqaOptions yo;
                    yo.model_path = f_moe_a.string(); yo.cal_path = f_cal_a.string();
                    yo.out_path = (work / "yq_tmask.ampyaqa").string(); yo.calib_text_path = f_tm_txt.string();
                    yo.level = amp::AMP_YAQA_TOKEN; yo.iters = 1; yo.n_tokens = 64; yo.seq_len = 32; yo.yaqa_draws = 1;
                    yo.keep_cal_b = true; yo.include_moe_diag = true; yo.strict_tape = true; yo.cpu_only = true;
                    yo.seed = 1234ULL; yo.tmask = true;
                    const auto ys_tm = amp::amp_run_yaqa_collection(yo);
                    if (!ys_tm.ok) fprintf(stderr, "  tmask YAQA error: '%s'\n", ys_tm.error_msg.c_str());
                    AMP_CHECK(ys_tm.ok && ys_tm.n_tensors > 0u, "tmask: masked YAQA output-Fisher collection on tiny_moe_a");
                }
                {
                    const fs::path f_stud_tm = work / "student_tmask.gguf";
                    std::error_code cec;
                    fs::copy_file(f_stud, f_stud_tm, fs::copy_options::overwrite_existing, cec);
                    amp::AmpKlPolishOptions kt = ko;
                    kt.student_gguf_path = f_stud_tm.string();
                    kt.calib_text_path   = f_tm_txt.string();
                    kt.tmask             = true;
                    const amp::AmpKlPolishSummary ks_tm = amp::amp_run_kl_polish(kt);
                    if (!ks_tm.ok) fprintf(stderr, "  tmask KL polish error: '%s'\n", ks_tm.error_msg.c_str());
                    AMP_CHECK(!cec && ks_tm.ok && std::isfinite(ks_tm.val_kl_before) && ks_tm.val_kl_before >= 0.0 &&
                              ks_tm.n_scales_captured == ks_tm.n_scales_requested,
                              "tmask: masked KL polish (train + val on model-written positions) on tiny_moe_a");
                    amp::AmpKlPolishOptions kb = kt;
                    kb.calib_text_path = f_cal_txt.string();
                    AMP_CHECK(!amp::amp_run_kl_polish(kb).ok, "tmask: masked KL polish on an unmarked corpus fails closed");
                }
            }
        }

        // Write real gemma4 PLE model + 16 MiB external --ple file (padding inside data past 8 MiB) -> test P1-7 & P1-3b!
        {
            const int64_t PG_D = 1024, PG_FF = 2048, PG_PL = 512, PG_V = 4096, PG_NL = 2, PG_HD = 64, PG_NH = 8, PG_KV = 2;
            const fs::path f_gemma_ple = work / "tiny_gemma4_base.gguf";
            std::normal_distribution<float> nd_g4(0.0f, 0.03f);
            std::mt19937 rng_g4(20261226u);
            {
                struct ggml_init_params mp_g4 = { 160u * 1024u * 1024u, nullptr, false };
                struct ggml_context * ctx_g4 = ggml_init(mp_g4);
                auto mkg = [&](const std::string & nm, int64_t n0, int64_t n1) {
                    ggml_tensor * t = (n1 > 1) ? ggml_new_tensor_2d(ctx_g4, GGML_TYPE_F32, n0, n1)
                                               : ggml_new_tensor_1d(ctx_g4, GGML_TYPE_F32, n0);
                    ggml_set_name(t, nm.c_str());
                    float * p = reinterpret_cast<float *>(t->data);
                    for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = (n1 == 1) ? 1.0f : nd_g4(rng_g4);
                    return t;
                };
                struct gguf_context * gf = gguf_init_empty();
                gguf_set_val_str(gf, "general.architecture", "gemma4");
                gguf_set_val_u32(gf, "general.file_type", LLAMA_FTYPE_ALL_F32);
                gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
                gguf_set_val_u32(gf, "gemma4.context_length", 512u);
                gguf_set_val_u32(gf, "gemma4.embedding_length", (uint32_t) PG_D);
                gguf_set_val_u32(gf, "gemma4.feed_forward_length", (uint32_t) PG_FF);
                gguf_set_val_u32(gf, "gemma4.block_count", (uint32_t) PG_NL);
                gguf_set_val_u32(gf, "gemma4.attention.head_count", (uint32_t) PG_NH);
                gguf_set_val_u32(gf, "gemma4.attention.head_count_kv", (uint32_t) PG_KV);
                gguf_set_val_u32(gf, "gemma4.attention.key_length", (uint32_t) PG_HD);
                gguf_set_val_u32(gf, "gemma4.attention.value_length", (uint32_t) PG_HD);
                gguf_set_val_u32(gf, "gemma4.attention.key_length_swa", (uint32_t) PG_HD);
                gguf_set_val_u32(gf, "gemma4.attention.value_length_swa", (uint32_t) PG_HD);
                gguf_set_val_u32(gf, "gemma4.attention.sliding_window", 64u);
                const uint32_t swa_pat[2] = { 1u, 0u };
                gguf_set_arr_data(gf, "gemma4.attention.sliding_window_pattern", GGUF_TYPE_UINT32, swa_pat, 2);
                gguf_set_val_u32(gf, "gemma4.rope.dimension_count", (uint32_t) PG_HD);
                gguf_set_val_u32(gf, "gemma4.rope.dimension_count_swa", (uint32_t) PG_HD);
                gguf_set_val_f32(gf, "gemma4.attention.layer_norm_rms_epsilon", 1e-5f);
                gguf_set_val_u32(gf, "gemma4.embedding_length_per_layer_input", (uint32_t) PG_PL);

                std::vector<std::string> toks = { "<unk>", "<s>", "</s>", "<|endoftext|>" };
                std::vector<int32_t> ttypes = { 2, 3, 3, 3 };
                for (int b = 0; b < 256; ++b) {
                    char bn[16];
                    std::snprintf(bn, sizeof(bn), "<0x%02X>", b);
                    toks.emplace_back(bn);
                    ttypes.push_back(6);
                }
                for (int extra = 260; extra < PG_V; ++extra) {
                    toks.push_back("<t" + std::to_string(extra) + ">");
                    ttypes.push_back(1);
                }
                std::vector<const char *> tc;
                tc.reserve(toks.size());
                for (const auto & s : toks) tc.push_back(s.c_str());
                std::vector<float> tscores(toks.size(), 0.0f);
                gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tc.data(), tc.size());
                gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), ttypes.size());
                gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tscores.data(), tscores.size());
                gguf_set_val_u32(gf, "tokenizer.ggml.unknown_token_id", 0u);
                gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1u);
                gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2u);
                gguf_set_val_bool(gf, "tokenizer.ggml.add_bos_token", true);

                gguf_add_tensor(gf, mkg("token_embd.weight", PG_D, PG_V));
                gguf_add_tensor(gf, mkg("per_layer_model_proj.weight", PG_D, PG_PL * PG_NL));
                gguf_add_tensor(gf, mkg("per_layer_proj_norm.weight", PG_PL, 1));
                gguf_add_tensor(gf, mkg("output_norm.weight", PG_D, 1));
                for (int il = 0; il < PG_NL; ++il) {
                    const std::string p = "blk." + std::to_string(il) + ".";
                    gguf_add_tensor(gf, mkg(p + "attn_norm.weight", PG_D, 1));
                    gguf_add_tensor(gf, mkg(p + "attn_q.weight", PG_D, PG_NH * PG_HD));
                    gguf_add_tensor(gf, mkg(p + "attn_k.weight", PG_D, PG_KV * PG_HD));
                    gguf_add_tensor(gf, mkg(p + "attn_v.weight", PG_D, PG_KV * PG_HD));
                    gguf_add_tensor(gf, mkg(p + "attn_output.weight", PG_NH * PG_HD, PG_D));
                    gguf_add_tensor(gf, mkg(p + "attn_q_norm.weight", PG_HD, 1));
                    gguf_add_tensor(gf, mkg(p + "attn_k_norm.weight", PG_HD, 1));
                    gguf_add_tensor(gf, mkg(p + "post_attention_norm.weight", PG_D, 1));
                    if (il == 1) {
                        gguf_add_tensor(gf, mkg("rope_freqs.weight", PG_HD / 2, 1));
                    }
                    gguf_add_tensor(gf, mkg(p + "ffn_norm.weight", PG_D, 1));
                    gguf_add_tensor(gf, mkg(p + "ffn_gate.weight", PG_D, PG_FF));
                    gguf_add_tensor(gf, mkg(p + "ffn_up.weight", PG_D, PG_FF));
                    gguf_add_tensor(gf, mkg(p + "ffn_down.weight", PG_FF, PG_D));
                    gguf_add_tensor(gf, mkg(p + "post_ffw_norm.weight", PG_D, 1));
                    gguf_add_tensor(gf, mkg(p + "inp_gate.weight", PG_D, PG_PL));
                    gguf_add_tensor(gf, mkg(p + "proj.weight", PG_PL, PG_D));
                    gguf_add_tensor(gf, mkg(p + "post_norm.weight", PG_D, 1));
                }
                gguf_write_to_file(gf, f_gemma_ple.string().c_str(), false);
                gguf_free(gf);
                ggml_free(ctx_g4);
            }
            {
                struct ggml_init_params mp_ple = { 32u * 1024u * 1024u, nullptr, false };
                struct ggml_context * ctx_ple = ggml_init(mp_ple);
                ggml_tensor * t_ple = ggml_new_tensor_2d(ctx_ple, GGML_TYPE_F32, PG_PL * PG_NL, PG_V); // [1024, 4096] F32 = 16 MiB
                ggml_set_name(t_ple, "per_layer_token_embd.weight");
                float * pp = reinterpret_cast<float *>(t_ple->data);
                for (int64_t i = 0; i < (PG_PL * PG_NL) * PG_V; ++i) pp[i] = 0.001f * (float) (i & 15);
                struct gguf_context * gp = gguf_init_empty();
                gguf_set_val_str(gp, "general.architecture", "gemma4");
                gguf_add_tensor(gp, t_ple);
                gguf_write_to_file(gp, f_ple_big.string().c_str(), false);
                gguf_free(gp);
                ggml_free(ctx_ple);
            }

            std::array<uint8_t, 32> ple_sha1{}, msha{};
            uint64_t ple_sz1 = 0;
            msha.fill(0x44u);
            AMP_CHECK(amp::fingerprint_file_sha256(f_ple_big.string(), ple_sha1, ple_sz1) && ple_sz1 > (10ULL << 20),
                      "wrote >10 MiB external PLE GGUF");

            amp::AmpCalOptions co; co.ple_path = f_ple_big.string();
            amp::AmpYaqaOptions yo; yo.ple_path = f_ple_big.string();
            std::array<uint8_t, 32> tsha{}; tsha.fill(0x55u);
            const std::string c_hex_1 = amp::amp_compute_cal_cache_hex(msha, co);
            const std::string y_hex_1 = amp::amp_compute_yaqa_cache_hex(msha, tsha, yo);

            // Real calibration & YAQA with original 16 MiB external --ple
            const fs::path f_cal_ple = work / "cal_ple.ampcal";
            const fs::path f_yq_ple  = work / "yq_ple.ampyaqa";
            const auto c_ple_sum = run_cal(f_gemma_ple, f_cal_ple, false, f_ple_big.string());
            if (!c_ple_sum.ok) fprintf(stderr, "  cal_ple error: '%s'\n", c_ple_sum.error_msg.c_str());
            AMP_CHECK(c_ple_sum.ok, "calibration with 16 MiB --ple ok");

            const auto ys_ple_ok = run_yq(f_gemma_ple, f_cal_ple, f_yq_ple, true, amp::AMP_YAQA_TOKEN, f_ple_big.string(), 512, 32);
            if (!ys_ple_ok.ok) fprintf(stderr, "  yq_ple error: '%s'\n", ys_ple_ok.error_msg.c_str());
            AMP_CHECK(ys_ple_ok.ok, "YAQA with matching 16 MiB --ple succeeds");

            // P1-3b: quantize tiny_gemma4_base -> student_ple, polish WITH f_ple_big, verify external --ple untouched!
            const fs::path q_exe = fs::path(self_exe).parent_path() / "llama-amp-quantize";
            if (fs::exists(q_exe)) {
                const fs::path f_stud_ple = work / "student_ple.gguf";
                const std::string qcmd = "\"" + q_exe.string() + "\" -m \"" + f_gemma_ple.string() + "\" -o \"" + f_stud_ple.string() +
                    "\" --bpw 8.0 --always-on-ai8h --no-cal --allow-unweighted --quality fast --draft-encode --smoke-tokens 0 -t 16 --cpu-only --no-verify > \"" +
                    (work / "qstud_ple.log").string() + "\" 2>&1";
                AMP_CHECK(run_cmd(qcmd.c_str()) == 0 && fs::exists(f_stud_ple), "quantized student_ple ok");

                amp::AmpKlPolishOptions ko;
                ko.teacher_model_path = f_gemma_ple.string();
                ko.ple_path           = f_ple_big.string();
                ko.student_gguf_path  = f_stud_ple.string();
                ko.calib_text_path    = f_cal_txt.string();
                ko.n_steps            = 2;
                ko.seqs_per_step      = 1;
                ko.seq_len            = 32;
                ko.train_tokens       = 64;
                ko.val_tokens         = 32;
                ko.polish_norms       = true;
                ko.polish_row_scales  = true;
                ko.strict_tape        = false;
                ko.cpu_only           = true;
                const amp::AmpKlPolishSummary ksum = amp::amp_run_kl_polish(ko);
                if (!ksum.ok) fprintf(stderr, "  KL polish ple error: '%s'\n", ksum.error_msg.c_str());
                std::array<uint8_t, 32> ple_sha_post{};
                uint64_t ple_sz_post = 0;
                AMP_CHECK(ksum.ok && amp::fingerprint_file_sha256(f_ple_big.string(), ple_sha_post, ple_sz_post) &&
                          ple_sha_post == ple_sha1 && ple_sz_post == ple_sz1,
                          "P1-3b: external read-only --ple file is never touched by KL polish patching");
            }

            // Mutate 1 byte at offset 8 MiB (well outside sampled GGUF header & tail!)
            {
                std::fstream pf(f_ple_big, std::ios::binary | std::ios::in | std::ios::out);
                pf.seekg(8LL * 1024LL * 1024LL, std::ios::beg);
                char b = 0;
                pf.read(&b, 1);
                b ^= 0x7Fu;
                pf.seekp(8LL * 1024LL * 1024LL, std::ios::beg);
                pf.write(&b, 1);
                pf.close();
            }
            const std::string c_hex_2 = amp::amp_compute_cal_cache_hex(msha, co);
            const std::string y_hex_2 = amp::amp_compute_yaqa_cache_hex(msha, tsha, yo);
            AMP_CHECK(!c_hex_2.empty() && c_hex_2 != c_hex_1 && !y_hex_2.empty() && y_hex_2 != y_hex_1,
                      "P1-7: mutating byte at offset 8 MiB in external --ple invalidates BOTH cal and YAQA cache keys");
            const auto ys_stale = run_yq(f_gemma_ple, f_cal_ple, f_yq_ple, true, amp::AMP_YAQA_TOKEN, f_ple_big.string(), 512, 32);
            AMP_CHECK(!ys_stale.ok, "P1-7: YAQA rejects .ampcal v3 when external --ple byte at 8 MiB changed");
        }

        // 7. P1-15 (--dump-plan alias + atomic), P1-16 (4D tensor round-trip + ggml_nbytes), & P2 (--no-yaqa CLI)
        {
            const fs::path q_exe = fs::path(self_exe).parent_path() / "llama-amp-quantize";
            if (fs::exists(q_exe)) {
                struct ggml_init_params mp4 = { 8u * 1024u * 1024u, nullptr, false };
                struct ggml_context * ctx4 = ggml_init(mp4);
                const fs::path f_4d   = work / "with_4d.gguf";
                const fs::path f_plan = work / "plan_4d.txt";
                const fs::path f_badp = work / "plan_4d_bad.txt";
                const fs::path f_out4 = work / "out_4d.gguf";

                ggml_tensor * t4 = ggml_new_tensor_4d(ctx4, GGML_TYPE_F32, 32, 32, 1, 8); // 32 KiB 4D verbatim tensor
                ggml_set_name(t4, "blk.0.custom_4d_state");
                float * p4 = reinterpret_cast<float *>(t4->data);
                for (int64_t i = 0; i < ggml_nelements(t4); ++i) p4[i] = 0.02f;
                ggml_tensor * te = ggml_new_tensor_2d(ctx4, GGML_TYPE_F32, 256, 64);
                ggml_set_name(te, "token_embd.weight");
                ggml_tensor * tn = ggml_new_tensor_1d(ctx4, GGML_TYPE_F32, 256);
                ggml_set_name(tn, "output_norm.weight");
                ggml_tensor * to = ggml_new_tensor_2d(ctx4, GGML_TYPE_F32, 256, 64);
                ggml_set_name(to, "output.weight");
                {
                    struct gguf_context * g4 = gguf_init_empty();
                    gguf_set_val_str(g4, "general.architecture", "llama");
                    gguf_set_val_u32(g4, "llama.block_count", 1u);
                    gguf_set_val_u32(g4, "llama.attention.head_count_kv", 4u);
                    gguf_set_val_u32(g4, "llama.attention.key_length", 128u);
                    gguf_add_tensor(g4, t4); gguf_add_tensor(g4, te); gguf_add_tensor(g4, tn); gguf_add_tensor(g4, to);
                    gguf_write_to_file(g4, f_4d.string().c_str(), false);
                    gguf_free(g4);
                }
                ggml_free(ctx4);

                // --dump-plan rejects aliasing -f / --cal / --probe-file / --yaqa-file (never truncates!)
                {
                    const fs::path alias_f = work / "alias_keep.txt";
                    { std::ofstream af(alias_f, std::ios::binary | std::ios::trunc); af << "KEEP_ME_SAFE"; }
                    const std::string c_alias = "\"" + q_exe.string() + "\" -m \"" + f_4d.string() + "\" -o \"" + f_out4.string() +
                        "\" -f \"" + alias_f.string() + "\" --dump-plan \"" + alias_f.string() + "\" --dry-run > \"" +
                        (work / "alias.log").string() + "\" 2>&1";
                    const int rc_al = run_cmd(c_alias.c_str());
                    std::ifstream chk(alias_f);
                    const std::string content((std::istreambuf_iterator<char>(chk)), std::istreambuf_iterator<char>());
                    AMP_CHECK(rc_al != 0 && content == "KEEP_ME_SAFE",
                              "P1-15: --dump-plan rejects aliasing -f and leaves file contents untouched");
                }

                // 4D roundtrip: --dump-plan -> --plan-file accepts unchanged f32 on 4D tensor, rejects dtype change!
                {
                    const std::string c_dump = "\"" + q_exe.string() + "\" -m \"" + f_4d.string() + "\" --no-cal --allow-unweighted --dry-run --dump-plan \"" +
                        f_plan.string() + "\" > \"" + (work / "dp.log").string() + "\" 2>&1";
                    AMP_CHECK(run_cmd(c_dump.c_str()) == 0 && fs::exists(f_plan), "dump-plan on 4D GGUF ok");

                    const std::string c_rt = "\"" + q_exe.string() + "\" -m \"" + f_4d.string() + "\" --no-cal --allow-unweighted --dry-run --no-yaqa --plan-file \"" +
                        f_plan.string() + "\" > \"" + (work / "rt.log").string() + "\" 2>&1";
                    AMP_CHECK(run_cmd(c_rt.c_str()) == 0,
                              "P1-16 & P2: unchanged 4D --dump-plan -> --plan-file roundtrip & --no-yaqa succeed");

                    // True 4D byte accounting test via allocator directly
                    amp::AmpAllocTensorInfo i4;
                    i4.name = "blk.0.custom_4d_state"; i4.ne[0] = 32; i4.ne[1] = 32; i4.ne[2] = 1; i4.ne[3] = 8;
                    i4.src_type = GGML_TYPE_F32; i4.src_nbytes = 32u * 32u * 8u * 4u; i4.is_linear = false;
                    amp::AmpAllocTensorInfo io = i4;
                    io.name = "output.weight"; io.ne[0] = 256; io.ne[1] = 64; io.ne[3] = 1; io.src_nbytes = 0; io.is_linear = true;
                    io.role_flags = amp::AMP_ROLE_OUTPUT;
                    amp::AmpAllocOptions ao; ao.target_bpw = 4.0; ao.n_layers_total = 1;
                    const auto ares = amp::amp_allocate_mixed_precision({ i4, io }, nullptr, nullptr, ao);
                    AMP_CHECK(ares.ok && ares.fixed_bytes == 32768u,
                              "P1-16: 4D verbatim tensor charges exact 32768 B (not 4096 B)");

                    // Changing 4D dtype in --plan-file fails loudly
                    std::ifstream pin(f_plan);
                    std::string pbody((std::istreambuf_iterator<char>(pin)), std::istreambuf_iterator<char>());
                    const size_t pos4 = pbody.find("blk.0.custom_4d_state f32");
                    AMP_CHECK(pos4 != std::string::npos, "dumped plan contains blk.0.custom_4d_state f32");
                    if (pos4 != std::string::npos) {
                        pbody.replace(pos4, std::strlen("blk.0.custom_4d_state f32"), "blk.0.custom_4d_state q8_0");
                        { std::ofstream bof(f_badp, std::ios::binary | std::ios::trunc); bof.write(pbody.data(), (std::streamsize) pbody.size()); }
                        const std::string c_bad = "\"" + q_exe.string() + "\" -m \"" + f_4d.string() + "\" --no-cal --allow-unweighted --dry-run --plan-file \"" +
                            f_badp.string() + "\" > \"" + (work / "bad4.log").string() + "\" 2>&1";
                        AMP_CHECK(run_cmd(c_bad.c_str()) != 0,
                                  "P1-16: changing 4D tensor dtype in --plan-file is rejected loudly");
                    }
                }
            }
        }
    }

    {
        std::vector<float> dummy_w(32u * 256u, 0.1f);
        const size_t nb2p = amp::amp_exact_tensor_nbytes(GGML_TYPE_AIT2P_U, 256, 32, 1);
        std::vector<uint8_t> out2p(nb2p, 0u);
        ai4_v3_encode_opts eo2p;
        AMP_CHECK(nb2p == ai4_v3_tensor_nbytes(GGML_TYPE_AIT2_U, 32, 256) &&
                  !ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIT2P_U, dummy_w.data(), 32, 256, nullptr, nullptr, eo2p, out2p.data(), nb2p),
                  "ai4_v3_cpu_encode_tensor_ex returns false cleanly on decode-only slab type AIT2P_U without aborting");
    }

    fs::remove_all(work, ec);
    printf("  [PASS] test_sprint1_p0_p1_p2_remediations (raw_trace c^2, MoE unaligned B invariance, >16.77M Y_ex/PLE safety, T=0.5 FD, seq, fold limits, PLE 8MiB, deep no-wrap, quota, v3 counts, --dump-plan, 4D, shexp)\n");
}

static void test_v10_unified_integration_seams(const std::string & self_exe, bool cpu_only) {
    const fs::path work = fs::temp_directory_path() / "test_amp_quant_unified_seams";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work, ec);
    const fs::path q_exe = fs::path(self_exe).parent_path() /
#if defined(_WIN32)
        "llama-amp-quantize.exe";
#else
        "llama-amp-quantize";
#endif
    auto run_shell = [](const std::string & cmd) -> int { return run_cmd(cmd.c_str()); };
    auto read_all = [](const fs::path & p) -> std::string {
        std::ifstream ifs(p, std::ios::binary);
        return ifs ? std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>()) : std::string();
    };
    std::mt19937 rng(20261217);
    std::normal_distribution<float> nd(0.0f, 0.05f);

    // 1. [Seam #4] Combined unaligned-MoE pooling guard + strict OOB / all-zero / negative diag validation
    {
        amp::AmpHessGroupData dg;
        dg.group_id  = 99;
        dg.rep_name  = "blk.0.ffn_gate_exps.weight";
        dg.K         = 16;
        dg.n_experts = 4;
        dg.kind      = amp::AMP_HESS_DIAG_ONLY;
        dg.diag_f64.assign(4u * 16u, 0.0);
        dg.expert_counts = { 10, 0, 20, 0 };
        for (int c = 0; c < 16; ++c) {
            dg.diag_f64[0u * 16u + (size_t) c] = 2.0 + 0.1 * (double) c;
            dg.diag_f64[2u * 16u + (size_t) c] = 4.0 + 0.2 * (double) c;
        }
        std::vector<double> Hf, hd;
        AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(dg, 0, Hf, hd) && hd.size() == 16u && hd[0] > 1.9,
                  "Seam4: observed diag expert succeeds");
        AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(dg, 1, Hf, hd) && hd.size() == 16u &&
                  std::fabs(hd[0] - (10.0 * 2.0 + 20.0 * 4.0) / 30.0) < 1e-9,
                  "Seam4: unobserved aligned diag expert falls back to count-weighted pooled diagonal");
        AMP_CHECK(!amp::AmpCalReader::reconstruct_slice_hess(dg, 4, Hf, hd),
                  "Seam4: OOB expert index rejected");

        // Unaligned ffn_down_exps MUST use isotropic prior for unobserved expert (never coordinate-specific pooling!)
        amp::AmpHessGroupData unaligned_dg = dg;
        unaligned_dg.rep_name = "blk.0.ffn_down_exps.weight";
        AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(unaligned_dg, 1, Hf, hd) && hd.size() == 16u &&
                  std::fabs(hd[0] - hd[15]) < 1e-12,
                  "Seam4: unaligned ffn_down_exps unobserved expert gets isotropic scalar prior");

        // All-zero diag group MUST fail (never fabricate 1.0)
        amp::AmpHessGroupData zero_g = dg;
        std::fill(zero_g.diag_f64.begin(), zero_g.diag_f64.end(), 0.0);
        zero_g.expert_counts = { 0, 0, 0, 0 };
        AMP_CHECK(!amp::AmpCalReader::reconstruct_slice_hess(zero_g, 0, Hf, hd),
                  "Seam4: all-zero diag group rejected");

        // Negative diagonal entry MUST fail
        amp::AmpHessGroupData neg_g = dg;
        neg_g.diag_f64[3] = -1.0;
        AMP_CHECK(!amp::AmpCalReader::reconstruct_slice_hess(neg_g, 0, Hf, hd),
                  "Seam4: negative diagonal entry rejected");
    }

    // 2. [Seam #2 / P0-I2 + P1-12] AIF35_V3 / AIF35_V3_128 KL-polish scale patch + two-sided wavefront encode
    {
        for (ggml_type t : { GGML_TYPE_AIF35_V3, GGML_TYPE_AIF35_V3_128 }) {
            const int64_t M = 32, K = 512;
            const size_t nb = ai4_v3_tensor_nbytes(t, M, K);
            std::vector<float> W((size_t) M * (size_t) K);
            for (float & v : W) v = nd(rng);
            std::vector<uint8_t> enc(nb, 0u);
            ai4_v3_encode_opts eo;
            eo.refine_passes = 2;
            eo.mm_iters = 1;
            AMP_CHECK(ai4_v3_cpu_encode_tensor_ex(t, W.data(), M, K, nullptr, nullptr, eo, enc.data(), nb),
                      "Seam2: AIF35_V3 CPU encode succeeds");
            std::vector<float> deq0((size_t) M * (size_t) K);
            for (int64_t g = 0; g < M / 16; ++g) {
                AMP_CHECK(ggml_ai4_dequantize_slab(t, enc.data(), K, g, deq0.data() + (size_t) g * 16u * (size_t) K),
                          "Seam2: AIF35_V3 dequant before scale patch");
            }
            std::vector<float> rmul((size_t) M);
            for (int64_t r = 0; r < M; ++r) rmul[(size_t) r] = 0.85f + 0.01f * (float) r;
            AMP_CHECK(amp::amp_scale_v3_tensor_rows_inplace(t, M, K, enc.data(), nb, rmul.data()),
                      "Seam2: amp_scale_v3_tensor_rows_inplace supports AIF35_V3/128");
            std::vector<float> deq1((size_t) M * (size_t) K);
            for (int64_t g = 0; g < M / 16; ++g) {
                AMP_CHECK(ggml_ai4_dequantize_slab(t, enc.data(), K, g, deq1.data() + (size_t) g * 16u * (size_t) K),
                          "Seam2: AIF35_V3 dequant after scale patch");
            }
            double max_rel = 0.0;
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t c = 0; c < K; ++c) {
                    const double exp_v = (double) deq0[(size_t) r * (size_t) K + (size_t) c] * (double) rmul[(size_t) r];
                    const double got_v = (double) deq1[(size_t) r * (size_t) K + (size_t) c];
                    const double denom = std::max(1e-3, std::fabs(exp_v));
                    max_rel = std::max(max_rel, std::fabs(got_v - exp_v) / denom);
                }
            }
            AMP_CHECK(max_rel < 0.02, "Seam2: AIF35_V3 row scale patch matches FP16 scaling");
        }

        // Two-sided wavefront encode on AIF35_V3 (CPU + CUDA)
        {
            const int64_t M = 32, K = 512;
            const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF35_V3, M, K);
            std::vector<float> W((size_t) M * (size_t) K);
            for (float & v : W) v = nd(rng);
            std::vector<double> H_col((size_t) K * (size_t) K, 0.0);
            for (int64_t i = 0; i < K; ++i) H_col[(size_t) i * (size_t) K + (size_t) i] = 1.0 + 0.01 * (double) (i % 17);
            std::vector<double> H_row((size_t) M * (size_t) M, 0.0);
            for (int64_t i = 0; i < M; ++i) H_row[(size_t) i * (size_t) M + (size_t) i] = 2.0;
            for (int64_t i = 0; i < 16; ++i) {
                H_row[(size_t) i * (size_t) M + (size_t) (i + 16)] = 0.8;
                H_row[(size_t) (i + 16) * (size_t) M + (size_t) i] = 0.8;
            }
            ai4_v3_hess_plan cplan;
            ai4_v3_row_hess_plan rplan;
            AMP_CHECK(ai4_v3_build_hess_plan_fp64(H_col.data(), K, 256, GGML_TYPE_AIF35_V3, 0.05, nullptr, cplan),
                      "Seam2: AIF35_V3 col hess plan");
            AMP_CHECK(ai4_v3_build_row_hess_plan_fp64(H_row.data(), M, 16, 0.05, rplan),
                      "Seam2: AIF35_V3 row hess plan");
            ai4_v3_encode_opts eo;
            eo.refine_passes = 2;
            eo.mm_iters = 1;
            std::vector<uint8_t> c_buf(nb, 0u);
            AMP_CHECK(ai4_v3_cpu_encode_tensor_twosided(GGML_TYPE_AIF35_V3, W.data(), M, K, &cplan, &rplan, nullptr, eo, c_buf.data(), nb),
                      "Seam2: AIF35_V3 CPU two-sided encode succeeds");
            const auto st_c = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W.data(), c_buf.data(), nb, M, K, 0.96, true);
            AMP_CHECK(st_c.ok && st_c.nan_count == 0, "Seam2: AIF35_V3 CPU two-sided verify passes");
#ifdef GGML_USE_CUDA
            if (!cpu_only) {
                std::vector<uint8_t> g_buf(nb, 0u);
                float ms = 0.0f;
                AMP_CHECK(ai4_v3_cuda_encode_tensor_twosided(GGML_TYPE_AIF35_V3, W.data(), M, K, &cplan, &rplan, nullptr, eo, g_buf.data(), nb, &ms) == 0,
                          "Seam2: AIF35_V3 CUDA two-sided encode succeeds");
                const auto st_g = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIF35_V3, W.data(), g_buf.data(), nb, M, K, 0.96, true);
                AMP_CHECK(st_g.ok && st_g.nan_count == 0 && std::fabs(st_g.sqnr_db - st_c.sqnr_db) < 0.35,
                          "Seam2: AIF35_V3 CUDA two-sided matches CPU SQNR with 0 NaNs");
            }
#endif
        }
    }

    // 3. [Seam #1 + #3] B1 --dump-plan -> --plan-file round-trip + B2 raw routing counts + B2+YAQA + --target-bytes
    if (fs::exists(q_exe)) {
        const fs::path moe_src = work / "tiny_qwen4exp_unified.gguf";
        {
            struct ggml_init_params bp = { 64u * 1024u * 1024u, nullptr, false };
            struct ggml_context * bctx = ggml_init(bp);
            auto make_3d = [&](const char * name, int64_t K, int64_t M, int64_t E) {
                ggml_tensor * t = ggml_new_tensor_3d(bctx, GGML_TYPE_F32, K, M, E);
                ggml_set_name(t, name);
                float * p = reinterpret_cast<float *>(t->data);
                for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = nd(rng);
                return t;
            };
            auto make_2d = [&](const char * name, int64_t K, int64_t M) {
                ggml_tensor * t = (M == 1) ? ggml_new_tensor_1d(bctx, GGML_TYPE_F32, K)
                                           : ggml_new_tensor_2d(bctx, GGML_TYPE_F32, K, M);
                ggml_set_name(t, name);
                float * p = reinterpret_cast<float *>(t->data);
                for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = (M == 1) ? 1.0f : nd(rng);
                return t;
            };
            struct gguf_context * mgf = gguf_init_empty();
            gguf_set_val_str(mgf, "general.architecture", "qwen4exp");
            gguf_set_val_u32(mgf, "qwen4exp.block_count", 1u);
            gguf_set_val_u32(mgf, "qwen4exp.expert_used_count", 2u); // B2 checks routed events == tokens x top-k
            gguf_set_val_u32(mgf, "qwen4exp.attention.head_count_kv", 4u);
            gguf_set_val_u32(mgf, "qwen4exp.attention.key_length", 128u);
            gguf_add_tensor(mgf, make_2d("token_embd.weight", 512, 64));
            gguf_add_tensor(mgf, make_2d("output_norm.weight", 512, 1));
            gguf_add_tensor(mgf, make_2d("output.weight", 512, 64));
            gguf_add_tensor(mgf, make_2d("blk.0.attn_norm.weight", 512, 1));
            gguf_add_tensor(mgf, make_3d("blk.0.ffn_gate_up_exps.weight", 512, 128, 8));
            gguf_add_tensor(mgf, make_3d("blk.0.ffn_down_exps.weight",    512,  64, 8));
            gguf_write_to_file(mgf, moe_src.string().c_str(), false);
            gguf_free(mgf);
            ggml_free(bctx);
        }

        // Build .ampcal v3 with diverged raw vs Kish counts (shared by 3A B1 plan round-trip and 3B B2 tests)
        const fs::path cal_v3 = work / "b2_raw_vs_kish.ampcal";
        {
            std::array<uint8_t, 32> msha{};
            uint64_t msz = 0;
            AMP_CHECK(amp::fingerprint_gguf_header(moe_src.string(), msha, msz), "Seam3: fingerprint moe_src");
            amp::AmpCalMetadata meta;
            meta.arch = "qwen4exp";
            meta.model_file_size = msz;
            meta.model_sha256 = msha;
            meta.n_tokens_cal = 512;
            meta.n_chunks = 1;
            meta.n_layers = 1;
            amp::AmpTensorRecord tr0;
            tr0.name = "blk.0.ffn_gate_up_exps.weight"; tr0.ne[0] = 512; tr0.ne[1] = 128; tr0.ne[2] = 8; tr0.ne[3] = 1;
            tr0.layer_idx = 0; tr0.hess_group_id = 0; tr0.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN; tr0.is_moe_3d = 1;
            amp::AmpTensorRecord tr1;
            tr1.name = "blk.0.ffn_down_exps.weight"; tr1.ne[0] = 512; tr1.ne[1] = 64; tr1.ne[2] = 8; tr1.ne[3] = 1;
            tr1.layer_idx = 0; tr1.hess_group_id = 1; tr1.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN; tr1.is_moe_3d = 1;
            meta.topology.tensors = { tr0, tr1 };
            for (const auto & tr : meta.topology.tensors) {
                amp::AmpProbeRecord pr; pr.tensor_name = tr.name; pr.probe_rel_mse = 0.01; pr.delta_kld = 0.002; pr.layer_idx = tr.layer_idx; pr.is_measured = 1u;
                meta.probes.push_back(pr);
            }

            // Experts 6 and 7 have HIGHEST raw counts (500, 400) but LOW Kish n_eff (20, 25);
            // Experts 0 and 1 have LOWER raw counts (100, 90) but HIGHER Kish n_eff (95, 85).
            // B2 hot bucket (top 2 of 8 = 0.25) MUST pick experts 6 and 7!
            auto make_dg = [&](uint32_t gid, const std::string & nm) {
                amp::AmpHessGroupData g;
                g.group_id = gid; g.rep_name = nm; g.K = 512; g.n_experts = 8; g.kind = amp::AMP_HESS_DIAG_ONLY;
                g.shared_ntok = 512.0;
                g.diag_f64.assign(8u * 512u, 2.0);
                g.expert_counts     = { 95, 85, 50, 50, 50, 50,  20,  25 }; // Kish n_eff
                g.raw_expert_counts = { 100, 90, 40, 40, 40, 40, 350, 324 }; // Raw routing counts; total 1024 = 512 tokens x top-2
                return g;
            };
            amp::AmpCalWriter w;
            std::string cerr;
            AMP_CHECK(w.open(cal_v3.string(), meta, &cerr) &&
                      w.write_hess_group(make_dg(0, tr0.name), &cerr) &&
                      w.write_hess_group(make_dg(1, tr1.name), &cerr) &&
                      w.finalize(meta, &cerr), "Seam3: write v3 .ampcal with separate raw/Kish counts");
        }

        // 3A. [P0-I1] B1 --dump-plan -> --plan-file round-trip with 3D AIT*_U2_512 + reject 640-K U2 even under --force-plan
        const fs::path b1_plan = work / "b1_plan.txt";
        const fs::path b1_log  = work / "b1_plan.log";
        const int rc_dump = run_shell("\"" + q_exe.string() + "\" -m \"" + moe_src.string() +
                                      "\" --cal \"" + cal_v3.string() + "\" --bpw 4.05 --allow-exp-formats --dry-run --dump-plan \"" +
                                      b1_plan.string() + "\" > \"" + b1_log.string() + "\" 2>&1");
        const std::string plan_txt = read_all(b1_plan);
        AMP_CHECK(rc_dump == 0 && plan_txt.find("u2_512") != std::string::npos,
                  "P0-I1: B1 auto-allocates U2_512 on 3D MoE K=512 and dumps plan");

        const int rc_reload = run_shell("\"" + q_exe.string() + "\" -m \"" + moe_src.string() +
                                        "\" --cal \"" + cal_v3.string() + "\" --bpw 4.05 --allow-exp-formats --dry-run --plan-file \"" +
                                        b1_plan.string() + "\" > \"" + b1_log.string() + "\" 2>&1");
        AMP_CHECK(rc_reload == 0, "P0-I1: --plan-file reloads dumped 3D U2_512 plan cleanly");

        const fs::path bad_u2_plan = work / "bad_u2_640.txt";
        {
            std::ofstream ofs(bad_u2_plan);
            ofs << "blk.0.ffn_down_exps.weight AIT3_U2\n";
        }
        const int rc_bad_u2 = run_shell("\"" + q_exe.string() + "\" -m \"" + moe_src.string() +
                                        "\" --cal \"" + cal_v3.string() + "\" --bpw 3.1 --dry-run --force-plan --plan-file \"" +
                                        bad_u2_plan.string() + "\" > \"" + b1_log.string() + "\" 2>&1");
        AMP_CHECK(rc_bad_u2 != 0, "P0-I1: 640-K AIT3_U2 on 3D MoE rejected even with --force-plan");

        // 3B. [P1-13 + P0-I3 + P1-14] B2 encode with raw routing counts + AMPB2S03 resume + --target-bytes guard

        const fs::path b2_out  = work / "b2_raw_ranked.gguf";
        const fs::path b2_out2 = work / "b2_raw_ranked_resumed.gguf";
        const fs::path b2_work = work / "b2_work";
        const fs::path b2_log  = work / "b2_run.log";
        const std::string b2_cmd = "\"" + q_exe.string() + "\" -m \"" + moe_src.string() +
                                   "\" --cal \"" + cal_v3.string() + "\" --work-dir \"" + b2_work.string() +
                                   "\" --bpw 3.5 --quality fast --draft-encode --smoke-tokens 0 --no-fold "
                                   "--moe-bucket-split 0.25 --moe-bucket-hot-type aif35_v3 --moe-bucket-cold-type ait2_u2_512" +
                                   (cpu_only ? " --cpu-only -t 4" : "");
        AMP_CHECK(run_shell(b2_cmd + " --keep-work -o \"" + b2_out.string() + "\" > \"" + b2_log.string() + "\" 2>&1") == 0,
                  "Seam3: B2 encode with AIF35_V3 hot + AIT2_U2_512 cold + v3 .ampcal exits 0");
        AMP_CHECK(read_all(b2_log).find("YAQA factors consumed by 0 tensor(s)") != std::string::npos,
                  "an encode without YAQA factors reports 0 YAQA tensors (negative control for the applied counter)");

        // Verify perm[6] and perm[7] are HOT (bit 15 == 0), while perm[0] and perm[1] are COLD (bit 15 != 0)!
        {
            struct ggml_context * bg = nullptr;
            struct gguf_init_params bgp = { false, &bg };
            struct gguf_context * bgf = gguf_init_from_file(b2_out.string().c_str(), bgp);
            AMP_CHECK(bgf && bg, "Seam3: B2 output GGUF loads");
            if (bgf && bg) {
                const ggml_tensor * perm = ggml_get_tensor(bg, "blk.0.ffn_exps_perm.weight");
                const ggml_tensor * gu_h = ggml_get_tensor(bg, "blk.0.ffn_gate_up_exps_hot.weight");
                AMP_CHECK(perm && perm->type == GGML_TYPE_I16 && perm->ne[0] == 8, "Seam3: perm I16[8] present");
                AMP_CHECK(gu_h && gu_h->type == GGML_TYPE_AIF35_V3 && gu_h->ne[2] == 2, "Seam3: hot bucket is AIF35_V3[2]");
                if (perm && perm->data) {
                    const uint16_t * p = reinterpret_cast<const uint16_t *>(perm->data);
                    AMP_CHECK((p[6] & 0x8000u) == 0u && (p[7] & 0x8000u) == 0u &&
                              (p[0] & 0x8000u) != 0u && (p[1] & 0x8000u) != 0u,
                              "P1-13: B2 hot-expert ranking used RAW routing counts (experts 6,7 hot), NOT Kish n_eff");
                }
                gguf_free(bgf);
                ggml_free(bg);
            }
        }

        // Verify .b2shard (AMPB2S03) resumes byte-identically
        const int rc_res = run_shell(b2_cmd + " -o \"" + b2_out2.string() + "\" > \"" + b2_log.string() + "\" 2>&1");
        const std::string res_log = read_all(b2_log);
        AMP_CHECK(rc_res == 0 && res_log.find("encoded=0 resumed=") != std::string::npos &&
                  read_all(b2_out) == read_all(b2_out2),
                  "P0-I3: unified AMPB2S03 .b2shard resumes byte-identically");

        // [P1-14] Verify explicit --target-bytes hard-rejects B2 post-split overrun!
        const int rc_tb = run_shell("\"" + q_exe.string() + "\" -m \"" + moe_src.string() +
                                    "\" --cal \"" + cal_v3.string() + "\" --target-bytes 16900000 --dry-run "
                                    "--moe-bucket-split 0.50 --moe-bucket-hot-type ai8h --moe-bucket-cold-type ai65nl > \"" + // hot ai8h (8.25 bpw) / cold ai65nl (6.625 bpw) overruns budget
                                    b2_log.string() + "\" 2>&1");
        // on this tiny fixture the budget is already refused by the allocator (16.2 MiB fixed + header > 16.1 MiB); the old assertion only checked rc != 0
        AMP_CHECK(rc_tb != 0 && (read_all(b2_log).find("exceeds explicit --target-bytes") != std::string::npos || read_all(b2_log).find("infeasible budget") != std::string::npos), "P1-14: explicit --target-bytes hard-rejects B2 post-split byte budget overrun");
    }

    fs::remove_all(work, ec);
    printf("  [PASS] test_v10_unified_integration_seams (P0-I1 B1 plan round-trip, P0-I2/P1-12 AIF35 scale/2-sided, P0-I3/P1-13/P1-14 B2 raw-counts/b2shard/target-bytes, Seam4 cal guards)\n");
}


// Sibling tool next to the test binary, with the Windows suffix.
static std::filesystem::path m5_sibling_exe(const std::string & self_exe, const char * name) {
    std::filesystem::path p = std::filesystem::path(self_exe).parent_path() / name;
#if defined(_WIN32)
    p += ".exe";
#endif
    return p;
}

// Unique per invocation: two test processes at once must not share or delete each other's files.
static std::filesystem::path m5_unique_test_dir(const char * tag) {
    std::random_device rd;
    const auto t = std::chrono::steady_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() / (std::string(tag) + "_" + std::to_string((long long) t) + "_" + std::to_string(rd()));
}

// NemoChonk tiers, MXFP4 -> NVFP4 repack exactness and the per-expert hot/cold allocator.
// Mirrors tools/m5/m5_plan_ref.py and m5_repack_ref.py.
static void test_m5_tiers_repack_and_alloc() {
    using namespace amp;
    AmpM5ExpertShape nano;   // 768 x 4096, 512 experts

    // --- tier shapes: 256-wide fits both matrices, 512-wide shared headers fit only the 4096 side, refusal is plain
    AmpM5Tier t;
    std::string err;
    AMP_CHECK(amp_m5_find_tier("aif25", t, &err) && amp_m5_validate_tier(t, nano, &err), "aif25 fits 768 and 4096");
    AMP_CHECK(amp_m5_find_tier("ait2", t, &err)  && amp_m5_validate_tier(t, nano, &err), "ait2 (_U) fits both");
    AMP_CHECK(amp_m5_find_tier("ait2m", t, &err) && amp_m5_validate_tier(t, nano, &err), "ait2m: _U up, U2_512 down");
    AmpM5Tier bad = t;
    bad.name = "bad"; bad.t_up = GGML_TYPE_AIT2_U2_512; bad.t_down = GGML_TYPE_AIT2_U2_512;
    err.clear();
    AMP_CHECK(!amp_m5_validate_tier(bad, nano, &err), "U2_512 on the 768-wide matrix must be refused");
    AMP_CHECK(err.find("K=768") != std::string::npos && err.find("512") != std::string::npos, "refusal names the shape and the rule");
    AMP_CHECK(!amp_m5_find_tier("nope", t, &err) && err.find("valid:") != std::string::npos, "unknown tier lists the valid ones");
    AmpM5Tier mx, aif25;
    AMP_CHECK(amp_m5_find_tier("mx4", mx, nullptr) && amp_m5_find_tier("aif25", aif25, nullptr), "tier lookup");
    AMP_CHECK(amp_m5_tier_expert_bytes(mx, nano) == 2u * (uint64_t) 768 * 4096 / 32u * 17u, "mxfp4 expert bytes = 2 matrices x 17 B per 32 weights");

    // --- repack: exact when the scales sit in the UE4M3 window, identical dequantised floats
    uint32_t rng = 12345u;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    const int64_t K = 256, M = 4;
    const size_t mx_bytes = (size_t) M * (size_t) (K / 32) * 17u, nv_bytes = (size_t) M * (size_t) (K / 64) * 36u;
    std::vector<uint8_t> src(mx_bytes), dst(nv_bytes);
    auto fill = [&](int p_lo, int p_hi) {
        for (size_t b = 0; b < mx_bytes / 17; ++b) {
            src[b * 17] = (uint8_t) (128 + p_lo + (int) (rnd() % (uint32_t) (p_hi - p_lo + 1)));
            for (int j = 1; j <= 16; ++j) src[b * 17 + j] = (uint8_t) (rnd() & 0xFF);
        }
    };
    const ggml_type_traits * tmx = ggml_get_type_traits(GGML_TYPE_MXFP4);
    const ggml_type_traits * tnv = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<float> a((size_t) (M * K)), b((size_t) (M * K));
    AmpM5RepackReport rep;
    fill(-10, 7);
    AMP_CHECK(amp_m5_mxfp4_to_nvfp4(src.data(), K, M, AMP_M5_SHIFT_NONE, true, dst.data(), rep, &err), "repack in-window");
    AMP_CHECK(rep.exact && rep.shift_pow2 == 0 && !rep.needs_scale, "in-window repack is exact with no scale tensor");
    tmx->to_float(src.data(), a.data(), M * K);
    tnv->to_float(dst.data(), b.data(), M * K);
    AMP_CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, "exact repack dequantises to identical floats");

    // scales 2^-30 .. 2^-14: not exact without a shift, exact with a per-expert power-of-two scale
    fill(-30, -14);
    AMP_CHECK(amp_m5_mxfp4_analyze(src.data(), K, M, AMP_M5_SHIFT_NONE, true, rep, &err) && !rep.exact && rep.n_flushed > 0, "below-window scales are reported inexact");
    AMP_CHECK(amp_m5_mxfp4_to_nvfp4(src.data(), K, M, AMP_M5_SHIFT_POW2, true, dst.data(), rep, &err) && rep.exact && rep.needs_scale, "pow2 shift rescues spread <= 17");
    tmx->to_float(src.data(), a.data(), M * K);
    tnv->to_float(dst.data(), b.data(), M * K);
    bool shifted_ok = true;
    for (size_t i = 0; i < a.size(); ++i) {
        if ((double) a[i] * std::ldexp(1.0, rep.shift_pow2) != (double) b[i]) { shifted_ok = false; break; }
    }
    AMP_CHECK(shifted_ok, "shifted repack equals the source times 2^t exactly");

    // spread 22 binades: never silent, counted and flushed
    for (size_t bl = 0; bl < mx_bytes / 17; ++bl) src[bl * 17] = (uint8_t) (128 + ((bl % 2 == 0) ? -5 : -27));
    AMP_CHECK(amp_m5_mxfp4_to_nvfp4(src.data(), K, M, AMP_M5_SHIFT_POW2, true, dst.data(), rep, &err), "wide spread still repacks");
    AMP_CHECK(!rep.exact && rep.n_flushed > 0 && rep.energy_lost_rel > 0.0 && rep.energy_lost_rel < 1e-9, "wide spread flagged inexact with a tiny lost energy");

    // --- allocator
    std::vector<AmpM5LayerInput> layers;
    uint32_t lcg = 99u;
    auto u01 = [&]() { lcg = lcg * 1664525u + 1013904223u; return (double) (lcg >> 8) / (double) (1u << 24); };
    const int E = 512, NL = 28;
    for (int l = 0; l < NL; ++l) {
        AmpM5LayerInput L;
        L.layer_idx = l;
        L.sens = 0.5 + u01();
        const double alpha = 1.1 * (0.4 + 1.6 * u01());
        std::vector<int> perm((size_t) E);
        for (int e = 0; e < E; ++e) perm[(size_t) e] = e;
        for (int e = E - 1; e > 0; --e) std::swap(perm[(size_t) e], perm[(size_t) (u01() * (e + 1)) % (size_t) (e + 1)]);
        L.usage.assign((size_t) E, 0.0);
        for (int r = 0; r < E; ++r) L.usage[(size_t) perm[(size_t) r]] = 1e6 / std::pow((double) (r + 1), alpha);
        L.err_hot.assign((size_t) E, 0.0);
        L.err_cold.resize((size_t) E);
        for (int e = 0; e < E; ++e) L.err_cold[(size_t) e] = 0.8 + 0.4 * u01();
        layers.push_back(std::move(L));
    }
    AmpM5AllocOptions opt;
    opt.bytes_hot  = amp_m5_tier_expert_bytes(mx, nano);
    opt.bytes_cold = amp_m5_tier_expert_bytes(aif25, nano);
    const double w = 2.0 * 768.0 * 4096.0;
    opt.budget_bytes = (uint64_t) (NL * E * w * 3.26 / 8.0);
    AmpM5Plan p1, p2, wl;
    AMP_CHECK(amp_m5_plan_experts(layers, opt, p1, &err), "plan at 3.26 bits/expert");
    AMP_CHECK(p1.bytes <= opt.budget_bytes && opt.budget_bytes - p1.bytes < (uint64_t) opt.hot_step * (opt.bytes_hot - opt.bytes_cold), "plan hits the byte budget within one step");
    int64_t mn = 1 << 30, mxn = 0;
    bool both = true;
    for (const auto & lp : p1.layers) { mn = std::min(mn, lp.n_hot); mxn = std::max(mxn, lp.n_hot); both = both && lp.n_hot > 0 && lp.n_cold > 0 && lp.n_hot % opt.hot_step == 0 && lp.perm.size() == (size_t) E; }
    AMP_CHECK(both, "every layer keeps both groups with hot counts in whole steps");
    AMP_CHECK(mn != mxn, "hot count varies between layers");
    AMP_CHECK(amp_m5_plan_whole_layer(layers, opt, wl, &err) && wl.bytes <= opt.budget_bytes, "whole-layer baseline");
    AMP_CHECK(p1.loss < wl.loss, "per-expert plan beats the whole-layer assignment on the same objective");
    AMP_CHECK(amp_m5_plan_experts(layers, opt, p2, &err), "second plan");
    bool same = p1.bytes == p2.bytes && p1.layers.size() == p2.layers.size();
    for (size_t i = 0; same && i < p1.layers.size(); ++i) same = p1.layers[i].is_hot == p2.layers[i].is_hot && p1.layers[i].perm == p2.layers[i].perm;
    AMP_CHECK(same, "plan is deterministic");
    std::vector<uint8_t> none(E, 0);
    std::vector<uint16_t> pm;
    AMP_CHECK(!amp_m5_build_perm(none, pm, nullptr, nullptr, &err), "all-cold layer refused (both groups required)");
    AmpM5AllocOptions tight = opt;
    tight.budget_bytes = 1;
    AMP_CHECK(!amp_m5_plan_experts(layers, tight, p2, &err) && err.find("floor") != std::string::npos, "impossible budget is refused plainly");

    // plan file round trip
    const fs::path pf_dir = m5_unique_test_dir("m5_plan_roundtrip");
    std::error_code ec_dir;
    fs::create_directories(pf_dir, ec_dir);
    const std::string pf = (pf_dir / "plan.m5plan").string();
    p1.tier_hot = "mx4"; p1.tier_cold = "aif25";
    AmpM5Plan back;
    int64_t lat = 0, ffd = 0;
    AMP_CHECK(amp_m5_write_plan(pf, p1, 768, 4096, &err) && amp_m5_read_plan(pf, back, &lat, &ffd, &err), "plan file round trip");
    AMP_CHECK(lat == 768 && ffd == 4096 && back.layers.size() == p1.layers.size() && back.layers[3].perm == p1.layers[3].perm, "plan file keeps shape and perm");
    AMP_CHECK(amp_m5_write_plan(pf, p1, 768, 4096, &err), "plan file can be rewritten over an existing one (atomic replace)");
    AMP_CHECK(back.n_hot_total == p1.n_hot_total && back.n_cold_total == p1.n_cold_total && back.n_hot_total > 0, "read plan accumulates hot and cold totals");
    std::error_code ec;
    fs::remove_all(pf_dir, ec);

    // signed gains: the hot tier is WORSE for expert 0 (a lossy repack); it must stay cold, and the plan may use fewer bytes than the budget
    {
        AmpM5LayerInput L;
        L.layer_idx = 0; L.usage = { 1.0, 1.0, 1.0 }; L.sens = 1.0;
        L.err_hot = { 0.90, 0.02, 0.0 }; L.err_cold = { 0.01, 0.01, 0.10 };
        AmpM5AllocOptions o;
        o.bytes_hot = 10; o.bytes_cold = 4; o.hot_step = 1; o.min_hot = 1; o.min_cold = 1;
        o.budget_bytes = 3 * 4 + 2 * 6; // room for two hot experts
        AmpM5Plan pn;
        AMP_CHECK(amp_m5_plan_experts({ L }, o, pn, &err), "negative-gain plan");
        AMP_CHECK(pn.layers[0].is_hot == std::vector<uint8_t>({ 0, 0, 1 }) && std::fabs(pn.loss - 0.02) < 1e-12,
                  "only the expert that gains is hot; a worse hot tier is never bought (loss 0.02, not 0.91)");
    }
    printf("  [PASS] test_m5_tiers_repack_and_alloc (tier shapes + refusals, MXFP4->NVFP4 exactness, per-expert plan budget/both-groups/beats whole-layer/deterministic)\n");
}

// End to end through the CLI on a tiny NemoChonk-shaped GGUF: native copy is byte exact, NVFP4 repack is
// exact and carries its scale tensor, a wide scale spread is refused, the report lists every expert matrix.
// Needs llama-amp-quantize next to this binary.
static void test_m5_encode_cli(const std::string & self_exe, bool cpu_only) {
    namespace f = std::filesystem;
    const f::path work = m5_unique_test_dir("test_amp_quant_m5_cli");
    std::error_code ec;
    f::create_directories(work, ec);
    const f::path q_exe = f::path(self_exe).parent_path() /
#if defined(_WIN32)
        "llama-amp-quantize.exe";
#else
        "llama-amp-quantize";
#endif
    if (!f::exists(q_exe)) {
        AMP_CHECK(false, "test_m5_encode_cli needs llama-amp-quantize next to the test binary (build it): a green run must mean the CLI ran");
        return;
    }
    auto run_shell = [](const std::string & cmd) -> int { return run_cmd(cmd.c_str()); };
    auto read_all = [](const f::path & p) -> std::string {
        std::ifstream ifs(p, std::ios::binary);
        return ifs ? std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>()) : std::string();
    };
    const int64_t LAT = 256, FF = 256, E = 28, NL = 2;
    uint32_t rng = 777u;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return rng >> 8; };

    auto make_src = [&](const f::path & out, bool wide, bool scale_collision = false, int meta_kind = 0) { // meta_kind: 0 u32, 1 i32, 2 string
        struct ggml_init_params ip = { 96u * 1024u * 1024u, nullptr, false };
        struct ggml_context * c = ggml_init(ip);
        struct gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "nemochonk");
        gguf_set_val_u32(g, "nemochonk.block_count", (uint32_t) NL);
        gguf_set_val_u32(g, "nemochonk.attention.head_count_kv", 1u);
        gguf_set_val_u32(g, "nemochonk.attention.key_length", 256u);
        auto f32 = [&](const char * name, int64_t k, int64_t m) {
            ggml_tensor * t = (m == 1) ? ggml_new_tensor_1d(c, GGML_TYPE_F32, k) : ggml_new_tensor_2d(c, GGML_TYPE_F32, k, m);
            ggml_set_name(t, name);
            float * d = (float *) t->data;
            for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = (m == 1) ? 1.0f : ((float) (rnd() % 2001) - 1000.0f) * 1e-4f;
            gguf_add_tensor(g, t);
        };
        f32("token_embd.weight", LAT, 64);
        f32("output_norm.weight", LAT, 1);
        f32("output.weight", LAT, 64);
        for (int64_t l = 0; l < NL; ++l) {
            f32(("blk." + std::to_string(l) + ".attn_norm.weight").c_str(), LAT, 1);
            for (int kind = 1; kind <= 2; ++kind) {
                const int64_t K = kind == 1 ? LAT : FF, M = kind == 1 ? FF : LAT;
                ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_MXFP4, K, M, E);
                ggml_set_name(t, ("blk." + std::to_string(l) + (kind == 1 ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight")).c_str());
                uint8_t * d = (uint8_t *) t->data;
                const size_t nblk = ggml_nbytes(t) / 17u;
                for (size_t b = 0; b < nblk; ++b) {
                    int code = 121 + (int) (rnd() % 8u);                 // 2^-7 .. 2^0, inside the NVFP4 scale window
                    if (wide && l == 1 && kind == 1) code = (b % 2 == 0) ? 90 : 135; // 45 binades apart: cannot repack exactly
                    d[b * 17] = (uint8_t) code;
                    for (int j = 1; j <= 16; ++j) d[b * 17 + j] = (uint8_t) (rnd() & 0xFF);
                }
                gguf_add_tensor(g, t);
            }
        }
        if (meta_kind == 0)      gguf_set_val_u32(g, "nemochonk.expert_count", (uint32_t) E);
        else if (meta_kind == 1) gguf_set_val_i32(g, "nemochonk.expert_count", (int32_t) E);
        else                     gguf_set_val_str(g, "nemochonk.expert_count", "sixty-four");
        if (scale_collision) f32("blk.0.ffn_up_exps_hot.scale", 8, 1);
        gguf_write_to_file(g, out.string().c_str(), false);
        gguf_free(g);
        ggml_free(c);
    };
    const f::path src_ok = work / "src_ok.gguf", src_wide = work / "src_wide.gguf", src_coll = work / "src_coll.gguf";
    make_src(src_ok, false);
    make_src(src_wide, true);
    make_src(src_coll, false, true);
    const f::path src_i32 = work / "src_i32.gguf", src_str = work / "src_str.gguf";
    make_src(src_i32, false, false, 1);
    make_src(src_str, false, false, 2);

    auto write_plan = [&](const f::path & out, const char * hot) {
        amp::AmpM5Plan plan;
        plan.tier_hot = hot; plan.tier_cold = "aif25";
        for (int64_t l = 0; l < NL; ++l) {
            amp::AmpM5LayerPlan lp;
            lp.layer_idx = (int32_t) l; lp.n_expert = E;
            lp.is_hot.assign((size_t) E, 0);
            for (int64_t e = 0; e < E; ++e) lp.is_hot[(size_t) e] = (l == 0) ? (e < 24) : (e < 20);
            std::string err;
            if (!amp::amp_m5_build_perm(lp.is_hot, lp.perm, &lp.n_hot, &lp.n_cold, &err)) { AMP_CHECK(false, "test plan perm"); return false; }
            plan.layers.push_back(std::move(lp));
        }
        std::string err;
        { // the plan records and the loader recomputes its payload bytes
            amp::AmpM5ExpertShape sh; sh.latent = LAT; sh.ff = FF; sh.n_expert = E;
            amp::AmpM5Tier th, tc;
            if (!amp::amp_m5_find_tier(plan.tier_hot, th, &err) || !amp::amp_m5_find_tier(plan.tier_cold, tc, &err)) return false;
            for (const auto & lp : plan.layers) plan.bytes += (uint64_t) lp.n_hot * amp::amp_m5_tier_expert_bytes(th, sh) + (uint64_t) lp.n_cold * amp::amp_m5_tier_expert_bytes(tc, sh);
            plan.budget = plan.bytes;
        }
        return amp::amp_m5_write_plan(out.string(), plan, LAT, FF, &err);
    };
    const f::path plan_mx = work / "mx.m5plan", plan_nv = work / "nv.m5plan";
    AMP_CHECK(write_plan(plan_mx, "mx4") && write_plan(plan_nv, "nv4"), "write test plans");

    const std::string base = "\"" + q_exe.string() + "\" --no-cal --allow-unweighted --no-fold --quality fast --smoke-tokens 0 --bpw 4 --keep-structural-full --draft-encode --allow-unbound-m5-plan" + // these hand-written plans carry no evidence; binding is tested in test-encfix-b
                             std::string(cpu_only ? " --cpu-only -t 4" : "");
    // A. native hot tier: bytes of every hot expert equal the source bytes; hot count differs per layer
    const f::path out_a = work / "a.gguf", rep_a = work / "a.tsv", log_a = work / "a.log";
    AMP_CHECK(run_shell(base + " -m \"" + src_ok.string() + "\" --m5-plan \"" + plan_mx.string() + "\" --m5-report \"" + rep_a.string() +
                        "\" -o \"" + out_a.string() + "\" > \"" + log_a.string() + "\" 2>&1") == 0, "M5 CLI: native hot + AIF25_V3 cold encode exits 0");
    AMP_CHECK(read_all(log_a).find("[M5] ENGAGED") != std::string::npos && read_all(log_a).find("PLAN LOADED") != std::string::npos,
              "M5 CLI: PLAN LOADED at start, ENGAGED only after the buckets were processed");
    {
        const f::path dlog = work / "dry.log";
        run_shell(base + " -m \"" + src_ok.string() + "\" --m5-plan \"" + plan_mx.string() + "\" --dry-run > \"" + dlog.string() + "\" 2>&1");
        AMP_CHECK(read_all(dlog).find("[M5] ENGAGED") == std::string::npos, "M5 CLI: a dry run never prints ENGAGED");
    }
    {
        struct ggml_context * sc = nullptr; struct gguf_init_params sp = { false, &sc };
        struct gguf_context * sg = gguf_init_from_file(src_ok.string().c_str(), sp);
        struct ggml_context * oc = nullptr; struct gguf_init_params op = { false, &oc };
        struct gguf_context * og = gguf_init_from_file(out_a.string().c_str(), op);
        AMP_CHECK(sg && og && sc && oc, "M5 CLI: source and output load");
        if (sg && og && sc && oc) {
            for (int64_t l = 0; l < NL; ++l) {
                const std::string pre = "blk." + std::to_string(l) + ".";
                const ggml_tensor * perm = ggml_get_tensor(oc, (pre + "ffn_exps_perm.weight").c_str());
                const ggml_tensor * up_h = ggml_get_tensor(oc, (pre + "ffn_up_exps_hot.weight").c_str());
                const ggml_tensor * up_c = ggml_get_tensor(oc, (pre + "ffn_up_exps_cold.weight").c_str());
                const ggml_tensor * up_s = ggml_get_tensor(sc, (pre + "ffn_up_exps.weight").c_str());
                const ggml_tensor * dn_h = ggml_get_tensor(oc, (pre + "ffn_down_exps_hot.weight").c_str());
                const ggml_tensor * dn_s = ggml_get_tensor(sc, (pre + "ffn_down_exps.weight").c_str());
                const ggml_tensor * dn_c = ggml_get_tensor(oc, (pre + "ffn_down_exps_cold.weight").c_str());
                AMP_CHECK(dn_h && dn_s && dn_c && dn_h->type == GGML_TYPE_MXFP4 && dn_c->type == GGML_TYPE_AIF25_V3 && dn_c->ne[2] == E - dn_h->ne[2],
                          "M5 CLI: the down matrix is split with the same perm (hot MXFP4, cold AIF25_V3)");
                AMP_CHECK(perm && up_h && up_c && up_s, "M5 CLI: hot, cold, perm tensors exist for each layer");
                if (!(perm && up_h && up_c && up_s)) continue;
                AMP_CHECK(up_h->type == GGML_TYPE_MXFP4 && up_c->type == GGML_TYPE_AIF25_V3 && up_h->ne[2] == (l == 0 ? 24 : 20),
                          "M5 CLI: tier types and per-layer hot counts as planned (24 vs 20)");
                const uint16_t * pm = (const uint16_t *) perm->data;
                const size_t slice = up_s->nb[2];
                bool same = true;
                for (int64_t e = 0; e < E; ++e) {
                    if (pm[e] & 0x8000u) continue;
                    same = same && std::memcmp((const uint8_t *) up_h->data + (size_t) (pm[e] & 0x7FFFu) * slice,
                                               (const uint8_t *) up_s->data + (size_t) e * slice, slice) == 0;
                }
                if (dn_h && dn_s) {
                    const size_t dslice = dn_s->nb[2];
                    for (int64_t e = 0; e < E; ++e) {
                        if (pm[e] & 0x8000u) continue;
                        same = same && std::memcmp((const uint8_t *) dn_h->data + (size_t) (pm[e] & 0x7FFFu) * dslice,
                                                   (const uint8_t *) dn_s->data + (size_t) e * dslice, dslice) == 0;
                    }
                }
                AMP_CHECK(same, "M5 CLI: every hot expert (up and down) is a byte-exact copy of the native MXFP4 expert");
            }
        }
        if (og) gguf_free(og);
        if (sg) gguf_free(sg);
        if (oc) ggml_free(oc);
        if (sc) ggml_free(sc);
    }
    const std::string rep_txt = read_all(rep_a);
    AMP_CHECK(rep_txt.find("\tmx4\t1\t") != std::string::npos, "M5 CLI: report lists native rows as exact");

    // B. NVFP4 hot tier on in-window scales: exact, carries a scale tensor of ones (also seeds wd_resume for B2)
    const f::path wd_resume = work / "wd_resume";
    const f::path out_b = work / "b.gguf", rep_b = work / "b.tsv", log_b = work / "b.log";
    AMP_CHECK(run_shell(base + " -m \"" + src_ok.string() + "\" --m5-plan \"" + plan_nv.string() + "\" --m5-report \"" + rep_b.string() +
                        "\" --work-dir \"" + wd_resume.string() + "\" --keep-work -o \"" + out_b.string() + "\" > \"" + log_b.string() + "\" 2>&1") == 0, "M5 CLI: NVFP4 hot tier exits 0 on in-window scales");
    AMP_CHECK(read_all(rep_b).find("\tnv4\t1\t0\t") != std::string::npos, "M5 CLI: NVFP4 rows exact with shift 0");
    {
        const std::string rb = read_all(rep_b);
        AMP_CHECK((size_t) std::count(rb.begin(), rb.end(), '\n') == 1u + (size_t) (2 * NL * E), "M5 CLI: one report row per expert matrix (AI+ rows included)");
        AMP_CHECK(rb.find("\taif25\t-\t-") != std::string::npos, "M5 CLI: AI+ rows carry explicit unavailable metrics");
        struct ggml_context * oc = nullptr; struct gguf_init_params op = { false, &oc };
        struct gguf_context * og = gguf_init_from_file(out_b.string().c_str(), op);
        const ggml_tensor * sc = oc ? ggml_get_tensor(oc, "blk.0.ffn_up_exps_hot.scale") : nullptr;
        const ggml_tensor * hb = oc ? ggml_get_tensor(oc, "blk.0.ffn_up_exps_hot.weight") : nullptr;
        AMP_CHECK(sc && hb && sc->type == GGML_TYPE_F32 && hb->type == GGML_TYPE_NVFP4 && sc->ne[0] == 24, "M5 CLI: NVFP4 hot bucket has its F32 scale tensor [n_hot]");
        if (sc) { bool ones = true; for (int64_t i = 0; i < sc->ne[0]; ++i) ones = ones && ((const float *) sc->data)[i] == 1.0f; AMP_CHECK(ones, "M5 CLI: in-window repack needs no shift (scales are 1.0)"); }
        if (og) gguf_free(og);
        if (oc) ggml_free(oc);
    }
    std::error_code lec_dummy;
    // B2. resume: a second run in the same work dir reuses the shards (scales are INSIDE the hashed shard), same bytes, same report
    {
        const f::path wd = wd_resume, out1 = out_b, out2 = work / "r2.gguf", rp1 = rep_b, rp2 = work / "r2.tsv", l2 = work / "r2.log";
        AMP_CHECK(run_shell(base + " -m \"" + src_ok.string() + "\" --m5-plan \"" + plan_nv.string() + "\" --m5-report \"" + rp2.string() + "\" --work-dir \"" + wd.string() +
                            "\" --keep-work -o \"" + out2.string() + "\" > \"" + l2.string() + "\" 2>&1") == 0, "M5 CLI: second run resumes");
        AMP_CHECK(read_all(out1) == read_all(out2) && !read_all(out1).empty(), "M5 CLI: resumed output is byte-identical (weights and scales)");
        AMP_CHECK(read_all(rp1) == read_all(rp2) && read_all(rp2).size() > 200, "M5 CLI: the report survives a resume (rows replayed from the shard)");
        // corrupt one payload byte of one saved shard (blk.0 up = fewest cold experts, header intact): resume must discard it and re-encode cleanly
        {
            int n_bad = 0;
            for (const auto & ent : f::recursive_directory_iterator(wd, lec_dummy)) {
                if (ent.path().extension() != ".b2shard") continue;
                if (ent.path().filename().string().find("blk.0.ffn_up_exps.weight") == std::string::npos) continue;
                std::fstream fs_(ent.path(), std::ios::in | std::ios::out | std::ios::binary);
                fs_.seekg(0, std::ios::end);
                const std::streamoff sz = fs_.tellg();
                char c = 0;
                fs_.seekg(sz - 1); fs_.read(&c, 1);
                c = (char) (c ^ 0x5A);
                fs_.seekp(sz - 1); fs_.write(&c, 1);
                ++n_bad;
            }
            AMP_CHECK(n_bad == 1, "M5 CLI: found blk.0.ffn_up_exps.weight.b2shard to corrupt");
            const f::path out3 = work / "r3.gguf", rp3 = work / "r3.tsv", l3 = work / "r3.log";
            AMP_CHECK(run_shell(base + " -m \"" + src_ok.string() + "\" --m5-plan \"" + plan_nv.string() + "\" --m5-report \"" + rp3.string() + "\" --work-dir \"" + wd.string() +
                                "\" --keep-work -o \"" + out3.string() + "\" > \"" + l3.string() + "\" 2>&1") == 0, "M5 CLI: a corrupt shard is discarded and the tensor re-encoded");
            AMP_CHECK(read_all(out3) == read_all(out1) && read_all(rp3) == read_all(rp1), "M5 CLI: recovery from a corrupt shard gives the same file and the same report (no duplicated rows)");
            // and the next resume works again (the rebuilt shard is good)
            const f::path out4 = work / "r4.gguf", l4 = work / "r4.log";
            AMP_CHECK(run_shell(base + " -m \"" + src_ok.string() + "\" --m5-plan \"" + plan_nv.string() + "\" --work-dir \"" + wd.string() +
                                "\" --keep-work -o \"" + out4.string() + "\" > \"" + l4.string() + "\" 2>&1") == 0 && read_all(out4) == read_all(out1), "M5 CLI: resume works after the recovery");
            // the report may not live inside the managed work directory
            f::path managed;
            for (const auto & ent : f::directory_iterator(wd, lec_dummy)) if (ent.is_directory()) managed = ent.path();
            AMP_CHECK(!managed.empty(), "M5 CLI: managed work dir exists");
            AMP_CHECK(run_shell(base + " -m \"" + src_ok.string() + "\" --m5-plan \"" + plan_nv.string() + "\" --m5-report \"" + (managed / "auto.ampcal").string() + "\" --work-dir \"" + wd.string() +
                                "\" --keep-work -o \"" + (work / "r5.gguf").string() + "\" > \"" + (work / "r5.log").string() + "\" 2>&1") != 0 &&
                      read_all(work / "r5.log").find("managed work directory") != std::string::npos, "M5 CLI: --m5-report inside the managed work directory is refused");
        }
        AMP_CHECK(read_all(l2).find("resumed from shards") != std::string::npos && read_all(l2).find("0 tensors encoded fresh") != std::string::npos, "M5 CLI: ENGAGED line distinguishes resumed from fresh");
    }

    // B3. scale tensor name collides with an existing tensor: a normal diagnostic, not an abort
    {
        const f::path cl = work / "coll.log";
        AMP_CHECK(run_shell(base + " -m \"" + src_coll.string() + "\" --m5-plan \"" + plan_nv.string() + "\" -o \"" + (work / "coll.gguf").string() + "\" > \"" + cl.string() + "\" 2>&1") != 0 &&
                  read_all(cl).find("duplicate") != std::string::npos, "M5 CLI: a pre-existing .scale tensor name is refused with a diagnostic");
    }

    // B4. the report and the scan output must not be able to truncate the model (direct path, symlink, hard link)
    {
        const std::string before = read_all(src_ok);
        const f::path lnk = work / "report_symlink.tsv", hard = work / "report_hard.tsv";
        std::error_code lec;
        f::create_symlink(src_ok, lnk, lec);
        f::create_hard_link(src_ok, hard, lec);
        const char * names[3] = { nullptr, nullptr, nullptr };
        std::string cand[3] = { src_ok.string(), lnk.string(), hard.string() };
        (void) names;
        for (const std::string & rp : cand) {
            AMP_CHECK(run_shell(base + " -m \"" + src_ok.string() + "\" --m5-plan \"" + plan_mx.string() + "\" --m5-report \"" + rp +
                                "\" -o \"" + (work / "alias.gguf").string() + "\" > \"" + (work / "alias.log").string() + "\" 2>&1") != 0, "M5 CLI: --m5-report aliasing the model is refused");
        }
        const f::path scan = m5_sibling_exe(self_exe, "llama-m5-scan");
        AMP_CHECK(f::exists(scan), "test_m5_encode_cli needs llama-m5-scan next to the test binary");
        if (f::exists(scan)) {
            for (const std::string & rp : cand) {
                AMP_CHECK(run_shell("\"" + scan.string() + "\" -m \"" + src_ok.string() + "\" --out \"" + rp + "\" > \"" + (work / "scan.log").string() + "\" 2>&1") != 0, "M5 scan: --out aliasing the model is refused");
            }
        }
        AMP_CHECK(read_all(src_ok) == before && !before.empty(), "M5 CLI: the source model is untouched after every alias attempt");
    }

    // C0. flush accepts what refuse rejects, and the report keeps the loss
    const std::string env_shift =
#if defined(_WIN32)
        "set AMP_M5_ALLOW_SHIFTED_NVFP4=1 && ";
#else
        "AMP_M5_ALLOW_SHIFTED_NVFP4=1 ";
#endif
    {
        const f::path rp = work / "flush.tsv", fl = work / "flush.log";
        AMP_CHECK(run_shell(env_shift + base + " -m \"" + src_wide.string() + "\" --m5-plan \"" + plan_nv.string() + "\" --m5-nvfp4-inexact flush --m5-report \"" + rp.string() +
                            "\" -o \"" + (work / "flush.gguf").string() + "\" > \"" + fl.string() + "\" 2>&1") == 0, "M5 CLI: --m5-nvfp4-inexact flush completes");
        AMP_CHECK(read_all(rp).find("\tnv4\t0\t") != std::string::npos, "M5 CLI: flushed experts are listed as inexact in the report");
    }
    // C. wide spread: refused by default, accepted (and counted) with flush
    const f::path out_c = work / "c.gguf", log_c = work / "c.log";
    AMP_CHECK(run_shell(base + " -m \"" + src_wide.string() + "\" --m5-plan \"" + plan_nv.string() + "\" -o \"" + (work / "c0.gguf").string() +
                        "\" > \"" + (work / "c0.log").string() + "\" 2>&1") != 0 &&
              read_all(work / "c0.log").find("AMP_M5_ALLOW_SHIFTED_NVFP4") != std::string::npos, "M5 CLI: a shifted NVFP4 expert is refused by default");
    AMP_CHECK(run_shell(env_shift + base + " -m \"" + src_wide.string() + "\" --m5-plan \"" + plan_nv.string() + "\" -o \"" + out_c.string() +
                        "\" > \"" + log_c.string() + "\" 2>&1") != 0 &&
              read_all(log_c).find("does not repack to NVFP4 exactly") != std::string::npos, "M5 CLI: inexact NVFP4 repack is refused, never silent");

    // D. plans that do not match are refused with the reason
    {
        std::ofstream o(work / "bad.m5plan");
        o << "M5PLAN 1\ntiers aif25 aif25\nshape 999 4096 64\nlayer 0 64 1\nH" << std::string(63, 'C') << "\n";
    }
    AMP_CHECK(run_shell(base + " -m \"" + src_ok.string() + "\" --m5-plan \"" + (work / "bad.m5plan").string() + "\" --dry-run > \"" +
                        (work / "d.log").string() + "\" 2>&1") != 0 && read_all(work / "d.log").find("does not fit") != std::string::npos, "M5 CLI: a plan for another shape is refused with the rule");
    {
        std::ofstream o(work / "badE.m5plan");
        o << "M5PLAN 1\ntiers mx4 aif25\nshape 256 256 64\nlayer 0 32 1\nH" << std::string(31, 'C') << "\n";
    }
    AMP_CHECK(run_shell(base + " -m \"" + src_ok.string() + "\" --m5-plan \"" + (work / "badE.m5plan").string() + "\" --dry-run > \"" +
                        (work / "e.log").string() + "\" 2>&1") != 0 && read_all(work / "e.log").find("shape line says") != std::string::npos, "M5 CLI: a layer with another expert count than the shape line is refused");
    {   // model metadata says 28 experts, plan declares 32 in every layer: refused against the model
        std::ofstream o(work / "badM.m5plan");
        o << "M5PLAN 1\ntiers mx4 aif25\nshape 256 256 32\nlayer 0 32 1\nH" << std::string(31, 'C') << "\nlayer 1 32 1\nH" << std::string(31, 'C') << "\n";
    }
    AMP_CHECK(run_shell(base + " -m \"" + src_ok.string() + "\" --m5-plan \"" + (work / "badM.m5plan").string() + "\" --dry-run > \"" +
                        (work / "m.log").string() + "\" 2>&1") != 0 && read_all(work / "m.log").find("expert_count") != std::string::npos, "M5 CLI: plan expert count checked against the model's expert_count");

    // D2. --m5-plan with --plan-file would rebuild the byte budget from unsplit types: refused
    {
        { std::ofstream o(work / "ordinary.plan"); o << "blk.0.ffn_up_exps.weight aif25_v3\n"; }
        AMP_CHECK(run_shell(base + " -m \"" + src_ok.string() + "\" --m5-plan \"" + plan_mx.string() + "\" --plan-file \"" + (work / "ordinary.plan").string() + "\" --dry-run > \"" +
                            (work / "pf.log").string() + "\" 2>&1") != 0 && read_all(work / "pf.log").find("cannot be combined with --plan-file") != std::string::npos, "M5 CLI: --m5-plan with --plan-file is refused");
    }
    // D3. expert-count metadata of the wrong type is a diagnostic, not an abort; a scalar integer of another width is accepted
    {
        AMP_CHECK(run_shell(base + " -m \"" + src_str.string() + "\" --m5-plan \"" + plan_mx.string() + "\" --dry-run > \"" + (work / "s.log").string() + "\" 2>&1") != 0 &&
                  read_all(work / "s.log").find("not a scalar integer") != std::string::npos, "M5 CLI: a string expert_count is refused with a diagnostic");
        AMP_CHECK(run_shell(base + " -m \"" + src_i32.string() + "\" --m5-plan \"" + plan_mx.string() + "\" --dry-run > \"" + (work / "i.log").string() + "\" 2>&1") == 0, "M5 CLI: an INT32 expert_count is read correctly");
    }
    // E. the all-one-tier control plan from the handoff's exact command shape (no --out, no budget, no split)
    {
        const f::path planner = m5_sibling_exe(self_exe, "llama-m5-plan");
        AMP_CHECK(f::exists(planner), "test_m5_encode_cli needs llama-m5-plan next to the test binary (a green run must mean it ran)");
        if (f::exists(planner)) {
            const f::path counts = work / "counts_dump.tsv";
            {
                std::ofstream o(counts);
                for (int l = 0; l < 2; ++l) for (int e = 0; e < 512; ++e) o << l << '\t' << e << '\t' << (1000 / (e + 1)) << '\n';
            }
            const f::path uni = work / "uniform.plan", ul = work / "uni.log";
            const std::string count_cmd = "\"" + planner.string() + "\" --counts \"" + counts.string() + "\" --counts-out \"";
            const std::string redirect = "\" > \"" + ul.string() + "\" 2>&1";
            const std::string original = read_all(counts);
            AMP_CHECK(run_shell(count_cmd + counts.string() + redirect) != 0 && read_all(counts) == original, "M5 counts dump preserves its input");
            const f::path dump = work / "dump.tsv";
            AMP_CHECK(run_shell(count_cmd + dump.string() + redirect) == 0 && run_shell(count_cmd + dump.string() + redirect) == 0 &&
                      read_all(dump).find("1 511 1") != std::string::npos, "M5 counts dump can replace an existing file");
            AMP_CHECK(run_shell("\"" + planner.string() + "\" -m \"" + src_ok.string() + "\" --hot mx4 --cold aif25 --uniform-plan-out \"" + uni.string() +
                                "\" --uniform-tier aif25 > \"" + ul.string() + "\" 2>&1") == 0, "M5 plan CLI: the all-aif25 control plan is generated (Nano shape, budget = all cold)");
            const std::string ut = read_all(uni);
            AMP_CHECK(ut.find("blk.0.ffn_up_exps.weight aif25_v3") != std::string::npos && ut.find("blk.1.ffn_down_exps.weight aif25_v3") != std::string::npos, "M5 plan CLI: uniform plan-file lists every expert tensor");
            // the NVFP4 control arm cannot be expressed as a plain plan-file: refused
            AMP_CHECK(run_shell("\"" + planner.string() + "\" -m \"" + src_ok.string() + "\" --uniform-plan-out \"" + (work / "nv.plan").string() +
                                "\" --uniform-tier nv4 > \"" + (work / "nv.log").string() + "\" 2>&1") != 0 &&
                      read_all(work / "nv.log").find("repack") != std::string::npos, "M5 plan CLI: a uniform nv4 control arm is refused");
        }
    }
    f::remove_all(work, ec);
    printf("  [PASS] test_m5_encode_cli (native copy byte-exact, hot counts per layer, NVFP4 exact + report, inexact refused, bad plan refused)\n");
}

// The NemoChonk allocator behaviour is OFF for every other architecture: same tensors, same options, only m5_nemochonk differs.
// M5 CLI budget & report end-to-end checks.
static void test_m5_alloc_switch_off_unchanged() {
    std::vector<amp::AmpAllocTensorInfo> tensors;
    auto add_t = [&](const std::string & name, int64_t K, int64_t M, bool lin, bool observed = true) {
        amp::AmpAllocTensorInfo info;
        info.name = name; info.ne[0] = K; info.ne[1] = M; info.ne[2] = 1; info.ne[3] = 1;
        info.src_type = GGML_TYPE_BF16;
        info.layer_idx = amp::amp_parse_layer_idx(name);
        info.role_flags = amp::amp_classify_tensor_role(name, K, M, 1);
        info.is_linear = lin; info.observed = observed;
        tensors.push_back(std::move(info));
    };
    add_t("token_embd.weight", 256, 1024, true);
    add_t("output.weight", 256, 1024, true);
    for (int L = 0; L < 4; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        // 2048 x 2048 and larger: tensors under 2 M elements are STRUCTURAL and fixed before any floor is computed
        add_t(p + "attn_q.weight", 2048, 2048, true);
        add_t(p + "attn_output.weight", 2048, 2048, true);
        add_t(p + "ssm_out.weight", 2048, 2048, true);
        add_t(p + "ffn_up.weight", 2048, 4096, true);
        add_t(p + "ffn_down.weight", 4096, 2048, true);
    }
    add_t("blk.5.ssm_alpha.weight", 256, 64, true, /*observed=*/false); // unobserved structural tensor
    amp::AmpAllocOptions o;
    o.target_bpw = 4.5; o.protect_agentic = true; o.n_layers_total = 6;
    amp::AmpAllocOptions on = o;
    on.m5_nemochonk = true;
    const auto r0 = amp::amp_allocate_mixed_precision(tensors, nullptr, nullptr, o);
    const auto r1 = amp::amp_allocate_mixed_precision(tensors, nullptr, nullptr, on);
    AMP_CHECK(r0.ok && r1.ok, "allocator runs with and without the M5 switch");
    AMP_CHECK(r0.min_bpw_floors.count("blk.1.attn_q.weight") == 1 && r1.min_bpw_floors.count("blk.1.attn_q.weight") == 1,
              "attn_q is on the MCKP ladder (not fixed as structural) in both runs, so a floor exists");
    const double f_off = r0.min_bpw_floors.count("blk.1.attn_q.weight") ? r0.min_bpw_floors.at("blk.1.attn_q.weight") : 0.0;
    const double f_on  = r1.min_bpw_floors.count("blk.1.attn_q.weight") ? r1.min_bpw_floors.at("blk.1.attn_q.weight") : 0.0;
    AMP_CHECK(f_off < 6.5 && f_on >= 6.5, "attn_q in a layer with ssm_* gets the GDN projection floor only with the M5 switch (old matcher unchanged when off)");
    // structural order: with keep_structural_full an UNOBSERVED structural tensor stays in source precision even under --quant-unobserved
    amp::AmpAllocOptions k = o;
    k.keep_structural_full = true; k.quant_unobserved = true;
    const auto r2 = amp::amp_allocate_mixed_precision(tensors, nullptr, nullptr, k);
    AMP_CHECK(r2.ok && r2.target_types.at("blk.5.ssm_alpha.weight") == GGML_TYPE_BF16, "keep_structural_full wins over --quant-unobserved for structural tensors");
    amp::AmpAllocOptions k2 = o;
    k2.quant_unobserved = true;
    const auto r3 = amp::amp_allocate_mixed_precision(tensors, nullptr, nullptr, k2);
    AMP_CHECK(r3.ok && r3.target_types.at("blk.5.ssm_alpha.weight") != GGML_TYPE_COUNT, "without the switch the old unobserved handling still applies");
    printf("  [PASS] test_m5_alloc_switch_off_unchanged\n");
}

// DSEXP40: a 2-bucket split with no per-expert scores silently ordered the buckets by expert ID (the shipped DeepSeek cold bucket was experts
// 307..383 in every layer). The ordering source must be explicit: scores, a pick, or --allow-positional-split.
static void test_moe_split_order_source() {
    const int64_t E = 16;
    amp::AmpMoeBucketPlan bp; std::string err;
    const std::vector<double> none;
    std::vector<double> flat((size_t) E, 3.0), scores((size_t) E);
    for (int64_t e = 0; e < E; ++e) scores[(size_t) e] = (double) ((e * 5) % 16);   // a permutation: expert 3 has the top score 15
    auto hot_ids = [&](const amp::AmpMoeBucketPlan & p) { std::vector<int64_t> h; for (int64_t e = 0; e < E; ++e) if (!(p.perm[(size_t) e] & 0x8000u)) h.push_back(e); return h; };

    AMP_CHECK(!amp::amp_plan_moe_2bucket_split(0, E, none, 0.25, GGML_TYPE_COUNT, GGML_TYPE_COUNT, bp, &err) && err.find("no usable per-expert scores") != std::string::npos,
              "split without scores is refused (no silent expert-ID order)");
    AMP_CHECK(!amp::amp_plan_moe_2bucket_split(0, E, flat, 0.25, GGML_TYPE_COUNT, GGML_TYPE_COUNT, bp, &err) && err.find("flat") != std::string::npos, "flat scores are refused too");
    AMP_CHECK(amp::amp_plan_moe_2bucket_split(0, E, scores, 0.25, GGML_TYPE_COUNT, GGML_TYPE_COUNT, bp, &err) && bp.order_source == "routed-count scores" && bp.n_hot == 4 &&
              !(bp.perm[3] & 0x8000u), "scores order the buckets and the source says so");
    // pick (hot set): used as given, it fixes the bucket sizes (3 hot here, not 4)
    const std::vector<int64_t> pick_hot = { 14, 2, 9 };
    amp::AmpMoeSplitOrder o; o.pick = &pick_hot;
    AMP_CHECK(amp::amp_plan_moe_2bucket_split(0, E, none, 0.25, GGML_TYPE_COUNT, GGML_TYPE_COUNT, bp, &err, &o) && bp.order_source == "pick file" && bp.n_hot == 3 &&
              hot_ids(bp) == std::vector<int64_t>({ 2, 9, 14 }), "a hot pick is used as given (no scores needed)");
    // pick (cold set)
    const std::vector<int64_t> pick_cold = { 0, 1 };
    o.pick = &pick_cold; o.pick_is_hot = false;
    AMP_CHECK(amp::amp_plan_moe_2bucket_split(0, E, none, 0.25, GGML_TYPE_COUNT, GGML_TYPE_COUNT, bp, &err, &o) && bp.n_cold == 2 && (bp.perm[0] & 0x8000u) && (bp.perm[1] & 0x8000u) && !(bp.perm[2] & 0x8000u),
              "a cold pick is the cold bucket");
    const std::vector<int64_t> pick_bad = { 2, 2 };
    o.pick = &pick_bad; o.pick_is_hot = true;
    AMP_CHECK(!amp::amp_plan_moe_2bucket_split(0, E, none, 0.25, GGML_TYPE_COUNT, GGML_TYPE_COUNT, bp, &err, &o) && err.find("twice") != std::string::npos, "a pick with a repeated expert is refused");
    const std::vector<int64_t> pick_oor = { 99 };
    o.pick = &pick_oor;
    AMP_CHECK(!amp::amp_plan_moe_2bucket_split(0, E, none, 0.25, GGML_TYPE_COUNT, GGML_TYPE_COUNT, bp, &err, &o), "a pick naming an expert outside the layer is refused");
    // explicit positional flag: identity order, recorded as POSITIONAL
    amp::AmpMoeSplitOrder op; op.allow_positional = true;
    AMP_CHECK(amp::amp_plan_moe_2bucket_split(0, E, none, 0.25, GGML_TYPE_COUNT, GGML_TYPE_COUNT, bp, &err, &op) && bp.order_source.find("POSITIONAL") != std::string::npos &&
              hot_ids(bp) == std::vector<int64_t>({ 0, 1, 2, 3 }), "--allow-positional-split gives expert-ID order, labelled POSITIONAL");
    // parser
    amp::AmpMoePick mp;
    AMP_CHECK(amp::amp_parse_moe_pick("{ \"hot\": { \"0\": [1, 2], \"5\": [] } }", mp, &err) && mp.is_hot && mp.layers.size() == 2 && mp.layers.at(0).size() == 2, "pick file parses");
    AMP_CHECK(amp::amp_parse_moe_pick("{\"cold\": {\"3\": [7]}}", mp, &err) && !mp.is_hot && mp.layers.at(3)[0] == 7, "a cold pick file parses");
    AMP_CHECK(!amp::amp_parse_moe_pick("{\"layers\": {\"0\": [1]}}", mp, &err) && !amp::amp_parse_moe_pick("{\"hot\": {\"0\": [1,]}}", mp, &err) &&
              !amp::amp_parse_moe_pick("{\"hot\": {\"0\": [1], \"0\": [2]}}", mp, &err) && !amp::amp_parse_moe_pick("{\"hot\": {}}", mp, &err), "malformed pick files are refused");
    printf("  [PASS] test_moe_split_order_source\n");
}

static void test_probe_winsorized_outlier_cap() {
    // 200 positions: 0..119 easy (0.01..0.05), 120..197 hard 60th-99th pct (0.10..0.25),
    // 198 = 0.25, 199 = extreme outlier spike (0.5% < 1% of tokens).
    std::vector<double> vals_clean(200, 0.0), vals_spike(200, 0.0), weights(200, 1.0);
    std::vector<float>  p_top(200, 0.95f);
    std::vector<uint8_t> same_top(200, 1u);
    for (int i = 0; i < 120; ++i) {
        const double v = 0.01 + 0.04 * ((double) i / 119.0);
        vals_clean[i] = vals_spike[i] = v;
        weights[i] = 1.0;
    }
    for (int i = 120; i < 199; ++i) {
        const double v = 0.10 + 0.15 * ((double) (i - 120) / 78.0);
        vals_clean[i] = vals_spike[i] = v;
        weights[i] = 2.0; // Higher weight on hard 60th-99th percentile tokens
    }
    vals_clean[199] = 0.25;
    vals_spike[199] = 12.0; // Extreme 5.0+ outlier spike on 0.5% of tokens
    weights[199]    = 1.0;
    same_top[199]   = 0u;

    const double raw_clean = amp::amp_weighted_winsorized_mean(vals_clean, weights, 1.0);
    const double raw_spike = amp::amp_weighted_winsorized_mean(vals_spike, weights, 1.0);
    const double win_clean = amp::amp_weighted_winsorized_mean(vals_clean, weights, 0.99);
    const double win_spike = amp::amp_weighted_winsorized_mean(vals_spike, weights, 0.99);

    AMP_CHECK(raw_spike - raw_clean > 0.035, "UpgradeA: single 12.0 spike visibly hijacks untrimmed raw weighted mean");
    AMP_CHECK(std::fabs(win_spike - win_clean) < 1e-12,
              "UpgradeA: 99th-pct Winsorized weighted mean is invariant to <1% extreme outlier spike");

    // Verify full sensitivity is preserved on hard 60th-99th percentile tokens
    std::vector<double> vals_harder = vals_spike;
    for (int i = 150; i < 195; ++i) vals_harder[i] += 0.05;
    const double win_harder = amp::amp_weighted_winsorized_mean(vals_harder, weights, 0.99);
    AMP_CHECK(win_harder > win_spike + 0.015,
              "UpgradeA: 99th-pct Winsorized weighted mean preserves full weight on hard 60th-99th pct tokens");

    // Verify edge guards: non-finite cap_quantile and non-finite weights
    const double win_nan_q = amp::amp_weighted_winsorized_mean(vals_spike, weights, std::numeric_limits<double>::quiet_NaN());
    AMP_CHECK(std::fabs(win_nan_q - win_spike) < 1e-12, "UpgradeA: NaN cap_quantile safely defaults to 0.99");
    std::vector<double> big_w(2, std::numeric_limits<double>::max());
    std::vector<double> big_v = { 1.0, 2.0 };
    AMP_CHECK(amp::amp_weighted_winsorized_mean(big_v, big_w, 0.99) == 0.0,
              "UpgradeA: non-finite total_w safely returns 0.0");

    // Verify diagnostics record raw mean, median, trim1%, and p90 flip rate
    const auto diag = amp::amp_compute_kld_diag(vals_spike, p_top, same_top);
    AMP_CHECK(diag.mean_kld > diag.trim1_kld + 0.04 && diag.median_kld > 0.02 && diag.median_kld < 0.06 &&
              diag.n_p90 == 200u && diag.n_p90_flips == 1u,
              "UpgradeA: diagnostics retain raw mean, median, trim1%, and p>=0.90 flips");
    printf("  [PASS] test_probe_winsorized_outlier_cap (raw=%.4f->%.4f vs win99=%.4f->%.4f, med=%.4f)\n",
           raw_clean, raw_spike, win_clean, win_spike, diag.median_kld);
}

static void test_mckp_joint_moe_bucket_auto(const char * argv0) {
    // 4-layer 3D MoE (E=20, K=512, M=1024 -> 10.5M elems/tensor):
    // Layer 0: high sensitivity, FLAT expert scores -> should stay unsplit or high precision
    // Layer 1: medium sensitivity, FLAT expert scores -> should stay unsplit
    // Layer 2: low sensitivity, HEAVILY SKEWED (top 20% = 4 experts carry 92% routing) -> heavy donor split
    // Layer 3: medium-low sensitivity, MODERATELY SKEWED (top 40% = 8 experts carry 85%) -> moderate split
    std::vector<amp::AmpAllocTensorInfo> tensors;
    std::vector<amp::AmpProbeRecord> probes;
    auto add_moe_layer = [&](int32_t l, double sens) {
        for (const char * suf : { "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" }) {
            amp::AmpAllocTensorInfo ti;
            ti.name       = "blk." + std::to_string(l) + "." + suf;
            ti.src_type   = GGML_TYPE_BF16;
            ti.ne[0]      = 512;
            ti.ne[1]      = 1024;
            ti.ne[2]      = 20;
            ti.ne[3]      = 1;
            ti.layer_idx  = l;
            ti.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN;
            ti.is_linear  = true;
            ti.is_moe_3d  = true;
            ti.observed   = true;
            tensors.push_back(ti);

            amp::AmpProbeRecord pr;
            pr.tensor_name   = ti.name;
            pr.probe_rel_mse = 0.015;
            pr.delta_kld     = sens;
            pr.layer_idx     = l;
            pr.is_measured   = 1u;
            probes.push_back(pr);
        }
    };
    add_moe_layer(2, 0.080); // Layer 2: high sensitivity, FLAT
    add_moe_layer(3, 0.030); // Layer 3: medium sensitivity, FLAT
    add_moe_layer(4, 0.008); // Layer 4: low sensitivity, HEAVILY SKEWED
    add_moe_layer(5, 0.015); // Layer 5: medium-low sensitivity, MODERATELY SKEWED

    // Budget ~3.35 bpw across 4 * 3 * 512 * 1024 * 20 = 125,829,120 params -> ~52.7 MiB + 16 MiB header reserve
    const uint64_t total_params = 4ULL * 3ULL * 512ULL * 1024ULL * 20ULL;
    const uint64_t target_bytes = (uint64_t) ((double) total_params * 3.35 / 8.0) + 16ULL * 1024ULL * 1024ULL;

    amp::AmpAllocOptions opts;
    opts.target_total_bytes = target_bytes;
    opts.n_layers_total     = 12;
    opts.protect_early_moe  = false;

    // 1. Baseline unsplit MCKP
    const auto res_unsplit = amp::amp_allocate_mixed_precision(tensors, nullptr, &probes, opts);
    AMP_CHECK(res_unsplit.ok && res_unsplit.total_bytes <= res_unsplit.budget_bytes,
              "UpgradeB: unsplit baseline MCKP succeeds within target_bytes");

    // 2. Joint per-layer 2-bucket MCKP (--moe-bucket-auto)
    opts.moe_bucket_auto = true;
    opts.moe_layer_expert_scores[2] = std::vector<double>(20, 100.0); // Flat
    opts.moe_layer_expert_scores[3] = std::vector<double>(20, 100.0); // Flat
    {
        std::vector<double> s4(20, 50.0);
        for (int e = 0; e < 4; ++e) s4[e] = 2300.0; // Top 20% carry 92% of traffic
        opts.moe_layer_expert_scores[4] = std::move(s4);
    }
    {
        std::vector<double> s5(20, 80.0);
        for (int e = 0; e < 8; ++e) s5[e] = 680.0; // Top 40% carry 85% of traffic
        opts.moe_layer_expert_scores[5] = std::move(s5);
    }

    const auto res_auto = amp::amp_allocate_mixed_precision(tensors, nullptr, &probes, opts);
    AMP_CHECK(res_auto.ok, "UpgradeB: --moe-bucket-auto MCKP succeeds");
    AMP_CHECK(res_auto.total_bytes <= res_auto.budget_bytes,
              "UpgradeB: --moe-bucket-auto strictly respects --target-bytes");
    AMP_CHECK(res_auto.est_total_kld < res_unsplit.est_total_kld,
              "UpgradeB: joint 2-bucket search strictly lowers estimated KLD vs unsplit at equal byte budget");
    AMP_CHECK(res_auto.auto_bucket_plans.count(4) == 1u,
              "UpgradeB: heavily skewed low-sensitivity layer 4 is selected for 2-bucket donor split");
    if (res_auto.auto_bucket_plans.count(4) == 1u) {
        const auto & bp4 = res_auto.auto_bucket_plans.at(4);
        AMP_CHECK(bp4.n_hot <= 8 && amp::amp_format_eff_bpw(bp4.t_cold) < amp::amp_format_eff_bpw(bp4.t_hot),
                  "UpgradeB: layer 4 chooses tight hot donor split (n_hot<=40%, cold<hot)");
    }
    // High-sensitivity flat layer 2 should get higher effective bpw than skewed low-sensitivity layer 4
    auto eff_layer_bpw = [&](int32_t l) -> double {
        if (res_auto.auto_bucket_plans.count(l)) {
            const auto & bp = res_auto.auto_bucket_plans.at(l);
            return ((double) bp.n_hot * amp::amp_format_eff_bpw(bp.t_hot) +
                    (double) bp.n_cold * amp::amp_format_eff_bpw(bp.t_cold)) / (double) bp.n_expert;
        }
        const std::string key = "blk." + std::to_string(l) + ".ffn_gate_exps.weight";
        auto it = res_auto.target_types.find(key);
        return (it != res_auto.target_types.end()) ? amp::amp_format_eff_bpw(it->second) : 0.0;
    };
    AMP_CHECK(eff_layer_bpw(2) > eff_layer_bpw(4) + 0.15,
              "UpgradeB: sensitive flat layer 2 receives strictly higher effective precision than skewed donor layer 4");

    // 3. Mismatched K_gate=2048 (%512==0) vs K_down=768 (%512!=0) + unobserved MTP layer
    {
        std::vector<amp::AmpAllocTensorInfo> mm_tensors;
        std::vector<amp::AmpProbeRecord> mm_probes;
        auto add_mm_layer = [&](int32_t l, double sens, bool observed, uint32_t extra_role) {
            struct Spec { const char * suf; int64_t K; int64_t M; };
            const Spec specs[3] = {
                { "ffn_gate_exps.weight", 2048, 768 },
                { "ffn_up_exps.weight",   2048, 768 },
                { "ffn_down_exps.weight",  768, 2048 },
            };
            for (const auto & sp : specs) {
                amp::AmpAllocTensorInfo ti;
                ti.name       = "blk." + std::to_string(l) + "." + sp.suf;
                ti.src_type   = GGML_TYPE_BF16;
                ti.ne[0] = sp.K; ti.ne[1] = sp.M; ti.ne[2] = 20; ti.ne[3] = 1;
                ti.layer_idx  = l;
                ti.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN | extra_role;
                ti.is_linear  = true;
                ti.is_moe_3d  = true;
                ti.observed   = observed;
                mm_tensors.push_back(ti);
                if (observed) {
                    amp::AmpProbeRecord pr;
                    pr.tensor_name = ti.name; pr.probe_rel_mse = 0.015; pr.delta_kld = sens; pr.layer_idx = l; pr.is_measured = 1u;
                    mm_probes.push_back(pr);
                }
            }
        };
        add_mm_layer(2, 0.080, true, 0u);                  // High-sens flat
        add_mm_layer(3, 0.025, true, 0u);                  // Medium-low-sens heavily skewed (K_gate=2048, K_down=768)
        add_mm_layer(4, 0.010, false, amp::AMP_ROLE_MTP);  // Unobserved MTP layer -> must NOT be split

        // [Allocator Fix] Verify default quant_unobserved=true (MTP not left in BF16) + hard >=4-bit attention floor even at 2.8 bpw
        amp::AmpAllocTensorInfo attn_ti;
        attn_ti.name       = "blk.35.attn_q.weight";
        attn_ti.src_type   = GGML_TYPE_BF16;
        attn_ti.ne[0] = 2048; attn_ti.ne[1] = 2048; attn_ti.ne[2] = 1; attn_ti.ne[3] = 1;
        attn_ti.layer_idx  = 35;
        attn_ti.role_flags = amp::AMP_ROLE_ATTN;
        attn_ti.is_linear  = true;
        attn_ti.is_moe_3d  = false;
        attn_ti.observed   = true;
        mm_tensors.push_back(attn_ti);
        amp::AmpProbeRecord attn_pr;
        attn_pr.tensor_name = attn_ti.name; attn_pr.probe_rel_mse = 0.015; attn_pr.delta_kld = 0.0001; attn_pr.layer_idx = 35; attn_pr.is_measured = 1u;
        mm_probes.push_back(attn_pr);

        amp::AmpAllocOptions mm_opts;
        mm_opts.target_bpw        = 2.80;
        mm_opts.n_layers_total    = 40;
        mm_opts.protect_early_moe = false;
        mm_opts.moe_bucket_auto   = true;
        // Note: mm_opts.quant_unobserved intentionally left at default (true)!
        {   // a perfectly flat score vector ranks nothing (it would split by expert ID) and is refused; keep the layer near-flat but ordered
            std::vector<double> s2(20, 100.0);
            for (int e = 0; e < 20; ++e) s2[(size_t) e] += 0.001 * (double) e;
            mm_opts.moe_layer_expert_scores[2] = std::move(s2);
        }
        {
            std::vector<double> s3(20, 40.0);
            for (int e = 0; e < 4; ++e) s3[e] = 2400.0;
            mm_opts.moe_layer_expert_scores[3] = std::move(s3);
        }
        const auto mm_res = amp::amp_allocate_mixed_precision(mm_tensors, nullptr, &mm_probes, mm_opts);
        AMP_CHECK(mm_res.ok, "moe-bucket-auto: mismatched K_gate=2048 / K_down=768 allocation succeeds");
        AMP_CHECK(mm_res.target_types.count("blk.4.ffn_gate_exps.weight") &&
                  mm_res.target_types.at("blk.4.ffn_gate_exps.weight") != GGML_TYPE_BF16,
                  "AllocatorFix: unobserved MTP MoE tensor is quantized by default (not left in BF16)");
        AMP_CHECK(mm_res.target_types.count("blk.35.attn_q.weight") &&
                  amp::amp_format_eff_bpw(mm_res.target_types.at("blk.35.attn_q.weight")) >= 4.0,
                  "AllocatorFix: attention projection enforces hard >=4-bit floor even at 2.8 bpw");
        AMP_CHECK(mm_res.auto_bucket_plans.count(3) == 1u,
                  "moe-bucket-auto: skewed mismatched K_gate=2048/K_down=768 layer retains 2-bucket split candidates");
        if (mm_res.auto_bucket_plans.count(3) == 1u) {
            const auto & bp3 = mm_res.auto_bucket_plans.at(3);
            const auto & ptg = bp3.per_tensor_types.at("blk.3.ffn_gate_exps.weight");
            const auto & ptd = bp3.per_tensor_types.at("blk.3.ffn_down_exps.weight");
            AMP_CHECK(amp::amp_is_type_compatible_for_shape(ptg.first, 2048, 768, 20) &&
                      amp::amp_is_type_compatible_for_shape(ptg.second, 2048, 768, 20) &&
                      amp::amp_is_type_compatible_for_shape(ptd.first, 768, 2048, 20) &&
                      amp::amp_is_type_compatible_for_shape(ptd.second, 768, 2048, 20),
                      "moe-bucket-auto: per-tensor resolved hot/cold types are shape-compatible for both K=2048 and K=768");
        }
        AMP_CHECK(mm_res.auto_bucket_plans.count(4) == 0u,
                  "moe-bucket-auto: unobserved MTP MoE layer is left unsplit");
    }

    // 4. CLI mutual-exclusion checks (--moe-bucket-auto vs --moe-bucket-split / --plan-file / --moe-bucket-{hot,cold}-type)
    const fs::path bin_dir = fs::absolute(fs::path(argv0)).parent_path();
#ifdef _WIN32
    const fs::path q_exe   = bin_dir / "llama-amp-quantize.exe";
    const char * null_red  = " >NUL 2>&1";
#else
    const fs::path q_exe   = bin_dir / "llama-amp-quantize";
    const char * null_red  = " >/dev/null 2>&1";
#endif
    if (fs::exists(q_exe)) {
        const std::string base = "\"" + q_exe.string() + "\" -m /nonexistent.gguf --moe-bucket-auto ";
        AMP_CHECK(run_cmd((base + "--moe-bucket-split 0.25 --dry-run" + null_red).c_str()) != 0,
                  "moe-bucket-auto: CLI rejects --moe-bucket-auto + --moe-bucket-split");
        AMP_CHECK(run_cmd((base + "--plan-file /tmp/x.plan --dry-run" + null_red).c_str()) != 0,
                  "moe-bucket-auto: CLI rejects --moe-bucket-auto + --plan-file");
        AMP_CHECK(run_cmd((base + "--moe-bucket-hot-type aif35_v3 --dry-run" + null_red).c_str()) != 0,
                  "moe-bucket-auto: CLI rejects --moe-bucket-auto + --moe-bucket-hot-type");
        AMP_CHECK(run_cmd((base + "--moe-bucket-cold-type ait3_u2_512 --dry-run" + null_red).c_str()) != 0,
                  "moe-bucket-auto: CLI rejects --moe-bucket-auto + --moe-bucket-cold-type");
    }
    printf("  [PASS] test_mckp_joint_moe_bucket_auto (unsplit_kld=%.5f -> auto_kld=%.5f, split_layers=%zu, L2_bpw=%.2f > L4_bpw=%.2f)\n",
           res_unsplit.est_total_kld, res_auto.est_total_kld, res_auto.auto_bucket_plans.size(),
           eff_layer_bpw(2), eff_layer_bpw(4));
}

// Regression test: the plain (no Hessian plan) CPU encode path must honor opts.n_threads so an M5
// cold-expert encode parallelizes across CPU cores instead of running single-threaded.
static void test_m5_plain_encode_threads() {
    const int64_t M = 128, K = 256;                     // 8 slabs
    std::vector<float> W((size_t) (M * K));
    uint32_t r = 4242u;
    for (auto & v : W) { r = r * 1664525u + 1013904223u; v = ((float) ((r >> 8) % 2001u) - 1000.0f) * 1e-4f; }
    const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIF25_V3, M, K);
    std::vector<uint8_t> d1(nb), d4(nb);
    ai4_v3_encode_opts o1, o4;
    o1.n_threads = 1; o4.n_threads = 4;
    auto run = [&](const ai4_v3_encode_opts & o, std::vector<uint8_t> & d) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = ai4_v3_cpu_encode_tensor_ex(GGML_TYPE_AIF25_V3, W.data(), M, K, nullptr, nullptr, o, d.data(), nb);
        AMP_CHECK(ok, "plain AIF25_V3 encode ok");
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    const double t1 = run(o1, d1);
    const double t4 = run(o4, d4);
    printf("    plain encode 8 slabs: 1 thread %.2fs, 4 threads %.2fs\n", t1, t4);
    AMP_CHECK(d1 == d4, "threaded plain encode is byte-identical to single-thread");
    if (std::thread::hardware_concurrency() >= 4) {
        AMP_CHECK(t4 < 0.6 * t1, "plain encode honours n_threads (4 threads at least 1.7x faster)");
    }
    printf("  [PASS] test_m5_plain_encode_threads\n");
}

// encode provenance metadata + release check, cross-precision .ampcal acceptance, QSA fused-op type gate.
static void write_tiny_gguf(const fs::path & path, const std::string & arch, uint32_t n_layer,
                            const std::vector<std::pair<std::string, std::pair<ggml_type, std::vector<int64_t>>>> & tensors,
                            const amp::AmpEncodeProvenance * prov, uint32_t nextn = 0, size_t pad_bytes = 0) {
    ggml_init_params ip = { 4u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch.c_str());
    gguf_set_val_u32(g, (arch + ".block_count").c_str(), n_layer);
    if (nextn) gguf_set_val_u32(g, (arch + ".nextn_predict_layers").c_str(), nextn);
    if (pad_bytes) gguf_set_val_str(g, "tokenizer.ggml.padding_test", std::string(pad_bytes, 'x').c_str()); // large metadata BEFORE the provenance keys
    if (prov) amp::amp_provenance_write(g, *prov);
    for (const auto & t : tensors) {
        const auto & ne = t.second.second;
        ggml_tensor * x = ne.size() == 1 ? ggml_new_tensor_1d(ctx, t.second.first, ne[0]) : ggml_new_tensor_2d(ctx, t.second.first, ne[0], ne[1]);
        ggml_set_name(x, t.first.c_str());
        std::memset(x->data, 0, ggml_nbytes(x));
        gguf_add_tensor(g, x);
    }
    AMP_CHECK(gguf_write_to_file(g, path.string().c_str(), false), "write tiny gguf");
    gguf_free(g);
    ggml_free(ctx);
}

static void test_encode_quality_path(const char * self_exe) {
    static int seq = 0;
    const fs::path dir = fs::temp_directory_path() / ("test_amp_quant_encqual_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()) + "_" + std::to_string(seq++) + "_" + std::to_string(std::hash<std::thread::id>()(std::this_thread::get_id()) % 100000));
    std::error_code ec;
    fs::create_directories(dir);

    // 1. provenance: a draft / fast / no-yaqa / pending-polish file is refused, only the full path passes
    struct Case { const char * name; amp::AmpEncodeProvenance p; bool ok; };
    amp::AmpEncodeProvenance full; full.quality = "standard"; full.yaqa = true; full.polish = amp::AMP_POLISH_STATE_APPLIED;
    amp::AmpEncodeProvenance fast = full; fast.quality = "fast";
    amp::AmpEncodeProvenance noy = full; noy.yaqa = false;
    amp::AmpEncodeProvenance nop = full; nop.polish = amp::AMP_POLISH_STATE_OFF;
    amp::AmpEncodeProvenance rev = full; rev.polish = amp::AMP_POLISH_STATE_REVERTED;
    amp::AmpEncodeProvenance dra = full; dra.draft = true;
    amp::AmpEncodeProvenance degc = full; degc.degraded_cal = true;
    amp::AmpEncodeProvenance unv = full; unv.unverified = true;
    amp::AmpEncodeProvenance unw = full; unw.allow_unweighted = true;
    amp::AmpEncodeProvenance ult = full; ult.quality = "ultra";
    const Case cases[] = { {"full", full, true}, {"ultra", ult, true}, {"fast", fast, false}, {"no-yaqa", noy, false},
                           {"no-polish", nop, false}, {"polish-reverted", rev, false}, {"draft", dra, false},
                           {"degraded-cal", degc, false}, {"unverified", unv, false}, {"allow-unweighted", unw, false} };
    for (const Case & c : cases) {
        amp::AmpEncodeProvenance pending = c.p; pending.polish = amp::AMP_POLISH_STATE_PENDING;
        const fs::path f = dir / (std::string("prov_") + c.name + ".gguf");
        write_tiny_gguf(f, "qwen4exp", 2, { {"blk.0.w", {GGML_TYPE_F32, {8, 4}}} }, &pending);
        std::string why;
        AMP_CHECK(!amp::amp_check_release_file(f.string(), &why), (std::string("pending polish never passes: ") + c.name).c_str());
        AMP_CHECK(amp::amp_provenance_finalize(f.string(), c.p), "finalize patches polish + release flag in place");
        const bool got = amp::amp_check_release_file(f.string(), &why);
        AMP_CHECK(got == c.ok, (std::string("release check verdict: ") + c.name + " (" + why + ")").c_str());
        gguf_init_params gp = { true, nullptr };
        gguf_context * g = gguf_init_from_file(f.string().c_str(), gp);
        AMP_CHECK(g != nullptr, "patched file still loads");
        if (g) gguf_free(g);
    }
    {
        const fs::path f = dir / "prov_missing.gguf";
        write_tiny_gguf(f, "qwen4exp", 2, { {"blk.0.w", {GGML_TYPE_F32, {8, 4}}} }, nullptr);
        std::string why;
        AMP_CHECK(!amp::amp_check_release_file(f.string(), &why), "a file with no provenance keys is never a release file");
    }

    {   // header larger than 8 MiB before the provenance keys, and non-canonical flag values
        amp::AmpEncodeProvenance pend = full; pend.polish = amp::AMP_POLISH_STATE_PENDING;
        const fs::path f = dir / "prov_bigheader.gguf";
        write_tiny_gguf(f, "qwen4exp", 2, { {"blk.0.w", {GGML_TYPE_F32, {8, 4}}} }, &pend, 0, 9u << 20);
        std::string why;
        AMP_CHECK(amp::amp_provenance_finalize(f.string(), full, &why) && amp::amp_check_release_file(f.string(), &why), "provenance patch works with >8 MiB of metadata before the keys");
        AMP_CHECK(amp::amp_patch_gguf_u32(f.string(), amp::AMP_PROV_YAQA, 2u) && !amp::amp_check_release_file(f.string(), &why) && why.find("non-canonical") != std::string::npos,
                  "yaqa=2 is not a valid release flag");
        AMP_CHECK(amp::amp_provenance_update_polish((dir / "prov_missing.gguf").string(), amp::AMP_POLISH_STATE_APPLIED) == 0, "polish update on a file with no keys reports absent (0)");
        AMP_CHECK(amp::amp_provenance_update_polish(f.string(), amp::AMP_POLISH_STATE_APPLIED) == -1, "polish update on malformed provenance (yaqa=2) reports error (-1), never publishes");
        AMP_CHECK(amp::amp_provenance_update_polish((dir / "prov_ultra.gguf").string(), amp::AMP_POLISH_STATE_REVERTED) == 1 &&
                  !amp::amp_check_release_file((dir / "prov_ultra.gguf").string(), &why), "polish update to reverted drops release eligibility");
    }

    {   // explicit --draft-encode on --polish-only can never yield a release-eligible file; truncated model is refused
        std::string why;
        const fs::path f = dir / "prov_polonly.gguf";
        write_tiny_gguf(f, "qwen4exp", 2, { {"blk.0.w", {GGML_TYPE_F32, {8, 4}}} }, &full);
        AMP_CHECK(amp::amp_check_release_file(f.string(), &why), "control: untouched full-quality file is release-eligible");
        AMP_CHECK(amp::amp_provenance_update_polish(f.string(), amp::AMP_POLISH_STATE_APPLIED, true) == 1 && !amp::amp_check_release_file(f.string(), &why) &&
                  why.find("draft") != std::string::npos, "--draft-encode --polish-only marks the file draft: not release-eligible");
        // Legacy GGUF without amp.encode.unverified: --polish-only --no-verify must durably block release eligibility across a later verified polish
        const fs::path leg = dir / "prov_legacy_unv.gguf";
        {
            struct ggml_context * lctx = ggml_init({ 1024 * 1024, nullptr, false });
            struct gguf_context * lg = gguf_init_empty();
            gguf_set_val_str(lg, "general.architecture", "qwen4exp");
            gguf_set_val_u32(lg, "qwen4exp.block_count", 2);
            gguf_set_val_str(lg, amp::AMP_PROV_QUALITY, "standard");
            gguf_set_val_u32(lg, amp::AMP_PROV_YAQA, 1u);
            gguf_set_val_u32(lg, amp::AMP_PROV_POLISH, amp::AMP_POLISH_STATE_APPLIED);
            gguf_set_val_u32(lg, amp::AMP_PROV_DRAFT, 0u);
            gguf_set_val_u32(lg, amp::AMP_PROV_RELEASE, 1u);
            ggml_tensor * x = ggml_new_tensor_2d(lctx, GGML_TYPE_F32, 8, 4);
            ggml_set_name(x, "blk.0.w");
            std::memset(x->data, 0, ggml_nbytes(x));
            gguf_add_tensor(lg, x);
            AMP_CHECK(gguf_write_to_file(lg, leg.string().c_str(), false), "write legacy 5-key gguf");
            gguf_free(lg); ggml_free(lctx);
        }
        AMP_CHECK(amp::amp_provenance_update_polish(leg.string(), amp::AMP_POLISH_STATE_APPLIED, false, /*requested_unverified=*/true) == 1,
                  "legacy --no-verify polish update succeeds");
        AMP_CHECK(!amp::amp_check_release_file(leg.string(), &why), "legacy --no-verify polish file is not release-eligible");
        AMP_CHECK(amp::amp_provenance_update_polish(leg.string(), amp::AMP_POLISH_STATE_APPLIED, false, /*requested_unverified=*/false) == 1 &&
                  !amp::amp_check_release_file(leg.string(), &why), "later verified polish cannot launder legacy --no-verify file back to release-eligible");
        const fs::path tr = dir / "prov_trunc.gguf";
        write_tiny_gguf(tr, "qwen4exp", 2, { {"blk.0.w", {GGML_TYPE_F32, {8, 4}}} }, &full);
        AMP_CHECK(amp::amp_check_release_file(tr.string(), &why), "control: untruncated file passes");
        fs::resize_file(tr, fs::file_size(tr) - 64);
        AMP_CHECK(!amp::amp_check_release_file(tr.string(), &why) && why.find("truncated") != std::string::npos, "release check refuses a truncated model");
    }

    // 2. cross-precision .ampcal: Q8_0-calibrated cal accepted for the exact BF16 source, real mismatches rejected
    auto mk_meta = [](ggml_type ty, int64_t k, const std::string & arch, uint32_t nl) {
        amp::AmpCalMetadata m;
        m.arch = arch; m.n_layers = nl;
        amp::AmpTensorRecord a; a.name = "blk.0.attn_q.weight"; a.ne[0] = k; a.ne[1] = 64; a.ggml_type = (int32_t) ty;
        amp::AmpTensorRecord b; b.name = "blk.1.attn_q.weight"; b.ne[0] = k; b.ne[1] = 64; b.ggml_type = (int32_t) ty;
        m.topology.tensors = { a, b };
        return m;
    };
    const std::vector<std::pair<std::string, std::pair<ggml_type, std::vector<int64_t>>>> bf16_model = {
        {"blk.0.attn_q.weight", {GGML_TYPE_BF16, {64, 64}}}, {"blk.1.attn_q.weight", {GGML_TYPE_BF16, {64, 64}}} };
    const fs::path bf = dir / "bf16.gguf";
    write_tiny_gguf(bf, "qwen4exp", 2, bf16_model, nullptr);
    std::string note, err;
    AMP_CHECK(amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_Q8_0, 64, "qwen4exp", 2), bf.string(), "", &note, &err),
              "Q8_0-calibrated cal accepted for exact BF16 source of the same model");
    AMP_CHECK(note.find("q8_0") != std::string::npos, "accepted note names the precision difference");
    AMP_CHECK(!amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_Q8_0, 32, "qwen4exp", 2), bf.string(), "", &note, &err) &&
              err.find("shape") != std::string::npos, "shape mismatch rejected");
    AMP_CHECK(!amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_Q8_0, 64, "other", 2), bf.string(), "", &note, &err) &&
              err.find("architecture") != std::string::npos, "architecture mismatch rejected");
    AMP_CHECK(!amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_Q8_0, 64, "qwen4exp", 3), bf.string(), "", &note, &err) &&
              err.find("layer count") != std::string::npos, "layer-count mismatch rejected");
    {
        amp::AmpCalMetadata m = mk_meta(GGML_TYPE_Q8_0, 64, "qwen4exp", 2);
        m.topology.tensors[1].name = "blk.9.attn_q.weight";
        AMP_CHECK(!amp::amp_cal_accepts_cross_precision(m, bf.string(), "", &note, &err) && err.find("not in the model") != std::string::npos,
                  "missing tensor rejected");
    }
    {   // invalid serialized types must be rejected before any ggml table lookup
        const fs::path f16b = dir / "f16b.gguf";
        write_tiny_gguf(f16b, "qwen4exp", 2, { {"blk.0.attn_q.weight", {GGML_TYPE_F16, {64, 64}}}, {"blk.1.attn_q.weight", {GGML_TYPE_F16, {64, 64}}} }, nullptr);
        for (int32_t bad : { 999, -1, (int32_t) GGML_TYPE_COUNT, (int32_t) GGML_TYPE_I32 }) {
            amp::AmpCalMetadata m = mk_meta(GGML_TYPE_Q8_0, 64, "qwen4exp", 2);
            m.topology.tensors[0].ggml_type = bad;
            AMP_CHECK(!amp::amp_cal_accepts_cross_precision(m, f16b.string(), "", &note, &err) && err.find("invalid or non-weight") != std::string::npos,
                      ("cal tensor type " + std::to_string(bad) + " rejected without crashing").c_str());
        }
    }
    AMP_CHECK(!amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_BF16, 64, "qwen4exp", 2), bf.string(), "", &note, &err),
              "identical types but different fingerprint (other contents) rejected");
    {   // MTP model: block_count 3 = 2 trunk + 1 nextn; the cal records the trunk count (2)
        const fs::path mtp = dir / "mtp_bf16.gguf";
        write_tiny_gguf(mtp, "qwen4exp", 3, bf16_model, nullptr, 1u);
        AMP_CHECK(amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_Q8_0, 64, "qwen4exp", 2), mtp.string(), "", &note, &err),
                  "MTP model (block_count 3, nextn 1) matches a cal that recorded 2 trunk layers");
        AMP_CHECK(!amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_Q8_0, 64, "qwen4exp", 3), mtp.string(), "", &note, &err),
                  "cal with the raw block count (3) does not match the trunk count");
    }
    AMP_CHECK(!amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_Q8_0, 64, "", 2), bf.string(), "", &note, &err), "missing cal architecture rejected (no skipped comparison)");
    AMP_CHECK(!amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_Q8_0, 64, "qwen4exp", 0), bf.string(), "", &note, &err), "missing cal layer count rejected");
    {
        const fs::path f16 = dir / "f16.gguf";
        write_tiny_gguf(f16, "qwen4exp", 2, { {"blk.0.attn_q.weight", {GGML_TYPE_F16, {64, 64}}}, {"blk.1.attn_q.weight", {GGML_TYPE_F16, {64, 64}}} }, nullptr);
        AMP_CHECK(!amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_F32, 64, "qwen4exp", 2), f16.string(), "", &note, &err) && err.find("not lower precision") != std::string::npos,
                  "F32 cal against F16 weights is not a lower-precision cal: rejected");
        AMP_CHECK(!amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_BF16, 64, "qwen4exp", 2), f16.string(), "", &note, &err), "BF16 cal against F16 weights rejected");
        AMP_CHECK(amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_Q8_0, 64, "qwen4exp", 2), f16.string(), "", &note, &err), "Q8_0 cal against F16 weights accepted");
    }
    const fs::path q8 = dir / "q8.gguf";
    write_tiny_gguf(q8, "qwen4exp", 2, { {"blk.0.attn_q.weight", {GGML_TYPE_Q8_0, {64, 64}}}, {"blk.1.attn_q.weight", {GGML_TYPE_Q8_0, {64, 64}}} }, nullptr);
    AMP_CHECK(!amp::amp_cal_accepts_cross_precision(mk_meta(GGML_TYPE_BF16, 64, "qwen4exp", 2), q8.string(), "", &note, &err) &&
              err.find("not exact") != std::string::npos, "BF16-calibrated cal for a quantized target is not a safe precision change");

    // 3. QSA fused pool update: only F16 / Q8_0 key history; the F32 cache of the KL polish takes the unfused graph
    AMP_CHECK(ggml_qsa_pool_update_types_ok(GGML_TYPE_F16, GGML_TYPE_F16) && ggml_qsa_pool_update_types_ok(GGML_TYPE_F16, GGML_TYPE_Q8_0) &&
              ggml_qsa_pool_update_types_ok(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0), "fused pool update accepts F16 / Q8_0");
    AMP_CHECK(!ggml_qsa_pool_update_types_ok(GGML_TYPE_F32, GGML_TYPE_F32) && !ggml_qsa_pool_update_types_ok(GGML_TYPE_F32, GGML_TYPE_Q8_0) &&
              !ggml_qsa_pool_update_types_ok(GGML_TYPE_F16, GGML_TYPE_F32), "F32 history/pool is refused by the type gate, not by an assert");

    // 4. CLI: a non-draft encode that asks for the fast path is refused before any work; --check-release exit codes
    {
        fs::path q_exe = fs::path(self_exe).parent_path() / "llama-amp-quantize";
#if defined(_WIN32)
        q_exe = fs::path(self_exe).parent_path() / "llama-amp-quantize.exe";
#endif
        AMP_CHECK(fs::exists(q_exe), "test_encode_quality_path needs llama-amp-quantize next to the test binary");
        const std::string qb = "\"" + q_exe.string() + "\"";
        const std::string out = (dir / "out.gguf").string();
        const std::string lg = (dir / "cli.txt").string();
        AMP_CHECK(run_cmd((qb + " -m \"" + bf.string() + "\" -o \"" + out + "\" --no-cal --allow-unweighted --quality fast > \"" + lg + "\" 2>&1").c_str()) != 0 &&
                  !fs::exists(out), "non-draft fast/no-cal encode is refused and writes nothing");
        std::ifstream lf(lg); std::string txt((std::istreambuf_iterator<char>(lf)), std::istreambuf_iterator<char>());
        AMP_CHECK(txt.find("not a full-quality production encode") != std::string::npos && txt.find("--draft-encode") != std::string::npos,
                  "refusal names the missing stages and the --draft-encode escape");
        const std::string plan_o = (dir / "plan.txt").string();
        AMP_CHECK(run_cmd((qb + " -m \"" + bf.string() + "\" -o \"" + out + "\" --bpw 4 --quality fast --no-cal --allow-unweighted --dump-plan \"" + plan_o + "\" > \"" + lg + "\" 2>&1").c_str()) != 0 &&
                  !fs::exists(out) && !fs::exists(plan_o), "--dump-plan with -o does not bypass the production guard");
        AMP_CHECK(run_cmd((qb + " --check-release \"" + (dir / "prov_full.gguf").string() + "\" > \"" + lg + "\" 2>&1").c_str()) == 0, "--check-release exits 0 on a full-quality file");
        AMP_CHECK(run_cmd((qb + " --check-release \"" + (dir / "prov_fast.gguf").string() + "\" > \"" + lg + "\" 2>&1").c_str()) != 0, "--check-release refuses a fast file");
        AMP_CHECK(run_cmd((qb + " --check-release \"" + (dir / "prov_draft.gguf").string() + "\" > \"" + lg + "\" 2>&1").c_str()) != 0, "--check-release refuses a draft file");
    }

    fs::remove_all(dir, ec);
    printf("  [PASS] test_encode_quality_path\n");
}


// =================================================================================================
// EXTREV-LONGCAL: depth-sampling schedule, depth-sampled calibration / probe / YAQA / polish, tape continuation
// =================================================================================================
static void test_extrev_longcal_depth(const std::string & self_exe) {
    printf("[test] EXTREV-LONGCAL depth schedule + depth-sampled cal/probe/YAQA/polish (CPU, synthetic)\n");
    // ---- 1. parser ----
    {
        amp::AmpDepthSchedule s;
        std::string err;
        AMP_CHECK(amp::amp_parse_depth_schedule("50000:100000", s, &err) && s.enabled && s.min_pos == 50000 && s.max_pos == 100000,
                  "LONGCAL parse 50000:100000");
        AMP_CHECK(amp::amp_parse_depth_schedule("50k:100K", s, &err) && s.min_pos == 50000 && s.max_pos == 100000, "LONGCAL parse 50k:100K");
        AMP_CHECK(amp::amp_parse_depth_schedule("50k", s, &err) && s.enabled && s.min_pos == 50000 && s.max_pos == 0, "LONGCAL parse MIN only");
        AMP_CHECK(amp::amp_parse_depth_schedule("50k:", s, &err) && s.enabled && s.max_pos == 0, "LONGCAL parse MIN:");
        AMP_CHECK(amp::amp_parse_depth_schedule("off", s, &err) && !s.enabled, "LONGCAL parse off");
        AMP_CHECK(!amp::amp_parse_depth_schedule("100:50", s, &err), "LONGCAL reject MAX<=MIN");
        AMP_CHECK(!amp::amp_parse_depth_schedule("a:b", s, &err), "LONGCAL reject non-numeric");
        AMP_CHECK(!amp::amp_parse_depth_schedule("1:2:3", s, &err), "LONGCAL reject 3 fields");
        AMP_CHECK(!amp::amp_parse_depth_schedule("-5:10", s, &err), "LONGCAL reject negative");
        AMP_CHECK(!amp::amp_parse_depth_schedule("99999999k:", s, &err), "LONGCAL reject int32 overflow");
        AMP_CHECK(amp::amp_depth_schedule_str(amp::AmpDepthSchedule{}) == "off", "LONGCAL str off");
    }
    // ---- 2. band helpers + planner ----
    {
        amp::AmpDepthSchedule s;
        amp::amp_parse_depth_schedule("50000:100000", s, nullptr);
        AMP_CHECK(!amp::amp_depth_pos_in_band(49999, s) && amp::amp_depth_pos_in_band(50000, s) &&
                  amp::amp_depth_pos_in_band(99999, s) && !amp::amp_depth_pos_in_band(100000, s), "LONGCAL band edges");
        AMP_CHECK(amp::amp_depth_doc_capacity(120000, 512, s) == 97 && amp::amp_depth_doc_capacity(50300, 512, s) == 0 &&
                  amp::amp_depth_doc_capacity(80000, 512, s) == 58, "LONGCAL capacity");
        const std::vector<size_t> lens = { 120000, 30000, 80000, 100000 };
        const auto plan = amp::amp_plan_depth_windows(lens, 512, s, 100 * 512);
        bool ok = plan.size() == 3 && plan[0].doc == 0 && plan[1].doc == 2 && plan[2].doc == 3;
        int64_t nwin = 0;
        size_t qmin = SIZE_MAX, qmax = 0;
        for (const auto & e : plan) {
            nwin += (int64_t) e.starts.size();
            qmin = std::min(qmin, e.starts.size());
            qmax = std::max(qmax, e.starts.size());
            for (size_t j = 0; j < e.starts.size(); ++j) {
                const int32_t st = e.starts[j];
                ok = ok && st >= 50000 && st + 512 <= 100000 && (size_t) st + 512 <= lens[e.doc];
                if (j > 0) ok = ok && st >= e.starts[j - 1] + 512; // ascending, non-overlapping
            }
        }
        AMP_CHECK(ok && nwin == 100 && qmax - qmin <= 1, "LONGCAL planner: eligible docs only, in band, no overlap, even split");
        AMP_CHECK(amp::amp_depth_plan_tokens(plan, 512) == 100 * 512, "LONGCAL plan tokens == budget");
        // spread: doc 0 windows reach both ends of its band
        AMP_CHECK(plan[0].starts.front() == 50000 && plan[0].starts.back() > 90000, "LONGCAL windows spread over the whole band");
        // saturation
        const auto full = amp::amp_plan_depth_windows(lens, 512, s, 1LL << 40);
        AMP_CHECK(amp::amp_depth_plan_tokens(full, 512) == (97 + 58 + 97) * 512LL, "LONGCAL planner saturates at band capacity");
        // water-filling: short doc saturates, others take the rest
        const auto wf = amp::amp_plan_depth_windows({ 50600, 120000 }, 512, s, 40 * 512);
        AMP_CHECK(wf.size() == 2 && wf[0].starts.size() == 1 && wf[1].starts.size() == 39, "LONGCAL water-filling");
        // contiguous (probe) layout: back to back, depth rotates across docs
        const auto ct = amp::amp_plan_depth_windows(lens, 256, s, 3 * 1024, true, 3);
        bool cok = ct.size() == 3;
        for (const auto & e : ct) {
            for (size_t j = 1; j < e.starts.size(); ++j) cok = cok && e.starts[j] == e.starts[j - 1] + 256;
        }
        AMP_CHECK(cok && ct[0].starts.front() == 50000 && ct[2].starts.back() + 256 > 99000 && ct[2].starts.back() + 256 <= 100000,
                  "LONGCAL contiguous probe layout (depth rotates 50K -> ~100K)");
        const auto md = amp::amp_plan_depth_windows(lens, 512, s, 100 * 512, false, 2);
        AMP_CHECK(md.size() == 2, "LONGCAL max_docs cap");
        const auto m0 = amp::amp_depth_doc_mask(plan[1], 512);
        int64_t ones = 0;
        for (uint8_t v : m0) ones += v;
        AMP_CHECK(m0.size() == (size_t) plan[1].starts.back() + 512 && ones == (int64_t) plan[1].starts.size() * 512, "LONGCAL doc mask");
        AMP_CHECK(amp::amp_plan_depth_windows(lens, 512, amp::AmpDepthSchedule{}, 100 * 512).empty(), "LONGCAL off -> empty plan");
    }

    // ---- 3. tiny dense llama, long docs: depth-sampled calibration + deep probe, tape continuation, YAQA, polish ----
    const fs::path work = fs::temp_directory_path() / "test_extrev_longcal";
    std::error_code ec;
    fs::remove_all(work, ec);
    fs::create_directories(work, ec);
    const fs::path f_m   = work / "tiny_llama_long.gguf";
    const fs::path f_txt = work / "long_sessions.txt";
    const int64_t D = 1024, FF = 2048, V = 260; // FFN >= 2M elems so YAQA has eligible (non-structural) linears
    {
        struct ggml_init_params mp = { 96u * 1024u * 1024u, nullptr, false };
        struct ggml_context * mctx = ggml_init(mp);
        std::mt19937 rng(20261221u);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        auto mk = [&](const char * nm, int64_t ne0, int64_t ne1) {
            ggml_tensor * t = (ne1 == 1) ? ggml_new_tensor_1d(mctx, GGML_TYPE_F32, ne0) : ggml_new_tensor_2d(mctx, GGML_TYPE_F32, ne0, ne1);
            ggml_set_name(t, nm);
            float * p = reinterpret_cast<float *>(t->data);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = (ne1 == 1) ? 1.0f : nd(rng);
            return t;
        };
        struct gguf_context * gf = gguf_init_empty();
        gguf_set_val_str(gf, "general.architecture", "llama");
        gguf_set_val_u32(gf, "general.file_type", LLAMA_FTYPE_ALL_F32);
        gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
        gguf_set_val_u32(gf, "llama.context_length", 16384u);
        gguf_set_val_u32(gf, "llama.embedding_length", (uint32_t) D);
        gguf_set_val_u32(gf, "llama.feed_forward_length", (uint32_t) FF);
        gguf_set_val_u32(gf, "llama.block_count", 1u);
        gguf_set_val_u32(gf, "llama.attention.head_count", 16u);
        gguf_set_val_u32(gf, "llama.attention.head_count_kv", 2u);
        gguf_set_val_u32(gf, "llama.rope.dimension_count", 64u);
        gguf_set_val_f32(gf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        std::vector<std::string> toks = { "<unk>", "<s>", "</s>", "<|endoftext|>" };
        std::vector<int32_t> ttypes = { 2, 3, 3, 3 };
        for (int b = 0; b < 256; ++b) {
            char bn[16];
            std::snprintf(bn, sizeof(bn), "<0x%02X>", b);
            toks.emplace_back(bn);
            ttypes.push_back(6);
        }
        std::vector<const char *> tc;
        for (const auto & t : toks) tc.push_back(t.c_str());
        std::vector<float> tscores(toks.size(), 0.0f);
        gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tc.data(), tc.size());
        gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), ttypes.size());
        gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tscores.data(), tscores.size());
        gguf_set_val_u32(gf, "tokenizer.ggml.unknown_token_id", 0u);
        gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1u);
        gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2u);
        gguf_set_val_bool(gf, "tokenizer.ggml.add_bos_token", true);
        gguf_add_tensor(gf, mk("token_embd.weight", D, V));
        gguf_add_tensor(gf, mk("output_norm.weight", D, 1));
        gguf_add_tensor(gf, mk("output.weight", D, V));
        gguf_add_tensor(gf, mk("blk.0.attn_norm.weight", D, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_q.weight", D, D));
        gguf_add_tensor(gf, mk("blk.0.attn_k.weight", D, 128));
        gguf_add_tensor(gf, mk("blk.0.attn_v.weight", D, 128));
        gguf_add_tensor(gf, mk("blk.0.attn_output.weight", D, D));
        gguf_add_tensor(gf, mk("blk.0.ffn_norm.weight", D, 1));
        gguf_add_tensor(gf, mk("blk.0.ffn_gate.weight", D, FF));
        gguf_add_tensor(gf, mk("blk.0.ffn_up.weight", D, FF));
        gguf_add_tensor(gf, mk("blk.0.ffn_down.weight", FF, D));
        gguf_write_to_file(gf, f_m.string().c_str(), false);
        gguf_free(gf);
        ggml_free(mctx);
    }
    {
        // 4 "sessions" of ~10K byte tokens each (byte-fallback vocab: ~1 token per byte).
        std::ofstream tf(f_txt, std::ios::binary | std::ios::trunc);
        std::mt19937 trng(7u);
        static const char * words[] = { "tool", "call", "read", "file", "edit", "diff", "json", "assistant", "user", "result",
                                        "def", "return", "class", "import", "error", "fix", "test", "pass", "grep", "ls" };
        for (int d = 0; d < 4; ++d) {
            size_t n = 0;
            while (n < 10000) {
                const char * w = words[trng() % 20];
                tf << w << ((trng() % 9 == 0) ? "\n" : " ");
                n += std::strlen(w) + 1;
            }
            tf << "<|endoftext|>";
        }
    }

    {
        // 1 layer x 2 kv heads x (64 + 64) = 256 elems/token -> 1M tokens at F32 = 1.0 GiB exactly.
        const double g = amp::amp_depth_kv_cache_gib(f_m.string(), 1048576, 4.0);
        AMP_CHECK(std::fabs(g - 1.0) < 1e-9, "LONGCAL KV-cache VRAM estimate from GGUF metadata");
        AMP_CHECK(amp::amp_depth_kv_cache_gib((work / "missing.gguf").string(), 1048576, 4.0) == 0.0, "LONGCAL KV estimate: unreadable file -> 0");
    }
    amp::AmpDepthSchedule band;
    amp::amp_parse_depth_schedule("4000:9000", band, nullptr);
    const fs::path f_cal_d = work / "depth.ampcal";
    {
        amp::AmpCalOptions co;
        co.model_path       = f_m.string();
        co.out_path         = f_cal_d.string();
        co.calib_text_path  = f_txt.string();
        co.n_tokens         = 32768;
        co.chunk_size       = 512;
        co.deep_frac        = 1.0;
        co.deep_ctx_len     = 10000;
        co.depth_sched      = band;
        co.depth_win        = 256;
        co.run_probe        = true;
        co.probe_tokens     = 512;
        co.probe_max_count  = 3;
        co.depth_probe_span = 256;
        co.depth_probe_docs = 2;
        co.allow_degraded_cal = true;
        co.cpu_only         = true;
        co.n_threads        = 4;
        const amp::AmpCalSummary cs = amp::amp_run_calibration(co);
        if (!cs.ok) fprintf(stderr, "  LONGCAL depth cal error: '%s'\n", cs.error_msg.c_str());
        // 4 docs x (9000-4000)/256 = 19 windows -> 76 x 256 = 19456 sampled; prefill 4 x 4000 (windows fill the band).
        AMP_CHECK(cs.ok && cs.depth_docs_used == 4u && cs.depth_sampled_tokens == 19456u && cs.depth_prefill_tokens == 16000u,
                  "LONGCAL Pass 1B samples only in-band tokens (19456 sampled, 16000 prefill, 4 docs)");
        AMP_CHECK(cs.ok && cs.depth_probe_positions > 0u && cs.n_probes > 0u, "LONGCAL deep probe scored positions and wrote probes");
        AMP_CHECK(cs.ok && cs.tokens_processed >= 32768u, "LONGCAL short top-up fills the rest of the budget");
    }
    {
        // Band nobody reaches -> clear error (fail fast, no silent shallow run).
        amp::AmpCalOptions co;
        co.model_path      = f_m.string();
        co.out_path        = (work / "nope.ampcal").string();
        co.calib_text_path = f_txt.string();
        co.n_tokens        = 32768;
        co.chunk_size      = 512;
        co.deep_frac       = 1.0;
        co.deep_ctx_len    = 10000;
        amp::amp_parse_depth_schedule("15000:16000", co.depth_sched, nullptr);
        co.run_probe       = false;
        co.cpu_only        = true;
        co.n_threads       = 4;
        const amp::AmpCalSummary cs = amp::amp_run_calibration(co);
        AMP_CHECK(!cs.ok && cs.error_msg.find("reaches the band") != std::string::npos, "LONGCAL unreachable band -> error");
    }
    {
        // OFF: depth fields stay zero (behaviour of the base path).
        amp::AmpCalOptions co;
        co.model_path      = f_m.string();
        co.out_path        = (work / "off.ampcal").string();
        co.calib_text_path = f_txt.string();
        co.n_tokens        = 32768;
        co.chunk_size      = 512;
        co.run_probe       = true;
        co.probe_tokens    = 512;
        co.probe_max_count = 3;
        co.allow_degraded_cal = true;
        co.cpu_only        = true;
        co.n_threads       = 4;
        const amp::AmpCalSummary cs = amp::amp_run_calibration(co);
        AMP_CHECK(cs.ok && cs.depth_docs_used == 0u && cs.depth_sampled_tokens == 0u && cs.depth_prefill_tokens == 0u &&
                  cs.depth_probe_positions == 0u, "LONGCAL off: no depth path taken");
    }

    // Tape continuation == fresh prefix (same KV, same chunking) for the same window.
    {
        llama_model_params lp = llama_model_default_params();
        lp.n_gpu_layers = 0;
        llama_model * lm = llama_model_load_from_file(f_m.string().c_str(), lp);
        AMP_CHECK(lm != nullptr, "LONGCAL load tiny model");
        if (lm) {
            const llama_vocab * vocab = llama_model_get_vocab(lm);
            std::string txt;
            {
                std::ifstream ifs(f_txt, std::ios::binary);
                txt.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            }
            const std::vector<llama_token> doc = common_tokenize(vocab, txt.substr(0, 4000), false, true);
            std::unordered_set<std::string> allowed = { "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
                                                        "blk.0.attn_output.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
                                                        "blk.0.ffn_down.weight", "output.weight" };
            // cap_mode: 0 = default limits; 1 = base cap 4096 elems + large budget (oversized nodes via the budget path);
            //           2 = base cap 4096 + tiny budget (oversized nodes dropped -> strict tape must fail)
            auto run_case = [&](bool cont, int cap_mode = 0) -> double {
                amp::AmpReverseTape tape;
                tape.set_allowed_weights(allowed);
                tape.set_strict_unhandled(true);
                if (cap_mode == 1) tape.set_capture_limits(4096, 1ULL << 30);
                if (cap_mode == 2) tape.set_capture_limits(4096, 4096);
                tape.set_use_cuda(false);
                tape.set_n_threads(4);
                tape.set_n_vocab(llama_vocab_n_tokens(vocab));
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = 512; cp.n_batch = 32; cp.n_ubatch = 32; cp.n_threads = 4; cp.n_threads_batch = 4;
                cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32; cp.sj_kvarn_bits_k = 0; cp.sj_kvarn_bits_v = 0;
                cp.op_offload = false;
                cp.cb_eval = amp::AmpReverseTape::eval_callback;
                cp.cb_eval_user_data = &tape;
                llama_context * lc = llama_init_from_model(lm, cp);
                if (!lc) return -1.0;
                amp::AmpLogitGradFn fn = [&](int32_t t, const float * lg, int32_t nv, float * gz) -> double {
                    (void) t;
                    double mx = lg[0];
                    for (int32_t i = 1; i < nv; ++i) mx = std::max(mx, (double) lg[i]);
                    double se = 0.0;
                    for (int32_t i = 0; i < nv; ++i) se += std::exp((double) lg[i] - mx);
                    for (int32_t i = 0; i < nv; ++i) gz[i] = (float) (std::exp((double) lg[i] - mx) / se);
                    gz[5] -= 1.0f;
                    return -(((double) lg[5] - mx) - std::log(se));
                };
                amp::AmpBackwardHooks hooks;
                hooks.on_linear = [](const std::string &, const ggml_tensor *, const float *, const float *, const float *, int64_t, int64_t, int64_t) {};
                std::string terr;
                double loss = -1.0;
                if (cont) {
                    // window A at [64,96) with fresh prefix [0,64), then continue: gap [96,128) + window B at [128,160)
                    if (tape.run_sequence_backward(lc, doc.data() + 64, 32, fn, hooks, &terr, doc.data(), 64) >= 0.0) {
                        tape.set_continue_from(96);
                        loss = tape.run_sequence_backward(lc, doc.data() + 128, 32, fn, hooks, &terr, doc.data() + 96, 32);
                    }
                } else {
                    loss = tape.run_sequence_backward(lc, doc.data() + 128, 32, fn, hooks, &terr, doc.data(), 128);
                }
                if (loss < 0.0) fprintf(stderr, "  LONGCAL tape error: '%s'\n", terr.c_str());
                llama_free(lc);
                return loss;
            };
            const double l_fresh = run_case(false);
            const double l_cont  = run_case(true);
            AMP_CHECK(l_fresh > 0.0 && l_cont > 0.0 && std::fabs(l_fresh - l_cont) <= 1e-5 * std::max(1.0, l_fresh),
                      "LONGCAL tape continue_from window == fresh-prefix window (same loss)");
            const double l_big = run_case(true, 1);
            AMP_CHECK(l_big > 0.0 && std::fabs(l_big - l_cont) <= 1e-5 * std::max(1.0, l_cont),
                      "LONGCAL tape large-node budget path captures oversized nodes (same loss)");
            const double l_tiny = run_case(true, 2);
            AMP_CHECK(l_tiny < 0.0, "LONGCAL tape with exhausted large-node budget -> strict tape fails loudly");
            llama_model_free(lm);
        }
    }

    // YAQA Fisher at depth (exercises first-window prefill + continued windows).
    {
        amp::AmpYaqaOptions yo;
        yo.model_path      = f_m.string();
        yo.cal_path        = f_cal_d.string();
        yo.out_path        = (work / "depth.ampyaqa").string();
        yo.calib_text_path = f_txt.string();
        yo.depth_sched     = band;
        yo.iters           = 1;
        yo.n_tokens        = 256;
        yo.seq_len         = 32;
        yo.yaqa_draws      = 1;
        yo.cpu_only        = true;
        yo.n_threads       = 4;
        const amp::AmpYaqaSummary ys = amp::amp_run_yaqa_collection(yo);
        if (!ys.ok) fprintf(stderr, "  LONGCAL YAQA depth error: '%s'\n", ys.error_msg.c_str());
        AMP_CHECK(ys.ok && ys.n_tensors > 0u && fs::exists(work / "depth.ampyaqa"), "LONGCAL YAQA Fisher sampled at depth ok");
    }

    // KL polish (heal) targets at depth.
#ifdef _WIN32
    const fs::path q_exe = fs::path(self_exe).parent_path() / "llama-amp-quantize.exe";
#else
    const fs::path q_exe = fs::path(self_exe).parent_path() / "llama-amp-quantize";
#endif
    if (fs::exists(q_exe)) {
        const fs::path f_stud = work / "student.gguf";
        const std::string qcmd = "\"" + q_exe.string() + "\" -m \"" + f_m.string() + "\" -o \"" + f_stud.string() +
            "\" --bpw 6.5 --no-cal --allow-unweighted --draft-encode --quality fast --smoke-tokens 0 -t 4 --cpu-only --no-verify > \"" +
            (work / "qstud.log").string() + "\" 2>&1";
        const bool q_ok = run_cmd(qcmd.c_str()) == 0 && fs::exists(f_stud);   // run_cmd adds the outer quote pair cmd.exe strips
        AMP_CHECK(q_ok, "LONGCAL quantized tiny student ok");
        if (q_ok) {
            amp::AmpKlPolishOptions ko;
            ko.teacher_model_path = f_m.string();
            ko.student_gguf_path  = f_stud.string();
            ko.calib_text_path    = f_txt.string();
            ko.depth_sched        = band;
            ko.n_steps            = 2;
            ko.seqs_per_step      = 1;
            ko.seq_len            = 32;
            ko.train_tokens       = 64;
            ko.val_tokens         = 64;
            ko.strict_tape        = true;
            ko.cpu_only           = true;
            ko.n_threads          = 4;
            const amp::AmpKlPolishSummary ks = amp::amp_run_kl_polish(ko);
            if (!ks.ok) fprintf(stderr, "  LONGCAL polish depth error: '%s'\n", ks.error_msg.c_str());
            AMP_CHECK(ks.ok, "LONGCAL KL polish with heal targets at depth ok");
        }
    } else {
        printf("  [SKIP] LONGCAL polish (llama-amp-quantize not next to the test binary)\n");
    }
    // EXTREV-LONGCAL x EXTREV-MTOKLOSS: deep positions AND model-written targets in one run.
    {
        const fs::path f_mtxt = work / "long_sessions_masked.txt";
        {
            std::ofstream tf(f_mtxt, std::ios::binary | std::ios::trunc);
            std::mt19937 trng(11u);
            static const char * words[] = { "tool", "call", "read", "file", "edit", "diff", "json", "result", "def", "return" };
            for (int d = 0; d < 4; ++d) {
                tf << "<|amp_doc|>";
                size_t n = 0;
                int turn = 0;
                while (n < 10000) {
                    const bool tgt = (turn++ % 2) == 1; // short alternating turns: every 32-token window holds targets
                    if (tgt) tf << "<|amp_tgt|>";
                    for (int w = 0; w < 4; ++w) {
                        const char * wd = words[trng() % 10];
                        tf << wd << ' ';
                        n += std::strlen(wd) + 1;
                    }
                    if (tgt) tf << "<|/amp_tgt|>";
                    tf << '\n';
                    ++n;
                }
            }
        }
        const fs::path f_cal_m = work / "depth_tmask.ampcal";
        amp::AmpCalOptions co;
        co.model_path       = f_m.string();
        co.out_path         = f_cal_m.string();
        co.calib_text_path  = f_mtxt.string();
        co.tmask            = true;
        co.n_tokens         = 32768;
        co.chunk_size       = 512;
        co.deep_frac        = 1.0;
        co.deep_ctx_len     = 10000;
        co.depth_sched      = band;
        co.depth_win        = 256;
        co.run_probe        = true;
        co.probe_tokens     = 512;
        co.probe_max_count  = 3;
        co.depth_probe_span = 256;
        co.depth_probe_docs = 2;
        co.allow_degraded_cal = true;
        co.cpu_only         = true;
        co.n_threads        = 4;
        const amp::AmpCalSummary cs = amp::amp_run_calibration(co);
        if (!cs.ok) fprintf(stderr, "  LONGCAL x TMASK cal error: '%s'\n", cs.error_msg.c_str());
        AMP_CHECK(cs.ok && cs.depth_sampled_tokens == 19456u && cs.depth_probe_positions > 0u && cs.n_probes > 0u,
                  "LONGCAL x TMASK: depth-sampled Hessians + deep probe on model-written positions");
        if (cs.ok) {
            amp::AmpYaqaOptions yo;
            yo.model_path      = f_m.string();
            yo.cal_path        = f_cal_m.string();
            yo.out_path        = (work / "depth_tmask.ampyaqa").string();
            yo.calib_text_path = f_mtxt.string();
            yo.tmask           = true;
            yo.depth_sched     = band;
            yo.iters           = 1;
            yo.n_tokens        = 256;
            yo.seq_len         = 32;
            yo.yaqa_draws      = 1;
            yo.cpu_only        = true;
            yo.n_threads       = 4;
            const amp::AmpYaqaSummary ys = amp::amp_run_yaqa_collection(yo);
            if (!ys.ok) fprintf(stderr, "  LONGCAL x TMASK YAQA error: '%s'\n", ys.error_msg.c_str());
            AMP_CHECK(ys.ok && ys.n_tensors > 0u, "LONGCAL x TMASK: YAQA Fisher at depth on model-written positions");
        }
        const fs::path f_stud = work / "student.gguf";
        if (fs::exists(f_stud)) {
            amp::AmpKlPolishOptions ko;
            ko.teacher_model_path = f_m.string();
            ko.student_gguf_path  = f_stud.string();
            ko.calib_text_path    = f_mtxt.string();
            ko.tmask              = true;
            ko.depth_sched        = band;
            ko.n_steps            = 2;
            ko.seqs_per_step      = 1;
            ko.seq_len            = 32;
            ko.train_tokens       = 64;
            ko.val_tokens         = 64;
            ko.strict_tape        = true;
            ko.cpu_only           = true;
            ko.n_threads          = 4;
            const amp::AmpKlPolishSummary ks = amp::amp_run_kl_polish(ko);
            if (!ks.ok) fprintf(stderr, "  LONGCAL x TMASK polish error: '%s'\n", ks.error_msg.c_str());
            AMP_CHECK(ks.ok, "LONGCAL x TMASK: KL polish heal targets at depth on model-written positions");
        }
    }
    if (std::getenv("AMP_TEST_KEEP_LONGCAL") == nullptr) fs::remove_all(work, ec); // keep for base-vs-branch identity runs
    else printf("  LONGCAL kept work dir %s\n", work.string().c_str());
}

// EXTREV-MTOKLOSS: masked (model-written-only) calibration targets. Synthetic inputs, no model.
static void test_tmask_model_written_targets() {
    printf("--- test_tmask_model_written_targets ---\n");
    using amp::AmpTmaskSpan;
    // byte tokenizer: one token per byte, so flags can be checked by hand
    const amp::AmpTmaskTokenizeFn btok = [](const std::string & t) {
        std::vector<llama_token> o;
        for (unsigned char c : t) o.push_back((llama_token) c);
        return o;
    };

    // 1. marker detection + doc split
    AMP_CHECK(!amp::amp_tmask_text_has_markers("plain text\n\n\nmore"), "tmask: plain text has no markers");
    AMP_CHECK(amp::amp_tmask_text_has_markers("a<|amp_tgt|>b<|/amp_tgt|>"), "tmask: markers detected");
    {
        const auto d = amp::amp_tmask_split_docs("pre<|amp_doc|>A\n\n\nB<|amp_doc|>  \n<|amp_doc|>C");
        AMP_CHECK(d.size() == 3u && d[0] == "pre" && d[1] == "A\n\n\nB" && d[2] == "C",
                  "tmask: split on <|amp_doc|> only (not on blank lines), blank docs dropped");
    }

    // 2. span parse incl. malformed input
    {
        std::vector<AmpTmaskSpan> sp;
        std::string e;
        AMP_CHECK(amp::amp_tmask_parse_doc("U:hi<|amp_tgt|>A:yo<|/amp_tgt|>T:out<|amp_tgt|>A:ok<|/amp_tgt|>", sp, &e) &&
                  sp.size() == 4u && !sp[0].target && sp[0].text == "U:hi" && sp[1].target && sp[1].text == "A:yo" &&
                  !sp[2].target && sp[2].text == "T:out" && sp[3].target && sp[3].text == "A:ok",
                  "tmask: parse context/target spans in order");
        AMP_CHECK(!amp::amp_tmask_parse_doc("a<|amp_tgt|>b<|amp_tgt|>c<|/amp_tgt|>", sp, &e), "tmask: nested span rejected");
        AMP_CHECK(!amp::amp_tmask_parse_doc("a<|/amp_tgt|>b", sp, &e), "tmask: stray close rejected");
        AMP_CHECK(!amp::amp_tmask_parse_doc("a<|amp_tgt|>b", sp, &e), "tmask: span open at doc end rejected");
    }

    // 3. corpus tokenize: token flags, docs, counts, failure modes
    {
        amp::AmpTmaskCorpus c;
        std::string e;
        const std::string txt = "ab<|amp_tgt|>CD<|/amp_tgt|>e<|amp_doc|>xy<|amp_tgt|>Z<|/amp_tgt|>";
        AMP_CHECK(amp::amp_tmask_tokenize_corpus(txt, btok, c, &e), "tmask: tokenize masked corpus ok");
        const std::vector<uint8_t> want = { 0, 0, 1, 1, 0, 0, 0, 1 };
        AMP_CHECK(c.docs.size() == 2u && c.flat.size() == 8u && c.flat_tgt == want && c.n_tokens == 8u && c.n_target == 3u &&
                  c.flat[2] == 'C' && c.flat[7] == 'Z' && c.docs_tgt[1] == std::vector<uint8_t>({ 0, 0, 1 }),
                  "tmask: token flags mark exactly the model-written bytes");
        const auto st = amp::amp_tmask_stats(c);
        AMP_CHECK(st.n_docs == 2u && st.n_spans == 2u && std::fabs(st.target_frac - 3.0 / 8.0) < 1e-12, "tmask: stats");
        AMP_CHECK(amp::amp_tmask_tokenize_corpus("<|amp_tgt|>AB<|/amp_tgt|>c", btok, c, &e) &&
                  c.flat_tgt == std::vector<uint8_t>({ 0, 1, 0 }) && c.n_target == 1u,
                  "tmask: a session's first token is never a target (no in-session predictor)");
        AMP_CHECK(!amp::amp_tmask_tokenize_corpus("no markers at all", btok, c, &e), "tmask: unmarked text fails closed");
        AMP_CHECK(!amp::amp_tmask_tokenize_corpus("ctx only<|amp_doc|>more ctx", btok, c, &e), "tmask: zero targets fails closed");
        AMP_CHECK(!amp::amp_tmask_tokenize_corpus("a<|amp_doc|>b<|amp_tgt|>c", btok, c, &e) && e.find("document 1") != std::string::npos,
                  "tmask: malformed doc fails and names the doc");
    }

    // 4. logit-position mask: logits at i predict token i+1
    {
        const std::vector<uint8_t> tg = { 0, 0, 1, 1, 0, 0, 0, 1 };
        const std::vector<uint8_t> lm = amp::amp_tmask_logit_mask(tg);
        AMP_CHECK(lm == std::vector<uint8_t>({ 0, 1, 1, 0, 0, 0, 1, 0 }), "tmask: logit mask is the token mask shifted left by one");
        AMP_CHECK(amp::amp_tmask_count(lm, 0, 8) == 3u && amp::amp_tmask_count(lm, 6, 100) == 1u && amp::amp_tmask_count(lm, 9, 4) == 0u,
                  "tmask: count clamps to the mask");
    }

    // 5. repeat keeps tokens and flags aligned
    {
        std::vector<llama_token> t = { 1, 2, 3 };
        std::vector<uint8_t> f = { 0, 1, 0 };
        amp::amp_tmask_repeat_to(t, f, 8);
        AMP_CHECK(t == std::vector<llama_token>({ 1, 2, 3, 1, 2, 3, 1, 2 }) && f == std::vector<uint8_t>({ 0, 1, 0, 0, 1, 0, 0, 1 }),
                  "tmask: repeat_to repeats tokens and flags together");
    }

    // 6. window starts (YAQA) + probe chunks + masked probe planner
    {
        const size_t N = 4096;
        std::vector<uint8_t> lm(N, 0u);
        for (size_t i = 1000; i < 1100; ++i) lm[i] = 1u;  // inside window [768,1024) and [1024,1280)
        for (size_t i = 3000; i < 3003; ++i) lm[i] = 1u;  // window [2816,3072)
        uint64_t ntw = 0;
        const auto w = amp::amp_tmask_window_starts(N, 256, lm, &ntw);
        AMP_CHECK(w == std::vector<size_t>({ 768, 1024, 2816 }) && ntw == 103u, "tmask: YAQA windows = only windows holding targets");

        const auto cs = amp::amp_tmask_probe_chunk_starts(0, N, 256, 16, lm);
        AMP_CHECK(cs == std::vector<size_t>({ 768, 1024, 2816 }), "tmask: probe chunks = only chunks holding targets");
        const auto cs1 = amp::amp_tmask_probe_chunk_starts(0, N, 256, 2, lm);
        AMP_CHECK(cs1.size() == 2u && cs1[0] == 768u, "tmask: probe chunks spread to want_chunks");

        const amp::AmpProbeSchedule ps = amp::amp_plan_probe_schedule_masked(cs, 256, N, 4, 512, lm);
        bool all_tgt = true, asc = true, stride_ok = true;
        int64_t tot = 0;
        for (size_t c = 0; c < ps.chunk_starts.size(); ++c) {
            const auto & pl = ps.chunk_positions[c];
            tot += (int64_t) pl.size();
            for (size_t j = 0; j < pl.size(); ++j) {
                if (!lm[ps.chunk_starts[c] + (size_t) pl[j]]) all_tgt = false;
                if (j > 0 && pl[j] <= pl[j - 1]) asc = false;
                if (j > 0 && pl[j] - pl[j - 1] < 4) stride_ok = false;
            }
        }
        // targets 1000..1023 (24 -> 6 at stride 4), 1024..1099 (76 -> 19), 3000..3002 (3 -> 1)
        AMP_CHECK(all_tgt && asc && stride_ok && tot == ps.total_positions && tot == 26,
                  "tmask: masked probe scores only model-written positions, ascending, stride-thinned (26 positions)");
        const amp::AmpProbeSchedule ps8 = amp::amp_plan_probe_schedule_masked(cs, 256, N, 1, 8, lm);
        AMP_CHECK(ps8.total_positions <= 8 && ps8.total_positions > 0, "tmask: masked probe obeys the position budget");
        const std::vector<uint8_t> none(N, 0u);
        AMP_CHECK(amp::amp_plan_probe_schedule_masked(cs, 256, N, 4, 512, none).total_positions == 0,
                  "tmask: masked probe with no targets plans nothing (engine then fails closed)");
    }

    // 7. cache keys: flag off leaves keys unchanged; flag on changes them
    {
        std::array<uint8_t, 32> msha{}; msha.fill(0x31u);
        std::array<uint8_t, 32> tsha{}; tsha.fill(0x42u);
        amp::AmpCalOptions co0, co1; co1.tmask = true;
        amp::AmpYaqaOptions yo0, yo1; yo1.tmask = true;
        const std::string c0 = amp::amp_compute_cal_cache_hex(msha, co0);
        const std::string y0 = amp::amp_compute_yaqa_cache_hex(msha, tsha, yo0);
        AMP_CHECK(c0 == amp::amp_compute_cal_cache_hex(msha, amp::AmpCalOptions()) &&
                  y0 == amp::amp_compute_yaqa_cache_hex(msha, tsha, amp::AmpYaqaOptions()),
                  "tmask: default (off) cache keys are stable");
        AMP_CHECK(c0 != amp::amp_compute_cal_cache_hex(msha, co1) && y0 != amp::amp_compute_yaqa_cache_hex(msha, tsha, yo1),
                  "tmask: --tmask changes the cal and YAQA cache keys");
    }
}

#ifdef GGML_USE_CUDA
static double exact_quadratic_loss(
        const float * W_ref,
        const uint8_t * q_bytes,
        int64_t M,
        int64_t K,
        bool is_nvfp4,
        float tensor_scale,
        const double * H) {
    std::vector<float> W_rec((size_t) M * (size_t) K, 0.0f);
    if (is_nvfp4) {
        const auto * tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
        const size_t row_b = ggml_row_size(GGML_TYPE_NVFP4, K);
        for (int64_t r = 0; r < M; ++r) {
            tr->to_float(q_bytes + (size_t) r * row_b, W_rec.data() + (size_t) r * (size_t) K, K);
            for (int64_t c = 0; c < K; ++c) W_rec[(size_t) r * (size_t) K + (size_t) c] *= tensor_scale;
        }
    } else {
        const int64_t nu = K / 64;
        for (int64_t slab = 0; slab < M / 16; ++slab) {
            s4g64_dequantize_slab_f32_ex(
                q_bytes + (size_t) slab * (size_t) nu * S4G64_UNIT_BYTES,
                K,
                W_rec.data() + (size_t) slab * 16u * (size_t) K,
                0ULL, 0, tensor_scale);
        }
    }
    double loss = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t i = 0; i < K; ++i) {
            const double di = (double) W_rec[(size_t) r * (size_t) K + (size_t) i] - (double) W_ref[(size_t) r * (size_t) K + (size_t) i];
            double hdj = 0.0;
            for (int64_t j = 0; j < K; ++j) {
                const double dj = (double) W_rec[(size_t) r * (size_t) K + (size_t) j] - (double) W_ref[(size_t) r * (size_t) K + (size_t) j];
                hdj += H[(size_t) i * (size_t) K + (size_t) j] * dj;
            }
            loss += di * hdj;
        }
    }
    return loss;
}

static void test_s4g64_and_nvfp4_gptq(bool cpu_only) {
    const int64_t M = 64;
    const int64_t K = 256;
    const int64_t N_ACT = 48; // low-rank correlated Hessian so GPTQ compensation shines strongly!
    amp::PortableRng rng(20261214ULL);

    std::vector<float> W((size_t) M * (size_t) K);
    for (size_t i = 0; i < W.size(); ++i) W[i] = 0.08f * rng.next_normal_f32();
    for (int64_t r = 0; r < M; ++r) {
        W[(size_t) r * (size_t) K + 17] *= 5.0f;
        W[(size_t) r * (size_t) K + 99] *= 4.0f;
    }

    std::vector<double> X((size_t) N_ACT * (size_t) K);
    for (int64_t t = 0; t < N_ACT; ++t) {
        double common = (double) rng.next_normal_f32();
        for (int64_t c = 0; c < K; ++c) {
            X[(size_t) t * (size_t) K + (size_t) c] = 0.7 * common + 0.3 * (double) rng.next_normal_f32();
        }
    }
    std::vector<double> H((size_t) K * (size_t) K, 0.0);
    for (int64_t t = 0; t < N_ACT; ++t) {
        for (int64_t i = 0; i < K; ++i) {
            for (int64_t j = 0; j < K; ++j) {
                H[(size_t) i * (size_t) K + (size_t) j] += X[(size_t) t * (size_t) K + (size_t) i] * X[(size_t) t * (size_t) K + (size_t) j] / (double) N_ACT;
            }
        }
    }

    const size_t s4_bytes = (size_t) (M / 16) * (size_t) (K / 64) * S4G64_UNIT_BYTES;
    const size_t nv_bytes = (size_t) M * ggml_row_size(GGML_TYPE_NVFP4, K);

    s4g64_hess_plan plan_s4_cpu, plan_nv_cpu;
    AMP_CHECK(s4g64_build_hess_plan(H.data(), K, false, 0.01, true, plan_s4_cpu), "s4g64 hess plan (cpu)");
    AMP_CHECK(s4g64_build_hess_plan(H.data(), K, true,  0.01, true, plan_nv_cpu), "nvfp4 hess plan (cpu)");

    std::vector<uint8_t> buf_s4_rtn(s4_bytes), buf_s4_gptq_cpu(s4_bytes), buf_nv_rtn(nv_bytes), buf_nv_gptq_cpu(nv_bytes);
    s4g64_quant_stats st_s4_rtn, st_s4_gptq_cpu, st_nv_rtn, st_nv_gptq_cpu;

    s4g64_quant_opts opts_s4_rtn{}; opts_s4_rtn.enable_gptq = false; opts_s4_rtn.cpu_only = true;
    s4g64_quant_opts opts_s4_g{};   opts_s4_g.enable_gptq   = true;  opts_s4_g.cpu_only   = true;
    s4g64_quant_opts opts_nv_rtn{}; opts_nv_rtn.use_nvfp4   = true;  opts_nv_rtn.enable_gptq = false; opts_nv_rtn.cpu_only = true;
    s4g64_quant_opts opts_nv_g{};   opts_nv_g.use_nvfp4     = true;  opts_nv_g.enable_gptq   = true;  opts_nv_g.cpu_only   = true;

    AMP_CHECK(s4g64_encode_matrix(W.data(), M, K, nullptr, H.data(), opts_s4_rtn, buf_s4_rtn.data(), s4_bytes, &st_s4_rtn) && st_s4_rtn.ok, "s4g64-rtn encode");
    AMP_CHECK(s4g64_encode_matrix(W.data(), M, K, &plan_s4_cpu, H.data(), opts_s4_g, buf_s4_gptq_cpu.data(), s4_bytes, &st_s4_gptq_cpu) && st_s4_gptq_cpu.ok, "s4g64-gptq cpu encode");
    AMP_CHECK(s4g64_encode_matrix(W.data(), M, K, nullptr, H.data(), opts_nv_rtn, buf_nv_rtn.data(), nv_bytes, &st_nv_rtn) && st_nv_rtn.ok, "nvfp4-rtn encode");
    AMP_CHECK(s4g64_encode_matrix(W.data(), M, K, &plan_nv_cpu, H.data(), opts_nv_g, buf_nv_gptq_cpu.data(), nv_bytes, &st_nv_gptq_cpu) && st_nv_gptq_cpu.ok, "nvfp4-gptq cpu encode");

    const double loss_s4_rtn  = exact_quadratic_loss(W.data(), buf_s4_rtn.data(), M, K, false, st_s4_rtn.tensor_scale, H.data());
    const double loss_s4_gptq = exact_quadratic_loss(W.data(), buf_s4_gptq_cpu.data(), M, K, false, st_s4_gptq_cpu.tensor_scale, H.data());
    const double loss_nv_rtn  = exact_quadratic_loss(W.data(), buf_nv_rtn.data(), M, K, true, st_nv_rtn.tensor_scale, H.data());
    const double loss_nv_gptq = exact_quadratic_loss(W.data(), buf_nv_gptq_cpu.data(), M, K, true, st_nv_gptq_cpu.tensor_scale, H.data());

    AMP_CHECK(loss_s4_gptq < 0.70 * loss_s4_rtn, "S4G64-GPTQ strictly lowers correlated tr(Delta^T Delta H) vs S4G64-RTN");
    AMP_CHECK(loss_nv_gptq < 0.70 * loss_nv_rtn, "NVFP4-GPTQ strictly lowers correlated tr(Delta^T Delta H) vs NVFP4-RTN");
    AMP_CHECK(st_nv_rtn.n_subnormals == 0 && st_nv_gptq_cpu.n_subnormals == 0, "NVFP4 scalar scale keeps 0 UE4M3 subnormals");

    if (!cpu_only) {
        std::vector<uint8_t> buf_s4_gpu(s4_bytes), buf_nv_gpu(nv_bytes);
        s4g64_hess_plan plan_s4_gpu, plan_nv_gpu;
        AMP_CHECK(s4g64_build_hess_plan(H.data(), K, false, 0.01, false, plan_s4_gpu), "s4g64 hess plan (gpu)");
        AMP_CHECK(s4g64_build_hess_plan(H.data(), K, true,  0.01, false, plan_nv_gpu), "nvfp4 hess plan (gpu)");
        s4g64_quant_stats st_s4_gpu, st_nv_gpu;
        s4g64_quant_opts o_s4_gpu = opts_s4_g; o_s4_gpu.cpu_only = false;
        s4g64_quant_opts o_nv_gpu = opts_nv_g; o_nv_gpu.cpu_only = false;
        // Force GPU path via direct test at M=512 (M*K=131072 >= 65536) for full cublasSgemm + CUDA kernel parity
        const int64_t M_big = 512;
        std::vector<float> W_big((size_t) M_big * (size_t) K);
        for (int64_t r = 0; r < M_big; ++r) {
            std::memcpy(W_big.data() + (size_t) r * (size_t) K, W.data() + (size_t) (r % M) * (size_t) K, (size_t) K * sizeof(float));
        }
        const size_t s4_big = (size_t) (M_big / 16) * (size_t) (K / 64) * S4G64_UNIT_BYTES;
        const size_t nv_big = (size_t) M_big * ggml_row_size(GGML_TYPE_NVFP4, K);
        std::vector<uint8_t> s4_c(s4_big), s4_g(s4_big), nv_c(nv_big), nv_g(nv_big);
        s4g64_quant_stats sc1, sg1, sc2, sg2;
        AMP_CHECK(s4g64_encode_matrix(W_big.data(), M_big, K, &plan_s4_cpu, H.data(), opts_s4_g, s4_c.data(), s4_big, &sc1), "s4 big cpu");
        AMP_CHECK(s4g64_encode_matrix(W_big.data(), M_big, K, &plan_s4_gpu, H.data(), o_s4_gpu,  s4_g.data(), s4_big, &sg1), "s4 big gpu");
        AMP_CHECK(s4g64_encode_matrix(W_big.data(), M_big, K, &plan_nv_cpu, H.data(), opts_nv_g, nv_c.data(), nv_big, &sc2), "nv big cpu");
        AMP_CHECK(s4g64_encode_matrix(W_big.data(), M_big, K, &plan_nv_gpu, H.data(), o_nv_gpu,  nv_g.data(), nv_big, &sg2), "nv big gpu");
        const double lc1 = exact_quadratic_loss(W_big.data(), s4_c.data(), M_big, K, false, sc1.tensor_scale, H.data());
        const double lg1 = exact_quadratic_loss(W_big.data(), s4_g.data(), M_big, K, false, sg1.tensor_scale, H.data());
        const double lc2 = exact_quadratic_loss(W_big.data(), nv_c.data(), M_big, K, true,  sc2.tensor_scale, H.data());
        const double lg2 = exact_quadratic_loss(W_big.data(), nv_g.data(), M_big, K, true,  sg2.tensor_scale, H.data());
        AMP_CHECK(std::abs(lg1 - lc1) / std::max(lc1, 1e-12) < 1e-3, "S4G64-GPTQ CPU vs GPU quadratic loss parity (<0.1%)");
        AMP_CHECK(std::abs(lg2 - lc2) / std::max(lc2, 1e-12) < 1e-3, "NVFP4-GPTQ CPU vs GPU quadratic loss parity (<0.1%)");

        // Also test K=512, M=256 so GPU Hessian path (K >= 512: symm + rot64 rows/cols + cublasDgemm Schur)
        // and GPU RTN path (k_s4g64_encode_rtn_all / k_nvfp4_encode_rtn_all) are directly verified against CPU!
        {
            const int64_t M5 = 256, K5 = 512, N5 = 64;
            std::vector<float> W5((size_t) M5 * (size_t) K5);
            for (size_t i = 0; i < W5.size(); ++i) W5[i] = 0.08f * rng.next_normal_f32();
            for (int64_t r = 0; r < M5; ++r) {
                W5[(size_t) r * (size_t) K5 + 31]  *= 5.0f;
                W5[(size_t) r * (size_t) K5 + 333] *= 4.0f;
            }
            std::vector<double> X5((size_t) N5 * (size_t) K5);
            for (int64_t t = 0; t < N5; ++t) {
                const double common = (double) rng.next_normal_f32();
                for (int64_t c = 0; c < K5; ++c) {
                    X5[(size_t) t * (size_t) K5 + (size_t) c] = 0.65 * common + 0.35 * (double) rng.next_normal_f32();
                }
            }
            std::vector<double> H5((size_t) K5 * (size_t) K5, 0.0);
            for (int64_t t = 0; t < N5; ++t) {
                for (int64_t i = 0; i < K5; ++i) {
                    const double xi = X5[(size_t) t * (size_t) K5 + (size_t) i];
                    for (int64_t j = 0; j < K5; ++j) {
                        H5[(size_t) i * (size_t) K5 + (size_t) j] += (xi * X5[(size_t) t * (size_t) K5 + (size_t) j]) / (double) N5;
                    }
                }
            }
            s4g64_hess_plan p5_s4_c, p5_s4_g, p5_nv_c, p5_nv_g;
            AMP_CHECK(s4g64_build_hess_plan(H5.data(), K5, false, 0.01, true,  p5_s4_c), "K=512 s4g64 hess plan (cpu)");
            AMP_CHECK(s4g64_build_hess_plan(H5.data(), K5, false, 0.01, false, p5_s4_g), "K=512 s4g64 hess plan (gpu)");
            AMP_CHECK(s4g64_build_hess_plan(H5.data(), K5, true,  0.01, true,  p5_nv_c), "K=512 nvfp4 hess plan (cpu)");
            AMP_CHECK(s4g64_build_hess_plan(H5.data(), K5, true,  0.01, false, p5_nv_g), "K=512 nvfp4 hess plan (gpu)");

            auto max_rel_vec = [](const std::vector<float> & a, const std::vector<float> & b) {
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double d = (double) a[i] - (double) b[i];
                    num += d * d;
                    den += (double) a[i] * (double) a[i];
                }
                return std::sqrt(num / std::max(den, 1e-30));
            };
            AMP_CHECK(max_rel_vec(p5_s4_c.U_rot, p5_s4_g.U_rot) < 1e-5, "K=512 GPU vs CPU S4G64 U_rot parity");
            AMP_CHECK(max_rel_vec(p5_s4_c.D_sub64, p5_s4_g.D_sub64) < 1e-5, "K=512 GPU vs CPU S4G64 D_sub64 parity");
            AMP_CHECK(max_rel_vec(p5_nv_c.U_rot, p5_nv_g.U_rot) < 1e-5, "K=512 GPU vs CPU NVFP4 U_rot parity");
            AMP_CHECK(max_rel_vec(p5_nv_c.D_sub64, p5_nv_g.D_sub64) < 1e-5, "K=512 GPU vs CPU NVFP4 D_sub64 parity");

            const size_t s4_5 = (size_t) (M5 / 16) * (size_t) (K5 / 64) * S4G64_UNIT_BYTES;
            const size_t nv_5 = (size_t) M5 * ggml_row_size(GGML_TYPE_NVFP4, K5);
            std::vector<uint8_t> b_s4_rc(s4_5), b_s4_rg(s4_5), b_s4_gc(s4_5), b_s4_gg(s4_5);
            std::vector<uint8_t> b_nv_rc(nv_5), b_nv_rg(nv_5), b_nv_gc(nv_5), b_nv_gg(nv_5);
            s4g64_quant_stats q_s4_rc, q_s4_rg, q_s4_gc, q_s4_gg;
            s4g64_quant_stats q_nv_rc, q_nv_rg, q_nv_gc, q_nv_gg;

            s4g64_quant_opts o_s4_rc{}; o_s4_rc.enable_gptq = false; o_s4_rc.cpu_only = true;
            s4g64_quant_opts o_s4_rg{}; o_s4_rg.enable_gptq = false; o_s4_rg.cpu_only = false;
            s4g64_quant_opts o_s4_gg{}; o_s4_gg.enable_gptq = true;  o_s4_gg.cpu_only = false;
            s4g64_quant_opts o_nv_rc{}; o_nv_rc.use_nvfp4 = true; o_nv_rc.enable_gptq = false; o_nv_rc.cpu_only = true;
            s4g64_quant_opts o_nv_rg{}; o_nv_rg.use_nvfp4 = true; o_nv_rg.enable_gptq = false; o_nv_rg.cpu_only = false;
            s4g64_quant_opts o_nv_gg{}; o_nv_gg.use_nvfp4 = true; o_nv_gg.enable_gptq = true;  o_nv_gg.cpu_only = false;

            AMP_CHECK(s4g64_encode_matrix(W5.data(), M5, K5, nullptr, H5.data(), o_s4_rc, b_s4_rc.data(), s4_5, &q_s4_rc) && q_s4_rc.ok, "K=512 s4 rtn cpu");
            AMP_CHECK(s4g64_encode_matrix(W5.data(), M5, K5, nullptr, H5.data(), o_s4_rg, b_s4_rg.data(), s4_5, &q_s4_rg) && q_s4_rg.ok, "K=512 s4 rtn gpu");
            AMP_CHECK(s4g64_encode_matrix(W5.data(), M5, K5, nullptr, H5.data(), o_nv_rc, b_nv_rc.data(), nv_5, &q_nv_rc) && q_nv_rc.ok, "K=512 nv rtn cpu");
            AMP_CHECK(s4g64_encode_matrix(W5.data(), M5, K5, nullptr, H5.data(), o_nv_rg, b_nv_rg.data(), nv_5, &q_nv_rg) && q_nv_rg.ok, "K=512 nv rtn gpu");
            AMP_CHECK(s4g64_encode_matrix(W5.data(), M5, K5, &p5_s4_c, H5.data(), opts_s4_g, b_s4_gc.data(), s4_5, &q_s4_gc) && q_s4_gc.ok, "K=512 s4 gptq cpu");
            AMP_CHECK(s4g64_encode_matrix(W5.data(), M5, K5, &p5_s4_g, H5.data(), o_s4_gg,   b_s4_gg.data(), s4_5, &q_s4_gg) && q_s4_gg.ok, "K=512 s4 gptq gpu");
            AMP_CHECK(s4g64_encode_matrix(W5.data(), M5, K5, &p5_nv_c, H5.data(), opts_nv_g, b_nv_gc.data(), nv_5, &q_nv_gc) && q_nv_gc.ok, "K=512 nv gptq cpu");
            AMP_CHECK(s4g64_encode_matrix(W5.data(), M5, K5, &p5_nv_g, H5.data(), o_nv_gg,   b_nv_gg.data(), nv_5, &q_nv_gg) && q_nv_gg.ok, "K=512 nv gptq gpu");

            const double l5_s4_rc = exact_quadratic_loss(W5.data(), b_s4_rc.data(), M5, K5, false, q_s4_rc.tensor_scale, H5.data());
            const double l5_s4_rg = exact_quadratic_loss(W5.data(), b_s4_rg.data(), M5, K5, false, q_s4_rg.tensor_scale, H5.data());
            const double l5_nv_rc = exact_quadratic_loss(W5.data(), b_nv_rc.data(), M5, K5, true,  q_nv_rc.tensor_scale, H5.data());
            const double l5_nv_rg = exact_quadratic_loss(W5.data(), b_nv_rg.data(), M5, K5, true,  q_nv_rg.tensor_scale, H5.data());
            const double l5_s4_gc = exact_quadratic_loss(W5.data(), b_s4_gc.data(), M5, K5, false, q_s4_gc.tensor_scale, H5.data());
            const double l5_s4_gg = exact_quadratic_loss(W5.data(), b_s4_gg.data(), M5, K5, false, q_s4_gg.tensor_scale, H5.data());
            const double l5_nv_gc = exact_quadratic_loss(W5.data(), b_nv_gc.data(), M5, K5, true,  q_nv_gc.tensor_scale, H5.data());
            const double l5_nv_gg = exact_quadratic_loss(W5.data(), b_nv_gg.data(), M5, K5, true,  q_nv_gg.tensor_scale, H5.data());

            AMP_CHECK(std::abs(l5_s4_rg - l5_s4_rc) / std::max(l5_s4_rc, 1e-12) < 1e-3, "K=512 S4G64-RTN CPU vs GPU parity (<0.1%)");
            AMP_CHECK(std::abs(l5_nv_rg - l5_nv_rc) / std::max(l5_nv_rc, 1e-12) < 1e-3, "K=512 NVFP4-RTN CPU vs GPU parity (<0.1%)");
            AMP_CHECK(std::abs(l5_s4_gg - l5_s4_gc) / std::max(l5_s4_gc, 1e-12) < 1e-3, "K=512 S4G64-GPTQ CPU vs GPU parity (<0.1%)");
            AMP_CHECK(std::abs(l5_nv_gg - l5_nv_gc) / std::max(l5_nv_gc, 1e-12) < 1e-3, "K=512 NVFP4-GPTQ CPU vs GPU parity (<0.1%)");
            AMP_CHECK(l5_s4_gg < 0.70 * l5_s4_rg, "K=512 GPU S4G64-GPTQ strictly improves over GPU S4G64-RTN");
            AMP_CHECK(l5_nv_gg < 0.70 * l5_nv_rg, "K=512 GPU NVFP4-GPTQ strictly improves over GPU NVFP4-RTN");

            // Verify GPU stats kernel matches CPU reference s4g64_verify_dequant_cpu identically
            s4g64_quant_stats cpu_ref_s4, cpu_ref_nv;
            AMP_CHECK(s4g64_verify_dequant_cpu(W5.data(), b_s4_gg.data(), M5, K5, false, q_s4_gg.tensor_scale, H5.data(), &cpu_ref_s4), "K=512 s4 verify cpu ref");
            AMP_CHECK(s4g64_verify_dequant_cpu(W5.data(), b_nv_gg.data(), M5, K5, true,  q_nv_gg.tensor_scale, H5.data(), &cpu_ref_nv), "K=512 nv verify cpu ref");
            AMP_CHECK(q_s4_gg.n_subnormals == cpu_ref_s4.n_subnormals &&
                      q_s4_gg.nan_count == cpu_ref_s4.nan_count &&
                      q_s4_gg.n_neg8_used == cpu_ref_s4.n_neg8_used &&
                      std::abs(q_s4_gg.cos_sim - cpu_ref_s4.cos_sim) < 1e-5 &&
                      std::abs(q_s4_gg.rel_w_rmse - cpu_ref_s4.rel_w_rmse) < 1e-5 &&
                      std::abs(q_s4_gg.weighted_rel_err - cpu_ref_s4.weighted_rel_err) < 1e-5,
                      "S4G64 GPU verify stats match CPU verify ref");
            AMP_CHECK(q_nv_gg.n_subnormals == cpu_ref_nv.n_subnormals &&
                      q_nv_gg.nan_count == cpu_ref_nv.nan_count &&
                      std::abs(q_nv_gg.cos_sim - cpu_ref_nv.cos_sim) < 1e-5 &&
                      std::abs(q_nv_gg.rel_w_rmse - cpu_ref_nv.rel_w_rmse) < 1e-5 &&
                      std::abs(q_nv_gg.weighted_rel_err - cpu_ref_nv.weighted_rel_err) < 1e-5,
                      "NVFP4 GPU verify stats match CPU verify ref");

            // Also verify S4qArena GPU plan_id reuse (calling encode twice with same plan_id yields bitwise identical output)
            std::vector<uint8_t> b_s4_gg2(s4_5);
            s4g64_quant_stats q_s4_gg2;
            AMP_CHECK(s4g64_encode_matrix(W5.data(), M5, K5, &p5_s4_g, H5.data(), o_s4_gg, b_s4_gg2.data(), s4_5, &q_s4_gg2) && q_s4_gg2.ok, "K=512 s4 gptq plan_id reuse");
            AMP_CHECK(b_s4_gg2 == b_s4_gg, "S4qArena GPU plan_id reuse produces bitwise identical output");
        }
        s4g64_release_cuda_cache();
        (void) st_s4_gpu; (void) st_nv_gpu;
    }

    printf("  [PASS] test_s4g64_and_nvfp4_gptq (S4G64 RTN=%.4f -> GPTQ=%.4f | NVFP4 RTN=%.4f -> GPTQ=%.4f)\n",
           loss_s4_rtn, loss_s4_gptq, loss_nv_rtn, loss_nv_gptq);
}
#endif



// ENC-UPGRADE: transactional CUDA syrk. A failure part way through a multi-tile update must leave the accumulator
// exactly as it was, so the caller's CPU fallback adds the update once (it used to keep the finished tiles: 2x).
static void test_yaqa_cuda_syrk_transactional(bool cpu_only) {
#ifdef GGML_USE_CUDA
    if (cpu_only) return;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return;
    const int64_t D = 4500, T = 9;   // 2x2 tile grid -> 3 upper tiles: (0,0), (0,1), (1,1)
    std::mt19937 rng(77u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> X((size_t) T * (size_t) D), w((size_t) T, 1.0f);
    for (auto & v : X) v = nd(rng);
    for (int fail_at : { 0, 1, 2 }) {
        std::vector<double> acc((size_t) D * (size_t) D, 0.5);
        amp::amp_yaqa_cuda_test_syrk_fail_after(fail_at);
        const bool ok = amp::amp_yaqa_cuda_weighted_syrk_f64(X.data(), w.data(), T, D, acc.data());
        amp::amp_yaqa_cuda_test_syrk_fail_after(-1);
        size_t touched = 0;
        for (double v : acc) touched += (v != 0.5);
        char msg[160];
        snprintf(msg, sizeof msg, "syrk failing before tile %d returns false and leaves the accumulator untouched (%zu changed)", fail_at, touched);
        AMP_CHECK(!ok && touched == 0, msg);
    }
    // disarmed: one call adds exactly one update (spot check)
    std::vector<double> acc((size_t) D * (size_t) D, 0.0);
    const bool ok = amp::amp_yaqa_cuda_weighted_syrk_f64(X.data(), w.data(), T, D, acc.data());
    double ref = 0.0;
    for (int64_t t = 0; t < T; ++t) ref += (double) X[(size_t) t * D + 10] * (double) X[(size_t) t * D + 4400];
    AMP_CHECK(ok && std::abs(acc[(size_t) 10 * D + 4400] - ref) <= 1e-4 * (1.0 + std::abs(ref)), "disarmed syrk adds one update across tiles");
    printf("  [PASS] cuda syrk transactional on failure\n");
#else
    (void) cpu_only;
#endif
}

// ENC-UPGRADE (Astra P1 #4): the row plan keeps the conditional within-block metric S_O. U_O alone cannot separate
// diag(100, 1) from diag(1, 1) (both give U_O = I); S_O_diag can, and its normalized weights must equal the
// diagonal-A path's weights for a diagonal A at identical damping.
static void test_row_plan_conditional_metric(bool cpu_only) {
    // (a) diagonal A: S_O_diag = damped diagonal, weights = diag-path normalization of the damped diagonal
    {
        const int64_t M = 64, br = 16;
        const double damp = 0.05;
        std::vector<double> A((size_t) M * M, 0.0);
        for (int64_t i = 0; i < M; ++i) A[(size_t) i * M + i] = (i % 2 == 0) ? 100.0 : 1.0;
        ai4_v3_row_hess_plan plan;
        const bool ok = ai4_v3_build_row_hess_plan_fp64(A.data(), M, br, damp, plan);
        AMP_CHECK(ok && (int64_t) plan.S_O_diag.size() == M, "row plan built with S_O_diag");
        double mean = 0.0;
        for (int64_t i = 0; i < M; ++i) mean += A[(size_t) i * M + i];
        mean /= (double) M;
        double max_err = 0.0, max_uo = 0.0;
        std::vector<double> damped((size_t) M);
        for (int64_t i = 0; i < M; ++i) {
            const double d = A[(size_t) i * M + i];
            damped[(size_t) i] = d + std::max(std::max(1e-12, damp * mean), 0.01 * damp * d);
            max_err = std::max(max_err, std::abs((double) plan.S_O_diag[(size_t) i] - damped[(size_t) i]) / damped[(size_t) i]);
            for (int64_t j = 0; j < M; ++j) if (j != i) max_uo = std::max(max_uo, (double) std::abs(plan.U_O[(size_t) i * M + j]));
        }
        AMP_CHECK(max_uo == 0.0, "diagonal A gives U_O = I (U_O alone cannot weight rows)");
        AMP_CHECK(max_err < 1e-6, "S_O_diag equals the damped diagonal for a diagonal A (all blocks incl. block 0)");
        std::vector<float> w;
        AMP_CHECK(ai4_v3_row_plan_row_weights(plan, w) && (int64_t) w.size() == M, "row-plan weights built");
        double dm = 0.0;
        for (double v : damped) dm += v;
        dm /= (double) M;
        double werr = 0.0, wsum = 0.0;
        for (int64_t i = 0; i < M; ++i) { werr = std::max(werr, std::abs((double) w[(size_t) i] - damped[(size_t) i] / dm)); wsum += w[(size_t) i]; }
        AMP_CHECK(werr < 1e-5 && std::abs(wsum - (double) M) < 1e-3, "row-plan weights = diag-path normalization (mean 1)");
        AMP_CHECK(w[0] > 20.0f * w[1], "diag(100,1) rows are told apart (weight ratio > 20)");
    }
    // (b) dense SPD A, two blocks: block 1 keeps diag(A11), block 0 gets diag(A00 - A01 A11^-1 A10)
    {
        const int64_t M = 32, br = 16;
        const double damp = 1e-6;
        std::mt19937 rng(5u);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<double> G((size_t) M * 40);
        for (auto & v : G) v = nd(rng);
        std::vector<double> A((size_t) M * M, 0.0);
        for (int64_t i = 0; i < M; ++i) for (int64_t j = 0; j < M; ++j) {
            double acc = (i == j) ? 0.5 : 0.0;
            for (int64_t k = 0; k < 40; ++k) acc += G[(size_t) i * 40 + k] * G[(size_t) j * 40 + k];
            A[(size_t) i * M + j] = acc;
        }
        ai4_v3_row_hess_plan plan;
        const bool ok = ai4_v3_build_row_hess_plan_fp64(A.data(), M, br, damp, plan);
        AMP_CHECK(ok, "dense row plan built");
        // reference with the same damping on the diagonal
        double mean = 0.0;
        for (int64_t i = 0; i < M; ++i) mean += A[(size_t) i * M + i];
        mean /= (double) M;
        std::vector<double> Ad = A;
        for (int64_t i = 0; i < M; ++i) Ad[(size_t) i * M + i] += std::max(std::max(1e-12, damp * mean), 0.01 * damp * A[(size_t) i * M + i]);
        // Schur complement of the trailing block by Gaussian elimination of rows/cols 16..31
        std::vector<double> S = Ad;
        for (int64_t p = M - 1; p >= br; --p) {
            const double piv = S[(size_t) p * M + p];
            for (int64_t i = 0; i < p; ++i) {
                const double f = S[(size_t) i * M + p] / piv;
                for (int64_t j = 0; j < p; ++j) S[(size_t) i * M + j] -= f * S[(size_t) p * M + j];
            }
        }
        double e1 = 0.0, e0 = 0.0;
        for (int64_t i = br; i < M; ++i) e1 = std::max(e1, std::abs(plan.S_O_diag[(size_t) i] - Ad[(size_t) i * M + i]) / Ad[(size_t) i * M + i]);
        for (int64_t i = 0; i < br; ++i) e0 = std::max(e0, std::abs(plan.S_O_diag[(size_t) i] - S[(size_t) i * M + i]) / S[(size_t) i * M + i]);
        char msg[160];
        snprintf(msg, sizeof msg, "dense A: S_O_diag = conditional block diagonals (last block err %.2e, block 0 Schur err %.2e)", e1, e0);
        AMP_CHECK(e1 < 1e-5 && e0 < 1e-4, msg);
    }
#ifdef GGML_USE_CUDA
    // (c) GPU builder (M > 512) keeps the same S_O_diag as the CPU builder
    if (!cpu_only) {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
            const int64_t M = 640, br = 128;
            std::mt19937 rng(9u);
            std::normal_distribution<double> nd(0.0, 1.0);
            std::vector<double> G((size_t) M * 700);
            for (auto & v : G) v = nd(rng);
            std::vector<double> A((size_t) M * M, 0.0);
            for (int64_t i = 0; i < M; ++i) for (int64_t j = i; j < M; ++j) {
                double acc = 0.0;
                for (int64_t k = 0; k < 700; ++k) acc += G[(size_t) i * 700 + k] * G[(size_t) j * 700 + k];
                A[(size_t) i * M + j] = A[(size_t) j * M + i] = acc;
            }
            ai4_v3_row_hess_plan pc, pg;
            const bool okc = ai4_v3_build_row_hess_plan_fp64(A.data(), M, br, 0.05, pc);
            const bool okg = ai4_v3_build_row_hess_plan_gpu_fp64(A.data(), M, br, 0.05, pg);
            double e = 0.0;
            for (int64_t i = 0; okc && okg && i < M; ++i) e = std::max(e, std::abs((double) pc.S_O_diag[(size_t) i] - pg.S_O_diag[(size_t) i]) / std::max(1e-12, (double) pc.S_O_diag[(size_t) i]));
            char msg[128];
            snprintf(msg, sizeof msg, "GPU row plan S_O_diag matches CPU (max rel err %.2e)", e);
            AMP_CHECK(okc && okg && e < 1e-4, msg);
        }
    }
#else
    (void) cpu_only;
#endif
    printf("  [PASS] row plan conditional within-block metric\n");
}

// ENC-UPGRADE (Astra P1 #5): the polish validation KL is KL256+tail, a lower bound on full-vocab KL. The gap is
// exactly p_tail * KL(tail-conditional), and mass moved inside the tail is invisible to the lumped metric.
static void test_kl_full_vs_lumped_tail() {
    const int32_t V = 4000, topk = 256;
    std::mt19937 rng(11u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> zt((size_t) V), zs((size_t) V);
    for (int32_t v = 0; v < V; ++v) { zt[(size_t) v] = 2.0f * nd(rng); zs[(size_t) v] = zt[(size_t) v] + 0.4f * nd(rng); }
    const double full = amp::amp_kl_full_vocab(zt.data(), zs.data(), V);
    const double lump = amp::amp_kl_lumped_tail(zt.data(), zs.data(), V, topk);
    // exact gap = p_tail * KL(p_tail* || q_tail*) over the teacher's tail ids
    const amp::AmpTeacherPosCache tp = amp::amp_extract_teacher_pos(zt.data(), V, topk);
    std::vector<char> in_top((size_t) V, 0);
    for (int32_t id : tp.ids) in_top[(size_t) id] = 1;
    double mt = -1e30, ms = -1e30;
    for (int32_t v = 0; v < V; ++v) { mt = std::max(mt, (double) zt[(size_t) v]); ms = std::max(ms, (double) zs[(size_t) v]); }
    double st = 0, ss = 0, tt = 0, ts = 0;
    for (int32_t v = 0; v < V; ++v) {
        const double a = std::exp(zt[(size_t) v] - mt), b = std::exp(zs[(size_t) v] - ms);
        st += a; ss += b;
        if (!in_top[(size_t) v]) { tt += a; ts += b; }
    }
    double kl_tail = 0.0;
    for (int32_t v = 0; v < V; ++v) {
        if (in_top[(size_t) v]) continue;
        const double p = std::exp(zt[(size_t) v] - mt) / tt, q = std::exp(zs[(size_t) v] - ms) / ts;
        kl_tail += p * std::log(p / q);
    }
    const double gap = (tt / st) * kl_tail;
    char msg[192];
    snprintf(msg, sizeof msg, "full-vocab KL %.6f = KL256+tail %.6f + p_tail*KL(tail) %.6f (residual %.2e)", full, lump, gap, full - lump - gap);
    AMP_CHECK(full >= lump && std::abs(full - lump - gap) <= 1e-5 * (1.0 + full), msg);
    // moving mass inside the student's tail: lumped unchanged, full changes
    std::vector<float> zs2 = zs;
    int32_t moved = 0;
    for (int32_t v = 0; v < V && moved < 200; ++v) if (!in_top[(size_t) v]) { zs2[(size_t) v] += (moved % 2 ? 1.5f : -1.5f); ++moved; }
    // renormalize so the student's total tail mass stays the same
    double tail_before = 0, tail_after = 0;
    for (int32_t v = 0; v < V; ++v) if (!in_top[(size_t) v]) { tail_before += std::exp(zs[(size_t) v] - ms); tail_after += std::exp(zs2[(size_t) v] - ms); }
    const float shift = (float) std::log(tail_before / tail_after);
    for (int32_t v = 0; v < V; ++v) if (!in_top[(size_t) v]) zs2[(size_t) v] += shift;
    const double lump2 = amp::amp_kl_lumped_tail(zt.data(), zs2.data(), V, topk);
    const double full2 = amp::amp_kl_full_vocab(zt.data(), zs2.data(), V);
    snprintf(msg, sizeof msg, "tail redistribution: KL256+tail %.6f -> %.6f (blind), full %.6f -> %.6f", lump, lump2, full, full2);
    AMP_CHECK(std::abs(lump2 - lump) < 1e-5 && full2 > full + 1e-4, msg);
    printf("  [PASS] %s\n", msg);
}

// ENC-UPGRADE: floor meter + scalar-sketch map.
static void test_floor_meter_and_sketch_map() {
    // format efficiency: AIT4_U2_512 0.86 dB from the floor -> 82%; AI65NL ~44%
    AMP_CHECK(std::abs(amp::amp_floor_pct(GGML_TYPE_AIT4_U2_512) - 82.0) < 1.5, "AIT4_U2_512 ~82% of the Gaussian floor");
    AMP_CHECK(amp::amp_floor_pct(GGML_TYPE_AI65NL) < 50.0 && amp::amp_floor_pct(GGML_TYPE_AI65NL) > 40.0, "AI65NL 40-50% of the floor");
    AMP_CHECK(amp::amp_floor_group("blk.12.ffn_up.weight") == "ffn_up" && amp::amp_floor_group("blk.3.attn_output.weight") == "attn_output" &&
              amp::amp_floor_group("output.weight") == "output" && amp::amp_floor_group("token_embd.weight") == "token_embd",
              "projection groups from tensor names");
    // sketch twins
    AMP_CHECK(amp::amp_scalar_sketch_twin(GGML_TYPE_AIT4_U2_512, 6656) == GGML_TYPE_Q4_K, "AIT4 -> Q4_K");
    AMP_CHECK(amp::amp_scalar_sketch_twin(GGML_TYPE_AIT3_U2_512, 19968) == GGML_TYPE_Q3_K, "AIT3 -> Q3_K");
    AMP_CHECK(amp::amp_scalar_sketch_twin(GGML_TYPE_AIT2_U2_512, 4096) == GGML_TYPE_Q2_K, "AIT2 -> Q2_K");
    AMP_CHECK(amp::amp_scalar_sketch_twin(GGML_TYPE_AIT5_U, 4096) == GGML_TYPE_Q5_K, "AIT5_U -> Q5_K");
    AMP_CHECK(amp::amp_scalar_sketch_twin(GGML_TYPE_AIF35_V3_128, 4224) == GGML_TYPE_Q4_0, "K % 256 != 0 -> Q4_0 fallback");
    AMP_CHECK(amp::amp_scalar_sketch_twin(GGML_TYPE_AI65NL, 4096) == GGML_TYPE_COUNT, "AI65NL is already fast: no twin");
    // water-fill: two equal groups at different rates -> the optimum spreads evenly and projects less error
    {
        std::vector<amp::AmpFloorTensor> ts(2);
        ts[0].name = "blk.0.ffn_up.weight";   ts[0].params = 1e8; ts[0].type = GGML_TYPE_AIT4_U2_512;
        ts[1].name = "blk.0.ffn_gate.weight"; ts[1].params = 1e8; ts[1].type = GGML_TYPE_AI8H;
        const amp::AmpFloorReport r = amp::amp_floor_meter(ts, amp::AmpFloorOptions{});
        AMP_CHECK(std::abs(r.wf_bpw[0] - r.wf_bpw[1]) < 1e-3 && std::abs(r.wf_bpw[0] - r.bpw) < 1e-3, "equal sensitivity -> equal water-filled bpw");
        AMP_CHECK(r.wf_err_practical < r.total_err && r.wf_err_floor < r.wf_err_practical, "water-fill beats the plan; floor beats practical");
    }
    // Glimmer-like plan: the AIT4 bucket must come out ~96% of the error and trigger the imbalance warning
    {
        std::vector<amp::AmpFloorTensor> ts;
        auto add = [&](const std::string & n, double p, ggml_type t) { amp::AmpFloorTensor x; x.name = n; x.params = p; x.type = t; ts.push_back(x); };
        const double ffn = 6656.0 * 19968.0, att = 6656.0 * 4096.0, kv = 6656.0 * 256.0;
        for (int l = 0; l < 52; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            const bool full = (l % 4) == 3;
            const bool down_hi = (l < 8) || full || (l >= 35 && l <= 39) || l >= 45;
            const bool gate_hi = (l < 8) || full;
            add(b + "ffn_gate.weight", ffn, GGML_TYPE_AIT4_U2_512);
            add(b + "ffn_up.weight", ffn, GGML_TYPE_AIT4_U2_512);
            add(b + "ffn_down.weight", ffn, down_hi ? GGML_TYPE_AI65NL : GGML_TYPE_AIT4_U2_512);
            add(b + "attn_q.weight", att, full ? GGML_TYPE_AI8H : GGML_TYPE_AI65NL);
            add(b + "attn_gate.weight", att, gate_hi ? GGML_TYPE_AI8H : GGML_TYPE_AIT4_U2_512);
            add(b + "attn_output.weight", att, GGML_TYPE_AI8H);
            add(b + "attn_k.weight", kv, GGML_TYPE_AI8H);
            add(b + "attn_v.weight", kv, GGML_TYPE_AI8H);
        }
        add("output.weight", 6656.0 * 202048.0, GGML_TYPE_Q6_K);
        const amp::AmpFloorReport r = amp::amp_floor_meter(ts, amp::AmpFloorOptions{});
        double ait4 = 0.0;
        for (size_t i = 0; i < r.tensors.size(); ++i) if (r.tensors[i].type == GGML_TYPE_AIT4_U2_512) ait4 += r.err[i];
        const double share = ait4 / r.total_err;
        bool warned = false;
        for (const auto & w : r.warnings) warned |= (w.find("WARNING:") == 0 && w.find("projected") != std::string::npos);
        char msg[160];
        snprintf(msg, sizeof msg, "Glimmer-like plan: AIT4 bucket projected %.1f%% of error (measured map 96.1%%), imbalance warned", 100.0 * share);
        AMP_CHECK(share > 0.94 && share < 0.98 && warned, msg);
        printf("  [PASS] %s\n", msg);
        bool hole = false;
        for (const auto & w : r.warnings) hole |= w.find("no 5-bit rung") != std::string::npos;
        AMP_CHECK(!hole, "qualified ladder with AIT5V_U2_512 (5.03125 bpw) closes the 5-bit rung hole");
        // Moving the AIT4 FFN bucket to AIT5V_U2_512 reduces projected total error cleanly with zero 5-bit hole warning
        std::vector<amp::AmpFloorTensor> t5 = ts;
        for (auto & x : t5) if (x.type == GGML_TYPE_AIT4_U2_512) { x.type = GGML_TYPE_AIT5V_U2_512; x.bytes = 0.0; }
        const amp::AmpFloorReport r5 = amp::amp_floor_meter(t5, amp::AmpFloorOptions{});
        bool hole5 = false;
        for (const auto & w : r5.warnings) hole5 |= w.find("no 5-bit rung") != std::string::npos;
        AMP_CHECK(!hole5 && r5.total_err < r.total_err * 0.35, "AIT5V_U2_512 plan has no 5-bit-hole warning and cuts projected error >65%");
    }
    printf("  [PASS] floor meter + sketch map\n");
}

// ENC-UPGRADE: --scalar-sketch end to end on a tiny model: phase 1 writes the exact trellis plan, emits Q4_K twins.
static void test_scalar_sketch_cli(const std::string & self_exe, bool cpu_only) {
    const fs::path bin_dir = fs::path(self_exe).parent_path();
    fs::path q_exe = bin_dir / "llama-amp-quantize";
#if defined(_WIN32)
    q_exe = bin_dir / "llama-amp-quantize.exe";
#endif
    if (!fs::exists(q_exe)) { printf("  [PASS] test_scalar_sketch_cli (CLI binary skipped)\n"); return; }
    const fs::path tmp_dir = fs::temp_directory_path() / "test_amp_scalar_sketch";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    const fs::path src_gguf = tmp_dir / "src.gguf";
    struct ggml_init_params mp = { 64u * 1024u * 1024u, nullptr, false };
    struct ggml_context * mctx = ggml_init(mp);
    std::mt19937 rng(3u);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    auto make_t = [&](const char * name, int64_t K, int64_t M) {
        ggml_tensor * t = (M == 1) ? ggml_new_tensor_1d(mctx, GGML_TYPE_F32, K) : ggml_new_tensor_2d(mctx, GGML_TYPE_F32, K, M);
        ggml_set_name(t, name);
        float * p = reinterpret_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = (M == 1) ? 1.0f : nd(rng);
        return t;
    };
    struct gguf_context * gf = gguf_init_empty();
    gguf_set_val_str(gf, "general.architecture", "llama");
    gguf_set_val_u32(gf, "llama.block_count", 1u);
    gguf_set_val_u32(gf, "llama.attention.head_count_kv", 4u);
    gguf_set_val_u32(gf, "llama.attention.key_length", 128u);
    gguf_add_tensor(gf, make_t("token_embd.weight", 512, 256));
    gguf_add_tensor(gf, make_t("output_norm.weight", 512, 1));
    gguf_add_tensor(gf, make_t("output.weight", 512, 256));
    gguf_add_tensor(gf, make_t("blk.0.ffn_up.weight", 1024, 512));
    gguf_add_tensor(gf, make_t("blk.0.ffn_down.weight", 512, 1024));
    gguf_write_to_file(gf, src_gguf.string().c_str(), false);
    gguf_free(gf);
    ggml_free(mctx);
    const fs::path plan_p = tmp_dir / "plan.txt";
    { std::ofstream f(plan_p); f << "blk.0.ffn_up.weight ait4_u2_512\nblk.0.ffn_down.weight ait4_u2_512\n"; }
    const fs::path out_p = tmp_dir / "sketch.gguf", log_p = tmp_dir / "sketch.log";
    const std::string cmd = "\"" + q_exe.string() + "\" -m \"" + src_gguf.string() + "\" -o \"" + out_p.string() + "\" --work-dir \"" +
        (tmp_dir / "work").string() + "\" --plan-file \"" + plan_p.string() + "\" --force-plan --no-cal --allow-unweighted --quality fast" +
        " --smoke-tokens 0 --scalar-sketch" + (cpu_only ? " --cpu-only" : "") + " -t 4 > \"" + log_p.string() + "\" 2>&1";
    const int rc = run_cmd(cmd.c_str());
    std::ifstream lf(log_p);
    const std::string log((std::istreambuf_iterator<char>(lf)), std::istreambuf_iterator<char>());
    std::ifstream tf(out_p.string() + ".trellis-plan.txt");
    const std::string tplan((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
    AMP_CHECK(rc == 0 && fs::exists(out_p), "--scalar-sketch encode succeeds");
    AMP_CHECK(tplan.find("blk.0.ffn_up.weight ait4_u2_512") != std::string::npos &&
              tplan.find("blk.0.ffn_down.weight ait4_u2_512") != std::string::npos, "phase-2 trellis plan keeps the AIT4 types");
    AMP_CHECK(log.find("[floor-meter]") != std::string::npos && log.find("[scalar-sketch] PHASE 2") != std::string::npos,
              "floor meter printed and phase-2 command given");
    bool q4k_up = false, q4k_down = false;
    if (rc == 0) {
        struct ggml_context * mc = nullptr;
        gguf_init_params gp = { true, &mc };
        gguf_context * g = gguf_init_from_file(out_p.string().c_str(), gp);
        if (g) {
            const ggml_tensor * u = ggml_get_tensor(mc, "blk.0.ffn_up.weight");
            const ggml_tensor * d = ggml_get_tensor(mc, "blk.0.ffn_down.weight");
            q4k_up = u && u->type == GGML_TYPE_Q4_K;
            q4k_down = d && d->type == GGML_TYPE_Q4_K;
            gguf_free(g);
            ggml_free(mc);
        }
    }
    AMP_CHECK(q4k_up && q4k_down, "sketch GGUF stores the Q4_K twins");
    if (g_failures == 0) fs::remove_all(tmp_dir, ec);
    printf("  [PASS] scalar sketch CLI\n");
}

// HiLo within-tensor row splits in the global allocator and the floor meter: fractional rates between rungs.
static void test_hilo_alloc_and_floor_meter() {
    auto dense_unit = [](const char * name, int64_t K, int64_t M, const std::vector<amp::AmpGlobalRung> & rungs) {
        amp::AmpGlobalUnit u;
        u.name = name; u.layer_idx = 0; u.K = K; u.M = M; u.n_params = (uint64_t) K * (uint64_t) M;
        u.sens = (double) u.n_params;
        u.allowed_rungs = rungs;
        return u;
    };
    auto rung_of = [](ggml_type t) {
        for (const auto & r : amp::amp_global_default_rungs()) if (r.type == t) return r;
        return amp::AmpGlobalRung{};
    };
    amp::AmpGlobalAllocOptions base;
    base.domain_outlier_cap = 0.0;
    base.depth_rebalance_beta = 0.0;

    // 1. fractional targets on one dense [4096 x 4096] unit
    struct Case { double bpw; ggml_type hi, lo; bool low_ladder; };
    const Case cases[] = {
        { 5.50, GGML_TYPE_AI65NL,       GGML_TYPE_AIT5V_U2_512, false },
        { 4.50, GGML_TYPE_AIT5V_U2_512, GGML_TYPE_AIT4_U2_512,  false },
        { 2.50, GGML_TYPE_AIT3_U2_512,  GGML_TYPE_AIT2_U2_512,  true  }, // AIT2 / AIT3 / AIT4 ladder: AIF25 not offered
    };
    for (const Case & cs : cases) {
        const std::vector<amp::AmpGlobalRung> rungs = cs.low_ladder
            ? std::vector<amp::AmpGlobalRung>{ rung_of(GGML_TYPE_AIT2_U2_512), rung_of(GGML_TYPE_AIT3_U2_512), rung_of(GGML_TYPE_AIT4_U2_512) }
            : amp::amp_global_default_rungs();
        const std::vector<amp::AmpGlobalUnit> units = { dense_unit("blk.0.ffn_down.weight", 4096, 4096, rungs) };
        amp::AmpGlobalAllocOptions o = base;
        o.budget_bytes = (uint64_t) ((double) units[0].n_params * cs.bpw / 8.0);
        o.enable_hilo = true;
        const auto rh = amp::amp_solve_global_lagrangian(units, o);
        o.enable_hilo = false;
        const auto ru = amp::amp_solve_global_lagrangian(units, o);
        char msg[256];
        snprintf(msg, sizeof msg, "%.2f bpw target -> %s (%.4f bpw, distortion %.4g vs uniform %s %.4g)", cs.bpw,
                 rh.choices.empty() ? "?" : amp::amp_hilo_choice_str(rh.choices[0]).c_str(), rh.avg_bpw, rh.total_distortion,
                 ru.choices.empty() ? "?" : ggml_type_name(ru.choices[0].type), ru.total_distortion);
        bool ok = rh.ok && ru.ok && rh.choices.size() == 1 && ru.choices.size() == 1;
        if (ok) {
            const auto & c = rh.choices[0];
            const double bpw_lo = amp::amp_format_eff_bpw(cs.lo), bpw_hi = amp::amp_format_eff_bpw(cs.hi);
            ok = c.is_hilo && c.type_hi == cs.hi && c.type_lo == cs.lo && c.type == cs.hi &&
                 c.m_hi % 16 == 0 && c.m_lo % 16 == 0 && c.m_hi >= 16 && c.m_lo >= 16 && c.m_hi + c.m_lo == 4096 &&
                 rh.used_bytes <= o.budget_bytes && rh.avg_bpw > bpw_lo && rh.avg_bpw < bpw_hi &&
                 c.bytes == amp::amp_hilo_exact_bytes(cs.hi, cs.lo, 4096, 4096, c.m_hi, 1, false) &&
                 rh.total_distortion < ru.total_distortion && !ru.choices[0].is_hilo;
        }
        AMP_CHECK(ok, msg);
        printf("  [PASS] %s\n", msg);
    }

    // 2. non-uniform row sensitivity: 10% of rows hold 60% of the mass -> the split captures more than its row share
    {
        amp::AmpGlobalUnit u = dense_unit("blk.1.ffn_down.weight", 4096, 4096, amp::amp_global_default_rungs());
        amp::AmpGlobalAllocOptions o = base;
        o.enable_hilo = true;
        o.budget_bytes = (uint64_t) ((double) u.n_params * 5.50 / 8.0);
        const auto r_uni = amp::amp_solve_global_lagrangian({ u }, o);
        u.row_sens.assign(4096, 0.4 / 3686.0);
        for (int r = 0; r < 410; ++r) u.row_sens[(size_t) (r * 10)] = 0.6 / 410.0;   // spread the hot rows
        const auto r_ns = amp::amp_solve_global_lagrangian({ u }, o);
        const bool ok = r_uni.ok && r_ns.ok && r_ns.choices[0].is_hilo &&
                        r_ns.total_distortion < r_uni.total_distortion &&
                        r_ns.choices[0].hi_sens_share > (double) r_ns.choices[0].m_hi / 4096.0 + 1e-9 &&
                        std::abs(r_uni.choices[0].hi_sens_share - (double) r_uni.choices[0].m_hi / 4096.0) < 1e-12 &&
                        std::abs(amp::amp_hilo_sens_share(u.row_sens, 4096, 410) - 0.6) < 1e-9;
        AMP_CHECK(ok, "non-uniform row sensitivity: S_hi > M_hi / M and strictly lower distortion than uniform rows");
        printf("  [PASS] non-uniform row sensitivity boosts the HiLo split (S_hi=%.3f at M_hi=%lld)\n",
               r_ns.ok ? r_ns.choices[0].hi_sens_share : 0.0, r_ns.ok ? (long long) r_ns.choices[0].m_hi : 0LL);
    }

    // 3. enable_hilo off (or every unit opted out) leaves the plan untouched
    {
        std::vector<amp::AmpGlobalUnit> units;
        for (int l = 0; l < 6; ++l) {
            amp::AmpGlobalUnit u = dense_unit(("blk." + std::to_string(l) + ".ffn_up.weight").c_str(), 1024, 512 + 128 * l, {});
            u.layer_idx = l;
            u.sens = (double) u.n_params * (1.0 + 0.37 * l);
            units.push_back(u);
        }
        amp::AmpGlobalAllocOptions o = base;
        uint64_t np = 0; for (const auto & u : units) np += u.n_params;
        o.budget_bytes = (uint64_t) ((double) np * 4.7 / 8.0);
        const auto r_off = amp::amp_solve_global_lagrangian(units, o);
        auto units_opt_out = units;
        for (auto & u : units_opt_out) u.allow_hilo = false;
        o.enable_hilo = true;
        const auto r_opt = amp::amp_solve_global_lagrangian(units_opt_out, o);
        bool same = r_off.ok && r_opt.ok && r_off.choices.size() == r_opt.choices.size() && r_off.used_bytes == r_opt.used_bytes;
        for (size_t i = 0; same && i < r_off.choices.size(); ++i) {
            const auto & a = r_off.choices[i];
            const auto & b = r_opt.choices[i];
            same = a.type == b.type && a.bytes == b.bytes && !a.is_hilo && !b.is_hilo &&
                   a.type_hi == a.type && a.type_lo == a.type && a.m_hi == units[i].M && a.m_lo == 0;
        }
        AMP_CHECK(same, "enable_hilo=false and allow_hilo=false give the same non-HiLo plan");
        printf("  [PASS] HiLo off: plan unchanged\n");
    }

    // 4. routed MoE group: one split shared by every expert of the [K, M, E] tensor
    {
        auto moe_units = [&]() {
            std::vector<amp::AmpGlobalUnit> us;
            for (int e = 0; e < 4; ++e) {
                amp::AmpGlobalUnit u = dense_unit("blk.3.ffn_down_exps.weight", 512, 256, {});
                u.layer_idx = 3; u.expert_idx = e; u.is_routed_moe = true;
                us.push_back(u);
            }
            return us;
        };
        const auto us = moe_units();
        amp::AmpGlobalAllocOptions o = base;
        o.enable_hilo = true;
        o.max_expert_codes_per_layer = 1;
        const double np = 4.0 * 512.0 * 256.0;
        o.budget_bytes = (uint64_t) (np * 0.5 * (amp::amp_format_eff_bpw(GGML_TYPE_AIT4_U2_512) + amp::amp_format_eff_bpw(GGML_TYPE_AIT5V_U2_512)) / 8.0);
        const auto rs = amp::amp_solve_global_lagrangian(us, o);
        o.hilo_per_expert_perm = true;
        const auto rp = amp::amp_solve_global_lagrangian(us, o);
        auto uniform_split = [](const amp::AmpGlobalAllocResult & r, uint64_t & sum) {
            sum = 0;
            if (!r.ok || r.choices.size() != 4) return false;
            const auto & c0 = r.choices[0];
            bool ok = c0.is_hilo;
            for (const auto & c : r.choices) {
                ok = ok && c.is_hilo && c.type_hi == c0.type_hi && c.type_lo == c0.type_lo && c.m_hi == c0.m_hi && c.m_lo == c0.m_lo &&
                     c.per_expert_perm == c0.per_expert_perm;
                sum += c.bytes;
            }
            return ok && sum == r.used_bytes && r.used_bytes <= r.budget_bytes;
        };
        uint64_t ss = 0, sp = 0;
        const bool ok_s = uniform_split(rs, ss), ok_p = uniform_split(rp, sp);
        const bool same_split = ok_s && ok_p && rs.choices[0].m_hi == rp.choices[0].m_hi && rs.choices[0].type_hi == rp.choices[0].type_hi &&
                                rs.choices[0].type_lo == rp.choices[0].type_lo;
        AMP_CHECK(ok_s && ok_p && !rs.choices[0].per_expert_perm && rp.choices[0].per_expert_perm &&
                  rs.choices[0].type_hi == GGML_TYPE_AIT5V_U2_512 && rs.choices[0].type_lo == GGML_TYPE_AIT4_U2_512,
                  "MoE group: every expert carries the same HiLo split, bytes sum to used <= budget");
        AMP_CHECK(same_split && sp - ss == 4ull * 256ull * 3ull, "per-expert row maps cost exactly 4 * M_packed * (E - 1) more bytes");
        printf("  [PASS] MoE group HiLo split (%s, shared %llu B vs per-expert %llu B)\n",
               ok_s ? amp::amp_hilo_choice_str(rs.choices[0]).c_str() : "?", (unsigned long long) ss, (unsigned long long) sp);
    }

    // 5. whole 3D unit with per-expert row maps and M * E row sensitivity
    {
        amp::AmpGlobalUnit u = dense_unit("blk.4.ffn_up_exps.weight", 512, 256, amp::amp_global_default_rungs());
        u.is_routed_moe = true;
        u.n_params = 512ull * 256ull * 4ull;
        u.sens = (double) u.n_params;
        u.row_sens.resize(256 * 4);
        for (size_t i = 0; i < u.row_sens.size(); ++i) u.row_sens[i] = 1.0 + (double) ((i * 37) % 101);
        for (const auto & rg : u.allowed_rungs) u.rung_bytes.push_back((uint64_t) amp::amp_exact_tensor_nbytes(rg.type, 512, 256, 4));
        amp::AmpGlobalAllocOptions o = base;
        o.enable_hilo = true;
        o.hilo_per_expert_perm = true;
        o.budget_bytes = (uint64_t) ((double) u.n_params * 4.6 / 8.0);
        const auto r = amp::amp_solve_global_lagrangian({ u }, o);
        const bool ok = r.ok && r.choices.size() == 1 && r.choices[0].is_hilo && r.choices[0].per_expert_perm &&
                        r.choices[0].bytes == amp::amp_hilo_exact_bytes(r.choices[0].type_hi, r.choices[0].type_lo, 512, 256, r.choices[0].m_hi, 4, true) &&
                        r.choices[0].hi_sens_share > (double) r.choices[0].m_hi / 256.0 && r.used_bytes <= o.budget_bytes;
        AMP_CHECK(ok, "whole-3D unit: per-expert row maps priced exactly, S_hi from M*E row sensitivity");
        printf("  [PASS] whole-3D HiLo unit with per-expert row maps (%s)\n", r.ok ? amp::amp_hilo_choice_str(r.choices[0]).c_str() : "?");
    }

    // 6. odd rows: M = 50 packs to 64 rows (14 padded rows in .lo)
    {
        AMP_CHECK(amp::amp_hilo_packed_rows(50) == 64 && amp::amp_hilo_packed_rows(64) == 64 && amp::amp_hilo_packed_rows(1) == 16,
                  "packed rows round up to the 16-row slab");
        AMP_CHECK(amp::amp_hilo_exact_bytes(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 512, 50, 16, 1, false) == 16u * 544u + 48u * 288u + 64u * 4u,
                  "odd-row HiLo bytes include the padded rows and the row map");
        AMP_CHECK(amp::amp_hilo_exact_bytes(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 512, 50, 8, 1, false) == 0 &&
                  amp::amp_hilo_exact_bytes(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 512, 50, 64, 1, false) == 0,
                  "misaligned or degenerate splits are rejected");
        const std::vector<amp::AmpGlobalRung> rungs_nogpu = { { GGML_TYPE_Q4_0, 4.5, amp::amp_floor_rel_mse(GGML_TYPE_Q4_0) },
                                                              { GGML_TYPE_Q8_0, 8.5, amp::amp_floor_rel_mse(GGML_TYPE_Q8_0) } };
        {
            const amp::AmpGlobalUnit u_ng = dense_unit("output.weight", 512, 50, rungs_nogpu);
            amp::AmpGlobalAllocOptions o_ng = base;
            o_ng.enable_hilo = true;
            o_ng.budget_bytes = 23000;
            const auto r_ng = amp::amp_solve_global_lagrangian({ u_ng }, o_ng);
            AMP_CHECK(r_ng.ok && !r_ng.choices[0].is_hilo, "non-GPU HiLo rungs (Q8_0/Q4_0) are filtered out to prevent CPU fallback");
        }
        const std::vector<amp::AmpGlobalRung> rungs = { { GGML_TYPE_AIT4_U2_512, 4.03125, amp::amp_floor_rel_mse(GGML_TYPE_AIT4_U2_512) },
                                                        { GGML_TYPE_AI65NL,      6.6250,  amp::amp_floor_rel_mse(GGML_TYPE_AI65NL) } };
        const amp::AmpGlobalUnit u = dense_unit("output.weight", 512, 50, rungs);
        amp::AmpGlobalAllocOptions o = base;
        o.enable_hilo = true;
        o.budget_bytes = 20000;
        const auto r = amp::amp_solve_global_lagrangian({ u }, o);
        const bool ok = r.ok && r.choices[0].is_hilo && r.choices[0].m_hi + r.choices[0].m_lo == 64 &&
                        r.choices[0].type_hi == GGML_TYPE_AI65NL && r.choices[0].type_lo == GGML_TYPE_AIT4_U2_512 &&
                        r.choices[0].bytes == amp::amp_hilo_exact_bytes(GGML_TYPE_AI65NL, GGML_TYPE_AIT4_U2_512, 512, 50, r.choices[0].m_hi, 1, false) &&
                        r.used_bytes <= 20000u;
        AMP_CHECK(ok, "M=50 head: HiLo choice packs 64 rows and prices the padding");
        printf("  [PASS] odd-row HiLo (M=50 -> %s, %llu B)\n", r.ok ? amp::amp_hilo_choice_str(r.choices[0]).c_str() : "?",
               r.ok ? (unsigned long long) r.used_bytes : 0ULL);
    }

    // 7. floor meter: HiLo tensors and the 5.03 -> 6.56 rung hole
    {
        amp::AmpFloorTensor h;
        h.name = "blk.0.ffn_down.weight"; h.params = 1e8;
        h.type = GGML_TYPE_AI65NL; h.type_lo = GGML_TYPE_AIT5V_U2_512; h.hi_frac = 0.5; h.hi_sens_share = 0.7;
        const double d_ref = 0.7 * amp::amp_floor_rel_mse(GGML_TYPE_AI65NL) + 0.3 * amp::amp_floor_rel_mse(GGML_TYPE_AIT5V_U2_512);
        const std::string ts = amp::amp_floor_type_str(h);
        const double bpw_ref = 0.5 * amp::amp_floor_fmt(GGML_TYPE_AI65NL).bpw + 0.5 * amp::amp_floor_fmt(GGML_TYPE_AIT5V_U2_512).bpw;
        AMP_CHECK(amp::amp_floor_is_hilo(h) && std::abs(amp::amp_floor_tensor_rel_mse(h) - d_ref) < 1e-12 &&
                  std::abs(amp::amp_floor_tensor_bpw(h) - bpw_ref) < 1e-12 &&
                  ts.find("hilo(") == 0 && ts.find("ai65nl") != std::string::npos && ts.find("ait5v_u2_512") != std::string::npos,
                  "HiLo floor tensor: S-weighted MSE, row-weighted bpw, hilo(...) type string");
        amp::AmpFloorTensor plain = h;
        plain.type_lo = GGML_TYPE_COUNT;
        AMP_CHECK(!amp::amp_floor_is_hilo(plain) && amp::amp_floor_tensor_rel_mse(plain) == amp::amp_floor_rel_mse(GGML_TYPE_AI65NL) &&
                  amp::amp_floor_tensor_pct(plain) == amp::amp_floor_pct(GGML_TYPE_AI65NL) && amp::amp_floor_type_str(plain) == "ai65nl",
                  "non-HiLo floor tensor unchanged");

        // two equal groups whose water-fill wants ~5.83 bpw: AIT5V + AI65NL uniform plans sit in the hole; HiLo plans do not
        auto mk = [](const char * n, ggml_type t, ggml_type tl, double s) {
            amp::AmpFloorTensor x; x.name = n; x.params = 1e8; x.type = t; x.type_lo = tl; x.hi_frac = 0.5; x.hi_sens_share = s; return x;
        };
        const std::vector<amp::AmpFloorTensor> uni = { mk("blk.0.ffn_up.weight", GGML_TYPE_AIT5V_U2_512, GGML_TYPE_COUNT, -1.0),
                                                       mk("blk.0.ffn_gate.weight", GGML_TYPE_AI65NL, GGML_TYPE_COUNT, -1.0) };
        const std::vector<amp::AmpFloorTensor> hl  = { mk("blk.0.ffn_up.weight", GGML_TYPE_AI65NL, GGML_TYPE_AIT5V_U2_512, 0.7),
                                                       mk("blk.0.ffn_gate.weight", GGML_TYPE_AI65NL, GGML_TYPE_AIT5V_U2_512, 0.7) };
        const amp::AmpFloorReport ru = amp::amp_floor_meter(uni, amp::AmpFloorOptions{});
        const amp::AmpFloorReport rh = amp::amp_floor_meter(hl, amp::AmpFloorOptions{});
        auto has_hole = [](const amp::AmpFloorReport & r) {
            bool h2 = false;
            for (const auto & w : r.warnings) h2 |= w.find("-bit hole") != std::string::npos;
            return h2;
        };
        bool hilo_types = false;
        for (const auto & g : rh.groups) hilo_types |= g.types.find("hilo(") != std::string::npos;
        AMP_CHECK(has_hole(ru), "uniform AIT5V + AI65NL plan wanting ~5.8 bpw trips the rung-hole warning");
        AMP_CHECK(!has_hole(rh) && hilo_types, "HiLo plan at the same rate closes the rung hole");
        AMP_CHECK(std::abs(rh.bytes - ru.bytes) < 1.0 && rh.total_err < ru.total_err,
                  "HiLo plan: same bytes, lower projected error than the uniform rung mix");
        printf("  [PASS] floor meter HiLo accounting (err %.4g -> %.4g at %.3f bpw, hole closed)\n", ru.total_err, rh.total_err, rh.bpw);
    }
}

// HiLo within-tensor row splits: ranking, partition, validation, the CPU ops and the quantizer CLI end to end.
static bool hilo_test_encode(ggml_type t, const float * W, int64_t rows, int64_t K, std::vector<uint8_t> & out) {
    const size_t nb = amp::amp_exact_tensor_nbytes(t, K, rows, 1);
    if (nb == 0) return false;
    out.assign(nb, 0);
    if (!ai4_v3_is_v3_type(t)) {
        ggml_quantize_init(t);
        return ggml_quantize_chunk(t, W, out.data(), 0, rows, K, nullptr) == nb;
    }
    ai4_v3_encode_opts o;
    o.mm_iters = 0;
    o.refine_passes = 1;
    o.n_threads = 8;
    return ai4_v3_cpu_encode_tensor_ex(t, W, rows, K, nullptr, nullptr, o, out.data(), nb);
}

// The HiLo tests check the split format and the ops, not trellis search quality: a narrow AIT5V beam keeps each 16-row slab
// encode to seconds on CPU (same bitstream and decode). Scoped so other groups keep the default beam; the quantizer CLI inherits it.
struct hilo_ait5v_beam_scope {
    std::string prev;
    bool had = false;
    hilo_ait5v_beam_scope() {
        if (const char * v = std::getenv("AMP_AIT5V_KEEP")) { prev = v; had = true; return; }
#if defined(_WIN32)
        _putenv_s("AMP_AIT5V_KEEP", "32");
#else
        setenv("AMP_AIT5V_KEEP", "32", 1);
#endif
    }
    ~hilo_ait5v_beam_scope() {
        if (had) return;
#if defined(_WIN32)
        _putenv_s("AMP_AIT5V_KEEP", "");
#else
        unsetenv("AMP_AIT5V_KEEP");
#endif
    }
};

static double hilo_rel_err(const std::vector<float> & a, const std::vector<float> & ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size() && i < ref.size(); ++i) {
        num += ((double) a[i] - ref[i]) * ((double) a[i] - ref[i]);
        den += (double) ref[i] * ref[i];
    }
    return a.size() == ref.size() && den > 0.0 ? std::sqrt(num / den) : 1e30;
}

static bool hilo_perm_sorted(const int32_t * p, int64_t n) {
    for (int64_t i = 1; i < n; ++i) {
        if (p[i] < 0) continue;
        if (p[i - 1] >= 0 && p[i - 1] > p[i]) return false;
    }
    return true;
}

static void test_hilo_partition_and_ranking() {
    std::string err;
    {   // spec parser
        amp::AmpHiloSpec sp;
        AMP_CHECK(amp::amp_hilo_parse_spec("hilo:ai65nl:1024:ait5v_u2_512", sp, &err) && sp.type_hi == GGML_TYPE_AI65NL &&
                  sp.type_lo == GGML_TYPE_AIT5V_U2_512 && sp.m_hi == 1024, "spec with a row count parses");
        AMP_CHECK(amp::amp_hilo_parse_spec("hilo:q8_0:25%:q4_0", sp, &err) && sp.pct == 25.0 && amp::amp_hilo_spec_rows(sp, 260) == 64,
                  "percent spec parses and snaps to 16 rows (25% of 260 -> 64)");
        AMP_CHECK(!amp::amp_hilo_parse_spec("hilo:q8_0:q4_0", sp, &err), "spec without rows is rejected");
        AMP_CHECK(!amp::amp_hilo_parse_spec("hilo:q8_0:32:q8_0", sp, &err), "spec with equal tiers is rejected");
        AMP_CHECK(!amp::amp_hilo_parse_spec("hilo:nosuch:32:q4_0", sp, &err), "spec with an unknown type is rejected");
        AMP_CHECK(amp::amp_hilo_parse_spec(amp::amp_hilo_spec_str(GGML_TYPE_Q8_0, 48, GGML_TYPE_Q4_0), sp, &err) && sp.m_hi == 48,
                  "spec string round-trips");
    }
    {   // M=50: M_packed=64, 14 sentinels at the end of .lo, the 16 best rows in .hi, both tiers sorted
        const int64_t K = 32, M = 50;
        std::vector<double> scores((size_t) M);
        for (int64_t r = 0; r < M; ++r) scores[(size_t) r] = (double) ((r * 37) % 50);
        amp::AmpHiloPartition p;
        AMP_CHECK(amp::amp_hilo_build_partition(scores, K, M, 1, false, 16, p, &err), "partition M=50 builds");
        AMP_CHECK(p.M_packed == 64 && p.m_hi == 16 && p.m_lo == 48 && p.row_perm.size() == 64, "M=50 packs to 64 rows (16 + 48)");
        int n_sent = 0;
        bool tail_only = true;
        for (int64_t i = 0; i < p.M_packed; ++i) {
            if (p.row_perm[(size_t) i] < 0) { ++n_sent; if (i < p.M_packed - 14) tail_only = false; }
        }
        AMP_CHECK(n_sent == 14 && tail_only, "14 sentinels, all at the end of .lo");
        std::vector<int32_t> top((size_t) M);
        for (int64_t r = 0; r < M; ++r) top[(size_t) r] = (int32_t) r;
        std::stable_sort(top.begin(), top.end(), [&](int32_t a, int32_t b) { return scores[(size_t) a] > scores[(size_t) b]; });
        std::vector<int32_t> hi_rows(p.row_perm.begin(), p.row_perm.begin() + 16), top16(top.begin(), top.begin() + 16);
        std::sort(top16.begin(), top16.end());
        AMP_CHECK(hi_rows == top16, ".hi holds the 16 highest-scoring rows");
        AMP_CHECK(hilo_perm_sorted(p.row_perm.data(), 16) && hilo_perm_sorted(p.row_perm.data() + 16, 48), "each tier sorted ascending");
        bool sorted = false;
        AMP_CHECK(llama_hilo_validate_perm(p.row_perm.data(), 16, 64, 1, M, &sorted).empty() && sorted, "partition passes validate_perm (sorted)");
        std::vector<int32_t> inv((size_t) M, -7);
        AMP_CHECK(amp::amp_hilo_invert_perm(p.row_perm.data(), 64, M, inv.data()), "invert_perm succeeds");
        bool inv_ok = true;
        for (int64_t i = 0; i < 64; ++i) if (p.row_perm[(size_t) i] >= 0 && inv[(size_t) p.row_perm[(size_t) i]] != (int32_t) i) inv_ok = false;
        AMP_CHECK(inv_ok, "inverse map: inv[perm[i]] == i");

        std::vector<float> W((size_t) M * K), W_hi((size_t) 16 * K, -1.0f), W_lo((size_t) 48 * K, -1.0f);
        for (int64_t r = 0; r < M; ++r) for (int64_t c = 0; c < K; ++c) W[(size_t) (r * K + c)] = (float) r + 1e-3f * (float) c;
        amp::amp_hilo_pack_slice(p, 0, W.data(), W_hi.data(), W_lo.data());
        bool pack_ok = true;
        for (int64_t i = 0; i < 64; ++i) {
            const float * row = i < 16 ? W_hi.data() + (size_t) i * K : W_lo.data() + (size_t) (i - 16) * K;
            const int32_t src = p.row_perm[(size_t) i];
            for (int64_t c = 0; c < K; ++c) {
                if (row[c] != (src < 0 ? 0.0f : W[(size_t) (src * K + c)])) pack_ok = false;
            }
        }
        AMP_CHECK(pack_ok, "pack_slice gathers rows by perm and zeroes padding rows");
        AMP_CHECK(!amp::amp_hilo_build_partition(scores, K, M, 1, false, 20, p, &err), "m_hi not a multiple of 16 is rejected");
        AMP_CHECK(!amp::amp_hilo_build_partition(scores, K, M, 1, false, 64, p, &err), "m_hi leaving .lo empty is rejected");
    }
    {   // MoE [K, M, E]: shared map [M_packed] vs per-expert maps [M_packed, E]
        const int64_t K = 32, M = 40, E = 3;
        std::mt19937 rng(11u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> W((size_t) (E * M * K));
        for (float & v : W) v = nd(rng);
        amp::AmpHiloRankSource src = amp::AMP_HILO_RANK_MEASURED;
        const std::vector<double> s_sh = amp::amp_hilo_rank_rows_3d(W.data(), K, M, E, false, nullptr, 0, nullptr, nullptr, false, &src, 2);
        AMP_CHECK(s_sh.size() == (size_t) M && src == amp::AMP_HILO_RANK_ROW_NORM, "shared ranking: [M] row-norm scores");
        std::vector<float> W2 = W;
        for (int64_t i = M * K; i < 2 * M * K; ++i) W2[(size_t) i] *= 1000.0f;
        const std::vector<double> s_sh2 = amp::amp_hilo_rank_rows_3d(W2.data(), K, M, E, false, nullptr, 0, nullptr, nullptr, false, nullptr, 2);
        bool scale_inv = true;
        for (int64_t r = 0; r < M; ++r) if (std::fabs(s_sh[(size_t) r] - s_sh2[(size_t) r]) > 1e-9 * std::max(1.0, s_sh[(size_t) r])) scale_inv = false;
        AMP_CHECK(scale_inv, "shared ranking normalizes each expert (one loud expert does not dominate)");
        const std::vector<double> s_pe = amp::amp_hilo_rank_rows_3d(W.data(), K, M, E, true, nullptr, 0, nullptr, nullptr, false, nullptr, 2);
        AMP_CHECK(s_pe.size() == (size_t) (E * M), "per-expert ranking: [E*M] scores");
        amp::AmpHiloPartition ps, pp;
        AMP_CHECK(amp::amp_hilo_build_partition(s_sh, K, M, E, false, 16, ps, &err) && ps.row_perm.size() == 48 && !ps.per_expert,
                  "shared partition: perm [48]");
        AMP_CHECK(amp::amp_hilo_build_partition(s_pe, K, M, E, true, 16, pp, &err) && pp.row_perm.size() == 48 * 3 && pp.per_expert,
                  "per-expert partition: perm [48, 3]");
        AMP_CHECK(llama_hilo_validate_perm(pp.row_perm.data(), 16, 48, E, M).empty(), "per-expert maps all validate");
        bool differ = false;
        for (int64_t i = 0; i < 48; ++i) if (pp.row_perm[(size_t) i] != pp.row_perm[(size_t) (48 + i)]) differ = true;
        AMP_CHECK(differ, "per-expert maps follow each expert's own ranking");
        std::vector<float> W_hi((size_t) 16 * K), W_lo((size_t) 32 * K);
        amp::amp_hilo_pack_slice(pp, 2, W.data() + (size_t) (2 * M * K), W_hi.data(), W_lo.data());
        AMP_CHECK(std::memcmp(W_hi.data(), W.data() + (size_t) ((2 * M + pp.row_perm[96]) * K), (size_t) K * sizeof(float)) == 0,
                  "per-expert packing uses that expert's map");
    }
    {   // ranking priority: measured > w^T H w > row norm
        const int64_t K = 8, M = 4;
        std::vector<float> W((size_t) (M * K));
        for (int64_t i = 0; i < M * K; ++i) W[(size_t) i] = (float) ((i * 7) % 5) - 2.0f;
        std::vector<double> H((size_t) (K * K), 0.0), hd((size_t) K);
        for (int64_t i = 0; i < K; ++i) {
            hd[(size_t) i] = 1.0 + i;
            for (int64_t j = 0; j < K; ++j) H[(size_t) (i * K + j)] = (i == j ? 2.0 + i : 0.1 * (double) ((i + j) % 3));
        }
        const std::vector<double> rs = { 4.0, 1.0, 3.0, 2.0 };
        amp::AmpHiloRankSource src = amp::AMP_HILO_RANK_ROW_NORM;
        AMP_CHECK(amp::amp_hilo_rank_rows_2d(W.data(), K, M, rs.data(), H.data(), hd.data(), &src) == rs && src == amp::AMP_HILO_RANK_MEASURED,
                  "measured row sensitivity wins");
        const std::vector<double> sh = amp::amp_hilo_rank_rows_2d(W.data(), K, M, nullptr, H.data(), hd.data(), &src, 3);
        bool quad_ok = src == amp::AMP_HILO_RANK_HESSIAN;
        for (int64_t r = 0; r < M; ++r) {
            double q = 0.0;
            for (int64_t i = 0; i < K; ++i) for (int64_t j = 0; j < K; ++j) q += (double) W[(size_t) (r * K + i)] * H[(size_t) (i * K + j)] * W[(size_t) (r * K + j)];
            if (std::fabs(sh[(size_t) r] - q) > 1e-9 * std::max(1.0, q)) quad_ok = false;
        }
        AMP_CHECK(quad_ok, "Hessian ranking is w^T H w");
        const std::vector<double> sn = amp::amp_hilo_rank_rows_2d(W.data(), K, M, nullptr, nullptr, nullptr, &src);
        double n0 = 0.0;
        for (int64_t c = 0; c < K; ++c) n0 += (double) W[(size_t) c] * W[(size_t) c];
        AMP_CHECK(src == amp::AMP_HILO_RANK_ROW_NORM && std::fabs(sn[0] - n0) < 1e-9, "fallback ranking is the squared row norm");
    }
    printf("  [PASS] HiLo ranking, partition and packing\n");
}

static void test_hilo_validation_negative() {
    const int64_t K = 64, M = 50, Mp = 64, m_hi = 16;
    std::vector<int32_t> good((size_t) Mp);
    for (int64_t i = 0; i < Mp; ++i) good[(size_t) i] = i < M ? (int32_t) i : -1;
    AMP_CHECK(llama_hilo_validate_perm(good.data(), m_hi, Mp, 1, M).empty(), "identity map with 14 sentinels is valid");
    std::vector<int32_t> p = good;
    p[5] = p[4];
    AMP_CHECK(!llama_hilo_validate_perm(p.data(), m_hi, Mp, 1, M).empty(), "duplicate row is rejected");
    p = good; p[3] = (int32_t) M;
    AMP_CHECK(!llama_hilo_validate_perm(p.data(), m_hi, Mp, 1, M).empty(), "out-of-range row is rejected");
    p = good; p[20] = -1;
    AMP_CHECK(!llama_hilo_validate_perm(p.data(), m_hi, Mp, 1, M).empty(), "an extra sentinel (missing row) is rejected");
    p = good; p[60] = 49; p[49] = -1;
    AMP_CHECK(!llama_hilo_validate_perm(p.data(), m_hi, Mp, 1, M).empty(), "a sentinel outside the .lo tail is rejected");
    p = good; std::swap(p[0], p[63]);
    AMP_CHECK(!llama_hilo_validate_perm(p.data(), m_hi, Mp, 1, M).empty(), "a sentinel in .hi is rejected");
    p = good; std::swap(p[1], p[2]);
    bool sorted = true;
    AMP_CHECK(llama_hilo_validate_perm(p.data(), m_hi, Mp, 1, M, &sorted).empty() && !sorted, "an unsorted tier is valid but not flagged sorted");
    p = good; p[10] = -2;
    AMP_CHECK(!llama_hilo_validate_perm(p.data(), m_hi, Mp, 1, M).empty(), "negative entries other than -1 are rejected");

    const int64_t ne_hi[4] = { K, m_hi, 1, 1 }, ne_lo[4] = { K, Mp - m_hi, 1, 1 }, ne_p[4] = { Mp, 1, 1, 1 };
    AMP_CHECK(llama_hilo_validate_meta("w", false, GGML_TYPE_Q8_0, ne_hi, GGML_TYPE_Q4_0, ne_lo, GGML_TYPE_I32, ne_p, M).empty(), "valid metadata passes");
    AMP_CHECK(!llama_hilo_validate_meta("w", true, GGML_TYPE_Q8_0, ne_hi, GGML_TYPE_Q4_0, ne_lo, GGML_TYPE_I32, ne_p, M).empty(),
              "a monolithic tensor beside the siblings is rejected");
    const int64_t ne_hi20[4] = { K, 20, 1, 1 }, ne_lo44[4] = { K, 44, 1, 1 };
    AMP_CHECK(!llama_hilo_validate_meta("w", false, GGML_TYPE_Q8_0, ne_hi20, GGML_TYPE_Q4_0, ne_lo44, GGML_TYPE_I32, ne_p, M).empty(),
              "M_hi % 16 != 0 is rejected");
    AMP_CHECK(!llama_hilo_validate_meta("w", false, GGML_TYPE_Q8_0, ne_hi, GGML_TYPE_Q4_0, ne_lo, GGML_TYPE_I16, ne_p, M).empty(),
              "a non-I32 row_perm is rejected");
    AMP_CHECK(!llama_hilo_validate_meta("w", false, GGML_TYPE_Q8_0, ne_hi, GGML_TYPE_Q4_0, ne_lo, GGML_TYPE_I32, ne_p, 40).empty(),
              "M_logical more than 15 rows short of M_packed is rejected");
    const int64_t ne_lo_k[4] = { K * 2, Mp - m_hi, 1, 1 };
    AMP_CHECK(!llama_hilo_validate_meta("w", false, GGML_TYPE_Q8_0, ne_hi, GGML_TYPE_Q4_0, ne_lo_k, GGML_TYPE_I32, ne_p, M).empty(),
              "tiers with different K are rejected");

    // the same corruptions in a GGUF file
    const fs::path dir = fs::temp_directory_path() / ("test_amp_hilo_neg_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(dir, ec);
    auto write_case = [&](const std::string & nm, const std::vector<int32_t> & perm, int64_t mh, bool with_base, bool with_version, bool with_count) {
        ggml_init_params ip = { 8u << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "llama");
        if (with_version) gguf_set_val_u32(g, "amp.hilo.version", 1u);
        if (with_count) gguf_set_val_u32(g, "amp.hilo.count", 1u);
        gguf_set_val_u32(g, "amp.hilo.logical_rows.blk.0.ffn_up.weight", (uint32_t) M);
        auto add = [&](const std::string & tn, ggml_type t, int64_t n0, int64_t n1) {
            ggml_tensor * x = ggml_new_tensor_2d(ctx, t, n0, n1);
            ggml_set_name(x, tn.c_str());
            std::memset(x->data, 0, ggml_nbytes(x));
            gguf_add_tensor(g, x);
            return x;
        };
        if (with_base) add("blk.0.ffn_up.weight", GGML_TYPE_Q8_0, K, M);
        add("blk.0.ffn_up.weight.hi", GGML_TYPE_Q8_0, K, mh);
        add("blk.0.ffn_up.weight.lo", GGML_TYPE_Q4_0, K, Mp - mh);
        ggml_tensor * tp = add("blk.0.ffn_up.weight.row_perm", GGML_TYPE_I32, Mp, 1);
        std::memcpy(tp->data, perm.data(), perm.size() * sizeof(int32_t));
        const fs::path f = dir / (nm + ".gguf");
        gguf_write_to_file(g, f.string().c_str(), false);
        gguf_free(g);
        ggml_free(ctx);
        return f.string();
    };
    std::vector<amp::AmpHiloGgufTensor> hv;
    std::string why;
    AMP_CHECK(amp::amp_hilo_validate_gguf(write_case("good", good, 16, false, true, true), &hv, &why) && hv.size() == 1 &&
              hv[0].m_logical == M && hv[0].m_hi == 16 && hv[0].m_lo == 48 && hv[0].type_lo == GGML_TYPE_Q4_0, ("good file validates: " + why).c_str());
    p = good; p[5] = p[4];
    AMP_CHECK(!amp::amp_hilo_validate_gguf(write_case("dup", p, 16, false, true, true), nullptr, &why), "GGUF: duplicate row rejected");
    p = good; p[3] = 99;
    AMP_CHECK(!amp::amp_hilo_validate_gguf(write_case("oor", p, 16, false, true, true), nullptr, &why), "GGUF: out-of-range row rejected");
    p = good; p[63] = 49; p[49] = -1; p[62] = 48; p[48] = -1;
    AMP_CHECK(!amp::amp_hilo_validate_gguf(write_case("sent", p, 16, false, true, true), nullptr, &why), "GGUF: misplaced sentinels rejected");
    AMP_CHECK(!amp::amp_hilo_validate_gguf(write_case("mono", good, 16, true, true, true), nullptr, &why), "GGUF: duplicate monolithic tensor rejected");
    AMP_CHECK(!amp::amp_hilo_validate_gguf(write_case("align", good, 24, false, true, true), nullptr, &why), "GGUF: M_hi % 16 != 0 rejected");
    AMP_CHECK(!amp::amp_hilo_validate_gguf(write_case("nover", good, 16, false, false, true), nullptr, &why), "GGUF: missing amp.hilo.version rejected");
    AMP_CHECK(!amp::amp_hilo_validate_gguf(write_case("nocount", good, 16, false, true, false), nullptr, &why), "GGUF: missing amp.hilo.count rejected");
    if (g_failures == 0) fs::remove_all(dir, ec);
    printf("  [PASS] HiLo validation negatives\n");
}

static void test_hilo_cpu_op_parity() {
    const hilo_ait5v_beam_scope beam;
    struct Pair { ggml_type hi, lo; double tol_f32; };
    const Pair pairs[] = {
        { GGML_TYPE_AI65NL,       GGML_TYPE_AIT5V_U2_512, 0.10 },
        { GGML_TYPE_AIT5V_U2_512, GGML_TYPE_AIT4_U2_512,  0.15 },
        { GGML_TYPE_AIT3_U2_512,  GGML_TYPE_AIT2_U2_512,  0.45 },
        { GGML_TYPE_Q8_0,         GGML_TYPE_Q4_0,         0.15 },
    };
    const int64_t K = 512;
    std::mt19937 rng(77u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    ggml_init_params ip = { 512u << 20, nullptr, false };

    auto make_split = [&](ggml_context * ctx, ggml_type thi, ggml_type tlo, const std::vector<float> & W, int64_t M, int64_t E, int64_t m_hi,
                          bool per_expert, bool shuffle_hi, ggml_tensor ** hi, ggml_tensor ** lo, ggml_tensor ** perm) -> bool {
        std::vector<double> sc((size_t) (per_expert ? E * M : M));
        for (double & v : sc) v = std::fabs(nd(rng));
        amp::AmpHiloPartition part;
        std::string err;
        if (!amp::amp_hilo_build_partition(sc, K, M, E, per_expert, m_hi, part, &err)) return false;
        if (shuffle_hi) std::reverse(part.row_perm.begin(), part.row_perm.begin() + m_hi);
        *hi = ggml_new_tensor_3d(ctx, thi, K, part.m_hi, E);
        *lo = ggml_new_tensor_3d(ctx, tlo, K, part.m_lo, E);
        *perm = per_expert ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, part.M_packed, E) : ggml_new_tensor_1d(ctx, GGML_TYPE_I32, part.M_packed);
        std::memcpy((*perm)->data, part.row_perm.data(), part.row_perm.size() * sizeof(int32_t));
        std::vector<float> W_hi((size_t) (part.m_hi * K)), W_lo((size_t) (part.m_lo * K));
        for (int64_t e = 0; e < E; ++e) {
            amp::amp_hilo_pack_slice(part, e, W.data() + (size_t) (e * M * K), W_hi.data(), W_lo.data());
            std::vector<uint8_t> bh, bl;
            if (!hilo_test_encode(thi, W_hi.data(), part.m_hi, K, bh) || !hilo_test_encode(tlo, W_lo.data(), part.m_lo, K, bl)) return false;
            if (bh.size() * (size_t) E != ggml_nbytes(*hi) || bl.size() * (size_t) E != ggml_nbytes(*lo)) return false;
            std::memcpy((uint8_t *) (*hi)->data + (size_t) e * bh.size(), bh.data(), bh.size());
            std::memcpy((uint8_t *) (*lo)->data + (size_t) e * bl.size(), bl.data(), bl.size());
        }
        return true;
    };
    auto read_f32 = [](const ggml_tensor * t) {
        std::vector<float> v((size_t) ggml_nelements(t));
        std::memcpy(v.data(), t->data, v.size() * sizeof(float));
        return v;
    };

    // dense, decode and batched columns: scalar pairs on M=100 (12 sentinels) and a shuffled odd-vocab head M=260 (12 sentinels),
    // trellis pairs (slow CPU beam encode) on M=28 = 16 + 12 rows, one slab per tier and 4 sentinels
    for (const Pair & pr : pairs) {
        const bool trellis = ai4_v3_is_v3_type(pr.hi) || ai4_v3_is_v3_type(pr.lo);
        const std::vector<int64_t> Ms = trellis ? std::vector<int64_t>{ 28 } : std::vector<int64_t>{ 100, 260 };
        for (const int64_t M : Ms) {
            if (!llama_hilo_type_fits(pr.hi, K) || !llama_hilo_type_fits(pr.lo, K)) { AMP_CHECK(false, "HiLo test types fit K=512"); continue; }
            ggml_context * ctx = ggml_init(ip);
            std::vector<float> W((size_t) (M * K));
            for (float & v : W) v = 0.02f * nd(rng);
            ggml_tensor * hi = nullptr, * lo = nullptr, * perm = nullptr;
            const int64_t m_hi = M == 28 ? 16 : M == 100 ? 32 : 64;
            const bool built = make_split(ctx, pr.hi, pr.lo, W, M, 1, m_hi, false, M == 260, &hi, &lo, &perm);
            AMP_CHECK(built, (std::string("encode HiLo tiers ") + ggml_type_name(pr.hi) + "+" + ggml_type_name(pr.lo)).c_str());
            if (!built) { ggml_free(ctx); continue; }
            for (const int64_t N : { (int64_t) 1, (int64_t) 9 }) {
                ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
                float * xd = (float *) x->data;
                for (int64_t i = 0; i < K * N; ++i) xd[i] = nd(rng);
                ggml_tensor * y  = ggml_mul_mat_hilo(ctx, hi, lo, x, perm, (int32_t) M, M == 260 ? 0 : GGML_HILO_FLAG_SORTED);
                ggml_tensor * rh = ggml_mul_mat(ctx, hi, x);
                ggml_tensor * rl = ggml_mul_mat(ctx, lo, x);
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                ggml_build_forward_expand(gf, rh);
                ggml_build_forward_expand(gf, rl);
                ggml_graph_compute_with_ctx(ctx, gf, 4);
                AMP_CHECK(y->ne[0] == M && y->ne[1] == N, "HILO dst is [M_logical, N]");
                const std::vector<float> yv = read_f32(y), hv = read_f32(rh), lv = read_f32(rl);
                std::vector<float> ref((size_t) (M * N), 0.0f), f32((size_t) (M * N), 0.0f);
                const int32_t * pp = (const int32_t *) perm->data;
                for (int64_t n = 0; n < N; ++n) {
                    for (int64_t i = 0; i < perm->ne[0]; ++i) {
                        if (pp[i] < 0) continue;
                        ref[(size_t) (n * M + pp[i])] = i < m_hi ? hv[(size_t) (n * m_hi + i)] : lv[(size_t) (n * (perm->ne[0] - m_hi) + i - m_hi)];
                    }
                    for (int64_t r = 0; r < M; ++r) {
                        double a = 0.0;
                        for (int64_t c = 0; c < K; ++c) a += (double) W[(size_t) (r * K + c)] * xd[n * K + c];
                        f32[(size_t) (n * M + r)] = (float) a;
                    }
                }
                const double e_ref = hilo_rel_err(yv, ref), e_f32 = hilo_rel_err(yv, f32);
                char msg[256];
                std::snprintf(msg, sizeof(msg), "HILO %s+%s M=%lld N=%lld matches per-tier MUL_MAT scattered by perm (rel %.2e)",
                              ggml_type_name(pr.hi), ggml_type_name(pr.lo), (long long) M, (long long) N, e_ref);
                AMP_CHECK(e_ref < 2e-3, msg);
                std::snprintf(msg, sizeof(msg), "HILO %s+%s M=%lld N=%lld tracks the f32 product (rel %.3f < %.2f)",
                              ggml_type_name(pr.hi), ggml_type_name(pr.lo), (long long) M, (long long) N, e_f32, pr.tol_f32);
                AMP_CHECK(e_f32 < pr.tol_f32, msg);
            }
            ggml_free(ctx);
        }
    }

    // MoE: shared and per-expert maps, broadcast and per-slot activations, id=-1 slots exactly zero
    const Pair moe_pairs[] = { { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 0.15 }, { GGML_TYPE_AI65NL, GGML_TYPE_AIT5V_U2_512, 0.10 } };
    for (const Pair & pr : moe_pairs) {
        const bool trellis = ai4_v3_is_v3_type(pr.hi) || ai4_v3_is_v3_type(pr.lo);
        for (const bool per_expert : { false, true }) {
            const int64_t M = trellis ? 28 : 40, E = trellis ? 2 : 4, n_used = trellis ? 2 : 3, T = trellis ? 3 : 5, s_step = trellis ? 1 : 2;
            ggml_context * ctx = ggml_init(ip);
            std::vector<float> W((size_t) (E * M * K));
            for (float & v : W) v = 0.02f * nd(rng);
            ggml_tensor * hi = nullptr, * lo = nullptr, * perm = nullptr;
            const bool built = make_split(ctx, pr.hi, pr.lo, W, M, E, 16, per_expert, false, &hi, &lo, &perm);
            AMP_CHECK(built, "encode MoE HiLo tiers");
            if (!built) { ggml_free(ctx); continue; }
            for (const int64_t n_x : { (int64_t) 1, n_used }) {
                ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_x, T);
                float * xd = (float *) x->data;
                for (int64_t i = 0; i < K * n_x * T; ++i) xd[i] = nd(rng);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T);
                ggml_tensor * ids0 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T);
                int32_t * id = (int32_t *) ids->data, * id0 = (int32_t *) ids0->data;
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t s = 0; s < n_used; ++s) {
                        const int32_t v = (t == 1 && s == n_used - 1) || (t == T / 2 + 1 && s == 0) ? -1 : (int32_t) ((t + s_step * s) % E);
                        id[t * n_used + s] = v;
                        id0[t * n_used + s] = v < 0 ? 0 : v;
                    }
                }
                ggml_tensor * y  = ggml_mul_mat_hilo_id(ctx, hi, lo, x, ids, perm, (int32_t) M, GGML_HILO_FLAG_SORTED);
                ggml_tensor * rh = ggml_mul_mat_id(ctx, hi, x, ids0);
                ggml_tensor * rl = ggml_mul_mat_id(ctx, lo, x, ids0);
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                ggml_build_forward_expand(gf, rh);
                ggml_build_forward_expand(gf, rl);
                ggml_graph_compute_with_ctx(ctx, gf, 4);
                AMP_CHECK(y->ne[0] == M && y->ne[1] == n_used && y->ne[2] == T, "HILO_ID dst is [M_logical, n_used, T]");
                const std::vector<float> yv = read_f32(y), hv = read_f32(rh), lv = read_f32(rl);
                const int64_t Mp = perm->ne[0], m_hi = hi->ne[1], m_lo = lo->ne[1];
                std::vector<float> ref(yv.size(), 0.0f);
                bool zeros_exact = true;
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t s = 0; s < n_used; ++s) {
                        const int32_t e = id[t * n_used + s];
                        const size_t yo = (size_t) ((t * n_used + s) * M);
                        if (e < 0) {
                            for (int64_t r = 0; r < M; ++r) if (yv[yo + r] != 0.0f || std::signbit(yv[yo + r])) zeros_exact = false;
                            continue;
                        }
                        const int32_t * pp = (const int32_t *) perm->data + (per_expert ? e * Mp : 0);
                        for (int64_t i = 0; i < Mp; ++i) {
                            if (pp[i] < 0) continue;
                            ref[yo + pp[i]] = i < m_hi ? hv[(size_t) ((t * n_used + s) * m_hi + i)] : lv[(size_t) ((t * n_used + s) * m_lo + i - m_hi)];
                        }
                    }
                }
                char msg[256];
                std::snprintf(msg, sizeof(msg), "HILO_ID %s+%s %s map, x cols=%lld: id=-1 slots are exactly +0",
                              ggml_type_name(pr.hi), ggml_type_name(pr.lo), per_expert ? "per-expert" : "shared", (long long) n_x);
                AMP_CHECK(zeros_exact, msg);
                const double e_ref = hilo_rel_err(yv, ref);
                std::snprintf(msg, sizeof(msg), "HILO_ID %s+%s %s map, x cols=%lld matches per-tier MUL_MAT_ID (rel %.2e)",
                              ggml_type_name(pr.hi), ggml_type_name(pr.lo), per_expert ? "per-expert" : "shared", (long long) n_x, e_ref);
                AMP_CHECK(e_ref < 2e-3, msg);
            }
            ggml_free(ctx);
        }
    }
    printf("  [PASS] HiLo CPU op parity\n");
}

static void test_hilo_cli_end_to_end(const std::string & self_exe, bool cpu_only) {
    const hilo_ait5v_beam_scope beam;
    const fs::path bin_dir = fs::path(self_exe).parent_path();
    fs::path q_exe = bin_dir / "llama-amp-quantize";
#if defined(_WIN32)
    q_exe = bin_dir / "llama-amp-quantize.exe";
#endif
    if (!fs::exists(q_exe)) { printf("  [PASS] HiLo CLI end to end (CLI binary skipped)\n"); return; }
    const fs::path dir = fs::temp_directory_path() / ("test_amp_hilo_cli_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(dir, ec);

    // tiny qwen3moe: dense 2D attention, routed [K, M, E] experts and an odd-vocab head (260 rows)
    const int64_t D = 512, FF = 512, E = 4, M_q = 512, M_kv = 128;
    const fs::path src = dir / "src.gguf";
    {
        ggml_init_params ip = { 64u << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        std::mt19937 rng(5u);
        std::normal_distribution<float> nd(0.0f, 0.02f);
        auto mk = [&](const char * name, int64_t n0, int64_t n1, int64_t n2) {
            ggml_tensor * t = n1 == 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0)
                            : n2 == 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1) : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
            ggml_set_name(t, name);
            float * p = (float *) t->data;
            for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = n1 == 1 ? 1.0f : nd(rng);
            return t;
        };
        gguf_context * gf = gguf_init_empty();
        gguf_set_val_str(gf, "general.architecture", "qwen3moe");
        gguf_set_val_u32(gf, "general.file_type", LLAMA_FTYPE_ALL_F32);
        gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
        gguf_set_val_u32(gf, "qwen3moe.context_length", 512u);
        gguf_set_val_u32(gf, "qwen3moe.embedding_length", (uint32_t) D);
        gguf_set_val_u32(gf, "qwen3moe.feed_forward_length", (uint32_t) FF);
        gguf_set_val_u32(gf, "qwen3moe.expert_feed_forward_length", (uint32_t) FF);
        gguf_set_val_u32(gf, "qwen3moe.block_count", 1u);
        gguf_set_val_u32(gf, "qwen3moe.attention.head_count", 8u);
        gguf_set_val_u32(gf, "qwen3moe.attention.head_count_kv", 2u);
        gguf_set_val_u32(gf, "qwen3moe.attention.key_length", 64u);
        gguf_set_val_u32(gf, "qwen3moe.attention.value_length", 64u);
        gguf_set_val_u32(gf, "qwen3moe.rope.dimension_count", 64u);
        gguf_set_val_f32(gf, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_u32(gf, "qwen3moe.expert_count", (uint32_t) E);
        gguf_set_val_u32(gf, "qwen3moe.expert_used_count", 2u);
        std::vector<std::string> toks = { "<unk>", "<s>", "</s>", "<|endoftext|>" };
        std::vector<int32_t> ttypes = { 2, 3, 3, 3 };
        for (int b = 0; b < 256; ++b) {
            char bn[16];
            std::snprintf(bn, sizeof(bn), "<0x%02X>", b);
            toks.emplace_back(bn);
            ttypes.push_back(6);
        }
        std::vector<const char *> tc;
        for (const auto & s : toks) tc.push_back(s.c_str());
        std::vector<float> tscores(toks.size(), 0.0f);
        gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tc.data(), tc.size());
        gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), ttypes.size());
        gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tscores.data(), tscores.size());
        gguf_set_val_u32(gf, "tokenizer.ggml.unknown_token_id", 0u);
        gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1u);
        gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2u);
        const int64_t V = (int64_t) toks.size();
        gguf_add_tensor(gf, mk("token_embd.weight", D, V, 1));
        gguf_add_tensor(gf, mk("output_norm.weight", D, 1, 1));
        gguf_add_tensor(gf, mk("output.weight", D, V, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_norm.weight", D, 1, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_q.weight", D, M_q, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_k.weight", D, M_kv, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_v.weight", D, M_kv, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_output.weight", M_q, D, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_q_norm.weight", 64, 1, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_k_norm.weight", 64, 1, 1));
        gguf_add_tensor(gf, mk("blk.0.ffn_norm.weight", D, 1, 1));
        gguf_add_tensor(gf, mk("blk.0.ffn_gate_inp.weight", D, E, 1));
        gguf_add_tensor(gf, mk("blk.0.ffn_gate_exps.weight", D, FF, E));
        gguf_add_tensor(gf, mk("blk.0.ffn_up_exps.weight", D, FF, E));
        gguf_add_tensor(gf, mk("blk.0.ffn_down_exps.weight", FF, D, E));
        gguf_write_to_file(gf, src.string().c_str(), false);
        gguf_free(gf);
        ggml_free(ctx);
    }

    auto logits_of = [&](const fs::path & mp, std::vector<float> & out) -> bool {
        llama_model_params lp = llama_model_default_params();
        lp.n_gpu_layers = 0;
        llama_model * m = llama_model_load_from_file(mp.string().c_str(), lp);
        if (!m) return false;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 64;
        cp.n_batch = 64;
        cp.n_threads = 4;
        cp.n_threads_batch = 4;
        llama_context * c = llama_init_from_model(m, cp);
        bool ok = c != nullptr;
        if (ok) {
            std::vector<llama_token> toks = { 1, 40, 77, 130, 9, 200, 259 };
            ok = llama_decode(c, llama_batch_get_one(toks.data(), (int32_t) toks.size())) == 0;
            if (ok) {
                const float * lg = llama_get_logits_ith(c, -1);
                out.assign(lg, lg + llama_vocab_n_tokens(llama_model_get_vocab(m)));
            }
            llama_free(c);
        }
        llama_model_free(m);
        return ok;
    };
    std::vector<float> ref;
    AMP_CHECK(logits_of(src, ref) && ref.size() == 260, "f32 source model runs");

    auto run_q = [&](const std::string & tag, const std::string & plan, const std::string & extra, std::string & log) -> int {
        const fs::path plan_p = dir / (tag + ".plan.txt");
        { std::ofstream f(plan_p); f << plan; }
        const fs::path out_p = dir / (tag + ".gguf"), log_p = dir / (tag + ".log");
        const std::string cmd = "\"" + q_exe.string() + "\" -m \"" + src.string() + "\" -o \"" + out_p.string() + "\" --work-dir \"" +
            (dir / ("work_" + tag)).string() + "\" --plan-file \"" + plan_p.string() + "\" --force-plan --no-cal --allow-unweighted --quality fast --draft-encode" +
            " --smoke-tokens 0 " + extra + (cpu_only ? " --cpu-only" : "") + " -t 4 > \"" + log_p.string() + "\" 2>&1";
        const int rc = run_cmd(cmd.c_str());
        std::ifstream lf(log_p);
        log.assign((std::istreambuf_iterator<char>(lf)), std::istreambuf_iterator<char>());
        return rc;
    };
    const std::string plan_real =
        "blk.0.attn_q.weight hilo:q8_0:25%:q4_0\n"
        "blk.0.ffn_up_exps.weight hilo:q8_0:16:q4_0\n"
        "blk.0.ffn_down_exps.weight hilo:ai65nl:256:q4_0\n"
        "blk.0.attn_k.weight hilo:ai65nl:112:ait5v_u2_512\n"
        "blk.0.ffn_gate_exps.weight q8_0\n";
    const std::string head_spec = " --hilo-spec output.weight=hilo:q8_0:64:q4_0";

    struct Run { const char * tag; const char * extra; bool per_expert; };
    const Run runs[] = { { "shared", "", false }, { "perexp", " --hilo-per-expert-perm", true } };
    for (const Run & r : runs) {
        std::string log;
        const int rc = run_q(r.tag, plan_real, head_spec + r.extra, log);
        const fs::path out_p = dir / (std::string(r.tag) + ".gguf");
        AMP_CHECK(rc == 0 && fs::exists(out_p), (std::string("HiLo real encode succeeds (") + r.tag + "): " + log.substr(log.size() > 2000 ? log.size() - 2000 : 0)).c_str());
        if (rc != 0) continue;
        AMP_CHECK(log.find("HiLo: 5 row splits validated") != std::string::npos, "the CLI validates its HiLo output");
        std::vector<amp::AmpHiloGgufTensor> hv;
        std::string why;
        AMP_CHECK(amp::amp_hilo_validate_gguf(out_p.string(), &hv, &why) && hv.size() == 5, ("output validates with 5 splits: " + why).c_str());
        for (const auto & h : hv) {
            if (h.base == "output.weight") {
                AMP_CHECK(h.m_logical == 260 && h.m_hi == 64 && h.m_lo == 208 && !h.per_expert, "odd-vocab head: 260 logical rows, 64 + 208 packed");
            } else if (h.base == "blk.0.attn_q.weight") {
                AMP_CHECK(h.m_hi == 128 && h.m_lo == 384 && h.type_hi == GGML_TYPE_Q8_0 && h.type_lo == GGML_TYPE_Q4_0, "dense 25% split: 128 + 384");
            } else if (h.base == "blk.0.attn_k.weight") {
                AMP_CHECK(h.m_hi == 112 && h.m_lo == 16 && h.type_hi == GGML_TYPE_AI65NL && h.type_lo == GGML_TYPE_AIT5V_U2_512 && h.E == 1,
                          "dense trellis split: AI65NL 112 + AIT5V_U2_512 16");
            } else if (h.base == "blk.0.ffn_down_exps.weight") {
                AMP_CHECK(h.E == E && h.per_expert == r.per_expert && h.m_hi == 256 && h.type_hi == GGML_TYPE_AI65NL && h.type_lo == GGML_TYPE_Q4_0,
                          "routed AI65NL + Q4_0 experts keep E, 256 hi rows and the requested map kind");
            } else if (h.base == "blk.0.ffn_up_exps.weight") {
                AMP_CHECK(h.E == E && h.per_expert == r.per_expert, "routed experts keep E and the requested map kind");
            } else {
                AMP_CHECK(false, ("unexpected HiLo split " + h.base).c_str());
            }
        }
        {
            ggml_context * mc = nullptr;
            gguf_init_params gp = { true, &mc };
            gguf_context * g = gguf_init_from_file(out_p.string().c_str(), gp);
            AMP_CHECK(g && gguf_find_tensor(g, "output.weight") < 0 && gguf_find_tensor(g, "blk.0.ffn_up_exps.weight") < 0 &&
                      gguf_find_key(g, "amp.hilo.logical_rows.output.weight") >= 0 &&
                      gguf_find_key(g, "amp.hilo.logical_rows.blk.0.attn_q.weight") < 0, "no monolithic copy; logical_rows only where M is padded");
            if (g) gguf_free(g);
            if (mc) ggml_free(mc);
        }
        std::vector<float> lg;
        const bool ran = logits_of(out_p, lg);
        AMP_CHECK(ran && lg.size() == ref.size(), (std::string("HiLo GGUF loads and decodes (") + r.tag + ")").c_str());
        if (ran) {
            bool finite = true;
            for (float v : lg) if (!std::isfinite(v)) finite = false;
            const double e = hilo_rel_err(lg, ref);
            char msg[160];
            std::snprintf(msg, sizeof(msg), "HiLo logits track the f32 model (%s: rel %.3f)", r.tag, e);
            AMP_CHECK(finite && e < 0.25, msg);
        }
    }

    {   // a corrupted map is refused at load
        const fs::path good = dir / "shared.gguf", bad = dir / "corrupt.gguf";
        if (fs::exists(good)) {
            fs::copy_file(good, bad, fs::copy_options::overwrite_existing, ec);
            gguf_init_params gp = { true, nullptr };
            gguf_context * g = gguf_init_from_file(bad.string().c_str(), gp);
            const int64_t tid = g ? gguf_find_tensor(g, "blk.0.attn_q.weight.row_perm") : -1;
            if (tid >= 0) {
                const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, tid);
                std::fstream f(bad, std::ios::in | std::ios::out | std::ios::binary);
                int32_t v0 = 0;
                f.seekg((std::streamoff) off);
                f.read(reinterpret_cast<char *>(&v0), sizeof(v0));
                f.seekp((std::streamoff) (off + sizeof(int32_t)));
                f.write(reinterpret_cast<const char *>(&v0), sizeof(v0));
            }
            if (g) gguf_free(g);
            AMP_CHECK(tid >= 0, "row_perm present in the output");
            std::string why;
            AMP_CHECK(!amp::amp_hilo_validate_gguf(bad.string(), nullptr, &why), "validator flags the duplicated row");
            llama_model_params lp = llama_model_default_params();
            lp.n_gpu_layers = 0;
            llama_model * m = llama_model_load_from_file(bad.string().c_str(), lp);
            AMP_CHECK(m == nullptr, "loader refuses a corrupted row_perm");
            if (m) llama_model_free(m);
        }
    }

    {   // scalar sketch: the trellis plan keeps the split, both tiers map to their twins
        std::string log;
        const int rc = run_q("sketch", "blk.0.attn_q.weight hilo:ait5v_u2_512:128:ait4_u2_512\nblk.0.ffn_down_exps.weight hilo:ait4_u2_512:64:ait2_u2_512\n",
                             "--scalar-sketch", log);
        const fs::path out_p = dir / "sketch.gguf";
        std::ifstream tf(out_p.string() + ".trellis-plan.txt");
        const std::string tplan((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
        AMP_CHECK(rc == 0 && fs::exists(out_p), ("HiLo scalar sketch succeeds: " + log.substr(log.size() > 2000 ? log.size() - 2000 : 0)).c_str());
        AMP_CHECK(tplan.find("blk.0.attn_q.weight hilo:ait5v_u2_512:128:ait4_u2_512") != std::string::npos &&
                  tplan.find("blk.0.ffn_down_exps.weight hilo:ait4_u2_512:64:ait2_u2_512") != std::string::npos, "phase-2 plan keeps the HiLo specs");
        if (rc == 0) {
            std::vector<amp::AmpHiloGgufTensor> hv;
            std::string why;
            const bool ok = amp::amp_hilo_validate_gguf(out_p.string(), &hv, &why);
            bool twins = ok;
            for (const auto & h : hv) {
                if (ai4_v3_is_v3_type(h.type_hi) || ai4_v3_is_v3_type(h.type_lo)) twins = false;
                if (h.base == "blk.0.attn_q.weight" && h.m_hi != 128) twins = false;
            }
            ggml_context * mc = nullptr;
            gguf_init_params gp = { true, &mc };
            gguf_context * g = gguf_init_from_file(out_p.string().c_str(), gp);
            for (const char * b : { "blk.0.attn_q.weight", "blk.0.ffn_down_exps.weight" }) {
                const ggml_tensor * mono = mc ? ggml_get_tensor(mc, b) : nullptr;
                const bool split = std::any_of(hv.begin(), hv.end(), [&](const amp::AmpHiloGgufTensor & h) { return h.base == b; });
                if (split == (mono != nullptr) || (mono && ai4_v3_is_v3_type(mono->type))) twins = false;
            }
            if (g) gguf_free(g);
            if (mc) ggml_free(mc);
            AMP_CHECK(twins, ("sketch stores k-quant twins (split kept, or one tensor when the twins agree): " + why).c_str());
            std::vector<float> lg;
            AMP_CHECK(logits_of(out_p, lg) && hilo_rel_err(lg, ref) < 0.5, "HiLo sketch GGUF loads and decodes");
        }
    }

    {   // the CLI refuses an embedding split
        std::string log;
        const int rc = run_q("embd", "blk.0.attn_q.weight q8_0\n", "--hilo-spec token_embd.weight=hilo:q8_0:64:q4_0", log);
        AMP_CHECK(rc != 0, "--hilo-spec on the embedding table is refused");
    }
    if (g_failures == 0) fs::remove_all(dir, ec);
    printf("  [PASS] HiLo CLI end to end (dense, MoE shared and per-expert maps, odd-vocab head, sketch)\n");
}

static void test_nextgen_v5_alloc_and_guards() {
#define CHECK_TRUE(cond) AMP_CHECK((cond), #cond)
    printf("[test] nextgen_v5: AIT5V_U2_512 CPU roundtrip + scale patch + Global Allocator + Spike Cap + Full-Vocab Guard...\n");

    // 1. AIT5V_U2_512 CPU encode -> dequant -> in-place FP16 row-scale patch verification
    {
        const int64_t M = 16, K = 512;
        std::mt19937 rng(20261225u);
        // Portable N(0,1) from raw mt19937 output (std::normal_distribution differs between libstdc++ and MSVC).
        auto nd = [](std::mt19937 & g) -> float {
            const double u1 = ((double) g() + 0.5) / 4294967296.0;
            const double u2 = ((double) g() + 0.5) / 4294967296.0;
            return (float) (std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
        };
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, M, K);
        CHECK_TRUE(nb == AIT5V_BLOCK_BYTES);
        std::vector<uint8_t> enc(nb, 0u);
        ai4_v3_encode_opts eopts;
        eopts.use_ldlq = false;
        eopts.refine_passes = 1;
        CHECK_TRUE(ait5v_cpu_encode_tensor_ex(W.data(), M, K, nullptr, nullptr, eopts, enc.data(), nb, 256, 1));
        std::vector<float> deq((size_t) M * (size_t) K, 0.0f);
        CHECK_TRUE(ggml_ai4_dequantize_slab(GGML_TYPE_AIT5V_U2_512, enc.data(), K, 0, deq.data()));
        double mse = 0.0, pow_w = 0.0;
        for (size_t i = 0; i < W.size(); ++i) {
            const double d = (double) W[i] - (double) deq[i];
            mse   += d * d;
            pow_w += (double) W[i] * (double) W[i];
        }
        const double rel_mse = mse / pow_w;
        CHECK_TRUE(rel_mse < 0.00130); // well below 5-bit floor bar

        // In-place row-scale patch test (exact +0 B tied-row scaling)
        std::vector<float> mul((size_t) M, 1.0f);
        for (int64_t r = 0; r < M; ++r) mul[(size_t) r] = 0.85f + 0.02f * (float) r;
        CHECK_TRUE(amp::amp_scale_v3_tensor_rows_inplace(GGML_TYPE_AIT5V_U2_512, M, K, enc.data(), nb, mul.data(), 1));
        std::vector<float> deq2((size_t) M * (size_t) K, 0.0f);
        CHECK_TRUE(ggml_ai4_dequantize_slab(GGML_TYPE_AIT5V_U2_512, enc.data(), K, 0, deq2.data()));
        double max_rel_err = 0.0;
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < K; ++c) {
                const double expect = (double) deq[(size_t) r * (size_t) K + (size_t) c] * (double) mul[(size_t) r];
                const double got    = (double) deq2[(size_t) r * (size_t) K + (size_t) c];
                const double rel    = std::fabs(got - expect) / std::max(1.0, std::fabs(expect));
                if (rel > max_rel_err) max_rel_err = rel;
            }
        }
        CHECK_TRUE(max_rel_err < 3e-3); // FP16 header quantization tolerance
        CHECK_TRUE(ai4_v3_parse_type("ait5v_u2_512") == GGML_TYPE_AIT5V_U2_512);
        CHECK_TRUE(amp::amp_scalar_sketch_twin(GGML_TYPE_AIT5V_U2_512, 512) == GGML_TYPE_Q5_K);

        // 1b. Verify ggml_validate_row_data + ai4_v3_verify_dequant_cpu + full-H inter-512 LDLQ reduction (K=1024, 2 blocks)
        {
            const int64_t LM = 16, LK = 1024;
            std::vector<float> WL((size_t) LM * (size_t) LK);
            for (float & v : WL) v = nd(rng);
            // Strongly correlated cross-block Hessian H = B^T B + 0.02 I (strong coupling between block 0 and block 1)
            const int64_t R = 64;
            std::vector<double> B((size_t) R * (size_t) LK);
            for (double & v : B) v = (double) nd(rng);
            std::vector<double> H((size_t) LK * (size_t) LK, 0.0);
            for (int64_t k = 0; k < R; ++k) {
                const double * bk = B.data() + (size_t) k * (size_t) LK;
                for (int64_t i = 0; i < LK; ++i) {
                    for (int64_t j = 0; j < LK; ++j) {
                        H[(size_t) i * (size_t) LK + (size_t) j] += bk[i] * bk[j];
                    }
                }
            }
            for (int64_t i = 0; i < LK; ++i) H[(size_t) i * (size_t) LK + (size_t) i] += 0.05;

            ai4_v3_hess_plan hplan;
            CHECK_TRUE(ai4_v3_build_hess_plan_fp64(H.data(), LK, 256, GGML_TYPE_AIT5V_U2_512, 0.05, nullptr, hplan));

            const size_t nb_l = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, LM, LK);
            std::vector<uint8_t> enc_unwt(nb_l, 0u), enc_ldlq(nb_l, 0u);
            ai4_v3_encode_opts o_u, o_h;
            o_u.use_ldlq = false; o_u.refine_passes = 1;
            o_h.use_ldlq = true;  o_h.refine_passes = 1;
            CHECK_TRUE(ait5v_cpu_encode_tensor_ex(WL.data(), LM, LK, nullptr, nullptr, o_u, enc_unwt.data(), nb_l, 128, 1));
            CHECK_TRUE(ait5v_cpu_encode_tensor_ex(WL.data(), LM, LK, &hplan,  nullptr, o_h, enc_ldlq.data(), nb_l, 128, 1));

            const auto vs = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIT5V_U2_512, WL.data(), enc_ldlq.data(), nb_l, LM, LK, 0.98, true);
            CHECK_TRUE(vs.ok && vs.nan_count == 0);

            std::vector<float> dq_u((size_t) LM * (size_t) LK), dq_h((size_t) LM * (size_t) LK);
            CHECK_TRUE(ggml_ai4_dequantize_slab(GGML_TYPE_AIT5V_U2_512, enc_unwt.data(), LK, 0, dq_u.data()));
            CHECK_TRUE(ggml_ai4_dequantize_slab(GGML_TYPE_AIT5V_U2_512, enc_ldlq.data(), LK, 0, dq_h.data()));

            auto quad_err = [&](const std::vector<float> & dq) {
                double tot = 0.0;
                for (int64_t r = 0; r < LM; ++r) {
                    std::vector<double> e((size_t) LK);
                    for (int64_t c = 0; c < LK; ++c) e[(size_t) c] = (double) WL[(size_t) r * (size_t) LK + (size_t) c] - (double) dq[(size_t) r * (size_t) LK + (size_t) c];
                    for (int64_t i = 0; i < LK; ++i) {
                        double he = 0.0;
                        const double * hi = H.data() + (size_t) i * (size_t) LK;
                        for (int64_t j = 0; j < LK; ++j) he += hi[j] * e[(size_t) j];
                        tot += e[(size_t) i] * he;
                    }
                }
                return tot;
            };
            const double qe_u = quad_err(dq_u);
            const double qe_h = quad_err(dq_h);
            printf("  [nextgen_v5] AIT5V full-H LDLQ quad_err: unwt=%.6g -> fullH=%.6g (%.1f%% reduction)\n",
                   qe_u, qe_h, 100.0 * (1.0 - qe_h / std::max(1e-30, qe_u)));
            CHECK_TRUE(qe_h < qe_u * 0.70);

            // Same correlated Hessian through the AIT4V_U2_512 encoder (shared full-H inter-512 LDLQ path)
            ai4_v3_hess_plan hplan4;
            CHECK_TRUE(ai4_v3_build_hess_plan_fp64(H.data(), LK, 256, GGML_TYPE_AIT4V_U2_512, 0.05, nullptr, hplan4));
            const size_t nb_l4 = ai4_v3_tensor_nbytes(GGML_TYPE_AIT4V_U2_512, LM, LK);
            CHECK_TRUE(nb_l4 == 2u * AIT4V_BLOCK_BYTES);
            std::vector<uint8_t> enc4_unwt(nb_l4, 0u), enc4_ldlq(nb_l4, 0u);
            CHECK_TRUE(ait4v_cpu_encode_tensor_ex(WL.data(), LM, LK, nullptr, nullptr, o_u, enc4_unwt.data(), nb_l4, 128, 1));
            CHECK_TRUE(ait4v_cpu_encode_tensor_ex(WL.data(), LM, LK, &hplan4, nullptr, o_h, enc4_ldlq.data(), nb_l4, 128, 1));
            const auto vs4 = ai4_v3_verify_dequant_cpu(GGML_TYPE_AIT4V_U2_512, WL.data(), enc4_ldlq.data(), nb_l4, LM, LK, 0.96, true);
            CHECK_TRUE(vs4.ok && vs4.nan_count == 0);
            std::vector<float> dq4_u((size_t) LM * (size_t) LK), dq4_h((size_t) LM * (size_t) LK);
            CHECK_TRUE(ggml_ai4_dequantize_slab(GGML_TYPE_AIT4V_U2_512, enc4_unwt.data(), LK, 0, dq4_u.data()));
            CHECK_TRUE(ggml_ai4_dequantize_slab(GGML_TYPE_AIT4V_U2_512, enc4_ldlq.data(), LK, 0, dq4_h.data()));
            const double qe4_u = quad_err(dq4_u);
            const double qe4_h = quad_err(dq4_h);
            printf("  [nextgen_v5] AIT4V full-H LDLQ quad_err: unwt=%.6g -> fullH=%.6g (%.1f%% reduction)\n",
                   qe4_u, qe4_h, 100.0 * (1.0 - qe4_h / std::max(1e-30, qe4_u)));
            CHECK_TRUE(qe4_h < qe4_u * 0.70);
        }
    }

    // 1c. AIT4V_U2_512 CPU encode -> validate -> dequant -> tied-row FP16 scale patch
    {
        const int64_t M = 16, K = 512;
        std::mt19937 rng(20261226u);
        auto nd = [](std::mt19937 & g) -> float {
            const double u1 = ((double) g() + 0.5) / 4294967296.0;
            const double u2 = ((double) g() + 0.5) / 4294967296.0;
            return (float) (std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
        };
        std::vector<float> W((size_t) M * (size_t) K);
        for (float & v : W) v = nd(rng);
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT4V_U2_512, M, K);
        CHECK_TRUE(nb == AIT4V_BLOCK_BYTES);
        CHECK_TRUE(ggml_ai4_slab_nbytes(GGML_TYPE_AIT4V_U2_512, K) == AIT4V_BLOCK_BYTES);
        CHECK_TRUE(ggml_type_size(GGML_TYPE_AIT4V_U2_512) == AIT4V_ROW_BLOCK_BYTES && ggml_blck_size(GGML_TYPE_AIT4V_U2_512) == AIT4V_BLOCK_K);
        std::vector<uint8_t> enc(nb, 0u);
        ai4_v3_encode_opts eopts;
        eopts.use_ldlq = false;
        eopts.refine_passes = 1;
        CHECK_TRUE(ait4v_cpu_encode_tensor_ex(W.data(), M, K, nullptr, nullptr, eopts, enc.data(), nb, 64, 1));
        CHECK_TRUE(ggml_validate_row_data(GGML_TYPE_AIT4V_U2_512, enc.data(), nb));
        std::vector<float> deq((size_t) M * (size_t) K, 0.0f);
        CHECK_TRUE(ggml_ai4_dequantize_slab(GGML_TYPE_AIT4V_U2_512, enc.data(), K, 0, deq.data()));
        double mse = 0.0, pow_w = 0.0;
        for (size_t i = 0; i < W.size(); ++i) {
            const double d = (double) W[i] - (double) deq[i];
            mse   += d * d;
            pow_w += (double) W[i] * (double) W[i];
        }
        const double rel_mse = mse / pow_w;
        printf("  [nextgen_v5] AIT4V CPU 16x512 N(0,1) rel_mse=%.6f\n", rel_mse);
        CHECK_TRUE(rel_mse < 0.00500); // 4-bit rung, Gaussian screen ~0.0043

        // A NaN FP16 row scale must fail validation
        std::vector<uint8_t> bad = enc;
        reinterpret_cast<uint16_t *>(bad.data())[3] = 0x7E00u;
        CHECK_TRUE(!ggml_validate_row_data(GGML_TYPE_AIT4V_U2_512, bad.data(), nb));

        std::vector<float> mul((size_t) M, 1.0f);
        for (int64_t r = 0; r < M; ++r) mul[(size_t) r] = 0.85f + 0.02f * (float) r;
        CHECK_TRUE(amp::amp_scale_v3_tensor_rows_inplace(GGML_TYPE_AIT4V_U2_512, M, K, enc.data(), nb, mul.data(), 1));
        std::vector<float> deq2((size_t) M * (size_t) K, 0.0f);
        CHECK_TRUE(ggml_ai4_dequantize_slab(GGML_TYPE_AIT4V_U2_512, enc.data(), K, 0, deq2.data()));
        double max_rel_err = 0.0;
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t c = 0; c < K; ++c) {
                const double expect = (double) deq[(size_t) r * (size_t) K + (size_t) c] * (double) mul[(size_t) r];
                const double got    = (double) deq2[(size_t) r * (size_t) K + (size_t) c];
                const double rel    = std::fabs(got - expect) / std::max(1.0, std::fabs(expect));
                if (rel > max_rel_err) max_rel_err = rel;
            }
        }
        CHECK_TRUE(max_rel_err < 3e-3);
        CHECK_TRUE(ai4_v3_parse_type("ait4v_u2_512") == GGML_TYPE_AIT4V_U2_512);
        CHECK_TRUE(ai4_v3_parse_type("ait4v") == GGML_TYPE_AIT4V_U2_512);
        CHECK_TRUE(ai4_v3_is_v3_type(GGML_TYPE_AIT4V_U2_512) && ai4_v3_is_slab16_decode_type(GGML_TYPE_AIT4V_U2_512));
        CHECK_TRUE(amp::amp_scalar_sketch_twin(GGML_TYPE_AIT4V_U2_512, 512) == GGML_TYPE_Q4_K);
        CHECK_TRUE(std::fabs(amp::amp_format_eff_bpw(GGML_TYPE_AIT4V_U2_512) - 4.03125) < 1e-9);
    }

    // 2. Deliverable 2: Multi-domain 2.5x outlier capping + 52-layer Glimmer depth rebalancing + Global Lagrangian
    {
        std::vector<amp::AmpGlobalUnit> units;
        // 52 synthetic MoE layers (4 experts each, exponentially decaying raw Fisher at late layers blk.40..51)
        for (int l = 0; l < 52; ++l) {
            const double raw_decay = std::exp(-3.0 * (double) l / 51.0); // 20x drop at blk.51 without depth rebalancing!
            for (int e = 0; e < 4; ++e) {
                amp::AmpGlobalUnit u;
                u.name          = "blk." + std::to_string(l) + ".ffn_down_exps.weight";
                u.layer_idx     = l;
                u.expert_idx    = e;
                u.is_routed_moe = true;
                u.K             = 2048;
                u.M             = 512;
                u.n_params      = (uint64_t) u.K * (uint64_t) u.M;
                const double hot_fac = (e == 0) ? 4.0 : 1.0;
                // 4 calibration domains with a 100x outlier spike in domain 3 on layer 10!
                const double base = raw_decay * hot_fac * (double) u.n_params;
                u.domain_scores = { base, base * 1.05, base * 0.95, (l == 10 ? base * 100.0 : base * 1.02) };
                u.sens          = base;
                units.push_back(std::move(u));
            }
            // One dense attention tensor per layer (must remain 100% untouched by MoE depth rebalance!)
            amp::AmpGlobalUnit d;
            d.name          = "blk." + std::to_string(l) + ".attn_output.weight";
            d.layer_idx     = l;
            d.expert_idx    = -1;
            d.is_routed_moe = false;
            d.K             = 2048;
            d.M             = 512;
            d.n_params      = (uint64_t) d.K * (uint64_t) d.M;
            d.sens          = 3.0 * (double) d.n_params;
            units.push_back(std::move(d));
        }

        // Verify 2.5x outlier capping directly
        std::vector<amp::AmpGlobalUnit> cap_copy = units;
        const auto daudit = amp::amp_winsorize_domain_sensitivities(cap_copy, 2.5);
        CHECK_TRUE(daudit.n_units_capped == 4u);
        CHECK_TRUE(daudit.n_values_capped == 4u);
        CHECK_TRUE(daudit.max_raw_ratio > 90.0);

        // Verify depth rebalancing conserves routed mass & leaves dense units strictly invariant
        const auto raudit = amp::amp_apply_moe_depth_rebalance(cap_copy, 1.2, 8);
        CHECK_TRUE(raudit.applied);
        CHECK_TRUE(raudit.n_moe_layers == 52);
        CHECK_TRUE(std::fabs(raudit.routed_mass_after - raudit.routed_mass_before) / raudit.routed_mass_before < 1e-10);
        CHECK_TRUE(std::fabs(raudit.dense_mass_after - raudit.dense_mass_before) < 1e-12);
        CHECK_TRUE(raudit.layer_mult.back() > raudit.layer_mult.front() * 20.0); // late layers blk.40..51 boosted automatically!

        // Solve global Lagrangian at 4.8 bpw budget with B2 hot/cold (max_expert_codes = 2)
        uint64_t tot_p = 0;
        for (const auto & u : units) tot_p += u.n_params;
        amp::AmpGlobalAllocOptions gopts;
        gopts.budget_bytes               = (uint64_t) ((double) tot_p * 4.80 / 8.0);
        gopts.domain_outlier_cap         = 2.5;
        gopts.depth_rebalance_beta       = 1.2;
        gopts.max_expert_codes_per_layer = 2;
        const auto res_b2 = amp::amp_solve_global_lagrangian(units, gopts);
        CHECK_TRUE(res_b2.ok);
        CHECK_TRUE(res_b2.used_bytes <= gopts.budget_bytes);

        // Verify late-layer cliffs (blk.40..51) get higher avg bpw than early layers (blk.0..11) and AIT5V_U2_512 is selected!
        double early_bpw = 0.0, late_bpw = 0.0;
        int n_early = 0, n_late = 0, n_ait5v = 0;
        for (size_t i = 0; i < units.size(); ++i) {
            if (res_b2.choices[i].type == GGML_TYPE_AIT5V_U2_512) ++n_ait5v;
            if (units[i].is_routed_moe) {
                if (units[i].layer_idx < 12)  { early_bpw += res_b2.choices[i].bpw; ++n_early; }
                if (units[i].layer_idx >= 40) { late_bpw  += res_b2.choices[i].bpw; ++n_late;  }
            }
        }
        CHECK_TRUE(n_ait5v > 0);
        CHECK_TRUE((late_bpw / n_late) > (early_bpw / n_early) + 0.3);

        // AIT4V_U2_512 is opt-in: absent by default, and with allow_ait4v it displaces AIT4_U2_512 at equal bytes
        int n_ait4v_def = 0;
        for (const auto & c : res_b2.choices) if (c.type == GGML_TYPE_AIT4V_U2_512) ++n_ait4v_def;
        CHECK_TRUE(n_ait4v_def == 0);
        {
            bool rung_ok = false;
            for (const auto & rg : amp::amp_global_default_rungs(true, true, true, true)) {
                if (rg.type == GGML_TYPE_AIT4V_U2_512) rung_ok = std::fabs(rg.bpw - 4.03125) < 1e-9;
            }
            CHECK_TRUE(rung_ok);
            amp::AmpGlobalAllocOptions g4 = gopts;
            g4.allow_ait4v = true;
            const auto res_4v = amp::amp_solve_global_lagrangian(units, g4);
            CHECK_TRUE(res_4v.ok);
            CHECK_TRUE(res_4v.used_bytes <= g4.budget_bytes);
            int n_ait4v = 0, n_ait4 = 0;
            for (const auto & c : res_4v.choices) {
                if (c.type == GGML_TYPE_AIT4V_U2_512) ++n_ait4v;
                if (c.type == GGML_TYPE_AIT4_U2_512)  ++n_ait4;
            }
            printf("  [nextgen_v5] global alloc allow_ait4v: %d AIT4V_U2_512, %d AIT4_U2_512, distortion %.6g (default %.6g)\n",
                   n_ait4v, n_ait4, res_4v.total_distortion, res_b2.total_distortion);
            CHECK_TRUE(n_ait4v > 0 && n_ait4 == 0);
        }

        // Verify max_expert_codes_per_layer == 1 enforces strictly 1 code per MoE layer
        gopts.max_expert_codes_per_layer = 1;
        const auto res_u1 = amp::amp_solve_global_lagrangian(units, gopts);
        CHECK_TRUE(res_u1.ok);
        CHECK_TRUE(res_u1.used_bytes <= gopts.budget_bytes);
        for (int l = 0; l < 52; ++l) {
            ggml_type seen = GGML_TYPE_COUNT;
            for (size_t i = 0; i < units.size(); ++i) {
                if (units[i].is_routed_moe && units[i].layer_idx == l) {
                    if (seen == GGML_TYPE_COUNT) seen = res_u1.choices[i].type;
                    else CHECK_TRUE(res_u1.choices[i].type == seen);
                }
            }
        }

        // Sensitivity TSV save/load roundtrip
        const std::string spath = (fs::temp_directory_path() / "test_amp_global_sens.tsv").string();
        std::vector<amp::AmpSensRecord> s_in = {
            { "blk.0.attn_q.weight", -1, "code", 1.25 },
            { "blk.0.ffn_down_exps.weight", 3, "math", 4.50 },
        };
        std::vector<amp::AmpSensRecord> s_out;
        CHECK_TRUE(amp::amp_save_sens_file(spath, s_in));
        CHECK_TRUE(amp::amp_load_sens_file(spath, s_out));
        CHECK_TRUE(s_out.size() == 2u && s_out[1].expert_idx == 3 && std::fabs(s_out[1].sensitivity - 4.50) < 1e-6);
        std::error_code ec;
        fs::remove(spath, ec);
    }

    // 3. Deliverable 3: 25x Spike Cap + Bounded Sqrt Row Shrinkage + FP16 Tied-Row Guard & Rollback + <20 GiB Streaming
    {
        amp::AmpGradSpikeCap cap;
        cap.cap_mult    = 25.0;
        cap.min_samples = 4;
        std::vector<float> G_norm(64, 1.0f); // T=4, M=16 -> energy/tok = 16.0
        std::vector<float> buf;
        for (int i = 0; i < 4; ++i) {
            const float * p = amp::amp_apply_grad_spike_cap(cap, G_norm.data(), 4, 16, buf);
            CHECK_TRUE(p == G_norm.data()); // zero-copy warmup
        }
        // 1000x energy spike (amplitude * sqrt(1000)) -> must clamp energy/tok to 25 * 16 = 400!
        std::vector<float> G_spike(64, std::sqrt(1000.0f));
        const float * pc = amp::amp_apply_grad_spike_cap(cap, G_spike.data(), 4, 16, buf);
        CHECK_TRUE(pc == buf.data());
        double e_after = 0.0;
        for (float v : buf) e_after += (double) v * (double) v;
        e_after /= 4.0;
        CHECK_TRUE(std::fabs(e_after - 400.0) < 1e-3);
        CHECK_TRUE(cap.n_clamped == 1u && cap.max_ratio > 999.0);

        // Bounded sqrt row-weight shrinkage on 1e6:1 raw diag(H_out)
        std::vector<float> raw_rows = { 1e-3f, 1.0f, 1.0f, 1e3f };
        std::vector<float> shrunk(4, 0.0f);
        amp::amp_yaqa_shrink_row_weights(raw_rows.data(), 4, shrunk.data(), 0.5, 2.0);
        double mean_s = 0.0;
        for (float v : shrunk) {
            CHECK_TRUE(v >= 0.49f && v <= 2.5f); // renormalized bounded dynamic range <= 4:1
            mean_s += v;
        }
        CHECK_TRUE(std::fabs(mean_s / 4.0 - 1.0) < 1e-5);
        CHECK_TRUE(shrunk[3] / shrunk[0] <= 4.01f); // crushed 1e6:1 down to <= 4:1!

        // 10x median row outlier cap
        std::vector<float> r_out = { 1.0f, 1.0f, 1.0f, 500.0f };
        CHECK_TRUE(amp::amp_yaqa_cap_row_outliers(r_out, 10.0) == 1u);
        CHECK_TRUE(std::fabs(r_out[3] - 10.0f) < 1e-5f);

        // True full-vocab general-domain guard + alpha-blend sweep {1.0, 0.75, 0.5} + clean rollback
        const double kl0 = 0.0200;
        // Case A: alpha=1.0 regresses +1.0% (> 0.5%), alpha=0.75 regresses +0.6% (> 0.5%), alpha=0.50 passes (+0.2%)
        const auto gA = amp::amp_polish_select_guarded_alpha(kl0, 0.5, [&](double a) {
            if (a > 0.9) return kl0 * 1.010;
            if (a > 0.6) return kl0 * 1.006;
            return kl0 * 1.002;
        });
        CHECK_TRUE(gA.accepted && !gA.rolled_back && std::fabs(gA.best_alpha - 0.5) < 1e-9);

        // Case B: ALL alphas regress > 0.5% -> strict rollback (alpha = 0.0, 0 bytes modified)
        const auto gB = amp::amp_polish_select_guarded_alpha(kl0, 0.5, [&](double) {
            return kl0 * 1.015;
        });
        CHECK_TRUE(!gB.accepted && gB.rolled_back && gB.best_alpha == 0.0);

        // <20 GiB VRAM streaming planner on 32 GiB model
        const auto sp = amp::amp_plan_polish_streaming(32ULL << 30, 52, 152064, 512, 20.0);
        CHECK_TRUE(sp.use_host_weight_stream);
        CHECK_TRUE(sp.est_vram_gib <= 20.0 + 1e-6);
        CHECK_TRUE(sp.vocab_chunk_tokens >= 8 && sp.vocab_chunk_tokens <= 512);
    }
    printf("  PASS: nextgen_v5 (AIT5V+AIT4V CPU+scale, Global Allocator, 25x Spike Cap, Sqrt Shrink, True Full-Vocab Guard)\n");
#undef CHECK_TRUE
}

static void amp_test_setenv(const char * k, const char * v) { // v == nullptr: unset
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1); else unsetenv(k);
#endif
}

// Two-sided Kronecker-Fisher collection and output-factor shrink: score estimator, per-token winsorizer, damped inverse
// input factor, convex shrink toward I and SwiGLU fold row weights.
static void test_twosided_collect_and_shrink() {
    // 1. Rademacher-sqrt-Fisher scores are unbiased for diag(p) - p p^T and far less noisy than categorical on rare classes.
    {
        const int32_t V = 64, calls = 1000, draws = 4;
        std::vector<float> logits((size_t) V);
        for (int32_t v = 0; v < V; ++v) logits[(size_t) v] = 3.0f - 1.6f * std::log((float) v + 1.0f) - 0.04f * (float) v;
        double mx = -1e30, se = 0.0;
        for (float l : logits) mx = std::max(mx, (double) l);
        std::vector<double> p((size_t) V);
        for (int32_t v = 0; v < V; ++v) { p[(size_t) v] = std::exp((double) logits[(size_t) v] - mx); se += p[(size_t) v]; }
        for (double & x : p) x /= se;

        std::vector<double> F_rad((size_t) V * (size_t) V, 0.0), d_cat((size_t) V, 0.0);
        std::vector<float> gz((size_t) draws * (size_t) V);
        bool finite = true, ent_ok = true;
        for (int32_t c = 0; c < calls; ++c) {
            const double ent = amp::amp_yaqa_sample_rademacher_grad_full(logits.data(), V, draws, 0x9e3779b97f4a7c15ULL + (uint64_t) c, gz.data());
            ent_ok = ent_ok && ent > 0.0;
            for (int32_t d = 0; d < draws; ++d) {
                const float * s = gz.data() + (size_t) d * (size_t) V;
                for (int32_t i = 0; i < V; ++i) {
                    finite = finite && std::isfinite(s[i]);
                    for (int32_t j = 0; j < V; ++j) F_rad[(size_t) i * (size_t) V + (size_t) j] += (double) s[i] * (double) s[j];
                }
            }
            (void) amp::amp_yaqa_sample_fisher_grad_full(logits.data(), V, draws, 0x9e3779b97f4a7c15ULL + (uint64_t) c, gz.data());
            for (int32_t d = 0; d < draws; ++d)
                for (int32_t i = 0; i < V; ++i) d_cat[(size_t) i] += (double) gz[(size_t) d * (size_t) V + (size_t) i] * (double) gz[(size_t) d * (size_t) V + (size_t) i];
        }
        const double n = (double) calls * (double) draws;
        double max_err = 0.0, mse_rad = 0.0, mse_cat = 0.0;
        int n_rare = 0;
        for (int32_t i = 0; i < V; ++i) {
            for (int32_t j = 0; j < V; ++j) {
                const double ref = (i == j ? p[(size_t) i] : 0.0) - p[(size_t) i] * p[(size_t) j];
                max_err = std::max(max_err, std::abs(F_rad[(size_t) i * (size_t) V + (size_t) j] / n - ref));
            }
            if (p[(size_t) i] < 1.0 / (double) V) { // rare classes: relative error of the diagonal
                const double ref = p[(size_t) i] - p[(size_t) i] * p[(size_t) i];
                const double er = (F_rad[(size_t) i * (size_t) V + (size_t) i] / n - ref) / ref;
                const double ec = (d_cat[(size_t) i] / n - ref) / ref;
                mse_rad += er * er;
                mse_cat += ec * ec;
                ++n_rare;
            }
        }
        AMP_CHECK(finite && ent_ok, "rademacher scores finite, entropy > 0");
        AMP_CHECK(max_err < 0.02, "rademacher E[s s^T] matches diag(p) - p p^T (max abs err < 0.02)");
        AMP_CHECK(n_rare >= 16 && mse_rad < 0.25 * mse_cat, "rademacher rare-class diagonal error well below categorical");
        printf("  [twosided] rademacher: max|E[ss^T]-F| = %.5f; rare-class rel MSE rad %.3g vs cat %.3g (%d classes)\n",
               max_err, mse_rad / std::max(1, n_rare), mse_cat / std::max(1, n_rare), n_rare);
    }

    // 2. Per-token winsorizer: one 1000x spike among 64 tokens is capped to cap * median, every other weight stays exactly 1.
    {
        const int64_t T = 64, M = 16;
        std::mt19937 rng(91u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> G((size_t) T * (size_t) M);
        for (float & v : G) v = nd(rng);
        const int64_t spike = 37;
        for (int64_t r = 0; r < M; ++r) G[(size_t) spike * (size_t) M + (size_t) r] *= std::sqrt(1000.0f);
        std::vector<double> h((size_t) T);
        for (int64_t t = 0; t < T; ++t) {
            double g2 = 0.0;
            for (int64_t r = 0; r < M; ++r) g2 += (double) G[(size_t) t * (size_t) M + (size_t) r] * (double) G[(size_t) t * (size_t) M + (size_t) r];
            h[(size_t) t] = g2;
        }
        std::vector<double> hs = h;
        std::nth_element(hs.begin(), hs.begin() + T / 2, hs.end());
        const double hi = hs[(size_t) (T / 2)];
        std::nth_element(hs.begin(), hs.begin() + T / 2 - 1, hs.end());
        const double med = 0.5 * (hi + hs[(size_t) (T / 2 - 1)]);

        amp::AmpGradSpikeCap cap;
        cap.cap_mult = 16.0;
        std::vector<float> w((size_t) T, 1.0f);
        uint64_t n_capped = 0;
        double ratio = 0.0;
        amp::amp_yaqa_winsorize_tok_weights(cap, G.data(), T, M, w.data(), &n_capped, &ratio);
        bool others_one = true;
        for (int64_t t = 0; t < T; ++t) if (t != spike && w[(size_t) t] != 1.0f) others_one = false;
        const double h_cap = (double) w[(size_t) spike] * h[(size_t) spike];
        AMP_CHECK(n_capped == 1 && cap.n_clamped == 1 && others_one, "winsorizer caps only the spiked token");
        AMP_CHECK(std::abs(h_cap / (16.0 * med) - 1.0) < 1e-5, "spiked token capped to cap * median energy");
        AMP_CHECK(ratio > 100.0 && cap.tok_top1_share() < 0.3 && cap.tok_n_eff() > 10.0, "winsorizer diagnostics");

        amp::AmpGradSpikeCap off;
        off.cap_mult = 0.0;
        std::vector<float> w_off((size_t) T, 1.0f);
        AMP_CHECK(amp::amp_yaqa_winsorize_tok_weights(off, G.data(), T, M, w_off.data()) == 0 &&
                  std::all_of(w_off.begin(), w_off.end(), [](float v) { return v == 1.0f; }) && off.tok_top1_share() > 0.5,
                  "winsorizer off leaves weights unchanged and still records the spike share");
    }

    // 3. Damped inverse Cholesky factor of the input factor: Y^T Y (B_n + damp I) = I on the blocked multi-threaded path.
    {
        const int64_t K = 300, R = 40;
        std::mt19937 rng(5u);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<double> Z((size_t) R * (size_t) K);
        for (double & v : Z) v = nd(rng);
        std::vector<double> B((size_t) K * (size_t) K, 0.0);
        for (int64_t i = 0; i < K; ++i)
            for (int64_t j = 0; j < K; ++j) {
                double s = 0.0;
                for (int64_t r = 0; r < R; ++r) s += Z[(size_t) r * (size_t) K + (size_t) i] * Z[(size_t) r * (size_t) K + (size_t) j];
                B[(size_t) i * (size_t) K + (size_t) j] = 7.0 * s; // rank 40 < K: only the damping keeps it SPD
            }
        const double damp = 0.10;
        std::vector<float> Y;
        AMP_CHECK(amp::amp_damped_spd_inv_chol_f64_to_f32(B.data(), K, damp, Y, 4, false) && (int64_t) Y.size() == K * K,
                  "damped inverse Cholesky ok");
        if ((int64_t) Y.size() == K * K) {
            double tr = 0.0;
            for (int64_t i = 0; i < K; ++i) tr += B[(size_t) i * (size_t) K + (size_t) i];
            const double inv_b = (double) K / tr;
            std::vector<double> YB((size_t) K * (size_t) K, 0.0); // Y * B_d
            for (int64_t i = 0; i < K; ++i)
                for (int64_t k = 0; k <= i; ++k) {
                    const double y = (double) Y[(size_t) i * (size_t) K + (size_t) k];
                    for (int64_t j = 0; j < K; ++j) YB[(size_t) i * (size_t) K + (size_t) j] += y * (B[(size_t) k * (size_t) K + (size_t) j] * inv_b + (k == j ? damp : 0.0));
                }
            double max_dev = 0.0, max_upper = 0.0;
            for (int64_t i = 0; i < K; ++i) {
                for (int64_t j = i + 1; j < K; ++j) max_upper = std::max(max_upper, std::abs((double) Y[(size_t) i * (size_t) K + (size_t) j]));
                for (int64_t j = 0; j < K; ++j) {
                    double s = 0.0; // (Y^T (Y B_d))[i, j]
                    for (int64_t k = i; k < K; ++k) s += (double) Y[(size_t) k * (size_t) K + (size_t) i] * YB[(size_t) k * (size_t) K + (size_t) j];
                    max_dev = std::max(max_dev, std::abs(s - (i == j ? 1.0 : 0.0)));
                }
            }
            AMP_CHECK(max_upper == 0.0 && max_dev < 1e-3, "Y lower triangular and Y^T Y = (B_n + damp I)^-1");
        }
    }

    // 4. Convex shrink of a low-rank output factor toward I.
    {
        const int64_t M = 64, R = 5;
        std::mt19937 rng(12u);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<double> V((size_t) R * (size_t) M);
        for (double & v : V) v = nd(rng);
        std::vector<double> A((size_t) M * (size_t) M, 0.0);
        for (int64_t k = 0; k < R; ++k)
            for (int64_t i = 0; i < M; ++i)
                for (int64_t j = 0; j < M; ++j) A[(size_t) i * (size_t) M + (size_t) j] += 3.0 * V[(size_t) k * (size_t) M + (size_t) i] * V[(size_t) k * (size_t) M + (size_t) j];
        const double pr_raw = amp::amp_matrix_participation_ratio(A.data(), M);
        amp::AmpOutputShrinkCfg cfg; // defaults: rho_max 0.5, PR target 0.15 M
        std::vector<double> A_s = A;
        double pr0 = 0.0, pr1 = 0.0;
        const double rho = amp::amp_shrink_output_hessian_full(A_s.data(), M, cfg, &pr0, &pr1);
        const double rho_need = std::sqrt((1.0 / (cfg.pr_target * (double) M) - 1.0 / (double) M) / (1.0 / pr_raw - 1.0 / (double) M));
        const double rho_want = std::min(cfg.rho_max, rho_need);
        const double pr_pred = 1.0 / (1.0 / (double) M + rho_want * rho_want * (1.0 / pr_raw - 1.0 / (double) M));
        const double pr_meas = amp::amp_matrix_participation_ratio(A_s.data(), M);
        AMP_CHECK(pr_raw > 3.0 && pr_raw < (double) R + 0.5 && std::abs(pr0 - pr_raw) < 1e-9 * pr_raw, "low-rank factor PR ~ rank");
        AMP_CHECK(std::abs(rho - rho_want) < 1e-12 && std::abs(pr_meas / pr_pred - 1.0) < 1e-9 && std::abs(pr1 / pr_meas - 1.0) < 1e-9,
                  "convex shrink rho and PR follow 1/PR' = 1/M + rho^2 (1/PR - 1/M)");
        AMP_CHECK(pr_meas >= cfg.pr_target * (double) M, "shrunk PR reaches the target fraction of M");
        bool sym = true;
        double tr = 0.0;
        for (int64_t i = 0; i < M; ++i) {
            tr += A_s[(size_t) i * (size_t) M + (size_t) i];
            for (int64_t j = 0; j < M; ++j) if (A_s[(size_t) i * (size_t) M + (size_t) j] != A_s[(size_t) j * (size_t) M + (size_t) i]) sym = false;
        }
        std::vector<double> L = A_s; // Cholesky probe: (1 - rho) I + rho A_hat is SPD for rho < 1
        bool spd = true;
        for (int64_t j = 0; j < M && spd; ++j) {
            double d = L[(size_t) j * (size_t) M + (size_t) j];
            for (int64_t k = 0; k < j; ++k) d -= L[(size_t) j * (size_t) M + (size_t) k] * L[(size_t) j * (size_t) M + (size_t) k];
            if (!(d > 0.0)) { spd = false; break; }
            d = std::sqrt(d);
            L[(size_t) j * (size_t) M + (size_t) j] = d;
            for (int64_t i = j + 1; i < M; ++i) {
                double s = L[(size_t) i * (size_t) M + (size_t) j];
                for (int64_t k = 0; k < j; ++k) s -= L[(size_t) i * (size_t) M + (size_t) k] * L[(size_t) j * (size_t) M + (size_t) k];
                L[(size_t) i * (size_t) M + (size_t) j] = s / d;
            }
        }
        AMP_CHECK(sym && spd && std::abs(tr / (double) M - 1.0) < 1e-12, "shrunk factor symmetric, SPD, mean diag 1");

        amp::AmpOutputShrinkCfg c0 = cfg;
        c0.rho_override = 0.0;
        std::vector<double> A0 = A;
        AMP_CHECK(amp::amp_shrink_output_hessian_full(A0.data(), M, c0, nullptr, nullptr) == 0.0, "rho override 0 returns 0");
        bool ident = true;
        for (int64_t i = 0; i < M; ++i)
            for (int64_t j = 0; j < M; ++j) if (A0[(size_t) i * (size_t) M + (size_t) j] != (i == j ? 1.0 : 0.0)) ident = false;
        AMP_CHECK(ident, "rho = 0 shrinks the factor to exactly I");
        AMP_CHECK(amp::amp_compute_convex_rho(0.5 * (double) M, M, cfg) == cfg.rho_max, "PR above target: rho = rho_max");
        amp::AmpOutputShrinkCfg coff = cfg;
        coff.on = false;
        AMP_CHECK(amp::amp_compute_convex_rho(pr_raw, M, coff) == 1.0, "shrink off: rho = 1");
        printf("  [twosided] convex shrink: PR %.2f -> %.2f (target %.1f, rho %.3f)\n", pr_raw, pr_meas, cfg.pr_target * (double) M, rho);
    }

    // 5. Fold row weights and the diagonal shrink keep the SwiGLU fold's 1 / p^2 ratios; the diagonal cap bounds one hot row.
    {
        const int64_t M = 48;
        std::vector<float> p((size_t) M);
        for (int64_t r = 0; r < M; ++r) p[(size_t) r] = 0.5f + 1.5f * (float) r / (float) (M - 1);
        const std::vector<float> fw = amp::amp_fold_row_weights(p.data(), M);
        std::vector<double> fis((size_t) M, 3.0);
        amp::AmpOutputShrinkCfg cfg;
        AMP_CHECK(amp::amp_shrink_output_diag_weights(fis.data(), M, p.data(), cfg), "diag shrink ok");
        double max_rel = 0.0, mean_fw = 0.0, mean_fis = 0.0;
        for (int64_t r = 0; r < M; ++r) {
            const double want = ((double) p[0] * (double) p[0]) / ((double) p[(size_t) r] * (double) p[(size_t) r]);
            max_rel = std::max(max_rel, std::abs(((double) fw[(size_t) r] / (double) fw[0]) / want - 1.0));
            max_rel = std::max(max_rel, std::abs((fis[(size_t) r] / fis[0]) / want - 1.0));
            mean_fw += fw[(size_t) r];
            mean_fis += fis[(size_t) r];
        }
        AMP_CHECK((int64_t) fw.size() == M && max_rel < 1e-5 && std::abs(mean_fw / (double) M - 1.0) < 1e-5 &&
                  std::abs(mean_fis / (double) M - 1.0) < 1e-9, "fold row weights keep 1/p^2 ratios at mean 1");
        const std::vector<float> ones = amp::amp_fold_row_weights(nullptr, M);
        AMP_CHECK(std::all_of(ones.begin(), ones.end(), [](float v) { return v == 1.0f; }), "no row multiplier: unit weights");

        std::vector<double> hot((size_t) M, 1.0);
        hot[5] = 1e4;
        double rho = -1.0, pr = 0.0;
        AMP_CHECK(amp::amp_shrink_output_diag_weights(hot.data(), M, nullptr, cfg, &rho, &pr), "diag shrink (hot row) ok");
        const double mx = *std::max_element(hot.begin(), hot.end());
        AMP_CHECK(mx <= cfg.diag_cap && rho > 0.0 && rho <= cfg.rho_max, "hot row bounded by the diagonal cap");
    }

    // 6. Collection config: defaults, env overrides and a tag that changes with them.
    {
        const char * keys[] = { "AMP_YAQA_SCORE", "AMP_YAQA_WEIGHT_MODE", "AMP_YAQA_B_DAMP", "AMP_YAQA_TOK_CAP" };
        std::vector<std::string> saved;
        std::vector<bool> had;
        for (const char * k : keys) { const char * v = std::getenv(k); had.push_back(v != nullptr); saved.emplace_back(v ? v : ""); amp_test_setenv(k, nullptr); }
        amp::AmpYaqaOptions yo;
        const amp::AmpYaqaCollectCfg d = amp::amp_yaqa_collect_cfg(yo);
        AMP_CHECK(d.score == amp::AMP_YAQA_SCORE_RAD && d.weight == amp::AMP_YAQA_WEIGHT_KFAC && d.b_damp == 0.10 && d.tok_cap == 16.0,
                  "collect defaults: rad / inv / 0.10 / 16");
        const std::string tag_def = amp::amp_yaqa_collect_tag(d);
        amp_test_setenv("AMP_YAQA_SCORE", "cat");
        amp_test_setenv("AMP_YAQA_WEIGHT_MODE", "frob");
        amp_test_setenv("AMP_YAQA_TOK_CAP", "0");
        const amp::AmpYaqaCollectCfg l = amp::amp_yaqa_collect_cfg(yo);
        AMP_CHECK(l.score == amp::AMP_YAQA_SCORE_CAT && l.weight == amp::AMP_YAQA_WEIGHT_FROB && l.tok_cap == 0.0 &&
                  amp::amp_yaqa_collect_tag(l) != tag_def, "legacy env recipe resolves and changes the tag");
        for (size_t i = 0; i < saved.size(); ++i) amp_test_setenv(keys[i], had[i] ? saved[i].c_str() : nullptr);
    }
    printf("  [PASS] test_twosided_collect_and_shrink\n");
}

int main(int argc, char ** argv) {
    bool cpu_only = false, only_m5_cli = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--cpu-only") cpu_only = true;
        if (std::string(argv[i]) == "--only-m5-encode-cli") only_m5_cli = true;
    }

    printf("=== test-amp-quant (mode=%s) ===\n", cpu_only ? "cpu-only" : "cpu+cuda");
    if (only_m5_cli) { // fast single-test entry (hang regression: run under `timeout`)
        test_m5_plain_encode_threads();
        test_m5_encode_cli(argv[0], cpu_only);
        return g_failures == 0 ? 0 : 1;
    }
    if (const char * only = std::getenv("AMP_TEST_ONLY")) { // run one named group (fast loop for lane work)
        if (std::string(only) == "nextgen") {
            test_nextgen_v5_alloc_and_guards();
            if (g_failures != 0) { fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures); return 1; }
            printf("=== NEXTGEN TESTS PASSED ===\n");
            return 0;
        }
        if (std::string(only) == "hilo") {
            test_hilo_alloc_and_floor_meter();
            test_hilo_partition_and_ranking();
            test_hilo_validation_negative();
            test_hilo_cpu_op_parity();
            test_hilo_cli_end_to_end(argv[0], cpu_only);
            if (g_failures != 0) { fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures); return 1; }
            printf("=== HILO TESTS PASSED ===\n");
            return 0;
        }
        if (std::string(only) == "encupg") {
            test_yaqa_cuda_syrk_transactional(cpu_only);
            test_row_plan_conditional_metric(cpu_only);
            test_kl_full_vs_lumped_tail();
            test_floor_meter_and_sketch_map();
            test_scalar_sketch_cli(argv[0], cpu_only);
            if (g_failures != 0) { fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures); return 1; }
            printf("=== ENCUPG TESTS PASSED ===\n");
            return 0;
        }
        if (std::string(only) == "twosided") {
            test_twosided_collect_and_shrink();
            test_yaqa_kronecker_and_twosided_wavefront(cpu_only);
            if (g_failures != 0) { fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures); return 1; }
            printf("=== TWOSIDED TESTS PASSED ===\n");
            return 0;
        }
        if (std::string(only) == "splitorder") { test_moe_split_order_source(); return g_failures != 0 ? 1 : 0; }
        if (std::string(only) == "seams") { test_v10_unified_integration_seams(argv[0], cpu_only); return g_failures != 0 ? 1 : 0; }
        if (std::string(only) == "w2b") {
            test_ear_polish_objectives_and_gradients();
            test_w2b_polish_klmass_margin_norm_bias_guard();
            test_kl_polish_inplace_scale_patch();
            if (g_failures != 0) { fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures); return 1; }
            printf("=== W2B TESTS PASSED ===\n");
            return 0;
        }
        if (std::string(only) == "encqual") {
            test_encode_quality_path(argv[0]);
            if (g_failures != 0) { fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures); return 1; }
            printf("=== TESTS PASSED ===\n");
            return 0;
        }
    }
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--only-longcal") {
            test_extrev_longcal_depth(argv[0]);
            if (g_failures == 0) printf("=== LONGCAL TESTS PASSED ===\n");
            else                 printf("=== LONGCAL TESTS FAILED (%d) ===\n", g_failures);
            return g_failures == 0 ? 0 : 1;
        }
    }
    test_sha256();
    test_nextgen_v5_alloc_and_guards();
    test_hilo_alloc_and_floor_meter();
    test_hilo_partition_and_ranking();
    test_hilo_validation_negative();
    test_hilo_cpu_op_parity();
    test_hilo_cli_end_to_end(argv[0], cpu_only);
    test_yaqa_cuda_syrk_transactional(cpu_only);
    test_row_plan_conditional_metric(cpu_only);
    test_kl_full_vs_lumped_tail();
    test_floor_meter_and_sketch_map();
    test_scalar_sketch_cli(argv[0], cpu_only);
    test_tmask_model_written_targets();
    test_default_corpus();
    test_ampcal_roundtrip_and_moe_shrinkage();
    test_graph_inspector_dag();
    test_mckp_allocator_guardrails();
    test_fold_invariance_on_gguf();
    test_syrk_and_moe_math(cpu_only);
    test_quantize_e2e_cli(argv[0], cpu_only);
    test_v10_presets_and_plan_cli(argv[0]);
    test_mixed_nvfp4_q8_bf16_calibration_and_quant(argv[0], cpu_only);
    test_calib_mix_v2_and_deep100k();
    test_yaqa_kronecker_and_twosided_wavefront(cpu_only);
    test_twosided_collect_and_shrink();
    test_kl_polish_inplace_scale_patch();
    test_tui_non_interactive_smoke();
    test_ear_polish_objectives_and_gradients();
    test_w2b_polish_klmass_margin_norm_bias_guard();
    test_gdn_and_ssm_conv_backward_fd();
    test_moe_rare_expert_damping();
    test_agentic_task_retention_upgrades();
    test_protect_early_moe_decoupling();
    test_yaqa_v2_moe_diag_and_kld_diag_cli(argv[0]);
    test_tape_strided_moe_and_op_adjoint_fd(cpu_only);
    test_v10_sprint1_alloc_corpus_and_kld_cli(argv[0]);
    test_cuda_polish_kernels_vs_cpu(cpu_only);
    test_cuda_v3_encoder_parity(cpu_only);
    test_sprint1_cuda_p0_regressions(cpu_only);
    test_sprint1_p0_p1_p2_remediations(argv[0]);
    test_v10_unified_integration_seams(argv[0], cpu_only);
    test_m5_tiers_repack_and_alloc();
    test_m5_alloc_switch_off_unchanged();
    test_m5_plain_encode_threads();
    test_encode_quality_path(argv[0]);
    test_m5_encode_cli(argv[0], cpu_only);
    test_moe_split_order_source();
    test_probe_winsorized_outlier_cap();
    test_mckp_joint_moe_bucket_auto(argv[0]);
    test_extrev_longcal_depth(argv[0]);
#ifdef GGML_USE_CUDA
    test_s4g64_and_nvfp4_gptq(cpu_only);
#endif

    if (g_failures == 0) {
        printf("=== ALL TESTS PASSED ===\n");
        return 0;
    }
    fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
    return 1;
}
