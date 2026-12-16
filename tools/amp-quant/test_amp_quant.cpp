#include "ai4_v3_encode.h"
#include "amp_cal_cuda.h"
#include "amp_cal_engine.h"
#include "amp_cal_format.h"
#include "amp_default_calib.h"
#include "amp_fold.h"
#include "amp_graph_inspect.h"
#include "amp_mckp_alloc.h"
#include "amp_portability.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#ifdef GGML_USE_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <unordered_map>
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
    AMP_CHECK(std::abs(d_zero[0] - 1.0) < 1e-5, "zero-count expert uses pooled H");
    AMP_CHECK(std::abs(d_cold[0] - 2.0) < 1e-5, "cold expert empirical Bayes shrinkage exact");
    AMP_CHECK(d_hot[0] > 1.98 && d_hot[0] < 2.01, "hot expert near expert H");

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

    // [P0-2] Zero-observation / all-zero / OOB diagonal Hessian validation & pooled fallback
    {
        amp::AmpHessGroupData dg;
        dg.group_id  = 99;
        dg.K         = 16;
        dg.n_experts = 4;
        dg.kind      = amp::AMP_HESS_DIAG_ONLY;
        dg.diag_f64.assign(4u * 16u, 0.0);
        dg.expert_counts = { 10, 0, 20, 0 };
        for (int c = 0; c < 16; ++c) {
            dg.diag_f64[0u * 16u + (size_t) c] = 2.0;
            dg.diag_f64[2u * 16u + (size_t) c] = 4.0;
        }
        std::vector<double> Hf, hd;
        AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(dg, 0, Hf, hd) && hd.size() == 16u && std::fabs(hd[0] - 2.0) < 1e-12,
                  "P0-2: observed diag expert succeeds");
        AMP_CHECK(amp::AmpCalReader::reconstruct_slice_hess(dg, 1, Hf, hd) && hd.size() == 16u && std::fabs(hd[0] - 3.0) < 1e-12,
                  "P0-2: unobserved diag expert falls back to pooled layer diagonal");
        AMP_CHECK(!amp::AmpCalReader::reconstruct_slice_hess(dg, 4, Hf, hd),
                  "P0-2: OOB expert index must fail");
        amp::AmpHessGroupData zero_g = dg;
        std::fill(zero_g.diag_f64.begin(), zero_g.diag_f64.end(), 0.0);
        zero_g.expert_counts = { 0, 0, 0, 0 };
        AMP_CHECK(!amp::AmpCalReader::reconstruct_slice_hess(zero_g, 0, Hf, hd),
                  "P0-2: all-zero diag group must fail (never masquerade as calibrated)");
    }

    fs::remove(tmp_path, ec);
    printf("  [PASS] test_ampcal_roundtrip_and_moe_shrinkage (+ B6 tamper detection + P0-2 zero/OOB diag guards)\n");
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

    // 10. Blocker #4: Looped SwiGLU (pass 1 clean, pass 2 adds LoRA delta to `up` output) -> MUST NOT fold (up_has_bias == 1)!
    ggml_tensor * wgl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wgl, "blk.10.ffn_gate.weight");
    ggml_tensor * wul = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, F); ggml_set_name(wul, "blk.10.ffn_up.weight");
    ggml_tensor * wdl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, K); ggml_set_name(wdl, "blk.10.ffn_down.weight");
    ggml_tensor * lora_d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, F, N);
    // Loop pass 1: clean
    ggml_tensor * lp1 = ggml_mul_mat(ctx, wdl, ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, wgl, oai_out)), ggml_mul_mat(ctx, wul, oai_out)));
    // Loop pass 2: adds LoRA delta to up output before multiplying -> breaks algebraic scale invariance!
    ggml_tensor * lp2_up = ggml_add(ctx, ggml_mul_mat(ctx, wul, lp1), lora_d);
    ggml_tensor * lp2 = ggml_mul_mat(ctx, wdl, ggml_mul(ctx, ggml_silu(ctx, ggml_mul_mat(ctx, wgl, lp1)), lp2_up));

    // 11. Blocker #4: Looped PIS consumer weight used BOTH after norm AND directly on raw x -> MUST NOT fold PIS!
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
              "fail-closed PIS discovery (incl. tied-embedding, shared-norm, and Blocker #4 looped consumer)");

    bool sw0_ok = false, sw1_ok = false, sw3_oai_ok = false, sw10_loop_ok = false;
    for (const auto & sw : topo.swiglu_triplets) {
        if (sw.down_name == "blk.0.ffn_down.weight")  sw0_ok = (sw.up_has_bias == 0);
        if (sw.down_name == "blk.1.ffn_down.weight")  sw1_ok = (sw.up_has_bias == 1);
        if (sw.down_name == "blk.3.ffn_down.weight")  sw3_oai_ok = (sw.up_has_bias == 1);
        if (sw.down_name == "blk.10.ffn_down.weight") sw10_loop_ok = (sw.up_has_bias == 1);
    }
    AMP_CHECK(sw0_ok && sw1_ok && sw3_oai_ok && sw10_loop_ok,
              "SwiGLU clean vs biased vs SWIGLU_OAI vs Blocker #4 looped LoRA aggregation");
    AMP_CHECK(topo.head_norm_folds.size() == 1 && topo.head_norm_folds[0].head_dim == 32, "head-norm fold discovered");

    // 12. Blocker #1: Non-WEIGHTS buffer leaf (KV/compute) AND WEIGHTS-tagged moe_cache.* bank MUST BOTH be rejected!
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
                  "Blocker #1: admits real _exps & rejects KV/compute + WEIGHTS-tagged moe_cache.* banks");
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
    aopts.target_bpw     = 3.8;
    aopts.n_layers_total = 16;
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
    // [B1] Verify 3D MoE U2_512 resolution: K % 512 == 0 keeps U2_512; K % 512 != 0 downgrades cleanly to _U
    AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIT4_U2_512, 2048, 512, 256, GGML_TYPE_BF16) == GGML_TYPE_AIT4_U2_512,
              "B1: 3D MoE K=2048 keeps AIT4_U2_512");
    AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIT3_U2_512,  512, 2048, 256, GGML_TYPE_BF16) == GGML_TYPE_AIT3_U2_512,
              "B1: 3D MoE K=512 keeps AIT3_U2_512");
    AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIT2_U2_512, 2048, 512, 256, GGML_TYPE_BF16) == GGML_TYPE_AIT2_U2_512,
              "B1: 3D MoE K=2048 keeps AIT2_U2_512");
    AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIT4_U2_512,  640, 512, 256, GGML_TYPE_BF16) == GGML_TYPE_AIT4_U,
              "B1: 3D MoE K=640 (%512 != 0) downgrades AIT4_U2_512 -> AIT4_U");

    // [B2] Verify static 2-bucket fixed-stride hot/cold expert split planner + bijection + naming
    {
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
        AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIF35_V3, 2048, 512, 256, GGML_TYPE_BF16) == GGML_TYPE_AIF35_V3,
                  "B3: K=2048 keeps AIF35_V3");
        AMP_CHECK(amp::amp_resolve_compatible_type(GGML_TYPE_AIF35_V3,  640, 512, 256, GGML_TYPE_BF16) == GGML_TYPE_AIF35_V3_128,
                  "B3: K=640 (%256 != 0, %128 == 0) resolves AIF35_V3 -> AIF35_V3_128");
        AMP_CHECK(std::fabs(amp::amp_format_eff_bpw(GGML_TYPE_AIF35_V3) - 3.5625) < 1e-9,
                  "B3: AIF35_V3 eff_bpw == 3.5625");
        AMP_CHECK(std::fabs(amp::amp_format_eff_bpw(GGML_TYPE_AIF35_V3_128) - 3.6250) < 1e-9,
                  "B3: AIF35_V3_128 eff_bpw == 3.6250");
    }

    // Major #8: Verify blk.0..7 (ALL 8 early layers, not n_layers/8) stay >= 4-bit even on a 16-layer model at 3.3 bpw!
    {
        amp::AmpAllocOptions eopts;
        eopts.target_bpw     = 3.3;
        eopts.n_layers_total = 16;
        const auto eres = amp::amp_allocate_mixed_precision(tensors, nullptr, &probes, eopts);
        AMP_CHECK(eres.ok, "3.3 bpw allocation succeeded");
        for (int L = 0; L < 8; ++L) {
            const std::string nm = "blk." + std::to_string(L) + ".ffn_down.weight";
            AMP_CHECK(amp::amp_format_eff_bpw(eres.target_types.at(nm)) >= 4.0, "Major #8: blk.0..7 >= 4-bit at 3.3 bpw");
        }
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
                          "fused 3D MoE experts with K % 512 != 0 (2304/1152) downgrade U2_512 cleanly to _U");
            }
        }
        AMP_CHECK(n_exps_planned == 48u, "24-layer fused gate_up_exps + down_exps plans exactly 48 _exps tensors");
    }

    // Blocker #3: Hybrid GDN/SWA/MLA GGUF KV profile test (64 layers, 1:4 full_attention_interval -> 16 KV layers, NOT 64!)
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
        AMP_CHECK(kp.n_layers_kv == 16u && kp.n_layers_recr == 48u, "Blocker #3: 1:4 hybrid yields 16 KV + 48 recurrent layers");
        const double kv_gib = (double) kp.kv_cache_bytes / (1024.0 * 1024.0 * 1024.0);
        AMP_CHECK(kv_gib > 4.2 && kv_gib < 5.2, "Blocker #3: 64L 1:4 hybrid 256K KV is ~4.7 GiB (not 18 GiB!)");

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
                  "Blocker #3: per-layer head_count_kv array + SWA pattern exact");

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

    // Major #6: Infeasible --target-vram MUST fail loudly with shortfall message (never silently fall back)!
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
                  "Major #6: infeasible --target-vram returns error with exact MiB shortfall");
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
    printf("  [PASS] test_mckp_allocator_guardrails (+ Blocker #3 hybrid KV, Major #6 infeasible, Major #8 blk.0..7)\n");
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

    // Blocker #5: User-supplied --work-dir containing a user sentinel file MUST NEVER be deleted!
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
#if defined(_WIN32)
        return std::system(("\"" + cmd + "\"").c_str());
#else
        return std::system(cmd.c_str());
#endif
    };

    // Run 1: full encode + keep checkpoint shards
    const std::string base_cmd = "\"" + q_exe.string() + "\" -m \"" + src_gguf.string() + "\" -o \"" + out_gguf.string() +
                                 "\" --work-dir \"" + user_work.string() +
                                 "\" --bpw 4.0 --no-cal --allow-unweighted --quality fast --smoke-tokens 0" +
                                 (cpu_only ? " --cpu-only -t 16" : "");
    const int rc1 = run_shell(base_cmd + " --keep-work > \"" + log1.string() + "\" 2>&1");
    AMP_CHECK(rc1 == 0, "llama-amp-quantize Run 1 exited 0");
    AMP_CHECK(fs::exists(sentinel_file), "Blocker #5: sentinel file intact after Run 1");

    // Run 2: identical options -> instant checkpoint resume (keeping work for v2-magic & Run 3 mismatch checks)
    const int rc2 = run_shell(base_cmd + " --keep-work > \"" + log2.string() + "\" 2>&1");
    const std::string out2 = read_all(log2);
    AMP_CHECK(rc2 == 0 && out2.find("resumed=10") != std::string::npos,
              "Blocker #2: identical-config Run 2 resumes all 10 shards");

    // [P1-A] Verify pre-remediation AMPSHD02 shards are rejected after bump to AMPSHD03
    {
        bool downgraded_one = false;
        for (const auto & entry : fs::recursive_directory_iterator(user_work)) {
            if (entry.is_regular_file() && entry.path().extension() == ".shard") {
                std::fstream sf(entry.path(), std::ios::binary | std::ios::in | std::ios::out);
                if (sf) {
                    char magic[8] = {};
                    sf.read(magic, 8);
                    AMP_CHECK(std::memcmp(magic, "AMPSHD03", 8) == 0, "P1-A: new shards must carry AMPSHD03 magic");
                    sf.seekp(0, std::ios::beg);
                    sf.write("AMPSHD02", 8);
                    sf.flush();
                    downgraded_one = true;
                    break;
                }
            }
        }
        AMP_CHECK(downgraded_one, "P1-A: located a .shard file to downgrade to AMPSHD02");
        const fs::path log_v2 = tmp_dir / "run_v2_reject.log";
        const int rcv2 = run_shell(base_cmd + " --keep-work > \"" + log_v2.string() + "\" 2>&1");
        const std::string outv2 = read_all(log_v2);
        AMP_CHECK(rcv2 == 0 && outv2.find("encoded=1 resumed=9") != std::string::npos,
                  "P1-A: downgraded AMPSHD02 shard rejected and re-encoded while AMPSHD03 shards resume");
    }

    // Run 3: changed option (--no-fold) WITHOUT --keep-work -> MUST reject stale shards (resumed=0) AND preserve user_work sentinel!
    const int rc3 = run_shell(base_cmd + " --no-fold > \"" + log3.string() + "\" 2>&1");
    const std::string out3 = read_all(log3);
    AMP_CHECK(rc3 == 0 && out3.find("resumed=0") != std::string::npos,
              "Blocker #2: changed-config Run 3 rejects stale shards and re-encodes");
    AMP_CHECK(fs::exists(sentinel_file), "Blocker #5: user-supplied --work-dir sentinel file preserved after cleanup");

    // AMP_WORKER: two workers split the encoding into the shards, then a normal run assembles them; the output must be
    // byte-identical to Run 3 (same options, one process)
    {
        const fs::path out_w  = tmp_dir / "tiny_out_workers.gguf";
        const fs::path work_w = tmp_dir / "workers_work";
        const std::string w_cmd = "\"" + q_exe.string() + "\" -m \"" + src_gguf.string() + "\" -o \"" + out_w.string() +
                                  "\" --work-dir \"" + work_w.string() +
                                  "\" --bpw 4.0 --no-cal --allow-unweighted --quality fast --smoke-tokens 0 --no-fold" +
                                  (cpu_only ? " --cpu-only -t 16" : "");
        const fs::path logw = tmp_dir / "run_worker.log";
        bool workers_ok = true;
        for (const char * w : { "0/2", "1/2" }) {
#if defined(_WIN32)
            _putenv_s("AMP_WORKER", w);
#else
            setenv("AMP_WORKER", w, 1);
#endif
            workers_ok = run_shell(w_cmd + " > \"" + logw.string() + "\" 2>&1") == 0 && workers_ok;
            workers_ok = read_all(logw).find("DONE") != std::string::npos && workers_ok;
        }
#if defined(_WIN32)
        _putenv_s("AMP_WORKER", "");
#else
        unsetenv("AMP_WORKER");
#endif
        AMP_CHECK(workers_ok && !fs::exists(out_w), "AMP_WORKER runs exit 0 and write no output GGUF");
        const int rcw = run_shell(w_cmd + " > \"" + logw.string() + "\" 2>&1");
        const std::string outw = read_all(logw);
        AMP_CHECK(rcw == 0 && outw.find("encoded=0 resumed=10") != std::string::npos,
                  "AMP_WORKER: the assembling run resumes every worker shard");
        AMP_CHECK(read_all(out_w) == read_all(out_gguf), "AMP_WORKER: output byte-identical to a single-process run");
    }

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

    // [B2] Static 2-bucket CLI validation, dry-run accounting, and merged gate_up + down split GGUF emission
    {
        const fs::path log_b2 = tmp_dir / "run_b2.log";
        // 1. Malformed --moe-bucket-split must fail
        AMP_CHECK(run_shell("\"" + q_exe.string() + "\" -m \"" + src_gguf.string() +
                            "\" --dry-run --no-cal --allow-unweighted --moe-bucket-split 0.25abc > \"" +
                            log_b2.string() + "\" 2>&1") != 0,
                  "B2: malformed --moe-bucket-split must be rejected");
        // 2. Unsupported architecture (llama) must fail
        AMP_CHECK(run_shell("\"" + q_exe.string() + "\" -m \"" + src_gguf.string() +
                            "\" --dry-run --no-cal --allow-unweighted --moe-bucket-split 0.25 > \"" +
                            log_b2.string() + "\" 2>&1") != 0,
                  "B2: unsupported arch with --moe-bucket-split must be rejected");
        // 3. Combining --moe-bucket-split with AMP_WORKER must fail
        {
            const fs::path out_b2w = tmp_dir / "b2_worker_fail.gguf";
#if defined(_WIN32)
            _putenv_s("AMP_WORKER", "0/2");
#else
            setenv("AMP_WORKER", "0/2", 1);
#endif
            const int rc_bw = run_shell("\"" + q_exe.string() + "\" -m \"" + src_gguf.string() + "\" -o \"" +
                                        out_b2w.string() + "\" --no-cal --allow-unweighted --moe-bucket-split 0.25 > \"" +
                                        log_b2.string() + "\" 2>&1");
#if defined(_WIN32)
            _putenv_s("AMP_WORKER", "");
#else
            unsetenv("AMP_WORKER");
#endif
            AMP_CHECK(rc_bw != 0, "B2: --moe-bucket-split + AMP_WORKER must be rejected");
        }
        // 4. Synthetic qwen4exp MoE GGUF dry-run + full B2 encode (verifying KEEP collision fix + merged gate_up split)
        const fs::path moe_src = tmp_dir / "tiny_qwen4exp_src.gguf";
        const fs::path moe_out = tmp_dir / "tiny_qwen4exp_b2.gguf";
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
        const fs::path b2_work = tmp_dir / "b2_work";
        const std::string b2_base = "\"" + q_exe.string() + "\" -m \"" + moe_src.string() +
                                    "\" --work-dir \"" + b2_work.string() +
                                    "\" --bpw 3.5 --no-cal --allow-unweighted --quality fast --smoke-tokens 0 "
                                    "--moe-bucket-split 0.25 --moe-bucket-hot-type ait4_u2_512 --moe-bucket-cold-type ait2_u2_512" +
                                    (cpu_only ? " --cpu-only -t 8" : "");
        const int rc_dry = run_shell(b2_base + " --dry-run -v > \"" + log_b2.string() + "\" 2>&1");
        const std::string dry_out = read_all(log_b2);
        AMP_CHECK(rc_dry == 0 &&
                  dry_out.find("blk.0.ffn_gate_up_exps_hot.weight") != std::string::npos &&
                  dry_out.find("blk.0.ffn_gate_up_exps_cold.weight") != std::string::npos &&
                  dry_out.find("blk.0.ffn_exps_perm.weight") != std::string::npos,
                  "B2: --dry-run -v reports exact hot/cold/perm split inventory");

        // Run 1 with --keep-work saves .b2shard checkpoints; Run 2 resumes all B2 tensors identically!
        const int rc_enc = run_shell(b2_base + " --keep-work -o \"" + moe_out.string() + "\" > \"" + log_b2.string() + "\" 2>&1");
        AMP_CHECK(rc_enc == 0 && fs::exists(moe_out), "B2: qwen4exp split GGUF encode exits 0");

        const fs::path moe_out2 = tmp_dir / "tiny_qwen4exp_b2_resumed.gguf";
        const fs::path log_b2r  = tmp_dir / "run_b2_resume.log";
        const int rc_res = run_shell(b2_base + " -o \"" + moe_out2.string() + "\" > \"" + log_b2r.string() + "\" 2>&1");
        const std::string res_out = read_all(log_b2r);
        AMP_CHECK(rc_res == 0 && res_out.find("encoded=0 resumed=") != std::string::npos &&
                  read_all(moe_out) == read_all(moe_out2),
                  "B2/P1-7: .b2shard checkpoint resumes all split tensors byte-identically");

        // 5. Incomplete FFN preflight (missing ffn_down_exps) MUST be rejected before encoding (Astra P0-6)
        const fs::path bad_moe = tmp_dir / "tiny_qwen4exp_incomplete.gguf";
        {
            struct ggml_init_params bp = { 32u * 1024u * 1024u, nullptr, false };
            struct ggml_context * bctx = ggml_init(bp);
            ggml_tensor * te = ggml_new_tensor_2d(bctx, GGML_TYPE_F32, 512, 64); ggml_set_name(te, "token_embd.weight");
            ggml_tensor * gu = ggml_new_tensor_3d(bctx, GGML_TYPE_F32, 512, 128, 8); ggml_set_name(gu, "blk.0.ffn_gate_up_exps.weight");
            std::memset(te->data, 0, ggml_nbytes(te));
            std::memset(gu->data, 0, ggml_nbytes(gu));
            struct gguf_context * mgf = gguf_init_empty();
            gguf_set_val_str(mgf, "general.architecture", "qwen4exp");
            gguf_set_val_u32(mgf, "qwen4exp.block_count", 1u);
            gguf_add_tensor(mgf, te);
            gguf_add_tensor(mgf, gu);
            gguf_write_to_file(mgf, bad_moe.string().c_str(), false);
            gguf_free(mgf);
            ggml_free(bctx);
        }
        AMP_CHECK(run_shell("\"" + q_exe.string() + "\" -m \"" + bad_moe.string() +
                            "\" --dry-run --no-cal --allow-unweighted --moe-bucket-split 0.25 > \"" +
                            log_b2.string() + "\" 2>&1") != 0,
                  "B2/P0-6: incomplete FFN layout (missing down_exps) must fail preflight");

        struct ggml_context * bg_out = nullptr;
        struct gguf_init_params bgp = { true, &bg_out };
        struct gguf_context * bgf_out = gguf_init_from_file(moe_out.string().c_str(), bgp);
        AMP_CHECK(bgf_out && bg_out, "B2: emitted split GGUF opens cleanly");
        if (bgf_out && bg_out) {
            const ggml_tensor * gu_h = ggml_get_tensor(bg_out, "blk.0.ffn_gate_up_exps_hot.weight");
            const ggml_tensor * gu_c = ggml_get_tensor(bg_out, "blk.0.ffn_gate_up_exps_cold.weight");
            const ggml_tensor * dn_h = ggml_get_tensor(bg_out, "blk.0.ffn_down_exps_hot.weight");
            const ggml_tensor * dn_c = ggml_get_tensor(bg_out, "blk.0.ffn_down_exps_cold.weight");
            const ggml_tensor * perm = ggml_get_tensor(bg_out, "blk.0.ffn_exps_perm.weight");
            const ggml_tensor * mono = ggml_get_tensor(bg_out, "blk.0.ffn_gate_up_exps.weight");
            AMP_CHECK(mono == nullptr, "B2: monolithic tensor omitted when split");
            AMP_CHECK(gu_h && gu_h->type == GGML_TYPE_AIT4_U2_512 && gu_h->ne[2] == 2, "B2: gate_up hot bucket [512,128,2] AIT4_U2_512");
            AMP_CHECK(gu_c && gu_c->type == GGML_TYPE_AIT2_U2_512 && gu_c->ne[2] == 6, "B2: gate_up cold bucket [512,128,6] AIT2_U2_512");
            AMP_CHECK(dn_h && dn_h->type == GGML_TYPE_AIT4_U2_512 && dn_h->ne[2] == 2, "B2: down hot bucket [512,64,2] AIT4_U2_512");
            AMP_CHECK(dn_c && dn_c->type == GGML_TYPE_AIT2_U2_512 && dn_c->ne[2] == 6, "B2: down cold bucket [512,64,6] AIT2_U2_512");
            AMP_CHECK(perm && perm->type == GGML_TYPE_I16 && perm->ne[0] == 8, "B2: perm tensor I16[8]");
            gguf_free(bgf_out);
            ggml_free(bg_out);
        }
    }

    fs::remove_all(tmp_dir, ec);
    printf("  [PASS] test_quantize_e2e_cli (encode + resume + AMP_WORKER split + B2 split CLI + AIT format-2 metadata verified)\n");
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
    test_mckp_allocator_guardrails();
    test_fold_invariance_on_gguf();
    test_syrk_and_moe_math(cpu_only);
    test_quantize_e2e_cli(argv[0], cpu_only);

    if (g_failures == 0) {
        printf("=== ALL TESTS PASSED ===\n");
        return 0;
    }
    fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
    return 1;
}
