// Shared CLI fixtures for test-encfix-a / test-encfix-b: a tiny NemoChonk-shaped native MXFP4 model and a matching .ampcal
// (topology, raw-count groups, probes). Header only; every function is static inline.
#pragma once
#include "amp_cal_format.h"
#include "amp_portability.h"
#include "ggml.h"
#include "gguf.h"
#include <array>
#include <filesystem>
#include <string>
#include <vector>
namespace fx_fs = std::filesystem;
static uint32_t g_fx_rng = 4242u;
static inline uint32_t fx_rnd() { g_fx_rng = g_fx_rng * 1664525u + 1013904223u; return g_fx_rng >> 8; }
static inline void fx_make_native(const fx_fs::path & out, int salt, int64_t LAT, int64_t FF, int64_t NE, int64_t NL, int64_t n_mtp = 0) {   // n_mtp trailing NextN blocks (routed experts only), counted in block_count
    struct ggml_init_params ip = { 96u * 1024u * 1024u, nullptr, false };
    struct ggml_context * c = ggml_init(ip);
    struct gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "nemochonk");
    gguf_set_val_u32(g, "nemochonk.block_count", (uint32_t) (NL + n_mtp));
    if (n_mtp > 0) gguf_set_val_u32(g, "nemochonk.nextn_predict_layers", (uint32_t) n_mtp);
    gguf_set_val_u32(g, "nemochonk.attention.head_count_kv", 1u);
    gguf_set_val_u32(g, "nemochonk.attention.key_length", 256u);
    gguf_set_val_u32(g, "nemochonk.expert_count", (uint32_t) NE);
    auto f32 = [&](const char * name, int64_t k, int64_t m) {
        ggml_tensor * t = (m == 1) ? ggml_new_tensor_1d(c, GGML_TYPE_F32, k) : ggml_new_tensor_2d(c, GGML_TYPE_F32, k, m);
        ggml_set_name(t, name);
        float * d = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = (m == 1) ? 1.0f : ((float) (fx_rnd() % 2001) - 1000.0f) * 1e-4f;
        gguf_add_tensor(g, t);
    };
    f32("token_embd.weight", LAT, 64);
    f32("output_norm.weight", LAT, 1);
    f32("output.weight", LAT, 64);
    for (int64_t l = 0; l < NL + n_mtp; ++l) {
        if (l >= NL) { /* MTP block: routed experts only */ } else
        f32(("blk." + std::to_string(l) + ".attn_norm.weight").c_str(), LAT, 1);
        for (int kind = 1; kind <= 2; ++kind) {
            const int64_t K = kind == 1 ? LAT : FF, M = kind == 1 ? FF : LAT;
            ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_MXFP4, K, M, NE);
            ggml_set_name(t, ("blk." + std::to_string(l) + (kind == 1 ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight")).c_str());
            uint8_t * d = (uint8_t *) t->data;
            const size_t nblk = ggml_nbytes(t) / 17u;
            for (size_t b = 0; b < nblk; ++b) {
                d[b * 17] = (uint8_t) (121 + (int) (fx_rnd() % 8u));
                for (int j = 1; j <= 16; ++j) d[b * 17 + j] = (uint8_t) ((fx_rnd() + (uint32_t) salt) & 0xFF);
            }
            gguf_add_tensor(g, t);
        }
    }
    gguf_write_to_file(g, out.string().c_str(), false);
    gguf_free(g);
    ggml_free(c);
}

struct CalOpts { bool probes_all = true; bool drop_down_probe_l1 = false; bool skip_group_l1 = false; };

// Calibration for the native fixture: topology (up + down per layer), a skewed raw-count group per tensor, probes.
static inline bool fx_make_cal(const fx_fs::path & out, const fx_fs::path & model, const CalOpts & co, int64_t LAT, int64_t FF, int64_t NE, int64_t NL, uint64_t n_tokens_cal) {
    std::array<uint8_t, 32> msha{}; uint64_t msz = 0;
    if (!amp::fingerprint_gguf_header(model, msha, msz)) return false;
    amp::AmpCalMetadata meta;
    meta.arch = "nemochonk"; meta.model_file_size = msz; meta.model_sha256 = msha; meta.n_tokens_cal = n_tokens_cal; meta.n_chunks = 1; meta.n_layers = (uint32_t) NL;
    uint32_t gid = 0;
    std::vector<amp::AmpHessGroupData> groups;
    for (int64_t l = 0; l < NL; ++l) {
        for (int kind = 1; kind <= 2; ++kind) {
            amp::AmpTensorRecord tr;
            tr.name = "blk." + std::to_string(l) + (kind == 1 ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight");
            tr.ne[0] = kind == 1 ? LAT : FF; tr.ne[1] = kind == 1 ? FF : LAT; tr.ne[2] = NE; tr.ne[3] = 1;
            tr.layer_idx = (int32_t) l; tr.hess_group_id = gid; tr.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN; tr.is_moe_3d = 1;
            meta.topology.tensors.push_back(tr);
            if (!(co.skip_group_l1 && l == 1)) {
                amp::AmpHessGroupData g;
                g.group_id = gid; g.rep_name = tr.name; g.K = tr.ne[0]; g.n_experts = NE; g.kind = amp::AMP_HESS_DIAG_ONLY; g.shared_ntok = 512.0;
                g.diag_f64.assign((size_t) NE * (size_t) g.K, 1.5);
                g.expert_counts.resize((size_t) NE); g.raw_expert_counts.resize((size_t) NE);
                for (int64_t e = 0; e < NE; ++e) { g.raw_expert_counts[(size_t) e] = (uint64_t) (1000 / (1 + ((e * 7 + l * 3) % NE))); g.expert_counts[(size_t) e] = g.raw_expert_counts[(size_t) e] / 2 + 1; }
                groups.push_back(std::move(g));
            }
            if (co.probes_all && !(co.drop_down_probe_l1 && l == 1 && kind == 2)) {
                amp::AmpProbeRecord pr; pr.tensor_name = tr.name; pr.probe_rel_mse = 0.01; pr.delta_kld = 0.001 * (double) (l + 1) * (double) kind; pr.probe_tokens = 100; pr.layer_idx = (int32_t) l; pr.is_measured = 1;
                meta.probes.push_back(pr);
            }
            ++gid;
        }
    }
    amp::AmpCalWriter w; std::string err;
    if (!w.open(out.string(), meta, &err)) return false;
    for (const auto & g : groups) if (!w.write_hess_group(g, &err)) return false;
    return w.finalize(meta, &err);
}

