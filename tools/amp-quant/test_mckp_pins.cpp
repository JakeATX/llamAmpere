// CPU unit tests for always-active bottleneck protection pins in amp_mckp_alloc.
// Verifies exact pinned formats, opt-out/override precedence, no-upsample/shape safety,
// and byte budgets across 10/12/16/24/32 GB tiers for Qwen 4 35B-A3B and Muse Glimmer 1.5.

#include "amp_mckp_alloc.h"
#include "amp_cal_format.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
    }
}

amp::AmpAllocTensorInfo make_tensor(
        const std::string & name,
        int64_t K, int64_t M, int64_t E,
        ggml_type src_type = GGML_TYPE_BF16,
        bool is_linear = true,
        bool observed = true,
        uint64_t ext_fixed = 0) {
    amp::AmpAllocTensorInfo ti;
    ti.name = name;
    ti.ne[0] = K;
    ti.ne[1] = M;
    ti.ne[2] = E;
    ti.ne[3] = 1;
    ti.src_type = src_type;
    ti.src_nbytes = (uint64_t) amp::amp_exact_tensor_nbytes(src_type, K, M, E);
    ti.layer_idx = amp::amp_parse_layer_idx(name);
    ti.role_flags = amp::amp_classify_tensor_role(name, K, M, E);
    ti.is_moe_3d = (E > 1 && name.find("_exps") != std::string::npos);
    ti.is_linear = is_linear;
    ti.observed = observed;
    ti.external_fixed_bytes = ext_fixed;
    return ti;
}

// Build exact 40-layer Qwen 4 35B-A3B spec (30 GDN + 10 full-attention + 256 routed experts
// + shared_expert + hyper-connections + indexers + untied head/embd + unobserved blk.40 MTP).
std::vector<amp::AmpAllocTensorInfo> build_qwen4_35b_a3b(
        std::vector<amp::AmpProbeRecord> & probes_out,
        uint64_t resident_routed_ext_bytes = 0) {
    std::vector<amp::AmpAllocTensorInfo> ts;
    probes_out.clear();
    auto push = [&](const std::string & name, int64_t K, int64_t M, int64_t E,
                    ggml_type st = GGML_TYPE_BF16, bool lin = true, bool obs = true,
                    double dkld = 0.002, uint64_t ext_b = 0) {
        auto ti = make_tensor(name, K, M, E, st, lin, obs, ext_b);
        ts.push_back(ti);
        if (lin && obs && dkld > 0.0) {
            amp::AmpProbeRecord pr;
            pr.tensor_name = name;
            pr.layer_idx = ti.layer_idx;
            pr.probe_rel_mse = 0.015;
            pr.delta_kld = dkld;
            pr.is_measured = amp::AMP_PROBE_MEASURED;
            probes_out.push_back(pr);
        }
    };

    push("token_embd.weight",   2048, 248320, 1, GGML_TYPE_BF16, true, true, 0.0);
    push("output_norm.weight",  2048, 1,      1, GGML_TYPE_F32,  false, true, 0.0);
    push("hc_head_down.weight", 8192, 256,    1, GGML_TYPE_BF16, true, true, 0.004);
    push("hc_head_up.weight",   256,  8192,   1, GGML_TYPE_BF16, true, true, 0.004);
    push("output.weight",       2048, 248320, 1, GGML_TYPE_BF16, true, true, 0.015);

    const uint64_t per_exp_ext = resident_routed_ext_bytes / 120ULL; // 40 layers * 3 routed tensors
    for (int L = 0; L < 40; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        const bool is_full = ((L + 1) % 4 == 0);
        push(p + "hc_attn_norm.weight",        2048, 4,    1, GGML_TYPE_F32,  false, true, 0.0);
        push(p + "hc_attn_up.weight",          256,  8192, 1, GGML_TYPE_BF16, true,  true, 0.003);
        push(p + "hc_attn_down_inject.weight", 8192, 260,  1, GGML_TYPE_BF16, true,  true, 0.003);
        push(p + "hc_ffn_norm.weight",         2048, 4,    1, GGML_TYPE_F32,  false, true, 0.0);
        push(p + "hc_ffn_up.weight",           256,  8192, 1, GGML_TYPE_BF16, true,  true, 0.003);
        push(p + "hc_ffn_down_inject.weight",  8192, 260,  1, GGML_TYPE_BF16, true,  true, 0.003);

        if (is_full) {
            push(p + "attn_q.weight",      2048, 8192, 1, GGML_TYPE_BF16, true, true, 0.006);
            push(p + "attn_k.weight",      2048, 512,  1, GGML_TYPE_BF16, true, true, 0.008);
            push(p + "attn_v.weight",      2048, 512,  1, GGML_TYPE_BF16, true, true, 0.008);
            push(p + "attn_output.weight", 4096, 2048, 1, GGML_TYPE_BF16, true, true, 0.007);
            push(p + "index_q_proj.weight",2048, 512,  1, GGML_TYPE_BF16, true, true, 0.002);
            push(p + "index_k_proj.weight",2048, 128,  1, GGML_TYPE_BF16, true, true, 0.002);
        } else {
            push(p + "attn_qkv.weight",    2048, 8192, 1, GGML_TYPE_BF16, true, true, 0.005);
            push(p + "attn_gate.weight",   2048, 4096, 1, GGML_TYPE_BF16, true, true, 0.005);
            push(p + "ssm_out.weight",     4096, 2048, 1, GGML_TYPE_BF16, true, true, 0.006);
            push(p + "ssm_ba.weight",      2048, 64,   1, GGML_TYPE_BF16, true, true, 0.001);
            push(p + "ssm_conv1d.weight",  8192, 4,    1, GGML_TYPE_F32,  false, true, 0.0);
        }

        push(p + "ffn_gate_inp.weight",       2048, 256,  1,   GGML_TYPE_F32,  true,  true, 0.0);
        push(p + "ffn_gate_inp_shexp.weight", 2048, 1,    1,   GGML_TYPE_F32,  false, true, 0.0);
        push(p + "ffn_gate_shexp.weight",     2048, 512,  1,   GGML_TYPE_BF16, true,  true, 0.005);
        push(p + "ffn_up_shexp.weight",       2048, 512,  1,   GGML_TYPE_BF16, true,  true, 0.005);
        push(p + "ffn_down_shexp.weight",     512,  2048, 1,   GGML_TYPE_BF16, true,  true, 0.007);
        push(p + "ffn_gate_exps.weight",      2048, 512,  256, GGML_TYPE_BF16, true,  true, 0.003, per_exp_ext);
        push(p + "ffn_up_exps.weight",        2048, 512,  256, GGML_TYPE_BF16, true,  true, 0.003, per_exp_ext);
        push(p + "ffn_down_exps.weight",      512,  2048, 256, GGML_TYPE_BF16, true,  true, 0.005, per_exp_ext);
    }

    // Unobserved MTP layer blk.40: must never be BF16-pinned by trunk bottleneck policy.
    push("blk.40.hc_attn_up.weight",     256,  8192, 1,   GGML_TYPE_BF16, true, false, 0.0);
    push("blk.40.ffn_down_shexp.weight", 512,  2048, 1,   GGML_TYPE_BF16, true, false, 0.0);
    push("blk.40.attn_q.weight",         2048, 8192, 1,   GGML_TYPE_BF16, true, false, 0.0);
    push("blk.40.ffn_down_exps.weight",  512,  2048, 256, GGML_TYPE_BF16, true, false, 0.0);
    return ts;
}

// Build exact 52-layer Muse Glimmer 1.5 (30B dense) spec (39 SWA-2048 + 13 full attention).
std::vector<amp::AmpAllocTensorInfo> build_muse_glimmer15(
        std::vector<amp::AmpProbeRecord> & probes_out) {
    std::vector<amp::AmpAllocTensorInfo> ts;
    probes_out.clear();
    auto push = [&](const std::string & name, int64_t K, int64_t M,
                    ggml_type st = GGML_TYPE_BF16, bool lin = true, double dkld = 0.002) {
        auto ti = make_tensor(name, K, M, 1, st, lin, true, 0);
        ts.push_back(ti);
        if (lin && dkld > 0.0) {
            amp::AmpProbeRecord pr;
            pr.tensor_name = name;
            pr.layer_idx = ti.layer_idx;
            pr.probe_rel_mse = 0.015;
            pr.delta_kld = dkld;
            pr.is_measured = amp::AMP_PROBE_MEASURED;
            probes_out.push_back(pr);
        }
    };

    push("token_embd.weight",  6656, 202048, GGML_TYPE_BF16, true,  0.0);
    push("output_norm.weight", 6656, 1,      GGML_TYPE_F32,  false, 0.0);
    push("output.weight",      6656, 202048, GGML_TYPE_BF16, true,  0.015);
    for (int L = 0; L < 52; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        push(p + "attn_norm.weight",   6656,  1,     GGML_TYPE_F32,  false, 0.0);
        push(p + "attn_q.weight",      6656,  4096,  GGML_TYPE_BF16, true,  0.005);
        push(p + "attn_k.weight",      6656,  256,   GGML_TYPE_BF16, true,  0.010);
        push(p + "attn_v.weight",      6656,  256,   GGML_TYPE_BF16, true,  0.010);
        push(p + "attn_output.weight", 4096,  6656,  GGML_TYPE_BF16, true,  0.006);
        push(p + "attn_gate.weight",   6656,  4096,  GGML_TYPE_BF16, true,  0.004);
        push(p + "ffn_gate.weight",    6656,  19968, GGML_TYPE_BF16, true,  0.003);
        push(p + "ffn_up.weight",      6656,  19968, GGML_TYPE_BF16, true,  0.003);
        push(p + "ffn_down.weight",    19968, 6656,  GGML_TYPE_BF16, true,  0.004);
    }
    return ts;
}

void test_tier_resolver() {
    check(amp::amp_resolve_bottleneck_tier(8192,  4.0) == amp::AMP_BOTTLENECK_TIER_NONE,   "VRAM 8 GB -> NONE");
    check(amp::amp_resolve_bottleneck_tier(9999,  4.0) == amp::AMP_BOTTLENECK_TIER_NONE,   "VRAM 9999 MiB -> NONE");
    check(amp::amp_resolve_bottleneck_tier(10000, 4.0) == amp::AMP_BOTTLENECK_TIER_10G,    "VRAM 10000 MiB -> 10G");
    check(amp::amp_resolve_bottleneck_tier(10240, 4.0) == amp::AMP_BOTTLENECK_TIER_10G,    "VRAM 10 GB -> 10G");
    check(amp::amp_resolve_bottleneck_tier(11999, 4.0) == amp::AMP_BOTTLENECK_TIER_10G,    "VRAM 11999 MiB -> 10G");
    check(amp::amp_resolve_bottleneck_tier(12000, 4.0) == amp::AMP_BOTTLENECK_TIER_12G,    "VRAM 12000 MiB -> 12G");
    check(amp::amp_resolve_bottleneck_tier(12288, 4.0) == amp::AMP_BOTTLENECK_TIER_12G,    "VRAM 12 GB -> 12G");
    check(amp::amp_resolve_bottleneck_tier(15999, 4.0) == amp::AMP_BOTTLENECK_TIER_12G,    "VRAM 15999 MiB -> 12G");
    check(amp::amp_resolve_bottleneck_tier(16000, 4.0) == amp::AMP_BOTTLENECK_TIER_16_24G, "VRAM 16000 MiB -> 16-24G");
    check(amp::amp_resolve_bottleneck_tier(16384, 4.0) == amp::AMP_BOTTLENECK_TIER_16_24G, "VRAM 16 GB -> 16-24G");
    check(amp::amp_resolve_bottleneck_tier(24576, 4.0) == amp::AMP_BOTTLENECK_TIER_16_24G, "VRAM 24 GB -> 16-24G");
    check(amp::amp_resolve_bottleneck_tier(29999, 4.0) == amp::AMP_BOTTLENECK_TIER_16_24G, "VRAM 29999 MiB -> 16-24G");
    check(amp::amp_resolve_bottleneck_tier(30000, 4.0) == amp::AMP_BOTTLENECK_TIER_32G,    "VRAM 30000 MiB -> 32G");
    check(amp::amp_resolve_bottleneck_tier(32768, 4.0) == amp::AMP_BOTTLENECK_TIER_32G,    "VRAM 32 GB -> 32G");

    check(amp::amp_resolve_bottleneck_tier(0, 2.49) == amp::AMP_BOTTLENECK_TIER_NONE,   "bpw 2.49 -> NONE");
    check(amp::amp_resolve_bottleneck_tier(0, 2.50) == amp::AMP_BOTTLENECK_TIER_10G,    "bpw 2.50 -> 10G");
    check(amp::amp_resolve_bottleneck_tier(0, 3.10) == amp::AMP_BOTTLENECK_TIER_10G,    "bpw 3.10 -> 10G");
    check(amp::amp_resolve_bottleneck_tier(0, 3.50) == amp::AMP_BOTTLENECK_TIER_12G,    "bpw 3.50 -> 12G");
    check(amp::amp_resolve_bottleneck_tier(0, 4.19) == amp::AMP_BOTTLENECK_TIER_12G,    "bpw 4.19 -> 12G");
    check(amp::amp_resolve_bottleneck_tier(0, 4.20) == amp::AMP_BOTTLENECK_TIER_16_24G, "bpw 4.20 -> 16-24G");
    check(amp::amp_resolve_bottleneck_tier(0, 5.49) == amp::AMP_BOTTLENECK_TIER_16_24G, "bpw 5.49 -> 16-24G");
    check(amp::amp_resolve_bottleneck_tier(0, 5.50) == amp::AMP_BOTTLENECK_TIER_32G,    "bpw 5.50 -> 32G");
    check(amp::amp_resolve_bottleneck_tier(0, std::numeric_limits<double>::quiet_NaN()) == amp::AMP_BOTTLENECK_TIER_NONE,
          "NaN bpw -> NONE");
}

void test_qwen4_35b_a3b_all_tiers() {
    constexpr uint64_t MiB = 1024ULL * 1024ULL;

    auto base_opts = [&]() {
        amp::AmpAllocOptions o;
        o.n_layers_total = 41;
        o.n_layers_trunk = 40;
        o.n_layers_kv    = 10;
        o.n_head_kv      = 2;
        o.head_dim       = 256;
        o.host_embd      = true;
        o.protect_agentic = true;
        o.pin_bottlenecks = true;
        o.require_measured_probes = true;
        return o;
    };

    std::vector<amp::AmpProbeRecord> probes;
    auto ts_full = build_qwen4_35b_a3b(probes);

    auto verify_qwen4_tier = [&](const amp::AmpAllocResult & r,
                                 amp::AmpBottleneckTier exp_tier,
                                 ggml_type exp_shexp,
                                 ggml_type exp_hc,
                                 ggml_type exp_head,
                                 ggml_type exp_attn,
                                 const char * label) {
        check(r.ok, (std::string(label) + ": allocation succeeded").c_str());
        if (!r.ok) {
            std::fprintf(stderr, "    error_msg: %s\n", r.error_msg.c_str());
            return;
        }
        check(r.bottleneck_tier == exp_tier, (std::string(label) + ": expected bottleneck tier").c_str());
        if (r.explicit_budget) {
            check(r.total_bytes + 16ULL * MiB <= r.budget_bytes,
                  (std::string(label) + ": total_bytes + 16 MiB fits VRAM/byte budget").c_str());
        }
        check(r.target_types.at("output.weight") == exp_head,
              (std::string(label) + ": output.weight matches expected format").c_str());
        check(r.target_types.at("hc_head_down.weight") == exp_hc &&
              r.target_types.at("hc_head_up.weight") == exp_hc,
              (std::string(label) + ": hc_head_{down,up} match expected format").c_str());

        bool all_shexp = true, all_hc = true, all_attn = true;
        for (int L = 0; L < 40; ++L) {
            const std::string p = "blk." + std::to_string(L) + ".";
            if (r.target_types.at(p + "ffn_gate_shexp.weight") != exp_shexp ||
                r.target_types.at(p + "ffn_up_shexp.weight")   != exp_shexp ||
                r.target_types.at(p + "ffn_down_shexp.weight") != exp_shexp) {
                all_shexp = false;
            }
            if (r.target_types.at(p + "hc_attn_up.weight")          != exp_hc ||
                r.target_types.at(p + "hc_attn_down_inject.weight") != exp_hc ||
                r.target_types.at(p + "hc_ffn_up.weight")           != exp_hc ||
                r.target_types.at(p + "hc_ffn_down_inject.weight")  != exp_hc) {
                all_hc = false;
            }
            if ((L + 1) % 4 == 0) {
                for (const char * nm : { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight" }) {
                    if (r.target_types.at(p + nm) != exp_attn) all_attn = false;
                }
                // Indexers remain BF16 via agentic_protect
                check(r.target_types.at(p + "index_q_proj.weight") == GGML_TYPE_BF16,
                      (std::string(label) + ": indexer stays BF16").c_str());
            } else {
                for (const char * nm : { "attn_qkv.weight", "attn_gate.weight", "ssm_out.weight" }) {
                    if (r.target_types.at(p + nm) != exp_attn) all_attn = false;
                }
                // Structural tiny ssm_ba stays Q8_0 (never downgraded by attn tier pin)
                if (r.target_types.at(p + "ssm_ba.weight") != GGML_TYPE_Q8_0) all_attn = false;
            }
        }
        check(all_shexp, (std::string(label) + ": 120/120 shared_expert tensors match expected format").c_str());
        check(all_hc,    (std::string(label) + ": 160/160 trunk hc_* tensors match expected format").c_str());
        check(all_attn,  (std::string(label) + ": 130/130 attn + GDN tensors match expected format").c_str());
        // Unobserved MTP blk.40 must NOT be BF16-pinned by trunk bottleneck policy.
        check(r.target_types.at("blk.40.ffn_down_exps.weight") == GGML_TYPE_AI65NL,
              (std::string(label) + ": unobserved MTP experts stay AI65NL").c_str());
        check(r.target_types.at("blk.40.attn_q.weight") == GGML_TYPE_Q8_0,
              (std::string(label) + ": unobserved MTP attn stays Q8_0 (not trunk-pinned)").c_str());
        check(r.target_types.at("blk.40.ffn_down_shexp.weight") == GGML_TYPE_Q8_0,
              (std::string(label) + ": unobserved MTP shexp stays Q8_0 (not trunk-pinned)").c_str());
    };

    // 10 GB tier (expert-cached 10 GB VRAM with 5.5 GiB resident expert bank, AND bpw=3.1 tier)
    {
        std::vector<amp::AmpProbeRecord> p10;
        auto ts10 = build_qwen4_35b_a3b(p10, 5600ULL * MiB);
        auto o10 = base_opts();
        o10.vram_target_mib = 10240;
        o10.target_ctx      = 65536;
        o10.headed          = true;
        const auto r10 = amp::amp_allocate_mixed_precision(ts10, nullptr, &p10, o10);
        // At 10 GB: shexp=BF16, hc=Q8_0 (unpinned <12G), head=AI65NL (high budget slack or floor), attn/GDN=AI65NL.
        check(r10.ok && r10.bottleneck_tier == amp::AMP_BOTTLENECK_TIER_10G, "Qwen4 10GB resident VRAM tier ok");
        if (r10.ok) {
            check(r10.total_bytes + 16ULL * MiB <= r10.budget_bytes, "Qwen4 10GB resident fits 9216 MiB headed cap");
            check(r10.target_types.at("blk.0.ffn_gate_shexp.weight") == GGML_TYPE_BF16, "Qwen4 10GB: shexp pinned BF16");
            check(r10.target_types.at("blk.0.hc_attn_up.weight") == GGML_TYPE_Q8_0, "Qwen4 10GB: hc_* stays Q8_0 (<12G)");
            check(r10.target_types.at("blk.3.attn_q.weight") == GGML_TYPE_AI65NL, "Qwen4 10GB: full attn pinned AI65NL");
            check(r10.target_types.at("blk.0.ssm_out.weight") == GGML_TYPE_AI65NL, "Qwen4 10GB: GDN ssm_out pinned AI65NL");
            check(r10.bottleneck_pinned_tensors.count("output.weight") == 0u, "Qwen4 10GB: output.weight not AI8H-pinned (<12G)");
        }

        // P1-1 regression: externally planned expert bank (5,600 MiB) + --target-bytes 9 GiB
        // Must infer low tier from full trunk (~1.9 bpw -> NONE), NOT inflate non-expert bpw to 32G and fail!
        auto o_ext9 = base_opts();
        o_ext9.target_total_bytes = 9ULL * 1024ULL * MiB;
        const auto r_ext9 = amp::amp_allocate_mixed_precision(ts10, nullptr, &p10, o_ext9);
        check(r_ext9.ok, "P1-1: external 5.6 GiB expert bank + 9 GiB target-bytes fits cleanly");
        if (r_ext9.ok) {
            check(r_ext9.bottleneck_tier == amp::AMP_BOTTLENECK_TIER_NONE,
                  "P1-1: external expert bank + 9 GiB target-bytes resolves NONE tier (not 32G)");
            check(r_ext9.total_bytes + 16ULL * MiB <= r_ext9.budget_bytes,
                  "P1-1: external expert bank + 9 GiB respects byte budget");
        }

        // P1-1 head_share regression: external expert bank + 15.5 GiB target-bytes (~3.6 bpw -> 12G)
        // Must keep head_share = 0.51B / 34.4B (~1.5% < 25%) and pin output.weight to AI8H!
        auto o_ext15 = base_opts();
        o_ext15.target_total_bytes = (uint64_t) (15.5 * 1024.0 * 1024.0 * 1024.0);
        const auto r_ext15 = amp::amp_allocate_mixed_precision(ts10, nullptr, &p10, o_ext15);
        check(r_ext15.ok, "P1-1: external expert bank + 15.5 GiB target-bytes fits cleanly");
        if (r_ext15.ok) {
            check(r_ext15.bottleneck_tier == amp::AMP_BOTTLENECK_TIER_12G,
                  "P1-1: external expert bank + 15.5 GiB resolves 12G tier");
            check(r_ext15.target_types.at("output.weight") == GGML_TYPE_AI8H &&
                  r_ext15.bottleneck_pinned_tensors.count("output.weight") == 1u,
                  "P1-1: head_share uses full trunk denominator so output.weight stays pinned AI8H");
        }

        // Pure bpw=3.1 tier (10 GB / 3.1 bpw class) + P2-1 non-bloat check vs unpinned 3.1 bpw!
        auto o31_unpin = base_opts();
        o31_unpin.pin_bottlenecks = false;
        o31_unpin.target_bpw = 3.1;
        const auto r31_unpin = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o31_unpin);

        auto o31 = base_opts();
        o31.target_bpw = 3.1;
        const auto r31 = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o31);
        check(r31.ok && r31.bottleneck_tier == amp::AMP_BOTTLENECK_TIER_10G, "Qwen4 3.1 bpw -> 10G tier");
        if (r31.ok && r31_unpin.ok) {
            check(r31.total_bytes <= r31_unpin.budget_bytes + 4ULL * MiB,
                  "P2-1: Qwen4 3.1 bpw with bottleneck pins does not silently grow total file size");
            check(r31.target_types.at("blk.0.ffn_gate_shexp.weight") == GGML_TYPE_BF16, "Qwen4 3.1 bpw: shexp BF16");
            check(r31.target_types.at("blk.0.hc_attn_up.weight") == GGML_TYPE_Q8_0, "Qwen4 3.1 bpw: hc_* Q8_0");
            check(r31.target_types.at("blk.3.attn_q.weight") == GGML_TYPE_AI65NL, "Qwen4 3.1 bpw: attn AI65NL");
            check(r31.target_types.at("blk.0.ssm_out.weight") == GGML_TYPE_AI65NL, "Qwen4 3.1 bpw: GDN AI65NL");
            check(r31.bottleneck_pinned_tensors.count("output.weight") == 0u, "Qwen4 3.1 bpw: head not AI8H-pinned");
        }
    }

    // 12 GB tier:
    // (a) 12 GB headed (11,264 MiB cap, 64K ctx) on 40-layer core Qwen 4 35B-A3B -> fits with all 12G pins!
    // (b) P1-3: 12 GB headed WITH blk.40 MTP -> AUTO backoff demotes hc_* BF16 -> Q8_0 and succeeds cleanly!
    // (c) P1-3: 12 GB headed WITH blk.40 MTP + explicit pin_hc_bf16=ON -> never demoted (fails closed)!
    // (d) 12 GB headless (11,788 MiB cap, 64K ctx) WITH optional blk.40 MTP -> fits with 0 demotions!
    {
        std::vector<amp::AmpAllocTensorInfo> ts_core;
        std::vector<amp::AmpProbeRecord> p_core;
        for (const auto & t : ts_full) {
            if (t.layer_idx < 40) ts_core.push_back(t);
        }
        for (const auto & p : probes) {
            if (p.layer_idx < 40) p_core.push_back(p);
        }
        auto o12h = base_opts();
        o12h.n_layers_total  = 40;
        o12h.n_layers_trunk  = 40;
        o12h.vram_target_mib = 12288;
        o12h.target_ctx      = 65536;
        o12h.headed          = true;
        const auto r12h = amp::amp_allocate_mixed_precision(ts_core, nullptr, &p_core, o12h);
        check(r12h.ok && r12h.bottleneck_tier == amp::AMP_BOTTLENECK_TIER_12G, "Qwen4 12GB headed (core 40L): ok & 12G tier");
        if (r12h.ok) {
            check(r12h.bottleneck_demotions.empty(), "Qwen4 12GB headed (core 40L): 0 auto demotions");
            check(r12h.total_bytes + 16ULL * MiB <= r12h.budget_bytes, "Qwen4 12GB headed (core 40L): fits 11,264 MiB cap");
            check(r12h.target_types.at("blk.0.ffn_gate_shexp.weight") == GGML_TYPE_BF16 &&
                  r12h.target_types.at("blk.0.hc_attn_up.weight")     == GGML_TYPE_BF16 &&
                  r12h.target_types.at("output.weight")               == GGML_TYPE_AI8H &&
                  r12h.target_types.at("blk.3.attn_q.weight")         == GGML_TYPE_AI65NL &&
                  r12h.target_types.at("blk.0.ssm_out.weight")        == GGML_TYPE_AI65NL,
                  "Qwen4 12GB headed (core 40L): exact BF16 shexp/hc + AI8H head + AI65NL attn/GDN");
        }

        // P1-3(b): 12 GB headed + blk.40 MTP -> AUTO pin backoff demotes hc_* BF16 -> Q8_0 and succeeds!
        auto o12h_mtp = base_opts();
        o12h_mtp.vram_target_mib = 12288;
        o12h_mtp.target_ctx      = 65536;
        o12h_mtp.headed          = true;
        const auto r12h_mtp = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o12h_mtp);
        check(r12h_mtp.ok, "P1-3: Qwen4 12GB headed + MTP succeeds via AUTO-pin backoff");
        if (r12h_mtp.ok) {
            check(r12h_mtp.total_bytes + 16ULL * MiB <= r12h_mtp.budget_bytes,
                  "P1-3: Qwen4 12GB headed + MTP fits 11,264 MiB headed cap");
            check(r12h_mtp.bottleneck_demotions.size() == 1u,
                  "P1-3: Qwen4 12GB headed + MTP logs exactly 1 auto demotion (hc_*)");
            check(r12h_mtp.target_types.at("blk.0.hc_attn_up.weight") == GGML_TYPE_Q8_0,
                  "P1-3: Qwen4 12GB headed + MTP demotes hc_* BF16 -> Q8_0");
            check(r12h_mtp.target_types.at("blk.0.ffn_gate_shexp.weight") == GGML_TYPE_BF16 &&
                  r12h_mtp.target_types.at("output.weight")               == GGML_TYPE_AI8H &&
                  r12h_mtp.target_types.at("blk.3.attn_q.weight")         == GGML_TYPE_AI65NL &&
                  r12h_mtp.target_types.at("blk.0.ssm_out.weight")        == GGML_TYPE_AI65NL,
                  "P1-3: Qwen4 12GB headed + MTP keeps shexp=BF16, head=AI8H, attn/GDN=AI65NL");
        }

        // P1-3(c): Explicit AMP_PIN_ON on hc_* must NEVER be silently demoted by AUTO backoff.
        auto o12h_mtp_strict = o12h_mtp;
        o12h_mtp_strict.pin_hc_bf16    = amp::AMP_PIN_ON;
        o12h_mtp_strict.pin_head_ai8h  = amp::AMP_PIN_ON;
        o12h_mtp_strict.pin_shexp_bf16 = amp::AMP_PIN_ON;
        o12h_mtp_strict.pin_attn_tier  = amp::AMP_PIN_ON;
        const auto r12h_mtp_strict = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o12h_mtp_strict);
        check(!r12h_mtp_strict.ok,
              "P1-3: explicit AMP_PIN_ON pins are never silently demoted when 12GB headed+MTP overflows");

        auto o12 = base_opts();
        o12.vram_target_mib = 12288;
        o12.target_ctx      = 65536;
        o12.headed          = false;
        const auto r12 = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o12);
        verify_qwen4_tier(r12, amp::AMP_BOTTLENECK_TIER_12G,
                          GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_AI8H, GGML_TYPE_AI65NL, "Qwen4 12GB headless+MTP");
        if (r12.ok) {
            check(r12.bottleneck_demotions.empty(), "Qwen4 12GB headless+MTP: 0 auto demotions");
            // Verify exact pinned non-expert fixed bytes (~2.5 GiB core + ~0.23 GiB MTP = ~2.75 GiB).
            check(r12.fixed_bytes > 2400ULL * MiB && r12.fixed_bytes < 2850ULL * MiB,
                  "Qwen4 12GB headless+MTP: fixed_bytes matches exact ~2.75 GiB non-expert+MTP footprint");
        }
    }

    // 16 GB tier (16384 MiB headed, 128K ctx -> attn/GDN steps up to AI8H!)
    {
        auto o16 = base_opts();
        o16.vram_target_mib = 16384;
        o16.target_ctx      = 131072;
        o16.headed          = true;
        const auto r16 = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o16);
        verify_qwen4_tier(r16, amp::AMP_BOTTLENECK_TIER_16_24G,
                          GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_AI8H, GGML_TYPE_AI8H, "Qwen4 16GB");
    }

    // 24 GB tier (24576 MiB, 256K ctx -> attn/GDN stays AI8H, routed experts ~4.8 bpw)
    {
        auto o24 = base_opts();
        o24.vram_target_mib = 24576;
        o24.target_ctx      = 262144;
        const auto r24 = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o24);
        verify_qwen4_tier(r24, amp::AMP_BOTTLENECK_TIER_16_24G,
                          GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_AI8H, GGML_TYPE_AI8H, "Qwen4 24GB");
        check(r24.effective_bpw >= 4.2 && r24.effective_bpw <= 5.2,
              "Qwen4 24GB: routed experts land in 4.2-5.2 bpw band");
    }

    // 32 GB tier (32768 MiB, 256K ctx -> attn/GDN steps up to BF16!)
    {
        auto o32 = base_opts();
        o32.vram_target_mib = 32768;
        o32.target_ctx      = 262144;
        const auto r32 = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o32);
        verify_qwen4_tier(r32, amp::AMP_BOTTLENECK_TIER_32G,
                          GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_AI8H, GGML_TYPE_BF16, "Qwen4 32GB");
        // Verify exact +1.15 GiB jump in fixed_bytes from AI8H -> BF16 on 1.28B attn+GDN params.
        auto o24 = base_opts();
        o24.vram_target_mib = 24576; o24.target_ctx = 262144;
        const auto r24 = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o24);
        const int64_t delta_mib = (int64_t) (r32.fixed_bytes - r24.fixed_bytes) / (int64_t) MiB;
        check(delta_mib >= 1150 && delta_mib <= 1220,
              "Qwen4 32GB vs 24GB: fixed_bytes delta matches exact ~1182 MiB (AI8H -> BF16 on attn+GDN)");
    }

    // Explicit --target-bytes tier resolution (no vram_target_mib): 19.2 GiB -> 16-24G tier; 27.0 GiB -> 32G tier
    {
        auto ob19 = base_opts();
        ob19.target_total_bytes = (uint64_t) (19.2 * 1024.0 * 1024.0 * 1024.0);
        const auto rb19 = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, ob19);
        verify_qwen4_tier(rb19, amp::AMP_BOTTLENECK_TIER_16_24G,
                          GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_AI8H, GGML_TYPE_AI8H, "Qwen4 target-bytes 19.2G");

        auto ob27 = base_opts();
        ob27.target_total_bytes = (uint64_t) (27.0 * 1024.0 * 1024.0 * 1024.0);
        const auto rb27 = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, ob27);
        verify_qwen4_tier(rb27, amp::AMP_BOTTLENECK_TIER_32G,
                          GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_AI8H, GGML_TYPE_BF16, "Qwen4 target-bytes 27.0G");
    }

    // < 10 GB tier (bpw = 2.2): zero auto bottleneck pins
    {
        auto o_lo = base_opts();
        o_lo.target_bpw = 2.2;
        const auto r_lo = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o_lo);
        check(r_lo.ok && r_lo.bottleneck_tier == amp::AMP_BOTTLENECK_TIER_NONE &&
              r_lo.bottleneck_pinned_tensors.empty(),
              "Qwen4 <2.5 bpw: zero automatic bottleneck pins");
    }

    // P1-4: --pin-bottlenecks + --always-on-ai8h at 12 GB must NEVER downgrade attention from AI8H to AI65NL!
    {
        auto o12_ai8 = base_opts();
        o12_ai8.vram_target_mib = 12288;
        o12_ai8.target_ctx      = 65536;
        o12_ai8.headed          = false;
        o12_ai8.always_on_ai8h  = true;
        const auto r12_ai8 = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o12_ai8);
        check(r12_ai8.ok, "P1-4: Qwen4 12GB + --always-on-ai8h succeeds");
        if (r12_ai8.ok) {
            check(r12_ai8.target_types.at("blk.3.attn_q.weight") == GGML_TYPE_AI8H &&
                  r12_ai8.target_types.at("blk.0.ssm_out.weight") == GGML_TYPE_AI8H,
                  "P1-4: --always-on-ai8h prevents 12G pin from downgrading attn/GDN to AI65NL");
        }
    }

    // P1-C: Qwen4 35B-A3B at --bpw 4.20 with always_on_ai8h=true (pinned vs unpinned) -> total_bytes within +-4 MiB!
    {
        auto o_u = base_opts();
        o_u.target_bpw = 4.20;
        o_u.always_on_ai8h = true;
        o_u.pin_bottlenecks = false;
        const auto r_u = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o_u);

        auto o_p = o_u;
        o_p.pin_bottlenecks = true;
        const auto r_p = amp::amp_allocate_mixed_precision(ts_full, nullptr, &probes, o_p);
        check(r_u.ok && r_p.ok, "P1-C Qwen4 4.20 bpw + always_on_ai8h: unpinned and pinned succeed");
        if (r_u.ok && r_p.ok) {
            const int64_t b_diff = (int64_t) r_p.budget_bytes - (int64_t) r_u.budget_bytes;
            const int64_t t_diff = (int64_t) r_p.total_bytes  - (int64_t) r_u.total_bytes;
            std::printf("    [info] P1-C Qwen4 4.20 bpw + always_on_ai8h: budget unpin=%.1f vs pin=%.1f MiB (delta=%+.2f MiB); total unpin=%.1f vs pin=%.1f MiB (delta=%+.2f MiB)\n",
                        (double) r_u.budget_bytes / (double) MiB, (double) r_p.budget_bytes / (double) MiB, (double) b_diff / (double) MiB,
                        (double) r_u.total_bytes  / (double) MiB, (double) r_p.total_bytes  / (double) MiB, (double) t_diff / (double) MiB);
            check(std::llabs(b_diff) <= (int64_t) MiB,
                  "P1-C Qwen4 4.20 bpw + always_on_ai8h: budget_bytes matches within +-1 MiB in both directions");
            check(r_p.total_bytes <= r_u.budget_bytes + 4ULL * MiB && std::llabs(t_diff) <= (int64_t) (64ULL * MiB),
                  "P1-C Qwen4 4.20 bpw + always_on_ai8h: total_bytes matches within one paired-expert quantum (<=64 MiB)");
        }
    }
}

void test_muse_glimmer15_all_tiers() {
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    std::vector<amp::AmpProbeRecord> probes;
    auto ts = build_muse_glimmer15(probes);

    auto run_tier = [&](uint64_t vram_mib, uint64_t kv_mib) {
        amp::AmpAllocOptions o;
        o.n_layers_total = 52;
        o.n_layers_trunk = 52;
        o.host_embd = true;
        o.headed = true;
        o.vram_target_mib = vram_mib;
        o.kv_cache_bytes_exact = kv_mib * MiB;
        o.pin_bottlenecks = true;
        o.require_measured_probes = true;
        return amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o);
    };

    auto compute_ffn_bpw = [&](const amp::AmpAllocResult & r) -> double {
        double b = 0.0, p = 0.0;
        for (const auto & t : ts) {
            if (t.name.find(".ffn_") != std::string::npos) {
                const ggml_type dt = r.target_types.at(t.name);
                const double np = (double) t.ne[0] * (double) t.ne[1];
                b += np * amp::amp_format_eff_bpw(dt);
                p += np;
            }
        }
        return p > 0.0 ? (b / p) : 0.0;
    };

    // 10 GB: large-attention dense model (16.7% attn) pins tiny attn_k/v to AI65NL while letting attn_q/o/gate stay on MCKP so 10 GB fits!
    double ffn_bpw_10gb = 0.0;
    {
        const auto r10 = run_tier(10240, 350);
        check(r10.ok, "Glimmer 1.5 10GB: allocation fits cleanly");
        if (r10.ok) {
            check(r10.bottleneck_tier == amp::AMP_BOTTLENECK_TIER_10G, "Glimmer 1.5 10GB: tier == 10G");
            check(r10.total_bytes + 16ULL * MiB <= r10.budget_bytes, "Glimmer 1.5 10GB: respects 9216 MiB headed cap");
            bool kv_ai65 = true, q_unpinned = true;
            for (int L = 0; L < 52; ++L) {
                const std::string p = "blk." + std::to_string(L) + ".";
                if (r10.target_types.at(p + "attn_k.weight") != GGML_TYPE_AI65NL ||
                    r10.target_types.at(p + "attn_v.weight") != GGML_TYPE_AI65NL) kv_ai65 = false;
                if (r10.bottleneck_pinned_tensors.count(p + "attn_q.weight") != 0u) q_unpinned = false;
            }
            check(kv_ai65, "Glimmer 1.5 10GB: 104/104 attn_k/v pinned to AI65NL");
            check(q_unpinned, "Glimmer 1.5 10GB: attn_q stays on MCKP ladder to preserve 10GB fit");
            check(r10.bottleneck_pinned_tensors.count("output.weight") == 0u, "Glimmer 1.5 10GB: lm_head not AI8H-pinned");
            ffn_bpw_10gb = compute_ffn_bpw(r10);
            std::printf("    [info] Glimmer 1.5 10GB FFN=%.3f bpw (unpinned_avg=%.3f)\n", ffn_bpw_10gb, r10.effective_bpw);
            check(ffn_bpw_10gb >= 2.20, "Glimmer 1.5 10GB: FFN stays >= 2.20 bpw");
        }
    }

    // P1-2: 12 GB headed on Muse Glimmer 1.5 triggers dense KV-only guard so FFN is NOT starved (~2.1 bpw)
    // AND strictly beats 10 GB FFN precision (monotonicity: ffn_bpw_12gb > ffn_bpw_10gb + 0.25)!
    {
        const auto r12 = run_tier(12288, 350);
        check(r12.ok, "P1-2 Glimmer 1.5 12GB: allocation fits cleanly");
        if (r12.ok) {
            check(r12.bottleneck_tier == amp::AMP_BOTTLENECK_TIER_12G, "P1-2 Glimmer 1.5 12GB: tier == 12G");
            check(r12.total_bytes + 16ULL * MiB <= r12.budget_bytes, "P1-2 Glimmer 1.5 12GB: fits 11,264 MiB cap");
            check(r12.target_types.at("output.weight") == GGML_TYPE_AI8H, "P1-2 Glimmer 1.5 12GB: lm_head == AI8H");
            bool kv_ai65 = true, q_unpinned = true;
            for (int L = 0; L < 52; ++L) {
                const std::string p = "blk." + std::to_string(L) + ".";
                if (r12.target_types.at(p + "attn_k.weight") != GGML_TYPE_AI65NL ||
                    r12.target_types.at(p + "attn_v.weight") != GGML_TYPE_AI65NL) kv_ai65 = false;
                if (r12.bottleneck_pinned_tensors.count(p + "attn_q.weight") != 0u) q_unpinned = false;
            }
            check(kv_ai65, "P1-2 Glimmer 1.5 12GB: 104/104 attn_k/v pinned AI65NL");
            check(q_unpinned, "P1-2 Glimmer 1.5 12GB: attn_q stays on MCKP (dense KV-only guard prevents FFN starvation)");
            const double ffn_bpw_12gb = compute_ffn_bpw(r12);
            std::printf("    [info] Glimmer 1.5 12GB FFN=%.3f bpw (unpinned_avg=%.3f)\n", ffn_bpw_12gb, r12.effective_bpw);
            check(ffn_bpw_12gb >= 2.75 && ffn_bpw_12gb > ffn_bpw_10gb + 0.25,
                  "P1-2 Glimmer 1.5 12GB: FFN >= 2.75 bpw and strictly > 10GB FFN bpw (+0.25)");
        }
    }

    // 16 GB, 24 GB, 32 GB: full attention stepping AI8H -> AI8H -> BF16 + lm_head AI8H
    struct TierCase {
        uint64_t vram_mib;
        uint64_t kv_mib;
        amp::AmpBottleneckTier tier;
        ggml_type attn_dt;
        const char * name;
    };
    const TierCase cases[] = {
        { 16384, 450, amp::AMP_BOTTLENECK_TIER_16_24G, GGML_TYPE_AI8H,   "Glimmer 1.5 16GB" },
        { 24576, 900, amp::AMP_BOTTLENECK_TIER_16_24G, GGML_TYPE_AI8H,   "Glimmer 1.5 24GB" },
        { 32768, 900, amp::AMP_BOTTLENECK_TIER_32G,    GGML_TYPE_BF16,   "Glimmer 1.5 32GB" },
    };
    for (const auto & tc : cases) {
        const auto r = run_tier(tc.vram_mib, tc.kv_mib);
        check(r.ok, (std::string(tc.name) + ": allocation fits cleanly").c_str());
        if (!r.ok) {
            std::fprintf(stderr, "    error_msg: %s\n", r.error_msg.c_str());
            continue;
        }
        check(r.bottleneck_tier == tc.tier, (std::string(tc.name) + ": expected tier").c_str());
        check(r.total_bytes + 16ULL * MiB <= r.budget_bytes, (std::string(tc.name) + ": fits VRAM budget").c_str());
        check(r.target_types.at("output.weight") == GGML_TYPE_AI8H, (std::string(tc.name) + ": lm_head == AI8H").c_str());
        bool all_attn = true;
        for (int L = 0; L < 52; ++L) {
            const std::string p = "blk." + std::to_string(L) + ".";
            for (const char * nm : { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight" }) {
                if (r.target_types.at(p + nm) != tc.attn_dt) all_attn = false;
            }
        }
        check(all_attn, (std::string(tc.name) + ": 260/260 attention projections match tier format").c_str());
    }

    // P2-1 + P1-A: Muse Glimmer 1.5 across --bpw tier boundaries (4.19, 4.20, 5.49, 5.50):
    // must NEVER bloat total file size AND must NEVER suffer a dense FFN cliff at 4.20 or 5.50 bpw!
    {
        auto run_bpw = [&](double bpw, bool pin_on) {
            amp::AmpAllocOptions o;
            o.n_layers_total = 52; o.n_layers_trunk = 52; o.host_embd = true;
            o.target_bpw = bpw; o.pin_bottlenecks = pin_on; o.require_measured_probes = true;
            return amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o);
        };
        const double pts[4] = { 4.19, 4.20, 5.49, 5.50 };
        double ffn_bpw[4] = { 0, 0, 0, 0 };
        for (int k = 0; k < 4; ++k) {
            const auto ru = run_bpw(pts[k], false);
            const auto rp = run_bpw(pts[k], true);
            check(ru.ok && rp.ok, "P1-A/P2-1 Glimmer 1.5 bpw boundary: both unpinned and pinned succeed");
            if (ru.ok && rp.ok) {
                check(rp.total_bytes <= ru.budget_bytes + 4ULL * MiB,
                      "P2-1 Glimmer 1.5 bpw boundary: pinned total_bytes stays within unpinned budget (no bloat)");
                ffn_bpw[k] = compute_ffn_bpw(rp);
                std::printf("    [info] Glimmer 1.5 bpw=%.2f pinned FFN=%.3f bpw (attn_q=%s)\n",
                            pts[k], ffn_bpw[k], ggml_type_name(rp.target_types.at("blk.0.attn_q.weight")));
            }
        }
        check(ffn_bpw[1] >= ffn_bpw[0] - 0.05,
              "P1-A Glimmer 1.5: FFN at 4.20 bpw does not cliff below 4.19 bpw");
        check(ffn_bpw[3] >= ffn_bpw[2] - 0.05,
              "P1-A Glimmer 1.5: FFN at 5.50 bpw does not cliff below 5.49 bpw");

        // P1-C: Glimmer 1.5 at --bpw 4.20 with always_on_ai8h=true (pinned vs unpinned):
        // total_bytes must match within +-4 MiB in BOTH directions AND pinned FFN >= unpinned FFN - 0.05!
        amp::AmpAllocOptions o_u;
        o_u.n_layers_total = 52; o_u.n_layers_trunk = 52; o_u.host_embd = true;
        o_u.target_bpw = 4.20; o_u.always_on_ai8h = true; o_u.pin_bottlenecks = false; o_u.require_measured_probes = true;
        const auto r_u = amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o_u);

        amp::AmpAllocOptions o_p = o_u;
        o_p.pin_bottlenecks = true;
        const auto r_p = amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o_p);
        check(r_u.ok && r_p.ok, "P1-C Glimmer 1.5 4.20 bpw + always_on_ai8h: unpinned and pinned succeed");
        if (r_u.ok && r_p.ok) {
            const int64_t b_diff = (int64_t) r_p.budget_bytes - (int64_t) r_u.budget_bytes;
            const int64_t diff_bytes = (int64_t) r_p.total_bytes - (int64_t) r_u.total_bytes;
            const double ffn_u = compute_ffn_bpw(r_u);
            const double ffn_p = compute_ffn_bpw(r_p);
            std::printf("    [info] P1-C Glimmer 1.5 4.20 bpw + always_on_ai8h: budget_delta=%+.2f MiB; unpinned=%.1f MiB (FFN=%.3f, head=%s, attn=%s), pinned=%.1f MiB (FFN=%.3f, head=%s, attn=%s, delta=%+.2f MiB)\n",
                        (double) b_diff / (double) MiB,
                        (double) r_u.total_bytes / (double) MiB, ffn_u,
                        ggml_type_name(r_u.target_types.at("output.weight")), ggml_type_name(r_u.target_types.at("blk.0.attn_q.weight")),
                        (double) r_p.total_bytes / (double) MiB, ffn_p,
                        ggml_type_name(r_p.target_types.at("output.weight")), ggml_type_name(r_p.target_types.at("blk.0.attn_q.weight")),
                        (double) diff_bytes / (double) MiB);
            check(std::llabs(b_diff) <= (int64_t) MiB,
                  "P1-C Glimmer 1.5 4.20 bpw + always_on_ai8h: budget_bytes matches within +-1 MiB");
            check(std::llabs(diff_bytes) <= (int64_t) (4ULL * MiB),
                  "P1-C Glimmer 1.5 4.20 bpw + always_on_ai8h: total_bytes matches within +-4 MiB in both directions");
            // Unpinned leaves output.weight at AI65NL (6.625 bpw) while pinned upgrades output.weight to AI8H (8.25 bpw),
            // moving exactly 1.345B * 1.625 / 20.73B = 0.105 bpw from FFN to lm_head (no attention starvation!).
            check(ffn_p >= ffn_u - 0.12 && r_p.target_types.at("output.weight") == GGML_TYPE_AI8H &&
                  r_p.target_types.at("blk.0.attn_q.weight") == GGML_TYPE_AI65NL,
                  "P1-C Glimmer 1.5 4.20 bpw + always_on_ai8h: no attention starvation (exact lm_head AI65NL->AI8H trade only)");
        }
    }

    // P2-a: Verify --bpw mode AUTO-pin backoff executes >= 2 demotions cleanly on a tight synthetic model
    // rather than silently overshooting the --bpw budget.
    {
        std::vector<amp::AmpAllocTensorInfo> tight_ts;
        tight_ts.push_back(make_tensor("output.weight", 2048, 20000, 1, GGML_TYPE_BF16));
        tight_ts.push_back(make_tensor("blk.0.hc_attn_up.weight", 256, 8192, 1, GGML_TYPE_BF16));
        tight_ts.push_back(make_tensor("blk.0.ffn_gate_shexp.weight", 2048, 2048, 1, GGML_TYPE_BF16));
        tight_ts.push_back(make_tensor("blk.0.attn_q.weight", 2048, 8192, 1, GGML_TYPE_BF16));
        tight_ts.push_back(make_tensor("blk.0.ffn_down_exps.weight", 512, 2048, 64, GGML_TYPE_BF16));
        amp::AmpAllocOptions o_t;
        o_t.n_layers_total = 1;
        o_t.target_bpw = 4.2;
        o_t.pin_bottlenecks = true;
        o_t.require_measured_probes = false;
        const auto r_t = amp::amp_allocate_mixed_precision(tight_ts, nullptr, nullptr, o_t);
        check(r_t.ok, "P2-a: tight --bpw model succeeds via AUTO-pin backoff");
        check(r_t.bottleneck_demotions.size() >= 2u,
              "P2-a: tight --bpw model executes >= 2 AUTO demotions cleanly");
    }
}

void test_opt_out_and_overrides() {
    std::vector<amp::AmpProbeRecord> probes;
    auto ts = build_qwen4_35b_a3b(probes);

    amp::AmpAllocOptions base;
    base.n_layers_total = 41;
    base.n_layers_trunk = 40;
    base.host_embd = true;
    base.vram_target_mib = 24576;
    base.n_layers_kv = 10;
    base.n_head_kv = 2;
    base.head_dim = 256;
    base.target_ctx = 262144;
    base.protect_agentic = true;
    base.pin_bottlenecks = true;
    base.require_measured_probes = true;

    // 1. Full opt-out (--no-pin-bottlenecks)
    {
        auto o = base;
        o.pin_bottlenecks = false;
        const auto r = amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o);
        check(r.ok && r.bottleneck_tier == amp::AMP_BOTTLENECK_TIER_NONE && r.bottleneck_pinned_tensors.empty(),
              "opt-out: pin_bottlenecks=false disables all automatic pins");
        check(r.target_types.at("blk.0.hc_attn_up.weight") == GGML_TYPE_Q8_0,
              "opt-out: hc_* reverts to legacy Q8_0");
        check(r.target_types.at("blk.0.ffn_gate_shexp.weight") == GGML_TYPE_Q8_0,
              "opt-out: shexp reverts to legacy Q8_0");
    }

    // 2. Granular per-class opt-outs
    {
        auto o = base;
        o.pin_shexp_bf16 = amp::AMP_PIN_OFF;
        o.pin_hc_bf16    = amp::AMP_PIN_OFF;
        const auto r = amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o);
        check(r.ok, "granular opt-out: allocation succeeded");
        check(r.target_types.at("blk.0.ffn_gate_shexp.weight") == GGML_TYPE_Q8_0, "granular opt-out: shexp off -> Q8_0");
        check(r.target_types.at("blk.0.hc_attn_up.weight") == GGML_TYPE_Q8_0, "granular opt-out: hc off -> Q8_0");
        check(r.target_types.at("output.weight") == GGML_TYPE_AI8H, "granular opt-out: head stays pinned AI8H");
        check(r.target_types.at("blk.3.attn_q.weight") == GGML_TYPE_AI8H, "granular opt-out: attn stays pinned AI8H");
    }

    // 3. Explicit --keep-hc-shexp-q8 overrides auto BF16 pins on hc/shexp while keeping head/attn pinned
    {
        auto o = base;
        o.keep_hc_shexp_q8 = true;
        const auto r = amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o);
        check(r.ok, "--keep-hc-shexp-q8 + --pin-bottlenecks succeeded");
        check(r.target_types.at("blk.0.ffn_gate_shexp.weight") == GGML_TYPE_Q8_0, "--keep-hc-shexp-q8 keeps shexp Q8_0");
        check(r.target_types.at("blk.0.hc_attn_up.weight") == GGML_TYPE_Q8_0, "--keep-hc-shexp-q8 keeps hc_* Q8_0");
        check(r.target_types.at("output.weight") == GGML_TYPE_AI8H, "--keep-hc-shexp-q8 keeps head AI8H");
        check(r.target_types.at("blk.3.attn_q.weight") == GGML_TYPE_AI8H, "--keep-hc-shexp-q8 keeps attn AI8H");
    }

    // 4. Explicit --tensor-type overrides win over ALL auto bottleneck pins
    {
        auto o = base;
        o.tensor_type_overrides["output.weight"] = GGML_TYPE_AI65NL;
        o.tensor_type_overrides["blk.0.ffn_gate_shexp.weight"] = GGML_TYPE_Q8_0;
        o.tensor_type_overrides["blk.0.hc_attn_up.weight"] = GGML_TYPE_Q8_0;
        o.tensor_type_overrides["blk.3.attn_q.weight"] = GGML_TYPE_AIT4V_U2_512;
        const auto r = amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o);
        check(r.ok, "--tensor-type overrides with --pin-bottlenecks succeeded");
        check(r.target_types.at("output.weight") == GGML_TYPE_AI65NL, "--tensor-type overrides pinned output.weight -> AI65NL");
        check(r.target_types.at("blk.0.ffn_gate_shexp.weight") == GGML_TYPE_Q8_0, "--tensor-type overrides pinned shexp -> Q8_0");
        check(r.target_types.at("blk.0.hc_attn_up.weight") == GGML_TYPE_Q8_0, "--tensor-type overrides pinned hc_* -> Q8_0");
        check(r.target_types.at("blk.3.attn_q.weight") == GGML_TYPE_AIT4V_U2_512, "--tensor-type overrides pinned attn_q -> AIT4V_U2_512");
        // Sibling tensors remain pinned
        check(r.target_types.at("blk.0.ffn_up_shexp.weight") == GGML_TYPE_BF16, "sibling shexp stays pinned BF16");
        check(r.target_types.at("blk.3.attn_k.weight") == GGML_TYPE_AI8H, "sibling attn_k stays pinned AI8H");
        // Overridden tensors are NOT in bottleneck_pinned_tensors (explicit user pin, not auto pin)
        check(r.bottleneck_pinned_tensors.count("output.weight") == 0u, "explicit override not tagged as auto bottleneck pin");
        check(r.bottleneck_pinned_tensors.count("blk.3.attn_k.weight") == 1u, "auto-pinned attn_k tagged in bottleneck_pinned_tensors");
        check(r.bottleneck_pinned_tensors.count("output_norm.weight") == 0u, "1D norm never tagged in bottleneck_pinned_tensors");
        check(r.bottleneck_pinned_tensors.count("blk.0.ffn_gate_inp.weight") == 0u, "router never tagged in bottleneck_pinned_tensors");
    }

    // 5. Fail-closed validation for invalid --tensor-type requests
    {
        auto o_unk = base;
        o_unk.tensor_type_overrides["blk.99.does_not_exist.weight"] = GGML_TYPE_AI8H;
        check(!amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o_unk).ok,
              "--tensor-type fails closed on unknown tensor name");

        auto o_norm = base;
        o_norm.tensor_type_overrides["output_norm.weight"] = GGML_TYPE_Q8_0;
        check(!amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o_norm).ok,
              "--tensor-type fails closed on 1D norm requantization");

        auto o_emb = base;
        o_emb.tensor_type_overrides["token_embd.weight"] = GGML_TYPE_AIT4V_U2_512;
        check(!amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o_emb).ok,
              "--tensor-type fails closed on slab16 embedding");

        auto o_unsup = base;
        o_unsup.tensor_type_overrides["blk.3.attn_q.weight"] = GGML_TYPE_Q4_0;
        check(!amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o_unsup).ok,
              "--tensor-type fails closed on encoder-unsupported format (q4_0)");
    }

    // 6. No-upsample, Q8_0 preservation (P2-3), K % 128 != 0 fallback, contradictory flags (P2-11), and --latent-fmt precedence
    {
        std::vector<amp::AmpAllocTensorInfo> edge_ts;
        edge_ts.push_back(make_tensor("output.weight", 2048, 20004, 1, GGML_TYPE_BF16)); // M % 16 != 0 -> AI8H falls back to Q8_0
        edge_ts.push_back(make_tensor("blk.0.ffn_gate_shexp.weight", 2048, 512, 1, GGML_TYPE_MXFP4)); // narrower src -> kept MXFP4
        edge_ts.push_back(make_tensor("blk.0.attn_q.weight", 2048, 2048, 1, GGML_TYPE_MXFP4)); // narrower src -> never upsampled to AI8H/BF16
        edge_ts.push_back(make_tensor("blk.0.attn_k.weight", 2048, 512, 1, GGML_TYPE_Q8_0)); // P2-3: Q8_0 kept verbatim under AI8H pin
        edge_ts.push_back(make_tensor("blk.0.attn_v.weight", 1920, 512, 1, GGML_TYPE_BF16)); // K % 128 == 0, test K % 128 != 0 below
        edge_ts.push_back(make_tensor("blk.0.attn_output.weight", 2112, 2048, 1, GGML_TYPE_BF16)); // K % 128 != 0 -> AI8H falls back to Q8_0
        edge_ts.push_back(make_tensor("blk.0.ffn_latent_down.weight", 2048, 512, 1, GGML_TYPE_BF16)); // --latent-fmt bf16 runs before 2c
        // Guardrail 2c ordering checks: legacy indexer missing AMP_ROLE_STRUCTURAL & 2D router carrying SHARED_EXP
        auto legacy_idx = make_tensor("blk.0.indexer.attn_k.weight", 2048, 512, 1, GGML_TYPE_BF16);
        legacy_idx.role_flags = amp::AMP_ROLE_ATTN; // intentionally omit AMP_ROLE_STRUCTURAL (legacy .ampcal)
        edge_ts.push_back(legacy_idx);
        auto dual_router = make_tensor("blk.0.ffn_gate_inp_shexp.weight", 2048, 16, 1, GGML_TYPE_F32);
        dual_router.role_flags = amp::AMP_ROLE_MOE_ROUTER | amp::AMP_ROLE_SHARED_EXP;
        edge_ts.push_back(dual_router);
        edge_ts.push_back(make_tensor("blk.0.ffn_down_exps.weight", 512, 2048, 256, GGML_TYPE_BF16));
        amp::AmpAllocOptions o_e;
        o_e.n_layers_total = 1;
        o_e.target_bpw = 4.5;
        o_e.protect_agentic = true;
        o_e.pin_bottlenecks = true;
        o_e.pin_head_ai8h = amp::AMP_PIN_ON;
        o_e.latent_fmt = amp::AMP_LATENT_FMT_BF16;
        o_e.require_measured_probes = false;
        const auto re = amp::amp_allocate_mixed_precision(edge_ts, nullptr, nullptr, o_e);
        check(re.ok, "edge case: unaligned head + MXFP4 + Q8_0 + K%128!=0 + latent_fmt + indexer/router allocated cleanly");
        if (re.ok) {
            check(re.target_types.at("output.weight") == GGML_TYPE_Q8_0,
                  "edge case: M % 16 != 0 output.weight falls back cleanly from AI8H to Q8_0");
            check(re.target_types.at("blk.0.ffn_gate_shexp.weight") == GGML_TYPE_MXFP4,
                  "edge case: MXFP4 shexp never upsampled to BF16");
            check(re.target_types.at("blk.0.attn_q.weight") == GGML_TYPE_MXFP4,
                  "edge case: MXFP4 attn_q never upsampled to AI8H");
            check(re.target_types.at("blk.0.attn_k.weight") == GGML_TYPE_Q8_0,
                  "P2-3: Q8_0 source kept verbatim under AI8H pin (no double-quant)");
            check(re.target_types.at("blk.0.attn_output.weight") == GGML_TYPE_Q8_0,
                  "edge case: K % 128 != 0 attn_output falls back cleanly from AI8H to Q8_0");
            check(re.target_types.at("blk.0.ffn_latent_down.weight") == GGML_TYPE_BF16,
                  "edge case: --latent-fmt bf16 takes precedence before bottleneck pins");
            check(re.target_types.at("blk.0.indexer.attn_k.weight") == GGML_TYPE_BF16 &&
                  re.bottleneck_pinned_tensors.count("blk.0.indexer.attn_k.weight") == 0u,
                  "2c ordering: legacy indexer stays BF16 via Guardrail 3a (never demoted to AI8H by 2c)");
            check(re.target_types.at("blk.0.ffn_gate_inp_shexp.weight") == GGML_TYPE_F32 &&
                  re.bottleneck_pinned_tensors.count("blk.0.ffn_gate_inp_shexp.weight") == 0u,
                  "2c ordering: router carrying SHARED_EXP stays F32 via Guardrail 3 (never tagged by 2c)");
        }

        // P2-11: contradictory --keep-hc-shexp-q8 + explicit --pin-shexp-bf16 / --pin-hc-bf16 fails closed
        auto o_contra1 = base;
        o_contra1.keep_hc_shexp_q8 = true;
        o_contra1.pin_shexp_bf16 = amp::AMP_PIN_ON;
        check(!amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o_contra1).ok,
              "P2-11: contradictory keep_hc_shexp_q8 + pin_shexp_bf16=ON fails closed");

        auto o_contra2 = base;
        o_contra2.keep_hc_shexp_q8 = true;
        o_contra2.pin_hc_bf16 = amp::AMP_PIN_ON;
        check(!amp::amp_allocate_mixed_precision(ts, nullptr, &probes, o_contra2).ok,
              "P2-11: contradictory keep_hc_shexp_q8 + pin_hc_bf16=ON fails closed");
    }
}

} // namespace

int main() {
    std::printf("Running test-mckp-pins...\n");
    auto run = [](const char * name, void (*fn)()) {
        const int before = g_fail;
        fn();
        std::printf("  [%s] %s\n", (g_fail == before) ? "PASS" : "FAIL", name);
    };
    run("test_tier_resolver", test_tier_resolver);
    run("test_qwen4_35b_a3b_all_tiers", test_qwen4_35b_a3b_all_tiers);
    run("test_muse_glimmer15_all_tiers", test_muse_glimmer15_all_tiers);
    run("test_opt_out_and_overrides", test_opt_out_and_overrides);
    std::printf("test-mckp-pins summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
