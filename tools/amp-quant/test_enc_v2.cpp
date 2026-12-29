// Targeted CPU unit & adversarial CLI tests for world-class encoder P0 + core P1 fixes:
// 1. Architecture-agnostic GraphInspector shared MoE bottleneck detection (M1/M2/M3 adversarial cases)
// 2. Pre-expert-budget reservation across --latent-fmt auto|ai65nl|ai8h|bf16|off (M3/M4 strictness)
// 3. Dimensionally sound layer-normalized ranking (reproducing G1..G4 balanced picks vs raw G2=0 / G4>70%)
// 4. Cache-miss-aware M5 expert allocation (S4a vs 3.4, gate^2, up/down) + B2/M6/M7/M9/M11/M12/M13/M14/perf
// 5. Production format allowlist blocking retired formats while keeping 151 (AI8H) allowed (B1)
// 6. Fail-closed CLI end-to-end regressions (B1/B3/M5/M10/M14/M15 + meaningful optional promotions)

#include "amp_cal_format.h"
#include "amp_graph_inspect.h"
#include "amp_m5_alloc.h"
#include "amp_m5_tiers.h"
#include "amp_mckp_alloc.h"
#include "amp_portability.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "test_encfix_fixture.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

static int g_fails = 0;

static void check(bool ok, const std::string & msg) {
    if (!ok) {
        fprintf(stderr, "  [FAIL] %s\n", msg.c_str());
        ++g_fails;
    }
}

static fs::path sibling_exe(const std::string & self_exe, const char * name) {
    fs::path p = fs::path(self_exe).parent_path() / name;
#if defined(_WIN32)
    p += ".exe";
#endif
    return p;
}

static int run_cmd(const std::string & cmd) {
#if defined(_WIN32)
    const std::string wrapped = "\"" + cmd + "\"";
    return std::system(wrapped.c_str());
#else
    return std::system(cmd.c_str());
#endif
}

static std::string read_file_str(const fs::path & p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// -------------------------------------------------------------------------------------------------
// 1. Architecture-agnostic GraphInspector shared MoE bottleneck detection (M1 / M2 / M3 adversarial)
// -------------------------------------------------------------------------------------------------
static void test_graph_bottleneck_detection() {
    struct ggml_init_params gp = { 32u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
    struct ggml_context * ctx = ggml_init(gp);
    check(ctx != nullptr, "ggml_init for graph inspection test");

    const int64_t D = 64, L = 32, FF = 64, E = 8, K_USED = 2, T = 4;

    // Input activation + routing tensors
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
    ggml_set_name(x, "x_in");
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K_USED, T);
    ggml_set_name(ids, "sel_ids");
    ggml_tensor * ids2 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K_USED, T);
    ggml_set_name(ids2, "sel_ids_other");
    ggml_tensor * rw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K_USED, T);
    ggml_set_name(rw, "router_w");

    // --- Layer A: Latent MoE using ARBITRARY names (no "latent" substring anywhere!) ---
    ggml_tensor * w_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, L);     ggml_set_name(w_in,  "blk.3.alpha_in.weight");
    ggml_tensor * w_eu  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, L, FF, E); ggml_set_name(w_eu,  "blk.3.exp_u.weight");
    ggml_tensor * w_ed  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, FF, L, E); ggml_set_name(w_ed,  "blk.3.exp_d.weight");
    ggml_tensor * w_rn  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, L);        ggml_set_name(w_rn,  "blk.3.rnorm.weight");
    ggml_tensor * w_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D);     ggml_set_name(w_out, "blk.3.alpha_out.weight");
    ggml_tensor * w_sh  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);     ggml_set_name(w_sh,  "blk.3.sh_proj.weight");
    ggml_tensor * w_n2  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);        ggml_set_name(w_n2,  "blk.4.anorm.weight");
    ggml_tensor * w_nq  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);     ggml_set_name(w_nq,  "blk.4.next_q.weight");

    ggml_tensor * lat = ggml_mul_mat(ctx, w_in, x);
    ggml_tensor * lat3 = ggml_reshape_3d(ctx, lat, L, 1, T);
    ggml_tensor * up  = ggml_mul_mat_id(ctx, w_eu, lat3, ids);
    ggml_tensor * act = ggml_relu(ctx, up);
    ggml_tensor * dn  = ggml_mul_mat_id(ctx, w_ed, act, ids);
    ggml_tensor * wtd = ggml_mul(ctx, dn, rw);
    ggml_tensor * pe  = ggml_cont(ctx, ggml_permute(ctx, wtd, 1, 0, 2, 3));
    ggml_tensor * red = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, pe), L, T);
    ggml_tensor * nr  = ggml_mul(ctx, ggml_rms_norm(ctx, red, 1e-5f), w_rn);
    ggml_tensor * up_out = ggml_mul_mat(ctx, w_out, nr);
    ggml_tensor * sh_out = ggml_mul_mat(ctx, w_sh, x);
    ggml_tensor * merged = ggml_add(ctx, sh_out, up_out);
    ggml_tensor * next_in = ggml_mul(ctx, ggml_rms_norm(ctx, merged, 1e-5f), w_n2);
    ggml_tensor * next_q  = ggml_mul_mat(ctx, w_nq, next_in);

    // --- Layer B: Prefill-style VIEW+ADD reduction tree -> post-reduction bottleneck ---
    ggml_tensor * w_out_pf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_out_pf, "blk.5.beta_out.weight");
    ggml_tensor * s0 = ggml_view_2d(ctx, wtd, L, T, wtd->nb[2], 0);
    ggml_tensor * s1 = ggml_view_2d(ctx, wtd, L, T, wtd->nb[2], wtd->nb[1]);
    ggml_tensor * add_tree = ggml_add(ctx, s0, s1);
    ggml_tensor * nr_pf = ggml_mul(ctx, ggml_rms_norm(ctx, add_tree, 1e-5f), w_rn);
    ggml_tensor * pf_out = ggml_mul_mat(ctx, w_out_pf, nr_pf);

    // --- Layer C: Standard non-latent MoE (residual ADD before & after MoE -> ZERO bottlenecks!) ---
    ggml_tensor * w_ao  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);     ggml_set_name(w_ao,  "blk.6.attn_output.weight");
    ggml_tensor * w_fn  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);        ggml_set_name(w_fn,  "blk.6.ffn_norm.weight");
    ggml_tensor * w_su  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, FF, E); ggml_set_name(w_su,  "blk.6.ffn_up_exps.weight");
    ggml_tensor * w_sd  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, FF, D, E); ggml_set_name(w_sd,  "blk.6.ffn_down_exps.weight");
    ggml_tensor * w_cq  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);     ggml_set_name(w_cq,  "blk.7.attn_q.weight");

    ggml_tensor * resid1 = ggml_add(ctx, x, ggml_mul_mat(ctx, w_ao, x));
    ggml_tensor * fn_in  = ggml_mul(ctx, ggml_rms_norm(ctx, resid1, 1e-5f), w_fn);
    ggml_tensor * std_u  = ggml_mul_mat_id(ctx, w_su, ggml_reshape_3d(ctx, fn_in, D, 1, T), ids);
    ggml_tensor * std_d  = ggml_mul_mat_id(ctx, w_sd, ggml_relu(ctx, std_u), ids);
    ggml_tensor * std_w  = ggml_mul(ctx, std_d, rw);
    ggml_tensor * std_r  = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, std_w, 1, 0, 2, 3))), D, T);
    ggml_tensor * resid2 = ggml_add(ctx, resid1, std_r);
    ggml_tensor * cq_out = ggml_mul_mat(ctx, w_cq, ggml_rms_norm(ctx, resid2, 1e-5f));

    // --- [M1a] Single-token decode residual (T=1 -> [D,1,1,1] activation MUST NOT look like a bias leaf!) ---
    ggml_tensor * x1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);         ggml_set_name(x1,   "x_1tok");
    ggml_tensor * ids1 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K_USED, 1);    ggml_set_name(ids1, "sel_ids_1tok");
    ggml_tensor * rw1  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K_USED, 1); ggml_set_name(rw1,  "router_w_1tok");
    ggml_tensor * w_ao1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);        ggml_set_name(w_ao1, "blk.10.attn_output.weight");
    ggml_tensor * w_cq1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D);        ggml_set_name(w_cq1, "blk.11.attn_q.weight");
    ggml_tensor * res1t_a = ggml_add(ctx, x1, ggml_mul_mat(ctx, w_ao1, x1));
    ggml_tensor * fn1t    = ggml_mul(ctx, ggml_rms_norm(ctx, res1t_a, 1e-5f), w_fn);
    ggml_tensor * u1t     = ggml_mul_mat_id(ctx, w_su, ggml_reshape_3d(ctx, fn1t, D, 1, 1), ids1);
    ggml_tensor * d1t     = ggml_mul_mat_id(ctx, w_sd, ggml_relu(ctx, u1t), ids1);
    ggml_tensor * w1t     = ggml_mul(ctx, d1t, rw1);
    ggml_tensor * r1t     = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, w1t, 1, 0, 2, 3))), D, 1);
    ggml_tensor * res1t_b = ggml_add(ctx, res1t_a, r1t);
    ggml_tensor * cq1_out = ggml_mul_mat(ctx, w_cq1, ggml_rms_norm(ctx, res1t_b, 1e-5f));

    // --- [M1b] In-place residual ADD + reshape view (view_src skips logical ADD if followed first!) ---
    ggml_tensor * w_cq_ip = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, D); ggml_set_name(w_cq_ip, "blk.13.attn_q.weight");
    ggml_tensor * ip_add  = ggml_add_inplace(ctx, ggml_cont(ctx, std_r), resid1);
    ggml_tensor * ip_view = ggml_reshape_2d(ctx, ip_add, D, T);
    ggml_tensor * ip_out  = ggml_mul_mat(ctx, w_cq_ip, ggml_rms_norm(ctx, ip_view, 1e-5f));

    // --- [M2a] >12-op passthrough chain between pre-routing projection and MUL_MAT_ID ---
    ggml_tensor * w_long_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, L); ggml_set_name(w_long_in, "blk.14.long_chain_in.weight");
    ggml_tensor * lc = ggml_mul_mat(ctx, w_long_in, x);
    for (int step = 0; step < 15; ++step) {
        lc = ggml_cont(ctx, ggml_reshape_2d(ctx, lc, L, T));
    }
    ggml_tensor * lc_up = ggml_mul_mat_id(ctx, w_eu, ggml_reshape_3d(ctx, lc, L, 1, T), ids);

    // --- [M2b] Unreduced single expert slice MUST NOT trigger post-reduction bottleneck ---
    ggml_tensor * w_slice = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_slice, "blk.15.single_slice.weight");
    ggml_tensor * single_slice = ggml_view_2d(ctx, dn, L, T, dn->nb[2], 0);
    ggml_tensor * slice_out = ggml_mul_mat(ctx, w_slice, ggml_rms_norm(ctx, single_slice, 1e-5f));

    // --- [M2c] ADD of two UNRELATED routed branches (different ids) MUST NOT qualify ---
    ggml_tensor * w_unrel = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_unrel, "blk.16.unrelated_merge.weight");
    ggml_tensor * dn2 = ggml_mul_mat_id(ctx, w_ed, act, ids2);
    ggml_tensor * red2 = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_mul(ctx, dn2, rw), 1, 0, 2, 3))), L, T);
    ggml_tensor * unrel_out = ggml_mul_mat(ctx, w_unrel, ggml_add(ctx, red, red2));

    // --- [M2d] Shared/looped weight alias (1 bottleneck use + 1 non-bottleneck dense use -> MUST NOT tag!) ---
    ggml_tensor * w_alias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_alias, "blk.17.aliased_shared.weight");
    ggml_tensor * alias_ok  = ggml_mul_mat(ctx, w_alias, nr); // bottleneck site
    ggml_tensor * x_l = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, T); ggml_set_name(x_l, "x_l_plain");
    ggml_tensor * alias_bad = ggml_mul_mat(ctx, w_alias, x_l); // plain dense site

    // --- [M1-R2] Arbitrary non-router ne[0]==1 scale MUST NOT pass is_router_broadcast_scale! ---
    ggml_tensor * fake_scale = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K_USED, T); ggml_set_name(fake_scale, "arbitrary_gate_scalar");
    ggml_tensor * w_fake_sc_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_fake_sc_out, "blk.18.fake_scale_out.weight");
    ggml_tensor * bad_wtd = ggml_mul(ctx, dn, fake_scale);
    ggml_tensor * bad_red = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, bad_wtd, 1, 0, 2, 3))), L, T);
    ggml_tensor * fake_sc_out = ggml_mul_mat(ctx, w_fake_sc_out, bad_red);

    // --- [M2-R2a] Duplicated same-slab slice s0 + s0 MUST NOT qualify as reduced! ---
    ggml_tensor * w_dup_sl = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_dup_sl, "blk.19.dup_slice_out.weight");
    ggml_tensor * dup_sl_out = ggml_mul_mat(ctx, w_dup_sl, ggml_add(ctx, s0, s0));

    // --- [M2-R2b] Incomplete slice sum (K_USED=4, only s0+s1 summed) MUST NOT qualify; full 4-slice sum MUST qualify! ---
    const int64_t K4 = 4;
    ggml_tensor * ids4 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K4, T); ggml_set_name(ids4, "sel_ids4");
    ggml_tensor * rw4  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, K4, T); ggml_set_name(rw4, "router_w4");
    ggml_tensor * up4  = ggml_mul_mat_id(ctx, w_eu, lat3, ids4);
    ggml_tensor * dn4  = ggml_mul_mat_id(ctx, w_ed, ggml_relu(ctx, up4), ids4);
    ggml_tensor * wtd4 = ggml_mul(ctx, dn4, rw4);
    ggml_tensor * q0 = ggml_view_2d(ctx, wtd4, L, T, wtd4->nb[2], 0 * wtd4->nb[1]);
    ggml_tensor * q1 = ggml_view_2d(ctx, wtd4, L, T, wtd4->nb[2], 1 * wtd4->nb[1]);
    ggml_tensor * q2 = ggml_view_2d(ctx, wtd4, L, T, wtd4->nb[2], 2 * wtd4->nb[1]);
    ggml_tensor * q3 = ggml_view_2d(ctx, wtd4, L, T, wtd4->nb[2], 3 * wtd4->nb[1]);
    ggml_tensor * q01 = ggml_add(ctx, q0, q1);
    ggml_tensor * w_inc4 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_inc4, "blk.20.incomp4_out.weight");
    ggml_tensor * inc4_out = ggml_mul_mat(ctx, w_inc4, q01);
    ggml_tensor * q0123 = ggml_add(ctx, ggml_add(ctx, q01, q2), q3);
    ggml_tensor * w_full4 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_full4, "blk.21.full4_out.weight");
    ggml_tensor * full4_out = ggml_mul_mat(ctx, w_full4, q0123);

    // --- [M2-R2c] Pre-weighted REPEAT path (src/llama-graph.cpp:4657): cur -> reshape_3d -> repeat_4d -> mul(rw) -> MUL_MAT_ID ---
    ggml_tensor * w_prew_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, L); ggml_set_name(w_prew_in, "blk.22.preweight_in.weight");
    ggml_tensor * pw_lat = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_prew_in, x), L, 1, T);
    ggml_tensor * pw_rep = ggml_repeat_4d(ctx, pw_lat, L, K_USED, T, 1);
    ggml_tensor * pw_mul = ggml_mul(ctx, pw_rep, rw);
    ggml_tensor * pw_up  = ggml_mul_mat_id(ctx, w_eu, pw_mul, ids);

    // --- [M2-R2d] Shared-expert-before-latent merge (Metis16-style): ADD(routed_reduced, shared_branch) -> MUL_MAT ---
    ggml_tensor * w_shexp_lat = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, L); ggml_set_name(w_shexp_lat, "blk.23.sh_branch.weight");
    ggml_tensor * w_post_sh   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_post_sh,   "blk.23.after_sh_merge.weight");
    ggml_tensor * sh_merged_out = ggml_mul_mat(ctx, w_post_sh, ggml_add(ctx, red, ggml_mul_mat(ctx, w_shexp_lat, x)));

    // --- [M1-R3] Arbitrary sigmoid(fake_scale) MUST NOT pass router provenance; real sigmoid(router_logits) MUST! ---
    ggml_tensor * w_sig_bad_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_sig_bad_out, "blk.24.sig_fake_out.weight");
    ggml_tensor * sig_fake_w    = ggml_sigmoid(ctx, fake_scale);
    ggml_tensor * sig_bad_wtd   = ggml_mul(ctx, dn, sig_fake_w);
    ggml_tensor * sig_bad_red   = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, sig_bad_wtd, 1, 0, 2, 3))), L, T);
    ggml_tensor * sig_bad_out   = ggml_mul_mat(ctx, w_sig_bad_out, sig_bad_red);

    ggml_tensor * w_router_ok   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, K_USED); ggml_set_name(w_router_ok, "blk.24.ffn_gate_inp.weight");
    ggml_tensor * w_sig_ok_out  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D);      ggml_set_name(w_sig_ok_out, "blk.24.sig_real_out.weight");
    ggml_tensor * r_logits      = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_router_ok, x), 1, K_USED, T);
    ggml_tensor * sig_real_w    = ggml_sigmoid(ctx, r_logits);
    ggml_tensor * sig_ok_wtd    = ggml_mul(ctx, dn, sig_real_w);
    ggml_tensor * sig_ok_red    = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, sig_ok_wtd, 1, 0, 2, 3))), L, T);
    ggml_tensor * sig_ok_out    = ggml_mul_mat(ctx, w_sig_ok_out, sig_ok_red);

    // --- [M2-R3a] Wrong token stride on VIEW slices (nb1 == wtd->nb[1] instead of wtd->nb[2]) MUST NOT qualify! ---
    ggml_tensor * ws0 = ggml_view_2d(ctx, wtd, L, T, wtd->nb[1], 0 * wtd->nb[1]);
    ggml_tensor * ws1 = ggml_view_2d(ctx, wtd, L, T, wtd->nb[1], 1 * wtd->nb[1]);
    ggml_tensor * w_bad_stride = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_bad_stride, "blk.25.bad_stride_out.weight");
    ggml_tensor * bad_stride_out = ggml_mul_mat(ctx, w_bad_stride, ggml_add(ctx, ws0, ws1));

    // --- [M2-R3b] Real remapped 2-bucket hot/cold merge (llama_moe_bucket_remap_ids + unreduced ADD + SUM_ROWS) MUST qualify! ---
    auto remap_bucket_ids = [&](ggml_tensor * map_f32, ggml_tensor * sel_ids, int64_t n_exp) -> ggml_tensor * {
        ggml_tensor * flat   = ggml_reshape_2d(ctx, ggml_is_contiguous(sel_ids) ? sel_ids : ggml_cont(ctx, sel_ids),
                                               sel_ids->ne[0] * sel_ids->ne[1], 1);
        ggml_tensor * id_f   = ggml_cast(ctx, flat, GGML_TYPE_F32);
        ggml_tensor * valid  = ggml_step(ctx, ggml_scale_bias(ctx, id_f, 1.0f, 0.5f));
        ggml_tensor * inv_v  = ggml_scale_bias(ctx, valid, -1.0f, 1.0f);
        ggml_tensor * safe_f = ggml_add(ctx, ggml_mul(ctx, id_f, valid), ggml_scale(ctx, inv_v, (float) n_exp));
        ggml_tensor * safe_i = ggml_cast(ctx, safe_f, GGML_TYPE_I32);
        ggml_tensor * mapped = ggml_get_rows(ctx, ggml_reshape_2d(ctx, map_f32, 1, ggml_nelements(map_f32)), safe_i);
        return ggml_cast(ctx, ggml_reshape_2d(ctx, mapped, sel_ids->ne[0], sel_ids->ne[1]), GGML_TYPE_I32);
    };
    ggml_tensor * map_hot  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E + 1); ggml_set_name(map_hot,  "b2_map_hot");
    ggml_tensor * map_cold = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E + 1); ggml_set_name(map_cold, "b2_map_cold");
    ggml_tensor * b_hot_ids  = remap_bucket_ids(map_hot,  ids, E);
    ggml_tensor * b_cold_ids = remap_bucket_ids(map_cold, ids, E);
    ggml_tensor * w_eu_h = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, L, FF, 2); ggml_set_name(w_eu_h, "blk.26.exp_u_hot.weight");
    ggml_tensor * w_ed_h = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, FF, L, 2); ggml_set_name(w_ed_h, "blk.26.exp_d_hot.weight");
    ggml_tensor * w_eu_c = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, L, FF, 2); ggml_set_name(w_eu_c, "blk.26.exp_u_cold.weight");
    ggml_tensor * w_ed_c = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, FF, L, 2); ggml_set_name(w_ed_c, "blk.26.exp_d_cold.weight");
    ggml_tensor * b_hot_dn  = ggml_mul_mat_id(ctx, w_ed_h, ggml_relu(ctx, ggml_mul_mat_id(ctx, w_eu_h, lat3, b_hot_ids)),  b_hot_ids);
    ggml_tensor * b_cold_dn = ggml_mul_mat_id(ctx, w_ed_c, ggml_relu(ctx, ggml_mul_mat_id(ctx, w_eu_c, lat3, b_cold_ids)), b_cold_ids);
    ggml_tensor * b_merged  = ggml_add(ctx, b_hot_dn, b_cold_dn); // unreduced [L, K_USED, T] merge (llama-graph.cpp:4322)
    ggml_tensor * b_wtd     = ggml_mul(ctx, b_merged, rw);
    ggml_tensor * b_red     = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, b_wtd, 1, 0, 2, 3))), L, T);
    ggml_tensor * w_b2_out  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_b2_out, "blk.26.b2_bucket_out.weight");
    ggml_tensor * b2_out    = ggml_mul_mat(ctx, w_b2_out, b_red);

    // --- [M1-R4] sigmoid(GET_ROWS(arbitrary_table, ids)) MUST NOT pass router provenance! ---
    ggml_tensor * arb_tbl = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, E, T); ggml_set_name(arb_tbl, "arbitrary_table");
    ggml_tensor * bad_gr_w = ggml_sigmoid(ctx, ggml_get_rows(ctx, arb_tbl, ids));
    ggml_tensor * bad_gr_wtd = ggml_mul(ctx, dn, bad_gr_w);
    ggml_tensor * bad_gr_red = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, bad_gr_wtd, 1, 0, 2, 3))), L, T);
    ggml_tensor * w_bad_gr_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_bad_gr_out, "blk.27.bad_getrows_out.weight");
    ggml_tensor * bad_gr_out = ggml_mul_mat(ctx, w_bad_gr_out, bad_gr_red);

    // --- [M2-R4] Production ggml_argsort_top_k (VIEW [K_USED, T] over full-width ARGSORT [E, T], llama-graph.cpp:4164)
    // for BOTH ordinary reduction AND remapped 2-bucket hot+cold merge! ---
    ggml_tensor * w_r28      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, E); ggml_set_name(w_r28, "blk.28.ffn_gate_inp.weight");
    ggml_tensor * r28_logits = ggml_mul_mat(ctx, w_r28, x); // [E, T]
    ggml_tensor * r28_probs  = ggml_soft_max(ctx, r28_logits);
    ggml_tensor * r28_ids    = ggml_argsort_top_k(ctx, r28_probs, (int) K_USED); // VIEW [K_USED, T] over ARGSORT [E, T]
    ggml_tensor * r28_w      = ggml_get_rows(ctx, ggml_reshape_3d(ctx, r28_probs, 1, E, T), r28_ids); // [1, K_USED, T]
    // Ordinary ggml_argsort_top_k reduction
    ggml_tensor * ord28_dn   = ggml_mul_mat_id(ctx, w_ed, ggml_relu(ctx, ggml_mul_mat_id(ctx, w_eu, lat3, r28_ids)), r28_ids);
    ggml_tensor * ord28_wtd  = ggml_mul(ctx, ord28_dn, r28_w);
    ggml_tensor * ord28_red  = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, ord28_wtd, 1, 0, 2, 3))), L, T);
    ggml_tensor * w_ord28    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_ord28, "blk.28.argsort_ord_out.weight");
    ggml_tensor * ord28_out  = ggml_mul_mat(ctx, w_ord28, ord28_red);
    // Remapped 2-bucket hot+cold merge using production ggml_argsort_top_k IDs
    ggml_tensor * r28_h_ids  = remap_bucket_ids(map_hot,  r28_ids, E);
    ggml_tensor * r28_c_ids  = remap_bucket_ids(map_cold, r28_ids, E);
    ggml_tensor * b28_h_dn   = ggml_mul_mat_id(ctx, w_ed_h, ggml_relu(ctx, ggml_mul_mat_id(ctx, w_eu_h, lat3, r28_h_ids)), r28_h_ids);
    ggml_tensor * b28_c_dn   = ggml_mul_mat_id(ctx, w_ed_c, ggml_relu(ctx, ggml_mul_mat_id(ctx, w_eu_c, lat3, r28_c_ids)), r28_c_ids);
    ggml_tensor * b28_mrg    = ggml_add(ctx, b28_h_dn, b28_c_dn);
    ggml_tensor * b28_wtd    = ggml_mul(ctx, b28_mrg, r28_w);
    ggml_tensor * b28_red    = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, b28_wtd, 1, 0, 2, 3))), L, T);
    ggml_tensor * w_b28      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_b28, "blk.28.argsort_b2_out.weight");
    ggml_tensor * b28_out    = ggml_mul_mat(ctx, w_b28, b28_red);

    // --- [M1-R5a] Bare GET_ROWS(arbitrary_table[1, E], ids) MUST NOT bypass router provenance via expert-norm! ---
    ggml_tensor * arb_2d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, E); ggml_set_name(arb_2d, "blk.29.arbitrary_table.weight");
    ggml_tensor * ids_t1 = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, K_USED, 1); ggml_set_name(ids_t1, "sel_ids_t1");
    ggml_tensor * x_t1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1); ggml_set_name(x_t1, "x_t1");
    ggml_tensor * lat_t1 = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_in, x_t1), L, 1, 1);
    ggml_tensor * dn_t1  = ggml_mul_mat_id(ctx, w_ed, ggml_relu(ctx, ggml_mul_mat_id(ctx, w_eu, lat_t1, ids_t1)), ids_t1);
    ggml_tensor * bare_gr_w   = ggml_reshape_3d(ctx, ggml_get_rows(ctx, arb_2d, ggml_reshape_1d(ctx, ids_t1, K_USED)), 1, K_USED, 1);
    ggml_tensor * bare_gr_wtd = ggml_mul(ctx, dn_t1, bare_gr_w);
    ggml_tensor * bare_gr_red = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, bare_gr_wtd, 1, 0, 2, 3))), L, 1);
    ggml_tensor * w_bare_gr_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_bare_gr_out, "blk.29.bare_getrows_out.weight");
    ggml_tensor * bare_gr_out = ggml_mul_mat(ctx, w_bare_gr_out, bare_gr_red);

    // --- [M1-R5b] Real Ergo per-expert norm table [L, E] gathered via GET_ROWS (src/llama-graph.cpp:4930-4938) MUST pass! ---
    ggml_tensor * w_exp_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, E); ggml_set_name(w_exp_norm, "blk.29.ffn_post_exp_norm.weight");
    ggml_tensor * en_gath    = ggml_reshape_3d(ctx, ggml_get_rows(ctx, w_exp_norm, ggml_reshape_1d(ctx, ggml_cont(ctx, r28_ids), K_USED * T)), L, K_USED, T);
    ggml_tensor * en_normed  = ggml_mul(ctx, ggml_rms_norm(ctx, ord28_dn, 1e-5f), en_gath);
    ggml_tensor * en_wtd     = ggml_mul(ctx, en_normed, r28_w);
    ggml_tensor * en_red     = ggml_reshape_2d(ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_permute(ctx, en_wtd, 1, 0, 2, 3))), L, T);
    ggml_tensor * w_en_out   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, L, D); ggml_set_name(w_en_out, "blk.29.ergo_norm_out.weight");
    ggml_tensor * en_out     = ggml_mul_mat(ctx, w_en_out, en_red);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(gf, next_q);
    ggml_build_forward_expand(gf, pf_out);
    ggml_build_forward_expand(gf, cq_out);
    ggml_build_forward_expand(gf, cq1_out);
    ggml_build_forward_expand(gf, ip_out);
    ggml_build_forward_expand(gf, lc_up);
    ggml_build_forward_expand(gf, slice_out);
    ggml_build_forward_expand(gf, unrel_out);
    ggml_build_forward_expand(gf, alias_ok);
    ggml_build_forward_expand(gf, alias_bad);
    ggml_build_forward_expand(gf, fake_sc_out);
    ggml_build_forward_expand(gf, dup_sl_out);
    ggml_build_forward_expand(gf, inc4_out);
    ggml_build_forward_expand(gf, full4_out);
    ggml_build_forward_expand(gf, pw_up);
    ggml_build_forward_expand(gf, sh_merged_out);
    ggml_build_forward_expand(gf, sig_bad_out);
    ggml_build_forward_expand(gf, sig_ok_out);
    ggml_build_forward_expand(gf, bad_stride_out);
    ggml_build_forward_expand(gf, b2_out);
    ggml_build_forward_expand(gf, bad_gr_out);
    ggml_build_forward_expand(gf, ord28_out);
    ggml_build_forward_expand(gf, b28_out);
    ggml_build_forward_expand(gf, bare_gr_out);
    ggml_build_forward_expand(gf, en_out);

    amp::GraphInspector gi;
    gi.reset(/*require_weights_buffer=*/false);
    gi.inspect_cgraph(gf);
    const amp::AmpTopology topo = gi.finalize();

    std::unordered_map<std::string, uint32_t> roles;
    for (const auto & tr : topo.tensors) roles[tr.name] = tr.role_flags;

    auto is_bn = [&](const char * nm) {
        auto it = roles.find(nm);
        return it != roles.end() && (it->second & amp::AMP_ROLE_MOE_BOTTLENECK) != 0u;
    };
    auto is_struct = [&](const char * nm) {
        auto it = roles.find(nm);
        return it != roles.end() && (it->second & amp::AMP_ROLE_STRUCTURAL) != 0u;
    };

    check(is_bn("blk.3.alpha_in.weight")  && !is_struct("blk.3.alpha_in.weight"),
          "graph detects pre-routing bottleneck AND clears size-derived AMP_ROLE_STRUCTURAL");
    check(is_bn("blk.3.alpha_out.weight") && !is_struct("blk.3.alpha_out.weight"),
          "graph detects post-reduction bottleneck (SUM_ROWS) AND clears AMP_ROLE_STRUCTURAL");
    check(is_bn("blk.5.beta_out.weight")  && !is_struct("blk.5.beta_out.weight"),
          "graph detects post-reduction bottleneck (VIEW+ADD) AND clears AMP_ROLE_STRUCTURAL");
    check(is_bn("blk.14.long_chain_in.weight") && !is_struct("blk.14.long_chain_in.weight"),
          "M2: >12-op passthrough chain (15 ops) still detected cleanly via visited-node traversal");
    check(is_bn("blk.21.full4_out.weight") && !is_struct("blk.21.full4_out.weight"),
          "M2: complete disjoint 4-route VIEW+ADD tree qualifies cleanly");
    check(is_bn("blk.22.preweight_in.weight") && !is_struct("blk.22.preweight_in.weight"),
          "M2: pre-weighted REPEAT path (llama-graph.cpp:4657) detects pre-routing bottleneck cleanly");
    check(!is_bn("blk.3.sh_proj.weight"),       "shared parallel branch NOT falsely tagged");
    check(!is_bn("blk.4.next_q.weight"),        "next-layer projection after residual/shared ADD NOT falsely tagged");
    check(!is_bn("blk.6.attn_output.weight"),   "standard MoE attn_output NOT falsely tagged");
    check(!is_bn("blk.7.attn_q.weight"),        "standard MoE next-layer attn_q NOT falsely tagged");
    check(!is_bn("blk.10.attn_output.weight"),  "M1: single-token decode (T=1) residual does NOT falsely tag attn_output");
    check(!is_bn("blk.11.attn_q.weight"),       "M1: single-token decode (T=1) residual does NOT falsely tag attn_q");
    check(!is_bn("blk.13.attn_q.weight"),       "M1: in-place residual ADD + reshape view does NOT falsely tag attn_q");
    check(!is_bn("blk.15.single_slice.weight"), "M2: unreduced single expert slice does NOT qualify as post-reduction bottleneck");
    check(!is_bn("blk.16.unrelated_merge.weight"), "M2: ADD of unrelated routed branches (distinct ids) does NOT qualify");
    check(!is_bn("blk.17.aliased_shared.weight"),  "M2: shared/looped weight alias used outside MoE boundary is NOT tagged");
    check(!is_bn("blk.18.fake_scale_out.weight"),  "M1: arbitrary non-router ne[0]==1 scale does NOT propagate routed provenance");
    check(!is_bn("blk.19.dup_slice_out.weight"),   "M2: duplicated same-slab slice s0+s0 does NOT qualify as reduced");
    check(!is_bn("blk.20.incomp4_out.weight"),     "M2: incomplete 2-of-4 route slice sum does NOT qualify as reduced");
    check(!is_bn("blk.23.after_sh_merge.weight"),  "M2: shared-expert-before-latent ADD stops pure-routed graph propagation");
    check(!is_bn("blk.24.sig_fake_out.weight"),    "M1-R3: arbitrary sigmoid(fake_scale) does NOT pass router provenance");
    check(is_bn("blk.24.sig_real_out.weight") && !is_struct("blk.24.sig_real_out.weight"),
          "M1-R3: real sigmoid(MUL_MAT(ffn_gate_inp, x)) router scale qualifies cleanly");
    check(!is_bn("blk.25.bad_stride_out.weight"),  "M2-R3: VIEW slices with wrong token stride (nb[1] != parent nb[2]) rejected");
    check(is_bn("blk.26.b2_bucket_out.weight") && !is_struct("blk.26.b2_bucket_out.weight"),
          "M2-R3: real remapped 2-bucket hot+cold merge (canonicalized ids + unreduced ADD + SUM_ROWS) detected cleanly");
    check(!is_bn("blk.27.bad_getrows_out.weight"),
          "M1-R4: sigmoid(GET_ROWS(arbitrary_table, ids)) rejected (gathered table must trace to router scores)");
    check(is_bn("blk.28.argsort_ord_out.weight") && !is_struct("blk.28.argsort_ord_out.weight"),
          "M2-R4: production ggml_argsort_top_k ordinary reduction detects post-reduction bottleneck cleanly");
    check(is_bn("blk.28.argsort_b2_out.weight") && !is_struct("blk.28.argsort_b2_out.weight"),
          "M2-R4: production ggml_argsort_top_k remapped 2-bucket hot+cold merge detects post-reduction bottleneck cleanly");
    check(!is_bn("blk.29.bare_getrows_out.weight"),
          "M1-R5: bare GET_ROWS(arbitrary_table[1,E], ids) rejected (never bypasses via expert-norm)");
    check(is_bn("blk.29.ergo_norm_out.weight") && !is_struct("blk.29.ergo_norm_out.weight"),
          "M1-R5: real feature-width [L,E] per-expert norm GET_ROWS qualifies cleanly");
    check(!is_bn("blk.3.exp_u.weight") && !is_bn("blk.3.exp_d.weight"), "3D routed experts are NOT tagged as shared bottlenecks");

    // [M1-R5 strict production check] Verify bare GET_ROWS(arbitrary_table[1,E], ids) is STILL rejected when
    // require_weights_buffer=true + explicit set_allowed_weight_names includes arbitrary_table!
    {
        struct ggml_init_params wp = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
        struct ggml_context * wctx = ggml_init(wp);
        struct ggml_context * gctx = ggml_init(wp);
        ggml_tensor * sw_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, L);    ggml_set_name(sw_in,  "blk.0.in_bn.weight");
        ggml_tensor * sw_eu  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, L, FF, E); ggml_set_name(sw_eu, "blk.0.exp_u.weight");
        ggml_tensor * sw_ed  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, FF, L, E); ggml_set_name(sw_ed, "blk.0.exp_d.weight");
        ggml_tensor * sw_arb = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 1, E);    ggml_set_name(sw_arb, "blk.0.arbitrary_table.weight");
        ggml_tensor * sw_out = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, D);    ggml_set_name(sw_out, "blk.0.bare_out.weight");
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        ggml_tensor * sx   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, 1);      ggml_set_name(sx,   "sx");
        ggml_tensor * sids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K_USED, 1); ggml_set_name(sids, "sids");
        ggml_tensor * slat = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, sw_in, sx), L, 1, 1);
        ggml_tensor * sdn  = ggml_mul_mat_id(gctx, sw_ed, ggml_relu(gctx, ggml_mul_mat_id(gctx, sw_eu, slat, sids)), sids);
        ggml_tensor * sbare = ggml_reshape_3d(gctx, ggml_get_rows(gctx, sw_arb, ggml_reshape_1d(gctx, sids, K_USED)), 1, K_USED, 1);
        ggml_tensor * swtd  = ggml_mul(gctx, sdn, sbare);
        ggml_tensor * sred  = ggml_reshape_2d(gctx, ggml_sum_rows(gctx, ggml_cont(gctx, ggml_permute(gctx, swtd, 1, 0, 2, 3))), L, 1);
        ggml_tensor * sout  = ggml_mul_mat(gctx, sw_out, sred);
        ggml_cgraph * sgf   = ggml_new_graph_custom(gctx, 512, false);
        ggml_build_forward_expand(sgf, sout);

        amp::GraphInspector sgi;
        sgi.reset(/*require_weights_buffer=*/true);
        sgi.set_allowed_weight_names({ "blk.0.in_bn.weight", "blk.0.exp_u.weight", "blk.0.exp_d.weight",
                                       "blk.0.arbitrary_table.weight", "blk.0.bare_out.weight" });
        sgi.inspect_cgraph(sgf);
        const amp::AmpTopology stopo = sgi.finalize();
        bool in_bn = false, out_bn = false;
        for (const auto & tr : stopo.tensors) {
            if (tr.name == "blk.0.in_bn.weight"    && (tr.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK)) in_bn  = true;
            if (tr.name == "blk.0.bare_out.weight" && (tr.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK)) out_bn = true;
        }
        check(in_bn && !out_bn,
              "M1-R5 strict weights-buffer: bare GET_ROWS(arbitrary_table[1,E], ids) rejected with allowlisted weights buffer");
        ggml_backend_buffer_free(wbuf);
        ggml_free(gctx);
        ggml_free(wctx);
    }

    // [M1-R6 strict production check] Validate exact table cardinality ne[1] == n_expert (src/llama-graph.cpp:4931)
    // AND genuine norm-name suffix/token semantics (rejects "abnormal_projection.weight"), under BOTH direct IDs
    // AND production ggml_argsort_top_k routing with strict WEIGHTS buffers and explicit allowlists!
    for (bool use_argsort : { false, true }) {
        auto run_expert_norm_case = [&](int64_t tbl_ne1, const char * tbl_name) -> bool {
            struct ggml_init_params wp = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
            struct ggml_context * wctx = ggml_init(wp);
            struct ggml_context * gctx = ggml_init(wp);
            ggml_tensor * sw_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, L);       ggml_set_name(sw_in,  "blk.0.in_bn.weight");
            ggml_tensor * sw_eu  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, L, FF, E);   ggml_set_name(sw_eu,  "blk.0.exp_u.weight");
            ggml_tensor * sw_ed  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, FF, L, E);   ggml_set_name(sw_ed,  "blk.0.exp_d.weight");
            ggml_tensor * sw_g   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, E);       ggml_set_name(sw_g,   "blk.0.ffn_gate_inp.weight");
            ggml_tensor * sw_tbl = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, tbl_ne1); ggml_set_name(sw_tbl, tbl_name);
            ggml_tensor * sw_out = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, D);       ggml_set_name(sw_out, "blk.0.norm_case_out.weight");
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            ggml_tensor * sx   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, T); ggml_set_name(sx, "sx");
            ggml_tensor * sids = nullptr;
            if (use_argsort) {
                ggml_tensor * slog = ggml_mul_mat(gctx, sw_g, sx);
                sids = ggml_argsort_top_k(gctx, slog, K_USED);
            } else {
                sids = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K_USED, T); ggml_set_name(sids, "sids");
            }
            ggml_tensor * slat = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, sw_in, sx), L, 1, T);
            ggml_tensor * sdn  = ggml_mul_mat_id(gctx, sw_ed, ggml_relu(gctx, ggml_mul_mat_id(gctx, sw_eu, slat, sids)), sids);
            ggml_tensor * ids_c = ggml_is_contiguous(sids) ? sids : ggml_cont(gctx, sids);
            ggml_tensor * sgath = ggml_reshape_3d(gctx, ggml_get_rows(gctx, sw_tbl, ggml_reshape_1d(gctx, ids_c, K_USED * T)), L, K_USED, T);
            ggml_tensor * snrm  = ggml_mul(gctx, ggml_rms_norm(gctx, sdn, 1e-5f), sgath);
            ggml_tensor * sred  = ggml_reshape_2d(gctx, ggml_sum_rows(gctx, ggml_cont(gctx, ggml_permute(gctx, snrm, 1, 0, 2, 3))), L, T);
            ggml_tensor * sout  = ggml_mul_mat(gctx, sw_out, sred);
            ggml_cgraph * sgf   = ggml_new_graph_custom(gctx, 512, false);
            ggml_build_forward_expand(sgf, sout);

            amp::GraphInspector sgi;
            sgi.reset(/*require_weights_buffer=*/true);
            sgi.set_allowed_weight_names({ "blk.0.in_bn.weight", "blk.0.exp_u.weight", "blk.0.exp_d.weight",
                                           "blk.0.ffn_gate_inp.weight", std::string(tbl_name), "blk.0.norm_case_out.weight" });
            sgi.inspect_cgraph(sgf);
            const amp::AmpTopology stopo = sgi.finalize();
            bool out_bn = false;
            for (const auto & tr : stopo.tensors) {
                if (tr.name == "blk.0.norm_case_out.weight" && (tr.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK)) out_bn = true;
            }
            ggml_backend_buffer_free(wbuf);
            ggml_free(gctx);
            ggml_free(wctx);
            return out_bn;
        };
        check(run_expert_norm_case(E, "blk.0.ffn_post_exp_norm.weight"),
              use_argsort ? "M1-R6 (argsort): valid [L,E] ffn_post_exp_norm.weight qualifies"
                          : "M1-R6 (direct): valid [L,E] ffn_post_exp_norm.weight qualifies");
        check(!run_expert_norm_case(E + 1, "blk.0.ffn_post_exp_norm.weight"),
              use_argsort ? "M1-R6 (argsort): mismatched [L,E+1] ffn_post_exp_norm.weight rejected"
                          : "M1-R6 (direct): mismatched [L,E+1] ffn_post_exp_norm.weight rejected");
        check(!run_expert_norm_case(E, "blk.0.abnormal_projection.weight"),
              use_argsort ? "M1-R6 (argsort): misleading substring abnormal_projection.weight rejected"
                          : "M1-R6 (direct): misleading substring abnormal_projection.weight rejected");
    }

    // [M1-R7 strict production checks]
    // (A) Explicit ARGSORT router width vs expert weight ne[2] mismatch (8 vs 9 and 9 vs 8) MUST be rejected!
    // (B) Truncated [L, E-1] view of an admitted [L, E] norm table MUST be rejected while full [L, E] view passes
    // (under strict WEIGHTS buffers + allowlists, for BOTH direct IDs and production ggml_argsort_top_k)!
    {
        auto run_mismatch_case = [&](int64_t router_e, int64_t weight_e, int64_t tbl_e) -> bool {
            struct ggml_init_params wp = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
            struct ggml_context * wctx = ggml_init(wp);
            struct ggml_context * gctx = ggml_init(wp);
            ggml_tensor * sw_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, L);           ggml_set_name(sw_in,  "blk.0.in_bn.weight");
            ggml_tensor * sw_eu  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, L, FF, weight_e); ggml_set_name(sw_eu, "blk.0.exp_u.weight");
            ggml_tensor * sw_ed  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, FF, L, weight_e); ggml_set_name(sw_ed, "blk.0.exp_d.weight");
            ggml_tensor * sw_g   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, router_e);    ggml_set_name(sw_g,   "blk.0.ffn_gate_inp.weight");
            ggml_tensor * sw_tbl = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, tbl_e);       ggml_set_name(sw_tbl, "blk.0.ffn_post_exp_norm.weight");
            ggml_tensor * sw_out = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, D);           ggml_set_name(sw_out, "blk.0.mismatch_out.weight");
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            ggml_tensor * sx    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, T); ggml_set_name(sx, "sx");
            ggml_tensor * sids  = ggml_argsort_top_k(gctx, ggml_mul_mat(gctx, sw_g, sx), K_USED);
            ggml_tensor * slat  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, sw_in, sx), L, 1, T);
            ggml_tensor * sdn   = ggml_mul_mat_id(gctx, sw_ed, ggml_relu(gctx, ggml_mul_mat_id(gctx, sw_eu, slat, sids)), sids);
            ggml_tensor * sgath = ggml_reshape_3d(gctx, ggml_get_rows(gctx, sw_tbl, ggml_reshape_1d(gctx, ggml_cont(gctx, sids), K_USED * T)), L, K_USED, T);
            ggml_tensor * snrm  = ggml_mul(gctx, ggml_rms_norm(gctx, sdn, 1e-5f), sgath);
            ggml_tensor * sred  = ggml_reshape_2d(gctx, ggml_sum_rows(gctx, ggml_cont(gctx, ggml_permute(gctx, snrm, 1, 0, 2, 3))), L, T);
            ggml_tensor * sout  = ggml_mul_mat(gctx, sw_out, sred);
            ggml_cgraph * sgf   = ggml_new_graph_custom(gctx, 512, false);
            ggml_build_forward_expand(sgf, sout);

            amp::GraphInspector sgi;
            sgi.reset(/*require_weights_buffer=*/true);
            sgi.set_allowed_weight_names({ "blk.0.in_bn.weight", "blk.0.exp_u.weight", "blk.0.exp_d.weight",
                                           "blk.0.ffn_gate_inp.weight", "blk.0.ffn_post_exp_norm.weight", "blk.0.mismatch_out.weight" });
            sgi.inspect_cgraph(sgf);
            const amp::AmpTopology stopo = sgi.finalize();
            bool out_bn = false;
            for (const auto & tr : stopo.tensors) {
                if (tr.name == "blk.0.mismatch_out.weight" && (tr.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK)) out_bn = true;
            }
            ggml_backend_buffer_free(wbuf);
            ggml_free(gctx);
            ggml_free(wctx);
            return out_bn;
        };
        check(!run_mismatch_case(E,     E + 1, E + 1), "M1-R7A: router=8 vs weight=9 with [L,9] norm table rejected");
        check(!run_mismatch_case(E + 1, E,     E),     "M1-R7A: router=9 vs weight=8 with [L,8] norm table rejected");

        for (bool use_argsort : { false, true }) {
            auto run_view_case = [&](int64_t view_ne1) -> bool {
                struct ggml_init_params wp = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
                struct ggml_context * wctx = ggml_init(wp);
                struct ggml_context * gctx = ggml_init(wp);
                ggml_tensor * sw_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, L);     ggml_set_name(sw_in,  "blk.0.in_bn.weight");
                ggml_tensor * sw_eu  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, L, FF, E); ggml_set_name(sw_eu,  "blk.0.exp_u.weight");
                ggml_tensor * sw_ed  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, FF, L, E); ggml_set_name(sw_ed,  "blk.0.exp_d.weight");
                ggml_tensor * sw_g   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, E);     ggml_set_name(sw_g,   "blk.0.ffn_gate_inp.weight");
                ggml_tensor * sw_tbl = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, E);     ggml_set_name(sw_tbl, "blk.0.ffn_post_exp_norm.weight");
                ggml_tensor * sw_out = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, D);     ggml_set_name(sw_out, "blk.0.view_out.weight");
                ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
                ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                ggml_tensor * sx   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, T); ggml_set_name(sx, "sx");
                ggml_tensor * sids = use_argsort
                    ? ggml_argsort_top_k(gctx, ggml_mul_mat(gctx, sw_g, sx), K_USED)
                    : ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K_USED, T);
                if (!use_argsort) ggml_set_name(sids, "sids");
                ggml_tensor * slat  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, sw_in, sx), L, 1, T);
                ggml_tensor * sdn   = ggml_mul_mat_id(gctx, sw_ed, ggml_relu(gctx, ggml_mul_mat_id(gctx, sw_eu, slat, sids)), sids);
                ggml_tensor * ids_c = ggml_is_contiguous(sids) ? sids : ggml_cont(gctx, sids);
                ggml_tensor * sview = ggml_view_2d(gctx, sw_tbl, L, view_ne1, sw_tbl->nb[1], 0);
                ggml_tensor * sgath = ggml_reshape_3d(gctx, ggml_get_rows(gctx, sview, ggml_reshape_1d(gctx, ids_c, K_USED * T)), L, K_USED, T);
                ggml_tensor * snrm  = ggml_mul(gctx, ggml_rms_norm(gctx, sdn, 1e-5f), sgath);
                ggml_tensor * sred  = ggml_reshape_2d(gctx, ggml_sum_rows(gctx, ggml_cont(gctx, ggml_permute(gctx, snrm, 1, 0, 2, 3))), L, T);
                ggml_tensor * sout  = ggml_mul_mat(gctx, sw_out, sred);
                ggml_cgraph * sgf   = ggml_new_graph_custom(gctx, 512, false);
                ggml_build_forward_expand(sgf, sout);

                amp::GraphInspector sgi;
                sgi.reset(/*require_weights_buffer=*/true);
                sgi.set_allowed_weight_names({ "blk.0.in_bn.weight", "blk.0.exp_u.weight", "blk.0.exp_d.weight",
                                               "blk.0.ffn_gate_inp.weight", "blk.0.ffn_post_exp_norm.weight", "blk.0.view_out.weight" });
                sgi.inspect_cgraph(sgf);
                const amp::AmpTopology stopo = sgi.finalize();
                bool out_bn = false;
                for (const auto & tr : stopo.tensors) {
                    if (tr.name == "blk.0.view_out.weight" && (tr.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK)) out_bn = true;
                }
                ggml_backend_buffer_free(wbuf);
                ggml_free(gctx);
                ggml_free(wctx);
                return out_bn;
            };
            check(run_view_case(E),
                  use_argsort ? "M1-R7B (argsort): full [L,E] view of admitted norm table qualifies"
                              : "M1-R7B (direct): full [L,E] view of admitted norm table qualifies");
            check(!run_view_case(E - 1),
                  use_argsort ? "M1-R7B (argsort): truncated [L,E-1] view of admitted norm table rejected"
                              : "M1-R7B (direct): truncated [L,E-1] view of admitted norm table rejected");
        }
    }

    // [M1-R8 strict production checks]
    // (A) Routed merges (MUL, split SwiGLU, unreduced ADD) MUST reconcile n_experts symmetrically across BOTH operands
    // (8/8 accept, 8/9 reject, 9/8 reject under BOTH direct IDs and ggml_argsort_top_k)!
    // (B) Top-1 routing (K_USED == 1, production ggml_cont(ggml_view_2d(..., nb[2], 0)) from llama-graph.cpp:5009-5010)
    // MUST preserve upstream n_experts provenance across stages (8/8/8 accept; 8/9/8 and 9/8/9 reject)!
    {
        for (bool use_argsort : { false, true }) {
            for (int merge_kind = 0; merge_kind < 3; ++merge_kind) { // 0=MUL, 1=SwiGLU, 2=ADD
                auto run_merge_case = [&](int64_t e0, int64_t e1) -> bool {
                    struct ggml_init_params wp = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
                    struct ggml_context * wctx = ggml_init(wp);
                    struct ggml_context * gctx = ggml_init(wp);
                    ggml_tensor * sw_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, L);      ggml_set_name(sw_in,  "blk.0.in_bn.weight");
                    ggml_tensor * sw_b0  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, L, FF, e0); ggml_set_name(sw_b0,  "blk.0.exp_g.weight");
                    ggml_tensor * sw_b1  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, L, FF, e1); ggml_set_name(sw_b1,  "blk.0.exp_u.weight");
                    ggml_tensor * sw_ed  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, FF, L, E);  ggml_set_name(sw_ed,  "blk.0.exp_d.weight");
                    ggml_tensor * sw_g   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, E);      ggml_set_name(sw_g,   "blk.0.ffn_gate_inp.weight");
                    ggml_tensor * sw_tbl = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, E);      ggml_set_name(sw_tbl, "blk.0.ffn_post_exp_norm.weight");
                    ggml_tensor * sw_out = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, D);      ggml_set_name(sw_out, "blk.0.merge_out.weight");
                    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
                    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                    ggml_tensor * sx   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, T); ggml_set_name(sx, "sx");
                    ggml_tensor * sids = use_argsort
                        ? ggml_argsort_top_k(gctx, ggml_mul_mat(gctx, sw_g, sx), K_USED)
                        : ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K_USED, T);
                    if (!use_argsort) ggml_set_name(sids, "sids");
                    ggml_tensor * slat = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, sw_in, sx), L, 1, T);
                    ggml_tensor * sb0  = ggml_mul_mat_id(gctx, sw_b0, slat, sids);
                    ggml_tensor * sb1  = ggml_mul_mat_id(gctx, sw_b1, slat, sids);
                    ggml_tensor * smrg = nullptr;
                    if (merge_kind == 0)      smrg = ggml_mul(gctx, ggml_silu(gctx, sb0), sb1);
                    else if (merge_kind == 1) smrg = ggml_swiglu_split(gctx, sb0, sb1);
                    else                      smrg = ggml_add(gctx, sb0, sb1);
                    ggml_tensor * sdn   = ggml_mul_mat_id(gctx, sw_ed, smrg, sids);
                    ggml_tensor * ids_c = ggml_is_contiguous(sids) ? sids : ggml_cont(gctx, sids);
                    ggml_tensor * sgath = ggml_reshape_3d(gctx, ggml_get_rows(gctx, sw_tbl, ggml_reshape_1d(gctx, ids_c, K_USED * T)), L, K_USED, T);
                    ggml_tensor * snrm  = ggml_mul(gctx, ggml_rms_norm(gctx, sdn, 1e-5f), sgath);
                    ggml_tensor * sred  = ggml_reshape_2d(gctx, ggml_sum_rows(gctx, ggml_cont(gctx, ggml_permute(gctx, snrm, 1, 0, 2, 3))), L, T);
                    ggml_tensor * sout  = ggml_mul_mat(gctx, sw_out, sred);
                    ggml_cgraph * sgf   = ggml_new_graph_custom(gctx, 512, false);
                    ggml_build_forward_expand(sgf, sout);

                    amp::GraphInspector sgi;
                    sgi.reset(/*require_weights_buffer=*/true);
                    sgi.set_allowed_weight_names({ "blk.0.in_bn.weight", "blk.0.exp_g.weight", "blk.0.exp_u.weight",
                                                   "blk.0.exp_d.weight", "blk.0.ffn_gate_inp.weight",
                                                   "blk.0.ffn_post_exp_norm.weight", "blk.0.merge_out.weight" });
                    sgi.inspect_cgraph(sgf);
                    const amp::AmpTopology stopo = sgi.finalize();
                    bool out_bn = false;
                    for (const auto & tr : stopo.tensors) {
                        if (tr.name == "blk.0.merge_out.weight" && (tr.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK)) out_bn = true;
                    }
                    ggml_backend_buffer_free(wbuf);
                    ggml_free(gctx);
                    ggml_free(wctx);
                    return out_bn;
                };
                check(run_merge_case(E, E),         "M1-R8A: routed merge (MUL/SwiGLU/ADD) 8/8 accepts");
                check(!run_merge_case(E, E + 1),    "M1-R8A: routed merge (MUL/SwiGLU/ADD) 8/9 rejects");
                check(!run_merge_case(E + 1, E),    "M1-R8A: routed merge (MUL/SwiGLU/ADD) 9/8 rejects");
            }
        }

        auto run_top1_case = [&](int64_t router_e, int64_t up_e, int64_t down_e, int64_t tbl_e) -> bool {
            struct ggml_init_params wp = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
            struct ggml_context * wctx = ggml_init(wp);
            struct ggml_context * gctx = ggml_init(wp);
            ggml_tensor * sw_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, L);         ggml_set_name(sw_in,  "blk.0.in_bn.weight");
            ggml_tensor * sw_eu  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, L, FF, up_e);  ggml_set_name(sw_eu,  "blk.0.exp_u.weight");
            ggml_tensor * sw_ed  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, FF, L, down_e);ggml_set_name(sw_ed,  "blk.0.exp_d.weight");
            ggml_tensor * sw_g   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, router_e);  ggml_set_name(sw_g,   "blk.0.ffn_gate_inp.weight");
            ggml_tensor * sw_tbl = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, tbl_e);     ggml_set_name(sw_tbl, "blk.0.ffn_post_exp_norm.weight");
            ggml_tensor * sw_out = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, D);         ggml_set_name(sw_out, "blk.0.top1_out.weight");
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            ggml_tensor * sx    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, T); ggml_set_name(sx, "sx");
            ggml_tensor * sids  = ggml_argsort_top_k(gctx, ggml_mul_mat(gctx, sw_g, sx), /*k=*/1);
            ggml_tensor * slat  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, sw_in, sx), L, 1, T);
            ggml_tensor * sup   = ggml_relu(gctx, ggml_mul_mat_id(gctx, sw_eu, slat, sids));
            ggml_tensor * sdn   = ggml_mul_mat_id(gctx, sw_ed, sup, sids);
            ggml_tensor * sgath = ggml_reshape_3d(gctx, ggml_get_rows(gctx, sw_tbl, ggml_reshape_1d(gctx, ggml_cont(gctx, sids), 1 * T)), L, 1, T);
            ggml_tensor * snrm  = ggml_mul(gctx, ggml_rms_norm(gctx, sdn, 1e-5f), sgath);
            // Production single-route reduction (src/llama-graph.cpp:5009-5010):
            ggml_tensor * sred  = ggml_cont(gctx, ggml_view_2d(gctx, snrm, L, T, snrm->nb[2], 0));
            ggml_tensor * sout  = ggml_mul_mat(gctx, sw_out, sred);
            ggml_cgraph * sgf   = ggml_new_graph_custom(gctx, 512, false);
            ggml_build_forward_expand(sgf, sout);

            amp::GraphInspector sgi;
            sgi.reset(/*require_weights_buffer=*/true);
            sgi.set_allowed_weight_names({ "blk.0.in_bn.weight", "blk.0.exp_u.weight", "blk.0.exp_d.weight",
                                           "blk.0.ffn_gate_inp.weight", "blk.0.ffn_post_exp_norm.weight", "blk.0.top1_out.weight" });
            sgi.inspect_cgraph(sgf);
            const amp::AmpTopology stopo = sgi.finalize();
            bool out_bn = false;
            for (const auto & tr : stopo.tensors) {
                if (tr.name == "blk.0.top1_out.weight" && (tr.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK)) out_bn = true;
            }
            ggml_backend_buffer_free(wbuf);
            ggml_free(gctx);
            ggml_free(wctx);
            return out_bn;
        };
        check(run_top1_case(E,     E,     E,     E),     "M1-R8B (top-1): 8/8/8 with [L,8] norm table accepts");
        check(!run_top1_case(E,    E + 1, E,     E),     "M1-R8B (top-1): 8/9/8 with [L,8] norm table rejects");
        check(!run_top1_case(E + 1, E,    E + 1, E + 1), "M1-R8B (top-1): 9/8/9 with [L,9] norm table rejects");
    }

    // [M1-R9 strict production checks]
    // (A) T=1, K_USED=1 identity view_3d and identity reshape_3d MUST preserve upstream cardinality!
    // (B) Squared ReLU (GGML_OP_SQR, NemoChonk LLM_FFN_RELU_SQR, llama-graph.cpp:4806-4807) at T=1 & T=4!
    // (C) Clamped SwiGLU (GGML_OP_CLAMP, llama-graph.cpp:4741-4747) at T=1 & T=4, direct IDs & ggml_argsort_top_k!
    // (D) Fused gate_up feature-split views (llama-graph.cpp:4687-4689) at T=1 & T=4, K_USED=1 & K_USED=2!
    {
        // (A) T=1, K_USED=1 identity view & identity reshape
        for (int mid_kind = 0; mid_kind < 3; ++mid_kind) { // 0=plain ReLU, 1=identity view_3d, 2=identity reshape_3d
            auto run_t1_k1 = [&](int64_t router_e, int64_t up_e, int64_t down_e, int64_t tbl_e) -> bool {
                struct ggml_init_params wp = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
                struct ggml_context * wctx = ggml_init(wp);
                struct ggml_context * gctx = ggml_init(wp);
                ggml_tensor * sw_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, L);          ggml_set_name(sw_in,  "blk.0.in_bn.weight");
                ggml_tensor * sw_eu  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, L, FF, up_e);   ggml_set_name(sw_eu,  "blk.0.exp_u.weight");
                ggml_tensor * sw_ed  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, FF, L, down_e); ggml_set_name(sw_ed,  "blk.0.exp_d.weight");
                ggml_tensor * sw_g   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, router_e);   ggml_set_name(sw_g,   "blk.0.ffn_gate_inp.weight");
                ggml_tensor * sw_tbl = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, tbl_e);      ggml_set_name(sw_tbl, "blk.0.ffn_post_exp_norm.weight");
                ggml_tensor * sw_out = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, D);          ggml_set_name(sw_out, "blk.0.t1k1_out.weight");
                ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
                ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                ggml_tensor * sx   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, 1); ggml_set_name(sx, "sx");
                ggml_tensor * sids = ggml_argsort_top_k(gctx, ggml_mul_mat(gctx, sw_g, sx), /*k=*/1);
                ggml_tensor * slat = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, sw_in, sx), L, 1, 1);
                ggml_tensor * sup  = ggml_mul_mat_id(gctx, sw_eu, slat, sids);
                if (mid_kind == 1)      sup = ggml_view_3d(gctx, sup, FF, 1, 1, sup->nb[1], sup->nb[2], 0);
                else if (mid_kind == 2) sup = ggml_reshape_3d(gctx, sup, FF, 1, 1);
                ggml_tensor * sact  = ggml_relu(gctx, sup);
                ggml_tensor * sdn   = ggml_mul_mat_id(gctx, sw_ed, sact, sids);
                ggml_tensor * sgath = ggml_reshape_3d(gctx, ggml_get_rows(gctx, sw_tbl, ggml_reshape_1d(gctx, ggml_cont(gctx, sids), 1)), L, 1, 1);
                ggml_tensor * snrm  = ggml_mul(gctx, ggml_rms_norm(gctx, sdn, 1e-5f), sgath);
                ggml_tensor * sred  = ggml_cont(gctx, ggml_view_2d(gctx, snrm, L, 1, snrm->nb[2], 0));
                ggml_tensor * sout  = ggml_mul_mat(gctx, sw_out, sred);
                ggml_cgraph * sgf   = ggml_new_graph_custom(gctx, 512, false);
                ggml_build_forward_expand(sgf, sout);

                amp::GraphInspector sgi;
                sgi.reset(/*require_weights_buffer=*/true);
                sgi.set_allowed_weight_names({ "blk.0.in_bn.weight", "blk.0.exp_u.weight", "blk.0.exp_d.weight",
                                               "blk.0.ffn_gate_inp.weight", "blk.0.ffn_post_exp_norm.weight", "blk.0.t1k1_out.weight" });
                sgi.inspect_cgraph(sgf);
                const amp::AmpTopology stopo = sgi.finalize();
                bool out_bn = false;
                for (const auto & tr : stopo.tensors) {
                    if (tr.name == "blk.0.t1k1_out.weight" && (tr.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK)) out_bn = true;
                }
                ggml_backend_buffer_free(wbuf);
                ggml_free(gctx);
                ggml_free(wctx);
                return out_bn;
            };
            check(run_t1_k1(E,     E,     E,     E),     "M1-R9A (T=1,K=1): 8/8/8 accepts (plain/view/reshape)");
            check(!run_t1_k1(E,    E + 1, E,     E),     "M1-R9A (T=1,K=1): 8/9/8 rejects (plain/view/reshape)");
            check(!run_t1_k1(E + 1, E,    E + 1, E + 1), "M1-R9A (T=1,K=1): 9/8/9 rejects (plain/view/reshape)");
        }

        // (B) Squared ReLU (GGML_OP_SQR, NemoChonk LLM_FFN_RELU_SQR) at T=1 and T=4
        for (int64_t tok : { (int64_t) 1, (int64_t) 4 }) {
            auto run_relu_sqr = [&](int64_t router_e, int64_t up_e, int64_t down_e, int64_t tbl_e) -> bool {
                struct ggml_init_params wp = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
                struct ggml_context * wctx = ggml_init(wp);
                struct ggml_context * gctx = ggml_init(wp);
                ggml_tensor * sw_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, L);          ggml_set_name(sw_in,  "blk.0.in_bn.weight");
                ggml_tensor * sw_eu  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, L, FF, up_e);   ggml_set_name(sw_eu,  "blk.0.exp_u.weight");
                ggml_tensor * sw_ed  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, FF, L, down_e); ggml_set_name(sw_ed,  "blk.0.exp_d.weight");
                ggml_tensor * sw_g   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, router_e);   ggml_set_name(sw_g,   "blk.0.ffn_gate_inp.weight");
                ggml_tensor * sw_tbl = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, tbl_e);      ggml_set_name(sw_tbl, "blk.0.ffn_post_exp_norm.weight");
                ggml_tensor * sw_out = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, D);          ggml_set_name(sw_out, "blk.0.rsqr_out.weight");
                ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
                ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                ggml_tensor * sx    = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, tok); ggml_set_name(sx, "sx");
                ggml_tensor * sids  = ggml_argsort_top_k(gctx, ggml_mul_mat(gctx, sw_g, sx), K_USED);
                ggml_tensor * slat  = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, sw_in, sx), L, 1, tok);
                ggml_tensor * sact  = ggml_sqr(gctx, ggml_relu(gctx, ggml_mul_mat_id(gctx, sw_eu, slat, sids)));
                ggml_tensor * sdn   = ggml_mul_mat_id(gctx, sw_ed, sact, sids);
                ggml_tensor * sgath = ggml_reshape_3d(gctx, ggml_get_rows(gctx, sw_tbl, ggml_reshape_1d(gctx, ggml_cont(gctx, sids), K_USED * tok)), L, K_USED, tok);
                ggml_tensor * snrm  = ggml_mul(gctx, ggml_rms_norm(gctx, sdn, 1e-5f), sgath);
                ggml_tensor * sred  = ggml_reshape_2d(gctx, ggml_sum_rows(gctx, ggml_cont(gctx, ggml_permute(gctx, snrm, 1, 0, 2, 3))), L, tok);
                ggml_tensor * sout  = ggml_mul_mat(gctx, sw_out, sred);
                ggml_cgraph * sgf   = ggml_new_graph_custom(gctx, 512, false);
                ggml_build_forward_expand(sgf, sout);

                amp::GraphInspector sgi;
                sgi.reset(/*require_weights_buffer=*/true);
                sgi.set_allowed_weight_names({ "blk.0.in_bn.weight", "blk.0.exp_u.weight", "blk.0.exp_d.weight",
                                               "blk.0.ffn_gate_inp.weight", "blk.0.ffn_post_exp_norm.weight", "blk.0.rsqr_out.weight" });
                sgi.inspect_cgraph(sgf);
                const amp::AmpTopology stopo = sgi.finalize();
                bool out_bn = false;
                for (const auto & tr : stopo.tensors) {
                    if (tr.name == "blk.0.rsqr_out.weight" && (tr.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK)) out_bn = true;
                }
                ggml_backend_buffer_free(wbuf);
                ggml_free(gctx);
                ggml_free(wctx);
                return out_bn;
            };
            check(run_relu_sqr(E,     E,     E,     E),     "M1-R9B (RELU_SQR): 8/8/8 accepts");
            check(!run_relu_sqr(E,    E + 1, E,     E),     "M1-R9B (RELU_SQR): 8/9/8 rejects");
            check(!run_relu_sqr(E + 1, E,    E + 1, E + 1), "M1-R9B (RELU_SQR): 9/8/9 rejects");
        }

        // (C) Clamped SwiGLU (GGML_OP_CLAMP, llama-graph.cpp:4741-4747) at T=1 & T=4, direct IDs & ggml_argsort_top_k
        for (bool use_argsort : { false, true }) {
            for (int64_t tok : { (int64_t) 1, (int64_t) 4 }) {
                auto run_clamped_swiglu = [&](int64_t e0, int64_t e1) -> bool {
                    struct ggml_init_params wp = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
                    struct ggml_context * wctx = ggml_init(wp);
                    struct ggml_context * gctx = ggml_init(wp);
                    ggml_tensor * sw_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, L);      ggml_set_name(sw_in,  "blk.0.in_bn.weight");
                    ggml_tensor * sw_b0  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, L, FF, e0); ggml_set_name(sw_b0,  "blk.0.exp_g.weight");
                    ggml_tensor * sw_b1  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, L, FF, e1); ggml_set_name(sw_b1,  "blk.0.exp_u.weight");
                    ggml_tensor * sw_ed  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, FF, L, E);  ggml_set_name(sw_ed,  "blk.0.exp_d.weight");
                    ggml_tensor * sw_g   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, E);      ggml_set_name(sw_g,   "blk.0.ffn_gate_inp.weight");
                    ggml_tensor * sw_tbl = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, E);      ggml_set_name(sw_tbl, "blk.0.ffn_post_exp_norm.weight");
                    ggml_tensor * sw_out = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, D);      ggml_set_name(sw_out, "blk.0.cswiglu_out.weight");
                    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
                    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                    ggml_tensor * sx   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, tok); ggml_set_name(sx, "sx");
                    ggml_tensor * sids = use_argsort
                        ? ggml_argsort_top_k(gctx, ggml_mul_mat(gctx, sw_g, sx), K_USED)
                        : ggml_new_tensor_2d(gctx, GGML_TYPE_I32, K_USED, tok);
                    if (!use_argsort) ggml_set_name(sids, "sids");
                    ggml_tensor * slat = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, sw_in, sx), L, 1, tok);
                    ggml_tensor * sg   = ggml_clamp(gctx, ggml_silu(gctx, ggml_mul_mat_id(gctx, sw_b0, slat, sids)), -1e9f, 7.0f);
                    ggml_tensor * su   = ggml_clamp(gctx, ggml_mul_mat_id(gctx, sw_b1, slat, sids), -7.0f, 7.0f);
                    ggml_tensor * sact = ggml_mul(gctx, sg, su);
                    ggml_tensor * sdn  = ggml_mul_mat_id(gctx, sw_ed, sact, sids);
                    ggml_tensor * ids_c = ggml_is_contiguous(sids) ? sids : ggml_cont(gctx, sids);
                    ggml_tensor * sgath = ggml_reshape_3d(gctx, ggml_get_rows(gctx, sw_tbl, ggml_reshape_1d(gctx, ids_c, K_USED * tok)), L, K_USED, tok);
                    ggml_tensor * snrm  = ggml_mul(gctx, ggml_rms_norm(gctx, sdn, 1e-5f), sgath);
                    ggml_tensor * sred  = ggml_reshape_2d(gctx, ggml_sum_rows(gctx, ggml_cont(gctx, ggml_permute(gctx, snrm, 1, 0, 2, 3))), L, tok);
                    ggml_tensor * sout  = ggml_mul_mat(gctx, sw_out, sred);
                    ggml_cgraph * sgf   = ggml_new_graph_custom(gctx, 512, false);
                    ggml_build_forward_expand(sgf, sout);

                    amp::GraphInspector sgi;
                    sgi.reset(/*require_weights_buffer=*/true);
                    sgi.set_allowed_weight_names({ "blk.0.in_bn.weight", "blk.0.exp_g.weight", "blk.0.exp_u.weight",
                                                   "blk.0.exp_d.weight", "blk.0.ffn_gate_inp.weight",
                                                   "blk.0.ffn_post_exp_norm.weight", "blk.0.cswiglu_out.weight" });
                    sgi.inspect_cgraph(sgf);
                    const amp::AmpTopology stopo = sgi.finalize();
                    bool out_bn = false;
                    for (const auto & tr : stopo.tensors) {
                        if (tr.name == "blk.0.cswiglu_out.weight" && (tr.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK)) out_bn = true;
                    }
                    ggml_backend_buffer_free(wbuf);
                    ggml_free(gctx);
                    ggml_free(wctx);
                    return out_bn;
                };
                check(run_clamped_swiglu(E,     E),     "M1-R9C (clamped SwiGLU): 8/8 accepts");
                check(!run_clamped_swiglu(E,    E + 1), "M1-R9C (clamped SwiGLU): 8/9 rejects");
                check(!run_clamped_swiglu(E + 1, E),    "M1-R9C (clamped SwiGLU): 9/8 rejects");
            }
        }

        // (D) Fused gate_up split views (llama-graph.cpp:4687-4689) + nested identity view on the nonzero-offset
        // second half (M1-R10, ggml.c:2651-2653), across direct IDs & ggml_argsort_top_k, T={1,4}, K_USED={1,2}!
        for (bool use_argsort : { false, true }) {
            for (bool nested_up_id : { false, true }) {
                for (int64_t k_u : { (int64_t) 1, (int64_t) 2 }) {
                    for (int64_t tok : { (int64_t) 1, (int64_t) 4 }) {
                        auto run_fused_gu = [&](int64_t router_e, int64_t gu_e, int64_t down_e, int64_t tbl_e) -> bool {
                            struct ggml_init_params wp = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
                            struct ggml_context * wctx = ggml_init(wp);
                            struct ggml_context * gctx = ggml_init(wp);
                            ggml_tensor * sw_in  = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, L);            ggml_set_name(sw_in,  "blk.0.in_bn.weight");
                            ggml_tensor * sw_gu  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, L, 2 * FF, gu_e); ggml_set_name(sw_gu,  "blk.0.exp_gu.weight");
                            ggml_tensor * sw_ed  = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, FF, L, down_e);   ggml_set_name(sw_ed,  "blk.0.exp_d.weight");
                            ggml_tensor * sw_g   = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, router_e);     ggml_set_name(sw_g,   "blk.0.ffn_gate_inp.weight");
                            ggml_tensor * sw_tbl = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, tbl_e);        ggml_set_name(sw_tbl, "blk.0.ffn_post_exp_norm.weight");
                            ggml_tensor * sw_out = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, L, D);            ggml_set_name(sw_out, "blk.0.fgu_out.weight");
                            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_cpu_buffer_type());
                            ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                            ggml_tensor * sx   = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, D, tok); ggml_set_name(sx, "sx");
                            ggml_tensor * sids = use_argsort
                                ? ggml_argsort_top_k(gctx, ggml_mul_mat(gctx, sw_g, sx), (int) k_u)
                                : ggml_new_tensor_2d(gctx, GGML_TYPE_I32, k_u, tok);
                            if (!use_argsort) ggml_set_name(sids, "sids");
                            ggml_tensor * slat = ggml_reshape_3d(gctx, ggml_mul_mat(gctx, sw_in, sx), L, 1, tok);
                            ggml_tensor * sgu  = ggml_mul_mat_id(gctx, sw_gu, slat, sids);
                            ggml_tensor * sgv  = ggml_view_3d(gctx, sgu, FF, sgu->ne[1], sgu->ne[2], sgu->nb[1], sgu->nb[2], 0);
                            ggml_tensor * suv  = ggml_view_3d(gctx, sgu, FF, sgu->ne[1], sgu->ne[2], sgu->nb[1], sgu->nb[2], (size_t) FF * sgu->nb[0]);
                            if (nested_up_id) {
                                // Nested identity view over nonzero-offset fused up split (ggml accumulates view_offs).
                                suv = ggml_view_3d(gctx, suv, FF, suv->ne[1], suv->ne[2], suv->nb[1], suv->nb[2], 0);
                            }
                            ggml_tensor * sact = ggml_swiglu_split(gctx, sgv, suv);
                            ggml_tensor * sdn  = ggml_mul_mat_id(gctx, sw_ed, sact, sids);
                            ggml_tensor * ids_c = ggml_is_contiguous(sids) ? sids : ggml_cont(gctx, sids);
                            ggml_tensor * sgath = ggml_reshape_3d(gctx, ggml_get_rows(gctx, sw_tbl, ggml_reshape_1d(gctx, ids_c, k_u * tok)), L, k_u, tok);
                            ggml_tensor * snrm  = ggml_mul(gctx, ggml_rms_norm(gctx, sdn, 1e-5f), sgath);
                            ggml_tensor * sred  = (k_u == 1)
                                ? ggml_cont(gctx, ggml_view_2d(gctx, snrm, L, tok, snrm->nb[2], 0))
                                : ggml_reshape_2d(gctx, ggml_sum_rows(gctx, ggml_cont(gctx, ggml_permute(gctx, snrm, 1, 0, 2, 3))), L, tok);
                            ggml_tensor * sout  = ggml_mul_mat(gctx, sw_out, sred);
                            ggml_cgraph * sgf   = ggml_new_graph_custom(gctx, 512, false);
                            ggml_build_forward_expand(sgf, sout);

                            amp::GraphInspector sgi;
                            sgi.reset(/*require_weights_buffer=*/true);
                            sgi.set_allowed_weight_names({ "blk.0.in_bn.weight", "blk.0.exp_gu.weight", "blk.0.exp_d.weight",
                                                           "blk.0.ffn_gate_inp.weight", "blk.0.ffn_post_exp_norm.weight", "blk.0.fgu_out.weight" });
                            sgi.inspect_cgraph(sgf);
                            const amp::AmpTopology stopo = sgi.finalize();
                            bool out_bn = false;
                            for (const auto & tr : stopo.tensors) {
                                if (tr.name == "blk.0.fgu_out.weight" && (tr.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK)) out_bn = true;
                            }
                            ggml_backend_buffer_free(wbuf);
                            ggml_free(gctx);
                            ggml_free(wctx);
                            return out_bn;
                        };
                        check(run_fused_gu(E,     E,     E,     E),     "M1-R9D/R10 (fused gate_up split + nested id): 8/8/8 accepts");
                        check(!run_fused_gu(E,    E + 1, E,     E),     "M1-R9D/R10 (fused gate_up split + nested id): 8/9/8 rejects");
                        check(!run_fused_gu(E + 1, E,    E + 1, E + 1), "M1-R9D/R10 (fused gate_up split + nested id): 9/8/9 rejects");
                    }
                }
            }
        }
    }

    // [M2e] Name fallback restricted strictly to 2D weight stems (rejects 1D norms/biases & arbitrary substrings)
    check((amp::amp_classify_tensor_role("blk.3.ffn_latent_up_norm.weight", 768, 1, 1) & amp::AMP_ROLE_MOE_BOTTLENECK) == 0u,
          "M2: 1D ffn_latent_up_norm.weight is NOT matched by name fallback");
    check((amp::amp_classify_tensor_role("blk.3.ffn_latent_up_bias", 768, 1, 1) & amp::AMP_ROLE_MOE_BOTTLENECK) == 0u,
          "M2: 1D ffn_latent_up_bias is NOT matched by name fallback");
    check((amp::amp_classify_tensor_role("blk.3.ffn_latent_up_extra.weight", 768, 3072, 1) & amp::AMP_ROLE_MOE_BOTTLENECK) == 0u,
          "M2: arbitrary substring ffn_latent_up_extra.weight is NOT matched by name fallback");
    check((amp::amp_classify_tensor_role("blk.3.ffn_latent_up.weight", 768, 3072, 1) & amp::AMP_ROLE_MOE_BOTTLENECK) != 0u,
          "M2: exact 2D stem .ffn_latent_up.weight matches cleanly");

    ggml_free(ctx);
    printf("  [done] test_graph_bottleneck_detection\n");
}

// -------------------------------------------------------------------------------------------------
// 2. Full 56/56 Nano trunk ffn_latent_* detection & pre-expert reservation + M3/M4 strictness
// -------------------------------------------------------------------------------------------------
static void test_nano_56_latents_reserved_before_experts() {
    const std::vector<int> moe_layers = {
        3, 4, 5, 6, 7, 8, 9, 10,
        12, 13, 14, 15, 16, 17, 18, 19,
        20, 22, 23, 24, 26, 27, 28,
        29, 30, 31, 33, 34
    }; // exactly 28 trunk MoE layers -> 56 ffn_latent_up/down tensors
    check(moe_layers.size() == 28u, "28 trunk MoE layers fixture");

    std::vector<amp::AmpAllocTensorInfo> tensors;
    std::vector<amp::AmpProbeRecord> probes;
    auto add_t = [&](const std::string & name, int64_t K, int64_t M, int64_t E, ggml_type st, uint64_t ext_fixed = 0) {
        amp::AmpAllocTensorInfo ti;
        ti.name = name; ti.ne[0] = K; ti.ne[1] = M; ti.ne[2] = E; ti.ne[3] = 1;
        ti.src_type = st;
        ti.src_nbytes = (uint64_t) amp::amp_exact_tensor_nbytes(st, K, M, E);
        ti.layer_idx = amp::amp_parse_layer_idx(name);
        ti.role_flags = amp::amp_classify_tensor_role(name, K, M, E);
        ti.is_moe_3d = (E > 1 && name.find("_exps") != std::string::npos);
        ti.is_linear = true;
        ti.observed = true;
        ti.external_fixed_bytes = ext_fixed;
        tensors.push_back(ti);
        amp::AmpProbeRecord pr;
        pr.tensor_name = name; pr.probe_rel_mse = 0.01; pr.delta_kld = 0.0005;
        pr.layer_idx = ti.layer_idx; pr.is_measured = 1u;
        probes.push_back(pr);
    };

    add_t("token_embd.weight", 3072, 262144, 1, GGML_TYPE_BF16);
    add_t("output.weight",     3072, 262144, 1, GGML_TYPE_BF16);
    add_t("blk.1.ffn_up.weight",   3072, 12288, 1, GGML_TYPE_BF16);
    add_t("blk.1.ffn_down.weight", 12288, 3072, 1, GGML_TYPE_BF16);

    const uint64_t exp_ext = 1100ULL * 1024ULL * 1024ULL;
    size_t n_detected_bn = 0;
    for (int L : moe_layers) {
        const std::string p = "blk." + std::to_string(L) + ".";
        add_t(p + "ffn_gate_inp.weight",    3072,  512, 1, GGML_TYPE_BF16);
        add_t(p + "ffn_latent_down.weight", 3072,  768, 1, GGML_TYPE_BF16);
        add_t(p + "ffn_latent_up.weight",    768, 3072, 1, GGML_TYPE_BF16);
        add_t(p + "ffn_up_shexp.weight",    3072, 4096, 1, GGML_TYPE_BF16);
        add_t(p + "ffn_down_shexp.weight",  4096, 3072, 1, GGML_TYPE_BF16);
        add_t(p + "ffn_up_exps.weight",      768, 4096, 512, GGML_TYPE_MXFP4, exp_ext);
        add_t(p + "ffn_down_exps.weight",   4096,  768, 512, GGML_TYPE_MXFP4, exp_ext);
    }
    for (const auto & ti : tensors) {
        if ((ti.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK) != 0u) ++n_detected_bn;
    }
    check(n_detected_bn == 56u, "exactly 56/56 Nano ffn_latent_up/down tensors detected as AMP_ROLE_MOE_BOTTLENECK");

    auto run_mode = [&](amp::AmpLatentFormat lf, bool allow_exp = false) {
        amp::AmpAllocOptions o;
        o.target_bpw = 4.5;
        o.n_layers_total = 40;
        o.protect_agentic = true;
        o.keep_structural_full = true;
        o.latent_fmt = lf;
        o.allow_exp_formats = allow_exp;
        o.require_measured_probes = true;
        return amp::amp_allocate_mixed_precision(tensors, nullptr, &probes, o);
    };

    const auto r_auto   = run_mode(amp::AMP_LATENT_FMT_AUTO);
    const auto r_ai65nl = run_mode(amp::AMP_LATENT_FMT_AI65NL);
    const auto r_ai8h   = run_mode(amp::AMP_LATENT_FMT_AI8H);
    const auto r_bf16   = run_mode(amp::AMP_LATENT_FMT_BF16);
    const auto r_off    = run_mode(amp::AMP_LATENT_FMT_OFF, /*allow_exp=*/false);

    check(r_auto.ok && r_ai65nl.ok && r_ai8h.ok && r_bf16.ok && r_off.ok, "all --latent-fmt modes allocate cleanly");

    size_t auto_ge65 = 0, n_ai65 = 0, n_ai8h = 0, n_bf16 = 0, off_sub65 = 0;
    for (int L : moe_layers) {
        for (const char * sfx : { ".ffn_latent_down.weight", ".ffn_latent_up.weight" }) {
            const std::string nm = "blk." + std::to_string(L) + sfx;
            const ggml_type ta = r_auto.target_types.at(nm);
            if (amp::amp_format_eff_bpw(ta) >= 6.5 && !amp::amp_is_experimental_format(ta)) ++auto_ge65;
            if (r_ai65nl.target_types.at(nm) == GGML_TYPE_AI65NL && r_ai65nl.fixed_tensors.count(nm)) ++n_ai65;
            if (r_ai8h.target_types.at(nm)   == GGML_TYPE_AI8H   && r_ai8h.fixed_tensors.count(nm))   ++n_ai8h;
            if (r_bf16.target_types.at(nm)   == GGML_TYPE_BF16   && r_bf16.fixed_tensors.count(nm))   ++n_bf16;
            if (amp::amp_format_eff_bpw(r_off.target_types.at(nm)) < 6.5) ++off_sub65;
        }
    }
    check(auto_ge65 == 56u, "AUTO mode protects 56/56 latents >= 6.5 bpw with zero experimental types");
    check(n_ai65 == 56u,    "--latent-fmt ai65nl pins 56/56 latents to AI65NL in fixed_bytes (reserved before experts)");
    check(n_ai8h == 56u,    "--latent-fmt ai8h   pins 56/56 latents to AI8H   in fixed_bytes (reserved before experts)");
    check(n_bf16 == 56u,    "--latent-fmt bf16   pins 56/56 latents to BF16   in fixed_bytes (reserved before experts)");
    check(off_sub65 > 0u,   "--latent-fmt off (with identical allow_exp=false) reproduces unprotected latent downgrade");

    // [M3] Verify --latent-fmt off against independent parent-derived golden invariants (NOT double-calling the
    // new allocator!): parent 27e553f9e classifies <2M latents as AMP_ROLE_STRUCTURAL (BF16 under
    // keep_structural_full=true, Q8_0 under false) and >=2M latents as regular FFN (early blk.0..7 floor=4.0,
    // middle blk.8..37 floor=3.0 at 4.5 bpw, final blk.38..39 floor=4.0, gamma=1.12 on down / 0.88 on up).
    {
        check(r_off.min_bpw_floors.at("blk.3.ffn_latent_down.weight")  == 4.0 &&
              r_off.min_bpw_floors.at("blk.12.ffn_latent_down.weight") == 3.0 &&
              r_off.min_bpw_floors.at("blk.34.ffn_latent_down.weight") == 3.0,
              "M3-R3: --latent-fmt off restores parent golden BPW floors (early blk.3=4.0, mid blk.12=3.0, deep blk.34=3.0, no 6.5 floor)");
        auto make_small_lat = [&]() {
            amp::AmpAllocTensorInfo t;
            t.name = "blk.10.ffn_latent_up.weight"; t.ne[0] = 1024; t.ne[1] = 512; t.ne[2] = 1; t.ne[3] = 1;
            t.src_type = GGML_TYPE_BF16; t.layer_idx = 10; t.is_linear = true; t.observed = true;
            t.role_flags = amp::amp_classify_tensor_role(t.name, 1024, 512, 1);
            return std::vector<amp::AmpAllocTensorInfo>{ t };
        };
        amp::AmpAllocOptions o_p1, o_p2;
        o_p1.target_bpw = 4.5; o_p1.n_layers_total = 40; o_p1.keep_structural_full = true;
        o_p1.latent_fmt = amp::AMP_LATENT_FMT_OFF; o_p1.require_measured_probes = false;
        o_p2 = o_p1; o_p2.keep_structural_full = false;
        const auto rp1 = amp::amp_allocate_mixed_precision(make_small_lat(), nullptr, nullptr, o_p1);
        const auto rp2 = amp::amp_allocate_mixed_precision(make_small_lat(), nullptr, nullptr, o_p2);
        const uint64_t expected_bf16 = (uint64_t) GGML_PAD(amp::amp_exact_tensor_nbytes(GGML_TYPE_BF16, 1024, 512, 1), 32);
        const uint64_t expected_q8   = (uint64_t) GGML_PAD(amp::amp_exact_tensor_nbytes(GGML_TYPE_Q8_0, 1024, 512, 1), 32);
        check(rp1.ok && rp1.target_types.at("blk.10.ffn_latent_up.weight") == GGML_TYPE_BF16 && rp1.fixed_bytes == expected_bf16 &&
              rp2.ok && rp2.target_types.at("blk.10.ffn_latent_up.weight") == GGML_TYPE_Q8_0 && rp2.fixed_bytes == expected_q8,
              "M3-R3: --latent-fmt off restores exact parent golden structural behavior on <2M latent (BF16 / Q8_0)");
        check(!amp::amp_unobserved_encodable_name("blk.0.ffn_latent_up.weight") &&
              !amp::amp_unobserved_encodable_name("blk.0.moe_latent_down.weight") &&
              !amp::amp_unobserved_encodable_name("blk.0.ffn_routed_up.weight"),
              "N3: amp_unobserved_encodable_name does not expand unobserved latent eligibility under --latent-fmt off");
    }

    // [M3] Legacy .ampcal topology with BOTH bits set (role_flags = 1088 = STRUCTURAL | MOE_BOTTLENECK) on tiny latent (<2M)
    {
        std::vector<amp::AmpAllocTensorInfo> tiny_ts;
        std::vector<amp::AmpProbeRecord> tiny_pr;
        amp::AmpTopology legacy_topo;
        auto push_tiny = [&](const std::string & nm, int64_t K, int64_t M, uint32_t topo_flags) {
            amp::AmpAllocTensorInfo ti;
            ti.name = nm; ti.ne[0] = K; ti.ne[1] = M; ti.ne[2] = 1; ti.ne[3] = 1;
            ti.src_type = GGML_TYPE_BF16; ti.layer_idx = 0;
            ti.role_flags = amp::amp_classify_tensor_role(nm, K, M, 1);
            ti.is_linear = true; ti.observed = true;
            tiny_ts.push_back(ti);
            amp::AmpTensorRecord tr; tr.name = nm; tr.ne[0] = K; tr.ne[1] = M; tr.ne[2] = 1; tr.ne[3] = 1;
            tr.layer_idx = 0; tr.role_flags = topo_flags;
            legacy_topo.tensors.push_back(tr);
            amp::AmpProbeRecord pr; pr.tensor_name = nm; pr.delta_kld = 0.002; pr.probe_rel_mse = 0.01; pr.layer_idx = 0; pr.is_measured = 1u;
            tiny_pr.push_back(pr);
        };
        push_tiny("blk.0.ffn_up.weight", 512, 4096, amp::AMP_ROLE_FFN);
        push_tiny("blk.0.ffn_latent_down.weight", 512, 256, amp::AMP_ROLE_STRUCTURAL | amp::AMP_ROLE_MOE_BOTTLENECK); // role_flags=1088!

        amp::AmpAllocOptions o_t;
        o_t.target_bpw = 4.5; o_t.n_layers_total = 1;
        o_t.keep_structural_full = true; o_t.require_measured_probes = true;
        o_t.latent_fmt = amp::AMP_LATENT_FMT_AI65NL;
        const auto rt_65 = amp::amp_allocate_mixed_precision(tiny_ts, &legacy_topo, &tiny_pr, o_t);
        check(rt_65.ok && rt_65.target_types.at("blk.0.ffn_latent_down.weight") == GGML_TYPE_AI65NL,
              "M3: legacy role_flags=1088 tiny latent with --keep-structural-full respects --latent-fmt ai65nl (not forced BF16)");
        o_t.latent_fmt = amp::AMP_LATENT_FMT_AUTO;
        const auto rt_auto = amp::amp_allocate_mixed_precision(tiny_ts, &legacy_topo, &tiny_pr, o_t);
        check(rt_auto.ok && rt_auto.target_types.at("blk.0.ffn_latent_down.weight") != GGML_TYPE_BF16 &&
              amp::amp_format_eff_bpw(rt_auto.target_types.at("blk.0.ffn_latent_down.weight")) >= 6.5,
              "M3: legacy role_flags=1088 tiny latent under AUTO clears size-derived STRUCTURAL bit");
        o_t.latent_fmt = amp::AMP_LATENT_FMT_OFF;
        const auto rt_off = amp::amp_allocate_mixed_precision(tiny_ts, &legacy_topo, &tiny_pr, o_t);
        check(rt_off.ok && rt_off.target_types.at("blk.0.ffn_latent_down.weight") == GGML_TYPE_BF16,
              "M3: legacy role_flags=1088 tiny latent under OFF restores legacy <2M STRUCTURAL BF16");
    }

    // [M4] Strict explicit --latent-fmt pinning: reject incompatible sources/shapes, accept identical target source,
    // and strictly validate unobserved bottlenecks WITHOUT forcing is_linear=true!
    {
        auto make_one = [&](ggml_type st, int64_t K, int64_t M, bool observed, bool is_lin) {
            amp::AmpAllocTensorInfo ti;
            ti.name = "blk.0.ffn_latent_up.weight"; ti.ne[0] = K; ti.ne[1] = M; ti.ne[2] = 1; ti.ne[3] = 1;
            ti.src_type = st; ti.layer_idx = 0; ti.role_flags = amp::AMP_ROLE_MOE_BOTTLENECK;
            ti.is_linear = is_lin; ti.observed = observed;
            return std::vector<amp::AmpAllocTensorInfo>{ ti };
        };
        amp::AmpAllocOptions o_m4;
        o_m4.target_bpw = 4.5; o_m4.n_layers_total = 1; o_m4.require_measured_probes = false;
        o_m4.latent_fmt = amp::AMP_LATENT_FMT_BF16;
        const auto r_f16_bf16 = amp::amp_allocate_mixed_precision(make_one(GGML_TYPE_F16, 768, 3072, true, true), nullptr, nullptr, o_m4);
        check(!r_f16_bf16.ok && r_f16_bf16.error_msg.find("ffn_latent_up.weight") != std::string::npos,
              "M4: explicit --latent-fmt bf16 rejects F16 source instead of silent KEEP");

        // Regression test: unobserved F16 latent with is_linear=false MUST STILL be rejected under bf16!
        const auto r_unobs_f16 = amp::amp_allocate_mixed_precision(make_one(GGML_TYPE_F16, 768, 3072, /*observed=*/false, /*is_lin=*/false), nullptr, nullptr, o_m4);
        check(!r_unobs_f16.ok && r_unobs_f16.error_msg.find("bf16") != std::string::npos,
              "M4: unobserved F16 latent with is_linear=false rejected under --latent-fmt bf16 (never bypasses to KEEP)");

        o_m4.latent_fmt = amp::AMP_LATENT_FMT_AI65NL;
        const auto r_bad_k = amp::amp_allocate_mixed_precision(make_one(GGML_TYPE_BF16, 100, 3072, true, true), nullptr, nullptr, o_m4);
        check(!r_bad_k.ok && r_bad_k.error_msg.find("ffn_latent_up.weight") != std::string::npos,
              "M4: explicit --latent-fmt ai65nl rejects K=100 incompatible shape instead of silent Q6_K/Q8_0 fallback");
        const auto r_id_65 = amp::amp_allocate_mixed_precision(make_one(GGML_TYPE_AI65NL, 768, 3072, true, true), nullptr, nullptr, o_m4);
        check(r_id_65.ok && r_id_65.target_types.at("blk.0.ffn_latent_up.weight") == GGML_TYPE_AI65NL,
              "M4: identical AI65NL source accepted under --latent-fmt ai65nl (not rejected as upsampling)");

        o_m4.latent_fmt = amp::AMP_LATENT_FMT_AI8H;
        const auto r_upsample = amp::amp_allocate_mixed_precision(make_one(GGML_TYPE_MXFP4, 768, 3072, true, true), nullptr, nullptr, o_m4);
        check(!r_upsample.ok && r_upsample.error_msg.find("upsample") != std::string::npos,
              "M4: explicit --latent-fmt ai8h rejects narrower MXFP4 source (preserves no-upsample policy)");
        const auto r_id_8h = amp::amp_allocate_mixed_precision(make_one(GGML_TYPE_AI8H, 768, 3072, true, true), nullptr, nullptr, o_m4);
        check(r_id_8h.ok && r_id_8h.target_types.at("blk.0.ffn_latent_up.weight") == GGML_TYPE_AI8H,
              "M4: identical AI8H source accepted under --latent-fmt ai8h (not rejected as upsampling)");

        const auto r_unobs = amp::amp_allocate_mixed_precision(make_one(GGML_TYPE_BF16, 768, 3072, /*observed=*/false, /*is_lin=*/false), nullptr, nullptr, o_m4);
        check(r_unobs.ok && r_unobs.target_types.at("blk.0.ffn_latent_up.weight") == GGML_TYPE_AI8H &&
              r_unobs.fixed_tensors.count("blk.0.ffn_latent_up.weight") == 1u,
              "M4: explicit --latent-fmt ai8h pins unobserved bottleneck tensors even when is_linear=false");
    }

    // [M6-R3] Checked row-size multiplication in amp_exact_tensor_nbytes (never wraps K * type_size to nonzero!)
    {
        const int64_t k_f32_wrap = ((int64_t) 1 << 62) + 1;
        const int64_t k_q8_big   = 32LL * (std::numeric_limits<int64_t>::max() / 32LL);
        check(amp::amp_exact_tensor_nbytes(GGML_TYPE_F32,  k_f32_wrap, 1, 1) == 0u &&
              amp::amp_exact_tensor_nbytes(GGML_TYPE_Q8_0, k_q8_big,   2, 1) == 0u,
              "M6-R3: amp_exact_tensor_nbytes rejects overflowing row multiplication (never wraps to nonzero bytes)");
        amp::AmpAllocTensorInfo tw;
        tw.name = "blk.0.bad_row_mul.weight"; tw.ne[0] = k_f32_wrap; tw.ne[1] = 1; tw.ne[2] = 1; tw.ne[3] = 1;
        tw.src_type = GGML_TYPE_F32; tw.layer_idx = 0; tw.is_linear = false; tw.observed = true;
        amp::AmpAllocOptions ow; ow.target_bpw = 4.5; ow.require_measured_probes = false;
        const auto rw_res = amp::amp_allocate_mixed_precision({ tw }, nullptr, nullptr, ow);
        check(!rw_res.ok && rw_res.error_msg.find("overflow") != std::string::npos,
              "M6-R3: allocator rejects overflowing F32 row size instead of wrapping to 4 bytes");
    }

    const double GiB = 1073741824.0;
    const double d_65_8h   = (double) (r_ai8h.fixed_bytes - r_ai65nl.fixed_bytes) / GiB;
    const double d_8h_bf16 = (double) (r_bf16.fixed_bytes - r_ai8h.fixed_bytes)   / GiB;
    check(std::fabs(d_65_8h   - 0.0250) < 0.001, "AI65NL -> AI8H latent fixed delta matches exact +0.025 GiB");
    check(std::fabs(d_8h_bf16 - 0.1192) < 0.001, "AI8H -> BF16 latent fixed delta matches exact +0.119 GiB");
    printf("  [done] test_nano_56_latents_reserved_before_experts (56/56 protected; AI65NL->AI8H=+%.4f GiB, AI8H->BF16=+%.4f GiB)\n",
           d_65_8h, d_8h_bf16);
}

// -------------------------------------------------------------------------------------------------
// 3. Library unit test: layer-normalized ranking vs raw synthetic L.energy (CLI does not populate L.energy)
// -------------------------------------------------------------------------------------------------
static void test_layer_normalized_ranking_g1_g4() {
    const int n_cold_per_layer = 344;
    const int n_top = 963;
    std::mt19937 rng(20261220u);
    // Portable log-normal(0, 0.85): std::lognormal_distribution is implementation-defined (libstdc++ and MSVC draw
    // different values from the same engine), so build it from the raw mt19937 output, which the standard fixes.
    auto lnorm_d = [](std::mt19937 & g) -> double {
        const double u1 = ((double) g() + 0.5) / 4294967296.0;
        const double u2 = ((double) g() + 0.5) / 4294967296.0;
        const double z  = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
        return std::exp(0.85 * z);
    };

    struct GrpSpec { int base_l; double mean_energy; double emp_sens; };
    const GrpSpec specs[4] = {
        {  3,  45.0, 0.80 },
        { 12,   6.0, 2.02 },
        { 20, 110.0, 1.37 },
        { 29, 550.0, 1.15 },
    };

    std::vector<amp::AmpM5LayerInput> layers_flat, layers_emp;
    for (int g = 0; g < 4; ++g) {
        for (int k = 0; k < 7; ++k) {
            amp::AmpM5LayerInput L;
            L.layer_idx = specs[g].base_l + k;
            L.sens = 1.0;
            L.usage.resize((size_t) n_cold_per_layer);
            L.err_hot.assign((size_t) n_cold_per_layer, 0.0);
            L.err_cold.resize((size_t) n_cold_per_layer);
            L.energy.resize((size_t) n_cold_per_layer);
            for (int e = 0; e < n_cold_per_layer; ++e) {
                L.usage[(size_t) e]    = 500.0 + 15000.0 / std::pow((double) (e + 1), 0.7);
                L.err_cold[(size_t) e] = 0.15 + 0.05 * ((e % 7) / 6.0);
                L.energy[(size_t) e]   = specs[g].mean_energy * lnorm_d(rng);
            }
            layers_flat.push_back(L);
            L.sens = specs[g].emp_sens;
            layers_emp.push_back(std::move(L));
        }
    }

    auto grp_of = [](int layer) -> int {
        if (layer <= 10) return 0;
        if (layer <= 19) return 1;
        if (layer <= 28) return 2;
        return 3;
    };

    amp::AmpM5AllocOptions o_raw;
    o_raw.bytes_hot = 3342336; o_raw.bytes_cold = 2015232;
    o_raw.layer_norm_ranking = false;
    const auto r_raw = amp::amp_m5_rank_experts(layers_flat, o_raw);
    std::array<int, 4> c_raw{ 0, 0, 0, 0 };
    for (int i = 0; i < n_top; ++i) c_raw[(size_t) grp_of(r_raw[(size_t) i].layer_idx)]++;

    amp::AmpM5AllocOptions o_ln = o_raw;
    o_ln.layer_norm_ranking = true;
    const auto r_ln = amp::amp_m5_rank_experts(layers_flat, o_ln);
    std::array<int, 4> c_ln{ 0, 0, 0, 0 };
    for (int i = 0; i < n_top; ++i) c_ln[(size_t) grp_of(r_ln[(size_t) i].layer_idx)]++;

    const auto r_emp = amp::amp_m5_rank_experts(layers_emp, o_ln);
    std::array<int, 4> c_emp{ 0, 0, 0, 0 };
    for (int i = 0; i < n_top; ++i) c_emp[(size_t) grp_of(r_emp[(size_t) i].layer_idx)]++;

    check(c_raw[1] == 0 && c_raw[3] > 675, "raw unnormalized ranking starves G2 (0/963) and dumps >70% into G4");
    check(c_ln[0] > 150 && c_ln[1] > 150 && c_ln[2] > 150 && c_ln[3] > 150,
          "layer-normalized ranking restores balanced G1/G2/G3/G4 picks (G2 >> 0)");
    check(c_emp[1] > c_emp[2] && c_emp[1] > c_emp[3] && c_emp[1] > c_emp[0],
          "layer-normalized + measured KLD sensitivity prioritizes highest-ROI G2");
    printf("  [done] test_layer_normalized_ranking_g1_g4 (raw=%d/%d/%d/%d, layernorm=%d/%d/%d/%d, ln+sens=%d/%d/%d/%d)\n",
           c_raw[0], c_raw[1], c_raw[2], c_raw[3], c_ln[0], c_ln[1], c_ln[2], c_ln[3], c_emp[0], c_emp[1], c_emp[2], c_emp[3]);
}

// -------------------------------------------------------------------------------------------------
// 4. Cache-miss-aware allocator + ALL B2 / M6 / M7 / M9 / M11 / M12 / M13 / M14 / perf regressions
// -------------------------------------------------------------------------------------------------
static void test_cache_miss_aware_allocator_and_adversarial_math() {
    const int64_t E = 256;
    const uint64_t b_hot  = 3342336ULL;
    const uint64_t b_cold = 2015232ULL;

    amp::AmpM5LayerInput L_low_pcie, L_thrash;
    L_low_pcie.layer_idx = 0; L_low_pcie.sens = 1.0;
    L_thrash.layer_idx   = 1; L_thrash.sens   = 1.0;
    L_low_pcie.usage.resize((size_t) E);    L_thrash.usage.resize((size_t) E);
    L_low_pcie.err_hot.assign((size_t) E, 0.0); L_thrash.err_hot.assign((size_t) E, 0.0);
    L_low_pcie.err_cold.resize((size_t) E); L_thrash.err_cold.resize((size_t) E);

    for (int64_t e = 0; e < E; ++e) {
        L_low_pcie.usage[(size_t) e]    = (e < 16) ? 20000.0 : ((e < 48) ? 600.0 : 120.0);
        L_low_pcie.err_cold[(size_t) e] = (e < 48) ? 0.60 : 0.05;
        L_thrash.usage[(size_t) e]    = (e < 16) ? 14000.0 : ((e < 80) ? 3200.0 : 120.0);
        L_thrash.err_cold[(size_t) e] = (e < 80) ? 0.13 : 0.05;
    }

    const uint64_t all_cold_b = 2ULL * (uint64_t) E * b_cold;
    amp::AmpM5AllocOptions base_opt;
    base_opt.bytes_hot  = b_hot;
    base_opt.bytes_cold = b_cold;
    base_opt.hot_step   = 16;
    base_opt.min_hot    = 16;
    base_opt.min_cold   = 16;
    base_opt.topk_per_token = 10.0;
    base_opt.budget_bytes = all_cold_b + (2ULL * 16ULL + 32ULL) * (b_hot - b_cold);
    base_opt.cache_bytes = 95ULL * b_cold;

    amp::AmpM5AllocOptions o_legacy = base_opt; o_legacy.pcie_cost_weight = 0.0;
    amp::AmpM5AllocOptions o_pcie   = base_opt; o_pcie.pcie_cost_weight   = 50.0;
    amp::AmpM5Plan p_legacy, p_pcie;
    std::string err;
    check(amp::amp_m5_plan_experts({ L_low_pcie, L_thrash }, o_legacy, p_legacy, &err), "legacy pure-byte plan succeeds");
    check(amp::amp_m5_plan_experts({ L_low_pcie, L_thrash }, o_pcie, p_pcie, &err), "cache-miss-aware plan succeeds");
    check(p_legacy.layers[1].n_hot > p_legacy.layers[0].n_hot, "legacy pure-byte mode blindly promotes thrashing layer 1");
    check(p_pcie.layers[0].n_hot > p_legacy.layers[0].n_hot,   "cache-miss-aware mode penalizes thrashing 2.5b->4b promotions");
    check(p_pcie.est_pcie_miss_bytes_plan < p_legacy.est_pcie_miss_bytes_plan,
          "cache-miss-aware plan has strictly lower estimated PCIe miss bytes/token than legacy pure-byte plan");

    // S4a vs 3.4 hard PCIe growth cap
    amp::AmpM5AllocOptions o_cap = o_pcie;
    o_cap.budget_bytes = all_cold_b + (2ULL * 16ULL + 96ULL) * (b_hot - b_cold);
    o_cap.max_pcie_growth = 0.01;
    amp::AmpM5Plan p_cap, p_uncap;
    amp::AmpM5AllocOptions o_uncap = o_cap; o_uncap.max_pcie_growth = 0.0;
    check(amp::amp_m5_plan_experts({ L_low_pcie, L_thrash }, o_uncap, p_uncap, &err), "uncapped S4a-budget plan succeeds");
    check(amp::amp_m5_plan_experts({ L_low_pcie, L_thrash }, o_cap, p_cap, &err), "max_pcie_growth capped plan succeeds");
    const double cap_growth = (p_cap.est_pcie_miss_bytes_plan - p_cap.est_pcie_miss_bytes_base) /
                              std::max(1.0, p_cap.est_pcie_miss_bytes_base);
    check(cap_growth <= 0.01 + 1e-9, "max_pcie_growth=0.01 holds PCIe miss-byte growth <= 1%");
    check(p_cap.n_hot_total < p_uncap.n_hot_total, "max_pcie_growth halts excessive 2.5b->4b promotions");

    // [B2] Zero-baseline max_pcie_growth cap + boundary-crossing finite cost evaluation 
    {
        amp::AmpM5LayerInput Lb2;
        Lb2.layer_idx = 0; Lb2.sens = 1.0;
        Lb2.usage = { 4.0, 3.0, 2.0, 1.0 };
        Lb2.err_hot = { 0.0, 0.0, 0.0, 0.0 };
        Lb2.err_cold = { 1.0, 1.0, 1.0, 1.0 };

        amp::AmpM5AllocOptions ob2;
        ob2.bytes_cold = 10; ob2.bytes_hot = 20;
        ob2.topk_per_token = 1.0;
        ob2.min_hot = 1; ob2.min_cold = 1; ob2.hot_step = 1;
        ob2.cache_bytes = 50; // mandatory hot = 1 -> active_ws = 20+10+10+10 = 50 == cache_cap -> base_miss == 0!
        ob2.budget_bytes = 60; // room for 1 optional promotion crossing active_ws=60 > 50!
        ob2.max_pcie_growth = 0.01;
        amp::AmpM5Plan pb2;
        check(amp::amp_m5_plan_experts({ Lb2 }, ob2, pb2, &err), "B2: zero-baseline capped plan runs cleanly");
        check(pb2.est_pcie_miss_bytes_base == 0.0 && pb2.est_pcie_miss_bytes_plan == 0.0 && pb2.n_hot_total == 1,
              "B2: max_pcie_growth rejects positive miss traffic from zero baseline (0 -> 0, n_hot=1)");

        // Boundary-crossing finite cost: without max_pcie_growth, exact finite miss (~1.9347) lowers step score
        // from pure-byte 3/10 = 0.30 down to 3/(10 + 50*1.9347) = 0.0281 < min_gain_per_cost=0.05!
        amp::AmpM5AllocOptions ob2_bc = ob2;
        ob2_bc.max_pcie_growth = 0.0;
        ob2_bc.pcie_cost_weight = 50.0;
        ob2_bc.min_gain_per_cost = 0.05;
        amp::AmpM5Plan pb2_bc;
        check(amp::amp_m5_plan_experts({ Lb2 }, ob2_bc, pb2_bc, &err), "B2: boundary-crossing cost evaluation runs cleanly");
        check(pb2_bc.n_hot_total == 1 && pb2_bc.stop_reason == "min_gain_per_cost",
              "B2: crossing fully-resident boundary charges finite miss traffic instead of zero derivative");
    }

    // [M7] Extreme-skew 10^12 bracket  + finite-difference Che-LRU derivative check
    {
        amp::AmpM5LayerInput Lm7;
        Lm7.layer_idx = 0; Lm7.sens = 1.0;
        Lm7.usage = { 1e12, 1.0, 0.0, 0.0 };
        Lm7.err_hot = { 0.0, 0.0, 0.0, 0.0 };
        Lm7.err_cold = { 1.0, 1.0, 1.0, 1.0 };
        amp::AmpM5AllocOptions om7;
        om7.bytes_cold = 10; om7.bytes_hot = 20;
        om7.topk_per_token = 1.0;
        om7.min_hot = 1; om7.min_cold = 1; om7.hot_step = 1;
        om7.cache_bytes = 25; om7.budget_bytes = 50;
        amp::AmpM5Plan pm7;
        check(amp::amp_m5_plan_experts({ Lm7 }, om7, pm7, &err), "M7: extreme-skew 1e12 Che-LRU solve succeeds");
        const double want_miss = 5.0e-12;
        check(std::fabs(pm7.est_pcie_miss_bytes_base - want_miss) <= 5.0e-14,
              "M7: extreme-skew [1e12,1,0,0] Che-LRU root matches 5.0e-12 within 1% (not 9.99e-12)");

        // Central-difference derivative check on a non-trivial active distribution (O(h^2) accuracy < 1e-10)
        amp::AmpM5LayerInput Lfd;
        Lfd.layer_idx = 0; Lfd.sens = 1.0;
        Lfd.usage = { 50.0, 30.0, 15.0, 5.0 };
        Lfd.err_hot = { 0.0, 0.0, 0.0, 0.0 };
        Lfd.err_cold = { 1.0, 1.0, 1.0, 1.0 };
        amp::AmpM5AllocOptions ofd;
        ofd.bytes_cold = 1000000; ofd.bytes_hot = 2000000;
        ofd.topk_per_token = 1.0; ofd.min_hot = 1; ofd.min_cold = 1; ofd.hot_step = 1;
        ofd.cache_bytes = 2500000; ofd.budget_bytes = 4ULL * ofd.bytes_cold + (ofd.bytes_hot - ofd.bytes_cold);
        amp::AmpM5Plan pfd_m, pfd_p;
        amp::AmpM5AllocOptions ofd_m = ofd; ofd_m.bytes_hot -= 1; ofd_m.budget_bytes -= 1;
        amp::AmpM5AllocOptions ofd_p = ofd; ofd_p.bytes_hot += 1; ofd_p.budget_bytes += 1;
        check(amp::amp_m5_plan_experts({ Lfd }, ofd_m, pfd_m, &err) &&
              amp::amp_m5_plan_experts({ Lfd }, ofd_p, pfd_p, &err), "M7 FD +/-1B succeeds");
        const double fd_dM_ds0 = 0.5 * (pfd_p.est_pcie_miss_bytes_base - pfd_m.est_pcie_miss_bytes_base);
        // Independent analytical check for s=[2e6,1e6,1e6,1e6], f=[0.5,0.3,0.15,0.05], C=2.5e6
        const double f[4] = { 0.5, 0.3, 0.15, 0.05 };
        const double s[4] = { 2e6, 1e6, 1e6, 1e6 };
        double lo = 0.0, hi = 100.0;
        for (int it = 0; it < 100; ++it) {
            double mid = 0.5 * (lo + hi), occ = 0.0;
            for (int k = 0; k < 4; ++k) occ += (-std::expm1(-f[k] * mid)) * s[k];
            if (occ < 2.5e6) lo = mid; else hi = mid;
        }
        const double tau = 0.5 * (lo + hi);
        double m1 = 0.0, m2 = 0.0;
        for (int k = 0; k < 4; ++k) {
            const double t = f[k] * std::exp(-f[k] * tau) * s[k];
            m1 += t; m2 += f[k] * t;
        }
        const double ana_dM_ds0 = f[0] * std::exp(-f[0] * tau) + (-std::expm1(-f[0] * tau)) * (m2 / m1);
        check(std::fabs(fd_dM_ds0 - ana_dM_ds0) < 1e-8, "M7: finite-difference dM/ds_0 matches analytical Che-LRU derivative (< 1e-8)");
    }

    // [M9] Exact Dinkelbach batch step  + cap-rejection retry
    {
        amp::AmpM5LayerInput Lm9;
        Lm9.layer_idx = 0; Lm9.sens = 1.0;
        Lm9.usage    = { 50.0, 50.0, 1.0, 800.0, 1.0, 98.0 };
        Lm9.err_hot  = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        Lm9.err_cold = { 4.0, 4.0, 100.0, 0.05, 1.0, 0.0 };
        amp::AmpM5AllocOptions om9;
        om9.bytes_cold = 10; om9.bytes_hot = 20;
        om9.hot_step = 2; om9.min_hot = 2; om9.min_cold = 2;
        om9.topk_per_token = 1.0;
        om9.layer_norm_ranking = false;
        om9.pcie_cost_weight = 50.0;
        om9.cache_bytes = 1;
        om9.budget_bytes = 6 * 10 + 4 * 10; // mandatory 2 + 1 optional step of 2
        om9.min_gain_per_cost = 1.0;
        amp::AmpM5Plan pm9;
        check(amp::amp_m5_plan_experts({ Lm9 }, om9, pm9, &err), "M9: Dinkelbach fixed-cardinality step succeeds");
        check(pm9.layers[0].is_hot == std::vector<uint8_t>({ 1, 1, 1, 0, 1, 0 }),
              "M9: Dinkelbach selects optimal pair {2,4} (eff ~4.80 > 1.0) instead of suboptimal {2,3} (eff ~0.34)");

        // Cap-rejection retry within same layer: expert 2 (high freq) exceeds 0.5% cap, while expert 3 (low freq) fits!
        amp::AmpM5LayerInput Lretry;
        Lretry.layer_idx = 0; Lretry.sens = 1.0;
        Lretry.usage    = { 500.0, 400.0, 300.0, 5.0, 2.0, 1.0 };
        Lretry.err_hot  = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        Lretry.err_cold = { 1.0, 1.0, 5.0, 1.0, 0.5, 0.5 };
        amp::AmpM5AllocOptions oret;
        oret.bytes_cold = 100; oret.bytes_hot = 200;
        oret.hot_step = 1; oret.min_hot = 1; oret.min_cold = 1;
        oret.topk_per_token = 1.0; oret.pcie_cost_weight = 1.0; // low weight so unconstrained prefers high-freq expert 1/2
        oret.cache_bytes = 300; oret.budget_bytes = 6 * 100 + 2 * 100;
        oret.max_pcie_growth = 0.05; // +5% cap: expert 0/1 spike miss traffic >> 5%, while expert 3 (~2.3%) fits!
        amp::AmpM5Plan pret;
        check(amp::amp_m5_plan_experts({ Lretry }, oret, pret, &err), "M9: cap-constrained retry runs cleanly");
        check(pret.n_hot_total == 2 && pret.layers[0].is_hot[3] == 1u,
              "M9: after growth-cap rejection, allocator retries feasible lower-PCIe alternative in the same layer");
    }

    // [M11] Legacy bit-exactness tie test  + input-order determinism
    {
        amp::AmpM5LayerInput Lm11;
        Lm11.layer_idx = 0; Lm11.sens = 2.0 / 3.0;
        Lm11.usage    = { 4.0, 3.0, 2.0, 1.0 };
        Lm11.err_hot  = { 0.0, 0.0, 0.0, 0.0 };
        Lm11.err_cold = { 0.03, 0.04, 0.0, 0.0 };
        amp::AmpM5AllocOptions om11;
        om11.bytes_cold = 10; om11.bytes_hot = 20;
        om11.hot_step = 1; om11.min_hot = 1; om11.min_cold = 1;
        om11.budget_bytes = 4 * 10 + 1 * 10;
        om11.layer_norm_ranking = false;
        om11.pcie_cost_weight = 0.0;
        amp::AmpM5Plan pm11;
        check(amp::amp_m5_plan_experts({ Lm11 }, om11, pm11, &err), "M11: legacy tie test succeeds");
        check(pm11.layers[0].is_hot == std::vector<uint8_t>({ 0, 1, 0, 0 }),
              "M11: legacy expression order reproduces 27e553f9e bit-exact tie outcome (0100)");

        // Layer tie breaks by actual layer_idx, independent of input vector order
        amp::AmpM5LayerInput La, Lb;
        La.layer_idx = 2; La.sens = 1.0; La.usage = { 10.0, 5.0, 2.0, 1.0 }; La.err_cold = { 1, 1, 1, 1 }; La.err_hot = { 0, 0, 0, 0 };
        Lb = La; Lb.layer_idx = 5;
        amp::AmpM5AllocOptions oord = om11;
        oord.budget_bytes = 8 * 10 + 3 * 10; // 1 mandatory each + 1 optional step
        amp::AmpM5Plan p_ab, p_ba;
        check(amp::amp_m5_plan_experts({ La, Lb }, oord, p_ab, &err) &&
              amp::amp_m5_plan_experts({ Lb, La }, oord, p_ba, &err), "M11: swapped input orders succeed");
        check(p_ab.layers[0].n_hot == 2 && p_ba.layers[1].n_hot == 2,
              "M11: equal-gain layer tie breaks by layer_idx (layer 2 wins regardless of vector order)");
    }

    // [M12] All-nonpositive gains preserve signed ordering under layer_norm_ranking=true 
    {
        amp::AmpM5LayerInput Lm12;
        Lm12.layer_idx = 0; Lm12.sens = 1.0;
        Lm12.usage    = { 1.0, 1.0, 1.0, 1.0 };
        Lm12.err_cold = { 0.0, 0.0, 1.0, 4.0 };
        Lm12.err_hot  = { 4.0, 4.0, 4.0, 4.0 }; // raw gains = [-4, -4, -3, 0]
        amp::AmpM5AllocOptions om12;
        om12.bytes_cold = 10; om12.bytes_hot = 20;
        om12.hot_step = 1; om12.min_hot = 1; om12.min_cold = 1;
        om12.budget_bytes = 4 * 10 + 1 * 10;
        om12.layer_norm_ranking = true;
        amp::AmpM5Plan pm12;
        check(amp::amp_m5_plan_experts({ Lm12 }, om12, pm12, &err), "M12: all-nonpositive layer plan succeeds");
        check(pm12.layers[0].is_hot == std::vector<uint8_t>({ 0, 0, 0, 1 }),
              "M12: all-nonpositive layer preserves signed ordering and selects lossless expert 3 (0001)");
    }

    // [M13] Gate^2 weighting + separate up/down error + all-zero gate_sq rejection + public helper bounds safety
    {
        amp::AmpM5LayerInput Lg;
        Lg.layer_idx = 0; Lg.sens = 1.0;
        Lg.usage    = { 100.0, 100.0, 100.0, 100.0 };
        Lg.gate_sq  = { 0.01,  0.01,  9.00,  8.00  };
        Lg.err_hot_up    = { 0.0, 0.0, 0.0, 0.0 };
        Lg.err_hot_down  = { 0.0, 0.0, 0.0, 0.0 };
        Lg.err_cold_up   = { 0.50, 0.50, 0.05, 0.05 };
        Lg.err_cold_down = { 0.05, 0.05, 0.50, 0.50 };

        amp::AmpM5AllocOptions og;
        og.bytes_hot = 10; og.bytes_cold = 4; og.hot_step = 1; og.min_hot = 1; og.min_cold = 1;
        og.budget_bytes = 4 * 4 + 2 * 6;
        og.gate_sq_blend = 1.0;
        og.up_err_weight = 0.0; og.down_err_weight = 1.0;
        amp::AmpM5Plan pg_down;
        check(amp::amp_m5_plan_experts({ Lg }, og, pg_down, &err), "gate^2 + down-weighted plan succeeds");
        check(pg_down.layers[0].is_hot == std::vector<uint8_t>({ 0, 0, 1, 1 }),
              "gate^2 + down-err weighting selects high-gate^2 / high-down-error experts 2 & 3");

        // All-zero gate_sq MUST be rejected when gate_sq_blend > 0 (no silent fallback to raw usage!)
        amp::AmpM5LayerInput Lg_zero = Lg;
        Lg_zero.gate_sq = { 0.0, 0.0, 0.0, 0.0 };
        amp::AmpM5Plan pg_bad;
        check(!amp::amp_m5_plan_experts({ Lg_zero }, og, pg_bad, &err),
              "M13: all-zero gate_sq rejected when gate_sq_blend > 0");

        // Public helper bounds safety on malformed short vectors / out-of-range index
        amp::AmpM5LayerInput Lbad = Lg;
        Lbad.err_cold_up.resize(1);
        check(amp::amp_m5_expert_gain(Lbad, og, 99) == 0.0 && amp::amp_m5_expert_gain(Lbad, og, -1) == 0.0,
              "M13: public amp_m5_expert_gain bounds-checks expert index and optional vectors safely");

        og.gate_sq_blend = 0.0;
        og.up_err_weight = 1.0; og.down_err_weight = 0.0;
        amp::AmpM5Plan pg_up;
        check(amp::amp_m5_plan_experts({ Lg }, og, pg_up, &err), "up-weighted plan succeeds");
        check(pg_up.layers[0].is_hot == std::vector<uint8_t>({ 1, 1, 0, 0 }),
              "up-err weighting selects high-up-error experts 0 & 1");
    }

    // [M6] Checked integer overflow (step=2, delta=2^63) + exact-fit MCKP allocation
    {
        amp::AmpM5LayerInput L6;
        L6.layer_idx = 0; L6.sens = 1.0;
        L6.usage = { 4.0, 3.0, 2.0, 1.0, 1.0, 1.0 };
        amp::AmpM5AllocOptions o6;
        o6.bytes_cold = 1ULL;
        o6.bytes_hot  = (1ULL << 63) + 1ULL; // delta = 2^63 -> step*delta wraps to 0 if unchecked!
        o6.hot_step = 2; o6.min_hot = 2; o6.min_cold = 2;
        o6.budget_bytes = UINT64_MAX;
        amp::AmpM5Plan p6;
        check(!amp::amp_m5_plan_experts({ L6 }, o6, p6, &err) && err.find("overflow") != std::string::npos,
              "M6: step=2, delta=2^63 rejected cleanly with overflow error (no divide-by-zero)");

        // Exact fit when zero allocatable items remain
        amp::AmpAllocTensorInfo fixed_t;
        fixed_t.name = "blk.0.ffn_gate_inp.weight";
        fixed_t.ne[0] = 512; fixed_t.ne[1] = 64; fixed_t.ne[2] = 1; fixed_t.ne[3] = 1;
        fixed_t.src_type = GGML_TYPE_BF16; fixed_t.layer_idx = 0;
        fixed_t.role_flags = amp::amp_classify_tensor_role(fixed_t.name, 512, 64, 1); fixed_t.is_linear = true; fixed_t.observed = true;
        const uint64_t nb = (uint64_t) amp::amp_exact_tensor_nbytes(GGML_TYPE_BF16, 512, 64, 1);
        const uint64_t nb_aligned = (nb + 31ULL) & ~31ULL;
        const uint64_t hdr = 16ULL * 1024ULL * 1024ULL;
        amp::AmpAllocOptions o_fit;
        o_fit.target_total_bytes = nb_aligned + hdr;
        o_fit.header_reserve_bytes = hdr;
        o_fit.require_measured_probes = false;
        const auto r_fit = amp::amp_allocate_mixed_precision({ fixed_t }, nullptr, nullptr, o_fit);
        check(r_fit.ok, "M6: exact-fit total_budget == fixed_bytes + hdr_headroom allowed when min_alloc == 0");

        // [M6-R2] Dimension product overflow (E * D3) and float->llround range (>= 2^63) MUST fail closed!
        amp::AmpAllocTensorInfo ov_t = fixed_t;
        ov_t.ne[2] = INT64_MAX; ov_t.ne[3] = 2; ov_t.src_nbytes = 0;
        const auto r_ov_dim = amp::amp_allocate_mixed_precision({ ov_t }, nullptr, nullptr, o_fit);
        check(!r_ov_dim.ok && r_ov_dim.error_msg.find("overflow") != std::string::npos,
              "M6: E*D3 int64 overflow fails closed instead of silently becoming zero bytes");

        amp::AmpAllocTensorInfo big_bpw_t;
        big_bpw_t.name = "blk.0.ffn_up.weight";
        big_bpw_t.ne[0] = 2048; big_bpw_t.ne[1] = 2048; big_bpw_t.ne[2] = 1; big_bpw_t.ne[3] = 1;
        big_bpw_t.src_type = GGML_TYPE_BF16; big_bpw_t.layer_idx = 0; big_bpw_t.role_flags = amp::AMP_ROLE_FFN;
        big_bpw_t.is_linear = true; big_bpw_t.observed = true;
        amp::AmpAllocOptions o_ll;
        o_ll.target_bpw = 1e15; o_ll.n_layers_total = 1; o_ll.require_measured_probes = false;
        const auto r_ll = amp::amp_allocate_mixed_precision({ big_bpw_t }, nullptr, nullptr, o_ll);
        check(!r_ll.ok && r_ll.error_msg.find("range") != std::string::npos,
              "M6: raw_alloc_b >= 9e18 fails closed before std::llround (never reaches 2^63 UB)");
    }

    // [N1] Regression test: 28 layers, usage [9e18, 1, 0, ...], cache 121,798,656 B, 1% cap
    // MUST reject +4.70% growth (3.135e-12 -> 3.282e-12 B/tok) using relative tolerance!
    {
        std::vector<amp::AmpM5LayerInput> n1_layers(28);
        for (int l = 0; l < 28; ++l) {
            auto & L = n1_layers[(size_t) l];
            L.layer_idx = l; L.sens = 1.0;
            L.usage.assign(64, 0.0);
            L.usage[0] = 9e18; L.usage[1] = 1.0;
            L.err_hot.assign(64, 0.0); L.err_cold.assign(64, 1.0);
        }
        amp::AmpM5AllocOptions on1;
        on1.bytes_cold = b_cold; on1.bytes_hot = b_hot;
        on1.hot_step = 1; on1.min_hot = 1; on1.min_cold = 1;
        on1.topk_per_token = 1.0;
        on1.cache_bytes = 121798656ULL;
        on1.budget_bytes = 28ULL * 64ULL * b_cold + 30ULL * (b_hot - b_cold);
        on1.max_pcie_growth = 0.01;
        amp::AmpM5Plan pn1;
        check(amp::amp_m5_plan_experts(n1_layers, on1, pn1, &err), "N1: tiny-baseline capped plan runs cleanly");
        const double growth = (pn1.est_pcie_miss_bytes_base > 0.0)
            ? (pn1.est_pcie_miss_bytes_plan - pn1.est_pcie_miss_bytes_base) / pn1.est_pcie_miss_bytes_base
            : 0.0;
        check(pn1.est_pcie_miss_bytes_base > 0.0 && growth <= 0.01 + 1e-11 && pn1.n_hot_total == 28,
              "N1: relative growth-cap tolerance rejects 4.70% growth from ~3.13e-12 B/tok baseline under 1% cap");
    }

    // [B3-R2] Regression test: 9 equal gains with DISTINCT PCIe costs MUST report 0 ties
    // AND be completely invariant to expert ID permutation!
    {
        auto run_b3_perm = [&](bool swap_ids) -> amp::AmpM5Plan {
            amp::AmpM5LayerInput L;
            L.layer_idx = 0; L.sens = 1.0;
            L.usage.assign(16, 0.0);
            L.err_hot.assign(16, 0.0);
            L.err_cold.assign(16, 0.0);
            L.usage[0] = 1000.0; L.err_cold[0] = 1.0; // mandatory hot (gain=1000)
            // Experts 1..9: ALL have exact gain == 1.0, but strictly DISTINCT usage (and thus distinct delta_pcie)!
            for (int k = 0; k < 9; ++k) {
                const double u = 1.0 + (double) k; // u = 1, 2, ..., 9 -> distinct frequencies & PCIe costs
                L.usage[(size_t) (1 + k)]    = u;
                L.err_cold[(size_t) (1 + k)] = 1.0 / u; // u * err_cold == 1.0 exact!
            }
            if (swap_ids) {
                std::swap(L.usage[1], L.usage[9]);
                std::swap(L.err_cold[1], L.err_cold[9]);
            }
            amp::AmpM5AllocOptions o;
            o.bytes_cold = 100; o.bytes_hot = 200;
            o.hot_step = 1; o.min_hot = 1; o.min_cold = 1;
            o.topk_per_token = 1.0; o.layer_norm_ranking = false;
            o.pcie_cost_weight = 50.0; o.cache_bytes = 250;
            o.budget_bytes = 16 * 100 + 2 * 100;
            amp::AmpM5Plan p;
            check(amp::amp_m5_plan_experts({ L }, o, p, &err), "B3-R2 permutation plan succeeds");
            return p;
        };
        const auto p_orig = run_b3_perm(false);
        const auto p_swap = run_b3_perm(true);
        check(p_orig.layers[0].cutoff_evidence.tie_size == 0 && p_swap.layers[0].cutoff_evidence.tie_size == 0,
              "B3-R2: 9 equal gains with distinct PCIe costs report 0 ties identically under ID permutation");
        check(p_orig.layers[0].is_hot[1] == 1u && p_swap.layers[0].is_hot[9] == 1u,
              "B3-R2: lowest-PCIe expert wins regardless of expert ID position");
    }

    // [M9-R3] Discriminating 1e-8 proportional scaling fixture (ratio ~ 1e-14 << 1e-12 at scale=1e-8 so old
    // absolute |ratio-lambda|<=1e-12 tolerance broke prematurely and stalled at 56 instead of 58 < 60!).
    {
        auto run_scaled = [&](double scale) -> amp::AmpM5Plan {
            amp::AmpM5LayerInput Ls;
            Ls.layer_idx = 0; Ls.sens = 1.0;
            Ls.usage.resize(64); Ls.err_hot.assign(64, 0.0); Ls.err_cold.resize(64);
            for (int e = 0; e < 64; ++e) {
                if (e < 56) {
                    Ls.usage[(size_t) e]    = 100.0;
                    Ls.err_cold[(size_t) e] = scale * 0.50;
                } else if (e < 58) {
                    Ls.usage[(size_t) e]    = 5000.0;          // high freq -> higher delta_pcie!
                    Ls.err_cold[(size_t) e] = scale * 0.00032; // gain = 1.6*scale (beats e=58,59 on iter 0 pure gain, but score ~1.21e-6 < hurdle!)
                } else if (e < 60) {
                    Ls.usage[(size_t) e]    = 1.0;             // tiny freq -> tiny delta_pcie!
                    Ls.err_cold[(size_t) e] = scale * 1.50;    // gain = 1.5*scale (score ~1.499e-6 > hurdle -> wins converged Dinkelbach!)
                } else {
                    Ls.usage[(size_t) e]    = 0.0;
                    Ls.err_cold[(size_t) e] = 0.0;
                }
            }
            amp::AmpM5AllocOptions os;
            os.bytes_cold = 1000000; os.bytes_hot = 2000000; // delta=1e6 -> ratio ~1.2e-6 (scale=1) vs 1.2e-14 (scale=1e-8)
            os.hot_step = 2; os.min_hot = 2; os.min_cold = 2;
            os.topk_per_token = 1.0; os.layer_norm_ranking = false;
            os.pcie_cost_weight = 50.0; os.cache_bytes = 25000000;
            os.budget_bytes = 64ULL * 1000000ULL + 60ULL * 1000000ULL;
            os.min_gain_per_cost = scale * 1.4e-6;
            amp::AmpM5Plan ps;
            check(amp::amp_m5_plan_experts({ Ls }, os, ps, &err), "M9-R3 discriminating scaled plan succeeds");
            return ps;
        };
        const auto p_1  = run_scaled(1.0);
        const auto p_m8 = run_scaled(1e-8);
        check(p_1.n_hot_total == 58 && p_m8.n_hot_total == 58 && p_1.stop_reason == "min_gain_per_cost" &&
              p_1.layers[0].is_hot == p_m8.layers[0].is_hot &&
              p_1.layers[0].is_hot[58] == 1u && p_1.layers[0].is_hot[59] == 1u &&
              p_1.layers[0].is_hot[56] == 0u && p_1.layers[0].is_hot[57] == 0u,
              "M9-R3: discriminating 1e-8 scale fixture converges identically to 58/58 hot (picks e=58,59 over trap e=56,57)");
    }

    // [M9-R4] Discriminating zero-prefix cap-retry fixture: 12 zero-gain zero-PCIe experts at front of by_pcie
    // cause R3's binary prefix search (mid_k = 8 -> all zero-gain -> hi_k = 7) to walk left and stall at
    // 1 hot, while R5's exact step==1 scan / separated positive search finds the profitable feasible 2nd hot!
    {
        amp::AmpM5LayerInput L9;
        L9.layer_idx = 0; L9.sens = 1.0;
        L9.usage.assign(18, 0.0); L9.err_hot.assign(18, 0.0); L9.err_cold.assign(18, 0.0);
        L9.usage[0] = 1000.0; L9.err_cold[0] = 1000.0; // mandatory hot (gain=1e6)
        // e=1..12: 12 zero-gain experts (zero delta_pcie -> front of by_pcie, poisoning R3's binary midpoint!)
        L9.usage[13] = 1.0;   L9.err_cold[13] = 0.001; // below hurdle low-PCIe trap (picked by mults/min_pcie)
        L9.usage[14] = 4.0;   L9.err_cold[14] = 125.0; // profitable feasible medium-PCIe (~0.4% <= 1%, score ~5.0 > hurdle 1.0!)
        L9.usage[15] = 800.0; L9.err_cold[15] = 500.0; // high-PCIe offender (violates 1% cap)
        L9.usage[16] = 500.0; L9.usage[17] = 500.0;    // background cache pressure
        amp::AmpM5AllocOptions o9;
        o9.bytes_cold = 100; o9.bytes_hot = 200;
        o9.hot_step = 1; o9.min_hot = 1; o9.min_cold = 1;
        o9.topk_per_token = 1.0; o9.layer_norm_ranking = false;
        o9.pcie_cost_weight = 1.0; o9.cache_bytes = 350;
        o9.max_pcie_growth = 0.01;
        o9.min_gain_per_cost = 1.0;
        o9.budget_bytes = 18 * 100 + 4 * 100;
        amp::AmpM5Plan p9;
        check(amp::amp_m5_plan_experts({ L9 }, o9, p9, &err), "M9-R4 zero-prefix cap-retry plan succeeds");
        const double growth9 = (p9.est_pcie_miss_bytes_base > 0.0)
            ? (p9.est_pcie_miss_bytes_plan - p9.est_pcie_miss_bytes_base) / p9.est_pcie_miss_bytes_base : 0.0;
        check(p9.n_hot_total == 2 && p9.layers[0].is_hot[14] == 1u && p9.layers[0].is_hot[15] == 0u && growth9 <= 0.01 + 1e-12,
              "M9-R4: discriminating zero-prefix cap retry finds feasible profitable 2nd hot expert under 1% cap");
    }

    // [N4-R4] Regression test: 512 experts, step=32, 0.1% cap: 32 mandatory + 31 cheap positive +
    // 1 cheap zero-gain filler + 448 expensive positive -> MUST promote 64 hot (growth <= 0.1%, NOT stall at 32)!
    {
        amp::AmpM5LayerInput Ln4;
        Ln4.layer_idx = 0; Ln4.sens = 1.0;
        Ln4.usage.assign(512, 0.0); Ln4.err_hot.assign(512, 0.0); Ln4.err_cold.assign(512, 0.0);
        for (int e = 0; e < 32; ++e)   { Ln4.usage[(size_t) e] = 5000.0 - e; Ln4.err_cold[(size_t) e] = 100.0; } // 32 mandatory
        for (int e = 32; e < 63; ++e)  { Ln4.usage[(size_t) e] = 0.1;        Ln4.err_cold[(size_t) e] = 20.0 - 0.1 * (e - 32); } // 31 cheap pos
        Ln4.usage[63] = 0.0; Ln4.err_cold[63] = 0.0;                                                              // 1 cheap zero-gain filler
        for (int e = 64; e < 512; ++e) { Ln4.usage[(size_t) e] = 1200.0;     Ln4.err_cold[(size_t) e] = 10.0; }   // 448 expensive pos
        amp::AmpM5AllocOptions on4;
        on4.bytes_cold = 100; on4.bytes_hot = 200;
        on4.hot_step = 32; on4.min_hot = 32; on4.min_cold = 32;
        on4.topk_per_token = 10.0; on4.layer_norm_ranking = true;
        on4.pcie_cost_weight = 1.0; on4.cache_bytes = 25000;
        on4.max_pcie_growth = 0.001; // 0.1% cap
        on4.budget_bytes = 512 * 100 + 64 * 100;
        amp::AmpM5Plan pn4;
        check(amp::amp_m5_plan_experts({ Ln4 }, on4, pn4, &err), "N4-R4 mixed-gain filler plan succeeds");
        const double growth_n4 = (pn4.est_pcie_miss_bytes_base > 0.0)
            ? (pn4.est_pcie_miss_bytes_plan - pn4.est_pcie_miss_bytes_base) / pn4.est_pcie_miss_bytes_base : 0.0;
        check(pn4.n_hot_total == 64 && pn4.layers[0].is_hot[63] == 1u && growth_n4 <= 0.001 + 1e-12,
              "N4-R4: mixed-prefix fallback promotes 31 cheap positive + 1 cheap zero-gain filler (64 hot, <=0.1% cap)");

        // [N4-R5] Regression test: cheaper negative-gain fillers (e=64..94, usage=0.05,
        // cold_err=0, hot_err=2000) MUST NOT crowd out the feasible zero-gain filler (e=63, usage=0.2)!
        amp::AmpM5LayerInput Ln4b = Ln4;
        Ln4b.usage[63] = 0.2; Ln4b.err_cold[63] = 0.0; Ln4b.err_hot[63] = 0.0;
        for (int e = 64; e < 95; ++e) {
            Ln4b.usage[(size_t) e]    = 0.05;
            Ln4b.err_cold[(size_t) e] = 0.0;
            Ln4b.err_hot[(size_t) e]  = 2000.0; // negative gain (-100), cheaper PCIe than e=63!
        }
        amp::AmpM5Plan pn4b;
        check(amp::amp_m5_plan_experts({ Ln4b }, on4, pn4b, &err), "N4-R5 signed-gain filler plan succeeds");
        const double growth_n4b = (pn4b.est_pcie_miss_bytes_base > 0.0)
            ? (pn4b.est_pcie_miss_bytes_plan - pn4b.est_pcie_miss_bytes_base) / pn4b.est_pcie_miss_bytes_base : 0.0;
        check(pn4b.n_hot_total == 64 && pn4b.layers[0].is_hot[63] == 1u && pn4b.layers[0].is_hot[64] == 0u &&
              growth_n4b <= 0.001 + 1e-12,
              "N4-R5: separate zero-gain filler pool prevents cheaper negative-gain fillers from blocking 64 hot (<=0.1% cap)");
    }

    // [N2-R3a, N2-R3b & N2-R4] Cap retry MUST record EVERY split equivalence class across the COMPLETE cold pool,
    // including higher-key peeled interchangeable candidates selected alongside cheaper experts!
    {
        amp::AmpM5LayerInput Ln2;
        Ln2.layer_idx = 0; Ln2.sens = 1.0;
        Ln2.usage.assign(16, 0.0); Ln2.err_hot.assign(16, 0.0); Ln2.err_cold.assign(16, 0.0);
        Ln2.usage[0] = 2000.0; Ln2.err_cold[0] = 100.0; // mandatory hot (gain=200k)
        Ln2.usage[1] = 800.0;  Ln2.err_cold[1] = 100.0; // optional high-PCIe offender (gain=80k) triggering cap retry
        for (int e = 2; e < 11; ++e) {
            Ln2.usage[(size_t) e]    = 1.0;             // 9 economically identical feasible experts
            Ln2.err_cold[(size_t) e] = 2.0;
        }
        Ln2.usage[11] = 600.0; Ln2.usage[12] = 600.0;
        amp::AmpM5AllocOptions on2;
        on2.bytes_cold = 100; on2.bytes_hot = 200;
        on2.hot_step = 1; on2.min_hot = 1; on2.min_cold = 1;
        on2.topk_per_token = 1.0; on2.layer_norm_ranking = false;
        on2.pcie_cost_weight = 1.0; on2.cache_bytes = 350;
        on2.max_pcie_growth = 0.01;
        on2.budget_bytes = 16 * 100 + 2 * 100;
        amp::AmpM5Plan pn2;
        check(amp::amp_m5_plan_experts({ Ln2 }, on2, pn2, &err), "N2-R3a cap-retry plan succeeds");
        check(pn2.n_hot_total == 2 && pn2.layers[0].cutoff_evidence.tie_size == 9,
              "N2-R3a: cap retry reports ALL 9 identical feasible ties (never truncated to 5!)");
        std::string ev_err;
        check(!amp::amp_rank_evidence_check(pn2.layers[0].cutoff_evidence, &ev_err, 8),
              "N2-R3a: evidence gate rejects 9 cap-retry ties against limit 8");

        // Case B: 512 experts, hot_step=32, layer_norm_ranking=true, 9 identical feasible experts straddling the cutoff!
        amp::AmpM5LayerInput Ln2b;
        Ln2b.layer_idx = 0; Ln2b.sens = 1.0;
        Ln2b.usage.assign(512, 0.0); Ln2b.err_hot.assign(512, 0.0); Ln2b.err_cold.assign(512, 0.0);
        for (int e = 0; e < 32; ++e) { Ln2b.usage[(size_t) e] = 5000.0 - e; Ln2b.err_cold[(size_t) e] = 10.0; }
        for (int e = 32; e < 40; ++e) { Ln2b.usage[(size_t) e] = 1500.0; Ln2b.err_cold[(size_t) e] = 50.0; }
        for (int e = 40; e < 68; ++e) { Ln2b.usage[(size_t) e] = 2.0; Ln2b.err_cold[(size_t) e] = 5.0 - 0.01 * (e - 40); }
        for (int e = 68; e < 77; ++e) { Ln2b.usage[(size_t) e] = 1.0; Ln2b.err_cold[(size_t) e] = 1.0; }
        for (int e = 77; e < 141; ++e) { Ln2b.usage[(size_t) e] = 1000.0; Ln2b.err_cold[(size_t) e] = 0.0; }
        amp::AmpM5AllocOptions on2b;
        on2b.bytes_cold = 100; on2b.bytes_hot = 200;
        on2b.hot_step = 32; on2b.min_hot = 32; on2b.min_cold = 32;
        on2b.topk_per_token = 10.0; on2b.layer_norm_ranking = true;
        on2b.pcie_cost_weight = 1.0; on2b.cache_bytes = 8000;
        on2b.max_pcie_growth = 0.01;
        on2b.budget_bytes = 512 * 100 + 64 * 100;
        amp::AmpM5Plan pn2b;
        check(amp::amp_m5_plan_experts({ Ln2b }, on2b, pn2b, &err), "N2-R3b 512-expert 32-step cap-retry plan succeeds");
        check(pn2b.n_hot_total == 64 && pn2b.layers[0].cutoff_evidence.tie_size == 9,
              "N2-R3b: 512-expert 32-step normalized cap retry reports ALL 9 ties (never truncated to 7!)");
        check(!amp::amp_rank_evidence_check(pn2b.layers[0].cutoff_evidence, &ev_err, 8),
              "N2-R3b: evidence gate rejects 9 cap-retry ties at 512-expert 32-step scale");

        // Case C [N2-R4]: Regression test: ! 9 identical higher-key/higher-PCIe experts (e=32..40),
        // 31 cheaper lower-key experts (e=41..71): 8 of the 9 are peeled out, leaving 1 of 9 selected alongside 31
        // cheaper experts under 0.3% cap -> MUST report 9 ties (NOT 0!) and be rejected against limit 8!
        amp::AmpM5LayerInput Ln2c;
        Ln2c.layer_idx = 0; Ln2c.sens = 1.0;
        Ln2c.usage.assign(512, 0.0); Ln2c.err_hot.assign(512, 0.0); Ln2c.err_cold.assign(512, 0.0);
        for (int e = 0; e < 32; ++e)   { Ln2c.usage[(size_t) e] = 5000.0 - e; Ln2c.err_cold[(size_t) e] = 100.0; }
        for (int e = 32; e < 41; ++e)  { Ln2c.usage[(size_t) e] = 80.0;       Ln2c.err_cold[(size_t) e] = 80.0; }   // 9 interchangeable higher-key experts (~0.18% each!)
        for (int e = 41; e < 72; ++e)  { Ln2c.usage[(size_t) e] = 1.0;        Ln2c.err_cold[(size_t) e] = 10.0 - 0.1 * (e - 41); } // 31 cheaper lower-key experts
        for (int e = 72; e < 200; ++e) { Ln2c.usage[(size_t) e] = 1000.0;     Ln2c.err_cold[(size_t) e] = 0.0; }    // background cache pressure
        amp::AmpM5AllocOptions on2c;
        on2c.bytes_cold = 100; on2c.bytes_hot = 200;
        on2c.hot_step = 32; on2c.min_hot = 32; on2c.min_cold = 32;
        on2c.topk_per_token = 10.0; on2c.layer_norm_ranking = true;
        on2c.pcie_cost_weight = 1.0; on2c.cache_bytes = 12000;
        on2c.max_pcie_growth = 0.003; // 0.3% cap: 1 of 9 fits (~0.22% <= 0.3%), >=2 of 9 breaches!
        on2c.budget_bytes = 512 * 100 + 64 * 100;
        amp::AmpM5Plan pn2c;
        check(amp::amp_m5_plan_experts({ Ln2c }, on2c, pn2c, &err), "N2-R4 peeled-offender plan succeeds");
        int n2c_in9 = 0;
        for (int e = 32; e < 41; ++e) n2c_in9 += (int) pn2c.layers[0].is_hot[(size_t) e];
        check(pn2c.n_hot_total == 64 && n2c_in9 == 1 &&
              pn2c.layers[0].cutoff_evidence.tie_size == 9,
              "N2-R4: peeled interchangeable equivalence class (higher key than min cut_e) still reports ALL 9 ties (not 0!)");
        check(!amp::amp_rank_evidence_check(pn2c.layers[0].cutoff_evidence, &ev_err, 8),
              "N2-R4: evidence gate rejects split peeled-offender class (9 ties > limit 8)");

        // Case D [N2-R5]: Adversarial variant: same (key, gain) with DIFFERENT PCIe costs!
        // pcie_cost_weight = 0: expert 32 has usage=1, err=6400 (cheap); experts 33..41 have usage=80, err=80 (9 interchangeable!).
        // Both original order (32 first, 41 second) AND reordered input (41 <-> 32 swapped) MUST report >= 9 ties and be REJECTED!
        auto run_n2_r5 = [&](bool swap_32_41) -> amp::AmpM5Plan {
            amp::AmpM5LayerInput L = Ln2c;
            L.usage[32] = 1.0; L.err_cold[32] = 6400.0;
            for (int e = 33; e <= 41; ++e) { L.usage[(size_t) e] = 80.0; L.err_cold[(size_t) e] = 80.0; }
            if (swap_32_41) {
                std::swap(L.usage[32],    L.usage[41]);
                std::swap(L.err_cold[32], L.err_cold[41]);
            }
            amp::AmpM5AllocOptions o = on2c;
            o.pcie_cost_weight = 0.0;
            amp::AmpM5Plan p;
            check(amp::amp_m5_plan_experts({ L }, o, p, &err), "N2-R5 mixed-cost same-gain plan succeeds");
            return p;
        };
        const auto pn2_orig = run_n2_r5(/*swap_32_41=*/false);
        const auto pn2_swap = run_n2_r5(/*swap_32_41=*/true);
        check(pn2_orig.n_hot_total == 64 && pn2_orig.layers[0].cutoff_evidence.tie_size == 9 &&
              !amp::amp_rank_evidence_check(pn2_orig.layers[0].cutoff_evidence, &ev_err, 8),
              "N2-R5 (orig order): same-gain different-PCIe-cost class evaluates all selected reps & rejects (exact 9 ties)");
        check(pn2_swap.n_hot_total == 64 && pn2_swap.layers[0].cutoff_evidence.tie_size == 9 &&
              !amp::amp_rank_evidence_check(pn2_swap.layers[0].cutoff_evidence, &ev_err, 8) &&
              pn2_orig.layers[0].cutoff_evidence.tie_size == pn2_swap.layers[0].cutoff_evidence.tie_size,
              "N2-R5 (reordered): identical exact 9-tie count and rejection under input reordering");

        // Case E [N2-R6]: Regression: first-pass feasible permutation regression!
        // pcie_cost_weight = 0: e=32 (u=1, err=6400), e=33..40 (8 expensive experts, u=80, err=80),
        // e=42..71 (30 cheap experts, u=1, err=7000+e). Replacing e=32 with an expensive expert costs ~0.442% > 0.3%,
        // so ONLY the 8 expensive experts are interchangeable. BOTH original order (first-pass feasible) AND
        // 32 <-> 34 swapped order (cap retry) MUST report EXACTLY 8 ties and ACCEPT under limit 8!
        auto run_n2_r6 = [&](bool swap_32_34) -> amp::AmpM5Plan {
            amp::AmpM5LayerInput L = Ln2c;
            L.usage[32] = 1.0; L.err_cold[32] = 6400.0;
            for (int e = 33; e <= 40; ++e) { L.usage[(size_t) e] = 80.0; L.err_cold[(size_t) e] = 80.0; }
            for (int e = 42; e <= 71; ++e) { L.usage[(size_t) e] = 1.0;  L.err_cold[(size_t) e] = 7000.0 + (double) e; }
            if (swap_32_34) {
                std::swap(L.usage[32],    L.usage[34]);
                std::swap(L.err_cold[32], L.err_cold[34]);
            }
            amp::AmpM5AllocOptions o = on2c;
            o.pcie_cost_weight = 0.0;
            amp::AmpM5Plan p;
            check(amp::amp_m5_plan_experts({ L }, o, p, &err), "N2-R6 first-pass feasible permutation plan succeeds");
            return p;
        };
        const auto pn2r6_orig = run_n2_r6(/*swap_32_34=*/false);
        const auto pn2r6_swap = run_n2_r6(/*swap_32_34=*/true);
        check(pn2r6_orig.n_hot_total == 64 && pn2r6_orig.layers[0].cutoff_evidence.tie_size == 8 &&
              amp::amp_rank_evidence_check(pn2r6_orig.layers[0].cutoff_evidence, &ev_err, 8),
              "N2-R6 (orig order, first-pass feasible): exact 8 interchangeable ties and ACCEPT under cap");
        check(pn2r6_swap.n_hot_total == 64 && pn2r6_swap.layers[0].cutoff_evidence.tie_size == 8 &&
              amp::amp_rank_evidence_check(pn2r6_swap.layers[0].cutoff_evidence, &ev_err, 8),
              "N2-R6 (32<->34 swapped, cap retry): identical exact 8 ties and ACCEPT under cap");
    }

    // [M12-R2 & M12-R3] Overflowing raw gain (4 * 6e307), overflow-safe 1e308 averaging, and non-finite error rejection!
    {
        amp::AmpM5LayerInput L12;
        L12.layer_idx = 0; L12.sens = 1.0;
        L12.usage    = { 4.0, 1.0, 1.0, 1.0 };
        L12.err_hot  = { 0.0, 0.0, 0.0, 0.0 };
        L12.err_cold = { 6e307, 1.0, 1.0, 1.0 };
        amp::AmpM5AllocOptions o12;
        o12.bytes_cold = 10; o12.bytes_hot = 20;
        o12.hot_step = 1; o12.min_hot = 1; o12.min_cold = 1;
        o12.budget_bytes = 4 * 10 + 2 * 10;
        o12.layer_norm_ranking = true;
        amp::AmpM5Plan p12;
        check(!amp::amp_m5_plan_experts({ L12 }, o12, p12, &err) && err.find("non-finite") != std::string::npos,
              "M12-R2: overflowing gain (4 * 6e307) returns explicit non-finite error (not silent zero-gain ties)");

        amp::AmpM5LayerInput L12b;
        L12b.layer_idx = 0; L12b.sens = 1.0;
        L12b.usage         = { 1.0, 1.0, 1.0, 1.0 };
        L12b.err_hot_up    = { 0.0, 0.0, 0.0, 0.0 };
        L12b.err_hot_down  = { 0.0, 0.0, 0.0, 0.0 };
        L12b.err_cold_up   = { 1e308, 1.0, 1.0, 1.0 };
        L12b.err_cold_down = { 1e308, 1.0, 1.0, 1.0 };
        o12.layer_norm_ranking = false;
        const double g_avg = amp::amp_m5_expert_gain(L12b, o12, 0);
        check(std::isfinite(g_avg) && g_avg > 0.9e308,
              "M12-R3a: two finite 1e308 up/down errors average safely to 1e308 (never overflow to default)");

        amp::AmpM5LayerInput L12c = L12;
        L12c.usage = { 1.0, 1.0, 1.0, 1.0 };
        L12c.err_cold[0] = std::numeric_limits<double>::infinity();
        std::string e12c;
        check(!amp::amp_m5_plan_experts({ L12c }, o12, p12, &e12c) && e12c.find("non-finite") != std::string::npos,
              "M12-R3b: non-finite err_cold entry explicitly rejected instead of silently substituted with default");
    }

    // [MINOR #5] Synthetic Nano-scale benchmark (28 layers x 512 experts, 112 optional promotions)
    {
        std::vector<amp::AmpM5LayerInput> bench_layers(28);
        for (int l = 0; l < 28; ++l) {
            auto & L = bench_layers[(size_t) l];
            L.layer_idx = l; L.sens = 0.8 + 0.03 * l;
            L.usage.resize(512); L.err_hot.assign(512, 0.0); L.err_cold.resize(512);
            for (int e = 0; e < 512; ++e) {
                L.usage[(size_t) e]    = 10000.0 / std::pow((double) (e + 1), 0.75);
                L.err_cold[(size_t) e] = 0.12 + 0.04 * ((e + l) % 7) / 6.0;
            }
        }
        amp::AmpM5AllocOptions ob;
        ob.bytes_hot = b_hot; ob.bytes_cold = b_cold;
        ob.hot_step = 32; ob.min_hot = 32; ob.min_cold = 32;
        ob.topk_per_token = 10.0; ob.pcie_cost_weight = 50.0; ob.layer_norm_ranking = true;
        ob.cache_bytes = 256ULL * 1024ULL * 1024ULL;
        ob.budget_bytes = 28ULL * 512ULL * b_cold + (28ULL * 32ULL + 112ULL * 32ULL) * (b_hot - b_cold);
        amp::AmpM5Plan pb;
        const auto t0 = std::chrono::steady_clock::now();
        check(amp::amp_m5_plan_experts(bench_layers, ob, pb, &err), "28x512 Nano-scale benchmark succeeds");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("  [bench] 28x512x112-steps PCIe-aware Che-LRU + Dinkelbach plan: %.1f ms (stop=%s)\n", ms, pb.stop_reason.c_str());
    }

    printf("  [done] test_cache_miss_aware_allocator_and_adversarial_math (legacy miss=%.2f MB/tok vs pcie=%.2f MB/tok, cap growth=%.2f%%)\n",
           p_legacy.est_pcie_miss_bytes_plan / 1e6, p_pcie.est_pcie_miss_bytes_plan / 1e6, 100.0 * cap_growth);
}

// -------------------------------------------------------------------------------------------------
// 5. Production format allowlist (114/130/151 allowed on aligned shapes; --allow-exp-formats)
// -------------------------------------------------------------------------------------------------
static void test_format_allowlist_114_117_130_vs_151() {
    // Centralized policy table:
    // - 130 (AIT4_U2_512): QUALIFIED when K % 512 == 0, DEAD when K % 512 != 0 (never degrades to 117!)
    // - 113, 115..121 (115 AIT2_U, 116 AIT3_U, 117 AIT4_U, 118 AIF25_U, 121 AIT2P_U):
    // DEAD on non-Inkling arches, EXPERIMENTAL (opt-in) on inkling2.
    // - 151 (AI8H), 131 (AI65NL), 155/156 (AIF25_V3/_128), 157/158 (AIF35_V3/_128), MXFP4: QUALIFIED.
    check(amp::amp_fmt_policy(GGML_TYPE_AIT4_U2_512, "qwen2", 4096) == amp::AMP_FMT_QUALIFIED,
          "130 (AIT4_U2_512) is QUALIFIED at K=4096");
    check(amp::amp_fmt_policy(GGML_TYPE_AIT4_U2_512, "gemma4", 5120) == amp::AMP_FMT_QUALIFIED,
          "130 (AIT4_U2_512) is QUALIFIED at K=5120");
    check(amp::amp_fmt_policy(GGML_TYPE_AIT4_U2_512, "nemochonk", 768) == amp::AMP_FMT_DEAD,
          "130 (AIT4_U2_512) is DEAD at K=768 (% 512 != 0)");
    check(amp::amp_fmt_policy(GGML_TYPE_AIT5V_U2_512, "muse-glimmer", 6656) == amp::AMP_FMT_QUALIFIED,
          "132 (AIT5V_U2_512) is QUALIFIED on muse-glimmer at K=6656");
    check(amp::amp_fmt_policy(GGML_TYPE_AIT5V_U2_512, "muse-glimmer", 19968) == amp::AMP_FMT_QUALIFIED,
          "132 (AIT5V_U2_512) is QUALIFIED on muse-glimmer at K=19968");
    check(amp::amp_fmt_policy(GGML_TYPE_AIT5V_U2_512, "muse-glimmer", 768) == amp::AMP_FMT_DEAD,
          "132 (AIT5V_U2_512) is DEAD at K=768 (% 512 != 0)");
    check(amp::amp_fmt_policy(GGML_TYPE_AIT4V_U2_512, "muse-glimmer", 6656) == amp::AMP_FMT_QUALIFIED,
          "133 (AIT4V_U2_512) is QUALIFIED on muse-glimmer at K=6656");
    check(amp::amp_fmt_policy(GGML_TYPE_AIT4V_U2_512, "muse-glimmer", 19968) == amp::AMP_FMT_QUALIFIED,
          "133 (AIT4V_U2_512) is QUALIFIED on muse-glimmer at K=19968");
    check(amp::amp_fmt_policy(GGML_TYPE_AIT4V_U2_512, "muse-glimmer", 768) == amp::AMP_FMT_DEAD,
          "133 (AIT4V_U2_512) is DEAD at K=768 (% 512 != 0)");
    for (ggml_type dead_t : { GGML_TYPE_AIT2P, GGML_TYPE_AIT2_U, GGML_TYPE_AIT3_U,
                              GGML_TYPE_AIF25_U, GGML_TYPE_AIT2P_U }) {
        check(amp::amp_fmt_policy(dead_t, "nemochonk", 768) == amp::AMP_FMT_DEAD,
              std::string("dead format ") + ggml_type_name(dead_t) + " blocked on non-Inkling");
        check(amp::amp_fmt_policy(dead_t, "inkling2", 768) == amp::AMP_FMT_EXPERIMENTAL,
              std::string("dead format ") + ggml_type_name(dead_t) + " is Inkling-only experimental override");
    }
    check(amp::amp_fmt_policy(GGML_TYPE_AIT4_U, "nemochonk", 768) == amp::AMP_FMT_QUALIFIED,
          "117 (AIT4_U) is QUALIFIED at non-512 K=768 (% 128 == 0)");
    check(amp::amp_fmt_policy(GGML_TYPE_AIT4_U, "nemochonk", 1024) == amp::AMP_FMT_DEAD,
          "117 (AIT4_U) stays DEAD at K=1024 (% 512 == 0) on non-Inkling");
    check(amp::amp_fmt_policy(GGML_TYPE_AIT4_U, "inkling2", 1024) == amp::AMP_FMT_EXPERIMENTAL,
          "117 (AIT4_U) is Inkling-only experimental override at K=1024 (% 512 == 0)");
    check(amp::amp_fmt_policy(GGML_TYPE_AIT5_U, "", 768) == amp::AMP_FMT_QUALIFIED, "114 (AIT5_U) is QUALIFIED at K=768");
    check(amp::amp_fmt_policy(GGML_TYPE_AI8H, "nemochonk", 768) == amp::AMP_FMT_QUALIFIED, "151 (AI8H) is QUALIFIED");
    check(amp::amp_fmt_policy(GGML_TYPE_AI65NL, "nemochonk", 768) == amp::AMP_FMT_QUALIFIED, "AI65NL is QUALIFIED");
    check(amp::amp_fmt_policy(GGML_TYPE_AIF25_V3, "nemochonk", 768) == amp::AMP_FMT_QUALIFIED, "AIF25_V3 is QUALIFIED");
    check(amp::amp_fmt_policy(GGML_TYPE_MXFP4, "nemochonk", 768) == amp::AMP_FMT_QUALIFIED, "MXFP4 is QUALIFIED");

    // Post-redirect policy enforcement: 115/116 NEVER leak on K = 768, 1152, 2304; 117 (AIT4_U) is the
    // qualified non-512 4-bit rung at K % 128 == 0 && K % 512 != 0 (never silently upsizes to AI65NL/Q6_K/Q8_0).
    for (int64_t badK : { 768LL, 1152LL, 2304LL }) {
        check(amp::amp_resolve_compatible_type(GGML_TYPE_AIT2_U2_512, badK, 3072, 1, GGML_TYPE_BF16, false, "qwen4exp") == GGML_TYPE_COUNT,
              "K=" + std::to_string(badK) + " AIT2_U2_512 never leaks dead 115 (AIT2_U)");
        check(amp::amp_resolve_compatible_type(GGML_TYPE_AIT3_U2_512, badK, 3072, 1, GGML_TYPE_BF16, false, "qwen4exp") == GGML_TYPE_COUNT,
              "K=" + std::to_string(badK) + " AIT3_U2_512 never leaks dead 116 (AIT3_U)");
        check(amp::amp_resolve_compatible_type(GGML_TYPE_AIT4_U2_512, badK, 3072, 1, GGML_TYPE_BF16, false, "qwen4exp") == GGML_TYPE_AIT4_U,
              "K=" + std::to_string(badK) + " AIT4_U2_512 resolves to qualified non-512 AIT4_U");
        check(amp::amp_resolve_compatible_type(GGML_TYPE_AIT4V_U2_512, badK, 3072, 1, GGML_TYPE_BF16, false, "qwen4exp") == GGML_TYPE_AIT4_U,
              "K=" + std::to_string(badK) + " AIT4V_U2_512 resolves to qualified non-512 AIT4_U");
        check(amp::amp_resolve_compatible_type(GGML_TYPE_AIT4_U, badK, 3072, 1, GGML_TYPE_BF16, false, "qwen4exp") == GGML_TYPE_AIT4_U,
              "K=" + std::to_string(badK) + " non-512 AIT4_U is qualified");
        check(amp::amp_resolve_compatible_type(GGML_TYPE_AIT4_U2_512, badK, 3072, 1, GGML_TYPE_BF16, true, "inkling2") == GGML_TYPE_AIT4_U,
              "K=" + std::to_string(badK) + " Inkling + allow_exp_formats preserves AIT4_U2_512 -> AIT4_U override");
    }
    check(amp::amp_resolve_compatible_type(GGML_TYPE_AI8H, 768, 3072, 1, GGML_TYPE_BF16, false, "nemochonk") == GGML_TYPE_AI8H,
          "K=768 requesting AI8H (151) stays AI8H");

    // Verify default ladder has a qualified rung strictly in (3.6, 6.6) bpw at K=4096 and K=5120 (restored AIT4_U2_512)!
    for (int64_t denseK : { 4096LL, 5120LL }) {
        std::vector<amp::AmpAllocTensorInfo> dts;
        std::vector<amp::AmpProbeRecord> dprs;
        for (int L = 0; L < 4; ++L) {
            amp::AmpAllocTensorInfo t;
            t.name = "blk." + std::to_string(L) + ".ffn_up.weight";
            t.ne[0] = denseK; t.ne[1] = denseK; t.ne[2] = 1; t.ne[3] = 1;
            t.src_type = GGML_TYPE_BF16; t.layer_idx = L;
            t.role_flags = amp::amp_classify_tensor_role(t.name, denseK, denseK, 1);
            t.is_linear = true; t.observed = true;
            dts.push_back(t);
            amp::AmpProbeRecord p; p.tensor_name = t.name; p.delta_kld = 0.002; p.probe_rel_mse = 0.01; p.layer_idx = L; p.is_measured = 1u;
            dprs.push_back(p);
        }
        amp::AmpAllocOptions od;
        od.arch = (denseK == 4096) ? "gemma4" : "qwen2";
        od.target_bpw = 4.05; od.n_layers_total = 4;
        od.allow_exp_formats = false;
        const auto rd = amp::amp_allocate_mixed_precision(dts, nullptr, &dprs, od);
        check(rd.ok, "default ladder dense allocation succeeds at K=" + std::to_string(denseK));
        bool found_mid_rung = false;
        for (const auto & kv : rd.target_types) {
            const double bpw = amp::amp_format_eff_bpw(kv.second);
            if (bpw > 3.6 && bpw < 6.6) found_mid_rung = true;
            check(amp::amp_fmt_is_allowed(kv.second, od.arch, denseK, false), "all emitted dense formats are policy-qualified");
        }
        check(found_mid_rung, "default ladder has a qualified rung in (3.6, 6.6) bpw (AIT4_U2_512) at K=" + std::to_string(denseK));
    }

    // Verify zero retired formats leak on K=768/1152/2304 mixed shapes under default flags
    {
        std::vector<amp::AmpAllocTensorInfo> ts;
        std::vector<amp::AmpProbeRecord> prs;
        auto push = [&](const std::string & nm, int64_t K, int64_t M, int32_t L) {
            amp::AmpAllocTensorInfo t;
            t.name = nm; t.ne[0] = K; t.ne[1] = M; t.ne[2] = 1; t.ne[3] = 1;
            t.src_type = GGML_TYPE_BF16; t.layer_idx = L;
            t.role_flags = amp::amp_classify_tensor_role(nm, K, M, 1);
            t.is_linear = true; t.observed = true;
            ts.push_back(t);
            amp::AmpProbeRecord p; p.tensor_name = nm; p.delta_kld = 0.002; p.probe_rel_mse = 0.01; p.layer_idx = L; p.is_measured = 1u;
            prs.push_back(p);
        };
        push("blk.0.ffn_up.weight", 768, 3072, 0);
        push("blk.1.ffn_up.weight", 1152, 3072, 1);
        push("blk.2.ffn_up.weight", 2304, 3072, 2);
        amp::AmpAllocOptions o_prod;
        o_prod.arch = "qwen4exp"; o_prod.target_bpw = 3.0; o_prod.n_layers_total = 3;
        o_prod.allow_exp_formats = false;
        const auto r_prod = amp::amp_allocate_mixed_precision(ts, nullptr, &prs, o_prod);
        check(r_prod.ok, "unaligned K=768/1152/2304 allocation succeeds with zero dead leaks");
        for (const auto & kv : r_prod.target_types) {
            const int tid = (int) kv.second;
            check(!(tid >= 113 && tid <= 121 && tid != 114), "no retired format (incl. 115/116/117) leaked on " + kv.first);
        }
    }

    // Verify AIF35 expert-cache guard excludes AIF35_V3/_128 from routed MoE experts when expert_cache_target=true
    {
        std::vector<amp::AmpAllocTensorInfo> mts;
        std::vector<amp::AmpProbeRecord> mprs;
        for (int L = 0; L < 2; ++L) {
            amp::AmpAllocTensorInfo t;
            t.name = "blk." + std::to_string(L) + ".ffn_down_exps.weight";
            t.ne[0] = 2048; t.ne[1] = 2048; t.ne[2] = 8; t.ne[3] = 1;
            t.src_type = GGML_TYPE_BF16; t.layer_idx = L;
            t.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN;
            t.is_moe_3d = true; t.is_linear = true; t.observed = true;
            mts.push_back(t);
            amp::AmpProbeRecord p; p.tensor_name = t.name; p.delta_kld = 0.002; p.probe_rel_mse = 0.01; p.layer_idx = L; p.is_measured = 1u;
            mprs.push_back(p);
        }
        amp::AmpAllocOptions oc;
        oc.arch = "qwen4exp"; oc.target_bpw = 3.55; oc.n_layers_total = 2;
        oc.expert_cache_target = true; oc.allow_aif35_experts = false;
        const auto rc = amp::amp_allocate_mixed_precision(mts, nullptr, &mprs, oc);
        check(rc.ok, "expert-cache guarded MoE allocation succeeds");
        for (const auto & kv : rc.target_types) {
            check(kv.second != GGML_TYPE_AIF35_V3 && kv.second != GGML_TYPE_AIF35_V3_128,
                  "expert-cache guard excludes AIF35 from routed expert " + kv.first);
        }
    }
    printf("  [done] test_format_allowlist_114_117_130_vs_151\n");
}

// -------------------------------------------------------------------------------------------------
// 6. Fail-closed missing-evidence / flat-sensitivity guards + ALL adversarial CLI regressions
// -------------------------------------------------------------------------------------------------
static void test_fail_closed_guards_and_cli(const std::string & self_exe) {
    // 6A: Direct C++ allocator guards (unmeasured, partial coverage, conflicting duplicates — M14)
    {
        std::vector<amp::AmpAllocTensorInfo> ts;
        for (int i = 0; i < 9; ++i) {
            amp::AmpAllocTensorInfo t;
            t.name = "blk." + std::to_string(i) + ".ffn_up.weight";
            t.ne[0] = 2048; t.ne[1] = 2048; t.ne[2] = 1; t.ne[3] = 1; // >= 2M: allocatable
            t.src_type = GGML_TYPE_BF16; t.layer_idx = i; t.role_flags = amp::AMP_ROLE_FFN;
            t.is_linear = true; t.observed = true;
            ts.push_back(t);
        }

        std::vector<amp::AmpProbeRecord> unmeas(1);
        unmeas[0].tensor_name = ts[0].name; unmeas[0].delta_kld = 0.01; unmeas[0].is_measured = 0u;

        amp::AmpAllocOptions o;
        o.target_bpw = 4.5; o.n_layers_total = 9;
        o.require_measured_probes = true;
        o.allow_flat_sens = false;

        const auto r_unmeas = amp::amp_allocate_mixed_precision(ts, nullptr, &unmeas, o);
        check(!r_unmeas.ok && r_unmeas.error_msg.find("--allow-flat-sens") != std::string::npos,
              "allocator ignores is_measured=0 probes and fails closed without --allow-flat-sens");

        const auto r_empty = amp::amp_allocate_mixed_precision(ts, nullptr, nullptr, o);
        check(!r_empty.ok && r_empty.error_msg.find("--allow-flat-sens") != std::string::npos,
              "allocator fails closed on null probes when require_measured_probes=true");

        // [M14] Partial measured coverage (1 of 9 allocatable tensors probed) MUST fail closed!
        std::vector<amp::AmpProbeRecord> partial(1);
        partial[0].tensor_name = ts[0].name; partial[0].layer_idx = 0; partial[0].delta_kld = 0.01; partial[0].is_measured = 1u;
        const auto r_part = amp::amp_allocate_mixed_precision(ts, nullptr, &partial, o);
        check(!r_part.ok && r_part.error_msg.find("1 of 9") != std::string::npos,
              "M14: partial measured probe coverage (1 of 9) fails closed without --allow-flat-sens");

        // [M14-R2] Wrong-layer probe (name matches blk.0, but layer_idx == 1) MUST NOT satisfy strict layer-0 coverage!
        std::vector<amp::AmpProbeRecord> wrong_layer;
        for (int i = 0; i < 9; ++i) {
            amp::AmpProbeRecord p; p.tensor_name = ts[(size_t) i].name; p.layer_idx = (i == 0 ? 1 : i);
            p.delta_kld = 0.01; p.is_measured = 1u;
            wrong_layer.push_back(p);
        }
        const auto r_wl = amp::amp_allocate_mixed_precision(ts, nullptr, &wrong_layer, o);
        check(!r_wl.ok && r_wl.error_msg.find("8 of 9") != std::string::npos,
              "M14-R2: layer-1 probe for blk.0 tensor does NOT satisfy strict layer-0 coverage");

        // [M14] Conflicting duplicate measured probes for the same tensor MUST fail closed!
        std::vector<amp::AmpProbeRecord> conflict;
        for (int i = 0; i < 9; ++i) {
            amp::AmpProbeRecord p; p.tensor_name = ts[(size_t) i].name; p.layer_idx = i; p.delta_kld = 0.01; p.is_measured = 1u;
            conflict.push_back(p);
        }
        amp::AmpProbeRecord dup = conflict[0]; dup.delta_kld = 0.05;
        conflict.push_back(dup);
        const auto r_dup = amp::amp_allocate_mixed_precision(ts, nullptr, &conflict, o);
        check(!r_dup.ok && r_dup.error_msg.find("conflicting duplicate") != std::string::npos,
              "M14: conflicting duplicate measured probes rejected");

        // Reason-coded probe-evidence contract: below_floor / skipped_stride / skipped_ram / perturb_fail
        // satisfy the record-presence guard while missing records still fail closed.
        std::vector<amp::AmpProbeRecord> reason_coded;
        for (int i = 0; i < 9; ++i) {
            amp::AmpProbeRecord p;
            p.tensor_name = ts[(size_t) i].name; p.layer_idx = i;
            if (i < 4) {
                p.is_measured = amp::AMP_PROBE_MEASURED; p.delta_kld = 0.01;
            } else if (i == 4 || i == 5) {
                p.is_measured = amp::AMP_PROBE_BELOW_FLOOR; p.delta_kld = 1e-5;
            } else if (i == 6) {
                p.is_measured = amp::AMP_PROBE_SKIPPED_STRIDE; p.delta_kld = 0.0;
            } else if (i == 7) {
                p.is_measured = amp::AMP_PROBE_SKIPPED_RAM; p.delta_kld = 0.0;
            } else {
                p.is_measured = amp::AMP_PROBE_PERTURB_FAIL; p.delta_kld = 0.0;
            }
            reason_coded.push_back(p);
        }
        const auto r_rc = amp::amp_allocate_mixed_precision(ts, nullptr, &reason_coded, o);
        check(r_rc.ok, "reason-coded probe records (measured/below_floor/skipped_stride/skipped_ram/perturb_fail) satisfy strict guard");

        o.allow_flat_sens = true;
        const auto r_opt = amp::amp_allocate_mixed_precision(ts, nullptr, &partial, o);
        check(r_opt.ok, "allow_flat_sens=true explicitly unlocks allocation with partial/missing probes");
    }

    // 6B: End-to-end CLI checks on 2-layer x 128-expert Nano fixture (NE=128 allows genuine optional promotions!)
    const fs::path quant   = sibling_exe(self_exe, "llama-amp-quantize");
    const fs::path planner = sibling_exe(self_exe, "llama-m5-plan");
    check(fs::exists(quant) && fs::exists(planner), "test-enc-v2 needs llama-amp-quantize and llama-m5-plan next to it");
    if (!fs::exists(quant) || !fs::exists(planner)) return;

    std::random_device rd;
    const fs::path work = fs::temp_directory_path() /
        ("test_enc_v2_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()) + "_" + std::to_string(rd()));
    fs::create_directories(work);

    const int64_t LAT = 256, FF = 512, D = 512, NE = 128, NL = 2;
    const fs::path model = work / "nano_tiny.gguf";
    const fs::path cal_ok = work / "cal_ok.ampcal";
    const fs::path cal_noprobe = work / "cal_noprobe.ampcal";

    {
        struct ggml_init_params ip = { 128u * 1024u * 1024u, nullptr, false };
        struct ggml_context * c = ggml_init(ip);
        struct gguf_context * g = gguf_init_empty();
        gguf_set_val_str(g, "general.architecture", "nemochonk");
        gguf_set_val_u32(g, "nemochonk.block_count", (uint32_t) NL);
        gguf_set_val_u32(g, "nemochonk.attention.head_count_kv", 1u);
        gguf_set_val_u32(g, "nemochonk.attention.key_length", 256u);
        gguf_set_val_u32(g, "nemochonk.expert_count", (uint32_t) NE);
        auto add_bf16 = [&](const std::string & nm, int64_t K, int64_t M) {
            ggml_tensor * t = (M == 1) ? ggml_new_tensor_1d(c, GGML_TYPE_F32, K) : ggml_new_tensor_2d(c, GGML_TYPE_BF16, K, M);
            ggml_set_name(t, nm.c_str());
            if (M == 1) {
                float * p = (float *) t->data;
                for (int64_t i = 0; i < K; ++i) p[i] = 1.0f;
            } else {
                ggml_bf16_t * p = (ggml_bf16_t *) t->data;
                for (int64_t i = 0; i < K * M; ++i) p[i] = ggml_fp32_to_bf16(((float) ((i * 37) % 2001) - 1000.0f) * 1e-4f);
            }
            gguf_add_tensor(g, t);
        };
        add_bf16("token_embd.weight", D, 64);
        add_bf16("output_norm.weight", D, 1);
        add_bf16("output.weight", D, 64);
        for (int64_t l = 0; l < NL; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            add_bf16(pfx + "attn_norm.weight", D, 1);
            add_bf16(pfx + "attn_q.weight", D, D);
            if (l == 0) add_bf16(pfx + "ffn_up.weight", D, 4096); // >=2M elems: allocatable non-structural dense FFN
            add_bf16(pfx + "ffn_latent_down.weight", D, LAT);
            add_bf16(pfx + "ffn_latent_up.weight",   LAT, D);
            for (int kind = 1; kind <= 2; ++kind) {
                const int64_t K = kind == 1 ? LAT : FF, M = kind == 1 ? FF : LAT;
                ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_MXFP4, K, M, NE);
                ggml_set_name(t, (pfx + (kind == 1 ? "ffn_up_exps.weight" : "ffn_down_exps.weight")).c_str());
                uint8_t * d = (uint8_t *) t->data;
                const size_t nblk = ggml_nbytes(t) / 17u;
                for (size_t b = 0; b < nblk; ++b) {
                    d[b * 17] = (uint8_t) (121 + (int) (b % 8u));
                    for (int j = 1; j <= 16; ++j) d[b * 17 + j] = (uint8_t) ((b + (size_t) j) & 0xFF);
                }
                gguf_add_tensor(g, t);
            }
        }
        gguf_write_to_file(g, model.string().c_str(), false);
        gguf_free(g);
        ggml_free(c);
    }

    uint64_t expected_tok_l0 = 0;
    auto make_tiny_cal = [&](const fs::path & out_cal, bool with_probes, bool dup_conflict = false) {
        std::array<uint8_t, 32> msha{}; uint64_t msz = 0;
        check(amp::fingerprint_gguf_header(model, msha, msz), "fingerprint tiny nano model");
        // Compute exact per-layer total counts so topk=1 matches n_tokens_cal cleanly!
        uint64_t tot_counts = 0;
        for (int64_t e = 0; e < NE; ++e) tot_counts += (uint64_t) (500 + (NE - e) * 17);
        expected_tok_l0 = tot_counts;

        amp::AmpCalMetadata meta;
        meta.arch = "nemochonk"; meta.model_file_size = msz; meta.model_sha256 = msha;
        meta.n_tokens_cal = tot_counts; meta.n_chunks = 1; meta.n_layers = (uint32_t) NL;
        uint32_t gid = 0;
        std::vector<amp::AmpHessGroupData> groups;
        auto push_2d = [&](const std::string & nm, int64_t K, int64_t M, int32_t L) {
            amp::AmpTensorRecord tr;
            tr.name = nm; tr.ne[0] = K; tr.ne[1] = M; tr.ne[2] = 1; tr.ne[3] = 1;
            tr.layer_idx = L; tr.hess_group_id = gid;
            tr.role_flags = amp::amp_classify_tensor_role(nm, K, M, 1);
            meta.topology.tensors.push_back(tr);
            amp::AmpHessGroupData g;
            g.group_id = gid; g.rep_name = nm; g.K = K; g.n_experts = 1; g.kind = amp::AMP_HESS_DIAG_ONLY;
            g.shared_ntok = 512.0; g.diag_f64.assign((size_t) K, 1.5); g.expert_counts = { 512u }; g.raw_expert_counts = { 512u };
            groups.push_back(std::move(g));
            if (with_probes) {
                amp::AmpProbeRecord pr; pr.tensor_name = nm; pr.delta_kld = 0.002; pr.probe_rel_mse = 0.01; pr.layer_idx = L; pr.is_measured = 1u;
                meta.probes.push_back(pr);
            }
            ++gid;
        };
        for (int64_t l = 0; l < NL; ++l) {
            const std::string pfx = "blk." + std::to_string(l) + ".";
            push_2d(pfx + "attn_q.weight", D, D, (int32_t) l);
            if (l == 0) push_2d(pfx + "ffn_up.weight", D, 4096, (int32_t) l);
            push_2d(pfx + "ffn_latent_down.weight", D, LAT, (int32_t) l);
            push_2d(pfx + "ffn_latent_up.weight",   LAT, D, (int32_t) l);
            for (int kind = 1; kind <= 2; ++kind) {
                amp::AmpTensorRecord tr;
                tr.name = pfx + (kind == 1 ? "ffn_up_exps.weight" : "ffn_down_exps.weight");
                tr.ne[0] = kind == 1 ? LAT : FF; tr.ne[1] = kind == 1 ? FF : LAT; tr.ne[2] = NE; tr.ne[3] = 1;
                tr.layer_idx = (int32_t) l; tr.hess_group_id = gid;
                tr.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN; tr.is_moe_3d = 1;
                meta.topology.tensors.push_back(tr);
                amp::AmpHessGroupData g;
                g.group_id = gid; g.rep_name = tr.name; g.K = tr.ne[0]; g.n_experts = NE;
                g.kind = amp::AMP_HESS_DIAG_ONLY; g.shared_ntok = 512.0;
                g.diag_f64.assign((size_t) NE * (size_t) g.K, 1.5);
                g.expert_counts.resize((size_t) NE); g.raw_expert_counts.resize((size_t) NE);
                g.has_gate_mass = 1u; g.gate_sum.resize((size_t) NE); g.gate_sq.resize((size_t) NE);
                for (int64_t e = 0; e < NE; ++e) {
                    const int64_t perm_e = (e + l * 13) % NE;
                    const uint64_t rc = (uint64_t) (500 + (NE - perm_e) * 17);
                    g.raw_expert_counts[(size_t) e] = rc;
                    g.expert_counts[(size_t) e] = rc / 2 + 1;
                    g.gate_sum[(size_t) e] = (double) rc * 0.25;
                    g.gate_sq[(size_t) e]  = (double) rc * (0.05 + 0.01 * (double) (e % 5));
                }
                groups.push_back(std::move(g));
                if (with_probes) {
                    amp::AmpProbeRecord pr; pr.tensor_name = tr.name; pr.delta_kld = 0.001 * (double) (l + 1) * (double) kind;
                    pr.probe_rel_mse = 0.01; pr.layer_idx = (int32_t) l; pr.is_measured = 1u;
                    meta.probes.push_back(pr);
                    if (dup_conflict && l == 0 && kind == 1) {
                        pr.delta_kld = 0.099;
                        meta.probes.push_back(pr);
                    }
                }
                ++gid;
            }
        }
        amp::AmpCalWriter w; std::string e;
        check(w.open(out_cal.string(), meta, &e), "open tiny cal writer");
        for (const auto & g : groups) check(w.write_hess_group(g, &e), "write tiny cal group");
        check(w.finalize(meta, &e), "finalize tiny cal");
    };
    make_tiny_cal(cal_ok, true);
    make_tiny_cal(cal_noprobe, false);
    const fs::path cal_dup_conflict = work / "cal_dup_conflict.ampcal";
    make_tiny_cal(cal_dup_conflict, true, /*dup_conflict=*/true);

    auto q = [](const fs::path & p) { return "\"" + p.string() + "\""; };
    const std::string Q = q(quant), P = q(planner);

    // CLI 1 [M14]: llama-amp-quantize fails closed on 0-probe cal AND --no-probe does NOT bypass it!
    {
        const fs::path l1 = work / "q_noprobe_fail.log", l2 = work / "q_noprobe_bypass.log", l3 = work / "q_noprobe_ok.log";
        const std::string base = Q + " -m " + q(model) + " --cal " + q(cal_noprobe) + " --bpw 4.5 --no-fold --cpu-only -t 2 --dry-run";
        check(run_cmd(base + " > " + q(l1) + " 2>&1") != 0 &&
              read_file_str(l1).find("--allow-flat-sens") != std::string::npos,
              "CLI llama-amp-quantize refuses 0-probe .ampcal without --allow-flat-sens");
        check(run_cmd(base + " --no-probe > " + q(l2) + " 2>&1") != 0 &&
              read_file_str(l2).find("--allow-flat-sens") != std::string::npos,
              "M14: --no-probe does NOT bypass 0-probe guard on a loaded .ampcal");
        check(run_cmd(base + " --allow-flat-sens > " + q(l3) + " 2>&1") == 0,
              "CLI llama-amp-quantize --allow-flat-sens explicitly overrides 0-probe guard");
    }

    // CLI 2: --plan-file dead formats (115/116/117) blocked on non-Inkling even with --force-plan / --allow-exp-formats
    {
        const fs::path pf = work / "exp117.plan", pf116 = work / "exp116.plan", l1 = work / "q_exp_fail.log", l2 = work / "q_exp_force.log", l3 = work / "q_exp_ok.log";
        { std::ofstream o(pf); o << "blk.0.ffn_up.weight ait4_u\n"; }
        { std::ofstream o(pf116); o << "blk.0.ffn_up.weight ait3_u\n"; }
        const std::string base = Q + " -m " + q(model) + " --cal " + q(cal_ok) + " --bpw 4.5 --no-fold --cpu-only -t 2 --dry-run --plan-file " + q(pf);
        check(run_cmd(base + " > " + q(l1) + " 2>&1") != 0 &&
              read_file_str(l1).find("dead format set 113-121") != std::string::npos,
              "CLI --plan-file blocks dead type 117 (AIT4_U) by default");
        check(run_cmd(base + " --force-plan --allow-exp-formats > " + q(l2) + " 2>&1") != 0 &&
              read_file_str(l2).find("dead format set 113-121") != std::string::npos,
              "dead type 117 stays blocked on non-Inkling even with --force-plan --allow-exp-formats");
        check(run_cmd(Q + " -m " + q(model) + " --cal " + q(cal_ok) + " --bpw 4.5 --no-fold --cpu-only -t 2 --dry-run --plan-file " + q(pf116) + " > " + q(l3) + " 2>&1") != 0 &&
              read_file_str(l3).find("dead format set 113-121") != std::string::npos,
              "CLI --plan-file blocks dead type 116 (AIT3_U) on non-Inkling");
    }

    // CLI 3 [B1]: Static B2 split never promotes to ID 130 (AIT4_U2_512) & explicit --moe-bucket-hot-type ait4_u blocked
    {
        const fs::path qwen_m = work / "qwen4exp.gguf", qwen_cal = work / "qwen4exp.ampcal";
        {
            struct ggml_init_params ip = { 64u * 1024u * 1024u, nullptr, false };
            struct ggml_context * c = ggml_init(ip);
            struct gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", "qwen4exp");
            gguf_set_val_u32(g, "qwen4exp.block_count", 1u);
            gguf_set_val_u32(g, "qwen4exp.expert_count", 4u);
            gguf_set_val_u32(g, "qwen4exp.expert_used_count", 1u);
            auto add_t = [&](const std::string & nm, int64_t K, int64_t M, int64_t E3) {
                ggml_tensor * t = (E3 > 1) ? ggml_new_tensor_3d(c, GGML_TYPE_BF16, K, M, E3)
                                           : (M == 1 ? ggml_new_tensor_1d(c, GGML_TYPE_F32, K) : ggml_new_tensor_2d(c, GGML_TYPE_BF16, K, M));
                ggml_set_name(t, nm.c_str());
                std::memset(t->data, 0, ggml_nbytes(t));
                gguf_add_tensor(g, t);
            };
            add_t("token_embd.weight", 512, 64, 1);
            add_t("output_norm.weight", 512, 1, 1);
            add_t("output.weight", 512, 64, 1);
            add_t("blk.0.ffn_gate_inp.weight", 512, 4, 1);
            add_t("blk.0.ffn_gate_up_exps.weight", 512, 1024, 4);
            add_t("blk.0.ffn_down_exps.weight", 1024, 512, 4);
            gguf_write_to_file(g, qwen_m.string().c_str(), false);
            gguf_free(g); ggml_free(c);
        }
        {
            std::array<uint8_t, 32> msha{}; uint64_t msz = 0;
            check(amp::fingerprint_gguf_header(qwen_m, msha, msz), "fingerprint qwen4exp");
            amp::AmpCalMetadata meta;
            meta.arch = "qwen4exp"; meta.model_file_size = msz; meta.model_sha256 = msha;
            meta.n_tokens_cal = 1000u; meta.n_chunks = 1; meta.n_layers = 1;
            std::vector<amp::AmpHessGroupData> groups;
            auto add_3d = [&](uint32_t gid, const std::string & nm, int64_t K, int64_t M) {
                amp::AmpTensorRecord tr; tr.name = nm; tr.ne[0] = K; tr.ne[1] = M; tr.ne[2] = 4; tr.ne[3] = 1;
                tr.layer_idx = 0; tr.hess_group_id = gid; tr.role_flags = amp::AMP_ROLE_MOE_EXPERT | amp::AMP_ROLE_FFN; tr.is_moe_3d = 1;
                meta.topology.tensors.push_back(tr);
                amp::AmpHessGroupData g; g.group_id = gid; g.rep_name = nm; g.K = K; g.n_experts = 4; g.kind = amp::AMP_HESS_DIAG_ONLY;
                g.shared_ntok = 1000.0; g.diag_f64.assign((size_t) (4 * K), 1.0);
                g.raw_expert_counts = { 500u, 300u, 150u, 50u }; g.expert_counts = { 250u, 150u, 75u, 25u };
                groups.push_back(std::move(g));
                amp::AmpProbeRecord pr; pr.tensor_name = nm; pr.delta_kld = 0.002; pr.probe_rel_mse = 0.01; pr.layer_idx = 0; pr.is_measured = 1u;
                meta.probes.push_back(pr);
            };
            add_3d(0, "blk.0.ffn_gate_up_exps.weight", 512, 1024);
            add_3d(1, "blk.0.ffn_down_exps.weight", 1024, 512);
            {
                amp::AmpTensorRecord tr; tr.name = "output.weight"; tr.ne[0] = 512; tr.ne[1] = 64; tr.ne[2] = 1; tr.ne[3] = 1;
                tr.layer_idx = -1; tr.hess_group_id = 2; tr.role_flags = amp::AMP_ROLE_OUTPUT;
                meta.topology.tensors.push_back(tr);
                amp::AmpHessGroupData g; g.group_id = 2; g.rep_name = tr.name; g.K = 512; g.n_experts = 1; g.kind = amp::AMP_HESS_DIAG_ONLY;
                g.shared_ntok = 1000.0; g.diag_f64.assign(512, 1.0); g.raw_expert_counts = { 1000u }; g.expert_counts = { 1000u };
                groups.push_back(std::move(g));
                amp::AmpProbeRecord pr; pr.tensor_name = tr.name; pr.delta_kld = 0.002; pr.probe_rel_mse = 0.01; pr.layer_idx = -1; pr.is_measured = 1u;
                meta.probes.push_back(pr);
            }
            amp::AmpCalWriter w; std::string e;
            check(w.open(qwen_cal.string(), meta, &e), "open qwen4exp cal");
            for (const auto & g : groups) check(w.write_hess_group(g, &e), "write qwen4exp group");
            check(w.finalize(meta, &e), "finalize qwen4exp cal");
        }
        const fs::path lb2 = work / "b2_prod.log", lb2_ov = work / "b2_exp_ov.log";
        const int rc_b2 = run_cmd(Q + " -m " + q(qwen_m) + " --cal " + q(qwen_cal) +
                                  " --bpw 3.5 --moe-bucket-split 0.25 --no-fold --cpu-only -t 2 --dry-run -v > " + q(lb2) + " 2>&1");
        const std::string b2_txt = read_file_str(lb2);
        if (rc_b2 != 0) fprintf(stderr, "  [diag b2_prod.log rc=%d]:\n%s\n", rc_b2, b2_txt.c_str());
        check(rc_b2 == 0 &&
              b2_txt.find("ait4_u ") == std::string::npos &&
              b2_txt.find("ait2_u ") == std::string::npos && b2_txt.find("ait3_u ") == std::string::npos,
              "static B2 split (--bpw 3.5 --moe-bucket-split 0.25) emits zero dead 115/116/117 formats (qualified AIT4_U2_512 allowed on K%512==0)");
        check(run_cmd(Q + " -m " + q(qwen_m) + " --cal " + q(qwen_cal) +
                      " --bpw 3.5 --moe-bucket-split 0.25 --moe-bucket-hot-type ait4_u --no-fold --cpu-only -t 2 --dry-run > " + q(lb2_ov) + " 2>&1") != 0 &&
              read_file_str(lb2_ov).find("113-121") != std::string::npos,
              "explicit --moe-bucket-hot-type ait4_u rejected by centralized dead-format policy");
    }

    // CLI 4 [M5 + Latent Reservation]: --m5-budget-only reserves latents AND handles non-monotonic floor transitions!
    {
        auto get_exp_max = [&](const std::string & lf, uint64_t tgt_bytes) -> long long {
            const fs::path bf = work / ("bud_" + lf + "_" + std::to_string(tgt_bytes) + ".txt");
            const fs::path lg = work / ("bud_" + lf + "_" + std::to_string(tgt_bytes) + ".log");
            const int rc = run_cmd(Q + " -m " + q(model) + " --cal " + q(cal_ok) +
                                   " --agentic-protect --keep-structural-full --no-fold --cpu-only -t 2"
                                   " --m5-budget-only --target-bytes " + std::to_string(tgt_bytes) + " --latent-fmt " + lf +
                                   " --m5-budget-out " + q(bf) + " > " + q(lg) + " 2>&1");
            if (rc != 0) return -1;
            std::istringstream is(read_file_str(bf)); std::string k; long long v = -1;
            while (is >> k) { if (k == "expert_bytes_max" && (is >> v)) return v; }
            return -1;
        };
        const long long b_65   = get_exp_max("ai65nl", 58000000ULL);
        const long long b_8h   = get_exp_max("ai8h",   58000000ULL);
        const long long b_bf16 = get_exp_max("bf16",   58000000ULL);
        check(b_65 > b_8h && b_8h > b_bf16 && b_bf16 > 0,
              "CLI --m5-budget-only reserves latent bytes BEFORE expert budgeting (ai65nl > ai8h > bf16 expert_bytes_max)");

        // [M5-R2] Genuine PASS(63) -> FAIL(64) -> PASS(65) non-monotonicity on 2x2112 experts (b_max_steps=65 > 64)!
        // With 33.55M allocatable ffn_down params (2 x [4096x4096]), at step 65 residual est_target_bpw < 3.2 (protect_early
        // floor drops from 4.0 bpw = 17.85 MB to 3.0/2.0 bpw = 12.87 MB -> PASS at 13.20 MB), while at step 64
        // est_target_bpw >= 3.2 (needs 17.85 MB vs 16.74 MB -> FAIL) and at step 63 budget 20.28 MB >= 17.85 MB -> PASS.
        {
            const int64_t NE_BIG = 2112;
            const fs::path big_m = work / "m5_big2112.gguf";
            {
                struct ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
                struct ggml_context * c = ggml_init(ip);
                struct gguf_context * g = gguf_init_empty();
                gguf_set_val_str(g, "general.architecture", "nemochonk");
                gguf_set_val_u32(g, "nemochonk.block_count", 2u);
                gguf_set_val_u32(g, "nemochonk.attention.head_count_kv", 1u);
                gguf_set_val_u32(g, "nemochonk.attention.key_length", 256u);
                gguf_set_val_u32(g, "nemochonk.expert_count", (uint32_t) NE_BIG);
                auto add_meta = [&](const std::string & nm, ggml_type tp, int64_t K, int64_t M, int64_t E3) {
                    ggml_tensor * t = (E3 > 1) ? ggml_new_tensor_3d(c, tp, K, M, E3)
                                               : (M == 1 ? ggml_new_tensor_1d(c, tp, K) : ggml_new_tensor_2d(c, tp, K, M));
                    ggml_set_name(t, nm.c_str());
                    gguf_add_tensor(g, t);
                };
                add_meta("token_embd.weight", GGML_TYPE_BF16, 512, 64, 1);
                add_meta("output_norm.weight", GGML_TYPE_F32, 512, 1, 1);
                add_meta("output.weight", GGML_TYPE_BF16, 512, 64, 1);
                for (int l = 0; l < 2; ++l) {
                    const std::string pfx = "blk." + std::to_string(l) + ".";
                    add_meta(pfx + "attn_norm.weight", GGML_TYPE_F32, 512, 1, 1);
                    add_meta(pfx + "ffn_down.weight", GGML_TYPE_BF16, 4096, 4096, 1); // 16.78M params/layer -> 33.55M total
                    add_meta(pfx + "ffn_latent_down.weight", GGML_TYPE_BF16, 512, LAT, 1);
                    add_meta(pfx + "ffn_latent_up.weight",   GGML_TYPE_BF16, LAT, 512, 1);
                    add_meta(pfx + "ffn_up_exps.weight",   GGML_TYPE_MXFP4, LAT, FF, NE_BIG);
                    add_meta(pfx + "ffn_down_exps.weight", GGML_TYPE_MXFP4, FF, LAT, NE_BIG);
                }
                gguf_write_to_file(g, big_m.string().c_str(), /*only_meta=*/true);
                const size_t data_end = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, gguf_get_n_tensors(g) - 1) +
                                        gguf_get_tensor_size(g, gguf_get_n_tensors(g) - 1);
                gguf_free(g); ggml_free(c);
                // Sparse-extend GGUF to full data size (0 disk blocks, valid GGUF header + size!)
                fs::resize_file(big_m, data_end);
            }
            // Compute exact non-monotonic target where step 63 PASS, step 64 FAIL, step 65 PASS!
            amp::AmpM5Tier bh_t, bc_t;
            amp::amp_m5_find_tier("mx4", bh_t); amp::amp_m5_find_tier("aif25", bc_t);
            amp::AmpM5ExpertShape bs_big{ LAT, FF, NE_BIG };
            const uint64_t pay65 = 2ULL * (2080ULL * amp::amp_m5_tier_expert_bytes(bh_t, bs_big) +
                                           32ULL   * amp::amp_m5_tier_expert_bytes(bc_t, bs_big));
            // Probe exact fixed_bytes at step 65 via amp_allocate_mixed_precision on the same tensor inventory
            std::vector<amp::AmpAllocTensorInfo> m5_ts;
            auto push_m5 = [&](const std::string & nm, ggml_type tp, int64_t K, int64_t M, int64_t E3) {
                amp::AmpAllocTensorInfo ti;
                ti.name = nm; ti.ne[0] = K; ti.ne[1] = M; ti.ne[2] = E3; ti.ne[3] = 1;
                ti.src_type = tp; ti.layer_idx = amp::amp_parse_layer_idx(nm);
                ti.role_flags = amp::amp_classify_tensor_role(nm, K, M, E3);
                ti.is_moe_3d = (E3 > 1); ti.is_linear = (M > 1); ti.observed = true;
                m5_ts.push_back(ti);
            };
            push_m5("token_embd.weight", GGML_TYPE_BF16, 512, 64, 1);
            push_m5("output_norm.weight", GGML_TYPE_F32, 512, 1, 1);
            push_m5("output.weight", GGML_TYPE_BF16, 512, 64, 1);
            for (int l = 0; l < 2; ++l) {
                const std::string pfx = "blk." + std::to_string(l) + ".";
                push_m5(pfx + "attn_norm.weight", GGML_TYPE_F32, 512, 1, 1);
                push_m5(pfx + "ffn_down.weight", GGML_TYPE_BF16, 4096, 4096, 1);
                push_m5(pfx + "ffn_latent_down.weight", GGML_TYPE_BF16, 512, LAT, 1);
                push_m5(pfx + "ffn_latent_up.weight",   GGML_TYPE_BF16, LAT, 512, 1);
                push_m5(pfx + "ffn_up_exps.weight",   GGML_TYPE_MXFP4, LAT, FF, NE_BIG);
                push_m5(pfx + "ffn_down_exps.weight", GGML_TYPE_MXFP4, FF, LAT, NE_BIG);
            }
            auto set_m5_step = [&](int64_t s) {
                const int64_t nh = s * 32, nc = NE_BIG - nh;
                for (auto & ti : m5_ts) {
                    if (!ti.is_moe_3d) continue;
                    const bool is_up = ti.name.find("ffn_up_exps") != std::string::npos;
                    const ggml_type th = is_up ? bh_t.t_up : bh_t.t_down, tc = is_up ? bc_t.t_up : bc_t.t_down;
                    uint64_t ext = (uint64_t) GGML_PAD(amp::amp_exact_tensor_nbytes(th, ti.ne[0], ti.ne[1], nh), 32) +
                                   (uint64_t) GGML_PAD(amp::amp_exact_tensor_nbytes(tc, ti.ne[0], ti.ne[1], nc), 32);
                    if (is_up) ext += (uint64_t) GGML_PAD((size_t) NE_BIG * sizeof(uint16_t), 32);
                    ti.external_fixed_bytes = ext;
                }
            };
            amp::AmpAllocOptions om5;
            om5.n_layers_total = 2; om5.protect_agentic = true; om5.keep_structural_full = true;
            om5.latent_fmt = amp::AMP_LATENT_FMT_AI65NL; om5.require_measured_probes = false;
            set_m5_step(65);
            om5.target_total_bytes = 700000000ULL;
            const auto r_probe = amp::amp_allocate_mixed_precision(m5_ts, nullptr, nullptr, om5);
            // Set residual alloc_budget(65) = 13.20 MB (< 3.2 bpw threshold 13.43 MB, > 3.0/2.0 floor 12.87 MB!)
            const uint64_t nonmono_tgt = r_probe.fixed_bytes + 16ULL * 1024ULL * 1024ULL + 13200000ULL;
            om5.target_total_bytes = nonmono_tgt;
            set_m5_step(60); const auto r60 = amp::amp_allocate_mixed_precision(m5_ts, nullptr, nullptr, om5);
            set_m5_step(64); const auto r64 = amp::amp_allocate_mixed_precision(m5_ts, nullptr, nullptr, om5);
            set_m5_step(65); const auto r65 = amp::amp_allocate_mixed_precision(m5_ts, nullptr, nullptr, om5);
            check(r60.ok && !r64.ok && r65.ok,
                  "M5-R2 fixture proves genuine non-monotonicity: step 60 PASS, step 64 FAIL, step 65 PASS");

            const fs::path big_bf = work / "bud_big2112.txt", big_lg = work / "bud_big2112.log";
            const int rc_big = run_cmd(Q + " -m " + q(big_m) + " --no-cal --allow-unweighted --agentic-protect --keep-structural-full --no-fold --cpu-only -t 2"
                                       " --m5-budget-only --target-bytes " + std::to_string(nonmono_tgt) + " --latent-fmt ai65nl"
                                       " --m5-budget-out " + q(big_bf) + " > " + q(big_lg) + " 2>&1");
            long long big_exp = -1;
            { std::istringstream is(read_file_str(big_bf)); std::string k; while (is >> k) if (k == "expert_bytes_max" && (is >> big_exp)) break; }
            check(rc_big == 0 && (uint64_t) big_exp >= pay65,
                  "M5-R2: 2x2112 experts (b_max_steps=65 > 64) finds exact step-65 ceiling across PASS->FAIL->PASS jump");

            // [M5-R3] Large-search branch (b_max_steps = 257 > 256, 2x8,256 experts): PASS(252) -> FAIL(256) -> PASS(257)!
            const int64_t NE_XL = 8256;
            const fs::path xl_m = work / "m5_xl8256.gguf";
            {
                struct ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
                struct ggml_context * c = ggml_init(ip);
                struct gguf_context * g = gguf_init_empty();
                gguf_set_val_str(g, "general.architecture", "nemochonk");
                gguf_set_val_u32(g, "nemochonk.block_count", 2u);
                gguf_set_val_u32(g, "nemochonk.attention.head_count_kv", 1u);
                gguf_set_val_u32(g, "nemochonk.attention.key_length", 256u);
                gguf_set_val_u32(g, "nemochonk.expert_count", (uint32_t) NE_XL);
                auto add_meta = [&](const std::string & nm, ggml_type tp, int64_t K, int64_t M, int64_t E3) {
                    ggml_tensor * t = (E3 > 1) ? ggml_new_tensor_3d(c, tp, K, M, E3)
                                               : (M == 1 ? ggml_new_tensor_1d(c, tp, K) : ggml_new_tensor_2d(c, tp, K, M));
                    ggml_set_name(t, nm.c_str());
                    gguf_add_tensor(g, t);
                };
                add_meta("token_embd.weight", GGML_TYPE_BF16, 512, 64, 1);
                add_meta("output_norm.weight", GGML_TYPE_F32, 512, 1, 1);
                add_meta("output.weight", GGML_TYPE_BF16, 512, 64, 1);
                for (int l = 0; l < 2; ++l) {
                    const std::string pfx = "blk." + std::to_string(l) + ".";
                    add_meta(pfx + "attn_norm.weight", GGML_TYPE_F32, 512, 1, 1);
                    add_meta(pfx + "ffn_down.weight", GGML_TYPE_BF16, 4096, 4096, 1);
                    add_meta(pfx + "ffn_latent_down.weight", GGML_TYPE_BF16, 512, LAT, 1);
                    add_meta(pfx + "ffn_latent_up.weight",   GGML_TYPE_BF16, LAT, 512, 1);
                    add_meta(pfx + "ffn_up_exps.weight",   GGML_TYPE_MXFP4, LAT, FF, NE_XL);
                    add_meta(pfx + "ffn_down_exps.weight", GGML_TYPE_MXFP4, FF, LAT, NE_XL);
                }
                gguf_write_to_file(g, xl_m.string().c_str(), /*only_meta=*/true);
                const size_t data_end = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, gguf_get_n_tensors(g) - 1) +
                                        gguf_get_tensor_size(g, gguf_get_n_tensors(g) - 1);
                gguf_free(g); ggml_free(c);
                fs::resize_file(xl_m, data_end);
            }
            amp::AmpM5ExpertShape bs_xl{ LAT, FF, NE_XL };
            const uint64_t pay257 = 2ULL * (8224ULL * amp::amp_m5_tier_expert_bytes(bh_t, bs_xl) +
                                            32ULL   * amp::amp_m5_tier_expert_bytes(bc_t, bs_xl));
            auto m5_xl_ts = m5_ts;
            for (auto & ti : m5_xl_ts) { if (ti.is_moe_3d) ti.ne[2] = NE_XL; }
            auto set_xl_step = [&](int64_t s) {
                const int64_t nh = s * 32, nc = NE_XL - nh;
                for (auto & ti : m5_xl_ts) {
                    if (!ti.is_moe_3d) continue;
                    const bool is_up = ti.name.find("ffn_up_exps") != std::string::npos;
                    const ggml_type th = is_up ? bh_t.t_up : bh_t.t_down, tc = is_up ? bc_t.t_up : bc_t.t_down;
                    uint64_t ext = (uint64_t) GGML_PAD(amp::amp_exact_tensor_nbytes(th, ti.ne[0], ti.ne[1], nh), 32) +
                                   (uint64_t) GGML_PAD(amp::amp_exact_tensor_nbytes(tc, ti.ne[0], ti.ne[1], nc), 32);
                    if (is_up) ext += (uint64_t) GGML_PAD((size_t) NE_XL * sizeof(uint16_t), 32);
                    ti.external_fixed_bytes = ext;
                }
            };
            set_xl_step(257);
            om5.target_total_bytes = 3000000000ULL;
            const auto r_xl_probe = amp::amp_allocate_mixed_precision(m5_xl_ts, nullptr, nullptr, om5);
            const uint64_t xl_tgt = r_xl_probe.fixed_bytes + 16ULL * 1024ULL * 1024ULL + 13200000ULL;
            om5.target_total_bytes = xl_tgt;
            set_xl_step(252); const auto r252 = amp::amp_allocate_mixed_precision(m5_xl_ts, nullptr, nullptr, om5);
            set_xl_step(256); const auto r256 = amp::amp_allocate_mixed_precision(m5_xl_ts, nullptr, nullptr, om5);
            set_xl_step(257); const auto r257 = amp::amp_allocate_mixed_precision(m5_xl_ts, nullptr, nullptr, om5);
            check(r252.ok && !r256.ok && r257.ok,
                  "M5-R3 fixture proves genuine non-monotonicity on 2x8256: step 252 PASS, step 256 FAIL, step 257 PASS");
            const fs::path xl_bf = work / "bud_xl8256.txt", xl_lg = work / "bud_xl8256.log";
            const int rc_xl = run_cmd(Q + " -m " + q(xl_m) + " --no-cal --allow-unweighted --agentic-protect --keep-structural-full --no-fold --cpu-only -t 2"
                                      " --m5-budget-only --target-bytes " + std::to_string(xl_tgt) + " --latent-fmt ai65nl"
                                      " --m5-budget-out " + q(xl_bf) + " > " + q(xl_lg) + " 2>&1");
            long long xl_exp = -1;
            { std::istringstream is(read_file_str(xl_bf)); std::string k; while (is >> k) if (k == "expert_bytes_max" && (is >> xl_exp)) break; }
            check(rc_xl == 0 && (uint64_t) xl_exp >= pay257,
                  "M5-R3: 2x8256 experts (b_max_steps=257 > 256 large-search branch) finds exact step-257 ceiling");
        }

        // Existing AIT4_U (ID 117) source tensor at K % 512 == 0 MUST be blocked from verbatim passthrough on non-Inkling, and Inkling override requires --allow-exp-formats
        {
            const fs::path exp_src_m = work / "src_ait4u.gguf", exp_ink_m = work / "src_ait4u_ink.gguf";
            for (const auto & pair : std::vector<std::pair<fs::path, const char *>>{ { exp_src_m, "nemochonk" }, { exp_ink_m, "inkling2" } }) {
                struct ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/false };
                struct ggml_context * c = ggml_init(ip);
                struct gguf_context * g = gguf_init_empty();
                gguf_set_val_str(g, "general.architecture", pair.second);
                gguf_set_val_u32(g, (std::string(pair.second) + ".block_count").c_str(), 1u);
                ggml_tensor * t0 = ggml_new_tensor_2d(c, GGML_TYPE_BF16, 512, 64);   ggml_set_name(t0, "token_embd.weight");          std::memset(t0->data, 0, ggml_nbytes(t0)); gguf_add_tensor(g, t0);
                ggml_tensor * t1 = ggml_new_tensor_2d(c, GGML_TYPE_BF16, 512, 64);   ggml_set_name(t1, "output.weight");              std::memset(t1->data, 0, ggml_nbytes(t1)); gguf_add_tensor(g, t1);
                ggml_tensor * t2 = ggml_new_tensor_2d(c, GGML_TYPE_AIT4_U, 512, 512); ggml_set_name(t2, "blk.0.ffn_latent_up.weight"); std::memset(t2->data, 0, ggml_nbytes(t2)); gguf_add_tensor(g, t2);
                gguf_write_to_file(g, pair.first.string().c_str(), /*only_meta=*/false);
                gguf_free(g); ggml_free(c);
            }
            const fs::path l_blk = work / "b1_src117_blk.log", l_ok = work / "b1_src117_ok.log";
            check(run_cmd(Q + " -m " + q(exp_src_m) + " --no-cal --allow-unweighted --allow-flat-sens --bpw 4.5 --latent-fmt off --no-fold --cpu-only -t 2 --dry-run > " + q(l_blk) + " 2>&1") != 0 &&
                  read_file_str(l_blk).find("113-121") != std::string::npos,
                  "existing AIT4_U (117) K=512 source tensor refused from verbatim output on non-Inkling");
            check(run_cmd(Q + " -m " + q(exp_ink_m) + " --no-cal --allow-unweighted --allow-flat-sens --bpw 4.5 --latent-fmt off --allow-exp-formats --no-fold --cpu-only -t 2 --dry-run > " + q(l_ok) + " 2>&1") == 0,
                  "Inkling arch + --allow-exp-formats explicitly unlocks existing AIT4_U (117) K=512 source tensor");
        }

        // [M4-R2 CLI] Unobserved F16 latent tensor (not in .ampcal topology!) MUST fail under --latent-fmt bf16!
        {
            const fs::path f16_m = work / "unobs_f16_lat.gguf", f16_cal = work / "unobs_f16_lat.ampcal";
            {
                struct ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, /*no_alloc=*/false };
                struct ggml_context * c = ggml_init(ip);
                struct gguf_context * g = gguf_init_empty();
                gguf_set_val_str(g, "general.architecture", "nemochonk");
                gguf_set_val_u32(g, "nemochonk.block_count", 1u);
                ggml_tensor * t0 = ggml_new_tensor_2d(c, GGML_TYPE_BF16, 512, 64);  ggml_set_name(t0, "token_embd.weight");           std::memset(t0->data, 0, ggml_nbytes(t0)); gguf_add_tensor(g, t0);
                ggml_tensor * t1 = ggml_new_tensor_2d(c, GGML_TYPE_BF16, 512, 64);  ggml_set_name(t1, "output.weight");               std::memset(t1->data, 0, ggml_nbytes(t1)); gguf_add_tensor(g, t1);
                ggml_tensor * t2 = ggml_new_tensor_2d(c, GGML_TYPE_F16,  512, 256); ggml_set_name(t2, "blk.0.ffn_latent_down.weight"); std::memset(t2->data, 0, ggml_nbytes(t2)); gguf_add_tensor(g, t2);
                gguf_write_to_file(g, f16_m.string().c_str(), /*only_meta=*/false);
                gguf_free(g); ggml_free(c);
            }
            {
                std::array<uint8_t, 32> msha{}; uint64_t msz = 0;
                check(amp::fingerprint_gguf_header(f16_m, msha, msz), "fingerprint unobs_f16_lat");
                amp::AmpCalMetadata meta; meta.arch = "nemochonk"; meta.model_file_size = msz; meta.model_sha256 = msha;
                meta.n_tokens_cal = 64u; meta.n_chunks = 1; meta.n_layers = 1;
                // Deliberately omit blk.0.ffn_latent_down.weight from topology so it is UNOBSERVED!
                amp::AmpTensorRecord tr; tr.name = "output.weight"; tr.ne[0] = 512; tr.ne[1] = 64; tr.layer_idx = -1; tr.hess_group_id = 0; tr.role_flags = amp::AMP_ROLE_OUTPUT;
                meta.topology.tensors.push_back(tr);
                amp::AmpProbeRecord pr; pr.tensor_name = tr.name; pr.layer_idx = -1; pr.delta_kld = 0.002; pr.probe_rel_mse = 0.01; pr.is_measured = 1u;
                meta.probes.push_back(pr);
                amp::AmpHessGroupData g; g.group_id = 0; g.rep_name = tr.name; g.K = 512; g.n_experts = 1; g.kind = amp::AMP_HESS_DIAG_ONLY;
                g.shared_ntok = 64.0; g.diag_f64.assign(512, 1.0); g.expert_counts = { 64u }; g.raw_expert_counts = { 64u };
                amp::AmpCalWriter w; std::string e;
                check(w.open(f16_cal.string(), meta, &e) && w.write_hess_group(g, &e) && w.finalize(meta, &e), "write unobs_f16_lat cal");
            }
            const fs::path l_uf16 = work / "m4_unobs_f16.log";
            check(run_cmd(Q + " -m " + q(f16_m) + " --cal " + q(f16_cal) + " --bpw 4.5 --latent-fmt bf16 --no-fold --cpu-only -t 2 --dry-run > " + q(l_uf16) + " 2>&1") != 0 &&
                  read_file_str(l_uf16).find("bf16") != std::string::npos,
                  "M4-R2 CLI: unobserved F16 latent rejected under --latent-fmt bf16 (never silently kept as F16)");

            // [N3 CLI] Unobserved 2048x2048 BF16 latent under --quant-unobserved --latent-fmt off MUST stay BF16 (KEEP), NOT Q8_0!
            const fs::path n3_m = work / "n3_unobs_bf16.gguf", n3_cal = work / "n3_unobs_bf16.ampcal";
            {
                struct ggml_init_params ip = { 24u * 1024u * 1024u, nullptr, /*no_alloc=*/false };
                struct ggml_context * c = ggml_init(ip);
                struct gguf_context * g = gguf_init_empty();
                gguf_set_val_str(g, "general.architecture", "nemochonk");
                gguf_set_val_u32(g, "nemochonk.block_count", 1u);
                ggml_tensor * t0 = ggml_new_tensor_2d(c, GGML_TYPE_BF16, 512, 64);     ggml_set_name(t0, "token_embd.weight");          std::memset(t0->data, 0, ggml_nbytes(t0)); gguf_add_tensor(g, t0);
                ggml_tensor * t1 = ggml_new_tensor_2d(c, GGML_TYPE_BF16, 512, 64);     ggml_set_name(t1, "output.weight");              std::memset(t1->data, 0, ggml_nbytes(t1)); gguf_add_tensor(g, t1);
                ggml_tensor * t2 = ggml_new_tensor_2d(c, GGML_TYPE_BF16, 2048, 2048);  ggml_set_name(t2, "blk.0.ffn_latent_up.weight"); std::memset(t2->data, 0, ggml_nbytes(t2)); gguf_add_tensor(g, t2);
                gguf_write_to_file(g, n3_m.string().c_str(), /*only_meta=*/false);
                gguf_free(g); ggml_free(c);
            }
            {
                std::array<uint8_t, 32> msha{}; uint64_t msz = 0;
                check(amp::fingerprint_gguf_header(n3_m, msha, msz), "fingerprint n3_unobs_bf16");
                amp::AmpCalMetadata meta; meta.arch = "nemochonk"; meta.model_file_size = msz; meta.model_sha256 = msha;
                meta.n_tokens_cal = 64u; meta.n_chunks = 1; meta.n_layers = 1;
                amp::AmpTensorRecord tr; tr.name = "output.weight"; tr.ne[0] = 512; tr.ne[1] = 64; tr.layer_idx = -1; tr.hess_group_id = 0; tr.role_flags = amp::AMP_ROLE_OUTPUT;
                meta.topology.tensors.push_back(tr);
                amp::AmpProbeRecord pr; pr.tensor_name = tr.name; pr.layer_idx = -1; pr.delta_kld = 0.002; pr.probe_rel_mse = 0.01; pr.is_measured = 1u;
                meta.probes.push_back(pr);
                amp::AmpHessGroupData g; g.group_id = 0; g.rep_name = tr.name; g.K = 512; g.n_experts = 1; g.kind = amp::AMP_HESS_DIAG_ONLY;
                g.shared_ntok = 64.0; g.diag_f64.assign(512, 1.0); g.expert_counts = { 64u }; g.raw_expert_counts = { 64u };
                amp::AmpCalWriter w; std::string e;
                check(w.open(n3_cal.string(), meta, &e) && w.write_hess_group(g, &e) && w.finalize(meta, &e), "write n3_unobs_bf16 cal");
            }
            const fs::path l_n3 = work / "n3_off_keep.log", p_n3 = work / "n3_off_keep.plan";
            const int rc_n3 = run_cmd(Q + " -m " + q(n3_m) + " --cal " + q(n3_cal) +
                                      " --bpw 4.5 --quant-unobserved --latent-fmt off --no-fold --cpu-only -t 2 --dry-run -v"
                                      " --dump-plan " + q(p_n3) + " > " + q(l_n3) + " 2>&1");
            const std::string s_n3 = read_file_str(l_n3), sp_n3 = read_file_str(p_n3);
            check(rc_n3 == 0 && s_n3.find("blk.0.ffn_latent_up.weight") == std::string::npos &&
                  sp_n3.find("blk.0.ffn_latent_up.weight bf16") != std::string::npos,
                  "N3 CLI: unobserved 2048x2048 BF16 latent stays BF16 (KEEP) under --quant-unobserved --latent-fmt off");
        }
    }

    // CLI 5 [B1, M10, M14, M15, MINORs]: llama-m5-plan experimental tiers, optional promotions, policy, numeric range checks
    {
        const fs::path p1 = work / "p_noprobe.m5plan", l1 = work / "p_noprobe_fail.log", l2 = work / "p_noprobe_ok.log";
        const std::string pbase = P + " --topk 1 -m " + q(model) + " --cal " + q(cal_noprobe) +
                                  " --hot mx4 --cold aif25 --expert-bits 3.6 --err-synthetic-fallback --out " + q(p1);
        check(run_cmd(pbase + " > " + q(l1) + " 2>&1") != 0, "CLI llama-m5-plan refuses 0-probe .ampcal without --allow-flat-sens");
        check(run_cmd(pbase + " --allow-flat-sens > " + q(l2) + " 2>&1") == 0 &&
              read_file_str(l2).find("WARNING: --allow-flat-sens") != std::string::npos,
              "CLI llama-m5-plan --allow-flat-sens succeeds loudly");

        // [M14] Conflicting duplicate probes refused in llama-m5-plan
        check(run_cmd(P + " --topk 1 -m " + q(model) + " --cal " + q(cal_dup_conflict) +
                      " --hot mx4 --cold aif25 --expert-bits 3.6 --err-synthetic-fallback --out " + q(work / "p_dup.m5plan") + " > " + q(work / "p_dup.log") + " 2>&1") != 0 &&
              read_file_str(work / "p_dup.log").find("conflicting duplicate") != std::string::npos,
              "M14: llama-m5-plan rejects conflicting duplicate measured probes");

        // Dead tiers ait3m/ait2m refused in llama-m5-plan (--cold & --uniform-tier), non-512 ait4m allowed (AIT4_U on K=768, AIT4_U2_512 on K=512), and aif35 guarded unless --allow-aif35-experts
        const fs::path p_exp = work / "p_ait4m.m5plan", l_exp1 = work / "p_ait4m_ok.log", l_aif35_blk = work / "p_aif35_blk.log", l_aif35_ok = work / "p_aif35_ok.log";
        check(run_cmd(P + " --topk 1 -m " + q(model) + " --cal " + q(cal_ok) +
                      " --hot mx4 --cold ait4m --expert-bits 4.22 --err-synthetic-fallback --out " + q(p_exp) + " > " + q(l_exp1) + " 2>&1") == 0,
              "llama-m5-plan accepts qualified non-512 --cold ait4m (AIT4_U on K=768, AIT4_U2_512 on K=512)");
        check(run_cmd(P + " --topk 1 -m " + q(model) + " --cal " + q(cal_ok) +
                      " --hot mx4 --cold ait3m --expert-bits 3.50 --err-synthetic-fallback --out " + q(work / "p_ait3m.m5plan") + " > " + q(work / "p_ait3m_blk.log") + " 2>&1") != 0 &&
              read_file_str(work / "p_ait3m_blk.log").find("113-121") != std::string::npos,
              "llama-m5-plan refuses dead --cold ait3m (uses dead 116 AIT3_U)");
        check(run_cmd(P + " -m " + q(model) + " --uniform-tier ait3m --uniform-plan-out " + q(work / "u_ait3m.plan") + " > " + q(work / "u_ait3m_blk.log") + " 2>&1") != 0,
              "llama-m5-plan refuses dead --uniform-tier ait3m");
        check(run_cmd(P + " --topk 1 -m " + q(model) + " --cal " + q(cal_ok) +
                      " --hot mx4 --cold aif35 --expert-bits 3.90 --err-synthetic-fallback --out " + q(work / "p_aif35.m5plan") + " > " + q(l_aif35_blk) + " 2>&1") != 0 &&
              read_file_str(l_aif35_blk).find("--allow-aif35-experts") != std::string::npos,
              "llama-m5-plan guards --cold aif35 off expert-cached routed experts by default");
        check(run_cmd(P + " --topk 1 -m " + q(model) + " --cal " + q(cal_ok) +
                      " --hot mx4 --cold aif35 --expert-bits 3.90 --err-synthetic-fallback --allow-aif35-experts --out " + q(work / "p_aif35.m5plan") + " > " + q(l_aif35_ok) + " 2>&1") == 0,
              "llama-m5-plan --allow-aif35-experts explicitly overrides AIF35 expert-cache guard");

        // Verify safe legacy defaults (pcie_w=0, rank=raw) and fail-closed PCIe opt-in gates
        {
            const fs::path p_def = work / "p_def.m5plan", l_def = work / "p_def.log";
            check(run_cmd(P + " --topk 1 -m " + q(model) + " --cal " + q(cal_ok) +
                          " --hot mx4 --cold aif25 --expert-bits 3.6 --err-synthetic-fallback --out " + q(p_def) +
                          " > " + q(l_def) + " 2>&1") == 0,
                  "CLI llama-m5-plan succeeds with safe legacy defaults");
            amp::AmpM5Plan pl_def; std::string perr_def;
            check(amp::amp_m5_read_plan(p_def.string(), pl_def, nullptr, nullptr, &perr_def) &&
                  pl_def.ev_policy.find("rank=raw") != std::string::npos &&
                  pl_def.ev_policy.find("pcie_w=0") != std::string::npos,
                  "CLI llama-m5-plan defaults to legacy pure-byte (pcie_w=0) and raw ranking (rank=raw)");
            check(run_cmd(P + " --topk 1 -m " + q(model) + " --cal " + q(cal_ok) +
                          " --hot mx4 --cold aif25 --expert-bits 3.6 --err-synthetic-fallback --pcie-cost-weight 50 --cache-gib 1.0 --out " +
                          q(work / "p_noexp.m5plan") + " > " + q(work / "p_noexp.log") + " 2>&1") != 0 &&
                  read_file_str(work / "p_noexp.log").find("--experimental-pcie") != std::string::npos,
                  "CLI llama-m5-plan refuses --pcie-cost-weight > 0 without --experimental-pcie");
            check(run_cmd(P + " --topk 1 -m " + q(model) + " --cal " + q(cal_ok) +
                          " --hot mx4 --cold aif25 --expert-bits 3.6 --err-synthetic-fallback --experimental-pcie --pcie-cost-weight 50 --out " +
                          q(work / "p_nocache.m5plan") + " > " + q(work / "p_nocache.log") + " 2>&1") != 0 &&
                  read_file_str(work / "p_nocache.log").find("--cache-gib") != std::string::npos,
                  "CLI llama-m5-plan refuses --experimental-pcie --pcie-cost-weight > 0 without explicit --cache-gib");
            // Non-nemochonk model refused by llama-m5-plan
            const fs::path bad_arch = work / "qwen4_m5.gguf";
            {
                struct ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, false };
                struct ggml_context * c = ggml_init(ip);
                struct gguf_context * g = gguf_init_empty();
                gguf_set_val_str(g, "general.architecture", "qwen4exp");
                gguf_set_val_u32(g, "qwen4exp.block_count", 1u);
                gguf_set_val_u32(g, "qwen4exp.expert_count", 4u);
                ggml_tensor * t1 = ggml_new_tensor_3d(c, GGML_TYPE_F32, 64, 64, 4); ggml_set_name(t1, "blk.0.ffn_up_exps.weight"); gguf_add_tensor(g, t1);
                ggml_tensor * t2 = ggml_new_tensor_3d(c, GGML_TYPE_F32, 64, 64, 4); ggml_set_name(t2, "blk.0.ffn_down_exps.weight"); gguf_add_tensor(g, t2);
                gguf_write_to_file(g, bad_arch.string().c_str(), false);
                gguf_free(g); ggml_free(c);
            }
            check(run_cmd(P + " -m " + q(bad_arch) + " --uniform-tier aif25 --uniform-plan-out " + q(work / "q4_uni.plan") +
                          " > " + q(work / "q4_uni.log") + " 2>&1") != 0 &&
                  read_file_str(work / "q4_uni.log").find("nemochonk") != std::string::npos,
                  "CLI llama-m5-plan refuses non-nemochonk model");
        }

        // Meaningful optional promotions (NE=128, min_hot=32, min_cold=32, expert-bits=3.6 promotes >64 total hot!)
        const fs::path p2 = work / "p_v2.m5plan", l3 = work / "p_v2.log";
        const int rc = run_cmd(P + " --topk 1 -m " + q(model) + " --cal " + q(cal_ok) +
                               " --hot mx4 --cold aif25 --expert-bits 3.6 --err-synthetic-fallback"
                               " --rank-layer-norm --experimental-pcie --cache-gib 0.005 --pcie-cost-weight 50 --gate-sq-weight 0.5 --up-err-weight 0.3 --down-err-weight 0.7"
                               " --out " + q(p2) + " > " + q(l3) + " 2>&1");
        check(rc == 0, "CLI llama-m5-plan with new runtime/gate^2/up-down options succeeds (with optional promotions)");
        amp::AmpM5Plan pl; std::string perr;
        const std::string l3_txt = read_file_str(l3);
        check(amp::amp_m5_read_plan(p2.string(), pl, nullptr, nullptr, &perr) &&
              pl.n_hot_total > 64 && // strictly > mandatory 2*32=64 -> iterative path exercised!
              pl.ev_policy.find("rank=layer_norm") != std::string::npos &&
              pl.ev_policy.find("pcie_w=50") != std::string::npos &&
              pl.ev_policy.find("cache_bytes=") != std::string::npos &&
              pl.ev_policy.find("topk=1") != std::string::npos &&
              pl.ev_policy.find("max_pcie_growth=0") != std::string::npos &&
              pl.ev_policy.find("min_gain_per_cost=0") != std::string::npos &&
              pl.ev_policy.find("gate_sq=0.5") != std::string::npos &&
              pl.ev_policy.find("allow_exp=0") != std::string::npos,
              "CLI llama-m5-plan executes optional promotions (n_hot_total>64) and serializes full policy");
        check(l3_txt.find("global-cache Che-LRU proxy") != std::string::npos && l3_txt.find("stopped=") != std::string::npos,
              "M8/MINOR: CLI output labels global-cache Che-LRU proxy and exact stopping reason");

        // [M15] Numeric range & format rejection (underflow 1e-999, -1e-999, leading space, -0.0, huge cache, overflow err_w)
        const std::string p_num = P + " --topk 1 -m " + q(model) + " --cal " + q(cal_ok) +
                                  " --hot mx4 --cold aif25 --expert-bits 3.6 --err-synthetic-fallback --out " + q(work / "p_bad.m5plan");
        const std::string red_m15 = " > " + q(work / "m15_bad.log") + " 2>&1";
        check(run_cmd(p_num + " --pcie-cost-weight abc" + red_m15) != 0,         "M15: rejects non-numeric --pcie-cost-weight");
        check(run_cmd(p_num + " --max-pcie-growth 1e-999" + red_m15) != 0,      "M15: rejects underflowing 1e-999");
        check(run_cmd(p_num + " --max-pcie-growth -1e-999" + red_m15) != 0,     "M15: rejects negative underflow -1e-999");
        check(run_cmd(p_num + " --pcie-cost-weight \" 50\"" + red_m15) != 0,    "M15: rejects leading whitespace");
        check(run_cmd(p_num + " --pcie-cost-weight -0.0" + red_m15) != 0,       "M15: rejects negative zero -0.0");
        check(run_cmd(p_num + " --cache-gib 1e15" + red_m15) != 0,              "M15: rejects overflowing --cache-gib");
        check(run_cmd(p_num + " --cache-gib 1e-12" + red_m15) != 0,             "M15-R2: rejects positive sub-byte --cache-gib (never becomes auto 0)");
        check(run_cmd(p_num + " --expert-bytes -1" + red_m15) != 0,             "M15-R2: rejects negative --expert-bytes");
        check(run_cmd(p_num + " --expert-bits 1e30" + red_m15) != 0,            "M15-R2: rejects overflowing --expert-bits budget conversion");
        check(run_cmd(p_num + " --up-err-weight 1e308 --down-err-weight 1e308" + red_m15) != 0,
              "M15: rejects overflowing up+down error weight sum");
    }

    // CLI 6 [M10]: counts-header topk persisted into Che-LRU cost model (identical with & without --topk 1) + required when PCIe on
    {
        const fs::path c_hdr = work / "m10_hdr.tsv", c_nohdr = work / "m10_nohdr.tsv";
        {
            std::ofstream o1(c_hdr), o2(c_nohdr);
            o1 << "# m5trace counts v2 phase all tokens " << expected_tok_l0 << " topk 1 experts " << NE << " layers " << NL << "\n";
            for (int64_t l = 0; l < NL; ++l) {
                for (int64_t e = 0; e < NE; ++e) {
                    const int64_t perm_e = (e + l * 13) % NE;
                    const uint64_t rc = (uint64_t) (500 + (NE - perm_e) * 17);
                    o1 << l << "\t" << e << "\t" << rc << "\n";
                    o2 << l << "\t" << e << "\t" << rc << "\n";
                }
            }
        }
        const fs::path pm10_a = work / "m10_a.m5plan", pm10_b = work / "m10_b.m5plan";
        const fs::path lm10_a = work / "m10_a.log",    lm10_b = work / "m10_b.log";
        const int rc_a = run_cmd(P + " -m " + q(model) + " --cal " + q(cal_ok) + " --counts " + q(c_hdr) +
                                 " --hot mx4 --cold aif25 --expert-bits 3.6 --err-synthetic-fallback --experimental-pcie --cache-gib 0.005 --pcie-cost-weight 50 --out " + q(pm10_a) +
                                 " > " + q(lm10_a) + " 2>&1");
        const int rc_b = run_cmd(P + " -m " + q(model) + " --cal " + q(cal_ok) + " --counts " + q(c_hdr) + " --topk 1" +
                                 " --hot mx4 --cold aif25 --expert-bits 3.6 --err-synthetic-fallback --experimental-pcie --cache-gib 0.005 --pcie-cost-weight 50 --out " + q(pm10_b) +
                                 " > " + q(lm10_b) + " 2>&1");
        auto extract_miss = [](const std::string & s) {
            const size_t pos = s.find("est global-cache Che-LRU proxy miss traffic:");
            if (pos == std::string::npos) return std::string();
            const size_t nl = s.find('\n', pos);
            return s.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        };
        check(rc_a == 0 && rc_b == 0 && read_file_str(pm10_a) == read_file_str(pm10_b) &&
              extract_miss(read_file_str(lm10_a)) == extract_miss(read_file_str(lm10_b)),
              "M10: counts-header topk=1 persisted into Che-LRU cost model (identical miss traffic & plan with/without --topk 1)");

        const fs::path lm10_req = work / "m10_req.log";
        check(run_cmd(P + " -m " + q(model) + " --cal " + q(cal_ok) + " --counts " + q(c_nohdr) +
                      " --allow-low-confidence-ranking --hot mx4 --cold aif25 --expert-bits 3.6 --err-synthetic-fallback --experimental-pcie --cache-gib 0.005 --pcie-cost-weight 50"
                      " --out " + q(work / "m10_fail.m5plan") + " > " + q(lm10_req) + " 2>&1") != 0 &&
              read_file_str(lm10_req).find("--topk") != std::string::npos,
              "M10: unknown top-k refused when PCIe cost modeling is enabled");
    }

    // CLI 7 [B3]: Regression: PCIe-adjusted cutoff tie (9 tied experts vs limit 8) caught against ACTUAL is_hot!
    {
        std::array<uint8_t, 32> msha{}; uint64_t msz = 0;
        check(amp::fingerprint_gguf_header(model, msha, msz), "fingerprint model for B3");
        const std::string mhex = amp::Sha256::to_hex(msha);

        const fs::path b3_counts = work / "b3_counts.tsv", b3_err = work / "b3_err.tsv";
        // Counts: [100, 50, 1 x 9, 0 x (NE-11)] -> total = 159 per layer, topk=1, tokens=159
        {
            std::ofstream oc(b3_counts), oe(b3_err);
            oc << "# m5trace counts v2 phase all tokens 159 topk 1 experts " << NE << " layers " << NL << "\n";
            oe << "# model_fingerprint " << mhex << "\n";
            for (int64_t l = 0; l < NL; ++l) {
                for (int64_t e = 0; e < NE; ++e) {
                    const double cnt = (e == 0) ? 100.0 : (e == 1 ? 50.0 : (e < 11 ? 1.0 : 0.0));
                    const double er  = (e == 1) ? 0.2 : 1.0;
                    oc << l << "\t" << e << "\t" << (long long) cnt << "\n";
                    oe << l << "\t" << e << "\taif25\t" << er << "\tup\n";
                    oe << l << "\t" << e << "\taif25\t" << er << "\tdown\n";
                }
            }
        }
        // Budget for exactly 2 hot experts per layer (4 total): cold_all + 4 * delta
        amp::AmpM5Tier th, tc;
        amp::amp_m5_find_tier("mx4", th); amp::amp_m5_find_tier("aif25", tc);
        amp::AmpM5ExpertShape sh; sh.latent = LAT; sh.ff = FF; sh.n_expert = NE;
        const uint64_t bh = amp::amp_m5_tier_expert_bytes(th, sh);
        const uint64_t bc = amp::amp_m5_tier_expert_bytes(tc, sh);
        const uint64_t b3_budget = (uint64_t) (NL * NE) * bc + 4ULL * (bh - bc);

        const fs::path pb3_0 = work / "b3_w0.m5plan", pb3_50 = work / "b3_w50.m5plan";
        const fs::path lb3_0 = work / "b3_w0.log",    lb3_50 = work / "b3_w50.log";
        const std::string b3_common = P + " -m " + q(model) + " --cal " + q(cal_ok) +
                                      " --counts " + q(b3_counts) + " --err-table " + q(b3_err) +
                                      " --hot mx4 --cold aif25 --hot-step 1 --min-hot 1 --min-cold 1 --max-cutoff-tie 8" +
                                      " --expert-bytes " + std::to_string(b3_budget) + " --rank-raw --cache-gib 0.0001";
        check(run_cmd(b3_common + " --pcie-cost-weight 0 --out " + q(pb3_0) + " > " + q(lb3_0) + " 2>&1") == 0 && fs::exists(pb3_0),
              "B3: pcie-cost-weight=0 picks HHCCCC... (0 ties across cutoff -> PASS)");
        check(run_cmd(b3_common + " --experimental-pcie --pcie-cost-weight 50 --out " + q(pb3_50) + " > " + q(lb3_50) + " 2>&1") != 0 &&
              !fs::exists(pb3_50) && read_file_str(lb3_50).find("9 experts tie") != std::string::npos,
              "B3: pcie-cost-weight=50 picks HCHCCC... (1 of 9 tied experts by ID -> REFUSED by cutoff evidence guard)");

        // [Pre-existing parser gap] Budget file with expert_bytes_max -1 MUST be rejected (never wrap to 2^64-1!)
        const fs::path bad_bud = work / "bad_budget_neg1.txt", l_bad_bud = work / "bad_budget_neg1.log";
        {
            std::ofstream ob(bad_bud);
            ob << "M5BUDGET 1\nexpert_bytes_max -1\n";
        }
        check(run_cmd(P + " --topk 1 -m " + q(model) + " --cal " + q(cal_ok) +
                      " --hot mx4 --cold aif25 --budget-file " + q(bad_bud) + " --err-synthetic-fallback" +
                      " --out " + q(work / "bad_bud.m5plan") + " > " + q(l_bad_bud) + " 2>&1") != 0 &&
              read_file_str(l_bad_bud).find("invalid expert_bytes_max") != std::string::npos,
              "M15-R3: budget file with 'expert_bytes_max -1' rejected (never wraps to 18446744073709551615)");

        // [M12-R3 CLI] Two finite 1e308 up/down errors in --err-table average safely without overflowing to default!
        const fs::path e_1e308 = work / "err_1e308.tsv", p_1e308 = work / "p_1e308.m5plan", l_1e308 = work / "l_1e308.log";
        {
            std::ofstream oe(e_1e308);
            oe << "# model_fingerprint " << mhex << "\n";
            for (int64_t l = 0; l < NL; ++l) {
                for (int64_t e = 0; e < NE; ++e) {
                    const double er = (l == 0 && e == 0) ? 1e308 : (1.0 + 0.01 * (double) e);
                    oe << l << "\t" << e << "\taif25\t" << er << "\tup\n";
                    oe << l << "\t" << e << "\taif25\t" << er << "\tdown\n";
                }
            }
        }
        // Expert 0 has usage=100 * 1e308 -> still overflows gain cleanly (proves it was NOT silently turned into default 1.0!)
        // Wait: test with usage=1 on expert 0 -> 1 * 1e308 is finite AND stays 1e308 (not default 1.0)!
        const fs::path c_1e308 = work / "c_1e308.tsv";
        {
            long long tok_sum = 0;
            for (int64_t e = 0; e < NE; ++e) tok_sum += (e == 0) ? 1 : (e == 1 ? 100 : (long long) (NE - e));
            std::ofstream oc(c_1e308);
            oc << "# m5trace counts v2 phase all tokens " << tok_sum << " topk 1 experts " << NE << " layers " << NL << "\n";
            for (int64_t l = 0; l < NL; ++l) {
                for (int64_t e = 0; e < NE; ++e) {
                    const long long cnt = (e == 0) ? 1 : (e == 1 ? 100 : (long long) (NE - e));
                    oc << l << "\t" << e << "\t" << cnt << "\n";
                }
            }
        }
        const int rc_1e308 = run_cmd(P + " -m " + q(model) + " --cal " + q(cal_ok) + " --counts " + q(c_1e308) +
                      " --err-table " + q(e_1e308) + " --hot mx4 --cold aif25 --hot-step 1 --min-hot 1 --min-cold 1" +
                      " --expert-bytes " + std::to_string(b3_budget) + " --rank-raw --pcie-cost-weight 0" +
                      " --out " + q(p_1e308) + " > " + q(l_1e308) + " 2>&1");
        amp::AmpM5Plan p_1e308_loaded;
        std::string p_1e308_err;
        check(rc_1e308 == 0 && amp::amp_m5_read_plan(p_1e308.string(), p_1e308_loaded, nullptr, nullptr, &p_1e308_err) &&
              !p_1e308_loaded.layers.empty() && p_1e308_loaded.layers[0].is_hot[0] == 1u,
              "M12-R3 CLI: two finite 1e308 up/down errors average safely to 1e308 so expert 0 (usage=1) beats expert 1 (usage=100)");

        // [B4 + E14] Fast counts-only Hessian reader parity + unknown Hessian kind rejected at open
        {
            amp::AmpCalReader rd;
            std::string rerr;
            check(rd.open(cal_ok.string(), &rerr), "B4: open cal_ok for counts-only parity");
            bool all_match = !rd.meta().hess_toc.empty();
            for (const auto & te : rd.meta().hess_toc) {
                amp::AmpHessGroupData g_full, g_cnt;
                std::string e1, e2;
                if (!rd.load_hess_group(te.group_id, g_full, &e1) ||
                    !rd.load_hess_group_counts(te.group_id, g_cnt, &e2) ||
                    g_full.kind != g_cnt.kind || g_full.K != g_cnt.K || g_full.n_experts != g_cnt.n_experts ||
                    g_full.rep_name != g_cnt.rep_name || g_full.expert_counts != g_cnt.expert_counts ||
                    g_full.raw_expert_counts != g_cnt.raw_expert_counts ||
                    g_full.gate_sum != g_cnt.gate_sum || g_full.gate_sq != g_cnt.gate_sq) {
                    all_match = false;
                }
            }
            check(all_match, "B4: load_hess_group_counts matches load_hess_group across all groups");

            const fs::path bad_kind_cal = work / "bad_kind.ampcal";
            {
                amp::AmpCalMetadata bm = rd.meta();
                bm.hess_toc.clear();
                amp::AmpCalWriter w;
                std::string werr;
                check(w.open(bad_kind_cal.string(), bm, &werr), "E14: open writer for bad-kind check");
                amp::AmpHessGroupData g_bad;
                g_bad.group_id = 1;
                g_bad.rep_name = "blk.0.ffn_up_exps.weight";
                g_bad.K = 32;
                g_bad.n_experts = 1;
                g_bad.kind = static_cast<amp::AmpHessKind>(99);
                g_bad.expert_counts = { 10ULL };
                g_bad.raw_expert_counts = { 10ULL };
                check(!w.write_hess_group(g_bad, &werr) && werr.find("unsupported AmpHessKind") != std::string::npos,
                      "E14: AmpCalWriter::write_hess_group rejects unknown AmpHessKind 99");
                std::string merr;
                check(!rd.load_hess_group_counts(999999u, g_bad, &merr) && merr.find("not found") != std::string::npos,
                      "B4: load_hess_group_counts fails loudly on missing group_id");
            }
        }
    }

    std::error_code ec;
    fs::remove_all(work, ec);
    printf("  [done] test_fail_closed_guards_and_cli\n");
}

int main(int argc, char ** argv) {
    (void) argc;
    printf("[test-enc-v2] Running P0 + core P1 adversarial verification suite...\n");
    test_graph_bottleneck_detection();
    test_nano_56_latents_reserved_before_experts();
    test_layer_normalized_ranking_g1_g4();
    test_cache_miss_aware_allocator_and_adversarial_math();
    test_format_allowlist_114_117_130_vs_151();
    test_fail_closed_guards_and_cli(argv[0]);
    if (g_fails == 0) {
        printf("[test-enc-v2] ALL PASS\n");
        return 0;
    }
    fprintf(stderr, "[test-enc-v2] FAILED (%d assertion(s))\n", g_fails);
    return 1;
}
