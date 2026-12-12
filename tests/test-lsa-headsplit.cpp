// Unit/op parity tests for split-head LSA ops under ggml_backend_meta (LLAMA_LSA_HEADSPLIT=1)
// Compares 2-device head-split execution against 2-device mirrored reference for:
//   1. LSA index query projection (wq^T qs partial -> all-reduce) + LSA_UNIT_LSE + LSA_BLOCK_SELECT (with split sticky body)
//   2. LSA_COMP_MERGE (fused compensation merge, F16 means, H_kv scaled per device, zero cross-card sync)
//   3. Unfused COMP=2 GQA batch-axis mul_mat + split-safe block-mean refresh (direct 3D reshape)
//   4. LSA_R2_MASS (head-summed attention mass, partial -> all-reduce)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-meta.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

struct split_map {
    std::map<std::string, ggml_backend_meta_split_state> entries;
};

ggml_backend_meta_split_state split_cb(const ggml_tensor * t, void * ud) {
    const auto * sm = static_cast<const split_map *>(ud);
    if (sm != nullptr) {
        auto it = sm->entries.find(t->name);
        if (it != sm->entries.end()) {
            return it->second;
        }
    }
    ggml_backend_meta_split_state ss = {};
    ss.axis       = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    ss.nr[0]      = 1;
    ss.n_segments = 1;
    return ss;
}

ggml_backend_meta_split_state make_even_split(ggml_backend_meta_split_axis axis, int64_t total) {
    GGML_ASSERT(total % 2 == 0);
    ggml_backend_meta_split_state ss = {};
    ss.axis       = axis;
    ss.ne[0]      = total / 2;
    ss.ne[1]      = total / 2;
    ss.nr[0]      = 1;
    ss.n_segments = 1;
    return ss;
}

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

std::vector<ggml_fp16_t> to_f16(const std::vector<float> & v) {
    std::vector<ggml_fp16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = ggml_fp32_to_fp16(v[i]);
    }
    return out;
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i])) {
            return INFINITY;
        }
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

// Helper: pick 2 CUDA GPU devices if available, else 2 CPU devices
bool pick_two_devs(ggml_backend_dev_t devs[2], std::string & label) {
    size_t n_gpu = 0;
    for (size_t i = 0; i < ggml_backend_dev_count() && n_gpu < 2; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            devs[n_gpu++] = d;
        }
    }
    if (n_gpu == 2) {
        label = std::string(ggml_backend_dev_name(devs[0])) + "+" + ggml_backend_dev_name(devs[1]);
        return true;
    }
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) {
        return false;
    }
    devs[0] = cpu;
    devs[1] = cpu;
    label = "CPU+CPU";
    return true;
}

// Test 1: Split-head LSA query projection + LSA_UNIT_LSE + LSA_BLOCK_SELECT (with split sticky body)
bool test_select_unit_lse(ggml_backend_dev_t devs[2]) {
    const int64_t D = 64, H = 8, H_kv = 2, g = H / H_kv, d_kv = D * H_kv, d_idx = 32;
    const int64_t T = 2, n_kv = 512, B = 128, F = 16;
    const int64_t nb = n_kv / B, nu = n_kv / F;

    const auto q_data   = rand_f32((size_t) (D * H * T), 101, -0.5f, 0.5f);
    const auto wq_data  = rand_f32((size_t) (d_kv * d_idx), 102, -0.3f, 0.3f);
    const auto idx_f32  = rand_f32((size_t) (d_idx * n_kv), 103, -0.5f, 0.5f);
    const auto idx_f16  = to_f16(idx_f32);
    std::vector<float> mk_data((size_t) (n_kv * T), 0.0f);
    std::vector<float> cpos_data((size_t) n_kv);
    for (int64_t i = 0; i < n_kv; ++i) {
        cpos_data[(size_t) i] = (float) i;
    }
    std::vector<float> qpos_data = { (float) (n_kv - 2), (float) (n_kv - 1) };
    std::vector<float> body_data((size_t) (64 * H_kv * nb), 0.0f);
    std::vector<int32_t> desc_data(64, 0);

    auto run_arm = [&](bool split, std::vector<float> & ul_out, std::vector<float> & sel_out) {
        split_map sm;
        if (split) {
            sm.entries["q"]    = make_even_split(GGML_BACKEND_SPLIT_AXIS_1, H);
            sm.entries["wq"]   = make_even_split(GGML_BACKEND_SPLIT_AXIS_0, d_kv);
            sm.entries["body"] = make_even_split(GGML_BACKEND_SPLIT_AXIS_0, 64 * H_kv);
        }
        ggml_backend_dev_t mdev = ggml_backend_meta_device(devs, 2, split_cb, &sm);
        ggml_backend_t mbe = ggml_backend_dev_init(mdev, nullptr);
        ggml_backend_buffer_type_t mbuft = ggml_backend_dev_buffer_type(mdev);

        ggml_init_params p_in = { 64 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_in = ggml_init(p_in);
        ggml_tensor * t_q    = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, H, T);       ggml_set_name(t_q, "q");
        ggml_tensor * t_wq   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, d_kv, d_idx);   ggml_set_name(t_wq, "wq");
        ggml_tensor * t_idx  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, d_idx, n_kv);   ggml_set_name(t_idx, "idx");
        ggml_tensor * t_mk   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, n_kv, T);       ggml_set_name(t_mk, "mk");
        ggml_tensor * t_cpos = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, n_kv);          ggml_set_name(t_cpos, "cpos");
        ggml_tensor * t_qpos = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, T);             ggml_set_name(t_qpos, "qpos");
        ggml_tensor * t_body = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 64 * H_kv, nb); ggml_set_name(t_body, "body");
        ggml_tensor * t_desc = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, 64);            ggml_set_name(t_desc, "desc");

        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, mbuft);
        ggml_backend_buffer_set_usage(buf_in, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(t_q,    q_data.data(),    0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_wq,   wq_data.data(),   0, wq_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_idx,  idx_f16.data(),   0, idx_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_mk,   mk_data.data(),   0, mk_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_cpos, cpos_data.data(), 0, cpos_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_qpos, qpos_data.data(), 0, qpos_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_body, body_data.data(), 0, body_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_desc, desc_data.data(), 0, desc_data.size() * sizeof(int32_t));

        ggml_init_params p_gf = { ggml_tensor_overhead() * 128 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_gf = ggml_init(p_gf);
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);

        // Sum Q heads per GQA group -> [d_kv, T] split on axis 0
        ggml_tensor * q4 = ggml_reshape_4d(ctx_gf, t_q, D, g, H_kv, T);
        q4 = ggml_cont(ctx_gf, ggml_permute(ctx_gf, q4, 1, 0, 2, 3));
        ggml_tensor * qs = ggml_reshape_2d(ctx_gf, ggml_sum_rows(ctx_gf, q4), d_kv, T);
        // wq^T qs -> PARTIAL -> all-reduced MIRRORED [d_idx, T]
        ggml_tensor * qi = ggml_mul_mat(ctx_gf, t_wq, qs);
        ggml_tensor * ul = ggml_lsa_unit_lse(ctx_gf, t_idx, qi, t_mk, (int) F, 2.0f);
        ggml_tensor * cpu = ggml_reshape_1d(ctx_gf, ggml_cont(ctx_gf, ggml_view_2d(ctx_gf, t_cpos, 1, nu, F * t_cpos->nb[0], 0)), nu);
        ggml_tensor * sel1 = ggml_lsa_block_select_cells(ctx_gf, ul, nullptr, cpu, t_qpos, (int) (B / F), 1.0f, 64, 16, 2, 1);
        // Attach split body on src[7] and desc on src[8] (bonus = 0 so math stays identical while exercising split-body src[7])
        sel1->src[7] = t_body;
        sel1->src[8] = t_desc;
        ggml_tensor * selu = ggml_lsa_block_select_cells_gated_ext(ctx_gf, ul, nullptr, cpu, t_qpos, 1, 1.0f, 64, 16, 8, sel1, (int) (B / F), 1);
        selu->src[7] = t_body;
        selu->src[8] = t_desc;

        ggml_build_forward_expand(gf, ul);
        ggml_build_forward_expand(gf, selu);

        ggml_gallocr_t alloc = ggml_gallocr_new(mbuft);
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(mbe, gf) == GGML_STATUS_SUCCESS);

        ul_out.resize((size_t) ggml_nelements(ul));
        sel_out.resize((size_t) ggml_nelements(selu));
        ggml_backend_tensor_get(ul, ul_out.data(), 0, ul_out.size() * sizeof(float));
        ggml_backend_tensor_get(selu, sel_out.data(), 0, sel_out.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_in);
        ggml_backend_free(mbe);
    };

    std::vector<float> ul_ref, sel_ref, ul_sp, sel_sp;
    run_arm(false, ul_ref, sel_ref);
    run_arm(true,  ul_sp,  sel_sp);

    const float ul_err  = max_abs_diff(ul_ref, ul_sp);
    const float sel_err = max_abs_diff(sel_ref, sel_sp);
    std::printf("[test_select_unit_lse] ul_max_abs=%.3e sel_max_abs=%.3e -> %s\n",
            ul_err, sel_err, (ul_err < 1e-4f && sel_err == 0.0f) ? "PASS" : "FAIL");
    return ul_err < 1e-4f && sel_err == 0.0f;
}

// Test 2: Split-head LSA_COMP_MERGE (o_kept/lse/kmv/vmv axis 0, q axis 1, nd mirrored, op_params[0] scaled)
bool test_comp_merge(ggml_backend_dev_t devs[2]) {
    const int64_t D = 64, Dv = 64, H = 12, H_kv = 4, T = 2, nbs = 16;

    const auto o_data   = rand_f32((size_t) (Dv * H * T), 201, -1.0f, 1.0f);
    const auto lse_data = rand_f32((size_t) (H * T), 202, 0.5f, 3.0f);
    const auto q_data   = rand_f32((size_t) (D * H * T), 203, -0.5f, 0.5f);
    const auto km_f16   = to_f16(rand_f32((size_t) (D * H_kv * nbs), 204, -0.5f, 0.5f));
    const auto vm_f16   = to_f16(rand_f32((size_t) (Dv * H_kv * nbs), 205, -0.5f, 0.5f));
    std::vector<float> nd_data((size_t) (nbs * T));
    for (size_t i = 0; i < nd_data.size(); ++i) {
        nd_data[i] = (i % 3 == 0) ? 0.0f : 64.0f;
    }

    auto run_arm = [&](bool split, std::vector<float> & out_vec) {
        split_map sm;
        if (split) {
            sm.entries["o_kept"]    = make_even_split(GGML_BACKEND_SPLIT_AXIS_0, Dv * H);
            sm.entries["lsa_lse-0"] = make_even_split(GGML_BACKEND_SPLIT_AXIS_0, H);
            sm.entries["q"]         = make_even_split(GGML_BACKEND_SPLIT_AXIS_1, H);
            sm.entries["kmv"]       = make_even_split(GGML_BACKEND_SPLIT_AXIS_0, D * H_kv);
            sm.entries["vmv"]       = make_even_split(GGML_BACKEND_SPLIT_AXIS_0, Dv * H_kv);
        }
        ggml_backend_dev_t mdev = ggml_backend_meta_device(devs, 2, split_cb, &sm);
        ggml_backend_t mbe = ggml_backend_dev_init(mdev, nullptr);
        ggml_backend_buffer_type_t mbuft = ggml_backend_dev_buffer_type(mdev);

        ggml_init_params p_in = { 32 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_in = ggml_init(p_in);
        ggml_tensor * t_o   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, Dv * H, T);     ggml_set_name(t_o, "o_kept");
        ggml_tensor * t_lse = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, H, T);          ggml_set_name(t_lse, "lsa_lse-0");
        ggml_tensor * t_q   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, H, T);       ggml_set_name(t_q, "q");
        ggml_tensor * t_km  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, D * H_kv, nbs); ggml_set_name(t_km, "kmv");
        ggml_tensor * t_vm  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, Dv * H_kv, nbs);ggml_set_name(t_vm, "vmv");
        ggml_tensor * t_nd  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, nbs, T);        ggml_set_name(t_nd, "nd");

        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, mbuft);
        ggml_backend_buffer_set_usage(buf_in, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(t_o,   o_data.data(),   0, o_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_lse, lse_data.data(), 0, lse_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_q,   q_data.data(),   0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_km,  km_f16.data(),   0, km_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_vm,  vm_f16.data(),   0, vm_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_nd,  nd_data.data(),  0, nd_data.size() * sizeof(float));

        ggml_init_params p_gf = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_gf = ggml_init(p_gf);
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);

        ggml_tensor * out = ggml_lsa_comp_merge(ctx_gf, t_o, t_lse, t_q, t_km, t_vm, t_nd, (int) H_kv, 1.0f / std::sqrt((float) D), 0.0f);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t alloc = ggml_gallocr_new(mbuft);
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(mbe, gf) == GGML_STATUS_SUCCESS);

        out_vec.resize((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, out_vec.data(), 0, out_vec.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_in);
        ggml_backend_free(mbe);
    };

    std::vector<float> ref, sp;
    run_arm(false, ref);
    run_arm(true,  sp);

    const float err = max_abs_diff(ref, sp);
    std::printf("[test_comp_merge] max_abs=%.3e -> %s\n", err, err < 1e-5f ? "PASS" : "FAIL");
    return err < 1e-5f;
}

// Test 3: Unfused COMP=2 GQA batch-axis mul_mat + split-safe direct 3D block mean refresh
bool test_gqa_unfused_and_means(ggml_backend_dev_t devs[2]) {
    const int64_t D = 32, H = 8, H_kv = 2, T = 2, B = 8, nbs = 4;
    const int64_t dx = D * H_kv;

    const auto cells_data = rand_f32((size_t) (dx * B * nbs), 301, -0.5f, 0.5f);
    const auto q_data     = rand_f32((size_t) (D * H * T), 302, -0.5f, 0.5f);

    auto run_arm = [&](bool split, std::vector<float> & out_vec) {
        split_map sm;
        if (split) {
            sm.entries["cells"] = make_even_split(GGML_BACKEND_SPLIT_AXIS_0, dx);
            sm.entries["q"]     = make_even_split(GGML_BACKEND_SPLIT_AXIS_1, H);
        }
        ggml_backend_dev_t mdev = ggml_backend_meta_device(devs, 2, split_cb, &sm);
        ggml_backend_t mbe = ggml_backend_dev_init(mdev, nullptr);
        ggml_backend_buffer_type_t mbuft = ggml_backend_dev_buffer_type(mdev);

        ggml_init_params p_in = { 16 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_in = ggml_init(p_in);
        ggml_tensor * t_cells = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, dx, B * nbs); ggml_set_name(t_cells, "cells");
        ggml_tensor * t_q     = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, H, T);     ggml_set_name(t_q, "q");

        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, mbuft);
        ggml_backend_buffer_set_usage(buf_in, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(t_cells, cells_data.data(), 0, cells_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_q,     q_data.data(),     0, q_data.size() * sizeof(float));

        ggml_init_params p_gf = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_gf = ggml_init(p_gf);
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);

        // Split-safe mean_rows: direct reshape [dx, B*nbs] -> [dx, B, nbs]
        ggml_tensor * xt = ggml_cont(ctx_gf, ggml_permute(ctx_gf, ggml_reshape_3d(ctx_gf, t_cells, dx, B, nbs), 1, 0, 2, 3));
        ggml_tensor * km = ggml_reshape_2d(ctx_gf, ggml_scale(ctx_gf, ggml_sum_rows(ctx_gf, xt), 1.0f / (float) B), dx, nbs);
        // Unfused COMP=2 GQA matmul: Kb [D, nbs, H_kv] x qp [D, T, H] -> [nbs, T, H]
        ggml_tensor * kb = ggml_cont(ctx_gf, ggml_permute(ctx_gf, ggml_reshape_3d(ctx_gf, km, D, H_kv, nbs), 0, 2, 1, 3));
        ggml_tensor * qp = ggml_cont(ctx_gf, ggml_permute(ctx_gf, t_q, 0, 2, 1, 3));
        ggml_tensor * ks = ggml_mul_mat(ctx_gf, kb, qp);
        ggml_build_forward_expand(gf, ks);

        ggml_gallocr_t alloc = ggml_gallocr_new(mbuft);
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(mbe, gf) == GGML_STATUS_SUCCESS);

        out_vec.resize((size_t) ggml_nelements(ks));
        ggml_backend_tensor_get(ks, out_vec.data(), 0, out_vec.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_in);
        ggml_backend_free(mbe);
    };

    std::vector<float> ref, sp;
    run_arm(false, ref);
    run_arm(true,  sp);

    const float err = max_abs_diff(ref, sp);
    std::printf("[test_gqa_unfused_and_means] max_abs=%.3e -> %s\n", err, err < 1e-5f ? "PASS" : "FAIL");
    return err < 1e-5f;
}

// Test 4: Split-head LSA_R2_MASS (head-summed attention mass, partial -> all-reduce)
bool test_r2_mass(ggml_backend_dev_t devs[2]) {
    const int64_t D = 64, H = 8, H_kv = 2, T = 2, n_kv = 128;

    const auto k_data = rand_f32((size_t) (D * H_kv * n_kv), 401, -0.5f, 0.5f);
    const auto q_data = rand_f32((size_t) (D * H * T), 402, -0.5f, 0.5f);
    std::vector<float> msk_data((size_t) (n_kv * T), -INFINITY);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t i = 0; i < n_kv; ++i) {
            if (i % 4 == 0) {
                msk_data[(size_t) (t * n_kv + i)] = 0.0f;
            }
        }
    }

    auto run_arm = [&](bool split, std::vector<float> & out_vec) {
        split_map sm;
        if (split) {
            sm.entries["k"] = make_even_split(GGML_BACKEND_SPLIT_AXIS_0, D * H_kv);
            sm.entries["q"] = make_even_split(GGML_BACKEND_SPLIT_AXIS_1, H);
        }
        ggml_backend_dev_t mdev = ggml_backend_meta_device(devs, 2, split_cb, &sm);
        ggml_backend_t mbe = ggml_backend_dev_init(mdev, nullptr);
        ggml_backend_buffer_type_t mbuft = ggml_backend_dev_buffer_type(mdev);

        ggml_init_params p_in = { 16 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_in = ggml_init(p_in);
        ggml_tensor * t_k   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D * H_kv, n_kv); ggml_set_name(t_k, "k");
        ggml_tensor * t_q   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, H, T);        ggml_set_name(t_q, "q");
        ggml_tensor * t_msk = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, n_kv, T);        ggml_set_name(t_msk, "msk");

        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, mbuft);
        ggml_backend_buffer_set_usage(buf_in, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(t_k,   k_data.data(),   0, k_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_q,   q_data.data(),   0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_msk, msk_data.data(), 0, msk_data.size() * sizeof(float));

        ggml_init_params p_gf = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_gf = ggml_init(p_gf);
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);

        ggml_tensor * s = ggml_lsa_r2_mass(ctx_gf, t_k, t_q, t_msk, (int) H_kv, 1.0f / std::sqrt((float) D));
        ggml_build_forward_expand(gf, s);

        ggml_gallocr_t alloc = ggml_gallocr_new(mbuft);
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(mbe, gf) == GGML_STATUS_SUCCESS);

        out_vec.resize((size_t) ggml_nelements(s));
        ggml_backend_tensor_get(s, out_vec.data(), 0, out_vec.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_in);
        ggml_backend_free(mbe);
    };

    std::vector<float> ref, sp;
    run_arm(false, ref);
    run_arm(true,  sp);

    const float err = max_abs_diff(ref, sp);
    std::printf("[test_r2_mass] max_abs=%.3e -> %s\n", err, err < 1e-5f ? "PASS" : "FAIL");
    return err < 1e-5f;
}

// Test 5: Split-head FLASH_ATTN_EXT with compute-buffer leaf lsa_lse-0 -> LSA_COMP_MERGE
bool test_fa_lse_comp_merge(ggml_backend_dev_t devs[2]) {
    const int64_t D = 64, Dv = 64, H = 8, H_kv = 2, T = 2, n_kv = 256, nbs = 4;

    const auto q_data  = rand_f32((size_t) (D * T * H), 501, -0.5f, 0.5f);
    const auto k_f16   = to_f16(rand_f32((size_t) (D * n_kv * H_kv), 502, -0.5f, 0.5f));
    const auto v_f16   = to_f16(rand_f32((size_t) (Dv * n_kv * H_kv), 503, -0.5f, 0.5f));
    const auto mk_f16  = to_f16(std::vector<float>((size_t) (n_kv * T), 0.0f));
    const auto km_f16  = to_f16(rand_f32((size_t) (D * H_kv * nbs), 504, -0.5f, 0.5f));
    const auto vm_f16  = to_f16(rand_f32((size_t) (Dv * H_kv * nbs), 505, -0.5f, 0.5f));
    std::vector<float> nd_data((size_t) (nbs * T), 16.0f);

    auto run_arm = [&](bool split, std::vector<float> & out_vec) {
        split_map sm;
        if (split) {
            sm.entries["q_fa"]      = make_even_split(GGML_BACKEND_SPLIT_AXIS_2, H);
            sm.entries["k_fa"]      = make_even_split(GGML_BACKEND_SPLIT_AXIS_2, H_kv);
            sm.entries["v_fa"]      = make_even_split(GGML_BACKEND_SPLIT_AXIS_2, H_kv);
            sm.entries["kmv"]       = make_even_split(GGML_BACKEND_SPLIT_AXIS_0, D * H_kv);
            sm.entries["vmv"]       = make_even_split(GGML_BACKEND_SPLIT_AXIS_0, Dv * H_kv);
            sm.entries["lsa_lse-0"] = make_even_split(GGML_BACKEND_SPLIT_AXIS_0, H);
        }
        ggml_backend_dev_t mdev = ggml_backend_meta_device(devs, 2, split_cb, &sm);
        ggml_backend_t mbe = ggml_backend_dev_init(mdev, nullptr);
        ggml_backend_buffer_type_t mbuft = ggml_backend_dev_buffer_type(mdev);

        ggml_init_params p_in = { 32 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_in = ggml_init(p_in);
        ggml_tensor * t_q  = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, T, H);        ggml_set_name(t_q, "q_fa");
        ggml_tensor * t_k  = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D, n_kv, H_kv);  ggml_set_name(t_k, "k_fa");
        ggml_tensor * t_v  = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, Dv, n_kv, H_kv); ggml_set_name(t_v, "v_fa");
        ggml_tensor * t_mk = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, n_kv, T);        ggml_set_name(t_mk, "mk");
        ggml_tensor * t_km = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, D * H_kv, nbs);  ggml_set_name(t_km, "kmv");
        ggml_tensor * t_vm = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, Dv * H_kv, nbs); ggml_set_name(t_vm, "vmv");
        ggml_tensor * t_nd = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, nbs, T);         ggml_set_name(t_nd, "nd");

        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, mbuft);
        ggml_backend_buffer_set_usage(buf_in, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(t_q,  q_data.data(),  0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(t_k,  k_f16.data(),   0, k_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_v,  v_f16.data(),   0, v_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_mk, mk_f16.data(),  0, mk_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_km, km_f16.data(),  0, km_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_vm, vm_f16.data(),  0, vm_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_nd, nd_data.data(), 0, nd_data.size() * sizeof(float));

        ggml_init_params p_gf = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_gf = ggml_init(p_gf);
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);

        const float scale = 1.0f / std::sqrt((float) D);
        ggml_tensor * fa = ggml_flash_attn_ext(ctx_gf, t_q, t_k, t_v, t_mk, scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
        // Compute-buffer leaf lsa_lse-0 (op=NONE) written by FLASH_ATTN_EXT, split on axis 0
        ggml_tensor * lse = ggml_new_tensor_3d(ctx_gf, GGML_TYPE_F32, H, T, 1);
        ggml_set_name(lse, "lsa_lse-0");
        ggml_flash_attn_ext_set_lse(fa, lse);

        ggml_tensor * o_kept = ggml_reshape_2d(ctx_gf, fa, Dv * H, T);
        ggml_tensor * q_ht   = ggml_cont(ctx_gf, ggml_permute(ctx_gf, t_q, 0, 2, 1, 3)); // [D, H, T]
        ggml_tensor * out    = ggml_lsa_comp_merge(ctx_gf, o_kept, lse, q_ht, t_km, t_vm, t_nd, (int) H_kv, scale, 0.0f);
        ggml_build_forward_expand(gf, out);

        ggml_gallocr_t alloc = ggml_gallocr_new(mbuft);
        GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, gf));
        GGML_ASSERT(ggml_backend_graph_compute(mbe, gf) == GGML_STATUS_SUCCESS);

        out_vec.resize((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, out_vec.data(), 0, out_vec.size() * sizeof(float));

        ggml_gallocr_free(alloc);
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_in);
        ggml_backend_free(mbe);
    };

    std::vector<float> ref, sp;
    run_arm(false, ref);
    run_arm(true,  sp);

    const float err = max_abs_diff(ref, sp);
    std::printf("[test_fa_lse_comp_merge] max_abs=%.3e -> %s\n", err, err < 1e-4f ? "PASS" : "FAIL");
    return err < 1e-4f;
}

} // namespace

int main() {
    ggml_backend_load_all();

    ggml_backend_dev_t devs[2] = { nullptr, nullptr };
    std::string label;
    if (!pick_two_devs(devs, label)) {
        std::printf("test-lsa-headsplit: no backend devices available\n");
        return 77;
    }
    std::printf("test-lsa-headsplit: running on meta(%s)\n", label.c_str());

    bool ok = true;
    ok &= test_select_unit_lse(devs);
    ok &= test_comp_merge(devs);
    ok &= test_gqa_unfused_and_means(devs);
    ok &= test_r2_mass(devs);
    ok &= test_fa_lse_comp_merge(devs);

    std::printf("test-lsa-headsplit: %s\n", ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}
