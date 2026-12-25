// SJ-KVaRN fused write rotation (#139, GGML_SJKVARN_FUSED_ROT): on every backend, the fused SET_ROWS
// (ggml_set_rows_sj_kvarn_rot) must store exactly the bytes of the unfused pair
// ggml_set_rows_tq6_rotated(dst, ggml_turbo_wht(src, 0, group, NULL), idx), f16 sink mirror included.
//
//   test-sjkvarn-fused-rot          all backends, built-in shapes; exit 1 on any byte difference

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct shape {
    int hkv;        // heads per row (row = hkv*256 floats)
    int n_tok;      // rows written
    int n_rows;     // ring rows in dst
    int group;      // 256 or 128
    bool sink;      // f16 sink mirror (op_params 2/3)
    bool strided;   // source rows with a padded token stride (non-contiguous view)
    bool i32;       // I32 row indices instead of I64
    bool padded_streams = false;
};

static bool run_shape(ggml_backend_t backend, const shape & s, uint32_t seed) {
    const int64_t ne0 = (int64_t) s.hkv*256;
    const int sink_rows = 64;
    const size_t packed_row = ggml_row_size(GGML_TYPE_TQ6_0, ne0);
    const int64_t rows = s.n_rows + (s.sink ? ((int64_t) sink_rows*ne0*2 + packed_row - 1)/packed_row : 0);
    const int64_t pad = s.strided ? 256 : 0;

    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true };
    ggml_context * ctx = ggml_init(ip);

    const int64_t streams = s.padded_streams ? 2 : 1;
    ggml_tensor * dst_a = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ6_0, ne0, rows*streams);
    ggml_tensor * dst_b = ggml_new_tensor_3d(ctx, GGML_TYPE_TQ6_0, ne0, rows, streams);
    if (s.padded_streams) {
        dst_b->nb[2] += 256;
        dst_b->nb[3] = dst_b->nb[2]*streams;
    }
    ggml_tensor * src_m = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0 + pad, s.n_tok);
    ggml_tensor * idx   = ggml_new_tensor_1d(ctx, s.i32 ? GGML_TYPE_I32 : GGML_TYPE_I64, s.n_tok);
    ggml_tensor * src   = ggml_view_2d(ctx, src_m, ne0, s.n_tok, src_m->nb[1], 0);

    // unfused: the graph's ggml_cont + GGML_OP_TURBO_WHT, then the TQ6 write in the rotated basis
    ggml_tensor * rot = ggml_turbo_wht(ctx, ggml_cont(ctx, src), 0, s.group, nullptr);
    ggml_tensor * wa  = ggml_set_rows_tq6_rotated(ctx, dst_a, rot, idx);
    ggml_tensor * wb  = ggml_set_rows_sj_kvarn_rot(ctx, dst_b, src, idx, s.group);
    for (ggml_tensor * w : { wa, wb }) {
        if (s.sink) {
            w->op_params[2] = sink_rows;
            w->op_params[3] = s.n_rows;
            w->op_params[4] = s.padded_streams ? rows : 0;
        }
        int32_t g128 = 128;
        memcpy(w->op_params, &g128, sizeof(g128));  // what cpy_k/cpy_v store for TQ6
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, wa);
    ggml_build_forward_expand(gf, wb);

    if (!ggml_backend_supports_op(backend, wb) || !ggml_backend_supports_op(backend, rot)) {
        printf("  %s: fused op not supported, skipped\n", ggml_backend_name(backend));
        ggml_free(ctx);
        return true;
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> h_src((size_t) (ne0 + pad)*s.n_tok);
    for (int t = 0; t < s.n_tok; ++t) {
        // per-row scale spread (K rows carry outlier channels), plus an all-zero row for the norm-0 path
        const float scale = t == 1 ? 0.0f : std::pow(10.0f, uni(rng)*2.0f);
        for (int64_t i = 0; i < ne0 + pad; ++i) {
            float v = uni(rng)*scale;
            if (i % 61 == 7) { v *= 30.0f; }
            h_src[(size_t) t*(ne0 + pad) + i] = v;
        }
    }
    ggml_backend_tensor_set(src_m, h_src.data(), 0, h_src.size()*sizeof(float));

    // distinct target rows, some of them in [0, sink_rows) so the sink mirror is exercised
    std::vector<int64_t> perm;
    for (int64_t stream = 0; stream < streams; ++stream) {
        for (int i = 0; i < s.n_rows; ++i) { perm.push_back(stream*rows + i); }
    }
    std::shuffle(perm.begin(), perm.end(), rng);
    if (s.padded_streams) {
        // Force writes to both sink mirrors and staging rings.
        perm[0] = 0;
        perm[1] = rows;
        for (int i = 2; i < s.n_tok; ++i) {
            perm[i] = (i % streams)*rows + sink_rows + i;
        }
    }
    if (s.i32) {
        std::vector<int32_t> h(s.n_tok);
        for (int i = 0; i < s.n_tok; ++i) { h[i] = (int32_t) perm[i]; }
        ggml_backend_tensor_set(idx, h.data(), 0, h.size()*sizeof(int32_t));
    } else {
        ggml_backend_tensor_set(idx, perm.data(), 0, (size_t) s.n_tok*sizeof(int64_t));
    }

    std::vector<uint8_t> fill(ggml_nbytes(dst_a));
    for (auto & b : fill) { b = (uint8_t) rng(); }
    ggml_backend_tensor_set(dst_a, fill.data(), 0, fill.size());
    const size_t bytes_per_stream = dst_a->nb[1]*rows;
    for (int64_t stream = 0; stream < streams; ++stream) {
        ggml_backend_tensor_set(dst_b, fill.data() + stream*bytes_per_stream, stream*dst_b->nb[2], bytes_per_stream);
    }

    ggml_backend_graph_compute(backend, gf);

    std::vector<uint8_t> a(fill.size()), b(fill.size());
    ggml_backend_tensor_get(dst_a, a.data(), 0, a.size());
    for (int64_t stream = 0; stream < streams; ++stream) {
        ggml_backend_tensor_get(dst_b, b.data() + stream*bytes_per_stream, stream*dst_b->nb[2], bytes_per_stream);
    }

    size_t n_diff = 0, first = 0, n_changed = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) { if (n_diff++ == 0) { first = i; } }
        if (a[i] != fill[i]) { n_changed++; }
    }
    printf("  %-6s hkv=%d n_tok=%4d group=%d sink=%d strided=%d padded-streams=%d idx=%s: %s (%zu bytes written, %zu differ%s)\n",
            ggml_backend_name(backend), s.hkv, s.n_tok, s.group, s.sink, s.strided, s.padded_streams, s.i32 ? "i32" : "i64",
            n_diff == 0 && n_changed > 0 ? "OK" : "FAIL", n_changed, n_diff,
            n_diff ? (", first at byte " + std::to_string(first)).c_str() : "");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return n_diff == 0 && n_changed > 0;
}

// Verify Milestone 1 fused WHT + Q8_0 (with F16 sink mirror, negative index skip, padded multi-stream)
// and fused WHT + F16 parity against unfused ggml_turbo_wht + ggml_set_rows on both CPU and CUDA.
static bool run_v1_q8_f16(ggml_backend_t backend, int hkv, int group, bool f16_sink, bool padded_streams, uint32_t seed) {
    const int64_t ne0 = (int64_t) hkv * 256;
    const int S = 64;
    const int cap = 512;
    const int n_tok = 40;
    const size_t q8_rb = ggml_row_size(GGML_TYPE_Q8_0, ne0);
    const size_t f16_rb = (size_t) ne0 * sizeof(ggml_fp16_t);
    const int64_t sink_extra = f16_sink ? (int64_t) ((S * f16_rb + q8_rb - 1) / q8_rb) : 0;
    const int64_t rows = S + cap + sink_extra;
    const int64_t streams = padded_streams ? 2 : 1;

    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * dst_q8_ref = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ne0, rows * streams);
    ggml_tensor * dst_q8_fus = padded_streams
            ? ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, ne0, rows, streams)
            : ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, ne0, rows);
    if (padded_streams) {
        dst_q8_fus->nb[2] += 256;
        dst_q8_fus->nb[3] = dst_q8_fus->nb[2] * streams;
    }
    ggml_tensor * dst_f16_ref = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ne0, rows);
    ggml_tensor * dst_f16_fus = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ne0, rows);

    ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, n_tok);
    ggml_tensor * idx_q8 = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tok);
    ggml_tensor * idx_f16 = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tok);

    ggml_tensor * rot = ggml_turbo_wht(ctx, src, 0, group, nullptr);
    ggml_tensor * wq_ref = ggml_set_rows(ctx, dst_q8_ref, rot, idx_q8);
    ggml_tensor * wq_fus = ggml_set_rows_sj_kvarn_rot(ctx, dst_q8_fus, src, idx_q8, group);
    ggml_tensor * wf_ref = ggml_set_rows(ctx, dst_f16_ref, rot, idx_f16);
    ggml_tensor * wf_fus = ggml_set_rows_sj_kvarn_rot(ctx, dst_f16_fus, src, idx_f16, group);

    if (f16_sink) {
        wq_ref->op_params[2] = wq_fus->op_params[2] = S;
        wq_ref->op_params[3] = wq_fus->op_params[3] = S + cap;
        wq_ref->op_params[4] = padded_streams ? (int32_t) rows : 0;
    }
    if (padded_streams) {
        wq_fus->op_params[5] = (int32_t) rows;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, wq_ref);
    ggml_build_forward_expand(gf, wq_fus);
    ggml_build_forward_expand(gf, wf_ref);
    ggml_build_forward_expand(gf, wf_fus);

    if (!ggml_backend_supports_op(backend, wq_fus) || !ggml_backend_supports_op(backend, wf_fus) || !ggml_backend_supports_op(backend, rot)) {
        printf("  %s: v1 Q8/F16 fused op not supported, skipped\n", ggml_backend_name(backend));
        ggml_free(ctx);
        return true;
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> h_src((size_t) ne0 * n_tok);
    for (int t = 0; t < n_tok; ++t) {
        const float scale = t == 1 ? 0.0f : std::pow(10.0f, uni(rng) * 1.5f);
        for (int64_t i = 0; i < ne0; ++i) {
            float v = uni(rng) * scale;
            if (i % 53 == 3) { v *= 25.0f; }
            h_src[(size_t) t * ne0 + i] = v;
        }
    }
    ggml_backend_tensor_set(src, h_src.data(), 0, h_src.size() * sizeof(float));

    std::vector<int64_t> h_idx_q8(n_tok), h_idx_f16(n_tok);
    for (int i = 0; i < n_tok; ++i) {
        const int64_t st = padded_streams ? (i % streams) : 0;
        if (i < 8) {
            h_idx_q8[i]  = st * rows + i;
            h_idx_f16[i] = i;
        } else {
            h_idx_q8[i]  = st * rows + S + i;
            h_idx_f16[i] = S + i;
        }
    }
    ggml_backend_tensor_set(idx_q8, h_idx_q8.data(), 0, h_idx_q8.size() * sizeof(int64_t));
    ggml_backend_tensor_set(idx_f16, h_idx_f16.data(), 0, h_idx_f16.size() * sizeof(int64_t));

    std::vector<uint8_t> fill_q8(ggml_nbytes(dst_q8_ref)), fill_f16(ggml_nbytes(dst_f16_ref));
    for (auto & b : fill_q8)  { b = (uint8_t) rng(); }
    for (auto & b : fill_f16) { b = (uint8_t) rng(); }
    ggml_backend_tensor_set(dst_q8_ref, fill_q8.data(), 0, fill_q8.size());
    const size_t bps = dst_q8_ref->nb[1] * rows;
    for (int64_t st = 0; st < streams; ++st) {
        ggml_backend_tensor_set(dst_q8_fus, fill_q8.data() + st * bps, st * dst_q8_fus->nb[2], bps);
    }
    ggml_backend_tensor_set(dst_f16_ref, fill_f16.data(), 0, fill_f16.size());
    ggml_backend_tensor_set(dst_f16_fus, fill_f16.data(), 0, fill_f16.size());

    ggml_backend_graph_compute(backend, gf);

    std::vector<uint8_t> q_ref(fill_q8.size()), q_fus(fill_q8.size());
    ggml_backend_tensor_get(dst_q8_ref, q_ref.data(), 0, q_ref.size());
    for (int64_t st = 0; st < streams; ++st) {
        ggml_backend_tensor_get(dst_q8_fus, q_fus.data() + st * bps, st * dst_q8_fus->nb[2], bps);
    }
    std::vector<uint8_t> f_ref(fill_f16.size()), f_fus(fill_f16.size());
    ggml_backend_tensor_get(dst_f16_ref, f_ref.data(), 0, f_ref.size());
    ggml_backend_tensor_get(dst_f16_fus, f_fus.data(), 0, f_fus.size());

    size_t f16_bad = 0, q8_bad = 0, q8_changed = 0;
    const ggml_fp16_t * fr = (const ggml_fp16_t *) f_ref.data();
    const ggml_fp16_t * ff = (const ggml_fp16_t *) f_fus.data();
    for (size_t i = 0; i < f_ref.size() / sizeof(ggml_fp16_t); ++i) {
        if (fr[i] != ff[i]) {
            const float a = ggml_fp16_to_fp32(fr[i]);
            const float b = ggml_fp16_to_fp32(ff[i]);
            if (std::fabs(a - b) > 1e-3f * (1.0f + std::fabs(a))) { f16_bad++; }
        }
    }
    for (size_t i = 0; i < q_ref.size(); ++i) {
        if (q_ref[i] != fill_q8[i]) { q8_changed++; }
    }
    for (int64_t st = 0; st < streams; ++st) {
        const uint8_t * br = q_ref.data() + st * bps;
        const uint8_t * bf = q_fus.data() + st * bps;
        const uint8_t * bi = fill_q8.data() + st * bps;
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t * rr = br + (size_t) r * q8_rb;
            const uint8_t * rf = bf + (size_t) r * q8_rb;
            const uint8_t * ri = bi + (size_t) r * q8_rb;
            if (std::memcmp(rr, rf, q8_rb) == 0) { continue; }
            if (std::memcmp(rr, ri, q8_rb) == 0 || std::memcmp(rf, ri, q8_rb) == 0) { q8_bad++; continue; }
            if (r >= S + cap) {
                const ggml_fp16_t * hr = (const ggml_fp16_t *) rr;
                const ggml_fp16_t * hf = (const ggml_fp16_t *) rf;
                for (size_t k = 0; k < q8_rb / sizeof(ggml_fp16_t); ++k) {
                    const float a = ggml_fp16_to_fp32(hr[k]);
                    const float b = ggml_fp16_to_fp32(hf[k]);
                    if (std::fabs(a - b) > 1e-3f * (1.0f + std::fabs(a))) { q8_bad++; break; }
                }
            } else {
                for (size_t b = 0; b < (size_t) ne0 / 32; ++b) {
                    const uint8_t * brb = rr + b * 34;
                    const uint8_t * bfb = rf + b * 34;
                    const float dr = ggml_fp16_to_fp32(*(const ggml_fp16_t *) brb);
                    const float df = ggml_fp16_to_fp32(*(const ggml_fp16_t *) bfb);
                    if (std::fabs(dr - df) > 1e-3f * (1.0f + std::fabs(dr))) { q8_bad++; break; }
                    for (int k = 0; k < 32; ++k) {
                        if (std::abs((int) (int8_t) brb[2 + k] - (int) (int8_t) bfb[2 + k]) > 1) { q8_bad++; break; }
                    }
                }
            }
        }
    }

    const bool pass = q8_changed > 0 && q8_bad == 0 && f16_bad == 0;
    printf("  %-6s v1-m1 hkv=%d group=%d sink=%d padded=%d: %s (q8_bad=%zu f16_bad=%zu)\n",
            ggml_backend_name(backend), hkv, group, f16_sink, padded_streams,
            pass ? "OK" : "FAIL", q8_bad, f16_bad);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return pass;
}

int main() {
    ggml_backend_load_all();

    std::vector<shape> shapes;
    for (int group : { 256, 128 }) {
        for (int n_tok : { 1, 2, 5, 8, 37, 512 }) {
            for (bool sink : { false, true }) {
                shapes.push_back({ 4, n_tok, 1024, group, sink, false, false });
            }
        }
        shapes.push_back({ 1, 3, 512, group, true, true, true });
        shapes.push_back({ 4, 5, 512, group, false, true, false });
        shapes.push_back({ 2, 64, 512, group, true, false, true });
        shapes.push_back({ 4, 8, 512, group, true, true, false, true });
    }

    bool ok = true;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) { continue; }
        ggml_backend_t backend = ggml_backend_dev_init(dev, NULL);
        if (!backend) { continue; }
        printf("backend %s\n", ggml_backend_name(backend));
        uint32_t seed = 1;
        for (const auto & s : shapes) {
            ok = run_shape(backend, s, seed++) && ok;
        }
        for (int group : { 256, 128 }) {
            ok = run_v1_q8_f16(backend, 4, group, true,  false, seed++) && ok;
            ok = run_v1_q8_f16(backend, 4, group, false, false, seed++) && ok;
            ok = run_v1_q8_f16(backend, 4, group, true,  true,  seed++) && ok;
        }
        ggml_backend_free(backend);
    }
    printf("%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
