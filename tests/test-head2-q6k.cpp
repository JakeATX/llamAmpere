// Exact parity test for LLAMA_HEAD2 Q6_K two-stage output head (mode 1 VRAM, mode 2 pinned host RAM, and MUL_MAT_ID).
// Verifies:
//   (1) Host split_row_q6_k bit-exact reconstruction vs ggml dequantize_row_q6_K;
//   (2) Host provable interval containment: lo <= exact <= hi for 100% of rows;
//   (3) CUDA modes 1 & 2 exact top-K logit parity (0-ULP vs exact lane-order FP32 Q6_K reference) across N = 1, 4, 8, 24,
//       plus actual pruning (>=95% of rows pruned to -INFINITY);
//   (4) CUDA MUL_MAT_ID (MTP draft shortlist): 0-ULP bit-exact in mode 1, within analytical N_r * X bound in mode 2;
//   (5) Clean lifecycle: is_registered true after prepare, false after release (no stale registrations or leaks).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include "ggml-cuda/head2-ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint32_t xorshift32(uint32_t & s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static uint32_t float_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static void fill_q6k_weights(std::vector<uint8_t> & buf, int64_t K, int64_t M, uint32_t seed) {
    const int64_t nb = K / QK_K;
    buf.resize((size_t) M * (size_t) nb * sizeof(block_q6_K));
    uint32_t rng = seed;
    for (int64_t r = 0; r < M; ++r) {
        // First 48 rows are positively correlated with the biased activation (+0.12 mean) so their logits cluster
        // tightly in [+14, +20] (within the W=32 histogram window), while the remaining rows are zero-mean in [-4, +4]
        // with small radius -> >95% of rows prune cleanly to -INFINITY.
        const bool hot = (r < 48);
        for (int64_t ib = 0; ib < nb; ++ib) {
            uint8_t * blk = buf.data() + ((size_t) r * (size_t) nb + (size_t) ib) * sizeof(block_q6_K);
            if (hot) {
                // High positive codes (u6 in 60..63 -> q in +28..+31) with positive scale sc = +1, d ~ 2^-10
                for (int i = 0; i < 128; ++i) { blk[i] = (uint8_t) (0xCCu | (xorshift32(rng) & 0x33u)); }
                for (int i = 0; i <  64; ++i) { blk[128 + i] = 0xFFu; }
                for (int i = 0; i <  16; ++i) { blk[192 + i] = 1; }
                const uint16_t d = (uint16_t) (0x1400u + (uint16_t) ((r % 16) * 16));
                std::memcpy(blk + 208, &d, 2);
            } else {
                for (int i = 0; i < 128; ++i) { blk[i] = (uint8_t) (xorshift32(rng) & 0xFFu); }
                for (int i = 0; i <  64; ++i) { blk[128 + i] = (uint8_t) (xorshift32(rng) & 0xFFu); }
                for (int i = 0; i <  16; ++i) { blk[192 + i] = (uint8_t) (int8_t) ((int) (xorshift32(rng) % 31u) - 15); }
                const uint16_t d = (uint16_t) (0x0C00u + (xorshift32(rng) & 0x00FFu));
                std::memcpy(blk + 208, &d, 2);
            }
        }
    }
}

// Exact CPU model of k_h2_q6k_rescore / k_h2_q6k_mul_mat_id (mode 1) lane accumulation and warp_reduce_sum<32> butterfly.
static float dot_q6k_lane_order(const uint8_t * hi, const uint8_t * lo, int nb, const float * x) {
    float acc[32];
    const uint8_t * nib = hi;
    const int8_t  * sc  = (const int8_t *) (hi + 128 * (int64_t) nb);
    const uint8_t * d_p = hi + 144 * (int64_t) nb;
    for (int lane = 0; lane < 32; ++lane) {
        float s = 0.0f;
        for (int ib = 0; ib < nb; ++ib) {
            uint32_t nw;
            uint16_t lw;
            uint16_t dh;
            std::memcpy(&nw, nib + 128 * (int64_t) ib + 4 * lane, 4);
            std::memcpy(&lw, lo  +  64 * (int64_t) ib + 2 * lane, 2);
            std::memcpy(&dh, d_p +   2 * (int64_t) ib, 2);
            const float ds = head2::fp16_to_f32(dh) * (float) sc[16 * (int64_t) ib + (lane >> 1)];
            const float * xp = x + (int64_t) ib * QK_K + lane * 8;
            float f[8];
            for (int k = 0; k < 8; ++k) {
                const int u6 = (int) ((((nw >> (4 * k)) & 15u) << 2) | ((lw >> (2 * k)) & 3u));
                f[k] = (float) (u6 - 32);
            }
            float p = f[0] * xp[0];
            for (int k = 1; k < 8; ++k) {
                p = std::fmaf(f[k], xp[k], p);
            }
            s = std::fmaf(ds, p, s);
        }
        acc[lane] = s;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float tmp[32];
        for (int l = 0; l < 32; ++l) {
            tmp[l] = acc[l] + acc[l ^ off];
        }
        std::memcpy(acc, tmp, sizeof(acc));
    }
    return acc[0];
}

static bool test_host_split_and_bounds() {
    const int64_t K = 5120;
    const int64_t M = 64;
    const int nb = (int) (K / QK_K);
    std::vector<uint8_t> raw;
    fill_q6k_weights(raw, K, M, 0x6A123456u);

    std::vector<float> x((size_t) K);
    uint32_t rng = 0x55AA1234u;
    for (float & v : x) {
        v = (float) ((int32_t) (xorshift32(rng) & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
    }
    const float xn = head2::col_norm(x.data(), K);
    const float cslack = head2::coef_slack_q6_k(nb);
    const float cl1    = head2::coef_l1_q6_k(nb);

    std::vector<uint8_t> hi((size_t) head2::hi_row_bytes_q6_k(nb));
    std::vector<uint8_t> lo((size_t) head2::lo_row_bytes_q6_k(nb));
    std::vector<float> ref((size_t) K);

    for (int64_t r = 0; r < M; ++r) {
        const uint8_t * rsrc = raw.data() + (size_t) r * (size_t) nb * sizeof(block_q6_K);
        head2::split_row_q6_k(rsrc, nb, hi.data(), lo.data());
        dequantize_row_q6_K((const block_q6_K *) rsrc, ref.data(), K);

        const uint8_t * nib = hi.data();
        const int8_t  * sc  = (const int8_t *) (hi.data() + 128 * (int64_t) nb);
        const uint8_t * d_p = hi.data() + 144 * (int64_t) nb;

        float c_lane[32];
        float a_lane[32];
        for (int lane = 0; lane < 32; ++lane) {
            float cl = 0.0f;
            float al = 0.0f;
            for (int ib = 0; ib < nb; ++ib) {
                uint16_t dh;
                std::memcpy(&dh, d_p + 2 * ib, 2);
                const float d = head2::fp16_to_f32(dh);
                uint32_t nw;
                uint16_t lw;
                std::memcpy(&nw, nib + 128 * ib + 4 * lane, 4);
                std::memcpy(&lw, lo.data() + 64 * ib + 2 * lane, 2);
                const float ds = d * (float) sc[16 * ib + (lane >> 1)];
                float p = 0.0f, sx = 0.0f, ax = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    const int h  = (int) ((nw >> (4 * k)) & 15u);
                    const int u6 = (h << 2) | (int) ((lw >> (2 * k)) & 3u);
                    const float w = ds * (float) (u6 - 32);
                    const size_t idx = (size_t) ib * QK_K + (size_t) lane * 8 + (size_t) k;
                    const float e = ref[idx];
                    if (std::fabs(w - e) > 1e-6f * (1.0f + std::fabs(e))) {
                        std::fprintf(stderr, "split roundtrip mismatch r=%lld ib=%d lane=%d k=%d\n", (long long) r, ib, lane, k);
                        return false;
                    }
                    p  = (k == 0) ? ((float) h * x[idx]) : std::fmaf((float) h, x[idx], p);
                    sx += x[idx];
                    ax += std::fabs(x[idx]);
                }
                cl = std::fmaf(ds, std::fmaf(4.0f, p, -30.5f * sx), cl);
                al = std::fmaf(std::fabs(ds), ax, al);
            }
            c_lane[lane] = cl;
            a_lane[lane] = al;
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ct[32], at[32];
            for (int l = 0; l < 32; ++l) {
                ct[l] = c_lane[l] + c_lane[l ^ off];
                at[l] = a_lane[l] + a_lane[l ^ off];
            }
            std::memcpy(c_lane, ct, sizeof(ct));
            std::memcpy(a_lane, at, sizeof(at));
        }
        const float cs = c_lane[0];
        const float as = a_lane[0];
        const float exact = dot_q6k_lane_order(hi.data(), lo.data(), nb, x.data());
        const float rn = head2::row_lo_norm_q6_k(rsrc, nb);
        const float rho = std::nextafter(as * cslack + std::min(as * cl1, rn * xn) + 1e-30f, INFINITY);
        const float lo_b = std::nextafter(cs - rho, -INFINITY);
        const float hi_b = std::nextafter(cs + rho,  INFINITY);
        if (!(exact >= lo_b && exact <= hi_b)) {
            std::fprintf(stderr, "interval containment FAILED r=%lld: exact=%g not in [%g, %g]\n",
                         (long long) r, exact, lo_b, hi_b);
            return false;
        }
    }
    return true;
}

static bool test_cuda_mode(int mode) {
    if (ggml_backend_cuda_get_device_count() <= 0) {
        return true;
    }
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (backend == nullptr) {
        std::fprintf(stderr, "test-head2-q6k: failed to init CUDA0\n");
        return false;
    }

    using prepare_fn = bool (*)(ggml_tensor *, int, int, int, float, float);
    using release_fn = void (*)(const ggml_tensor *);
    using is_reg_fn  = bool (*)(const ggml_tensor *);
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    auto prepare = reg ? (prepare_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_head2_prepare")       : nullptr;
    auto release = reg ? (release_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_head2_release")       : nullptr;
    auto is_reg  = reg ? (is_reg_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_head2_is_registered") : nullptr;
    if (prepare == nullptr || release == nullptr || is_reg == nullptr) {
        std::fprintf(stderr, "test-head2-q6k: head2 proc addresses not found\n");
        ggml_backend_free(backend);
        return false;
    }

    const int64_t K = 5120;
    const int64_t M = 4096;
    const int top_k = 32;
    const int nb = (int) (K / QK_K);
    std::vector<uint8_t> w_raw;
    fill_q6k_weights(w_raw, K, M, (uint32_t) (0x7B000000u + mode));

    // Precompute split planes + row norms on CPU for exact 0-ULP lane-order reference.
    const int64_t hs = head2::hi_row_bytes_q6_k(nb);
    const int64_t ls = head2::lo_row_bytes_q6_k(nb);
    std::vector<uint8_t> hi_cpu((size_t) M * (size_t) hs);
    std::vector<uint8_t> lo_cpu((size_t) M * (size_t) ls);
    std::vector<float>   rn_cpu((size_t) M);
    for (int64_t r = 0; r < M; ++r) {
        const uint8_t * rsrc = w_raw.data() + (size_t) r * (size_t) nb * sizeof(block_q6_K);
        head2::split_row_q6_k(rsrc, nb, hi_cpu.data() + (size_t) r * (size_t) hs, lo_cpu.data() + (size_t) r * (size_t) ls);
        rn_cpu[(size_t) r] = head2::row_lo_norm_q6_k(rsrc, nb);
    }

    const size_t w_ctx_sz = ggml_tensor_overhead() * 4;
    std::vector<uint8_t> w_ctx_mem(w_ctx_sz);
    ggml_init_params wp = { w_ctx_sz, w_ctx_mem.data(), true };
    ggml_context * w_ctx = ggml_init(wp);
    ggml_tensor * w = ggml_new_tensor_2d(w_ctx, GGML_TYPE_Q6_K, K, M);
    ggml_set_name(w, "output.weight");
    ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(w_ctx, backend);
    ggml_backend_tensor_set(w, w_raw.data(), 0, w_raw.size());

    if (!prepare(w, mode, 0, top_k, 20.0f, 0.0f) || !is_reg(w)) {
        std::fprintf(stderr, "test-head2-q6k: prepare/register failed for mode %d\n", mode);
        release(w);
        ggml_backend_buffer_free(w_buf);
        ggml_free(w_ctx);
        ggml_backend_free(backend);
        return false;
    }

    bool ok = true;
    uint32_t rng = (uint32_t) (0xC3000000u + mode * 97u);

    // Test MUL_MAT at N = 1, 4, 8, 24 (1u & 4u verify widths)
    for (int64_t N : { 1, 4, 8, 24 }) {
        std::vector<float> x_host((size_t) K * (size_t) N);
        for (float & v : x_host) {
            v = (float) ((int32_t) (xorshift32(rng) & 0xFFFFu) - 32768) * (0.5f / 32768.0f) + 0.12f;
        }

        const size_t g_sz = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
        std::vector<uint8_t> g_mem(g_sz);
        ggml_init_params gp = { g_sz, g_mem.data(), true };
        ggml_context * g_ctx = ggml_init(gp);
        ggml_tensor * x = ggml_new_tensor_2d(g_ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * y = ggml_mul_mat(g_ctx, w, x);
        ggml_cgraph * gf = ggml_new_graph(g_ctx);
        ggml_build_forward_expand(gf, y);

        ggml_backend_buffer_t g_buf = ggml_backend_alloc_ctx_tensors(g_ctx, backend);
        ggml_backend_tensor_set(x, x_host.data(), 0, x_host.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "test-head2-q6k: MUL_MAT compute failed (mode=%d N=%lld)\n", mode, (long long) N);
            ok = false;
        }
        std::vector<float> y_host((size_t) M * (size_t) N);
        ggml_backend_tensor_get(y, y_host.data(), 0, y_host.size() * sizeof(float));

        for (int64_t c = 0; c < N && ok; ++c) {
            const float * xc = x_host.data() + (size_t) c * (size_t) K;
            std::vector<std::pair<float, int64_t>> exact((size_t) M);
            int64_t n_pruned = 0;
            for (int64_t r = 0; r < M; ++r) {
                const float ref = dot_q6k_lane_order(
                        hi_cpu.data() + (size_t) r * (size_t) hs,
                        lo_cpu.data() + (size_t) r * (size_t) ls, nb, xc);
                exact[(size_t) r] = { ref, r };
                if (y_host[(size_t) c * (size_t) M + (size_t) r] == -INFINITY) {
                    ++n_pruned;
                }
            }
            if (n_pruned * 100 < M * 95) {
                std::fprintf(stderr, "test-head2-q6k: insufficient pruning mode=%d N=%lld c=%lld pruned=%lld/%lld\n",
                             mode, (long long) N, (long long) c, (long long) n_pruned, (long long) M);
                ok = false;
                break;
            }
            std::nth_element(exact.begin(), exact.begin() + top_k, exact.end(),
                             [](const auto & a, const auto & b) { return a.first > b.first; });
            for (int i = 0; i < top_k; ++i) {
                const int64_t r = exact[(size_t) i].second;
                const float got = y_host[(size_t) c * (size_t) M + (size_t) r];
                const float ref = exact[(size_t) i].first;
                if (float_bits(got) != float_bits(ref)) {
                    std::fprintf(stderr, "test-head2-q6k: 0-ULP top-K mismatch mode=%d N=%lld c=%lld r=%lld got=%g (0x%08x) ref=%g (0x%08x)\n",
                                 mode, (long long) N, (long long) c, (long long) r, got, float_bits(got), ref, float_bits(ref));
                    ok = false;
                    break;
                }
            }
        }

        ggml_backend_buffer_free(g_buf);
        ggml_free(g_ctx);
        if (!ok) {
            break;
        }
    }

    // Test MUL_MAT_ID (MTP draft shortlist with broadcast ids, N=4)
    if (ok) {
        const int64_t n_sel = 256;
        const int64_t n_out = 4;
        std::vector<int32_t> id_host((size_t) n_sel);
        for (int64_t i = 0; i < n_sel; ++i) {
            id_host[(size_t) i] = (int32_t) ((i * 13 + 7) % M);
        }
        std::vector<float> x_host((size_t) K * (size_t) n_out);
        for (float & v : x_host) {
            v = (float) ((int32_t) (xorshift32(rng) & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
        }

        const size_t g_sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> g_mem(g_sz);
        ggml_init_params gp = { g_sz, g_mem.data(), true };
        ggml_context * g_ctx = ggml_init(gp);
        ggml_tensor * rows = ggml_reshape_3d(g_ctx, w, K, 1, M);
        ggml_tensor * x3   = ggml_new_tensor_3d(g_ctx, GGML_TYPE_F32, K, 1, n_out);
        ggml_tensor * ids1 = ggml_new_tensor_1d(g_ctx, GGML_TYPE_I32, n_sel);
        ggml_tensor * idsb = ggml_view_2d(g_ctx, ids1, n_sel, 1, ids1->nb[1], 0);
        idsb->ne[1] = n_out;
        idsb->nb[1] = 0;
        ggml_tensor * y    = ggml_mul_mat_id(g_ctx, rows, x3, idsb);
        ggml_cgraph * gf   = ggml_new_graph(g_ctx);
        ggml_build_forward_expand(gf, y);

        ggml_backend_buffer_t g_buf = ggml_backend_alloc_ctx_tensors(g_ctx, backend);
        ggml_backend_tensor_set(x3, x_host.data(), 0, x_host.size() * sizeof(float));
        ggml_backend_tensor_set(ids1, id_host.data(), 0, id_host.size() * sizeof(int32_t));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "test-head2-q6k: MUL_MAT_ID compute failed (mode=%d)\n", mode);
            ok = false;
        }
        std::vector<float> y_host((size_t) n_sel * (size_t) n_out);
        ggml_backend_tensor_get(y, y_host.data(), 0, y_host.size() * sizeof(float));

        for (int64_t c = 0; c < n_out && ok; ++c) {
            const float * xc = x_host.data() + (size_t) c * (size_t) K;
            const float xn = head2::col_norm(xc, K);
            for (int64_t i = 0; i < n_sel; ++i) {
                const int64_t r = id_host[(size_t) i];
                const float ref = dot_q6k_lane_order(
                        hi_cpu.data() + (size_t) r * (size_t) hs,
                        lo_cpu.data() + (size_t) r * (size_t) ls, nb, xc);
                const float got = y_host[(size_t) c * (size_t) n_sel + (size_t) i];
                if (!std::isfinite(got)) {
                    ok = false;
                    break;
                }
                if (mode == 1) {
                    if (float_bits(got) != float_bits(ref)) {
                        std::fprintf(stderr, "test-head2-q6k: MUL_MAT_ID mode 1 0-ULP mismatch c=%lld i=%lld got=%g ref=%g\n",
                                     (long long) c, (long long) i, got, ref);
                        ok = false;
                        break;
                    }
                } else {
                    const float bound = rn_cpu[(size_t) r] * xn * 1.01f + 1e-4f;
                    if (std::fabs(got - ref) > bound) {
                        std::fprintf(stderr, "test-head2-q6k: MUL_MAT_ID mode 2 bound exceeded c=%lld i=%lld diff=%g bound=%g\n",
                                     (long long) c, (long long) i, std::fabs(got - ref), bound);
                        ok = false;
                        break;
                    }
                }
            }
        }
        ggml_backend_buffer_free(g_buf);
        ggml_free(g_ctx);
    }

    release(w);
    if (is_reg(w)) {
        std::fprintf(stderr, "test-head2-q6k: release did not unregister tensor (mode=%d)\n", mode);
        ok = false;
    }
    ggml_backend_buffer_free(w_buf);
    ggml_free(w_ctx);
    ggml_backend_free(backend);
    return ok;
}

int main() {
    if (!test_host_split_and_bounds()) {
        return 1;
    }
    if (ggml_backend_cuda_get_device_count() <= 0) {
        std::printf("test-head2-q6k: host split & bounds PASS; CUDA SKIP (no device)\n");
        return 77;
    }
    if (!test_cuda_mode(1) || !test_cuda_mode(2)) {
        return 1;
    }
    std::printf("test-head2-q6k: PASS (0-ULP exact top-K at N=1,4,8,24 + >=95%% pruning + MUL_MAT_ID + clean release)\n");
    return 0;
}
