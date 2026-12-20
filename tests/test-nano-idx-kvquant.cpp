// Unit test for NemoChonk indexer KV quantization (LLAMA_NANO_IDX_KV_TYPE):
//  1. Pure env-parser & alignment fallback rules (f16|q8_0|q4_0, legacy LLAMA_NC_IDX_TYPE fallback, default unchanged).
//  2. Bit-exact host verification of the 72-byte Q4_0 warp-shuffle unpack formula used by qsa-prefill-q8-tc.cu
//     (positive/negative/zero/NaN/Inf fp16 scales, all 16 nibble values, 4 blocks x 32 lanes).
//  3. CPU end-to-end ggml_set_rows (F32 -> F16/Q8_0/Q4_0) + ggml_lightning_indexer (d=128, nh=4) accuracy & top-k recall.

#include "llama-memory-hybrid-idx.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static int test_env_parser() {
    bool inv = false, unal = false;

    // Default unchanged: Q8_0 when indexer_head_size % 32 == 0, F16 otherwise.
    CHECK(llama_nano_idx_kv_type_parse(nullptr, nullptr, 128, &inv, &unal) == GGML_TYPE_Q8_0 && !inv && !unal,
            "default d=128 must remain Q8_0");
    CHECK(llama_nano_idx_kv_type_parse("", "", 128, &inv, &unal) == GGML_TYPE_Q8_0 && !inv && !unal,
            "empty env d=128 must remain Q8_0");
    CHECK(llama_nano_idx_kv_type_parse(nullptr, nullptr, 48, &inv, &unal) == GGML_TYPE_F16 && !inv && !unal,
            "default unaligned d=48 must fall back to F16");

    // Explicit values & case insensitivity.
    CHECK(llama_nano_idx_kv_type_parse("f16",  nullptr, 128, &inv, &unal) == GGML_TYPE_F16  && !inv && !unal, "f16");
    CHECK(llama_nano_idx_kv_type_parse("F16",  nullptr, 128, &inv, &unal) == GGML_TYPE_F16  && !inv && !unal, "F16");
    CHECK(llama_nano_idx_kv_type_parse("q8_0", nullptr, 128, &inv, &unal) == GGML_TYPE_Q8_0 && !inv && !unal, "q8_0");
    CHECK(llama_nano_idx_kv_type_parse("Q8_0", nullptr, 128, &inv, &unal) == GGML_TYPE_Q8_0 && !inv && !unal, "Q8_0");
    CHECK(llama_nano_idx_kv_type_parse("q4_0", nullptr, 128, &inv, &unal) == GGML_TYPE_Q4_0 && !inv && !unal, "q4_0");
    CHECK(llama_nano_idx_kv_type_parse("Q4_0", nullptr, 128, &inv, &unal) == GGML_TYPE_Q4_0 && !inv && !unal, "Q4_0");

    // Precedence: LLAMA_NANO_IDX_KV_TYPE overrides legacy LLAMA_NC_IDX_TYPE; legacy honored when new env unset/empty.
    CHECK(llama_nano_idx_kv_type_parse("q4_0", "f16", 128, &inv, &unal) == GGML_TYPE_Q4_0 && !inv && !unal,
            "LLAMA_NANO_IDX_KV_TYPE must override LLAMA_NC_IDX_TYPE");
    CHECK(llama_nano_idx_kv_type_parse(nullptr, "f16", 128, &inv, &unal) == GGML_TYPE_F16 && !inv && !unal,
            "legacy LLAMA_NC_IDX_TYPE=f16 honored when new env unset");
    CHECK(llama_nano_idx_kv_type_parse("", "q4_0", 128, &inv, &unal) == GGML_TYPE_Q4_0 && !inv && !unal,
            "legacy LLAMA_NC_IDX_TYPE=q4_0 honored when new env empty");

    // Alignment fallbacks.
    CHECK(llama_nano_idx_kv_type_parse("q4_0", nullptr, 48, &inv, &unal) == GGML_TYPE_F16 && !inv && unal,
            "unaligned q4_0 must flag unaligned and fall back");
    CHECK(llama_nano_idx_kv_type_parse("q8_0", nullptr, 48, &inv, &unal) == GGML_TYPE_F16 && !inv && unal,
            "unaligned q8_0 must flag unaligned and fall back");
    CHECK(llama_nano_idx_kv_type_parse("q4_0", nullptr, 0, &inv, &unal) == GGML_TYPE_F16 && !inv && unal,
            "zero head size must fall back to F16");

    // Invalid values flag invalid_env and fall back to default.
    CHECK(llama_nano_idx_kv_type_parse("fp8", nullptr, 128, &inv, &unal) == GGML_TYPE_Q8_0 && inv && !unal,
            "invalid value must flag invalid_env and return default Q8_0");
    CHECK(llama_nano_idx_kv_type_parse("q4",  nullptr, 48,  &inv, &unal) == GGML_TYPE_F16  && inv && !unal,
            "invalid value on unaligned dim must flag invalid_env and return default F16");

    return 0;
}

static uint32_t host_funnelshift_r(uint32_t lo, uint32_t hi, int shift) {
    return (lo >> shift) | (hi << (32 - shift));
}

// Mirror of q8tc_unpack_q4_row_warp in ggml/src/ggml-cuda/qsa-prefill-q8-tc.cu.
static int test_q4_warp_unpack_math() {
    std::mt19937 rng(20261220);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);

    for (int trial = 0; trial < 200; ++trial) {
        float src[128];
        for (int i = 0; i < 128; ++i) {
            if (trial == 0) {
                src[i] = 0.0f; // all-zero blocks (d == 0)
            } else if (trial == 1) {
                src[i] = (i & 1) ? -12.0f : 12.0f; // first max-abs is +12 -> vmax > 0 -> negative d (-1.5)
            } else if (trial == 2) {
                src[i] = -15.0f * (float) (i % 32) / 31.0f; // negative vmax -> positive d
            } else {
                src[i] = dist(rng);
            }
        }

        block_q4_0 blks[4];
        quantize_row_q4_0_ref(src, blks, 128);
        if (trial == 1) {
            CHECK(ggml_fp16_to_fp32(blks[0].d) < 0.0f, "trial 1 must exercise negative Q4_0 scale");
        } else if (trial == 2) {
            CHECK(ggml_fp16_to_fp32(blks[0].d) > 0.0f, "trial 2 must exercise positive Q4_0 scale");
        }

        // Inject non-finite scales on the last two trials to test !isfinite(dk) detection.
        bool expect_nonfinite = false;
        if (trial == 198) {
            blks[2].d = ggml_fp32_to_fp16(INFINITY);
            expect_nonfinite = true;
        } else if (trial == 199) {
            uint16_t qnan = 0x7e00u;
            std::memcpy(&blks[3].d, &qnan, sizeof(qnan));
            expect_nonfinite = true;
        }

        static_assert(sizeof(blks) == 72, "4 x block_q4_0 must be 72 bytes");
        uint32_t u[32] = {};
        std::memcpy(u, blks, sizeof(blks));

        float ref[128];
        dequantize_row_q4_0(blks, ref, 128);

        bool any_nf = false;
        for (int lane = 0; lane < 32; ++lane) {
            const int b      = lane >> 3;
            const int sub    = lane & 7;
            const int j      = sub & 3;
            const int base_u = (b >> 1) * 9 + (b & 1) * 5;
            const int src0   = base_u + j;
            const uint32_t w0 = u[src0];
            const uint32_t w1 = ((b & 1) == 0) ? u[src0 + 1] : w0;
            const uint32_t q4 = ((b & 1) == 0) ? host_funnelshift_r(w0, w1, 16) : w0;
            const uint32_t y  = ((sub & 4) ? (q4 >> 4) : q4) & 0x0f0f0f0fu;
            const uint32_t k_word = (((~y) & 0x08080808u) * 0x1fu) | (y & 0x07070707u);

            const int      d_lane = (b >> 1) * 9 + (b & 1) * 4;
            const uint32_t sw     = u[d_lane];
            const uint16_t dh     = (b & 1) ? (uint16_t) (sw >> 16) : (uint16_t) (sw & 0xffffu);
            ggml_fp16_t fh;
            std::memcpy(&fh, &dh, sizeof(fh));
            const float dk = ggml_fp16_to_fp32(fh);
            const bool nf = !std::isfinite(dk);
            any_nf |= nf;

            int8_t qs4[4];
            std::memcpy(qs4, &k_word, sizeof(qs4));
            if (!nf) {
                for (int e = 0; e < 4; ++e) {
                    const float got = (float) qs4[e] * dk;
                    const float exp = ref[lane * 4 + e];
                    CHECK(got == exp, "Q4_0 warp-shuffle unpack mismatch vs dequantize_row_q4_0");
                }
            }
        }
        CHECK(any_nf == expect_nonfinite, "non-finite scale detection mismatch");
    }

    return 0;
}

static int run_cpu_indexer_case(ggml_type type_k, bool use_rmask, int n_kv, int n_batch,
        const std::vector<float> & q_data,
        const std::vector<float> & k_f32,
        const std::vector<float> & w_data,
        std::vector<float> & out_scores) {
    const int d = 128;
    const int nh = 4;

    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr, "cpu backend init");

    const size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
    ggml_context * ctx = ggml_init({ ctx_size, nullptr, true });
    CHECK(ctx != nullptr, "ggml_init");

    ggml_tensor * k_cache = ggml_new_tensor_4d(ctx, type_k, d, 1, n_kv, 1);
    ggml_tensor * k_src   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n_kv);
    ggml_tensor * k_idxs  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
    ggml_tensor * k_flat  = ggml_reshape_2d(ctx, k_cache, d, n_kv);
    ggml_tensor * k_write = ggml_set_rows(ctx, k_flat, k_src, k_idxs);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, nh, n_batch, 1);
    ggml_tensor * w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nh, n_batch, 1, 1);
    ggml_tensor * m = use_rmask
        ? ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, n_batch, 1, 1)
        : ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_batch, 1, 1);
    ggml_tensor * out = ggml_lightning_indexer(ctx, q, k_cache, w, m);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, k_write);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    CHECK(buf != nullptr, "alloc ctx tensors");

    std::vector<int64_t> idxs(n_kv);
    std::iota(idxs.begin(), idxs.end(), 0);
    ggml_backend_tensor_set(k_src,  k_f32.data(),  0, k_f32.size()  * sizeof(float));
    ggml_backend_tensor_set(k_idxs, idxs.data(),   0, idxs.size()   * sizeof(int64_t));
    ggml_backend_tensor_set(q,      q_data.data(), 0, q_data.size() * sizeof(float));
    ggml_backend_tensor_set(w,      w_data.data(), 0, w_data.size() * sizeof(float));

    if (use_rmask) {
        std::vector<int32_t> mr(2 * n_batch);
        for (int t = 0; t < n_batch; ++t) {
            mr[2 * t + 0] = 0;
            mr[2 * t + 1] = std::min(n_kv, n_kv - n_batch + t + 1);
        }
        ggml_backend_tensor_set(m, mr.data(), 0, mr.size() * sizeof(int32_t));
    } else {
        std::vector<ggml_fp16_t> mf((size_t) n_kv * n_batch);
        for (int t = 0; t < n_batch; ++t) {
            const int hi = std::min(n_kv, n_kv - n_batch + t + 1);
            for (int i = 0; i < n_kv; ++i) {
                mf[(size_t) t * n_kv + i] = ggml_fp32_to_fp16(i < hi ? 0.0f : -INFINITY);
            }
        }
        ggml_backend_tensor_set(m, mf.data(), 0, mf.size() * sizeof(ggml_fp16_t));
    }

    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "graph compute");
    out_scores.resize((size_t) n_kv * n_batch);
    ggml_backend_tensor_get(out, out_scores.data(), 0, out_scores.size() * sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return 0;
}

static int test_cpu_set_rows_and_indexer() {
    // Deterministic STL-independent LCG + Box-Muller so test vectors are identical across libstdc++/libc++/MSVC.
    uint64_t st = 0x517cc1b727220a95ull;
    auto next_u01 = [&]() -> double {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        return ((double) (st >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    };
    auto next_gauss = [&]() -> float {
        const double u1 = std::max(next_u01(), 1e-12);
        const double u2 = next_u01();
        return (float) (std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2));
    };

    const int d = 128, nh = 4, n_kv = 129, n_batch = 10;
    std::vector<float> q_data((size_t) d * nh * n_batch);
    std::vector<float> k_f32((size_t) d * n_kv);
    std::vector<float> w_data((size_t) nh * n_batch);
    for (float & v : q_data) { v = next_gauss(); }
    for (float & v : k_f32)  { v = next_gauss(); }
    for (float & v : w_data) { v = (float) (0.1 + 0.9 * next_u01()); }

    for (bool use_rmask : { false, true }) {
        std::vector<float> s_f16, s_q8, s_q4;
        if (run_cpu_indexer_case(GGML_TYPE_F16,  use_rmask, n_kv, n_batch, q_data, k_f32, w_data, s_f16) != 0) { return 1; }
        if (run_cpu_indexer_case(GGML_TYPE_Q8_0, use_rmask, n_kv, n_batch, q_data, k_f32, w_data, s_q8)  != 0) { return 1; }
        if (run_cpu_indexer_case(GGML_TYPE_Q4_0, use_rmask, n_kv, n_batch, q_data, k_f32, w_data, s_q4)  != 0) { return 1; }

        double err_q8 = 0.0, err_q4 = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < s_f16.size(); ++i) {
            if (!std::isfinite(s_f16[i])) {
                CHECK(s_f16[i] == -INFINITY && s_q8[i] == -INFINITY && s_q4[i] == -INFINITY,
                        "masked cells must stay -inf across F16/Q8_0/Q4_0");
                continue;
            }
            CHECK(std::isfinite(s_q8[i]) && std::isfinite(s_q4[i]), "unmasked scores must be finite");
            const double d8 = (double) s_q8[i] - (double) s_f16[i];
            const double d4 = (double) s_q4[i] - (double) s_f16[i];
            err_q8 += d8 * d8;
            err_q4 += d4 * d4;
            ref_sq += (double) s_f16[i] * (double) s_f16[i];
        }
        const double nmse_q8 = err_q8 / std::max(ref_sq, 1e-12);
        const double nmse_q4 = err_q4 / std::max(ref_sq, 1e-12);
        CHECK(nmse_q8 < 1e-3, "Q8_0 indexer NMSE vs F16 too high");
        CHECK(nmse_q4 < 5e-2, "Q4_0 indexer NMSE vs F16 too high");

        // Top-16 set recall on the last query row (129 visible keys).
        const int row = n_batch - 1;
        const int topk = 16;
        auto top_set = [&](const std::vector<float> & s) {
            std::vector<int> idx(n_kv);
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                    [&](int a, int b) { return s[(size_t) row * n_kv + a] > s[(size_t) row * n_kv + b]; });
            idx.resize(topk);
            return idx;
        };
        const auto t_f16 = top_set(s_f16);
        const auto t_q8  = top_set(s_q8);
        const auto t_q4  = top_set(s_q4);
        auto overlap = [](const std::vector<int> & a, const std::vector<int> & b) {
            int hits = 0;
            for (int x : a) {
                if (std::find(b.begin(), b.end(), x) != b.end()) { ++hits; }
            }
            return hits;
        };
        const int hit8 = overlap(t_f16, t_q8);
        const int hit4 = overlap(t_f16, t_q4);
        std::printf("  [rmask=%d] NMSE q8=%.3e q4=%.3e | top-%d recall q8=%d/%d q4=%d/%d\n",
                use_rmask ? 1 : 0, nmse_q8, nmse_q4, topk, hit8, topk, hit4, topk);
        CHECK(hit8 >= 15, "Q8_0 top-16 recall regression");
        CHECK(hit4 >= 12, "Q4_0 top-16 recall regression");
    }

    return 0;
}

int main() {
    if (test_env_parser() != 0)             { return 1; }
    if (test_q4_warp_unpack_math() != 0)    { return 1; }
    if (test_cpu_set_rows_and_indexer() != 0) { return 1; }
    std::printf("PASS: test-nano-idx-kvquant (env parser, Q4_0 warp unpack, CPU set_rows + lightning_indexer)\n");
    return 0;
}
