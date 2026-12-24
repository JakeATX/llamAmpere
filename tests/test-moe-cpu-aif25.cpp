// Bit-exact test and micro-bench of the host expert pool's AIF25_V3 slab kernels.
// Reference = the pool's own scalar path; the previous AVX2 kernel is checked and timed as well.
// usage: test-moe-cpu-aif25 [bench]
#include "../src/llama-moe-og-cpu-split.cpp"

#include <random>

static int n_fail = 0;

static void run_case(ggml_type type, int nt, int mode, bool skip_zero, std::mt19937 & rng) {
    const int     span  = ggml_aif25_v3_span(type);
    const int64_t K     = span == 256 ? 768 : 384; // odd span count
    const size_t  bytes = ggml_aif25_v3_slab_nbytes(type, K);
    // exact-size heap buffer, so a sanitizer build sees any over-read
    std::vector<uint8_t> slab(bytes);
    for (auto & b : slab) { b = mode == 3 ? 0xFF : (uint8_t) rng(); }
    const size_t blk_b = span == 256 ? AIF25_V3_SPAN256_BYTES : AIF25_V3_SPAN128_BYTES;
    for (int64_t sp = 0; sp < K / span; ++sp) {
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
            // finite FP16 scales: zero rows, subnormals, max, random
            uint16_t h = (uint16_t) (rng() % 0x7C00);
            if (r % 5 == 0) { h = 0; }
            if (r % 7 == 1) { h = 0x0001; }
            if (mode == 3)  { h = 0x7BFF; }
            std::memcpy(slab.data() + sp * blk_b + 2 * r, &h, 2);
        }
    }
    const int n_ch = (int) (K / 128);
    std::vector<int8_t> q[4];
    std::vector<float>  d[4], s[4];
    const int8_t * qp[4];
    const float  * dp[4], * sp_[4];
    for (int t = 0; t < nt; ++t) {
        q[t].resize(K); d[t].resize(n_ch); s[t].resize(n_ch);
        for (auto & v : q[t]) { v = mode >= 2 ? (mode == 3 ? 127 : -127) : (int8_t) ((int) (rng() % 255) - 127); }
        for (int c = 0; c < n_ch; ++c) {
            const bool zero = mode == 1 && (c < span / 128 || rng() % 2);
            d[t][c] = zero ? 0.0f : std::ldexp((float) (rng() % 1000 + 1), (int) (rng() % 20) - 20);
            s[t][c] = zero ? 0.0f : d[t][c] * (float) ((int) (rng() % 4001) - 2000);
            if (zero) { std::memset(q[t].data() + c * 128, 0, 128); }
        }
        qp[t] = q[t].data(); dp[t] = d[t].data(); sp_[t] = s[t].data();
    }
    float ref[4][16], got[4][16];
    float * op[4];
    for (int t = 0; t < nt; ++t) {
        aif25_vec_dot_slab_q8_scalar_inline(type, slab.data(), K, qp[t], dp[t], sp_[t], ref[t]);
    }
    for (int isa = 0; isa <= LLAMA_MOE_OG_CS_ISA_AVX512; ++isa) {
        if (!llama_moe_og_cs_aif25_has((llama_moe_og_cs_isa) isa)) { continue; }
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < 16; ++r) { got[t][r] = std::nanf(""); }
            op[t] = got[t];
        }
        aif25_slab_dot_batch(type, slab.data(), K, nt, qp, dp, sp_, op, skip_zero, (llama_moe_og_cs_isa) isa);
        for (int t = 0; t < nt; ++t) {
            if (std::memcmp(got[t], ref[t], sizeof(ref[t])) != 0) {
                if (++n_fail < 20) {
                    int r = 0;
                    while (std::memcmp(&got[t][r], &ref[t][r], 4) == 0) { ++r; }
                    printf("FAIL %s span=%d nt=%d t=%d mode=%d skip=%d row=%d got=%g ref=%g\n",
                           llama_moe_og_cs_aif25_isa_name((llama_moe_og_cs_isa) isa), span, nt, t, mode, skip_zero, r, got[t][r], ref[t][r]);
                }
            }
        }
    }
}

// one expert's worth of up projection: 4096 rows x K=768, weights outside cache like the real pool
static void bench(ggml_type type) {
    const int64_t K = 768;
    const int     n_slab = 4096 / 16, n_exp = 32, n_ch = (int) (K / 128);
    const size_t  sb = ggml_aif25_v3_slab_nbytes(type, K);
    std::mt19937 rng(7);
    std::vector<uint8_t> w(sb * n_slab * n_exp);
    for (auto & b : w) { b = (uint8_t) rng(); }
    for (size_t o = 0; o + 32 <= w.size(); o += sb / (size_t) (K / ggml_aif25_v3_span(type))) {
        for (int r = 0; r < 16; ++r) { const uint16_t h = 0x3C00; std::memcpy(w.data() + o + 2 * r, &h, 2); }
    }
    std::vector<int8_t> q(K);
    for (auto & v : q) { v = (int8_t) ((int) (rng() % 255) - 127); }
    std::vector<float> d(n_ch, 0.01f), s(n_ch, 0.1f);
    const int8_t * qp[4] = { q.data(), q.data(), q.data(), q.data() };
    const float * dp[4] = { d.data(), d.data(), d.data(), d.data() };
    const float * sp[4] = { s.data(), s.data(), s.data(), s.data() };
    float out[4][16];
    float * op[4] = { out[0], out[1], out[2], out[3] };
    double sink = 0.0;
    for (int nt = 1; nt <= 4; ++nt) {
        double best[3] = { 1e30, 1e30, 1e30 };
        for (int rep = 0; rep < 9; ++rep) {
            for (int isa = 0; isa < 3; ++isa) { // old and new in turns
                if (!llama_moe_og_cs_aif25_has((llama_moe_og_cs_isa) isa)) { continue; }
                const auto t0 = clk::now();
                for (int e = 0; e < n_exp; ++e) {
                    for (int i = 0; i < n_slab; ++i) {
                        aif25_slab_dot_batch(type, w.data() + (size_t) (e * n_slab + i) * sb, K, nt, qp, dp, sp, op, false, (llama_moe_og_cs_isa) isa);
                        sink += out[0][3];
                    }
                }
                best[isa] = std::min(best[isa], std::chrono::duration<double, std::micro>(clk::now() - t0).count() / n_exp);
            }
        }
        printf("bench span=%d nt=%d us per 4096x768 pass, 1 thread: ref-avx2 %.1f | avx2 %.1f | avx512 %.1f\n",
               ggml_aif25_v3_span(type), nt, best[0], best[1], best[2] < 1e29 ? best[2] : -1.0);
    }
    if (sink == 12345.0) { printf("!\n"); }
}

int main(int argc, char ** argv) {
    std::mt19937 rng(1);
    for (ggml_type type : { GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128 }) {
        for (int nt = 1; nt <= 4; ++nt) {
            for (int mode = 0; mode < 4; ++mode) {
                for (int it = 0; it < 200; ++it) { run_case(type, nt, mode, it & 1, rng); }
            }
        }
    }
    printf("isa: avx2=%d avx512=%d, failures=%d\n", llama_moe_og_cs_aif25_has(LLAMA_MOE_OG_CS_ISA_AVX2),
           llama_moe_og_cs_aif25_has(LLAMA_MOE_OG_CS_ISA_AVX512), n_fail);
    if (argc > 1) {
        bench(GGML_TYPE_AIF25_V3);
    }
    return n_fail == 0 ? 0 : 1;
}
