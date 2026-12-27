// Exact-zero activation-sparse MoE down projection on the CPU: channel-major plane views
// (MXFP4, Q4_0) and the active-list skip_zero paths of the row-major kernels (MXFP4, AIF25_V3,
// AIF25_V3_128, Q4_K, IQ4_XS), checked bit for bit across sparsity levels and ISAs, plus the
// lazily built plane view cache of the CPU split pool end to end.
//
// Usage:
//   test-moe-sparse-down-cpu          -> unit tests
//   test-moe-sparse-down-cpu --bench  -> unit tests + single-thread latency at 0/50/85/100% sparsity

#include "ggml.h"
#include "ggml-aif25v3.h"
#include "llama-moe-og-cpu-kernels.h"
#include "llama-moe-og-cpu-split.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <memory>
#include <string>
#include <thread>
#include <vector>

static int g_fail = 0;

#define EXPECT(c, ...) do { if (!(c)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)

static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// Bit equality, except that any two NaNs compare equal (NaN payload choice is not part of the contract).
static bool same_bits(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) {
        return true;
    }
    return f2u(a) == f2u(b);
}

static int count_mismatch(const float * a, const float * b, size_t n, size_t * first = nullptr) {
    int bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!same_bits(a[i], b[i])) {
            if (bad == 0 && first) { *first = i; }
            ++bad;
        }
    }
    return bad;
}

static uint16_t f32_to_f16_bits(float f) {
    // round-to-nearest-even FP16, finite inputs only
    uint32_t x = f2u(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) { return (uint16_t) sign; }
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) { ++h; }
        return (uint16_t) (sign | h);
    }
    if (exp >= 31) { return (uint16_t) (sign | 0x7BFFu); }
    uint32_t h = ((uint32_t) exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) { ++h; }
    return (uint16_t) (sign | h);
}

static float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        const float v = (float) mant * 0x1.0p-24f;
        return sign ? -v : v;
    }
    const uint32_t u = sign | (exp == 31 ? 0x7F800000u : (exp + 112u) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static std::vector<llama_moe_cs_isa> available_isas() {
    std::vector<llama_moe_cs_isa> v = { LLAMA_MOE_CS_ISA_SCALAR };
    if (llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX2))   { v.push_back(LLAMA_MOE_CS_ISA_AVX2); }
    if (llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX512)) { v.push_back(LLAMA_MOE_CS_ISA_AVX512); }
    return v;
}

// Random row-major MXFP4 (17 B/block) or Q4_0 (18 B/block) expert, with scale extremes sprinkled in.
static std::vector<uint8_t> make_expert(bool q4_0, int64_t n_out, int64_t n_in, std::mt19937 & rng, bool extremes) {
    const size_t blk = q4_0 ? 18 : 17;
    const int64_t G  = n_in / 32;
    std::vector<uint8_t> w((size_t) n_out * (size_t) G * blk);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> dist(-0.02f, 0.02f);
    for (int64_t r = 0; r < n_out; ++r) {
        for (int64_t g = 0; g < G; ++g) {
            uint8_t * b = w.data() + ((size_t) r * (size_t) G + (size_t) g) * blk;
            if (q4_0) {
                const uint16_t d = f32_to_f16_bits(dist(rng));
                std::memcpy(b, &d, 2);
            } else {
                int e = 110 + byte(rng) % 24;
                if (extremes) {
                    const int pick = byte(rng);
                    if (pick < 6)       { e = 0; }
                    else if (pick < 12) { e = 1; }
                    else if (pick < 16) { e = 254; }
                    else if (pick < 20) { e = 255; }
                }
                b[0] = (uint8_t) e;
            }
            for (int p = 0; p < 16; ++p) {
                b[(q4_0 ? 2 : 1) + p] = (uint8_t) byte(rng);
            }
        }
    }
    return w;
}

// FP32 activations with the given fraction of exact zeros (half of them -0.0f).
static void fill_act(float * h, int64_t n, double sparsity, std::mt19937 & rng) {
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t i = 0; i < n; ++i) {
        if (u01(rng) < sparsity) {
            h[i] = (u01(rng) < 0.5f) ? 0.0f : -0.0f;
        } else {
            const float v = nd(rng);
            h[i] = v * v; // ReLU^2-like positive magnitudes
        }
    }
}

// --------------------------------------------------------------------------------------------- plane views

static void test_plane_view_roundtrip() {
    std::mt19937 rng(7);
    const auto isas = available_isas();
    for (bool q4 : { false, true }) {
        for (int64_t n_out : { 768, 769, 35, 16 }) {
            for (int64_t n_in : { 64, 2048, 4096 }) {
                const auto w = make_expert(q4, n_out, n_in, rng, true);
                const size_t row_bytes = (size_t) (n_in / 32) * (q4 ? 18 : 17);
                const size_t nb = llama_moe_cs_plane_view_nbytes(q4, n_out, n_in);
                EXPECT(nb == w.size(), "plane view size %zu != %zu", nb, w.size());
                std::vector<uint8_t> ref;
                for (auto isa : isas) {
                    std::vector<uint8_t> view(nb, 0xCD);
                    if (q4) {
                        llama_moe_cs_plane_view_build_q4_0(isa, (const char *) w.data(), row_bytes, n_out, n_in, view.data());
                    } else {
                        llama_moe_cs_plane_view_build_mxfp4(isa, (const char *) w.data(), row_bytes, n_out, n_in, view.data());
                    }
                    if (ref.empty()) {
                        ref = view;
                    } else {
                        EXPECT(view == ref, "plane view differs across ISA (%s q4=%d n_out=%lld n_in=%lld)",
                               llama_moe_cs_isa_label(isa), (int) q4, (long long) n_out, (long long) n_in);
                    }
                    std::vector<uint8_t> back(w.size(), 0);
                    llama_moe_cs_plane_view_unpack(q4, view.data(), n_out, n_in, (char *) back.data(), row_bytes);
                    EXPECT(back == w, "plane view roundtrip (%s q4=%d n_out=%lld n_in=%lld)",
                           llama_moe_cs_isa_label(isa), (int) q4, (long long) n_out, (long long) n_in);
                }
                // spot-check the documented layout
                const size_t gs = (q4 ? 18 : 17) * (size_t) n_out;
                const size_t sb = q4 ? 2 : 1;
                const int64_t r = n_out - 1, g = n_in / 32 - 1;
                const int p = 11;
                const uint8_t * blk = w.data() + (size_t) r * row_bytes + (size_t) g * (sb + 16);
                EXPECT(ref[(size_t) g * gs + sb * (size_t) n_out + (size_t) p * (size_t) n_out + (size_t) r] == blk[sb + p], "plane layout");
                EXPECT(std::memcmp(&ref[(size_t) g * gs + (size_t) r * sb], blk, sb) == 0, "scale plane layout");
            }
        }
    }
}

static void test_scan_pairs() {
    std::mt19937 rng(11);
    const auto isas = available_isas();
    const int64_t K = 4096;
    for (int nt : { 1, 2, 3, 4, 8 }) {
        for (double sp : { 0.0, 0.5, 0.85, 1.0 }) {
            std::vector<float> h((size_t) nt * K);
            fill_act(h.data(), (int64_t) h.size(), sp, rng);
            if (sp > 0.0 && sp < 1.0) {
                h[5] = NAN;              // NaN counts as non-zero
                h[100] = 1e-45f;         // denormal counts as non-zero
                h[200] = -0.0f;
            }
            const float * hp[8];
            for (int t = 0; t < nt; ++t) { hp[t] = h.data() + (size_t) t * K; }
            // reference
            std::vector<uint16_t> ref;
            for (int64_t g = 0; g < K / 32; ++g) {
                for (int p = 0; p < 16; ++p) {
                    bool a = false;
                    for (int t = 0; t < nt; ++t) {
                        a = a || !(hp[t][32 * g + p] == 0.0f) || !(hp[t][32 * g + p + 16] == 0.0f);
                    }
                    if (a) { ref.push_back((uint16_t) (g * 16 + p)); }
                }
            }
            for (auto isa : isas) {
                std::vector<uint16_t> pairs((size_t) K / 2);
                const int n = llama_moe_cs_scan_active_pairs(isa, nt, hp, K, pairs.data());
                pairs.resize((size_t) n);
                EXPECT(pairs == ref, "scan pairs %s nt=%d sp=%.2f n=%d ref=%zu", llama_moe_cs_isa_label(isa), nt, sp, n, ref.size());
            }
        }
    }
}

static void dequant_ref(bool q4, const uint8_t * w, int64_t n_out, int64_t n_in, int nt, const float * const * h, double * out) {
    static const int8_t kmx[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
    const float * e8 = llama_moe_cs_e8m0_half_lut();
    const size_t blk = q4 ? 18 : 17;
    const int64_t G  = n_in / 32;
    for (int t = 0; t < nt; ++t) {
        for (int64_t r = 0; r < n_out; ++r) {
            double acc = 0.0;
            for (int64_t g = 0; g < G; ++g) {
                const uint8_t * b = w + ((size_t) r * (size_t) G + (size_t) g) * blk;
                double sc;
                if (q4) {
                    uint16_t d;
                    std::memcpy(&d, b, 2);
                    sc = f16_bits_to_f32(d);
                } else {
                    sc = e8[b[0]];
                }
                const uint8_t * qs = b + (q4 ? 2 : 1);
                for (int p = 0; p < 16; ++p) {
                    const int lo = qs[p] & 15, hi = qs[p] >> 4;
                    const double wl = q4 ? (lo - 8) : kmx[lo];
                    const double wh = q4 ? (hi - 8) : kmx[hi];
                    acc += sc * (wl * h[t][32 * g + p] + wh * h[t][32 * g + p + 16]);
                }
            }
            out[(size_t) t * n_out + r] = acc;
        }
    }
}

static void test_sparse_planes() {
    std::mt19937 rng(1234);
    const auto isas = available_isas();
    const float * e8 = llama_moe_cs_e8m0_half_lut();
    int n_cases = 0;
    for (bool q4 : { false, true }) {
        for (int64_t n_out : { 768, 769, 40 }) {
            for (int64_t K : { 2048, 4096 }) {
                const bool extremes = !q4 && n_out == 40; // e = 0, 1, 254, 255 (FP32 overflow to inf is expected)
                const auto w = make_expert(q4, n_out, K, rng, extremes);
                const size_t row_bytes = (size_t) (K / 32) * (q4 ? 18 : 17);
                std::vector<uint8_t> view(llama_moe_cs_plane_view_nbytes(q4, n_out, K));
                if (q4) {
                    llama_moe_cs_plane_view_build_q4_0(LLAMA_MOE_CS_ISA_SCALAR, (const char *) w.data(), row_bytes, n_out, K, view.data());
                } else {
                    llama_moe_cs_plane_view_build_mxfp4(LLAMA_MOE_CS_ISA_SCALAR, (const char *) w.data(), row_bytes, n_out, K, view.data());
                }
                std::vector<uint16_t> all_pairs((size_t) K / 2);
                for (size_t i = 0; i < all_pairs.size(); ++i) { all_pairs[i] = (uint16_t) i; }

                for (int nt : { 1, 2, 3, 4, 5, 8 }) {
                    for (double sp : { 0.0, 0.5, 0.85, 1.0 }) {
                        std::vector<float> h((size_t) nt * K);
                        fill_act(h.data(), (int64_t) h.size(), sp, rng);
                        const bool specials = (n_out == 40 && sp == 0.5);
                        if (specials) {
                            h[3] = NAN;
                            h[70] = INFINITY;
                            h[71] = 3e-39f; // subnormal input
                        }
                        const float * hp[8];
                        for (int t = 0; t < nt; ++t) { hp[t] = h.data() + (size_t) t * K; }

                        // r0/r1 sub-range exercising tiles and tails
                        const int64_t r0 = n_out > 64 ? 5 : 0;
                        const int64_t r1 = n_out;
                        const int64_t nr = r1 - r0;
                        std::vector<float> ref((size_t) nt * nr), got((size_t) nt * nr);
                        float * rp[8];
                        float * gp[8];
                        for (int t = 0; t < nt; ++t) { rp[t] = ref.data() + (size_t) t * nr; gp[t] = got.data() + (size_t) t * nr; }

                        // Dense reference: scalar kernel over every pair.
                        if (q4) {
                            llama_moe_cs_dot_q4_0_sparse_planes(LLAMA_MOE_CS_ISA_SCALAR, view.data(), n_out, r0, r1, nt, hp, all_pairs.data(), (int) all_pairs.size(), rp);
                        } else {
                            llama_moe_cs_dot_mxfp4_sparse_planes(LLAMA_MOE_CS_ISA_SCALAR, view.data(), n_out, r0, r1, nt, hp, all_pairs.data(), (int) all_pairs.size(), e8, rp);
                        }

                        // FP64 sanity against the ggml dequantization of the row-major tensor.
                        if (!specials && !extremes) {
                            std::vector<double> d64((size_t) nt * n_out);
                            dequant_ref(q4, w.data(), n_out, K, nt, hp, d64.data());
                            double max_rel = 0.0;
                            for (int t = 0; t < nt; ++t) {
                                double nrm = 1e-30;
                                for (int64_t r = r0; r < r1; ++r) { nrm = std::max(nrm, std::fabs(d64[(size_t) t * n_out + r])); }
                                for (int64_t r = r0; r < r1; ++r) {
                                    const double e = std::fabs((double) rp[t][r - r0] - d64[(size_t) t * n_out + r]);
                                    if (std::isfinite(d64[(size_t) t * n_out + r])) { max_rel = std::max(max_rel, e / nrm); }
                                }
                            }
                            EXPECT(max_rel < 1e-5, "plane dot vs fp64 dequant q4=%d n_out=%lld K=%lld nt=%d sp=%.2f rel=%.3g",
                                   (int) q4, (long long) n_out, (long long) K, nt, sp, max_rel);
                        }

                        for (auto isa : isas) {
                            std::vector<uint16_t> pairs((size_t) K / 2);
                            const int np = llama_moe_cs_scan_active_pairs(isa, nt, hp, K, pairs.data());
                            for (int dense = 0; dense < 2; ++dense) {
                                const uint16_t * pl = dense ? all_pairs.data() : pairs.data();
                                const int n = dense ? (int) all_pairs.size() : np;
                                std::fill(got.begin(), got.end(), -12345.0f);
                                if (q4) {
                                    llama_moe_cs_dot_q4_0_sparse_planes(isa, view.data(), n_out, r0, r1, nt, hp, pl, n, gp);
                                } else {
                                    llama_moe_cs_dot_mxfp4_sparse_planes(isa, view.data(), n_out, r0, r1, nt, hp, pl, n, e8, gp);
                                }
                                size_t first = 0;
                                const int bad = count_mismatch(ref.data(), got.data(), ref.size(), &first);
                                EXPECT(bad == 0, "sparse planes %s q4=%d n_out=%lld K=%lld nt=%d sp=%.2f dense=%d: %d mismatches (first %zu: %a vs %a)",
                                       llama_moe_cs_isa_label(isa), (int) q4, (long long) n_out, (long long) K, nt, sp, dense, bad,
                                       first, ref[first], got[first]);
                                ++n_cases;
                            }
                        }
                    }
                }
            }
        }
    }
    std::printf("  sparse plane cases: %d (bit-exact vs dense scalar reference)\n", n_cases);

    // Signed zero: e = 0 (scale 2^-128) times s = -2^-149 underflows to -0 in block 0; block 1 is all
    // zero, so the dense sum adds +0 there and the sparse one skips it. Both must store +0.
    {
        const int64_t n_out = 32, K = 64;
        std::vector<uint8_t> w((size_t) n_out * 2 * 17, 0);
        for (int64_t r = 0; r < n_out; ++r) {
            for (int b = 0; b < 2; ++b) {
                uint8_t * blk = w.data() + (size_t) (r * 2 + b) * 17;
                blk[0] = 0;
                blk[1] = 0x11; // qs[0] = (1, 1): weight 1 on inputs 0 and 16
            }
        }
        std::vector<uint8_t> view(llama_moe_cs_plane_view_nbytes(false, n_out, K));
        llama_moe_cs_plane_view_build_mxfp4(LLAMA_MOE_CS_ISA_SCALAR, (const char *) w.data(), 34, n_out, K, view.data());
        std::vector<float> h((size_t) K, 0.0f);
        uint32_t neg_min_sub = 0x80000001u;
        std::memcpy(&h[0], &neg_min_sub, 4);
        const float * hp[1] = { h.data() };
        std::vector<uint16_t> all_pairs((size_t) K / 2);
        for (size_t i = 0; i < all_pairs.size(); ++i) { all_pairs[i] = (uint16_t) i; }
        for (auto isa : isas) {
            std::vector<uint16_t> pairs((size_t) K / 2);
            const int np = llama_moe_cs_scan_active_pairs(isa, 1, hp, K, pairs.data());
            EXPECT(np == 1, "signed-zero case: %d active pairs", np);
            for (int dense = 0; dense < 2; ++dense) {
                std::vector<float> got((size_t) n_out, -1.0f);
                float * gp[1] = { got.data() };
                llama_moe_cs_dot_mxfp4_sparse_planes(isa, view.data(), n_out, 0, n_out, 1, hp,
                                                     dense ? all_pairs.data() : pairs.data(), dense ? (int) all_pairs.size() : np, e8, gp);
                for (int64_t r = 0; r < n_out; ++r) {
                    EXPECT(f2u(got[r]) == 0u, "signed-zero case %s dense=%d row %lld: %a", llama_moe_cs_isa_label(isa), dense, (long long) r, got[r]);
                }
            }
        }
    }
}

// --------------------------------------------------------------------------------------------- row-major skip_zero

// Activation with whole zero blocks (block-structured) plus element-level zeros.
static void fill_act_blocky(float * h, int64_t n, double sparsity, int blk, std::mt19937 & rng) {
    fill_act(h, n, sparsity, rng);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int64_t b = 0; b < n / blk; ++b) {
        if (u01(rng) < sparsity) {
            for (int i = 0; i < blk; ++i) { h[b * blk + i] = 0.0f; }
        }
    }
}

static void test_rowmajor_mxfp4() {
    std::mt19937 rng(99);
    const auto isas = available_isas();
    const float * e8 = llama_moe_cs_e8m0_half_lut();
    for (int64_t K : { 4096, 4064 /* odd block count */ }) {
        const int64_t n_out = 48;
        const auto w = make_expert(false, n_out, K, rng, false);
        const size_t row_bytes = (size_t) (K / 32) * 17;
        for (int nt : { 1, 2, 3, 4, 8 }) {
            for (double sp : { 0.0, 0.5, 0.85, 1.0 }) {
                std::vector<float> h((size_t) nt * K);
                fill_act_blocky(h.data(), (int64_t) h.size(), sp, 32, rng);
                std::vector<int8_t> q((size_t) nt * K);
                std::vector<float> d((size_t) nt * (K / 32));
                const int8_t * qp[8];
                const float * dp[8];
                for (int t = 0; t < nt; ++t) {
                    llama_moe_cs_quant_q8_0(LLAMA_MOE_CS_ISA_SCALAR, h.data() + (size_t) t * K, q.data() + (size_t) t * K, d.data() + (size_t) t * (K / 32), K);
                    qp[t] = q.data() + (size_t) t * K;
                    dp[t] = d.data() + (size_t) t * (K / 32);
                }
                for (auto isa : isas) {
                    std::vector<float> a((size_t) nt * n_out), b((size_t) nt * n_out);
                    float * ap[8];
                    float * bp[8];
                    for (int t = 0; t < nt; ++t) { ap[t] = a.data() + (size_t) t * n_out; bp[t] = b.data() + (size_t) t * n_out; }
                    llama_moe_cs_dot_mxfp4(isa, (const char *) w.data(), row_bytes, 0, n_out, K, nt, qp, dp, e8, ap, false);
                    llama_moe_cs_dot_mxfp4(isa, (const char *) w.data(), row_bytes, 0, n_out, K, nt, qp, dp, e8, bp, true);
                    EXPECT(count_mismatch(a.data(), b.data(), a.size()) == 0, "mxfp4 skip_zero %s K=%lld nt=%d sp=%.2f",
                           llama_moe_cs_isa_label(isa), (long long) K, nt, sp);
                }
            }
        }
    }
}

static void test_rowmajor_aif25() {
    std::mt19937 rng(5);
    const auto isas = available_isas();
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> dist(-0.05f, 0.05f);
    for (int span : { 128, 256 }) {
        const ggml_type type = span == 128 ? GGML_TYPE_AIF25_V3_128 : GGML_TYPE_AIF25_V3;
        const int64_t K   = 4096;
        const size_t slab = ggml_aif25_v3_slab_nbytes(type, K);
        std::vector<uint8_t> w(slab);
        for (auto & b : w) { b = (uint8_t) byte(rng); }
        const size_t blk_b = span == 256 ? AIF25_V3_SPAN256_BYTES : AIF25_V3_SPAN128_BYTES;
        for (int64_t sp = 0; sp < K / span; ++sp) {
            for (int r = 0; r < 16; ++r) {
                const uint16_t hv = f32_to_f16_bits(dist(rng));
                std::memcpy(w.data() + (size_t) sp * blk_b + 2 * r, &hv, 2);
            }
        }
        for (int nt : { 1, 2, 4, 5, 8 }) {
            for (double spars : { 0.0, 0.5, 0.85, 1.0 }) {
                std::vector<float> h((size_t) nt * K);
                fill_act_blocky(h.data(), (int64_t) h.size(), spars, span, rng);
                for (auto isa : isas) {
                    std::vector<int8_t> xq((size_t) nt * K);
                    std::vector<float> xd((size_t) nt * (K / 128)), xs((size_t) nt * (K / 128));
                    const int8_t * qp[8];
                    const float * dp[8];
                    const float * sp8[8];
                    for (int t = 0; t < nt; ++t) {
                        llama_moe_cs_aif25_prep(isa, span, h.data() + (size_t) t * K, K, xq.data() + (size_t) t * K,
                                                xd.data() + (size_t) t * (K / 128), xs.data() + (size_t) t * (K / 128));
                        qp[t]  = xq.data() + (size_t) t * K;
                        dp[t]  = xd.data() + (size_t) t * (K / 128);
                        sp8[t] = xs.data() + (size_t) t * (K / 128);
                    }
                    // Zero spans must match the ggml reference packer exactly (all-zero codes, zero scales).
                    {
                        std::vector<int8_t> rq(K);
                        std::vector<float> rd(K / 128), rs(K / 128);
                        ggml_aif25_v3_rotate_pack_x_q8_1(type, h.data(), K, rq.data(), rd.data(), rs.data());
                        int zero_spans = 0;
                        bool ok = true;
                        for (int64_t s = 0; s < K / span; ++s) {
                            bool z = true;
                            for (int i = 0; i < span; ++i) { z = z && h[(size_t) s * span + i] == 0.0f; }
                            if (!z) { continue; }
                            ++zero_spans;
                            ok = ok && std::memcmp(rq.data() + s * span, xq.data() + s * span, (size_t) span) == 0;
                            for (int c = 0; c < span / 128; ++c) {
                                ok = ok && f2u(rd[s * (span / 128) + c]) == f2u(xd[s * (span / 128) + c]) && f2u(xd[s * (span / 128) + c]) == 0u;
                                ok = ok && f2u(rs[s * (span / 128) + c]) == f2u(xs[s * (span / 128) + c]) && f2u(xs[s * (span / 128) + c]) == 0u;
                            }
                        }
                        EXPECT(ok, "aif25 prep zero span %s span=%d sp=%.2f (%d zero spans)", llama_moe_cs_isa_label(isa), span, spars, zero_spans);
                    }
                    float a[8][16], b[8][16];
                    float * ap[8];
                    float * bp[8];
                    for (int t = 0; t < nt; ++t) { ap[t] = a[t]; bp[t] = b[t]; }
                    llama_moe_cs_dot_aif25(isa, span, w.data(), K, nt, qp, dp, sp8, ap, false);
                    llama_moe_cs_dot_aif25(isa, span, w.data(), K, nt, qp, dp, sp8, bp, true);
                    int bad = 0;
                    for (int t = 0; t < nt; ++t) { bad += count_mismatch(a[t], b[t], 16); }
                    EXPECT(bad == 0, "aif25 skip_zero %s span=%d nt=%d sp=%.2f", llama_moe_cs_isa_label(isa), span, nt, spars);
                }
            }
        }
    }
}

static void test_rowmajor_k256(bool iq4) {
    std::mt19937 rng(iq4 ? 77 : 66);
    const auto isas = available_isas();
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> dist(0.001f, 0.02f);
    const int64_t K = 4096, n_out = 32;
    const size_t bsz = iq4 ? sizeof(llama_moe_cs_iq4xs_blk) : sizeof(llama_moe_cs_q4k_blk);
    const size_t row_bytes = (size_t) (K / 256) * bsz;
    std::vector<uint8_t> w((size_t) n_out * row_bytes);
    for (auto & b : w) { b = (uint8_t) byte(rng); }
    for (int64_t r = 0; r < n_out; ++r) {
        for (int64_t ib = 0; ib < K / 256; ++ib) {
            uint8_t * blk = w.data() + (size_t) r * row_bytes + (size_t) ib * bsz;
            const uint16_t d = f32_to_f16_bits(dist(rng));
            const uint16_t m = f32_to_f16_bits(dist(rng));
            std::memcpy(blk, &d, 2);
            if (!iq4) { std::memcpy(blk + 2, &m, 2); }
        }
    }
    for (int nt : { 1, 2, 4, 8 }) {
        for (double sp : { 0.0, 0.5, 0.85, 1.0 }) {
            std::vector<float> h((size_t) nt * K);
            fill_act_blocky(h.data(), (int64_t) h.size(), sp, 32, rng);
            std::vector<llama_moe_cs_q8k_blk> y((size_t) nt * (K / 256));
            const llama_moe_cs_q8k_blk * yp[8];
            for (int t = 0; t < nt; ++t) {
                llama_moe_cs_quant_q8_k(LLAMA_MOE_CS_ISA_SCALAR, h.data() + (size_t) t * K, y.data() + (size_t) t * (K / 256), K);
                yp[t] = y.data() + (size_t) t * (K / 256);
            }
            for (auto isa : isas) {
                std::vector<float> a((size_t) nt * n_out), b((size_t) nt * n_out);
                float * ap[8];
                float * bp[8];
                for (int t = 0; t < nt; ++t) { ap[t] = a.data() + (size_t) t * n_out; bp[t] = b.data() + (size_t) t * n_out; }
                if (iq4) {
                    llama_moe_cs_dot_iq4_xs(isa, (const char *) w.data(), row_bytes, 0, n_out, K, nt, yp, ap, false);
                    llama_moe_cs_dot_iq4_xs(isa, (const char *) w.data(), row_bytes, 0, n_out, K, nt, yp, bp, true);
                } else {
                    llama_moe_cs_dot_q4_k(isa, (const char *) w.data(), row_bytes, 0, n_out, K, nt, yp, ap, false);
                    llama_moe_cs_dot_q4_k(isa, (const char *) w.data(), row_bytes, 0, n_out, K, nt, yp, bp, true);
                }
                EXPECT(count_mismatch(a.data(), b.data(), a.size()) == 0, "%s skip_zero %s nt=%d sp=%.2f",
                       iq4 ? "iq4_xs" : "q4_k", llama_moe_cs_isa_label(isa), nt, sp);
            }
        }
    }
}

// ------------------------------------------------------------------------- CPU split pool end to end

static void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// Gate-less ReLU^2 MXFP4 layer. Expert e < n_sparse has only every 10th up row able to fire for
// positive inputs (the others have all-negative weights), the remaining experts are plain random.
struct pool_layer {
    int64_t K1 = 256, F = 1024, E = 4;
    int     n_sparse = 3;
    ggml_context * ctx = nullptr;
    ggml_tensor *  up  = nullptr;
    ggml_tensor *  dn  = nullptr;
    std::vector<uint8_t> up_buf, dn_buf;

    pool_layer() {
        ggml_init_params gp = { 4 * ggml_tensor_overhead(), nullptr, true };
        ctx = ggml_init(gp);
        up = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, K1, F, E);
        dn = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, F, K1, E);
        up_buf.resize(ggml_nbytes(up));
        dn_buf.resize(ggml_nbytes(dn));
        up->data = up_buf.data();
        dn->data = dn_buf.data();
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> u(-0.25f, 0.25f);
        std::uniform_real_distribution<float> neg(-0.25f, -0.05f);
        std::vector<float> w((size_t) F * K1);
        for (int64_t e = 0; e < E; ++e) {
            for (int64_t f = 0; f < F; ++f) {
                const bool dead = e < n_sparse && f % 10 != 3;
                for (int64_t k = 0; k < K1; ++k) { w[f * K1 + k] = dead ? neg(rng) : u(rng); }
            }
            ggml_quantize_chunk(GGML_TYPE_MXFP4, w.data(), up_buf.data() + e * up->nb[2], 0, F, K1, nullptr);
            for (auto & v : w) { v = u(rng); }
            ggml_quantize_chunk(GGML_TYPE_MXFP4, w.data(), dn_buf.data() + e * dn->nb[2], 0, K1, F, nullptr);
        }
    }
    ~pool_layer() { ggml_free(ctx); }

    // FP64 reference: dequantized weights, Q8_0 round trip on the up input (as the pool does), FP64 h.
    void reference(int e, const float * x_in, float clamp, double * out) const {
        const auto * tt = ggml_get_type_traits(GGML_TYPE_MXFP4);
        std::vector<uint8_t> xq(ggml_row_size(GGML_TYPE_Q8_0, K1));
        std::vector<float> x((size_t) K1);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, x_in, xq.data(), 0, 1, K1, nullptr);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(xq.data(), x.data(), K1);
        std::vector<float> wu((size_t) F * K1), wd((size_t) K1 * F);
        tt->to_float(up_buf.data() + e * up->nb[2], wu.data(), F * K1);
        tt->to_float(dn_buf.data() + e * dn->nb[2], wd.data(), K1 * F);
        std::vector<double> h((size_t) F);
        for (int64_t f = 0; f < F; ++f) {
            double a = 0.0;
            for (int64_t k = 0; k < K1; ++k) { a += (double) wu[f * K1 + k] * x[k]; }
            // the pool's clamped ReLU^2 is the soft clamp (tanh(a / c) * c)^2
            const double v = a > 0.0 ? std::tanh(a / clamp) * clamp : 0.0;
            h[f] = v * v;
        }
        for (int64_t m = 0; m < K1; ++m) {
            double a = 0.0;
            for (int64_t f = 0; f < F; ++f) { a += (double) wd[m * F + f] * h[f]; }
            out[m] = a;
        }
    }
};

static void pool_run(llama_moe_og_cpu_pool & pool, const pool_layer & L, const std::vector<float> & x, int n_tok,
                     const int * counts, ggml_moe_og_cs_slot & slot, uint64_t seq) {
    std::memset(&slot, 0, sizeof(slot));
    slot.seq      = seq;
    slot.n_tokens = n_tok;
    slot.n_embd   = (int32_t) L.K1;
    std::memcpy(slot.x, x.data(), (size_t) n_tok * (size_t) L.K1 * sizeof(float));
    llama_moe_og_cs_job job;
    job.seq      = seq;
    job.layer    = 0;
    job.n_exp    = (int32_t) L.E;
    job.n_tokens = n_tok;
    job.slot     = &slot;
    int nr = 0;
    for (int e = 0; e < (int) L.E; ++e) {
        job.expert[e] = e;
        job.first[e]  = nr;
        for (int c = 0; c < counts[e]; ++c) { job.tok_of[nr++] = c % n_tok; }
    }
    job.first[L.E] = nr;
    job.n_route    = nr;
    slot.n_route   = nr;
    pool.submit(job);
    while (ggml_moe_og_load_acq(&slot.done) < seq) {
        std::this_thread::yield();
    }
}

static void test_pool_sparse_down() {
    const float clamp = 16.0f;
    pool_layer L;
    const int n_tok = 4;
    const int counts[4] = { 1, 3, 4, 2 };
    std::vector<float> x((size_t) n_tok * L.K1);
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> pos(0.1f, 1.0f);
    for (auto & v : x) { v = pos(rng); }

    set_env("GGML_MOE_CPU_SPLIT_THREADS", "4");
    set_env("GGML_MOE_CPU_SPLIT_SPIN_US", "1000");
    std::unique_ptr<ggml_moe_og_cs_slot> slot_a(new ggml_moe_og_cs_slot());
    std::unique_ptr<ggml_moe_og_cs_slot> slot_b(new ggml_moe_og_cs_slot());

    set_env("LLAMA_CPU_MOE_SPARSE_DOWN", "0");
    llama_moe_og_cpu_pool pa;
    EXPECT(pa.register_layer(0, L.up, L.dn, clamp), "register dense pool");
    if (!pa.start_and_probe(false)) {
        std::printf("    (pool did not start on this CPU, skipped)\n");
        return;
    }
    pool_run(pa, L, x, n_tok, counts, *slot_a, 1);

    set_env("LLAMA_CPU_MOE_SPARSE_DOWN", "1");
    llama_moe_og_cpu_pool pb;
    EXPECT(pb.register_layer(0, L.up, L.dn, clamp), "register sparse pool");
    EXPECT(pb.start_and_probe(false), "sparse pool start");
    uint64_t views = 0, n_sp = 0, n_dn = 0;
    pool_run(pb, L, x, n_tok, counts, *slot_b, 1);
    pool_run(pb, L, x, n_tok, counts, *slot_b, 2);
    for (int i = 0; i < 5000; ++i) {
        pb.sparse_down_stats(views, n_sp, n_dn);
        if (views >= (uint64_t) L.E) { break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT(views == (uint64_t) L.E, "plane views built: %llu of %lld", (unsigned long long) views, (long long) L.E);
    EXPECT(n_sp == 0 && n_dn == 0, "no sparse decision before views are ready");
    pool_run(pb, L, x, n_tok, counts, *slot_b, 3);
    pb.sparse_down_stats(views, n_sp, n_dn);
    EXPECT(n_sp == (uint64_t) L.n_sparse && n_dn == (uint64_t) (L.E - L.n_sparse),
           "sparse chunks %llu dense chunks %llu", (unsigned long long) n_sp, (unsigned long long) n_dn);

    // dense-fallback experts must match the plain pool bit for bit, sparse ones must be at least as close to FP64
    double err_a = 0.0, err_b = 0.0, ref_n = 0.0;
    std::vector<double> ref((size_t) L.K1);
    int route = 0;
    for (int e = 0; e < (int) L.E; ++e) {
        for (int c = 0; c < counts[e]; ++c, ++route) {
            const float * oa = slot_a->out + (size_t) route * L.K1;
            const float * ob = slot_b->out + (size_t) route * L.K1;
            if (e >= L.n_sparse) {
                EXPECT(count_mismatch(oa, ob, (size_t) L.K1) == 0, "dense fallback expert %d route %d differs", e, route);
                continue;
            }
            L.reference(e, x.data() + (size_t) (c % n_tok) * L.K1, clamp, ref.data());
            for (int64_t m = 0; m < L.K1; ++m) {
                err_a += (oa[m] - ref[m]) * (oa[m] - ref[m]);
                err_b += (ob[m] - ref[m]) * (ob[m] - ref[m]);
                ref_n += ref[m] * ref[m];
            }
        }
    }
    err_a = std::sqrt(err_a / ref_n);
    err_b = std::sqrt(err_b / ref_n);
    std::printf("    sparse experts vs FP64: row-major q8_0 rel err %.3g, plane-sparse FP32 rel err %.3g\n", err_a, err_b);
    EXPECT(ref_n > 0.0, "reference is all zero");
    // the reference shares the up-input quantization, so only the row-major path's Q8_0 h remains
    EXPECT(err_b < 1e-4 && err_b * 10.0 < err_a, "plane-sparse error %.3g (row-major %.3g)", err_b, err_a);
}

// --------------------------------------------------------------------------------------------- bench

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void bench() {
    const llama_moe_cs_isa isa = llama_moe_cs_isa_select(nullptr);
    const int64_t K = 4096, n_out = 768;
    const int E = 64; // 64 experts x 1.6 MiB per layout -> well beyond L3, so weights stream from RAM
    std::mt19937 rng(42);
    std::printf("\nbench: isa=%s, down expert K=%lld -> M=%lld (MXFP4, Q4_0), %d experts cycled (cold RAM), 1 thread\n",
                llama_moe_cs_isa_label(isa), (long long) K, (long long) n_out, E);
    for (bool q4 : { false, true }) {
        const size_t row_bytes = (size_t) (K / 32) * (q4 ? 18 : 17);
        std::vector<std::vector<uint8_t>> rows(E), views(E);
        for (int e = 0; e < E; ++e) {
            rows[e] = make_expert(q4, n_out, K, rng, false);
            views[e].resize(rows[e].size());
            if (q4) {
                llama_moe_cs_plane_view_build_q4_0(isa, (const char *) rows[e].data(), row_bytes, n_out, K, views[e].data());
            } else {
                llama_moe_cs_plane_view_build_mxfp4(isa, (const char *) rows[e].data(), row_bytes, n_out, K, views[e].data());
            }
        }
        {
            const double t0 = now_us();
            for (int e = 0; e < E; ++e) {
                std::vector<uint8_t> tmp(views[e].size());
                if (q4) {
                    llama_moe_cs_plane_view_build_q4_0(isa, (const char *) rows[e].data(), row_bytes, n_out, K, tmp.data());
                } else {
                    llama_moe_cs_plane_view_build_mxfp4(isa, (const char *) rows[e].data(), row_bytes, n_out, K, tmp.data());
                }
            }
            std::printf("  %s plane view build: %.1f us/expert\n", q4 ? "Q4_0 " : "MXFP4", (now_us() - t0) / E);
        }
        for (int nt : { 1, 2, 4, 8 }) {
            for (double sp : { 0.0, 0.5, 0.85, 0.9, 1.0 }) {
                std::vector<float> h((size_t) nt * K);
                fill_act(h.data(), (int64_t) h.size(), sp, rng);
                const float * hp[8];
                for (int t = 0; t < nt; ++t) { hp[t] = h.data() + (size_t) t * K; }
                std::vector<float> out((size_t) nt * n_out);
                float * op[8];
                for (int t = 0; t < nt; ++t) { op[t] = out.data() + (size_t) t * n_out; }
                std::vector<uint16_t> pairs((size_t) K / 2);
                std::vector<int8_t> q((size_t) nt * K);
                std::vector<float> d((size_t) nt * (K / 32));
                const int8_t * qp[8];
                const float * dp[8];
                for (int t = 0; t < nt; ++t) { qp[t] = q.data() + (size_t) t * K; dp[t] = d.data() + (size_t) t * (K / 32); }

                const int iters = 3 * E;
                double t_row = -1.0;
                if (!q4) {
                    const double t0 = now_us();
                    for (int it = 0; it < iters; ++it) {
                        for (int t = 0; t < nt; ++t) {
                            llama_moe_cs_quant_q8_0(isa, hp[t], q.data() + (size_t) t * K, d.data() + (size_t) t * (K / 32), K);
                        }
                        llama_moe_cs_dot_mxfp4(isa, (const char *) rows[it % E].data(), row_bytes, 0, n_out, K, nt, qp, dp,
                                               llama_moe_cs_e8m0_half_lut(), op, true);
                    }
                    t_row = (now_us() - t0) / iters;
                }
                int np = 0;
                const double t1 = now_us();
                for (int it = 0; it < iters; ++it) {
                    np = llama_moe_cs_scan_active_pairs(isa, nt, hp, K, pairs.data());
                    if (q4) {
                        llama_moe_cs_dot_q4_0_sparse_planes(isa, views[it % E].data(), n_out, 0, n_out, nt, hp, pairs.data(), np, op);
                    } else {
                        llama_moe_cs_dot_mxfp4_sparse_planes(isa, views[it % E].data(), n_out, 0, n_out, nt, hp, pairs.data(), np,
                                                             llama_moe_cs_e8m0_half_lut(), op);
                    }
                }
                const double t_sp = (now_us() - t1) / iters;
                if (q4) {
                    std::printf("  Q4_0  nt=%d sparsity=%3.0f%% active pairs=%4d/%lld  plane-sparse %8.1f us\n",
                                nt, sp * 100, np, (long long) K / 2, t_sp);
                } else {
                    std::printf("  MXFP4 nt=%d sparsity=%3.0f%% active pairs=%4d/%lld  row-major(q8_0+skip) %8.1f us  plane-sparse %8.1f us  speedup %.2fx\n",
                                nt, sp * 100, np, (long long) K / 2, t_row, t_sp, t_row / t_sp);
                }
            }
        }
    }
}

int main(int argc, char ** argv) {
    const bool do_bench = argc > 1 && std::string(argv[1]) == "--bench";
    std::printf("test-moe-sparse-down-cpu: ISAs:");
    for (auto isa : available_isas()) { std::printf(" %s", llama_moe_cs_isa_label(isa)); }
    std::printf("\n");

    auto section = [](const char * name, void (*fn)()) {
        const int before = g_fail;
        fn();
        std::printf("  %-55s %s\n", name, g_fail == before ? "ok" : "FAIL");
    };
    section("plane view build/unpack roundtrip", test_plane_view_roundtrip);
    section("active pair scan", test_scan_pairs);
    section("sparse planes MXFP4/Q4_0 vs dense reference", test_sparse_planes);
    section("row-major MXFP4 skip_zero", test_rowmajor_mxfp4);
    section("row-major AIF25_V3 / _128 skip_zero + zero-span prep", test_rowmajor_aif25);
    section("row-major Q4_K skip_zero", [] { test_rowmajor_k256(false); });
    section("row-major IQ4_XS skip_zero", [] { test_rowmajor_k256(true); });
    section("CPU split pool: lazy plane views + sparse down", test_pool_sparse_down);

    if (do_bench) {
        bench();
    }
    std::printf("%s (%d failures)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
    return g_fail ? 1 : 0;
}
