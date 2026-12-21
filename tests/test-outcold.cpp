// [OUTCOLD] CPU reference checks for the usage-ranked hot/cold AI8H head (GGML_CUDA_OUTCOLD, default off). Pure, no model.
//   1. packed layout: every (row, k) of a 16 x 32 group is owned by exactly one (lane, register, half)
//   2. encode -> decode round trip (4-bit and 2-bit): levels in range, reported eden / |w_hat| match the decoded tile
//   3. AI8H row permutation is a lossless byte shuffle (row dots bit-equal, slab dot parity)
//   4. block-max k-th bound never exceeds the true k-th largest (random, ties, few blocks)
//   5. end-to-end reference forward on synthetic heads (cold tokens planted into the top-k): the top-k ids and values equal
//      the exact full head, every token above the mass threshold is exact, and margin violations are counted
// Optional arg: number of random columns per case (default 48, rounded down to a multiple of 8).

#include "ggml-cuda/outcold-ref.h"

#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++g_fail; \
    } \
} while (0)

struct head {
    int64_t K = 0, M = 0;
    std::vector<uint8_t> q;   // AI8H [M, K]
    std::vector<float>   wr;  // rotated dequantized rows [M][K] (exact AI8H values)
};

static head make_head(int64_t K, int64_t M, std::mt19937 & rng) {
    head h;
    h.K = K; h.M = M;
    h.q.resize((size_t) (M / 16) * ai8h_slab_nbytes(K));
    h.wr.resize((size_t) M * (size_t) K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.2f, 2.0f);
    std::vector<float> w((size_t) 16 * (size_t) K);
    for (int64_t s = 0; s < M / 16; ++s) {
        for (int r = 0; r < 16; ++r) {
            const float rs = 0.02f * ud(rng);
            for (int64_t k = 0; k < K; ++k) {
                float v = nd(rng) * rs;
                if ((k % 97) == (r % 7)) v *= 6.0f; // outlier columns
                w[(size_t) r * (size_t) K + (size_t) k] = v;
            }
        }
        if (s == 3) {
            std::fill(w.begin() + 5 * K, w.begin() + 6 * K, 0.0f); // one all-zero row
        }
        uint8_t * slab = h.q.data() + (size_t) s * ai8h_slab_nbytes(K);
        const bool ok = ai8h_quantize_slab_f32(w.data(), K, slab);
        CHECK(ok, "ai8h_quantize_slab_f32 K=%lld", (long long) K);
        ai8h_dequantize_slab_rotated(slab, K, h.wr.data() + (size_t) s * 16 * (size_t) K);
    }
    return h;
}

static void test_layout() {
    for (int bits : { 4, 2 }) {
        int seen[16][32] = {};
        for (int lane = 0; lane < 32; ++lane) {
            for (int r = 0; r < 8; ++r) {
                for (int hh = 0; hh < 2; ++hh) {
                    int row, k;
                    oc_lane_pos(lane, r, hh, row, k);
                    CHECK(row >= 0 && row < 16 && k >= 0 && k < 32, "lane_pos out of range");
                    seen[row][k]++;
                }
            }
        }
        int bad = 0;
        for (auto & rr : seen) for (int v : rr) bad += v != 1;
        CHECK(bad == 0, "layout bits=%d: %d positions not owned exactly once", bits, bad);
    }
    printf("[1] layout bijection ok\n");
}

static void test_codec(const head & h) {
    const int64_t K = h.K;
    const int rb = ai4u_rot_size(K);
    for (int bits : { 4, 2 }) {
        std::vector<uint8_t> tile(oc_tile_bytes(bits, K));
        std::vector<float> wh((size_t) 16 * (size_t) K);
        float err[16][2];
        double rel_max = 0.0, rel_sum = 0.0;
        int n = 0;
        for (int64_t s = 0; s < h.M / 16; ++s) {
            const float * w = h.wr.data() + (size_t) s * 16 * (size_t) K;
            oc_encode_tile(bits, w, K, tile.data(), err);
            oc_decode_tile(bits, tile.data(), K, wh.data());
            for (int r = 0; r < 16; ++r) {
                double wn = 0.0, en = 0.0, emax = 0.0;
                for (int64_t c = 0; c < K / rb; ++c) {
                    double ec = 0.0;
                    for (int64_t k = c * rb; k < (c + 1) * rb; ++k) {
                        const size_t i = (size_t) r * (size_t) K + (size_t) k;
                        const double d = (double) w[i] - wh[i];
                        ec += d * d;
                        wn += (double) wh[i] * wh[i];
                    }
                    en += ec;
                    emax = std::max(emax, ec);
                }
                const double eden = std::sqrt(emax / rb);
                CHECK(std::fabs(eden - err[r][0]) <= 1e-5 * eden + 1e-12, "bits=%d eden mismatch %g vs %g", bits, eden, (double) err[r][0]);
                CHECK(std::fabs(std::sqrt(wn) - err[r][1]) <= 1e-5 * std::sqrt(wn) + 1e-12, "bits=%d wnorm mismatch", bits);
                const double w2 = (double) oc_l2(w + (size_t) r * (size_t) K, K);
                if (w2 > 0.0) {
                    const double rel = std::sqrt(en) / w2;
                    rel_max = std::max(rel_max, rel);
                    rel_sum += rel;
                    ++n;
                } else {
                    CHECK(err[r][0] == 0.0f && err[r][1] == 0.0f, "zero row must encode to zero");
                }
            }
        }
        // 4-bit absmax-grid on Gaussian rows: ~10% relative error; 2-bit: ~35-45%
        const double lim = bits == 4 ? 0.16 : 0.55;
        CHECK(rel_max < lim, "bits=%d relative error %.3f above %.2f", bits, rel_max, lim);
        printf("[2] codec K=%lld bits=%d: rel err mean %.4f max %.4f (%.3f bpw)\n", (long long) K, bits, rel_sum / std::max(n, 1),
               rel_max, (double) oc_tile_bytes(bits, K) * 8.0 / (16.0 * (double) K));
    }
}

static void test_permutation(const head & h, std::mt19937 & rng) {
    const int64_t K = h.K, M = h.M;
    std::vector<int32_t> perm((size_t) M);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<uint8_t> p(h.q.size(), 0xAB);
    for (int64_t i = 0; i < M; ++i) oc_ai8h_copy_row(h.q.data(), perm[(size_t) i], p.data(), i, K);
    std::vector<float> x((size_t) K), xr((size_t) K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : x) v = nd(rng);
    ai8h_rotate_vec_f32(K, x.data(), xr.data());
    int neq = 0;
    double dmax = 0.0;
    std::vector<float> y16(16);
    for (int64_t i = 0; i < M; ++i) {
        const float a = oc_ai8h_row_dot(p.data(), i, K, xr.data());
        const float b = oc_ai8h_row_dot(h.q.data(), perm[(size_t) i], K, xr.data());
        neq += a != b;
    }
    for (int64_t s = 0; s < M / 16; ++s) {
        ai8h_vec_dot_slab_rot(K, h.q.data() + (size_t) s * ai8h_slab_nbytes(K), xr.data(), y16.data());
        for (int r = 0; r < 16; ++r) {
            const float a = oc_ai8h_row_dot(h.q.data(), 16 * s + r, K, xr.data());
            dmax = std::max(dmax, (double) std::fabs(a - y16[(size_t) r]) / (std::fabs(y16[(size_t) r]) + 1e-3));
        }
    }
    // the permuted bytes must be a shuffle of the original rows: re-sorting restores the original exactly
    std::vector<int32_t> inv((size_t) M);
    for (int64_t i = 0; i < M; ++i) inv[(size_t) perm[(size_t) i]] = (int32_t) i;
    std::vector<uint8_t> back(h.q.size(), 0xCD);
    for (int64_t i = 0; i < M; ++i) oc_ai8h_copy_row(p.data(), inv[(size_t) i], back.data(), i, K);
    CHECK(neq == 0, "permuted row dots differ on %d rows", neq);
    CHECK(memcmp(back.data(), h.q.data(), h.q.size()) == 0, "permute + inverse permute is not the identity");
    CHECK(dmax < 1e-4, "row dot vs slab dot rel diff %g", dmax);
    printf("[3] permutation K=%lld: lossless, row dot vs slab dot rel diff %.2g\n", (long long) K, dmax);
}

static void test_kth(std::mt19937 & rng) {
    int bad = 0, cases = 0;
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (int64_t n : { 16, 100, 1000, 65536, 70000 }) {
        for (int rep = 0; rep < 6; ++rep) {
            std::vector<float> y((size_t) n);
            for (auto & v : y) v = rep % 2 ? std::round(nd(rng)) : nd(rng); // odd reps: many ties
            std::vector<float> s = y;
            std::sort(s.begin(), s.end(), std::greater<float>());
            for (int k : { 1, 2, 20, 40, 64 }) {
                const float lb = oc_kth_lower_bound(y.data(), n, k);
                ++cases;
                if (k <= n && lb > s[(size_t) (k - 1)]) ++bad;
            }
        }
    }
    CHECK(bad == 0, "k-th lower bound above the true k-th largest in %d / %d cases", bad, cases);
    printf("[4] k-th block-max bound: %d cases, %d violations\n", cases, bad);
}

struct e2e_stats { int64_t cols = 0, cand = 0, overflow = 0, viol = 0, rows = 0, topk_bad = 0, mass_bad = 0, cold_top = 0; double max_z = 0.0; };

// Mirrors outcold-ai8h.cu for one column: hot exact, tau, cold approx with f16 activation, candidates, exact rescoring.
static void e2e_case(const head & h, int bits, int64_t n_hot, int budget, float z, float L, int cmax, int planted,
                     std::mt19937 & rng, e2e_stats & st) {
    const int64_t K = h.K, M = h.M, n_cold = M - n_hot;
    // the head is already "permuted": rows [0, n_hot) hot, rest cold. Encode the cold copy.
    const size_t tb = oc_tile_bytes(bits, K);
    std::vector<uint8_t> cold((size_t) (n_cold / 16) * tb);
    std::vector<float> err((size_t) n_cold * 2), what((size_t) n_cold * (size_t) K);
    for (int64_t t = 0; t < n_cold / 16; ++t) {
        const float * w = h.wr.data() + (size_t) (n_hot + 16 * t) * (size_t) K;
        oc_encode_tile(bits, w, K, cold.data() + (size_t) t * tb, reinterpret_cast<float (*)[2]>(err.data() + (size_t) t * 32));
        oc_decode_tile(bits, cold.data() + (size_t) t * tb, K, what.data() + (size_t) t * 16 * (size_t) K);
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int64_t> pick(n_hot, M - 1);
    std::vector<float> xr((size_t) K), x16((size_t) K), exact((size_t) M), out((size_t) M);
    for (int col = 0; col < 8; ++col) {
        // activation: noise plus a few planted directions of cold rows so cold tokens reach the top-k
        // sigma_x = 8 gives a logit spread of a few nats per sigma, like a real head; a planted row lands at ~3-5 sigma
        const float sx = 8.0f;
        for (auto & v : xr) v = sx * nd(rng);
        for (int p = 0; p < planted; ++p) {
            const int64_t r = pick(rng);
            const float * w = h.wr.data() + (size_t) r * (size_t) K;
            const float wn = oc_l2(w, K);
            if (wn > 0.0f) {
                const float a = sx * (3.0f + 0.6f * (float) p);
                for (int64_t k = 0; k < K; ++k) xr[(size_t) k] += a * w[k] / wn;
            }
        }
        const float xn = oc_l2(xr.data(), K);
        for (int64_t k = 0; k < K; ++k) x16[(size_t) k] = oc_h2f(oc_f2h(xr[(size_t) k]));
        for (int64_t r = 0; r < M; ++r) exact[(size_t) r] = oc_ai8h_row_dot(h.q.data(), r, K, xr.data());
        for (int64_t r = 0; r < n_hot; ++r) out[(size_t) r] = exact[(size_t) r];
        const float tau = oc_tau(out.data(), n_hot, budget, L);
        std::vector<int64_t> cand;
        for (int64_t c = 0; c < n_cold; ++c) {
            double a = 0.0;
            const float * w = what.data() + (size_t) c * (size_t) K;
            for (int64_t k = 0; k < K; ++k) a += (double) w[k] * x16[(size_t) k];
            const float approx = (float) a;
            out[(size_t) (n_hot + c)] = approx;
            const float m = oc_margin(z, err[(size_t) c * 2], err[(size_t) c * 2 + 1], xn);
            const float ex = exact[(size_t) (n_hot + c)];
            const double sig = (double) err[(size_t) c * 2] * xn;
            if (sig > 0.0) st.max_z = std::max(st.max_z, std::fabs((double) approx - ex) / sig);
            st.viol += std::fabs(approx - ex) > m;
            ++st.rows;
            if (approx + m >= tau) cand.push_back(n_hot + c);
        }
        st.cand += (int64_t) cand.size();
        if ((int) cand.size() > cmax) {
            ++st.overflow;
            for (int64_t c = 0; c < n_cold; ++c) out[(size_t) (n_hot + c)] = exact[(size_t) (n_hot + c)];
        } else {
            for (int64_t r : cand) out[(size_t) r] = exact[(size_t) r];
        }
        ++st.cols;
        // checks
        std::vector<int64_t> ie((size_t) M), io((size_t) M);
        std::iota(ie.begin(), ie.end(), 0);
        std::iota(io.begin(), io.end(), 0);
        const int kk = budget > 0 ? budget : 20;
        auto cmp_e = [&](int64_t a, int64_t b) { return exact[(size_t) a] > exact[(size_t) b] || (exact[(size_t) a] == exact[(size_t) b] && a < b); };
        auto cmp_o = [&](int64_t a, int64_t b) { return out[(size_t) a] > out[(size_t) b] || (out[(size_t) a] == out[(size_t) b] && a < b); };
        std::partial_sort(ie.begin(), ie.begin() + kk, ie.end(), cmp_e);
        std::partial_sort(io.begin(), io.begin() + kk, io.end(), cmp_o);
        bool cold_in = false;
        for (int i = 0; i < kk; ++i) cold_in |= ie[(size_t) i] >= n_hot;
        st.cold_top += cold_in;
        if (budget > 0) {
            for (int i = 0; i < kk; ++i) {
                if (ie[(size_t) i] != io[(size_t) i] || exact[(size_t) ie[(size_t) i]] != out[(size_t) io[(size_t) i]]) {
                    ++st.topk_bad;
                    break;
                }
            }
        } else {
            const float thr = oc_lse(exact.data(), M) - L;
            for (int64_t r = 0; r < M; ++r) {
                if (exact[(size_t) r] >= thr && out[(size_t) r] != exact[(size_t) r]) {
                    ++st.mass_bad;
                    break;
                }
            }
        }
    }
}

int main(int argc, char ** argv) {
    const int cols = argc > 1 ? std::max(8, atoi(argv[1])) : 48;
    std::mt19937 rng(1234);
    test_layout();
    for (int64_t K : { 512, 384 }) {
        const head h = make_head(K, 1024, rng);
        test_codec(h);
        test_permutation(h, rng);
    }
    test_kth(rng);

    // [5] end-to-end: K = 512 (rotation chunk 256) and 384 (chunk 128), 4096 hot (64 blocks, so k <= 64 uses the block bound)
    // + 2048 cold rows
    const int64_t n_hot = 4096;
    for (int64_t K : { 512, 384 }) {
        const head h = make_head(K, n_hot + 2048, rng);
        for (int bits : { 4, 2 }) {
            for (int budget : { 1, 20, 64, -1 }) {
                e2e_stats st;
                for (int rep = 0; rep < cols / 8; ++rep) {
                    e2e_case(h, bits, n_hot, budget, 6.0f, 12.0f, 4096, rep % 4, rng, st);
                }
                // overflow fallback path (cmax 2): must stay exact
                e2e_case(h, bits, n_hot, budget, 6.0f, 12.0f, 2, 3, rng, st);
                CHECK(st.topk_bad == 0, "K=%lld bits=%d budget=%d: top-k differs from the exact head in %lld cols", (long long) K, bits,
                      budget, (long long) st.topk_bad);
                CHECK(st.mass_bad == 0, "K=%lld bits=%d budget=%d: a token above the mass threshold is not exact in %lld cols",
                      (long long) K, bits, budget, (long long) st.mass_bad);
                CHECK(st.viol == 0, "K=%lld bits=%d: %lld / %lld rows outside the z=6 margin (max z %.2f)", (long long) K, bits,
                      (long long) st.viol, (long long) st.rows, st.max_z);
                CHECK(st.cold_top > 0, "K=%lld bits=%d budget=%d: no column had a cold token in its top-k (test too easy)",
                      (long long) K, bits, budget);
                printf("[5] e2e K=%lld bits=%d budget=%3d: %lld cols, %.1f cand/col, overflow %lld, cold in top-k %lld cols, "
                       "margin viol %lld / %lld, max |err|/sigma %.2f\n",
                       (long long) K, bits, budget, (long long) st.cols, (double) st.cand / (double) std::max<int64_t>(st.cols, 1),
                       (long long) st.overflow, (long long) st.cold_top, (long long) st.viol, (long long) st.rows, st.max_z);
            }
        }
    }
    if (g_fail) {
        fprintf(stderr, "test-outcold: %d FAILED\n", g_fail);
        return 1;
    }
    printf("test-outcold: all passed\n");
    return 0;
}
