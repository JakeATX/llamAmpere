// [MOESMALL] CPU checks of the two order arguments behind GGML_CUDA_TOPK_REDUX and GGML_CUDA_MOE_REDUCE_PAR (no GPU):
//  1. TOPK_REDUX: argmax by (max ordered-uint key, then min expert id among the lanes holding it) picks the same expert as
//     topk_moe_row's 5-step xor butterfly ('>' on the score, lower expert id on equal scores), for full top-k selections
//     over 512 experts with ties, +0 / -0, -INFINITY and -FLT_MAX in the scores.
//  2. MOE_REDUCE_PAR: the 16-entry tree of k_moe_reduce_par over 0.0f + product gives the bits of reduce_rows_f32 with a
//     32-thread block (per-thread sum_temp loop, block_reduce = xor butterfly, lane 0's value) for K = 2..16, -0 included.
// The key and the tree below are copies of the device code (topk-moe-device.cuh, moe-reduce-par.cu).
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>

static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float    u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

static uint32_t redux_key(float v) {
    const uint32_t u = v == 0.0f ? 0u : f2u(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct cand { float s; float v; int e; };

// 32 lane candidates -> winner, the butterfly way (every lane ends equal; take lane 0)
static cand butterfly(std::vector<cand> c) {
    for (int mask = 16; mask > 0; mask /= 2) {
        std::vector<cand> n = c;
        for (int l = 0; l < 32; ++l) {
            const cand & o = c[l ^ mask];
            if (o.s > c[l].s || (o.s == c[l].s && o.e < c[l].e)) {
                n[l] = o;
            }
        }
        c = n;
    }
    return c[0];
}

static cand redux(const std::vector<cand> & c) {
    uint32_t kmax = 0;
    for (const auto & x : c) kmax = std::max(kmax, redux_key(x.s));
    uint32_t win = 0xFFFFFFFFu;
    for (const auto & x : c) if (redux_key(x.s) == kmax) win = std::min(win, (uint32_t) x.e);
    const cand & w = c[win & 31];
    return { w.s, w.v, (int) win };
}

// one full top-k selection the way topk_moe_row does it (with bias: selection s, value v), per-lane local scan included
static std::vector<int> select(const std::vector<float> & s0, int n_used, bool use_redux) {
    const int E = (int) s0.size(), ept = E / 32;
    std::vector<float> s = s0;
    for (float & score : s) {
        if (std::isnan(score)) {
            score = -FLT_MAX;
        }
    }
    std::vector<int> out;
    for (int k = 0; k < n_used; ++k) {
        std::vector<cand> c(32);
        for (int l = 0; l < 32; ++l) {
            float ms = s[l]; int me = l;
            for (int i = 1; i < ept; ++i) {
                const int e = l + i*32;
                if (s[e] > ms) { ms = s[e]; me = e; }
            }
            c[l] = { ms, ms, me };
        }
        const cand w = use_redux ? redux(c) : butterfly(c);
        out.push_back(w.e);
        s[w.e] = -INFINITY;
    }
    return out;
}

// reduce_rows_f32 with blockDim 32 on one row of K values: lane 0's result
static float reduce_rows32(const std::vector<float> & row) {
    const int K = (int) row.size();
    float lane[32];
    for (int col = 0; col < 32; ++col) {
        float sum_temp[8] = {0};
        for (int i = col; i < K;) {
            float temp[8];
            for (int j = 0; j < 8; ++j) { temp[j] = i < K ? row[i] : 0.0f; i += 32; }
            for (int j = 0; j < 8; ++j) sum_temp[j] += temp[j];
        }
        float sum = 0.0f;
        for (int j = 0; j < 8; ++j) sum += sum_temp[j];
        lane[col] = sum;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float n[32];
        for (int l = 0; l < 32; ++l) n[l] = lane[l] + lane[l ^ off];
        std::memcpy(lane, n, sizeof(lane));
    }
    return lane[0];
}

static float tree16(const std::vector<float> & row) {
    float r[16];
    for (int k = 0; k < 16; ++k) r[k] = k < (int) row.size() ? 0.0f + row[k] : 0.0f;
    for (int off = 8; off > 0; off >>= 1) for (int l = 0; l < off; ++l) r[l] = r[l] + r[l + off];
    return r[0];
}

int main() {
    std::mt19937 rng(1219);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> pick(0, 9);
    int fails = 0, n_sel = 0, n_red = 0;

    // 1. selections: random, heavy ties (scores from a tiny grid), signed zeros, -inf / -FLT_MAX
    for (int it = 0; it < 4000; ++it) {
        const int E = (it % 2) ? 512 : 256;
        std::vector<float> s(E);
        for (int e = 0; e < E; ++e) {
            const int mode = it % 4;
            float v = nd(rng);
            if (mode == 1) v = (float) (pick(rng) - 5) * 0.25f;           // ties
            if (mode == 2) v = pick(rng) < 5 ? (pick(rng) < 5 ? 0.0f : -0.0f) : (float) (pick(rng) - 5); // +-0 ties
            if (mode == 3) { const int p = pick(rng); v = p == 0 ? -INFINITY : p == 1 ? -FLT_MAX : (p == 2 ? -0.0f : v); }
            s[e] = v;
        }
        const int n_used = 1 + it % 32;
        if (select(s, n_used, false) != select(s, n_used, true)) {
            if (fails < 5) printf("FAIL selection it %d E %d k %d\n", it, E, n_used);
            ++fails;
        }
        ++n_sel;
    }
    // Force the exceptional values to win, including the baseline's repeated id after all scores become -inf.
    std::vector<float> edge(512, -INFINITY);
    edge[1] = NAN;
    edge[33] = -FLT_MAX;
    edge[32] = -0.0f;
    edge[63] = 0.0f;
    edge[511] = INFINITY;
    const std::vector<int> expected = { 511, 32, 63, 1, 33, 0, 0 };
    for (bool use_redux : {false, true}) {
        if (select(edge, (int) expected.size(), use_redux) != expected) {
            printf("FAIL exceptional scores (redux=%d)\n", use_redux);
            ++fails;
        }
        ++n_sel;
    }
    // key order check on a value ladder
    const float ladder[] = { -INFINITY, -FLT_MAX, -1.0f, -FLT_MIN, -u2f(1), -0.0f, 0.0f, u2f(1), FLT_MIN, 1.0f, FLT_MAX, INFINITY };
    for (float a : ladder) for (float b : ladder) {
        const bool gt_f = a > b, gt_k = redux_key(a) > redux_key(b);
        const bool eq_f = a == b, eq_k = redux_key(a) == redux_key(b);
        if (gt_f != gt_k || eq_f != eq_k) { printf("FAIL key order %g %g\n", a, b); ++fails; }
    }

    // 2. expert sum order
    for (int it = 0; it < 200000; ++it) {
        const int K = 2 + it % 15;
        std::vector<float> row(K);
        for (int k = 0; k < K; ++k) {
            const float h = nd(rng), c = (pick(rng) < 3) ? nd(rng) : 0.0f;
            float w = pick(rng) == 0 ? 0.0f : std::fabs(nd(rng)) * 0.3f;
            if (it % 5 == 0) w = 0.0f;                      // all-zero rows: -0 products everywhere
            const float s = h + c;
            const float p = s * w;
            row[k] = p;
        }
        const float a = reduce_rows32(row), b = tree16(row);
        if (f2u(a) != f2u(b)) {
            if (fails < 10) printf("FAIL sum K %d: %a vs %a\n", K, a, b);
            ++fails;
        }
        ++n_red;
    }
    printf("test-moe-small-cpu: %d selections, %d sums, %d failures -> %s\n", n_sel, n_red, fails, fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
