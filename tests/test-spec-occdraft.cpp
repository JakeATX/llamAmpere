// occupancy-scaled draft counts (common/speculative-occdraft.h): threshold, pre-draw cut, equal / ragged lengths, and a
// Monte-Carlo check that the cut plus the min(1, p/q) verify leaves the output distribution exact
#include "speculative-occdraft.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static void test_rule() {
    common_spec_occdraft_params p; // theta 0.4, floor 0.05, min 2
    CHECK(std::fabs(p.threshold(4, 4) - 0.4) < 1e-12);
    CHECK(std::fabs(p.threshold(2, 4) - 0.2) < 1e-12);
    CHECK(std::fabs(p.threshold(0, 4) - 0.05) < 1e-12);   // floor
    CHECK(std::fabs(p.threshold(1, 64) - 0.05) < 1e-12);

    // drawn q 0.9 0.9 0.5 0.5, row qmax 0.9 0.9 0.6 0.9. Pre-draw values: i2 = 0.81 x 0.6 = 0.486, i3 = 0.405 x 0.9 = 0.3645
    const std::vector<double> q    = { 0.9, 0.9, 0.5, 0.5 };
    const std::vector<double> qmax = { 0.9, 0.9, 0.6, 0.9 };
    CHECK(common_spec_occdraft_keep(q, qmax, 0.4, 2) == 3);  // 0.486 > 0.4, 0.3645 <= 0.4
    CHECK(common_spec_occdraft_keep(q, qmax, 0.3, 2) == 4);
    CHECK(common_spec_occdraft_keep(q, qmax, 0.5, 2) == 2);  // min 2 although 0.486 <= 0.5
    // the decision on i does not read q[i]: changing only the last drawn q changes nothing
    std::vector<double> q2 = q; q2[3] = 0.01;
    CHECK(common_spec_occdraft_keep(q2, qmax, 0.3, 2) == 4);
    std::vector<double> q3 = q; q3[2] = 0.01;                // ... but it moves the decision on i + 1
    CHECK(common_spec_occdraft_keep(q3, qmax, 0.3, 2) == 3);
    // the minimum holds even when the first rows are below the bar
    CHECK(common_spec_occdraft_keep({ 0.1, 0.1, 0.1 }, { 0.2, 0.2, 0.2 }, 0.4, 2) == 2);
    CHECK(common_spec_occdraft_keep({ 0.1 }, { 0.1 }, 0.4, 2) == 1);                   // a 1-token draft stays 1
    CHECK(common_spec_occdraft_keep({ 0.9, -1.0, 0.1 }, { 0.9, 0.9, 0.9 }, 0.4, 2) == 3); // a row without q: kept whole
    CHECK(common_spec_occdraft_keep({ 0.9, 0.9 }, { 0.9 }, 0.4, 0) == 2);              // size mismatch: kept whole
    CHECK(common_spec_occdraft_keep({}, {}, 0.4, 2) == 0);

    // equal: every drafting seq at the longest kept length (bounded by its own draft); 0 = not drafting stays 0
    const std::vector<int32_t> len  = { 4, 4, 0, 3 };
    const std::vector<int32_t> keep = { 2, 3, 0, 2 };
    CHECK((common_spec_occdraft_lengths(p, len, keep) == std::vector<int32_t>{ 3, 3, 0, 3 }));
    p.ragged = true;
    CHECK((common_spec_occdraft_lengths(p, len, keep) == std::vector<int32_t>{ 2, 3, 0, 2 }));
}

// Two positions, the same toy target p and drafter q at both (independent tokens, so the exact output is p x p).
// One round: draft x0, x1 ~ q; keep by the rule; verify kept tokens with min(1, p/q), residual norm(max(0, p - q)) on a
// reject, and a fresh draw from p at the first position past the kept draft. Returns the joint of the first 2 outputs.
// pre_draw = false emulates a rule that looks at the drawn token's own q (the stop rev1 had): it must show a bias.
static std::vector<double> mc_joint(bool pre_draw, double thr, int n_iter, uint64_t seed) {
    const double P[2] = { 0.5, 0.5 };
    const double Q[2] = { 0.9, 0.1 };
    double R[2] = { std::max(0.0, P[0] - Q[0]), std::max(0.0, P[1] - Q[1]) };
    const double rz = R[0] + R[1];
    R[0] /= rz; R[1] /= rz;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    auto draw = [&](const double * d) { return uni(rng) < d[0] ? 0 : 1; };
    std::vector<double> joint(4, 0.0);
    for (int it = 0; it < n_iter; ++it) {
        const int x[2] = { draw(Q), draw(Q) };
        int32_t keep;
        if (pre_draw) {
            keep = common_spec_occdraft_keep({ Q[x[0]], Q[x[1]] }, { 0.9, 0.9 }, thr, 1);
        } else {
            keep = 1 + (Q[x[0]] * Q[x[1]] > thr ? 1 : 0);
        }
        int out[2];
        int n_out = 0;
        for (int i = 0; i < keep && n_out < 2; ++i) {
            if (uni(rng) < std::min(1.0, P[x[i]] / Q[x[i]])) {
                out[n_out++] = x[i];
            } else {
                out[n_out++] = draw(R);
                break; // a reject ends the round
            }
        }
        // the next tokens come from the target (a later round with no draft is the same as a draw from p here)
        while (n_out < 2) {
            out[n_out++] = draw(P);
        }
        joint[out[0] * 2 + out[1]] += 1.0;
    }
    for (auto & v : joint) {
        v /= n_iter;
    }
    return joint;
}

static void test_exact_mc() {
    const int n = 400000; // sd of a cell ~ 0.0007
    double dev_pre = 0.0, dev_post = 0.0;
    for (double thr : { 0.4, 0.05 }) {
        const auto jp = mc_joint(true, thr, n, 1234);
        for (double v : jp) {
            dev_pre = std::max(dev_pre, std::fabs(v - 0.25));
        }
    }
    const auto jq = mc_joint(false, 0.4, n, 1234);
    for (double v : jq) {
        dev_post = std::max(dev_post, std::fabs(v - 0.25));
    }
    std::printf("mc: max |joint - 0.25| pre-draw rule %.4f, drawn-token rule %.4f\n", dev_pre, dev_post);
    CHECK(dev_pre < 0.005);   // exact within MC error
    CHECK(dev_post > 0.02);   // the test has power: the biased rule is caught
}

int main() {
    test_rule();
    test_exact_mc();
    if (g_fail) {
        std::fprintf(stderr, "test-spec-occdraft: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test-spec-occdraft: OK\n");
    return 0;
}
