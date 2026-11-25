// occupancy-scaled draft counts (common/speculative-occdraft.h): threshold, per-draft cut, equal / ragged lengths
#include "speculative-occdraft.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
    common_spec_occdraft_params p; // theta 0.4, floor 0.05, min 2
    CHECK(std::fabs(p.threshold(4, 4) - 0.4) < 1e-12);
    CHECK(std::fabs(p.threshold(2, 4) - 0.2) < 1e-12);
    CHECK(std::fabs(p.threshold(0, 4) - 0.05) < 1e-12);   // floor
    CHECK(std::fabs(p.threshold(1, 64) - 0.05) < 1e-12);

    // cumulative 0.9, 0.81, 0.405, 0.2025: at thr 0.4 keep 3 (0.405 > 0.4), at 0.5 keep 2 (min 2 even though 0.405 < 0.5)
    const std::vector<double> q = { 0.9, 0.9, 0.5, 0.5 };
    CHECK(common_spec_occdraft_keep(q, 0.4, 2) == 3);
    CHECK(common_spec_occdraft_keep(q, 0.5, 2) == 2);
    CHECK(common_spec_occdraft_keep(q, 0.1, 2) == 4);
    // the minimum holds even when the first token is already below the bar
    CHECK(common_spec_occdraft_keep({ 0.1, 0.1, 0.1 }, 0.4, 2) == 2);
    CHECK(common_spec_occdraft_keep({ 0.1 }, 0.4, 2) == 1);       // a 1-token draft stays 1
    CHECK(common_spec_occdraft_keep({ 0.9, -1.0, 0.1 }, 0.4, 2) == 3); // a row without q: kept whole
    CHECK(common_spec_occdraft_keep({}, 0.4, 2) == 0);

    // equal: every drafting seq at the longest kept length (bounded by its own draft); 0 = not drafting stays 0
    const std::vector<int32_t> len  = { 4, 4, 0, 3 };
    const std::vector<int32_t> keep = { 2, 3, 0, 2 };
    auto e = common_spec_occdraft_lengths(p, len, keep);
    CHECK((e == std::vector<int32_t>{ 3, 3, 0, 3 }));
    p.ragged = true;
    auto r = common_spec_occdraft_lengths(p, len, keep);
    CHECK((r == std::vector<int32_t>{ 2, 3, 0, 2 }));

    if (g_fail) {
        std::fprintf(stderr, "test-spec-occdraft: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test-spec-occdraft: OK\n");
    return 0;
}
