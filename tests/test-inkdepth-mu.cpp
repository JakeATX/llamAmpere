// asserts must stay live in Release builds: undefine NDEBUG before <cassert>
#undef NDEBUG

// LLAMA_INKDEPTH_MU: a controller that times a shared round of 2x the wall time with share 0.5 must learn and pick
// exactly what a single-sequence controller learns and picks from the 1x round (pure CPU, no model)
#include "speculative-inkdepth.h"

#include <cassert>
#include <cstdio>
#include <random>

static void run(common_inkdepth & a, common_inkdepth & b, int rounds, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uq(0.05f, 0.99f);
    std::uniform_int_distribution<int> ud(2000, 9000), ur(20000, 60000), ua(0, 7);
    int64_t ta = 1000000, tb = 1000000;
    b.share = 0.5f;
    for (int r = 0; r < rounds; ++r) {
        a.begin_round(ta);
        b.begin_round(tb);
        const int wa = a.pick_walk(), wb = b.pick_walk();
        assert(wa == wb);
        const int64_t d = ud(rng);
        ta += d;
        tb += 2*d;
        float q[common_inkdepth::MAXD] = {};
        for (int k = 1; k < common_inkdepth::MAXD; ++k) {
            q[k] = uq(rng);
        }
        const int ctx = 20000 + 1000*r;
        const int na = a.choose(ctx, wa, q, 1, ta);
        const int nb = b.choose(ctx, wb, q, 1, tb);
        assert(na == nb);
        const int acc = std::min(na, ua(rng));
        a.accept(na, acc);
        b.accept(nb, acc);
        const int64_t v = ur(rng);
        ta += v;
        tb += 2*v;
    }
    for (int bk = 0; bk < common_inkdepth::NB; ++bk) {
        assert(a.nscale[bk] == b.nscale[bk]);
        for (int n = 0; n < common_inkdepth::MAXD; ++n) {
            assert(a.nrest[bk][n] == b.nrest[bk][n]);
            assert(std::fabs(a.rest[bk][n] - b.rest[bk][n]) <= 1e-3f*(1.0f + std::fabs(a.rest[bk][n])));
        }
    }
    assert(a.rounds == b.rounds && a.walk == b.walk);
}

int main() {
    if (common_inkdepth::cfg().sweep || !common_inkdepth::cfg().trace.empty()) {
        printf("test-inkdepth-mu: skipped (LLAMA_INKDEPTH_SWEEP / _TRACE set)\n");
        return 0;
    }
    {
        common_inkdepth c;
        assert(c.share == 1.0f); // the single-sequence timing is the default
    }
    for (uint32_t seed = 1; seed <= 4; ++seed) {
        common_inkdepth a, b;
        run(a, b, 400, seed);
    }
    printf("test-inkdepth-mu: OK\n");
    return 0;
}
