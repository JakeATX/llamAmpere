#pragma once

// LLAMA_SPEC_VGRAPH_WIDE=2, models with experts: are kept verify graphs for 16, 24 and 32 rows worth having? The server
// feeds the decode time of every such check: n_trial with building as before (off) and n_trial with kept graphs (on), in
// turns of n_turn, so that a prompt that gets longer or another text meets both alike. The first check of each width in each arm is left out (first build). Times are compared width by width, without
// the slowest one of each, so a different mix of widths in the two arms does not count. Kept graphs stay only if they
// save at least 1 / min_saving_div of the time; the answer is final for the life of the context.
// The two numbers come from one run of one model that gains (saving 0.14 or more) and one that does not (0.06 or less).

#include <algorithm>
#include <cstdint>

struct common_spec_wide_cost {
    static constexpr int n_trial        = 64;
    static constexpr int n_turn         = 16;
    static constexpr int min_saving_div = 10;

    enum phase_t { INACTIVE, TRIAL_OFF, TRIAL_ON, KEPT, DROPPED };

    struct bucket {
        int     n     = 0;
        int64_t sum   = 0;
        int64_t max   = 0;
        bool    first = true;
    };

    phase_t phase  = INACTIVE;
    int     n_seen = 0; // both arms
    double  saving = 0.0;
    bucket  b[2][3]; // [off, on][16, 24, 32 rows]

    void start() {
        *this = common_spec_wide_cost();
        phase = TRIAL_OFF;
    }

    // should the context keep wide graphs now?
    bool wide_on() const {
        return phase == TRIAL_ON || phase == KEPT;
    }

    // one check of `rows` rows that took `us`; true when this observation ends the trial
    bool observe(int rows, int64_t us) {
        if ((phase != TRIAL_OFF && phase != TRIAL_ON) || us <= 0 || (rows != 16 && rows != 24 && rows != 32)) {
            return false;
        }
        bucket & c = b[phase == TRIAL_ON][rows/8 - 2];
        if (c.first) {
            c.first = false;
            return false;
        }
        c.n   += 1;
        c.sum += us;
        c.max  = std::max(c.max, us);
        if (++n_seen < 2*n_trial) {
            phase = (n_seen/n_turn) % 2 == 0 ? TRIAL_OFF : TRIAL_ON;
            return false;
        }
        double num = 0.0;
        double den = 0.0;
        for (int w = 0; w < 3; ++w) {
            const bucket & off = b[0][w];
            const bucket & on  = b[1][w];
            if (off.n < 2 || on.n < 2) {
                continue;
            }
            const double m_off = (double) (off.sum - off.max) / (off.n - 1);
            const double m_on  = (double) (on.sum  - on.max)  / (on.n  - 1);
            num += on.n*(m_off - m_on);
            den += on.n*m_off;
        }
        saving = den > 0.0 ? num/den : 0.0;
        phase  = saving*min_saving_div >= 1.0 ? KEPT : DROPPED;
        return true;
    }
};
