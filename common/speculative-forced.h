#pragma once

// Forced text without a draft model (--spec-grammar-forced): how many tokens a round drafts, and whether it pays.
//
// Users. Only while one user is active. As soon as a second one reads or writes, all rounds are plain ones, and forced text goes
// on when he has left, also in the middle of a reply. With two users the wider passes do not pay on every model, and the rounds
// that look for forced text and then take none cost time too. LLAMA_SPEC_FORCED_USERS=2 allows two. With three or more even
// right guesses do not pay.
//
// Width. The kernels for few rows take 8 rows, one more row makes a pass about twice as slow, so the users share 8 rows: 7
// tokens for one user, 3 for each of two. Short drafts are filled up when there are two. LLAMA_SPEC_FORCED_ROWS sets another
// number of rows (0 = 7 tokens for all).
//
// Gate. Compares with plain rounds in which nothing of this runs: the first N_LEARN rounds are such, and some again every
// N_REFRESH rounds. Rounds with forced text are judged together, N_WINDOW at a time, by the tokens that came out for all users
// and the time they took, with what the round after them took longer than a plain one. When a window saves less than 2 % of its
// time, plain rounds follow, more of them each time. Inside a window a round takes forced text only when the tokens expected
// from it pay. Where not even a round with every token right pays (two users on some MoE models), N_OFF_MAX plain rounds follow
// at once. LLAMA_SPEC_FORCED_GATE=0 turns the gate off, not the limit on users.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

struct common_forced_gate {
    static constexpr int N_MAX     = 7;    // forced tokens of a round, one user
    static constexpr int N_USERS   = 2;    // most that LLAMA_SPEC_FORCED_USERS can allow
    static constexpr int N_LEARN   = 12;   // plain rounds before the first forced one, and at a refresh
    static constexpr int N_WINDOW  = 8;    // forced rounds that are judged together
    static constexpr int N_REFRESH = 512;  // rounds until the plain ones are timed again
    static constexpr int N_OFF     = 64;   // plain rounds after a window that did not pay, doubled each time
    static constexpr int N_OFF_MAX = 4096;
    static constexpr int N_PROBE   = 64;   // refused rounds until one runs anyway
    static constexpr double GAIN   = 1.02;

    enum kind { PLAIN, OPEN, FORCED }; // OPEN: could have had forced text, had none

    struct cost {
        double   us = 0.0;
        uint64_t n  = 0;
        void add(double x) {
            if (n >= 4) {
                x = std::min(x, 3.0*us); // a pause of the machine is not the cost of a round
            }
            n++;
            us += (x - us)/std::min<double>(n, 12.0);
        }
    };

    struct window {
        int    users    = 0;
        double expected = 0.0; // saved share of the time that plain rounds take for the same tokens
        double measured = 0.0;
        double us_plain = 0.0; // a round
        double us_forced = 0.0;
        int    off      = 0;   // plain rounds that follow
    };

    struct state {
        cost   plain, forced;
        int    left    = N_LEARN; // plain rounds to run
        int    strikes = 0;
        int    since   = 0;       // rounds since the plain ones were timed
        int    refused = 0;
        bool   hopeless = false;  // plain rounds because of hopeless()
        // open window
        int    n = 0;
        double us = 0.0, us_plain_equal = 0.0, us_plain_expected = 0.0, us_expected = 0.0;
    };

    int  users = 1;
    int  rows  = 8;
    bool gate  = true;
    std::array<state, N_USERS + 1> st;
    int    last_users = 0; // the round before, 0 = none that counts
    kind   last_kind  = PLAIN;
    window last_window;    // the last one that was closed
    uint64_t n_forced = 0, n_windows = 0;

    static common_forced_gate from_env() {
        common_forced_gate g;
        if (const char * e = std::getenv("LLAMA_SPEC_FORCED_USERS"); e && *e) {
            g.users = std::min(N_USERS, std::max(1, std::atoi(e)));
        }
        if (const char * e = std::getenv("LLAMA_SPEC_FORCED_ROWS"); e && *e) {
            g.rows = std::max(0, std::atoi(e));
        }
        if (const char * e = std::getenv("LLAMA_SPEC_FORCED_GATE"); e && *e) {
            g.gate = std::atoi(e) != 0;
        }
        return g;
    }

    // drafted tokens of every user in a round of n users
    int width(int n) const {
        if (n < 1 || n > users) {
            return 0;
        }
        return n == 1 || rows == 0 ? N_MAX : std::min(N_MAX, std::max(0, rows/n - 1));
    }

    // share of the forced tokens of a reply expected to be right: 3 of 4 until the reply shows its own
    static double share(int64_t hit, int64_t tried) {
        return (hit + 3.0)/(tried + 4.0);
    }

    // before a round of n users: may it take forced text? If not, it has to be a plain one.
    bool begin(int n) {
        if (width(n) == 0) {
            return false;
        }
        auto & s = st[n];
        if (!gate) {
            return true;
        }
        if (s.left == 0 && s.since >= N_REFRESH) {
            s.left  = N_LEARN;
            s.since = 0;
        }
        if (s.left > 0 || s.plain.n < 4) {
            s.left = std::max(0, s.left - 1);
            return false;
        }
        if (hopeless(n)) {
            if (!s.hopeless) { // plain rounds from here on: also a refused round costs time, for the forced text is looked up
                s.hopeless = true;
                s.left     = N_OFF_MAX - 1;
                return false;
            }
            s.hopeless = false; // after them it is timed anew
            s.forced   = {};
        }
        s.since++;
        return true;
    }

    // true when a forced round is so slow that it loses even with every token right
    bool hopeless(int n) const {
        const auto & s = st[n];
        return s.forced.n >= N_WINDOW && s.n == 0 && (1 + width(n))*s.plain.us <= GAIN*s.forced.us;
    }

    // n users; `tokens` expected from this round with forced text, a plain round gives n
    bool worth(int n, double tokens) {
        if (width(n) == 0) {
            return false;
        }
        auto & s = st[n];
        if (gate && s.forced.n >= N_WINDOW && tokens*s.plain.us <= GAIN*n*s.forced.us && ++s.refused < N_PROBE) {
            return false;
        }
        s.refused = 0;
        n_forced++;
        return true;
    }

    // the round that just ended: n users, `tokens` came out, `expected` were expected. True when it closed a window.
    bool observe(kind k, int n, double us, double tokens, double expected) {
        const bool follows   = last_users == n;
        const kind last      = last_kind;
        last_users = n;
        last_kind  = k;
        if (width(n) == 0 || us <= 0.0) {
            last_users = 0;
            return false;
        }
        auto & s = st[n];
        if (k == PLAIN) {
            if (follows && last == PLAIN) {
                s.plain.add(us);
            }
        } else if (k == FORCED) {
            const double us_fair = s.forced.n >= 4 ? std::min(us, 3.0*s.forced.us) : us;
            s.us_expected       += s.forced.n > 0 ? s.forced.us : us;
            s.forced.add(us);
            s.n++;
            s.us                += us_fair;
            s.us_plain_equal    += tokens  *s.plain.us/n;
            s.us_plain_expected += expected*s.plain.us/n;
        }
        if (k != FORCED && follows && last == FORCED && s.n > 0 && s.plain.n > 0) {
            s.us += std::min(us, 3.0*s.plain.us) - s.plain.us; // the change back costs the next round
        }
        if (k == FORCED || s.n < N_WINDOW) {
            return false;
        }
        // closed by the round after its last forced one, so that this one's cost is in it
        last_window = { n, 1.0 - s.us_expected/s.us_plain_expected, 1.0 - s.us/s.us_plain_equal, s.plain.us, s.forced.us, 0 };
        if (gate && s.us*GAIN > s.us_plain_equal) {
            s.left = std::min<int>(N_OFF_MAX, N_OFF << std::min(s.strikes, 6));
            s.strikes++;
            s.since = 0;
        } else {
            s.strikes = 0;
        }
        last_window.off = s.left;
        s.n  = 0;
        s.us = s.us_plain_equal = s.us_plain_expected = s.us_expected = 0.0;
        n_windows++;
        return true;
    }

    // a round that cannot be timed: another number of users, a prompt beside it
    void skip() {
        last_users = 0;
    }
};
