// common/reply-share.h: how the server's rounds divide between prompt and reply-only steps (simulated step times)

#include "reply-share.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>

struct sim_result {
    int     prompt_steps = 0;
    int     reply_only   = 0;
    int64_t reply_only_us = 0;
    int64_t total_us      = 0;
};

// one server loop: n_prompt prompt steps to read, writers reply_len steps long each (a mixed step advances them too)
// switch_us: what the first reply-only step after a prompt step costs on top
static sim_result sim(common_reply_share r, int n_prompt, int64_t prompt_us, int64_t reply_us, int writers, int reply_len, int64_t switch_us = 0) {
    sim_result res;
    int left = writers > 0 ? reply_len : 0;
    bool after_prompt = false;
    while (res.prompt_steps < n_prompt) {
        const bool hold = r.hold() && left > 0; // no writer left: the prompt goes on
        if (hold) {
            r.reply_step(reply_us + (after_prompt ? switch_us : 0));
            after_prompt = false;
            res.reply_only++;
            res.reply_only_us += reply_us;
            res.total_us      += reply_us;
        } else {
            r.prompt_step(prompt_us);
            after_prompt = true;
            res.prompt_steps++;
            res.total_us += prompt_us;
        }
        if (left > 0) {
            left--;
        }
        assert(res.reply_only < 1000000);
    }
    return res;
}

int main() {
    // switch: the caller's default without a value, 0 turns it off, capped at 50
    assert(common_reply_share::make(nullptr, nullptr, 15).pct == 15);
    assert(!common_reply_share::make("0", nullptr, 15).on());
    assert(common_reply_share::make("25", nullptr, 15).pct == 25);
    assert(!common_reply_share::make(nullptr, nullptr).on());
    assert(!common_reply_share::make("0", nullptr).on());
    assert(!common_reply_share::make("-5", nullptr).on());
    assert(common_reply_share::make("90", nullptr).pct == 50);
    assert(common_reply_share::make("25", "0").min_us == 0);
    assert(common_reply_share::make("25", nullptr).min_us == 1000000);

    // slow card: 4 s prompt batch, 100 ms reply step, 25 %: a third of the prompt time goes to the replies
    {
        const auto res = sim(common_reply_share::make("25", nullptr), 10, 4000000, 100000, 1, 1000000);
        assert(res.prompt_steps == 10);
        assert(res.reply_only == 9*15); // the first of each 15 does not count; none after the last one: the simulation ends there
        assert(res.reply_only_us >= 9*4000000/3);
    }
    // the first reply-only step is slow because the expert cache is filled again: the replies get the same steps
    {
        const auto res = sim(common_reply_share::make("25", nullptr), 10, 4000000, 100000, 1, 1000000, 1500000);
        assert(res.reply_only == 9*15);
    }
    // several generating slots: one step serves all of them, the same rounds
    {
        const auto one  = sim(common_reply_share::make("40", nullptr), 5, 4000000, 300000, 1, 1000000);
        const auto four = sim(common_reply_share::make("40", nullptr), 5, 4000000, 300000, 4, 1000000);
        assert(one.reply_only == four.reply_only && one.reply_only > 0);
    }
    // fast card: short prompt steps, nothing changes
    {
        const auto res = sim(common_reply_share::make("40", nullptr), 100, 400000, 20000, 1, 1000000);
        assert(res.reply_only == 0 && res.total_us == 100*400000);
    }
    // the generating slot ends during the reply-only steps: the prompt goes on at once
    {
        const auto res = sim(common_reply_share::make("25", nullptr), 10, 4000000, 100000, 1, 5);
        assert(res.reply_only == 4 && res.prompt_steps == 10);
    }
    // switch 0
    {
        const auto res = sim(common_reply_share::make("0", "0"), 10, 4000000, 100000, 1, 1000000);
        assert(res.reply_only == 0 && res.total_us == 10*4000000);
    }
    // a step measured as 0 still ends the hold
    {
        common_reply_share r = common_reply_share::make("50", "0");
        r.prompt_step(100);
        int n = 0;
        while (r.hold()) {
            r.reply_step(0);
            assert(++n <= 101);
        }
        assert(n == 101);
    }

    printf("test-reply-share: OK\n");
    return 0;
}
