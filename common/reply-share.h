#pragma once

// LLAMA_SERVER_REPLY_SHARE=<percent> (default 15, 0 = off, at most 50; LLAMA_DEFAULTS=legacy: 0): while one slot generates and another reads its
// prompt, every prompt step is followed by reply-only steps until they took <percent> of the time of the two together.
// Without it a reply gets one step per prompt batch. The prompt batches stay as they are.
// LLAMA_SERVER_REPLY_SHARE_MIN_MS=<ms> (default 1000): a prompt step shorter than this already lets the replies step
// often enough and is followed by none; 0 = the share after every prompt step.
// Not for a user whose only company are realtime or TTS replies: those do not count as generating slots.
// Pure decision on measured step times, no clock and no server state here.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

struct common_reply_share {
    int     pct       = 0;
    int64_t min_us    = 1000000;
    int64_t prompt_us = 0; // the last prompt step; 0 = nothing is owed
    int64_t reply_us  = 0; // reply-only steps since then, without the first one
    bool    switched  = false; // that first one is done

    static common_reply_share make(const char * pct_str, const char * min_ms_str, int pct_default = 0) {
        common_reply_share r;
        r.pct = std::clamp(pct_str ? atoi(pct_str) : pct_default, 0, 50);
        if (min_ms_str && *min_ms_str) {
            r.min_us = std::max<int64_t>(0, atoll(min_ms_str)) * 1000;
        }
        return r;
    }

    bool on() const { return pct > 0; }

    // is the next step reply-only?
    bool hold() const { return prompt_us > 0 && reply_us * (100 - pct) < prompt_us * pct; }

    void reset() { prompt_us = 0; reply_us = 0; switched = false; }

    // a step that read prompt (with or without reply rows) took us
    void prompt_step(int64_t us) {
        reset();
        if (on() && us >= min_us) {
            prompt_us = us;
        }
    }

    // a reply-only step took us; at least 1 so that the hold always ends. The first one after a prompt step also pays for
    // the switch (an expert cache that was lent to the prompt is filled again), so it does not count.
    void reply_step(int64_t us) {
        if (!switched) {
            switched = true;
            return;
        }
        reply_us += std::max<int64_t>(1, us);
    }
};
