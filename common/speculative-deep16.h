#pragma once

// fork (DEEP16): confidence-tiered deep draft rounds (LLAMA_SPEC_DEEP16=1, default unset = off).
//
// A round drafts at its normal width, capped at a base depth (LLAMA_SPEC_DEEP16_BASE, default 7 drafts = 8 verify
// rows). When the round reaches the base depth, the drafter's own estimate of the accepted count
//     est = sum_{k=1..base} prod_{i=1..k} max_x q_i(x)
// (the sum of running products of the draft top-1 probabilities) decides, on the host and before the next draw,
// whether to keep drafting up to the configured --spec-draft-n-max (at most 15 drafts = a 16-row verify):
// est >= LLAMA_SPEC_DEEP16_MIN (default 3) extends, anything else stops at the base depth.
//
// The decision uses only the drafter's distributions at slots already drawn (top-1 probabilities, never the
// probability of a drawn token at a slot not yet kept), so the draft length stays a stopping time of the drafter's
// own draws and exact verification keeps the target distribution. The 9-16 row verify itself runs on whatever
// verify path the target has (e.g. the wide verify attention, GGML_SJKVARN_WIDE_VERIFY=1).
// The adaptive depth controller is fed and bounded at the base depth, so it behaves as with --spec-draft-n-max = base
// (not fully: the opt-in TPM depth picker (LLAMA_SPEC_TPM=1) and the server's cost-depth controllers still see the
// full n_max, and recurrent snapshots are sized by n_max, so a deep config costs VRAM even when no round goes deep).
// Only the sequential one-head MTP drafter takes the deep pass; chain / multi-head / same-position / CDEPTH /
// Q4S-PIPESTOP modes turn it off with a warning.

#include <cstdio>
#include <cstdlib>
#include <string>

struct common_spec_deep16_cfg {
    static constexpr int MAX_DRAFTS = 15; // 16-row verify

    bool  on   = false;
    int   base = 7;
    float min  = 3.0f;
    bool  bad  = false; // a value was set but malformed (feature stays off)

    // parse from explicit strings (nullptr = unset); used by from_env() and the unit test
    static common_spec_deep16_cfg parse(const char * on_s, const char * base_s, const char * min_s) {
        common_spec_deep16_cfg c;
        if (on_s == nullptr || std::atoi(on_s) == 0) {
            return c;
        }
        if (base_s != nullptr && *base_s != '\0') {
            char * end = nullptr;
            const long b = std::strtol(base_s, &end, 10);
            if (end == base_s || *end != '\0' || b < 1 || b >= MAX_DRAFTS) {
                c.bad = true;
                return c;
            }
            c.base = (int) b;
        }
        if (min_s != nullptr && *min_s != '\0') {
            char * end = nullptr;
            const float m = std::strtof(min_s, &end);
            if (end == min_s || *end != '\0' || !(m >= 0.0f) || m > (float) MAX_DRAFTS) {
                c.bad = true;
                return c;
            }
            c.min = m;
        }
        c.on = true;
        return c;
    }

    static common_spec_deep16_cfg from_env() {
        return parse(std::getenv("LLAMA_SPEC_DEEP16"), std::getenv("LLAMA_SPEC_DEEP16_BASE"),
                std::getenv("LLAMA_SPEC_DEEP16_MIN"));
    }

    // the deep cap for a round: --spec-draft-n-max, bounded by the server's per-call bound and 15 drafts;
    // returns 0 when the round cannot go past the base depth
    int deep_cap(int n_max, int call_bound) const {
        int cap = n_max < MAX_DRAFTS ? n_max : MAX_DRAFTS;
        if (call_bound > 0 && call_bound < cap) {
            cap = call_bound;
        }
        return cap > base ? cap : 0;
    }
};

// per-round estimate of the accepted count from the drafter's top-1 probabilities
struct common_spec_deep16_est {
    float prod = 1.0f;
    float est  = 0.0f;

    void reset() {
        prod = 1.0f;
        est  = 0.0f;
    }

    void add(float qmax) {
        prod *= qmax;
        est  += prod;
    }
};
