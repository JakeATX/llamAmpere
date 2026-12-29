#pragma once
// Length of the server's prompt calls when the target's layer input buffer (docs/dspark-dev-inject.md) holds fewer rows than a batch. Only a call that fits the buffer
// keeps the drafter's features on the card, but short calls also keep the ladder from ubatches larger than that. So every prompt begins with whole calls, and they are cut
// to the buffer only after the target ran two of them in ubatches that fit it. As a prompt goes on there is less memory to borrow, not more: the decision holds until the
// next prompt begins. Calls that also hold rows of writing users run in small ubatches whatever memory there is: they decide nothing and are not cut. Pure, tested by tests/test-dev-rows.cpp.

#include <cstdint>

struct common_dev_rows_ctl {
    bool    cut   = false;
    int32_t n_fit = 0;     // calls in a row whose ubatches fit the buffer
    int32_t said  = -1;    // last answer given to the log for this prompt
    bool    mixed = false; // the last call held rows of writing users

    // rows: llama_layer_inp_dev_rows(). 0 = no buffer, 64 and less = for decode steps only, the batch or more = the full buffer
    static bool usable(const int32_t n_batch, const int32_t rows) {
        return rows > 64 && rows < n_batch;
    }

    // a prompt begins
    void start() {
        *this = {};
    }

    // the last call of the target: its tokens and its largest ubatch. Returns true once a prompt for each new answer (for the log)
    bool seen(const int32_t n_call, const int32_t ubatch, const int32_t rows) {
        if (cut || mixed || n_call <= rows || ubatch <= 0) {
            return false; // a mixed call or one that short says nothing about the ladder
        }
        n_fit = ubatch <= rows ? n_fit + 1 : 0;
        cut   = n_fit >= 2;
        if (n_fit == 1 || said == (int32_t) cut) {
            return false;
        }
        said = cut;
        return true;
    }
};
