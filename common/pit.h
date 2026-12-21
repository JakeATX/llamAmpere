#pragma once

// Served-distribution calibration gate: randomized probability-integral transform (PIT) of one emitted token.
//
// technique: randomized PIT (Rosenblatt 1952; Brockwell 2007 for discrete laws), used as an end-to-end
// calibration test of the tokens a server actually emits.
//
// Order the tokens of the distribution p the sampler draws from in a fixed way that depends only on p
// (here: probability descending, ties by lower token id). For the emitted token x let
//     C(x) = sum of p(y) over every token y that comes before x in that order,
//     u    = C(x) + v * p(x),   v ~ U(0,1) drawn independently of everything else.
// If x was drawn from p, u is exactly uniform on [0,1). The intervals [C(x), C(x)+p(x)) tile [0,1), so u picks the
// token's interval and a uniform point inside it. Given the history, u_t is uniform whatever the prefix was, so the
// u values of one run (all positions, all requests) are independent U(0,1) under exact sampling. A sampler that
// emits some tokens too often (sharpened, mode-biased) or too rarely puts u's mass off-uniform.
//
// Header only, no dependency on llama.h, so the math has a CPU law test.

#include <cmath>
#include <cstddef>
#include <cstdint>

enum common_pit_status : int32_t {
    COMMON_PIT_OK            = 0,
    COMMON_PIT_NO_LOGITS     = 1, // the verify row's full logits were not on the host (GPU-side verify / compact row)
    COMMON_PIT_OUT_OF_SUPPORT = 2, // the emitted token has probability 0 in the sampled distribution (itself a finding)
    COMMON_PIT_UNSUPPORTED   = 3, // the request's sampler chain cannot be replayed statelessly (penalties, grammar, ...)
    COMMON_PIT_REPLACED      = 4, // the token was not drawn from p (server swapped it, e.g. forced think-block close)
    COMMON_PIT_NOT_CAPTURED  = 5, // the token came from a code path that has no verify row to read (not a failure of the sampler)
    COMMON_PIT_FORCED        = 6, // the server forced this token or every token from here on (think-block close, test hook, synthetic acceptance)
};

struct common_pit_value {
    int32_t status = COMMON_PIT_NOT_CAPTURED;
    double  u = 0.0; // randomized PIT value in [0, 1)
    double  p = 0.0; // probability of the emitted token under the sampled distribution
    double  c = 0.0; // mass of all tokens ranked before it
    int32_t path = 0; // row the distribution came from: 1 = full-vocabulary row, 2 = GPU top-K candidate row
};

// w[0..n): non-negative weights of the sampled distribution (normalised here, so softmax numerators are fine);
// ids[0..n): the token id of each entry, used only to order ties (null: the index is the id);
// k: index of the emitted token in w; v: uniform(0,1) draw. One pass, no allocation, no sort.
static inline common_pit_value common_pit_from_cands(const double * w, const int32_t * ids, size_t n, size_t k, double v) {
    common_pit_value r;
    if (w == nullptr || k >= n) {
        r.status = COMMON_PIT_OUT_OF_SUPPORT;
        return r;
    }
    const double pk = w[k];
    if (!(pk > 0.0) || !std::isfinite(pk)) {
        r.status = COMMON_PIT_OUT_OF_SUPPORT;
        return r;
    }
    const int64_t idk = ids ? (int64_t) ids[k] : (int64_t) k;
    double z  = 0.0;
    double cb = 0.0;
    for (size_t j = 0; j < n; ++j) {
        const double pj = w[j];
        if (!(pj > 0.0) || !std::isfinite(pj)) {
            continue;
        }
        z += pj;
        if (pj > pk || (pj == pk && (ids ? (int64_t) ids[j] : (int64_t) j) < idk)) {
            cb += pj;
        }
    }
    r.status = COMMON_PIT_OK;
    r.p = pk / z;
    r.c = cb / z;
    double u = r.c + v * r.p;
    if (u >= 1.0) {
        u = std::nextafter(1.0, 0.0);
    }
    r.u = u < 0.0 ? 0.0 : u;
    return r;
}

// the same with the index as the token id
static inline common_pit_value common_pit_from_probs(const double * probs, size_t n, size_t k, double v) {
    return common_pit_from_cands(probs, nullptr, n, k, v);
}
