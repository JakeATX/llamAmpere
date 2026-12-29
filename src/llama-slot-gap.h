#pragma once

#include "ggml-defaults.h"

#include <cstdlib>

// LLAMA_SLOT_GAP (default on, 0 = off), one card: the busy slots of a cache with one stream per sequence when an idle slot
// lies between them, {0, 1, 3}. Only neighbours share a ubatch, so every reply step was {0, 1} and {3}: two graphs of
// different shape taking turns, none ever reused, each built, split and allocated again.
//  - a plain SJ-KVaRN cache takes all of them into one ubatch, as hybrid memories do (LLAMA_SJ_NONSEQ)
//  - where the step still has to be split, every part keeps its graph
static inline bool llama_slot_gap_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SLOT_GAP");
        return e != nullptr && *e != '\0' ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    return on;
}
