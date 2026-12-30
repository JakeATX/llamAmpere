#pragma once

#include "ggml-defaults.h"

#include <cstdlib>

// LLAMA_SLOT_GAP (default 2, 0 = off), one card: the busy slots of a cache with one stream per sequence when an idle slot
// lies between them, {0, 1, 3}. Only neighbours share a ubatch, so every reply step was {0, 1} and {3}: two graphs of
// different shape taking turns, none ever reused, each built, split and allocated again.
//  - a plain SJ-KVaRN cache takes all of them into one ubatch, as hybrid memories do (LLAMA_SJ_NONSEQ)
//  - where the step still has to be split, every part keeps its graph
//  - window caches (from 2 on): one ubatch, too. The attention node of a plain cache half takes K/V
//    views with the distance between the busy streams as the stride, {0, 1, 3} is two nodes
//  - from 3 on (not the default): draft steps of an MTP block, too. They are still split, but every part keeps its graph
static inline int llama_slot_gap_mode() {
    static const int mode = [] {
        const char * e = getenv("LLAMA_SLOT_GAP");
        return e != nullptr && *e != '\0' ? atoi(e) : ggml_defaults_legacy() ? 0 : 2;
    }();
    return mode;
}

static inline bool llama_slot_gap_enabled() {
    return llama_slot_gap_mode() > 0;
}

static inline bool llama_slot_gap_draft_enabled() {
    return llama_slot_gap_mode() > 2;
}
