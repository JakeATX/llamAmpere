#pragma once

// fork (SMALLFIT, row 45v): the 8ink / 10ink / 12ink presets sized to the card's fit line (headed: total - 1024 MiB,
// headless: total - 500 MiB) instead of the capped total. Off by default (LLAMA_SMALLFIT unset or 0 = the base sizes).
//
// Where the excess came from (HOME RTX 3090 Ti, cap 8192/10240/12288, peak - ballast 7,948 / 9,996 / 12,046 MiB):
//  - decode: CACHELOAN grows the MoE cache after a streamed prompt to (free - 256 MiB) under the cap, so the decode
//    peak sits ~250 MiB under the cap, i.e. ~780 MiB over the headed line (8ink 2,948 -> 4,102 MiB cache);
//  - boot / short prompts through the cache: the cache auto-size reserve keeps 256 MiB margin; the first prompt run
//    through the boot cache left only 778 / 948 / 894 MiB free (8/10/12ink), 246 / 76 / 130 MiB over the headed line.
//  The CUDA context, cuBLAS / pool use, KV and compute are all inside cudaMemGetInfo's free (the cap only subtracts the
//  ballast), so nothing outside the budget is uncounted: the sizing aimed at the cap, not at the line.
//
// With LLAMA_SMALLFIT=1 the expert cache is the only thing that shrinks (ctx, KV, ub and the prompt streamer stay):
//  - decode: the CACHELOAN margin becomes max(LLAMA_INK_LOAN_MARGIN_MIB or 256, line margin + guard);
//  - boot: the cache auto-size reserve grows by max(0, margin + guard - 256 - boot slack); the boot slack is the part
//    of the auto-size reserve's compute estimate that was not used at the peak (HOME r14: 522 / 692 / 638 MiB; 384 kept).
// Env: LLAMA_SMALLFIT_MARGIN_MIB (common sets it from the card preset: 1024 headed, 500 headless; default 1024),
//      LLAMA_SMALLFIT_GUARD_MIB (default 128: decode CUDA pool + short chunks past the reserve; r14 measured ~12),
//      LLAMA_SMALLFIT_BOOT_SLACK_MIB (default 384).

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>

struct llama_smallfit_cfg {
    bool   on             = false;
    double margin_mib     = 1024.0;
    double guard_mib      = 128.0;
    double boot_slack_mib = 384.0;
};

static inline double llama_smallfit_env_mib(const char * name, double def) {
    const char * e = getenv(name);
    if (!e || !e[0]) {
        return def;
    }
    char * end = nullptr;
    const double v = strtod(e, &end);
    return end != e && v >= 0.0 ? v : def;
}

// read each call (boot and loan refills only): common sets the margin from the preset before the model loads
static inline llama_smallfit_cfg llama_smallfit_get() {
    llama_smallfit_cfg c;
    const char * e = getenv("LLAMA_SMALLFIT");
    c.on = e && e[0] && strcmp(e, "0") != 0;
    if (c.on) {
        c.margin_mib     = llama_smallfit_env_mib("LLAMA_SMALLFIT_MARGIN_MIB", c.margin_mib);
        c.guard_mib      = llama_smallfit_env_mib("LLAMA_SMALLFIT_GUARD_MIB", c.guard_mib);
        c.boot_slack_mib = llama_smallfit_env_mib("LLAMA_SMALLFIT_BOOT_SLACK_MIB", c.boot_slack_mib);
    }
    return c;
}

// the free VRAM the sizing keeps at its peak: line margin + guard (0 when off)
static inline double llama_smallfit_keep_mib(const llama_smallfit_cfg & c) {
    return c.on ? c.margin_mib + c.guard_mib : 0.0;
}

// boot: MiB added to the cache auto-size reserve, which already holds base_margin_mib (256) of margin
static inline double llama_smallfit_boot_extra_mib(const llama_smallfit_cfg & c, double base_margin_mib) {
    return c.on ? std::max(0.0, llama_smallfit_keep_mib(c) - base_margin_mib - c.boot_slack_mib) : 0.0;
}

// decode: the CACHELOAN margin (bytes); off = the base margin unchanged
static inline size_t llama_smallfit_loan_margin(const llama_smallfit_cfg & c, size_t base_bytes) {
    if (!c.on) {
        return base_bytes;
    }
    return std::max(base_bytes, (size_t) (llama_smallfit_keep_mib(c) * 1024.0 * 1024.0));
}

// the cache the loan takes: min(cap, free - margin), 0 when free is at or below the margin
static inline size_t llama_smallfit_loan_want(size_t free_bytes, size_t margin_bytes, size_t cap_bytes) {
    return std::min(cap_bytes, free_bytes > margin_bytes ? free_bytes - margin_bytes : 0);
}
