#pragma once

// Exact router-first overlapped MoE miss copy for NemoChonk ONEGRAPH (LLAMA_NANO_EXACT_PF=1, default off).
//
// ===================================================================================================
// BYTE / TIME MATH (NemoChonk Nano 95B-A7B, RTX 3090 / 3090 Ti sm_86, N=1 decode, 25% VRAM cache)
// ===================================================================================================
// - 28 MoE layers x 512 experts, top-10 active, ungated MXFP4 (up: 768x4096, down: 4096x768).
// - Per-expert bytes = 2 * (768 * 4096 / 32 * 17) = 3,342,336 B (3.1875 MiB, 3.342 MB).
// - At 21 GB/s PCIe4: 1 missing expert = 0.159 ms; 2 misses = 0.318 ms; 3 misses = 0.478 ms.
// - At 25% cache: ~36.4 misses/tok @32K (121.7 MB, ~5.80 ms serial), ~49.7 misses/tok @100K (166.1 MB, ~7.91 ms serial).
// - Overlap window per layer (after exact shortcut router top-10, before routed MUL_MAT_ID):
//     * GDN mixer (20 layers): ~0.25 ms mixer + 0.03 ms hc + 0.06 ms shared (50.3 MB BF16) + 0.01 ms latent = ~0.35 ms
//     * DSA mixer ( 8 layers): ~0.40-0.65 ms mixer + 0.03 ms hc + 0.06 ms shared + 0.01 ms latent = ~0.50-0.75 ms
// - Unified single mechanism: no speculative tail slots, no separate demand copy, no duplicate PCIe copies.
//   Expected hidden miss latency: ~5.2-6.1 ms/tok at 100K (~60-71% of serial copy+doorbell time).
//   Invariant: copied_experts == misses, exact_hits == misses, still_missing == 0, copied_bytes == misses * 3,342,336 B.

#include "ggml.h"
#include "ggml-moe-onegraph.h"

#include <cstdint>
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#include <intrin.h>
#endif

// Env gate: LLAMA_NANO_EXACT_PF=1 (default OFF). Requires LLAMA_MOE_ONEGRAPH=1 (or NANOOG auto ONEGRAPH).
bool llama_moe_og_exact_enabled();

// Projection-level pipelining (Review Section 7.3): default ON when LLAMA_NANO_EXACT_PF=1,
// kill switch LLAMA_NANO_EXACT_PF_PROJ=0 for A/B comparison against whole-expert join.
bool llama_moe_og_exact_proj_enabled();

// Optional copy CTA count override: LLAMA_NANO_EXACT_PF_BLOCKS (default 16, clamped to [1, 64]).
int32_t llama_moe_og_exact_blocks();

// Low-latency user-space spin pause for the ONEGRAPH host worker during active decode windows
// (avoids per-iteration sched_yield() syscall jitter identified in adversarial review Finding G).
static inline void llama_moe_og_exact_cpu_pause() {
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#endif
}

// Build EXACT_BEGIN node (op_mode == 2): runs right after exact router top-k before attention.
// Forks high-priority copy stream, plans via host ClassLRU, copies ONLY non-resident experts into
// permanent cache slots, updates device map, writes begin_slots [n_ids], and records ev_done.
// When `down_bank` (optional, src[3]) is non-null, splits the copy phase into up/gate -> ev_up_done
// followed by down -> ev_done for projection-level pipelining (Section 7.3).
ggml_tensor * llama_moe_og_exact_build_begin(
        ggml_context * ctx,
        ggml_tensor  * ids,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        ggml_tensor  * down_bank = nullptr);

// Build EXACT_WAIT node (op_mode == 3): runs right before routed MUL_MAT_ID (after mixer + shared expert).
// Waits on ev_done on the compute stream, verifies slots < n_slots, updates exact-PF counters,
// and emits final slot vector [n_ids].
// `ids_keep` (optional, attached as src[3]) pins the router top-k IDs tensor alive in ggml_gallocr
// across the entire overlap window so mixer/shared scratch can never overwrite it while the copy stream reads it.
ggml_tensor * llama_moe_og_exact_build_wait(
        ggml_context * ctx,
        ggml_tensor  * begin_slots,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        ggml_tensor  * ids_keep = nullptr);

// Build EXACT_WAIT_UP node (op_mode == 4, Section 7.3): joins ev_up_done immediately before up/gate MUL_MAT_ID
// so up/gate + activation execute while down slices are still copying on the copy stream.
ggml_tensor * llama_moe_og_exact_build_wait_up(
        ggml_context * ctx,
        ggml_tensor  * begin_slots,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        ggml_tensor  * ids_keep = nullptr);

// Build EXACT_WAIT_DOWN node (op_mode == 5, Section 7.3): joins ev_done immediately before down MUL_MAT_ID
// (after up/gate + activation), verifies slots < n_slots, and commits exact-PF counters.
ggml_tensor * llama_moe_og_exact_build_wait_down(
        ggml_context * ctx,
        ggml_tensor  * up_slots,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms);

// Print exit summary of exact-PF counters (layers, cache hits, misses, exact_hits, still_missing,
// copied_experts, copied_bytes, overlap ratio, average window / plan / copy durations, errors).
void llama_moe_og_exact_log_summary(const ggml_moe_og_exact_stats * stats);
