#pragma once

#include <cstdlib>

// fork VISSPEC-DRAFT: keep the drafter running on a request whose prompt holds images, on an M-RoPE target.
//
// Today (flag unset) such a request runs without speculation: the server drops the slot's draft sequence and mutes
// the drafter, because a draft cache that only grows by +1 per row cannot hold the position jump an image leaves.
//
// LLAMA_VISSPEC_DRAFT=1 (default off; unset or 0 = today's behaviour) keeps the drafter on when it can jump the image:
//   - prompt: the image rows are not mirrored into the draft cache. The text rows before and after the image go in at
//     the target's own positions, so the draft cache has no row for the image span and the first text row after the
//     image sits max(grid w, grid h) positions past the last one before it (the M-RoPE advance of the image).
//   - draft: the block starts at target position max + 1, as on a text prompt. After text that is the target's next
//     position. A prompt that ENDS with an image is the exception: the image rows carry the image's first position, so
//     max + 1 lies inside the image's span, below the position the target gives the first drafted token. That costs
//     acceptance in the first round only (the verify decides); chat templates always put text after an image.
//   - verify: unchanged. The target decodes the drafted tokens at its own positions with the image in its cache;
//     the drafter never sees image features, only the text rows' target features, which carry the image.
// It applies to a block drafter with its own context whose cache is not SJ-KVaRN (the 24dense DSpine drafter with
// tq5_0/turbo4 draft KV), and to the MTP head: its process_range() skips an image batch, and its draft cache, SJ-KVaRN
// included, takes the position jump (GitHub #50). After the image the MTP head pairs the first text row with the hidden
// state of the last row before the image. With the flag on, the drafter's "pos_max < N-1" completeness warning compares
// against the target's last position instead of the token count. Targets without M-RoPE already mirror the image rows
// and never were muted.

inline bool common_visspec_draft_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_VISSPEC_DRAFT");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// true = this media request keeps its drafter (no mute). Pure, for the unit test.
//   flag           LLAMA_VISSPEC_DRAFT
//   media_mrope    the prompt holds media and the target is M-RoPE (the case that is muted today)
//   can_jump       every drafter of the slot can leave an image span out (common_speculative_media_jump_ok)
//   draft_sjkvarn  a block drafter's cache is SJ-KVaRN (not checked with an image gap; the MTP head's is, GitHub #50)
inline bool common_visspec_keep_drafter(bool flag, bool media_mrope, bool can_jump, bool draft_sjkvarn) {
    return flag && media_mrope && can_jump && !draft_sjkvarn;
}
