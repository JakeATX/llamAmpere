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
//   - draft: the block starts at the target's next position (target position max + 1), as on a text prompt.
//   - verify: unchanged. The target decodes the drafted tokens at its own positions with the image in its cache;
//     the drafter never sees image features, only the text rows' target features, which carry the image.
// It applies to a block drafter with its own context whose cache is not SJ-KVaRN (the 24dense DSpine drafter with
// tq5_0/turbo4 draft KV). The MTP head stays muted on image prompts (it carries the previous row's hidden state and
// its cache needs +1 positions); targets without M-RoPE already mirror the image rows and never were muted.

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
//   draft_sjkvarn  the draft cache is SJ-KVaRN (grows by +1 only)
inline bool common_visspec_keep_drafter(bool flag, bool media_mrope, bool can_jump, bool draft_sjkvarn) {
    return flag && media_mrope && can_jump && !draft_sjkvarn;
}
