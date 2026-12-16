#pragma once

// [B2] Static 2-Bucket Fixed-Stride Hot/Cold Expert Split:
//   Each split MoE layer partitions its E experts disjointly into two fixed-stride 3D tensors:
//     - hot  bucket: [K, M, E_hot]  at higher bitrate T_hot  (e.g. AIT4_U2_512 / AIF35_V3 / AIT4_U)
//     - cold bucket: [K, M, E_cold] at lower  bitrate T_cold (e.g. AIT2_U2_512 / AIF25_V3 / AIT3_U2_512)
//   plus one compact u16 lookup table stored as GGML_TYPE_I16 [E] (`blk.%d.ffn_exps_perm.weight`):
//     - bit 15 (0x8000u) = bucket selector (0 = hot, 1 = cold)
//     - bits 0..14 (0x7FFFu) = local expert slot inside that bucket ([0, E_hot) or [0, E_cold))
//
//   Runtime dispatch maps selected_experts [n_used, n_tok] into hot_ids and cold_ids on device with
//   -1 for routes belonging to the other bucket (zero host syncs, zero filler slots, 100% compatible
//   with id < 0 skipping, CUDA graphs, [MOE-CACHE], and [MOE-RAM-TIER]).

#include "ggml.h"

#include <cstdint>
#include <string>
#include <vector>

static constexpr uint16_t LLAMA_MOE_BUCKET_COLD_BIT  = 0x8000u;
static constexpr uint16_t LLAMA_MOE_BUCKET_SLOT_MASK = 0x7FFFu;

static inline uint16_t llama_moe_bucket_encode_perm(bool is_cold, uint16_t slot) {
    return (uint16_t) ((is_cold ? LLAMA_MOE_BUCKET_COLD_BIT : 0u) | (slot & LLAMA_MOE_BUCKET_SLOT_MASK));
}

static inline bool llama_moe_bucket_is_cold(uint16_t entry) {
    return (entry & LLAMA_MOE_BUCKET_COLD_BIT) != 0u;
}

static inline uint16_t llama_moe_bucket_slot(uint16_t entry) {
    return (uint16_t) (entry & LLAMA_MOE_BUCKET_SLOT_MASK);
}

// Verify perm[0..n_expert-1] is an exact bijection onto hot [0..n_hot) U cold [0..n_cold).
static inline bool llama_moe_bucket_validate_perm(
        const uint16_t * perm,
        int64_t          n_expert,
        int64_t          n_hot,
        int64_t          n_cold,
        std::string    * err_out = nullptr) {
    auto fail = [&](const std::string & msg) {
        if (err_out) {
            *err_out = msg;
        }
        return false;
    };
    if (!perm || n_expert <= 0 || n_hot <= 0 || n_cold <= 0) {
        return fail("invalid bucket dimensions (require n_expert > 0, n_hot > 0, n_cold > 0)");
    }
    if (n_hot + n_cold != n_expert) {
        return fail("bucket expert counts do not sum to n_expert (" +
                    std::to_string(n_hot) + " + " + std::to_string(n_cold) + " != " + std::to_string(n_expert) + ")");
    }
    if (n_hot > (int64_t) LLAMA_MOE_BUCKET_SLOT_MASK || n_cold > (int64_t) LLAMA_MOE_BUCKET_SLOT_MASK) {
        return fail("bucket size exceeds 15-bit u16 slot encoding limit (32767)");
    }
    std::vector<uint8_t> seen_hot((size_t) n_hot, 0u);
    std::vector<uint8_t> seen_cold((size_t) n_cold, 0u);
    int64_t cnt_hot  = 0;
    int64_t cnt_cold = 0;
    for (int64_t e = 0; e < n_expert; ++e) {
        const uint16_t p    = perm[e];
        const bool     cold = llama_moe_bucket_is_cold(p);
        const int64_t  slot = (int64_t) llama_moe_bucket_slot(p);
        if (!cold) {
            if (slot < 0 || slot >= n_hot) {
                return fail("expert " + std::to_string(e) + " hot slot " + std::to_string(slot) +
                            " out of range [0, " + std::to_string(n_hot) + ")");
            }
            if (seen_hot[(size_t) slot]) {
                return fail("duplicate hot slot " + std::to_string(slot) + " at expert " + std::to_string(e));
            }
            seen_hot[(size_t) slot] = 1u;
            ++cnt_hot;
        } else {
            if (slot < 0 || slot >= n_cold) {
                return fail("expert " + std::to_string(e) + " cold slot " + std::to_string(slot) +
                            " out of range [0, " + std::to_string(n_cold) + ")");
            }
            if (seen_cold[(size_t) slot]) {
                return fail("duplicate cold slot " + std::to_string(slot) + " at expert " + std::to_string(e));
            }
            seen_cold[(size_t) slot] = 1u;
            ++cnt_cold;
        }
    }
    if (cnt_hot != n_hot || cnt_cold != n_cold) {
        return fail("bucket permutation is not surjective onto hot/cold slots");
    }
    return true;
}

// Expand compact u16 perm[E] into two F32 [E] slot maps (local slot or -1.0f for the other bucket).
static inline void llama_moe_bucket_expand_maps(
        const uint16_t     * perm,
        int64_t              n_expert,
        std::vector<float> & hot_map_f32,
        std::vector<float> & cold_map_f32) {
    hot_map_f32.resize((size_t) n_expert);
    cold_map_f32.resize((size_t) n_expert);
    for (int64_t e = 0; e < n_expert; ++e) {
        const uint16_t p = perm[e];
        const float slot = (float) llama_moe_bucket_slot(p);
        if (!llama_moe_bucket_is_cold(p)) {
            hot_map_f32[(size_t) e]  = slot;
            cold_map_f32[(size_t) e] = -1.0f;
        } else {
            hot_map_f32[(size_t) e]  = -1.0f;
            cold_map_f32[(size_t) e] = slot;
        }
    }
}

// Per-layer static 2-bucket fixed-stride hot/cold expert split descriptors.
struct llama_moe_bucket_split {
    ggml_tensor * gate[2]      = {}; // [n_embd, n_ff, E_bucket]     (0 = hot, 1 = cold; null if merged gate_up)
    ggml_tensor * up[2]        = {}; // [n_embd, n_ff, E_bucket]     (0 = hot, 1 = cold; null if merged gate_up)
    ggml_tensor * gate_up[2]   = {}; // [n_embd, 2*n_ff, E_bucket]   (0 = hot, 1 = cold; null if split gate/up)
    ggml_tensor * down[2]      = {}; // [n_ff, n_embd, E_bucket]     (0 = hot, 1 = cold)
    ggml_tensor * gate_s[2]    = {}; // optional per-expert scales
    ggml_tensor * up_s[2]      = {};
    ggml_tensor * gate_up_s[2] = {};
    ggml_tensor * down_s[2]    = {};
    ggml_tensor * map[2]       = {}; // F32 [n_expert]: bucket slot or -1.0f (0 = hot, 1 = cold)

    bool on() const {
        return down[0] != nullptr && down[1] != nullptr && map[0] != nullptr && map[1] != nullptr;
    }
};

// Device-only route remap: map_f32 [n_expert] + selected_experts [n_used, n_tokens] (I32) -> [n_used, n_tokens] (I32)
// holding the local bucket slot (>= 0) for routes in this bucket and -1 for routes in the other bucket.
static inline ggml_tensor * llama_moe_bucket_remap_ids(
        ggml_context * ctx,
        ggml_tensor  * map_f32,
        ggml_tensor  * selected_experts,
        int64_t        n_expert) {
    const int64_t n_used   = selected_experts->ne[0];
    const int64_t n_tokens = selected_experts->ne[1];
    ggml_tensor * flat = ggml_reshape_2d(
            ctx,
            ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx, selected_experts),
            n_used * n_tokens, 1);
    ggml_tensor * mapped = ggml_get_rows(ctx, ggml_reshape_2d(ctx, map_f32, 1, n_expert), flat); // F32 [1, n_used*n_tokens]
    return ggml_cast(ctx, ggml_reshape_2d(ctx, mapped, n_used, n_tokens), GGML_TYPE_I32);
}
