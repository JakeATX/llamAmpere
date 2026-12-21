#pragma once

// [B2] Static 2-Bucket Fixed-Stride Hot/Cold Expert Split:
//   Each split MoE layer partitions its E experts disjointly into two fixed-stride 3D tensors:
//     - hot  bucket: [K, M, E_hot]  at higher bitrate T_hot  (e.g. AIF25_V3 / AIT4_U)
//     - cold bucket: [K, M, E_cold] at lower  bitrate T_cold (e.g. AIT2_U / AIT3_U)
//   plus one compact u16 lookup table stored as GGML_TYPE_I16 [E] (`blk.%d.ffn_exps_perm.weight`):
//     - bit 15 (0x8000u) = bucket selector (0 = hot, 1 = cold)
//     - bits 0..14 (0x7FFFu) = local expert slot inside that bucket ([0, E_hot) or [0, E_cold))
//
//   Runtime dispatch maps selected_experts [n_used, n_tok] into hot_ids and cold_ids on device with
//   -1 for routes belonging to the other bucket OR already masked (-1, e.g. EP2 remote-card experts),
//   using a sentinel entry at map[E] = -1.0f (zero host syncs, zero OOB GET_ROWS, 100% compatible
//   with id < 0 skipping, CUDA graphs, ONEGRAPH, EP2, [MOE-CACHE], and [MOE-RAM-TIER]).

#include "ggml.h"

#include <cstdint>
#include <string>
#include <vector>

static constexpr uint16_t LLAMA_MOE_BUCKET_COLD_BIT  = 0x8000u;
static constexpr uint16_t LLAMA_MOE_BUCKET_SLOT_MASK = 0x7FFFu;

static inline bool llama_moe_bucket_shared_bank(const ggml_tensor * hot, const ggml_tensor * cold) {
    return hot && cold && (hot->view_src ? hot->view_src : hot) == (cold->view_src ? cold->view_src : cold);
}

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

// Expand compact u16 perm[E] into two F32 [E + 1] slot maps (local slot or -1.0f for the other bucket,
// plus sentinel entry at index E set to -1.0f so masked negative input routes stay -1 safely).
static inline void llama_moe_bucket_expand_maps(
        const uint16_t     * perm,
        int64_t              n_expert,
        std::vector<float> & hot_map_f32,
        std::vector<float> & cold_map_f32) {
    hot_map_f32.resize((size_t) n_expert + 1);
    cold_map_f32.resize((size_t) n_expert + 1);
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
    // Sentinel row at index n_expert maps any pre-masked negative input ID (e.g. EP2 remote routes) to -1.0f.
    hot_map_f32[(size_t) n_expert]  = -1.0f;
    cold_map_f32[(size_t) n_expert] = -1.0f;
}

struct llama_moe_bucket_split {
    ggml_tensor * gate[2]    = {}; // [0]=hot, [1]=cold
    ggml_tensor * up[2]      = {};
    ggml_tensor * gate_up[2] = {};
    ggml_tensor * down[2]    = {};
    ggml_tensor * gate_s[2]  = {};
    ggml_tensor * up_s[2]    = {};
    ggml_tensor * down_s[2]  = {};
    ggml_tensor * map[2]     = {}; // F32 [n_expert + 1]: [0]=hot_map, [1]=cold_map (sentinel [n_expert] = -1)

    bool on() const {
        return map[0] != nullptr && map[1] != nullptr && down[0] != nullptr && down[1] != nullptr;
    }
};

// Map selected_experts I32 [n_used, n_tokens] via F32 map_f32 [n_expert + 1] (or legacy [n_expert])
// into bucket-local I32 [n_used, n_tokens] with -1 for routes belonging to the other bucket or already < 0.
static inline ggml_tensor * llama_moe_bucket_remap_ids(
        ggml_context * ctx,
        ggml_tensor  * map_f32,
        ggml_tensor  * selected_experts,
        int64_t        n_expert) {
    const int64_t n_used   = selected_experts->ne[0];
    const int64_t n_tokens = selected_experts->ne[1];
    const int64_t map_len  = ggml_nelements(map_f32);
    ggml_tensor * flat = ggml_reshape_2d(
            ctx,
            ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx, selected_experts),
            n_used * n_tokens, 1);
    ggml_tensor * safe_flat = flat;
    if (map_len == n_expert + 1) {
        // Sanitize negative input IDs (e.g. EP2 remote-card -1 routes) to sentinel index n_expert
        // BEFORE GET_ROWS so negative routes never read OOB and map cleanly to -1 in both buckets.
        ggml_tensor * id_f   = ggml_cast(ctx, flat, GGML_TYPE_F32);
        ggml_tensor * valid  = ggml_step(ctx, ggml_scale_bias(ctx, id_f, 1.0f, 0.5f)); // 1.0 if id >= 0 else 0.0
        ggml_tensor * inv_v  = ggml_scale_bias(ctx, valid, -1.0f, 1.0f);              // 0.0 if id >= 0 else 1.0
        ggml_tensor * safe_f = ggml_add(ctx, ggml_mul(ctx, id_f, valid), ggml_scale(ctx, inv_v, (float) n_expert));
        safe_flat = ggml_cast(ctx, safe_f, GGML_TYPE_I32);
    }
    ggml_tensor * mapped = ggml_get_rows(ctx, ggml_reshape_2d(ctx, map_f32, 1, map_len), safe_flat); // F32 [1, n_used*n_tokens]
    return ggml_cast(ctx, ggml_reshape_2d(ctx, mapped, n_used, n_tokens), GGML_TYPE_I32);
}
