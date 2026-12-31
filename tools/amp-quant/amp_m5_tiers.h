#pragma once

// Expert tiers for the NemoChonk (Mistral 5 Nano / Flash) encoder.
//
// A tier is the storage format of ONE routed expert (both matrices share the tier): the up matrix
// (ggml ne = {latent, ff}) and the down matrix (ggml ne = {ff, latent}). NemoChonk experts are
// squared-ReLU, so there is no gate matrix. Nano: latent 768, ff 4096. Flash: latent 1536, ff 7168.
//
// Two jobs live here, both CPU-only and free of any model file:
// 1. Shape validation that REFUSES with a plain message (no silent re-typing, unlike
// amp_resolve_compatible_type, which is still what the old B2 path uses).
// 2. MXFP4 -> NVFP4 bit repack with a per-expert exactness report. The repack never re-encodes:
// every E2M1 nibble is copied; only block scales move, and a block whose scale cannot be
// represented is reported (and, only if the policy allows, flushed to zero).
//

#include "ggml.h"

#include <cstdint>
#include <string>
#include <vector>

namespace amp {

struct AmpM5ExpertShape {
    int64_t latent   = 768;   // K of the up matrix, M of the down matrix
    int64_t ff       = 4096;  // M of the up matrix, K of the down matrix
    int64_t n_expert = 512;
};

struct AmpM5Tier {
    std::string name;                         // "mx4", "nv4", "ait4", "aif35", "aif25", "ait3", "ait2", "ait2m"
    ggml_type   t_up   = GGML_TYPE_COUNT;     // type of ffn_up_exps   (K = latent)
    ggml_type   t_down = GGML_TYPE_COUNT;     // type of ffn_down_exps (K = ff)
    bool        native = false;               // bytes copied verbatim from the MXFP4 source (zero loss)
    bool        repack = false;               // MXFP4 -> NVFP4 bit repack, exactness reported per expert
    double      nominal_bits = 0.0;           // storage bits per weight, for printing only
};

// Known tiers. Returns false and fills *err with the list of valid names when `name` is unknown.
bool amp_m5_find_tier(const std::string & name, AmpM5Tier & out, std::string * err = nullptr);

// Planned-only cold tier hooks (named for planning/allocation previews before a ggml_type/codec exists).
bool amp_m5_tier_is_planned_only(const std::string & name);
double amp_m5_planned_tier_nominal_bpw(const std::string & name);

// Comma separated tier names for help text.
std::string amp_m5_tier_names();

// Both matrices must fit the tier's types. On failure *err says which matrix, which rule and what to use
// instead, e.g. "tier 'ait2': AIT2_U2_512 needs K % 512 == 0 but ffn_up_exps has K=768 ...".
bool amp_m5_validate_tier(const AmpM5Tier & tier, const AmpM5ExpertShape & shape, std::string * err);

// Checks centralized format policy (dead/experimental + AIF35 expert-cache guard) for both matrices of an M5 tier.
bool amp_m5_check_tier_policy(const AmpM5Tier & tier, const AmpM5ExpertShape & shape, const std::string & arch,
                              bool allow_exp_formats, bool allow_aif35_experts, std::string * err = nullptr);

// Exact bytes of one expert (up + down) in this tier; 0 if the tier does not fit the shape.
uint64_t amp_m5_tier_expert_bytes(const AmpM5Tier & tier, const AmpM5ExpertShape & shape);

// ---------------------------------------------------------------------------------------------
// MXFP4 -> NVFP4 repack
// ---------------------------------------------------------------------------------------------
// ggml MXFP4: block of 32 = { u8 E8M0 scale code x, 16 bytes of nibbles }, scale = 2^(x-128) applied to
// the doubled E2M1 table; nibble j (low) is element j, nibble j (high) is element j+16.
// ggml NVFP4: block of 64 = { 4 x u8 UE4M3 scale, 32 bytes }, one scale per 16 elements, scale = the
// ggml_ue4m3_to_fp32 value; sub-block s byte j low nibble = element j, high nibble = element j+8.
// A UE4M3 code can hold 2^p exactly for p in [-10, 7] (subnormal codes give 2^-10, 2^-9, 2^-8;
// normal codes give 2^-7 .. 2^7). 18 binades. With allow_subnormal=false the window is [-7, 7].

enum AmpM5ShiftMode {
    AMP_M5_SHIFT_NONE = 0,   // no per-expert scale tensor: scales must already sit inside the window
    AMP_M5_SHIFT_POW2 = 1,   // per-expert power-of-two scale t: stored scale = true scale * 2^t, the runtime
                             // multiplies the matrix output by 2^-t (ffn_{up,down}_exps*.scale, F32 [n])
};

struct AmpM5RepackReport {
    uint64_t n_blocks        = 0;   // MXFP4 blocks (32 weights)
    uint64_t n_live          = 0;   // blocks with at least one non-zero nibble and a scale code > 0
    int      min_code        = 255; // lowest scale code over live blocks
    int      max_code        = 0;   // highest scale code over live blocks
    int      spread          = 0;   // max_code - min_code over live blocks (binades)
    int      shift_pow2      = 0;   // t: stored scale = true scale * 2^t (0 = no scale tensor needed)
    uint64_t n_flushed       = 0;   // live blocks below the window -> written as zero scale (inexact)
    uint64_t n_saturated     = 0;   // live blocks above the window -> clamped to the largest code (inexact)
    double   energy_lost_rel = 0.0; // sum of squared error of inexact blocks / total energy of the matrix
    bool     exact           = false;
    bool     needs_scale     = false; // shift_pow2 != 0
};

// Scan only: find the code range, choose the shift and fill the counts. Never writes output.
// src: M rows of K/32 MXFP4 blocks (17 bytes each). K must be a multiple of 64 (one NVFP4 block = 2 MXFP4 blocks).
bool amp_m5_mxfp4_analyze(const uint8_t * src, int64_t K, int64_t M, AmpM5ShiftMode mode,
                          bool allow_subnormal, AmpM5RepackReport & rep, std::string * err);

// Repack into dst (M rows of K/64 NVFP4 blocks, 36 bytes each) using the shift analyze() chose.
// Exact blocks are bit-for-bit the same weights. Inexact blocks are flushed (below window) or clamped
// (above window) and counted in the report; the caller decides whether that is acceptable.
bool amp_m5_mxfp4_to_nvfp4(const uint8_t * src, int64_t K, int64_t M, AmpM5ShiftMode mode,
                           bool allow_subnormal, uint8_t * dst, AmpM5RepackReport & rep, std::string * err);

// Dequantised value of one NVFP4 scale code (same arithmetic as ggml_ue4m3_to_fp32); used by tests.
float amp_m5_ue4m3_to_f32(uint8_t code);

// UE4M3 code holding exactly 2^p, or -1 when p is outside the window.
int amp_m5_pow2_to_ue4m3(int p, bool allow_subnormal);

} // namespace amp
