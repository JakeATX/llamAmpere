#include "amp_m5_tiers.h"

#include "amp_mckp_alloc.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace amp {

namespace {

struct TierRow {
    const char * name;
    ggml_type    t_up;
    ggml_type    t_down;
    bool         native;
    bool         repack;
    double       bits;
};

const TierRow k_tiers[] = {
    // name       up                        down                       native repack bits
    { "mx4",      GGML_TYPE_MXFP4,          GGML_TYPE_MXFP4,           true,  false, 4.25000 },
    { "nv4",      GGML_TYPE_NVFP4,          GGML_TYPE_NVFP4,           false, true,  4.50000 },
    { "ait5v",    GGML_TYPE_AIT5V_U2_512,   GGML_TYPE_AIT5V_U2_512,    false, false, 5.03125 },
    { "ait4v",    GGML_TYPE_AIT4V_U2_512,   GGML_TYPE_AIT4V_U2_512,    false, false, 4.03125 },
    { "ait4",     GGML_TYPE_AIT4_U,         GGML_TYPE_AIT4_U,          false, false, 4.12500 },
    { "ait4m",    GGML_TYPE_AIT4_U,         GGML_TYPE_AIT4_U2_512,     false, false, 4.07813 },
    { "aif35",    GGML_TYPE_AIF35_V3,       GGML_TYPE_AIF35_V3,        false, false, 3.56250 },
    { "ait35v2",  GGML_TYPE_AIT35V2,        GGML_TYPE_AIT35V2,         false, false, 3.50160 },
    { "ait35v",   GGML_TYPE_AIT35V,         GGML_TYPE_AIT35V,          false, false, 3.50160 },
    { "ait3",     GGML_TYPE_AIT3_U,         GGML_TYPE_AIT3_U,          false, false, 3.12500 },
    { "ait3m",    GGML_TYPE_AIT3_U,         GGML_TYPE_AIT3_U2_512,     false, false, 3.07813 },
    { "ait3v2",   GGML_TYPE_AIT3V2,         GGML_TYPE_AIT3V2,          false, false, 3.00080 },
    { "ait3v",    GGML_TYPE_AIT3V,          GGML_TYPE_AIT3V,           false, false, 3.00080 },
    { "aif25",    GGML_TYPE_AIF25_V3,       GGML_TYPE_AIF25_V3,        false, false, 2.56250 },
    { "ait25v2",  GGML_TYPE_AIT25V2,        GGML_TYPE_AIT25V2,         false, false, 2.50160 },
    { "ait25v",   GGML_TYPE_AIT25V,         GGML_TYPE_AIT25V,          false, false, 2.50781 },
    { "ait2",     GGML_TYPE_AIT2_U,         GGML_TYPE_AIT2_U,          false, false, 2.12500 },
    { "ait2m",    GGML_TYPE_AIT2_U,         GGML_TYPE_AIT2_U2_512,     false, false, 2.07813 },
    { "ait2v",    GGML_TYPE_AIT2V,          GGML_TYPE_AIT2V,           false, false, 2.00240 },
    { "ait175v",  GGML_TYPE_AIT175V,        GGML_TYPE_AIT175V,         false, false, 1.75241 },
    { "ait1v_t2b", GGML_TYPE_AIT1V_T2B,     GGML_TYPE_AIT1V_T2B,       false, false, 1.00391 },
};

} // namespace

bool amp_m5_tier_is_planned_only(const std::string & name) {
    return name == "ait15v" || name == "ait1.5v";
}

double amp_m5_planned_tier_nominal_bpw(const std::string & name) {
    return amp_m5_tier_is_planned_only(name) ? 1.502 : 0.0;
}

std::string amp_m5_tier_names() {
    std::string s;
    for (const auto & r : k_tiers) {
        if (!s.empty()) s += ", ";
        s += r.name;
    }
    return s;
}

bool amp_m5_find_tier(const std::string & name, AmpM5Tier & out, std::string * err) {
    if (name == "ait1v") {
        if (err) {
            *err = "tier 'ait1v' (legacy type 144) is retired because its layout is incompatible with v0.9.6.5+ TRI-2B; "
                   "use 'ait1v_t2b' (type 145)";
        }
        return false;
    }
    if (amp_m5_tier_is_planned_only(name)) {
        if (err) {
            *err = "tier '" + name + "' is a planned ~1.5 bpw cold-tier hook (no ggml_type/codec yet); "
                   "use 'ait175v' for encodable runs";
        }
        return false;
    }
    for (const auto & r : k_tiers) {
        if (name == r.name) {
            out.name         = r.name;
            out.t_up         = r.t_up;
            out.t_down       = r.t_down;
            out.native       = r.native;
            out.repack       = r.repack;
            out.nominal_bits = r.bits;
            return true;
        }
    }
    if (err) *err = "unknown M5 tier '" + name + "' (valid: " + amp_m5_tier_names() + ")";
    return false;
}

bool amp_m5_validate_tier(const AmpM5Tier & tier, const AmpM5ExpertShape & shape, std::string * err) {
    struct Mat { const char * what; ggml_type t; int64_t K; int64_t M; };
    const Mat mats[2] = {
        { "ffn_up_exps",   tier.t_up,   shape.latent, shape.ff     },
        { "ffn_down_exps", tier.t_down, shape.ff,     shape.latent },
    };
    for (const Mat & m : mats) {
        if (m.t == GGML_TYPE_AIT1V_T2B) {
            if (err) {
                *err = std::string("tier '") + tier.name + "' (" + m.what + "): " + ggml_type_name(m.t) +
                       " (type 145) does not have a native Vernier encoder yet; pick a supported tier (e.g. ait175v..ait35v2)";
            }
            return false;
        }
        std::string why;
        if (!amp_is_type_compatible_for_shape(m.t, m.K, m.M, shape.n_expert, &why)) {
            if (err) {
                *err = std::string("tier '") + tier.name + "': " + ggml_type_name(m.t) + " does not fit " + m.what +
                       " (K=" + std::to_string((long long) m.K) + ", M=" + std::to_string((long long) m.M) + "): " + why +
                       ". Pick a tier whose type fits both matrices; Vernier (ait175v..ait35v2), 256-wide formats (aif25, aif35) and _U formats fit K % 256 == 0 (M % 16 == 0); "
                       "512-wide shared-header formats (*_U2_512, ait4v, ait5v) require K % 512 == 0";
            }
            return false;
        }
        // native MXFP4 / NVFP4 blocks: K must be a whole number of blocks; amp_exact_tensor_nbytes already refused
        // otherwise (returns 0), so reaching here means the byte count is real.
        if (amp_exact_tensor_nbytes(m.t, m.K, m.M, 1) == 0) {
            if (err) {
                *err = std::string("tier '") + tier.name + "': " + ggml_type_name(m.t) + " has no valid byte size for " + m.what;
            }
            return false;
        }
    }
    if (tier.repack && (shape.latent % 64 != 0 || shape.ff % 64 != 0)) {
        if (err) *err = std::string("tier '") + tier.name + "': NVFP4 needs both K values to be multiples of 64";
        return false;
    }
    return true;
}

bool amp_m5_check_tier_policy(const AmpM5Tier & tier, const AmpM5ExpertShape & shape, const std::string & arch,
                              bool allow_exp_formats, bool allow_aif35_experts, std::string * err) {
    struct Mat { const char * what; ggml_type t; int64_t K; };
    const Mat mats[2] = {
        { "ffn_up_exps",   tier.t_up,   shape.latent },
        { "ffn_down_exps", tier.t_down, shape.ff     },
    };
    for (const Mat & m : mats) {
        if (m.t == GGML_TYPE_AIT1V_T2B) {
            if (err) {
                *err = std::string("tier '") + tier.name + "' (" + m.what + "): " + ggml_type_name(m.t) +
                       " (type 145) does not have a native Vernier encoder yet; pick a supported tier (e.g. ait175v..ait35v2)";
            }
            return false;
        }
        std::string why;
        if (!amp_fmt_is_allowed(m.t, arch, m.K, allow_exp_formats, &why)) {
            if (err) *err = std::string("tier '") + tier.name + "' (" + m.what + "): " + why;
            return false;
        }
        if (!allow_aif35_experts && (m.t == GGML_TYPE_AIF35_V3 || m.t == GGML_TYPE_AIF35_V3_128)) {
            if (err) {
                *err = std::string("tier '") + tier.name + "' (" + m.what + ") uses " + ggml_type_name(m.t) +
                       ", which is not yet supported by the runtime MoE expert cache; use aif25/mx4/nv4 or pass --allow-aif35-experts to override";
            }
            return false;
        }
    }
    return true;
}

uint64_t amp_m5_tier_expert_bytes(const AmpM5Tier & tier, const AmpM5ExpertShape & shape) {
    if (!amp_m5_validate_tier(tier, shape, nullptr)) return 0;
    return (uint64_t) amp_exact_tensor_nbytes(tier.t_up,   shape.latent, shape.ff,     1) +
           (uint64_t) amp_exact_tensor_nbytes(tier.t_down, shape.ff,     shape.latent, 1);
}

// ---------------------------------------------------------------------------------------------
// MXFP4 -> NVFP4
// ---------------------------------------------------------------------------------------------

float amp_m5_ue4m3_to_f32(uint8_t x) {
    const uint32_t u = (x == 0x7Fu) ? 0u : (uint32_t) (x & 0x7Fu);
    if (u < 8u) {
        return (float) std::ldexp((double) u, -10);
    }
    return (float) std::ldexp(1.0 + (double) (u & 7u) / 8.0, (int) (u >> 3) - 8);
}

int amp_m5_pow2_to_ue4m3(int p, bool allow_subnormal) {
    if (p >= -7 && p <= 7) {
        return (p + 8) << 3; // exponent field p+8 in [1, 15], mantissa 0
    }
    if (allow_subnormal) {
        if (p == -8)  return 4;
        if (p == -9)  return 2;
        if (p == -10) return 1;
    }
    return -1;
}

namespace {

constexpr int MX_BLOCK_BYTES = 17;
constexpr int NV_BLOCK_BYTES = 36;

// Sum over the 32 nibbles of the squared doubled-E2M1 value (the value is kv * 2^(code-128)).
const int k_kv2[16] = { 0, 1, 4, 9, 16, 36, 64, 144, 0, 1, 4, 9, 16, 36, 64, 144 };

inline bool block_live(const uint8_t * blk) {
    for (int j = 1; j <= 16; ++j) {
        if ((blk[j] & 0x07) != 0 || (blk[j] & 0x70) != 0) return true;
    }
    return false;
}

inline double block_kv2(const uint8_t * blk) {
    double s = 0.0;
    for (int j = 1; j <= 16; ++j) s += (double) (k_kv2[blk[j] & 0x0F] + k_kv2[blk[j] >> 4]);
    return s;
}

struct Window { int lo; int hi; };

inline Window window_for(bool allow_subnormal) {
    return { allow_subnormal ? -10 : -7, 7 };
}

// chooses t (stored exponent = true exponent + t); see header.
int choose_shift(AmpM5ShiftMode mode, int pmin, int pmax, const Window & w) {
    if (mode != AMP_M5_SHIFT_POW2) return 0;
    if (pmin >= w.lo && pmax <= w.hi) return 0;
    const int width = w.hi - w.lo;
    if (pmax - pmin <= width) {
        const int t_min = w.lo - pmin; // smallest t keeping the lowest block in the window
        const int t_max = w.hi - pmax; // largest t keeping the highest block in the window
        if (t_min > 0) return t_min;
        if (t_max < 0) return t_max;
        return 0;
    }
    // Too wide: keep the top of the range (the weights that matter) three binades under the ceiling, lose the bottom.
    return (w.hi - 3) - pmax;
}

} // namespace

bool amp_m5_mxfp4_analyze(const uint8_t * src, int64_t K, int64_t M, AmpM5ShiftMode mode,
                          bool allow_subnormal, AmpM5RepackReport & rep, std::string * err) {
    rep = {};
    if (!src || K <= 0 || M <= 0 || (K % 64) != 0) {
        if (err) *err = "mxfp4 analyze: K must be a positive multiple of 64 (NVFP4 block) and src non-null";
        return false;
    }
    const int64_t nb_row = K / 32;
    const Window  w      = window_for(allow_subnormal);

    int pmin = 1 << 20, pmax = -(1 << 20);
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t b = 0; b < nb_row; ++b) {
            const uint8_t * blk = src + ((size_t) r * (size_t) nb_row + (size_t) b) * MX_BLOCK_BYTES;
            ++rep.n_blocks;
            if (!block_live(blk)) continue;
            if (blk[0] == 0xFF) {
                if (err) *err = "mxfp4 analyze: E8M0 NaN scale (0xFF) on a live block";
                return false;
            }
            ++rep.n_live;
            const int p = (int) blk[0] - 128;
            pmin = std::min(pmin, p);
            pmax = std::max(pmax, p);
            rep.min_code = std::min(rep.min_code, (int) blk[0]);
            rep.max_code = std::max(rep.max_code, (int) blk[0]);
        }
    }
    if (rep.n_live == 0) { // an all-zero matrix repacks exactly with scale code 0
        rep.min_code = rep.max_code = 0;
        rep.exact = true;
        return true;
    }
    rep.spread     = rep.max_code - rep.min_code;
    rep.shift_pow2 = choose_shift(mode, pmin, pmax, w);
    rep.needs_scale = rep.shift_pow2 != 0;

    // Count inexact blocks and the energy they lose (all relative to the top block so nothing underflows).
    double total = 0.0, lost = 0.0;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t b = 0; b < nb_row; ++b) {
            const uint8_t * blk = src + ((size_t) r * (size_t) nb_row + (size_t) b) * MX_BLOCK_BYTES;
            if (!block_live(blk)) continue;
            const int    p   = (int) blk[0] - 128;
            const int    pp  = p + rep.shift_pow2;
            const double kv2 = block_kv2(blk);
            const double e   = std::ldexp(kv2, 2 * (p - pmax));
            total += e;
            if (pp < w.lo) {
                ++rep.n_flushed;
                lost += e;
            } else if (pp > w.hi) {
                ++rep.n_saturated;
                const double d = std::ldexp(1.0, p - pmax) - std::ldexp(1.0, w.hi - rep.shift_pow2 - pmax);
                lost += d * d * kv2;
            }
        }
    }
    rep.energy_lost_rel = total > 0.0 ? lost / total : 0.0;
    rep.exact = (rep.n_flushed == 0 && rep.n_saturated == 0);
    return true;
}

bool amp_m5_mxfp4_to_nvfp4(const uint8_t * src, int64_t K, int64_t M, AmpM5ShiftMode mode,
                           bool allow_subnormal, uint8_t * dst, AmpM5RepackReport & rep, std::string * err) {
    if (!dst) {
        if (err) *err = "mxfp4 repack: dst is null";
        return false;
    }
    if (!amp_m5_mxfp4_analyze(src, K, M, mode, allow_subnormal, rep, err)) return false;

    const Window  w        = window_for(allow_subnormal);
    const int64_t nb_row   = K / 32;
    const int64_t nv_row   = K / 64;
    const int     top_code = amp_m5_pow2_to_ue4m3(w.hi, allow_subnormal);

    for (int64_t r = 0; r < M; ++r) {
        for (int64_t nb = 0; nb < nv_row; ++nb) {
            uint8_t * out = dst + ((size_t) r * (size_t) nv_row + (size_t) nb) * NV_BLOCK_BYTES;
            for (int h = 0; h < 2; ++h) { // the two MXFP4 blocks inside this 64-weight NVFP4 block
                const uint8_t * blk = src + ((size_t) r * (size_t) nb_row + (size_t) (2 * nb + h)) * MX_BLOCK_BYTES;
                uint8_t el[32];
                for (int j = 0; j < 16; ++j) {
                    el[j]      = blk[1 + j] & 0x0F;
                    el[j + 16] = blk[1 + j] >> 4;
                }
                int code = 0;
                if (block_live(blk)) {
                    const int pp = ((int) blk[0] - 128) + rep.shift_pow2;
                    if (pp < w.lo) {
                        code = 0;
                        std::memset(el, 0, sizeof(el)); // flushed: deterministic zero block
                    } else if (pp > w.hi) {
                        code = top_code;                // saturated
                    } else {
                        code = amp_m5_pow2_to_ue4m3(pp, allow_subnormal);
                    }
                }
                for (int s = 0; s < 2; ++s) { // two 16-weight sub-blocks per MXFP4 block
                    const int sub = 2 * h + s;
                    out[sub] = (uint8_t) code;
                    for (int j = 0; j < 8; ++j) {
                        out[4 + sub * 8 + j] = (uint8_t) (el[s * 16 + j] | (el[s * 16 + j + 8] << 4));
                    }
                }
            }
        }
    }
    return true;
}

} // namespace amp
