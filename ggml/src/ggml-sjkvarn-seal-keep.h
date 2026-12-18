#pragma once

// Mixed-precision SJ-KVaRN seal (SEALTOP5, phase 1 quality-only emulation):
// shared host/device helpers for percentage -> keep-count conversion, outlier score
// parsing/ordering, deterministic top-K selection, and 128-bit kept-row mask indexing.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__
#define SJKVARN_SK_HD __host__ __device__
#else
#define SJKVARN_SK_HD
#endif

namespace ggml_sj_kvarn {
namespace seal_keep {

constexpr int MAX_G = 128;

enum score_mode : int {
    SCORE_MAXABS = 0,
    SCORE_L2     = 1,
};

inline const char * score_mode_name(score_mode m) {
    return m == SCORE_L2 ? "l2" : "maxabs";
}

// Strict parser for LLAMA_SJKVARN_SEAL_KEEP_EMU: unset/""/"0" -> false, "1" -> true.
inline bool parse_emu(const char * s, bool & out) {
    if (s == nullptr || s[0] == '\0' || strcmp(s, "0") == 0) {
        out = false;
        return true;
    }
    if (strcmp(s, "1") == 0) {
        out = true;
        return true;
    }
    return false;
}

// Strict parser for LLAMA_SJKVARN_SEAL_KEEP_PCT: unset/"" -> 0.0, else finite decimal in [0, 100].
inline bool parse_pct(const char * s, double & out) {
    if (s == nullptr || s[0] == '\0') {
        out = 0.0;
        return true;
    }
    char * end = nullptr;
    const double v = strtod(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v) || v < 0.0 || v > 100.0) {
        return false;
    }
    out = v;
    return true;
}

// Strict parser for LLAMA_SJKVARN_SEAL_KEEP_SCORE: unset/""/"maxabs" -> SCORE_MAXABS, "l2" -> SCORE_L2.
inline bool parse_score(const char * s, score_mode & out) {
    if (s == nullptr || s[0] == '\0' || strcmp(s, "maxabs") == 0) {
        out = SCORE_MAXABS;
        return true;
    }
    if (strcmp(s, "l2") == 0) {
        out = SCORE_L2;
        return true;
    }
    return false;
}

// Exact number of K rows kept per G-row group for target percentage pct in [0, 100].
// At G = 128: P=0 -> 0, P=2 -> 3 (2.34%), P=5 -> 6 (4.69%), P=10 -> 13 (10.16%), P=100 -> 128.
inline int keep_count(int G, double pct) {
    if (G <= 0 || pct <= 0.0) {
        return 0;
    }
    if (pct >= 100.0) {
        return G;
    }
    const int k = (int) std::lround((double) G * pct / 100.0);
    return std::max(1, std::min(G, k));
}

SJKVARN_SK_HD inline double sanitize_score(double s) {
#if defined(__CUDA_ARCH__)
    return isnan(s) ? -INFINITY : s;
#else
    return std::isnan(s) ? -INFINITY : s;
#endif
}

// Strict total order on (score descending, token index ascending).
SJKVARN_SK_HD inline bool score_beats(double score_a, int idx_a, double score_b, int idx_b) {
    return score_a > score_b || (score_a == score_b && idx_a < idx_b);
}

SJKVARN_SK_HD inline bool mask_test(uint64_t m0, uint64_t m1, int t) {
    return t < 64 ? (((m0 >> t) & 1ULL) != 0ULL) : (((m1 >> (t - 64)) & 1ULL) != 0ULL);
}

SJKVARN_SK_HD inline int popcnt64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return __popcll((unsigned long long) x);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int c = 0;
    while (x != 0ULL) {
        x &= (x - 1ULL);
        ++c;
    }
    return c;
#endif
}

// Compact slot index (0 .. k_keep - 1) of kept token t in ascending token order.
SJKVARN_SK_HD inline int mask_slot(uint64_t m0, uint64_t m1, int t) {
    if (t < 64) {
        const uint64_t below = t == 0 ? 0ULL : ((1ULL << t) - 1ULL);
        return popcnt64(m0 & below);
    }
    const int s = t - 64;
    const uint64_t below = s == 0 ? 0ULL : ((1ULL << s) - 1ULL);
    return popcnt64(m0) + popcnt64(m1 & below);
}

// Host reference top-K selector matching the CUDA kernel's exact rank-count order.
// Writes m0/m1 and (if kept_toks != nullptr) the k_keep kept token indices in ascending order.
inline int select_top_k(const double * scores, int G, int k_keep, uint64_t & m0, uint64_t & m1, uint8_t * kept_toks) {
    m0 = 0ULL;
    m1 = 0ULL;
    if (G <= 0 || k_keep <= 0) {
        return 0;
    }
    if (G > MAX_G) {
        G = MAX_G;
    }
    if (k_keep > G) {
        k_keep = G;
    }
    double clean[MAX_G];
    for (int t = 0; t < G; ++t) {
        clean[t] = sanitize_score(scores[t]);
    }
    int cnt = 0;
    for (int t = 0; t < G; ++t) {
        int rank = 0;
        for (int j = 0; j < G; ++j) {
            if (score_beats(clean[j], j, clean[t], t)) {
                ++rank;
            }
        }
        if (rank < k_keep) {
            if (t < 64) {
                m0 |= (1ULL << t);
            } else {
                m1 |= (1ULL << (t - 64));
            }
            if (kept_toks != nullptr) {
                kept_toks[cnt] = (uint8_t) t;
            }
            ++cnt;
        }
    }
    return cnt;
}

// Phase-1 EMU does not serialize side-buffer masks/TQ6 payloads yet: restoring sealed body records
// under positive-P EMU would silently drop substitutions or reuse stale TQ6 keys.
inline bool should_reject_state_restore(bool emu, double pct, uint32_t n_rec) {
    return emu && pct > 0.0 && n_rec > 0;
}

inline bool state_restore_blocked_by_env(uint32_t n_rec) {
    if (n_rec == 0) {
        return false;
    }
    bool emu = false;
    double pct = 0.0;
    const bool ok_emu = parse_emu(getenv("LLAMA_SJKVARN_SEAL_KEEP_EMU"), emu);
    const bool ok_pct = parse_pct(getenv("LLAMA_SJKVARN_SEAL_KEEP_PCT"), pct);
    if (!ok_emu || !ok_pct) {
        return true; // fail closed on invalid env when sealed records are restored
    }
    return should_reject_state_restore(emu, pct, n_rec);
}

} // namespace seal_keep
} // namespace ggml_sj_kvarn
