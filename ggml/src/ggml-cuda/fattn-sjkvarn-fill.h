#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

// Costs are in 16-position strip units, not measured time. Two strips cover block setup or a combine launch.
static inline double ggml_cuda_sj_fill_cost(int parallel_blocks, int nsm, int occupancy, int ntiles_dst,
                                          int n_kv, int kv_splits, int64_t nrows) {
    const int64_t capacity = int64_t(nsm)*occupancy;
    const int64_t blocks = int64_t(ntiles_dst)*parallel_blocks;
    const int64_t waves = (blocks + capacity - 1)/capacity;
    const int64_t split_positions = int64_t(16)*kv_splits*parallel_blocks;
    const int64_t strips = (n_kv + split_positions - 1)/split_positions;
    // Estimate 16 partial-row reductions per strip; the combine has one 256-thread block per output row.
    const double combine = parallel_blocks > 1 ? 2.0 + ((nrows + int64_t(nsm) - 1)/nsm)*(parallel_blocks/16.0) : 0.0;
    return waves*(2.0 + strips) + combine;
}

static inline int ggml_cuda_sj_fill_split(int nsm, int occupancy, int ntiles_dst, int ntiles_kv,
                                         int n_kv, int kv_splits, int64_t nrows) {
    // Cover every SM when the KV tile limit permits it, then minimize the estimated cost.
    const int cover = (nsm - 1)/ntiles_dst + 1;
    const int first = cover < ntiles_kv ? cover : ntiles_kv;
    int best = first;
    double cost_best = ggml_cuda_sj_fill_cost(best, nsm, occupancy, ntiles_dst, n_kv, kv_splits, nrows);
    for (int p = first + 1; p <= ntiles_kv; ++p) {
        const double cost = ggml_cuda_sj_fill_cost(p, nsm, occupancy, ntiles_dst, n_kv, kv_splits, nrows);
        if (cost < cost_best) {
            best = p;
            cost_best = cost;
        }
    }
    return best;
}

// Wave-filling KV split count (GGML_CUDA_SJ_WAVEFILL=1, default off).
// Runtime state, per-instance occupancy cache, and once-per-(kernel, tiles) logger live in fattn.cu.
bool ggml_cuda_sj_wavefill_enabled();
int  ggml_cuda_fattn_cached_occupancy(int device, const void * kernel, int nthreads, size_t nbytes_shared);
void ggml_cuda_sj_wavefill_log_once(const char * kernel_name, int tiles, int splits_before, int splits_after,
                                    double waves_before, double waves_after);

static constexpr int GGML_CUDA_SJ_WAVEFILL_TARGET_PCT = 97;
static constexpr int GGML_CUDA_SJ_WAVEFILL_MAX_WAVES  = 4;

// Combine-cost upper bound on split count:
// - never exceeds the combine kernel's dynamic shared memory budget (parallel_blocks * sizeof(float2) <= smpb)
// - always permits filling wave 1 (pb_one_wave)
// - beyond wave 1, bounds total partial-write + combine-read bytes to <= 15% of 4/4 KV body read bytes
//   and caps total waves at GGML_CUDA_SJ_WAVEFILL_MAX_WAVES.
static inline int ggml_cuda_sj_wavefill_combine_cap(
        int wave_cap, int tiles_eff, int64_t sum_nkv, int ne12, int head_dim,
        int64_t nrows_combine, size_t combine_smem_limit) {
    const int pb_smem_cap = std::max(1, (int) (combine_smem_limit / (2 * sizeof(float))));
    const int safe_tiles  = std::max(1, tiles_eff);
    const int pb_one_wave = std::max(1, wave_cap / safe_tiles);
    const int pb_wave_cap = std::max(1, (GGML_CUDA_SJ_WAVEFILL_MAX_WAVES * wave_cap) / safe_tiles);
    // 4/4 SJ-KVaRN reads ~head_dim bytes/key across K+V per KV head (4 bits/elem x 2 tensors).
    // Each split writes and combine reads nrows_combine * (head_dim*4 + 8) bytes of partials + meta.
    const double kv_bytes       = (double) std::max<int64_t>(1, sum_nkv) * (double) std::max(1, ne12) * (double) std::max(1, head_dim);
    const double comb_per_split = 2.0 * (double) std::max<int64_t>(1, nrows_combine) * (double) (head_dim * 4 + 8);
    const int pb_traffic_cap    = (int) ((0.15 * kv_bytes) / comb_per_split);
    const int pb_cost_cap       = std::max(pb_one_wave, std::min(pb_traffic_cap, pb_wave_cap));
    return std::min(pb_smem_cap, pb_cost_cap);
}

// Single-stream / uniform-tile wave-fill split selector:
// Finds the smallest wave count within [min_pb, pb_cap] whose final wave is >= 97% full,
// taking the fullest split count inside that wave (so a 100% wave 1 is never reduced to 97.6%).
// Each split receives at least one full kv_tile_keys tile of real keys (floor(n_kv / kv_tile_keys)).
// If no candidate within pb_cap reaches 97%, picks the candidate with the fullest final wave (ties: smallest pb).
static inline int ggml_cuda_sj_wavefill_split(
        int nsm, int ctas_per_sm, int tiles, int64_t n_kv, int kv_tile_keys,
        int ne12, int head_dim, int64_t nrows_combine, size_t combine_smem_limit,
        int min_pb = 1) {
    const int wave_cap   = std::max(1, nsm * std::max(1, ctas_per_sm));
    const int safe_tiles = std::max(1, tiles);
    const int pb_kv_cap  = std::max(1, (int) (n_kv / std::max(1, kv_tile_keys)));
    const int pb_comb    = ggml_cuda_sj_wavefill_combine_cap(
        wave_cap, safe_tiles, n_kv, ne12, head_dim, nrows_combine, combine_smem_limit);
    const int pb_cap = std::max(1, std::min(pb_kv_cap, pb_comb));
    const int pb_lo  = std::min(std::max(1, min_pb), pb_cap);

    int best_pb = pb_lo;
    int best_last_wave = -1;
    int hit_waves = 0;
    for (int pb = pb_lo; pb <= pb_cap; ++pb) {
        const int64_t blocks = int64_t(safe_tiles) * pb;
        const int nwaves     = (int) ((blocks + wave_cap - 1) / wave_cap);
        const int rem        = (int) (blocks % wave_cap);
        const int last_wave  = rem == 0 ? wave_cap : rem;
        if (hit_waves > 0) {
            if (nwaves > hit_waves) {
                break;
            }
            if (last_wave > best_last_wave) {
                best_last_wave = last_wave;
                best_pb = pb;
            }
            continue;
        }
        if (int64_t(100) * last_wave >= int64_t(GGML_CUDA_SJ_WAVEFILL_TARGET_PCT) * wave_cap) {
            hit_waves = nwaves;
            best_last_wave = last_wave;
            best_pb = pb;
            continue;
        }
        if (last_wave > best_last_wave) {
            best_last_wave = last_wave;
            best_pb = pb;
        }
    }
    return best_pb;
}

// Multi-stream wave-fill split selector (fattn-sjkvarn-ms / fattn-sjkvarn-msf):
// Evaluates the exact active CTA count sum_s(ne12 * pb_s) across all ns streams in the single launch,
// capping each stream to floor(n_kv_s[s] / kv_tile_keys) so every split scans >= 1 full KV tile of real keys.
static inline int ggml_cuda_sj_wavefill_ms_split(
        int nsm, int ctas_per_sm, int ne12, const int32_t * n_kv_s, int ns, int32_t max_nkv,
        int kv_tile_keys, int head_dim, int64_t nrows_combine, size_t combine_smem_limit,
        int32_t * pb_s_out, int * active_blocks_out = nullptr) {
    const int wave_cap   = std::max(1, nsm * std::max(1, ctas_per_sm));
    const int safe_tile  = std::max(1, kv_tile_keys);
    const int safe_maxkv = std::max(1, (int) max_nkv);
    int64_t sum_nkv = 0;
    for (int s = 0; s < ns; ++s) {
        sum_nkv += n_kv_s[s];
    }
    const int tiles_eff = std::max(ne12, (int) std::llround((double) ne12 * (double) sum_nkv / (double) safe_maxkv));
    const int pb_kv_cap = std::max(1, safe_maxkv / safe_tile);
    const int pb_comb   = ggml_cuda_sj_wavefill_combine_cap(
        wave_cap, tiles_eff, sum_nkv, ne12, head_dim, nrows_combine, combine_smem_limit);
    const int pb_cap = std::max(1, std::min(pb_kv_cap, pb_comb));

    auto eval_active = [&](int pb_test) -> int {
        int active = 0;
        for (int s = 0; s < ns; ++s) {
            const int cap_s = std::max(1, (int) n_kv_s[s] / safe_tile);
            int pbs = (int) std::ceil((double) pb_test * (double) n_kv_s[s] / (double) safe_maxkv);
            pbs = std::max(1, std::min(pbs, std::min(pb_test, cap_s)));
            active += ne12 * pbs;
        }
        return active;
    };

    int best_pb = 1;
    int best_last_wave = -1;
    int hit_waves = 0;
    for (int pb_test = 1; pb_test <= pb_cap; ++pb_test) {
        const int active    = eval_active(pb_test);
        const int nwaves    = (active + wave_cap - 1) / wave_cap;
        const int rem       = active % wave_cap;
        const int last_wave = rem == 0 ? wave_cap : rem;
        if (hit_waves > 0) {
            if (nwaves > hit_waves) {
                break;
            }
            if (last_wave > best_last_wave) {
                best_last_wave = last_wave;
                best_pb = pb_test;
            }
            continue;
        }
        if (int64_t(100) * last_wave >= int64_t(GGML_CUDA_SJ_WAVEFILL_TARGET_PCT) * wave_cap) {
            hit_waves = nwaves;
            best_last_wave = last_wave;
            best_pb = pb_test;
            continue;
        }
        if (last_wave > best_last_wave) {
            best_last_wave = last_wave;
            best_pb = pb_test;
        }
    }

    int pb_max = 1;
    int active_final = 0;
    for (int s = 0; s < ns; ++s) {
        const int cap_s = std::max(1, (int) n_kv_s[s] / safe_tile);
        int pbs = (int) std::ceil((double) best_pb * (double) n_kv_s[s] / (double) safe_maxkv);
        pbs = std::max(1, std::min(pbs, std::min(best_pb, cap_s)));
        pb_s_out[s] = pbs;
        active_final += ne12 * pbs;
        if (pbs > pb_max) {
            pb_max = pbs;
        }
    }
    if (active_blocks_out != nullptr) {
        *active_blocks_out = active_final;
    }
    return pb_max;
}
