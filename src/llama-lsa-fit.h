#pragma once

// LLAMA_LSA_RESIDENT=auto (opt-in, LSA only): pick how much of the LSA layers' sealed KV body stays on the card from
// the VRAM that is left after the model, the rest of the KV cache and the compute buffers still to come. Pure function
// (no ggml, no I/O) so tests/test-lsa-resident-fit.cpp can check it for 8/12/24 GB cards.
//
// Card cost of residency is linear in the share s of records that get a slot: fixed + s*slots_full (fixed = the per-
// record tables every resident layer keeps on the card; slots_full = the slot bytes if every record had one).
// Measured cost of a smaller share (rs3, 3/2t 128-token union pick at 50% keep, 98K, PCIe 3.0 x16): 80% on card about
// +0.5 ms/token, 65% +2.3 ms, 55% +8 ms; so the target is >= 80% and anything below is logged as a slow fit.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

struct llama_lsa_resident_fit_in {
    int64_t free_bytes   = 0;   // device free now (weights already loaded)
    int64_t reserve_bytes = 0;  // compute buffers + VRAM margin that still have to fit after the KV cache
    int64_t compute_bytes = -1; // hard floor for compute buffers alone (no margin): the non-resident fall-back is only
                                // taken when free - other - compute >= body; -1 = reserve_bytes (fall-back never fits)
    int64_t other_bytes  = 0;   // KV the card holds anyway (tail rings, other layers, edge tier, metadata)
    int64_t body_bytes   = 0;   // all residency-eligible sealed bodies together, on-card size when residency is off
    int64_t fixed_bytes  = 0;   // card bytes residency adds regardless of share (per-record tables)
    int64_t slots_full   = 0;   // card slot bytes at share 1.0
    double  need_share   = 0.0; // share one decode row reads at full context (sinks + window + keep, x1.25); below = thrash
    double  target_share = 0.80;
    int64_t host_avail   = -1;  // MemAvailable in bytes, -1 = unknown (no host check)
    int64_t host_floor   = 5ll << 30; // RAM fit rule: leave 5 GiB free after the pinned master
    bool    dry_run      = false; // memory projection without allocation (fit pass): report the target share
    // Below need_share the default is the non-resident path (bodies on the card, output == residency off): auto never
    // trades quality for speed on its own (af1: 40% on card thrashes, 43.7 vs 14.4 ms/token non-resident).
    // LLAMA_LSA_RESIDENT_LOWER_KEEP=1 (opt-in, lossy; old name LLAMA_LSA_RESIDENT_KEEP_FIT): lower the keep fraction until
    // one row's read set fits the slots, never under keep_min; if even keep_min does not fit, non-resident as above
    bool    keep_fit     = false;
    double  keep_now     = 0.0;   // keep fraction of the full context the pick uses now (absolute keep: keep/kv)
    double  keep_min     = 0.25;
    int64_t keep_min_cells = 0;   // optional hard floor in cells for keep_fit (0 = fractional keep_min only)
    int64_t kv_size      = 0;     // full context cells, used to convert keep_min_cells into a fraction floor
    double  fixed_share  = 0.0;   // (sinks + window)/kv: cells every row reads regardless of keep
    // Auto stage (record pages, LLAMA_LSA_RESIDENT_AUTO_STAGE, default on under auto): when the slot pool is kept below
    // one step's read set (thrash), size one on-card stage per buffer for the records past the slots. Its records are
    // copied in each resolve at page-copy speed instead of read over the bus by the attention kernel (kf3 pool_lo: ~18
    // MiB/layer/step past the slots at ~3.4 GB/s). All layers of a buffer share it, so a stage record costs 1/layers of a
    // slot record. Same bytes, so output never depends on it.
    bool    stage_auto   = false;
    bool    stage_all    = false; // one shared stage holds the worst-case read set (all records); never changes keep
    int64_t records      = 0;     // records per layer (stage sizing unit)
    int64_t stage_rec_bytes = 0;  // card bytes of one stage record (0 = no stage possible)
    int64_t stage_copies    = 1;  // stages of that size on the card (2 with GGML_CUDA_LSA_STAGE_AHEAD, auto stage only)
    int64_t stage_max    = 4096;  // cap on stage records
};

struct llama_lsa_resident_fit_out {
    bool        on    = false; // false = bodies stay on the card (byte-identical to residency off)
    double      share = 0.0;   // share of records with a card slot when on
    int64_t     card_bytes = 0; // fixed + share*slots_full when on, body_bytes when off
    double      keep_cap = 0.0; // keep_fit: cap on the keep fraction (0 = no cap); never above keep_now
    bool        thrash = false; // on, below the read set, because the non-resident fall-back does not fit the card
    int64_t     stage_records = 0; // full stage, or stage_auto + thrash; its bytes are inside card_bytes
    std::string why;
};

static inline llama_lsa_resident_fit_out llama_lsa_resident_fit(const llama_lsa_resident_fit_in & in) {
    constexpr double MiB = 1024.0*1024.0;
    llama_lsa_resident_fit_out out;
    char buf[640];
    auto off = [&](std::string reason) {
        out.on = false; out.share = 0.0; out.card_bytes = in.body_bytes; out.stage_records = 0; out.why = std::move(reason);
        return out;
    };
    if (in.body_bytes <= 0 || in.slots_full <= 0) {
        return off("no residency-eligible LSA layer: bodies stay on the card");
    }
    const double target = std::min(1.0, std::max(0.0, in.target_share));
    int64_t stage_bytes = 0;
    int64_t slots_min = 0;
    if (in.stage_all) {
        if (in.records <= 0 || in.stage_rec_bytes <= 0 || in.records > INT64_MAX/in.stage_rec_bytes) {
            return off("invalid full-stage size: bodies stay on the card");
        }
        stage_bytes = in.records*in.stage_rec_bytes;
        slots_min = in.slots_full/in.records + (in.slots_full % in.records != 0);
    }
    if (in.dry_run) {
        out.on = target < 1.0; out.share = target;
        out.card_bytes = out.on ? in.fixed_bytes + std::max(slots_min, (int64_t) std::ceil(target*in.slots_full)) + stage_bytes : in.body_bytes;
        out.stage_records = out.on && in.stage_all ? in.records : 0;
        snprintf(buf, sizeof(buf), "memory projection: target share %.0f%% (%.0f MiB on the card)", 100.0*target, out.card_bytes/MiB);
        out.why = buf;
        return out;
    }
    const int64_t room_full = in.free_bytes - in.reserve_bytes - in.other_bytes;
    if (room_full >= in.body_bytes) {
        snprintf(buf, sizeof(buf), "whole body fits: %.0f MiB free - %.0f reserve - %.0f other KV = %.0f MiB >= %.0f MiB body; bodies stay on the card",
            in.free_bytes/MiB, in.reserve_bytes/MiB, in.other_bytes/MiB, room_full/MiB, in.body_bytes/MiB);
        return off(buf);
    }
    if (in.host_avail >= 0 && in.host_avail - in.body_bytes < in.host_floor) {
        snprintf(buf, sizeof(buf), "pinned host master needs %.0f MiB but only %.0f MiB host RAM is available (keeps %.0f MiB free); bodies stay on the card and may not fit",
            in.body_bytes/MiB, in.host_avail/MiB, in.host_floor/MiB);
        return off(buf);
    }
    if (in.stage_all && (room_full <= in.fixed_bytes || stage_bytes > room_full - in.fixed_bytes ||
            room_full - in.fixed_bytes - stage_bytes < slots_min)) {
        return off("full stage leaves less than one CLOCK slot per layer: bodies stay on the card and may not fit");
    }
    const int64_t room = room_full - stage_bytes;
    double s = (double) (room - in.fixed_bytes)/(double) in.slots_full;
    s = std::min(s, 1.0);
    const bool none = s <= 0.0;
    s = std::max(s, 0.0);
    out.on = true;
    out.share = s;
    out.card_bytes = in.fixed_bytes + std::max(slots_min, (int64_t) std::floor(s*in.slots_full)) + stage_bytes;
    out.stage_records = in.stage_all ? in.records : 0;
    // keep_fit: one row reads 1.25*(keep + fixed_share) of the context; solve for the keep that fits the share
    char fitbuf[160] = "";
    double need = in.need_share;
    if (in.keep_fit && s < need && in.keep_now > 0.0) {
        double kmin_base = std::max(0.0, in.keep_min);
        if (in.keep_min_cells > 0 && in.kv_size > 0) {
            kmin_base = std::max(kmin_base, std::min(1.0, (double) in.keep_min_cells/(double) in.kv_size));
        }
        const double kmin = std::min(in.keep_now, kmin_base);
        const double kfit = std::max(kmin, std::min(in.keep_now, s/1.25 - in.fixed_share));
        if (kfit < in.keep_now) {
            out.keep_cap = kfit;
            need = kfit > kmin ? s : std::min(1.0, 1.25*(kfit + in.fixed_share)); // solved: read set == share exactly
            snprintf(fitbuf, sizeof(fitbuf), "; keep lowered %.1f%% -> %.1f%% of the context%s (LLAMA_LSA_RESIDENT_LOWER_KEEP, lossy)",
                100.0*in.keep_now, 100.0*kfit, kfit <= kmin && s < need ? " (floor)" : " so one step's reads fit");
        }
    }
    const int64_t cfloor = in.compute_bytes >= 0 ? in.compute_bytes : in.reserve_bytes;
    const int64_t fb_room = in.free_bytes - in.other_bytes - cfloor;
    if (s < need && fb_room < in.body_bytes) {
        // the non-resident bodies do not fit next to the compute buffers either: falling back would fail to allocate on
        // a real card, so keep the slot pool (same output as residency off, only slower) and say so
        snprintf(buf, sizeof(buf), "%.1f%% of records on the card (%.0f MiB room vs %.0f MiB body), below the %.1f%% one step reads at keep %.1f%%; "
            "the non-resident fall-back does not fit either (%.0f MiB free - %.0f other KV - %.0f compute = %.0f MiB < %.0f MiB body): "
            "keeping the slot pool, output unchanged but SLOW (af1: 40%% on card = 3x); lower the context%s",
            100.0*s, room/MiB, in.body_bytes/MiB, 100.0*need, 100.0*(out.keep_cap > 0.0 ? out.keep_cap : in.keep_now),
            in.free_bytes/MiB, in.other_bytes/MiB, cfloor/MiB, fb_room/MiB, in.body_bytes/MiB,
            in.keep_fit ? "" : " or set LLAMA_LSA_RESIDENT_LOWER_KEEP=1 (lossy)");
        out.why = std::string(buf) + fitbuf;
        out.thrash = true;
        if (in.stage_auto && !in.stage_all && in.records > 0 && in.stage_rec_bytes > 0) {
            // stage = the read-set excess over the slots; its bytes come out of the slot room, so solve twice
            double ss = s;
            int64_t st = 0;
            const int64_t sc = std::max<int64_t>(1, in.stage_copies);
            for (int it = 0; it < 3; ++it) {
                st = std::min<int64_t>(in.stage_max, (int64_t) std::ceil(std::max(0.0, need - ss)*(double) in.records));
                ss = std::max(0.0, std::min(1.0, (double) (room - in.fixed_bytes - st*sc*in.stage_rec_bytes)/(double) in.slots_full));
            }
            if (st > 0 && room - in.fixed_bytes - st*sc*in.stage_rec_bytes > 0) {
                out.share = ss;
                out.stage_records = st;
                out.card_bytes = in.fixed_bytes + (int64_t) std::floor(ss*in.slots_full) + st*sc*in.stage_rec_bytes;
                snprintf(buf, sizeof(buf), "; stage %lld records (%.1f MiB, shared by the layers) for the reads past the slots, slots now %.1f%% "
                    "(LLAMA_LSA_RESIDENT_AUTO_STAGE=0 turns it off)", (long long) st, st*in.stage_rec_bytes/MiB, 100.0*ss);
                out.why += buf;
            }
        }
        return out;
    }
    if (s < need) {
        // auto does not lower keep by itself and does not run a thrashing slot pool: non-resident path, same output
        snprintf(buf, sizeof(buf), "%.1f%% of records would fit on the card (%.0f MiB free - %.0f reserve - %.0f other KV = %.0f MiB room vs %.0f MiB body), "
            "below the %.1f%% one step reads at keep %.1f%%%s: falling back to the non-resident path (bodies on the card: %.0f MiB, %.0f MiB free after other KV + compute)",
            100.0*s, in.free_bytes/MiB, in.reserve_bytes/MiB, in.other_bytes/MiB, room/MiB, in.body_bytes/MiB,
            100.0*need, 100.0*(out.keep_cap > 0.0 ? out.keep_cap : in.keep_now),
            out.keep_cap > 0.0 ? " even after lowering keep (LLAMA_LSA_RESIDENT_LOWER_KEEP floor)" :
            in.keep_fit ? "" : "; LLAMA_LSA_RESIDENT_LOWER_KEEP=1 lowers keep instead (lossy)", in.body_bytes/MiB, fb_room/MiB);
        out.keep_cap = 0.0;
        return off(buf);
    }
    const char * cls = none            ? "NO ROOM for slots: every record is read from host RAM (very slow); lower the context" :
                       s < target        ? "below the 80% target: slower decode (rs3 3/2t: 65% ~ +2.3 ms/token)" :
                                           "meets the 80% target (rs3 3/2t: 80% ~ +0.5 ms/token)";
    snprintf(buf, sizeof(buf), "%.1f%% of records on the card: %.0f MiB free - %.0f reserve - %.0f other KV = %.0f MiB room vs %.0f MiB body; %s",
        100.0*s, in.free_bytes/MiB, in.reserve_bytes/MiB, in.other_bytes/MiB, room/MiB, in.body_bytes/MiB, cls);
    out.why = std::string(buf) + fitbuf;
    return out;
}

// Compute reserve for the sizing above. The defaults (reserve 1536 MiB = compute + 512 margin, compute floor 1024 MiB)
// are guesses; a memory-check pass (no_alloc context, e.g. the --fit sizing run before the real context) measures the
// device's compute buffer. With a measurement (> 0) and no explicit env value, compute = measured + max(64 MiB, 5%),
// reserve = that + the default margin (reserve - compute). Explicit LLAMA_LSA_RESIDENT_RESERVE_MIB / _COMPUTE_MIB win.
struct llama_lsa_resident_reserve_out {
    int64_t reserve_bytes = 0;
    int64_t compute_bytes = 0;
    bool    measured      = false; // at least one of the two came from the measurement
    bool    margin_set    = false; // margin_bytes came from margin_override (env or --fit-target)
    int64_t margin_bytes  = 0;     // reserve - compute
};

// margin_override >= 0 replaces the default margin (def_reserve - def_compute) in the reserve, with or without a
// measurement; an explicit reserve (reserve_set) still wins over it.
inline llama_lsa_resident_reserve_out llama_lsa_resident_reserve(int64_t def_reserve, int64_t def_compute,
        bool reserve_set, bool compute_set, int64_t measured, int64_t margin_override = -1) {
    llama_lsa_resident_reserve_out out;
    out.reserve_bytes = def_reserve;
    out.compute_bytes = std::min(def_compute, def_reserve);
    const int64_t margin = margin_override >= 0 ? margin_override : std::max<int64_t>(0, def_reserve - def_compute);
    out.margin_set = margin_override >= 0 && !reserve_set;
    if (measured <= 0) {
        if (out.margin_set) {
            out.reserve_bytes = out.compute_bytes + margin;
        }
        out.margin_bytes = out.reserve_bytes - out.compute_bytes;
        return out;
    }
    const int64_t c      = measured + std::max<int64_t>(64ll << 20, measured/20);
    if (!compute_set) {
        out.compute_bytes = c;
        out.measured      = true;
    }
    if (!reserve_set) {
        out.reserve_bytes = std::max(out.compute_bytes, c + margin);
        out.measured      = true;
    }
    out.compute_bytes = std::min(out.compute_bytes, out.reserve_bytes);
    out.margin_bytes  = out.reserve_bytes - out.compute_bytes;
    return out;
}

// Runtime start-max / shrink-to-floor LSA keep controller (LLAMA_LSA_ADAPT, default on when LSA is enabled; =0 off).
// Pure function (no ggml, no I/O) so tests/test-lsa-resident-fit.cpp can verify every regime directly.
//
// Design:
//   - Starts at the maximum long-range keep supported by on-card residency (start-max).
//   - Smoothly gives back attended keep cells as context depth (n_kv) grows toward kv_size OR as live device
//     free VRAM drops toward reserve_bytes (same start-high / give-back pattern as dynamic-ub KV-loan).
//   - Enforces a hard floor in cells (keep_floor, default 51,072): keep_lr never drops below keep_floor.
//   - Quantizes (keep_lr - keep_floor) down in clean steps (step_cells) so graph shapes do not churn every token.
struct llama_lsa_adapt_in {
    int64_t kv_size             = 0;     // full context capacity in cells
    int64_t n_kv                = 0;     // current attended context length in cells
    int64_t resident_tokens     = 0;     // on-card resident KV tokens (<= 0 means whole kv_size on card)
    int64_t sinks               = 128;   // always-kept sink cells
    int64_t window              = 8192;  // always-kept recent window cells
    int64_t keep_floor          = 51072; // hard floor on long-range keep cells (never drops below this)
    int64_t keep_ceil           = 0;     // optional ceiling on starting long-range keep cells (0 = auto from resident_tokens)
    int64_t step_cells          = 4096;  // quantization step above keep_floor (<= 1 = no quantization)
    int64_t free_bytes          = -1;    // live device free VRAM in bytes (< 0 = unknown, depth-only)
    int64_t reserve_bytes       = 0;     // post-compute VRAM margin floor (at or below this, VRAM pressure = 1.0)
    int64_t pressure_span_bytes = 0;     // headroom band above reserve_bytes over which VRAM pressure ramps 0 -> 1
    bool    is_reserve          = false; // true during graph reserve: return worst-case sparse keep_lr so compute buffers never grow mid-run
};

struct llama_lsa_adapt_out {
    int64_t      keep_lr        = 0;       // resolved long-range keep cells (always >= max(0, keep_floor))
    int64_t      keep_start     = 0;       // starting max long-range keep cells for this residency/ceiling
    int64_t      attended_cells = 0;       // effective attended cells (n_kv if dense, else sinks + window + keep_lr)
    bool         dense          = false;   // true when n_kv <= sinks + window + keep_lr (no sparsity needed)
    double       p_depth        = 0.0;     // depth pressure in [0, 1]
    double       p_vram         = 0.0;     // VRAM pressure in [0, 1]
    const char * reason         = "dense"; // "dense" | "start_max" | "depth" | "vram" | "depth+vram" | "floor"
};

static inline llama_lsa_adapt_out llama_lsa_adapt_keep(const llama_lsa_adapt_in & in) {
    llama_lsa_adapt_out out;
    const int64_t kv_size    = std::max<int64_t>(0, in.kv_size);
    const int64_t n_kv       = std::max<int64_t>(0, in.n_kv);
    const int64_t sinks      = std::max<int64_t>(0, in.sinks);
    const int64_t window     = std::max<int64_t>(0, in.window);
    const int64_t keep_floor = std::max<int64_t>(0, in.keep_floor);
    const int64_t fixed      = sinks <= INT64_MAX - window ? sinks + window : INT64_MAX;
    const int64_t res        = (in.resident_tokens > 0 && kv_size > 0)
                                   ? std::min(in.resident_tokens, kv_size)
                                   : kv_size;

    // When residency is partial (res < kv_size), smoothly ramp the on-card read-set cap from res down to
    // floor(res / 1.25) across [floor(res / 1.25), res] so there is no step discontinuity at n_kv == res.
    int64_t card_cap_total = res;
    if (res > 0 && res < kv_size) {
        const int64_t res_safe = (int64_t) std::floor((double) res / 1.25);
        if (in.is_reserve) {
            // Reserve pass must cover the largest sparse keep_lr reachable at any depth (pre-swapping ceiling).
            card_cap_total = res;
        } else if (n_kv >= res) {
            card_cap_total = res_safe;
        } else if (n_kv > res_safe && res > res_safe) {
            const double t = (double) (n_kv - res_safe) / (double) (res - res_safe);
            card_cap_total = res - (int64_t) std::llround(t * (double) (res - res_safe));
        }
    }
    int64_t keep_start = card_cap_total > fixed ? card_cap_total - fixed : 0;
    if (in.keep_ceil > 0) {
        keep_start = std::min(keep_start, in.keep_ceil);
    }
    keep_start     = std::max(keep_floor, keep_start);
    out.keep_start = keep_start;

    if (in.is_reserve) {
        // Worst-case sparse keep_lr occurs at the dense->sparse crossover where fixed + keep_lr == n_kv:
        //   keep_lr_peak = keep_floor + floor(S * D / (D + S)), where S = keep_start - keep_floor, D = kv_size - (fixed + keep_floor).
        // Returning keep_lr_peak during graph reserve ensures compute buffers (top-k, gather, masks) are sized
        // for the largest sparse keep that can ever occur at runtime without growing mid-generation.
        int64_t peak = keep_floor;
        if (fixed <= INT64_MAX - keep_floor) {
            const int64_t d0 = fixed + keep_floor;
            const int64_t D  = kv_size > d0 ? (kv_size - d0) : 0;
            const int64_t S  = keep_start - keep_floor;
            if (D > 0 && S > 0) {
                peak = keep_floor + (int64_t) std::ceil(((double) S * (double) D) / ((double) D + (double) S));
            }
        }
        if (in.step_cells > 1 && peak > keep_floor) {
            peak = keep_floor + ((peak - keep_floor + in.step_cells - 1) / in.step_cells) * in.step_cells;
        }
        const int64_t max_sparse = kv_size > fixed + 1 ? kv_size - fixed - 1 : keep_floor;
        peak               = std::max(keep_floor, std::min(std::min(keep_start, max_sparse), peak));
        out.keep_lr        = peak;
        const bool dense   = (peak >= n_kv) || (fixed >= n_kv - peak);
        out.dense          = dense;
        out.attended_cells = dense ? n_kv : (fixed + peak);
        out.reason         = dense ? "dense" : "reserve_peak";
        return out;
    }

    // Depth pressure ramps linearly from d0 = fixed + keep_floor to d1 = kv_size.
    double p_depth = 0.0;
    if (fixed <= INT64_MAX - keep_floor) {
        const int64_t d0 = fixed + keep_floor;
        if (kv_size > d0 && n_kv > d0) {
            p_depth = std::min(1.0, std::max(0.0, (double) (n_kv - d0) / (double) (kv_size - d0)));
        }
    }

    // Live VRAM pressure ramps linearly from 0 at (reserve + span) to 1 at reserve.
    double p_vram = 0.0;
    if (in.free_bytes >= 0 && in.reserve_bytes >= 0) {
        if (in.free_bytes <= in.reserve_bytes) {
            p_vram = 1.0;
        } else if (in.pressure_span_bytes > 0) {
            const int64_t high = in.reserve_bytes <= INT64_MAX - in.pressure_span_bytes
                                     ? in.reserve_bytes + in.pressure_span_bytes
                                     : INT64_MAX;
            if (in.free_bytes < high) {
                p_vram = std::min(1.0, std::max(0.0, (double) (high - in.free_bytes) / (double) in.pressure_span_bytes));
            }
        }
    }

    out.p_depth = p_depth;
    out.p_vram  = p_vram;

    const double  p        = std::max(p_depth, p_vram);
    const int64_t span     = keep_start - keep_floor;
    int64_t       raw_keep = keep_start - (int64_t) std::llround(p * (double) span);
    raw_keep               = std::max(keep_floor, std::min(keep_start, raw_keep));

    int64_t keep_lr = raw_keep;
    if (in.step_cells > 1 && raw_keep > keep_floor) {
        keep_lr = keep_floor + ((raw_keep - keep_floor) / in.step_cells) * in.step_cells;
    }
    keep_lr     = std::max(keep_floor, keep_lr);
    out.keep_lr = keep_lr;

    const bool dense = (keep_lr >= n_kv) || (fixed >= n_kv - keep_lr);
    out.dense          = dense;
    out.attended_cells = dense ? n_kv : (fixed + keep_lr);

    if (dense) {
        out.reason = "dense";
    } else if (keep_lr <= keep_floor) {
        out.reason = "floor";
    } else if (p_vram > 0.0 && p_depth > 0.0) {
        out.reason = "depth+vram";
    } else if (p_vram > 0.0) {
        out.reason = "vram";
    } else if (p_depth > 0.0) {
        out.reason = "depth";
    } else {
        out.reason = "start_max";
    }
    return out;
}

// Calibrate the live VRAM pressure band (eff_reserve, eff_span) against the sampled baseline_free.
// Subtracts up to 256 MiB (capped at baseline_free/2) of expected CUDA temp-pool / cuBLAS workspace growth
// so normal first-prefill pool growth on a tightly-fitted card stays at p_vram == 0.0, while genuine external
// VRAM pressure below (eff_high) smoothly ramps p_vram from 0.0 to 1.0 at eff_reserve.
static inline void llama_lsa_adapt_vram_band(int64_t reserve_bytes, int64_t span_bytes, int64_t baseline_free,
        int64_t * eff_reserve_out, int64_t * eff_span_out) {
    int64_t eff_reserve = std::max<int64_t>(0, reserve_bytes);
    int64_t eff_span    = std::max<int64_t>(0, span_bytes);
    if (baseline_free > 0) {
        const int64_t raw_high   = eff_reserve <= INT64_MAX - eff_span ? eff_reserve + eff_span : INT64_MAX;
        const int64_t pool_slack = std::min<int64_t>(256ll << 20, baseline_free / 2);
        const int64_t adj_base   = std::max<int64_t>(0, baseline_free - pool_slack);
        const int64_t eff_high   = std::min(adj_base, raw_high);
        eff_reserve              = std::min(eff_reserve, eff_high / 2);
        eff_span                 = std::max<int64_t>(0, eff_high - eff_reserve);
    }
    if (eff_reserve_out) { *eff_reserve_out = eff_reserve; }
    if (eff_span_out)    { *eff_span_out    = eff_span; }
}
