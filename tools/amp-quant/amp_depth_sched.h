#pragma once

// EXTREV-LONGCAL: deep-position sampling schedule shared by Hessian calibration (llama-amp-cal Pass 1B),
// the Pass-2 sensitivity probe, YAQA Fisher collection and the KL polish (heal) targets.
//
// OFF by default (enabled == false). When OFF none of the callers change behaviour.
// When ON, calibration statistics are taken only at positions [min_pos, max_pos) of long, unpacked
// documents (e.g. 50-100K agent sessions); positions before min_pos are prefilled forward-only so the
// sampled positions see their real long context.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace amp {

struct AmpDepthSchedule {
    bool    enabled = false;
    int32_t min_pos = 0; // first sampled position (inclusive)
    int32_t max_pos = 0; // end of the sampled band (exclusive); 0 = to the end of each document
};

// Parse "MIN:MAX" (e.g. "50000:100000"), "MIN:" / "MIN" (band to doc end) or "off".
// Suffix k/K multiplies by 1000 (e.g. "50k:100k"). Returns false (with *err) on malformed input.
bool amp_parse_depth_schedule(const std::string & spec, AmpDepthSchedule & out, std::string * err = nullptr);

// Human-readable "MIN:MAX" (or "off").
std::string amp_depth_schedule_str(const AmpDepthSchedule & s);

// True when position `pos` lies in the sampled band (always false when the schedule is off).
bool amp_depth_pos_in_band(int64_t pos, const AmpDepthSchedule & s);

// Band end for one document of length doc_len: min(doc_len, max_pos) (max_pos == 0 -> doc_len).
int64_t amp_depth_band_end(int64_t doc_len, const AmpDepthSchedule & s);

// Number of whole win_len windows that fit inside the band of one document (0 if the doc is too short).
int64_t amp_depth_doc_capacity(int64_t doc_len, int32_t win_len, const AmpDepthSchedule & s);

struct AmpDepthPlanEntry {
    size_t               doc = 0;    // index into the doc_lens passed to the planner
    std::vector<int32_t> starts;     // ascending window start positions inside that doc (each in band)
};

// Plan sampled windows of win_len tokens across documents so that about `token_budget` tokens are sampled.
//  - Only docs with capacity >= 1 are used (others are skipped).
//  - The budget is split as evenly as possible across eligible docs (water-filling by capacity), so many
//    sessions contribute instead of the first one.
//  - Inside a doc the windows are spread evenly across the whole band (depth-uniform), never overlapping.
//  - contiguous == true puts each doc's windows back to back starting at a depth that rotates across docs
//    (used by the probe, where the cost per probed tensor is the scored span, not the prefix).
//  - max_docs > 0 caps the number of docs used.
// Deterministic: same inputs -> same plan. Entries are ordered by doc index.
std::vector<AmpDepthPlanEntry> amp_plan_depth_windows(
        const std::vector<size_t> & doc_lens,
        int32_t win_len,
        const AmpDepthSchedule & s,
        int64_t token_budget,
        bool contiguous = false,
        size_t max_docs = 0);

// Total sampled tokens in a plan (sum of windows x win_len).
int64_t amp_depth_plan_tokens(const std::vector<AmpDepthPlanEntry> & plan, int32_t win_len);

// Per-position 0/1 mask for one planned doc: mask[p] = 1 for p inside a planned window, length = last window end.
std::vector<uint8_t> amp_depth_doc_mask(const AmpDepthPlanEntry & e, int32_t win_len);

// KV-cache size estimate (GiB) for n_ctx tokens at bytes_per_elem, from GGUF metadata only (no model load).
// Counts attention layers via a per-layer head_count_kv array (0 = recurrent layer) or <arch>.full_attention_interval;
// otherwise all layers (an over-estimate for hybrids/SWA). Returns 0 when the metadata cannot be read.
double amp_depth_kv_cache_gib(const std::string & model_path, int64_t n_ctx, double bytes_per_elem);

} // namespace amp
