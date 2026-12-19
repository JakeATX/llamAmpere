#pragma once

// [B1] layer-major prefill (LLAMA_B1=1, opt-in)
//
// The normal prefill runs every layer for one ubatch before it moves to the next ubatch, so each expert that is not
// resident in VRAM crosses PCIe once per ubatch. B1 runs one layer over a group of ubatches before it moves to the
// next layer, so every expert crosses PCIe once per group. llama_b1 owns the VRAM that makes this possible:
//  - two expert slots: the copy thread fills the slot of layer L+1 while layer L computes from the other one;
//  - one carry tensor per ubatch of the group: the hidden state one layer hands to the next.
// That VRAM comes from free memory first, then from the resident expert layers it borrows ("lends"); a lent layer is
// streamed like any other, and its weights are copied back ("refill") before the next normal decode.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "llama-model.h"
#include "llama-moe-ram-tier.h"

struct llama_cparams;
struct llm_b1_ffn;

struct llama_b1_stats {
    double   t_copy_submit_ms = 0.0; // overlapped copy pipeline host wall time
    double   t_wait_ms    = 0.0; // compute thread waiting on the copy thread (host side)
    uint64_t bytes_h2d    = 0;   // expert bytes streamed to the GPU in this decode call
    uint64_t bytes_d2d    = 0;   // original permanent expert bytes copied within the GPU
    uint64_t bytes_lent   = 0;   // resident expert bytes borrowed
    uint64_t bytes_fresh  = 0;   // free VRAM allocated
    uint64_t bytes_carry  = 0;
    uint64_t bytes_carry_host = 0; // [PP12] pinned host RAM holding the carries (0 = carries in VRAM)
    uint64_t bytes_carry_h2d  = 0; // [PP12] carry bytes staged host -> VRAM
    uint64_t bytes_carry_d2h  = 0; // [PP12] carry bytes staged VRAM -> host
    int64_t  t_stream_us  = 0;   // first layer_begin to end()
};

class llama_b1 {
public:
    llama_b1(const llama_model & model, ggml_backend_t backend_gpu);
    ~llama_b1();

    // Only effective host-staging settings override the automatic RAM cap.
    static bool staging_explicit() {
        for (const char * name : {"LLAMA_B1_THREADS", "LLAMA_B1_PIECE_MIB"}) {
            const char * value = std::getenv(name);
            if (value && *value) { return true; }
        }
        const char * stage = std::getenv("LLAMA_B1_STAGE_MIB");
        return stage && *stage && std::atoll(stage) > 0;
    }

    static bool staging_floor_unmet(uint64_t available, int workers, size_t piece, size_t alignment, size_t zero) {
        constexpr uint64_t floor = 5ull << 30;
        if (available < floor || workers < 1 || workers > 64 || !piece || !alignment ||
                alignment > (SIZE_MAX - 4096) / 3) { return true; }
        const size_t padding = 3 * alignment + 4096;
        if (piece > SIZE_MAX - padding || zero > available - floor) { return true; }
        return uint64_t(piece + padding) > (available - floor - zero) / size_t(workers) / 3;
    }

    // fork: staging gets 10% of the 80% spare-RAM budget above 5 GiB.
    static size_t fit_staging_piece(uint64_t available, int workers, size_t piece, size_t alignment,
            size_t zero, bool fit, bool explicit_request) {
        if (!fit || explicit_request) { return piece; }
        constexpr uint64_t MiB = 1ull << 20;
        if (available <= (5ull << 30) || workers < 1 || workers > 64 || !alignment || !piece) { return 0; }
        const uint64_t spare = (available - (5ull << 30)) / MiB;
        const uint64_t budget = (spare / 5) * 4 + (spare % 5) * 4 / 5;
        const size_t quota = size_t(std::min<uint64_t>(budget / 10, SIZE_MAX / MiB)) * size_t(MiB);
        if (zero > quota || alignment > (SIZE_MAX - 4096) / 3) { return 0; }
        // Two pinned slots and one O_DIRECT bounce per worker; allow padding and page rounding for each.
        const size_t per_buffer = (quota - zero) / size_t(workers) / 3;
        const size_t padding = 3 * alignment + 4096;
        if (per_buffer <= padding) { return 0; }
        const size_t limit = (per_buffer - padding) / 4096 * 4096;
        return limit < std::min<size_t>(piece, MiB) ? 0 : std::min(piece, limit);
    }

    bool ok() const { return init_ok; }
    bool has_plan() const { return !steps.empty() || fresh_buf != nullptr || carry_host_buf != nullptr; }

    // Layer-major prefill for Nano (default ON; LLAMA_NANO_B1_PREFILL=0 or LLAMA_DEFAULTS=legacy disables).
    static bool nano_prefill_enabled() {
        const char * value = std::getenv("LLAMA_NANO_B1_PREFILL");
        if (value && *value) {
            return std::atoll(value) != 0;
        }
        return !ggml_defaults_legacy();
    }
    // Multi-user serialized single-slot B1 prefill under -np > 1 (default ON; LLAMA_NANO_B1_MU=0 or LLAMA_DEFAULTS=legacy disables).
    static bool nano_mu_enabled() {
        const char * value = std::getenv("LLAMA_NANO_B1_MU");
        if (value && *value) {
            return std::atoll(value) != 0;
        }
        return !ggml_defaults_legacy();
    }
    // While other slots generate, they sit out each solo pass, so a pass is bounded. 0 = unbounded.
    static int64_t nano_mu_pass_max() {
        const char * value = std::getenv("LLAMA_NANO_B1_MU_PASS_TOKENS");
        const int64_t v = value && *value ? std::atoll(value) : 16384;
        return v <= 0 ? 0 : std::max<int64_t>(4096, v);
    }
    // Rows of the next pass: the rest of the prompt in equal passes of at most nano_mu_pass_max(), so that no short
    // remainder is left for the slow path. 0 = no cap.
    static int64_t nano_mu_pass_tokens(int64_t remaining) {
        const int64_t cap = nano_mu_pass_max();
        if (cap <= 0 || remaining <= cap) {
            return 0;
        }
        const int64_t passes = (remaining + cap - 1) / cap;
        return (remaining + passes - 1) / passes;
    }
    // Shorter remainders do not pause generating slots: every pass streams all host experts once.
    static int64_t nano_mu_writer_min_tokens() {
        const char * value = std::getenv("LLAMA_NANO_B1_MU_WRITER_MIN_TOKENS");
        const int64_t v = value && *value ? std::atoll(value) : 4096;
        return std::max<int64_t>(nano_mu_min_tokens(), v);
    }
    static bool nano_mu_yield_writers() {
        const char * value = std::getenv("LLAMA_NANO_B1_MU_YIELD_WRITERS");
        if (value && *value) {
            return std::atoll(value) != 0;
        }
        return true;
    }
    static bool nano_mu_should_isolate(
            bool mu_enabled, bool is_eligible, bool has_writers,
            bool yield_writers, int64_t remaining_tokens, int64_t min_tokens,
            bool writer_turn = false) {
        if (!mu_enabled || !is_eligible || min_tokens <= 0 || remaining_tokens < min_tokens) {
            return false;
        }
        return !has_writers || (yield_writers && !writer_turn);
    }
    static bool nano_model_single_gpu(const llama_model & model) {
        if (model.n_gpu_layers() == 0 || model.split_mode() == LLAMA_SPLIT_MODE_TENSOR ||
                model.n_layer_loop_slots > 0) {
            return false;
        }
        int n_gpu = 0;
        for (const auto & d : model.devices) {
            if (d.dev != nullptr && ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                ++n_gpu;
            }
        }
        return n_gpu == 1;
    }
    static bool nano_prefill_eligible_raw(
            bool is_nano, bool single_gpu, bool has_host_experts,
            bool op_offload, llama_context_type ctx_type, bool causal_attn,
            bool embeddings, bool training, uint32_t n_seq_max,
            bool allow_mu = false) {
        return nano_prefill_enabled() &&
               is_nano &&
               single_gpu &&
               has_host_experts &&
               op_offload &&
               ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
               causal_attn &&
               !embeddings &&
               !training &&
               (n_seq_max <= 1 || allow_mu);
    }
    static bool nano_prefill_eligible(const llama_model & model, const llama_cparams & cparams);
    static int64_t nano_min_tokens() {
        const char * value = std::getenv("LLAMA_NANO_B1_MIN_TOKENS");
        const int64_t v = value && *value ? std::atoll(value) : 512;
        return std::max<int64_t>(256, v);
    }
    static int64_t nano_mu_min_tokens() {
        const char * value = std::getenv("LLAMA_NANO_B1_MU_MIN_TOKENS");
        if (value && *value) {
            return std::max<int64_t>(256, std::atoll(value));
        }
        return nano_min_tokens();
    }
    // Prompt checkpoints of the layer-major path sit on the n_ubatch grid, so an exact resend re-read up to one ubatch.
    // Nano takes one more, exact, checkpoint this many tokens before the prompt end. 0 = off: LLAMA_CKPT_TAIL is set
    // (=0 off, =1 uses the LLAMA_CKPT_TAIL_TOKENS rungs) or LLAMA_DEFAULTS=legacy.
    static int64_t nano_tail_tokens() {
        const char * value = std::getenv("LLAMA_CKPT_TAIL");
        if (value && *value) { return 0; }
        return ggml_defaults_legacy() ? 0 : 64;
    }
    static int64_t nano_group_tokens() {
        const char * value = std::getenv("LLAMA_NANO_B1_GROUP");
        const int64_t v = value && *value ? std::atoll(value) : 0;
        return std::max<int64_t>(0, v);
    }
    static size_t nano_carry_max_bytes() {
        const char * value = std::getenv("LLAMA_NANO_B1_CARRY_MAX_MIB");
        const int64_t mib = value && *value ? std::atoll(value) : 4096;
        return (size_t) std::clamp<int64_t>(mib, 256, 65536) << 20;
    }
    static int64_t default_keep_free_mib(bool nano) {
        if (const char * value = std::getenv("LLAMA_B1_KEEP_FREE_MIB"); value && *value) {
            return std::atoll(value);
        }
        if (nano) {
            if (const char * value = std::getenv("LLAMA_NANO_B1_KEEP_FREE_MIB"); value && *value) {
                return std::atoll(value);
            }
            return 1024;
        }
        return 1536;
    }
    // [PINCH] Group page-aligned carry slot sizes into contiguous [off, end) cudaHostRegister chunks
    // so NO single carry tensor (e.g. 144 MiB on Mistral 5 Nano at -c 524288) ever straddles two
    // separate cudaHostRegister registrations (which causes cudaMemcpyAsync invalid argument).
    static inline std::vector<std::pair<size_t, size_t>> plan_carry_pin_chunks(
            const std::vector<size_t> & slot_sizes, size_t target_chunk_bytes) {
        std::vector<std::pair<size_t, size_t>> chunks;
        size_t cur_off = 0;
        size_t cur_len = 0;
        for (size_t sz : slot_sizes) {
            if (sz == 0) {
                continue;
            }
            cur_len += sz;
            if (cur_len >= target_chunk_bytes) {
                chunks.push_back({ cur_off, cur_off + cur_len });
                cur_off += cur_len;
                cur_len = 0;
            }
        }
        if (cur_len > 0) {
            chunks.push_back({ cur_off, cur_off + cur_len });
        }
        return chunks;
    }

    // Verify every carry transfer [offs[i], offs[i] + nbytes[i]) lies completely inside a single
    // registered chunk [c_beg, c_end) (required both for fresh allocations and carry_chunk_spare reuse).
    static inline bool carry_pin_chunks_cover(
            const std::vector<std::pair<size_t, size_t>> & chunks,
            const std::vector<size_t> & slot_offs,
            const std::vector<size_t> & slot_nbytes) {
        if (slot_offs.size() != slot_nbytes.size() || chunks.empty()) {
            return false;
        }
        for (size_t i = 0; i < slot_offs.size(); ++i) {
            const size_t off = slot_offs[i];
            const size_t nb  = slot_nbytes[i];
            if (nb == 0) {
                continue;
            }
            auto it = std::upper_bound(
                chunks.begin(), chunks.end(), off,
                [](size_t val, const std::pair<size_t, size_t> & c) { return val < c.first; });
            if (it == chunks.begin()) {
                return false;
            }
            --it;
            if (off < it->first || off > it->second || nb > it->second - off) {
                return false;
            }
        }
        return true;
    }

    // Below ~16K tokens/pass, host carry reduces total PCIe traffic compared to small VRAM macro-chunks
    // because 28 MoE layers (~45 GB) amortized over <16K tokens exceeds 29x2x36 KiB/tok wide-residual traffic.
    static size_t nano_vram_carry_min_tokens() { return 16384; }
    // Bound host carry ubatches per macro-pass by both the explicit carry cap and the 5 GiB RAM safety floor.
    static size_t nano_fit_host_carry_group(uint64_t ram_available, size_t carry_bytes,
            size_t max_carry_bytes, size_t requested) {
        if (!carry_bytes || !requested) { return 0; }
        const uint64_t ram_budget = carry_ram_budget(ram_available);
        const uint64_t cap_bytes  = max_carry_bytes > 0 ? std::min<uint64_t>(ram_budget, max_carry_bytes) : ram_budget;
        return (size_t) std::min<uint64_t>(requested, cap_bytes / carry_bytes);
    }
    void set_nano_prefill(bool value) { nano_prefill = value; }
    bool is_nano_prefill() const { return nano_prefill; }
    bool nano_prefill = false;
    static bool adaptive_passes_enabled(bool small_card) {
        const char * value = std::getenv("LLAMA_B1_ADAPTIVE_PASSES");
        return value && *value ? std::atoll(value) > 0 : small_card;
    }
    static uint32_t smaller_ubatch(uint32_t tokens) {
        return tokens > 4096 ? 4096 : tokens > 2048 ? 2048 : 0;
    }
    static uint32_t smaller_tail_ubatch(uint32_t tokens) {
        const uint32_t normal = smaller_ubatch(tokens);
        return normal ? normal : tokens > 1024 ? 1024 : tokens > 512 ? 512 : 0;
    }
    // Step down prompt ubatch on long contexts (256K/512K) when DSA score scratch + slots exceed VRAM.
    static uint32_t smaller_nano_ubatch(uint32_t tokens) {
        return tokens > 4096 ? 4096 : tokens > 2048 ? 2048 : tokens > 1024 ? 1024 : tokens > 512 ? 512 : 0;
    }
    // fork: leave half the spare RAM for page faults and cache growth after admission.
    static uint64_t carry_ram_budget(uint64_t available) {
        constexpr uint64_t floor = 5ull << 30;
        return available > floor ? (available - floor) / 2 : 0;
    }
    static size_t cap_pass_group(size_t requested, size_t ub_tokens, bool small_card) {
        if (!ub_tokens) { return 0; }
        return small_card ? std::min(requested, size_t(32768) / ub_tokens) : requested;
    }
    static size_t fit_carry_group(uint64_t available, size_t carry_bytes, size_t requested,
            size_t ub_tokens = 1, bool small_card = false) {
        if (!carry_bytes || !ub_tokens) { return 0; }
        const size_t fit = size_t(std::min<uint64_t>(requested, carry_ram_budget(available) / carry_bytes));
        return cap_pass_group(fit, ub_tokens, small_card);
    }
    void set_small_card(bool value) { small_card = value; }
    bool small_card = false;
    void set_ffn_enabled(bool enabled) { ffn_requested = enabled; }
    // VRAM the plan must leave free beyond its keep, for scratch measured only after a plan exists (the legacy layer graph)
    void set_extra_keep(size_t bytes) { extra_keep = bytes; }
    size_t extra_keep = 0;
    // [REFIT] re-plan only: the plan's fresh VRAM must stay at or under this (SIZE_MAX = no cap). The legacy layer graph
    // is measured after the plan; when it lacks VRAM, extra keep alone changes nothing if the plan already had slack,
    // so the re-plan caps fresh below the failed plan's (smaller variant: sync carry, then one expert slot).
    void set_fresh_cap(size_t bytes) { fresh_cap = bytes; }
    size_t fresh_cap = SIZE_MAX;
    // Host carry plan sizes, largest first: two expert slots + async, two + sync, one + async, one + sync.
    // carry_step_below() = the next size under `fresh` (0 when none); carry_step_min() = the smallest one that can run.
    size_t carry_step_below(size_t fresh) const {
        const size_t s = step_slot_bytes, c = step_carry_bytes;
        for (size_t bytes : { 2*s + 2*c, 2*s + c, s + 2*c, s + c }) {
            if (bytes < fresh) {
                return bytes;
            }
        }
        return 0;
    }
    size_t carry_step_min() const { return step_slot_bytes + step_carry_bytes; }
    size_t step_slot_bytes = 0;
    size_t step_carry_bytes = 0;
    // [KEEPAUTO] VRAM keep reserve in MiB for this plan (-1 = LLAMA_B1_KEEP_FREE_MIB or the default). The legacy
    // layer check (llama-context.cpp) reads the same value so plan and check always agree.
    void set_keep_override(int64_t mib) { keep_override_mib = mib; }
    int64_t keep_override_mib = -1;
    size_t last_fresh() const { return fresh_last; }
    size_t fresh_last = 0;
    // [PINRE] keep the pinned host carry across a re-plan inside one call (begin() releases the plan first);
    // re-pinning 3.9 GiB costs ~2 s. drop_carry_spare() frees what the re-plan did not reuse.
    void hold_carry_pin(bool hold) { carry_pin_hold = hold; }
    void drop_carry_spare();
    bool ffn_enabled() const { return !ffn_views.empty(); }
    llm_b1_ffn * ffn(size_t ub);
    llm_b1_ffn * ffn_group() { return ffn_all.get(); }
    bool ffn_gather();
    // the expert rows and weights (and grouped buckets) of the routing ids / weights of all tokens; false when invalid
    static bool ffn_route(llm_b1_ffn & all, const std::vector<int32_t> & ids, const std::vector<float> & weights,
            uint32_t tokens, uint32_t used, uint32_t experts, bool hot_bank);
    void ffn_release();
    // [B1R] LLAMA_B1_ROUTED_ONLY=1 (opt-in, needs the packed FFN): a streamed layer's experts are read only after the
    // routing of all the call's tokens for that layer is known, and only the experts some token is routed to (runs of
    // adjacent experts in one read). The other experts' slot bytes are stale; the packed expert GEMMs never read them.
    bool routed_only_on() const { return routed_only; }
    // the routing of layer il (ffn_gather of this layer) is in the group FFN: hand its expert set to the copy thread.
    // Call it before layer_begin(il) for every layer below final_l0() when routed_only_on(); a no-op otherwise.
    void route_layer(int il);
    // [B1E] LLAMA_B1_EARLY_READS=1 (opt-in, with LLAMA_B1_ROUTED_ONLY): the routing ids of each ubatch of a routed layer
    // go to pinned host memory as soon as its phase-1 graph ran (an async copy and an event on the compute stream), and
    // the copy thread reads the experts each ubatch adds to the layer's union while the later ubatches still route,
    // instead of waiting for all of them. Same experts in the slot by the time the expert GEMMs run (the union is a
    // superset of the final routing: a hot-bank expert routed with weight 0 is read too).
    bool early_reads_on() const { return early_reads; }
    // the phase-1 graph of ubatch u of layer il was submitted: queue the copy of its routing ids. Call it for the
    // ubatches of the group in order; a no-op unless early_reads_on() and il is a routed layer about to begin
    void route_ubatch(int il, size_t u);
    // the experts of ids (n entries, out-of-range ids skipped) that are not set in mask yet; sets them in mask
    static std::vector<uint32_t> union_add(std::vector<uint8_t> & mask, const int32_t * ids, size_t n) {
        std::vector<uint32_t> fresh;
        for (size_t i = 0; i < n; ++i) {
            const int32_t x = ids[i];
            if (x >= 0 && (size_t) x < mask.size() && !mask[x]) {
                mask[x] = 1;
                fresh.push_back((uint32_t) x);
            }
        }
        return fresh;
    }
    // [B1R] while the context MoE cache is lent to the prompt: probe(w, e) says whether the lent cache held expert e of
    // host experts w. With routed-only reads, end() splits the routed expert bytes by where they could come from (RAM
    // tier, the lent VRAM cache only, storage). An empty probe clears it.
    void set_lent_cache_probe(std::function<bool(const ggml_tensor *, int64_t)> probe) { lent_probe = std::move(probe); }
    // [B1KEEP] LLAMA_B1_KEEP_CACHE_MIB: the context MoE cache kept part of its banks on the card for this prompt
    // (llama_moe_cache::suspend_keep / keep_shrink). kept(w) gives the bank of host experts w and its slot map: expert e
    // sits in bank slot slots[e] when 0 <= slots[e] < n_keep. Such experts are copied into the layer slot device to
    // device instead of read from RAM or storage (same bytes). An empty function clears it.
    struct kept_bank {
        ggml_tensor *   bank   = nullptr;
        const int32_t * slots  = nullptr;
        int32_t         n_keep = 0;
    };
    void set_kept_cache(std::function<kept_bank(const ggml_tensor *)> fn) { kept_fn = std::move(fn); }
    bool kept_cache_set() const { return (bool) kept_fn; }
    // [B1KEEP] plan the whole call as one group with ONE expert slot (routed-only reads need all the call's routing of
    // a layer before its copy, so a second slot overlaps little), or not at all: when that does not fit, begin() fails
    // and *borrow_bytes is the VRAM it lacks (at least 1 MiB)
    void set_whole_one_slot(bool on) { whole_one_slot = on; }
    // runs of the experts set in want that sit in kept slots with consecutive slot numbers: (first expert, count, first
    // slot); those experts are cleared in rest (a copy of want the caller passes in)
    struct kept_run { uint32_t e0; uint32_t n; int32_t s0; };
    static std::vector<kept_run> kept_runs(const int32_t * slots, int32_t n_keep, std::vector<uint8_t> & rest) {
        std::vector<kept_run> runs;
        auto kept = [&](uint32_t e) { return slots[e] >= 0 && slots[e] < n_keep; };
        for (uint32_t e = 0; e < (uint32_t) rest.size(); ++e) {
            if (!rest[e] || !kept(e)) {
                continue;
            }
            if (!runs.empty() && runs.back().e0 + runs.back().n == e && runs.back().s0 + (int32_t) runs.back().n == slots[e]) {
                runs.back().n++;
            } else {
                runs.push_back({ e, 1, slots[e] });
            }
            rest[e] = 0;
        }
        return runs;
    }
    // runs [first, first + count) of the experts set in mask
    static std::vector<std::pair<uint32_t, uint32_t>> expert_runs(const std::vector<uint8_t> & mask) {
        std::vector<std::pair<uint32_t, uint32_t>> runs;
        for (uint32_t e = 0; e < (uint32_t) mask.size(); ++e) {
            if (!mask[e]) {
                continue;
            }
            if (!runs.empty() && runs.back().first + runs.back().second == e) {
                runs.back().second++;
            } else {
                runs.push_back({ e, 1 });
            }
        }
        return runs;
    }
    const std::vector<uint32_t> & ubatch_sizes() const { return ub_n; }
    size_t scratch_bytes(const std::vector<uint32_t> & ub_tokens, uint32_t group_ub) const;
    void pass_begin(size_t ub);
    void pass_compute(size_t ub, int64_t host_us);
    void pass_end(size_t ub);

    // plan one decode call: ub_tokens are the ubatch sizes, group_ub the wanted ubatches per group (0 = all),
    // lend_cap the most resident expert bytes it may borrow. final_home: the last layer's experts that live in RAM
    // stay there (its FFN sees only the output rows, which the normal path computes on the CPU when they are few).
    // Returns false when even one ubatch per group does not fit.
    bool begin(const std::vector<uint32_t> & ub_tokens, uint32_t group_ub, size_t lend_cap, bool final_home = false, size_t * borrow_bytes = nullptr, bool defer_streaming = false);
    // A deferred plan owns real carry/slot storage but has no workers or transfers.
    // Bind one layer only for graph-size measurement, then restore it before starting.
    void reserve_layer_bind(int il);
    void reserve_layer_restore();
    void start_streaming();

    // would the normal path run an expert op with this many rows on the GPU when its weights are in RAM? The
    // scheduler copies such weights to the GPU only for batches the device takes (op offload: 32 rows on CUDA)
    bool host_rows_on_gpu(int64_t rows) const;
    // for one ubatch of the current layer il: point its streamed experts that live in RAM back home (true), so the
    // scheduler makes the same CPU choice as the normal path, or back at the slot (false)
    void ubatch_home(int il, bool home);

    size_t n_ub()     const { return ub_n.size(); }
    size_t n_groups() const { return grp_first.size(); }
    size_t group_ub() const { return g_ub; }
    bool   is_group_first(size_t ub) const { return ub % g_ub == 0; }
    bool   is_group_last (size_t ub) const { return ub % g_ub == g_ub - 1 || ub + 1 == ub_n.size(); }
    size_t group_end(size_t ub) const { return std::min(ub_n.size(), (ub / g_ub + 1) * g_ub); }

    // the carry tensor of ubatch ub: F32 [n_embd, hc, n_tokens of ub], or, for a model that hands more than the
    // hidden state from one layer range to the next (llama_model::b1_carry_side() floats per token), F32
    // [n_embd*hc + side, n_tokens of ub]: the hidden state of all tokens first, then the side rows of all tokens
    ggml_tensor * carry(size_t ub);
    static ggml_tensor * new_carry(ggml_context * ctx, int64_t n_embd, int64_t n_hc, int64_t side, int64_t n_tokens) {
        return side == 0 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_hc, n_tokens) :
                           ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd*n_hc + side, n_tokens);
    }

    // [PP12] LLAMA_B1_HOST_CARRY=1 (opt-in): when the carries of one whole-prompt group do not fit in VRAM, keep them
    // in pinned host RAM and stage each ubatch's carry through one VRAM slot, so the prompt still crosses the experts
    // once (one pass) instead of falling back to normal chunks. =2 forces it even when VRAM would fit (identity test).
    // Every carry() tensor then views the same VRAM slot: load before a range that reads it, store after one that
    // writes it. Both are async copies on the compute stream, so they are ordered with the graphs around them.
    bool carry_on_host() const { return carry_host; }
    void carry_load(size_t ub);
    void carry_store(size_t ub);
    // [PP12A] LLAMA_B1_HOST_CARRY_ASYNC=1 (opt-in, with host carry): two VRAM carry slots (ubatch u uses slot u % 2)
    // and a separate copy stream, so the store of ubatch u and the load of the next ubatch for that slot run while the
    // graph of u + 1 computes. Same bytes, same graphs: bit-identical to the one-slot path.
    // carry_write_begin: a range that writes the carry without reading it (layer 0) waits for the slot's last store.
    // carry_prefetch: load ub into its slot now (the caller has just stored the slot's previous ubatch).
    // carry_load_final: the final range (no store after it): frees the previous slot and prefetches the next ubatch.
    void carry_write_begin(size_t ub);
    void carry_prefetch(size_t ub);
    void carry_load_final(size_t ub);
    bool carry_async_on() const { return carry_host && carry_async; }

    // the layer ranges of the plan: every streamed layer is its own range, a run of layers that stay resident is
    // one range; the last range [final_l0(), n_layer) is built with the model output by the normal decode body
    bool    layer_streamed(int il) const;
    int32_t final_l0() const;
    int32_t range_end(int32_t l0) const;

    // layer il of the current group is about to run: wait for its experts and point the model tensors at them
    bool layer_begin(int il);
    // the last graph of layer il in the current group was queued: restore the tensors, release the slot
    void layer_end(int il);

    // the decode call finished (or failed): stop the copy thread, free the fresh VRAM, keep lent layers marked dirty
    void end(bool failed);

    // copy the lent layers back; a no-op when nothing is dirty. Returns false on an I/O error.
    bool refill();
    bool dirty() const { return !dirty_tensors.empty(); }

    const llama_b1_stats & stats() const { return st; }

    // views over the parts of the lent VRAM regions that no slot or carry of the current plan uses, largest first,
    // each at least min_bytes; the layer graph may use them as compute scratch until refill() restores the lent tensors
    std::vector<ggml_backend_buffer_ptr> spare_views(size_t min_bytes, size_t max_views) const;

private:
    struct exps_tensor {
        ggml_tensor *         t       = nullptr;
        int                   role    = -1;   // index into roles
        size_t                nbytes  = 0;
        size_t                home_nb2 = 0;
        size_t                alloc   = 0;    // device alloc size (with the tail pad)
        ggml_backend_buffer_t home_buf  = nullptr;
        void *                home_data = nullptr;
        bool                  resident  = false; // home is VRAM
        llama_b1_file_src     src;
        std::vector<char>     kept; // pageable bytes; never registered with the GPU
    };

    struct layer_info {
        std::vector<int> tensors; // indices into exps
        bool   resident = false;  // every exps tensor of the layer is in VRAM
        size_t bytes    = 0;
        size_t res_bytes = 0;     // the VRAM-resident exps tensors only: what lending this layer frees
    };

    // a contiguous VRAM range the plan may place slots and carries in
    struct region {
        ggml_backend_buffer_t buf  = nullptr;
        char *                base = nullptr;
        size_t                size = 0;
        size_t                used = 0;
        ggml_tensor *         raw  = nullptr; // I8 view over the range, the target of the copies
    };

    struct placement {
        int    region = -1;
        size_t offs   = 0;
    };

    // one streamed layer of the decode call's global sequence (group-major, then layer)
    struct step {
        int il   = -1;
        int slot = -1;
    };

    const llama_model & model;
    ggml_backend_t      backend_gpu  = nullptr;
    ggml_backend_dev_t  dev          = nullptr;
    ggml_backend_t      backend_copy = nullptr;
    ggml_backend_buffer_type_t buft_dev = nullptr;
    bool init_ok = false;

    int n_layer = 0;
    int64_t n_embd = 0;
    int64_t n_hc   = 0;
    int64_t carry_side = 0; // floats per token the model carries next to the hidden state (llama_model::b1_carry_side)
    int64_t carry_row  = 0; // floats per token of a carry: n_embd*n_hc + carry_side

    std::vector<std::string> roles;
    std::vector<size_t>      role_max; // max alloc size per role
    std::vector<exps_tensor> exps;
    std::vector<layer_info>  layers;

    // plan of the current call
    std::vector<uint32_t> ub_n;
    std::vector<size_t>   grp_first;
    size_t g_ub = 1;
    std::vector<region>   regions;
    ggml_backend_buffer_t fresh_buf = nullptr;
    std::vector<placement> slot_place; // [slot*n_roles + role]
    std::vector<placement> carry_place; // [ubatch index within the group]; one entry when carry_host
    bool carry_host = false;
    bool carry_async = false;               // [PP12A] two slots + own copy stream
    size_t n_host_slots() const { return carry_async ? 2 : 1; }
    bool one_slot = false;                  // [PP12H] host carry with ONE expert layer slot: a layer's copy waits until
                                            // the previous layer's graphs ran (no copy/compute overlap, half the slot VRAM)
    size_t n_exp_slots() const { return one_slot ? 1 : 2; }
    ggml_backend_t backend_carry = nullptr; // [PP12A] the carry copy stream
    ggml_backend_event_t ev_cload[2]  = { nullptr, nullptr }; // slot loaded (carry stream)
    ggml_backend_event_t ev_cdone[2]  = { nullptr, nullptr }; // graph done with slot (compute stream)
    ggml_backend_event_t ev_cstore[2] = { nullptr, nullptr }; // slot stored to host (carry stream)
    size_t carry_pend[2] = { SIZE_MAX, SIZE_MAX };            // ubatch whose load into the slot is issued, not yet consumed
    void carry_fetch(size_t ub);
    void carry_async_free();
    ggml_backend_buffer_t carry_host_buf = nullptr;
    ggml_backend_buffer_t carry_pin_spare = nullptr; // [PINRE] pinned carry held over a re-plan
    bool carry_pin_hold = false;
    // [PINCH] LLAMA_B1_CARRY_PIN_CHUNKED=1: the carry RAM is plain memory that a helper thread page-locks in chunks,
    // front to back, so the ~2 s pin overlaps the first layer; a copy waits only for the chunks it touches
    struct carry_chunk_pin {
        void * ptr = nullptr;
        size_t size = 0;
        ggml_backend_buffer_t buf = nullptr;   // CPU view of ptr (does not own it)
        void (*unpin)(void *) = nullptr;
        std::vector<std::pair<size_t, size_t>> chunks; // [off, end) whole-slot registration spans
        std::vector<void *> pinned;            // chunk starts, written by the helper thread only
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        std::atomic<size_t> done{0};           // bytes [0, done) settled (pinned, or left pageable after a failure)
        std::atomic<bool> stop{false};
        int64_t pin_us = 0;                    // helper thread wall time
        int64_t wait_us = 0;                   // copies blocked on the helper
    };
    std::unique_ptr<carry_chunk_pin> carry_chunk, carry_chunk_spare;
    bool carry_chunk_alloc(size_t bytes, std::vector<std::pair<size_t, size_t>> chunks);
    static void carry_chunk_free(std::unique_ptr<carry_chunk_pin> & c);
    void carry_pin_wait(size_t ub);
    std::vector<size_t> carry_host_offs; // per ubatch of the call
    ggml_context * ctx_meta = nullptr;
    std::vector<ggml_tensor *> carries; // per ubatch of the call
    bool ffn_requested = false;
    // [B1R] routed-only reads (see routed_only_on()); step_mask[k] is written by route_layer before n_routed passes k
    bool routed_only = false;
    int32_t routed_l1 = 0;                       // steps of layers below this one are routed (final_l0() of the plan)
    std::vector<std::vector<uint8_t>> step_mask; // per step: the experts to read (empty = all)
    std::vector<uint32_t> step_used;             // per routed step: experts read
    size_t n_routed = 0;                         // steps whose expert set is published
    uint64_t routed_skip_bytes = 0;              // expert bytes not read because no token is routed to them
    bool routed_step(size_t k) const { return routed_only && k < steps.size() && steps[k].il < routed_l1; }
    // [B1R] routed expert bytes by source, counted when each layer's routing is published (route_layer)
    std::function<bool(const ggml_tensor *, int64_t)> lent_probe;
    uint64_t src_tier_bytes = 0, src_lent_bytes = 0, src_storage_bytes = 0, src_kept_bytes = 0;
    // [B1KEEP] the kept part of the lent cache (see set_kept_cache())
    std::function<kept_bank(const ggml_tensor *)> kept_fn;
    bool whole_one_slot = false;
    std::vector<kept_bank> kept_of;   // exps index: its kept bank for this plan (bank == nullptr: none usable)
    ggml_context * ctx_d2d = nullptr; // views of the device-to-device copies (reset per tensor)
    uint64_t kept_d2d_bytes = 0;      // expert bytes copied from the kept cache
    size_t   kept_min_free = SIZE_MAX; // least free VRAM seen at a layer_begin of this plan
    bool kept_usable(int ti) const { return ti >= 0 && (size_t) ti < kept_of.size() && kept_of[ti].bank != nullptr; }
    // copy the experts of want (cleared there) that the kept cache holds into dst at dst_offs, on the copy stream;
    // returns the bytes queued. Call after the copy stream waits for the slot to be free.
    uint64_t copy_kept(int ti, region * dst, size_t dst_offs, std::vector<uint8_t> & want);
    // [B1E] early reads (see early_reads_on())
    bool early_reads = false;
    ggml_backend_buffer_t early_buf = nullptr;     // pinned: the routing ids of all tokens of the current layer
    int32_t * early_ids = nullptr;
    std::vector<ggml_backend_event_t> early_ev;    // per ubatch: its ids reached early_ids
    std::vector<uint32_t> ub_row0;                 // per ubatch: first token row in the group
    std::vector<size_t>   early_n;                 // per step: ubatches whose ids copy is queued (in order)
    uint64_t early_bytes = 0;                      // expert bytes queued before the layer's routing was complete
    uint64_t early_union_bytes = 0;                // expert bytes read for the union (>= the final routing's)
    uint64_t early_final_bytes = 0;                // expert bytes of the final routing of the routed steps
    void early_free();
    int  early_step(size_t k);                     // 1 done, 0 stopped, -1 read error
    std::vector<ggml_backend_buffer_t> ffn_buffers;
    std::unique_ptr<llm_b1_ffn> ffn_all;
    std::vector<std::unique_ptr<llm_b1_ffn>> ffn_views;
    std::vector<bool> lent_layer;
    bool final_home_ = false; // see begin()
    std::vector<bool> verified;        // exps index: device bytes checked against the file once
    std::vector<bool> dirty_flag;      // exps index: home VRAM holds borrowed data
    std::vector<int>  dirty_tensors;   // exps indices whose home VRAM holds borrowed data
    std::vector<step> steps;
    size_t step_next_begin = 0; // next step layer_begin expects
    int    cur_step  = -1;
    int    reserve_layer = -1;

    // copy pipeline
    struct staging {
        ggml_backend_buffer_t buf  = nullptr;
        char *                data = nullptr;
        ggml_backend_event_t  ev   = nullptr;
        bool                  used = false;
    };
    struct piece {
        const char * src_host = nullptr; // memcpy source, or null for pread
        const char * src_kept = nullptr; // pageable source, always copied through staging
        size_t alignment = 1;
        int          fd       = -1;
        size_t       src_offs = 0;
        region *     dst      = nullptr;
        size_t       dst_offs = 0;
        size_t       len      = 0;
    };

    size_t piece_bytes = 16u << 20;
    int    n_workers   = 8;
    // [PREFILLFAST] LLAMA_B1_DIRECT=1: the pinned expert arena is already page-locked, so arena pieces go straight
    // to the copy stream (no memcpy into a staging buffer, no staging event wait); direct_piece caps those pieces
    bool   direct       = false;
    size_t direct_piece = 64u << 20;
    // fork AIPNEXTK: LLAMA_B1_BANK_STAGE=1 gathers an arena piece that touches dropped bank-expert bytes into the
    // worker's pinned staging block (zeros for the dropped bytes) and uploads it with one copy; such pieces then span
    // experts up to piece_bytes instead of one copy (plus one memset per hole) per expert under the stream lock
    bool   bank_stage   = false;
    std::vector<std::vector<staging>> stg; // [worker][2]
    ggml_backend_buffer_t zero_buf = nullptr;
    char * zero_data = nullptr;
    size_t zero_size = 0;
    ggml_backend_event_t ev_ready[2] = { nullptr, nullptr };
    ggml_backend_event_t ev_free[2]  = { nullptr, nullptr };

    std::mutex mtx;            // guards the queues and counters below
    std::condition_variable cv;
    std::mutex mtx_stream;     // serializes the copy stream calls
    std::vector<piece> queue;
    size_t queue_head = 0;
    size_t pieces_left = 0;
    size_t n_ready = 0;  // steps whose ready event was recorded
    size_t n_freed = 0;  // steps whose free event was recorded
    bool   stop    = false;
    bool   io_error = false;
    std::thread coord;
    std::vector<std::thread> workers;

    llama_b1_stats st;
    int64_t t_first_begin_us = 0;
    std::vector<int64_t> pass_start_us, pass_wall_us, pass_compute_us;
    std::vector<double> pass_copy_ms, pass_wait_ms;
    std::vector<uint64_t> pass_bytes;
    // [B1] LLAMA_B1_LAYER_LOG=1: per streamed step, printed by end()
    struct step_stats {
        uint64_t bytes = 0;
        double   copy_ms = 0.0;
        double   wait_ms = 0.0;
        int64_t  t_wait0_us = 0;
        int64_t  begin_us = 0;
        int64_t  end_us = 0;
    };
    std::vector<step_stats> step_log;
    llama_moe_ram_stats ram_at_begin; // RAM tier counters when the plan's streaming started

    void coordinator();
    void worker(int w);
    void release_plan();
    void stop_threads();
    bool tensor_streamed(int il, const exps_tensor & e) const;
    void push_tensor_pieces(std::vector<piece> & ps, const exps_tensor & e, region * dst, size_t dst_offs, bool from_file,
            size_t off_begin = 0, size_t off_end = SIZE_MAX) const;
    bool run_pieces(std::vector<piece> && ps);
    void restore_step(int k);
};
