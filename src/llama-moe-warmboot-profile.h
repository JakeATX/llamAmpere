#pragma once

// Persistent hot-expert warm-boot residency profile for llama_moe_cache.
//
// Stores per-layer smoothed expert access frequencies across server restarts in a
// compact, checksummed binary file keyed by a strict model+tensor fingerprint so
// cold starts pre-populate the GPU expert cache and seed LRU/LFU scores immediately.
//
// Benchmark hygiene:
//   - When LLAMA_ARG_NO_CACHE_DISK is truthy, automatic disk load/save is disabled
//     unless LLAMA_MOE_WARMBOOT_PROFILE (or --moe-warmboot-profile) is explicitly set.
//   - LLAMA_MOE_WARMBOOT_PROFILE=off|0|false|none disables completely.
//   - LLAMA_MOE_WARMBOOT_PROFILE=auto|on|1|true enables with the default per-model cache path.
//   - LLAMA_MOE_WARMBOOT_PROFILE=<path> enables with an explicit profile file path.
//   - LLAMA_MOE_WARMBOOT_READONLY=1 loads without writing back to disk.
//   - LLAMA_MOE_WARMBOOT_ALPHA=<0.05..1.0> controls current-session blend weight (default 0.80).
//   - LLAMA_MOE_WARMBOOT_MIN_ROWS=<N> overrides the minimum decode rows needed to update an existing profile.
//   - LLAMA_MOE_WARMBOOT_SAVE_S=<S> sets periodic save cadence in seconds at request boundaries (default 60).

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

static constexpr uint32_t LLAMA_MOE_WARMBOOT_MAGIC                  = 0x42574d4cu; // "LMWB" little-endian
static constexpr uint32_t LLAMA_MOE_WARMBOOT_VERSION                = 1u;
static constexpr double   LLAMA_MOE_WARMBOOT_DEFAULT_ALPHA          = 0.80;
static constexpr uint64_t LLAMA_MOE_WARMBOOT_DEFAULT_MIN_ROWS_COLD  = 32ull;
static constexpr uint64_t LLAMA_MOE_WARMBOOT_DEFAULT_MIN_ROWS_UPD   = 256ull;
static constexpr int32_t  LLAMA_MOE_WARMBOOT_DEFAULT_SAVE_INTERVAL  = 60;

// Model and cache-layout identity embedded in every profile header.
// Supports both monolithic MoE models (uniform expert count per layer) and split-bucket
// models (variable expert counts across cache layers / hot+cold buckets).
struct llama_moe_warmboot_identity {
    uint32_t              arch_id        = 0;
    uint32_t              n_model_layers = 0;
    uint32_t              n_cache_layers = 0;
    uint32_t              n_expert_total = 0;
    uint64_t              fingerprint    = 0;
    std::vector<uint32_t> layer_n_expert; // [n_cache_layers], 0 for non-cached or non-canonical layers

    uint64_t total_entries() const;
    bool     valid() const;
};

// Deterministic 64-bit model+tensor fingerprint builder (FNV-1a + SplitMix64 finalizer).
struct llama_moe_warmboot_fingerprint_builder {
    uint64_t state = UINT64_C(0xcbf29ce484222325);

    void add_bytes(const void * data, size_t n);
    void add_u32(uint32_t v);
    void add_u64(uint64_t v);
    void add_string(const std::string & s);

    void add_model_meta(
            uint32_t            arch_id,
            const std::string & arch_name,
            uint32_t            n_model_layers,
            uint32_t            n_cache_layers,
            uint32_t            n_expert_total,
            uint32_t            n_expert_used,
            uint32_t            ftype,
            uint64_t            model_bytes);

    // Adds tensor metadata and optional evenly-spaced byte samples from host tensor storage.
    void add_tensor_desc(
            int32_t         cache_layer,
            const char *    name,
            int32_t         type,
            const int64_t   ne[4],
            uint64_t        nb2,
            uint64_t        nbytes,
            const void *    sample_data,
            size_t          sample_span_bytes);

    uint64_t finish() const;
};

struct llama_moe_warmboot_config {
    bool        enabled         = false;
    bool        read_only       = false;
    bool        explicit_path   = false;
    std::string path;
    double      session_alpha   = LLAMA_MOE_WARMBOOT_DEFAULT_ALPHA;
    uint64_t    min_rows_cold   = LLAMA_MOE_WARMBOOT_DEFAULT_MIN_ROWS_COLD;
    uint64_t    min_rows_update = LLAMA_MOE_WARMBOOT_DEFAULT_MIN_ROWS_UPD;
    int32_t     save_interval_s = LLAMA_MOE_WARMBOOT_DEFAULT_SAVE_INTERVAL;

    // Resolves activation, benchmark-hygiene gates (LLAMA_ARG_NO_CACHE_DISK), and default path.
    static llama_moe_warmboot_config resolve_from_env(
            uint64_t fingerprint,
            bool     has_conflict,
            bool     deterministic_mode);

    static bool        env_no_cache_disk();
    static std::string default_cache_dir();
    static std::string default_profile_path(uint64_t fingerprint);
};

struct llama_moe_warmboot_plan_entry {
    int32_t layer  = 0;
    int32_t expert = 0;
    float   score  = 0.0f;
};

struct llama_moe_warmboot_snapshot {
    std::vector<uint64_t> session_hits;
    std::vector<uint64_t> session_rows;
    uint64_t              total_session_rows = 0;
};

class llama_moe_warmboot_profile {
public:
    llama_moe_warmboot_profile() = default;

    // Non-copyable because of internal save mutex.
    llama_moe_warmboot_profile(const llama_moe_warmboot_profile &) = delete;
    llama_moe_warmboot_profile & operator=(const llama_moe_warmboot_profile &) = delete;

    bool init(const llama_moe_warmboot_identity & id, const llama_moe_warmboot_config & cfg);

    bool active() const { return active_; }
    bool loaded() const { return loaded_; }

    const std::string &                 path() const { return cfg_.path; }
    const llama_moe_warmboot_config &   config() const { return cfg_; }
    const llama_moe_warmboot_identity & identity() const { return id_; }
    uint64_t                            loaded_sessions() const { return prior_sessions_; }
    uint64_t                            loaded_total_rows() const { return prior_total_rows_; }

    // Loads and strictly validates an existing profile file from cfg_.path.
    // Returns false safely on missing, mismatched, truncated, or corrupt files.
    bool load();

    // Records routed decode expert selections for canonical cache layer `cil`.
    // Zero-allocation O(n_ids) flat counter increments; caller holds stats mutex if multithreaded.
    void observe(int32_t cil, const int32_t * ids, size_t n_ids, int64_t n_rows);

    // Fast in-memory snapshot of session counters (safe to call under a short lock).
    llama_moe_warmboot_snapshot snapshot_session() const;

    // Computes exponentially blended per-layer expert frequency scores from a snapshot.
    std::vector<float> blended_scores_from(const llama_moe_warmboot_snapshot & snap) const;
    std::vector<float> blended_scores() const;

    // Atomically persists blended profile (write tmp + fflush + fsync + rename).
    // Safe to call outside stats_mu using a previously captured snapshot.
    bool save_snapshot(const llama_moe_warmboot_snapshot & snap, bool force = false);
    bool save(bool force = false);

    // Periodic save at request boundaries (respects save_interval_s and min_rows guards).
    bool maybe_save_snapshot(const llama_moe_warmboot_snapshot & snap);
    bool maybe_save();

    // Returns the loaded prior frequency score for (cil, expert), or 0.0f if unavailable.
    float loaded_score(int32_t cil, int32_t expert) const;

    // Ranks and selects up to `max_slots` hottest experts across `group_layers`,
    // ordered descending by loaded frequency score (deterministic tie-break by layer, expert).
    std::vector<llama_moe_warmboot_plan_entry> select_group_top_k(
            const std::vector<int32_t> & group_layers,
            int32_t                      max_slots) const;

    // Maps an access frequency per token-row into a steady-state ClassLRU CRF initial score.
    static float score_to_initial_crf(float score, float crf_half_life);

private:
    bool                        active_           = false;
    bool                        loaded_           = false;
    llama_moe_warmboot_identity id_;
    llama_moe_warmboot_config   cfg_;

    std::vector<size_t>   layer_offsets_; // [n_cache_layers] start index in flat entry arrays
    std::vector<float>    prior_scores_;  // [n_entries_total] loaded smoothed rates
    std::vector<uint64_t> session_hits_;  // [n_entries_total] current-session route hits
    std::vector<uint64_t> session_rows_;  // [n_cache_layers]  current-session decode rows

    uint64_t prior_sessions_   = 0;
    uint64_t prior_total_rows_ = 0;

    mutable std::mutex                    save_mu_;
    uint64_t                              rows_saved_ = 0;
    std::chrono::steady_clock::time_point last_save_time_;

    bool should_update_disk(const llama_moe_warmboot_snapshot & snap, bool force) const;
};
