#include "llama-moe-warmboot-profile.h"

#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <io.h>
#  include <process.h>
#  include <windows.h>
#else
#  include <unistd.h>
#endif

namespace {

static constexpr uint64_t kFnvOffset = UINT64_C(0xcbf29ce484222325);
static constexpr uint64_t kFnvPrime  = UINT64_C(0x100000001b3);
static constexpr size_t   kHeaderBytes = 64;
static constexpr uint32_t kMaxLayers   = 65536u;
static constexpr uint64_t kMaxEntries  = 16777216ull; // 16M entries = 64 MiB upper sanity cap

static uint64_t fnv1a_update(uint64_t h, const void * data, size_t n) {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= kFnvPrime;
    }
    return h;
}

static uint64_t splitmix64(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static void put_le32(uint8_t * dst, uint32_t v) {
    dst[0] = (uint8_t) (v & 0xffu);
    dst[1] = (uint8_t) ((v >> 8) & 0xffu);
    dst[2] = (uint8_t) ((v >> 16) & 0xffu);
    dst[3] = (uint8_t) ((v >> 24) & 0xffu);
}

static void put_le64(uint8_t * dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst[i] = (uint8_t) ((v >> (8 * i)) & 0xffu);
    }
}

static uint32_t get_le32(const uint8_t * src) {
    return (uint32_t) src[0] |
           ((uint32_t) src[1] << 8) |
           ((uint32_t) src[2] << 16) |
           ((uint32_t) src[3] << 24);
}

static uint64_t get_le64(const uint8_t * src) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (uint64_t) src[i] << (8 * i);
    }
    return v;
}

static void put_lef32(uint8_t * dst, float f) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(f), "float must be 32 bits");
    std::memcpy(&bits, &f, sizeof(bits));
    put_le32(dst, bits);
}

static float get_lef32(const uint8_t * src) {
    const uint32_t bits = get_le32(src);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static const char * env_nonempty(const char * name) {
    const char * v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? v : nullptr;
}

static std::string to_lower_ascii(const char * s) {
    std::string out;
    if (!s) {
        return out;
    }
    for (; *s != '\0'; ++s) {
        out.push_back((char) std::tolower((unsigned char) *s));
    }
    return out;
}

static bool is_falsy_token(const std::string & s) {
    return s == "0" || s == "off" || s == "false" || s == "no" || s == "none";
}

static bool is_truthy_auto_token(const std::string & s) {
    return s == "1" || s == "on" || s == "true" || s == "yes" || s == "auto";
}

static uint64_t current_pid() {
#if defined(_WIN32)
    return (uint64_t) _getpid();
#else
    return (uint64_t) getpid();
#endif
}

static bool sync_file_handle(FILE * f) {
    if (std::fflush(f) != 0) {
        return false;
    }
#if defined(_WIN32)
    return _commit(_fileno(f)) == 0;
#else
    return fsync(fileno(f)) == 0;
#endif
}

static bool atomic_replace_file(const std::string & tmp_path, const std::string & dst_path) {
#if defined(_WIN32)
    return MoveFileExA(tmp_path.c_str(), dst_path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return std::rename(tmp_path.c_str(), dst_path.c_str()) == 0;
#endif
}

} // namespace

uint64_t llama_moe_warmboot_identity::total_entries() const {
    uint64_t total = 0;
    for (uint32_t ne : layer_n_expert) {
        if (ne > kMaxEntries - total) {
            return UINT64_MAX;
        }
        total += ne;
    }
    return total;
}

bool llama_moe_warmboot_identity::valid() const {
    if (n_model_layers == 0 || n_cache_layers == 0 || n_cache_layers > kMaxLayers || n_expert_total == 0) {
        return false;
    }
    if (layer_n_expert.size() != (size_t) n_cache_layers) {
        return false;
    }
    const uint64_t entries = total_entries();
    return entries > 0 && entries <= kMaxEntries;
}

void llama_moe_warmboot_fingerprint_builder::add_bytes(const void * data, size_t n) {
    if (data != nullptr && n > 0) {
        state = fnv1a_update(state, data, n);
    }
}

void llama_moe_warmboot_fingerprint_builder::add_u32(uint32_t v) {
    uint8_t buf[4];
    put_le32(buf, v);
    add_bytes(buf, sizeof(buf));
}

void llama_moe_warmboot_fingerprint_builder::add_u64(uint64_t v) {
    uint8_t buf[8];
    put_le64(buf, v);
    add_bytes(buf, sizeof(buf));
}

void llama_moe_warmboot_fingerprint_builder::add_string(const std::string & s) {
    add_u64((uint64_t) s.size());
    add_bytes(s.data(), s.size());
}

void llama_moe_warmboot_fingerprint_builder::add_model_meta(
        uint32_t            arch_id,
        const std::string & arch_name,
        uint32_t            n_model_layers,
        uint32_t            n_cache_layers,
        uint32_t            n_expert_total,
        uint32_t            n_expert_used,
        uint32_t            ftype,
        uint64_t            model_bytes) {
    add_u32(arch_id);
    add_string(arch_name);
    add_u32(n_model_layers);
    add_u32(n_cache_layers);
    add_u32(n_expert_total);
    add_u32(n_expert_used);
    add_u32(ftype);
    add_u64(model_bytes);
}

void llama_moe_warmboot_fingerprint_builder::add_tensor_desc(
        int32_t         cache_layer,
        const char *    name,
        int32_t         type,
        const int64_t   ne[4],
        uint64_t        nb2,
        uint64_t        nbytes,
        const void *    sample_data,
        size_t          sample_span_bytes) {
    add_u32((uint32_t) cache_layer);
    add_string(name ? std::string(name) : std::string());
    add_u32((uint32_t) type);
    for (int d = 0; d < 4; ++d) {
        add_u64((uint64_t) (ne ? ne[d] : 0));
    }
    add_u64(nb2);
    add_u64(nbytes);

    // Deterministic content sampling across tensor bytes distinguishes different
    // checkpoints or quantizations that happen to share identical tensor shapes.
    if (sample_data != nullptr && sample_span_bytes > 0) {
        const auto * base = static_cast<const uint8_t *>(sample_data);
        constexpr size_t kFullHashCap = 4096;
        constexpr size_t kWindows     = 33; // odd count guarantees start, exact midpoint, and end
        constexpr size_t kWindowSize  = 64;
        if (sample_span_bytes <= kFullHashCap || sample_span_bytes <= kWindows * kWindowSize) {
            add_bytes(base, sample_span_bytes);
        } else {
            const size_t max_off = sample_span_bytes - kWindowSize;
            const size_t q = max_off / (kWindows - 1);
            const size_t r = max_off % (kWindows - 1);
            for (size_t i = 0; i < kWindows; ++i) {
                const size_t off = q * i + (r * i) / (kWindows - 1);
                add_bytes(base + off, kWindowSize);
            }
        }
    }
}

uint64_t llama_moe_warmboot_fingerprint_builder::finish() const {
    return splitmix64(state);
}

bool llama_moe_warmboot_config::env_no_cache_disk() {
    const char * v = env_nonempty("LLAMA_ARG_NO_CACHE_DISK");
    if (!v) {
        return false;
    }
    const std::string low = to_lower_ascii(v);
    return !is_falsy_token(low);
}

std::string llama_moe_warmboot_config::default_cache_dir() {
    if (const char * lc = env_nonempty("LLAMA_CACHE")) {
        return (std::filesystem::path(lc) / "moe-warmboot").string();
    }
#if defined(_WIN32)
    if (const char * local = env_nonempty("LOCALAPPDATA")) {
        return (std::filesystem::path(local) / "llama.cpp" / "moe-warmboot").string();
    }
    return {};
#elif defined(__APPLE__)
    if (const char * home = env_nonempty("HOME")) {
        return (std::filesystem::path(home) / "Library" / "Caches" / "llama.cpp" / "moe-warmboot").string();
    }
    return {};
#else
    if (const char * xdg = env_nonempty("XDG_CACHE_HOME")) {
        return (std::filesystem::path(xdg) / "llama.cpp" / "moe-warmboot").string();
    }
    if (const char * home = env_nonempty("HOME")) {
        return (std::filesystem::path(home) / ".cache" / "llama.cpp" / "moe-warmboot").string();
    }
    return {};
#endif
}

std::string llama_moe_warmboot_config::default_profile_path(uint64_t fingerprint) {
    const std::string dir = default_cache_dir();
    if (dir.empty()) {
        return {};
    }
    char fname[64];
    std::snprintf(fname, sizeof(fname), "wbp-%016llx.bin", (unsigned long long) fingerprint);
    return (std::filesystem::path(dir) / fname).string();
}

llama_moe_warmboot_config llama_moe_warmboot_config::resolve_from_env(
        uint64_t fingerprint,
        bool     has_conflict,
        bool     deterministic_mode) {
    llama_moe_warmboot_config cfg;
    if (has_conflict) {
        return cfg;
    }

    const char * prof_env = env_nonempty("LLAMA_MOE_WARMBOOT_PROFILE");
    if (prof_env != nullptr) {
        const std::string low = to_lower_ascii(prof_env);
        if (is_falsy_token(low)) {
            return cfg; // explicitly disabled
        }
        if (is_truthy_auto_token(low)) {
            cfg.path = default_profile_path(fingerprint);
            cfg.enabled = !cfg.path.empty();
            cfg.explicit_path = false;
        } else {
            cfg.path = prof_env;
            cfg.enabled = true;
            cfg.explicit_path = true;
        }
    } else {
        // Automatic mode: strictly respect LLAMA_ARG_NO_CACHE_DISK and deterministic mode
        // so benchmark and reproducibility runs never touch disk state implicitly.
        if (env_no_cache_disk() || deterministic_mode) {
            return cfg;
        }
        cfg.path = default_profile_path(fingerprint);
        cfg.enabled = !cfg.path.empty();
        cfg.explicit_path = false;
    }

    if (!cfg.enabled) {
        return cfg;
    }

    if (const char * ro = env_nonempty("LLAMA_MOE_WARMBOOT_READONLY")) {
        cfg.read_only = !is_falsy_token(to_lower_ascii(ro));
    }
    if (const char * a = env_nonempty("LLAMA_MOE_WARMBOOT_ALPHA")) {
        char * end = nullptr;
        const double v = std::strtod(a, &end);
        if (end != a && *end == '\0' && std::isfinite(v)) {
            cfg.session_alpha = std::clamp(v, 0.05, 1.0);
        }
    }
    if (const char * mr = env_nonempty("LLAMA_MOE_WARMBOOT_MIN_ROWS")) {
        char * end = nullptr;
        const long long v = std::strtoll(mr, &end, 10);
        if (end != mr && *end == '\0' && v >= 0) {
            cfg.min_rows_cold   = (uint64_t) v;
            cfg.min_rows_update = (uint64_t) v;
        }
    }
    if (const char * si = env_nonempty("LLAMA_MOE_WARMBOOT_SAVE_S")) {
        char * end = nullptr;
        const long v = std::strtol(si, &end, 10);
        if (end != si && *end == '\0' && v >= 0 && v <= 86400) {
            cfg.save_interval_s = (int32_t) v;
        }
    }
    return cfg;
}

bool llama_moe_warmboot_profile::init(const llama_moe_warmboot_identity & id, const llama_moe_warmboot_config & cfg) {
    active_ = false;
    loaded_ = false;
    prior_sessions_ = 0;
    prior_total_rows_ = 0;
    rows_saved_ = 0;
    layer_offsets_.clear();
    prior_scores_.clear();
    session_hits_.clear();
    session_rows_.clear();

    if (!cfg.enabled || cfg.path.empty() || !id.valid()) {
        return false;
    }

    id_  = id;
    cfg_ = cfg;
    cfg_.session_alpha = std::clamp(cfg_.session_alpha, 0.05, 1.0);

    const uint64_t total = id_.total_entries();
    layer_offsets_.resize(id_.n_cache_layers, 0);
    size_t off = 0;
    for (uint32_t cil = 0; cil < id_.n_cache_layers; ++cil) {
        layer_offsets_[cil] = off;
        off += (size_t) id_.layer_n_expert[cil];
    }
    session_hits_.assign((size_t) total, 0);
    session_rows_.assign(id_.n_cache_layers, 0);
    last_save_time_ = std::chrono::steady_clock::now();
    active_ = true;
    return true;
}

bool llama_moe_warmboot_profile::load() {
    if (!active_) {
        return false;
    }

    FILE * f = std::fopen(cfg_.path.c_str(), "rb");
    if (!f) {
        return false; // cold boot: no profile on disk yet
    }

    struct file_closer {
        FILE * fp;
        ~file_closer() { if (fp) { std::fclose(fp); } }
    } closer{ f };

    uint8_t hdr[kHeaderBytes];
    if (std::fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr)) {
        LLAMA_LOG_WARN("%s: [WARMBOOT] ignoring truncated profile header at %s\n", __func__, cfg_.path.c_str());
        return false;
    }

    const uint32_t magic           = get_le32(hdr + 0);
    const uint32_t version         = get_le32(hdr + 4);
    const uint32_t flags           = get_le32(hdr + 8);
    const uint32_t arch_id         = get_le32(hdr + 12);
    const uint32_t n_model_layers  = get_le32(hdr + 16);
    const uint32_t n_cache_layers  = get_le32(hdr + 20);
    const uint32_t n_expert_total  = get_le32(hdr + 24);
    const uint32_t n_entries_total = get_le32(hdr + 28);
    const uint64_t fingerprint     = get_le64(hdr + 32);
    const uint64_t sessions        = get_le64(hdr + 40);
    const uint64_t total_rows      = get_le64(hdr + 48);
    const uint64_t stored_checksum = get_le64(hdr + 56);

    const uint64_t expected_entries = id_.total_entries();
    if (magic != LLAMA_MOE_WARMBOOT_MAGIC ||
        version != LLAMA_MOE_WARMBOOT_VERSION ||
        flags != 0u ||
        arch_id != id_.arch_id ||
        n_model_layers != id_.n_model_layers ||
        n_cache_layers != id_.n_cache_layers ||
        n_expert_total != id_.n_expert_total ||
        (uint64_t) n_entries_total != expected_entries ||
        fingerprint != id_.fingerprint) {
        LLAMA_LOG_WARN("%s: [WARMBOOT] profile %s rejected (model/layout fingerprint mismatch)\n",
                __func__, cfg_.path.c_str());
        return false;
    }

    const size_t layer_table_bytes = (size_t) n_cache_layers * 4u;
    const size_t score_bytes       = (size_t) n_entries_total * 4u;
    std::vector<uint8_t> payload(layer_table_bytes + score_bytes);
    if (std::fread(payload.data(), 1, payload.size(), f) != payload.size()) {
        LLAMA_LOG_WARN("%s: [WARMBOOT] profile %s rejected (truncated payload)\n", __func__, cfg_.path.c_str());
        return false;
    }
    // Reject trailing garbage bytes.
    uint8_t extra = 0;
    if (std::fread(&extra, 1, 1, f) != 0 || std::ferror(f)) {
        LLAMA_LOG_WARN("%s: [WARMBOOT] profile %s rejected (trailing data or read error)\n",
                __func__, cfg_.path.c_str());
        return false;
    }

    // Verify checksum over header prefix [0..56) and full payload.
    uint64_t chk = kFnvOffset;
    chk = fnv1a_update(chk, hdr, 56);
    chk = fnv1a_update(chk, payload.data(), payload.size());
    if (chk != stored_checksum) {
        LLAMA_LOG_WARN("%s: [WARMBOOT] profile %s rejected (checksum mismatch)\n", __func__, cfg_.path.c_str());
        return false;
    }

    // Verify per-layer expert counts match current cache layout.
    for (uint32_t cil = 0; cil < n_cache_layers; ++cil) {
        const uint32_t file_ne = get_le32(payload.data() + (size_t) cil * 4u);
        if (file_ne != id_.layer_n_expert[cil]) {
            LLAMA_LOG_WARN("%s: [WARMBOOT] profile %s rejected (layer %u expert count mismatch)\n",
                    __func__, cfg_.path.c_str(), cil);
            return false;
        }
    }

    std::vector<float> scores((size_t) n_entries_total, 0.0f);
    const uint8_t * score_ptr = payload.data() + layer_table_bytes;
    bool any_nonzero = false;
    for (size_t i = 0; i < scores.size(); ++i) {
        const float v = get_lef32(score_ptr + i * 4u);
        if (!std::isfinite(v) || v < 0.0f || v > 1.0001f) {
            LLAMA_LOG_WARN("%s: [WARMBOOT] profile %s rejected (invalid score value)\n",
                    __func__, cfg_.path.c_str());
            return false;
        }
        scores[i] = std::min(v, 1.0f);
        if (scores[i] > 0.0f) {
            any_nonzero = true;
        }
    }
    if (!any_nonzero) {
        return false;
    }

    prior_scores_     = std::move(scores);
    prior_sessions_   = sessions;
    prior_total_rows_ = total_rows;
    loaded_           = true;
    return true;
}

void llama_moe_warmboot_profile::observe(int32_t cil, const int32_t * ids, size_t n_ids, int64_t n_rows) {
    if (!active_ || ids == nullptr || n_ids == 0 || n_rows <= 0) {
        return;
    }
    if (cil < 0 || (uint32_t) cil >= id_.n_cache_layers) {
        return;
    }
    const uint32_t ne = id_.layer_n_expert[(size_t) cil];
    if (ne == 0) {
        return;
    }
    uint64_t * hits = session_hits_.data() + layer_offsets_[(size_t) cil];
    for (size_t i = 0; i < n_ids; ++i) {
        const int32_t e = ids[i];
        if (e >= 0 && (uint32_t) e < ne) {
            hits[(size_t) e]++;
        }
    }
    session_rows_[(size_t) cil] += (uint64_t) n_rows;
}

llama_moe_warmboot_snapshot llama_moe_warmboot_profile::snapshot_session() const {
    llama_moe_warmboot_snapshot snap;
    if (!active_) {
        return snap;
    }
    snap.session_hits = session_hits_;
    snap.session_rows = session_rows_;
    uint64_t tot = 0;
    for (uint64_t r : snap.session_rows) {
        tot += r;
    }
    snap.total_session_rows = tot;
    return snap;
}

std::vector<float> llama_moe_warmboot_profile::blended_scores_from(const llama_moe_warmboot_snapshot & snap) const {
    const size_t total = (size_t) id_.total_entries();
    std::vector<float> out(total, 0.0f);
    if (!active_ || snap.session_hits.size() != total || snap.session_rows.size() != id_.n_cache_layers) {
        return out;
    }

    const bool have_prior = loaded_ && prior_scores_.size() == total;
    const double alpha    = std::clamp(cfg_.session_alpha, 0.05, 1.0);

    for (uint32_t cil = 0; cil < id_.n_cache_layers; ++cil) {
        const uint32_t ne = id_.layer_n_expert[cil];
        if (ne == 0) {
            continue;
        }
        const size_t   off  = layer_offsets_[cil];
        const uint64_t rows = snap.session_rows[cil];
        for (uint32_t e = 0; e < ne; ++e) {
            const size_t idx = off + (size_t) e;
            const double r_old = have_prior ? (double) prior_scores_[idx] : 0.0;
            double r = r_old;
            if (rows > 0) {
                const double r_new = std::clamp((double) snap.session_hits[idx] / (double) rows, 0.0, 1.0);
                if (!have_prior) {
                    r = r_new;
                } else {
                    r = alpha * r_new + (1.0 - alpha) * r_old;
                }
            }
            out[idx] = (float) std::clamp(r, 0.0, 1.0);
        }
    }
    return out;
}

std::vector<float> llama_moe_warmboot_profile::blended_scores() const {
    return blended_scores_from(snapshot_session());
}

bool llama_moe_warmboot_profile::should_update_disk(const llama_moe_warmboot_snapshot & snap, bool force) const {
    if (!active_ || cfg_.read_only || cfg_.path.empty()) {
        return false;
    }
    if (snap.total_session_rows == 0 || snap.total_session_rows == rows_saved_) {
        return false;
    }
    if (force) {
        return true;
    }
    // Check that at least one active layer has accumulated enough decode rows.
    const uint64_t min_layer_rows = loaded_ ? cfg_.min_rows_update : cfg_.min_rows_cold;
    for (uint32_t cil = 0; cil < id_.n_cache_layers; ++cil) {
        if (id_.layer_n_expert[cil] > 0 && snap.session_rows[cil] >= min_layer_rows) {
            return true;
        }
    }
    return false;
}

bool llama_moe_warmboot_profile::save_snapshot(const llama_moe_warmboot_snapshot & snap, bool force) {
    if (!active_ || cfg_.read_only || cfg_.path.empty()) {
        return false;
    }

    std::lock_guard<std::mutex> lk(save_mu_);
    if (!should_update_disk(snap, force)) {
        return false;
    }

    const std::vector<float> scores = blended_scores_from(snap);
    if (scores.empty()) {
        return false;
    }
    bool any_nonzero = false;
    for (float s : scores) {
        if (s > 0.0f) {
            any_nonzero = true;
            break;
        }
    }
    if (!any_nonzero) {
        return false;
    }

    // Ensure parent directory exists (best-effort, never throws).
    try {
        const std::filesystem::path p(cfg_.path);
        const std::filesystem::path parent = p.parent_path();
        if (!parent.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(parent, ec);
            if (ec) {
                LLAMA_LOG_WARN("%s: [WARMBOOT] cannot create directory %s: %s\n",
                        __func__, parent.string().c_str(), ec.message().c_str());
                return false;
            }
        }
    } catch (...) {
        return false;
    }

    const uint64_t new_sessions   = prior_sessions_ + 1ull;
    const uint64_t new_total_rows = prior_total_rows_ + snap.total_session_rows;

    const size_t layer_table_bytes = (size_t) id_.n_cache_layers * 4u;
    const size_t score_bytes       = scores.size() * 4u;
    std::vector<uint8_t> payload(layer_table_bytes + score_bytes);
    for (uint32_t cil = 0; cil < id_.n_cache_layers; ++cil) {
        put_le32(payload.data() + (size_t) cil * 4u, id_.layer_n_expert[cil]);
    }
    uint8_t * score_dst = payload.data() + layer_table_bytes;
    for (size_t i = 0; i < scores.size(); ++i) {
        put_lef32(score_dst + i * 4u, scores[i]);
    }

    uint8_t hdr[kHeaderBytes];
    std::memset(hdr, 0, sizeof(hdr));
    put_le32(hdr + 0,  LLAMA_MOE_WARMBOOT_MAGIC);
    put_le32(hdr + 4,  LLAMA_MOE_WARMBOOT_VERSION);
    put_le32(hdr + 8,  0u);
    put_le32(hdr + 12, id_.arch_id);
    put_le32(hdr + 16, id_.n_model_layers);
    put_le32(hdr + 20, id_.n_cache_layers);
    put_le32(hdr + 24, id_.n_expert_total);
    put_le32(hdr + 28, (uint32_t) scores.size());
    put_le64(hdr + 32, id_.fingerprint);
    put_le64(hdr + 40, new_sessions);
    put_le64(hdr + 48, new_total_rows);

    uint64_t chk = kFnvOffset;
    chk = fnv1a_update(chk, hdr, 56);
    chk = fnv1a_update(chk, payload.data(), payload.size());
    put_le64(hdr + 56, chk);

    static std::atomic<uint64_t> tmp_seq{ 0 };
    const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp_path = cfg_.path + ".tmp." + std::to_string(current_pid()) + "." + std::to_string(seq);

    FILE * f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) {
        LLAMA_LOG_WARN("%s: [WARMBOOT] cannot open temp profile %s for writing\n", __func__, tmp_path.c_str());
        return false;
    }

    bool ok = std::fwrite(hdr, 1, sizeof(hdr), f) == sizeof(hdr) &&
              std::fwrite(payload.data(), 1, payload.size(), f) == payload.size();
    if (ok) {
        ok = sync_file_handle(f);
    }
    const bool closed = std::fclose(f) == 0;
    ok = ok && closed;
    if (ok) {
        ok = atomic_replace_file(tmp_path, cfg_.path);
    }
    if (!ok) {
        std::remove(tmp_path.c_str());
        LLAMA_LOG_WARN("%s: [WARMBOOT] failed to atomically save profile %s\n", __func__, cfg_.path.c_str());
        return false;
    }

    rows_saved_     = snap.total_session_rows;
    last_save_time_ = std::chrono::steady_clock::now();
    LLAMA_LOG_INFO("%s: [WARMBOOT] saved profile %s (%zu entries, %llu decode rows this session)\n",
            __func__, cfg_.path.c_str(), scores.size(), (unsigned long long) snap.total_session_rows);
    return true;
}

bool llama_moe_warmboot_profile::save(bool force) {
    return save_snapshot(snapshot_session(), force);
}

bool llama_moe_warmboot_profile::maybe_save_snapshot(const llama_moe_warmboot_snapshot & snap) {
    if (!active_ || cfg_.read_only || cfg_.path.empty()) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(save_mu_);
        if (snap.total_session_rows <= rows_saved_) {
            return false;
        }
        const auto elapsed_s = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - last_save_time_).count();
        if (elapsed_s < cfg_.save_interval_s) {
            return false;
        }
    }
    return save_snapshot(snap, /*force=*/false);
}

bool llama_moe_warmboot_profile::maybe_save() {
    return maybe_save_snapshot(snapshot_session());
}

float llama_moe_warmboot_profile::loaded_score(int32_t cil, int32_t expert) const {
    if (!loaded_ || cil < 0 || (uint32_t) cil >= id_.n_cache_layers) {
        return 0.0f;
    }
    const uint32_t ne = id_.layer_n_expert[(size_t) cil];
    if (expert < 0 || (uint32_t) expert >= ne) {
        return 0.0f;
    }
    const size_t idx = layer_offsets_[(size_t) cil] + (size_t) expert;
    return idx < prior_scores_.size() ? prior_scores_[idx] : 0.0f;
}

std::vector<llama_moe_warmboot_plan_entry> llama_moe_warmboot_profile::select_group_top_k(
        const std::vector<int32_t> & group_layers,
        int32_t                      max_slots) const {
    std::vector<llama_moe_warmboot_plan_entry> ranked;
    if (!loaded_ || max_slots <= 0) {
        return ranked;
    }
    for (int32_t cil : group_layers) {
        if (cil < 0 || (uint32_t) cil >= id_.n_cache_layers) {
            continue;
        }
        const uint32_t ne = id_.layer_n_expert[(size_t) cil];
        if (ne == 0) {
            continue;
        }
        const size_t off = layer_offsets_[(size_t) cil];
        for (uint32_t e = 0; e < ne; ++e) {
            const float sc = prior_scores_[off + (size_t) e];
            if (sc > 0.0f) {
                ranked.push_back({ cil, (int32_t) e, sc });
            }
        }
    }
    std::sort(ranked.begin(), ranked.end(), [](const llama_moe_warmboot_plan_entry & a, const llama_moe_warmboot_plan_entry & b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        if (a.layer != b.layer) {
            return a.layer < b.layer;
        }
        return a.expert < b.expert;
    });
    if (ranked.size() > (size_t) max_slots) {
        ranked.resize((size_t) max_slots);
    }
    return ranked;
}

float llama_moe_warmboot_profile::score_to_initial_crf(float score, float crf_half_life) {
    if (!(score > 0.0f) || !(crf_half_life > 0.0f)) {
        return 1.0f;
    }
    const float denom = 1.0f - std::exp2(-1.0f / crf_half_life);
    if (!(denom > 0.0f)) {
        return 1.0f;
    }
    return std::max(1.0f, score / denom);
}
