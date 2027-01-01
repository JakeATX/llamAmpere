#include "amp_cal_format.h"
#include "amp_portability.h"
#include "amp_yaqa.h"
#include "ai4_v3_encode.h"
#include "ait5v_encode.h"
#include "aitvl_encode.h"
#include "aitvl_encode_batch.h"
#include "ggml.h"
#include "ggml-ait5v.h"
#include "ggml-aitvl.h"
#include "gguf.h"

#ifdef GGML_USE_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <errno.h>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

static constexpr int64_t E_NANO = 512;
static constexpr size_t  MXFP4_MAT_BYTES = 1671168u; // 4096 * 768 * 17 / 32
static constexpr const char * NANO_V3_B5_ENCODER_VERSION = "enc-v1.5-v097";
static constexpr int     NANO_PIPE_NUM_SLOTS = 3;

// Integration hooks for Vernier encoder revision and error-sink capability:
//   - const char * aitvl_encoder_revision(void)
//   - bool ai4_v3_format_supports_sink(enum ggml_type type)
#if defined(AITVL_ENCODER_REVISION_DECLARED)
static inline const char * nano_aitvl_encoder_revision_safe() {
    const char * r = aitvl_encoder_revision();
    return (r && r[0]) ? r : "null";
}
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
extern const char * aitvl_encoder_revision(void) __attribute__((weak));
static inline const char * nano_aitvl_encoder_revision_safe() {
    const char * (*volatile fn)(void) = &aitvl_encoder_revision;
    if (fn) {
        const char * r = fn();
        return (r && r[0]) ? r : "null";
    }
    return "base-unversioned";
}
#else
static inline const char * nano_aitvl_encoder_revision_safe() {
    return "base-unversioned";
}
#endif

#if defined(AI4_V3_FORMAT_SUPPORTS_SINK_DECLARED)
static inline bool nano_format_supports_sink_safe(ggml_type type) {
    return ai4_v3_format_supports_sink(type);
}
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
extern bool ai4_v3_format_supports_sink(enum ggml_type type) __attribute__((weak));
static inline bool nano_format_supports_sink_safe(ggml_type type) {
    bool (*volatile fn)(enum ggml_type) = &ai4_v3_format_supports_sink;
    if (fn) {
        return fn(type);
    }
    return (type == GGML_TYPE_AIT4V_U2_512 || type == GGML_TYPE_AIT5V_U2_512);
}
#else
static inline bool nano_format_supports_sink_safe(ggml_type type) {
    return (type == GGML_TYPE_AIT4V_U2_512 || type == GGML_TYPE_AIT5V_U2_512);
}
#endif

// =================================================================================================
// Versioned Tier Profiles & Format Validation
// =================================================================================================

struct NanoTierProfile {
    std::string              name;
    std::vector<ggml_type>   types;
    std::vector<std::string> names;

    int num_tiers() const { return (int) types.size(); }
    ggml_type type_of(int b) const {
        return (b >= 0 && b < (int) types.size()) ? types[(size_t) b] : GGML_TYPE_COUNT;
    }
    const char * name_of(int b) const {
        return (b >= 0 && b < (int) names.size()) ? names[(size_t) b].c_str() : "?";
    }
    std::string formats_csv() const {
        std::string s;
        for (size_t i = 0; i < names.size(); ++i) {
            if (i > 0) s += ',';
            s += names[i];
        }
        return s;
    }
};

static bool nano_parse_format_name(const std::string & raw, ggml_type & out_type, std::string & canon_name) {
    if (raw == "MXFP4")                              { out_type = GGML_TYPE_MXFP4;        canon_name = "MXFP4";   return true; }
    if (raw == "AIT35V")                             { out_type = GGML_TYPE_AIT35V;       canon_name = "AIT35V";  return true; }
    if (raw == "AIT3V")                              { out_type = GGML_TYPE_AIT3V;        canon_name = "AIT3V";   return true; }
    if (raw == "AIT25V")                             { out_type = GGML_TYPE_AIT25V;       canon_name = "AIT25V";  return true; }
    if (raw == "AIT2V")                              { out_type = GGML_TYPE_AIT2V;        canon_name = "AIT2V";   return true; }
    if (raw == "AIT35V2")                            { out_type = GGML_TYPE_AIT35V2;      canon_name = "AIT35V2"; return true; }
    if (raw == "AIT3V2")                             { out_type = GGML_TYPE_AIT3V2;       canon_name = "AIT3V2";  return true; }
    if (raw == "AIT25V2")                            { out_type = GGML_TYPE_AIT25V2;      canon_name = "AIT25V2"; return true; }
    if (raw == "AIT175V")                            { out_type = GGML_TYPE_AIT175V;      canon_name = "AIT175V"; return true; }
    if (raw == "AIT4V" || raw == "AIT4V_U2_512")     { out_type = GGML_TYPE_AIT4V_U2_512; canon_name = "AIT4V";   return true; }
    if (raw == "AIT5V" || raw == "AIT5V_U2_512")     { out_type = GGML_TYPE_AIT5V_U2_512; canon_name = "AIT5V";   return true; }
    return false;
}

static bool nano_build_tier_profile_from_list(
        const std::string & profile_name,
        const std::vector<std::string> & fmt_names,
        NanoTierProfile & out,
        std::string * err = nullptr) {
    out = NanoTierProfile{};
    if (fmt_names.size() < 2u || fmt_names.size() > 16u) {
        if (err) *err = "tier profile must declare between 2 and 16 tiers";
        return false;
    }
    out.name = profile_name;
    out.types.reserve(fmt_names.size());
    out.names.reserve(fmt_names.size());
    for (size_t i = 0; i < fmt_names.size(); ++i) {
        ggml_type gt = GGML_TYPE_COUNT;
        std::string canon;
        if (!nano_parse_format_name(fmt_names[i], gt, canon)) {
            if (err) *err = "unsupported or unimplemented format '" + fmt_names[i] + "' in tier profile '" + profile_name + "'";
            return false;
        }
        if (i == 0 && gt != GGML_TYPE_MXFP4) {
            if (err) *err = "tier 0 must be MXFP4 (got '" + fmt_names[i] + "')";
            return false;
        }
        out.types.push_back(gt);
        out.names.push_back(std::move(canon));
    }
    return true;
}

static bool nano_resolve_tier_profile(const std::string & name, NanoTierProfile & out, std::string * err = nullptr) {
    if (name == "legacy5") {
        return nano_build_tier_profile_from_list("legacy5", {"MXFP4", "AIT35V", "AIT3V", "AIT25V", "AIT2V"}, out, err);
    }
    if (name == "v2-5") {
        return nano_build_tier_profile_from_list("v2-5", {"MXFP4", "AIT35V2", "AIT3V2", "AIT25V2", "AIT2V"}, out, err);
    }
    if (name == "cold175-5") {
        return nano_build_tier_profile_from_list("cold175-5", {"MXFP4", "AIT35V2", "AIT3V2", "AIT25V2", "AIT175V"}, out, err);
    }
    if (name == "cold175-6") {
        return nano_build_tier_profile_from_list("cold175-6", {"MXFP4", "AIT35V2", "AIT3V2", "AIT25V2", "AIT2V", "AIT175V"}, out, err);
    }
    if (err) *err = "unknown or unsupported tier profile '" + name + "' (supported: legacy5, v2-5, cold175-5, cold175-6)";
    return false;
}

static size_t mat_bytes_for_type(ggml_type type, int64_t M, int64_t K) {
    if (M <= 0 || K <= 0) return 0;
    if (type == GGML_TYPE_MXFP4) {
        return (M == 4096 && K == 768) || (M == 768 && K == 4096) ? MXFP4_MAT_BYTES : 0u;
    }
    if (type == GGML_TYPE_AIT5V_U2_512) {
        if ((M % AIT5V_SLAB_ROWS) != 0 || (K % AIT5V_BLOCK_K) != 0) return 0;
        const size_t sb = ggml_ait5v_slab_nbytes(K);
        return sb ? (size_t) (M / AIT5V_SLAB_ROWS) * sb : 0u;
    }
    if (type == GGML_TYPE_AIT4V_U2_512) {
        if ((M % AIT5V_SLAB_ROWS) != 0 || (K % AIT5V_BLOCK_K) != 0) return 0;
        const size_t sb = ggml_ait4v_slab_nbytes(K);
        return sb ? (size_t) (M / AIT5V_SLAB_ROWS) * sb : 0u;
    }
    if (ggml_is_aitvl(type)) {
        if ((M % AITVL_SLAB_ROWS) != 0) return 0;
        const size_t sb = ggml_aitvl_slab_nbytes(type, K);
        return sb ? (size_t) (M / AITVL_SLAB_ROWS) * sb : 0u;
    }
    return 0;
}

static std::string raw_sha256_bytes_hex(const uint8_t * data, size_t nbytes) {
    amp::Sha256 sha;
    if (nbytes > 0) sha.update(data, nbytes);
    return amp::Sha256::to_hex(sha.finish());
}

static bool raw_sha256_file_hex(const fs::path & path, std::string & hex_out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    amp::Sha256 sha;
    std::vector<uint8_t> buf(65536u);
    while (ifs) {
        ifs.read(reinterpret_cast<char *>(buf.data()), (std::streamsize) buf.size());
        const std::streamsize got = ifs.gcount();
        if (got > 0) sha.update(buf.data(), (size_t) got);
    }
    if (!ifs.eof() && ifs.fail()) return false;
    hex_out = amp::Sha256::to_hex(sha.finish());
    return true;
}

static bool write_file_atomic(const fs::path & dst, const uint8_t * data, size_t nbytes) {
    fs::path tmp = dst;
    tmp += ".tmp";
#if defined(_WIN32)
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        if (nbytes > 0) {
            ofs.write(reinterpret_cast<const char *>(data), (std::streamsize) nbytes);
            if (!ofs) { ofs.close(); std::error_code ec; fs::remove(tmp, ec); return false; }
        }
        ofs.flush();
        if (!ofs) { ofs.close(); std::error_code ec; fs::remove(tmp, ec); return false; }
    }
    std::error_code ec;
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::remove(dst, ec);
        ec.clear();
        fs::rename(tmp, dst, ec);
    }
    return !ec;
#else
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    size_t off = 0;
    while (off < nbytes) {
        ssize_t n = ::write(fd, data + off, std::min<size_t>(16u << 20, nbytes - off));
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd); ::unlink(tmp.c_str()); return false;
        }
        if (n == 0) { ::close(fd); ::unlink(tmp.c_str()); return false; }
        off += (size_t) n;
    }
    if (::fsync(fd) != 0) { ::close(fd); ::unlink(tmp.c_str()); return false; }
    ::close(fd);
    return ::rename(tmp.c_str(), dst.c_str()) == 0;
#endif
}

static fs::path bucket_sha_sidecar_path(const fs::path & bin_path) {
    fs::path p = bin_path;
    p += ".sha256";
    return p;
}

static bool write_bucket_atomic_with_digest(const fs::path & dst, const uint8_t * data, size_t nbytes) {
    if (!write_file_atomic(dst, data, nbytes)) return false;
    const std::string line = raw_sha256_bytes_hex(data, nbytes) + "  " + dst.filename().string() + "\n";
    return write_file_atomic(bucket_sha_sidecar_path(dst),
                             reinterpret_cast<const uint8_t *>(line.data()),
                             line.size());
}

static bool bucket_complete_on_disk(const fs::path & dst, size_t expect_sz, bool allow_unverified_legacy) {
    std::error_code ec;
    if (!fs::exists(dst, ec) || ec) return false;
    if (fs::file_size(dst, ec) != expect_sz || ec) return false;
    const fs::path sp = bucket_sha_sidecar_path(dst);
    if (!fs::exists(sp, ec) || ec) {
        return allow_unverified_legacy;
    }
    std::ifstream ifs(sp);
    std::string recorded;
    if (!(ifs >> recorded) || recorded.size() != 64u) return false;
    std::string actual;
    if (!raw_sha256_file_hex(dst, actual)) return false;
    return actual == recorded;
}

struct NanoGgufTensorMeta {
    uint64_t  offset = 0;
    uint64_t  nbytes = 0;
    ggml_type type   = GGML_TYPE_COUNT;
    int64_t   ne[4]  = { 0, 0, 0, 0 };
};

static bool get_gguf_tensor_meta(
        const std::string & path,
        std::unordered_map<std::string, NanoGgufTensorMeta> & meta_out,
        uint64_t & data_start_out,
        uint64_t & file_size_out) {
    meta_out.clear();
    std::error_code ec;
    file_size_out = (uint64_t) fs::file_size(fs::path(path), ec);
    if (ec || file_size_out == 0) return false;

    struct ggml_context * mc = nullptr;
    gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&mc };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) return false;
    data_start_out = (uint64_t) gguf_get_data_offset(g);
    const int64_t nt = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < nt; ++i) {
        const char * nm = gguf_get_tensor_name(g, i);
        NanoGgufTensorMeta m{};
        m.offset = data_start_out + (uint64_t) gguf_get_tensor_offset(g, i);
        m.type   = gguf_get_tensor_type(g, i);
        if (mc) {
            if (struct ggml_tensor * t = ggml_get_tensor(mc, nm)) {
                m.type   = t->type;
                m.nbytes = (uint64_t) ggml_nbytes(t);
                for (int d = 0; d < 4; ++d) m.ne[d] = t->ne[d];
            }
        }
        meta_out[nm] = m;
    }
    gguf_free(g);
    if (mc) ggml_free(mc);
    return true;
}

static bool load_tsv_plan(
        const std::string & path,
        const std::string & cli_profile,
        std::map<std::pair<int, std::string>, std::vector<int>> & out,
        NanoTierProfile & profile_out,
        std::string * err = nullptr) {
    out.clear();
    std::ifstream ifs(path);
    if (!ifs) {
        if (err) *err = "cannot open plan TSV: " + path;
        return false;
    }

    std::string hdr_profile;
    std::vector<std::string> hdr_formats;
    std::vector<std::pair<int, std::string>> raw_lines;
    std::string line;
    int line_no = 0;

    auto trim = [](std::string s) {
        size_t a = 0;
        while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        size_t b = s.size();
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
        return s.substr(a, b - a);
    };

    while (std::getline(ifs, line)) {
        ++line_no;
        const std::string t = trim(line);
        if (t.empty()) continue;
        if (t[0] == '#') {
            std::string body = trim(t.substr(1));
            auto parse_kv = [&](const char * key, std::string & val_out) -> bool {
                const size_t klen = std::strlen(key);
                if (body.rfind(key, 0) != 0) return false;
                std::string rest = trim(body.substr(klen));
                if (!rest.empty() && (rest[0] == ':' || rest[0] == '=')) {
                    val_out = trim(rest.substr(1));
                    return true;
                }
                return false;
            };
            std::string val;
            if (parse_kv("tier_profile", val) && !val.empty()) {
                hdr_profile = val;
            } else if (parse_kv("tier_formats", val) && !val.empty()) {
                hdr_formats.clear();
                for (char & ch : val) if (ch == ',') ch = ' ';
                std::istringstream fss(val);
                std::string tok;
                while (fss >> tok) hdr_formats.push_back(tok);
            }
            continue;
        }
        raw_lines.emplace_back(line_no, t);
    }

    // Resolve tier profile with strict conflict detection between CLI and TSV header.
    if (!hdr_formats.empty()) {
        const std::string pname = !hdr_profile.empty() ? hdr_profile : (!cli_profile.empty() ? cli_profile : "custom");
        if (!nano_build_tier_profile_from_list(pname, hdr_formats, profile_out, err)) return false;
        if (!cli_profile.empty()) {
            NanoTierProfile cli_p;
            if (!nano_resolve_tier_profile(cli_profile, cli_p, err)) return false;
            if (cli_p.types != profile_out.types) {
                if (err) *err = "CLI --tier-profile '" + cli_profile + "' (" + cli_p.formats_csv() +
                                ") disagrees with TSV # tier_formats (" + profile_out.formats_csv() + ")";
                return false;
            }
        }
    } else if (!hdr_profile.empty()) {
        if (!cli_profile.empty() && cli_profile != hdr_profile) {
            if (err) *err = "CLI --tier-profile '" + cli_profile + "' disagrees with TSV # tier_profile '" + hdr_profile + "'";
            return false;
        }
        if (!nano_resolve_tier_profile(hdr_profile, profile_out, err)) return false;
    } else {
        const std::string use_p = !cli_profile.empty() ? cli_profile : "legacy5";
        if (!nano_resolve_tier_profile(use_p, profile_out, err)) return false;
    }

    const int n_tiers = profile_out.num_tiers();
    for (const auto & item : raw_lines) {
        const int ln = item.first;
        std::istringstream iss(item.second);
        int layer = -1;
        std::string role;
        if (!(iss >> layer >> role)) {
            if (err) *err = "malformed plan TSV row at line " + std::to_string(ln);
            return false;
        }
        if (layer < 0 || (role != "up" && role != "down")) {
            if (err) *err = "invalid layer/role (" + std::to_string(layer) + ", '" + role + "') at line " + std::to_string(ln);
            return false;
        }
        std::vector<int> v(E_NANO, 0);
        for (int e = 0; e < E_NANO; ++e) {
            if (!(iss >> v[(size_t) e])) {
                if (err) *err = "short plan TSV row at line " + std::to_string(ln) + " (expected " + std::to_string(E_NANO) + " tiers)";
                return false;
            }
            if (v[(size_t) e] < 0 || v[(size_t) e] >= n_tiers) {
                if (err) *err = "out-of-range tier ID " + std::to_string(v[(size_t) e]) + " at line " + std::to_string(ln) +
                                " expert " + std::to_string(e) + " (profile '" + profile_out.name + "' allows 0.." + std::to_string(n_tiers - 1) + ")";
                return false;
            }
        }
        std::string extra;
        if (iss >> extra) {
            if (err) *err = "unexpected trailing token '" + extra + "' at line " + std::to_string(ln);
            return false;
        }
        if (!out.emplace(std::make_pair(layer, role), std::move(v)).second) {
            if (err) *err = "duplicate plan TSV entry for layer " + std::to_string(layer) + " role '" + role + "' at line " + std::to_string(ln);
            return false;
        }
    }
    if (out.empty()) {
        if (err) *err = "plan TSV contains no layer entries: " + path;
        return false;
    }
    return true;
}

static bool unpack_yaqa_shared_full_a(const amp::AmpYaqaFactor & yf, int64_t expected_M, std::vector<double> & A_out) {
    if (yf.M != expected_M || expected_M <= 0) return false;
    const int64_t M = yf.M;
    const size_t ntri = (size_t) M * (size_t) (M + 1) / 2u;
    if (!yf.a_is_moe_shared_full || yf.A_triu_f32.size() < ntri) return false;
    A_out.assign((size_t) M * (size_t) M, 0.0);
    size_t p = 0;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = r; c < M; ++c) {
            const double v = (double) yf.A_triu_f32[p++];
            A_out[(size_t) r * M + c] = v;
            A_out[(size_t) c * M + r] = v;
        }
    }
    return true;
}

// =================================================================================================
// 3-Pinned-Slot Driver Pipeline (Reader/Converter Pool -> Batched GPU -> Validator/Writer)
// =================================================================================================

static bool nano_env_legacy_defaults() {
    const char * e = std::getenv("LLAMA_DEFAULTS");
    return (e && std::strcmp(e, "legacy") == 0);
}

static bool nano_enc_ctx_enabled() {
    if (nano_env_legacy_defaults()) return false;
    const char * e = std::getenv("AMP_ENC_CTX");
    if (e && e[0] != '\0' && std::atoi(e) == 0) return false;
    return true;
}

// Kill switch: AMP_NANO_PIPE=0, AMP_ENC_BATCH=1 (or <=1), or LLAMA_DEFAULTS=legacy
// falls back cleanly to the legacy serial encode path.
static bool nano_pipe_enabled() {
    if (nano_env_legacy_defaults()) return false;
    if (const char * ep = std::getenv("AMP_NANO_PIPE")) {
        if (ep[0] != '\0' && std::atoi(ep) <= 0) return false;
    }
    if (const char * eb = std::getenv("AMP_ENC_BATCH")) {
        if (eb[0] != '\0' && std::atoi(eb) <= 1) return false;
    }
    return true;
}

static int nano_resolve_pipe_threads(const char * env_name, int def_val, int min_v, int max_v) {
    if (const char * e = std::getenv(env_name)) {
        if (e[0] != '\0') {
            const int v = std::atoi(e);
            if (v >= 1) return std::min(max_v, std::max(min_v, v));
        }
    }
    return std::min(max_v, std::max(min_v, def_val));
}

static int nano_slot_cap_for_bucket(ggml_type gtype, int64_t M, bool has_row_plan, int requested_B = 0) {
    const int eff_b = aitvl_enc_batch_size(gtype, requested_B);
    if (aitvl_batch_is_ait5v_type(gtype)) return eff_b;
    if (has_row_plan) return eff_b; // br=16 down: B=32 (512 refine CTAs)
    if (M >= 2048) return std::min(eff_b, 8); // up (M=4096): already 4096 CTAs/expert, keep pinned RAM compact
    return std::min(eff_b, std::max(1, (int) (4096 / std::max<int64_t>(1, M))));
}

static bool nano_validate_expert_data(ggml_type type, const uint8_t * data, size_t nbytes, int64_t K) {
    if (!data || nbytes == 0) return false;
    if (ggml_is_aitvl(type)) return ggml_aitvl_validate_data(type, data, nbytes, K);
    if (type == GGML_TYPE_AIT5V_U2_512) return ggml_ait5v_validate_data(data, nbytes);
    if (type == GGML_TYPE_AIT4V_U2_512) return ggml_ait4v_validate_data(data, nbytes);
    return false;
}

// Thread-safe stateless random-access file reader (POSIX pread; mutex-guarded fallback on Windows).
class NanoFileReader {
public:
    NanoFileReader() = default;
    ~NanoFileReader() { close(); }
    NanoFileReader(const NanoFileReader &) = delete;
    NanoFileReader & operator=(const NanoFileReader &) = delete;

    bool open(const std::string & path) {
        close();
#if defined(_WIN32)
        ifs_.open(path, std::ios::binary);
        return ifs_.is_open();
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        return fd_ >= 0;
#endif
    }

    void close() {
#if defined(_WIN32)
        if (ifs_.is_open()) ifs_.close();
#else
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    }

    bool pread_exact(uint64_t off, uint8_t * dst, size_t nbytes) const {
#if defined(_WIN32)
        std::lock_guard<std::mutex> lk(win_mu_);
        ifs_.clear();
        ifs_.seekg((std::streamoff) off, std::ios::beg);
        ifs_.read(reinterpret_cast<char *>(dst), (std::streamsize) nbytes);
        return (size_t) ifs_.gcount() == nbytes;
#else
        if (fd_ < 0) return false;
        size_t done = 0;
        while (done < nbytes) {
            const ssize_t n = ::pread(fd_, dst + done, nbytes - done, (off_t) (off + (uint64_t) done));
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            done += (size_t) n;
        }
        return true;
#endif
    }

private:
#if defined(_WIN32)
    mutable std::mutex    win_mu_;
    mutable std::ifstream ifs_;
#else
    int fd_ = -1;
#endif
};

// Grow-only pinned host buffer (cudaHostAlloc when GGML_USE_CUDA, automatic heap fallback).
template <typename T>
class NanoPinnedBuf {
public:
    NanoPinnedBuf() = default;
    ~NanoPinnedBuf() { release(); }
    NanoPinnedBuf(const NanoPinnedBuf &) = delete;
    NanoPinnedBuf & operator=(const NanoPinnedBuf &) = delete;

    bool ensure(size_t n) {
        if (n <= cap_) return true;
        release();
        if (n == 0) return true;
#ifdef GGML_USE_CUDA
        const size_t bytes = n * sizeof(T);
        void * p = nullptr;
        const cudaError_t err = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
        if (err == cudaSuccess && p != nullptr) {
            ptr_ = static_cast<T *>(p);
            cap_ = n;
            pinned_ = true;
            return true;
        }
        (void) cudaGetLastError();
#endif
        ptr_ = new (std::nothrow) T[n];
        if (!ptr_) return false;
        cap_ = n;
        pinned_ = false;
        return true;
    }

    void release() {
        if (!ptr_) return;
#ifdef GGML_USE_CUDA
        if (pinned_) {
            cudaFreeHost(ptr_);
        } else {
            delete[] ptr_;
        }
#else
        delete[] ptr_;
#endif
        ptr_ = nullptr;
        cap_ = 0;
        pinned_ = false;
    }

    T *    data() const { return ptr_; }
    size_t capacity() const { return cap_; }
    bool   is_pinned() const { return pinned_; }

private:
    T *    ptr_    = nullptr;
    size_t cap_    = 0;
    bool   pinned_ = false;
};

// Tiny reusable thread pool for parallel per-chunk reader/converter and validator/writer stages.
// Exception-safe: every task decrements remaining count via RAII so wait can never deadlock.
class NanoMiniPool {
public:
    explicit NanoMiniPool(int n_threads) {
        const int nw = std::max(1, n_threads);
        if (nw <= 1) return;
        workers_.reserve((size_t) (nw - 1));
        for (int i = 0; i < nw - 1; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~NanoMiniPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto & t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    NanoMiniPool(const NanoMiniPool &) = delete;
    NanoMiniPool & operator=(const NanoMiniPool &) = delete;

    int num_threads() const { return (int) workers_.size() + 1; }

    template <typename Fn>
    void parallel_for(int count, const std::atomic<bool> & cancel, Fn && fn) {
        if (count <= 0) return;
        if (workers_.empty() || count == 1) {
            for (int i = 0; i < count; ++i) {
                if (cancel.load(std::memory_order_acquire)) break;
                fn(i);
            }
            return;
        }
        std::function<void(int)> task_fn = [&](int idx) { fn(idx); };
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_     = &task_fn;
            cur_cancel_ = &cancel;
            cur_count_  = count;
            cur_next_.store(0, std::memory_order_relaxed);
            cur_active_ = (int) workers_.size() + 1;
            ++gen_;
        }
        cv_work_.notify_all();

        struct CallerActiveGuard {
            NanoMiniPool * self;
            ~CallerActiveGuard() {
                std::unique_lock<std::mutex> lk(self->mu_);
                if (--self->cur_active_ > 0) {
                    self->cv_done_.wait(lk, [this]() { return self->cur_active_ == 0; });
                }
                self->cur_fn_     = nullptr;
                self->cur_cancel_ = nullptr;
                self->cur_count_  = 0;
            }
        } caller_guard{ this };
        run_items(task_fn, count, cancel);
    }

private:
    void run_items(const std::function<void(int)> & fn, int count, const std::atomic<bool> & cancel) {
        while (true) {
            if (cancel.load(std::memory_order_acquire)) break;
            const int i = cur_next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            fn(i);
        }
    }

    void worker_loop() {
        uint64_t seen_gen = 0;
        while (true) {
            const std::function<void(int)> * fn = nullptr;
            const std::atomic<bool> * cancel = nullptr;
            int count = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this, seen_gen]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
                fn       = cur_fn_;
                cancel   = cur_cancel_;
                count    = cur_count_;
            }
            struct ActiveGuard {
                NanoMiniPool * self;
                ~ActiveGuard() {
                    std::lock_guard<std::mutex> lk(self->mu_);
                    if (--self->cur_active_ == 0) self->cv_done_.notify_one();
                }
            } guard{ this };
            if (fn && cancel) {
                run_items(*fn, count, *cancel);
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    const std::function<void(int)> * cur_fn_ = nullptr;
    const std::atomic<bool> * cur_cancel_ = nullptr;
    int cur_count_ = 0;
    std::atomic<int> cur_next_{ 0 };
    int cur_active_ = 0;
};

struct NanoEncodeBackend {
    using BatchFn = std::function<int(
        AitvlEncCtx * ctx, int B, ggml_type type, int64_t M, int64_t K,
        AitvlBatchExpert * experts, int n_experts, AitvlBatchStats * stats_out)>;
    using SingleFn = std::function<int(
        AitvlEncCtx * ctx, ggml_type type, int64_t M, int64_t K,
        const AitvlBatchExpert & ex)>;
    using ValidateFn = std::function<bool(ggml_type type, const uint8_t * data, size_t nbytes, int64_t K)>;
    using WriteFn = std::function<bool(const fs::path & dst, const uint8_t * data, size_t nbytes)>;

    BatchFn    encode_batch;
    SingleFn   encode_single;
    ValidateFn validate;
    WriteFn    write_atomic;
};

static int nano_default_encode_single(
        AitvlEncCtx * ctx,
        ggml_type gtype,
        int64_t M, int64_t K,
        const AitvlBatchExpert & ex) {
    if (!ex.W_host || !ex.dst_host || ex.dst_nbytes == 0) return 1;
    const bool has_row_plan = (ex.row_plan != nullptr && !ex.row_plan->U_O.empty());
#ifdef GGML_USE_CUDA
    if (aitvl_batch_is_ait5v_type(gtype)) {
        if (has_row_plan) {
            return ai4_v3_cuda_encode_tensor_twosided(
                    gtype, ex.W_host, M, K, ex.col_plan, ex.row_plan, ex.pis_host, ex.opts,
                    ex.dst_host, ex.dst_nbytes, nullptr);
        }
        return (gtype == GGML_TYPE_AIT5V_U2_512)
            ? ait5v_cuda_encode_tensor_ex(ex.W_host, M, K, ex.col_plan, ex.pis_host, ex.opts, ex.dst_host, ex.dst_nbytes, nullptr)
            : ait4v_cuda_encode_tensor_ex(ex.W_host, M, K, ex.col_plan, ex.pis_host, ex.opts, ex.dst_host, ex.dst_nbytes, nullptr);
    }
    if (has_row_plan) {
        return aitvl_cuda_encode_twosided_ctx(
                ctx, gtype, ex.W_host, M, K, ex.col_plan, ex.row_plan, ex.pis_host, ex.opts,
                ex.dst_host, ex.dst_nbytes, nullptr);
    }
    return aitvl_cuda_encode_tensor_ex_ctx(
            ctx, gtype, ex.W_host, M, K, ex.col_plan, ex.pis_host, ex.opts,
            ex.dst_host, ex.dst_nbytes, nullptr);
#else
    (void) ctx;
    if (aitvl_batch_is_ait5v_type(gtype)) {
        if (has_row_plan) {
            return ai4_v3_cpu_encode_tensor_twosided(
                    gtype, ex.W_host, M, K, ex.col_plan, ex.row_plan, ex.pis_host, ex.opts,
                    ex.dst_host, ex.dst_nbytes) ? 0 : 4;
        }
        const bool ok = (gtype == GGML_TYPE_AIT5V_U2_512)
            ? ait5v_cpu_encode_tensor_ex(ex.W_host, M, K, ex.col_plan, ex.pis_host, ex.opts, ex.dst_host, ex.dst_nbytes)
            : ait4v_cpu_encode_tensor_ex(ex.W_host, M, K, ex.col_plan, ex.pis_host, ex.opts, ex.dst_host, ex.dst_nbytes);
        return ok ? 0 : 4;
    }
    if (has_row_plan) {
        if (ex.row_plan->M == M && ex.row_plan->U_O.size() < (size_t) M * (size_t) M) return 3;
        return aitvl_cpu_encode_twosided(
                gtype, ex.W_host, M, K, ex.col_plan, ex.row_plan, ex.pis_host, ex.opts,
                ex.dst_host, ex.dst_nbytes) ? 0 : 4;
    }
    return aitvl_cpu_encode_tensor_ex(
            gtype, ex.W_host, M, K, ex.col_plan, ex.pis_host, ex.opts,
            ex.dst_host, ex.dst_nbytes) ? 0 : 4;
#endif
}

static int nano_default_encode_batch(
        AitvlEncCtx * ctx,
        int B,
        ggml_type gtype,
        int64_t M, int64_t K,
        AitvlBatchExpert * experts,
        int n_experts,
        AitvlBatchStats * stats_out) {
#ifdef GGML_USE_CUDA
    if (aitvl_batch_is_ait5v_type(gtype)) {
        return ait5v_cuda_encode_batch_b16(B, gtype, M, K, experts, n_experts, 1024, 1, stats_out);
    }
    return aitvl_cuda_encode_batch(ctx, B, gtype, M, K, experts, n_experts, stats_out);
#else
    if (stats_out) *stats_out = AitvlBatchStats{};
    const int eff_b = aitvl_enc_batch_size(gtype, B);
    if (stats_out) stats_out->effective_B = eff_b;
    int first_err = 0;
    for (int i = 0; i < n_experts; ++i) {
        experts[i].rc = 0;
        experts[i].needs_retry = false;
        if (!experts[i].W_host || !experts[i].dst_host || experts[i].dst_nbytes == 0) {
            experts[i].rc = 1;
            experts[i].needs_retry = true;
            if (stats_out) stats_out->num_retries++;
            if (first_err == 0) first_err = 1;
            continue;
        }
        if (experts[i].row_plan && !experts[i].row_plan->U_O.empty() && experts[i].row_plan->M == M &&
            experts[i].row_plan->U_O.size() < (size_t) M * (size_t) M) {
            experts[i].rc = 3;
            experts[i].needs_retry = true;
            if (stats_out) stats_out->num_retries++;
            if (first_err == 0) first_err = 3;
            continue;
        }
        if (aitvl_batch_is_ait5v_type(gtype) && aitvl_batch_effective_br(experts[i].row_plan, M) > 0) {
            experts[i].rc = -31;
            experts[i].needs_retry = true;
            if (stats_out) stats_out->num_retries++;
            continue;
        }
        const int rc = nano_default_encode_single(ctx, gtype, M, K, experts[i]);
        experts[i].rc = rc;
        if (rc != 0) {
            experts[i].needs_retry = true;
            if (stats_out) stats_out->num_retries++;
            if (first_err == 0) first_err = rc;
        }
    }
    if (stats_out) stats_out->num_batches = (n_experts + eff_b - 1) / std::max(1, eff_b);
    return first_err;
#endif
}

static NanoEncodeBackend nano_make_default_backend() {
    NanoEncodeBackend be;
    be.encode_batch  = nano_default_encode_batch;
    be.encode_single = nano_default_encode_single;
    be.validate      = nano_validate_expert_data;
    be.write_atomic  = write_bucket_atomic_with_digest;
    return be;
}

struct NanoPipeStats {
    double   prep_ms      = 0.0;
    double   gpu_ms       = 0.0;
    double   val_write_ms = 0.0;
    double   wall_ms      = 0.0;
    int64_t  encoded      = 0;
    int64_t  n_batches    = 0;
    int64_t  n_retries    = 0;
    int64_t  n_direct     = 0;
    uint64_t sunk_cols    = 0;
};

struct NanoPreparedExpert {
    size_t bucket_idx = 0;
    int    expert_id  = -1;
    float * W_ptr     = nullptr;
    uint8_t * dst_ptr = nullptr;
    size_t dst_nbytes = 0;
    ai4_v3_encode_opts opts{};
    uint64_t sink_count = 0;
    const ai4_v3_hess_plan * shared_col_plan = nullptr;
    ai4_v3_hess_plan owned_col_plan{};
    bool has_owned_col_plan = false;
    const ai4_v3_row_hess_plan * row_plan = nullptr;
    const float * pis_host = nullptr;
    std::vector<uint8_t> dead_mask;
    int enc_rc = 0;
};

struct NanoBucketJob {
    int         bucket_id = 0;
    std::string fmt_name;
    ggml_type   gtype     = GGML_TYPE_MXFP4;
    int64_t     M         = 0;
    int64_t     K         = 0;
    size_t      mb        = 0;
    int         slot_cap  = 1;
    std::string role;
    std::string tname;
    fs::path    dst_path;
    std::vector<int> es;

    ai4_v3_hess_plan shared_up_plan{};
    bool             have_shared_up_plan = false;
    ai4_v3_hess_plan mtp_proxy_plan{};
    bool             have_mtp_proxy_plan = false;
    const ai4_v3_row_hess_plan * row_plan = nullptr;

    std::function<int(size_t bucket_idx, int expert_id, NanoPreparedExpert & item, std::string & err_out)> prep_fn;

    std::vector<uint8_t>  out_buf;
    std::atomic<size_t>   validated_count{ 0 };
    std::atomic<uint64_t> sunk_cols{ 0 };
};

// Group slot experts by batching compatibility and dispatch through the batched API with
// mandatory needs_retry fallback to single-expert encode.
static int nano_encode_slot_grouped(
        AitvlEncCtx * ctx,
        const NanoEncodeBackend & be,
        ggml_type gtype,
        int64_t M, int64_t K,
        int requested_B,
        std::vector<NanoPreparedExpert> & items,
        int count,
        NanoPipeStats & stats,
        std::string & err_out) {
    if (count <= 0) return 0;

    std::vector<AitvlBatchExpert> all_bex((size_t) count);
    for (int i = 0; i < count; ++i) {
        NanoPreparedExpert & it = items[(size_t) i];
        it.sink_count = 0;
        AitvlBatchExpert & ex = all_bex[(size_t) i];
        ex.W_host     = it.W_ptr;
        ex.pis_host   = it.pis_host;
        ex.col_plan   = it.has_owned_col_plan ? &it.owned_col_plan : it.shared_col_plan;
        ex.row_plan   = it.row_plan;
        ex.opts       = it.opts;
        ex.opts.dead_col_mask  = it.dead_mask.empty() ? nullptr : it.dead_mask.data();
        ex.opts.sink_count_out = &it.sink_count;
        ex.dst_host   = it.dst_ptr;
        ex.dst_nbytes = it.dst_nbytes;
        ex.rc         = 0;
        ex.needs_retry = false;
    }

    // Partition into maximal compatible plan groups so valid experts never get evicted by
    // a mismatched or invalid (e.g. short-anchor U_O) item at index 0.
    std::vector<std::vector<int>> groups;
    std::vector<int> isolated;
    for (int i = 0; i < count; ++i) {
        const bool self_ok = aitvl_batch_can_group(all_bex[(size_t) i], all_bex[(size_t) i], gtype, M, K);
        if (!self_ok) {
            isolated.push_back(i);
            continue;
        }
        bool placed = false;
        for (auto & g : groups) {
            if (aitvl_batch_can_group(all_bex[(size_t) g[0]], all_bex[(size_t) i], gtype, M, K)) {
                g.push_back(i);
                placed = true;
                break;
            }
        }
        if (!placed) {
            groups.push_back({ i });
        }
    }
    for (int idx : isolated) {
        groups.push_back({ idx });
    }

    int first_err = 0;
    for (const auto & g : groups) {
        const int gn = (int) g.size();
        const AitvlBatchExpert & anchor = all_bex[(size_t) g[0]];
        const bool has_rp = (aitvl_batch_effective_br(anchor.row_plan, M) > 0);
        const bool is_ait5v = aitvl_batch_is_ait5v_type(gtype);

        // Large-M one-sided matrices (Nano `up`: M=4096, K=768) already launch 4096 CTAs per
        // expert and use cuBLAS full-H feedback -> run direct ctx single-expert
        // (100% bit-exact with serial, still overlapped with Stage 1 & Stage 3 pools).
        const bool prefer_direct_single = (!is_ait5v && !has_rp && M >= 2048);

        if (prefer_direct_single) {
            for (int j = 0; j < gn; ++j) {
                const int orig = g[(size_t) j];
                const int rc = be.encode_single(ctx, gtype, M, K, all_bex[(size_t) orig]);
                items[(size_t) orig].enc_rc = rc;
                stats.n_direct++;
                if (rc != 0 && first_err == 0) {
                    first_err = rc;
                    err_out = "single-expert encode failed for e=" + std::to_string(items[(size_t) orig].expert_id) +
                              " rc=" + std::to_string(rc);
                }
            }
            continue;
        }

        std::vector<AitvlBatchExpert> gbex((size_t) gn);
        for (int j = 0; j < gn; ++j) gbex[(size_t) j] = all_bex[(size_t) g[(size_t) j]];

        int eff_b = aitvl_enc_batch_size(gtype, requested_B);
        if (!is_ait5v && !has_rp && M < 2048) {
            eff_b = std::min(eff_b, std::max(1, (int) (4096 / std::max<int64_t>(1, M))));
        }

        AitvlBatchStats bst{};
        const int brc = be.encode_batch(ctx, eff_b, gtype, M, K, gbex.data(), gn, &bst);
        stats.n_batches += std::max<int64_t>(1, bst.num_batches);

        bool any_marked = false;
        for (int j = 0; j < gn; ++j) {
            if (gbex[(size_t) j].needs_retry || gbex[(size_t) j].rc != 0) {
                any_marked = true;
                break;
            }
        }
        // Always inspect every expert's needs_retry and rc even when brc == 0.
        // Also, if brc != 0 without per-expert flags (e.g. early format/device error), retry all items.
        const bool retry_all = (brc != 0 && !any_marked);
        for (int j = 0; j < gn; ++j) {
            const int orig = g[(size_t) j];
            if (retry_all || gbex[(size_t) j].needs_retry || gbex[(size_t) j].rc != 0) {
                stats.n_retries++;
                const int rrc = be.encode_single(ctx, gtype, M, K, gbex[(size_t) j]);
                items[(size_t) orig].enc_rc = rrc;
                if (rrc != 0 && first_err == 0) {
                    first_err = rrc;
                    const int b_code = (gbex[(size_t) j].rc != 0) ? gbex[(size_t) j].rc : brc;
                    err_out = "retry single-expert encode failed for e=" + std::to_string(items[(size_t) orig].expert_id) +
                              " batch_rc=" + std::to_string(b_code) +
                              " retry_rc=" + std::to_string(rrc);
                }
            } else {
                items[(size_t) orig].enc_rc = 0;
            }
        }
    }
    return first_err;
}

class NanoThreeSlotPipeline {
public:
    NanoThreeSlotPipeline(int n_readers, int n_validators, NanoEncodeBackend backend = nano_make_default_backend())
        : reader_pool_(n_readers),
          validator_pool_(n_validators),
          backend_(std::move(backend)) {
#ifdef GGML_USE_CUDA
        if (nano_enc_ctx_enabled()) {
            enc_ctx_ = aitvl_enc_ctx_create();
        }
#endif
    }

    ~NanoThreeSlotPipeline() {
#ifdef GGML_USE_CUDA
        if (enc_ctx_) {
            aitvl_enc_ctx_destroy(enc_ctx_);
            enc_ctx_ = nullptr;
        }
        aitvl_cuda_release_caches();
#endif
    }

    NanoThreeSlotPipeline(const NanoThreeSlotPipeline &) = delete;
    NanoThreeSlotPipeline & operator=(const NanoThreeSlotPipeline &) = delete;

    AitvlEncCtx * ctx() const { return enc_ctx_; }

    int run_buckets(
            std::vector<std::shared_ptr<NanoBucketJob>> & jobs,
            NanoPipeStats & stats_out,
            std::string & err_out) {
        stats_out = NanoPipeStats{};
        err_out.clear();
        if (jobs.empty()) return 0;

        struct ChunkTask {
            std::shared_ptr<NanoBucketJob> job;
            size_t idx_begin = 0;
            size_t idx_end   = 0;
            bool   is_first  = false;
            bool   is_last   = false;
        };
        std::vector<ChunkTask> chunks;
        size_t max_w_floats = 0;
        size_t max_dst_bytes = 0;
        for (auto & job : jobs) {
            if (!job || job->es.empty()) continue;
            const int cap = std::max(1, job->slot_cap);
            const size_t n = job->es.size();
            for (size_t off = 0; off < n; off += (size_t) cap) {
                const size_t end = std::min(n, off + (size_t) cap);
                const size_t cnt = end - off;
                max_w_floats  = std::max(max_w_floats,  cnt * (size_t) job->M * (size_t) job->K);
                max_dst_bytes = std::max(max_dst_bytes, cnt * job->mb);
                chunks.push_back({ job, off, end, off == 0, end == n });
            }
        }
        if (chunks.empty()) return 0;

        for (int s = 0; s < NANO_PIPE_NUM_SLOTS; ++s) {
            if (!slots_[s].W_buf.ensure(max_w_floats) || !slots_[s].dst_buf.ensure(max_dst_bytes)) {
                err_out = "failed allocating pinned host slot buffer";
                return 4;
            }
        }

        const auto t_wall0 = std::chrono::steady_clock::now();

        std::mutex mu;
        std::condition_variable cv;
        std::deque<int> free_q;
        for (int s = 0; s < NANO_PIPE_NUM_SLOTS; ++s) free_q.push_back(s);
        std::deque<int> gpu_q;
        std::deque<int> val_q;
        bool reader_done = false;
        bool gpu_done    = false;

        std::atomic<bool> cancel{ false };
        std::atomic<int>  first_err{ 0 };
        std::mutex        err_mu;
        std::string       first_err_msg;

        auto trigger_error = [&](int rc, const std::string & msg) {
            if (rc == 0) rc = 4;
            int expected = 0;
            if (first_err.compare_exchange_strong(expected, rc, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> elk(err_mu);
                first_err_msg = msg;
            }
            cancel.store(true, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mu);
            }
            cv.notify_all();
        };

        double prep_ms_acc = 0.0;
        double val_ms_acc  = 0.0;
        std::atomic<int64_t> validated_total{ 0 };

        // Stage 1: Reader + converter worker pool fills Slot i+1.
        std::thread reader_thr([&]() {
            struct DoneGuard {
                std::mutex & mu;
                std::condition_variable & cv;
                bool & done;
                ~DoneGuard() {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        done = true;
                    }
                    cv.notify_all();
                }
            } dg{ mu, cv, reader_done };

            try {
                for (const auto & ch : chunks) {
                    if (cancel.load(std::memory_order_acquire)) break;

                    int s = -1;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&]() { return !free_q.empty() || cancel.load(std::memory_order_acquire); });
                        if (cancel.load(std::memory_order_acquire)) break;
                        s = free_q.front();
                        free_q.pop_front();
                    }

                    const auto tp0 = std::chrono::steady_clock::now();
                    Slot & sl = slots_[s];
                    sl.job     = ch.job;
                    sl.is_last = ch.is_last;
                    sl.count   = (int) (ch.idx_end - ch.idx_begin);
                    sl.items.resize((size_t) sl.count);

                    if (ch.is_first) {
                        ch.job->validated_count.store(0, std::memory_order_relaxed);
                        ch.job->sunk_cols.store(0, std::memory_order_relaxed);
                        ch.job->out_buf.resize(ch.job->es.size() * ch.job->mb);
                    }

                    const size_t mat_floats = (size_t) ch.job->M * (size_t) ch.job->K;
                    reader_pool_.parallel_for(sl.count, cancel, [&](int k) {
                        try {
                            const size_t bidx = ch.idx_begin + (size_t) k;
                            const int eid = ch.job->es[bidx];
                            NanoPreparedExpert & it = sl.items[(size_t) k];
                            it = NanoPreparedExpert{};
                            it.bucket_idx = bidx;
                            it.expert_id  = eid;
                            it.W_ptr      = sl.W_buf.data() + (size_t) k * mat_floats;
                            it.dst_ptr    = sl.dst_buf.data() + (size_t) k * ch.job->mb;
                            it.dst_nbytes = ch.job->mb;
                            it.row_plan   = ch.job->row_plan;

                            std::string perr;
                            const int prc = ch.job->prep_fn(bidx, eid, it, perr);
                            if (prc != 0) {
                                trigger_error(prc, perr.empty()
                                    ? ("prep failed for " + ch.job->tname + " e=" + std::to_string(eid))
                                    : perr);
                            }
                        } catch (const std::exception & ex) {
                            trigger_error(7, std::string("reader worker exception: ") + ex.what());
                        } catch (...) {
                            trigger_error(7, "reader worker unknown exception");
                        }
                    });

                    prep_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

                    if (cancel.load(std::memory_order_acquire)) {
                        sl.job.reset();
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            free_q.push_back(s);
                        }
                        cv.notify_all();
                        break;
                    }

                    {
                        std::lock_guard<std::mutex> lk(mu);
                        gpu_q.push_back(s);
                    }
                    cv.notify_all();
                }
            } catch (const std::exception & ex) {
                trigger_error(7, std::string("reader stage exception: ") + ex.what());
            } catch (...) {
                trigger_error(7, "reader stage unknown exception");
            }
        });

        // Stage 3: Validator + writer worker pool drains Slot i-1 (CPU validation ON for every expert).
        std::thread val_thr([&]() {
            try {
                while (true) {
                    int s = -1;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&]() {
                            return !val_q.empty() || gpu_done || cancel.load(std::memory_order_acquire);
                        });
                        if (cancel.load(std::memory_order_acquire)) {
                            while (!val_q.empty()) {
                                const int ds = val_q.front();
                                val_q.pop_front();
                                slots_[ds].job.reset();
                                free_q.push_back(ds);
                            }
                            cv.notify_all();
                            break;
                        }
                        if (val_q.empty() && gpu_done) break;
                        s = val_q.front();
                        val_q.pop_front();
                    }

                    const auto tv0 = std::chrono::steady_clock::now();
                    Slot & sl = slots_[s];
                    std::shared_ptr<NanoBucketJob> job = sl.job;
                    const bool is_last = sl.is_last;

                    validator_pool_.parallel_for(sl.count, cancel, [&](int k) {
                        try {
                            const NanoPreparedExpert & it = sl.items[(size_t) k];
                            if (!backend_.validate(job->gtype, it.dst_ptr, it.dst_nbytes, job->K)) {
                                trigger_error(5, "ERROR validate " + job->tname +
                                                 " e=" + std::to_string(it.expert_id) +
                                                 " tier=" + job->fmt_name);
                                return;
                            }
                            std::memcpy(job->out_buf.data() + it.bucket_idx * job->mb, it.dst_ptr, it.dst_nbytes);
                            job->sunk_cols.fetch_add(it.sink_count, std::memory_order_relaxed);
                            job->validated_count.fetch_add(1, std::memory_order_relaxed);
                            validated_total.fetch_add(1, std::memory_order_relaxed);
                        } catch (const std::exception & ex) {
                            trigger_error(7, std::string("validator worker exception: ") + ex.what());
                        } catch (...) {
                            trigger_error(7, "validator worker unknown exception");
                        }
                    });

                    // Release slot back to Stage 1 immediately after validating + copying to out_buf,
                    // BEFORE fsyncing the completed bucket file so Stage 1 never stalls on disk sync.
                    sl.job.reset();
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        free_q.push_back(s);
                    }
                    cv.notify_all();

                    if (is_last && !cancel.load(std::memory_order_acquire)) {
                        if (job->validated_count.load(std::memory_order_acquire) != job->es.size()) {
                            trigger_error(5, "ERROR incomplete validated expert count for " + job->dst_path.string());
                        } else if (!backend_.write_atomic(job->dst_path, job->out_buf.data(), job->out_buf.size())) {
                            trigger_error(6, "ERROR atomic write " + job->dst_path.string());
                        }
                        std::vector<uint8_t>().swap(job->out_buf);
                    }

                    val_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                }
            } catch (const std::exception & ex) {
                trigger_error(7, std::string("validator stage exception: ") + ex.what());
            } catch (...) {
                trigger_error(7, "validator stage unknown exception");
            }
        });

        struct ThreadJoinGuard {
            std::thread & t1;
            std::thread & t2;
            std::mutex & mu;
            std::condition_variable & cv;
            bool & gpu_done;
            std::atomic<bool> & cancel;
            ~ThreadJoinGuard() {
                if (t1.joinable() || t2.joinable()) {
                    cancel.store(true, std::memory_order_release);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        gpu_done = true;
                    }
                    cv.notify_all();
                    if (t1.joinable()) t1.join();
                    if (t2.joinable()) t2.join();
                }
            }
        } join_guard{ reader_thr, val_thr, mu, cv, gpu_done, cancel };

        // Stage 2: GPU encode stage on caller thread encodes Slot i grouped by plan.
        try {
            while (true) {
                int s = -1;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&]() {
                        return !gpu_q.empty() || reader_done || cancel.load(std::memory_order_acquire);
                    });
                    if (cancel.load(std::memory_order_acquire)) {
                        while (!gpu_q.empty()) {
                            const int ds = gpu_q.front();
                            gpu_q.pop_front();
                            slots_[ds].job.reset();
                            free_q.push_back(ds);
                        }
                        cv.notify_all();
                        break;
                    }
                    if (gpu_q.empty() && reader_done) break;
                    s = gpu_q.front();
                    gpu_q.pop_front();
                }

                const auto tg0 = std::chrono::steady_clock::now();
                Slot & sl = slots_[s];
                std::string gerr;
                const int grc = nano_encode_slot_grouped(
                        enc_ctx_, backend_, sl.job->gtype, sl.job->M, sl.job->K,
                        sl.job->slot_cap, sl.items, sl.count, stats_out, gerr);
                stats_out.gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();

                if (grc != 0) {
                    trigger_error(4, "ERROR encode " + sl.job->tname + " tier=" + sl.job->fmt_name +
                                     " (" + gerr + ")");
                    sl.job.reset();
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        free_q.push_back(s);
                    }
                    cv.notify_all();
                    break;
                }

                {
                    std::lock_guard<std::mutex> lk(mu);
                    val_q.push_back(s);
                }
                cv.notify_all();
            }
        } catch (const std::exception & ex) {
            trigger_error(7, std::string("gpu stage exception: ") + ex.what());
        } catch (...) {
            trigger_error(7, "gpu stage unknown exception");
        }

        {
            std::lock_guard<std::mutex> lk(mu);
            gpu_done = true;
        }
        cv.notify_all();
        if (reader_thr.joinable()) reader_thr.join();
        if (val_thr.joinable()) val_thr.join();
        for (int s = 0; s < NANO_PIPE_NUM_SLOTS; ++s) {
            slots_[s].items.clear();
            slots_[s].job.reset();
        }

        stats_out.prep_ms      = prep_ms_acc;
        stats_out.val_write_ms = val_ms_acc;
        stats_out.wall_ms      = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wall0).count();
        stats_out.encoded      = validated_total.load(std::memory_order_relaxed);
        for (const auto & j : jobs) {
            if (j) stats_out.sunk_cols += j->sunk_cols.load(std::memory_order_relaxed);
        }

        const int err_rc = first_err.load(std::memory_order_acquire);
        if (err_rc != 0) {
            std::lock_guard<std::mutex> elk(err_mu);
            err_out = first_err_msg;
        }
        return err_rc;
    }

private:
    struct Slot {
        NanoPinnedBuf<float>            W_buf;
        NanoPinnedBuf<uint8_t>          dst_buf;
        std::vector<NanoPreparedExpert> items;
        std::shared_ptr<NanoBucketJob>  job;
        int                             count   = 0;
        bool                            is_last = false;
    };

    Slot              slots_[NANO_PIPE_NUM_SLOTS];
    NanoMiniPool      reader_pool_;
    NanoMiniPool      validator_pool_;
    NanoEncodeBackend backend_;
    AitvlEncCtx *     enc_ctx_ = nullptr;
};

#ifndef NANO_V3_B5_NO_MAIN
int main(int argc, char ** argv) {
    std::string model_path, cal_path, mtp_cal_path, yaqa_path, plan_tsv, out_dir, cli_tier_profile;
    int layer_lo = 3, layer_hi = 37;
    bool mtp_ait2v = false;
    bool use_twosided = true;
    bool allow_coarse_row_br = false;
    bool allow_mixed_rev = false;
    bool allow_degraded_cal = false;
    bool allow_yaqa_drop = false;
    bool allow_model_mismatch = false;
    int row_br = 16; // U_O row block size (default 16 => 48 blocks on M=768; >16 requires --allow-coarse-row-br)
    float sink_cap = 0.25f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--cal" && i + 1 < argc) cal_path = argv[++i];
        else if (a == "--mtp-cal" && i + 1 < argc) mtp_cal_path = argv[++i];
        else if (a == "--yaqa" && i + 1 < argc) yaqa_path = argv[++i];
        else if (a == "--plan-tsv" && i + 1 < argc) plan_tsv = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--tier-profile" && i + 1 < argc) cli_tier_profile = argv[++i];
        else if (a == "--layers" && i + 1 < argc) {
            if (std::sscanf(argv[++i], "%d:%d", &layer_lo, &layer_hi) != 2) return 2;
        }
        else if (a == "--mtp-ait2v") mtp_ait2v = true;
        else if (a == "--no-twosided") use_twosided = false;
        else if (a == "--row-br" && i + 1 < argc) row_br = std::atoi(argv[++i]);
        else if (a == "--allow-coarse-row-br") allow_coarse_row_br = true;
        else if (a == "--allow-mixed-rev") allow_mixed_rev = true;
        else if (a == "--allow-degraded-cal") allow_degraded_cal = true;
        else if (a == "--allow-yaqa-drop") allow_yaqa_drop = true;
        else if (a == "--allow-model-mismatch") allow_model_mismatch = true;
        else if (a == "--sink-cap" && i + 1 < argc) sink_cap = std::atof(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }
    if (row_br < 16 || row_br > 256 || (row_br % 16) != 0) {
        fprintf(stderr, "ERROR: --row-br must be a multiple of 16 in [16..256] (got %d)\n", row_br);
        return 2;
    }
    if (row_br > 16 && !allow_coarse_row_br) {
        fprintf(stderr, "ERROR: --row-br %d (> 16) degrades two-sided row-block LDLQ coupling; keep 16 or pass --allow-coarse-row-br\n", row_br);
        return 2;
    }
    if (!std::isfinite(sink_cap) || sink_cap < 0.0f) {
        fprintf(stderr, "ERROR: --sink-cap must be finite and >= 0\n");
        return 2;
    }
    const char * env_max_br_raw = std::getenv("AMP_AITVL_MAX_BR");
    if (env_max_br_raw && env_max_br_raw[0]) {
        char * endp = nullptr; errno = 0;
        const long env_br = std::strtol(env_max_br_raw, &endp, 10);
        if (!endp || endp == env_max_br_raw || *endp != '\0' || errno == ERANGE || env_br < 16 || env_br > 256 || (env_br % 16) != 0) {
            fprintf(stderr, "ERROR: AMP_AITVL_MAX_BR must be a multiple of 16 in [16..256] (got '%s')\n", env_max_br_raw);
            return 2;
        }
        if (env_br > 16 && !allow_coarse_row_br) {
            fprintf(stderr, "ERROR: AMP_AITVL_MAX_BR=%ld (> 16) degrades two-sided row-block LDLQ coupling; unset/set to 16 or pass --allow-coarse-row-br\n", env_br);
            return 2;
        }
    }
    if (model_path.empty() || cal_path.empty() || plan_tsv.empty() || out_dir.empty()) {
        fprintf(stderr, "Usage: %s -m <native.gguf> --cal <cal.ampcal> [--mtp-cal <mtp.ampcal>] [--yaqa <v5.ampyaqa>] --plan-tsv <plan.tsv> --out-dir <dir> [--tier-profile legacy5|v2-5|cold175-5|cold175-6] [--layers L0:L1] [--mtp-ait2v] [--row-br 16]\n", argv[0]);
        return 2;
    }

    // Load & strictly validate plan TSV + tier profile BEFORE touching out_dir or identity files.
    std::map<std::pair<int, std::string>, std::vector<int>> plan;
    NanoTierProfile tier_profile;
    std::string err;
    if (!load_tsv_plan(plan_tsv, cli_tier_profile, plan, tier_profile, &err)) {
        fprintf(stderr, "ERROR loading plan TSV: %s\n", err.c_str());
        return 2;
    }

    auto hash_file_hex_checked = [&](const std::string & p, const char * label, std::string & hex_out) -> bool {
        if (p.empty()) { hex_out = "none"; return true; }
        std::array<uint8_t, 32> d{}; uint64_t sz = 0;
        if (!amp::fingerprint_file_sha256(p, d, sz)) {
            fprintf(stderr, "ERROR: failed fingerprinting %s file '%s'\n", label, p.c_str());
            return false;
        }
        hex_out = amp::Sha256::to_hex(d);
        return true;
    };

    std::array<uint8_t, 32> model_fp_bytes{};
    uint64_t model_fp_size = 0;
    if (!amp::fingerprint_gguf_header(model_path, model_fp_bytes, model_fp_size)) {
        fprintf(stderr, "ERROR: failed fingerprinting model GGUF '%s'\n", model_path.c_str());
        return 2;
    }
    const std::string fp_model = amp::Sha256::to_hex(model_fp_bytes);
    std::string fp_cal, fp_mtp_cal, fp_yaqa, fp_plan;
    if (!hash_file_hex_checked(cal_path, "calibration", fp_cal) ||
        !hash_file_hex_checked(mtp_cal_path, "MTP calibration", fp_mtp_cal) ||
        !hash_file_hex_checked(yaqa_path, "YAQA", fp_yaqa) ||
        !hash_file_hex_checked(plan_tsv, "plan TSV", fp_plan)) {
        return 2;
    }

    auto check_model_identity = [&](
            const std::array<uint8_t, 32> & rec_sha,
            uint64_t rec_size,
            const char * label,
            const std::string & path) -> bool {
        if (rec_sha == model_fp_bytes && rec_size == model_fp_size) return true;
        if (allow_model_mismatch) {
            fprintf(stderr, "[nano_v3_b5_encode] WARNING: --allow-model-mismatch: %s '%s' model fingerprint (%s, %llu B) != GGUF (%s, %llu B)\n",
                    label, path.c_str(),
                    amp::Sha256::to_hex(rec_sha).c_str(), (unsigned long long) rec_size,
                    fp_model.c_str(), (unsigned long long) model_fp_size);
            return true;
        }
        fprintf(stderr, "ERROR: %s '%s' was generated for a different model!\n"
                        "  recorded: sha=%s size=%llu\n"
                        "  GGUF    : sha=%s size=%llu\n"
                        "  Refusing to encode with mismatched calibration/YAQA (pass --allow-model-mismatch to override).\n",
                label, path.c_str(),
                amp::Sha256::to_hex(rec_sha).c_str(), (unsigned long long) rec_size,
                fp_model.c_str(), (unsigned long long) model_fp_size);
        return false;
    };

    amp::AmpCalReader cal;
    if (!cal.open(cal_path, &err)) { fprintf(stderr, "ERROR opening .ampcal: %s\n", err.c_str()); return 2; }
    if (!amp::amp_check_degraded_cal(cal.meta(), cal_path, "calibration", allow_degraded_cal, &err)) {
        fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 2;
    }
    if (!check_model_identity(cal.meta().model_sha256, cal.meta().model_file_size, "calibration", cal_path)) {
        return 2;
    }

    amp::AmpCalReader mtp_cal;
    bool have_mtp_cal = false;
    if (!mtp_cal_path.empty()) {
        if (!mtp_cal.open(mtp_cal_path, &err)) { fprintf(stderr, "ERROR opening --mtp-cal: %s\n", err.c_str()); return 2; }
        if (!amp::amp_check_degraded_cal(mtp_cal.meta(), mtp_cal_path, "MTP calibration", allow_degraded_cal, &err)) {
            fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 2;
        }
        if (!check_model_identity(mtp_cal.meta().model_sha256, mtp_cal.meta().model_file_size, "MTP calibration", mtp_cal_path)) {
            return 2;
        }
        have_mtp_cal = true;
    }

    amp::AmpYaqaReader yaqa;
    bool have_yaqa = false;
    if (!yaqa_path.empty()) {
        if (!yaqa.open(yaqa_path, &err)) { fprintf(stderr, "ERROR opening .ampyaqa: %s\n", err.c_str()); return 2; }
        if (!check_model_identity(yaqa.model_sha256(), yaqa.model_file_size(), "YAQA", yaqa_path)) {
            return 2;
        }
        have_yaqa = true;
    }

    std::unordered_map<std::string, NanoGgufTensorMeta> t_meta;
    uint64_t data_start = 0, gguf_file_size = 0;
    if (!get_gguf_tensor_meta(model_path, t_meta, data_start, gguf_file_size)) {
        fprintf(stderr, "ERROR reading GGUF header/metadata\n");
        return 2;
    }

    // Refuse wholly missing MoE layers present in the GGUF within [layer_lo..layer_hi].
    for (int l = layer_lo; l <= layer_hi; ++l) {
        if (l == 40) continue;
        const std::string up_nm = "blk." + std::to_string(l) + ".ffn_up_exps.weight";
        const std::string dn_nm = "blk." + std::to_string(l) + ".ffn_down_exps.weight";
        const bool gguf_has_moe = (t_meta.count(up_nm) > 0 || t_meta.count(dn_nm) > 0);
        if (gguf_has_moe) {
            if (plan.find({l, "up"}) == plan.end()) {
                fprintf(stderr, "ERROR: GGUF contains MoE layer %d (%s) but plan TSV is missing role 'up'\n", l, up_nm.c_str());
                return 2;
            }
            if (plan.find({l, "down"}) == plan.end()) {
                fprintf(stderr, "ERROR: GGUF contains MoE layer %d (%s) but plan TSV is missing role 'down'\n", l, dn_nm.c_str());
                return 2;
            }
        }
    }

    std::vector<int> layers_to_run;
    for (const auto & kv : plan) {
        int l = kv.first.first;
        if (l >= layer_lo && l <= layer_hi) {
            if (std::find(layers_to_run.begin(), layers_to_run.end(), l) == layers_to_run.end())
                layers_to_run.push_back(l);
        }
    }
    if (mtp_ait2v) {
        if (std::find(layers_to_run.begin(), layers_to_run.end(), 40) == layers_to_run.end())
            layers_to_run.push_back(40);
    }
    std::sort(layers_to_run.begin(), layers_to_run.end());
    if (layers_to_run.empty()) {
        fprintf(stderr, "ERROR: no layers in range %d:%d found in plan TSV '%s'\n", layer_lo, layer_hi, plan_tsv.c_str());
        return 2;
    }

    // Fail closed up front if any non-MTP layer in layers_to_run is missing either `up` or `down`,
    // or if any requested non-zero tier format is incompatible with the role's (M, K) geometry.
    const int n_tiers = tier_profile.num_tiers();
    int mtp_ait2v_tier = -1;
    for (int b = 1; b < n_tiers; ++b) {
        if (tier_profile.type_of(b) == GGML_TYPE_AIT2V) { mtp_ait2v_tier = b; break; }
    }
    if (mtp_ait2v && mtp_ait2v_tier < 0) {
        fprintf(stderr, "ERROR: --mtp-ait2v requires an AIT2V tier in profile '%s' (%s)\n",
                tier_profile.name.c_str(), tier_profile.formats_csv().c_str());
        return 2;
    }

    for (int layer : layers_to_run) {
        const bool is_mtp = (layer == 40);
        for (const std::string & role : { std::string("up"), std::string("down") }) {
            const int64_t M = (role == "up") ? 4096 : 768;
            const int64_t K = (role == "up") ? 768  : 4096;
            const std::string tname = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight";

            auto mit = t_meta.find(tname);
            if (mit == t_meta.end()) {
                fprintf(stderr, "ERROR: missing tensor '%s' in GGUF '%s'\n", tname.c_str(), model_path.c_str());
                return 2;
            }
            const NanoGgufTensorMeta & tm = mit->second;
            if (tm.type != GGML_TYPE_MXFP4 || tm.ne[0] != K || tm.ne[1] != M || tm.ne[2] != E_NANO || tm.ne[3] != 1) {
                fprintf(stderr, "ERROR: tensor '%s' geometry/type mismatch in GGUF (got type=%d ne=[%lld,%lld,%lld,%lld], expected MXFP4 [%lld,%lld,%lld,1])\n",
                        tname.c_str(), (int) tm.type,
                        (long long) tm.ne[0], (long long) tm.ne[1], (long long) tm.ne[2], (long long) tm.ne[3],
                        (long long) K, (long long) M, (long long) E_NANO);
                return 2;
            }
            const uint64_t tensor_bytes = (uint64_t) E_NANO * (uint64_t) MXFP4_MAT_BYTES;
            if (tm.offset > gguf_file_size || tensor_bytes > gguf_file_size - tm.offset) {
                fprintf(stderr, "ERROR: tensor '%s' exceeds GGUF file size (%llu + %llu > %llu)\n",
                        tname.c_str(), (unsigned long long) tm.offset,
                        (unsigned long long) tensor_bytes, (unsigned long long) gguf_file_size);
                return 2;
            }

            if (!is_mtp) {
                auto pit = plan.find({layer, role});
                if (pit == plan.end()) {
                    fprintf(stderr, "ERROR: missing required plan TSV row for layer %d role '%s'\n", layer, role.c_str());
                    return 2;
                }
                for (int t_id : pit->second) {
                    if (t_id == 0) continue;
                    const ggml_type gt = tier_profile.type_of(t_id);
                    if (mat_bytes_for_type(gt, M, K) == 0) {
                        fprintf(stderr, "ERROR: tier %d (%s) is incompatible with %s shape M=%lld K=%lld\n",
                                t_id, tier_profile.name_of(t_id), tname.c_str(), (long long) M, (long long) K);
                        return 2;
                    }
                }
            }
        }
    }

    // Check out_dir and bind encoder_identity.txt AFTER all input/geometry preflight checks pass.
    fs::create_directories(out_dir);
    const fs::path enc_id_path = fs::path(out_dir) / "encoder_identity.txt";
    bool found_legacy_bin = false;
    if (!fs::exists(enc_id_path)) {
        for (const auto & entry : fs::directory_iterator(out_dir)) {
            const std::string fn = entry.path().filename().string();
            if (fn.rfind("layer_", 0) == 0 && entry.path().extension() == ".bin") {
                found_legacy_bin = true;
                break;
            }
        }
        if (found_legacy_bin && !allow_mixed_rev) {
            fprintf(stderr, "ERROR: '%s' contains pre-existing layer_*.bin shards with NO encoder_identity.txt.\n"
                            "       Refusing to stamp legacy/unversioned shards as %s / row_br=%d.\n"
                            "       Use a clean --out-dir (recommended) or pass --allow-mixed-rev (unsafe).\n",
                    out_dir.c_str(), NANO_V3_B5_ENCODER_VERSION, row_br);
            return 2;
        }
    }

    const bool any_degraded_cal = cal.meta().degraded || (have_mtp_cal && mtp_cal.meta().degraded);
    // Bind out_dir shards to complete encoder, every byte-changing env switch, tier profile, and input identity.
    std::ostringstream id_ss;
    id_ss << "enc_ver=" << NANO_V3_B5_ENCODER_VERSION << "\n"
          << "aitvl_rev=" << nano_aitvl_encoder_revision_safe() << "\n"
          << "tier_profile=" << tier_profile.name << "\n"
          << "tier_formats=" << tier_profile.formats_csv() << "\n"
          << "row_br=" << row_br << "\n"
          << "env_max_br=" << (env_max_br_raw ? env_max_br_raw : "") << "\n"
          << "use_twosided=" << (use_twosided ? 1 : 0) << "\n"
          << "allow_yaqa_drop=" << (allow_yaqa_drop ? 1 : 0) << "\n"
          << "allow_model_mismatch=" << (allow_model_mismatch ? 1 : 0) << "\n"
          << "sink_cap=" << sink_cap << "\n"
          << "layers=" << layer_lo << ":" << layer_hi << "\n"
          << "mtp_ait2v=" << (mtp_ait2v ? 1 : 0) << "\n"
          << "degraded_cal=" << (any_degraded_cal ? 1 : 0) << "\n";
    for (const char * k : {
            "AMP_AITVL_NO_HREFINE", "AMP_AITVL_PAR_ENC", "AMP_AITVL_SHIFTED_BEAM",
            "AMP_AITVL_INTRA_LDLQ", "AMP_AITVL_LEGACY_FP16_U2",
            "AMP_AITVL_V2_BEAM", "AMP_AITVL_V2_EXACT", "AMP_AITVL_V2_P1",
            "AMP_AITVL_V2_COOP_G", "AMP_AITVL_V2_NCLOSE", "AMP_AITVL_V2_LEGACY_STEER",
            "AMP_AITVL_TWOSIDED_HOST_FALLBACK",
            "AMP_AIT25V2_SKIP_HREF", "AMP_AIT2V_COOP_G", "AMP_AIT2V_KEEP", "AMP_AIT3V_KEEP",
            "AMP_AIT175V_EXACT", "AMP_AIT175V_BEAM", "AMP_AIT175V_KEEP",
            "AMP_AIT4V_KEEP", "AMP_AIT4V_STARTS", "AMP_AIT5V_KEEP", "AMP_AIT5V_STARTS",
            "AMP_AIT5V_LEGACY_ENC", "AMP_AIT5V_LEGACY_BEAM",
            "AMP_AIT5V_PREBEAM_SINK", "AMP_AIT5V_PREBEAM_ITERS",
            "AMP_CHOLESKY_HOST_FALLBACK", "AMP_ENC_GPU_ROT", "AMP_ENC_REFINE_EXIT" }) {
        const char * v = std::getenv(k);
        id_ss << "env_" << k << "=" << (v ? v : "") << "\n";
    }
    id_ss << "model_fp=" << fp_model << "\n"
          << "cal_sha=" << fp_cal << "\n"
          << "mtp_cal_sha=" << fp_mtp_cal << "\n"
          << "yaqa_sha=" << fp_yaqa << "\n"
          << "plan_sha=" << fp_plan << "\n";
    const std::string cur_enc_id = id_ss.str();
    if (fs::exists(enc_id_path)) {
        std::ifstream ifs(enc_id_path);
        std::string prev_id((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (prev_id != cur_enc_id && !allow_mixed_rev) {
            fprintf(stderr, "ERROR: %s mismatch! Refusing to resume incompatible shards.\n  existing:\n%s  current:\n%s  Use a clean --out-dir or pass --allow-mixed-rev (unsafe).\n",
                    enc_id_path.string().c_str(), prev_id.c_str(), cur_enc_id.c_str());
            return 2;
        }
    } else if (!found_legacy_bin) {
        if (!write_file_atomic(enc_id_path, reinterpret_cast<const uint8_t *>(cur_enc_id.data()), cur_enc_id.size())) {
            fprintf(stderr, "ERROR writing %s\n", enc_id_path.string().c_str());
            return 2;
        }
    }

    const bool use_pipe = nano_pipe_enabled();
    const amp::AmpCpuInfo cpu_info = amp::amp_cpu_info();
    const int n_readers    = nano_resolve_pipe_threads("AMP_NANO_PIPE_READERS",    cpu_info.physical_in_mask / 2, 2, 8);
    const int n_validators = nano_resolve_pipe_threads("AMP_NANO_PIPE_VALIDATORS", cpu_info.physical_in_mask / 4, 2, 4);

    printf("[nano_v3_b5_encode] %s aitvl_rev=%s profile=%s(%s) row_br=%d degraded_cal=%d pipe=%s readers=%d validators=%d batch_cap=%d ctx=%d\n",
           NANO_V3_B5_ENCODER_VERSION, nano_aitvl_encoder_revision_safe(),
           tier_profile.name.c_str(), tier_profile.formats_csv().c_str(),
           row_br, any_degraded_cal ? 1 : 0,
           use_pipe ? "3slot" : "serial", use_pipe ? n_readers : 1, use_pipe ? n_validators : 1,
           aitvl_enc_batch_size(GGML_TYPE_AIT25V), nano_enc_ctx_enabled() ? 1 : 0);
    fflush(stdout);

    auto build_proxy_diag_for_role = [&](const std::string & role, int64_t K_want, std::vector<double> & out_diag, int & src_layer_out) -> bool {
        out_diag.clear();
        src_layer_out = -1;
        for (int l = 39; l >= 0; --l) {
            const std::string probe_name = "blk." + std::to_string(l) + ".ffn_" + role + "_exps.weight";
            const uint32_t gid = cal.find_group_for_tensor(probe_name);
            if (gid == UINT32_MAX) continue;
            amp::AmpHessGroupData phg;
            std::string perr;
            if (!cal.load_hess_group(gid, phg, &perr) || phg.K != K_want) continue;
            out_diag.assign((size_t) K_want, 0.0);
            int n_used = 0;
            if (phg.kind == amp::AMP_HESS_MOE_SHARED_PLUS_DIAG && !phg.shared_triu_f32.empty()) {
                std::vector<double> H_tmp;
                if (amp::AmpCalReader::unpack_triu_to_f64(phg.shared_triu_f32.data(), K_want, H_tmp) &&
                    H_tmp.size() == (size_t) K_want * (size_t) K_want) {
                    for (int64_t c = 0; c < K_want; ++c) out_diag[(size_t) c] = std::max(0.0, H_tmp[(size_t) c * K_want + c]);
                    n_used = 1;
                }
            }
            if (n_used == 0) {
                std::vector<double> d_tmp;
                for (int e = 0; e < (int) phg.n_experts; ++e) {
                    if (amp::AmpCalReader::reconstruct_slice_diag(phg, e, d_tmp) && (int64_t) d_tmp.size() == K_want) {
                        for (int64_t c = 0; c < K_want; ++c) out_diag[(size_t) c] += std::max(0.0, d_tmp[(size_t) c]);
                        ++n_used;
                    }
                }
                if (n_used > 0) {
                    const double inv_n = 1.0 / (double) n_used;
                    for (int64_t c = 0; c < K_want; ++c) out_diag[(size_t) c] *= inv_n;
                }
            }
            if (n_used > 0) {
                double sum = 0.0;
                for (double v : out_diag) sum += v;
                if (sum > 0.0 && std::isfinite(sum)) {
                    src_layer_out = l;
                    return true;
                }
            }
        }
        return false;
    };

    const ggml_type_traits * mx = ggml_get_type_traits(GGML_TYPE_MXFP4);
    if (!mx || !mx->to_float) { fprintf(stderr, "ERROR missing MXFP4 to_float trait\n"); return 2; }

    NanoFileReader model_reader;
    if (!model_reader.open(model_path)) { fprintf(stderr, "ERROR opening model file\n"); return 2; }

    std::unique_ptr<NanoThreeSlotPipeline> pipeline;
    if (use_pipe) {
        pipeline = std::make_unique<NanoThreeSlotPipeline>(n_readers, n_validators);
    }

    std::vector<uint8_t> serial_raw_mx;
    std::vector<float>   serial_W_f32;
    if (!use_pipe) {
        serial_raw_mx.resize(MXFP4_MAT_BYTES);
        serial_W_f32.resize(4096 * 768);
    }

    auto t_global0 = std::chrono::steady_clock::now();
    int64_t total_encoded = 0;

    for (int layer : layers_to_run) {
        for (const std::string & role : { std::string("up"), std::string("down") }) {
            const bool is_mtp = (layer == 40);
            std::vector<int> assign;
            if (is_mtp) assign.assign(E_NANO, mtp_ait2v_tier);
            else assign = plan.at({layer, role});

            const int64_t M = (role == "up") ? 4096 : 768;
            const int64_t K = (role == "up") ? 768  : 4096;
            const std::string tname = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight";
            const uint64_t base_off = t_meta.at(tname).offset;

            std::vector<std::vector<int>> bucket_es((size_t) n_tiers);
            for (int e = 0; e < E_NANO; ++e) {
                const int b = assign[(size_t) e];
                if (b < 0 || b >= n_tiers) {
                    fprintf(stderr, "ERROR: out-of-range tier %d for %s e=%d\n", b, tname.c_str(), e);
                    return 2;
                }
                bucket_es[(size_t) b].push_back(e);
            }

            bool any_todo = false;
            for (int b = 1; b < n_tiers; ++b) {
                if (bucket_es[(size_t) b].empty()) continue;
                char fn[128];
                std::snprintf(fn, sizeof(fn), "layer_%02d.%s.b%d.bin", layer, role.c_str(), b);
                fs::path dst = fs::path(out_dir) / fn;
                const size_t mb = mat_bytes_for_type(tier_profile.type_of(b), M, K);
                const size_t expect_sz = bucket_es[(size_t) b].size() * mb;
                if (!bucket_complete_on_disk(dst, expect_sz, allow_mixed_rev)) any_todo = true;
            }
            if (!any_todo) {
                printf("[SKIP] blk.%02d.%s already complete on disk\n", layer, role.c_str());
                fflush(stdout);
                continue;
            }

            // Load .ampcal group once per (layer, role) with strict K & n_experts validation.
            amp::AmpHessGroupData hg;
            bool have_hg = false;
            std::vector<double> mtp_proxy_diag;
            int mtp_proxy_layer = -1;
            bool use_mtp_proxy_diag = false;
            {
                const uint32_t gid = cal.find_group_for_tensor(tname);
                if (gid != UINT32_MAX && cal.load_hess_group(gid, hg, &err)) {
                    have_hg = true;
                } else if (is_mtp && have_mtp_cal) {
                    const uint32_t mgid = mtp_cal.find_group_for_tensor(tname);
                    if (mgid != UINT32_MAX && mtp_cal.load_hess_group(mgid, hg, &err)) have_hg = true;
                }
            }
            if (have_hg && (hg.K != K || hg.n_experts != E_NANO)) {
                fprintf(stderr, "ERROR: .ampcal group for %s has geometry mismatch (got K=%lld E=%lld, expected K=%lld E=%lld)\n",
                        tname.c_str(), (long long) hg.K, (long long) hg.n_experts, (long long) K, (long long) E_NANO);
                return 2;
            }
            if (is_mtp) {
                const bool have_proxy = build_proxy_diag_for_role(role, K, mtp_proxy_diag, mtp_proxy_layer);
                if (!have_hg) {
                    if (!have_proxy) {
                        fprintf(stderr, "ERROR: blk.40 (%s) has no Hessian in --cal/--mtp-cal and no trunk layer diagonal proxy was found\n",
                                tname.c_str());
                        return 2;
                    }
                    use_mtp_proxy_diag = true;
                    fprintf(stderr, "[nano_v3_b5_encode] WARNING: %s unobserved in calibration; using blk.%02d mean diagonal Hessian proxy (MTP diag-H)\n",
                            tname.c_str(), mtp_proxy_layer);
                }
            }

            // Load .ampyaqa v5 shared full-A row plan once per layer (for ffn_down_exps!) with strict dim checks.
            ai4_v3_row_hess_plan row_plan;
            bool have_row_plan = false;
            if (!is_mtp && role == "down" && use_twosided && have_yaqa) {
                if (yaqa.tensor_has_moe_shared_full_a(tname)) {
                    amp::AmpYaqaFactor yf;
                    std::vector<double> A_full;
                    if (yaqa.load_factor(tname, yf, &err)) {
                        if (yf.M != M || yf.E != E_NANO || (yf.K > 0 && yf.K != K)) {
                            fprintf(stderr, "ERROR: .ampyaqa factor for %s has geometry mismatch (got M=%lld K=%lld E=%lld, expected M=%lld K=%lld E=%lld)\n",
                                    tname.c_str(), (long long) yf.M, (long long) yf.K, (long long) yf.E,
                                    (long long) M, (long long) K, (long long) E_NANO);
                            return 2;
                        }
                        if (unpack_yaqa_shared_full_a(yf, M, A_full) && A_full.size() == (size_t) M * (size_t) M) {
                            have_row_plan = ai4_v3_build_row_hess_plan_fp64(A_full.data(), M, row_br, 0.05, row_plan);
                        }
                    }
                }
                if (!have_row_plan && !allow_yaqa_drop) {
                    fprintf(stderr, "ERROR: --yaqa was supplied but failed to build shared full-A row plan for %s (pass --allow-yaqa-drop to override)\n",
                            tname.c_str());
                    return 4;
                }
                if (!have_row_plan) {
                    fprintf(stderr, "[nano_v3_b5_encode] WARNING: --allow-yaqa-drop: encoding %s without YAQA U_O row plan\n", tname.c_str());
                }
            }

            // For aligned ffn_up_exps (K=768), build shared full-H col_plan once per bucket type (hoisted!)
            std::vector<double> H_shared_up;
            if (have_hg && role == "up" && hg.kind == amp::AMP_HESS_MOE_SHARED_PLUS_DIAG && !hg.shared_triu_f32.empty()) {
                if (!amp::AmpCalReader::unpack_triu_to_f64(hg.shared_triu_f32.data(), K, H_shared_up) ||
                    H_shared_up.size() != (size_t) K * (size_t) K) {
                    fprintf(stderr, "ERROR: failed unpacking shared full-H triangle for %s (K=%lld)\n", tname.c_str(), (long long) K);
                    return 4;
                }
            }

            auto t_lr0 = std::chrono::steady_clock::now();
            int64_t lr_cnt = 0;
            const int64_t row_mx_b = (K / 32) * 17;
            std::atomic<bool> warned_mtp_fb{ false };

            // Shared per-expert preparation logic used by BOTH 3-slot pipeline and legacy serial path.
            auto prepare_one_expert = [&](
                    int b,
                    ggml_type gtype,
                    const ai4_v3_hess_plan * shared_up_ptr,
                    const ai4_v3_hess_plan * mtp_proxy_ptr,
                    int e,
                    uint8_t * raw_mx_scratch,
                    NanoPreparedExpert & it,
                    std::string & perr) -> int {
                if (!model_reader.pread_exact(base_off + (uint64_t) e * MXFP4_MAT_BYTES, raw_mx_scratch, MXFP4_MAT_BYTES)) {
                    perr = "ERROR short read " + tname + " e=" + std::to_string(e);
                    return 3;
                }
                for (int64_t r = 0; r < M; ++r) {
                    mx->to_float(raw_mx_scratch + (size_t) r * row_mx_b, it.W_ptr + (size_t) r * K, K);
                }

                it.opts = ai4_v3_encode_opts{};
                it.opts.use_ldlq = true;
                it.opts.verify_cpu = false;
                it.opts.verify_all_slabs = false;
                it.opts.sink_cap = 0.0f;
                it.opts.sink_min_obs = 256;

                if (role == "up" && shared_up_ptr) {
                    it.shared_col_plan = shared_up_ptr;
                } else if (mtp_proxy_ptr) {
                    it.shared_col_plan = mtp_proxy_ptr;
                } else if (have_hg && (role == "down" || role == "up")) {
                    const uint64_t n_obs = (e < (int) hg.raw_expert_counts.size()) ? hg.raw_expert_counts[e] : 0u;
                    std::vector<double> h_diag;
                    if (amp::AmpCalReader::reconstruct_slice_diag(hg, e, h_diag) && (int64_t) h_diag.size() == K) {
                        const size_t n_dead = ai4_v3_build_dead_neuron_mask(
                            nullptr, 0, 0, h_diag.data(), K, (int64_t) n_obs, 256, it.dead_mask, 0.0);
                        const bool allow_sink = (n_dead > 0 && sink_cap > 0.0f && nano_format_supports_sink_safe(gtype));
                        if (n_dead > 0) {
                            it.opts.dead_col_mask = it.dead_mask.data();
                            it.opts.sink_cap = allow_sink ? sink_cap : 0.0f;
                            it.opts.sink_n_obs = (int64_t) n_obs;
                        } else {
                            it.dead_mask.clear();
                        }
                        if (ai4_v3_build_hess_plan_diag_fp64(h_diag.data(), K, 256, gtype, 0.05, nullptr, it.owned_col_plan,
                                                             n_dead > 0 ? it.dead_mask.data() : nullptr, n_dead > 0)) {
                            it.has_owned_col_plan = true;
                        }
                    }
                }
                if (!it.has_owned_col_plan && !it.shared_col_plan && is_mtp && (int64_t) mtp_proxy_diag.size() == K) {
                    if (ai4_v3_build_hess_plan_diag_fp64(mtp_proxy_diag.data(), K, 256, gtype, 0.05, nullptr, it.owned_col_plan)) {
                        it.has_owned_col_plan = true;
                        bool expected = false;
                        if (warned_mtp_fb.compare_exchange_strong(expected, true)) {
                            fprintf(stderr, "[nano_v3_b5_encode] WARNING: %s e=%d diag reconstruction failed; using blk.%02d mean diag-H proxy\n",
                                    tname.c_str(), e, mtp_proxy_layer);
                        }
                    }
                }
                if (!it.has_owned_col_plan && !it.shared_col_plan) {
                    perr = "ERROR: refusing to encode " + tname + " e=" + std::to_string(e) +
                           " tier=" + tier_profile.name_of(b) + " with NULL column Hessian plan";
                    return 4;
                }
                return 0;
            };

            if (use_pipe) {
                std::vector<std::shared_ptr<NanoBucketJob>> pending_jobs;
                for (int b = 1; b < n_tiers; ++b) {
                    const auto & es = bucket_es[(size_t) b];
                    if (es.empty()) continue;
                    char fn[128];
                    std::snprintf(fn, sizeof(fn), "layer_%02d.%s.b%d.bin", layer, role.c_str(), b);
                    fs::path dst = fs::path(out_dir) / fn;
                    const ggml_type gtype = tier_profile.type_of(b);
                    const size_t mb = mat_bytes_for_type(gtype, M, K);
                    const size_t expect_sz = es.size() * mb;
                    if (bucket_complete_on_disk(dst, expect_sz, allow_mixed_rev)) continue;

                    auto job = std::make_shared<NanoBucketJob>();
                    job->bucket_id = b;
                    job->fmt_name  = tier_profile.name_of(b);
                    job->gtype     = gtype;
                    job->M         = M;
                    job->K         = K;
                    job->mb        = mb;
                    job->role      = role;
                    job->tname     = tname;
                    job->dst_path  = dst;
                    job->es        = es;
                    job->row_plan  = (role == "down" && have_row_plan) ? &row_plan : nullptr;
                    job->slot_cap  = nano_slot_cap_for_bucket(gtype, M, job->row_plan != nullptr);

                    if (!H_shared_up.empty()) {
                        job->have_shared_up_plan = ai4_v3_build_hess_plan_fp64(
                                H_shared_up.data(), K, 256, gtype, 0.05, nullptr, job->shared_up_plan);
                        if (!job->have_shared_up_plan) {
                            fprintf(stderr, "ERROR: failed building shared full-H plan for %s tier=%s\n",
                                    tname.c_str(), tier_profile.name_of(b));
                            return 4;
                        }
                    }
                    if (use_mtp_proxy_diag && (int64_t) mtp_proxy_diag.size() == K) {
                        job->have_mtp_proxy_plan = ai4_v3_build_hess_plan_diag_fp64(
                                mtp_proxy_diag.data(), K, 256, gtype, 0.05, nullptr, job->mtp_proxy_plan);
                        if (!job->have_mtp_proxy_plan) {
                            fprintf(stderr, "ERROR: failed building MTP proxy diag-H plan for %s tier=%s\n",
                                    tname.c_str(), tier_profile.name_of(b));
                            return 4;
                        }
                    }

                    NanoBucketJob * job_raw = job.get();
                    job->prep_fn = [&, job_raw, gtype, b](size_t /*bidx*/, int e, NanoPreparedExpert & it, std::string & perr) -> int {
                        thread_local std::vector<uint8_t> raw_mx;
                        if (raw_mx.size() != MXFP4_MAT_BYTES) raw_mx.resize(MXFP4_MAT_BYTES);
                        return prepare_one_expert(
                                b, gtype,
                                job_raw->have_shared_up_plan ? &job_raw->shared_up_plan : nullptr,
                                job_raw->have_mtp_proxy_plan ? &job_raw->mtp_proxy_plan : nullptr,
                                e, raw_mx.data(), it, perr);
                    };
                    pending_jobs.push_back(std::move(job));
                }

                NanoPipeStats pstats{};
                std::string perr;
                const int prc = pipeline->run_buckets(pending_jobs, pstats, perr);
                if (prc != 0) {
                    fprintf(stderr, "%s\n", perr.c_str());
                    return prc;
                }
                lr_cnt = pstats.encoded;
                total_encoded += lr_cnt;
                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_lr0).count();
                double tot_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_global0).count();
                printf("[DONE] blk.%02d.%-4s: %3lld mats in %6.1f s (%5.1f ms/mat, yaqa_Uo=%d, pipe=3slot prep=%.2fs gpu=%.2fs val+wr=%.2fs batches=%lld retries=%lld, total=%lld mats in %.1f s)\n",
                       layer, role.c_str(), (long long) lr_cnt, dt, lr_cnt ? 1000.0 * dt / lr_cnt : 0.0,
                       have_row_plan ? 1 : 0, pstats.prep_ms / 1000.0, pstats.gpu_ms / 1000.0,
                       pstats.val_write_ms / 1000.0, (long long) pstats.n_batches, (long long) pstats.n_retries,
                       (long long) total_encoded, tot_dt);
                fflush(stdout);
                continue;
            }

            // Legacy serial fallback path (AMP_NANO_PIPE=0, AMP_ENC_BATCH=1, or LLAMA_DEFAULTS=legacy).
            for (int b = 1; b < n_tiers; ++b) {
                const auto & es = bucket_es[(size_t) b];
                if (es.empty()) continue;
                char fn[128];
                std::snprintf(fn, sizeof(fn), "layer_%02d.%s.b%d.bin", layer, role.c_str(), b);
                fs::path dst = fs::path(out_dir) / fn;
                const ggml_type gtype = tier_profile.type_of(b);
                const size_t mb = mat_bytes_for_type(gtype, M, K);
                const size_t expect_sz = es.size() * mb;
                if (bucket_complete_on_disk(dst, expect_sz, allow_mixed_rev)) continue;

                ai4_v3_hess_plan shared_up_plan;
                bool have_shared_up_plan = false;
                if (!H_shared_up.empty()) {
                    have_shared_up_plan = ai4_v3_build_hess_plan_fp64(H_shared_up.data(), K, 256, gtype, 0.05, nullptr, shared_up_plan);
                    if (!have_shared_up_plan) {
                        fprintf(stderr, "ERROR: failed building shared full-H plan for %s tier=%s\n",
                                tname.c_str(), tier_profile.name_of(b));
                        return 4;
                    }
                }
                ai4_v3_hess_plan mtp_proxy_plan;
                bool have_mtp_proxy_plan = false;
                if (use_mtp_proxy_diag && (int64_t) mtp_proxy_diag.size() == K) {
                    have_mtp_proxy_plan = ai4_v3_build_hess_plan_diag_fp64(mtp_proxy_diag.data(), K, 256, gtype, 0.05, nullptr, mtp_proxy_plan);
                    if (!have_mtp_proxy_plan) {
                        fprintf(stderr, "ERROR: failed building MTP proxy diag-H plan for %s tier=%s\n",
                                tname.c_str(), tier_profile.name_of(b));
                        return 4;
                    }
                }

                std::vector<uint8_t> out_buf(expect_sz);
                uint64_t sunk_cols = 0;
                for (size_t idx = 0; idx < es.size(); ++idx) {
                    const int e = es[idx];
                    NanoPreparedExpert it{};
                    it.bucket_idx = idx;
                    it.expert_id  = e;
                    it.W_ptr      = serial_W_f32.data();
                    it.dst_ptr    = out_buf.data() + idx * mb;
                    it.dst_nbytes = mb;
                    std::string perr;
                    const int prc = prepare_one_expert(
                            b, gtype,
                            have_shared_up_plan ? &shared_up_plan : nullptr,
                            have_mtp_proxy_plan ? &mtp_proxy_plan : nullptr,
                            e, serial_raw_mx.data(), it, perr);
                    if (prc != 0) {
                        fprintf(stderr, "%s\n", perr.c_str());
                        return prc;
                    }

                    AitvlBatchExpert ex{};
                    ex.W_host     = it.W_ptr;
                    ex.col_plan   = it.has_owned_col_plan ? &it.owned_col_plan : it.shared_col_plan;
                    ex.row_plan   = (role == "down" && have_row_plan) ? &row_plan : nullptr;
                    ex.opts       = it.opts;
                    ex.opts.dead_col_mask  = it.dead_mask.empty() ? nullptr : it.dead_mask.data();
                    ex.opts.sink_count_out = &sunk_cols;
                    ex.dst_host   = it.dst_ptr;
                    ex.dst_nbytes = mb;
                    const int rc = nano_default_encode_single(nullptr, gtype, M, K, ex);
                    if (rc != 0) {
                        fprintf(stderr, "ERROR encode %s e=%d tier=%s rc=%d\n", tname.c_str(), e, tier_profile.name_of(b), rc);
                        return 4;
                    }
                    if (!nano_validate_expert_data(gtype, it.dst_ptr, mb, K)) {
                        fprintf(stderr, "ERROR validate %s e=%d tier=%s\n", tname.c_str(), e, tier_profile.name_of(b));
                        return 5;
                    }
                    ++lr_cnt;
                    ++total_encoded;
                }

                if (!write_bucket_atomic_with_digest(dst, out_buf.data(), out_buf.size())) {
                    fprintf(stderr, "ERROR atomic write %s\n", dst.string().c_str()); return 6;
                }
            }

            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_lr0).count();
            double tot_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_global0).count();
            printf("[DONE] blk.%02d.%-4s: %3lld mats in %6.1f s (%5.1f ms/mat, yaqa_Uo=%d, pipe=serial, total=%lld mats in %.1f s)\n",
                   layer, role.c_str(), (long long) lr_cnt, dt, lr_cnt ? 1000.0 * dt / lr_cnt : 0.0,
                   have_row_plan ? 1 : 0, (long long) total_encoded, tot_dt);
            fflush(stdout);
        }
    }
#ifdef GGML_USE_CUDA
    if (!use_pipe) {
        aitvl_cuda_release_caches();
    }
#endif
    double tot_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_global0).count();
    printf("[ALL_DONE] encoded %lld matrices in %.1f s (%.3f GPU-h)\n", (long long) total_encoded, tot_dt, tot_dt / 3600.0);
    return 0;
}
#endif // NANO_V3_B5_NO_MAIN
