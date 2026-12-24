#pragma once
// Encode provenance: which quality path produced an output GGUF, recorded in its own metadata so a draft file can never be
// mistaken for a ship file. All values are u32 except the quality string, so the header size is fixed once written and the
// polish result can be patched in place after the KL polish has run.
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace amp {

static constexpr const char * AMP_PROV_QUALITY        = "amp.encode.quality";           // string: fast | standard | ultra
static constexpr const char * AMP_PROV_YAQA           = "amp.encode.yaqa";              // u32: 1 = YAQA factors used
static constexpr const char * AMP_PROV_POLISH         = "amp.encode.polish";            // u32: AmpPolishState
static constexpr const char * AMP_PROV_DRAFT          = "amp.encode.draft";             // u32: 1 = --draft-encode
static constexpr const char * AMP_PROV_RELEASE        = "amp.encode.release_eligible";  // u32: 1 only when every stage ran and passed
static constexpr const char * AMP_PROV_COMMIT         = "amp.encode.commit";            // string: encoder git commit
static constexpr const char * AMP_PROV_CAL_SHA        = "amp.encode.cal_sha256";        // string: .ampcal meta+TOC SHA-256
static constexpr const char * AMP_PROV_PLAN_SHA       = "amp.encode.plan_sha256";       // string: plan file SHA-256 (m5-plan or plan-file)
static constexpr const char * AMP_PROV_YAQA_SHA       = "amp.encode.yaqa_sha256";       // string: YAQA file SHA-256
static constexpr const char * AMP_PROV_POLISH_SHA     = "amp.encode.polish_sha256";     // string: polish file SHA-256
static constexpr const char * AMP_PROV_FALLBACK_COUNT = "amp.encode.fallback_count";    // u32: total non-fatal fallbacks recorded
static constexpr const char * AMP_PROV_DEGRADED_CAL   = "amp.encode.degraded_cal";      // u32: 1 = degraded calibration accepted via --allow-degraded-cal
static constexpr const char * AMP_PROV_UNVERIFIED     = "amp.encode.unverified";        // u32: 1 = verification disabled (--no-verify)
static constexpr const char * AMP_PROV_UNWEIGHTED     = "amp.encode.allow_unweighted";  // u32: 1 = --allow-unweighted permitted unweighted slices

struct AmpFallbackCounter {
    uint32_t yaqa_row_plan_drops    = 0;
    uint32_t missing_hess_unwt      = 0;
    uint32_t shard_save_failures    = 0;
    uint32_t damp_escalations       = 0;
    uint32_t other_fallbacks        = 0;

    uint32_t total() const {
        return yaqa_row_plan_drops + missing_hess_unwt + shard_save_failures + damp_escalations + other_fallbacks;
    }
    // Deterministic fallback count persisted in GGUF metadata: excludes session-dependent counts
    // (fresh-only missing_hess_unwt, disk shard-save failures, adaptive damping rungs) so fresh vs
    // resumed / --shard-worker outputs remain byte-identical. Use allow_unweighted / AMP_PROV_UNWEIGHTED
    // for deterministic release-eligibility blocking.
    uint32_t provenance_total() const {
        return yaqa_row_plan_drops + other_fallbacks;
    }
    void print_summary(const char * tag) const {
        printf("[%s] fallback summary: total=%u (yaqa_a_drops=%u, unweighted=%u, shard_save_fail=%u, damp_escalations=%u, other=%u)\n",
               tag, total(), yaqa_row_plan_drops, missing_hess_unwt, shard_save_failures, damp_escalations, other_fallbacks);
    }
};

enum AmpPolishState : uint32_t {
    AMP_POLISH_STATE_OFF      = 0, // not requested
    AMP_POLISH_STATE_PENDING  = 1, // requested, not finished (a file left in this state is incomplete)
    AMP_POLISH_STATE_APPLIED  = 2, // ran and the validation guard accepted it
    AMP_POLISH_STATE_FAILED   = 3, // error during polish
    AMP_POLISH_STATE_REVERTED = 4, // ran, validation guard rejected it (bytes unpolished)
};

struct AmpEncodeProvenance {
    std::string quality;
    bool        yaqa           = false;
    uint32_t    polish         = AMP_POLISH_STATE_OFF;
    bool        draft          = false;
    std::string commit;
    std::string cal_sha256;
    std::string plan_sha256;
    std::string yaqa_sha256;
    std::string polish_sha256;
    uint32_t    fallback_count   = 0;
    bool        degraded_cal     = false;
    bool        unverified       = false;
    bool        allow_unweighted = false;
};

inline bool amp_provenance_release_ok(const AmpEncodeProvenance & p, std::string * why = nullptr) {
    std::string w;
    if (p.draft)                          w += "draft-encode; ";
    if (p.quality != "standard" && p.quality != "ultra") w += "quality '" + p.quality + "' is not standard/ultra; ";
    if (!p.yaqa)                          w += "yaqa off; ";
    if (p.polish != AMP_POLISH_STATE_APPLIED) w += "polish state " + std::to_string(p.polish) + " (need 2 = applied); ";
    if (p.fallback_count > 0u)            w += "fallbacks recorded (" + std::to_string(p.fallback_count) + "); ";
    if (p.degraded_cal)                   w += "degraded calibration accepted; ";
    if (p.unverified)                     w += "verification skipped (--no-verify); ";
    if (p.allow_unweighted)               w += "unweighted slices allowed (--allow-unweighted); ";
    if (why) *why = w;
    return w.empty();
}

inline void amp_provenance_write(struct gguf_context * g, const AmpEncodeProvenance & p) {
    gguf_set_val_str(g, AMP_PROV_QUALITY, p.quality.c_str());
    gguf_set_val_u32(g, AMP_PROV_YAQA, p.yaqa ? 1u : 0u);
    gguf_set_val_u32(g, AMP_PROV_POLISH, p.polish);
    gguf_set_val_u32(g, AMP_PROV_DRAFT, p.draft ? 1u : 0u);
    gguf_set_val_u32(g, AMP_PROV_RELEASE, amp_provenance_release_ok(p) ? 1u : 0u);
    if (!p.commit.empty())        gguf_set_val_str(g, AMP_PROV_COMMIT, p.commit.c_str());
    if (!p.cal_sha256.empty())    gguf_set_val_str(g, AMP_PROV_CAL_SHA, p.cal_sha256.c_str());
    if (!p.plan_sha256.empty())   gguf_set_val_str(g, AMP_PROV_PLAN_SHA, p.plan_sha256.c_str());
    if (!p.yaqa_sha256.empty())   gguf_set_val_str(g, AMP_PROV_YAQA_SHA, p.yaqa_sha256.c_str());
    if (!p.polish_sha256.empty()) gguf_set_val_str(g, AMP_PROV_POLISH_SHA, p.polish_sha256.c_str());
    gguf_set_val_u32(g, AMP_PROV_FALLBACK_COUNT, p.fallback_count);
    gguf_set_val_u32(g, AMP_PROV_DEGRADED_CAL, p.degraded_cal ? 1u : 0u);
    gguf_set_val_u32(g, AMP_PROV_UNVERIFIED, p.unverified ? 1u : 0u);
    gguf_set_val_u32(g, AMP_PROV_UNWEIGHTED, p.allow_unweighted ? 1u : 0u);
}

// Walk the GGUF KV table (no size limit, no byte search) and return the file offset of the u32 value of 'key'.
// Returns 1 found, 0 key absent, -1 malformed / wrong type / io error.
inline int amp_gguf_find_u32_offset(std::ifstream & f, const char * key, uint64_t & off_out) {
    auto rd = [&](void * p, size_t n) { f.read(reinterpret_cast<char *>(p), (std::streamsize) n); return (size_t) f.gcount() == n; };
    char magic[4]; uint32_t ver = 0; uint64_t n_tensors = 0, n_kv = 0;
    f.seekg(0, std::ios::beg);
    if (!rd(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 || !rd(&ver, 4) || ver < 2 || !rd(&n_tensors, 8) || !rd(&n_kv, 8)) return -1;
    auto scalar_size = [](uint32_t t) -> int {
        switch (t) { case 0: case 1: case 7: return 1; case 2: case 3: return 2; case 4: case 5: case 6: return 4; case 10: case 11: case 12: return 8; default: return 0; }
    };
    auto skip_str = [&]() { uint64_t n = 0; if (!rd(&n, 8) || n > (1ull << 40)) return false; f.seekg((std::streamoff) n, std::ios::cur); return (bool) f; };
    const std::string want(key);
    for (uint64_t i = 0; i < n_kv; ++i) {
        uint64_t kl = 0;
        if (!rd(&kl, 8) || kl > 65536) return -1;
        std::string k(kl, '\0');
        if (kl && !rd(&k[0], kl)) return -1;
        uint32_t t = 0;
        if (!rd(&t, 4)) return -1;
        if (k == want) {
            if (t != 4u) return -1;
            off_out = (uint64_t) f.tellg();
            return 1;
        }
        if (t == 8u) { if (!skip_str()) return -1; }
        else if (t == 9u) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!rd(&et, 4) || !rd(&cnt, 8)) return -1;
            if (et == 8u) { for (uint64_t c = 0; c < cnt; ++c) if (!skip_str()) return -1; }
            else { const int sz = scalar_size(et); if (sz == 0 || et == 9u) return -1; f.seekg((std::streamoff) ((uint64_t) sz * cnt), std::ios::cur); if (!f) return -1; }
        } else {
            const int sz = scalar_size(t);
            if (sz == 0) return -1;
            f.seekg(sz, std::ios::cur);
            if (!f) return -1;
        }
    }
    return 0;
}

// Overwrite one existing u32 KV value in place (same bytes, no resize), located by walking the KV table.
inline bool amp_patch_gguf_u32(const std::string & path, const char * key, uint32_t value, std::string * err = nullptr) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    if (!f) { if (err) *err = "cannot open " + path; return false; }
    std::ifstream rf(path, std::ios::binary);
    uint64_t off = 0;
    const int r = amp_gguf_find_u32_offset(rf, key, off);
    if (r != 1) { if (err) *err = std::string(r == 0 ? "provenance key not found in header: " : "malformed GGUF or non-u32 provenance key: ") + key; return false; }
    f.seekp((std::streamoff) off, std::ios::beg);
    f.write(reinterpret_cast<const char *>(&value), 4);
    f.flush();
    if (!f) { if (err) *err = "write failed"; return false; }
    return true;
}

inline bool amp_patch_gguf_u32_if_present(const std::string & path, const char * key, uint32_t value, std::string * err = nullptr) {
    std::ifstream rf(path, std::ios::binary);
    uint64_t off = 0;
    const int r = amp_gguf_find_u32_offset(rf, key, off);
    if (r == 0) return true;
    if (r < 0) { if (err) *err = std::string("malformed GGUF or non-u32 provenance key: ") + key; return false; }
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    if (!f) { if (err) *err = "cannot open " + path; return false; }
    f.seekp((std::streamoff) off, std::ios::beg);
    f.write(reinterpret_cast<const char *>(&value), 4);
    f.flush();
    if (!f) { if (err) *err = "write failed"; return false; }
    return true;
}

inline bool amp_provenance_finalize(const std::string & path, const AmpEncodeProvenance & p, std::string * err = nullptr) {
    return amp_patch_gguf_u32(path, AMP_PROV_YAQA, p.yaqa ? 1u : 0u, err) &&
           amp_patch_gguf_u32(path, AMP_PROV_POLISH, p.polish, err) &&
           amp_patch_gguf_u32_if_present(path, AMP_PROV_FALLBACK_COUNT, p.fallback_count, err) &&
           amp_patch_gguf_u32_if_present(path, AMP_PROV_DEGRADED_CAL, p.degraded_cal ? 1u : 0u, err) &&
           amp_patch_gguf_u32_if_present(path, AMP_PROV_UNVERIFIED, p.unverified ? 1u : 0u, err) &&
           amp_patch_gguf_u32_if_present(path, AMP_PROV_UNWEIGHTED, p.allow_unweighted ? 1u : 0u, err) &&
           amp_patch_gguf_u32(path, AMP_PROV_RELEASE, amp_provenance_release_ok(p) ? 1u : 0u, err);
}

// Release check for a finished GGUF: every provenance key present and every stage on and passed.
inline bool amp_check_release_file(const std::string & path, std::string * why) {
    struct gguf_init_params gp = { true, nullptr };
    struct gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) { if (why) *why = "cannot open GGUF"; return false; }
    AmpEncodeProvenance p;
    bool ok = true;
    std::string w;
    {   // the file must really contain its tensor data: the no_alloc reader does not check the payload against the file length
        std::error_code fec;
        const uint64_t fsz = (uint64_t) std::filesystem::file_size(path, fec);
        const int64_t nt = gguf_get_n_tensors(g);
        uint64_t end = (uint64_t) gguf_get_data_offset(g);
        for (int64_t i = 0; i < nt; ++i) end = std::max<uint64_t>(end, (uint64_t) gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i) + gguf_get_tensor_size(g, i));
        if (fec || nt <= 0 || fsz < end) { w += "truncated or empty model (no tensor data); "; ok = false; }
    }
    auto u32 = [&](const char * k, uint32_t & out) {
        const int64_t id = gguf_find_key(g, k);
        if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_UINT32) { w += std::string("missing ") + k + "; "; ok = false; return; }
        out = gguf_get_val_u32(g, id);
    };
    uint32_t y = 0, d = 0, rel = 0;
    const int64_t qid = gguf_find_key(g, AMP_PROV_QUALITY);
    if (qid < 0 || gguf_get_kv_type(g, qid) != GGUF_TYPE_STRING) { w += "missing amp.encode.quality; "; ok = false; }
    else p.quality = gguf_get_val_str(g, qid);
    u32(AMP_PROV_YAQA, y); u32(AMP_PROV_POLISH, p.polish); u32(AMP_PROV_DRAFT, d); u32(AMP_PROV_RELEASE, rel);
    uint32_t deg = 0, unv = 0, unw = 0;
    {
        const int64_t fbid = gguf_find_key(g, AMP_PROV_FALLBACK_COUNT);
        if (fbid >= 0 && gguf_get_kv_type(g, fbid) == GGUF_TYPE_UINT32) {
            p.fallback_count = gguf_get_val_u32(g, fbid);
        }
        const int64_t dcid = gguf_find_key(g, AMP_PROV_DEGRADED_CAL);
        if (dcid >= 0) {
            if (gguf_get_kv_type(g, dcid) != GGUF_TYPE_UINT32) { w += std::string("bad type ") + AMP_PROV_DEGRADED_CAL + "; "; ok = false; }
            else deg = gguf_get_val_u32(g, dcid);
        }
        const int64_t uvid = gguf_find_key(g, AMP_PROV_UNVERIFIED);
        if (uvid >= 0) {
            if (gguf_get_kv_type(g, uvid) != GGUF_TYPE_UINT32) { w += std::string("bad type ") + AMP_PROV_UNVERIFIED + "; "; ok = false; }
            else unv = gguf_get_val_u32(g, uvid);
        }
        const int64_t uwid = gguf_find_key(g, AMP_PROV_UNWEIGHTED);
        if (uwid >= 0) {
            if (gguf_get_kv_type(g, uwid) != GGUF_TYPE_UINT32) { w += std::string("bad type ") + AMP_PROV_UNWEIGHTED + "; "; ok = false; }
            else unw = gguf_get_val_u32(g, uwid);
        }
    }
    gguf_free(g);
    if (ok && (y > 1u || d > 1u || rel > 1u || deg > 1u || unv > 1u || unw > 1u || p.polish > AMP_POLISH_STATE_REVERTED)) { w += "non-canonical flag value; "; ok = false; }
    p.yaqa = y == 1u; p.draft = d == 1u; p.degraded_cal = deg == 1u; p.unverified = unv == 1u; p.allow_unweighted = unw == 1u;
    if (ok) {
        std::string w2;
        ok = amp_provenance_release_ok(p, &w2);
        w += w2;
        if (ok && rel != 1u) { w += "release_eligible flag is not 1; "; ok = false; }
    }
    if (why) *why = w;
    return ok;
}

// --polish-only on an existing file: record the new polish state and recompute eligibility from the file's other keys.
// Returns 1 updated, 0 no provenance keys at all (older encode: stays non-release), -1 provenance present but malformed or the
// update failed (caller must not publish).
inline int amp_provenance_update_polish(const std::string & path, uint32_t polish_state, bool requested_draft = false, bool requested_unverified = false) {
    struct gguf_init_params gp = { true, nullptr };
    struct gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) return -1;
    const char * keys[] = { AMP_PROV_QUALITY, AMP_PROV_YAQA, AMP_PROV_POLISH, AMP_PROV_DRAFT, AMP_PROV_RELEASE };
    int n_have = 0;
    for (const char * k : keys) if (gguf_find_key(g, k) >= 0) ++n_have;
    if (n_have == 0) { gguf_free(g); return 0; }
    AmpEncodeProvenance p;
    bool ok = n_have == 5;
    if (ok) {
        const int64_t qid = gguf_find_key(g, AMP_PROV_QUALITY), yid = gguf_find_key(g, AMP_PROV_YAQA), did = gguf_find_key(g, AMP_PROV_DRAFT);
        ok = gguf_get_kv_type(g, qid) == GGUF_TYPE_STRING && gguf_get_kv_type(g, yid) == GGUF_TYPE_UINT32 && gguf_get_kv_type(g, did) == GGUF_TYPE_UINT32 &&
             gguf_get_kv_type(g, gguf_find_key(g, AMP_PROV_POLISH)) == GGUF_TYPE_UINT32 && gguf_get_kv_type(g, gguf_find_key(g, AMP_PROV_RELEASE)) == GGUF_TYPE_UINT32;
        if (ok) {
            p.quality = gguf_get_val_str(g, qid);
            const uint32_t y = gguf_get_val_u32(g, yid), d = gguf_get_val_u32(g, did);
            ok = y <= 1u && d <= 1u;
            p.yaqa = y == 1u; p.draft = d == 1u;
            const int64_t fbid = gguf_find_key(g, AMP_PROV_FALLBACK_COUNT);
            if (fbid >= 0 && gguf_get_kv_type(g, fbid) == GGUF_TYPE_UINT32) {
                p.fallback_count = gguf_get_val_u32(g, fbid);
            }
            const int64_t dcid = gguf_find_key(g, AMP_PROV_DEGRADED_CAL);
            if (dcid >= 0) {
                ok = ok && gguf_get_kv_type(g, dcid) == GGUF_TYPE_UINT32;
                if (ok) { const uint32_t v = gguf_get_val_u32(g, dcid); ok = v <= 1u; p.degraded_cal = v == 1u; }
            }
            const int64_t uvid = gguf_find_key(g, AMP_PROV_UNVERIFIED);
            const bool have_unv_key = (uvid >= 0);
            if (have_unv_key) {
                ok = ok && gguf_get_kv_type(g, uvid) == GGUF_TYPE_UINT32;
                if (ok) { const uint32_t v = gguf_get_val_u32(g, uvid); ok = v <= 1u; p.unverified = v == 1u; }
            }
            if (ok && requested_unverified && !have_unv_key) {
                // Legacy GGUF lacks amp.encode.unverified: durably mark draft=1 so a later verified polish cannot re-enable release eligibility.
                p.draft = true;
            }
            const int64_t uwid = gguf_find_key(g, AMP_PROV_UNWEIGHTED);
            if (uwid >= 0) {
                ok = ok && gguf_get_kv_type(g, uwid) == GGUF_TYPE_UINT32;
                if (ok) { const uint32_t v = gguf_get_val_u32(g, uwid); ok = v <= 1u; p.allow_unweighted = v == 1u; }
            }
        }
    }
    gguf_free(g);
    if (!ok) return -1;
    p.polish = polish_state;
    p.draft  = p.draft || requested_draft; // an explicit --draft-encode can never produce a release-eligible file
    p.unverified = p.unverified || requested_unverified;
    if (p.draft && !amp_patch_gguf_u32(path, AMP_PROV_DRAFT, 1u)) return -1;
    return amp_provenance_finalize(path, p) ? 1 : -1;
}

} // namespace amp
