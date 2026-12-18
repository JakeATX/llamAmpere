#pragma once
// Encode provenance: which quality path produced an output GGUF, recorded in its own metadata so a draft file can never be
// mistaken for a ship file. All values are u32 except the quality string, so the header size is fixed once written and the
// polish result can be patched in place after the KL polish has run.
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace amp {

static constexpr const char * AMP_PROV_QUALITY  = "amp.encode.quality";           // string: fast | standard | ultra
static constexpr const char * AMP_PROV_YAQA     = "amp.encode.yaqa";              // u32: 1 = YAQA factors used
static constexpr const char * AMP_PROV_POLISH   = "amp.encode.polish";            // u32: AmpPolishState
static constexpr const char * AMP_PROV_DRAFT    = "amp.encode.draft";             // u32: 1 = --draft-encode
static constexpr const char * AMP_PROV_RELEASE  = "amp.encode.release_eligible";  // u32: 1 only when every stage ran and passed

enum AmpPolishState : uint32_t {
    AMP_POLISH_STATE_OFF      = 0, // not requested
    AMP_POLISH_STATE_PENDING  = 1, // requested, not finished (a file left in this state is incomplete)
    AMP_POLISH_STATE_APPLIED  = 2, // ran and the validation guard accepted it
    AMP_POLISH_STATE_FAILED   = 3, // error during polish
    AMP_POLISH_STATE_REVERTED = 4, // ran, validation guard rejected it (bytes unpolished)
};

struct AmpEncodeProvenance {
    std::string quality;
    bool        yaqa     = false;
    uint32_t    polish   = AMP_POLISH_STATE_OFF;
    bool        draft    = false;
};

inline bool amp_provenance_release_ok(const AmpEncodeProvenance & p, std::string * why = nullptr) {
    std::string w;
    if (p.draft)                          w += "draft-encode; ";
    if (p.quality != "standard" && p.quality != "ultra") w += "quality '" + p.quality + "' is not standard/ultra; ";
    if (!p.yaqa)                          w += "yaqa off; ";
    if (p.polish != AMP_POLISH_STATE_APPLIED) w += "polish state " + std::to_string(p.polish) + " (need 2 = applied); ";
    if (why) *why = w;
    return w.empty();
}

inline void amp_provenance_write(struct gguf_context * g, const AmpEncodeProvenance & p) {
    gguf_set_val_str(g, AMP_PROV_QUALITY, p.quality.c_str());
    gguf_set_val_u32(g, AMP_PROV_YAQA, p.yaqa ? 1u : 0u);
    gguf_set_val_u32(g, AMP_PROV_POLISH, p.polish);
    gguf_set_val_u32(g, AMP_PROV_DRAFT, p.draft ? 1u : 0u);
    gguf_set_val_u32(g, AMP_PROV_RELEASE, amp_provenance_release_ok(p) ? 1u : 0u);
}

// Overwrite one existing u32 KV value in place (same bytes, no resize). Finds "<u64 len><key><u32 type=4><u32 value>" in the
// first 'scan_bytes' of the file.
inline bool amp_patch_gguf_u32(const std::string & path, const char * key, uint32_t value, std::string * err = nullptr) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    if (!f) { if (err) *err = "cannot open " + path; return false; }
    const size_t scan = 8u * 1024u * 1024u;
    std::vector<char> buf(scan);
    f.read(buf.data(), (std::streamsize) scan);
    const size_t got = (size_t) f.gcount();
    f.clear();
    const size_t kl = std::strlen(key);
    std::string needle(8, '\0');
    const uint64_t kl64 = kl;
    std::memcpy(&needle[0], &kl64, 8);
    needle += key;
    const uint32_t ty = 4u; // GGUF_TYPE_UINT32
    needle.append(reinterpret_cast<const char *>(&ty), 4);
    for (size_t i = 0; i + needle.size() + 4 <= got; ++i) {
        if (std::memcmp(buf.data() + i, needle.data(), needle.size()) == 0) {
            f.seekp((std::streamoff) (i + needle.size()), std::ios::beg);
            f.write(reinterpret_cast<const char *>(&value), 4);
            f.flush();
            if (!f) { if (err) *err = "write failed"; return false; }
            return true;
        }
    }
    if (err) *err = std::string("provenance key not found in header: ") + key;
    return false;
}

inline bool amp_provenance_finalize(const std::string & path, const AmpEncodeProvenance & p, std::string * err = nullptr) {
    return amp_patch_gguf_u32(path, AMP_PROV_POLISH, p.polish, err) &&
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
    gguf_free(g);
    p.yaqa = y != 0; p.draft = d != 0;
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
// A file with no provenance keys (older encode) is left alone and stays non-release.
inline bool amp_provenance_update_polish(const std::string & path, uint32_t polish_state) {
    struct gguf_init_params gp = { true, nullptr };
    struct gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) return false;
    AmpEncodeProvenance p;
    const int64_t qid = gguf_find_key(g, AMP_PROV_QUALITY), yid = gguf_find_key(g, AMP_PROV_YAQA), did = gguf_find_key(g, AMP_PROV_DRAFT);
    const bool have = qid >= 0 && yid >= 0 && did >= 0 && gguf_find_key(g, AMP_PROV_POLISH) >= 0 && gguf_find_key(g, AMP_PROV_RELEASE) >= 0;
    if (have) {
        p.quality = gguf_get_val_str(g, qid);
        p.yaqa    = gguf_get_val_u32(g, yid) != 0;
        p.draft   = gguf_get_val_u32(g, did) != 0;
    }
    gguf_free(g);
    if (!have) return false;
    p.polish = polish_state;
    return amp_provenance_finalize(path, p);
}

} // namespace amp
