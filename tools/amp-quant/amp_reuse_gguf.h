#pragma once
// Cross-build tensor reuse & zero-GPU splicing from one or more donor GGUFs (--reuse-gguf, repeatable).
// Fail-closed safety rules:
//   - Refuse any donor whose provenance indicates it is already KL-polished
//     (amp.encode.polish == AMP_POLISH_STATE_APPLIED) unless --allow-reuse-polished is passed.
//   - Refuse donor with malformed amp.encode.polish KV type or truncated tensor payload.
//   - Refuse (fail-closed) when a tensor exists in any donor with the same name but different shape.
//   - Priority order: the first donor supplying a matching name, shape (ne), and target ggml_type wins.
//   - Skip (encode fresh) when a tensor exists with same name & shape but different type in all donors
//     (unless --splice-only is set, which fails closed with a complete list of missing tensors).

#include "amp_encode_provenance.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace amp {

enum AmpReuseLookupResult {
    AMP_REUSE_NOT_FOUND      = 0,
    AMP_REUSE_MATCH          = 1,
    AMP_REUSE_TYPE_MISMATCH  = 2,
    AMP_REUSE_SHAPE_MISMATCH = 3,
};

struct AmpDonorTensor {
    std::string name;
    ggml_type   type     = GGML_TYPE_F32;
    int32_t     n_dims   = 0;
    int64_t     ne[4]    = { 1, 1, 1, 1 };
    uint64_t    nbytes   = 0;
    uint64_t    file_off = 0;
};

class AmpReuseGgufReader {
public:
    bool open(const std::string & path,
              bool allow_reuse_polished,
              std::string * err_out = nullptr,
              const std::string & expected_model_sha_hex = "",
              bool allow_unverified_donor = false,
              const std::string & expected_cal_sha_hex = "",
              const std::string & expected_fold_sha_hex = "") {
        close();
        auto fail = [&](const std::string & msg) {
            if (err_out) *err_out = msg;
            close();
            return false;
        };

#ifdef _WIN32
        // Review-D N3: gguf_init_from_file / std::ifstream use narrow ANSI paths on Windows; fail closed on non-ASCII.
        for (unsigned char ch : path) {
            if (ch >= 0x80u) {
                return fail("--reuse-gguf: non-ANSI donor path is not supported on Windows: '" + path + "'");
            }
        }
#endif

        std::error_code ec;
        const uint64_t fsz = (uint64_t) std::filesystem::file_size(path, ec);
        if (ec || fsz == 0) {
            return fail("--reuse-gguf: cannot stat donor GGUF '" + path + "'");
        }

        struct ggml_context * ggml_ctx = nullptr;
        struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&ggml_ctx };
        struct gguf_context * gf = gguf_init_from_file(path.c_str(), gp);
        if (!gf || !ggml_ctx) {
            if (gf) gguf_free(gf);
            if (ggml_ctx) ggml_free(ggml_ctx);
            return fail("--reuse-gguf: failed to parse donor GGUF '" + path + "'");
        }

        // Fail-closed provenance check: refuse already KL-polished donors unless explicitly waived.
        const int64_t pid = gguf_find_key(gf, AMP_PROV_POLISH);
        if (pid >= 0) {
            if (gguf_get_kv_type(gf, pid) != GGUF_TYPE_UINT32) {
                gguf_free(gf);
                ggml_free(ggml_ctx);
                return fail("--reuse-gguf: donor GGUF '" + path + "' has non-u32 " + AMP_PROV_POLISH + " metadata");
            }
            const uint32_t pstate = gguf_get_val_u32(gf, pid);
            if (pstate == AMP_POLISH_STATE_APPLIED) {
                if (!allow_reuse_polished) {
                    gguf_free(gf);
                    ggml_free(ggml_ctx);
                    return fail("--reuse-gguf: refusing donor GGUF '" + path +
                                "' because it is already KL-polished (amp.encode.polish=2). "
                                "Pass --allow-reuse-polished to override (NOT recommended for fresh polish runs).");
                }
                donor_is_polished_ = true;
                fprintf(stderr,
                        "[llama-amp-quantize] WARNING: --allow-reuse-polished enabled; reusing raw tensors "
                        "from already KL-polished donor '%s' (amp.encode.polish=2)!\n",
                        path.c_str());
            }
        }

        // Review-D B2/B3/B4 + R2 P0-1/P1-1/P1-2: Strict provenance check (type errors fail closed).
        auto read_u32_checked = [&](const char * key, bool & present, uint32_t & out_val) -> bool {
            present = false;
            out_val = 0;
            const int64_t kid = gguf_find_key(gf, key);
            if (kid < 0) return true;
            if (gguf_get_kv_type(gf, kid) != GGUF_TYPE_UINT32) {
                return fail("--reuse-gguf: donor GGUF '" + path + "' has non-u32 metadata key '" + key + "'");
            }
            present = true;
            out_val = gguf_get_val_u32(gf, kid);
            return true;
        };
        auto read_str_checked = [&](const char * key, bool & present, std::string & out_val) -> bool {
            present = false;
            out_val.clear();
            const int64_t kid = gguf_find_key(gf, key);
            if (kid < 0) return true;
            if (gguf_get_kv_type(gf, kid) != GGUF_TYPE_STRING) {
                return fail("--reuse-gguf: donor GGUF '" + path + "' has non-string metadata key '" + key + "'");
            }
            present = true;
            out_val = gguf_get_val_str(gf, kid);
            return true;
        };
        auto close_fail = [&](const std::string & msg) {
            gguf_free(gf);
            ggml_free(ggml_ctx);
            return fail(msg);
        };
        bool present = false;
        uint32_t uval = 0;
        has_provenance_ = (gguf_find_key(gf, AMP_PROV_QUALITY) >= 0) &&
                          (gguf_find_key(gf, AMP_PROV_DRAFT) >= 0);
        if (!has_provenance_ && !allow_unverified_donor) {
            return close_fail("--reuse-gguf: refusing donor GGUF '" + path +
                              "' because it lacks amp.encode.* provenance metadata. "
                              "Pass --allow-unverified-donor to override (marks output non-release).");
        }
        if (!read_u32_checked(AMP_PROV_DRAFT, present, uval)) { gguf_free(gf); ggml_free(ggml_ctx); return false; }
        if (present && uval != 0u) donor_is_draft_ = true;
        if (!read_u32_checked(AMP_PROV_DEGRADED_CAL, present, uval)) { gguf_free(gf); ggml_free(ggml_ctx); return false; }
        if (present && uval != 0u) donor_degraded_cal_ = true;
        if (!read_u32_checked(AMP_PROV_UNWEIGHTED, present, uval)) { gguf_free(gf); ggml_free(ggml_ctx); return false; }
        if (present && uval != 0u) donor_allow_unweighted_ = true;
        if (!read_u32_checked(AMP_PROV_UNVERIFIED, present, uval)) { gguf_free(gf); ggml_free(ggml_ctx); return false; }
        if (present && uval != 0u) donor_unverified_ = true;
        if (!read_u32_checked(AMP_PROV_YAQA, present, uval)) { gguf_free(gf); ggml_free(ggml_ctx); return false; }
        if (present && uval == 0u) donor_yaqa_off_ = true;
        if (!read_u32_checked(AMP_PROV_FALLBACK_COUNT, present, uval)) { gguf_free(gf); ggml_free(ggml_ctx); return false; }
        if (present) donor_fallback_count_ = uval;
        if (!read_str_checked("amp.encode.aitvl_v2_search", present, donor_v2_search_)) { gguf_free(gf); ggml_free(ggml_ctx); return false; }
        if (!read_str_checked("amp.encode.source_model_sha256", present, source_model_sha256_)) { gguf_free(gf); ggml_free(ggml_ctx); return false; }
        if (!read_str_checked(AMP_PROV_CAL_SHA, present, donor_cal_sha256_)) { gguf_free(gf); ggml_free(ggml_ctx); return false; }
        if (!read_str_checked("amp.encode.fold_sha256", present, donor_fold_sha256_)) { gguf_free(gf); ggml_free(ggml_ctx); return false; }

        if (!expected_model_sha_hex.empty()) {
            if (source_model_sha256_.empty()) {
                if (!allow_unverified_donor) {
                    return close_fail("--reuse-gguf: refusing donor GGUF '" + path +
                                      "' because it lacks amp.encode.source_model_sha256 (cannot verify it matches -m). "
                                      "Pass --allow-unverified-donor to override (marks output non-release).");
                }
                donor_source_unverified_ = true;
            } else if (source_model_sha256_ != expected_model_sha_hex) {
                return close_fail("--reuse-gguf: source model fingerprint mismatch on donor GGUF '" + path +
                                  "' (donor=" + source_model_sha256_.substr(0, 16) +
                                  "..., target=" + expected_model_sha_hex.substr(0, 16) + "...)");
            }
        }
        // R2 P0-1 (B2 bidirectional): refuse BOTH folded-donor-under-no-fold AND unfolded-donor-under-fold.
        if (!expected_fold_sha_hex.empty()) {
            if (donor_fold_sha256_.empty()) {
                if (!allow_unverified_donor) {
                    return close_fail("--reuse-gguf: refusing donor GGUF '" + path +
                                      "' because it lacks amp.encode.fold_sha256 (cannot verify fold parity; re-encode donor and target cleanly). "
                                      "Pass --allow-unverified-donor to override (marks output non-release).");
                }
                donor_source_unverified_ = true;
            } else if (donor_fold_sha256_ != expected_fold_sha_hex) {
                return close_fail("--reuse-gguf: fold hash mismatch on donor GGUF '" + path +
                                  "' (donor=" + donor_fold_sha256_.substr(0, 16) +
                                  ", target=" + expected_fold_sha_hex.substr(0, 16) +
                                  "; folded and unfolded weights cannot be mixed)");
            }
        }
        // R2 P1-2 (B3 calibration): refuse donor calibrated under a different .ampcal.
        if (!expected_cal_sha_hex.empty()) {
            if (donor_cal_sha256_.empty()) {
                if (!allow_unverified_donor) {
                    return close_fail("--reuse-gguf: refusing donor GGUF '" + path +
                                      "' because it lacks amp.encode.cal_sha256 (cannot verify calibration parity). "
                                      "Pass --allow-unverified-donor to override (marks output non-release).");
                }
                donor_source_unverified_ = true;
            } else if (donor_cal_sha256_ != expected_cal_sha_hex) {
                if (!allow_unverified_donor) {
                    return close_fail("--reuse-gguf: calibration mismatch on donor GGUF '" + path +
                                      "' (donor=" + donor_cal_sha256_.substr(0, 16) +
                                      "..., target=" + expected_cal_sha_hex.substr(0, 16) +
                                      "...). Pass --allow-unverified-donor to override (marks output non-release).");
                }
                donor_source_unverified_ = true;
            }
        }
        if (!has_provenance_) {
            donor_source_unverified_ = true;
        }

        const uint64_t data_off = (uint64_t) gguf_get_data_offset(gf);
        const int64_t n_tensors = gguf_get_n_tensors(gf);
        for (int64_t i = 0; i < n_tensors; ++i) {
            const char * tname = gguf_get_tensor_name(gf, i);
            if (!tname) {
                gguf_free(gf);
                ggml_free(ggml_ctx);
                return fail("--reuse-gguf: donor GGUF '" + path + "' has null tensor name");
            }
            const ggml_tensor * t = ggml_get_tensor(ggml_ctx, tname);
            if (!t) {
                gguf_free(gf);
                ggml_free(ggml_ctx);
                return fail("--reuse-gguf: missing ggml tensor meta for '" + std::string(tname) + "'");
            }
            const uint64_t rel_off = (uint64_t) gguf_get_tensor_offset(gf, i);
            const uint64_t nbytes  = (uint64_t) ggml_nbytes(t);
            if (data_off > fsz || rel_off > fsz - data_off || nbytes > fsz - (data_off + rel_off)) {
                gguf_free(gf);
                ggml_free(ggml_ctx);
                return fail("--reuse-gguf: donor GGUF '" + path + "' tensor '" + std::string(tname) +
                            "' extends past EOF (truncated donor)");
            }
            AmpDonorTensor dt;
            dt.name     = tname;
            dt.type     = t->type;
            dt.n_dims   = ggml_n_dims(t);
            for (int d = 0; d < 4; ++d) dt.ne[d] = t->ne[d];
            dt.nbytes   = nbytes;
            dt.file_off = data_off + rel_off;
            tensors_[dt.name] = std::move(dt);
        }

        gguf_free(gf);
        ggml_free(ggml_ctx);

        path_ = path;
        file_.open(path, std::ios::binary);
        if (!file_.is_open()) {
            return fail("--reuse-gguf: failed opening donor GGUF '" + path + "' for binary read");
        }
        open_ = true;
        return true;
    }

    void close() {
        if (file_.is_open()) file_.close();
        tensors_.clear();
        path_.clear();
        open_ = false;
        donor_is_polished_ = false;
        has_provenance_ = false;
        donor_is_draft_ = false;
        donor_degraded_cal_ = false;
        donor_allow_unweighted_ = false;
        donor_unverified_ = false;
        donor_yaqa_off_ = false;
        donor_source_unverified_ = false;
        donor_fallback_count_ = 0;
        donor_v2_search_.clear();
        source_model_sha256_.clear();
        donor_cal_sha256_.clear();
        donor_fold_sha256_.clear();
    }

    bool is_open() const { return open_; }
    bool donor_is_polished() const { return donor_is_polished_; }
    bool has_provenance() const { return has_provenance_; }
    bool donor_is_draft() const { return donor_is_draft_; }
    bool donor_degraded_cal() const { return donor_degraded_cal_; }
    bool donor_allow_unweighted() const { return donor_allow_unweighted_; }
    bool donor_unverified() const { return donor_unverified_; }
    bool donor_yaqa_off() const { return donor_yaqa_off_; }
    bool donor_source_unverified() const { return donor_source_unverified_; }
    uint32_t donor_fallback_count() const { return donor_fallback_count_; }
    const std::string & donor_v2_search() const { return donor_v2_search_; }
    const std::string & source_model_sha256() const { return source_model_sha256_; }
    const std::string & donor_cal_sha256() const { return donor_cal_sha256_; }
    const std::string & donor_fold_sha256() const { return donor_fold_sha256_; }
    const std::string & path() const { return path_; }
    size_t n_tensors() const { return tensors_.size(); }

    AmpReuseLookupResult lookup_and_check(
            const std::string & name,
            const int64_t expected_ne[4],
            int32_t expected_n_dims,
            ggml_type target_type,
            const AmpDonorTensor ** out_tensor = nullptr,
            std::string * err_out = nullptr) const {
        if (out_tensor) *out_tensor = nullptr;
        if (!open_) return AMP_REUSE_NOT_FOUND;
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) return AMP_REUSE_NOT_FOUND;

        const AmpDonorTensor & dt = it->second;
        bool shape_ok = (dt.n_dims == expected_n_dims);
        for (int d = 0; d < 4; ++d) {
            if (dt.ne[d] != expected_ne[d]) shape_ok = false;
        }
        if (!shape_ok) {
            if (err_out) {
                char buf[512];
                std::snprintf(buf, sizeof(buf),
                              "--reuse-gguf: shape mismatch on tensor '%s' in donor '%s' (donor=[%lld,%lld,%lld,%lld] nd=%d, "
                              "target=[%lld,%lld,%lld,%lld] nd=%d)",
                              name.c_str(), path_.c_str(),
                              (long long) dt.ne[0], (long long) dt.ne[1], (long long) dt.ne[2], (long long) dt.ne[3], dt.n_dims,
                              (long long) expected_ne[0], (long long) expected_ne[1], (long long) expected_ne[2], (long long) expected_ne[3], expected_n_dims);
                *err_out = buf;
            }
            return AMP_REUSE_SHAPE_MISMATCH;
        }
        if (dt.type != target_type) {
            if (err_out) {
                *err_out = "donor '" + path_ + "' type " + std::string(ggml_type_name(dt.type)) +
                           " != target type " + std::string(ggml_type_name(target_type));
            }
            return AMP_REUSE_TYPE_MISMATCH;
        }
        if (out_tensor) *out_tensor = &dt;
        return AMP_REUSE_MATCH;
    }

    bool read_tensor_bytes(
            const AmpDonorTensor & dt,
            std::vector<uint8_t> & dst,
            uint64_t expected_nbytes,
            std::string * err_out = nullptr) {
        if (!open_ || !file_.is_open()) {
            if (err_out) *err_out = "--reuse-gguf: reader is not open";
            return false;
        }
        if (dt.nbytes != expected_nbytes) {
            if (err_out) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "--reuse-gguf: byte size mismatch on '%s' in '%s' (donor=%llu, expected=%llu)",
                              dt.name.c_str(), path_.c_str(),
                              (unsigned long long) dt.nbytes, (unsigned long long) expected_nbytes);
                *err_out = buf;
            }
            return false;
        }
        dst.resize((size_t) expected_nbytes);
        file_.clear();
        file_.seekg((std::streamoff) dt.file_off, std::ios::beg);
        if (!file_) {
            if (err_out) *err_out = "--reuse-gguf: seek failed on '" + dt.name + "'";
            return false;
        }
        file_.read(reinterpret_cast<char *>(dst.data()), (std::streamsize) expected_nbytes);
        if (!file_ || (uint64_t) file_.gcount() != expected_nbytes) {
            if (err_out) *err_out = "--reuse-gguf: short read on '" + dt.name + "'";
            return false;
        }
        return true;
    }

private:
    bool open_ = false;
    bool donor_is_polished_ = false;
    bool has_provenance_ = false;
    bool donor_is_draft_ = false;
    bool donor_degraded_cal_ = false;
    bool donor_allow_unweighted_ = false;
    bool donor_unverified_ = false;
    bool donor_yaqa_off_ = false;
    bool donor_source_unverified_ = false;
    uint32_t donor_fallback_count_ = 0;
    std::string donor_v2_search_;
    std::string source_model_sha256_;
    std::string donor_cal_sha256_;
    std::string donor_fold_sha256_;
    std::string path_;
    std::ifstream file_;
    std::unordered_map<std::string, AmpDonorTensor> tensors_;
};

// Priority-ordered collection of donor GGUFs (first matching name+shape+type wins).
class AmpReuseGgufSet {
public:
    bool add_donor(const std::string & path,
                   bool allow_reuse_polished,
                   std::string * err_out = nullptr,
                   const std::string & expected_model_sha_hex = "",
                   bool allow_unverified_donor = false,
                   const std::string & expected_cal_sha_hex = "",
                   const std::string & expected_fold_sha_hex = "") {
        auto r = std::make_unique<AmpReuseGgufReader>();
        if (!r->open(path, allow_reuse_polished, err_out, expected_model_sha_hex,
                     allow_unverified_donor, expected_cal_sha_hex, expected_fold_sha_hex)) return false;
        donors_.push_back(std::move(r));
        return true;
    }

    void close() { donors_.clear(); }
    bool empty() const { return donors_.empty(); }
    size_t n_donors() const { return donors_.size(); }

    const AmpReuseGgufReader & donor(size_t idx) const { return *donors_[idx]; }
    AmpReuseGgufReader & donor(size_t idx) { return *donors_[idx]; }

    // Fail-closed if ANY donor has a same-name shape mismatch; otherwise returns the FIRST donor
    // with matching name + shape + target_type.
    AmpReuseLookupResult lookup_and_check(
            const std::string & name,
            const int64_t expected_ne[4],
            int32_t expected_n_dims,
            ggml_type target_type,
            size_t * out_donor_idx = nullptr,
            const AmpDonorTensor ** out_tensor = nullptr,
            std::string * err_out = nullptr) const {
        if (out_donor_idx) *out_donor_idx = 0;
        if (out_tensor) *out_tensor = nullptr;
        bool saw_type_mismatch = false;
        std::string first_mismatch_msg;
        size_t match_idx = 0;
        const AmpDonorTensor * match_dt = nullptr;
        bool found_match = false;

        for (size_t i = 0; i < donors_.size(); ++i) {
            const AmpDonorTensor * dt = nullptr;
            std::string local_err;
            const AmpReuseLookupResult rl = donors_[i]->lookup_and_check(
                name, expected_ne, expected_n_dims, target_type, &dt, &local_err);
            if (rl == AMP_REUSE_SHAPE_MISMATCH) {
                if (err_out) *err_out = local_err;
                return AMP_REUSE_SHAPE_MISMATCH;
            }
            if (rl == AMP_REUSE_MATCH && !found_match) {
                found_match = true;
                match_idx = i;
                match_dt = dt;
            } else if (rl == AMP_REUSE_TYPE_MISMATCH && !saw_type_mismatch) {
                saw_type_mismatch = true;
                first_mismatch_msg = local_err;
            }
        }
        if (found_match) {
            if (out_donor_idx) *out_donor_idx = match_idx;
            if (out_tensor) *out_tensor = match_dt;
            return AMP_REUSE_MATCH;
        }
        if (saw_type_mismatch) {
            if (err_out) *err_out = first_mismatch_msg;
            return AMP_REUSE_TYPE_MISMATCH;
        }
        return AMP_REUSE_NOT_FOUND;
    }

    bool read_tensor_bytes(
            size_t donor_idx,
            const AmpDonorTensor & dt,
            std::vector<uint8_t> & dst,
            uint64_t expected_nbytes,
            std::string * err_out = nullptr) {
        if (donor_idx >= donors_.size()) {
            if (err_out) *err_out = "--reuse-gguf: invalid donor index";
            return false;
        }
        return donors_[donor_idx]->read_tensor_bytes(dt, dst, expected_nbytes, err_out);
    }

private:
    std::vector<std::unique_ptr<AmpReuseGgufReader>> donors_;
};

} // namespace amp
