#include "llama-model-loader.h"
#include "llama-fitq-reader.h"
#include "llama-ext.h"
#include "llama-ait-format.h"

#include "ggml-alloc.h"
#include "ggml-aitvl.h"
#include "ggml.h"
#include "gguf.h"
#include "../ggml/src/ggml-backend-moe-cache.h"
#include "llama-hparams.h"
#include "llama-moe-nvme.h"
#include "llama-moe-ram-tier.h"
#include "llama-load-parallel.h"
#include "llama-numa-tp.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <thread>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <map>
#include <regex>
#include <sstream>
#include <fstream>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#endif
#include <unordered_set>

static const size_t kiB = 1024;
static const size_t MiB = 1024*kiB;
static const size_t GiB = 1024*MiB;

static bool validate_tensor_data(const ggml_tensor * t, const void * data, size_t nbytes) {
    if (ggml_is_aitvl(t->type)) {
        return ggml_aitvl_validate_data(t->type, data, nbytes, t->ne[0]);
    }
    return ggml_validate_row_data(t->type, data, nbytes);
}

const char * llama_file_version_name(llama_fver version) {
    switch (version) {
        case GGUF_FILE_VERSION_V1: return "GGUF V1 (support until nov 2023)";
        case GGUF_FILE_VERSION_V2: return "GGUF V2";
        case GGUF_FILE_VERSION_V3: return "GGUF V3 (latest)";
    }

    return "unknown";
}

#define LLAMA_FTYPE_PREFIX "(guessed) "

const char * llama_ftype_name(llama_ftype ftype) {
    static constexpr size_t guessed_prefix_len = sizeof(LLAMA_FTYPE_PREFIX) - 1;
    const char * name;
    switch ((enum llama_ftype) (ftype & ~LLAMA_FTYPE_GUESSED)) {
        case LLAMA_FTYPE_ALL_F32:          name = LLAMA_FTYPE_PREFIX "all F32"; break;
        case LLAMA_FTYPE_MOSTLY_F16:       name = LLAMA_FTYPE_PREFIX "F16"; break;
        case LLAMA_FTYPE_MOSTLY_BF16:      name = LLAMA_FTYPE_PREFIX "BF16"; break;
        case LLAMA_FTYPE_MOSTLY_Q1_0:      name = LLAMA_FTYPE_PREFIX "Q1_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_0:      name = LLAMA_FTYPE_PREFIX "Q2_0"; break;
        case LLAMA_FTYPE_MOSTLY_PQ2_0:     name = LLAMA_FTYPE_PREFIX "PQ2_0 - 2.13 bpw (group 128)"; break;
        case LLAMA_FTYPE_MOSTLY_PQ2_0_LEGACY: name = LLAMA_FTYPE_PREFIX "PQ2_0 - 2.13 bpw (group 128, legacy ftype)"; break;
        case LLAMA_FTYPE_MOSTLY_PTQ1_0:    name = LLAMA_FTYPE_PREFIX "PTQ1_0 - 1.75 bpw ternary (group 128)"; break;
        case LLAMA_FTYPE_MOSTLY_F8_E4M3:   name = LLAMA_FTYPE_PREFIX "F8_E4M3"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_0:      name = LLAMA_FTYPE_PREFIX "Q4_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_1:      name = LLAMA_FTYPE_PREFIX "Q4_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_0:      name = LLAMA_FTYPE_PREFIX "Q5_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_1:      name = LLAMA_FTYPE_PREFIX "Q5_1"; break;
        case LLAMA_FTYPE_MOSTLY_Q8_0:      name = LLAMA_FTYPE_PREFIX "Q8_0"; break;
        case LLAMA_FTYPE_MOSTLY_Q8_CR:     name = LLAMA_FTYPE_PREFIX "Q8_CR (ConvRot)"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_CR:     name = LLAMA_FTYPE_PREFIX "Q5_CR (ConvRot)"; break;
        case LLAMA_FTYPE_MOSTLY_Q6_CR:     name = LLAMA_FTYPE_PREFIX "Q6_CR (ConvRot)"; break;
        case LLAMA_FTYPE_MOSTLY_EXL3:      name = LLAMA_FTYPE_PREFIX "EXL3 (exllamav3 trellis)"; break;
        case LLAMA_FTYPE_MOSTLY_AI4:       name = LLAMA_FTYPE_PREFIX "AI+ trellis"; break;
        case LLAMA_FTYPE_MOSTLY_AI8H:      name = LLAMA_FTYPE_PREFIX "AI8H (Hadamard 8-bit)"; break;
        case LLAMA_FTYPE_MOSTLY_S4G64:     name = LLAMA_FTYPE_PREFIX "S4G64 (4.25 bpw INT4 TC)"; break;
        case LLAMA_FTYPE_MOSTLY_AI65NL:    name = LLAMA_FTYPE_PREFIX "AI6.5NL (6.625 bpw)"; break;
        case LLAMA_FTYPE_MOSTLY_AIF25_V3:  name = LLAMA_FTYPE_PREFIX "AIF25_V3 - 2.56 bpw zero-SMEM Irwin-Hall"; break;
        case LLAMA_FTYPE_MOSTLY_AIF35_V3:  name = LLAMA_FTYPE_PREFIX "AIF35_V3 - 3.56 bpw zero-SMEM Irwin-Hall"; break;
        case LLAMA_FTYPE_MOSTLY_MXFP4_MOE: name = LLAMA_FTYPE_PREFIX "MXFP4 MoE"; break;
        case LLAMA_FTYPE_MOSTLY_NVFP4:     name = LLAMA_FTYPE_PREFIX "NVFP4"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K:      name = LLAMA_FTYPE_PREFIX "Q2_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q2_K_S:    name = LLAMA_FTYPE_PREFIX "Q2_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_S:    name = LLAMA_FTYPE_PREFIX "Q3_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_M:    name = LLAMA_FTYPE_PREFIX "Q3_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q3_K_L:    name = LLAMA_FTYPE_PREFIX "Q3_K - Large"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_S:    name = LLAMA_FTYPE_PREFIX "Q4_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q4_K_M:    name = LLAMA_FTYPE_PREFIX "Q4_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_S:    name = LLAMA_FTYPE_PREFIX "Q5_K - Small"; break;
        case LLAMA_FTYPE_MOSTLY_Q5_K_M:    name = LLAMA_FTYPE_PREFIX "Q5_K - Medium"; break;
        case LLAMA_FTYPE_MOSTLY_Q6_K:      name = LLAMA_FTYPE_PREFIX "Q6_K"; break;
        case LLAMA_FTYPE_MOSTLY_TQ1_0:     name = LLAMA_FTYPE_PREFIX "TQ1_0 - 1.69 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_TQ2_0:     name = LLAMA_FTYPE_PREFIX "TQ2_0 - 2.06 bpw ternary"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS:   name = LLAMA_FTYPE_PREFIX "IQ2_XXS - 2.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_XS:    name = LLAMA_FTYPE_PREFIX "IQ2_XS - 2.3125 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_S:     name = LLAMA_FTYPE_PREFIX "IQ2_S - 2.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ2_M:     name = LLAMA_FTYPE_PREFIX "IQ2_M - 2.7 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XS:    name = LLAMA_FTYPE_PREFIX "IQ3_XS - 3.3 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS:   name = LLAMA_FTYPE_PREFIX "IQ3_XXS - 3.0625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_S:     name = LLAMA_FTYPE_PREFIX "IQ1_S - 1.5625 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ1_M:     name = LLAMA_FTYPE_PREFIX "IQ1_M - 1.75 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_NL:    name = LLAMA_FTYPE_PREFIX "IQ4_NL - 4.5 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ4_XS:    name = LLAMA_FTYPE_PREFIX "IQ4_XS - 4.25 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_S:     name = LLAMA_FTYPE_PREFIX "IQ3_S - 3.4375 bpw"; break;
        case LLAMA_FTYPE_MOSTLY_IQ3_M:     name = LLAMA_FTYPE_PREFIX "IQ3_S mix - 3.66 bpw"; break;
        default:                           name = LLAMA_FTYPE_PREFIX "unknown, may not work"; break;
    }
    return (ftype & LLAMA_FTYPE_GUESSED) ? name : name + guessed_prefix_len;
}

#undef LLAMA_FTYPE_PREFIX

// return a list of splits for a given path
// for example, given "<name>-00002-of-00004.gguf", returns list of all 4 splits
static std::vector<std::string> llama_get_list_splits(const std::string & path, const int idx, const int n_split) {
    std::vector<std::string> paths;
    std::string split_prefix;
    std::vector<char> buf(path.size() + 1, 0);

    {
        int ret = llama_split_prefix(buf.data(), buf.size(), path.c_str(), idx, n_split);
        if (!ret) {
            throw std::runtime_error(format("invalid split file name: %s", path.c_str()));
        }
        split_prefix = std::string(buf.data(), ret);
    }

    if (split_prefix.empty()) {
        throw std::runtime_error(format("invalid split file: %s", path.c_str()));
    }

    for (int idx = 0; idx < n_split; ++idx) {
        int ret = llama_split_path(buf.data(), buf.size(), split_prefix.c_str(), idx, n_split);
        paths.push_back(std::string(buf.data(), ret));
    }

    return paths;
}

//
// [FP8-GUARD] type / ftype ID collisions with upstream llama.cpp
//
// Upstream ggml stores F8_E4M3 tensors as type 43, which here is GGML_TYPE_TURBO2_0, and upstream writes
// general.file_type 42 (LLAMA_FTYPE_MOSTLY_F8_E4M3 there), which here is LLAMA_FTYPE_MOSTLY_Q8_CR. Without a check
// such a file is read with turbo2 block sizes and fails later with a misleading size/offset error, or worse.
//

// KV-cache-only types: they are never written to a model file by this or any other llama.cpp build
static bool llama_type_id_is_runtime_kv_only(ggml_type type) {
    return type == GGML_TYPE_TURBO2_0 || type == GGML_TYPE_TURBO3_0 || type == GGML_TYPE_TURBO4_0;
}

static const char * llama_fp8_reconvert_hint() {
    return "Unstamped upstream FP8 files are mapped at load ([TYPEMAP] in gguf.cpp); this one was not (it is stamped as ours, or "
           "its tensor sizes did not fit), so re-convert the model with llamAmpere's convert_hf_to_gguf.py, or use another quant";
}

// [TYPEMAP] general.file_type values that upstream llama.cpp assigns differently (upstream ftypes 0..41 match ours).
// Used only for files whose tensor types gguf.cpp read with upstream's meaning.
static int32_t llama_file_type_from_upstream(int32_t file_type) {
    switch (file_type) {
        case 42: return (int32_t) LLAMA_FTYPE_MOSTLY_F8_E4M3; // upstream MOSTLY_F8_E4M3; ours 42 = MOSTLY_Q8_CR
        case 43: case 44: case 45: case 46: case 47: case 48: return -1; // upstream PRQ ftypes: none of ours
        default: return file_type;
    }
}

void llama_model_loader_check_type_ids(const std::vector<std::pair<std::string, ggml_type>> & tensors, int32_t file_type) {
    const bool ftype_q8_cr = file_type == (int32_t) LLAMA_FTYPE_MOSTLY_Q8_CR;
    bool has_q8_cr = false;

    for (const auto & [name, type] : tensors) {
        if (ggml_type_is_prq(type)) {
            std::string prq = ggml_type_name(type);
            for (char & c : prq) {
                c = (char) std::toupper((unsigned char) c);
            }
            throw std::runtime_error("this file uses NVIDIA PRQ weights (" + prq + "), which this build cannot run yet");
        }
        if (type == GGML_TYPE_AIT1V) {
            throw std::runtime_error(format(
                "tensor '%s': legacy AIT1V (type 144) layout is incompatible with v0.9.6.5+ TRI-2B; re-encode this file as AIT1V_T2B (type 145)",
                name.c_str()));
        }
        if (type == GGML_TYPE_TURBO2_0) {
            throw std::runtime_error(format(
                "tensor '%s' has GGML type %d, which in this build is TURBO2_0 (a KV-cache-only type, never stored in model files)%s. "
                "Upstream llama.cpp uses %d for F8_E4M3, an unstamped file with an F8-sized tensor is read as F8_E4M3, so this file is stamped as ours or its sizes fit neither type. "
                "%s (local F8_E4M3 is type %d)",
                name.c_str(), (int) type,
                ftype_q8_cr ? format("; general.file_type is %d, which upstream uses for MOSTLY_F8_E4M3", file_type).c_str() : "",
                (int) type, llama_fp8_reconvert_hint(), (int) GGML_TYPE_F8_E4M3));
        }
        if (llama_type_id_is_runtime_kv_only(type)) {
            throw std::runtime_error(format(
                "tensor '%s' has GGML type %d, which in this build is %s (a KV-cache-only type, never stored in model files); "
                "the file was written by an incompatible llama.cpp build or is corrupt",
                name.c_str(), (int) type, ggml_type_name(type)));
        }
        has_q8_cr |= type == GGML_TYPE_Q8_CR;
    }

    if (ftype_q8_cr && !has_q8_cr && !tensors.empty()) {
        throw std::runtime_error(format(
            "general.file_type is %d, which in this build means MOSTLY_Q8_CR, but no Q8_CR tensor was found. "
            "Upstream llama.cpp uses %d for MOSTLY_F8_E4M3, so this file was probably written by upstream's FP8 converter. "
            "%s (local MOSTLY_F8_E4M3 is file type %d)",
            file_type, file_type, llama_fp8_reconvert_hint(), (int) LLAMA_FTYPE_MOSTLY_F8_E4M3));
    }
}

static std::vector<std::pair<std::string, ggml_type>> llama_gguf_tensor_types(const gguf_context * ctx) {
    std::vector<std::pair<std::string, ggml_type>> res;
    const int64_t n = gguf_get_n_tensors(ctx);
    res.reserve(n);
    for (int64_t i = 0; i < n; ++i) {
        res.emplace_back(gguf_get_tensor_name(ctx, i), gguf_get_tensor_type(ctx, i));
    }
    return res;
}

// general.file_type, or -1 when it is absent or not an integer
static int32_t llama_gguf_file_type(const gguf_context * ctx) {
    const int64_t kid = gguf_find_key(ctx, "general.file_type");
    if (kid < 0) {
        return -1;
    }
    switch (gguf_get_kv_type(ctx, kid)) {
        case GGUF_TYPE_UINT32: return (int32_t) gguf_get_val_u32(ctx, kid);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(ctx, kid);
        default:               return -1;
    }
}

// per-file part of the check (tensor types only): Q8_CR tensors of a split model can live in any split
static void llama_gguf_check_type_ids(const gguf_context * ctx) {
    const auto types = llama_gguf_tensor_types(ctx);
    // FITQ blobs carry offsets and sizes that only the folder reader builds and checks: never take one from a GGUF file
    for (const auto & [name, type] : types) {
        if (ggml_type_is_fitq(type)) {
            throw std::runtime_error(format("tensor '%s' has GGML type %d (FITQ): FITQ weights are only read from a FITQ 2.0 "
                                            "safetensors folder, not from a GGUF file", name.c_str(), (int) type));
        }
    }
    llama_model_loader_check_type_ids(types, -1);
}

// GGUF files that carry FITQ data in private layouts would load as plain integer or unrelated
// quantized tensors and give wrong numbers: refuse them by their own marks.
static void llama_gguf_refuse_fitq(const gguf_context * meta, const char * path = nullptr) {
    const std::string form = llama_fitq_gguf_form(path);
    if (!form.empty()) {
        throw std::runtime_error(form);
    }
    bool fitq = false;
    for (int64_t i = 0; i < gguf_get_n_kv(meta) && !fitq; ++i) {
        const std::string key = gguf_get_key(meta, i);
        fitq = key.rfind("snap.fitq", 0) == 0 ||
            (key.size() > 13 && key.compare(key.size() - 13, 13, ".quant.format") == 0 &&
             gguf_get_kv_type(meta, i) == GGUF_TYPE_STRING && std::string(gguf_get_val_str(meta, i)).rfind("fitq", 0) == 0);
    }
    if (fitq) {
        throw std::runtime_error("this GGUF file stores FITQ weights in a private layout that this build cannot read; "
                                 "use the FITQ 2.0 safetensors folder of the model or a FITQ 1.0 .fitq file");
    }
}

// Raw scan of a GGUF header (v2/v3, little endian) for its tensor types and general.file_type. Used only after
// gguf_init_from_file refused a file, because gguf's own block-size and offset checks run with this build's type
// sizes and fail first on an upstream FP8 file. Returns false when the header cannot be parsed.
static bool llama_gguf_scan_type_ids(const char * path, std::vector<std::pair<std::string, ggml_type>> & tensors, int32_t & file_type) {
    file_type = -1;
    tensors.clear();
    FILE * f = ggml_fopen(path, "rb");
    if (f == nullptr) {
        return false;
    }
    std::unique_ptr<FILE, int (*)(FILE *)> f_guard(f, fclose);

    auto rd = [&](void * dst, size_t n) { return fread(dst, 1, n, f) == n; };
    auto skip = [&](uint64_t n) {
        while (n > 0) {
            const long step = (long) std::min<uint64_t>(n, 1u << 30);
            if (fseek(f, step, SEEK_CUR) != 0) {
                return false;
            }
            n -= (uint64_t) step;
        }
        return true;
    };
    auto rd_str = [&](std::string * out) {
        uint64_t len = 0;
        if (!rd(&len, sizeof(len)) || len > (uint64_t(1) << 32)) {
            return false;
        }
        if (out == nullptr) {
            return skip(len);
        }
        if (len > (uint64_t(1) << 20)) {
            return false;
        }
        out->resize((size_t) len);
        return len == 0 || rd(&(*out)[0], (size_t) len);
    };
    auto scalar_size = [](uint32_t t) -> uint64_t {
        switch (t) {
            case GGUF_TYPE_UINT8:  case GGUF_TYPE_INT8:  case GGUF_TYPE_BOOL:                         return 1;
            case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16:                                              return 2;
            case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32:                      return 4;
            case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64:                      return 8;
            default:                                                                                  return 0;
        }
    };

    char magic[4];
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!rd(magic, 4) || memcmp(magic, "GGUF", 4) != 0 || !rd(&version, sizeof(version)) || version < 2 || version > 3 ||
            !rd(&n_tensors, sizeof(n_tensors)) || !rd(&n_kv, sizeof(n_kv)) || n_tensors > (1u << 24) || n_kv > (1u << 24)) {
        return false;
    }

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!rd_str(&key) || !rd(&vt, sizeof(vt))) {
            return false;
        }
        if (vt == GGUF_TYPE_ARRAY) {
            uint32_t at = 0;
            uint64_t n  = 0;
            if (!rd(&at, sizeof(at)) || !rd(&n, sizeof(n))) {
                return false;
            }
            if (at == GGUF_TYPE_STRING) {
                for (uint64_t j = 0; j < n; ++j) {
                    if (!rd_str(nullptr)) {
                        return false;
                    }
                }
            } else {
                const uint64_t sz = scalar_size(at);
                if (sz == 0 || n > UINT64_MAX / sz || !skip(n * sz)) {
                    return false;
                }
            }
        } else if (vt == GGUF_TYPE_STRING) {
            if (!rd_str(nullptr)) {
                return false;
            }
        } else {
            const uint64_t sz = scalar_size(vt);
            if (sz == 0) {
                return false;
            }
            if (key == "general.file_type" && (vt == GGUF_TYPE_UINT32 || vt == GGUF_TYPE_INT32)) {
                uint32_t v = 0;
                if (!rd(&v, sizeof(v))) {
                    return false;
                }
                file_type = (int32_t) v;
            } else if (!skip(sz)) {
                return false;
            }
        }
    }

    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name;
        uint32_t n_dims = 0;
        int32_t  type   = 0;
        if (!rd_str(&name) || !rd(&n_dims, sizeof(n_dims)) || n_dims > GGML_MAX_DIMS || !skip(uint64_t(n_dims) * sizeof(int64_t)) ||
                !rd(&type, sizeof(type)) || !skip(sizeof(uint64_t))) {
            return false;
        }
        tensors.emplace_back(std::move(name), (ggml_type) type);
    }
    return true;
}

// gguf_init_from_file refused `path`: explain an upstream FP8 file (throws), else return so the caller reports its own error
static void llama_gguf_explain_load_failure(const char * path) {
    const std::string form = llama_fitq_gguf_form(path);
    if (!form.empty()) {
        throw std::runtime_error(form);
    }
    std::vector<std::pair<std::string, ggml_type>> tensors;
    int32_t file_type = -1;
    if (path != nullptr && llama_gguf_scan_type_ids(path, tensors, file_type)) {
        llama_model_loader_check_type_ids(tensors, -1);
        // file_type 42 alone does not prove anything here: a split's Q8_CR tensors can be in another split
        if (file_type == (int32_t) LLAMA_FTYPE_MOSTLY_Q8_CR) {
            bool any_q8_cr = false;
            for (const auto & t : tensors) {
                any_q8_cr |= t.second == GGML_TYPE_Q8_CR;
            }
            if (!any_q8_cr && !tensors.empty()) {
                LLAMA_LOG_WARN("%s: %s: general.file_type is %d (MOSTLY_Q8_CR here, MOSTLY_F8_E4M3 upstream) and this file holds no Q8_CR tensor\n",
                        __func__, path, file_type);
            }
        }
    }
}

namespace GGUFMeta {
    template <typename T, gguf_type gt_, T (*gfun)(const gguf_context *, const int64_t)>
    struct GKV_Base_Type {
        static constexpr gguf_type gt = gt_;

        static T getter(const gguf_context * ctx, const int kid) {
            return gfun(ctx, kid);
        }
    };

    template<typename T> struct GKV_Base;

    template<> struct GKV_Base<bool        >: GKV_Base_Type<bool,         GGUF_TYPE_BOOL,    gguf_get_val_bool> {};
    template<> struct GKV_Base<uint8_t     >: GKV_Base_Type<uint8_t,      GGUF_TYPE_UINT8,   gguf_get_val_u8  > {};
    template<> struct GKV_Base<uint16_t    >: GKV_Base_Type<uint16_t,     GGUF_TYPE_UINT16,  gguf_get_val_u16 > {};
    template<> struct GKV_Base<uint32_t    >: GKV_Base_Type<uint32_t,     GGUF_TYPE_UINT32,  gguf_get_val_u32 > {};
    template<> struct GKV_Base<uint64_t    >: GKV_Base_Type<uint64_t,     GGUF_TYPE_UINT64,  gguf_get_val_u64 > {};
    template<> struct GKV_Base<int8_t      >: GKV_Base_Type<int8_t,       GGUF_TYPE_INT8,    gguf_get_val_i8  > {};
    template<> struct GKV_Base<int16_t     >: GKV_Base_Type<int16_t,      GGUF_TYPE_INT16,   gguf_get_val_i16 > {};
    template<> struct GKV_Base<int32_t     >: GKV_Base_Type<int32_t,      GGUF_TYPE_INT32,   gguf_get_val_i32 > {};
    template<> struct GKV_Base<int64_t     >: GKV_Base_Type<int64_t,      GGUF_TYPE_INT64,   gguf_get_val_i64 > {};
    template<> struct GKV_Base<float       >: GKV_Base_Type<float,        GGUF_TYPE_FLOAT32, gguf_get_val_f32 > {};
    template<> struct GKV_Base<double      >: GKV_Base_Type<double,       GGUF_TYPE_FLOAT64, gguf_get_val_f64 > {};
    template<> struct GKV_Base<const char *>: GKV_Base_Type<const char *, GGUF_TYPE_STRING,  gguf_get_val_str > {};

    template<> struct GKV_Base<std::string> {
        static constexpr gguf_type gt = GGUF_TYPE_STRING;

        static std::string getter(const gguf_context * ctx, const int kid) {
            return gguf_get_val_str(ctx, kid);
        }
    };

    struct ArrayInfo {
        const gguf_type gt;
        const size_t length;
        const void * data;
    };

    template<> struct GKV_Base<ArrayInfo> {
        public:
        static constexpr gguf_type gt = GGUF_TYPE_ARRAY;
        static ArrayInfo getter(const gguf_context *ctx, const int k) {
            const enum gguf_type arr_type = gguf_get_arr_type(ctx, k);
            return ArrayInfo {
                arr_type,
                gguf_get_arr_n(ctx, k),
                arr_type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(ctx, k),
            };
        }
    };

    template<typename T>
    class GKV : public GKV_Base<T> {
        GKV() = delete;

        public:
        static T get_kv(const gguf_context * ctx, const int k) {
            const enum gguf_type kt = gguf_get_kv_type(ctx, k);

            if (kt != GKV::gt) {
                throw std::runtime_error(format("key %s has wrong type %s but expected type %s",
                    gguf_get_key(ctx, k), gguf_type_name(kt), gguf_type_name(GKV::gt)));
            }
            return GKV::getter(ctx, k);
        }

        static const char * override_type_to_str(const llama_model_kv_override_type ty) {
            switch (ty) {
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:  return "bool";
                case LLAMA_KV_OVERRIDE_TYPE_INT:   return "int";
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT: return "float";
                case LLAMA_KV_OVERRIDE_TYPE_STR:   return "str";
            }
            return "unknown";
        }

        static bool validate_override(const llama_model_kv_override_type expected_type, const struct llama_model_kv_override * ovrd) {
            if (!ovrd) { return false; }
            if (ovrd->tag == expected_type) {
                LLAMA_LOG_INFO("%s: Using metadata override (%5s) '%s' = ",
                    __func__, override_type_to_str(ovrd->tag), ovrd->key);
                switch (ovrd->tag) {
                    case LLAMA_KV_OVERRIDE_TYPE_BOOL:  {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_bool ? "true" : "false");
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_INT:   {
                        LLAMA_LOG_INFO("%" PRId64 "\n", ovrd->val_i64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_FLOAT: {
                        LLAMA_LOG_INFO("%.6f\n", ovrd->val_f64);
                    } break;
                    case LLAMA_KV_OVERRIDE_TYPE_STR: {
                        LLAMA_LOG_INFO("%s\n", ovrd->val_str);
                    } break;
                    default:
                        // Shouldn't be possible to end up here, but just in case...
                        throw std::runtime_error(
                            format("Unsupported attempt to override %s type for metadata key %s\n",
                                override_type_to_str(ovrd->tag), ovrd->key));
                }
                return true;
            }
            LLAMA_LOG_WARN("%s: Warning: Bad metadata override type for key '%s', expected %s but got %s\n",
                __func__, ovrd->key, override_type_to_str(expected_type), override_type_to_str(ovrd->tag));
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, bool>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_BOOL, ovrd)) {
                target = ovrd->val_bool;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<!std::is_same<OT, bool>::value && std::is_integral<OT>::value, bool>::type
        try_override(OT & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_INT, ovrd)) {
                target = ovrd->val_i64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_floating_point<OT>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_FLOAT, ovrd)) {
                target = ovrd->val_f64;
                return true;
            }
            return false;
        }

        template<typename OT>
        static typename std::enable_if<std::is_same<OT, std::string>::value, bool>::type
        try_override(T & target, const struct llama_model_kv_override * ovrd) {
            if (validate_override(LLAMA_KV_OVERRIDE_TYPE_STR, ovrd)) {
                target = ovrd->val_str;
                return true;
            }
            return false;
        }

        static bool set(const gguf_context * ctx, const int k, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            if (try_override<T>(target, ovrd)) {
                return true;
            }
            if (k < 0) { return false; }
            target = get_kv(ctx, k);
            return true;
        }

        static bool set(const gguf_context * ctx, const char * key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, gguf_find_key(ctx, key), target, ovrd);
        }

        static bool set(const gguf_context * ctx, const std::string & key, T & target, const struct llama_model_kv_override * ovrd = nullptr) {
            return set(ctx, key.c_str(), target, ovrd);
        }
    };
}

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(const std::string & key, T & result, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);


        result = arr_info.length;
        return true;
    }

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    llama_model_loader::get_arr_n(enum llm_kv kid, T & result, bool required) {
        return get_arr_n(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr_n(enum llm_kv kid, uint32_t & result, bool required);
    template std::enable_if<std::is_integral<uint32_t>::value, bool>::type
    llama_model_loader::get_arr_n<uint32_t>(const std::string & key, uint32_t & result, bool required);

    template<typename T>
    bool llama_model_loader::get_arr(const std::string & key, std::vector<T> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);
            result.clear();

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result.emplace_back(value);
            }
        } else {
            result.resize(arr_info.length);
            result.assign((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length);
        }

        return true;
    }

    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required) {
        const gguf_context * ctx = metadata;
        const int kid = gguf_find_key(ctx, key.c_str());

        if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("array key not found in model: %s", key.c_str()));
            }
            return false;
        }

        struct GGUFMeta::ArrayInfo arr_info =
            GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(ctx, kid);

        bool type_ok = false;
        switch (arr_info.gt) {
            case GGUF_TYPE_BOOL:
            case GGUF_TYPE_UINT32:
            case GGUF_TYPE_INT32:   type_ok = (std::is_same<T,     int32_t>::value) ||
                                              (std::is_same<T,    uint32_t>::value); break;
            case GGUF_TYPE_UINT64:  type_ok = (std::is_same<T,    uint64_t>::value); break;
            case GGUF_TYPE_FLOAT32: type_ok = (std::is_same<T,       float>::value); break;
            case GGUF_TYPE_STRING:  type_ok = (std::is_same<T, std::string>::value); break;
            default:
                throw std::runtime_error(format("%s is not a string/float32/uint32/int32/uint64 array", key.c_str()));
        }
        if (!type_ok) {
            throw std::runtime_error(format("%s has wrong array element type %s", key.c_str(), gguf_type_name(arr_info.gt)));
        }

        if (arr_info.length > N_MAX) {
            throw std::runtime_error(format("array length %u for key %s exceeds max %u", (uint32_t) arr_info.length, key.c_str(), (uint32_t) N_MAX));
        }

        if constexpr (std::is_same<T, std::string>::value) {
            const size_t n_items = gguf_get_arr_n(ctx, kid);

            for (size_t i = 0; i < n_items; i++) {
                const T value = gguf_get_arr_str(ctx, kid, i);
                result[i] = value;
            }
        } else {
            if (arr_info.gt == GGUF_TYPE_BOOL) {
                const int8_t * values = (const int8_t *) arr_info.data;
                std::transform(values, values + arr_info.length, result.begin(), [](int8_t x) {
                    return static_cast<T>(x != 0);
                });
            } else {
                std::copy((const T*)arr_info.data, (const T *)arr_info.data + arr_info.length, result.begin());
            }
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_arr(enum llm_kv kid, T & result, bool required) {
        return get_arr(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_arr<std::string>(const std::string & key, std::vector<std::string> & result, bool required);
    template bool llama_model_loader::get_arr<int32_t>(const std::string & key, std::vector<int32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<std::string>>(enum llm_kv kid, std::vector<std::string> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<int32_t, 512>>(enum llm_kv kid, std::array<int32_t, 512> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<float, 3>>(enum llm_kv kid, std::array<float, 3> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<int32_t>>(enum llm_kv kid, std::vector<int32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint32_t, LLAMA_MAX_LAYERS>>(enum llm_kv kid, std::array<uint32_t, LLAMA_MAX_LAYERS> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<float, LLAMA_MAX_LAYERS>>(enum llm_kv kid, std::array<float, LLAMA_MAX_LAYERS> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint32_t>>(enum llm_kv kid, std::vector<uint32_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::vector<uint64_t>>(enum llm_kv kid, std::vector<uint64_t> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_NGRAM>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_NGRAM> & result, bool required);
    template bool llama_model_loader::get_arr<std::array<uint64_t, LLAMA_MAX_PLE_HEADS>>(enum llm_kv kid, std::array<uint64_t, LLAMA_MAX_PLE_HEADS> & result, bool required);

    template<typename T>
    bool llama_model_loader::get_key(const std::string & key, T & result, bool required) {
        auto it = kv_overrides.find(key);

        const struct llama_model_kv_override * override =
            it != kv_overrides.end() ? &it->second : nullptr;

        const bool found = GGUFMeta::GKV<T>::set(metadata, key, result, override);

        if (required && !found) {
            throw std::runtime_error(format("key not found in model: %s", key.c_str()));
        }

        return found;
    }

    template<typename T>
    bool llama_model_loader::get_key(enum llm_kv kid, T & result, bool required) {
        return get_key(llm_kv(kid), result, required);
    }

    template bool llama_model_loader::get_key<bool>       (enum llm_kv kid, bool & result,        bool required);
    template bool llama_model_loader::get_key<bool>       (const std::string & key, bool & result, bool required);
    template bool llama_model_loader::get_key<float>      (enum llm_kv kid, float & result,       bool required);
    template bool llama_model_loader::get_key<uint32_t>   (enum llm_kv kid, uint32_t & result,    bool required);
    template bool llama_model_loader::get_key<int32_t>    (enum llm_kv kid, int32_t & result,     bool required);
    template bool llama_model_loader::get_key<std::string>(enum llm_kv kid, std::string & result, bool required);

    template<>
    bool llama_model_loader::get_key(enum llm_kv kid, enum llama_pooling_type & result, bool required) {
        uint32_t tmp;
        const bool found = get_key(kid, tmp, required);
        if (found) {
            if (tmp > LLAMA_POOLING_TYPE_RANK) {
                // older versions of llama_model_save_to_file (llama-finetune) wrote -1 for "not set"
                static std::atomic<bool> warned{false};
                if (!warned.exchange(true)) {
                    LLAMA_LOG_WARN("%s: %s = %d is not a pooling type, taken as not set\n", __func__, llm_kv(kid).c_str(), (int32_t) tmp);
                }
                result = LLAMA_POOLING_TYPE_UNSPECIFIED;
                return false;
            }
            result = (enum llama_pooling_type) tmp;
        } else {
            result = LLAMA_POOLING_TYPE_UNSPECIFIED;
        }
        return found;
    }

    // get array of n <= N_MAX elements, or a single element repeated n times
    template<typename T, size_t N_MAX>
    bool llama_model_loader::get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required) {
        const int kid = gguf_find_key(metadata, key.c_str());

        if (kid < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        if (n > N_MAX) {
            throw std::runtime_error(format("n > N_MAX: %u > %u for key %s", n, (uint32_t) N_MAX, key.c_str()));
        }

        if (gguf_get_kv_type(metadata, kid) == GGUF_TYPE_ARRAY) {
            struct GGUFMeta::ArrayInfo arr_info =
                GGUFMeta::GKV<GGUFMeta::ArrayInfo>::get_kv(metadata, kid);

            if (n != 0 && n != arr_info.length) {
                throw std::runtime_error(format("key %s has wrong array length; expected %u, got %u", key.c_str(), n, (uint32_t) arr_info.length));
            }

            return get_arr(key, result, required);
        }

        T value;

        bool ok = get_key(key, value, required);
        if (!ok) {
            return false;
        }

        for (uint32_t i = 0; i < n; i++) {
            result[i] = value;
        }

        return true;
    }

    template<typename T>
    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required) {
        return get_key_or_arr(llm_kv(kid), result, n, required);
    }

    bool llama_model_loader::get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required) {
        const std::string key = llm_kv(kid);

        const int id = gguf_find_key(metadata, key.c_str());

        if (id < 0) {
            if (required) {
                throw std::runtime_error(format("key not found in model: %s", key.c_str()));
            }
            return false;
        }

        // throw and error if type is an array
        if (gguf_get_kv_type(metadata, id) == GGUF_TYPE_ARRAY) {
            if (required) {
                throw std::runtime_error(format("expected scalar, found array for key: %s", key.c_str()));
            }
            return false;
        }

        return get_key(key, result, required);
    }

    // TODO: this is not very clever - figure out something better
    template bool llama_model_loader::get_key_or_arr<std::array<int,      4>>  (enum llm_kv kid, std::array<int,      4>   & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<uint32_t, 512>>(enum llm_kv kid, std::array<uint32_t, 512> & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<float,    512>>(enum llm_kv kid, std::array<float,    512> & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<int,      3>>  (enum llm_kv kid, std::array<int,      3>   & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<int,      5>>  (enum llm_kv kid, std::array<int,      5>   & result, uint32_t n, bool required);
    template bool llama_model_loader::get_key_or_arr<std::array<int,      6>>  (enum llm_kv kid, std::array<int,      6>   & result, uint32_t n, bool required);

// fork AIPFIX BANKKEEP: LLAMA_MOE_BANK_KEEP=N keeps the N best-ranked experts of the overlay bank. The ranking is a
// STRP list (LLAMA_MOE_BANK_RANK, else GGML_MOE_CACHE_PROFILE_LOAD): u32 entries layer | expert << 16, best first;
// the 4-byte (pairs only) and 8-byte (pairs + per-slot rank table) file forms are both read, anything else is refused by name.
// A layer's bank slots follow that order, so the kept experts of each layer are a prefix of its slots: the bank
// tensors' outer dimension shrinks to that count and only those bytes are read. llama_model::register_moe_bank()
// takes the slots past it out of the hot map, so the other experts run (and stay in the arena) as regular experts.
static void overlay_bank_keep(ggml_context * ctx, const gguf_context * gguf, const char * path, long keep) {
    const char * rank_path = getenv("LLAMA_MOE_BANK_RANK");
    if (!rank_path || !*rank_path) { rank_path = getenv("GGML_MOE_CACHE_PROFILE_LOAD"); }
    if (!rank_path || !*rank_path) {
        throw std::runtime_error("LLAMA_MOE_BANK_KEEP needs a ranked list (LLAMA_MOE_BANK_RANK or GGML_MOE_CACHE_PROFILE_LOAD)");
    }
    std::ifstream rank_file(rank_path, std::ios::binary);
    std::vector<char> list((std::istreambuf_iterator<char>(rank_file)), std::istreambuf_iterator<char>());
    uint32_t head[6] = {};
    if (list.size() < sizeof(head) || memcmp(list.data(), "STRP", 4) != 0) {
        throw std::runtime_error(format("LLAMA_MOE_BANK_KEEP: %s is not a ranked STRP list (file is %zu bytes, no STRP header)",
            rank_path, list.size()));
    }
    memcpy(head, list.data(), sizeof(head));
    const uint32_t n_layer_list = head[2], n_expert_list = head[3], count = head[5];
    // Two on-disk forms of the same list: "4-byte" = header + count u32 pairs; "8-byte" = the same plus a trailing u32 per
    // (layer, expert) slot holding that slot's list position (UINT32_MAX when unlisted). Accept both, never guess.
    const size_t n_slots = (size_t) n_layer_list*n_expert_list;
    const size_t pair_bytes = sizeof(head) + (size_t) count*sizeof(uint32_t);
    if (head[1] != 1 || n_layer_list == 0 || n_layer_list > 4096 || n_expert_list == 0 || n_expert_list > 4096 ||
            count == 0 || count > head[4] || head[4] > n_slots ||
            (list.size() != pair_bytes && list.size() != pair_bytes + n_slots*sizeof(uint32_t))) {
        throw std::runtime_error(format("LLAMA_MOE_BANK_KEEP: %s has a bad STRP header or size (%zu bytes; version %u, %u layers x %u experts, "
            "%u listed): expected %zu bytes (4-byte pairs) or %zu bytes (pairs + per-slot rank table)", rank_path, list.size(), head[1],
            n_layer_list, n_expert_list, count, pair_bytes, pair_bytes + n_slots*sizeof(uint32_t)));
    }
    std::vector<uint32_t> rank(n_slots, UINT32_MAX);
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t p;
        memcpy(&p, list.data() + sizeof(head) + (size_t) i*sizeof(p), sizeof(p));
        const uint32_t il = p & 0xFFFF, e = p >> 16;
        if (il >= n_layer_list || e >= n_expert_list || rank[(size_t) il*n_expert_list + e] != UINT32_MAX) {
            throw std::runtime_error(format("LLAMA_MOE_BANK_KEEP: %s entry %u (layer %u expert %u) is out of range or repeated",
                rank_path, i, il, e));
        }
        rank[(size_t) il*n_expert_list + e] = i;
    }
    if (list.size() != pair_bytes) {
        for (size_t i = 0; i < n_slots; ++i) {
            uint32_t v;
            memcpy(&v, list.data() + pair_bytes + i*sizeof(v), sizeof(v));
            if (v != rank[i]) {
                throw std::runtime_error(format("LLAMA_MOE_BANK_KEEP: %s per-slot rank table disagrees with its pair list at slot %zu", rank_path, i));
            }
        }
    }

    // (rank, layer, slot) of every bank expert; unlisted experts rank last
    struct bank_expert { uint32_t rank; int layer; int slot; };
    std::vector<bank_expert> bank;
    std::vector<std::array<ggml_tensor *, 3>> hot;
    std::FILE * f = std::fopen(path, "rb");
    if (!f) { throw std::runtime_error(format("LLAMA_MOE_BANK_KEEP: cannot read %s", path)); }
    for (int il = 0; il < 4096; ++il) {
        const std::string pre = "blk." + std::to_string(il) + ".";
        ggml_tensor * map = ggml_get_tensor(ctx, (pre + "ffn_exps_hot_map.weight").c_str());
        if (!map) { continue; }
        std::array<ggml_tensor *, 3> t = { ggml_get_tensor(ctx, (pre + "ffn_gate_exps_hot.weight").c_str()),
                                           ggml_get_tensor(ctx, (pre + "ffn_up_exps_hot.weight").c_str()),
                                           ggml_get_tensor(ctx, (pre + "ffn_down_exps_hot.weight").c_str()) };
        const int64_t n_expert = ggml_nelements(map);
        if (map->type != GGML_TYPE_F32 || !t[0] || !t[1] || !t[2] || t[0]->ne[2] != t[2]->ne[2] || t[1]->ne[2] != t[2]->ne[2] ||
                t[2]->ne[3] != 1 || (il < (int) n_layer_list && n_expert != n_expert_list)) {
            std::fclose(f);
            throw std::runtime_error(format("LLAMA_MOE_BANK_KEEP: overlay layer %d does not match the ranked list", il));
        }
        std::vector<float> slot(n_expert);
        const size_t offs = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, gguf_find_tensor(gguf, ggml_get_name(map)));
#ifdef _WIN32
        const int seek_status = _fseeki64(f, (int64_t) offs, SEEK_SET);
#else
        const int seek_status = std::fseek(f, (long) offs, SEEK_SET);
#endif
        if (seek_status != 0 || std::fread(slot.data(), sizeof(float), n_expert, f) != (size_t) n_expert) {
            std::fclose(f);
            throw std::runtime_error(format("LLAMA_MOE_BANK_KEEP: cannot read the layer %d hot map", il));
        }
        for (int64_t e = 0; e < n_expert; ++e) {
            if (slot[e] >= 0.0f) {
                const uint32_t r = il < (int) n_layer_list ? rank[(size_t) il*n_expert_list + e] : UINT32_MAX;
                bank.push_back({ r, il, (int) slot[e] });
            }
        }
        if ((int) hot.size() <= il) { hot.resize(il + 1, { nullptr, nullptr, nullptr }); }
        hot[il] = t;
    }
    std::fclose(f);
    if (keep < 0 || (size_t) keep >= bank.size()) {
        LLAMA_LOG_INFO("[moe-bank] keep %ld: the bank holds %zu experts, all kept\n", keep, bank.size());
        return;
    }
    std::stable_sort(bank.begin(), bank.end(), [](const bank_expert & a, const bank_expert & b) {
        return a.rank != b.rank ? a.rank < b.rank : a.layer != b.layer ? a.layer < b.layer : a.slot < b.slot;
    });
    std::vector<int64_t> n_keep(hot.size(), 0), max_slot(hot.size(), -1);
    for (long i = 0; i < keep; ++i) {
        n_keep[bank[i].layer]++;
        max_slot[bank[i].layer] = std::max<int64_t>(max_slot[bank[i].layer], bank[i].slot);
    }
    int not_prefix = 0, n_layers = 0;
    int64_t lo = INT64_MAX, hi = 0;
    size_t skipped = 0;
    for (size_t il = 0; il < hot.size(); ++il) {
        if (!hot[il][0]) { continue; }
        not_prefix += max_slot[il] + 1 != n_keep[il];
        // a bank tensor keeps at least one slot; a bank under 2 x n_expert_used runs on the regular tensors (llama-graph.cpp)
        const int64_t n = std::max<int64_t>(n_keep[il], 1);
        for (ggml_tensor * t : hot[il]) {
            skipped += (size_t) (t->ne[2] - n)*t->nb[2];
            t->ne[2] = n;
            t->nb[3] = t->nb[2]*n;
        }
        lo = std::min(lo, n_keep[il]);
        hi = std::max(hi, n_keep[il]);
        n_layers++;
    }
    LLAMA_LOG_INFO("[moe-bank] keep %ld of %zu bank experts by %s: %d layers, %" PRId64 "..%" PRId64 " per layer, %.1f MiB not loaded\n",
            keep, bank.size(), rank_path, n_layers, lo, hi, skipped/1048576.0);
    if (not_prefix) {
        LLAMA_LOG_WARN("[moe-bank] keep: in %d layers the bank slot order differs from the ranking; the first slots are kept\n", not_prefix);
    }
}

// AIPFAST route 2: GGML_MOE_CPU_SPLIT_HOST_GGUF names files whose 3XS expert tensors the CPU uses for host misses of
// the AI+ layers a patch made (ggml-cuda moe-cpu-split). They must be the base model this patch overlays, or the host
// computes from wrong weights with no error. Checks, failing loud: a file with general.architecture has the base's
// architecture, block_count and expert_count (a file without it must be a gguf split); every retyped expert tensor is
// in one of the files with the base's type and size; per file that serves tensors, sampled tensors (first/middle/last
// AI+ layer gate + down) equal the base's bytes in three 64 KiB windows.
template <typename WMap>
static void host_gguf_check(const char * list, const std::vector<std::string> & base_paths, const WMap & wmap) {
    struct gfile { std::string path; gguf_context_ptr g; int n_used = 0, n_compared = 0; std::string first; };
    const auto open_list = [](const std::vector<std::string> & paths) {
        std::vector<gfile> out;
        for (const auto & p : paths) {
            gguf_init_params ip = { /*.no_alloc = */ true, /*.ctx = */ nullptr };
            gguf_context_ptr g { gguf_init_from_file(p.c_str(), ip) };
            if (!g) { throw std::runtime_error(format("GGML_MOE_CPU_SPLIT_HOST_GGUF: cannot read %s as GGUF", p.c_str())); }
            out.push_back({ p, std::move(g), 0, 0, {} });
        }
        return out;
    };
    std::vector<std::string> hpaths;
    {
        std::stringstream ss(list);
        for (std::string p; std::getline(ss, p, ',');) { if (!p.empty()) { hpaths.push_back(p); } }
    }
    std::vector<gfile> hf = open_list(hpaths), bf = open_list(base_paths);
    const std::string & base0 = base_paths.front();
    const auto kv_str = [](const gguf_context * g, const std::string & key) -> std::string {
        const int64_t id = gguf_find_key(g, key.c_str());
        if (id < 0) { return "(missing)"; }
        switch (gguf_get_kv_type(g, id)) {
            case GGUF_TYPE_STRING: return gguf_get_val_str(g, id);
            case GGUF_TYPE_UINT32: return std::to_string(gguf_get_val_u32(g, id));
            case GGUF_TYPE_INT32:  return std::to_string(gguf_get_val_i32(g, id));
            case GGUF_TYPE_UINT64: return std::to_string(gguf_get_val_u64(g, id));
            case GGUF_TYPE_UINT16: return std::to_string(gguf_get_val_u16(g, id));
            default:               return "(other type)";
        }
    };
    const gguf_context * bmeta = bf.front().g.get();
    const std::string arch = kv_str(bmeta, "general.architecture");
    for (const auto & f : hf) {
        if (gguf_find_key(f.g.get(), "general.architecture") < 0) {
            if (gguf_find_key(f.g.get(), "split.no") < 0) {
                throw std::runtime_error(format("GGML_MOE_CPU_SPLIT_HOST_GGUF: %s has no general.architecture and is not a gguf split",
                        f.path.c_str()));
            }
            continue;
        }
        for (const std::string & key : { std::string("general.architecture"), arch + ".block_count", arch + ".expert_count" }) {
            const std::string x = kv_str(bmeta, key), y = kv_str(f.g.get(), key);
            if (x != y) {
                throw std::runtime_error(format("GGML_MOE_CPU_SPLIT_HOST_GGUF: %s is not the base model %s: %s = %s vs %s",
                        f.path.c_str(), base0.c_str(), key.c_str(), y.c_str(), x.c_str()));
            }
        }
    }
    // retyped (AI+) routed-expert tensors in layer order
    std::vector<std::string> names;
    std::vector<int> layers;
    for (int il = 0; il < 1024; ++il) {
        for (const char * kind : { "gate", "up", "down" }) {
            const std::string n = format("blk.%d.ffn_%s_exps.weight", il, kind);
            auto it = wmap.find(n);
            if (it != wmap.end() && ggml_ai4_is_unit(it->second.tensor->type)) {
                names.push_back(n);
                if (layers.empty() || layers.back() != il) { layers.push_back(il); }
            }
        }
    }
    if (names.empty()) { return; }
    const int sample[3] = { layers.front(), layers[layers.size()/2], layers.back() };
    const auto compare = [](gfile & f, int64_t hid, const gfile & b, int64_t bid, const std::string & n) {
        const size_t bsz = gguf_get_tensor_size(b.g.get(), bid);
        const size_t boff = gguf_get_data_offset(b.g.get()) + gguf_get_tensor_offset(b.g.get(), bid);
        const size_t hoff = gguf_get_data_offset(f.g.get()) + gguf_get_tensor_offset(f.g.get(), hid);
        const size_t win = std::min<size_t>(65536, bsz);
        std::ifstream bs(b.path, std::ios::binary), hs(f.path, std::ios::binary);
        std::vector<char> x(win), y(win);
        for (size_t at : { (size_t) 0, (bsz - win)/2, bsz - win }) {
            bs.seekg((std::streamoff) (boff + at));
            hs.seekg((std::streamoff) (hoff + at));
            bs.read(x.data(), (std::streamsize) win);
            hs.read(y.data(), (std::streamsize) win);
            if (!bs || !hs || memcmp(x.data(), y.data(), win) != 0) {
                throw std::runtime_error(format("GGML_MOE_CPU_SPLIT_HOST_GGUF: %s bytes in %s differ from the base %s (offset %zu); "
                        "not the same model", n.c_str(), f.path.c_str(), b.path.c_str(), at));
            }
        }
        ++f.n_compared;
    };
    std::vector<std::string> missing;
    for (const auto & n : names) {
        gfile * f = nullptr;
        int64_t hid = -1;
        for (auto & c : hf) { hid = gguf_find_tensor(c.g.get(), n.c_str()); if (hid >= 0) { f = &c; break; } }
        const gfile * b = nullptr;
        int64_t bid = -1;
        for (const auto & c : bf) { bid = gguf_find_tensor(c.g.get(), n.c_str()); if (bid >= 0) { b = &c; break; } }
        if (!f || !b) { missing.push_back(n); continue; }
        ++f->n_used;
        const ggml_type ht = gguf_get_tensor_type(f->g.get(), hid), bt = gguf_get_tensor_type(b->g.get(), bid);
        const size_t bsz = gguf_get_tensor_size(b->g.get(), bid), hsz = gguf_get_tensor_size(f->g.get(), hid);
        if (ggml_ai4_is_unit(ht) || ht != bt || bsz != hsz) {
            throw std::runtime_error(format("GGML_MOE_CPU_SPLIT_HOST_GGUF: %s in %s is %s (%zu bytes), base %s has %s (%zu bytes)",
                    n.c_str(), f->path.c_str(), ggml_type_name(ht), hsz, b->path.c_str(), ggml_type_name(bt), bsz));
        }
        if (f->first.empty()) { f->first = n; }
        const int l = atoi(n.c_str() + 4);
        if ((l != sample[0] && l != sample[1] && l != sample[2]) || n.find("_up_") != std::string::npos) { continue; }
        compare(*f, hid, *b, bid, n);
    }
    if (!missing.empty()) {
        throw std::runtime_error(format("GGML_MOE_CPU_SPLIT_HOST_GGUF: %zu of %zu AI+ expert tensors are missing from the listed "
                "files or the base (first: %s)", missing.size(), names.size(), missing.front().c_str()));
    }
    int n_compared = 0;
    for (auto & f : hf) {
        if (f.n_used > 0 && f.n_compared == 0) {
            // a file serving tensors none of which fell on a sampled layer: compare its first served tensor
            for (const auto & b : bf) {
                const int64_t bid = gguf_find_tensor(b.g.get(), f.first.c_str());
                if (bid >= 0) { compare(f, gguf_find_tensor(f.g.get(), f.first.c_str()), b, bid, f.first); break; }
            }
        }
        n_compared += f.n_compared;
    }
    LLAMA_LOG_WARN("%s: host 3XS source check passed: %zu AI+ expert tensors found in %zu file(s), %d byte-compared with the base\n",
            __func__, names.size(), hf.size(), n_compared);
}

llama_model_loader::llama_model_loader(
        struct gguf_context * meta,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const llama_model_tensor_source * tensor_source,
        const std::string & fname,
        std::vector<std::string> & splits,
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p,
        uint8_t compact_draft_moe_mode)
        : metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud),
          tensor_source(tensor_source) {
    int trace = 0;
    if (getenv("LLAMA_TRACE")) {
        trace = atoi(getenv("LLAMA_TRACE"));
    }

    if (param_overrides_p != nullptr) {
        for (const struct llama_model_kv_override * p = param_overrides_p; p->key[0] != 0; p++) {
            kv_overrides.insert({std::string(p->key), *p});
        }
    }

    tensor_buft_overrides = param_tensor_buft_overrides_p;

    this->use_mmap      = load_mode == LLAMA_LOAD_MODE_MMAP || load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK || load_mode == LLAMA_LOAD_MODE_AUTO;
    this->use_direct_io = load_mode == LLAMA_LOAD_MODE_DIRECT_IO;

    int64_t n_type_remapped = 0;

    if (!fname.empty()) {
        // Load the main GGUF
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            llama_gguf_explain_load_failure(fname.c_str());
            throw std::runtime_error(format("%s: failed to load model from %s", __func__, fname.c_str()));
        }
        // [FP8-GUARD] before any tensor size or offset is used
        llama_gguf_check_type_ids(metadata);
        n_type_remapped += gguf_get_n_type_remapped(metadata);

        if (const char * error = llama_ait_format_error(metadata)) { throw std::runtime_error(error); }
        llama_gguf_refuse_fitq(metadata, fname.c_str());
        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
        d1_paths.resize(files.size()); d1_paths.back() = fname;
        contexts.emplace_back(ctx);

        // Save tensors data offset of the main file.
        // For subsidiary files, `meta` tensor data offset must not be used,
        // so we build a unified tensors index for weights.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
        auto paths = splits;
        uint16_t n_split = 0;
        size_t n_backbone = 1;
        const std::string kv_split_no = llm_kv(LLM_KV_SPLIT_NO);
        get_key(llm_kv(LLM_KV_SPLIT_COUNT), n_split, false);

        if (n_split > 1) {
            uint16_t idx = 0;
            get_key(kv_split_no, idx);
            if (idx != 0) {
                throw std::runtime_error(format("illegal split file idx: %d (file: %s), model must be loaded with the first split", idx, fname.c_str()));
            }

            std::vector<char> prefix(fname.size() + 1, 0);
            if (paths.empty() || llama_split_prefix(prefix.data(), prefix.size(), fname.c_str(), idx, n_split)) {
                auto backbone = llama_get_list_splits(fname, idx, n_split);
                auto file_name = [](const std::string & path) {
                    return path.substr(path.find_last_of("/\\") + 1);
                };
                std::vector<std::string> extras;
                for (const auto & path : paths) {
                    auto it = std::find_if(backbone.begin(), backbone.end(), [&](const std::string & b) {
                        return file_name(b) == file_name(path);
                    });
                    if (it != backbone.end()) {
                        *it = path; // given path wins, splits can be in different dirs
                    } else {
                        extras.push_back(path);
                    }
                }
                paths = std::move(backbone);
                paths.insert(paths.end(), extras.begin(), extras.end());
            } else if (paths.size() != n_split) {
                throw std::runtime_error(format("invalid split count, given: %zu splits, but expected %d", paths.size(), n_split));
            }
            n_backbone = n_split;
        } else if (paths.empty()) {
            paths.push_back(fname);
        }

        if (paths.size() > UINT16_MAX) {
            throw std::runtime_error("too many model files");
        }
        const bool has_extras = paths.size() > n_backbone;

        // special case for PLE-only GGUFs: no need to follow the exact split numbering (allow flexibility)
        // ref: https://github.com/ggml-org/llama.cpp/pull/31185
        auto is_ple_only = [](const gguf_context * ctx) {
            return gguf_get_n_tensors(ctx) == 1 && std::strcmp(gguf_get_tensor_name(ctx, 0), "per_layer_token_embd.weight") == 0;
        };
        bool skip_shard_order_validation = false;
        for (size_t idx = n_backbone; idx < paths.size(); idx++) {
            struct gguf_init_params probe_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ nullptr,
            };
            gguf_context_ptr probe { gguf_init_from_file(paths[idx].c_str(), probe_params) };
            skip_shard_order_validation |= probe && is_ple_only(probe.get());
        }

        size_t n_skipped = 0;
        size_t n_backbone_files = 1;
        int n_backbone_tensors = gguf_get_n_tensors(metadata);
        for (size_t idx = 1; idx < paths.size(); idx++) {
            const char * fname_split = paths[idx].c_str();
            if (skip_shard_order_validation && idx < n_backbone) {
                FILE * f = ggml_fopen(fname_split, "rb");
                if (f == nullptr) {
                    LLAMA_LOG_INFO("%s: GGUF split %s not found, assuming it only holds the per-layer embedding table\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                fclose(f);
            }
            ctx = nullptr; // still owned by contexts, not set by gguf on failure
            struct gguf_init_params split_params = {
                /*.no_alloc = */ true,
                /*.ctx      = */ &ctx,
            };
            gguf_context_ptr ctx_gguf { gguf_init_from_file(fname_split, split_params) };
            ggml_context_ptr ctx_ptr(ctx);
            if (!ctx_gguf) {
                llama_gguf_explain_load_failure(fname_split);
                throw std::runtime_error(format("%s: failed to load GGUF split from %s", __func__, fname_split));
            }
            llama_gguf_check_type_ids(ctx_gguf.get());

            if (const char * error = llama_ait_format_error(ctx_gguf.get())) { throw std::runtime_error(error); }
            llama_gguf_refuse_fitq(ctx_gguf.get(), fname_split);

            bool allow_override_tensor = false;
            if (idx < n_backbone) {
                const int kid = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str());
                if (kid < 0) {
                    throw std::runtime_error(format("missing key %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_UINT16) {
                    throw std::runtime_error(format("invalid type for %s in GGUF split %s", kv_split_no.c_str(), fname_split));
                }
                const uint16_t idx_gguf = gguf_get_val_u16(ctx_gguf.get(), kid);
                if (idx_gguf != idx) {
                    throw std::runtime_error(format("invalid split file idx: %d (file: %s), expected %zu", idx_gguf, fname_split, idx));
                }
                if (skip_shard_order_validation && is_ple_only(ctx_gguf.get())) {
                    LLAMA_LOG_INFO("%s: skipping GGUF split %s, per-layer embedding table given separately\n", __func__, fname_split);
                    n_skipped++;
                    continue;
                }
                n_backbone_tensors += gguf_get_n_tensors(ctx_gguf.get());
            } else {
                // an external PLE table replaces the one in the model, if any
                allow_override_tensor = is_ple_only(ctx_gguf.get());
                const bool numbered = gguf_find_key(ctx_gguf.get(), kv_split_no.c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_COUNT).c_str()) >= 0 ||
                    gguf_find_key(ctx_gguf.get(), llm_kv(LLM_KV_SPLIT_TENSORS_COUNT).c_str()) >= 0;
                LLAMA_LOG_INFO("%s: appended extra GGUF shard %s%s\n", __func__, fname_split,
                    numbered ? " (declared split numbering ignored)" : "");
            }

            n_type_remapped += gguf_get_n_type_remapped(ctx_gguf.get());
            files.emplace_back(new llama_file(fname_split, "rb", use_direct_io));
            d1_paths.resize(files.size()); d1_paths.back() = fname_split;
            contexts.emplace_back(std::move(ctx_ptr));
            if (idx < n_backbone) {
                n_backbone_files = files.size();
            }

            // skipped splits are not in files, so idx != file index
            const uint16_t file_idx = files.size() - 1;
            for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
                const std::string tensor_name = cur->name;
                auto it = weights_map.find(tensor_name);
                if (it != weights_map.end()) {
                    // only override tensors of the model, not of another extra shard
                    if (!allow_override_tensor || it->second.idx >= n_backbone_files) {
                        throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
                    }
                    LLAMA_LOG_INFO("%s: tensor '%s' overridden by %s\n", __func__, tensor_name.c_str(), fname_split);
                    n_elements -= ggml_nelements(it->second.tensor);
                    n_bytes    -= ggml_nbytes(it->second.tensor);
                    weights_map.erase(it);
                }
                n_elements += ggml_nelements(cur);
                n_bytes    += ggml_nbytes(cur);
                weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), file_idx, ctx_gguf.get(), cur));
            }
        }

        if (n_skipped > 0) {
            // the external table can only replace one tensor of the numbered set
            int declared_tensors = 0;
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors);
            if (n_skipped != 1 || n_backbone_tensors + 1 != declared_tensors) {
                throw std::runtime_error(format("incomplete model: %zu split(s) skipped, %d of %d tensors found in the split files", n_skipped, n_backbone_tensors, declared_tensors));
            }
        }
        if (n_split > 1 || has_extras) {
            int declared_tensors = gguf_get_n_tensors(metadata);
            get_key(llm_kv(LLM_KV_SPLIT_TENSORS_COUNT), declared_tensors, n_split > 1 && !has_extras);
            if (declared_tensors != (int) weights_map.size()) {
                if (n_split > 1 && !has_extras) {
                    throw std::runtime_error(format("corrupted model: %d tensors expected but %zu found", declared_tensors, weights_map.size()));
                }
                LLAMA_LOG_INFO("%s: using %zu registered tensors instead of %d declared tensors\n", __func__, weights_map.size(), declared_tensors);
            }
        }
        if (files.size() > 1) {
            LLAMA_LOG_INFO("%s: additional %zu GGUFs metadata loaded.\n", __func__, files.size() - 1);
        }
    } else if (file != nullptr) {
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };

        metadata_ptr.reset(gguf_init_from_file_ptr(file, params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from file pointer", __func__));
        }
        llama_gguf_check_type_ids(metadata);
        n_type_remapped += gguf_get_n_type_remapped(metadata);

        // mmap places tensors at their file offsets, so an embedded GGUF must be aligned in the file too
        const size_t tensor_align = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        if (use_mmap && gguf_get_data_offset(metadata) % tensor_align != 0) {
            throw std::runtime_error(format("%s: GGUF data section at file offset %zu is not %zu byte aligned, cannot mmap",
                __func__, gguf_get_data_offset(metadata), tensor_align));
        }

        if (const char * error = llama_ait_format_error(metadata)) { throw std::runtime_error(error); }
        llama_gguf_refuse_fitq(metadata);
        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        files.emplace_back(new llama_file(file));
        contexts.emplace_back(ctx);

        // Save tensors data offset info of the main file.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // make sure there is no duplicated tensor names
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
    } else {
        if (const char * error = llama_ait_format_error(metadata)) { throw std::runtime_error(error); }
        llama_gguf_refuse_fitq(metadata);
        n_type_remapped += gguf_get_n_type_remapped(metadata);
        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));
    }

    // LLAMA_MODEL_OVERLAY=FILE.gguf: one more GGUF whose tensors are added to the model (an always-on expert bank next
    // to unchanged model files). Its metadata is not merged except for its own AIT format check; a tensor that the
    // model files already hold is an error.
    if (const char * ov = getenv("LLAMA_MODEL_OVERLAY"); ov && ov[0] && !fname.empty()) {
        struct ggml_context * ctx = NULL;
        struct gguf_init_params ov_params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };
        gguf_context_ptr ctx_gguf { gguf_init_from_file(ov, ov_params) };
        if (!ctx_gguf) {
            llama_gguf_explain_load_failure(ov);
            throw std::runtime_error(format("%s: failed to load overlay GGUF %s", __func__, ov));
        }
        llama_gguf_check_type_ids(ctx_gguf.get());
        if (const char * error = llama_ait_format_error(ctx_gguf.get())) { throw std::runtime_error(error); }
        // the overlay belongs to a model that holds the regular expert tensor of every bank tensor; any other model loaded
        // in the same process (an MTP drafter, a draft model) does not take it
        bool belongs = true;
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur && belongs; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string base = cur->name;
            const size_t pos = base.find("_exps_hot.");
            if (pos != std::string::npos) {
                base.replace(pos, strlen("_exps_hot."), "_exps.");
                belongs = weights_map.find(base) != weights_map.end();
            }
        }
        if (!belongs) {
            LLAMA_LOG_INFO("%s: overlay %s does not belong to this model (no matching expert tensors), not loaded\n", __func__, ov);
            ggml_free(ctx);
        } else {
        if (files.size() >= UINT16_MAX) {
            throw std::runtime_error("too many model files for an overlay");
        }
        const uint16_t idx = (uint16_t) files.size();
        overlay_idx = idx;
        // LLAMA_MODEL_OVERLAY_DIRECT=1 opts in to O_DIRECT overlay reads (UNSAFE on the home PC, rental only); the
        // reads then go through a plain malloc bounce buffer, never straight into pinned or registered memory
        bool overlay_direct = false;
#ifdef __linux__
        const char * direct = getenv("LLAMA_MODEL_OVERLAY_DIRECT");
        overlay_direct = direct && atoi(direct) != 0;
#endif
        files.emplace_back(new llama_file(ov, "rb", overlay_direct));
        if (files.back()->has_direct_io()) {
            LLAMA_LOG_INFO("%s: [moe-bank] overlay direct reads enabled; weights bypass the page cache\n", __func__);
        }
        contexts.emplace_back(ctx);
        if (const char * keep = getenv("LLAMA_MOE_BANK_KEEP"); keep && *keep) {
            overlay_bank_keep(ctx, ctx_gguf.get(), ov, atol(keep));
        }
        int n_added = 0;
        size_t added_bytes = 0;
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("overlay %s: tensor '%s' is already in the model", ov, ggml_get_name(cur)));
            }
            n_elements  += ggml_nelements(cur);
            n_bytes     += ggml_nbytes(cur);
            added_bytes += ggml_nbytes(cur);
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), idx, ctx_gguf.get(), cur));
            ++n_added;
        }
        LLAMA_LOG_INFO("%s: overlay %s: %d tensors, %.2f GiB\n", __func__, ov, n_added, added_bytes/1073741824.0);
        }
    }

    // fork (LOOPQFN): LLAMA_LOOP_ADAPTER=FILE.gguf: a looped-core adapter (convert_loop_adapter_qwen4exp.py) next to an
    // unchanged base. Its tensors are added like an overlay's and its <arch>.loop.* keys are merged into this file's
    // metadata, which turns the loop on. It belongs to a model of its architecture that holds the core start layer's
    // router; any other model in the process (an MTP drafter, a draft model) does not take it.
    // Looped Qwen3.8 Flash-Next loop support ported from alesha-pro's looped-qwen4exp work (MIT), adapter: https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next. Loop design: Jason Titus.
    if (const char * la = getenv("LLAMA_LOOP_ADAPTER"); la && la[0] && !fname.empty()) {
        struct ggml_context * ctx = NULL;
        struct gguf_init_params la_params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx,
        };
        gguf_context_ptr ctx_gguf { gguf_init_from_file(la, la_params) };
        if (!ctx_gguf) {
            llama_gguf_explain_load_failure(la);
            throw std::runtime_error(format("%s: failed to load loop adapter GGUF %s", __func__, la));
        }
        llama_gguf_check_type_ids(ctx_gguf.get());
        const int64_t k_arch  = gguf_find_key(ctx_gguf.get(), "general.architecture");
        const std::string pfx = arch_name + ".loop.";
        const int64_t k_start = gguf_find_key(ctx_gguf.get(), (pfx + "start").c_str());
        const bool belongs = k_arch >= 0 && gguf_get_kv_type(ctx_gguf.get(), k_arch) == GGUF_TYPE_STRING &&
                arch_name == gguf_get_val_str(ctx_gguf.get(), k_arch) && k_start >= 0 &&
                gguf_get_kv_type(ctx_gguf.get(), k_start) == GGUF_TYPE_UINT32 &&
                weights_map.count(format("blk.%u.ffn_gate_inp.weight", gguf_get_val_u32(ctx_gguf.get(), k_start)));
        if (!belongs) {
            LLAMA_LOG_INFO("%s: loop adapter %s does not belong to this model, not loaded\n", __func__, la);
            ggml_free(ctx);
        } else {
            for (int64_t i = 0; i < gguf_get_n_kv(ctx_gguf.get()); ++i) {
                const char * key = gguf_get_key(ctx_gguf.get(), i);
                if (strncmp(key, pfx.c_str(), pfx.size()) != 0) {
                    continue;
                }
                if (gguf_find_key(metadata, key) >= 0) {
                    throw std::runtime_error(format("loop adapter %s: the model already has key %s", la, key));
                }
                switch (gguf_get_kv_type(ctx_gguf.get(), i)) {
                    case GGUF_TYPE_UINT32: gguf_set_val_u32 (metadata, key, gguf_get_val_u32 (ctx_gguf.get(), i)); break;
                    case GGUF_TYPE_FLOAT32: gguf_set_val_f32(metadata, key, gguf_get_val_f32 (ctx_gguf.get(), i)); break;
                    case GGUF_TYPE_BOOL:   gguf_set_val_bool(metadata, key, gguf_get_val_bool(ctx_gguf.get(), i)); break;
                    case GGUF_TYPE_STRING: gguf_set_val_str (metadata, key, gguf_get_val_str (ctx_gguf.get(), i)); break;
                    default: throw std::runtime_error(format("loop adapter %s: key %s has an unsupported type", la, key));
                }
            }
            if (files.size() >= UINT16_MAX) {
                throw std::runtime_error("too many model files for a loop adapter");
            }
            const uint16_t idx = (uint16_t) files.size();
            files.emplace_back(new llama_file(la, "rb"));
            contexts.emplace_back(ctx);
            size_t added_bytes = 0;
            for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
                if (weights_map.find(cur->name) != weights_map.end()) {
                    throw std::runtime_error(format("loop adapter %s: tensor '%s' is already in the model", la, cur->name));
                }
                n_elements  += ggml_nelements(cur);
                n_bytes     += ggml_nbytes(cur);
                added_bytes += ggml_nbytes(cur);
                weights_map.emplace(cur->name, llama_tensor_weight(files.back().get(), idx, ctx_gguf.get(), cur));
            }
            LLAMA_LOG_WARN("%s: loop adapter %s: %d tensors, %.1f MiB\n", __func__, la,
                    (int) gguf_get_n_tensors(ctx_gguf.get()), added_bytes/1048576.0);
        }
    }

    // [D1] LLAMA_D1_HEAD: fingerprint the base output.weight before an overlay patch replaces it (2 x 1 MiB read)
    if (const char * d1p = getenv("LLAMA_D1_HEAD"); d1p && d1p[0] && !no_alloc) {
        auto it = weights_map.find("output.weight");
        if (it != weights_map.end() && it->second.idx < d1_paths.size() && !d1_paths[it->second.idx].empty()) {
            if (!llama_d1_src_from_file(d1_paths[it->second.idx], it->second.offs, ggml_nbytes(it->second.tensor),
                                        (int) it->second.tensor->type, d1_src)) {
                LLAMA_LOG_WARN("%s: d1: cannot read the base output.weight for its fingerprint\n", __func__);
            }
        }
    }

    // LLAMA_MODEL_OVERLAY_PATCH=A.gguf[,B.gguf...]: tensors that replace same-named, same-shape model or overlay
    // tensors (a re-encode of part of a bank, or re-encoded attention weights, without a full copy of either);
    // every patch tensor must replace one tensor. Without LLAMA_MODEL_OVERLAY the patch applies to the base model files; a
    // model that holds none of its tensors (an MTP drafter in the same process) skips it.
    const char * ov_env = getenv("LLAMA_MODEL_OVERLAY");
    const bool patch_base = !(ov_env && ov_env[0]);
    int n_retyped = 0;
    if (const char * pfs = getenv("LLAMA_MODEL_OVERLAY_PATCH"); pfs && pfs[0] && !fname.empty() && (patch_base || overlay_idx >= 0)) {
        std::stringstream pss(pfs);
        for (std::string pfn; std::getline(pss, pfn, ',');) {
        if (pfn.empty()) { continue; }
        const char * pf = pfn.c_str();
        struct ggml_context * pctx = NULL;
        struct gguf_init_params p_params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &pctx,
        };
        gguf_context_ptr p_gguf { gguf_init_from_file(pf, p_params) };
        if (!p_gguf) {
            llama_gguf_explain_load_failure(pf);
            throw std::runtime_error(format("%s: failed to load overlay patch GGUF %s", __func__, pf));
        }
        llama_gguf_check_type_ids(p_gguf.get());
        if (const char * error = llama_ait_format_error(p_gguf.get())) { throw std::runtime_error(error); }
        if (patch_base) {
            ggml_tensor * first = ggml_get_first_tensor(pctx);
            if (!first || weights_map.find(first->name) == weights_map.end()) {
                LLAMA_LOG_INFO("%s: overlay patch %s does not belong to this model, not loaded\n", __func__, pf);
                ggml_free(pctx);
                continue;
            }
        }
        if (files.size() >= UINT16_MAX) {
            throw std::runtime_error("too many model files for an overlay patch");
        }
        const uint16_t pidx = (uint16_t) files.size();
        files.emplace_back(new llama_file(pf, "rb"));
        contexts.emplace_back(pctx);
        int n_patched = 0;
        for (ggml_tensor * cur = ggml_get_first_tensor(pctx); cur; cur = ggml_get_next_tensor(pctx, cur)) {
            auto it = weights_map.find(cur->name);
            // LLAMA_MOE_BANK_KEEP shrank the bank tensors to their kept slot prefix: a full-size patch of a bank tensor
            // holds the same slots in the same order, so it is read up to that prefix
            if (it != weights_map.end() && strstr(cur->name, "_exps_hot.") && cur->ne[3] == 1 && it->second.tensor->ne[3] == 1 &&
                    cur->ne[0] == it->second.tensor->ne[0] && cur->ne[1] == it->second.tensor->ne[1] &&
                    cur->ne[2] > it->second.tensor->ne[2]) {
                cur->ne[2] = it->second.tensor->ne[2];
                cur->nb[3] = cur->nb[2]*cur->ne[2];
            }
            if (it == weights_map.end() || !ggml_are_same_shape(it->second.tensor, cur)) {
                throw std::runtime_error(format("overlay patch %s: tensor '%s' does not replace a tensor of the same shape",
                        pf, ggml_get_name(cur)));
            }
            if (it->second.tensor->type != cur->type && strstr(cur->name, "_exps.weight")) {
                ++n_retyped;   // a routed-expert base tensor in another type (all-AI+ experts: the cache takes this type)
            }
            n_bytes += ggml_nbytes(cur) - ggml_nbytes(it->second.tensor);
            it->second = llama_tensor_weight(files.back().get(), pidx, p_gguf.get(), cur);
            ++n_patched;
        }
        LLAMA_LOG_INFO("%s: overlay patch %s: %d tensors replaced\n", __func__, pf, n_patched);
        }
    }
    if (n_retyped > 0) {
        // the paired gate/up cache path reads both projections with one type: refuse a patch that splits them
        int n_ai_layers = 0;
        for (int il = 0; il < 1024; ++il) {
            auto g = weights_map.find(format("blk.%d.ffn_gate_exps.weight", il));
            auto u = weights_map.find(format("blk.%d.ffn_up_exps.weight", il));
            auto d = weights_map.find(format("blk.%d.ffn_down_exps.weight", il));
            if (g == weights_map.end() || u == weights_map.end() || d == weights_map.end()) { continue; }
            const ggml_type tg = g->second.tensor->type, tu = u->second.tensor->type, td = d->second.tensor->type;
            if (tg != tu && (ggml_ai4_is_unit(tg) || ggml_ai4_is_unit(tu))) {
                throw std::runtime_error(format("overlay patch: layer %d gate/up types differ (%s vs %s); AI+ expert patches "
                        "must give gate and up one type", il, ggml_type_name(tg), ggml_type_name(tu)));
            }
            if (ggml_ai4_is_unit(tg) || ggml_ai4_is_unit(td)) {
                ++n_ai_layers;
                LLAMA_LOG_INFO("%s: AI+ experts: layer %d gate/up %s down %s\n", __func__, il, ggml_type_name(tg), ggml_type_name(td));
            }
        }
        // WARN, not INFO: llama-server logs hide libllama INFO lines and a smoke must be able to see this
        LLAMA_LOG_WARN("%s: overlay patch retyped %d routed-expert tensors; %d layers hold AI+ experts in the base tensors\n",
                __func__, n_retyped, n_ai_layers);
        if (const char * hg = getenv("GGML_MOE_CPU_SPLIT_HOST_GGUF"); hg && hg[0]) {
            host_gguf_check(hg, splits.empty() ? std::vector<std::string>{ fname } : splits, weights_map);
        }
    }

    // [FP8-GUARD] whole-model part: general.file_type against the tensor types of every file
    {
        std::vector<std::pair<std::string, ggml_type>> all_types;
        all_types.reserve(weights_map.size());
        for (const auto & it : weights_map) {
            all_types.emplace_back(it.first, it.second.tensor->type);
        }
        int32_t file_type = llama_gguf_file_type(metadata);
        if (n_type_remapped > 0) {
            file_type = llama_file_type_from_upstream(file_type);
        }
        llama_model_loader_check_type_ids(all_types, file_type);
    }

    n_kv      = gguf_get_n_kv(metadata);
    n_tensors = weights_map.size();
    if (tensor_source != nullptr) {
        const size_t hint = tensor_source->tensor_capacity_hint();
        if (hint > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("tensor source capacity exceeds runtime limits");
        }
        tensor_capacity = static_cast<int>(hint);
    } else {
        tensor_capacity = n_tensors;
    }

    fver = (enum llama_fver) gguf_get_version(metadata);

    LLAMA_LOG_INFO("%s: loaded meta data with %d key-value pairs and %d tensors from %s (version %s)\n",
            __func__, n_kv, n_tensors, fname.empty() ? "(file*)" : fname.c_str(), llama_file_version_name(fver));

    // determine file type based on the number of tensors for each quantization and print meta data
    // TODO: make optional
    {
        std::map<enum ggml_type, uint32_t> n_type;

        uint32_t n_type_max = 0;
        enum ggml_type type_max = GGML_TYPE_F32;

        for (const auto & it : weights_map) {
            const llama_tensor_weight & w = it.second;
            const ggml_tensor * tensor = w.tensor;

            enum ggml_type type = tensor->type;

            n_type[type]++;

            if (n_type_max < n_type[type]) {
                n_type_max = n_type[type];
                type_max   = type;
            }

            if (trace > 0) {
                const uint16_t sid = w.idx;
                LLAMA_LOG_INFO("%s: - tensor split %2d: %32s %-8s [ %s ] %8.2f MiB\n", __func__,
                        sid, ggml_get_name(tensor), ggml_type_name(type), llama_format_tensor_shape(tensor).c_str(),
                        ggml_nbytes(tensor)/1024.0f/1024.0f);
            }
        }

        switch (type_max) {
            case GGML_TYPE_F32:     ftype = LLAMA_FTYPE_ALL_F32;        break;
            case GGML_TYPE_F16:     ftype = LLAMA_FTYPE_MOSTLY_F16;     break;
            case GGML_TYPE_BF16:    ftype = LLAMA_FTYPE_MOSTLY_BF16;    break;
            case GGML_TYPE_Q4_0:    ftype = LLAMA_FTYPE_MOSTLY_Q4_0;    break;
            case GGML_TYPE_Q4_1:    ftype = LLAMA_FTYPE_MOSTLY_Q4_1;    break;
            case GGML_TYPE_Q5_0:    ftype = LLAMA_FTYPE_MOSTLY_Q5_0;    break;
            case GGML_TYPE_Q5_1:    ftype = LLAMA_FTYPE_MOSTLY_Q5_1;    break;
            case GGML_TYPE_Q8_0:    ftype = LLAMA_FTYPE_MOSTLY_Q8_0;    break;
            case GGML_TYPE_Q8_CR:   ftype = LLAMA_FTYPE_MOSTLY_Q8_CR;   break;
            case GGML_TYPE_Q5_CR:   ftype = LLAMA_FTYPE_MOSTLY_Q5_CR;   break;
            case GGML_TYPE_Q6_CR:   ftype = LLAMA_FTYPE_MOSTLY_Q6_CR;   break;
            case GGML_TYPE_AIT5_U:
            case GGML_TYPE_AIT2_U:
            case GGML_TYPE_AIT2P_U:
            case GGML_TYPE_AIT3_U:
            case GGML_TYPE_AIT4_U:
            case GGML_TYPE_AIT2_U2:
            case GGML_TYPE_AIT3_U2:
            case GGML_TYPE_AIT4_U2:
            case GGML_TYPE_AIT2_U2_512:
            case GGML_TYPE_AIT3_U2_512:
            case GGML_TYPE_AIT4_U2_512:
            case GGML_TYPE_AIT5V_U2_512:
            case GGML_TYPE_AIT4V_U2_512:
            case GGML_TYPE_AIT2V:
            case GGML_TYPE_AIT25V:
            case GGML_TYPE_AIT3V:
            case GGML_TYPE_AIT35V:
            case GGML_TYPE_AIT175V:
            case GGML_TYPE_AIT3V2:
            case GGML_TYPE_AIT35V2:
            case GGML_TYPE_AIT25V2:
            case GGML_TYPE_AIT1V_T2B:
            case GGML_TYPE_AIF25_U2:
            case GGML_TYPE_AIF25_U2_512:
            case GGML_TYPE_AIF175_U2:
            case GGML_TYPE_AIT2:
            case GGML_TYPE_AIT3:
            case GGML_TYPE_AIT4:
            case GGML_TYPE_AIT2P:
                ftype = LLAMA_FTYPE_MOSTLY_AI4; break;
            case GGML_TYPE_AI65NL:
                ftype = LLAMA_FTYPE_MOSTLY_AI65NL; break;
            case GGML_TYPE_EXL3_2:  ftype = LLAMA_FTYPE_MOSTLY_EXL3;    break;
            case GGML_TYPE_EXL3_3:  ftype = LLAMA_FTYPE_MOSTLY_EXL3;    break;
            case GGML_TYPE_EXL3_4:  ftype = LLAMA_FTYPE_MOSTLY_EXL3;    break;
            case GGML_TYPE_EXL3_5:  ftype = LLAMA_FTYPE_MOSTLY_EXL3;    break;
            case GGML_TYPE_EXL3_6:  ftype = LLAMA_FTYPE_MOSTLY_EXL3;    break;
            case GGML_TYPE_EXL3_7:  ftype = LLAMA_FTYPE_MOSTLY_EXL3;    break;
            case GGML_TYPE_EXL3_8:  ftype = LLAMA_FTYPE_MOSTLY_EXL3;    break;
            case GGML_TYPE_Q2_K:    ftype = LLAMA_FTYPE_MOSTLY_Q2_K;    break;
            case GGML_TYPE_Q3_K:    ftype = LLAMA_FTYPE_MOSTLY_Q3_K_M;  break;
            case GGML_TYPE_Q4_K:    ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;  break;
            case GGML_TYPE_Q5_K:    ftype = LLAMA_FTYPE_MOSTLY_Q5_K_M;  break;
            case GGML_TYPE_Q6_K:    ftype = LLAMA_FTYPE_MOSTLY_Q6_K;    break;
            case GGML_TYPE_TQ1_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ1_0;   break;
            case GGML_TYPE_TQ2_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ2_0;   break;
            case GGML_TYPE_TQ3_1S:  ftype = LLAMA_FTYPE_MOSTLY_TQ3_1S;  break;
            case GGML_TYPE_TQ4_1S:  ftype = LLAMA_FTYPE_MOSTLY_TQ4_1S;  break;
            case GGML_TYPE_IQ2_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ2_XXS; break;
            case GGML_TYPE_IQ2_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_XS;  break;
            case GGML_TYPE_IQ2_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ2_S;   break;
            case GGML_TYPE_IQ3_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ3_XXS; break;
            case GGML_TYPE_IQ1_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_S;   break;
            case GGML_TYPE_IQ1_M:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_M;   break;
            case GGML_TYPE_IQ4_NL:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_NL;  break;
            case GGML_TYPE_IQ4_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_XS;  break;
            case GGML_TYPE_IQ3_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ3_S;   break;
            case GGML_TYPE_NVFP4:   ftype = LLAMA_FTYPE_MOSTLY_NVFP4;   break;
            case GGML_TYPE_Q1_0:    ftype = LLAMA_FTYPE_MOSTLY_Q1_0;    break;
            case GGML_TYPE_Q2_0:    ftype = LLAMA_FTYPE_MOSTLY_Q2_0;    break;
            case GGML_TYPE_PQ2_0:   ftype = LLAMA_FTYPE_MOSTLY_PQ2_0;   break;
            case GGML_TYPE_PTQ1_0:  ftype = LLAMA_FTYPE_MOSTLY_PTQ1_0;  break;
            case GGML_TYPE_F8_E4M3: ftype = LLAMA_FTYPE_MOSTLY_F8_E4M3; break;
            case GGML_TYPE_AI8H:    ftype = LLAMA_FTYPE_MOSTLY_AI8H;    break;
            case GGML_TYPE_S4G64:   ftype = LLAMA_FTYPE_MOSTLY_S4G64;   break;
            case GGML_TYPE_AIF25_V3:
            case GGML_TYPE_AIF25_V3_128: ftype = LLAMA_FTYPE_MOSTLY_AIF25_V3; break;
            case GGML_TYPE_AIF35_V3:
            case GGML_TYPE_AIF35_V3_128: ftype = LLAMA_FTYPE_MOSTLY_AIF35_V3; break;
            default:
                {
                    LLAMA_LOG_WARN("%s: unknown type %s\n", __func__, ggml_type_name(type_max));
                    ftype = LLAMA_FTYPE_ALL_F32;
                } break;
        }

        // this is a way to mark that we have "guessed" the file type
        ftype = (llama_ftype) (ftype | LLAMA_FTYPE_GUESSED);

        {
            uint32_t ftype_val = 0;
            if (get_key(LLM_KV_GENERAL_FILE_TYPE, ftype_val, false)) {
                ftype = (llama_ftype) ftype_val;
                if (n_type_remapped > 0) {
                    const int32_t local_ftype = llama_file_type_from_upstream((int32_t) ftype_val);
                    ftype = local_ftype < 0 ? LLAMA_FTYPE_GUESSED : (llama_ftype) local_ftype;
                }
            }
        }

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values. Note: KV overrides do not apply in this output.\n", __func__);

        for (int i = 0; i < n_kv; i++) {
            const char * name           = gguf_get_key(metadata, i);
            const enum gguf_type type   = gguf_get_kv_type(metadata, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(metadata, i)), gguf_get_arr_n(metadata, i))
                : gguf_type_name(type);

            const size_t MAX_VALUE_LEN = 40;
            std::string value          = gguf_kv_to_str(metadata, i, MAX_VALUE_LEN);
            if (value.size() > MAX_VALUE_LEN) {
                value = format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str());
            }
            replace_all(value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), value.c_str());
        }

        // print type counts
        for (auto & kv : n_type) {
            if (kv.second == 0) {
                continue;
            }

            LLAMA_LOG_INFO("%s: - type %4s: %4d tensors\n", __func__, ggml_type_name(kv.first), kv.second);
        }
    }

    if (this->use_mmap && !llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not supported on this platform\n", __func__);
        this->use_mmap = false;
    }

    this->check_tensors = check_tensors;
    this->no_alloc = no_alloc;
    this->load_mtp = load_mtp;
    this->compact_draft_moe_mode = compact_draft_moe_mode;
    if (this->load_mtp && get_arch() == LLM_ARCH_NEMOCHONK) {
        const char * skip_mtp = getenv("LLAMA_NANO_SKIP_MTP_LOAD");
        if (skip_mtp != nullptr && skip_mtp[0] != '\0') {
            std::string val(skip_mtp);
            std::transform(val.begin(), val.end(), val.begin(), [](unsigned char c) { return (char) std::tolower(c); });
            if (val != "0" && val != "false" && val != "off" && val != "no") {
                this->load_mtp = false;
                if (!this->no_alloc) {
                    LLAMA_LOG_INFO("%s: skipping built-in MTP block load for nemochonk (LLAMA_NANO_SKIP_MTP_LOAD=%s)\n",
                            __func__, skip_mtp);
                }
            }
        }
    }
    {
        uint32_t n_phys_layers = 0, n_phys_nextn = 0;
        if (get_key(LLM_KV_BLOCK_COUNT, n_phys_layers, false)) {
            get_key(LLM_KV_NEXTN_PREDICT_LAYERS, n_phys_nextn, false);
            n_phys_trunk_layers = n_phys_nextn <= n_phys_layers ? n_phys_layers - n_phys_nextn : 0;
        }
    }
    // fork: reserve host headroom before changing expert placement, including fit-only loads.
    // fork (MOE-RAM-TIER): explicit --moe-ram-mib N bypasses the full all-experts arena so experts
    // stay file-backed behind the bounded hot-expert RAM tier.
    const char * arena = getenv("LLAMA_MOE_ARENA");
    const bool ram_tier_explicit = llama_moe_ram_tier_explicit();
    if (ram_tier_explicit && !no_alloc && llama_mmap::SUPPORTED) {
        use_mmap = true;
    }
    if (!files.empty() && !ram_tier_explicit && (!arena || strcmp(arena, "off") != 0)) {
        const size_t bytes = scan_experts(false);
        const size_t available = llama_moe_arena::available_memory();
        // Owner floor is 7 GiB. RAMSAFE (opt-in): LLAMA_MOE_RAM_HEADROOM=auto scales it with host RAM (one sixth,
        // 8..16 GiB) and LLAMA_MOE_RAM_HEADROOM_MIB overrides it; with neither set it stays 7 GiB.
        const bool custom_headroom = llama_moe_arena::ram_headroom_custom();
        const size_t reserve = llama_moe_arena::ram_headroom();
        // Keep host placement and defaults when pinning is unsafe. The existing mmap
        // loader can supply the unchanged experts as reclaimable, unpinned file pages.
        use_moe_arena = bytes && llama_mmap::SUPPORTED;
        const bool can_pin = use_moe_arena && available > reserve && bytes <= available - reserve &&
            llama_moe_arena::pin_supported();
        use_mmap_before_arena = use_mmap;
        if (use_moe_arena && !no_alloc) {
            use_mmap = true; // also permits a late fallback after other startup allocations
        }
        if (!custom_headroom) {
            LLAMA_LOG_INFO("%s: expert arena %s: %.2f GiB experts, %.2f GiB available, 7 GiB startup headroom\n",
                    __func__, can_pin ? "enabled" : "unpinned mmap fallback", bytes / double(GiB), available / double(GiB));
        } else {
            LLAMA_LOG_INFO("%s: expert arena %s: %.2f GiB experts, %.2f GiB available, %.2f GiB RAM headroom (%.2f GiB RAM; LLAMA_MOE_RAM_HEADROOM / LLAMA_MOE_RAM_HEADROOM_MIB)\n",
                    __func__, can_pin ? "enabled" : "unpinned mmap fallback", bytes / double(GiB), available / double(GiB),
                    reserve / double(GiB), llama_moe_arena::total_memory() / double(GiB));
            // RAMSAFE: the in-place locked mappings behind the arena (CUDA MoE cache, at startup and on eviction) keep
            // the same headroom unless the user set theirs. Set once per process, by the first model loaded with the
            // arena not switched off; later loads (drafter) keep it. Only on the opt-in path.
            if (!getenv("GGML_MOE_DEVICE_RAM_FLOOR_MIB")) {
                const std::string mib = std::to_string(reserve >> 20);
#ifdef _WIN32
                _putenv_s("GGML_MOE_DEVICE_RAM_FLOOR_MIB", mib.c_str());
#else
                setenv("GGML_MOE_DEVICE_RAM_FLOOR_MIB", mib.c_str(), 0);
#endif
            }
        }
        if (use_moe_arena && llm_kv.arch == LLM_ARCH_QWEN4EXP && llama_arch_byname()) {
            llama_moe_arena_apply_flashnext_defaults();
        }
    }
    if (llm_kv.arch == LLM_ARCH_QWEN4EXP && llama_arch_byname()) {
        std::string pre;
        get_key("tokenizer.ggml.pre", pre, false);
        if (pre == "qwen4") {
            llama_qwen4exp_apply_runtime_defaults();
        } else {
            // Non-qwen4 Qwen4Exp models with --moe-arena off skip llama_moe_arena_apply_flashnext_defaults();
            // keep LLAMA_QSA_POOL_COMPACT enabled so long-context indexer pools stay compact unless disabled.
            const char * master = getenv("LLAMA_FLASHNEXT_DEFAULTS");
            if (!(master && strcmp(master, "0") == 0) && getenv("LLAMA_QSA_POOL_COMPACT") == nullptr) {
#ifdef _WIN32
                _putenv_s("LLAMA_QSA_POOL_COMPACT", "1");
#else
                setenv("LLAMA_QSA_POOL_COMPACT", "1", 0);
#endif
            }
        }
    }
}

std::string llama_model_loader::get_arch_name() const {
    return arch_name;
}

enum llm_arch llama_model_loader::get_arch() const {
    return llm_kv.arch;
}

const llama_model_loader::llama_tensor_weight * llama_model_loader::get_weight(const char * name) const {
    auto pos = weights_map.find(name);
    if (pos != weights_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

const llama_model_loader::llama_tensor_weight & llama_model_loader::require_weight(const char * name) const {
    const llama_tensor_weight * weight = get_weight(name);
    if (!weight) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
    }
    return *weight;
}

struct ggml_tensor * llama_model_loader::get_tensor_meta(const char * name) const {
    const auto * weight = get_weight(name);
    if (!weight) {
        return nullptr;
    }
    return weight->tensor;
}

bool llama_model_loader::get_tensor_info(
        const char * name, ggml_type & type, std::array<int64_t, GGML_MAX_DIMS> & ne) const {
    if (const llama_tensor_weight * weight = get_weight(name)) {
        type = weight->tensor->type;
        std::copy_n(weight->tensor->ne, GGML_MAX_DIMS, ne.begin());
        return true;
    }
    if (!files.empty()) {
        return false;
    }
    if (tensor_source != nullptr && tensor_source->describe(name, type, ne)) {
        return true;
    }
    const int64_t tid = gguf_find_tensor(metadata, name);
    if (tid < 0) {
        return false;
    }
    type = gguf_get_tensor_type(metadata, tid);
    std::copy_n(gguf_get_tensor_ne(metadata, tid), GGML_MAX_DIMS, ne.begin());
    return true;
}

bool llama_model_loader::has_tensor_exact(const char * name) const {
    if (weights_map.find(name) != weights_map.end()) {
        return true;
    }
    if (!files.empty()) {
        return false;
    }
    if (tensor_source != nullptr) {
        ggml_type type = GGML_TYPE_COUNT;
        std::array<int64_t, GGML_MAX_DIMS> ne{};
        return tensor_source->describe(name, type, ne);
    }
    return gguf_find_tensor(metadata, name) >= 0;
}

struct ggml_tensor * llama_model_loader::require_tensor_meta(const std::string & name) const {
    struct ggml_tensor * tensor = get_tensor_meta(name.c_str());
    if (!tensor) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }
    return tensor;
}

const struct ggml_tensor * llama_model_loader::check_tensor_dims(
        const std::string & name,
        const std::vector<int64_t> & ne,
        bool required,
        bool allow_reshape) const {
    const struct ggml_tensor * cur = get_tensor_meta(name.c_str());

    if (cur == NULL) {
        if (!required) {
            return NULL;
        }
        if (name == "per_layer_token_embd.weight") {
            std::string arch;
            GGUFMeta::GKV<std::string>::set(metadata, llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch, nullptr);
            if (arch == "qwen4exp") {
                throw std::runtime_error(format("%s: tensor '%s' not found (missing Qwen4 N-gram table: pass --ple <path-to-qwen4_ple_*.gguf>)", __func__, name.c_str()));
            }
        }
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name.c_str()));
    }

    bool is_ok = true;

    if (allow_reshape) {
        // check total number of elements only
        const int64_t ncur = ggml_nelements(cur);
        int64_t nexp = 1;
        for (size_t i = 0; i < ne.size(); ++i) {
            nexp *= ne[i];
        }
        if (ncur != nexp) {
            is_ok = false;
        }
    } else {
        for (size_t i = 0; i < GGML_MAX_DIMS; ++i) {
            if ((i < ne.size() && ne[i] != cur->ne[i]) || (i >= ne.size() && cur->ne[i] != 1)) {
                is_ok = false;
                break;
            }
        }
    }

    if (!is_ok) {
        throw std::runtime_error(
                format("%s: tensor '%s' has wrong shape; expected %s, got %s",
                    __func__, name.c_str(),
                    llama_format_tensor_shape(ne).c_str(),
                    llama_format_tensor_shape(cur).c_str()));
    }

    return cur;
}

// checks if the weight tensor can be used with the specified buffer type and device
static bool weight_buft_supported(const llama_hparams & hparams, ggml_tensor * w, const ggml_tensor * scale_meta, ggml_op op, ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev) {
    GGML_ASSERT(w != nullptr);

    if (op == GGML_OP_NONE) {
        return true;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    if (!ctx_ptr) {
        throw std::runtime_error(format("failed to create ggml context"));
    }
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * op_tensor = nullptr;

    switch (op) {
        case GGML_OP_GET_ROWS:
            {
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_get_rows(ctx, w, b);
            } break;
        case GGML_OP_SET_ROWS:
            {
                // w holds the row indices (e.g. d2t)
                ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, w->ne[0]);
                op_tensor = ggml_set_rows(ctx, a, b, w);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_tensor * a = ggml_type_is_exl3_nt(w->type) && (w->ne[2] > 1 || w->ne[3] > 1) ?
                    ggml_view_2d(ctx, w, w->ne[0], w->ne[1], w->nb[1], 0) : w;
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a->ne[0], 512, a->ne[2], a->ne[3]);
                // UPSYNC: no scale here. This fork applies .scale as a separate multiply after the matmul, and the
                // CUDA backend refuses a mul_mat with src[10] set, so a scale would push the weight to the CPU.
                GGML_UNUSED(scale_meta);
                op_tensor = ggml_mul_mat(ctx, a, b);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                // Used for either MoE expert routing or embedded adapter routing
                const int n_ids_used = hparams.router_layer >= 0 ? 1 : hparams.n_expert_used_max();
                GGML_ASSERT(n_ids_used > 0);
                if (ggml_type_is_exl3_mixed(w->type)) {
                    ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hparams.n_embd, n_ids_used, 512);
                    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids_used, 512);
                    op_tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hparams.n_embd, n_ids_used, 512);
                    op_tensor->op     = GGML_OP_MUL_MAT_ID;
                    op_tensor->src[0] = w;
                    op_tensor->src[1] = b;
                    op_tensor->src[2] = ids;
                } else {
                    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_ids_used, 512);
                    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids_used, 512);
                    op_tensor = ggml_mul_mat_id(ctx, w, b, ids); // UPSYNC: no scale, see GGML_OP_MUL_MAT above
                }
            } break;
        case GGML_OP_ADD:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_add(ctx, a, w);
            } break;
        case GGML_OP_ADD_ID:
            {
                const int n_expert_used = hparams.n_expert_used_max();
                GGML_ASSERT(n_expert_used > 0);
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0], n_expert_used, 512);
                ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_used, 512);
                op_tensor = ggml_add_id(ctx, a, w, c);
            } break;
        case GGML_OP_MUL:
            {
                ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w->ne[0], w->ne[1], w->ne[2], w->ne[3]);
                op_tensor = ggml_mul(ctx, a, w);
            } break;
        case GGML_OP_DIV:
            {
                ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, w->ne[0]);
                op_tensor = ggml_div(ctx, a, w);
            } break;
        case GGML_OP_ROPE:
            {
                const int n_embd_head = hparams.n_embd_head_v();
                const int n_head = hparams.n_head();
                ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd_head, n_head, 512);
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 512);
                op_tensor = ggml_rope_ext(
                    ctx, a, b, w,
                    0, 0, 0, 0, 0,
                    0, 0, 0, 0
                );

            } break;
        case GGML_OP_SSM_CONV:
            {
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * conv_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w->ne[0] - 1 + n_seq_tokens, w->ne[1], n_seqs);
                op_tensor = ggml_ssm_conv(ctx, conv_x, w);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                // w is ssm_a, which is used to distinguish Mamba-1 and Mamba-2
                const int64_t d_state      = w->ne[0] == 1 ? hparams.ssm_d_state : w->ne[0];
                const int64_t n_head       = w->ne[1];
                const int64_t head_dim     = hparams.ssm_d_inner / n_head;
                const int64_t n_group      = hparams.ssm_n_group ? hparams.ssm_n_group : 1;
                const int64_t n_seq_tokens = 512;
                const int64_t n_seqs       = 3;
                ggml_tensor * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, head_dim, n_head, n_seqs);
                ggml_tensor * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * dt  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_seq_tokens, n_seqs);
                ggml_tensor * B   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * C   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_seq_tokens, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                op_tensor = ggml_ssm_scan(ctx, s, x, dt, w, B, C, ids, /*K=*/1);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                // FIXME
                const int64_t S = 123;
                const int64_t H = 123;
                const int64_t n_tokens = 123;
                const int64_t n_seqs = 123;
                ggml_tensor  * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * r = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * tf = w;
                ggml_tensor  * td = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, n_tokens);
                ggml_tensor  * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, n_seqs, S, H);
                op_tensor = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, state);
            } break;
        case GGML_OP_IM2COL:
            {
                const int n_embd_inp = hparams.n_embd_inp();
                ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_embd_inp, w->ne[1], 1, 1);
                op_tensor = ggml_im2col(ctx, w, b, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F16);
            } break;
        case GGML_OP_SCALE:
            {
                op_tensor = ggml_scale(ctx, w, 1.0f);
            } break;
        default:
            GGML_ABORT("%s: missing test for op %s for tensor %s", __func__, ggml_op_name(op), w->name);
    }

    // create a temporary dummy buffer for the weight so that supports_op can check the buffer type
    GGML_ASSERT(w->buffer == nullptr);
    w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);
    ggml_backend_buffer_free(w->buffer);
    w->buffer = nullptr;

    return op_supported;
}

// find the first buffer type in the list that can use the tensor
static std::atomic<bool> g_cpu_unsupported_measured{false};

bool llama_model_take_cpu_unsupported_measured() {
    return g_cpu_unsupported_measured.exchange(false);
}

static ggml_backend_buffer_type_t select_weight_buft(const llama_hparams & hparams, ggml_tensor * tensor, const ggml_tensor * scale_meta, ggml_op op, const buft_list_t * buft_list) {
    GGML_ASSERT(!buft_list->empty());
    for (const auto & cur : *buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (weight_buft_supported(hparams, tensor, scale_meta, op, cur_buft, cur_dev)) {
            return cur_buft;
        }
    }

    return nullptr;
}

ggml_backend_dev_t llama_model_loader::mmap_buffer_device(ggml_backend_buffer_type_t buft) {
    auto * dev = ggml_backend_buft_get_device(buft);
    if (!dev) {
        // Some CPU buffer types have no associated device.
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev) {
            throw std::runtime_error("no CPU backend found");
        }
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    return props.caps.buffer_from_host_ptr && buft == ggml_backend_dev_buffer_type(dev) ? dev : nullptr;
}

ggml_backend_buffer_type_t llama_model_loader::lazy_read::buft() {
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        throw std::runtime_error("no CPU backend found");
    }
    return ggml_backend_dev_buffer_type(cpu_dev);
}

bool llama_model_loader::lazy_read::add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w) {
    if (mode == LLAMA_LAZY_MODE_OFF) {
        return false;
    }

    // do not lazy-read small tensors, it has significant overhead and is not worth it
    constexpr size_t auto_min_size = 4ull * 1024 * 1024 * 1024;
    if (mode != LLAMA_LAZY_MODE_ON && ggml_nbytes(t) <= auto_min_size) {
        return false;
    }

    if (!llama_mmap::SUPPORTED) {
        LLAMA_LOG_WARN("%s: mmap is not available, so tensor %s (size = %zu MiB) is loaded into RAM in full\n",
                __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
        return false;
    }

    if (w) {
        ranges[w->idx].emplace_back(w->offs, w->offs + ggml_nbytes(t));
        tensors.insert(name);

        LLAMA_LOG_INFO("%s: tensor %s (size = %zu MiB) lazy read enabled\n",
                __func__, name.c_str(), ggml_nbytes(t)/1024/1024);
    }

    return true;
}

bool llama_model_loader::skip_tensor_meta(const struct ggml_tensor * t_meta, const char * reason) {
    if (!t_meta) {
        return false;
    }
    const char * name = ggml_get_name(t_meta);
    if (!skipped_tensors.insert(name).second) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(t_meta);
    LLAMA_LOG_WARN("model has %s tensor %s (size = %zu bytes) -- ignoring\n", reason, name, nbytes);
    size_data -= nbytes;
    n_created++;
    return true;
}

void llama_model_loader::skip_weight_sidecars(const LLM_TN_IMPL & tn) {
    for (const char * suffix : { "scale", "input_scale", "su", "sv", "suh", "svh" }) {
        const LLM_TN_IMPL sidecar_tn(tn.arch, tn.tensor, suffix, tn.bid, tn.xid);
        if (const ggml_tensor * sidecar = get_tensor_meta(sidecar_tn.str().c_str())) {
            skip_tensor_meta(sidecar, "unused sidecar");
        }
    }
    if (tn.tensor == LLM_TENSOR_ATTN_K) {
        const LLM_TN_IMPL k_scale_tn(tn.arch, LLM_TENSOR_ATTN_K, "k_scale", tn.bid, tn.xid);
        if (const ggml_tensor * k_scale = get_tensor_meta(k_scale_tn.str().c_str())) {
            skip_tensor_meta(k_scale, "unused sidecar");
        }
    } else if (tn.tensor == LLM_TENSOR_ATTN_V) {
        const LLM_TN_IMPL v_scale_tn(tn.arch, LLM_TENSOR_ATTN_V, "v_scale", tn.bid, tn.xid);
        if (const ggml_tensor * v_scale = get_tensor_meta(v_scale_tn.str().c_str())) {
            skip_tensor_meta(v_scale, "unused sidecar");
        }
    } else if (tn.tensor == LLM_TENSOR_ATTN_QKV) {
        const LLM_TN_IMPL k_scale_tn(tn.arch, LLM_TENSOR_ATTN_K, "k_scale", tn.bid, tn.xid);
        if (const ggml_tensor * k_scale = get_tensor_meta(k_scale_tn.str().c_str())) {
            skip_tensor_meta(k_scale, "unused sidecar");
        }
        const LLM_TN_IMPL v_scale_tn(tn.arch, LLM_TENSOR_ATTN_V, "v_scale", tn.bid, tn.xid);
        if (const ggml_tensor * v_scale = get_tensor_meta(v_scale_tn.str().c_str())) {
            skip_tensor_meta(v_scale, "unused sidecar");
        }
    }
}

// [M5-PORT] The expert offload patterns (--cpu-moe, --n-cpu-moe, --fit, draft overrides) deliberately skip `_exps_hot.` so that the
// always-resident hot banks of other models stay on the card. NemoChonk's hot group is a bucket (up to ~40% of every layer) that must
// offload and cache exactly like its `_cold` partner, so for this arch alone a hot tensor is matched by its cold name. Decided per
// model here, where the architecture is known: no shared state, and every override list (numbered, draft, fit) follows it.
static std::string nc_override_match_name(llm_arch arch, const std::string & name) {
    if (arch == LLM_ARCH_NEMOCHONK) {
        const size_t pos = name.find("_exps_hot.");
        if (pos != std::string::npos) {
            return name.substr(0, pos) + "_exps_cold." + name.substr(pos + 10);
        }
    }
    return name;
}

// compiling a pattern costs far more than matching with it, and every tensor of every load asks for every override:
// keep the compiled ones (the pattern text is all that a regex depends on)
static const std::regex & override_regex(const char * pattern) {
    static thread_local std::map<std::string, std::regex> compiled;
    auto it = compiled.find(pattern);
    if (it == compiled.end()) {
        it = compiled.emplace(pattern, std::regex(pattern)).first;
    }
    return it->second;
}

// [NANOOG shared] A blanket or trunk-wide CPU/host override does not move a kept-on-GPU MTP block: it applies only when the pattern
// names the block ("nextn" or the block id token, without a wildcard block index). One rule for the loader and the Nano RAM estimator.
bool llama_ot_skipped_for_kept_mtp(const char * pat, ggml_backend_buffer_type_t buft, int bid) {
    if (!buft || !(buft == ggml_backend_cpu_buffer_type() || ggml_backend_buft_is_host(buft))) {
        return false; // a device override always applies
    }
    const std::string mtp_bid = std::to_string(bid);
    const bool has_bid_tok = [&] {
        for (const std::string & pfx : { "blk." + mtp_bid, "blk\\." + mtp_bid, "blk[.]" + mtp_bid }) {
            for (const char * hit = strstr(pat, pfx.c_str()); hit != nullptr; hit = strstr(hit + 1, pfx.c_str())) {
                const unsigned char next = (unsigned char) hit[pfx.size()];
                if ((next < '0' || next > '9') && next != '?' && next != '*' && next != '{') {
                    return true;
                }
            }
        }
        return false;
    }();
    // Allow tensor-suffix character classes such as `[.]`, rejecting only wildcard block indices.
    const bool has_wildcard_bid =
            strstr(pat, "blk.\\d")   != nullptr || strstr(pat, "blk\\.\\d")   != nullptr ||
            strstr(pat, "blk[.]\\d") != nullptr ||
            strstr(pat, "blk.[")     != nullptr || strstr(pat, "blk\\.[")     != nullptr ||
            strstr(pat, "blk[.][")   != nullptr;
    const bool explicit_mtp = strstr(pat, "nextn") != nullptr || (!has_wildcard_bid && has_bid_tok);
    return !explicit_mtp;
}

bool llama_model_loader::embd_host_enabled() {
    const char * e = getenv("LLAMA_EMBD_HOST");
    if (!e || !*e) {
        return true;
    }
    if (std::isdigit((unsigned char) e[0]) || ((e[0] == '-' || e[0] == '+') && std::isdigit((unsigned char) e[1]))) {
        return std::atoi(e) != 0;
    }
    auto ieq = [](const char * a, const char * b) {
        while (*a && *b) {
            if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    if (ieq(e, "off") || ieq(e, "false") || ieq(e, "no")) {
        return false;
    }
    if (ieq(e, "on") || ieq(e, "true") || ieq(e, "yes")) {
        return true;
    }
    return true;
}

// the kept-on-GPU MTP condition (load_mtp, an MTP block on a GPU layer, no env opt-out): shared with the Nano RAM estimator
bool llama_mtp_kept_on_gpu(bool load_mtp, bool is_mtp_layer, bool layer_has_gpu) {
    if (!(load_mtp && is_mtp_layer && layer_has_gpu)) {
        return false;
    }
    const char * keep = getenv("LLAMA_MTP_KEEP_GPU");
    const char * shared = getenv("GGML_MOE_CACHE_MTP_SHARED");
    return (!keep || atoi(keep) != 0) && (!shared || strcmp(shared, "1") != 0);
}

static bool llama_is_moe_routed_expert_tensor(llm_tensor t) {
    switch (t) {
        case LLM_TENSOR_FFN_DOWN_EXPS:
        case LLM_TENSOR_FFN_GATE_EXPS:
        case LLM_TENSOR_FFN_UP_EXPS:
        case LLM_TENSOR_FFN_GATE_UP_EXPS:
        case LLM_TENSOR_FFN_GATE_EXPS_HOT:
        case LLM_TENSOR_FFN_UP_EXPS_HOT:
        case LLM_TENSOR_FFN_DOWN_EXPS_HOT:
        case LLM_TENSOR_FFN_GATE_UP_EXPS_HOT:
        case LLM_TENSOR_FFN_GATE_EXPS_COLD:
        case LLM_TENSOR_FFN_UP_EXPS_COLD:
        case LLM_TENSOR_FFN_DOWN_EXPS_COLD:
        case LLM_TENSOR_FFN_GATE_UP_EXPS_COLD:
            return true;
        default:
            return false;
    }
}

struct ggml_tensor * llama_model_loader::create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    // set below, before buft_for_tensor() runs
    bool is_lazy = false;
    bool source_mapped = false;
    bool compact_draft_private = false;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        const ctx_key key { buft, is_lazy, source_mapped, compact_draft_private };

        auto it = ctx_map.find(key);
        if (it == ctx_map.end()) {
            // one ggml context per buffer type
            int max_n_tensors = tensor_capacity > 0 ? tensor_capacity : n_tensors;
            max_n_tensors += 1;                   // duplicated output tensor
            max_n_tensors += hparams.n_layer()*2; // duplicated rope freq tensors
            if (files.empty() && tensor_source == nullptr) {
                max_n_tensors += hparams.n_layer_all*256; // include draft-only layers in generated models
            }
            const size_t ctx_size = ggml_tensor_overhead()*max_n_tensors;

            ggml_init_params params = {
                /*.mem_size   =*/ ctx_size,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                throw std::runtime_error(format("failed to create ggml context"));
            }

            ctx_map.emplace(key, ctx);

            return ctx;
        }
        return it->second.get();
    };

    auto buft_for_tensor = [&](ggml_tensor * t_meta) -> ggml_backend_buffer_type_t {
        if (!t_meta) {
            if (flags & TENSOR_NOT_REQUIRED) {
                return nullptr;
            }
            throw std::runtime_error(format("missing tensor '%s'", tn.str().c_str()));
        }

        // some models use the token embedding tensor as the output, but since these are used in different layers and with different ops
        // the tensor is duplicated
        // to handle this, we check if the tensor is duplicated, and if so, we assume that it is being loaded as the output tensor
        llm_tensor tn_tensor = tn.tensor;
        if (tn.tensor == LLM_TENSOR_TOKEN_EMBD && (flags & TENSOR_DUPLICATED)) {
            tn_tensor = LLM_TENSOR_OUTPUT;
        }

        llm_tensor_info info;
        try {
            info = llm_tensor_info_for(tn_tensor);
        } catch (const std::out_of_range & e) {
            throw std::runtime_error(format("missing tensor info mapping for %s", tn.str().c_str()));
        }

        // skip unused tensors
        if (info.op == GGML_OP_NONE || (flags & TENSOR_SKIP)) {
            if (!files.empty() && !(flags & TENSOR_DUPLICATED)) {
                skip_tensor_meta(t_meta, "unused");
                if (tn.suffix && strcmp(tn.suffix, "weight") == 0) {
                    skip_weight_sidecars(tn);
                }
            }

            return nullptr;
        }

        const bool is_matmul = info.op == GGML_OP_MUL_MAT || info.op == GGML_OP_MUL_MAT_ID;
        const bool is_matmul_weight = is_matmul && tn.suffix != nullptr && strcmp(tn.suffix, "weight") == 0 && !(flags & TENSOR_NO_SCALE);
        const bool is_matmul_scale  = is_matmul && tn.suffix != nullptr &&
            (strcmp(tn.suffix, "scale") == 0 || strcmp(tn.suffix, "input_scale") == 0);

        if ((flags & TENSOR_NO_SCALE) && ggml_needs_scale(t_meta->type)) {
            throw std::runtime_error(format("tensor '%s' takes no weight scale, so type %s is not supported; re-convert the model",
                tn.str().c_str(), ggml_type_name(t_meta->type)));
        }

        // the scale is a source of the matmul, so it goes where the weight is
        if (is_matmul_scale) {
            const auto it = matmul_weight_bufts.find(LLM_TN_IMPL(tn.arch, tn.tensor, "weight", tn.bid, tn.xid).str());
            if (it != matmul_weight_bufts.end()) {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(it->second);
                // CPU extra buffers (repack, AMX, KleidiAI) only hold the layouts of their weights
                if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !ggml_backend_buft_is_host(it->second)) {
                    return ggml_backend_dev_buffer_type(dev);
                }
                return it->second;
            }
        }

        // tensors with "bias" suffix are always used with GGML_OP_ADD or GGML_OP_ADD_ID;
        // embedded-adapter ".lora_a"/".lora_b" tensors are always used with GGML_OP_MUL_MAT_ID
        ggml_op op;
        if (tn.suffix != nullptr && strcmp(tn.suffix, "bias") == 0) {
            op = info.op == GGML_OP_MUL_MAT_ID ? GGML_OP_ADD_ID : GGML_OP_ADD;
        } else if (is_matmul_scale) {
            // scale without a weight
            op = GGML_OP_MUL;
        } else if (hparams.router_layer >= 0 && tn.suffix != nullptr &&
                (strcmp(tn.suffix, "lora_a") == 0 || strcmp(tn.suffix, "lora_b") == 0)) {
            op = GGML_OP_MUL_MAT_ID;
        } else {
            op = info.op;
        }

        // sanity checks
        if (info.layer == LLM_TENSOR_LAYER_INPUT || info.layer == LLM_TENSOR_LAYER_OUTPUT) {
            if (tn.bid != -1) {
                GGML_ABORT("input/output layer tensor %s used with a layer number", tn.str().c_str());
            }
        } else {
            if (tn.bid == -1) {
                GGML_ABORT("repeating layer tensor %s used without a layer number", tn.str().c_str());
            }
        }

        const ggml_tensor * scale_meta = nullptr;
        ggml_tensor user_scale_meta = {};
        if (is_matmul_weight && (op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID)) {
            const std::string scale_name = LLM_TN_IMPL(tn.arch, tn.tensor, "scale", tn.bid, tn.xid).str();
            scale_meta = get_tensor_meta(scale_name.c_str());
            if (!scale_meta && files.empty()) {
                const int64_t tid = gguf_find_tensor(metadata, scale_name.c_str());
                if (tid != -1) {
                    user_scale_meta.type = gguf_get_tensor_type(metadata, tid);
                    memcpy(user_scale_meta.ne, gguf_get_tensor_ne(metadata, tid), sizeof(user_scale_meta.ne));
                    scale_meta = &user_scale_meta;
                }
            }
            // [UPSYNC] no throw: this fork's NVFP4 / F8_E4M3 files may carry their scale under another name (*_s, scale2)
            // or none (a scale of 1), and its graphs apply scales themselves
            if (scale_meta && op == GGML_OP_MUL_MAT && !ggml_is_scalar(scale_meta) &&
                    !(ggml_is_vector(scale_meta) && scale_meta->ne[0] == t_meta->ne[1])) {
                throw std::runtime_error(format("weight scale tensor '%s' must be scalar or have one value per output channel", scale_name.c_str()));
            }
            if (scale_meta && op == GGML_OP_MUL_MAT_ID && !ggml_is_scalar(scale_meta) &&
                    !(ggml_is_vector(scale_meta) && scale_meta->ne[0] == t_meta->ne[2]) &&
                    !(scale_meta->ne[0] == t_meta->ne[1] && scale_meta->ne[1] == t_meta->ne[2] && scale_meta->ne[2] == 1 && scale_meta->ne[3] == 1)) {
                throw std::runtime_error(format("weight scale tensor '%s' must be scalar, per expert or per output channel and expert", scale_name.c_str()));
            }
        }

        if (is_lazy) {
            if (is_matmul_weight) {
                matmul_weight_bufts[tn.str()] = lazy_read::buft();
            }
            return lazy_read::buft();
        }

        // select the buffer type for this tensor
        const buft_list_t * buft_list;
        switch (info.layer) {
            case LLM_TENSOR_LAYER_INPUT:
                buft_list = buft_list_input;
                break;
            case LLM_TENSOR_LAYER_OUTPUT:
                buft_list = buft_list_output;
                break;
            case LLM_TENSOR_LAYER_REPEATING:
                GGML_ASSERT(buft_list_layer != nullptr);
                buft_list = buft_list_layer;
                break;
            default:
                GGML_ABORT("invalid layer %d for tensor %s", info.layer, tn.str().c_str());
        }

        ggml_backend_buffer_type_t buft = nullptr;

        const uint32_t trunk_layers = n_phys_trunk_layers != UINT32_MAX ? n_phys_trunk_layers : hparams.n_layer();
        const bool is_mtp_layer = tn.bid >= 0 && (uint32_t) tn.bid >= trunk_layers;
        const bool layer_has_gpu = buft_list != buft_list_cpu && !buft_list->empty() &&
            ggml_backend_dev_type(buft_list->front().first) != GGML_BACKEND_DEVICE_TYPE_CPU;
        const bool mtp_keep_gpu = llama_mtp_kept_on_gpu(load_mtp, is_mtp_layer, layer_has_gpu);

        // check overrides
        if (tensor_buft_overrides) {
            std::string tensor_name = tn.str();
            for (const auto * overrides = tensor_buft_overrides; overrides->pattern != nullptr; ++overrides) {
                if (mtp_keep_gpu && llama_ot_skipped_for_kept_mtp(overrides->pattern, overrides->buft, tn.bid)) {
                    continue;
                }
                const std::regex & pattern = override_regex(overrides->pattern);
                if (std::regex_search(nc_override_match_name(llm_kv.arch, tensor_name), pattern)) {
                    if (overrides->buft == ggml_backend_cpu_buffer_type()) {
                        // when overriding to a CPU buffer, consider the extra buffer types
                        // (#201) ... unless this layer otherwise lives on a GPU: the scheduler then op-offloads large
                        // batches of this weight to the GPU, which needs a host-layout buffer. A repacked (non-host)
                        // buffer silently pins those matmuls to the CPU, so skip the extra types there.
                        // LLAMA_OFFLOAD_KEEP_REPACK=1 restores the old choice.
                        const bool layer_on_gpu = buft_list != buft_list_cpu && !buft_list->empty() &&
                            ggml_backend_dev_type(buft_list->front().first) != GGML_BACKEND_DEVICE_TYPE_CPU;
                        static const bool keep_repack = [] {
                            const char * e = getenv("LLAMA_OFFLOAD_KEEP_REPACK");
                            return e != nullptr && atoi(e) != 0;
                        }();
                        if (layer_on_gpu && !keep_repack) {
                            buft_list_t host_only;
                            for (const auto & cur : *buft_list_cpu) {
                                if (ggml_backend_buft_is_host(cur.second)) {
                                    host_only.push_back(cur);
                                }
                            }
                            buft = host_only.empty() ? nullptr : select_weight_buft(hparams, t_meta, scale_meta, op, &host_only);
                            if (buft != nullptr && buft != select_weight_buft(hparams, t_meta, scale_meta, op, buft_list_cpu)) {
                                n_offload_repack_skipped++;
                            }
                        }
                        if (buft == nullptr) {
                            buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list_cpu);
                        }
                        if (use_mmap) {
                            static std::atomic<int> once{-1};
                            if (llama_log_once(once)) {
                                LLAMA_LOG_WARN("llama_model_loader: tensor overrides to CPU are used with mmap enabled - consider using --load-mode none for better performance\n");
                            }
                        }
                    } else {
                        buft = overrides->buft;
                    }

                    LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) buffer type overridden to %s\n",
                            tensor_name.c_str(),
                            ggml_nbytes(t_meta) / 1024 / 1024, ggml_type_name(t_meta->type),
                            buft ? ggml_backend_buft_name(buft) : "none");
                    break;
                }
            }
        }

        // [EMBD_HOST] Default ON (disable with --embd-gpu / --no-embd-host / LLAMA_EMBD_HOST=0):
        // keep untied token_embd.weight in plain host RAM on CUDA when no explicit -ot override matched
        // (avoids CUDA_Host under --load-mode none so load_tensors can pin it for zero-copy CUDA GET_ROWS).
        // Never touch tied embeddings (no separate output.weight / output_tier_map) or TENSOR_DUPLICATED output heads.
        if (!buft && embd_host_enabled() &&
                tn.tensor == LLM_TENSOR_TOKEN_EMBD && tn.bid == -1 && !(flags & TENSOR_DUPLICATED) &&
                buft_list_output != nullptr && buft_list_output != buft_list_cpu &&
                !buft_list_output->empty() && buft_list_output->front().first != nullptr &&
                std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(buft_list_output->front().first)), "CUDA") == 0) {
            auto has_tensor = [&](const char * name) -> bool {
                if (!files.empty()) {
                    return get_tensor_meta(name) != nullptr;
                }
                if (tensor_source != nullptr) {
                    ggml_type out_type = GGML_TYPE_COUNT;
                    std::array<int64_t, GGML_MAX_DIMS> out_ne = { 1, 1, 1, 1 };
                    return get_tensor_info(name, out_type, out_ne);
                }
                if (metadata != nullptr) {
                    return gguf_find_tensor(metadata, name) != -1;
                }
                return false;
            };
            const bool has_separate_output = has_tensor("output.weight") || has_tensor("output.weight.hi") || has_tensor("output_tier_map");
            if (has_separate_output) {
                buft = ggml_backend_cpu_buffer_type();
                static std::atomic<int> logged_host{-1};
                if (llama_log_once(logged_host)) {
                    LLAMA_LOG_INFO("%s: [EMBD_HOST] keeping untied %s (%.1f MiB %s) in host RAM (%s)\n",
                            __func__, tn.str().c_str(), ggml_nbytes(t_meta) / 1048576.0,
                            ggml_type_name(t_meta->type), ggml_backend_buft_name(buft));
                }
            } else {
                static std::atomic<int> logged_tied{-1};
                if (llama_log_once(logged_tied)) {
                    LLAMA_LOG_INFO("%s: [EMBD_HOST] model has tied embeddings (no separate output.weight); "
                            "leaving %s at default buffer placement\n", __func__, tn.str().c_str());
                }
            }
        }

        // Compact partial MoE drafter: keep non-expert drafter weights on GPU while placing routed
        // expert weights in plain (non-repacked) host RAM (modes 1/2/5/6) so the drafter's bounded GPU
        // hot-expert cache (llama_moe_cache) and PINHOST DMA can serve hot experts in VRAM (~0.35-0.45 GiB total).
        // Modes 3/4 keep routed experts on GPU VRAM and re-quantize them to Q2_K below (zero PCIe stalls).
        const bool compact_mtp_tiered = compact_draft_moe_mode == 1 || compact_draft_moe_mode == 5;
        const bool compact_ext_tiered = compact_draft_moe_mode == 2 || compact_draft_moe_mode == 6;
        const bool compact_host_expert =
                ((compact_mtp_tiered && load_mtp && is_mtp_layer) ||
                 compact_ext_tiered) &&
                layer_has_gpu &&
                llama_is_moe_routed_expert_tensor(tn.tensor);
        if (!buft && compact_host_expert) {
            buft = ggml_backend_cpu_buffer_type();
            compact_draft_private = true;
            LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) placed in private host RAM for compact partial MoE drafter\n",
                    tn.str().c_str(), ggml_nbytes(t_meta) / 1048576, ggml_type_name(t_meta->type));
        }

        if (!buft) {
            buft = select_weight_buft(hparams, t_meta, scale_meta, op, buft_list);
            if (!buft && no_alloc) {
                // a measurement only counts bytes: the memory fit probes layer splits that leave layers on the CPU, also
                // for weight types the CPU cannot run; a real load still refuses them
                buft = ggml_backend_cpu_buffer_type();
                g_cpu_unsupported_measured = true;
            }
            if (!buft) {
                throw std::runtime_error(format("failed to find a compatible buffer type for tensor %s", tn.str().c_str()));
            }
        }

        if (flags & TENSOR_HILO) {
            // the HiLo ops read the tiers in their file layout
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !ggml_backend_buft_is_host(buft)) {
                buft = ggml_backend_dev_buffer_type(dev);
            }
        } else if (arena_takes(t_meta->name)) {
            buft = lazy_read::buft();
        }

        // avoid using a host buffer when using mmap
        auto * buft_dev = ggml_backend_buft_get_device(buft);
        if (use_mmap && buft_dev && buft == ggml_backend_dev_host_buffer_type(buft_dev)) {
            auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!cpu_dev) {
                throw std::runtime_error("no CPU backend found");
            }
            buft = ggml_backend_dev_buffer_type(cpu_dev);
        }

        if (buft != buft_list->front().second) {
            if (n_tensors_moved == 0) {
                first_tensor_moved_name = t_meta->name;
                first_tensor_moved_type_name = ggml_type_name(t_meta->type);
                first_moved_from_buft = buft_list->front().second;
                first_moved_to_buft   = buft;
            }
            n_tensors_moved++;
        }

        if (is_matmul_weight) {
            matmul_weight_bufts[tn.str()] = buft;
        }

        return buft;
    };

    // Explicit non-CPU -ot overrides take precedence over TENSOR_READ_LAZY so
    // e.g. -ot per_layer_token_embd=CUDA0 places the table in VRAM without also
    // requiring --lazy-mode off.
    auto has_non_cpu_override = [&]() -> bool {
        if (!tensor_buft_overrides) {
            return false;
        }
        const std::string tensor_name = tn.str();
        for (const auto * overrides = tensor_buft_overrides; overrides->pattern != nullptr; ++overrides) {
            const std::regex & pattern = override_regex(overrides->pattern);
            if (std::regex_search(nc_override_match_name(llm_kv.arch, tensor_name), pattern)) {
                return overrides->buft != ggml_backend_cpu_buffer_type();
            }
        }
        return false;
    };

    if (files.empty()) {
        if ((flags & (TENSOR_SKIP_IF_VIRTUAL | TENSOR_SKIP)) || llm_tensor_info_for(tn.tensor).op == GGML_OP_NONE) {
            return nullptr;
        }
        ggml_type type = GGML_TYPE_F32;
        std::array<int64_t, GGML_MAX_DIMS> source_ne = { 1, 1, 1, 1 };
        if (tensor_source != nullptr) {
            if (!get_tensor_info(tn.str().c_str(), type, source_ne)) {
                if (flags & TENSOR_NOT_REQUIRED) {
                    return nullptr;
                }
                throw std::runtime_error(format("missing tensor '%s'", tn.str().c_str()));
            }
        } else {
            const int64_t tid = gguf_find_tensor(metadata, tn.str().c_str());
            if (tid != -1) {
                type = gguf_get_tensor_type(metadata, tid);
            }
            for (size_t dim = 0; dim < GGML_MAX_DIMS; ++dim) {
                source_ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            }
        }

        // for tensors that are not required some of the dimensions can be invalid:
        if (flags & TENSOR_NOT_REQUIRED) {
            for (size_t dim = 0; dim < ne.size(); dim++) {
                if (ne.begin()[dim] <= 0) {
                    return nullptr;
                }
            }
        }

        const bool fitq_blob = ggml_type_is_fitq(type);
        if (fitq_blob) {
            if (ne.size() < 2 || ne.size() > 3 || source_ne[0] != ne.begin()[0] || source_ne[1] != ne.begin()[1] ||
                source_ne[2] != (ne.size() == 3 ? ne.begin()[2] : 1)) {
                throw std::runtime_error(format("FITQ tensor '%s' has the wrong shape", tn.str().c_str()));
            }
            if (type == GGML_TYPE_FITQ_ROWS && (flags & TENSOR_DUPLICATED)) {
                throw std::runtime_error(format("FITQ: '%s' is a row table that is also the output matrix (tied embeddings); not supported yet", tn.str().c_str()));
            }
        }
        const bool exl3_mix_blob = ggml_type_is_exl3_mixed(type);
        if (tensor_source != nullptr) {
            if (fitq_blob) {
                // checked above; ne[3] is the blob size
            } else if (exl3_mix_blob) {
                if (source_ne[0] <= 0 || source_ne[1] != 1 || source_ne[2] != 1 || source_ne[3] != 1) {
                    throw std::runtime_error(format("invalid packed EXL3_MIX blob shape for tensor '%s'", tn.str().c_str()));
                }
            } else if (flags & TENSOR_ALLOW_RESHAPE) {
                int64_t expected_elements = 1;
                int64_t metadata_elements = 1;
                for (size_t dim = 0; dim < GGML_MAX_DIMS; ++dim) {
                    const int64_t expected = dim < ne.size() ? ne.begin()[dim] : 1;
                    if (expected <= 0 || source_ne[dim] <= 0 ||
                        expected > INT64_MAX / expected_elements || source_ne[dim] > INT64_MAX / metadata_elements) {
                        throw std::runtime_error(format("invalid dimensions for tensor '%s'", tn.str().c_str()));
                    }
                    expected_elements *= expected;
                    metadata_elements *= source_ne[dim];
                }
                if (expected_elements != metadata_elements) {
                    throw std::runtime_error(format("tensor '%s' has %" PRId64 " elements, expected %" PRId64,
                                                    tn.str().c_str(), metadata_elements, expected_elements));
                }
            } else {
                for (size_t dim = 0; dim < GGML_MAX_DIMS; ++dim) {
                    const int64_t expected = dim < ne.size() ? ne.begin()[dim] : 1;
                    if (source_ne[dim] != expected) {
                        throw std::runtime_error(format(
                            "tensor '%s' has wrong shape; dimension %zu is %" PRId64 ", expected %" PRId64,
                            tn.str().c_str(), dim, source_ne[dim], expected));
                    }
                }
            }
        }

        ggml_tensor t_meta;
        memset(&t_meta, 0, sizeof(ggml_tensor));
        t_meta.type = type;
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = exl3_mix_blob || fitq_blob ? source_ne[dim] : (dim < ne.size() ? ne.begin()[dim] : 1);
            GGML_ASSERT(t_meta.ne[dim] >= 1);
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.nb[dim-1]*t_meta.ne[dim-1];
            }
            GGML_ASSERT(t_meta.nb[dim] >= 1);
        }
        ggml_set_name(&t_meta, tn.str().c_str());

        const auto region = tensor_source && llama_mmap::SUPPORTED &&
                (use_mmap || (flags & TENSOR_READ_LAZY)) ? tensor_source->file_region(&t_meta) : std::nullopt;
        const bool preparable = !region && tensor_source && llama_mmap::SUPPORTED &&
                (use_mmap || (flags & TENSOR_READ_LAZY)) && tensor_source->can_prepare_file(&t_meta);
        const auto cpu_buft = (region || preparable) ? lazy_read::buft() : nullptr;
        const size_t min_align = cpu_buft ? std::max<size_t>(ggml_backend_buft_get_alignment(cpu_buft), alignof(float)) : alignof(float);
        const bool backing_supported = cpu_buft && mmap_buffer_device(cpu_buft) &&
            (!region || region->offset % min_align == 0);
        if (backing_supported && (flags & TENSOR_READ_LAZY) && !has_non_cpu_override()) {
            is_lazy = lazy.add(tn.str(), &t_meta, nullptr);
        }

        ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
        if (buft == nullptr) {
            return nullptr;
        }
        // Only default CPU buffers can directly use these file bytes. Transformed
        // tensors keep a separate allocated context even when they share a buft.
        source_mapped = backing_supported && (use_mmap || is_lazy) && buft == cpu_buft;
        ggml_context * ctx = ctx_for_buft(buft);
        if (flags & TENSOR_DUPLICATED) {
            if (ggml_tensor * existing = ggml_get_tensor(ctx, tn.str().c_str())) {
                return existing;
            }
        }
        ggml_tensor * ret = ggml_dup_tensor(ctx, &t_meta);
        ggml_set_name(ret, tn.str().c_str());
        if (source_mapped && !no_alloc) {
            source_regions.emplace(ret, region);
        }
        if (tensor_source != nullptr) {
            tensor_source->bind(tn.str());
            size_data  += ggml_nbytes(ret);
            n_bytes    += ggml_nbytes(ret);
            // ne[3] of a FITQ blob counts 256-byte units, not weights
            n_elements += fitq_blob ? ret->ne[0]*ret->ne[1]*ret->ne[2] : ggml_nelements(ret);
            n_created++;
        }
        return ret;
    }

    LLAMA_LOG_DEBUG("%s: loading tensor %s\n", __func__, tn.str().c_str());
    const struct ggml_tensor * cur = check_tensor_dims(tn.str(), ne, !(flags & TENSOR_NOT_REQUIRED), flags & TENSOR_ALLOW_RESHAPE);
    if (cur == NULL) {
        return NULL;
    }

    if (flags & TENSOR_READ_LAZY) {
        // the decision must not depend on the load mode, or the memory-fit pass (no_alloc, no mmap)
        is_lazy = lazy.add(tn.str(), cur, no_alloc ? nullptr : &require_weight(tn.str().c_str()));
    }

    ggml_tensor t_meta = *cur;
    if (flags & TENSOR_ALLOW_RESHAPE) {
        for (size_t dim = 0; dim < GGML_MAX_DIMS; dim++) {
            t_meta.ne[dim] = dim < ne.size() ? ne.begin()[dim] : 1;
            if (dim == 0) {
                t_meta.nb[dim] = ggml_type_size(t_meta.type);
            } else if (dim == 1) {
                t_meta.nb[dim] = ggml_row_size(t_meta.type, t_meta.ne[dim-1]);
            } else {
                t_meta.nb[dim] = t_meta.ne[dim-1]*t_meta.nb[dim-1];
            }
        }
    }

    GGML_ASSERT(ggml_nbytes(&t_meta) == ggml_nbytes(cur));

    ggml_backend_buffer_type_t buft = buft_for_tensor(&t_meta);
    if (buft == nullptr) {
        return nullptr;
    }

    // fork: keep CUDA routers compact (BF16, half the bytes) without changing their GGUF file layout or CPU mappings.
    // On by default for Flash-Next (the defaults table sets LLAMA_QWEN_ROUTER_BF16=1); LLAMA_QWEN_ROUTER_BF16=0 keeps F32.
    // Lossless rule: only when every value of the tensor is exactly BF16-representable, and only when the matching
    // F32-order narrow-width kernel is on (so the sums stay in the F32 order); otherwise the tensor stays F32.
    const char * router_bf16 = getenv("LLAMA_QWEN_ROUTER_BF16");
    auto * dev = ggml_backend_buft_get_device(buft);
    auto env_on = [](const char * name) { const char * v = getenv(name); return v && atoi(v) != 0; };
    if (router_bf16 && strcmp(router_bf16, "0") != 0 && get_arch() == LLM_ARCH_QWEN4EXP &&
            tn.tensor == LLM_TENSOR_FFN_GATE_INP && // shared gates need F32 for CUDA fusion
            t_meta.type == GGML_TYPE_F32 && !is_lazy && dev && !ggml_backend_buft_is_host(buft) &&
            strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0 &&
            env_on("GGML_CUDA_FROWS") && env_on("GGML_CUDA_FROWS_BF16_F32_ORDER") &&
            router_bf16_exact_check(tn.str().c_str())) {
        t_meta.type = GGML_TYPE_BF16;
        t_meta.nb[0] = ggml_type_size(t_meta.type);
        for (size_t dim = 1; dim < GGML_MAX_DIMS; ++dim) {
            t_meta.nb[dim] = t_meta.nb[dim - 1] * t_meta.ne[dim - 1];
        }
    }

    // [HCCOMPACT] LLAMA_QWEN_HC_Q8=1 (default off; not exact): Flash-Next hyper-connection projections (the per-layer
    // down / up / inject weights, merged down+inject, and the trunk and MTP head down / up) are BF16 in the file and
    // are read whole on every decode step (~1.2 GiB per token on the 3.8 file). With the flag they are stored on the
    // CUDA device as Q8_0 (an existing type), half the bytes, quantized from the file's BF16 at load. The GGUF and
    // CPU mappings are unchanged. The fused BF16 HC kernels then decline (they take BF16 only) and the mix runs
    // unfused on the Q8_0 matmuls; a Q8_0 form of the fused kernels is NEON_NEEDED (W-FN-HCCOMPACT).
    if (hc_q8_wanted(tn.tensor) && t_meta.type == GGML_TYPE_BF16 && !is_lazy && dev && !ggml_backend_buft_is_host(buft) &&
            strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0 &&
            t_meta.ne[0] % ggml_blck_size(GGML_TYPE_Q8_0) == 0 && ggml_is_contiguous(&t_meta)) {
        t_meta.type = GGML_TYPE_Q8_0;
        t_meta.nb[0] = ggml_type_size(t_meta.type);
        t_meta.nb[1] = ggml_row_size(t_meta.type, t_meta.ne[0]);
        for (size_t dim = 2; dim < GGML_MAX_DIMS; ++dim) {
            t_meta.nb[dim] = t_meta.nb[dim - 1] * t_meta.ne[dim - 1];
        }
    }

    // [MTPQ4] LLAMA_MTP_Q4=1 (default off; draft-side only, changes acceptance, not the verified output): the MTP block
    // matrices (Q5_0 / Q8_0 on the 27B P76 file, 282 MiB) are read on every draft step; stored as Q4_0 they are 4.5 bpw.
    bool mtp_q4 = false;
    if (dev && !is_lazy && !ggml_backend_buft_is_host(buft) &&
            strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0 && mtp_q4_wanted(tn, t_meta)) {
        t_meta.type = GGML_TYPE_Q4_0;
        t_meta.nb[0] = ggml_type_size(t_meta.type);
        t_meta.nb[1] = ggml_row_size(t_meta.type, t_meta.ne[0]);
        for (size_t dim = 2; dim < GGML_MAX_DIMS; ++dim) {
            t_meta.nb[dim] = t_meta.nb[dim - 1] * t_meta.ne[dim - 1];
        }
        mtp_q4 = true;
    }

    // Compact partial MoE drafter Q2_K compression (modes 3/4 in-VRAM zero-PCIe, or 5/6 host-tiered Q2_K):
    // drafter-side only (exact p/q target verification keeps final output unchanged).
    bool compact_draft_q2 = false;
    {
        const uint32_t trunk_l = n_phys_trunk_layers != UINT32_MAX ? n_phys_trunk_layers : hparams.n_layer();
        const bool is_mtp_l = tn.bid >= 0 && (uint32_t) tn.bid >= trunk_l;
        if (!is_lazy && !mtp_q4 && compact_draft_q2_wanted(tn, t_meta, is_mtp_l)) {
            t_meta.type = GGML_TYPE_Q2_K;
            t_meta.nb[0] = ggml_type_size(t_meta.type);
            t_meta.nb[1] = ggml_row_size(t_meta.type, t_meta.ne[0]);
            for (size_t dim = 2; dim < GGML_MAX_DIMS; ++dim) {
                t_meta.nb[dim] = t_meta.nb[dim - 1] * t_meta.ne[dim - 1];
            }
            compact_draft_q2 = true;
        }
    }

    ggml_context * ctx = ctx_for_buft(buft);

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one
    if (flags & TENSOR_DUPLICATED) {
        ggml_tensor * t = ggml_get_tensor(ctx, tn.str().c_str());
        if (t) {
            return t;
        }
    }

    const bool duplicated = flags & TENSOR_DUPLICATED;

    struct ggml_tensor * tensor = ggml_dup_tensor(ctx, &t_meta);
    ggml_set_name(tensor, ggml_get_name(&t_meta));
    if (const ggml_op read_by = llm_tensor_info_for(tn.tensor).op; read_by != GGML_OP_MUL_MAT && read_by != GGML_OP_MUL_MAT_ID) {
        non_matmul_tensors.insert(tensor);
    }
    if (mtp_q4) {
        mtp_q4_tensors.insert(tensor);
    }
    if (compact_draft_q2) {
        compact_draft_q2_tensors.insert(tensor);
    }

    if (duplicated) {
        size_data += ggml_nbytes(&t_meta);
    } else {
        n_created++;
    }

    return tensor;
}

struct ggml_tensor * llama_model_loader::create_tensor_beside(const std::string & name, const struct ggml_tensor * anchor) {
    const struct ggml_tensor * cur = get_tensor_meta(name.c_str());
    if (cur == nullptr) {
        throw std::runtime_error(format("missing tensor '%s'", name.c_str()));
    }
    for (auto & [key, ctx] : ctx_map) {
        if (ggml_get_tensor(ctx.get(), ggml_get_name(anchor)) != anchor) {
            continue;
        }
        struct ggml_tensor * t = ggml_dup_tensor(ctx.get(), cur);
        ggml_set_name(t, name.c_str());
        n_created++;
        return t;
    }
    throw std::runtime_error(format("tensor '%s': no loader context holds '%s'", name.c_str(), ggml_get_name(anchor)));
}

bool llama_model_loader::mtp_q4_wanted(const LLM_TN_IMPL & tn, const ggml_tensor & t_meta) const {
    static const bool on = [] { const char * e = getenv("LLAMA_MTP_Q4"); return e && strcmp(e, "1") == 0; }();
    if (!on || n_phys_trunk_layers == UINT32_MAX || tn.bid < 0 || (uint32_t) tn.bid < n_phys_trunk_layers ||
            tn.suffix == nullptr || strcmp(tn.suffix, "weight") != 0) {
        return false;
    }
    switch (tn.tensor) {
        // the dense projections only: never routers, norms, indexers, experts (already 4-bit on Nano) or the head
        case LLM_TENSOR_ATTN_Q: case LLM_TENSOR_ATTN_K: case LLM_TENSOR_ATTN_V: case LLM_TENSOR_ATTN_QKV:
        case LLM_TENSOR_ATTN_OUT:
        case LLM_TENSOR_FFN_GATE: case LLM_TENSOR_FFN_UP: case LLM_TENSOR_FFN_DOWN:
        case LLM_TENSOR_FFN_GATE_SHEXP: case LLM_TENSOR_FFN_UP_SHEXP: case LLM_TENSOR_FFN_DOWN_SHEXP:
        case LLM_TENSOR_NEXTN_EH_PROJ:
            break;
        default:
            return false;
    }
    switch (t_meta.type) {
        // plain wider-than-4.5-bpw types only (no rotated / slab / EXL3 forms: their decoded rows are not the weights)
        case GGML_TYPE_F16: case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q6_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
            break;
        default:
            return false;
    }
    return ggml_n_dims(&t_meta) == 2 && ggml_is_contiguous(&t_meta) &&
            t_meta.ne[0] % ggml_blck_size(GGML_TYPE_Q4_0) == 0 &&
            ggml_row_size(GGML_TYPE_Q4_0, t_meta.ne[0]) < ggml_row_size(t_meta.type, t_meta.ne[0]);
}

bool llama_model_loader::compact_draft_q2_wanted(const LLM_TN_IMPL & tn, const ggml_tensor & t_meta, bool is_mtp_layer) const {
    const bool want_mtp = (compact_draft_moe_mode == 3 || compact_draft_moe_mode == 5) && load_mtp && is_mtp_layer;
    const bool want_ext = (compact_draft_moe_mode == 4 || compact_draft_moe_mode == 6);
    if ((!want_mtp && !want_ext) || tn.suffix == nullptr || strcmp(tn.suffix, "weight") != 0 ||
            !llama_is_moe_routed_expert_tensor(tn.tensor)) {
        return false;
    }
    // Plain dequantizable non-rotated types only (never trellis/EXL3/slab rotated types).
    if (ggml_ai4_is_unit(t_meta.type) || ggml_exl3_bits(t_meta.type) != 0) {
        return false;
    }
    const auto * tt = ggml_get_type_traits(t_meta.type);
    if (!tt || tt->to_float == nullptr) {
        return false;
    }
    return ggml_is_contiguous(&t_meta) &&
            t_meta.ne[0] % ggml_blck_size(GGML_TYPE_Q2_K) == 0 &&
            ggml_row_size(GGML_TYPE_Q2_K, t_meta.ne[0]) < ggml_row_size(t_meta.type, t_meta.ne[0]);
}

bool llama_model_loader::hc_q8_wanted(const llm_tensor t) const {
    static const bool on = [] { const char * e = getenv("LLAMA_QWEN_HC_Q8"); return e && atoi(e) != 0; }();
    if (!on || get_arch() != LLM_ARCH_QWEN4EXP) {
        return false;
    }
    switch (t) {
        case LLM_TENSOR_HC_ATTN_DOWN:  case LLM_TENSOR_HC_ATTN_UP: case LLM_TENSOR_HC_ATTN_INJECT:
        case LLM_TENSOR_HC_FFN_DOWN:   case LLM_TENSOR_HC_FFN_UP:  case LLM_TENSOR_HC_FFN_INJECT:
        case LLM_TENSOR_HC_ATTN_DOWN_INJECT: case LLM_TENSOR_HC_FFN_DOWN_INJECT:
        case LLM_TENSOR_HC_HEAD_DOWN:  case LLM_TENSOR_HC_HEAD_UP:
        case LLM_TENSOR_NEXTN_HC_HEAD_DOWN: case LLM_TENSOR_NEXTN_HC_HEAD_UP:
            return true;
        default:
            return false;
    }
}

bool llama_model_loader::router_bf16_exact_check(const char * name) const {
    auto it = router_bf16_exact.find(name);
    if (it != router_bf16_exact.end()) {
        return it->second;
    }
    bool exact = false;
    const auto * weight = get_weight(name);
    if (weight && weight->tensor->type == GGML_TYPE_F32 && !files.empty() && !use_direct_io) {
        exact = true;
        auto & file = files.at(weight->idx);
        const size_t total = ggml_nbytes(weight->tensor);
        std::vector<uint32_t> buf(1u << 18); // 1 MiB reads
        file->seek(weight->offs, SEEK_SET);
        for (size_t done = 0; done < total && exact; ) {
            const size_t n = std::min(total - done, buf.size() * sizeof(uint32_t));
            file->read_raw(buf.data(), n);
            for (size_t i = 0; i < n / sizeof(uint32_t); ++i) {
                if (buf[i] & 0xFFFFu) { exact = false; break; }
            }
            done += n;
        }
    }
    if (!exact) {
        LLAMA_LOG_WARN("%s: router '%s' is not exactly BF16-representable, keeping F32\n", __func__, name);
    }
    router_bf16_exact.emplace(name, exact);
    return exact;
}

bool llama_model_loader::try_borrow_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, ggml_tensor * donor) {
    const auto * meta = get_tensor_meta(tn.str().c_str());
    if (no_alloc || files.empty() || !meta || !donor || !donor->buffer || !donor->data || strcmp(meta->name, donor->name) != 0 ||
            meta->type != donor->type || !ggml_are_same_shape(meta, donor) || !ggml_is_contiguous(donor) ||
            ggml_exl3_bits(donor->type) || ggml_type_is_exl3_nt(donor->type) || donor->type == GGML_TYPE_NVFP4 ||
            ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(donor->buffer), donor) != ggml_nbytes(donor)) {
        return false;
    }
    check_tensor_dims(tn.str(), std::vector<int64_t>(ne), true, false);
    const auto & weight = require_weight(tn.str().c_str());
    if (files.at(weight.idx)->read_alignment() != 1) { return false; }
    const size_t bytes = ggml_nbytes(meta);
    // Compare before mapping/loading the helper; keep host scratch bounded to two MiB.
    std::vector<uint8_t> file_bytes(1 << 20), donor_bytes(1 << 20);
    for (size_t offset = 0; offset < bytes; ) {
        const size_t count = std::min(file_bytes.size(), bytes - offset);
        auto & file = files.at(weight.idx);
        file->seek(weight.offs + offset, SEEK_SET);
        file->read_raw(file_bytes.data(), count);
        ggml_backend_tensor_get(donor, donor_bytes.data(), offset, count);
        if (memcmp(file_bytes.data(), donor_bytes.data(), count) != 0) {
            LLAMA_LOG_INFO("%s: %s differs from target; loading its own storage\n", __func__, meta->name);
            return false;
        }
        offset += count;
    }
    ++n_created;
    size_data -= bytes;
    LLAMA_LOG_INFO("%s: borrowing target %s (%s, %.2f MiB); no second weight allocation\n", __func__,
            donor->name, ggml_type_name(donor->type), bytes / 1048576.0);
    return true;
}

void llama_model_loader::done_getting_tensors(bool partial) const {
    std::unordered_set<std::string> created;
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            created.insert(ggml_get_name(t));
        }
    }
    for (const auto & it : ctx_map) {
        for (ggml_tensor * t = ggml_get_first_tensor(it.second.get()); t; t = ggml_get_next_tensor(it.second.get(), t)) {
            if (!ggml_needs_scale(t->type)) {
                continue;
            }
            std::string scale_name = ggml_get_name(t);
            if (scale_name.size() > 7 && scale_name.compare(scale_name.size() - 7, 7, ".weight") == 0) {
                scale_name.resize(scale_name.size() - 7);
            }
            scale_name += ".scale";
            if (!created.count(scale_name) && t->type == GGML_TYPE_F8_E4M3 &&
                    (get_weight(scale_name.c_str()) != nullptr || gguf_find_tensor(metadata, scale_name.c_str()) >= 0)) {
                // [UPSYNC] only an upstream FP8 file whose scale exists but is not read is refused; this fork's NVFP4 / FP8
                // files without a .scale tensor (scale 1, or a scale2 under another name) load as before
                throw std::runtime_error(format("tensor '%s' of type %s has a weight scale '%s' that this architecture does not read",
                    ggml_get_name(t), ggml_type_name(t->type), scale_name.c_str()));
            }
        }
    }

    if (!files.empty()) {
        if (n_created > n_tensors) {
            throw std::runtime_error(format("%s: too many tensors created; expected %d, got %d", __func__, n_tensors, n_created));
        }
        if (n_created < n_tensors) {
            if (!partial) {
                throw std::runtime_error(format("%s: wrong number of tensors; expected %d, got %d", __func__, n_tensors, n_created));
            }
            LLAMA_LOG_INFO("%s: partial load — used %d of %d tensors in the file (rest belong to a sibling model on the same .gguf)\n",
                    __func__, n_created, n_tensors);
        }
    }
    if (n_offload_repack_skipped > 0) {
        LLAMA_LOG_INFO("%s: %zu CPU-overridden weights on GPU layers kept unrepacked so the GPU can offload their large batches (LLAMA_OFFLOAD_KEEP_REPACK=1 to repack)\n",
            __func__, n_offload_repack_skipped);
    }
    if (n_tensors_moved > 0) {
        LLAMA_LOG_DEBUG("%s: tensor '%s' (%s) (and %zu others) cannot be used with preferred buffer type %s, using %s instead\n",
            __func__, first_tensor_moved_name.c_str(), first_tensor_moved_type_name.c_str(), n_tensors_moved - 1,
            ggml_backend_buft_name(first_moved_from_buft), ggml_backend_buft_name(first_moved_to_buft));
    }
}

void llama_model_loader::init_mappings(bool prefetch, llama_mlocks * mlock_mmaps, bool private_dense, bool fit_ram,
        llama_progress_callback progress, void * progress_data, bool private_embd) {
#ifndef _POSIX_MAPPED_FILES
    if (private_dense) {
        LLAMA_LOG_INFO("%s: private dense remapping unavailable on this platform; using normal model mappings\n", __func__);
        private_dense = false;
    }
    private_embd = false;
#endif
    // Populate the same file/offset records used by GGUF, after tensor placement
    // and the no_alloc fit pass. A source can supply raw regions or prepare
    // canonical CPU bytes; unsupported transforms keep the allocated path.
    if (!no_alloc && !source_regions.empty()) {
        std::map<std::string, uint16_t> source_files;
        for (const auto & [tensor, region] : source_regions) {
            uint16_t idx;
            if (!region) {
                if (files.size() > UINT16_MAX) {
                    throw std::runtime_error("too many mapped model files");
                }
                idx = uint16_t(files.size());
                files.push_back(tensor_source->prepare_file(tensor, [&]() {
                    if (progress && !progress(0.0f, progress_data)) {
                        throw std::runtime_error("model load cancelled during weight preparation");
                    }
                }));
            } else {
                auto it = source_files.find(region->path);
                if (it == source_files.end()) {
                    if (files.size() > UINT16_MAX) {
                        throw std::runtime_error("too many mapped model files");
                    }
                    const uint16_t next = uint16_t(files.size());
                    files.emplace_back(new llama_file(region->path.c_str(), "rb"));
                    it = source_files.emplace(region->path, next).first;
                }
                idx = it->second;
            }
            const auto [weight, inserted] = weights_map.emplace(tensor->name,
                llama_tensor_weight(files[idx].get(), idx, region ? region->offset : 0, tensor));
            (void) inserted;
            for (const auto & [key, ctx] : ctx_map) {
                if (key.lazy && ggml_get_tensor(ctx.get(), tensor->name) == tensor) {
                    lazy.add(tensor->name, tensor, &weight->second);
                }
            }
        }
    }
    prefetch_remaining = SIZE_MAX;
    const auto fit_prefetch = [](size_t requested, void * data) noexcept -> size_t {
        auto & remaining = *static_cast<size_t *>(data);
        size_t safe = 0;
        try { safe = llama_mmap_prefetch_budget(llama_moe_arena::available_memory()); }
        catch (...) { /* Unknown RAM disables optional read-ahead. */ }
        if (remaining == SIZE_MAX) {
            LLAMA_LOG_INFO("RAM fit: page prefetch limited to %zu MiB to leave 5 GiB free and reserve RAM for other caches\n", safe / MiB);
        }
        remaining = std::min(remaining, safe);
        return llama_mmap_prefetch_take(remaining, requested);
    };
    // fork (PINHOST): direct experts are read into their own buffer, so their file pages are not prefetched
    std::map<uint32_t, llama_mmap::ranges> ink_ranges;
    for (const ggml_tensor * t : ink_host_tensors) {
        const auto * w = get_weight(ggml_get_name(t));
        if (w != nullptr) {
            ink_ranges[w->idx].emplace_back(w->offs, w->offs + ggml_nbytes(t));
        }
    }
    // note: read_lazy also requires mmap; this condition make sure it's usable even when --load-mode is not set to mmap
    if (use_mmap || lazy.any()) {
        mappings.reserve(files.size());
        mmaps_used.reserve(files.size());
        for (uint32_t idx = 0; idx < files.size(); idx++) {
            const auto & file = files[idx];

            bool is_numa = false;

            auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (dev) {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                auto * is_numa_fn = (decltype(ggml_is_numa) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_is_numa");
                if (is_numa_fn) {
                    // fork: with --numa tp the mapping is only the source of the shard copies, so prefetch it as usual
                    is_numa = is_numa_fn() && llama_numa_tp() == nullptr;
                }
            }

            const bool direct_overlay = (int) idx == overlay_idx && file->has_direct_io();
            const size_t prefetch_size = prefetch && use_mmap && !use_moe_arena && !direct_overlay ? -1 : 0;

            // fork (NVMETIER / MOE-RAM-TIER / PINHOST): excluded ranges are not prefetched into the file mapping
            llama_mmap::ranges excluded = lazy.for_file(idx);
            const bool nvme_tier = llama_moe_nvme_enabled();
            size_t total_file_expert_bytes = 0;
            if (tensor_source == nullptr && !nvme_tier) {
                for (const auto & [name, weight] : weights_map) {
                    if (llama_moe_ram_tier_is_expert_name(name.c_str())) {
                        total_file_expert_bytes += ggml_nbytes(weight.tensor);
                    }
                }
            }
            const bool ram_tier_skip = tensor_source == nullptr && !nvme_tier && llama_moe_ram_tier_should_skip_prefetch(total_file_expert_bytes);
            if (nvme_tier || ram_tier_skip) {
                for (const auto & [name, weight] : weights_map) {
                    if (weight.idx == idx && (nvme_tier ? llama_moe_nvme_is_expert_name(name.c_str())
                                                        : llama_moe_ram_tier_is_expert_name(name.c_str()))) {
                        excluded.emplace_back(weight.offs, weight.offs + ggml_nbytes(weight.tensor));
                    }
                }
            }
            const auto ink = ink_ranges.find(idx);
            if (ink != ink_ranges.end()) {
                excluded.insert(excluded.end(), ink->second.begin(), ink->second.end());
            }
            std::unique_ptr<llama_mmap> mapping = std::make_unique<llama_mmap>(file.get(), prefetch_size, is_numa,
                    excluded, fit_ram ? +fit_prefetch : nullptr, &prefetch_remaining);
            if (private_dense) {
                for (const char * name : { "token_embd.weight", "output.weight" }) {
                    auto found = weights_map.find(name);
                    if (found != weights_map.end() && found->second.idx == idx) {
                        const auto & weight = found->second;
                        mapping->remap_private_writable(file.get(), weight.offs, weight.offs + ggml_nbytes(weight.tensor));
                        if (std::strcmp(name, "token_embd.weight") == 0) {
                            token_embd_remapped_private = true;
                        }
                        LLAMA_LOG_INFO("%s: private dense mapping %s for borrowed CUDA host residency; file unchanged\n", __func__, name);
                    }
                }
            } else if (private_embd) {
                auto found = weights_map.find("token_embd.weight");
                if (found != weights_map.end() && found->second.idx == idx) {
                    const auto & weight = found->second;
                    try {
                        mapping->remap_private_writable(file.get(), weight.offs, weight.offs + ggml_nbytes(weight.tensor));
                        token_embd_remapped_private = true;
                        LLAMA_LOG_INFO("%s: [EMBD_HOST] private writable mapping for token_embd.weight (%.1f MiB); file unchanged\n",
                                __func__, ggml_nbytes(weight.tensor) / 1048576.0);
                    } catch (const std::exception & e) {
                        LLAMA_LOG_WARN("%s: [EMBD_HOST] private remap failed for token_embd.weight (%s); keeping shared read-only mapping\n",
                                __func__, e.what());
                    }
                }
            }
            mmaps_used.emplace_back(mapping->size(), 0);
#ifdef _WIN32
            mmap_live_host.emplace_back(); // filled as tensors are bound to their buffers ([WINRELEASE] below)
            mmaps_mlocked = mmaps_mlocked || (mlock_mmaps != nullptr);
#endif
            if (mlock_mmaps) {
                std::unique_ptr<llama_mlock> mlock_mmap(new llama_mlock());
                mlock_mmap->init(mapping->addr());
                mlock_mmaps->emplace_back(std::move(mlock_mmap));
            }
            mappings.emplace_back(std::move(mapping));
        }
    }

    if (tensor_source == nullptr) {
        // compute the total size of all tensors for progress reporting
        for (const auto & it : weights_map) {
            size_data += ggml_nbytes(it.second.tensor);
        }
    }
}

using mapping_ranges = std::vector<llama_model_loader::mapping_range>;

// merge a list of [first, last) ranges into a sorted, non-overlapping list
static mapping_ranges merge_ranges(mapping_ranges ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

    mapping_ranges res;
    for (const auto & range : ranges) {
        if (!res.empty() && range.first <= res.back().last) {
            res.back().last = std::max(res.back().last, range.last);
        } else {
            res.push_back(range);
        }
    }

    return res;
}

// subtract the sorted, non-overlapping ranges 'sub' from 'a'
static mapping_ranges sub_ranges(const mapping_ranges & a, const mapping_ranges & sub) {
    mapping_ranges res;

    for (const auto & x : a) {
        size_t cur = x.first;
        for (const auto & y : sub) {
            if (y.last <= cur || y.first >= x.last) {
                continue;
            }
            if (y.first > cur) {
                res.push_back({ cur, y.first });
            }
            cur = std::max(cur, y.last);
        }
        if (cur < x.last) {
            res.push_back({ cur, x.last });
        }
    }

    return res;
}

std::vector<llama_model_loader::mapping_range> llama_model_loader::get_mapping_ranges(uint32_t idx, ggml_context * ctx) const {
    GGML_ASSERT(idx < mappings.size());

    // data of this context, and data of the other contexts that share the same file
    // a weight that is mapped in several contexts (e.g. the token embedding) is not foreign data
    std::unordered_set<const llama_tensor_weight *> own;
    mapping_ranges own_ranges;
    mapping_ranges other;

    for (ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor; tensor = ggml_get_next_tensor(ctx, tensor)) {
        const auto * weight = get_weight(ggml_get_name(tensor));
        if (!weight || weight->idx != idx || arena_tensors.count(tensor) || ink_host_tensors.count(tensor)) {
            continue;
        }
        own.insert(weight);
        own_ranges.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
    }

    for (const auto & it : ctx_map) {
        if (!it.second || it.second.get() == ctx) {
            continue;
        }

        for (ggml_tensor * tensor = ggml_get_first_tensor(it.second.get()); tensor; tensor = ggml_get_next_tensor(it.second.get(), tensor)) {
            const auto * weight = get_weight(ggml_get_name(tensor));
            if (!weight || weight->idx != idx || own.count(weight) || ink_host_tensors.count(tensor)) {
                continue;
            }
            other.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });
        }
    }

    return sub_ranges(merge_ranges(std::move(own_ranges)), merge_ranges(std::move(other)));
}

void llama_model_loader::unmap_weight(const llama_tensor_weight & w) const {
    if (!use_mmap) { return; }
    mappings.at(w.idx)->unmap_fragment(w.offs, w.offs + ggml_nbytes(w.tensor));
}

const void * llama_model_loader::load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const {
    GGML_ASSERT(offs + size <= ggml_nbytes(w.tensor));

    const void * data = buf;

    if (use_mmap) {
        data = (const uint8_t *) mappings.at(w.idx)->addr() + w.offs + offs;
    } else {
        GGML_ASSERT(buf != nullptr);
        GGML_ASSERT(w.idx < files.size());
        const auto & file = files.at(w.idx);
        file->seek(w.offs + offs, SEEK_SET);
        file->read_raw(buf, size);
    }

    if (check_tensors && !validate_tensor_data(w.tensor, data, size)) {
        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(w.tensor)));
    }

    return data;
}

bool llama_model_loader::load_all_data(
        struct ggml_context * ctx,
        std::vector<ggml_backend_buffer_t> & bufs,
        llama_mlocks * lmlocks,
        llama_progress_callback progress_callback,
        void * progress_callback_user_data) {
    if (files.empty()) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (progress_callback &&
                    !progress_callback(size_data == 0 ? 0.0f : (float) size_done / size_data,
                                       progress_callback_user_data)) {
                return false;
            }
            if (tensor_source != nullptr) {
                tensor_source->load(t);
            } else {
                set_tensor_data(t, set_tensor_data_ud);
            }
            size_done += ggml_nbytes(t);
        }
        if (size_done >= size_data && progress_callback) {
            return progress_callback(1.0f, progress_callback_user_data);
        }
        return true;
    }
    GGML_ASSERT(size_data != 0 && "call init_mappings() first");

    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;

    // 4 staging buffers for async uploads, each sized 1MB seems to be a good default for single NVMe drives.
    // NVMe raid configurations might require more / larger buffers.
    const size_t n_buffers = overlay_idx >= 0 ? 2 : 4;

    size_t alignment = 1;
    for (const auto & file : files) {
        alignment = std::max(file->read_alignment(), alignment);
    }

    // Buffer size: balance between memory usage and I/O efficiency
    const size_t buffer_size = alignment != 1 ? LLAMA_DIRECT_IO_BUFFER_SIZE + 2 * alignment : 1 * 1024 * 1024;

    std::vector<ggml_backend_buffer_t> host_buffers;
    std::vector<ggml_backend_event_t> events;
    std::vector<void *> host_ptrs;
    size_t buffer_idx = 0; // buffer to use for async loads
    struct dio_bounce_deleter { void operator()(void * p) const { llama_aligned_free(p); } };
    std::unique_ptr<void, dio_bounce_deleter> dio_bounce; // plain bounce for O_DIRECT reads (never pinned)
    size_t dio_bounce_align = 0;
    ggml_backend_t upload_backend = [&](const char * func) -> ggml_backend_t {
        const bool direct_overlay = overlay_idx >= 0 && files.at(overlay_idx)->has_direct_io();
        if (tensor_source || (use_mmap && !direct_overlay) || check_tensors) {
            return nullptr;
        }
        // When not using mmaped io use async uploads from pinned memory to GPU memory.
        // First determine if the backend supports the necessary features for async uploads.
        auto * buf = bufs.empty() ? nullptr : bufs[0];
        if (!buf) {
            LLAMA_LOG_DEBUG("%s: no buffer found for async uploads\n", func);
            return nullptr;
        }

        auto * buft = ggml_backend_buffer_get_type(buf);
        auto * dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            LLAMA_LOG_DEBUG("%s: no device found for buffer type %s for async uploads\n", func,
                ggml_backend_buft_name(buft));
            return nullptr;
        }

        if (buft != ggml_backend_dev_buffer_type(dev)) {
            LLAMA_LOG_DEBUG("%s: buffer type %s is not the default buffer type for device %s for async uploads\n", func,
                ggml_backend_buft_name(buft), ggml_backend_dev_name(dev));
            return nullptr;
        }

        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.host_buffer || !props.caps.events) {
            LLAMA_LOG_DEBUG("%s: device %s does not support async, host buffers or events\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        auto * host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (!host_buft) {
            LLAMA_LOG_DEBUG("%s: no host buffer type found for device %s\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        // If the backend is supported, create pinned memory buffers and events for synchronisation.
        for (size_t idx = 0; idx < n_buffers; ++idx) {
            auto * buf = ggml_backend_buft_alloc_buffer(host_buft, buffer_size);

            if (!buf) {
                LLAMA_LOG_DEBUG("%s: failed to allocate host buffer for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            host_buffers.emplace_back(buf);
            host_ptrs.emplace_back(ggml_backend_buffer_get_base(buf));

            auto * event = ggml_backend_event_new(dev);
            if (!event) {
                LLAMA_LOG_DEBUG("%s: failed to create event for async uploads for device %s\n", func,
                    ggml_backend_dev_name(dev));
                return nullptr;
            }

            events.emplace_back(event);
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LLAMA_LOG_DEBUG("%s: failed to initialize backend for device %s for async uploads\n", func,
                ggml_backend_dev_name(dev));
            return nullptr;
        }

        return backend;
    }(__func__);

    if (upload_backend) {
        LLAMA_LOG_DEBUG("%s: using async uploads for device %s, buffer type %s, backend %s\n", __func__,
            ggml_backend_dev_name(ggml_backend_get_device(upload_backend)),
            ggml_backend_buft_name(ggml_backend_buffer_get_type(bufs[0])),
            ggml_backend_name(upload_backend));
    }

    std::vector<ggml_tensor *> tensors;
    for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
        tensors.push_back(cur);
    }

    const auto load_start = std::chrono::steady_clock::now();
    double preread_seconds = 0;
    size_t preread_bytes = 0, upload_bytes = 0;
#ifdef __linux__
    // LOADFAST (opt-in LLAMA_LOAD_PREREAD=1): tensors copied from the mapping into device buffers
    // are read single-threaded through page faults below. Read their file ranges into the page
    // cache first with parallel reads so the copies below find the bytes in RAM. Bytes unchanged.
    if (const char * pre = getenv("LLAMA_LOAD_PREREAD"); pre && atoi(pre) != 0 && use_mmap) {
        const auto pre_start = std::chrono::steady_clock::now();
        struct range { int fd; size_t first, last; };
        std::vector<range> ranges;
        for (auto * cur : tensors) {
            const auto * weight = get_weight(ggml_get_name(cur));
            if (!weight || arena_tensors.count(cur) || lazy.has(cur) || !cur->buffer || ggml_backend_buffer_is_host(cur->buffer)) { continue; }
            if (weight->idx == overlay_idx && files.at(weight->idx)->has_direct_io()) { continue; }
            const int fd = files.at(weight->idx)->file_id();
            const size_t chunk = (size_t) 8 << 20;
            for (size_t a = weight->offs; a < weight->offs + ggml_nbytes(cur); a += chunk) {
                ranges.push_back({ fd, a, std::min(weight->offs + ggml_nbytes(cur), a + chunk) });
            }
        }
        std::atomic<size_t> next{0}, got_total{0};
        auto worker = [&]() {
            std::vector<char> scratch((size_t) 8 << 20);
            for (size_t k = next++; k < ranges.size(); k = next++) {
                const auto & r = ranges[k];
                size_t got = 0;
                while (got < r.last - r.first) {
                    const ssize_t n = pread(r.fd, scratch.data(), std::min(scratch.size(), r.last - r.first - got), (off_t) (r.first + got));
                    if (n < 0 && errno == EINTR) { continue; }
                    if (n <= 0) { break; }
                    got += (size_t) n;
                }
                got_total += got;
            }
        };
        std::vector<std::thread> pool;
        const int n_threads = ranges.size() > 1 ? 8 : 0;
        for (int i = 0; i < n_threads; ++i) { pool.emplace_back(worker); }
        for (auto & t : pool) { t.join(); }
        preread_bytes = got_total.load();
        preread_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - pre_start).count();
    }
#endif

    // without mmap, tensors in non-host buffers are staged through a temporary buffer sized like the tensor
    // load them biggest-first so the largest staging buffer is allocated while the fewest weights are resident
    if (!use_mmap) {
        std::stable_sort(tensors.begin(), tensors.end(), [](const ggml_tensor * a, const ggml_tensor * b) {
            const bool staged_a = a->buffer && !ggml_backend_buffer_is_host(a->buffer);
            const bool staged_b = b->buffer && !ggml_backend_buffer_is_host(b->buffer);
            if (staged_a != staged_b) {
                return staged_a;
            }
            return staged_a && ggml_nbytes(a) > ggml_nbytes(b);
        });
    }

    // fork (SWP-LOADFAST, opt-in LLAMA_LOAD_PARALLEL=N): host-buffer tensors that the loop below reads with read()
    // (no mapping: --load-mode none and the Nano anonymous load, where the host experts are most of the file) are read by N
    // pread workers in the background while the loop uploads the device tensors; the loop waits for each one where it
    // used to read it. Same bytes at the same addresses; validation and progress stay in the loop. Off = old path.
    std::unique_ptr<llama_load_parallel> par_read;
    std::unordered_map<const ggml_tensor *, size_t> par_job;
    const auto par_start = std::chrono::steady_clock::now();
    if (const int n_par = llama_load_parallel_threads(); n_par > 1 && tensor_source == nullptr) {
        std::vector<llama_load_parallel::job> jobs;
        for (auto * cur : tensors) {
            const auto * weight = get_weight(ggml_get_name(cur));
            if (!weight || arena_tensors.count(cur) || !cur->buffer || !cur->data || !ggml_backend_buffer_is_host(cur->buffer)) { continue; }
            if (cur->type == GGML_TYPE_BF16 && weight->tensor->type == GGML_TYPE_F32) { continue; } // router conversion (never host)
            if (cur->type == GGML_TYPE_Q8_0 && weight->tensor->type == GGML_TYPE_BF16) { continue; } // HC compaction (never host)
            // the loop's route: from_mapping = (use_mmap || lazy) && !direct_overlay && !ink_host (direct_overlay is never host)
            if ((use_mmap || lazy.has(cur)) && !ink_host_tensors.count(cur)) { continue; }
            const auto & file = files.at(weight->idx);
            if (file->has_direct_io()) { continue; } // O_DIRECT needs aligned reads: keep read_raw
            par_job[cur] = jobs.size();
            jobs.push_back({ file->file_id(), weight->offs, cur->data, ggml_nbytes(cur) });
        }
        if (jobs.size() > 1) {
            par_read = std::make_unique<llama_load_parallel>(std::move(jobs), n_par);
            LLAMA_LOG_INFO("%s: [LOADFAST] %zu host tensors read by %d parallel readers (LLAMA_LOAD_PARALLEL)\n", __func__,
                    par_read->n_jobs(), n_par);
        } else {
            par_job.clear();
        }
    }

    size_t router_bf16_bytes = 0;
    size_t router_bf16_count = 0;
    size_t hc_q8_bytes = 0;
    size_t hc_q8_count = 0;
    size_t mtp_q4_bytes = 0;
    size_t mtp_q4_count = 0;
    // staging buffer for non-host buffers without async uploads, reused because a fresh allocation per tensor page faults on every load
    // allocated from the CPU buffer type, which uses vm_allocate on Apple platforms, so freeing it returns its pages to the OS right away
    ggml_backend_buffer_ptr read_buf;
    for (struct ggml_tensor * cur : tensors) {
        if (tensor_source != nullptr && !source_regions.count(cur)) {
            if (progress_callback &&
                    !progress_callback(size_data == 0 ? 0.0f : (float) size_done / size_data, progress_callback_user_data)) {
                return false;
            }
            tensor_source->load(cur);
            size_done += ggml_nbytes(cur);
            continue;
        }
        const auto * weight = get_weight(ggml_get_name(cur));
        if (weight == nullptr) {
            // this can happen with split experts models
            continue;
        }

        if (progress_callback) {
            if (!progress_callback((float) size_done / size_data, progress_callback_user_data)) {
                return false;
            }
        }

        if (arena_tensors.count(cur)) { continue; }
        size_t n_size = ggml_nbytes(cur);

        if (cur->type == GGML_TYPE_BF16 && weight->tensor->type == GGML_TYPE_F32) {
            if (!cur->data || !cur->buffer || ggml_backend_buffer_is_host(cur->buffer) ||
                    ggml_nelements(cur) != ggml_nelements(weight->tensor)) {
                throw std::runtime_error(format("invalid BF16 router allocation for '%s'", cur->name));
            }
            const size_t source_size = ggml_nbytes(weight->tensor);
            std::vector<float> staging(use_mmap ? 0 : ggml_nelements(cur));
            const auto * source = static_cast<const float *>(load_data_range(*weight, 0, source_size, staging.data()));
            std::vector<ggml_bf16_t> converted(ggml_nelements(cur));
            ggml_fp32_to_bf16_row(source, converted.data(), ggml_nelements(cur));
            ggml_backend_tensor_set(cur, converted.data(), 0, n_size);
            size_done += source_size;
            router_bf16_bytes += source_size - n_size;
            ++router_bf16_count;
            continue;
        }

        // [HCCOMPACT] a BF16 file tensor that create_tensor placed as Q8_0 (LLAMA_QWEN_HC_Q8=1): quantize row by row
        if (cur->type == GGML_TYPE_Q8_0 && weight->tensor->type == GGML_TYPE_BF16) {
            const int64_t n_per_row = cur->ne[0];
            const int64_t nrows     = ggml_nelements(cur) / n_per_row;
            if (!cur->data || !cur->buffer || ggml_backend_buffer_is_host(cur->buffer) ||
                    ggml_nelements(cur) != ggml_nelements(weight->tensor) || weight->tensor->ne[0] != n_per_row) {
                throw std::runtime_error(format("invalid Q8_0 HC allocation for '%s'", cur->name));
            }
            const size_t source_size = ggml_nbytes(weight->tensor);
            std::vector<ggml_bf16_t> staging(use_mmap ? 0 : ggml_nelements(cur));
            const auto * source = static_cast<const ggml_bf16_t *>(load_data_range(*weight, 0, source_size, staging.data()));
            std::vector<float> f32(ggml_nelements(cur));
            ggml_bf16_to_fp32_row(source, f32.data(), ggml_nelements(cur));
            std::vector<uint8_t> q(n_size);
            const size_t written = ggml_quantize_chunk(GGML_TYPE_Q8_0, f32.data(), q.data(), 0, nrows, n_per_row, nullptr);
            GGML_ASSERT(written == n_size);
            ggml_backend_tensor_set(cur, q.data(), 0, n_size);
            size_done += source_size;
            hc_q8_bytes += source_size - n_size;
            ++hc_q8_count;
            continue;
        }

        // [MTPQ4] an MTP block matrix that create_tensor placed as Q4_0 (LLAMA_MTP_Q4=1): dequantize, quantize row by row
        if (mtp_q4_tensors.count(cur) && weight->tensor->type != cur->type) {
            const int64_t n_per_row = cur->ne[0];
            const int64_t nrows     = ggml_nelements(cur) / n_per_row;
            const auto *  tt        = ggml_get_type_traits(weight->tensor->type);
            if (!cur->data || !cur->buffer || ggml_backend_buffer_is_host(cur->buffer) || tt->to_float == nullptr ||
                    ggml_nelements(cur) != ggml_nelements(weight->tensor) || weight->tensor->ne[0] != n_per_row) {
                throw std::runtime_error(format("invalid Q4_0 MTP allocation for '%s'", cur->name));
            }
            const size_t source_size = ggml_nbytes(weight->tensor);
            std::vector<uint8_t> staging(use_mmap ? 0 : source_size);
            const auto * source = static_cast<const uint8_t *>(load_data_range(*weight, 0, source_size, staging.data()));
            // 64 rows at a time: Q4_0 rows are independent, so the bytes match a whole-tensor quantize
            const int64_t chunk   = 64;
            const size_t  src_row = ggml_row_size(weight->tensor->type, n_per_row);
            const size_t  dst_row = ggml_row_size(GGML_TYPE_Q4_0, n_per_row);
            std::vector<float>   f32(chunk * n_per_row);
            std::vector<uint8_t> q(n_size);
            size_t written = 0;
            for (int64_t r0 = 0; r0 < nrows; r0 += chunk) {
                const int64_t nr = std::min(chunk, nrows - r0);
                for (int64_t r = 0; r < nr; ++r) {
                    tt->to_float(source + (r0 + r) * src_row, f32.data() + r * n_per_row, n_per_row);
                }
                written += ggml_quantize_chunk(GGML_TYPE_Q4_0, f32.data(), q.data() + r0 * dst_row, 0, nr, n_per_row, nullptr);
            }
            GGML_ASSERT(written == n_size);
            ggml_backend_tensor_set(cur, q.data(), 0, n_size);
            size_done += source_size;
            mtp_q4_bytes += source_size - n_size;
            ++mtp_q4_count;
            LLAMA_LOG_DEBUG("%s: [MTPQ4] %s %s -> q4_0\n", __func__, cur->name, ggml_type_name(weight->tensor->type));
            continue;
        }

        // [COMPACT-MOE-DRAFTER Q2_K] re-quantize drafter routed expert tensor row-by-row in parallel (in-VRAM or host-tiered)
        if (compact_draft_q2_tensors.count(cur) && weight->tensor->type != cur->type) {
            const int64_t n_per_row = cur->ne[0];
            const int64_t nrows     = ggml_nelements(cur) / n_per_row;
            const auto *  tt        = ggml_get_type_traits(weight->tensor->type);
            if (!cur->data || !cur->buffer || tt == nullptr || tt->to_float == nullptr ||
                    ggml_nelements(cur) != ggml_nelements(weight->tensor) || weight->tensor->ne[0] != n_per_row) {
                throw std::runtime_error(format("invalid Q2_K compact drafter allocation for '%s'", cur->name));
            }
            const size_t source_size = ggml_nbytes(weight->tensor);
            std::vector<uint8_t> staging(use_mmap ? 0 : source_size);
            const auto * source = static_cast<const uint8_t *>(load_data_range(*weight, 0, source_size, staging.data()));
            const size_t src_row = ggml_row_size(weight->tensor->type, n_per_row);
            const size_t dst_row = ggml_row_size(GGML_TYPE_Q2_K, n_per_row);
            const bool direct_host = ggml_backend_buffer_is_host(cur->buffer);
            std::vector<uint8_t> q_buf(direct_host ? 0 : n_size);
            uint8_t * dst_base = direct_host ? static_cast<uint8_t *>(cur->data) : q_buf.data();

            const unsigned hw = std::thread::hardware_concurrency();
            const int64_t n_thr = std::max<int64_t>(1, std::min<int64_t>((int64_t) (hw > 0 ? hw : 4), std::min<int64_t>(8, nrows)));
            auto quant_slice = [&](int64_t r_beg, int64_t r_end) {
                const int64_t chunk = 64;
                std::vector<float> f32((size_t) std::min(chunk, r_end - r_beg) * (size_t) n_per_row);
                for (int64_t r0 = r_beg; r0 < r_end; r0 += chunk) {
                    const int64_t nr = std::min(chunk, r_end - r0);
                    for (int64_t r = 0; r < nr; ++r) {
                        tt->to_float(source + (size_t) (r0 + r) * src_row, f32.data() + (size_t) r * (size_t) n_per_row, n_per_row);
                    }
                    ggml_quantize_chunk(GGML_TYPE_Q2_K, f32.data(), dst_base + (size_t) r0 * dst_row, 0, nr, n_per_row, nullptr);
                }
            };
            if (n_thr > 1) {
                std::vector<std::thread> workers;
                workers.reserve((size_t) n_thr);
                for (int64_t t = 0; t < n_thr; ++t) {
                    const int64_t r_beg = (nrows * t) / n_thr;
                    const int64_t r_end = (nrows * (t + 1)) / n_thr;
                    workers.emplace_back(quant_slice, r_beg, r_end);
                }
                for (auto & w : workers) { w.join(); }
            } else {
                quant_slice(0, nrows);
            }
            if (!direct_host) {
                ggml_backend_tensor_set(cur, q_buf.data(), 0, n_size);
            }
            size_done += source_size;
            LLAMA_LOG_INFO("%s: [COMPACT-MOE-DRAFTER] compressed %s %s -> q2_K (%.1f -> %.1f MiB, %s)\n",
                    __func__, cur->name, ggml_type_name(weight->tensor->type),
                    source_size / 1048576.0, n_size / 1048576.0,
                    direct_host ? "pinned host RAM" : "in-VRAM zero-PCIe");
            continue;
        }

        // fork: stream bank weights through the bounded pinned buffers, even when the base model uses mmap.
        const bool direct_overlay = weight->idx == overlay_idx && files.at(weight->idx)->has_direct_io() &&
                cur->buffer && !ggml_backend_buffer_is_host(cur->buffer);
        if (direct_overlay && !upload_backend && !check_tensors) {
            throw std::runtime_error("bank direct reads require a backend with pinned async uploads");
        }
        const bool from_mapping = (use_mmap || lazy.has(cur)) && !direct_overlay && !ink_host_tensors.count(cur);

        if (from_mapping) {
            const auto & mapping = mappings.at(weight->idx);
            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;

            // the tensors of a file can be spread across several buffers - find the one containing this tensor's data
            ggml_backend_buffer_t buf_mmap = nullptr;
            for (const auto & buf : bufs) {
                const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(buf);
                if (base && base <= data && data + n_size <= base + ggml_backend_buffer_get_size(buf)) {
                    buf_mmap = buf;
                    break;
                }
            }

            if (check_tensors && tensor_source == nullptr) {
                validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {
                    return std::make_pair(cur, validate_tensor_data(cur, data, n_size));
                }));
            }

            GGML_ASSERT(buf_mmap || cur->data); // either we have a buffer to allocate the tensor in, or it is already allocated
            if (buf_mmap && cur->data == nullptr) {
                ggml_backend_tensor_alloc(buf_mmap, cur, data);
                if (tensor_source != nullptr) {
                    tensor_source->load(cur, true);
                }

                // locking a lazy tensor would fault all of it in, which is what lazy avoids
                if (lmlocks && !lazy.has(cur)) {
                    const auto & lmlock = lmlocks->at(weight->idx);
                    lmlock->grow_to(weight->offs + n_size);
                }

                auto & mmap_used = mmaps_used[weight->idx];
                mmap_used.first  = std::min(mmap_used.first,  weight->offs);
                mmap_used.second = std::max(mmap_used.second, weight->offs + n_size);

#ifdef _WIN32
                // [WINRELEASE] any tensor bound directly to buf_mmap reads through this mapping's view for the
                // life of the model: record its range so the end-of-load release never unmaps a live view.
                mmap_live_host[weight->idx].push_back({ weight->offs, weight->offs + n_size });
#endif
            } else {
                ggml_backend_tensor_set(cur, data, 0, n_size);
                if (tensor_source != nullptr) {
                    tensor_source->load(cur, true);
                }
                upload_bytes += n_size;
            }
        } else {
            const auto & file = files.at(weight->idx);

            if (ggml_backend_buffer_is_host(cur->buffer)) {
                if (const auto it = par_job.find(cur); par_read && it != par_job.end()) {
                    par_read->wait(it->second); // SWP-LOADFAST: read in the background (same bytes)
                } else {
                    file->seek(weight->offs, SEEK_SET);
                    file->read_raw(cur->data, n_size);
                }
                if (tensor_source != nullptr) {
                    tensor_source->load(cur, true);
                } else if (check_tensors) {
                    validation_result.emplace_back(std::async(std::launch::async, [cur, n_size] {
                        return std::make_pair(cur, validate_tensor_data(cur, cur->data, n_size));
                    }));
                }
            } else {
                // If upload_backend is valid load the tensor in chunks to pinned memory and upload the buffers asynchronously to the GPU.
                if (upload_backend) {
                    size_t offset = weight->offs;
                    alignment = file->read_alignment();
                    const size_t chunk_size = alignment != 1 ? LLAMA_DIRECT_IO_BUFFER_SIZE : buffer_size;
                    size_t aligned_offset = offset & ~(alignment - 1);
                    size_t offset_from_alignment = offset - aligned_offset;
                    file->seek(aligned_offset, SEEK_SET);

                    // Calculate aligned read boundaries
                    size_t read_start = aligned_offset;
                    size_t read_end = (offset + n_size + alignment - 1) & ~(alignment - 1);

                    size_t bytes_read = 0;
                    size_t data_read = 0;  // Actual tensor data copied (excluding padding)

                    // safety: O_DIRECT reads (--load-mode dio, a direct overlay) land in one plain, never pinned or
                    // registered, aligned bounce buffer of LLAMA_DIRECT_IO_BUFFER_SIZE, reused for every chunk, then memcpy
                    const bool direct_read = file->has_direct_io();
                    if (direct_read && (!dio_bounce || dio_bounce_align < alignment)) {
                        const size_t bounce_align = std::max<size_t>(alignment, 4096);
                        void * raw = llama_aligned_alloc(bounce_align, LLAMA_DIRECT_IO_BUFFER_SIZE);
                        if (!raw) {
                            throw std::runtime_error("cannot allocate the direct-read bounce buffer");
                        }
                        dio_bounce.reset(raw);
                        dio_bounce_align = bounce_align;
                    }

                    while (bytes_read < read_end - read_start) {
                        size_t read_size = std::min<size_t>(chunk_size, read_end - read_start - bytes_read);

                        // Align the destination pointer within the pinned buffer
                        uintptr_t ptr_dest_aligned = (reinterpret_cast<uintptr_t>(host_ptrs[buffer_idx]) + alignment - 1) & ~(alignment - 1);

                        // Wait for previous upload to complete before reusing buffer
                        ggml_backend_event_synchronize(events[buffer_idx]);

                        // Read aligned chunk from file
                        if (direct_read) {
                            file->read_raw_bounced(reinterpret_cast<void *>(ptr_dest_aligned), read_size,
                                                   dio_bounce.get(), LLAMA_DIRECT_IO_BUFFER_SIZE);
                        } else {
                            file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), read_size);
                        }
                        if (direct_overlay && !file->has_direct_io()) {
                            throw std::runtime_error("bank direct read fell back to buffered I/O");
                        }

                        // Calculate actual data portion (excluding alignment padding)
                        uintptr_t ptr_data = ptr_dest_aligned;
                        size_t data_to_copy = read_size;

                        // Skip alignment padding at start of first chunk
                        if (bytes_read == 0) {
                            ptr_data += offset_from_alignment;
                            data_to_copy -= offset_from_alignment;
                        }

                        // Trim alignment padding at end of last chunk
                        if (aligned_offset + bytes_read + read_size > offset + n_size) {
                            data_to_copy -= (read_end - (offset + n_size));
                        }

                        // Async upload actual data to GPU
                        ggml_backend_tensor_set_async(upload_backend, cur,
                                                      reinterpret_cast<void *>(ptr_data), data_read, data_to_copy);
                        ggml_backend_event_record(events[buffer_idx], upload_backend);

                        data_read += data_to_copy;
                        bytes_read += read_size;

                        ++buffer_idx;
                        buffer_idx %= n_buffers;
                    }
                } else {
                    // with direct IO read the aligned range around the tensor and use the data inside it, so no bounce buffer is needed
                    const size_t align          = file->read_alignment();
                    const size_t aligned_offset = weight->offs & ~(align - 1);
                    const size_t pad            = weight->offs - aligned_offset;
                    const size_t read_size      = (pad + n_size + align - 1) & ~(align - 1);
                    const size_t buf_size       = read_size + align - 1;

                    // tensors come biggest-first: shrink the buffer when it gets too large, so peak memory stays close to one tensor
                    const size_t read_buf_size = read_buf ? ggml_backend_buffer_get_size(read_buf.get()) : 0;
                    if (!read_buf || read_buf_size < buf_size || read_buf_size > 2*buf_size) {
                        // free the old buffer first, so only one is alive
                        read_buf.reset();
                        read_buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), buf_size));
                        if (!read_buf) {
                            throw std::runtime_error(format("failed to allocate a %zu-byte staging buffer", buf_size));
                        }
                    }
                    uint8_t * read_dst = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(read_buf.get()), align);
                    file->seek(aligned_offset, SEEK_SET);
                    file->read_raw_unsafe(read_dst, read_size);

                    const uint8_t * data = read_dst + pad;
                    ggml_backend_tensor_set(cur, data, 0, n_size);
                    if (check_tensors && !validate_tensor_data(cur, data, n_size)) {
                        throw std::runtime_error(format("tensor '%s' has invalid data", ggml_get_name(cur)));
                    }
                }
            }
        }

        size_done += n_size;
    }

    if (mtp_q4_count) {
        LLAMA_LOG_INFO("%s: [MTPQ4] LLAMA_MTP_Q4: %zu MTP block matrices stored as Q4_0 on CUDA (draft only), %.2f MiB less weight storage\n",
                __func__, mtp_q4_count, mtp_q4_bytes / 1048576.0);
    }
    if (hc_q8_count) {
        LLAMA_LOG_INFO("%s: LLAMA_QWEN_HC_Q8: %zu HC tensors stored as Q8_0 on CUDA, %.2f MiB less weight storage\n",
                __func__, hc_q8_count, hc_q8_bytes / 1048576.0);
    }
    if (router_bf16_count) {
        LLAMA_LOG_INFO("%s: BF16 router storage (exact, F32 sum order): %zu CUDA tensors, %.2f MiB less weight storage\n",
                __func__, router_bf16_count, router_bf16_bytes / 1048576.0);
    }

    // free temporary resources used for async uploads
    for (auto * event : events) {
        ggml_backend_event_synchronize(event);
        ggml_backend_event_free(event);
    }
    if (par_read) {
        par_read->wait_all();
        LLAMA_LOG_INFO("%s: [LOADFAST] parallel host reads %.2f MiB, load loop done %.2f s after they started\n", __func__,
                par_read->bytes_read() / 1048576.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - par_start).count());
    }
    if (upload_bytes || preread_bytes) {
        LLAMA_LOG_INFO("%s: [LOADFAST] copied %.2f MiB from the mapping into device buffers in %.2f s (parallel pre-read %.2f MiB in %.2f s)\n",
                __func__, upload_bytes / 1048576.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - load_start).count(),
                preread_bytes / 1048576.0, preread_seconds);
    }
    for (auto * buf : host_buffers) {
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_free(upload_backend);

    // check validation results
    bool validation_failed = false;
    for (auto & future : validation_result) {
        auto result = future.get();
        if (!result.second) {
            LLAMA_LOG_ERROR("%s: tensor '%s' has invalid data\n", __func__, ggml_get_name(result.first));
            validation_failed = true;
        }
    }
    if (validation_failed) {
        throw std::runtime_error("found tensors with invalid data");
    }

    // check if this is the last call and do final cleanup
    if (size_done >= size_data) {
#ifndef _WIN32
        // unmap offloaded tensors and metadata (on Windows, [WINRELEASE] below handles guarded whole-view release)
        if (use_mmap) {
            for (uint32_t idx = 0; idx < mappings.size(); idx++) {
                const auto & mmap_used = mmaps_used.at(idx);
                auto & mapping = mappings.at(idx);
                mapping->unmap_fragment(0, mmap_used.first);
                if (mmap_used.second != 0) {
                    mapping->unmap_fragment(mmap_used.second, mapping->size());
                }
            }
        }
#endif

#ifdef _WIN32
        // [WINRELEASE] on Windows a read-only FILE_MAP_READ view still charges every touched model byte to
        // the process (working set + commit). Once the last tensor of a file has been copied into its
        // backend buffer, free the view unless something can still read it. A file's view stays alive when:
        // it is the overlay (refills lent tensors later), the MoE arena is on (experts read their file pages
        // per visit), a host-resident or lazy tensor keeps a range in it (mmap_live_host), or another
        // context still maps a range of it (the PLE table is gathered from its view for the life of the
        // model, and the warm-up threads read it through the view until ~llama_model joins them).
        // LLAMA_MMAP_RELEASE=0 keeps every view alive.
        const char * win_rel_env = getenv("LLAMA_MMAP_RELEASE");
        const bool win_rel_on = win_rel_env == nullptr || std::strcmp(win_rel_env, "0") != 0;
        if (use_mmap && !mmaps_mlocked && win_rel_on) {
            for (uint32_t idx = 0; idx < mappings.size(); idx++) {
                auto & mapping = mappings.at(idx);
                if (mapping->released()) {
                    continue;
                }
                if (overlay_idx >= 0 && (int) idx == overlay_idx) {
                    continue; // the overlay refills lent tensors from its mapping later
                }
                if (use_moe_arena) {
                    continue; // expert tensors read their file pages per visit (unpinned fallback)
                }
                if (idx < mmap_live_host.size() && !mmap_live_host[idx].empty()) {
                    continue; // lazy / host-resident tensors still read through this view
                }
                // any other context that still wraps a range of this file keeps the view alive
                bool still_mapped = false;
                for (const auto & it : ctx_map) {
                    if (!it.second || it.second.get() == ctx) {
                        continue;
                    }
                    if (!get_mapping_ranges(idx, it.second.get()).empty()) {
                        still_mapped = true;
                        break;
                    }
                }
                if (still_mapped) {
                    continue;
                }
                // nothing left reads this file's bytes: release the whole view now
                mapping->unmap_fragment(0, mapping->size());
                if (mapping->released()) {
                    LLAMA_LOG_INFO("%s: [WINRELEASE] released the %zu MiB view of %s (fully uploaded; no host tensor reads it)\n",
                            __func__, mapping->size() >> 20, (idx < d1_paths.size() ? d1_paths[idx].c_str() : "?"));
                }
            }
        }
#endif
#ifdef __linux__
        // fork: the overlay (an always-on VRAM expert bank) is not read again except to refill lent tensors; its file
        // pages would only crowd the RAM expert arena. LLAMA_MODEL_OVERLAY_KEEP_CACHE=1 keeps them.
        if (overlay_idx >= 0 && overlay_idx < (int) files.size() && !getenv("LLAMA_MODEL_OVERLAY_KEEP_CACHE")) {
            posix_fadvise(files.at(overlay_idx)->file_id(), 0, 0, POSIX_FADV_DONTNEED);
        }
#endif
        if (progress_callback) {
            // Even though the model is done loading, we still honor
            // cancellation since we need to free allocations.
            return progress_callback(1.0f, progress_callback_user_data);
        }
    }

    return true;
}

std::string llama_model_loader::ftype_name() const {
    return llama_ftype_name(ftype);
}

void llama_model_loader::print_info() const {
    LLAMA_LOG_INFO("%s: file format = %s\n", __func__, llama_file_version_name(fver));
    LLAMA_LOG_INFO("%s: file type   = %s\n", __func__, llama_ftype_name(ftype));
    const double bpw = n_elements > 0 ? n_bytes*8.0/n_elements : 0.0;
    if (n_bytes < GiB) {
        LLAMA_LOG_INFO("%s: file size   = %.2f MiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0,        bpw);
    } else {
        LLAMA_LOG_INFO("%s: file size   = %.2f GiB (%.2f BPW) \n", __func__, n_bytes/1024.0/1024.0/1024.0, bpw);
    }
}

size_t llama_model_loader::scan_experts(bool with_draft_layers) {
    size_t bytes = 0;
    bool supported = true;
    struct layer_roles { uint32_t roles = 0; size_t n = 0; };
    std::map<int, layer_roles> roles;
    // These families place experts with merged gate and up in host memory by their own path, which the arena would replace.
    const bool merged_has_own_path = llm_kv.arch == LLM_ARCH_INKLING2 || llm_kv.arch == LLM_ARCH_INKLING2_LOOP ||
            llm_kv.arch == LLM_ARCH_QWEN4EXP;
    uint32_t n_layers = 0, n_nextn = 0;
    get_key(LLM_KV_BLOCK_COUNT, n_layers, false);
    get_key(LLM_KV_NEXTN_PREDICT_LAYERS, n_nextn, false);
    moe_arena_layers = n_nextn <= n_layers ? n_layers - n_nextn : 0;
    const char * shared_mtp = getenv("GGML_MOE_CACHE_MTP_SHARED");
    const bool compact_mtp_host = compact_draft_moe_mode == 1 || compact_draft_moe_mode == 5;
    const bool compact_ext_host = compact_draft_moe_mode == 2 || compact_draft_moe_mode == 6;
    if (((load_mtp && ((shared_mtp && strcmp(shared_mtp, "1") == 0) || compact_mtp_host)) ||
            compact_ext_host) && n_nextn <= n_layers) {
        // fork: give the shared or compact MoE drafter the same pinned expert storage as the target.
        moe_arena_layers = n_layers;
    }
    if (with_draft_layers && load_mtp && n_nextn <= n_layers) {
        moe_arena_layers = n_layers;
    }
    for (const auto & entry : weights_map) {
        const auto * t = entry.second.tensor;
        if (!llama_moe_arena::is_expert(t->name)) { continue; }
        int layer = -1;
        if (sscanf(t->name, "blk.%d.", &layer) != 1 || layer < 0 || n_nextn > n_layers) { supported = false; break; }
        if (!llama_moe_arena::is_trunk_expert(t->name, moe_arena_layers)) { continue; }
        const auto role = llama_moe_arena::role(t->name);
        if (role == llama_moe_arena::ROLE_GATE_UP && merged_has_own_path) { supported = false; break; }
        roles[layer].roles |= role;
        roles[layer].n++;
        if (!ggml_moe_cache_wtype_supported(t->type)) { supported = false; break; }
        if (t->ne[2] <= 1 || t->ne[3] != 1 || ggml_nbytes(t) > SIZE_MAX - bytes) {
            supported = false;
            break;
        }
        bytes += ggml_nbytes(t);
    }
    for (const auto & entry : roles) {
        supported = supported && llama_moe_arena::is_complete_layer(entry.second.roles, entry.second.n);
    }
    return supported ? bytes : 0;
}

bool llama_model_loader::arena_takes(const char * name) const {
    if (!use_moe_arena || !llama_moe_arena::is_trunk_expert(name, moe_arena_layers)) { return false; }
    int layer = -1;
    return moe_gpu_layers.empty() || (sscanf(name, "blk.%d.", &layer) == 1 && moe_gpu_layers.count(layer) == 0);
}

size_t llama_model_loader::expert_places(int n_layer_all, int n_gpu_layers, std::set<int> & on_gpu, std::set<int> & on_host,
        std::map<int, size_t> & layer_bytes) const {
    std::vector<std::pair<const std::regex &, bool>> overrides; // pattern, on the GPU
    for (const auto * o = tensor_buft_overrides; o != nullptr && o->pattern != nullptr; ++o) {
        overrides.emplace_back(override_regex(o->pattern), !ggml_backend_buft_is_host(o->buft));
    }
    // the output layer counts as one layer, as in load_tensors
    const int first_gpu_layer = std::max(n_layer_all + 1 - n_gpu_layers, 0);

    size_t need = 0;
    for (const auto & entry : weights_map) {
        const auto * t = entry.second.tensor;
        int layer = -1;
        const bool in_layer = sscanf(t->name, "blk.%d.", &layer) == 1;
        if (in_layer && !load_mtp && (uint32_t) layer >= n_phys_trunk_layers) { continue; } // not loaded
        bool gpu = !in_layer || layer >= first_gpu_layer;
        const std::string name = nc_override_match_name(llm_kv.arch, entry.first);
        for (const auto & o : overrides) {
            if (std::regex_search(name, o.first)) { gpu = o.second; break; }
        }
        if (llama_moe_arena::is_trunk_expert(t->name, moe_arena_layers)) { (gpu ? on_gpu : on_host).insert(layer); }
        if (!gpu) { continue; }
        need += ggml_nbytes(t);
        if (in_layer) { layer_bytes[layer] += ggml_nbytes(t); }
    }
    // the arena stores whole layers
    for (int layer : on_host) { on_gpu.erase(layer); }
    return need;
}

bool llama_model_loader::host_lock_fits(size_t bytes, size_t available, int64_t commit_mib, size_t reserve) {
    if (commit_mib >= 0) { available = (size_t) std::min<uint64_t>(available, (uint64_t) commit_mib << 20); }
    return available > reserve && bytes <= available - reserve;
}

void llama_model_loader::lock_host_experts(int n_layer_all, int n_gpu_layers) {
    if (use_moe_arena || no_alloc || files.empty() || !llama_mmap::SUPPORTED || llama_moe_ram_tier_explicit()) { return; }
    // the model's own draft layer may be in host memory as well; when its experts have another form, take the others
    if (!scan_experts(true) && !scan_experts(false)) { return; }
    std::set<int> on_gpu, on_host;
    std::map<int, size_t> layer_bytes;
    expert_places(n_layer_all, n_gpu_layers, on_gpu, on_host, layer_bytes);
    if (on_host.empty()) { return; }
    size_t bytes = 0;
    for (const auto & entry : weights_map) {
        int layer = -1;
        const auto * t = entry.second.tensor;
        if (llama_moe_arena::is_trunk_expert(t->name, moe_arena_layers) && sscanf(t->name, "blk.%d.", &layer) == 1 && on_host.count(layer)) {
            bytes += ggml_nbytes(t);
        }
    }
    const size_t  available = llama_moe_arena::available_memory();
    const int64_t commit    = llama_moe_arena::commit_headroom_mib();
    const size_t  reserve   = llama_moe_arena::ram_headroom_custom() ? llama_moe_arena::ram_headroom() : ARENA_HOST_RESERVE;
    const bool    can_lock  = llama_moe_arena::host_pin_available();
    if (!can_lock || !host_lock_fits(bytes, available, commit, reserve) || !llama_moe_arena::commit_room(bytes, 2000)) {
        LLAMA_LOG_WARN("%s: experts of %zu layers (%.2f GiB) stay in host memory without page-locking: %s\n", __func__, on_host.size(),
                bytes / double(GiB), can_lock ? format("%.2f GiB of RAM usable, %.2f GiB have to stay free",
                (commit >= 0 ? std::min<uint64_t>(available, (uint64_t) commit << 20) : available) / double(GiB),
                reserve / double(GiB)).c_str() : "not supported on this system");
        return;
    }
    LLAMA_LOG_INFO("%s: page-locking the experts of %zu layers in host memory (%.2f GiB), those of %zu layers stay on the GPU\n",
            __func__, on_host.size(), bytes / double(GiB), on_gpu.size());
    moe_gpu_layers        = std::move(on_gpu);
    moe_lock_host         = true;
    use_moe_arena         = true;
    use_mmap_before_arena = use_mmap;
    use_mmap              = true; // the arena copies out of the mapping
}

void llama_model_loader::keep_placed_merged_experts(int n_layer_all, int n_gpu_layers) {
    if (!use_moe_arena || n_gpu_layers <= 0 || getenv("LLAMA_MOE_ARENA")) { return; }
    const bool merged = std::any_of(weights_map.begin(), weights_map.end(), [&](const auto & entry) {
        const char * name = entry.second.tensor->name;
        return llama_moe_arena::role(name) == llama_moe_arena::ROLE_GATE_UP && llama_moe_arena::is_trunk_expert(name, moe_arena_layers);
    });
    std::set<int> on_gpu, on_host;
    std::map<int, size_t> layer_bytes;
    expert_places(n_layer_all, n_gpu_layers, on_gpu, on_host, layer_bytes);
    if (on_gpu.empty() || on_host.empty()) { return; }
    if (!merged) {
        if (!no_alloc) {
            LLAMA_LOG_INFO("%s: the expert arena keeps the experts of all %zu layers in host memory, also those of the %zu layers placed "
                    "on the GPU; --moe-arena off (LLAMA_MOE_ARENA=off) keeps the placement\n", __func__,
                    on_gpu.size() + on_host.size(), on_gpu.size());
        }
        return;
    }
    moe_gpu_layers = std::move(on_gpu);
    if (!no_alloc) {
        LLAMA_LOG_INFO("%s: experts of %zu layers stay on the GPU as placed, the expert arena takes the other %zu\n", __func__,
                moe_gpu_layers.size(), on_host.size());
    }
}

void llama_model_loader::keep_experts_on_gpu(int n_layer_all, int n_gpu_layers, const std::vector<size_t> & gpu_free,
        const float * tensor_split) {
    const char * place = getenv("LLAMA_MOEPLACE");
    if (!use_moe_arena || no_alloc || gpu_free.empty() || n_gpu_layers <= 0 || getenv("LLAMA_MOE_ARENA") ||
            (place && strcmp(place, "0") == 0)) {
        return;
    }
    // left free on each GPU for the context and the compute buffers, whose size is not known yet
    constexpr size_t margin = 2ull << 30;

    std::set<int> on_gpu, on_host;
    std::map<int, size_t> layer_bytes;
    const size_t need = expert_places(n_layer_all, n_gpu_layers, on_gpu, on_host, layer_bytes);
    if (on_gpu.empty()) { return; }

    size_t largest_layer = 0;
    for (const auto & entry : layer_bytes) { largest_layer = std::max(largest_layer, entry.second); }
    // each GPU gets its share by tensor_split, or by free memory without one; the cut falls between two layers
    const size_t n_gpu = gpu_free.size();
    const bool by_free = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + n_gpu, [](float x) { return x == 0.0f; });
    double sum = 0;
    for (size_t i = 0; i < n_gpu; ++i) { sum += by_free ? (double) gpu_free[i] : (double) tensor_split[i]; }
    for (size_t i = 0; i < n_gpu; ++i) {
        const double share = sum > 0 ? (by_free ? (double) gpu_free[i] : (double) tensor_split[i]) / sum : 1.0 / n_gpu;
        if (share <= 0) { continue; }
        const double want = need * share + (n_gpu > 1 ? largest_layer : 0) + margin;
        if (want > (double) gpu_free[i]) {
            LLAMA_LOG_INFO("%s: GPU %zu has %.2f GiB free, the weights meant for it need %.2f GiB with %.2f GiB left for the context: "
                    "experts go to host memory\n", __func__, i, gpu_free[i] / double(GiB), want / double(GiB), margin / double(GiB));
            return;
        }
    }
    if (on_host.empty()) {
        use_moe_arena = false;
        use_mmap      = use_mmap_before_arena;
        LLAMA_LOG_INFO("%s: all weights fit on the GPU (%.2f GiB): experts stay there, expert arena off\n", __func__, need / double(GiB));
    } else {
        moe_gpu_layers = std::move(on_gpu);
        LLAMA_LOG_INFO("%s: experts of %zu layers stay on the GPU, the expert arena takes the other %zu\n", __func__,
                moe_gpu_layers.size(), on_host.size());
    }
}

std::unique_ptr<llama_moe_arena> llama_model_loader::load_moe_arena(llama_progress_callback callback, void * user_data, bool fit_ram,
        bool fit_ram_full_arena) {
    if (!use_moe_arena || no_alloc) { return nullptr; }
    std::map<int, std::vector<ggml_tensor *>> layers;
    for (const auto & entry : ctx_map) {
        for (auto * t = ggml_get_first_tensor(entry.second.get()); t; t = ggml_get_next_tensor(entry.second.get(), t)) {
            int layer = -1;
            if (arena_takes(t->name) && sscanf(t->name, "blk.%d.", &layer) == 1) {
                layers[layer].push_back(t);
            }
        }
    }
    size_t total = 0;
    size_t largest_layer = 0;
    for (auto & entry : layers) {
        auto & ts = entry.second;
        if (!llama_moe_arena::order_layer(ts)) {
            throw std::runtime_error("expert arena requires gate/up/down or gate_up/down with the same experts in every layer");
        }
        size_t layer_bytes = 0;
        for (auto * t : ts) {
            if (ggml_nbytes(t) > SIZE_MAX - total) {
                throw std::runtime_error("unsupported expert arena layout");
            }
            total += ggml_nbytes(t);
            layer_bytes += ggml_nbytes(t);
        }
        largest_layer = std::max(largest_layer, layer_bytes);
    }
    // RAMSAFE (opt-in): 7 GiB unless LLAMA_MOE_RAM_HEADROOM / LLAMA_MOE_RAM_HEADROOM_MIB is set.
    const bool custom_headroom = llama_moe_arena::ram_headroom_custom();
    size_t reserve = moe_lock_host && !custom_headroom ? ARENA_HOST_RESERVE : llama_moe_arena::ram_headroom();
    const size_t ram_floor = moe_lock_host ? ARENA_HOST_FLOOR : 5ull << 30; // the load stops below it
    const size_t ram_target = reserve;
    const char * const func = __func__; // the lambda's own __func__ would read "operator()"
    const auto warn_ram_target = [&]() {
        const size_t now = arena_sys.available();
        if (now >= ram_target) { return; }
        if (!custom_headroom) {
            LLAMA_LOG_WARN("%s: RAM target missed: %.2f GiB MemAvailable after pinning (target %d GiB, stop below %d GiB)\n", func,
                    now / double(GiB), (int) (ram_target >> 30), (int) (ram_floor >> 30));
        } else {
            LLAMA_LOG_WARN("%s: RAM target missed: %.2f GiB MemAvailable after pinning (target %.2f GiB, stop below %d GiB)\n", func,
                    now / double(GiB), ram_target / double(GiB), (int) (ram_floor >> 30));
        }
    };
    const char * shared_mtp = getenv("GGML_MOE_CACHE_MTP_SHARED");
    if (shared_mtp && strcmp(shared_mtp, "1") == 0 && !moe_lock_host) {
        // fork: Keep one expert layer and the device mapper's 2 GiB margin available after full-arena pinning.
        const size_t mapping_margin = 2ull << 30;
        if (largest_layer > SIZE_MAX - reserve - mapping_margin) { return nullptr; }
        reserve += largest_layer + mapping_margin;
    }
    const size_t available = arena_sys.available();
    const bool explicit_arena = getenv("LLAMA_MOE_ARENA") != nullptr;
    // fork: under the launcher RAM-only fit (LLAMA_LAUNCHER_FIT_RAM=1) keep the full arena when RAM covers a 5 GiB floor
    // plus the headroom; otherwise the usual --fit RAM share decides
    const bool full_if_safe = fit_ram && fit_ram_full_arena && !explicit_arena &&
            llama_moe_arena::fits_full_ram_budget(total, available, reserve);
    const bool quota_ok = full_if_safe || moe_lock_host || llama_moe_arena::fits_ram_budget(total, available, fit_ram, explicit_arena);
    if (fit_ram && fit_ram_full_arena) {
        // available_memory() honours a cgroup MemoryMax: a capped scope can take another branch than an uncapped host
        LLAMA_LOG_INFO("[FIT-RAM] launcher RAM fit: experts %.2f GiB, available %.2f GiB, headroom %.2f GiB -> %s\n",
                total / double(GiB), available / double(GiB), reserve / double(GiB),
                explicit_arena ? "LLAMA_MOE_ARENA set: explicit request decides" :
                full_if_safe ? "branch full-arena (kept whole)" :
                quota_ok ? "branch fit-share (arena within the --fit RAM share)" : "branch unpinned (over the --fit RAM share)");
    }
    const bool pin_ok = arena_sys.can_pin(moe_lock_host);
    if (available < reserve || total > available - reserve || !pin_ok || !quota_ok) {
        if (!quota_ok) {
            LLAMA_LOG_INFO("RAM fit: pinned expert storage disabled because %.2f GiB exceeds its %.2f GiB RAM share; using unpinned model pages to leave 5 GiB free and room for other caches\n",
                    total / double(GiB), llama_moe_arena::fit_memory_budget(available) / double(GiB));
        }
        // fork (FNFALLBACK): this used to be one quiet line, and the slower expert path that follows ran without
        // anything saying why. Say what was chosen, why, and how much RAM would avoid it. RAM needed to pin: the
        // experts plus the headroom, or under --fit the RAM whose automatic share (half of 80% above 5 GiB) holds them.
        size_t need = total + reserve;
        if (!quota_ok) {
            size_t quota_need = (size_t(5) << 30) + total / 2 * 5;
            if (fit_ram && fit_ram_full_arena && !explicit_arena) {
                const size_t floor_bytes = size_t(5) << 30;
                if (need <= SIZE_MAX - floor_bytes) {
                    quota_need = std::min(quota_need, need + floor_bytes);
                }
            }
            need = std::max<size_t>(need, quota_need);
        }
        moe_unpinned_bytes = total;
        moe_unpinned_need  = pin_ok ? need : 0; // 0: not a RAM shortfall, this system cannot pin
        moe_unpinned_avail = available;
        if (!pin_ok) {
            LLAMA_LOG_WARN("%s: EXPERTS NOT PINNED (slower decode): this system cannot pin %.2f GiB of expert memory; "
                    "experts stay in model file pages\n", __func__, total / double(GiB));
        } else {
            LLAMA_LOG_WARN("%s: EXPERTS NOT PINNED (slower decode): %.2f GiB experts need %.2f GiB usable RAM to pin "
                    "(%.2f GiB headroom%s), %.2f GiB usable now; free %.2f GiB more RAM and restart for full speed. "
                    "Experts stay in model file pages\n", __func__, total / double(GiB), need / double(GiB),
                    reserve / double(GiB), quota_ok ? "" : " and the --fit RAM share", available / double(GiB),
                    (need > available ? need - available : 0) / double(GiB));
        }
#ifdef __linux__
        const char * device_cache = getenv("GGML_MOE_CACHE_DEVICE");
        if (device_cache && strcmp(device_cache, "1") == 0) {
            // fork: CUDA can register cold expert pages in place without changing the weight file.
            for (const auto & entry : layers) {
                for (const auto * t : entry.second) {
                    const auto & w = require_weight(t->name);
                    auto & mapping = mappings.at(w.idx);
                    const size_t bytes = ggml_nbytes(t);
                    if (w.offs > mapping->size() || bytes > mapping->size() - w.offs) {
                        throw std::runtime_error("expert mapping exceeds weight file");
                    }
                    mapping->remap_private_writable(files.at(w.idx).get(), w.offs, w.offs + bytes);
                }
            }
            LLAMA_LOG_INFO("%s: fallback expert mappings are private writable; weight files unchanged\n", __func__);
        }
#endif
        // No arena tensor has been allocated or reshaped yet. Normal buffer creation
        // and load_all_data bind the original file views without faulting them all in.
        return nullptr;
    }
    if (full_if_safe) {
        LLAMA_LOG_INFO("RAM fit: launcher keeps full %.2f GiB expert arena; %.2f GiB available covers a 5 GiB floor plus %.2f GiB headroom\n",
                total / double(GiB), available / double(GiB), reserve / double(GiB));
    }
    // The experts of a partial placement run from the model file's pages all the same. When their arena cannot be had,
    // because other programs took the RAM meanwhile or the system refuses to lock this much, all of it is given back and
    // that start goes on without it. An arena for all experts stops the load, as before. Until bind_all() no tensor
    // points into the arena and the file stays mapped, so there is nothing to undo.
    const size_t size_done_before = size_done;
    std::unique_ptr<llama_moe_arena> arena;
    const auto give_back = [&](const char * why) {
        arena.reset();
        size_done          = size_done_before;
        moe_unpinned_bytes = total;
        moe_unpinned_need  = total + reserve;
        moe_unpinned_avail = arena_sys.available();
        LLAMA_LOG_WARN("%s: %.2f GiB of experts stay in model file pages, not page-locked: %s\n", func, total / double(GiB), why);
        return nullptr;
    };
    const std::string short_of_ram = format("less than %d GiB of RAM were left while loading", (int) (ram_floor >> 30));
    try {
        arena = std::make_unique<llama_moe_arena>(total);
    } catch (const std::exception &) {
        if (!moe_lock_host) { throw; }
        return give_back("no memory for them");
    }
    const auto lock = [&]() {
        try { arena_sys.pin(*arena); } catch (const std::exception &) {
            if (!moe_lock_host) { throw; }
            return false;
        }
        return true;
    };
    struct placed { ggml_tensor * t; const llama_tensor_weight * w; size_t offset, stride; };
    std::vector<placed> order;
    const auto bind_all = [&](bool unmap) {
        for (const auto & p : order) {
            auto * t = p.t;
            if (unmap && use_mmap) { mappings.at(p.w->idx)->unmap_fragment(p.w->offs, p.w->offs + ggml_nbytes(t)); }
            t->nb[2] = p.stride;
            t->nb[3] = p.stride * (size_t) t->ne[2];
            if (ggml_backend_tensor_alloc(arena->buffer.get(), t, (char *) arena->data + p.offset) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("expert arena tensor allocation failed");
            }
            arena_tensors.insert(t);
        }
    };
#ifdef __linux__
    // LOADFAST: parallel direct reads (opt-in). Same arena layout and bytes as the loop below.
    if (const char * fast = getenv("LLAMA_MOE_ARENA_FASTLOAD"); fast && atoi(fast) != 0) {
        std::vector<llama_moe_arena_copy> copies;
        size_t fast_base = 0;
        for (const auto & entry : layers) {
            const auto & ts = entry.second;
            size_t stride = 0;
            for (auto * t : ts) { stride += t->nb[2]; }
            size_t role_offset = 0;
            for (auto * t : ts) {
                const auto & w = require_weight(t->name);
                llama_moe_arena_copy c;
                c.fd = files.at(w.idx)->file_id();
                c.src_offset = w.offs;
                c.expert_bytes = t->nb[2];
                c.n_expert = t->ne[2];
                c.dst = (char *) arena->data + fast_base + role_offset;
                c.dst_stride = stride;
                copies.push_back(c);
                order.push_back({ t, &w, fast_base + role_offset, stride });
                role_offset += t->nb[2];
            }
            fast_base += stride * (size_t) ts[0]->ne[2];
        }
        struct progress_state { llama_progress_callback cb; void * ud; size_t done0, size_data; bool canceled; } ps{ callback, user_data, size_done, size_data, false };
        llama_moe_arena_load_stats stats;
        // The one whole-arena CUDA registration runs beside the reads (it faults in and locks the
        // pages; the readers then fill the same pages), so its cost hides under the disk time.
        const char * pin_early_env = getenv("LLAMA_MOE_ARENA_PIN_EARLY");
        const bool pin_early = !pin_early_env || atoi(pin_early_env) != 0;
        std::atomic<int> pin_result{0};
        double pin_seconds = 0;
        struct pin_thread {
            std::thread t;
            ~pin_thread() { if (t.joinable()) { t.join(); } }
        } pinner;
        const auto pin_start = std::chrono::steady_clock::now();
        if (pin_early) {
            pinner.t = std::thread([&]() {
                try { arena_sys.pin(*arena); pin_result = 1; } catch (...) { pin_result = -1; }
                pin_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_start).count();
            });
        }
        try {
            llama_moe_arena_parallel_load(copies, [](size_t done, void * u) {
                auto * p = (progress_state *) u;
                p->canceled = p->cb && !p->cb(float(p->done0 + done) / p->size_data, p->ud);
                return !p->canceled;
            }, &ps, ram_floor, stats, arena_sys.available);
        } catch (const std::exception & e) {
            if (!moe_lock_host || ps.canceled) { throw; }
            if (pinner.t.joinable()) { pinner.t.join(); }
            return give_back(e.what());
        }
        for (const auto & p : order) {
            auto * t = p.t;
            const size_t bytes = t->nb[2];
            if (check_tensors) {
                for (int64_t e = 0; e < t->ne[2]; ++e) {
                    if (!validate_tensor_data(t, (char *) arena->data + p.offset + (size_t) e * p.stride, bytes)) {
                        throw std::runtime_error(format("expert arena tensor '%s' has invalid data", t->name));
                    }
                }
            }
            size_done += ggml_nbytes(t);
        }
        LLAMA_LOG_INFO("%s: [LOADFAST] copied %.2f GiB in %.2f s (%.2f GiB/s), %d threads, %zu MiB reads, %s, read %.2f GiB, %.2f GiB MemAvailable\n",
                __func__, total / double(GiB), stats.seconds, total / double(GiB) / std::max(stats.seconds, 1e-9), stats.threads,
                stats.chunk >> 20, stats.direct ? "direct (page cache bypassed)" : "buffered (pages dropped after use)",
                stats.bytes_read / double(GiB), arena_sys.available() / double(GiB));
        bool locked = false;
        if (pin_early) {
            pinner.t.join();
            if (pin_result.load() != 1 && !moe_lock_host) { throw std::runtime_error("expert arena CUDA host registration failed"); }
            locked = pin_result.load() == 1;
        } else {
            const auto late_start = std::chrono::steady_clock::now();
            locked = lock();
            pin_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - late_start).count();
        }
        if (arena_sys.available() < ram_floor) {
            if (moe_lock_host) { return give_back(short_of_ram.c_str()); }
            throw std::runtime_error(format("expert arena pinning left less than %d GiB MemAvailable", (int) (ram_floor >> 30)));
        }
        if (!locked) { return give_back("the system refused to lock them"); }
        bind_all(true); // the file pages were never touched
        warn_ram_target();
        arena->report_thp();
        LLAMA_LOG_INFO("%s: %.2f GiB pinned (%s, registration took %.2f s), load+pin %.2f s, gate/up/down grouped by expert, original weight blocks preserved\n",
                __func__, total / double(GiB), pin_early ? "registered beside the reads" : "registered after the reads", pin_seconds,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - pin_start).count());
        return arena;
    }
#endif
    size_t base = 0;
    for (const auto & entry : layers) {
        const auto & ts = entry.second;
        size_t stride = 0;
        for (auto * t : ts) { stride += t->nb[2]; }
        size_t role_offset = 0;
        for (auto * t : ts) {
            const auto & w = require_weight(t->name);
            const size_t bytes = t->nb[2];
            // Startup speed: the copy below is single-threaded and reads the file through page
            // faults, and the loop drops each finished group from the page cache. Ask the kernel
            // to read the next groups ahead of the copy so the disk and the copy overlap.
            // Pure hint: it never changes which bytes are copied. v0.6/all: opt-in (unmeasured), e.g.
            // LLAMA_MOE_ARENA_READAHEAD=24; unset or 0 = off.
            constexpr int64_t arena_group = 16;
            static const int64_t arena_ahead = [] {
                const char * v = getenv("LLAMA_MOE_ARENA_READAHEAD");
                return v ? (int64_t) atoll(v) : (int64_t) 0;
            }();
            int64_t arena_hinted = 0;
            for (int64_t e = 0; e < t->ne[2]; ++e) {
#if defined(__linux__)
                if (arena_ahead > 0 && e % arena_group == 0) {
                    const int64_t want = std::min<int64_t>(t->ne[2], e + arena_group * arena_ahead);
                    if (want > arena_hinted) {
                        posix_fadvise(files.at(w.idx)->file_id(), w.offs + (size_t) arena_hinted * bytes,
                                (size_t) (want - arena_hinted) * bytes, POSIX_FADV_WILLNEED);
                        arena_hinted = want;
                    }
                }
#endif
                if (callback && !callback(float(size_done + (size_t)e * bytes) / size_data, user_data)) {
                    throw std::runtime_error("expert arena loading canceled");
                }
                void * dst = (char *) arena->data + base + role_offset + (size_t) e * stride;
                const void * src = load_data_range(w, (size_t) e * bytes, bytes, dst);
                if (src != dst) { memcpy(dst, src, bytes); }
                if (check_tensors && !validate_tensor_data(t, dst, bytes)) {
                    throw std::runtime_error(format("expert arena tensor '%s' has invalid data", t->name));
                }
                // Bound live file pages without leaving one mapped boundary
                // page per expert or repeatedly scanning a fragmented mapping.
                constexpr int64_t release_group = 16;
                if ((e + 1) % release_group == 0 || e + 1 == t->ne[2]) {
#ifndef _WIN32
                    const int64_t first_expert = e - e % release_group;
                    const size_t first = w.offs + (size_t)first_expert * bytes;
                    const size_t count = (size_t)(e - first_expert + 1) * bytes;
                    if (use_mmap && moe_lock_host) { mappings.at(w.idx)->drop_pages(first, first + count); }
                    else if (use_mmap) { mappings.at(w.idx)->unmap_fragment(first, first + count); }
#ifdef __linux__
                    posix_fadvise(files.at(w.idx)->file_id(), first, count, POSIX_FADV_DONTNEED);
#endif
#endif
                    if (arena_sys.available() < ram_floor) {
                        if (moe_lock_host) { return give_back(short_of_ram.c_str()); }
                        throw std::runtime_error(format("expert arena stopped: less than %d GiB MemAvailable", (int) (ram_floor >> 30)));
                    }
                }
            }
            order.push_back({ t, &w, base + role_offset, stride });
            size_done += ggml_nbytes(t);
            role_offset += bytes;
        }
        base += stride * (size_t) ts[0]->ne[2];
        LLAMA_LOG_INFO("%s: layer %d copied, %.2f GiB MemAvailable\n", __func__, entry.first,
                arena_sys.available() / double(GiB));
    }
    const bool locked = lock();
    if (arena_sys.available() < ram_floor) {
        if (moe_lock_host) { return give_back(short_of_ram.c_str()); }
        throw std::runtime_error(format("expert arena pinning left less than %d GiB MemAvailable", (int) (ram_floor >> 30)));
    }
    if (!locked) { return give_back("the system refused to lock them"); }
    bind_all(moe_lock_host); // the others were unmapped above, group by group
    warn_ram_target();
    arena->report_thp();
    LLAMA_LOG_INFO("%s: %.2f GiB pinned, gate/up/down grouped by expert, original weight blocks preserved\n", __func__, total / double(GiB));
    return arena;
}
