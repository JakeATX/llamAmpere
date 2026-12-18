#include "amp_mckp_alloc.h"
#include "amp_yaqa.h"
#include "ai4_v3_encode.h"
#include "ggml-ai4-decode.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <set>
#include <unordered_set>

namespace amp {

namespace {

static uint64_t align32(uint64_t n) {
    return (n + 31ULL) & ~31ULL;
}

static bool has_suffix(const std::string & s, const char * suf) {
    const size_t sl = std::strlen(suf);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
}

static bool is_bulk_dense_ffn_name(const std::string & name) {
    return name.find(".ffn_gate.") != std::string::npos ||
           name.find(".ffn_up.")   != std::string::npos ||
           name.find(".ffn_down.") != std::string::npos;
}

static bool is_indexer_name(const std::string & name) {
    return name.find("index_") != std::string::npos ||
           name.find("indexer_") != std::string::npos ||
           name.find("indexer.") != std::string::npos;
}

static bool is_hc_or_shexp_tensor(const AmpAllocTensorInfo & ti) {
    return (ti.role_flags & AMP_ROLE_SHARED_EXP) != 0u ||
           ti.name.find("hc_") != std::string::npos;
}

static bool is_u2_640_type(ggml_type t) {
    return t == GGML_TYPE_AIT2_U2 || t == GGML_TYPE_AIT3_U2 || t == GGML_TYPE_AIT4_U2;
}

static bool is_u2_512_type(ggml_type t) {
    return t == GGML_TYPE_AIT2_U2_512 || t == GGML_TYPE_AIT3_U2_512 || t == GGML_TYPE_AIT4_U2_512;
}

// Role-based sensitivity prior used ONLY when direct probe measurements are absent (e.g. --no-probe).
static double fallback_role_sensitivity(const AmpAllocTensorInfo & ti, uint32_t n_layers, bool protect_early_moe) {
    double s = 1.0;
    if (ti.role_flags & AMP_ROLE_OUTPUT)     return 14.0;
    if (ti.role_flags & AMP_ROLE_MTP)        return 1.5;
    if (ti.role_flags & AMP_ROLE_SHARED_EXP) s *= 2.2;
    if (ti.role_flags & AMP_ROLE_ATTN)       s *= 2.0;
    if (ti.role_flags & AMP_ROLE_SSM_GDN)    s *= 1.8;
    const bool is_routed_moe_3d = ti.is_moe_3d || ((ti.role_flags & AMP_ROLE_MOE_EXPERT) != 0u && ti.ne[2] > 1);
    if (ti.role_flags & AMP_ROLE_MOE_EXPERT) s *= 0.75;
    if (ti.name.find("ffn_down") != std::string::npos) {
        s *= is_routed_moe_3d ? 1.65 : 1.35;
    }
    if (ti.name.find("attn_output") != std::string::npos || ti.name.find("ssm_out") != std::string::npos) s *= 1.3;
    if (is_routed_moe_3d && !protect_early_moe && n_layers >= 16u) {
        // Empirical MoE Fisher prior: early blk.0..7 experts tolerate lower bits while deep middle-to-late layers need extra precision.
        if (ti.layer_idx >= 0 && ti.layer_idx < 8) {
            s *= 0.85;
        } else if (ti.layer_idx >= (int32_t) (n_layers / 2u) && ti.layer_idx < (int32_t) n_layers - 2) {
            s *= 1.25;
        } else if (ti.layer_idx >= (int32_t) n_layers - 2) {
            s *= 1.15;
        }
    } else {
        if (ti.layer_idx == 0) {
            s *= 4.0;
        } else if (ti.layer_idx > 0 && ti.layer_idx < 8) {
            s *= 1.6;
        } else if (n_layers > 8 && ti.layer_idx >= (int32_t) n_layers - 2) {
            s *= 1.5;
        }
    }
    const double n_params = (double) ti.ne[0] * (double) std::max<int64_t>(1, ti.ne[1]) * (double) std::max<int64_t>(1, ti.ne[2]);
    // Scale gently with parameter share so KLD scales proportionally to tensor mass.
    return s * std::max(1e-4, n_params / 1e8);
}

struct MckpChoice {
    std::vector<ggml_type> types; // 1 type for single tensor, 2 matched types for paired SwiGLU, per-tensor t_hot for B2
    std::vector<ggml_type> bucket_types_cold; // per-tensor t_cold when is_bucket_split is true
    uint64_t               bytes               = 0; // Budget bytes (includes vram_overhead_bytes when vram_target_mib > 0)
    uint64_t               vram_overhead_bytes = 0; // Runtime split map bytes (excluded from GGUF file total_bytes)
    double                 kld                 = 0.0;
    double                 bpw                 = 0.0;
    bool                   is_bucket_split     = false;
    int32_t                bucket_layer_idx    = -1;
    double                 bucket_hot_frac     = 0.0;
    ggml_type              bucket_t_hot        = GGML_TYPE_COUNT;
    ggml_type              bucket_t_cold       = GGML_TYPE_COUNT;
};

struct MckpItem {
    std::vector<size_t>     tensor_indices;
    std::vector<MckpChoice> choices; // sorted ascending by bytes, descending by kld
    size_t                  chosen         = 0;
    bool                    is_expert_item = false;
};

static int64_t gguf_kv_i64_scalar(struct gguf_context * gf, const std::string & key, int64_t def) {
    if (!gf) return def;
    const int64_t kid = gguf_find_key(gf, key.c_str());
    if (kid < 0) return def;
    switch (gguf_get_kv_type(gf, kid)) {
        case GGUF_TYPE_UINT8:  return (int64_t) gguf_get_val_u8(gf, kid);
        case GGUF_TYPE_INT8:   return (int64_t) gguf_get_val_i8(gf, kid);
        case GGUF_TYPE_UINT16: return (int64_t) gguf_get_val_u16(gf, kid);
        case GGUF_TYPE_INT16:  return (int64_t) gguf_get_val_i16(gf, kid);
        case GGUF_TYPE_UINT32: return (int64_t) gguf_get_val_u32(gf, kid);
        case GGUF_TYPE_INT32:  return (int64_t) gguf_get_val_i32(gf, kid);
        case GGUF_TYPE_UINT64: return (int64_t) gguf_get_val_u64(gf, kid);
        case GGUF_TYPE_INT64:  return (int64_t) gguf_get_val_i64(gf, kid);
        case GGUF_TYPE_BOOL:   return gguf_get_val_bool(gf, kid) ? 1 : 0;
        default:               return def;
    }
}

static bool gguf_kv_i64_array(struct gguf_context * gf, const std::string & key, std::vector<int64_t> & out) {
    out.clear();
    if (!gf) return false;
    const int64_t kid = gguf_find_key(gf, key.c_str());
    if (kid < 0 || gguf_get_kv_type(gf, kid) != GGUF_TYPE_ARRAY) return false;
    const size_t n = gguf_get_arr_n(gf, kid);
    const gguf_type et = gguf_get_arr_type(gf, kid);
    const void * data = gguf_get_arr_data(gf, kid);
    if (!data || n == 0) return false;
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        switch (et) {
            case GGUF_TYPE_BOOL:   out[i] = reinterpret_cast<const int8_t *>(data)[i] ? 1 : 0; break;
            case GGUF_TYPE_UINT8:  out[i] = (int64_t) reinterpret_cast<const uint8_t *>(data)[i]; break;
            case GGUF_TYPE_INT8:   out[i] = (int64_t) reinterpret_cast<const int8_t *>(data)[i]; break;
            case GGUF_TYPE_UINT16: out[i] = (int64_t) reinterpret_cast<const uint16_t *>(data)[i]; break;
            case GGUF_TYPE_INT16:  out[i] = (int64_t) reinterpret_cast<const int16_t *>(data)[i]; break;
            case GGUF_TYPE_UINT32: out[i] = (int64_t) reinterpret_cast<const uint32_t *>(data)[i]; break;
            case GGUF_TYPE_INT32:  out[i] = (int64_t) reinterpret_cast<const int32_t *>(data)[i]; break;
            case GGUF_TYPE_UINT64: out[i] = (int64_t) reinterpret_cast<const uint64_t *>(data)[i]; break;
            case GGUF_TYPE_INT64:  out[i] = (int64_t) reinterpret_cast<const int64_t *>(data)[i]; break;
            default:               out.clear(); return false;
        }
    }
    return true;
}

} // namespace

AmpKvCacheProfile amp_inspect_gguf_kv_profile(struct gguf_context * gf, uint32_t target_ctx) {
    AmpKvCacheProfile prof;
    if (!gf) return prof;

    std::string arch = "unknown";
    const int64_t aid = gguf_find_key(gf, "general.architecture");
    if (aid >= 0 && gguf_get_kv_type(gf, aid) == GGUF_TYPE_STRING) {
        arch = gguf_get_val_str(gf, aid);
    }

    const uint32_t n_layers = (uint32_t) std::max<int64_t>(0, gguf_kv_i64_scalar(gf, arch + ".block_count", 0));
    prof.n_layers_total = n_layers;
    if (n_layers == 0) return prof;

    const int64_t n_embd = gguf_kv_i64_scalar(gf, arch + ".embedding_length", 0);
    std::vector<int64_t> n_head_arr;
    int64_t n_head_scalar = 0;
    if (gguf_kv_i64_array(gf, arch + ".attention.head_count", n_head_arr) && !n_head_arr.empty()) {
        n_head_scalar = n_head_arr[0];
    } else {
        n_head_scalar = gguf_kv_i64_scalar(gf, arch + ".attention.head_count", 0);
    }

    std::vector<int64_t> n_hkv_arr;
    const bool has_hkv_arr = gguf_kv_i64_array(gf, arch + ".attention.head_count_kv", n_hkv_arr);
    const int64_t n_hkv_scalar = has_hkv_arr ? 0 : gguf_kv_i64_scalar(gf, arch + ".attention.head_count_kv", n_head_scalar > 0 ? n_head_scalar : 4);

    const int64_t default_hd = (n_embd > 0 && n_head_scalar > 0) ? (n_embd / n_head_scalar) : 128;
    const int64_t key_len = std::max<int64_t>(1, gguf_kv_i64_scalar(gf, arch + ".attention.key_length", default_hd));
    const int64_t val_len = std::max<int64_t>(1, gguf_kv_i64_scalar(gf, arch + ".attention.value_length", key_len));
    const int64_t key_len_mla = std::max<int64_t>(0, gguf_kv_i64_scalar(gf, arch + ".attention.key_length_mla", 0));
    const int64_t val_len_mla = std::max<int64_t>(0, gguf_kv_i64_scalar(gf, arch + ".attention.value_length_mla", 0));
    const bool    is_mla_kv   = (key_len_mla > 0 && val_len_mla > 0);
    const int64_t kv_lora_rank = std::max<int64_t>(0, gguf_kv_i64_scalar(gf, arch + ".attention.kv_lora_rank", 0));
    const int64_t rope_dim = std::max<int64_t>(0, gguf_kv_i64_scalar(gf, arch + ".rope.dimension_count", 64));

    prof.key_dim      = (uint32_t) key_len;
    prof.val_dim      = (uint32_t) val_len;
    prof.kv_lora_rank = is_mla_kv ? (uint32_t) kv_lora_rank : 0u;

    // Recurrent (GDN / SSM / Mamba) layer mask: explicit array OR full_attention_interval.
    std::vector<int64_t> recr_arr;
    const bool has_recr_arr = gguf_kv_i64_array(gf, arch + ".attention.recurrent_layers", recr_arr);
    const int64_t full_attn_interval = gguf_kv_i64_scalar(gf, arch + ".full_attention_interval", 0);

    // SWA mask: sliding_window size + sliding_window_pattern (array, explicit scalar, or arch default mirroring load_swa_pattern).
    int64_t swa_window = std::max<int64_t>(0, gguf_kv_i64_scalar(gf, arch + ".attention.sliding_window", 0));
    if (swa_window == 0 && arch == "gemma2") {
        swa_window = 4096; // gemma2 default in src/models/gemma2.cpp
    }
    std::vector<int64_t> swa_pat_arr;
    const bool has_swa_arr = gguf_kv_i64_array(gf, arch + ".attention.sliding_window_pattern", swa_pat_arr);
    const bool has_swa_scalar_key = (!has_swa_arr && gguf_find_key(gf, (arch + ".attention.sliding_window_pattern").c_str()) >= 0);

    // Default pattern & dense_first matching src/models/* load_swa_pattern() calls.
    // For unknown architectures without an explicit sliding_window_pattern key, stay conservative (pat = 1 -> all full ctx).
    int64_t swa_pat_scalar = 1;
    bool    swa_dense_first = false;
    if (arch == "gemma2" || arch == "gpt-oss" || arch == "openai-moe") {
        swa_pat_scalar = 2;
    } else if (arch == "gemma3" || arch == "gemma-embedding" || arch == "gemma-embedding2") {
        swa_pat_scalar = 6;
    } else if (arch == "gemma3n" || arch == "ricursive") {
        swa_pat_scalar = 5;
    } else if (arch == "cohere2" || arch == "llama4" || arch == "olmo2" || arch == "exaone4" ||
               arch == "exaone-moe" || arch == "afmoe" || arch == "mellum" || arch == "muse-glimmer" || arch == "limite") {
        swa_pat_scalar = 4;
    } else if (arch == "cohere2moe" || arch == "smallthinker" || arch == "laguna") {
        swa_pat_scalar = 4;
        swa_dense_first = true;
    } else if (arch == "plamo3") {
        swa_pat_scalar = 8;
    } else if (arch == "modern-bert") {
        swa_pat_scalar = 3;
        swa_dense_first = true;
    }
    if (has_swa_scalar_key) {
        swa_pat_scalar = gguf_kv_i64_scalar(gf, arch + ".attention.sliding_window_pattern", swa_pat_scalar);
    }

    // Conservative SWA cell count matching llama-kv-cache-iswa.cpp: GGML_PAD(min(ctx, n_swa + n_ubatch), 256).
    const uint64_t n_ubatch_swa = 4096u;

    double total_kv_bytes_d = 0.0;
    uint32_t rep_hkv = 0;

    for (uint32_t L = 0; L < n_layers; ++L) {
        const int64_t hkv_L = (has_hkv_arr && L < n_hkv_arr.size()) ? n_hkv_arr[L] : n_hkv_scalar;

        bool is_recr = false;
        if (has_recr_arr && L < recr_arr.size()) {
            is_recr = (recr_arr[L] != 0);
        } else if (full_attn_interval > 1) {
            // Exact llama.cpp convention (qwen35/qwen3next/minimax/clover): layer (L+1) % interval != 0 is recurrent!
            is_recr = (((int64_t) (L + 1u) % full_attn_interval) != 0);
        } else if (hkv_L <= 0) {
            is_recr = true;
        }

        if (is_recr || hkv_L <= 0) {
            prof.n_layers_recr += 1u;
            // Fixed recurrent state (GDN/SSM matrix state is context-independent, ~4 MiB/layer conservative bound).
            total_kv_bytes_d += 4.0 * 1024.0 * 1024.0;
            continue;
        }

        if (rep_hkv == 0) rep_hkv = (uint32_t) hkv_L;

        bool is_swa = false;
        if (swa_window > 0) {
            if (has_swa_arr && L < swa_pat_arr.size()) {
                is_swa = (swa_pat_arr[L] != 0);
            } else if (swa_pat_scalar == 0 && has_swa_scalar_key) {
                is_swa = true; // explicit sliding_window_pattern == 0 means all SWA
            } else if (swa_pat_scalar > 1) {
                is_swa = swa_dense_first
                    ? (((int64_t) L % swa_pat_scalar) != 0)
                    : (((int64_t) L % swa_pat_scalar) < (swa_pat_scalar - 1));
            }
        }

        const uint64_t swa_cells = (uint64_t) GGML_PAD(std::min<uint64_t>(target_ctx, (uint64_t) swa_window + n_ubatch_swa), 256u);
        const uint64_t eff_ctx   = is_swa ? swa_cells : (uint64_t) target_ctx;
        prof.n_layers_kv += 1u;
        if (is_swa) prof.n_layers_swa_kv += 1u;
        else        prof.n_layers_full_kv += 1u;

        // SJ-KVaRN 4/4 KV footprint (4.5 bits/elem incl. per-group scales = 0.5625 B/elem).
        double elems_per_tok = 0.0;
        if (is_mla_kv) {
            // MLA compressed latent cache (only when BOTH key_length_mla & value_length_mla are present!).
            elems_per_tok = (double) (kv_lora_rank > 0 ? (kv_lora_rank + rope_dim) : key_len_mla);
        } else {
            elems_per_tok = (double) hkv_L * (double) (key_len + val_len);
        }
        total_kv_bytes_d += (double) eff_ctx * elems_per_tok * 0.5625;
    }

    prof.n_head_kv_rep  = (rep_hkv > 0) ? rep_hkv : (uint32_t) std::max<int64_t>(1, n_hkv_scalar);
    prof.kv_cache_bytes = (uint64_t) std::ceil(total_kv_bytes_d);
    return prof;
}

size_t amp_exact_tensor_nbytes(ggml_type type, int64_t K, int64_t M, int64_t E) {
    if (K <= 0 || M <= 0 || E <= 0) return 0;
    if (type == GGML_TYPE_AI8H && (M % 16) != 0) return 0; // AI8H requires 16-row slabs
    if (ai4_v3_is_slab16_decode_type(type)) {
        if (M % 16 != 0) return 0;
        const size_t sb = ggml_ai4_slab_nbytes(type, K);
        return (sb == 0) ? 0 : (size_t) E * (size_t) (M / 16) * sb;
    }
    const int64_t blck = ggml_blck_size(type);
    if (blck <= 0 || (K % blck) != 0) return 0;
    return (size_t) E * (size_t) M * ggml_row_size(type, K);
}

double amp_format_eff_bpw(ggml_type type) {
    switch (type) {
        case GGML_TYPE_AIT2_U2:      return 2.0250;
        case GGML_TYPE_AIT2_U2_512:  return 2.03125;
        case GGML_TYPE_AIT2_U:       return 2.1250;
        case GGML_TYPE_AIF25_V3:     return 2.5625;
        case GGML_TYPE_AIF25_V3_128: return 2.6250;
        case GGML_TYPE_AIT3_U2:      return 3.0250;
        case GGML_TYPE_AIT3_U2_512:  return 3.03125;
        case GGML_TYPE_AIT3_U:       return 3.1250;
        case GGML_TYPE_AIF35_V3:     return 3.5625;
        case GGML_TYPE_AIF35_V3_128: return 3.6250;
        case GGML_TYPE_AIT4_U2:      return 4.0250;
        case GGML_TYPE_AIT4_U2_512:  return 4.03125;
        case GGML_TYPE_AIT4_U:       return 4.1250;
        case GGML_TYPE_AIT5_U:       return 5.1250;
        case GGML_TYPE_Q6_K:         return 6.5625;
        case GGML_TYPE_AI65NL:       return 6.6250;
        case GGML_TYPE_Q8_0:         return 8.5000;
        case GGML_TYPE_AI8H:         return 8.2500;
        case GGML_TYPE_NVFP4:        return 4.5000;
        case GGML_TYPE_MXFP4:        return 4.2500;
        case GGML_TYPE_Q4_K:         return 4.5000;
        case GGML_TYPE_Q5_K:         return 5.5000;
        case GGML_TYPE_IQ4_NL:       return 4.5000;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:         return 16.0000;
        case GGML_TYPE_F32:          return 32.0000;
        default: {
            const int64_t blck = ggml_blck_size(type);
            const size_t  tsz  = ggml_type_size(type);
            if (blck > 0 && tsz > 0) {
                return 8.0 * (double) tsz / (double) blck;
            }
            return 16.0000;
        }
    }
}

bool amp_unobserved_encodable_name(const std::string & name) {
    // Never encode lookup tables, norms (incl. nextn.hnorm/enorm), residual queries, convs, biases, or scales.
    if (name.find("embed") != std::string::npos || name.find("embd") != std::string::npos ||
        name.find("norm") != std::string::npos || name.find("_res_query") != std::string::npos ||
        name.find("conv1d") != std::string::npos || has_suffix(name, ".bias") || has_suffix(name, ".scale")) {
        return false;
    }
    return name.find("_exps.") != std::string::npos || name.find(".attn_") != std::string::npos ||
           name.find("_shexp.") != std::string::npos || name.find(".ssm_") != std::string::npos ||
           name.find(".nextn.") != std::string::npos || name.find(".ffn_gate.") != std::string::npos ||
           name.find(".ffn_up.") != std::string::npos || name.find(".ffn_down.") != std::string::npos ||
           name.find(".hc_") != std::string::npos || name.find(".index_") != std::string::npos ||
           name.find(".ple_key") != std::string::npos || name.find(".ple_value") != std::string::npos;
}

bool amp_is_type_compatible_for_shape(ggml_type type, int64_t K, int64_t M, int64_t E, std::string * reason_out) {
    if (type == GGML_TYPE_COUNT || K <= 0 || M <= 0 || E <= 0) {
        if (reason_out) *reason_out = "invalid format or tensor shape";
        return false;
    }
    if (E > 1 && is_u2_640_type(type)) {
        if (reason_out) *reason_out = "640-K U2 format is unsupported on 3D MoE tensors (use U2_512 or _U)";
        return false;
    }
    if (is_u2_512_type(type) && (K % 512) != 0) {
        if (reason_out) *reason_out = "U2_512 format requires K % 512 == 0";
        return false;
    }
    if (amp_exact_tensor_nbytes(type, K, M, E) == 0) {
        if (reason_out) *reason_out = "tensor dimensions are incompatible with target format";
        return false;
    }
    return true;
}

ggml_type amp_resolve_compatible_type(ggml_type req, int64_t K, int64_t M, int64_t E, ggml_type src_type) {
    if (req == GGML_TYPE_COUNT || req == src_type) return src_type;

    // 3D MoE experts: AIT{2,3,4}_U2_512 is supported natively whenever K % 512 == 0;
    // 640-K U2 formats still downgrade cleanly to _U on 3D experts.
    if (E > 1 && is_u2_640_type(req)) {
        if (req == GGML_TYPE_AIT2_U2) req = GGML_TYPE_AIT2_U;
        else if (req == GGML_TYPE_AIT3_U2) req = GGML_TYPE_AIT3_U;
        else if (req == GGML_TYPE_AIT4_U2) req = GGML_TYPE_AIT4_U;
    }

    // Resolve U2_512 -> _U if K % 512 != 0 but K % 128 == 0
    if (is_u2_512_type(req) && (K % 512) != 0 && (K % 128) == 0) {
        if (req == GGML_TYPE_AIT2_U2_512) req = GGML_TYPE_AIT2_U;
        else if (req == GGML_TYPE_AIT3_U2_512) req = GGML_TYPE_AIT3_U;
        else if (req == GGML_TYPE_AIT4_U2_512) req = GGML_TYPE_AIT4_U;
    }

    // Resolve AIF25_V3 -> AIF25_V3_128 if K % 256 != 0 and K % 128 == 0
    if (req == GGML_TYPE_AIF25_V3 && (K % 256) != 0 && (K % 128) == 0) {
        req = GGML_TYPE_AIF25_V3_128;
    }

    // Resolve AIF35_V3 -> AIF35_V3_128 if K % 256 != 0 and K % 128 == 0
    if (req == GGML_TYPE_AIF35_V3 && (K % 256) != 0 && (K % 128) == 0) {
        req = GGML_TYPE_AIF35_V3_128;
    }

    if (amp_is_type_compatible_for_shape(req, K, M, E)) {
        return req;
    }

    // Clean fallbacks when M % 16 != 0 or K % 128 != 0
    if (amp_exact_tensor_nbytes(GGML_TYPE_Q6_K, K, M, E) > 0 && amp_format_eff_bpw(req) <= 6.7) {
        return GGML_TYPE_Q6_K;
    }
    if (amp_exact_tensor_nbytes(GGML_TYPE_Q8_0, K, M, E) > 0) {
        return GGML_TYPE_Q8_0;
    }
    return src_type;
}

uint64_t amp_compute_vram_weight_budget(
        const AmpAllocOptions & opts,
        uint64_t * out_usable_bytes,
        uint64_t * out_kv_and_margin_bytes) {
    if (out_usable_bytes) *out_usable_bytes = 0;
    if (out_kv_and_margin_bytes) *out_kv_and_margin_bytes = 0;
    if (opts.vram_target_mib == 0) return 0;

    // Exact llamAmpere usable VRAM caps:
    //   24 GB card: 23,552 MiB
    //   Small cards (<= 16 GB): headed = total - 1,024 MiB; headless = total - 500 MiB.
    uint64_t usable_mib = 0;
    if (opts.vram_target_mib >= 24000u && opts.vram_target_mib <= 25000u) {
        usable_mib = 23552u;
    } else if (opts.vram_target_mib <= 16384u) {
        const uint64_t reserve = opts.headed ? 1024u : 500u;
        usable_mib = (opts.vram_target_mib > reserve) ? (opts.vram_target_mib - reserve) : 0u;
    } else {
        usable_mib = (opts.vram_target_mib > 1024u) ? (opts.vram_target_mib - 1024u) : 0u;
    }

    const uint64_t usable_bytes = usable_mib * 1024ULL * 1024ULL;

    // Use exact hybrid/SWA/MLA KV cache bytes when provided; else estimate SJ-KVaRN 4/4 (0.5625 B/elem).
    uint64_t kv_bytes = opts.kv_cache_bytes_exact;
    if (kv_bytes == 0) {
        const uint64_t n_kv_layers = (opts.n_layers_kv > 0) ? opts.n_layers_kv : opts.n_layers_total;
        const uint64_t n_hkv       = (opts.n_head_kv > 0) ? opts.n_head_kv : 4u;
        const uint64_t hd          = (opts.head_dim > 0) ? opts.head_dim : 128u;
        const double   kv_bytes_d  = (double) n_kv_layers * 2.0 * (double) n_hkv * (double) hd * (double) opts.target_ctx * 0.5625;
        kv_bytes = (uint64_t) std::ceil(kv_bytes_d);
    }

    // Reserve compute graph + CUDA runtime scratch (~768 MiB on >=16 GB, ~512 MiB on <=12 GB).
    const uint64_t compute_margin = (opts.vram_target_mib >= 16000u ? 768ULL : 512ULL) * 1024ULL * 1024ULL;

    if (out_usable_bytes) *out_usable_bytes = usable_bytes;
    if (out_kv_and_margin_bytes) *out_kv_and_margin_bytes = kv_bytes + compute_margin;

    // Major #6: Never silently substitute usable/2 when infeasible — return 0 so caller aborts loudly!
    if (usable_bytes <= kv_bytes + compute_margin) {
        return 0;
    }
    return usable_bytes - kv_bytes - compute_margin;
}

double amp_mckp_role_gamma(const AmpAllocTensorInfo & ti) {
    if ((ti.role_flags & (AMP_ROLE_OUTPUT | AMP_ROLE_SSM_GDN)) != 0u ||
        ti.name.find("attn_output") != std::string::npos) {
        return 1.12;
    }
    if ((ti.role_flags & AMP_ROLE_SHARED_EXP) != 0u ||
        ti.name.find("_shexp") != std::string::npos) {
        return 1.00;
    }
    if (ti.name.find("ffn_down") != std::string::npos) {
        return 1.12;
    }
    if (ti.name.find("ffn_gate") != std::string::npos ||
        ti.name.find("ffn_up") != std::string::npos) {
        return 0.88;
    }
    return 1.00;
}

AmpAllocResult amp_allocate_mixed_precision(
        const std::vector<AmpAllocTensorInfo> & tensors,
        const AmpTopology * topology_opt,
        const std::vector<AmpProbeRecord> * probes_opt,
        const AmpAllocOptions & opts,
        const AmpYaqaReader * yaqa_opt) {
    AmpAllocResult res;
    if (tensors.empty()) {
        res.error_msg = "empty tensor list";
        return res;
    }

    // Map probe sensitivity values by tensor name.
    std::unordered_map<std::string, AmpProbeRecord> probe_map;
    if (probes_opt) {
        for (const auto & pr : *probes_opt) {
            if (std::isfinite(pr.delta_kld) && pr.delta_kld > 0.0) {
                probe_map[pr.tensor_name] = pr;
            }
        }
    }

    // Detect SwiGLU gate/up pairs from graph topology AND fallback name pairing.
    std::unordered_map<std::string, size_t> name_to_idx;
    for (size_t i = 0; i < tensors.size(); ++i) name_to_idx[tensors[i].name] = i;

    std::unordered_map<size_t, size_t> paired_partner; // gate_idx <-> up_idx
    if (opts.pair_swiglu || opts.unpair_swiglu_hi) {
        if (topology_opt) {
            for (const auto & sw : topology_opt->swiglu_triplets) {
                auto git = name_to_idx.find(sw.gate_name);
                auto uit = name_to_idx.find(sw.up_name);
                if (git != name_to_idx.end() && uit != name_to_idx.end() && git->second != uit->second) {
                    paired_partner[git->second] = uit->second;
                    paired_partner[uit->second] = git->second;
                }
            }
        }
        // Name-based safety net in case topology wasn't populated (e.g. --no-cal / dry-run)
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (paired_partner.count(i)) continue;
            const std::string & nm = tensors[i].name;
            auto try_pair = [&](const char * from_s, const char * to_s) {
                const size_t pos = nm.find(from_s);
                if (pos == std::string::npos) return;
                std::string partner = nm;
                partner.replace(pos, std::strlen(from_s), to_s);
                auto pit = name_to_idx.find(partner);
                if (pit != name_to_idx.end() && !paired_partner.count(pit->second)) {
                    paired_partner[i] = pit->second;
                    paired_partner[pit->second] = i;
                }
            };
            try_pair("ffn_gate.weight", "ffn_up.weight");
            try_pair("ffn_gate_exps.weight", "ffn_up_exps.weight");
            try_pair("ffn_gate_shexp.weight", "ffn_up_shexp.weight");
        }
    }

    const uint32_t n_layers = (opts.n_layers_total > 0) ? opts.n_layers_total : [&]() {
        int32_t mx = 0;
        for (const auto & t : tensors) mx = std::max(mx, t.layer_idx + 1);
        return (uint32_t) mx;
    }();
    // Derive trunk layer count excluding appended MTP/NextN layers so final-layer protection
    // always targets the real last 2 trunk layers (e.g. blk.62..63 on 64-layer + blk.64 MTP).
    const uint32_t n_layers_trunk = [&]() -> uint32_t {
        if (opts.n_layers_trunk > 0) return opts.n_layers_trunk;
        int32_t mx_obs = 0;
        bool has_unobs_or_mtp = false;
        for (const auto & t : tensors) {
            if (t.layer_idx < 0) continue;
            if (!t.observed || (t.role_flags & AMP_ROLE_MTP)) {
                has_unobs_or_mtp = true;
            } else {
                mx_obs = std::max(mx_obs, t.layer_idx + 1);
            }
        }
        if (has_unobs_or_mtp && mx_obs > 0) {
            return (uint32_t) mx_obs;
        }
        return n_layers;
    }();
    // Major #8: Protect full blk.0 .. min(7, n_layers_trunk - 1) (not n_layers/8).
    const int32_t early_layer_cap = (n_layers_trunk > 0) ? (int32_t) std::min<uint32_t>(8u, n_layers_trunk) : 0;

    // Partition tensors into FIXED (guardrail-locked) vs ALLOCATABLE (MCKP items).
    std::vector<bool> is_fixed(tensors.size(), false);
    uint64_t fixed_bytes = 0;
    uint64_t ext_fixed_bytes = 0; // [M5] part of fixed_bytes owned by the caller's expert plan
    double   alloc_param_count = 0.0;

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto & ti = tensors[i];
        const int64_t K  = ti.ne[0];
        const int64_t M  = std::max<int64_t>(1, ti.ne[1]);
        const int64_t E  = std::max<int64_t>(1, ti.ne[2]);
        const int64_t D3 = std::max<int64_t>(1, ti.ne[3]);
        const bool is_1d = (ti.ne[1] <= 1 && ti.ne[2] <= 1 && ti.ne[3] <= 1);
        const uint64_t src_exact_nb = (D3 > 1 && ti.src_nbytes > 0u)
            ? ti.src_nbytes
            : (uint64_t) amp_exact_tensor_nbytes(ti.src_type, K, M, E * D3);

        // [M5] Caller-owned layout (per-expert hot/cold plan): fixed at the caller's exact byte count, never on the ladder.
        if (ti.external_fixed_bytes > 0u) {
            res.target_types[ti.name] = ti.src_type;
            is_fixed[i] = true;
            fixed_bytes += ti.external_fixed_bytes;
            ext_fixed_bytes += ti.external_fixed_bytes;
            continue;
        }

        // Guardrail 1: 1D norms, 2D norms (hnorm/enorm), residual queries, biases, scales, convs, 4D non-linears -> ALWAYS KEEP
        if (is_1d || D3 > 1 || !ti.is_linear || has_suffix(ti.name, ".bias") || has_suffix(ti.name, ".scale") ||
            ti.name.find("conv1d") != std::string::npos || ti.name.find("_norm") != std::string::npos ||
            ti.name.find(".norm") != std::string::npos || ti.name.find("hnorm") != std::string::npos ||
            ti.name.find("enorm") != std::string::npos || ti.name.find("_res_query") != std::string::npos) {
            res.target_types[ti.name] = ti.src_type;
            is_fixed[i] = true;
            fixed_bytes += align32(src_exact_nb);
            continue;
        }

        // Guardrail 2: Embeddings -> NEVER slab16; default Q8_0 (or Q6_K via --embd-q6k, or KEEP if requested / incompatible)
        if (ti.role_flags & AMP_ROLE_EMBED) {
            ggml_type et = ti.src_type;
            if (opts.embd_q6k && (K % 256) == 0 && amp_format_eff_bpw(ti.src_type) > 6.5625) {
                et = GGML_TYPE_Q6_K;
            } else if (opts.embd_q8 && (K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5) {
                et = GGML_TYPE_Q8_0;
            }
            res.target_types[ti.name] = et;
            is_fixed[i] = true;
            fixed_bytes += align32(amp_exact_tensor_nbytes(et, K, M, E));
            continue;
        }

        // [M5] Structural / router tensors keep source precision BEFORE any unobserved-tensor quantisation below can pick Q8_0 / AI8H.
        if (opts.keep_structural_full && (ti.role_flags & (AMP_ROLE_STRUCTURAL | AMP_ROLE_MOE_ROUTER)) != 0u) {
            res.target_types[ti.name] = ti.src_type;
            is_fixed[i] = true;
            fixed_bytes += align32(src_exact_nb);
            continue;
        }

        // Guardrail 2b (opt-in --always-on-ai8h). AI8H (8.25 bpw Hadamard 8-bit, smaller than Q8_0 at 8.5) needs K % 128 == 0
        // and M % 16 == 0 (the quantizer asserts on M % 16) and a source wider than 8.25 bpw.
        const bool ai8h_ok = opts.always_on_ai8h && amp_format_eff_bpw(ti.src_type) > 8.25 && (K % 128) == 0 && (M % 16) == 0 &&
                             amp_exact_tensor_nbytes(GGML_TYPE_AI8H, K, M, E) > 0;
        // Tensors the calibration graph never ran (MTP layer): no Hessian, never scored by KLD.
        // Under --always-on-ai8h or --quant-unobserved: FFN (MoE _exps or dense .ffn_{gate,up,down}.) -> plain AI65NL (6.625 bpw, else Q8_0),
        // indexers -> source when keep_indexers_bf16, hc_*/_shexp -> Q8_0 when keep_hc_shexp_q8,
        // everything else -> AI8H (if --always-on-ai8h) else Q8_0 / KEEP. Never enters the MCKP ladder.
        const bool eff_keep_routers_f32   = opts.keep_routers_f32   || opts.protect_agentic;
        const bool eff_keep_indexers_bf16 = opts.keep_indexers_bf16 || opts.protect_agentic;
        const bool eff_keep_hc_shexp_q8   = opts.keep_hc_shexp_q8   || opts.protect_agentic;
        if ((opts.always_on_ai8h || opts.quant_unobserved) && !ti.observed && !(ti.role_flags & AMP_ROLE_MOE_ROUTER)) {
            ggml_type ut = ti.src_type;
            const bool is_unobs_ffn = (E > 1 && ti.name.find("_exps") != std::string::npos) ||
                                      is_bulk_dense_ffn_name(ti.name);
            if (eff_keep_indexers_bf16 && is_indexer_name(ti.name)) {
                ut = ti.src_type;
            } else if (is_unobs_ffn) {
                if (amp_format_eff_bpw(ti.src_type) > 6.625 && (K % 128) == 0 && (M % 16) == 0 &&
                    amp_exact_tensor_nbytes(GGML_TYPE_AI65NL, K, M, E) > 0) {
                    ut = GGML_TYPE_AI65NL;
                } else if ((K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5) {
                    ut = GGML_TYPE_Q8_0;
                }
            } else if (eff_keep_hc_shexp_q8 && is_hc_or_shexp_tensor(ti) &&
                       (ti.src_type == GGML_TYPE_Q8_0 || ((K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5))) {
                ut = GGML_TYPE_Q8_0;
            } else if (ai8h_ok) {
                ut = GGML_TYPE_AI8H;
            } else if ((K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5) {
                ut = GGML_TYPE_Q8_0;
            }
            res.target_types[ti.name] = ut;
            is_fixed[i] = true;
            fixed_bytes += align32(amp_exact_tensor_nbytes(ut, K, M, E));
            continue;
        }

        // Guardrail 3a: Protect sparse/Lightning indexers independently of serialized role_flags (H3: handles legacy .ampcal files)
        if (eff_keep_indexers_bf16 && is_indexer_name(ti.name)) {
            res.target_types[ti.name] = ti.src_type;
            is_fixed[i] = true;
            fixed_bytes += align32(amp_exact_tensor_nbytes(ti.src_type, K, M, E));
            continue;
        }

        // Guardrail 3: Structural / tiny / MoE routers / hyper-connections / indexers / PLE -> ALWAYS Q8_0 (or KEEP/AI8H)
        if (ti.role_flags & (AMP_ROLE_STRUCTURAL | AMP_ROLE_MOE_ROUTER)) {
            ggml_type st = ((K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5) ? GGML_TYPE_Q8_0 : ti.src_type;
            if (opts.keep_structural_full) {
                st = ti.src_type; // [M5] router, residual mixing (hc_*), decay/beta/alpha, conv, indexers: full source precision
            } else if (eff_keep_routers_f32 && (ti.role_flags & AMP_ROLE_MOE_ROUTER)) {
                st = ti.src_type; // Keep routers unquantized (F32/BF16) to eliminate top-k routing drift
            } else if (eff_keep_hc_shexp_q8 && is_hc_or_shexp_tensor(ti) &&
                       (ti.src_type == GGML_TYPE_Q8_0 || ((K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5))) {
                st = GGML_TYPE_Q8_0; // Preserve Qwen 4 Q8_0 fused HC & shexp fast paths (including Q8_0 sources)
            } else if (ai8h_ok && !(ti.role_flags & AMP_ROLE_MOE_ROUTER)) {
                st = GGML_TYPE_AI8H; // --always-on-ai8h: hc_*, shexp, indexers, small ssm
            }
            res.target_types[ti.name] = st;
            is_fixed[i] = true;
            fixed_bytes += align32(amp_exact_tensor_nbytes(st, K, M, E));
            continue;
        }
        // Also protect shared experts / hc_* that were not flagged AMP_ROLE_STRUCTURAL (>= 2M elems) when keep_hc_shexp_q8 is active
        if (eff_keep_hc_shexp_q8 && opts.always_on_ai8h && is_hc_or_shexp_tensor(ti) &&
            (ti.src_type == GGML_TYPE_Q8_0 || ((K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5))) {
            res.target_types[ti.name] = GGML_TYPE_Q8_0;
            is_fixed[i] = true;
            fixed_bytes += align32(amp_exact_tensor_nbytes(GGML_TYPE_Q8_0, K, M, E));
            continue;
        }

        // Guardrail 3b: Optional native NVFP4/MXFP4 preservation (--preserve-nvfp4)
        if (opts.preserve_native_fp4 && (ti.src_type == GGML_TYPE_NVFP4 || ti.src_type == GGML_TYPE_MXFP4)) {
            res.target_types[ti.name] = ti.src_type;
            is_fixed[i] = true;
            fixed_bytes += align32(amp_exact_tensor_nbytes(ti.src_type, K, M, E));
            continue;
        }

        alloc_param_count += (double) K * (double) M * (double) E;
    }

    // Determine exact target byte budget for allocatable trunk+head tensors.
    auto fmt_mib = [](uint64_t b) -> std::string {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.1f MiB", (double) b / (1024.0 * 1024.0));
        return buf;
    };

    uint64_t total_budget = opts.target_total_bytes;
    const bool explicit_byte_budget = (opts.target_total_bytes > 0 || opts.vram_target_mib > 0);
    if (total_budget == 0 && opts.vram_target_mib > 0) {
        uint64_t usable_b = 0, kv_margin_b = 0;
        total_budget = amp_compute_vram_weight_budget(opts, &usable_b, &kv_margin_b);
        if (total_budget == 0) {
            const uint64_t shortfall = (kv_margin_b > usable_b) ? (kv_margin_b - usable_b) : 0u;
            res.error_msg = "infeasible --target-vram: KV cache + compute margin require " +
                            fmt_mib(kv_margin_b) + " > usable VRAM " + fmt_mib(usable_b) +
                            " (shortfall " + fmt_mib(shortfall) + "; reduce --ctx or increase --target-vram)";
            return res;
        }
    }
    uint64_t alloc_budget = 0;
    if (total_budget > 0) {
        // Account for ~16 MiB GGUF header headroom
        const uint64_t hdr_headroom = 16ULL * 1024ULL * 1024ULL;
        if (total_budget <= fixed_bytes + hdr_headroom) {
            const uint64_t req_b = fixed_bytes + hdr_headroom;
            res.error_msg = "infeasible budget: fixed tensors + header require " + fmt_mib(req_b) +
                            " > total weight budget " + fmt_mib(total_budget) +
                            " (shortfall " + fmt_mib(req_b - total_budget) + "; of the fixed bytes " + fmt_mib(ext_fixed_bytes) +
                            " are the planned routed experts and " + fmt_mib(fixed_bytes - ext_fixed_bytes) + " are other fixed tensors)";
            return res;
        }
        alloc_budget = total_budget - fixed_bytes - hdr_headroom;
    } else {
        alloc_budget = (uint64_t) std::llround(alloc_param_count * opts.target_bpw / 8.0);
        total_budget = fixed_bytes + alloc_budget;
    }

    const double est_target_bpw = (explicit_byte_budget && alloc_param_count > 0.0)
        ? (8.0 * (double) alloc_budget / alloc_param_count)
        : opts.target_bpw;

    // Build candidate format ladder for each allocatable MCKP item.
    std::vector<ggml_type> base_ladder = {
        GGML_TYPE_AIT2_U2_512,
        GGML_TYPE_AIF25_V3,
        GGML_TYPE_AIT3_U2_512,
        GGML_TYPE_AIF35_V3,
        GGML_TYPE_AIT4_U2_512,
        GGML_TYPE_AIT5_U,
        GGML_TYPE_AI65NL,
    };
    if (!opts.allow_aif25) {
        base_ladder.erase(std::remove(base_ladder.begin(), base_ladder.end(), GGML_TYPE_AIF25_V3), base_ladder.end());
    }
    if (!opts.allow_aif35) {
        base_ladder.erase(std::remove(base_ladder.begin(), base_ladder.end(), GGML_TYPE_AIF35_V3), base_ladder.end());
    }
    if (!opts.allow_ait3) {
        base_ladder.erase(
            std::remove_if(base_ladder.begin(), base_ladder.end(), [](ggml_type t) {
                return t == GGML_TYPE_AIT2_U2_512 || t == GGML_TYPE_AIF25_V3 ||
                       t == GGML_TYPE_AIT3_U2_512 || t == GGML_TYPE_AIF35_V3;
            }),
            base_ladder.end());
    }

    // [M5] NemoChonk: layers that own ssm_* tensors are linear-attention layers; their attn_* are the mixer.
    std::unordered_set<int32_t> m5_ssm_layers;
    if (opts.m5_nemochonk) {
        for (const auto & t : tensors) {
            if (t.layer_idx >= 0 && t.name.find("ssm_") != std::string::npos) m5_ssm_layers.insert(t.layer_idx);
        }
    }
    auto yaqa_role_bucket = [&](const AmpAllocTensorInfo & ti) -> int {
        if (opts.m5_nemochonk &&
            ((ti.role_flags & AMP_ROLE_OUTPUT) != 0u || ti.name.find("ffn_latent_") != std::string::npos ||
             ti.name.find("ffn_gate_inp") != std::string::npos ||
             (ti.layer_idx >= 0 && m5_ssm_layers.count(ti.layer_idx) && ti.name.find(".attn_") != std::string::npos))) {
            return 10; // trained without 8-bit scales: its own sensitivity group, never pooled with the scaled matrices
        }
        const bool is_moe = ti.is_moe_3d || ((ti.role_flags & AMP_ROLE_MOE_EXPERT) != 0u && ti.ne[2] > 1);
        if (is_moe) return (ti.name.find("ffn_down") != std::string::npos) ? 1 : 2;
        if (ti.role_flags & AMP_ROLE_SHARED_EXP) return 3;
        if (ti.role_flags & AMP_ROLE_SSM_GDN)    return 4;
        if (ti.role_flags & AMP_ROLE_ATTN)       return (ti.name.find("attn_output") != std::string::npos) ? 5 : 6;
        if (ti.name.find("ffn_down") != std::string::npos) return 7;
        if (is_bulk_dense_ffn_name(ti.name))     return 8;
        return 9;
    };
    std::unordered_map<int, double> yaqa_role_median;
    if (yaqa_opt) {
        std::unordered_map<int, std::vector<double>> by_bucket;
        for (const auto & ti : tensors) {
            const double rt = yaqa_opt->tensor_raw_trace(ti.name);
            if (rt > 1e-30 && std::isfinite(rt)) {
                by_bucket[yaqa_role_bucket(ti)].push_back(rt);
            }
        }
        for (auto & kv : by_bucket) {
            auto & v = kv.second;
            if (!v.empty()) {
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                yaqa_role_median[kv.first] = v[v.size() / 2];
            }
        }
    }

    auto fallback_sens_with_yaqa = [&](const AmpAllocTensorInfo & ti) -> double {
        double fb = fallback_role_sensitivity(ti, n_layers_trunk, opts.protect_early_moe);
        if (yaqa_opt) {
            const double rt = yaqa_opt->tensor_raw_trace(ti.name);
            auto mit = yaqa_role_median.find(yaqa_role_bucket(ti));
            if (rt > 1e-30 && std::isfinite(rt) && mit != yaqa_role_median.end() && mit->second > 1e-30) {
                const double ratio = std::clamp(rt / mit->second, 0.35, 3.0);
                fb *= ratio;
            }
        }
        return fb;
    };

    // Calibrate fallback_role_sensitivity onto the EXACT same unit scale as measured probe KLD
    // whenever a partial probe table is present (prevents unprobed tensors from dominating probed ones!).
    double fallback_scale = 1.0;
    if (!probe_map.empty()) {
        std::vector<double> ratios;
        ratios.reserve(probe_map.size());
        for (const auto & ti : tensors) {
            auto pit = probe_map.find(ti.name);
            if (pit == probe_map.end()) continue;
            const double fb = fallback_sens_with_yaqa(ti);
            if (fb > 1e-12 && pit->second.delta_kld > 0.0) {
                ratios.push_back(pit->second.delta_kld / fb);
            }
        }
        if (!ratios.empty()) {
            std::nth_element(ratios.begin(), ratios.begin() + ratios.size() / 2, ratios.end());
            fallback_scale = ratios[ratios.size() / 2];
        }
    }

    const double bpw_ai65nl = amp_format_eff_bpw(GGML_TYPE_AI65NL);

    // Empirically anchored per-format relative distortion curve around b_ref = 3.5 bpw (normalized = 1.0 at 3.5 bpw),
    // with role-specific rate exponent (residual/output bottlenecks suffer steeper low-rate knees than SwiGLU gate/up).
    // Strictly decreasing with bpw across all candidate rungs so Pareto sorting holds monotonically for every role.
    // NOTE: Initial rung constants are anchored to Gaussian H-LDLQ SQNR ratios and require E21 KLD recalibration in GPU gates.
    auto empirical_rung_rel = [&](ggml_type t, const AmpAllocTensorInfo & ti) -> double {
        double base_rel = 0.0;
        switch (t) {
            case GGML_TYPE_AIT2_U2:
            case GGML_TYPE_AIT2_U2_512:  base_rel = 9.20; break;
            case GGML_TYPE_AIT2_U:       base_rel = 8.20; break;
            case GGML_TYPE_AIF25_V3:     base_rel = 3.65; break;
            case GGML_TYPE_AIF25_V3_128: base_rel = 3.40; break;
            case GGML_TYPE_AIT3_U2:
            case GGML_TYPE_AIT3_U2_512:  base_rel = 1.85; break;
            case GGML_TYPE_AIT3_U:       base_rel = 1.68; break;
            case GGML_TYPE_AIF35_V3:     base_rel = 0.92; break;
            case GGML_TYPE_AIF35_V3_128: base_rel = 0.88; break;
            case GGML_TYPE_AIT4_U2:
            case GGML_TYPE_AIT4_U2_512:  base_rel = 0.46; break;
            case GGML_TYPE_AIT4_U:       base_rel = 0.42; break;
            case GGML_TYPE_AIT5_U:       base_rel = 0.115; break;
            case GGML_TYPE_Q6_K:         base_rel = 0.036; break;
            case GGML_TYPE_AI65NL:       base_rel = 0.024; break;
            case GGML_TYPE_AI8H:         base_rel = 0.0055; break;
            case GGML_TYPE_Q8_0:         base_rel = 0.0050; break;
            default:                     base_rel = std::pow(2.0, -1.74 * (amp_format_eff_bpw(t) - 3.5)); break;
        }
        const double gamma = amp_mckp_role_gamma(ti);
        return std::pow(base_rel, gamma);
    };

    const bool use_empirical_curve = (std::fabs(opts.power_law_alpha - 1.74) <= 1e-6);
    auto tensor_base_sensitivity = [&](const AmpAllocTensorInfo & ti) -> double {
        auto pit = probe_map.find(ti.name);
        if (pit != probe_map.end()) {
            // For 3D MoE experts, refine single-pass probe with low-variance YAQA token-coverage Fisher trace when present.
            double scale = pit->second.delta_kld;
            if (yaqa_opt && (ti.is_moe_3d || ((ti.role_flags & AMP_ROLE_MOE_EXPERT) != 0u && ti.ne[2] > 1))) {
                const double rt = yaqa_opt->tensor_raw_trace(ti.name);
                auto mit = yaqa_role_median.find(yaqa_role_bucket(ti));
                if (rt > 1e-30 && std::isfinite(rt) && mit != yaqa_role_median.end() && mit->second > 1e-30) {
                    scale *= std::sqrt(std::clamp(rt / mit->second, 0.35, 3.0));
                }
            }
            return scale;
        }
        return fallback_sens_with_yaqa(ti) * fallback_scale;
    };

    auto tensor_sensitivity_at_bpw = [&](const AmpAllocTensorInfo & ti, double bpw) -> double {
        return tensor_base_sensitivity(ti) * std::pow(2.0, -opts.power_law_alpha * (bpw - 3.5));
    };

    auto tensor_choice_kld = [&](const AmpAllocTensorInfo & ti, ggml_type resolved) -> double {
        if (!use_empirical_curve) {
            if (resolved == GGML_TYPE_AI8H && ti.observed) {
                return tensor_sensitivity_at_bpw(ti, bpw_ai65nl) * 0.23;
            }
            return tensor_sensitivity_at_bpw(ti, amp_format_eff_bpw(resolved));
        }
        return tensor_base_sensitivity(ti) * empirical_rung_rel(resolved, ti);
    };

    const bool unpair_hi_active = opts.unpair_swiglu_hi && est_target_bpw >= 4.0;
    const bool do_pair_swiglu   = opts.pair_swiglu && !unpair_hi_active;

    // Identify recurrent/GDN layers and whether this architecture has a routed 3D MoE trunk.
    std::unordered_set<int32_t> ssm_layers;
    bool has_moe_trunk = false;
    for (const auto & t : tensors) {
        if (t.is_moe_3d || ((t.role_flags & AMP_ROLE_MOE_EXPERT) != 0u && t.ne[2] > 1)) {
            has_moe_trunk = true;
        }
        if (t.layer_idx >= 0 && ((t.role_flags & AMP_ROLE_SSM_GDN) != 0u || t.name.find("ssm_") != std::string::npos)) {
            ssm_layers.insert(t.layer_idx);
        }
    }

    auto min_bpw_floor_for = [&](size_t idx) -> double {
        const auto & ti = tensors[idx];
        double fl = 2.0;
        // Guardrail 4: Output head & MTP head >= 5.0 (<3.2), >= 6.5 (AI65NL/Q6_K at 3.2..4.5), >= 8.0 (AI8H/Q8_0 at >= 4.5 bpw)
        if (opts.protect_head && (ti.role_flags & AMP_ROLE_OUTPUT)) {
            fl = std::max(fl, 5.0);
            if (est_target_bpw >= 3.2) {
                fl = std::max(fl, 6.5);
            }
            if (est_target_bpw >= 4.5) {
                fl = std::max(fl, 8.0);
            }
            return fl;
        }
        // Guardrail 5 (Major #8): Early layers (blk.0 .. min(7, n_layers_trunk-1)) protected >= 4-bit down to 3.2 bpw!
        // Decouple blk.0..7 3D routed MoE experts from protect_early across all tiers (down to 2.5 at <3.7, >=3.0 at >=3.7)
        // unless --protect-early-moe is set, shifting bits to deep reasoning layers and ffn_down_exps.
        const bool is_routed_moe_3d = ti.is_moe_3d || ((ti.role_flags & AMP_ROLE_MOE_EXPERT) != 0u && ti.ne[2] > 1);
        const bool exempt_early_moe = (!opts.protect_early_moe && is_routed_moe_3d);
        if (opts.protect_early && ti.layer_idx >= 0) {
            if (exempt_early_moe) {
                if (ti.layer_idx < early_layer_cap && est_target_bpw >= 3.0) {
                    fl = std::max(fl, 2.5);
                }
            } else {
                if (ti.layer_idx == 0) {
                    fl = std::max(fl, (est_target_bpw >= 3.2) ? 4.0 : 3.0);
                } else if (ti.layer_idx < early_layer_cap && est_target_bpw >= 3.2) {
                    fl = std::max(fl, 4.0);
                }
            }
        }
        // Guardrail 5b: Final 2 trunk transformer layers (blk.N_trunk-2..N_trunk-1) dense/attn/GDN/shexp protected
        // (routed 3D MoE experts in final 2 layers are exempt so L20..L34 reasoning experts keep budget priority).
        if (opts.protect_final && !is_routed_moe_3d && n_layers_trunk >= 4u &&
            ti.layer_idx >= (int32_t) n_layers_trunk - 2 && ti.layer_idx < (int32_t) n_layers_trunk) {
            if (est_target_bpw >= 5.2) {
                const bool is_final_out = (ti.name.find("ffn_down") != std::string::npos ||
                                           ti.name.find("attn_output") != std::string::npos ||
                                           ti.name.find("ssm_out") != std::string::npos);
                fl = std::max(fl, is_final_out ? 6.5 : 5.0);
            } else if (est_target_bpw >= 3.2) {
                fl = std::max(fl, 4.0);
            }
        }
        // Guardrail 5c: Compounding-drift protection for recurrent/GDN projections & MoE QSA/shared-experts (--agentic-protect)
        if (opts.protect_agentic && est_target_bpw >= 3.0) {
            const bool is_gdn_proj = ((ti.role_flags & AMP_ROLE_SSM_GDN) != 0u) ||
                (ti.layer_idx >= 0 && ssm_layers.count(ti.layer_idx) &&
                 (ti.name.find("attn_qkv") != std::string::npos || ti.name.find("attn_gate") != std::string::npos ||
                  (opts.m5_nemochonk && (
                  // [M5-ENC] NemoChonk linear-attention layers carry their mixer as separate attn_q / attn_k / attn_v / attn_out;
                  // in a layer that also owns ssm_* tensors every attn_* weight belongs to the recurrent mixer.
                  ti.name.find(".attn_q.") != std::string::npos || ti.name.find(".attn_k.") != std::string::npos ||
                  ti.name.find(".attn_v.") != std::string::npos || ti.name.find(".attn_output.") != std::string::npos))));
            const bool is_moe_core_proj = has_moe_trunk && !is_routed_moe_3d &&
                ((ti.role_flags & (AMP_ROLE_ATTN | AMP_ROLE_SHARED_EXP)) != 0u);
            if (is_gdn_proj || is_moe_core_proj) {
                fl = std::max(fl, (est_target_bpw >= 4.0) ? 6.5 : 5.0);
            }
        }
        // Guardrail 5d: Never crush attention or recurrent/GDN projections below 4-bit (tiny byte cost, high KLD sensitivity).
        if (!is_routed_moe_3d && (ti.role_flags & (AMP_ROLE_ATTN | AMP_ROLE_SSM_GDN)) != 0u) {
            fl = std::max(fl, 4.0);
        }
        // When --unpair-swiglu-hi is active (>= 4.0 bpw), never let either unpaired SwiGLU side drop below 4-bit.
        if (unpair_hi_active &&
            (paired_partner.count(idx) ||
             ti.name.find("ffn_gate") != std::string::npos ||
             ti.name.find("ffn_up") != std::string::npos)) {
            fl = std::max(fl, 4.0);
        }
        // Never allow 2-bit when target bitrate is comfortably >= 3.7 bpw
        if (est_target_bpw >= 3.7) fl = std::max(fl, 3.0);
        return fl;
    };

    std::vector<MckpItem> items;
    std::unordered_set<size_t> visited_idx;

    for (size_t i = 0; i < tensors.size(); ++i) {
        if (is_fixed[i]) {
            res.fixed_tensors.insert(tensors[i].name);
        }
    }
    // [P0 #2 + P1 #5] Pre-validate complete, non-fixed, observed non-MTP B2 FFN layouts before building MCKP items.
    std::unordered_set<int32_t> valid_auto_bucket_layers;
    if (opts.moe_bucket_auto) {
        struct AutoB2LayerCheck {
            int64_t n_exp   = -1;
            int64_t k_in    = -1;
            int64_t m_ffn   = -1;
            int     n_gate  = 0;
            int     n_up    = 0;
            int     n_gu    = 0;
            int     n_down  = 0;
            bool    bad     = false;
        };
        std::unordered_map<int32_t, AutoB2LayerCheck> checks;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto & ti = tensors[i];
            if (!ti.is_moe_3d || ti.layer_idx < 0 || ti.ne[2] < 2) continue;
            std::string hn, cn, pn;
            if (!amp_bucket_split_tensor_names(ti.name, hn, cn, pn)) continue;
            auto & ck = checks[ti.layer_idx];
            if (is_fixed[i] || !ti.observed || (ti.role_flags & AMP_ROLE_MTP) != 0u) {
                ck.bad = true;
                continue;
            }
            if (ck.n_exp < 0) ck.n_exp = ti.ne[2];
            else if (ck.n_exp != ti.ne[2]) ck.bad = true;
            if (ti.name.find(".ffn_gate_up_exps.weight") != std::string::npos) {
                ++ck.n_gu;
            } else if (ti.name.find(".ffn_gate_exps.weight") != std::string::npos) {
                ++ck.n_gate;
                if (ck.k_in >= 0 && (ck.k_in != ti.ne[0] || ck.m_ffn != ti.ne[1])) ck.bad = true;
                ck.k_in = ti.ne[0]; ck.m_ffn = ti.ne[1];
            } else if (ti.name.find(".ffn_up_exps.weight") != std::string::npos) {
                ++ck.n_up;
                if (ck.k_in >= 0 && (ck.k_in != ti.ne[0] || ck.m_ffn != ti.ne[1])) ck.bad = true;
                ck.k_in = ti.ne[0]; ck.m_ffn = ti.ne[1];
            } else if (ti.name.find(".ffn_down_exps.weight") != std::string::npos) {
                ++ck.n_down;
            } else {
                ck.bad = true;
            }
        }
        for (const auto & kv : checks) {
            const auto & ck = kv.second;
            const bool sep_ok = (ck.n_gate == 1 && ck.n_up == 1 && ck.n_gu == 0 && ck.n_down == 1);
            const bool mrg_ok = (ck.n_gate == 0 && ck.n_up == 0 && ck.n_gu == 1 && ck.n_down == 1);
            if (!ck.bad && (sep_ok || mrg_ok)) {
                valid_auto_bucket_layers.insert(kv.first);
            }
        }
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        if (is_fixed[i] || visited_idx.count(i)) continue;

        MckpItem item;
        item.tensor_indices.push_back(i);
        visited_idx.insert(i);

        // Under --moe-bucket-auto, group all splittable 3D MoE tensors of a validated layer into one MCKP item
        // so the layer shares a single consistent perm[E] and (t_hot, t_cold, hot_frac) or unsplit decision.
        bool is_auto_bucket_layer = false;
        if (opts.moe_bucket_auto && tensors[i].is_moe_3d &&
            valid_auto_bucket_layers.count(tensors[i].layer_idx) != 0u) {
            std::string hn0, cn0, pn0;
            if (amp_bucket_split_tensor_names(tensors[i].name, hn0, cn0, pn0)) {
                is_auto_bucket_layer = true;
                for (size_t j = i + 1; j < tensors.size(); ++j) {
                    if (is_fixed[j] || visited_idx.count(j)) continue;
                    if (!tensors[j].is_moe_3d || tensors[j].layer_idx != tensors[i].layer_idx ||
                        tensors[j].ne[2] != tensors[i].ne[2]) continue;
                    std::string hnj, cnj, pnj;
                    if (amp_bucket_split_tensor_names(tensors[j].name, hnj, cnj, pnj)) {
                        item.tensor_indices.push_back(j);
                        visited_idx.insert(j);
                    }
                }
            }
        } else if (do_pair_swiglu) {
            auto pit = paired_partner.find(i);
            if (pit != paired_partner.end() && !is_fixed[pit->second] && !visited_idx.count(pit->second)) {
                item.tensor_indices.push_back(pit->second);
                visited_idx.insert(pit->second);
            }
        }

        double floor_bpw = 2.0;
        for (size_t idx : item.tensor_indices) {
            const double tf = min_bpw_floor_for(idx);
            res.min_bpw_floors[tensors[idx].name] = tf;
            floor_bpw = std::max(floor_bpw, tf);
        }

        std::vector<MckpChoice> raw_choices;
        // Never upsample an already-quantized tensor (e.g. native NVFP4/MXFP4 at 4.5 bpw) to a wider format:
        // cap candidate bpw at the source tensor's own precision and include native source pass-through!
        double max_src_bpw = 32.0;
        bool has_native_quant_src = false;
        for (size_t idx : item.tensor_indices) {
            const ggml_type st = tensors[idx].src_type;
            if (ggml_is_quantized(st)) {
                has_native_quant_src = true;
                max_src_bpw = std::min(max_src_bpw, amp_format_eff_bpw(st));
            }
        }
        const double eff_floor_bpw = has_native_quant_src ? std::min(floor_bpw, max_src_bpw) : floor_bpw;

        // --always-on-ai8h: calibrated non-FFN linears (attn, ssm_out, qkv_gate, output) choose only between AI65NL and AI8H;
        // bulk FFN (MoE routed experts AND dense ffn_{gate,up,down}) stays on the main MCKP ladder.
        // --experts-ai8h: routed MoE expert items add AI8H (8.25 bpw) as a surplus top rung on their ladder.
        bool item_always_on = opts.always_on_ai8h;
        bool item_all_experts = true;
        bool item_ai8h_compat = true;
        for (size_t idx : item.tensor_indices) {
            const auto & tt = tensors[idx];
            const int64_t tM = std::max<int64_t>(1, tt.ne[1]), tE = std::max<int64_t>(1, tt.ne[2]);
            const bool is_exp = (tE > 1 && tt.name.find("_exps") != std::string::npos);
            const bool is_dense_ffn = !is_exp && is_bulk_dense_ffn_name(tt.name);
            if (is_exp || is_dense_ffn || (tt.ne[0] % 128) != 0 || (tM % 16) != 0) item_always_on = false;
            if (!is_exp) item_all_experts = false;
            if (amp_format_eff_bpw(tt.src_type) <= 8.25 || (tt.ne[0] % 128) != 0 || (tM % 16) != 0) {
                item_ai8h_compat = false;
            }
        }
        static const std::vector<ggml_type> always_on_ladder = { GGML_TYPE_AI65NL, GGML_TYPE_AI8H };
        std::vector<ggml_type> custom_ladder;
        const bool is_single_output = (item.tensor_indices.size() == 1u) &&
            ((tensors[item.tensor_indices[0]].role_flags & AMP_ROLE_OUTPUT) != 0u);
        const std::vector<ggml_type> * ladder_ptr = item_always_on ? &always_on_ladder : &base_ladder;
        if (opts.experts_ai8h && item_all_experts && item_ai8h_compat) {
            custom_ladder = base_ladder;
            custom_ladder.push_back(GGML_TYPE_AI8H);
            ladder_ptr = &custom_ladder;
        } else if (!item_always_on && is_single_output) {
            custom_ladder = base_ladder;
            custom_ladder.push_back(GGML_TYPE_AI8H);
            ladder_ptr = &custom_ladder;
        }
        const std::vector<ggml_type> & ladder_used = *ladder_ptr;
        const bool weight_experts = opts.always_on_ai8h && !opts.experts_ai8h && item_all_experts;
        item.is_expert_item = item_all_experts;
        for (ggml_type req : ladder_used) {
            if (amp_format_eff_bpw(req) + 1e-6 < eff_floor_bpw) continue;
            if (has_native_quant_src && amp_format_eff_bpw(req) > max_src_bpw + 1e-6) continue;
            MckpChoice ch;
            bool ok_ch = true;
            double bpw_num = 0.0, bpw_den = 0.0;
            for (size_t idx : item.tensor_indices) {
                const auto & ti = tensors[idx];
                const int64_t K = ti.ne[0], M = std::max<int64_t>(1, ti.ne[1]), E = std::max<int64_t>(1, ti.ne[2]);
                ggml_type resolved = amp_resolve_compatible_type(req, K, M, E, ti.src_type);
                if (ggml_is_quantized(ti.src_type) && amp_format_eff_bpw(resolved) > amp_format_eff_bpw(ti.src_type) + 1e-6) {
                    resolved = ti.src_type;
                }
                const size_t nb = amp_exact_tensor_nbytes(resolved, K, M, E);
                if (nb == 0) { ok_ch = false; break; }
                const double b = amp_format_eff_bpw(resolved);
                ch.types.push_back(resolved);
                ch.bytes += align32((uint64_t) nb);
                ch.kld   += tensor_choice_kld(ti, resolved) * (weight_experts ? opts.expert_kld_weight : 1.0);
                const double pcnt = (double) K * (double) M * (double) E;
                bpw_num += b * pcnt;
                bpw_den += pcnt;
            }
            if (!ok_ch) continue;
            ch.bpw = (bpw_den > 0.0) ? (bpw_num / bpw_den) : amp_format_eff_bpw(req);
            raw_choices.push_back(std::move(ch));
        }

        // [Upgrade B] Joint per-layer 2-bucket search inside MCKP (--moe-bucket-auto):
        // Evaluate 2-bucket (t_hot, t_cold, hot_frac) candidates alongside unsplit rungs, weighted by
        // each layer's actual cumulative calibration energy share of the top n_hot experts.
        if (is_auto_bucket_layer) {
            const int32_t layer_idx = tensors[item.tensor_indices[0]].layer_idx;
            const int64_t E = tensors[item.tensor_indices[0]].ne[2];
            // [P0 #1] Collect nominal ladder rungs whose per-tensor resolved formats are all 3D-compatible
            // (allows mismatched K_gate vs K_down divisibility, e.g. K_gate=2048 -> AIT3_U2_512 & K_down=768 -> AIT3_U).
            std::vector<ggml_type> compat_rungs;
            for (ggml_type req : ladder_used) {
                if (amp_format_eff_bpw(req) + 1e-6 < eff_floor_bpw) continue;
                if (has_native_quant_src && amp_format_eff_bpw(req) > max_src_bpw + 1e-6) continue;
                bool all_ok = true;
                for (size_t idx : item.tensor_indices) {
                    const auto & ti = tensors[idx];
                    const int64_t K = ti.ne[0], M = std::max<int64_t>(1, ti.ne[1]);
                    ggml_type rt = amp_resolve_compatible_type(req, K, M, E, ti.src_type);
                    if (ggml_is_quantized(ti.src_type) && amp_format_eff_bpw(rt) > amp_format_eff_bpw(ti.src_type) + 1e-6) {
                        rt = ti.src_type;
                    }
                    if (!amp_is_type_compatible_for_shape(rt, K, M, E) || amp_exact_tensor_nbytes(rt, K, M, E) == 0) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok && std::find(compat_rungs.begin(), compat_rungs.end(), req) == compat_rungs.end()) {
                    compat_rungs.push_back(req);
                }
            }
            std::sort(compat_rungs.begin(), compat_rungs.end(), [](ggml_type a, ggml_type b) {
                return amp_format_eff_bpw(a) < amp_format_eff_bpw(b);
            });

            // Cumulative top-n_hot energy share from layer calibration scores (falls back to uniform if absent).
            std::vector<double> cum_energy((size_t) E + 1u, 0.0);
            bool have_scores = false;
            auto sit = opts.moe_layer_expert_scores.find(layer_idx);
            if (sit != opts.moe_layer_expert_scores.end() && (int64_t) sit->second.size() == E) {
                std::vector<double> s_desc;
                s_desc.reserve((size_t) E);
                double sum_s = 0.0;
                for (double v : sit->second) {
                    const double sv = (std::isfinite(v) && v > 0.0) ? v : 0.0;
                    s_desc.push_back(sv);
                    sum_s += sv;
                }
                if (sum_s > 0.0) {
                    std::sort(s_desc.begin(), s_desc.end(), std::greater<double>());
                    double acc = 0.0;
                    for (int64_t k = 0; k < E; ++k) {
                        acc += s_desc[(size_t) k];
                        cum_energy[(size_t) (k + 1)] = acc / sum_s;
                    }
                    have_scores = true;
                }
            }
            if (!have_scores) {
                for (int64_t k = 1; k <= E; ++k) {
                    cum_energy[(size_t) k] = (double) k / (double) E;
                }
            }

            const uint64_t perm_bytes = align32((uint64_t) E * sizeof(uint16_t));
            const uint64_t vram_map_overhead = (opts.vram_target_mib > 0) ? ((uint64_t) E * 2u * sizeof(float)) : 0u;
            static const double kHotFracs[] = { 0.20, 0.40, 0.60, 0.80 };
            for (size_t ic = 0; ic + 1 < compat_rungs.size(); ++ic) {
                const ggml_type req_cold = compat_rungs[ic];
                for (size_t ih = ic + 1; ih < std::min(compat_rungs.size(), ic + 3u); ++ih) {
                    const ggml_type req_hot = compat_rungs[ih];
                    if (amp_format_eff_bpw(req_hot) - amp_format_eff_bpw(req_cold) > 2.1) continue;
                    for (double hf : kHotFracs) {
                        int64_t n_hot = (int64_t) std::llround(hf * (double) E);
                        n_hot = std::max<int64_t>(1, std::min<int64_t>(E - 1, n_hot));
                        const int64_t n_cold = E - n_hot;
                        const double e_hot  = std::clamp(cum_energy[(size_t) n_hot], 0.0, 1.0);
                        const double e_cold = 1.0 - e_hot;

                        MckpChoice ch;
                        ch.is_bucket_split     = true;
                        ch.bucket_layer_idx    = layer_idx;
                        ch.bucket_hot_frac     = hf;
                        ch.bucket_t_hot        = req_hot;
                        ch.bucket_t_cold       = req_cold;
                        ch.vram_overhead_bytes = vram_map_overhead;
                        ch.bytes               = perm_bytes + vram_map_overhead;
                        bool ok_ch = true;
                        bool any_distinct = false;
                        double bpw_num = 0.0, bpw_den = 0.0;
                        for (size_t idx : item.tensor_indices) {
                            const auto & ti = tensors[idx];
                            const int64_t K = ti.ne[0], M = std::max<int64_t>(1, ti.ne[1]);
                            ggml_type th = amp_resolve_compatible_type(req_hot,  K, M, E, ti.src_type);
                            ggml_type tc = amp_resolve_compatible_type(req_cold, K, M, E, ti.src_type);
                            if (ggml_is_quantized(ti.src_type)) {
                                if (amp_format_eff_bpw(th) > amp_format_eff_bpw(ti.src_type) + 1e-6) th = ti.src_type;
                                if (amp_format_eff_bpw(tc) > amp_format_eff_bpw(ti.src_type) + 1e-6) tc = ti.src_type;
                            }
                            if (amp_format_eff_bpw(th) + 1e-6 < amp_format_eff_bpw(tc)) { ok_ch = false; break; }
                            if (th != tc) any_distinct = true;
                            const size_t nb_h = amp_exact_tensor_nbytes(th, K, M, n_hot);
                            const size_t nb_c = amp_exact_tensor_nbytes(tc, K, M, n_cold);
                            if (nb_h == 0 || nb_c == 0) { ok_ch = false; break; }
                            ch.types.push_back(th);
                            ch.bucket_types_cold.push_back(tc);
                            ch.bytes += align32((uint64_t) nb_h) + align32((uint64_t) nb_c);
                            const double loss_h = tensor_choice_kld(ti, th);
                            const double loss_c = tensor_choice_kld(ti, tc);
                            ch.kld += (e_hot * loss_h + e_cold * loss_c) * (weight_experts ? opts.expert_kld_weight : 1.0);
                            const double p_h = (double) K * (double) M * (double) n_hot;
                            const double p_c = (double) K * (double) M * (double) n_cold;
                            bpw_num += amp_format_eff_bpw(th) * p_h + amp_format_eff_bpw(tc) * p_c;
                            bpw_den += p_h + p_c;
                        }
                        if (!ok_ch || !any_distinct) continue;
                        ch.bpw = (bpw_den > 0.0) ? (bpw_num / bpw_den) : amp_format_eff_bpw(req_hot);
                        raw_choices.push_back(std::move(ch));
                    }
                }
            }
        }

        // For already-quantized sources (e.g. native NVFP4/MXFP4/Q8_0), always include exact pass-through as top choice!
        if (has_native_quant_src) {
            MckpChoice ch;
            bool ok_ch = true;
            double bpw_num = 0.0, bpw_den = 0.0;
            for (size_t idx : item.tensor_indices) {
                const auto & ti = tensors[idx];
                const int64_t K = ti.ne[0], M = std::max<int64_t>(1, ti.ne[1]), E = std::max<int64_t>(1, ti.ne[2]);
                const size_t nb = amp_exact_tensor_nbytes(ti.src_type, K, M, E);
                if (nb == 0) { ok_ch = false; break; }
                const double b = amp_format_eff_bpw(ti.src_type);
                ch.types.push_back(ti.src_type);
                ch.bytes += align32((uint64_t) nb);
                const bool zero_err_fp4 = opts.mckp_allow_passthrough_fp4 &&
                    (ti.src_type == GGML_TYPE_NVFP4 || ti.src_type == GGML_TYPE_MXFP4);
                ch.kld   += zero_err_fp4 ? 0.0 : (tensor_sensitivity_at_bpw(ti, b) * 0.85); // Zero error vs native FP4 teacher or slight bonus for zero re-quantization loss
                const double pcnt = (double) K * (double) M * (double) E;
                bpw_num += b * pcnt;
                bpw_den += pcnt;
            }
            if (ok_ch) {
                ch.bpw = (bpw_den > 0.0) ? (bpw_num / bpw_den) : max_src_bpw;
                raw_choices.push_back(std::move(ch));
            }
        }

        // Safety net: if floor excluded everything (e.g. non-aligned head), allow Q6_K / Q8_0 / KEEP.
        if (raw_choices.empty()) {
            for (ggml_type fb : { GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
                MckpChoice ch;
                bool ok_ch = true;
                for (size_t idx : item.tensor_indices) {
                    const auto & ti = tensors[idx];
                    const int64_t K = ti.ne[0], M = std::max<int64_t>(1, ti.ne[1]), E = std::max<int64_t>(1, ti.ne[2]);
                    ggml_type rt = amp_resolve_compatible_type(fb, K, M, E, ti.src_type);
                    const size_t nb = amp_exact_tensor_nbytes(rt, K, M, E);
                    if (nb == 0) { ok_ch = false; break; }
                    ch.types.push_back(rt);
                    ch.bytes += align32((uint64_t) nb);
                    ch.kld   += tensor_sensitivity_at_bpw(ti, amp_format_eff_bpw(rt));
                }
                if (ok_ch) { ch.bpw = amp_format_eff_bpw(fb); raw_choices.push_back(std::move(ch)); }
            }
        }
        if (raw_choices.empty()) {
            res.error_msg = "no compatible quantization format for tensor '" + tensors[i].name + "'";
            return res;
        }

        // Sort ascending by bytes, deduplicate equal-byte choices keeping lowest KLD, enforce strictly decreasing KLD.
        std::sort(raw_choices.begin(), raw_choices.end(), [](const MckpChoice & a, const MckpChoice & b) {
            if (a.bytes != b.bytes) return a.bytes < b.bytes;
            return a.kld < b.kld;
        });
        for (auto & ch : raw_choices) {
            if (item.choices.empty()) {
                item.choices.push_back(std::move(ch));
            } else if (ch.bytes == item.choices.back().bytes) {
                continue; // strictly worse or equal KLD at same bytes
            } else if (ch.kld < item.choices.back().kld - 1e-15) {
                item.choices.push_back(std::move(ch));
            }
        }
        items.push_back(std::move(item));
    }

    // Surplus-only --experts-ai8h guardrail:
    // Never downgrade calibrated tensors below AI65NL (6.625 bpw Hessian LDLQ) to fund AI8H
    // upgrades on other MoE experts. Only activates when at least one expert item actually offers an
    // AI8H upgrade; if budget < all-AI65NL, cap experts at AI65NL (strip AI8H); if budget >= all-AI65NL,
    // floor every item at its AI65NL rung and spend only genuine surplus on AI8H.
    if (opts.experts_ai8h && !items.empty()) {
        bool any_expert_ai8h_choice = false;
        for (const auto & it : items) {
            if (!it.is_expert_item || it.choices.size() <= 1) continue;
            for (const auto & ch : it.choices) {
                for (ggml_type dt : ch.types) {
                    if (dt == GGML_TYPE_AI8H) { any_expert_ai8h_choice = true; break; }
                }
                if (any_expert_ai8h_choice) break;
            }
            if (any_expert_ai8h_choice) break;
        }
        if (any_expert_ai8h_choice) {
            std::vector<size_t> c65_idx(items.size(), 0);
            uint64_t tier65_bytes = 0;
            for (size_t i = 0; i < items.size(); ++i) {
                const auto & chs = items[i].choices;
                size_t best_j = 0;
                for (size_t j = 0; j < chs.size(); ++j) {
                    if (chs[j].bpw <= bpw_ai65nl + 1e-6) {
                        best_j = j;
                    }
                }
                c65_idx[i] = best_j;
                tier65_bytes += chs[best_j].bytes;
            }
            if (alloc_budget < tier65_bytes) {
                for (auto & it : items) {
                    if (!it.is_expert_item || it.choices.size() <= 1) continue;
                    std::vector<MckpChoice> filtered;
                    filtered.reserve(it.choices.size());
                    for (auto & ch : it.choices) {
                        bool has_ai8h = false;
                        for (ggml_type dt : ch.types) {
                            if (dt == GGML_TYPE_AI8H) { has_ai8h = true; break; }
                        }
                        if (!has_ai8h) filtered.push_back(std::move(ch));
                    }
                    if (!filtered.empty()) {
                        it.choices = std::move(filtered);
                    }
                }
            } else {
                for (size_t i = 0; i < items.size(); ++i) {
                    if (c65_idx[i] > 0) {
                        items[i].choices.erase(items[i].choices.begin(), items[i].choices.begin() + (ptrdiff_t) c65_idx[i]);
                    }
                }
            }
        }
    }

    // Compute min and max feasible bytes across all MCKP items.
    uint64_t min_bytes = 0, max_bytes = 0;
    for (const auto & it : items) {
        min_bytes += it.choices.front().bytes;
        max_bytes += it.choices.back().bytes;
    }

    // Major #6: If an explicit VRAM/byte budget is strictly below the minimum guarded size, abort with exact MiB shortfall!
    if (explicit_byte_budget && alloc_budget < min_bytes) {
        const uint64_t shortfall = min_bytes - alloc_budget;
        const uint64_t hdr_headroom = 16ULL * 1024ULL * 1024ULL;
        res.error_msg = "infeasible --target-vram / byte budget: minimum guarded quantization requires " +
                        fmt_mib(fixed_bytes + min_bytes + hdr_headroom) + " > budget " + fmt_mib(total_budget) +
                        " (shortfall " + fmt_mib(shortfall) + "; reduce --ctx or increase --target-vram) | breakdown: routed experts (planned) " +
                        fmt_mib(ext_fixed_bytes) + ", other fixed tensors " + fmt_mib(fixed_bytes - ext_fixed_bytes) +
                        ", allocatable tensors at their protection floors " + fmt_mib(min_bytes) + ", header " + fmt_mib(hdr_headroom);
        res.fixed_bytes = fixed_bytes; res.external_fixed_bytes = ext_fixed_bytes; res.min_alloc_bytes = min_bytes;
        res.max_alloc_bytes = max_bytes; res.budget_bytes = total_budget;
        return res;
    }
    res.external_fixed_bytes = ext_fixed_bytes; res.min_alloc_bytes = min_bytes; res.max_alloc_bytes = max_bytes;

    if (alloc_budget <= min_bytes) {
        for (auto & it : items) it.chosen = 0;
    } else if (alloc_budget >= max_bytes) {
        for (auto & it : items) it.chosen = it.choices.size() - 1;
    } else {
        // Lagrangian binary search minimizing sum(kld_i + lambda * bytes_i)
        auto eval_lambda = [&](double lam) -> uint64_t {
            uint64_t used = 0;
            for (auto & it : items) {
                size_t best_j = 0;
                double best_obj = it.choices[0].kld + lam * (double) it.choices[0].bytes;
                for (size_t j = 1; j < it.choices.size(); ++j) {
                    const double obj = it.choices[j].kld + lam * (double) it.choices[j].bytes;
                    if (obj < best_obj) {
                        best_obj = obj;
                        best_j = j;
                    }
                }
                it.chosen = best_j;
                used += it.choices[best_j].bytes;
            }
            return used;
        };

        double lo = 0.0, hi = 1e-6;
        while (eval_lambda(hi) > alloc_budget && hi < 1e12) hi *= 4.0;
        for (int iter = 0; iter < 60; ++iter) {
            const double mid = 0.5 * (lo + hi);
            if (eval_lambda(mid) > alloc_budget) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        uint64_t used = eval_lambda(hi);

        // Exact discrete repair: downgrade worst KLD-per-byte items if slightly over, upgrade best if under!
        while (used > alloc_budget) {
            size_t best_i = SIZE_MAX;
            double min_slope = 1e300;
            for (size_t i = 0; i < items.size(); ++i) {
                const size_t c = items[i].chosen;
                if (c == 0) continue;
                const double d_kld   = items[i].choices[c - 1].kld - items[i].choices[c].kld;
                const double d_bytes = (double) (items[i].choices[c].bytes - items[i].choices[c - 1].bytes);
                const double slope   = d_kld / std::max(d_bytes, 1.0);
                if (slope < min_slope) {
                    min_slope = slope;
                    best_i = i;
                }
            }
            if (best_i == SIZE_MAX) break;
            const size_t c = items[best_i].chosen;
            used -= (items[best_i].choices[c].bytes - items[best_i].choices[c - 1].bytes);
            items[best_i].chosen = c - 1;
        }

        // Greedy residual fill: spend remaining headroom on highest KLD-saved per byte upgrades!
        while (true) {
            size_t best_i = SIZE_MAX;
            double max_slope = -1.0;
            for (size_t i = 0; i < items.size(); ++i) {
                const size_t c = items[i].chosen;
                if (c + 1 >= items[i].choices.size()) continue;
                const uint64_t add_b = items[i].choices[c + 1].bytes - items[i].choices[c].bytes;
                if (used + add_b > alloc_budget) continue;
                const double d_kld = items[i].choices[c].kld - items[i].choices[c + 1].kld;
                const double slope = d_kld / std::max((double) add_b, 1.0);
                if (slope > max_slope) {
                    max_slope = slope;
                    best_i = i;
                }
            }
            if (best_i == SIZE_MAX) break;
            const size_t c = items[best_i].chosen;
            used += (items[best_i].choices[c + 1].bytes - items[best_i].choices[c].bytes);
            items[best_i].chosen = c + 1;
        }
    }

    // Materialize final per-tensor assignments and summary stats.
    uint64_t alloc_used = 0;
    double   est_kld = 0.0;
    for (const auto & it : items) {
        const auto & ch = it.choices[it.chosen];
        alloc_used += (ch.bytes >= ch.vram_overhead_bytes) ? (ch.bytes - ch.vram_overhead_bytes) : ch.bytes;
        est_kld    += ch.kld;
        if (ch.is_bucket_split && !it.tensor_indices.empty()) {
            const int64_t E = tensors[it.tensor_indices[0]].ne[2];
            static const std::vector<double> empty_scores;
            auto sit = opts.moe_layer_expert_scores.find(ch.bucket_layer_idx);
            const std::vector<double> & sc = (sit != opts.moe_layer_expert_scores.end()) ? sit->second : empty_scores;
            AmpMoeBucketPlan bp;
            std::string berr;
            AmpMoeSplitOrder split_order; split_order.allow_positional = opts.allow_positional_split;
            if (!amp_plan_moe_2bucket_split(ch.bucket_layer_idx, E, sc, ch.bucket_hot_frac,
                                            ch.bucket_t_hot, ch.bucket_t_cold, bp, &berr, &split_order)) {
                res.error_msg = "auto 2-bucket plan failed on layer " + std::to_string(ch.bucket_layer_idx) + ": " + berr;
                return res;
            }
            for (size_t k = 0; k < it.tensor_indices.size(); ++k) {
                const auto & ti = tensors[it.tensor_indices[k]];
                const ggml_type th = ch.types[k];
                const ggml_type tc = (k < ch.bucket_types_cold.size()) ? ch.bucket_types_cold[k] : ch.bucket_t_cold;
                bp.per_tensor_types[ti.name] = { th, tc };
                res.target_types[ti.name] = th;
                res.format_counts[ggml_type_name(th)] += 1u;
                res.format_counts[ggml_type_name(tc)] += 1u;
            }
            res.auto_bucket_plans[ch.bucket_layer_idx] = std::move(bp);
        } else {
            for (size_t k = 0; k < it.tensor_indices.size(); ++k) {
                const auto & ti = tensors[it.tensor_indices[k]];
                const ggml_type dt = ch.types[k];
                res.target_types[ti.name] = dt;
                res.format_counts[ggml_type_name(dt)] += 1u;
            }
        }
    }

    res.ok                = true;
    res.fixed_bytes       = fixed_bytes;
    res.alloc_bytes       = alloc_used;
    res.total_bytes       = fixed_bytes + alloc_used;
    res.budget_bytes      = total_budget;
    res.alloc_param_count = alloc_param_count;
    res.explicit_budget   = explicit_byte_budget;
    res.effective_bpw     = (alloc_param_count > 0.0) ? (8.0 * (double) alloc_used / alloc_param_count) : 0.0;
    res.est_total_kld     = est_kld;
    return res;
}

bool amp_plan_moe_2bucket_split(
        int32_t                     layer_idx,
        int64_t                     n_expert,
        const std::vector<double> & expert_scores,
        double                      hot_frac,
        ggml_type                   t_hot,
        ggml_type                   t_cold,
        AmpMoeBucketPlan          & out_plan,
        std::string               * err_out,
        const AmpMoeSplitOrder    * order) {
    auto fail = [&](const std::string & msg) {
        if (err_out) *err_out = msg;
        return false;
    };
    if (n_expert < 2 || n_expert > 32767) {
        return fail("n_expert must be in [2, 32767] for 2-bucket u16 split");
    }
    int64_t n_hot = 0;
    std::vector<uint8_t> is_hot((size_t) n_expert, 0u);
    std::string source;
    if (order && order->pick) {
        // explicit pick: unique in-range ids; the pick fixes the bucket sizes
        std::vector<uint8_t> in_pick((size_t) n_expert, 0u);
        for (int64_t e : *order->pick) {
            if (e < 0 || e >= n_expert) return fail("--moe-pick lists expert " + std::to_string(e) + " but the layer has " + std::to_string(n_expert) + " experts");
            if (in_pick[(size_t) e]) return fail("--moe-pick lists expert " + std::to_string(e) + " twice");
            in_pick[(size_t) e] = 1u;
        }
        for (int64_t e = 0; e < n_expert; ++e) is_hot[(size_t) e] = order->pick_is_hot ? in_pick[(size_t) e] : (uint8_t) (in_pick[(size_t) e] ? 0u : 1u);
        for (int64_t e = 0; e < n_expert; ++e) n_hot += is_hot[(size_t) e];
        if (n_hot < 1 || n_hot > n_expert - 1) return fail("--moe-pick leaves an empty hot or cold bucket");
        source = "pick file";
    } else {
        if (!std::isfinite(hot_frac) || hot_frac <= 0.0 || hot_frac >= 1.0) {
            return fail("hot_frac must be strictly inside (0, 1)");
        }
        n_hot = (int64_t) std::llround(hot_frac * (double) n_expert);
        n_hot = std::max<int64_t>(1, std::min<int64_t>(n_expert - 1, n_hot));
        // usable scores: one per expert, all finite, and not all equal (an all-equal vector ranks nothing)
        bool usable = (int64_t) expert_scores.size() == n_expert;
        if (usable) {
            double mn = expert_scores[0], mx = expert_scores[0];
            for (double x : expert_scores) {
                if (!std::isfinite(x)) { usable = false; break; }
                mn = std::min(mn, x); mx = std::max(mx, x);
            }
            if (usable && !(mx > mn)) usable = false;
        }
        if (!usable && !(order && order->allow_positional)) {
            return fail("layer " + std::to_string(layer_idx) + ": no usable per-expert scores (" + std::to_string(expert_scores.size()) + " given for " + std::to_string(n_expert) +
                        " experts, or flat/non-finite): the hot/cold split would follow expert-ID order. Provide per-expert routing counts in the calibration, an explicit --moe-pick file, or pass --allow-positional-split");
        }
        std::vector<int64_t> order_ids((size_t) n_expert);
        for (int64_t e = 0; e < n_expert; ++e) order_ids[(size_t) e] = e;
        if (usable) {
            std::stable_sort(order_ids.begin(), order_ids.end(), [&](int64_t a, int64_t b) {
                const double sa = expert_scores[(size_t) a], sb = expert_scores[(size_t) b];
                if (sa != sb) return sa > sb;
                return a < b;
            });
            source = "routed-count scores";
        } else {
            source = "POSITIONAL (expert-ID order, --allow-positional-split)";
        }
        for (int64_t i = 0; i < n_hot; ++i) is_hot[(size_t) order_ids[(size_t) i]] = 1u;
    }
    const int64_t n_cold = n_expert - n_hot;


    out_plan = {};
    out_plan.layer_idx = layer_idx;
    out_plan.n_expert  = n_expert;
    out_plan.n_hot     = n_hot;
    out_plan.n_cold    = n_cold;
    out_plan.t_hot     = t_hot;
    out_plan.t_cold    = t_cold;
    out_plan.order_source = source;
    out_plan.perm.resize((size_t) n_expert, 0u);

    uint16_t hot_slot  = 0;
    uint16_t cold_slot = 0;
    for (int64_t e = 0; e < n_expert; ++e) {
        if (is_hot[(size_t) e]) {
            out_plan.perm[(size_t) e] = hot_slot++;
        } else {
            out_plan.perm[(size_t) e] = (uint16_t) (0x8000u | (cold_slot++ & 0x7FFFu));
        }
    }
    if ((int64_t) hot_slot != n_hot || (int64_t) cold_slot != n_cold) {
        return fail("internal error: bucket slot count mismatch");
    }
    return true;
}

bool amp_bucket_split_tensor_names(
        const std::string & orig_name,
        std::string       & hot_name,
        std::string       & cold_name,
        std::string       & perm_name) {
    const std::string suf = "_exps.weight";
    const size_t pos = orig_name.rfind(suf);
    if (pos == std::string::npos || pos + suf.size() != orig_name.size()) {
        return false;
    }
    const std::string prefix = orig_name.substr(0, pos);
    hot_name  = prefix + "_exps_hot.weight";
    cold_name = prefix + "_exps_cold.weight";

    const size_t blk_dot = orig_name.find(".ffn_");
    if (blk_dot == std::string::npos) {
        return false;
    }
    perm_name = orig_name.substr(0, blk_dot) + ".ffn_exps_perm.weight";
    return true;
}

} // namespace amp


namespace amp {
// ---- --moe-pick parser ---------------------------------------------------------------------------------------------
bool amp_parse_moe_pick(const std::string & text, AmpMoePick & out, std::string * err_out) {
    out = AmpMoePick{};
    auto fail = [&](const std::string & m) { if (err_out) *err_out = "--moe-pick: " + m; return false; };
    size_t i = 0;
    auto ws = [&]() { while (i < text.size() && (text[i] == ' ' || text[i] == '\n' || text[i] == '\t' || text[i] == '\r')) ++i; };
    auto expect = [&](char c) { ws(); if (i < text.size() && text[i] == c) { ++i; return true; } return false; };
    auto str = [&](std::string & s) {
        ws(); if (i >= text.size() || text[i] != '"') return false;
        ++i; s.clear();
        while (i < text.size() && text[i] != '"') s += text[i++];
        if (i >= text.size()) return false;
        ++i; return true;
    };
    auto num = [&](int64_t & v) {
        ws(); size_t b = i; if (i < text.size() && text[i] == '-') ++i;
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') ++i;
        if (i == b || (i == b + 1 && text[b] == '-')) return false;
        v = std::strtoll(text.substr(b, i - b).c_str(), nullptr, 10); return true;
    };
    if (!expect('{')) return fail("expected '{' at the top level");
    std::string top;
    if (!str(top) || (top != "hot" && top != "cold")) return fail("the top-level key must be \"hot\" or \"cold\" (the listed experts are that bucket)");
    out.is_hot = (top == "hot");
    if (!expect(':') || !expect('{')) return fail("expected {\"<layer>\": [ids], ...} after \"" + top + "\"");
    ws();
    if (i < text.size() && text[i] == '}') { ++i; }
    else {
        for (;;) {
            std::string lk;
            if (!str(lk)) return fail("expected a layer number string");
            char * endp = nullptr; const long lv = std::strtol(lk.c_str(), &endp, 10);
            if (lk.empty() || (endp && *endp) || lv < 0) return fail("bad layer key '" + lk + "'");
            if (out.layers.count((int32_t) lv)) return fail("layer " + lk + " listed twice");
            if (!expect(':') || !expect('[')) return fail("expected [ids] for layer " + lk);
            std::vector<int64_t> ids;
            ws();
            if (i < text.size() && text[i] == ']') { ++i; }
            else {
                for (;;) {
                    int64_t v;
                    if (!num(v)) return fail("expected an expert id in layer " + lk);
                    ids.push_back(v);
                    if (expect(',')) continue;
                    if (expect(']')) break;
                    return fail("expected ',' or ']' in layer " + lk);
                }
            }
            out.layers[(int32_t) lv] = std::move(ids);
            if (expect(',')) continue;
            if (expect('}')) break;
            return fail("expected ',' or '}' after layer " + lk);
        }
    }
    if (!expect('}')) return fail("expected the closing '}'");
    ws();
    if (i != text.size()) return fail("trailing text after the object");
    if (out.layers.empty()) return fail("no layers listed");
    return true;
}

} // namespace amp
