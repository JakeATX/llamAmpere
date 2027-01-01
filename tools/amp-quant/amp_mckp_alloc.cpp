#include "amp_mckp_alloc.h"
#include "amp_floor_meter.h"
#include "amp_yaqa.h"
#include "ai4_v3_encode.h"
#include "ggml-ai4-decode.h"
#include "ggml-aitvl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <map>
#include <set>
#include <unordered_set>

namespace amp {

namespace {

static bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > UINT64_MAX - b) return false;
    out = a + b;
    return true;
}

static bool checked_mul_size(size_t a, size_t b, size_t & out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    out = a * b;
    return true;
}

static bool checked_align32_u64(uint64_t n, uint64_t & out) {
    if (n > UINT64_MAX - 31ULL) return false;
    out = (n + 31ULL) & ~31ULL;
    return true;
}

static uint64_t align32(uint64_t n) {
    uint64_t out = 0;
    return checked_align32_u64(n, out) ? out : UINT64_MAX;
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

static bool is_hyper_connection_name(const std::string & name) {
    return name.rfind("hc_", 0) == 0 ||
           name.find(".hc_") != std::string::npos ||
           name.find("_hc_") != std::string::npos;
}

static bool is_non_weight_shape_tensor(const AmpAllocTensorInfo & ti) {
    const bool is_1d = (ti.ne[1] <= 1 && ti.ne[2] <= 1 && ti.ne[3] <= 1);
    const int64_t D3 = std::max<int64_t>(1, ti.ne[3]);
    return is_1d || D3 > 1 || has_suffix(ti.name, ".bias") || has_suffix(ti.name, ".scale") ||
           ti.name.find("conv1d") != std::string::npos || ti.name.find("_norm") != std::string::npos ||
           ti.name.find(".norm") != std::string::npos || ti.name.find("hnorm") != std::string::npos ||
           ti.name.find("enorm") != std::string::npos || ti.name.find("_res_query") != std::string::npos;
}

struct AutoPinStepState {
    bool      initialized = false;
    bool      shexp_bf16  = false;
    bool      hc_bf16     = false;
    bool      head_ai8h   = false;
    ggml_type attn_req    = GGML_TYPE_COUNT;
    bool      dense_kv_only = false;
    // Which pins came from AUTO policy (eligible for graceful backoff) vs explicit AMP_PIN_ON (never demoted).
    bool      shexp_auto  = false;
    bool      hc_auto     = false;
    bool      head_auto   = false;
    bool      attn_auto   = false;
    // Classes that actually pinned at least one tensor in the most recent pass (P2-d: skip empty demotions).
    bool      had_shexp   = false;
    bool      had_hc      = false;
    bool      had_head    = false;
    bool      had_attn    = false;
    AmpBottleneckTier tier = AMP_BOTTLENECK_TIER_NONE;

    bool has_auto_demotable(bool always_on_ai8h) const {
        return (attn_auto && had_attn && attn_req == GGML_TYPE_BF16) ||
               (attn_auto && had_attn && attn_req == GGML_TYPE_AI8H && !always_on_ai8h) ||
               (hc_auto && had_hc && hc_bf16) ||
               (head_auto && had_head && head_ai8h) ||
               (shexp_auto && had_shexp && shexp_bf16) ||
               (attn_auto && had_attn && attn_req != GGML_TYPE_COUNT);
    }
};

static bool is_hc_or_shexp_tensor(const AmpAllocTensorInfo & ti) {
    return (ti.role_flags & AMP_ROLE_SHARED_EXP) != 0u ||
           is_hyper_connection_name(ti.name);
}

static bool is_u2_640_type(ggml_type t) {
    return t == GGML_TYPE_AIT2_U2 || t == GGML_TYPE_AIT3_U2 || t == GGML_TYPE_AIT4_U2;
}

static bool is_u2_512_type(ggml_type t) {
    return t == GGML_TYPE_AIT2_U2_512 || t == GGML_TYPE_AIT3_U2_512 ||
           t == GGML_TYPE_AIT4_U2_512 || t == GGML_TYPE_AIT5V_U2_512 ||
           t == GGML_TYPE_AIT4V_U2_512;
}

// Role-based sensitivity prior used ONLY when direct probe measurements are absent (e.g. --no-probe).
static double fallback_role_sensitivity(const AmpAllocTensorInfo & ti, uint32_t n_layers, bool protect_early_moe) {
    double s = 1.0;
    if (ti.role_flags & AMP_ROLE_OUTPUT)     return 14.0;
    if (ti.role_flags & AMP_ROLE_MTP)        return 1.5;
    if (ti.role_flags & AMP_ROLE_MOE_BOTTLENECK) s *= 4.0;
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

bool amp_is_indexer_name(const std::string & name) { return is_indexer_name(name); }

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
    if (arch == "gemma2" || arch == "gpt-oss") {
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
    if ((type == GGML_TYPE_AI8H || type == GGML_TYPE_AIF175_U2) && (M % 16) != 0) return 0; // 16-row slabs
    if (ai4_v3_is_slab16_decode_type(type) || ggml_is_aitvl(type)) {
        if (M % 16 != 0) return 0;
        // Guard K before slab byte helpers to prevent any internal byte wrap.
        if (K > (int64_t) (std::numeric_limits<size_t>::max() / 256u)) return 0;
        const size_t sb = ggml_is_aitvl(type) ? ggml_aitvl_slab_nbytes(type, K) : ggml_ai4_slab_nbytes(type, K);
        if (sb == 0) return 0;
        size_t slabs = 0, total = 0;
        if (!checked_mul_size((size_t) E, (size_t) (M / 16), slabs) || !checked_mul_size(slabs, sb, total)) return 0;
        return total;
    }
    const int64_t blck = ggml_blck_size(type);
    const size_t  tsz  = ggml_type_size(type);
    if (blck <= 0 || tsz == 0 || (K % blck) != 0) return 0;
    // Checked row-size multiplication (K / blck) * tsz before computing total tensor size
    // (avoids unchecked size_t wrap inside ggml_row_size to a bogus nonzero byte count).
    const size_t n_blocks = (size_t) (K / blck);
    size_t rsz = 0, rows = 0, total = 0;
    if (!checked_mul_size(n_blocks, tsz, rsz) || rsz == 0) return 0;
    if (!checked_mul_size((size_t) E, (size_t) M, rows) || !checked_mul_size(rows, rsz, total)) return 0;
    return total;
}

double amp_format_eff_bpw(ggml_type type) {
    switch (type) {
        case GGML_TYPE_AIF175_U2:    return 1.78125;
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
        case GGML_TYPE_AIT5V_U2_512: return 5.03125;
        case GGML_TYPE_AIT4V_U2_512: return 4.03125;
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

AmpBottleneckTier amp_resolve_bottleneck_tier(uint64_t vram_target_mib, double est_bpw) {
    if (vram_target_mib > 0) {
        if (vram_target_mib >= 30000u) return AMP_BOTTLENECK_TIER_32G;
        if (vram_target_mib >= 16000u) return AMP_BOTTLENECK_TIER_16_24G;
        if (vram_target_mib >= 12000u) return AMP_BOTTLENECK_TIER_12G;
        if (vram_target_mib >= 10000u) return AMP_BOTTLENECK_TIER_10G;
        return AMP_BOTTLENECK_TIER_NONE;
    }
    if (!std::isfinite(est_bpw)) return AMP_BOTTLENECK_TIER_NONE;
    if (est_bpw >= 5.5 - 1e-9) return AMP_BOTTLENECK_TIER_32G;
    if (est_bpw >= 4.2 - 1e-9) return AMP_BOTTLENECK_TIER_16_24G;
    if (est_bpw >= 3.5 - 1e-9) return AMP_BOTTLENECK_TIER_12G;
    if (est_bpw >= 2.5 - 1e-9) return AMP_BOTTLENECK_TIER_10G;
    return AMP_BOTTLENECK_TIER_NONE;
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

AmpFmtPolicy amp_fmt_policy(ggml_type type, const std::string & arch, int64_t K) {
    const int tid = (int) type;
    const bool is_inkling = (arch == "inkling2" || arch == "inkling" || arch == "inkling2_loop");
    if (type == GGML_TYPE_AIT5_U) {
        return K > 0 && K % 128 != 0 ? AMP_FMT_DEAD : AMP_FMT_QUALIFIED;
    }
    if (type == GGML_TYPE_AIT4_U) {
        // Qualified for non-512-aligned K (K % 128 == 0 && K % 512 != 0), e.g. K=10496 or K=768,
        // so non-512 body matrices have a fast Ampere 4-bit trellis rung instead of cliff-dropping
        // from 5.125 bpw (AIT5_U) to 3.5625 bpw (AIF35_V3). When K % 512 == 0, AIT4V_U2_512 / AIT4_U2_512
        // is strictly preferred and AIT4_U stays retired on non-Inkling arches.
        if (K > 0 && (K % 128) == 0 && (K % 512) != 0) {
            return AMP_FMT_QUALIFIED;
        }
        return is_inkling ? AMP_FMT_EXPERIMENTAL : AMP_FMT_DEAD;
    }
    // The other legacy unit formats remain restricted.
    if (tid >= 113 && tid <= 121) {
        return is_inkling ? AMP_FMT_EXPERIMENTAL : AMP_FMT_DEAD;
    }
    // 512-K shared-header formats (128=AIT2_U2_512, 129=AIT3_U2_512, 130=AIT4_U2_512):
    // qualified whenever K % 512 == 0 (or K <= 0 shape-agnostic); dead/incompatible otherwise (never degrade to 115/116/117).
    if (type == GGML_TYPE_AIT2_U2_512 || type == GGML_TYPE_AIT3_U2_512 ||
        type == GGML_TYPE_AIT4_U2_512 || type == GGML_TYPE_AIT5V_U2_512 ||
        type == GGML_TYPE_AIT4V_U2_512) {
        if (K > 0 && (K % 512) != 0) {
            return AMP_FMT_DEAD;
        }
        return AMP_FMT_QUALIFIED;
    }
    return AMP_FMT_QUALIFIED;
}

bool amp_fmt_is_allowed(ggml_type type, const std::string & arch, int64_t K, bool allow_exp_formats,
                        std::string * reason_out) {
    const AmpFmtPolicy pol = amp_fmt_policy(type, arch, K);
    if (pol == AMP_FMT_QUALIFIED) return true;
    if (pol == AMP_FMT_EXPERIMENTAL) {
        if (allow_exp_formats) return true;
        if (reason_out) {
            *reason_out = std::string("format '") + ggml_type_name(type) + "' (type id " + std::to_string((int) type) +
                          ") is experimental/restricted; pass --allow-exp-formats to override";
        }
        return false;
    }
    if (reason_out) {
        const int tid = (int) type;
        if (type == GGML_TYPE_AIT5_U) {
            *reason_out = "ait5_u requires K % 128 == 0";
        } else if (tid >= 113 && tid <= 121) {
            *reason_out = std::string("format '") + ggml_type_name(type) + "' (type id " + std::to_string(tid) +
                          ") is retired/blocked (dead format set 113-121 except 114 and non-512 117; Inkling-only override requires arch='inkling'/'inkling2'/'inkling2_loop' and --allow-exp-formats)";
        } else {
            *reason_out = std::string("format '") + ggml_type_name(type) + "' (type id " + std::to_string(tid) +
                          ") requires K % 512 == 0 (got K=" + std::to_string((long long) K) + ") and will not degrade to retired _U formats 115-117";
        }
    }
    return false;
}

bool amp_is_experimental_format(ggml_type type) {
    return amp_fmt_policy(type, "", 0) != AMP_FMT_QUALIFIED;
}

ggml_type amp_resolve_compatible_type(ggml_type req, int64_t K, int64_t M, int64_t E, ggml_type src_type,
                                      bool allow_exp_formats, const std::string & arch) {
    if (req == GGML_TYPE_COUNT || req == src_type) return src_type;

    // 3D MoE experts: AIT{2,3,4}_U2_512 is supported natively whenever K % 512 == 0;
    // 640-K U2 formats may downgrade to _U ONLY when _U is allowed by policy (Inkling override).
    if (E > 1 && is_u2_640_type(req)) {
        ggml_type target_u = GGML_TYPE_COUNT;
        if      (req == GGML_TYPE_AIT2_U2) target_u = GGML_TYPE_AIT2_U;
        else if (req == GGML_TYPE_AIT3_U2) target_u = GGML_TYPE_AIT3_U;
        else if (req == GGML_TYPE_AIT4_U2) target_u = GGML_TYPE_AIT4_U;
        if (target_u == GGML_TYPE_COUNT || !amp_fmt_is_allowed(target_u, arch, K, allow_exp_formats)) {
            return GGML_TYPE_COUNT;
        }
        req = target_u;
    }

    // U2_512 (128/129/130/133) when K % 512 != 0: AIT4_U2_512 / AIT4V_U2_512 resolve to qualified
    // AIT4_U (4.125 bpw, K % 128 == 0); AIT2/AIT3 never degrade to dead 115/116 unless Inkling override permits it.
    if (is_u2_512_type(req) && (K % 512) != 0) {
        if ((K % 128) == 0) {
            ggml_type target_u = GGML_TYPE_COUNT;
            if      (req == GGML_TYPE_AIT2_U2_512) target_u = GGML_TYPE_AIT2_U;
            else if (req == GGML_TYPE_AIT3_U2_512) target_u = GGML_TYPE_AIT3_U;
            else if (req == GGML_TYPE_AIT4_U2_512 || req == GGML_TYPE_AIT4V_U2_512) target_u = GGML_TYPE_AIT4_U;
            if (target_u != GGML_TYPE_COUNT && amp_fmt_is_allowed(target_u, arch, K, allow_exp_formats)) {
                req = target_u;
            } else {
                return GGML_TYPE_COUNT;
            }
        } else {
            return GGML_TYPE_COUNT;
        }
    }

    // Resolve AIF25_V3 -> AIF25_V3_128 if K % 256 != 0 and K % 128 == 0
    if (req == GGML_TYPE_AIF25_V3 && (K % 256) != 0 && (K % 128) == 0) {
        req = GGML_TYPE_AIF25_V3_128;
    }

    // Resolve AIF35_V3 -> AIF35_V3_128 if K % 256 != 0 and K % 128 == 0
    if (req == GGML_TYPE_AIF35_V3 && (K % 256) != 0 && (K % 128) == 0) {
        req = GGML_TYPE_AIF35_V3_128;
    }

    // Post-redirect policy check: reject any dead/disallowed format instead of silently upsizing.
    if (!amp_fmt_is_allowed(req, arch, K, allow_exp_formats)) {
        return GGML_TYPE_COUNT;
    }

    if (amp_is_type_compatible_for_shape(req, K, M, E)) {
        return req;
    }

    // Never silently upsize a <=4.5 bpw request to Q6_K/Q8_0/AI65NL when shape-incompatible.
    if (req == GGML_TYPE_AIT5_U || amp_format_eff_bpw(req) <= 4.5) {
        return GGML_TYPE_COUNT;
    }

    // Clean fallbacks for high-precision formats when M % 16 != 0 or K % 128 != 0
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
    // 24 GB card: 23,552 MiB
    // Small cards (<= 16 GB): headed = total - 1,024 MiB; headless = total - 500 MiB.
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

    // Never silently substitute usable/2 when infeasible — return 0 so caller aborts loudly!
    if (usable_bytes <= kv_bytes + compute_margin) {
        return 0;
    }
    return usable_bytes - kv_bytes - compute_margin;
}

static AmpAllocResult amp_allocate_mixed_precision_once(
        const std::vector<AmpAllocTensorInfo> & tensors_in,
        const AmpTopology * topology_opt,
        const std::vector<AmpProbeRecord> * probes_opt,
        const AmpAllocOptions & opts,
        const AmpYaqaReader * yaqa_opt,
        AutoPinStepState * pin_state_io,
        bool * budget_infeasible_out) {
    if (budget_infeasible_out) *budget_infeasible_out = false;
    AmpAllocResult res;
    if (tensors_in.empty()) {
        res.error_msg = "empty tensor list";
        return res;
    }

    // Only old topologies that explicitly marked a small projection structural can lack its probe.
    std::unordered_set<std::string> legacy_projections;
    std::unordered_map<std::string, const AmpTensorRecord *> legacy_flags;
    if (topology_opt) {
        for (const auto & tr : topology_opt->tensors) {
            if (tr.role_flags & AMP_ROLE_STRUCTURAL) legacy_flags.emplace(tr.name, &tr);
        }
    }
    std::vector<AmpAllocTensorInfo> tensors = tensors_in;
    for (auto & t : tensors) {
        const bool small_elems = amp_is_small_tensor(t.ne[0], t.ne[1], t.ne[2]);
        const bool routed_3d = t.is_moe_3d || (t.ne[2] > 1 && t.name.find("_exps") != std::string::npos);
        const bool projection = t.ne[0] > 1 && t.ne[1] > 1 && amp_is_attention_projection(t.name);
        if (projection && small_elems) {
            const auto it = legacy_flags.find(t.name);
            if ((t.role_flags & AMP_ROLE_STRUCTURAL) || (it != legacy_flags.end() &&
                it->second->layer_idx == t.layer_idx && std::equal(t.ne, t.ne + 4, it->second->ne))) {
                legacy_projections.insert(t.name);
                t.role_flags &= ~AMP_ROLE_STRUCTURAL;
            }
        }
        if (opts.latent_fmt == AMP_LATENT_FMT_OFF) {
            t.role_flags &= ~AMP_ROLE_MOE_BOTTLENECK;
            if (small_elems && !projection && !routed_3d && !(t.role_flags & (AMP_ROLE_OUTPUT | AMP_ROLE_EMBED))) {
                t.role_flags |= AMP_ROLE_STRUCTURAL;
            }
        } else if ((t.role_flags & AMP_ROLE_MOE_BOTTLENECK) != 0u && !amp_is_named_structural_tensor(t.name)) {
            t.role_flags &= ~AMP_ROLE_STRUCTURAL;
        }
    }

    // Map probe records by (tensor_name, layer_idx):
    // - probe_map: measured numeric sensitivity (AMP_PROBE_MEASURED or AMP_PROBE_BELOW_FLOOR), rejecting conflicting duplicates.
    // - probe_status_map: ALL reason-coded records (1..5), so the strict probe-evidence guard fails only on tensors with NO record.
    std::map<std::pair<std::string, int32_t>, AmpProbeRecord> probe_map;
    std::map<std::pair<std::string, int32_t>, uint8_t> probe_status_map;
    std::unordered_map<std::string, AmpProbeRecord> probe_by_name;
    if (probes_opt) {
        for (const auto & pr : *probes_opt) {
            legacy_projections.erase(pr.tensor_name);
            if (!pr.has_status_record()) continue;
            const auto key = std::make_pair(pr.tensor_name, pr.layer_idx);
            if (pr.is_measured_ok()) {
                if (!std::isfinite(pr.delta_kld) || pr.delta_kld < 0.0 || !std::isfinite(pr.probe_rel_mse) || pr.probe_rel_mse < 0.0) continue;
                auto nit = probe_by_name.find(pr.tensor_name);
                if (nit != probe_by_name.end()) {
                    const bool diff_val = std::fabs(nit->second.delta_kld - pr.delta_kld) > 1e-12 * std::max(1.0, std::fabs(nit->second.delta_kld));
                    if (diff_val || nit->second.layer_idx != pr.layer_idx || nit->second.probe_rel_mse != pr.probe_rel_mse || nit->second.is_measured != pr.is_measured) {
                        res.error_msg = "conflicting duplicate measured probe records for tensor '" + pr.tensor_name + "'";
                        return res;
                    }
                    continue;
                }
                probe_by_name.emplace(pr.tensor_name, pr);
                probe_map.emplace(key, pr);
            }
            if (!probe_status_map.count(key) || pr.is_measured_ok()) {
                probe_status_map[key] = pr.is_measured;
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
    // Protect full blk.0 .. min(7, n_layers_trunk - 1) (not n_layers/8).
    const int32_t early_layer_cap = (n_layers_trunk > 0) ? (int32_t) std::min<uint32_t>(8u, n_layers_trunk) : 0;

    // Validate explicit per-tensor overrides (--tensor-type <name>=<type>) upfront so unknown names fail closed.
    for (const auto & ov : opts.tensor_type_overrides) {
        if (!name_to_idx.count(ov.first)) {
            res.error_msg = "--tensor-type specifies unknown tensor '" + ov.first + "'";
            return res;
        }
    }
    // Reject contradictory explicit flag combinations (P2-11).
    if (opts.keep_hc_shexp_q8 &&
        (opts.pin_shexp_bf16 == AMP_PIN_ON || opts.pin_hc_bf16 == AMP_PIN_ON)) {
        res.error_msg = "contradictory flags: --keep-hc-shexp-q8 cannot be combined with explicit --pin-shexp-bf16 or --pin-hc-bf16";
        return res;
    }

    // Pre-scan full-model architecture traits (INCLUDING externally planned experts & overridden trunk tensors!)
    // so tier inference, head_share, and attn_share always use the true full-trunk denominator (P1-1)
    // and account for unobserved MTP bytes (P2-6).
    bool pre_has_moe_trunk = false;
    double pre_total_trunk_params = 0.0;
    double pre_attn_params = 0.0;
    double pre_head_params = 0.0;
    uint64_t pre_non_trunk_fixed_bytes = 0;
    const bool pre_keep_indexers = opts.keep_indexers_bf16 || opts.protect_agentic;
    const bool pre_keep_hc_q8    = opts.keep_hc_shexp_q8   || opts.protect_agentic;
    for (const auto & ti : tensors) {
        const int64_t K  = ti.ne[0];
        const int64_t M  = std::max<int64_t>(1, ti.ne[1]);
        const int64_t E  = std::max<int64_t>(1, ti.ne[2]);
        const int64_t D3 = std::max<int64_t>(1, ti.ne[3]);
        if (K <= 0 || M <= 0 || E <= 0 || D3 <= 0 || E > INT64_MAX / D3) continue;
        const bool is_routed = ti.is_moe_3d || ((ti.role_flags & AMP_ROLE_MOE_EXPERT) != 0u && E > 1);
        if (is_routed) pre_has_moe_trunk = true;

        const bool is_non_w = is_non_weight_shape_tensor(ti);
        const bool is_embed = ((ti.role_flags & AMP_ROLE_EMBED) != 0u) || amp_is_host_table(ti.name, true);
        if (is_non_w || is_embed || !ti.is_linear) {
            ggml_type pt = ti.src_type;
            auto pre_ov = opts.tensor_type_overrides.find(ti.name);
            if (pre_ov != opts.tensor_type_overrides.end()) {
                pt = pre_ov->second;
            } else if (is_embed && !(opts.embd_bf16 && ti.name == "token_embd.weight")) {
                if (opts.embd_q6k && (K % 256) == 0 && amp_format_eff_bpw(ti.src_type) > 6.5625) pt = GGML_TYPE_Q6_K;
                else if (opts.embd_q8 && (K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5) pt = GGML_TYPE_Q8_0;
            }
            const bool host = amp_is_host_table(ti.name, opts.host_embd);
            if (!host || opts.target_total_bytes > 0u) {
                const uint64_t nb = (D3 > 1 && pt == ti.src_type && ti.src_nbytes > 0u)
                    ? ti.src_nbytes : (uint64_t) amp_exact_tensor_nbytes(pt, K, M, E * D3);
                uint64_t al = 0, next = 0;
                if (nb > 0u && checked_align32_u64(nb, al) && checked_add_u64(pre_non_trunk_fixed_bytes, al, next)) {
                    pre_non_trunk_fixed_bytes = next;
                }
            }
            continue;
        }
        // Unobserved / MTP tensors: count planned bytes in pre_non_trunk_fixed_bytes, not trunk params (P2-6).
        if (!ti.observed || (ti.role_flags & AMP_ROLE_MTP) != 0u) {
            ggml_type ut = ti.src_type;
            if ((opts.always_on_ai8h || opts.quant_unobserved) && !ti.observed && !(ti.role_flags & AMP_ROLE_MOE_ROUTER)) {
                const bool is_unobs_ffn = (E > 1 && ti.name.find("_exps") != std::string::npos) || is_bulk_dense_ffn_name(ti.name);
                if (pre_keep_indexers && is_indexer_name(ti.name)) {
                    ut = ti.src_type;
                } else if (is_unobs_ffn && amp_format_eff_bpw(ti.src_type) > 6.625 && (K % 128) == 0 && (M % 16) == 0) {
                    ut = GGML_TYPE_AI65NL;
                } else if (pre_keep_hc_q8 && is_hc_or_shexp_tensor(ti) && (K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5) {
                    ut = GGML_TYPE_Q8_0;
                } else if (opts.always_on_ai8h && amp_format_eff_bpw(ti.src_type) > 8.25 && (K % 128) == 0 && (M % 16) == 0) {
                    ut = GGML_TYPE_AI8H;
                } else if ((K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5) {
                    ut = GGML_TYPE_Q8_0;
                }
            }
            const uint64_t unb = (uint64_t) amp_exact_tensor_nbytes(ut, K, M, E);
            uint64_t al = 0, next = 0;
            if (unb > 0u && checked_align32_u64(unb, al) && checked_add_u64(pre_non_trunk_fixed_bytes, al, next)) {
                pre_non_trunk_fixed_bytes = next;
            }
            continue;
        }
        // Observed non-MTP linear trunk weight (including externally planned experts & overridden trunk tensors).
        const double pcnt = (double) K * (double) M * (double) E;
        pre_total_trunk_params += pcnt;
        if ((ti.role_flags & AMP_ROLE_OUTPUT) != 0u) {
            pre_head_params += pcnt;
        } else if (!is_routed && !(ti.role_flags & AMP_ROLE_STRUCTURAL) &&
                   (ti.role_flags & (AMP_ROLE_ATTN | AMP_ROLE_SSM_GDN)) != 0u) {
            pre_attn_params += pcnt;
        }
    }

    const uint64_t hdr_pre = std::max<uint64_t>(16ULL * 1024ULL * 1024ULL, opts.header_reserve_bytes);
    double pre_est_bpw = opts.target_bpw;
    if (opts.vram_target_mib == 0u && opts.target_total_bytes > 0u && pre_total_trunk_params > 0.0) {
        uint64_t req_pre = 0;
        if (checked_add_u64(pre_non_trunk_fixed_bytes, hdr_pre, req_pre) && opts.target_total_bytes > req_pre) {
            pre_est_bpw = 8.0 * (double) (opts.target_total_bytes - req_pre) / pre_total_trunk_params;
        } else {
            pre_est_bpw = 0.0;
        }
    }

    const bool any_pin_active = opts.pin_bottlenecks ||
        opts.pin_shexp_bf16 == AMP_PIN_ON || opts.pin_hc_bf16 == AMP_PIN_ON ||
        opts.pin_head_ai8h == AMP_PIN_ON  || opts.pin_attn_tier == AMP_PIN_ON;

    AutoPinStepState local_pin;
    AutoPinStepState & pin = pin_state_io ? *pin_state_io : local_pin;
    if (!pin.initialized) {
        pin.tier = any_pin_active
            ? amp_resolve_bottleneck_tier(opts.vram_target_mib, pre_est_bpw)
            : AMP_BOTTLENECK_TIER_NONE;
        pin.shexp_auto = opts.pin_bottlenecks && opts.pin_shexp_bf16 == AMP_PIN_AUTO &&
                         pin.tier >= AMP_BOTTLENECK_TIER_10G && !opts.keep_hc_shexp_q8;
        pin.shexp_bf16 = (opts.pin_shexp_bf16 == AMP_PIN_ON) || pin.shexp_auto;

        pin.hc_auto    = opts.pin_bottlenecks && opts.pin_hc_bf16 == AMP_PIN_AUTO &&
                         pin.tier >= AMP_BOTTLENECK_TIER_12G && !opts.keep_hc_shexp_q8;
        pin.hc_bf16    = (opts.pin_hc_bf16 == AMP_PIN_ON) || pin.hc_auto;

        pin.head_auto  = opts.pin_bottlenecks && opts.pin_head_ai8h == AMP_PIN_AUTO &&
                         pin.tier >= AMP_BOTTLENECK_TIER_12G;
        pin.head_ai8h  = (opts.pin_head_ai8h == AMP_PIN_ON) || pin.head_auto;

        pin.attn_auto  = opts.pin_bottlenecks && opts.pin_attn_tier == AMP_PIN_AUTO &&
                         pin.tier >= AMP_BOTTLENECK_TIER_10G;
        const bool do_attn = (opts.pin_attn_tier == AMP_PIN_ON) || pin.attn_auto;
        if (do_attn) {
            if (pin.tier >= AMP_BOTTLENECK_TIER_32G)         pin.attn_req = GGML_TYPE_BF16;
            else if (pin.tier == AMP_BOTTLENECK_TIER_16_24G) pin.attn_req = GGML_TYPE_AI8H;
            else                                             pin.attn_req = GGML_TYPE_AI65NL;
            // P1-4: never downgrade attention below AI8H when --always-on-ai8h is also active.
            if (opts.always_on_ai8h && pin.attn_req == GGML_TYPE_AI65NL) {
                pin.attn_req = GGML_TYPE_AI8H;
            }
        }
        // P1-2 / P1-A: All-tier dense large-attention FFN-protection ladder (AUTO only).
        // Prevents attention pins from starving FFN on large-attention dense models across 10G, 12G, 16-24G, and 32G.
        if (do_attn && opts.pin_attn_tier != AMP_PIN_ON && !pre_has_moe_trunk &&
            pre_total_trunk_params > 0.0 && (pre_attn_params / pre_total_trunk_params) > 0.10) {
            const double ffn_params = std::max(0.0, pre_total_trunk_params - pre_attn_params - pre_head_params);
            double avail_trunk_b = 0.0;
            if (opts.vram_target_mib > 0u) {
                const uint64_t vb = amp_compute_vram_weight_budget(opts);
                uint64_t req_pre = 0;
                if (checked_add_u64(pre_non_trunk_fixed_bytes, hdr_pre, req_pre) && vb > req_pre) {
                    avail_trunk_b = (double) (vb - req_pre);
                }
            } else if (opts.target_total_bytes > 0u) {
                uint64_t req_pre = 0;
                if (checked_add_u64(pre_non_trunk_fixed_bytes, hdr_pre, req_pre) && opts.target_total_bytes > req_pre) {
                    avail_trunk_b = (double) (opts.target_total_bytes - req_pre);
                }
            } else {
                avail_trunk_b = pre_total_trunk_params * std::max(0.0, opts.target_bpw) / 8.0;
            }
            auto ffn_left = [&](ggml_type attn_t) -> double {
                if (ffn_params <= 0.0) return 0.0;
                const double attn_bpw = amp_format_eff_bpw(attn_t);
                const double head_bpw = pin.head_ai8h ? 8.25 : 6.625;
                const double pinned_b = pre_attn_params * (attn_bpw / 8.0) + pre_head_params * (head_bpw / 8.0);
                return 8.0 * (avail_trunk_b - pinned_b) / ffn_params;
            };
            if (pin.attn_req == GGML_TYPE_BF16 && ffn_left(GGML_TYPE_BF16) < 5.5) {
                pin.attn_req = GGML_TYPE_AI8H;
            }
            // Note: --always-on-ai8h places observed attention on {AI65NL, AI8H}, so stepping AI8H -> AI65NL
            // preserves the --always-on-ai8h contract while preventing dense FFN starvation at ~4.2 bpw.
            if (pin.attn_req == GGML_TYPE_AI8H && ffn_left(GGML_TYPE_AI8H) < 3.4) {
                pin.attn_req = GGML_TYPE_AI65NL;
            }
            if (ffn_left(pin.attn_req) < 3.0) {
                pin.dense_kv_only = true;
            }
        }
        pin.initialized = true;
    }
    pin.had_shexp = pin.had_hc = pin.had_head = pin.had_attn = false;
    res.bottleneck_tier = pin.tier;

    auto resolve_pin_high_prec = [&](ggml_type target_req, int64_t K, int64_t M, int64_t E, ggml_type src_type) -> ggml_type {
        if (target_req == GGML_TYPE_BF16) {
            return src_type; // Keep lossless source precision (BF16/F16/F32); never upsample narrower sources.
        }
        const double src_bpw = amp_format_eff_bpw(src_type);
        if (target_req == GGML_TYPE_AI8H) {
            if (src_type == GGML_TYPE_AI8H) return GGML_TYPE_AI8H;
            // P2-3: never double-quantize an already-Q8_0 source to AI8H for a ~3% byte delta.
            if (src_type == GGML_TYPE_Q8_0) return GGML_TYPE_Q8_0;
            if (src_bpw > 8.25 + 1e-6 &&
                amp_fmt_is_allowed(GGML_TYPE_AI8H, opts.arch, K, opts.allow_exp_formats) &&
                amp_is_type_compatible_for_shape(GGML_TYPE_AI8H, K, M, E)) {
                return GGML_TYPE_AI8H;
            }
            if (src_bpw > 8.5 + 1e-6 && (K % 32) == 0 && amp_exact_tensor_nbytes(GGML_TYPE_Q8_0, K, M, E) > 0) {
                return GGML_TYPE_Q8_0;
            }
            return src_type;
        }
        if (target_req == GGML_TYPE_AI65NL) {
            if (src_type == GGML_TYPE_AI65NL) return GGML_TYPE_AI65NL;
            if (src_bpw <= 6.625 + 1e-6) return src_type; // Never upsample narrower sources.
            ggml_type rt = amp_resolve_compatible_type(GGML_TYPE_AI65NL, K, M, E, src_type, opts.allow_exp_formats, opts.arch);
            if (rt == GGML_TYPE_COUNT || amp_format_eff_bpw(rt) > src_bpw + 1e-6) return src_type;
            return rt;
        }
        return src_type;
    };

    // Partition tensors into FIXED (guardrail-locked) vs ALLOCATABLE (MCKP items).
    std::vector<bool> is_fixed(tensors.size(), false);
    uint64_t fixed_bytes = 0;
    uint64_t ext_fixed_bytes = 0; // [M5] part of fixed_bytes owned by the caller's expert plan
    uint64_t pin_fixed_bytes_total = 0;
    uint64_t pin_unpinned_fixed_bytes_total = 0;
    double   pin_absorbed_alloc_params = 0.0;
    double   alloc_param_count = 0.0;

    auto add_fixed_aligned = [&](uint64_t raw_nb, const std::string & nm) -> bool {
        uint64_t al = 0, next = 0;
        const bool host = amp_is_host_table(nm, opts.host_embd);
        if (!checked_align32_u64(raw_nb, al) ||
            (host && !checked_add_u64(res.host_bytes, al, res.host_bytes)) ||
            !checked_add_u64(fixed_bytes, host && !opts.target_total_bytes ? 0 : al, next)) {
            res.error_msg = "byte budget overflow accumulating fixed tensor '" + nm + "'";
            return false;
        }
        fixed_bytes = next;
        return true;
    };

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto & ti = tensors[i];
        const int64_t K  = ti.ne[0];
        const int64_t M  = std::max<int64_t>(1, ti.ne[1]);
        const int64_t E  = std::max<int64_t>(1, ti.ne[2]);
        const int64_t D3 = std::max<int64_t>(1, ti.ne[3]);
        if (K <= 0 || M <= 0 || E <= 0 || D3 <= 0 || E > INT64_MAX / D3) {
            res.error_msg = "tensor dimension overflow on '" + ti.name + "'";
            return res;
        }
        const int64_t e_d3 = E * D3;
        const uint64_t src_exact_nb = (D3 > 1 && ti.src_nbytes > 0u)
            ? ti.src_nbytes
            : (uint64_t) amp_exact_tensor_nbytes(ti.src_type, K, M, e_d3);
        if (src_exact_nb == 0u) {
            res.error_msg = "tensor byte size overflow or unsupported source type on '" + ti.name + "'";
            return res;
        }

        // [M5] Caller-owned layout (per-expert hot/cold plan): fixed at the caller's exact byte count, never on the ladder.
        if (ti.external_fixed_bytes > 0u) {
            if (opts.tensor_type_overrides.count(ti.name) != 0u) {
                res.error_msg = "--tensor-type cannot override externally planned tensor '" + ti.name + "'";
                return res;
            }
            res.target_types[ti.name] = ti.src_type;
            is_fixed[i] = true;
            uint64_t nf = 0, ne_b = 0;
            if (!checked_add_u64(fixed_bytes, ti.external_fixed_bytes, nf) ||
                !checked_add_u64(ext_fixed_bytes, ti.external_fixed_bytes, ne_b)) {
                res.error_msg = "byte budget overflow accumulating external fixed tensor '" + ti.name + "'";
                return res;
            }
            fixed_bytes = nf;
            ext_fixed_bytes = ne_b;
            continue;
        }

        // Guardrail 1a: truly non-linear structural shapes (1D norms, 2D norms, residual queries, biases, scales, convs, 4D) -> ALWAYS KEEP
        const bool is_non_weight_shape = is_non_weight_shape_tensor(ti);

        // Explicit per-tensor override (--tensor-type <name>=<type>): highest precedence over all auto pins & floors.
        auto ov_it = opts.tensor_type_overrides.find(ti.name);
        if (ov_it != opts.tensor_type_overrides.end()) {
            const ggml_type req_dt = ov_it->second;
            if (is_non_weight_shape && req_dt != ti.src_type) {
                res.error_msg = "--tensor-type cannot requantize non-weight tensor '" + ti.name + "' from " +
                                ggml_type_name(ti.src_type) + " to " + ggml_type_name(req_dt);
                return res;
            }
            const bool is_embd_ov = ((ti.role_flags & AMP_ROLE_EMBED) != 0u) || amp_is_host_table(ti.name, true);
            if (is_embd_ov) {
                if (opts.embd_bf16 && ti.name == "token_embd.weight" && req_dt != GGML_TYPE_BF16) {
                    res.error_msg = "--tensor-type on token_embd.weight conflicts with --embd-fmt bf16";
                    return res;
                }
                if (req_dt != GGML_TYPE_Q8_0 && req_dt != GGML_TYPE_Q6_K && req_dt != ti.src_type) {
                    res.error_msg = "--tensor-type embedding '" + ti.name + "' only supports q8_0, q6_k, or source " +
                                    ggml_type_name(ti.src_type) + " (got " + ggml_type_name(req_dt) + ")";
                    return res;
                }
            } else if (req_dt != ti.src_type) {
                const bool supported_dt = ai4_v3_is_v3_type(req_dt) ||
                                          (req_dt == GGML_TYPE_Q8_0) ||
                                          (req_dt == GGML_TYPE_Q6_K) ||
                                          (req_dt == GGML_TYPE_AIF175_U2);
                if (!supported_dt) {
                    res.error_msg = "--tensor-type format '" + std::string(ggml_type_name(req_dt)) +
                                    "' is not supported by the encoder for '" + ti.name +
                                    "' (supported: v3 AI+, q8_0, q6_k, aif175_u2, or unchanged source " +
                                    ggml_type_name(ti.src_type) + ")";
                    return res;
                }
                std::string perr;
                if (!amp_fmt_is_allowed(req_dt, opts.arch, K, opts.allow_exp_formats, &perr)) {
                    res.error_msg = "--tensor-type '" + ti.name + "': " + perr;
                    return res;
                }
                std::string cerr;
                const int64_t eff_E = (ti.is_moe_3d && E < 2) ? 2 : E;
                if (!amp_is_type_compatible_for_shape(req_dt, K, M, eff_E, &cerr)) {
                    res.error_msg = "--tensor-type format '" + std::string(ggml_type_name(req_dt)) +
                                    "' incompatible with '" + ti.name + "': " + cerr;
                    return res;
                }
            }
            const uint64_t ov_nb = (D3 > 1 && req_dt == ti.src_type && ti.src_nbytes > 0u)
                ? ti.src_nbytes
                : (uint64_t) amp_exact_tensor_nbytes(req_dt, K, M, e_d3);
            if (ov_nb == 0u) {
                res.error_msg = "--tensor-type format '" + std::string(ggml_type_name(req_dt)) +
                                "' produced invalid byte size for '" + ti.name + "'";
                return res;
            }
            res.target_types[ti.name] = req_dt;
            is_fixed[i] = true;
            if (!add_fixed_aligned(ov_nb, ti.name)) return res;
            continue;
        }

        if (is_non_weight_shape) {
            res.target_types[ti.name] = ti.src_type;
            is_fixed[i] = true;
            if (!add_fixed_aligned(src_exact_nb, ti.name)) return res;
            continue;
        }

        // Guardrail 2: Embeddings -> NEVER slab16; default Q8_0 (or Q6_K via --embd-q6k, or KEEP if requested / incompatible)
        if ((ti.role_flags & AMP_ROLE_EMBED) || amp_is_host_table(ti.name, true)) {
            ggml_type et = ti.src_type;
            if (opts.embd_bf16 && ti.name == "token_embd.weight") {
                if (ti.src_type != GGML_TYPE_BF16) {
                    res.error_msg = "--embd-fmt bf16 requires a BF16 source token_embd.weight";
                    return res;
                }
            } else if (opts.embd_q6k && (K % 256) == 0 && amp_format_eff_bpw(ti.src_type) > 6.5625) {
                et = GGML_TYPE_Q6_K;
            } else if (opts.embd_q8 && (K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5) {
                et = GGML_TYPE_Q8_0;
            }
            const size_t enb = amp_exact_tensor_nbytes(et, K, M, E);
            if (enb == 0) {
                res.error_msg = "byte size overflow for embedding '" + ti.name + "'";
                return res;
            }
            res.target_types[ti.name] = et;
            is_fixed[i] = true;
            if (!add_fixed_aligned((uint64_t) enb, ti.name)) return res;
            continue;
        }

        // Guardrail 2a : Explicit --latent-fmt ai65nl|ai8h|bf16 pins MUST be validated BEFORE
        // generic !ti.is_linear KEEP (so unobserved 2D bottleneck weights never bypass strict pin validation!)
        // and BEFORE keep_structural_full / expert budgeting. Exact identity source (e.g. AI8H->AI8H) is accepted.
        if ((ti.role_flags & AMP_ROLE_MOE_BOTTLENECK) != 0u &&
            (opts.latent_fmt == AMP_LATENT_FMT_AI65NL || opts.latent_fmt == AMP_LATENT_FMT_AI8H ||
             opts.latent_fmt == AMP_LATENT_FMT_BF16)) {
            ggml_type lt = GGML_TYPE_COUNT;
            if (opts.latent_fmt == AMP_LATENT_FMT_BF16) {
                if (ti.src_type != GGML_TYPE_BF16) {
                    res.error_msg = "--latent-fmt bf16 requires BF16 source for bottleneck '" + ti.name +
                                    "' (got " + ggml_type_name(ti.src_type) + "; refusing silent non-BF16 keep)";
                    return res;
                }
                lt = GGML_TYPE_BF16;
            } else if (opts.latent_fmt == AMP_LATENT_FMT_AI65NL) {
                if (ti.src_type != GGML_TYPE_AI65NL && amp_format_eff_bpw(ti.src_type) <= 6.625 + 1e-6) {
                    res.error_msg = "--latent-fmt ai65nl cannot upsample bottleneck '" + ti.name +
                                    "' from narrower source " + ggml_type_name(ti.src_type);
                    return res;
                }
                std::string creason;
                if (!amp_is_type_compatible_for_shape(GGML_TYPE_AI65NL, K, M, E, &creason)) {
                    res.error_msg = "--latent-fmt ai65nl incompatible with bottleneck '" + ti.name +
                                    "' [" + std::to_string((long long) K) + " x " + std::to_string((long long) M) + "]: " + creason;
                    return res;
                }
                lt = GGML_TYPE_AI65NL;
            } else if (opts.latent_fmt == AMP_LATENT_FMT_AI8H) {
                if (ti.src_type != GGML_TYPE_AI8H && amp_format_eff_bpw(ti.src_type) <= 8.25 + 1e-6) {
                    res.error_msg = "--latent-fmt ai8h cannot upsample bottleneck '" + ti.name +
                                    "' from narrower source " + ggml_type_name(ti.src_type);
                    return res;
                }
                std::string creason;
                if (!amp_is_type_compatible_for_shape(GGML_TYPE_AI8H, K, M, E, &creason)) {
                    res.error_msg = "--latent-fmt ai8h incompatible with bottleneck '" + ti.name +
                                    "' [" + std::to_string((long long) K) + " x " + std::to_string((long long) M) + "]: " + creason;
                    return res;
                }
                lt = GGML_TYPE_AI8H;
            }
            const size_t lnb = amp_exact_tensor_nbytes(lt, K, M, E);
            if (lnb == 0) {
                res.error_msg = "invalid byte size for explicit --latent-fmt on bottleneck '" + ti.name + "'";
                return res;
            }
            res.target_types[ti.name] = lt;
            res.min_bpw_floors[ti.name] = amp_format_eff_bpw(lt);
            is_fixed[i] = true;
            if (!add_fixed_aligned((uint64_t) lnb, ti.name)) return res;
            continue;
        }

        // Guardrail 1b: remaining non-linear / unobserved non-encodable tensors -> KEEP
        if (!ti.is_linear) {
            res.target_types[ti.name] = ti.src_type;
            is_fixed[i] = true;
            if (!add_fixed_aligned(src_exact_nb, ti.name)) return res;
            continue;
        }

        // [M5] Structural / router tensors keep source precision BEFORE any unobserved-tensor quantisation below can pick Q8_0 / AI8H.
        if (opts.keep_structural_full && (ti.role_flags & (AMP_ROLE_STRUCTURAL | AMP_ROLE_MOE_ROUTER)) != 0u) {
            res.target_types[ti.name] = ti.src_type;
            is_fixed[i] = true;
            if (!add_fixed_aligned(src_exact_nb, ti.name)) return res;
            continue;
        }

        const bool eff_keep_routers_f32   = opts.keep_routers_f32   || opts.protect_agentic;
        const bool eff_keep_indexers_bf16 = opts.keep_indexers_bf16 || opts.protect_agentic;
        const bool eff_keep_hc_shexp_q8   = opts.keep_hc_shexp_q8   || opts.protect_agentic;

        // Guardrail 2c: Tiered always-active non-expert bottleneck pins (shared_expert, hc_*, lm_head, attn/GDN).
        // Applies strictly to observed non-MTP trunk weights; explicit --tensor-type overrides ran above, and
        // routers + protected indexers (even from legacy .ampcal files missing AMP_ROLE_STRUCTURAL) bypass 2c
        // so Guardrails 3 / 3a always preserve them verbatim.
        const bool skip_2c_router_or_indexer =
            ((ti.role_flags & AMP_ROLE_MOE_ROUTER) != 0u) ||
            (eff_keep_indexers_bf16 && is_indexer_name(ti.name));
        if (any_pin_active && ti.observed && !(ti.role_flags & AMP_ROLE_MTP) && !skip_2c_router_or_indexer) {
            const bool is_routed_3d = ti.is_moe_3d || ((ti.role_flags & AMP_ROLE_MOE_EXPERT) != 0u && E > 1);
            ggml_type pinned_dt = GGML_TYPE_COUNT;
            if (!is_routed_3d && E == 1 && (ti.role_flags & AMP_ROLE_SHARED_EXP) != 0u && pin.shexp_bf16) {
                pinned_dt = resolve_pin_high_prec(GGML_TYPE_BF16, K, M, E, ti.src_type);
                if (pinned_dt != GGML_TYPE_COUNT) pin.had_shexp = true;
            } else if (!is_routed_3d && E == 1 && is_hyper_connection_name(ti.name) && pin.hc_bf16) {
                pinned_dt = resolve_pin_high_prec(GGML_TYPE_BF16, K, M, E, ti.src_type);
                if (pinned_dt != GGML_TYPE_COUNT) pin.had_hc = true;
            } else if ((ti.role_flags & AMP_ROLE_OUTPUT) != 0u && pin.head_ai8h) {
                const double head_share = (pre_total_trunk_params > 0.0)
                    ? ((double) K * (double) M * (double) E / pre_total_trunk_params) : 0.0;
                if (opts.pin_head_ai8h == AMP_PIN_ON || head_share < 0.25) {
                    pinned_dt = resolve_pin_high_prec(GGML_TYPE_AI8H, K, M, E, ti.src_type);
                    if (pinned_dt != GGML_TYPE_COUNT) pin.had_head = true;
                }
            } else if (!is_routed_3d && E == 1 && !(ti.role_flags & AMP_ROLE_STRUCTURAL) &&
                       (ti.role_flags & (AMP_ROLE_ATTN | AMP_ROLE_SSM_GDN)) != 0u &&
                       pin.attn_req != GGML_TYPE_COUNT) {
                const bool is_kv_proj = has_suffix(ti.name, ".attn_k.weight") || has_suffix(ti.name, ".attn_v.weight");
                if (!pin.dense_kv_only || is_kv_proj) {
                    pinned_dt = resolve_pin_high_prec(pin.attn_req, K, M, E, ti.src_type);
                    if (pinned_dt != GGML_TYPE_COUNT) pin.had_attn = true;
                }
            }
            if (pinned_dt != GGML_TYPE_COUNT) {
                const uint64_t pnb = (uint64_t) amp_exact_tensor_nbytes(pinned_dt, K, M, E);
                if (pnb == 0u) {
                    res.error_msg = "byte size overflow for bottleneck-pinned tensor '" + ti.name + "'";
                    return res;
                }
                uint64_t pnb_al = 0;
                if (!checked_align32_u64(pnb, pnb_al) ||
                    !checked_add_u64(pin_fixed_bytes_total, pnb_al, pin_fixed_bytes_total)) {
                    res.error_msg = "byte budget overflow tracking bottleneck-pinned tensor '" + ti.name + "'";
                    return res;
                }
                const bool wide_q8_loc = (ti.src_type == GGML_TYPE_Q8_0) ||
                                         ((K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5);
                // Matches Guardrail 3 + Guardrail 3-hc (hc_*/shexp fixed at Q8_0 under keep_hc_shexp_q8 && always_on_ai8h).
                const bool unpinned_fixed_loc = ((ti.role_flags & AMP_ROLE_STRUCTURAL) != 0u) ||
                    (eff_keep_hc_shexp_q8 && opts.always_on_ai8h && is_hc_or_shexp_tensor(ti) && wide_q8_loc);
                if (unpinned_fixed_loc) {
                    const bool ai8h_ok_loc = opts.always_on_ai8h && amp_format_eff_bpw(ti.src_type) > 8.25 &&
                                             (K % 128) == 0 && (M % 16) == 0 &&
                                             amp_exact_tensor_nbytes(GGML_TYPE_AI8H, K, M, E) > 0;
                    ggml_type unpin_st = ((K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5) ? GGML_TYPE_Q8_0 : ti.src_type;
                    if (eff_keep_hc_shexp_q8 && is_hc_or_shexp_tensor(ti) && wide_q8_loc) {
                        unpin_st = GGML_TYPE_Q8_0;
                    } else if (ai8h_ok_loc) {
                        unpin_st = GGML_TYPE_AI8H;
                    }
                    const uint64_t unpin_nb = (uint64_t) amp_exact_tensor_nbytes(unpin_st, K, M, E);
                    uint64_t unpin_al = 0;
                    if (unpin_nb == 0u || !checked_align32_u64(unpin_nb, unpin_al) ||
                        !checked_add_u64(pin_unpinned_fixed_bytes_total, unpin_al, pin_unpinned_fixed_bytes_total)) {
                        res.error_msg = "byte budget overflow tracking unpinned baseline for '" + ti.name + "'";
                        return res;
                    }
                } else {
                    pin_absorbed_alloc_params += (double) K * (double) M * (double) E;
                }
                res.target_types[ti.name] = pinned_dt;
                res.bottleneck_pinned_tensors.insert(ti.name);
                is_fixed[i] = true;
                if (!add_fixed_aligned(pnb, ti.name)) return res;
                continue;
            }
        }

        // Guardrail 2b (opt-in --always-on-ai8h). AI8H (8.25 bpw Hadamard 8-bit, smaller than Q8_0 at 8.5) needs K % 128 == 0
        // and M % 16 == 0 (the quantizer asserts on M % 16) and a source wider than 8.25 bpw.
        const bool ai8h_ok = opts.always_on_ai8h && amp_format_eff_bpw(ti.src_type) > 8.25 && (K % 128) == 0 && (M % 16) == 0 &&
                             amp_exact_tensor_nbytes(GGML_TYPE_AI8H, K, M, E) > 0;
        // Tensors the calibration graph never ran (MTP layer): no Hessian, never scored by KLD.
        // Under --always-on-ai8h or --quant-unobserved: FFN (MoE _exps or dense .ffn_{gate,up,down}.) -> plain AI65NL (6.625 bpw, else Q8_0),
        // indexers -> source when keep_indexers_bf16, hc_*/_shexp -> Q8_0 when keep_hc_shexp_q8,
        // everything else -> AI8H (if --always-on-ai8h) else Q8_0 / KEEP. Never enters the MCKP ladder.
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
            const size_t unb = amp_exact_tensor_nbytes(ut, K, M, E);
            if (unb == 0) {
                res.error_msg = "byte size overflow for unobserved tensor '" + ti.name + "'";
                return res;
            }
            res.target_types[ti.name] = ut;
            is_fixed[i] = true;
            if (!add_fixed_aligned((uint64_t) unb, ti.name)) return res;
            continue;
        }

        // Guardrail 3a: Protect sparse/Lightning indexers independently of serialized role_flags (H3: handles legacy .ampcal files)
        if (eff_keep_indexers_bf16 && is_indexer_name(ti.name)) {
            res.target_types[ti.name] = ti.src_type;
            is_fixed[i] = true;
            if (!add_fixed_aligned(src_exact_nb, ti.name)) return res;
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
            const size_t snb = amp_exact_tensor_nbytes(st, K, M, E);
            if (snb == 0) {
                res.error_msg = "byte size overflow for structural tensor '" + ti.name + "'";
                return res;
            }
            res.target_types[ti.name] = st;
            is_fixed[i] = true;
            if (!add_fixed_aligned((uint64_t) snb, ti.name)) return res;
            continue;
        }
        // Also protect shared experts / hc_* that were not flagged AMP_ROLE_STRUCTURAL (>= 2M elems) when keep_hc_shexp_q8 is active
        if (eff_keep_hc_shexp_q8 && opts.always_on_ai8h && is_hc_or_shexp_tensor(ti) &&
            (ti.src_type == GGML_TYPE_Q8_0 || ((K % 32) == 0 && amp_format_eff_bpw(ti.src_type) > 8.5))) {
            const size_t qnb = amp_exact_tensor_nbytes(GGML_TYPE_Q8_0, K, M, E);
            if (qnb == 0) {
                res.error_msg = "byte size overflow for shared expert/hc tensor '" + ti.name + "'";
                return res;
            }
            res.target_types[ti.name] = GGML_TYPE_Q8_0;
            is_fixed[i] = true;
            if (!add_fixed_aligned((uint64_t) qnb, ti.name)) return res;
            continue;
        }

        // Guardrail 3b: Optional native NVFP4/MXFP4 preservation (--preserve-nvfp4)
        if (opts.preserve_native_fp4 && (ti.src_type == GGML_TYPE_NVFP4 || ti.src_type == GGML_TYPE_MXFP4)) {
            res.target_types[ti.name] = ti.src_type;
            is_fixed[i] = true;
            if (!add_fixed_aligned(src_exact_nb, ti.name)) return res;
            continue;
        }

        alloc_param_count += (double) K * (double) M * (double) E;
    }

    auto lookup_sens_override = [&](const AmpAllocTensorInfo & ti, double & total_sens_out) -> bool {
        if (opts.sens_override.empty()) return false;
        auto it = opts.sens_override.find(ti.name);
        if (it == opts.sens_override.end()) {
            it = opts.sens_override.find(amp_floor_group(ti.name));
        }
        if (it == opts.sens_override.end() || !std::isfinite(it->second) || !(it->second > 0.0)) return false;
        const int64_t E3 = std::max<int64_t>(1, ti.ne[2]) * std::max<int64_t>(1, ti.ne[3]);
        const double n_params = (double) std::max<int64_t>(1, ti.ne[0]) * (double) std::max<int64_t>(1, ti.ne[1]) * (double) E3;
        total_sens_out = it->second * n_params;
        return std::isfinite(total_sens_out) && total_sens_out > 0.0;
    };

    std::unordered_map<std::string, double> params;
    std::vector<AmpFloorProbe> observations;
    for (const auto & t : tensors) {
        params[t.name] = (double) t.ne[0] * t.ne[1] * t.ne[2];
        const auto it = probe_map.find({ t.name, t.layer_idx });
        if (it == probe_map.end()) continue;
        observations.push_back(amp_floor_probe(it->second));
    }
    std::vector<AmpFloorProbeSens> sensitivities;
    double ref = 0.0;
    std::unordered_map<std::string, double> slopes;
    if (amp_floor_sens_from_probes(observations, params, sensitivities, nullptr, &ref)) {
        for (const auto & s : sensitivities) slopes[s.name] = s.sens * s.params * ref;
    }

    // Require evidence for every observed allocatable tensor except newly eligible legacy projections
    // (external Stage-1 sensitivity overrides via --sens-file also satisfy the evidence contract).
    if (opts.require_measured_probes && !opts.allow_flat_sens) {
        size_t n_obs_alloc = 0, n_legacy = 0;
        size_t n_recorded = 0;
        size_t cnt_measured = 0, cnt_floor = 0, cnt_ram = 0, cnt_stride = 0, cnt_fail = 0, cnt_ext = 0;
        std::string first_missing;
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (is_fixed[i] || !tensors[i].observed) continue;
            ++n_obs_alloc;
            double ov_s = 0.0;
            if (lookup_sens_override(tensors[i], ov_s)) {
                ++n_recorded;
                ++cnt_ext;
                continue;
            }
            auto sit = probe_status_map.find(std::make_pair(tensors[i].name, tensors[i].layer_idx));
            if (sit != probe_status_map.end()) {
                ++n_recorded;
                switch (sit->second) {
                    case AMP_PROBE_MEASURED:       ++cnt_measured; break;
                    case AMP_PROBE_BELOW_FLOOR:    ++cnt_floor;    break;
                    case AMP_PROBE_SKIPPED_RAM:    ++cnt_ram;      break;
                    case AMP_PROBE_SKIPPED_STRIDE: ++cnt_stride;   break;
                    case AMP_PROBE_PERTURB_FAIL:   ++cnt_fail;     break;
                    default: break;
                }
            } else if (legacy_projections.count(tensors[i].name) && !slopes.empty()) {
                ++n_legacy;
            } else if (first_missing.empty()) {
                first_missing = tensors[i].name;
            }
        }
        if (n_legacy) printf("[amp-mckp] %zu small attention projections absent from legacy probes, using calibrated priors\n", n_legacy);
        if (n_obs_alloc > 0 && n_recorded + n_legacy < n_obs_alloc) {
            res.error_msg = "incomplete sensitivity probe records: " + std::to_string(n_recorded) +
                            " of " + std::to_string(n_obs_alloc) +
                            " allocatable observed tensor(s) have a probe record (first missing: '" + first_missing +
                            "'); refusing silent flat/role-prior fallback (re-run calibration with probes or pass --allow-flat-sens)";
            return res;
        }
        if (n_obs_alloc > 0 && (cnt_floor > 0 || cnt_ram > 0 || cnt_stride > 0 || cnt_fail > 0 || cnt_ext > 0)) {
            printf("[amp-mckp] probe-evidence summary (%zu allocatable tensors): measured=%zu ext_sens=%zu below_floor=%zu skipped_stride=%zu skipped_ram=%zu perturb_fail=%zu\n",
                   n_obs_alloc, cnt_measured, cnt_ext, cnt_floor, cnt_stride, cnt_ram, cnt_fail);
        }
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
        // Account for >= 16 MiB GGUF header headroom (checked addition; allow exact fit when allocatable min is 0).
        const uint64_t hdr_headroom = std::max<uint64_t>(16ULL * 1024ULL * 1024ULL, opts.header_reserve_bytes);
        uint64_t req_b = 0;
        if (!checked_add_u64(fixed_bytes, hdr_headroom, req_b)) {
            res.error_msg = "byte budget overflow computing fixed tensors + header reserve";
            return res;
        }
        if (total_budget < req_b) {
            if (budget_infeasible_out) *budget_infeasible_out = true;
            res.error_msg = "infeasible budget: fixed tensors + header require " + fmt_mib(req_b) +
                            " > total weight budget " + fmt_mib(total_budget) +
                            " (shortfall " + fmt_mib(req_b - total_budget) + "; of the fixed bytes " + fmt_mib(ext_fixed_bytes) +
                            " are the planned routed experts and " + fmt_mib(fixed_bytes - ext_fixed_bytes) + " are other fixed tensors)";
            res.fixed_bytes = fixed_bytes; res.external_fixed_bytes = ext_fixed_bytes;
            res.alloc_param_count = alloc_param_count; res.budget_bytes = total_budget;
            return res;
        }
        alloc_budget = total_budget - req_b;
    } else if (!res.bottleneck_pinned_tensors.empty()) {
        // P2-1: Anchor --bpw total budget to the unpinned baseline so bottleneck pins reallocate bits
        // from bulk weights instead of silently growing the GGUF file.
        uint64_t base_fixed_b = 0;
        if (pin_fixed_bytes_total > fixed_bytes ||
            !checked_add_u64(fixed_bytes - pin_fixed_bytes_total, pin_unpinned_fixed_bytes_total, base_fixed_b)) {
            res.error_msg = "byte budget overflow computing unpinned fixed baseline";
            return res;
        }
        const double unpinned_alloc_params = alloc_param_count + pin_absorbed_alloc_params;
        const double raw_unpinned_alloc_b = unpinned_alloc_params * opts.target_bpw / 8.0;
        if (!std::isfinite(raw_unpinned_alloc_b) || raw_unpinned_alloc_b < 0.0 || raw_unpinned_alloc_b > 9.0e18) {
            res.error_msg = "target byte budget out of representable range";
            return res;
        }
        const uint64_t unpinned_alloc_b = (uint64_t) std::llround(raw_unpinned_alloc_b);
        if (!checked_add_u64(base_fixed_b, unpinned_alloc_b, total_budget)) {
            res.error_msg = "byte budget overflow computing unpinned baseline + target alloc bytes";
            return res;
        }
        if (fixed_bytes > total_budget) {
            if (budget_infeasible_out) *budget_infeasible_out = true;
            res.error_msg = "infeasible --bpw budget: bottleneck-pinned fixed tensors require " + fmt_mib(fixed_bytes) +
                            " > total --bpw target budget " + fmt_mib(total_budget) +
                            " (shortfall " + fmt_mib(fixed_bytes - total_budget) + ")";
            res.fixed_bytes = fixed_bytes; res.external_fixed_bytes = ext_fixed_bytes;
            res.alloc_param_count = alloc_param_count; res.budget_bytes = total_budget;
            return res;
        }
        alloc_budget = total_budget - fixed_bytes;
    } else {
        const double raw_alloc_b = alloc_param_count * opts.target_bpw / 8.0;
        // 9.0e18 < INT64_MAX (9.223372e18): strictly inside std::llround representable range (never reaches 2^63).
        if (!std::isfinite(raw_alloc_b) || raw_alloc_b < 0.0 || raw_alloc_b > 9.0e18) {
            res.error_msg = "target byte budget out of representable range";
            return res;
        }
        alloc_budget = (uint64_t) std::llround(raw_alloc_b);
        if (!checked_add_u64(fixed_bytes, alloc_budget, total_budget)) {
            res.error_msg = "byte budget overflow computing fixed + target alloc bytes";
            return res;
        }
    }

    const double est_target_bpw = ((explicit_byte_budget || !res.bottleneck_pinned_tensors.empty()) && alloc_param_count > 0.0)
        ? (8.0 * (double) alloc_budget / alloc_param_count)
        : opts.target_bpw;

    // Build candidate format ladder for each allocatable MCKP item.
    std::vector<ggml_type> base_ladder(std::begin(kRungs), std::end(kRungs));
    if (!opts.allow_ait4v) {
        // AIT4V has the bytes of AIT4_U2_512; the equal-bytes dedup below keeps whichever predicts the lower KLD
        base_ladder.erase(std::remove(base_ladder.begin(), base_ladder.end(), GGML_TYPE_AIT4V_U2_512), base_ladder.end());
    }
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
    base_ladder.erase(
        std::remove_if(base_ladder.begin(), base_ladder.end(), [&](ggml_type t) {
            return !amp_fmt_is_allowed(t, opts.arch, 0, opts.allow_exp_formats);
        }),
        base_ladder.end());
    bool logged_aif35_cache_guard = false;
    // [M5] layers that own ssm_* tensors are linear-attention layers; their attn_* are the mixer.
    std::unordered_set<int32_t> m5_ssm_layers;
    if (opts.m5_ssm_attn_mixer) {
        for (const auto & t : tensors) {
            if (t.layer_idx >= 0 && t.name.find("ssm_") != std::string::npos) m5_ssm_layers.insert(t.layer_idx);
        }
    }
    auto yaqa_role_bucket = [&](const AmpAllocTensorInfo & ti) -> int {
        if (opts.m5_ssm_attn_mixer &&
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

    auto yaqa_ratio = [&](const AmpAllocTensorInfo & ti) -> double {
        if (!yaqa_opt) return 1.0;
        const double rt = yaqa_opt->tensor_raw_trace(ti.name);
        auto mit = yaqa_role_median.find(yaqa_role_bucket(ti));
        if (rt > 1e-30 && std::isfinite(rt) && mit != yaqa_role_median.end() && mit->second > 1e-30) {
            return std::clamp(rt / mit->second, 0.35, 3.0);
        }
        return 1.0;
    };
    const bool flip_alloc_on = (yaqa_opt && yaqa_opt->has_flip_aware() &&
                                std::isfinite(opts.flip_lambda_90) && opts.flip_lambda_90 > 0.0);
    std::unordered_map<int, double> yaqa_flip_role_median;
    if (flip_alloc_on) {
        std::unordered_map<int, std::vector<double>> by_bucket;
        for (const auto & ti : tensors) {
            const double rft = yaqa_opt->tensor_raw_flip_trace(ti.name);
            if (rft > 1e-30 && std::isfinite(rft)) {
                by_bucket[yaqa_role_bucket(ti)].push_back(rft);
            }
        }
        for (auto & kv : by_bucket) {
            auto & v = kv.second;
            if (!v.empty()) {
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                yaqa_flip_role_median[kv.first] = v[v.size() / 2];
            }
        }
    }
    auto flip_layer_eff_lambda = [&](int32_t layer_idx) -> double {
        if (!flip_alloc_on) return 0.0;
        auto rit = opts.flip_layer_rho.find(layer_idx);
        if (rit == opts.flip_layer_rho.end() || !std::isfinite(rit->second)) {
            return opts.flip_require_mode_a_rho ? 0.0 : opts.flip_lambda_90;
        }
        if (rit->second < 0.6) {
            return 0.0;
        }
        return opts.flip_lambda_90;
    };

    const double bpw_ai65nl = amp_format_eff_bpw(GGML_TYPE_AI65NL);
    // --sens-file values and role priors are per weight with gate/up = 1; probe slopes are total KLD per unit rel_mse.
    // ref (KLD per weight per unit rel_mse of the reference group) puts all three on one scale.
    const double sens_unit = ref > 0.0 ? ref : 1.0;
    auto tensor_base_sensitivity = [&](const AmpAllocTensorInfo & ti) -> double {
        double base = 0.0;
        double base_prior = 0.0;
        bool is_measured_base = false;
        double ov_s = 0.0;
        if (lookup_sens_override(ti, ov_s)) {
            base = ov_s * sens_unit;
            is_measured_base = true;
        } else {
            const auto it = slopes.find(ti.name);
            if (it != slopes.end()) {
                base = it->second;
                is_measured_base = true;
            } else if (ref > 0.0 || !opts.sens_override.empty()) {
                base_prior = sens_unit * params.at(ti.name) * amp_floor_prior(ti.name, amp_floor_group(ti.name), params);
                base = base_prior * yaqa_ratio(ti);
            } else {
                base_prior = fallback_role_sensitivity(ti, n_layers_trunk, opts.protect_early_moe);
                base = base_prior * yaqa_ratio(ti);
            }
        }
        const double eff_lam = flip_layer_eff_lambda(ti.layer_idx);
        if (eff_lam > 0.0 && base > 0.0) {
            const double rft = yaqa_opt->tensor_raw_flip_trace(ti.name);
            if (std::isfinite(rft) && rft > 1e-30) {
                const int bkt = yaqa_role_bucket(ti);
                const auto kmit = yaqa_role_median.find(bkt);
                const auto fmit = yaqa_flip_role_median.find(bkt);
                const double med_kl   = (kmit != yaqa_role_median.end() && kmit->second > 1e-30) ? kmit->second : 0.0;
                const double med_flip = (fmit != yaqa_flip_role_median.end() && fmit->second > 1e-30) ? fmit->second : 0.0;
                const double rt_kl    = yaqa_opt->tensor_raw_trace(ti.name);
                if (is_measured_base) {
                    // Measured KL base: add eff_lam * dFlip on same scale with 0.35*med_kl denominator floor and [0, 10] cap.
                    double flip_mult = 0.0;
                    const double denom = (med_kl > 1e-30) ? std::max(rt_kl, 0.35 * med_kl) : rt_kl;
                    if (std::isfinite(denom) && denom > 1e-30) {
                        const double med_ratio = (med_kl > 1e-30 && med_flip > 1e-30) ? (med_flip / med_kl) : 1.0;
                        const double cap_mult  = std::max(10.0, 10.0 * med_ratio);
                        flip_mult = std::clamp(rft / denom, 0.0, cap_mult);
                    } else if (med_flip > 1e-30) {
                        flip_mult = std::clamp(rft / med_flip, 0.0, 3.0);
                    }
                    if (std::isfinite(flip_mult) && flip_mult > 0.0) {
                        base += base * eff_lam * flip_mult;
                    }
                } else if (base_prior > 0.0) {
                    // Unprobed prior base: strictly additive on the shared 1/med_kl scale (never divides by tiny clamped rt_kl!).
                    double flip_rel = 0.0;
                    if (med_kl > 1e-30) {
                        const double med_ratio = (med_flip > 1e-30) ? (med_flip / med_kl) : 1.0;
                        const double cap_rel   = 3.0 * std::max(1.0, med_ratio);
                        flip_rel = std::clamp(rft / med_kl, 0.0, cap_rel);
                    } else if (med_flip > 1e-30) {
                        flip_rel = std::clamp(rft / med_flip, 0.0, 3.0);
                    }
                    if (std::isfinite(flip_rel) && flip_rel > 0.0) {
                        base += base_prior * eff_lam * flip_rel;
                    }
                }
            }
        }
        return base;
    };
    auto tensor_choice_kld = [&](const AmpAllocTensorInfo & ti, ggml_type resolved) -> double {
        if (resolved == ti.src_type &&
            (ti.src_type == GGML_TYPE_BF16 || ti.src_type == GGML_TYPE_F16 || ti.src_type == GGML_TYPE_Q8_0)) {
            return 0.0;
        }
        return tensor_base_sensitivity(ti) * amp_floor_rel_mse(resolved);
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

    const double attention_floor = est_target_bpw >= 3.8 ? 4.0 : est_target_bpw >= 3.0 ? 3.0 : 2.5;
    auto min_bpw_floor_for = [&](size_t idx) -> double {
        const auto & ti = tensors[idx];
        double fl = 2.0;
        // Guardrail 4: Output head & MTP head protection.
        // On small / large-vocab models where output.weight is a substantial fraction of allocatable weights (>= 6%),
        // hard-pinning output.weight to AI8H (8.25 bpw) starves the entire transformer body when measured sensitivity
        // is low. Let the joint Lagrangian allocate measured large-share output heads freely from >= 4.0 bpw (3.0 at <3.8).
        // On large models (output < 6% of weights), preserve >= 6.5 bpw (at >= 3.2) and >= 8.0 bpw (at >= 4.5).
        if (opts.protect_head && (ti.role_flags & AMP_ROLE_OUTPUT)) {
            const double wt_share = (alloc_param_count > 0.0)
                ? ((double) ti.ne[0] * (double) std::max<int64_t>(1, ti.ne[1]) * (double) std::max<int64_t>(1, ti.ne[2]) / alloc_param_count)
                : 0.0;
            double ov_tmp = 0.0;
            const bool head_measured = (slopes.find(ti.name) != slopes.end()) || lookup_sens_override(ti, ov_tmp);
            if (head_measured && wt_share >= 0.06) {
                fl = std::max(fl, est_target_bpw >= 3.8 ? 4.0 : 3.0);
                return fl;
            }
            fl = std::max(fl, 5.0);
            if (est_target_bpw >= 3.2 && wt_share < 0.06) {
                fl = std::max(fl, 6.5);
            }
            if (est_target_bpw >= 4.5 && wt_share < 0.06) {
                fl = std::max(fl, 8.0);
            }
            return fl;
        }
        // Scale dense early protection with the available bits. Preserve the separate routed expert policy.
        const bool is_routed_moe_3d = ti.is_moe_3d || ((ti.role_flags & AMP_ROLE_MOE_EXPERT) != 0u && ti.ne[2] > 1);
        const bool exempt_early_moe = (!opts.protect_early_moe && is_routed_moe_3d);
        if (opts.protect_early && ti.layer_idx >= 0) {
            if (exempt_early_moe) {
                if (ti.layer_idx < early_layer_cap && est_target_bpw >= 3.0) {
                    fl = std::max(fl, 2.5);
                }
            } else {
                if (ti.layer_idx < early_layer_cap && !has_moe_trunk) {
                    fl = std::max(fl, attention_floor);
                } else if (ti.layer_idx < early_layer_cap && (est_target_bpw >= 3.2 || ti.layer_idx == 0)) {
                    fl = std::max(fl, est_target_bpw >= 3.2 ? 4.0 : 3.0);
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
                fl = std::max(fl, !has_moe_trunk && (ti.role_flags & AMP_ROLE_ATTN) ? attention_floor : 4.0);
            }
        }
        // Guardrail 5c: Compounding-drift protection for recurrent/GDN projections & MoE QSA/shared-experts (--agentic-protect)
        if (opts.protect_agentic && est_target_bpw >= 3.0) {
            const bool is_gdn_proj = ((ti.role_flags & AMP_ROLE_SSM_GDN) != 0u) ||
                (ti.layer_idx >= 0 && ssm_layers.count(ti.layer_idx) &&
                 (ti.name.find("attn_qkv") != std::string::npos || ti.name.find("attn_gate") != std::string::npos ||
                  (opts.m5_ssm_attn_mixer && (
                  // Linear-attention layers that carry their mixer as separate attn_q / attn_k / attn_v / attn_out:
                  // in a layer that also owns ssm_* tensors every attn_* weight belongs to the recurrent mixer.
                  ti.name.find(".attn_q.") != std::string::npos || ti.name.find(".attn_k.") != std::string::npos ||
                  ti.name.find(".attn_v.") != std::string::npos || ti.name.find(".attn_output.") != std::string::npos))));
            const bool is_moe_core_proj = has_moe_trunk && !is_routed_moe_3d &&
                ((ti.role_flags & (AMP_ROLE_ATTN | AMP_ROLE_SHARED_EXP)) != 0u);
            if (is_gdn_proj || is_moe_core_proj) {
                fl = std::max(fl, (est_target_bpw >= 4.0) ? 6.5 : 5.0);
            }
        }
        // Preserve a conservative lower bound for keys, values and recurrent state even on short probes.
        if (!is_routed_moe_3d && (ti.role_flags & (AMP_ROLE_ATTN | AMP_ROLE_SSM_GDN))) {
            const bool kv = has_suffix(ti.name, ".attn_k.weight") || has_suffix(ti.name, ".attn_v.weight");
            fl = std::max(fl, kv || (ti.role_flags & AMP_ROLE_SSM_GDN) ? 4.0 : attention_floor);
        }
        // Guardrail 5e : Shared MoE bottleneck projections (entering routed fan-out or leaving routed reduction)
        // carry a mandatory >= 6.5 bpw safe floor unless explicitly disabled (--latent-fmt off).
        if (!is_routed_moe_3d && (ti.role_flags & AMP_ROLE_MOE_BOTTLENECK) != 0u &&
            opts.latent_fmt != AMP_LATENT_FMT_OFF) {
            fl = std::max(fl, 6.5);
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
    // Complete, non-fixed, observed non-MTP routed-expert FFN layouts that the runtime can split into hot/cold banks.
    std::unordered_set<int32_t> valid_auto_bucket_layers;
    {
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
            const bool up_ok  = (ck.n_gate == 0 && ck.n_up == 1 && ck.n_gu == 0 && ck.n_down == 1); // ungated experts
            if (!ck.bad && (sep_ok || mrg_ok || up_ok)) {
                res.bucket_layers.insert(kv.first);
            }
        }
        if (opts.moe_bucket_auto) valid_auto_bucket_layers = res.bucket_layers;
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
        const bool offer_ai8h = item_all_experts ? opts.experts_ai8h : true;
        ggml_type src_fp16_rung = GGML_TYPE_COUNT;
        if (!item_all_experts && !item_always_on && !item.tensor_indices.empty()) {
            const ggml_type st0 = tensors[item.tensor_indices[0]].src_type;
            if (st0 == GGML_TYPE_BF16 || st0 == GGML_TYPE_F16) {
                bool all_match = true;
                for (size_t idx : item.tensor_indices) {
                    if (tensors[idx].src_type != st0) { all_match = false; break; }
                }
                if (all_match) src_fp16_rung = st0;
            }
        }
        const bool is_single_bottleneck = (item.tensor_indices.size() == 1u) &&
            ((tensors[item.tensor_indices[0]].role_flags & AMP_ROLE_MOE_BOTTLENECK) != 0u) &&
            opts.latent_fmt == AMP_LATENT_FMT_AUTO;
        const std::vector<ggml_type> * ladder_ptr = (item_always_on || is_single_bottleneck) ? &always_on_ladder : &base_ladder;
        if (ladder_ptr == &base_ladder && ((item_ai8h_compat && offer_ai8h) || src_fp16_rung != GGML_TYPE_COUNT)) {
            custom_ladder = base_ladder;
            if (item_ai8h_compat && offer_ai8h) {
                custom_ladder.push_back(GGML_TYPE_AI8H);
            }
            if (src_fp16_rung != GGML_TYPE_COUNT) {
                custom_ladder.push_back(src_fp16_rung);
            }
            ladder_ptr = &custom_ladder;
        }
        const std::vector<ggml_type> & ladder_used = *ladder_ptr;
        const bool weight_experts = opts.always_on_ai8h && !opts.experts_ai8h && item_all_experts;
        const bool block_aif35_cache = item_all_experts && opts.expert_cache_target && !opts.allow_aif35_experts;
        if (block_aif35_cache && !logged_aif35_cache_guard) {
            printf("[amp-mckp] expert-cache guard: excluding AIF35_V3/_128 from routed MoE experts (runtime expert cache does not yet support AIF35; pass --allow-aif35-experts to override)\n");
            logged_aif35_cache_guard = true;
        }
        item.is_expert_item = item_all_experts;
        for (ggml_type req : ladder_used) {
            if (block_aif35_cache && (req == GGML_TYPE_AIF35_V3 || req == GGML_TYPE_AIF35_V3_128)) continue;
            if (amp_format_eff_bpw(req) + 1e-6 < eff_floor_bpw) continue;
            if (has_native_quant_src && amp_format_eff_bpw(req) > max_src_bpw + 1e-6) continue;
            MckpChoice ch;
            bool ok_ch = true;
            double bpw_num = 0.0, bpw_den = 0.0;
            for (size_t idx : item.tensor_indices) {
                const auto & ti = tensors[idx];
                const int64_t K = ti.ne[0], M = std::max<int64_t>(1, ti.ne[1]), E = std::max<int64_t>(1, ti.ne[2]);
                ggml_type resolved = amp_resolve_compatible_type(req, K, M, E, ti.src_type, opts.allow_exp_formats, opts.arch);
                if (resolved == GGML_TYPE_COUNT) { ok_ch = false; break; }
                if (block_aif35_cache && (resolved == GGML_TYPE_AIF35_V3 || resolved == GGML_TYPE_AIF35_V3_128)) { ok_ch = false; break; }
                if (ggml_is_quantized(ti.src_type) && amp_format_eff_bpw(resolved) > amp_format_eff_bpw(ti.src_type) + 1e-6) {
                    resolved = ti.src_type;
                }
                if (!amp_fmt_is_allowed(resolved, opts.arch, K, opts.allow_exp_formats)) { ok_ch = false; break; }
                const size_t nb = amp_exact_tensor_nbytes(resolved, K, M, E);
                if (nb == 0) { ok_ch = false; break; }
                uint64_t al = 0, next_b = 0;
                if (!checked_align32_u64((uint64_t) nb, al) || !checked_add_u64(ch.bytes, al, next_b)) {
                    res.error_msg = "byte budget overflow accumulating candidate choice for '" + ti.name + "'";
                    return res;
                }
                const double b = amp_format_eff_bpw(resolved);
                ch.types.push_back(resolved);
                ch.bytes = next_b;
                ch.kld   += tensor_choice_kld(ti, resolved) * (weight_experts ? opts.expert_kld_weight : 1.0);
                const double pcnt = (double) K * (double) M * (double) E;
                bpw_num += b * pcnt;
                bpw_den += pcnt;
            }
            if (!ok_ch) continue;
            ch.bpw = (bpw_den > 0.0) ? (bpw_num / bpw_den) : amp_format_eff_bpw(req);
            raw_choices.push_back(std::move(ch));
        }

        // Joint per-layer 2-bucket search inside MCKP (--moe-bucket-auto):
        // Evaluate 2-bucket (t_hot, t_cold, hot_frac) candidates alongside unsplit rungs, weighted by
        // each layer's actual cumulative calibration energy share of the top n_hot experts.
        if (is_auto_bucket_layer) {
            const int32_t layer_idx = tensors[item.tensor_indices[0]].layer_idx;
            const int64_t E = tensors[item.tensor_indices[0]].ne[2];
            // Collect nominal ladder rungs whose per-tensor resolved formats are all 3D-compatible
            // (allows mismatched K_gate vs K_down divisibility, e.g. K_gate=2048 -> AIT3_U2_512 & K_down=768 -> AIT3_U).
            std::vector<ggml_type> compat_rungs;
            for (ggml_type req : ladder_used) {
                if (block_aif35_cache && (req == GGML_TYPE_AIF35_V3 || req == GGML_TYPE_AIF35_V3_128)) continue;
                if (amp_format_eff_bpw(req) + 1e-6 < eff_floor_bpw) continue;
                if (has_native_quant_src && amp_format_eff_bpw(req) > max_src_bpw + 1e-6) continue;
                bool all_ok = true;
                for (size_t idx : item.tensor_indices) {
                    const auto & ti = tensors[idx];
                    const int64_t K = ti.ne[0], M = std::max<int64_t>(1, ti.ne[1]);
                    ggml_type rt = amp_resolve_compatible_type(req, K, M, E, ti.src_type, opts.allow_exp_formats, opts.arch);
                    if (rt == GGML_TYPE_COUNT) { all_ok = false; break; }
                    if (block_aif35_cache && (rt == GGML_TYPE_AIF35_V3 || rt == GGML_TYPE_AIF35_V3_128)) { all_ok = false; break; }
                    if (ggml_is_quantized(ti.src_type) && amp_format_eff_bpw(rt) > amp_format_eff_bpw(ti.src_type) + 1e-6) {
                        rt = ti.src_type;
                    }
                    if (!amp_fmt_is_allowed(rt, opts.arch, K, opts.allow_exp_formats) ||
                        !amp_is_type_compatible_for_shape(rt, K, M, E) || amp_exact_tensor_nbytes(rt, K, M, E) == 0) {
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
                            ggml_type th = amp_resolve_compatible_type(req_hot,  K, M, E, ti.src_type, opts.allow_exp_formats, opts.arch);
                            ggml_type tc = amp_resolve_compatible_type(req_cold, K, M, E, ti.src_type, opts.allow_exp_formats, opts.arch);
                            if (th == GGML_TYPE_COUNT || tc == GGML_TYPE_COUNT) { ok_ch = false; break; }
                            if (block_aif35_cache &&
                                (th == GGML_TYPE_AIF35_V3 || th == GGML_TYPE_AIF35_V3_128 ||
                                 tc == GGML_TYPE_AIF35_V3 || tc == GGML_TYPE_AIF35_V3_128)) { ok_ch = false; break; }
                            if (ggml_is_quantized(ti.src_type)) {
                                if (amp_format_eff_bpw(th) > amp_format_eff_bpw(ti.src_type) + 1e-6) th = ti.src_type;
                                if (amp_format_eff_bpw(tc) > amp_format_eff_bpw(ti.src_type) + 1e-6) tc = ti.src_type;
                            }
                            if (!amp_fmt_is_allowed(th, opts.arch, K, opts.allow_exp_formats) ||
                                !amp_fmt_is_allowed(tc, opts.arch, K, opts.allow_exp_formats)) { ok_ch = false; break; }
                            if (amp_format_eff_bpw(th) + 1e-6 < amp_format_eff_bpw(tc)) { ok_ch = false; break; }
                            if (th != tc) any_distinct = true;
                            const size_t nb_h = amp_exact_tensor_nbytes(th, K, M, n_hot);
                            const size_t nb_c = amp_exact_tensor_nbytes(tc, K, M, n_cold);
                            if (nb_h == 0 || nb_c == 0) { ok_ch = false; break; }
                            uint64_t al_h = 0, al_c = 0, tmp_b = 0;
                            if (!checked_align32_u64((uint64_t) nb_h, al_h) ||
                                !checked_align32_u64((uint64_t) nb_c, al_c) ||
                                !checked_add_u64(ch.bytes, al_h, tmp_b) ||
                                !checked_add_u64(tmp_b, al_c, ch.bytes)) {
                                res.error_msg = "byte budget overflow accumulating 2-bucket choice for '" + ti.name + "'";
                                return res;
                            }
                            ch.types.push_back(th);
                            ch.bucket_types_cold.push_back(tc);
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
                uint64_t al = 0, next_b = 0;
                if (!checked_align32_u64((uint64_t) nb, al) || !checked_add_u64(ch.bytes, al, next_b)) {
                    res.error_msg = "byte budget overflow accumulating pass-through choice for '" + ti.name + "'";
                    return res;
                }
                const double b = amp_format_eff_bpw(ti.src_type);
                ch.types.push_back(ti.src_type);
                ch.bytes = next_b;
                const bool zero_err_fp4 = opts.mckp_allow_passthrough_fp4 &&
                    (ti.src_type == GGML_TYPE_NVFP4 || ti.src_type == GGML_TYPE_MXFP4);
                ch.kld   += zero_err_fp4 ? 0.0 : tensor_choice_kld(ti, ti.src_type) * (weight_experts ? opts.expert_kld_weight : 1.0);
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
                    ggml_type rt = amp_resolve_compatible_type(fb, K, M, E, ti.src_type, opts.allow_exp_formats, opts.arch);
                    if (rt == GGML_TYPE_COUNT) { ok_ch = false; break; }
                    const size_t nb = amp_exact_tensor_nbytes(rt, K, M, E);
                    if (nb == 0) { ok_ch = false; break; }
                    uint64_t al = 0, next_b = 0;
                    if (!checked_align32_u64((uint64_t) nb, al) || !checked_add_u64(ch.bytes, al, next_b)) {
                        res.error_msg = "byte budget overflow accumulating fallback choice for '" + ti.name + "'";
                        return res;
                    }
                    ch.types.push_back(rt);
                    ch.bytes = next_b;
                    ch.kld   += tensor_choice_kld(ti, rt);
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
                if (!checked_add_u64(tier65_bytes, chs[best_j].bytes, tier65_bytes)) {
                    res.error_msg = "byte budget overflow summing AI65NL guardrail bytes";
                    return res;
                }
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

    // Compute min and max feasible bytes across all MCKP items (checked against u64 overflow).
    uint64_t min_bytes = 0, max_bytes = 0;
    for (const auto & it : items) {
        if (!checked_add_u64(min_bytes, it.choices.front().bytes, min_bytes) ||
            !checked_add_u64(max_bytes, it.choices.back().bytes, max_bytes)) {
            res.error_msg = "byte budget overflow summing allocatable item sizes";
            return res;
        }
    }

    // If an explicit VRAM/byte budget is strictly below the minimum guarded size, abort with exact MiB shortfall!
    // P2-a: In --bpw mode with demotable AUTO pins, also trigger AUTO backoff before allowing floor overshoot.
    if (alloc_budget < min_bytes &&
        (explicit_byte_budget || (budget_infeasible_out && opts.pin_bottlenecks && pin.has_auto_demotable(opts.always_on_ai8h)))) {
        if (budget_infeasible_out) *budget_infeasible_out = true;
        const uint64_t shortfall = min_bytes - alloc_budget;
        const uint64_t hdr_headroom = std::max<uint64_t>(16ULL * 1024ULL * 1024ULL, opts.header_reserve_bytes);
        uint64_t total_req = 0;
        const bool req_ok = checked_add_u64(fixed_bytes, min_bytes, total_req) &&
                            checked_add_u64(total_req, hdr_headroom, total_req);
        res.error_msg = "infeasible --target-vram / byte budget: minimum guarded quantization requires " +
                        (req_ok ? fmt_mib(total_req) : std::string("> UINT64_MAX")) + " > budget " + fmt_mib(total_budget) +
                        " (shortfall " + fmt_mib(shortfall) + "; reduce --ctx or increase --target-vram) | breakdown: routed experts (planned) " +
                        fmt_mib(ext_fixed_bytes) + ", other fixed tensors " + fmt_mib(fixed_bytes - ext_fixed_bytes) +
                        ", allocatable tensors at their protection floors " + fmt_mib(min_bytes) + ", header " + fmt_mib(hdr_headroom);
        res.fixed_bytes = fixed_bytes; res.external_fixed_bytes = ext_fixed_bytes; res.min_alloc_bytes = min_bytes;
        res.max_alloc_bytes = max_bytes; res.alloc_param_count = alloc_param_count; res.budget_bytes = total_budget;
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
                if (add_b > alloc_budget - used) continue;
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
        const uint64_t item_used = (ch.bytes >= ch.vram_overhead_bytes) ? (ch.bytes - ch.vram_overhead_bytes) : ch.bytes;
        if (!checked_add_u64(alloc_used, item_used, alloc_used)) {
            res.error_msg = "byte budget overflow summing final allocated bytes";
            return res;
        }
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

    res.alloc_budget_bytes = alloc_budget;
    res.items.reserve(items.size());
    for (const auto & it : items) {
        AmpAllocItem ex;
        ex.chosen = it.chosen;
        ex.chosen_bytes = it.choices[it.chosen].bytes;
        for (size_t idx : it.tensor_indices) ex.names.push_back(tensors[idx].name);
        for (const auto & ch : it.choices) ex.bucket_split |= ch.is_bucket_split;
        if (!ex.bucket_split) {
            // per-tensor share of each candidate's KLD (the item KLD may carry the routed-expert weight)
            ex.base_sens.assign(it.tensor_indices.size(), 0.0);
            for (const auto & ch : it.choices) {
                std::vector<double> kt(it.tensor_indices.size(), 0.0);
                double sum = 0.0;
                for (size_t k = 0; k < it.tensor_indices.size(); ++k) {
                    kt[k] = tensor_choice_kld(tensors[it.tensor_indices[k]], ch.types[k]);
                    sum  += kt[k];
                }
                const double scale = (sum > 0.0 && std::isfinite(sum)) ? ch.kld / sum : 0.0;
                for (size_t k = 0; k < kt.size(); ++k) {
                    kt[k] *= scale;
                    const double rel = amp_floor_rel_mse(ch.types[k]);
                    if (rel > 0.0 && kt[k] > 0.0) ex.base_sens[k] = std::max(ex.base_sens[k], kt[k] / rel);
                }
                ex.types.push_back(ch.types);
                ex.kld.push_back(std::move(kt));
                ex.bytes.push_back(ch.bytes);
            }
        }
        res.items.push_back(std::move(ex));
    }

    uint64_t final_total_b = 0;
    if (!checked_add_u64(fixed_bytes, alloc_used, final_total_b)) {
        res.error_msg = "byte budget overflow computing final total_bytes";
        return res;
    }
    res.ok                = true;
    res.fixed_bytes       = fixed_bytes;
    res.alloc_bytes       = alloc_used;
    res.total_bytes       = final_total_b;
    res.budget_bytes      = total_budget;
    res.alloc_param_count = alloc_param_count;
    res.explicit_budget   = explicit_byte_budget;
    res.effective_bpw     = (alloc_param_count > 0.0) ? (8.0 * (double) alloc_used / alloc_param_count) : 0.0;
    res.est_total_kld     = est_kld;
    return res;
}

AmpAllocResult amp_allocate_mixed_precision(
        const std::vector<AmpAllocTensorInfo> & tensors_in,
        const AmpTopology * topology_opt,
        const std::vector<AmpProbeRecord> * probes_opt,
        const AmpAllocOptions & opts,
        const AmpYaqaReader * yaqa_opt) {
    AutoPinStepState pin;
    bool budget_infeasible = false;
    std::vector<std::string> demotions;
    AmpAllocResult res = amp_allocate_mixed_precision_once(
        tensors_in, topology_opt, probes_opt, opts, yaqa_opt, &pin, &budget_infeasible);

    // P1-3 / P2-d: Graceful deterministic AUTO-pin backoff when a tight budget cannot fit all AUTO pins.
    // Explicit AMP_PIN_ON pins and --tensor-type overrides are NEVER demoted; empty classes are skipped.
    while (!res.ok && budget_infeasible && opts.pin_bottlenecks) {
        std::string step_msg;
        if (pin.attn_auto && pin.had_attn && pin.attn_req == GGML_TYPE_BF16) {
            pin.attn_req = GGML_TYPE_AI8H;
            step_msg = "attn/GDN BF16 -> AI8H";
        } else if (pin.attn_auto && pin.had_attn && pin.attn_req == GGML_TYPE_AI8H && !opts.always_on_ai8h) {
            pin.attn_req = GGML_TYPE_AI65NL;
            step_msg = "attn/GDN AI8H -> AI65NL";
        } else if (pin.hc_auto && pin.had_hc && pin.hc_bf16) {
            pin.hc_bf16 = false;
            step_msg = "hc_* BF16 -> unpinned (Q8_0)";
        } else if (pin.head_auto && pin.had_head && pin.head_ai8h) {
            pin.head_ai8h = false;
            step_msg = "lm_head AI8H -> unpinned";
        } else if (pin.shexp_auto && pin.had_shexp && pin.shexp_bf16) {
            pin.shexp_bf16 = false;
            step_msg = "shared_expert BF16 -> unpinned";
        } else if (pin.attn_auto && pin.had_attn && pin.attn_req != GGML_TYPE_COUNT) {
            pin.attn_req = GGML_TYPE_COUNT;
            step_msg = "attn/GDN -> unpinned";
        } else {
            break;
        }
        const char * tier_s =
            pin.tier == AMP_BOTTLENECK_TIER_32G    ? "32G+"   :
            pin.tier == AMP_BOTTLENECK_TIER_16_24G ? "16-24G" :
            pin.tier == AMP_BOTTLENECK_TIER_12G    ? "12G"    :
            pin.tier == AMP_BOTTLENECK_TIER_10G    ? "10G"    : "none";
        std::printf("[amp-mckp] bottleneck-pin backoff (tier=%s, vram=%llu MiB, bpw=%.2f): demoting AUTO %s\n",
                    tier_s,
                    (unsigned long long) opts.vram_target_mib,
                    opts.target_bpw,
                    step_msg.c_str());
        demotions.push_back(std::move(step_msg));
        budget_infeasible = false;
        res = amp_allocate_mixed_precision_once(
            tensors_in, topology_opt, probes_opt, opts, yaqa_opt, &pin, &budget_infeasible);
    }
    res.bottleneck_demotions = std::move(demotions);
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
