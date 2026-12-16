#include "amp_mckp_alloc.h"
#include "ai4_v3_encode.h"

#include <algorithm>
#include <cmath>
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

static bool is_u2_type(ggml_type t) {
    return t == GGML_TYPE_AIT2_U2 || t == GGML_TYPE_AIT3_U2 || t == GGML_TYPE_AIT4_U2 ||
           t == GGML_TYPE_AIT2_U2_512 || t == GGML_TYPE_AIT3_U2_512 || t == GGML_TYPE_AIT4_U2_512;
}

// Role-based sensitivity prior used ONLY when direct probe measurements are absent (e.g. --no-probe).
static double fallback_role_sensitivity(const AmpAllocTensorInfo & ti, uint32_t n_layers) {
    double s = 1.0;
    if (ti.role_flags & AMP_ROLE_OUTPUT)     return 14.0;
    if (ti.role_flags & AMP_ROLE_MTP)        return 1.5;
    if (ti.role_flags & AMP_ROLE_SHARED_EXP) s *= 2.2;
    if (ti.role_flags & AMP_ROLE_ATTN)       s *= 2.0;
    if (ti.role_flags & AMP_ROLE_SSM_GDN)    s *= 1.8;
    if (ti.role_flags & AMP_ROLE_MOE_EXPERT) s *= 0.75;
    if (ti.name.find("ffn_down") != std::string::npos) s *= 1.35;
    if (ti.name.find("attn_output") != std::string::npos || ti.name.find("ssm_out") != std::string::npos) s *= 1.3;
    if (ti.layer_idx == 0) {
        s *= 4.0;
    } else if (ti.layer_idx > 0 && ti.layer_idx < 8) {
        s *= 1.6;
    } else if (n_layers > 8 && ti.layer_idx >= (int32_t) n_layers - 2) {
        s *= 1.5;
    }
    const double n_params = (double) ti.ne[0] * (double) std::max<int64_t>(1, ti.ne[1]) * (double) std::max<int64_t>(1, ti.ne[2]);
    // Scale gently with parameter share so KLD scales proportionally to tensor mass.
    return s * std::max(1e-4, n_params / 1e8);
}

struct MckpChoice {
    std::vector<ggml_type> types; // 1 type for single tensor, 2 matched types for paired SwiGLU
    uint64_t               bytes = 0;
    double                 kld   = 0.0;
    double                 bpw   = 0.0;
};

struct MckpItem {
    std::vector<size_t>     tensor_indices;
    std::vector<MckpChoice> choices; // sorted ascending by bytes, descending by kld
    size_t                  chosen = 0;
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
    if (ai4_v3_is_v3_type(type)) {
        const size_t slice_b = ai4_v3_tensor_nbytes(type, M, K);
        return slice_b * (size_t) E;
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
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:         return 16.0000;
        case GGML_TYPE_F32:          return 32.0000;
        default:                     return 16.0000;
    }
}

ggml_type amp_resolve_compatible_type(ggml_type req, int64_t K, int64_t M, int64_t E, ggml_type src_type) {
    if (req == GGML_TYPE_COUNT || req == src_type) return src_type;

    // 3D MoE experts: AIT{2,3,4}_U2_512 is supported natively whenever K % 512 == 0;
    // 640-K U2 formats still downgrade cleanly to _U on 3D experts.
    if (E > 1 && (req == GGML_TYPE_AIT2_U2 || req == GGML_TYPE_AIT3_U2 || req == GGML_TYPE_AIT4_U2)) {
        if (req == GGML_TYPE_AIT2_U2) req = GGML_TYPE_AIT2_U;
        else if (req == GGML_TYPE_AIT3_U2) req = GGML_TYPE_AIT3_U;
        else if (req == GGML_TYPE_AIT4_U2) req = GGML_TYPE_AIT4_U;
    }

    // Resolve U2_512 -> _U if K % 512 != 0 but K % 128 == 0
    if ((req == GGML_TYPE_AIT2_U2_512 || req == GGML_TYPE_AIT3_U2_512 || req == GGML_TYPE_AIT4_U2_512) &&
        (K % 512) != 0 && (K % 128) == 0) {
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

    if (amp_exact_tensor_nbytes(req, K, M, E) > 0) {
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

AmpAllocResult amp_allocate_mixed_precision(
        const std::vector<AmpAllocTensorInfo> & tensors,
        const AmpTopology * topology_opt,
        const std::vector<AmpProbeRecord> * probes_opt,
        const AmpAllocOptions & opts) {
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
    if (opts.pair_swiglu) {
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
    // Major #8: Protect full blk.0 .. min(7, n_layers - 1) (not n_layers/8).
    const int32_t early_layer_cap = (n_layers > 0) ? (int32_t) std::min<uint32_t>(8u, n_layers) : 0;

    // Partition tensors into FIXED (guardrail-locked) vs ALLOCATABLE (MCKP items).
    std::vector<bool> is_fixed(tensors.size(), false);
    uint64_t fixed_bytes = 0;
    double   alloc_param_count = 0.0;

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto & ti = tensors[i];
        const int64_t K = ti.ne[0];
        const int64_t M = std::max<int64_t>(1, ti.ne[1]);
        const int64_t E = std::max<int64_t>(1, ti.ne[2]);
        const bool is_1d = (ti.ne[1] <= 1 && ti.ne[2] <= 1);

        // Guardrail 1: 1D norms, biases, scales, convs -> ALWAYS KEEP
        if (is_1d || !ti.is_linear || has_suffix(ti.name, ".bias") || has_suffix(ti.name, ".scale") ||
            ti.name.find("conv1d") != std::string::npos || ti.name.find("_norm") != std::string::npos) {
            res.target_types[ti.name] = ti.src_type;
            is_fixed[i] = true;
            fixed_bytes += align32(amp_exact_tensor_nbytes(ti.src_type, K, M, E));
            continue;
        }

        // Guardrail 2: Embeddings -> NEVER slab16; default Q8_0 (or KEEP if requested / incompatible)
        if (ti.role_flags & AMP_ROLE_EMBED) {
            ggml_type et = (opts.embd_q8 && (K % 32) == 0) ? GGML_TYPE_Q8_0 : ti.src_type;
            res.target_types[ti.name] = et;
            is_fixed[i] = true;
            fixed_bytes += align32(amp_exact_tensor_nbytes(et, K, M, E));
            continue;
        }

        // Guardrail 3: Structural / tiny / MoE routers / hyper-connections / indexers / PLE -> ALWAYS Q8_0 (or KEEP)
        if (ti.role_flags & (AMP_ROLE_STRUCTURAL | AMP_ROLE_MOE_ROUTER)) {
            ggml_type st = ((K % 32) == 0) ? GGML_TYPE_Q8_0 : ti.src_type;
            res.target_types[ti.name] = st;
            is_fixed[i] = true;
            fixed_bytes += align32(amp_exact_tensor_nbytes(st, K, M, E));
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
                            " (shortfall " + fmt_mib(req_b - total_budget) + ")";
            return res;
        }
        alloc_budget = total_budget - fixed_bytes - hdr_headroom;
    } else {
        alloc_budget = (uint64_t) std::llround(alloc_param_count * opts.target_bpw / 8.0);
        total_budget = fixed_bytes + alloc_budget;
    }

    const double est_target_bpw = (alloc_param_count > 0.0) ? (8.0 * (double) alloc_budget / alloc_param_count) : opts.target_bpw;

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

    // Calibrate fallback_role_sensitivity onto the EXACT same unit scale as measured probe KLD
    // whenever a partial probe table is present (prevents unprobed tensors from dominating probed ones!).
    double fallback_scale = 1.0;
    if (!probe_map.empty()) {
        std::vector<double> ratios;
        ratios.reserve(probe_map.size());
        for (const auto & ti : tensors) {
            auto pit = probe_map.find(ti.name);
            if (pit == probe_map.end()) continue;
            const double fb = fallback_role_sensitivity(ti, n_layers);
            if (fb > 1e-12 && pit->second.delta_kld > 0.0) {
                ratios.push_back(pit->second.delta_kld / fb);
            }
        }
        if (!ratios.empty()) {
            std::nth_element(ratios.begin(), ratios.begin() + ratios.size() / 2, ratios.end());
            fallback_scale = ratios[ratios.size() / 2];
        }
    }

    auto tensor_sensitivity_at_bpw = [&](const AmpAllocTensorInfo & ti, double bpw) -> double {
        auto pit = probe_map.find(ti.name);
        if (pit != probe_map.end()) {
            // Calibrate power-law curve directly from measured single-tensor probe KLD!
            // Reference probe rel_mse = 0.015 corresponds to ~3.5 bpw effective quantization error.
            const double b_ref = 3.5;
            const double scale = pit->second.delta_kld;
            return scale * std::pow(2.0, -opts.power_law_alpha * (bpw - b_ref));
        }
        const double S = fallback_role_sensitivity(ti, n_layers) * fallback_scale;
        return S * std::pow(2.0, -opts.power_law_alpha * (bpw - 3.5));
    };

    auto min_bpw_floor_for = [&](const AmpAllocTensorInfo & ti) -> double {
        // Guardrail 4: Output head & MTP head NEVER below 5-bit!
        if (opts.protect_head && (ti.role_flags & AMP_ROLE_OUTPUT)) {
            return 5.0;
        }
        // Guardrail 5 (Major #8): Early layers (blk.0 .. min(7, n_layers-1)) protected >= 4-bit down to 3.2 bpw!
        if (opts.protect_early && ti.layer_idx >= 0) {
            if (ti.layer_idx == 0) {
                return (est_target_bpw >= 3.2) ? 4.0 : 3.0;
            }
            if (ti.layer_idx < early_layer_cap && est_target_bpw >= 3.2) {
                return 4.0;
            }
        }
        // Never allow 2-bit when target bitrate is comfortably >= 3.7 bpw
        if (est_target_bpw >= 3.7) return 3.0;
        return 2.0;
    };

    std::vector<MckpItem> items;
    std::unordered_set<size_t> visited_idx;

    for (size_t i = 0; i < tensors.size(); ++i) {
        if (is_fixed[i] || visited_idx.count(i)) continue;

        MckpItem item;
        item.tensor_indices.push_back(i);
        visited_idx.insert(i);

        auto pit = paired_partner.find(i);
        if (pit != paired_partner.end() && !is_fixed[pit->second] && !visited_idx.count(pit->second)) {
            item.tensor_indices.push_back(pit->second);
            visited_idx.insert(pit->second);
        }

        double floor_bpw = 2.0;
        for (size_t idx : item.tensor_indices) {
            floor_bpw = std::max(floor_bpw, min_bpw_floor_for(tensors[idx]));
        }

        std::vector<MckpChoice> raw_choices;
        for (ggml_type req : base_ladder) {
            if (amp_format_eff_bpw(req) + 1e-6 < floor_bpw) continue;
            MckpChoice ch;
            bool ok_ch = true;
            double bpw_num = 0.0, bpw_den = 0.0;
            for (size_t idx : item.tensor_indices) {
                const auto & ti = tensors[idx];
                const int64_t K = ti.ne[0], M = std::max<int64_t>(1, ti.ne[1]), E = std::max<int64_t>(1, ti.ne[2]);
                ggml_type resolved = amp_resolve_compatible_type(req, K, M, E, ti.src_type);
                const size_t nb = amp_exact_tensor_nbytes(resolved, K, M, E);
                if (nb == 0) { ok_ch = false; break; }
                const double b = amp_format_eff_bpw(resolved);
                ch.types.push_back(resolved);
                ch.bytes += align32((uint64_t) nb);
                ch.kld   += tensor_sensitivity_at_bpw(ti, b);
                const double pcnt = (double) K * (double) M * (double) E;
                bpw_num += b * pcnt;
                bpw_den += pcnt;
            }
            if (!ok_ch) continue;
            ch.bpw = (bpw_den > 0.0) ? (bpw_num / bpw_den) : amp_format_eff_bpw(req);
            raw_choices.push_back(std::move(ch));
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

    // Compute min and max feasible bytes across all MCKP items.
    uint64_t min_bytes = 0, max_bytes = 0;
    for (const auto & it : items) {
        min_bytes += it.choices.front().bytes;
        max_bytes += it.choices.back().bytes;
    }

    // Major #6: If an explicit VRAM/byte budget is strictly below the minimum guarded size, abort with exact MiB shortfall!
    if (explicit_byte_budget && alloc_budget < min_bytes) {
        const uint64_t shortfall = min_bytes - alloc_budget;
        res.error_msg = "infeasible --target-vram / byte budget: minimum guarded quantization requires " +
                        fmt_mib(fixed_bytes + min_bytes) + " > budget " + fmt_mib(total_budget) +
                        " (shortfall " + fmt_mib(shortfall) + "; reduce --ctx or increase --target-vram)";
        return res;
    }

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
        alloc_used += ch.bytes;
        est_kld    += ch.kld;
        for (size_t k = 0; k < it.tensor_indices.size(); ++k) {
            const auto & ti = tensors[it.tensor_indices[k]];
            const ggml_type dt = ch.types[k];
            res.target_types[ti.name] = dt;
            res.format_counts[ggml_type_name(dt)] += 1u;
        }
    }

    res.ok            = true;
    res.fixed_bytes   = fixed_bytes;
    res.alloc_bytes   = alloc_used;
    res.total_bytes   = fixed_bytes + alloc_used;
    res.budget_bytes  = total_budget;
    res.effective_bpw = (alloc_param_count > 0.0) ? (8.0 * (double) alloc_used / alloc_param_count) : 0.0;
    res.est_total_kld = est_kld;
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
        std::string               * err_out) {
    auto fail = [&](const std::string & msg) {
        if (err_out) *err_out = msg;
        return false;
    };
    if (n_expert < 2 || n_expert > 32767) {
        return fail("n_expert must be in [2, 32767] for 2-bucket u16 split");
    }
    if (!std::isfinite(hot_frac) || hot_frac <= 0.0 || hot_frac >= 1.0) {
        return fail("hot_frac must be strictly inside (0, 1)");
    }
    int64_t n_hot = (int64_t) std::llround(hot_frac * (double) n_expert);
    n_hot = std::max<int64_t>(1, std::min<int64_t>(n_expert - 1, n_hot));
    const int64_t n_cold = n_expert - n_hot;

    std::vector<int64_t> order((size_t) n_expert);
    for (int64_t e = 0; e < n_expert; ++e) order[(size_t) e] = e;

    const bool has_scores = (int64_t) expert_scores.size() == n_expert;
    if (has_scores) {
        std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
            const double sa = std::isfinite(expert_scores[(size_t) a]) ? expert_scores[(size_t) a] : -1e30;
            const double sb = std::isfinite(expert_scores[(size_t) b]) ? expert_scores[(size_t) b] : -1e30;
            if (sa != sb) return sa > sb;
            return a < b;
        });
    }

    std::vector<uint8_t> is_hot((size_t) n_expert, 0u);
    for (int64_t i = 0; i < n_hot; ++i) {
        is_hot[(size_t) order[(size_t) i]] = 1u;
    }

    out_plan = {};
    out_plan.layer_idx = layer_idx;
    out_plan.n_expert  = n_expert;
    out_plan.n_hot     = n_hot;
    out_plan.n_cold    = n_cold;
    out_plan.t_hot     = t_hot;
    out_plan.t_cold    = t_cold;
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
