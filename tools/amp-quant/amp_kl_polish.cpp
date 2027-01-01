#include "amp_kl_polish.h"
#include "amp_cal_engine.h"
#include "amp_default_calib.h"
#include "amp_graph_inspect.h"
#include "amp_polish_elem_cuda.h"
#include "amp_portability.h"
#include "amp_tmask.h"
#include "amp_yaqa.h"
#include "kld-topk.h"

#ifdef GGML_USE_CUDA
#include <cuda_runtime.h>
#endif

#include "ai4_v3_encode.h"
#include "common.h"
#include "ggml-ai4-decode.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-s4g64-impl.h"
#include "ggml-ait5v.h"
#include "ggml-aitvl.h"
#include "ggml-s4g64-impl.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <fstream>
#include <limits>
#include <numeric>
#include <map>
#include <random>
#include <cstdlib>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace amp {

#ifdef GGML_USE_CUDA
bool amp_yaqa_cuda_eval_loss_batch(
        const float * const * logit_ptrs_host,
        const AmpReverseTape::CudaLogitTargets & loss_targets,
        std::vector<double> & out_loss);
#endif

// =================================================================================================
// 1. In-Place Zero-Byte-Overhead FP16 Slab Row-Scale Patcher for AITk / AIF25_V3 / AI65NL
// =================================================================================================

uint16_t amp_polish_scale_fp16_u16(uint16_t h_raw, float mul) {
    const float v = ggml_fp16_to_fp32(h_raw);
    if (!std::isfinite(v) || v == 0.0f) return h_raw;
    float nv = v * mul;
    if (!std::isfinite(nv)) nv = v;
    nv = std::clamp(nv, -65504.0f, 65504.0f);
    uint16_t out = ggml_fp32_to_fp16(nv);
    if ((out & 0x7FFFu) >= 0x7C00u) out = (uint16_t) ((out & 0x8000u) | 0x7BFFu);
    return out;
}

static inline uint16_t scale_fp16_u16(uint16_t h_raw, float mul) {
    return amp_polish_scale_fp16_u16(h_raw, mul);
}

double amp_fp16_rel_ulp(uint16_t h_raw) {
    const uint16_t abs_h = (uint16_t) (h_raw & 0x7FFFu);
    if (abs_h == 0u || abs_h >= 0x7C00u) return 0.0;
    const uint16_t exp_bits = (uint16_t) ((abs_h >> 10) & 0x1Fu);
    const uint16_t mant     = (uint16_t) (abs_h & 0x03FFu);
    if (exp_bits == 0u) {
        return 1.0 / (double) mant;
    }
    return 1.0 / (1024.0 + (double) mant);
}

double amp_fp16_min_flip_delta(uint16_t h_raw, int sign) {
    const uint16_t abs_h = (uint16_t) (h_raw & 0x7FFFu);
    if (abs_h == 0u || abs_h >= 0x7C00u || (sign != 1 && sign != -1)) return 0.0;
    const double sgn = (double) sign;
    const double rel = amp_fp16_rel_ulp(h_raw);
    if (rel <= 0.0) return 0.0;
    double hi = std::max(rel * 2.0, 1e-4);
    if (amp_polish_scale_fp16_u16(h_raw, (float) std::exp(sgn * hi)) == h_raw) {
        hi = 0.25;
        if (amp_polish_scale_fp16_u16(h_raw, (float) std::exp(sgn * hi)) == h_raw) {
            return 0.0;
        }
    }
    double lo = 0.0;
    for (int it = 0; it < 48; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (amp_polish_scale_fp16_u16(h_raw, (float) std::exp(sgn * mid)) != h_raw) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    return hi;
}

double amp_polish_ulp_step_multiplier(
        const std::vector<double> & row_abs_steps,
        const std::vector<double> & row_rel_ulps,
        double max_mult) {
    if (row_abs_steps.empty() || row_abs_steps.size() != row_rel_ulps.size() || max_mult <= 1.0) {
        return 1.0;
    }
    std::vector<double> ratios;
    ratios.reserve(row_abs_steps.size());
    for (size_t i = 0; i < row_abs_steps.size(); ++i) {
        const double st  = row_abs_steps[i];
        const double ulp = row_rel_ulps[i];
        if (std::isfinite(st) && std::isfinite(ulp) && st > 0.0 && ulp > 0.0) {
            ratios.push_back(st / ulp);
        }
    }
    if (ratios.empty()) return 1.0;
    const size_t mid = (ratios.size() - 1u) / 2u;
    std::nth_element(ratios.begin(), ratios.begin() + (ptrdiff_t) mid, ratios.end());
    const double med_ratio = ratios[mid];
    if (!(med_ratio > 0.0) || med_ratio >= 1.0) return 1.0;
    return std::min(max_mult, 1.0 / med_ratio);
}

AmpPairedValDecision amp_polish_paired_val_compare(
        const std::vector<double> & cand_seq_loss,
        const std::vector<double> & best_seq_loss,
        double se_mult,
        const std::vector<size_t> & cand_seq_counts,
        const std::vector<size_t> & best_seq_counts) {
    AmpPairedValDecision d;
    if (cand_seq_loss.empty() || cand_seq_loss.size() != best_seq_loss.size()) {
        return d;
    }
    const size_t n = cand_seq_loss.size();
    const bool use_counts = !cand_seq_counts.empty() || !best_seq_counts.empty();
    if (use_counts && (cand_seq_counts.size() != n || best_seq_counts.size() != n)) {
        d.reject = true;
        return d;
    }

    std::vector<double> active_w;
    std::vector<double> active_d;
    active_w.reserve(n);
    active_d.reserve(n);
    double w_sum = 0.0;
    double wd_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const size_t wc = use_counts ? cand_seq_counts[i] : 1u;
        const size_t wb = use_counts ? best_seq_counts[i] : 1u;
        if (wc == 0u && wb == 0u) continue;
        if (wc != wb) {
            d.reject = true;
            return d;
        }
        if (!std::isfinite(cand_seq_loss[i]) || !std::isfinite(best_seq_loss[i])) {
            d.reject = true;
            return d;
        }
        const double wi = (double) wc;
        const double di = cand_seq_loss[i] - best_seq_loss[i];
        active_w.push_back(wi);
        active_d.push_back(di);
        w_sum  += wi;
        wd_sum += wi * di;
    }

    const size_t na = active_d.size();
    d.n_pairs = (int32_t) na;
    if (na == 0u || !(w_sum > 0.0)) {
        d.neutral = true;
        return d;
    }
    d.mean_diff = wd_sum / w_sum;
    if (d.mean_diff < 0.0) {
        d.accept = true;
        return d;
    }
    if (na < 2u) {
        d.reject  = (d.mean_diff > 0.0);
        d.neutral = (d.mean_diff == 0.0);
        return d;
    }
    // Ratio-estimator / weighted paired SE: reduces identically to sqrt(s^2/n) for equal weights.
    double var_num = 0.0;
    for (size_t i = 0; i < na; ++i) {
        const double centered = active_d[i] - d.mean_diff;
        const double t = active_w[i] * centered;
        var_num += t * t;
    }
    const double scale = (double) na / (double) (na - 1u);
    d.paired_se = std::sqrt(std::max(0.0, scale * var_num)) / w_sum;
    const double thresh = std::max(0.0, se_mult) * d.paired_se;
    if (d.mean_diff > thresh) {
        d.reject = true;
    } else {
        d.neutral = true;
    }
    return d;
}

static inline uint32_t scale_fp32_bits(uint32_t f_raw, float mul) {
    float v;
    std::memcpy(&v, &f_raw, sizeof(v));
    if (!std::isfinite(v) || v == 0.0f) return f_raw;
    float nv = v * mul;
    if (!std::isfinite(nv)) nv = v;
    uint32_t out;
    std::memcpy(&out, &nv, sizeof(out));
    return out;
}

static bool polish_is_row_scale_type(ggml_type type) {
    return ai4_v3_is_slab16_decode_type(type) || type == GGML_TYPE_S4G64 || ggml_is_aitvl(type);
}

struct V3ScaleLayout {
    int64_t n_slabs  = 0;
    int64_t n_sp     = 0;
    size_t  slab_b   = 0;
    size_t  blk_b    = 0;
    size_t  tail_off = 0; // byte offset inside slab for Vernier tail scale arrays (hdr_kind 3/4/5)
    int     hdr_kind = 0; // 0=standard 32B d[16], 1=AI65NL 1664/0, 2=AI8H 64B uint32 ds[16], 3=AITVL f16 d[16], 4=AIT25V f16 d[16][n_seg], 5=AIT35V f32 d[16]
    bool    valid    = false;
};

static V3ScaleLayout compute_v3_scale_layout(ggml_type type, int64_t M, int64_t K, int64_t E = 1) {
    V3ScaleLayout lay;
    if (!polish_is_row_scale_type(type) || M <= 0 || K <= 0 || E <= 0 || (M % 16) != 0) return lay;
    if (M > INT64_MAX / E || (uint64_t) K > SIZE_MAX / 32) return lay;
    lay.slab_b = (type == GGML_TYPE_S4G64) ? s4g64_slab_nbytes(K)
               : ggml_is_aitvl(type)       ? ggml_aitvl_slab_nbytes(type, K)
               :                             ggml_ai4_slab_nbytes(type, K);
    if (lay.slab_b == 0) return lay;
    if (M / 16 > INT64_MAX / E) return lay;
    lay.n_slabs = E * (M / 16);
    if ((size_t) lay.n_slabs > SIZE_MAX / lay.slab_b) return lay;
    if (ggml_is_aitvl(type)) {
        if ((K % 256) != 0) return lay;
        if (type == GGML_TYPE_AIT175V) {
            lay.tail_off = (size_t) (K / 256) * AIT175V_BLOCK_BYTES + AITVL_SLAB_ROWS * 4u;
            lay.n_sp     = 1;
            lay.hdr_kind = 3;
            lay.valid    = (lay.tail_off + AITVL_SLAB_ROWS * 2u == lay.slab_b);
        } else if (type == GGML_TYPE_AIT2V) {
            lay.tail_off = (size_t) AITVL_SLAB_ROWS * (size_t) (K / 4) + AITVL_SLAB_ROWS * 4u;
            lay.n_sp     = 1;
            lay.hdr_kind = 3;
            lay.valid    = (lay.tail_off + AITVL_SLAB_ROWS * 2u == lay.slab_b);
        } else if (type == GGML_TYPE_AIT25V) {
            const int R = ggml_aitvl_ring_k(K);
            const int n_seg = ggml_ait25v_n_seg(K);
            lay.tail_off = (size_t) (K / R) * (size_t) ((R / 256) * 1280);
            lay.n_sp     = n_seg;
            lay.hdr_kind = 4;
            lay.valid    = (lay.tail_off + (size_t) AITVL_SLAB_ROWS * (size_t) n_seg * 2u == lay.slab_b);
        } else if (type == GGML_TYPE_AIT3V || type == GGML_TYPE_AIT3V2) {
            const int R = ggml_aitvl_ring_k(K);
            lay.tail_off = (size_t) (K / R) * (size_t) ((R / 256) * 1536);
            lay.n_sp     = 1;
            lay.hdr_kind = 3;
            lay.valid    = (lay.tail_off + AITVL_SLAB_ROWS * 2u == lay.slab_b);
        } else if (type == GGML_TYPE_AIT35V || type == GGML_TYPE_AIT35V2) {
            const int R = ggml_aitvl_ring_k(K);
            lay.tail_off = (size_t) (K / R) * (size_t) ((R / 256) * 1792);
            lay.n_sp     = 1;
            lay.hdr_kind = 5;
            lay.valid    = (lay.tail_off + AITVL_SLAB_ROWS * 4u == lay.slab_b);
        } else if (type == GGML_TYPE_AIT25V2) {
            const int R = ggml_aitvl_ring_k(K);
            lay.tail_off = (size_t) (K / R) * (size_t) ((R / 256) * 1280);
            lay.n_sp     = 1;
            lay.hdr_kind = 5;
            lay.valid    = (lay.tail_off + AITVL_SLAB_ROWS * 4u == lay.slab_b);
        }
        return lay;
    }
    if (type == GGML_TYPE_S4G64) {
        if (K % S4G64_SPAN != 0) return lay;
        lay.n_sp  = K / S4G64_SPAN;
        lay.blk_b = S4G64_UNIT_BYTES;
        lay.valid = (size_t) lay.n_sp * lay.blk_b == lay.slab_b;
        return lay;
    }
    if (ggml_is_aitv(type)) {
        if ((K % AIT5V_BLOCK_K) != 0) return lay;
        lay.n_sp     = K / AIT5V_BLOCK_K;
        lay.blk_b    = ggml_is_ait4v(type) ? AIT4V_BLOCK_BYTES : AIT5V_BLOCK_BYTES;
        lay.hdr_kind = 0;
        if ((size_t) lay.n_sp * lay.blk_b != lay.slab_b) return lay;
        lay.valid    = true;
        return lay;
    }
    if (ai4_v3_is_aitk_decode_type(type)) {
        const int kbits = ggml_ai4_rate(type);
        const int units = (ggml_ai4v2_chunks(type) > 0) ? ggml_ai4v2_chunks(type) : 1;
        const int span  = units * 128;
        if (span <= 0 || (K % span) != 0) return lay;
        lay.n_sp  = K / span;
        lay.blk_b = (size_t) (32 + units * 16 * 16 * kbits);
        if ((size_t) lay.n_sp * lay.blk_b != lay.slab_b) return lay;
        lay.valid = true;
        return lay;
    }
    if (ggml_is_aif25_v3(type)) {
        const int span = ggml_aif25_v3_span(type);
        if (span <= 0 || (K % span) != 0) return lay;
        lay.n_sp  = K / span;
        lay.blk_b = (span == 256) ? 1312u : 672u;
        if ((size_t) lay.n_sp * lay.blk_b != lay.slab_b) return lay;
        lay.valid = true;
        return lay;
    }
    if (ggml_is_aif35_v3(type)) {
        const int span = ggml_aif35_v3_span(type);
        if (span <= 0 || (K % span) != 0) return lay;
        lay.n_sp  = K / span;
        lay.blk_b = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
        if ((size_t) lay.n_sp * lay.blk_b != lay.slab_b) return lay;
        lay.valid = true;
        return lay;
    }
    if (type == GGML_TYPE_AI65NL) {
        if ((K % 128) != 0) return lay;
        lay.n_sp     = K / 128;
        lay.blk_b    = 1696u;
        lay.hdr_kind = 1;
        if ((size_t) lay.n_sp * lay.blk_b != lay.slab_b) return lay;
        lay.valid    = true;
        return lay;
    }
    if (type == GGML_TYPE_AI8H) {
        if ((K % 128) != 0) return lay;
        lay.n_sp     = K / 128;
        lay.blk_b    = 2112u;
        lay.hdr_kind = 2;
        if ((size_t) lay.n_sp * lay.blk_b != lay.slab_b) return lay;
        lay.valid    = true;
        return lay;
    }
    return lay;
}

static inline size_t v3_scale_header_offset(const V3ScaleLayout & lay, int64_t g, int64_t sp) {
    if (lay.hdr_kind >= 3) {
        return (size_t) g * lay.slab_b + lay.tail_off;
    }
    const size_t d_off = (lay.hdr_kind == 1 && ((sp & 1) == 0)) ? 1664u : 0u;
    return (size_t) g * lay.slab_b + (size_t) sp * lay.blk_b + d_off;
}

// =================================================================================================
// 1b. S11 Outer-Loop Helpers: Eval Batching, GPU FP32->FP16 Cast, Trial Hash Reuse, Scale Patching
// =================================================================================================

int32_t amp_polish_eval_batch_size() {
    const char * env = std::getenv("AMP_POLISH_EVAL_BATCH");
    if (!env || !env[0]) return 4;
    char * end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0') return 4;
    return (int32_t) std::clamp<long>(v, 1, 8);
}

int32_t amp_polish_student_batch_env() {
    const char * env = std::getenv("AMP_POLISH_STUDENT_BATCH");
    if (!env || !env[0]) return 0; // auto from VRAM
    char * end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0') return 0;
    return (int32_t) std::clamp<long>(v, 1, 8);
}

static int32_t compute_safe_eval_batch(int32_t req_batch, int32_t seq_len, int32_t n_vocab, bool cpu_only);

static int32_t compute_safe_student_batch(
        int32_t req_env,
        const llama_model * smodel,
        int32_t max_ctx,
        int32_t seq_len,
        int32_t n_vocab,
        bool cpu_only,
        bool fd_mode) {
    if (fd_mode || cpu_only || !smodel || seq_len <= 0 || n_vocab <= 0) return 1;
    if (req_env == 1) return 1; // explicit kill switch
    int32_t want = req_env;
    size_t free_b = 0, total_b = 0;
    bool have_vram = false;
#ifdef GGML_USE_CUDA
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
        have_vram = true;
    }
#endif
    if (want == 0) {
        if (!have_vram) return 1;
        // Conservative auto defaults: 4 on 80 GiB A100-class cards when headroom is ample, 2 on 24 GiB cards if activations fit.
        want = (free_b >= (48ULL << 30)) ? 4 : 2;
    }
    want = compute_safe_eval_batch(want, seq_len, n_vocab, cpu_only);
    if (have_vram && want > 1) {
        int dev_count = 1;
#ifdef GGML_USE_CUDA
        if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 1) {
            int cur_dev = 0;
            (void) cudaGetDevice(&cur_dev);
            size_t min_free = free_b;
            size_t min_total = total_b;
            for (int d = 0; d < dev_count; ++d) {
                if (cudaSetDevice(d) == cudaSuccess) {
                    size_t df = 0, dt = 0;
                    if (cudaMemGetInfo(&df, &dt) == cudaSuccess && dt > 0) {
                        min_free = std::min(min_free, df);
                        min_total = std::min(min_total, dt);
                    }
                }
            }
            (void) cudaSetDevice(cur_dev);
            free_b = min_free;
            total_b = min_total;
        }
#endif
        const uint64_t n_embd   = (uint64_t) std::max<int32_t>(1, llama_model_n_embd(smodel));
        const uint64_t n_layer  = (uint64_t) std::max<int32_t>(1, llama_model_n_layer(smodel));
        const uint64_t n_head   = (uint64_t) std::max<int32_t>(1, llama_model_n_head(smodel));
        const uint64_t n_kv     = (uint64_t) std::max<int32_t>(1, llama_model_n_head_kv(smodel));
        const uint64_t head_dim = std::max<uint64_t>(1, n_embd / n_head);
        const uint64_t kv_width = n_kv * head_dim;
        // Conservative per-sequence estimate: residual + attention + FFN/MoE proxy (~4x n_embd) + logits + real KV width (F32 K+V).
        const uint64_t per_seq_act    = (uint64_t) seq_len * (n_embd * 16ULL + kv_width * 8ULL + n_embd * 4ULL * 4ULL) * n_layer;
        const uint64_t per_seq_logits = (uint64_t) seq_len * (uint64_t) n_vocab * sizeof(float);
        const uint64_t per_seq_kv     = (uint64_t) std::max<int32_t>(max_ctx, seq_len) * kv_width * 2ULL * sizeof(float) * n_layer;
        const uint64_t per_seq_total  = per_seq_act + per_seq_logits + per_seq_kv;
        const uint64_t reserve        = std::min<uint64_t>(3ULL << 30, total_b / 6u);
        const uint64_t avail          = (free_b > reserve) ? (free_b - reserve) : 0ULL;
        const int32_t by_vram = (per_seq_total > 0) ? (int32_t) (avail / per_seq_total) : 1;
        want = std::max<int32_t>(1, std::min<int32_t>(want, by_vram));
    }
    return want;
}

bool amp_polish_trial_reuse_enabled() {
    const char * env = std::getenv("AMP_POLISH_TRIAL_REUSE");
    if (!env || !env[0]) return true;
    return std::strcmp(env, "0") != 0;
}

std::vector<std::vector<size_t>> amp_polish_bucket_eval_seqs(
        const std::vector<std::pair<int32_t, int32_t>> & shapes,
        int32_t max_batch) {
    std::vector<std::vector<size_t>> buckets;
    if (shapes.empty()) return buckets;
    if (max_batch <= 1) {
        buckets.reserve(shapes.size());
        for (size_t i = 0; i < shapes.size(); ++i) {
            buckets.push_back({ i });
        }
        return buckets;
    }
    // Preserve first-seen shape order and ascending sequence indices within each (T, pre) group.
    std::vector<std::pair<int32_t, int32_t>> order;
    std::map<std::pair<int32_t, int32_t>, std::vector<size_t>> grouped;
    for (size_t i = 0; i < shapes.size(); ++i) {
        auto it = grouped.find(shapes[i]);
        if (it == grouped.end()) {
            order.push_back(shapes[i]);
            it = grouped.emplace(shapes[i], std::vector<size_t>{}).first;
        }
        it->second.push_back(i);
    }
    const size_t cap = (size_t) max_batch;
    for (const auto & key : order) {
        const auto & idxs = grouped.at(key);
        for (size_t off = 0; off < idxs.size(); off += cap) {
            const size_t end = std::min(idxs.size(), off + cap);
            buckets.emplace_back(idxs.begin() + (ptrdiff_t) off, idxs.begin() + (ptrdiff_t) end);
        }
    }
    return buckets;
}

static int32_t compute_safe_eval_batch(int32_t req_batch, int32_t seq_len, int32_t n_vocab, bool cpu_only) {
    if (req_batch <= 1 || seq_len <= 0 || n_vocab <= 0) return 1;
    // Cap logits buffer (n_batch * n_vocab * 4) at 2 GiB (or 1 GiB on GPU) to avoid huge-vocab OOM.
    const uint64_t logits_budget = cpu_only ? (2ULL << 30) : (1ULL << 30);
    const uint64_t per_seq_bytes = (uint64_t) seq_len * (uint64_t) n_vocab * sizeof(float);
    if (per_seq_bytes == 0) return 1;
    const int32_t by_logits = (int32_t) std::max<uint64_t>(1u, logits_budget / per_seq_bytes);
    return std::max<int32_t>(1, std::min<int32_t>(req_batch, by_logits));
}

static int32_t effective_ctx_eval_batch(llama_context * ctx, int32_t cap, int32_t T, int32_t pre) {
    if (!ctx || cap <= 1 || T <= 0 || pre < 0) return 1;
    const int32_t by_ctx = std::max<int32_t>(1, (int32_t) llama_n_ctx(ctx) / std::max<int32_t>(1, pre + T));
    const int32_t by_ub  = std::max<int32_t>(1, (int32_t) llama_n_ubatch(ctx) / std::max<int32_t>(1, T));
    const int32_t by_seq = std::max<int32_t>(1, (int32_t) llama_n_seq_max(ctx));
    return std::max<int32_t>(1, std::min({ cap, by_ctx, by_ub, by_seq }));
}

static bool prefill_prefix_batch(
        llama_context * ctx,
        common_batch & batch,
        const std::vector<const std::vector<llama_token> *> & prefixes,
        int32_t n_ubatch) {
    if (prefixes.empty()) return true;
    const int32_t B = (int32_t) prefixes.size();
    const int32_t n_pre = (int32_t) prefixes[0]->size();
    if (n_pre <= 0) return true;
    for (int32_t bi = 1; bi < B; ++bi) {
        if ((int32_t) prefixes[(size_t) bi]->size() != n_pre) return false;
    }
    const int32_t max_chunk = std::max<int32_t>(1, n_ubatch / B);
    for (int32_t pos = 0; pos < n_pre; pos += max_chunk) {
        const int32_t cur = std::min<int32_t>(max_chunk, n_pre - pos);
        batch.clear();
        for (int32_t bi = 0; bi < B; ++bi) {
            const auto & p = *prefixes[(size_t) bi];
            for (int32_t k = 0; k < cur; ++k) {
                batch.add(p[(size_t) (pos + k)], pos + k, bi, false);
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) return false;
    }
    return true;
}

static bool decode_eval_batch(
        llama_context * ctx,
        common_batch & batch,
        const std::vector<const std::vector<llama_token> *> & prefixes,
        const std::vector<const std::vector<llama_token> *> & toks_list,
        int32_t T) {
    if (toks_list.empty() || toks_list.size() != prefixes.size() || T <= 0) return false;
    const int32_t B = (int32_t) toks_list.size();
    const int32_t n_pre = (int32_t) prefixes[0]->size();
    const int32_t n_ub = std::max<int32_t>(1, (int32_t) llama_n_ubatch(ctx));
    if (B * T > n_ub) return false;
    for (int32_t bi = 0; bi < B; ++bi) {
        if ((int32_t) prefixes[(size_t) bi]->size() != n_pre) return false;
        if ((int32_t) toks_list[(size_t) bi]->size() != T) return false;
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    if (n_pre > 0 && !prefill_prefix_batch(ctx, batch, prefixes, n_ub)) return false;
    batch.clear();
    for (int32_t bi = 0; bi < B; ++bi) {
        const auto & tk = *toks_list[(size_t) bi];
        for (int32_t k = 0; k < T; ++k) {
            batch.add(tk[(size_t) k], n_pre + k, bi, true);
        }
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

static void f32_to_f16_rows_cpu(const float * src, uint16_t * dst, int64_t n_rows, int64_t n_cols, int32_t n_threads = 0) {
    const int32_t hw = (n_threads > 0) ? n_threads : std::max<int32_t>(1, (int32_t) std::thread::hardware_concurrency() / 2);
    const int32_t use_t = (n_rows >= 4 && n_cols >= 4096) ? std::min<int32_t>(hw, (int32_t) n_rows) : 1;
    auto run_range = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            ggml_fp32_to_fp16_row(
                src + (size_t) r * (size_t) n_cols,
                reinterpret_cast<ggml_fp16_t *>(dst + (size_t) r * (size_t) n_cols),
                n_cols);
        }
    };
    if (use_t <= 1) {
        run_range(0, n_rows);
    } else {
        std::vector<std::thread> workers;
        workers.reserve((size_t) use_t);
        for (int32_t tid = 0; tid < use_t; ++tid) {
            const int64_t r0 = (n_rows * tid) / use_t;
            const int64_t r1 = (n_rows * (tid + 1)) / use_t;
            workers.emplace_back(run_range, r0, r1);
        }
        for (auto & th : workers) th.join();
    }
}

class AmpGpuF32ToF16Caster {
public:
    AmpGpuF32ToF16Caster() = default;
    ~AmpGpuF32ToF16Caster() { release(); }
    AmpGpuF32ToF16Caster(const AmpGpuF32ToF16Caster &) = delete;
    AmpGpuF32ToF16Caster & operator=(const AmpGpuF32ToF16Caster &) = delete;

    void release() {
        if (buf_)     { ggml_backend_buffer_free(buf_); buf_ = nullptr; }
        if (ctx_)     { ggml_free(ctx_); ctx_ = nullptr; }
        if (backend_) { ggml_backend_free(backend_); backend_ = nullptr; }
        t_src_ = nullptr;
        t_dst_ = nullptr;
        gf_    = nullptr;
        cur_rows_ = 0;
        cur_cols_ = 0;
        gpu_unavailable_ = false;
    }

    bool convert(const float * src, uint16_t * dst, int64_t n_rows, int64_t n_cols, bool use_gpu, bool * used_gpu_out = nullptr) {
        if (used_gpu_out) *used_gpu_out = false;
        if (!src || !dst || n_rows <= 0 || n_cols <= 0) return false;
#ifdef GGML_USE_CUDA
        if (use_gpu && !gpu_unavailable_ && ensure_graph(n_rows, n_cols)) {
            const size_t n_elem = (size_t) n_rows * (size_t) n_cols;
            ggml_backend_tensor_set(t_src_, src, 0, n_elem * sizeof(float));
            if (ggml_backend_graph_compute(backend_, gf_) == GGML_STATUS_SUCCESS) {
                ggml_backend_tensor_get(t_dst_, dst, 0, n_elem * sizeof(uint16_t));
                if (used_gpu_out) *used_gpu_out = true;
                return true;
            }
        }
#else
        (void) use_gpu;
#endif
        f32_to_f16_rows_cpu(src, dst, n_rows, n_cols);
        return true;
    }

private:
    bool ensure_graph(int64_t n_rows, int64_t n_cols) {
        if (backend_ && gf_ && t_src_ && t_dst_ && cur_rows_ == n_rows && cur_cols_ == n_cols) {
            return true;
        }
        if (!backend_) {
            ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (!dev) {
                gpu_unavailable_ = true;
                return false;
            }
            backend_ = ggml_backend_dev_init(dev, nullptr);
            if (!backend_) {
                gpu_unavailable_ = true;
                return false;
            }
        }
        if (buf_) { ggml_backend_buffer_free(buf_); buf_ = nullptr; }
        if (ctx_) { ggml_free(ctx_); ctx_ = nullptr; }
        t_src_ = nullptr;
        t_dst_ = nullptr;
        gf_    = nullptr;
        const size_t mem_sz = ggml_tensor_overhead() * 4u + ggml_graph_overhead() + 1024u;
        ggml_init_params ip = { mem_sz, nullptr, /*no_alloc=*/true };
        ctx_ = ggml_init(ip);
        if (!ctx_) {
            gpu_unavailable_ = true;
            return false;
        }
        t_src_ = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, n_cols, n_rows);
        t_dst_ = ggml_cast(ctx_, t_src_, GGML_TYPE_F16);
        gf_    = ggml_new_graph(ctx_);
        ggml_build_forward_expand(gf_, t_dst_);
        buf_ = ggml_backend_alloc_ctx_tensors(ctx_, backend_);
        if (!buf_) {
            ggml_free(ctx_);
            ctx_ = nullptr;
            t_src_ = nullptr;
            t_dst_ = nullptr;
            gf_    = nullptr;
            gpu_unavailable_ = true;
            return false;
        }
        cur_rows_ = n_rows;
        cur_cols_ = n_cols;
        return true;
    }

    ggml_backend_t        backend_  = nullptr;
    ggml_backend_buffer_t buf_      = nullptr;
    ggml_context *        ctx_      = nullptr;
    ggml_tensor *         t_src_    = nullptr;
    ggml_tensor *         t_dst_    = nullptr;
    ggml_cgraph *         gf_       = nullptr;
    int64_t               cur_rows_ = 0;
    int64_t               cur_cols_ = 0;
    bool                  gpu_unavailable_ = false;
};

bool amp_polish_f32_to_f16_rows(
        const float * src,
        uint16_t * dst,
        int64_t n_rows,
        int64_t n_cols,
        bool use_gpu,
        bool * used_gpu_out) {
    AmpGpuF32ToF16Caster caster;
    return caster.convert(src, dst, n_rows, n_cols, use_gpu, used_gpu_out);
}

static inline uint64_t s11_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

AmpTrialHashBuilder::AmpTrialHashBuilder()
    : h0_(0x243F6A8885A308D3ULL), h1_(0x13198A2E03707344ULL), len_(0) {}

void AmpTrialHashBuilder::feed_bytes(const void * data, size_t nbytes) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(data);
    size_t i = 0;
    while (i + 8 <= nbytes) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h0_ = s11_splitmix64(h0_ ^ w);
        h1_ = s11_splitmix64(h1_ ^ (w * 0xD6E8FEB86659FD93ULL + 0x9E3779B97F4A7C15ULL));
        i += 8;
    }
    if (i < nbytes) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, nbytes - i);
        h0_ = s11_splitmix64(h0_ ^ tail ^ ((uint64_t) (nbytes - i) << 56));
        h1_ = s11_splitmix64(h1_ ^ (tail * 0xA0761D6478BD642FULL) ^ (uint64_t) (nbytes - i));
    }
    len_ += (uint64_t) nbytes;
}

void AmpTrialHashBuilder::feed_u64(uint64_t v) {
    h0_ = s11_splitmix64(h0_ ^ v);
    h1_ = s11_splitmix64(h1_ ^ (v * 0xD6E8FEB86659FD93ULL + 0x517CC1B727220A95ULL));
    len_ += 8u;
}

void AmpTrialHashBuilder::feed_u32(uint32_t v) {
    feed_u64((uint64_t) v ^ 0x3232323200000000ULL);
}

void AmpTrialHashBuilder::feed_u16(uint16_t v) {
    feed_u64((uint64_t) v ^ 0x1616161600000000ULL);
}

void AmpTrialHashBuilder::feed_string_tag(const std::string & tag) {
    feed_u64((uint64_t) tag.size() ^ 0x5441475F53455031ULL);
    if (!tag.empty()) feed_bytes(tag.data(), tag.size());
}

void AmpTrialHashBuilder::feed_u16_slice(const uint16_t * data, size_t count) {
    feed_u64((uint64_t) count ^ 0x5531365F534C4331ULL);
    if (data && count > 0) feed_bytes(data, count * sizeof(uint16_t));
}

void AmpTrialHashBuilder::feed_u32_slice(const uint32_t * data, size_t count) {
    feed_u64((uint64_t) count ^ 0x5533325F534C4331ULL);
    if (data && count > 0) feed_bytes(data, count * sizeof(uint32_t));
}

void AmpTrialHashBuilder::feed_f32_bits_slice(const float * data, size_t count) {
    feed_u64((uint64_t) count ^ 0x4633325F534C4331ULL);
    if (!data || count == 0) return;
    for (size_t i = 0; i < count; ++i) {
        const float v = (data[i] == 0.0f) ? 0.0f : data[i]; // canonicalize -0.0f -> +0.0f
        uint32_t b = 0;
        std::memcpy(&b, &v, sizeof(b));
        h0_ = s11_splitmix64(h0_ ^ (uint64_t) b);
        h1_ = s11_splitmix64(h1_ ^ ((uint64_t) b * 0xD6E8FEB86659FD93ULL + i));
    }
    len_ += (uint64_t) (count * sizeof(float));
}

AmpTrialParamHash AmpTrialHashBuilder::finish() const {
    return {
        s11_splitmix64(h0_ ^ len_ ^ 0x9E3779B97F4A7C15ULL),
        s11_splitmix64(h1_ ^ (len_ * 0xBF58476D1CE4E5B9ULL) ^ 0x243F6A8885A308D3ULL)
    };
}

AmpTrialEvalCache::AmpTrialEvalCache(bool enabled) : enabled_(enabled) {}

void AmpTrialEvalCache::reset(const AmpTrialParamHash & base_hash, double base_loss) {
    has_base_  = true;
    base_hash_ = base_hash;
    base_loss_ = base_loss;
    entries_.clear();
}

bool AmpTrialEvalCache::lookup(const AmpTrialParamHash & h, double & out_loss, bool & out_is_base) const {
    out_is_base = false;
    if (!enabled_) return false;
    if (has_base_ && h == base_hash_) {
        out_loss    = base_loss_;
        out_is_base = true;
        ++base_hits_;
        return true;
    }
    for (const auto & e : entries_) {
        if (e.first == h) {
            out_loss = e.second;
            ++hits_;
            return true;
        }
    }
    ++misses_;
    return false;
}

void AmpTrialEvalCache::store(const AmpTrialParamHash & h, double loss) {
    if (!enabled_) return;
    if (has_base_ && h == base_hash_) return;
    for (auto & e : entries_) {
        if (e.first == h) {
            e.second = loss;
            return;
        }
    }
    entries_.emplace_back(h, loss);
}

size_t AmpScalePatchBatch::min_offset() const {
    if (spans.empty()) return 0;
    size_t mn = spans[0].offset;
    for (size_t i = 1; i < spans.size(); ++i) mn = std::min(mn, spans[i].offset);
    return mn;
}

size_t AmpScalePatchBatch::max_end() const {
    size_t mx = 0;
    for (const auto & sp : spans) mx = std::max(mx, sp.offset + sp.size);
    return mx;
}

static void append_patch_span(
        AmpScalePatchBatch & out,
        size_t offset,
        const void * data,
        size_t size,
        bool preserve_hi16_u32) {
    if (size == 0) return;
    const uint8_t * raw = reinterpret_cast<const uint8_t *>(data);
    if (!out.spans.empty()) {
        auto & last = out.spans.back();
        if (last.preserve_hi16_u32 == preserve_hi16_u32 && last.offset + last.size == offset) {
            out.bytes.insert(out.bytes.end(), raw, raw + size);
            last.size += size;
            return;
        }
    }
    const size_t pos = out.bytes.size();
    out.bytes.insert(out.bytes.end(), raw, raw + size);
    out.spans.push_back({ offset, size, pos, preserve_hi16_u32 });
}

bool amp_polish_build_scale_patch_batch(
        int hdr_kind,
        int64_t n_slabs,
        int64_t n_sp,
        size_t slab_b,
        size_t blk_b,
        size_t tail_off,
        const uint16_t * d0_u16,
        const uint32_t * d0_f32_bits,
        const float * row_mul,
        AmpScalePatchBatch & out,
        const float * prev_row_mul) {
    out.clear();
    if (n_slabs <= 0 || n_sp <= 0 || !row_mul || hdr_kind < 0 || hdr_kind > 5) return false;
    V3ScaleLayout lay;
    lay.hdr_kind = hdr_kind;
    lay.n_slabs  = n_slabs;
    lay.n_sp     = n_sp;
    lay.slab_b   = slab_b;
    lay.blk_b    = blk_b;
    lay.tail_off = tail_off;
    lay.valid    = true;
    if (hdr_kind == 4) {
        if (!d0_u16) return false;
        const size_t seg_u16 = (size_t) (16 * n_sp);
        std::vector<uint16_t> buf(seg_u16);
        for (int64_t g = 0; g < n_slabs; ++g) {
            const uint16_t * d0 = d0_u16 + (size_t) g * seg_u16;
            bool any_diff = (prev_row_mul == nullptr);
            for (int r = 0; r < 16; ++r) {
                const float rm = row_mul[(size_t) (g * 16 + r)];
                const float pm = prev_row_mul ? prev_row_mul[(size_t) (g * 16 + r)] : rm;
                for (int64_t s = 0; s < n_sp; ++s) {
                    const size_t idx = (size_t) (r * n_sp + s);
                    const uint16_t nv = scale_fp16_u16(d0[idx], rm);
                    buf[idx] = nv;
                    if (!any_diff && nv != scale_fp16_u16(d0[idx], pm)) any_diff = true;
                }
            }
            if (any_diff) {
                append_patch_span(out, v3_scale_header_offset(lay, g, 0), buf.data(), seg_u16 * sizeof(uint16_t), false);
            }
        }
        return true;
    }
    if (hdr_kind == 5) {
        if (!d0_f32_bits) return false;
        uint32_t df[16];
        for (int64_t g = 0; g < n_slabs; ++g) {
            const uint32_t * d0 = d0_f32_bits + (size_t) g * 16u;
            bool any_diff = (prev_row_mul == nullptr);
            for (int r = 0; r < 16; ++r) {
                const float rm = row_mul[(size_t) (g * 16 + r)];
                const uint32_t nv = scale_fp32_bits(d0[r], rm);
                df[r] = nv;
                if (!any_diff && nv != scale_fp32_bits(d0[r], prev_row_mul[(size_t) (g * 16 + r)])) any_diff = true;
            }
            if (any_diff) {
                append_patch_span(out, v3_scale_header_offset(lay, g, 0), df, sizeof(df), false);
            }
        }
        return true;
    }
    if (!d0_u16) return false;
    uint16_t dh[16];
    uint32_t ds[16];
    for (int64_t g = 0; g < n_slabs; ++g) {
        for (int64_t s = 0; s < n_sp; ++s) {
            const uint16_t * d0 = d0_u16 + (size_t) ((g * n_sp + s) * 16);
            bool any_diff = (prev_row_mul == nullptr);
            if (hdr_kind == 2) {
                for (int r = 0; r < 16; ++r) {
                    const float rm = row_mul[(size_t) (g * 16 + r)];
                    const uint16_t nv = scale_fp16_u16(d0[r], rm);
                    ds[r] = (uint32_t) nv;
                    if (!any_diff && nv != scale_fp16_u16(d0[r], prev_row_mul[(size_t) (g * 16 + r)])) any_diff = true;
                }
                if (any_diff) {
                    append_patch_span(out, v3_scale_header_offset(lay, g, s), ds, sizeof(ds), true);
                }
            } else {
                for (int r = 0; r < 16; ++r) {
                    const float rm = row_mul[(size_t) (g * 16 + r)];
                    const uint16_t nv = scale_fp16_u16(d0[r], rm);
                    dh[r] = nv;
                    if (!any_diff && nv != scale_fp16_u16(d0[r], prev_row_mul[(size_t) (g * 16 + r)])) any_diff = true;
                }
                if (any_diff) {
                    append_patch_span(out, v3_scale_header_offset(lay, g, s), dh, sizeof(dh), false);
                }
            }
        }
    }
    return true;
}

bool amp_polish_apply_scale_patch_batch(
        uint8_t * dst_base,
        size_t dst_nbytes,
        const AmpScalePatchBatch & batch,
        size_t base_offset) {
    if (!dst_base) return batch.spans.empty();
    for (const auto & sp : batch.spans) {
        if (sp.offset < base_offset) return false;
        const size_t rel = sp.offset - base_offset;
        if (rel > dst_nbytes || sp.size > dst_nbytes - rel) return false;
        if (sp.data_pos > batch.bytes.size() || sp.size > batch.bytes.size() - sp.data_pos) return false;
        if (sp.preserve_hi16_u32) {
            if ((sp.size % 4u) != 0) return false;
            const size_t n_words = sp.size / 4u;
            for (size_t i = 0; i < n_words; ++i) {
                uint32_t old_w = 0, new_lo = 0;
                std::memcpy(&old_w, dst_base + rel + i * 4u, 4u);
                std::memcpy(&new_lo, batch.bytes.data() + sp.data_pos + i * 4u, 4u);
                const uint32_t merged = (old_w & 0xFFFF0000u) | (new_lo & 0x0000FFFFu);
                std::memcpy(dst_base + rel + i * 4u, &merged, 4u);
            }
        } else {
            std::memcpy(dst_base + rel, batch.bytes.data() + sp.data_pos, sp.size);
        }
    }
    return true;
}
bool amp_scale_v3_tensor_rows_inplace(
        ggml_type type,
        int64_t M,
        int64_t K,
        uint8_t * raw_bytes,
        size_t nbytes,
        const float * row_mul,
        int64_t E) {
    const auto lay = compute_v3_scale_layout(type, M, K, E);
    if (!lay.valid || !raw_bytes || !row_mul || nbytes != (size_t) lay.n_slabs * lay.slab_b) return false;
    if (lay.hdr_kind == 4) {
        // AIT25V: row-major FP16 scales[16][n_seg] at tail_off
        for (int64_t g = 0; g < lay.n_slabs; ++g) {
            uint8_t * hdr = raw_bytes + (size_t) g * lay.slab_b + lay.tail_off;
            for (int r = 0; r < 16; ++r) {
                const float rm = row_mul[g * 16 + r];
                for (int64_t s = 0; s < lay.n_sp; ++s) {
                    uint8_t * ptr = hdr + (size_t) (r * lay.n_sp + s) * 2u;
                    uint16_t d;
                    std::memcpy(&d, ptr, sizeof(d));
                    d = scale_fp16_u16(d, rm);
                    std::memcpy(ptr, &d, sizeof(d));
                }
            }
        }
        return true;
    }
    if (lay.hdr_kind == 5) {
        // AIT35V: FP32 scales[16] at tail_off
        for (int64_t g = 0; g < lay.n_slabs; ++g) {
            uint8_t * hdr = raw_bytes + (size_t) g * lay.slab_b + lay.tail_off;
            for (int r = 0; r < 16; ++r) {
                uint8_t * ptr = hdr + (size_t) r * 4u;
                uint32_t d;
                std::memcpy(&d, ptr, sizeof(d));
                d = scale_fp32_bits(d, row_mul[g * 16 + r]);
                std::memcpy(ptr, &d, sizeof(d));
            }
        }
        return true;
    }
    for (int64_t g = 0; g < lay.n_slabs; ++g) {
        for (int64_t sp = 0; sp < lay.n_sp; ++sp) {
            uint8_t * hdr = raw_bytes + v3_scale_header_offset(lay, g, sp);
            for (int r = 0; r < 16; ++r) {
                uint8_t * ptr = hdr + r * (lay.hdr_kind == 2 ? 4 : 2);
                uint16_t d;
                std::memcpy(&d, ptr, sizeof(d));
                d = scale_fp16_u16(d, row_mul[g * 16 + r]);
                std::memcpy(ptr, &d, sizeof(d));
            }
        }
    }
    return true;
}

// =================================================================================================
// 2. Post-Encode Whole-Model Polishing Objectives (KL, Smooth EAR@N, Sampler-KL, Soft EAR@20+Cutoff)
// =================================================================================================

static const char * polish_loss_name(AmpPolishLoss lt) {
    switch (lt) {
        case AMP_POLISH_KL:           return "kl";
        case AMP_POLISH_EAR100:       return "ear100";
        case AMP_POLISH_EAR50:        return "ear50";
        case AMP_POLISH_SAMPLER_KL:   return "sampler-kl";
        case AMP_POLISH_SOFT_EAR20:   return "soft-ear20";
        case AMP_POLISH_KL_P999:      return "kl-p999";
        case AMP_POLISH_KL_EAR100:    return "kl-ear100";
        case AMP_POLISH_KL_TOPK_MASS: return "kl-mass";
        case AMP_POLISH_SYM_KL:       return "sym-kl";
        default:                      return "kl";
    }
}

AmpTeacherPosCache amp_extract_teacher_pos(const float * logits, int32_t n_vocab, int32_t top_k_cap) {
    AmpTeacherPosCache out;
    if (!logits || n_vocab <= 0) return out;
    const int32_t K = std::min<int32_t>(std::max<int32_t>(1, top_k_cap), n_vocab);
    std::vector<std::pair<float, int32_t>> buf((size_t) n_vocab);
    float mx = -1e30f;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float lv = std::isfinite(logits[v]) ? logits[v] : -1e30f;
        buf[(size_t) v] = { lv, v };
        if (lv > mx) mx = lv;
    }
    // Exact full-vocab partition function so out.probs stores TRUE teacher probabilities (zero sharpening bias!)
    double se_full = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        se_full += std::exp((double) buf[(size_t) v].first - (double) mx);
    }
    const double inv_se_full = 1.0 / std::max(se_full, 1e-30);

    auto top_cmp = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    if (K < n_vocab) {
        std::nth_element(buf.begin(), buf.begin() + K, buf.end(), top_cmp);
    }
    std::sort(buf.begin(), buf.begin() + K, top_cmp);
    buf.resize((size_t) K);

    out.ids.resize((size_t) K);
    out.logits_shifted.resize((size_t) K);
    out.probs.resize((size_t) K);
    double ent = 0.0;
    double top_mass = 0.0;
    for (int32_t i = 0; i < K; ++i) {
        const double shifted = (double) buf[(size_t) i].first - (double) mx;
        const double p = std::exp(shifted) * inv_se_full;
        out.ids[(size_t) i]            = buf[(size_t) i].second;
        out.logits_shifted[(size_t) i] = (float) shifted;
        out.probs[(size_t) i]          = (float) p;
        top_mass += p;
        if (p > 1e-30) ent -= p * std::log(p);
    }
    out.tail_prob = std::max(0.0, 1.0 - top_mass);
    if (out.tail_prob > 1e-30) ent -= out.tail_prob * std::log(out.tail_prob);
    out.entropy = ent;
    return out;
}

namespace {

static constexpr int32_t KL_TOPK      = 256;
static constexpr int32_t KL_P999_TOPK = 1024;
static constexpr double  AMP_REV_KL_P_FLOOR = AmpReverseTape::REV_KL_P_FLOOR;

static inline double softplus_stable(double x) {
    if (x > 30.0) return x;
    if (x < -30.0) return std::exp(x);
    return std::log1p(std::exp(x));
}

static inline double sigmoid_stable(double x) {
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

static kld_topk::sampler_params make_polish_sampler(const AmpKlPolishOptions & opts) {
    kld_topk::sampler_params sp;
    sp.top_k = std::clamp<int>(opts.sampler_top_k, 1, kld_topk::MAX_SAMPLER_K);
    sp.temp  = (opts.sampler_temp > 1e-6) ? opts.sampler_temp : 1.0;
    sp.top_p = std::clamp(opts.sampler_top_p, 1e-4, 1.0);
    sp.min_p = std::clamp(opts.sampler_min_p, 0.0, 1.0);
    return sp;
}

static kld_topk::sampler_dist teacher_sampler_dist(const AmpTeacherPosCache & teacher, const kld_topk::sampler_params & sp) {
    const int n_in = (int) teacher.ids.size();
    std::vector<double> vals((size_t) n_in);
    for (int i = 0; i < n_in; ++i) vals[(size_t) i] = (double) teacher.logits_shifted[(size_t) i];
    return kld_topk::apply_sampler_from_sorted(teacher.ids.data(), vals.data(), n_in, sp);
}

// Unbiased Tail-Lumped KL: KL(p_S U {p_tail} || q_S U {q_tail}).
// Exact zero loss and zero gradient at z_student == z_teacher; zero penalty on relative ordering inside tail!
static double compute_lumped_kl_against_target(
        const float * student_logits,
        int32_t n_vocab,
        double inv_temp,
        const int32_t * target_ids,
        const double * target_probs, // TRUE un-renormalized probs on S (sum <= 1)
        int32_t n_target,
        double p_tail,
        float * grad_z_out,
        double grad_scale = 1.0,
        double rev_w = 0.0) {
    double mx = -1e30;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (!std::isfinite(student_logits[v])) return -1.0;
        const double zv = (double) student_logits[v] * inv_temp;
        if (zv > mx) mx = zv;
    }
    double se = 0.0;
    std::vector<double> q_buf;
    if (grad_z_out) {
        q_buf.resize((size_t) n_vocab);
        for (int32_t v = 0; v < n_vocab; ++v) {
            const double ev = std::exp((double) student_logits[v] * inv_temp - mx);
            q_buf[(size_t) v] = ev;
            se += ev;
        }
        const double inv_se = 1.0 / std::max(se, 1e-30);
        for (int32_t v = 0; v < n_vocab; ++v) q_buf[(size_t) v] *= inv_se;
    } else {
        for (int32_t v = 0; v < n_vocab; ++v) {
            se += std::exp((double) student_logits[v] * inv_temp - mx);
        }
    }
    const double lse = mx + std::log(std::max(se, 1e-30));

    double kl = 0.0;
    double rev = 0.0;
    double q_in_sum = 0.0;
    for (int32_t i = 0; i < n_target; ++i) {
        const int32_t vid = target_ids[i];
        const double pt = target_probs[i];
        const double lp_s = (double) student_logits[vid] * inv_temp - lse;
        const double qs = grad_z_out ? q_buf[(size_t) vid] : std::exp(lp_s);
        q_in_sum += qs;
        if (pt > 1e-30) {
            kl += pt * (std::log(pt) - lp_s);
        }
        if (rev_w > 0.0 && qs > 0.0) rev += qs * (lp_s - std::log(std::max(pt, AMP_REV_KL_P_FLOOR)));
    }
    // Subtraction loses small tails, and the gradient multiplies by p_tail / q_tail.
    double q_tail = 1.0 - q_in_sum;
    if ((p_tail > 1e-15 || rev_w > 0.0) && q_tail < 1e-8) {
        std::vector<uint8_t> active((size_t) n_vocab);
        for (int32_t i = 0; i < n_target; ++i) active[target_ids[i]] = 1;
        q_tail = 0.0;
        for (int32_t v = 0; v < n_vocab; ++v) {
            if (!active[v]) q_tail += grad_z_out ? q_buf[v] : std::exp((double) student_logits[v] * inv_temp - lse);
        }
    }
    q_tail = std::max(1e-300, q_tail);
    if (p_tail > 1e-15) kl += p_tail * std::log(p_tail / q_tail);
    // Reverse KL over the same buckets: dKR/dz_v = q_v * (log(Q_b / P_b) - KR) for the bucket b holding v.
    const double l_tail = std::log(q_tail) - std::log(std::max(p_tail, AMP_REV_KL_P_FLOOR));
    if (rev_w > 0.0) rev += q_tail * l_tail;

    if (grad_z_out) {
        const double gs = grad_scale * inv_temp;
        for (int32_t i = 0; i < n_target; ++i) {
            const int32_t vid = target_ids[i];
            const double qv = q_buf[vid];
            double g = qv - target_probs[i];
            if (rev_w > 0.0) {
                g *= 1.0 - rev_w;
                if (qv > 0.0) g += rev_w * qv * (std::log(qv) - std::log(std::max(target_probs[i], AMP_REV_KL_P_FLOOR)) - rev);
            }
            grad_z_out[vid] += (float) (gs * g);
            q_buf[vid] = 0.0;
        }
        double tail_mul = gs * (1.0 - (p_tail > 1e-15 ? p_tail / q_tail : 0.0));
        if (rev_w > 0.0) tail_mul = (1.0 - rev_w) * tail_mul + gs * rev_w * (l_tail - rev);
        for (int32_t v = 0; v < n_vocab; ++v) grad_z_out[v] += (float) (tail_mul * q_buf[v]);
    }
    return std::max(0.0, rev_w > 0.0 ? (1.0 - rev_w) * kl + rev_w * rev : kl);
}

// Unbiased Tail-Lumped Smooth Charbonnier EAR: 0.5 * (sum_{v in S} (sqrt((q_v - p_v)^2 + eps^2) - eps) + (sqrt((q_tail - p_tail)^2 + eps^2) - eps)).
// Exact zero loss and zero gradient at z_student == z_teacher; bounded TV geometry; zero tail-ordering penalty!
static double compute_lumped_smooth_ear_against_target(
        const float * student_logits,
        int32_t n_vocab,
        double inv_temp,
        const int32_t * target_ids,
        const double * target_probs, // TRUE un-renormalized probs on S (sum <= 1)
        int32_t n_target,
        double p_tail,
        double eps,
        float * grad_z_out,
        double grad_scale = 1.0) {
    double mx = -1e30;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (!std::isfinite(student_logits[v])) return -1.0;
        const double zv = (double) student_logits[v] * inv_temp;
        if (zv > mx) mx = zv;
    }
    std::vector<double> q((size_t) n_vocab);
    double se = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double ev = std::exp((double) student_logits[v] * inv_temp - mx);
        q[(size_t) v] = ev;
        se += ev;
    }
    const double inv_se = 1.0 / std::max(se, 1e-30);
    for (int32_t v = 0; v < n_vocab; ++v) q[(size_t) v] *= inv_se;

    const double eps2 = eps * eps;
    double loss = 0.0;
    double q_in_sum = 0.0;
    double q_dot_g_in = 0.0;
    std::vector<double> g_in((size_t) n_target, 0.0);

    for (int32_t i = 0; i < n_target; ++i) {
        const int32_t vid = target_ids[i];
        const double qv = q[(size_t) vid];
        q_in_sum += qv;
        const double d = qv - target_probs[i];
        const double r = std::sqrt(d * d + eps2);
        loss += 0.5 * (r - eps);
        const double gv = 0.5 * d / r;
        g_in[(size_t) i] = gv;
        q_dot_g_in += qv * gv;
    }

    const double q_tail = std::max(0.0, 1.0 - q_in_sum);
    const double d_tail = q_tail - p_tail;
    const double r_tail = std::sqrt(d_tail * d_tail + eps2);
    loss += 0.5 * (r_tail - eps);
    const double g_tail = 0.5 * d_tail / r_tail;

    if (grad_z_out) {
        const double gs = grad_scale * inv_temp;
        const double c = q_dot_g_in + q_tail * g_tail;
        const double tail_coeff = gs * (g_tail - c);
        for (int32_t v = 0; v < n_vocab; ++v) {
            grad_z_out[v] += (float) (tail_coeff * q[(size_t) v]);
        }
        // Correct active set S: replace (g_tail - c) with (g_in[i] - c) -> add gs * (g_in[i] - g_tail) * q_v
        for (int32_t i = 0; i < n_target; ++i) {
            const int32_t vid = target_ids[i];
            grad_z_out[vid] += (float) (gs * (g_in[(size_t) i] - g_tail) * q[(size_t) vid]);
        }
    }
    return loss;
}

// Compute teacher's active sampler support S and TRUE un-renormalized probabilities p_v on S (plus p_tail = 1 - sum p_v).
static void teacher_sampler_true_probs(
        const AmpTeacherPosCache & teacher,
        const kld_topk::sampler_params & sp,
        std::vector<int32_t> & ids_out,
        std::vector<double> & probs_out,
        double & p_tail_out) {
    const kld_topk::sampler_dist sd = teacher_sampler_dist(teacher, sp);
    ids_out.resize((size_t) sd.n);
    probs_out.resize((size_t) sd.n);
    // Exact full-vocab teacher probs at temp: when temp==1.0 use exact cached teacher.probs directly!
    if (std::abs(sp.temp - 1.0) < 1e-6) {
        // sd.id[0..sd.n-1] are a prefix of teacher.ids (sorted descending!)
        double mass = 0.0;
        for (int i = 0; i < sd.n; ++i) {
            ids_out[(size_t) i]   = sd.id[i];
            probs_out[(size_t) i] = (double) teacher.probs[(size_t) i];
            mass += probs_out[(size_t) i];
        }
        p_tail_out = std::max(0.0, 1.0 - mass);
    } else {
        // Compute temperature-scaled probs over cached top-256 (tail beyond 256 is negligible at temp <= 1)
        const double inv_t = 1.0 / sp.temp;
        double se_all = 0.0;
        for (size_t i = 0; i < teacher.logits_shifted.size(); ++i) {
            se_all += std::exp((double) teacher.logits_shifted[i] * inv_t);
        }
        const double inv_se = 1.0 / std::max(se_all, 1e-30);
        double mass = 0.0;
        for (int i = 0; i < sd.n; ++i) {
            ids_out[(size_t) i]   = sd.id[i];
            probs_out[(size_t) i] = std::exp((double) teacher.logits_shifted[(size_t) i] * inv_t) * inv_se;
            mass += probs_out[(size_t) i];
        }
        p_tail_out = std::max(0.0, 1.0 - mass);
    }
}

static double compute_soft_ear20_and_cutoff(
        const float * student_logits,
        int32_t n_vocab,
        const AmpTeacherPosCache & teacher,
        const AmpKlPolishOptions & opts,
        float * grad_z_out) {
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (!std::isfinite(student_logits[v])) return -1.0;
    }
    const kld_topk::sampler_params sp = make_polish_sampler(opts);
    const double inv_temp = 1.0 / sp.temp;
    const int32_t k = std::min<int32_t>(sp.top_k, std::max<int32_t>(1, n_vocab - 1));
    const bool has_cutoff = (n_vocab > k) && ((int32_t) teacher.ids.size() > k);
    const double beta = std::max(0.0, opts.soft_topk_beta);
    const double eps  = std::max(1e-7, opts.ear_smooth_eps);
    const double eps2 = eps * eps;

    // Teacher soft-top-k distribution p_soft using the EXACT same sigmoid gate & beta as student -> zero bias at z_s == z_t!
    const double theta_t = has_cutoff
        ? 0.5 * ((double) teacher.logits_shifted[(size_t) (k - 1)] + (double) teacher.logits_shifted[(size_t) k])
        : 0.0;
    const int32_t Kt = (int32_t) teacher.ids.size();
    std::vector<double> p_soft_vals((size_t) Kt);
    {
        double max_ut = -1e30;
        for (int32_t i = 0; i < Kt; ++i) {
            double uv = (double) teacher.logits_shifted[(size_t) i] * inv_temp;
            if (has_cutoff && beta > 0.0) {
                const double av = beta * ((double) teacher.logits_shifted[(size_t) i] - theta_t) * inv_temp;
                uv -= softplus_stable(-av);
            }
            p_soft_vals[(size_t) i] = uv;
            if (uv > max_ut) max_ut = uv;
        }
        double set = 0.0;
        for (int32_t i = 0; i < Kt; ++i) {
            p_soft_vals[(size_t) i] = std::exp(p_soft_vals[(size_t) i] - max_ut);
            set += p_soft_vals[(size_t) i];
        }
        const double inv_set = 1.0 / std::max(set, 1e-30);
        for (int32_t i = 0; i < Kt; ++i) p_soft_vals[(size_t) i] *= inv_set;
    }

    // Find student's top-(k+1) indices to locate exact cutoff midpoint theta_s = 0.5 * (z_(k) + z_(k+1)).
    int32_t idx_k = 0, idx_k1 = 0;
    double theta_s = 0.0;
    if (has_cutoff) {
        const int32_t need = k + 1;
        std::vector<int32_t> top_ids;
        std::vector<float>   top_vals;
        top_ids.reserve((size_t) need);
        top_vals.reserve((size_t) need);
        for (int32_t v = 0; v < n_vocab; ++v) {
            const float zv = student_logits[v];
            if ((int32_t) top_vals.size() == need && !(zv > top_vals.back())) continue;
            if ((int32_t) top_vals.size() < need) {
                top_vals.push_back(zv);
                top_ids.push_back(v);
            } else {
                top_vals.back() = zv;
                top_ids.back()  = v;
            }
            int32_t j = (int32_t) top_vals.size() - 1;
            while (j > 0 && top_vals[(size_t) j] > top_vals[(size_t) (j - 1)]) {
                std::swap(top_vals[(size_t) j], top_vals[(size_t) (j - 1)]);
                std::swap(top_ids[(size_t) j], top_ids[(size_t) (j - 1)]);
                --j;
            }
        }
        idx_k   = top_ids[(size_t) (k - 1)];
        idx_k1  = top_ids[(size_t) k];
        theta_s = 0.5 * ((double) student_logits[idx_k] + (double) student_logits[idx_k1]);
    }

    // Effective soft-top-k student logits: u_v = z_v / temp - softplus(-beta * (z_v - theta_s) / temp)
    std::vector<double> u((size_t) n_vocab);
    std::vector<double> one_minus_m((size_t) n_vocab, 0.0);
    double max_u = -1e30;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double zt = (double) student_logits[v] * inv_temp;
        double uv = zt;
        if (has_cutoff && beta > 0.0) {
            const double av = beta * ((double) student_logits[v] - theta_s) * inv_temp;
            uv -= softplus_stable(-av);
            one_minus_m[(size_t) v] = sigmoid_stable(-av);
        }
        u[(size_t) v] = uv;
        if (uv > max_u) max_u = uv;
    }
    std::vector<double> q_soft((size_t) n_vocab);
    double se = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double ev = std::exp(u[(size_t) v] - max_u);
        q_soft[(size_t) v] = ev;
        se += ev;
    }
    const double inv_se = 1.0 / std::max(se, 1e-30);
    for (int32_t v = 0; v < n_vocab; ++v) q_soft[(size_t) v] *= inv_se;

    std::vector<double> p_dense((size_t) n_vocab, 0.0);
    for (int32_t i = 0; i < Kt; ++i) p_dense[(size_t) teacher.ids[(size_t) i]] = p_soft_vals[(size_t) i];

    double loss_ear = 0.0;
    double q_dot_g  = 0.0;
    std::vector<double> g_q;
    if (grad_z_out) g_q.resize((size_t) n_vocab);

    for (int32_t v = 0; v < n_vocab; ++v) {
        const double d = q_soft[(size_t) v] - p_dense[(size_t) v];
        const double r = std::sqrt(d * d + eps2);
        loss_ear += 0.5 * (r - eps);
        if (grad_z_out) {
            const double gv = 0.5 * d / r;
            g_q[(size_t) v] = gv;
            q_dot_g += q_soft[(size_t) v] * gv;
        }
    }

    double dL_dtheta = 0.0;
    if (grad_z_out) {
        for (int32_t v = 0; v < n_vocab; ++v) {
            const double delta_u = q_soft[(size_t) v] * (g_q[(size_t) v] - q_dot_g);
            const double om = one_minus_m[(size_t) v];
            grad_z_out[v] += (float) (delta_u * inv_temp * (1.0 + beta * om));
            if (has_cutoff && beta > 0.0) {
                dL_dtheta += delta_u * (-beta * inv_temp * om);
            }
        }
    }

    // Cutoff-boundary smooth hinge-squared margin loss on ranks [k-6..k-1] (inside) vs [k..k+9] (outside).
    // Exact zero loss and zero gradient when student preserves or exceeds teacher's cutoff margin!
    double loss_cut = 0.0;
    const double lam_cut = std::max(0.0, opts.cutoff_margin_w);
    if (has_cutoff && lam_cut > 0.0) {
        const int32_t r_lo = std::max<int32_t>(0, k - 6);
        const int32_t r_hi = std::min<int32_t>(Kt, k + 10);
        const int32_t n_in  = std::max<int32_t>(1, k - r_lo);
        const int32_t n_out = std::max<int32_t>(1, r_hi - k);
        const double w_in   = 0.5 * lam_cut / (double) n_in;
        const double w_out  = 0.5 * lam_cut / (double) n_out;

        for (int32_t r = r_lo; r < k; ++r) {
            const int32_t vid = teacher.ids[(size_t) r];
            const double target_gap  = ((double) teacher.logits_shifted[(size_t) r] - theta_t) * inv_temp;
            const double student_gap = ((double) student_logits[vid] - theta_s) * inv_temp;
            const double shortfall   = target_gap - student_gap;
            if (shortfall > 0.0) {
                loss_cut += 0.5 * w_in * shortfall * shortfall;
                if (grad_z_out) {
                    const double ds = w_in * shortfall;
                    grad_z_out[vid] -= (float) (ds * inv_temp);
                    dL_dtheta       += ds * inv_temp;
                }
            }
        }
        for (int32_t r = k; r < r_hi; ++r) {
            const int32_t vid = teacher.ids[(size_t) r];
            const double target_gap  = (theta_t - (double) teacher.logits_shifted[(size_t) r]) * inv_temp;
            const double student_gap = (theta_s - (double) student_logits[vid]) * inv_temp;
            const double intrusion   = target_gap - student_gap;
            if (intrusion > 0.0) {
                loss_cut += 0.5 * w_out * intrusion * intrusion;
                if (grad_z_out) {
                    const double ds = w_out * intrusion;
                    grad_z_out[vid] += (float) (ds * inv_temp);
                    dL_dtheta       -= ds * inv_temp;
                }
            }
        }
    }

    if (grad_z_out && has_cutoff && dL_dtheta != 0.0) {
        grad_z_out[idx_k]  += (float) (0.5 * dL_dtheta);
        grad_z_out[idx_k1] += (float) (0.5 * dL_dtheta);
    }

    // Small UNBIASED tail-lumped KL anchor on teacher sampler support S (zero grad at z_s == z_t!).
    double loss_kl = 0.0;
    const double lam_kl = std::max(0.0, opts.anti_collapse_kl);
    if (lam_kl > 0.0) {
        std::vector<int32_t> s_ids;
        std::vector<double>  s_probs;
        double s_tail = 0.0;
        teacher_sampler_true_probs(teacher, sp, s_ids, s_probs, s_tail);
        if (!s_ids.empty()) {
            const double kl = compute_lumped_kl_against_target(
                student_logits, n_vocab, inv_temp, s_ids.data(), s_probs.data(), (int32_t) s_ids.size(), s_tail, grad_z_out, lam_kl);
            if (kl < 0.0) return -1.0;
            loss_kl = lam_kl * kl;
        }
    }

    return loss_ear + loss_cut + loss_kl;
}

struct TeacherSeqCache {
    std::vector<llama_token>        prefix_toks; // Optional long-context prefix (prefilled before supervised window)
    std::vector<llama_token>        toks;
    std::vector<AmpTeacherPosCache> pos;
    std::vector<uint8_t>            tgt; // EXTREV-MTOKLOSS: [seq_len] 1 = logits here predict a model-written token (tmask only)
};

struct ValMetrics {
    bool     ok            = false;
    double   loss          = 0.0;
    double   kl            = 0.0;
    double   kl_mass       = 0.0;
    double   top1_agree    = 0.0;
    double   trim1_kl      = 0.0;
    double   flip_p90_rate = 0.0;
    uint64_t flips_p90     = 0;
    uint64_t n_p90         = 0;
    double   ear50         = 0.0;
    double   sampler_ear   = 0.0;
    std::vector<double> seq_losses; // Per-sequence mean loss for paired SE validation gate
    std::vector<size_t> seq_n_pos;  // Scored token count per validation sequence (handles empty tmask windows)
};

static int32_t select_kl_topk_mass_prefix(
        const AmpTeacherPosCache & teacher,
        int32_t kl_topk,
        double kl_mass,
        double & p_tail_out) {
    const int32_t Kmax = (int32_t) teacher.probs.size();
    const int32_t Kcap = (kl_topk > 0) ? std::min<int32_t>(kl_topk, Kmax) : Kmax;
    const double target_mass = std::clamp(kl_mass, 1e-6, 1.0);
    int32_t m = 0;
    double mass = 0.0;
    while (m < Kcap) {
        mass += (double) teacher.probs[(size_t) m];
        ++m;
        if (target_mass < 1.0 && mass >= target_mass) break;
    }
    p_tail_out = (m == Kmax) ? teacher.tail_prob : std::max(0.0, 1.0 - mass);
    return m;
}

static double add_top1_margin_loss_and_grad(
        const float * student_logits,
        int32_t n_vocab,
        const AmpTeacherPosCache & teacher,
        double margin_w,
        float * grad_z_out) {
    if (margin_w <= 0.0 || teacher.ids.size() < 2 || n_vocab < 2) return 0.0;
    const int32_t t0 = teacher.ids[0];
    if (t0 < 0 || t0 >= n_vocab) return 0.0;
    int32_t rival = -1;
    double z_rival = -1e30;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (v == t0) continue;
        const double zv = (double) student_logits[v];
        if (!std::isfinite(zv)) return -1.0;
        if (rival < 0 || zv > z_rival) {
            rival   = v;
            z_rival = zv;
        }
    }
    const double z_t0 = (double) student_logits[t0];
    if (rival < 0 || !std::isfinite(z_t0)) return -1.0;
    const double gap_t = (double) teacher.logits_shifted[0] - (double) teacher.logits_shifted[1];
    const double gap_s = z_t0 - z_rival;
    const double shortfall = gap_t - gap_s;
    if (shortfall <= 0.0) return 0.0;
    if (grad_z_out) {
        const float dm = (float) (margin_w * shortfall);
        grad_z_out[t0]    -= dm;
        grad_z_out[rival] += dm;
    }
    return 0.5 * margin_w * shortfall * shortfall;
}

static bool match_bias_pattern_csv(const std::string & name, const std::string & pattern) {
    if (pattern.empty()) {
        if (name == "bias") return true;
        if (name.find(".bias") != std::string::npos ||
            name.find("_bias") != std::string::npos ||
            name.find("ffn_exp_probs_b") != std::string::npos ||
            name.find("probs_b") != std::string::npos) {
            return true;
        }
        return name.size() >= 2 && name.compare(name.size() - 2, 2, ".b") == 0;
    }
    size_t start = 0;
    while (start < pattern.size()) {
        const size_t comma = pattern.find(',', start);
        const size_t end   = (comma == std::string::npos) ? pattern.size() : comma;
        size_t lo = start, hi = end;
        while (lo < hi && (pattern[lo] == ' ' || pattern[lo] == '\t')) ++lo;
        while (hi > lo && (pattern[hi - 1] == ' ' || pattern[hi - 1] == '\t')) --hi;
        if (hi > lo && name.find(pattern.substr(lo, hi - lo)) != std::string::npos) {
            return true;
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return false;
}

} // namespace

double amp_kl_full_vocab(const float * teacher_logits, const float * student_logits, int32_t n_vocab) {
    if (!teacher_logits || !student_logits || n_vocab <= 0) return std::numeric_limits<double>::quiet_NaN();
    double mt = -INFINITY, ms = -INFINITY;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (!std::isfinite(teacher_logits[v]) || !std::isfinite(student_logits[v])) return std::numeric_limits<double>::quiet_NaN();
        mt = std::max(mt, (double) teacher_logits[v]);
        ms = std::max(ms, (double) student_logits[v]);
    }
    double st = 0.0, ss = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) { st += std::exp((double) teacher_logits[v] - mt); ss += std::exp((double) student_logits[v] - ms); }
    const double lzt = mt + std::log(st), lzs = ms + std::log(ss);
    double kl = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double lp = (double) teacher_logits[v] - lzt;
        const double p  = std::exp(lp);
        if (p > 0.0) kl += p * (lp - ((double) student_logits[v] - lzs));
    }
    return std::isfinite(kl) ? std::max(0.0, kl) : std::numeric_limits<double>::quiet_NaN();
}

double amp_kl_lumped_tail(const float * teacher_logits, const float * student_logits, int32_t n_vocab, int32_t top_k) {
    if (!teacher_logits || !student_logits || n_vocab <= 0) return 0.0;
    const AmpTeacherPosCache tp = amp_extract_teacher_pos(teacher_logits, n_vocab, std::max<int32_t>(1, top_k));
    const std::vector<double> probs(tp.probs.begin(), tp.probs.end());
    return compute_lumped_kl_against_target(student_logits, n_vocab, 1.0, tp.ids.data(), probs.data(),
                                            (int32_t) probs.size(), tp.tail_prob, nullptr);
}

bool amp_polish_val_kl_ok(
        double val_kl,
        double val_kl_before,
        bool guard_val_kl,
        double guard_val_kl_tol) {
    if (!guard_val_kl && guard_val_kl_tol <= 0.0) return true;
    if (!std::isfinite(val_kl) || !std::isfinite(val_kl_before)) return false;
    const double tol = (guard_val_kl_tol > 0.0) ? guard_val_kl_tol : 0.0;
    return val_kl <= val_kl_before * (1.0 + tol) + 1e-7;
}

void amp_polish_round_tied_row_scales_fp16(
        const std::vector<uint16_t> & d0_u16,
        const std::vector<float> & delta_r,
        int64_t n_slabs,
        int64_t n_sp,
        float alpha,
        float max_delta_clamp,
        std::vector<uint16_t> & d_out_u16) {
    if (n_slabs <= 0 || n_sp <= 0 || n_slabs > INT64_MAX / 16 / n_sp ||
        (uint64_t) n_slabs > d0_u16.size() / 16 / (uint64_t) n_sp) {
        d_out_u16.clear();
        return;
    }
    d_out_u16.resize((size_t) (n_slabs * n_sp * 16));
    for (int64_t g = 0; g < n_slabs; ++g) {
        for (int64_t s = 0; s < n_sp; ++s) {
            const size_t base = (size_t) ((g * n_sp + s) * 16);
            for (int r = 0; r < 16; ++r) {
                const size_t row_idx = (size_t) (g * 16 + r);
                const float dr = (row_idx < delta_r.size()) ? delta_r[row_idx] : 0.0f;
                const float mul = std::exp(std::clamp(alpha * dr, -max_delta_clamp, max_delta_clamp));
                d_out_u16[base + (size_t) r] = scale_fp16_u16(d0_u16[base + (size_t) r], mul);
            }
        }
    }
}

void amp_polish_apply_input_scale_fwd(
        const float * x,
        const float * delta_in,
        int64_t T,
        int64_t K,
        float max_delta,
        float * x_out) {
    if (!x || !delta_in || !x_out || T <= 0 || K <= 0) return;
    const float md = (std::isfinite(max_delta) && max_delta > 0.0f) ? max_delta : 0.25f;
    std::vector<float> s_in((size_t) K);
    for (int64_t c = 0; c < K; ++c) {
        const float d = std::isfinite(delta_in[c]) ? std::clamp(delta_in[c], -md, md) : 0.0f;
        s_in[(size_t) c] = std::exp(d);
    }
    for (int64_t t = 0; t < T; ++t) {
        const float * src = x + (size_t) t * (size_t) K;
        float * dst = x_out + (size_t) t * (size_t) K;
        for (int64_t c = 0; c < K; ++c) dst[c] = src[c] * s_in[(size_t) c];
    }
}

AmpPolishTokenStats amp_polish_input_scale_grad(
        const float * x_scaled,
        const float * g_x,
        int64_t T,
        int64_t K,
        float * grad_delta_out,
        double cap_mult,
        int n_threads) {
    if (!x_scaled || !g_x || !grad_delta_out || T <= 0 || K <= 0) {
        return AmpPolishTokenStats{};
    }
    return amp_polish_accumulate_rows(x_scaled, g_x, T, 1, K, grad_delta_out, cap_mult, n_threads);
}

void amp_polish_input_scale_adam_step(
        AmpInputScaleState & st,
        double lr,
        double l2_anchor,
        float max_delta,
        int32_t step,
        double beta1,
        double beta2,
        double eps) {
    if (st.K <= 0 || step <= 0 || st.delta.size() != (size_t) st.K || st.grad.size() != (size_t) st.K) return;
    if (st.m.size() != (size_t) st.K) st.m.assign((size_t) st.K, 0.0f);
    if (st.v.size() != (size_t) st.K) st.v.assign((size_t) st.K, 0.0f);
    const float md = (std::isfinite(max_delta) && max_delta > 0.0f) ? max_delta : 0.25f;
    const double bc1 = 1.0 - std::pow(beta1, (double) step);
    const double bc2 = 1.0 - std::pow(beta2, (double) step);
    for (int64_t c = 0; c < st.K; ++c) {
        const size_t i = (size_t) c;
        const double g_raw = (double) st.grad[i] + l2_anchor * (double) st.delta[i];
        if (!std::isfinite(g_raw)) continue;
        const double g = std::clamp(g_raw, -1.0e6, 1.0e6);
        st.m[i] = (float) (beta1 * (double) st.m[i] + (1.0 - beta1) * g);
        st.v[i] = (float) (beta2 * (double) st.v[i] + (1.0 - beta2) * g * g);
        const double m_hat = (double) st.m[i] / std::max(1e-12, bc1);
        const double v_hat = (double) st.v[i] / std::max(1e-12, bc2);
        const double upd = lr * m_hat / (std::sqrt(std::max(0.0, v_hat)) + eps);
        st.delta[i] = std::clamp((float) ((double) st.delta[i] - upd), -md, md);
    }
}

void amp_polish_fold_input_scales_f32(
        float * W,
        int64_t M,
        int64_t K,
        const float * delta_in,
        float max_delta) {
    if (!W || !delta_in || M <= 0 || K <= 0) return;
    const float md = (std::isfinite(max_delta) && max_delta > 0.0f) ? max_delta : 0.25f;
    std::vector<float> s_in((size_t) K);
    for (int64_t c = 0; c < K; ++c) {
        const float d = std::isfinite(delta_in[c]) ? std::clamp(delta_in[c], -md, md) : 0.0f;
        s_in[(size_t) c] = std::exp(d);
    }
    for (int64_t r = 0; r < M; ++r) {
        float * row = W + (size_t) r * (size_t) K;
        for (int64_t c = 0; c < K; ++c) row[c] *= s_in[(size_t) c];
    }
}

bool amp_polish_save_input_scales_json(
        const std::string & path,
        const std::vector<AmpInputScaleState> & states,
        float max_delta,
        std::string * err_out) {
    if (path.empty()) {
        if (err_out) *err_out = "empty input_scales output path";
        return false;
    }
    const float md = (std::isfinite(max_delta) && max_delta > 0.0f) ? max_delta : 0.25f;
    std::error_code ec;
    const fs::path dst(path);
    if (dst.has_parent_path()) fs::create_directories(dst.parent_path(), ec);
    const fs::path tmp = dst.string() + ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs.good()) {
        if (err_out) *err_out = "failed opening temp file for input_scales export: " + tmp.string();
        return false;
    }
    ofs << "{\n  \"format\": \"amp-suh-v1\",\n  \"max_delta\": " << md << ",\n  \"tensors\": {\n";
    for (size_t ti = 0; ti < states.size(); ++ti) {
        const auto & st = states[ti];
        ofs << "    \"" << st.name << "\": {\"K\": " << st.K << ", \"M\": " << st.M
            << ", \"foldable\": " << (st.foldable ? "true" : "false") << ", \"scales\": [";
        const auto & src = (st.best_delta.size() == (size_t) st.K) ? st.best_delta : st.delta;
        for (int64_t c = 0; c < st.K; ++c) {
            if (c > 0) ofs << ",";
            const float d = ((size_t) c < src.size() && std::isfinite(src[(size_t) c]))
                ? std::clamp(src[(size_t) c], -md, md) : 0.0f;
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.7g", std::exp(d));
            ofs << buf;
        }
        ofs << "]}" << (ti + 1 < states.size() ? "," : "") << "\n";
    }
    ofs << "  }\n}\n";
    ofs.flush();
    const bool ok = ofs.good();
    ofs.close();
    if (!ok) {
        fs::remove(tmp, ec);
        if (err_out) *err_out = "failed writing input_scales JSON: " + path;
        return false;
    }
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::remove(tmp, ec);
        if (err_out) *err_out = "failed renaming input_scales JSON to " + path + ": " + ec.message();
        return false;
    }
    return true;
}

AmpGuardSelectResult amp_polish_select_guarded_alpha(
        double guard_kl_before,
        double max_regress_pct,
        const std::function<double(double alpha)> & eval_alpha_fn,
        const std::vector<double> & alphas) {
    AmpGuardSelectResult res;
    res.guard_kl = guard_kl_before;
    if (!eval_alpha_fn || !std::isfinite(guard_kl_before) || guard_kl_before < 0.0) {
        res.rolled_back = true;
        return res;
    }
    const double rel_lim = std::max(0.0, max_regress_pct) / 100.0;
    const double ceiling = guard_kl_before * (1.0 + rel_lim) + 1e-12;
    for (double a : alphas) {
        if (!(a > 0.0) || !std::isfinite(a)) continue;
        const double kl = eval_alpha_fn(a);
        if (std::isfinite(kl) && kl <= ceiling) {
            res.accepted    = true;
            res.rolled_back = false;
            res.best_alpha  = a;
            res.guard_kl    = kl;
            return res;
        }
    }
    res.accepted    = false;
    res.rolled_back = true;
    res.best_alpha  = 0.0;
    res.guard_kl    = guard_kl_before;
    return res;
}

AmpPolishStreamPlan amp_plan_polish_streaming(
        uint64_t model_bytes,
        int32_t n_layers,
        int32_t n_vocab,
        int32_t seq_len,
        double vram_cap_gib) {
    AmpPolishStreamPlan p;
    const double cap = (vram_cap_gib > 2.0) ? vram_cap_gib : 20.0;
    const double gib = 1073741824.0;
    const double model_gib = (double) model_bytes / gib;
    const double per_tok_vocab_gib = (2.0 * (double) std::max<int32_t>(1, n_vocab) * 4.0) / gib;
    const double target_vocab_gib  = 0.50;
    int32_t chunk_t = (per_tok_vocab_gib > 1e-9)
        ? (int32_t) std::floor(target_vocab_gib / per_tok_vocab_gib)
        : seq_len;
    chunk_t = std::clamp(chunk_t, 8, std::max<int32_t>(8, seq_len));
    p.vocab_chunk_tokens = chunk_t;

    const double runtime_overhead_gib = 2.8 + (double) chunk_t * per_tok_vocab_gib;
    const double avail_for_weights = std::max(0.0, cap - runtime_overhead_gib);
    if (model_gib <= avail_for_weights) {
        p.use_host_weight_stream = false;
        p.recommended_ngl        = (n_layers > 0) ? (n_layers + 1) : 999;
        p.est_vram_gib           = model_gib + runtime_overhead_gib;
    } else {
        p.use_host_weight_stream = true;
        const int32_t nl = std::max<int32_t>(1, n_layers);
        const double per_layer_gib = model_gib / (double) nl;
        int32_t ngl = (per_layer_gib > 1e-6) ? (int32_t) std::floor(avail_for_weights / per_layer_gib) : 0;
        ngl = std::clamp(ngl, 0, nl);
        p.recommended_ngl = ngl;
        p.est_vram_gib    = (double) ngl * per_layer_gib + runtime_overhead_gib;
    }
    return p;
}

AmpPolishTokenStats amp_polish_accumulate_rows(
        const float * x, const float * dy, int64_t tokens, int64_t heads, int64_t width,
        float * grad, double cap_mult, int n_threads) {
    AmpPolishTokenStats stats;
    if (!x || !dy || !grad || tokens <= 0 || heads <= 0 || width <= 0 ||
        tokens > INT64_MAX / heads / width) {
        stats.valid = false;
        return stats;
    }
    const int workers = std::clamp(n_threads, 1, 8);
    (void) workers;

    // Reduce heads before measuring the contribution of a token to a shared norm weight.
    std::vector<float> reduced;
    if (heads > 1) {
        reduced.resize((size_t) tokens * width);
        for (int64_t t = 0; t < tokens; ++t) {
            for (int64_t h = 0; h < heads; ++h) {
                const int64_t off = (t * heads + h) * width;
                for (int64_t i = 0; i < width; ++i) reduced[t * width + i] += x[off + i] * dy[off + i];
            }
        }
    }
    std::vector<double> lengths((size_t) tokens);
#ifdef _OPENMP
#pragma omp parallel for if(workers > 1 && tokens * width >= 262144) num_threads(workers)
#endif
    for (int64_t t = 0; t < tokens; ++t) {
        double ss = 0;
        for (int64_t i = t * width; i < (t + 1) * width; ++i) {
            const double g = heads == 1 ? x[i] * dy[i] : reduced[i];
            ss += g * g;
        }
        lengths[t] = std::sqrt(ss);
    }
    std::vector<double> active;
    for (int64_t t = 0; t < tokens; ++t) {
        if (!std::isfinite(lengths[t])) {
            stats.valid = false;
            return stats;
        }
        if (lengths[t] > 0) active.push_back(lengths[t]);
        if (lengths[t] > stats.peak) {
            stats.peak = lengths[t];
            stats.index = t;
        }
    }
    if (active.empty()) return stats;
    auto mid = active.begin() + (active.size() - 1) / 2;
    std::nth_element(active.begin(), mid, active.end());
    stats.median = *mid;
    const double limit = cap_mult * stats.median;
    std::vector<float> weights((size_t) tokens, 1.0f);
    for (int64_t t = 0; t < tokens; ++t) {
        if (limit > 0 && lengths[t] > limit) {
            weights[t] = (float) (limit / lengths[t]);
            ++stats.clipped;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for if(workers > 1 && tokens * width >= 262144) num_threads(workers)
#endif
    for (int64_t col = 0; col < width; col += 256) {
        const int64_t end = std::min(width, col + 256);
        for (int64_t t = 0; t < tokens; ++t) {
            const int64_t off = t * width;
            for (int64_t i = col; i < end; ++i) {
                const float g = heads == 1 ? x[off + i] * dy[off + i] : reduced[off + i];
                grad[i] += weights[t] * g;
            }
        }
    }
    return stats;
}

void amp_polish_layer_fractions(std::vector<double> & predicted, double loss) {
    bool ok = std::isfinite(loss) && loss > 0;
    for (double p : predicted) ok = ok && std::isfinite(p) && p >= 0;
    if (!ok) {
        std::fill(predicted.begin(), predicted.end(), 0.0);
        return;
    }
    std::vector<double> sorted = predicted;
    std::sort(sorted.begin(), sorted.end());
    double remaining = loss, share = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < sorted.size(); ++i) {
        const double equal = remaining / (double) (sorted.size() - i);
        if (sorted[i] > equal) {
            share = equal;
            break;
        }
        remaining -= sorted[i];
    }
    for (double & p : predicted) p = p > share ? share / p : 1.0;
}

double amp_polish_budget_loss(std::vector<double> & history, double step_loss) {
    history.push_back(step_loss);
    std::vector<double> sorted = history;
    auto mid = sorted.begin() + (sorted.size() - 1) / 2;
    std::nth_element(sorted.begin(), mid, sorted.end());
    return std::min(step_loss, *mid);
}

void AmpPolishTrustState::on_train_step(double accepted_alpha) {
    trust = accepted_alpha > 0 ? std::clamp(accepted_alpha * 1.25, TRUST_FLOOR, trust_cap) : std::max(trust * 0.5, TRUST_FLOOR);
}

void AmpPolishTrustState::on_validation_accept() {
    ++consec_val_accepts;
    if (consec_val_accepts >= 2) {
        trust_cap          = std::min(trust_cap * 1.25, 1.0);
        trust              = std::clamp(trust * 1.25, TRUST_FLOOR, trust_cap);
        consec_val_accepts = 0;
    }
}

void AmpPolishTrustState::on_validation_reject() {
    consec_val_accepts = 0;
    trust_cap = std::max(trust_cap * 0.5, TRUST_FLOOR);
    trust     = std::max(std::min(trust * 0.5, trust_cap), TRUST_FLOOR);
}

namespace {

struct PolishCkptHeader {
    char     magic[8]; // "AMPPOL01"
    uint32_t version;
    uint32_t reserved;
    uint64_t payload_bytes;
    uint8_t  cfg_sha256[32];
    uint8_t  payload_sha256[32];
};
static_assert(sizeof(PolishCkptHeader) == 88, "PolishCkptHeader must be 88 bytes");

struct PolishCkptScalars {
    int32_t  best_step;
    int32_t  last_step;
    int32_t  moment_step;
    uint32_t steps_accepted;
    uint32_t steps_rejected;
    uint32_t reserved;
    uint64_t seq_cursor;
    uint64_t token_rows_clipped;
    double   trust;
    double   trust_cap;
    double   best_loss;
    double   best_kl;
    double   best_kl_mass;
    double   best_top1;
    double   best_trim1_kl;
    double   best_flip_p90;
    uint64_t best_n_p90;
    double   best_ear50;
    double   best_sear;
    uint64_t n_loss_history;
    uint64_t n_norms;
    uint64_t n_biases;
    uint64_t n_scales;
};

static std::array<uint8_t, 32> compute_student_scale_header_sha(const std::vector<std::string> & split_paths) {
    Sha256 s;
    s.update_str("amp-polish-student-scales-v1");
    for (const std::string & sp : split_paths) {
        s.update_str(sp);
        struct ggml_context * gctx = nullptr;
        struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&gctx };
        struct gguf_context * gf = gguf_init_from_file(sp.c_str(), gp);
        if (!gf || !gctx) {
            if (gf) gguf_free(gf);
            if (gctx) ggml_free(gctx);
            s.update_str("unreadable");
            continue;
        }
        const size_t data_off = gguf_get_data_offset(gf);
        const int64_t nt = gguf_get_n_tensors(gf);
        std::vector<std::pair<std::string, int64_t>> tlist;
        tlist.reserve((size_t) nt);
        for (int64_t i = 0; i < nt; ++i) {
            const char * nm = gguf_get_tensor_name(gf, i);
            if (nm) tlist.emplace_back(nm, i);
        }
        std::sort(tlist.begin(), tlist.end());
        std::ifstream fin(sp, std::ios::binary);
        std::vector<uint8_t> hbuf;
        for (const auto & pr : tlist) {
            const ggml_tensor * t = ggml_get_tensor(gctx, pr.first.c_str());
            if (!t) continue;
            const int64_t K = t->ne[0], M = t->ne[1], E = std::max<int64_t>(1, t->ne[2]);
            const int32_t ty = (int32_t) t->type;
            s.update_str(pr.first);
            s.update_pod(ty);
            s.update_pod(K);
            s.update_pod(M);
            s.update_pod(E);
            if (!fin || !polish_is_row_scale_type(t->type)) continue;
            const auto lay = compute_v3_scale_layout(t->type, M, K, E);
            if (!lay.valid) continue;
            const uint64_t t_off = (uint64_t) data_off + (uint64_t) gguf_get_tensor_offset(gf, pr.second);
            const size_t h_bytes = (lay.hdr_kind == 2 || lay.hdr_kind == 5) ? 64u
                                 : (lay.hdr_kind == 4) ? ((size_t) AITVL_SLAB_ROWS * (size_t) lay.n_sp * 2u)
                                 : 32u;
            const int64_t n_sp_hdr = (lay.hdr_kind >= 3) ? 1 : lay.n_sp;
            hbuf.resize(h_bytes);
            for (int64_t g = 0; g < lay.n_slabs; ++g) {
                for (int64_t spi = 0; spi < n_sp_hdr; ++spi) {
                    const uint64_t off = t_off + (uint64_t) v3_scale_header_offset(lay, g, spi);
                    fin.seekg((std::streamoff) off, std::ios::beg);
                    fin.read(reinterpret_cast<char *>(hbuf.data()), (std::streamsize) h_bytes);
                    if (fin.good()) s.update(hbuf.data(), h_bytes);
                    else { fin.clear(); break; }
                }
            }
        }
        gguf_free(gf);
        ggml_free(gctx);
    }
    return s.finish();
}

static std::array<uint8_t, 32> compute_polish_ckpt_cfg_sha(
        const AmpKlPolishOptions & opts,
        const std::array<uint8_t, 32> & student_scale_sha) {
    Sha256 s;
    s.update_str("amp-kl-polish-ckpt-v4");
    s.update_str(opts.teacher_model_path);
    s.update_str(opts.ckpt_student_key.empty() ? opts.student_gguf_path : opts.ckpt_student_key);
    s.update_str(opts.ple_path);
    s.update_str(opts.calib_text_path);
    s.update_str(opts.calib_chat_path);
    std::error_code ec;
    const uint64_t student_sz = fs::file_size(opts.student_gguf_path, ec);
    const uint64_t has_sz = ec ? 0u : student_sz;
    s.update_pod(has_sz);
    s.update(student_scale_sha.data(), student_scale_sha.size());
    s.update_pod(opts.chat_mix_frac);
    const uint32_t loss_u = (uint32_t) opts.loss_type;
    const uint32_t nmode_u = (uint32_t) opts.norm_mode;
    s.update_pod(loss_u);
    s.update_pod(nmode_u);
    s.update_pod(opts.n_steps);
    s.update_pod(opts.warmup_steps);
    s.update_pod(opts.min_layer);
    s.update_pod(opts.seqs_per_step);
    s.update_pod(opts.val_every);
    s.update_pod(opts.seq_len);
    s.update_pod(opts.deep_frac);
    s.update_pod(opts.deep_ctx);
    // Hash loss_start ONLY when > 0 to stay backward-compatible with existing v1/v2 checkpoints.
    if (opts.loss_start > 0) {
        s.update_str("loss_start");
        s.update_pod(opts.loss_start);
    }
    if (opts.freeze_output) {
        s.update_str("freeze_output");
        const uint8_t fo = 1u;
        s.update_pod(fo);
    }
    s.update_pod(opts.train_tokens);
    s.update_pod(opts.val_tokens);
    s.update_pod(opts.val_reject_se);
    const uint8_t skip_zf_b = opts.skip_zero_flip_trials ? 1u : 0u;
    s.update_pod(skip_zf_b);
    s.update_pod(opts.lr_norms);
    s.update_pod(opts.lr_scales);
    if (opts.lr_scales_moe > 0.0) s.update_pod(opts.lr_scales_moe);
    s.update_pod(opts.l2_anchor);
    s.update_pod(opts.max_scale_delta);
    s.update_pod(opts.hybrid_ear_w);
    s.update_pod(opts.rev_kl_w);
    s.update_pod(opts.kl_topk);
    s.update_pod(opts.kl_mass);
    s.update_pod(opts.margin_w);
    const uint8_t flags =
        (opts.polish_norms ? 1u : 0u) |
        (opts.polish_row_scales ? 2u : 0u) |
        (opts.polish_biases ? 4u : 0u) |
        (opts.skip_ssm_layers ? 8u : 0u) |
        (opts.ffn_only ? 16u : 0u) |
        (opts.freeze_output_norm ? 32u : 0u) |
        (opts.tmask ? 64u : 0u) |
        (opts.enable_gdn_grad ? 128u : 0u);
    s.update_pod(flags);
    s.update_str(opts.polish_bias_pattern);
    s.update_pod(opts.depth_sched.min_pos);
    s.update_pod(opts.depth_sched.max_pos);
    const uint8_t ds_en = opts.depth_sched.enabled ? 1u : 0u;
    s.update_pod(ds_en);
    // P1-8: hash guard, sampler, and soft-EAR settings into checkpoint config SHA
    s.update_str(opts.guard_text_path);
    s.update_pod(opts.guard_tokens);
    s.update_pod(opts.guard_max_regress_pct);
    const uint8_t gv_b = opts.guard_val_kl ? 1u : 0u;
    s.update_pod(gv_b);
    s.update_pod(opts.guard_val_kl_tol);
    s.update_pod(opts.sampler_top_k);
    s.update_pod(opts.sampler_temp);
    s.update_pod(opts.sampler_top_p);
    s.update_pod(opts.sampler_min_p);
    s.update_pod(opts.soft_topk_beta);
    s.update_pod(opts.ear_smooth_eps);
    s.update_pod(opts.cutoff_margin_w);
    s.update_pod(opts.anti_collapse_kl);
    if (opts.tail_weight_beta > 0.0) {
        s.update_str("tail_weight");
        s.update_pod(opts.tail_weight_beta);
        s.update_pod(opts.tail_weight_tau);
        s.update_pod(opts.tail_weight_temp);
    }
    if (opts.tail_margin_w > 0.0) {
        s.update_str("tail_margin_v2");
        s.update_pod(opts.tail_margin_w);
        s.update_pod(opts.tail_margin_gate_lo);
        s.update_pod(opts.tail_margin_p90_thresh);
        s.update_pod(opts.tail_margin_sigma0);
        s.update_pod(opts.tail_margin_max_gap);
        s.update_pod(opts.tail_margin_top_rivals);
        s.update_pod(opts.tail_margin_rival_beta);
    }
    if (opts.moe_lr_mult != 1.0 || opts.moe_lr_hit_norm) {
        s.update_str("moe_lr");
        s.update_pod(opts.moe_lr_mult);
        const uint8_t hn = opts.moe_lr_hit_norm ? 1u : 0u;
        s.update_pod(hn);
        s.update_pod(opts.moe_lr_max_mult);
    }
    if (opts.guard_val_flip_p90) {
        s.update_str("guard_flip_p90");
        s.update_pod(opts.guard_val_flip_p90_tol);
    }
    if (!opts.guard_coding_text_path.empty() || !opts.guard_coding_text.empty()) {
        s.update_str("guard_coding");
        s.update_str(opts.guard_coding_text_path);
        s.update_str(opts.guard_coding_text);
        s.update_pod(opts.guard_coding_tokens);
        const uint8_t gcf = (opts.guard_coding_kl ? 1u : 0u) | (opts.guard_coding_flip_p90 ? 2u : 0u);
        s.update_pod(gcf);
        s.update_pod(opts.guard_coding_kl_tol);
        s.update_pod(opts.guard_coding_flip_p90_tol);
    }
    if (opts.early_stop_patience > 0) {
        s.update_str("early_stop");
        s.update_pod(opts.early_stop_patience);
    }
    return s.finish();
}

static bool ckpt_append_bytes(std::vector<uint8_t> & buf, const void * ptr, size_t n) {
    if (n == 0) return true;
    const auto * p = reinterpret_cast<const uint8_t *>(ptr);
    buf.insert(buf.end(), p, p + n);
    return true;
}

static bool ckpt_append_param_vec(std::vector<uint8_t> & buf, const std::vector<AmpPolishCkptParam> & vec, bool include_moments) {
    for (const auto & p : vec) {
        const uint32_t name_len = (uint32_t) p.name.size();
        const uint64_t nw = (uint64_t) p.best_w.size();
        const uint64_t nd = (uint64_t) p.best_delta.size();
        ckpt_append_bytes(buf, &name_len, sizeof(name_len));
        ckpt_append_bytes(buf, p.name.data(), name_len);
        ckpt_append_bytes(buf, &p.dtype, sizeof(p.dtype));
        ckpt_append_bytes(buf, &p.K, sizeof(p.K));
        ckpt_append_bytes(buf, &p.M, sizeof(p.M));
        ckpt_append_bytes(buf, &p.E, sizeof(p.E));
        ckpt_append_bytes(buf, &nw, sizeof(nw));
        ckpt_append_bytes(buf, p.best_w.data(), (size_t) nw * sizeof(float));
        ckpt_append_bytes(buf, &nd, sizeof(nd));
        ckpt_append_bytes(buf, p.best_delta.data(), (size_t) nd * sizeof(float));
        if (include_moments) {
            const uint64_t nm = (uint64_t) p.m.size();
            const uint64_t nv = (uint64_t) p.v.size();
            ckpt_append_bytes(buf, &nm, sizeof(nm));
            ckpt_append_bytes(buf, p.m.data(), (size_t) nm * sizeof(float));
            ckpt_append_bytes(buf, &nv, sizeof(nv));
            ckpt_append_bytes(buf, p.v.data(), (size_t) nv * sizeof(float));
        }
    }
    return true;
}

static bool ckpt_read_bytes(const std::vector<uint8_t> & buf, size_t & pos, void * dst, size_t n) {
    if (n > buf.size() - pos) return false;
    if (n > 0) std::memcpy(dst, buf.data() + pos, n);
    pos += n;
    return true;
}

static bool ckpt_read_param_vec(const std::vector<uint8_t> & buf, size_t & pos, uint64_t count, bool include_moments, std::vector<AmpPolishCkptParam> & out) {
    if (count > 200000u) return false;
    out.clear();
    out.reserve((size_t) count);
    for (uint64_t i = 0; i < count; ++i) {
        AmpPolishCkptParam p;
        uint32_t name_len = 0;
        if (!ckpt_read_bytes(buf, pos, &name_len, sizeof(name_len)) || name_len == 0 || name_len > 4096u) return false;
        p.name.resize(name_len);
        if (!ckpt_read_bytes(buf, pos, p.name.data(), name_len)) return false;
        if (!ckpt_read_bytes(buf, pos, &p.dtype, sizeof(p.dtype)) ||
            !ckpt_read_bytes(buf, pos, &p.K, sizeof(p.K)) ||
            !ckpt_read_bytes(buf, pos, &p.M, sizeof(p.M)) ||
            !ckpt_read_bytes(buf, pos, &p.E, sizeof(p.E))) return false;
        uint64_t nw = 0, nd = 0;
        size_t w_bytes = 0, d_bytes = 0;
        if (!ckpt_read_bytes(buf, pos, &nw, sizeof(nw)) || nw > (64ull << 20) ||
            !safe_mul_size((size_t) nw, sizeof(float), w_bytes)) return false;
        p.best_w.resize((size_t) nw);
        if (!ckpt_read_bytes(buf, pos, p.best_w.data(), w_bytes)) return false;
        if (!ckpt_read_bytes(buf, pos, &nd, sizeof(nd)) || nd > (64ull << 20) ||
            !safe_mul_size((size_t) nd, sizeof(float), d_bytes)) return false;
        p.best_delta.resize((size_t) nd);
        if (!ckpt_read_bytes(buf, pos, p.best_delta.data(), d_bytes)) return false;
        if (include_moments) {
            uint64_t nm = 0, nv = 0;
            size_t m_bytes = 0, v_bytes = 0;
            if (!ckpt_read_bytes(buf, pos, &nm, sizeof(nm)) || nm > (64ull << 20) ||
                !safe_mul_size((size_t) nm, sizeof(float), m_bytes)) return false;
            p.m.resize((size_t) nm);
            if (!ckpt_read_bytes(buf, pos, p.m.data(), m_bytes)) return false;
            if (!ckpt_read_bytes(buf, pos, &nv, sizeof(nv)) || nv > (64ull << 20) ||
                !safe_mul_size((size_t) nv, sizeof(float), v_bytes)) return false;
            p.v.resize((size_t) nv);
            if (!ckpt_read_bytes(buf, pos, p.v.data(), v_bytes)) return false;
            for (float x : p.m) if (!std::isfinite(x)) return false;
            for (float x : p.v) if (!std::isfinite(x) || x < 0.0f) return false;
        }
        out.push_back(std::move(p));
    }
    return true;
}

} // namespace

bool amp_polish_ckpt_save_atomic(const std::string & path, const AmpPolishCkptState & state, std::string * err) {
    if (path.empty()) {
        if (err) *err = "empty polish checkpoint path";
        return false;
    }
    std::vector<uint8_t> payload;
    PolishCkptScalars sc{};
    sc.best_step          = state.best_step;
    sc.last_step          = state.last_step;
    sc.moment_step        = state.moment_step;
    sc.steps_accepted     = state.steps_accepted;
    sc.steps_rejected     = state.steps_rejected;
    sc.reserved           = (uint32_t) std::clamp<int32_t>(state.consec_val_accepts, 0, 1);
    sc.seq_cursor         = state.seq_cursor;
    sc.token_rows_clipped = state.token_rows_clipped;
    sc.trust              = state.trust;
    sc.trust_cap          = state.trust_cap;
    sc.best_loss          = state.best_loss;
    sc.best_kl            = state.best_kl;
    sc.best_kl_mass       = state.best_kl_mass;
    sc.best_top1          = state.best_top1;
    sc.best_trim1_kl      = state.best_trim1_kl;
    sc.best_flip_p90      = state.best_flip_p90;
    sc.best_n_p90         = state.best_n_p90;
    sc.best_ear50         = state.best_ear50;
    sc.best_sear          = state.best_sear;
    sc.n_loss_history     = (uint64_t) state.loss_history.size();
    sc.n_norms            = (uint64_t) state.norms.size();
    sc.n_biases           = (uint64_t) state.biases.size();
    sc.n_scales           = (uint64_t) state.scales.size();
    ckpt_append_bytes(payload, &sc, sizeof(sc));
    ckpt_append_bytes(payload, state.loss_history.data(), state.loss_history.size() * sizeof(double));
    ckpt_append_param_vec(payload, state.norms, true);
    ckpt_append_param_vec(payload, state.biases, true);
    ckpt_append_param_vec(payload, state.scales, true);

    PolishCkptHeader hdr{};
    std::memcpy(hdr.magic, "AMPPOL01", 8);
    hdr.version       = 2u;
    hdr.reserved      = 0u;
    hdr.payload_bytes = (uint64_t) payload.size();
    std::memcpy(hdr.cfg_sha256, state.cfg_sha.data(), 32);
    Sha256 sha;
    sha.update(payload.data(), payload.size());
    const auto dig = sha.finish();
    std::memcpy(hdr.payload_sha256, dig.data(), 32);

    const fs::path dst(path);
    std::error_code ec;
    if (dst.has_parent_path()) fs::create_directories(dst.parent_path(), ec);
    const fs::path tmp = make_unique_tmp_path(dst);
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "could not open temp polish checkpoint '" + tmp.string() + "'";
        return false;
    }
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    if (!payload.empty()) ofs.write(reinterpret_cast<const char *>(payload.data()), (std::streamsize) payload.size());
    ofs.flush();
    const bool ok = ofs.good();
    ofs.close();
    if (!ok) {
        fs::remove(tmp, ec);
        if (err) *err = "failed writing polish checkpoint '" + tmp.string() + "'";
        return false;
    }
    return atomic_replace_file(tmp, dst, err);
}

bool amp_polish_ckpt_load(
        const std::string & path,
        const std::array<uint8_t, 32> & expected_cfg_sha,
        AmpPolishCkptState & out,
        std::string * err) {
    auto fail = [&](const std::string & msg) {
        if (err) *err = msg;
        return false;
    };
    if (path.empty()) return fail("empty path");
    std::error_code ec;
    if (!fs::exists(path, ec) || ec) return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return fail("unreadable checkpoint");
    PolishCkptHeader hdr{};
    ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (ifs.gcount() != (std::streamsize) sizeof(hdr)) return fail("truncated header");
    if (std::memcmp(hdr.magic, "AMPPOL01", 8) != 0 || (hdr.version != 1u && hdr.version != 2u)) return fail("bad magic or version");
    const bool has_moments = (hdr.version >= 2u);
    if (std::memcmp(hdr.cfg_sha256, expected_cfg_sha.data(), 32) != 0) return fail("config/fingerprint mismatch");
    if (hdr.payload_bytes < sizeof(PolishCkptScalars) || hdr.payload_bytes > (2ull << 30)) return fail("invalid payload size");

    std::vector<uint8_t> payload((size_t) hdr.payload_bytes);
    ifs.read(reinterpret_cast<char *>(payload.data()), (std::streamsize) hdr.payload_bytes);
    if ((size_t) ifs.gcount() != payload.size()) return fail("truncated payload");
    char extra = 0;
    ifs.read(&extra, 1);
    if (ifs.gcount() != 0) return fail("trailing bytes");

    Sha256 sha;
    sha.update(payload.data(), payload.size());
    const auto dig = sha.finish();
    if (std::memcmp(dig.data(), hdr.payload_sha256, 32) != 0) return fail("payload SHA-256 mismatch");

    size_t pos = 0;
    PolishCkptScalars sc{};
    if (!ckpt_read_bytes(payload, pos, &sc, sizeof(sc))) return fail("short scalars");
    if (sc.best_step < 0 || sc.last_step < sc.best_step || sc.moment_step < 0 || sc.n_loss_history > 1000000u ||
        !std::isfinite(sc.trust) || !std::isfinite(sc.trust_cap) ||
        sc.trust_cap < AmpPolishTrustState::TRUST_FLOOR || sc.trust_cap > 1.0 ||
        sc.trust < AmpPolishTrustState::TRUST_FLOOR || sc.trust > sc.trust_cap ||
        !std::isfinite(sc.best_loss) || !std::isfinite(sc.best_kl) || !std::isfinite(sc.best_kl_mass) ||
        !std::isfinite(sc.best_top1) || !std::isfinite(sc.best_trim1_kl) || !std::isfinite(sc.best_flip_p90) ||
        !std::isfinite(sc.best_ear50) || !std::isfinite(sc.best_sear)) {
        return fail("corrupt checkpoint scalars");
    }

    AmpPolishCkptState tmp;
    std::memcpy(tmp.cfg_sha.data(), hdr.cfg_sha256, 32);
    tmp.best_step          = sc.best_step;
    tmp.last_step          = sc.last_step;
    tmp.moment_step        = sc.moment_step;
    tmp.seq_cursor         = sc.seq_cursor;
    tmp.steps_accepted     = sc.steps_accepted;
    tmp.steps_rejected     = sc.steps_rejected;
    tmp.consec_val_accepts = (sc.reserved <= 1u) ? (int32_t) sc.reserved : 0;
    tmp.token_rows_clipped = sc.token_rows_clipped;
    tmp.trust              = sc.trust;
    tmp.trust_cap          = sc.trust_cap;
    tmp.best_loss          = sc.best_loss;
    tmp.best_kl            = sc.best_kl;
    tmp.best_kl_mass       = sc.best_kl_mass;
    tmp.best_top1          = sc.best_top1;
    tmp.best_trim1_kl      = sc.best_trim1_kl;
    tmp.best_flip_p90      = sc.best_flip_p90;
    tmp.best_n_p90         = sc.best_n_p90;
    tmp.best_ear50         = sc.best_ear50;
    tmp.best_sear          = sc.best_sear;
    size_t lh_bytes = 0;
    if (!safe_mul_size((size_t) sc.n_loss_history, sizeof(double), lh_bytes)) return fail("loss history overflow");
    tmp.loss_history.resize((size_t) sc.n_loss_history);
    if (!ckpt_read_bytes(payload, pos, tmp.loss_history.data(), lh_bytes)) return fail("truncated loss history");
    tmp.has_moments = has_moments;
    if (!ckpt_read_param_vec(payload, pos, sc.n_norms, has_moments, tmp.norms) ||
        !ckpt_read_param_vec(payload, pos, sc.n_biases, has_moments, tmp.biases) ||
        !ckpt_read_param_vec(payload, pos, sc.n_scales, has_moments, tmp.scales)) {
        return fail("corrupt parameter payload");
    }
    if (pos != payload.size()) return fail("unconsumed trailing payload bytes");
    out = std::move(tmp);
    return true;
}

void amp_apply_norm_adam_step(
        const std::vector<float> & w0,
        std::vector<float> & w,
        std::vector<float> & delta,
        const std::vector<float> & grad,
        std::vector<float> & m,
        std::vector<float> & v,
        float inv_toks,
        float l2_anchor,
        float lr,
        float beta1,
        float beta2,
        float bc1,
        float bc2,
        float eps_adam,
        float max_delta_clamp,
        bool mult_mode) {
    const size_t K = w.size();
    if (mult_mode) {
        if (delta.size() != K) delta.assign(K, 0.0f);
        for (size_t c = 0; c < K; ++c) {
            const float w0c = w0[c];
            if (!std::isfinite(w0c) || std::fabs(w0c) == 0.0f) {
                delta[c] = 0.0f;
                w[c]     = w0c;
                continue;
            }
            const double g_delta = (double) grad[c] * (double) w[c] * (double) inv_toks + (double) l2_anchor * (double) delta[c];
            const float g = std::clamp(std::isfinite(g_delta) ? (float) g_delta : 0.0f, -1.0f, 1.0f);
            m[c] = beta1 * m[c] + (1.0f - beta1) * g;
            v[c] = beta2 * v[c] + (1.0f - beta2) * g * g;
            const float mh = m[c] / bc1;
            const float vh = v[c] / bc2;
            const float d_new = std::clamp(delta[c] - lr * mh / (std::sqrt(vh) + eps_adam), -max_delta_clamp, max_delta_clamp);
            const double w_new_d = (double) w0c * std::exp((double) d_new);
            if (std::isfinite(w_new_d)) {
                delta[c] = d_new;
                const float w_new_f = (float) w_new_d;
                // Avoid underflowing ultra-tiny non-zero weights (e.g. subnormals) to 0.0f.
                w[c] = (w_new_f != 0.0f) ? w_new_f : w0c;
            }
        }
        return;
    }
    for (size_t c = 0; c < K; ++c) {
        const float g = std::clamp(grad[c] * inv_toks + l2_anchor * (w[c] - w0[c]), -1.0f, 1.0f);
        m[c] = beta1 * m[c] + (1.0f - beta1) * g;
        v[c] = beta2 * v[c] + (1.0f - beta2) * g * g;
        const float mh = m[c] / bc1;
        const float vh = v[c] / bc2;
        w[c] -= lr * mh / (std::sqrt(vh) + eps_adam);
    }
}

bool amp_polish_is_bias_tensor(
        const std::string & canonical_name,
        const ggml_tensor * wt,
        const std::string & pattern) {
    if (!wt || canonical_name.empty()) return false;
    if (wt->ne[1] != 1 || wt->ne[2] != 1 || wt->ne[3] != 1 || wt->ne[0] <= 0) return false;
    if (wt->type != GGML_TYPE_F32 && wt->type != GGML_TYPE_F16 && wt->type != GGML_TYPE_BF16) return false;
    if (canonical_name.find("norm") != std::string::npos && canonical_name.find("bias") == std::string::npos) return false;
    return match_bias_pattern_csv(canonical_name, pattern);
}

double amp_compute_polish_loss_and_grad_weighted(
        const float * student_logits,
        int32_t n_vocab,
        const AmpTeacherPosCache & teacher,
        const AmpKlPolishOptions & opts,
        float * grad_z_out,
        double tail_weight_norm_scale) {
    if (!student_logits || n_vocab <= 0 || teacher.ids.empty()) return -1.0;
    if (!std::isfinite(tail_weight_norm_scale) || tail_weight_norm_scale < 0.0 ||
        !std::isfinite(opts.tail_weight_beta) || opts.tail_weight_beta < 0.0 ||
        !std::isfinite(opts.tail_weight_tau) ||
        !std::isfinite(opts.tail_weight_temp) || !(opts.tail_weight_temp > 0.0) ||
        !std::isfinite(opts.tail_margin_w) || opts.tail_margin_w < 0.0 ||
        !std::isfinite(opts.tail_margin_gate_lo) || !std::isfinite(opts.tail_margin_p90_thresh) ||
        !std::isfinite(opts.tail_margin_sigma0) || !(opts.tail_margin_sigma0 > 0.0) ||
        !std::isfinite(opts.tail_margin_max_gap) || opts.tail_margin_max_gap < 0.0 ||
        opts.tail_margin_top_rivals < 1 || opts.tail_margin_top_rivals > 64 ||
        !std::isfinite(opts.tail_margin_rival_beta) || !(opts.tail_margin_rival_beta > 0.0)) {
        return -1.0;
    }
    if (grad_z_out) {
        std::memset(grad_z_out, 0, (size_t) n_vocab * sizeof(float));
    }

    double base_loss = -1.0;
    if (opts.loss_type == AMP_POLISH_KL || opts.loss_type == AMP_POLISH_SYM_KL) {
        const int32_t N = std::min<int32_t>(KL_TOPK, (int32_t) teacher.probs.size());
        std::vector<double> tp((size_t) N);
        double mass = 0.0;
        for (int32_t i = 0; i < N; ++i) {
            tp[(size_t) i] = (double) teacher.probs[(size_t) i];
            mass += tp[(size_t) i];
        }
        const double p_tail = (N == (int32_t) teacher.probs.size())
            ? teacher.tail_prob
            : std::max(0.0, 1.0 - mass);
        const double rev_w = opts.loss_type == AMP_POLISH_SYM_KL ? opts.rev_kl_w : 0.0;
        if (!(rev_w >= 0.0 && rev_w <= 1.0)) return -1.0;
        base_loss = compute_lumped_kl_against_target(
            student_logits, n_vocab, 1.0,
            teacher.ids.data(), tp.data(), N, p_tail,
            grad_z_out, 1.0, rev_w);
    } else if (opts.loss_type == AMP_POLISH_KL_TOPK_MASS) {
        double p_tail = 0.0;
        const int32_t m = select_kl_topk_mass_prefix(teacher, opts.kl_topk, opts.kl_mass, p_tail);
        std::vector<double> tp((size_t) m);
        for (int32_t i = 0; i < m; ++i) tp[(size_t) i] = (double) teacher.probs[(size_t) i];
        base_loss = compute_lumped_kl_against_target(
            student_logits, n_vocab, 1.0,
            teacher.ids.data(), tp.data(), m, p_tail,
            grad_z_out, 1.0);
    } else if (opts.loss_type == AMP_POLISH_KL_P999) {
        constexpr double kMassTarget = 0.999;
        const int32_t Kmax = (int32_t) teacher.probs.size();
        int32_t m = 0;
        double mass = 0.0;
        while (m < Kmax) {
            mass += (double) teacher.probs[(size_t) m];
            ++m;
            if (mass >= kMassTarget) break;
        }
        std::vector<double> tp((size_t) m);
        for (int32_t i = 0; i < m; ++i) tp[(size_t) i] = (double) teacher.probs[(size_t) i];
        const double p_tail = (m == Kmax) ? teacher.tail_prob : std::max(0.0, 1.0 - mass);
        base_loss = compute_lumped_kl_against_target(
            student_logits, n_vocab, 1.0,
            teacher.ids.data(), tp.data(), m, p_tail,
            grad_z_out, 1.0);
    } else if (opts.loss_type == AMP_POLISH_KL_EAR100) {
        constexpr double kMassTarget = 0.999;
        const int32_t Kmax = (int32_t) teacher.probs.size();
        int32_t m = 0;
        double mass_kl = 0.0;
        while (m < Kmax) {
            mass_kl += (double) teacher.probs[(size_t) m];
            ++m;
            if (mass_kl >= kMassTarget) break;
        }
        std::vector<double> tp_kl((size_t) m);
        for (int32_t i = 0; i < m; ++i) tp_kl[(size_t) i] = (double) teacher.probs[(size_t) i];
        const double p_tail_kl = (m == Kmax) ? teacher.tail_prob : std::max(0.0, 1.0 - mass_kl);
        const double l_kl = compute_lumped_kl_against_target(
            student_logits, n_vocab, 1.0,
            teacher.ids.data(), tp_kl.data(), m, p_tail_kl,
            grad_z_out, 1.0);
        if (l_kl < 0.0) return -1.0;

        const double ew = std::max(0.0, opts.hybrid_ear_w);
        if (ew <= 0.0) {
            base_loss = l_kl;
        } else {
            const int32_t n_ear = std::min<int32_t>(100, Kmax);
            std::vector<double> tp_ear((size_t) n_ear);
            double mass_ear = 0.0;
            for (int32_t i = 0; i < n_ear; ++i) {
                tp_ear[(size_t) i] = (double) teacher.probs[(size_t) i];
                mass_ear += tp_ear[(size_t) i];
            }
            const double p_tail_ear = std::max(0.0, 1.0 - mass_ear);
            const double eps = std::max(1e-7, opts.ear_smooth_eps);
            const double l_ear = compute_lumped_smooth_ear_against_target(
                student_logits, n_vocab, 1.0,
                teacher.ids.data(), tp_ear.data(), n_ear, p_tail_ear, eps,
                grad_z_out, ew);
            if (l_ear < 0.0) return -1.0;
            base_loss = l_kl + ew * l_ear;
        }
    } else if (opts.loss_type == AMP_POLISH_EAR100 || opts.loss_type == AMP_POLISH_EAR50) {
        const int32_t N = std::min<int32_t>(
            (opts.loss_type == AMP_POLISH_EAR50) ? 50 : 100,
            (int32_t) teacher.ids.size());
        std::vector<double> tp((size_t) N);
        double mass = 0.0;
        for (int32_t i = 0; i < N; ++i) {
            tp[(size_t) i] = (double) teacher.probs[(size_t) i];
            mass += tp[(size_t) i];
        }
        const double p_tail = std::max(0.0, 1.0 - mass);
        const double eps = std::max(1e-7, opts.ear_smooth_eps);
        base_loss = compute_lumped_smooth_ear_against_target(
            student_logits, n_vocab, 1.0,
            teacher.ids.data(), tp.data(), N, p_tail, eps, grad_z_out);
    } else if (opts.loss_type == AMP_POLISH_SAMPLER_KL) {
        const kld_topk::sampler_params sp = make_polish_sampler(opts);
        std::vector<int32_t> s_ids;
        std::vector<double>  s_probs;
        double s_tail = 0.0;
        teacher_sampler_true_probs(teacher, sp, s_ids, s_probs, s_tail);
        base_loss = compute_lumped_kl_against_target(
            student_logits, n_vocab, 1.0 / sp.temp,
            s_ids.data(), s_probs.data(), (int32_t) s_ids.size(), s_tail, grad_z_out, 1.0);
    } else if (opts.loss_type == AMP_POLISH_SOFT_EAR20) {
        base_loss = compute_soft_ear20_and_cutoff(student_logits, n_vocab, teacher, opts, grad_z_out);
    } else {
        return -1.0;
    }

    if (base_loss < 0.0) return -1.0;
    if (opts.tail_weight_beta > 0.0) {
        const double p0 = teacher.probs.empty() ? 0.0 : (double) teacher.probs[0];
        const double w_t = amp_polish_tail_raw_weight(p0, opts.tail_weight_beta, opts.tail_weight_tau, opts.tail_weight_temp) *
                           tail_weight_norm_scale;
        base_loss *= w_t;
        if (grad_z_out) {
            const float wf = (float) w_t;
            for (int32_t v = 0; v < n_vocab; ++v) grad_z_out[v] *= wf;
        }
    }
    if (opts.margin_w > 0.0) {
        const double m_loss = add_top1_margin_loss_and_grad(student_logits, n_vocab, teacher, opts.margin_w, grad_z_out);
        if (m_loss < 0.0) return -1.0;
        base_loss += m_loss;
    }
    if (opts.tail_margin_w > 0.0 && teacher.ids.size() >= 2 && !teacher.probs.empty()) {
        const int32_t eff_rivals = std::min<int32_t>(
            opts.tail_margin_top_rivals,
            std::min<int32_t>((int32_t) teacher.logits_shifted.size() - 1, n_vocab - 1));
        const double gap_t = amp_polish_teacher_smooth_gap(
            teacher.logits_shifted.data(), (int32_t) teacher.logits_shifted.size(),
            eff_rivals, opts.tail_margin_rival_beta);
        const double tm_loss = amp_polish_tail_margin_p90_loss_and_grad(
            student_logits, n_vocab, teacher.ids[0], (double) teacher.probs[0], gap_t,
            opts.tail_margin_w, opts.tail_margin_gate_lo, opts.tail_margin_p90_thresh,
            opts.tail_margin_sigma0, opts.tail_margin_max_gap,
            eff_rivals, opts.tail_margin_rival_beta, grad_z_out);
        if (tm_loss < 0.0) return -1.0;
        base_loss += tm_loss;
    }
    return base_loss;
}

double amp_compute_polish_loss_and_grad(
        const float * student_logits,
        int32_t n_vocab,
        const AmpTeacherPosCache & teacher,
        const AmpKlPolishOptions & opts,
        float * grad_z_out) {
    return amp_compute_polish_loss_and_grad_weighted(student_logits, n_vocab, teacher, opts, grad_z_out, 1.0);
}

namespace {

static void encode_norm_f32_to_type(const float * src, int64_t K, ggml_type tt, std::vector<uint8_t> & out) {
    if (tt == GGML_TYPE_F32) {
        out.resize((size_t) K * sizeof(float));
        std::memcpy(out.data(), src, out.size());
    } else if (tt == GGML_TYPE_F16) {
        out.resize((size_t) K * sizeof(ggml_fp16_t));
        ggml_fp32_to_fp16_row(src, reinterpret_cast<ggml_fp16_t *>(out.data()), K);
    } else if (tt == GGML_TYPE_BF16) {
        out.resize((size_t) K * sizeof(ggml_bf16_t));
        ggml_fp32_to_bf16_row_ref(src, reinterpret_cast<ggml_bf16_t *>(out.data()), K);
    }
}

struct NormParamState {
    std::string          name;
    ggml_tensor *        live_tensor = nullptr;
    ggml_type            dtype       = GGML_TYPE_F32;
    int64_t              K           = 0;
    std::vector<float>   w0;
    std::vector<float>   w;
    std::vector<float>   delta;    // Used when AMP_POLISH_NORM_MULT is active (empty in legacy add mode)
    std::vector<float>   best_w;
    std::vector<float>   best_delta;
    std::vector<float>   start;
    std::vector<float>   grad;
    std::vector<float>   m;
    std::vector<float>   v;
    std::vector<float>   last_pushed_w;
    std::vector<float>   last_pushed_delta;
    bool                 has_pushed  = false;
    std::vector<uint8_t> host_buf; // Keeps host swap memory alive if host-mmap'd!
};

struct RowScaleParamState {
    std::string           name;
    ggml_tensor *         live_tensor = nullptr;
    ggml_type             dtype       = GGML_TYPE_COUNT;
    int64_t               M           = 0;
    int64_t               E           = 1;
    int64_t               tot_rows    = 0;
    int64_t               K           = 0;
    V3ScaleLayout         layout;
    std::vector<uint16_t> d0_u16;     // Compact FP16 scale headers ONLY (<1% of tensor bytes! Zero full-tensor RAM copy!)
    std::vector<uint32_t> d0_f32_bits; // AIT35V only: FP32 d[16] tail scale bits
    std::vector<float>    delta;      // log-scale delta (mul = exp(clamp(delta, -0.30, +0.30)))
    std::vector<float>    cur_mul;
    std::vector<float>    start;
    std::vector<float>    best_delta;
    std::vector<float>    grad;
    std::vector<float>    m;
    std::vector<float>    v;
    std::vector<uint64_t> expert_hits; // Per-expert routed token hit count accumulated during each step
    std::vector<float>    last_pushed_delta;
    std::vector<float>    last_pushed_mul;
    bool                  has_pushed = false;
};

struct ScaleHeaderPatch {
    V3ScaleLayout         layout;
    std::vector<uint16_t> d_new_u16; // [n_slabs * n_sp * 16] patched FP16 headers
    std::vector<uint32_t> d_new_f32_bits; // AIT35V only: [n_slabs * 16] patched FP32 tail scales
};

static bool patch_gguf_tensors_stage(
        const std::string & gguf_path,
        const std::unordered_map<std::string, std::vector<uint8_t>> & patched_norms,
        const std::unordered_map<std::string, ScaleHeaderPatch> & patched_scales,
        fs::path * out_tmp_path,
        bool * out_changed,
        std::string * err) {
    if (out_tmp_path) out_tmp_path->clear();
    if (out_changed) *out_changed = false;
    if (patched_norms.empty() && patched_scales.empty()) return true;

    struct ggml_context * ggml_in = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&ggml_in };
    struct gguf_context * gf = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gf || !ggml_in) {
        if (gf) gguf_free(gf);
        if (ggml_in) ggml_free(ggml_in);
        if (err) *err = "failed reopening GGUF for atomic KL-polish patch";
        return false;
    }

    const size_t data_off = gguf_get_data_offset(gf);
    struct NormSpan {
        uint64_t                     offset = 0;
        const std::vector<uint8_t> * data   = nullptr;
    };
    struct ScaleTensorSpan {
        uint64_t                 tensor_offset = 0;
        const ScaleHeaderPatch * patch         = nullptr;
    };
    std::vector<NormSpan> norm_spans;
    std::vector<ScaleTensorSpan> scale_spans;

    for (const auto & kv : patched_norms) {
        const int64_t tid = gguf_find_tensor(gf, kv.first.c_str());
        if (tid < 0) continue;
        const ggml_tensor * t = ggml_get_tensor(ggml_in, kv.first.c_str());
        if (!t || ggml_nbytes(t) != kv.second.size()) {
            gguf_free(gf); ggml_free(ggml_in);
            if (err) *err = "KL-polish norm patch byte size mismatch on " + kv.first;
            return false;
        }
        norm_spans.push_back({ (uint64_t) data_off + (uint64_t) gguf_get_tensor_offset(gf, tid), &kv.second });
    }
    for (const auto & kv : patched_scales) {
        const int64_t tid = gguf_find_tensor(gf, kv.first.c_str());
        if (tid < 0) continue;
        const ggml_tensor * t = ggml_get_tensor(ggml_in, kv.first.c_str());
        const size_t expect_bytes = (size_t) kv.second.layout.n_slabs * kv.second.layout.slab_b;
        if (!t || !kv.second.layout.valid || ggml_nbytes(t) != expect_bytes) {
            gguf_free(gf); ggml_free(ggml_in);
            if (err) *err = "KL-polish scale patch byte size mismatch on " + kv.first;
            return false;
        }
        scale_spans.push_back({ (uint64_t) data_off + (uint64_t) gguf_get_tensor_offset(gf, tid), &kv.second });
    }
    gguf_free(gf);
    ggml_free(ggml_in);
    if (norm_spans.empty() && scale_spans.empty()) {
        return true;
    }

    // Copy original file to unique sibling temp file, seek-patch ONLY norm tensors & 32-byte FP16 scale headers
    // (0 extra bytes, <1% RAM!), and atomic replace!
    const fs::path dst_p(gguf_path);
    const fs::path tmp_p = make_unique_tmp_path(dst_p);
    std::error_code ec;
    fs::copy_file(dst_p, tmp_p, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        if (err) *err = "failed creating temp copy for KL-polish patch: " + ec.message();
        return false;
    }
    std::fstream fio(tmp_p, std::ios::binary | std::ios::in | std::ios::out);
    if (!fio) {
        fs::remove(tmp_p, ec);
        if (err) *err = "failed opening temp GGUF for patching";
        return false;
    }
    for (const auto & sp : norm_spans) {
        fio.seekp((std::streamoff) sp.offset, std::ios::beg);
        fio.write(reinterpret_cast<const char *>(sp.data->data()), (std::streamsize) sp.data->size());
        if (!fio.good()) {
            fio.close(); fs::remove(tmp_p, ec);
            if (err) *err = "write failed while patching KL-polished norm tensor";
            return false;
        }
    }
    for (const auto & sp : scale_spans) {
        const auto & lay = sp.patch->layout;
        if (lay.hdr_kind == 4) {
            const size_t seg_u16 = (size_t) (16 * lay.n_sp);
            const uint16_t * hdrs = sp.patch->d_new_u16.data();
            for (int64_t g = 0; g < lay.n_slabs; ++g) {
                const uint64_t off = sp.tensor_offset + (uint64_t) v3_scale_header_offset(lay, g, 0);
                fio.seekp((std::streamoff) off, std::ios::beg);
                fio.write(reinterpret_cast<const char *>(hdrs + (size_t) g * seg_u16), (std::streamsize) (seg_u16 * 2u));
                if (!fio.good()) {
                    fio.close(); fs::remove(tmp_p, ec);
                    if (err) *err = "write failed while patching KL-polished AIT25V scale headers";
                    return false;
                }
            }
            continue;
        }
        if (lay.hdr_kind == 5) {
            const uint32_t * hdrs = sp.patch->d_new_f32_bits.data();
            for (int64_t g = 0; g < lay.n_slabs; ++g) {
                const uint64_t off = sp.tensor_offset + (uint64_t) v3_scale_header_offset(lay, g, 0);
                fio.seekp((std::streamoff) off, std::ios::beg);
                fio.write(reinterpret_cast<const char *>(hdrs + (size_t) g * 16u), 64);
                if (!fio.good()) {
                    fio.close(); fs::remove(tmp_p, ec);
                    if (err) *err = "write failed while patching KL-polished AIT35V scale headers";
                    return false;
                }
            }
            continue;
        }
        const uint16_t * hdrs = sp.patch->d_new_u16.data();
        for (int64_t g = 0; g < lay.n_slabs; ++g) {
            for (int64_t s = 0; s < lay.n_sp; ++s) {
                const uint64_t off = sp.tensor_offset + (uint64_t) v3_scale_header_offset(lay, g, s);
                const uint16_t * dh = hdrs + (size_t) ((g * lay.n_sp + s) * 16);
                if (lay.hdr_kind == 2) {
                    uint32_t ds[16];
                    fio.seekg((std::streamoff) off, std::ios::beg);
                    fio.read(reinterpret_cast<char *>(ds), 64);
                    if (!fio.good()) {
                        fio.close(); fs::remove(tmp_p, ec);
                        if (err) *err = "read failed while patching KL-polished AI8H scale headers";
                        return false;
                    }
                    for (int r = 0; r < 16; ++r) {
                        ds[r] = (ds[r] & 0xFFFF0000u) | (uint32_t) dh[r];
                    }
                    fio.seekp((std::streamoff) off, std::ios::beg);
                    fio.write(reinterpret_cast<const char *>(ds), 64);
                } else {
                    fio.seekp((std::streamoff) off, std::ios::beg);
                    fio.write(reinterpret_cast<const char *>(dh), 32);
                }
                if (!fio.good()) {
                    fio.close(); fs::remove(tmp_p, ec);
                    if (err) *err = "write failed while patching KL-polished FP16 scale headers";
                    return false;
                }
            }
        }
    }
    fio.flush();
    const bool ok = fio.good();
    fio.close();
    if (!ok) {
        fs::remove(tmp_p, ec);
        if (err) *err = "failed flushing staged KL-polish patch: " + gguf_path;
        return false;
    }
    if (out_tmp_path) *out_tmp_path = tmp_p;
    if (out_changed) *out_changed = true;
    return true;
}

struct JournalPatchEntry {
    uint64_t             offset = 0;
    std::vector<uint8_t> old_bytes;
    std::vector<uint8_t> new_bytes;
};

static fs::path patch_journal_path(const fs::path & dst_p) {
    return fs::path(dst_p.string() + ".patch.journal");
}

static bool fsync_parent_dir(const fs::path & file_p) {
#ifndef _WIN32
    const fs::path parent = file_p.has_parent_path() ? file_p.parent_path() : fs::path(".");
    const int dfd = ::open(parent.c_str(), O_RDONLY);
    if (dfd < 0) return false;
    const int rc = ::fsync(dfd);
    ::close(dfd);
    return rc == 0;
#else
    (void) file_p;
    return true;
#endif
}

static bool pread_exact_file(int fd, uint64_t offset, uint8_t * dst, size_t len) {
#ifndef _WIN32
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, dst + done, len - done, (off_t) (offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (size_t) r;
    }
    return true;
#else
    (void) fd; (void) offset; (void) dst; (void) len;
    return false;
#endif
}

static bool pwrite_exact_file(int fd, uint64_t offset, const uint8_t * src, size_t len) {
#ifndef _WIN32
    size_t done = 0;
    while (done < len) {
        const ssize_t w = ::pwrite(fd, src + done, len - done, (off_t) (offset + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) {
            return false; // avoid infinite loop on zero-byte pwrite
        }
        done += (size_t) w;
    }
    return true;
#else
    (void) fd; (void) offset; (void) src; (void) len;
    return false;
#endif
}

static bool collect_gguf_patch_entries(
        const std::string & gguf_path,
        const std::unordered_map<std::string, std::vector<uint8_t>> & patched_norms,
        const std::unordered_map<std::string, ScaleHeaderPatch> & patched_scales,
        std::vector<JournalPatchEntry> & out_entries,
        uint64_t & out_file_size,
        std::string * err) {
    out_entries.clear();
    out_file_size = 0;
    if (patched_norms.empty() && patched_scales.empty()) return true;

    struct ggml_context * ggml_in = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&ggml_in };
    struct gguf_context * gf = gguf_init_from_file(gguf_path.c_str(), gp);
    if (!gf || !ggml_in) {
        if (gf) gguf_free(gf);
        if (ggml_in) ggml_free(ggml_in);
        if (err) *err = "failed reopening GGUF for atomic KL-polish patch";
        return false;
    }

    const size_t data_off = gguf_get_data_offset(gf);
    struct NormSpan {
        uint64_t                     offset = 0;
        const std::vector<uint8_t> * data   = nullptr;
    };
    struct ScaleTensorSpan {
        uint64_t                 tensor_offset = 0;
        const ScaleHeaderPatch * patch         = nullptr;
    };
    std::vector<NormSpan> norm_spans;
    std::vector<ScaleTensorSpan> scale_spans;

    for (const auto & kv : patched_norms) {
        const int64_t tid = gguf_find_tensor(gf, kv.first.c_str());
        if (tid < 0) continue;
        const ggml_tensor * t = ggml_get_tensor(ggml_in, kv.first.c_str());
        if (!t || ggml_nbytes(t) != kv.second.size()) {
            gguf_free(gf); ggml_free(ggml_in);
            if (err) *err = "KL-polish norm patch byte size mismatch on " + kv.first;
            return false;
        }
        norm_spans.push_back({ (uint64_t) data_off + (uint64_t) gguf_get_tensor_offset(gf, tid), &kv.second });
    }
    for (const auto & kv : patched_scales) {
        const int64_t tid = gguf_find_tensor(gf, kv.first.c_str());
        if (tid < 0) continue;
        const ggml_tensor * t = ggml_get_tensor(ggml_in, kv.first.c_str());
        const size_t expect_bytes = (size_t) kv.second.layout.n_slabs * kv.second.layout.slab_b;
        if (!t || !kv.second.layout.valid || ggml_nbytes(t) != expect_bytes) {
            gguf_free(gf); ggml_free(ggml_in);
            if (err) *err = "KL-polish scale patch byte size mismatch on " + kv.first;
            return false;
        }
        scale_spans.push_back({ (uint64_t) data_off + (uint64_t) gguf_get_tensor_offset(gf, tid), &kv.second });
    }
    gguf_free(gf);
    ggml_free(ggml_in);
    if (norm_spans.empty() && scale_spans.empty()) return true;

    std::error_code ec;
    const uint64_t file_sz = (uint64_t) fs::file_size(gguf_path, ec);
    if (ec) {
        if (err) *err = "failed reading GGUF size for journal patch: " + ec.message();
        return false;
    }
    out_file_size = file_sz;

    std::ifstream fin(gguf_path, std::ios::binary);
    if (!fin) {
        if (err) *err = "failed opening GGUF read-only for journal patch: " + gguf_path;
        return false;
    }
    auto push_entry = [&](uint64_t off, const uint8_t * new_p, size_t nbytes) -> bool {
        if (nbytes == 0) return true;
        if (off > file_sz || nbytes > (size_t) (file_sz - off)) {
            if (err) *err = "KL-polish patch range exceeds GGUF file size: " + gguf_path;
            return false;
        }
        std::vector<uint8_t> old_b(nbytes);
        fin.seekg((std::streamoff) off, std::ios::beg);
        fin.read(reinterpret_cast<char *>(old_b.data()), (std::streamsize) nbytes);
        if (!fin.good()) {
            if (err) *err = "failed reading pre-patch bytes for rollback journal: " + gguf_path;
            return false;
        }
        if (std::memcmp(old_b.data(), new_p, nbytes) == 0) return true;
        JournalPatchEntry e;
        e.offset = off;
        e.old_bytes = std::move(old_b);
        e.new_bytes.assign(new_p, new_p + nbytes);
        out_entries.push_back(std::move(e));
        return true;
    };

    for (const auto & sp : norm_spans) {
        if (!push_entry(sp.offset, sp.data->data(), sp.data->size())) return false;
    }
    for (const auto & sp : scale_spans) {
        const auto & lay = sp.patch->layout;
        if (lay.hdr_kind == 4) {
            const size_t seg_u16 = (size_t) (16 * lay.n_sp);
            const uint16_t * hdrs = sp.patch->d_new_u16.data();
            for (int64_t g = 0; g < lay.n_slabs; ++g) {
                const uint64_t off = sp.tensor_offset + (uint64_t) v3_scale_header_offset(lay, g, 0);
                if (!push_entry(off, reinterpret_cast<const uint8_t *>(hdrs + (size_t) g * seg_u16), seg_u16 * 2u)) return false;
            }
        } else if (lay.hdr_kind == 5) {
            const uint32_t * hdrs = sp.patch->d_new_f32_bits.data();
            for (int64_t g = 0; g < lay.n_slabs; ++g) {
                const uint64_t off = sp.tensor_offset + (uint64_t) v3_scale_header_offset(lay, g, 0);
                if (!push_entry(off, reinterpret_cast<const uint8_t *>(hdrs + (size_t) g * 16u), 64u)) return false;
            }
        } else {
            const uint16_t * hdrs = sp.patch->d_new_u16.data();
            for (int64_t g = 0; g < lay.n_slabs; ++g) {
                for (int64_t s = 0; s < lay.n_sp; ++s) {
                    const uint64_t off = sp.tensor_offset + (uint64_t) v3_scale_header_offset(lay, g, s);
                    const uint16_t * dh = hdrs + (size_t) ((g * lay.n_sp + s) * 16);
                    if (lay.hdr_kind == 2) {
                        if (off > file_sz || 64u > (size_t) (file_sz - off)) {
                            if (err) *err = "KL-polish AI8H patch range exceeds GGUF file size: " + gguf_path;
                            return false;
                        }
                        uint32_t ds[16];
                        fin.seekg((std::streamoff) off, std::ios::beg);
                        fin.read(reinterpret_cast<char *>(ds), 64);
                        if (!fin.good()) {
                            if (err) *err = "read failed while collecting KL-polished AI8H scale headers";
                            return false;
                        }
                        uint32_t ds_new[16];
                        for (int r = 0; r < 16; ++r) ds_new[r] = (ds[r] & 0xFFFF0000u) | (uint32_t) dh[r];
                        if (std::memcmp(ds, ds_new, 64) != 0) {
                            JournalPatchEntry e;
                            e.offset = off;
                            e.old_bytes.assign(reinterpret_cast<const uint8_t *>(ds), reinterpret_cast<const uint8_t *>(ds) + 64);
                            e.new_bytes.assign(reinterpret_cast<const uint8_t *>(ds_new), reinterpret_cast<const uint8_t *>(ds_new) + 64);
                            out_entries.push_back(std::move(e));
                        }
                    } else {
                        if (!push_entry(off, reinterpret_cast<const uint8_t *>(dh), 32u)) return false;
                    }
                }
            }
        }
    }
    fin.close();

    std::sort(out_entries.begin(), out_entries.end(), [](const JournalPatchEntry & a, const JournalPatchEntry & b) {
        return a.offset < b.offset;
    });
    for (size_t i = 1; i < out_entries.size(); ++i) {
        const uint64_t prev_end = out_entries[i - 1].offset + (uint64_t) out_entries[i - 1].new_bytes.size();
        if (prev_end > out_entries[i].offset) {
            if (err) *err = "overlapping KL-polish patch spans detected on " + gguf_path;
            return false;
        }
    }
    return true;
}

static bool write_patch_journal_fsync(
        const fs::path & journal_p,
        uint64_t target_file_size,
        const std::vector<JournalPatchEntry> & entries,
        std::string * err) {
    // Format: "AMPJRN01" | u32 version=1 | u32 reserved=0 | u64 target_size | u64 n_entries |
    //         [u64 offset | u32 len | old_bytes | new_bytes]... | sha256(everything above)
    Sha256 sha;
    std::vector<uint8_t> buf;
    const char magic[8] = { 'A', 'M', 'P', 'J', 'R', 'N', '0', '1' };
    const uint32_t ver = 1u, res = 0u;
    const uint64_t cnt = (uint64_t) entries.size();
    ckpt_append_bytes(buf, magic, 8);
    ckpt_append_bytes(buf, &ver, 4);
    ckpt_append_bytes(buf, &res, 4);
    ckpt_append_bytes(buf, &target_file_size, 8);
    ckpt_append_bytes(buf, &cnt, 8);
    for (const auto & e : entries) {
        const uint32_t len = (uint32_t) e.new_bytes.size();
        ckpt_append_bytes(buf, &e.offset, 8);
        ckpt_append_bytes(buf, &len, 4);
        ckpt_append_bytes(buf, e.old_bytes.data(), e.old_bytes.size());
        ckpt_append_bytes(buf, e.new_bytes.data(), e.new_bytes.size());
    }
    sha.update(buf.data(), buf.size());
    const auto dig = sha.finish();
    ckpt_append_bytes(buf, dig.data(), dig.size());

#ifndef _WIN32
    const fs::path tmp_j = make_unique_tmp_path(journal_p);
    const int fd = ::open(tmp_j.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        if (err) *err = "failed creating patch journal '" + tmp_j.string() + "'";
        return false;
    }
    const bool wok = pwrite_exact_file(fd, 0, buf.data(), buf.size()) && (::fsync(fd) == 0);
    ::close(fd);
    if (!wok) {
        std::error_code ec;
        fs::remove(tmp_j, ec);
        if (err) *err = "failed writing/fsyncing patch journal '" + tmp_j.string() + "'";
        return false;
    }
    std::error_code ec;
    fs::rename(tmp_j, journal_p, ec);
    if (ec) {
        fs::remove(tmp_j, ec);
        if (err) *err = "failed renaming patch journal into place: " + ec.message();
        return false;
    }
    (void) fsync_parent_dir(journal_p);
    return true;
#else
    std::ofstream ofs(journal_p, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "failed creating patch journal '" + journal_p.string() + "'";
        return false;
    }
    ofs.write(reinterpret_cast<const char *>(buf.data()), (std::streamsize) buf.size());
    ofs.flush();
    const bool ok = ofs.good();
    ofs.close();
    if (!ok && err) *err = "failed writing patch journal '" + journal_p.string() + "'";
    return ok;
#endif
}

static bool patch_gguf_splits_journal_atomic(
        const std::vector<std::string> & split_targets,
        const std::unordered_map<std::string, std::vector<uint8_t>> & patched_norms,
        const std::unordered_map<std::string, ScaleHeaderPatch> & patched_scales,
        std::string * err) {
    struct ShardJob {
        fs::path                       dst;
        fs::path                       journal;
        uint64_t                       file_sz = 0;
        std::vector<JournalPatchEntry> entries;
        size_t                         applied_count = 0;
        bool                           journal_written = false;
    };
    std::vector<ShardJob> jobs;
    jobs.reserve(split_targets.size());
    for (const std::string & sp : split_targets) {
        const fs::path dst_p(sp);
        const fs::path j_p = patch_journal_path(dst_p);
        std::error_code ec;
        if (fs::exists(j_p, ec) && !ec) {
            if (err) *err = "stale rollback journal exists (refusing to overwrite potential half-patched file): " + j_p.string();
            return false;
        }
        ShardJob job;
        job.dst = dst_p;
        job.journal = j_p;
        if (!collect_gguf_patch_entries(sp, patched_norms, patched_scales, job.entries, job.file_sz, err)) {
            return false;
        }
        if (!job.entries.empty()) jobs.push_back(std::move(job));
    }
    if (jobs.empty()) return true;

    // Phase 1: write & fsync ALL tiny rollback journals before touching any target GGUF byte.
    for (auto & j : jobs) {
        if (!write_patch_journal_fsync(j.journal, j.file_sz, j.entries, err)) {
            std::error_code ec;
            for (const auto & prev : jobs) {
                if (prev.journal_written) fs::remove(prev.journal, ec);
            }
            return false;
        }
        j.journal_written = true;
    }

    // Phase 2: apply in-place seeks + fsync; rollback from old_bytes on any write error.
    auto rollback_jobs = [&]() -> std::string {
        std::string kept;
        for (auto it = jobs.rbegin(); it != jobs.rend(); ++it) {
            bool rb_ok = true;
            if (it->applied_count > 0) {
#ifndef _WIN32
                const int fd = ::open(it->dst.c_str(), O_RDWR);
                if (fd < 0) {
                    rb_ok = false;
                } else {
                    for (size_t k = it->applied_count; k > 0; --k) {
                        const auto & e = it->entries[k - 1];
                        if (!pwrite_exact_file(fd, e.offset, e.old_bytes.data(), e.old_bytes.size())) rb_ok = false;
                    }
                    if (::fsync(fd) != 0) rb_ok = false;
                    ::close(fd);
                }
#else
                std::fstream fio(it->dst, std::ios::binary | std::ios::in | std::ios::out);
                if (!fio) rb_ok = false;
                else {
                    for (size_t k = it->applied_count; k > 0; --k) {
                        const auto & e = it->entries[k - 1];
                        fio.seekp((std::streamoff) e.offset, std::ios::beg);
                        fio.write(reinterpret_cast<const char *>(e.old_bytes.data()), (std::streamsize) e.old_bytes.size());
                    }
                    fio.flush();
                    rb_ok = fio.good();
                    fio.close();
                }
#endif
            }
            if (rb_ok) {
                std::error_code ec;
                fs::remove(it->journal, ec);
                (void) fsync_parent_dir(it->journal);
            } else {
                kept += "; ROLLBACK FAILED, journal kept: " + it->journal.string();
            }
        }
        return kept;
    };

    for (auto & j : jobs) {
#ifndef _WIN32
        const int fd = ::open(j.dst.c_str(), O_RDWR);
        if (fd < 0) {
            const std::string kept = rollback_jobs();
            if (err) *err = "failed opening GGUF for in-place journaled patch: " + j.dst.string() + kept;
            return false;
        }
        bool ok = true;
        for (size_t k = 0; k < j.entries.size(); ++k) {
            const auto & e = j.entries[k];
            // Mark entry touched BEFORE writing so a partial/failed pwrite still rolls back this entry and keeps the journal on rollback failure.
            j.applied_count = k + 1;
            if (!pwrite_exact_file(fd, e.offset, e.new_bytes.data(), e.new_bytes.size())) {
                ok = false;
                break;
            }
        }
        if (ok && ::fsync(fd) != 0) ok = false;
        ::close(fd);
#else
        std::fstream fio(j.dst, std::ios::binary | std::ios::in | std::ios::out);
        if (!fio) {
            const std::string kept = rollback_jobs();
            if (err) *err = "failed opening GGUF for in-place journaled patch: " + j.dst.string() + kept;
            return false;
        }
        bool ok = true;
        for (size_t k = 0; k < j.entries.size(); ++k) {
            const auto & e = j.entries[k];
            // Mark entry touched BEFORE writing so a partial/failed write still rolls back this entry and keeps the journal on rollback failure.
            j.applied_count = k + 1;
            fio.seekp((std::streamoff) e.offset, std::ios::beg);
            fio.write(reinterpret_cast<const char *>(e.new_bytes.data()), (std::streamsize) e.new_bytes.size());
            if (!fio.good()) { ok = false; break; }
        }
        if (ok) { fio.flush(); ok = fio.good(); }
        fio.close();
#endif
        if (!ok) {
            const std::string kept = rollback_jobs();
            if (err) *err = "failed applying in-place journaled KL-polish patch to " + j.dst.string() + kept;
            return false;
        }
    }

    // Phase 3: all shards fsync'd cleanly; remove rollback journals.
    for (const auto & j : jobs) {
        std::error_code ec;
        fs::remove(j.journal, ec);
        (void) fsync_parent_dir(j.journal);
    }
    return true;
}

static bool patch_gguf_splits_atomic(
        const std::vector<std::string> & split_targets,
        const std::unordered_map<std::string, std::vector<uint8_t>> & patched_norms,
        const std::unordered_map<std::string, ScaleHeaderPatch> & patched_scales,
        std::string * err,
        bool force_full_copy = false) {
    const char * env_full = std::getenv("AMP_POLISH_FULL_COPY");
    const bool use_full_copy = force_full_copy || (env_full && (env_full[0] == '1' || env_full[0] == 'y' || env_full[0] == 'Y'));
    if (!use_full_copy) {
        return patch_gguf_splits_journal_atomic(split_targets, patched_norms, patched_scales, err);
    }
    struct StagedShard {
        fs::path dst;
        fs::path tmp;
        fs::path bak;
        bool     backed_up = false;
    };
    std::vector<StagedShard> staged;
    staged.reserve(split_targets.size());
    auto cleanup_tmps = [&]() {
        for (const auto & s : staged) {
            std::error_code ec;
            if (!s.tmp.empty()) fs::remove(s.tmp, ec);
        }
    };
    for (const std::string & split_path : split_targets) {
        fs::path tmp_p;
        bool changed = false;
        if (!patch_gguf_tensors_stage(split_path, patched_norms, patched_scales, &tmp_p, &changed, err)) {
            cleanup_tmps();
            return false;
        }
        if (changed) {
            staged.push_back({ fs::path(split_path), tmp_p, make_unique_tmp_path(fs::path(split_path).string() + ".bak"), false });
        }
    }
    if (staged.empty()) {
        return true;
    }
    // Phase 2: move originals aside to backups (only needed when >1 shard) and rename all staged files in place.
    // A backup that cannot be moved back is the only copy of its shard: keep it and return its name.
    auto rollback = [&]() {
        std::string kept;
        for (auto it = staged.rbegin(); it != staged.rend(); ++it) {
            std::error_code ec;
            if (it->backed_up) {
                fs::rename(it->bak, it->dst, ec);
                if (ec) {
                    kept += "; NOT restored, rename it back by hand: " + it->bak.string();
                }
            }
            if (!it->tmp.empty()) fs::remove(it->tmp, ec);
        }
        return kept;
    };
    if (staged.size() == 1) {
        if (!atomic_replace_file(staged[0].tmp, staged[0].dst)) {
            cleanup_tmps();
            if (err) *err = "failed atomic replace after KL-polish";
            return false;
        }
        return true;
    }
    for (auto & s : staged) {
        std::error_code ec;
        fs::rename(s.dst, s.bak, ec);
        if (ec) {
            const std::string kept = rollback();
            if (err) *err = "failed backing up shard before multi-shard KL-polish commit: " + s.dst.string() + ": " + ec.message() + kept;
            return false;
        }
        s.backed_up = true;
    }
    for (auto & s : staged) {
        if (!atomic_replace_file(s.tmp, s.dst)) {
            const std::string kept = rollback();
            if (err) *err = "failed committing staged KL-polish shard, rolled back: " + s.dst.string() + kept;
            return false;
        }
    }
    for (const auto & s : staged) {
        std::error_code ec;
        fs::remove(s.bak, ec);
    }
    return true;
}

static bool patch_gguf_tensors_atomic(
        const std::string & gguf_path,
        const std::unordered_map<std::string, std::vector<uint8_t>> & patched_norms,
        const std::unordered_map<std::string, ScaleHeaderPatch> & patched_scales,
        std::string * err) {
    return patch_gguf_splits_atomic({ gguf_path }, patched_norms, patched_scales, err);
}

} // namespace

bool amp_polish_patch_gguf_1d_atomic(
        const std::string & gguf_path,
        const std::unordered_map<std::string, std::vector<uint8_t>> & patches,
        std::string * err) {
    std::unordered_map<std::string, ScaleHeaderPatch> empty_scales;
    return patch_gguf_tensors_atomic(gguf_path, patches, empty_scales, err);
}

AmpKlPolishSummary amp_run_kl_polish(const AmpKlPolishOptions & opts_in) {
    AmpKlPolishSummary sum;
    const auto t0 = std::chrono::steady_clock::now();

    AmpKlPolishOptions opts = opts_in;
    if (amp_polish_apply_legacy_env_overrides(
            opts.tail_weight_beta, opts.tail_margin_w, opts.moe_lr_mult,
            opts.moe_lr_hit_norm, opts.guard_val_flip_p90, opts.early_stop_patience)) {
        printf("[amp-kl-polish] LLAMA_DEFAULTS=legacy: disabled tail-weight, tail-margin, moe-lr-mult/hit-norm, flip_p90 guard, and early-stop\n");
    }

    if (opts.teacher_model_path.empty() || opts.student_gguf_path.empty()) {
        sum.error_msg = "teacher_model_path and student_gguf_path are required";
        return sum;
    }
    if (!opts.polish_norms && !opts.polish_row_scales && !opts.polish_biases && !opts.polish_input_scales) {
        sum.ok = true;
        return sum;
    }

    if ((opts.fd_no_fa && opts.fd_check_seqs == 0) || opts.min_layer < 0 || opts.warmup_steps < 0 || opts.fd_check_seqs < 0 ||
        !(opts.fd_check_eps_scale > 0 && opts.fd_check_eps_scale <= 0.25) ||
        !(opts.fd_check_eps_norm > 0 && opts.fd_check_eps_norm <= 0.25) ||
        !(opts.lr_norms >= 0 && opts.lr_norms <= 1) || !(opts.lr_scales >= 0 && opts.lr_scales <= 1) ||
        !(opts.lr_scales_moe >= 0 && opts.lr_scales_moe <= 1) ||
        !std::isfinite(opts.max_scale_delta) || !std::isfinite(opts.l2_anchor) || opts.l2_anchor < 0 ||
        !std::isfinite(opts.guard_max_regress_pct) || opts.guard_max_regress_pct < 0 ||
        !(opts.rev_kl_w >= 0 && opts.rev_kl_w <= 1) ||
        !(opts.chat_mix_frac >= 0.0 && opts.chat_mix_frac <= 0.50) ||
        !std::isfinite(opts.tail_weight_beta) || opts.tail_weight_beta < 0.0 || opts.tail_weight_beta > 100.0 ||
        !std::isfinite(opts.tail_weight_tau) || opts.tail_weight_tau < 0.0 || opts.tail_weight_tau > 1.0 ||
        !std::isfinite(opts.tail_weight_temp) || !(opts.tail_weight_temp >= 1e-4 && opts.tail_weight_temp <= 10.0) ||
        !std::isfinite(opts.tail_margin_w) || opts.tail_margin_w < 0.0 ||
        !std::isfinite(opts.tail_margin_gate_lo) || opts.tail_margin_gate_lo < 0.0 || opts.tail_margin_gate_lo > 1.0 ||
        !std::isfinite(opts.tail_margin_p90_thresh) || opts.tail_margin_p90_thresh < 0.0 || opts.tail_margin_p90_thresh > 1.0 ||
        !std::isfinite(opts.tail_margin_sigma0) || !(opts.tail_margin_sigma0 > 0.0 && opts.tail_margin_sigma0 <= 20.0) ||
        !std::isfinite(opts.tail_margin_max_gap) || opts.tail_margin_max_gap < 0.0 ||
        opts.tail_margin_top_rivals < 1 || opts.tail_margin_top_rivals > 64 ||
        !std::isfinite(opts.tail_margin_rival_beta) || !(opts.tail_margin_rival_beta > 0.0 && opts.tail_margin_rival_beta <= 100.0) ||
        !std::isfinite(opts.moe_lr_mult) || !(opts.moe_lr_mult > 0.0 && opts.moe_lr_mult <= 64.0) ||
        !std::isfinite(opts.moe_lr_max_mult) || !(opts.moe_lr_max_mult >= 1.0 && opts.moe_lr_max_mult <= 64.0) ||
        !std::isfinite(opts.guard_val_flip_p90_tol) || opts.guard_val_flip_p90_tol < 0.0 || opts.guard_val_flip_p90_tol > 1.0 ||
        !std::isfinite(opts.guard_coding_kl_tol) || opts.guard_coding_kl_tol < 0.0 ||
        !std::isfinite(opts.guard_coding_flip_p90_tol) || opts.guard_coding_flip_p90_tol < 0.0 || opts.guard_coding_flip_p90_tol > 1.0 ||
        opts.guard_coding_tokens <= 0 || opts.early_stop_patience < 0) {
        sum.error_msg = "invalid KL polish optimizer or finite-difference options";
        return sum;
    }
    if (!opts.moe_lr_hit_norm && opts.moe_lr_mult > opts.moe_lr_max_mult) {
        sum.error_msg = "KL polish --moe-lr-mult exceeds --moe-lr-max-mult";
        return sum;
    }
    {
        const bool has_coding_text = !opts.guard_coding_text_path.empty() || !opts.guard_coding_text.empty();
        std::string cg_err;
        if (!amp_polish_validate_coding_guard_opts(has_coding_text, opts.guard_coding_kl, opts.guard_coding_flip_p90, &cg_err)) {
            sum.error_msg = cg_err;
            return sum;
        }
    }
    if (opts.tmask && !opts.calib_chat_path.empty() && opts.chat_mix_frac > 0.0) {
        sum.error_msg = "KL polish --calib-chat cannot be combined with --tmask";
        return sum;
    }
    AmpModelSource t_src, s_src;
    {
        std::string src_err;
        if (!amp_inspect_model_sources(opts.teacher_model_path, opts.ple_path, t_src, &src_err, false)) {
            sum.error_msg = "teacher inspect failed for KL polish: " + src_err;
            return sum;
        }
        if (!amp_inspect_model_sources(opts.student_gguf_path, opts.ple_path, s_src, &src_err, true)) {
            sum.error_msg = "student inspect failed for KL polish: " + src_err;
            return sum;
        }
    }
    {
        const std::vector<std::string> & check_splits = s_src.base_split_paths.empty()
            ? std::vector<std::string>{ opts.student_gguf_path }
            : s_src.base_split_paths;
        for (const std::string & sp : check_splits) {
            const fs::path j_p = patch_journal_path(fs::path(sp));
            std::error_code ec;
            if (fs::exists(j_p, ec) && !ec) {
                sum.error_msg = "stale rollback journal exists ('" + j_p.string() +
                                "') — previous in-place patch was interrupted; restore/remove the journal before running KL polish";
                return sum;
            }
        }
    }
    const uint64_t t_size = t_src.total_size_bytes;
    const uint64_t s_size = s_src.total_size_bytes;
    if (t_size < 24 || s_size < 24) {
        sum.error_msg = "cannot determine teacher or student GGUF size";
        return sum;
    }

    std::string calib_text;
    bool truncated = false;
    if (!opts.calib_text_path.empty()) {
        std::ifstream tf(fs::path(opts.calib_text_path), std::ios::binary | std::ios::ate);
        if (tf) {
            const std::streamoff sz = tf.tellg();
            if (sz > 0) {
                const size_t read_b = (size_t) std::min<int64_t>((int64_t) sz, 64LL * 1024LL * 1024LL);
                calib_text.resize(read_b);
                tf.seekg(0, std::ios::beg);
                tf.read(&calib_text[0], (std::streamsize) read_b);
                calib_text.resize((size_t) tf.gcount());
                truncated = (int64_t) calib_text.size() < (int64_t) sz;
            }
        }
    }
    if (!opts.calib_text_path.empty() && calib_text.size() < 256) { // an explicitly supplied corpus is never silently replaced
        sum.error_msg = "KL polish corpus '" + opts.calib_text_path + "' is unreadable or shorter than 256 bytes (" + std::to_string(calib_text.size()) +
                        " bytes read); refusing to substitute the built-in corpus";
        return sum;
    }
    if (opts.tmask && (calib_text.size() < 256 || !amp_tmask_text_has_markers(calib_text))) {
        sum.error_msg = "KL polish --tmask needs a masked calibration text file (tools/amp-quant/tmask_build.py)";
        return sum;
    }
    if (!opts.tmask && amp_tmask_text_has_markers(calib_text)) {
        printf("[amp-kl-polish] %s\n", amp_tmask_off_warning());
    }
    if (opts.calib_text_path.empty()) {
        fprintf(stderr, "[amp-kl-polish] WARNING: built-in corpus repeats a small set of snippets within each split. Use diverse, representative calibration documents for reliable validation.\n");
    } else {
        printf("[amp-kl-polish] corpus: %s (%zu bytes%s)\n", opts.calib_text_path.c_str(), calib_text.size(), truncated ? ", dropping incomplete last document" : "");
        if (truncated && opts.tmask) {
            const size_t end = calib_text.rfind(AMP_TMASK_DOC);
            calib_text.resize(end == std::string::npos ? 0 : end);
        }
    }

    std::string calib_chat_text;
    bool chat_truncated = false;
    if (!opts.calib_chat_path.empty() && opts.chat_mix_frac > 0.0) {
        std::ifstream cf(fs::path(opts.calib_chat_path), std::ios::binary | std::ios::ate);
        if (cf) {
            const std::streamoff sz = cf.tellg();
            if (sz > 0) {
                const size_t read_b = (size_t) std::min<int64_t>((int64_t) sz, 64LL * 1024LL * 1024LL);
                calib_chat_text.resize(read_b);
                cf.seekg(0, std::ios::beg);
                cf.read(&calib_chat_text[0], (std::streamsize) read_b);
                calib_chat_text.resize((size_t) cf.gcount());
                chat_truncated = (int64_t) calib_chat_text.size() < (int64_t) sz;
            }
        }
        if (calib_chat_text.size() < 64) {
            sum.error_msg = "KL polish chat corpus '" + opts.calib_chat_path + "' is unreadable or shorter than 64 bytes";
            return sum;
        }
        printf("[amp-kl-polish] chat corpus: %s (%zu bytes, mix=%.0f%%%s)\n",
               opts.calib_chat_path.c_str(), calib_chat_text.size(), opts.chat_mix_frac * 100.0,
               chat_truncated ? ", dropping incomplete last document" : "");
    }

    llama_backend_init();
    const int32_t seq_len   = std::clamp<int32_t>(opts.seq_len, 32, 512);
    // EXTREV-LONGCAL: with a depth schedule the deep share defaults to 0.5 and the context reaches the band end.
    const bool    pdepth    = opts.depth_sched.enabled;
    int32_t       loss_start = std::max<int32_t>(0, opts.loss_start);
    double        deep_frac  = pdepth ? ((opts.deep_frac > 0.0) ? std::clamp(opts.deep_frac, 0.0, 1.0) : 0.5)
                                      : std::clamp(opts.deep_frac, 0.0, 0.75);
    if (!pdepth && loss_start > 0 && deep_frac < 1.0) {
        printf("[amp-kl-polish] NOTE: --loss-start %d requires deep prefixes; promoting deep_frac %.2f -> 1.00 so every window scores deep tail positions\n",
               loss_start, deep_frac);
        deep_frac = 1.0;
    }
    // Open-ended band ("MIN:"): start from 131072 and shrink to the deepest planned window below.
    int32_t       max_ctx   = pdepth
        ? std::clamp<int32_t>((opts.depth_sched.max_pos > 0) ? opts.depth_sched.max_pos : 131072, seq_len * 2, 131072)
        : ((deep_frac > 0.0) ? std::clamp<int32_t>(std::max<int32_t>(opts.deep_ctx, loss_start > 0 ? (loss_start + seq_len) : 0), seq_len * 2, 16384) : seq_len);
    // Auto-cap deep_ctx (and loss_start proportionally) by available VRAM budget so smaller GPUs never OOM.
    if (!pdepth && deep_frac > 0.0 && max_ctx > seq_len * 2) {
        const double eff_cap_gib = (opts.vram_budget_gib > 0.0 && opts.polish_vram_cap_gib > 0.0)
            ? std::min(opts.vram_budget_gib, opts.polish_vram_cap_gib)
            : ((opts.vram_budget_gib > 0.0) ? opts.vram_budget_gib : ((opts.polish_vram_cap_gib > 0.0) ? opts.polish_vram_cap_gib : 20.0));
        const double kv_budget_gib = std::max(0.5, eff_cap_gib - 3.5);
        if (!opts.cpu_only && amp_depth_kv_cache_gib(opts.student_gguf_path, max_ctx, 4.0) > kv_budget_gib) {
            const int32_t req_ctx = max_ctx;
            int32_t capped = seq_len * 2;
            for (int32_t c = req_ctx - seq_len; c >= seq_len * 2; c -= seq_len) {
                if (amp_depth_kv_cache_gib(opts.student_gguf_path, c, 4.0) <= kv_budget_gib) {
                    capped = c;
                    break;
                }
            }
            max_ctx = (capped / seq_len) * seq_len;
            if (max_ctx < seq_len * 2) max_ctx = seq_len * 2;
            printf("[amp-kl-polish] NOTE: deep_ctx auto-capped %d -> %d to fit F32 KV cache within %.1f GiB VRAM budget (kv_budget=%.1f GiB)\n",
                   req_ctx, max_ctx, eff_cap_gib, kv_budget_gib);
            if (loss_start > max_ctx - seq_len) {
                const int32_t old_ls = loss_start;
                loss_start = std::max<int32_t>(0, ((max_ctx - seq_len) / seq_len) * seq_len);
                printf("[amp-kl-polish] NOTE: loss_start auto-capped %d -> %d to match capped deep_ctx=%d\n",
                       old_ls, loss_start, max_ctx);
            }
        }
    }
    const int32_t nt = (opts.n_threads > 0) ? opts.n_threads : std::max(1, (int) std::thread::hardware_concurrency() / 2);
    // EXTREV-LONGCAL: teacher/student contexts hold an F32 KV cache up to max_ctx; reserve it in the auto -ngl headroom.
    const double depth_kv_gib_t = (pdepth || max_ctx > 4608) ? amp_depth_kv_cache_gib(opts.teacher_model_path, max_ctx, 4.0) : 0.0;

    // ---------------------------------------------------------------------------------------------
    // Pass A: Collect Compact Top-256 Teacher Probabilities, then FREE Teacher Completely!
    // ---------------------------------------------------------------------------------------------
    struct GuardSeqCache {
        std::vector<llama_token> toks;
        std::vector<uint16_t>    teacher_logits_f16; // [seq_len * n_vocab] FP16 full-vocab teacher logits
    };
    std::vector<TeacherSeqCache> train_seqs;
    std::vector<TeacherSeqCache> val_seqs;
    std::vector<TeacherSeqCache> coding_guard_seqs;
    std::vector<GuardSeqCache>   guard_seqs;
    int32_t n_vocab = 0;
    float   tm_train_w = 1.0f; // EXTREV-MTOKLOSS: train positions / train targets (mean weight 1 over positions)
    {
        const int32_t t_auto_ngl = amp_estimate_auto_ngl(opts.teacher_model_path, t_size, opts.cpu_only, opts.vram_budget_gib, 3.0 + depth_kv_gib_t);
        const int32_t t_ngl = (opts.n_gpu_layers >= 0)
            ? (opts.cpu_only ? 0 : std::min<int32_t>(opts.n_gpu_layers, t_auto_ngl))
            : t_auto_ngl;

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = t_ngl;
        mp.load_mode    = LLAMA_LOAD_MODE_MMAP;
        printf("[amp-kl-polish] Pass A: loading teacher '%s' (splits=%zu, ngl=%d)...\n",
               opts.teacher_model_path.c_str(), t_src.split_paths.size(), t_ngl);
        fflush(stdout);

        llama_model * tmodel = amp_load_model_with_sources(t_src, mp);
        if (!tmodel) {
            sum.error_msg = "failed loading teacher model for KL polish";
            return sum;
        }
        const llama_vocab * vocab = llama_model_get_vocab(tmodel);
        n_vocab = llama_vocab_n_tokens(vocab);

        const bool diagnostic = opts.fd_check_seqs > 0;
        const int64_t n_train_s = diagnostic ? 0 : std::max<int64_t>(std::max(1, opts.seqs_per_step), opts.train_tokens / seq_len);
        const int64_t n_val_s   = diagnostic ? opts.fd_check_seqs : std::max<int64_t>(2, opts.val_tokens / seq_len);
        if (!diagnostic && n_val_s < 64) {
            fprintf(stderr, "[amp-kl-polish] WARNING: val_seqs=%lld (< 64); paired SE gate may be noisy - consider --val-tokens >= %lld\n",
                    (long long) n_val_s, (long long) (64 * seq_len));
        }

        std::vector<std::vector<llama_token>> docs;
        std::vector<std::vector<uint8_t>> doc_masks;
        std::vector<size_t> train_docs, val_docs;
        if (opts.tmask) {
            AmpTmaskCorpus tc;
            std::string terr;
            if (!amp_tmask_tokenize_corpus_vocab(vocab, calib_text, tc, &terr)) {
                llama_model_free(tmodel);
                sum.error_msg = "KL polish " + terr;
                return sum;
            }
            for (size_t d = 0; d < tc.docs.size(); ++d) {
                if (amp_tmask_count(tc.docs_tgt[d], 0, tc.docs_tgt[d].size()) == 0) continue;
                docs.push_back(std::move(tc.docs[d]));
                doc_masks.push_back(amp_tmask_logit_mask(tc.docs_tgt[d]));
            }
        } else if (opts.calib_text_path.empty()) {
            for (bool val : { false, true }) {
                for (const auto & text : amp_polish_default_docs(val)) {
                    (val ? val_docs : train_docs).push_back(docs.size());
                    docs.push_back(common_tokenize(vocab, text, false, true));
                }
            }
        } else {
            for (const auto & text : amp_polish_plain_docs(calib_text, truncated)) {
                docs.push_back(common_tokenize(vocab, text, false, true));
            }
        }
        std::vector<uint8_t> deep_eligible;
        if (pdepth) {
            const int32_t t_ctx_train = llama_model_n_ctx_train(tmodel);
            if (t_ctx_train > 0) max_ctx = std::max<int32_t>(seq_len * 2, std::min<int32_t>(max_ctx, t_ctx_train));
            for (size_t d = 0; d < docs.size(); ++d) {
                const int64_t len = std::min<int64_t>(docs[d].size(), max_ctx);
                const int64_t end = amp_depth_band_end(len, opts.depth_sched);
                const int64_t start = opts.depth_sched.min_pos;
                const bool fits = amp_depth_doc_capacity(len, seq_len, opts.depth_sched) > 0;
                deep_eligible.push_back(fits && (!opts.tmask || amp_tmask_count(doc_masks[d], (size_t) start, (size_t) (end - start)) > 0));
            }
        }
        if (!opts.calib_text_path.empty() && !amp_polish_partition_docs(docs, deep_eligible, train_docs, val_docs)) {
            if (diagnostic && !docs.empty()) {
                val_docs.resize(docs.size());
                std::iota(val_docs.begin(), val_docs.end(), size_t(0));
            } else {
                llama_model_free(tmodel);
                sum.error_msg = pdepth ? "KL polish --depth-sample needs two distinct documents with targets in the band" :
                    "KL polish needs two distinct documents for disjoint train and validation. Separate documents with <|amp_doc|>, <|end_of_text|>, <|endoftext|>, \\n\\n---\\n\\n, or three newlines.";
                return sum;
            }
        }
        printf("[amp-kl-polish] disjoint documents: train=%zu val=%zu\n", diagnostic ? size_t(0) : train_docs.size(), val_docs.size());

        std::vector<std::vector<llama_token>> chat_docs;
        std::vector<size_t> chat_train_docs, chat_val_docs;
        if (!calib_chat_text.empty()) {
            const bool want_bos = llama_vocab_get_add_bos(vocab);
            const llama_token bos_tok = llama_vocab_bos(vocab);
            for (const auto & text : amp_polish_plain_docs(calib_chat_text, chat_truncated)) {
                auto toks = common_tokenize(vocab, text, false, true);
                if (toks.empty()) continue;
                if (want_bos && bos_tok != LLAMA_TOKEN_NULL && toks.front() != bos_tok) {
                    toks.insert(toks.begin(), bos_tok);
                }
                chat_docs.push_back(std::move(toks));
            }
            const std::vector<uint8_t> no_deep;
            if (!amp_polish_partition_docs(chat_docs, no_deep, chat_train_docs, chat_val_docs)) {
                if (diagnostic && !chat_docs.empty()) {
                    chat_val_docs.resize(chat_docs.size());
                    std::iota(chat_val_docs.begin(), chat_val_docs.end(), size_t(0));
                } else {
                    llama_model_free(tmodel);
                    sum.error_msg = "KL polish --calib-chat needs two distinct documents for disjoint train and validation. Separate documents with <|amp_doc|>, <|end_of_text|>, <|endoftext|>, \\n\\n---\\n\\n, or three newlines.";
                    return sum;
                }
            }
            printf("[amp-kl-polish] disjoint chat documents: train=%zu val=%zu (target mix=%.0f%%)\n",
                   diagnostic ? size_t(0) : chat_train_docs.size(), chat_val_docs.size(), opts.chat_mix_frac * 100.0);
        } else if (!diagnostic && !opts.tmask && opts.chat_mix_frac > 0.0) {
            // Auto-disable built-in synthetic chat injection when --file already contains chat-template markers
            // (matching Pass-1's shared detector). Override with AMP_POLISH_FORCE_CHAT_MIX=1; --chat-mix-frac 0 always disables.
            const char * force_cm_env = std::getenv("AMP_POLISH_FORCE_CHAT_MIX");
            const bool force_chat_mix = force_cm_env && std::strcmp(force_cm_env, "1") == 0;
            const char * chat_tmpl = llama_model_chat_template(tmodel, nullptr);
            const std::string detected_marker = (!opts.calib_text_path.empty() && !force_chat_mix)
                ? amp_detect_chat_template_text(calib_text, chat_tmpl)
                : std::string();
            if (!detected_marker.empty()) {
                printf("[amp-kl-polish] detected chat-template marker '%s' in '%s'; skipping built-in synthetic chat mix (set AMP_POLISH_FORCE_CHAT_MIX=1 to override)\n",
                       detected_marker.c_str(), opts.calib_text_path.c_str());
            } else {
                // Default balanced 80/20 mix: when no external --calib-chat file is supplied, automatically render
                // generic multi-domain chat/tool-calling turns through this model's OWN native GGUF chat template
                // (zero benchmark prompts; disabled cleanly via --chat-mix-frac 0).
                if (chat_tmpl && chat_tmpl[0]) {
                    AmpCalibMixRecipe chat_rec;
                    chat_rec.frac_deep_100k = 0.0;
                    const auto segs = build_calibration_segments(256u * 1024u, chat_rec);
                    for (const auto & seg : segs) {
                        bool used_tmpl = false;
                        auto toks = amp_tokenize_calib_segment(vocab, chat_tmpl, seg, &used_tmpl);
                        if (used_tmpl && toks.size() >= (size_t) seq_len) {
                            chat_docs.push_back(std::move(toks));
                        }
                    }
                    const std::vector<uint8_t> no_deep;
                    if (chat_docs.size() >= 2 && amp_polish_partition_docs(chat_docs, no_deep, chat_train_docs, chat_val_docs)) {
                        printf("[amp-kl-polish] built-in native-chat mix: train=%zu val=%zu (target mix=%.0f%%; --chat-mix-frac 0 disables)\n",
                               chat_train_docs.size(), chat_val_docs.size(), opts.chat_mix_frac * 100.0);
                    } else {
                        chat_docs.clear();
                        chat_train_docs.clear();
                        chat_val_docs.clear();
                    }
                }
            }
        }

        auto build_prefix_plan = [&](int64_t n_seqs, bool is_val_side) -> std::vector<int32_t> {
            std::vector<int32_t> pref((size_t) n_seqs, 0);
            if (pdepth) return pref; // EXTREV-LONGCAL: deep windows come from whole docs (planned below), not the flat stream
            if (deep_frac <= 0.0 || max_ctx <= seq_len) return pref;
            const int32_t max_p  = std::max<int32_t>(seq_len, ((max_ctx - seq_len) / seq_len) * seq_len);
            if (loss_start > 0) {
                // Deep-tail mode: place prefixes at [loss_start..max_p] (aligned to seq_len) so scored tail is non-empty,
                // while preserving a shallow (pos 0) slice on validation so shallow regressions remain visible.
                const int32_t min_p = std::min<int32_t>(max_p, (loss_start / seq_len) * seq_len);
                const int32_t span  = std::max<int32_t>(0, (max_p - min_p) / seq_len);
                for (int64_t i = 0; i < n_seqs; ++i) {
                    if (is_val_side && n_seqs >= 4 && (i % 4) == 0) {
                        pref[(size_t) i] = 0;
                        continue;
                    }
                    const int32_t step_p = (span > 0) ? (int32_t) (i % (span + 1)) : 0;
                    pref[(size_t) i] = min_p + step_p * seq_len;
                }
                return pref;
            }
            const int64_t n_deep = std::max<int64_t>(1, (int64_t) std::llround((double) n_seqs * deep_frac));
            const int32_t p_levels[4] = {
                std::max<int32_t>(seq_len, ((max_p / 4) / seq_len) * seq_len),
                std::max<int32_t>(seq_len, ((max_p / 2) / seq_len) * seq_len),
                std::max<int32_t>(seq_len, (((3 * max_p) / 4) / seq_len) * seq_len),
                max_p
            };
            int64_t deep_ord = 0;
            for (int64_t i = 0; i < n_seqs; ++i) {
                const bool is_deep = (((i + 1) * n_deep) / n_seqs) > ((i * n_deep) / n_seqs);
                if (is_deep) {
                    pref[(size_t) i] = p_levels[deep_ord % 4];
                    ++deep_ord;
                }
            }
            return pref;
        };

        const std::vector<int32_t> train_pref = build_prefix_plan(n_train_s, /*is_val_side=*/false);
        const std::vector<int32_t> val_pref   = build_prefix_plan(n_val_s,   /*is_val_side=*/true);

        // EXTREV-LONGCAL: which seqs are deep (same spread as the prefix plan) and where their windows sit.
        struct DepthSlot { size_t doc; int32_t start; };
        std::vector<int32_t>   train_dslot((size_t) n_train_s, -1), val_dslot((size_t) n_val_s, -1);
        std::vector<DepthSlot> train_dwins, val_dwins;
        if (pdepth) {
            auto plan_side = [&](bool val_side, int64_t n_deep, std::vector<DepthSlot> & out) {
                std::vector<size_t> sub_lens(docs.size(), 0);
                for (size_t d : (val_side ? val_docs : train_docs)) {
                    if (deep_eligible[d]) sub_lens[d] = std::min<size_t>(docs[d].size(), (size_t) max_ctx);
                }
                const auto plan = amp_plan_depth_windows(sub_lens, seq_len, opts.depth_sched, n_deep * (int64_t) seq_len);
                // Round-robin across docs so consecutive deep seqs come from different sessions and depths.
                size_t max_w = 0;
                for (const auto & e : plan) max_w = std::max(max_w, e.starts.size());
                for (size_t j = 0; j < max_w; ++j) {
                    for (const auto & e : plan) {
                        if (j >= e.starts.size()) continue;
                        // EXTREV-LONGCAL x MTOKLOSS: with --tmask a deep window must hold a model-written position.
                        if (opts.tmask && amp_tmask_count(doc_masks[e.doc], (size_t) e.starts[j], (size_t) seq_len) == 0) continue;
                        out.push_back({ e.doc, e.starts[j] });
                    }
                }
            };
            auto mark = [&](int64_t n_seqs, std::vector<int32_t> & slot, bool val_side, std::vector<DepthSlot> & wins) {
                const int64_t n_deep = std::max<int64_t>(1, (int64_t) std::llround((double) n_seqs * deep_frac));
                plan_side(val_side, n_deep, wins);
                int64_t k = 0;
                for (int64_t i = 0; i < n_seqs && k < (int64_t) wins.size(); ++i) {
                    if ((((i + 1) * n_deep) / n_seqs) > ((i * n_deep) / n_seqs)) slot[(size_t) i] = (int32_t) k++;
                }
                if (k < n_deep) {
                    printf("[amp-kl-polish] DEPTH-SAMPLE WARNING: %s band capacity gives %lld of %lld deep windows\n",
                           val_side ? "val" : "train", (long long) k, (long long) n_deep);
                }
            };
            if (!diagnostic) mark(n_train_s, train_dslot, false, train_dwins);
            mark(n_val_s, val_dslot, true, val_dwins);
            if ((!diagnostic && train_dwins.empty()) || val_dwins.empty()) {
                llama_model_free(tmodel);
                sum.error_msg = "KL polish --depth-sample: no usable target windows in a split. Supply distinct long documents reaching the requested band.";
                return sum;
            }
            int32_t deepest = seq_len * 2;
            for (const auto & w : train_dwins) deepest = std::max<int32_t>(deepest, w.start + seq_len + 1);
            for (const auto & w : val_dwins)   deepest = std::max<int32_t>(deepest, w.start + seq_len + 1);
            max_ctx = std::min<int32_t>(max_ctx, deepest);
        }
        int64_t n_train_deep = std::count_if(train_pref.begin(), train_pref.end(), [](int32_t p) { return p > 0; });
        int64_t n_val_deep   = std::count_if(val_pref.begin(), val_pref.end(), [](int32_t p) { return p > 0; });
        if (pdepth) {
            for (int32_t v : train_dslot) if (v >= 0) ++n_train_deep;
            for (int32_t v : val_dslot)   if (v >= 0) ++n_val_deep;
            printf("[amp-kl-polish] DEPTH-SAMPLE ENGAGED: band=%s ctx=%d | deep seqs train=%lld val=%lld (heal targets at depth)\n",
                   amp_depth_schedule_str(opts.depth_sched).c_str(), max_ctx, (long long) n_train_deep, (long long) n_val_deep);
            fflush(stdout);
        }

        // Match student cache storage. Flash attention can still cast K/V to F16 in the graph.
        // S11: drop cb_eval on teacher passes so teacher runs full fused graphs with zero callback overhead,
        // and batch equal-(T, pre) sequences in a single ubatch via AMP_POLISH_EVAL_BATCH.
        const int32_t req_eval_batch = amp_polish_eval_batch_size();
        int32_t t_eval_batch         = compute_safe_eval_batch(req_eval_batch, seq_len, n_vocab, opts.cpu_only);
        const int32_t t_ctx_cap      = std::max<int32_t>(max_ctx, t_eval_batch * seq_len);
        llama_context_params cp = llama_context_default_params();
        cp.cb_eval         = nullptr;
        cp.n_seq_max       = (uint32_t) t_eval_batch;
        cp.kv_unified      = (t_eval_batch > 1);
        cp.n_ctx           = (uint32_t) t_ctx_cap;
        cp.n_batch         = (uint32_t) (t_eval_batch * seq_len);
        cp.n_ubatch        = (uint32_t) (t_eval_batch * seq_len);
        cp.n_threads       = nt;
        cp.n_threads_batch = nt;
        cp.type_k          = GGML_TYPE_F32;
        cp.type_v          = GGML_TYPE_F32;
        cp.sj_kvarn_bits_k = 0;
        cp.sj_kvarn_bits_v = 0;
        cp.flash_attn_type = opts.fd_no_fa ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;

        llama_context * tctx = llama_init_from_model(tmodel, cp);
        if (!tctx && !opts.fd_no_fa) {
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            tctx = llama_init_from_model(tmodel, cp);
        }
        if (!tctx && t_eval_batch > 1) {
            fprintf(stderr, "[amp-kl-polish] WARNING: teacher context init failed at eval_batch=%d; retrying with eval_batch=1\n", t_eval_batch);
            t_eval_batch    = 1;
            cp.n_seq_max    = 1;
            cp.kv_unified   = false;
            cp.n_ctx        = (uint32_t) max_ctx;
            cp.n_batch      = (uint32_t) seq_len;
            cp.n_ubatch     = (uint32_t) seq_len;
            cp.flash_attn_type = opts.fd_no_fa ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
            tctx = llama_init_from_model(tmodel, cp);
            if (!tctx && !opts.fd_no_fa) {
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
                tctx = llama_init_from_model(tmodel, cp);
            }
        }
        if (!tctx) {
            llama_model_free(tmodel);
            sum.error_msg = "failed creating teacher context for KL polish";
            return sum;
        }
        printf("[amp-kl-polish] Pass A: cb_eval=OFF eval_batch=%d (n_ctx=%u n_ubatch=%u n_seq_max=%u)\n",
               t_eval_batch, llama_n_ctx(tctx), llama_n_ubatch(tctx), llama_n_seq_max(tctx));
        fflush(stdout);

        const int32_t teacher_topk =
            (opts.loss_type == AMP_POLISH_KL_P999 || opts.loss_type == AMP_POLISH_KL_EAR100) ? KL_P999_TOPK :
            (opts.loss_type == AMP_POLISH_KL_TOPK_MASS)
                ? std::max<int32_t>(KL_TOPK, std::min<int32_t>(KL_P999_TOPK, (opts.kl_topk > 0) ? opts.kl_topk : KL_P999_TOPK))
                : KL_TOPK;
        common_batch tbatch(tctx);
        const std::vector<uint8_t> empty_mask;
        auto stage_slice = [&](const std::vector<llama_token> & toks, const std::vector<uint8_t> & mask,
                               size_t start, int32_t n_pre, TeacherSeqCache & out) -> bool {
            const size_t len = (size_t) n_pre + seq_len;
            if (start > toks.size() || len > toks.size() - start || (opts.tmask && mask.size() != toks.size())) return false;
            out.prefix_toks.assign(toks.begin() + start, toks.begin() + start + n_pre);
            out.toks.assign(toks.begin() + start + n_pre, toks.begin() + start + len);
            if (opts.tmask) out.tgt.assign(mask.begin() + start + n_pre, mask.begin() + start + len);
            return true;
        };
        auto extract_teacher_logits_into = [&](const std::vector<const float *> & lptrs, TeacherSeqCache & out) -> bool {
            out.pos.resize((size_t) seq_len);
            for (int32_t k = 0; k < seq_len; ++k) {
                const float * logits = lptrs[(size_t) k];
                if (!logits || !std::all_of(logits, logits + n_vocab, [](float v) { return std::isfinite(v); })) return false;
            }
            bool gpu_tk_ok = false;
#ifdef GGML_USE_CUDA
            if (!opts.cpu_only) {
                AmpCudaTeacherTopKOut tk;
                if (amp_yaqa_cuda_extract_teacher_topk(lptrs.data(), seq_len, n_vocab, teacher_topk, tk)) {
                    const int32_t K = std::min<int32_t>(std::max<int32_t>(1, teacher_topk), n_vocab);
                    const int use_t = (nt > 1 && seq_len >= 16) ? std::min<int>(nt, seq_len) : 1;
                    auto finish_range = [&](int32_t k0, int32_t k1) {
                        std::vector<std::pair<float, int32_t>> cbuf;
                        auto top_cmp = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                            if (a.first != b.first) return a.first > b.first;
                            return a.second < b.second;
                        };
                        for (int32_t k = k0; k < k1; ++k) {
                            if (tk.overflow[(size_t) k] != 0u || tk.cand_counts[(size_t) k] < K) {
                                out.pos[(size_t) k] = amp_extract_teacher_pos(lptrs[(size_t) k], n_vocab, teacher_topk);
                                continue;
                            }
                            const int32_t cnt = tk.cand_counts[(size_t) k];
                            const size_t base = (size_t) k * (size_t) tk.max_cand;
                            cbuf.resize((size_t) cnt);
                            for (int32_t i = 0; i < cnt; ++i) {
                                cbuf[(size_t) i] = { tk.cand_vals[base + (size_t) i], tk.cand_ids[base + (size_t) i] };
                            }
                            if (K < cnt) std::nth_element(cbuf.begin(), cbuf.begin() + K, cbuf.end(), top_cmp);
                            std::sort(cbuf.begin(), cbuf.begin() + K, top_cmp);
                            auto & pos_o = out.pos[(size_t) k];
                            pos_o.ids.resize((size_t) K);
                            pos_o.logits_shifted.resize((size_t) K);
                            pos_o.probs.resize((size_t) K);
                            const double mx = (double) tk.mx[(size_t) k];
                            const double ise = tk.inv_se[(size_t) k];
                            double ent = 0.0, top_mass = 0.0;
                            for (int32_t i = 0; i < K; ++i) {
                                const double sh = (double) cbuf[(size_t) i].first - mx;
                                const double p  = std::exp(sh) * ise;
                                pos_o.ids[(size_t) i]            = cbuf[(size_t) i].second;
                                pos_o.logits_shifted[(size_t) i] = (float) sh;
                                pos_o.probs[(size_t) i]          = (float) p;
                                top_mass += p;
                                if (p > 1e-30) ent -= p * std::log(p);
                            }
                            pos_o.tail_prob = std::max(0.0, 1.0 - top_mass);
                            if (pos_o.tail_prob > 1e-30) ent -= pos_o.tail_prob * std::log(pos_o.tail_prob);
                            pos_o.entropy = ent;
                        }
                    };
                    if (use_t <= 1) {
                        finish_range(0, seq_len);
                    } else {
                        std::vector<std::thread> workers;
                        workers.reserve((size_t) use_t);
                        for (int tid = 0; tid < use_t; ++tid) {
                            const int32_t k0 = (seq_len * tid) / use_t;
                            const int32_t k1 = (seq_len * (tid + 1)) / use_t;
                            workers.emplace_back(finish_range, k0, k1);
                        }
                        for (auto & th : workers) th.join();
                    }
                    gpu_tk_ok = true;
                }
            }
#endif
            if (!gpu_tk_ok) {
                const int use_t = (nt > 1 && seq_len >= 16) ? std::min<int>(nt, seq_len) : 1;
                if (use_t <= 1) {
                    for (int32_t k = 0; k < seq_len; ++k) {
                        out.pos[(size_t) k] = amp_extract_teacher_pos(lptrs[(size_t) k], n_vocab, teacher_topk);
                    }
                } else {
                    std::vector<std::thread> workers;
                    workers.reserve((size_t) use_t);
                    for (int tid = 0; tid < use_t; ++tid) {
                        const int32_t k0 = (seq_len * tid) / use_t;
                        const int32_t k1 = (seq_len * (tid + 1)) / use_t;
                        workers.emplace_back([&, k0, k1]() {
                            for (int32_t k = k0; k < k1; ++k) {
                                out.pos[(size_t) k] = amp_extract_teacher_pos(lptrs[(size_t) k], n_vocab, teacher_topk);
                            }
                        });
                    }
                    for (auto & th : workers) th.join();
                }
            }
            return true;
        };
        auto run_teacher_batches = [&](std::vector<TeacherSeqCache> & seqs) -> bool {
            std::vector<std::pair<int32_t, int32_t>> shapes(seqs.size());
            for (size_t i = 0; i < seqs.size(); ++i) {
                shapes[i] = { seq_len, (int32_t) seqs[i].prefix_toks.size() };
            }
            const auto buckets = amp_polish_bucket_eval_seqs(shapes, t_eval_batch);
            std::vector<const float *> lptrs((size_t) seq_len, nullptr);
            for (const auto & big_chunk : buckets) {
                const int32_t pre = (int32_t) seqs[big_chunk[0]].prefix_toks.size();
                const int32_t eff_b = effective_ctx_eval_batch(tctx, t_eval_batch, seq_len, pre);
                for (size_t off = 0; off < big_chunk.size(); off += (size_t) eff_b) {
                    const size_t end = std::min(big_chunk.size(), off + (size_t) eff_b);
                    std::vector<const std::vector<llama_token> *> pref_ptrs, tok_ptrs;
                    pref_ptrs.reserve(end - off);
                    tok_ptrs.reserve(end - off);
                    for (size_t j = off; j < end; ++j) {
                        pref_ptrs.push_back(&seqs[big_chunk[j]].prefix_toks);
                        tok_ptrs.push_back(&seqs[big_chunk[j]].toks);
                    }
                    if (!decode_eval_batch(tctx, tbatch, pref_ptrs, tok_ptrs, seq_len)) return false;
                    for (size_t bi = 0; bi < end - off; ++bi) {
                        for (int32_t k = 0; k < seq_len; ++k) {
                            lptrs[(size_t) k] = llama_get_logits_ith(tctx, (int32_t) (bi * (size_t) seq_len + (size_t) k));
                        }
                        if (!extract_teacher_logits_into(lptrs, seqs[big_chunk[off + bi]])) return false;
                    }
                }
            }
            return true;
        };

        // Every prefix, short window and repeated token comes from the same partition as its deep samples.
        auto collect_side = [&](const std::vector<size_t> & ids, const std::vector<size_t> & chat_ids,
                                const std::vector<int32_t> & pref,
                                const std::vector<int32_t> & slots, const std::vector<DepthSlot> & wins,
                                std::vector<TeacherSeqCache> & seqs) -> bool {
            seqs.resize(pref.size());
            std::vector<uint8_t> is_chat(pref.size(), 0);
            size_t n_short_total = 0;
            for (size_t i = 0; i < pref.size(); ++i) {
                if (slots[i] < 0) ++n_short_total;
            }
            size_t n_chat = 0;
            if (!chat_ids.empty() && opts.chat_mix_frac > 0.0 && n_short_total > 0) {
                const size_t max_chat = n_short_total >= 2 ? (n_short_total - 1) : (diagnostic ? 1 : 0);
                if (max_chat > 0) {
                    n_chat = std::min<size_t>(max_chat, std::max<size_t>(1, (size_t) std::llround((double) n_short_total * opts.chat_mix_frac)));
                    size_t s_ord = 0;
                    for (size_t i = 0; i < pref.size(); ++i) {
                        if (slots[i] >= 0) continue;
                        if ((((s_ord + 1) * n_chat) / n_short_total) > ((s_ord * n_chat) / n_short_total)) {
                            is_chat[i] = 1;
                        }
                        ++s_ord;
                    }
                }
            }
            size_t need = 0, n_short = 0;
            for (size_t i = 0; i < pref.size(); ++i) {
                if (slots[i] >= 0 || is_chat[i]) continue;
                need += (size_t) pref[i] + seq_len;
                ++n_short;
            }
            std::vector<llama_token> pool;
            std::vector<uint8_t> mask;
            if (need > 0) {
                for (size_t d : ids) {
                    pool.insert(pool.end(), docs[d].begin(), docs[d].end());
                    if (opts.tmask) mask.insert(mask.end(), doc_masks[d].begin(), doc_masks[d].end());
                }
                const size_t unique = pool.size();
                if (!unique) return false;
                if (unique < need) {
                    printf("[amp-kl-polish] WARNING: repeating %zu %s tokens to fill %zu positions\n",
                           unique, &seqs == &val_seqs ? "validation" : "training", need);
                    pool.resize(need);
                    if (opts.tmask) mask.resize(need);
                    for (size_t i = unique; i < need; ++i) {
                        pool[i] = pool[i - unique];
                        if (opts.tmask) mask[i] = mask[i - unique];
                    }
                }
            }
            size_t cursor = 0, ord = 0, chat_ord = 0;
            for (size_t i = 0; i < seqs.size(); ++i) {
                if (slots[i] >= 0) {
                    const DepthSlot & w = wins[(size_t) slots[i]];
                    if (!stage_slice(docs[w.doc], opts.tmask ? doc_masks[w.doc] : empty_mask, 0, w.start, seqs[i])) return false;
                } else if (is_chat[i]) {
                    // Align pass 0 of every chat session at position 0 when no deep prefix is required.
                    // In deep-tail mode (pref[i] > 0, e.g. nov preset loss_start=8192), prepend pref[i] tokens
                    // so chat windows are NOT masked out by loss_start.
                    const size_t c_idx = chat_ord % chat_ids.size();
                    const size_t pass  = chat_ord / chat_ids.size();
                    const auto & cdoc  = chat_docs[chat_ids[c_idx]];
                    const int32_t chat_pre = (pref[i] > 0) ? pref[i] : 0;
                    std::vector<llama_token> cwin;
                    if (cdoc.size() >= (size_t) seq_len) {
                        const size_t max_off = cdoc.size() - (size_t) seq_len;
                        const size_t off = (pass == 0 || max_off == 0) ? 0 : ((pass * (size_t) seq_len) % (max_off + 1));
                        cwin.assign(cdoc.begin() + (ptrdiff_t) off, cdoc.begin() + (ptrdiff_t) (off + (size_t) seq_len));
                    } else {
                        cwin.reserve((size_t) seq_len);
                        for (size_t step = 0; cwin.size() < (size_t) seq_len; ++step) {
                            const auto & src_d = chat_docs[chat_ids[(c_idx + step) % chat_ids.size()]];
                            if (src_d.empty()) break;
                            const size_t take = std::min(src_d.size(), (size_t) seq_len - cwin.size());
                            cwin.insert(cwin.end(), src_d.begin(), src_d.begin() + (ptrdiff_t) take);
                        }
                        if (cwin.size() < (size_t) seq_len) return false;
                    }
                    if (chat_pre > 0) {
                        std::vector<llama_token> cbuf;
                        cbuf.reserve((size_t) chat_pre + (size_t) seq_len);
                        if (!pool.empty()) {
                            const size_t poff = (chat_ord * (size_t) seq_len) % pool.size();
                            while (cbuf.size() < (size_t) chat_pre) {
                                const size_t pcur = (poff + cbuf.size()) % pool.size();
                                const size_t take = std::min(pool.size() - pcur, (size_t) chat_pre - cbuf.size());
                                cbuf.insert(cbuf.end(), pool.begin() + (ptrdiff_t) pcur, pool.begin() + (ptrdiff_t) (pcur + take));
                            }
                        } else {
                            for (size_t step = 0; cbuf.size() < (size_t) chat_pre; ++step) {
                                const auto & src_d = chat_docs[chat_ids[(c_idx + step) % chat_ids.size()]];
                                if (src_d.empty()) break;
                                const size_t take = std::min(src_d.size(), (size_t) chat_pre - cbuf.size());
                                cbuf.insert(cbuf.end(), src_d.begin(), src_d.begin() + (ptrdiff_t) take);
                            }
                        }
                        if (cbuf.size() < (size_t) chat_pre) return false;
                        cbuf.insert(cbuf.end(), cwin.begin(), cwin.end());
                        if (!stage_slice(cbuf, empty_mask, 0, chat_pre, seqs[i])) return false;
                    } else {
                        if (!stage_slice(cwin, empty_mask, 0, 0, seqs[i])) return false;
                    }
                    ++chat_ord;
                } else {
                    const size_t gap = n_short > 1 ? (pool.size() - need) * ord / (n_short - 1) : 0;
                    if (!stage_slice(pool, mask, cursor + gap, pref[i], seqs[i])) return false;
                    cursor += (size_t) pref[i] + seq_len;
                    ++ord;
                }
            }
            if (!run_teacher_batches(seqs)) return false;
            if (n_chat > 0) {
                printf("[amp-kl-polish] chat-mix (%s): %zu/%zu sequences from chat corpus (aligned at pos 0 on pass 0)\n",
                       &seqs == &val_seqs ? "val" : "train", n_chat, seqs.size());
            }
            return true;
        };
        if ((!diagnostic && !collect_side(train_docs, chat_train_docs, train_pref, train_dslot, train_dwins, train_seqs)) ||
            !collect_side(val_docs, chat_val_docs, val_pref, val_dslot, val_dwins, val_seqs)) {
            llama_free(tctx);
            llama_model_free(tmodel);
            sum.error_msg = "teacher forward failed during KL polish Pass A";
            return sum;
        }
        // Interleave training windows across corpus regions so each multi-seq AdamW step mixes domains evenly.
        if (train_seqs.size() > 1) {
            const size_t n_tr = train_seqs.size();
            const size_t sps_mix = std::max<size_t>(1, (size_t) opts.seqs_per_step);
            const size_t stride_b = std::max<size_t>(1, n_tr / sps_mix);
            std::vector<TeacherSeqCache> mixed;
            mixed.reserve(n_tr);
            for (size_t off = 0; off < stride_b; ++off) {
                for (size_t p = off; p < n_tr; p += stride_b) {
                    mixed.push_back(std::move(train_seqs[p]));
                }
            }
            train_seqs = std::move(mixed);
        }
        if (!diagnostic && (!opts.guard_text_path.empty() || !opts.guard_text.empty())) {
            std::string gtext = opts.guard_text;
            if (!opts.guard_text_path.empty()) {
                std::ifstream gfs(opts.guard_text_path, std::ios::binary);
                gtext.assign((std::istreambuf_iterator<char>(gfs)), std::istreambuf_iterator<char>());
            }
            if (!gtext.empty()) {
                std::vector<std::vector<llama_token>> gdummy;
                std::vector<llama_token> gtoks;
                amp_tokenize_calib_docs_preserving_controls(
                    vocab, amp_split_calib_text_docs_with_delims(gtext), gdummy, gtoks);
                const int64_t n_gseq = std::max<int64_t>(1, opts.guard_tokens / seq_len);
                // A guard window copied from the training documents cannot reveal overfitting. Spans stay several per
                // window so a copied window that straddles a document boundary still scores as a copy.
                const size_t guard_span = (size_t) std::clamp<int64_t>(seq_len / 4, 8, 32);
                std::unordered_set<uint64_t> train_spans;
                for (size_t d : train_docs) amp_polish_add_token_spans(docs[d], guard_span, train_spans);
                for (size_t d : chat_train_docs) amp_polish_add_token_spans(chat_docs[d], guard_span, train_spans);
                size_t guard_overlap_skipped = 0;
                for (int64_t off = 0; off + seq_len <= (int64_t) gtoks.size() && (int64_t) guard_seqs.size() < n_gseq; off += seq_len) {
                    std::vector<llama_token> window(gtoks.begin() + off, gtoks.begin() + off + seq_len);
                    if (amp_polish_token_span_overlap(window, guard_span, train_spans) > 0.25) {
                        ++guard_overlap_skipped;
                        continue;
                    }
                    guard_seqs.emplace_back();
                    guard_seqs.back().toks = std::move(window);
                }
                if (guard_overlap_skipped) {
                    printf("[amp-kl-polish] Guard: skipped %zu window(s) that copy training documents\n", guard_overlap_skipped);
                }
                if (!guard_seqs.empty()) {
                    AmpGpuF32ToF16Caster f16_caster;
                    uint64_t f16_gpu_seqs = 0;
                    const std::vector<llama_token> empty_pref;
                    const int32_t g_eff_b = effective_ctx_eval_batch(tctx, t_eval_batch, seq_len, 0);
                    std::vector<float> pack_buf;
                    for (size_t off = 0; off < guard_seqs.size(); off += (size_t) g_eff_b) {
                        const size_t end = std::min(guard_seqs.size(), off + (size_t) g_eff_b);
                        std::vector<const std::vector<llama_token> *> pref_ptrs(end - off, &empty_pref);
                        std::vector<const std::vector<llama_token> *> tok_ptrs;
                        tok_ptrs.reserve(end - off);
                        for (size_t j = off; j < end; ++j) tok_ptrs.push_back(&guard_seqs[j].toks);
                        if (!decode_eval_batch(tctx, tbatch, pref_ptrs, tok_ptrs, seq_len)) continue;
                        for (size_t bi = 0; bi < end - off; ++bi) {
                            auto & gs = guard_seqs[off + bi];
                            const int32_t base_i = (int32_t) (bi * (size_t) seq_len);
                            const float * lg0 = llama_get_logits_ith(tctx, base_i);
                            bool valid = (lg0 != nullptr);
                            bool contig = valid;
                            for (int32_t k = 1; valid && k < seq_len; ++k) {
                                const float * lgk = llama_get_logits_ith(tctx, base_i + k);
                                if (!lgk) { valid = false; break; }
                                if (lgk != lg0 + (size_t) k * (size_t) n_vocab) contig = false;
                            }
                            if (!valid) {
                                gs.teacher_logits_f16.clear();
                                continue;
                            }
                            const float * src_ptr = lg0;
                            if (!contig) {
                                pack_buf.resize((size_t) seq_len * (size_t) n_vocab);
                                for (int32_t k = 0; k < seq_len; ++k) {
                                    std::memcpy(pack_buf.data() + (size_t) k * (size_t) n_vocab,
                                                llama_get_logits_ith(tctx, base_i + k),
                                                (size_t) n_vocab * sizeof(float));
                                }
                                src_ptr = pack_buf.data();
                            }
                            gs.teacher_logits_f16.resize((size_t) seq_len * (size_t) n_vocab);
                            bool used_gpu = false;
                            if (!f16_caster.convert(src_ptr, gs.teacher_logits_f16.data(), seq_len, n_vocab, !opts.cpu_only, &used_gpu)) {
                                gs.teacher_logits_f16.clear();
                            } else if (used_gpu) {
                                ++f16_gpu_seqs;
                            }
                        }
                    }
                    f16_caster.release();
                    printf("[amp-kl-polish] Guard Pass A: cached FP16 full-vocab teacher logits for %zu general-domain seqs (%lld tokens, batch=%d, gpu_f16=%llu/%zu, max_regress=%.2f%%)\n",
                           guard_seqs.size(), (long long) (guard_seqs.size() * (size_t) seq_len), g_eff_b,
                           (unsigned long long) f16_gpu_seqs, guard_seqs.size(), opts.guard_max_regress_pct);
                }
            }
        }
        if (!diagnostic && (!opts.guard_coding_text_path.empty() || !opts.guard_coding_text.empty())) {
            std::string ctext = opts.guard_coding_text;
            if (!opts.guard_coding_text_path.empty()) {
                std::ifstream cfs(opts.guard_coding_text_path, std::ios::binary);
                ctext.assign((std::istreambuf_iterator<char>(cfs)), std::istreambuf_iterator<char>());
            }
            if (ctext.size() < 256) {
                llama_free(tctx);
                llama_model_free(tmodel);
                sum.error_msg = "coding guard corpus is unreadable or shorter than 256 bytes";
                return sum;
            }
            std::vector<std::vector<llama_token>> cdummy;
            std::vector<llama_token> ctoks;
            amp_tokenize_calib_docs_preserving_controls(
                vocab, amp_split_calib_text_docs_with_delims(ctext), cdummy, ctoks);
            const int64_t n_cseq = std::max<int64_t>(1, opts.guard_coding_tokens / seq_len);
            const size_t c_span = (size_t) std::clamp<int64_t>(seq_len / 4, 8, 32);
            std::unordered_set<uint64_t> c_train_spans;
            for (size_t d : train_docs) amp_polish_add_token_spans(docs[d], c_span, c_train_spans);
            for (size_t d : chat_train_docs) amp_polish_add_token_spans(chat_docs[d], c_span, c_train_spans);
            size_t c_overlap_skipped = 0;
            for (int64_t off = 0; off + seq_len <= (int64_t) ctoks.size() && (int64_t) coding_guard_seqs.size() < n_cseq; off += seq_len) {
                std::vector<llama_token> window(ctoks.begin() + off, ctoks.begin() + off + seq_len);
                if (amp_polish_token_span_overlap(window, c_span, c_train_spans) > 0.25) {
                    ++c_overlap_skipped;
                    continue;
                }
                coding_guard_seqs.emplace_back();
                coding_guard_seqs.back().toks = std::move(window);
            }
            if (c_overlap_skipped) {
                printf("[amp-kl-polish] Coding guard: skipped %zu window(s) overlapping training documents\n", c_overlap_skipped);
            }
            if (coding_guard_seqs.empty()) {
                llama_free(tctx);
                llama_model_free(tmodel);
                sum.error_msg = "coding guard corpus produced 0 non-overlapping sequences of length " + std::to_string(seq_len);
                return sum;
            }
            const std::vector<llama_token> empty_pref;
            const int32_t c_eff_b = effective_ctx_eval_batch(tctx, t_eval_batch, seq_len, 0);
            std::vector<const float *> c_lptrs((size_t) seq_len, nullptr);
            for (size_t off = 0; off < coding_guard_seqs.size(); off += (size_t) c_eff_b) {
                const size_t end = std::min(coding_guard_seqs.size(), off + (size_t) c_eff_b);
                std::vector<const std::vector<llama_token> *> pref_ptrs(end - off, &empty_pref);
                std::vector<const std::vector<llama_token> *> tok_ptrs;
                tok_ptrs.reserve(end - off);
                for (size_t j = off; j < end; ++j) tok_ptrs.push_back(&coding_guard_seqs[j].toks);
                if (!decode_eval_batch(tctx, tbatch, pref_ptrs, tok_ptrs, seq_len)) {
                    llama_free(tctx);
                    llama_model_free(tmodel);
                    sum.error_msg = "teacher forward failed on coding guard corpus";
                    return sum;
                }
                for (size_t bi = 0; bi < end - off; ++bi) {
                    const int32_t base_i = (int32_t) (bi * (size_t) seq_len);
                    for (int32_t k = 0; k < seq_len; ++k) c_lptrs[(size_t) k] = llama_get_logits_ith(tctx, base_i + k);
                    if (!extract_teacher_logits_into(c_lptrs, coding_guard_seqs[off + bi])) {
                        llama_free(tctx);
                        llama_model_free(tmodel);
                        sum.error_msg = "teacher top-k extraction failed on coding guard corpus";
                        return sum;
                    }
                }
            }
            if ((int64_t) coding_guard_seqs.size() < n_cseq) {
                fprintf(stderr, "[amp-kl-polish] WARNING: coding guard corpus yielded %zu/%lld requested sequences of length %d\n",
                        coding_guard_seqs.size(), (long long) n_cseq, seq_len);
            }
            printf("[amp-kl-polish] Coding Guard Pass A: cached top-%d teacher logits for %zu coding/agentic seqs (%lld tokens, kl_guard=%d tol=+%.2f%%, flip90_guard=%d tol=+%.4f)\n",
                   teacher_topk, coding_guard_seqs.size(), (long long) (coding_guard_seqs.size() * (size_t) seq_len),
                   opts.guard_coding_kl ? 1 : 0, 100.0 * opts.guard_coding_kl_tol,
                   opts.guard_coding_flip_p90 ? 1 : 0, opts.guard_coding_flip_p90_tol);
        }
        llama_free(tctx);
        llama_model_free(tmodel);
        if (opts.tmask) {
            uint64_t n_tr_tgt = 0, n_va_tgt = 0;
            for (const auto & sq : train_seqs) n_tr_tgt += amp_tmask_count(sq.tgt, 0, sq.tgt.size());
            for (const auto & sq : val_seqs)   n_va_tgt += amp_tmask_count(sq.tgt, 0, sq.tgt.size());
            if ((!diagnostic && n_tr_tgt == 0) || n_va_tgt == 0) {
                sum.error_msg = "KL polish --tmask: " + std::string(!diagnostic && n_tr_tgt == 0 ? "train" : "validation") +
                                " windows hold no model-written positions";
                return sum;
            }
            if (!diagnostic) tm_train_w = (float) ((double) train_seqs.size() * (double) seq_len / (double) n_tr_tgt);
            printf("[amp-kl-polish] TMASK ENGAGED: %llu/%zu train and %llu/%zu val positions are model-written; train weight %.4f\n",
                   (unsigned long long) n_tr_tgt, train_seqs.size() * (size_t) seq_len,
                   (unsigned long long) n_va_tgt, val_seqs.size() * (size_t) seq_len, (double) tm_train_w);
            fflush(stdout);
        }
        printf("[amp-kl-polish] Pass A done: cached top-%d teacher logits for %zu train (%lld deep) + %zu val (%lld deep) seqs (max_ctx=%d, teacher freed)\n",
               teacher_topk, train_seqs.size(), (long long) n_train_deep, val_seqs.size(), (long long) n_val_deep, max_ctx);
        fflush(stdout);
    }

    // ---------------------------------------------------------------------------------------------
    // Pass B: Load Quantized Student, Optimize 1D Norms + FP16 Row Scales via Exact Forward KL!
    // ---------------------------------------------------------------------------------------------
    std::unordered_set<std::string> student_tensor_names = s_src.tensor_names;
    std::unordered_set<int32_t>     ssm_layer_indices;
    auto parse_blk_idx = [](const std::string & nm) -> int32_t {
        if (nm.rfind("blk.", 0) != 0) return -1;
        size_t pos = 4;
        if (pos >= nm.size() || nm[pos] < '0' || nm[pos] > '9') return -1;
        int32_t idx = 0;
        while (pos < nm.size() && nm[pos] >= '0' && nm[pos] <= '9') {
            if (idx > (INT32_MAX - 9) / 10) return -1;
            idx = idx * 10 + (nm[pos] - '0');
            ++pos;
        }
        return (pos < nm.size() && nm[pos] == '.') ? idx : -1;
    };
    for (const auto & s : student_tensor_names) {
        if (s.find("ssm_") != std::string::npos) {
            const int32_t bi = parse_blk_idx(s);
            if (bi >= 0) ssm_layer_indices.insert(bi);
        }
    }
    auto is_param_skipped = [&](const std::string & wn) -> bool {
        if (s_src.ple_exclusive_names.count(wn) > 0) return true;
        const int32_t layer = parse_blk_idx(wn);
        if (layer >= 0 && layer < opts.min_layer) return true;
        if (opts.ffn_only) {
            // Polish ONLY token-local exact-gradient FFN blocks (ffn_* + post_attention_norm)
            if (wn.find("ffn_") != std::string::npos || wn.find("post_attention_norm") != std::string::npos) {
                return false;
            }
            return true;
        }
        if (opts.freeze_output_norm && wn.find("output_norm") != std::string::npos) return true;
        if (opts.min_layer > 0) {
            // Polish only blk.N.* with N >= min_layer (plus non-block tensors such as output_norm).
            const int32_t bi = parse_blk_idx(wn);
            if (bi >= 0 && bi < opts.min_layer) return true;
        }
        if (opts.skip_ssm_layers) {
            if (wn.find("ssm_") != std::string::npos ||
                wn.find("attn_qkv") != std::string::npos ||
                wn.find("attn_gate") != std::string::npos) {
                return true;
            }
            if (wn.find("attn_norm") != std::string::npos) {
                const int32_t bi = parse_blk_idx(wn);
                if (bi >= 0 && ssm_layer_indices.count(bi) > 0) return true;
            }
            { // every projection of a recurrent (ssm_*) block, e.g. NemoChonk GDP attn_q/k/v/output
                const int32_t bi = parse_blk_idx(wn);
                if (bi >= 0 && ssm_layer_indices.count(bi) > 0 &&
                    (wn.find(".attn_q.") != std::string::npos || wn.find(".attn_k.") != std::string::npos ||
                     wn.find(".attn_v.") != std::string::npos || wn.find(".attn_output.") != std::string::npos)) {
                    return true;
                }
            }
        }
        return false;
    };
    if (!opts.tmask && loss_start > 0) {
        uint64_t n_tr_ls = 0, n_va_ls = 0;
        for (const auto & sq : train_seqs) {
            const int32_t pre = (int32_t) sq.prefix_toks.size();
            for (int32_t k = 0; k < seq_len; ++k) if (pre + k >= loss_start) ++n_tr_ls;
        }
        for (const auto & sq : val_seqs) {
            const int32_t pre = (int32_t) sq.prefix_toks.size();
            for (int32_t k = 0; k < seq_len; ++k) if (pre + k >= loss_start) ++n_va_ls;
        }
        if (n_tr_ls > 0) {
            tm_train_w = (float) ((double) train_seqs.size() * (double) seq_len / (double) n_tr_ls);
        }
        printf("[amp-kl-polish] DEEP-TAIL LOSS_START=%d (max_ctx=%d): %llu/%zu train and %llu/%zu val positions scored (weight=%.4f)\n",
               loss_start, max_ctx,
               (unsigned long long) n_tr_ls, train_seqs.size() * (size_t) seq_len,
               (unsigned long long) n_va_ls, val_seqs.size() * (size_t) seq_len, (double) tm_train_w);
    }
    auto is_row_scale_eligible = [&](const std::string & wn, const ggml_tensor * wt, int64_t M, int64_t K) -> bool {
        if (!opts.polish_row_scales || !wt || is_param_skipped(wn)) return false;
        if (wn == "token_embd.weight") return false;
        if (opts.freeze_output && wn == "output.weight") return false;
        // [HILO] the .hi / .lo tiers of a row-split weight are frozen: the tape passes only their activation gradient
        if (wn.size() > 3 && (wn.compare(wn.size() - 3, 3, ".hi") == 0 || wn.compare(wn.size() - 3, 3, ".lo") == 0)) return false;
        return polish_is_row_scale_type(wt->type) && wt->ne[3] <= 1 && M > 0 && K > 0 && (M % 16) == 0;
    };
    uint32_t static_norms_eligible  = 0;
    uint32_t static_scales_eligible = 0;
    uint32_t static_biases_eligible = 0;
    uint32_t static_non_router_biases_eligible = 0;
    int32_t  scanned_max_blk_idx    = -1;
    std::vector<std::string> router_bias_names;
    {
        const std::vector<std::string> & scan_paths = s_src.base_split_paths.empty()
            ? std::vector<std::string>{ opts.student_gguf_path }
            : s_src.base_split_paths;
        std::unordered_set<std::string> seen_norm_req, seen_scale_req, seen_bias_req;
        for (const std::string & spath : scan_paths) {
            struct ggml_context * ctx_s = nullptr;
            struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&ctx_s };
            struct gguf_context * gf_s = gguf_init_from_file(spath.c_str(), gp);
            if (!gf_s || !ctx_s) {
                if (gf_s) gguf_free(gf_s);
                if (ctx_s) ggml_free(ctx_s);
                continue;
            }
            const int64_t n_t = gguf_get_n_tensors(gf_s);
            for (int64_t ti = 0; ti < n_t; ++ti) {
                const char * raw_nm = gguf_get_tensor_name(gf_s, ti);
                if (!raw_nm || !raw_nm[0]) continue;
                const std::string wn = GraphInspector::canonical_tensor_name(raw_nm);
                const int32_t bi = parse_blk_idx(wn);
                if (bi > scanned_max_blk_idx) scanned_max_blk_idx = bi;
                if (is_param_skipped(wn)) continue;
                const ggml_tensor * wt = ggml_get_tensor(ctx_s, raw_nm);
                if (!wt) continue;
                if (opts.polish_norms && wt->ne[1] == 1 && wt->ne[2] == 1 && wt->ne[3] == 1 &&
                    (wt->type == GGML_TYPE_F32 || wt->type == GGML_TYPE_F16 || wt->type == GGML_TYPE_BF16) &&
                    wn.find("norm") != std::string::npos) {
                    if (seen_norm_req.insert(wn).second) ++static_norms_eligible;
                }
                if (opts.polish_biases && amp_polish_is_bias_tensor(wn, wt, opts.polish_bias_pattern)) {
                    if (seen_bias_req.insert(wn).second) {
                        ++static_biases_eligible;
                        if (wn.find("ffn_exp_probs_b") != std::string::npos) {
                            router_bias_names.push_back(wn);
                        } else {
                            ++static_non_router_biases_eligible;
                        }
                    }
                }
                if (is_row_scale_eligible(wn, wt, wt->ne[1], wt->ne[0])) {
                    if (seen_scale_req.insert(wn).second) ++static_scales_eligible;
                }
            }
            gguf_free(gf_s);
            ggml_free(ctx_s);
        }
    }
    const int32_t scanned_n_layers = (scanned_max_blk_idx >= 0) ? (scanned_max_blk_idx + 1) : 0;
    sum.n_norms_requested  = opts.polish_norms ? static_norms_eligible : 0u;
    sum.n_biases_requested = opts.polish_biases ? static_biases_eligible : 0u;
    sum.n_scales_requested = opts.polish_row_scales ? static_scales_eligible : 0u;
    const bool norm_mult_mode = (opts.norm_mode == AMP_POLISH_NORM_MULT);
    if (opts.polish_biases && !router_bias_names.empty()) {
        printf("[amp-kl-polish] NOTE: %zu matched router bias tensor(s) (e.g. '%s') feed non-differentiable top-k routing; "
               "no fake gradients will be emitted\n",
               router_bias_names.size(), router_bias_names[0].c_str());
    }
    std::unordered_set<std::string> scales_requested_names;

    const float max_delta_clamp = (float) std::clamp(opts.max_scale_delta, 0.01, 0.50);

    const double eff_vram_budget = (opts.vram_budget_gib > 0.0 && opts.polish_vram_cap_gib > 0.0)
        ? std::min(opts.vram_budget_gib, opts.polish_vram_cap_gib)
        : ((opts.vram_budget_gib > 0.0) ? opts.vram_budget_gib : opts.polish_vram_cap_gib);
    const AmpPolishStreamPlan stream_plan = amp_plan_polish_streaming(
        s_size, scanned_n_layers, n_vocab, seq_len, eff_vram_budget > 0.0 ? eff_vram_budget : 20.0);
    if (stream_plan.use_host_weight_stream) {
        printf("[amp-kl-polish] Streaming planner: model %.2f GiB exceeds %.1f GiB cap -> host-streamed weights + chunked vocab (%d tok/chunk)\n",
               (double) s_size / 1073741824.0, eff_vram_budget, stream_plan.vocab_chunk_tokens);
    }
    const int32_t s_ngl = (opts.n_gpu_layers >= 0)
        ? (opts.cpu_only ? 0 : opts.n_gpu_layers)
        : amp_estimate_auto_ngl(opts.student_gguf_path, s_size, opts.cpu_only, eff_vram_budget,
                                3.0 + ((pdepth || max_ctx > 4608) ? amp_depth_kv_cache_gib(opts.student_gguf_path, max_ctx, 4.0) : 0.0));

    llama_model_params smp = llama_model_default_params();
    smp.n_gpu_layers    = s_ngl;
    smp.load_mode       = LLAMA_LOAD_MODE_NONE; // Writable host buffers when partially offloaded so in-place norm/scale updates are safe!
    smp.use_extra_bufts = false;                // Keep raw unrepacked weights (CPU_REPACK crashes init_moe_bucket_splits and breaks tape dequant)

    printf("[amp-kl-polish] Pass B: loading student '%s' (splits=%zu, ngl=%d, loss=%s, steps=%d, sps=%d, train_seqs=%zu, val_seqs=%zu, gdn_grad=%s, strict_tape=%s, lr_norms=%.3g, lr_scales=%.3g, warmup=%d)...\n",
           opts.student_gguf_path.c_str(), s_src.split_paths.size(), s_ngl, polish_loss_name(opts.loss_type),
           opts.n_steps, opts.seqs_per_step, train_seqs.size(), val_seqs.size(),
           opts.enable_gdn_grad ? "ON" : "OFF",
           opts.strict_tape ? "ON" : "OFF", opts.lr_norms, opts.lr_scales, opts.warmup_steps);
    fflush(stdout);

    llama_model * smodel = amp_load_model_with_sources(s_src, smp);
    if (!smodel) {
        sum.error_msg = "failed loading student model for KL polish";
        return sum;
    }

    if (llama_vocab_n_tokens(llama_model_get_vocab(smodel)) != n_vocab) {
        llama_model_free(smodel);
        sum.error_msg = "KL polish requires matching teacher and student vocabularies";
        return sum;
    }

    AmpReverseTape tape;
    tape.set_allowed_weights(student_tensor_names);
    tape.set_polish_mode(true);
    tape.set_use_cuda(!opts.cpu_only && !(opts.fd_check_seqs > 0 && std::getenv("AMP_TAPE_CPU_BWD")));
    tape.set_n_threads(nt);
    tape.set_n_vocab(n_vocab);
    if (pdepth || max_ctx > 4608) {
        // Deep K/V views (including nov preset deep_ctx=12288 on wide-KV models) exceed the default 16.8M-elem capture cap;
        // scale the cap from max_ctx * KV width within half of free host RAM.
        const uint64_t av = get_available_host_ram_bytes();
        const uint64_t budget = (av > 0) ? av / 2u : (8ULL << 30);
        const int64_t kv_w_est = std::max<int64_t>(4096LL, (int64_t) llama_model_n_embd(smodel));
        const int64_t base_cap = std::max<int64_t>(16777216LL, (int64_t) max_ctx * kv_w_est);
        tape.set_capture_limits(base_cap, budget);
        printf("[amp-kl-polish] deep-context tape: max_ctx=%d base_cap=%lld elems, large-node capture budget %.2f GiB/sequence\n",
               max_ctx, (long long) base_cap, (double) budget / 1073741824.0);
    }
    tape.set_enable_gdn_grad(opts.enable_gdn_grad);
    tape.set_strict_unhandled(opts.strict_tape);
    tape.set_parallel_logit_grad(true);
    tape.set_profile_first_seq(true);
    tape.set_need_linear_y_fn([&](const std::string & wn, const ggml_tensor * wt) -> bool {
        if (!wt || !is_row_scale_eligible(wn, wt, wt->ne[1], wt->ne[0])) {
            return false;
        }
        scales_requested_names.insert(wn);
        return true;
    });

    const bool fd_mode_early = opts.fd_check_seqs > 0;
    const int32_t req_s_eval_batch = fd_mode_early ? 1 : amp_polish_eval_batch_size();
    int32_t s_eval_batch = compute_safe_eval_batch(req_s_eval_batch, seq_len, n_vocab, opts.cpu_only);
    const int32_t req_s_student_batch = amp_polish_student_batch_env();
    int32_t s_student_batch = compute_safe_student_batch(
        req_s_student_batch, smodel, max_ctx, seq_len, n_vocab, opts.cpu_only, fd_mode_early);
    int32_t s_max_batch = std::max<int32_t>(s_eval_batch, s_student_batch);
    const bool trial_reuse_on = amp_polish_trial_reuse_enabled();
    const int32_t s_ctx_cap = std::max<int32_t>(max_ctx, s_max_batch * seq_len);
    llama_context_params scp = llama_context_default_params();
    scp.n_seq_max         = (uint32_t) s_max_batch;
    scp.kv_unified        = (s_max_batch > 1);
    scp.n_ctx             = (uint32_t) s_ctx_cap;
    scp.n_batch           = (uint32_t) (s_max_batch * seq_len);
    scp.n_ubatch          = (uint32_t) (s_max_batch * seq_len);
    scp.n_threads         = nt;
    scp.n_threads_batch   = nt;
    scp.type_k            = GGML_TYPE_F32; // Matches Pass A teacher & enables exact KV SET_ROWS/VIEW backprop!
    scp.type_v            = GGML_TYPE_F32;
    scp.sj_kvarn_bits_k   = 0;
    scp.sj_kvarn_bits_v   = 0;
    scp.op_offload        = false;
    scp.moe_cache_size    = SIZE_MAX;
    scp.flash_attn_type   = opts.fd_no_fa ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
    scp.cb_eval           = AmpReverseTape::eval_callback;
    scp.cb_eval_user_data = &tape;

    llama_context * sctx = llama_init_from_model(smodel, scp);
    if (!sctx && !opts.fd_no_fa) {
        scp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        sctx = llama_init_from_model(smodel, scp);
    }
    if (!sctx && s_max_batch > 1) {
        fprintf(stderr, "[amp-kl-polish] WARNING: student context init failed at max_batch=%d (eval=%d student=%d); retrying with batch=1\n",
                s_max_batch, s_eval_batch, s_student_batch);
        s_eval_batch    = 1;
        s_student_batch = 1;
        s_max_batch     = 1;
        scp.n_seq_max   = 1;
        scp.kv_unified  = false;
        scp.n_ctx       = (uint32_t) max_ctx;
        scp.n_batch     = (uint32_t) seq_len;
        scp.n_ubatch    = (uint32_t) seq_len;
        scp.flash_attn_type = opts.fd_no_fa ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
        sctx = llama_init_from_model(smodel, scp);
        if (!sctx && !opts.fd_no_fa) {
            scp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            sctx = llama_init_from_model(smodel, scp);
        }
    }
    if (!sctx) {
        llama_model_free(smodel);
        sum.error_msg = "failed creating student context for KL polish";
        return sum;
    }
    const bool copy_free_effective = !opts.cpu_only && amp_polish_gpu_tape_enabled() && AmpReverseTape::copy_free_tape_env_enabled();
    printf("[amp-kl-polish] Pass B: eval_batch=%d student_batch=%d copy_free=%s (n_ctx=%u n_ubatch=%u n_seq_max=%u) trial_reuse=%s\n",
           s_eval_batch, s_student_batch,
           copy_free_effective ? "ON" : "OFF",
           llama_n_ctx(sctx), llama_n_ubatch(sctx), llama_n_seq_max(sctx),
           trial_reuse_on ? "ON" : "OFF");
    fflush(stdout);

    std::unordered_map<std::string, NormParamState>     norm_params;
    std::unordered_map<std::string, NormParamState>     bias_params;
    std::unordered_map<std::string, RowScaleParamState> scale_params;
    std::unordered_map<std::string, AmpInputScaleState> input_scale_params;
    std::unordered_map<std::string, std::vector<float>> input_scale_start;
    std::unordered_map<std::string, std::vector<float>> input_scale_step_dir;
    std::unordered_map<std::string, ggml_tensor *>      input_scale_tensors;
    std::unordered_map<std::string, std::vector<float>> input_scale_w0_f32;
    const float max_in_delta_clamp = (float) std::clamp(opts.max_input_scale_delta, 1e-4, 2.0);
    auto push_input_scale_live = [&](const std::string & nm, const AmpInputScaleState & st) {
        if (!st.foldable) return;
        auto wit = input_scale_w0_f32.find(nm);
        auto tit = input_scale_tensors.find(nm);
        if (wit != input_scale_w0_f32.end() && tit != input_scale_tensors.end() && tit->second) {
            std::vector<float> wf = wit->second;
            amp_polish_fold_input_scales_f32(wf.data(), st.M, st.K, st.delta.data(), max_in_delta_clamp);
            ggml_backend_tensor_set(tit->second, wf.data(), 0, wf.size() * sizeof(float));
        }
    };

    // Live tensors contain the rounded headers. A cached FP16 W0 times exp(delta) would give a different dX.
    const kld_topk::sampler_params val_sp = make_polish_sampler(opts);
    AmpKlPolishOptions kl_eval_opts = opts;
    kl_eval_opts.loss_type = AMP_POLISH_KL;
    kl_eval_opts.margin_w  = 0.0;
    kl_eval_opts.tail_weight_beta = 0.0;
    kl_eval_opts.tail_margin_w    = 0.0;
    AmpKlPolishOptions kl_mass_eval_opts = opts;
    kl_mass_eval_opts.loss_type = AMP_POLISH_KL_TOPK_MASS;
    kl_mass_eval_opts.margin_w  = 0.0;
    kl_mass_eval_opts.tail_weight_beta = 0.0;
    kl_mass_eval_opts.tail_margin_w    = 0.0;

    // Precompute mean-1.0 normalized high-confidence tail weights for train and val pools.
    auto build_pool_tail_weights = [&](const std::vector<TeacherSeqCache> & seqs,
                                       bool apply_tmask,
                                       bool apply_loss_start,
                                       std::vector<std::vector<float>> & out_seq_w) -> double {
        out_seq_w.assign(seqs.size(), {});
        if (!(opts.tail_weight_beta > 0.0) || seqs.empty()) return 1.0;
        std::vector<double> p0_flat;
        std::vector<uint8_t> act_flat;
        p0_flat.reserve(seqs.size() * (size_t) seq_len);
        act_flat.reserve(seqs.size() * (size_t) seq_len);
        for (const auto & sq : seqs) {
            const int32_t pre_len = (int32_t) sq.prefix_toks.size();
            for (int32_t t = 0; t < seq_len; ++t) {
                const bool tm_ok = !apply_tmask || (t < (int32_t) sq.tgt.size() && sq.tgt[(size_t) t]);
                const bool ls_ok = !apply_loss_start || (loss_start <= 0) || (pre_len + t >= loss_start);
                const double p0 = (t < (int32_t) sq.pos.size() && !sq.pos[(size_t) t].probs.empty())
                    ? (double) sq.pos[(size_t) t].probs[0]
                    : 0.0;
                p0_flat.push_back(p0);
                act_flat.push_back((tm_ok && ls_ok) ? 1u : 0u);
            }
        }
        std::vector<float> flat_w;
        const double inv_mean = amp_polish_normalize_tail_weights(
            p0_flat, &act_flat, opts.tail_weight_beta, opts.tail_weight_tau, opts.tail_weight_temp, flat_w);
        size_t off = 0;
        for (size_t si = 0; si < seqs.size(); ++si) {
            out_seq_w[si].assign(flat_w.begin() + (ptrdiff_t) off, flat_w.begin() + (ptrdiff_t) (off + (size_t) seq_len));
            off += (size_t) seq_len;
        }
        return inv_mean;
    };
    std::vector<std::vector<float>> train_tail_w, val_tail_w;
    const double train_tail_inv_mean = build_pool_tail_weights(train_seqs, opts.tmask, true, train_tail_w);
    const double val_tail_inv_mean   = build_pool_tail_weights(val_seqs,   opts.tmask, false, val_tail_w);
    if (opts.tail_weight_beta > 0.0) {
        printf("[amp-kl-polish] Tail-weight objective ENGAGED: beta=%.2f tau=%.2f temp=%.3f train_inv_mean=%.4f val_inv_mean=%.4f tail_margin_w=%.3f\n",
               opts.tail_weight_beta, opts.tail_weight_tau, opts.tail_weight_temp,
               train_tail_inv_mean, val_tail_inv_mean, opts.tail_margin_w);
    }

    auto build_cuda_targets_for_seq = [&](const TeacherSeqCache & seq_in, int32_t n_tok_in, int32_t n_vocab_in,
                                          AmpReverseTape::CudaLogitTargets & out,
                                          const std::vector<float> * seq_tail_w = nullptr) -> bool {
        // Every loss without a kernel mode below takes the CPU path, never a forward-KL stand-in.
        switch (opts.loss_type) {
            case AMP_POLISH_KL: case AMP_POLISH_SYM_KL: case AMP_POLISH_KL_TOPK_MASS: case AMP_POLISH_KL_P999:
            case AMP_POLISH_KL_EAR100: case AMP_POLISH_EAR100: case AMP_POLISH_EAR50: case AMP_POLISH_SAMPLER_KL:
            case AMP_POLISH_SOFT_EAR20:
                break;
            default:
                return false;
        }
        if (opts.margin_w > 0.0 || opts.tail_margin_w > 0.0 || n_tok_in != (int32_t) seq_in.pos.size()) return false;
        out.n_tok        = n_tok_in;
        out.n_vocab      = n_vocab_in;
        out.mode         = (opts.loss_type == AMP_POLISH_SOFT_EAR20) ? 4
                         : (opts.loss_type == AMP_POLISH_KL_EAR100) ? 2
                         : (opts.loss_type == AMP_POLISH_EAR100 || opts.loss_type == AMP_POLISH_EAR50) ? 1
                         : (opts.loss_type == AMP_POLISH_SYM_KL) ? 3 : 0;
        out.rev_kl_w     = (opts.loss_type == AMP_POLISH_SYM_KL) ? opts.rev_kl_w : 0.0;
        out.inv_temp     = 1.0;
        out.smooth_eps   = std::max(1e-7, opts.ear_smooth_eps);
        out.hybrid_ear_w = std::max(0.0, opts.hybrid_ear_w);
        out.hybrid_ear_n = 100;
        out.offsets.assign((size_t) n_tok_in + 1u, 0);
        out.kl_counts.clear();
        if (out.mode == 2) out.kl_counts.resize((size_t) n_tok_in, 0);
        out.ids.clear();
        out.probs.clear();
        out.p_tail.resize((size_t) n_tok_in, 0.0f);
        out.soft_k = 0;
        out.soft_theta_t.clear();
        out.soft_logits_shifted.clear();
        out.soft_anchor_offsets.clear();
        out.soft_anchor_ids.clear();
        out.soft_anchor_probs.clear();
        out.soft_anchor_p_tail.clear();

        const kld_topk::sampler_params sp_loc = make_polish_sampler(opts);
        if (opts.loss_type == AMP_POLISH_SAMPLER_KL || opts.loss_type == AMP_POLISH_SOFT_EAR20) {
            out.inv_temp = 1.0 / sp_loc.temp;
        }
        if (opts.loss_type == AMP_POLISH_SOFT_EAR20) {
            const int32_t k_soft = std::min<int32_t>(sp_loc.top_k, std::max<int32_t>(1, n_vocab_in - 1));
            if (k_soft <= 0 || k_soft >= 127) return false;
            out.soft_k           = k_soft;
            out.soft_beta        = std::max(0.0, opts.soft_topk_beta);
            out.cutoff_margin_w  = std::max(0.0, opts.cutoff_margin_w);
            out.anti_collapse_kl = std::max(0.0, opts.anti_collapse_kl);
            out.soft_theta_t.resize((size_t) n_tok_in, 0.0f);
            out.soft_anchor_offsets.assign((size_t) n_tok_in + 1u, 0);
            out.soft_anchor_p_tail.resize((size_t) n_tok_in, 0.0f);
        }

        std::vector<int32_t> s_ids;
        std::vector<double>  s_probs;
        std::vector<double>  p_soft_vals;
        for (int32_t t = 0; t < n_tok_in; ++t) {
            const auto & tp = seq_in.pos[(size_t) t];
            out.offsets[(size_t) t] = (int32_t) out.ids.size();
            if (opts.loss_type == AMP_POLISH_KL || opts.loss_type == AMP_POLISH_SYM_KL) {
                const int32_t N = std::min<int32_t>(KL_TOPK, (int32_t) tp.probs.size());
                double mass = 0.0;
                for (int32_t i = 0; i < N; ++i) {
                    out.ids.push_back(tp.ids[(size_t) i]);
                    out.probs.push_back(tp.probs[(size_t) i]);
                    mass += (double) tp.probs[(size_t) i];
                }
                out.p_tail[(size_t) t] = (float) ((N == (int32_t) tp.probs.size()) ? tp.tail_prob : std::max(0.0, 1.0 - mass));
            } else if (opts.loss_type == AMP_POLISH_KL_TOPK_MASS) {
                double p_tail_m = 0.0;
                const int32_t m = select_kl_topk_mass_prefix(tp, opts.kl_topk, opts.kl_mass, p_tail_m);
                for (int32_t i = 0; i < m; ++i) {
                    out.ids.push_back(tp.ids[(size_t) i]);
                    out.probs.push_back(tp.probs[(size_t) i]);
                }
                out.p_tail[(size_t) t] = (float) p_tail_m;
            } else if (opts.loss_type == AMP_POLISH_SOFT_EAR20) {
                const int32_t Kt = (int32_t) tp.ids.size();
                const int32_t k_soft = out.soft_k;
                const bool has_cut = (n_vocab_in > k_soft) && (Kt > k_soft);
                const double theta_t = has_cut
                    ? 0.5 * ((double) tp.logits_shifted[(size_t) (k_soft - 1)] + (double) tp.logits_shifted[(size_t) k_soft])
                    : 0.0;
                out.soft_theta_t[(size_t) t] = (float) theta_t;
                p_soft_vals.resize((size_t) Kt);
                double max_ut = -1e30;
                for (int32_t i = 0; i < Kt; ++i) {
                    double uv = (double) tp.logits_shifted[(size_t) i] * out.inv_temp;
                    if (has_cut && out.soft_beta > 0.0) {
                        const double av = out.soft_beta * ((double) tp.logits_shifted[(size_t) i] - theta_t) * out.inv_temp;
                        uv -= softplus_stable(-av);
                    }
                    p_soft_vals[(size_t) i] = uv;
                    if (uv > max_ut) max_ut = uv;
                }
                double set = 0.0;
                for (int32_t i = 0; i < Kt; ++i) {
                    p_soft_vals[(size_t) i] = std::exp(p_soft_vals[(size_t) i] - max_ut);
                    set += p_soft_vals[(size_t) i];
                }
                const double inv_set = 1.0 / std::max(set, 1e-30);
                for (int32_t i = 0; i < Kt; ++i) {
                    out.ids.push_back(tp.ids[(size_t) i]);
                    out.probs.push_back((float) (p_soft_vals[(size_t) i] * inv_set));
                    out.soft_logits_shifted.push_back(tp.logits_shifted[(size_t) i]);
                }
                out.p_tail[(size_t) t] = 0.0f;
                out.soft_anchor_offsets[(size_t) t] = (int32_t) out.soft_anchor_ids.size();
                if (out.anti_collapse_kl > 0.0) {
                    double stail = 0.0;
                    teacher_sampler_true_probs(tp, sp_loc, s_ids, s_probs, stail);
                    for (size_t i = 0; i < s_ids.size(); ++i) {
                        out.soft_anchor_ids.push_back(s_ids[i]);
                        out.soft_anchor_probs.push_back((float) s_probs[i]);
                    }
                    out.soft_anchor_p_tail[(size_t) t] = (float) stail;
                }
            } else if (opts.loss_type == AMP_POLISH_KL_P999 || opts.loss_type == AMP_POLISH_KL_EAR100) {
                constexpr double kMassTarget = 0.999;
                const int32_t Kmax = (int32_t) tp.probs.size();
                int32_t m = 0;
                double mass = 0.0;
                while (m < Kmax) {
                    mass += (double) tp.probs[(size_t) m];
                    ++m;
                    if (mass >= kMassTarget) break;
                }
                const int32_t n_store = (opts.loss_type == AMP_POLISH_KL_EAR100)
                    ? std::max<int32_t>(m, std::min<int32_t>(100, Kmax))
                    : m;
                for (int32_t i = 0; i < n_store; ++i) {
                    out.ids.push_back(tp.ids[(size_t) i]);
                    out.probs.push_back(tp.probs[(size_t) i]);
                }
                out.p_tail[(size_t) t] = (float) ((m == Kmax) ? tp.tail_prob : std::max(0.0, 1.0 - mass));
                if (out.mode == 2) out.kl_counts[(size_t) t] = m;
            } else if (opts.loss_type == AMP_POLISH_EAR100 || opts.loss_type == AMP_POLISH_EAR50) {
                const int32_t N = std::min<int32_t>((opts.loss_type == AMP_POLISH_EAR50) ? 50 : 100, (int32_t) tp.probs.size());
                double mass = 0.0;
                for (int32_t i = 0; i < N; ++i) {
                    out.ids.push_back(tp.ids[(size_t) i]);
                    out.probs.push_back(tp.probs[(size_t) i]);
                    mass += (double) tp.probs[(size_t) i];
                }
                out.p_tail[(size_t) t] = (float) std::max(0.0, 1.0 - mass);
            } else if (opts.loss_type == AMP_POLISH_SAMPLER_KL) {
                double stail = 0.0;
                teacher_sampler_true_probs(tp, sp_loc, s_ids, s_probs, stail);
                for (size_t i = 0; i < s_ids.size(); ++i) {
                    out.ids.push_back(s_ids[i]);
                    out.probs.push_back((float) s_probs[i]);
                }
                out.p_tail[(size_t) t] = (float) stail;
            }
        }
        out.offsets[(size_t) n_tok_in] = (int32_t) out.ids.size();
        if (opts.loss_type == AMP_POLISH_SOFT_EAR20) {
            out.soft_anchor_offsets[(size_t) n_tok_in] = (int32_t) out.soft_anchor_ids.size();
        }
        out.token_w.clear();
        const bool has_tail_w = (opts.tail_weight_beta > 0.0 && seq_tail_w != nullptr && (int32_t) seq_tail_w->size() == n_tok_in);
        if (opts.tmask || loss_start > 0 || has_tail_w) {
            if (opts.tmask && seq_in.tgt.size() != (size_t) n_tok_in) return false;
            const int32_t pre_len = (int32_t) seq_in.prefix_toks.size();
            out.token_w.resize((size_t) n_tok_in);
            for (int32_t t = 0; t < n_tok_in; ++t) {
                const bool tm_ok = !opts.tmask || seq_in.tgt[(size_t) t];
                const bool ls_ok = (loss_start <= 0) || (pre_len + t >= loss_start);
                const float tw = has_tail_w ? (*seq_tail_w)[(size_t) t] : 1.0f;
                out.token_w[(size_t) t] = (tm_ok && ls_ok) ? (float) ((double) tm_train_w * (double) tw) : 0.0f;
            }
        }
        return true;
    };

    // Precompute validation GPU metadata + teacher sampler distributions ONCE (reused across all val sweeps!)
    struct ValSeqPrecomp {
        bool                              gpu_ready = false;
        bool                              kl_mass_gpu_ready = false;
        AmpReverseTape::CudaLogitTargets  loss_tg;
        AmpReverseTape::CudaLogitTargets  kl_mass_tg;
        std::vector<int32_t>              kl_offsets;
        std::vector<int32_t>              kl_ids;
        std::vector<float>                kl_probs;
        std::vector<float>                kl_p_tail;
        std::vector<float>                t_lshift50;
        std::vector<int32_t>              t_ids50;
        std::vector<int32_t>              t_n50;
        std::vector<kld_topk::sampler_dist> t_sdist;
    };
    auto build_val_precomp_vec = [&](const std::vector<TeacherSeqCache> & seqs_in,
                                     std::vector<ValSeqPrecomp> & out_pre,
                                     bool pure_kl_slice) {
        out_pre.assign(seqs_in.size(), ValSeqPrecomp{});
        for (size_t vi = 0; vi < seqs_in.size(); ++vi) {
            const auto & vs = seqs_in[vi];
            auto & vp = out_pre[vi];
            vp.t_sdist.resize((size_t) seq_len);
            vp.kl_offsets.assign((size_t) seq_len + 1u, 0);
            vp.kl_p_tail.resize((size_t) seq_len, 0.0f);
            vp.t_lshift50.assign((size_t) seq_len * 50u, -1e30f);
            vp.t_ids50.assign((size_t) seq_len * 50u, 0);
            vp.t_n50.resize((size_t) seq_len, 0);
            vp.kl_mass_tg.n_tok = seq_len;
            vp.kl_mass_tg.n_vocab = n_vocab;
            vp.kl_mass_tg.mode = 0;
            vp.kl_mass_tg.rev_kl_w = 0.0;
            vp.kl_mass_tg.inv_temp = 1.0;
            vp.kl_mass_tg.offsets.assign((size_t) seq_len + 1u, 0);
            vp.kl_mass_tg.p_tail.resize((size_t) seq_len, 0.0f);
            for (int32_t k = 0; k < seq_len; ++k) {
                const auto & tp = vs.pos[(size_t) k];
                vp.t_sdist[(size_t) k] = teacher_sampler_dist(tp, val_sp);
                vp.kl_offsets[(size_t) k] = (int32_t) vp.kl_ids.size();
                const int32_t Nk = std::min<int32_t>(KL_TOPK, (int32_t) tp.probs.size());
                double mass = 0.0;
                for (int32_t i = 0; i < Nk; ++i) {
                    vp.kl_ids.push_back(tp.ids[(size_t) i]);
                    vp.kl_probs.push_back(tp.probs[(size_t) i]);
                    mass += (double) tp.probs[(size_t) i];
                }
                vp.kl_p_tail[(size_t) k] = (float) ((Nk == (int32_t) tp.probs.size()) ? tp.tail_prob : std::max(0.0, 1.0 - mass));
                const int32_t n50 = std::min<int32_t>(50, (int32_t) tp.ids.size());
                vp.t_n50[(size_t) k] = n50;
                for (int32_t i = 0; i < n50; ++i) {
                    vp.t_lshift50[(size_t) k * 50u + (size_t) i] = tp.logits_shifted[(size_t) i];
                    vp.t_ids50[(size_t) k * 50u + (size_t) i]    = tp.ids[(size_t) i];
                }
                vp.kl_mass_tg.offsets[(size_t) k] = (int32_t) vp.kl_mass_tg.ids.size();
                double pt_m = 0.0;
                const int32_t mm = select_kl_topk_mass_prefix(tp, opts.kl_topk, opts.kl_mass, pt_m);
                for (int32_t i = 0; i < mm; ++i) {
                    vp.kl_mass_tg.ids.push_back(tp.ids[(size_t) i]);
                    vp.kl_mass_tg.probs.push_back(tp.probs[(size_t) i]);
                }
                vp.kl_mass_tg.p_tail[(size_t) k] = (float) pt_m;
            }
            vp.kl_offsets[(size_t) seq_len] = (int32_t) vp.kl_ids.size();
            vp.kl_mass_tg.offsets[(size_t) seq_len] = (int32_t) vp.kl_mass_tg.ids.size();
            vp.kl_mass_gpu_ready = true;
            if (pure_kl_slice) {
                vp.loss_tg.n_tok    = seq_len;
                vp.loss_tg.n_vocab  = n_vocab;
                vp.loss_tg.mode     = 0;
                vp.loss_tg.rev_kl_w = 0.0;
                vp.loss_tg.inv_temp = 1.0;
                vp.loss_tg.offsets  = vp.kl_offsets;
                vp.loss_tg.ids      = vp.kl_ids;
                vp.loss_tg.probs    = vp.kl_probs;
                vp.loss_tg.p_tail   = vp.kl_p_tail;
                vp.gpu_ready        = (val_sp.top_k <= 64);
            } else {
                vp.gpu_ready = (val_sp.top_k <= 64) && build_cuda_targets_for_seq(vs, seq_len, n_vocab, vp.loss_tg, nullptr);
            }
            vp.loss_tg.token_w.clear(); // EXTREV-MTOKLOSS: validation masks positions in eval_val_metrics, not by weight
        }
    };
    std::vector<ValSeqPrecomp> val_pre, coding_guard_pre;
    build_val_precomp_vec(val_seqs, val_pre, false);
    if (!coding_guard_seqs.empty()) {
        build_val_precomp_vec(coding_guard_seqs, coding_guard_pre, true);
    }

    // Precompute training GPU loss targets ONCE for fast GPU batch_loss (zero CPU std::exp() softmax).
    struct TrainSeqPrecomp {
        bool                             gpu_ready = false;
        AmpReverseTape::CudaLogitTargets loss_tg;
    };
    std::vector<TrainSeqPrecomp> train_pre(train_seqs.size());
    for (size_t ti = 0; ti < train_seqs.size(); ++ti) {
        const std::vector<float> * tw_ptr = (opts.tail_weight_beta > 0.0) ? &train_tail_w[ti] : nullptr;
        train_pre[ti].gpu_ready = build_cuda_targets_for_seq(train_seqs[ti], seq_len, n_vocab, train_pre[ti].loss_tg, tw_ptr);
    }

    auto cpu_argmax_id = [](const float * lg, int32_t nv) -> int32_t {
        if (!lg || nv <= 0) return -1;
        int32_t best_id = 0;
        float best_val = std::isfinite(lg[0]) ? lg[0] : -1e30f;
        for (int32_t v = 1; v < nv; ++v) {
            const float lv = std::isfinite(lg[v]) ? lg[v] : -1e30f;
            if (lv > best_val) {
                best_val = lv;
                best_id  = v;
            }
        }
        return best_id;
    };

    auto eval_val_metrics_for = [&](const std::vector<TeacherSeqCache> & eval_seqs,
                                    const std::vector<ValSeqPrecomp> & eval_pre,
                                    const std::vector<std::vector<float>> * eval_tail_w,
                                    double eval_tail_inv_mean,
                                    bool apply_tmask) -> ValMetrics {
        tape.detach_copy_free(sctx);
        ValMetrics vm;
        if (eval_seqs.empty()) return vm;
        double loss_sum = 0.0, kl_sum = 0.0, kl_mass_sum = 0.0, ear50_sum = 0.0, sear_sum = 0.0;
        size_t n_pos = 0;
        uint64_t n_top1_ok = 0;
        AmpPolishFlipP90Counter flip_ctr;
        std::vector<double> kl_vals;
        kl_vals.reserve(eval_seqs.size() * (size_t) seq_len);
        vm.seq_losses.assign(eval_seqs.size(), 0.0);
        vm.seq_n_pos.assign(eval_seqs.size(), 0u);
        common_batch vbatch(sctx);
        std::vector<const float *> lptrs((size_t) seq_len, nullptr);
        std::vector<double> stu_vals_d((size_t) std::max<int>(1, val_sp.top_k));

        std::vector<std::pair<int32_t, int32_t>> val_shapes(eval_seqs.size());
        for (size_t vi = 0; vi < eval_seqs.size(); ++vi) {
            val_shapes[vi] = { seq_len, (int32_t) eval_seqs[vi].prefix_toks.size() };
        }
        const auto val_buckets = amp_polish_bucket_eval_seqs(val_shapes, s_eval_batch);
        for (const auto & big_chunk : val_buckets) {
            const int32_t pre = (int32_t) eval_seqs[big_chunk[0]].prefix_toks.size();
            const int32_t eff_b = effective_ctx_eval_batch(sctx, s_eval_batch, seq_len, pre);
            for (size_t off = 0; off < big_chunk.size(); off += (size_t) eff_b) {
                const size_t end = std::min(big_chunk.size(), off + (size_t) eff_b);
                std::vector<const std::vector<llama_token> *> pref_ptrs, tok_ptrs;
                pref_ptrs.reserve(end - off);
                tok_ptrs.reserve(end - off);
                for (size_t j = off; j < end; ++j) {
                    const size_t vi = big_chunk[j];
                    pref_ptrs.push_back(&eval_seqs[vi].prefix_toks);
                    tok_ptrs.push_back(&eval_seqs[vi].toks);
                }
                if (!decode_eval_batch(sctx, vbatch, pref_ptrs, tok_ptrs, seq_len)) return vm;
                for (size_t bi = 0; bi < end - off; ++bi) {
                    const size_t vi = big_chunk[off + bi];
                    double seq_loss_sum = 0.0;
                    size_t seq_n_pos    = 0;
                    const auto & vs = eval_seqs[vi];
                    const auto & vp = eval_pre[vi];
                    const bool use_tw = (eval_tail_w != nullptr && opts.tail_weight_beta > 0.0 && vi < eval_tail_w->size() &&
                                         (int32_t) (*eval_tail_w)[vi].size() == seq_len);
                    (void) use_tw;
                    for (int32_t k = 0; k < seq_len; ++k) {
                        lptrs[(size_t) k] = llama_get_logits_ith(sctx, (int32_t) (bi * (size_t) seq_len + (size_t) k));
                        if (!lptrs[(size_t) k]) return vm;
                    }

                    bool gpu_val_ok = false;
#ifdef GGML_USE_CUDA
                    if (!opts.cpu_only && vp.gpu_ready) {
                        AmpCudaValBatchOut vout;
                        if (amp_yaqa_cuda_eval_val_batch(
                                lptrs.data(), vp.loss_tg,
                                vp.kl_offsets, vp.kl_ids, vp.kl_probs, vp.kl_p_tail,
                                vp.t_lshift50, vp.t_ids50, vp.t_n50, val_sp.top_k, vout)) {
                            std::vector<double> gpu_kmv;
                            bool have_gpu_kmv = (opts.loss_type == AMP_POLISH_KL_TOPK_MASS && opts.margin_w <= 0.0 && opts.tail_margin_w <= 0.0);
                            if (!have_gpu_kmv && vp.kl_mass_gpu_ready) {
                                have_gpu_kmv = amp_yaqa_cuda_eval_loss_batch(lptrs.data(), vp.kl_mass_tg, gpu_kmv) &&
                                               (int32_t) gpu_kmv.size() == seq_len;
                            }
                            bool ok_all = true;
                            for (int32_t k = 0; k < seq_len; ++k) {
                                if (vout.loss[(size_t) k] < 0.0 || vout.kl[(size_t) k] < 0.0) { ok_all = false; break; }
                                if (apply_tmask && !vs.tgt[(size_t) k]) continue; // EXTREV-MTOKLOSS: context position, not scored
                                kld_topk::sampler_dist dq;
                                int32_t q_top = -1;
                                if (vout.stu_overflow[(size_t) k] == 0u) {
                                    const int32_t * sids = vout.stu_top_ids.data() + (size_t) k * (size_t) val_sp.top_k;
                                    const float *   sval = vout.stu_top_vals.data() + (size_t) k * (size_t) val_sp.top_k;
                                    for (int i = 0; i < val_sp.top_k; ++i) stu_vals_d[(size_t) i] = (double) sval[i];
                                    dq = kld_topk::apply_sampler_from_sorted(sids, stu_vals_d.data(), val_sp.top_k, val_sp);
                                    q_top = sids[0];
                                } else {
                                    dq = kld_topk::apply_sampler(lptrs[(size_t) k], n_vocab, val_sp);
                                    q_top = cpu_argmax_id(lptrs[(size_t) k], n_vocab);
                                }
                                const auto & tp = vs.pos[(size_t) k];
                                if (!tp.ids.empty() && q_top == tp.ids[0]) ++n_top1_ok;
                                if (!tp.probs.empty() && !tp.ids.empty()) {
                                    flip_ctr.add_token((double) tp.probs[0], tp.ids[0], q_top, 0.90);
                                }
                                const double kmv = (opts.loss_type == AMP_POLISH_KL_TOPK_MASS && opts.margin_w <= 0.0 && opts.tail_margin_w <= 0.0)
                                    ? vout.loss[(size_t) k]
                                    : (have_gpu_kmv ? gpu_kmv[(size_t) k]
                                                    : amp_compute_polish_loss_and_grad(lptrs[(size_t) k], n_vocab, tp, kl_mass_eval_opts, nullptr));
                                if (kmv < 0.0) { ok_all = false; break; }
                                const double klv = vout.kl[(size_t) k];
                                const double lv_w = use_tw ? (vout.loss[(size_t) k] * (double) (*eval_tail_w)[vi][(size_t) k]) : vout.loss[(size_t) k];
                                loss_sum     += lv_w;
                                seq_loss_sum += lv_w;
                                ++seq_n_pos;
                                kl_sum       += klv;
                                kl_mass_sum  += kmv;
                                kl_vals.push_back(klv);
                                ear50_sum    += vout.ear50[(size_t) k];
                                sear_sum     += kld_topk::sampler_ear(vp.t_sdist[(size_t) k], dq);
                                ++n_pos;
                            }
                            if (!ok_all) return vm;
                            gpu_val_ok = true;
                        }
                    }
#endif
                    if (!gpu_val_ok) {
                        const AmpKlPolishOptions & eval_obj_opts = (eval_tail_w != nullptr) ? opts : kl_eval_opts;
                        const bool pure_kl_obj = (eval_obj_opts.loss_type == AMP_POLISH_KL && eval_obj_opts.margin_w <= 0.0 &&
                                                  eval_obj_opts.tail_margin_w <= 0.0 && eval_obj_opts.tail_weight_beta <= 0.0);
                        const bool pure_km_obj = (eval_obj_opts.loss_type == AMP_POLISH_KL_TOPK_MASS && eval_obj_opts.margin_w <= 0.0 &&
                                                  eval_obj_opts.tail_margin_w <= 0.0 && eval_obj_opts.tail_weight_beta <= 0.0);
                        for (int32_t k = 0; k < seq_len; ++k) {
                            if (apply_tmask && !vs.tgt[(size_t) k]) continue; // EXTREV-MTOKLOSS: context position, not scored
                            const float * lg = lptrs[(size_t) k];
                            const auto & tp = vs.pos[(size_t) k];
                            const double lv = amp_compute_polish_loss_and_grad_weighted(lg, n_vocab, tp, eval_obj_opts, nullptr, eval_tail_inv_mean);
                            if (lv < 0.0) return vm;
                            const double kv = pure_kl_obj
                                ? lv
                                : amp_compute_polish_loss_and_grad(lg, n_vocab, tp, kl_eval_opts, nullptr);
                            if (kv < 0.0) return vm;
                            const double kmv = pure_km_obj
                                ? lv
                                : amp_compute_polish_loss_and_grad(lg, n_vocab, tp, kl_mass_eval_opts, nullptr);
                            if (kmv < 0.0) return vm;

                            const int n50 = std::min<int>(50, (int) tp.ids.size());
                            float lp50[50], lq50[50];
                            for (int i = 0; i < n50; ++i) {
                                lp50[i] = tp.logits_shifted[(size_t) i];
                                lq50[i] = lg[tp.ids[(size_t) i]];
                            }
                            const double e50 = kld_topk::over(lp50, lq50, n50).ear;
                            const kld_topk::sampler_dist dq = kld_topk::apply_sampler(lg, n_vocab, val_sp);
                            const double es = kld_topk::sampler_ear(vp.t_sdist[(size_t) k], dq);
                            const int32_t q_top = cpu_argmax_id(lg, n_vocab);
                            if (!tp.ids.empty() && q_top == tp.ids[0]) ++n_top1_ok;
                            if (!tp.probs.empty() && !tp.ids.empty()) {
                                flip_ctr.add_token((double) tp.probs[0], tp.ids[0], q_top, 0.90);
                            }

                            loss_sum     += lv;
                            seq_loss_sum += lv;
                            ++seq_n_pos;
                            kl_sum       += kv;
                            kl_mass_sum  += kmv;
                            kl_vals.push_back(kv);
                            ear50_sum    += e50;
                            sear_sum     += es;
                            ++n_pos;
                        }
                    }
                    vm.seq_n_pos[vi] = seq_n_pos;
                    if (seq_n_pos > 0) vm.seq_losses[vi] = seq_loss_sum / (double) seq_n_pos;
                }
            }
        }
        if (!n_pos || !std::isfinite(loss_sum) || !std::isfinite(kl_sum) || !std::isfinite(kl_mass_sum)) return vm;
        std::sort(kl_vals.begin(), kl_vals.end());
        const size_t n_trim = std::max<size_t>(1u, kl_vals.size() - kl_vals.size() / 100u);
        double trim1_sum = 0.0;
        for (size_t i = 0; i < n_trim; ++i) trim1_sum += kl_vals[i];

        vm.ok            = true;
        vm.loss          = loss_sum    / (double) n_pos;
        vm.kl            = kl_sum      / (double) n_pos;
        vm.kl_mass       = kl_mass_sum / (double) n_pos;
        vm.top1_agree    = (double) n_top1_ok / (double) n_pos;
        vm.trim1_kl      = trim1_sum   / (double) n_trim;
        vm.flip_p90_rate = flip_ctr.rate();
        vm.flips_p90     = flip_ctr.n_flips;
        vm.n_p90         = flip_ctr.n_p90;
        vm.ear50         = ear50_sum   / (double) n_pos;
        vm.sampler_ear   = sear_sum    / (double) n_pos;
        return vm;
    };
    auto eval_val_metrics = [&]() -> ValMetrics {
        return eval_val_metrics_for(val_seqs, val_pre, &val_tail_w, val_tail_inv_mean, opts.tmask);
    };
    auto eval_coding_guard_metrics = [&]() -> ValMetrics {
        if (coding_guard_seqs.empty()) return ValMetrics{};
        return eval_val_metrics_for(coding_guard_seqs, coding_guard_pre, nullptr, 1.0, false);
    };

    auto fmt_p90 = [](double rate, uint64_t n90, char * buf, size_t cap) -> const char * {
        if (n90 == 0) std::snprintf(buf, cap, "N/A");
        else          std::snprintf(buf, cap, "%.3f%%", 100.0 * rate);
        return buf;
    };

    auto eval_guard_full_vocab_kl = [&]() -> double {
        tape.detach_copy_free(sctx);
        if (guard_seqs.empty()) return 0.0;
        double kl_sum = 0.0;
        uint64_t n_toks = 0;
        std::vector<float> t_lg((size_t) n_vocab);
        common_batch gb(sctx);
        const std::vector<llama_token> empty_pref;
        const int32_t g_eff_b = effective_ctx_eval_batch(sctx, s_eval_batch, seq_len, 0);
        for (size_t off = 0; off < guard_seqs.size(); off += (size_t) g_eff_b) {
            const size_t end = std::min(guard_seqs.size(), off + (size_t) g_eff_b);
            std::vector<const std::vector<llama_token> *> pref_ptrs(end - off, &empty_pref);
            std::vector<const std::vector<llama_token> *> tok_ptrs;
            tok_ptrs.reserve(end - off);
            for (size_t j = off; j < end; ++j) {
                if (guard_seqs[j].teacher_logits_f16.size() != (size_t) seq_len * (size_t) n_vocab) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                tok_ptrs.push_back(&guard_seqs[j].toks);
            }
            if (!decode_eval_batch(sctx, gb, pref_ptrs, tok_ptrs, seq_len)) return std::numeric_limits<double>::quiet_NaN();
            for (size_t bi = 0; bi < end - off; ++bi) {
                const auto & gs = guard_seqs[off + bi];
                const int32_t base_i = (int32_t) (bi * (size_t) seq_len);
                for (int32_t k = 0; k < seq_len; ++k) {
                    const float * s_lg = llama_get_logits_ith(sctx, base_i + k);
                    if (!s_lg) return std::numeric_limits<double>::quiet_NaN();
                    ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(gs.teacher_logits_f16.data() + (size_t) k * (size_t) n_vocab), t_lg.data(), n_vocab);
                    const double kl_t = amp_kl_full_vocab(t_lg.data(), s_lg, n_vocab);
                    if (!std::isfinite(kl_t)) return std::numeric_limits<double>::quiet_NaN();
                    kl_sum += kl_t;
                    ++n_toks;
                }
            }
        }
        return (n_toks > 0) ? (kl_sum / (double) n_toks) : std::numeric_limits<double>::quiet_NaN();
    };

    if (opts.fd_check_seqs == 0 && !opts.guard_text_path.empty() && guard_seqs.empty()) {
        tape.detach_copy_free(sctx);
    llama_free(sctx); llama_model_free(smodel);
        sum.error_msg = "guard text must be readable and supply a complete sequence that does not copy the training documents";
        return sum;
    }
    double guard_kl_before = 0.0;
    if (!guard_seqs.empty()) {
        guard_kl_before = eval_guard_full_vocab_kl();
        if (!std::isfinite(guard_kl_before)) {
            tape.detach_copy_free(sctx);
    llama_free(sctx); llama_model_free(smodel);
            sum.error_msg = "full-vocabulary guard evaluation failed";
            return sum;
        }
        sum.guard_checked   = true;
        sum.guard_kl_before = guard_kl_before;
        sum.guard_kl_after  = guard_kl_before;
        printf("[amp-kl-polish] Initial general-domain TRUE full-vocab guard KL = %.6f (max allowed regress = +%.2f%%)\n",
               guard_kl_before, opts.guard_max_regress_pct);
    }

    const ValMetrics vm_before = eval_val_metrics();
    if (!vm_before.ok) {
        tape.detach_copy_free(sctx);
    llama_free(sctx); llama_model_free(smodel);
        sum.error_msg = "initial student validation evaluation failed";
        return sum;
    }
    sum.val_loss_before        = vm_before.loss;
    sum.val_kl_before          = vm_before.kl;
    sum.val_kl_mass_before     = vm_before.kl_mass;
    sum.val_top1_agree_before  = vm_before.top1_agree;
    sum.val_trim1_kl_before    = vm_before.trim1_kl;
    sum.val_flip_p90_before    = vm_before.flip_p90_rate;
    sum.val_flips_p90_before   = vm_before.flips_p90;
    sum.n_val_p90              = vm_before.n_p90;
    sum.val_ear50_before       = vm_before.ear50;
    sum.val_sampler_ear_before = vm_before.sampler_ear;
    ValMetrics best_vm = vm_before;
    const bool coding_guard_active = !coding_guard_seqs.empty();
    ValMetrics coding_vm_before;
    ValMetrics best_cvm;
    if (coding_guard_active) {
        coding_vm_before = eval_coding_guard_metrics();
        if (!coding_vm_before.ok) {
            llama_free(sctx); llama_model_free(smodel);
            sum.error_msg = "initial student coding guard evaluation failed";
            return sum;
        }
        best_cvm = coding_vm_before;
        sum.coding_guard_checked       = true;
        sum.val_coding_kl_before       = coding_vm_before.kl;
        sum.val_coding_kl_after        = coding_vm_before.kl;
        sum.val_coding_flip_p90_before = coding_vm_before.flip_p90_rate;
        sum.val_coding_flip_p90_after  = coding_vm_before.flip_p90_rate;
        sum.n_val_coding_p90           = coding_vm_before.n_p90;
        char cp90_buf[32];
        printf("[amp-kl-polish] Initial coding guard: KL256+tail=%.6f | top1=%.2f%% | flip_p90=%s (%llu/%llu)\n",
               coding_vm_before.kl, 100.0 * coding_vm_before.top1_agree,
               fmt_p90(coding_vm_before.flip_p90_rate, coding_vm_before.n_p90, cp90_buf, sizeof(cp90_buf)),
               (unsigned long long) coding_vm_before.flips_p90, (unsigned long long) coding_vm_before.n_p90);
        if (opts.guard_coding_flip_p90 && coding_vm_before.n_p90 == 0) {
            fprintf(stderr, "[amp-kl-polish] WARNING: --guard-coding-flip-p90 enabled but coding guard has 0 tokens with teacher p>=0.90\n");
        }
    }
    if (opts.guard_val_flip_p90 && vm_before.n_p90 == 0) {
        fprintf(stderr, "[amp-kl-polish] WARNING: --guard-val-flip-p90 enabled but validation has 0 tokens with teacher p>=0.90\n");
    }
    const AmpPolishDualGuardConfig dual_guard_cfg = {
        opts.guard_val_kl,
        opts.guard_val_kl_tol,
        opts.guard_val_flip_p90,
        opts.guard_val_flip_p90_tol,
        opts.guard_coding_kl,
        opts.guard_coding_kl_tol,
        opts.guard_coding_flip_p90,
        opts.guard_coding_flip_p90_tol,
    };
    const AmpPolishDualSliceSnapshot base_dual_snap = {
        vm_before.kl,
        vm_before.flip_p90_rate,
        vm_before.n_p90,
        coding_guard_active,
        coding_vm_before.kl,
        coding_vm_before.flip_p90_rate,
        coding_vm_before.n_p90,
    };
    auto make_dual_snap = [&](const ValMetrics & v, const ValMetrics & cv) -> AmpPolishDualSliceSnapshot {
        return {
            v.kl, v.flip_p90_rate, v.n_p90,
            coding_guard_active, cv.kl, cv.flip_p90_rate, cv.n_p90,
        };
    };
    {
        char p90_buf[32];
        printf("[amp-kl-polish] Initial val (%s, norm_mode=%s): loss=%.6f | KL256+tail=%.6f | KL_mass=%.6f | top1=%.2f%% | trim1=%.6f | flip_p90=%s (n=%llu) | EAR@50=%.2f%% | sampEAR@%d=%.2f%%\n",
               polish_loss_name(opts.loss_type), norm_mult_mode ? "mult" : "add",
               vm_before.loss, vm_before.kl, vm_before.kl_mass, 100.0 * vm_before.top1_agree, vm_before.trim1_kl,
               fmt_p90(vm_before.flip_p90_rate, vm_before.n_p90, p90_buf, sizeof(p90_buf)),
               (unsigned long long) vm_before.n_p90,
               100.0 * vm_before.ear50, val_sp.top_k, 100.0 * vm_before.sampler_ear);
    }
    fflush(stdout);

    auto push_params_to_live = [&](const std::vector<std::string> * subset = nullptr) -> bool {
        bool all_pushed = true;
        for (auto & kv : norm_params) {
            if (subset && !std::binary_search(subset->begin(), subset->end(), kv.first)) continue;
            auto & np = kv.second;
            if (np.has_pushed && np.last_pushed_w.size() == np.w.size() &&
                std::memcmp(np.last_pushed_w.data(), np.w.data(), np.w.size() * sizeof(float)) == 0) {
                continue;
            }
            encode_norm_f32_to_type(np.w.data(), np.K, np.dtype, np.host_buf);
            ggml_backend_tensor_set(np.live_tensor, np.host_buf.data(), 0, np.host_buf.size());
            np.last_pushed_w = np.w;
            np.has_pushed = true;
        }
        for (auto & kv : bias_params) {
            if (subset && !std::binary_search(subset->begin(), subset->end(), kv.first)) continue;
            auto & bp = kv.second;
            if (bp.has_pushed && bp.last_pushed_w.size() == bp.w.size() &&
                std::memcmp(bp.last_pushed_w.data(), bp.w.data(), bp.w.size() * sizeof(float)) == 0) {
                continue;
            }
            encode_norm_f32_to_type(bp.w.data(), bp.K, bp.dtype, bp.host_buf);
            ggml_backend_tensor_set(bp.live_tensor, bp.host_buf.data(), 0, bp.host_buf.size());
            bp.last_pushed_w = bp.w;
            bp.has_pushed = true;
        }
        for (auto & kv : scale_params) {
            if (subset && !std::binary_search(subset->begin(), subset->end(), kv.first)) continue;
            auto & sp = kv.second;
            if (!sp.layout.valid || (sp.d0_u16.empty() && sp.d0_f32_bits.empty())) continue;
            if (sp.has_pushed && sp.last_pushed_delta.size() == sp.delta.size() &&
                std::memcmp(sp.last_pushed_delta.data(), sp.delta.data(), sp.delta.size() * sizeof(float)) == 0) {
                continue; // Skip exp() + GPU scale re-patching for unchanged scale tensors (e.g. rejected trust-region trials).
            }
            sp.cur_mul.resize((size_t) sp.tot_rows);
            for (int64_t r = 0; r < sp.tot_rows; ++r) {
                sp.cur_mul[(size_t) r] = std::exp(std::clamp(sp.delta[(size_t) r], -max_delta_clamp, max_delta_clamp));
            }
            sp.last_pushed_delta = sp.delta;
            sp.has_pushed = true;
            const auto & mul = sp.cur_mul;
            bool patched_live = false;
#ifdef GGML_USE_CUDA
            if (!opts.cpu_only && sp.layout.hdr_kind <= 5 && sp.live_tensor->buffer && !ggml_backend_buffer_is_host(sp.live_tensor->buffer)) {
                const void * d0_ptr = (sp.layout.hdr_kind == 5)
                    ? static_cast<const void *>(sp.d0_f32_bits.data())
                    : static_cast<const void *>(sp.d0_u16.data());
                patched_live = amp_yaqa_cuda_patch_v3_scales_ex(
                    sp.live_tensor->data, d0_ptr, mul.data(),
                    sp.layout.n_slabs, sp.layout.n_sp, sp.layout.slab_b, sp.layout.blk_b, sp.layout.tail_off, sp.layout.hdr_kind);
            }
#endif
            if (!patched_live) {
                // S11: build coalesced scale patch batch once per tensor and apply in-place (host)
                // or in a single contiguous upload over [min_off, max_end) (fallback device buffers).
                const float * prev_mul = (!sp.last_pushed_mul.empty() && sp.last_pushed_mul.size() == mul.size())
                    ? sp.last_pushed_mul.data()
                    : nullptr;
                AmpScalePatchBatch pbatch;
                const bool built = amp_polish_build_scale_patch_batch(
                    sp.layout.hdr_kind, sp.layout.n_slabs, sp.layout.n_sp,
                    sp.layout.slab_b, sp.layout.blk_b, sp.layout.tail_off,
                    sp.d0_u16.data(), sp.d0_f32_bits.data(), mul.data(), pbatch, prev_mul);
                if (built && !pbatch.empty()) {
                    const size_t min_off = pbatch.min_offset();
                    const size_t max_end = pbatch.max_end();
                    if (sp.live_tensor->buffer && ggml_backend_buffer_is_host(sp.live_tensor->buffer)) {
                        uint8_t * base = reinterpret_cast<uint8_t *>(sp.live_tensor->data);
                        const size_t nbytes = ggml_nbytes(sp.live_tensor);
                        patched_live = amp_polish_apply_scale_patch_batch(base, nbytes, pbatch, 0);
                    } else if (max_end > min_off) {
                        const size_t span_bytes = max_end - min_off;
                        std::vector<uint8_t> stage(span_bytes);
                        ggml_backend_tensor_get(sp.live_tensor, stage.data(), min_off, span_bytes);
                        if (amp_polish_apply_scale_patch_batch(stage.data(), span_bytes, pbatch, min_off)) {
                            ggml_backend_tensor_set(sp.live_tensor, stage.data(), min_off, span_bytes);
                            patched_live = true;
                        }
                    }
                } else if (built) {
                    patched_live = true; // 0 header bits changed vs last_pushed_mul
                }
            }
            if (patched_live) {
                sp.last_pushed_mul = sp.cur_mul;
            } else {
                fprintf(stderr, "[amp-kl-polish] ERROR: failed patching live scale headers for '%s' (hdr_kind=%d)\n",
                        sp.name.c_str(), sp.layout.hdr_kind);
                sp.has_pushed = false;
                sp.last_pushed_delta.clear();
                sp.last_pushed_mul.clear();
                all_pushed = false;
            }
        }
        return all_pushed;
    };


    const float beta1 = 0.9f, beta2 = 0.999f, eps_adam = 1e-8f;
    const bool fd_mode = opts.fd_check_seqs > 0;
    const int32_t steps = fd_mode ? 1 : std::max<int32_t>(1, opts.n_steps);
    const int32_t sps   = fd_mode ? (int32_t) val_seqs.size() : std::max<int32_t>(1, opts.seqs_per_step);
    size_t seq_cursor = 0;
    int moment_step = 0;
    int32_t best_step = 0;
    int32_t start_step = 1;
    AmpPolishTrustState trust;
    std::vector<double> loss_history;

    const bool use_ckpt = !fd_mode && !opts.ckpt_path.empty();
    std::array<uint8_t, 32> ckpt_cfg_sha{};
    std::unordered_map<std::string, AmpPolishCkptParam> pending_norms, pending_biases, pending_scales;
    bool ckpt_loaded = false;
    if (use_ckpt) {
        const std::vector<std::string> & ckpt_splits = s_src.base_split_paths.empty()
            ? std::vector<std::string>{ opts.student_gguf_path }
            : s_src.base_split_paths;
        const auto student_scale_sha = compute_student_scale_header_sha(ckpt_splits);
        ckpt_cfg_sha = compute_polish_ckpt_cfg_sha(opts, student_scale_sha);
        if (opts.ckpt_resume) {
            AmpPolishCkptState loaded;
            std::string cerr;
            if (amp_polish_ckpt_load(opts.ckpt_path, ckpt_cfg_sha, loaded, &cerr)) {
                ckpt_loaded            = true;
                best_step              = loaded.best_step;
                start_step             = std::max<int32_t>(1, std::min<int32_t>(loaded.last_step + 1, steps + 1));
                // v2 checkpoints persist Adam m/v alongside moment_step; v1 checkpoints lack m/v so reset moment_step to 0.
                moment_step            = loaded.has_moments ? loaded.moment_step : 0;
                seq_cursor             = (size_t) loaded.seq_cursor;
                sum.steps_accepted     = loaded.steps_accepted;
                sum.steps_rejected     = loaded.steps_rejected;
                sum.token_rows_clipped = loaded.token_rows_clipped;
                trust.trust              = loaded.trust;
                trust.trust_cap          = loaded.trust_cap;
                trust.consec_val_accepts = loaded.consec_val_accepts;
                best_vm.ok             = true;
                best_vm.loss           = loaded.best_loss;
                best_vm.kl             = loaded.best_kl;
                best_vm.kl_mass        = loaded.best_kl_mass;
                best_vm.top1_agree     = loaded.best_top1;
                best_vm.trim1_kl       = loaded.best_trim1_kl;
                best_vm.flip_p90_rate  = loaded.best_flip_p90;
                best_vm.n_p90          = loaded.best_n_p90;
                best_vm.ear50          = loaded.best_ear50;
                best_vm.sampler_ear    = loaded.best_sear;
                loss_history           = std::move(loaded.loss_history);
                for (auto & p : loaded.norms)  pending_norms[p.name]  = std::move(p);
                for (auto & p : loaded.biases) pending_biases[p.name] = std::move(p);
                for (auto & p : loaded.scales) pending_scales[p.name] = std::move(p);
                printf("[amp-kl-polish] resumed checkpoint '%s': best_step=%d last_step=%d best_loss=%.6f trust=%.5g trust_cap=%.5g (norms=%zu biases=%zu scales=%zu)\n",
                       opts.ckpt_path.c_str(), best_step, loaded.last_step, best_vm.loss, trust.trust, trust.trust_cap,
                       pending_norms.size(), pending_biases.size(), pending_scales.size());
                fflush(stdout);
            } else if (!cerr.empty()) {
                fprintf(stderr, "WARNING: rejecting polish checkpoint '%s' (%s); starting fresh\n",
                        opts.ckpt_path.c_str(), cerr.c_str());
            }
        }
    }

    auto save_polish_ckpt = [&](int32_t cur_step) {
        if (!use_ckpt) return;
        AmpPolishCkptState st;
        st.cfg_sha            = ckpt_cfg_sha;
        st.best_step          = best_step;
        st.last_step          = cur_step;
        st.moment_step        = moment_step;
        st.seq_cursor         = (uint64_t) seq_cursor;
        st.steps_accepted     = sum.steps_accepted;
        st.steps_rejected     = sum.steps_rejected;
        st.token_rows_clipped = sum.token_rows_clipped;
        st.trust              = trust.trust;
        st.trust_cap          = trust.trust_cap;
        st.consec_val_accepts = trust.consec_val_accepts;
        st.best_loss          = best_vm.loss;
        st.best_kl            = best_vm.kl;
        st.best_kl_mass       = best_vm.kl_mass;
        st.best_top1          = best_vm.top1_agree;
        st.best_trim1_kl      = best_vm.trim1_kl;
        st.best_flip_p90      = best_vm.flip_p90_rate;
        st.best_n_p90         = best_vm.n_p90;
        st.best_ear50         = best_vm.ear50;
        st.best_sear          = best_vm.sampler_ear;
        st.loss_history       = loss_history;
        for (const auto & kv : norm_params) {
            st.norms.push_back({ kv.second.name, (int32_t) kv.second.dtype, kv.second.K, 0, 1, kv.second.best_w, kv.second.best_delta, kv.second.m, kv.second.v });
        }
        for (const auto & kv : bias_params) {
            st.biases.push_back({ kv.second.name, (int32_t) kv.second.dtype, kv.second.K, 0, 1, kv.second.best_w, {}, kv.second.m, kv.second.v });
        }
        for (const auto & kv : scale_params) {
            st.scales.push_back({ kv.second.name, (int32_t) kv.second.dtype, kv.second.K, kv.second.M, kv.second.E, {}, kv.second.best_delta, kv.second.m, kv.second.v });
        }
        std::string cerr;
        if (!amp_polish_ckpt_save_atomic(opts.ckpt_path, st, &cerr)) {
            fprintf(stderr, "WARNING: failed saving polish checkpoint '%s': %s\n", opts.ckpt_path.c_str(), cerr.c_str());
        }
    };

    const auto & batches = fd_mode ? val_seqs : train_seqs;
    auto batch_loss_gpu_ready = [&](size_t start) -> bool {
#ifdef GGML_USE_CUDA
        if (opts.cpu_only || sps <= 0) return false;
        for (int si = 0; si < sps; ++si) {
            const size_t idx = (start + (size_t) si) % batches.size();
            const bool ready = fd_mode ? val_pre[idx].gpu_ready : train_pre[idx].gpu_ready;
            if (!ready) return false;
        }
        return true;
#else
        (void) start;
        return false;
#endif
    };

    auto batch_loss = [&](size_t start, std::vector<double> * per_token = nullptr) -> double {
        tape.detach_copy_free(sctx);
        common_batch batch(sctx);
        if (per_token) per_token->clear();
        std::vector<size_t> bidxs((size_t) sps);
        std::vector<std::pair<int32_t, int32_t>> bshapes((size_t) sps);
        for (int si = 0; si < sps; ++si) {
            const size_t bidx = (start + (size_t) si) % batches.size();
            bidxs[(size_t) si] = bidx;
            bshapes[(size_t) si] = { seq_len, (int32_t) batches[bidx].prefix_toks.size() };
        }
        std::vector<double> seq_totals((size_t) sps, 0.0);
        std::vector<std::vector<double>> pt_by_seq;
        if (per_token) pt_by_seq.resize((size_t) sps);

        const auto buckets = amp_polish_bucket_eval_seqs(bshapes, s_eval_batch);
        std::vector<const float *> lptrs((size_t) seq_len, nullptr);
        std::vector<double> gpu_losses;
        for (const auto & big_chunk : buckets) {
            const int32_t pre = (int32_t) batches[bidxs[big_chunk[0]]].prefix_toks.size();
            const int32_t eff_b = effective_ctx_eval_batch(sctx, s_eval_batch, seq_len, pre);
            for (size_t off = 0; off < big_chunk.size(); off += (size_t) eff_b) {
                const size_t end = std::min(big_chunk.size(), off + (size_t) eff_b);
                std::vector<const std::vector<llama_token> *> pref_ptrs, tok_ptrs;
                pref_ptrs.reserve(end - off);
                tok_ptrs.reserve(end - off);
                for (size_t j = off; j < end; ++j) {
                    const size_t bidx = bidxs[big_chunk[j]];
                    pref_ptrs.push_back(&batches[bidx].prefix_toks);
                    tok_ptrs.push_back(&batches[bidx].toks);
                }
                if (!decode_eval_batch(sctx, batch, pref_ptrs, tok_ptrs, seq_len)) return -1;
                for (size_t bi = 0; bi < end - off; ++bi) {
                    const size_t si = big_chunk[off + bi];
                    const size_t bidx = bidxs[si];
                    const auto & seq = batches[bidx];
                    const int32_t base_i = (int32_t) (bi * (size_t) seq_len);
                    for (int k = 0; k < seq_len; ++k) {
                        lptrs[(size_t) k] = llama_get_logits_ith(sctx, base_i + k);
                        if (!lptrs[(size_t) k]) return -1;
                    }
                    double stot = 0.0;
                    if (per_token) pt_by_seq[si].reserve((size_t) seq_len);
                    bool used_gpu = false;
#ifdef GGML_USE_CUDA
                    if (!opts.cpu_only) {
                        const bool ready = fd_mode ? val_pre[bidx].gpu_ready : train_pre[bidx].gpu_ready;
                        const auto & tg  = fd_mode ? val_pre[bidx].loss_tg   : train_pre[bidx].loss_tg;
                        const auto & tw_pool = fd_mode ? val_tail_w : train_tail_w;
                        if (ready && amp_yaqa_cuda_eval_loss_batch(lptrs.data(), tg, gpu_losses) &&
                            (int32_t) gpu_losses.size() == seq_len) {
                            const int32_t pre_len = (int32_t) seq.prefix_toks.size();
                            for (int k = 0; k < seq_len; ++k) {
                                double loss = 0.0;
                                const bool tm_ok = !opts.tmask || seq.tgt[k];
                                const bool ls_ok = (loss_start <= 0) || (pre_len + k >= loss_start);
                                if (tm_ok && ls_ok) {
                                    double tw = (double) tm_train_w;
                                    if (opts.tail_weight_beta > 0.0 && bidx < tw_pool.size()) {
                                        if (fd_mode) {
                                            const double p0 = seq.pos[(size_t) k].probs.empty() ? 0.0 : (double) seq.pos[(size_t) k].probs[0];
                                            tw = amp_polish_tail_raw_weight(p0, opts.tail_weight_beta, opts.tail_weight_tau, opts.tail_weight_temp) *
                                                 val_tail_inv_mean * (double) tm_train_w;
                                        } else {
                                            tw = (double) (float) ((double) tm_train_w * (double) tw_pool[bidx][(size_t) k]);
                                        }
                                    }
                                    loss = gpu_losses[(size_t) k] * tw;
                                    if (!(loss >= 0.0) || !std::isfinite(loss)) return -1;
                                }
                                if (per_token) pt_by_seq[si].push_back(loss);
                                stot += loss;
                            }
                            used_gpu = true;
                        }
                    }
#endif
                    if (!used_gpu) {
                        const int32_t pre_len = (int32_t) seq.prefix_toks.size();
                        const double inv_mean = fd_mode ? val_tail_inv_mean : train_tail_inv_mean;
                        for (int k = 0; k < seq_len; ++k) {
                            double loss = 0;
                            const bool tm_ok = !opts.tmask || seq.tgt[k];
                            const bool ls_ok = (loss_start <= 0) || (pre_len + k >= loss_start);
                            if (tm_ok && ls_ok) {
                                loss = amp_compute_polish_loss_and_grad_weighted(lptrs[(size_t) k], n_vocab, seq.pos[k], opts, nullptr, inv_mean) * tm_train_w;
                                if (!(loss >= 0) || !std::isfinite(loss)) return -1;
                            }
                            if (per_token) pt_by_seq[si].push_back(loss);
                            stot += loss;
                        }
                    }
                    seq_totals[si] = stot;
                }
            }
        }
        double total = 0.0;
        for (int si = 0; si < sps; ++si) {
            total += seq_totals[(size_t) si];
            if (per_token) {
                per_token->insert(per_token->end(), pt_by_seq[(size_t) si].begin(), pt_by_seq[(size_t) si].end());
            }
        }
        return total / ((double) sps * seq_len);
    };

    auto run_fd_check = [&](double taped) -> bool {
        std::vector<double> baseline, plus, minus;
        const double base = batch_loss(0, &baseline);
        const double repeat = batch_loss(0);
        printf("[amp-kl-polish] FD-CHECK base %.10g repeat %.10g tape %.10g |diff| %.3g\n", base, repeat, taped, std::abs(base - taped));
        if (base < 0 || repeat < 0 || std::abs(base - repeat) > 1e-8 || std::abs(base - taped) > 1e-8) {
            sum.error_msg = "FD baseline mismatch between repeat or tape and evaluation";
            return false;
        }

        // A quantized forward gives secants of the actual rounded function. The tape differentiates its continuous surrogate.
        struct Direction {
            NormParamState * norm;
            RowScaleParamState * scale;
            std::vector<float> d;
        };
        std::map<std::string, std::vector<std::string>> groups;
        std::map<int, std::vector<std::string>> layers;
        std::map<int, double> sensitivity;
        std::map<std::string, double> predictions;
        const double ntok = (double) sps * seq_len;
        auto add = [&](const std::string & name, const std::vector<float> & grad, const float * w, double eps) {
            const int layer = parse_blk_idx(name);
            const std::string role = layer < 0 ? name : name.substr(name.find('.', 4) + 1);
            groups[(w ? "norm " : "scale ") + role].push_back(name);
            if (!w) groups[std::string("format ") + ggml_type_name(scale_params.at(name).dtype)].push_back(name);
            if (layer >= 0) layers[layer].push_back(name);
            double pred = 0;
            for (size_t i = 0; i < grad.size(); ++i) pred += std::abs((double) grad[i] * (w ? w[i] : 1.0));
            sensitivity[layer] += predictions[name] = pred * eps / ntok;
        };
        for (const auto & kv : norm_params) add(kv.first, kv.second.grad, kv.second.w0.data(), opts.fd_check_eps_norm);
        for (const auto & kv : scale_params) add(kv.first, kv.second.grad, nullptr, opts.fd_check_eps_scale);
        if (groups.empty()) return false;
        if (!scale_params.empty()) {
            printf("[amp-kl-polish] FD-CHECK row log-steps smaller than %.5g can leave every FP16 header unchanged.\n", std::log1p(1.0 / 4096));
        }
        if (std::getenv("AMP_FD_PROFILE") || std::getenv("AMP_FD_PROFILE_ONLY")) {
            for (const auto & kv : sensitivity) {
                printf("[amp-kl-polish] FD-PROFILE blk %d total %.5g", kv.first, kv.second);
                for (const auto & p : predictions) if (parse_blk_idx(p.first) == kv.first) printf(" %s %.4g", p.first.c_str(), p.second);
                printf("\n");
            }
            if (std::getenv("AMP_FD_PROFILE_ONLY")) return true;
        }
        const char * sweep = std::getenv("AMP_FD_TSWEEP_LAYERS");
        std::vector<int> selected;
        if (sweep) {
            groups.clear();
            for (const char * p = sweep; *p;) {
                char * end = nullptr;
                const long b = std::strtol(p, &end, 10);
                if (p == end || b < 0 || b > INT32_MAX || (*end && *end != ',')) return false;
                selected.push_back((int) b);
                p = *end ? end + 1 : end;
            }
        } else if (!layers.empty()) {
            selected = { layers.begin()->first, std::next(layers.begin(), layers.size() / 2)->first, layers.rbegin()->first };
            selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
        }
        for (int b : selected) {
            if (!layers.count(b)) return false;
            for (const auto & name : layers.at(b)) {
                groups["layer " + std::to_string(b) + (norm_params.count(name) ? " norms" : " scales")].push_back(name);
            }
        }

        std::mt19937 rng(1337);
        if (opts.fd_no_fa) printf("[amp-kl-polish] FD-CHECK flash attention disabled for both models. Weight and activation rounding can still apply.\n");
        if (deep_frac > 0) printf("[amp-kl-polish] FD-CHECK recomputes prefixes. The tape treats prefix state as constant.\n");
        sum.fd_groups = (uint32_t) groups.size();
        for (auto & group : groups) {
            std::sort(group.second.begin(), group.second.end());
            for (int random = 0; random < 2; ++random) {
                bool agree = true;
                std::vector<Direction> dirs;
                double pred = 0;
                for (const auto & name : group.second) {
                    auto * np = norm_params.count(name) ? &norm_params.at(name) : nullptr;
                    auto * sp = np ? nullptr : &scale_params.at(name);
                    const auto & grad = np ? np->grad : sp->grad;
                    const double eps = np ? opts.fd_check_eps_norm : opts.fd_check_eps_scale;
                    dirs.push_back({np, sp, std::vector<float>(grad.size())});
                    auto & d = dirs.back().d;
                    for (size_t i = 0; i < d.size(); ++i) {
                        const double g = (double) grad[i] * (np ? np->w0[i] : 1.0);
                        d[i] = (float) (eps * (random ? ((rng() & 1) ? 1 : -1) : (g > 0) - (g < 0)));
                        pred += g * d[i] / ntok;
                    }
                }
                auto set_t = [&](double t) {
                    for (const auto & dir : dirs) {
                        for (size_t i = 0; i < dir.d.size(); ++i) {
                            const double delta = t * dir.d[i];
                            if (dir.norm) dir.norm->w[i] = (float) (dir.norm->w0[i] * (1 + delta));
                            else dir.scale->delta[i] = (float) delta;
                        }
                    }
                    push_params_to_live(&group.second);
                };
                const std::vector<double> ts = sweep && !random ? std::vector<double>{1, .3, .1, .03, .01, .003}
                                                               : std::vector<double>{1, .5};
                for (double t : ts) {
                    set_t(t);
                    const double lp = batch_loss(0, &plus);
                    set_t(-t);
                    const double lm = batch_loss(0, &minus);
                    if (lp < 0 || lm < 0) return false;
                    const double fd = (lp - lm) / (2 * t);
                    double peak = 0;
                    size_t idx = 0;
                    for (size_t i = 0; i < plus.size(); ++i) {
                        const double delta = std::max(std::abs(plus[i] - baseline[i]), std::abs(minus[i] - baseline[i]));
                        if (delta > peak) { peak = delta; idx = i; }
                    }
                    const double ratio = std::abs(pred) > 1e-15 ? fd / pred : NAN;
                    const double abs_err = std::abs(fd - pred);
                    const double cancel_floor = 1e-3 * (std::abs(lp - base) + std::abs(lm - base)) / (2.0 * t);
                    agree &= std::isfinite(ratio) && abs_err <= 0.05 * std::abs(pred) + cancel_floor;
                    printf("[amp-kl-polish] FD-CHECK %s %s t=%.3g pred=%+.5g fd=%+.5g r=%.4g dL+=%+.5g dL-=%+.5g max|dL_token|=%.5g seq=%zu tok=%zu\n",
                           group.first.c_str(), random ? "random" : "sign", t, pred, fd, ratio, lp - base, lm - base, peak, idx / seq_len, idx % seq_len);
                }
                set_t(0);
                if (agree) ++(random ? sum.fd_random_agree : sum.fd_sign_agree);
            }
            fflush(stdout);
        }
        printf("[amp-kl-polish] FD-CHECK within 5%% at all steps: sign %u/%u, random %u/%u. Quantized activations, rounded headers and routing can change discretely.\n",
               sum.fd_sign_agree, sum.fd_groups, sum.fd_random_agree, sum.fd_groups);
        return !groups.empty();
    };

    bool    active_finite_grad   = true;
    int32_t active_si            = 0;
    int32_t active_n_seqs        = 1;
    bool    active_moe_cpu_batch_unsafe = false;
    bool    active_apply_pending = false;
    bool    any_lazy_restored    = false;
    const bool has_moe_row_scales = std::any_of(
        student_tensor_names.begin(), student_tensor_names.end(),
        [](const std::string & nm) {
            return nm.find("_exps") != std::string::npos || nm.find("_exp.") != std::string::npos;
        });
    auto accumulate_rows = [&](const std::string & wn, const float * x, const float * dy,
                               int64_t tokens, int64_t heads, int64_t width, float * grad, int expert = -1) {
        if (!grad) return;
        const auto stats = amp_polish_accumulate_rows(x, dy, tokens, heads, width, grad, fd_mode ? 0.0 : 8.0, nt);
        active_finite_grad &= stats.valid;
        sum.token_rows_clipped += stats.clipped;
        if ((fd_mode && (active_si == 0 || stats.peak > 8 * stats.median)) || (opts.verbose && stats.clipped)) {
            printf("[amp-kl-polish] %s seq=%d %s expert=%d row=%lld peak=%.4g median=%.4g ratio=%.2f clipped=%zu\n",
                   fd_mode ? "FD-GRAD" : "GRAD", active_si, wn.c_str(), expert, (long long) stats.index, stats.peak,
                   stats.median, stats.median > 0 ? stats.peak / stats.median : 0, stats.clipped);
        }
    };
    // S12: keep per-sequence 8x-median clipping identical to B=1 by slicing sequence-major batches per sequence.
    auto accumulate_rows_seq_major = [&](const std::string & wn, const float * x, const float * dy,
                                         int64_t tokens, int64_t heads, int64_t width, float * grad, int expert = -1) {
        if (!grad || !x || !dy || tokens <= 0 || heads <= 0 || width <= 0) return;
        const int32_t B = std::max<int32_t>(1, active_n_seqs);
        if (B > 1 && tokens % B == 0) {
            const int64_t sub_tok = tokens / B;
            const size_t stride = (size_t) sub_tok * (size_t) heads * (size_t) width;
            for (int32_t b = 0; b < B; ++b) {
                accumulate_rows(wn, x + (size_t) b * stride, dy + (size_t) b * stride,
                                sub_tok, heads, width, grad, expert);
            }
            return;
        }
        accumulate_rows(wn, x, dy, tokens, heads, width, grad, expert);
    };
    auto get_or_init_scale_param = [&](const std::string & wn, const ggml_tensor * wt,
                                       int64_t M, int64_t K) -> RowScaleParamState * {
        if (!is_row_scale_eligible(wn, wt, M, K)) {
            return nullptr;
        }
        const int64_t E = std::max<int64_t>(1, wt->ne[2]);
        auto it = scale_params.find(wn);
        if (it != scale_params.end()) {
            return (it->second.M == M && it->second.K == K && it->second.E == E) ? &it->second : nullptr;
        }

        RowScaleParamState sp;
        sp.name        = wn;
        sp.live_tensor = const_cast<ggml_tensor *>(wt);
        sp.dtype       = wt->type;
        sp.M           = M;
        sp.E           = E;
        sp.K           = K;
        sp.layout      = compute_v3_scale_layout(wt->type, M, K, E);
        if (!sp.layout.valid) return nullptr;
        sp.tot_rows = E * M;
        const size_t nb = ggml_nbytes(wt);
        if (nb != (size_t) sp.layout.n_slabs * sp.layout.slab_b) return nullptr;
        if (sp.layout.hdr_kind == 5) {
            sp.d0_f32_bits.resize((size_t) (sp.layout.n_slabs * 16));
        } else {
            sp.d0_u16.resize((size_t) (sp.layout.n_slabs * sp.layout.n_sp * 16));
        }
        auto extract_slab_range = [&](const uint8_t * src_buf, int64_t g_base, int64_t g_cnt) {
            for (int64_t dg = 0; dg < g_cnt; ++dg) {
                const int64_t g = g_base + dg;
                if (sp.layout.hdr_kind == 4) {
                    const size_t seg_u16 = (size_t) (16 * sp.layout.n_sp);
                    std::memcpy(sp.d0_u16.data() + (size_t) g * seg_u16,
                                src_buf + (size_t) dg * sp.layout.slab_b + sp.layout.tail_off,
                                seg_u16 * 2u);
                    continue;
                }
                if (sp.layout.hdr_kind == 5) {
                    std::memcpy(sp.d0_f32_bits.data() + (size_t) g * 16u,
                                src_buf + (size_t) dg * sp.layout.slab_b + sp.layout.tail_off,
                                64);
                    continue;
                }
                for (int64_t s = 0; s < sp.layout.n_sp; ++s) {
                    uint16_t * dst_d0 = sp.d0_u16.data() + (size_t) ((g * sp.layout.n_sp + s) * 16);
                    const uint8_t * hdr_p = (sp.layout.hdr_kind == 3)
                        ? (src_buf + (size_t) dg * sp.layout.slab_b + sp.layout.tail_off)
                        : (src_buf + (size_t) dg * sp.layout.slab_b + (size_t) s * sp.layout.blk_b +
                           ((sp.layout.hdr_kind == 1 && ((s & 1) == 0)) ? 1664u : 0u));
                    if (sp.layout.hdr_kind == 2) {
                        const uint32_t * ds = reinterpret_cast<const uint32_t *>(hdr_p);
                        for (int r = 0; r < 16; ++r) dst_d0[r] = (uint16_t) (ds[r] & 0xFFFFu);
                    } else {
                        std::memcpy(dst_d0, hdr_p, 32);
                    }
                }
            }
        };
        if (wt->buffer && ggml_backend_buffer_is_host(wt->buffer)) {
            extract_slab_range(reinterpret_cast<const uint8_t *>(wt->data), 0, sp.layout.n_slabs);
        } else {
            const int64_t chunk_slabs = std::max<int64_t>(1, (16LL * 1024LL * 1024LL) / (int64_t) sp.layout.slab_b);
            std::vector<uint8_t> tmp((size_t) std::min<int64_t>(chunk_slabs, sp.layout.n_slabs) * sp.layout.slab_b);
            for (int64_t g0 = 0; g0 < sp.layout.n_slabs; g0 += chunk_slabs) {
                const int64_t ng = std::min<int64_t>(chunk_slabs, sp.layout.n_slabs - g0);
                const size_t rd_b = (size_t) ng * sp.layout.slab_b;
                ggml_backend_tensor_get(wt, tmp.data(), (size_t) g0 * sp.layout.slab_b, rd_b);
                extract_slab_range(tmp.data(), g0, ng);
            }
        }
        sp.delta.assign((size_t) sp.tot_rows, 0.0f);
        sp.cur_mul.assign((size_t) sp.tot_rows, 1.0f);
        sp.best_delta.assign((size_t) sp.tot_rows, 0.0f);
        sp.grad.assign((size_t) sp.tot_rows, 0.0f);
        sp.m.assign((size_t) sp.tot_rows, 0.0f);
        sp.v.assign((size_t) sp.tot_rows, 0.0f);
        sp.expert_hits.assign((size_t) std::max<int64_t>(1, sp.E), 0u);
        if (active_apply_pending) {
            auto pit = pending_scales.find(wn);
            if (pit != pending_scales.end() && pit->second.dtype == (int32_t) wt->type &&
                pit->second.K == K && pit->second.M == M && pit->second.E == E &&
                pit->second.best_delta.size() == (size_t) sp.tot_rows) {
                sp.best_delta = std::move(pit->second.best_delta);
                sp.delta      = sp.best_delta;
                if (pit->second.m.size() == (size_t) sp.tot_rows && pit->second.v.size() == (size_t) sp.tot_rows) {
                    sp.m = std::move(pit->second.m);
                    sp.v = std::move(pit->second.v);
                }
                for (float d : sp.best_delta) { if (d != 0.0f) { any_lazy_restored = true; break; } }
                pending_scales.erase(pit);
            }
        }
        it = scale_params.emplace(wn, std::move(sp)).first;
        return &it->second;
    };

    AmpBackwardHooks hooks;
    if (opts.polish_norms) {
        hooks.on_norm_weight = [&](const std::string & wn, const ggml_tensor * wt, const float * gw, int64_t K) {
            if (is_param_skipped(wn) || wn.find("norm") == std::string::npos ||
                !ggml_is_vector(wt) || wt->ne[0] != K) return;
            if (wt->type != GGML_TYPE_F32 && wt->type != GGML_TYPE_F16 && wt->type != GGML_TYPE_BF16) return;
            auto it = norm_params.find(wn);
            if (it == norm_params.end()) {
                NormParamState np;
                np.name        = wn;
                np.live_tensor = const_cast<ggml_tensor *>(wt);
                np.dtype       = wt->type;
                np.K           = K;
                const size_t nb = ggml_nbytes(wt);
                std::vector<uint8_t> raw(nb);
                ggml_backend_tensor_get(wt, raw.data(), 0, nb);
                np.w0.resize((size_t) K);
                if (wt->type == GGML_TYPE_F32) std::memcpy(np.w0.data(), raw.data(), nb);
                else if (wt->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), np.w0.data(), K);
                else ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw.data()), np.w0.data(), K);
                np.w      = np.w0;
                if (norm_mult_mode) np.delta.assign((size_t) K, 0.0f);
                np.best_w = np.w0;
                np.best_delta = np.delta;
                np.grad.assign((size_t) K, 0.0f);
                np.m.assign((size_t) K, 0.0f);
                np.v.assign((size_t) K, 0.0f);
                if (active_apply_pending) {
                    auto pit = pending_norms.find(wn);
                    if (pit != pending_norms.end() && pit->second.dtype == (int32_t) wt->type &&
                        pit->second.K == K && pit->second.best_w.size() == (size_t) K &&
                        pit->second.best_delta.size() == np.delta.size()) {
                        np.best_w     = std::move(pit->second.best_w);
                        np.best_delta = std::move(pit->second.best_delta);
                        np.w          = np.best_w;
                        np.delta      = np.best_delta;
                        if (pit->second.m.size() == (size_t) K && pit->second.v.size() == (size_t) K) {
                            np.m = std::move(pit->second.m);
                            np.v = std::move(pit->second.v);
                        }
                        any_lazy_restored = true;
                        pending_norms.erase(pit);
                    }
                }
                it = norm_params.emplace(wn, std::move(np)).first;
            }
            if (gw) {
                for (int64_t c = 0; c < K; ++c) it->second.grad[(size_t) c] += gw[c];
            }
        };
        hooks.on_norm_rows = [&](const std::string & wn, const ggml_tensor * wt, const float * x,
                                 const float * dy, int64_t rows, int64_t K) {
            hooks.on_norm_weight(wn, wt, nullptr, K);
            const auto it = norm_params.find(wn);
            if (it == norm_params.end() || !x || !dy || rows <= 0) return;
            const int64_t B = std::max<int32_t>(1, active_n_seqs);
            const int64_t b_tokens = B * (int64_t) seq_len;
            if (b_tokens > 0 && rows % b_tokens == 0) {
                const int64_t heads = rows / b_tokens;
                accumulate_rows_seq_major(wn, x, dy, b_tokens, heads, K, it->second.grad.data());
            } else {
                accumulate_rows_seq_major(wn, x, dy, rows, 1, K, it->second.grad.data());
            }
        };
        hooks.on_norm_rows_gpu = [&](const std::string & wn, const ggml_tensor * wt, const float * d_x,
                                     const float * d_dy, int64_t tokens, int64_t heads, int64_t K) -> bool {
            if (!d_x || !d_dy || tokens <= 0 || heads <= 0 || K <= 0) return false;
            hooks.on_norm_weight(wn, wt, nullptr, K);
            auto it = norm_params.find(wn);
            if (it == norm_params.end()) return true;
            const int32_t B = std::max<int32_t>(1, active_n_seqs);
            const int32_t slices = (B > 1 && tokens % B == 0) ? B : 1;
            const int64_t sub_tok = tokens / slices;
            const size_t stride = (size_t) sub_tok * (size_t) heads * (size_t) K;
            std::vector<float> h_tmp((size_t) K, 0.0f);
            std::vector<float> staged_grad((size_t) K, 0.0f);
            uint64_t staged_clipped = 0;
            bool staged_finite = true;
            std::vector<std::string> staged_logs;
            for (int32_t b = 0; b < slices; ++b) {
                std::fill(h_tmp.begin(), h_tmp.end(), 0.0f);
                AmpGpuNormRowStats st{};
                if (!amp_polish_gpu_norm_rows_accum(
                        d_x + (size_t) b * stride, d_dy + (size_t) b * stride,
                        sub_tok, heads, K, fd_mode ? 0.0 : 8.0, h_tmp.data(), &st)) {
                    return false; // Nothing committed yet so CPU fallback never double-counts partial slices.
                }
                staged_finite &= st.valid;
                staged_clipped += st.clipped;
                for (int64_t c = 0; c < K; ++c) staged_grad[(size_t) c] += h_tmp[(size_t) c];
                if ((fd_mode && (active_si == 0 || st.peak > 8 * st.median)) || (opts.verbose && st.clipped)) {
                    char lbuf[256];
                    std::snprintf(lbuf, sizeof(lbuf),
                                  "[amp-kl-polish] %s seq=%d %s expert=-1 row=%lld peak=%.4g median=%.4g ratio=%.2f clipped=%zu (gpu)\n",
                                  fd_mode ? "FD-GRAD" : "GRAD", active_si + b, wn.c_str(), (long long) st.index, st.peak,
                                  st.median, st.median > 0 ? st.peak / st.median : 0, st.clipped);
                    staged_logs.emplace_back(lbuf);
                }
            }
            active_finite_grad &= staged_finite;
            sum.token_rows_clipped += staged_clipped;
            for (int64_t c = 0; c < K; ++c) it->second.grad[(size_t) c] += staged_grad[(size_t) c];
            for (const auto & ln : staged_logs) std::fputs(ln.c_str(), stdout);
            return true;
        };
    }
    if (opts.polish_biases) {
        hooks.on_bias = [&](const std::string & wn, const ggml_tensor * wt, const float * gb, int64_t K) {
            if (!gb || K <= 0 || !wt || wt->ne[0] != K || is_param_skipped(wn)) return;
            if (!amp_polish_is_bias_tensor(wn, wt, opts.polish_bias_pattern)) return;
            auto it = bias_params.find(wn);
            if (it == bias_params.end()) {
                NormParamState bp;
                bp.name        = wn;
                bp.live_tensor = const_cast<ggml_tensor *>(wt);
                bp.dtype       = wt->type;
                bp.K           = K;
                const size_t nb = ggml_nbytes(wt);
                std::vector<uint8_t> raw(nb);
                ggml_backend_tensor_get(wt, raw.data(), 0, nb);
                bp.w0.resize((size_t) K);
                if (wt->type == GGML_TYPE_F32) std::memcpy(bp.w0.data(), raw.data(), nb);
                else if (wt->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), bp.w0.data(), K);
                else ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw.data()), bp.w0.data(), K);
                bp.w      = bp.w0;
                bp.best_w = bp.w0;
                bp.grad.assign((size_t) K, 0.0f);
                bp.m.assign((size_t) K, 0.0f);
                bp.v.assign((size_t) K, 0.0f);
                if (active_apply_pending) {
                    auto pit = pending_biases.find(wn);
                    if (pit != pending_biases.end() && pit->second.dtype == (int32_t) wt->type &&
                        pit->second.K == K && pit->second.best_w.size() == (size_t) K) {
                        bp.best_w = std::move(pit->second.best_w);
                        bp.w      = bp.best_w;
                        if (pit->second.m.size() == (size_t) K && pit->second.v.size() == (size_t) K) {
                            bp.m = std::move(pit->second.m);
                            bp.v = std::move(pit->second.v);
                        }
                        any_lazy_restored = true;
                        pending_biases.erase(pit);
                    }
                }
                it = bias_params.emplace(wn, std::move(bp)).first;
            }
            for (int64_t c = 0; c < K; ++c) it->second.grad[(size_t) c] += gb[c];
        };
    }
    const bool gpu_rowdot_opt_in = [] {
        const char * e = std::getenv("AMP_POLISH_GPU_ROWDOT");
        return e && e[0] == '1';
    }();
    if (opts.polish_row_scales) {
        // Keep row scales on the clipped on_linear/on_moe_linear path by default (rowdot.cu is currently unclipped);
        // opt in via AMP_POLISH_GPU_ROWDOT=1 once per-sequence 8x-median clipping is implemented on GPU.
        hooks.prefer_row_scale_grad = gpu_rowdot_opt_in && !(opts.moe_hit_norm_alpha > 0.0);
        hooks.is_segmented_scale_fn = [&](const std::string & wn, const ggml_tensor * wt) -> bool {
            if (!wt || !is_row_scale_eligible(wn, wt, wt->ne[1], wt->ne[0])) return true;
            const auto lay = compute_v3_scale_layout(wt->type, wt->ne[1], wt->ne[0], std::max<int64_t>(1, wt->ne[2]));
            return !lay.valid || lay.hdr_kind == 4;
        };
        hooks.on_linear = [&](const std::string & wn, const ggml_tensor * wt,
                              const float *, const float * Y, const float * G,
                              int64_t T, int64_t M, int64_t K) {
            if (!Y || !G || wt->ne[2] > 1) return;
            RowScaleParamState * sp = get_or_init_scale_param(wn, wt, M, K);
            if (!sp || sp->E != 1) return;
            if (!sp->expert_hits.empty() && T > 0) sp->expert_hits[0] += (uint64_t) T;
            accumulate_rows_seq_major(wn, Y, G, T, 1, M, sp->grad.data());
        };
        hooks.on_moe_linear = [&](const std::string & wn, const ggml_tensor * wt,
                                  int32_t expert_idx, const float *, const float * Y_ex, const float * G_ex,
                                  int64_t ns, int64_t M, int64_t K) {
            if (!Y_ex || !G_ex || ns <= 0 || !wt || wt->ne[2] < 1) return;
            if (active_n_seqs > 1) {
                // CPU MoE expert rows are interleaved across sequences with no row-to-seq map;
                // trigger clean snapshot/restore fallback to B=1 so per-seq clipping remains exact.
                active_moe_cpu_batch_unsafe = true;
                active_finite_grad = false;
                return;
            }
            RowScaleParamState * sp = get_or_init_scale_param(wn, wt, M, K);
            if (!sp || expert_idx < 0 || expert_idx >= sp->E || sp->M != M || sp->K != K) return;
            if ((size_t) expert_idx < sp->expert_hits.size()) sp->expert_hits[(size_t) expert_idx] += (uint64_t) ns;
            float * g_exp = sp->grad.data() + (size_t) expert_idx * (size_t) M;
            accumulate_rows(wn, Y_ex, G_ex, ns, 1, M, g_exp, expert_idx);
        };
        hooks.on_row_scale_grad = [&](const std::string & wn, const ggml_tensor * wt,
                                      const float * g_scale, int64_t M, int64_t K) {
            if (!g_scale || !wt || M <= 0 || K <= 0 || wt->ne[2] > 1) return;
            RowScaleParamState * sp = get_or_init_scale_param(wn, wt, M, K);
            if (!sp || sp->E != 1 || sp->M != M || sp->K != K) return;
            for (int64_t r = 0; r < M; ++r) {
                const float g = g_scale[(size_t) r];
                if (!std::isfinite(g)) { active_finite_grad = false; return; }
                sp->grad[(size_t) r] += g;
            }
        };
        hooks.on_moe_row_scale_grad = [&](const std::string & wn, const ggml_tensor * wt,
                                          int32_t expert_idx, const float * g_scale, int64_t M, int64_t K) {
            if (!g_scale || !wt || M <= 0 || K <= 0 || wt->ne[2] < 1) return;
            RowScaleParamState * sp = get_or_init_scale_param(wn, wt, M, K);
            if (!sp || expert_idx < 0 || expert_idx >= sp->E || sp->M != M || sp->K != K) return;
            float * g_exp = sp->grad.data() + (size_t) expert_idx * (size_t) M;
            for (int64_t r = 0; r < M; ++r) {
                const float g = g_scale[(size_t) r];
                if (!std::isfinite(g)) { active_finite_grad = false; return; }
                g_exp[(size_t) r] += g;
            }
        };
    }
    if (opts.polish_input_scales) {
        // Do not force unclipped GPU rowdot for row scales when input scales are also enabled.
        if (!opts.polish_row_scales || gpu_rowdot_opt_in) {
            hooks.prefer_row_scale_grad = gpu_rowdot_opt_in && !(opts.moe_hit_norm_alpha > 0.0);
        }
        auto get_or_init_input_scale_param = [&](const std::string & wn, const ggml_tensor * wt,
                                                 int64_t M, int64_t K) -> AmpInputScaleState * {
            if (!wt || M <= 0 || K <= 0 || is_param_skipped(wn) || wn == "token_embd.weight") return nullptr;
            auto it = input_scale_params.find(wn);
            if (it == input_scale_params.end()) {
                AmpInputScaleState st;
                st.name     = wn;
                st.K        = K;
                st.M        = M;
                st.foldable = (wt->type == GGML_TYPE_F32 && wt->ne[2] == 1 && wt->ne[3] == 1 && wt->buffer != nullptr);
                st.delta.assign((size_t) K, 0.0f);
                st.best_delta.assign((size_t) K, 0.0f);
                st.grad.assign((size_t) K, 0.0f);
                st.m.assign((size_t) K, 0.0f);
                st.v.assign((size_t) K, 0.0f);
                it = input_scale_params.emplace(wn, std::move(st)).first;
                input_scale_tensors[wn] = const_cast<ggml_tensor *>(wt);
                if (it->second.foldable) {
                    std::vector<float> w0((size_t) (M * K));
                    const size_t nb = (size_t) (M * K) * sizeof(float);
                    if (ggml_backend_buffer_is_host(wt->buffer)) {
                        std::memcpy(w0.data(), wt->data, nb);
                    } else {
                        ggml_backend_tensor_get(wt, w0.data(), 0, nb);
                    }
                    input_scale_w0_f32[wn] = std::move(w0);
                }
            }
            return (it->second.K == K) ? &it->second : nullptr;
        };
        hooks.on_input_scale_grad = [&, get_or_init_input_scale_param](const std::string & wn, const ggml_tensor * wt,
                                                                       const float * X, const float * G_in,
                                                                       int64_t T, int64_t M, int64_t K) {
            if (!X || !G_in || T <= 0) return;
            AmpInputScaleState * st = get_or_init_input_scale_param(wn, wt, M, K);
            if (!st) return;
            (void) amp_polish_input_scale_grad(X, G_in, T, K, st->grad.data(), 0.0, nt);
        };
        hooks.on_input_scale_grad_vec = [&, get_or_init_input_scale_param](const std::string & wn, const ggml_tensor * wt,
                                                                           const float * g_in_scale, int64_t K) {
            if (!g_in_scale || !wt || K <= 0) return;
            AmpInputScaleState * st = get_or_init_input_scale_param(wn, wt, wt->ne[1], K);
            if (!st) return;
            for (int64_t c = 0; c < K; ++c) {
                const float g = g_in_scale[(size_t) c];
                if (!std::isfinite(g)) { active_finite_grad = false; return; }
                st->grad[(size_t) c] += g;
            }
        };
    }

    if (ckpt_loaded && !train_seqs.empty()) {
        // Run one zero-gradient discovery pass so live tensor pointers & baseline d0_u16 are populated
        // and the checkpointed best weights/deltas are pushed to live BEFORE resuming optimization.
        active_finite_grad   = true;
        active_si            = 0;
        active_apply_pending = true;
        AmpLogitGradFn zero_grad = [](int32_t, const float *, int32_t nv, float * gz) -> double {
            if (gz) std::fill(gz, gz + nv, 0.0f);
            return 0.0;
        };
        tape.set_cuda_logit_targets_fn({});
        std::string derr;
        const auto & dseq = train_seqs[0];
        const llama_token * ptoks = dseq.prefix_toks.empty() ? nullptr : dseq.prefix_toks.data();
        const double dkl = tape.run_sequence_backward(sctx, dseq.toks.data(), seq_len, zero_grad, hooks, &derr, ptoks, (int32_t) dseq.prefix_toks.size());
        if (dkl < 0.0) {
            tape.detach_copy_free(sctx);
    llama_free(sctx); llama_model_free(smodel);
            sum.error_msg = "KL polish checkpoint discovery pass failed: " + derr;
            return sum;
        }
        if (!push_params_to_live()) {
            tape.detach_copy_free(sctx); llama_free(sctx); llama_model_free(smodel);
            sum.error_msg = "failed restoring live scale headers during checkpoint discovery";
            return sum;
        }
        if (!pending_norms.empty() || !pending_biases.empty() || !pending_scales.empty()) {
            // Scan remaining train seqs until pending maps clear (stopping early after 32 idle seqs with no new restores
            // so permanently inactive/dead routed experts cannot stall startup on huge corpora).
            size_t idle_seqs = 0;
            for (size_t di = 1; di < train_seqs.size() && (!pending_norms.empty() || !pending_biases.empty() || !pending_scales.empty()); ++di) {
                const size_t before_rem = pending_norms.size() + pending_biases.size() + pending_scales.size();
                const auto & eseq = train_seqs[di];
                const llama_token * eptoks = eseq.prefix_toks.empty() ? nullptr : eseq.prefix_toks.data();
                std::string eerr;
                if (tape.run_sequence_backward(sctx, eseq.toks.data(), seq_len, zero_grad, hooks, &eerr, eptoks, (int32_t) eseq.prefix_toks.size()) < 0.0) {
                    break;
                }
                const size_t after_rem = pending_norms.size() + pending_biases.size() + pending_scales.size();
                idle_seqs = (after_rem < before_rem) ? 0u : (idle_seqs + 1u);
                if (idle_seqs >= 32u) break;
            }
            if (!push_params_to_live()) {
                tape.detach_copy_free(sctx); llama_free(sctx); llama_model_free(smodel);
                sum.error_msg = "failed restoring live scale headers after checkpoint discovery";
                return sum;
            }
            if (!pending_norms.empty() || !pending_biases.empty() || !pending_scales.empty()) {
                printf("[amp-kl-polish] checkpoint discovery restored live tensors (%zu norms, %zu biases, %zu scales still pending lazy restore)\n",
                       pending_norms.size(), pending_biases.size(), pending_scales.size());
            }
        }
        any_lazy_restored = false;
        // Re-evaluate live held-out validation metrics (and coding guard if active) after restoring checkpoint
        // deltas so a stale or failed checkpoint evaluation can never bypass the commit gate.
        const ValMetrics resumed_vm  = eval_val_metrics();
        const ValMetrics resumed_cvm = coding_guard_active ? eval_coding_guard_metrics() : ValMetrics{};
        if (amp_polish_resume_evals_valid(resumed_vm.ok, coding_guard_active, resumed_cvm.ok)) {
            printf("[amp-kl-polish] checkpoint resume live re-eval: val_loss=%.6f (ckpt recorded %.6f, baseline %.6f)\n",
                   resumed_vm.loss, best_vm.loss, vm_before.loss);
            best_vm = resumed_vm;
            if (coding_guard_active) best_cvm = resumed_cvm;
        } else {
            tape.clear_weight_cache();
            llama_free(sctx);
            llama_model_free(smodel);
            sum.error_msg = (!resumed_vm.ok)
                ? "checkpoint resume live validation re-eval failed"
                : "checkpoint resume live coding guard re-eval failed";
            return sum;
        }
    }

    sum.steps_completed = std::max<int32_t>(0, start_step - 1);

    int32_t consec_train_rejects  = 0;
    int32_t consec_val_rejects    = 0;
    int32_t consec_val_no_improve = 0;
    AmpTrialEvalCache trial_cache(trial_reuse_on);
    uint64_t total_trial_base_hits   = 0;
    uint64_t total_trial_repeat_hits = 0;
    uint64_t total_trial_evals       = 0;
    std::vector<std::string> sorted_scale_names, sorted_norm_names, sorted_bias_names, sorted_in_scale_names;
    std::vector<uint8_t> trial_hash_scratch;
    std::vector<uint16_t> trial_u16_scratch;
    std::vector<uint32_t> trial_u32_scratch;
    std::vector<float> trial_f32_scratch;

    for (int32_t step = start_step; step <= steps; ++step) {
        sum.steps_completed = step;
        for (auto & kv : norm_params)  std::fill(kv.second.grad.begin(), kv.second.grad.end(), 0.0f);
        for (auto & kv : bias_params)  std::fill(kv.second.grad.begin(), kv.second.grad.end(), 0.0f);
        for (auto & kv : scale_params) {
            std::fill(kv.second.grad.begin(), kv.second.grad.end(), 0.0f);
            std::fill(kv.second.expert_hits.begin(), kv.second.expert_hits.end(), 0u);
        }
        for (auto & kv : input_scale_params) std::fill(kv.second.grad.begin(), kv.second.grad.end(), 0.0f);

        const size_t batch_start = seq_cursor;
        double step_kl = 0.0;
        bool finite_grad = true;
        bool cuda_targets = false;
        bool all_cuda_targets = !fd_mode;
        std::atomic<bool> any_cpu_grad_fallback{false};
        bool step_used_student_batch = false;
        bool step_used_copy_free = false;
        any_lazy_restored = false;
        for (int32_t si = 0; si < sps; ) {
            // S12: group consecutive equal-n_prefix sequences into a single student batch up to s_student_batch.
            const size_t idx0 = fd_mode ? (size_t) si : (seq_cursor % train_seqs.size());
            const auto & seq0 = fd_mode ? val_seqs[idx0] : train_seqs[idx0];
            const int32_t npref0 = (int32_t) seq0.prefix_toks.size();
            const bool moe_cpu_only_rs = opts.polish_row_scales && has_moe_row_scales &&
                (opts.cpu_only || !amp_polish_gpu_tape_enabled() || !hooks.prefer_row_scale_grad);
            const int32_t max_b = (fd_mode || moe_cpu_only_rs) ? 1 : effective_ctx_eval_batch(sctx, s_student_batch, seq_len, npref0);
            std::vector<const TeacherSeqCache *> bseqs;
            std::vector<size_t> bseq_idxs;
            bseqs.reserve((size_t) max_b);
            bseq_idxs.reserve((size_t) max_b);
            bseqs.push_back(&seq0);
            bseq_idxs.push_back(idx0);
            ++seq_cursor;
            if (max_b > 1) {
                while ((int32_t) bseqs.size() < max_b && si + (int32_t) bseqs.size() < sps) {
                    const size_t cand_idx = seq_cursor % train_seqs.size();
                    const auto & cand = train_seqs[cand_idx];
                    if ((int32_t) cand.prefix_toks.size() != npref0) break;
                    bseqs.push_back(&cand);
                    bseq_idxs.push_back(cand_idx);
                    ++seq_cursor;
                }
            }
            const int32_t b_len = (int32_t) bseqs.size();
            const double cur_inv_mean = fd_mode ? val_tail_inv_mean : train_tail_inv_mean;
            auto cur_tail_w_for = [&](int32_t bidx) -> const std::vector<float> * {
                if (!(opts.tail_weight_beta > 0.0)) return nullptr;
                const size_t sidx = bseq_idxs[(size_t) bidx];
                return fd_mode ? &val_tail_w[sidx] : &train_tail_w[sidx];
            };

            auto run_one_group = [&](int32_t g_start, int32_t g_count, bool & ok_out, double & kl_sum_out, std::string & err_out) {
                ok_out = false;
                kl_sum_out = 0.0;
                AmpLogitGradFn grad_fn = [&](int32_t t_flat, const float * lg, int32_t nv, float * gz) -> double {
                    any_cpu_grad_fallback = true;
                    const int32_t bi = t_flat / seq_len;
                    const int32_t t  = t_flat % seq_len;
                    const auto & sq = *bseqs[(size_t) (g_start + bi)];
                    const bool ls_ok = (loss_start <= 0) || ((int32_t) sq.prefix_toks.size() + t >= loss_start);
                    const bool tm_ok = !opts.tmask || sq.tgt[(size_t) t];
                    if (!ls_ok || !tm_ok) {
                        if (gz) std::fill(gz, gz + nv, 0.0f);
                        return 0.0;
                    }
                    const double lt = amp_compute_polish_loss_and_grad_weighted(lg, nv, sq.pos[(size_t) t], opts, gz, cur_inv_mean);
                    if ((opts.tmask || loss_start > 0) && lt >= 0.0) {
                        if (gz) for (int32_t v = 0; v < nv; ++v) gz[v] *= tm_train_w;
                        return lt * (double) tm_train_w;
                    }
                    return lt;
                };

                tape.set_cuda_logit_targets_fn([&](int32_t n_tok_in, int32_t n_vocab_in, AmpReverseTape::CudaLogitTargets & out) -> bool {
                    if (fd_mode || n_tok_in != g_count * seq_len) return false;
                    if (g_count == 1) {
                        const bool ok = build_cuda_targets_for_seq(*bseqs[(size_t) g_start], seq_len, n_vocab_in, out, cur_tail_w_for(g_start));
                        cuda_targets |= ok;
                        all_cuda_targets &= ok;
                        return ok;
                    }
                    // Concatenate per-sequence CudaLogitTargets cleanly for batched student forward/backward.
                    AmpReverseTape::CudaLogitTargets combined;
                    combined.n_tok = n_tok_in;
                    combined.n_vocab = n_vocab_in;
                    combined.offsets.reserve((size_t) n_tok_in + 1u);
                    combined.offsets.push_back(0);
                    bool any_tw = false;
                    std::vector<std::vector<float>> part_tws((size_t) g_count);
                    for (int32_t bi = 0; bi < g_count; ++bi) {
                        AmpReverseTape::CudaLogitTargets part;
                        if (!build_cuda_targets_for_seq(*bseqs[(size_t) (g_start + bi)], seq_len, n_vocab_in, part, cur_tail_w_for(g_start + bi))) {
                            all_cuda_targets = false;
                            return false;
                        }
                        if (bi == 0) {
                            combined.mode             = part.mode;
                            combined.rev_kl_w         = part.rev_kl_w;
                            combined.inv_temp         = part.inv_temp;
                            combined.smooth_eps       = part.smooth_eps;
                            combined.hybrid_ear_w     = part.hybrid_ear_w;
                            combined.hybrid_ear_n     = part.hybrid_ear_n;
                            combined.soft_k           = part.soft_k;
                            combined.soft_beta        = part.soft_beta;
                            combined.cutoff_margin_w  = part.cutoff_margin_w;
                            combined.anti_collapse_kl = part.anti_collapse_kl;
                            if (part.mode == 4) combined.soft_anchor_offsets.push_back(0);
                        } else if (part.mode != combined.mode || part.soft_k != combined.soft_k) {
                            all_cuda_targets = false;
                            return false;
                        }
                        const int32_t id_base = (int32_t) combined.ids.size();
                        for (int32_t k = 1; k <= seq_len; ++k) {
                            combined.offsets.push_back(id_base + part.offsets[(size_t) k]);
                        }
                        combined.ids.insert(combined.ids.end(), part.ids.begin(), part.ids.end());
                        combined.probs.insert(combined.probs.end(), part.probs.begin(), part.probs.end());
                        combined.p_tail.insert(combined.p_tail.end(), part.p_tail.begin(), part.p_tail.end());
                        if (combined.mode == 2) {
                            combined.kl_counts.insert(combined.kl_counts.end(), part.kl_counts.begin(), part.kl_counts.end());
                        }
                        if (!part.token_w.empty()) {
                            any_tw = true;
                            part_tws[(size_t) bi] = std::move(part.token_w);
                        }
                        if (combined.mode == 4) {
                            combined.soft_theta_t.insert(combined.soft_theta_t.end(), part.soft_theta_t.begin(), part.soft_theta_t.end());
                            combined.soft_logits_shifted.insert(combined.soft_logits_shifted.end(), part.soft_logits_shifted.begin(), part.soft_logits_shifted.end());
                            const int32_t abase = (int32_t) combined.soft_anchor_ids.size();
                            for (int32_t k = 1; k <= seq_len; ++k) {
                                combined.soft_anchor_offsets.push_back(abase + part.soft_anchor_offsets[(size_t) k]);
                            }
                            combined.soft_anchor_ids.insert(combined.soft_anchor_ids.end(), part.soft_anchor_ids.begin(), part.soft_anchor_ids.end());
                            combined.soft_anchor_probs.insert(combined.soft_anchor_probs.end(), part.soft_anchor_probs.begin(), part.soft_anchor_probs.end());
                            combined.soft_anchor_p_tail.insert(combined.soft_anchor_p_tail.end(), part.soft_anchor_p_tail.begin(), part.soft_anchor_p_tail.end());
                        }
                    }
                    if (any_tw) {
                        combined.token_w.assign((size_t) n_tok_in, 1.0f);
                        for (int32_t bi = 0; bi < g_count; ++bi) {
                            if (part_tws[(size_t) bi].size() == (size_t) seq_len) {
                                std::copy(part_tws[(size_t) bi].begin(), part_tws[(size_t) bi].end(),
                                          combined.token_w.begin() + (size_t) bi * (size_t) seq_len);
                            }
                        }
                    }
                    out = std::move(combined);
                    cuda_targets = true;
                    return true;
                });

                active_finite_grad   = true;
                active_si            = si + g_start;
                active_n_seqs        = g_count;
                active_moe_cpu_batch_unsafe = false;
                active_apply_pending = ckpt_loaded;
                double kl = -1.0;
                if (g_count == 1) {
                    const auto & sq = *bseqs[(size_t) g_start];
                    const llama_token * ptoks = sq.prefix_toks.empty() ? nullptr : sq.prefix_toks.data();
                    kl = tape.run_sequence_backward(sctx, sq.toks.data(), seq_len, grad_fn, hooks, &err_out, ptoks, npref0);
                } else {
                    std::vector<const llama_token *> tptrs((size_t) g_count, nullptr);
                    std::vector<const llama_token *> pptrs((size_t) g_count, nullptr);
                    for (int32_t bi = 0; bi < g_count; ++bi) {
                        const auto & sq = *bseqs[(size_t) (g_start + bi)];
                        tptrs[(size_t) bi] = sq.toks.data();
                        pptrs[(size_t) bi] = sq.prefix_toks.empty() ? nullptr : sq.prefix_toks.data();
                    }
                    kl = tape.run_batch_backward(
                        sctx, tptrs.data(), seq_len, g_count, grad_fn, hooks, &err_out,
                        (npref0 > 0) ? pptrs.data() : nullptr, npref0);
                }
                active_n_seqs = 1;
                if (tape.last_seq_used_copy_free()) step_used_copy_free = true;
                if (g_count > 1 && kl >= 0.0 && active_finite_grad) step_used_student_batch = true;
                if (active_moe_cpu_batch_unsafe && err_out.empty()) {
                    err_out = "CPU MoE row-scale clipping hook cannot pool interleaved rows across batch > 1";
                }
                ok_out = (kl >= 0.0 && std::isfinite(kl) && active_finite_grad);
                kl_sum_out = ok_out ? (kl * (double) g_count) : 0.0;
            };

            // Snapshot gradients (and MoE hit counts) before batched backward so a fallback to student_batch=1 never double-counts.
            std::unordered_map<std::string, std::vector<float>> snap_norm, snap_bias, snap_scale, snap_in_scale;
            std::unordered_map<std::string, std::vector<uint64_t>> snap_hits;
            uint64_t snap_clipped = sum.token_rows_clipped;
            if (b_len > 1) {
                for (const auto & kv : norm_params)        snap_norm.emplace(kv.first, kv.second.grad);
                for (const auto & kv : bias_params)        snap_bias.emplace(kv.first, kv.second.grad);
                for (const auto & kv : scale_params) {
                    snap_scale.emplace(kv.first, kv.second.grad);
                    snap_hits.emplace(kv.first, kv.second.expert_hits);
                }
                for (const auto & kv : input_scale_params) snap_in_scale.emplace(kv.first, kv.second.grad);
            }
            bool grp_ok = false;
            double grp_kl = 0.0;
            std::string terr;
            run_one_group(0, b_len, grp_ok, grp_kl, terr);
            if (!grp_ok && b_len > 1) {
                fprintf(stderr, "[amp-kl-polish] WARNING: student batch=%d failed (%s); restoring grads and falling back to student_batch=1\n",
                        b_len, terr.c_str());
                for (auto & kv : norm_params)        { auto it = snap_norm.find(kv.first);     kv.second.grad = (it != snap_norm.end())     ? std::move(it->second) : std::vector<float>(kv.second.grad.size(), 0.0f); }
                for (auto & kv : bias_params)        { auto it = snap_bias.find(kv.first);     kv.second.grad = (it != snap_bias.end())     ? std::move(it->second) : std::vector<float>(kv.second.grad.size(), 0.0f); }
                for (auto & kv : scale_params) {
                    auto it = snap_scale.find(kv.first);
                    kv.second.grad = (it != snap_scale.end()) ? std::move(it->second) : std::vector<float>(kv.second.grad.size(), 0.0f);
                    auto hit = snap_hits.find(kv.first);
                    kv.second.expert_hits = (hit != snap_hits.end()) ? std::move(hit->second) : std::vector<uint64_t>(kv.second.expert_hits.size(), 0u);
                }
                for (auto & kv : input_scale_params) { auto it = snap_in_scale.find(kv.first); kv.second.grad = (it != snap_in_scale.end()) ? std::move(it->second) : std::vector<float>(kv.second.grad.size(), 0.0f); }
                sum.token_rows_clipped = snap_clipped;
                s_student_batch = 1;
                grp_ok = true;
                grp_kl = 0.0;
                for (int32_t bi = 0; bi < b_len; ++bi) {
                    bool sub_ok = false;
                    double sub_kl = 0.0;
                    terr.clear();
                    run_one_group(bi, 1, sub_ok, sub_kl, terr);
                    if (!sub_ok) { grp_ok = false; break; }
                    grp_kl += sub_kl;
                }
            }
            finite_grad &= active_finite_grad;
            if (!grp_ok) {
                tape.detach_copy_free(sctx);
    llama_free(sctx); llama_model_free(smodel);
                sum.error_msg = "KL polish backward failed at step " + std::to_string(step) + ": " + terr;
                return sum;
            }
            step_kl += grp_kl;
            si += b_len;
        }
        if (step == 1) {
            if (!scales_requested_names.empty()) {
                sum.n_scales_requested = (uint32_t) scales_requested_names.size();
            }
            if (opts.strict_tape) {
                if (opts.polish_row_scales) {
                    for (const std::string & wn : scales_requested_names) {
                        if (scale_params.find(wn) == scale_params.end()) {
                            // Sparse routed MoE buckets (_exps_b*) may legitimately receive zero hits in step 1.
                            if (wn.find("_exps_b") != std::string::npos) {
                                continue;
                            }
                            if (wn == "output.weight") {
                                printf("[amp-kl-polish] NOTE: output.weight was eligible for row scales but received no gradient in step 1 (HiLo head or non-invertible post-chain); keeping output.weight frozen\n");
                                continue;
                            }
                            tape.detach_copy_free(sctx);
    llama_free(sctx); llama_model_free(smodel);
                            sum.error_msg = "KL polish requested row scales for '" + wn + "' but captured 0 gradients";
                            return sum;
                        }
                    }
                    if (sum.n_scales_requested > 0 && scale_params.empty()) {
                        tape.detach_copy_free(sctx);
    llama_free(sctx); llama_model_free(smodel);
                        sum.error_msg = "KL polish found eligible AmpInt+ tensors but captured 0 row-scale gradients";
                        return sum;
                    }
                }
                if (opts.polish_norms && sum.n_norms_requested > 0 && norm_params.empty()) {
                    tape.detach_copy_free(sctx);
    llama_free(sctx); llama_model_free(smodel);
                    sum.error_msg = "KL polish found eligible norm tensors but captured 0 norm gradients";
                    return sum;
                }
                if (opts.polish_biases && static_non_router_biases_eligible > 0 && bias_params.empty()) {
                    tape.detach_copy_free(sctx);
    llama_free(sctx); llama_model_free(smodel);
                    sum.error_msg = "KL polish found eligible differentiable bias tensors but captured 0 bias gradients";
                    return sum;
                }
            }
        }
        step_kl /= (double) sps;

        if (fd_mode) {
            sum.ok = run_fd_check(step_kl);
            if (!sum.ok && sum.error_msg.empty()) sum.error_msg = "FD evaluation failed or no matching parameter group";
            tape.clear_weight_cache();
            tape.detach_copy_free(sctx);
    llama_free(sctx);
            llama_model_free(smodel);
            sum.n_norms_captured = (uint32_t) norm_params.size();
            sum.n_scales_captured = (uint32_t) scale_params.size();
            sum.applied_alpha = 0;
            sum.val_loss_after = vm_before.loss;
            sum.val_kl_after = vm_before.kl;
            sum.val_kl_mass_after = vm_before.kl_mass;
            sum.val_trim1_kl_after = vm_before.trim1_kl;
            sum.val_flip_p90_after = vm_before.flip_p90_rate;
            sum.val_top1_agree_after = vm_before.top1_agree;
            sum.val_ear50_after = vm_before.ear50;
            sum.val_sampler_ear_after = vm_before.sampler_ear;
            sum.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return sum;
        }

        // Reuse the fresh GPU backward step_kl ONLY when every sequence stayed on the GPU fused logit kernel
        // (zero CPU grad_fn fallbacks), no deferred ckpt param was lazily restored mid-step, eval batching is single-seq
        // (so base and trial stay strictly paired on the same forward path), and batch_loss uses the same GPU softmax arithmetic.
        if (any_lazy_restored) {
            if (!push_params_to_live()) {
                tape.detach_copy_free(sctx); llama_free(sctx); llama_model_free(smodel);
                sum.error_msg = "failed restoring live scale headers after lazy checkpoint restore";
                return sum;
            }
            any_lazy_restored = false;
            step_kl = batch_loss(batch_start);
            if (step_kl < 0) {
                tape.detach_copy_free(sctx);
    llama_free(sctx);
                llama_model_free(smodel);
                sum.error_msg = "could not evaluate KL polish batch after lazy checkpoint restore";
                return sum;
            }
        } else if (s_eval_batch > 1 || s_student_batch > 1 || step_used_student_batch || step_used_copy_free || copy_free_effective ||
                   (cuda_targets && !(!any_cpu_grad_fallback && all_cuda_targets && batch_loss_gpu_ready(batch_start)))) {
            step_kl = batch_loss(batch_start);
            if (step_kl < 0) {
                tape.detach_copy_free(sctx);
    llama_free(sctx);
                llama_model_free(smodel);
                sum.error_msg = "could not evaluate KL polish batch before update";
                return sum;
            }
        }
        const double cos_f = 0.5 * (1.0 + std::cos(3.14159265358979323846 * (step - 1) / steps));
        const double warm = opts.warmup_steps ? std::min(1.0, (double) step / opts.warmup_steps) : 1.0;
        const double lr = warm * (0.1 + 0.9 * cos_f);
        ++moment_step;
        const float bc1 = 1.0f - std::pow(beta1, (float) moment_step);
        const float bc2 = 1.0f - std::pow(beta2, (float) moment_step);
        const double inv_toks = 1.0 / ((double) sps * seq_len);

        // Bound sum |g_i * update_i| per layer in optimizer coordinates. This is a first-order budget, not a bound on the rounded forward.
        std::map<int, double> predicted;
        auto propose = [&](auto & p, double rate, std::vector<float> & coord, const float * log_norm, const float * anchor,
                           const double * expert_rates = nullptr, size_t rows_per_expert = 0) {
            p.start = coord;
            double change = 0;
            for (size_t i = 0; i < coord.size(); ++i) {
                const double g = p.grad[i] * inv_toks * (log_norm ? log_norm[i] : 1.0);
                const double offset = anchor ? (double) coord[i] - anchor[i] : coord[i];
                const double anchored = g + opts.l2_anchor * offset;
                if (!std::isfinite(anchored)) {
                    finite_grad = false;
                    break;
                }
                const float ga = (float) std::clamp(anchored, -1.0, 1.0);
                p.m[i] = beta1 * p.m[i] + (1 - beta1) * ga;
                p.v[i] = beta2 * p.v[i] + (1 - beta2) * ga * ga;
                const double adam = (p.m[i] / bc1) / (std::sqrt(p.v[i] / bc2) + eps_adam);
                const double eff_rate = (expert_rates && rows_per_expert > 0) ? expert_rates[i / rows_per_expert] : rate;
                const double update = -lr * eff_rate * std::clamp(adam, -1.0, 1.0);
                // Reuse the gradient buffer for the proposal until the next backward.
                p.grad[i] = (float) update;
                change += std::abs(g * update);
            }
            predicted[parse_blk_idx(p.name)] += change;
        };
        for (auto & kv : norm_params) {
            auto & p = kv.second;
            if (norm_mult_mode) propose(p, opts.lr_norms, p.delta, p.w.data(), nullptr);
            else propose(p, opts.lr_norms, p.w, nullptr, p.w0.data());
        }
        for (auto & kv : bias_params) propose(kv.second, opts.lr_norms, kv.second.w, nullptr, kv.second.w0.data());
        const double eff_lr_moe = (opts.lr_scales_moe > 0.0) ? opts.lr_scales_moe : opts.lr_scales;
        const AmpPolishMoeLrConfig moe_lr_cfg = { opts.moe_lr_mult, opts.moe_lr_hit_norm, opts.moe_lr_max_mult };
        const bool moe_boost_active = moe_lr_cfg.hit_norm || (moe_lr_cfg.mult != 1.0);
        const uint64_t step_total_toks = (uint64_t) std::max<int64_t>(1, (int64_t) sps * (int64_t) seq_len);
        std::vector<double> moe_expert_rates;
        for (auto & kv : scale_params) {
            auto & sp = kv.second;
            const bool is_moe_tensor = moe_boost_active
                ? ((sp.E > 1) || amp_polish_is_moe_tensor_name(sp.name))
                : (sp.E > 1);
            const double rate = is_moe_tensor ? eff_lr_moe : opts.lr_scales;
            const int blk = parse_blk_idx(sp.name);
            const double pred_before = predicted[blk];
            if (is_moe_tensor && moe_boost_active && sp.M > 0 && sp.E > 0) {
                moe_expert_rates.resize((size_t) sp.E);
                for (int64_t e = 0; e < sp.E; ++e) {
                    const uint64_t h_e = ((size_t) e < sp.expert_hits.size()) ? sp.expert_hits[(size_t) e] : 0u;
                    moe_expert_rates[(size_t) e] = rate * amp_polish_moe_expert_lr_mult(h_e, step_total_toks, moe_lr_cfg);
                }
                propose(sp, rate, sp.delta, nullptr, nullptr, moe_expert_rates.data(), (size_t) sp.M);
            } else {
                propose(sp, rate, sp.delta, nullptr, nullptr);
            }
            const double t_change = predicted[blk] - pred_before;

            // Per-tensor FP16 ULP-aware boost computed at trust=1.0 BEFORE layer-budget scaling.
            // FP32 scale tensors (hdr_kind == 5) and invalid layouts are never boosted.
            // Re-adds (t_boost - 1.0) * t_change to predicted[blk] so amp_polish_layer_fractions enforces the budget.
            if (finite_grad && sp.layout.valid && sp.layout.hdr_kind != 5 && !sp.d0_u16.empty()) {
                std::vector<double> row_steps, row_ulps;
                row_steps.reserve((size_t) sp.tot_rows);
                row_ulps.reserve((size_t) sp.tot_rows);
                for (int64_t r = 0; r < sp.tot_rows; ++r) {
                    const float d_start = (r < (int64_t) sp.start.size()) ? sp.start[(size_t) r] : 0.0f;
                    const float g_r     = (r < (int64_t) sp.grad.size())  ? sp.grad[(size_t) r]  : 0.0f;
                    if (g_r == 0.0f || !std::isfinite(g_r)) continue;
                    if ((d_start >= max_delta_clamp - 1e-6f && g_r > 0.0f) ||
                        (d_start <= -max_delta_clamp + 1e-6f && g_r < 0.0f)) continue;
                    const int64_t g  = r / 16;
                    const int64_t ri = r & 15;
                    const float mul0 = std::exp(std::clamp(d_start, -max_delta_clamp, max_delta_clamp));
                    double min_ulp = 0.0;
                    if (sp.layout.hdr_kind == 4) {
                        const size_t seg_u16 = (size_t) (16 * sp.layout.n_sp);
                        const uint16_t * d0 = sp.d0_u16.data() + (size_t) g * seg_u16 + (size_t) (ri * sp.layout.n_sp);
                        for (int64_t s = 0; s < sp.layout.n_sp; ++s) {
                            const double u = amp_fp16_rel_ulp(scale_fp16_u16(d0[(size_t) s], mul0));
                            if (u > 0.0 && (min_ulp == 0.0 || u < min_ulp)) min_ulp = u;
                        }
                    } else {
                        for (int64_t s = 0; s < sp.layout.n_sp; ++s) {
                            const size_t idx_s = (size_t) ((g * sp.layout.n_sp + s) * 16 + ri);
                            const double u = amp_fp16_rel_ulp(scale_fp16_u16(sp.d0_u16[idx_s], mul0));
                            if (u > 0.0 && (min_ulp == 0.0 || u < min_ulp)) min_ulp = u;
                        }
                    }
                    if (min_ulp > 0.0) {
                        row_steps.push_back(std::fabs((double) g_r));
                        row_ulps.push_back(min_ulp);
                    }
                }
                if (!row_steps.empty()) {
                    std::vector<double> tmp_s = row_steps;
                    const size_t mid = (tmp_s.size() - 1u) / 2u;
                    std::nth_element(tmp_s.begin(), tmp_s.begin() + (ptrdiff_t) mid, tmp_s.end());
                    const double med_step = tmp_s[mid];
                    const double clamp_cap = (med_step > 0.0) ? std::max(1.0, (0.25 * (double) max_delta_clamp) / med_step) : 1.0;
                    const double cap_mult  = std::min(64.0, clamp_cap);
                    const double t_boost   = amp_polish_ulp_step_multiplier(row_steps, row_ulps, cap_mult);
                    if (t_boost > 1.0) {
                        const float bf = (float) t_boost;
                        for (float & gv : sp.grad) gv *= bf;
                        predicted[blk] = pred_before + t_boost * t_change;
                        if (step == 1 && opts.verbose) {
                            printf("[amp-kl-polish] step=%d tensor=%s ulp-aware boost=%.3fx (active_rows=%zu)\n",
                                   step, sp.name.c_str(), t_boost, row_steps.size());
                        }
                    }
                }
            }
        }
        if (opts.polish_input_scales) {
            for (auto & kv : input_scale_params) {
                auto & st = kv.second;
                auto & s0 = input_scale_start[kv.first];
                auto & sd = input_scale_step_dir[kv.first];
                s0 = st.delta;
                sd.assign((size_t) st.K, 0.0f);
                const std::vector<float> old_delta = st.delta;
                for (float & gv : st.grad) gv *= (float) inv_toks;
                amp_polish_input_scale_adam_step(
                    st, opts.lr_input_scales * lr, opts.l2_anchor, max_in_delta_clamp, moment_step);
                double change = 0.0;
                for (int64_t c = 0; c < st.K; ++c) {
                    const size_t i = (size_t) c;
                    sd[i] = st.delta[i] - old_delta[i];
                    change += std::fabs((double) st.grad[i] * (double) sd[i]);
                }
                st.delta = old_delta;
                predicted[parse_blk_idx(st.name)] += change;
            }
        }
        {
            std::vector<double> fractions;
            for (const auto & kv : predicted) fractions.push_back(kv.second);
            amp_polish_layer_fractions(fractions, amp_polish_budget_loss(loss_history, step_kl));
            size_t i = 0;
            for (auto & kv : predicted) kv.second = fractions[i++];
        }

        auto trial_apply_cpu = [&](double alpha) {
            auto apply = [&](auto & p, std::vector<float> & coord, bool bounded) {
                const double scale = alpha * predicted.at(parse_blk_idx(p.name));
                for (size_t i = 0; i < coord.size(); ++i) {
                    const float u = scale == 0 ? p.start[i] : (float) (p.start[i] + scale * p.grad[i]);
                    coord[i] = bounded ? std::clamp(u, -max_delta_clamp, max_delta_clamp) : u;
                }
            };
            for (auto & kv : norm_params) {
                auto & p = kv.second;
                apply(p, norm_mult_mode ? p.delta : p.w, norm_mult_mode);
                if (norm_mult_mode) {
                    for (size_t i = 0; i < p.w.size(); ++i) p.w[i] = p.w0[i] * std::exp(p.delta[i]);
                }
            }
            for (auto & kv : bias_params) apply(kv.second, kv.second.w, false);
            for (auto & kv : scale_params) apply(kv.second, kv.second.delta, true);
            if (opts.polish_input_scales) {
                for (auto & kv : input_scale_params) {
                    auto & st = kv.second;
                    const auto & s0 = input_scale_start[kv.first];
                    const auto & sd = input_scale_step_dir[kv.first];
                    const double scale = alpha * predicted.at(parse_blk_idx(st.name));
                    for (int64_t c = 0; c < st.K; ++c) {
                        const size_t i = (size_t) c;
                        const float u = scale == 0.0 ? s0[i] : (float) (s0[i] + scale * sd[i]);
                        st.delta[i] = std::clamp(u, -max_in_delta_clamp, max_in_delta_clamp);
                    }
                }
            }
        };
        auto trial_push_live = [&]() -> bool {
            if (opts.polish_input_scales) {
                for (auto & kv : input_scale_params) {
                    push_input_scale_live(kv.first, kv.second);
                }
            }
            return push_params_to_live();
        };
        auto trial = [&](double alpha) -> bool {
            trial_apply_cpu(alpha);
            return trial_push_live();
        };
        auto compute_trial_hash = [&]() -> AmpTrialParamHash {
            AmpTrialHashBuilder hb;
            for (const auto & sn : sorted_scale_names) {
                const auto & sp = scale_params.at(sn);
                if (!sp.layout.valid || (sp.d0_u16.empty() && sp.d0_f32_bits.empty())) continue;
                hb.feed_string_tag(sn);
                hb.feed_u32((uint32_t) sp.layout.hdr_kind);
                hb.feed_u64((uint64_t) sp.layout.n_slabs);
                hb.feed_u64((uint64_t) sp.layout.n_sp);
                if (sp.layout.hdr_kind == 5) {
                    const size_t n = (size_t) (sp.layout.n_slabs * 16);
                    trial_u32_scratch.resize(n);
                    for (int64_t r = 0; r < sp.tot_rows; ++r) {
                        const float dr = (r < (int64_t) sp.delta.size()) ? sp.delta[(size_t) r] : 0.0f;
                        const float mul = std::exp(std::clamp(dr, -max_delta_clamp, max_delta_clamp));
                        trial_u32_scratch[(size_t) r] = scale_fp32_bits(sp.d0_f32_bits[(size_t) r], mul);
                    }
                    hb.feed_u32_slice(trial_u32_scratch.data(), (size_t) sp.tot_rows);
                } else if (sp.layout.hdr_kind == 4) {
                    const size_t seg_u16 = (size_t) (16 * sp.layout.n_sp);
                    const size_t total = (size_t) sp.layout.n_slabs * seg_u16;
                    trial_u16_scratch.resize(total);
                    for (int64_t g = 0; g < sp.layout.n_slabs; ++g) {
                        const size_t base = (size_t) g * seg_u16;
                        for (int r = 0; r < 16; ++r) {
                            const int64_t row = g * 16 + r;
                            const float dr = (row < (int64_t) sp.delta.size()) ? sp.delta[(size_t) row] : 0.0f;
                            const float mul = std::exp(std::clamp(dr, -max_delta_clamp, max_delta_clamp));
                            for (int64_t s = 0; s < sp.layout.n_sp; ++s) {
                                const size_t idx = base + (size_t) (r * sp.layout.n_sp + s);
                                trial_u16_scratch[idx] = scale_fp16_u16(sp.d0_u16[idx], mul);
                            }
                        }
                    }
                    hb.feed_u16_slice(trial_u16_scratch.data(), total);
                } else {
                    const size_t total = (size_t) (sp.layout.n_slabs * sp.layout.n_sp * 16);
                    trial_u16_scratch.resize(total);
                    for (int64_t g = 0; g < sp.layout.n_slabs; ++g) {
                        for (int64_t s = 0; s < sp.layout.n_sp; ++s) {
                            const size_t base = (size_t) ((g * sp.layout.n_sp + s) * 16);
                            for (int r = 0; r < 16; ++r) {
                                const int64_t row = g * 16 + r;
                                const float dr = (row < (int64_t) sp.delta.size()) ? sp.delta[(size_t) row] : 0.0f;
                                const float mul = std::exp(std::clamp(dr, -max_delta_clamp, max_delta_clamp));
                                trial_u16_scratch[base + (size_t) r] = scale_fp16_u16(sp.d0_u16[base + (size_t) r], mul);
                            }
                        }
                    }
                    hb.feed_u16_slice(trial_u16_scratch.data(), total);
                }
            }
            for (const auto & nn : sorted_norm_names) {
                const auto & np = norm_params.at(nn);
                hb.feed_string_tag(nn);
                hb.feed_u32((uint32_t) np.dtype);
                encode_norm_f32_to_type(np.w.data(), np.K, np.dtype, trial_hash_scratch);
                hb.feed_u64((uint64_t) trial_hash_scratch.size());
                hb.feed_bytes(trial_hash_scratch.data(), trial_hash_scratch.size());
            }
            for (const auto & bn : sorted_bias_names) {
                const auto & bp = bias_params.at(bn);
                hb.feed_string_tag(bn);
                hb.feed_u32((uint32_t) bp.dtype);
                encode_norm_f32_to_type(bp.w.data(), bp.K, bp.dtype, trial_hash_scratch);
                hb.feed_u64((uint64_t) trial_hash_scratch.size());
                hb.feed_bytes(trial_hash_scratch.data(), trial_hash_scratch.size());
            }
            if (opts.polish_input_scales) {
                for (const auto & in : sorted_in_scale_names) {
                    const auto & st = input_scale_params.at(in);
                    hb.feed_string_tag(in);
                    trial_f32_scratch.resize((size_t) st.K);
                    for (int64_t c = 0; c < st.K; ++c) {
                        trial_f32_scratch[(size_t) c] = std::clamp(st.delta[(size_t) c], -max_in_delta_clamp, max_in_delta_clamp);
                    }
                    hb.feed_f32_bits_slice(trial_f32_scratch.data(), (size_t) st.K);
                }
            }
            return hb.finish();
        };
        auto reset_moments = [&]() {
            moment_step = 0;
            auto reset = [](auto & params) {
                for (auto & kv : params) {
                    auto & p = kv.second;
                    std::fill(p.m.begin(), p.m.end(), 0);
                    std::fill(p.v.begin(), p.v.end(), 0);
                }
            };
            reset(norm_params);
            reset(bias_params);
            reset(scale_params);
            for (auto & kv : input_scale_params) {
                std::fill(kv.second.m.begin(), kv.second.m.end(), 0.0f);
                std::fill(kv.second.v.begin(), kv.second.v.end(), 0.0f);
            }
        };

        if (sorted_scale_names.size() != scale_params.size()) {
            sorted_scale_names.clear();
            sorted_scale_names.reserve(scale_params.size());
            for (const auto & kv : scale_params) sorted_scale_names.push_back(kv.first);
            std::sort(sorted_scale_names.begin(), sorted_scale_names.end());
        }
        if (sorted_norm_names.size() != norm_params.size()) {
            sorted_norm_names.clear();
            sorted_norm_names.reserve(norm_params.size());
            for (const auto & kv : norm_params) sorted_norm_names.push_back(kv.first);
            std::sort(sorted_norm_names.begin(), sorted_norm_names.end());
        }
        if (sorted_bias_names.size() != bias_params.size()) {
            sorted_bias_names.clear();
            sorted_bias_names.reserve(bias_params.size());
            for (const auto & kv : bias_params) sorted_bias_names.push_back(kv.first);
            std::sort(sorted_bias_names.begin(), sorted_bias_names.end());
        }
        if (sorted_in_scale_names.size() != input_scale_params.size()) {
            sorted_in_scale_names.clear();
            sorted_in_scale_names.reserve(input_scale_params.size());
            for (const auto & kv : input_scale_params) sorted_in_scale_names.push_back(kv.first);
            std::sort(sorted_in_scale_names.begin(), sorted_in_scale_names.end());
        }
        // Always detect encoded-byte no-ops identically in BOTH TRIAL_REUSE=0 and TRIAL_REUSE=1 modes so the
        // kill switch controls ONLY cached-loss reuse of repeated non-base trials and guarantees identical trajectories.
        double accepted = 0;
        int32_t total_trials = 0;
        int32_t skipped_zero_flip = 0;
        int32_t reused_repeat = 0;
        const bool check_encoded_noop = trial_reuse_on || opts.skip_zero_flip_trials;
        AmpTrialParamHash base_hash{};
        if (check_encoded_noop && finite_grad) {
            trial_apply_cpu(0);
            base_hash = compute_trial_hash();
            if (trial_reuse_on) {
                trial_cache.reset(base_hash, step_kl);
            }
        }
        const uint64_t prev_base_hits = trial_cache.base_hits();
        const uint64_t prev_rep_hits  = trial_cache.hits();
        const uint64_t prev_misses    = trial_cache.misses();
        for (double alpha = trust.trust; finite_grad && alpha >= trust.trust / 16; alpha *= .5) {
            ++total_trials;
            double after = -1.0;
            trial_apply_cpu(alpha);
            if (check_encoded_noop) {
                const AmpTrialParamHash th = compute_trial_hash();
                if (th == base_hash) {
                    ++skipped_zero_flip;
                    ++total_trial_base_hits;
                    if (opts.verbose) printf("[amp-kl-polish] step=%d trial=%.5g reused base (0 header/param flips)\n", step, alpha);
                    continue;
                }
                if (trial_reuse_on) {
                    bool is_base = false;
                    if (trial_cache.lookup(th, after, is_base)) {
                        ++reused_repeat;
                        if (opts.verbose) printf("[amp-kl-polish] step=%d trial=%.5g reused cached loss=%.8g\n", step, alpha, after);
                        if (after >= 0 && after < step_kl) {
                            if (!trial_push_live()) {
                                tape.detach_copy_free(sctx); llama_free(sctx); llama_model_free(smodel);
                                sum.error_msg = "failed patching live scale headers for cached accepted trial";
                                return sum;
                            }
                            accepted = alpha;
                            break;
                        }
                        continue;
                    }
                    if (!trial_push_live()) {
                        tape.detach_copy_free(sctx); llama_free(sctx); llama_model_free(smodel);
                        sum.error_msg = "failed patching live scale headers during KL polish trial";
                        return sum;
                    }
                    after = batch_loss(batch_start);
                    trial_cache.store(th, after);
                } else {
                    if (!trial_push_live()) {
                        tape.detach_copy_free(sctx); llama_free(sctx); llama_model_free(smodel);
                        sum.error_msg = "failed patching live scale headers during KL polish trial";
                        return sum;
                    }
                    after = batch_loss(batch_start);
                }
            } else {
                if (!trial_push_live()) {
                    tape.detach_copy_free(sctx); llama_free(sctx); llama_model_free(smodel);
                    sum.error_msg = "failed patching live scale headers during KL polish trial";
                    return sum;
                }
                after = batch_loss(batch_start);
            }
            if (opts.verbose) printf("[amp-kl-polish] step=%d trial=%.5g loss=%.8g -> %.8g\n", step, alpha, step_kl, after);
            if (after >= 0 && after < step_kl) {
                accepted = alpha;
                break;
            }
        }
        if (trial_reuse_on) {
            total_trial_base_hits   += (trial_cache.base_hits() - prev_base_hits);
            total_trial_repeat_hits += (trial_cache.hits() - prev_rep_hits);
            total_trial_evals       += (trial_cache.misses() - prev_misses);
        } else {
            total_trial_evals       += (uint64_t) std::max(0, total_trials - skipped_zero_flip);
        }
        if ((skipped_zero_flip > 0 || reused_repeat > 0) && (step == 1 || opts.verbose)) {
            printf("[amp-kl-polish] step=%d skipped %d zero-flip + reused %d repeat of %d line-search trial(s)\n",
                   step, skipped_zero_flip, reused_repeat, total_trials);
        }
        const bool all_trials_skipped = (finite_grad && total_trials > 0 && skipped_zero_flip == total_trials);
        if (accepted > 0) {
            consec_train_rejects = 0;
            ++sum.steps_accepted;
        } else if (all_trials_skipped) {
            // No forward evaluation ran; restore p.start without shrinking trust or resetting moments.
            if (!trial(0)) {
                tape.detach_copy_free(sctx); llama_free(sctx); llama_model_free(smodel);
                sum.error_msg = "failed restoring live scale headers after skipped trials";
                return sum;
            }
        } else {
            ++sum.steps_rejected;
            ++consec_train_rejects;
            if (!trial(0)) {
                tape.detach_copy_free(sctx); llama_free(sctx); llama_model_free(smodel);
                sum.error_msg = "failed restoring live scale headers after rejected step";
                return sum;
            }
            if (!finite_grad || consec_train_rejects >= 3) {
                reset_moments();
                consec_train_rejects = 0;
            }
        }
        auto count_scale_flips = [&](uint64_t & flipped_out, uint64_t & total_out) {
            flipped_out = 0;
            total_out   = 0;
            for (const auto & kv : scale_params) {
                const auto & sp = kv.second;
                if (!sp.layout.valid || (sp.d0_u16.empty() && sp.d0_f32_bits.empty())) continue;
                total_out += (uint64_t) sp.tot_rows;
                for (int64_t r = 0; r < sp.tot_rows; ++r) {
                    const float dr  = (r < (int64_t) sp.delta.size()) ? sp.delta[(size_t) r] : 0.0f;
                    const float mul = std::exp(std::clamp(dr, -max_delta_clamp, max_delta_clamp));
                    bool changed = false;
                    const int64_t g = r / 16;
                    const int64_t ri = r & 15;
                    if (sp.layout.hdr_kind == 5) {
                        changed = (scale_fp32_bits(sp.d0_f32_bits[(size_t) r], mul) != sp.d0_f32_bits[(size_t) r]);
                    } else if (sp.layout.hdr_kind == 4) {
                        const size_t seg_u16 = (size_t) (16 * sp.layout.n_sp);
                        const uint16_t * d0 = sp.d0_u16.data() + (size_t) g * seg_u16 + (size_t) (ri * sp.layout.n_sp);
                        for (int64_t s = 0; s < sp.layout.n_sp; ++s) {
                            if (scale_fp16_u16(d0[(size_t) s], mul) != d0[(size_t) s]) { changed = true; break; }
                        }
                    } else {
                        for (int64_t s = 0; s < sp.layout.n_sp; ++s) {
                            const size_t idx_s = (size_t) ((g * sp.layout.n_sp + s) * 16 + ri);
                            if (scale_fp16_u16(sp.d0_u16[idx_s], mul) != sp.d0_u16[idx_s]) { changed = true; break; }
                        }
                    }
                    if (changed) ++flipped_out;
                }
            }
        };
        uint64_t scales_flipped = 0, scales_total = 0;
        count_scale_flips(scales_flipped, scales_total);
        const double flip_pct = (scales_total > 0) ? (100.0 * (double) scales_flipped / (double) scales_total) : 0.0;
        if (step == 1 && scales_total > 0) {
            printf("[amp-kl-polish] Step 1 scale-flip check: scales_flipped=%llu/%llu (%.2f%%)\n",
                   (unsigned long long) scales_flipped, (unsigned long long) scales_total, flip_pct);
            if (flip_pct < 1.0) {
                fprintf(stderr, "[amp-kl-polish] WARNING: step 1 flipped only %llu/%llu (%.2f%% < 1%%) trainable row scales in stored FP16/FP32 representation - LR/trust may be below rounding threshold!\n",
                        (unsigned long long) scales_flipped, (unsigned long long) scales_total, flip_pct);
            }
        } else if (opts.verbose && scales_total > 0) {
            printf("[amp-kl-polish] step=%d scales_flipped=%llu/%llu (%.2f%%)\n",
                   step, (unsigned long long) scales_flipped, (unsigned long long) scales_total, flip_pct);
        }
        if (!all_trials_skipped) {
            trust.on_train_step(accepted);
        }
        const int32_t val_ev = std::max<int32_t>(1, opts.val_every);
        const bool do_val = step == 1 || (step % val_ev == 0) || (step == steps);
        if (do_val) {
            const ValMetrics vm = eval_val_metrics();
            const ValMetrics cvm = coding_guard_active ? eval_coding_guard_metrics() : ValMetrics{};
            const bool evals_ok = vm.ok && (!coding_guard_active || cvm.ok);
            const AmpPolishDualGateResult gate = evals_ok
                ? amp_polish_eval_dual_slice_gate(make_dual_snap(vm, cvm), base_dual_snap, dual_guard_cfg)
                : AmpPolishDualGateResult{ false, false, false, false, false };
            const AmpPairedValDecision pv = amp_polish_paired_val_compare(
                vm.seq_losses, best_vm.seq_losses, opts.val_reject_se, vm.seq_n_pos, best_vm.seq_n_pos);
            const bool val_accept = evals_ok && gate.ok && vm.loss < best_vm.loss;
            const bool val_reject = !evals_ok || !gate.ok || (!val_accept && (pv.n_pairs >= 2 ? pv.reject : (vm.loss > best_vm.loss)));
            std::string val_tag_str;
            char val_tag_buf[64];
            if (val_accept) {
                consec_val_rejects = 0;
                consec_val_no_improve = 0;
                const double old_cap = trust.trust_cap;
                trust.on_validation_accept();
                if (trust.trust_cap > old_cap) {
                    std::snprintf(val_tag_buf, sizeof(val_tag_buf), " [TRUST-CAP %.4g->%.4g]", old_cap, trust.trust_cap);
                    val_tag_str = val_tag_buf;
                }
                best_vm = vm;
                if (coding_guard_active) best_cvm = cvm;
                best_step = step;
                for (auto & kv : norm_params) {
                    kv.second.best_w = kv.second.w;
                    kv.second.best_delta = kv.second.delta;
                }
                for (auto & kv : bias_params)  kv.second.best_w     = kv.second.w;
                for (auto & kv : scale_params) kv.second.best_delta = kv.second.delta;
                for (auto & kv : input_scale_params) kv.second.best_delta = kv.second.delta;
                save_polish_ckpt(step);
            } else if (val_reject) {
                ++consec_val_no_improve;
                for (auto & kv : norm_params) {
                    kv.second.w = kv.second.best_w;
                    kv.second.delta = kv.second.best_delta;
                }
                for (auto & kv : bias_params) kv.second.w = kv.second.best_w;
                for (auto & kv : scale_params) kv.second.delta = kv.second.best_delta;
                for (auto & kv : input_scale_params) {
                    kv.second.delta = kv.second.best_delta;
                    push_input_scale_live(kv.first, kv.second);
                }
                if (!push_params_to_live()) {
                    tape.detach_copy_free(sctx); llama_free(sctx); llama_model_free(smodel);
                    sum.error_msg = "failed restoring live scale headers after validation reject";
                    return sum;
                }
                ++consec_val_rejects;
                static const bool plateau_stop_on = [] {
                    const char * e = std::getenv("AMP_POLISH_PLATEAU_STOP");
                    return e && e[0] == '1'; // opt-in so default 3-reject moment reset stays reachable
                }();
                if (!evals_ok || consec_val_rejects >= 3) {
                    reset_moments();
                    consec_val_rejects = 0;
                }
                trust.on_validation_reject();
                printf("[amp-kl-polish] restored best validation checkpoint, trust=%.5g trust_cap=%.5g (consec_val_rejects=%d, d=%.6f se=%.6f n=%d)\n",
                       trust.trust, trust.trust_cap, consec_val_rejects, pv.mean_diff, pv.paired_se, pv.n_pairs);
                save_polish_ckpt(step);
                if (evals_ok && !gate.ok) val_tag_str = gate.reject_tag();
                if (plateau_stop_on && evals_ok && steps >= 16 && consec_val_rejects >= 2) {
                    printf("[amp-kl-polish] plateau early-stop at step %d after %d consecutive rejected validations\n",
                           step, consec_val_rejects);
                    break;
                }
            } else if (vm.loss >= best_vm.loss) {
                ++consec_val_no_improve;
                trust.consec_val_accepts = 0;
                const double z_se = (pv.paired_se > 0.0) ? (pv.mean_diff / pv.paired_se) : 0.0;
                std::snprintf(val_tag_buf, sizeof(val_tag_buf), " [NOISE-BAND +%.2fSE]", z_se);
                val_tag_str = val_tag_buf;
            }
            const double red_pct = (vm_before.loss > 1e-12) ? (100.0 * (vm_before.loss - best_vm.loss) / vm_before.loss) : 0.0;
            char p90_buf[32], cp90_buf[32];
            if (coding_guard_active) {
                printf("[amp-kl-polish] Step %2d/%2d | train_loss=%.6f | val_loss=%.6f (best=%.6f, %.1f%%) | val_KL256+tail=%.6f | KL_mass=%.6f | top1=%.2f%% | trim1=%.6f | flip_p90=%s (%llu/%llu) | coding_KL=%.6f coding_flip90=%s | EAR@50=%.2f%% | sampEAR=%.2f%% | scales_flipped=%llu/%llu (%.2f%%)%s\n",
                       step, steps, step_kl, vm.loss, best_vm.loss, red_pct,
                       vm.kl, vm.kl_mass, 100.0 * vm.top1_agree, vm.trim1_kl,
                       fmt_p90(vm.flip_p90_rate, vm.n_p90, p90_buf, sizeof(p90_buf)),
                       (unsigned long long) vm.flips_p90, (unsigned long long) vm.n_p90,
                       cvm.kl, fmt_p90(cvm.flip_p90_rate, cvm.n_p90, cp90_buf, sizeof(cp90_buf)),
                       100.0 * vm.ear50, 100.0 * vm.sampler_ear,
                       (unsigned long long) scales_flipped, (unsigned long long) scales_total, flip_pct,
                       val_tag_str.c_str());
            } else {
                printf("[amp-kl-polish] Step %2d/%2d | train_loss=%.6f | val_loss=%.6f (best=%.6f, %.1f%%) | val_KL256+tail=%.6f | KL_mass=%.6f | top1=%.2f%% | trim1=%.6f | flip_p90=%s | EAR@50=%.2f%% | sampEAR=%.2f%% | scales_flipped=%llu/%llu (%.2f%%)%s\n",
                       step, steps, step_kl, vm.loss, best_vm.loss, red_pct,
                       vm.kl, vm.kl_mass, 100.0 * vm.top1_agree, vm.trim1_kl,
                       fmt_p90(vm.flip_p90_rate, vm.n_p90, p90_buf, sizeof(p90_buf)),
                       100.0 * vm.ear50, 100.0 * vm.sampler_ear,
                       (unsigned long long) scales_flipped, (unsigned long long) scales_total, flip_pct,
                       val_tag_str.c_str());
            }
            fflush(stdout);
            if (opts.early_stop_patience > 0 && consec_val_no_improve >= opts.early_stop_patience && step < steps) {
                if (!val_reject) {
                    for (auto & kv : norm_params) {
                        kv.second.w = kv.second.best_w;
                        kv.second.delta = kv.second.best_delta;
                    }
                    for (auto & kv : bias_params) kv.second.w = kv.second.best_w;
                    for (auto & kv : scale_params) kv.second.delta = kv.second.best_delta;
                    for (auto & kv : input_scale_params) {
                        kv.second.delta = kv.second.best_delta;
                        push_input_scale_live(kv.first, kv.second);
                    }
                    push_params_to_live();
                }
                sum.early_stopped = true;
                printf("[amp-kl-polish] Early stop at step %d/%d after %d consecutive non-improving validations (best_step=%d, best_loss=%.6f, best_kl=%.6f, best_flip_p90=%s)\n",
                       step, steps, consec_val_no_improve, best_step, best_vm.loss, best_vm.kl,
                       fmt_p90(best_vm.flip_p90_rate, best_vm.n_p90, p90_buf, sizeof(p90_buf)));
                fflush(stdout);
                break;
            }
        }
        if (opts.progress_cb) {
            opts.progress_cb("kl-polish", (double) step / (double) steps,
                             "step " + std::to_string(step) + "/" + std::to_string(steps) +
                             " best_loss=" + std::to_string(best_vm.loss));
        }
    }

    printf("[amp-kl-polish] accepted=%u rejected=%u clipped_token_rows=%llu trial_evals=%llu trial_base_hits=%llu trial_repeat_hits=%llu\n",
           sum.steps_accepted, sum.steps_rejected, (unsigned long long) sum.token_rows_clipped,
           (unsigned long long) total_trial_evals, (unsigned long long) total_trial_base_hits, (unsigned long long) total_trial_repeat_hits);
    auto blended_weight = [](const NormParamState & p, size_t i, float alpha) {
        if (alpha == 1) return p.best_w[i];
        if (!p.best_delta.empty()) return p.w0[i] * std::exp(alpha * p.best_delta[i]);
        return p.w0[i] + alpha * (p.best_w[i] - p.w0[i]);
    };
    double chosen_alpha = 1.0;
    bool guard_passed = true;
    const bool final_kl_ok = amp_polish_eval_dual_slice_gate(
        make_dual_snap(best_vm, best_cvm), base_dual_snap, dual_guard_cfg).ok;
    if (!guard_seqs.empty() && best_vm.loss < vm_before.loss - 1e-6 && final_kl_ok) {
        // Post-FP16-rounding TRUE full-vocab general-domain guard with alpha-blend sweep {1.0, 0.75, 0.5}
        auto eval_alpha_after_fp16 = [&](double alpha) -> double {
            const float af = (float) alpha;
            for (auto & kv : norm_params) {
                auto & np = kv.second;
                for (int64_t i = 0; i < np.K; ++i) np.w[(size_t) i] = blended_weight(np, (size_t) i, af);
            }
            for (auto & kv : bias_params) {
                auto & bp = kv.second;
                for (int64_t i = 0; i < bp.K; ++i) bp.w[(size_t) i] = blended_weight(bp, (size_t) i, af);
            }
            for (auto & kv : scale_params) {
                auto & sp = kv.second;
                for (int64_t r = 0; r < sp.tot_rows; ++r) sp.delta[(size_t) r] = af * sp.best_delta[(size_t) r];
            }
            for (auto & kv : input_scale_params) {
                auto & st = kv.second;
                for (int64_t c = 0; c < st.K; ++c) st.delta[(size_t) c] = af * st.best_delta[(size_t) c];
                push_input_scale_live(kv.first, st);
            }
            if (!push_params_to_live()) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            const ValMetrics candidate = eval_val_metrics();
            const ValMetrics c_cand = coding_guard_active ? eval_coding_guard_metrics() : ValMetrics{};
            if (!candidate.ok || (coding_guard_active && !c_cand.ok) || !(candidate.loss < vm_before.loss - 1e-6) ||
                !amp_polish_eval_dual_slice_gate(make_dual_snap(candidate, c_cand), base_dual_snap, dual_guard_cfg).ok) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            best_vm = candidate;
            if (coding_guard_active) best_cvm = c_cand;
            return eval_guard_full_vocab_kl();
        };
        const AmpGuardSelectResult gsel = amp_polish_select_guarded_alpha(
            guard_kl_before, opts.guard_max_regress_pct, eval_alpha_after_fp16);
        sum.guard_checked     = true;
        sum.guard_rolled_back = gsel.rolled_back;
        sum.guard_kl_after    = gsel.guard_kl;
        sum.applied_alpha     = gsel.best_alpha;
        chosen_alpha          = gsel.best_alpha;
        guard_passed          = gsel.accepted;
        if (gsel.accepted) {
            printf("[amp-kl-polish] General-domain TRUE full-vocab guard PASS at alpha=%.2f: %.6f -> %.6f\n",
                   gsel.best_alpha, guard_kl_before, gsel.guard_kl);
        } else {
            printf("[amp-kl-polish] General-domain TRUE full-vocab guard ROLLBACK (exceeded +%.2f%% at all alphas): preserving pre-polish GGUF untouched\n",
                   opts.guard_max_regress_pct);
        }
    }

    tape.clear_weight_cache();
    tape.detach_copy_free(sctx);
    llama_free(sctx);
    llama_model_free(smodel);

    sum.n_norms_captured        = (uint32_t) norm_params.size();
    sum.n_biases_captured       = (uint32_t) bias_params.size();
    sum.n_scales_captured       = (uint32_t) scale_params.size();
    sum.n_input_scales_captured = (uint32_t) input_scale_params.size();
    if (opts.polish_input_scales && !opts.input_scales_out_path.empty() && !input_scale_params.empty()) {
        std::vector<AmpInputScaleState> sorted_in;
        sorted_in.reserve(input_scale_params.size());
        for (const auto & kv : input_scale_params) sorted_in.push_back(kv.second);
        std::sort(sorted_in.begin(), sorted_in.end(),
                  [](const AmpInputScaleState & a, const AmpInputScaleState & b) { return a.name < b.name; });
        std::string ierr;
        if (amp_polish_save_input_scales_json(opts.input_scales_out_path, sorted_in, max_in_delta_clamp, &ierr)) {
            sum.n_input_scales_exported = (uint32_t) sorted_in.size();
            printf("[amp-kl-polish] Exported %u learned input-side scale vector(s) (suh) to '%s'\n",
                   sum.n_input_scales_exported, opts.input_scales_out_path.c_str());
        } else {
            fprintf(stderr, "[amp-kl-polish] WARNING: %s\n", ierr.c_str());
        }
    }
    if (!scales_requested_names.empty()) {
        sum.n_scales_requested = (uint32_t) scales_requested_names.size();
    }

    if (!guard_passed || !final_kl_ok || !(best_vm.loss < vm_before.loss - 1e-6)) {
        best_vm = vm_before;
        best_cvm = coding_vm_before;
        sum.applied_alpha = 0.0;
    }
    sum.val_loss_after         = best_vm.loss;
    sum.val_kl_after           = best_vm.kl;
    sum.val_kl_mass_after      = best_vm.kl_mass;
    sum.val_top1_agree_after   = best_vm.top1_agree;
    sum.val_trim1_kl_after     = best_vm.trim1_kl;
    sum.val_flip_p90_after     = best_vm.flip_p90_rate;
    sum.val_flips_p90_after    = best_vm.flips_p90;
    sum.val_ear50_after        = best_vm.ear50;
    sum.val_sampler_ear_after  = best_vm.sampler_ear;
    if (coding_guard_active) {
        sum.val_coding_kl_after       = best_cvm.kl;
        sum.val_coding_flip_p90_after = best_cvm.flip_p90_rate;
    }
    sum.kl_reduction_pct       = (vm_before.loss > 1e-12) ? (100.0 * (vm_before.loss - best_vm.loss) / vm_before.loss) : 0.0;

    // Strict Revert-If-Worse Guard: only patch GGUF if held-out validation loss strictly improved, KL stayed within guard tolerance, AND general-domain full-vocab guard passed!
    if (best_vm.loss < vm_before.loss - 1e-6 && final_kl_ok && guard_passed) {
        const float af = (float) chosen_alpha;
        std::unordered_map<std::string, std::vector<uint8_t>> patched_norms;
        std::unordered_map<std::string, ScaleHeaderPatch>     patched_scales;
        for (const auto & kv : norm_params) {
            const auto & np = kv.second;
            std::vector<float> blended((size_t) np.K);
            for (int64_t i = 0; i < np.K; ++i) blended[(size_t) i] = blended_weight(np, (size_t) i, af);
            std::vector<uint8_t> buf;
            encode_norm_f32_to_type(blended.data(), np.K, np.dtype, buf);
            patched_norms[np.name] = std::move(buf);
            ++sum.n_norms_patched;
        }
        for (const auto & kv : bias_params) {
            const auto & bp = kv.second;
            std::vector<float> blended((size_t) bp.K);
            for (int64_t i = 0; i < bp.K; ++i) blended[(size_t) i] = blended_weight(bp, (size_t) i, af);
            std::vector<uint8_t> buf;
            encode_norm_f32_to_type(blended.data(), bp.K, bp.dtype, buf);
            patched_norms[bp.name] = std::move(buf);
            ++sum.n_biases_patched;
        }
        for (const auto & kv : scale_params) {
            const auto & sp = kv.second;
            if (!sp.layout.valid || (sp.d0_u16.empty() && sp.d0_f32_bits.empty())) continue;
            ScaleHeaderPatch shp;
            shp.layout = sp.layout;
            bool any_changed = false;
            if (sp.layout.hdr_kind == 4) {
                const size_t seg_u16 = (size_t) (16 * sp.layout.n_sp);
                shp.d_new_u16.resize(sp.d0_u16.size());
                for (int64_t g = 0; g < sp.layout.n_slabs; ++g) {
                    const uint16_t * d0 = sp.d0_u16.data() + (size_t) g * seg_u16;
                    uint16_t * dn = shp.d_new_u16.data() + (size_t) g * seg_u16;
                    for (int r = 0; r < 16; ++r) {
                        const size_t row_idx = (size_t) (g * 16 + r);
                        const float dr = (row_idx < sp.best_delta.size()) ? sp.best_delta[row_idx] : 0.0f;
                        const float mul = std::exp(std::clamp(af * dr, -max_delta_clamp, max_delta_clamp));
                        for (int64_t s = 0; s < sp.layout.n_sp; ++s) {
                            dn[(size_t) (r * sp.layout.n_sp + s)] = scale_fp16_u16(d0[(size_t) (r * sp.layout.n_sp + s)], mul);
                        }
                    }
                }
                any_changed = (shp.d_new_u16 != sp.d0_u16);
            } else if (sp.layout.hdr_kind == 5) {
                shp.d_new_f32_bits.resize(sp.d0_f32_bits.size());
                for (int64_t g = 0; g < sp.layout.n_slabs; ++g) {
                    for (int r = 0; r < 16; ++r) {
                        const size_t row_idx = (size_t) (g * 16 + r);
                        const float dr = (row_idx < sp.best_delta.size()) ? sp.best_delta[row_idx] : 0.0f;
                        const float mul = std::exp(std::clamp(af * dr, -max_delta_clamp, max_delta_clamp));
                        shp.d_new_f32_bits[row_idx] = scale_fp32_bits(sp.d0_f32_bits[row_idx], mul);
                    }
                }
                any_changed = (shp.d_new_f32_bits != sp.d0_f32_bits);
            } else {
                amp_polish_round_tied_row_scales_fp16(
                    sp.d0_u16, sp.best_delta, sp.layout.n_slabs, sp.layout.n_sp,
                    af, max_delta_clamp, shp.d_new_u16);
                any_changed = (shp.d_new_u16 != sp.d0_u16);
            }
            patched_scales[sp.name] = std::move(shp);
            ++sum.n_tensors_scaled;
            if (any_changed) ++sum.n_scales_updated;
        }
        for (const auto & kv : input_scale_params) {
            const auto & st = kv.second;
            if (!st.foldable) continue;
            auto wit = input_scale_w0_f32.find(kv.first);
            if (wit == input_scale_w0_f32.end()) continue;
            std::vector<float> scaled_d((size_t) st.K, 0.0f);
            for (int64_t c = 0; c < st.K; ++c) scaled_d[(size_t) c] = af * st.best_delta[(size_t) c];
            std::vector<float> wf = wit->second;
            amp_polish_fold_input_scales_f32(wf.data(), st.M, st.K, scaled_d.data(), max_in_delta_clamp);
            std::vector<uint8_t> buf(wf.size() * sizeof(float));
            std::memcpy(buf.data(), wf.data(), buf.size());
            patched_norms[st.name] = std::move(buf);
            ++sum.n_input_scales_folded;
        }
        const std::vector<std::string> & split_targets = s_src.base_split_paths.empty()
            ? std::vector<std::string>{ opts.student_gguf_path }
            : s_src.base_split_paths;
        std::string perr;
        if (!patch_gguf_splits_atomic(split_targets, patched_norms, patched_scales, &perr, opts.safe_full_copy)) {
            sum.error_msg = perr;
            return sum;
        }
        sum.applied = true;
        if (use_ckpt) {
            std::error_code ec;
            fs::remove(opts.ckpt_path, ec);
        }
        sum.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        char p90_b[32], p90_a[32];
        printf("[amp-kl-polish] APPLIED atomically in %.1f s (0 extra bytes): norms(req/cap/upd)=%u/%u/%u | biases(req/cap/upd)=%u/%u/%u | scales(req/cap/upd)=%u/%u/%u (patched=%u) | "
               "%s val %.6f -> %.6f (-%.1f%%) | val KL256+tail %.6f -> %.6f | KL_mass %.6f -> %.6f | top1 %.2f%% -> %.2f%% | trim1 %.6f -> %.6f | flip_p90 %s -> %s | EAR@50 %.2f%% -> %.2f%% | sampEAR %.2f%% -> %.2f%%\n",
               sum.elapsed_sec,
               sum.n_norms_requested, sum.n_norms_captured, sum.n_norms_patched,
               sum.n_biases_requested, sum.n_biases_captured, sum.n_biases_patched,
               sum.n_scales_requested, sum.n_scales_captured, sum.n_scales_updated, sum.n_tensors_scaled,
               polish_loss_name(opts.loss_type), vm_before.loss, best_vm.loss, sum.kl_reduction_pct,
               vm_before.kl, best_vm.kl, vm_before.kl_mass, best_vm.kl_mass,
               100.0 * vm_before.top1_agree, 100.0 * best_vm.top1_agree,
               vm_before.trim1_kl, best_vm.trim1_kl,
               fmt_p90(vm_before.flip_p90_rate, vm_before.n_p90, p90_b, sizeof(p90_b)),
               fmt_p90(best_vm.flip_p90_rate, best_vm.n_p90, p90_a, sizeof(p90_a)),
               100.0 * vm_before.ear50, 100.0 * best_vm.ear50,
               100.0 * vm_before.sampler_ear, 100.0 * best_vm.sampler_ear);
    } else {
        sum.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[amp-kl-polish] Validation %s did not improve in %.1f s (%.6f vs %.6f); preserved pre-polish GGUF untouched (norms req/cap=%u/%u | biases req/cap=%u/%u | scales req/cap=%u/%u)\n",
               polish_loss_name(opts.loss_type), sum.elapsed_sec, best_vm.loss, vm_before.loss,
               sum.n_norms_requested, sum.n_norms_captured, sum.n_biases_requested, sum.n_biases_captured,
               sum.n_scales_requested, sum.n_scales_captured);
    }

    sum.ok          = true;
    return sum;
}

} // namespace amp
