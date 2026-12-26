#include "amp_kl_polish.h"
#include "amp_cal_engine.h"
#include "amp_default_calib.h"
#include "amp_graph_inspect.h"
#include "amp_portability.h"
#include "amp_tmask.h"
#include "amp_yaqa.h"
#include "kld-topk.h"

#include "ai4_v3_encode.h"
#include "common.h"
#include "ggml-ai4-decode.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-ait5v.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace amp {

// =================================================================================================
// 1. In-Place Zero-Byte-Overhead FP16 Slab Row-Scale Patcher for AITk / AIF25_V3 / AI65NL
// =================================================================================================

static inline uint16_t scale_fp16_u16(uint16_t h_raw, float mul) {
    const float v = ggml_fp16_to_fp32(h_raw);
    if (!std::isfinite(v) || v == 0.0f) return h_raw;
    float nv = v * mul;
    if (!std::isfinite(nv)) nv = v;
    nv = std::clamp(nv, -65000.0f, 65000.0f);
    uint16_t out = ggml_fp32_to_fp16(nv);
    if ((out & 0x7FFFu) >= 0x7C00u) out = (uint16_t) ((out & 0x8000u) | 0x7BFFu);
    return out;
}

bool amp_scale_v3_tensor_rows_inplace(
        ggml_type type,
        int64_t M,
        int64_t K,
        uint8_t * raw_bytes,
        size_t nbytes,
        const float * row_mul,
        int64_t E) {
    if (!ai4_v3_is_slab16_decode_type(type) || !raw_bytes || !row_mul || M <= 0 || K <= 0 || E <= 0 || (M % 16) != 0) {
        return false;
    }
    const size_t slab_b = ggml_ai4_slab_nbytes(type, K);
    if (slab_b == 0) return false;
    const size_t slice_b = (size_t) (M / 16) * slab_b;
    if (slice_b == 0 || (size_t) E > SIZE_MAX / slice_b) return false;
    const size_t expect = slice_b * (size_t) E;
    if (nbytes != expect) return false;

    const int64_t n_slabs = E * (M / 16);

    if (ggml_is_aitv(type)) {
        if ((K % AIT5V_BLOCK_K) != 0) return false;
        const int64_t n_sp  = K / AIT5V_BLOCK_K;
        const size_t  blk_b = ggml_is_ait4v(type) ? AIT4V_BLOCK_BYTES : AIT5V_BLOCK_BYTES;
        if ((size_t) n_sp * blk_b != slab_b) return false;
        for (int64_t g = 0; g < n_slabs; ++g) {
            uint8_t * slab = raw_bytes + (size_t) g * slab_b;
            for (int64_t sp = 0; sp < n_sp; ++sp) {
                uint16_t * dh = reinterpret_cast<uint16_t *>(slab + (size_t) sp * blk_b);
                for (int r = 0; r < 16; ++r) {
                    dh[r] = scale_fp16_u16(dh[r], row_mul[(size_t) (g * 16 + r)]);
                }
            }
        }
        return true;
    }

    if (ai4_v3_is_aitk_decode_type(type)) {
        const int kbits = ggml_ai4_rate(type);
        const int units = (ggml_ai4v2_chunks(type) > 0) ? ggml_ai4v2_chunks(type) : 1;
        const int span  = units * 128;
        if (span <= 0 || (K % span) != 0) return false;
        const int64_t n_sp = K / span;
        const size_t blk_b = (size_t) (32 + units * 16 * 16 * kbits);
        if ((size_t) n_sp * blk_b != slab_b) return false;

        for (int64_t g = 0; g < n_slabs; ++g) {
            uint8_t * slab = raw_bytes + (size_t) g * slab_b;
            for (int64_t sp = 0; sp < n_sp; ++sp) {
                uint16_t * dh = reinterpret_cast<uint16_t *>(slab + (size_t) sp * blk_b);
                for (int r = 0; r < 16; ++r) {
                    dh[r] = scale_fp16_u16(dh[r], row_mul[(size_t) (g * 16 + r)]);
                }
            }
        }
        return true;
    }

    if (ggml_is_aif25_v3(type)) {
        const int span = ggml_aif25_v3_span(type);
        if (span <= 0 || (K % span) != 0) return false;
        const int64_t n_sp = K / span;
        const size_t blk_b = (span == 256) ? 1312u : 672u;
        if ((size_t) n_sp * blk_b != slab_b) return false;

        for (int64_t g = 0; g < n_slabs; ++g) {
            uint8_t * slab = raw_bytes + (size_t) g * slab_b;
            for (int64_t sp = 0; sp < n_sp; ++sp) {
                uint16_t * dh = reinterpret_cast<uint16_t *>(slab + (size_t) sp * blk_b);
                for (int r = 0; r < 16; ++r) {
                    dh[r] = scale_fp16_u16(dh[r], row_mul[(size_t) (g * 16 + r)]);
                }
            }
        }
        return true;
    }

    if (ggml_is_aif35_v3(type)) {
        const int span = ggml_aif35_v3_span(type);
        if (span <= 0 || (K % span) != 0) return false;
        const int64_t n_sp = K / span;
        const size_t blk_b = (span == 256) ? (size_t) AIF35_V3_SPAN256_BYTES : (size_t) AIF35_V3_SPAN128_BYTES;
        if ((size_t) n_sp * blk_b != slab_b) return false;

        for (int64_t g = 0; g < n_slabs; ++g) {
            uint8_t * slab = raw_bytes + (size_t) g * slab_b;
            for (int64_t sp = 0; sp < n_sp; ++sp) {
                uint16_t * dh = reinterpret_cast<uint16_t *>(slab + (size_t) sp * blk_b);
                for (int r = 0; r < 16; ++r) {
                    dh[r] = scale_fp16_u16(dh[r], row_mul[(size_t) (g * 16 + r)]);
                }
            }
        }
        return true;
    }

    if (type == GGML_TYPE_AI65NL) {
        if ((K % 128) != 0) return false;
        const int64_t nch = K / 128;
        if ((size_t) nch * 1696u != slab_b) return false;
        for (int64_t g = 0; g < n_slabs; ++g) {
            uint8_t * slab = raw_bytes + (size_t) g * slab_b;
            for (int64_t ch = 0; ch < nch; ++ch) {
                const size_t d_off = (ch & 1) ? 0u : 1664u;
                uint16_t * dh = reinterpret_cast<uint16_t *>(slab + (size_t) ch * 1696u + d_off);
                for (int r = 0; r < 16; ++r) {
                    dh[r] = scale_fp16_u16(dh[r], row_mul[(size_t) (g * 16 + r)]);
                }
            }
        }
        return true;
    }

    if (type == GGML_TYPE_AI8H) {
        if ((K % 128) != 0) return false;
        const int64_t nch = K / 128;
        if ((size_t) nch * 2112u != slab_b) return false;
        for (int64_t g = 0; g < n_slabs; ++g) {
            uint8_t * slab = raw_bytes + (size_t) g * slab_b;
            for (int64_t ch = 0; ch < nch; ++ch) {
                uint32_t * ds = reinterpret_cast<uint32_t *>(slab + (size_t) ch * 2112u);
                for (int r = 0; r < 16; ++r) {
                    const uint16_t d_new = scale_fp16_u16((uint16_t) (ds[r] & 0xFFFFu), row_mul[(size_t) (g * 16 + r)]);
                    ds[r] = (ds[r] & 0xFFFF0000u) | (uint32_t) d_new;
                }
            }
        }
        return true;
    }

    return false;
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
        double grad_scale = 1.0) {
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
    }
    const double q_tail = std::max(1e-30, 1.0 - q_in_sum);
    if (p_tail > 1e-15) {
        kl += p_tail * std::log(p_tail / q_tail);
    }

    if (grad_z_out) {
        const double gs = grad_scale * inv_temp;
        const double tail_ratio = (p_tail > 1e-15) ? (p_tail / q_tail) : 0.0;
        const double tail_mul   = gs * (1.0 - tail_ratio);
        for (int32_t v = 0; v < n_vocab; ++v) {
            grad_z_out[v] += (float) (tail_mul * q_buf[(size_t) v]);
        }
        // Correct active set S: replace tail_mul * q_v with gs * (q_v - p_v) -> add gs * (tail_ratio * q_v - p_v)
        for (int32_t i = 0; i < n_target; ++i) {
            const int32_t vid = target_ids[i];
            grad_z_out[vid] += (float) (gs * (tail_ratio * q_buf[(size_t) vid] - target_probs[i]));
        }
    }
    return std::max(0.0, kl);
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
    uint64_t n_p90         = 0;
    double   ear50         = 0.0;
    double   sampler_ear   = 0.0;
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
    if (!teacher_logits || !student_logits || n_vocab <= 0) return 0.0;
    double mt = -INFINITY, ms = -INFINITY;
    for (int32_t v = 0; v < n_vocab; ++v) { mt = std::max(mt, (double) teacher_logits[v]); ms = std::max(ms, (double) student_logits[v]); }
    double st = 0.0, ss = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) { st += std::exp((double) teacher_logits[v] - mt); ss += std::exp((double) student_logits[v] - ms); }
    const double lzt = mt + std::log(st), lzs = ms + std::log(ss);
    double kl = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const double lp = (double) teacher_logits[v] - lzt;
        const double p  = std::exp(lp);
        if (p > 0.0) kl += p * (lp - ((double) student_logits[v] - lzs));
    }
    return std::max(0.0, kl);
}

double amp_kl_lumped_tail(const float * teacher_logits, const float * student_logits, int32_t n_vocab, int32_t top_k) {
    if (!teacher_logits || !student_logits || n_vocab <= 0) return 0.0;
    const AmpTeacherPosCache tp = amp_extract_teacher_pos(teacher_logits, n_vocab, std::max<int32_t>(1, top_k));
    double ms = -INFINITY;
    for (int32_t v = 0; v < n_vocab; ++v) ms = std::max(ms, (double) student_logits[v]);
    double ss = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) ss += std::exp((double) student_logits[v] - ms);
    const double lzs = ms + std::log(ss);
    double kl = 0.0, q_in = 0.0;
    for (size_t i = 0; i < tp.ids.size(); ++i) {
        const double p  = (double) tp.probs[i];
        const double lq = (double) student_logits[tp.ids[i]] - lzs;
        q_in += std::exp(lq);
        if (p > 1e-30) kl += p * (std::log(p) - lq);
    }
    const double p_tail = tp.tail_prob, q_tail = std::max(1e-30, 1.0 - q_in);
    if (p_tail > 1e-15) kl += p_tail * std::log(p_tail / q_tail);
    return kl;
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
    const size_t total = (size_t) (n_slabs * n_sp * 16);
    d_out_u16.resize(total);
    if (d0_u16.size() < total) return;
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

double amp_compute_polish_loss_and_grad(
        const float * student_logits,
        int32_t n_vocab,
        const AmpTeacherPosCache & teacher,
        const AmpKlPolishOptions & opts,
        float * grad_z_out) {
    if (!student_logits || n_vocab <= 0 || teacher.ids.empty()) return -1.0;
    if (grad_z_out) {
        std::memset(grad_z_out, 0, (size_t) n_vocab * sizeof(float));
    }

    double base_loss = -1.0;
    if (opts.loss_type == AMP_POLISH_KL) {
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
        base_loss = compute_lumped_kl_against_target(
            student_logits, n_vocab, 1.0,
            teacher.ids.data(), tp.data(), N, p_tail,
            grad_z_out, 1.0);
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
    if (opts.margin_w > 0.0) {
        const double m_loss = add_top1_margin_loss_and_grad(student_logits, n_vocab, teacher, opts.margin_w, grad_z_out);
        if (m_loss < 0.0) return -1.0;
        base_loss += m_loss;
    }
    return base_loss;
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
    std::vector<float>   grad;
    std::vector<float>   m;
    std::vector<float>   v;
    std::vector<uint8_t> host_buf; // Keeps host swap memory alive if host-mmap'd!
};

struct V3ScaleLayout {
    int64_t n_slabs  = 0;
    int64_t n_sp     = 0;
    size_t  slab_b   = 0;
    size_t  blk_b    = 0;
    int     hdr_kind = 0; // 0=standard 32B d[16], 1=AI65NL 1664/0, 2=AI8H 64B uint32 ds[16]
    bool    valid    = false;
};

static V3ScaleLayout compute_v3_scale_layout(ggml_type type, int64_t M, int64_t K, int64_t E = 1) {
    V3ScaleLayout lay;
    if (!ai4_v3_is_slab16_decode_type(type) || M <= 0 || K <= 0 || E <= 0 || (M % 16) != 0) return lay;
    lay.slab_b  = ggml_ai4_slab_nbytes(type, K);
    if (lay.slab_b == 0) return lay;
    if (M / 16 > INT64_MAX / E) return lay;
    lay.n_slabs = E * (M / 16);
    if ((size_t) lay.n_slabs > SIZE_MAX / lay.slab_b) return lay;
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
    const size_t d_off = (lay.hdr_kind == 1 && ((sp & 1) == 0)) ? 1664u : 0u;
    return (size_t) g * lay.slab_b + (size_t) sp * lay.blk_b + d_off;
}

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
    std::vector<float>    delta;      // log-scale delta (mul = exp(clamp(delta, -0.30, +0.30)))
    std::vector<float>    cur_mul;    // cached exp(clamp(delta, -0.30, +0.30)) for GPU W0-cached backward
    std::vector<float>    best_delta;
    std::vector<float>    grad;
    std::vector<float>    m;
    std::vector<float>    v;
};

struct ScaleHeaderPatch {
    V3ScaleLayout         layout;
    std::vector<uint16_t> d_new_u16; // [n_slabs * n_sp * 16] patched FP16 headers
};

static bool patch_gguf_tensors_atomic(
        const std::string & gguf_path,
        const std::unordered_map<std::string, std::vector<uint8_t>> & patched_norms,
        const std::unordered_map<std::string, ScaleHeaderPatch> & patched_scales,
        std::string * err) {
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
    if (!ok || !atomic_replace_file(tmp_p, dst_p)) {
        fs::remove(tmp_p, ec);
        if (err) *err = "failed atomic replace after KL-polish";
        return false;
    }
    return true;
}

} // namespace

bool amp_polish_patch_gguf_1d_atomic(
        const std::string & gguf_path,
        const std::unordered_map<std::string, std::vector<uint8_t>> & patches,
        std::string * err) {
    std::unordered_map<std::string, ScaleHeaderPatch> empty_scales;
    return patch_gguf_tensors_atomic(gguf_path, patches, empty_scales, err);
}

AmpKlPolishSummary amp_run_kl_polish(const AmpKlPolishOptions & opts) {
    AmpKlPolishSummary sum;
    const auto t0 = std::chrono::steady_clock::now();

    if (opts.teacher_model_path.empty() || opts.student_gguf_path.empty()) {
        sum.error_msg = "teacher_model_path and student_gguf_path are required";
        return sum;
    }
    if (!opts.polish_norms && !opts.polish_row_scales && !opts.polish_biases) {
        sum.ok = true;
        return sum;
    }

    std::array<uint8_t, 32> t_sha{}, s_sha{};
    uint64_t t_size = 0, s_size = 0;
    if (!fingerprint_gguf_header(opts.teacher_model_path, t_sha, t_size) ||
        !fingerprint_gguf_header(opts.student_gguf_path, s_sha, s_size)) {
        sum.error_msg = "cannot read teacher or student GGUF for KL polish";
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
    t_size = std::max<uint64_t>(t_size, t_src.total_size_bytes);
    s_size = std::max<uint64_t>(s_size, s_src.total_size_bytes);

    std::string calib_text;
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
    printf("[kl-polish] corpus: %s (%zu bytes)\n", opts.calib_text_path.empty() ? "built-in default corpus (no text file supplied)" : opts.calib_text_path.c_str(), calib_text.size());
    if (calib_text.size() < 256) {
        const double depth_mul = (opts.deep_frac > 0.0) ? (1.0 + opts.deep_frac * (double) std::max<int32_t>(2, opts.deep_ctx / std::max<int32_t>(32, opts.seq_len))) : 1.0;
        const size_t need_b = (size_t) std::max<int64_t>(262144LL, (int64_t) ((double) (opts.train_tokens + opts.val_tokens) * 6.0 * depth_mul));
        calib_text = build_default_calibration_corpus(need_b);
    }

    llama_backend_init();
    const int32_t seq_len   = std::clamp<int32_t>(opts.seq_len, 32, 512);
    // EXTREV-LONGCAL: with a depth schedule the deep share defaults to 0.5 and the context reaches the band end.
    const bool    pdepth    = opts.depth_sched.enabled;
    const double  deep_frac = pdepth ? ((opts.deep_frac > 0.0) ? std::clamp(opts.deep_frac, 0.0, 1.0) : 0.5)
                                     : std::clamp(opts.deep_frac, 0.0, 0.75);
    // Open-ended band ("MIN:"): start from 131072 and shrink to the deepest planned window below.
    int32_t       max_ctx   = pdepth
        ? std::clamp<int32_t>((opts.depth_sched.max_pos > 0) ? opts.depth_sched.max_pos : 131072, seq_len * 2, 131072)
        : ((deep_frac > 0.0) ? std::clamp<int32_t>(opts.deep_ctx, seq_len * 2, 8192) : seq_len);
    const int32_t nt = (opts.n_threads > 0) ? opts.n_threads : std::max(1, (int) std::thread::hardware_concurrency() / 2);
    // EXTREV-LONGCAL: teacher/student contexts hold an F32 KV cache up to max_ctx; reserve it in the auto -ngl headroom.
    const double depth_kv_gib_t = pdepth ? amp_depth_kv_cache_gib(opts.teacher_model_path, max_ctx, 4.0) : 0.0;

    auto prefill_prefix = [&](llama_context * ctx, common_batch & batch, const std::vector<llama_token> & prefix) -> bool {
        const int32_t n_pre = (int32_t) prefix.size();
        for (int32_t pos = 0; pos < n_pre; pos += seq_len) {
            const int32_t cur = std::min<int32_t>(seq_len, n_pre - pos);
            batch.clear();
            for (int32_t k = 0; k < cur; ++k) batch.add(prefix[(size_t) (pos + k)], pos + k, 0, false);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) return false;
        }
        return true;
    };

    // ---------------------------------------------------------------------------------------------
    // Pass A: Collect Compact Top-256 Teacher Probabilities, then FREE Teacher Completely!
    // ---------------------------------------------------------------------------------------------
    struct GuardSeqCache {
        std::vector<llama_token> toks;
        std::vector<uint16_t>    teacher_logits_f16; // [seq_len * n_vocab] exact full-vocab teacher logits
    };
    std::vector<TeacherSeqCache> train_seqs;
    std::vector<TeacherSeqCache> val_seqs;
    std::vector<GuardSeqCache>   guard_seqs;
    int32_t n_vocab = 0;
    float   tm_train_w = 1.0f; // EXTREV-MTOKLOSS: train positions / train targets (mean weight 1 over positions)
    {
        const int32_t t_ngl = (opts.n_gpu_layers >= 0)
            ? (opts.cpu_only ? 0 : opts.n_gpu_layers)
            : amp_estimate_auto_ngl(opts.teacher_model_path, t_size, opts.cpu_only, opts.vram_budget_gib, 3.0 + depth_kv_gib_t);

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

        std::vector<llama_token> all_toks;
        std::vector<std::vector<llama_token>> depth_docs; // EXTREV-LONGCAL: kept only when depth_sched is on
        std::vector<std::vector<uint8_t>>     depth_docs_lmask; // logit masks per depth doc (depth + tmask only)
        std::vector<uint8_t> all_tgt; // EXTREV-MTOKLOSS (tmask only)
        if (opts.tmask) {
            AmpTmaskCorpus tc;
            std::string terr;
            if (!amp_tmask_tokenize_corpus_vocab(vocab, calib_text, tc, &terr)) {
                llama_model_free(tmodel);
                sum.error_msg = "KL polish " + terr;
                return sum;
            }
            if (pdepth) {
                // EXTREV-LONGCAL x MTOKLOSS: deep windows come from whole sessions; keep their logit masks aligned.
                depth_docs = tc.docs;
                depth_docs_lmask.resize(tc.docs_tgt.size());
                for (size_t d = 0; d < tc.docs_tgt.size(); ++d) depth_docs_lmask[d] = amp_tmask_logit_mask(tc.docs_tgt[d]);
            }
            all_toks = std::move(tc.flat);
            all_tgt  = std::move(tc.flat_tgt);
        } else {
            std::vector<std::vector<llama_token>> dummy_docs;
            amp_tokenize_calib_docs_preserving_controls(
                vocab, amp_split_calib_text_docs_with_delims(calib_text), dummy_docs, all_toks);
            if (pdepth) depth_docs = std::move(dummy_docs);
        }
        if (all_toks.empty()) {
            llama_model_free(tmodel);
            sum.error_msg = "calibration corpus tokenized to 0 tokens for KL polish";
            return sum;
        }
        const int64_t n_train_s = std::max<int64_t>(opts.seqs_per_step, opts.train_tokens / seq_len);
        const int64_t n_val_s   = std::max<int64_t>(2, opts.val_tokens / seq_len);

        // Build per-sequence prefix-length schedules (default deep_frac == 0 -> all 0, bit-identical to Round 2)
        auto build_prefix_plan = [&](int64_t n_seqs) -> std::vector<int32_t> {
            std::vector<int32_t> pref((size_t) n_seqs, 0);
            if (pdepth) return pref; // EXTREV-LONGCAL: deep windows come from whole docs (planned below), not the flat stream
            if (deep_frac <= 0.0 || max_ctx <= seq_len) return pref;
            const int64_t n_deep = std::max<int64_t>(1, (int64_t) std::llround((double) n_seqs * deep_frac));
            const int32_t max_p  = std::max<int32_t>(seq_len, ((max_ctx - seq_len) / seq_len) * seq_len);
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

        const std::vector<int32_t> train_pref = build_prefix_plan(n_train_s);
        const std::vector<int32_t> val_pref   = build_prefix_plan(n_val_s);

        // EXTREV-LONGCAL: which seqs are deep (same spread as the prefix plan) and where their windows sit.
        // Train and val use disjoint docs whenever >= 2 docs reach the band.
        struct DepthSlot { size_t doc; int32_t start; };
        std::vector<int32_t>   train_dslot((size_t) n_train_s, -1), val_dslot((size_t) n_val_s, -1);
        std::vector<DepthSlot> train_dwins, val_dwins;
        if (pdepth) {
            const int32_t t_ctx_train = llama_model_n_ctx_train(tmodel);
            if (t_ctx_train > 0) max_ctx = std::max<int32_t>(seq_len * 2, std::min<int32_t>(max_ctx, t_ctx_train));
            std::vector<size_t> lens;
            std::vector<size_t> elig;
            for (size_t d = 0; d < depth_docs.size(); ++d) {
                lens.push_back(std::min<size_t>(depth_docs[d].size(), (size_t) max_ctx));
                if (amp_depth_doc_capacity((int64_t) lens.back(), seq_len, opts.depth_sched) >= 1) elig.push_back(d);
            }
            if (elig.empty()) {
                llama_model_free(tmodel);
                sum.error_msg = "KL polish --depth-sample " + amp_depth_schedule_str(opts.depth_sched) +
                                ": no calibration document reaches the band (need long sessions in the polish calib file)";
                return sum;
            }
            if (elig.size() < 2) {
                llama_model_free(tmodel);
                sum.error_msg = "KL polish --depth-sample: need >= 2 docs reaching the band (train and val use disjoint sessions)";
                return sum;
            }
            const size_t n_val_docs = std::max<size_t>(1, elig.size() / 8);
            auto plan_side = [&](bool val_side, int64_t n_deep, std::vector<DepthSlot> & out) {
                std::vector<size_t> sub_lens(lens.size(), 0);
                for (size_t i = 0; i < elig.size(); ++i) {
                    const bool is_val_doc = (i >= elig.size() - n_val_docs);
                    if (is_val_doc == val_side) sub_lens[elig[i]] = lens[elig[i]];
                }
                const auto plan = amp_plan_depth_windows(sub_lens, seq_len, opts.depth_sched, n_deep * (int64_t) seq_len);
                // Round-robin across docs so consecutive deep seqs come from different sessions and depths.
                size_t max_w = 0;
                for (const auto & e : plan) max_w = std::max(max_w, e.starts.size());
                for (size_t j = 0; j < max_w; ++j) {
                    for (const auto & e : plan) {
                        if (j >= e.starts.size()) continue;
                        // EXTREV-LONGCAL x MTOKLOSS: with --tmask a deep window must hold a model-written position.
                        if (opts.tmask && amp_tmask_count(depth_docs_lmask[e.doc], (size_t) e.starts[j], (size_t) seq_len) == 0) continue;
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
            mark(n_train_s, train_dslot, false, train_dwins);
            mark(n_val_s,   val_dslot,   true,  val_dwins);
            int32_t deepest = seq_len * 2;
            for (const auto & w : train_dwins) deepest = std::max<int32_t>(deepest, w.start + seq_len + 1);
            for (const auto & w : val_dwins)   deepest = std::max<int32_t>(deepest, w.start + seq_len + 1);
            max_ctx = std::min<int32_t>(max_ctx, deepest);
        }
        int64_t train_need = 0, val_need = 0;
        int64_t n_train_deep = 0, n_val_deep = 0;
        for (int32_t p : train_pref) { train_need += (int64_t) p + seq_len; if (p > 0) ++n_train_deep; }
        for (int32_t p : val_pref)   { val_need   += (int64_t) p + seq_len; if (p > 0) ++n_val_deep; }
        if (pdepth) {
            for (int32_t v : train_dslot) if (v >= 0) ++n_train_deep;
            for (int32_t v : val_dslot)   if (v >= 0) ++n_val_deep;
            printf("[amp-kl-polish] DEPTH-SAMPLE ENGAGED: band=%s ctx=%d | deep seqs train=%lld val=%lld (heal targets at depth)\n",
                   amp_depth_schedule_str(opts.depth_sched).c_str(), max_ctx, (long long) n_train_deep, (long long) n_val_deep);
            fflush(stdout);
        }
        const int64_t need_toks = train_need + val_need;
        std::vector<uint8_t> all_lmask;
        if (opts.tmask) {
            amp_tmask_repeat_to(all_toks, all_tgt, (size_t) std::max<int64_t>(0, need_toks));
            all_lmask = amp_tmask_logit_mask(all_tgt);
        } else if ((int64_t) all_toks.size() < need_toks) {
            const std::vector<llama_token> base_toks = all_toks;
            while ((int64_t) all_toks.size() < need_toks) {
                const size_t cp = std::min(base_toks.size(), (size_t) need_toks - all_toks.size());
                all_toks.insert(all_toks.end(), base_toks.begin(), base_toks.begin() + (ptrdiff_t) cp);
            }
        }

        // Exact F32 KV cache matching Pass B student so zero KV-quant noise contaminates KL gradients!
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = (uint32_t) max_ctx;
        cp.n_batch         = (uint32_t) seq_len;
        cp.n_ubatch        = (uint32_t) seq_len;
        cp.n_threads       = nt;
        cp.n_threads_batch = nt;
        cp.type_k          = GGML_TYPE_F32;
        cp.type_v          = GGML_TYPE_F32;
        cp.sj_kvarn_bits_k = 0;
        cp.sj_kvarn_bits_v = 0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

        llama_context * tctx = llama_init_from_model(tmodel, cp);
        if (!tctx) {
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            tctx = llama_init_from_model(tmodel, cp);
        }
        if (!tctx) {
            llama_model_free(tmodel);
            sum.error_msg = "failed creating teacher context for KL polish";
            return sum;
        }

        const int32_t teacher_topk =
            (opts.loss_type == AMP_POLISH_KL_P999 || opts.loss_type == AMP_POLISH_KL_EAR100) ? KL_P999_TOPK :
            (opts.loss_type == AMP_POLISH_KL_TOPK_MASS)
                ? std::max<int32_t>(KL_TOPK, std::min<int32_t>(KL_P999_TOPK, (opts.kl_topk > 0) ? opts.kl_topk : KL_P999_TOPK))
                : KL_TOPK;
        common_batch tbatch(tctx);
        const std::vector<llama_token> * slice_src = &all_toks; // EXTREV-LONGCAL: a whole doc for deep windows
        const std::vector<uint8_t> *     slice_lmask = &all_lmask; // its logit mask (tmask only)
        auto collect_slice = [&](int64_t start_tok, int32_t n_pre, TeacherSeqCache & out) -> bool {
            if (n_pre > 0) {
                out.prefix_toks.assign(slice_src->begin() + (ptrdiff_t) start_tok,
                                       slice_src->begin() + (ptrdiff_t) (start_tok + n_pre));
            } else {
                out.prefix_toks.clear();
            }
            out.toks.assign(slice_src->begin() + (ptrdiff_t) (start_tok + n_pre),
                            slice_src->begin() + (ptrdiff_t) (start_tok + n_pre + seq_len));
            if (opts.tmask) {
                out.tgt.assign(slice_lmask->begin() + (ptrdiff_t) (start_tok + n_pre),
                               slice_lmask->begin() + (ptrdiff_t) (start_tok + n_pre + seq_len));
            }
            llama_memory_clear(llama_get_memory(tctx), true);
            if (n_pre > 0 && !prefill_prefix(tctx, tbatch, out.prefix_toks)) return false;
            tbatch.clear();
            for (int32_t k = 0; k < seq_len; ++k) tbatch.add(out.toks[(size_t) k], n_pre + k, 0, true);
            if (llama_process(tctx, LLAMA_PROCESS_TYPE_DECODE, tbatch.get()) != 0) return false;
            out.pos.resize((size_t) seq_len);
            std::vector<const float *> lptrs((size_t) seq_len, nullptr);
            for (int32_t k = 0; k < seq_len; ++k) {
                lptrs[(size_t) k] = llama_get_logits_ith(tctx, k);
                if (!lptrs[(size_t) k]) return false;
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

        // Spread train and interleaved disjoint validation windows uniformly across the entire token stream
        // so large multi-domain corpora (e.g. Code/STEM/Agentic/RAG/Fiction/Web/Wiki/zh/ja) are represented evenly!
        train_seqs.resize((size_t) n_train_s);
        val_seqs.resize((size_t) n_val_s);
        const int64_t n_tot = n_train_s + n_val_s;
        const int64_t slack = std::max<int64_t>(0, (int64_t) all_toks.size() - need_toks);
        int64_t tr_ord = 0, va_ord = 0, cum_win = 0;
        for (int64_t s = 0; s < n_tot; ++s) {
            const bool is_val = (va_ord < n_val_s) &&
                (tr_ord >= n_train_s || (((s + 1) * n_val_s) / n_tot > (s * n_val_s) / n_tot));
            const int32_t np = is_val ? val_pref[(size_t) va_ord] : train_pref[(size_t) tr_ord];
            const int64_t win_len = (int64_t) np + seq_len;
            const int64_t gap = (n_tot > 1) ? ((slack * s) / (n_tot - 1)) : 0;
            const int64_t start_pos = cum_win + gap;
            TeacherSeqCache & dst_seq = is_val ? val_seqs[(size_t) va_ord] : train_seqs[(size_t) tr_ord];
            const int32_t dslot = pdepth ? (is_val ? val_dslot[(size_t) va_ord] : train_dslot[(size_t) tr_ord]) : -1;
            bool slice_ok;
            if (dslot >= 0) {
                const DepthSlot & ds = is_val ? val_dwins[(size_t) dslot] : train_dwins[(size_t) dslot];
                slice_src = &depth_docs[ds.doc];
                if (opts.tmask) slice_lmask = &depth_docs_lmask[ds.doc];
                slice_ok  = collect_slice(0, ds.start, dst_seq); // prefix = doc[0, start), window = doc[start, start + seq_len)
                slice_src = &all_toks;
                slice_lmask = &all_lmask;
            } else {
                slice_ok = collect_slice(start_pos, np, dst_seq);
            }
            if (!slice_ok) {
                llama_free(tctx); llama_model_free(tmodel);
                sum.error_msg = is_val
                    ? "teacher val forward failed during KL polish Pass A"
                    : "teacher forward failed during KL polish Pass A";
                return sum;
            }
            cum_win += win_len;
            if (is_val) ++va_ord;
            else        ++tr_ord;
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
        if (!opts.guard_text_path.empty()) {
            std::ifstream gfs(opts.guard_text_path, std::ios::binary);
            std::string gtext((std::istreambuf_iterator<char>(gfs)), std::istreambuf_iterator<char>());
            if (!gtext.empty()) {
                std::vector<std::vector<llama_token>> gdummy;
                std::vector<llama_token> gtoks;
                amp_tokenize_calib_docs_preserving_controls(
                    vocab, amp_split_calib_text_docs_with_delims(gtext), gdummy, gtoks);
                const int64_t n_gseq = std::max<int64_t>(1, std::min<int64_t>(
                    std::max<int64_t>(1, opts.guard_tokens / seq_len),
                    (int64_t) gtoks.size() / seq_len));
                if ((int64_t) gtoks.size() >= seq_len) {
                    guard_seqs.resize((size_t) n_gseq);
                    for (int64_t gi = 0; gi < n_gseq; ++gi) {
                        auto & gs = guard_seqs[(size_t) gi];
                        gs.toks.assign(gtoks.begin() + gi * seq_len, gtoks.begin() + (gi + 1) * seq_len);
                        llama_memory_clear(llama_get_memory(tctx), true);
                        llama_batch gb = llama_batch_init(seq_len, 0, 1);
                        gb.n_tokens = seq_len;
                        for (int32_t k = 0; k < seq_len; ++k) {
                            gb.token[k]     = gs.toks[(size_t) k];
                            gb.pos[k]       = k;
                            gb.n_seq_id[k]  = 1;
                            gb.seq_id[k][0] = 0;
                            gb.logits[k]    = 1;
                        }
                        const int rc_g = llama_decode(tctx, gb);
                        llama_batch_free(gb);
                        if (rc_g == 0) {
                            gs.teacher_logits_f16.resize((size_t) seq_len * (size_t) n_vocab);
                            for (int32_t k = 0; k < seq_len; ++k) {
                                const float * lg = llama_get_logits_ith(tctx, k);
                                if (lg) {
                                    ggml_fp32_to_fp16_row(lg, reinterpret_cast<ggml_fp16_t *>(gs.teacher_logits_f16.data() + (size_t) k * (size_t) n_vocab), n_vocab);
                                }
                            }
                        }
                    }
                    printf("[amp-kl-polish] Guard Pass A: cached exact full-vocab teacher logits for %zu general-domain seqs (%lld tokens, max_regress=%.2f%%)\n",
                           guard_seqs.size(), (long long) (guard_seqs.size() * (size_t) seq_len), opts.guard_max_regress_pct);
                }
            }
        }
        llama_free(tctx);
        llama_model_free(tmodel);
        if (opts.tmask) {
            uint64_t n_tr_tgt = 0, n_va_tgt = 0;
            for (const auto & sq : train_seqs) n_tr_tgt += amp_tmask_count(sq.tgt, 0, sq.tgt.size());
            for (const auto & sq : val_seqs)   n_va_tgt += amp_tmask_count(sq.tgt, 0, sq.tgt.size());
            if (n_tr_tgt == 0 || n_va_tgt == 0) {
                sum.error_msg = "KL polish --tmask: " + std::string(n_tr_tgt == 0 ? "train" : "validation") +
                                " windows hold no model-written positions";
                return sum;
            }
            tm_train_w = (float) ((double) train_seqs.size() * (double) seq_len / (double) n_tr_tgt);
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
        if (opts.ffn_only) {
            // Polish ONLY token-local exact-gradient FFN blocks (ffn_* + post_attention_norm)
            if (wn.find("ffn_") != std::string::npos || wn.find("post_attention_norm") != std::string::npos) {
                return false;
            }
            return true;
        }
        if (opts.freeze_output_norm && wn.find("output_norm") != std::string::npos) return true;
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
    uint32_t static_norms_eligible  = 0;
    uint32_t static_scales_eligible = 0;
    uint32_t static_biases_eligible = 0;
    uint32_t static_non_router_biases_eligible = 0;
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
                if (opts.polish_row_scales && ai4_v3_is_slab16_decode_type(wt->type) && wt->ne[3] <= 1 && (wt->ne[1] % 16) == 0) {
                    if (seen_scale_req.insert(wn).second) ++static_scales_eligible;
                }
            }
            gguf_free(gf_s);
            ggml_free(ctx_s);
        }
    }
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
        s_size, 0, n_vocab, seq_len, eff_vram_budget > 0.0 ? eff_vram_budget : 20.0);
    if (stream_plan.use_host_weight_stream) {
        printf("[amp-kl-polish] Streaming planner: model %.2f GiB exceeds %.1f GiB cap -> host-streamed weights + chunked vocab (%d tok/chunk)\n",
               (double) s_size / 1073741824.0, eff_vram_budget, stream_plan.vocab_chunk_tokens);
    }
    const int32_t s_ngl = (opts.n_gpu_layers >= 0)
        ? (opts.cpu_only ? 0 : opts.n_gpu_layers)
        : amp_estimate_auto_ngl(opts.student_gguf_path, s_size, opts.cpu_only, eff_vram_budget,
                                3.0 + (pdepth ? amp_depth_kv_cache_gib(opts.student_gguf_path, max_ctx, 4.0) : 0.0));

    llama_model_params smp = llama_model_default_params();
    smp.n_gpu_layers    = s_ngl;
    smp.load_mode       = LLAMA_LOAD_MODE_NONE; // Writable host buffers when partially offloaded so in-place norm/scale updates are safe!
    smp.use_extra_bufts = false;                // Keep raw unrepacked weights (CPU_REPACK crashes init_moe_bucket_splits and breaks tape dequant)

    printf("[amp-kl-polish] Pass B: loading student '%s' (splits=%zu, ngl=%d, loss=%s, steps=%d, sps=%d, train_seqs=%zu, val_seqs=%zu, gdn_grad=%s, strict_tape=%s)...\n",
           opts.student_gguf_path.c_str(), s_src.split_paths.size(), s_ngl, polish_loss_name(opts.loss_type),
           opts.n_steps, opts.seqs_per_step, train_seqs.size(), val_seqs.size(),
           opts.enable_gdn_grad ? "ON" : "OFF",
           opts.strict_tape ? "ON" : "OFF");
    fflush(stdout);

    llama_model * smodel = amp_load_model_with_sources(s_src, smp);
    if (!smodel) {
        sum.error_msg = "failed loading student model for KL polish";
        return sum;
    }

    AmpReverseTape tape;
    tape.set_allowed_weights(student_tensor_names);
    tape.set_use_cuda(!opts.cpu_only);
    tape.set_n_threads(nt);
    tape.set_n_vocab(n_vocab);
    if (pdepth) {
        // EXTREV-LONGCAL: deep K/V views exceed the default 16M-elem capture cap; allow them within half of free host RAM.
        const uint64_t av = get_available_host_ram_bytes();
        const uint64_t budget = (av > 0) ? av / 2u : (8ULL << 30);
        tape.set_capture_limits(16777216LL, budget);
        printf("[amp-kl-polish] DEPTH-SAMPLE tape: large-node capture budget %.2f GiB/sequence\n", (double) budget / 1073741824.0);
    }
    tape.set_enable_gdn_grad(opts.enable_gdn_grad);
    tape.set_strict_unhandled(opts.strict_tape);
    tape.set_parallel_logit_grad(true);
    tape.set_profile_first_seq(true);
    tape.set_need_linear_y_fn([&](const std::string & wn, const ggml_tensor * wt) -> bool {
        if (!opts.polish_row_scales || !wt || !ai4_v3_is_slab16_decode_type(wt->type) ||
            wt->ne[3] > 1 || wt->ne[0] <= 0 || wt->ne[1] <= 0 || (wt->ne[1] % 16) != 0) {
            return false;
        }
        if (is_param_skipped(wn)) return false;
        scales_requested_names.insert(wn);
        return true;
    });

    llama_context_params scp = llama_context_default_params();
    scp.n_ctx             = (uint32_t) max_ctx;
    scp.n_batch           = (uint32_t) seq_len;
    scp.n_ubatch          = (uint32_t) seq_len;
    scp.n_threads         = nt;
    scp.n_threads_batch   = nt;
    scp.type_k            = GGML_TYPE_F32; // Matches Pass A teacher & enables exact KV SET_ROWS/VIEW backprop!
    scp.type_v            = GGML_TYPE_F32;
    scp.sj_kvarn_bits_k   = 0;
    scp.sj_kvarn_bits_v   = 0;
    scp.op_offload        = false;
    scp.moe_cache_size    = SIZE_MAX;
    scp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    scp.cb_eval           = AmpReverseTape::eval_callback;
    scp.cb_eval_user_data = &tape;

    llama_context * sctx = llama_init_from_model(smodel, scp);
    if (!sctx) {
        scp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        sctx = llama_init_from_model(smodel, scp);
    }
    if (!sctx) {
        llama_model_free(smodel);
        sum.error_msg = "failed creating student context for KL polish";
        return sum;
    }

    std::unordered_map<std::string, NormParamState>     norm_params;
    std::unordered_map<std::string, NormParamState>     bias_params;
    std::unordered_map<std::string, RowScaleParamState> scale_params;

    tape.set_row_mul_fn([&](const std::string & wn, int64_t M) -> const float * {
        auto it = scale_params.find(wn);
        if (it == scale_params.end() || it->second.E != 1 || (int64_t) it->second.cur_mul.size() != M) return nullptr;
        return it->second.cur_mul.data();
    });

    const kld_topk::sampler_params val_sp = make_polish_sampler(opts);
    AmpKlPolishOptions kl_eval_opts = opts;
    kl_eval_opts.loss_type = AMP_POLISH_KL;
    kl_eval_opts.margin_w  = 0.0;
    AmpKlPolishOptions kl_mass_eval_opts = opts;
    kl_mass_eval_opts.loss_type = AMP_POLISH_KL_TOPK_MASS;
    kl_mass_eval_opts.margin_w  = 0.0;

    auto build_cuda_targets_for_seq = [&](const TeacherSeqCache & seq_in, int32_t n_tok_in, int32_t n_vocab_in,
                                          AmpReverseTape::CudaLogitTargets & out) -> bool {
        if (opts.loss_type == AMP_POLISH_SOFT_EAR20 || opts.margin_w > 0.0 || n_tok_in != (int32_t) seq_in.pos.size()) return false;
        out.n_tok        = n_tok_in;
        out.n_vocab      = n_vocab_in;
        out.mode         = (opts.loss_type == AMP_POLISH_KL_EAR100) ? 2
                         : (opts.loss_type == AMP_POLISH_EAR100 || opts.loss_type == AMP_POLISH_EAR50) ? 1 : 0;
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

        const kld_topk::sampler_params sp_loc = make_polish_sampler(opts);
        if (opts.loss_type == AMP_POLISH_SAMPLER_KL) out.inv_temp = 1.0 / sp_loc.temp;

        std::vector<int32_t> s_ids;
        std::vector<double>  s_probs;
        for (int32_t t = 0; t < n_tok_in; ++t) {
            const auto & tp = seq_in.pos[(size_t) t];
            out.offsets[(size_t) t] = (int32_t) out.ids.size();
            if (opts.loss_type == AMP_POLISH_KL) {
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
                if (m > 1024) return false; // sm_qs[1024] bound in amp_lumped_logit_grad_kernel
                for (int32_t i = 0; i < m; ++i) {
                    out.ids.push_back(tp.ids[(size_t) i]);
                    out.probs.push_back(tp.probs[(size_t) i]);
                }
                out.p_tail[(size_t) t] = (float) p_tail_m;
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
        out.token_w.clear();
        if (opts.tmask) {
            if (seq_in.tgt.size() != (size_t) n_tok_in) return false;
            out.token_w.resize((size_t) n_tok_in);
            for (int32_t t = 0; t < n_tok_in; ++t) out.token_w[(size_t) t] = seq_in.tgt[(size_t) t] ? tm_train_w : 0.0f;
        }
        return true;
    };

    // Precompute validation GPU metadata + teacher sampler distributions ONCE (reused across all val sweeps!)
    struct ValSeqPrecomp {
        bool                              gpu_ready = false;
        AmpReverseTape::CudaLogitTargets  loss_tg;
        std::vector<int32_t>              kl_offsets;
        std::vector<int32_t>              kl_ids;
        std::vector<float>                kl_probs;
        std::vector<float>                kl_p_tail;
        std::vector<float>                t_lshift50;
        std::vector<int32_t>              t_ids50;
        std::vector<int32_t>              t_n50;
        std::vector<kld_topk::sampler_dist> t_sdist;
    };
    std::vector<ValSeqPrecomp> val_pre(val_seqs.size());
    for (size_t vi = 0; vi < val_seqs.size(); ++vi) {
        const auto & vs = val_seqs[vi];
        auto & vp = val_pre[vi];
        vp.t_sdist.resize((size_t) seq_len);
        vp.kl_offsets.assign((size_t) seq_len + 1u, 0);
        vp.kl_p_tail.resize((size_t) seq_len, 0.0f);
        vp.t_lshift50.assign((size_t) seq_len * 50u, -1e30f);
        vp.t_ids50.assign((size_t) seq_len * 50u, 0);
        vp.t_n50.resize((size_t) seq_len, 0);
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
        }
        vp.kl_offsets[(size_t) seq_len] = (int32_t) vp.kl_ids.size();
        vp.gpu_ready = (val_sp.top_k <= 64) && build_cuda_targets_for_seq(vs, seq_len, n_vocab, vp.loss_tg);
        vp.loss_tg.token_w.clear(); // EXTREV-MTOKLOSS: validation masks positions in eval_val_metrics, not by weight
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

    auto eval_val_metrics = [&]() -> ValMetrics {
        ValMetrics vm;
        double loss_sum = 0.0, kl_sum = 0.0, kl_mass_sum = 0.0, ear50_sum = 0.0, sear_sum = 0.0;
        size_t n_pos = 0;
        uint64_t n_top1_ok = 0;
        uint64_t n_p90 = 0, flips_p90 = 0;
        std::vector<double> kl_vals;
        kl_vals.reserve(val_seqs.size() * (size_t) seq_len);
        common_batch vbatch(sctx);
        std::vector<const float *> lptrs((size_t) seq_len, nullptr);
        std::vector<double> stu_vals_d((size_t) std::max<int>(1, val_sp.top_k));
        for (size_t vi = 0; vi < val_seqs.size(); ++vi) {
            const auto & vs = val_seqs[vi];
            const auto & vp = val_pre[vi];
            llama_memory_clear(llama_get_memory(sctx), true);
            const int32_t n_pre = (int32_t) vs.prefix_toks.size();
            if (n_pre > 0 && !prefill_prefix(sctx, vbatch, vs.prefix_toks)) return vm;
            vbatch.clear();
            for (int32_t k = 0; k < seq_len; ++k) vbatch.add(vs.toks[(size_t) k], n_pre + k, 0, true);
            if (llama_process(sctx, LLAMA_PROCESS_TYPE_DECODE, vbatch.get()) != 0) return vm;
            for (int32_t k = 0; k < seq_len; ++k) {
                lptrs[(size_t) k] = llama_get_logits_ith(sctx, k);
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
                    bool ok_all = true;
                    for (int32_t k = 0; k < seq_len; ++k) {
                        if (vout.loss[(size_t) k] < 0.0 || vout.kl[(size_t) k] < 0.0) { ok_all = false; break; }
                        if (opts.tmask && !vs.tgt[(size_t) k]) continue; // EXTREV-MTOKLOSS: context position, not scored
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
                        if (!tp.probs.empty() && !tp.ids.empty() && (double) tp.probs[0] >= 0.90) {
                            ++n_p90;
                            if (q_top != tp.ids[0]) ++flips_p90;
                        }
                        const double kmv = (opts.loss_type == AMP_POLISH_KL_TOPK_MASS && opts.margin_w <= 0.0)
                            ? vout.loss[(size_t) k]
                            : amp_compute_polish_loss_and_grad(lptrs[(size_t) k], n_vocab, tp, kl_mass_eval_opts, nullptr);
                        if (kmv < 0.0) { ok_all = false; break; }
                        const double klv = vout.kl[(size_t) k];
                        loss_sum    += vout.loss[(size_t) k];
                        kl_sum      += klv;
                        kl_mass_sum += kmv;
                        kl_vals.push_back(klv);
                        ear50_sum   += vout.ear50[(size_t) k];
                        sear_sum    += kld_topk::sampler_ear(vp.t_sdist[(size_t) k], dq);
                        ++n_pos;
                    }
                    if (!ok_all) return vm;
                    gpu_val_ok = true;
                }
            }
#endif
            if (!gpu_val_ok) {
                for (int32_t k = 0; k < seq_len; ++k) {
                    if (opts.tmask && !vs.tgt[(size_t) k]) continue; // EXTREV-MTOKLOSS: context position, not scored
                    const float * lg = lptrs[(size_t) k];
                    const auto & tp = vs.pos[(size_t) k];
                    const double lv = amp_compute_polish_loss_and_grad(lg, n_vocab, tp, opts, nullptr);
                    if (lv < 0.0) return vm;
                    const double kv = (opts.loss_type == AMP_POLISH_KL && opts.margin_w <= 0.0)
                        ? lv
                        : amp_compute_polish_loss_and_grad(lg, n_vocab, tp, kl_eval_opts, nullptr);
                    if (kv < 0.0) return vm;
                    const double kmv = (opts.loss_type == AMP_POLISH_KL_TOPK_MASS && opts.margin_w <= 0.0)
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
                    if (!tp.probs.empty() && !tp.ids.empty() && (double) tp.probs[0] >= 0.90) {
                        ++n_p90;
                        if (q_top != tp.ids[0]) ++flips_p90;
                    }

                    loss_sum    += lv;
                    kl_sum      += kv;
                    kl_mass_sum += kmv;
                    kl_vals.push_back(kv);
                    ear50_sum   += e50;
                    sear_sum    += es;
                    ++n_pos;
                }
            }
        }
        if (n_pos == 0) return vm;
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
        vm.flip_p90_rate = (n_p90 > 0) ? ((double) flips_p90 / (double) n_p90) : 0.0;
        vm.n_p90         = n_p90;
        vm.ear50         = ear50_sum   / (double) n_pos;
        vm.sampler_ear   = sear_sum    / (double) n_pos;
        return vm;
    };

    auto fmt_p90 = [](double rate, uint64_t n90, char * buf, size_t cap) -> const char * {
        if (n90 == 0) std::snprintf(buf, cap, "N/A");
        else          std::snprintf(buf, cap, "%.3f%%", 100.0 * rate);
        return buf;
    };

    auto eval_guard_full_vocab_kl = [&]() -> double {
        if (guard_seqs.empty()) return 0.0;
        double kl_sum = 0.0;
        uint64_t n_toks = 0;
        std::vector<float> t_lg((size_t) n_vocab);
        for (const auto & gs : guard_seqs) {
            if (gs.teacher_logits_f16.size() != (size_t) seq_len * (size_t) n_vocab) continue;
            llama_memory_clear(llama_get_memory(sctx), true);
            llama_batch gb = llama_batch_init(seq_len, 0, 1);
            gb.n_tokens = seq_len;
            for (int32_t k = 0; k < seq_len; ++k) {
                gb.token[k]     = gs.toks[(size_t) k];
                gb.pos[k]       = k;
                gb.n_seq_id[k]  = 1;
                gb.seq_id[k][0] = 0;
                gb.logits[k]    = 1;
            }
            const int rc_g = llama_decode(sctx, gb);
            llama_batch_free(gb);
            if (rc_g != 0) return std::numeric_limits<double>::quiet_NaN();
            for (int32_t k = 0; k < seq_len; ++k) {
                const float * s_lg = llama_get_logits_ith(sctx, k);
                if (!s_lg) return std::numeric_limits<double>::quiet_NaN();
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(gs.teacher_logits_f16.data() + (size_t) k * (size_t) n_vocab), t_lg.data(), n_vocab);
                const double kl_t = amp_kl_full_vocab(t_lg.data(), s_lg, n_vocab);
                if (!std::isfinite(kl_t)) return std::numeric_limits<double>::quiet_NaN();
                kl_sum += kl_t;
                ++n_toks;
            }
        }
        return (n_toks > 0) ? (kl_sum / (double) n_toks) : std::numeric_limits<double>::quiet_NaN();
    };

    double guard_kl_before = 0.0;
    if (!guard_seqs.empty()) {
        guard_kl_before = eval_guard_full_vocab_kl();
        sum.guard_checked   = true;
        sum.guard_kl_before = guard_kl_before;
        sum.guard_kl_after  = guard_kl_before;
        printf("[amp-kl-polish] Initial general-domain TRUE full-vocab guard KL = %.6f (max allowed regress = +%.2f%%)\n",
               guard_kl_before, opts.guard_max_regress_pct);
    }

    const ValMetrics vm_before = eval_val_metrics();
    if (!vm_before.ok) {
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
    sum.n_val_p90              = vm_before.n_p90;
    sum.val_ear50_before       = vm_before.ear50;
    sum.val_sampler_ear_before = vm_before.sampler_ear;
    ValMetrics best_vm = vm_before;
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

    auto push_params_to_live = [&]() {
        for (auto & kv : norm_params) {
            auto & np = kv.second;
            encode_norm_f32_to_type(np.w.data(), np.K, np.dtype, np.host_buf);
            ggml_backend_tensor_set(np.live_tensor, np.host_buf.data(), 0, np.host_buf.size());
        }
        for (auto & kv : bias_params) {
            auto & bp = kv.second;
            encode_norm_f32_to_type(bp.w.data(), bp.K, bp.dtype, bp.host_buf);
            ggml_backend_tensor_set(bp.live_tensor, bp.host_buf.data(), 0, bp.host_buf.size());
        }
        for (auto & kv : scale_params) {
            auto & sp = kv.second;
            if (!sp.layout.valid || sp.d0_u16.empty()) continue;
            sp.cur_mul.resize((size_t) sp.tot_rows);
            for (int64_t r = 0; r < sp.tot_rows; ++r) {
                sp.cur_mul[(size_t) r] = std::exp(std::clamp(sp.delta[(size_t) r], -max_delta_clamp, max_delta_clamp));
            }
            const auto & mul = sp.cur_mul;
            bool patched_live = false;
#ifdef GGML_USE_CUDA
            if (!opts.cpu_only && sp.live_tensor->buffer && !ggml_backend_buffer_is_host(sp.live_tensor->buffer)) {
                patched_live = amp_yaqa_cuda_patch_v3_scales(
                    sp.live_tensor->data, sp.d0_u16.data(), mul.data(),
                    sp.layout.n_slabs, sp.layout.n_sp, sp.layout.slab_b, sp.layout.blk_b, sp.layout.hdr_kind);
            }
#endif
            if (!patched_live) {
                if (sp.live_tensor->buffer && ggml_backend_buffer_is_host(sp.live_tensor->buffer)) {
                    uint8_t * base = reinterpret_cast<uint8_t *>(sp.live_tensor->data);
                    for (int64_t g = 0; g < sp.layout.n_slabs; ++g) {
                        for (int64_t s = 0; s < sp.layout.n_sp; ++s) {
                            const uint16_t * d0 = sp.d0_u16.data() + (size_t) ((g * sp.layout.n_sp + s) * 16);
                            if (sp.layout.hdr_kind == 2) {
                                uint32_t * ds = reinterpret_cast<uint32_t *>(base + v3_scale_header_offset(sp.layout, g, s));
                                for (int r = 0; r < 16; ++r) {
                                    ds[r] = (ds[r] & 0xFFFF0000u) | (uint32_t) scale_fp16_u16(d0[r], mul[(size_t) (g * 16 + r)]);
                                }
                            } else {
                                uint16_t * dh = reinterpret_cast<uint16_t *>(base + v3_scale_header_offset(sp.layout, g, s));
                                for (int r = 0; r < 16; ++r) dh[r] = scale_fp16_u16(d0[r], mul[(size_t) (g * 16 + r)]);
                            }
                        }
                    }
                } else {
                    // Fallback for non-CUDA device buffers: patch only the FP16 scale headers
                    uint16_t dh[16];
                    uint32_t ds[16];
                    for (int64_t g = 0; g < sp.layout.n_slabs; ++g) {
                        for (int64_t s = 0; s < sp.layout.n_sp; ++s) {
                            const size_t off = v3_scale_header_offset(sp.layout, g, s);
                            const uint16_t * d0 = sp.d0_u16.data() + (size_t) ((g * sp.layout.n_sp + s) * 16);
                            if (sp.layout.hdr_kind == 2) {
                                ggml_backend_tensor_get(sp.live_tensor, ds, off, 64);
                                for (int r = 0; r < 16; ++r) {
                                    ds[r] = (ds[r] & 0xFFFF0000u) | (uint32_t) scale_fp16_u16(d0[r], mul[(size_t) (g * 16 + r)]);
                                }
                                ggml_backend_tensor_set(sp.live_tensor, ds, off, 64);
                            } else {
                                for (int r = 0; r < 16; ++r) dh[r] = scale_fp16_u16(d0[r], mul[(size_t) (g * 16 + r)]);
                                ggml_backend_tensor_set(sp.live_tensor, dh, off, 32);
                            }
                        }
                    }
                }
            }
        }
    };

    const float beta1 = 0.9f, beta2 = 0.999f, eps_adam = 1e-8f;
    const int32_t steps = std::max<int32_t>(1, opts.n_steps);
    const int32_t sps   = std::max<int32_t>(1, opts.seqs_per_step);
    size_t seq_cursor = 0;

    for (int32_t step = 1; step <= steps; ++step) {
        for (auto & kv : norm_params)  std::fill(kv.second.grad.begin(), kv.second.grad.end(), 0.0f);
        for (auto & kv : bias_params)  std::fill(kv.second.grad.begin(), kv.second.grad.end(), 0.0f);
        for (auto & kv : scale_params) std::fill(kv.second.grad.begin(), kv.second.grad.end(), 0.0f);

        double step_kl = 0.0;
        for (int32_t si = 0; si < sps; ++si) {
            const auto & seq = train_seqs[seq_cursor % train_seqs.size()];
            ++seq_cursor;

            AmpLogitGradFn grad_fn = [&](int32_t t, const float * lg, int32_t nv, float * gz) -> double {
                if (opts.tmask) {
                    if (!seq.tgt[(size_t) t]) {
                        if (gz) std::fill(gz, gz + nv, 0.0f);
                        return 0.0;
                    }
                    const double lt = amp_compute_polish_loss_and_grad(lg, nv, seq.pos[(size_t) t], opts, gz);
                    if (lt >= 0.0 && gz) {
                        for (int32_t v = 0; v < nv; ++v) gz[v] *= tm_train_w;
                    }
                    return lt >= 0.0 ? lt * (double) tm_train_w : lt;
                }
                return amp_compute_polish_loss_and_grad(lg, nv, seq.pos[(size_t) t], opts, gz);
            };

            tape.set_cuda_logit_targets_fn([&](int32_t n_tok_in, int32_t n_vocab_in, AmpReverseTape::CudaLogitTargets & out) -> bool {
                return build_cuda_targets_for_seq(seq, n_tok_in, n_vocab_in, out);
            });

            AmpBackwardHooks hooks;
            if (opts.polish_norms) {
                hooks.on_norm_weight = [&](const std::string & wn, const ggml_tensor * wt, const float * gw, int64_t K) {
                    if (is_param_skipped(wn)) return;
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
                        np.grad.assign((size_t) K, 0.0f);
                        np.m.assign((size_t) K, 0.0f);
                        np.v.assign((size_t) K, 0.0f);
                        it = norm_params.emplace(wn, std::move(np)).first;
                    }
                    for (int64_t c = 0; c < K; ++c) it->second.grad[(size_t) c] += gw[c];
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
                        it = bias_params.emplace(wn, std::move(bp)).first;
                    }
                    for (int64_t c = 0; c < K; ++c) it->second.grad[(size_t) c] += gb[c];
                };
            }
            auto get_or_init_scale_param = [&](const std::string & wn, const ggml_tensor * wt,
                                               int64_t M, int64_t K) -> RowScaleParamState * {
                if (is_param_skipped(wn)) return nullptr;
                if (!wt || !ai4_v3_is_slab16_decode_type(wt->type) || wt->ne[3] > 1 || M <= 0 || K <= 0 || (M % 16) != 0) {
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
                sp.tot_rows    = E * M;
                sp.K           = K;
                sp.layout      = compute_v3_scale_layout(wt->type, M, K, E);
                if (!sp.layout.valid) return nullptr;
                const size_t nb = ggml_nbytes(wt);
                if (nb != (size_t) sp.layout.n_slabs * sp.layout.slab_b) return nullptr;
                sp.d0_u16.resize((size_t) (sp.layout.n_slabs * sp.layout.n_sp * 16));
                auto extract_slab_range = [&](const uint8_t * src_buf, int64_t g_base, int64_t g_cnt) {
                    for (int64_t dg = 0; dg < g_cnt; ++dg) {
                        const int64_t g = g_base + dg;
                        for (int64_t s = 0; s < sp.layout.n_sp; ++s) {
                            uint16_t * dst_d0 = sp.d0_u16.data() + (size_t) ((g * sp.layout.n_sp + s) * 16);
                            const size_t d_off = (sp.layout.hdr_kind == 1 && ((s & 1) == 0)) ? 1664u : 0u;
                            const uint8_t * hdr_p = src_buf + (size_t) dg * sp.layout.slab_b + (size_t) s * sp.layout.blk_b + d_off;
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
                it = scale_params.emplace(wn, std::move(sp)).first;
                return &it->second;
            };

            if (opts.polish_row_scales) {
                hooks.on_linear = [&](const std::string & wn, const ggml_tensor * wt,
                                      const float *, const float * Y, const float * G,
                                      int64_t T, int64_t M, int64_t K) {
                    if (!Y || !G || wt->ne[2] > 1) return;
                    RowScaleParamState * sp = get_or_init_scale_param(wn, wt, M, K);
                    if (!sp || sp->E != 1) return;
                    // Exact log-scale gradient: dL/d(delta_r) = sum_t G[t, r] * Y[t, r]
                    auto & gvec = sp->grad;
                    if (nt > 1 && T * M >= 262144LL) {
                        const int use_t = std::min<int>(nt, (int) ((M + 255) / 256));
                        std::vector<std::thread> workers;
                        workers.reserve((size_t) use_t);
                        for (int tid = 0; tid < use_t; ++tid) {
                            const int64_t r0 = (M * tid) / use_t;
                            const int64_t r1 = (M * (tid + 1)) / use_t;
                            workers.emplace_back([&, r0, r1]() {
                                for (int64_t t = 0; t < T; ++t) {
                                    const float * gt = G + (size_t) t * (size_t) M;
                                    const float * yt = Y + (size_t) t * (size_t) M;
                                    for (int64_t r = r0; r < r1; ++r) gvec[(size_t) r] += gt[r] * yt[r];
                                }
                            });
                        }
                        for (auto & th : workers) th.join();
                    } else {
                        for (int64_t t = 0; t < T; ++t) {
                            const float * gt = G + (size_t) t * (size_t) M;
                            const float * yt = Y + (size_t) t * (size_t) M;
                            for (int64_t r = 0; r < M; ++r) gvec[(size_t) r] += gt[r] * yt[r];
                        }
                    }
                };
                hooks.on_moe_linear = [&](const std::string & wn, const ggml_tensor * wt,
                                          int32_t expert_idx, const float *, const float * Y_ex, const float * G_ex,
                                          int64_t ns, int64_t M, int64_t K) {
                    if (!Y_ex || !G_ex || ns <= 0 || !wt || wt->ne[2] < 1) return;
                    RowScaleParamState * sp = get_or_init_scale_param(wn, wt, M, K);
                    if (!sp || expert_idx < 0 || expert_idx >= sp->E || sp->M != M || sp->K != K) return;
                    float * g_exp = sp->grad.data() + (size_t) expert_idx * (size_t) M;
                    for (int64_t s = 0; s < ns; ++s) {
                        const float * gs = G_ex + (size_t) s * (size_t) M;
                        const float * ys = Y_ex + (size_t) s * (size_t) M;
                        for (int64_t r = 0; r < M; ++r) g_exp[r] += gs[r] * ys[r];
                    }
                };
            }

            std::string terr;
            const llama_token * ptoks = seq.prefix_toks.empty() ? nullptr : seq.prefix_toks.data();
            const int32_t npref = (int32_t) seq.prefix_toks.size();
            const double kl = tape.run_sequence_backward(sctx, seq.toks.data(), seq_len, grad_fn, hooks, &terr, ptoks, npref);
            if (kl < 0.0) {
                llama_free(sctx); llama_model_free(smodel);
                sum.error_msg = "KL polish backward failed at step " + std::to_string(step) + ": " + terr;
                return sum;
            }
            step_kl += kl;
        }
        if (step == 1) {
            if (!scales_requested_names.empty()) {
                sum.n_scales_requested = (uint32_t) scales_requested_names.size();
            }
            if (opts.strict_tape) {
                if (opts.polish_row_scales) {
                    for (const std::string & wn : scales_requested_names) {
                        if (scale_params.find(wn) == scale_params.end()) {
                            llama_free(sctx); llama_model_free(smodel);
                            sum.error_msg = "KL polish requested row scales for '" + wn + "' but captured 0 gradients";
                            return sum;
                        }
                    }
                    if (sum.n_scales_requested > 0 && scale_params.empty()) {
                        llama_free(sctx); llama_model_free(smodel);
                        sum.error_msg = "KL polish found eligible AmpInt+ tensors but captured 0 row-scale gradients";
                        return sum;
                    }
                }
                if (opts.polish_norms && sum.n_norms_requested > 0 && norm_params.empty()) {
                    llama_free(sctx); llama_model_free(smodel);
                    sum.error_msg = "KL polish found eligible norm tensors but captured 0 norm gradients";
                    return sum;
                }
                if (opts.polish_biases && static_non_router_biases_eligible > 0 && bias_params.empty()) {
                    llama_free(sctx); llama_model_free(smodel);
                    sum.error_msg = "KL polish found eligible differentiable bias tensors but captured 0 bias gradients";
                    return sum;
                }
            }
        }
        step_kl /= (double) sps;

        // Cosine learning rate decay + AdamW with L2 anchor
        const double cos_f = 0.5 * (1.0 + std::cos(3.14159265358979323846 * (double) (step - 1) / (double) std::max(1, steps)));
        const double lr_n  = opts.lr_norms  * (0.1 + 0.9 * cos_f);
        const double lr_s  = opts.lr_scales * (0.1 + 0.9 * cos_f);
        const float bc1 = 1.0f - std::pow(beta1, (float) step);
        const float bc2 = 1.0f - std::pow(beta2, (float) step);
        const float inv_toks = 1.0f / (float) (sps * seq_len);

        for (auto & kv : norm_params) {
            auto & np = kv.second;
            amp_apply_norm_adam_step(
                np.w0, np.w, np.delta, np.grad, np.m, np.v,
                inv_toks, (float) opts.l2_anchor, (float) lr_n,
                beta1, beta2, bc1, bc2, eps_adam, max_delta_clamp, norm_mult_mode);
        }
        for (auto & kv : bias_params) {
            auto & bp = kv.second;
            amp_apply_norm_adam_step(
                bp.w0, bp.w, bp.delta, bp.grad, bp.m, bp.v,
                inv_toks, (float) opts.l2_anchor, (float) lr_n,
                beta1, beta2, bc1, bc2, eps_adam, max_delta_clamp, /*mult_mode=*/false);
        }
        for (auto & kv : scale_params) {
            auto & sp = kv.second;
            for (int64_t r = 0; r < sp.tot_rows; ++r) {
                const float g = std::clamp(sp.grad[(size_t) r] * inv_toks + (float) opts.l2_anchor * sp.delta[(size_t) r], -1.0f, 1.0f);
                sp.m[(size_t) r] = beta1 * sp.m[(size_t) r] + (1.0f - beta1) * g;
                sp.v[(size_t) r] = beta2 * sp.v[(size_t) r] + (1.0f - beta2) * g * g;
                const float mh = sp.m[(size_t) r] / bc1;
                const float vh = sp.v[(size_t) r] / bc2;
                sp.delta[(size_t) r] = std::clamp(sp.delta[(size_t) r] - (float) lr_s * mh / (std::sqrt(vh) + eps_adam), -max_delta_clamp, max_delta_clamp);
            }
        }

        push_params_to_live();

        const int32_t val_ev = std::max<int32_t>(1, opts.val_every);
        const bool do_val = (step % val_ev == 0) || (step == steps);
        if (do_val) {
            const ValMetrics vm = eval_val_metrics();
            const bool kl_ok = amp_polish_val_kl_ok(vm.kl, vm_before.kl, opts.guard_val_kl, opts.guard_val_kl_tol);
            if (vm.ok && kl_ok && vm.loss < best_vm.loss) {
                best_vm = vm;
                for (auto & kv : norm_params)  kv.second.best_w     = kv.second.w;
                for (auto & kv : bias_params)  kv.second.best_w     = kv.second.w;
                for (auto & kv : scale_params) kv.second.best_delta = kv.second.delta;
            }
            const double red_pct = (vm_before.loss > 1e-12) ? (100.0 * (vm_before.loss - best_vm.loss) / vm_before.loss) : 0.0;
            char p90_buf[32];
            printf("[amp-kl-polish] Step %2d/%2d | train_loss=%.6f | val_loss=%.6f (best=%.6f, %.1f%%) | val_KL256+tail=%.6f | KL_mass=%.6f | top1=%.2f%% | trim1=%.6f | flip_p90=%s | EAR@50=%.2f%% | sampEAR=%.2f%%%s\n",
                   step, steps, step_kl, vm.loss, best_vm.loss, red_pct,
                   vm.kl, vm.kl_mass, 100.0 * vm.top1_agree, vm.trim1_kl,
                   fmt_p90(vm.flip_p90_rate, vm.n_p90, p90_buf, sizeof(p90_buf)),
                   100.0 * vm.ear50, 100.0 * vm.sampler_ear,
                   kl_ok ? "" : " [KL-GUARD REJECT]");
            fflush(stdout);
        }
        if (opts.progress_cb) {
            opts.progress_cb("kl-polish", (double) step / (double) steps,
                             "step " + std::to_string(step) + "/" + std::to_string(steps) +
                             " best_loss=" + std::to_string(best_vm.loss));
        }
    }

    double chosen_alpha = 1.0;
    bool guard_passed = true;
    const bool final_kl_ok = amp_polish_val_kl_ok(best_vm.kl, vm_before.kl, opts.guard_val_kl, opts.guard_val_kl_tol);
    if (!guard_seqs.empty() && best_vm.loss < vm_before.loss - 1e-6 && final_kl_ok) {
        // Post-FP16-rounding TRUE full-vocab general-domain guard with alpha-blend sweep {1.0, 0.75, 0.5}
        auto eval_alpha_after_fp16 = [&](double alpha) -> double {
            const float af = (float) alpha;
            for (auto & kv : norm_params) {
                auto & np = kv.second;
                for (int64_t i = 0; i < np.K; ++i) np.w[(size_t) i] = np.w0[(size_t) i] + af * (np.best_w[(size_t) i] - np.w0[(size_t) i]);
            }
            for (auto & kv : bias_params) {
                auto & bp = kv.second;
                for (int64_t i = 0; i < bp.K; ++i) bp.w[(size_t) i] = bp.w0[(size_t) i] + af * (bp.best_w[(size_t) i] - bp.w0[(size_t) i]);
            }
            for (auto & kv : scale_params) {
                auto & sp = kv.second;
                for (int64_t r = 0; r < sp.tot_rows; ++r) sp.delta[(size_t) r] = af * sp.best_delta[(size_t) r];
            }
            push_params_to_live();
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
    llama_free(sctx);
    llama_model_free(smodel);

    sum.n_norms_captured  = (uint32_t) norm_params.size();
    sum.n_biases_captured = (uint32_t) bias_params.size();
    sum.n_scales_captured = (uint32_t) scale_params.size();
    if (!scales_requested_names.empty()) {
        sum.n_scales_requested = (uint32_t) scales_requested_names.size();
    }

    sum.val_loss_after         = best_vm.loss;
    sum.val_kl_after           = best_vm.kl;
    sum.val_kl_mass_after      = best_vm.kl_mass;
    sum.val_top1_agree_after   = best_vm.top1_agree;
    sum.val_trim1_kl_after     = best_vm.trim1_kl;
    sum.val_flip_p90_after     = best_vm.flip_p90_rate;
    sum.val_ear50_after        = best_vm.ear50;
    sum.val_sampler_ear_after  = best_vm.sampler_ear;
    sum.kl_reduction_pct       = (vm_before.loss > 1e-12) ? (100.0 * (vm_before.loss - best_vm.loss) / vm_before.loss) : 0.0;

    // Strict Revert-If-Worse Guard: only patch GGUF if held-out validation loss strictly improved, KL stayed within guard tolerance, AND general-domain full-vocab guard passed!
    if (best_vm.loss < vm_before.loss - 1e-6 && final_kl_ok && guard_passed) {
        const float af = (float) chosen_alpha;
        std::unordered_map<std::string, std::vector<uint8_t>> patched_norms;
        std::unordered_map<std::string, ScaleHeaderPatch>     patched_scales;
        for (const auto & kv : norm_params) {
            const auto & np = kv.second;
            std::vector<float> blended((size_t) np.K);
            for (int64_t i = 0; i < np.K; ++i) blended[(size_t) i] = np.w0[(size_t) i] + af * (np.best_w[(size_t) i] - np.w0[(size_t) i]);
            std::vector<uint8_t> buf;
            encode_norm_f32_to_type(blended.data(), np.K, np.dtype, buf);
            patched_norms[np.name] = std::move(buf);
            ++sum.n_norms_patched;
        }
        for (const auto & kv : bias_params) {
            const auto & bp = kv.second;
            std::vector<float> blended((size_t) bp.K);
            for (int64_t i = 0; i < bp.K; ++i) blended[(size_t) i] = bp.w0[(size_t) i] + af * (bp.best_w[(size_t) i] - bp.w0[(size_t) i]);
            std::vector<uint8_t> buf;
            encode_norm_f32_to_type(blended.data(), bp.K, bp.dtype, buf);
            patched_norms[bp.name] = std::move(buf);
            ++sum.n_biases_patched;
        }
        for (const auto & kv : scale_params) {
            const auto & sp = kv.second;
            if (!sp.layout.valid || sp.d0_u16.empty()) continue;
            ScaleHeaderPatch shp;
            shp.layout = sp.layout;
            bool any_changed = false;
            for (int64_t r = 0; r < sp.tot_rows; ++r) {
                if (std::fabs(af * sp.best_delta[(size_t) r]) > 1e-7f) any_changed = true;
            }
            amp_polish_round_tied_row_scales_fp16(
                sp.d0_u16, sp.best_delta, sp.layout.n_slabs, sp.layout.n_sp,
                af, max_delta_clamp, shp.d_new_u16);
            patched_scales[sp.name] = std::move(shp);
            ++sum.n_tensors_scaled;
            if (any_changed) ++sum.n_scales_updated;
        }
        const std::vector<std::string> & split_targets = s_src.base_split_paths.empty()
            ? std::vector<std::string>{ opts.student_gguf_path }
            : s_src.base_split_paths;
        for (const std::string & split_path : split_targets) {
            std::string perr;
            if (!patch_gguf_tensors_atomic(split_path, patched_norms, patched_scales, &perr)) {
                sum.error_msg = perr;
                return sum;
            }
        }
        sum.applied = true;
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
