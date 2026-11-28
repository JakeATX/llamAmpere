// Per-op 1-card vs 2-card (-sm tensor) numerical diff tool for TSPMAX-B2.
// Runs ONE ubatch (default T=512, wiki text, -c 2048 -b 2048 -ub 512 -fa on) sequentially on:
//   1) 1 card  (GPU0, LLAMA_SPLIT_MODE_NONE)
//   2) 2 cards (Meta(GPU0, GPU1), LLAMA_SPLIT_MODE_TENSOR)
// Reassembles split tensors on the host via ggml_backend_tensor_get (never splitting a
// Meta graph at a PARTIAL node: PARTIAL MUL_MAT outputs such as linear_attn_out-N,
// attn_output-N, and ffn_out-N are reconstructed immediately after their AllReduce at the
// consuming residual ADD as add_host - residual_host on both 1-card and 2-card).
//
// Prints per named tensor (attn_norm-N, linear_attn_out-N, attn_output-N, attn_residual-N,
// ffn_out-N, l_out-N, result_norm, result_output, plus every safe MUL_MAT output) rel_rms
// and max_abs vs 1 card in graph order, and highlights the FIRST tensor with rel_rms > thresh
// together with its op, src types, and split axis.
//
// Also runs a clean no-callback baseline pass first; in --mode auto (default), if full-op
// callback graph-cutting masks a cross-op fusion bug (e.g. prefill-glue) and drops
// result_output KLD by >5x vs the uncut baseline, automatically runs a layer-boundary pass
// (l_out-N, result_norm, result_output only) keeping every intra-layer fusion intact.
//
// Exits 77 if fewer than 2 GPU devices are found.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

enum CaptureMode {
    MODE_OFF   = 0,
    MODE_LAYER = 1,
    MODE_NAMED = 2,
    MODE_FULL  = 3,
};

struct DiffStats {
    double   max_abs = 0.0;
    double   rms     = 0.0;
    double   rel_rms = 0.0;
    uint64_t bitdiff = 0;
};

struct KldStats {
    double mean_kld = 0.0;
    double max_kld  = 0.0;
    double same_top = 0.0;
};

static DiffStats compare_f32(const std::vector<float> & ref, const std::vector<float> & test) {
    DiffStats st{};
    const size_t n = std::min(ref.size(), test.size());
    if (n == 0) {
        return st;
    }
    double sum_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float a = ref[i];
        const float b = test[i];
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a, sizeof(ua));
        std::memcpy(&ub, &b, sizeof(ub));
        if (ua != ub) {
            st.bitdiff++;
        }
        const double d = (double) a - (double) b;
        const double ad = std::fabs(d);
        if (std::isnan(d) || std::isinf(d)) {
            st.max_abs = std::numeric_limits<double>::infinity();
        } else if (ad > st.max_abs) {
            st.max_abs = ad;
        }
        sum_sq += d * d;
        ref_sq += (double) a * (double) a;
    }
    st.rms = std::sqrt(sum_sq / (double) n);
    const double ref_rms = std::sqrt(ref_sq / (double) n);
    st.rel_rms = ref_rms > 0.0 ? (st.rms / ref_rms) : st.rms;
    return st;
}

static KldStats compute_kld(const std::vector<float> & ref, const std::vector<float> & test, int64_t V, int64_t T) {
    KldStats ks{};
    if (V <= 0 || T <= 0 || ref.size() < (size_t) (V * T) || test.size() < (size_t) (V * T)) {
        return ks;
    }
    double sum_kld = 0.0;
    int64_t top_eq = 0;
    for (int64_t t = 0; t < T; ++t) {
        const float * r = ref.data()  + t * V;
        const float * q = test.data() + t * V;
        float mr = r[0], mq = q[0];
        int64_t ar = 0, aq = 0;
        for (int64_t v = 1; v < V; ++v) {
            if (r[v] > mr) { mr = r[v]; ar = v; }
            if (q[v] > mq) { mq = q[v]; aq = v; }
        }
        if (ar == aq) {
            top_eq++;
        }
        double zr = 0.0, zq = 0.0;
        for (int64_t v = 0; v < V; ++v) {
            zr += std::exp((double) r[v] - (double) mr);
            zq += std::exp((double) q[v] - (double) mq);
        }
        const double lzr = std::log(zr);
        const double lzq = std::log(zq);
        double kld = 0.0;
        for (int64_t v = 0; v < V; ++v) {
            const double lpr = (double) r[v] - (double) mr - lzr;
            const double lpq = (double) q[v] - (double) mq - lzq;
            const double pr  = std::exp(lpr);
            if (pr > 0.0) {
                kld += pr * (lpr - lpq);
            }
        }
        sum_kld += kld;
        if (kld > ks.max_kld) {
            ks.max_kld = kld;
        }
    }
    ks.mean_kld = sum_kld / (double) T;
    ks.same_top = 100.0 * (double) top_eq / (double) T;
    return ks;
}

static bool starts_with(const std::string & s, const char * pfx) {
    const size_t n = std::strlen(pfx);
    return s.size() >= n && s.compare(0, n, pfx) == 0;
}

static bool ends_with(const std::string & s, const char * sfx) {
    const size_t n = std::strlen(sfx);
    return s.size() >= n && s.compare(s.size() - n, n, sfx) == 0;
}

static int parse_layer_suffix(const std::string & name) {
    const size_t dash = name.rfind('-');
    if (dash == std::string::npos || dash + 1 >= name.size()) {
        return -1;
    }
    for (size_t i = dash + 1; i < name.size(); ++i) {
        if (name[i] < '0' || name[i] > '9') {
            return -1;
        }
    }
    return std::atoi(name.c_str() + dash + 1);
}

static bool is_axis0_weight_name(const char * wname) {
    if (!wname || !wname[0]) {
        return false;
    }
    const std::string s(wname);
    return ends_with(s, ".attn_output.weight")   ||
           ends_with(s, ".attn_output_b.weight") ||
           ends_with(s, ".ssm_out.weight")       ||
           ends_with(s, ".ffn_down.weight")      ||
           ends_with(s, ".ffn_down_par.weight")  ||
           ends_with(s, ".ffn_down_exps.weight") ||
           ends_with(s, ".ffn_down_shexp.weight");
}

static bool is_partial_mul_mat(const ggml_tensor * t) {
    if (t == nullptr) {
        return false;
    }
    if (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    ggml_backend_meta_split_state t_ss{};
    if (ggml_backend_meta_get_tensor_split_state(t, &t_ss, nullptr) &&
            t_ss.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
        return true;
    }
    if (t->src[0] != nullptr && is_axis0_weight_name(t->src[0]->name)) {
        return true;
    }
    const std::string nm(t->name);
    return starts_with(nm, "linear_attn_out-") ||
           starts_with(nm, "attn_output-")     ||
           starts_with(nm, "ffn_out-")         ||
           starts_with(nm, "ffn_par_out-");
}

// Describes how Meta packs a segmented/repeated AXIS_1 weight's MUL_MAT AXIS_0 output
// into device-contiguous spans when handle_mul_mat flattens n_segments=1, nr[0]=1.
struct Axis0SegLayout {
    bool     valid      = false;
    size_t   n_devs     = 0;
    uint32_t n_segments = 0;
    uint32_t nr[16]     = {};
    int64_t  ne[16 * GGML_BACKEND_META_MAX_DEVICES] = {};
    int64_t  dev_len[GGML_BACKEND_META_MAX_DEVICES] = {};
    int64_t  total_ne0  = 0;
};

static bool validate_axis0_layout(Axis0SegLayout & lay, int64_t expected_ne0) {
    lay.valid = false;
    lay.total_ne0 = 0;
    if (lay.n_devs == 0 || lay.n_devs > GGML_BACKEND_META_MAX_DEVICES ||
            lay.n_segments == 0 || lay.n_segments > 16 || expected_ne0 <= 0) {
        return false;
    }
    for (size_t j = 0; j < lay.n_devs; ++j) {
        lay.dev_len[j] = 0;
    }
    for (uint32_t s = 0; s < lay.n_segments; ++s) {
        if (lay.nr[s] == 0) {
            return false;
        }
        for (size_t j = 0; j < lay.n_devs; ++j) {
            const int64_t len = lay.ne[s * lay.n_devs + j];
            if (len < 0) {
                return false;
            }
            const int64_t add = len * (int64_t) lay.nr[s];
            lay.dev_len[j] += add;
            lay.total_ne0  += add;
        }
    }
    lay.valid = (lay.total_ne0 == expected_ne0);
    return lay.valid;
}

// Forward permutation: 1-card logical order -> Meta flat AXIS_0 get_tensor device-packed order.
static std::vector<float> pack_meta_axis0_layout(
        const std::vector<float> & logical, const Axis0SegLayout & lay, size_t ne0, size_t nrows) {
    std::vector<float> packed(logical.size());
    size_t dev_base[GGML_BACKEND_META_MAX_DEVICES] = {};
    size_t acc = 0;
    for (size_t j = 0; j < lay.n_devs; ++j) {
        dev_base[j] = acc;
        acc += (size_t) lay.dev_len[j];
    }
    for (size_t row = 0; row < nrows; ++row) {
        const float * src_row = logical.data() + row * ne0;
        float       * dst_row = packed.data()  + row * ne0;
        size_t dev_off[GGML_BACKEND_META_MAX_DEVICES];
        for (size_t j = 0; j < lay.n_devs; ++j) {
            dev_off[j] = dev_base[j];
        }
        size_t src_off = 0;
        for (uint32_t s = 0; s < lay.n_segments; ++s) {
            for (uint32_t r = 0; r < lay.nr[s]; ++r) {
                for (size_t j = 0; j < lay.n_devs; ++j) {
                    const size_t len = (size_t) lay.ne[s * lay.n_devs + j];
                    if (len > 0) {
                        std::memcpy(dst_row + dev_off[j], src_row + src_off, len * sizeof(float));
                        src_off    += len;
                        dev_off[j] += len;
                    }
                }
            }
        }
    }
    return packed;
}

// Inverse permutation: Meta flat AXIS_0 get_tensor device-packed order -> 1-card logical order.
static std::vector<float> uninterleave_axis0_layout(
        const std::vector<float> & packed, const Axis0SegLayout & lay, size_t ne0, size_t nrows) {
    std::vector<float> logical(packed.size());
    size_t dev_base[GGML_BACKEND_META_MAX_DEVICES] = {};
    size_t acc = 0;
    for (size_t j = 0; j < lay.n_devs; ++j) {
        dev_base[j] = acc;
        acc += (size_t) lay.dev_len[j];
    }
    for (size_t row = 0; row < nrows; ++row) {
        const float * src_row = packed.data()  + row * ne0;
        float       * dst_row = logical.data() + row * ne0;
        size_t dev_off[GGML_BACKEND_META_MAX_DEVICES];
        for (size_t j = 0; j < lay.n_devs; ++j) {
            dev_off[j] = dev_base[j];
        }
        size_t dst_off = 0;
        for (uint32_t s = 0; s < lay.n_segments; ++s) {
            for (uint32_t r = 0; r < lay.nr[s]; ++r) {
                for (size_t j = 0; j < lay.n_devs; ++j) {
                    const size_t len = (size_t) lay.ne[s * lay.n_devs + j];
                    if (len > 0) {
                        std::memcpy(dst_row + dst_off, src_row + dev_off[j], len * sizeof(float));
                        dst_off    += len;
                        dev_off[j] += len;
                    }
                }
            }
        }
    }
    return logical;
}

static bool is_axis0_preserving_op(enum ggml_op op) {
    switch (op) {
        case GGML_OP_UNARY:
        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
        case GGML_OP_GLU:
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return true;
        default:
            return false;
    }
}

// Query live Meta split state to detect AXIS_0 outputs whose producing AXIS_1 weight had
// n_segments != 1 || nr[0] != 1, flattened by handle_mul_mat so get_tensor read device-packed rows.
static bool resolve_packed_axis0_layout(const ggml_tensor * t, Axis0SegLayout & out) {
    out = {};
    if (t == nullptr) {
        return false;
    }
    ggml_backend_meta_split_state t_ss{};
    size_t n_devs = 0;
    if (!ggml_backend_meta_get_tensor_split_state(t, &t_ss, &n_devs)) {
        return false;
    }
    // Only un-interleave when get_tensor took its flat branch (n_segments==1 && nr[0]==1).
    if (t_ss.axis != GGML_BACKEND_SPLIT_AXIS_0 || t_ss.n_segments != 1 || t_ss.nr[0] != 1 || n_devs < 2) {
        return false;
    }

    const ggml_tensor * cur = t;
    for (int depth = 0; depth < 4 && cur != nullptr; ++depth) {
        if (cur->op == GGML_OP_MUL_MAT || cur->op == GGML_OP_MUL_MAT_ID) {
            const ggml_tensor * w = cur->src[0];
            if (w == nullptr) {
                return false;
            }
            ggml_backend_meta_split_state w_ss{};
            size_t w_ndevs = 0;
            if (!ggml_backend_meta_get_tensor_split_state(w, &w_ss, &w_ndevs) || w_ndevs != n_devs) {
                return false;
            }
            if (w_ss.axis != GGML_BACKEND_SPLIT_AXIS_1 || (w_ss.n_segments == 1 && w_ss.nr[0] == 1)) {
                return false;
            }
            Axis0SegLayout lay{};
            lay.n_devs     = n_devs;
            lay.n_segments = w_ss.n_segments;
            for (uint32_t s = 0; s < w_ss.n_segments && s < 16; ++s) {
                lay.nr[s] = w_ss.nr[s];
                for (size_t j = 0; j < n_devs && j < GGML_BACKEND_META_MAX_DEVICES; ++j) {
                    lay.ne[s * n_devs + j] = w_ss.ne[s * n_devs + j];
                }
            }
            if (!validate_axis0_layout(lay, t->ne[0])) {
                return false;
            }
            for (size_t j = 0; j < n_devs; ++j) {
                if (lay.dev_len[j] != t_ss.ne[j]) {
                    return false;
                }
            }
            out = lay;
            return true;
        }
        if (is_axis0_preserving_op(cur->op) && cur->src[0] != nullptr && cur->src[0]->ne[0] == cur->ne[0]) {
            cur = cur->src[0];
            continue;
        }
        break;
    }
    return false;
}

static std::string live_layout_kind_name(const ggml_tensor * t, const Axis0SegLayout & lay) {
    if (t != nullptr && (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && t->src[0] != nullptr) {
        const std::string w(t->src[0]->name);
        if (ends_with(w, ".attn_qkv.weight") && lay.n_segments == 1) {
            return "axis0_seg_1x" + std::to_string(lay.nr[0]) + "_qkv";
        }
        if ((ends_with(w, ".ssm_alpha.weight") || ends_with(w, ".ssm_beta.weight")) && lay.n_segments == 1) {
            return "axis0_seg_1x" + std::to_string(lay.nr[0]) + "_alpha_beta";
        }
        if (ends_with(w, ".attn_gate.weight") && lay.n_segments == 1) {
            return "axis0_seg_1x" + std::to_string(lay.nr[0]) + "_gate";
        }
        if (ends_with(w, ".ffn_gate_up.weight") && lay.n_segments == 1) {
            return "axis0_seg_1x" + std::to_string(lay.nr[0]) + "_gate_up";
        }
    }
    if (lay.n_segments == 1) {
        return "axis0_seg_1x" + std::to_string(lay.nr[0]) + "_ne" + std::to_string(lay.total_ne0);
    }
    return "axis0_seg_" + std::to_string(lay.n_segments) + "s_ne" + std::to_string(lay.total_ne0);
}

// Classify a 1-card tensor's simulated 2-card split layout for --self-check-1card.
static std::string classify_1card_sim_layout(const ggml_tensor * t, Axis0SegLayout & lay) {
    lay = {};
    if (t == nullptr) {
        return "other";
    }
    if (is_partial_mul_mat(t)) {
        return "partial_post_ar";
    }
    if (t->op == GGML_OP_GET_ROWS) {
        return "single";
    }
    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
        const int64_t ne0 = t->ne[0];
        if (t->src[0] != nullptr && t->src[0]->name[0] != '\0') {
            const std::string w(t->src[0]->name);
            auto make_rep = [&](uint32_t nr) -> bool {
                if (ne0 <= 0 || ne0 % (int64_t) (2 * nr) != 0) {
                    return false;
                }
                lay.n_devs     = 2;
                lay.n_segments = 1;
                lay.nr[0]      = nr;
                lay.ne[0]      = ne0 / (int64_t) (2 * nr);
                lay.ne[1]      = ne0 / (int64_t) (2 * nr);
                return validate_axis0_layout(lay, ne0);
            };
            if (ends_with(w, ".attn_qkv.weight") && make_rep(5)) {
                return "axis0_seg_1x5_qkv";
            }
            if ((ends_with(w, ".ssm_alpha.weight") || ends_with(w, ".ssm_beta.weight")) && make_rep(3)) {
                return "axis0_seg_1x3_alpha_beta";
            }
            if (ends_with(w, ".attn_gate.weight") && make_rep(3)) {
                return "axis0_seg_1x3_gate";
            }
            if (ends_with(w, ".ffn_gate_up.weight") && make_rep(2)) {
                return "axis0_seg_1x2_gate_up";
            }
            if (w == "output.weight" || ends_with(w, ".attn_q.weight") || ends_with(w, ".attn_k.weight") ||
                    ends_with(w, ".attn_v.weight") || ends_with(w, ".ffn_gate.weight") ||
                    ends_with(w, ".ffn_up.weight") || ends_with(w, ".ssm_ba.weight") ||
                    ends_with(w, ".ffn_gate_exps.weight") || ends_with(w, ".ffn_up_exps.weight") ||
                    ends_with(w, ".ffn_gate_shexp.weight") || ends_with(w, ".ffn_up_shexp.weight")) {
                lay.n_devs     = 2;
                lay.n_segments = 1;
                lay.nr[0]      = 1;
                lay.ne[0]      = ne0 / 2;
                lay.ne[1]      = ne0 - ne0 / 2;
                validate_axis0_layout(lay, ne0);
                return "axis0_plain";
            }
        }
        return "mirrored";
    }
    return "mirrored";
}

// Startup deterministic synthetic proof for pack -> uninterleave across all split kinds.
static bool run_synthetic_layout_checks() {
    struct Case {
        const char * name;
        size_t       n_devs;
        uint32_t     n_segments;
        uint32_t     nr[4];
        int64_t      ne[8];
        bool         expect_scrambled;
    };
    const Case cases[] = {
        { "axis0_plain",              2, 1, { 1, 0, 0, 0 }, { 8192, 9216,   0,   0, 0, 0, 0, 0 }, false },
        { "axis0_seg_1x5_qkv",        2, 1, { 5, 0, 0, 0 }, { 1024, 1024,   0,   0, 0, 0, 0, 0 }, true  },
        { "axis0_seg_1x3_alpha_beta", 2, 1, { 3, 0, 0, 0 }, {    8,    8,   0,   0, 0, 0, 0, 0 }, true  },
        { "axis0_seg_1x3_gate",       2, 1, { 3, 0, 0, 0 }, { 1024, 1024,   0,   0, 0, 0, 0, 0 }, true  },
        { "axis0_multiseg_2",         2, 2, { 1, 2, 0, 0 }, { 1024, 1024, 512, 512, 0, 0, 0, 0 }, true  },
        { "axis0_seg_asym_rot",       2, 2, { 2, 1, 0, 0 }, {  640,  384, 256, 768, 0, 0, 0, 0 }, true  },
    };

    const size_t nrows = 4;
    bool all_ok = true;
    for (const Case & c : cases) {
        Axis0SegLayout lay{};
        lay.n_devs     = c.n_devs;
        lay.n_segments = c.n_segments;
        int64_t expected_ne0 = 0;
        for (uint32_t s = 0; s < c.n_segments; ++s) {
            lay.nr[s] = c.nr[s];
            for (size_t j = 0; j < c.n_devs; ++j) {
                lay.ne[s * c.n_devs + j] = c.ne[s * c.n_devs + j];
                expected_ne0 += c.ne[s * c.n_devs + j] * (int64_t) c.nr[s];
            }
        }
        const bool valid = validate_axis0_layout(lay, expected_ne0);
        const size_t ne0 = (size_t) expected_ne0;
        std::vector<float> logical(nrows * ne0);
        for (size_t i = 0; i < logical.size(); ++i) {
            logical[i] = (float) (i + 1);
        }
        const std::vector<float> packed   = pack_meta_axis0_layout(logical, lay, ne0, nrows);
        const std::vector<float> restored = uninterleave_axis0_layout(packed, lay, ne0, nrows);
        const DiffStats raw_st = compare_f32(logical, packed);
        const DiffStats res_st = compare_f32(logical, restored);
        const bool scramble_ok = c.expect_scrambled ? (raw_st.bitdiff > 0) : (raw_st.bitdiff == 0);
        const bool ok = valid && scramble_ok && res_st.bitdiff == 0 && res_st.rel_rms == 0.0;
        all_ok &= ok;
        std::printf("LAYOUT_CHECK kind=%-24s ne0=%-5zu rows=%zu raw_bitdiff=%-7llu restored_bitdiff=%llu rel_rms=%.3e status=%s\n",
                    c.name, ne0, nrows,
                    (unsigned long long) raw_st.bitdiff,
                    (unsigned long long) res_st.bitdiff,
                    res_st.rel_rms, ok ? "PASS" : "FAIL");
    }
    std::fflush(stdout);
    return all_ok;
}

static std::string describe_split_axis(const ggml_tensor * t, bool is_meta) {
    if (!is_meta) {
        return "SINGLE";
    }
    if (is_partial_mul_mat(t)) {
        return "PARTIAL(post-AR)";
    }
    Axis0SegLayout lay{};
    if (resolve_packed_axis0_layout(t, lay)) {
        if (lay.n_segments == 1) {
            return "AXIS_0(seg 1x" + std::to_string(lay.nr[0]) + ")";
        }
        return "AXIS_0(seg " + std::to_string(lay.n_segments) + "s)";
    }
    ggml_backend_meta_split_state t_ss{};
    if (ggml_backend_meta_get_tensor_split_state(t, &t_ss, nullptr)) {
        if (t_ss.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            return "PARTIAL(post-AR)";
        }
        if (t_ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return "MIRRORED";
        }
        if (t_ss.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            if (t_ss.n_segments != 1 || t_ss.nr[0] != 1) {
                return "AXIS_0(seg-nat)";
            }
            return "AXIS_0";
        }
        if (t_ss.axis >= 1 && t_ss.axis < GGML_MAX_DIMS) {
            return "AXIS_" + std::to_string((int) t_ss.axis);
        }
    }
    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
        if (t->src[0] != nullptr && t->src[0]->name[0] != '\0') {
            const std::string w(t->src[0]->name);
            if (w == "output.weight") {
                return "AXIS_0";
            }
            if (ends_with(w, ".attn_qkv.weight") || ends_with(w, ".attn_qkv_gate.weight") ||
                    ends_with(w, ".ssm_beta_alpha.weight") || ends_with(w, ".ffn_gate_up.weight") ||
                    ends_with(w, ".ffn_gate_up_exps.weight")) {
                return "AXIS_0(seg)";
            }
            if (ends_with(w, ".attn_q.weight") || ends_with(w, ".attn_k.weight") || ends_with(w, ".attn_v.weight") ||
                    ends_with(w, ".attn_gate.weight") || ends_with(w, ".ssm_alpha.weight") || ends_with(w, ".ssm_beta.weight") ||
                    ends_with(w, ".ssm_ba.weight") || ends_with(w, ".ffn_gate.weight") || ends_with(w, ".ffn_up.weight") ||
                    ends_with(w, ".ffn_gate_exps.weight") || ends_with(w, ".ffn_up_exps.weight") ||
                    ends_with(w, ".ffn_gate_shexp.weight") || ends_with(w, ".ffn_up_shexp.weight")) {
                return "AXIS_0";
            }
        }
        return "MIRRORED";
    }
    return "MIRRORED";
}

static std::string tensor_display_name(const ggml_tensor * t) {
    if (t->name[0] != '\0') {
        return std::string(t->name);
    }
    if ((t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && t->src[0] != nullptr && t->src[0]->name[0] != '\0') {
        return std::string("mm:") + t->src[0]->name;
    }
    return std::string(ggml_op_name(t->op));
}

static bool is_named_checkpoint(const std::string & nm) {
    return nm == "inp_embd"                  ||
           nm == "model.input_embed"         ||
           nm == "result_norm"               ||
           nm == "result_output"             ||
           starts_with(nm, "attn_norm-")     ||
           starts_with(nm, "attn_post_norm-")||
           starts_with(nm, "ffn_norm-")      ||
           starts_with(nm, "attn_residual-") ||
           starts_with(nm, "ffn_inp-")       ||
           starts_with(nm, "post_ffn-")      ||
           starts_with(nm, "l_out-");
}

static bool is_layer_checkpoint(const std::string & nm) {
    return nm == "result_norm" || nm == "result_output" || starts_with(nm, "l_out-");
}

struct TensorMeta {
    std::string name;
    std::string op;
    std::string src0_type;
    std::string src1_type;
    std::string src0_name;
    std::string split_axis;
    int64_t     ne[4] = { 1, 1, 1, 1 };
    size_t      n_elems = 0;
};

struct CapturedRecord {
    TensorMeta         meta;
    std::vector<float> data;
};

struct PendingPartial {
    TensorMeta          meta;
    const ggml_tensor * tensor = nullptr;
};

struct FirstDivergence {
    bool        found = false;
    size_t      index = 0;
    TensorMeta  meta;
    DiffStats   stats;
};

struct LayoutCheckAcc {
    size_t   tensors         = 0;
    uint64_t max_raw_bitdiff = 0;
    double   max_raw_rel_rms = 0.0;
    uint64_t max_bitdiff     = 0;
    double   max_rel_rms     = 0.0;
};

struct EvalCapture {
    CaptureMode mode            = MODE_OFF;
    bool        is_2card        = false;
    bool        self_check_1card = false;
    int         max_layers      = -1;
    double      rel_thresh      = 1e-4;

    // 1-card reference storage (populated during 1-card run, read during 2-card streaming compare).
    std::vector<CapturedRecord> * ref_records = nullptr;

    // Streaming comparison state during 2-card or 1-card self-check run.
    size_t          rec_idx        = 0;
    size_t          no_ref_matches = 0;
    FirstDivergence first_div;

    // Per-split-kind self-check accumulators.
    std::map<std::string, LayoutCheckAcc> sim_layout_stats;
    std::map<std::string, LayoutCheckAcc> live_layout_stats;

    // Pending PARTIAL MUL_MAT nodes awaiting their consuming residual ADD (never intercepted directly).
    std::unordered_map<const ggml_tensor *, PendingPartial> pending_partials;

    // Recent host snapshots of residual stream tensors (keyed by ggml_tensor *), protecting against
    // in-place buffer aliasing when reconstructing PARTIAL = ADD - residual.
    std::unordered_map<const ggml_tensor *, std::vector<float>> recent_residuals;
    std::vector<const ggml_tensor *> recent_order;

    // Track inp_embd (and any immediate post-embedding scale) so layer 0 residual subtraction has inpSA.
    const ggml_tensor * last_embd_tensor = nullptr;

    void reset_pass(CaptureMode m) {
        mode             = m;
        rec_idx          = 0;
        no_ref_matches   = 0;
        first_div        = {};
        sim_layout_stats.clear();
        live_layout_stats.clear();
        pending_partials.clear();
        recent_residuals.clear();
        recent_order.clear();
        last_embd_tensor = nullptr;
    }

    void remember_residual(const ggml_tensor * t, const std::vector<float> & host_vals) {
        recent_residuals[t] = host_vals;
        recent_order.push_back(t);
        // Keep only the last 8 residual stream tensors in RAM (~80 MiB max on 27B).
        while (recent_order.size() > 8) {
            const ggml_tensor * old = recent_order.front();
            recent_order.erase(recent_order.begin());
            if (old != t) {
                recent_residuals.erase(old);
            }
        }
    }

    TensorMeta make_meta(const ggml_tensor * t) const {
        TensorMeta m;
        m.name       = tensor_display_name(t);
        m.op         = ggml_op_name(t->op);
        m.src0_type  = t->src[0] ? ggml_type_name(t->src[0]->type) : "-";
        m.src1_type  = t->src[1] ? ggml_type_name(t->src[1]->type) : "-";
        m.src0_name  = (t->src[0] && t->src[0]->name[0]) ? t->src[0]->name : "-";
        const bool is_meta = is_2card && !self_check_1card &&
                t->buffer != nullptr && ggml_backend_buffer_is_meta(t->buffer);
        m.split_axis = describe_split_axis(t, is_meta);
        for (int d = 0; d < 4; ++d) {
            m.ne[d] = t->ne[d];
        }
        m.n_elems = (size_t) ggml_nelements(t);
        return m;
    }

    DiffStats record_or_compare(const TensorMeta & meta, const std::vector<float> & vals) {
        DiffStats st{};
        if (!is_2card) {
            CapturedRecord rec;
            rec.meta = meta;
            rec.data = vals;
            ref_records->push_back(std::move(rec));
            rec_idx++;
            return st;
        }

        // Match against 1-card reference record (prefer exact index match, fallback to name scan near rec_idx).
        const CapturedRecord * ref = nullptr;
        if (rec_idx < ref_records->size() && (*ref_records)[rec_idx].meta.name == meta.name &&
                (*ref_records)[rec_idx].data.size() == vals.size()) {
            ref = &(*ref_records)[rec_idx];
        } else {
            for (size_t j = 0; j < ref_records->size(); ++j) {
                if ((*ref_records)[j].meta.name == meta.name && (*ref_records)[j].data.size() == vals.size()) {
                    ref = &(*ref_records)[j];
                    break;
                }
            }
        }
        if (ref == nullptr) {
            no_ref_matches++;
            std::printf("OPDIFF %4zu %-26s op=%-10s shape=[%lld,%lld] src0=%-6s src1=%-6s axis=%-16s | NO_REF_MATCH\n",
                        rec_idx, meta.name.c_str(), meta.op.c_str(),
                        (long long) meta.ne[0], (long long) meta.ne[1],
                        meta.src0_type.c_str(), meta.src1_type.c_str(), meta.split_axis.c_str());
            std::fflush(stdout);
            rec_idx++;
            return st;
        }

        st = compare_f32(ref->data, vals);
        const bool over = st.rel_rms > rel_thresh || !std::isfinite(st.rel_rms);
        if (over && !first_div.found) {
            first_div.found = true;
            first_div.index = rec_idx;
            first_div.meta  = meta;
            first_div.stats = st;
        }

        std::printf("OPDIFF %4zu %-26s op=%-10s shape=[%lld,%lld] src0=%-6s(%-28s) src1=%-6s axis=%-16s | rel_rms=%.3e max_abs=%.3e bitdiff=%llu%s\n",
                    rec_idx, meta.name.c_str(), meta.op.c_str(),
                    (long long) meta.ne[0], (long long) meta.ne[1],
                    meta.src0_type.c_str(), meta.src0_name.c_str(), meta.src1_type.c_str(),
                    meta.split_axis.c_str(),
                    st.rel_rms, st.max_abs, (unsigned long long) st.bitdiff,
                    over ? "  <-- OVER" : "");
        std::fflush(stdout);
        rec_idx++;
        return st;
    }

    bool print_layout_summaries() const {
        bool ok = (no_ref_matches == 0);
        if (self_check_1card) {
            size_t total_tensors = 0;
            uint64_t global_max_bitdiff = 0;
            double global_max_rel_rms = 0.0;
            for (const auto & kv : sim_layout_stats) {
                const LayoutCheckAcc & a = kv.second;
                const bool kind_ok = (a.max_bitdiff == 0 && a.max_rel_rms == 0.0);
                ok &= kind_ok;
                total_tensors += a.tensors;
                global_max_bitdiff = std::max(global_max_bitdiff, a.max_bitdiff);
                global_max_rel_rms = std::max(global_max_rel_rms, a.max_rel_rms);
                std::printf("LAYOUT_CHECK_1CARD split_kind=%-24s tensors=%-4zu max_raw_rel_rms=%.3e max_bitdiff=%llu max_rel_rms=%.3e status=%s\n",
                            kv.first.c_str(), a.tensors, a.max_raw_rel_rms,
                            (unsigned long long) a.max_bitdiff, a.max_rel_rms,
                            kind_ok ? "PASS" : "FAIL");
            }
            if (total_tensors == 0) {
                ok = false;
            }
            std::printf("SELF_CHECK_1CARD status=%s total_tensors=%zu no_ref=%zu max_bitdiff=%llu max_rel_rms=%.3e\n",
                        ok ? "PASS" : "FAIL", total_tensors, no_ref_matches,
                        (unsigned long long) global_max_bitdiff, global_max_rel_rms);
            std::fflush(stdout);
            return ok;
        }
        for (const auto & kv : live_layout_stats) {
            const LayoutCheckAcc & a = kv.second;
            const bool kind_ok = (a.max_bitdiff == 0 && a.max_rel_rms == 0.0);
            ok &= kind_ok;
            std::printf("LAYOUT_CHECK_LIVE split_kind=%-24s tensors=%-4zu raw_scramble_rel_rms=%.3e rt_bitdiff=%llu rt_rel_rms=%.3e status=%s\n",
                        kv.first.c_str(), a.tensors, a.max_raw_rel_rms,
                        (unsigned long long) a.max_bitdiff, a.max_rel_rms,
                        kind_ok ? "PASS" : "FAIL");
        }
        std::fflush(stdout);
        return ok;
    }
};

static bool opdiff_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cap = static_cast<EvalCapture *>(user_data);
    if (cap == nullptr || cap->mode == MODE_OFF || t == nullptr) {
        return false;
    }

    if (ask) {
        if (t->type != GGML_TYPE_F32 || t->buffer == nullptr || ggml_nelements(t) == 0 || !ggml_is_contiguous(t)) {
            return false;
        }
        const std::string nm(t->name);

        // Optional layer limit filter (always keep result_norm / result_output).
        if (cap->max_layers >= 0 && nm != "result_norm" && nm != "result_output") {
            const int il = parse_layer_suffix(nm);
            if (il >= cap->max_layers) {
                return false;
            }
            if ((t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && t->src[0] != nullptr) {
                const std::string wn(t->src[0]->name);
                if (starts_with(wn, "blk.")) {
                    const size_t dot = wn.find('.', 4);
                    if (dot != std::string::npos) {
                        const int wil = std::atoi(wn.c_str() + 4);
                        if (wil >= cap->max_layers) {
                            return false;
                        }
                    }
                }
            }
        }

        if (cap->mode == MODE_LAYER) {
            return is_layer_checkpoint(nm);
        }

        // Never cut the Meta graph directly on a PARTIAL MUL_MAT: doing so stops the graph view
        // before AllReduce and aborts ggml_backend_meta_buffer_get_tensor. Record it as pending
        // and reconstruct it right after AllReduce at its consuming residual ADD.
        if (is_partial_mul_mat(t)) {
            PendingPartial pp;
            pp.meta   = cap->make_meta(t);
            pp.tensor = t;
            cap->pending_partials[t] = std::move(pp);
            return false;
        }

        // Capture embedding output (and any direct post-embedding scale) so layer 0 residual has inpSA.
        if (nm == "inp_embd" || nm == "model.input_embed" ||
                (t->op == GGML_OP_SCALE && t->src[0] != nullptr && t->src[0] == cap->last_embd_tensor)) {
            cap->last_embd_tensor = t;
            return true;
        }

        // Intercept any residual ADD consuming a single pending PARTIAL tensor (attn_residual-N, l_out-N, post_ffn-N).
        if (t->op == GGML_OP_ADD) {
            if (cap->pending_partials.count(t->src[0]) != cap->pending_partials.count(t->src[1])) {
                return true;
            }
        }

        if (is_named_checkpoint(nm)) {
            return true;
        }

        if (cap->mode == MODE_FULL && t->op == GGML_OP_MUL_MAT && t->ne[2] == 1 && t->ne[3] == 1) {
            return true;
        }

        return false;
    }

    // ask == false: tensor t has just finished computing and backend is synchronized.
    const size_t n_elems = (size_t) ggml_nelements(t);
    std::vector<float> host_vals(n_elems);
    ggml_backend_tensor_get(t, host_vals.data(), 0, n_elems * sizeof(float));

    // If this ADD consumes a pending PARTIAL MUL_MAT, reconstruct the post-AllReduce partial first
    // so output stays in strict graph order.
    if (t->op == GGML_OP_ADD) {
        int pk = -1;
        if (cap->pending_partials.count(t->src[0]) && !cap->pending_partials.count(t->src[1])) {
            pk = 0;
        } else if (cap->pending_partials.count(t->src[1]) && !cap->pending_partials.count(t->src[0])) {
            pk = 1;
        }
        if (pk >= 0) {
            const ggml_tensor * p_t   = t->src[pk];
            const ggml_tensor * r_t   = t->src[pk ^ 1];
            PendingPartial pp         = cap->pending_partials[p_t];
            cap->pending_partials.erase(p_t);

            auto it = cap->recent_residuals.find(r_t);
            std::vector<float> res_vals;
            const std::vector<float> * res_ptr = nullptr;
            if (it != cap->recent_residuals.end() && it->second.size() == n_elems) {
                res_ptr = &it->second;
            } else if (r_t != nullptr && r_t->type == GGML_TYPE_F32 && r_t->buffer != nullptr &&
                    ggml_is_contiguous(r_t) && (size_t) ggml_nelements(r_t) == n_elems &&
                    r_t->data != t->data && !is_partial_mul_mat(r_t)) {
                res_vals.resize(n_elems);
                ggml_backend_tensor_get(r_t, res_vals.data(), 0, n_elems * sizeof(float));
                res_ptr = &res_vals;
            }

            if (res_ptr != nullptr) {
                std::vector<float> partial_post_ar(n_elems);
                for (size_t i = 0; i < n_elems; ++i) {
                    partial_post_ar[i] = host_vals[i] - (*res_ptr)[i];
                }
                const DiffStats pst = cap->record_or_compare(pp.meta, partial_post_ar);
                if (cap->is_2card && cap->self_check_1card) {
                    auto & pacc = cap->sim_layout_stats["partial_post_ar"];
                    pacc.tensors++;
                    pacc.max_bitdiff = std::max(pacc.max_bitdiff, pst.bitdiff);
                    pacc.max_rel_rms = std::max(pacc.max_rel_rms, pst.rel_rms);
                }
            }
        }
    }

    const std::string nm(t->name);
    if (nm == "inp_embd" || nm == "model.input_embed" || t == cap->last_embd_tensor ||
            starts_with(nm, "attn_residual-") || starts_with(nm, "ffn_inp-") ||
            starts_with(nm, "post_ffn-")      || starts_with(nm, "l_out-")) {
        cap->remember_residual(t, host_vals);
    }

    const TensorMeta meta = cap->make_meta(t);
    if (cap->is_2card && cap->self_check_1card) {
        Axis0SegLayout sim_lay{};
        const std::string kind = classify_1card_sim_layout(t, sim_lay);
        auto & acc = cap->sim_layout_stats[kind];
        if (sim_lay.valid) {
            const size_t ne0   = (size_t) t->ne[0];
            const size_t nrows = (size_t) ggml_nrows(t);
            const std::vector<float> packed = pack_meta_axis0_layout(host_vals, sim_lay, ne0, nrows);
            if (acc.tensors == 0) {
                const DiffStats raw_st = compare_f32(host_vals, packed);
                acc.max_raw_bitdiff = std::max(acc.max_raw_bitdiff, raw_st.bitdiff);
                acc.max_raw_rel_rms = std::max(acc.max_raw_rel_rms, raw_st.rel_rms);
            }
            host_vals = uninterleave_axis0_layout(packed, sim_lay, ne0, nrows);
        }
        const DiffStats st = cap->record_or_compare(meta, host_vals);
        acc.tensors++;
        acc.max_bitdiff = std::max(acc.max_bitdiff, st.bitdiff);
        acc.max_rel_rms = std::max(acc.max_rel_rms, st.rel_rms);
    } else {
        if (cap->is_2card) {
            Axis0SegLayout live_lay{};
            if (resolve_packed_axis0_layout(t, live_lay)) {
                const size_t ne0   = (size_t) t->ne[0];
                const size_t nrows = (size_t) ggml_nrows(t);
                const std::string kind = live_layout_kind_name(t, live_lay);
                auto & acc = cap->live_layout_stats[kind];
                std::vector<float> unmapped = uninterleave_axis0_layout(host_vals, live_lay, ne0, nrows);
                if (acc.tensors == 0) {
                    const std::vector<float> repacked = pack_meta_axis0_layout(unmapped, live_lay, ne0, nrows);
                    const DiffStats rt_st  = compare_f32(host_vals, repacked);
                    const DiffStats scr_st = compare_f32(unmapped, host_vals);
                    acc.max_raw_bitdiff = std::max(acc.max_raw_bitdiff, scr_st.bitdiff);
                    acc.max_raw_rel_rms = std::max(acc.max_raw_rel_rms, scr_st.rel_rms);
                    acc.max_bitdiff     = std::max(acc.max_bitdiff, rt_st.bitdiff);
                    acc.max_rel_rms     = std::max(acc.max_rel_rms, rt_st.rel_rms);
                }
                acc.tensors++;
                host_vals = std::move(unmapped);
            }
        }
        (void) cap->record_or_compare(meta, host_vals);
    }
    return true;
}

static std::vector<llama_token> load_tokens(const llama_vocab * vocab, const std::string & text_path, int n_tok) {
    std::string text;
    if (!text_path.empty()) {
        std::ifstream f(text_path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "ERROR: cannot open text file: %s\n", text_path.c_str());
            std::exit(1);
        }
        // Read up to 64 KiB first (ample for 512 tokens on any BPE vocab); fall back to full file if short.
        text.resize(65536);
        f.read(&text[0], (std::streamsize) text.size());
        text.resize((size_t) f.gcount());
        if (text.size() < (size_t) n_tok * 8 && !f.eof()) {
            std::ostringstream ss;
            ss << text << f.rdbuf();
            text = ss.str();
        }
    } else {
        // Fallback deterministic prose when -f is omitted.
        static const char * k_default =
            "The theory of numerical linear algebra studies algorithms for performing matrix computations "
            "accurately and efficiently on finite-precision floating-point hardware. When a large matrix "
            "multiplication is partitioned across two accelerators along the inner reduction dimension, "
            "each accelerator accumulates a partial sum and exchanges results through an all-reduce step. ";
        while (text.size() < (size_t) n_tok * 8) {
            text += k_default;
        }
    }

    int32_t cap = std::max(n_tok * 4, 2048);
    std::vector<llama_token> toks((size_t) cap);
    int32_t got = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), cap, /*add_special=*/true, /*parse_special=*/false);
    if (got < 0) {
        toks.resize((size_t) (-got));
        got = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), /*add_special=*/true, /*parse_special=*/false);
    }
    if (got < n_tok) {
        std::fprintf(stderr, "ERROR: text produced only %d tokens, need %d\n", got, n_tok);
        std::exit(1);
    }
    toks.resize((size_t) n_tok);
    return toks;
}

static std::vector<float> decode_one_ubatch(llama_context * ctx, const std::vector<llama_token> & toks, int n_vocab) {
    const int n_tok = (int) toks.size();
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch b = llama_batch_init(n_tok, 0, 1);
    b.n_tokens = n_tok;
    for (int i = 0; i < n_tok; ++i) {
        b.token[i]     = toks[i];
        b.pos[i]       = i;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]    = 1;
    }
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    if (rc != 0) {
        std::fprintf(stderr, "ERROR: llama_decode returned %d\n", rc);
        std::exit(1);
    }
    std::vector<float> logits((size_t) n_tok * (size_t) n_vocab);
    for (int i = 0; i < n_tok; ++i) {
        const float * row = llama_get_logits_ith(ctx, i);
        if (row == nullptr) {
            std::fprintf(stderr, "ERROR: llama_get_logits_ith(%d) returned null\n", i);
            std::exit(1);
        }
        std::memcpy(logits.data() + (size_t) i * (size_t) n_vocab, row, (size_t) n_vocab * sizeof(float));
    }
    return logits;
}

static const char * env_or_default(const char * name) {
    const char * v = std::getenv(name);
    return v ? v : "(default)";
}

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s -m MODEL [-f WIKI_FILE] [-c 2048] [-b 2048] [-ub 512] [--tokens 512]\n"
        "          [-fa on|off|auto] [--mode auto|full|named|layer] [--max-layers N]\n"
        "          [--rel-thresh 1e-4] [--gpus 0,1] [--self-check-1card] [--fail-on-diff]\n",
        prog);
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string text_path;
    uint32_t n_ctx           = 2048;
    uint32_t n_batch         = 2048;
    uint32_t n_ubatch        = 512;
    int      n_tokens        = 512;
    int      max_layers      = -1;
    double   rel_thresh      = 1e-4;
    int      gpu_a           = 0;
    int      gpu_b           = 1;
    bool     self_check_1card = false;
    bool     fail_on_diff    = false;
    std::string mode_str     = "auto";
    llama_flash_attn_type fa_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "-m") == 0 || std::strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((std::strcmp(argv[i], "-f") == 0 || std::strcmp(argv[i], "--file") == 0) && i + 1 < argc) {
            text_path = argv[++i];
        } else if (std::strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
            n_ctx = (uint32_t) std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            n_batch = (uint32_t) std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "-ub") == 0 && i + 1 < argc) {
            n_ubatch = (uint32_t) std::atoi(argv[++i]);
        } else if ((std::strcmp(argv[i], "-t") == 0 || std::strcmp(argv[i], "--tokens") == 0) && i + 1 < argc) {
            n_tokens = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "-fa") == 0 && i + 1 < argc) {
            const char * v = argv[++i];
            if (std::strcmp(v, "on") == 0 || std::strcmp(v, "1") == 0) {
                fa_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            } else if (std::strcmp(v, "off") == 0 || std::strcmp(v, "0") == 0) {
                fa_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            } else {
                fa_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            }
        } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode_str = argv[++i];
        } else if (std::strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) {
            max_layers = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--rel-thresh") == 0 && i + 1 < argc) {
            rel_thresh = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--gpus") == 0 && i + 1 < argc) {
            if (std::sscanf(argv[++i], "%d,%d", &gpu_a, &gpu_b) != 2) {
                std::fprintf(stderr, "ERROR: --gpus expects A,B\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--self-check-1card") == 0) {
            self_check_1card = true;
        } else if (std::strcmp(argv[i], "--fail-on-diff") == 0) {
            fail_on_diff = true;
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }
    if (n_tokens <= 0 || (uint32_t) n_tokens > n_ubatch) {
        std::fprintf(stderr, "ERROR: --tokens (%d) must be in [1, -ub=%u] for ONE ubatch\n", n_tokens, n_ubatch);
        return 2;
    }

    const bool auto_mode = (mode_str == "auto");
    CaptureMode primary_mode = MODE_FULL;
    if (mode_str == "layer") {
        primary_mode = MODE_LAYER;
    } else if (mode_str == "named") {
        primary_mode = MODE_NAMED;
    } else if (mode_str == "full" || auto_mode) {
        primary_mode = MODE_FULL;
    } else {
        std::fprintf(stderr, "ERROR: unknown --mode '%s' (expected auto|full|named|layer)\n", mode_str.c_str());
        return 2;
    }

    if (!run_synthetic_layout_checks()) {
        std::fprintf(stderr, "ERROR: synthetic LAYOUT_CHECK failed\n");
        return 1;
    }

    llama_backend_init();

    std::vector<ggml_backend_dev_t> gpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpus.push_back(dev);
        }
    }
    if (self_check_1card) {
        if (gpus.empty() || gpu_a < 0 || (size_t) gpu_a >= gpus.size()) {
            std::fprintf(stderr, "SKIP: need >= 1 GPU device for --self-check-1card (found %zu)\n", gpus.size());
            llama_backend_free();
            return 77;
        }
    } else if (gpus.size() < 2 || gpu_a < 0 || gpu_b < 0 ||
            (size_t) gpu_a >= gpus.size() || (size_t) gpu_b >= gpus.size() || gpu_a == gpu_b) {
        std::fprintf(stderr, "SKIP: need >= 2 distinct GPU devices (found %zu)\n", gpus.size());
        llama_backend_free();
        return 77;
    }

    std::printf("INFO model=%s file=%s T=%d c=%u b=%u ub=%u fa=%d mode=%s thresh=%.1e self_check_1card=%d gpus=%s,%s\n",
                model_path.c_str(), text_path.empty() ? "(builtin)" : text_path.c_str(),
                n_tokens, n_ctx, n_batch, n_ubatch, (int) fa_type, mode_str.c_str(), rel_thresh,
                self_check_1card ? 1 : 0,
                ggml_backend_dev_name(gpus[(size_t) gpu_a]),
                self_check_1card ? ggml_backend_dev_name(gpus[(size_t) gpu_a]) : ggml_backend_dev_name(gpus[(size_t) gpu_b]));
    std::printf("ENV bf16_thresh=%s prefill_glu=%s prefill_norm=%s ait_mmq=%s ai4_ref=%s ar_lockstep=%s\n",
                env_or_default("GGML_CUDA_AR_BF16_THRESHOLD"),
                env_or_default("GGML_CUDA_PREFILL_FUSE_GLU_ACTQ"),
                env_or_default("GGML_CUDA_PREFILL_FUSE_NORM_ACTQ"),
                env_or_default("GGML_CUDA_AIT_MMQ"),
                env_or_default("GGML_CUDA_AI4_REF"),
                env_or_default("GGML_CUDA_AR_LOCKSTEP"));
    std::fflush(stdout);

    // -------------------------------------------------------------------------
    // Phase 1: 1-card reference on GPU a (sequentially loaded and freed before 2-card)
    // -------------------------------------------------------------------------
    std::vector<llama_token>    toks;
    int                         n_vocab = 0;
    std::vector<float>          ref_logits_nocb;
    std::vector<CapturedRecord> ref_primary;
    std::vector<CapturedRecord> ref_layer;

    {
        ggml_backend_dev_t devs_1[2] = { gpus[(size_t) gpu_a], nullptr };
        llama_model_params mp = llama_model_default_params();
        mp.devices      = devs_1;
        mp.n_gpu_layers = 999;
        mp.split_mode   = LLAMA_SPLIT_MODE_NONE;
        mp.main_gpu     = 0;

        llama_model * model1 = llama_model_load_from_file(model_path.c_str(), mp);
        if (!model1) {
            std::fprintf(stderr, "ERROR: failed to load 1-card model\n");
            llama_backend_free();
            return 1;
        }
        const llama_vocab * vocab = llama_model_get_vocab(model1);
        n_vocab = llama_vocab_n_tokens(vocab);
        toks    = load_tokens(vocab, text_path, n_tokens);

        EvalCapture cap1;
        cap1.is_2card   = false;
        cap1.max_layers = max_layers;
        cap1.rel_thresh = rel_thresh;
        cap1.mode       = MODE_OFF;

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx              = n_ctx;
        cp.n_batch            = n_batch;
        cp.n_ubatch           = n_ubatch;
        cp.n_seq_max          = 1;
        cp.flash_attn_type    = fa_type;
        cp.cb_eval            = opdiff_eval_cb;
        cp.cb_eval_user_data  = &cap1;

        llama_context * ctx1 = llama_init_from_model(model1, cp);
        if (!ctx1) {
            std::fprintf(stderr, "ERROR: failed to init 1-card context\n");
            llama_model_free(model1);
            llama_backend_free();
            return 1;
        }

        // 1A: Uncut no-callback reference logits.
        cap1.reset_pass(MODE_OFF);
        ref_logits_nocb = decode_one_ubatch(ctx1, toks, n_vocab);

        // 1B: Layer-only reference (kept ready for auto fallback if full-cb masks a fusion bug).
        if (auto_mode && !self_check_1card) {
            cap1.ref_records = &ref_layer;
            cap1.reset_pass(MODE_LAYER);
            (void) decode_one_ubatch(ctx1, toks, n_vocab);
        }

        // 1C: Primary mode reference.
        cap1.ref_records = &ref_primary;
        cap1.reset_pass(primary_mode);
        (void) decode_one_ubatch(ctx1, toks, n_vocab);

        std::printf("REF_CAPTURED primary=%zu layer=%zu n_vocab=%d\n",
                    ref_primary.size(), ref_layer.size(), n_vocab);
        std::fflush(stdout);

        llama_free(ctx1);
        llama_model_free(model1);
    }

    // -------------------------------------------------------------------------
    // Phase 2: 2-card -sm tensor on Meta(GPU a, GPU b), or 1-card self-check on GPU a
    // -------------------------------------------------------------------------
    KldStats        base_kld{};
    DiffStats       base_diff{};
    KldStats        cb_kld{};
    FirstDivergence first_primary{};
    FirstDivergence first_layer{};
    bool            ran_layer_fallback = false;
    bool            layout_ok          = true;

    {
        ggml_backend_dev_t devs_2[3] = {
            gpus[(size_t) gpu_a],
            self_check_1card ? nullptr : gpus[(size_t) gpu_b],
            nullptr
        };
        llama_model_params mp = llama_model_default_params();
        mp.devices      = devs_2;
        mp.n_gpu_layers = 999;
        mp.split_mode   = self_check_1card ? LLAMA_SPLIT_MODE_NONE : LLAMA_SPLIT_MODE_TENSOR;
        mp.main_gpu     = 0;

        llama_model * model2 = llama_model_load_from_file(model_path.c_str(), mp);
        if (!model2) {
            std::fprintf(stderr, "ERROR: failed to load phase-2 model\n");
            llama_backend_free();
            return 1;
        }

        EvalCapture cap2;
        cap2.is_2card         = true;
        cap2.self_check_1card = self_check_1card;
        cap2.max_layers       = max_layers;
        cap2.rel_thresh       = rel_thresh;
        cap2.mode             = MODE_OFF;

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx              = n_ctx;
        cp.n_batch            = n_batch;
        cp.n_ubatch           = n_ubatch;
        cp.n_seq_max          = 1;
        cp.flash_attn_type    = fa_type;
        cp.cb_eval            = opdiff_eval_cb;
        cp.cb_eval_user_data  = &cap2;

        llama_context * ctx2 = llama_init_from_model(model2, cp);
        if (!ctx2) {
            std::fprintf(stderr, "ERROR: failed to init phase-2 context\n");
            llama_model_free(model2);
            llama_backend_free();
            return 1;
        }

        // 2A: Uncut no-callback phase-2 baseline.
        cap2.reset_pass(MODE_OFF);
        const std::vector<float> logits_2_nocb = decode_one_ubatch(ctx2, toks, n_vocab);
        base_diff = compare_f32(ref_logits_nocb, logits_2_nocb);
        base_kld  = compute_kld(ref_logits_nocb, logits_2_nocb, n_vocab, n_tokens);
        std::printf("BASELINE_NO_CB T=%d V=%d | rel_rms=%.3e max_abs=%.3e | mean_kld=%.7f max_kld=%.7f same_top=%.3f%%\n",
                    n_tokens, n_vocab, base_diff.rel_rms, base_diff.max_abs,
                    base_kld.mean_kld, base_kld.max_kld, base_kld.same_top);
        std::fflush(stdout);

        // 2B: Primary callback pass.
        std::printf("--- PASS primary (mode=%s%s) ---\n",
                    primary_mode == MODE_FULL ? "full" : primary_mode == MODE_NAMED ? "named" : "layer",
                    self_check_1card ? ", self_check_1card=1" : "");
        std::fflush(stdout);
        cap2.ref_records = &ref_primary;
        cap2.reset_pass(primary_mode);
        const std::vector<float> logits_2_cb = decode_one_ubatch(ctx2, toks, n_vocab);
        cb_kld        = compute_kld(ref_logits_nocb, logits_2_cb, n_vocab, n_tokens);
        first_primary = cap2.first_div;
        layout_ok     = cap2.print_layout_summaries();
        std::printf("PRIMARY_LOGITS T=%d V=%d | mean_kld=%.7f max_kld=%.7f same_top=%.3f%%\n",
                    n_tokens, n_vocab, cb_kld.mean_kld, cb_kld.max_kld, cb_kld.same_top);
        std::fflush(stdout);

        // 2C: If full callback graph-cutting masked a cross-op fusion bug (>5x KLD drop vs uncut baseline),
        // re-run at layer granularity (l_out-N only) so intra-layer fusions stay intact.
        if (auto_mode && !self_check_1card && base_kld.mean_kld >= 1e-4 && cb_kld.mean_kld < 0.2 * base_kld.mean_kld) {
            ran_layer_fallback = true;
            std::printf("WARN: full-op callback masked baseline drift (baseline_kld=%.7f -> primary_kld=%.7f); "
                        "re-running layer-only pass to preserve intra-layer fusions (e.g. prefill-glue)\n",
                        base_kld.mean_kld, cb_kld.mean_kld);
            std::printf("--- PASS layer_fallback (mode=layer) ---\n");
            std::fflush(stdout);
            cap2.ref_records = &ref_layer;
            cap2.reset_pass(MODE_LAYER);
            const std::vector<float> logits_2_layer = decode_one_ubatch(ctx2, toks, n_vocab);
            const KldStats lk = compute_kld(ref_logits_nocb, logits_2_layer, n_vocab, n_tokens);
            first_layer = cap2.first_div;
            std::printf("LAYER_LOGITS T=%d V=%d | mean_kld=%.7f max_kld=%.7f same_top=%.3f%%\n",
                        n_tokens, n_vocab, lk.mean_kld, lk.max_kld, lk.same_top);
            std::fflush(stdout);
        }

        llama_free(ctx2);
        llama_model_free(model2);
    }

    llama_backend_free();

    const FirstDivergence & report = (ran_layer_fallback && first_layer.found) ? first_layer : first_primary;
    if (report.found) {
        std::printf("FIRST_DIVERGENCE idx=%zu name=%s op=%s src0_type=%s src0_name=%s src1_type=%s split_axis=%s rel_rms=%.3e max_abs=%.3e (thresh=%.1e)\n",
                    report.index, report.meta.name.c_str(), report.meta.op.c_str(),
                    report.meta.src0_type.c_str(), report.meta.src0_name.c_str(),
                    report.meta.src1_type.c_str(), report.meta.split_axis.c_str(),
                    report.stats.rel_rms, report.stats.max_abs, rel_thresh);
    } else {
        std::printf("FIRST_DIVERGENCE NONE (all compared tensors <= %.1e)\n", rel_thresh);
    }
    const bool pass = layout_ok && !report.found && base_kld.mean_kld < 1e-4;
    std::printf("VERDICT %s baseline_kld=%.7f primary_kld=%.7f layer_fallback=%d layout_ok=%d\n",
                pass ? "PASS" : "DIVERGENT",
                base_kld.mean_kld, cb_kld.mean_kld, ran_layer_fallback ? 1 : 0, layout_ok ? 1 : 0);
    std::fflush(stdout);
    if (!layout_ok) {
        return 1;
    }
    return (fail_on_diff && !pass) ? 1 : 0;
}
