#pragma once

#include "ggml.h"

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opt-in markers on ggml_tensor::flags (bits 0..4 are GGML_TENSOR_FLAG_*, bits 24..28 are
// GGML_WEIGHT_ROLE_*, bits 29..30 are CUDA Q8P flags):
//   bits 19, 20: GGML_TENSOR_FLAG_FUSED_ELIDED, GGML_TENSOR_FLAG_NANO_HC_TAIL (ggml.h)
//   bit 21: GGML_WEIGHT_FLAG_NANO_Q8MV_HEAD  - shared Nano output head weight (insufficient alone;
//                                              dispatch requires GGML_OP_FLAG_NANO_Q8MV_ALLOW on the
//                                              actual MUL_MAT node so MTP, cropped wider eval, and
//                                              borrowed draft graphs like DFlash can never opt in).
//   bit 22: GGML_OP_FLAG_NANO_Q8MV_ALLOW     - positive per-op permission stamped directly on the
//                                              trunk T=1 output MUL_MAT before output scale / LoRA.
//   bit 23: GGML_WEIGHT_FLAG_NANO_Q8MV       - Nano trunk interior Q8_0 dense weight marker.
// Set only by NemoChonk Nano loading when LLAMA_NANO_Q8MV is active (and Q8P is inactive).
#define GGML_WEIGHT_FLAG_NANO_Q8MV_HEAD (1 << 21)
#define GGML_OP_FLAG_NANO_Q8MV_ALLOW    (1 << 22)
#define GGML_WEIGHT_FLAG_NANO_Q8MV      (1 << 23)
#define GGML_NANO_Q8MV_FLAG_MASK \
    (GGML_WEIGHT_FLAG_NANO_Q8MV_HEAD | GGML_OP_FLAG_NANO_Q8MV_ALLOW | GGML_WEIGHT_FLAG_NANO_Q8MV)

static inline void ggml_set_nano_q8mv_weight(struct ggml_tensor * t) {
    if (t != NULL) {
        t->flags |= GGML_WEIGHT_FLAG_NANO_Q8MV;
    }
}

static inline bool ggml_is_nano_q8mv_weight(const struct ggml_tensor * t) {
    while (t != NULL) {
        if ((t->flags & GGML_WEIGHT_FLAG_NANO_Q8MV) != 0) {
            return true;
        }
        t = t->view_src;
    }
    return false;
}

static inline void ggml_set_nano_q8mv_head_weight(struct ggml_tensor * t) {
    if (t != NULL) {
        t->flags |= GGML_WEIGHT_FLAG_NANO_Q8MV_HEAD;
    }
}

static inline bool ggml_is_nano_q8mv_head_weight(const struct ggml_tensor * t) {
    while (t != NULL) {
        if ((t->flags & GGML_WEIGHT_FLAG_NANO_Q8MV_HEAD) != 0) {
            return true;
        }
        t = t->view_src;
    }
    return false;
}

static inline void ggml_set_nano_q8mv_allow(struct ggml_tensor * mm) {
    if (mm != NULL && mm->op == GGML_OP_MUL_MAT) {
        mm->flags |= GGML_OP_FLAG_NANO_Q8MV_ALLOW;
    }
}

static inline bool ggml_is_nano_q8mv_allow(const struct ggml_tensor * mm) {
    return mm != NULL && (mm->flags & GGML_OP_FLAG_NANO_Q8MV_ALLOW) != 0;
}

// Positive dispatch check: shared head weights require explicit per-node ALLOW on the actual
// MUL_MAT node; interior trunk weights only require GGML_WEIGHT_FLAG_NANO_Q8MV.
static inline bool ggml_nano_q8mv_op_allowed(const struct ggml_tensor * w, const struct ggml_tensor * mm) {
    if (w == NULL) {
        return false;
    }
    if (ggml_is_nano_q8mv_head_weight(w)) {
        return mm != NULL && mm->op == GGML_OP_MUL_MAT && ggml_is_nano_q8mv_allow(mm);
    }
    return ggml_is_nano_q8mv_weight(w);
}

// Compact 2-bit encoding of ggml_backend_buffer_usage for graph-reuse provenance checks.
enum ggml_mm_buf_usage_code {
    GGML_MM_BUF_USAGE_NONE    = 0,
    GGML_MM_BUF_USAGE_ANY     = 1,
    GGML_MM_BUF_USAGE_WEIGHTS = 2,
    GGML_MM_BUF_USAGE_COMPUTE = 3,
};

// Resolved route-relevant provenance for MUL_MAT / MUL_MAT_ID nodes in CUDA graph and
// whole-graph reuse identity. Buffer usage bits (direct src0, view_src root, src1) and
// weight type are tracked unconditionally (even with LLAMA_NANO_Q8MV disabled) so
// WEIGHTS <-> ANY <-> COMPUTE transitions invalidate captures for Q8A16, NK, MMQ, and
// stock MMVQ; Nano permission/flag bits are included when nano_on is true.
static inline uint16_t ggml_mm_node_provenance_bits(
        const struct ggml_tensor * node,
        enum ggml_mm_buf_usage_code w_usage,
        enum ggml_mm_buf_usage_code root_usage,
        enum ggml_mm_buf_usage_code src1_usage,
        bool                       nano_on) {
    if (node == NULL || (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID)) {
        return 0u;
    }
    const struct ggml_tensor * w = node->src[0];
    uint16_t bits = 0u;
    bits |= (uint16_t) (((uint16_t) w_usage    & 3u) << 0);
    bits |= (uint16_t) (((uint16_t) root_usage & 3u) << 2);
    bits |= (uint16_t) (((uint16_t) src1_usage & 3u) << 4);
    if (w != NULL && w->type == GGML_TYPE_Q8_0) {
        bits |= (uint16_t) (1u << 6);
    }
    if (node->op == GGML_OP_MUL_MAT_ID) {
        bits |= (uint16_t) (1u << 7);
    }
    if (nano_on && node->op == GGML_OP_MUL_MAT) {
        if (ggml_is_nano_q8mv_allow(node)) {
            bits |= (uint16_t) (1u << 8);
        }
        if (w != NULL) {
            if (ggml_is_nano_q8mv_weight(w))        { bits |= (uint16_t) (1u << 9);  }
            if (ggml_is_nano_q8mv_head_weight(w))   { bits |= (uint16_t) (1u << 10); }
            if (ggml_nano_q8mv_op_allowed(w, node)) { bits |= (uint16_t) (1u << 11); }
        }
    }
    return bits;
}

// Legacy 8-bit Nano-only provenance helper retained for existing unit-test assertions.
static inline uint8_t ggml_nano_q8mv_node_provenance_bits(
        const struct ggml_tensor * node,
        bool                       w_has_buf,
        bool                       w_is_compute_buf,
        bool                       root_is_compute_buf) {
    if (node == NULL || node->op != GGML_OP_MUL_MAT) {
        return 0u;
    }
    const struct ggml_tensor * w = node->src[0];
    uint8_t bits = 0u;
    if (ggml_is_nano_q8mv_allow(node)) {
        bits |= (uint8_t) (1u << 0);
    }
    if (w != NULL) {
        if (ggml_is_nano_q8mv_weight(w))        { bits |= (uint8_t) (1u << 1); }
        if (ggml_is_nano_q8mv_head_weight(w))   { bits |= (uint8_t) (1u << 2); }
        if (ggml_nano_q8mv_op_allowed(w, node)) { bits |= (uint8_t) (1u << 3); }
        if (w_has_buf)                          { bits |= (uint8_t) (1u << 4); }
        if (w_is_compute_buf)                   { bits |= (uint8_t) (1u << 5); }
        if (root_is_compute_buf)                { bits |= (uint8_t) (1u << 6); }
        if (w->type == GGML_TYPE_Q8_0)          { bits |= (uint8_t) (1u << 7); }
    }
    return bits;
}

// Normalized boolean environment flag parser shared by the CUDA dispatch, server
// prompt-cache key, and tests. Treats NULL, empty, whitespace-only, "0", "false",
// "off", and "no" (case-insensitive, surrounding ASCII whitespace trimmed) as off.
static inline bool ggml_nano_q8mv_parse_env(const char * v) {
    if (v == NULL) {
        return false;
    }
    while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') {
        ++v;
    }
    const char * end = v;
    while (*end != '\0') {
        ++end;
    }
    while (end > v && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) {
        --end;
    }
    const size_t len = (size_t) (end - v);
    if (len == 0) {
        return false;
    }
    if (len == 1 && v[0] == '0') {
        return false;
    }
    if (len <= 5) {
        char buf[6];
        for (size_t i = 0; i < len; ++i) {
            const char c = v[i];
            buf[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
        }
        buf[len] = '\0';
        if ((len == 5 && buf[0] == 'f' && buf[1] == 'a' && buf[2] == 'l' && buf[3] == 's' && buf[4] == 'e') ||
            (len == 3 && buf[0] == 'o' && buf[1] == 'f' && buf[2] == 'f') ||
            (len == 2 && buf[0] == 'n' && buf[1] == 'o')) {
            return false;
        }
    }
    return true;
}

// Backend-exact environment parsers shared by CUDA dispatch, model loading, server prompt-cache
// keys, and tests so empty strings, defaults, and mutual exclusions cannot diverge.
static inline bool ggml_nano_q8mv_q8p_env_on(const char * v) {
    // Matches q8p.cu: ggml_cuda_q8p_enabled().
    return v != NULL && v[0] != '\0' && strcmp(v, "0") != 0;
}

static inline bool ggml_nano_q8mv_active_from_env(const char * q8mv_env, const char * q8p_env) {
    // Reject simultaneous LLAMA_NANO_Q8MV and GGML_CUDA_Q8P for initial qualification so Q8P
    // repack eligibility (e.g. NK_DENSE_TC_MIN_ROWS) cannot silently change T=1 activation arithmetic.
    return ggml_nano_q8mv_parse_env(q8mv_env) && !ggml_nano_q8mv_q8p_env_on(q8p_env);
}

static inline bool ggml_nano_q8mv_atoi_def_on(const char * v) {
    // Matches inkglue.cuh:10-16 and q8a16.cu:19 (!e || atoi(e) != 0; note "" -> false).
    return v == NULL || atoi(v) != 0;
}

static inline bool ggml_nano_q8mv_atoi_def_off(const char * v) {
    // Matches ggml-cuda.cu:508 (ggml_cuda_env_flag) and GGML_CUDA_RMS_NORM_VEC.
    return v != NULL && atoi(v) != 0;
}

static inline bool ggml_nano_q8mv_graphs_disabled_env(const char * v) {
    // Matches common.cuh:1476 (ggml_cuda_disable_graphs_env).
    return v != NULL && v[0] != '\0' && strcmp(v, "0") != 0;
}

static inline bool ggml_nano_q8mv_graph_opt_env(const char * v) {
    // Matches ggml-cuda.cu:26227 (GGML_CUDA_GRAPH_OPT == 1 enables concurrent_events).
    return v != NULL && atoi(v) == 1;
}

static inline int ggml_nano_q8mv_q8a16_maxt_env(const char * v) {
    // Matches q8a16.cu:23-29 (ggml_cuda_q8a16_max_t).
    const int x = v != NULL ? atoi(v) : 8;
    return x < 0 ? 0 : (x > 8 ? 8 : x);
}

static inline bool ggml_nano_q8mv_nk_enabled_env(const char * v) {
    // Matches nk-dense-tc.cu:62-66 (ggml_cuda_nk_dense_tc_enabled).
    return v == NULL || strcmp(v, "0") != 0;
}

static inline int ggml_nano_q8mv_nk_nonneg_env(const char * v, int def_val) {
    // Matches nk-dense-tc.cu:46-59 (nk_parse_nonneg_env).
    if (v == NULL || v[0] == '\0') {
        return def_val;
    }
    char * end = NULL;
    const long x = strtol(v, &end, 10);
    if (end == v || *end != '\0') {
        return def_val;
    }
    if (x < 0) {
        return 0;
    }
    return x > INT_MAX ? INT_MAX : (int) x;
}

static inline int ggml_nano_q8mv_nk_mint_env(const char * v) {
    // Matches nk-dense-tc.cu:110-113 (nk_dense_tc_min_t).
    const int x = ggml_nano_q8mv_nk_nonneg_env(v, 4);
    return x < 1 ? 1 : (x > 8 ? 8 : x);
}

static inline int ggml_nano_q8mv_bf16_det_mode_env(const char * v) {
    // Matches bf16-det.cu:316-335 (bf16_det_mode).
    if (v == NULL || v[0] == '\0') {
        return 0;
    }
    const size_t len = strlen(v);
    if (len > 5) {
        return 0;
    }
    char buf[6];
    for (size_t i = 0; i < len; ++i) {
        const char c = v[i];
        buf[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
    }
    buf[len] = '\0';
    if (strcmp(buf, "0") == 0 || strcmp(buf, "off") == 0 || strcmp(buf, "false") == 0 || strcmp(buf, "no") == 0) {
        return 0;
    }
    if (strcmp(buf, "1") == 0 || strcmp(buf, "2") == 0 || strcmp(buf, "3") == 0 ||
            strcmp(buf, "on") == 0 || strcmp(buf, "true") == 0 || strcmp(buf, "yes") == 0) {
        return 3;
    }
    if (strcmp(buf, "8") == 0) {
        return 8;
    }
    if (strcmp(buf, "9") == 0) {
        return 9;
    }
    return 0;
}

static inline int ggml_nano_q8mv_bf16_det_min_n_env(const char * v) {
    // Matches bf16-det.cu:295-307 (bf16_det_env("GGML_CUDA_BF16_DET_MIN_N", 9)).
    if (v == NULL || v[0] == '\0') {
        return 9;
    }
    const size_t len = strlen(v);
    if (len <= 5) {
        char buf[6];
        for (size_t i = 0; i < len; ++i) {
            const char c = v[i];
            buf[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
        }
        buf[len] = '\0';
        if (strcmp(buf, "off") == 0 || strcmp(buf, "false") == 0 || strcmp(buf, "no") == 0) {
            return 0;
        }
    }
    return atoi(v);
}

static inline int ggml_nano_q8mv_q8tc_mode_env(const char * v) {
    // Matches q8tc.cu:20-23 (ggml_cuda_q8tc_mode).
    const int x = v != NULL ? atoi(v) : 0;
    return (x == 1 || x == 2) ? x : 0;
}

static inline int ggml_nano_q8mv_q8tc_mint_env(const char * v) {
    // Matches q8tc.cu:25-28 (ggml_cuda_q8tc_min_t).
    const int x = v != NULL ? atoi(v) : 4;
    return x < 2 ? 2 : x;
}

static inline bool ggml_nano_q8mv_eq1_env(const char * v) {
    // Matches q8tc.cu (Q8TC_IA / Q8TC_PIPE / Q8TC_MU), q8tc-sk.cu, q8tc-wide.cu, q8tc-fwo.cu.
    return v != NULL && atoi(v) == 1;
}

static inline int ggml_nano_q8mv_q8tc_db_env(const char * v) {
    // Matches q8tc-db.cu:16-21 (q8tc_db_mode).
    return (v != NULL && v[0] != '\0') ? atoi(v) : 0;
}

static inline int ggml_nano_q8mv_nk_head_path_env(const char * v) {
    // Matches nk-dense-tc.cu:120-133 (0=auto, 1=tc, 2=grid).
    if (v == NULL) {
        return 0;
    }
    if (strcmp(v, "tc") == 0) {
        return 1;
    }
    if (strcmp(v, "grid") == 0) {
        return 2;
    }
    return 0;
}

static inline uint32_t ggml_nano_q8mv_wstable_env(const char * v) {
    // Matches wstable.cu:8-18 (plus graph-level bit 128 in llama-graph.cpp -> 0x1FFu).
    if (v == NULL || v[0] == '\0') {
        return 0u;
    }
    char * end = NULL;
    const unsigned long x = strtoul(v, &end, 0);
    if (end == v || *end != '\0') {
        return 0u;
    }
    return (uint32_t) (x & 0x1FFu);
}

static inline int ggml_nano_q8mv_mu_groups_env(const char * v) {
    // Matches ggml-cuda.cu:5246 (ggml_cuda_mu_env_mode).
    const int x = v != NULL ? atoi(v) : 0;
    return (x == 1 || x == 2) ? x : 0;
}

static inline int ggml_nano_q8mv_mmq_few_env(const char * v) {
    // Matches ggml-cuda.cu:5333 (ggml_cuda_mmq_few_mode).
    if (v == NULL || v[0] == '\0' || strcmp(v, "0") == 0) {
        return 0;
    }
    if (strcmp(v, "1") == 0) { return 1; }
    if (strcmp(v, "2") == 0) { return 2; }
    if (strcmp(v, "draft") == 0)  { return 3; }
    if (strcmp(v, "draftx") == 0) { return 4; }
    return 0;
}

static inline int ggml_nano_q8mv_mmq_exact_env(const char * v) {
    // Matches ggml-cuda.cu:5361 (ggml_cuda_mmq_exact_mode).
    if (v == NULL || v[0] == '\0' || strcmp(v, "0") == 0) {
        return 0;
    }
    if (strcmp(v, "1") == 0) { return 1; }
    if (strcmp(v, "2") == 0) { return 2; }
    return 0;
}

// Matches mmvq.cu:681-695 (GGML_MMVQ_NMAX="q8_0=3,q6_K=5"):
// exact comma-separated name=atoll(val) entries with first-match-wins per type name.
// Canonicalizes distinct type entries in sorted order into (count, FNV-1a hash);
// falls back to hashing the full raw string if > 64 entries or a name exceeds 31 bytes.
static inline void ggml_nano_q8mv_mmvq_nmax_hash(const char * v, int * out_count, uint64_t * out_hash) {
    struct nmax_ent_c { char name[32]; long long val; };
    if (out_count != NULL) { *out_count = 0; }
    if (out_hash  != NULL) { *out_hash  = 0ull; }
    if (v == NULL || v[0] == '\0') {
        return;
    }
    struct nmax_ent_c ents[64];
    int n_ent = 0;
    bool overflow = false;
    const char * p = v;
    while (*p != '\0') {
        const char * end = p;
        while (*end != '\0' && *end != ',') { ++end; }
        const char * eq = p;
        while (eq < end && *eq != '=') { ++eq; }
        if (eq < end && eq > p) {
            const size_t nlen = (size_t) (eq - p);
            if (nlen >= sizeof(ents[0].name)) {
                overflow = true;
            } else {
                char nm[32];
                memcpy(nm, p, nlen);
                nm[nlen] = '\0';
                // First matching entry for a type name wins (exact mmvq.cu loop order).
                bool seen = false;
                for (int i = 0; i < n_ent; ++i) {
                    if (strcmp(ents[i].name, nm) == 0) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) {
                    if (n_ent < 64) {
                        memcpy(ents[n_ent].name, nm, nlen + 1);
                        ents[n_ent].val = strtoll(eq + 1, NULL, 10);
                        ++n_ent;
                    } else {
                        overflow = true;
                    }
                }
            }
        }
        p = (*end == ',') ? (end + 1) : end;
    }
    if (overflow) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (const char * q = v; *q != '\0'; ++q) {
            h ^= (uint64_t) (unsigned char) *q;
            h *= 0x100000001b3ull;
        }
        if (out_count != NULL) { *out_count = -1; }
        if (out_hash  != NULL) { *out_hash  = h == 0ull ? 1ull : h; }
        return;
    }
    if (n_ent == 0) {
        return;
    }
    for (int i = 1; i < n_ent; ++i) {
        struct nmax_ent_c cur = ents[i];
        int j = i - 1;
        while (j >= 0 && strcmp(ents[j].name, cur.name) > 0) {
            ents[j + 1] = ents[j];
            --j;
        }
        ents[j + 1] = cur;
    }
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < n_ent; ++i) {
        for (const char * q = ents[i].name; *q != '\0'; ++q) {
            h ^= (uint64_t) (unsigned char) *q;
            h *= 0x100000001b3ull;
        }
        h ^= (uint64_t) '='; h *= 0x100000001b3ull;
        h ^= (uint64_t) ents[i].val; h *= 0x100000001b3ull;
        h ^= (uint64_t) ','; h *= 0x100000001b3ull;
    }
    if (out_count != NULL) { *out_count = n_ent; }
    if (out_hash  != NULL) { *out_hash  = h == 0ull ? 1ull : h; }
}

// Mirrors mmvq.cu:681-705 for GGML_TYPE_Q8_0 on Ampere (default MMVQ_MAX_BATCH_SIZE = 8).
static inline bool ggml_nano_q8mv_mmvq_allows_q8(const char * nmax_spec, int64_t ne11) {
    if (nmax_spec != NULL && nmax_spec[0] != '\0') {
        const char * tn = "q8_0";
        const size_t tl = 4;
        const char * p = nmax_spec;
        while (*p != '\0') {
            const char * end = p;
            while (*end != '\0' && *end != ',') { ++end; }
            const char * eq = p;
            while (eq < end && *eq != '=') { ++eq; }
            if (eq < end && (size_t) (eq - p) == tl && memcmp(p, tn, tl) == 0) {
                return ne11 <= (int64_t) strtoll(eq + 1, NULL, 10);
            }
            p = (*end == ',') ? (end + 1) : end;
        }
    }
    return ne11 <= 8;
}

// Matches q8tc.cu:38-71 (q8tc_m1_sel) when GGML_CUDA_Q8TC=2.
// Parses valid "<kind>[lo[-hi]]" entries (kind in {g,o,q,f,d}, lo <= hi), deduplicates and
// sorts up to 64 selectors for order-independent canonical hashing, and writes count + FNV-1a hash.
// Unset, empty, or invalid-only strings (e.g. "0") yield count=0, hash=0.
static inline void ggml_nano_q8mv_q8tc_m1_hash(const char * v, int * out_count, uint64_t * out_hash) {
    struct q8tc_sel_c { char kind; int lo; int hi; };
    if (out_count != NULL) { *out_count = 0; }
    if (out_hash  != NULL) { *out_hash  = 0ull; }
    if (v == NULL || v[0] == '\0') {
        return;
    }
    struct q8tc_sel_c sels[64];
    int n_buf = 0;
    int n_tot = 0;
    uint64_t overflow_h = 0xcbf29ce484222325ull;
    const char * p = v;
    while (*p != '\0') {
        while (*p == ',' || *p == ' ' || *p == '\t') { ++p; }
        if (*p == '\0') { break; }
        struct q8tc_sel_c s;
        s.kind = *p++;
        s.lo   = 0;
        s.hi   = 1 << 30;
        if (*p >= '0' && *p <= '9') {
            char * q = NULL;
            s.lo = s.hi = (int) strtol(p, &q, 10);
            p = q;
            if (*p == '-') {
                const char * h = p + 1;
                s.hi = (int) strtol(h, &q, 10);
                s.hi = (q == h) ? (1 << 30) : s.hi;
                p = q;
            }
        }
        while (*p == ' ' || *p == '\t') { ++p; }
        const bool kind_ok = (s.kind == 'g' || s.kind == 'o' || s.kind == 'q' || s.kind == 'f' || s.kind == 'd');
        if (kind_ok && s.lo <= s.hi && (*p == '\0' || *p == ',')) {
            if (n_buf < 64) {
                sels[n_buf++] = s;
            }
            ++n_tot;
            overflow_h ^= (uint64_t) (unsigned char) s.kind; overflow_h *= 0x100000001b3ull;
            overflow_h ^= (uint64_t) (uint32_t) s.lo;        overflow_h *= 0x100000001b3ull;
            overflow_h ^= (uint64_t) (uint32_t) s.hi;        overflow_h *= 0x100000001b3ull;
        } else {
            while (*p != '\0' && *p != ',') { ++p; }
        }
        if (*p == ',') { ++p; }
    }
    if (n_tot == 0) {
        return;
    }
    if (n_tot > 64) {
        if (out_count != NULL) { *out_count = n_tot; }
        if (out_hash  != NULL) { *out_hash  = overflow_h == 0ull ? 1ull : overflow_h; }
        return;
    }
    for (int i = 1; i < n_buf; ++i) {
        struct q8tc_sel_c cur = sels[i];
        int j = i - 1;
        while (j >= 0 && (sels[j].kind > cur.kind ||
                (sels[j].kind == cur.kind && (sels[j].lo > cur.lo ||
                 (sels[j].lo == cur.lo && sels[j].hi > cur.hi))))) {
            sels[j + 1] = sels[j];
            --j;
        }
        sels[j + 1] = cur;
    }
    int uniq = 0;
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < n_buf; ++i) {
        if (i > 0 && sels[i].kind == sels[i - 1].kind &&
                sels[i].lo == sels[i - 1].lo && sels[i].hi == sels[i - 1].hi) {
            continue;
        }
        ++uniq;
        h ^= (uint64_t) (unsigned char) sels[i].kind; h *= 0x100000001b3ull;
        h ^= (uint64_t) (uint32_t) sels[i].lo;        h *= 0x100000001b3ull;
        h ^= (uint64_t) (uint32_t) sels[i].hi;        h *= 0x100000001b3ull;
    }
    if (out_count != NULL) { *out_count = uniq; }
    if (out_hash  != NULL) { *out_hash  = h == 0ull ? 1ull : h; }
}

struct ggml_nano_q8mv_env_inputs {
    const char * nano_q8mv;
    const char * nano_q8mv_splitk;
    const char * q8p;
    const char * disable_fusion;
    const char * inkglue;
    const char * inkglue_mmg;
    const char * inkglue_mmgv;
    const char * inkglue_normq;
    const char * inkglue_normqv;
    const char * inkglue_deps;
    const char * rms_norm_vec;
    const char * graph_opt;
    const char * disable_graphs;
    const char * bf16_det;
    const char * bf16_det_min_n;
    const char * q8a16;
    const char * q8a16_maxt;
    const char * q8a16_moe;
    const char * q8tc;
    const char * q8tc_mint;
    const char * q8tc_m1;
    const char * q8tc_ia;
    const char * q8tc_pipe;
    const char * q8tc_db;
    const char * q8tc_db_ia;
    const char * q8tc_db_head;
    const char * q8tc_sk;
    const char * q8tc_mu;
    const char * q8tc_w32;
    const char * q8tc_fusewo;
    const char * nk_dense_tc;
    const char * nk_min_rows;
    const char * nk_max_rows;
    const char * nk_mint;
    const char * nk_head_path;
    const char * wstable;
    const char * mu_groups;
    const char * mu_groups_draft;
    const char * mmvq_nmax;
    const char * mmq_few;
    const char * mmq_exact;
};

struct ggml_nano_q8mv_effective_state {
    bool     requested;
    bool     q8p_blocked;
    bool     active;
    bool     splitk;
    bool     fuse_on;
    bool     graphs_off;
    bool     gopt_req;
    bool     gopt_eff;
    bool     inkg_on;
    bool     mmg_eff;
    bool     mmgv_eff;
    bool     nq_eff;
    bool     nqv_eff;
    bool     inkg_deps;
    bool     rms_norm_vec;
    int      bf16_det_mode;
    int      bf16_det_min_n;
    bool     q8a16_on;
    int      q8a16_maxt;
    bool     q8a16_moe;
    int      q8tc_mode;
    int      q8tc_mint;
    int      q8tc_m1_count;
    uint64_t q8tc_m1_hash;
    bool     q8tc_ia;
    bool     q8tc_pipe;
    int      q8tc_db;
    bool     q8tc_db_ia;
    bool     q8tc_db_head;
    bool     q8tc_sk;
    bool     q8tc_mu;
    bool     q8tc_w32;
    bool     q8tc_fusewo;
    bool     nk_on;
    int      nk_min_rows;
    int      nk_max_rows;
    int      nk_mint;
    int      nk_head_path;
    uint32_t wstable_mask;
    int      mu_groups;
    int      mu_groups_draft;
    int      mmvq_nmax_count;
    uint64_t mmvq_nmax_hash;
    int      mmq_few;
    int      mmq_exact;
};

static inline struct ggml_nano_q8mv_env_inputs ggml_nano_q8mv_read_env_inputs(void) {
    struct ggml_nano_q8mv_env_inputs in;
    in.nano_q8mv        = getenv("LLAMA_NANO_Q8MV");
    in.nano_q8mv_splitk = getenv("LLAMA_NANO_Q8MV_SPLITK");
    in.q8p              = getenv("GGML_CUDA_Q8P");
    in.disable_fusion   = getenv("GGML_CUDA_DISABLE_FUSION");
    in.inkglue          = getenv("GGML_CUDA_INKGLUE");
    in.inkglue_mmg      = getenv("GGML_CUDA_INKGLUE_MMG");
    in.inkglue_mmgv     = getenv("GGML_CUDA_INKGLUE_MMGV");
    in.inkglue_normq    = getenv("GGML_CUDA_INKGLUE_NORMQ");
    in.inkglue_normqv   = getenv("GGML_CUDA_INKGLUE_NORMQV");
    in.inkglue_deps     = getenv("GGML_CUDA_INKGLUE_DEPS");
    in.rms_norm_vec     = getenv("GGML_CUDA_RMS_NORM_VEC");
    in.graph_opt        = getenv("GGML_CUDA_GRAPH_OPT");
    in.disable_graphs   = getenv("GGML_CUDA_DISABLE_GRAPHS");
    in.bf16_det         = getenv("GGML_CUDA_BF16_DET");
    in.bf16_det_min_n   = getenv("GGML_CUDA_BF16_DET_MIN_N");
    in.q8a16            = getenv("GGML_CUDA_Q8A16");
    in.q8a16_maxt       = getenv("GGML_CUDA_Q8A16_MAXT");
    in.q8a16_moe        = getenv("GGML_CUDA_Q8A16_MOE");
    in.q8tc             = getenv("GGML_CUDA_Q8TC");
    in.q8tc_mint        = getenv("GGML_CUDA_Q8TC_MINT");
    in.q8tc_m1          = getenv("GGML_CUDA_Q8TC_M1");
    in.q8tc_ia          = getenv("GGML_CUDA_Q8TC_IA");
    in.q8tc_pipe        = getenv("GGML_CUDA_Q8TC_PIPE");
    in.q8tc_db          = getenv("GGML_CUDA_Q8TC_DB");
    in.q8tc_db_ia       = getenv("GGML_CUDA_Q8TC_DB_IA");
    in.q8tc_db_head     = getenv("GGML_CUDA_Q8TC_DB_HEAD");
    in.q8tc_sk          = getenv("GGML_CUDA_Q8TC_SK");
    in.q8tc_mu          = getenv("GGML_CUDA_Q8TC_MU");
    in.q8tc_w32         = getenv("GGML_CUDA_Q8TC_W32");
    in.q8tc_fusewo      = getenv("GGML_CUDA_Q8TC_FUSEWO");
    in.nk_dense_tc      = getenv("GGML_CUDA_NK_DENSE_TC");
    in.nk_min_rows      = getenv("GGML_CUDA_NK_DENSE_TC_MIN_ROWS");
    in.nk_max_rows      = getenv("GGML_CUDA_NK_DENSE_TC_MAX_ROWS");
    in.nk_mint          = getenv("GGML_CUDA_NK_DENSE_TC_MINT");
    in.nk_head_path     = getenv("GGML_CUDA_NK_DENSE_TC_HEAD_PATH");
    in.wstable          = getenv("GGML_CUDA_WSTABLE");
    in.mu_groups        = getenv("GGML_CUDA_MU_GROUPS");
    in.mu_groups_draft  = getenv("GGML_CUDA_MU_GROUPS_DRAFT");
    in.mmvq_nmax        = getenv("GGML_MMVQ_NMAX");
    in.mmq_few          = getenv("GGML_CUDA_MMQ_FEW");
    in.mmq_exact        = getenv("GGML_CUDA_MMQ_EXACT");
    return in;
}

static inline struct ggml_nano_q8mv_effective_state ggml_nano_q8mv_eval_env(
        const struct ggml_nano_q8mv_env_inputs * in) {
    struct ggml_nano_q8mv_effective_state st;
    memset(&st, 0, sizeof(st));
    if (in == NULL) {
        return st;
    }
    const bool q8p_on = ggml_nano_q8mv_q8p_env_on(in->q8p);
    st.requested      = ggml_nano_q8mv_parse_env(in->nano_q8mv);
    st.q8p_blocked    = st.requested && q8p_on;
    st.active         = st.requested && !q8p_on;
    st.splitk         = st.active && ggml_nano_q8mv_parse_env(in->nano_q8mv_splitk);
    st.fuse_on        = !ggml_nano_q8mv_atoi_def_off(in->disable_fusion);
    st.graphs_off     = ggml_nano_q8mv_graphs_disabled_env(in->disable_graphs);
    st.gopt_req       = ggml_nano_q8mv_graph_opt_env(in->graph_opt);
    st.gopt_eff       = st.gopt_req && !st.graphs_off;
    // Do NOT suppress inkg_on / mmg_eff / nq_eff / inkg_deps on gopt_eff: GRAPH_OPT=1 only
    // suppresses INKGLUE when the optimizer actually emits concurrent_events (it returns early
    // on borrowed scratch, GDN state_dst writes, or graphs with no concurrent branches).
    st.inkg_on        = st.fuse_on && ggml_nano_q8mv_atoi_def_on(in->inkglue);
    st.mmg_eff        = st.inkg_on && ggml_nano_q8mv_atoi_def_on(in->inkglue_mmg);
    st.mmgv_eff       = st.inkg_on && ggml_nano_q8mv_atoi_def_on(in->inkglue_mmgv);
    st.rms_norm_vec   = ggml_nano_q8mv_atoi_def_off(in->rms_norm_vec);
    st.nq_eff         = st.inkg_on && ggml_nano_q8mv_atoi_def_on(in->inkglue_normq) && !st.rms_norm_vec;
    st.nqv_eff        = st.nq_eff && ggml_nano_q8mv_atoi_def_on(in->inkglue_normqv);
    st.inkg_deps      = st.inkg_on && ggml_nano_q8mv_atoi_def_on(in->inkglue_deps);
    st.bf16_det_mode  = ggml_nano_q8mv_bf16_det_mode_env(in->bf16_det);
    st.bf16_det_min_n = st.bf16_det_mode != 0 ? ggml_nano_q8mv_bf16_det_min_n_env(in->bf16_det_min_n) : 0;
    st.q8a16_on       = ggml_nano_q8mv_atoi_def_on(in->q8a16);
    st.q8a16_maxt     = st.q8a16_on ? ggml_nano_q8mv_q8a16_maxt_env(in->q8a16_maxt) : 0;
    st.q8a16_moe      = st.q8a16_on && ggml_nano_q8mv_atoi_def_off(in->q8a16_moe);
    // Do NOT gate Q8TC selectors on q8a16_on: wide Q8TC dispatch (ggml_cuda_q8tc_w32_mul_mat
    // and ggml_cuda_q8tc_wide at ggml-cuda.cu:5786-5799) runs independently of GGML_CUDA_Q8A16.
    st.q8tc_mode      = ggml_nano_q8mv_q8tc_mode_env(in->q8tc);
    st.q8tc_mint      = st.q8tc_mode != 0 ? ggml_nano_q8mv_q8tc_mint_env(in->q8tc_mint) : 0;
    if (st.q8tc_mode == 2) {
        ggml_nano_q8mv_q8tc_m1_hash(in->q8tc_m1, &st.q8tc_m1_count, &st.q8tc_m1_hash);
    }
    const bool raw_ia   = ggml_nano_q8mv_eq1_env(in->q8tc_ia);
    const bool raw_pipe = ggml_nano_q8mv_eq1_env(in->q8tc_pipe);
    // Preserve raw Q8TC_IA whenever Q8TC is enabled (mode 1 or 2): raw ggml_cuda_q8tc_ia()
    // disables Q8TC split-K (q8tc-sk.cu:92) and Q8TC-W32 (q8tc.cu:248) even in mode 1.
    st.q8tc_ia        = st.q8tc_mode != 0 && raw_ia;
    st.q8tc_pipe      = st.q8tc_mode != 0 && raw_pipe;
    st.q8tc_db        = st.q8tc_mode != 0 ? ggml_nano_q8mv_q8tc_db_env(in->q8tc_db) : 0;
    st.q8tc_db_ia     = st.q8tc_mode == 2 && st.q8tc_db != 0 && raw_ia && ggml_nano_q8mv_atoi_def_off(in->q8tc_db_ia);
    st.q8tc_db_head   = st.q8tc_mode != 0 && st.q8tc_db != 0 && ggml_nano_q8mv_atoi_def_off(in->q8tc_db_head);
    st.q8tc_sk        = st.q8tc_mode != 0 && ggml_nano_q8mv_eq1_env(in->q8tc_sk);
    st.q8tc_mu        = st.q8tc_mode != 0 && ggml_nano_q8mv_eq1_env(in->q8tc_mu);
    st.q8tc_w32       = st.q8tc_mode != 0 && ggml_nano_q8mv_eq1_env(in->q8tc_w32);
    st.q8tc_fusewo    = st.q8tc_mode != 0 && st.q8a16_on && st.fuse_on && ggml_nano_q8mv_eq1_env(in->q8tc_fusewo);
    st.nk_on          = ggml_nano_q8mv_nk_enabled_env(in->nk_dense_tc);
    st.nk_min_rows    = st.nk_on ? ggml_nano_q8mv_nk_nonneg_env(in->nk_min_rows, 16385) : 0;
    st.nk_max_rows    = st.nk_on ? ggml_nano_q8mv_nk_nonneg_env(in->nk_max_rows, 0) : 0;
    st.nk_mint        = st.nk_on ? ggml_nano_q8mv_nk_mint_env(in->nk_mint) : 0;
    st.nk_head_path   = st.nk_on ? ggml_nano_q8mv_nk_head_path_env(in->nk_head_path) : 0;
    st.wstable_mask   = ggml_nano_q8mv_wstable_env(in->wstable);
    st.mu_groups       = ggml_nano_q8mv_mu_groups_env(in->mu_groups);
    st.mu_groups_draft = ggml_nano_q8mv_mu_groups_env(in->mu_groups_draft);
    ggml_nano_q8mv_mmvq_nmax_hash(in->mmvq_nmax, &st.mmvq_nmax_count, &st.mmvq_nmax_hash);
    st.mmq_few         = ggml_nano_q8mv_mmq_few_env(in->mmq_few);
    st.mmq_exact       = ggml_nano_q8mv_mmq_exact_env(in->mmq_exact);
    return st;
}

// Keep alternative stock arithmetic when a selector can displace the T=1 F32 kernel.
static inline bool ggml_nano_q8mv_f32_decode(const struct ggml_nano_q8mv_effective_state * st) {
    return st->active && st->q8a16_on && st->q8a16_maxt >= 1 && !(st->nk_on && st->nk_mint == 1) &&
           !(st->bf16_det_mode != 0 && st->bf16_det_min_n <= 1);
}

// Formats the effective routing key when st->active is true; writes "" and returns 0 when inactive
// (preserving legacy prompt-cache keys byte-for-byte). Independent arithmetic-affecting switches
// are preserved unless their inactivity is guaranteed unconditionally.
static inline int ggml_nano_q8mv_format_eff_key(
        const struct ggml_nano_q8mv_effective_state * st,
        char * buf,
        size_t buf_size) {
    if (buf == NULL || buf_size == 0) {
        return 0;
    }
    if (st == NULL || !st->active) {
        buf[0] = '\0';
        return 0;
    }
    return snprintf(buf, buf_size,
        "act=f32,f=%d,ng=%d,gopt=%d,inkg=%d,mmg=%d,mmgv=%d,nq=%d,nqv=%d,deps=%d,rmsv=%d,"
        "bdet=%d,bmin=%d,a16=%d,a16t=%d,a16m=%d,"
        "q8tc=%d,q8tct=%d,m1=%d:%016llx,ia=%d,pipe=%d,db=%d,dbia=%d,dbh=%d,sk=%d,mu=%d,w32=%d,fwo=%d,"
        "nk=%d,nkmin=%d,nkmax=%d,nkmint=%d,nkhp=%d,wst=%x,"
        "mug=%d,mugd=%d,nmax=%d:%016llx,mmqf=%d,mmqe=%d",
        (int) st->fuse_on, (int) st->graphs_off, (int) st->gopt_eff,
        (int) st->inkg_on, (int) st->mmg_eff, (int) st->mmgv_eff,
        (int) st->nq_eff, (int) st->nqv_eff, (int) st->inkg_deps,
        (int) st->rms_norm_vec,
        st->bf16_det_mode, st->bf16_det_min_n,
        (int) st->q8a16_on, st->q8a16_maxt, (int) st->q8a16_moe,
        st->q8tc_mode, st->q8tc_mint,
        st->q8tc_m1_count, (unsigned long long) st->q8tc_m1_hash,
        (int) st->q8tc_ia, (int) st->q8tc_pipe,
        st->q8tc_db, (int) st->q8tc_db_ia, (int) st->q8tc_db_head,
        (int) st->q8tc_sk, (int) st->q8tc_mu, (int) st->q8tc_w32, (int) st->q8tc_fusewo,
        (int) st->nk_on, st->nk_min_rows, st->nk_max_rows, st->nk_mint, st->nk_head_path,
        (unsigned int) st->wstable_mask,
        st->mu_groups, st->mu_groups_draft,
        st->mmvq_nmax_count, (unsigned long long) st->mmvq_nmax_hash,
        st->mmq_few, st->mmq_exact);
}

// Compiled-architecture guard matching common.cuh's ampere_mma_available(cc):
// requires an NVIDIA device (cc < GGML_CUDA_CC_OFFSET_MTHREADS = 0x100000), runtime cc >= 800,
// highest compiled arch for cc >= 800 (so pre-Ampere PTX on an sm_86 GPU never reaches NO_DEVICE_CODE),
// and warp_size == 32.
static inline bool ggml_nano_q8mv_arch_ok(int cc, int highest_compiled_cc, int warp_size) {
    return cc >= 800 && cc < 0x100000 && highest_compiled_cc >= 800 && warp_size == 32;
}

// Matches ggml_cuda_borrowed_plan hardware/cuBLAS support contract:
// Ampere NVIDIA GPUs (sm_80..sm_87: cc in [800, 890)) with cuBLAS >= 11.2 (non-HIP/non-MUSA).
static inline bool ggml_nano_q8mv_borrowed_scratch_arch_ok(
        int  cc,
        bool is_hip_or_musa,
        int  cublas_major,
        int  cublas_minor) {
    if (is_hip_or_musa) {
        return false;
    }
    if (cublas_major < 11 || (cublas_major == 11 && cublas_minor < 2)) {
        return false;
    }
    return cc >= 800 && cc < 890;
}

// Persistent-head occupancy cache encoding:
//   0   = uncached
//   > 0 = genuinely measured by cudaOccupancyMaxActiveBlocksPerMultiprocessor
//   < 0 = fallback block count cached after an occupancy query failure (rejected by qualification)
static inline int ggml_nano_q8mv_occ_encode(int blks, bool measured) {
    if (blks <= 0) {
        return 0;
    }
    return measured ? blks : -blks;
}

static inline int ggml_nano_q8mv_occ_decode(int raw) {
    return raw > 0 ? raw : (raw < 0 ? -raw : 0);
}

static inline bool ggml_nano_q8mv_occ_is_measured(int raw) {
    return raw > 0;
}

// Mirrors q8tc-sk.cu:88-131 split-K eligibility for single-matrix Q8TC launches
// (proving raw Q8TC_IA disables split-K even when Q8TC mode == 1).
static inline int ggml_nano_q8mv_q8tc_sk_splits(
        const struct ggml_nano_q8mv_effective_state * st,
        int T,
        int64_t m,
        int64_t k,
        int nsm) {
    if (st == NULL || st->q8tc_mode == 0 || !st->q8tc_sk || st->q8tc_db != 0 ||
            st->q8tc_ia || st->q8tc_pipe || T < st->q8tc_mint || T > 8) {
        return 0;
    }
    if (k <= 0 || (k % 32) != 0 || m < 1 || m > 16384 || nsm < 1) {
        return 0;
    }
    const int nb = (int) (k / 32);
    if (nb < 8 || (nb % 8) != 0) {
        return 0;
    }
    const int nch = nb / 8;
    const int ntiles = (int) ((m + 15) / 16);
    const int target_ctas = 4 * nsm;
    if (ntiles >= target_ctas || nch < 6) {
        return 0;
    }
    int nsplits = (target_ctas + ntiles - 1) / ntiles;
    const int max_s = (nch / 3) < 8 ? (nch / 3) : 8;
    if (nsplits > max_s) {
        nsplits = max_s;
    }
    if (nsplits > 2 && nch / nsplits < 6 && (nch % (nsplits - 1) == 0) && ((nch / (nsplits - 1)) % 3 == 0)) {
        --nsplits;
    }
    if (nsplits < 2) {
        return 0;
    }
    const int min_ch = nch / nsplits;
    const int nw = (min_ch > 9) ? 6 : 3;
    return min_ch >= nw ? nsplits : 0;
}

// Mirrors q8tc.cu:248-288 wide Q8TC-W32 eligibility (independent of GGML_CUDA_Q8A16).
static inline bool ggml_nano_q8mv_q8tc_w32_takes(
        const struct ggml_nano_q8mv_effective_state * st,
        int T) {
    return st != NULL && st->q8tc_mode != 0 && st->q8tc_w32 && !st->q8tc_ia && !st->q8tc_pipe &&
           T >= 9 && T <= 32 && 8 >= st->q8tc_mint;
}

// Mirrors ggml-cuda.cu:5285-5295 MU_GROUPS column-group count for T in 9..32.
static inline int ggml_nano_q8mv_mu_group_count(int mode, int64_t T, int n_seqs) {
    if (mode == 0 || T <= 8 || T > 32) {
        return 0;
    }
    if (mode == 1 && n_seqs >= 2 && (T % n_seqs) == 0 && (T / n_seqs) >= 2 && (T / n_seqs) <= 8) {
        return n_seqs;
    }
    return (int) ((T + 7) / 8);
}

// Mirrors mmvq-q8dense.cu single-matrix route selection so tests derive small-M expectations
// from the actual device SM count (e.g. M=1536 takes cta_sk only when 1536 < 24*nsm, i.e. nsm > 64).
static inline const char * ggml_nano_q8mv_expected_single_route(
        int64_t m, int64_t k, int nsm, bool splitk_on) {
    const int64_t nb = k / 32;
    if (nsm <= 0 || m <= 0 || nb < 8) {
        return "nano_q8mv_single";
    }
    if (splitk_on && nb >= 32 && (nb / 16) >= 2 &&
            (m < 24LL * (int64_t) nsm || (nb > 128 && m <= 4096))) {
        return "nano_q8mv_splitk";
    }
    if (m < 24LL * (int64_t) nsm && nb >= 16) {
        return "nano_q8mv_cta_sk";
    }
    if (m > 65536 && nb <= 128) {
        return "nano_q8mv_persistent";
    }
    return "nano_q8mv_single";
}

// Pure geometry classification of a tensor against a matched planar Q8_0 registry entry.
// Shared between q8p.cu and CPU unit tests so planar / incompatible-view rules stay exact.
enum ggml_q8p_geom_state {
    GGML_Q8P_GEOM_NONE     = 0,
    GGML_Q8P_GEOM_PLANAR   = 1,
    GGML_Q8P_GEOM_INCOMPAT = 2,
};

static inline enum ggml_q8p_geom_state ggml_q8p_classify_matched_entry(
        const struct ggml_tensor * t,
        bool                       ptr_in_entry,
        bool                       root_in_entry,
        uintptr_t                  entry_base_ptr,
        size_t                     entry_nbytes,
        int64_t                    entry_nb,
        size_t                     entry_row_bytes) {
    if (t == NULL) {
        return GGML_Q8P_GEOM_NONE;
    }
    if (!ptr_in_entry) {
        return root_in_entry ? GGML_Q8P_GEOM_INCOMPAT : GGML_Q8P_GEOM_NONE;
    }
    if (t->type != GGML_TYPE_Q8_0) {
        return GGML_Q8P_GEOM_INCOMPAT;
    }
    const uintptr_t ptr = (uintptr_t) t->data;
    const size_t block_bytes = ggml_type_size(GGML_TYPE_Q8_0);
    if (ptr < entry_base_ptr || ptr - entry_base_ptr >= entry_nbytes ||
            entry_nb <= 0 || t->ne[0] % 32 != 0 || t->ne[0] / 32 != entry_nb ||
            entry_row_bytes % block_bytes != 0 || entry_row_bytes / block_bytes != (uint64_t) entry_nb ||
            t->nb[0] != block_bytes || t->nb[1] != entry_row_bytes) {
        return GGML_Q8P_GEOM_INCOMPAT;
    }
    const size_t offs = (size_t) (ptr - entry_base_ptr);
    if (offs % entry_row_bytes != 0 || entry_row_bytes > entry_nbytes - offs) {
        return GGML_Q8P_GEOM_INCOMPAT;
    }

    // Bound each stride before multiplying. ggml_nbytes() assumes the descriptor is valid.
    size_t remaining = entry_nbytes - offs - entry_row_bytes;
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] <= 0) {
            return GGML_Q8P_GEOM_INCOMPAT;
        }
        const size_t stride = t->nb[i];
        if (t->ne[i] > 1 && stride != 0) {
            if (stride % entry_row_bytes != 0 || (uint64_t) (t->ne[i] - 1) > remaining / stride) {
                return GGML_Q8P_GEOM_INCOMPAT;
            }
            remaining -= (size_t) (t->ne[i] - 1) * stride;
        }
    }
    return GGML_Q8P_GEOM_PLANAR;
}

// Pure BF16_DET Q8_0 weight eligibility rule: rejects any weight touching planar Q8P storage
// (both valid PLANAR and INCOMPAT views), preventing +272 B views of >256-row planar bases
// from entering BF16_DET before the ordinary incompatible-view abort.
static inline bool ggml_bf16_det_q8_weight_allowed(
        int                        bf16_det_mode,
        const struct ggml_tensor * w,
        enum ggml_q8p_geom_state   q8p_state) {
    if (bf16_det_mode == 0 || w == NULL || w->ne[1] > 256 || w->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (q8p_state != GGML_Q8P_GEOM_NONE) {
        return false;
    }
    if (bf16_det_mode == 3) {
        return strstr(w->name, "ssm_alpha") != NULL || strstr(w->name, "ssm_beta") != NULL;
    }
    return true;
}

// Canonical ABI for ggml_backend_cuda_nk_dense_tc_run registered in ggml-cuda.cu.
// Shared between ggml-cuda.cu (verified via static_assert) and tests/test-backend-ops.cpp
// so function-pointer casts cannot drift in parameter count or order.
struct ggml_backend;
typedef bool (*ggml_cuda_nk_dense_tc_run_fn)(
        struct ggml_backend *,
        bool,
        const struct ggml_tensor *,
        const struct ggml_tensor *,
        struct ggml_tensor *);

#ifdef __cplusplus
}
#endif
