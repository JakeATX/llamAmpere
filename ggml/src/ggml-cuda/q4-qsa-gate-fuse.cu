// [Q4_QSA_GATE_FUSE] Fuses D=256 QSA output sigmoid gate (GGML_OP_QWEN4_ATTN_GATE_MUL),
// optional H256 inverse Hadamard rotation (TURBO_WHT plain256 or SJ-KVaRN rot256), and
// optional AI65 S128 activation prep directly into the FlashAttention combine/fixup epilogue.

#include "q4-qsa-gate-fuse.cuh"
#include "ai-highprec-act.cuh"
#include "ai65-verify-fast.cuh"
#include "ggml-inksj.h"
#include "q4-s128-prep.cuh"
#include "qwen4-gate-mul.cuh"
#include "turbo-wht.cuh"
#include "l2-hints.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace {

int q4_qgf_env_tristate(const char * name, int def) {
    const char * e = std::getenv(name);
    if (!e || !*e) {
        return def;
    }
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "OFF") == 0 ||
            std::strcmp(e, "false") == 0 || std::strcmp(e, "no") == 0) {
        return 0;
    }
    return std::strcmp(e, "2") == 0 ? 2 : 1;
}

bool q4_qgf_env_bool(const char * name, bool def) {
    const char * e = std::getenv(name);
    if (!e || !*e) {
        return def;
    }
    return std::atoi(e) != 0;
}

bool q4_qgf_sjkvarn_compact_dbg() {
    static const bool dbg = [] {
        const char * e = std::getenv("GGML_SJKVARN_COMPACT");
        return e != nullptr && std::strcmp(e, "2") == 0;
    }();
    return dbg;
}

size_t q4_qgf_tensor_span(const ggml_tensor * t) {
    if (t == nullptr) {
        return 0;
    }
    if (ggml_is_contiguous(t)) {
        return ggml_nbytes(t);
    }
    const size_t row0 = ggml_row_size(t->type, t->ne[0]);
    size_t last = row0;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            last += (size_t) (t->ne[d] - 1) * t->nb[d];
        }
    }
    return std::max(last, ggml_nbytes(t));
}

struct q4_qgf_tls_state {
    bool                armed         = false;
    bool                applied       = false;
    bool                apply_rot     = false;
    bool                do_in_wht     = false;
    bool                want_s128     = false;
    const void        * fa_dst_data   = nullptr;
    const ggml_tensor * fa            = nullptr;
    const ggml_tensor * wht           = nullptr;
    ggml_tensor       * gate          = nullptr;
    const float       * q_full_data   = nullptr;
    float             * gate_dst_data = nullptr;
    int                 n_head        = 0;
    int                 ne2_tok       = 0;
    int                 ne3_seq       = 0;
    int                 K             = 0;
    int                 T             = 0;
};

static thread_local q4_qgf_tls_state g_q4_qgf_tls;

} // namespace

int ggml_cuda_q4_qsa_gate_fuse_mode() {
    static const int m = q4_qgf_env_tristate("GGML_CUDA_Q4_QSA_GATE_FUSE", 1);
    return m;
}

bool ggml_cuda_q4_fa_fixup_fast_explicit_off() {
    static const bool off = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_FA_FIXUP_FAST");
        return e != nullptr && *e != '\0' && q4_qgf_env_tristate("GGML_CUDA_Q4_FA_FIXUP_FAST", 0) == 0;
    }();
    return off;
}

bool ggml_cuda_q4_aop_ranges_overlap(const void * a, size_t a_bytes, const void * b, size_t b_bytes) {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

bool ggml_cuda_q4_aop_ai65_cache_enabled() {
    static const bool on =
        q4_qgf_env_bool("GGML_CUDA_AI65NL", true) &&
        q4_qgf_env_bool("GGML_CUDA_AI65NL_VERIFY_FAST", true) &&
        q4_qgf_env_bool("LLAMA_KAIFUSE", true) &&
        q4_qgf_env_bool("GGML_CUDA_AI_PREP_CACHE", true);
    return on;
}

bool ggml_cuda_q4_aop_has_ai65nl_consumer(const ggml_cgraph * cgraph, int start_i, const ggml_tensor * gate) {
    const int limit = std::min(cgraph->n_nodes, start_i + 16);
    for (int j = start_i; j < limit; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n == nullptr || n->op == GGML_OP_NONE) {
            continue;
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] != nullptr && n->src[1] != nullptr &&
                n->src[0]->type == GGML_TYPE_AI65NL && !ggml_cuda_highprec_act_handles(n->src[0])) {
            const ggml_tensor * s1 = n->src[1];
            if (s1 == gate) {
                return true;
            }
            if ((s1->op == GGML_OP_RESHAPE || s1->op == GGML_OP_VIEW) &&
                    s1->src[0] == gate && s1->data == gate->data && ggml_is_contiguous(s1)) {
                return true;
            }
        }
        if (n->data == gate->data && n->view_src == nullptr &&
                n->op != GGML_OP_RESHAPE && n->op != GGML_OP_VIEW &&
                n->op != GGML_OP_PERMUTE && n->op != GGML_OP_TRANSPOSE) {
            return false;
        }
    }
    return false;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
bool ggml_cuda_q4_aop_reserve_s128(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * key,
        int                         T,
        int                         K,
        int8_t                  * & q_out,
        float                   * & s_out) {
    static constexpr int    AI65_LAYOUT_S128_256  = 9;
    static constexpr size_t AI65_PREP_CACHE_BYTES = 256u << 10;

    const size_t ns    = (size_t) T * (size_t) (K >> 7);
    const size_t q_off = GGML_PAD(ns * sizeof(float), 256);
    const size_t bytes = q_off + (size_t) T * (size_t) K;
    if (key == nullptr || !ggml_cuda_q4_aop_ai65_cache_enabled() || ctx.scratch_borrowed ||
            ctx.curr_stream_no != 0 || bytes > AI65_PREP_CACHE_BYTES) {
        return false;
    }
    auto & pc = ctx.ai_prep_cache;
    ggml_backend_cuda_context::ai_prep_entry * e = &pc.entries[0];
    for (auto & c : pc.entries) {
        if (c.epoch != ctx.graph_epoch) {
            e = &c;
            break;
        }
        if (c.last_use < e->last_use) {
            e = &c;
        }
    }
    if (e->ptr == nullptr || e->dev != ctx.device || e->cap < bytes) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(ctx.stream(), &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return false;
        }
        if (e->ptr != nullptr) {
            pc.retired.push_back({ e->ptr, e->cap, e->dev });
        }
        const size_t alloc_sz = std::max(AI65_PREP_CACHE_BYTES, bytes);
        if (ggml_cuda_device_malloc((void **) &e->ptr, alloc_sz, ctx.device) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        e->cap = alloc_sz;
        e->dev = ctx.device;
    }
    e->src1     = key;
    e->data     = key->data;
    e->epoch    = ctx.graph_epoch;
    e->n_rows   = T;
    e->k        = K;
    e->layout   = AI65_LAYOUT_S128_256;
    e->last_use = ++pc.tick;
    s_out = reinterpret_cast<float *>(e->ptr);
    q_out = reinterpret_cast<int8_t *>(e->ptr + q_off);
    return true;
}
#else
bool ggml_cuda_q4_aop_reserve_s128(
        ggml_backend_cuda_context &, const ggml_tensor *, int, int, int8_t * & q_out, float * & s_out) {
    q_out = nullptr;
    s_out = nullptr;
    return false;
}
#endif

bool ggml_cuda_q4_qsa_gate_fuse_match_at(
        const ggml_cgraph                * cgraph,
        int                                i,
        ggml_cuda_q4_qsa_gate_fuse_match & out) {
    out = {};
    if (cgraph == nullptr || i < 0 || i + 1 >= cgraph->n_nodes) {
        return false;
    }

    ggml_tensor * fa = cgraph->nodes[i];
    if (fa == nullptr || fa->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    if ((fa->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (fa->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    if (fa->view_src != nullptr || fa->type != GGML_TYPE_F32 || !ggml_is_contiguous(fa)) {
        return false;
    }
    if (fa->ne[0] != 256 || fa->ne[1] <= 0 || fa->ne[2] <= 0 || fa->ne[3] <= 0) {
        return false;
    }
    if (fa->src[0] == nullptr || fa->src[1] == nullptr || fa->src[2] == nullptr) {
        return false;
    }
    if (ggml_flash_attn_ext_get_lse(fa) != nullptr ||
            ggml_flash_attn_ext_get_sj_kvarn_streams(fa, nullptr, 0) > 0 ||
            ggml_flash_attn_ext_is_inksj(fa)) {
        return false;
    }
    if (ggml_node_get_use_count(cgraph, i) != 1) {
        return false;
    }

    const int64_t fa_elems = ggml_nelements(fa);
    const ggml_tensor * cur = fa;
    int cur_idx = i + 1;

    ggml_tensor * wht_node = nullptr;
    if (cur_idx < cgraph->n_nodes && cgraph->nodes[cur_idx] != nullptr &&
            cgraph->nodes[cur_idx]->op == GGML_OP_TURBO_WHT) {
        ggml_tensor * wht = cgraph->nodes[cur_idx];
        if (ggml_cuda_fattn_sj_kvarn_rot(fa) || wht->src[0] != cur || wht->src[1] != nullptr) {
            return false;
        }
        if ((wht->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (wht->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (wht->view_src != nullptr || wht->type != GGML_TYPE_F32 || !ggml_is_contiguous(wht)) {
            return false;
        }
        if (ggml_node_get_use_count(cgraph, cur_idx) != 1 || ggml_nelements(wht) != fa_elems) {
            return false;
        }
        int group_size = 0;
        std::memcpy(&group_size, wht->op_params + sizeof(int), sizeof(int));
        if (group_size != 256) {
            return false;
        }
        wht_node = wht;
        cur      = wht;
        ++cur_idx;
    }

    ggml_tensor * rsh_node = nullptr;
    if (cur_idx < cgraph->n_nodes && cgraph->nodes[cur_idx] != nullptr &&
            cgraph->nodes[cur_idx]->op == GGML_OP_RESHAPE) {
        ggml_tensor * rsh = cgraph->nodes[cur_idx];
        if (rsh->src[0] != cur || rsh->view_src != cur || rsh->view_offs != 0) {
            return false;
        }
        if ((rsh->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (rsh->type != GGML_TYPE_F32 || !ggml_is_contiguous(rsh)) {
            return false;
        }
        if (ggml_node_get_use_count(cgraph, cur_idx) != 1 || ggml_nelements(rsh) != fa_elems) {
            return false;
        }
        rsh_node = rsh;
        cur      = rsh;
        ++cur_idx;
    }

    if (cur_idx >= cgraph->n_nodes || cgraph->nodes[cur_idx] == nullptr) {
        return false;
    }
    ggml_tensor * gate = cgraph->nodes[cur_idx];
    if (gate->op != GGML_OP_QWEN4_ATTN_GATE_MUL || gate->src[0] != cur) {
        return false;
    }
    if ((gate->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || gate->view_src != nullptr) {
        return false;
    }
    if (!ggml_cuda_qwen4_attn_gate_mul_supported(gate) || ggml_get_op_params_i32(gate, 0) != 256) {
        return false;
    }
    if (gate->ne[0] != 256 * fa->ne[1] || ggml_nelements(gate) != fa_elems) {
        return false;
    }

    out.fa   = fa;
    out.wht  = wht_node;
    out.rsh  = rsh_node;
    out.gate = gate;
    out.skip = cur_idx - i;
    return true;
}

void ggml_cuda_q4_qsa_gate_fuse_add_alloc_deps(
        const ggml_cgraph           * cgraph,
        void                        * user_data,
        ggml_cuda_q4_add_alloc_dep_t  add_alloc_dep) {
    if (cgraph == nullptr || add_alloc_dep == nullptr || ggml_cuda_q4_qsa_gate_fuse_mode() == 0) {
        return;
    }
    ggml_cuda_q4_qsa_gate_fuse_match m;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i] == nullptr || cgraph->nodes[i]->op != GGML_OP_FLASH_ATTN_EXT ||
                !ggml_cuda_q4_qsa_gate_fuse_match_at(cgraph, i, m)) {
            continue;
        }
        auto keep = [&](const ggml_tensor * t) {
            if (t == nullptr) {
                return;
            }
            const ggml_tensor * base = t;
            while (base->view_src != nullptr) {
                base = base->view_src;
            }
            if (t->data == nullptr) {
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(t), m.gate);
            }
            if (base != t && base->data == nullptr) {
                add_alloc_dep(user_data, const_cast<ggml_tensor *>(base), m.gate);
            }
        };
        keep(m.fa);
        if (m.wht != nullptr) {
            keep(m.wht);
        }
        if (m.rsh != nullptr) {
            keep(m.rsh);
        }
        keep(m.gate->src[1]);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            keep(m.fa->src[s]);
        }
        i += m.skip;
    }
}

void ggml_cuda_q4_qsa_gate_fuse_scope::enter(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph         * cgraph,
        int                         i) {
    if (active || ggml_cuda_q4_qsa_gate_fuse_mode() == 0 || q4_qgf_sjkvarn_compact_dbg() || g_q4_qgf_tls.armed) {
        return;
    }
    ggml_cuda_q4_qsa_gate_fuse_match m;
    if (!ggml_cuda_q4_qsa_gate_fuse_match_at(cgraph, i, m)) {
        return;
    }

    ggml_tensor       * fa     = m.fa;
    ggml_tensor       * gate   = m.gate;
    const ggml_tensor * q_full = gate->src[1];
    if (fa->data == nullptr || gate->data == nullptr || q_full == nullptr || q_full->data == nullptr) {
        return;
    }
    if ((((uintptr_t) fa->data | (uintptr_t) q_full->data | (uintptr_t) gate->data) & 15u) != 0) {
        return;
    }

    const int64_t K64 = gate->ne[0];
    const int64_t T64 = fa->ne[2] * fa->ne[3];
    if (K64 <= 0 || (K64 & 255) != 0 || K64 > INT_MAX ||
            T64 <= 0 || T64 > 65535 || fa->ne[1] > 65535 || fa->ne[2] > 65535 || fa->ne[3] > 65535) {
        return;
    }

    const size_t dst_bytes = (size_t) K64 * (size_t) T64 * sizeof(float);
    const size_t fa_span = std::max(
        dst_bytes,
        fa->buffer != nullptr ? ggml_backend_buffer_get_alloc_size(fa->buffer, fa) : dst_bytes);
    if (ggml_cuda_q4_aop_ranges_overlap(fa->data, fa_span, gate->data, dst_bytes) ||
            ggml_cuda_q4_aop_ranges_overlap(q_full->data, dst_bytes * 2u, gate->data, dst_bytes) ||
            (m.wht != nullptr && m.wht->data != nullptr &&
             ggml_cuda_q4_aop_ranges_overlap(m.wht->data, dst_bytes, gate->data, dst_bytes))) {
        return;
    }
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        const ggml_tensor * src = fa->src[s];
        if (src != nullptr && src->data != nullptr &&
                ggml_cuda_q4_aop_ranges_overlap(src->data, q4_qgf_tensor_span(src), gate->data, dst_bytes)) {
            return;
        }
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool want_s128 = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE &&
                           T64 >= 1 && T64 <= 8 && ggml_cuda_q4_aop_ai65_cache_enabled() &&
                           ggml_cuda_q4_aop_has_ai65nl_consumer(cgraph, i + m.skip + 1, gate);

    auto & tl = g_q4_qgf_tls;
    tl.armed         = true;
    tl.applied       = false;
    tl.apply_rot     = false;
    tl.do_in_wht     = (m.wht != nullptr);
    tl.want_s128     = want_s128;
    tl.fa_dst_data   = fa->data;
    tl.fa            = fa;
    tl.wht           = m.wht;
    tl.gate          = gate;
    tl.q_full_data   = (const float *) q_full->data;
    tl.gate_dst_data = (float *) gate->data;
    tl.n_head        = (int) fa->ne[1];
    tl.ne2_tok       = (int) fa->ne[2];
    tl.ne3_seq       = (int) fa->ne[3];
    tl.K             = (int) K64;
    tl.T             = (int) T64;

    active = true;
    skip   = m.skip;
}

int ggml_cuda_q4_qsa_gate_fuse_scope::finish() {
    if (!active) {
        return 0;
    }
    const int ret = g_q4_qgf_tls.applied ? skip : 0;
    g_q4_qgf_tls  = {};
    active        = false;
    skip          = 0;
    return ret;
}

ggml_cuda_q4_qsa_gate_fuse_scope::~ggml_cuda_q4_qsa_gate_fuse_scope() {
    if (active) {
        g_q4_qgf_tls = {};
        active       = false;
        skip         = 0;
    }
}

ggml_cuda_q4_qsa_gate_fuse_rot_scope::ggml_cuda_q4_qsa_gate_fuse_rot_scope(const ggml_tensor * dst) {
    auto & tl = g_q4_qgf_tls;
    if (tl.armed && !tl.applied && !tl.apply_rot && !tl.do_in_wht && dst != nullptr &&
            dst->data == tl.fa_dst_data && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
            dst->ne[0] == 256 && dst->ne[1] == tl.n_head && dst->ne[2] == tl.ne2_tok && dst->ne[3] == tl.ne3_seq &&
            ggml_flash_attn_ext_get_lse(dst) == nullptr) {
        prev_apply_rot = tl.apply_rot;
        tl.apply_rot   = true;
        entered        = true;
    }
}

bool ggml_cuda_q4_qsa_gate_fuse_rot_scope::applied() const {
    return entered && g_q4_qgf_tls.applied;
}

ggml_cuda_q4_qsa_gate_fuse_rot_scope::~ggml_cuda_q4_qsa_gate_fuse_rot_scope() {
    if (entered) {
        g_q4_qgf_tls.apply_rot = prev_apply_rot;
    }
}

bool ggml_cuda_q4_qsa_gate_fuse_query_fa(
        const ggml_tensor                 * KQV,
        const ggml_tensor                 * Q,
        const float                       * lse_ptr,
        ggml_cuda_q4_qsa_gate_fuse_active & info_out) {
    info_out = {};
    const auto & tl = g_q4_qgf_tls;
    if (!tl.armed || tl.applied || KQV == nullptr || Q == nullptr || lse_ptr != nullptr) {
        return false;
    }
    if (KQV->data != tl.fa_dst_data || KQV->type != GGML_TYPE_F32 || !ggml_is_contiguous(KQV) ||
            KQV->ne[0] != 256 || KQV->ne[1] != tl.n_head || KQV->ne[2] != tl.ne2_tok || KQV->ne[3] != tl.ne3_seq) {
        return false;
    }
    if (Q->ne[0] != 256 || Q->ne[1] != tl.ne2_tok || Q->ne[2] != tl.n_head || Q->ne[3] != tl.ne3_seq) {
        return false;
    }
    const bool sj_rot_on_node = ggml_cuda_fattn_sj_kvarn_rot(KQV);
    if (tl.apply_rot && sj_rot_on_node) {
        return false;
    }

    info_out.apply_sj_rot = tl.apply_rot || sj_rot_on_node;
    info_out.apply_wht    = tl.do_in_wht && !info_out.apply_sj_rot;
    info_out.want_s128    = tl.want_s128;
    info_out.T            = tl.T;
    info_out.K            = tl.K;
    info_out.n_head       = tl.n_head;
    info_out.gate         = tl.gate;
    info_out.gate_dst     = tl.gate_dst_data;
    info_out.q_full       = tl.q_full_data;
    return true;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

void ggml_cuda_q4_aop_cmp_u32(const void *, const void *, size_t, int, int, cudaStream_t) {
}

void ggml_cuda_q4_qsa_gate_fuse_begin(
        ggml_backend_cuda_context &,
        const ggml_cuda_q4_qsa_gate_fuse_active &,
        const float *,
        bool,
        bool & emit_s128_out,
        int8_t * & q_out,
        float * & s_out,
        ggml_cuda_q4_qsa_gate_fuse_verify_state *) {
    emit_s128_out = false;
    q_out = nullptr;
    s_out = nullptr;
}

void ggml_cuda_q4_qsa_gate_fuse_commit(
        ggml_backend_cuda_context &,
        const ggml_cuda_q4_qsa_gate_fuse_active &,
        bool, const int8_t *, const float *,
        const ggml_cuda_q4_qsa_gate_fuse_verify_state *,
        const char *) {
}

bool ggml_cuda_q4_qsa_gate_fuse_combine_256_try(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const float *, const float2 *,
        int, int, int, int, bool, const float *, bool, const float *) {
    return false;
}

bool ggml_cuda_q4_qsa_gate_fuse_rot_fallback_try(
        ggml_backend_cuda_context &, const ggml_tensor *) {
    return false;
}

#else

namespace {

static __global__ void k_q4_aop_cmp_u32(
        const uint32_t * __restrict__ got,
        const uint32_t * __restrict__ ref,
        const size_t                  n,
        const int                     tag,
        const int                     cmp_kind) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && got[idx] != ref[idx]) {
        const char * label = (cmp_kind == GGML_CUDA_Q4_CMP_ATTN_OUT_PREP) ? "Q4_ATTN_OUT_PREP=2" :
                             (cmp_kind == GGML_CUDA_Q4_CMP_FA_FIXUP_FAST) ? "Q4_FA_FIXUP_FAST=2" :
                                                                            "Q4_QSA_GATE_FUSE=2";
        printf("%s MISMATCH tag=%d idx=%llu got=0x%08x ref=0x%08x\n",
               label, tag, (unsigned long long) idx, got[idx], ref[idx]);
        __trap();
    }
}

static __global__ void k_q4_qgf_ref_sj_rot256(
        const float * __restrict__ src,
        float       * __restrict__ dst,
        const int64_t              nrows) {
    const int lane = threadIdx.x;
    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= nrows) {
        return;
    }
    const float * s = src + r * 256 + 8 * lane;
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = s[j];
    }
    sj_kvarn_rot256_row8(x, lane);
    float * d = dst + r * 256 + 8 * lane;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        d[j] = x[j];
    }
}

template <int ROT_MODE, bool BOUNDED, bool EMIT_S128>
__launch_bounds__(256, 1)
static __global__ void k_q4_qsa_gate_combine_256(
        const float  * __restrict__ VKQ_parts,
        const float2 * __restrict__ VKQ_meta,
        float        * __restrict__ gate_dst,
        const float  * __restrict__ q_full,
        int8_t       * __restrict__ Xq,
        float        * __restrict__ Xs,
        const int                   parallel_blocks,
        const bool                  l2_discard) {
    constexpr int D = 256;
    const int ne01     = gridDim.x;
    const int ne02     = gridDim.y;
    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int64_t row_idx = ((int64_t) sequence * ne01 + col) * ne02 + head;
    VKQ_parts += row_idx * parallel_blocks * D;
    VKQ_meta  += row_idx * parallel_blocks;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    for (int i = tid; i < 2 * parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *) VKQ_meta)[i];
    }
    __syncthreads();

    float kqmax;
    if constexpr (BOUNDED) {
        kqmax = -INFINITY;
        for (int l = 0; l < parallel_blocks; ++l) {
            kqmax = meta[l].y == 0.0f ? kqmax : max(kqmax, meta[l].x);
        }
    } else {
        kqmax = meta[0].x;
        for (int l = 1; l < parallel_blocks; ++l) {
            kqmax = max(kqmax, meta[l].x);
        }
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
    for (int l = 0; l < parallel_blocks; ++l) {
        if constexpr (BOUNDED) {
            if (meta[l].y == 0.0f) {
                continue;
            }
        }
        const float KQ_max_scale = expf(meta[l].x - kqmax);
        VKQ_numerator   += KQ_max_scale * VKQ_parts[l * D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }

    if (l2_discard) {
        __syncthreads();
        ggml_cuda_l2_discard_range(VKQ_parts, (int64_t) parallel_blocks * D * sizeof(float), tid, D);
        ggml_cuda_l2_discard_range(VKQ_meta,  (int64_t) parallel_blocks * sizeof(float2),    tid, D);
    }

    if constexpr (BOUNDED) {
        if (VKQ_denominator == 0.0f) {
            VKQ_numerator   = 0.0f;
            VKQ_denominator = 1.0f;
        }
    }

    __shared__ typename std::conditional<
        (ROT_MODE != 0 || EMIT_S128), float4, char>::type s_buf_raw[(ROT_MODE != 0 || EMIT_S128) ? 64 : 1];
    float * s_buf = reinterpret_cast<float *>(s_buf_raw);

    q4_fa_epilogue_write<ROT_MODE, /*GATE_FUSE=*/true, EMIT_S128>(
        VKQ_numerator / VKQ_denominator, tid, row_idx, ne02,
        /*dst_fa_elem=*/nullptr, gate_dst, q_full, Xq, Xs, s_buf);
}

template <bool EMIT_S128>
static __global__ void __launch_bounds__(128) k_q4_qsa_gate_rot256_rows(
        const float  * __restrict__ src,
        const float  * __restrict__ q_full,
        float        * __restrict__ gate_dst,
        int8_t       * __restrict__ Xq,
        float        * __restrict__ Xs,
        const int                   n_head,
        const int                   T) {
    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int g_warp = blockIdx.x * (blockDim.x >> 5) + (tid >> 5);
    if (g_warp >= T * n_head) {
        return;
    }

    const int64_t base  = (int64_t) g_warp * 256;
    const int64_t qbase = (int64_t) g_warp * 512 + 256;

    float x[8];
    {
        const float4 a = *((const float4 *) (src + base) + 2 * lane);
        const float4 b = *((const float4 *) (src + base) + 2 * lane + 1);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    }

    sj_kvarn_rot256_row8(x, lane);

    {
        const float4 g0 = *((const float4 *) (q_full + qbase) + 2 * lane);
        const float4 g1 = *((const float4 *) (q_full + qbase) + 2 * lane + 1);
        const float gs[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float sig = q4_sigmoid_f32(gs[j]);
            asm("" : "+f"(sig));
            x[j] = x[j] * sig;
        }
    }

    *((float4 *) (gate_dst + base) + 2 * lane)     = make_float4(x[0], x[1], x[2], x[3]);
    *((float4 *) (gate_dst + base) + 2 * lane + 1) = make_float4(x[4], x[5], x[6], x[7]);

    if constexpr (EMIT_S128) {
        const int tok = g_warp / n_head;
        const int blk = g_warp - tok * n_head;
        q4_s128_rot256_quant_warp(x, Xq, Xs, n_head * 256, tok, blk, lane);
    }
}

template <int ROT_MODE, bool BOUNDED, bool EMIT_S128>
void launch_combine_256(
        const dim3     grid,
        const size_t   smem_bytes,
        cudaStream_t   stream,
        const float  * VKQ_parts,
        const float2 * VKQ_meta,
        float        * gate_dst,
        const float  * q_full,
        int8_t       * Xq,
        float        * Xs,
        const int      parallel_blocks,
        const bool     l2_discard) {
    k_q4_qsa_gate_combine_256<ROT_MODE, BOUNDED, EMIT_S128><<<grid, 256, smem_bytes, stream>>>(
        VKQ_parts, VKQ_meta, gate_dst, q_full, Xq, Xs, parallel_blocks, l2_discard);
}

} // namespace

void ggml_cuda_q4_aop_cmp_u32(
        const void * got, const void * ref, size_t n_u32, int tag, int cmp_kind, cudaStream_t stream) {
    if (n_u32 == 0) {
        return;
    }
    const unsigned blocks = (unsigned) ((n_u32 + 255u) / 256u);
    k_q4_aop_cmp_u32<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint32_t *>(got),
        reinterpret_cast<const uint32_t *>(ref),
        n_u32, tag, cmp_kind);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_q4_qsa_gate_fuse_begin(
        ggml_backend_cuda_context              & ctx,
        const ggml_cuda_q4_qsa_gate_fuse_active & info,
        const float                            * ref_fa_ptr,
        bool                                     ref_fa_already_rotated,
        bool                                   & emit_s128_out,
        int8_t                               * & q_out,
        float                                * & s_out,
        ggml_cuda_q4_qsa_gate_fuse_verify_state * vstate) {
    q_out = nullptr;
    s_out = nullptr;
    emit_s128_out = info.want_s128 &&
        ggml_cuda_q4_aop_reserve_s128(ctx, info.gate, info.T, info.K, q_out, s_out);
    if (!emit_s128_out) {
        q_out = nullptr;
        s_out = nullptr;
    }

    if (ref_fa_ptr == nullptr || vstate == nullptr || ggml_cuda_q4_qsa_gate_fuse_mode() != 2) {
        return;
    }

    const size_t n_el = (size_t) info.K * (size_t) info.T;
    const float * ref_cur = ref_fa_ptr;
    const auto & tl = g_q4_qgf_tls;

    if (!ref_fa_already_rotated && (info.apply_wht || info.apply_sj_rot)) {
        vstate->ref_rot.alloc(n_el);
        if (info.apply_wht && tl.wht != nullptr && tl.fa != nullptr) {
            ggml_tensor fa_ref  = *tl.fa;
            ggml_tensor wht_ref = *tl.wht;
            fa_ref.data     = const_cast<float *>(ref_fa_ptr);
            wht_ref.data    = vstate->ref_rot.ptr;
            wht_ref.src[0]  = &fa_ref;
            ggml_cuda_turbo_wht(ctx, &wht_ref);
        } else {
            const int64_t nrows = (int64_t) info.T * (int64_t) info.n_head;
            constexpr int warps = 4;
            const dim3 block(WARP_SIZE, warps, 1);
            const dim3 grid((unsigned) ((nrows + warps - 1) / warps), 1, 1);
            k_q4_qgf_ref_sj_rot256<<<grid, block, 0, ctx.stream()>>>(ref_fa_ptr, vstate->ref_rot.ptr, nrows);
            CUDA_CHECK(cudaGetLastError());
        }
        ref_cur = vstate->ref_rot.ptr;
    }

    vstate->ref_gate.alloc(n_el);
    ggml_tensor cur_ref  = *info.gate;
    ggml_tensor gate_ref = *info.gate;
    cur_ref.view_src  = nullptr;
    cur_ref.view_offs = 0;
    cur_ref.data      = const_cast<float *>(ref_cur);
    gate_ref.src[0]   = &cur_ref;
    gate_ref.data     = vstate->ref_gate.ptr;
    ggml_cuda_qwen4_attn_gate_mul(ctx, &gate_ref);
    CUDA_CHECK(cudaGetLastError());

    if (emit_s128_out) {
        vstate->ref_xq.alloc(n_el);
        vstate->ref_xs.alloc((size_t) info.T * (size_t) (info.K >> 7));
        ggml_cuda_ai65nl_act_s128_rot256(ctx, vstate->ref_gate.ptr, vstate->ref_xq.ptr, vstate->ref_xs.ptr, info.K, info.T);
    }
}

void ggml_cuda_q4_qsa_gate_fuse_commit(
        ggml_backend_cuda_context              & ctx,
        const ggml_cuda_q4_qsa_gate_fuse_active & info,
        bool                                     emit_s128,
        const int8_t                           * q_out,
        const float                            * s_out,
        const ggml_cuda_q4_qsa_gate_fuse_verify_state * vstate,
        const char                             * path_tag) {
    g_q4_qgf_tls.applied = true;
    if (emit_s128) {
        ctx.fusion_stats.ai_prep_runs++;
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        const int rot_mode = info.apply_sj_rot ? 2 : (info.apply_wht ? 1 : 0);
        GGML_LOG_WARN("[Q4-QSA-GATE-FUSE] engaged (path=%s, mode=%d, rot=%d, emit_s128=%d, K=%d, T=%d)\n",
                path_tag, ggml_cuda_q4_qsa_gate_fuse_mode(), rot_mode, (int) emit_s128, info.K, info.T);
    }

    if (vstate != nullptr && ggml_cuda_q4_qsa_gate_fuse_mode() == 2 && vstate->ref_gate.ptr != nullptr) {
        const size_t n_f32 = (size_t) info.K * (size_t) info.T;
        ggml_cuda_q4_aop_cmp_u32(
            info.gate_dst, vstate->ref_gate.ptr, n_f32, 1, GGML_CUDA_Q4_CMP_QSA_GATE_FUSE, ctx.stream());
        if (emit_s128 && vstate->ref_xq.ptr != nullptr && vstate->ref_xs.ptr != nullptr) {
            ggml_cuda_q4_aop_cmp_u32(
                q_out, vstate->ref_xq.ptr, n_f32 / 4u, 2, GGML_CUDA_Q4_CMP_QSA_GATE_FUSE, ctx.stream());
            ggml_cuda_q4_aop_cmp_u32(
                s_out, vstate->ref_xs.ptr, (size_t) info.T * (size_t) (info.K >> 7), 3, GGML_CUDA_Q4_CMP_QSA_GATE_FUSE, ctx.stream());
        }
    }
}

bool ggml_cuda_q4_qsa_gate_fuse_combine_256_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * KQV,
        const ggml_tensor         * Q,
        const float               * VKQ_parts,
        const float2              * VKQ_meta,
        int                         ne01,
        int                         ne02,
        int                         ne03,
        int                         parallel_blocks,
        bool                        bounded,
        const float               * lse_ptr,
        bool                        l2_discard,
        const float               * ref_fa_ptr) {
    ggml_cuda_q4_qsa_gate_fuse_active info;
    if (!ggml_cuda_q4_qsa_gate_fuse_query_fa(KQV, Q, lse_ptr, info)) {
        return false;
    }

    const dim3 blocks_num_combine((unsigned) ne01, (unsigned) ne02, (unsigned) ne03);
    const size_t smem_bytes = (size_t) parallel_blocks * sizeof(float2);
    cudaStream_t stream = ctx.stream();

    ggml_cuda_q4_qsa_gate_fuse_verify_state vstate(ctx.pool());
    bool emit_s128 = false;
    int8_t * q_out = nullptr;
    float  * s_out = nullptr;
    const bool ref_rot_done = ggml_cuda_fattn_sj_kvarn_rot(KQV);
    ggml_cuda_q4_qsa_gate_fuse_begin(
        ctx, info, ref_fa_ptr, ref_rot_done, emit_s128, q_out, s_out,
        ref_fa_ptr != nullptr ? &vstate : nullptr);

    const int rot_mode = info.apply_sj_rot ? 2 : (info.apply_wht ? 1 : 0);
    auto dispatch_bounded = [&](auto rot_c, auto emit_c) {
        constexpr int  RM = decltype(rot_c)::value;
        constexpr bool ES = decltype(emit_c)::value;
        if (bounded) {
            launch_combine_256<RM, true,  ES>(
                blocks_num_combine, smem_bytes, stream,
                VKQ_parts, VKQ_meta, info.gate_dst, info.q_full, q_out, s_out, parallel_blocks, l2_discard);
        } else {
            launch_combine_256<RM, false, ES>(
                blocks_num_combine, smem_bytes, stream,
                VKQ_parts, VKQ_meta, info.gate_dst, info.q_full, q_out, s_out, parallel_blocks, l2_discard);
        }
    };
    auto dispatch_rot = [&](auto rot_c) {
        if (emit_s128) {
            dispatch_bounded(rot_c, std::true_type{});
        } else {
            dispatch_bounded(rot_c, std::false_type{});
        }
    };
    if (rot_mode == 2) {
        dispatch_rot(std::integral_constant<int, 2>{});
    } else if (rot_mode == 1) {
        dispatch_rot(std::integral_constant<int, 1>{});
    } else {
        dispatch_rot(std::integral_constant<int, 0>{});
    }
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_q4_qsa_gate_fuse_commit(
        ctx, info, emit_s128, q_out, s_out,
        ref_fa_ptr != nullptr ? &vstate : nullptr, "combine_256");
    return true;
}

bool ggml_cuda_q4_qsa_gate_fuse_rot_fallback_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * dst) {
    const auto & tl = g_q4_qgf_tls;
    if (!tl.armed || tl.applied || !tl.apply_rot || dst == nullptr ||
            dst->data != tl.fa_dst_data || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            dst->ne[0] != 256 || dst->ne[1] != tl.n_head || dst->ne[2] != tl.ne2_tok || dst->ne[3] != tl.ne3_seq ||
            ggml_flash_attn_ext_get_lse(dst) != nullptr) {
        return false;
    }

    ggml_cuda_q4_qsa_gate_fuse_active info;
    info.apply_sj_rot = true;
    info.apply_wht    = false;
    info.want_s128    = tl.want_s128;
    info.T            = tl.T;
    info.K            = tl.K;
    info.n_head       = tl.n_head;
    info.gate         = tl.gate;
    info.gate_dst     = tl.gate_dst_data;
    info.q_full       = tl.q_full_data;

    const float * ref_fa_ptr = (ggml_cuda_q4_qsa_gate_fuse_mode() == 2) ? (const float *) dst->data : nullptr;
    ggml_cuda_q4_qsa_gate_fuse_verify_state vstate(ctx.pool());
    bool emit_s128 = false;
    int8_t * q_out = nullptr;
    float  * s_out = nullptr;
    ggml_cuda_q4_qsa_gate_fuse_begin(
        ctx, info, ref_fa_ptr, /*ref_fa_already_rotated=*/false, emit_s128, q_out, s_out,
        ref_fa_ptr != nullptr ? &vstate : nullptr);

    cudaStream_t stream = ctx.stream();
    const int tot_warps = info.T * info.n_head;
    const int nthr      = (tot_warps <= 82) ? 32 : 128;
    const int w_cta     = nthr >> 5;
    const int blocks    = (tot_warps + w_cta - 1) / w_cta;
    if (emit_s128) {
        k_q4_qsa_gate_rot256_rows<true ><<<blocks, nthr, 0, stream>>>(
            (const float *) dst->data, info.q_full, info.gate_dst, q_out, s_out, info.n_head, info.T);
    } else {
        k_q4_qsa_gate_rot256_rows<false><<<blocks, nthr, 0, stream>>>(
            (const float *) dst->data, info.q_full, info.gate_dst, nullptr, nullptr, info.n_head, info.T);
    }
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_q4_qsa_gate_fuse_commit(
        ctx, info, emit_s128, q_out, s_out,
        ref_fa_ptr != nullptr ? &vstate : nullptr, "rot256_fallback");
    return true;
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA
