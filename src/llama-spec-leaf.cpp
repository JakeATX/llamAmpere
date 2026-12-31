// TREELITE-b: a tree leaf inside a single-sequence verify ubatch. See llama-spec-leaf.h for the layout and
// include/llama.h (llama_spec_leaf_set) for the contract. Nothing here runs unless a leaf was armed.

#include "llama-spec-leaf.h"

#include "llama-context.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-model.h"
#include "ggml-fa-kqpos.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

// leaf ubatches whose inputs could not be patched since the last llama_spec_leaf_set (their leaf row is not usable)
static std::atomic<int32_t> g_spec_leaf_bad { 0 };

bool llama_spec_leaf_set(llama_context * ctx, llama_pos leaf_pos, int32_t n_skip) {
    if (ctx == nullptr) {
        return false;
    }
    ctx->spec_leaf_skip = 0;
    ctx->spec_leaf_pos  = -1;
    ctx->spec_leaf_hits = 0;
    g_spec_leaf_bad.store(0);

    const llama_model   & model   = ctx->get_model();
    const llama_hparams & hparams = model.hparams;
    // the only graphs with the leaf's conv window (models/inkling2.cpp and inkling2-loop.cpp); inputs that read
    // previous tokens from the cache (n-gram hashes), non-standard SWA eviction, or a second position axis are not covered
    if ((model.graph_family() != LLM_ARCH_INKLING2 && model.graph_family() != LLM_ARCH_INKLING2_LOOP) ||
            (hparams.swa_type != LLAMA_SWA_TYPE_NONE && hparams.swa_type != LLAMA_SWA_TYPE_STANDARD) ||
            hparams.is_lsa_any() || hparams.ple_n_heads > 0 || hparams.n_pos_per_embd() > 1) {
        return false;
    }
    if (dynamic_cast<llama_memory_hybrid_iswa *>(ctx->get_memory()) == nullptr) {
        return false;
    }
    if (n_skip < 1 || leaf_pos < n_skip + 1 || (uint32_t) (n_skip + 2) > ctx->get_cparams().n_rs_seq) {
        return false; // the leaf must be removable again with the rows before it
    }
    ctx->spec_leaf_skip = n_skip;
    ctx->spec_leaf_pos  = leaf_pos;
    return true;
}

int32_t llama_spec_leaf_end(llama_context * ctx) {
    if (ctx == nullptr) {
        return 0;
    }
    const int32_t hits = ctx->spec_leaf_hits;
    ctx->spec_leaf_skip = 0;
    ctx->spec_leaf_pos  = -1;
    ctx->spec_leaf_hits = 0;
    return g_spec_leaf_bad.exchange(0) != 0 ? -1 : hits;
}

void llm_graph_input_mem_hybrid_iswa_rel::leaf_masks(std::vector<const ggml_tensor *> & out) const {
    for (const llm_attn_mask * m : { &inp_attn->self_attn_mask, &inp_attn->self_attn_mask_swa, &inp_attn->self_attn_mask_swa_mid }) {
        if (m->raw != nullptr) {
            out.push_back(m->raw);
        }
    }
}

namespace {

// one dense mask entry (row = ubatch row, col = cell); get: is the cell visible
struct leaf_mask_ref {
    ggml_tensor * t;
    int64_t       n_kv;

    bool ok() const {
        if (t == nullptr || t->data == nullptr || t->ne[2] != 1 || t->ne[3] != 1 || n_kv <= 0) {
            return false;
        }
        if (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32) {
            return n_kv == t->ne[0];
        }
        return t->type == GGML_TYPE_I32 && t->op_params[0] > 0 && n_kv == (int64_t) t->op_params[0] && (n_kv + 31)/32 <= t->ne[0];
    }
    char * row(int64_t r) const { return (char *) t->data + r*t->nb[1]; }
    bool get(int64_t r, int64_t c) const {
        switch (t->type) {
            case GGML_TYPE_F16: return std::isfinite(ggml_fp16_to_fp32(((const ggml_fp16_t *) row(r))[c]));
            case GGML_TYPE_F32: return std::isfinite(((const float *) row(r))[c]);
            default:            return (((const uint32_t *) row(r))[c/32] >> (c%32)) & 1u;
        }
    }
    void set(int64_t r, int64_t c, bool visible) const {
        switch (t->type) {
            case GGML_TYPE_F16: ((ggml_fp16_t *) row(r))[c] = ggml_fp32_to_fp16(visible ? 0.0f : -INFINITY); break;
            case GGML_TYPE_F32: ((float *) row(r))[c] = visible ? 0.0f : -INFINITY; break;
            default: {
                uint32_t & w = ((uint32_t *) row(r))[c/32];
                w = visible ? (w | (1u << (c%32))) : (w & ~(1u << (c%32)));
            } break;
        }
    }
};

struct leaf_cache_plan {
    bool                 active  = false;
    leaf_mask_ref        mask    = { nullptr, 0 };
    ggml_tensor *        rel_pos = nullptr;
    int64_t              own     = -1;
    std::vector<int64_t> hide;
};

// Validates one cache's mask and distances for the leaf row without mutating any tensor. The state before the patch
// is what the causal position rule gives for a row at parent + 1: its own cell (stored later) hidden, the first
// skipped row's cell (the same position) visible, the other skipped cells hidden. Anything else means the layout is
// not covered, and nothing is changed.
bool leaf_plan_cache(const llama_kv_cache_context * kctx, const llm_attn_mask & mask, ggml_tensor * rel_pos,
                     const llama_spec_leaf_layout & lay, leaf_cache_plan & out) {
    out = {};
    const bool has_mask = mask.raw != nullptr && mask.raw->buffer != nullptr;
    const bool has_rel  = rel_pos != nullptr && rel_pos->buffer != nullptr;
    if (!has_mask && !has_rel) {
        return true; // no layer reads this cache
    }
    if (kctx == nullptr || !has_mask || mask.rows != nullptr || mask.block_uniform || ggml_kqpos_input_is(mask.raw)) {
        return false;
    }
    leaf_mask_ref m = { mask.raw, mask.raw->type == GGML_TYPE_I32 ? (int64_t) mask.raw->op_params[0] : mask.raw->ne[0] };
    if (!m.ok() || !ggml_backend_buffer_is_host(mask.raw->buffer) || mask.raw->ne[1] < lay.n_tokens) {
        return false;
    }
    const int64_t own = kctx->get_cell_idx((uint32_t) lay.leaf());
    if (own < 0 || own >= m.n_kv || m.get(lay.leaf(), own)) {
        return false;
    }
    std::vector<int64_t> hide;
    hide.reserve((size_t) lay.n_skip);
    for (int32_t r = lay.parent() + 1; r < lay.leaf(); ++r) {
        const int64_t c = kctx->get_cell_idx((uint32_t) r);
        if (c < 0 || c >= m.n_kv || c == own || m.get(lay.leaf(), c) != (r == lay.parent() + 1)) {
            return false;
        }
        hide.push_back(c);
    }
    if (has_rel && (rel_pos->type != GGML_TYPE_I32 || rel_pos->ne[0] != m.n_kv || rel_pos->ne[1] < lay.n_tokens ||
                    rel_pos->ne[2] != 1 || rel_pos->ne[3] != 1)) {
        return false;
    }
    out.active  = true;
    out.mask    = m;
    out.rel_pos = has_rel ? rel_pos : nullptr;
    out.own     = own;
    out.hide    = std::move(hide);
    return true;
}

void leaf_apply_cache(const leaf_cache_plan & p, const llama_spec_leaf_layout & lay) {
    if (!p.active) {
        return;
    }
    for (int64_t c : p.hide) {
        p.mask.set(lay.leaf(), c, false);
    }
    // own is always visible at distance 0 after hiding skipped cells, so the patched row is never fully masked
    p.mask.set(lay.leaf(), p.own, true);
    if (p.rel_pos != nullptr) {
        const int32_t zero = 0; // the leaf's distance to itself (a hidden cell's distance is never read)
        ggml_backend_tensor_set(p.rel_pos, &zero, (size_t) (lay.leaf()*p.mask.n_kv + p.own)*sizeof(int32_t), sizeof(int32_t));
    }
}

} // namespace

bool llm_graph_input_mem_hybrid_iswa_rel::set_input_leaf_fix(const llama_ubatch * ubatch) const {
    if (inklsa_on || inkrel.on || ink_b1_bound != 0 || mctx == nullptr || !cparams.causal_attn ||
            ubatch == nullptr || ubatch->pos == nullptr || ubatch->seq_id == nullptr || ubatch->n_seq_id == nullptr ||
            ubatch->n_seqs_unq != 1 || ubatch->is_pos_2d() ||
            !llama_spec_leaf_layout::valid((int32_t) ubatch->n_tokens, ubatch->leaf_skip)) {
        return false;
    }
    const llama_seq_id seq = ubatch->seq_id[0][0];
    if (ubatch->n_seq_id[0] != 1 || ubatch->pos[0] < 0) {
        return false;
    }
    for (uint32_t i = 1; i < ubatch->n_tokens; ++i) {
        if (ubatch->n_seq_id[i] != 1 || ubatch->seq_id[i][0] != seq || ubatch->pos[i] != ubatch->pos[i - 1] + 1) {
            return false;
        }
    }
    const llama_spec_leaf_layout lay = { (int32_t) ubatch->n_tokens, ubatch->leaf_skip };
    const auto * attn_ctx = mctx->get_attn();
    const bool has_far = self_sj_far_mask != nullptr && self_sj_far_mask->buffer != nullptr;
    if (has_far) {
        // far/near split: verify the leaf row has >= 1 visible far cell and no gap at the far/near boundary
        if (self_sj_far_desc == nullptr || self_sj_far_desc->buffer == nullptr ||
                self_sj_far_mask->ne[1] < lay.n_tokens || self_sj_far_mask->ne[2] != 1 || self_sj_far_mask->ne[3] != 1 ||
                extent == 0 || extent != extent_swa ||
                attn_ctx->get_base() == nullptr || attn_ctx->get_swa() == nullptr ||
                !attn_ctx->get_base()->is_sj_kvarn() ||
                inp_attn->self_attn_mask_swa.raw == nullptr || inp_attn->self_attn_mask_swa.raw->buffer == nullptr) {
            return false;
        }
        const llama_pos leaf_pos = ubatch->pos[lay.parent()] + 1;
        const llama_pos base_min = attn_ctx->get_base()->get_seq_pos_min(seq);
        const llama_pos swa_min  = attn_ctx->get_swa()->get_seq_pos_min(seq);
        if (leaf_pos < (llama_pos) extent ||
                base_min < 0 || base_min > leaf_pos - (llama_pos) extent ||
                swa_min  < 0 || swa_min  > leaf_pos - (llama_pos) extent + 1) {
            return false;
        }
    }
    leaf_cache_plan p_base, p_swa, p_mid;
    if (!leaf_plan_cache(attn_ctx->get_base(),    inp_attn->self_attn_mask,         self_rel_pos,         lay, p_base) ||
        !leaf_plan_cache(attn_ctx->get_swa(),     inp_attn->self_attn_mask_swa,     self_rel_pos_swa,     lay, p_swa)  ||
        !leaf_plan_cache(attn_ctx->get_swa_mid(), inp_attn->self_attn_mask_swa_mid, self_rel_pos_swa_mid, lay, p_mid)) {
        return false;
    }
    if (!p_base.active && !p_swa.active && !p_mid.active) {
        return false;
    }
    leaf_apply_cache(p_base, lay);
    leaf_apply_cache(p_swa,  lay);
    leaf_apply_cache(p_mid,  lay);
    return true;
}

void llm_graph_result::set_inputs_leaf(const llama_ubatch * ubatch) {
    const llama_spec_leaf_layout lay = { (int32_t) ubatch->n_tokens, ubatch->leaf_skip };

    // test only (the negative control of LLAMA_SPEC_TREE_LIGHT_CHECK): the leaf row keeps a chain row's inputs
    static const bool nofix = [] { const char * e = getenv("LLAMA_SPEC_LEAF_NOFIX"); return e && atoi(e) > 0; }();
    if (nofix) {
        llama_ubatch plain = *ubatch;
        plain.leaf_skip = 0;
        set_inputs(&plain);
        return;
    }

    // every input is filled for a leaf that sits right after its parent
    std::vector<llama_pos> pos(ubatch->pos, ubatch->pos + ubatch->n_tokens);
    pos[lay.leaf()] = pos[lay.parent()] + 1;
    llama_ubatch shadow = *ubatch;
    shadow.pos       = pos.data();
    shadow.leaf_skip = 0;

    const llm_graph_input_mem_hybrid_iswa_rel * rel = nullptr;
    for (const auto & input : inputs) {
        if (const auto * r = dynamic_cast<const llm_graph_input_mem_hybrid_iswa_rel *>(input.get())) {
            rel = r;
        }
    }
    std::vector<const ggml_tensor *> masks;
    if (rel != nullptr) {
        rel->leaf_masks(masks);
    }
    llama_kq_mask_defer_block(masks.data(), masks.size()); // the patch below needs the host fill
    set_inputs(&shadow);
    llama_kq_mask_defer_block(nullptr, 0);

    if (rel == nullptr || !rel->set_input_leaf_fix(ubatch)) {
        // the leaf row ran with a chain row's inputs: only that row is wrong, and llama_spec_leaf_end reports it
        if (g_spec_leaf_bad.fetch_add(1) == 0) {
            LLAMA_LOG_WARN("%s: [TREELITE] leaf inputs not patched (n_tokens %u, skip %d): the leaf row is discarded\n",
                    __func__, ubatch->n_tokens, ubatch->leaf_skip);
        }
    }
}
