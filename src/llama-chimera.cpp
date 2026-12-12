#include "llama-chimera.h"

#include "llama-batch.h"
#include "llama-model.h"
#include "llama-impl.h"
#include "ggml-backend-impl.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

static std::atomic<bool> g_chimera_active{false};
void llama_chimera_set_active() { g_chimera_active.store(true); }
bool llama_chimera_process_active() { return g_chimera_active.load(); }

const char * llama_chimera_env() {
    const char * e = getenv("LLAMA_TSPLIT_CHIMERA");
    if (e == nullptr || !*e || strcmp(e, "0") == 0 || strcmp(e, "off") == 0) {
        return nullptr;
    }
    return e;
}

bool llama_chimera_active(const llama_model & model) {
    return model.chimera.on;
}

bool llama_chimera_dp_layer(const llama_model & model, int il) {
    return model.chimera.on && il >= 0 && (size_t) il < model.chimera.dp.size() && model.chimera.dp[il] != 0;
}

int32_t llama_chimera_dev0_rows(const llama_ubatch & ub) {
    if (ub.seq_id == nullptr || ub.n_seq_id == nullptr) {
        return (int32_t) ub.n_tokens; // no sequence ids: everything on card 0
    }
    int32_t n0 = 0;
    bool seen1 = false;
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        if (ub.n_seq_id[i] != 1) {
            return -1;
        }
        const int d = llama_chimera_seq_dev(ub.seq_id[i][0]);
        if (d == 0) {
            if (seen1) {
                return -1;
            }
            n0++;
        } else {
            seen1 = true;
        }
    }
    return n0;
}

// spec: comma list of a-b | first:K | last:K
void llama_model_base::chimera_setup() {
    chimera = llama_chimera_cfg();
    const char * spec = llama_chimera_env();
    if (spec == nullptr) {
        return;
    }
    if (split_mode() != LLAMA_SPLIT_MODE_TENSOR) {
        // a drafter or any other model of the process that is not tensor-split: the policy is for the -sm tensor target only
        LLAMA_LOG_INFO("%s: [CHIMERA] off for this model (split mode is not tensor)\n", __func__);
        return;
    }
    if (n_devices() != 2) {
        throw std::runtime_error("LLAMA_TSPLIT_CHIMERA needs -sm tensor on exactly 2 devices");
    }
    if (arch != LLM_ARCH_QWEN2) {
        // v0: the arches whose graph builder has the DP block hook
        throw std::runtime_error(format("LLAMA_TSPLIT_CHIMERA: arch %s has no chimera block yet (v0: qwen2)", llm_arch_name(arch)));
    }
    const int n = (int) hparams.n_layer();
    std::vector<uint8_t> dp(n, 0);
    std::string s(spec);
    size_t pos = 0;
    while (pos < s.size()) {
        size_t e = s.find(',', pos);
        if (e == std::string::npos) { e = s.size(); }
        const std::string tok = s.substr(pos, e - pos);
        pos = e + 1;
        int a = -1, b = -1, k = -1;
        int used = -1;
        if (sscanf(tok.c_str(), "first:%d%n", &k, &used) == 1 && (size_t) used == tok.size()) {
            a = 0; b = k;
        } else if (sscanf(tok.c_str(), "last:%d%n", &k, &used) == 1 && (size_t) used == tok.size()) {
            a = n - k; b = n;
        } else if (sscanf(tok.c_str(), "%d-%d%n", &a, &b, &k) != 2 || (size_t) k != tok.size()) {
            throw std::runtime_error(format("LLAMA_TSPLIT_CHIMERA: cannot parse '%s'", tok.c_str()));
        }
        if (a < 0 || b > n || a >= b) {
            throw std::runtime_error(format("LLAMA_TSPLIT_CHIMERA: layer range %d-%d is outside 0-%d", a, b, n));
        }
        for (int il = a; il < b; ++il) { dp[il] = 1; }
    }
    // the last layer crops its rows to the output rows (out_ids): the row groups of the block would no longer line up
    if (dp[n - 1]) {
        throw std::runtime_error("LLAMA_TSPLIT_CHIMERA: the last layer cannot be data-parallel in v0 (it crops to the output rows)");
    }
    int n_dp = 0;
    for (int il = 0; il < n; ++il) { n_dp += dp[il]; }
    if (n_dp == 0) {
        return;
    }
    chimera.dp = std::move(dp);
    chimera.on = true;
    llama_chimera_set_active();
    LLAMA_LOG_INFO("%s: [CHIMERA] LLAMA_TSPLIT_CHIMERA=%s: %d of %d layers data-parallel (rows split by sequence over 2 cards), the rest tensor-split\n",
            __func__, spec, n_dp, n);
}

// the originals of the DP layers sit on card 0 (split state NONE, see llama_meta_device_get_split_state); every weight
// gets a copy on card 1 here, after the load, and twin_layers[il] is layers[il] with the copies swapped in
void llama_model_base::chimera_make_twins() {
    if (!chimera.on) {
        return;
    }
    const int n = (int) chimera.dp.size();
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> pairs; // original -> twin
    ggml_backend_buffer_type_t buft = nullptr;
    ggml_init_params ip = { ggml_tensor_overhead() * (tensors_by_name.size() + 16), nullptr, true };
    chimera.twin_ctx.reset(ggml_init(ip));
    GGML_ASSERT(chimera.twin_ctx);
    for (const auto & [name, t] : tensors_by_name) {
        int il = -1;
        if (name.compare(0, 4, "blk.") != 0 || sscanf(name.c_str() + 4, "%d.", &il) != 1 || il < 0 || il >= n || !chimera.dp[il] || t == nullptr) {
            continue;
        }
        if (t->buffer == nullptr || !ggml_backend_buffer_is_meta(t->buffer)) {
            throw std::runtime_error(format("[CHIMERA] weight %s is not in a meta buffer", name.c_str()));
        }
        if (w_scales.scale.count(t) || w_scales.input_scale.count(t)) {
            throw std::runtime_error(format("[CHIMERA] weight %s has a weight scale (not supported in v0)", name.c_str()));
        }
        ggml_tensor * tw = ggml_dup_tensor(chimera.twin_ctx.get(), t);
        ggml_set_name(tw, (name + "#dp").c_str());
        ggml_set_weight_role(tw, ggml_get_weight_role(t), ggml_weight_role_is_draft(t));
        chimera.twins.insert(tw); // before the allocation: the split-state callback reads this set
        buft = ggml_backend_buffer_get_type(t->buffer);
        pairs.emplace_back(t, tw);
    }
    if (pairs.empty()) {
        throw std::runtime_error("[CHIMERA] no weights in the data-parallel layers");
    }
    // own meta buffer: the originals take card 0 only (NONE), the copies take card 1 only, so each card ends up with the
    // whole of every DP layer (the memory is NOT counted by the load-time fit: use an explicit -c and --fit off)
    chimera.twin_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(chimera.twin_ctx.get(), buft));
    if (!chimera.twin_buf) {
        throw std::runtime_error("[CHIMERA] cannot allocate the card-1 weight copies");
    }
    ggml_backend_buffer_set_usage(chimera.twin_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<uint8_t> tmp;
    size_t bytes = 0;
    for (const auto & [t, tw] : pairs) {
        tmp.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size());
        ggml_backend_tensor_set(tw, tmp.data(), 0, tmp.size());
        bytes += tmp.size();
    }
    // layers[il] with the originals swapped for the copies (the layer struct is a bag of tensor pointers and a few small
    // sub-structs of pointers; every pointer word that is an original weight is replaced)
    std::unordered_map<const void *, void *> remap;
    for (const auto & [t, tw] : pairs) { remap[t] = tw; }
    chimera.twin_layers.assign(layers.size(), llama_layer());
    static_assert(sizeof(llama_layer) % sizeof(void *) == 0, "llama_layer must be pointer-sized words");
    for (int il = 0; il < n; ++il) {
        if (!chimera.dp[il]) { continue; }
        chimera.twin_layers[il] = layers[il];
        void ** w = reinterpret_cast<void **>(&chimera.twin_layers[il]);
        for (size_t i = 0; i < sizeof(llama_layer) / sizeof(void *); ++i) {
            const auto it = remap.find(w[i]);
            if (w[i] != nullptr && it != remap.end()) {
                w[i] = it->second;
            }
        }
    }
    LLAMA_LOG_INFO("%s: [CHIMERA] %zu weights (%.1f MiB) copied to card 1 for the data-parallel layers\n", __func__, pairs.size(), bytes / 1048576.0);
}

// ---- graph: the data-parallel block --------------------------------------------------------------------------------------

#include "llama-graph.h"

// pass p (card p) runs layers [il0, il1) over its own rows [off, off + n) of the ubatch with its own weight copy:
//   - the rows are a view of the mirrored x; the weights are NONE-DP on that card, so the whole pass runs on that card only;
//   - the attention inputs are row views of the ubatch inputs (K/V store indices, KQ mask); the K/V caches of these layers are
//     mirrored, each card writes and reads only the cells of its own sequences;
//   - the pass ends in a "chimera_merge" node: the card's rows as a partial sum (the other card adds zeros), so that one
//     all-reduce leaves the rows mirrored on both cards; the two passes are concatenated back into ubatch order.
// The node order is [pass 0 ... , pass 1 ... , merge 0, merge 1], so both cards compute their pass at the same time.
ggml_tensor * llm_graph_context::build_chimera_block(ggml_tensor * x, int il0, int il1, llm_graph_input_attn_kv * inp, ggml_tensor * inp_pos,
        const std::function<ggml_tensor *(ggml_tensor *, int, const llama_layer &, llm_graph_input_attn_kv *, ggml_tensor *)> & layer_fn) const {
    GGML_ASSERT(chimera_n0 >= 0);
    const int64_t n_all = n_tokens;
    GGML_ASSERT(x->ne[1] == n_all && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == ggml_type_size(x->type) && x->nb[1] == ggml_row_size(x->type, x->ne[0]));
    GGML_ASSERT(inp->self_attn_mask.rows == nullptr && inp->self_sj_kvarn_desc == nullptr && inp->lsa_cell_pos == nullptr && "CHIMERA v0: plain KV only");
    GGML_ASSERT(inp->self_attn_mask.raw && (inp->self_attn_mask.raw->type == GGML_TYPE_F16 || inp->self_attn_mask.raw->type == GGML_TYPE_F32) &&
            inp->self_attn_mask.raw->ne[1] == n_all && inp->self_attn_mask.raw->ne[3] == 1 && "CHIMERA v0: unified KV, plain KQ mask");
    GGML_ASSERT(inp->self_k_idxs->ne[0] == n_all && inp->self_v_idxs->ne[0] == n_all && "CHIMERA v0: flash attention (V is not transposed)");
    GGML_ASSERT(inp_pos->ne[0] == n_all);

    const int64_t ns[2] = { chimera_n0, n_all - chimera_n0 };
    ggml_tensor * merged[2] = { nullptr, nullptr };
    int64_t off = 0;
    for (int p = 0; p < 2; ++p) {
        const int64_t n = ns[p];
        if (n == 0) {
            continue;
        }
        llm_graph_input_attn_kv sub(*inp);
        sub.self_k_idxs = ggml_view_1d(ctx0, inp->self_k_idxs, n, off * inp->self_k_idxs->nb[0]);
        sub.self_v_idxs = ggml_view_1d(ctx0, inp->self_v_idxs, n, off * inp->self_v_idxs->nb[0]);
        ggml_tensor * m = inp->self_attn_mask.raw;
        sub.self_attn_mask.raw = ggml_view_4d(ctx0, m, m->ne[0], n, 1, 1, m->nb[1], m->nb[2], m->nb[3], off * m->nb[1]);
        ggml_tensor * pos = ggml_view_1d(ctx0, inp_pos, n, off * inp_pos->nb[0]);
        ggml_tensor * cur = ggml_view_2d(ctx0, x, x->ne[0], n, x->nb[1], off * x->nb[1]);

        n_tokens = n;
        for (int il = il0; il < il1; ++il) {
            const llama_layer & lyr = p == 0 ? model.layers[il] : model.chimera.twin_layers[il];
            cur = layer_fn(cur, il, lyr, &sub, pos);
        }
        n_tokens = n_all;

        // add this pass's last layer to the graph now, before the other pass starts, so the node order is
        // [pass 0, pass 1, merge 0, merge 1] and the cards overlap (the K/V stores are added inside build_attn)
        ggml_build_forward_expand(gf, cur);
        merged[p] = ggml_scale(ctx0, cur, 1.0f);
        ggml_format_name(merged[p], "%s-%d", GGML_BACKEND_META_DP_MERGE, p);
        off += n;
    }
    ggml_tensor * out = nullptr;
    for (int p = 0; p < 2; ++p) {
        if (merged[p] == nullptr) {
            continue;
        }
        ggml_build_forward_expand(gf, merged[p]);
        out = out == nullptr ? merged[p] : ggml_concat(ctx0, out, merged[p], 1);
    }
    return out;
}
