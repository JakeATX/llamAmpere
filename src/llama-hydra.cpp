#include "llama-hydra.h"

#include "llama-batch.h"
#include "llama-lsa.h"
#include "llama-model.h"
#include "llama-impl.h"
#include "../ggml/src/ggml-backend-impl.h" // as llama-context.cpp includes it

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

static std::atomic<bool> g_hydra_active{false};
void llama_hydra_set_active() { g_hydra_active.store(true); }
bool llama_hydra_process_active() { return g_hydra_active.load(); }

// layers per chunk of a data-parallel block (LLAMA_TSPLIT_HYDRA_CHUNK, default 6; 0 = one chunk = the old single graph per card)
static int llama_hydra_chunk_layers() {
    static const int n = [] {
        const char * e = getenv("LLAMA_TSPLIT_HYDRA_CHUNK");
        return e != nullptr && *e ? std::max(0, atoi(e)) : 6;
    }();
    return n;
}

const char * llama_hydra_env() {
    const char * e = getenv("LLAMA_TSPLIT_HYDRA");
    if (e == nullptr || !*e || strcmp(e, "0") == 0 || strcmp(e, "off") == 0) {
        return nullptr;
    }
    return e;
}

bool llama_hydra_active(const llama_model & model) {
    return model.hydra.on;
}

bool llama_hydra_dp_layer(const llama_model & model, int il) {
    return model.hydra.on && il >= 0 && (size_t) il < model.hydra.dp.size() && model.hydra.dp[il] != 0;
}

int32_t llama_hydra_dev0_rows(const llama_ubatch & ub) {
    if (ub.seq_id == nullptr || ub.n_seq_id == nullptr) {
        return (int32_t) ub.n_tokens; // no sequence ids: everything on card 0
    }
    int32_t n0 = 0;
    bool seen1 = false;
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        if (ub.n_seq_id[i] != 1) {
            return -1;
        }
        const int d = llama_hydra_seq_dev(ub.seq_id[i][0]);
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

bool llama_hydra_arch_supported(llm_arch arch) {
    return arch == LLM_ARCH_QWEN2 || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN4EXP;
}

// measured per-layer cost of a SPLIT layer minus a layer run whole on one card (ms; HYDRA2 decider, 1 user, 100K fill,
// Taichi 2x3090 300 W): MoE 35A3B +0.19..0.23 (a data-parallel layer is cheaper), dense 27B -0.18 (the split layer is cheaper).
// 0 = never measured for this arch.
float llama_hydra_split_penalty_ms(llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_QWEN4EXP: return  0.20f;
        case LLM_ARCH_QWEN35:   return -0.18f;
        default:                return  0.0f;
    }
}

// every layer of the supported arches can be data-parallel (qwen4exp: GDN, QSA attention, MoE and PLE layers all have a pass body)
static bool llama_hydra_layer_ok(llm_arch, const llama_hparams &, int, std::string *) {
    return true;
}

// automatic layer picker: spec = auto[!][:<reserve MiB per card>]
//   - the layers form one contiguous block [0, K) where every layer is eligible (one merge at the block end, the input rows are already
//     mirrored); an arch with ineligible layers would leave them split and get several runs, each with its own merge
//   - every DP layer keeps its whole weights on each card instead of half, so it costs weight_bytes/2 more per card; K grows
//     while the extra bytes stay inside  free - model_slice - reserve  (reserve = what the K/V caches and the compute buffers
//     of the run need, default LLAMA_TSPLIT_HYDRA_RESERVE_MIB or 6144; it is not knowable at load time, so it is an input)
//   - the measured per-layer penalty decides whether a DP layer helps at all: <= 0.05 ms picks nothing, unless the spec ends in
//     "!" ("auto!" forces the memory-only rule, for gates and for models never measured)
void llama_model_base::hydra_pick_auto(const std::string & spec, std::vector<uint8_t> & dp) {
    const int n = (int) dp.size();
    const bool force = spec.size() > 4 && spec[4] == '!';
    size_t reserve_mib = 6144;
    if (const char * e = getenv("LLAMA_TSPLIT_HYDRA_RESERVE_MIB")) { reserve_mib = (size_t) std::max(0, atoi(e)); }
    const size_t colon = spec.find(':');
    if (colon != std::string::npos) { reserve_mib = (size_t) std::max(0, atoi(spec.c_str() + colon + 1)); }

    const float pen = llama_hydra_split_penalty_ms(arch);
    if (!force && pen <= 0.05f) {
        LLAMA_LOG_INFO("%s: [HYDRA] auto: no layer picked: split-minus-whole penalty of %s is %+.2f ms/layer (<= 0.05, a split layer is not slower); 'auto!' forces the memory rule\n",
                __func__, llm_arch_name(arch), pen);
        return;
    }
    std::vector<size_t> bytes(n, 0);
    size_t total = 0;
    for (const auto & [name, t] : tensors_by_name) {
        if (t == nullptr) { continue; }
        total += ggml_nbytes(t);
        int il = -1;
        if (name.compare(0, 4, "blk.") == 0 && sscanf(name.c_str() + 4, "%d.", &il) == 1 && il >= 0 && il < n) {
            bytes[il] += ggml_nbytes(t);
        }
    }
    ggml_backend_dev_t dev = devices.empty() || !devices[0].is_meta ? nullptr : devices[0].dev;
    if (dev == nullptr) {
        throw std::runtime_error("LLAMA_TSPLIT_HYDRA=auto: no meta device");
    }
    size_t free_b = 0, total_b = 0;
    ggml_backend_meta_device_get_memory_min(dev, &free_b, &total_b);
    const size_t slice = total / 2; // tensor-split model slice per card (the tail and the embedding make it a little uneven; the reserve covers it)
    const size_t reserve = reserve_mib * 1048576ull;
    const size_t budget = free_b > slice + reserve ? free_b - slice - reserve : 0;
    size_t used = 0;
    int k = 0;
    for (int il = 0; il < n - 1; ++il) { // the last layer is never data-parallel (it crops to the output rows)
        if (!llama_hydra_layer_ok(arch, hparams, il, nullptr)) {
            continue; // stays tensor-split; the layers around it form separate runs
        }
        if (used + bytes[il] / 2 > budget) {
            break;
        }
        used += bytes[il] / 2;
        dp[il] = 1;
        k++;
    }
    LLAMA_LOG_INFO("%s: [HYDRA] auto: free %.0f MiB/card (min), model slice %.0f MiB, reserve %zu MiB -> budget %.0f MiB: %d of %d layers data-parallel (+%.0f MiB/card), penalty %+.2f ms/layer%s\n",
            __func__, free_b / 1048576.0, slice / 1048576.0, reserve_mib, budget / 1048576.0, k, n, used / 1048576.0, pen, force ? " (forced)" : "");
}

// spec: comma list of a-b | first:K | last:K
void llama_model_base::hydra_setup() {
    hydra = llama_hydra_cfg();
    const char * spec = llama_hydra_env();
    if (spec == nullptr) {
        return;
    }
    if (split_mode() != LLAMA_SPLIT_MODE_TENSOR) {
        // a drafter or any other model of the process that is not tensor-split: the policy is for the -sm tensor target only
        LLAMA_LOG_INFO("%s: [HYDRA] off for this model (split mode is not tensor)\n", __func__);
        return;
    }
    // under -sm tensor the model has ONE meta device that wraps the cards: count its simple devices
    if (devices.empty() || !devices[0].is_meta || ggml_backend_meta_device_n_devs(devices[0].dev) != 2) {
        throw std::runtime_error("LLAMA_TSPLIT_HYDRA needs -sm tensor on exactly 2 devices");
    }
    if (!llama_hydra_arch_supported(arch)) {
        // the arches whose graph builder has the DP block hook
        throw std::runtime_error(format("LLAMA_TSPLIT_HYDRA: arch %s has no hydra block yet", llm_arch_name(arch)));
    }
    const int n = (int) hparams.n_layer();
    std::vector<uint8_t> dp(n, 0);
    std::string s(spec);
    size_t pos = 0;
    if (s.compare(0, 4, "auto") == 0) {
        hydra_pick_auto(s, dp);
        pos = s.size();
    }
    while (pos < s.size()) {
        size_t e = s.find(',', pos);
        if (e == std::string::npos) { e = s.size(); }
        const std::string tok = s.substr(pos, e - pos);
        pos = e + 1;
        int a = -1, b = -1, k = -1;
        int used = -1;
        if (tok == "all") { // every layer but the last: one block, one merge
            for (int il = 0; il < n - 1; ++il) { dp[il] = 1; }
            continue;
        }
        if (tok == "recr" || (sscanf(tok.c_str(), "recr:%d%n", &k, &used) == 1 && (size_t) used == tok.size())) {
            // the first K (all) recurrent layers that can be data-parallel
            if (tok != "recr" && k < 0) {
                throw std::runtime_error(format("LLAMA_TSPLIT_HYDRA: cannot parse '%s'", tok.c_str()));
            }
            int left = tok == "recr" ? n : k;
            for (int il = 0; il < n - 1 && left > 0; ++il) {
                if (hparams.is_recr(il) && llama_hydra_layer_ok(arch, hparams, il, nullptr)) { dp[il] = 1; left--; }
            }
            continue;
        }
        if (sscanf(tok.c_str(), "first:%d%n", &k, &used) == 1 && (size_t) used == tok.size()) {
            a = 0; b = k;
        } else if (sscanf(tok.c_str(), "last:%d%n", &k, &used) == 1 && (size_t) used == tok.size()) {
            a = n - k; b = n;
        } else if (sscanf(tok.c_str(), "%d-%d%n", &a, &b, &k) != 2 || (size_t) k != tok.size()) {
            throw std::runtime_error(format("LLAMA_TSPLIT_HYDRA: cannot parse '%s'", tok.c_str()));
        }
        if (a < 0 || b > n || a >= b) {
            throw std::runtime_error(format("LLAMA_TSPLIT_HYDRA: layer range %d-%d is outside 0-%d", a, b, n));
        }
        for (int il = a; il < b; ++il) { dp[il] = 1; }
    }
    // the last layer crops its rows to the output rows (out_ids): the row groups of the block would no longer line up
    if (dp[n - 1]) {
        throw std::runtime_error("LLAMA_TSPLIT_HYDRA: the last layer cannot be data-parallel in v0 (it crops to the output rows)");
    }
    int n_dp = 0;
    for (int il = 0; il < n; ++il) {
        std::string why;
        if (dp[il] && !llama_hydra_layer_ok(arch, hparams, il, &why)) {
            throw std::runtime_error(format("LLAMA_TSPLIT_HYDRA: layer %d is %s (use 'recr' or 'recr:K' for the GDN layers)", il, why.c_str()));
        }
        n_dp += dp[il];
    }
    if (n_dp == 0) {
        return;
    }
    if (llama_lsa_cfg().mode != llama_lsa_config::OFF) {
        throw std::runtime_error("LLAMA_TSPLIT_HYDRA is not supported when LSA is active (unset LLAMA_LSA_MAP / LLAMA_LSA_MODE or LLAMA_TSPLIT_HYDRA)");
    }
    hydra.dp = std::move(dp);
    hydra.on = true;
    llama_hydra_set_active();
    {
        std::string ranges;
        for (int il = 0; il < n; ) {
            if (!hydra.dp[il]) { ++il; continue; }
            int jl = il;
            while (jl < n && hydra.dp[jl]) { ++jl; }
            ranges += format("%s[%d,%d)", ranges.empty() ? "" : " ", il, jl);
            il = jl;
        }
        // WARN level on purpose: llama-perplexity and the server drop the INFO lines of the loader (engagement proof, must always show)
        LLAMA_LOG_WARN("%s: [HYDRA] ENGAGED LLAMA_TSPLIT_HYDRA=%s: %d of %d layers data-parallel, mirrored layer ranges %s (sequence s runs on card s&1), the rest tensor-split\n",
                __func__, spec, n_dp, n, ranges.c_str());
    }
}

// the originals of the DP layers sit on card 0 (split state NONE, see llama_meta_device_get_split_state); every weight
// gets a copy on card 1 here, after the load, and twin_layers[il] is layers[il] with the copies swapped in
void llama_model_base::hydra_make_twins() {
    if (!hydra.on) {
        return;
    }
    const int n = (int) hydra.dp.size();
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> pairs; // original -> twin
    ggml_backend_buffer_type_t buft = nullptr;
    ggml_init_params ip = { ggml_tensor_overhead() * (tensors_by_name.size() + 16), nullptr, true };
    hydra.twin_ctx.reset(ggml_init(ip));
    GGML_ASSERT(hydra.twin_ctx);
    for (const auto & [name, t] : tensors_by_name) {
        int il = -1;
        if (name.compare(0, 4, "blk.") != 0 || sscanf(name.c_str() + 4, "%d.", &il) != 1 || il < 0 || il >= n || !hydra.dp[il] || t == nullptr) {
            continue;
        }
        // the dry run (no_alloc) gives every weight a 0-size dummy buffer of the meta buffer TYPE (its free function is not the meta one),
        // so there the type is what counts
        const bool in_meta = t->buffer != nullptr && (no_alloc() ? ggml_backend_buft_is_meta(ggml_backend_buffer_get_type(t->buffer)) : ggml_backend_buffer_is_meta(t->buffer));
        if (!in_meta) {
            throw std::runtime_error(format("[HYDRA] weight %s is not in a meta buffer", name.c_str()));
        }
        if (hdmd.weight_blocks.count(name) || hadamard_rotations.count(t)) { // weight_blocks (by name) is filled at hparams load; the pointer table only after this runs
            throw std::runtime_error(format("[HYDRA] weight %s is Hadamard-rotated (the copy would miss its rotation; not supported)", name.c_str()));
        }
        if (w_scales.scale.count(t) || w_scales.input_scale.count(t)) {
            throw std::runtime_error(format("[HYDRA] weight %s has a weight scale (not supported in v0)", name.c_str()));
        }
        ggml_tensor * tw = ggml_dup_tensor(hydra.twin_ctx.get(), t);
        ggml_set_name(tw, (name + "#dp").c_str());
        ggml_set_weight_role(tw, ggml_get_weight_role(t), ggml_weight_role_is_draft(t));
        hydra.twins.insert(tw); // before the allocation: the split-state callback reads this set
        buft = ggml_backend_buffer_get_type(t->buffer);
        pairs.emplace_back(t, tw);
    }
    if (pairs.empty()) {
        throw std::runtime_error("[HYDRA] no weights in the data-parallel layers");
    }
    // own meta buffer: the originals take card 0 only (NONE), the copies take card 1 only, so each card ends up with the
    // whole of every DP layer (counted by the load-time fit through the originals, which the meta estimator counts whole on every device)
    size_t bytes = 0;
    if (no_alloc()) {
        // memory-fit dry run: the copies are 0-size placeholders (like create_derived_tensor) so the graph can be built and
        // reserved with card 1's pass on card 1; the originals, counted whole per device by the meta estimator, stand for them
        hydra.twin_buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0));
        if (!hydra.twin_buf) {
            throw std::runtime_error("[HYDRA] cannot allocate the placeholder buffer for the card-1 weight copies");
        }
        ggml_backend_buffer_set_usage(hydra.twin_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS); // as the originals' dummies (the scheduler places ops by it)
        for (const auto & [t, tw] : pairs) {
            tw->buffer = hydra.twin_buf.get();
            bytes += ggml_nbytes(t);
        }
    } else {
        hydra.twin_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(hydra.twin_ctx.get(), buft));
        if (!hydra.twin_buf) {
            throw std::runtime_error("[HYDRA] cannot allocate the card-1 weight copies");
        }
        ggml_backend_buffer_set_usage(hydra.twin_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<uint8_t> tmp;
        for (const auto & [t, tw] : pairs) {
            tmp.resize(ggml_nbytes(t));
            ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size());
            ggml_backend_tensor_set(tw, tmp.data(), 0, tmp.size());
            bytes += tmp.size();
        }
    }
    // layers[il] with the originals swapped for the copies (the layer struct is a bag of tensor pointers and a few small
    // sub-structs of pointers; every pointer word that is an original weight is replaced)
    std::unordered_map<const void *, void *> remap;
    for (const auto & [t, tw] : pairs) { remap[t] = tw; }
    hydra.twin_layers.assign(layers.size(), llama_layer());
    static_assert(sizeof(llama_layer) % sizeof(void *) == 0, "llama_layer must be pointer-sized words");
    for (int il = 0; il < n; ++il) {
        if (!hydra.dp[il]) { continue; }
        hydra.twin_layers[il] = layers[il];
        void ** w = reinterpret_cast<void **>(&hydra.twin_layers[il]);
        for (size_t i = 0; i < sizeof(llama_layer) / sizeof(void *); ++i) {
            const auto it = remap.find(w[i]);
            if (w[i] != nullptr && it != remap.end()) {
                w[i] = it->second;
            }
        }
    }
    LLAMA_LOG_WARN("%s: [HYDRA] twin weights: %zu tensors, originals on card 0 %.1f MiB, copies on card 1 %.1f MiB (twin buffer %.1f MiB, %s)\n", __func__,
            pairs.size(), bytes / 1048576.0, bytes / 1048576.0, ggml_backend_buffer_get_size(hydra.twin_buf.get()) / 1048576.0, no_alloc() ? "dry run, placeholders" : "allocated");
}

// ---- graph: the data-parallel block --------------------------------------------------------------------------------------

#include "llama-graph.h"
#include "llama-memory-recurrent.h"

// pass p (card p) runs layers [il0, il1) over its own rows [off, off + n) of the ubatch with its own weight copy:
//   - the rows are a view of the mirrored x; the weights are NONE-DP on that card, so the whole pass runs on that card only;
//   - the attention inputs are row views of the ubatch inputs (K/V store indices, KQ mask, positions); the K/V caches of these
//     layers are mirrored, each card writes and reads only the cells of its own sequences;
//   - a hybrid model's recurrent inputs are views of the pass's own sequences (s_copy rows, the cell head moved past the
//     sequences of the card before it), the conv / delta-net state caches are mirrored like the K/V caches;
//   - the pass ends in a "hydra_merge" node: the card's rows as a partial sum (the other card adds zeros), so that one
//     all-reduce leaves the rows mirrored on both cards; the two passes are concatenated back into ubatch order.
// The node order is [pass 0 ... , pass 1 ... , merge 0, merge 1], so both cards compute their pass at the same time.
const llama_layer & llm_graph_context::layer_of(int il) const {
    return hydra_twin ? model.hydra.twin_layers[il] : model.layers[il];
}

ggml_tensor * llm_graph_context::build_hydra_block(ggml_tensor * x, int il0, int il1, llm_graph_input_attn_kv * inp, llm_graph_input_rs * inp_rs,
        ggml_tensor * inp_pos, const hydra_layer_fn & layer_fn, int row_dim) const {
    GGML_ASSERT(hydra_n0 >= 0);
    GGML_ASSERT(row_dim == 1 || row_dim == 2);
    const int64_t n_all = n_tokens;
    const int64_t n_pos = hparams.n_pos_per_embd();
    GGML_ASSERT(x->ne[row_dim] == n_all && x->ne[3] == 1 && (row_dim == 2 || x->ne[2] == 1) && x->nb[0] == ggml_type_size(x->type) && x->nb[1] == ggml_row_size(x->type, x->ne[0]));
    GGML_ASSERT(inp->self_attn_mask.rows == nullptr && inp->lsa_cell_pos == nullptr && "HYDRA: packed kv_rows and LSA are not supported in DP blocks yet");
    const bool is_sj = inp->self_sj_kvarn_desc != nullptr;
    const ggml_tensor * m_in = inp->self_attn_mask.raw;
    GGML_ASSERT(m_in != nullptr && (m_in->type == GGML_TYPE_F16 || m_in->type == GGML_TYPE_F32 || m_in->type == GGML_TYPE_I32) &&
            (m_in->ne[3] > 1 ? (m_in->ne[1] * m_in->ne[3] == n_all) : (m_in->ne[1] == n_all)) && "HYDRA: unexpected KQ mask shape");
    GGML_ASSERT(inp->self_k_idxs->ne[0] == n_all && inp->self_v_idxs->ne[0] == n_all && "HYDRA: flash attention (V is not transposed)");
    GGML_ASSERT(inp_pos->ne[0] == n_all * n_pos);

    // the recurrent half of a hybrid layer: whole sequences of equal length (supports MTP rollback / replay / ring / conv_span)
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    std::shared_ptr<llm_graph_input_rs::hydra_full_gather> rs_full;
    if (inp_rs != nullptr) {
        GGML_ASSERT(ubatch.equal_seqs() && n_seq_tokens > 0 && n_all == n_seq_tokens * ubatch.n_seqs && "HYDRA: hybrid layers need whole sequences of equal length");
        GGML_ASSERT(inp_rs->hydra_ns < 0 && "HYDRA: nested hydra_block is not supported");
        // cells contiguous (n_rs == n_seqs, nothing zeroed, no older-plane moves): every pass gathers its own sequences.
        // Otherwise (new sequence zeroes a cell, moved cell drags extra/older states, graph reserve): one gather of the
        // whole ubatch is shared (see build_rs / build_rs_conv)
        if (is_reserve || inp_rs->s_copy->ne[0] != (int64_t) ubatch.n_seqs || inp_rs->mctx->get_rs_z() >= 0 || inp_rs->rs_old_src != nullptr) {
            rs_full = std::make_shared<llm_graph_input_rs::hydra_full_gather>();
            rs_full->n_seqs = ubatch.n_seqs;
        }
    }

    // graph reserve: size each card's compute buffer for the worst case, every row on that card, so a
    // run never has to grow the buffers (and --fit sees the real peak). Both passes then take all rows and the merges are added
    const bool reserve = is_reserve;
    const int64_t ns[2] = { reserve ? n_all : hydra_n0, reserve ? n_all : n_all - hydra_n0 };

    // multi-stream SJ-KVaRN: compute per-card stream counts and full-ubatch minimum stream id
    const int64_t n_strm_all = is_sj ? (int64_t) inp->sj_kvarn_n_kv_streams.size() : 0;
    int64_t n_strm[2] = { n_strm_all, n_strm_all };
    uint32_t strm_min_all = UINT32_MAX;
    if (is_sj && n_strm_all > 0) {
        if (!inp->sj_kvarn_streams.empty()) {
            strm_min_all = *std::min_element(inp->sj_kvarn_streams.begin(), inp->sj_kvarn_streams.end());
        }
        if (!reserve) {
            if (ubatch.is_ragged()) {
                int64_t s0_cnt = 0;
                int64_t r_acc = 0;
                for (int64_t s = 0; s < n_strm_all; ++s) {
                    const int64_t r_first = (int64_t) ubatch.set_first((uint32_t) s);
                    const int64_t r_cnt   = (int64_t) ubatch.set_rows((uint32_t) s);
                    if (r_first < hydra_n0) {
                        s0_cnt++;
                        r_acc += r_cnt;
                    }
                }
                GGML_ASSERT(r_acc == hydra_n0);
                n_strm[0] = s0_cnt;
                n_strm[1] = n_strm_all - s0_cnt;
            } else {
                const int64_t n_tps = n_all / n_strm_all;
                GGML_ASSERT(n_all % n_strm_all == 0 && hydra_n0 % n_tps == 0);
                n_strm[0] = hydra_n0 / n_tps;
                n_strm[1] = n_strm_all - n_strm[0];
            }
        }
    }
    if (!reserve) {
        // unconditional engagement proof at run time: the per-card row split of the first few distinct ubatches
        static std::atomic<int> n_logged{0};
        static std::atomic<int64_t> last_key{-1};
        const int64_t key = n_all * 65536 + hydra_n0;
        if (n_logged.load() < 6 && last_key.exchange(key) != key && n_logged.fetch_add(1) < 6) {
            LLAMA_LOG_WARN("%s: [HYDRA] run: layers [%d,%d) data-parallel, ubatch rows %lld: card 0 gets %lld rows, card 1 gets %lld rows\n", __func__,
                    il0, il1, (long long) n_all, (long long) ns[0], (long long) ns[1]);
        }
    }
    // chunks of the layer range: the passes are interleaved per chunk, [pass 0 chunk 0, pass 1 chunk 0, pass 0 chunk 1, ...], and every chunk
    // but the last ends in a "hydra_brk" node (a meta subgraph boundary without an all-reduce). One chunk (LLAMA_TSPLIT_HYDRA_CHUNK=0)
    // is the old order [pass 0, pass 1].
    const int chunk_l = llama_hydra_chunk_layers() > 0 ? llama_hydra_chunk_layers() : il1 - il0;
    struct hydra_pass {
        int64_t n = 0, off = 0, n_s = -1;
        std::unique_ptr<llm_graph_input_attn_kv> sub;
        std::unique_ptr<llm_graph_input_rs> sub_rs;
        ggml_tensor * pos = nullptr;
        ggml_tensor * cur = nullptr;
    } ps[2];
    int64_t off = 0;
    int64_t s_strm_off = 0;
    for (int p = 0; p < 2; ++p) {
        hydra_pass & P = ps[p];
        P.n = ns[p];
        P.off = off;
        const int64_t sp_off = s_strm_off;
        const int64_t n_sp   = n_strm[p];
        off += reserve ? 0 : P.n;
        s_strm_off += reserve ? 0 : n_sp;
        if (P.n == 0) {
            continue;
        }
        const int64_t n = P.n;
        P.sub = std::make_unique<llm_graph_input_attn_kv>(*inp);
        llm_graph_input_attn_kv & sub = *P.sub;
        sub.self_k_idxs = ggml_view_1d(ctx0, inp->self_k_idxs, n, P.off * inp->self_k_idxs->nb[0]);
        sub.self_v_idxs = ggml_view_1d(ctx0, inp->self_v_idxs, n, P.off * inp->self_v_idxs->nb[0]);
        ggml_tensor * m = inp->self_attn_mask.raw;
        if (m->ne[3] > 1) {
            GGML_ASSERT(is_sj && n_strm_all == m->ne[3] && n_sp > 0);
            sub.self_attn_mask.raw = reserve ? m : ggml_view_4d(ctx0, m, m->ne[0], m->ne[1], m->ne[2], n_sp,
                    m->nb[1], m->nb[2], m->nb[3], sp_off * m->nb[3]);
        } else {
            sub.self_attn_mask.raw = ggml_view_4d(ctx0, m, m->ne[0], n, 1, 1, m->nb[1], m->nb[2], m->nb[3], P.off * m->nb[1]);
        }
        if (is_sj && n_strm_all > 0) {
            auto slice_desc = [&](ggml_tensor * d) -> ggml_tensor * {
                if (d == nullptr || reserve || d->ne[1] <= 1) {
                    return d;
                }
                GGML_ASSERT(d->ne[1] == n_strm_all);
                return ggml_view_2d(ctx0, d, d->ne[0], n_sp, d->nb[1], sp_off * d->nb[1]);
            };
            sub.self_sj_kvarn_desc      = slice_desc(inp->self_sj_kvarn_desc);
            sub.self_sj_kvarn_desc_full = slice_desc(inp->self_sj_kvarn_desc_full);
            sub.self_sj_kvarn_desc_edge = slice_desc(inp->self_sj_kvarn_desc_edge);
            if (!reserve) {
                sub.sj_kvarn_n_kv_streams.assign(inp->sj_kvarn_n_kv_streams.begin() + sp_off,
                        inp->sj_kvarn_n_kv_streams.begin() + sp_off + n_sp);
                if (!inp->sj_kvarn_streams.empty()) {
                    sub.sj_kvarn_streams.assign(inp->sj_kvarn_streams.begin() + sp_off,
                            inp->sj_kvarn_streams.begin() + sp_off + n_sp);
                }
            }
            sub.sj_kvarn_strm_min = strm_min_all;
            sub.sj_kvarn_s0_strm  = reserve ? 0 : sp_off;
        }
        // positions: n_pos sections of n_all entries; a pass takes its rows of every section, contiguous
        P.pos = n_pos == 1 ? ggml_view_1d(ctx0, inp_pos, n, P.off * inp_pos->nb[0]) :
                ggml_reshape_1d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, inp_pos, n, n_pos, n_all * inp_pos->nb[0], P.off * inp_pos->nb[0])), n * n_pos);
        P.cur = row_dim == 1 ? ggml_view_2d(ctx0, x, x->ne[0], n, x->nb[1], P.off * x->nb[1]) :
                ggml_view_3d(ctx0, x, x->ne[0], x->ne[1], n, x->nb[1], x->nb[2], P.off * x->nb[2]);

        if (inp_rs != nullptr) {
            GGML_ASSERT(n % n_seq_tokens == 0);
            P.n_s = n / n_seq_tokens;
            const int64_t s0 = P.off / n_seq_tokens;
            const int64_t n_all_seqs = (int64_t) ubatch.n_seqs;
            P.sub_rs = std::make_unique<llm_graph_input_rs>(*inp_rs);
            auto & sr = *P.sub_rs;
            sr.s_copy_all = nullptr; // per-pass gather inside DP blocks
            sr.r_rows_all = nullptr;
            if (rs_full == nullptr) {
                sr.s_copy      = ggml_view_1d(ctx0, inp_rs->s_copy,      P.n_s, s0 * inp_rs->s_copy->nb[0]);
                sr.s_copy_main = ggml_view_1d(ctx0, inp_rs->s_copy_main, P.n_s, s0 * inp_rs->s_copy_main->nb[0]);
                if (inp_rs->s_copy_conv != nullptr) {
                    sr.s_copy_conv      = ggml_view_1d(ctx0, inp_rs->s_copy_conv,      P.n_s, s0 * inp_rs->s_copy_conv->nb[0]);
                    sr.s_copy_conv_main = ggml_view_1d(ctx0, inp_rs->s_copy_conv_main, P.n_s, s0 * inp_rs->s_copy_conv_main->nb[0]);
                }
                if (inp_rs->s_copy_pair != nullptr) {
                    sr.s_copy_pair      = ggml_view_1d(ctx0, inp_rs->s_copy_pair,      P.n_s, s0 * inp_rs->s_copy_pair->nb[0]);
                    sr.s_copy_pair_main = ggml_view_1d(ctx0, inp_rs->s_copy_pair_main, P.n_s, s0 * inp_rs->s_copy_pair_main->nb[0]);
                }
                sr.s_copy_tail = ggml_view_1d(ctx0, sr.s_copy, P.n_s - 1, sr.s_copy->nb[0]); // needed by --gdn-replay checkpoint bookkeeping (delta-net-base.cpp)
            }
            if (!reserve && P.n_s < n_all_seqs) {
                if (inp_rs->replay_w != nullptr && inp_rs->replay_w->ne[1] == n_all_seqs) {
                    sr.replay_w = ggml_view_2d(ctx0, inp_rs->replay_w, inp_rs->replay_w->ne[0], P.n_s,
                            inp_rs->replay_w->nb[1], s0 * inp_rs->replay_w->nb[1]);
                }
                if (inp_rs->rs_wr != nullptr) {
                    const int64_t nw = (int64_t) inp_rs->n_written;
                    GGML_ASSERT(inp_rs->rs_wr->ne[0] == n_all_seqs * nw);
                    if (nw == 1) {
                        sr.rs_wr = ggml_view_1d(ctx0, inp_rs->rs_wr, P.n_s, s0 * inp_rs->rs_wr->nb[0]);
                    } else {
                        ggml_tensor * w2 = ggml_reshape_2d(ctx0, inp_rs->rs_wr, n_all_seqs, nw);
                        sr.rs_wr = ggml_reshape_1d(ctx0, ggml_cont(ctx0,
                                ggml_view_2d(ctx0, w2, P.n_s, nw, w2->nb[1], s0 * w2->nb[0])), P.n_s * nw);
                    }
                    for (size_t j = 0; j < sr.rs_wr_conv.size(); ++j) {
                        sr.rs_wr_conv[j] = ggml_view_1d(ctx0, inp_rs->rs_wr_conv[j], P.n_s, s0 * inp_rs->rs_wr_conv[j]->nb[0]);
                    }
                }
                if (inp_rs->s_copy_shift != nullptr && inp_rs->snap_shift > 0) {
                    const int64_t ns_sh = (int64_t) inp_rs->snap_shift;
                    GGML_ASSERT(inp_rs->s_copy_shift->ne[0] == n_all_seqs * ns_sh);
                    if (ns_sh == 1) {
                        sr.s_copy_shift = ggml_view_1d(ctx0, inp_rs->s_copy_shift, P.n_s, s0 * inp_rs->s_copy_shift->nb[0]);
                    } else {
                        ggml_tensor * sh2 = ggml_reshape_2d(ctx0, inp_rs->s_copy_shift, n_all_seqs, ns_sh);
                        sr.s_copy_shift = ggml_reshape_1d(ctx0, ggml_cont(ctx0,
                                ggml_view_2d(ctx0, sh2, P.n_s, ns_sh, sh2->nb[1], s0 * sh2->nb[0])), P.n_s * ns_sh);
                    }
                }
                if (inp_rs->fast_s_wr != nullptr) {
                    sr.fast_s_wr = ggml_view_1d(ctx0, inp_rs->fast_s_wr, P.n_s, s0 * inp_rs->fast_s_wr->nb[0]);
                }
                if (inp_rs->rs_col_off != nullptr) {
                    sr.rs_col_off      = ggml_view_1d(ctx0, inp_rs->rs_col_off, P.n_s, s0 * inp_rs->rs_col_off->nb[0]);
                    sr.rs_col_off_dev  = nullptr;
                    sr.rs_col_off_view = nullptr;
                }
            }
            sr.hydra_ns   = (int32_t) P.n_s;
            sr.hydra_head = inp_rs->mctx->get_head() + (uint32_t) s0;
            sr.hydra_s0   = s0;
            sr.hydra_full = rs_full;
        }
    }
    ggml_tensor * merged[2] = { nullptr, nullptr };
    for (int c0 = il0, ic = 0; c0 < il1; c0 += chunk_l, ++ic) {
        const int c1 = std::min(il1, c0 + chunk_l);
        for (int p = 0; p < 2; ++p) {
            hydra_pass & P = ps[p];
            if (P.n == 0) {
                continue;
            }
            n_tokens = P.n;
            hydra_off = P.off;
            hydra_n_seqs = P.n_s;
            hydra_twin = p == 1;
            for (int il = c0; il < c1; ++il) {
                P.cur = layer_fn(P.cur, il, P.sub.get(), P.sub_rs.get(), P.pos);
            }
            hydra_twin = false;
            hydra_off = 0;
            hydra_n_seqs = -1;
            n_tokens = n_all;

            // add this pass's chunk to the graph now, before the other pass's chunk, so the node order is
            // [pass 0, pass 1, pass 0, pass 1, ..., merge 0, merge 1] and the cards overlap (the K/V stores are added inside build_attn)
            ggml_build_forward_expand(gf, P.cur);
            if (c1 < il1) {
                P.cur = ggml_scale(ctx0, P.cur, 1.0f);
                ggml_format_name(P.cur, "hydra_brk-%d-%d", ic, p); // ggml-backend-meta.cpp cuts the meta subgraph at nodes of this name
                ggml_build_forward_expand(gf, P.cur);
            }
        }
    }
    for (int p = 0; p < 2; ++p) {
        if (ps[p].n == 0) {
            continue;
        }
        merged[p] = ggml_scale(ctx0, ps[p].cur, 1.0f);
        ggml_format_name(merged[p], "%s-%d", GGML_BACKEND_META_DP_MERGE, p);
    }
    ggml_tensor * out = nullptr;
    for (int p = 0; p < 2; ++p) {
        if (merged[p] == nullptr) {
            continue;
        }
        ggml_build_forward_expand(gf, merged[p]);
        out = out == nullptr ? merged[p] : reserve ? ggml_add(ctx0, out, merged[p]) : ggml_concat(ctx0, out, merged[p], row_dim);
    }
    return out;
}
