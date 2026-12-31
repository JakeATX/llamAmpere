#include "llama-memory-recurrent.h"
#include "ggml-defaults.h"

#include "llama-b1.h"
#include "llama-hydra.h"

#include "ggml-backend.h"
#include "ggml-tree1seq.h"
#include "llama-context.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-batch.h"
#include "llama-model.h"
#include "llama-vmm-pool.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <atomic>

// [TAG_RECURRENT_KEEP_BASE] widest ubatch (tokens per seq) that keeps its pre-ubatch plane; 0 = no memory has it on
static std::atomic<uint32_t> g_rs_keep_base_rows{0};

uint32_t llama_n_rs_keep_base(void) {
    return g_rs_keep_base_rows.load();
}

//
// llama_memory_recurrent
//

llama_memory_recurrent::llama_memory_recurrent(
        const llama_model & model,
                 bool   no_alloc,
                ggml_type   type_r,
                ggml_type   type_s,
                     bool   offload,
                 uint32_t   mem_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   gdn_replay_req,
    const layer_filter_cb & filter,
       ggml_backend_dev_t   dev_override) : hparams(model.hparams), n_seq_max(n_seq_max), hydra_active(llama_hydra_active(model)), ctxs_bufs(no_alloc), gdp_params_bufs(no_alloc) {
    const int32_t n_layer = hparams.n_layer();

    head = 0;
    size = mem_size;
    used = 0;

    this->n_rs_seq = n_rs_seq;
    rs_idx.assign(n_seq_max, 0);
    rs_valid.assign(n_seq_max, 0);

    // DRC: opt-in via --gdn-replay (threaded through common_params/cparams) or, for quick
    // testing without touching CLI args, LLAMA_GDN_REPLAY=1 (mirrors the LLAMA_SPEC_CHAIN
    // env-gate pattern in common/speculative.cpp). Off by default either way. Only meaningful
    // when n_rs_seq > 0 and the arch exposes a nonzero n_embd_s_ingredient() (GDN/KDA layers).
    {
        const char * env = getenv("LLAMA_GDN_REPLAY");
        const bool   env_forces = env != nullptr && strcmp(env, "0") != 0;
        // tensor split: replay storage has no split rules (see llama_context), so LLAMA_GDN_REPLAY may not force it on
        const char * env_sm   = getenv("LLAMA_SM_TENSOR_GDN_REPLAY");
        const bool   sm_veto  = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && !(env_sm && env_sm[0] == '1');
        if (n_rs_seq > 0 && hparams.n_embd_s_ingredient() > 0 && !gdn_replay_req && env_forces && sm_veto) {
            LLAMA_LOG_WARN("%s: LLAMA_GDN_REPLAY is not supported with tensor split yet, using snapshot rollback\n", __func__);
        }
        // T20-FIXES: replay rebuilds a delta-net state from per-token ingredients. The Mamba-family builders
        // (llm_build_mamba_base) have no replay graph and assert equal_seqs(), so replay on them aborted in the graph
        // reserve. n_embd_s_ingredient() is nonzero for them (it only excludes RWKV), so the arch is vetoed here.
        // LLAMA_GDN_REPLAY_MAMBA=1 restores the old behaviour (abort).
        const char * env_mamba = getenv("LLAMA_GDN_REPLAY_MAMBA");
        const bool mamba_veto = (model.arch == LLM_ARCH_MAMBA || model.arch == LLM_ARCH_MAMBA2 || model.arch == LLM_ARCH_JAMBA ||
                                 model.arch == LLM_ARCH_FALCON_H1 || model.arch == LLM_ARCH_NEMOTRON_H ||
                                 model.arch == LLM_ARCH_NEMOTRON_H_MOE || model.arch == LLM_ARCH_METIS16 ||
                                 model.arch == LLM_ARCH_GRANITE_HYBRID) && !(env_mamba && env_mamba[0] == '1');
        if (mamba_veto && n_rs_seq > 0 && (gdn_replay_req || env_forces)) {
            LLAMA_LOG_WARN("%s: [GDN-REPLAY] not supported on %s (Mamba-style recurrent layers have no replay graph); using snapshot rollback "
                           "(LLAMA_GDN_REPLAY_MAMBA=1 forces the old path)\n", __func__, llm_arch_name(model.arch));
        }
        this->gdn_replay = n_rs_seq > 0 && hparams.n_embd_s_ingredient() > 0 &&
            (gdn_replay_req || env_forces) && !sm_veto && !mamba_veto;
    }
    replay_len.assign(n_seq_max, 0);
    ckpt_span.assign(n_seq_max, 0);
    s_stale.assign(n_seq_max, 0);

    // [TAG_RECURRENT_ROLLBACK_RING] the ring layout needs writers that place group g at plane
    // (base + g) mod K: llm_build_delta_net_base::build_conv_state / build_recurrent_attn. Archs
    // with their own conv writer (kimi-k3, bailingmoe3, qwen4exp, mamba, ...) keep plane g == group g
    // and the shift path. Opt-in per arch; LLAMA_RS_RING=0 forces the shift path for A/B checks.
    {
        const char * env = getenv("LLAMA_RS_RING");
        const bool   env_off = env != nullptr && strcmp(env, "0") == 0;
        const bool   arch_ok = model.graph_family() == LLM_ARCH_QWEN35 || model.graph_family() == LLM_ARCH_QWEN35MOE ||
                               model.arch == LLM_ARCH_QWEN3NEXT;
        const char * env_q4s_tree = getenv("LLAMA_Q4S_TREE");
        const char * env_nano_ht  = getenv("LLAMA_NANO_HYBRID_TREE");
        this->nano_hybrid_tree_on = env_nano_ht != nullptr && atoi(env_nano_ht) != 0;
        this->q4s_tree_on = (env_q4s_tree != nullptr && atoi(env_q4s_tree) != 0) || this->nano_hybrid_tree_on;
        this->tree1seq_arch_ok = arch_ok || (this->q4s_tree_on && model.graph_family() == LLM_ARCH_QWEN4EXP);
        if (this->q4s_tree_on && model.graph_family() == LLM_ARCH_QWEN4EXP && !no_alloc) {
            static std::atomic<bool> q4s_tree_logged{false};
            if (!q4s_tree_logged.exchange(true)) {
                LLAMA_LOG_INFO("%s: [Q4S-TREE] engaged: stage=3 (qwen4exp parent-indexed GDN + short-conv + dilated PLE-conv + PLE n-gram + QSA k-pool/indexer tree ops)\n", __func__);
            }
        }
        this->rs_ring = n_rs_seq > 0 && !this->gdn_replay && arch_ok && !env_off;
        // [TAG_GDN_REPLAY_LANES] same archs: their conv and replay go through llm_build_delta_net_base. qwen4exp,
        // kimi-k3 and bailingmoe3 read the scalar get_replay_len() in snapshot_shift_gather, so they keep the strict rule
        // Default on (Jake 2026-11-14); LLAMA_GDN_REPLAY_LANES=0 (or off/false/no) turns it off. One sequence never
        // differs from itself, so with one user the splits and the 1-D replay mask are the same as with lanes off.
        const bool lanes_req = [] {
            const char * e = getenv("LLAMA_GDN_REPLAY_LANES");
            if (e == nullptr || *e == 0) {
                return true;
            }
            std::string w(e);
            for (char & c : w) {
                c = (char) tolower((unsigned char) c);
            }
            return !(w == "0" || w == "off" || w == "false" || w == "no");
        }();
        this->gdn_replay_lanes = this->gdn_replay && lanes_req && arch_ok;
        if (this->gdn_replay) {
            LLAMA_LOG_INFO("%s: gdn_replay lanes = %s\n", __func__,
                    !lanes_req ? "off (LLAMA_GDN_REPLAY_LANES=0)" :
                    arch_ok    ? "on (default; LLAMA_GDN_REPLAY_LANES=0 turns it off)" : "off (arch not supported)");
        }
        // the archs whose conv rows go through build_rs_conv
        static const bool move_on = [] {
            const char * e = getenv("LLAMA_GDN_REPLAY_MOVE");
            return e == nullptr || atoi(e) != 0;
        }();
        this->gdn_replay_move = this->gdn_replay && move_on && (arch_ok || model.graph_family() == LLM_ARCH_QWEN4EXP);
        this->gdn_replay_one = this->gdn_replay && replay_one_wanted(model.graph_family(), true);
        if (this->gdn_replay_one) {
            LLAMA_LOG_INFO("%s: [GDNONE] gdn_replay keeps one recurrent state per sequence (LLAMA_GDN_REPLAY_ONE=0 = two)\n", __func__);
        }
        const char * env_rows = getenv("LLAMA_RS_RING_ROWS");
        this->rs_ring_rows_all = this->rs_ring && env_rows != nullptr && strcmp(env_rows, "1") == 0;
        const char * env_skip = getenv("LLAMA_RS_SHIFT_SKIP");
        this->rs_shift_skip = n_rs_seq > 0 && !this->rs_ring && !this->gdn_replay &&
                              (env_skip == nullptr || strcmp(env_skip, "0") != 0);
        // [CONVSPAN] LLAMA_INKLING2_CONV_SPAN=1 (default off): single-plane wide span conv-state layout for Inkling 2
        const char * env_span = getenv("LLAMA_INKLING2_CONV_SPAN");
        const bool   span_req = env_span != nullptr && atoi(env_span) != 0;
        const bool   span_arch_ok = model.graph_family() == LLM_ARCH_INKLING2 || model.graph_family() == LLM_ARCH_INKLING2_LOOP;
        this->conv_span = span_req && span_arch_ok && n_rs_seq > 0 && !this->gdn_replay && !this->rs_ring &&
                          hparams.n_sconv_channels > 0 && hparams.n_shortconv_l_cache > 1 &&
                          type_r == GGML_TYPE_F32 && hparams.ple_conv_state() == 0;
        this->conv_span_cols = this->conv_span ? (hparams.n_shortconv_l_cache - 1 + n_rs_seq) : 0;

        // [GDP-TAPEFOLD] LLAMA_M5_GDP_TAPEFOLD=1 (NemoChonk, default off): 1-plane committed state/conv +
        // fixed-capacity 2x8 verify tape (0 prefill scaling, 0 snapshot planes, 0 rollback copies).
        this->gdp_tapefold = hparams.ssm_gdp_tapefold && model.graph_family() == LLM_ARCH_NEMOCHONK &&
                             model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
                             type_r == GGML_TYPE_F32 && type_s == GGML_TYPE_F32 &&
                             hparams.ssm_d_state == 128 &&
                             hparams.ssm_n_group > 0 && hparams.ssm_d_inner == 64 * hparams.ssm_n_group &&
                             hparams.ssm_householder_count == 3 && hparams.ssm_d_conv == 4;
        // [GDP-TAPEFOLD] spot guard: with rollback on (n_rs_seq > 0), a flush or a 1-plane
        // fallback step between a verify decode and its seq_rm commits unverified tokens and the rollback is then
        // refused (common_memory::seq_rm aborts). That happens with >1 sequence (find_slot flush(-1), cell swaps)
        // and with verify batches wider than the tape (T > GGML_GDP_TAPE_MAX_TOK). Keep tapefold to the safe
        // configurations until multi-seq relocation is redesigned.
        if (this->gdp_tapefold && n_rs_seq > 0 &&
                (n_seq_max != 1 || n_rs_seq + 1 > (uint32_t) GGML_GDP_TAPE_MAX_TOK)) {
            LLAMA_LOG_WARN("%s: [GDP-TAPEFOLD] disabled: n_rs_seq %u with n_seq_max %u needs n_seq_max == 1 and n_rs_seq + 1 <= %d\n",
                    __func__, n_rs_seq, n_seq_max, GGML_GDP_TAPE_MAX_TOK);
            this->gdp_tapefold = false;
        }
        if (this->gdp_tapefold) {
            this->gdn_replay    = false;
            this->rs_ring       = false;
            this->rs_shift_skip = false;
            this->conv_span     = false;
            this->conv_span_cols = 0;
            if (this->nano_hybrid_tree_on && model.graph_family() == LLM_ARCH_NEMOCHONK) {
                this->tree1seq_arch_ok = true;
            }
        }
        if (this->gdp_tapefold) {
            LLAMA_LOG_INFO("%s: [GDP-TAPEFOLD] rollback layout = tapefold (1-plane S/R, 2x%d fixed verify tape, n_rs_seq %u)\n",
                    __func__, GGML_GDP_TAPE_MAX_TOK, n_rs_seq);
        } else if (n_rs_seq > 0) {
            if (this->conv_span) {
                // WARN: the server log drops INFO, and the gate reads this line
                LLAMA_LOG_WARN("%s: rollback layout = conv_span (n_rs_seq %u, span_cols %u, 1 plane, LLAMA_INKLING2_CONV_SPAN=1)\n",
                        __func__, n_rs_seq, this->conv_span_cols);
            } else {
                // one line so A/B cells can confirm the rollback layout from the server log
                LLAMA_LOG_INFO("%s: rollback layout = %s (n_rs_seq %u%s%s%s)\n", __func__,
                        this->rs_ring ? (this->rs_ring_rows_all ? "ring, set_rows for every ubatch" : "ring") : "shift",
                        n_rs_seq, env_off ? ", LLAMA_RS_RING=0" : "", this->gdn_replay ? ", gdn_replay" : "",
                        this->rs_shift_skip ? ", LLAMA_RS_SHIFT_SKIP: no shift, rollback <= n - 1" : "");
            }
        }
    }
    rs_base.assign(mem_size, 0);
    rs_off.assign(n_seq_max, 0);
    {
        const char * env = getenv("LLAMA_RS_KEEP_BASE");
        this->rs_keep_base = this->rs_ring && n_rs_seq >= 2 && env != nullptr && strcmp(env, "1") == 0;
        if (this->rs_keep_base) {
            g_rs_keep_base_rows.store(2 * (n_rs_seq + 1));
            LLAMA_LOG_INFO("%s: rollback keep-base = on (ubatches of %u..%u tokens keep the pre-ubatch plane)\n", __func__,
                    n_rs_seq + 2, 2 * (n_rs_seq + 1));
        }
    }
    rs_keep_n.assign(n_seq_max, 0);

    cells.clear();
    cells.resize(mem_size);

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> lp_ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // r_l + s_l per layer always; gdn_replay adds ingr_l + s_ckpt_l + the state/checkpoint
            // pair they view; gdp_tapefold adds gdp_tape_l (gdp_params_l lives in lp_ctx_map); PLE layers add p_l.
            const uint32_t tensors_per_layer = (gdn_replay ? 5u : 2u) + (gdp_tapefold ? 1u : 0u) + (hparams.ple_conv_state() > 0 ? 1u : 0u);
            ggml_init_params params = {
                /*.mem_size   =*/ size_t((tensors_per_layer*n_layer + 1)*ggml_tensor_overhead()), // + 1: r_all (CONVGATHER)
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    auto lp_ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = lp_ctx_map.find(buft);
        if (it == lp_ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t((size_t(n_layer) + 1)*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }
            lp_ctx_map.emplace(buft, ctx);
            return ctx;
        }
        return it->second.get();
    };

    r_l.resize(n_layer);
    s_l.resize(n_layer);
    p_l.resize(n_layer);
    if (gdn_replay) {
        ingr_l.resize(n_layer);
        s_ckpt_l.resize(n_layer);
    }
    gdp_tf.resize(n_seq_max);
    if (gdp_tapefold) {
        gdp_tape_l.resize(n_layer, nullptr);
        gdp_params_l.resize(n_layer, nullptr);
        gdp_conv_w_l.resize(n_layer, nullptr);
    }

    // Opt-in lazy per-slot VMM state (LLAMA_SLOT_STATE_LAZY=1): reserve full virtual range on GPU VMM
    // with 0 MiB mapped at boot, mapping 2 MiB pages only while cells are active. Falls back cleanly
    // to standard buffers when VMM is unavailable or quantized state types require padding init.
    const bool lazy_req = llama_slot_state_lazy_enabled() && !no_alloc && offload && mem_size > 0 &&
            !ggml_is_quantized(type_r) && !ggml_is_quantized(type_s);
    auto layer_dev = [&](int il) -> ggml_backend_dev_t {
        return dev_override ? dev_override : model.dev_layer(il);
    };
    auto rs_buft_for_dev = [&](ggml_backend_dev_t dev) -> ggml_backend_buffer_type_t {
        if (lazy_req) {
            if (auto * ebuft = llama_vmm_elastic_buft(dev)) {
                return ebuft;
            }
        }
        return ggml_backend_dev_buffer_type(dev);
    };

    // When lazy VMM is active, allocate large s_l / s_pair tensors first so 2 MiB-per-row GDN states
    // land on exact 2 MiB physical page boundaries without straddling across small conv tensors.
    if (lazy_req) {
        for (int i = 0; i < n_layer; i++) {
            if (filter && !filter(i)) {
                continue;
            }
            ggml_backend_buffer_type_t buft = offload ? rs_buft_for_dev(layer_dev(i)) : ggml_backend_cpu_buffer_type();
            ggml_context * ctx = ctx_for_buft(buft);
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for rs cache");
            }
            const uint32_t n_rows_s = (gdn_replay || gdp_tapefold) ? mem_size : mem_size * (1 + n_rs_seq);
            ggml_tensor * s_pair = gdn_replay ? ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(i), 2 * (int64_t) mem_size) : nullptr;
            ggml_tensor * s = s_pair ? ggml_view_2d(ctx, s_pair, hparams.n_embd_s(i), mem_size, s_pair->nb[1], 0)
                                     : ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(i), n_rows_s);
            if (s_pair) {
                ggml_format_name(s_pair, "cache_s2_l%d", i);
                ggml_tensor * ckpt = ggml_view_2d(ctx, s_pair, hparams.n_embd_s(i), mem_size, s_pair->nb[1], (size_t) mem_size * s_pair->nb[1]);
                ggml_format_name(ckpt, "cache_s_ckpt_l%d", i);
                s_ckpt_l[i] = ckpt;
            }
            ggml_format_name(s, "cache_s_l%d", i);
            s_l[i] = s;
        }
    }

    // [CONVGATHER] LLAMA_INKLING2_CONV_GATHER=1 (Inkling 2, default off): every layer's conv state is a plane of one 3-D
    // tensor, so a one-sequence graph gathers the conv history of all layers with one get_rows instead of one per layer
    // (llm_graph_context::build_rs_all). Same bytes, same layout per layer; only where the planes sit changes.
    {
        static const bool conv_gather = [] { const char * e = getenv("LLAMA_INKLING2_CONV_GATHER"); return e && atoi(e) != 0; }();
        bool all = conv_gather && (model.graph_family() == LLM_ARCH_INKLING2 || model.graph_family() == LLM_ARCH_INKLING2_LOOP) && n_layer > 1 &&
                model.split_mode() != LLAMA_SPLIT_MODE_TENSOR && hparams.ple_conv_state() == 0 && hparams.n_embd_r(0) > 0;
        for (int i = 0; i < n_layer && all; i++) {
            all = (!filter || filter(i)) && hparams.n_embd_r(i) == hparams.n_embd_r(0) &&
                  (!offload || layer_dev(i) == layer_dev(0));
        }
        if (all) {
            ggml_backend_buffer_type_t buft = offload ? rs_buft_for_dev(layer_dev(0)) : ggml_backend_cpu_buffer_type();
            ggml_context * ctx = ctx_for_buft(buft);
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for rs cache");
            }
            const int64_t r_all_ne0 = this->conv_span ? (int64_t) hparams.n_sconv_channels * this->conv_span_cols : hparams.n_embd_r(0);
            const int64_t r_all_ne1 = this->conv_span ? (int64_t) mem_size : (int64_t) mem_size * (1 + n_rs_seq);
            r_all = ggml_new_tensor_3d(ctx, type_r, r_all_ne0, r_all_ne1, n_layer);
            ggml_format_name(r_all, "cache_r_all");
            LLAMA_LOG_INFO("%s: [CONVGATHER] conv states of %u layers in one tensor (LLAMA_INKLING2_CONV_GATHER)\n", __func__, n_layer);
        }
    }

    for (int i = 0; i < n_layer; i++) {
        if (filter && !filter(i)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: skipped\n", __func__, i);
            continue;
        }

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = layer_dev(i);
            buft = rs_buft_for_dev(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s, layer %3d: dev = %s\n", __func__, i, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for rs cache");
        }

        // r (conv state): under conv_span or gdp_tapefold, 1 plane per cell instead of (1 + n_rs_seq) planes;
        // otherwise keep the existing (1 + n_rs_seq)-wide layout regardless of gdn_replay.
        const uint32_t n_rows_r = (conv_span || gdp_tapefold) ? mem_size : mem_size * (1 + n_rs_seq);
        const int64_t  n_embd_r = conv_span ? (int64_t) hparams.n_sconv_channels * conv_span_cols : hparams.n_embd_r(i);
        // s: with gdn_replay or gdp_tapefold, only the 1 committed plane is kept here (no widening).
        const uint32_t n_rows_s = (gdn_replay || gdp_tapefold) ? mem_size : mem_size * (1 + n_rs_seq);
        ggml_tensor * r = r_all ? ggml_view_2d(ctx, r_all, r_all->ne[0], r_all->ne[1], r_all->nb[1], (size_t) i * r_all->nb[2])
                                : ggml_new_tensor_2d(ctx, type_r, n_embd_r, n_rows_r);
        ggml_format_name(r, "cache_r_l%d", i);
        r_l[i] = r;

        if (!lazy_req) {
            // with gdn_replay the state rows and the checkpoint rows share one tensor (s_l = plane 0,
            // s_ckpt_l = plane 1, same bytes as two tensors): one gather can then pick either row by
            // index, which the rollback-independent verify graph uses as its replay base
            // [GDNONE] one row per cell: both views are the checkpoint rows
            ggml_tensor * s_pair = gdn_replay ? ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(i), (gdn_replay_one ? 1 : 2) * (int64_t) mem_size) : nullptr;
            ggml_tensor * s = s_pair ? ggml_view_2d(ctx, s_pair, hparams.n_embd_s(i), mem_size, s_pair->nb[1], 0)
                                     : ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(i), n_rows_s);
            if (s_pair) {
                ggml_format_name(s_pair, "cache_s2_l%d", i);
            }
            ggml_format_name(s, "cache_s_l%d", i);
            s_l[i] = s;

            if (gdn_replay) {
                // oldest-edge-of-window checkpoint to replay from -- see the field comment in the header.
                ggml_tensor * ckpt = ggml_view_2d(ctx, s_pair, hparams.n_embd_s(i), mem_size, s_pair->nb[1],
                        gdn_replay_one ? 0 : (size_t) mem_size * s_pair->nb[1]);
                ggml_format_name(ckpt, "cache_s_ckpt_l%d", i);
                s_ckpt_l[i] = ckpt;
            }
        }

        if (gdn_replay) {
            // one row per cell, n_rs_seq ingredient slots back to back (see the header). Always F32,
            // whatever type_s is: the replay reads the gathered ring with this tensor's element size
            // (llm_build_delta_net_base::build_recurrent_attn), and k/v/g/beta are op inputs, not state.
            ggml_tensor * ingr = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) hparams.n_embd_s_ingredient(i) * n_rs_seq, mem_size);
            ggml_format_name(ingr, "cache_ingr_l%d", i);
            ingr_l[i] = ingr;
        }

        if (gdp_tapefold) {
            const int64_t H  = hparams.ssm_n_group;
            const int64_t D  = hparams.ssm_d_state;
            const int64_t Dv = hparams.ssm_d_inner / H;
            const int64_t R  = hparams.ssm_householder_count;
            const int64_t tape_tok = ggml_gdp_tapefold_tape_elems_per_tok(H, D, Dv, R);
            ggml_tensor * tape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * GGML_GDP_TAPE_MAX_TOK * tape_tok, mem_size);
            ggml_format_name(tape, "cache_gdp_tape_l%d", i);
            gdp_tape_l[i] = tape;

            // Pack tiny static per-layer constants [ssm_norm (Dv*H), dt_b (H), ssm_a (H)] on a dedicated
            // read-only buffer outside ctxs_bufs so clear(data=true) never wipes static model weights.
            ggml_backend_buffer_type_t lp_buft = offload ? ggml_backend_dev_buffer_type(layer_dev(i)) : ggml_backend_cpu_buffer_type();
            ggml_context * lp_ctx = lp_ctx_for_buft(lp_buft);
            if (!lp_ctx) {
                throw std::runtime_error("failed to create ggml context for gdp_tapefold params");
            }
            ggml_tensor * lp = ggml_new_tensor_1d(lp_ctx, GGML_TYPE_F32, Dv * H + 2 * H);
            ggml_format_name(lp, "cache_gdp_params_l%d", i);
            gdp_params_l[i] = lp;
            gdp_conv_w_l[i] = model.layers[i].ssm_conv1d;
        }

        if (hparams.ple_conv_state() > 0 && hparams.is_ple(i)) {
            ggml_tensor * p = ggml_new_tensor_2d(ctx, type_r, hparams.ple_conv_state(), n_rows_r);
            ggml_format_name(p, "cache_ple_r_l%d", i);
            p_l[i] = p;
        }
    }

    // allocate tensors and initialize the buffers to avoid NaNs in the padding
    // with no_alloc (the -fit memory probe) the state is only sized, like the KV cache: a real allocation here would
    // lower the device free memory the probe measures while the same bytes are also reported by memory_breakdown()
    for (auto & [buft, ctx] : ctx_map) {
        const char * bname = ggml_backend_buft_name(buft);
        const bool is_lazy_vmm = lazy_req && bname != nullptr && strstr(bname, "_Elastic") != nullptr;
        ggml_context * raw_ctx = ctx.get();
        ggml_backend_buffer_t buf = nullptr;
        {
            llama_vmm_first_ranges_guard first_guard(is_lazy_vmm ? buft : nullptr, nullptr, nullptr, 0);
            buf = ctxs_bufs.emplace(std::move(ctx), buft, "rs cache");
        }
        if (is_lazy_vmm && buf != nullptr && llama_vmm_buf_proc(buf, "ggml_backend_cuda_elastic_set_ranges") != nullptr) {
            lazy_vmm_buf lb;
            lb.buf = buf;
            for (ggml_tensor * t = ggml_get_first_tensor(raw_ctx); t != nullptr; t = ggml_get_next_tensor(raw_ctx, t)) {
                if (t->view_src != nullptr || t->buffer != buf || ggml_nbytes(t) == 0 || t->ne[1] <= 0) {
                    continue;
                }
                GGML_ASSERT((uint64_t) t->ne[1] % mem_size == 0);
                lazy_vmm_tensor lt;
                lt.t        = t;
                lt.n_planes = (uint32_t) ((uint64_t) t->ne[1] / mem_size);
                lt.n_slices = (uint32_t) std::max<int64_t>(1, t->ne[2]);
                lb.tensors.push_back(lt);
            }
            if (!lb.tensors.empty()) {
                lazy_bufs.push_back(std::move(lb));
            }
        }

        LLAMA_LOG_INFO("%s: %10s RS buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }
    for (auto & [buft, ctx] : lp_ctx_map) {
        ggml_backend_buffer_t buf = gdp_params_bufs.emplace(std::move(ctx), buft, "gdp params");
        LLAMA_LOG_INFO("%s: %10s GDP params buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }
    if (!lazy_bufs.empty()) {
        lazy_mapped.assign(mem_size, 0);
        LLAMA_LOG_WARN("%s: [SLOTLAZY] lazy per-slot VMM recurrent state on: %.2f/%.2f MiB mapped at boot across %u slots (%zu VMM buffer(s); LLAMA_SLOT_STATE_LAZY=1)\n",
                __func__, lazy_mapped_bytes() / (1024.0 * 1024.0), lazy_reserved_bytes() / (1024.0 * 1024.0),
                mem_size, lazy_bufs.size());
    }

    if (is_empty()) {
        if (n_rs_seq > 0) {
            n_rs_seq = 0;
            this->conv_span = false;
            this->conv_span_cols = 0;
            LLAMA_LOG_INFO("%s: disabling rollback snapshots because the memory module is empty\n", __func__);
        }
        this->gdp_tapefold = false;
    }

    // Populate packed per-layer static constants [ssm_norm, dt_b, ssm_a] once at init
    if (gdp_tapefold && !no_alloc) {
        const int64_t H  = hparams.ssm_n_group;
        const int64_t Dv = hparams.ssm_d_inner / H;
        std::vector<float> tmp((size_t) (Dv * H + 2 * H));
        for (int i = 0; i < n_layer; ++i) {
            if (gdp_params_l[i] == nullptr) {
                continue;
            }
            const auto & ly = model.layers[i];
            if (ly.ssm_norm == nullptr || ly.ssm_dt_b == nullptr || ly.ssm_a == nullptr || ly.ssm_conv1d == nullptr ||
                    ly.ssm_norm->type != GGML_TYPE_F32 || ly.ssm_dt_b->type != GGML_TYPE_F32 ||
                    ly.ssm_a->type != GGML_TYPE_F32 || ly.ssm_conv1d->type != GGML_TYPE_F32) {
                // s_l / r_l are already sized to 1 plane: falling back to the K-plane path here would index rows
                // that do not exist, so refuse instead of silently disabling.
                throw std::runtime_error("LLAMA_M5_GDP_TAPEFOLD=1: recurrent layer is missing F32 ssm_norm/ssm_dt_b/ssm_a/ssm_conv1d");
            }
            ggml_backend_tensor_get(ly.ssm_norm, tmp.data(),            0, (size_t) (Dv * H) * sizeof(float));
            ggml_backend_tensor_get(ly.ssm_dt_b, tmp.data() + Dv * H,   0, (size_t) H        * sizeof(float));
            ggml_backend_tensor_get(ly.ssm_a,    tmp.data() + Dv * H + H, 0, (size_t) H      * sizeof(float));
            ggml_backend_tensor_set(gdp_params_l[i], tmp.data(), 0, tmp.size() * sizeof(float));
        }
    }

    fast_s_plane.assign(mem_size, 0);
    fast_verify.resize(n_seq_max);
    if (!no_alloc && !is_empty() && n_rs_seq >= 2 && !gdn_replay && !rs_ring && !conv_span && rs_shift_skip &&
            r_all == nullptr && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
            (model.graph_family() == LLM_ARCH_QWEN4EXP || model.graph_family() == LLM_ARCH_QWEN35 ||
             model.graph_family() == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN3NEXT) &&
            hparams.wkv_head_size == 0 && hparams.n_embd_head_kda == 0 && hparams.n_embd_head_la == 0 &&
            !hparams.mix_enabled && hparams.ssm_d_state == 128 && type_s == GGML_TYPE_F32) {
        ggml_backend_dev_t         dev0   = nullptr;
        ggml_backend_buffer_type_t buft0  = nullptr;
        bool                       ok_fv  = true;
        uint32_t                   n_act  = 0;
        const uint32_t max_verify_t = std::min<uint32_t>(n_rs_seq + 1u, 8u);
        for (int il = 0; il < n_layer && ok_fv; ++il) {
            if (s_l[il] == nullptr) {
                continue;
            }
            if (r_l[il] == nullptr || s_l[il]->buffer == nullptr || r_l[il]->buffer == nullptr) {
                ok_fv = false;
                break;
            }
            auto check_buft = [&](const ggml_tensor * t) {
                if (t == nullptr) {
                    return true;
                }
                if (t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
                    return false;
                }
                ggml_backend_buffer_type_t b = ggml_backend_buffer_get_type(t->buffer);
                ggml_backend_dev_t         d = ggml_backend_buft_get_device(b);
                if (d == nullptr || ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                    return false;
                }
                if (dev0 == nullptr) {
                    dev0  = d;
                    buft0 = b;
                }
                return d == dev0 && b == buft0;
            };
            if (!check_buft(s_l[il]) || !check_buft(r_l[il]) || !check_buft(p_l[il])) {
                ok_fv = false;
                break;
            }
            const uint32_t sv      = 128u;
            const uint32_t d_inner = hparams.ssm_d_inner_l(il);
            const uint32_t n_s     = hparams.n_embd_s(il);
            if (d_inner == 0 || (d_inner % sv) != 0 || (uint64_t) sv * d_inner != n_s) {
                ok_fv = false;
                break;
            }
            const uint32_t hv       = d_inner / sv;
            const uint64_t ingr_row = (uint64_t) (2u * sv + 2u) * hv;
            if (ingr_row * max_verify_t > n_s || (size_t) (1u + n_rs_seq) * mem_size < 3u * mem_size) {
                ok_fv = false;
                break;
            }
            ++n_act;
        }
        if (ok_fv && n_act > 0 && dev0 != nullptr) {
            using fast_enabled_fn_t = bool (*)();
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev0);
            auto enabled_fn = reg
                ? (fast_enabled_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_q4_gdn_fast_commit_enabled")
                : nullptr;
            if (enabled_fn != nullptr && enabled_fn()) {
                this->fast_ssm_verify = true;
                LLAMA_LOG_INFO("%s: [Q4-GDN-FAST-COMMIT] ping-pong zero-snapshot verify enabled (%u active layers, n_rs_seq=%u)\n",
                        __func__, n_act, n_rs_seq);
            }
        }
    }

    {
        const size_t memory_size_r = size_r_bytes();
        const size_t memory_size_s = size_s_bytes();
        const size_t memory_size_p = size_p_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u seqs %2u rs_seq), R (%s): %7.2f MiB, S (%s): %7.2f MiB, P (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_r + memory_size_s + memory_size_p) / (1024.0f * 1024.0f), mem_size, n_layer, n_seq_max, n_rs_seq,
                ggml_type_name(type_r), (float)memory_size_r / (1024.0f * 1024.0f),
                ggml_type_name(type_s), (float)memory_size_s / (1024.0f * 1024.0f),
                ggml_type_name(type_r), (float)memory_size_p / (1024.0f * 1024.0f));
    }

    {
        const char * e_tree = getenv("LLAMA_TREE1SEQ");
        if (e_tree != nullptr && atoi(e_tree) != 0 && !is_empty() && tree1seq_unsupported() == nullptr) {
            const char * e_cols = getenv("LLAMA_TREE1SEQ_COLS");
            uint32_t cap_cols = e_cols != nullptr ? (uint32_t) std::max(2, atoi(e_cols)) : 16u;
            if (cap_cols > GGML_TREE1SEQ_MAX_COLS) {
                cap_cols = GGML_TREE1SEQ_MAX_COLS;
            }
            if (!ensure_tree_staging(cap_cols, cap_cols, /*need_s_base=*/ gdn_replay)) {
                LLAMA_LOG_WARN("%s: TREE1SEQ: failed to reserve staging buffers for %u cols; will retry at arm time\n",
                        __func__, cap_cols);
            }
        }
    }
}

llama_memory_recurrent::~llama_memory_recurrent() {
    if (gdn_replay_lanes && lstats.n_ubatch > 0) {
        LLAMA_LOG_INFO("%s: gdn_replay lanes: %llu ubatches, %llu joint; cuts: strict %llu, width < n_rs_seq %llu, keep-tail %llu, bystander %llu\n", __func__,
                (unsigned long long) lstats.n_ubatch, (unsigned long long) lstats.n_joint, (unsigned long long) lstats.n_strict,
                (unsigned long long) lstats.n_width, (unsigned long long) lstats.n_tail, (unsigned long long) lstats.n_bystand);
    }
}

size_t llama_memory_recurrent::lazy_mapped_bytes() const {
    size_t total = 0;
    for (const auto & lb : lazy_bufs) {
        total += llama_vmm_mapped_bytes(lb.buf);
    }
    return total;
}

size_t llama_memory_recurrent::lazy_reserved_bytes() const {
    size_t total = 0;
    for (const auto & lb : lazy_bufs) {
        total += lb.buf ? ggml_backend_buffer_get_size(lb.buf) : 0;
    }
    return total;
}

bool llama_memory_recurrent::lazy_sync_cells(bool include_ubatch, bool allow_unmap, uint32_t force_upto) {
    if (lazy_bufs.empty() || size == 0) {
        return true;
    }

    std::vector<uint8_t> want(size, 0);
    auto mark = [&](int32_t idx) {
        if (idx >= 0 && (uint32_t) idx < size) {
            want[(uint32_t) idx] = 1;
        }
    };

    for (uint32_t c = 0; c < size; ++c) {
        if (!cells[c].is_empty()) {
            want[c] = 1;
            mark(cells[c].src);
        }
    }
    for (uint32_t c = 0; c < std::min(force_upto, size); ++c) {
        want[c] = 1;
    }
    for (const auto & fv : fast_verify) {
        if (fv.active) {
            mark(fv.cell);
        }
    }
    for (const auto & tf : gdp_tf) {
        if (tf.active) {
            mark(tf.cell);
        }
    }
    if (include_ubatch) {
        mark(rs_z);
        const uint32_t end = std::min(size, head + n);
        for (uint32_t c = head; c < end; ++c) {
            want[c] = 1;
            mark(cells[c].src);
            mark(cells[c].src0);
        }
    }

    std::vector<uint8_t> target(size, 0);
    bool changed = false;
    for (uint32_t c = 0; c < size; ++c) {
        const uint8_t cur = c < lazy_mapped.size() ? lazy_mapped[c] : 0;
        target[c] = allow_unmap ? want[c] : (uint8_t) (cur | want[c]);
        if (target[c] != cur) {
            changed = true;
        }
    }
    if (!changed) {
        return true;
    }

    auto apply_one = [&](size_t bi, const std::vector<uint8_t> & mask) -> bool {
        std::vector<size_t> offs;
        std::vector<size_t> lens;
        const auto & lb = lazy_bufs[bi];
        const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(lb.buf);
        for (const auto & lt : lb.tensors) {
            const size_t t_off = (size_t) ((const uint8_t *) lt.t->data - base);
            const size_t nb1   = lt.t->nb[1];
            const size_t nb2   = lt.t->nb[2];
            for (uint32_t z = 0; z < lt.n_slices; ++z) {
                const size_t z_off = t_off + (size_t) z * nb2;
                for (uint32_t p = 0; p < lt.n_planes; ++p) {
                    const size_t p_off = z_off + (size_t) p * size * nb1;
                    for (uint32_t c = 0; c < size; ) {
                        if (!mask[c]) {
                            ++c;
                            continue;
                        }
                        uint32_t c_end = c + 1;
                        while (c_end < size && mask[c_end]) {
                            ++c_end;
                        }
                        offs.push_back(p_off + (size_t) c * nb1);
                        lens.push_back((size_t) (c_end - c) * nb1);
                        c = c_end;
                    }
                }
            }
        }
        return llama_vmm_set_ranges(lb.buf, fast_cuda_be, offs.data(), lens.data(), (int) offs.size());
    };

    // Two-phase grow-then-reclaim: complete all growth across every lazy buffer first so an OOM rollback
    // only ever unmaps newly added pages and can never discard previously live pages.
    std::vector<uint8_t> grow_target(size, 0);
    bool need_grow = false;
    for (uint32_t c = 0; c < size; ++c) {
        const uint8_t cur = c < lazy_mapped.size() ? lazy_mapped[c] : 0;
        grow_target[c] = (uint8_t) (cur | want[c]);
        if (grow_target[c] > cur) {
            need_grow = true;
        }
    }

    if (need_grow) {
        for (size_t bi = 0; bi < lazy_bufs.size(); ++bi) {
            if (!apply_one(bi, grow_target)) {
                bool rollback_ok = true;
                for (size_t prev = 0; prev < bi; ++prev) {
                    if (!apply_one(prev, lazy_mapped)) {
                        rollback_ok = false;
                    }
                }
                if (!rollback_ok) {
                    LLAMA_LOG_ERROR("%s: [SLOTLAZY] partial rollback failure after OOM on buffer %zu\n", __func__, bi);
                }
                return false;
            }
        }
        lazy_mapped = std::move(grow_target);
    }

    if (allow_unmap) {
        bool need_shrink = false;
        for (uint32_t c = 0; c < size; ++c) {
            if (want[c] != lazy_mapped[c]) {
                need_shrink = true;
                break;
            }
        }
        if (need_shrink) {
            bool all_ok = true;
            for (size_t bi = 0; bi < lazy_bufs.size(); ++bi) {
                if (!apply_one(bi, want)) {
                    all_ok = false;
                }
            }
            if (all_ok) {
                lazy_mapped = std::move(want);
            }
        }
    }
    return true;
}

void llama_memory_recurrent::clear(bool data) {
    for (int32_t i = 0; i < (int32_t) size; ++i) {
        cells[i].pos = -1;
        cells[i].seq_id.clear();
        cells[i].src = -1;
        cells[i].src0 = -1;
        cells[i].tail = -1;
        cells[i].rs_max = 0;
    }

    head = 0;
    n    = 0;
    rs_z = -1;
    used = 0;

    std::fill(rs_idx.begin(), rs_idx.end(), 0);
    std::fill(replay_len.begin(), replay_len.end(), 0);
    // the snapshot planes are stale (or zeroed, when data) for every seq -- nothing may roll back
    std::fill(rs_valid.begin(), rs_valid.end(), 0);
    std::fill(rs_base.begin(), rs_base.end(), 0);
    std::fill(rs_off.begin(), rs_off.end(), 0);
    std::fill(ckpt_span.begin(), ckpt_span.end(), 0);
    std::fill(s_stale.begin(), s_stale.end(), 0);
    std::fill(fast_s_plane.begin(), fast_s_plane.end(), 0);
    std::fill(fast_verify.begin(), fast_verify.end(), fast_verify_state{});
    std::fill(gdp_tf.begin(), gdp_tf.end(), gdp_tapefold_state{});
    tree1.clear();

    // Unmap all lazy VMM pages back to 0 MiB before clearing remaining buffers.
    (void) lazy_sync_cells(/*include_ubatch=*/false, /*allow_unmap=*/true);

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

bool llama_memory_recurrent::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    uint32_t new_head = size;

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // a negative seq_id is the documented "match any sequence" wildcard (llama.h), handled by the
    // else-branch below; casting it to unsigned here rejected every seq_rm(-1, ...) on recurrent
    // memory, which is what llama-completion's context shift and examples/lookahead issue.
    if (seq_id >= 0 && (uint32_t) seq_id >= this->n_seq_max) {
        LLAMA_LOG_ERROR("%s: invalid seq_id (%d) - larger than n_seq_max (%d)\n", __func__, seq_id, this->n_seq_max);
        return false;
    }

    const bool rm_all = p0 == 0 && p1 == std::numeric_limits<llama_pos>::max();
    if (rm_all) {
        if (seq_id >= 0) {
            tree1.erase(seq_id);
            set_rs_idx(seq_id, 0);
            if ((size_t) seq_id < rs_valid.size()) {
                rs_valid[seq_id] = 0;
            }
            if ((size_t) seq_id < rs_off.size()) {
                rs_off[seq_id] = 0;
            }
            if ((size_t) seq_id < fast_verify.size()) {
                fast_verify[seq_id] = {};
            }
            if ((size_t) seq_id < gdp_tf.size()) {
                gdp_tf[seq_id] = {};
            }
            if (gdn_replay && (size_t) seq_id < replay_len.size()) {
                // a released/fully-cleared slot must not carry a pending replay into whatever
                // (possibly unrelated) sequence reuses it next.
                replay_len[seq_id] = 0;
                ckpt_span[seq_id]  = 0;
                s_stale[seq_id]    = 0;
            }
        } else {
            tree1.clear();
            std::fill(rs_idx.begin(), rs_idx.end(), 0);
            std::fill(replay_len.begin(), replay_len.end(), 0);
            std::fill(rs_valid.begin(), rs_valid.end(), 0);
            std::fill(rs_off.begin(), rs_off.end(), 0);
            std::fill(ckpt_span.begin(), ckpt_span.end(), 0);
            std::fill(s_stale.begin(), s_stale.end(), 0);
            std::fill(fast_s_plane.begin(), fast_s_plane.end(), 0);
            std::fill(fast_verify.begin(), fast_verify.end(), fast_verify_state{});
            std::fill(gdp_tf.begin(), gdp_tf.end(), gdp_tapefold_state{});
        }
    }

    // models like Mamba or RWKV can't have a state partially erased at the end
    // of the sequence because their state isn't preserved for previous tokens
    if (seq_id >= (int64_t) size) {
        // could be fatal
        return false;
    }
    if (0 <= seq_id) {
        int32_t & tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];

            // partial rollback via per-token snapshot index (bounded by the snapshots this seq really has, RB1b), or
            // (gdn_replay) via a pending replay of the last `rollback` ingredient-ring steps.
            if (0 < p0 && p0 <= cell.pos && p1 > cell.pos) {
                // a cell shared by several sequences cannot move back for only one of them
                if (cell.seq_id.size() > 1) {
                    return false;
                }
                // the filter kept no layer (e.g. an MTP draft context), so only the position moves back
                if (is_empty()) {
                    tree1.erase(seq_id);
                    cell.pos = p0 - 1;
                    return true;
                }
                const llama_pos rollback = cell.pos - (p0 - 1);
                // RB1b: n_rs_seq is the ring capacity, not the number of slots this sequence has
                // actually filled. Bound the request by what was really written, and compose with
                // any rollback already pending -- two seq_rm calls before the next decode must add
                // up (roll back 1, then 1 more, is a rollback of 2), where the old code overwrote
                // the pending index and restored a state one token too new.
                uint32_t have = (size_t) seq_id < rs_valid.size() ? rs_valid[seq_id] : 0;
                if (gdn_replay && (size_t) seq_id < ckpt_span.size()) {
                    // the ingredient ring can only take the state back to its checkpoint: what it
                    // holds behind s_ckpt minus what an earlier (still pending) rollback already
                    // consumed. rs_valid keeps bounding the conv snapshot groups separately.
                    const uint32_t ring_have = ckpt_span[seq_id] - std::min(ckpt_span[seq_id], replay_len[seq_id]);
                    have = std::min(have, ring_have);
                }
                // [TAG_RECURRENT_KEEP_BASE] the whole last ubatch goes: its pre-ubatch plane is group K - 1
                if ((size_t) seq_id < rs_keep_n.size() && rs_keep_n[seq_id] > 0 &&
                        rollback == (llama_pos) rs_keep_n[seq_id] && rs_valid[seq_id] == n_rs_seq - 1 && rs_idx[seq_id] == 0) {
                    tree1.erase(seq_id);
                    set_rs_idx(seq_id, n_rs_seq);
                    rs_valid[seq_id]  = 0;
                    rs_keep_n[seq_id] = 0;
                    cell.pos = p0 - 1;
                    return true;
                }
                if (rollback >= 1 && rollback <= (llama_pos) n_rs_seq && rollback <= (llama_pos) have) {
                    tree1.erase(seq_id);
                    if (gdn_replay) {
                        replay_len[seq_id] += (uint32_t) rollback;
                        if (replay_len[seq_id] > n_rs_seq) {
                            replay_len[seq_id] = n_rs_seq;
                        }
                    } else if (gdp_tapefold) {
                        if ((size_t) seq_id >= gdp_tf.size() || !gdp_tf[seq_id].active) {
                            return false;
                        }
                        auto & tf = gdp_tf[seq_id];
                        const uint32_t tf_have = tf.n_tokens > tf.pending_rb ? (tf.n_tokens - tf.pending_rb) : 0u;
                        if ((uint32_t) rollback > tf_have) {
                            return false;
                        }
                        tf.pending_rb += (uint32_t) rollback;
                        if (tf.pending_mask != 0u) {
                            uint32_t drop = (uint32_t) rollback;
                            for (int b = GGML_GDP_TAPE_MAX_TOK - 1; b >= 0 && drop > 0u; --b) {
                                if ((tf.pending_mask & (uint8_t) (1u << b)) != 0u) {
                                    tf.pending_mask &= (uint8_t) ~(1u << b);
                                    --drop;
                                }
                            }
                        }
                        if (tf.pending_rb >= tf.n_tokens || (tf.pending_mask == 0u && tf.pending_rb > 0u && tf.n_tokens <= tf.pending_rb)) {
                            tf.active       = false;
                            tf.n_tokens     = 0;
                            tf.pending_rb   = 0;
                            tf.pending_mask = 0;
                        }
                    } else if (conv_span) {
                        GGML_ASSERT((size_t) seq_id < rs_off.size() && rs_off[seq_id] >= (uint32_t) rollback);
                        rs_off[seq_id] -= (uint32_t) rollback;
                    } else {
                        if (fast_ssm_verify && (size_t) seq_id < fast_verify.size() && fast_verify[seq_id].active &&
                                (uint32_t) rollback + fast_verify[seq_id].pending_rb > fast_verify[seq_id].n_tokens) {
                            return false;
                        }
                        set_rs_idx(seq_id, rs_idx[seq_id] + (uint32_t) rollback);
                        if (fast_ssm_verify && (size_t) seq_id < fast_verify.size() && fast_verify[seq_id].active) {
                            fast_verify[seq_id].pending_rb += (uint32_t) rollback;
                        }
                    }
                    rs_valid[seq_id] = have - (uint32_t) rollback;
                    cell.pos = p0 - 1;
                    return true;
                }
                if (rs_shift_skip) {
                    // [VSHIFT] say so: a refused rollback costs a re-read of the prompt, never wrong words
                    LLAMA_LOG_WARN("%s: [VSHIFT] rollback of %d refused for seq %d (have %u)\n", __func__,
                            (int) rollback, seq_id, have);
                }
                return false;
            }
            // invalidate tails which will be cleared
            if (p0 <= cell.pos && cell.pos < p1) {
                tree1.erase(seq_id);
                tail_id = -1;
                drop_rollback(seq_id);
                if ((size_t) seq_id < fast_verify.size()) {
                    fast_verify[seq_id] = {};
                }
                if ((size_t) seq_id < gdp_tf.size()) {
                    gdp_tf[seq_id] = {};
                }
                if (conv_span && (size_t) seq_id < rs_off.size()) {
                    rs_off[seq_id] = 0;
                    if ((size_t) seq_id < rs_valid.size()) {
                        rs_valid[seq_id] = 0;
                    }
                }
            }
        }
    } else {
        // seq_id is negative, then the range should include everything or nothing
        if (p0 != p1 && (p0 != 0 || p1 != std::numeric_limits<llama_pos>::max())) {
            //printf("[DEBUG] inside `llama_memory_recurrent::seq_rm`: `seq_id` is negative, so returning false\n");
            return false;
        }
        // "everything": every tail cell is about to be emptied below, so the per-sequence tail
        // pointers must be dropped with them -- the loop below only clears seq_id sets, and a
        // tail left pointing at an emptied cell trips find_slot's has_seq_id assert on the next
        // decode (the per-sequence branch above resets the tail itself).
        if (p0 != p1) {
            for (uint32_t i = 0; i < size; ++i) {
                cells[i].tail = -1;
            }
        }
    }

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].pos >= p0 && cells[i].pos < p1) {
            if (seq_id < 0) {
                cells[i].seq_id.clear();
            } else if (cells[i].has_seq_id(seq_id)) {
                cells[i].seq_id.erase(seq_id);
            } else {
                continue;
            }
            if (cells[i].is_empty()) {
                // keep count of the number of used cells
                if (cells[i].pos >= 0) {
                    used--;
                }
                cells[i].pos = -1;
                cells[i].src = -1;
                if ((size_t) i < fast_s_plane.size()) {
                    fast_s_plane[i] = 0;
                }
                if (new_head == size) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }

    if (new_head != size || rm_all) {
        (void) lazy_sync_cells(/*include_ubatch=*/false, /*allow_unmap=*/true);
    }

    return true;
}

void llama_memory_recurrent::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }
    if (hydra_active && llama_hydra_seq_dev(seq_id_src) != llama_hydra_seq_dev(seq_id_dst)) {
        GGML_ABORT("LLAMA_TSPLIT_HYDRA: recurrent seq_cp between sequences of different cards is not supported");
    }
    if (fast_ssm_verify && seq_id_src >= 0 && (size_t) seq_id_src < fast_verify.size()) {
        flush_fast_verify(/*commit_conv=*/true, /*sync=*/true, seq_id_src, /*normalize_plane0=*/true);
    }
    if (seq_id_dst >= 0 && (size_t) seq_id_dst < fast_verify.size()) {
        fast_verify[seq_id_dst] = {};
    }
    if (gdp_tapefold && seq_id_src >= 0 && (size_t) seq_id_src < gdp_tf.size()) {
        flush_gdp_tapefold(seq_id_src, /*sync=*/true);
    }
    if (seq_id_dst >= 0 && (size_t) seq_id_dst < gdp_tf.size()) {
        gdp_tf[seq_id_dst] = {};
    }
    tree1.erase(seq_id_dst);

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id_dst < size && (uint32_t) seq_id_src < size) {
        auto & tail_src = cells[seq_id_src];
        auto & tail_dst = cells[seq_id_dst];
        if (tail_dst.tail >= 0) {
            const int32_t old_tail = tail_dst.tail;
            // clear destination seq_id if it wasn't empty
            auto & cell_dst = cells[old_tail];

            cell_dst.seq_id.erase(seq_id_dst);
            tail_dst.tail = -1;
            if (cell_dst.seq_id.empty()) {
                cell_dst.pos = -1;
                cell_dst.src = -1;
                if ((size_t) old_tail < fast_s_plane.size()) {
                    fast_s_plane[old_tail] = 0;
                }
                used -= 1;
                (void) lazy_sync_cells(/*include_ubatch=*/false, /*allow_unmap=*/true);
            }
        }
        if (tail_src.tail >= 0) {
            auto & cell_src = cells[tail_src.tail];

            cell_src.seq_id.insert(seq_id_dst);
            tail_dst.tail = tail_src.tail;
        }

        // RB1b: the destination now shares the source's tail cell, so it shares the source's
        // snapshot history too. Carrying none of this over left the copy with rs_valid == 0 (no
        // rollback possible on a branch that demonstrably has one) while a stale rs_idx/replay_len
        // on the destination could still be consumed by the next s_copy.
        const size_t nrs = rs_idx.size();
        if ((size_t) seq_id_src < nrs && (size_t) seq_id_dst < nrs) {
            rs_idx[seq_id_dst]     = rs_idx[seq_id_src];
            rs_valid[seq_id_dst]   = rs_valid[seq_id_src];
            rs_off[seq_id_dst]     = rs_off[seq_id_src];
            rs_keep_n[seq_id_dst]  = 0;
            replay_len[seq_id_dst] = replay_len[seq_id_src];
            ckpt_span[seq_id_dst]  = ckpt_span[seq_id_src];
            s_stale[seq_id_dst]    = s_stale[seq_id_src];
        }
    }
}

void llama_memory_recurrent::drop_rollback(llama_seq_id seq_id) {
    if (seq_id < 0 || (size_t) seq_id >= rs_idx.size()) {
        return;
    }
    rs_idx[seq_id]     = 0;
    rs_valid[seq_id]   = 0;
    rs_keep_n[seq_id]  = 0;
    replay_len[seq_id] = 0;
    ckpt_span[seq_id]  = 0;
    s_stale[seq_id]    = 0;
}

void llama_memory_recurrent::consume_rs_idx(uint32_t cell) {
    for (const llama_seq_id seq : cells[cell].seq_id) { // more than one after seq_cp
        if (seq >= 0 && (size_t) seq < rs_idx.size()) {
            rs_idx[seq] = 0;
        }
    }
}

void llama_memory_recurrent::seq_keep(llama_seq_id seq_id) {
    for (auto it = tree1.begin(); it != tree1.end(); ) {
        if (it->first != seq_id) {
            it = tree1.erase(it);
        } else {
            ++it;
        }
    }
    uint32_t new_head = size;

    for (uint32_t i = 0; i < size; ++i) {
        if ((llama_seq_id) i != seq_id) {
            cells[i].tail = -1;
            drop_rollback((llama_seq_id) i);
            if ((size_t) i < fast_verify.size()) {
                fast_verify[i] = {};
            }
            if ((size_t) i < gdp_tf.size()) {
                gdp_tf[i] = {};
            }
            if (conv_span && (size_t) i < rs_off.size()) {
                rs_off[i] = 0;
                if ((size_t) i < rs_valid.size()) {
                    rs_valid[i] = 0;
                }
            }
        }

        if (!cells[i].has_seq_id(seq_id)) {
            if (cells[i].pos >= 0) {
                used--;
            }

            cells[i].pos = -1;
            cells[i].src = -1;
            cells[i].seq_id.clear();
            if ((size_t) i < fast_s_plane.size()) {
                fast_s_plane[i] = 0;
            }

            if (new_head == size){
                new_head = i;
            }
        } else {
            cells[i].seq_id.clear();
            cells[i].seq_id.insert(seq_id);
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }

    (void) lazy_sync_cells(/*include_ubatch=*/false, /*allow_unmap=*/true);
}

void llama_memory_recurrent::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (shift == 0) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be shifted
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos += shift;
            }
        }
    }
}

void llama_memory_recurrent::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be changed
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos /= d;
            }
        }
    }
}

llama_pos llama_memory_recurrent::seq_pos_min(llama_seq_id seq_id) const {
    llama_pos result = std::numeric_limits<llama_pos>::max();

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::min(result, cells[i].pos);
        }
    }

    if (result == std::numeric_limits<llama_pos>::max()) {
        result = -1;
    }

    return result;
}

llama_pos llama_memory_recurrent::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos result = -1;

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::max(result, cells[i].pos);
        }
    }

    return result;
}

void llama_memory_recurrent::set_rs_idx(llama_seq_id seq_id, uint32_t idx) {
    if (seq_id < 0) {
        std::fill(rs_idx.begin(), rs_idx.end(), 0);
        return;
    }

    assert(n_seq_max == rs_idx.size());

    GGML_ASSERT((uint32_t) seq_id < n_seq_max);
    GGML_ASSERT(idx <= n_rs_seq);

    rs_idx[seq_id] = idx;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_recurrent::memory_breakdown() const {
    auto res = ctxs_bufs.memory_breakdown();
    for (const auto & [buft, sz] : gdp_params_bufs.memory_breakdown()) {
        res[buft] += sz;
    }
    auto add_pool = [&](const tree_staging_bufs & pool) {
        for (size_t k = 0; k < pool.bufs.size(); ++k) {
            ggml_backend_buffer_t buf = pool.bufs[k].get();
            if (!buf) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            if (ctxs_bufs.no_alloc) {
                res[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(pool.ctxs[k].get(), buft);
            } else {
                res[buft] += ggml_backend_buffer_get_size(buf);
            }
        }
    };
    add_pool(tree_ingr_bufs);
    add_pool(tree_s_base_bufs);
    add_pool(tree_r_bufs);
    add_pool(tree_p_bufs);
    return res;
}

static bool replay_static_on() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_GDN_REPLAY_STATIC"); // =0: the rollback-shaped graph (A/B)
        return e == nullptr || strcmp(e, "0") != 0;
    }();
    return on;
}

static bool replay_short_on() {
    static const bool short_on = [] {
        const char * e = getenv("LLAMA_GDN_REPLAY_SHORT");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return short_on;
}

// [GDNONE] not beside the tree drafts, whose commit writes both rows, nor the lazily mapped states
// Default on where --gdn-replay is on already (one state then takes the place of two), for the arch it was measured on; a context without it keeps its
// copies unless LLAMA_GDN_REPLAY_ONE=1
bool llama_memory_recurrent::replay_one_wanted(llm_arch arch, bool replay) {
    const auto on = [](const char * name) { const char * e = getenv(name); return e != nullptr && atoi(e) != 0; };
    const char * e = getenv("LLAMA_GDN_REPLAY_ONE");
    const bool wanted = e != nullptr && e[0] != '\0' ? atoi(e) != 0 : replay && arch == LLM_ARCH_QWEN35 && !ggml_defaults_legacy();
    return wanted && replay_static_on() &&
        (arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN4EXP) &&
        !on("LLAMA_Q4S_TREE") && !on("LLAMA_NANO_HYBRID_TREE") && !on("LLAMA_TREE1SEQ") && !llama_slot_state_lazy_enabled();
}

bool llama_memory_recurrent::replay_static_width(uint32_t n_seq_tokens, uint32_t n_rs_seq, bool one) {
    return replay_static_on() && n_rs_seq > 0 && (n_seq_tokens >= n_rs_seq || one || (replay_short_on() && n_seq_tokens >= 2));
}

bool llama_memory_recurrent::fold_ahead_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_GDN_FOLD_AHEAD");
        return e != nullptr && strcmp(e, "0") != 0 && strcmp(e, "") != 0;
    }();
    return on;
}

std::vector<llama_seq_id> llama_memory_recurrent::fold_ahead_build(ggml_context * ctx, ggml_cgraph * gf, const llama_seq_id * seqs,
                                                                   int n_seqs, ggml_backend_dev_t * dev) const {
    std::vector<llama_seq_id> out;
    if (!gdn_replay || n_rs_seq == 0 || hparams.wkv_head_size != 0 || hparams.n_embd_head_kda != 0 ||
            hparams.n_embd_head_la != 0 || hparams.mix_enabled || hparams.ssm_d_state == 0) {
        return out;
    }
    // seqs with accepted slots to fold, on a cell that holds their data alone
    std::vector<std::pair<llama_seq_id, uint32_t>> todo; // seq, cell
    for (int i = 0; i < n_seqs; ++i) {
        const llama_seq_id seq = seqs[i];
        if (seq < 0 || (uint32_t) seq >= size || (size_t) seq >= replay_len.size()) {
            continue;
        }
        const uint32_t r = replay_len[seq];
        const uint32_t S = ckpt_span[seq];
        if (!(r > 0 || s_stale[seq] != 0 || gdn_replay_one) || S <= r) {
            continue; // nothing pending, or the checkpoint already is the logical state
        }
        const int32_t c = cells[seq].tail;
        if (c < 0 || cells[c].src != c || cells[c].seq_id.size() != 1) {
            continue;
        }
        if (std::any_of(todo.begin(), todo.end(), [seq](const auto & p) { return p.first == seq; })) {
            continue;
        }
        todo.emplace_back(seq, (uint32_t) c);
    }
    if (todo.empty()) {
        return out;
    }
    const int64_t S_v = hparams.ssm_d_state;
    ggml_backend_dev_t dev0 = nullptr;
    int n_layers = 0;
    for (size_t il = 0; il < s_ckpt_l.size(); ++il) {
        ggml_tensor * ckpt = s_ckpt_l[il];
        ggml_tensor * ring = il < ingr_l.size() ? ingr_l[il] : nullptr;
        if (ckpt == nullptr || ring == nullptr) {
            continue;
        }
        if (ckpt->buffer == nullptr || ring->buffer == nullptr || ckpt->type != GGML_TYPE_F32 || ring->type != GGML_TYPE_F32) {
            return {};
        }
        ggml_backend_dev_t d = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(ckpt->buffer));
        if (d == nullptr || ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU ||
                d != ggml_backend_buft_get_device(ggml_backend_buffer_get_type(ring->buffer)) || (dev0 && d != dev0)) {
            return {}; // host rows, or rows on several devices: not supported (the verify keeps its in-graph replay)
        }
        dev0 = d;
        const int64_t n_s = hparams.n_embd_s((uint32_t) il);
        if (n_s % (S_v * S_v) != 0) {
            return {};
        }
        const int64_t H_v      = n_s / (S_v * S_v);
        const int64_t ingr_row = hparams.n_embd_s_ingredient((uint32_t) il);
        const int32_t mode     = ingr_row == 4 * S_v * H_v ? 1 : llama_gdn_ingr_emit_mode();
        const int64_t ingr_w   = ggml_gated_delta_net_ingr_width(S_v, 1, mode);
        if (ingr_w * H_v != ingr_row || ring->ne[0] != ingr_row * (int64_t) n_rs_seq) {
            return {};
        }
        const int64_t off_g = 2 * S_v;
        const int64_t off_b = mode == 1 ? 3 * S_v : 2 * S_v + 1;
        const size_t  es    = ggml_element_size(ring);
        for (const auto & t : todo) {
            const llama_seq_id seq = t.first;
            const uint32_t     c   = t.second;
            const uint32_t     m   = ckpt_span[seq] - replay_len[seq];
            // ring slots [0, m) of cell c, materialized contiguous (the op needs contiguous g/beta, and q shares k's shape)
            auto comp = [&](int64_t ne0, int64_t off) {
                return ggml_cont(ctx, ggml_view_4d(ctx, ring, ne0, H_v, m, 1,
                    ingr_w * es, ingr_row * es, ring->nb[1], (size_t) c * ring->nb[1] + (size_t) off * es));
            };
            ggml_tensor * k  = comp(S_v, 0);
            ggml_tensor * v  = comp(S_v, S_v);
            ggml_tensor * g  = comp(1, off_g);
            ggml_tensor * b  = comp(1, off_b);
            ggml_tensor * q  = ggml_scale(ctx, k, 0.0f); // q only shapes the (discarded) attention output
            ggml_tensor * s0 = ggml_view_4d(ctx, ckpt, S_v, S_v, H_v, 1,
                S_v * es, S_v * S_v * es, (size_t) n_s * es, (size_t) c * ckpt->nb[1]);
            ggml_tensor * o  = ggml_gated_delta_net(ctx, q, k, v, g, b, s0, /*K=*/1, /*emit_mode=*/0);
            ggml_tensor * s1 = ggml_view_4d(ctx, o, S_v, S_v, H_v, 1,
                ggml_row_size(o->type, S_v), ggml_row_size(o->type, S_v * S_v), ggml_row_size(o->type, S_v * S_v * H_v),
                (size_t) (S_v * H_v * (int64_t) m) * ggml_element_size(o));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, s1, s0));
        }
        ++n_layers;
    }
    if (n_layers == 0) {
        return out;
    }
    if (dev) {
        *dev = dev0;
    }
    for (const auto & t : todo) {
        out.push_back(t.first);
    }
    return out;
}

std::pair<ggml_backend_buffer_type_t, size_t> llama_memory_recurrent::fold_ahead_bytes(uint32_t n_seqs) const {
    if (!fold_ahead_enabled() || !gdn_replay || n_rs_seq == 0 || hparams.wkv_head_size != 0 || hparams.n_embd_head_kda != 0 ||
            hparams.n_embd_head_la != 0 || hparams.mix_enabled || hparams.ssm_d_state == 0) {
        return {nullptr, 0};
    }
    const int64_t S_v = hparams.ssm_d_state;
    const int64_t m   = n_rs_seq;
    ggml_backend_buffer_type_t buft = nullptr;
    size_t worst = 0;
    for (size_t il = 0; il < s_ckpt_l.size(); ++il) {
        if (s_ckpt_l[il] == nullptr) {
            continue;
        }
        if (buft == nullptr && s_ckpt_l[il]->buffer != nullptr) {
            buft = ggml_backend_buffer_get_type(s_ckpt_l[il]->buffer);
        }
        const int64_t H_v = hparams.n_embd_s((uint32_t) il) / (S_v * S_v);
        // q, k, v [S_v, H_v, m]; g, beta [1, H_v, m]; op output = attention [S_v, H_v, m] + state [S_v, S_v, H_v]
        const int64_t f = 3 * S_v * H_v * m + 2 * H_v * m + S_v * H_v * m + S_v * S_v * H_v;
        // 6 tensors per chain, each padded to the allocator alignment
        worst = std::max(worst, (size_t) n_seqs * ((size_t) f * sizeof(float) + 6 * 512));
    }
    return {buft, worst}; // buft nullptr in the fit dry run (rows not allocated yet): the caller picks the device
}

static std::atomic<uint64_t> g_fold_ahead_noprefix{0};

void llama_memory_recurrent::fold_ahead_noprefix_bump() {
    g_fold_ahead_noprefix.fetch_add(1, std::memory_order_relaxed);
}

uint64_t llama_memory_recurrent::fold_ahead_noprefix_count() {
    return g_fold_ahead_noprefix.load(std::memory_order_relaxed);
}

void llama_memory_recurrent::fold_ahead_commit(const std::vector<llama_seq_id> & seqs) {
    for (const llama_seq_id seq : seqs) {
        ckpt_span[seq] = replay_len[seq];
    }
}

bool llama_memory_recurrent::replay_short_join(bool one) {
    static const bool join = [] {
        const char * e = getenv("LLAMA_GDN_REPLAY_SHORT_JOIN"); // =0: short rounds stay strict (split, A/B)
        return e == nullptr || strcmp(e, "0") != 0;
    }();
    return join && replay_static_on() && (one || replay_short_on());
}

bool llama_memory_recurrent::replay_join_width(uint32_t n_seq_tokens, uint32_t n_rs_seq, bool one) {
    return replay_static_width(n_seq_tokens, n_rs_seq, one) && (n_seq_tokens >= n_rs_seq || replay_short_join(one));
}

uint32_t llama_memory_recurrent::replay_span_new(uint32_t ckpt_span, uint32_t replay_len, uint32_t n_seq_tokens, uint32_t n_rs_seq, bool one) {
    if (n_seq_tokens < n_rs_seq && replay_static_width(n_seq_tokens, n_rs_seq, one)) {
        return n_seq_tokens;
    }
    const uint32_t m = ckpt_span - std::min(ckpt_span, replay_len);
    return std::min(m + n_seq_tokens, n_rs_seq);
}

void llama_memory_recurrent::replay_split::count_tokens(const llama_batch & batch) {
    n_tokens.assign(replay_len.size(), 0);
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        for (int32_t k = 0; k < batch.n_seq_id[i]; ++k) {
            const llama_seq_id seq = batch.seq_id[i][k];
            if (seq >= 0 && (size_t) seq < n_tokens.size()) {
                n_tokens[seq]++;
            }
        }
    }
}

bool llama_memory_recurrent::replay_split::strict(llama_seq_id a, llama_seq_id b) const {
    if (a < 0 || b < 0 || (size_t) a >= replay_len.size() || (size_t) b >= replay_len.size()) {
        return true;
    }
    return replay_len[a] == replay_len[b] && ckpt_span[a] == ckpt_span[b] && s_stale[a] == s_stale[b];
}

bool llama_memory_recurrent::replay_split::compat(llama_seq_id a, llama_seq_id b) const {
    if (strict(a, b)) {
        return true;
    }
    // [TAG_GDN_REPLAY_LANES] both seqs can fill a static-width ubatch; split_equal's strict guard checks the real width
    if (lanes && (size_t) a < n_tokens.size() && (size_t) b < n_tokens.size()) {
        const uint32_t na = n_tokens[a];
        const uint32_t nb = n_tokens[b];
        return replay_join_width(na, n_rs_seq, one) && replay_join_width(nb, n_rs_seq, one);
    }
    return false;
}

void llama_memory_recurrent::replay_split::advance(const llama_ubatch & ubatch, uint32_t split_cut) {
    if (!active || ubatch.n_tokens == 0) {
        return;
    }
    const uint32_t n_seq_tokens = ubatch.n_seqs > 0 ? ubatch.n_tokens / ubatch.n_seqs : 0;
    // [TAG_GDN_REPLAY_LANES] lanes that differ only on the static verify graph (checked before the values below are
    // overwritten). Without lanes compat == strict, so this check is skipped there.
    bool mixed = false;
    for (uint32_t i = 1; lanes && i < ubatch.n_seqs_unq && !mixed; ++i) {
        mixed = !strict(ubatch.seq_id_unq[0], ubatch.seq_id_unq[i]);
    }
    if (mixed) {
        GGML_ASSERT(replay_join_width(n_seq_tokens, n_rs_seq, one));
    }
    if (stats != nullptr) {
        stats->n_ubatch++;
        stats->n_joint  += mixed;
        stats->n_strict += (split_cut & llama_batch_allocr::SPLIT_CUT_COMPAT) != 0;
        stats->n_width  += (split_cut & llama_batch_allocr::SPLIT_CUT_WIDTH)  != 0;
        stats->n_tail   += (split_cut & llama_batch_allocr::SPLIT_CUT_TAIL)   != 0;
        stats->n_bystand += (split_cut & llama_batch_allocr::SPLIT_CUT_SET)   != 0;
        // LLAMA_GDN_REPLAY_LANES_LOG=N: print the counts every N ubatches instead of every 4096 (diagnostics only)
        static const uint64_t log_every = [] {
            const char * e = getenv("LLAMA_GDN_REPLAY_LANES_LOG");
            const unsigned long long v = e != nullptr ? strtoull(e, nullptr, 10) : 0;
            return v > 0 ? (uint64_t) v : (uint64_t) 4096;
        }();
        if (stats->n_ubatch % log_every == 0) {
            LLAMA_LOG_INFO("%s: gdn_replay lanes: %llu ubatches, %llu joint; cuts: strict %llu, width < n_rs_seq %llu, keep-tail %llu, bystander %llu\n", __func__,
                    (unsigned long long) stats->n_ubatch, (unsigned long long) stats->n_joint, (unsigned long long) stats->n_strict,
                    (unsigned long long) stats->n_width, (unsigned long long) stats->n_tail, (unsigned long long) stats->n_bystand);
        }
    }
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        const llama_seq_id seq = ubatch.seq_id_unq[i];
        if (seq >= 0 && (size_t) seq < has_cell.size()) {
            has_cell[seq] = 1;
        }
    }
    // the cells after find_slot's gather (members move to [min, min + n_seqs))
    if (!tail.empty()) {
        int32_t cmin = -1;
        for (uint32_t s = 0; s < ubatch.n_seqs; ++s) {
            const uint32_t i = s*n_seq_tokens;
            const llama_seq_id seq = ubatch.seq_id[i][0];
            if (ubatch.n_seq_id[i] != 1 || seq < 0 || (size_t) seq >= tail.size() || tail[seq] < 0) {
                cmin = -1; // a new or shared cell: find_slot takes an empty cell, not tracked here
                break;
            }
            cmin = cmin < 0 ? tail[seq] : std::min(cmin, tail[seq]);
        }
        if (cmin < 0) {
            tail.clear();
            owner.clear();
        }
        for (uint32_t s = 0; s < ubatch.n_seqs && !tail.empty(); ++s) {
            const llama_seq_id seq = ubatch.seq_id[s*n_seq_tokens][0];
            const int32_t dst = cmin + (int32_t) s;
            const int32_t src = tail[seq];
            if (dst == src) {
                continue;
            }
            std::swap(owner[dst], owner[src]);
            tail[seq] = dst;
            if (owner[src] >= 0) {
                tail[owner[src]] = src;
            } else if (owner[src] == -2) {
                tail.clear();
                owner.clear();
            }
        }
    }
    // same values the graph input takes (max over the ubatch's lanes), same update as consume_replay()
    uint32_t r = 0;
    uint32_t span = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        const llama_seq_id seq = ubatch.seq_id_unq[i];
        if (seq >= 0 && (size_t) seq < replay_len.size()) {
            r    = std::max(r,    replay_len[seq]);
            span = std::max(span, ckpt_span[seq]);
        }
    }
    const uint32_t span_new = replay_span_new(span, r, n_seq_tokens, n_rs_seq, one);
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        const llama_seq_id seq = ubatch.seq_id_unq[i];
        if (seq >= 0 && (size_t) seq < replay_len.size()) {
            replay_len[seq] = 0;
            ckpt_span[seq]  = span_new;
            s_stale[seq]    = 0;
        }
    }
}

bool llama_memory_recurrent::replay_split::set_ok(const std::vector<llama_seq_id> & seqs) const {
    auto member = [&](llama_seq_id q) {
        return std::find(seqs.begin(), seqs.end(), q) != seqs.end();
    };
    // the cell range find_slot will use; unknown cells: any seq with a state outside the ubatch blocks it
    bool known = !tail.empty();
    int32_t cmin = -1;
    int32_t cmax = -1;
    for (const llama_seq_id seq : seqs) {
        if (!known || seq < 0 || (size_t) seq >= tail.size() || tail[seq] < 0) {
            known = false;
            break;
        }
        cmin = cmin < 0 ? tail[seq] : std::min(cmin, tail[seq]);
        cmax = std::max(cmax, tail[seq]);
    }
    for (llama_seq_id q = 0; (size_t) q < has_cell.size(); ++q) {
        if (!has_cell[q] || member(q)) {
            continue;
        }
        if (!known || (size_t) q >= tail.size() || tail[q] < 0 || (tail[q] >= cmin && tail[q] <= cmax)) {
            return false;
        }
    }
    return true;
}

llama_batch_allocr::seq_set_fn llama_memory_recurrent::replay_split::set_fn() const {
    if (!active || move) {
        return nullptr;
    }
    return [this](const std::vector<llama_seq_id> & seqs) { return set_ok(seqs); };
}

llama_batch_allocr::seq_compat_fn llama_memory_recurrent::replay_split::fn() const {
    if (!active) {
        return nullptr;
    }
    return [this](llama_seq_id a, llama_seq_id b) { return compat(a, b); };
}

llama_batch_allocr::seq_compat_fn llama_memory_recurrent::replay_split::strict_fn() const {
    if (!active || !lanes) {
        return nullptr;
    }
    return [this](llama_seq_id a, llama_seq_id b) { return strict(a, b); };
}

llama_memory_recurrent::replay_split llama_memory_recurrent::make_replay_split(const llama_batch_allocr & balloc) const {
    replay_split rs;
    if (!gdn_replay) {
        return rs;
    }
    rs.active     = true;
    rs.lanes      = gdn_replay_lanes;
    rs.move       = gdn_replay_move;
    rs.one        = gdn_replay_one;
    rs.n_rs_seq   = n_rs_seq;
    rs.replay_len = replay_len;
    rs.ckpt_span  = ckpt_span;
    rs.s_stale    = s_stale;

    const llama_batch & batch = balloc.get_batch();
    if (rs.lanes) {
        rs.count_tokens(batch);
        rs.stats = &lstats;
    }
    rs.owner.assign(size, -1);
    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].seq_id.size() == 1) {
            rs.owner[i] = *cells[i].seq_id.begin();
        } else if (cells[i].seq_id.size() > 1) {
            rs.owner[i] = -2;
        }
    }
    rs.tail.assign(size, -1);
    rs.has_cell.assign(size, 0);
    for (uint32_t q = 0; q < size; ++q) {
        const int32_t t = cells[q].tail;
        rs.has_cell[q] = t >= 0;
        if (t >= 0 && rs.owner[t] == (int32_t) q) {
            rs.tail[q] = t;
        }
    }

    // is anything kept apart in this batch? only for the log
    llama_seq_id first = -1;
    bool disagree = false;
    for (int32_t i = 0; i < batch.n_tokens && !disagree; ++i) {
        for (int32_t k = 0; k < batch.n_seq_id[i]; ++k) {
            const llama_seq_id seq = batch.seq_id[i][k];
            if (first < 0) {
                first = seq;
            } else if (!rs.compat(first, seq)) {
                disagree = true;
                break;
            }
        }
    }
    if (disagree) {
        static std::atomic<int> logged{-1};
        if (llama_log_once(logged)) {
            LLAMA_LOG_INFO("%s: gdn_replay: sequences in this batch have different pending replays; "
                           "they go into separate ubatches (logged once)\n", __func__);
        }
    }
    return rs;
}

llama_memory_context_ptr llama_memory_recurrent::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        // [TAG_GDN_REPLAY_SPLIT]
        replay_split rsplit = make_replay_split(balloc);

        std::vector<llama_ubatch> ubatches;
        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // TODO: non-sequential equal split can be done if using unified KV cache
                //       for simplicity, we always use sequential equal split for now
                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_keep_tail = std::max<uint32_t>(n_rs_seq > 0 ? n_rs_seq + 1 : 0, tree1seq_armed_cols());
                ubatch = balloc.split_equal(n_ubatch, true, n_keep_tail, rsplit.fn(),
                        rsplit.strict_fn(), rsplit.n_mixed_min(), rsplit.set_fn());
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            rsplit.advance(ubatch, balloc.get_split_cut());

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        if (!prepare(ubatches)) {
            break;
        }

        return std::make_unique<llama_memory_recurrent_context>(this, std::move(ubatches));
    } while (false);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_recurrent::init_full() {
    return std::make_unique<llama_memory_recurrent_context>(this);
}

llama_memory_context_ptr llama_memory_recurrent::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(lctx);
    GGML_UNUSED(optimize);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
}

bool llama_memory_recurrent::prepare(const std::vector<llama_ubatch> & ubatches) {
    // simply remember the full state because it is very small for this type of cache
    // TODO: optimize
    auto org_cells = cells;
    auto org_used = used;
    auto org_head = head;
    auto org_n    = n;
    auto org_rs_z = rs_z;
    // find_slot credits each sequence's rs_valid with the ubatch's tokens; this dry run must not,
    // or apply() credits them a second time and a rollback deeper than the real history is accepted
    auto org_rs_valid = rs_valid;
    auto org_rs_keep_n = rs_keep_n;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        if (!find_slot(ubatch, /*dry_run=*/ true)) {
            success = false;
            break;
        }
    }

    // restore the original state
    cells = std::move(org_cells);
    used = org_used;
    head = org_head;
    n    = org_n;
    rs_z = org_rs_z;
    rs_valid = std::move(org_rs_valid);
    rs_keep_n = std::move(org_rs_keep_n);

    return success;
}

bool llama_memory_recurrent::find_slot(const llama_ubatch & ubatch, bool dry_run) {
    const uint32_t n_seqs       = ubatch.n_seqs;

    if (!dry_run && fast_ssm_verify) {
        if (!flush_fast_verify(/*commit_conv=*/true, /*sync=*/false, -1, /*normalize_plane0=*/!is_fast_verify_ubatch(ubatch))) {
            return false;
        }
    }
    if (!dry_run && !rs_ring && keep_base_width(ubatch.n_seq_tokens) && !keep_base_copy(ubatch.seq_id[0][0])) {
        LLAMA_LOG_ERROR("%s: the state before a batch of %u tokens could not be kept\n", __func__, ubatch.n_seq_tokens);
        return false;
    }
    if (!dry_run && gdp_tapefold) {
        // Flush uncommitted verify tape before any prefill (T > 8) or non-tapefold batch,
        // or when multi-seq cell rearrangement may relocate active cells.
        bool need_flush = !is_gdp_tapefold_ubatch(ubatch);
        if (!need_flush && n_seqs > 1) {
            int32_t min_t = (int32_t) size - 1;
            int32_t max_t = 0;
            for (uint32_t s = 0; s < n_seqs && !need_flush; ++s) {
                const uint32_t idx = ubatch.set_first(s);
                const llama_seq_id sid = ubatch.seq_id[idx][0];
                if (sid < 0 || (uint32_t) sid >= size) {
                    need_flush = true;
                    break;
                }
                const int32_t tl = cells[sid].tail;
                if (tl < 0 || cells[tl].seq_id.size() > 1) {
                    need_flush = true;
                    break;
                }
                if (tl < min_t) min_t = tl;
                if (tl > max_t) max_t = tl;
            }
            if (!need_flush && (max_t - min_t + 1) != (int32_t) n_seqs) {
                need_flush = true;
            }
            if (!need_flush) {
                for (uint32_t s = 0; s < n_seqs; ++s) {
                    const llama_seq_id sid = ubatch.seq_id[ubatch.set_first(s)][0];
                    if (cells[sid].tail != min_t + (int32_t) s) {
                        need_flush = true;
                        break;
                    }
                }
            }
        }
        if (need_flush && !flush_gdp_tapefold(-1, /*sync=*/false)) {
            return false;
        }
    }

    // Snapshot recurrent metadata when lazy VMM mapping is active so OOM leaves all cells/swaps/rollback untouched.
    struct lazy_find_slot_snap {
        bool                                 on   = false;
        uint32_t                             head = 0;
        uint32_t                             n    = 0;
        uint32_t                             used = 0;
        int32_t                              rs_z = -1;
        std::vector<mem_cell>                cells;
        std::vector<uint32_t>                rs_idx;
        std::vector<uint32_t>                rs_base;
        std::vector<uint32_t>                rs_off;
        std::vector<uint32_t>                rs_valid;
        std::vector<uint32_t>                rs_keep_n;
        std::vector<uint32_t>                replay_len;
        std::vector<uint32_t>                ckpt_span;
        std::vector<uint8_t>                 s_stale;
        std::vector<uint8_t>                 fast_s_plane;
        std::vector<fast_verify_state>       fast_verify;
        std::vector<gdp_tapefold_state>      gdp_tf;
        std::map<llama_seq_id, tree1seq_state> tree1;
    } lazy_snap;
    if (!dry_run && lazy_slot_state_on()) {
        lazy_snap.on           = true;
        lazy_snap.head         = head;
        lazy_snap.n            = n;
        lazy_snap.used         = used;
        lazy_snap.rs_z         = rs_z;
        lazy_snap.cells        = cells;
        lazy_snap.rs_idx       = rs_idx;
        lazy_snap.rs_base      = rs_base;
        lazy_snap.rs_off       = rs_off;
        lazy_snap.rs_valid     = rs_valid;
        lazy_snap.rs_keep_n    = rs_keep_n;
        lazy_snap.replay_len   = replay_len;
        lazy_snap.ckpt_span    = ckpt_span;
        lazy_snap.s_stale      = s_stale;
        lazy_snap.fast_s_plane = fast_s_plane;
        lazy_snap.fast_verify  = fast_verify;
        lazy_snap.gdp_tf       = gdp_tf;
        lazy_snap.tree1        = tree1;
    }

    if (!dry_run && !tree1.empty()) {
        for (auto & [_, st] : tree1) {
            st.live = false;
        }
    }

    llama_seq_id tree_seq = -1;
    if (!tree1.empty() && ubatch.n_seq_id != nullptr && ubatch.seq_id != nullptr) {
        llama_seq_id armed_seq = -1;
        bool multi_seq_conflict = false;
        for (uint32_t k = 0; k < ubatch.n_tokens; ++k) {
            const int32_t n_sid = ubatch.n_seq_id[k];
            if (ubatch.seq_id[k] == nullptr) {
                continue;
            }
            for (int32_t j = 0; j < n_sid; ++j) {
                const llama_seq_id sid = ubatch.seq_id[k][j];
                const auto it = tree1.find(sid);
                if (it != tree1.end() && it->second.armed) {
                    if (armed_seq < 0) {
                        armed_seq = sid;
                    } else if (armed_seq != sid) {
                        multi_seq_conflict = true;
                    }
                }
            }
        }
        if (armed_seq >= 0) {
            if (multi_seq_conflict || n_seqs != 1 || ubatch.n_seqs_unq != 1) {
                LLAMA_LOG_ERROR("%s: TREE1SEQ: armed sequence %d in multi-sequence ubatch (n_seqs=%u, n_seqs_unq=%u); refusing\n",
                        __func__, armed_seq, n_seqs, ubatch.n_seqs_unq);
                return false;
            }
            for (uint32_t k = 0; k < ubatch.n_tokens; ++k) {
                if (ubatch.n_seq_id[k] != 1 || ubatch.seq_id[k] == nullptr || ubatch.seq_id[k][0] != armed_seq) {
                    LLAMA_LOG_ERROR("%s: TREE1SEQ: armed sequence %d shares ubatch with another sequence at token %u; refusing\n",
                            __func__, armed_seq, k);
                    return false;
                }
            }
            tree_seq = armed_seq;
        }
    }

    // if we have enough unused cells before the current head ->
    //   better to start searching from the beginning of the cache, hoping to fill it
    if (head > used + 2*n_seqs) {
        head = 0;
    }

    // For recurrent state architectures (like Mamba or RWKV),
    // each cache cell can store the state for a whole sequence.
    // A slot should be always be contiguous.

    // can only process batches with an equal number of new tokens in each sequence
    GGML_ASSERT(ubatch.equal_seqs());

    int32_t min = size - 1;
    int32_t max = 0;

    // everything should fit if all seq_ids are smaller than the max
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = ubatch.set_first(s); // first token of sequence set s (LLAMA_VERIFY_RAGGED: unequal sets)
        const uint32_t n_seq_id = ubatch.n_seq_id[i];

        for (uint32_t j = 0; j < n_seq_id; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];

            if (seq_id < 0 || (uint32_t) seq_id >= size) {
                // too big seq_id
                // TODO: would it be possible to resize the cache instead?
                LLAMA_LOG_ERROR("%s: seq_id=%d >= n_seq_max=%u Try using a bigger --parallel value\n", __func__, seq_id, n_seq_max);
                return false;
            }
            if (j > 0) {
                auto & seq = cells[seq_id];
                if (seq.tail >= 0) {
                    const int32_t old_tail = seq.tail;
                    auto & cell = cells[old_tail];
                    // clear cells from seq_ids that become shared
                    // (should not normally happen, but let's handle it anyway)
                    cell.seq_id.erase(seq_id);
                    seq.tail = -1;
                    if (cell.seq_id.empty()) {
                        cell.pos = -1;
                        cell.src = -1;
                        if (!dry_run && (size_t) old_tail < fast_s_plane.size()) {
                            fast_s_plane[old_tail] = 0;
                        }
                        used -= 1;
                    }
                }
            }
        }
    }

#ifndef NDEBUG
    {
        std::vector<int32_t> tails_verif;
        tails_verif.assign(size, -1);
        for (uint32_t i = 0; i < size; ++i) {
            auto & cell = cells[i];
            for (llama_seq_id seq_id : cell.seq_id) {
                if (tails_verif[seq_id] != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tails_verif[seq_id]);
                }
                tails_verif[seq_id] = i;
            }
        }
        for (uint32_t i = 0; i < size; ++i) {
            if (tails_verif[i] != cells[i].tail) {
                LLAMA_LOG_ERROR("%s: wrong tail for seq_id %d, (%d instead of %d)\n", __func__, i, cells[i].tail, tails_verif[i]);
            }
        }
    }
#endif

    // find next empty cell
    uint32_t next_empty_cell = head;

    for (uint32_t i = 0; i < size; ++i) {
        if (next_empty_cell >= size) { next_empty_cell -= size; }
        auto & cell = cells[next_empty_cell];
        if (cell.is_empty()) { break; }
        next_empty_cell += 1;
    }

    // find usable cell range
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = ubatch.set_first(s);
        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        auto & seq_meta = cells[seq_id];
        bool has_cell = false;
        if (seq_meta.tail >= 0) {
            auto & cell = cells[seq_meta.tail];
            GGML_ASSERT(cell.has_seq_id(seq_id));
            // does this seq_id "own" the cell?
            if (cell.seq_id.size() == 1) { has_cell = true; }
        }
        if (!has_cell) {
            auto & empty_cell = cells[next_empty_cell];
            GGML_ASSERT(empty_cell.is_empty());
            // copy old tail into the empty cell
            if (seq_meta.tail >= 0) {
                auto & orig_cell = cells[seq_meta.tail];
                empty_cell.pos = orig_cell.pos;
                empty_cell.src = orig_cell.src;
                orig_cell.seq_id.erase(seq_id);
                empty_cell.seq_id.insert(seq_id); // will be overwritten
                GGML_ASSERT(!orig_cell.is_empty()); // has at least one remaining seq_id
            }
            seq_meta.tail = next_empty_cell;
            // find next empty cell
            if (s + 1 < n_seqs) {
                for (uint32_t j = 0; j < size; ++j) {
                    next_empty_cell += 1;
                    if (next_empty_cell >= size) { next_empty_cell -= size; }
                    auto & cell = cells[next_empty_cell];
                    if (cell.is_empty()) { break; }
                }
            }
        }
        if (min > seq_meta.tail) { min = seq_meta.tail; }
        if (max < seq_meta.tail) { max = seq_meta.tail; }
    }

    // gather and re-order
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = ubatch.set_first(s);
        const int32_t dst_id = s + min;
        const int32_t src_id = cells[ubatch.seq_id[i][0]].tail;
        if (dst_id != src_id) {
            auto & dst_cell = cells[dst_id];
            auto & src_cell = cells[src_id];

            std::swap(dst_cell.pos, src_cell.pos);
            std::swap(dst_cell.src, src_cell.src);
            std::swap(dst_cell.seq_id, src_cell.seq_id);

            // swap tails
            for (uint32_t j = 0; j < size; ++j) {
                int32_t & tail = cells[j].tail;
                if (tail == src_id) {
                    tail = dst_id;
                } else if (tail == dst_id) {
                    tail = src_id;
                }
            }
        }
    }

    // update the pos of the used seqs
    if (tree_seq >= 0) {
        const int32_t cell_id = min;
        auto & cell = cells[cell_id];
        cell.seq_id.clear();
        cell.seq_id.insert(tree_seq);
        cells[tree_seq].tail = cell_id;
    } else {
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = ubatch.set_first(s);
        const uint32_t n_seq_tokens = ubatch.set_rows(s); // LLAMA_VERIFY_RAGGED: this set's own rows
        const llama_pos last_pos = ubatch.pos[i + n_seq_tokens - 1];
        const int32_t cell_id = s + min;
        auto & cell = cells[cell_id];

        if (ubatch.n_pos == 1 && cell.pos >= 0 && last_pos != cell.pos + (llama_pos) n_seq_tokens) {
            // What should happen when the pos backtracks or skips a value?
            // Clearing the state mid-batch would require special-casing which isn't done.
            LLAMA_LOG_WARN("%s: non-consecutive token position %d after %d for sequence %d with %u new tokens\n",
                __func__, last_pos, cell.pos, ubatch.seq_id[i][0], n_seq_tokens);
        }
        cell.pos = last_pos;
        cell.rs_max = n_seq_tokens <= n_rs_seq + 1 ? n_seq_tokens - 1 : 0;
        cell.seq_id.clear();
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];
            cell.seq_id.insert(seq_id);
            cells[seq_id].tail = cell_id;

            // RB1b: this ubatch contributes n_seq_tokens new snapshots for the seq (the writer
            // bound from 3772c377e), so that many more slots behind the head are now real.
            // Saturates at the ring capacity; older slots survive, which is why this accumulates
            // rather than assigns. Assigning would report 1 valid slot after a 1-token ubatch and
            // refuse the perfectly legal deep rollback that test-recurrent-state-rollback performs
            // after replaying N tokens one at a time.
            //
            // The shared-cell question the first pass left open ("is n_seq_tokens really this
            // seq's contribution when one cell carries several seq_ids?") is YES, and it is a
            // property of the indexing right above: the ubatch is equal-split, `i` is pinned to
            // s*n_seq_tokens -- the FIRST token slot of stream s -- and `j` walks the seq_ids
            // attached to that one slot. Every such seq_id aliases the same token run, so each
            // really did receive all n_seq_tokens of them. There is no over-credit. (This leans on
            // the equal-split invariant, but so does the cell.pos update directly above it, so
            // rs_valid assumes nothing the surrounding code did not already assume.)
            if (n_rs_seq != 0 && (size_t) seq_id < rs_valid.size()) {
                if (gdp_tapefold) {
                    rs_valid[seq_id] = is_gdp_tapefold_ubatch(ubatch)
                        ? std::min<uint32_t>(n_seq_tokens, n_rs_seq)
                        : 0u;
                    rs_keep_n[seq_id] = 0;
                } else {
                    const uint64_t grown = (uint64_t) rs_valid[seq_id] + n_seq_tokens;
                    rs_valid[seq_id] = grown > n_rs_seq ? n_rs_seq : (uint32_t) grown;
                    // [VSHIFT] / [CONVSPAN] without shifting older planes, only the windows this ubatch wrote (0..n-1) are valid
                    if ((rs_shift_skip || conv_span) && n_seq_tokens <= n_rs_seq) {
                        rs_valid[seq_id] = n_seq_tokens - 1;
                    }
                    // [TAG_RECURRENT_KEEP_BASE] groups 0..K-2 are this ubatch, group K-1 is the state before it
                    rs_keep_n[seq_id] = 0;
                    if (keep_base_width(n_seq_tokens)) {
                        rs_valid[seq_id]  = n_rs_seq - 1;
                        rs_keep_n[seq_id] = n_seq_tokens;
                    }
                }
            }
        }
    }
    }

    // Find first cell without src refs, to use as the zero-ed state
    {
        // TODO: bake-in src refcounts in the cell metadata
        std::vector<int32_t> refcounts(size, 0);
        for (size_t i = 0; i < size; ++i) {
            const int32_t src = cells[i].src;
            if (src >= 0) {
                refcounts[src] += 1;
            }
        }

        rs_z = -1;
        for (int i = min; i <= max; ++i) {
            if (refcounts[i] == 0) {
                rs_z = i;
                break;
            }
        }

        // [TAG_RECURRENT_ROLLBACK_RING] the zeroed state is plane 0 of row rs_z (build_rs scales
        // that row in place); nothing references the cell, so its ring base can be pinned to 0. Not in the trial run of
        // prepare(): there the cell may be one that an earlier ubatch of the batch leaves, and it still holds a sequence
        if (!dry_run && rs_z >= 0 && (size_t) rs_z < rs_base.size()) {
            rs_base[rs_z] = 0;
        }
        if (!dry_run && rs_z >= 0 && (size_t) rs_z < fast_s_plane.size()) {
            fast_s_plane[rs_z] = 0;
        }

        for (int i = min; i <= max; ++i) {
            if (cells[i].src < 0) {
                GGML_ASSERT(rs_z >= 0);
                cells[i].src0 = rs_z;
                // with replay an empty cell between the used ones gets its zero conv state in the plane this ubatch reads
                // (plane r), not in plane 0: it has to be cleared again when a sequence starts in it
                cells[i].src  = gdn_replay && cells[i].is_empty() ? -1 : i;
            } else {
                // Stage the source ids for all used cells to allow correct seq_* behavior
                // and still make these values available when setting the inputs
                cells[i].src0 = cells[i].src;
                if (tree_seq < 0) {
                    cells[i].src = i; // avoid moving or clearing twice
                }
            }
        }
    }

    // allow getting the range of used cells, from head to head + n
    head = min;
    n    = max - min + 1;
    used = std::count_if(cells.begin(), cells.end(),
        [](const mem_cell & cell){ return !cell.is_empty(); });

    if (tree_seq >= 0) {
        auto & t = tree1[tree_seq];
        const uint32_t n_seq_tokens = ubatch.n_seq_tokens; // one sequence, never ragged
        const uint32_t n_cols = (uint32_t) t.parent.size();
        if (n_seq_tokens < n_cols) {
            LLAMA_LOG_ERROR("%s: TREE1SEQ: ubatch has %u tokens < %u tree columns (n_ubatch too small)\n",
                    __func__, n_seq_tokens, n_cols);
            return false;
        }
        const uint32_t t_tree0 = n_seq_tokens - n_cols;
        if (ubatch.pos != nullptr) {
            const llama_pos pos0 = ubatch.pos[t_tree0];
            for (uint32_t c = 0; c < n_cols; ++c) {
                if (ubatch.pos[t_tree0 + c] != pos0 + t.depth[c]) {
                    LLAMA_LOG_ERROR("%s: TREE1SEQ: column %u pos %d != pos0 (%d) + depth (%d)\n",
                            __func__, c, ubatch.pos[t_tree0 + c], pos0, t.depth[c]);
                    return false;
                }
            }
        }
        if (!dry_run) {
            const int32_t cell_id = min;
            const int32_t src0    = cells[cell_id].src0;
            GGML_ASSERT(src0 >= 0 && (uint32_t) src0 < size);
            int32_t s_base_row = src0;
            int32_t r_base_row = src0;
            if (gdn_replay) {
                s_base_row = src0;
                r_base_row = (int32_t) replay_len[tree_seq] * (int32_t) size + src0;
            } else if (rs_ring) {
                const uint32_t K     = n_rs_seq + 1;
                const uint32_t plane = (rs_base[src0] + rs_idx[tree_seq]) % K;
                s_base_row = (int32_t) (plane * size) + src0;
                r_base_row = s_base_row;
            } else if (fast_ssm_verify) {
                const uint32_t r_idx = rs_idx[tree_seq];
                const uint32_t s_pl  = r_idx > 0 ? r_idx : (uint32_t) fast_s_plane[src0];
                s_base_row = (int32_t) (s_pl * size) + src0;
                r_base_row = (int32_t) (r_idx * size) + src0;
            } else if (gdp_tapefold) {
                s_base_row = src0;
                r_base_row = src0;
            } else if (n_rs_seq > 0) {
                const uint32_t plane = rs_idx[tree_seq];
                s_base_row = (int32_t) (plane * size) + src0;
                r_base_row = s_base_row;
            }
            const bool need_s_base = !gdp_tapefold && ((t_tree0 > 0) ||
                (gdn_replay && (replay_len[tree_seq] > 0 || s_stale[tree_seq] != 0)));
            t.ub_pos       = ubatch.pos;
            t.n_seq_tokens = n_seq_tokens;
            t.t_tree0      = t_tree0;
            t.pos0         = ubatch.pos != nullptr ? ubatch.pos[t_tree0] : 0;
            t.cell_id      = cell_id;
            t.s_base_row   = s_base_row;
            t.r_base_row   = r_base_row;
            t.need_s_base  = need_s_base;
            t.armed        = false;
            t.recorded     = true;
            t.live         = true;
            if (!gdp_tapefold && !ensure_tree_staging(n_cols, n_seq_tokens, need_s_base)) {
                tree1.erase(tree_seq);
                return false;
            }
        }
    }

    if (!dry_run && n >= n_seqs && !lazy_sync_cells(/*include_ubatch=*/true, /*allow_unmap=*/false)) {
        LLAMA_LOG_ERROR("%s: [SLOTLAZY] out of VRAM mapping active recurrent slot pages\n", __func__);
        if (lazy_snap.on) {
            head         = lazy_snap.head;
            n            = lazy_snap.n;
            used         = lazy_snap.used;
            rs_z         = lazy_snap.rs_z;
            cells        = std::move(lazy_snap.cells);
            rs_idx       = std::move(lazy_snap.rs_idx);
            rs_base      = std::move(lazy_snap.rs_base);
            rs_off       = std::move(lazy_snap.rs_off);
            rs_valid     = std::move(lazy_snap.rs_valid);
            rs_keep_n    = std::move(lazy_snap.rs_keep_n);
            replay_len   = std::move(lazy_snap.replay_len);
            ckpt_span    = std::move(lazy_snap.ckpt_span);
            s_stale      = std::move(lazy_snap.s_stale);
            fast_s_plane = std::move(lazy_snap.fast_s_plane);
            fast_verify  = std::move(lazy_snap.fast_verify);
            gdp_tf       = std::move(lazy_snap.gdp_tf);
            tree1        = std::move(lazy_snap.tree1);
        }
        return false;
    }

    // sanity check
    return n >= n_seqs;
}

bool llama_memory_recurrent::get_can_shift() const {
    // shifting the pos is trivial for recurrent models
    return true;
}

bool llama_memory_recurrent::is_empty() const {
    const bool res = ctxs_bufs.empty();
    assert(!res || total_size() == 0);
    return res;
}

size_t llama_memory_recurrent::total_size() const {
    size_t size = 0;
    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_memory_recurrent::size_r_bytes() const {
    size_t size_r_bytes = 0;

    for (const auto & r : r_l) {
        if (r != nullptr) {
            size_r_bytes += ggml_nbytes(r);
        }
    }

    return size_r_bytes;
}

size_t llama_memory_recurrent::size_s_bytes() const {
    size_t size_s_bytes = 0;

    for (const auto & s : s_l) {
        if (s != nullptr) {
            size_s_bytes += ggml_nbytes(s);
        }
    }

    for (const auto & ingr : ingr_l) {
        if (ingr != nullptr) {
            size_s_bytes += ggml_nbytes(ingr);
        }
    }

    for (const auto & ckpt : s_ckpt_l) {
        if (ckpt != nullptr && !gdn_replay_one) { // else the rows of s_l
            size_s_bytes += ggml_nbytes(ckpt);
        }
    }

    for (const auto & tp : gdp_tape_l) {
        if (tp != nullptr) {
            size_s_bytes += ggml_nbytes(tp);
        }
    }

    for (const auto & lp : gdp_params_l) {
        if (lp != nullptr) {
            size_s_bytes += ggml_nbytes(lp);
        }
    }

    return size_s_bytes;
}

size_t llama_memory_recurrent::size_p_bytes() const {
    size_t size_p_bytes = 0;

    for (const auto & p : p_l) {
        if (p != nullptr) {
            size_p_bytes += ggml_nbytes(p);
        }
    }

    return size_p_bytes;
}

uint32_t llama_memory_recurrent::keep_next_max() const {
    if (n_rs_seq < 2 || is_empty() || hydra_active || gdn_replay || gdp_tapefold || conv_span) {
        return 0;
    }
    if (rs_ring) {
        return KEEP_NEXT_MAX;
    }
    // the shift layout copies rows on the stream of one card, for a cell that never moves
    if (!rs_shift_skip || fast_cuda_be == nullptr || n_seq_max != 1 || size != 1) {
        return 0;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(fast_cuda_be);
    for (const auto * v : { &s_l, &r_l, &p_l }) {
        for (const ggml_tensor * t : *v) {
            if (t != nullptr && (t->buffer == nullptr || ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) != dev)) {
                return 0;
            }
        }
    }
    return KEEP_NEXT_MAX;
}

bool llama_memory_recurrent::keep_next(uint32_t n_tokens) {
    rs_keep_next = 0;
    if (n_tokens <= n_rs_seq + 1 || n_tokens > keep_next_max()) {
        return n_tokens == 0;
    }
    rs_keep_next = n_tokens;
    return true;
}

// shift layout: the rows that hold seq_id's logical state (recurrent state, conv history, PLE history) go to plane K - 1,
// on the stream the graphs run on, before the ubatch overwrites planes 0..K-2. After flush_fast_verify().
bool llama_memory_recurrent::keep_base_copy(llama_seq_id seq_id) {
    if (cells[seq_id].tail < 0 || fast_cuda_be == nullptr) {
        return false;
    }
    const uint32_t cell = (uint32_t) cells[seq_id].tail;
    const uint32_t r    = rs_idx[seq_id];
    const uint32_t s0   = r > 0 ? r : fast_s_plane[cell];

    std::vector<ggml_tensor *> t;
    std::vector<size_t>        dst_off, src_off, bytes;
    auto add = [&](ggml_tensor * x, uint32_t plane) {
        if (x != nullptr && plane != n_rs_seq) {
            t.push_back(x);
            dst_off.push_back((size_t) (n_rs_seq * size + cell) * x->nb[1]);
            src_off.push_back((size_t) (plane    * size + cell) * x->nb[1]);
            bytes.push_back(x->nb[1]);
        }
    };
    for (size_t il = 0; il < s_l.size(); ++il) {
        add(s_l[il], s0);
        add(r_l[il], r);
        add(p_l[il], r);
    }
    if (t.empty()) {
        return true;
    }
    if (fast_ssm_verify) { // all rows in one launch
        ggml_backend_dev_t dev = ggml_backend_get_device(fast_cuda_be);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        using copies_fn_t = bool (*)(
                ggml_backend_t, ggml_tensor * const *, const size_t *, const size_t *, ggml_tensor * const *,
                const size_t *, const size_t *, const size_t *, const uint32_t *, int);
        auto copies_fn = reg ? (copies_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_q4_gdn_fast_commit_copies") : nullptr;
        const std::vector<uint32_t> n_rows(t.size(), 1);
        if (copies_fn != nullptr && copies_fn(fast_cuda_be, t.data(), dst_off.data(), bytes.data(), t.data(), src_off.data(), bytes.data(),
                bytes.data(), n_rows.data(), (int) t.size())) {
            return true;
        }
    }
    ggml_context_ptr vctx { ggml_init({ 2 * t.size() * ggml_tensor_overhead(), nullptr, /*.no_alloc =*/ true }) };
    if (!vctx) {
        return false;
    }
    for (size_t i = 0; i < t.size(); ++i) {
        ggml_tensor * src = ggml_view_1d(vctx.get(), t[i], t[i]->ne[0], src_off[i]);
        ggml_tensor * dst = ggml_view_1d(vctx.get(), t[i], t[i]->ne[0], dst_off[i]);
        if (ggml_backend_view_init(src) != GGML_STATUS_SUCCESS || ggml_backend_view_init(dst) != GGML_STATUS_SUCCESS) {
            return false;
        }
        ggml_backend_tensor_copy_async(fast_cuda_be, fast_cuda_be, src, dst);
    }
    return true;
}

uint32_t llama_memory_recurrent::state_back_max(llama_seq_id seq_id) const {
    // the layouts with one plane rebuild an older state instead of keeping it
    if (n_rs_seq == 0 || gdp_tapefold || conv_span || hydra_active) {
        return 0;
    }
    if (gdn_replay) {
        // the reader rebuilds the older state from the checkpoint and the ring: the bits of the state itself only in F32
        for (const ggml_tensor * t : s_l) {
            if (t != nullptr && t->type != GGML_TYPE_F32) {
                return 0;
            }
        }
    }
    if (seq_id < 0) {
        return n_rs_seq;
    }
    if ((size_t) seq_id >= rs_valid.size() || (fast_ssm_verify && (size_t) seq_id < fast_verify.size() && fast_verify[seq_id].active)) {
        return 0;
    }
    uint32_t n_cells = 0;
    for (const auto & cell : cells) {
        if (cell.has_seq_id(seq_id)) {
            n_cells++;
            if (cell.seq_id.size() != 1) {
                return 0;
            }
        }
    }
    if (n_cells != 1) {
        return 0;
    }
    if (gdn_replay) {
        return std::min(rs_valid[seq_id], ckpt_span[seq_id] - std::min(ckpt_span[seq_id], replay_len[seq_id])); // as in seq_rm
    }
    return rs_idx[seq_id] < n_rs_seq ? std::min(rs_valid[seq_id], n_rs_seq - rs_idx[seq_id]) : 0;
}

void llama_memory_recurrent::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    const uint32_t back = flags >> 24; // [CKPTBACK]
    if (back > 0 && (seq_id < 0 || back > state_back_max(seq_id))) {
        throw std::runtime_error("the recurrent memory does not hold the state that many tokens ago");
    }
    if (hydra_active && seq_id < 0) {
        throw std::runtime_error("LLAMA_TSPLIT_HYDRA: whole-context recurrent state_write (seq_id == -1) is not supported; save per sequence");
    }
    llama_hydra_read_dev_guard hydra_read_guard(hydra_active ? seq_id : -1);

    if (fast_ssm_verify) {
        if (!const_cast<llama_memory_recurrent *>(this)->flush_fast_verify(/*commit_conv=*/false, /*sync=*/true, seq_id)) {
            GGML_ABORT("failed to flush fast recurrent rollback state before state_write");
        }
    }
    if (gdp_tapefold) {
        if (!const_cast<llama_memory_recurrent *>(this)->flush_gdp_tapefold(seq_id, /*sync=*/true)) {
            GGML_ABORT("failed to flush gdp_tapefold state before state_write");
        }
    }

    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges; // ranges, from inclusive, to exclusive
    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges_data; // logical source row ranges
    // gdn_replay: the s plane is not widened, so its rows are addressed without the rollback group
    // that cell_ranges_data may carry for the r (conv) plane; cell_spans holds, per written cell,
    // how many ring slots after the checkpoint make up the logical state.
    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges_data_s;
    std::vector<uint32_t> cell_spans;
    std::vector<uint32_t> cell_conv_off;
    std::vector<uint32_t> cell_conv_valid;
    uint32_t cell_count = 0;

    // Count the number of cells with the specified seq_id
    // Find all the ranges of cells with this seq id (or all, when -1)
    uint32_t cell_range_begin = size;
    for (uint32_t i = 0; i < size; ++i) {
        const auto & cell = cells[i];
        // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
        if ((seq_id == -1 && !cell.is_empty()) || cell.has_seq_id(seq_id)) {
            ++cell_count;
            uint32_t rs_idx_cur = 0;
            uint32_t span_cur   = 0;
            uint32_t off_cur    = 0;
            uint32_t valid_cur  = 0;
            // gdn_replay: s_l of this cell already holds the logical state (no rollback pending,
            // not stale), so a reader can resume from it instead of rebuilding s_ckpt + ring --
            // with a 16-bit state the rebuild rounds a second time and is not bit-exact
            bool     s_exact    = true;

            if (n_rs_seq != 0) {
                if (conv_span) {
                    if (seq_id != -1) {
                        GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < rs_off.size());
                        off_cur   = rs_off[seq_id];
                        valid_cur = rs_valid[seq_id];
                    } else {
                        bool has_off = false;
                        for (const llama_seq_id cell_seq_id : cell.seq_id) {
                            GGML_ASSERT(cell_seq_id >= 0 && (size_t) cell_seq_id < rs_off.size());
                            const uint32_t seq_off   = rs_off[cell_seq_id];
                            const uint32_t seq_valid = rs_valid[cell_seq_id];
                            if (!has_off) {
                                off_cur   = seq_off;
                                valid_cur = seq_valid;
                                has_off   = true;
                            } else if (off_cur != seq_off) {
                                GGML_ABORT("cannot write shared recurrent state with different conv_span offsets");
                            } else {
                                valid_cur = std::min(valid_cur, seq_valid);
                            }
                        }
                    }
                    cell_conv_off.push_back(off_cur);
                    cell_conv_valid.push_back(valid_cur);
                } else {
                    // under gdn_replay a pending rollback lives in replay_len, and the logical conv
                    // window is the group build_conv_state would select: replay_len, not rs_idx (0).
                    const auto & group_of = gdn_replay ? replay_len : rs_idx;
                    if (seq_id != -1) {
                        GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < group_of.size());
                        rs_idx_cur = group_of[seq_id] + back;
                        if (gdn_replay) {
                            span_cur = ckpt_span[seq_id] - std::min(ckpt_span[seq_id], replay_len[seq_id] + back);
                            s_exact  = replay_len[seq_id] + back == 0 && !s_stale[seq_id] && !gdn_replay_one;
                        }
                    } else {
                        bool has_rs_idx = false;
                        for (const llama_seq_id cell_seq_id : cell.seq_id) {
                            GGML_ASSERT(cell_seq_id >= 0 && (size_t) cell_seq_id < group_of.size());

                            const uint32_t seq_rs_idx = group_of[cell_seq_id];
                            const uint32_t seq_span   = gdn_replay ? ckpt_span[cell_seq_id] - std::min(ckpt_span[cell_seq_id], replay_len[cell_seq_id]) : 0;
                            s_exact = s_exact && gdn_replay && replay_len[cell_seq_id] == 0 && !s_stale[cell_seq_id] && !gdn_replay_one;
                            if (!has_rs_idx) {
                                rs_idx_cur = seq_rs_idx;
                                span_cur   = seq_span;
                                has_rs_idx = true;
                            } else if (rs_idx_cur != seq_rs_idx || span_cur != seq_span) {
                                GGML_ABORT("cannot write shared recurrent state with different rollback indices");
                            }
                        }
                    }
                }
            }

            const uint32_t cell_src = cell.src >= 0 ? cell.src : (int32_t) i;
            // [TAG_RECURRENT_ROLLBACK_RING] the logical group rs_idx_cur sits at plane
            // (base + rs_idx_cur) mod K in ring mode; conv_span and gdp_tapefold have only plane 0.
            const uint32_t plane_cur = (conv_span || gdp_tapefold) ? 0 : (rs_ring ? (rs_base[cell_src] + rs_idx_cur) % (n_rs_seq + 1) : rs_idx_cur);
            const uint32_t cell_id   = plane_cur * size + cell_src;
            if (cell_ranges_data.empty() || cell_ranges_data.back().second != cell_id) {
                cell_ranges_data.emplace_back(cell_id, cell_id + 1);
            } else {
                cell_ranges_data.back().second++;
            }
            uint32_t cell_id_s = cell_id;
            if (gdn_replay) {
                cell_id_s = cell_src;
            } else if (fast_ssm_verify) {
                bool fv_active_cell = false;
                if (seq_id >= 0) {
                    fv_active_cell = (size_t) seq_id < fast_verify.size() && fast_verify[seq_id].active;
                } else {
                    for (const llama_seq_id cell_seq_id : cell.seq_id) {
                        if (cell_seq_id >= 0 && (size_t) cell_seq_id < fast_verify.size() &&
                                fast_verify[cell_seq_id].active) {
                            fv_active_cell = true;
                            break;
                        }
                    }
                }
                const uint32_t plane_s = (fv_active_cell || rs_idx_cur == 0)
                    ? (uint32_t) fast_s_plane[cell_src]
                    : rs_idx_cur;
                cell_id_s = plane_s * size + cell_src;
            }
            if (cell_ranges_data_s.empty() || cell_ranges_data_s.back().second != cell_id_s) {
                cell_ranges_data_s.emplace_back(cell_id_s, cell_id_s + 1);
            } else {
                cell_ranges_data_s.back().second++;
            }
            cell_spans.push_back(span_cur | (gdn_replay && s_exact ? REPLAY_SPAN_S_EXACT : 0u));

            if (cell_range_begin == size) {
                cell_range_begin = i;
            }
        } else {
            if (cell_range_begin != size) {
                cell_ranges.emplace_back(cell_range_begin, i);
                cell_range_begin = size;
            }
        }
    }
    if (cell_range_begin != size) {
        cell_ranges.emplace_back(cell_range_begin, size);
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) && cell_ranges.size() > 1) {
        GGML_ABORT("cannot save/load multiple ranges of cells to/from device memory\n");
    }

    // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
    uint32_t cell_count_check = 0;
    for (const auto & range : cell_ranges) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    cell_count_check = 0;
    for (const auto & range : cell_ranges_data) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    io.write(&cell_count, sizeof(cell_count));

    state_write_meta(io, cell_ranges, seq_id, back);
    state_write_data(io, cell_ranges_data, cell_ranges_data_s);
    if (gdn_replay) {
        state_write_replay(io, cell_ranges_data_s, cell_spans);
    }
    if (conv_span) {
        state_write_conv_span(io, cell_conv_off, cell_conv_valid);
    }
}

void llama_memory_recurrent::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(flags);

    uint32_t cell_count;
    io.read(&cell_count, sizeof(cell_count));

    bool res       = true;
    bool meta_read = false;
    uint32_t cell_head = head;

    try {
        // save the head of the restored cells - could be needed to clear the state
        // the head is valid only when state_read_meta() succeeded
        meta_read = state_read_meta(io, cell_count, seq_id);
        cell_head = head;

        res = res && meta_read;
        res = res && state_read_data(io, cell_count);
        if (gdn_replay) {
            res = res && state_read_replay(io, cell_count);
        }
        if (conv_span) {
            res = res && state_read_conv_span(io, cell_count);
        }
    } catch (...) {
        res = false;
    }

    if (!res) {
        state_clear(seq_id, cell_head, meta_read ? cell_count : 0);
        throw std::runtime_error("failed to restore kv cache");
    }

    if (seq_id == -1) {
        tree1.clear();
    } else {
        tree1.erase(seq_id);
    }

    if (n_rs_seq != 0) {
        // RB1b: state_write serialises only the authoritative plane, not the (1 + n_rs_seq)
        // snapshot widening or the gdn_replay ingredient ring, so after a restore those planes
        // hold whatever the buffer happened to contain. Resetting rs_idx alone was not enough --
        // it stops the *pending* rollback but not a later seq_rm from selecting a plane that was
        // never written in this session. Declaring zero valid snapshots is the honest state:
        // rollback becomes unavailable until the sequence has decoded enough tokens to refill the
        // ring. Serialising the full plane is the follow-up that removes that restriction.
        // Under gdn_replay the checkpoint, the ring and each cell's span DID travel with the blob
        // (state_read_replay set ckpt_span/s_stale per seq), so the next decode rebuilds the
        // logical state exactly; rs_valid still starts at 0 because the conv snapshot groups
        // behind the restored window were not serialised.
        // Under conv_span the full wide span row plus per-cell (rs_off, rs_valid) traveled with
        // the blob and were restored by state_read_conv_span above.
        if (seq_id == -1) {
            std::fill(rs_idx.begin(), rs_idx.end(), 0);
            std::fill(replay_len.begin(), replay_len.end(), 0);
            if (!conv_span) {
                std::fill(rs_valid.begin(), rs_valid.end(), 0);
            }
        } else {
            set_rs_idx(seq_id, 0);
            if ((size_t) seq_id < rs_valid.size()) {
                if (!conv_span) {
                    rs_valid[seq_id] = 0;
                }
                replay_len[seq_id] = 0;
            }
        }
        // [TAG_RECURRENT_ROLLBACK_RING] state_read_data lands the authoritative plane at plane 0
        // of cells [head, head + cell_count)
        for (uint32_t i = 0; i < cell_count && head + i < rs_base.size(); ++i) {
            rs_base[head + i] = 0;
        }
        if (seq_id == -1) {
            std::fill(fast_verify.begin(), fast_verify.end(), fast_verify_state{});
            std::fill(gdp_tf.begin(), gdp_tf.end(), gdp_tapefold_state{});
        } else if ((size_t) seq_id < fast_verify.size()) {
            fast_verify[seq_id] = {};
            if ((size_t) seq_id < gdp_tf.size()) {
                gdp_tf[seq_id] = {};
            }
        }
        for (uint32_t i = 0; i < cell_count && head + i < fast_s_plane.size(); ++i) {
            fast_s_plane[head + i] = 0;
        }
    }
}

bool llama_memory_recurrent::state_read_replay(llama_io_read_i & io, uint32_t cell_count) {
    uint32_t marker;
    uint32_t n_rs_seq_ref;
    io.read(&marker,       sizeof(marker));
    io.read(&n_rs_seq_ref, sizeof(n_rs_seq_ref));
    const bool has_exact_bit = marker == 0x52504C32; // 'RPL2'
    const bool one           = marker == 0x52504C33; // 'RPL3': written with one state per cell
    if (one && !gdn_replay_one) {
        LLAMA_LOG_ERROR("%s: state blob holds one recurrent state per sequence (LLAMA_GDN_REPLAY_ONE), this context keeps two\n", __func__);
        return false;
    }
    if (marker != 0x52504C59 && !has_exact_bit && !one) {
        LLAMA_LOG_ERROR("%s: state blob has no gdn_replay section (written without --gdn-replay?)\n", __func__);
        return false;
    }
    if (n_rs_seq_ref != n_rs_seq) {
        LLAMA_LOG_ERROR("%s: mismatched n_rs_seq (%u != %u)\n", __func__, n_rs_seq_ref, n_rs_seq);
        return false;
    }

    // the cells were placed at [head, head + cell_count) by state_read_meta
    for (uint32_t i = 0; i < cell_count; ++i) {
        uint32_t span;
        io.read(&span, sizeof(span));
        const bool s_exact = has_exact_bit && (span & REPLAY_SPAN_S_EXACT);
        if (has_exact_bit) {
            span &= ~REPLAY_SPAN_S_EXACT;
        }
        if (span > n_rs_seq) {
            LLAMA_LOG_ERROR("%s: invalid checkpoint span %u > n_rs_seq %u\n", __func__, span, n_rs_seq);
            return false;
        }
        for (const llama_seq_id seq : cells[head + i].seq_id) {
            if (seq >= 0 && (size_t) seq < ckpt_span.size()) {
                ckpt_span[seq]  = span;
                replay_len[seq] = 0;
                // s_l now holds the state the writer had. Unless the writer flagged it as the
                // logical state (no rollback pending), the logical state is s_ckpt + ring[0, span)
                // and must be rebuilt on the next decode. Resuming from an exact s_l keeps a
                // 16-bit state bit-identical to the uninterrupted sequence.
                s_stale[seq]    = s_exact ? 0 : 1;
            }
        }
    }

    const uint32_t n_layer = hparams.n_layer();
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_ckpt_l[il] == nullptr) continue;

        uint64_t ckpt_size_row_ref;
        uint64_t ingr_size_row_ref;
        io.read(&ckpt_size_row_ref, sizeof(ckpt_size_row_ref));
        io.read(&ingr_size_row_ref, sizeof(ingr_size_row_ref));
        const size_t ckpt_size_row = one ? 0 : ggml_row_size(s_ckpt_l[il]->type, hparams.n_embd_s(il));
        const size_t ingr_size_row = ggml_row_size(ingr_l[il]->type, (int64_t) hparams.n_embd_s_ingredient(il) * n_rs_seq);
        if (ckpt_size_row != ckpt_size_row_ref || ingr_size_row != ingr_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched replay row sizes (layer %d)\n", __func__, il);
            return false;
        }
        if (cell_count) {
            if (!one) { // with gdn_replay_one this lands on the s_l rows read before: the checkpoint replaces them
                io.read_tensor(s_ckpt_l[il], head * ckpt_size_row, cell_count * ckpt_size_row);
            }
            io.read_tensor(ingr_l[il],   head * ingr_size_row, cell_count * ingr_size_row);
        }
    }

    return true;
}

void llama_memory_recurrent::state_write_conv_span(
        llama_io_write_i & io,
        const std::vector<uint32_t> & cell_offs,
        const std::vector<uint32_t> & cell_valid) const {
    const uint32_t marker = 0x4353504Eu; // 'CSPN'
    io.write(&marker,         sizeof(marker));
    io.write(&conv_span_cols, sizeof(conv_span_cols));
    GGML_ASSERT(cell_offs.size() == cell_valid.size());
    for (size_t i = 0; i < cell_offs.size(); ++i) {
        io.write(&cell_offs[i],  sizeof(cell_offs[i]));
        io.write(&cell_valid[i], sizeof(cell_valid[i]));
    }
}

bool llama_memory_recurrent::state_read_conv_span(llama_io_read_i & io, uint32_t cell_count) {
    uint32_t marker        = 0;
    uint32_t span_cols_ref = 0;
    io.read(&marker,        sizeof(marker));
    io.read(&span_cols_ref, sizeof(span_cols_ref));
    if (marker != 0x4353504Eu) {
        LLAMA_LOG_ERROR("%s: state blob has no conv_span section (written without LLAMA_INKLING2_CONV_SPAN=1?)\n", __func__);
        return false;
    }
    if (span_cols_ref != conv_span_cols) {
        LLAMA_LOG_ERROR("%s: mismatched conv_span_cols (%u != %u)\n", __func__, span_cols_ref, conv_span_cols);
        return false;
    }
    for (uint32_t i = 0; i < cell_count; ++i) {
        uint32_t off = 0;
        uint32_t val = 0;
        io.read(&off, sizeof(off));
        io.read(&val, sizeof(val));
        if (off > n_rs_seq || val > off) {
            LLAMA_LOG_ERROR("%s: invalid conv_span metadata (off=%u, valid=%u, n_rs_seq=%u)\n", __func__, off, val, n_rs_seq);
            return false;
        }
        for (const llama_seq_id seq : cells[head + i].seq_id) {
            if (seq >= 0 && (size_t) seq < rs_off.size()) {
                rs_off[seq] = off;
            }
            if (seq >= 0 && (size_t) seq < rs_valid.size()) {
                rs_valid[seq] = val;
            }
        }
    }
    return true;
}

void llama_memory_recurrent::state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id, uint32_t back) const {
    for (const auto & range : cell_ranges) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const auto & cell = cells[i];
            const llama_pos pos      = cell.pos - (llama_pos) back;
            const uint32_t  n_seq_id = seq_id == -1 ? cell.seq_id.size() : 0;

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id) {
                for (auto seq_id : cell.seq_id) {
                    io.write(&seq_id, sizeof(seq_id));
                }
            }
        }
    }
}

void llama_memory_recurrent::state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges_s) const {
    const uint32_t s_trans = 0;
    const uint32_t n_layer = hparams.n_layer();

    io.write(&s_trans, sizeof(s_trans));
    io.write(&n_layer, sizeof(n_layer));

    // Iterate and write all the R tensors first, each row is a cell
    // Get whole range at a time
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
        if (r_l[il] == nullptr) continue;

        // Write R tensor type
        const int32_t r_type_i = (int32_t)r_l[il]->type;
        io.write(&r_type_i, sizeof(r_type_i));

        // Write row size of R tensor
        const uint64_t r_size_row = conv_span
            ? ggml_row_size(r_l[il]->type, r_l[il]->ne[0])
            : ggml_row_size(r_l[il]->type, hparams.n_embd_r(il));
        io.write(&r_size_row, sizeof(r_size_row));

        // Write each logical cell row range. With pending recurrent rollback,
        // the logical current state may live in a rollback snapshot plane.
        for (const auto & range : cell_ranges) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * r_size_row;
            io.write_tensor(r_l[il], range.first * r_size_row, buf_size);
        }

        // the PLE conv history is a second recurrent row, so it has to travel with the first
        if (p_l[il] != nullptr) {
            const uint64_t p_size_row = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
            io.write(&p_size_row, sizeof(p_size_row));

            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                io.write_tensor(p_l[il], range.first * p_size_row, range_size * p_size_row);
            }
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write row size of S tensor
            const uint64_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s(il));
            io.write(&s_size_row, sizeof(s_size_row));

            // Write each logical cell row range. With pending recurrent rollback,
            // the logical current state may live in a rollback snapshot plane (or, under
            // gdn_replay, s_l is the optimistic state and the replay section below carries the
            // checkpoint + ring the logical state is rebuilt from).
            for (const auto & range : cell_ranges_s) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * s_size_row;
                io.write_tensor(s_l[il], range.first * s_size_row, buf_size);
            }
        }
    } else {
        // When S tensor is transposed, we also need the element size and get the element ranges from each row
        const uint32_t mem_size = size;
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s(il);

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write element size
            const uint32_t s_size_el = ggml_type_size(s_l[il]->type);
            io.write(&s_size_el, sizeof(s_size_el));

            // Write GQA embedding size
            io.write(&n_embd_s, sizeof(n_embd_s));

            // For each row, we get the element values of each logical cell
            for (uint32_t j = 0; j < n_embd_s; ++j) {
                for (const auto & range : cell_ranges_s) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * mem_size) * s_size_el;
                    const size_t buf_size = range_size * s_size_el;
                    io.write_tensor(s_l[il], src_offset, buf_size);
                }
            }
        }
    }
}

void llama_memory_recurrent::state_write_replay(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges_s, const std::vector<uint32_t> & cell_spans) const {
    // section header: a marker so a non-replay reader fails on a size mismatch rather than
    // misparsing, the ring capacity, then the per-cell span of the logical state behind the
    // checkpoint (s_ckpt + ring[0, span) == the state the blob represents).
    // 'RPL2': the span's top bit (REPLAY_SPAN_S_EXACT) says the s_l row is the logical state.
    // 'RPLY' (older writers) had no such bit, so its reader always rebuilt.
    // 'RPL3' ([GDNONE]): the s_l rows are the checkpoint, so its rows are not written again (row size 0 here).
    const uint32_t marker = gdn_replay_one ? 0x52504C33 : 0x52504C32; // 'RPL3' : 'RPL2'
    io.write(&marker,   sizeof(marker));
    io.write(&n_rs_seq, sizeof(n_rs_seq));
    for (const uint32_t span : cell_spans) {
        io.write(&span, sizeof(span));
    }

    const uint32_t n_layer = hparams.n_layer();
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_ckpt_l[il] == nullptr) continue;

        const uint64_t ckpt_size_row = gdn_replay_one ? 0 : ggml_row_size(s_ckpt_l[il]->type, hparams.n_embd_s(il));
        const uint64_t ingr_size_row = ggml_row_size(ingr_l[il]->type, (int64_t) hparams.n_embd_s_ingredient(il) * n_rs_seq);
        io.write(&ckpt_size_row, sizeof(ckpt_size_row));
        io.write(&ingr_size_row, sizeof(ingr_size_row));

        for (const auto & range : cell_ranges_s) {
            if (gdn_replay_one) {
                break;
            }
            const size_t range_size = range.second - range.first;
            io.write_tensor(s_ckpt_l[il], range.first * ckpt_size_row, range_size * ckpt_size_row);
        }
        for (const auto & range : cell_ranges_s) {
            const size_t range_size = range.second - range.first;
            io.write_tensor(ingr_l[il], range.first * ingr_size_row, range_size * ingr_size_row);
        }
    }
}

bool llama_memory_recurrent::state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id) {
    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        if (cell_count == 0) {
            return true;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 0) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            ubatch.pos[i] = pos;
        }
        ubatch.n_seq_id[0] = 1;
        ubatch.seq_id[0] = &dest_seq_id;

        if (!find_slot(ubatch)) {
            LLAMA_LOG_ERROR("%s: failed to find available cells in kv cache\n", __func__);
            return false;
        }

        // DEBUG CHECK: kv.head should be our first cell, kv.head + cell_count - 1 should be our last cell (verify seq_id and pos values)
        // Assume that this is one contiguous block of cells
        GGML_ASSERT(head + cell_count <= size);
        GGML_ASSERT(cells[head].pos == ubatch.pos[0]);
        GGML_ASSERT(cells[head + cell_count - 1].pos == ubatch.pos[cell_count - 1]);
        GGML_ASSERT(cells[head].has_seq_id(dest_seq_id));
        GGML_ASSERT(cells[head + cell_count - 1].has_seq_id(dest_seq_id));
    } else {
        // whole KV cache restore

        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        clear(true);

        for (uint32_t i = 0; i < cell_count; ++i) {
            auto & cell = cells[i];

            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cell.pos = pos;

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= this->n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, this->n_seq_max);
                    return false;
                }

                cell.seq_id.insert(seq_id);

                int32_t & tail = cells[seq_id].tail;
                if (tail != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tail);
                    return false;
                }
                tail = i;
            }
        }

        head = 0;
        used = cell_count;
    }

    for (uint32_t i = 0; i < cell_count; ++i) {
        uint32_t cell_id = head + i;
        // make sure the recurrent states will keep their restored state
        cells[cell_id].src = cell_id;
    }

    if (dest_seq_id == -1 && cell_count > 0 && !lazy_sync_cells(/*include_ubatch=*/false, /*allow_unmap=*/false, cell_count)) {
        LLAMA_LOG_ERROR("%s: [SLOTLAZY] out of VRAM mapping restored recurrent state cells\n", __func__);
        return false;
    }

    return true;
}

bool llama_memory_recurrent::state_read_data(llama_io_read_i & io, uint32_t cell_count) {
    uint32_t s_trans;
    uint32_t n_layer;
    io.read(&s_trans, sizeof(s_trans));
    io.read(&n_layer, sizeof(n_layer));

    if (n_layer != hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, hparams.n_layer());
        return false;
    }
    if (cell_count > size) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, size);
        return false;
    }
    if (false != (bool) s_trans) {
        LLAMA_LOG_ERROR("%s: incompatible s transposition\n", __func__);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers
        if (r_l[il] == nullptr) continue;

        // Read type of key
        int32_t r_type_i_ref;
        io.read(&r_type_i_ref, sizeof(r_type_i_ref));
        const int32_t r_type_i = (int32_t) r_l[il]->type;
        if (r_type_i != r_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r type (%d != %d, layer %d)\n", __func__, r_type_i, r_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t r_size_row_ref;
        io.read(&r_size_row_ref, sizeof(r_size_row_ref));
        const size_t r_size_row = conv_span
            ? ggml_row_size(r_l[il]->type, r_l[il]->ne[0])
            : ggml_row_size(r_l[il]->type, hparams.n_embd_r(il));
        if (r_size_row != r_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r row size (%zu != %zu, layer %d)\n", __func__, r_size_row, (size_t) r_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            // Read and set the keys for the whole cell range
            io.read_tensor(r_l[il], head * r_size_row, cell_count * r_size_row);
        }

        if (p_l[il] != nullptr) {
            uint64_t p_size_row_ref;
            io.read(&p_size_row_ref, sizeof(p_size_row_ref));
            const size_t p_size_row = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
            if (p_size_row != p_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched ple row size (%zu != %zu, layer %d)\n", __func__, p_size_row, (size_t) p_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                io.read_tensor(p_l[il], head * p_size_row, cell_count * p_size_row);
            }
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;

            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t s_size_row_ref;
            io.read(&s_size_row_ref, sizeof(s_size_row_ref));
            const size_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s(il));
            if (s_size_row != s_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s row size (%zu != %zu, layer %d)\n", __func__, s_size_row, (size_t) s_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                // Read and set the values for the whole cell range
                io.read_tensor(s_l[il], head * s_size_row, cell_count * s_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s(il);

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t s_size_el_ref;
            io.read(&s_size_el_ref, sizeof(s_size_el_ref));
            const size_t s_size_el = ggml_type_size(s_l[il]->type);
            if (s_size_el != s_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s element size (%zu != %zu, layer %d)\n", __func__, s_size_el, (size_t) s_size_el_ref, il);
                return false;
            }

            // Read state embedding size
            uint32_t n_embd_s_ref;
            io.read(&n_embd_s_ref, sizeof(n_embd_s_ref));
            if (n_embd_s != n_embd_s_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s embedding size (%u != %u, layer %d)\n", __func__, n_embd_s, n_embd_s_ref, il);
                return false;
            }

            if (cell_count) {
                // For each row in the transposed matrix, read the values for the whole cell range
                for (uint32_t j = 0; j < n_embd_s; ++j) {
                    const size_t dst_offset = (head + j * size) * s_size_el;
                    io.read_tensor(s_l[il], dst_offset, cell_count * s_size_el);
                }
            }
        }
    }

    return true;
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
// the transposed s layout is not handled - state_read_data() rejects it before any write
void llama_memory_recurrent::state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count) {
    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    if (cell_count == 0) {
        return;
    }

    auto lazy_owns = [&](const ggml_tensor * t) -> bool {
        if (t == nullptr || t->buffer == nullptr || lazy_bufs.empty()) {
            return false;
        }
        for (const auto & lb : lazy_bufs) {
            if (lb.buf == t->buffer) {
                return true;
            }
        }
        return false;
    };

    auto clear_rows = [&](ggml_tensor * t, size_t row_bytes) {
        if (!lazy_owns(t)) {
            llama_clear_tensor_data(t, cell_head * row_bytes, cell_count * row_bytes);
            return;
        }
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t c = cell_head + i;
            if (c < lazy_mapped.size() && lazy_mapped[c]) {
                llama_clear_tensor_data(t, (size_t) c * row_bytes, row_bytes);
            }
        }
    };

    const uint32_t n_layer = hparams.n_layer();

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (r_l[il] != nullptr) {
            const size_t r_size_row = conv_span
                ? ggml_row_size(r_l[il]->type, r_l[il]->ne[0])
                : ggml_row_size(r_l[il]->type, hparams.n_embd_r(il));
            clear_rows(r_l[il], r_size_row);
        }

        if (s_l[il] != nullptr) {
            const size_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s(il));
            clear_rows(s_l[il], s_size_row);
        }

        if (p_l[il] != nullptr) {
            const size_t p_size_row = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
            clear_rows(p_l[il], p_size_row);
        }
    }
}

//
// llama_memory_recurrent_context
//

llama_memory_recurrent_context::llama_memory_recurrent_context(llama_memory_status status) : status(status) {}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), is_full(true) {
}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), ubatches(std::move(ubatches)) {}

llama_memory_recurrent_context::~llama_memory_recurrent_context() = default;

bool llama_memory_recurrent_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_recurrent_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is an update
    if (ubatches.empty()) {
        // recurrent cache never performs updates
        assert(status == LLAMA_MEMORY_STATUS_NO_UPDATE);

        return true;
    }

    return mem->find_slot(ubatches[i_next]);
}

bool llama_memory_recurrent_context::b1_supported() const {
    // the shift rollback layout (n_rs_seq > 0, used by MTP drafting) replays like the plain one: every layer range
    // writes the same snapshot planes for each ubatch, and the views carry the pending rollback group (rs_idx). The
    // gdn_replay bookkeeping (replay_len, ckpt_span, s_stale) is consumed while the inputs are set, so each view
    // carries the values its ubatch sees in the normal order (b1_save). The ring layout changes rs_base while the
    // inputs are set, so it stays off.
    const bool allow_gdp_tf_b1 = mem->gdp_tapefold && llama_b1::nano_prefill_enabled();
    if (status != LLAMA_MEMORY_STATUS_SUCCESS || is_full || ubatches.empty() ||
            mem->rs_ring || (mem->gdp_tapefold && !allow_gdp_tf_b1) || mem->tree1seq_armed_cols() != 0) {
        return false;
    }
    if (mem->fast_ssm_verify) {
        for (const auto & ub : ubatches) {
            if (mem->is_fast_verify_ubatch(ub)) {
                return false;
            }
        }
    }
    return true;
}

void llama_memory_recurrent_context::b1_save() {
    if (b1_views.size() <= i_next) {
        b1_views.resize(i_next + 1);
    }
    auto & v = b1_views[i_next];
    v.head  = mem->head;
    v.n     = mem->n;
    v.used  = mem->used;
    v.rs_z  = mem->rs_z;
    v.cells = mem->cells;
    // s_copy() reads a sequence's pending rollback group in the first ubatch that uses its cell and clears it, so in
    // the normal order ubatch 0 reads the pending group and later ubatches read group 0. Every layer range sets the
    // inputs of every ubatch again, so each view keeps the rs_idx its ubatch sees in the normal order.
    if (i_next == 0) {
        v.rs_idx = mem->rs_idx;
    } else {
        const auto & p = b1_views[i_next - 1];
        v.rs_idx = p.rs_idx;
        for (uint32_t i = 0; i < p.n; ++i) {
            const auto & cell = p.cells[p.head + i];
            if (!cell.seq_id.empty()) {
                const llama_seq_id seq = *cell.seq_id.begin();
                if (seq >= 0 && (size_t) seq < v.rs_idx.size()) {
                    v.rs_idx[seq] = 0;
                }
            }
        }
    }
    if (mem->gdp_tapefold) {
        // Layer-major prefill runs the committed 1-plane ggml_gdp_net path for every ubatch (including any <= 8-token
        // tail ubatch). Flush any prior decode tape on ubatch 0 and keep rs_valid/gdp_tf cleared so decode tapefold
        // resumes cleanly from the committed 1-plane state once prefill ends.
        if (i_next == 0) {
            (void) mem->flush_gdp_tapefold(-1, /*sync=*/false);
        }
        const auto & ub = ubatches[i_next];
        for (uint32_t i = 0; i < ub.n_seqs_unq; ++i) {
            const llama_seq_id seq = ub.seq_id_unq[i];
            if (seq >= 0 && (size_t) seq < mem->gdp_tf.size()) {
                mem->gdp_tf[seq] = {};
            }
            if (seq >= 0 && (size_t) seq < mem->rs_valid.size()) {
                mem->rs_valid[seq] = 0;
            }
        }
    }
    if (mem->fast_ssm_verify) {
        if (i_next == 0) {
            v.fast_s_plane = mem->fast_s_plane;
            v.fast_verify  = mem->fast_verify;
        } else {
            const auto & p = b1_views[i_next - 1];
            v.fast_s_plane = p.fast_s_plane;
            v.fast_verify  = p.fast_verify;
            for (uint32_t i = 0; i < p.n; ++i) {
                const uint32_t c = p.head + i;
                if (c < v.fast_s_plane.size()) {
                    v.fast_s_plane[c] = 0;
                }
                for (const llama_seq_id seq : p.cells[c].seq_id) {
                    if (seq >= 0 && (size_t) seq < v.fast_verify.size()) {
                        v.fast_verify[seq] = {};
                    }
                }
            }
        }
    }
    if (mem->conv_span) {
        if (i_next == 0) {
            v.rs_off = mem->rs_off;
        } else {
            const auto & p  = b1_views[i_next - 1];
            const auto & ub = ubatches[i_next - 1];
            v.rs_off = p.rs_off;
            const uint32_t next_off = llama_memory_recurrent::conv_span_offset_after_ubatch(ub.n_seq_tokens, mem->n_rs_seq);
            for (uint32_t s = 0; s < ub.n_seqs; ++s) {
                for (const llama_seq_id seq : p.cells[p.head + s].seq_id) {
                    if (seq >= 0 && (size_t) seq < v.rs_off.size()) {
                        v.rs_off[seq] = next_off;
                    }
                }
            }
        }
    }
    // gdn_replay: the apply loop sets no inputs, so the memory still holds the values ubatch 0 sees; a later
    // ubatch sees them after consume_replay() of the one before it (same update as replay_split::advance)
    if (mem->gdn_replay) {
        if (i_next == 0) {
            v.replay_len = mem->replay_len;
            v.ckpt_span  = mem->ckpt_span;
            v.s_stale    = mem->s_stale;
        } else {
            const auto & p  = b1_views[i_next - 1];
            const auto & ub = ubatches[i_next - 1];
            v.replay_len = p.replay_len;
            v.ckpt_span  = p.ckpt_span;
            v.s_stale    = p.s_stale;
            uint32_t r = 0, span = 0;
            for (uint32_t i = 0; i < ub.n_seqs_unq; ++i) {
                const llama_seq_id seq = ub.seq_id_unq[i];
                if (seq >= 0 && (size_t) seq < v.replay_len.size()) {
                    r    = std::max(r,    p.replay_len[seq]);
                    span = std::max(span, p.ckpt_span[seq]);
                }
            }
            const uint32_t n_seq_tokens = ub.n_seqs > 0 ? ub.n_tokens / ub.n_seqs : 0;
            const uint32_t span_new     = llama_memory_recurrent::replay_span_new(span, r, n_seq_tokens, mem->n_rs_seq, mem->gdn_replay_one);
            for (uint32_t i = 0; i < ub.n_seqs_unq; ++i) {
                const llama_seq_id seq = ub.seq_id_unq[i];
                if (seq >= 0 && (size_t) seq < v.replay_len.size()) {
                    v.replay_len[seq] = 0;
                    v.ckpt_span[seq]  = span_new;
                    v.s_stale[seq]    = 0;
                }
            }
        }
    }
}

void llama_memory_recurrent_context::b1_undo_mark() {
    b1_pre        = {};
    b1_pre.head   = mem->head;
    b1_pre.n      = mem->n;
    b1_pre.used   = mem->used;
    b1_pre.rs_z   = mem->rs_z;
    b1_pre.cells  = mem->cells;
    b1_pre.rs_idx = mem->rs_idx;
    if (mem->conv_span) {
        b1_pre.rs_off = mem->rs_off;
    }
    if (mem->gdn_replay) {
        b1_pre.replay_len = mem->replay_len;
        b1_pre.ckpt_span  = mem->ckpt_span;
        b1_pre.s_stale    = mem->s_stale;
    }
    if (mem->fast_ssm_verify) {
        b1_pre.fast_s_plane = mem->fast_s_plane;
        b1_pre.fast_verify  = mem->fast_verify;
    }
    b1_pre_on = true;
}

void llama_memory_recurrent_context::b1_undo() {
    if (!b1_pre_on) {
        return;
    }
    mem->head = b1_pre.head;
    mem->n    = b1_pre.n;
    mem->used = b1_pre.used;
    mem->rs_z = b1_pre.rs_z;
    std::swap(mem->cells,  b1_pre.cells);
    std::swap(mem->rs_idx, b1_pre.rs_idx);
    if (mem->conv_span) {
        std::swap(mem->rs_off, b1_pre.rs_off);
    }
    if (mem->gdn_replay) {
        std::swap(mem->replay_len, b1_pre.replay_len);
        std::swap(mem->ckpt_span,  b1_pre.ckpt_span);
        std::swap(mem->s_stale,    b1_pre.s_stale);
    }
    if (mem->fast_ssm_verify) {
        std::swap(mem->fast_s_plane, b1_pre.fast_s_plane);
        std::swap(mem->fast_verify,  b1_pre.fast_verify);
    }
    b1_pre    = {};
    b1_pre_on = false;
    (void) mem->lazy_sync_cells(/*include_ubatch=*/mem->used > 0 && mem->n > 0, /*allow_unmap=*/true);
}

bool llama_memory_recurrent_context::b1_seek(size_t i) {
    if (i >= b1_views.size() || i >= ubatches.size()) {
        return false;
    }
    const auto & v = b1_views[i];
    mem->head  = v.head;
    mem->n     = v.n;
    mem->used  = v.used;
    mem->rs_z  = v.rs_z;
    mem->cells = v.cells;
    mem->rs_idx = v.rs_idx;
    if (mem->conv_span) {
        mem->rs_off = v.rs_off;
    }
    if (mem->gdn_replay) {
        mem->replay_len = v.replay_len;
        mem->ckpt_span  = v.ckpt_span;
        mem->s_stale    = v.s_stale;
    }
    if (mem->fast_ssm_verify) {
        mem->fast_s_plane = v.fast_s_plane;
        mem->fast_verify  = v.fast_verify;
    }
    if (!mem->lazy_sync_cells(/*include_ubatch=*/true, /*allow_unmap=*/false)) {
        return false;
    }
    i_next = i;
    return true;
}

llama_memory_status llama_memory_recurrent_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_recurrent_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

uint32_t llama_memory_recurrent_context::get_n_rs() const {
    return is_full ? mem->size : mem->n;
}

uint32_t llama_memory_recurrent_context::get_head() const {
    return is_full ? 0 : mem->head;
}

int32_t llama_memory_recurrent_context::get_rs_z() const {
    return is_full ? 0 : mem->rs_z;
}

bool llama_memory_recurrent_context::get_rs_in_place() const {
    static const bool on = [] {
        const char * e = getenv("LLAMA_RS_IN_PLACE");
        return e != nullptr && e[0] != '\0' ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    // rollback snapshots, zeroed states and extra states go through the gather; one sequence has its own path in the backend
    if (!on || is_full || mem->n_rs_seq != 0 || mem->rs_z >= 0 || get_ubatch().n_seqs < 2 || mem->n != get_ubatch().n_seqs) {
        return false;
    }
    for (uint32_t i = 0; i < mem->n; ++i) {
        if (mem->cells[mem->head + i].src0 != (int32_t) (mem->head + i)) {
            return false;
        }
    }
    return true;
}

bool llama_memory_recurrent_context::get_rs_own_cells() const {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_GDN_STATE_READ_OWN"); // the backend's switch: without it nothing asks for the flag
        return e != nullptr && atoi(e) != 0;
    }();
    if (!on || is_full || mem->n_rs_seq == 0 || mem->gdn_replay || get_ubatch().n_seqs < 2 || mem->n < get_ubatch().n_seqs) {
        return false;
    }
    for (uint32_t i = 0; i < get_ubatch().n_seqs; ++i) {
        if (mem->cells[mem->head + i].src0 != (int32_t) (mem->head + i)) {
            return false;
        }
    }
    return true;
}

uint32_t llama_memory_recurrent_context::get_size() const {
    return mem->size;
}

ggml_tensor * llama_memory_recurrent_context::get_r_l(int32_t il) const {
    return mem->r_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_r_all() const {
    return mem->r_all;
}

ggml_tensor * llama_memory_recurrent_context::get_s_l(int32_t il) const {
    return mem->s_l[il];
}

bool llama_memory_recurrent_context::get_gdn_replay() const {
    return mem->gdn_replay && !is_full;
}

ggml_tensor * llama_memory_recurrent_context::get_ingr_l(int32_t il) const {
    if (!mem->gdn_replay || il >= (int32_t) mem->ingr_l.size()) {
        return nullptr;
    }
    return mem->ingr_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_ckpt_l(int32_t il) const {
    if (!mem->gdn_replay || il >= (int32_t) mem->s_ckpt_l.size()) {
        return nullptr;
    }
    return mem->s_ckpt_l[il];
}

uint32_t llama_memory_recurrent_context::get_replay_len() const {
    if (!mem->gdn_replay || is_full) {
        return 0;
    }
    const llama_ubatch & ubatch = get_ubatch();
    uint32_t m = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        const llama_seq_id seq = ubatch.seq_id_unq[i];
        if (seq >= 0 && (size_t) seq < mem->replay_len.size()) {
            m = std::max(m, mem->replay_len[seq]);
        }
    }
    return m;
}

uint32_t llama_memory_recurrent_context::get_ckpt_span() const {
    if (!mem->gdn_replay || is_full) {
        return 0;
    }
    const llama_ubatch & ubatch = get_ubatch();
    uint32_t span = 0;
    llama_seq_id first = -1;
    bool     disagree = false;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        const llama_seq_id seq = ubatch.seq_id_unq[i];
        if (seq >= 0 && (size_t) seq < mem->ckpt_span.size()) {
            if (first >= 0) {
                disagree |= mem->ckpt_span[seq]  != mem->ckpt_span[first] ||
                            mem->replay_len[seq] != mem->replay_len[first] ||
                            mem->s_stale[seq]    != mem->s_stale[first];
            } else {
                first = seq;
            }
            span = std::max(span, mem->ckpt_span[seq]);
        }
    }
    // [TAG_GDN_REPLAY_LANES] a static-width lanes ubatch reads the per-lane values (lane_seq), not this maximum
    if (disagree && mem->gdn_replay_lanes &&
            llama_memory_recurrent::replay_join_width(ubatch.n_seq_tokens, mem->n_rs_seq, mem->gdn_replay_one)) {
        disagree = false;
    }
    if (disagree) {
        // init_batch keeps such lanes apart ([TAG_GDN_REPLAY_SPLIT]); reaching this is a bug
        static std::atomic<int> warned{-1};
        if (llama_log_once(warned)) {
            LLAMA_LOG_WARN("%s: gdn_replay: sequences in one ubatch have different pending replays; "
                           "the replay subtree has one shape per graph, so lanes other than the widest are wrong\n", __func__);
        }
    }
    return span;
}

bool llama_memory_recurrent_context::get_replay_one() const {
    return mem->gdn_replay_one && !is_full; // the reserve graph is the rollback-shaped one, as with get_gdn_replay()
}

bool llama_memory_recurrent_context::get_cells_moved() const {
    if (!mem->gdn_replay || is_full) {
        return mem->gdn_replay;
    }
    const uint32_t n_seqs = get_ubatch().n_seqs;
    for (uint32_t cell = mem->head; cell < mem->head + n_seqs; ++cell) {
        if (mem->cells[cell].src0 != (int32_t) cell) {
            return true;
        }
    }
    return false;
}

bool llama_memory_recurrent_context::get_s_stale() const {
    if (!mem->gdn_replay || is_full) {
        return false;
    }
    if (mem->gdn_replay_one) {
        return true;
    }
    const llama_ubatch & ubatch = get_ubatch();
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        const llama_seq_id seq = ubatch.seq_id_unq[i];
        if (seq >= 0 && (size_t) seq < mem->s_stale.size() && mem->s_stale[seq]) {
            return true;
        }
    }
    return false;
}

uint32_t llama_memory_recurrent_context::get_n_rs_seq() const {
    return mem->n_rs_seq;
}

bool llama_memory_recurrent_context::get_replay_lanes() const {
    return mem->gdn_replay_lanes && !is_full;
}

bool llama_memory_recurrent_context::get_replay_no_prefix() const {
    if (!mem->gdn_replay || is_full || !llama_memory_recurrent::fold_ahead_enabled()) {
        return false;
    }
    const llama_ubatch & ubatch = get_ubatch();
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        const llama_seq_id seq = ubatch.seq_id_unq[i];
        if (seq < 0 || (size_t) seq >= mem->replay_len.size()) {
            continue;
        }
        const uint32_t r = mem->replay_len[seq];
        const uint32_t S = mem->ckpt_span[seq];
        const bool need_base = r > 0 || mem->s_stale[seq] != 0 || mem->gdn_replay_one;
        // the same rule as the mask fill (llm_graph_input_rs::fill_s_copy / fill_replay_lanes): slot j is
        // replayed when need_base && j < S - r
        if (need_base && S > r) {
            return false;
        }
    }
    return true;
}

llama_seq_id llama_memory_recurrent_context::lane_seq(int i) const {
    const auto & cell = mem->cells[i + mem->head];
    return cell.seq_id.empty() ? -1 : *cell.seq_id.begin();
}

uint32_t llama_memory_recurrent_context::replay_len_seq(llama_seq_id seq) const {
    return seq >= 0 && (size_t) seq < mem->replay_len.size() ? mem->replay_len[seq] : 0;
}

uint32_t llama_memory_recurrent_context::ckpt_span_seq(llama_seq_id seq) const {
    return seq >= 0 && (size_t) seq < mem->ckpt_span.size() ? mem->ckpt_span[seq] : 0;
}

bool llama_memory_recurrent_context::s_stale_seq(llama_seq_id seq) const {
    return mem->gdn_replay_one || (seq >= 0 && (size_t) seq < mem->s_stale.size() && mem->s_stale[seq] != 0);
}

// [TAG_RECURRENT_ROLLBACK_SHIFT]
bool llama_memory_recurrent_context::get_shift_extra() const {
    if (mem->n_rs_seq == 0 || is_full || mem->rs_ring || mem->gdn_replay || mem->conv_span || mem->gdp_tapefold || mem->fast_ssm_verify) {
        return false;
    }
    const llama_ubatch & ubatch = get_ubatch();
    return !tree1seq_live(&ubatch) && get_n_rs() > ubatch.n_seqs;
}

bool llama_memory_recurrent_context::get_replay_move() const {
    if (mem->n_rs_seq == 0 || is_full || !mem->gdn_replay_move) {
        return false;
    }
    const llama_ubatch & ubatch = get_ubatch();
    return !tree1seq_live(&ubatch) && get_n_rs() > ubatch.n_seqs;
}

uint32_t llama_memory_recurrent_context::get_n_moved() const {
    if (!get_replay_move()) {
        return 0;
    }
    const llama_ubatch & ubatch = get_ubatch();
    const uint32_t K = mem->n_rs_seq + 1;
    return (get_n_rs() - ubatch.n_seqs) * (K - 1) + ubatch.n_seqs * (K - std::min<uint32_t>(ubatch.n_seq_tokens, K));
}

void llama_memory_recurrent_context::fill_replay_move(const int32_t * copy, int32_t * src, int32_t * dst) const {
    const llama_ubatch & ubatch = get_ubatch();
    const uint32_t K    = mem->n_rs_seq + 1;
    const uint32_t size = mem->size;

    uint32_t k = 0;
    for (uint32_t i = 0; i < get_n_rs(); ++i) {
        const bool     own  = i < ubatch.n_seqs;
        const uint32_t cell = mem->head + i;
        const uint32_t src0 = copy[i] % size;
        // group g of an own seq is plane r + g - n of its source cell; an extra cell moves plane for plane, its own
        // pending rollback included
        const uint32_t r    = own ? replay_len_seq(lane_seq((int) i)) : 0;
        const uint32_t n    = own ? ubatch.n_seq_tokens : 0;
        for (uint32_t g = std::max<uint32_t>(n, 1); g < K; ++g) {
            const uint32_t plane = r + g - n;
            dst[k] = (int32_t) (g * size + cell);
            src[k] = plane < K ? (int32_t) (plane * size + src0) : dst[k]; // rs_valid credits no group past the last plane
            ++k;
        }
    }
    GGML_ASSERT(k == get_n_moved());
}

uint32_t llama_memory_recurrent_context::get_snap_shift() const {
    if (mem->n_rs_seq == 0 || is_full || mem->rs_ring || mem->rs_shift_skip || mem->conv_span || get_shift_extra() || get_replay_move()) {
        return 0;
    }
    const llama_ubatch & ubatch = get_ubatch();
    if (tree1seq_live(&ubatch)) {
        return 0;
    }
    const uint32_t K = mem->n_rs_seq + 1;
    const uint32_t n = ubatch.n_seq_tokens;
    if (n >= K) {
        return 0;
    }
    // the group the logical state lives in: replay_len (conv, replay mode) or rs_idx (both
    // groups, non-replay mode). A lane with pending rollback r has K - max(n, r) older groups to
    // move; the graph is sized for the lane with the most (the smallest r), and
    // llm_graph_input_rs::set_input_shift turns the surplus groups of the other lanes into
    // copies of their own destination rows. Sizing it for the largest r instead moved too few
    // groups for the other lanes, whose rs_valid still credited them (test gate G).
    // In replay mode the lanes agree ([TAG_GDN_REPLAY_SPLIT]), so min == max there. Lanes that differ
    // ([TAG_GDN_REPLAY_LANES]) have n >= n_rs_seq, where this is 1 for every r (0 for n >= K), or, with
    // replay_short_join, a short static round, where set_input_shift moves K - max(n, r_s) groups per lane.
    uint32_t r = 0;
    bool     first = true;
    const auto & group_of = mem->gdn_replay ? mem->replay_len : mem->rs_idx;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        const llama_seq_id seq = ubatch.seq_id_unq[i];
        if (seq >= 0 && (size_t) seq < group_of.size()) {
            r = first ? group_of[seq] : std::min(r, group_of[seq]);
            first = false;
        }
    }
    return K - std::max(n, r);
}

// [TAG_RECURRENT_ROLLBACK_RING]
bool llama_memory_recurrent_context::get_rs_ring() const {
    return mem->rs_ring && !is_full;
}

bool llama_memory_recurrent_context::get_keep_base() const {
    return !is_full && mem->keep_base_width(get_ubatch().n_seq_tokens);
}

uint32_t llama_memory_recurrent_context::get_n_groups(uint32_t n_seq_tokens) const {
    const uint32_t K = mem->n_rs_seq + 1;
    return !is_full && mem->keep_base_width(n_seq_tokens) ? K - 1 : std::min(n_seq_tokens, K);
}

uint32_t llama_memory_recurrent_context::get_n_written() const {
    if (!get_rs_ring()) {
        return 0;
    }
    const llama_ubatch & ubatch = get_ubatch();
    if (tree1seq_live(&ubatch)) {
        return 0;
    }
    const uint32_t K = mem->n_rs_seq + 1;
    const uint32_t n = ubatch.n_seq_tokens;
    if (mem->keep_base_width(n)) {
        return K - 1; // [TAG_RECURRENT_KEEP_BASE] the newest K - 1 groups go to ring planes, the old logical plane stays
    }
    if (n >= K && !mem->rs_ring_rows_all) {
        return 0; // fills the ring: b' = 0, the static copies write group g at plane g
    }
    return std::min<uint32_t>(n, K);
}

// a seq whose data moves cells this ubatch (relocated tail, or a seq_cp branch decoding away from
// the shared cell) must carry its K - n older groups along; a fresh seq (source rs_z) has none
static bool rs_ring_needs_older(const llama_memory_recurrent * mem, uint32_t cell) {
    const int32_t src0 = mem->cells[cell].src0;
    return src0 >= 0 && (uint32_t) src0 != cell && src0 != mem->rs_z;
}

// PCRAM1: an extra cell (inside [head, head + n_rs) but holding a sequence that is not in this
// ubatch, typically one find_slot swapped out of the way) is re-based to plane 0 by build_rs's
// extra-state copy. Its K - 1 older groups must travel with it, plane for plane, or that
// sequence loses its rollback history in the middle of a speculative round (the server then
// aborts in seq_rm on the bystander's next partial rejection). Moved or not, the base changes.
static bool rs_ring_extra_needs_older(const llama_memory_recurrent * mem, uint32_t cell) {
    const int32_t src0 = mem->cells[cell].src0;
    return mem->n_rs_seq > 0 && !mem->cells[cell].seq_id.empty() && src0 >= 0 && src0 != mem->rs_z;
}

uint32_t llama_memory_recurrent_context::get_n_older() const {
    if (get_shift_extra()) {
        const llama_ubatch & ubatch = get_ubatch();
        const uint32_t K = mem->n_rs_seq + 1;
        const uint32_t n = std::min<uint32_t>(ubatch.n_seq_tokens, K);
        return (get_n_rs() - ubatch.n_seqs) * (K - 1) + (mem->rs_shift_skip ? 0 : ubatch.n_seqs * (K - n));
    }
    if (!get_rs_ring()) {
        return 0;
    }
    const llama_ubatch & ubatch = get_ubatch();
    if (tree1seq_live(&ubatch)) {
        return 0;
    }
    const uint32_t K = mem->n_rs_seq + 1;
    const uint32_t n = mem->keep_base_width(ubatch.n_seq_tokens) ? K - 1 : ubatch.n_seq_tokens; // [TAG_RECURRENT_KEEP_BASE]
    uint32_t rows = 0;
    if (n < K) {
        for (uint32_t s = 0; s < ubatch.n_seqs; ++s) {
            if (rs_ring_needs_older(mem, mem->head + s)) {
                rows += K - n;
            }
        }
    }
    for (uint32_t s = ubatch.n_seqs; s < get_n_rs(); ++s) {
        if (rs_ring_extra_needs_older(mem, mem->head + s)) {
            rows += K - 1;
        }
    }
    return rows;
}

void llama_memory_recurrent_context::fill_rs_shift(const int32_t * copy, int32_t * old_src, int32_t * old_dst) const {
    const llama_ubatch & ubatch = get_ubatch();
    const uint32_t K    = mem->n_rs_seq + 1;
    const uint32_t size = mem->size;

    uint32_t k_old = 0;
    // [VSHIFT] leaves the older groups of the ubatch's own seqs behind
    for (uint32_t i = mem->rs_shift_skip ? ubatch.n_seqs : 0; i < get_n_rs(); ++i) {
        const uint32_t cell = mem->head + i;
        const uint32_t src0 = copy[i] % size;
        const uint32_t r    = copy[i] / size;
        const uint32_t n    = i < ubatch.n_seqs ? ubatch.n_seq_tokens : 0; // groups this ubatch puts in front
        for (uint32_t g = std::max<uint32_t>(n, 1); g < K; ++g) {
            const uint32_t plane = r + g - n;
            old_dst[k_old] = (int32_t) (g * size + cell);
            // rs_valid does not credit groups past the last plane, so those rows are copied onto themselves
            old_src[k_old] = plane < K ? (int32_t) (plane * size + src0) : old_dst[k_old];
            ++k_old;
        }
    }
    GGML_ASSERT(k_old == get_n_older());
}

void llama_memory_recurrent_context::fill_rs_ring(int32_t * copy, int32_t * wr, int32_t * const * wr_conv, int32_t * old_src, int32_t * old_dst) const {
    GGML_ASSERT(get_rs_ring());
    const llama_ubatch & ubatch = get_ubatch();
    const uint32_t K         = mem->n_rs_seq + 1;
    const uint32_t n         = mem->keep_base_width(ubatch.n_seq_tokens) ? K - 1 : ubatch.n_seq_tokens; // [TAG_RECURRENT_KEEP_BASE]
    const uint32_t n_seqs    = ubatch.n_seqs;
    const uint32_t n_rs      = get_n_rs();
    const uint32_t size      = mem->size;
    const uint32_t n_written = get_n_written(); // 0: the static copies write the groups (b' = 0)
    const bool     older     = n < K;
    GGML_ASSERT(n_written == 0 || (wr != nullptr && wr_conv != nullptr));

    // PCRAM1: read every source base from the bases as they were before this ubatch. The loop
    // re-bases each destination cell as it goes, and a later cell's source can be an earlier
    // cell's destination (a bystander swapped out of a cell the ubatch now uses).
    const std::vector<uint32_t> base_before = mem->rs_base;

    uint32_t k_old = 0;
    for (uint32_t i = 0; i < n_rs; ++i) {
        const uint32_t cell = mem->head + i;
        const int32_t  src0 = mem->cells[cell].src0;
        GGML_ASSERT(src0 >= 0 && (uint32_t) src0 < size);

        uint32_t r = 0;
        if (!mem->cells[cell].seq_id.empty()) {
            const llama_seq_id seq = *mem->cells[cell].seq_id.begin();
            if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
                r = mem->rs_idx[seq];
                mem->consume_rs_idx(cell); // like s_copy()
            }
        }
        const uint32_t b = base_before[src0];
        copy[i] = (int32_t) (((b + r) % K) * size + src0);

        if (i >= n_seqs) {
            // extra cell: build_rs copies its logical plane to plane 0 of its new home; the older
            // groups follow at planes 1..K-1 (gathered before that copy, scattered after it), so
            // the new base is 0 and rs_valid still holds. A cell with nothing to carry (empty, or a
            // fresh seq sourced from rs_z) keeps the old honest answer: no history.
            mem->rs_base[cell] = 0;
            if (rs_ring_extra_needs_older(mem, cell)) {
                for (uint32_t g = 1; g < K; ++g) {
                    old_src[k_old] = (int32_t) (((b + r + g) % K) * size + src0);
                    old_dst[k_old] = (int32_t) (g * size + cell);
                    ++k_old;
                }
            } else {
                for (const llama_seq_id seq : mem->cells[cell].seq_id) {
                    if (seq >= 0 && (size_t) seq < mem->rs_valid.size()) {
                        mem->rs_valid[seq] = 0;
                    }
                }
            }
            continue;
        }

        const uint32_t b_new = n >= K ? 0 : (b + r + K - n) % K;
        mem->rs_base[cell] = b_new;
        for (uint32_t g = 0; g < n_written; ++g) {
            const int32_t row = (int32_t) (((b_new + g) % K) * size + cell);
            wr     [g * n_seqs + i]          = row;
            wr_conv[n_written - 1 - g][i]    = row;
        }
        if (older && rs_ring_needs_older(mem, cell)) {
            for (uint32_t g = n; g < K; ++g) {
                const uint32_t plane = (b_new + g) % K;
                old_src[k_old] = (int32_t) (plane * size + src0);
                old_dst[k_old] = (int32_t) (plane * size + cell);
                ++k_old;
            }
        }
    }
    GGML_ASSERT(k_old == get_n_older());
}

uint32_t llama_memory_recurrent::conv_span_offset_after_ubatch(uint32_t n_seq_tokens, uint32_t n_rs_seq) {
    if (n_seq_tokens == 0) {
        return 0;
    }
    return std::min<uint32_t>(n_seq_tokens, n_rs_seq + 1) - 1;
}

bool llama_memory_recurrent_context::get_conv_span() const {
    return mem->conv_span;
}

uint32_t llama_memory_recurrent_context::get_conv_span_cols() const {
    return mem->conv_span_cols;
}

void llama_memory_recurrent_context::fill_conv_span(int32_t * copy, int32_t * col_off, uint32_t n_col_off) const {
    GGML_ASSERT(mem->conv_span);
    const uint32_t n_rs = get_n_rs();
    if (is_full || ubatches.empty()) {
        if (copy != nullptr) {
            for (uint32_t i = 0; i < n_rs; ++i) {
                copy[i] = (int32_t) i;
            }
        }
        if (col_off != nullptr) {
            for (uint32_t i = 0; i < n_col_off; ++i) {
                col_off[i] = 0;
            }
        }
        return;
    }

    const llama_ubatch & ubatch = get_ubatch();
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;
    const uint32_t next_off     = llama_memory_recurrent::conv_span_offset_after_ubatch(n_seq_tokens, mem->n_rs_seq);
    GGML_ASSERT(col_off == nullptr || n_col_off == n_seqs);

    // snapshot before updating so lanes that share a source read the pre-ubatch offset
    const std::vector<uint32_t> off_before = mem->rs_off;

    for (uint32_t i = 0; i < n_rs; ++i) {
        const uint32_t cell = mem->head + i;
        const int32_t  src0 = mem->cells[cell].src0;
        GGML_ASSERT(src0 >= 0 && (uint32_t) src0 < mem->size);
        if (copy != nullptr) {
            copy[i] = src0;
        }
        if (i >= n_seqs) {
            // bystander extra cell: full wide span row moves intact; its rs_off stays unchanged
            continue;
        }

        const llama_seq_id lead_seq = ubatch.seq_id[i * n_seq_tokens][0];
        uint32_t off = 0;
        if (src0 != mem->rs_z && lead_seq >= 0 && (size_t) lead_seq < off_before.size()) {
            off = off_before[lead_seq];
        }
        GGML_ASSERT(off <= mem->n_rs_seq);
        if (col_off != nullptr) {
            col_off[i] = (int32_t) off;
        }

        for (const llama_seq_id seq : mem->cells[cell].seq_id) {
            if (seq >= 0 && (size_t) seq < mem->rs_off.size()) {
                mem->rs_off[seq] = next_off;
            }
        }
    }
}

void llama_memory_recurrent_context::consume_replay(uint32_t new_span) const {
    if (!mem->gdn_replay || is_full) {
        return;
    }
    const llama_ubatch & ubatch = get_ubatch();
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        const llama_seq_id seq = ubatch.seq_id_unq[i];
        if (seq >= 0 && (size_t) seq < mem->replay_len.size()) {
            mem->replay_len[seq] = 0;
            mem->ckpt_span[seq]  = new_span;
            mem->s_stale[seq]    = 0;
        }
    }
}

ggml_tensor * llama_memory_recurrent_context::get_p_l(int32_t il) const {
    return mem->p_l[il];
}

int32_t llama_memory_recurrent_context::s_copy(int i) const {
    const uint32_t cell_idx = i + mem->head;
    const int32_t  src0     = mem->cells[cell_idx].src0;

    if (mem->n_rs_seq == 0) {
        return src0;
    }

    uint32_t idx = 0;
    if (!mem->cells[cell_idx].seq_id.empty()) {
        const llama_seq_id seq = *mem->cells[cell_idx].seq_id.begin();
        if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
            idx = mem->rs_idx[seq];
            // reset rollback idx
            mem->consume_rs_idx(cell_idx);
        }
    }
    return (int32_t)(idx * mem->size) + src0;
}

bool llama_memory_recurrent::is_fast_verify_ubatch(const llama_ubatch & ubatch) const {
    if (!fast_ssm_verify || fast_cuda_be == nullptr || tree1seq_live(&ubatch)) {
        return false;
    }
    if (ubatch.n_seqs != 1 || ubatch.n_seqs_unq != 1) {
        return false;
    }
    const uint32_t max_t = std::min<uint32_t>(n_rs_seq + 1u, 8u);
    return ubatch.n_seq_tokens >= 2u && ubatch.n_seq_tokens <= max_t;
}

bool llama_memory_recurrent::flush_fast_verify(bool commit_conv, bool sync, llama_seq_id seq_only, bool normalize_plane0) {
    if (!fast_ssm_verify || is_empty()) {
        return true;
    }

    struct pending_item {
        llama_seq_id seq;
        uint32_t     cell;
        uint8_t      base_plane;
        uint8_t      head_plane;
        uint8_t      ingr_plane;
        uint8_t      dst_plane;
        uint32_t     keep;
        uint32_t     pending_rb;
        uint32_t     flushed_rb;
        uint32_t     r_idx;
    };
    std::vector<pending_item> ssm_items;
    std::vector<pending_item> ssm_norm_items;
    std::vector<pending_item> conv_items;
    std::vector<llama_seq_id> deactivate_seqs;
    std::vector<llama_seq_id> clear_valid_seqs;

    const llama_seq_id s_beg = seq_only >= 0 ? seq_only : 0;
    const llama_seq_id s_end = seq_only >= 0 ? seq_only + 1 : (llama_seq_id) fast_verify.size();
    for (llama_seq_id s = s_beg; s < s_end && (size_t) s < fast_verify.size(); ++s) {
        const auto & fv = fast_verify[s];
        if (!fv.active) {
            continue;
        }
        GGML_ASSERT(fv.cell >= 0 && (uint32_t) fv.cell < size);
        const uint32_t cell = (uint32_t) fv.cell;
        const bool     want_norm = commit_conv && normalize_plane0;
        const uint8_t  cur_plane = fast_s_plane[cell];
        const uint8_t  dst_plane = want_norm ? 0u : fv.head_plane;

        if (fv.pending_rb == 0) {
            if (want_norm && cur_plane != 0u) {
                pending_item item = {
                    s, cell, fv.base_plane, fv.head_plane, fv.ingr_plane,
                    dst_plane, fv.n_tokens, 0u, 0u, 0u
                };
                ssm_norm_items.push_back(item);
            }
            if (commit_conv) {
                deactivate_seqs.push_back(s);
                if (want_norm) {
                    clear_valid_seqs.push_back(s);
                }
            }
            continue;
        }
        const uint32_t keep = fv.n_tokens > fv.pending_rb ? (fv.n_tokens - fv.pending_rb) : 0u;
        pending_item item = {
            s, cell, fv.base_plane, fv.head_plane, fv.ingr_plane,
            dst_plane, keep, fv.pending_rb, fv.flushed_rb,
            (size_t) s < rs_idx.size() ? rs_idx[s] : 0u
        };
        if (fv.pending_rb > fv.flushed_rb) {
            ssm_items.push_back(item);
        } else if (want_norm && cur_plane != 0u) {
            ssm_norm_items.push_back(item);
        }
        if (commit_conv) {
            if (item.r_idx > 0) {
                conv_items.push_back(item);
            }
            deactivate_seqs.push_back(s);
            if (want_norm) {
                clear_valid_seqs.push_back(s);
            }
        }
    }

    if (ssm_items.empty() && ssm_norm_items.empty() && conv_items.empty()) {
        for (const llama_seq_id s : deactivate_seqs) {
            fast_verify[s].active = false;
        }
        for (const llama_seq_id s : clear_valid_seqs) {
            if ((size_t) s < rs_valid.size()) {
                rs_valid[s] = 0;
            }
        }
        return true;
    }

    if (fast_cuda_be == nullptr) {
        LLAMA_LOG_ERROR("%s: [Q4-GDN-FAST-COMMIT] CUDA backend missing for fast-verify rollback flush\n", __func__);
        return false;
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(fast_cuda_be);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using fast_ssm_fn_t = bool (*)(
            ggml_backend_t, ggml_tensor * const *, const size_t *, ggml_tensor * const *, const size_t *,
            ggml_tensor * const *, ggml_tensor * const *, const size_t *, ggml_tensor * const *, const size_t *,
            const uint32_t *, const uint32_t *, int, const int32_t *, int, const uint32_t *, int, int, int, int);
    using fast_copies_fn_t = bool (*)(
            ggml_backend_t, ggml_tensor * const *, const size_t *, const size_t *, ggml_tensor * const *,
            const size_t *, const size_t *, const size_t *, const uint32_t *, int);

    auto fast_ssm_fn = reg
        ? (fast_ssm_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_q4_gdn_fast_commit_ssm")
        : nullptr;
    auto fast_copies_fn = reg
        ? (fast_copies_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_q4_gdn_fast_commit_copies")
        : nullptr;
    if (!fast_ssm_fn || !fast_copies_fn) {
        LLAMA_LOG_ERROR("%s: [Q4-GDN-FAST-COMMIT] failed to resolve fast commit proc addresses\n", __func__);
        return false;
    }

    const uint32_t n_layer = hparams.n_layer();
    std::vector<uint32_t> active_layers;
    active_layers.reserve(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_l[il] != nullptr) {
            active_layers.push_back(il);
        }
    }
    const int n_act = (int) active_layers.size();

    if (!ssm_items.empty() && n_act > 0) {
        std::vector<ggml_tensor *> s_in_t(n_act), ingr_t(n_act), s_out_t(n_act);
        std::vector<size_t>        s_in_off(n_act), ingr_off(n_act);
        std::vector<uint32_t>      hv_l(n_act), ingr_w_l(n_act);
        for (int k = 0; k < n_act; ++k) {
            const uint32_t il = active_layers[k];
            const uint32_t hv = hparams.ssm_d_inner_l(il) / 128u;
            s_in_t[k]   = s_l[il];
            ingr_t[k]   = s_l[il];
            s_out_t[k]  = s_l[il];
            hv_l[k]     = hv;
            ingr_w_l[k] = 2u * 128u + 2u;
        }
        std::vector<int32_t> step_rows;
        for (const auto & item : ssm_items) {
            const uint32_t dst_row = (uint32_t) item.dst_plane * size + item.cell;
            const uint32_t src_row = (uint32_t) item.base_plane * size + item.cell;
            const uint32_t ing_row = (uint32_t) item.ingr_plane * size + item.cell;
            for (int k = 0; k < n_act; ++k) {
                s_in_off[k] = (size_t) src_row * s_l[active_layers[k]]->nb[1];
                ingr_off[k] = (size_t) ing_row * s_l[active_layers[k]]->nb[1];
            }
            step_rows.resize(item.keep);
            for (uint32_t t = 0; t < item.keep; ++t) {
                step_rows[t] = (int32_t) t;
            }
            if (!fast_ssm_fn(
                    fast_cuda_be,
                    s_in_t.data(), s_in_off.data(),
                    ingr_t.data(), ingr_off.data(),
                    s_out_t.data(),
                    nullptr, nullptr, nullptr, nullptr,
                    hv_l.data(), ingr_w_l.data(), n_act,
                    step_rows.empty() ? nullptr : step_rows.data(), (int) item.keep,
                    &dst_row, 1,
                    /*k_ckpt_step=*/ -1, /*k_emit_ingr=*/ 0, /*ingr_off_b=*/ 2 * 128 + 1)) {
                LLAMA_LOG_ERROR("%s: [Q4-GDN-FAST-COMMIT] batched SSM replay commit failed (seq %d keep %u)\n",
                        __func__, item.seq, item.keep);
                return false;
            }
        }
    }

    if (!conv_items.empty() || !ssm_norm_items.empty()) {
        std::vector<ggml_tensor *> dst_t, src_t;
        std::vector<size_t>        dst_off, src_off, dst_str, src_str, bpr;
        std::vector<uint32_t>      nrows;
        for (const auto & item : ssm_norm_items) {
            const uint32_t dst_row = item.cell;
            const uint32_t src_row = (uint32_t) fast_s_plane[item.cell] * size + item.cell;
            if (dst_row == src_row) {
                continue;
            }
            for (int k = 0; k < n_act; ++k) {
                const uint32_t il = active_layers[k];
                const size_t   sb = ggml_row_size(s_l[il]->type, hparams.n_embd_s(il));
                dst_t.push_back(s_l[il]);
                src_t.push_back(s_l[il]);
                dst_off.push_back((size_t) dst_row * s_l[il]->nb[1]);
                src_off.push_back((size_t) src_row * s_l[il]->nb[1]);
                dst_str.push_back(sb);
                src_str.push_back(sb);
                bpr.push_back(sb);
                nrows.push_back(1);
            }
        }
        for (const auto & item : conv_items) {
            const uint32_t dst_row = item.cell;
            const uint32_t src_row = item.r_idx * size + item.cell;
            if (dst_row == src_row) {
                continue;
            }
            for (uint32_t il = 0; il < n_layer; ++il) {
                if (r_l[il] != nullptr) {
                    const size_t rb = ggml_row_size(r_l[il]->type, hparams.n_embd_r(il));
                    dst_t.push_back(r_l[il]);
                    src_t.push_back(r_l[il]);
                    dst_off.push_back((size_t) dst_row * r_l[il]->nb[1]);
                    src_off.push_back((size_t) src_row * r_l[il]->nb[1]);
                    dst_str.push_back(rb);
                    src_str.push_back(rb);
                    bpr.push_back(rb);
                    nrows.push_back(1);
                }
                if (p_l[il] != nullptr) {
                    const size_t pb = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
                    dst_t.push_back(p_l[il]);
                    src_t.push_back(p_l[il]);
                    dst_off.push_back((size_t) dst_row * p_l[il]->nb[1]);
                    src_off.push_back((size_t) src_row * p_l[il]->nb[1]);
                    dst_str.push_back(pb);
                    src_str.push_back(pb);
                    bpr.push_back(pb);
                    nrows.push_back(1);
                }
            }
        }
        if (!dst_t.empty()) {
            if (!fast_copies_fn(
                    fast_cuda_be,
                    dst_t.data(), dst_off.data(), dst_str.data(),
                    src_t.data(), src_off.data(), src_str.data(),
                    bpr.data(), nrows.data(), (int) dst_t.size())) {
                LLAMA_LOG_ERROR("%s: [Q4-GDN-FAST-COMMIT] batched conv/plane rollback commit failed\n", __func__);
                return false;
            }
        }
    }

    for (const auto & item : ssm_items) {
        fast_verify[item.seq].flushed_rb = item.pending_rb;
        fast_s_plane[item.cell] = item.dst_plane;
    }
    for (const auto & item : ssm_norm_items) {
        fast_s_plane[item.cell] = 0u;
    }
    if (commit_conv) {
        for (const auto & item : conv_items) {
            if ((size_t) item.seq < rs_idx.size()) {
                rs_idx[item.seq] = 0;
            }
        }
        for (const llama_seq_id s : deactivate_seqs) {
            fast_verify[s].active = false;
        }
        for (const llama_seq_id s : clear_valid_seqs) {
            if ((size_t) s < rs_valid.size()) {
                rs_valid[s] = 0;
            }
        }
    }

    if (sync) {
        ggml_backend_synchronize(fast_cuda_be);
    }

    return true;
}

bool llama_memory_recurrent_context::get_fast_ssm_verify() const {
    return mem != nullptr && mem->fast_ssm_verify && !is_full;
}

bool llama_memory_recurrent_context::get_fast_verify() const {
    if (is_full || mem == nullptr || !mem->fast_ssm_verify) {
        return false;
    }
    const llama_ubatch & ub = get_ubatch();
    if (!mem->is_fast_verify_ubatch(ub)) {
        return false;
    }
    // Single untouched cell owned directly by this sequence (no relocation / bystander / shared tail),
    // and active input state strictly within ping-pong planes {0, 1} so plane 2 ingredients never clobber it.
    if (mem->n != 1 || mem->cells[mem->head].src0 != (int32_t) mem->head) {
        return false;
    }
    const uint32_t cell = mem->head;
    uint32_t r_idx = 0;
    if (!mem->cells[cell].seq_id.empty()) {
        const llama_seq_id seq = *mem->cells[cell].seq_id.begin();
        if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
            r_idx = mem->rs_idx[seq];
        }
    }
    const uint8_t in_plane = r_idx > 0 ? (uint8_t) r_idx : mem->fast_s_plane[mem->cells[cell].src0];
    return in_plane <= 1u;
}

void llama_memory_recurrent_context::fill_fast_ssm_verify(
        int32_t * s_copy_s, int32_t * s_copy_conv_p, int32_t * wr) const {
    GGML_ASSERT(get_fast_ssm_verify());
    const llama_ubatch & ubatch = get_ubatch();
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_rs         = get_n_rs();
    const uint32_t sz           = mem->size;
    const bool     is_fv        = get_fast_verify();

    // Snapshot pre-ubatch plane and rollback state across all cells in range before mutating
    // fast_s_plane / rs_idx, so cell swaps or shared origins cannot read mutated values.
    std::vector<uint32_t> r_idxs(n_rs, 0);
    std::vector<uint8_t>  in_planes(n_rs, 0);
    for (uint32_t i = 0; i < n_rs; ++i) {
        const uint32_t cell = mem->head + i;
        const int32_t  src0 = mem->cells[cell].src0;
        GGML_ASSERT(src0 >= 0 && (uint32_t) src0 < sz);

        uint32_t r_idx = 0;
        if (!mem->cells[cell].seq_id.empty()) {
            const llama_seq_id seq = *mem->cells[cell].seq_id.begin();
            if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
                r_idx = mem->rs_idx[seq];
            }
        }
        r_idxs[i]    = r_idx;
        in_planes[i] = r_idx > 0 ? (uint8_t) r_idx : mem->fast_s_plane[src0];
        s_copy_s[i]  = (int32_t) ((uint32_t) in_planes[i] * sz) + src0;
        if (s_copy_conv_p != nullptr) {
            s_copy_conv_p[i] = (int32_t) (r_idx * sz) + src0;
        }
    }

    for (uint32_t i = 0; i < n_rs; ++i) {
        const uint32_t cell = mem->head + i;
        if (!mem->cells[cell].seq_id.empty()) {
            const llama_seq_id seq = *mem->cells[cell].seq_id.begin();
            if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
                mem->rs_idx[seq] = 0;
            }
        }

        if (i >= n_seqs) {
            mem->fast_s_plane[cell] = 0;
            for (const llama_seq_id seq : mem->cells[cell].seq_id) {
                if (seq >= 0 && (size_t) seq < mem->fast_verify.size()) {
                    mem->fast_verify[seq] = {};
                }
            }
            continue;
        }

        if (is_fv) {
            const uint8_t in_plane  = in_planes[i];
            const uint8_t dst_plane = (in_plane == 0u) ? 1u : 0u;
            GGML_ASSERT(in_plane <= 1u && dst_plane <= 1u && dst_plane != in_plane);
            if (wr != nullptr) {
                wr[i] = (int32_t) ((uint32_t) dst_plane * sz + cell);
            }
            mem->fast_s_plane[cell] = dst_plane;
            const uint32_t n_seq_tokens = ubatch.set_rows(i);
            for (const llama_seq_id seq : mem->cells[cell].seq_id) {
                if (seq >= 0 && (size_t) seq < mem->fast_verify.size()) {
                    auto & fv     = mem->fast_verify[seq];
                    fv.active     = true;
                    fv.cell       = (int32_t) cell;
                    fv.base_plane = in_plane;
                    fv.head_plane = dst_plane;
                    fv.ingr_plane = 2u;
                    fv.n_tokens   = n_seq_tokens;
                    fv.pending_rb = 0;
                    fv.flushed_rb = 0;
                    fv.pos_end    = mem->cells[cell].pos;
                }
            }
        } else {
            mem->fast_s_plane[cell] = 0;
            for (const llama_seq_id seq : mem->cells[cell].seq_id) {
                if (seq >= 0 && (size_t) seq < mem->fast_verify.size()) {
                    mem->fast_verify[seq] = {};
                }
            }
        }
    }
}

void llama_memory_recurrent_context::clear_fast_ssm_verify_b1() const {
    if (!get_fast_ssm_verify()) {
        return;
    }
    const uint32_t n_rs = get_n_rs();
    for (uint32_t i = 0; i < n_rs; ++i) {
        const uint32_t cell = mem->head + i;
        if (cell < mem->fast_s_plane.size()) {
            mem->fast_s_plane[cell] = 0;
        }
        for (const llama_seq_id seq : mem->cells[cell].seq_id) {
            if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
                mem->rs_idx[seq] = 0;
            }
            if (seq >= 0 && (size_t) seq < mem->fast_verify.size()) {
                mem->fast_verify[seq] = {};
            }
        }
    }
}

void llama_memory_recurrent::bind_tapefold_backend(ggml_backend_t be) {
    if (be == nullptr) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    if (dev != nullptr) {
        gdp_tf_backends[dev] = be;
    }
}

bool llama_memory_recurrent::is_gdp_tapefold_ubatch(const llama_ubatch & ubatch) const {
    if (!gdp_tapefold || is_empty()) {
        return false;
    }
    if (!ubatch.equal_seqs() || ubatch.n_seqs < 1 || ubatch.n_seq_tokens < 1 ||
            ubatch.n_seq_tokens > (uint32_t) GGML_GDP_TAPE_MAX_TOK) {
        return false;
    }
    return true;
}

bool llama_memory_recurrent::flush_gdp_tapefold(llama_seq_id seq_only, bool sync) {
    GGML_UNUSED(sync);
    if (!gdp_tapefold || is_empty()) {
        return true;
    }

    struct flush_item {
        llama_seq_id seq;
        int32_t      cell;
        uint32_t     pending_len;
        uint8_t      tape_bank;
        uint8_t      pending_mask;
    };
    std::vector<flush_item> items;
    std::vector<llama_seq_id> clear_seqs;

    auto popcnt8 = [](uint8_t m) -> uint32_t {
        uint32_t c = 0;
        for (uint8_t x = m; x != 0; x &= (uint8_t) (x - 1)) { ++c; }
        return c;
    };

    const llama_seq_id s_beg = seq_only >= 0 ? seq_only : 0;
    const llama_seq_id s_end = seq_only >= 0 ? seq_only + 1 : (llama_seq_id) gdp_tf.size();
    for (llama_seq_id s = s_beg; s < s_end && (size_t) s < gdp_tf.size(); ++s) {
        const auto & tf = gdp_tf[s];
        if (!tf.active) {
            continue;
        }
        clear_seqs.push_back(s);
        const uint32_t keep = tf.pending_mask != 0u
            ? popcnt8(tf.pending_mask)
            : (tf.n_tokens > tf.pending_rb ? (tf.n_tokens - tf.pending_rb) : 0u);
        if (keep == 0u) {
            continue;
        }
        if (tf.cell < 0 || (uint32_t) tf.cell >= size) {
            LLAMA_LOG_ERROR("%s: [GDP-TAPEFOLD] invalid cell %d during flush for seq %d\n", __func__, tf.cell, s);
            return false;
        }
        items.push_back({ s, tf.cell, keep, tf.tape_bank, tf.pending_mask });
    }

    if (items.empty()) {
        for (const llama_seq_id s : clear_seqs) {
            gdp_tf[s] = {};
            if ((size_t) s < rs_valid.size()) {
                rs_valid[s] = 0;
            }
        }
        return true;
    }

    const int64_t H  = hparams.ssm_n_group;
    const int64_t D  = hparams.ssm_d_state;
    const int64_t Dv = hparams.ssm_d_inner / H;
    const int64_t R  = hparams.ssm_householder_count;

    // Group active recurrent layers by device so multi-GPU layer split flushes cleanly per device.
    std::map<ggml_backend_dev_t, std::vector<int>> dev_layers;
    for (int il = 0; il < (int) s_l.size(); ++il) {
        if (s_l[il] == nullptr || r_l[il] == nullptr ||
                (size_t) il >= gdp_tape_l.size() || gdp_tape_l[il] == nullptr ||
                (size_t) il >= gdp_conv_w_l.size() || gdp_conv_w_l[il] == nullptr) {
            continue;
        }
        if (s_l[il]->buffer == nullptr) {
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(s_l[il]->buffer);
        ggml_backend_dev_t         dev  = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        dev_layers[dev].push_back(il);
    }

    const int n_flush = (int) items.size();
    std::vector<int32_t> ctrl_host((size_t) n_flush * GGML_GDP_TF_CTRL_STRIDE, 0);
    for (int i = 0; i < n_flush; ++i) {
        int32_t * row = ctrl_host.data() + (size_t) i * GGML_GDP_TF_CTRL_STRIDE;
        row[0] = items[i].cell;
        row[1] = (int32_t) items[i].pending_len;
        row[2] = 0; // cur_len == 0 (flush-only)
        row[3] = (int32_t) (items[i].tape_bank & 1u);
        row[4] = (int32_t) ((items[i].tape_bank ^ 1u) & 1u);
        row[5] = 0; // flags = 0 (commit pending tape only)
        row[6] = items[i].cell;
        row[7] = (int32_t) items[i].pending_mask;
    }

    for (const auto & kv : dev_layers) {
        ggml_backend_dev_t dev = kv.first;
        const auto & layer_ids = kv.second;

        ggml_backend_t be = nullptr;
        bool owned_be = false;
        auto it = gdp_tf_backends.find(dev);
        if (it != gdp_tf_backends.end() && it->second != nullptr) {
            be = it->second;
        } else if (fast_cuda_be != nullptr && ggml_backend_get_device(fast_cuda_be) == dev) {
            be = fast_cuda_be;
        } else if (dev != nullptr) {
            be = ggml_backend_dev_init(dev, nullptr);
            owned_be = (be != nullptr);
        }
        if (be == nullptr) {
            LLAMA_LOG_ERROR("%s: [GDP-TAPEFOLD] no backend available to flush %zu layers\n", __func__, layer_ids.size());
            return false;
        }

        const size_t n_nodes    = layer_ids.size();
        // Each flush node pulls 4 unique leaf tensors (s_l, r_l, gdp_tape_l, conv_w) plus shared ctrl_t
        // (and extra base leafs if any tensor is a view); cgraph->size bounds BOTH n_nodes and n_leafs.
        const size_t graph_size = std::max<size_t>(n_nodes * 8 + 16, 64);
        const size_t mem_sz     = (n_nodes + 4) * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false);
        ggml_init_params gparams = {
            /*.mem_size   =*/ mem_sz,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(gparams);
        if (!ctx) {
            if (owned_be) { ggml_backend_free(be); }
            return false;
        }

        ggml_tensor * ctrl_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, GGML_GDP_TF_CTRL_STRIDE, n_flush);
        ggml_cgraph * gf     = ggml_new_graph_custom(ctx, graph_size, false);
        for (const int il : layer_ids) {
            ggml_tensor * node = ggml_gdp_net_tapefold(
                    ctx, s_l[il], r_l[il], gdp_tape_l[il],
                    const_cast<ggml_tensor *>(gdp_conv_w_l[il]), ctrl_t,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    H, D, Dv, R, /*T=*/0, GGML_GDP_TAPE_MAX_TOK,
                    1e-6f, hparams.f_norm_rms_eps, hparams.ssm_decay_min);
            ggml_build_forward_expand(gf, node);
        }
        GGML_ASSERT((size_t) ggml_graph_n_nodes(gf) == n_nodes && (size_t) ggml_graph_size(gf) >= n_nodes * 4 + 1);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buf) {
            ggml_free(ctx);
            if (owned_be) { ggml_backend_free(be); }
            LLAMA_LOG_ERROR("%s: [GDP-TAPEFOLD] failed to allocate tiny flush buffer\n", __func__);
            return false;
        }

        ggml_backend_tensor_set(ctrl_t, ctrl_host.data(), 0, ctrl_host.size() * sizeof(int32_t));
        const ggml_status st = ggml_backend_graph_compute(be, gf);
        // Always synchronize before freeing temporary ctrl/dst buffer so async GPU streams never read freed memory.
        ggml_backend_synchronize(be);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (owned_be) {
            ggml_backend_free(be);
        }
        if (st != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: [GDP-TAPEFOLD] flush graph compute failed (%d)\n", __func__, (int) st);
            return false;
        }
    }

    for (const llama_seq_id s : clear_seqs) {
        gdp_tf[s] = {};
        if ((size_t) s < rs_valid.size()) {
            rs_valid[s] = 0;
        }
    }
    return true;
}

bool llama_memory_recurrent_context::get_gdp_tapefold() const {
    return mem->gdp_tapefold;
}

bool llama_memory_recurrent_context::is_gdp_tapefold_live() const {
    if (!mem->gdp_tapefold) {
        return false;
    }
    if (is_full || ubatches.empty() || i_next >= ubatches.size()) {
        // Reserve/probe builds: allowed for single-seq T <= 8 (pp bs=512 > 8 takes prefill fallback)
        return false;
    }
    const auto & ub = ubatches[i_next];
    if (!mem->is_gdp_tapefold_ubatch(ub)) {
        return false;
    }
    if (tree1seq_live(&ub)) {
        if (!mem->nano_hybrid_tree_enabled() || ub.n_seqs != 1 ||
                mem->tree1seq_live_cols(&ub) != ub.n_seq_tokens) {
            return false;
        }
    }
    // Guard against in-place cross-CTA read/write aliasing during multi-seq cell swaps or bystander moves:
    // fall back cleanly to 1-plane gather + ggml_gdp_net(n_snap=1) for that one transition step.
    if (mem->n != ub.n_seqs) {
        return false;
    }
    for (uint32_t s = 0; s < ub.n_seqs; ++s) {
        const uint32_t cell_id = mem->head + s;
        const int32_t  src0    = mem->cells[cell_id].src0;
        const bool     fresh   = (mem->rs_z >= 0 && src0 == mem->rs_z) || src0 < 0;
        if (fresh || src0 == (int32_t) cell_id) {
            continue;
        }
        if (src0 >= (int32_t) mem->head && src0 < (int32_t) (mem->head + ub.n_seqs)) {
            return false; // src0 aliases another active seq's destination cell
        }
    }
    return true;
}

ggml_tensor * llama_memory_recurrent_context::get_gdp_tape_l(int32_t il) const {
    if ((size_t) il >= mem->gdp_tape_l.size()) {
        return nullptr;
    }
    return mem->gdp_tape_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_gdp_params_l(int32_t il) const {
    if ((size_t) il >= mem->gdp_params_l.size()) {
        return nullptr;
    }
    return mem->gdp_params_l[il];
}

void llama_memory_recurrent_context::fill_gdp_tapefold_ctrl(int32_t * ctrl_out, const llama_ubatch & ubatch) const {
    GGML_ASSERT(mem->gdp_tapefold && ctrl_out != nullptr);
    const uint32_t n_seqs = ubatch.n_seqs;
    const bool commit_cur = (mem->n_rs_seq == 0);
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t cell_id = mem->head + s;
        const uint32_t tok0    = ubatch.set_first(s);
        const uint32_t cur_len = ubatch.set_rows(s);
        const llama_seq_id seq_id = ubatch.seq_id[tok0][0];
        GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < mem->gdp_tf.size());
        GGML_ASSERT(cur_len <= (uint32_t) GGML_GDP_TAPE_MAX_TOK);

        const int32_t src0     = mem->cells[cell_id].src0;
        const bool    is_fresh = (mem->rs_z >= 0 && src0 == mem->rs_z) || src0 < 0;
        const int32_t src_cell = is_fresh ? -1 : src0;

        auto & tf = mem->gdp_tf[seq_id];
        const uint8_t p_mask = (!is_fresh && tf.active) ? tf.pending_mask : 0u;
        uint32_t pending_len = 0u;
        if (p_mask != 0u) {
            for (uint8_t x = p_mask; x != 0; x &= (uint8_t) (x - 1)) { ++pending_len; }
        } else if (!is_fresh && tf.active && tf.n_tokens > tf.pending_rb) {
            pending_len = tf.n_tokens - tf.pending_rb;
        }
        const uint32_t tape_in_bank  = tf.tape_bank & 1u;
        const uint32_t tape_out_bank = (pending_len > 0u) ? (tape_in_bank ^ 1u) : tape_in_bank;
        const int32_t  flags         = commit_cur ? GGML_GDP_TF_FLAG_COMMIT_CUR : GGML_GDP_TF_FLAG_WRITE_TAPE;

        uint32_t tree_ctrl = (uint32_t) p_mask;
        if (s == 0 && tree1seq_live(&ubatch)) {
            const uint32_t  n_cols = mem->tree1seq_live_cols(&ubatch);
            const int32_t * parent = mem->tree1seq_live_parent(&ubatch);
            // Patch A: never run a live tree as a linear chain, never with commit_cur
            GGML_ASSERT(!commit_cur && parent != nullptr && n_cols == cur_len &&
                        cur_len <= (uint32_t) GGML_GDP_TAPE_MAX_TOK);
            tree_ctrl |= GGML_GDP_TF_TREE_PARENT_BIT;
            for (uint32_t tt = 1; tt < cur_len; ++tt) {
                tree_ctrl |= ((uint32_t) parent[tt] & 7u) << (GGML_GDP_TF_TREE_PARENT_SH + (tt - 1u) * 3u);
            }
        }

        int32_t * row = ctrl_out + (size_t) s * GGML_GDP_TF_CTRL_STRIDE;
        row[0] = (int32_t) cell_id;
        row[1] = (int32_t) pending_len;
        row[2] = (int32_t) cur_len;
        row[3] = (int32_t) tape_in_bank;
        row[4] = (int32_t) tape_out_bank;
        row[5] = flags;
        row[6] = src_cell;
        row[7] = (int32_t) tree_ctrl;

        if (commit_cur) {
            tf = {};
        } else {
            tf.active       = (cur_len > 0u);
            tf.cell         = (int32_t) cell_id;
            tf.n_tokens     = cur_len;
            tf.pending_rb   = 0;
            tf.tape_bank    = (uint8_t) tape_out_bank;
            tf.pending_mask = 0;
        }
    }
}

//
// TREE1SEQ (N1/N2): parent-indexed GDN tree verify and accepted-path commit replay
//

const char * llama_memory_recurrent::tree1seq_unsupported() const {
    if (n_seq_max > 1) {
        return "hybrid/recurrent TREE1SEQ requires single-sequence context (n_seq_max == 1)";
    }
    if (is_empty()) {
        return nullptr;
    }
    if (gdn_replay_one) {
        return "one recurrent state per sequence (LLAMA_GDN_REPLAY_ONE) not supported by TREE1SEQ";
    }
    if (!tree1seq_arch_ok) {
        return "recurrent architecture not supported by TREE1SEQ (only Qwen3.5 / Qwen3-Next GDN)";
    }
    if (r_all != nullptr) {
        return "CONVGATHER recurrent layout not supported by TREE1SEQ";
    }
    if (hparams.ssm_d_conv != 4) {
        return "recurrent short-conv kernel size != 4";
    }
    if (gdp_tapefold && nano_hybrid_tree_on) {
        // Patch A: commit_cur (n_rs_seq == 0) would commit the last tree column's state
        return n_rs_seq == 0 ? "tapefold hybrid tree needs n_rs_seq > 0" : nullptr;
    }
    const uint32_t n_layer = hparams.n_layer();
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_l[il] == nullptr) {
            continue;
        }
        if (p_l[il] != nullptr) {
            if (!q4s_tree_on) {
                return "PLE conv state not supported by TREE1SEQ";
            }
            if (hparams.ple_conv_kernel < 1 || hparams.ple_ngram_size < 2 ||
                    hparams.ple_ngram_size > GGML_TREE1SEQ_MAX_DIL) {
                return "unsupported PLE dilated conv geometry for LLAMA_Q4S_TREE";
            }
            const uint64_t n_keep_p = (uint64_t) (hparams.ple_conv_kernel - 1) * (uint64_t) hparams.ple_ngram_size;
            if (n_keep_p == 0 || hparams.ple_conv_state() == 0 ||
                    hparams.ple_conv_state() % n_keep_p != 0 || p_l[il]->type != GGML_TYPE_F32) {
                return "unsupported PLE conv state layout for LLAMA_Q4S_TREE";
            }
        }
        const uint32_t sv = hparams.ssm_state_dim_l(il);
        if (sv != 16 && sv != 32 && sv != 64 && sv != 128) {
            return "GDN head dim not in {16, 32, 64, 128}";
        }
        const uint32_t d_inner = hparams.ssm_d_inner_l(il);
        if (d_inner == 0 || d_inner % sv != 0 || (uint64_t) hparams.n_embd_s(il) != (uint64_t) sv * d_inner) {
            return "unsupported GDN state shape";
        }
        if (r_l[il] == nullptr || hparams.n_embd_r(il) == 0 || hparams.n_embd_r(il) % (hparams.ssm_d_conv - 1) != 0) {
            return "unsupported conv state shape";
        }
    }
    return nullptr;
}

bool llama_memory_recurrent::tree1seq_arm(llama_seq_id seq, const int32_t * parent, int32_t n_cols) {
    tree1.erase(seq);
    if (tree1seq_unsupported() != nullptr || seq < 0 || (uint32_t) seq >= size || (uint32_t) seq >= n_seq_max) {
        return false;
    }
    if (parent == nullptr || n_cols < 1 || n_cols > GGML_TREE1SEQ_MAX_COLS || parent[0] != -1) {
        return false;
    }
    if (!ggml_tree1seq_plan_slots(parent, n_cols, GGML_TREE1SEQ_MAX_LIVE, nullptr, nullptr)) {
        return false;
    }
    if (gdp_tapefold && n_cols > GGML_GDP_TAPE_MAX_TOK) {
        return false;
    }
    tree1seq_state t;
    t.parent.assign(parent, parent + n_cols);
    t.depth.assign(n_cols, 0);
    int32_t n_root_branches = 0;
    for (int32_t c = 1; c < n_cols; ++c) {
        const int32_t p = parent[c];
        if (p < 0 || p >= c) {
            return false;
        }
        if (gdp_tapefold) {
            if (p != c - 1 && p != 0) {
                return false;
            }
            if (c > 1 && p == 0) {
                ++n_root_branches;
                if (n_root_branches > 1) {
                    return false; // tapefold hybrid tree supports at most 1 root branch
                }
            }
        }
        t.depth[c] = t.depth[p] + 1;
        if (t.depth[c] > GGML_TREE1SEQ_MAX_DEPTH) {
            return false;
        }
    }
    if (!gdp_tapefold && !ensure_tree_staging((uint32_t) n_cols, (uint32_t) n_cols, false)) {
        return false;
    }
    t.armed = true;
    tree1[seq] = std::move(t);
    return true;
}

bool llama_memory_recurrent::tree1seq_armed(llama_seq_id seq) const {
    const auto it = tree1.find(seq);
    return it != tree1.end() && it->second.armed;
}

uint32_t llama_memory_recurrent::tree1seq_armed_cols() const {
    uint32_t m = 0;
    for (const auto & [_, t] : tree1) {
        if (t.armed) {
            m = std::max<uint32_t>(m, (uint32_t) t.parent.size());
        }
    }
    return m;
}

const llama_memory_recurrent::tree1seq_state * llama_memory_recurrent::tree1seq_find_live(const llama_ubatch * ubatch) const {
    if (ubatch == nullptr || tree1.empty()) {
        return nullptr;
    }
    for (const auto & [_, t] : tree1) {
        if (t.live && ubatch->pos == t.ub_pos) {
            return &t;
        }
    }
    return nullptr;
}

bool llama_memory_recurrent::tree1seq_live(const llama_ubatch * ubatch) const {
    return tree1seq_find_live(ubatch) != nullptr;
}

uint32_t llama_memory_recurrent::tree1seq_live_cols(const llama_ubatch * ubatch) const {
    const auto * t = tree1seq_find_live(ubatch);
    return t != nullptr ? (uint32_t) t->parent.size() : 0u;
}

const int32_t * llama_memory_recurrent::tree1seq_live_parent(const llama_ubatch * ubatch) const {
    const auto * t = tree1seq_find_live(ubatch);
    return t != nullptr ? t->parent.data() : nullptr;
}

bool llama_memory_recurrent::tree1seq_live_need_s_base(const llama_ubatch * ubatch) const {
    const auto * t = tree1seq_find_live(ubatch);
    return t != nullptr && t->need_s_base;
}

int32_t llama_memory_recurrent::tree1seq_live_s_base_row(const llama_ubatch * ubatch) const {
    const auto * t = tree1seq_find_live(ubatch);
    return t != nullptr ? t->s_base_row : 0;
}

int32_t llama_memory_recurrent::tree1seq_live_r_base_row(const llama_ubatch * ubatch) const {
    const auto * t = tree1seq_find_live(ubatch);
    return t != nullptr ? t->r_base_row : 0;
}

ggml_tensor * llama_memory_recurrent::get_ingr_tree_l(int32_t il) const {
    if (il < 0 || (size_t) il >= ingr_tree_l.size()) {
        return nullptr;
    }
    return ingr_tree_l[il];
}

ggml_tensor * llama_memory_recurrent::get_s_tree_base_l(int32_t il) const {
    if (il < 0 || (size_t) il >= s_tree_base_l.size()) {
        return nullptr;
    }
    return s_tree_base_l[il];
}

ggml_tensor * llama_memory_recurrent::get_r_tree_l(int32_t il) const {
    if (il < 0 || (size_t) il >= r_tree_l.size()) {
        return nullptr;
    }
    return r_tree_l[il];
}

ggml_tensor * llama_memory_recurrent::get_p_tree_l(int32_t il) const {
    if (il < 0 || (size_t) il >= p_tree_l.size()) {
        return nullptr;
    }
    return p_tree_l[il];
}

bool llama_memory_recurrent::ensure_tree_staging(uint32_t n_cols, uint32_t n_seq_tokens, bool need_s_base) {
    if (is_empty()) {
        return true;
    }
    const uint32_t n_layer = hparams.n_layer();

    struct buft_cmp {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };

    auto alloc_pool = [&](
            const char * tag,
            uint32_t cap_val,
            tree_staging_bufs & pool,
            std::vector<ggml_tensor *> & vec,
            const std::vector<ggml_tensor *> & ref_l,
            const auto & make_tensor) -> bool {
        tree_staging_bufs next_pool;
        std::vector<ggml_tensor *> next_vec(n_layer, nullptr);

        std::map<ggml_backend_buffer_type_t, ggml_context_ptr, buft_cmp> ctx_map;
        auto get_ctx = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
            auto it = ctx_map.find(buft);
            if (it == ctx_map.end()) {
                ggml_init_params params = {
                    /*.mem_size   =*/ (size_t) (n_layer + 1) * ggml_tensor_overhead(),
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ggml_context * ctx = ggml_init(params);
                if (!ctx) {
                    LLAMA_LOG_ERROR("%s: TREE1SEQ: failed to create ggml context for %s staging\n", __func__, tag);
                    return nullptr;
                }
                ctx_map.emplace(buft, ctx);
                return ctx;
            }
            return it->second.get();
        };

        for (uint32_t il = 0; il < n_layer; ++il) {
            if (ref_l[il] == nullptr || ref_l[il]->buffer == nullptr) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(ref_l[il]->buffer);
            if (lazy_slot_state_on()) {
                if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft)) {
                    buft = ggml_backend_dev_buffer_type(dev);
                }
            }
            ggml_context * ctx = get_ctx(buft);
            if (!ctx) {
                return false;
            }
            next_vec[il] = make_tensor(ctx, il);
        }

        size_t total_bytes = 0;
        for (auto & [buft, ctx] : ctx_map) {
            const size_t need_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
            ggml_backend_buffer_t buf = nullptr;
            if (ctxs_bufs.no_alloc) {
                buf = ggml_backend_buft_alloc_buffer(buft, /*size=*/ 0);
                if (!buf) {
                    LLAMA_LOG_ERROR("%s: TREE1SEQ: failed to plan %s staging buffer on %s (%.2f MiB); refusing\n",
                            __func__, tag, ggml_backend_buft_name(buft), need_bytes / 1024.0 / 1024.0);
                    return false;
                }
                for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                    t->buffer = buf;
                }
                total_bytes += need_bytes;
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft);
                if (!buf) {
                    LLAMA_LOG_ERROR("%s: TREE1SEQ: failed to allocate %s staging buffer on %s (%.2f MiB); refusing\n",
                            __func__, tag, ggml_backend_buft_name(buft), need_bytes / 1024.0 / 1024.0);
                    return false;
                }
                ggml_backend_buffer_clear(buf, 0);
                total_bytes += ggml_backend_buffer_get_size(buf);
            }
            next_pool.ctxs.emplace_back(std::move(ctx));
            next_pool.bufs.emplace_back(buf);
        }

        pool = std::move(next_pool);
        vec  = std::move(next_vec);
        if (total_bytes > 0) {
            LLAMA_LOG_INFO("%s: TREE1SEQ %s staging buffer%s = %7.2f MiB (cap=%u)\n",
                    __func__, tag, ctxs_bufs.no_alloc ? " (planned)" : "",
                    total_bytes / 1024.0 / 1024.0, cap_val);
        }
        return true;
    };

    if (n_cols > tree_cap_cols) {
        const uint32_t cap = std::min<uint32_t>(GGML_TREE1SEQ_MAX_COLS, std::max<uint32_t>(16u, n_cols));
        if (!alloc_pool("ingr", cap, tree_ingr_bufs, ingr_tree_l, s_l, [&](ggml_context * ctx, uint32_t il) {
            const int64_t sv      = hparams.ssm_state_dim_l(il);
            const int64_t hv      = hparams.ssm_d_inner_l(il) / sv;
            const int64_t g_dim   = hparams.n_embd_head_kda > 0 ? sv : 1;
            const int64_t ingr_w  = ggml_gated_delta_net_ingr_width(sv, g_dim, /*emit_mode=*/ 2);
            ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ingr_w * hv, (int64_t) cap);
            ggml_format_name(t, "cache_ingr_tree_l%u", il);
            return t;
        })) {
            return false;
        }
        tree_cap_cols = cap;
    }

    if (need_s_base && s_tree_base_l.empty()) {
        if (!alloc_pool("s_base", 1u, tree_s_base_bufs, s_tree_base_l, s_l, [&](ggml_context * ctx, uint32_t il) {
            ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hparams.n_embd_s(il), 1);
            ggml_format_name(t, "cache_s_tree_base_l%u", il);
            return t;
        })) {
            return false;
        }
    }

    if (n_seq_tokens > tree_cap_nt) {
        const uint32_t cap = std::max<uint32_t>(16u, n_seq_tokens);
        const int64_t n_keep = (int64_t) hparams.ssm_d_conv - 1;
        if (!alloc_pool("conv", cap, tree_r_bufs, r_tree_l, r_l, [&](ggml_context * ctx, uint32_t il) {
            const int64_t conv_ch = (int64_t) hparams.n_embd_r(il) / n_keep;
            ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_keep + (int64_t) cap, conv_ch);
            ggml_format_name(t, "cache_r_tree_l%u", il);
            return t;
        })) {
            return false;
        }
        bool has_ple = false;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (p_l[il] != nullptr) {
                has_ple = true;
                break;
            }
        }
        if (has_ple) {
            const int64_t n_keep_p = (int64_t) (hparams.ple_conv_kernel - 1) * (int64_t) hparams.ple_ngram_size;
            const int64_t ple_ch   = (int64_t) hparams.ple_conv_state() / n_keep_p;
            if (!alloc_pool("ple_conv", cap, tree_p_bufs, p_tree_l, p_l, [&](ggml_context * ctx, uint32_t il) {
                ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_keep_p + (int64_t) cap, ple_ch);
                ggml_format_name(t, "cache_p_tree_l%u", il);
                return t;
            })) {
                return false;
            }
        }
        tree_cap_nt = cap;
    }

    return true;
}

bool llama_memory_recurrent::try_tree1seq_fast_commit(
        llama_context              * lctx,
        const tree1seq_state       & t,
        const int32_t              * path_cols,
        int32_t                      n,
        int64_t                      n_snap,
        bool                         preserve_ring,
        uint32_t                     b_new,
        bool                         has_ple,
        const std::vector<int32_t> & conv_idxs,
        const std::vector<int32_t> & p_conv_idxs) {
    GGML_UNUSED(preserve_ring);
    if (lctx == nullptr || is_empty() || hparams.wkv_head_size != 0 || hparams.n_embd_head_kda != 0 ||
            hparams.n_embd_head_la != 0 || hparams.mix_enabled) {
        return false;
    }
    if (n < 1 || n > 64 || n_snap < 1 || n_snap > 16) {
        return false;
    }

    const int64_t n_keep   = (int64_t) hparams.ssm_d_conv - 1;
    const int64_t n_keep_p = has_ple ? (int64_t) (hparams.ple_conv_kernel - 1) * (int64_t) hparams.ple_ngram_size : 0;
    if (n_keep < 1 || n_snap * n_keep > 64 || (has_ple && (n_keep_p < 1 || n_snap * n_keep_p > 256))) {
        return false;
    }

    const uint32_t n_layer = hparams.n_layer();
    ggml_tensor * first_s = nullptr;
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_l[il] != nullptr) {
            first_s = s_l[il];
            break;
        }
    }
    if (first_s == nullptr || first_s->buffer == nullptr || ggml_backend_buffer_is_host(first_s->buffer)) {
        return false;
    }

    ggml_backend_t be = lctx->sj_kvarn_backend(first_s->buffer);
    if (be == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!dev || !reg) {
        return false;
    }
    ggml_backend_buffer_type_t buft0 = ggml_backend_dev_buffer_type(dev);

    using fast_enabled_fn_t = bool (*)();
    using fast_conv_fn_t = bool (*)(
            ggml_backend_t, ggml_tensor * const *, ggml_tensor * const *,
            const uint32_t *, const uint32_t *, const uint8_t *, int,
            const uint32_t *, int, const int32_t *, int, const int32_t *, int);
    using fast_ssm_fn_t = bool (*)(
            ggml_backend_t, ggml_tensor * const *, const size_t *, ggml_tensor * const *, const size_t *,
            ggml_tensor * const *, ggml_tensor * const *, const size_t *, ggml_tensor * const *, const size_t *,
            const uint32_t *, const uint32_t *, int, const int32_t *, int, const uint32_t *, int, int, int, int);

    auto fast_enabled_fn = (fast_enabled_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_q4_gdn_fast_commit_enabled");
    auto fast_conv_fn    = (fast_conv_fn_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_q4_gdn_fast_commit_conv");
    auto fast_ssm_fn     = (fast_ssm_fn_t)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_q4_gdn_fast_commit_ssm");
    if (!fast_enabled_fn || !fast_conv_fn || !fast_ssm_fn || !fast_enabled_fn()) {
        return false;
    }

    ggml_backend_buffer_type_t ebuft0 = lazy_slot_state_on() ? llama_vmm_elastic_buft(dev) : nullptr;
    auto same_buft = [&](const ggml_tensor * x) {
        if (x == nullptr || x->buffer == nullptr || ggml_backend_buffer_is_host(x->buffer)) {
            return false;
        }
        ggml_backend_buffer_type_t bt = ggml_backend_buffer_get_type(x->buffer);
        return bt == buft0 || (ebuft0 != nullptr && bt == ebuft0);
    };
    auto conv_dst_type_ok = [](ggml_type tp) {
        return tp == GGML_TYPE_F32 || tp == GGML_TYPE_F16 || tp == GGML_TYPE_BF16;
    };

    const uint32_t K_all = n_rs_seq + 1;
    const bool replay_ring = gdn_replay && n_rs_seq > 0;
    const int32_t K_emit = replay_ring ? std::min<int32_t>(n, (int32_t) n_rs_seq) : 0;

    std::vector<ggml_tensor *> conv_dst_t, conv_src_t;
    std::vector<uint32_t>      conv_ch_v, conv_n_keep_v;
    std::vector<uint8_t>       conv_is_ple_v;

    std::vector<ggml_tensor *> ssm_s_in_t, ssm_ingr_t, ssm_s_out_t, ssm_s_ckpt_t, ssm_ingr_dst_t;
    std::vector<size_t>        ssm_s_in_off, ssm_ingr_off, ssm_s_ckpt_off, ssm_ingr_dst_off;
    std::vector<uint32_t>      ssm_hv_v, ssm_ingr_w_v;

    const int32_t ingr_w_tree = 2 * 128 + 2; // emit_mode=2 scalar gate: k[128], v[128], g, beta
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_l[il] == nullptr) {
            continue;
        }
        if (hparams.ssm_state_dim_l(il) != 128 || s_l[il]->type != GGML_TYPE_F32) {
            return false;
        }
        if (il >= ingr_tree_l.size() || !same_buft(ingr_tree_l[il]) || ingr_tree_l[il]->type != GGML_TYPE_F32 ||
                !same_buft(s_l[il]) || !same_buft(r_l[il]) ||
                il >= r_tree_l.size() || !same_buft(r_tree_l[il]) ||
                !conv_dst_type_ok(r_l[il]->type) || r_tree_l[il]->type != GGML_TYPE_F32) {
            return false;
        }
        for (int32_t d = 0; d < n; ++d) {
            if (path_cols[d] < 0 || (int64_t) path_cols[d] >= ingr_tree_l[il]->ne[1]) {
                return false;
            }
        }
        const uint32_t hv = hparams.ssm_d_inner_l(il) / 128u;
        if (hv == 0 || (int64_t) hparams.n_embd_s(il) != (int64_t) hv * 128 * 128 ||
                ingr_tree_l[il]->ne[0] != (int64_t) ingr_w_tree * (int64_t) hv) {
            return false;
        }
        ggml_tensor * sin = nullptr;
        size_t sin_off = 0;
        if (t.need_s_base) {
            if (il >= s_tree_base_l.size() || !same_buft(s_tree_base_l[il]) || s_tree_base_l[il]->type != GGML_TYPE_F32) {
                return false;
            }
            sin = s_tree_base_l[il];
        } else {
            if (t.s_base_row < 0 || (int64_t) t.s_base_row >= s_l[il]->ne[1]) {
                return false;
            }
            sin = s_l[il];
            sin_off = (size_t) t.s_base_row * s_l[il]->nb[1];
        }

        if (replay_ring) {
            if (il >= s_ckpt_l.size() || il >= ingr_l.size() ||
                    !same_buft(s_ckpt_l[il]) || !same_buft(ingr_l[il]) ||
                    s_ckpt_l[il]->type != GGML_TYPE_F32 || ingr_l[il]->type != GGML_TYPE_F32 ||
                    (int64_t) hparams.n_embd_s_ingredient(il) != (int64_t) ingr_w_tree * (int64_t) hv) {
                return false;
            }
            ssm_s_ckpt_t.push_back(s_ckpt_l[il]);
            ssm_s_ckpt_off.push_back((size_t) t.cell_id * s_ckpt_l[il]->nb[1]);
            ssm_ingr_dst_t.push_back(ingr_l[il]);
            ssm_ingr_dst_off.push_back((size_t) t.cell_id * ingr_l[il]->nb[1]);
        }

        ssm_s_in_t.push_back(sin);
        ssm_s_in_off.push_back(sin_off);
        ssm_ingr_t.push_back(ingr_tree_l[il]);
        ssm_ingr_off.push_back(0);
        ssm_s_out_t.push_back(s_l[il]);
        ssm_hv_v.push_back(hv);
        ssm_ingr_w_v.push_back((uint32_t) ingr_w_tree);

        const uint32_t conv_ch = (uint32_t) (hparams.n_embd_r(il) / n_keep);
        if (conv_ch == 0 || r_tree_l[il]->ne[1] != (int64_t) conv_ch ||
                r_l[il]->ne[0] != (int64_t) hparams.n_embd_r(il)) {
            return false;
        }
        conv_dst_t.push_back(r_l[il]);
        conv_src_t.push_back(r_tree_l[il]);
        conv_ch_v.push_back(conv_ch);
        conv_n_keep_v.push_back((uint32_t) n_keep);
        conv_is_ple_v.push_back(0);

        if (p_l[il] != nullptr) {
            if (il >= p_tree_l.size() || !same_buft(p_l[il]) || !same_buft(p_tree_l[il]) ||
                    !conv_dst_type_ok(p_l[il]->type) || p_tree_l[il]->type != GGML_TYPE_F32 ||
                    n_keep_p < 1) {
                return false;
            }
            const uint32_t ple_ch = (uint32_t) (hparams.ple_conv_state() / n_keep_p);
            if (ple_ch == 0 || p_tree_l[il]->ne[1] != (int64_t) ple_ch ||
                    p_l[il]->ne[0] != (int64_t) hparams.ple_conv_state()) {
                return false;
            }
            conv_dst_t.push_back(p_l[il]);
            conv_src_t.push_back(p_tree_l[il]);
            conv_ch_v.push_back(ple_ch);
            conv_n_keep_v.push_back((uint32_t) n_keep_p);
            conv_is_ple_v.push_back(1);
        }
    }

    if (ssm_s_in_t.empty()) {
        return false;
    }

    std::vector<uint32_t> conv_dst_rows((size_t) n_snap);
    for (int64_t g = 0; g < n_snap; ++g) {
        const uint32_t plane = n_rs_seq == 0 ? 0u : (rs_ring ? (b_new + (uint32_t) g) % K_all : (uint32_t) g);
        conv_dst_rows[(size_t) g] = plane * size + (uint32_t) t.cell_id;
    }

    std::vector<uint32_t> ssm_snap_rows;
    if (n_rs_seq == 0 || gdn_replay) {
        ssm_snap_rows.push_back((uint32_t) t.cell_id);
    } else {
        ssm_snap_rows.assign(conv_dst_rows.begin(), conv_dst_rows.end());
    }
    for (const uint32_t row : ssm_snap_rows) {
        if ((int64_t) row >= ssm_s_out_t[0]->ne[1]) {
            return false;
        }
    }
    for (const uint32_t row : conv_dst_rows) {
        if ((int64_t) row >= conv_dst_t[0]->ne[1]) {
            return false;
        }
    }

    // Run conv gather/commit first (r_tree_l/p_tree_l are disjoint from r_l/p_l), then SSM commit.
    if (!fast_conv_fn(
            be,
            conv_dst_t.data(), conv_src_t.data(),
            conv_ch_v.data(), conv_n_keep_v.data(), conv_is_ple_v.data(), (int) conv_dst_t.size(),
            conv_dst_rows.data(), (int) n_snap,
            conv_idxs.data(), (int) conv_idxs.size(),
            p_conv_idxs.empty() ? nullptr : p_conv_idxs.data(), (int) p_conv_idxs.size())) {
        return false;
    }

    const int k_ckpt_step = replay_ring ? (n > K_emit ? (n - K_emit - 1) : -2) : -1;
    if (!fast_ssm_fn(
            be,
            ssm_s_in_t.data(), ssm_s_in_off.data(),
            ssm_ingr_t.data(), ssm_ingr_off.data(),
            ssm_s_out_t.data(),
            replay_ring ? ssm_s_ckpt_t.data() : nullptr,
            replay_ring ? ssm_s_ckpt_off.data() : nullptr,
            replay_ring ? ssm_ingr_dst_t.data() : nullptr,
            replay_ring ? ssm_ingr_dst_off.data() : nullptr,
            ssm_hv_v.data(), ssm_ingr_w_v.data(), (int) ssm_s_in_t.size(),
            path_cols, n,
            ssm_snap_rows.data(), (int) ssm_snap_rows.size(),
            k_ckpt_step, K_emit, /*ingr_off_b=*/ 2 * 128 + 1)) {
        GGML_ABORT("fast TREE1SEQ SSM commit failed after conv commit");
    }

    ggml_backend_synchronize(be);
    return true;
}

bool llama_memory_recurrent::tree1seq_commit(llama_context * lctx, llama_seq_id seq, const int32_t * path_cols, int32_t n) {
    auto it = tree1.find(seq);
    if (it == tree1.end() || !it->second.recorded || ctxs_bufs.no_alloc || lctx == nullptr || n < 1 || path_cols == nullptr || path_cols[0] != 0) {
        return false;
    }
    const int32_t n_cols = (int32_t) it->second.parent.size();
    for (int32_t d = 1; d < n; ++d) {
        if (path_cols[d] <= 0 || path_cols[d] >= n_cols || it->second.parent[path_cols[d]] != path_cols[d - 1]) {
            return false;
        }
    }

    const tree1seq_state t = std::move(it->second);
    tree1.erase(it);

    if (is_empty()) {
        cells[t.cell_id].pos = t.pos0 + n - 1;
        cells[t.cell_id].src = t.cell_id;
        return true;
    }

    if (gdp_tapefold) {
        // Patch B: verify the tapefold kernel ran this exact tree step
        if (seq < 0 || (size_t) seq >= gdp_tf.size() || !gdp_tf[seq].active || n > GGML_GDP_TAPE_MAX_TOK ||
                gdp_tf[seq].n_tokens != (uint32_t) t.parent.size()) {
            return false;
        }
        uint8_t mask = 0u;
        for (int32_t d = 0; d < n; ++d) {
            if (path_cols[d] < 0 || path_cols[d] >= GGML_GDP_TAPE_MAX_TOK) {
                return false;
            }
            mask |= (uint8_t) (1u << path_cols[d]);
        }
        auto & tf = gdp_tf[seq];
        tf.pending_mask = mask;
        tf.pending_rb   = tf.n_tokens > (uint32_t) n ? (tf.n_tokens - (uint32_t) n) : 0u;
        cells[t.cell_id].pos = t.pos0 + n - 1;
        cells[t.cell_id].src = t.cell_id;
        if ((size_t) seq < rs_valid.size()) {
            rs_valid[seq] = 0;
        }
        return true;
    }

    lctx->synchronize();

    const uint32_t n_layer = hparams.n_layer();
    uint32_t n_active = 0;
    bool     has_ple  = false;
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_l[il] != nullptr) {
            n_active++;
        }
        if (p_l[il] != nullptr) {
            has_ple = true;
        }
    }
    if (n_active == 0) {
        cells[t.cell_id].pos = t.pos0 + n - 1;
        cells[t.cell_id].src = t.cell_id;
        return true;
    }

    const uint32_t K_all         = n_rs_seq + 1;
    const int64_t  n_snap        = n_rs_seq > 0 ? std::min<int64_t>(n, (int64_t) K_all) : 1;
    const int32_t  src0_cell     = t.s_base_row % (int32_t) size;
    const bool     preserve_ring = rs_ring && t.t_tree0 == 0 && cells[t.cell_id].pos >= 0 && src0_cell == t.cell_id && n < (int32_t) K_all;
    const uint32_t b_new         = preserve_ring
        ? (rs_base[src0_cell] + rs_idx[seq] + K_all - (uint32_t) n) % K_all
        : 0u;

    const int64_t n_keep   = (int64_t) hparams.ssm_d_conv - 1;
    const int64_t n_r_cols = n_keep + (int64_t) t.n_seq_tokens;
    std::vector<int32_t> conv_idxs((size_t) (n_keep * n_snap));
    for (int64_t g = 0; g < n_snap; ++g) {
        const int32_t d_end = n - 1 - (int32_t) g;
        for (int64_t j = 0; j < n_keep; ++j) {
            const int32_t step = d_end - (int32_t) (n_keep - 1) + (int32_t) j;
            const int32_t col_idx = step >= 0
                ? (int32_t) (n_keep + (int64_t) t.t_tree0) + path_cols[step]
                : (int32_t) (n_keep + (int64_t) t.t_tree0) + step;
            GGML_ASSERT(col_idx >= 0 && col_idx < n_r_cols);
            conv_idxs[(size_t) (g * n_keep + j)] = col_idx;
        }
    }

    const int64_t n_keep_p = has_ple ? (int64_t) (hparams.ple_conv_kernel - 1) * (int64_t) hparams.ple_ngram_size : 0;
    const int64_t n_p_cols = n_keep_p + (int64_t) t.n_seq_tokens;
    std::vector<int32_t> p_conv_idxs;
    if (has_ple) {
        p_conv_idxs.resize((size_t) (n_keep_p * n_snap));
        for (int64_t g = 0; g < n_snap; ++g) {
            const int32_t d_end = n - 1 - (int32_t) g;
            for (int64_t j = 0; j < n_keep_p; ++j) {
                const int32_t step = d_end - (int32_t) (n_keep_p - 1) + (int32_t) j;
                const int32_t col_idx = step >= 0
                    ? (int32_t) (n_keep_p + (int64_t) t.t_tree0) + path_cols[step]
                    : (int32_t) (n_keep_p + (int64_t) t.t_tree0) + step;
                GGML_ASSERT(col_idx >= 0 && col_idx < n_p_cols);
                p_conv_idxs[(size_t) (g * n_keep_p + j)] = col_idx;
            }
        }
    }

    if (!try_tree1seq_fast_commit(lctx, t, path_cols, n, n_snap, preserve_ring, b_new, has_ple, conv_idxs, p_conv_idxs)) {
        const size_t max_nodes = std::max<size_t>(1024, (size_t) n_active * (48 + 6 * (size_t) K_all) + 128);
        const size_t ctx_bytes = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        std::vector<uint8_t> ctx_buf(ctx_bytes);
        ggml_init_params gparams = {
            /*.mem_size   =*/ ctx_buf.size(),
            /*.mem_buffer =*/ ctx_buf.data(),
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_ptr(ggml_init(gparams));
        ggml_context * ctx = ctx_ptr.get();
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to create ggml context for TREE1SEQ commit\n", __func__);
            return false;
        }

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

        ggml_tensor * t_path_cols = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        ggml_set_input(t_path_cols);
        ggml_set_name(t_path_cols, "tree1seq_commit_path");

        ggml_tensor * t_s_base_row = nullptr;
        if (!t.need_s_base) {
            t_s_base_row = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            ggml_set_input(t_s_base_row);
            ggml_set_name(t_s_base_row, "tree1seq_commit_s_base_row");
        }

        ggml_tensor * t_conv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_keep * n_snap);
        ggml_set_input(t_conv_idxs);
        ggml_set_name(t_conv_idxs, "tree1seq_commit_conv_idxs");

        ggml_tensor * t_p_conv_idxs = nullptr;
        if (has_ple) {
            t_p_conv_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_keep_p * n_snap);
            ggml_set_input(t_p_conv_idxs);
            ggml_set_name(t_p_conv_idxs, "tree1seq_commit_p_conv_idxs");
        }

        for (uint32_t il = 0; il < n_layer; ++il) {
            if (s_l[il] == nullptr) {
                continue;
            }
            GGML_ASSERT(il < ingr_tree_l.size() && ingr_tree_l[il] != nullptr);
            GGML_ASSERT(r_l[il] != nullptr && il < r_tree_l.size() && r_tree_l[il] != nullptr);

            const int64_t sv         = hparams.ssm_state_dim_l(il);
            const int64_t hv         = hparams.ssm_d_inner_l(il) / sv;
            const int64_t g_dim      = hparams.n_embd_head_kda > 0 ? sv : 1;
            const int64_t ingr_w     = ggml_gated_delta_net_ingr_width(sv, g_dim, /*emit_mode=*/ 2);
            const int64_t ingr_row   = ingr_w * hv;
            const int64_t n_embd_s   = hparams.n_embd_s(il);
            const int64_t attn_elems = sv * hv * n;
            const size_t  es         = sizeof(float);

            ggml_tensor * ingr_sel = ggml_get_rows(ctx, ingr_tree_l[il], t_path_cols); // [ingr_row, n] F32
            auto comp = [&](int64_t ne0, int64_t off) {
                return ggml_cont(ctx, ggml_view_4d(ctx, ingr_sel, ne0, hv, n, 1,
                        (size_t) ingr_w * es, (size_t) ingr_row * es, (size_t) n * ingr_row * es,
                        (size_t) off * es));
            };
            ggml_tensor * k_p = comp(sv, 0);
            ggml_tensor * v_p = comp(sv, sv);
            ggml_tensor * g_p = comp(g_dim, 2 * sv);
            ggml_tensor * b_p = comp(1, 2 * sv + g_dim);

            ggml_tensor * s_base = nullptr;
            if (t.need_s_base) {
                GGML_ASSERT(il < s_tree_base_l.size() && s_tree_base_l[il] != nullptr);
                s_base = ggml_reshape_4d(ctx, s_tree_base_l[il], sv, sv, hv, 1);
            } else {
                ggml_tensor * s_row = ggml_get_rows(ctx, s_l[il], t_s_base_row);
                s_base = ggml_reshape_4d(ctx, s_row, sv, sv, hv, 1);
            }

            if (n_rs_seq == 0) {
                ggml_tensor * gdn_rep = ggml_gated_delta_net(ctx, k_p, k_p, v_p, g_p, b_p, s_base, /*K=*/ 1, /*emit_mode=*/ 0);
                ggml_tensor * s_final = ggml_view_1d(ctx, gdn_rep, n_embd_s, (size_t) attn_elems * es);
                ggml_tensor * s_dst   = ggml_view_1d(ctx, s_l[il], n_embd_s, (size_t) t.cell_id * s_l[il]->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, s_final, s_dst));
            } else if (gdn_replay) {
                const int64_t ingr_r_row     = hparams.n_embd_s_ingredient(il);
                const int32_t emit_mode_ring = ingr_r_row == 4 * sv * hv ? 1 : llama_gdn_ingr_emit_mode();
                const int64_t K_emit         = std::min<int64_t>(n, (int64_t) n_rs_seq);
                const int64_t ingr_elems     = ingr_r_row * K_emit;
                const int64_t ingr_region    = ggml_gated_delta_net_ingr_region(sv, g_dim, hv, 1, K_emit, emit_mode_ring);
                GGML_ASSERT(ingr_region >= ingr_elems);

                ggml_tensor * gdn_rep = ggml_gated_delta_net(ctx, k_p, k_p, v_p, g_p, b_p, s_base, (int32_t) K_emit, emit_mode_ring);

                ggml_tensor * ingr_src = ggml_view_1d(ctx, gdn_rep, ingr_elems, (size_t) attn_elems * es);
                ggml_tensor * ingr_dst = ggml_view_1d(ctx, ingr_l[il], ingr_elems, (size_t) t.cell_id * ingr_l[il]->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, ingr_src, ingr_dst));

                ggml_tensor * s_ckpt_src = n > K_emit
                    ? ggml_view_1d(ctx, gdn_rep, n_embd_s, (size_t) (attn_elems + ingr_region + n_embd_s) * es)
                    : ggml_reshape_1d(ctx, s_base, n_embd_s);
                ggml_tensor * s_ckpt_dst = ggml_view_1d(ctx, s_ckpt_l[il], n_embd_s, (size_t) t.cell_id * s_ckpt_l[il]->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, s_ckpt_src, s_ckpt_dst));

                ggml_tensor * s_final = ggml_view_1d(ctx, gdn_rep, n_embd_s, (size_t) (attn_elems + ingr_region) * es);
                ggml_tensor * s_dst   = ggml_view_1d(ctx, s_l[il], n_embd_s, (size_t) t.cell_id * s_l[il]->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, s_final, s_dst));
            } else {
                ggml_tensor * gdn_rep = ggml_gated_delta_net(ctx, k_p, k_p, v_p, g_p, b_p, s_base, (int32_t) n_snap, /*emit_mode=*/ 0);
                for (int64_t g = 0; g < n_snap; ++g) {
                    const uint32_t plane = rs_ring ? (b_new + (uint32_t) g) % K_all : (uint32_t) g;
                    const int64_t  row   = (int64_t) plane * (int64_t) size + t.cell_id;
                    ggml_tensor * snap_src = ggml_view_1d(ctx, gdn_rep, n_embd_s, (size_t) (attn_elems + g * n_embd_s) * es);
                    ggml_tensor * snap_dst = ggml_view_1d(ctx, s_l[il], n_embd_s, (size_t) row * s_l[il]->nb[1]);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, snap_src, snap_dst));
                }
            }

            // N2 conv commit: gather the 3-tap windows along the accepted path into r_l[il]
            const int64_t n_embd_r = hparams.n_embd_r(il);
            const int64_t conv_ch  = n_embd_r / n_keep;
            GGML_ASSERT(r_tree_l[il]->ne[0] >= n_r_cols && r_tree_l[il]->ne[1] == conv_ch);
            ggml_tensor * r_view = ggml_view_2d(ctx, r_tree_l[il], n_r_cols, conv_ch, r_tree_l[il]->nb[1], 0);
            ggml_tensor * r_t    = ggml_cont(ctx, ggml_transpose(ctx, r_view)); // [conv_ch, n_r_cols]
            ggml_tensor * r_sel  = ggml_get_rows(ctx, r_t, t_conv_idxs);       // [conv_ch, n_keep * n_snap]
            ggml_tensor * r_sel3 = ggml_reshape_3d(ctx, r_sel, conv_ch, n_keep, n_snap);
            ggml_tensor * r_out3 = ggml_cont(ctx, ggml_permute(ctx, r_sel3, 1, 0, 2, 3)); // [n_keep, conv_ch, n_snap]
            for (int64_t g = 0; g < n_snap; ++g) {
                const uint32_t plane = n_rs_seq == 0 ? 0u : (rs_ring ? (b_new + (uint32_t) g) % K_all : (uint32_t) g);
                const int64_t  row   = (int64_t) plane * (int64_t) size + t.cell_id;
                ggml_tensor * r_src_g = ggml_view_1d(ctx, r_out3, n_embd_r, (size_t) (g * n_embd_r) * es);
                ggml_tensor * r_dst_g = ggml_view_1d(ctx, r_l[il], n_embd_r, (size_t) row * r_l[il]->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, r_src_g, r_dst_g));
            }

            // LLAMA_Q4S_TREE stage 1: commit PLE dilated-conv history along the accepted path into p_l[il]
            if (p_l[il] != nullptr) {
                GGML_ASSERT(il < p_tree_l.size() && p_tree_l[il] != nullptr && t_p_conv_idxs != nullptr);
                const int64_t n_embd_p = (int64_t) hparams.ple_conv_state();
                const int64_t ple_ch   = n_embd_p / n_keep_p;
                GGML_ASSERT(p_tree_l[il]->ne[0] >= n_p_cols && p_tree_l[il]->ne[1] == ple_ch);
                ggml_tensor * p_view = ggml_view_2d(ctx, p_tree_l[il], n_p_cols, ple_ch, p_tree_l[il]->nb[1], 0);
                ggml_tensor * p_t    = ggml_cont(ctx, ggml_transpose(ctx, p_view)); // [ple_ch, n_p_cols]
                ggml_tensor * p_sel  = ggml_get_rows(ctx, p_t, t_p_conv_idxs);     // [ple_ch, n_keep_p * n_snap]
                ggml_tensor * p_sel3 = ggml_reshape_3d(ctx, p_sel, ple_ch, n_keep_p, n_snap);
                ggml_tensor * p_out3 = ggml_cont(ctx, ggml_permute(ctx, p_sel3, 1, 0, 2, 3)); // [n_keep_p, ple_ch, n_snap]
                for (int64_t g = 0; g < n_snap; ++g) {
                    const uint32_t plane = n_rs_seq == 0 ? 0u : (rs_ring ? (b_new + (uint32_t) g) % K_all : (uint32_t) g);
                    const int64_t  row   = (int64_t) plane * (int64_t) size + t.cell_id;
                    ggml_tensor * p_src_g = ggml_view_1d(ctx, p_out3, n_embd_p, (size_t) (g * n_embd_p) * es);
                    ggml_tensor * p_dst_g = ggml_view_1d(ctx, p_l[il], n_embd_p, (size_t) row * p_l[il]->nb[1]);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, p_src_g, p_dst_g));
                }
            }
        }

        ggml_backend_sched_t sched = lctx->get_tree_commit_sched(max_nodes);
        if (sched == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to create TREE1SEQ commit scheduler\n", __func__);
            return false;
        }
        ggml_backend_sched_reset(sched);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            ggml_backend_sched_reset(sched);
            LLAMA_LOG_ERROR("%s: failed to allocate TREE1SEQ commit graph\n", __func__);
            return false;
        }

        ggml_backend_tensor_set(t_path_cols, path_cols, 0, (size_t) n * sizeof(int32_t));
        if (t_s_base_row != nullptr) {
            const int32_t row = t.s_base_row;
            ggml_backend_tensor_set(t_s_base_row, &row, 0, sizeof(int32_t));
        }
        ggml_backend_tensor_set(t_conv_idxs, conv_idxs.data(), 0, conv_idxs.size() * sizeof(int32_t));
        if (t_p_conv_idxs != nullptr) {
            ggml_backend_tensor_set(t_p_conv_idxs, p_conv_idxs.data(), 0, p_conv_idxs.size() * sizeof(int32_t));
        }

        const ggml_status status = ggml_backend_sched_graph_compute(sched, gf);
        ggml_backend_sched_reset(sched);
        if (status != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: TREE1SEQ commit graph failed (status %d)\n", __func__, (int) status);
            return false;
        }
    }

    cells[t.cell_id].pos    = t.pos0 + n - 1;
    cells[t.cell_id].src    = t.cell_id;
    cells[t.cell_id].rs_max = n_rs_seq > 0 && (uint32_t) n <= K_all ? (uint32_t) (n - 1) : 0u;
    if (n_rs_seq > 0) {
        if (gdn_replay) {
            replay_len[seq] = 0;
            ckpt_span[seq]  = (uint32_t) std::min<int64_t>(n, (int64_t) n_rs_seq);
            s_stale[seq]    = 0;
            rs_valid[seq]   = (uint32_t) (n_snap - 1);
            rs_idx[seq]     = 0;
            rs_keep_n[seq]  = 0;
        } else if (rs_ring) {
            rs_base[t.cell_id] = b_new;
            rs_idx[seq]        = 0;
            rs_keep_n[seq]     = 0;
            if (preserve_ring) {
                const uint64_t grown = (uint64_t) rs_valid[seq] + (uint64_t) n;
                rs_valid[seq] = grown > n_rs_seq ? n_rs_seq : (uint32_t) grown;
            } else {
                rs_valid[seq] = (uint32_t) (n_snap - 1);
            }
        } else {
            rs_idx[seq]    = 0;
            rs_keep_n[seq] = 0;
            rs_valid[seq]  = (uint32_t) (n_snap - 1);
        }
    }

    if ((size_t) t.cell_id < fast_s_plane.size() && !preserve_ring) {
        fast_s_plane[t.cell_id] = 0;
    }
    if ((size_t) seq < fast_verify.size()) {
        fast_verify[seq] = {};
    }

    return true;
}

bool llama_memory_recurrent_context::tree1seq_live(const llama_ubatch * ubatch) const {
    return !is_full && mem != nullptr && mem->tree1seq_live(ubatch);
}

uint32_t llama_memory_recurrent_context::get_tree_n_cols(const llama_ubatch * ubatch) const {
    return !is_full && mem != nullptr ? mem->tree1seq_live_cols(ubatch) : 0u;
}

const int32_t * llama_memory_recurrent_context::get_tree_parent(const llama_ubatch * ubatch) const {
    return !is_full && mem != nullptr ? mem->tree1seq_live_parent(ubatch) : nullptr;
}

bool llama_memory_recurrent_context::tree1seq_need_s_base(const llama_ubatch * ubatch) const {
    return !is_full && mem != nullptr && mem->tree1seq_live_need_s_base(ubatch);
}

int32_t llama_memory_recurrent_context::tree1seq_s_base_row(const llama_ubatch * ubatch) const {
    return !is_full && mem != nullptr ? mem->tree1seq_live_s_base_row(ubatch) : 0;
}

int32_t llama_memory_recurrent_context::tree1seq_r_base_row(const llama_ubatch * ubatch) const {
    return !is_full && mem != nullptr ? mem->tree1seq_live_r_base_row(ubatch) : 0;
}

ggml_tensor * llama_memory_recurrent_context::get_ingr_tree_l(int32_t il) const {
    return mem != nullptr ? mem->get_ingr_tree_l(il) : nullptr;
}

ggml_tensor * llama_memory_recurrent_context::get_s_tree_base_l(int32_t il) const {
    return mem != nullptr ? mem->get_s_tree_base_l(il) : nullptr;
}

ggml_tensor * llama_memory_recurrent_context::get_r_tree_l(int32_t il) const {
    return mem != nullptr ? mem->get_r_tree_l(il) : nullptr;
}

ggml_tensor * llama_memory_recurrent_context::get_p_tree_l(int32_t il) const {
    return mem != nullptr ? mem->get_p_tree_l(il) : nullptr;
}

bool llama_memory_recurrent::ahead_can_stage(llama_seq_id seq_id, llama_pos base_pos) const {
    if (!is_empty() || seq_id != 0 || base_pos < 0 || (uint32_t) seq_id >= size) {
        return false;
    }
    const int32_t tail_id = cells[seq_id].tail;
    if (base_pos == 0) {
        return tail_id < 0 && used == 0;
    }
    if (tail_id < 0 || (uint32_t) tail_id >= size) {
        return false;
    }
    const auto & cell = cells[tail_id];
    return cell.seq_id.size() == 1 && cell.has_seq_id(seq_id) && cell.pos == base_pos - 1;
}

bool llama_memory_recurrent::ahead_commit_rows(llama_seq_id seq_id, llama_pos base_pos, int32_t total) {
    if (total < 1 || !ahead_can_stage(seq_id, base_pos)) {
        return false;
    }
    const llama_pos new_pos = base_pos + total - 1;
    if (base_pos == 0) {
        cells[0].pos = new_pos;
        cells[0].src = 0;
        cells[0].seq_id.clear();
        cells[0].seq_id.insert(seq_id);
        cells[seq_id].tail = 0;
        head = 0;
        n    = 1;
        used = 1;
    } else {
        const int32_t tail_id = cells[seq_id].tail;
        cells[tail_id].pos = new_pos;
        cells[tail_id].src = tail_id;
    }
    return true;
}
