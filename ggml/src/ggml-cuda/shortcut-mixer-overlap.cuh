#pragma once

// [SHORTCUT-MIXER-OVERLAP] Full-mixer second-stream overlap for shortcut-MoE architectures.
//
// On shortcut-MoE models where routed experts read a pre-mixer residual (independent of the
// sequence mixer), each MoE layer has two completely disjoint subgraphs starting from the
// pre-layer residual S_in:
//   - Stream 1 (aux):  pre-mixer read/norm -> entire attention / linear-attention mixer
//                      (including its cache stores) -> post-mixer residual S_mid
//                      -> shared-expert read/norm -> shared expert (ffn_shexp-<il>)
//   - Stream 0 (main): shortcut read/norm -> router -> host expert-ID lookup / PCIe miss DMA
//                      / CPU split -> routed experts (MUL_MAT_ID) -> post-routed norm
//                      -> latent up-projection
//   - Join on Stream 0 immediately before ADD(ffn_shexp, routed_out) and post-FFN residual write.
//
// Active ONLY during decode/verify (1 <= T <= 8) on cards with >= 15.5 GiB effective VRAM
// (kept OFF on <= 12 GiB cards to preserve VRAM headroom). Default ON with kill switch
// GGML_CUDA_SHORTCUT_MIXER_OVERLAP=0 (or LLAMA_DEFAULTS=legacy / GGML_CUDA_Q4_AUX_STREAM=0).
// Purely DAG-discovered and hazard-validated: zero model-specific assumptions, bit-exact greedy parity.

#include "common.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static constexpr int64_t GGML_CUDA_SHORTCUT_MIXER_MAX_ROWS     = 8;
static constexpr size_t  GGML_CUDA_SHORTCUT_MIXER_MIN_VRAM_MIB = 15360; // >= 15 GiB (~16 GB+ cards; OFF on <= 12 GB)

static inline bool ggml_cuda_shortcut_mixer_env_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_SHORTCUT_MIXER_OVERLAP");
        if (e != nullptr && e[0] != '\0') {
            if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 ||
                std::strcmp(e, "false") == 0 || std::strcmp(e, "no") == 0) {
                return false;
            }
            return std::atoi(e) != 0 || std::strcmp(e, "on") == 0 ||
                   std::strcmp(e, "true") == 0 || std::strcmp(e, "yes") == 0;
        }
        return !ggml_defaults_legacy();
    }();
    return on;
}

static inline bool ggml_cuda_shortcut_mixer_vram_ok(int device) {
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const auto & dinfo = ggml_cuda_info().devices[device];
    const int phys = dinfo.physical_device;
    if (phys < 0 || phys >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    static std::atomic<size_t> phys_total_b[GGML_CUDA_MAX_DEVICES] = {};
    size_t total_b = phys_total_b[phys].load(std::memory_order_relaxed);
    if (total_b == 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, phys) == cudaSuccess) {
            total_b = prop.totalGlobalMem;
            phys_total_b[phys].store(total_b, std::memory_order_relaxed);
        }
    }
    if (total_b == 0) {
        return false;
    }
    size_t free_b = total_b;
    ggml_cuda_vram_cap_adjust(phys, &free_b, &total_b);
    if (dinfo.physical_share_count > 1) {
        total_b /= (size_t) dinfo.physical_share_count;
    }
    return (total_b >> 20) >= GGML_CUDA_SHORTCUT_MIXER_MIN_VRAM_MIB;
}

static inline bool ggml_cuda_shortcut_mixer_overlap_enabled(int device, bool aux_stream_on) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) device; (void) aux_stream_on;
    return false;
#else
    if (!aux_stream_on || !ggml_cuda_shortcut_mixer_env_enabled()) {
        return false;
    }
    const int cc = (device >= 0 && device < ggml_cuda_info().device_count)
        ? ggml_cuda_info().devices[device].cc : 0;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    return ggml_cuda_shortcut_mixer_vram_ok(device);
#endif
}

struct ggml_cuda_shortcut_mixer_group {
    std::vector<int>                 nodes;      // ascending graph indices in the mixer+shexp branch
    std::vector<const ggml_tensor *> ext;        // external inputs read by the branch (for alloc_dep)
    int                              shexp_idx = -1;
    int                              insert_at = -1; // expected front index of M_il after reordering
    int                              split_at  = -1; // original node index before which M_il is placed
    int                              join_idx  = -1; // ADD(shexp, routed_out)
};

static inline const ggml_tensor * ggml_cuda_sm_root(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static inline bool ggml_cuda_sm_is_view_or_noop(const ggml_tensor * t) {
    return t == nullptr || t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW ||
           t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

static inline bool ggml_cuda_sm_is_mixer_op(enum ggml_op op) {
    return op == GGML_OP_GDP_NET || op == GGML_OP_GATED_DELTA_NET ||
           op == GGML_OP_SSM_CONV || op == GGML_OP_SPARSE_MQA ||
           op == GGML_OP_FLASH_ATTN_EXT || op == GGML_OP_LIGHTNING_INDEXER;
}

static inline bool ggml_cuda_sm_is_routed_forbidden(enum ggml_op op) {
    return op == GGML_OP_MOE_OG_SLOTS || op == GGML_OP_MUL_MAT_ID ||
           op == GGML_OP_MUL_MAT_HILO_ID;
}

// Target buffer mutated by a side-effecting op (CPY / SET_ROWS / in-place view op), or nullptr.
static inline const ggml_tensor * ggml_cuda_sm_write_target_root(const ggml_tensor * t) {
    if (t == nullptr || ggml_cuda_sm_is_view_or_noop(t)) {
        return nullptr;
    }
    if (t->op == GGML_OP_CPY) {
        return ggml_cuda_sm_root(t->src[1]);
    }
    if (t->op == GGML_OP_SET_ROWS) {
        return ggml_cuda_sm_root(t->src[2]);
    }
    if (t->view_src != nullptr) {
        return ggml_cuda_sm_root(t->view_src);
    }
    return nullptr;
}

// Identify shortcut-MoE full-mixer + shared-expert groups in `g` for decode/verify (1 <= T <= 8).
// `needs_keep_fn(x)` returns true for non-weight graph inputs that must stay allocated until join.
template <typename NeedsKeepFn>
static void ggml_cuda_shortcut_mixer_find_groups(
        const ggml_cgraph * g,
        const std::unordered_map<const ggml_tensor *, int> & idx,
        const std::unordered_map<const ggml_tensor *, int> & n_use,
        NeedsKeepFn && needs_keep_fn,
        std::vector<ggml_cuda_shortcut_mixer_group> & out_groups) {
    out_groups.clear();
    if (g == nullptr || g->n_nodes < 16) {
        return;
    }

    // Build reverse reader map: tensor -> list of node indices reading it (directly or via view_src).
    std::unordered_map<const ggml_tensor *, std::vector<int>> readers;
    readers.reserve((size_t) g->n_nodes);
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * t = g->nodes[i];
        if (t->op == GGML_OP_NONE) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] != nullptr) {
                readers[t->src[s]].push_back(i);
            }
        }
    }

    static const bool dbg = std::getenv("GGML_CUDA_SHORTCUT_MIXER_DEBUG") != nullptr &&
                            std::atoi(std::getenv("GGML_CUDA_SHORTCUT_MIXER_DEBUG")) != 0;
    int c_cand = 0, c_nojoin = 0, c_nomid = 0, c_clfail = 0, c_nomix = 0, c_badins = 0, c_front = 0, c_haz = 0, c_nommid = 0;

    int prev_join = -1;
    for (int d = 0; d < g->n_nodes; ++d) {
        const ggml_tensor * D = g->nodes[d];
        if (D->op == GGML_OP_NONE || std::strncmp(D->name, "ffn_shexp-", 10) != 0) {
            continue;
        }
        if ((D->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_sm_is_view_or_noop(D) || D->view_src != nullptr) {
            continue;
        }
        const int64_t T = D->ne[1];
        if (T < 1 || T > GGML_CUDA_SHORTCUT_MIXER_MAX_ROWS) {
            continue;
        }
        ++c_cand;

        // Find first external reader of ffn_shexp-<il>: must be ADD(shexp, routed_out).
        int join_idx = -1;
        auto dit = readers.find(D);
        if (dit != readers.end()) {
            for (int r : dit->second) {
                if (r > d && (join_idx < 0 || r < join_idx)) {
                    join_idx = r;
                }
            }
        }
        if (join_idx < 0 || g->nodes[join_idx]->op != GGML_OP_ADD) {
            ++c_nojoin;
            continue;
        }
        const int win_lo = std::max(prev_join + 1, join_idx - 512);
        if (d < win_lo) {
            ++c_nojoin;
            continue;
        }

        // Walk backward from D along its single-reader shared-expert input chain to locate S_mid
        // (post-mixer residual): a node whose ONLY readers before join_idx are inside D's input chain
        // or are independent post-mixer ops (e.g. hc_ffn_mix(S_mid) expanded before join_idx by
        // ADD(hc_ffn_mix(S_mid), hc_ffn_write(ffn_out))) whose own readers are all strictly > join_idx.
        int mid_idx = -1;
        std::vector<int> post_join_deferred;
        {
            const ggml_tensor * cur = D;
            std::unordered_set<const ggml_tensor *> visited;
            for (int hop = 0; hop < 16 && cur != nullptr; ++hop) {
                visited.insert(cur);
                // Pick the activation (non-weight, graph-node) input.
                const ggml_tensor * next = nullptr;
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    const ggml_tensor * src = cur->src[s];
                    if (src == nullptr || visited.count(src)) {
                        continue;
                    }
                    auto it = idx.find(src);
                    if (it != idx.end() && it->second >= win_lo && it->second < join_idx) {
                        // Prefer the non-1D activation path over small weight/norm vectors if multiple graph nodes.
                        if (next == nullptr || ggml_nelements(src) > ggml_nelements(next)) {
                            next = src;
                        }
                    }
                }
                if (next == nullptr) {
                    break;
                }
                const int ni = idx.at(next);
                auto rit = readers.find(next);
                if (rit != readers.end() && rit->second.size() >= 2) {
                    int pre_outside = 0;
                    int post_join   = 0;
                    post_join_deferred.clear();
                    for (int r : rit->second) {
                        if (r > join_idx) {
                            ++post_join;
                        } else if (!visited.count(g->nodes[r])) {
                            // Check if node r is an independent post-mixer transform (like hc_ffn_mix(S_mid))
                            // whose own consumers are ALL strictly > join_idx and whose only graph-node input is `next`.
                            const ggml_tensor * rn = g->nodes[r];
                            bool only_post_join = !ggml_cuda_sm_is_routed_forbidden(rn->op) &&
                                                  (rn->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
                            if (only_post_join) {
                                for (int rs = 0; rs < GGML_MAX_SRC; ++rs) {
                                    const ggml_tensor * rsrc = rn->src[rs];
                                    if (rsrc != nullptr && rsrc != next && idx.find(rsrc) != idx.end()) {
                                        only_post_join = false;
                                        break;
                                    }
                                }
                            }
                            if (only_post_join) {
                                auto rrit = readers.find(rn);
                                if (rrit == readers.end() || rrit->second.empty()) {
                                    only_post_join = false;
                                } else {
                                    for (int rr : rrit->second) {
                                        if (rr <= join_idx) {
                                            only_post_join = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (only_post_join) {
                                post_join_deferred.push_back(r);
                            } else {
                                ++pre_outside;
                            }
                        }
                    }
                    if (pre_outside == 0 && (post_join + (int) post_join_deferred.size()) >= 1) {
                        mid_idx = ni;
                        break;
                    }
                    // If next is read outside before join_idx (e.g. non-shortcut MoE router reads ffn_in), abort!
                    break;
                }
                cur = next;
            }
        }
        if (mid_idx < 0 || mid_idx < win_lo || mid_idx >= join_idx) {
            ++c_nomid;
            continue;
        }

        // Backward closure from seeds = { d, mid_idx, post_join_deferred... } plus any side-effecting cache writes
        // (CPY / SET_ROWS) whose destination backing buffer is read by a node in M_il.
        std::unordered_set<const ggml_tensor *> in_branch;
        std::unordered_map<const ggml_tensor *, int> inner_use;
        std::vector<int> seeds = { d, mid_idx };
        for (int r : post_join_deferred) {
            seeds.push_back(r);
        }

        auto add_node_to_branch = [&](const ggml_tensor * t) {
            if (!in_branch.insert(t).second) {
                return;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (t->src[s] != nullptr) {
                    inner_use[t->src[s]]++;
                }
            }
        };

        auto run_backward_closure = [&]() -> bool {
            int top = 0;
            for (int s : seeds) {
                const ggml_tensor * t = g->nodes[s];
                if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_sm_is_routed_forbidden(t->op)) {
                    return false;
                }
                add_node_to_branch(t);
                top = std::max(top, s);
            }
            for (int k = top - 1; k >= win_lo; --k) {
                const ggml_tensor * t = g->nodes[k];
                if (in_branch.count(t) || t->op == GGML_OP_NONE) {
                    continue;
                }
                auto iit = inner_use.find(t);
                if (iit == inner_use.end()) {
                    continue;
                }
                auto uit = n_use.find(t);
                if (uit == n_use.end() || uit->second != iit->second) {
                    continue; // shared outside branch (e.g. S_in read by shortcut) -> branch input!
                }
                if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_sm_is_routed_forbidden(t->op)) {
                    return false;
                }
                add_node_to_branch(t);
            }
            return true;
        };

        if (!run_backward_closure()) {
            ++c_clfail;
            continue;
        }

        // Pull in side-effecting cache stores (n_use == 0 CPY/SET_ROWS/in-place) inside [win_lo, join_idx)
        // that write into a backing buffer read by M_il (e.g. KV cache, indexer cache, recurrent state)
        // OR whose src[0] is already in M_il. Repeat to fixed point (<= 3 rounds).
        bool closure_ok = true;
        for (int pass = 0; pass < 3 && closure_ok; ++pass) {
            std::unordered_set<const ggml_tensor *> branch_read_roots;
            for (const ggml_tensor * t : in_branch) {
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (t->src[s] != nullptr) {
                        branch_read_roots.insert(ggml_cuda_sm_root(t->src[s]));
                    }
                }
            }
            bool added_any = false;
            for (int k = win_lo; k < join_idx; ++k) {
                const ggml_tensor * t = g->nodes[k];
                if (in_branch.count(t) || ggml_cuda_sm_is_view_or_noop(t)) {
                    continue;
                }
                const ggml_tensor * wr = ggml_cuda_sm_write_target_root(t);
                if (wr == nullptr) {
                    continue;
                }
                // Only pull pure side-effecting cache writes (no consumers in R_il) targeting a buffer read by M_il
                // or copying directly from a tensor in M_il.
                auto uit = n_use.find(t);
                const bool no_readers = (uit == n_use.end() || uit->second == 0);
                const bool src0_in_m  = (t->src[0] != nullptr && (in_branch.count(t->src[0]) ||
                                         (t->src[0]->view_src != nullptr && in_branch.count(t->src[0]->view_src))));
                if (no_readers && (branch_read_roots.count(wr) || src0_in_m)) {
                    seeds.push_back(k);
                    added_any = true;
                }
            }
            if (!added_any) {
                break;
            }
            closure_ok = run_backward_closure();
        }
        if (!closure_ok) {
            ++c_clfail;
            continue;
        }

        // Assemble sorted node list and check mixer/routed content.
        ggml_cuda_shortcut_mixer_group grp;
        grp.shexp_idx = d;
        grp.join_idx  = join_idx;
        bool has_mm    = false;
        bool has_mixer = false;
        for (int k = win_lo; k < join_idx; ++k) {
            if (in_branch.count(g->nodes[k])) {
                grp.nodes.push_back(k);
                const enum ggml_op op = g->nodes[k]->op;
                has_mm    = has_mm    || (op == GGML_OP_MUL_MAT);
                has_mixer = has_mixer || ggml_cuda_sm_is_mixer_op(op);
            }
        }
        if (!has_mm || !has_mixer || grp.nodes.size() < 4) {
            ++c_nomix;
            continue;
        }

        // Compute external inputs and earliest valid min_insert_at.
        int min_insert_at = -1;
        std::unordered_set<const ggml_tensor *> ext_seen;
        for (int k : grp.nodes) {
            const ggml_tensor * t = g->nodes[k];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = t->src[s];
                if (src == nullptr || in_branch.count(src)) {
                    continue;
                }
                for (const ggml_tensor * x : { src, (const ggml_tensor *) src->view_src }) {
                    if (x == nullptr || in_branch.count(x)) {
                        continue;
                    }
                    auto xi = idx.find(x);
                    if (xi != idx.end()) {
                        min_insert_at = std::max(min_insert_at, xi->second + 1);
                        if (ext_seen.insert(x).second) {
                            grp.ext.push_back(x);
                        }
                    } else if (needs_keep_fn(x) && ext_seen.insert(x).second) {
                        grp.ext.push_back(x);
                    }
                }
            }
        }
        if (min_insert_at < 0 || min_insert_at >= join_idx) {
            ++c_badins;
            continue;
        }
        // Must not overlap previous group's join point.
        if (min_insert_at <= prev_join) {
            ++c_badins;
            continue;
        }

        // Find the first routed MUL_MAT_ID in [min_insert_at, join_idx) \ M_il.
        // If the routed branch has early host/DMA/CPU-split dispatch (MOE_OG_SLOTS) BEFORE that first
        // MUL_MAT_ID, fork Stream 1 (low priority) immediately BEFORE that pre-MMID MOE_OG_SLOTS:
        //   1. Stream 0 (high priority) executes router -> topk -> latent_down FIRST with zero contention.
        //   2. Stream 0 forks Stream 1 (low priority) and immediately launches MOE_OG_SLOTS (1 CTA,
        //      high priority -> preempts Stream 1 with zero head-of-line delay).
        //   3. While MOE_OG_SLOTS waits on PCIe miss DMA / CPU-split, Stream 1 runs the entire mixer +
        //      shared expert across the other 81 SMs concurrently for free.
        int first_mmid = -1;
        for (int k = min_insert_at; k < join_idx; ++k) {
            const ggml_tensor * t = g->nodes[k];
            if (!in_branch.count(t) && (t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_MUL_MAT_HILO_ID)) {
                first_mmid = k;
                break;
            }
        }
        if (first_mmid < 0) {
            ++c_nommid;
            continue;
        }
        int last_pre_mmid_og = -1;
        for (int k = min_insert_at; k < first_mmid; ++k) {
            const ggml_tensor * t = g->nodes[k];
            if (!in_branch.count(t) && t->op == GGML_OP_MOE_OG_SLOTS) {
                last_pre_mmid_og = k;
            }
        }
        const int split_at = (last_pre_mmid_og >= 0) ? last_pre_mmid_og : min_insert_at;
        int n_m_before = 0;
        for (int k : grp.nodes) {
            if (k < split_at) {
                ++n_m_before;
            }
        }
        const int insert_at = split_at - n_m_before;
        if (insert_at < min_insert_at || insert_at >= join_idx || split_at > first_mmid) {
            ++c_badins;
            continue;
        }

        // Validate disjointness against R_il = [min_insert_at, join_idx) \ M_il.
        bool has_routed_mmid = (first_mmid >= split_at);
        bool hazard          = false;
        std::unordered_set<const ggml_tensor *> m_roots, m_write_roots;
        for (int k : grp.nodes) {
            const ggml_tensor * t = g->nodes[k];
            m_roots.insert(ggml_cuda_sm_root(t));
            if (const ggml_tensor * wr = ggml_cuda_sm_write_target_root(t)) {
                m_write_roots.insert(wr);
                m_roots.insert(wr);
            }
            // GDP_NET_TAPEFOLD mutates src[0] (state), src[1] (conv_state), src[2] (tape) in place.
            if (t->op == GGML_OP_GDP_NET) {
                for (int s = 0; s < 3; ++s) {
                    if (t->src[s] != nullptr) {
                        m_write_roots.insert(ggml_cuda_sm_root(t->src[s]));
                        m_roots.insert(ggml_cuda_sm_root(t->src[s]));
                    }
                }
            }
        }
        for (const ggml_tensor * x : grp.ext) {
            m_roots.insert(ggml_cuda_sm_root(x));
        }

        for (int k = min_insert_at; k < join_idx && !hazard; ++k) {
            const ggml_tensor * t = g->nodes[k];
            if (in_branch.count(t)) {
                continue;
            }
            if (k >= insert_at && (t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_MUL_MAT_HILO_ID)) {
                has_routed_mmid = true;
            }
            // R_il must NEVER read anything produced by M_il.
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = t->src[s];
                if (src == nullptr) {
                    continue;
                }
                if (in_branch.count(src) || (src->view_src != nullptr && in_branch.count(src->view_src))) {
                    hazard = true;
                    break;
                }
                // R_il must not read any buffer mutated by M_il.
                if (m_write_roots.count(ggml_cuda_sm_root(src))) {
                    hazard = true;
                    break;
                }
            }
            if (hazard) {
                break;
            }
            // R_il must not mutate any buffer read or written by M_il.
            if (const ggml_tensor * r_wr = ggml_cuda_sm_write_target_root(t)) {
                if (m_roots.count(r_wr)) {
                    hazard = true;
                    break;
                }
            }
        }
        // Also ensure M_il does not mutate any of its own external inputs (e.g. S_in) read by R_il.
        for (const ggml_tensor * x : grp.ext) {
            if (m_write_roots.count(ggml_cuda_sm_root(x))) {
                auto rit = readers.find(x);
                if (rit != readers.end()) {
                    for (int r : rit->second) {
                        if (r >= min_insert_at && r < join_idx && !in_branch.count(g->nodes[r])) {
                            hazard = true;
                            break;
                        }
                    }
                }
            }
        }
        // Every node of M_il must lie at >= min_insert_at.
        if (grp.nodes.front() < min_insert_at) {
            ++c_front;
            hazard = true;
        }
        if (hazard || !has_routed_mmid) {
            if (hazard) { ++c_haz; } else { ++c_nommid; }
            continue;
        }

        grp.insert_at = insert_at;
        grp.split_at  = split_at;
        out_groups.push_back(std::move(grp));
        prev_join = join_idx;
    }
    if (dbg && c_cand > 0) {
        GGML_LOG_WARN("[SHORTCUT-MIXER-DBG] n_nodes=%d cand=%d matched=%zu nojoin=%d nomid=%d clfail=%d nomix=%d badins=%d front=%d haz=%d nommid=%d\n",
                      g->n_nodes, c_cand, out_groups.size(), c_nojoin, c_nomid, c_clfail, c_nomix, c_badins, c_front, c_haz, c_nommid);
    }
}

// graph_optimize pass: move each shortcut-MoE mixer+shexp group contiguously to insert_at
// and extend lifetime of every member and external input until join_idx (ADD(shexp, routed_out)).
template <typename UsesFn, typename NeedsKeepFn>
static void ggml_cuda_shortcut_mixer_side_optimize(
        ggml_cgraph * g,
        ggml_backend_graph_optimize_params * params,
        int device,
        bool aux_stream_on,
        UsesFn && uses_fn,
        NeedsKeepFn && needs_keep_fn,
        std::unordered_set<const ggml_tensor *> & claimed_shexp_out) {
    claimed_shexp_out.clear();
    if (!ggml_cuda_shortcut_mixer_overlap_enabled(device, aux_stream_on) || g == nullptr || params == nullptr) {
        return;
    }
    std::unordered_map<const ggml_tensor *, int> idx, n_use;
    uses_fn(g, idx, n_use);

    std::vector<ggml_cuda_shortcut_mixer_group> groups;
    ggml_cuda_shortcut_mixer_find_groups(g, idx, n_use, needs_keep_fn, groups);
    if (groups.empty()) {
        return;
    }

    for (const auto & grp : groups) {
        ggml_tensor * until = g->nodes[grp.join_idx];
        claimed_shexp_out.insert(g->nodes[grp.shexp_idx]);

        std::vector<ggml_tensor *> members;
        members.reserve(grp.nodes.size());
        for (int j : grp.nodes) {
            members.push_back(g->nodes[j]);
        }

        const int lo = std::min(grp.nodes.front(), grp.split_at);
        const int hi = std::max(grp.nodes.back(), grp.split_at - 1);
        if (grp.insert_at != grp.nodes.front() || grp.nodes.back() - grp.nodes.front() + 1 != (int) grp.nodes.size()) {
            std::vector<ggml_tensor *> before, chain, after;
            chain.reserve(grp.nodes.size());
            size_t ci = 0;
            for (int k = lo; k <= hi; ++k) {
                if (ci < grp.nodes.size() && grp.nodes[ci] == k) {
                    chain.push_back(g->nodes[k]);
                    ++ci;
                } else if (k < grp.split_at) {
                    before.push_back(g->nodes[k]);
                } else {
                    after.push_back(g->nodes[k]);
                }
            }
            int k = lo;
            for (ggml_tensor * t : before) { g->nodes[k++] = t; }
            for (ggml_tensor * t : chain)  { g->nodes[k++] = t; }
            for (ggml_tensor * t : after)  { g->nodes[k++] = t; }
            for (int j = lo; j <= hi; ++j) {
                idx[g->nodes[j]] = j;
            }
        }

        for (ggml_tensor * t : members) {
            params->add_alloc_dep(params->user_data, t, until);
        }
        for (const ggml_tensor * x : grp.ext) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), until);
        }
    }
}
