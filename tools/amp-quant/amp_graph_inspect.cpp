#include "amp_graph_inspect.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstring>
#include <set>
#include <unordered_set>

namespace amp {

namespace {

static bool is_passthrough_op(ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_CONT || op == GGML_OP_DUP;
}

static bool is_activation_unary(const GraphInspector::NodeSnap & ns) {
    if (ns.op != GGML_OP_UNARY) return false;
    const auto uop = (ggml_unary_op) ns.op_sub;
    return uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_GELU ||
           uop == GGML_UNARY_OP_GELU_QUICK || uop == GGML_UNARY_OP_GELU_ERF ||
           uop == GGML_UNARY_OP_RELU || uop == GGML_UNARY_OP_SIGMOID;
}

// Only GLU ops that are strictly linear (homogeneous of degree 1) in the `up` branch may be folded algebraically!
// Explicitly excludes GGML_GLU_OP_SWIGLU_OAI (clamps up & adds +1) and GGML_GLU_OP_SWIGLU_CLAMP (clamps up).
static bool is_linear_up_glu_op(int32_t glu_op_sub) {
    const auto gop = (ggml_glu_op) glu_op_sub;
    return gop == GGML_GLU_OP_SWIGLU || gop == GGML_GLU_OP_GEGLU ||
           gop == GGML_GLU_OP_GEGLU_ERF || gop == GGML_GLU_OP_GEGLU_QUICK ||
           gop == GGML_GLU_OP_REGLU;
}

static bool is_1d_norm_leaf(const ggml_tensor * t, const std::string & cname) {
    if (!t || cname.empty()) return false;
    if (t->op != GGML_OP_NONE) return false;
    if (t->ne[0] <= 1 || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1) return false;
    return cname.find("norm") != std::string::npos || cname.find(".weight") != std::string::npos;
}

static bool is_2d_or_3d_weight_shape(const ggml_tensor * t) {
    if (!t) return false;
    if (t->op != GGML_OP_NONE) return false;
    return t->ne[0] > 1 && t->ne[1] > 1 && t->ne[3] == 1;
}

} // namespace

std::string GraphInspector::canonical_tensor_name(const char * raw_name) {
    if (!raw_name || !raw_name[0]) return {};
    const char * p = std::strchr(raw_name, '#');
    if (p != nullptr) {
        ++p;
        const char * q = std::strchr(p, '#');
        if (q != nullptr) {
            return std::string(p, (size_t) (q - p));
        }
        return std::string(p);
    }
    return std::string(raw_name);
}

void GraphInspector::reset(bool require_weights_buffer) {
    require_weights_buffer_ = require_weights_buffer;
    nodes_.clear();
    node_idx_.clear();
    live_weights_.clear();
    weight_to_group_.clear();
    matmul_sites_.clear();
}

void GraphInspector::observe_node(const ggml_tensor * root) {
    if (!root || node_idx_.count(root)) return;

    // Iterative post-order DFS on a heap stack so deep/looped graphs (9,000+ nodes,
    // or Windows' 1 MB default thread stack) can never overflow the OS call stack.
    struct Frame {
        const ggml_tensor * t;
        bool                expanded;
    };
    std::vector<Frame> stack;
    stack.reserve(256);
    std::unordered_set<const ggml_tensor *> in_path;
    stack.push_back({ root, false });

    while (!stack.empty()) {
        Frame & top = stack.back();
        const ggml_tensor * cur = top.t;

        if (!top.expanded) {
            if (node_idx_.count(cur) || in_path.count(cur)) {
                stack.pop_back();
                continue;
            }
            top.expanded = true;
            in_path.insert(cur);
            // Push children in reverse order so src[0]..src[GGML_MAX_SRC-1], then view_src are visited first.
            if (cur->view_src && !node_idx_.count(cur->view_src) && !in_path.count(cur->view_src)) {
                stack.push_back({ cur->view_src, false });
            }
            for (int k = GGML_MAX_SRC - 1; k >= 0; --k) {
                const ggml_tensor * child = cur->src[k];
                if (child && !node_idx_.count(child) && !in_path.count(child)) {
                    stack.push_back({ child, false });
                }
            }
            continue;
        }

        stack.pop_back();
        in_path.erase(cur);
        if (node_idx_.count(cur)) continue;

        NodeSnap ns;
        ns.ptr       = cur;
        ns.op        = cur->op;
        ns.type      = cur->type;
        ns.view_src  = cur->view_src;
        ns.view_offs = cur->view_offs;
        ns.name      = canonical_tensor_name(cur->name);
        ns.has_buffer     = (cur->buffer != nullptr);
        ns.is_weights_buf = (cur->buffer != nullptr &&
                             ggml_backend_buffer_get_usage(cur->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int d = 0; d < 4; ++d) {
            ns.ne[d] = cur->ne[d];
            ns.nb[d] = cur->nb[d];
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            ns.src[k] = cur->src[k];
        }
        if (cur->op == GGML_OP_UNARY) {
            ns.op_sub = (int32_t) ggml_get_unary_op(cur);
        } else if (cur->op == GGML_OP_GLU) {
            ns.op_sub = (int32_t) ggml_get_glu_op(cur);
        }

        node_idx_[cur] = nodes_.size();
        nodes_.push_back(std::move(ns));
    }
}

void GraphInspector::inspect_cgraph(const ggml_cgraph * gf) {
    if (!gf) return;
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf));
    for (int i = 0; i < n; ++i) {
        observe_node(ggml_graph_node(const_cast<ggml_cgraph *>(gf), i));
    }
}

bool GraphInspector::is_shape_preserving_passthrough(const NodeSnap & ns, const ggml_tensor * parent) const {
    if (!parent) return false;
    auto pit = node_idx_.find(parent);
    if (pit == node_idx_.end()) return false;
    const auto & pns = nodes_[pit->second];

    // CONT / DUP preserve element sequence and shape if ne matches.
    if (ns.op == GGML_OP_CONT || ns.op == GGML_OP_DUP) {
        return ns.ne[0] == pns.ne[0] && ns.ne[1] == pns.ne[1] && ns.ne[2] == pns.ne[2] && ns.ne[3] == pns.ne[3];
    }
    // VIEW / RESHAPE: only unwrap when zero byte offset AND identical shape & strides (never merge slices or permutes!).
    if (ns.view_src != nullptr) {
        if (ns.view_offs != 0) return false;
        for (int d = 0; d < 4; ++d) {
            if (ns.ne[d] != pns.ne[d] || ns.nb[d] != pns.nb[d]) return false;
        }
        return true;
    }
    if (ns.op == GGML_OP_RESHAPE) {
        for (int d = 0; d < 4; ++d) {
            if (ns.ne[d] != pns.ne[d] || ns.nb[d] != pns.nb[d]) return false;
        }
        return true;
    }
    return false;
}

const ggml_tensor * GraphInspector::unwrap_passthrough(const ggml_tensor * t) const {
    const ggml_tensor * cur = t;
    for (int depth = 0; depth < 8 && cur != nullptr; ++depth) {
        auto it = node_idx_.find(cur);
        if (it == node_idx_.end()) break;
        const auto & ns = nodes_[it->second];
        const ggml_tensor * parent = ns.view_src ? ns.view_src : (is_passthrough_op(ns.op) ? ns.src[0] : nullptr);
        if (parent && is_shape_preserving_passthrough(ns, parent)) {
            cur = parent;
            continue;
        }
        break;
    }
    return cur;
}

const ggml_tensor * GraphInspector::unwrap_weight(const ggml_tensor * t) const {
    const ggml_tensor * cur = t;
    for (int depth = 0; depth < 8 && cur != nullptr; ++depth) {
        if (cur->op == GGML_OP_NONE && cur->view_src == nullptr) return cur;
        auto it = node_idx_.find(cur);
        if (it == node_idx_.end()) break;
        const auto & ns = nodes_[it->second];
        const ggml_tensor * parent = ns.view_src ? ns.view_src : (is_passthrough_op(ns.op) ? ns.src[0] : nullptr);
        if (parent && is_shape_preserving_passthrough(ns, parent)) {
            cur = parent;
            continue;
        }
        break;
    }
    return cur;
}

bool GraphInspector::is_admitted_weight_leaf(const ggml_tensor * t) const {
    if (!t || t->op != GGML_OP_NONE || t->view_src != nullptr) return false;
    auto it = node_idx_.find(t);
    if (it == node_idx_.end()) return false;
    const auto & ns = nodes_[it->second];
    if (require_weights_buffer_) {
        // Strictly reject KV cache tensors (ANY/COMPUTE) and scheduler offload copies (COMPUTE)!
        if (!ns.is_weights_buf) return false;
    } else if (ns.has_buffer && !ns.is_weights_buf) {
        // Even in unit tests, if a buffer IS attached and is explicitly non-WEIGHTS, reject it!
        return false;
    }
    if (!allowed_weight_names_.empty() && !allowed_weight_names_.count(ns.name)) {
        // Blocker #1: Reject any tensor not present in the input GGUF (e.g. moe_cache.* banks)!
        return false;
    }
    return true;
}

AmpTopology GraphInspector::finalize() {
    AmpTopology topo;
    live_weights_.clear();
    weight_to_group_.clear();
    matmul_sites_.clear();

    // Build complete outgoing consumer adjacency map across ALL GGML_MAX_SRC (12) inputs + view_src!
    std::unordered_map<const ggml_tensor *, std::vector<const ggml_tensor *>> consumers;
    for (const auto & ns : nodes_) {
        if (ns.op == GGML_OP_NONE && ns.view_src == nullptr) continue;
        std::unordered_set<const ggml_tensor *> seen_in_node;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (ns.src[k] && seen_in_node.insert(ns.src[k]).second) {
                consumers[ns.src[k]].push_back(ns.ptr);
            }
        }
        if (ns.view_src && seen_in_node.insert(ns.view_src).second) {
            consumers[ns.view_src].push_back(ns.ptr);
        }
    }

    // 1. Discover all MUL_MAT and MUL_MAT_ID sites and deduplicate shared src1 input streams.
    struct GroupKey {
        const ggml_tensor * act_ptr;
        bool                is_moe;
        int64_t             K;
        int64_t             n_experts;
        bool operator==(const GroupKey & o) const {
            return act_ptr == o.act_ptr && is_moe == o.is_moe && K == o.K && n_experts == o.n_experts;
        }
    };
    struct GroupKeyHash {
        size_t operator()(const GroupKey & k) const {
            size_t h = std::hash<const void *>{}(k.act_ptr);
            h ^= (std::hash<int64_t>{}(k.K) + 0x9e3779b9u + (h << 6) + (h >> 2));
            h ^= (std::hash<int64_t>{}(k.n_experts) + 0x9e3779b9u + (h << 6) + (h >> 2));
            h ^= k.is_moe ? 1u : 0u;
            return h;
        }
    };

    std::unordered_map<GroupKey, uint32_t, GroupKeyHash> group_map;
    std::unordered_map<std::string, size_t>              tensor_rec_idx;
    std::unordered_map<const ggml_tensor *, std::string> mm_node_to_weight;
    uint32_t next_group_id = 0;

    for (const auto & ns : nodes_) {
        if (ns.op != GGML_OP_MUL_MAT && ns.op != GGML_OP_MUL_MAT_ID) continue;
        const ggml_tensor * w = unwrap_weight(ns.src[0]);
        if (!w || !is_2d_or_3d_weight_shape(w) || !is_admitted_weight_leaf(w)) continue;
        const std::string wname = canonical_tensor_name(w->name);
        if (wname.empty()) continue;

        const bool is_moe = (ns.op == GGML_OP_MUL_MAT_ID);
        const int64_t n_exp = is_moe ? std::max<int64_t>(1, w->ne[2]) : 1;
        const ggml_tensor * act = unwrap_passthrough(ns.src[1]);

        mm_node_to_weight[ns.ptr] = wname;
        live_weights_[wname]      = w;

        auto tit = tensor_rec_idx.find(wname);
        uint32_t gid = UINT32_MAX;
        if (tit == tensor_rec_idx.end()) {
            GroupKey gk{ act, is_moe, w->ne[0], n_exp };
            auto git = group_map.find(gk);
            if (git == group_map.end()) {
                gid = next_group_id++;
                group_map[gk] = gid;
            } else {
                gid = git->second;
            }

            AmpTensorRecord rec;
            rec.name          = wname;
            rec.ne[0]         = w->ne[0];
            rec.ne[1]         = w->ne[1];
            rec.ne[2]         = w->ne[2];
            rec.ne[3]         = w->ne[3];
            rec.ggml_type     = (int32_t) w->type;
            rec.layer_idx     = amp_parse_layer_idx(wname);
            rec.hess_group_id = gid;
            rec.role_flags    = amp_classify_tensor_role(wname, w->ne[0], w->ne[1], w->ne[2]);
            rec.is_moe_3d     = (is_moe && w->ne[2] > 1) ? 1u : 0u;
            tensor_rec_idx[wname]   = topo.tensors.size();
            weight_to_group_[wname] = gid;
            topo.tensors.push_back(std::move(rec));
        } else {
            gid = weight_to_group_[wname];
        }

        MatMulSite site;
        site.node_ptr      = ns.ptr;
        site.weight_tensor = w;
        site.act_canonical = act;
        site.weight_name   = wname;
        site.is_moe_id     = is_moe;
        site.hess_group_id = gid;
        matmul_sites_.push_back(std::move(site));
    }

    // Count total MUL_MAT / MUL_MAT_ID sites per weight name across the entire graph (Blocker #4: looped/shared weights!).
    std::unordered_map<std::string, size_t> weight_site_count;
    for (const auto & site : matmul_sites_) {
        weight_site_count[site.weight_name] += 1u;
    }

    // 2. Fail-closed RMSNorm -> linear consumer discovery (PIS groups) & per-head norm discovery.
    // CRITICAL (B5.2 + Blocker #4): Aggregate across ALL uses of every norm weight AND every consumer weight!
    // If ANY consumer site of a norm weight fails the all-linear check, or ANY consumer weight is also used
    // at a site not fed by this norm, fail closed!
    struct NormAgg {
        int64_t                                             norm_K = 0;
        bool                                                blacklisted = false;
        std::vector<std::string>                            linear_consumers;
        std::unordered_map<std::string, std::unordered_set<const ggml_tensor *>> consumer_mm_nodes;
    };
    std::unordered_map<std::string, NormAgg> norm_aggs;
    std::vector<std::string> norm_order;

    auto traces_to_rms_norm = [&](const ggml_tensor * x) -> bool {
        const ggml_tensor * c = unwrap_passthrough(x);
        if (!c) return false;
        auto it = node_idx_.find(c);
        return it != node_idx_.end() && nodes_[it->second].op == GGML_OP_RMS_NORM;
    };

    // First, blacklist any 1D norm weight used directly by any op OTHER than MUL(RMS_NORM(x), norm_w).
    for (const auto & ns : nodes_) {
        if (ns.op == GGML_OP_NONE && ns.view_src == nullptr) continue;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * s = unwrap_weight(ns.src[k]);
            if (!s) continue;
            const std::string sn = canonical_tensor_name(s->name);
            if (!is_1d_norm_leaf(s, sn) || !is_admitted_weight_leaf(s)) continue;
            if (!norm_aggs.count(sn)) {
                norm_aggs[sn].norm_K = s->ne[0];
                norm_order.push_back(sn);
            }
            if (ns.op != GGML_OP_MUL) {
                // Direct use by non-MUL op (or unknown custom op) -> fail closed!
                norm_aggs[sn].blacklisted = true;
            }
        }
    }

    for (const auto & ns : nodes_) {
        if (ns.op != GGML_OP_MUL || !ns.src[0] || !ns.src[1]) continue;

        const ggml_tensor * norm_w = nullptr;
        const ggml_tensor * w0 = unwrap_weight(ns.src[0]);
        const ggml_tensor * w1 = unwrap_weight(ns.src[1]);
        const std::string n0 = w0 ? canonical_tensor_name(w0->name) : "";
        const std::string n1 = w1 ? canonical_tensor_name(w1->name) : "";

        const bool s1_is_norm = is_1d_norm_leaf(w1, n1) && is_admitted_weight_leaf(w1);
        const bool s0_is_norm = is_1d_norm_leaf(w0, n0) && is_admitted_weight_leaf(w0);
        if (s1_is_norm) {
            norm_w = w1;
            if (!traces_to_rms_norm(ns.src[0])) {
                norm_aggs[n1].blacklisted = true;
                continue;
            }
        } else if (s0_is_norm) {
            norm_w = w0;
            if (!traces_to_rms_norm(ns.src[1])) {
                norm_aggs[n0].blacklisted = true;
                continue;
            }
        } else {
            continue;
        }

        const std::string norm_name = canonical_tensor_name(norm_w->name);
        auto & agg = norm_aggs[norm_name];
        agg.norm_K = norm_w->ne[0];
        if (agg.blacklisted) continue;

        // Traverse ALL downstream uses of this MUL node across all GGML_MAX_SRC edges;
        // EVERY leaf consumer MUST be src1 of a MUL_MAT or MUL_MAT_ID (never src0/src2/src3+, never ADD/MUL/etc.).
        bool all_linear = true;
        std::vector<std::pair<std::string, const ggml_tensor *>> site_consumers;
        std::unordered_set<const ggml_tensor *> visited;
        std::vector<const ggml_tensor *> stack;
        stack.push_back(ns.ptr);

        while (!stack.empty() && all_linear) {
            const ggml_tensor * cur = stack.back();
            stack.pop_back();
            if (!visited.insert(cur).second) continue;

            auto cit = consumers.find(cur);
            if (cit == consumers.end() || cit->second.empty()) {
                all_linear = false;
                break;
            }
            for (const ggml_tensor * child : cit->second) {
                auto ch_it = node_idx_.find(child);
                if (ch_it == node_idx_.end()) { all_linear = false; break; }
                const auto & cns = nodes_[ch_it->second];

                if (is_passthrough_op(cns.op)) {
                    // For PIS/head-norm folding, allow contiguous reshape/view down to linear consumers
                    // ONLY when offset == 0, element count matches, and strides are strictly contiguous (no restride!).
                    const int64_t cur_ne  = cur->ne[0] * cur->ne[1] * cur->ne[2] * cur->ne[3];
                    const int64_t ch_ne   = cns.ne[0] * cns.ne[1] * cns.ne[2] * cns.ne[3];
                    const bool view_ok = (cns.op != GGML_OP_VIEW) || is_shape_preserving_passthrough(cns, cur) ||
                                         (cns.view_offs == 0 && ggml_is_contiguous(child));
                    if (cns.view_offs != 0 || cur_ne != ch_ne || !view_ok) {
                        all_linear = false;
                        break;
                    }
                    stack.push_back(child);
                } else if (cns.op == GGML_OP_MUL_MAT || cns.op == GGML_OP_MUL_MAT_ID) {
                    // Must appear ONLY as src1 (never src0/src2/src3..11).
                    bool bad_slot = (cns.src[1] != cur);
                    for (int k = 0; k < GGML_MAX_SRC; ++k) {
                        if (k != 1 && cns.src[k] == cur) bad_slot = true;
                    }
                    if (bad_slot) { all_linear = false; break; }
                    auto wit = mm_node_to_weight.find(child);
                    if (wit == mm_node_to_weight.end()) { all_linear = false; break; }
                    site_consumers.emplace_back(wit->second, child);
                } else {
                    all_linear = false;
                    break;
                }
            }
        }

        if (!all_linear || site_consumers.empty()) {
            // Blacklist norm_name across the ENTIRE graph so no partial/unsafe folding ever occurs!
            agg.blacklisted = true;
            continue;
        }
        for (const auto & sc : site_consumers) {
            agg.linear_consumers.push_back(sc.first);
            agg.consumer_mm_nodes[sc.first].insert(sc.second);
        }
    }

    std::unordered_set<std::string> claimed_pis_consumers;
    std::set<std::string> seen_head_norms;

    for (const std::string & norm_name : norm_order) {
        auto & agg = norm_aggs[norm_name];
        if (agg.blacklisted || agg.linear_consumers.empty()) continue;

        std::sort(agg.linear_consumers.begin(), agg.linear_consumers.end());
        agg.linear_consumers.erase(std::unique(agg.linear_consumers.begin(), agg.linear_consumers.end()),
                                   agg.linear_consumers.end());

        // Case A: Full-dim RMSNorm -> consumer linears (all K == norm_K, no tied embedding,
        // AND every MUL_MAT site of every consumer weight must be fed by THIS norm!).
        bool exact_k_match       = true;
        bool any_claimed         = false;
        bool any_embed           = false;
        bool all_sites_accounted = true;
        for (const auto & cn : agg.linear_consumers) {
            const auto * wt = live_weights_.at(cn);
            if (wt->ne[0] != agg.norm_K) exact_k_match = false;
            if (claimed_pis_consumers.count(cn)) any_claimed = true;
            if (agg.consumer_mm_nodes[cn].size() != weight_site_count[cn]) all_sites_accounted = false;
            if (amp_classify_tensor_role(cn, wt->ne[0], wt->ne[1], wt->ne[2]) & AMP_ROLE_EMBED) any_embed = true;
            auto wcons = consumers.find(wt);
            if (wcons != consumers.end()) {
                for (const ggml_tensor * wc : wcons->second) {
                    auto wcit = node_idx_.find(wc);
                    if (wcit != node_idx_.end() && nodes_[wcit->second].op == GGML_OP_GET_ROWS) {
                        any_embed = true;
                    }
                }
            }
        }
        if (exact_k_match && !any_claimed && !any_embed && all_sites_accounted) {
            AmpPisGroup pg;
            pg.norm_name      = norm_name;
            pg.consumer_names = agg.linear_consumers;
            pg.K              = agg.norm_K;
            for (const auto & cn : agg.linear_consumers) claimed_pis_consumers.insert(cn);
            topo.pis_groups.push_back(std::move(pg));
            continue;
        }

        // Case B: Per-head norm (e.g. GDN ssm_norm [head_dim] -> single ssm_out [n_heads * head_dim, M])
        if (agg.linear_consumers.size() == 1 && !any_embed && all_sites_accounted && !seen_head_norms.count(norm_name)) {
            const auto * wt = live_weights_.at(agg.linear_consumers[0]);
            if (agg.norm_K >= 32 && wt->ne[0] > agg.norm_K && (wt->ne[0] % agg.norm_K) == 0) {
                AmpHeadNormFold hf;
                hf.norm_name     = norm_name;
                hf.consumer_name = agg.linear_consumers[0];
                hf.head_dim      = agg.norm_K;
                seen_head_norms.insert(norm_name);
                topo.head_norm_folds.push_back(std::move(hf));
            }
        }
    }

    // 3. SwiGLU / GeGLU (gate, up, down) triplet discovery with strict consumer exclusivity & GLU op check!
    auto has_single_consumer = [&](const ggml_tensor * node, const ggml_tensor * expected_child) -> bool {
        auto it = consumers.find(node);
        return it != consumers.end() && it->second.size() == 1 && it->second[0] == expected_child;
    };

    auto trace_linear_producer = [&](const ggml_tensor * node, bool & non_foldable_out, const ggml_tensor * child_of_node) -> const ggml_tensor * {
        non_foldable_out = false;
        const ggml_tensor * cur = node;
        const ggml_tensor * expected_child = child_of_node;
        for (int depth = 0; depth < 6 && cur != nullptr; ++depth) {
            if (expected_child && !has_single_consumer(cur, expected_child)) {
                non_foldable_out = true;
            }
            auto it = node_idx_.find(cur);
            if (it == node_idx_.end()) return nullptr;
            const auto & cns = nodes_[it->second];
            if (cns.op == GGML_OP_MUL_MAT || cns.op == GGML_OP_MUL_MAT_ID) {
                return cur;
            }
            if (cns.op == GGML_OP_ADD) {
                non_foldable_out = true; // bias breaks linear homogeneity
                const ggml_tensor * a = unwrap_passthrough(cns.src[0]);
                const ggml_tensor * b = unwrap_passthrough(cns.src[1]);
                if (a && node_idx_.count(a) && (nodes_[node_idx_.at(a)].op == GGML_OP_MUL_MAT || nodes_[node_idx_.at(a)].op == GGML_OP_MUL_MAT_ID)) {
                    return a;
                }
                if (b && node_idx_.count(b) && (nodes_[node_idx_.at(b)].op == GGML_OP_MUL_MAT || nodes_[node_idx_.at(b)].op == GGML_OP_MUL_MAT_ID)) {
                    return b;
                }
                return nullptr;
            }
            if (is_passthrough_op(cns.op) && cns.src[0]) {
                expected_child = cur;
                cur = cns.view_src ? cns.view_src : cns.src[0];
                continue;
            }
            return nullptr;
        }
        return nullptr;
    };

    auto trace_activated_linear = [&](const ggml_tensor * node) -> const ggml_tensor * {
        const ggml_tensor * cur = unwrap_passthrough(node);
        if (!cur) return nullptr;
        auto it = node_idx_.find(cur);
        if (it == node_idx_.end()) return nullptr;
        const auto & cns = nodes_[it->second];
        if (!is_activation_unary(cns) || !cns.src[0]) return nullptr;
        bool dummy = false;
        return trace_linear_producer(cns.src[0], dummy, nullptr);
    };

    // Blocker #4: Aggregate SwiGLU foldability per weight across ALL graph sites (ANDing foldability!).
    // A (gate, up, down) triplet is algebraically foldable ONLY IF every MUL_MAT site of `down` AND `up`
    // in the entire graph participates exclusively in the same clean triplet with zero bias/LoRA/escape branches!
    struct SwiGluAgg {
        std::string                             gate_name;
        std::string                             up_name;
        std::string                             down_name;
        bool                                    non_foldable = false;
        uint8_t                                 is_moe_3d    = 0u;
        std::unordered_set<const ggml_tensor *> down_nodes;
        std::unordered_set<const ggml_tensor *> up_nodes;
    };
    std::unordered_map<std::string, SwiGluAgg> sw_aggs;
    std::vector<std::string>                   sw_order;
    std::unordered_map<std::string, std::string> up_owner_down;

    for (const auto & site : matmul_sites_) {
        const ggml_tensor * down_mm = site.node_ptr;
        auto dit = node_idx_.find(down_mm);
        if (dit == node_idx_.end()) continue;

        // Walk passthroughs from down_mm->src[1] back to the MUL/GLU product, checking exclusive single-consumer chain!
        bool chain_exclusive = true;
        const ggml_tensor * act = nodes_[dit->second].src[1];
        const ggml_tensor * child_of_act = down_mm;
        for (int depth = 0; depth < 6 && act != nullptr; ++depth) {
            if (!has_single_consumer(act, child_of_act)) chain_exclusive = false;
            auto ait = node_idx_.find(act);
            if (ait == node_idx_.end()) { act = nullptr; break; }
            const auto & ans = nodes_[ait->second];
            if (ans.op == GGML_OP_MUL || ans.op == GGML_OP_GLU) break;
            if (is_passthrough_op(ans.op)) {
                child_of_act = act;
                act = ans.view_src ? ans.view_src : ans.src[0];
                continue;
            }
            act = nullptr;
            break;
        }
        if (!act || !node_idx_.count(act)) continue;
        const auto & ans = nodes_[node_idx_.at(act)];

        const ggml_tensor * gate_mm = nullptr;
        const ggml_tensor * up_mm   = nullptr;
        bool up_non_foldable = !chain_exclusive;

        if (ans.op == GGML_OP_MUL && ans.src[0] && ans.src[1]) {
            bool uf = false;
            if (const ggml_tensor * g0 = trace_activated_linear(ans.src[0])) {
                const ggml_tensor * u1 = trace_linear_producer(ans.src[1], uf, act);
                if (u1) { gate_mm = g0; up_mm = u1; up_non_foldable = up_non_foldable || uf; }
            } else if (const ggml_tensor * g1 = trace_activated_linear(ans.src[1])) {
                const ggml_tensor * u0 = trace_linear_producer(ans.src[0], uf, act);
                if (u0) { gate_mm = g1; up_mm = u0; up_non_foldable = up_non_foldable || uf; }
            }
        } else if (ans.op == GGML_OP_GLU && ans.src[0] && ans.src[1]) {
            bool gf_dummy = false, uf = false;
            gate_mm = trace_linear_producer(ans.src[0], gf_dummy, nullptr);
            up_mm   = trace_linear_producer(ans.src[1], uf, act);
            if (!is_linear_up_glu_op(ans.op_sub)) {
                // SWIGLU_OAI / SWIGLU_CLAMP: still pair bit-widths, NEVER fold algebraically!
                up_non_foldable = true;
            }
            up_non_foldable = up_non_foldable || uf;
        }

        if (!gate_mm || !up_mm) continue;
        auto git = mm_node_to_weight.find(gate_mm);
        auto uit = mm_node_to_weight.find(up_mm);
        if (git == mm_node_to_weight.end() || uit == mm_node_to_weight.end()) continue;
        if (git->second == uit->second) continue;

        const auto * wg = live_weights_.at(git->second);
        const auto * wu = live_weights_.at(uit->second);
        const auto * wd = site.weight_tensor;
        if (wg->ne[1] != wu->ne[1] || wu->ne[1] != wd->ne[0]) continue;
        if (wg->ne[2] != wu->ne[2] || wu->ne[2] != wd->ne[2]) continue;

        auto sit = sw_aggs.find(site.weight_name);
        if (sit == sw_aggs.end()) {
            SwiGluAgg agg;
            agg.gate_name    = git->second;
            agg.up_name      = uit->second;
            agg.down_name    = site.weight_name;
            agg.non_foldable = up_non_foldable;
            agg.is_moe_3d    = (site.is_moe_id && wd->ne[2] > 1) ? 1u : 0u;
            agg.down_nodes.insert(down_mm);
            agg.up_nodes.insert(up_mm);
            sw_order.push_back(site.weight_name);
            sw_aggs.emplace(site.weight_name, std::move(agg));
        } else {
            auto & agg = sit->second;
            if (agg.gate_name != git->second || agg.up_name != uit->second) {
                agg.non_foldable = true;
            }
            agg.non_foldable = agg.non_foldable || up_non_foldable;
            agg.down_nodes.insert(down_mm);
            agg.up_nodes.insert(up_mm);
        }

        auto oit = up_owner_down.find(uit->second);
        if (oit == up_owner_down.end()) {
            up_owner_down[uit->second] = site.weight_name;
        } else if (oit->second != site.weight_name) {
            sw_aggs[oit->second].non_foldable = true;
            sw_aggs[site.weight_name].non_foldable = true;
        }
    }

    for (const std::string & dn : sw_order) {
        auto & agg = sw_aggs[dn];
        const bool all_down_sites_match = (agg.down_nodes.size() == weight_site_count[dn]);
        const bool all_up_sites_match   = (agg.up_nodes.size() == weight_site_count[agg.up_name]);
        if (!all_down_sites_match || !all_up_sites_match) {
            agg.non_foldable = true;
        }
        AmpSwiGluTriplet trip;
        trip.gate_name   = agg.gate_name;
        trip.up_name     = agg.up_name;
        trip.down_name   = agg.down_name;
        trip.up_has_bias = agg.non_foldable ? 1u : 0u;
        trip.is_moe_3d   = agg.is_moe_3d;
        topo.swiglu_triplets.push_back(std::move(trip));
    }

    return topo;
}

} // namespace amp
