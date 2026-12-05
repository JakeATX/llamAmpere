#include "amp_graph_inspect.h"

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

static bool is_1d_model_weight(const ggml_tensor * t, const std::string & cname) {
    if (!t || cname.empty()) return false;
    if (t->op != GGML_OP_NONE) return false;
    if (t->ne[0] <= 1 || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1) return false;
    return cname.find("norm") != std::string::npos || cname.find(".weight") != std::string::npos;
}

static bool is_2d_or_3d_weight(const ggml_tensor * t) {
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

void GraphInspector::reset() {
    nodes_.clear();
    node_idx_.clear();
    live_weights_.clear();
    weight_to_group_.clear();
    matmul_sites_.clear();
}

void GraphInspector::observe_node(const ggml_tensor * t) {
    if (!t) return;
    if (node_idx_.count(t)) return;

    NodeSnap ns;
    ns.ptr      = t;
    ns.op       = t->op;
    ns.type     = t->type;
    ns.view_src = t->view_src;
    ns.name     = canonical_tensor_name(t->name);
    for (int d = 0; d < 4; ++d) {
        ns.ne[d]  = t->ne[d];
        ns.src[d] = t->src[d];
    }
    if (t->op == GGML_OP_UNARY) {
        ns.op_sub = (int32_t) ggml_get_unary_op(t);
    } else if (t->op == GGML_OP_GLU) {
        ns.op_sub = (int32_t) ggml_get_glu_op(t);
    }

    // Also snapshot leaf inputs (e.g., model weights) so lookup always succeeds.
    for (int k = 0; k < 4; ++k) {
        if (t->src[k] && !node_idx_.count(t->src[k])) {
            observe_node(t->src[k]);
        }
    }
    if (t->view_src && !node_idx_.count(t->view_src)) {
        observe_node(t->view_src);
    }

    node_idx_[t] = nodes_.size();
    nodes_.push_back(std::move(ns));
}

void GraphInspector::inspect_cgraph(const ggml_cgraph * gf) {
    if (!gf) return;
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(gf));
    for (int i = 0; i < n; ++i) {
        observe_node(ggml_graph_node(const_cast<ggml_cgraph *>(gf), i));
    }
}

const ggml_tensor * GraphInspector::unwrap_passthrough(const ggml_tensor * t) const {
    const ggml_tensor * cur = t;
    for (int depth = 0; depth < 8 && cur != nullptr; ++depth) {
        auto it = node_idx_.find(cur);
        if (it == node_idx_.end()) break;
        const auto & ns = nodes_[it->second];
        if (ns.view_src != nullptr) {
            cur = ns.view_src;
            continue;
        }
        if (is_passthrough_op(ns.op) && ns.src[0] != nullptr) {
            cur = ns.src[0];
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
        if (ns.view_src != nullptr) {
            cur = ns.view_src;
            continue;
        }
        if (is_passthrough_op(ns.op) && ns.src[0] != nullptr) {
            cur = ns.src[0];
            continue;
        }
        break;
    }
    return cur;
}

AmpTopology GraphInspector::finalize() {
    AmpTopology topo;
    live_weights_.clear();
    weight_to_group_.clear();
    matmul_sites_.clear();

    // Build outgoing consumer adjacency map for every observed node.
    std::unordered_map<const ggml_tensor *, std::vector<const ggml_tensor *>> consumers;
    for (const auto & ns : nodes_) {
        if (ns.op == GGML_OP_NONE) continue;
        std::unordered_set<const ggml_tensor *> seen_in_node;
        for (int k = 0; k < 4; ++k) {
            if (ns.src[k] && seen_in_node.insert(ns.src[k]).second) {
                consumers[ns.src[k]].push_back(ns.ptr);
            }
        }
        if (ns.view_src && seen_in_node.insert(ns.view_src).second) {
            consumers[ns.view_src].push_back(ns.ptr);
        }
    }

    // 1. Discover all MUL_MAT and MUL_MAT_ID sites and deduplicate shared src1 input streams.
    // Key: (canonical_src1_ptr, is_moe_id, K, n_experts) -> group_id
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
        if (!w || !is_2d_or_3d_weight(w)) continue;
        const std::string wname = canonical_tensor_name(w->name);
        if (wname.empty()) continue;

        const bool is_moe = (ns.op == GGML_OP_MUL_MAT_ID && w->ne[2] > 1);
        const ggml_tensor * act = unwrap_passthrough(ns.src[1]);

        // For MoE MUL_MAT_ID where src1->ne[1] == 1 (shared input before routing, e.g., ffn_gate_exps / ffn_up_exps),
        // or where two MoE weights share the exact same src1 and ids, they share one group.
        // For dense MUL_MAT, sharing exact canonical src1 merges e.g. attn_q/k/v or ffn_gate/up into one Hessian.
        GroupKey gk{ act, is_moe, w->ne[0], is_moe ? w->ne[2] : 1 };
        uint32_t gid = UINT32_MAX;
        auto git = group_map.find(gk);
        if (git == group_map.end()) {
            gid = next_group_id++;
            group_map[gk] = gid;
        } else {
            gid = git->second;
        }

        mm_node_to_weight[ns.ptr] = wname;
        live_weights_[wname]      = w;

        auto tit = tensor_rec_idx.find(wname);
        if (tit == tensor_rec_idx.end()) {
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
            rec.is_moe_3d     = is_moe ? 1u : 0u;
            tensor_rec_idx[wname]  = topo.tensors.size();
            weight_to_group_[wname] = gid;
            topo.tensors.push_back(std::move(rec));
        }

        MatMulSite site;
        site.node_ptr      = ns.ptr;
        site.weight_tensor = w;
        site.act_canonical = act;
        site.weight_name   = wname;
        site.is_moe_id     = is_moe;
        site.hess_group_id = weight_to_group_[wname];
        matmul_sites_.push_back(std::move(site));
    }

    // 2. Fail-closed RMSNorm -> linear consumer discovery (PIS groups) AND head-norm -> linear discovery.
    // Walk every MUL(a, b) node where one side traces to RMS_NORM and the other is a 1D norm weight.
    std::set<std::string> seen_pis_norms;
    std::set<std::string> seen_head_norms;
    std::unordered_set<std::string> claimed_pis_consumers;

    auto traces_to_rms_norm = [&](const ggml_tensor * x) -> bool {
        const ggml_tensor * c = unwrap_passthrough(x);
        if (!c) return false;
        auto it = node_idx_.find(c);
        return it != node_idx_.end() && nodes_[it->second].op == GGML_OP_RMS_NORM;
    };

    for (const auto & ns : nodes_) {
        if (ns.op != GGML_OP_MUL || !ns.src[0] || !ns.src[1]) continue;

        const ggml_tensor * norm_w = nullptr;
        const ggml_tensor * norm_x = nullptr;
        const ggml_tensor * w0 = unwrap_weight(ns.src[0]);
        const ggml_tensor * w1 = unwrap_weight(ns.src[1]);
        const std::string n0 = w0 ? canonical_tensor_name(w0->name) : "";
        const std::string n1 = w1 ? canonical_tensor_name(w1->name) : "";

        if (is_1d_model_weight(w1, n1) && traces_to_rms_norm(ns.src[0])) {
            norm_w = w1; norm_x = ns.src[0];
        } else if (is_1d_model_weight(w0, n0) && traces_to_rms_norm(ns.src[1])) {
            norm_w = w0; norm_x = ns.src[1];
        } else {
            continue;
        }
        (void) norm_x;

        const std::string norm_name = canonical_tensor_name(norm_w->name);
        const int64_t norm_K = norm_w->ne[0];

        // Traverse ALL downstream uses of this MUL node; EVERY leaf consumer MUST be src1 of MUL_MAT / MUL_MAT_ID.
        // If ANY edge escapes to ADD, MUL, CONV, SOFT_MAX, ROPE, etc., fail closed (skip folding this norm).
        bool all_linear = true;
        std::vector<std::string> linear_consumers;
        std::unordered_set<const ggml_tensor *> visited;
        std::vector<const ggml_tensor *> stack;
        stack.push_back(ns.ptr);

        while (!stack.empty() && all_linear) {
            const ggml_tensor * cur = stack.back();
            stack.pop_back();
            if (!visited.insert(cur).second) continue;

            auto cit = consumers.find(cur);
            if (cit == consumers.end() || cit->second.empty()) {
                // Terminal/output node without linear consumer -> unsafe to fold
                all_linear = false;
                break;
            }
            for (const ggml_tensor * child : cit->second) {
                auto ch_it = node_idx_.find(child);
                if (ch_it == node_idx_.end()) { all_linear = false; break; }
                const auto & cns = nodes_[ch_it->second];

                if (is_passthrough_op(cns.op)) {
                    stack.push_back(child);
                } else if (cns.op == GGML_OP_MUL_MAT || cns.op == GGML_OP_MUL_MAT_ID) {
                    // Must be consumed as src1 (activations), never src0 (weights) or src2 (ids).
                    if (cns.src[1] != cur || cns.src[0] == cur || cns.src[2] == cur) {
                        all_linear = false;
                        break;
                    }
                    auto wit = mm_node_to_weight.find(child);
                    if (wit == mm_node_to_weight.end()) {
                        all_linear = false;
                        break;
                    }
                    linear_consumers.push_back(wit->second);
                } else {
                    // Non-linear / residual / unknown consumer -> fail closed!
                    all_linear = false;
                    break;
                }
            }
        }

        if (!all_linear || linear_consumers.empty()) continue;

        // Deduplicate consumer list preserving deterministic order
        std::sort(linear_consumers.begin(), linear_consumers.end());
        linear_consumers.erase(std::unique(linear_consumers.begin(), linear_consumers.end()), linear_consumers.end());

        // Case A: Exact full-dim RMSNorm -> consumer linears (all consumers have K == norm_K)
        bool exact_k_match = true;
        bool any_claimed   = false;
        for (const auto & cn : linear_consumers) {
            const auto * wt = live_weights_.at(cn);
            if (wt->ne[0] != norm_K) exact_k_match = false;
            if (claimed_pis_consumers.count(cn)) any_claimed = true;
        }
        if (exact_k_match && !any_claimed && !seen_pis_norms.count(norm_name)) {
            AmpPisGroup pg;
            pg.norm_name      = norm_name;
            pg.consumer_names = linear_consumers;
            pg.K              = norm_K;
            seen_pis_norms.insert(norm_name);
            for (const auto & cn : linear_consumers) claimed_pis_consumers.insert(cn);
            topo.pis_groups.push_back(std::move(pg));
            continue;
        }

        // Case B: Per-head norm (e.g. GDN ssm_norm [head_dim] -> single ssm_out [n_heads * head_dim, M])
        if (linear_consumers.size() == 1 && !seen_head_norms.count(norm_name)) {
            const auto * wt = live_weights_.at(linear_consumers[0]);
            if (norm_K >= 32 && wt->ne[0] > norm_K && (wt->ne[0] % norm_K) == 0) {
                AmpHeadNormFold hf;
                hf.norm_name     = norm_name;
                hf.consumer_name = linear_consumers[0];
                hf.head_dim      = norm_K;
                seen_head_norms.insert(norm_name);
                topo.head_norm_folds.push_back(std::move(hf));
            }
        }
    }

    // 3. SwiGLU / GeGLU (gate, up, down) triplet discovery.
    // Patterns:
    //   (a) MUL(act(MM(W_gate, x)), MM(W_up, x)) -> MM(W_down, .)   [with optional ADD bias check on W_up]
    //   (b) GLU(MM(W_gate, x), MM(W_up, x))      -> MM(W_down, .)
    auto trace_linear_producer = [&](const ggml_tensor * node, bool & saw_bias_out) -> const ggml_tensor * {
        saw_bias_out = false;
        const ggml_tensor * cur = unwrap_passthrough(node);
        for (int depth = 0; depth < 6 && cur != nullptr; ++depth) {
            auto it = node_idx_.find(cur);
            if (it == node_idx_.end()) return nullptr;
            const auto & cns = nodes_[it->second];
            if (cns.op == GGML_OP_MUL_MAT || cns.op == GGML_OP_MUL_MAT_ID) {
                return cur;
            }
            if (cns.op == GGML_OP_ADD) {
                // Linear + 1D bias
                saw_bias_out = true;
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
                cur = cns.src[0];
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
        bool dummy_bias = false;
        return trace_linear_producer(cns.src[0], dummy_bias);
    };

    std::set<std::string> seen_swiglu_downs;
    for (const auto & site : matmul_sites_) {
        const ggml_tensor * down_mm = site.node_ptr;
        auto dit = node_idx_.find(down_mm);
        if (dit == node_idx_.end()) continue;
        const ggml_tensor * act = unwrap_passthrough(nodes_[dit->second].src[1]);
        if (!act || !node_idx_.count(act)) continue;
        const auto & ans = nodes_[node_idx_.at(act)];

        const ggml_tensor * gate_mm = nullptr;
        const ggml_tensor * up_mm   = nullptr;
        bool up_has_bias = false;

        if (ans.op == GGML_OP_MUL && ans.src[0] && ans.src[1]) {
            if (const ggml_tensor * g0 = trace_activated_linear(ans.src[0])) {
                const ggml_tensor * u1 = trace_linear_producer(ans.src[1], up_has_bias);
                if (u1) { gate_mm = g0; up_mm = u1; }
            } else if (const ggml_tensor * g1 = trace_activated_linear(ans.src[1])) {
                const ggml_tensor * u0 = trace_linear_producer(ans.src[0], up_has_bias);
                if (u0) { gate_mm = g1; up_mm = u0; }
            }
        } else if (ans.op == GGML_OP_GLU && ans.src[0] && ans.src[1]) {
            // Explicit 2-input GLU(gate, up)
            bool gate_bias = false;
            gate_mm = trace_linear_producer(ans.src[0], gate_bias);
            up_mm   = trace_linear_producer(ans.src[1], up_has_bias);
        }

        if (!gate_mm || !up_mm) continue;
        auto git = mm_node_to_weight.find(gate_mm);
        auto uit = mm_node_to_weight.find(up_mm);
        if (git == mm_node_to_weight.end() || uit == mm_node_to_weight.end()) continue;
        if (git->second == uit->second) continue; // fused gate_up single tensor

        const auto * wg = live_weights_.at(git->second);
        const auto * wu = live_weights_.at(uit->second);
        const auto * wd = site.weight_tensor;
        if (wg->ne[1] != wu->ne[1] || wu->ne[1] != wd->ne[0]) continue;
        if (wg->ne[2] != wu->ne[2] || wu->ne[2] != wd->ne[2]) continue;

        // Ensure W_up output has no extra consumers outside this MUL/GLU node (otherwise up->down fold would alter another branch)
        auto ucons = consumers.find(up_mm);
        if (ucons != consumers.end() && ucons->second.size() > 1) {
            up_has_bias = true; // mark non-foldable while still preserving SwiGLU bit-pairing!
        }

        if (seen_swiglu_downs.insert(site.weight_name).second) {
            AmpSwiGluTriplet trip;
            trip.gate_name   = git->second;
            trip.up_name     = uit->second;
            trip.down_name   = site.weight_name;
            trip.up_has_bias = up_has_bias ? 1u : 0u;
            trip.is_moe_3d   = site.is_moe_id ? 1u : 0u;
            topo.swiglu_triplets.push_back(std::move(trip));
        }
    }

    return topo;
}

} // namespace amp
