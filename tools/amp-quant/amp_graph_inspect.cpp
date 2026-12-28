#include "amp_graph_inspect.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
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
        // Reject any tensor not present in the input GGUF (e.g. moe_cache.* banks)!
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
        if (ns.op == GGML_OP_MUL_MAT_ID && std::getenv("AMP_CAL_DEBUG_MMID")) {
            // diagnostic: why a routed matmul's weight is (not) admitted
            const ggml_tensor * s0 = ns.src[0];
            std::fprintf(stderr, "[amp-inspect] MUL_MAT_ID src0='%s' op=%s view_src=%p ne=%lld,%lld,%lld | leaf='%s' op=%s view_src=%p buf=%d usage_w=%d allowed=%d\n",
                         s0 ? s0->name : "-", s0 ? ggml_op_name(s0->op) : "-", s0 ? (const void *) s0->view_src : nullptr,
                         s0 ? (long long) s0->ne[0] : 0LL, s0 ? (long long) s0->ne[1] : 0LL, s0 ? (long long) s0->ne[2] : 0LL,
                         w ? w->name : "-", w ? ggml_op_name(w->op) : "-", w ? (const void *) w->view_src : nullptr,
                         w && w->buffer ? 1 : 0,
                         w && w->buffer && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ? 1 : 0,
                         w && (allowed_weight_names_.empty() || allowed_weight_names_.count(canonical_tensor_name(w->name))) ? 1 : 0);
        }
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

    // Count total MUL_MAT / MUL_MAT_ID sites per weight name across the entire graph (looped/shared weights!).
    std::unordered_map<std::string, size_t> weight_site_count;
    for (const auto & site : matmul_sites_) {
        weight_site_count[site.weight_name] += 1u;
    }

    // 2. Fail-closed RMSNorm -> linear consumer discovery (PIS groups) & per-head norm discovery.
    // CRITICAL (B5.2 + ): Aggregate across ALL uses of every norm weight AND every consumer weight!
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

    // Aggregate SwiGLU foldability per weight across ALL graph sites (ANDing foldability!).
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

    // 4. Architecture-agnostic shared MoE bottleneck detection .
    // Detects 2D shared projections whose EVERY MUL_MAT site in the graph either:
    // (A) directly feeds routed MoE fan-out (MUL_MAT -> passthrough/norm/pre-weight -> MUL_MAT_ID.src[1]), or
    // (B) directly consumes a verified routed MoE reduction (MUL_MAT_ID -> weighting/norm -> SUM_ROWS or
    // same-slab VIEW+ADD reduction tree or top-k==1 -> norm/views -> MUL_MAT.src[1]),
    // following logical src[0] ancestry first (immune to in-place residual views), requiring admitted model
    // parameters for norm/bias leaves (excluding 1-token activations), and clearing size-derived STRUCTURAL.
    auto has_suffix_str = [](const std::string & s, const char * suf) -> bool {
        const size_t sl = std::strlen(suf);
        return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
    };
    auto logical_parent = [](const NodeSnap & ns) -> const ggml_tensor * {
        // In GGML, src[0] holds the logical producer even when view_src points at an earlier in-place buffer owner.
        return ns.src[0] ? ns.src[0] : ns.view_src;
    };
    auto is_bottleneck_unary_step = [](ggml_op op) -> bool {
        return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_CONT || op == GGML_OP_DUP ||
               op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE || op == GGML_OP_RMS_NORM ||
               op == GGML_OP_NORM || op == GGML_OP_SCALE;
    };
    auto unwrap_logical_param = [&](const ggml_tensor * t) -> const ggml_tensor * {
        const ggml_tensor * cur = t;
        std::unordered_set<const ggml_tensor *> seen;
        while (cur && seen.insert(cur).second) {
            auto it = node_idx_.find(cur);
            if (it == node_idx_.end()) break;
            const auto & ns = nodes_[it->second];
            if (ns.op == GGML_OP_NONE && ns.view_src == nullptr) return cur;
            if (is_passthrough_op(ns.op)) {
                const ggml_tensor * p = logical_parent(ns);
                if (p) { cur = p; continue; }
            }
            break;
        }
        return cur;
    };
    // Strictly require an admitted 1D model parameter leaf (norm/bias/scale) — NEVER match 1-token activation inputs [D,1,1,1]!
    auto is_admitted_1d_param = [&](const ggml_tensor * t) -> bool {
        const ggml_tensor * w = unwrap_logical_param(t);
        if (!w || !is_admitted_weight_leaf(w)) return false;
        if (w->ne[0] <= 1 || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1) return false;
        const std::string cn = canonical_tensor_name(w->name);
        return is_1d_norm_leaf(w, cn) || has_suffix_str(cn, ".bias") || has_suffix_str(cn, ".scale") ||
               cn.find("exp_probs_b") != std::string::npos;
    };
    // Canonicalize routing index tensors back to their root routing decision (handles passthroughs AND
    // remapped hot/cold bucket IDs from llama_moe_bucket_remap_ids: CAST -> RESHAPE -> GET_ROWS(map, safe_flat)).
    auto canonicalize_ids_root = [&](const ggml_tensor * ids_t) -> const ggml_tensor * {
        if (!ids_t) return nullptr;
        std::vector<const ggml_tensor *> stack{ ids_t };
        std::unordered_set<const ggml_tensor *> seen;
        std::unordered_set<const ggml_tensor *> origins;
        while (!stack.empty()) {
            const ggml_tensor * cur = stack.back();
            stack.pop_back();
            if (!cur || !seen.insert(cur).second) continue;
            auto it = node_idx_.find(cur);
            if (it == node_idx_.end()) { origins.insert(cur); continue; }
            const auto & ins = nodes_[it->second];
            if ((ins.op == GGML_OP_NONE && ins.view_src == nullptr) ||
                ins.op == GGML_OP_ARGSORT || ins.op == GGML_OP_TOP_K) {
                origins.insert(cur);
                continue;
            }
            if (is_passthrough_op(ins.op) || ins.op == GGML_OP_CPY || ins.op == GGML_OP_SCALE ||
                (ins.op == GGML_OP_UNARY && (ggml_unary_op) ins.op_sub == GGML_UNARY_OP_STEP)) {
                const ggml_tensor * p = logical_parent(ins);
                if (p) stack.push_back(p);
                else   origins.insert(cur);
                continue;
            }
            if (ins.op == GGML_OP_GET_ROWS && ins.src[1]) {
                // Remap lookup GET_ROWS(map_table, idx): follow the index tensor src[1], not the lookup table src[0].
                stack.push_back(ins.src[1]);
                continue;
            }
            if (ins.op == GGML_OP_ADD || ins.op == GGML_OP_MUL || ins.op == GGML_OP_SUB || ins.op == GGML_OP_DIV) {
                if (ins.src[0]) stack.push_back(ins.src[0]);
                if (ins.src[1]) stack.push_back(ins.src[1]);
                continue;
            }
            origins.insert(cur);
        }
        return (origins.size() == 1u) ? *origins.begin() : unwrap_passthrough(ids_t);
    };
    auto shares_ids_root = [&](const ggml_tensor * idx_t, const ggml_tensor * ids_root) -> bool {
        if (!idx_t || !ids_root) return false;
        return canonicalize_ids_root(idx_t) == ids_root;
    };
    // Validate router broadcast scale: must broadcast along ne[0]==1 with exact selected route/token dims matching
    // `act_t` and the selected-view IDs `(expected_n_used, expected_n_tok)` (kept separate from canonical full-width
    // ARGSORT identity `ids_root` for ggml_argsort_top_k!), AND trace every operand (including GET_ROWS table src[0])
    // to recognized routing provenance.
    auto is_router_broadcast_scale = [&](const ggml_tensor * scale_t, const ggml_tensor * act_t,
                                         const ggml_tensor * ids_root,
                                         int64_t expected_n_used, int64_t expected_n_tok) -> bool {
        if (!scale_t || !act_t) return false;
        auto sit = node_idx_.find(scale_t);
        auto ait = node_idx_.find(act_t);
        if (sit == node_idx_.end() || ait == node_idx_.end()) return false;
        const auto & sns = nodes_[sit->second];
        const auto & ans = nodes_[ait->second];
        if (sns.ne[0] != 1 || sns.ne[3] != 1 || mm_node_to_weight.count(scale_t)) return false;
        if (sns.ne[1] != ans.ne[1] || sns.ne[2] != ans.ne[2]) return false;
        if (expected_n_used > 0 && expected_n_tok > 0) {
            if (sns.ne[1] != expected_n_used || sns.ne[2] != expected_n_tok) return false;
        }
        if (ids_root) {
            auto idit = node_idx_.find(ids_root);
            if (idit == node_idx_.end()) return false;
            const auto & idns = nodes_[idit->second];
            if (sns.ne[2] != idns.ne[1]) return false;
            if (idns.op == GGML_OP_ARGSORT) {
                // ggml_argsort_top_k views [n_used, T] out of full-width ARGSORT [n_expert, T] (ggml.c:6330-6344).
                if (sns.ne[1] <= 0 || sns.ne[1] > idns.ne[0]) return false;
            } else {
                if (sns.ne[1] != idns.ne[0]) return false;
            }
        }
        // Walk backward through arithmetic/shape ops to confirm routing provenance.
        std::vector<const ggml_tensor *> stack{ scale_t };
        std::unordered_set<const ggml_tensor *> seen_r;
        bool has_routing_origin = false;
        bool has_disallowed_origin = false;
        while (!stack.empty()) {
            const ggml_tensor * cur = stack.back();
            stack.pop_back();
            if (!cur || !seen_r.insert(cur).second) continue;
            auto it = node_idx_.find(cur);
            if (it == node_idx_.end()) { has_disallowed_origin = true; continue; }
            const auto & cns = nodes_[it->second];
            if (cns.op == GGML_OP_MUL_MAT) {
                auto wit = mm_node_to_weight.find(cur);
                if (wit != mm_node_to_weight.end()) {
                    auto tit = tensor_rec_idx.find(wit->second);
                    if (tit != tensor_rec_idx.end() && (topo.tensors[tit->second].role_flags & AMP_ROLE_MOE_ROUTER) != 0u) {
                        has_routing_origin = true;
                        continue;
                    }
                }
                has_disallowed_origin = true;
                continue;
            }
            if (cns.op == GGML_OP_GET_ROWS && cns.src[0] && cns.src[1]) {
                // Validate BOTH routing indices (src[1]) AND gathered table provenance (src[0])!
                // Rejects sigmoid(GET_ROWS(arbitrary_table, ids)) while accepting GET_ROWS(router_probs, selected_experts).
                if (ids_root && shares_ids_root(cns.src[1], ids_root)) {
                    stack.push_back(cns.src[0]);
                    continue;
                }
                has_disallowed_origin = true;
                continue;
            }
            if (cns.op == GGML_OP_ARGSORT || cns.op == GGML_OP_TOP_K) {
                if (ids_root && canonicalize_ids_root(cur) == ids_root) {
                    has_routing_origin = true;
                    continue;
                }
                const ggml_tensor * p = logical_parent(cns);
                if (p) stack.push_back(p);
                else   has_disallowed_origin = true;
                continue;
            }
            // Trace through router activations (SOFT_MAX, SIGMOID, EXP) to verify an actual
            // routing decision upstream — never accept arbitrary sigmoid(fake_scale) / softmax(fake_scale)!
            if (cns.op == GGML_OP_SOFT_MAX ||
                (cns.op == GGML_OP_UNARY && ((ggml_unary_op) cns.op_sub == GGML_UNARY_OP_SIGMOID ||
                                             (ggml_unary_op) cns.op_sub == GGML_UNARY_OP_EXP))) {
                const ggml_tensor * p = logical_parent(cns);
                if (p) stack.push_back(p);
                else   has_disallowed_origin = true;
                continue;
            }
            if (cns.op == GGML_OP_NONE && cns.view_src == nullptr) {
                if (cns.is_weights_buf || is_2d_or_3d_weight_shape(cur) || is_1d_norm_leaf(cur, cns.name)) {
                    has_disallowed_origin = true;
                    continue;
                }
                // Synthetic unit-test router weight leaf: must carry explicit router/prob/weight/mask name and exact [1, K, T] dims.
                const std::string & nm = cns.name;
                const bool router_leaf_name =
                    nm.find("router") != std::string::npos || nm.find("probs") != std::string::npos ||
                    nm.find("moe_weight") != std::string::npos || nm.find("sel_w") != std::string::npos ||
                    nm.find("cold_mask") != std::string::npos || nm.find("hot_mask") != std::string::npos;
                if (!require_weights_buffer_ && router_leaf_name && cns.ne[0] == 1 && cns.ne[1] == sns.ne[1] && cns.ne[2] == sns.ne[2]) {
                    has_routing_origin = true;
                } else {
                    has_disallowed_origin = true;
                }
                continue;
            }
            if (is_passthrough_op(cns.op) || cns.op == GGML_OP_PERMUTE || cns.op == GGML_OP_TRANSPOSE ||
                cns.op == GGML_OP_SCALE || cns.op == GGML_OP_CPY || cns.op == GGML_OP_CLAMP ||
                cns.op == GGML_OP_SUM_ROWS || cns.op == GGML_OP_REPEAT) {
                const ggml_tensor * p = logical_parent(cns);
                if (p) stack.push_back(p);
                continue;
            }
            if (cns.op == GGML_OP_MUL || cns.op == GGML_OP_DIV || cns.op == GGML_OP_ADD || cns.op == GGML_OP_SUB) {
                const bool s0_bias = (cns.op == GGML_OP_ADD || cns.op == GGML_OP_SUB) && cns.src[0] && is_admitted_1d_param(cns.src[0]);
                const bool s1_bias = (cns.op == GGML_OP_ADD || cns.op == GGML_OP_SUB) && cns.src[1] && is_admitted_1d_param(cns.src[1]);
                if (cns.src[0] && !s0_bias) stack.push_back(cns.src[0]);
                if (cns.src[1] && !s1_bias) stack.push_back(cns.src[1]);
                continue;
            }
            has_disallowed_origin = true;
        }
        return has_routing_origin && !has_disallowed_origin;
    };
    // Genuine per-expert norm weight name check (suffix/token boundary, never arbitrary substring like "abnormal").
    auto is_expert_norm_weight_name = [](const std::string & cn) -> bool {
        static constexpr const char * kWeightSuffix = ".weight";
        const size_t wlen = 7u;
        if (cn.size() <= wlen || cn.compare(cn.size() - wlen, wlen, kWeightSuffix) != 0) return false;
        const std::string stem = cn.substr(0, cn.size() - wlen);
        auto ends_with = [](const std::string & s, const char * suf) -> bool {
            const size_t slen = std::strlen(suf);
            return s.size() >= slen && s.compare(s.size() - slen, slen, suf) == 0;
        };
        return stem == "norm" || stem == "norm_exps" ||
               ends_with(stem, "_norm") || ends_with(stem, ".norm") ||
               ends_with(stem, "_norm_exps") || ends_with(stem, ".norm_exps");
    };
    // Recognizes gathered per-expert norm weights (src/llama-graph.cpp:4925-4937):
    // GET_ROWS(admitted_2d_norm_weight [n_embd, n_expert], ids) -> reshape/passthrough to [n_embd, K_USED, T].
    // Strictly requires RMS/layer-normed activation, feature-width > 1 matching `act_t`, exact table expert
    // cardinality `ne[1] == expected_n_expert`, genuine norm weight name semantics, and matching routing IDs.
    auto is_gathered_expert_norm = [&](const ggml_tensor * t, const ggml_tensor * act_t,
                                       const ggml_tensor * ids_root,
                                       int64_t expected_n_used, int64_t expected_n_tok,
                                       int64_t expected_n_expert) -> bool {
        if (!t || !act_t || !ids_root || expected_n_expert <= 1) return false;
        auto tit = node_idx_.find(t);
        auto ait = node_idx_.find(act_t);
        if (tit == node_idx_.end() || ait == node_idx_.end()) return false;
        const auto & tns = nodes_[tit->second];
        const auto & ans = nodes_[ait->second];
        // Must scale an RMS/layer-normalized routed activation and match full feature width (ne[0] > 1)
        // plus active route/token dimensions of `act_t` (src/llama-graph.cpp:4930-4938).
        if (ans.op != GGML_OP_RMS_NORM && ans.op != GGML_OP_NORM) return false;
        if (tns.ne[0] <= 1 || tns.ne[0] != ans.ne[0] || tns.ne[3] != 1) return false;
        if (tns.ne[1] != ans.ne[1] || tns.ne[2] != ans.ne[2]) return false;
        if (expected_n_used > 0 && expected_n_tok > 0) {
            if (tns.ne[1] != expected_n_used || tns.ne[2] != expected_n_tok) return false;
        }
        const ggml_tensor * cur = t;
        std::unordered_set<const ggml_tensor *> seen;
        while (cur && seen.insert(cur).second) {
            auto it = node_idx_.find(cur);
            if (it == node_idx_.end()) return false;
            const auto & ns = nodes_[it->second];
            if (ns.op == GGML_OP_GET_ROWS && ns.src[0] && ns.src[1]) {
                // Validate immediate GET_ROWS operand dimensions before unwrapping views/passthroughs
                // (rejects truncated views like [n_embd, E-1] of an admitted [n_embd, E] norm table).
                const ggml_tensor * src0 = ns.src[0];
                if (src0->ne[0] <= 1 || src0->ne[0] != ans.ne[0] || src0->ne[1] != expected_n_expert ||
                    src0->ne[2] != 1 || src0->ne[3] != 1) return false;
                auto s0it = node_idx_.find(src0);
                if (s0it != node_idx_.end() && nodes_[s0it->second].op == GGML_OP_VIEW &&
                    nodes_[s0it->second].view_offs != 0u) return false;
                const ggml_tensor * tbl = unwrap_logical_param(src0);
                if (!tbl || !is_admitted_weight_leaf(tbl)) return false;
                // Require genuine 2D [n_embd, n_expert] backing norm weight table matching exact expert count.
                if (tbl->ne[0] <= 1 || tbl->ne[0] != ans.ne[0] || tbl->ne[1] != expected_n_expert ||
                    tbl->ne[2] != 1 || tbl->ne[3] != 1) return false;
                const std::string cn = canonical_tensor_name(tbl->name);
                if (!is_expert_norm_weight_name(cn)) return false;
                return shares_ids_root(ns.src[1], ids_root);
            }
            if (is_passthrough_op(ns.op)) {
                cur = logical_parent(ns);
                continue;
            }
            return false;
        }
        return false;
    };

    // Track qualifying MUL_MAT node sites per weight name; a shared/looped weight is tagged ONLY if all its sites qualify.
    std::unordered_map<std::string, std::unordered_set<const ggml_tensor *>> bn_qualified_sites;

    // Pass A: walk backward from every MUL_MAT_ID activation input (src[1]) with visited-node termination
    // (no fixed depth limit), supporting pre-weighted REPEAT (llama-graph.cpp:4657) + validated router scales,
    // and stopping at residual ADDs, activations, or earlier MUL_MAT_IDs.
    for (const auto & site : matmul_sites_) {
        if (!site.is_moe_id) continue;
        auto sit = node_idx_.find(site.node_ptr);
        if (sit == node_idx_.end()) continue;
        const ggml_tensor * site_ids_t = nodes_[sit->second].src[2];
        const ggml_tensor * site_ids_root = canonicalize_ids_root(site_ids_t);
        int64_t site_n_used = 0, site_n_tok = 0;
        if (site_ids_t) {
            auto id_it = node_idx_.find(site_ids_t);
            if (id_it != node_idx_.end()) {
                site_n_used = nodes_[id_it->second].ne[0];
                site_n_tok  = nodes_[id_it->second].ne[1];
            }
        }
        const ggml_tensor * cur = nodes_[sit->second].src[1];
        std::unordered_set<const ggml_tensor *> seen_back;
        while (cur != nullptr && seen_back.insert(cur).second) {
            auto it = node_idx_.find(cur);
            if (it == node_idx_.end()) break;
            const auto & cns = nodes_[it->second];
            if (cns.op == GGML_OP_MUL_MAT) {
                auto wit = mm_node_to_weight.find(cur);
                if (wit != mm_node_to_weight.end()) {
                    bn_qualified_sites[wit->second].insert(cur);
                }
                break;
            }
            if (cns.op == GGML_OP_MUL_MAT_ID) {
                break; // Do not cross down_exps -> up_exps boundary
            }
            if (is_bottleneck_unary_step(cns.op)) {
                cur = logical_parent(cns);
                continue;
            }
            if (cns.op == GGML_OP_REPEAT && cns.src[0]) {
                // Pre-weighted MoE input broadcasts [D, 1, T] -> [D, n_expert_used, T] along route axis 1 (llama-graph.cpp:4657).
                auto pit = node_idx_.find(cns.src[0]);
                if (pit != node_idx_.end()) {
                    const auto & pns = nodes_[pit->second];
                    if (pns.ne[0] == cns.ne[0] && pns.ne[1] == 1 && pns.ne[2] == cns.ne[2] && pns.ne[3] == cns.ne[3]) {
                        cur = cns.src[0];
                        continue;
                    }
                }
                break;
            }
            if (cns.op == GGML_OP_MUL && cns.src[0] && cns.src[1]) {
                // Allow admitted 1D norm weight or validated router broadcast scale ([1, K, T]), never arbitrary ne[0]==1 tensors.
                const bool s0_ok = is_admitted_1d_param(cns.src[0]) || is_router_broadcast_scale(cns.src[0], cns.src[1], site_ids_root, site_n_used, site_n_tok);
                const bool s1_ok = is_admitted_1d_param(cns.src[1]) || is_router_broadcast_scale(cns.src[1], cns.src[0], site_ids_root, site_n_used, site_n_tok);
                if (s1_ok && !s0_ok) { cur = cns.src[0]; continue; }
                if (s0_ok && !s1_ok) { cur = cns.src[1]; continue; }
                break;
            }
            if (cns.op == GGML_OP_ADD && cns.src[0] && cns.src[1]) {
                // Allow an admitted 1D bias leaf ONLY; stop at any residual / activation ADD (including 1-token [D,1,1,1]!).
                const bool b0 = is_admitted_1d_param(cns.src[0]);
                const bool b1 = is_admitted_1d_param(cns.src[1]);
                if (b1 && !b0) { cur = cns.src[0]; continue; }
                if (b0 && !b1) { cur = cns.src[1]; continue; }
                break;
            }
            break;
        }
    }

    // Pass B: bottom-up structured routed provenance propagation with exact route-axis coverage and projection stage.
    // Requires a genuine complete routed reduction:
    // - SUM_ROWS over the verified route axis (ne[0] == n_routes), OR
    // - disjoint complete VIEW+ADD slice sum covering ALL {0..n_routes-1} of the same slab, OR
    // - 2-bucket hot+cold merge of two distinct reduced slabs sharing ids_root and stage, OR
    // - top-k == 1 single-route output.
    // Strictly rejects duplicated/incomplete slices, intermediate unreduced slices, residual ADDs, and shared-expert merges.
    struct RoutedProv {
        const ggml_tensor * ids_root     = nullptr;
        const ggml_tensor * slab_root    = nullptr;
        int64_t             ids_n_used   = 0;
        int64_t             ids_n_tok    = 0;
        int64_t             n_experts    = 0;
        int                 n_routes     = 0;
        int                 route_axis   = -1;
        size_t              route_stride = 0;
        int                 stage        = 0;
        bool                has_routed   = false;
        bool                is_slice     = false;
        std::set<int>       routes;
        bool                reduced      = false;
    };
    std::vector<RoutedProv> rprov(nodes_.size());
    auto prov_of = [&](const ggml_tensor * t) -> RoutedProv {
        if (!t) return RoutedProv{};
        auto it = node_idx_.find(t);
        return (it != node_idx_.end()) ? rprov[it->second] : RoutedProv{};
    };
    auto reconcile_n_experts = [](int64_t a, int64_t b) -> int64_t {
        return (a > 0 && b > 0 && a == b) ? a : 0;
    };
    auto is_reduction_complete = [](const RoutedProv & p) -> bool {
        return p.has_routed && (p.reduced || (!p.is_slice && p.n_routes == 1 && p.ids_n_tok == 1));
    };
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const auto & ns = nodes_[i];
        if (ns.op == GGML_OP_MUL_MAT_ID) {
            const RoutedProv in_p = prov_of(ns.src[1]);
            const ggml_tensor * ids_r = canonicalize_ids_root(ns.src[2]);
            int64_t sel_used = ns.ne[1], sel_tok = ns.ne[2];
            if (ns.src[2]) {
                auto id_it = node_idx_.find(ns.src[2]);
                if (id_it != node_idx_.end()) {
                    sel_used = nodes_[id_it->second].ne[0];
                    sel_tok  = nodes_[id_it->second].ne[1];
                }
            }
            int64_t n_exp = 0;
            const int64_t w_n_exp = (ns.src[0] && ns.src[0]->ne[2] > 0) ? ns.src[0]->ne[2] : 0;
            bool ids_remapped = false;
            if (ns.src[2]) {
                const ggml_tensor * cur_id = ns.src[2];
                std::unordered_set<const ggml_tensor *> seen_id;
                while (cur_id && seen_id.insert(cur_id).second) {
                    auto cid_it = node_idx_.find(cur_id);
                    if (cid_it == node_idx_.end()) break;
                    const auto & cins = nodes_[cid_it->second];
                    if (cins.op == GGML_OP_GET_ROWS) { ids_remapped = true; break; }
                    if (is_passthrough_op(cins.op) || cins.op == GGML_OP_CPY) {
                        cur_id = logical_parent(cins);
                        continue;
                    }
                    break;
                }
            }
            bool has_argsort_n_exp = false;
            if (ids_r) {
                auto ir_it = node_idx_.find(ids_r);
                if (ir_it != node_idx_.end() && nodes_[ir_it->second].op == GGML_OP_ARGSORT &&
                    nodes_[ir_it->second].ne[0] > 0) {
                    has_argsort_n_exp = true;
                    n_exp = nodes_[ir_it->second].ne[0];
                    if (!ids_remapped && w_n_exp > 0 && n_exp != w_n_exp) {
                        n_exp = 0; // explicit unremapped ARGSORT vs weight expert mismatch — preserve rejection!
                    }
                }
            }
            if (!has_argsort_n_exp && !ids_remapped) {
                n_exp = w_n_exp;
            }
            const bool same_routed_chain = (in_p.has_routed && in_p.ids_root == ids_r &&
                                            in_p.ids_n_used == sel_used && in_p.ids_n_tok == sel_tok);
            if (same_routed_chain) {
                n_exp = reconcile_n_experts(in_p.n_experts, n_exp);
            }
            rprov[i].has_routed   = true;
            rprov[i].ids_root     = ids_r;
            rprov[i].slab_root    = ns.ptr;
            rprov[i].ids_n_used   = sel_used;
            rprov[i].ids_n_tok    = sel_tok;
            rprov[i].n_experts    = n_exp;
            rprov[i].n_routes     = (int) ns.ne[1];
            rprov[i].route_axis   = 1;
            rprov[i].route_stride = ns.nb[1];
            rprov[i].stage        = (same_routed_chain && !in_p.reduced) ? (in_p.stage + 1) : 1;
            // Keep reduced=false on MUL_MAT_ID even when K_USED==1 so single-route activation/stage chains
            // preserve full cardinality provenance; single-route reduction happens explicitly at VIEW_2D / RESHAPE / SUM.
            rprov[i].reduced      = false;
        } else if (ns.op == GGML_OP_SUM_ROWS) {
            const ggml_tensor * par = logical_parent(ns);
            auto pit = node_idx_.find(par);
            const RoutedProv p = prov_of(par);
            if (p.has_routed && !p.reduced && !p.is_slice && pit != node_idx_.end() &&
                p.route_axis == 0 && p.n_routes > 0 && nodes_[pit->second].ne[0] == p.n_routes) {
                rprov[i] = p;
                rprov[i].reduced    = true;
                rprov[i].route_axis = -1;
                rprov[i].routes.clear();
            }
        } else if (ns.op == GGML_OP_SUM) {
            const RoutedProv p = prov_of(logical_parent(ns));
            if (p.has_routed && !p.reduced && !p.is_slice && p.n_routes > 0) {
                rprov[i] = p;
                rprov[i].reduced    = true;
                rprov[i].route_axis = -1;
                rprov[i].routes.clear();
            }
        } else if (ns.op == GGML_OP_PERMUTE || ns.op == GGML_OP_TRANSPOSE) {
            const ggml_tensor * par = logical_parent(ns);
            auto pit = node_idx_.find(par);
            const RoutedProv p = prov_of(par);
            if (p.has_routed && pit != node_idx_.end()) {
                if (p.reduced) {
                    rprov[i] = p;
                } else if (!p.is_slice && p.route_axis >= 0 && p.route_axis < 4) {
                    const auto & pns = nodes_[pit->second];
                    int new_ax = -1;
                    if (ns.op == GGML_OP_TRANSPOSE) {
                        new_ax = (p.route_axis == 0) ? 1 : (p.route_axis == 1 ? 0 : p.route_axis);
                    } else {
                        for (int d = 0; d < 4; ++d) {
                            if (ns.ne[d] == pns.ne[p.route_axis] && ns.nb[d] == pns.nb[p.route_axis]) {
                                new_ax = d;
                                break;
                            }
                        }
                    }
                    if (new_ax >= 0 && ns.ne[new_ax] == p.n_routes) {
                        rprov[i] = p;
                        rprov[i].route_axis   = new_ax;
                        rprov[i].route_stride = ns.nb[new_ax];
                    }
                }
            }
        } else if (ns.op == GGML_OP_VIEW) {
            const ggml_tensor * par = logical_parent(ns);
            auto pit = node_idx_.find(par);
            const RoutedProv p = prov_of(par);
            if (p.has_routed && pit != node_idx_.end()) {
                const auto & pns = nodes_[pit->second];
                // GGML accumulates view_offs against the backing tensor (ggml.c:2651-2653); compute relative offset vs parent.
                const bool same_backing = (ns.view_src == par) || (pns.view_src != nullptr && ns.view_src == pns.view_src);
                const size_t base_offs  = (pns.view_src != nullptr && ns.view_src == pns.view_src) ? pns.view_offs : 0u;
                const bool rel_valid    = same_backing && (ns.view_offs >= base_offs);
                const size_t rel_offs   = rel_valid ? (ns.view_offs - base_offs) : 0u;
                const bool is_identity_view = (rel_valid && rel_offs == 0u &&
                    ns.ne[0] == pns.ne[0] && ns.ne[1] == pns.ne[1] && ns.ne[2] == pns.ne[2] && ns.ne[3] == pns.ne[3] &&
                    ns.nb[0] == pns.nb[0] && ns.nb[1] == pns.nb[1] && ns.nb[2] == pns.nb[2]);
                if (is_identity_view) {
                    // Shape-identical view (including K_USED==1, T==1 and nested views): preserve provenance verbatim!
                    rprov[i] = p;
                } else if (p.reduced) {
                    // Non-identity views on an already-reduced tensor are not admitted.
                } else if (rel_valid && !p.is_slice && p.route_axis == 1 && pns.nb[0] > 0 &&
                           ns.ne[0] > 0 && ns.ne[0] < pns.ne[0] &&
                           ns.ne[1] == pns.ne[1] && ns.ne[2] == pns.ne[2] && ns.ne[3] == pns.ne[3] &&
                           ns.nb[0] == pns.nb[0] && ns.nb[1] == pns.nb[1] && ns.nb[2] == pns.nb[2] &&
                           (rel_offs % pns.nb[0]) == 0u &&
                           (rel_offs / pns.nb[0]) + (size_t) ns.ne[0] <= (size_t) pns.ne[0]) {
                    // Fused gate_up feature-axis split view [n_ff, K_USED, T] from [2*n_ff, K_USED, T]
                    // (src/llama-graph.cpp:4687-4689): preserves route dims, stage, and n_experts!
                    rprov[i] = p;
                } else if (rel_valid && !p.is_slice && p.n_routes >= 1 && p.route_axis == 1 && p.route_stride > 0 &&
                           ns.ne[0] == pns.ne[0] && ns.ne[1] == pns.ne[2] && ns.ne[2] == 1 && ns.ne[3] == 1 &&
                           ns.nb[0] == pns.nb[0] && ns.nb[1] == pns.nb[2]) {
                    // Single 2D [D, T] route slice view from [D, K_USED, T] with exact element & token strides
                    // (nb[0] == pns.nb[0] and nb[1] == pns.nb[2]) at an exact route_stride offset multiple.
                    // For K_USED == 1 with T > 1 (src/llama-graph.cpp:5009-5010), slice 0 IS the reduced output.
                    if ((rel_offs % p.route_stride) == 0u) {
                        const size_t r_idx = rel_offs / p.route_stride;
                        if ((int) r_idx < p.n_routes) {
                            rprov[i] = p;
                            rprov[i].routes.clear();
                            if (p.n_routes == 1) {
                                rprov[i].is_slice   = false;
                                rprov[i].reduced    = true;
                                rprov[i].route_axis = -1;
                            } else {
                                rprov[i].is_slice = true;
                                rprov[i].reduced  = false;
                                rprov[i].routes.insert((int) r_idx);
                            }
                        }
                    }
                }
            }
        } else if (ns.op == GGML_OP_RESHAPE) {
            const ggml_tensor * par = logical_parent(ns);
            auto pit = node_idx_.find(par);
            const RoutedProv p = prov_of(par);
            if (p.has_routed) {
                const bool is_identity_reshape = (pit != node_idx_.end() &&
                    ns.ne[0] == nodes_[pit->second].ne[0] && ns.ne[1] == nodes_[pit->second].ne[1] &&
                    ns.ne[2] == nodes_[pit->second].ne[2] && ns.ne[3] == nodes_[pit->second].ne[3]);
                if (is_identity_reshape || p.reduced) {
                    rprov[i] = p;
                } else if (!p.is_slice && p.n_routes == 1 && p.route_axis == 1 && pit != node_idx_.end() &&
                           ns.ne[0] == nodes_[pit->second].ne[0] && ns.ne[1] == nodes_[pit->second].ne[2] &&
                           ns.ne[2] == 1 && ns.ne[3] == 1) {
                    // Single-route [D, 1, T] -> [D, T] squeeze reduction (T > 1).
                    rprov[i] = p;
                    rprov[i].reduced    = true;
                    rprov[i].route_axis = -1;
                    rprov[i].routes.clear();
                } else if (!p.is_slice && p.route_axis >= 0 && p.route_axis < 4 && ns.ne[p.route_axis] == p.n_routes) {
                    rprov[i] = p;
                    rprov[i].route_stride = ns.nb[p.route_axis];
                }
            }
        } else if (ns.op == GGML_OP_CONT || ns.op == GGML_OP_DUP || ns.op == GGML_OP_CPY ||
                   ns.op == GGML_OP_RMS_NORM || ns.op == GGML_OP_NORM || ns.op == GGML_OP_L2_NORM ||
                   ns.op == GGML_OP_SCALE || ns.op == GGML_OP_ADD_ID) {
            const RoutedProv p = prov_of(logical_parent(ns));
            if (p.has_routed) {
                rprov[i] = p;
                if (!p.reduced && !p.is_slice && p.route_axis >= 0 && p.route_axis < 4 && ns.ne[p.route_axis] == p.n_routes) {
                    rprov[i].route_stride = ns.nb[p.route_axis];
                }
            }
        } else if (ns.op == GGML_OP_UNARY || ns.op == GGML_OP_GLU ||
                   ns.op == GGML_OP_SQR || ns.op == GGML_OP_SQRT || ns.op == GGML_OP_LOG ||
                   ns.op == GGML_OP_SIN || ns.op == GGML_OP_COS ||
                   ns.op == GGML_OP_CLAMP || ns.op == GGML_OP_LEAKY_RELU) {
            // Propagate unreduced stage & n_experts info through ALL shape-preserving expert activations
            // (SILU/RELU/RELU_SQR/CLAMP/SQR/LEAKY_RELU/SwiGLU/etc.) so down_exps reconciles upstream cardinality.
            // Split binary GLU (src[0] && src[1]) reconciles BOTH routed operands symmetrically!
            if (ns.op == GGML_OP_GLU && ns.src[0] && ns.src[1]) {
                const RoutedProv p0 = prov_of(ns.src[0]);
                const RoutedProv p1 = prov_of(ns.src[1]);
                if (p0.has_routed && p1.has_routed && !p0.reduced && !p1.reduced &&
                    p0.ids_root != nullptr && p0.ids_root == p1.ids_root &&
                    p0.ids_n_used == p1.ids_n_used && p0.ids_n_tok == p1.ids_n_tok && p0.stage == p1.stage) {
                    rprov[i] = p0;
                    rprov[i].slab_root = ns.ptr;
                    rprov[i].n_experts = reconcile_n_experts(p0.n_experts, p1.n_experts);
                    rprov[i].reduced   = false;
                    if (!p0.is_slice && p0.route_axis >= 0 && p0.route_axis < 4 && ns.ne[p0.route_axis] == p0.n_routes) {
                        rprov[i].route_stride = ns.nb[p0.route_axis];
                    }
                }
            } else {
                const RoutedProv p = prov_of(logical_parent(ns));
                if (p.has_routed && !p.reduced) {
                    rprov[i] = p;
                    rprov[i].reduced = false;
                    if (!p.is_slice && p.route_axis >= 0 && p.route_axis < 4 && ns.ne[p.route_axis] == p.n_routes) {
                        rprov[i].route_stride = ns.nb[p.route_axis];
                    }
                }
            }
        } else if (ns.op == GGML_OP_MUL && ns.src[0] && ns.src[1]) {
            const RoutedProv p0 = prov_of(ns.src[0]);
            const RoutedProv p1 = prov_of(ns.src[1]);
            if (p0.has_routed && !p1.has_routed &&
                (is_admitted_1d_param(ns.src[1]) || is_router_broadcast_scale(ns.src[1], ns.src[0], p0.ids_root, p0.ids_n_used, p0.ids_n_tok) ||
                 is_gathered_expert_norm(ns.src[1], ns.src[0], p0.ids_root, p0.ids_n_used, p0.ids_n_tok, p0.n_experts))) {
                rprov[i] = p0;
                if (!p0.reduced && !p0.is_slice && p0.route_axis >= 0 && p0.route_axis < 4 && ns.ne[p0.route_axis] == p0.n_routes) {
                    rprov[i].route_stride = ns.nb[p0.route_axis];
                }
            } else if (p1.has_routed && !p0.has_routed &&
                (is_admitted_1d_param(ns.src[0]) || is_router_broadcast_scale(ns.src[0], ns.src[1], p1.ids_root, p1.ids_n_used, p1.ids_n_tok) ||
                 is_gathered_expert_norm(ns.src[0], ns.src[1], p1.ids_root, p1.ids_n_used, p1.ids_n_tok, p1.n_experts))) {
                rprov[i] = p1;
                if (!p1.reduced && !p1.is_slice && p1.route_axis >= 0 && p1.route_axis < 4 && ns.ne[p1.route_axis] == p1.n_routes) {
                    rprov[i].route_stride = ns.nb[p1.route_axis];
                }
            } else if (p0.has_routed && p1.has_routed && !p0.reduced && !p1.reduced &&
                       p0.ids_root != nullptr && p0.ids_root == p1.ids_root &&
                       p0.ids_n_used == p1.ids_n_used && p0.ids_n_tok == p1.ids_n_tok && p0.stage == p1.stage) {
                // Elementwise SwiGLU/GeGLU gate * up within the same routed expert stage (unreduced)
                rprov[i] = p0;
                rprov[i].slab_root = ns.ptr;
                rprov[i].n_experts = reconcile_n_experts(p0.n_experts, p1.n_experts);
                rprov[i].reduced   = false;
            }
        } else if (ns.op == GGML_OP_ADD && ns.src[0] && ns.src[1]) {
            const RoutedProv p0 = prov_of(ns.src[0]);
            const RoutedProv p1 = prov_of(ns.src[1]);
            if (p0.has_routed && p1.has_routed) {
                if (p0.is_slice && p1.is_slice && p0.slab_root != nullptr && p0.slab_root == p1.slab_root &&
                    p0.n_routes == p1.n_routes && p0.stage == p1.stage) {
                    // Multi-token VIEW-slice reduction tree: require STRICT disjoint route indices & full coverage!
                    bool overlap = false;
                    for (int r : p1.routes) {
                        if (p0.routes.count(r)) { overlap = true; break; }
                    }
                    if (!overlap) {
                        rprov[i] = p0;
                        rprov[i].n_experts = reconcile_n_experts(p0.n_experts, p1.n_experts);
                        rprov[i].routes.insert(p1.routes.begin(), p1.routes.end());
                        rprov[i].reduced = ((int) rprov[i].routes.size() == p0.n_routes);
                    }
                } else if (!p0.reduced && !p1.reduced && !p0.is_slice && !p1.is_slice &&
                           p0.ids_root != nullptr && p0.ids_root == p1.ids_root &&
                           p0.ids_n_used == p1.ids_n_used && p0.ids_n_tok == p1.ids_n_tok &&
                           p0.slab_root != p1.slab_root && p0.stage == p1.stage &&
                           p0.n_routes == p1.n_routes && p0.route_axis == p1.route_axis && p0.route_axis >= 0) {
                    // 2-bucket hot+cold merge of two distinct unreduced slabs sharing canonical ids_root & stage
                    // (llama-graph.cpp:4322, 4899, 4906); stays unreduced until build_moe_reduce!
                    rprov[i] = p0;
                    rprov[i].slab_root    = ns.ptr;
                    rprov[i].n_experts    = reconcile_n_experts(p0.n_experts, p1.n_experts);
                    rprov[i].route_stride = ns.nb[p0.route_axis];
                    rprov[i].reduced      = false;
                } else if (is_reduction_complete(p0) && is_reduction_complete(p1) &&
                           p0.ids_root != nullptr && p0.ids_root == p1.ids_root &&
                           p0.slab_root != p1.slab_root && p0.stage == p1.stage) {
                    // 2-bucket hot+cold merge of two distinct reduced slabs sharing the same routing decision & stage
                    rprov[i].has_routed = true;
                    rprov[i].reduced    = true;
                    rprov[i].ids_root   = p0.ids_root;
                    rprov[i].slab_root  = ns.ptr;
                    rprov[i].n_experts  = reconcile_n_experts(p0.n_experts, p1.n_experts);
                    rprov[i].stage      = p0.stage;
                }
                // Duplicated/incomplete slices, residual ADDs, shared-expert merges, or unrelated routed branches clear provenance!
            } else if (is_reduction_complete(p0) && is_admitted_1d_param(ns.src[1])) {
                rprov[i] = p0;
            } else if (is_reduction_complete(p1) && is_admitted_1d_param(ns.src[0])) {
                rprov[i] = p1;
            }
        }
    }
    for (const auto & site : matmul_sites_) {
        if (site.is_moe_id) continue;
        auto sit = node_idx_.find(site.node_ptr);
        if (sit == node_idx_.end()) continue;
        const RoutedProv p = prov_of(nodes_[sit->second].src[1]);
        if (is_reduction_complete(p)) {
            bn_qualified_sites[site.weight_name].insert(site.node_ptr);
        }
    }

    // Apply AMP_ROLE_MOE_BOTTLENECK only to admitted 2D weights whose EVERY MUL_MAT site qualified,
    // and clear size-derived AMP_ROLE_STRUCTURAL (preserving named structural tensors).
    for (const auto & kv : bn_qualified_sites) {
        const std::string & wname = kv.first;
        if (kv.second.size() != weight_site_count[wname]) continue; // shared/looped alias used outside bottleneck path
        auto tit = tensor_rec_idx.find(wname);
        if (tit == tensor_rec_idx.end()) continue;
        auto & rec = topo.tensors[tit->second];
        if (rec.ne[2] > 1) continue;
        if ((rec.role_flags & (AMP_ROLE_MOE_ROUTER | AMP_ROLE_OUTPUT | AMP_ROLE_EMBED)) != 0u) continue;
        rec.role_flags |= AMP_ROLE_MOE_BOTTLENECK;
        if (!amp_is_named_structural_tensor(rec.name)) {
            rec.role_flags &= ~AMP_ROLE_STRUCTURAL;
        }
    }

    return topo;
}

} // namespace amp
