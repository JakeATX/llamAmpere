#include "amp_global_alloc.h"
#include "amp_mckp_alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>

namespace amp {

namespace {

static double exact_median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n & 1u) return v[n / 2u];
    return 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

// Solve 4x4 linear system A * x = b via Gaussian elimination with partial pivoting.
static bool solve_4x4(double A[4][4], double b[4], double x[4]) {
    double M[4][5];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) M[i][j] = A[i][j];
        M[i][4] = b[i];
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        double best = std::fabs(M[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            const double v = std::fabs(M[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (!(best > 1e-18) || !std::isfinite(best)) return false;
        if (piv != col) {
            for (int j = col; j < 5; ++j) std::swap(M[col][j], M[piv][j]);
        }
        const double inv = 1.0 / M[col][col];
        for (int j = col; j < 5; ++j) M[col][j] *= inv;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double f = M[r][col];
            for (int j = col; j < 5; ++j) M[r][j] -= f * M[col][j];
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(M[i][4])) return false;
        x[i] = M[i][4];
    }
    return true;
}

static uint64_t rung_exact_bytes(const AmpGlobalUnit & u, const AmpGlobalRung & r, size_t ridx) {
    if (ridx < u.rung_bytes.size() && u.rung_bytes[ridx] > 0) {
        return u.rung_bytes[ridx];
    }
    if (u.K > 0 && u.M > 0) {
        const size_t eb = amp_exact_tensor_nbytes(r.type, u.K, u.M, 1);
        if (eb > 0) return (uint64_t) eb;
    }
    return (uint64_t) std::llround((double) u.n_params * r.bpw / 8.0);
}

struct UnitHilo {
    ggml_type type_hi         = GGML_TYPE_COUNT;
    ggml_type type_lo         = GGML_TYPE_COUNT;
    int64_t   m_hi            = 0;
    int64_t   m_lo            = 0;
    bool      per_expert_perm = false;
    double    sens_share      = 0.0;
};

struct GroupChoice {
    uint64_t               bytes      = 0;
    double                 distortion = 0.0;
    std::vector<ggml_type> unit_types; // parallel to group.unit_indices
    std::vector<uint64_t>  unit_bytes;
    std::vector<double>    unit_bpw;
    std::vector<double>    unit_dist;
    std::vector<UnitHilo>  unit_hilo;  // empty: no HiLo split; else parallel to unit_types
    // layer bucket group (unit vectors stay empty): hot count (0 = unsplit) and per member the (cold, hot) rung indices
    int64_t                b2_k = -1;
    std::vector<uint16_t>  b2_lo;
    std::vector<uint16_t>  b2_hi;
};

struct AllocGroup {
    std::vector<size_t>      unit_indices;
    std::vector<GroupChoice> choices; // Pareto-optimal: strictly increasing bytes, strictly decreasing distortion
    size_t                   chosen = 0;
    // layer bucket group: [member][tensor][rank in the shared expert order] -> unit index (a member is one tensor or a tied set)
    std::vector<std::vector<std::vector<size_t>>> b2_members;
};

// Keep only strictly Pareto-optimal choices (increasing bytes, strictly decreasing distortion) + upper convex hull?
// No: keep ALL strictly Pareto-optimal points so greedy fill & boundary swaps can exploit non-convex step corners too!
static void prune_pareto(std::vector<GroupChoice> & ch) {
    if (ch.empty()) return;
    std::sort(ch.begin(), ch.end(), [](const GroupChoice & a, const GroupChoice & b) {
        if (a.bytes != b.bytes) return a.bytes < b.bytes;
        return a.distortion < b.distortion;
    });
    std::vector<GroupChoice> out;
    out.reserve(ch.size());
    for (auto & c : ch) {
        if (!out.empty()) {
            if (c.bytes == out.back().bytes) {
                continue; // same bytes, higher/equal distortion
            }
            if (c.distortion >= out.back().distortion - 1e-15 * std::max(1.0, out.back().distortion)) {
                continue; // more bytes for no distortion improvement
            }
        }
        out.push_back(std::move(c));
    }
    ch = std::move(out);
}

// curve[m] = share of the total weight held by the m heaviest entries (m = 0..n); uniform m / n when unusable.
static std::vector<double> share_curve(const double * w, int64_t n) {
    std::vector<double> curve((size_t) n + 1u, 0.0);
    std::vector<double> v;
    double tot = 0.0;
    if (w != nullptr) {
        v.resize((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            const double x = (std::isfinite(w[i]) && w[i] > 0.0) ? w[i] : 0.0;
            v[(size_t) i] = x;
            tot += x;
        }
    }
    if (!(tot > 0.0) || !std::isfinite(tot)) {
        for (int64_t m = 0; m <= n; ++m) curve[(size_t) m] = (double) m / (double) std::max<int64_t>(1, n);
        return curve;
    }
    std::sort(v.begin(), v.end(), std::greater<double>());
    double acc = 0.0;
    for (int64_t m = 1; m <= n; ++m) {
        acc += v[(size_t) (m - 1)];
        curve[(size_t) m] = std::min(1.0, acc / tot);
    }
    curve[(size_t) n] = 1.0;
    return curve;
}

static double row_mass(const double * w, int64_t n) {
    double tot = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        if (std::isfinite(w[i]) && w[i] > 0.0) tot += w[i];
    }
    return tot;
}

// Split sizes m_hi (multiples of 16, both tiers >= 16 rows) on the configured grid.
static std::vector<int64_t> hilo_split_grid(int64_t M_logical, int32_t steps) {
    std::vector<int64_t> out;
    const int64_t Mp = amp_hilo_packed_rows(M_logical);
    if (Mp < 32) return out;
    if (steps <= 0) {
        for (int64_t m = 16; m <= Mp - 16; m += 16) out.push_back(m);
        return out;
    }
    for (int32_t s = 1; s < steps; ++s) {
        int64_t m = (int64_t) std::llround((double) M_logical * (double) s / (double) steps / 16.0) * 16;
        m = std::clamp<int64_t>(m, 16, Mp - 16);
        if (std::find(out.begin(), out.end(), m) == out.end()) out.push_back(m);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// (lo, hi) rung index pairs with bpw(lo) < bpw(hi): neighbours in bpw order among Pareto-best GPU-supported HiLo formats,
// or every GPU-supported pair when non_adjacent.
static std::vector<std::pair<size_t, size_t>> hilo_rung_pairs(const std::vector<AmpGlobalRung> & rungs, bool non_adjacent) {
    std::vector<size_t> cand;
    cand.reserve(rungs.size());
    for (size_t i = 0; i < rungs.size(); ++i) {
        if (amp_hilo_gpu_supported(rungs[i].type)) cand.push_back(i);
    }
    std::stable_sort(cand.begin(), cand.end(), [&](size_t a, size_t b) {
        if (rungs[a].bpw != rungs[b].bpw) return rungs[a].bpw < rungs[b].bpw;
        return rungs[a].rel_mse < rungs[b].rel_mse;
    });
    // Keep only the lowest-distortion rung at each distinct bpw (e.g. AIT4V beats AIT4 at identical 4.03125 bpw).
    std::vector<size_t> ord;
    ord.reserve(cand.size());
    for (size_t idx : cand) {
        if (!ord.empty() && std::fabs(rungs[ord.back()].bpw - rungs[idx].bpw) < 1e-6) continue;
        ord.push_back(idx);
    }
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t i = 0; i < ord.size(); ++i) {
        for (size_t j = i + 1; j < ord.size(); ++j) {
            if (!non_adjacent && j != i + 1) break;
            const auto & lo = rungs[ord[i]];
            const auto & hi = rungs[ord[j]];
            if (!(lo.bpw < hi.bpw) || lo.type == hi.type) continue;
            out.emplace_back(ord[i], ord[j]);
        }
    }
    return out;
}

// Share curve of one unit (dense unit or whole 3D tensor, expert_idx == -1) over its M rows.
static std::vector<double> hilo_unit_curve(const AmpGlobalUnit & u, int64_t E, bool per_expert) {
    const int64_t M = u.M;
    std::vector<double> curve;
    if (u.row_sens.size() == (size_t) (M * E) && E > 1) {
        if (per_expert) {
            // each expert ranks its own rows: mass-weighted mean of the per-expert shares
            curve.assign((size_t) M + 1u, 0.0);
            double tot = 0.0;
            for (int64_t e = 0; e < E; ++e) tot += row_mass(u.row_sens.data() + e * M, M);
            for (int64_t e = 0; e < E; ++e) {
                const double * w = u.row_sens.data() + e * M;
                const double wt = (tot > 0.0) ? row_mass(w, M) / tot : 1.0 / (double) E;
                const std::vector<double> ce = share_curve(w, M);
                for (int64_t m = 0; m <= M; ++m) curve[(size_t) m] += wt * ce[(size_t) m];
            }
        } else {
            std::vector<double> agg((size_t) M, 0.0);
            for (int64_t e = 0; e < E; ++e) {
                for (int64_t r = 0; r < M; ++r) {
                    const double x = u.row_sens[(size_t) (e * M + r)];
                    if (std::isfinite(x) && x > 0.0) agg[(size_t) r] += x;
                }
            }
            curve = share_curve(agg.data(), M);
        }
    } else {
        curve = share_curve(u.row_sens.size() == (size_t) M ? u.row_sens.data() : nullptr, M);
    }
    return curve;
}

// HiLo candidates of a group of index-aligned units (one unit, or a tied set sharing one rung pair and m_hi; each unit
// keeps its own row map).
static void add_hilo_tied(AllocGroup & g, const std::vector<AmpGlobalUnit> & units, const AmpGlobalAllocOptions & opts) {
    const auto & idxs = g.unit_indices;
    if (idxs.empty()) return;
    const AmpGlobalUnit & u0 = units[idxs[0]];
    const int64_t M = u0.M;
    if (u0.K <= 0 || M <= 0 || M < std::max<int64_t>(32, opts.hilo_min_rows)) return;
    const size_t n = idxs.size();
    std::vector<int64_t> Es(n, 1);
    std::vector<bool> per_expert(n, false);
    std::vector<std::vector<double>> curves(n);
    for (size_t k = 0; k < n; ++k) {
        const auto & u = units[idxs[k]];
        if (!u.allow_hilo || u.K <= 0 || u.M != M || u.allowed_rungs.size() != u0.allowed_rungs.size()) return;
        const int64_t KM = u.K * u.M;
        Es[k] = (u.n_params > 0 && KM > 0 && (int64_t) (u.n_params % (uint64_t) KM) == 0) ? (int64_t) (u.n_params / (uint64_t) KM) : 1;
        per_expert[k] = opts.hilo_per_expert_perm && Es[k] > 1;
        curves[k] = hilo_unit_curve(u, Es[k], per_expert[k]);
    }
    const int64_t Mp = amp_hilo_packed_rows(M);
    const auto grid = hilo_split_grid(M, opts.hilo_grid_steps);
    for (const auto & pr : hilo_rung_pairs(u0.allowed_rungs, opts.hilo_non_adjacent_pairs)) {
        for (int64_t m_hi : grid) {
            const int64_t m_lo = Mp - m_hi;
            GroupChoice gc;
            bool ok = true;
            for (size_t k = 0; k < n && ok; ++k) {
                const auto & u  = units[idxs[k]];
                const auto & rl = u.allowed_rungs[pr.first];
                const auto & rh = u.allowed_rungs[pr.second];
                if (!amp_hilo_gpu_supported(rl.type) || !amp_hilo_gpu_supported(rh.type) || !(rl.bpw < rh.bpw) ||
                    !amp_is_type_compatible_for_shape(rh.type, u.K, m_hi, Es[k]) || !amp_is_type_compatible_for_shape(rl.type, u.K, m_lo, Es[k])) {
                    ok = false;
                    break;
                }
                const uint64_t nb = amp_hilo_exact_bytes(rh.type, rl.type, u.K, M, m_hi, Es[k], per_expert[k]);
                if (nb == 0) { ok = false; break; }
                const double S = curves[k][(size_t) std::min(m_hi, M)];
                const double dist = std::max(0.0, u.sens) * (S * rh.rel_mse + (1.0 - S) * rl.rel_mse);
                gc.unit_types.push_back(rh.type);
                gc.unit_bytes.push_back(nb);
                gc.unit_bpw.push_back(8.0 * (double) nb / (double) std::max<uint64_t>(1u, u.n_params));
                gc.unit_dist.push_back(dist);
                UnitHilo h;
                h.type_hi = rh.type; h.type_lo = rl.type; h.m_hi = m_hi; h.m_lo = m_lo; h.per_expert_perm = per_expert[k]; h.sens_share = S;
                gc.unit_hilo.push_back(h);
                gc.bytes      += nb;
                gc.distortion += dist;
            }
            if (ok) g.choices.push_back(std::move(gc));
        }
    }
}

// HiLo candidates of a routed MoE group: one split (types, m_hi) for every expert of the [K, M, E] tensor.
static void add_hilo_moe_group(AllocGroup & g, const std::vector<AmpGlobalUnit> & units, const AmpGlobalAllocOptions & opts) {
    const auto & idxs = g.unit_indices;
    if (idxs.empty()) return;
    const AmpGlobalUnit & u0 = units[idxs[0]];
    const int64_t K = u0.K, M = u0.M;
    if (K <= 0 || M <= 0 || M < std::max<int64_t>(32, opts.hilo_min_rows)) return;
    for (size_t i : idxs) {
        if (!units[i].allow_hilo || units[i].K != K || units[i].M != M) return;
    }
    const int64_t E  = (int64_t) idxs.size();
    const bool per_expert = opts.hilo_per_expert_perm && E > 1;
    const int64_t Mp = amp_hilo_packed_rows(M);

    // per-unit share curves (rows ranked per expert, or along one shared order)
    std::vector<std::vector<double>> curves((size_t) E);
    auto usable = [&](const AmpGlobalUnit & u) { return u.row_sens.size() == (size_t) M && row_mass(u.row_sens.data(), M) > 0.0; };
    if (per_expert) {
        for (int64_t e = 0; e < E; ++e) {
            const auto & u = units[idxs[(size_t) e]];
            curves[(size_t) e] = share_curve(usable(u) ? u.row_sens.data() : nullptr, M);
        }
    } else {
        std::vector<std::vector<double>> wn((size_t) E, std::vector<double>((size_t) M, 1.0 / (double) M));
        std::vector<double> agg((size_t) M, 0.0);
        for (int64_t e = 0; e < E; ++e) {
            const auto & u = units[idxs[(size_t) e]];
            if (usable(u)) {
                const double tot = row_mass(u.row_sens.data(), M);
                for (int64_t r = 0; r < M; ++r) {
                    const double x = u.row_sens[(size_t) r];
                    wn[(size_t) e][(size_t) r] = (std::isfinite(x) && x > 0.0) ? x / tot : 0.0;
                }
            }
            for (int64_t r = 0; r < M; ++r) agg[(size_t) r] += wn[(size_t) e][(size_t) r];
        }
        std::vector<int64_t> ord((size_t) M);
        std::iota(ord.begin(), ord.end(), (int64_t) 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) { return agg[(size_t) a] > agg[(size_t) b]; });
        for (int64_t e = 0; e < E; ++e) {
            auto & c = curves[(size_t) e];
            c.assign((size_t) M + 1u, 0.0);
            double acc = 0.0;
            for (int64_t m = 1; m <= M; ++m) {
                acc += wn[(size_t) e][(size_t) ord[(size_t) (m - 1)]];
                c[(size_t) m] = std::min(1.0, acc);
            }
            c[(size_t) M] = 1.0;
        }
    }

    const uint64_t perm_total = (uint64_t) Mp * (uint64_t) (per_expert ? E : 1) * sizeof(int32_t);
    const uint64_t perm_each  = perm_total / (uint64_t) E;
    const uint64_t perm_rem   = perm_total - perm_each * (uint64_t) E;
    const auto grid = hilo_split_grid(M, opts.hilo_grid_steps);
    const auto & rungs = u0.allowed_rungs;
    for (const auto & pr : hilo_rung_pairs(rungs, opts.hilo_non_adjacent_pairs)) {
        const auto & rl = rungs[pr.first];
        const auto & rh = rungs[pr.second];
        for (int64_t m_hi : grid) {
            const int64_t m_lo = Mp - m_hi;
            if (!amp_is_type_compatible_for_shape(rh.type, K, m_hi, E) || !amp_is_type_compatible_for_shape(rl.type, K, m_lo, E)) continue;
            const size_t bh = amp_exact_tensor_nbytes(rh.type, K, m_hi, 1);
            const size_t bl = amp_exact_tensor_nbytes(rl.type, K, m_lo, 1);
            if (bh == 0 || bl == 0) continue;
            const uint64_t core = (uint64_t) bh + (uint64_t) bl;
            GroupChoice gc;
            gc.unit_types.assign((size_t) E, rh.type);
            gc.unit_bytes.resize((size_t) E);
            gc.unit_bpw.resize((size_t) E);
            gc.unit_dist.resize((size_t) E);
            gc.unit_hilo.resize((size_t) E);
            for (int64_t e = 0; e < E; ++e) {
                const auto & u = units[idxs[(size_t) e]];
                const uint64_t nb = core + perm_each + (e == 0 ? perm_rem : 0u);
                const double S = curves[(size_t) e][(size_t) std::min(m_hi, M)];
                const double d = std::max(0.0, u.sens) * (S * rh.rel_mse + (1.0 - S) * rl.rel_mse);
                gc.unit_bytes[(size_t) e] = nb;
                gc.unit_bpw[(size_t) e]   = 8.0 * (double) nb / (double) std::max<uint64_t>(1u, u.n_params);
                gc.unit_dist[(size_t) e]  = d;
                UnitHilo h;
                h.type_hi = rh.type; h.type_lo = rl.type; h.m_hi = m_hi; h.m_lo = m_lo; h.per_expert_perm = per_expert; h.sens_share = S;
                gc.unit_hilo[(size_t) e] = h;
                gc.bytes      += nb;
                gc.distortion += d;
            }
            g.choices.push_back(std::move(gc));
        }
    }
}

// (bytes, distortion) point with two back-pointers (merge level / option indices, or the cold / hot rung)
struct FrontPt {
    uint64_t bytes = 0;
    double   dist  = 0.0;
    uint32_t a     = 0;
    uint32_t b     = 0;
};

static void prune_front(std::vector<FrontPt> & v) {
    std::sort(v.begin(), v.end(), [](const FrontPt & x, const FrontPt & y) {
        if (x.bytes != y.bytes) return x.bytes < y.bytes;
        return x.dist < y.dist;
    });
    std::vector<FrontPt> out;
    out.reserve(v.size());
    for (const auto & p : v) {
        if (!out.empty() && (p.bytes == out.back().bytes || p.dist >= out.back().dist - 1e-15 * std::max(1.0, out.back().dist))) continue;
        out.push_back(p);
    }
    v = std::move(out);
}

static uint64_t bank_bytes(const AmpGlobalUnit & u, const AmpGlobalRung & r, int64_t n_exp) {
    if (n_exp <= 0) return 0;
    const size_t nb = (u.K > 0 && u.M > 0) ? amp_exact_tensor_nbytes(r.type, u.K, u.M, n_exp) : 0;
    if (nb > 0) return ((uint64_t) nb + 31u) & ~uint64_t(31); // tensors are 32-byte aligned in the file
    return (uint64_t) std::llround((double) u.n_params * (double) n_exp * r.bpw / 8.0);
}

// One runtime hot/cold layer split over the per-expert units of a bucket_key: a shared expert order (summed sensitivity
// density over the layer's tensors) and hot count k, and per member (one tensor or a tied set) a (cold, hot) rung pair.
// k = 0 is the unsplit layer. The frontier is the Pareto union over k of the member frontiers' Minkowski sums.
static bool build_layer_bucket_group(AllocGroup & g, const std::vector<AmpGlobalUnit> & units, const std::vector<size_t> & idxs,
                                     const AmpGlobalAllocOptions & opts, std::string & err) {
    std::vector<std::string> tnames;
    std::unordered_map<std::string, std::vector<size_t>> by_tensor;
    for (size_t i : idxs) {
        if (!by_tensor.count(units[i].name)) tnames.push_back(units[i].name);
        by_tensor[units[i].name].push_back(i);
    }
    const std::string & key = units[idxs[0]].bucket_key;
    const size_t E = by_tensor[tnames[0]].size();
    if (E < 2) {
        err = "layer split '" + key + "' has fewer than two experts";
        return false;
    }
    for (const auto & name : tnames) {
        auto & v = by_tensor[name];
        if (v.size() != E) {
            err = "layer split '" + key + "': '" + name + "' has " + std::to_string(v.size()) + " experts, expected " + std::to_string(E);
            return false;
        }
        std::sort(v.begin(), v.end(), [&](size_t a, size_t b) { return units[a].expert_idx < units[b].expert_idx; });
        const auto & u0 = units[v[0]];
        for (size_t e = 0; e < E; ++e) {
            const auto & u = units[v[e]];
            if (u.expert_idx != (int32_t) e || u.K != u0.K || u.M != u0.M || u.allowed_rungs.size() != u0.allowed_rungs.size() || u0.allowed_rungs.empty()) {
                err = "layer split '" + key + "': experts of '" + name + "' must be 0.." + std::to_string(E - 1) + " with one shape and one rung list";
                return false;
            }
            for (size_t r = 0; r < u.allowed_rungs.size(); ++r) {
                if (u.allowed_rungs[r].type != u0.allowed_rungs[r].type) {
                    err = "layer split '" + key + "': experts of '" + name + "' have different rung lists";
                    return false;
                }
            }
        }
    }

    std::vector<double> dens(E, 0.0), par(E, 0.0);
    for (const auto & name : tnames) {
        for (size_t e = 0; e < E; ++e) {
            const auto & u = units[by_tensor[name][e]];
            dens[e] += std::max(0.0, u.sens);
            par[e]  += (double) std::max<uint64_t>(1u, u.n_params);
        }
    }
    std::vector<size_t> order(E);
    std::iota(order.begin(), order.end(), (size_t) 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return dens[a] / par[a] > dens[b] / par[b]; });

    std::vector<std::vector<std::string>> members;
    std::unordered_map<std::string, size_t> mpos;
    for (const auto & name : tnames) {
        const std::string & tie = units[by_tensor[name][0]].tie_key;
        if (!tie.empty() && mpos.count(tie)) {
            const size_t m = mpos.at(tie);
            if (units[by_tensor[members[m][0]][0]].allowed_rungs.size() != units[by_tensor[name][0]].allowed_rungs.size()) {
                err = "layer split '" + key + "': tied '" + members[m][0] + "' and '" + name + "' have different rung counts";
                return false;
            }
            members[m].push_back(name);
        } else {
            if (!tie.empty()) mpos[tie] = members.size();
            members.push_back({ name });
        }
    }
    g.unit_indices = idxs;
    g.b2_members.assign(members.size(), {});
    for (size_t m = 0; m < members.size(); ++m) {
        for (const auto & name : members[m]) {
            std::vector<size_t> ranked(E);
            for (size_t j = 0; j < E; ++j) ranked[j] = by_tensor[name][order[j]];
            g.b2_members[m].push_back(std::move(ranked));
        }
    }

    // prefix[t][k]: sensitivity of the k densest experts of tensor t
    std::vector<std::vector<std::vector<double>>> prefix(members.size());
    for (size_t m = 0; m < members.size(); ++m) {
        for (const auto & ranked : g.b2_members[m]) {
            std::vector<double> p(E + 1, 0.0);
            for (size_t j = 0; j < E; ++j) p[j + 1] = p[j] + std::max(0.0, units[ranked[j]].sens);
            prefix[m].push_back(std::move(p));
        }
    }

    std::vector<int64_t> ks = { 0 };
    if (opts.max_expert_codes_per_layer == 2) {
        if (opts.b2_grid_steps <= 0 || (size_t) opts.b2_grid_steps >= E) {
            for (size_t k = 1; k < E; ++k) ks.push_back((int64_t) k);
        } else {
            for (int s = 1; s < opts.b2_grid_steps; ++s) {
                const int64_t k = std::clamp<int64_t>((int64_t) std::llround((double) E * (double) s / (double) opts.b2_grid_steps), 1, (int64_t) E - 1);
                if (ks.back() != k) ks.push_back(k);
            }
        }
    }
    uint64_t overhead = 0;
    for (size_t i : idxs) overhead = std::max(overhead, units[i].bucket_overhead_bytes);

    for (int64_t k : ks) {
        std::vector<std::vector<FrontPt>> levels(1, std::vector<FrontPt>(1));
        std::vector<std::vector<FrontPt>> mopts(members.size());
        bool feasible = true;
        for (size_t m = 0; m < members.size() && feasible; ++m) {
            const auto & rungs = units[g.b2_members[m][0][0]].allowed_rungs;
            const size_t R = rungs.size();
            auto & mo = mopts[m];
            for (size_t lo = 0; lo < R; ++lo) {
                for (size_t hi = (k == 0 ? lo : lo + 1); hi < (k == 0 ? lo + 1 : R); ++hi) {
                    FrontPt pt;
                    pt.a = (uint32_t) lo;
                    pt.b = (uint32_t) hi;
                    bool ok = true;
                    for (size_t t = 0; t < g.b2_members[m].size() && ok; ++t) {
                        const auto & u  = units[g.b2_members[m][t][0]];
                        const auto & rl = u.allowed_rungs[lo];
                        const auto & rh = u.allowed_rungs[hi];
                        if (k > 0 && (!(rh.bpw > rl.bpw) || rh.type == rl.type)) { ok = false; break; }
                        const uint64_t nb = (k == 0) ? bank_bytes(u, rl, (int64_t) E)
                                                     : bank_bytes(u, rh, k) + bank_bytes(u, rl, (int64_t) E - k);
                        if (nb == 0) { ok = false; break; }
                        const auto & p = prefix[m][t];
                        pt.bytes += nb;
                        pt.dist  += p[(size_t) k] * rh.rel_mse + (p[E] - p[(size_t) k]) * rl.rel_mse;
                    }
                    if (ok) mo.push_back(pt);
                }
            }
            prune_front(mo);
            if (mo.empty()) { feasible = false; break; }
            std::vector<FrontPt> nx;
            const auto & prev = levels.back();
            nx.reserve(prev.size() * mo.size());
            for (size_t i = 0; i < prev.size(); ++i) {
                for (size_t j = 0; j < mo.size(); ++j) {
                    nx.push_back({ prev[i].bytes + mo[j].bytes, prev[i].dist + mo[j].dist, (uint32_t) i, (uint32_t) j });
                }
            }
            prune_front(nx);
            levels.push_back(std::move(nx));
        }
        if (!feasible) continue;
        for (const auto & fin : levels.back()) {
            GroupChoice gc;
            gc.b2_k       = k;
            gc.bytes      = fin.bytes + (k > 0 ? overhead : 0u);
            gc.distortion = fin.dist;
            gc.b2_lo.assign(members.size(), 0);
            gc.b2_hi.assign(members.size(), 0);
            FrontPt p = fin;
            for (size_t m = members.size(); m-- > 0;) {
                const FrontPt & o = mopts[m][p.b];
                gc.b2_lo[m] = (uint16_t) o.a;
                gc.b2_hi[m] = (uint16_t) o.b;
                p = levels[m][p.a];
            }
            g.choices.push_back(std::move(gc));
        }
    }
    if (g.choices.empty()) {
        err = "layer split '" + key + "' has no feasible choice";
        return false;
    }
    return true;
}

static void unpack_layer_bucket(const AllocGroup & g, const GroupChoice & gc, const std::vector<AmpGlobalUnit> & units,
                                AmpGlobalAllocResult & res) {
    const int64_t k = gc.b2_k;
    bool overhead_left = k > 0;
    uint64_t bank_sum = 0;
    for (size_t m = 0; m < g.b2_members.size(); ++m) {
        for (const auto & ranked : g.b2_members[m]) {
            const int64_t E = (int64_t) ranked.size();
            const auto & u0 = units[ranked[0]];
            const auto & rl = u0.allowed_rungs[gc.b2_lo[m]];
            const auto & rh = u0.allowed_rungs[gc.b2_hi[m]];
            const uint64_t b_hot  = (k > 0) ? bank_bytes(u0, rh, k) : 0u;
            const uint64_t b_cold = bank_bytes(u0, rl, E - std::max<int64_t>(0, k));
            bank_sum += b_hot + b_cold;
            for (int64_t j = 0; j < E; ++j) {
                const size_t ui = ranked[(size_t) j];
                const auto & u  = units[ui];
                const bool hot  = k > 0 && j < k;
                const auto & r  = hot ? rh : rl;
                const int64_t n_bank = hot ? k : E - std::max<int64_t>(0, k);
                const uint64_t bank  = hot ? b_hot : b_cold;
                const bool first     = hot ? j == 0 : j == std::max<int64_t>(0, k);
                AmpGlobalChoice c;
                c.name          = u.name;
                c.layer_idx     = u.layer_idx;
                c.expert_idx    = u.expert_idx;
                c.type          = r.type;
                c.type_hi       = r.type;
                c.type_lo       = r.type;
                c.m_hi          = u.M;
                c.bytes         = bank / (uint64_t) n_bank + (first ? bank % (uint64_t) n_bank : 0u);
                c.distortion    = std::max(0.0, u.sens) * r.rel_mse;
                c.bucket_split  = k > 0;
                c.bucket_is_hot = hot;
                c.bucket_n_hot  = std::max<int64_t>(0, k);
                c.bucket_t_hot  = k > 0 ? rh.type : rl.type;
                c.bucket_t_cold = rl.type;
                res.choices[ui] = std::move(c);
            }
        }
    }
    // the split's one-off bytes go on the first unit of the group so the per-unit bytes add up to the choice
    if (overhead_left && gc.bytes > bank_sum) {
        res.choices[g.b2_members[0][0][0]].bytes += gc.bytes - bank_sum;
    }
    for (const auto & m : g.b2_members) {
        for (const auto & ranked : m) {
            for (size_t ui : ranked) {
                auto & c = res.choices[ui];
                c.bpw = 8.0 * (double) c.bytes / (double) std::max<uint64_t>(1u, units[ui].n_params);
                res.used_bytes       += c.bytes;
                res.total_distortion += c.distortion;
            }
        }
    }
}

} // namespace

bool amp_hilo_gpu_supported(ggml_type t) {
    switch (t) {
        case GGML_TYPE_AI65NL:
        case GGML_TYPE_AIT5V_U2_512:
        case GGML_TYPE_AIT4V_U2_512:
        case GGML_TYPE_AIT4_U2_512:
        case GGML_TYPE_AIT3_U2_512:
        case GGML_TYPE_AIT2_U2_512:
            return true;
        default:
            return false;
    }
}

int64_t amp_hilo_packed_rows(int64_t M_logical) {
    if (M_logical <= 0) return 0;
    return ((M_logical + 15) / 16) * 16;
}

uint64_t amp_hilo_exact_bytes(ggml_type type_hi, ggml_type type_lo, int64_t K, int64_t M_logical, int64_t m_hi, int64_t E,
                              bool per_expert_perm) {
    const int64_t Mp = amp_hilo_packed_rows(M_logical);
    if (K <= 0 || E <= 0 || Mp <= 0) return 0;
    const int64_t m_lo = Mp - m_hi;
    if (m_hi < 16 || m_lo < 16 || (m_hi % 16) != 0 || (m_lo % 16) != 0) return 0;
    const size_t bh = amp_exact_tensor_nbytes(type_hi, K, m_hi, E);
    const size_t bl = amp_exact_tensor_nbytes(type_lo, K, m_lo, E);
    if (bh == 0 || bl == 0) return 0;
    const uint64_t perm = (uint64_t) Mp * (uint64_t) (per_expert_perm ? E : 1) * sizeof(int32_t);
    return (uint64_t) bh + (uint64_t) bl + perm;
}

double amp_hilo_sens_share(const std::vector<double> & row_sens, int64_t M, int64_t m_hi) {
    if (M <= 0) return 0.0;
    m_hi = std::clamp<int64_t>(m_hi, 0, M);
    const std::vector<double> c = share_curve(row_sens.size() == (size_t) M ? row_sens.data() : nullptr, M);
    return c[(size_t) m_hi];
}

std::string amp_hilo_choice_str(const AmpGlobalChoice & c) {
    auto tname = [](ggml_type t) -> std::string {
        if (t == GGML_TYPE_COUNT) return std::string("none");
        const char * n = (t >= 0 && t < GGML_TYPE_COUNT) ? ggml_type_name(t) : nullptr;
        return n ? std::string(n) : "type" + std::to_string((int) t);
    };
    if (!c.is_hilo) {
        return tname(c.type);
    }
    return "hilo:" + tname(c.type_hi) + ":" + std::to_string(c.m_hi) + ":" + tname(c.type_lo);
}

std::vector<AmpGlobalRung> amp_global_default_rungs(bool allow_ait5v, bool allow_sub4, bool allow_ai8h, bool allow_ait4v, bool allow_fp16) {
    // Gaussian relative MSE anchored directly to measured 131K N(0,1) benchmarks (strictly monotonic in bpw).
    std::vector<AmpGlobalRung> out;
    if (allow_sub4) {
        out.push_back({ GGML_TYPE_AIT2_U2_512, 2.03125, 0.068865 });
        out.push_back({ GGML_TYPE_AIF25_V3,    2.56250, 0.034834 });
        out.push_back({ GGML_TYPE_AIT3_U2_512, 3.03125, 0.017579 });
        out.push_back({ GGML_TYPE_AIF35_V3,    3.56250, 0.009078 });
    }
    out.push_back({ GGML_TYPE_AIT4_U2_512,  4.03125, 0.004560 });
    if (allow_ait4v) {
        // same bytes as AIT4_U2_512 at lower error: prune_pareto keeps AIT4V at that byte count
        out.push_back({ GGML_TYPE_AIT4V_U2_512, 4.03125, 0.0043442 });
    }
    if (allow_ait5v) {
        out.push_back({ GGML_TYPE_AIT5V_U2_512, 5.03125, 0.0010883 });
    }
    out.push_back({ GGML_TYPE_AI65NL,       6.62500, 0.0002333 });
    if (allow_ai8h) {
        out.push_back({ GGML_TYPE_AI8H,     8.25000, 0.0000274 });
    }
    if (allow_fp16) {
        out.push_back({ GGML_TYPE_F16,     16.00000, 0.0 });
    }
    return out;
}

AmpGlobalDomainAudit amp_winsorize_domain_sensitivities(
        std::vector<AmpGlobalUnit> & units,
        double cap_mult,
        const std::vector<double> * domain_weights) {
    AmpGlobalDomainAudit audit;
    for (auto & u : units) {
        if (u.domain_scores.empty()) continue;
        const size_t D = u.domain_scores.size();
        std::vector<double> clean;
        clean.reserve(D);
        for (double v : u.domain_scores) {
            if (std::isfinite(v) && v > 0.0) clean.push_back(v);
        }
        if (clean.empty()) continue;

        double cap_val = std::numeric_limits<double>::infinity();
        const bool do_cap = (cap_mult > 1.0 && clean.size() >= 3u);
        if (do_cap) {
            const double med = exact_median(clean);
            if (med > 0.0) cap_val = cap_mult * med;
        }

        bool unit_capped = false;
        double wsum = 0.0, acc = 0.0;
        for (size_t d = 0; d < D; ++d) {
            double v = u.domain_scores[d];
            if (!std::isfinite(v) || v < 0.0) v = 0.0;
            const double w = (domain_weights && d < domain_weights->size() && (*domain_weights)[d] > 0.0)
                ? (*domain_weights)[d] : 1.0;
            if (do_cap && v > cap_val) {
                const double ratio = (cap_val > 0.0) ? (v / (cap_val / cap_mult)) : 1.0;
                if (ratio > audit.max_raw_ratio) audit.max_raw_ratio = ratio;
                v = cap_val;
                unit_capped = true;
                ++audit.n_values_capped;
            }
            acc  += w * v;
            wsum += w;
        }
        if (unit_capped) ++audit.n_units_capped;
        if (wsum > 0.0) {
            u.sens = std::max(1e-30, acc / wsum);
        }
    }
    return audit;
}

AmpDepthRebalAudit amp_apply_moe_depth_rebalance(
        std::vector<AmpGlobalUnit> & units,
        double beta,
        int32_t min_moe_layers) {
    AmpDepthRebalAudit audit;
    std::map<int32_t, double> layer_mass;
    for (const auto & u : units) {
        const double s = std::max(0.0, u.sens);
        if (u.is_routed_moe && u.layer_idx >= 0) {
            audit.routed_mass_before += s;
            layer_mass[u.layer_idx]  += s;
        } else {
            audit.dense_mass_before += s;
        }
    }
    audit.routed_mass_after = audit.routed_mass_before;
    audit.dense_mass_after  = audit.dense_mass_before;
    audit.n_moe_layers      = (int32_t) layer_mass.size();

    if (beta == 0.0 || audit.n_moe_layers < std::max(4, min_moe_layers) || !(audit.routed_mass_before > 0.0)) {
        return audit;
    }

    const int32_t l_min = layer_mass.begin()->first;
    const int32_t l_max = layer_mass.rbegin()->first;
    const double  span  = (l_max > l_min) ? (double) (l_max - l_min) : 1.0;

    std::vector<int32_t> lids;
    std::vector<double>  ds;
    std::vector<double>  log_s;
    lids.reserve(layer_mass.size());
    ds.reserve(layer_mass.size());
    log_s.reserve(layer_mass.size());
    for (const auto & kv : layer_mass) {
        lids.push_back(kv.first);
        ds.push_back((double) (kv.first - l_min) / span);
        log_s.push_back(std::log(std::max(kv.second, 1e-30)));
    }

    // Fit degree-3 polynomial c0 + c1*d + c2*d^2 + c3*d^3 to log(layer_mass) via exact 4x4 normal equations.
    double A[4][4] = {};
    double b[4]    = {};
    for (size_t i = 0; i < ds.size(); ++i) {
        const double d = ds[i];
        const double p[4] = { 1.0, d, d * d, d * d * d };
        for (int r = 0; r < 4; ++r) {
            b[r] += p[r] * log_s[i];
            for (int c = 0; c < 4; ++c) A[r][c] += p[r] * p[c];
        }
    }
    // Small ridge on higher-order terms for numerical conditioning if layers are unevenly spaced.
    for (int r = 1; r < 4; ++r) A[r][r] += 1e-9;

    double coef[4] = {};
    if (!solve_4x4(A, b, coef)) {
        return audit;
    }

    std::vector<double> trend(ds.size(), 0.0);
    double mean_trend = 0.0;
    for (size_t i = 0; i < ds.size(); ++i) {
        const double d = ds[i];
        trend[i] = coef[0] + d * (coef[1] + d * (coef[2] + d * coef[3]));
        mean_trend += trend[i];
    }
    mean_trend /= (double) ds.size();

    std::unordered_map<int32_t, double> raw_mult;
    double weighted_sum = 0.0;
    for (size_t i = 0; i < ds.size(); ++i) {
        // Cancel the fitted depth decay trend and apply gentle late-layer slope exp(beta * (d - 0.5)).
        const double exponent = std::clamp(beta * (ds[i] - 0.5) - (trend[i] - mean_trend), -6.0, 6.0);
        const double m = std::exp(exponent);
        raw_mult[lids[i]] = m;
        weighted_sum += layer_mass[lids[i]] * m;
    }
    if (!(weighted_sum > 0.0) || !std::isfinite(weighted_sum)) {
        return audit;
    }
    const double renorm = audit.routed_mass_before / weighted_sum;

    audit.layer_ids  = lids;
    audit.layer_mult.resize(lids.size());
    for (size_t i = 0; i < lids.size(); ++i) {
        const double m_eff = raw_mult[lids[i]] * renorm;
        raw_mult[lids[i]]  = m_eff;
        audit.layer_mult[i] = m_eff;
    }

    double check_routed = 0.0, check_dense = 0.0;
    for (auto & u : units) {
        if (u.is_routed_moe && u.layer_idx >= 0) {
            auto it = raw_mult.find(u.layer_idx);
            if (it != raw_mult.end()) {
                u.sens *= it->second;
            }
            check_routed += std::max(0.0, u.sens);
        } else {
            check_dense += std::max(0.0, u.sens);
        }
    }
    audit.routed_mass_after = check_routed;
    audit.dense_mass_after  = check_dense;
    audit.applied           = true;
    return audit;
}

AmpGlobalAllocResult amp_solve_global_lagrangian(
        const std::vector<AmpGlobalUnit> & units_in,
        const AmpGlobalAllocOptions & opts) {
    AmpGlobalAllocResult res;
    res.budget_bytes = opts.budget_bytes;
    if (units_in.empty()) {
        res.error_msg = "no units supplied to global allocator";
        return res;
    }

    std::vector<AmpGlobalUnit> units = units_in;
    const auto def_rungs = amp_global_default_rungs(opts.allow_ait5v, opts.allow_sub4, opts.allow_ai8h, opts.allow_ait4v, opts.allow_fp16);

    // Stage 1: Multi-domain outlier capping (2.5x median)
    res.domain_audit = amp_winsorize_domain_sensitivities(units, opts.domain_outlier_cap);

    // Stage 2: Routed-expert depth rebalancing (leaves dense units 100% untouched)
    res.depth_audit = amp_apply_moe_depth_rebalance(units, opts.depth_rebalance_beta, opts.min_moe_layers_for_rebal);

    // Populate default rungs for any unit that didn't provide custom rungs
    for (auto & u : units) {
        if (u.n_params == 0 && u.K > 0 && u.M > 0) {
            u.n_params = (uint64_t) u.K * (uint64_t) u.M;
        }
        res.total_params += u.n_params;
        if (u.allowed_rungs.empty()) {
            for (const auto & r : def_rungs) {
                if (u.K > 0 && u.M > 0 && !amp_is_type_compatible_for_shape(r.type, u.K, u.M, 1)) {
                    continue;
                }
                u.allowed_rungs.push_back(r);
            }
            if (u.allowed_rungs.empty()) {
                u.allowed_rungs.push_back({ GGML_TYPE_Q8_0, 8.50, 0.0000286 });
            }
        }
    }

    // Group routed experts by (layer_idx, tensor_base_name) when max_expert_codes_per_layer in {1, 2}.
    // Dense units and unconstrained experts (max_expert_codes_per_layer == 0) become singleton groups.
    std::vector<AllocGroup> groups;
    std::map<std::pair<int32_t, std::string>, std::vector<size_t>> moe_buckets;
    std::vector<std::vector<size_t>> tie_groups; // in order of first appearance
    std::unordered_map<std::string, size_t> tie_pos;
    std::map<std::string, std::vector<size_t>> layer_buckets;
    const bool codes_bounded = (opts.max_expert_codes_per_layer == 1 || opts.max_expert_codes_per_layer == 2);

    for (size_t i = 0; i < units.size(); ++i) {
        const auto & u = units[i];
        if (u.expert_idx >= 0 && !u.bucket_key.empty() && codes_bounded) {
            layer_buckets[u.bucket_key].push_back(i);
        } else if (u.is_routed_moe && u.expert_idx >= 0 && u.layer_idx >= 0 && codes_bounded) {
            moe_buckets[{ u.layer_idx, u.name }].push_back(i);
        } else if (!u.tie_key.empty() && tie_pos.count(u.tie_key)) {
            tie_groups[tie_pos.at(u.tie_key)].push_back(i);
        } else {
            if (!u.tie_key.empty()) tie_pos[u.tie_key] = tie_groups.size();
            tie_groups.push_back({ i });
        }
    }
    for (auto & members : tie_groups) {
        AllocGroup g;
        g.unit_indices = members;
        const size_t R = units[g.unit_indices[0]].allowed_rungs.size();
        for (size_t ui : g.unit_indices) {
            if (units[ui].allowed_rungs.size() != R) {
                res.error_msg = "tied units '" + units[g.unit_indices[0]].name + "' and '" + units[ui].name + "' have different rung counts";
                return res;
            }
        }
        for (size_t r = 0; r < R; ++r) {
            GroupChoice gc;
            for (size_t ui : g.unit_indices) {
                const auto & u  = units[ui];
                const auto & rg = u.allowed_rungs[r];
                const uint64_t nb = rung_exact_bytes(u, rg, r);
                const double dist = std::max(0.0, u.sens) * rg.rel_mse;
                gc.bytes      += nb;
                gc.distortion += dist;
                gc.unit_types.push_back(rg.type);
                gc.unit_bytes.push_back(nb);
                gc.unit_bpw.push_back(rg.bpw);
                gc.unit_dist.push_back(dist);
            }
            g.choices.push_back(std::move(gc));
        }
        // a per-expert unit (expert_idx >= 0) is a slice of a 3D tensor: its split must be shared, so no HiLo here
        bool hilo_ok = opts.enable_hilo;
        for (size_t ui : g.unit_indices) hilo_ok = hilo_ok && units[ui].expert_idx < 0;
        if (hilo_ok) {
            add_hilo_tied(g, units, opts);
        }
        prune_pareto(g.choices);
        groups.push_back(std::move(g));
    }
    for (auto & kv : layer_buckets) {
        AllocGroup g;
        if (!build_layer_bucket_group(g, units, kv.second, opts, res.error_msg)) {
            return res;
        }
        prune_pareto(g.choices);
        groups.push_back(std::move(g));
    }

    // Build exact Pareto frontiers for grouped MoE layers honoring max_expert_codes_per_layer in {1, 2}.
    for (auto & kv : moe_buckets) {
        auto & idxs = kv.second;
        if (idxs.empty()) continue;

        // Sort experts descending by sensitivity density (sens / n_params) so hot prefix is globally optimal!
        std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
            const double da = units[a].sens / (double) std::max<uint64_t>(1u, units[a].n_params);
            const double db = units[b].sens / (double) std::max<uint64_t>(1u, units[b].n_params);
            if (da != db) return da > db;
            return units[a].expert_idx < units[b].expert_idx;
        });

        const auto & rungs = units[idxs[0]].allowed_rungs;
        const size_t E = idxs.size();
        const size_t R = rungs.size();

        // Precompute per-expert bytes and distortion per rung
        std::vector<std::vector<uint64_t>> eb(R, std::vector<uint64_t>(E, 0));
        std::vector<std::vector<double>>   ed(R, std::vector<double>(E, 0.0));
        for (size_t r = 0; r < R; ++r) {
            for (size_t e = 0; e < E; ++e) {
                const auto & u = units[idxs[e]];
                eb[r][e] = rung_exact_bytes(u, rungs[r], r);
                ed[r][e] = std::max(0.0, u.sens) * rungs[r].rel_mse;
            }
        }

        AllocGroup g;
        g.unit_indices = idxs;

        // Uniform choices (1 code per layer)
        for (size_t r = 0; r < R; ++r) {
            GroupChoice gc;
            gc.unit_types.assign(E, rungs[r].type);
            gc.unit_bpw.assign(E, rungs[r].bpw);
            gc.unit_bytes = eb[r];
            gc.unit_dist  = ed[r];
            for (size_t e = 0; e < E; ++e) {
                gc.bytes      += eb[r][e];
                gc.distortion += ed[r][e];
            }
            g.choices.push_back(std::move(gc));
        }

        // B2 hot/cold 2-bucket split choices (<= 2 codes per layer: top k hot get r_hi, remaining E-k cold get r_lo)
        if (opts.max_expert_codes_per_layer == 2 && E >= 2u && R >= 2u) {
            std::vector<size_t> split_ks;
            if (opts.b2_grid_steps <= 0 || (size_t) opts.b2_grid_steps >= E) {
                for (size_t k = 1; k < E; ++k) split_ks.push_back(k);
            } else {
                for (int s = 1; s < opts.b2_grid_steps; ++s) {
                    const size_t k = (size_t) std::max<int64_t>(1, std::min<int64_t>((int64_t) E - 1,
                        (int64_t) std::llround((double) E * (double) s / (double) opts.b2_grid_steps)));
                    if (split_ks.empty() || split_ks.back() != k) split_ks.push_back(k);
                }
            }
            for (size_t r_lo = 0; r_lo < R; ++r_lo) {
                for (size_t r_hi = r_lo + 1; r_hi < R; ++r_hi) {
                    for (size_t k_hot : split_ks) {
                        GroupChoice gc;
                        gc.unit_types.resize(E);
                        gc.unit_bpw.resize(E);
                        gc.unit_bytes.resize(E);
                        gc.unit_dist.resize(E);
                        for (size_t e = 0; e < E; ++e) {
                            const size_t rr = (e < k_hot) ? r_hi : r_lo;
                            gc.unit_types[e] = rungs[rr].type;
                            gc.unit_bpw[e]   = rungs[rr].bpw;
                            gc.unit_bytes[e] = eb[rr][e];
                            gc.unit_dist[e]  = ed[rr][e];
                            gc.bytes        += eb[rr][e];
                            gc.distortion   += ed[rr][e];
                        }
                        g.choices.push_back(std::move(gc));
                    }
                }
            }
        }

        if (opts.enable_hilo) {
            add_hilo_moe_group(g, units, opts);
        }

        prune_pareto(g.choices);
        groups.push_back(std::move(g));
    }

    // Feasibility check against minimum possible byte footprint
    uint64_t min_bytes = 0, max_bytes = 0;
    for (const auto & g : groups) {
        min_bytes += g.choices.front().bytes;
        max_bytes += g.choices.back().bytes;
    }
    if (opts.budget_bytes > 0 && min_bytes > opts.budget_bytes) {
        res.error_msg = "budget_bytes (" + std::to_string(opts.budget_bytes) +
                        ") is below minimum achievable bytes (" + std::to_string(min_bytes) + ")";
        return res;
    }

    const uint64_t budget = (opts.budget_bytes > 0) ? opts.budget_bytes : max_bytes;
    res.budget_bytes = budget;

    auto eval_lambda = [&](double lam, std::vector<size_t> & pick_out) -> uint64_t {
        pick_out.resize(groups.size());
        uint64_t tot_b = 0;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const auto & ch = groups[gi].choices;
            size_t best_c = 0;
            double best_obj = ch[0].distortion + lam * (double) ch[0].bytes;
            for (size_t c = 1; c < ch.size(); ++c) {
                const double obj = ch[c].distortion + lam * (double) ch[c].bytes;
                if (obj < best_obj - 1e-18 * std::max(1.0, std::fabs(best_obj))) {
                    best_obj = obj;
                    best_c   = c;
                }
            }
            pick_out[gi] = best_c;
            tot_b += ch[best_c].bytes;
        }
        return tot_b;
    };

    std::vector<size_t> best_pick(groups.size(), 0);
    if (budget >= max_bytes) {
        for (size_t gi = 0; gi < groups.size(); ++gi) best_pick[gi] = groups[gi].choices.size() - 1u;
        res.lambda_star = 0.0;
    } else {
        // Bracket upper lambda where total bytes <= budget
        double lo = 0.0;
        double hi = 1e-12;
        std::vector<size_t> tmp;
        for (int it = 0; it < 120; ++it) {
            if (eval_lambda(hi, tmp) <= budget) break;
            hi *= 2.0;
        }
        // Bisect for 72 iterations to find tightest feasible lambda*
        for (int it = 0; it < 72; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (eval_lambda(mid, tmp) <= budget) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        res.lambda_star = hi;
        (void) eval_lambda(hi, best_pick);
    }

    uint64_t used_b = 0;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        groups[gi].chosen = best_pick[gi];
        used_b += groups[gi].choices[best_pick[gi]].bytes;
    }

    // Stage 3: Greedy marginal-gain fill on remaining budget slack (strict used_b <= budget)
    for (;;) {
        size_t best_g = SIZE_MAX, best_c = SIZE_MAX;
        double best_slope = 0.0;
        const uint64_t slack = (budget > used_b) ? (budget - used_b) : 0u;
        if (slack == 0u) break;

        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const auto & ch = groups[gi].choices;
            const size_t cur = groups[gi].chosen;
            for (size_t c = cur + 1; c < ch.size(); ++c) {
                const uint64_t db = ch[c].bytes - ch[cur].bytes;
                if (db == 0 || db > slack) continue;
                const double dd = ch[cur].distortion - ch[c].distortion;
                if (dd <= 0.0) continue;
                const double slope = dd / (double) db;
                if (slope > best_slope) {
                    best_slope = slope;
                    best_g     = gi;
                    best_c     = c;
                }
            }
        }
        if (best_g == SIZE_MAX) break;
        used_b += groups[best_g].choices[best_c].bytes - groups[best_g].choices[groups[best_g].chosen].bytes;
        groups[best_g].chosen = best_c;
    }

    // Stage 4: Bounded 1-for-1 boundary swap polish (downgrade one group by 1, upgrade another by 1 if net distortion drops)
    for (int iter = 0; iter < 64; ++iter) {
        bool improved = false;
        size_t best_down = SIZE_MAX, best_up = SIZE_MAX;
        double best_gain = 0.0;
        const uint64_t slack = (budget > used_b) ? (budget - used_b) : 0u;

        // Collect cheapest downgrade candidates (smallest distortion penalty per freed byte)
        std::vector<size_t> down_cands, up_cands;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            if (groups[gi].chosen > 0) down_cands.push_back(gi);
            if (groups[gi].chosen + 1 < groups[gi].choices.size()) up_cands.push_back(gi);
        }
        if (down_cands.empty() || up_cands.empty()) break;

        auto down_slope = [&](size_t gi) {
            const auto & ch = groups[gi].choices;
            const size_t cur = groups[gi].chosen;
            return (ch[cur - 1].distortion - ch[cur].distortion) /
                   (double) std::max<uint64_t>(1u, ch[cur].bytes - ch[cur - 1].bytes);
        };
        auto up_slope = [&](size_t gi) {
            const auto & ch = groups[gi].choices;
            const size_t cur = groups[gi].chosen;
            return (ch[cur].distortion - ch[cur + 1].distortion) /
                   (double) std::max<uint64_t>(1u, ch[cur + 1].bytes - ch[cur].bytes);
        };
        std::sort(down_cands.begin(), down_cands.end(), [&](size_t a, size_t b) { return down_slope(a) < down_slope(b); });
        std::sort(up_cands.begin(),   up_cands.end(),   [&](size_t a, size_t b) { return up_slope(a) > up_slope(b); });
        if (down_cands.size() > 64u) down_cands.resize(64u);
        if (up_cands.size() > 64u)   up_cands.resize(64u);

        for (size_t gd : down_cands) {
            const auto & chd = groups[gd].choices;
            const size_t cd  = groups[gd].chosen;
            const uint64_t freed = chd[cd].bytes - chd[cd - 1].bytes;
            const double   pen   = chd[cd - 1].distortion - chd[cd].distortion;
            for (size_t gu : up_cands) {
                if (gu == gd) continue;
                const auto & chu = groups[gu].choices;
                const size_t cu  = groups[gu].chosen;
                const uint64_t need = chu[cu + 1].bytes - chu[cu].bytes;
                if (need > slack + freed) continue;
                const double gain = (chu[cu].distortion - chu[cu + 1].distortion) - pen;
                if (gain > best_gain + 1e-15 * std::max(1.0, pen)) {
                    best_gain = gain;
                    best_down = gd;
                    best_up   = gu;
                    improved  = true;
                }
            }
        }
        if (!improved) break;
        const size_t cd = groups[best_down].chosen;
        const size_t cu = groups[best_up].chosen;
        used_b = used_b - (groups[best_down].choices[cd].bytes - groups[best_down].choices[cd - 1].bytes)
                        + (groups[best_up].choices[cu + 1].bytes - groups[best_up].choices[cu].bytes);
        groups[best_down].chosen = cd - 1;
        groups[best_up].chosen   = cu + 1;
    }

    // Unpack final choices 1:1 with input units
    res.choices.resize(units.size());
    res.used_bytes       = 0;
    res.total_distortion = 0.0;
    for (const auto & g : groups) {
        const auto & gc = g.choices[g.chosen];
        if (!g.b2_members.empty()) {
            unpack_layer_bucket(g, gc, units, res);
            continue;
        }
        for (size_t k = 0; k < g.unit_indices.size(); ++k) {
            const size_t ui = g.unit_indices[k];
            AmpGlobalChoice c;
            c.name       = units[ui].name;
            c.layer_idx  = units[ui].layer_idx;
            c.expert_idx = units[ui].expert_idx;
            c.type       = gc.unit_types[k];
            c.bytes      = gc.unit_bytes[k];
            c.bpw        = gc.unit_bpw[k];
            c.distortion = gc.unit_dist[k];
            if (k < gc.unit_hilo.size() && gc.unit_hilo[k].m_hi > 0) {
                const UnitHilo & h = gc.unit_hilo[k];
                c.is_hilo         = true;
                c.type_hi         = h.type_hi;
                c.type_lo         = h.type_lo;
                c.m_hi            = h.m_hi;
                c.m_lo            = h.m_lo;
                c.per_expert_perm = h.per_expert_perm;
                c.hi_sens_share   = h.sens_share;
            } else {
                c.type_hi = c.type;
                c.type_lo = c.type;
                c.m_hi    = units[ui].M;
                c.m_lo    = 0;
            }
            res.used_bytes       += c.bytes;
            res.total_distortion += c.distortion;
            res.choices[ui]       = std::move(c);
        }
    }
    res.avg_bpw = (res.total_params > 0) ? (8.0 * (double) res.used_bytes / (double) res.total_params) : 0.0;
    res.ok      = (res.used_bytes <= res.budget_bytes);
    if (!res.ok) {
        res.error_msg = "internal invariant violation: used_bytes exceeded budget_bytes";
    }
    return res;
}

bool amp_save_sens_file(const std::string & path, const std::vector<AmpSensRecord> & recs, std::string * err) {
    std::ofstream ofs(path);
    if (!ofs) {
        if (err) *err = "failed to open sensitivity output file: " + path;
        return false;
    }
    ofs << "# tensor_name\texpert_idx\tdomain\tsensitivity\n";
    for (const auto & r : recs) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.10g", r.sensitivity);
        ofs << r.tensor_name << '\t' << r.expert_idx << '\t'
            << (r.domain.empty() ? "*" : r.domain) << '\t' << buf << '\n';
    }
    if (!ofs.good()) {
        if (err) *err = "write error on sensitivity output file: " + path;
        return false;
    }
    return true;
}

bool amp_load_sens_file(const std::string & path, std::vector<AmpSensRecord> & out, std::string * err) {
    out.clear();
    std::ifstream ifs(path);
    if (!ifs) {
        if (err) *err = "failed to open sensitivity file: " + path;
        return false;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string tname, col2, col3, col4;
        if (!(iss >> tname >> col2)) continue;
        AmpSensRecord r;
        r.tensor_name = tname;
        if (iss >> col3 >> col4) {
            r.expert_idx  = std::stoi(col2);
            r.domain      = col3;
            r.sensitivity = std::stod(col4);
        } else if (iss.eof() && !col3.empty()) {
            // 3-column shorthand: <tensor> <expert_idx> <sens>
            r.expert_idx  = std::stoi(col2);
            r.domain      = "*";
            r.sensitivity = std::stod(col3);
        } else {
            // 2-column floor-meter compatible shorthand: <tensor> <sens>
            r.expert_idx  = -1;
            r.domain      = "*";
            r.sensitivity = std::stod(col2);
        }
        if (std::isfinite(r.sensitivity) && r.sensitivity >= 0.0) {
            out.push_back(std::move(r));
        }
    }
    return true;
}

} // namespace amp
