#include "ggml-gpu-mask.h"
#include "sampling.h"
#include "spec-tree1seq.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <unordered_map>
#include <vector>

static std::vector<llama_token_data> softmax_dist(
        const std::vector<llama_token> & ids,
        const std::vector<float> & logits,
        float top_p = 0.95f) {
    assert(ids.size() == logits.size() && !ids.empty());
    std::vector<llama_token_data> v(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        v[i] = { ids[i], logits[i], 0.0f };
    }
    std::sort(v.begin(), v.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    });
    const float max_l = v[0].logit;
    double sum = 0.0;
    for (auto & c : v) {
        c.p = std::exp(c.logit - max_l);
        sum += c.p;
    }
    for (auto & c : v) {
        c.p = (float) (c.p / sum);
    }
    // Apply top_p truncation and renormalize
    double cum = 0.0;
    size_t keep = v.size();
    for (size_t i = 0; i < v.size(); ++i) {
        cum += v[i].p;
        if (cum >= top_p) {
            keep = i + 1;
            break;
        }
    }
    v.resize(keep);
    sum = 0.0;
    for (const auto & c : v) { sum += c.p; }
    for (auto & c : v) { c.p = (float) (c.p / sum); }
    return v;
}

static llama_token draw_from(const std::vector<llama_token_data> & dist, double u) {
    double acc = 0.0;
    llama_token last = dist[0].id;
    for (const auto & c : dist) {
        if (c.p > 0.0f) { last = c.id; }
        acc += c.p;
        if (acc > u) { return c.id; }
    }
    return last;
}

static void test_hybrid_tree_gating_topologies() {
    std::mt19937 rng(20261220u);
    const llama_token anchor = 100;
    const llama_token tok_a  = 200;
    const llama_token tok_a2 = 300;
    const llama_token tok_b  = 400;
    const llama_token tok_c  = 500;

    // 1. High confidence: q0(A) = 0.80 >= 0.70 -> 0 leaves (plain 3-row M2 [r, A, A2])
    {
        std::vector<std::vector<llama_token_data>> dq = {
            { { tok_a, 0.0f, 0.80f }, { tok_b, 0.0f, 0.15f }, { tok_c, 0.0f, 0.05f } },
            { { tok_a2, 0.0f, 0.90f }, { tok_c, 0.0f, 0.10f } },
        };
        auto plan = common_nano_hybrid_tree_build(anchor, { tok_a, tok_a2 }, dq, 8, rng);
        assert(plan.n_leaves == 0);
        assert(plan.tree.size() == 0);
    }

    // 2. Medium confidence: q0(A) = 0.55 in [0.45, 0.70) -> 4-row [r, A, A2, B], parent = [-1, 0, 1, 0]
    {
        std::vector<std::vector<llama_token_data>> dq = {
            { { tok_a, 0.0f, 0.55f }, { tok_b, 0.0f, 0.35f }, { tok_c, 0.0f, 0.10f } },
            { { tok_a2, 0.0f, 0.80f }, { tok_c, 0.0f, 0.20f } },
        };
        auto plan = common_nano_hybrid_tree_build(anchor, { tok_a, tok_a2 }, dq, 8, rng);
        assert(plan.n_leaves == 1);
        assert(plan.tree.size() == 4);
        assert(plan.tree.parent == std::vector<int32_t>({ -1, 0, 1, 0 }));
        assert(plan.depth_leaves[0].size() == 1);
        assert(plan.depth_leaves[0][0].col == 3);
        assert(plan.depth_leaves[0][0].tok != tok_a);
    }

    // 3. Low confidence (depth-2 draft skipped -> chain = {A}): q0(A) = 0.35 < 0.45 -> 3-row [r, A, B], parent = [-1, 0, 0]
    {
        std::vector<std::vector<llama_token_data>> dq = {
            { { tok_a, 0.0f, 0.35f }, { tok_b, 0.0f, 0.40f }, { tok_c, 0.0f, 0.25f } },
        };
        auto plan = common_nano_hybrid_tree_build(anchor, { tok_a }, dq, 8, rng);
        assert(plan.n_leaves == 1);
        assert(plan.tree.size() == 3);
        assert(plan.tree.parent == std::vector<int32_t>({ -1, 0, 0 }));
        assert(plan.depth_leaves[0].size() == 1);
        assert(plan.depth_leaves[0][0].col == 2);
        assert(plan.depth_leaves[0][0].tok != tok_a);
    }

    std::printf("[PASS] test_hybrid_tree_gating_topologies (HI>=0.70 M2, 0.45..0.70 4-row, <0.45 3-row)\n");
}

static void test_verify_pq_multi_2child_exact() {
    const int32_t N_DRAWS = 200000;

    struct regime {
        const char * name;
        std::vector<llama_token_data> p;
        std::vector<llama_token_data> q;
    };

    std::vector<regime> regimes;

    // Regime 1: Skewed top_k=20, top_p=0.95, temp=1.0 on 262K vocab IDs
    {
        std::vector<llama_token> ids(20);
        std::vector<float> tl(20), dl(20);
        for (int k = 0; k < 20; ++k) {
            ids[k] = 512 + k * 9137;
            tl[k]  = (k == 0) ? 4.4f : (3.9f - 0.35f * k);
            dl[k]  = (k == 0) ? 4.9f : (3.5f - 0.33f * k + ((k == 1) ? 0.4f : 0.0f));
        }
        regimes.push_back({ "skewed_262k", softmax_dist(ids, tl, 0.95f), softmax_dist(ids, dl, 0.95f) });
    }

    // Regime 2: Shortlist-constrained draft (IDs < 65536) with ~30% target mass on IDs >= 65536
    {
        std::vector<llama_token> tids(20), dids;
        std::vector<float> tl(20), dl;
        for (int k = 0; k < 20; ++k) {
            const bool oos = (k % 3 == 1);
            tids[k] = oos ? (70000 + k * 7919) : (500 + k * 2111);
            tl[k]   = 4.5f - 0.32f * k;
            if (!oos) {
                dids.push_back(tids[k]);
                const float shift = (k == 0) ? 0.9f : ((k == 2) ? -1.1f : -0.1f);
                dl.push_back(tl[k] + shift);
            }
        }
        regimes.push_back({ "shortlist_65536", softmax_dist(tids, tl, 0.95f), softmax_dist(dids, dl, 0.95f) });
    }

    for (size_t ri = 0; ri < regimes.size(); ++ri) {
        const auto & reg = regimes[ri];
        std::mt19937 rng_d(1000u + (uint32_t) ri * 17u);
        std::mt19937 rng_b(2000u + (uint32_t) ri * 17u);
        std::mt19937 rng_x(3000u + (uint32_t) ri * 17u);
        std::mt19937 rng_v(4000u + (uint32_t) ri * 17u);
        std::uniform_real_distribution<double> uni(0.0, 1.0);

        llama_token_data_array p_arr = { const_cast<llama_token_data *>(reg.p.data()), reg.p.size(), 0, true };
        common_sampler_pq_stats st{};
        common_sampler_mb_params mb{};
        const std::function<bool(llama_token)> no_stop;

        int64_t acc_c0 = 0, acc_c1 = 0;
        std::unordered_map<llama_token, int64_t> hist;

        for (int32_t draw = 0; draw < N_DRAWS; ++draw) {
            const llama_token c0 = draw_from(reg.q, uni(rng_d));
            // Draw c1 without replacement from reg.q \ {c0}
            double rem = 0.0;
            for (const auto & c : reg.q) {
                if (c.p > 0.0f && c.id != c0) { rem += c.p; }
            }
            llama_token cands[2] = { c0, LLAMA_TOKEN_NULL };
            size_t n_cands = 1;
            if (rem > 1e-9) {
                const double tgt = uni(rng_b) * rem;
                double run = 0.0;
                for (const auto & c : reg.q) {
                    if (c.p <= 0.0f || c.id == c0) { continue; }
                    cands[1] = c.id;
                    run += c.p;
                    if (run >= tgt) { break; }
                }
                n_cands = 2;
            }
            const llama_token x = draw_from(reg.p, uni(rng_x));
            const auto res = common_sampler_verify_pq_multi(p_arr, reg.q, cands, n_cands, x, rng_v, false, st, nullptr, no_stop, mb);
            if (res.accepted_idx == 0) { acc_c0++; }
            if (res.accepted_idx == 1) { acc_c1++; }
            hist[res.id]++;
        }

        std::unordered_map<llama_token, double> pm;
        for (const auto & c : reg.p) { pm[c.id] = c.p; }
        double tv = 0.0, chi2 = 0.0;
        int df = 0;
        for (const auto & [tid, pv] : pm) {
            const int64_t obs = hist.count(tid) ? hist[tid] : 0;
            const double emp  = (double) obs / N_DRAWS;
            const double expc = pv * N_DRAWS;
            tv += 0.5 * std::fabs(emp - pv);
            if (expc >= 5.0) {
                const double d = (double) obs - expc;
                chi2 += (d * d) / expc;
                df++;
            }
        }
        for (const auto & [tid, cnt] : hist) {
            assert(pm.count(tid) != 0 && cnt > 0);
        }
        df = std::max(1, df - 1);
        const double chi2_red = chi2 / df;
        const double r0 = (double) acc_c0 / N_DRAWS;
        const double r1 = (double) acc_c1 / N_DRAWS;
        std::printf("  [PASS] %-16s acc_c0=%.4f +acc_c1=+%.4f (tot=%.4f) TV=%.5f chi2/df=%.2f\n",
                reg.name, r0, r1, r0 + r1, tv, chi2_red);
        assert(r1 > 0.02);
        assert(tv < 0.005);
        assert(chi2_red < 3.0);
    }
}

// Mirrors llama_tree1seq_gpu_mask_row in src/llama-kv-cache.cpp + prefix/SWA gating checks.
static bool tree1seq_gpu_mask_build_rows(
        const std::vector<int32_t>  & cell_pos,
        int64_t                       c0,
        int64_t                       n_kv,
        const std::vector<int32_t>  & parent,
        const std::vector<int32_t>  & q_pos,
        int32_t                       swa_type,
        std::vector<ggml_gpu_mask_row> & out_rows) {
    const int64_t n = (int64_t) parent.size();
    if (swa_type != GGML_GPU_MASK_SWA_NONE || n <= 0 || n > 64 || n_kv <= 0 || c0 < 0 ||
            (int64_t) cell_pos.size() < c0 + n || (int64_t) q_pos.size() != n) {
        return false;
    }
    int32_t min_q_pos = INT32_MAX;
    for (int32_t p : q_pos) {
        if (p < 0) { return false; }
        min_q_pos = std::min(min_q_pos, p);
    }
    for (int64_t j = 1; j < c0; ++j) {
        if (cell_pos[j - 1] > cell_pos[j]) {
            return false; // unordered prefix [0, c0) -> fallback to host fill
        }
    }
    if (c0 > 0 && cell_pos[c0 - 1] > min_q_pos) {
        return false;
    }
    std::vector<uint64_t> anc((size_t) n, 0ull);
    for (int64_t ci = 0; ci < n; ++ci) {
        uint64_t bits = 0ull;
        for (int64_t cur = ci; cur >= 0; cur = parent[cur]) {
            bits |= (1ull << cur);
        }
        anc[ci] = bits;
    }
    out_rows.resize((size_t) n);
    const int64_t pre    = std::min<int64_t>(c0, n_kv);
    const int64_t n_tail = std::min<int64_t>(n, std::max<int64_t>(0, n_kv - c0));
    for (int64_t ci = 0; ci < n; ++ci) {
        uint64_t vis = 0ull;
        for (int64_t cj = 0; cj < n_tail; ++cj) {
            const bool anc_ok = (cj == 0) || (((anc[ci] >> cj) & 1ull) != 0ull);
            if (anc_ok && cell_pos[c0 + cj] <= q_pos[ci]) {
                vis |= (1ull << cj);
            }
        }
        int64_t cj = 0;
        while (cj < n_tail && ((vis >> cj) & 1ull) != 0ull) { ++cj; }
        const int64_t k0 = cj;
        while (cj < n_tail && ((vis >> cj) & 1ull) == 0ull) { ++cj; }
        ggml_gpu_mask_row r = { 0, 0, 0 };
        if (cj == n_tail) {
            r.win_end = (int32_t) (pre + k0);
        } else {
            const int64_t b = cj;
            while (cj < n_tail && ((vis >> cj) & 1ull) != 0ull) { ++cj; }
            const int64_t e = cj;
            while (cj < n_tail) {
                if (((vis >> cj) & 1ull) != 0ull) {
                    return false; // >= 3 disjoint intervals -> fallback to host fill
                }
                ++cj;
            }
            r.sink_end = (int32_t) (pre + k0);
            r.win_beg  = (int32_t) (pre + b);
            r.win_end  = (int32_t) (pre + e);
        }
        out_rows[ci] = ggml_gpu_mask_normalize_row(r, n_kv);
    }
    return true;
}

static void test_tree1seq_gpu_mask_bit_exact() {
    struct tree_case {
        const char *         name;
        std::vector<int32_t> parent;
        std::vector<int32_t> depth;
    };
    const tree_case cases[] = {
        { "[r,A,B]",       { -1, 0, 0 },          { 0, 1, 1 } },
        { "[r,A,A2,B]",    { -1, 0, 1, 0 },       { 0, 1, 2, 1 } },
        { "[r,A,A2,B,B2]", { -1, 0, 1, 0, 3 },    { 0, 1, 2, 1, 2 } },
    };
    const int64_t c0   = 128;
    const int64_t n_kv = 192;

    for (const auto & tc : cases) {
        const int64_t n = (int64_t) tc.parent.size();
        std::vector<int32_t> cell_pos((size_t) (c0 + n));
        for (int64_t j = 0; j < c0; ++j) {
            cell_pos[j] = (int32_t) j;
        }
        std::vector<int32_t> q_pos((size_t) n);
        for (int64_t ci = 0; ci < n; ++ci) {
            q_pos[ci]        = (int32_t) c0 + tc.depth[ci];
            cell_pos[c0 + ci] = q_pos[ci];
        }

        // Exact host reference: causal prefix + tree1seq_patch_mask ancestor pruning
        std::vector<uint64_t> anc((size_t) n, 0ull);
        for (int64_t ci = 0; ci < n; ++ci) {
            for (int64_t cur = ci; cur >= 0; cur = tc.parent[cur]) { anc[ci] |= (1ull << cur); }
        }
        std::vector<uint16_t> ref16((size_t) (n * n_kv), (uint16_t) GGML_GPU_MASK_F16_DROP);
        std::vector<uint32_t> ref32((size_t) (n * n_kv), GGML_GPU_MASK_F32_DROP);
        for (int64_t ci = 0; ci < n; ++ci) {
            for (int64_t j = 0; j < c0 + n && j < n_kv; ++j) {
                if (cell_pos[j] <= q_pos[ci]) {
                    ref16[ci * n_kv + j] = (uint16_t) GGML_GPU_MASK_F16_KEEP;
                    ref32[ci * n_kv + j] = GGML_GPU_MASK_F32_KEEP;
                }
            }
            for (int64_t cj = 1; cj < n; ++cj) {
                if (((anc[ci] >> cj) & 1ull) == 0ull && c0 + cj < n_kv) {
                    ref16[ci * n_kv + c0 + cj] = (uint16_t) GGML_GPU_MASK_F16_DROP;
                    ref32[ci * n_kv + c0 + cj] = GGML_GPU_MASK_F32_DROP;
                }
            }
        }

        std::vector<ggml_gpu_mask_row> gm_rows;
        const bool ok = tree1seq_gpu_mask_build_rows(cell_pos, c0, n_kv, tc.parent, q_pos, GGML_GPU_MASK_SWA_NONE, gm_rows);
        assert(ok);

        std::vector<uint16_t> got16((size_t) (n * n_kv), 0x1234u);
        std::vector<uint32_t> got32((size_t) (n * n_kv), 0x12345678u);
        ggml_gpu_mask_fill_host_f16(got16.data(), gm_rows.data(), n, n_kv);
        ggml_gpu_mask_fill_host_f32(got32.data(), gm_rows.data(), n, n_kv);
        assert(std::memcmp(got16.data(), ref16.data(), ref16.size() * sizeof(uint16_t)) == 0);
        assert(std::memcmp(got32.data(), ref32.data(), ref32.size() * sizeof(uint32_t)) == 0);
    }

    // Fallback guards: SWA active, unordered prefix [0, c0), and >=3 disjoint intervals
    {
        std::vector<int32_t> cell_pos(c0 + 4);
        for (int64_t j = 0; j < c0; ++j) { cell_pos[j] = (int32_t) j; }
        const std::vector<int32_t> p4 = { -1, 0, 1, 0 };
        const std::vector<int32_t> q4 = { (int32_t) c0, (int32_t) c0 + 1, (int32_t) c0 + 2, (int32_t) c0 + 1 };
        for (int i = 0; i < 4; ++i) { cell_pos[c0 + i] = q4[i]; }
        std::vector<ggml_gpu_mask_row> gm;

        // SWA active -> must reject
        assert(!tree1seq_gpu_mask_build_rows(cell_pos, c0, n_kv, p4, q4, GGML_GPU_MASK_SWA_STANDARD, gm));

        // Unordered prefix [0, c0) -> must reject
        auto bad_pos = cell_pos;
        bad_pos[c0 - 2] = (int32_t) c0;
        assert(!tree1seq_gpu_mask_build_rows(bad_pos, c0, n_kv, p4, q4, GGML_GPU_MASK_SWA_NONE, gm));

        // >=3 disjoint intervals: [r, A, B, A2, C, A3] -> A3 (col 5) has anc={0,1,3,5} => vis=0b101011 (3 runs!)
        const std::vector<int32_t> p6 = { -1, 0, 0, 1, 0, 3 };
        const std::vector<int32_t> q6 = { (int32_t) c0, (int32_t) c0 + 1, (int32_t) c0 + 1,
                                          (int32_t) c0 + 2, (int32_t) c0 + 1, (int32_t) c0 + 3 };
        std::vector<int32_t> pos6(c0 + 6);
        for (int64_t j = 0; j < c0; ++j) { pos6[j] = (int32_t) j; }
        for (int i = 0; i < 6; ++i) { pos6[c0 + i] = q6[i]; }
        assert(!tree1seq_gpu_mask_build_rows(pos6, c0, n_kv, p6, q6, GGML_GPU_MASK_SWA_NONE, gm));
    }

    std::printf("[PASS] test_tree1seq_gpu_mask_bit_exact ([r,A,B], [r,A,A2,B], [r,A,A2,B,B2] F16/F32 + SWA/prefix/3-run fallbacks)\n");
}

static void test_vgraph_slot_offset_disjoint() {
    constexpr int PLAN_SLOTS_MAX = 64;
    auto pick_slot = [&](uint32_t n_tokens, uint32_t n_outputs, bool tree_live, int vgraph_maxw) -> int {
        const int  slot_off = tree_live ? 32 : 0;
        const int  max_w    = std::min(vgraph_maxw, PLAN_SLOTS_MAX - slot_off);
        const bool verify   = n_tokens >= 2 && n_tokens <= (uint32_t) max_w && n_outputs == n_tokens;
        return verify ? (slot_off + (int) n_tokens - 1) : 0;
    };

    assert(pick_slot(3, 3, false, 8)  == 2);  // M2 chain
    assert(pick_slot(4, 4, false, 8)  == 3);  // 4-row chain
    assert(pick_slot(3, 3, true,  8)  == 34); // [r,A,B] tree (disjoint from M2!)
    assert(pick_slot(4, 4, true,  8)  == 35); // [r,A,A2,B] tree
    assert(pick_slot(1, 1, false, 8)  == 0);  // single-token decode
    assert(pick_slot(4, 1, false, 8)  == 0);  // prefill chunk
    assert(pick_slot(33, 33, true, 64) == 0); // >32 tree safe fallback (< 64)
    assert(pick_slot(32, 32, true, 64) == 63); // max valid tree slot < 64

    // Every chain width [2..32] is strictly disjoint from every tree width [2..32]
    for (uint32_t w = 2; w <= 32; ++w) {
        const int sc = pick_slot(w, w, false, 32);
        const int st = pick_slot(w, w, true,  32);
        assert(sc >= 1 && sc < 32);
        assert(st >= 33 && st < PLAN_SLOTS_MAX);
        assert(sc != st);
    }
    std::printf("[PASS] test_vgraph_slot_offset_disjoint (M2->2, [r,A,B]->34, [r,A,A2,B]->35, bounds <64)\n");
}

int main() {
    test_hybrid_tree_gating_topologies();
    test_verify_pq_multi_2child_exact();
    test_tree1seq_gpu_mask_bit_exact();
    test_vgraph_slot_offset_disjoint();
    std::printf("test-nano-hybrid-tree-pq: ALL PASS\n");
    return 0;
}
