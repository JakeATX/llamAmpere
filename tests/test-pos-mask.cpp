// CPU test for the LLAMA_KQ_POSMASK position-compare KQ mask (ggml-pos-mask.h, src/llama-pos-mask.h).
// Random cell layouts (holes, unordered positions, several sequences) are turned into descriptors and expanded;
// every F16, F32 and packed value must match a direct evaluation of the host mask rule, and the warp-ballot
// packing of the CUDA kernel (emulated here) must give the same words as the host packing.

#include "ggml-pos-mask.h"
#include "llama-hparams.h"
#include "llama-kv-cells.h"
#include "llama-pos-mask.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

static int g_fail = 0;
static int64_t g_n_visible = 0;

#define CHECK(cond, ...) do { if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d] ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); ++g_fail; } } while (0)

// the host loop's rule (llama-kv-cache.cpp set_input_attn_mask_impl, no ALiBi, no M-RoPE)
static bool ref_visible(const llama_kv_cells & cells, uint32_t j, llama_seq_id seq, llama_pos p1, bool causal,
        uint32_t n_swa, llama_swa_type swa_type, uint32_t n_swa_sink) {
    if (cells.is_empty(j) || !cells.seq_has(j, seq)) {
        return false;
    }
    const llama_pos p0 = cells.pos_get(j);
    if (causal && p0 > p1) {
        return false;
    }
    if (swa_type != LLAMA_SWA_TYPE_NONE && p0 >= (llama_pos) n_swa_sink && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
        return false;
    }
    return true;
}

// the packed kernel: lane l of the warp for chunk c tests cells 64c + l and 64c + 32 + l, one ballot per word
static void emulate_ballot_packed(const ggml_pos_mask_params & p, const std::vector<int32_t> & desc, std::vector<uint32_t> & out) {
    const int64_t n_w = (p.n_kv + 31)/32;
    out.assign((size_t) (n_w*p.n_rows), 0xDEADBEEFu);
    const ggml_pos_mask_qrow * rows = (const ggml_pos_mask_qrow *) (desc.data() + (int64_t) p.n_groups*p.n_kv);
    for (int64_t row = 0; row < p.n_rows; ++row) {
        const int32_t * kp = desc.data() + (int64_t) rows[row].group*p.n_kv;
        for (int64_t c = 0; c < (p.n_kv + 63)/64; ++c) {
            uint32_t w[2] = { 0, 0 };
            for (int lane = 0; lane < 32; ++lane) {
                for (int h = 0; h < 2; ++h) {
                    const int64_t j = 64*c + 32*h + lane;
                    if (j < p.n_kv && ggml_pos_mask_visible(p, kp[j], rows[row], j)) {
                        w[h] |= 1u << lane;
                    }
                }
            }
            for (int lane = 0; lane < 2; ++lane) {
                if (2*c + lane < n_w) {
                    out[(size_t) (row*n_w + 2*c + lane)] = w[lane];
                }
            }
        }
    }
}

static void run_case(std::mt19937 & rng, int n_seq, uint32_t n_cells, uint32_t n_tokens, bool causal,
        llama_swa_type swa_type, uint32_t n_swa, uint32_t n_swa_sink, int tree_bits) {
    std::vector<llama_kv_cells> streams(1);
    llama_kv_cells & cells = streams[0];
    cells.resize(n_cells);
    std::uniform_int_distribution<int> pct(0, 99);
    std::uniform_int_distribution<int> seq_d(0, n_seq - 1);
    for (uint32_t i = 0; i < n_cells; ++i) {
        if (pct(rng) < 15) {
            continue; // hole
        }
        // mostly ascending positions with local shuffles (a ring after wrap-around / seq_rm reuse)
        const llama_pos pos = (llama_pos) i + (pct(rng) < 10 ? (llama_pos) (rng() % 64) - 32 : 0);
        cells.pos_set(i, pos < 0 ? 0 : pos);
        cells.seq_add(i, seq_d(rng));
        const llama_seq_id s2 = seq_d(rng);
        if (pct(rng) < 5 && !cells.seq_has(i, s2)) {
            cells.seq_add(i, s2); // shared prefix cell
        }
    }
    std::vector<llama_pos> q_pos(n_tokens);
    std::vector<llama_seq_id> q_seq(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        q_pos[i] = (llama_pos) (rng() % (n_cells + 40));
        q_seq[i] = seq_d(rng);
    }
    const int64_t n_kv = std::max<int64_t>(1, (int64_t) n_cells - (int64_t) (rng() % 3)); // may cover fewer cells than the stream

    ggml_pos_mask_params p = {};
    p.causal     = causal;
    p.n_swa      = (int32_t) n_swa;
    p.swa_type   = (int32_t) swa_type;
    p.n_swa_sink = (int32_t) n_swa_sink;
    std::vector<int32_t> desc;
    const auto cells_of = [&](llama_seq_id) -> const llama_kv_cells & { return cells; };
    const bool ok = llama_pos_mask_build(q_pos.data(), q_seq.data(), n_tokens, n_kv, cells_of, p, desc);
    CHECK(ok, "build failed (n_seq=%d)", n_seq);
    if (!ok) {
        return;
    }
    CHECK((int64_t) desc.size() == (int64_t) p.n_groups*n_kv + 4*(int64_t) n_tokens, "descriptor size");

    // tree window: rows keep a random subset of 64 cells starting at tail_c0
    std::vector<uint64_t> keep(n_tokens, ~0ull);
    if (tree_bits) {
        p.tail_c0 = (int32_t) (n_kv > 80 ? n_kv - 70 : 0);
        ggml_pos_mask_qrow * rows = (ggml_pos_mask_qrow *) (desc.data() + (size_t) p.n_groups*n_kv);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            keep[i] = ((uint64_t) rng() << 32) | rng();
            rows[i].keep_lo = (uint32_t) keep[i];
            rows[i].keep_hi = (uint32_t) (keep[i] >> 32);
        }
    }

    std::vector<uint16_t> m16((size_t) (n_kv*n_tokens));
    std::vector<uint32_t> m32((size_t) (n_kv*n_tokens));
    const int64_t n_w = (n_kv + 31)/32;
    std::vector<uint32_t> mp((size_t) (n_w*n_tokens));
    ggml_pos_mask_fill_host(p, desc.data(), m16.data(), 2, false);
    ggml_pos_mask_fill_host(p, desc.data(), m32.data(), 4, false);
    ggml_pos_mask_fill_host(p, desc.data(), mp.data(), 4, true);

    int64_t n_bad = 0, n_vis = 0;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int64_t j = 0; j < n_kv; ++j) {
            bool want = ref_visible(cells, (uint32_t) j, q_seq[i], q_pos[i], causal, n_swa, swa_type, n_swa_sink);
            if (tree_bits && j >= p.tail_c0 && j < (int64_t) p.tail_c0 + 64) {
                want = want && ((keep[i] >> (j - p.tail_c0)) & 1);
            }
            n_vis += want;
            const bool got16 = m16[(size_t) (i*n_kv + j)] == 0x0000;
            const bool got32 = m32[(size_t) (i*n_kv + j)] == 0x00000000u;
            const bool gotp  = (mp[(size_t) (i*n_w + j/32)] >> (j%32)) & 1;
            n_bad += got16 != want || got32 != want || gotp != want;
            n_bad += m16[(size_t) (i*n_kv + j)] != (want ? 0x0000 : 0xFC00);
            n_bad += m32[(size_t) (i*n_kv + j)] != (want ? 0x00000000u : 0xFF800000u);
        }
        for (int64_t j = n_kv; j < 32*n_w; ++j) {
            n_bad += (mp[(size_t) (i*n_w + j/32)] >> (j%32)) & 1; // bits past n_kv stay 0
        }
    }
    std::vector<uint32_t> mb;
    emulate_ballot_packed(p, desc, mb);
    CHECK(mb == mp, "ballot packing differs from host packing");
    CHECK(n_bad == 0, "%lld mismatches (n_seq=%d n_cells=%u n_tok=%u causal=%d swa=%d n_swa=%u sink=%u tree=%d)",
            (long long) n_bad, n_seq, n_cells, n_tokens, (int) causal, (int) swa_type, n_swa, n_swa_sink, tree_bits);
    g_n_visible += n_vis;
}

// TREE1SEQ: folding the ancestor drops into the keep window equals patching the host mask (tree1seq_patch_mask)
static void run_tree_case(std::mt19937 & rng, int32_t n_cols, uint32_t n_pre, bool packed) {
    const uint32_t n_cells = n_pre + (uint32_t) n_cols + 3;
    llama_kv_cells cells;
    cells.resize(n_cells);
    for (uint32_t i = 0; i < n_pre; ++i) {
        cells.pos_set(i, (llama_pos) i);
        cells.seq_add(i, 0);
    }
    // the tree: column 0 is the root, each column's parent is an earlier column, positions are root + depth
    std::vector<int32_t> parent(n_cols, -1), depth(n_cols, 0);
    std::vector<uint64_t> anc(n_cols, 1);
    for (int32_t c = 1; c < n_cols; ++c) {
        parent[c] = (int32_t) (rng() % c);
        depth[c]  = depth[parent[c]] + 1;
        anc[c]    = anc[parent[c]] | (1ull << c);
    }
    // columns sit in consecutive cells, in shuffled order inside the window
    std::vector<uint32_t> col_cell(n_cols);
    for (int32_t c = 0; c < n_cols; ++c) {
        col_cell[c] = n_pre + (uint32_t) c;
    }
    std::shuffle(col_cell.begin() + 1, col_cell.end(), rng);
    for (int32_t c = 0; c < n_cols; ++c) {
        cells.pos_set(col_cell[c], (llama_pos) (n_pre + depth[c]));
        cells.seq_add(col_cell[c], 0);
    }
    // the ubatch: a few non-tree rows, then the columns in a random row order; some columns live in another ubatch
    const uint32_t n_extra = 2;
    const uint32_t n_tokens = n_extra + (uint32_t) n_cols;
    std::vector<int32_t> col_ub(n_cols);
    std::vector<int32_t> perm(n_cols);
    for (int32_t c = 0; c < n_cols; ++c) {
        perm[c] = (int32_t) n_extra + c;
    }
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<llama_pos> q_pos(n_tokens);
    std::vector<llama_seq_id> q_seq(n_tokens, 0);
    std::vector<uint8_t> here(n_cols);
    for (uint32_t i = 0; i < n_extra; ++i) {
        q_pos[i] = (llama_pos) (rng() % (n_pre + 1));
    }
    for (int32_t c = 0; c < n_cols; ++c) {
        col_ub[c] = perm[c];
        q_pos[perm[c]] = (llama_pos) (n_pre + depth[c]);
        here[c] = (rng() % 8) != 0;
    }
    const int64_t n_kv = n_cells - (rng() % 2)*(n_cols > 2 ? 2 : 0); // sometimes the last columns are past n_kv

    ggml_pos_mask_params p = {};
    p.causal = 1;
    std::vector<int32_t> desc;
    const auto cells_of = [&](llama_seq_id) -> const llama_kv_cells & { return cells; };
    CHECK(llama_pos_mask_build(q_pos.data(), q_seq.data(), n_tokens, n_kv, cells_of, p, desc), "tree build");

    // reference: the plain mask, then the host patch
    const int64_t n_w = (n_kv + 31)/32;
    std::vector<uint16_t> ref((size_t) (n_kv*n_tokens));
    std::vector<uint32_t> refp((size_t) (n_w*n_tokens));
    ggml_pos_mask_fill_host(p, desc.data(), ref.data(), 2, false);
    ggml_pos_mask_fill_host(p, desc.data(), refp.data(), 4, true);
    for (int32_t ci = 0; ci < n_cols; ++ci) {
        if (!here[ci]) {
            continue;
        }
        for (int32_t cj = 1; cj < n_cols; ++cj) {
            const int64_t cell = col_cell[cj];
            if ((anc[ci] >> cj & 1) || cell >= n_kv) {
                continue;
            }
            ref[(size_t) (col_ub[ci]*n_kv + cell)] = 0xFC00;
            refp[(size_t) (col_ub[ci]*n_w + cell/32)] &= ~(1u << (cell%32));
        }
    }

    int64_t c_min = INT64_MAX, c_max = -1;
    llama_pos_mask_tree_span(col_cell.data(), n_cols, n_kv, c_min, c_max);
    if (c_max >= 0) {
        CHECK(c_max - c_min < 64, "span");
        p.tail_c0 = (int32_t) c_min;
        auto * rows = (ggml_pos_mask_qrow *) (desc.data() + (size_t) p.n_groups*n_kv);
        CHECK(llama_pos_mask_tree_fold(anc.data(), col_ub.data(), col_cell.data(), here.data(), n_cols, n_kv, c_min, rows, p.n_rows), "fold");
    }
    if (packed) {
        std::vector<uint32_t> got((size_t) (n_w*n_tokens));
        ggml_pos_mask_fill_host(p, desc.data(), got.data(), 4, true);
        CHECK(got == refp, "tree packed mask differs (n_cols=%d n_pre=%u)", n_cols, n_pre);
        std::vector<uint32_t> mb;
        emulate_ballot_packed(p, desc, mb);
        CHECK(mb == refp, "tree ballot packing differs (n_cols=%d n_pre=%u)", n_cols, n_pre);
    } else {
        std::vector<uint16_t> got((size_t) (n_kv*n_tokens));
        ggml_pos_mask_fill_host(p, desc.data(), got.data(), 2, false);
        CHECK(got == ref, "tree mask differs (n_cols=%d n_pre=%u)", n_cols, n_pre);
    }
}

int main() {
    std::mt19937 rng(1234);
    const llama_swa_type swa_types[] = { LLAMA_SWA_TYPE_NONE, LLAMA_SWA_TYPE_STANDARD, LLAMA_SWA_TYPE_CHUNKED, LLAMA_SWA_TYPE_SYMMETRIC };
    int n_cases = 0;
    for (int n_seq : { 1, 2, 5 }) {
        for (uint32_t n_cells : { 1u, 31u, 64u, 65u, 300u, 2049u }) {
            for (uint32_t n_tokens : { 1u, 4u, 17u }) {
                for (bool causal : { true, false }) {
                    for (llama_swa_type st : swa_types) {
                        for (uint32_t sink : { 0u, 4u }) {
                            const uint32_t n_swa = st == LLAMA_SWA_TYPE_NONE ? 0 : 1 + rng() % 128;
                            run_case(rng, n_seq, n_cells, n_tokens, causal, st, n_swa, sink, 0);
                            run_case(rng, n_seq, n_cells, n_tokens, causal, st, n_swa, sink, 1);
                            n_cases += 2;
                        }
                    }
                }
            }
        }
    }

    for (int32_t n_cols : { 1, 2, 7, 16, 33, 64 }) {
        for (uint32_t n_pre : { 0u, 5u, 100u, 1000u }) {
            for (int rep = 0; rep < 4; ++rep) {
                run_tree_case(rng, n_cols, n_pre, rep & 1);
                ++n_cases;
            }
        }
    }

    // more sequences than the descriptor holds: the builder refuses
    {
        llama_kv_cells cells;
        cells.resize(8);
        std::vector<llama_pos> q_pos(GGML_POS_MASK_MAX_GROUPS + 1, 0);
        std::vector<llama_seq_id> q_seq(GGML_POS_MASK_MAX_GROUPS + 1);
        for (size_t i = 0; i < q_seq.size(); ++i) {
            q_seq[i] = (llama_seq_id) i;
        }
        ggml_pos_mask_params p = {};
        std::vector<int32_t> desc;
        const auto cells_of = [&](llama_seq_id) -> const llama_kv_cells & { return cells; };
        CHECK(!llama_pos_mask_build(q_pos.data(), q_seq.data(), (uint32_t) q_seq.size(), 8, cells_of, p, desc), "group limit");
        q_seq.assign(q_seq.size(), 0);
        q_pos[3] = -1;
        CHECK(!llama_pos_mask_build(q_pos.data(), q_seq.data(), (uint32_t) q_seq.size(), 8, cells_of, p, desc), "negative position");
    }

    CHECK(g_n_visible > 0, "degenerate cases: nothing visible");
    if (g_fail) {
        std::fprintf(stderr, "test-pos-mask: %d failure(s) over %d cases\n", g_fail, n_cases);
        return 1;
    }
    std::printf("test-pos-mask: OK (%d cases)\n", n_cases);
    return 0;
}
