// TREE1SEQ decline paths on a real decode (CPU, the generated dummy llama model): a tree split over ubatches, a tree
// on fragmented KV cells, a tree split over llama_decode calls and a batch with wrong tree positions all decline
// without an assert, and the chain rows then give the logits of a plain chain decode. A tree in one ubatch on
// consecutive cells is still verified as a tree (baseline), and a context that never arms decodes as before.
// usage: test-spec-tree1seq-decode -m <llama-dense.gguf> [-ngl N] [-tol T]   (-ngl 99: the same cases on the GPU
//   backend; T = max |diff| / (1 + max |ref|) per row, default 1e-3)

#include "llama.h"
#include "test-portable-env.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static llama_model * g_model = nullptr;
static int32_t       g_vocab = 0;
static int           g_fail  = 0;
static float         g_tol   = 1e-3f;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

struct row_t {
    llama_token  tok;
    llama_pos    pos;
    llama_seq_id seq;
    bool         out;
};

using logits_t = std::vector<std::vector<float>>;

static llama_context * mk_ctx(uint32_t n_ubatch, ggml_type type_k = GGML_TYPE_F16, ggml_type type_v = GGML_TYPE_F16) {
    llama_context_params p = llama_context_default_params();
    p.n_ctx           = 256;
    p.n_batch         = 64;
    p.n_ubatch        = n_ubatch;
    p.n_seq_max       = 2;
    p.kv_unified      = true;
    p.type_k          = type_k;
    p.type_v          = type_v;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.n_threads       = 2;
    p.n_threads_batch = 2;
    p.no_perf         = true;
    return llama_init_from_model(g_model, p);
}

// decode rows; the output rows' logits are appended to out (in row order)
static int32_t decode(llama_context * ctx, const std::vector<row_t> & rows, logits_t * out = nullptr) {
    llama_batch b = llama_batch_init((int32_t) rows.size(), 0, 1);
    for (size_t i = 0; i < rows.size(); ++i) {
        b.token[i]     = rows[i].tok;
        b.pos[i]       = rows[i].pos;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = rows[i].seq;
        b.logits[i]    = rows[i].out;
    }
    b.n_tokens = (int32_t) rows.size();
    const int32_t ret = llama_decode(ctx, b);
    if (ret == 0 && out) {
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i].out) {
                const float * l = llama_get_logits_ith(ctx, (int32_t) i);
                out->emplace_back(l, l + g_vocab);
            }
        }
    }
    llama_batch_free(b);
    return ret;
}

static bool close_to(const std::vector<float> & a, const std::vector<float> & ref) {
    float m = 0.0f, d = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        m = std::max(m, std::fabs(ref[i]));
        d = std::max(d, std::fabs(a[i] - ref[i]));
    }
    return std::isfinite(d) && d <= g_tol * (1.0f + m);
}

// the tree: anchor a, chain d1 d2 d3 (columns 0..3), branch x4 (child of the anchor) and x5 (child of x4)
static const llama_token T_TOK[6] = { 20, 21, 22, 23, 40, 41 };
static const int32_t     T_PAR[6] = { -1, 0, 1, 2, 0, 4 };
static const int32_t     T_DEP[6] = { 0, 1, 2, 3, 1, 2 };
static const llama_pos   P0       = 8; // the prefix holds positions 0..7

static std::vector<row_t> prefix_rows(llama_seq_id seq, llama_token t0) {
    std::vector<row_t> r;
    for (llama_pos p = 0; p < P0; ++p) {
        r.push_back({ (llama_token) (t0 + p), p, seq, false });
    }
    return r;
}

static std::vector<row_t> tree_rows(llama_seq_id seq) {
    std::vector<row_t> r;
    for (int c = 0; c < 6; ++c) {
        r.push_back({ T_TOK[c], P0 + T_DEP[c], seq, true });
    }
    return r;
}

static std::vector<row_t> path_rows(const std::vector<int> & cols, llama_seq_id seq, bool out) {
    std::vector<row_t> r;
    for (size_t d = 0; d < cols.size(); ++d) {
        r.push_back({ T_TOK[cols[d]], P0 + (llama_pos) d, seq, out });
    }
    return r;
}

struct refs_t {
    logits_t chain;   // columns 0..3 decoded as a plain chain
    logits_t branch;  // a x4 x5 decoded as a plain chain
    logits_t next_k;  // token 50 at position 11 after the chain prefix a d1 d2
    logits_t next_b;  // token 50 at position 11 after a x4 x5
    logits_t side;    // seq 1: prefix 60.. then 70..73 (the parallel no-tree sequence)
};

static refs_t make_refs() {
    refs_t r;
    {
        llama_context * ctx = mk_ctx(64);
        decode(ctx, prefix_rows(0, 1));
        decode(ctx, path_rows({ 0, 1, 2, 3 }, 0, true), &r.chain);
        llama_free(ctx);
    }
    {
        llama_context * ctx = mk_ctx(64);
        decode(ctx, prefix_rows(0, 1));
        decode(ctx, path_rows({ 0, 4, 5 }, 0, true), &r.branch);
        decode(ctx, { { 50, P0 + 3, 0, true } }, &r.next_b);
        llama_free(ctx);
    }
    {
        llama_context * ctx = mk_ctx(64);
        decode(ctx, prefix_rows(0, 1));
        decode(ctx, path_rows({ 0, 1, 2 }, 0, false));
        decode(ctx, { { 50, P0 + 3, 0, true } }, &r.next_k);
        llama_free(ctx);
    }
    {
        llama_context * ctx = mk_ctx(64);
        decode(ctx, prefix_rows(0, 60));
        decode(ctx, { { 70, 8, 0, true }, { 71, 9, 0, true }, { 72, 10, 0, true }, { 73, 11, 0, true } }, &r.side);
        llama_free(ctx);
    }
    return r;
}

static bool arm(llama_context * ctx, llama_seq_id seq = 0) {
    return llama_tree1seq_set(ctx, seq, T_PAR, 6);
}

static void check_chain(const char * name, const logits_t & got, size_t off, const refs_t & R, int n = 4) {
    for (int c = 0; c < n; ++c) {
        CHECK(got.size() > off + c && close_to(got[off + c], R.chain[c]), "%s: chain column %d differs from the plain chain decode", name, c);
    }
}

// baseline: one ubatch, consecutive cells -> verified as a tree, the branch commit gives the branch's next logits
static void t_tree(const refs_t & R) {
    llama_context * ctx = mk_ctx(64);
    const char * why = llama_tree1seq_unsupported(ctx);
    CHECK(why == nullptr, "tree: the dummy llama context is refused: %s", why ? why : "");
    decode(ctx, prefix_rows(0, 1));
    CHECK(arm(ctx), "tree: arm refused");
    logits_t l;
    CHECK(decode(ctx, tree_rows(0), &l) == 0, "tree: decode failed");
    CHECK(llama_tree1seq_declined(ctx, 0) == nullptr, "tree: declined: %s", llama_tree1seq_declined(ctx, 0));
    check_chain("tree", l, 0, R);
    CHECK(l.size() == 6 && close_to(l[4], R.branch[1]) && close_to(l[5], R.branch[2]), "tree: branch columns differ from the branch chain decode");
    const int32_t keep[3] = { 0, 4, 5 };
    CHECK(llama_tree1seq_commit(ctx, 0, keep, 3), "tree: branch commit failed");
    logits_t n;
    CHECK(decode(ctx, { { 50, P0 + 3, 0, true } }, &n) == 0 && close_to(n[0], R.next_b[0]), "tree: next token after the branch commit differs");
    llama_free(ctx);
    printf("ok  tree      one ubatch: tree verify, branch commit exact\n");
}

static void set_compact_host(bool host) {
#ifdef _WIN32
    _putenv_s("LLAMA_TREE1SEQ_COMPACT_HOST", host ? "1" : "0");
#else
    if (host) {
        setenv("LLAMA_TREE1SEQ_COMPACT_HOST", "1", 1);
    } else {
        unsetenv("LLAMA_TREE1SEQ_COMPACT_HOST");
    }
#endif
}

// N4: on-stream device gather vs host v1 (LLAMA_TREE1SEQ_COMPACT_HOST=1) must be bitwise identical in both
// serialized KV state (read immediately after commit without manual sync) and next-token logits.
static void t_n4_bitwise() {
    std::vector<ggml_type> kv_types = { GGML_TYPE_F16 };
    const int32_t n_head = llama_model_n_head(g_model);
    const int32_t head_dim = n_head > 0 ? llama_model_n_embd(g_model) / n_head : 0;
    const int32_t kv_gqa = head_dim * llama_model_n_head_kv(g_model);
    if (kv_gqa > 0 && (kv_gqa % 32) == 0) {
        kv_types.push_back(GGML_TYPE_Q8_0);
    }

    for (ggml_type kt : kv_types) {
        auto run_arm = [&](bool host_v1, const std::vector<int32_t> & keep,
                std::vector<uint8_t> & state_out, logits_t & next_out) {
            set_compact_host(host_v1);
            llama_context * ctx = mk_ctx(64, kt, kt);
            if (ctx == nullptr) {
                CHECK(false, "n4_bit(%s): mk_ctx failed", ggml_type_name(kt));
                return;
            }
            CHECK(decode(ctx, prefix_rows(0, 1)) == 0, "n4_bit(%s): prefix failed", ggml_type_name(kt));
            CHECK(arm(ctx), "n4_bit(%s): arm refused", ggml_type_name(kt));
            CHECK(decode(ctx, tree_rows(0)) == 0, "n4_bit(%s): tree decode failed", ggml_type_name(kt));
            CHECK(llama_tree1seq_declined(ctx, 0) == nullptr, "n4_bit(%s): declined", ggml_type_name(kt));
            CHECK(llama_tree1seq_commit(ctx, 0, keep.data(), (int32_t) keep.size()), "n4_bit(%s): commit failed", ggml_type_name(kt));

            // no llama_synchronize here: state_write_data must sync any queued async compaction
            const size_t sz = llama_state_seq_get_size(ctx, 0);
            state_out.resize(sz);
            const size_t got = llama_state_seq_get_data(ctx, state_out.data(), state_out.size(), 0);
            CHECK(sz > 0 && got == sz, "n4_bit(%s): state_seq_get_data %zu != %zu", ggml_type_name(kt), got, sz);

            next_out.clear();
            CHECK(decode(ctx, { { 50, P0 + (llama_pos) keep.size(), 0, true } }, &next_out) == 0,
                    "n4_bit(%s): next decode failed", ggml_type_name(kt));
            llama_free(ctx);
        };

        const std::vector<int32_t> keep_branch = { 0, 4, 5 };
        const std::vector<int32_t> keep_chain  = { 0, 1, 2 };

        std::vector<uint8_t> st_dev_b, st_host_b, st_dev_c, st_host_c;
        logits_t lg_dev_b, lg_host_b, lg_dev_c, lg_host_c;
        run_arm(false, keep_branch, st_dev_b,  lg_dev_b);
        run_arm(true,  keep_branch, st_host_b, lg_host_b);
        run_arm(false, keep_chain,  st_dev_c,  lg_dev_c);
        run_arm(true,  keep_chain,  st_host_c, lg_host_c);

        CHECK(!st_dev_b.empty() && st_dev_b.size() == st_host_b.size() &&
                std::memcmp(st_dev_b.data(), st_host_b.data(), st_dev_b.size()) == 0,
                "n4_bit(%s): branch KV state differs from host v1", ggml_type_name(kt));
        CHECK(lg_dev_b.size() == 1 && lg_host_b.size() == 1 &&
                !lg_dev_b[0].empty() && lg_dev_b[0].size() == lg_host_b[0].size() &&
                std::memcmp(lg_dev_b[0].data(), lg_host_b[0].data(), lg_dev_b[0].size() * sizeof(float)) == 0,
                "n4_bit(%s): branch next logits differ from host v1", ggml_type_name(kt));
        CHECK(!st_dev_c.empty() && st_dev_c.size() == st_host_c.size() &&
                std::memcmp(st_dev_c.data(), st_host_c.data(), st_dev_c.size()) == 0,
                "n4_bit(%s): chain KV state differs from host v1", ggml_type_name(kt));
        CHECK(lg_dev_c.size() == 1 && lg_host_c.size() == 1 &&
                !lg_dev_c[0].empty() && lg_dev_c[0].size() == lg_host_c[0].size() &&
                std::memcmp(lg_dev_c[0].data(), lg_host_c[0].data(), lg_dev_c[0].size() * sizeof(float)) == 0,
                "n4_bit(%s): chain next logits differ from host v1", ggml_type_name(kt));

        // async safety: immediate state_read_data and clear(true) right after async branch commit
        set_compact_host(false);
        llama_context * ctx = mk_ctx(64, kt, kt);
        if (ctx != nullptr) {
            CHECK(decode(ctx, prefix_rows(0, 1)) == 0, "n4_bit(%s): async prefix failed", ggml_type_name(kt));
            CHECK(arm(ctx), "n4_bit(%s): async arm 1 refused", ggml_type_name(kt));
            CHECK(decode(ctx, tree_rows(0)) == 0, "n4_bit(%s): async tree 1 failed", ggml_type_name(kt));
            CHECK(llama_tree1seq_commit(ctx, 0, keep_branch.data(), (int32_t) keep_branch.size()),
                    "n4_bit(%s): async commit 1 failed", ggml_type_name(kt));
            const size_t rsz = llama_state_seq_set_data(ctx, st_host_b.data(), st_host_b.size(), 0);
            CHECK(rsz == st_host_b.size(), "n4_bit(%s): state_seq_set_data %zu != %zu", ggml_type_name(kt), rsz, st_host_b.size());
            logits_t lg_restored;
            CHECK(decode(ctx, { { 50, P0 + 3, 0, true } }, &lg_restored) == 0 &&
                    lg_restored.size() == 1 && lg_host_b.size() == 1 &&
                    std::memcmp(lg_restored[0].data(), lg_host_b[0].data(), lg_host_b[0].size() * sizeof(float)) == 0,
                    "n4_bit(%s): restored logits after async commit differ", ggml_type_name(kt));

            llama_memory_seq_rm(llama_get_memory(ctx), 0, P0, -1);
            CHECK(arm(ctx), "n4_bit(%s): async arm 2 refused", ggml_type_name(kt));
            CHECK(decode(ctx, tree_rows(0)) == 0, "n4_bit(%s): async tree 2 failed", ggml_type_name(kt));
            CHECK(llama_tree1seq_commit(ctx, 0, keep_branch.data(), (int32_t) keep_branch.size()),
                    "n4_bit(%s): async commit 2 failed", ggml_type_name(kt));
            llama_memory_clear(llama_get_memory(ctx), true);
            CHECK(decode(ctx, prefix_rows(0, 1)) == 0, "n4_bit(%s): post-clear prefix failed", ggml_type_name(kt));
            CHECK(decode(ctx, path_rows({ 0, 4, 5 }, 0, false)) == 0, "n4_bit(%s): post-clear branch failed", ggml_type_name(kt));
            logits_t lg_cleared;
            CHECK(decode(ctx, { { 50, P0 + 3, 0, true } }, &lg_cleared) == 0 &&
                    lg_cleared.size() == 1 && lg_host_b.size() == 1 && close_to(lg_cleared[0], lg_host_b[0]),
                    "n4_bit(%s): post-clear logits differ", ggml_type_name(kt));
            llama_free(ctx);
        }
    }
    set_compact_host(false);
    printf("ok  n4_bit    device gather == host v1 bitwise (KV state + logits, async state/clear sync)\n");
}

// forced split: n_ubatch 4 < 6 columns -> declined, chain exact, chain-prefix commit, next token exact
static void t_split(const refs_t & R) {
    llama_context * ctx = mk_ctx(4);
    decode(ctx, prefix_rows(0, 1));
    CHECK(arm(ctx), "split: arm refused");
    logits_t l;
    CHECK(decode(ctx, tree_rows(0), &l) == 0, "split: decode failed");
    const char * why = llama_tree1seq_declined(ctx, 0);
    CHECK(why && strncmp(why, "split", 5) == 0, "split: not declined as split (%s)", why ? why : "null");
    check_chain("split", l, 0, R);
    const int32_t keep_b[3] = { 0, 4, 5 };
    const int32_t keep_c[3] = { 0, 1, 2 };
    CHECK(llama_tree1seq_commit(ctx, 0, keep_c, 3), "split: chain-prefix commit failed");
    CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == P0 + 2, "split: pos max %d after the commit", llama_memory_seq_pos_max(llama_get_memory(ctx), 0));
    logits_t n;
    CHECK(decode(ctx, { { 50, P0 + 3, 0, true } }, &n) == 0 && close_to(n[0], R.next_k[0]), "split: next token after the chain commit differs");
    // a branch commit on a declined tree is refused (its rows were not exact) and frees the tree cells but column 0
    decode(ctx, { { 51, P0 + 4, 0, false } });
    llama_memory_seq_rm(llama_get_memory(ctx), 0, P0, -1);
    CHECK(arm(ctx), "split: second arm refused");
    CHECK(decode(ctx, tree_rows(0)) == 0, "split: second decode failed");
    CHECK(!llama_tree1seq_commit(ctx, 0, keep_b, 3), "split: a branch commit on a declined tree was taken");
    CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == P0, "split: pos max %d after the refused commit (want %d)", llama_memory_seq_pos_max(llama_get_memory(ctx), 0), P0);
    llama_free(ctx);
    printf("ok  split     n_ubatch 4: declined, chain exact, chain commit exact, branch commit refused\n");
}

// --parallel 2, mixed: seq 1 (no tree) has 4 rows before seq 0's tree, n_ubatch 8 splits the tree
static void t_mixed(const refs_t & R) {
    llama_context * ctx = mk_ctx(8);
    decode(ctx, prefix_rows(0, 1));
    decode(ctx, prefix_rows(1, 60));
    CHECK(arm(ctx), "mixed: arm refused");
    std::vector<row_t> rows = { { 70, 8, 1, true }, { 71, 9, 1, true }, { 72, 10, 1, true }, { 73, 11, 1, true } };
    for (const auto & r : tree_rows(0)) {
        rows.push_back(r);
    }
    logits_t l;
    CHECK(decode(ctx, rows, &l) == 0, "mixed: decode failed");
    const char * why = llama_tree1seq_declined(ctx, 0);
    CHECK(why && strncmp(why, "split", 5) == 0, "mixed: not declined as split (%s)", why ? why : "null");
    for (int i = 0; i < 4; ++i) {
        CHECK(l.size() > (size_t) i && close_to(l[i], R.side[i]), "mixed: the no-tree sequence's row %d differs", i);
    }
    check_chain("mixed", l, 4, R);
    const int32_t keep[4] = { 0, 1, 2, 3 };
    CHECK(llama_tree1seq_commit(ctx, 0, keep, 4), "mixed: chain commit failed");
    CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == P0 + 3 && llama_memory_seq_pos_max(llama_get_memory(ctx), 1) == 11, "mixed: pos max after the commit");
    llama_free(ctx);
    printf("ok  mixed     parallel tree + no-tree, n_ubatch 8: declined, both sequences exact\n");
}

// fragmented cache (--kv-unified): seq 1's cells interleave seq 0's prefix and are freed -> the tree gets non-consecutive
// cells, and plain KV now verifies and compacts them directly via per-column col_cell[] without declining
static void t_cells(const refs_t & R) {
    llama_context * ctx = mk_ctx(64);
    std::vector<row_t> rows;
    for (llama_pos p = 0; p < P0; ++p) {
        rows.push_back({ (llama_token) (1 + p), p, 0, false });
        rows.push_back({ (llama_token) (60 + p), p, 1, false });
    }
    CHECK(decode(ctx, rows) == 0, "cells: interleaved prefix failed");
    llama_memory_seq_rm(llama_get_memory(ctx), 1, -1, -1);
    CHECK(arm(ctx), "cells: arm refused");
    logits_t l;
    CHECK(decode(ctx, tree_rows(0), &l) == 0, "cells: decode failed");
    CHECK(llama_tree1seq_declined(ctx, 0) == nullptr, "cells: fragmented plain KV should not decline (%s)",
            llama_tree1seq_declined(ctx, 0));
    check_chain("cells", l, 0, R);
    CHECK(l.size() == 6 && close_to(l[4], R.branch[1]) && close_to(l[5], R.branch[2]),
            "cells: branch columns differ on fragmented KV");
    const int32_t keep[3] = { 0, 4, 5 };
    CHECK(llama_tree1seq_commit(ctx, 0, keep, 3), "cells: branch commit on fragmented KV failed");
    logits_t n;
    CHECK(decode(ctx, { { 50, P0 + 3, 0, true } }, &n) == 0 && close_to(n[0], R.next_b[0]),
            "cells: next token after fragmented branch commit differs");
    llama_free(ctx);
    printf("ok  cells     fragmented unified KV: verified as tree, branch + commit exact\n");
}

// a tree split over two llama_decode calls: the first call drops the arm and decodes as a chain, the second (falling
// positions) is refused with -1 and leaves the cache as it was
static void t_calls(const refs_t & R) {
    llama_context * ctx = mk_ctx(64);
    decode(ctx, prefix_rows(0, 1));
    CHECK(arm(ctx), "calls: arm refused");
    const auto all = tree_rows(0);
    logits_t l;
    CHECK(decode(ctx, { all[0], all[1], all[2] }, &l) == 0, "calls: first call failed");
    check_chain("calls", l, 0, R, 3);
    CHECK(decode(ctx, { all[3], all[4], all[5] }) == -1, "calls: the second call (falling positions, no arm) was not refused");
    CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == P0 + 2, "calls: the refused call changed the cache");
    const int32_t keep[1] = { 0 };
    CHECK(!llama_tree1seq_commit(ctx, 0, keep, 1), "calls: commit after a dropped arm was taken");
    llama_free(ctx);
    printf("ok  calls     tree over two llama_decode calls: arm dropped, chain exact, falling rest refused (-1)\n");
}

// a batch whose positions break the layout (consecutive positions for all 6 rows): the arm is dropped, plain decode
static void t_pos(const refs_t & R) {
    llama_context * ctx = mk_ctx(64);
    decode(ctx, prefix_rows(0, 1));
    CHECK(arm(ctx), "pos: arm refused");
    std::vector<row_t> rows;
    for (int c = 0; c < 6; ++c) {
        rows.push_back({ T_TOK[c], P0 + c, 0, true });
    }
    logits_t l;
    CHECK(decode(ctx, rows, &l) == 0, "pos: decode failed");
    CHECK(llama_tree1seq_declined(ctx, 0) == nullptr, "pos: a dropped arm reports a declined tree");
    check_chain("pos", l, 0, R);
    llama_free(ctx);
    printf("ok  pos       wrong tree positions: arm dropped, plain decode\n");
}

// flag off: no arm, the tree API untouched -> the chain decode is the reference one, nothing declined
static void t_off(const refs_t & R) {
    llama_context * ctx = mk_ctx(4);
    decode(ctx, prefix_rows(0, 1));
    logits_t l;
    CHECK(decode(ctx, path_rows({ 0, 1, 2, 3 }, 0, true), &l) == 0, "off: decode failed");
    check_chain("off", l, 0, R);
    CHECK(llama_tree1seq_declined(ctx, 0) == nullptr, "off: declined without an arm");
    llama_free(ctx);
    printf("ok  off       no arm: chain decode unchanged\n");
}

// kv_rows (LLAMA_KV_ROWS=1) refuses the arm up front when the backend takes kv_rows
static void t_kv_rows() {
    setenv("LLAMA_KV_ROWS", "1", 1);
    llama_context * ctx = mk_ctx(64);
    unsetenv("LLAMA_KV_ROWS");
    const char * why = llama_tree1seq_unsupported(ctx);
    if (why && strstr(why, "kv_rows")) {
        CHECK(!arm(ctx), "kv_rows: arm taken with kv_rows on");
        printf("ok  kv_rows   refused up front: %s\n", why);
    } else {
        printf("ok  kv_rows   kv_rows not enabled on this backend/context (skipped)\n");
    }
    llama_free(ctx);
}

int main(int argc, char ** argv) {
    const char * path = nullptr;
    int32_t      ngl  = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            path = argv[++i];
        } else if (strcmp(argv[i], "-ngl") == 0 && i + 1 < argc) {
            ngl = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-tol") == 0 && i + 1 < argc) {
            g_tol = (float) atof(argv[++i]);
        }
    }
    if (path == nullptr) {
        fprintf(stderr, "usage: %s -m <llama-dense.gguf>\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    g_model = llama_model_load_from_file(path, mp);
    if (g_model == nullptr) {
        fprintf(stderr, "failed to load %s\n", path);
        return 1;
    }
    g_vocab = llama_vocab_n_tokens(llama_model_get_vocab(g_model));

    const refs_t R = make_refs();
    if (R.chain.size() != 4 || R.branch.size() != 3 || R.next_k.size() != 1 || R.next_b.size() != 1 || R.side.size() != 4) {
        fprintf(stderr, "FAIL: reference decodes\n");
        return 1;
    }
    t_tree(R);
    t_n4_bitwise();
    t_split(R);
    t_mixed(R);
    t_cells(R);
    t_calls(R);
    t_pos(R);
    t_off(R);
    t_kv_rows();

    llama_model_free(g_model);
    llama_backend_free();
    printf("%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
