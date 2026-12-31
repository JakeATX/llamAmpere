// [TAG_GDN_REPLAY_LANES] per-lane GDN replay on the static verify graph (LLAMA_GDN_REPLAY_LANES=1) against the split
// ubatches of the default (one ubatch per pending replay). The env is read once per process, so the test runs itself
// twice (=0 and =1) and compares the logits of every decoded token:
//   A. 4 seqs, verify rounds of n == n_rs_seq and n == n_rs_seq + 1 tokens, a different rollback per seq each round,
//      one seq restored from a state blob (stale) mid-way. With lanes the rounds must run as joint ubatches.
//   C. only seqs {0, 2, 3} verify while seq 1 is idle (bystander cell between them), with seq 1 at replay 0 or with a
//      pending rollback; then seq 1 decodes again. Unified and per-seq KV.
//   B. (B1) two long prompts with different pending replays and a small n_ubatch: no mixed ubatch narrower than
//      n_rs_seq (llama_memory_recurrent::replay_split::advance asserts it), or than 2 with short join.
//   D. short verify rounds (n = 2..4 with n_rs_seq 4) with mixed rollbacks, including r > n (a lane that rejected a
//      whole n = 4 round next to lanes with r = 0: the per-lane conv shift count), uneven widths in one batch, a
//      1-token lane, and an idle seq 1 with a pending rollback between active seqs.
//   E. a seq whose cell lies between the cells of two others, which share a ubatch without it: in the same batch with
//      another pending rollback, or idle in that round. All its last tokens are then taken back, at once or one or two
//      rounds later. Its recurrent state and its next logits must be those of the same calls with one decode per seq (find_slot
//      moved its cell without its older conv snapshots). Unified cache only: seqs 0 and 2 share no ubatch otherwise.
//   F. the seqs of a short ubatch change cells themselves: two that started in reverse order, or two around a cell whose
//      seq has left. The tokens of that ubatch are then taken back, at once or two rounds later, or the ubatch before it
//      had the same shape without a change of cells: the checkpoint must have moved along.
//   G. random rounds of 2, 3 and 4 seqs: short, full and long widths, idle seqs, rollbacks (also two in a row), seqs that
//      leave, start, are saved and loaded (whole or partial, also into another seq), or copied. After every round
//      each row a later decode can read (state, checkpoint, ring slots, conv snapshots) must be that of the same calls with
//      one decode per seq. LLAMA_TEST_LANES_ROUNDS=N sets the rounds per configuration (default 60), _SEED the first seed.
//      LLAMA_TEST_LANES_LAYERS=N compares only the rows of the first N recurrent layers and no logits: for a real model on
//      a card, where the width of a batch changes the rounding and the difference grows with the depth.
//      LLAMA_TEST_LANES_RANDOM=replay runs only E to I (also for models without replay lanes), =copies only G, H and I with
//      gdn_replay off (1 + n_rs_seq states per seq).
//   H. a state saved some tokens back (LLAMA_STATE_SEQ_FLAGS_BACK) is that of a text that ends there.
//   I. the ubatches of one batch are tried in order before the first one runs. In that trial a seq leaves its cell, and a copied
//      seq of the next ubatch gets it: the cell still holds the first seq and must not be marked as cleared.
//      Here and before every joint batch of G the trial alone is also run: it must leave the whole cell table as it was.
// Then the same two runs with one recurrent state per sequence (LLAMA_GDN_REPLAY_ONE=1): the logits must be those of the
// runs with two.
// With LLAMA_GDN_REPLAY_SHORT=1 in the environment the test also runs a third child, lanes on with
// LLAMA_GDN_REPLAY_SHORT_JOIN=0 (short rounds split), and needs: off == split == joined (logits) and more joint
// ubatches when joined than split.
// Needs a GDN model, e.g. the generated qwen35-dense.gguf: test-gdn-replay-lanes -m <MODEL_DIR>/qwen35-dense.gguf
#include "arg.h"
#include "common.h"
#include "llama.h"

#include "../src/llama-batch.h"
#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-model.h"

#include <algorithm>
#include <climits>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

static constexpr uint32_t K      = 4; // n_rs_seq
static constexpr int      N_SEQS = 4;

// LLAMA_TEST_LANES_RANDOM=copies: scenario G with 1 + n_rs_seq states per seq (gdn_replay off)
static bool test_copies() {
    const char * e = getenv("LLAMA_TEST_LANES_RANDOM");
    return e != nullptr && strcmp(e, "copies") == 0;
}

static llama_memory_recurrent * get_recr(llama_context * ctx) {
    llama_memory_i * mem = ctx->get_memory();
    if (auto * h = dynamic_cast<llama_memory_hybrid *>(mem)) {
        return h->get_mem_recr();
    }
    return dynamic_cast<llama_memory_recurrent *>(mem);
}

// all that says which rows of the memory belong to which seq
static std::vector<std::pair<const char *, std::vector<int64_t>>> cell_table(const llama_memory_recurrent & m) {
    std::vector<std::pair<const char *, std::vector<int64_t>>> t;
    auto add = [&](const char * name, const auto & v) {
        t.emplace_back(name, std::vector<int64_t>(v.begin(), v.end()));
    };
    std::vector<int64_t> v;
    for (const auto & c : m.cells) {
        v.insert(v.end(), { c.pos, c.src, c.src0, c.tail, (int64_t) c.rs_max, (int64_t) c.seq_id.size() });
        v.insert(v.end(), c.seq_id.begin(), c.seq_id.end());
    }
    add("cells", v);
    v = { (int64_t) m.head, (int64_t) m.used, (int64_t) m.n, m.rs_z };
    add("head, used, n, rs_z", v);
    v.clear();
    for (const auto & f : m.fast_verify) {
        v.insert(v.end(), { f.active, f.cell, f.base_plane, f.head_plane, f.ingr_plane, (int64_t) f.n_tokens, (int64_t) f.pending_rb, (int64_t) f.flushed_rb, f.pos_end });
    }
    add("fast_verify", v);
    add("rs_idx",       m.rs_idx);
    add("rs_valid",     m.rs_valid);
    add("rs_keep_n",    m.rs_keep_n);
    add("rs_base",      m.rs_base);
    add("rs_off",       m.rs_off);
    add("replay_len",   m.replay_len);
    add("ckpt_span",    m.ckpt_span);
    add("s_stale",      m.s_stale);
    add("fast_s_plane", m.fast_s_plane);
    return t;
}

// splits the batch as llama_decode does, which tries its ubatches on the cell table, but runs none of them
static bool trial_keeps_table(llama_context * ctx, const llama_batch & batch, std::string & what) {
    const llama_model * model = llama_get_model(ctx);
    llama_batch_allocr balloc(model->hparams.n_pos_per_embd());
    llama_batch_compat compat(ctx, batch);
    const auto before = cell_table(*get_recr(ctx));
    if (!balloc.init(*compat.batch_ext, model->vocab, true) ||
            ctx->get_memory()->init_batch(balloc, llama_n_ubatch(ctx), false)->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        what = "trial of the ubatches failed";
        return false;
    }
    const auto after = cell_table(*get_recr(ctx));
    for (size_t i = 0; i < before.size(); ++i) {
        if (before[i].second != after[i].second) {
            what = std::string(before[i].first) + " after the trial of the ubatches";
            return false;
        }
    }
    return true;
}

static llama_context * make_ctx(const common_params & params, llama_model * model, uint32_t n_ubatch, bool unified = false, int n_seqs = N_SEQS) {
    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max  = n_seqs;
    cparams.n_rs_seq   = K;
    cparams.gdn_replay = !test_copies();
    cparams.kv_unified = unified;
    cparams.n_ctx      = 2048;
    cparams.n_batch    = 512;
    cparams.n_ubatch   = n_ubatch;
    return llama_init_from_model(model, cparams);
}

// decodes n[s] tokens for every seq s from pos[s] on, all outputs; appends the logits in batch order
static bool decode_round(llama_context * ctx, std::vector<llama_pos> & pos, const std::vector<uint32_t> & n,
        uint32_t & rng, int n_vocab, std::vector<float> & out) {
    uint32_t total = 0;
    for (uint32_t c : n) {
        total += c;
    }
    llama_batch batch = llama_batch_init(total, 0, 1);
    for (int s = 0; s < (int) n.size(); ++s) {
        for (uint32_t i = 0; i < n[s]; ++i) {
            rng = rng * 1664525u + 1013904223u;
            common_batch_add(batch, (llama_token) ((rng >> 8) % (uint32_t) n_vocab), pos[s]++, { s }, true);
        }
    }
    bool ok = llama_decode(ctx, batch) == 0;
    for (int32_t i = 0; ok && i < batch.n_tokens; ++i) {
        const float * lg = llama_get_logits_ith(ctx, i);
        ok = lg != nullptr;
        if (ok) {
            out.insert(out.end(), lg, lg + n_vocab);
        }
    }
    llama_batch_free(batch);
    return ok;
}

static bool rollback(llama_context * ctx, std::vector<llama_pos> & pos, int s, uint32_t r) {
    if (r == 0) {
        return true;
    }
    pos[s] -= (llama_pos) r;
    return llama_memory_seq_rm(llama_get_memory(ctx), s, pos[s], -1);
}

// largest difference of one row, relative to the row's largest value. A wrong row is off by about 1, rounding by about 1e-7
static double row_diff(const ggml_tensor * tj, const ggml_tensor * ta, size_t off_j, size_t off_a, size_t size) {
    std::vector<uint8_t> bj(size);
    std::vector<uint8_t> ba(size);
    ggml_backend_tensor_get(tj, bj.data(), off_j, size);
    ggml_backend_tensor_get(ta, ba.data(), off_a, size);
    if (memcmp(bj.data(), ba.data(), size) == 0) {
        return 0.0;
    }
    const int64_t n = (int64_t) (size / ggml_type_size(tj->type)) * ggml_blck_size(tj->type);
    std::vector<float> fj(n);
    std::vector<float> fa(n);
    if (tj->type == GGML_TYPE_F32) {
        memcpy(fj.data(), bj.data(), size);
        memcpy(fa.data(), ba.data(), size);
    } else {
        ggml_get_type_traits(tj->type)->to_float(bj.data(), fj.data(), n);
        ggml_get_type_traits(ta->type)->to_float(ba.data(), fa.data(), n);
    }
    double d = 0.0;
    double m = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double e = fabs((double) fj[i] - (double) fa[i]);
        d = std::max(d, std::isfinite(e) ? e : INFINITY);
        m = std::max(m, std::max(fabs((double) fj[i]), fabs((double) fa[i])));
    }
    return m > 0.0 ? d / m : 0.0;
}

// all rows of seq q that a later decode can read, in both contexts; what: the first kind of row that differs
static double seq_diff(const llama_memory_recurrent & mj, const llama_memory_recurrent & ma, llama_seq_id q, double tol, std::string & what) {
    const int32_t cj = mj.cells[q].tail;
    const int32_t ca = ma.cells[q].tail;
    if ((cj < 0) != (ca < 0)) {
        what = "cell";
        return INFINITY;
    }
    if (cj < 0) {
        return 0.0;
    }
    if (mj.cells[cj].pos != ma.cells[ca].pos || mj.replay_len[q] != ma.replay_len[q] || mj.ckpt_span[q] != ma.ckpt_span[q] ||
            mj.s_stale[q] != ma.s_stale[q] || mj.rs_valid[q] != ma.rs_valid[q]) {
        what = "bookkeeping";
        return INFINITY;
    }
    double worst = 0.0;
    const char * layers_env = getenv("LLAMA_TEST_LANES_LAYERS");
    int n_layers = layers_env ? atoi(layers_env) : INT_MAX;
    auto check = [&](const char * name, const ggml_tensor * tj, const ggml_tensor * ta, size_t off_j, size_t off_a, size_t size) {
        const double d = size == 0 ? 0.0 : row_diff(tj, ta, off_j, off_a, size);
        if (d > tol && worst <= tol) {
            what = name;
        }
        worst = std::max(worst, d);
    };
    // the pending rollback. Without replay a move into another cell applies it, so the two sides may differ in it
    const uint32_t r  = mj.gdn_replay ? mj.replay_len[q] : mj.rs_idx[q];
    const uint32_t ra = ma.gdn_replay ? ma.replay_len[q] : ma.rs_idx[q];
    // the row of snapshot group g of a cell
    auto snap_row = [](const llama_memory_recurrent & m, int32_t cell, uint32_t g) {
        return (size_t) (m.rs_ring ? (m.rs_base[cell] + g) % (K + 1) : g) * m.size + (size_t) cell;
    };
    // a rollback leaves at least one token (taking back all of them clears the seq), so the conv state in front of the
    // first token is never read
    const uint32_t n_older = std::min<uint32_t>(mj.rs_valid[q], (uint32_t) mj.cells[cj].pos);
    for (size_t il = 0; il < mj.r_l.size() && n_layers > 0; ++il) {
        if (mj.r_l[il] == nullptr) {
            continue;
        }
        n_layers--;
        if (mj.gdn_replay && mj.s_ckpt_l[il] != nullptr) {
            const ggml_tensor * tj = mj.s_ckpt_l[il];
            const ggml_tensor * ta = ma.s_ckpt_l[il];
            const size_t row = tj->nb[1];
            if (!mj.s_stale[q] && !mj.gdn_replay_one) {
                check("state", mj.s_l[il], ma.s_l[il], cj * row, ca * row, row);
            }
            check("checkpoint", tj, ta, cj * row, ca * row, row);
            const ggml_tensor * ij = mj.ingr_l[il];
            const size_t ring = ij->nb[1];
            check("ring", ij, ma.ingr_l[il], cj * ring, ca * ring, ring / K * (mj.ckpt_span[q] - r));
        }
        const std::pair<const ggml_tensor *, const ggml_tensor *> snaps[3] = { { mj.r_l[il], ma.r_l[il] }, { mj.p_l[il], ma.p_l[il] },
            { mj.gdn_replay ? nullptr : mj.s_l[il], mj.gdn_replay ? nullptr : ma.s_l[il] } };
        for (const auto & [tj, ta] : snaps) {
            for (uint32_t g = 0; tj != nullptr && g <= n_older && std::max(r, ra) + g <= K; ++g) {
                const size_t row = tj->nb[1];
                const char * name = tj == mj.s_l[il] ? (g == 0 ? "state" : "older state") : g == 0 ? "conv" : "older conv";
                check(name, tj, ta, snap_row(mj, cj, r + g) * row, snap_row(ma, ca, ra + g) * row, row);
            }
        }
    }
    return worst;
}

// the logits of a seq: largest difference relative to the largest value
static double logits_diff(const float * a, const float * b, size_t n) {
    if (getenv("LLAMA_TEST_LANES_LAYERS") != nullptr) {
        return 0.0;
    }
    double d = 0.0;
    double m = 1e-30;
    for (size_t i = 0; i < n; ++i) {
        const double x = fabs((double) a[i] - (double) b[i]);
        d = std::max(d, std::isfinite(x) ? x : INFINITY);
        m = std::max(m, fabs((double) b[i]));
    }
    return d / m;
}

// joint against alone. The attention cells of a unified cache lie in another order then, and 1 token alone takes another
// CPU path than 1 token per seq, so equal bits cannot be asked for.
// A card takes the kernel of an F32 matrix by the number of columns, which is the tokens of all seqs of a ubatch: FP32 products up to 3,
// TF32 ones (10 mantissa bits) from 4 on, the tile kernel up to 16 and cuBLAS above, which round differently. 3 tokens alone and 2 x 3
// joint are then equal to about 1e-3 only, without any wrong row. With FP32 products at every width all rounds are within 1e-4. A wrong
// row differs by about 0.5, so 1e-2 still finds it
static bool on_card = false;
static double moved_tol() {
    const char * e = getenv("LLAMA_TEST_LANES_TOL");
    return e != nullptr ? std::max(1e-2, atof(e)) : on_card ? 1e-2 : 1e-4;
}

enum between_kind { BETWEEN_PENDING, BETWEEN_IDLE, MEMBERS_REVERSED, MEMBERS_GAP, MEMBERS_EARLIER, MEMBERS_SAME_GRAPH };
struct between_case {
    const char * name;
    between_kind kind;
    uint32_t     n_later;  // rounds between the one that moved the cells and the rollback
    uint32_t     n_tokens; // tokens per seq in those rounds
};
static const between_case between_cases[] = {
    { "E: rollback pending",                BETWEEN_PENDING,  0, 0 },
    { "E: idle",                            BETWEEN_IDLE,     0, 0 },
    { "E: idle, rollback a round later",    BETWEEN_IDLE,     1, 3 },
    { "E: idle, rollback two rounds later", BETWEEN_IDLE,     2, 1 },
    { "F: started in reverse order",        MEMBERS_REVERSED, 0, 0 },
    { "F: the seq between has left",        MEMBERS_GAP,      0, 0 },
    { "F: moved two rounds before",         MEMBERS_EARLIER,  2, 1 },
    { "F: moved, graph shape as before",    MEMBERS_SAME_GRAPH, 0, 0 },
};

// scenarios E, F: one side, everything in joint batches or with one decode per seq
struct between_run {
    llama_context_ptr       ctx;
    int                     n_vocab;
    bool                    alone;
    bool                    last_first = false; // the batch starts with the last seq
    std::vector<llama_pos>  pos = std::vector<llama_pos>(N_SEQS, 0);
    std::vector<uint32_t>   rng = { 11, 22, 33, 44 }; // one token stream per seq, so both sides decode the same tokens
    std::vector<std::vector<float>> out = std::vector<std::vector<float>>(N_SEQS); // the logits of the last round

    bool round(const std::vector<uint32_t> & n) {
        llama_batch batch = llama_batch_init(64, 0, 1);
        bool ok = true;
        auto flush = [&]() {
            ok = ok && (batch.n_tokens == 0 || llama_decode(ctx.get(), batch) == 0);
            for (int32_t i = 0; ok && i < batch.n_tokens; ++i) {
                const float * lg = llama_get_logits_ith(ctx.get(), i);
                ok = lg != nullptr;
                if (ok) {
                    std::vector<float> & o = out[batch.seq_id[i][0]];
                    o.insert(o.end(), lg, lg + n_vocab);
                }
            }
            common_batch_clear(batch);
        };
        for (int k = 0; k < N_SEQS; ++k) {
            const int s = last_first ? N_SEQS - 1 - k : k;
            out[s].clear();
            for (uint32_t i = 0; i < n[s]; ++i) {
                rng[s] = rng[s] * 1664525u + 1013904223u;
                common_batch_add(batch, (llama_token) ((rng[s] >> 8) % (uint32_t) n_vocab), pos[s]++, { s }, true);
            }
            if (alone) {
                flush();
            }
        }
        flush();
        llama_batch_free(batch);
        return ok;
    }
    bool back(int s, uint32_t r) {
        return rollback(ctx.get(), pos, s, r);
    }
    // up to the last rollbacks; last: the widths of the round behind them
    bool prepare(const between_case & bc, std::vector<uint32_t> & last) {
        last = { K + 1, K + 1, K + 1, 0 };
        if (bc.kind == MEMBERS_REVERSED) {
            // seq 1 gets the first cell; the first ubatch with both is a short one with every token before it taken back
            last = { K + 1, K + 1, 0, 0 };
            return round({ 0, 15, 0, 0 }) && round({ 12, 0, 0, 0 }) && round({ 0, K, 0, 0 }) && round({ K, 0, 0, 0 }) && back(0, K) && back(1, K) &&
                round({ 3, 3, 0, 0 }) && back(0, 3) && back(1, 3);
        }
        if (bc.kind == MEMBERS_EARLIER) {
            // the same start; the cells change in the round of 2 tokens, the two rounds behind it change nothing and are
            // taken back with 1 of those 2: every round here has the checkpoint of the first one before it
            last = { K + 1, K + 1, 0, 0 };
            bool ok = round({ 0, 15, 0, 0 }) && round({ 12, 0, 0, 0 }) && round({ 0, K, 0, 0 }) && round({ K, 0, 0, 0 }) && back(0, K) && back(1, K) &&
                round({ 2, 2, 0, 0 });
            for (uint32_t i = 0; i < bc.n_later; ++i) {
                ok = ok && round({ bc.n_tokens, bc.n_tokens, 0, 0 });
            }
            const uint32_t r = bc.n_later * bc.n_tokens + 1;
            return ok && back(0, r) && back(1, r);
        }
        if (bc.kind == MEMBERS_SAME_GRAPH) {
            // rounds of 2 tokens that are taken back whole have one graph shape; in the last one the batch names seq 1
            // first, so the two change cells
            last = { K + 1, K + 1, 0, 0 };
            bool ok = round({ 12, 15, 0, 0 }) && round({ K, K, 0, 0 }) && back(0, K) && back(1, K);
            for (int i = 0; i < 4; ++i) {
                last_first = i == 3;
                ok = ok && round({ 2, 2, 0, 0 }) && back(0, 2) && back(1, 2);
            }
            last_first = false;
            return ok;
        }
        if (!round({ 12, 15, 18, 0 }) || !round({ K, K, K, 0 })) {
            return false;
        }
        if (bc.kind == MEMBERS_GAP) {
            last = { K + 1, 0, K + 1, 0 };
            return back(0, K) && back(2, K) && llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, -1, -1) && round({ 3, 0, 3, 0 }) && back(0, 3) && back(2, 3);
        }
        if (bc.kind == BETWEEN_PENDING) {
            // 3 tokens each (below n_rs_seq): seqs 0 and 2 agree and share a ubatch, seq 1 has a rollback pending
            return back(1, K) && round({ 3, 3, 3, 0 }) && back(1, 3);
        }
        // seqs 0 and 2 verify without seq 1, which has nothing pending and loses its last K tokens afterwards
        bool ok = round({ K + 1, 0, K + 1, 0 });
        for (uint32_t i = 0; i < bc.n_later; ++i) {
            ok = ok && round({ bc.n_tokens, bc.n_tokens, bc.n_tokens, 0 });
        }
        return ok && back(1, K);
    }
};

// scenario G
struct random_case {
    int      n_seqs;
    bool     unified;
    uint32_t n_ubatch;
    bool     ones; // also rounds of 1 token per seq: 1 token alone rounds differently from 1 token in a joint ubatch
};
static const random_case random_cases[] = {
    { 2, true,  64, false }, { 2, false, 64, false }, { 3, true, 64, false }, { 3, false, 64, false },
    { 4, true,  64, false }, { 4, false, 64, false }, { 4, true, 24, false },
    { 2, true,  64, true  }, { 3, true,  64, true  }, { 4, true, 64, true  }, { 4, false, 64, true },
};

enum random_event { EV_LEFT, EV_KEPT, EV_ADDED, EV_LOADED, EV_LOADED_OTHER, EV_PARTIAL, EV_COPIED, EV_BACK, EV_BACK_TWICE, EV_BACK_REFUSED,
    EV_OWN_SHORT, EV_OWN_FULL, EV_OWN_LONG, EV_OTHER, EV_COUNT };
static const char * random_event_names[EV_COUNT] = { "left", "all others left", "started", "loaded", "loaded into another seq", "partial state loaded",
    "copied", "rollbacks", "rollbacks of an idle seq or on top of another", "rollbacks refused",
    "own cell changed in a round < n_rs_seq", "== n_rs_seq", "> n_rs_seq", "cell changed by a round of others" };

struct random_stats {
    uint64_t n_rounds  = 0;
    uint64_t n_wrong   = 0;
    double   max_right = 0.0; // largest difference in a round counted as right
    double   min_wrong = INFINITY;
    uint64_t ev[EV_COUNT] = {};
};

static bool run_random(const common_params & params, llama_model * model, int n_vocab, const random_case & rc, uint32_t seed, int n_rounds, random_stats & st) {
    const double tol = moved_tol();
    llama_context_ptr cj(make_ctx(params, model, rc.n_ubatch, rc.unified, rc.n_seqs)); // joint
    llama_context_ptr ca(make_ctx(params, model, 64,          rc.unified, rc.n_seqs)); // one decode per seq
    if (!cj || !ca) {
        return false;
    }
    llama_context * both[2] = { cj.get(), ca.get() };
    llama_memory_recurrent * mj = get_recr(cj.get());
    llama_memory_recurrent * ma = get_recr(ca.get());
    if (mj == nullptr || ma == nullptr || mj->gdn_replay == test_copies()) {
        return false;
    }
    uint32_t rng = 7919u * seed + 17u;
    auto rnd = [&](uint32_t n) { // 0 .. n - 1
        rng = rng * 1664525u + 1013904223u;
        return (rng >> 10) % n;
    };
    struct saved { bool ok = false; bool partial = false; llama_pos pos = 0; std::vector<uint8_t> data[2]; };
    std::vector<llama_pos> pos(rc.n_seqs, 0);
    std::vector<uint32_t>  last(rc.n_seqs, 0);  // tokens of the last round that are still there
    std::vector<uint32_t>  gen(rc.n_seqs, 0);   // counts the texts of a seq: a partial state is only for the same text
    std::vector<uint32_t>  part_gen(rc.n_seqs, 0);
    std::vector<saved>     part(rc.n_seqs);
    saved full;
    std::string trace;
    auto note = [&](const std::string & e) {
        trace += " " + e;
        if (trace.size() > 600) {
            trace.erase(0, trace.size() - 600);
        }
    };
    auto forget = [&](int s) {
        pos[s]  = 0;
        last[s] = 0;
        gen[s]++;
    };
    auto remove = [&](int s) {
        for (llama_context * c : both) {
            llama_memory_seq_rm(llama_get_memory(c), s, -1, -1);
        }
        forget(s);
    };
    auto back = [&](int s, uint32_t r, bool more) {
        bool ok[2];
        for (int i = 0; i < 2; ++i) {
            ok[i] = llama_memory_seq_rm(llama_get_memory(both[i]), s, pos[s] - (llama_pos) r, -1);
        }
        if (ok[0] != ok[1]) {
            return false;
        }
        note("back" + std::to_string(s) + ":" + std::to_string(r) + (ok[0] ? "" : "refused"));
        if (!ok[0]) {
            st.ev[EV_BACK_REFUSED]++;
            remove(s); // what a server does: read the text again
            return true;
        }
        st.ev[more ? EV_BACK_TWICE : EV_BACK]++;
        pos[s]  -= (llama_pos) r;
        last[s] -= std::min(last[s], r);
        return true;
    };

    int n_print = 0;
    for (int round = 0; round < n_rounds; ++round) {
        st.n_rounds++;
        std::string what;
        bool ok = true;
        // something other than a decode
        const uint32_t e = rnd(100);
        const int      s = (int) rnd(rc.n_seqs);
        const int      t = (int) rnd(rc.n_seqs);
        if (e < 4 && pos[s] > 0) {
            note("rm" + std::to_string(s));
            remove(s);
            st.ev[EV_LEFT]++;
        } else if (e < 5 && pos[s] > 0) {
            note("keep" + std::to_string(s));
            for (llama_context * c : both) {
                llama_memory_seq_keep(llama_get_memory(c), s);
            }
            for (int q = 0; q < rc.n_seqs; ++q) {
                if (q != s) {
                    forget(q);
                }
            }
            st.ev[EV_KEPT]++;
        } else if (e < 10 && pos[s] > 0) {
            full.ok  = true;
            full.pos = pos[s];
            for (int i = 0; ok && i < 2; ++i) {
                full.data[i].resize(llama_state_seq_get_size(both[i], s));
                ok = llama_state_seq_get_data(both[i], full.data[i].data(), full.data[i].size(), s) == full.data[i].size();
            }
            note("save" + std::to_string(s));
        } else if (e < 15 && full.ok) {
            note("load" + std::to_string(t));
            for (int i = 0; ok && i < 2; ++i) {
                ok = llama_state_seq_set_data(both[i], full.data[i].data(), full.data[i].size(), t) == full.data[i].size();
            }
            forget(t);
            pos[t] = full.pos;
            st.ev[t == s ? EV_LOADED : EV_LOADED_OTHER]++;
        } else if (e < 20 && pos[s] > 0) {
            part[s].ok  = true;
            part[s].pos = pos[s];
            part_gen[s] = gen[s];
            for (int i = 0; ok && i < 2; ++i) {
                part[s].data[i].resize(llama_state_seq_get_size_ext(both[i], s, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                ok = llama_state_seq_get_data_ext(both[i], part[s].data[i].data(), part[s].data[i].size(), s, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == part[s].data[i].size();
            }
            note("ckpt" + std::to_string(s));
        } else if (e < 26 && part[s].ok && part_gen[s] == gen[s] && pos[s] >= part[s].pos) {
            note("restore" + std::to_string(s));
            for (int i = 0; ok && i < 2; ++i) {
                ok = llama_state_seq_set_data_ext(both[i], part[s].data[i].data(), part[s].data[i].size(), s, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == part[s].data[i].size() &&
                     llama_memory_seq_rm(llama_get_memory(both[i]), s, part[s].pos, -1);
            }
            pos[s]  = part[s].pos;
            last[s] = 0;
            st.ev[EV_PARTIAL]++;
        } else if (e < 30 && s != t && pos[s] > 0) {
            note("cp" + std::to_string(s) + ">" + std::to_string(t));
            remove(t);
            for (llama_context * c : both) {
                llama_memory_seq_cp(llama_get_memory(c), s, t, -1, -1);
            }
            pos[t]  = pos[s];
            last[t] = 0;
            last[s] = 0; // a shared cell cannot move back for one of them
            st.ev[EV_COPIED]++;
        } else if (e < 38 && last[s] > 0) {
            ok = back(s, 1 + rnd(last[s]), true);
        }
        if (!ok) {
            fprintf(stderr, "FAIL: scenario G: a call failed or the two contexts disagree:%s\n", trace.c_str());
            return false;
        }

        // the round: a common verify width for most, sometimes one of its own; a seq without a text may start one
        const uint32_t common_n = rc.ones && rnd(4) == 0 ? 1 : 2 + rnd(K);
        std::vector<uint32_t> n(rc.n_seqs, 0);
        std::vector<int>      order;
        std::string           widths = "[";
        for (int q = 0; q < rc.n_seqs; ++q) {
            if (pos[q] > 180) {
                remove(q);
                st.ev[EV_LEFT]++;
            }
            if (pos[q] == 0) {
                n[q] = rnd(2) ? 2 + rnd(17) : 0;
                st.ev[EV_ADDED] += n[q] > 0;
            } else if (rnd(4) != 0) {
                n[q] = rnd(8) == 0 ? 2 + rnd(3 * K) : common_n;
            }
            widths += std::to_string(n[q]) + (q + 1 < rc.n_seqs ? "," : "]");
            order.insert(order.begin() + rnd((uint32_t) order.size() + 1), q);
        }
        note(widths);
        std::vector<int32_t> cell_before(rc.n_seqs);
        for (int q = 0; q < rc.n_seqs; ++q) {
            cell_before[q] = mj->cells[q].tail;
        }
        llama_batch batch = llama_batch_init(512, 0, 1);
        llama_batch alone = llama_batch_init(512, 0, 1);
        std::vector<std::vector<float>> lg_alone(rc.n_seqs);
        for (int q : order) {
            common_batch_clear(alone);
            for (uint32_t i = 0; i < n[q]; ++i) {
                const llama_token tok = (llama_token) rnd((uint32_t) n_vocab);
                common_batch_add(batch, tok, pos[q] + (llama_pos) i, { q }, true);
                common_batch_add(alone, tok, pos[q] + (llama_pos) i, { q }, true);
            }
            ok = ok && (n[q] == 0 || llama_decode(ca.get(), alone) == 0);
            for (uint32_t i = 0; ok && i < n[q]; ++i) {
                const float * lg = llama_get_logits_ith(ca.get(), (int32_t) i);
                lg_alone[q].insert(lg_alone[q].end(), lg, lg + n_vocab);
            }
            pos[q] += (llama_pos) n[q];
            last[q] = n[q] > 0 ? n[q] : last[q];
        }
        double diff = 0.0;
        if (ok && batch.n_tokens > 0 && !trial_keeps_table(cj.get(), batch, what)) {
            diff = INFINITY;
        }
        ok = ok && (batch.n_tokens == 0 || llama_decode(cj.get(), batch) == 0);
        std::vector<uint32_t> seen(rc.n_seqs, 0);
        for (int32_t i = 0; ok && i < batch.n_tokens; ++i) {
            const int     q  = batch.seq_id[i][0];
            const float * lj = llama_get_logits_ith(cj.get(), i);
            const float * la = lg_alone[q].data() + (size_t) seen[q]++ * n_vocab;
            const double  d  = logits_diff(lj, la, n_vocab);
            if (d > tol && diff <= tol) {
                what = "logits of seq " + std::to_string(q);
            }
            diff = std::max(diff, d);
        }
        llama_batch_free(batch);
        llama_batch_free(alone);
        if (!ok) {
            fprintf(stderr, "FAIL: scenario G: a decode failed:%s\n", trace.c_str());
            return false;
        }
        for (int q = 0; q < rc.n_seqs; ++q) {
            if (cell_before[q] >= 0 && mj->cells[q].tail != cell_before[q]) {
                st.ev[n[q] == 0 ? EV_OTHER : n[q] < K ? EV_OWN_SHORT : n[q] == K ? EV_OWN_FULL : EV_OWN_LONG]++;
            }
        }
        // the tokens a drafter would lose: none, all or some
        for (int q = 0; ok && q < rc.n_seqs; ++q) {
            const uint32_t w = std::min(last[q], n[q]);
            const uint32_t r = w == 0 || w > K + 1 ? 0 : rnd(3) == 0 ? std::min(w, K) : rnd(w);
            ok = r == 0 || back(q, r, false);
        }
        for (int q = 0; ok && q < rc.n_seqs; ++q) {
            std::string  w;
            const double d = seq_diff(*mj, *ma, q, tol, w);
            if (d > tol && diff <= tol) {
                what = w + " of seq " + std::to_string(q);
            }
            diff = std::max(diff, d);
        }
        if (!ok) {
            fprintf(stderr, "FAIL: scenario G: a rollback was refused in one context only:%s\n", trace.c_str());
            return false;
        }
        if (diff > tol) {
            st.n_wrong++;
            st.min_wrong = std::min(st.min_wrong, diff);
            if (n_print++ < 2) {
                fprintf(stderr, "scenario G: %d seqs, unified %d, n_ubatch %u, seed %u, round %d: wrong %s (relative %.1e) after%s\n",
                        rc.n_seqs, rc.unified, rc.n_ubatch, seed, round, what.c_str(), diff, trace.c_str());
            }
            // both start again, so that every fault counts once
            for (llama_context * c : both) {
                llama_memory_clear(llama_get_memory(c), false);
            }
            for (int q = 0; q < rc.n_seqs; ++q) {
                forget(q);
            }
            full.ok = false;
            trace.clear();
        } else {
            st.max_right = std::max(st.max_right, diff);
        }
    }
    return true;
}

// scenario H: LLAMA_STATE_SEQ_FLAGS_BACK(n) saves the state of n tokens ago. The text goes on from it after other tokens; the
// other side has only read the text up to there
static bool run_back(const common_params & params, llama_model * model, int n_vocab) {
    const int n_text = 23;
    bool ok_all = true;
    for (const uint32_t n_pend : { 0u, 1u }) {
        for (uint32_t back = 1; back + n_pend <= K; ++back) {
            llama_context_ptr ctx[2] = { llama_context_ptr(make_ctx(params, model, 64, true)), llama_context_ptr(make_ctx(params, model, 64, true)) };
            if (!ctx[0] || !ctx[1]) {
                return false;
            }
            auto read = [&](llama_context * c, int s, uint32_t seed, int p0, int p1) {
                llama_batch batch = llama_batch_init(64, 0, 1);
                for (int p = p0; p < p1; ++p) {
                    common_batch_add(batch, (llama_token) (((seed + (uint32_t) p) * 2654435761u >> 9) % (uint32_t) n_vocab), p, { s }, true);
                }
                const bool ok = llama_decode(c, batch) == 0;
                llama_batch_free(batch);
                return ok;
            };
            const int n_keep = n_text - (int) (back + n_pend);
            llama_context * a = ctx[0].get();
            llama_context * b = ctx[1].get();
            bool ok = read(a, 0, 5, 0, 9) && read(b, 0, 5, 0, 9) && read(a, 1, 77, 0, n_text) && read(b, 1, 77, 0, n_keep) &&
                (n_pend == 0 || llama_memory_seq_rm(llama_get_memory(a), 1, n_text - (int) n_pend, -1));
            if (ok && llama_state_seq_back_max(a, 1) < (int32_t) back) {
                fprintf(stderr, "scenario H: %u back (%u pending): not kept, at most %d\n", back, n_pend, llama_state_seq_back_max(a, 1));
                ok_all = ok_all && llama_state_seq_back_max(a, -1) == 0; // a layout without it says so from the start
                continue;
            }
            const llama_state_seq_flags fl = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
            std::vector<uint8_t> data(ok ? llama_state_seq_get_size_ext(a, 1, fl | LLAMA_STATE_SEQ_FLAGS_BACK(back)) : 0);
            ok = ok && llama_state_seq_get_data_ext(a, data.data(), data.size(), 1, fl | LLAMA_STATE_SEQ_FLAGS_BACK(back)) == data.size() &&
                read(a, 1, 1234, n_text - (int) n_pend, n_text + 9) && llama_state_seq_set_data_ext(a, data.data(), data.size(), 1, fl) == data.size() &&
                llama_memory_seq_rm(llama_get_memory(a), 1, n_keep, -1);
            for (const int n : { 2, 9 }) {
                const int p0 = n_keep + (n == 2 ? 0 : 2);
                ok = ok && read(a, 1, 99, p0, p0 + n) && read(b, 1, 99, p0, p0 + n);
                std::string  what;
                // right after the restore the kept history is shorter on this side (fewer tokens can be taken back), so only the
                // logits are compared there; 7 tokens later all rows are
                double d = INFINITY;
                if (ok && n == 2) {
                    what = "logits";
                    d = logits_diff(llama_get_logits_ith(a, -1), llama_get_logits_ith(b, -1), (size_t) n_vocab);
                } else if (ok) {
                    d = seq_diff(*get_recr(a), *get_recr(b), 1, moved_tol(), what);
                }
                if (d > moved_tol()) {
                    ok_all = false;
                    fprintf(stderr, "FAIL: scenario H: %u back (%u pending), then %d tokens: %s%s, relative difference %.1e\n", back, n_pend, n, ok ? "wrong " : "a call failed", what.c_str(), d);
                }
            }
        }
    }
    fprintf(stderr, "scenario H: a state some tokens back: %s\n", ok_all ? "right" : "WRONG");
    return ok_all;
}

// scenario I: seqs 2, 1, 3 and 0 start in this order and decode short rounds, then seq 1 becomes a copy of seq 0 and shares its
// cell. One batch with seqs 2 and 3 and then seq 0 is two ubatches with one cache per seq (a ubatch takes the seqs in rising
// order): in the first one seq 3 moves next to seq 2, in the second one seq 0 leaves the shared cell for the one seq 3 had
static bool run_trial(const common_params & params, llama_model * model, int n_vocab) {
    llama_context_ptr ctx[2] = { llama_context_ptr(make_ctx(params, model, 64)), llama_context_ptr(make_ctx(params, model, 64)) }; // joint, alone
    if (!ctx[0] || !ctx[1]) {
        fprintf(stderr, "FAIL: scenario I did not run\n");
        return false;
    }
    std::vector<llama_pos> pos(N_SEQS, 0);
    double      d_worst = 0.0;
    std::string what;
    auto round = [&](const std::vector<int> & seqs, int n) {
        std::vector<std::vector<float>> lg[2];
        for (int side = 0; side < 2; ++side) {
            lg[side].resize(N_SEQS);
            llama_batch batch = llama_batch_init(64, 0, 1);
            bool ok = true;
            for (size_t k = 0; ok && k < seqs.size(); ++k) {
                for (int i = 0; i < n; ++i) {
                    const llama_pos p = pos[seqs[k]] + i;
                    common_batch_add(batch, (llama_token) ((((uint32_t) seqs[k]*977u + (uint32_t) p) * 2654435761u >> 9) % (uint32_t) n_vocab), p, { seqs[k] }, true);
                }
                if (side == 1 || k + 1 == seqs.size()) {
                    std::string w;
                    if (side == 0 && !trial_keeps_table(ctx[side].get(), batch, w)) {
                        what += " " + w;
                        d_worst = INFINITY;
                    }
                    ok = llama_decode(ctx[side].get(), batch) == 0;
                    for (int32_t i = 0; ok && i < batch.n_tokens; ++i) {
                        const float * l = llama_get_logits_ith(ctx[side].get(), i);
                        std::vector<float> & o = lg[side][batch.seq_id[i][0]];
                        o.insert(o.end(), l, l + n_vocab);
                    }
                    common_batch_clear(batch);
                }
            }
            llama_batch_free(batch);
            if (!ok) {
                return false;
            }
        }
        for (const int s : seqs) {
            pos[s] += n;
            std::string  w;
            const double d = std::max(seq_diff(*get_recr(ctx[0].get()), *get_recr(ctx[1].get()), s, moved_tol(), w),
                                      logits_diff(lg[0][s].data(), lg[1][s].data(), lg[1][s].size()));
            if (d > moved_tol()) {
                what += " " + (w.empty() ? std::string("logits") : w) + " of seq " + std::to_string(s);
            }
            d_worst = std::max(d_worst, d);
        }
        return true;
    };
    bool ran = true;
    for (const int n : { (int) K + 1, 2 }) { // the short round leaves the newest state in another plane of the ring
        for (const int s : { 2, 1, 3, 0 }) {
            ran = ran && round({ s }, n);
        }
    }
    for (auto & c : ctx) {
        ran = ran && llama_memory_seq_rm(llama_get_memory(c.get()), 1, -1, -1);
        llama_memory_seq_cp(llama_get_memory(c.get()), 0, 1, -1, -1);
    }
    pos[1] = pos[0];
    ran = ran && round({ 2, 3, 0 }, 2) && round({ 0, 1, 2, 3 }, 2);
    const bool ok = ran && d_worst <= moved_tol();
    fprintf(stderr, "%sscenario I: a copied seq in the cell another one leaves in the same batch: %s, largest relative difference %.1e%s%s\n",
            ok ? "" : "FAIL: ", ran ? "ran" : "a call failed", d_worst, what.empty() ? "" : "; wrong:", what.c_str());
    return ok;
}

// scenarios E to I
static bool run_cells(const common_params & params, llama_model * model, int n_vocab) {
    // E, F: cells that move
    bool cells_ok = run_trial(params, model, n_vocab);
    cells_ok = run_back(params, model, n_vocab) && cells_ok;
    for (const between_case & bc : between_cases) {
        if (test_copies()) {
            break;
        }
        between_run joint { llama_context_ptr(make_ctx(params, model, 64, true)), n_vocab, false };
        between_run alone { llama_context_ptr(make_ctx(params, model, 64, true)), n_vocab, true  };
        if (bc.n_later > 0 && bc.n_tokens < K && joint.ctx &&
                llama_memory_recurrent::replay_static_width(bc.n_tokens, K, get_recr(joint.ctx.get())->gdn_replay_one)) {
            // LLAMA_GDN_REPLAY_SHORT=1, LLAMA_GDN_REPLAY_ONE=1: such a round moves the checkpoint, so nothing before it can be taken back
            fprintf(stderr, "scenario %s: no such rollback behind a short static round\n", bc.name);
            continue;
        }
        std::vector<uint32_t> last;
        if (!joint.ctx || !alone.ctx || !joint.prepare(bc, last) || !alone.prepare(bc, last)) {
            fprintf(stderr, "FAIL: scenario %s did not run\n", bc.name);
            return false;
        }
        double d_rows = 0.0;
        double d_lgts = 0.0;
        std::string what;
        for (int s = 0; s < N_SEQS; ++s) {
            std::string  w;
            const double d = seq_diff(*get_recr(joint.ctx.get()), *get_recr(alone.ctx.get()), s, moved_tol(), w);
            if (d > moved_tol()) {
                what += " " + w + " of seq " + std::to_string(s);
            }
            d_rows = std::max(d_rows, d);
        }
        if (!joint.round(last) || !alone.round(last)) {
            fprintf(stderr, "FAIL: scenario %s did not run\n", bc.name);
            return false;
        }
        for (int s = 0; s < N_SEQS; ++s) {
            d_lgts = std::max(d_lgts, logits_diff(joint.out[s].data(), alone.out[s].data(), alone.out[s].size()));
        }
        const bool ok = d_rows <= moved_tol() && d_lgts <= moved_tol();
        fprintf(stderr, "%sscenario %s: joint against one decode per seq: largest relative difference of a row %.1e, of the next logits %.1e%s%s\n",
                ok ? "" : "FAIL: ", bc.name, d_rows, d_lgts, what.empty() ? "" : "; wrong:", what.c_str());
        cells_ok = cells_ok && ok;
    }

    // G: random rounds
    {
        const char * rounds_env = getenv("LLAMA_TEST_LANES_ROUNDS");
        const char * seed_env   = getenv("LLAMA_TEST_LANES_SEED");
        const int      n_rounds = rounds_env ? atoi(rounds_env) : 60;
        const uint32_t seed     = seed_env ? (uint32_t) atoi(seed_env) : 1;
        random_stats all;
        for (size_t i = 0; i < sizeof(random_cases) / sizeof(random_cases[0]); ++i) {
            random_stats st;
            if (!run_random(params, model, n_vocab, random_cases[i], seed + (uint32_t) i, n_rounds, st)) {
                fprintf(stderr, "FAIL: scenario G (configuration %zu) did not run\n", i);
                return false;
            }
            fprintf(stderr, "scenario G: %d seqs, unified %d, n_ubatch %u, 1-token rounds %d: %llu of %llu rounds wrong%s, largest relative difference of the others %.1e\n",
                    random_cases[i].n_seqs, random_cases[i].unified, random_cases[i].n_ubatch, random_cases[i].ones,
                    (unsigned long long) st.n_wrong, (unsigned long long) st.n_rounds,
                    st.n_wrong > 0 ? string_format(" (by %.1e or more)", st.min_wrong).c_str() : "", st.max_right);
            all.n_rounds += st.n_rounds;
            all.n_wrong  += st.n_wrong;
            for (int e = 0; e < EV_COUNT; ++e) {
                all.ev[e] += st.ev[e];
            }
        }
        fprintf(stderr, "scenario G events:");
        for (int e = 0; e < EV_COUNT; ++e) {
            fprintf(stderr, " %s %llu%s", random_event_names[e], (unsigned long long) all.ev[e], e + 1 < EV_COUNT ? "," : "\n");
        }
        if (all.n_wrong > 0) {
            fprintf(stderr, "FAIL: scenario G: %llu of %llu random rounds wrong\n", (unsigned long long) all.n_wrong, (unsigned long long) all.n_rounds);
            cells_ok = false;
        }
    }
    return cells_ok;
}

// the child: runs all scenarios and writes [n_joint, n_bystand, n_floats, floats...] to path
static int run_child(const common_params & params, llama_model * model, const char * path) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> out;
    uint64_t n_joint   = 0;
    uint64_t n_bystand = 0;
    uint32_t rng = 1234;

    // A: verify rounds
    {
        llama_context_ptr ctx(make_ctx(params, model, 64));
        if (!ctx) {
            return 1;
        }
        std::vector<llama_pos> pos(N_SEQS, 0);
        bool ok = decode_round(ctx.get(), pos, { 12, 15, 18, 21 }, rng, n_vocab, out);
        for (int round = 0; ok && round < 8; ++round) {
            const uint32_t n = round % 2 == 0 ? K + 1 : K; // n > K (fold) and n == K
            ok = decode_round(ctx.get(), pos, { n, n, n, n }, rng, n_vocab, out);
            for (int s = 0; ok && s < N_SEQS; ++s) {
                ok = rollback(ctx.get(), pos, s, (uint32_t) (round * 3 + s) % std::min(n, K));
            }
            if (ok && round == 3) {
                // seq 2 goes through a state blob: restored with s_stale set
                std::vector<uint8_t> blob(llama_state_seq_get_size(ctx.get(), 2));
                const size_t got = llama_state_seq_get_data(ctx.get(), blob.data(), blob.size(), 2);
                ok = got > 0 && llama_memory_seq_rm(llama_get_memory(ctx.get()), 2, -1, -1) &&
                     llama_state_seq_set_data(ctx.get(), blob.data(), got, 2) == got;
            }
        }
        if (!ok) {
            fprintf(stderr, "scenario A failed\n");
            return 1;
        }
        llama_memory_recurrent * recr = get_recr(ctx.get());
        if (recr == nullptr || !recr->gdn_replay) {
            fprintf(stderr, "model has no gdn_replay recurrent memory\n");
            return 2;
        }
        n_joint = recr->lstats.n_joint;
    }

    // C: subset rounds around an idle seq 1 (unified KV splits non-sequentially, so {0, 2, 3} can share a ubatch)
    for (bool unified : { false, true }) {
        for (uint32_t r1 : { 0u, 2u }) {
            llama_context_ptr ctx(make_ctx(params, model, 64, unified));
            if (!ctx) {
                return 1;
            }
            // unified, r1 > 0: the joint {0, 2, 3} pass must not span seq 1 while its replay is pending (bystander cut)
            std::vector<float> & o = out;
            std::vector<llama_pos> pos(N_SEQS, 0);
            bool ok = decode_round(ctx.get(), pos, { 12, 15, 18, 21 }, rng, n_vocab, o);
            ok = ok && decode_round(ctx.get(), pos, { K + 1, K + 1, K + 1, K + 1 }, rng, n_vocab, o);
            for (int s = 0; ok && s < N_SEQS; ++s) {
                ok = rollback(ctx.get(), pos, s, s == 1 ? r1 : (uint32_t) (s + 1) % K);
            }
            for (int round = 0; ok && round < 4; ++round) {
                const uint32_t n = round % 2 == 0 ? K + 1 : K;
                ok = decode_round(ctx.get(), pos, { n, 0, n, n }, rng, n_vocab, o);
                for (int s : { 0, 2, 3 }) {
                    ok = ok && rollback(ctx.get(), pos, s, (uint32_t) (round + s) % std::min(n, K));
                }
            }
            ok = ok && decode_round(ctx.get(), pos, { 0, K + 1, 0, 0 }, rng, n_vocab, o);
            ok = ok && decode_round(ctx.get(), pos, { K + 1, K + 1, K + 1, K + 1 }, rng, n_vocab, o);
            if (!ok) {
                fprintf(stderr, "scenario C (unified %d, seq 1 rollback %u) failed\n", unified, r1);
                return 1;
            }
            llama_memory_recurrent * recr = get_recr(ctx.get());
            n_joint   += recr ? recr->lstats.n_joint   : 0;
            n_bystand += recr ? recr->lstats.n_bystand : 0;
        }
    }

    // D: short rounds with mixed rollbacks (static under LLAMA_GDN_REPLAY_SHORT=1, joined unless SHORT_JOIN=0)
    for (bool unified : { false, true }) {
        llama_context_ptr ctx(make_ctx(params, model, 64, unified));
        if (!ctx) {
            return 1;
        }
        std::vector<llama_pos> pos(N_SEQS, 0);
        bool ok = decode_round(ctx.get(), pos, { 12, 15, 18, 21 }, rng, n_vocab, out);
        // widths per round (0 = idle); rollback of seq s after round i: rb[i][s] (<= its width)
        const std::vector<std::vector<uint32_t>> widths = {
            { K, K, K, K }, { 2, 2, 2, 2 }, { 3, 3, 3, 3 }, { K, K, K, K }, { 3, 3, 3, 3 }, { 2, 2, 2, 2 },
            { 3, 0, 3, 3 }, { 2, 0, 2, 2 }, { 3, 3, 2, 2 }, { 1, 3, 3, 3 }, { K, K, K, K }, { 2, 2, 2, 2 },
        };
        const std::vector<std::vector<uint32_t>> rb = {
            { K, 0, 1, 2 }, { 2, 0, 1, 0 }, { 0, 3, 1, 2 }, { 0, K, 3, K }, { 3, 1, 0, 2 }, { 1, 2, 0, 2 },
            { 2, 0, 0, 3 }, { 1, 0, 2, 0 }, { 3, 1, 2, 0 }, { 0, 3, 2, 1 }, { K, 1, 0, 2 }, { 0, 0, 0, 0 },
        };
        for (size_t i = 0; ok && i < widths.size(); ++i) {
            ok = decode_round(ctx.get(), pos, widths[i], rng, n_vocab, out);
            for (int s = 0; ok && s < N_SEQS; ++s) {
                // seq 1 keeps the rollback of round 5 pending through its idle rounds 6, 7
                ok = widths[i][s] == 0 || rollback(ctx.get(), pos, s, std::min(rb[i][s], widths[i][s]));
            }
        }
        ok = ok && decode_round(ctx.get(), pos, { K + 1, K + 1, K + 1, K + 1 }, rng, n_vocab, out);
        if (!ok) {
            fprintf(stderr, "scenario D (unified %d) failed\n", unified);
            return 1;
        }
        llama_memory_recurrent * recr = get_recr(ctx.get());
        n_joint   += recr ? recr->lstats.n_joint   : 0;
        n_bystand += recr ? recr->lstats.n_bystand : 0;
    }

    // E, F, G: cells that move
    if (!run_cells(params, model, n_vocab)) {
        return 1;
    }

    // B: two long prompts with different pending replays, n_ubatch 6 (width 3 < K) and 10 (width 5)
    for (uint32_t n_ubatch : { 6u, 10u }) {
        llama_context_ptr ctx(make_ctx(params, model, n_ubatch));
        if (!ctx) {
            return 1;
        }
        std::vector<llama_pos> pos(N_SEQS, 0);
        bool ok = decode_round(ctx.get(), pos, { K + 1, K + 1 }, rng, n_vocab, out);
        ok = ok && rollback(ctx.get(), pos, 0, 1) && rollback(ctx.get(), pos, 1, 3);
        ok = ok && decode_round(ctx.get(), pos, { 20, 20 }, rng, n_vocab, out);
        ok = ok && decode_round(ctx.get(), pos, { 7, 9 }, rng, n_vocab, out);
        if (!ok) {
            fprintf(stderr, "scenario B (n_ubatch %u) failed\n", n_ubatch);
            return 1;
        }
    }

    FILE * f = fopen(path, "wb");
    if (!f) {
        return 1;
    }
    const uint64_t n_floats = out.size();
    fwrite(&n_joint, sizeof(n_joint), 1, f);
    fwrite(&n_bystand, sizeof(n_bystand), 1, f);
    fwrite(&n_floats, sizeof(n_floats), 1, f);
    fwrite(out.data(), sizeof(float), out.size(), f);
    fclose(f);
    return 0;
}

#ifndef _WIN32
static bool spawn(char ** argv, const char * lanes, const std::string & path, const char * join = nullptr, const char * move = nullptr) {
    const pid_t pid = fork();
    if (pid == 0) {
        setenv("LLAMA_GDN_REPLAY_LANES", lanes, 1);
        if (join != nullptr) {
            setenv("LLAMA_GDN_REPLAY_SHORT_JOIN", join, 1);
        }
        if (move != nullptr) {
            setenv("LLAMA_GDN_REPLAY_MOVE", move, 1);
        }
        setenv("LLAMA_TEST_LANES_DUMP", path.c_str(), 1);
        execv("/proc/self/exe", argv);
        _exit(127);
    }
    int status = 0;
    return pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static bool load(const std::string & path, uint64_t & n_joint, uint64_t & n_bystand, std::vector<float> & out) {
    FILE * f = fopen(path.c_str(), "rb");
    uint64_t n = 0;
    bool ok = f && fread(&n_joint, sizeof(n_joint), 1, f) == 1 && fread(&n_bystand, sizeof(n_bystand), 1, f) == 1 &&
              fread(&n, sizeof(n), 1, f) == 1;
    if (ok) {
        out.resize(n);
        ok = fread(out.data(), sizeof(float), n, f) == n;
    }
    if (f) {
        fclose(f);
    }
    return ok;
}
#endif

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    const char * dump = getenv("LLAMA_TEST_LANES_DUMP");
    const bool   only_cells = getenv("LLAMA_TEST_LANES_RANDOM") != nullptr;
    if (dump == nullptr && !only_cells) {
#ifdef _WIN32
        fprintf(stderr, "skipped on Windows\n");
        return 0;
#else
        const std::string base = std::string("test-gdn-replay-lanes.") + std::to_string(getpid());
        const std::string p_off = base + ".off";
        const std::string p_on  = base + ".on";
        const std::string p_spl = base + ".split";
        const std::string p_grd = base + ".guard"; // lanes on, LLAMA_GDN_REPLAY_MOVE=0: no ubatch spans the cell of another seq
        setenv("LLAMA_GDN_REPLAY_ONE", "0", 1); // the runs with one state per sequence come last
        const char *      sh    = getenv("LLAMA_GDN_REPLAY_SHORT");
        const bool        short_on = sh != nullptr && strcmp(sh, "1") == 0;
        // with SHORT=1: lanes on runs joined (SHORT_JOIN=1) and split (SHORT_JOIN=0); without it the env is left alone
        if (!spawn(argv, "0", p_off) || !spawn(argv, "1", p_on, short_on ? "1" : nullptr) ||
                !spawn(argv, "1", p_grd, short_on ? "1" : nullptr, "0") ||
                (short_on && !spawn(argv, "1", p_spl, "0"))) {
            fprintf(stderr, "FAIL: a child run failed\n");
            return 1;
        }
        uint64_t j_off = 0;
        uint64_t j_on  = 0;
        uint64_t b_off = 0;
        uint64_t b_on  = 0;
        std::vector<float> off;
        std::vector<float> on;
        uint64_t j_spl = 0;
        uint64_t b_spl = 0;
        std::vector<float> spl;
        uint64_t j_grd = 0;
        uint64_t b_grd = 0;
        std::vector<float> grd;
        const bool ok_load = load(p_off, j_off, b_off, off) && load(p_on, j_on, b_on, on) && load(p_grd, j_grd, b_grd, grd) &&
                             (!short_on || load(p_spl, j_spl, b_spl, spl));
        remove(p_off.c_str());
        remove(p_on.c_str());
        remove(p_spl.c_str());
        remove(p_grd.c_str());
        if (!ok_load || off.size() != on.size() || grd.size() != off.size() || off.empty() || (short_on && spl.size() != off.size())) {
            fprintf(stderr, "FAIL: dumps missing or of different size\n");
            return 1;
        }
        struct diff_stats {
            double max_diff = 0.0;
            double max_abs  = 0.0;
            size_t n_diff   = 0;
        };
        auto compare = [](const std::vector<float> & a, const std::vector<float> & b) {
            diff_stats r;
            for (size_t i = 0; i < a.size(); ++i) {
                const double d = fabs((double) a[i] - (double) b[i]);
                r.max_diff = std::max(r.max_diff, std::isfinite(d) ? d : INFINITY);
                r.max_abs  = std::max(r.max_abs, fabs((double) a[i]));
                r.n_diff  += a[i] != b[i];
            }
            return r;
        };
        const diff_stats d = compare(off, on);
        printf("logits: %zu values, %zu differ, max diff %.3e (max |logit| %.3e); joint ubatches: off %llu, on %llu; "
               "bystander cuts: off %llu, on %llu\n",
                off.size(), d.n_diff, d.max_diff, d.max_abs, (unsigned long long) j_off, (unsigned long long) j_on,
                (unsigned long long) b_off, (unsigned long long) b_on);
        // CPU computes each row on its own, so joint and split must be bit-equal there. The generated model's logits
        // are small (a wrong lane mask moved them by ~3e-6), so a backend with other fp order needs a tight
        // LLAMA_TEST_LANES_TOL (absolute)
        const char *  tol_env = getenv("LLAMA_TEST_LANES_TOL");
        const double  tol     = tol_env ? atof(tol_env) : 0.0;
        // scenario C (unified, seq 1 idle) must hit the bystander cut with LLAMA_GDN_REPLAY_MOVE=0, and only then
        const diff_stats dg = compare(off, grd);
        printf("LLAMA_GDN_REPLAY_MOVE=0: %zu differ, max diff %.3e; joint ubatches %llu, bystander cuts %llu\n",
                dg.n_diff, dg.max_diff, (unsigned long long) j_grd, (unsigned long long) b_grd);
        bool ok = j_off == 0 && j_on > 0 && b_off == 0 && b_on == 0 && d.max_diff <= tol && dg.max_diff <= tol && b_grd > 0 && j_grd <= j_on;
        if (short_on) {
            // short join: same logits as the split runs, and the short rounds of D (and C) add joint ubatches
            const diff_stats ds = compare(off, spl);
            const diff_stats dj = compare(spl, on);
            printf("short (SHORT=1): split vs off %zu differ, max diff %.3e; joined vs split %zu differ, max diff %.3e; "
                   "joint ubatches: split %llu, joined %llu; bystander cuts: split %llu\n",
                    ds.n_diff, ds.max_diff, dj.n_diff, dj.max_diff, (unsigned long long) j_spl, (unsigned long long) j_on,
                    (unsigned long long) b_spl);
            ok = ok && j_spl > 0 && j_on > j_spl && b_spl == 0 && ds.max_diff <= tol && dj.max_diff <= tol;
        }
        for (const char * lanes : { "0", "1" }) {
            const std::string p_one = base + ".one";
            uint64_t j_one = 0;
            uint64_t b_one = 0;
            std::vector<float> one;
            setenv("LLAMA_GDN_REPLAY_ONE", "1", 1);
            const bool ran = spawn(argv, lanes, p_one) && load(p_one, j_one, b_one, one) && one.size() == off.size();
            setenv("LLAMA_GDN_REPLAY_ONE", "0", 1);
            remove(p_one.c_str());
            const diff_stats d1 = ran ? compare(lanes[0] == '0' ? off : on, one) : diff_stats();
            printf("one state per sequence, lanes %s: %s, %zu differ, max diff %.3e; joint ubatches %llu\n", lanes, ran ? "ran" : "FAIL: did not run",
                    d1.n_diff, d1.max_diff, (unsigned long long) j_one);
            // one state joins the short rounds too, so with lanes only SHORT=1 gives the same ubatches to compare with
            ok = ok && ran && ((lanes[0] == '1' && !short_on) || d1.max_diff <= tol);
        }
        printf("%s\n", ok ? "OK" : "FAIL");
        return ok ? 0 : 1;
#endif
    }

    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    ggml_backend_load_all();
    common_init_result_ptr llama_init = common_init_from_params(params);
    llama_model * model = llama_init->model();
    if (model == nullptr) {
        fprintf(stderr, "failed to load the model\n");
        return 1;
    }
    if (only_cells) {
        on_card = params.n_gpu_layers != 0 && llama_model_n_devices(model) > 0;
        const bool ok = run_cells(params, model, llama_vocab_n_tokens(llama_model_get_vocab(model)));
        printf("%s\n", ok ? "OK" : "FAIL");
        return ok ? 0 : 1;
    }
    return run_child(params, model, dump);
}
