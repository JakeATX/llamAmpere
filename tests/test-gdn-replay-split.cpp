// [TAG_GDN_REPLAY_SPLIT] gdn_replay builds one replay subtree per ubatch, so the ubatch split must never put
// sequences with different (replay_len, ckpt_span, s_stale) into one ubatch. No model: this drives
// llama_batch_allocr::split_equal with llama_memory_recurrent::replay_split the way init_batch does and checks
//   - lanes that agree still share a ubatch (no throughput lost when nothing differs),
//   - lanes that disagree are split, including after earlier ubatches of the same batch changed them,
//   - every token is used and each seq's trailing n_keep_tail tokens stay in one ubatch,
//   - with the constraint off (fn() == nullptr) the split is the old one.
// [TAG_GDN_REPLAY_LANES] with lanes on, seqs that differ share a ubatch only at >= n_rs_seq tokens per seq (B1), or, with
// LLAMA_GDN_REPLAY_SHORT=1 (and LLAMA_GDN_REPLAY_SHORT_JOIN not 0), at any short static width >= 2.
// With cells: no ubatch spans the cell of a seq outside it, whatever is pending (find_slot would move that cell, and only its
// newest conv snapshot moves along).
// Run it with SHORT unset, SHORT=1 and SHORT=1 SHORT_JOIN=0: the expectations follow replay_short_join().
#include "../src/llama-batch.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/llama-vocab.h"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

struct lane {
    uint32_t n_tokens;
    uint32_t replay_len;
    uint32_t ckpt_span;
    uint8_t  s_stale;
};

struct split_result {
    std::vector<std::vector<llama_seq_id>> seqs; // per ubatch, its seqs
    uint32_t n_used   = 0;
    uint32_t n_tokens = 0;
    uint32_t n_mixed  = 0; // ubatches whose lanes differ (lanes on)
    uint64_t n_bystand = 0; // bystander cuts (lanes on, with cells)
};

// runs the init_batch loop; fails the process on any broken invariant
// cells: optional cell of each seq (a seq with 0 tokens is a bystander outside the batch); turns on the bystander guard
//   (a full permutation: every seq has a cell of its own)
static split_result run_split(const std::vector<lane> & lanes, uint32_t n_ubatch, uint32_t n_rs_seq, bool constrain, bool lanes_on = false,
        const std::vector<int32_t> & cells = {}) {
    const uint32_t n_seq = lanes.size();

    int32_t n_tokens = 0;
    for (const lane & l : lanes) {
        n_tokens += l.n_tokens;
    }

    // 1-wide embeddings, no memory, no token ids (n_vocab 0), n_seq seqs, one position per entry
    llama_batch_ext batch(n_tokens, 1, 1, (llama_seq_id) n_seq, nullptr, 0, 1);

    // token order: all of seq 0, then seq 1, ... (the server fills batches slot by slot)
    const float embd = 0.0f;
    for (uint32_t s = 0; s < n_seq; ++s) {
        for (uint32_t t = 0; t < lanes[s].n_tokens; ++t) {
            const llama_pos pos = 100 + t;
            const int32_t idx = batch.add_token(s);
            GGML_ASSERT(idx >= 0);
            GGML_ASSERT(batch.set_token_embd(idx, { &embd, 1, 1 }));
            GGML_ASSERT(batch.set_token_pos(idx, &pos));
            GGML_ASSERT(batch.set_output(idx, true));
        }
    }

    llama_vocab vocab;
    llama_batch_allocr balloc(1);
    GGML_ASSERT(balloc.init(batch, vocab, false));

    llama_memory_recurrent::replay_split rs;
    rs.active   = constrain;
    rs.lanes    = constrain && lanes_on;
    rs.n_rs_seq = n_rs_seq;
    for (const lane & l : lanes) {
        rs.replay_len.push_back(l.replay_len);
        rs.ckpt_span.push_back(l.ckpt_span);
        rs.s_stale.push_back(l.s_stale);
    }
    if (!constrain) {
        GGML_ASSERT(rs.fn() == nullptr);
    }
    if (!rs.lanes) {
        GGML_ASSERT(rs.strict_fn() == nullptr && rs.n_mixed_min() == 0);
    }
    rs.count_tokens(balloc.get_batch());
    llama_memory_recurrent::lanes_stats stats;
    rs.stats = &stats;
    if (!cells.empty()) {
        rs.tail = cells;
        rs.has_cell.assign(cells.size(), 1);
        rs.owner.assign(cells.size(), -1);
        for (size_t q = 0; q < cells.size(); ++q) {
            rs.owner[cells[q]] = (int32_t) q;
        }
    }

    const uint32_t n_keep_tail = n_rs_seq > 0 ? n_rs_seq + 1 : 0;

    split_result res;
    res.n_tokens = n_tokens;
    std::map<llama_seq_id, uint32_t> seen;      // tokens of each seq emitted so far
    std::map<llama_seq_id, size_t>   last_ub;   // ubatch holding each seq's last token
    std::map<std::pair<size_t, llama_seq_id>, uint32_t> per_ub;

    balloc.split_reset();
    while (true) {
        llama_ubatch ub = balloc.split_equal(n_ubatch, true, n_keep_tail, rs.fn(), rs.strict_fn(), rs.n_mixed_min(),
                cells.empty() || !constrain ? nullptr : rs.set_fn());
        if (ub.n_tokens == 0) {
            break;
        }
        GGML_ASSERT(ub.n_tokens <= n_ubatch);

        std::vector<llama_seq_id> ids(ub.seq_id_unq, ub.seq_id_unq + ub.n_seqs_unq);
        if (constrain) {
            // the values the graph would see for this ubatch agree across its lanes
            // with lanes: or the ubatch is at least n_rs_seq wide (the static verify graph)
            bool mixed = false;
            for (llama_seq_id s : ids) {
                GGML_ASSERT(rs.compat(ids[0], s));
                mixed |= !rs.strict(ids[0], s);
            }
            GGML_ASSERT(!mixed || (rs.lanes && llama_memory_recurrent::replay_join_width(ub.n_seq_tokens, n_rs_seq)));
            GGML_ASSERT(!mixed || ub.n_seq_tokens >= n_rs_seq || llama_memory_recurrent::replay_short_join());
            // no ubatch spans the cell of a seq outside it (checked on the cells here, not with set_ok)
            if (!cells.empty()) {
                int32_t cmin = rs.tail[ids[0]];
                int32_t cmax = cmin;
                for (llama_seq_id s : ids) {
                    cmin = std::min(cmin, rs.tail[s]);
                    cmax = std::max(cmax, rs.tail[s]);
                }
                for (llama_seq_id q = 0; q < (llama_seq_id) cells.size(); ++q) {
                    GGML_ASSERT(std::find(ids.begin(), ids.end(), q) != ids.end() || rs.tail[q] < cmin || rs.tail[q] > cmax);
                }
            }
            res.n_mixed += mixed;
        }
        const size_t k = res.seqs.size();
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            const llama_seq_id s = ub.seq_id[i][0];
            seen[s]++;
            per_ub[std::make_pair(k, s)]++;
            if (seen[s] == lanes[s].n_tokens) {
                last_ub[s] = k;
            }
        }
        rs.advance(ub, balloc.get_split_cut());
        res.seqs.push_back(ids);
    }
    res.n_used = balloc.get_n_used();

    GGML_ASSERT(res.n_used == res.n_tokens);
    for (uint32_t s = 0; s < n_seq; ++s) {
        GGML_ASSERT(seen[s] == lanes[s].n_tokens);
        if (n_keep_tail > 0) {
            // the trailing n_keep_tail tokens (or the whole seq) share the last ubatch
            const uint32_t n_tail = per_ub[std::make_pair(last_ub[s], (llama_seq_id) s)];
            GGML_ASSERT(n_tail >= std::min(lanes[s].n_tokens, n_keep_tail));
        }
    }
    if (constrain) {
        // every lane left the batch consumed
        for (uint32_t s = 0; s < n_seq; ++s) {
            GGML_ASSERT(lanes[s].n_tokens == 0 || (rs.replay_len[s] == 0 && rs.s_stale[s] == 0));
        }
    }
    res.n_bystand = stats.n_bystand;
    return res;
}

int main() {
    const uint32_t n_rs_seq = 3; // MTP depth 3-4 verify: K = 4 snapshot groups
    const bool     join     = llama_memory_recurrent::replay_short_join();
    printf("short join: %s\n", join ? "on" : "off");

    // two verify lanes of 4 tokens that agree: one ubatch with both
    {
        auto r = run_split({ { 4, 2, 3, 0 }, { 4, 2, 3, 0 } }, 512, n_rs_seq, true);
        GGML_ASSERT(r.seqs.size() == 1 && r.seqs[0].size() == 2);
        printf("agree: 1 ubatch, 2 seqs\n");
    }
    // different accept lengths (replay_len 1 vs 2): one ubatch each
    {
        auto r = run_split({ { 4, 1, 3, 0 }, { 4, 2, 3, 0 } }, 512, n_rs_seq, true);
        GGML_ASSERT(r.seqs.size() == 2 && r.seqs[0].size() == 1 && r.seqs[1].size() == 1);
        printf("replay_len differs: 2 ubatches\n");
    }
    // same replay, different checkpoint span; and stale only
    {
        auto r = run_split({ { 4, 1, 2, 0 }, { 4, 1, 3, 0 } }, 512, n_rs_seq, true);
        GGML_ASSERT(r.seqs.size() == 2);
        r = run_split({ { 4, 0, 3, 1 }, { 4, 0, 3, 0 } }, 512, n_rs_seq, true);
        GGML_ASSERT(r.seqs.size() == 2);
        printf("span / stale differ: 2 ubatches each\n");
    }
    // constraint off: the old split (both lanes in one ubatch whatever they hold)
    {
        auto r = run_split({ { 4, 1, 3, 0 }, { 4, 2, 3, 0 } }, 512, n_rs_seq, false);
        GGML_ASSERT(r.seqs.size() == 1 && r.seqs[0].size() == 2);
        printf("constraint off: 1 ubatch\n");
    }
    // A, B, A: the sequential split cannot skip seq 1, and seq 2 must not join seq 0
    {
        auto r = run_split({ { 4, 1, 3, 0 }, { 4, 2, 3, 0 }, { 4, 1, 3, 0 } }, 512, n_rs_seq, true);
        GGML_ASSERT(r.seqs.size() == 3);
        printf("A,B,A: 3 ubatches\n");
    }
    // lanes that agree at the start and drift apart inside the batch: seq 0 runs a ubatch alone (seq 1 is
    // deferred by the tail rule), after which the two no longer agree
    {
        auto r = run_split({ { 20, 1, 3, 0 }, { 5, 1, 3, 0 } }, 8, n_rs_seq, true);
        printf("drift: %zu ubatches:", r.seqs.size());
        for (const auto & u : r.seqs) {
            printf(" {");
            for (llama_seq_id s : u) {
                printf(" %d", s);
            }
            printf(" }");
        }
        printf("\n");
    }

    // [TAG_GDN_REPLAY_LANES] lanes on: 4 verify lanes of n_rs_seq + 1 tokens with 4 different replays share one ubatch
    {
        const std::vector<lane> four = { { 4, 0, 3, 0 }, { 4, 1, 3, 0 }, { 4, 3, 3, 0 }, { 4, 0, 3, 1 } };
        auto r = run_split(four, 512, n_rs_seq, true, true);
        GGML_ASSERT(r.seqs.size() == 1 && r.seqs[0].size() == 4 && r.n_mixed == 1);
        auto r0 = run_split(four, 512, n_rs_seq, true, false);
        GGML_ASSERT(r0.seqs.size() == 4);
        // n == n_rs_seq (drafter one short) is still static width
        r = run_split({ { 3, 1, 3, 0 }, { 3, 2, 3, 0 } }, 512, n_rs_seq, true, true);
        GGML_ASSERT(r.seqs.size() == 1 && r.seqs[0].size() == 2);
        // a short round (n < n_rs_seq): strict without short join, one mixed ubatch with it
        r = run_split({ { 2, 1, 3, 0 }, { 2, 2, 3, 0 } }, 512, n_rs_seq, true, true);
        GGML_ASSERT(join ? r.seqs.size() == 1 && r.n_mixed == 1 : r.seqs.size() == 2);
        // agreeing short lanes still share
        r = run_split({ { 2, 1, 3, 0 }, { 2, 1, 3, 0 } }, 512, n_rs_seq, true, true);
        GGML_ASSERT(r.seqs.size() == 1);
        // width 1 is never static: strict either way
        r = run_split({ { 1, 1, 3, 0 }, { 1, 2, 3, 0 } }, 512, n_rs_seq, true, true);
        GGML_ASSERT(r.seqs.size() == 2 && r.n_mixed == 0);
        printf("lanes: 4 different replays in 1 ubatch, short rounds %s\n", join ? "joined" : "strict");
    }
    // short join, mixed r at n = 2..4 (n_rs_seq 3: 2 is short, 3 and 4 static): 4 lanes, every r in 0..3 and stale
    {
        for (uint32_t n = 2; n <= 4; ++n) {
            const std::vector<lane> four = { { n, 0, 3, 0 }, { n, 3, 3, 0 }, { n, 1, 3, 0 }, { n, 0, 3, 1 } };
            auto r = run_split(four, 512, n_rs_seq, true, true);
            const bool want_join = n >= n_rs_seq || join;
            GGML_ASSERT(want_join ? r.seqs.size() == 1 && r.seqs[0].size() == 4 && r.n_mixed == 1 : r.seqs.size() == 4);
            // lanes off: one ubatch per lane whatever the width
            GGML_ASSERT(run_split(four, 512, n_rs_seq, true, false).seqs.size() == 4);
        }
        // uneven widths in one batch: keep-tail keeps each seq's last n_rs_seq + 1 tokens in one ubatch, so a 2-row lane
        // next to a 3-row lane goes out alone; two 2-row lanes after it still join
        auto r = run_split({ { 3, 1, 3, 0 }, { 2, 2, 3, 0 }, { 2, 0, 3, 0 } }, 512, n_rs_seq, true, true);
        GGML_ASSERT(join ? r.n_mixed >= 1 : r.n_mixed == 0);
        // n_ubatch 4 with 2 lanes: width 2 (short): joined only with short join
        r = run_split({ { 6, 1, 3, 0 }, { 6, 2, 3, 0 } }, 5, n_rs_seq, true, true);
        GGML_ASSERT(join ? r.n_mixed > 0 : r.n_mixed == 0);
        // a short mixed ubatch never spans a pending bystander (cells 0, 2 with seq 2 in cell 1)
        r = run_split({ { 2, 1, 3, 0 }, { 2, 2, 3, 0 }, { 0, 3, 3, 0 } }, 512, n_rs_seq, true, true, { 0, 2, 1 });
        GGML_ASSERT(r.n_mixed == 0 && r.seqs.size() == 2 && r.n_bystand == (join ? 1u : 0u));
        printf("short join (%s): mixed r at n = 2..4, uneven widths, bystander guard\n", join ? "on" : "off");
    }
    // bystander: seq 3 is not in the batch and sits in cell 1, between the cells of seqs 0 (0) and 1, 2 (2, 3).
    // It must not be spanned by a ubatch, whatever it has pending: seq 0 goes alone, then {1, 2} (cells 2..3).
    {
        const std::vector<int32_t> cells = { 0, 2, 3, 1 };
        auto r = run_split({ { 4, 1, 3, 0 }, { 4, 2, 3, 0 }, { 4, 3, 3, 0 }, { 0, 2, 3, 0 } }, 512, n_rs_seq, true, true, cells);
        GGML_ASSERT(r.seqs.size() == 2 && r.seqs[0].size() == 1 && r.seqs[1].size() == 2 && r.n_bystand == 1);
        // s_stale counts as pending too
        r = run_split({ { 4, 1, 3, 0 }, { 4, 2, 3, 0 }, { 4, 3, 3, 0 }, { 0, 0, 3, 1 } }, 512, n_rs_seq, true, true, cells);
        GGML_ASSERT(r.seqs.size() == 2 && r.n_bystand == 1);
        // nothing pending: the same (a later rollback needs its older conv snapshots)
        r = run_split({ { 4, 1, 3, 0 }, { 4, 2, 3, 0 }, { 4, 3, 3, 0 }, { 0, 0, 3, 0 } }, 512, n_rs_seq, true, true, cells);
        GGML_ASSERT(r.seqs.size() == 2 && r.seqs[0].size() == 1 && r.seqs[1].size() == 2 && r.n_bystand == 1);
        // pending bystander outside the range [0, 2]: one joint ubatch
        r = run_split({ { 4, 1, 3, 0 }, { 4, 2, 3, 0 }, { 4, 3, 3, 0 }, { 0, 2, 3, 0 } }, 512, n_rs_seq, true, true, { 0, 2, 1, 3 });
        GGML_ASSERT(r.seqs.size() == 1 && r.seqs[0].size() == 3 && r.n_bystand == 0);
        // agreeing seqs too, with lanes on or off
        for (bool lanes_on : { true, false }) {
            r = run_split({ { 4, 1, 3, 0 }, { 4, 1, 3, 0 }, { 4, 1, 3, 0 }, { 0, 2, 3, 0 } }, 512, n_rs_seq, true, lanes_on, cells);
            GGML_ASSERT(r.seqs.size() == 2 && r.seqs[0].size() == 1 && r.seqs[1].size() == 2 && r.n_bystand == 1);
        }
        // the longest prefix that spans no other seq stays together: {0, 1} (cells 0, 1), then {2} (cell 3)
        r = run_split({ { 4, 1, 3, 0 }, { 4, 2, 3, 0 }, { 4, 3, 3, 0 }, { 0, 2, 3, 0 } }, 512, n_rs_seq, true, true, { 0, 1, 3, 2 });
        GGML_ASSERT(r.seqs.size() == 2 && r.seqs[0].size() == 2 && r.seqs[1].size() == 1 && r.n_bystand == 1);
        // keep-tail defers a member (seq 2: 4 tokens, 1 left < n_keep_tail 4) that sits in cell 1 between seqs 0 and 1
        // (cells 0, 2) with a pending replay: the kept {0, 1} must not go out mixed
        r = run_split({ { 3, 1, 3, 0 }, { 3, 2, 3, 0 }, { 4, 3, 3, 0 } }, 512, n_rs_seq, true, true, { 0, 2, 1 });
        for (const auto & ids : r.seqs) {
            GGML_ASSERT(ids.size() == 1);
        }
        GGML_ASSERT(r.n_mixed == 0 && r.n_bystand == 1);
        // same lengths, cells in order: seq 2 is outside the range of {0, 1}, which goes out mixed
        r = run_split({ { 3, 1, 3, 0 }, { 3, 2, 3, 0 }, { 4, 3, 3, 0 } }, 512, n_rs_seq, true, true, { 0, 1, 2 });
        GGML_ASSERT(r.n_mixed == 1 && r.n_bystand == 0);
        printf("lanes: bystander guard\n");
    }
    // B1: two long prompts with different replays and a small n_ubatch: the width (5 / 2 = 2) is below n_rs_seq, so
    // no mixed ubatch (with short join: width 2 is static, so they may mix); at n_ubatch 6 (width 3 == n_rs_seq) they
    // may mix. run_split checks the width of every mixed ubatch
    {
        auto r = run_split({ { 20, 1, 3, 0 }, { 20, 2, 3, 0 } }, 5, n_rs_seq, true, true);
        GGML_ASSERT(join || r.n_mixed == 0);
        auto r6 = run_split({ { 20, 1, 3, 0 }, { 20, 2, 3, 0 } }, 6, n_rs_seq, true, true);
        GGML_ASSERT(r6.n_mixed > 0);
        printf("B1: n_ubatch 5 -> %zu ubatches, none mixed; n_ubatch 6 -> %zu ubatches, %u mixed\n", r.seqs.size(), r6.seqs.size(), r6.n_mixed);
    }

    // random batches: the invariants are checked inside run_split
    std::mt19937 rng(1234);
    int n_split_cases = 0;
    int n_lanes_saved = 0;
    int n_mixed       = 0;
    int n_mixed_cells = 0;
    uint64_t n_bystand = 0;
    for (int it = 0; it < 20000; ++it) {
        const uint32_t n_seq = 1 + rng() % 4;
        std::vector<lane> lanes(n_seq);
        for (auto & l : lanes) {
            l.n_tokens   = 1 + rng() % 24;
            l.ckpt_span  = rng() % (n_rs_seq + 1);
            l.replay_len = rng() % (l.ckpt_span + 1);
            l.s_stale    = (rng() % 8) == 0;
        }
        const uint32_t n_ubatch = n_rs_seq + 2 + rng() % 40;
        auto r = run_split(lanes, n_ubatch, n_rs_seq, true);
        auto r0 = run_split(lanes, n_ubatch, n_rs_seq, false);
        auto rl = run_split(lanes, n_ubatch, n_rs_seq, true, true);
        n_split_cases += r.seqs.size() > r0.seqs.size();
        n_lanes_saved += r.seqs.size() > rl.seqs.size();
        n_mixed       += rl.n_mixed;
        // with cells: permuted, plus a bystander outside the batch (run_split checks set_ok on every final mixed ubatch)
        lanes.push_back({ 0, 0, 0, 0 });
        lanes.back().ckpt_span  = rng() % (n_rs_seq + 1);
        lanes.back().replay_len = rng() % (lanes.back().ckpt_span + 1);
        lanes.back().s_stale    = (rng() % 4) == 0;
        std::vector<int32_t> cells(lanes.size());
        for (size_t q = 0; q < cells.size(); ++q) {
            cells[q] = (int32_t) q;
        }
        std::shuffle(cells.begin(), cells.end(), rng);
        run_split(lanes, n_ubatch, n_rs_seq, true, false, cells);
        auto rc = run_split(lanes, n_ubatch, n_rs_seq, true, true, cells);
        n_mixed_cells += rc.n_mixed;
        n_bystand     += rc.n_bystand;
    }
    printf("random: 20000 batches passed, %d needed extra ubatches; lanes: %d needed fewer, %d mixed ubatches; "
           "with cells: %d mixed, %llu bystander cuts\n",
            n_split_cases, n_lanes_saved, n_mixed, n_mixed_cells, (unsigned long long) n_bystand);
    printf("OK\n");
    return 0;
}
