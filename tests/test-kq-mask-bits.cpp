// llama_kq_mask_seq_bits (one bit per cell) against the visibility rule checked cell by cell: several sequences, shared cells, holes, cells out of
// position order, image tokens with 2D positions, causal or not.
#include "../src/llama-kq-mask-bits.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(7);
    auto rnd = [&](int n) { return (int) (rng() % (uint32_t) n); };
    int bad = 0, cases = 0;
    for (int t = 0; t < 400; ++t) {
        const int  n_kv = 32*(1 + rnd(20)) + (t%3 == 0 ? rnd(32) : 0), n_seq = 1 + rnd(4), n_tokens = 1 + rnd(90);
        const bool is_2d = t%2, causal = t%5 != 0;
        const bool streams = t%6 == 1; // every sequence has cells of its own
        std::vector<llama_kv_cells> all(streams ? n_seq : 1);
        std::vector<uint32_t> stream_of(n_seq, 0);
        std::vector<llama_pos> next(n_seq, 0);
        std::vector<uint32_t>  order;
        for (auto & c : all) {
            c.resize(n_kv + 100);
        }
        for (uint32_t i = 0; i < all[0].size()*all.size(); ++i) {
            if (rnd(8) != 0) {
                order.push_back(i);
            }
        }
        if (t%4 == 0) {
            std::shuffle(order.begin(), order.end(), rng);
        }
        for (int s = 0; streams && s < n_seq; ++s) {
            stream_of[s] = s;
        }
        for (uint32_t o : order) {
            const int s = streams ? (int) (o/all[0].size()) : rnd(n_seq);
            llama_kv_cells & cells = all[stream_of[s]];
            const uint32_t c = o % all[0].size();
            const bool img = is_2d && rnd(3) == 0;
            cells.pos_set(c, next[s]);
            llama_kv_cell_ext ext;
            ext.x = rnd(6);
            ext.y = rnd(6);
            cells.ext_set(c, ext);
            cells.seq_add(c, s);
            if (!streams && n_seq > 1 && rnd(6) == 0) {
                cells.seq_add(c, (s + 1) % n_seq);
            }
            next[s] += img ? 0 : 1;
        }
        std::vector<llama_pos>      pos(3*n_tokens);
        std::vector<llama_seq_id>   ids(n_tokens);
        std::vector<llama_seq_id *> idp(n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            ids[i] = rnd(n_seq);
            idp[i] = &ids[i];
            pos[i] = t%7 == 0 ? rnd(n_kv) : std::max(0, next[ids[i]] - n_tokens + i + (is_2d ? -rnd(3) : 0));
            pos[i + n_tokens]   = rnd(6);
            pos[i + n_tokens*2] = rnd(6);
        }
        llama_ubatch ub = {};
        ub.n_tokens = n_tokens;
        ub.n_pos    = is_2d ? 4 : 1;
        ub.pos      = pos.data();
        ub.seq_id   = idp.data();
        const int64_t n_w = (n_kv + 31)/32;
        std::vector<uint32_t> words(n_w*n_tokens, 0xAAAAAAAAu);
        llama_kq_mask_seq_bits(all, stream_of, ub, n_kv, n_w, causal, words.data());
        for (int i = 0; i < n_tokens; ++i) {
            const llama_kv_cells & cells = all[stream_of[ids[i]]];
            for (int64_t c = 0; c < 32*n_w; ++c) {
                bool vis = c < n_kv && !cells.is_empty(c) && cells.seq_has(c, ids[i]);
                if (vis && causal) {
                    const llama_pos p = cells.pos_get(c);
                    vis = p < pos[i] || (p == pos[i] && !(is_2d && cells.ext_get(c).is_2d_gt(pos[i + n_tokens*2], pos[i + n_tokens])));
                }
                const bool got = words[i*n_w + c/32] >> (c%32) & 1;
                if (got != vis && ++bad <= 5) {
                    printf("case %d (kv %d, seqs %d, 2d %d, causal %d) row %d cell %d: %d, should be %d\n", t, n_kv, n_seq, is_2d, causal, i, (int) c, got, vis);
                }
            }
        }
        ++cases;
    }
    printf("%d cases, %d wrong bits: %s\n", cases, bad, bad ? "FAIL" : "OK");
    return bad ? 1 : 0;
}
