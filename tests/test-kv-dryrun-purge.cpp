// fork (INKKV shared SWA staging): the dry run of llama_kv_cache::prepare() must put back every cell it changed.
// Pure check of llama_kv_cells_purge_extra() (src/llama-kv-dryrun.h) on a model of the first-fit pool: no model, no GPU.
//   test_hand   one sequence, two ubatches in a batch: the old dry run (saves only the written cells) loses a position
//               that is still inside the first ubatch's window; with the extra cells saved the pool comes back exact
//   test_fuzz   several sequences, prompts and decode steps: exact after every dry run and no row ever misses a
//               window position
#include "../src/llama-kv-dryrun.h"

#include <cstdio>
#include <random>
#include <vector>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

struct ub_t { llama_seq_id seq; llama_pos p0; uint32_t n; };

// standard window: position p0 is hidden from a row at p1 when p1 - p0 >= n_swa
static bool masked(llama_pos n_swa, llama_pos p0, llama_pos p1) {
    return p1 - p0 >= n_swa;
}

// find_slot() of a first-fit unified pool (one token at a time, from cell 0)
static bool find_slot(const llama_kv_cells & cells, llama_pos n_swa, uint32_t n, std::vector<uint32_t> & idxs) {
    idxs.clear();
    for (uint32_t i = 0; i < cells.size() && idxs.size() < n; ++i) {
        bool can_use = cells.is_empty(i);
        if (!can_use && cells.seq_count(i) == 1) {
            can_use = masked(n_swa, cells.pos_get(i), cells.seq_pos_max(cells.seq_get(i)) + 1);
        }
        if (can_use) {
            idxs.push_back(i);
        }
    }
    return idxs.size() == n;
}

// apply_ubatch(): write the cells, then purge every position at or below the highest one a sequence lost
static void apply(llama_kv_cells & cells, const std::vector<uint32_t> & idxs, const ub_t & ub) {
    std::vector<llama_pos> pos_max_rm(LLAMA_MAX_SEQ, -1);
    for (uint32_t k = 0; k < idxs.size(); ++k) {
        const uint32_t idx = idxs[k];
        if (!cells.is_empty(idx)) {
            const llama_seq_id s = cells.seq_get(idx);
            pos_max_rm[s] = std::max(pos_max_rm[s], cells.pos_get(idx));
            cells.rm(idx);
        }
        cells.pos_set(idx, ub.p0 + (llama_pos) k);
        cells.seq_add(idx, ub.seq);
    }
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (pos_max_rm[s] < 0) {
            continue;
        }
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.is_empty(i) && cells.seq_has(i, s) && cells.pos_get(i) <= pos_max_rm[s]) {
                cells.seq_rm(i, s);
            }
        }
    }
}

struct snap_t { std::vector<llama_pos> pos; std::vector<llama_seq_id> seq; };

static snap_t snap(const llama_kv_cells & cells) {
    snap_t r;
    for (uint32_t i = 0; i < cells.size(); ++i) {
        r.pos.push_back(cells.is_empty(i) ? -1 : cells.pos_get(i));
        r.seq.push_back(cells.is_empty(i) ? -1 : cells.seq_get(i));
    }
    return r;
}

static bool same(const snap_t & a, const snap_t & b) {
    return a.pos == b.pos && a.seq == b.seq;
}

// prepare(): place every ubatch, then restore in reverse. keep = also save the cells the purge removes
static bool dry_run(llama_kv_cells & cells, llama_pos n_swa, const std::vector<ub_t> & ubs, bool keep,
        std::vector<std::vector<uint32_t>> & sinfos) {
    struct state_t { std::vector<uint32_t> idxs; llama_kv_cells old; };
    std::vector<state_t> states;
    sinfos.clear();
    bool ok = true;
    for (const auto & ub : ubs) {
        std::vector<uint32_t> idxs;
        if (!find_slot(cells, n_swa, ub.n, idxs)) {
            ok = false;
            break;
        }
        sinfos.push_back(idxs);
        std::vector<uint32_t> all = idxs;
        if (keep) {
            std::vector<uint32_t> extra;
            llama_kv_cells_purge_extra(cells, idxs, 0, extra);
            for (size_t k = 1; k < extra.size(); ++k) {
                CHECK(extra[k - 1] < extra[k]);
            }
            for (const uint32_t e : extra) {
                CHECK(std::find(idxs.begin(), idxs.end(), e) == idxs.end());
            }
            all.insert(all.end(), extra.begin(), extra.end());
        }
        states.push_back({ all, cells.cp(all) });
        apply(cells, idxs, ub);
    }
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        cells.set(it->idxs, it->old);
    }
    return ok;
}

// rows of the ubatch that miss a position of their window
static int holes(const llama_kv_cells & cells, llama_pos n_swa, const ub_t & ub) {
    int n = 0;
    const auto & sp = cells.seq_pos_get(ub.seq);
    for (llama_pos p = ub.p0; p < ub.p0 + (llama_pos) ub.n; ++p) {
        bool miss = false;
        for (llama_pos q = std::max(0, p - n_swa + 1); q <= p && !miss; ++q) {
            const auto it = sp.lower_bound({ q, 0u });
            miss = it == sp.end() || it->first != q;
        }
        n += miss ? 1 : 0;
    }
    return n;
}

static void put(llama_kv_cells & cells, uint32_t i, llama_seq_id seq, llama_pos p) {
    cells.pos_set(i, p);
    cells.seq_add(i, seq);
}

static void test_hand() {
    // window 4, sequence 0 holds positions 5..9 out of cell order (what first fit leaves behind)
    const llama_pos n_swa = 4;
    for (int keep = 0; keep < 2; ++keep) {
        llama_kv_cells cells;
        cells.resize(8);
        put(cells, 0, 0, 8);
        put(cells, 1, 0, 7);
        put(cells, 2, 0, 9);
        put(cells, 3, 0, 5);
        put(cells, 4, 0, 6);
        const snap_t before = snap(cells);

        // one batch: positions 10,11 then 12. The second ubatch takes the cell of position 8 and purges position 7,
        // which the row at position 10 still attends
        const std::vector<ub_t> ubs = { { 0, 10, 2 }, { 0, 12, 1 } };
        std::vector<std::vector<uint32_t>> sinfos;
        CHECK(dry_run(cells, n_swa, ubs, keep != 0, sinfos));
        CHECK(sinfos.size() == 2 && sinfos[0] == std::vector<uint32_t>({ 3, 4 }) && sinfos[1] == std::vector<uint32_t>({ 0 }));

        if (keep) {
            CHECK(same(before, snap(cells)));
        } else {
            CHECK(!same(before, snap(cells))); // the defect: position 7 (cell 1) is gone
            CHECK(cells.is_empty(1));
        }
        apply(cells, sinfos[0], ubs[0]);
        CHECK(holes(cells, n_swa, ubs[0]) == (keep ? 0 : 1)); // the row at position 10 misses position 7
        apply(cells, sinfos[1], ubs[1]);
        if (keep) {
            CHECK(holes(cells, n_swa, ubs[1]) == 0);
        }
    }
}

static void test_fuzz() {
    int n_old_bad = 0;
    for (int seed = 0; seed < 200; ++seed) {
        std::mt19937 rng(seed);
        const llama_pos n_swa = 16 + 8*(rng() % 4);
        const uint32_t  n_seq = 2 + rng() % 3;
        const uint32_t  n_ub  = 16 << (rng() % 3);
        for (int keep = 1; keep >= 0; --keep) {
            std::mt19937 r(seed*7 + 1);
            llama_kv_cells cells;
            cells.resize(n_swa*n_seq + n_ub);
            std::vector<llama_pos> next(n_seq, 0);
            int n_holes = 0;
            for (int step = 0; step < 80; ++step) {
                std::vector<ub_t> ubs;
                if (r() % 2) {
                    // prompts: one or two sequences, several ubatches each
                    const uint32_t n_s = 1 + r() % 2;
                    for (uint32_t k = 0; k < n_s; ++k) {
                        const llama_seq_id s = (llama_seq_id) (r() % n_seq);
                        uint32_t n = n_ub/2 + r() % (3*n_ub);
                        while (n > 0) {
                            const uint32_t m = std::min(n, n_ub);
                            ubs.push_back({ s, next[s], m });
                            next[s] += (llama_pos) m;
                            n -= m;
                        }
                    }
                } else {
                    // a decode step: one token for each sequence
                    for (uint32_t s = 0; s < n_seq; ++s) {
                        ubs.push_back({ (llama_seq_id) s, next[s], 1 });
                        next[s] += 1;
                    }
                }
                const snap_t before = snap(cells);
                std::vector<std::vector<uint32_t>> sinfos;
                const bool ok = dry_run(cells, n_swa, ubs, keep != 0, sinfos);
                if (keep) {
                    CHECK(ok);
                    CHECK(same(before, snap(cells)));
                }
                if (!ok) {
                    break;
                }
                for (size_t k = 0; k < ubs.size(); ++k) {
                    apply(cells, sinfos[k], ubs[k]);
                    n_holes += holes(cells, n_swa, ubs[k]);
                }
            }
            if (keep) {
                CHECK(n_holes == 0);
            } else {
                n_old_bad += n_holes > 0 ? 1 : 0;
            }
        }
    }
    // the old dry run does lose window positions on this workload (the test would be vacuous otherwise)
    CHECK(n_old_bad > 0);
    printf("fuzz: the old dry run left holes in %d of 200 runs, the new one in none\n", n_old_bad);
}

int main() {
    test_hand();
    test_fuzz();
    if (n_fail) {
        fprintf(stderr, "%d checks failed\n", n_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
