// [TILEROT] CPU check of the rotated K/V tile order (GGML_CUDA_FA_KVROT=1) of the multi-stage f16 MMA FA kernel.
// Replays the kernel's stream-K partition (flash_attn_ext_f16 in fattn-mma-f16.cuh) for many grids and checks that
// every output tile reads each live K/V tile (< kb0_max) exactly once and no masked tile, the same set the unrotated
// order reads. Also checks ggml_fa_tilerot_changes_order (the host predicate behind the ENGAGED log line) against
// the replay: true exactly when some block starts a tile on a different K/V tile than the unrotated order. No GPU.

#include "../ggml/src/ggml-cuda/fattn-tilerot.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int n_fail = 0;
static void check(bool ok, const char * what, int a, int b, int c, int d) {
    if (!ok && n_fail++ < 20) {
        fprintf(stderr, "test-fa-tilerot: FAIL %s (ntiles=%d iter_k=%d blocks=%d tile=%d)\n", what, a, b, c, d);
    }
}

// one CUDA block's visits: (output tile, K/V tile) pairs; rotate = flag on
static void run_block(int b, int nblocks, int ntiles, int iter_k, const std::vector<int> & kb0_max_of, bool rotate,
        std::vector<std::vector<int>> & reads, bool & changed) {
    const int64_t nkbc = int64_t(ntiles)*iter_k;
    int       kbc      = int(int64_t(b + 0)*nkbc / nblocks);
    const int kbc_stop = int(int64_t(b + 1)*nkbc / nblocks);
    int kb0_start = kbc % iter_k;
    int kb0_stop  = std::min(iter_k, kb0_start + kbc_stop - kbc);
    const int kbc0 = kbc;
    int kbc_tile = kbc;
    if (rotate && kb0_start != 0) {
        kbc_tile = ggml_fa_tilerot_block_start(int64_t(kbc) - kb0_start, nkbc, nblocks);
    }
    auto visit = [&](int tile) {
        const int kmax = kb0_max_of[tile];
        if (rotate) {
            const int kb0_rot = (kbc - kbc_tile) % iter_k;
            int kb = 0;
            const int n = ggml_fa_tilerot_count(kb0_rot, kb0_rot + kb0_stop - kb0_start, kmax, iter_k, &kb);
            if (n > 0 && kb != kb0_start) {
                changed = true;
            }
            for (int i = 0; i < n; ++i) {
                reads[tile].push_back(kb);
                kb = ggml_fa_tilerot_next(kb, kmax);
            }
        } else {
            const int stop = std::min(kb0_stop, kmax); // the unrotated KV_max cut
            for (int kb = kb0_start; kb < stop; ++kb) {
                reads[tile].push_back(kb);
            }
        }
    };
    // mirrors the kernel: whole-tile loop, then the last (possibly partial) tile
    while (kbc < kbc_stop && kb0_stop == iter_k) {
        visit(kbc / iter_k);
        kbc += iter_k;
        kbc -= kbc % iter_k;
        kbc_tile = kbc0;
        kb0_start = 0;
        kb0_stop  = std::min(iter_k, kbc_stop - kbc);
    }
    if (kbc >= kbc_stop) {
        return;
    }
    visit(kbc / iter_k);
}

int main() {
    int n_cases = 0, n_split = 0;
    unsigned seed = 12345;
    auto rnd = [&](int n) { seed = seed*1103515245u + 12345u; return int((seed >> 8) % unsigned(n)); };
    // grids of a 3090 / 3090 Ti (82 / 84 SMs x 1-2 blocks) and odd ones; deep KV up to 128K at nbatch_fa 64 (2048 tiles)
    const int grids[]  = { 1, 7, 82, 84, 164, 168, 333 };
    const int iterks[] = { 1, 2, 3, 17, 64, 257, 1024, 2048 };
    const int ntls[]   = { 1, 5, 24, 96, 200, 1408 };
    for (int nblocks : grids) for (int iter_k : iterks) for (int ntiles : ntls) for (int causal = 0; causal < 3; ++causal) {
        if (int64_t(ntiles)*iter_k < nblocks) {
            continue; // the launcher never runs more blocks than kbc steps
        }
        std::vector<int> kmax(ntiles, iter_k);
        if (causal == 1) {
            for (int t = 0; t < ntiles; ++t) kmax[t] = rnd(iter_k + 1);              // KV_max/nbatch_fa, 0..iter_k
        } else if (causal == 2) {
            for (int t = 0; t < ntiles; ++t) kmax[t] = std::max(0, iter_k - (ntiles - 1 - t)); // causal staircase
        }
        std::vector<std::vector<int>> rot(ntiles), ref(ntiles);
        bool changed = false, unused = false;
        for (int b = 0; b < nblocks; ++b) {
            run_block(b, nblocks, ntiles, iter_k, kmax, true,  rot, changed);
            run_block(b, nblocks, ntiles, iter_k, kmax, false, ref, unused);
        }
        // Walk block boundaries forward, independently of the inverse shared by the kernel and the launch predicate.
        const int64_t nkbc = int64_t(ntiles)*iter_k;
        int owner = 0;
        for (int t = 0; t < ntiles; ++t) {
            const int64_t start = int64_t(t)*iter_k;
            while ((owner + 1)*nkbc / nblocks <= start) {
                ++owner;
            }
            const int offset = int((start - owner*nkbc / nblocks) % iter_k);
            auto & r = ref[t];
            bool ok = int(r.size()) == kmax[t];
            for (int i = 0; ok && i < int(r.size()); ++i) ok = r[i] == i;
            check(ok, "tile not read exactly once over [0, kb0_max)", ntiles, iter_k, nblocks, t);
            std::rotate(r.begin(), r.begin() + std::min(offset, int(r.size())), r.end());
            check(rot[t] == r, "wrong rotated sequence", ntiles, iter_k, nblocks, t);
        }
        if (causal == 0) {
            check(changed == ggml_fa_tilerot_changes_order(nblocks, ntiles, iter_k), "changes_order predicate != replay",
                ntiles, iter_k, nblocks, -1);
            n_split += changed;
        }
        ++n_cases;
    }
    // 128K KV at 32 rows per tile, 64 query tiles and 128 KV heads. Both products in the inverse exceed 32 bits.
    {
        constexpr int iter_k = 4096, ntiles = 64*128, nblocks = 164;
        constexpr int64_t nkbc = int64_t(ntiles)*iter_k;
        check(ggml_fa_tilerot_block_start(nkbc - iter_k, nkbc, nblocks) == (nblocks - 1)*nkbc / nblocks,
            "large block start", ntiles, iter_k, nblocks, ntiles - 1);
    }

    // helper edge cases
    int kb = -1;
    check(ggml_fa_tilerot_count(5, 5, 10, 10, &kb) == 0, "empty range", 0, 10, 0, 0);
    check(ggml_fa_tilerot_count(8, 13, 10, 10, &kb) == 5 && kb == 8, "wrap past iter_k", 0, 10, 0, 0);
    check(ggml_fa_tilerot_count(8, 13, 6, 10, &kb) == 3 && kb == 0, "start in masked tail", 0, 10, 0, 0);
    check(ggml_fa_tilerot_count(3, 13, 0, 10, &kb) == 0, "all masked", 0, 10, 0, 0);
    check(ggml_fa_tilerot_next(5, 6) == 0 && ggml_fa_tilerot_next(4, 6) == 5, "next wraps at kb0_max", 0, 0, 0, 0);
    printf("test-fa-tilerot: %d grids (%d with a changed K/V order), %d failures\n", n_cases, n_split, n_fail);
    return n_fail == 0 ? 0 : 1;
}
