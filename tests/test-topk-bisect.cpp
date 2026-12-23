// CPU test for the GGML_CUDA_TOPK_BISECT top-k (ggml/src/ggml-cuda/topk-bisect.h).
// The two kernel stages are emulated with the shared key and threshold search: per tile the k largest keys go to
// k slots (a short last tile leaves garbage in its unused slots), the merge selects the k largest valid candidates
// and sorts them. The columns must equal the first k of a stable descending sort of the row, ties included.

#include "../ggml/src/ggml-cuda/topk-bisect.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

static int g_fail = 0;

static std::vector<uint64_t> select_k(const std::vector<uint64_t> & keys, const std::vector<bool> & valid, int k) {
    const uint64_t t = ggml_topk_bisect_threshold([&](uint64_t c) {
        int n = 0;
        for (size_t i = 0; i < keys.size(); ++i) {
            n += valid[i] && keys[i] >= c;
        }
        return n;
    }, k);
    std::vector<uint64_t> out;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (valid[i] && keys[i] >= t) {
            out.push_back(keys[i]);
        }
    }
    return out;
}

static std::vector<int> bisect_top_k(const std::vector<float> & row, int k, std::mt19937 & rng) {
    const int ncols  = (int) row.size();
    const int T      = GGML_TOPK_BISECT_TILE;
    const int ntiles = (ncols + T - 1) / T;
    std::vector<uint64_t> cand((size_t) ntiles * k);
    for (auto & c : cand) {
        c = ((uint64_t) rng() << 32) | rng();
    }
    for (int tile = 0; tile < ntiles; ++tile) {
        const int c0 = tile * T;
        const int nv = std::min(T, ncols - c0);
        std::vector<uint64_t> keys(T, 0);
        std::vector<bool>     valid(T, false);
        for (int i = 0; i < nv; ++i) {
            keys[i]  = ggml_topk_bisect_key(row[c0 + i], c0 + i, ncols);
            valid[i] = true;
        }
        std::vector<uint64_t> sel = select_k(keys, valid, std::min(k, nv));
        if ((int) sel.size() != std::min(k, nv)) {
            std::fprintf(stderr, "FAIL tile %d selected %zu of %d\n", tile, sel.size(), std::min(k, nv));
            ++g_fail;
        }
        std::shuffle(sel.begin(), sel.end(), rng);
        std::copy(sel.begin(), sel.end(), cand.begin() + (size_t) tile * k);
    }
    std::vector<bool> valid(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        const int tile = (int) i / k;
        valid[i] = (int) i - tile*k < ncols - tile*T;
    }
    std::vector<uint64_t> sel = select_k(cand, valid, k);
    if ((int) sel.size() != k) {
        std::fprintf(stderr, "FAIL merge selected %zu of %d\n", sel.size(), k);
        ++g_fail;
    }
    std::sort(sel.begin(), sel.end(), std::greater<uint64_t>());
    std::vector<int> dst;
    for (uint64_t s : sel) {
        dst.push_back(ncols - 1 - (int) (uint32_t) s);
    }
    return dst;
}

static std::vector<int> ref_top_k(const std::vector<float> & row, int k) {
    std::vector<int> idx(row.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return row[a] > row[b]; });
    idx.resize(k);
    return idx;
}

int main() {
    std::mt19937 rng(1234);
    const int ncols_set[] = { 8193, 12289, 32769, 65536, 151936, 248320, 262144 };
    const int k_set[]     = { 1, 20, 63, 64, 65, 100, 127, 128 };
    int n_cases = 0;
    for (int ncols : ncols_set) {
        for (int k : k_set) {
            for (int dist = 0; dist < 4; ++dist) {
                if (!ggml_topk_bisect_fits(ncols, 1, k)) {
                    continue;
                }
                std::vector<float> row(ncols);
                std::normal_distribution<float> nd(0.0f, 4.0f);
                for (int i = 0; i < ncols; ++i) {
                    switch (dist) {
                        case 0: row[i] = nd(rng); break;
                        case 1: row[i] = (float) (int) (rng() % 7) - 3.0f; break;  // heavy ties
                        case 2: row[i] = (rng() % 2) ? 0.0f : -0.0f; break;      // signed zeros only
                        default: {
                            const uint32_t r = rng() % 16;
                            row[i] = r == 0 ? -INFINITY : r == 1 ? INFINITY : r < 4 ? -0.0f : nd(rng);
                        }
                    }
                }
                const std::vector<int> got = bisect_top_k(row, k, rng);
                const std::vector<int> ref = ref_top_k(row, k);
                if (got != ref) {
                    std::fprintf(stderr, "FAIL ncols %d k %d dist %d\n", ncols, k, dist);
                    ++g_fail;
                }
                ++n_cases;
            }
        }
    }
    if (ggml_topk_bisect_fits(262145, 1, 128) || !ggml_topk_bisect_fits(262144, 1, 128) || ggml_topk_bisect_fits(8192, 1, 8) ||
            ggml_topk_bisect_fits(65536, 1, 129)) {
        std::fprintf(stderr, "FAIL fits bounds\n");
        ++g_fail;
    }
    if (g_fail != 0) {
        std::fprintf(stderr, "test-topk-bisect: %d failures in %d cases\n", g_fail, n_cases);
        return 1;
    }
    std::printf("test-topk-bisect: OK (%d cases)\n", n_cases);
    return 0;
}
