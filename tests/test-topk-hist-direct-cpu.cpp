// Pure-CPU & host-emulation verification harness for [TOPK_HIST_DIRECT]:
//   - Flag parser & shape eligibility checks (T=1..8, k<=2048, n_kv up to 1M+)
//   - Bit-exact IEEE-754 key ordering (NaN < -Inf < finite < -0==+0 < +Inf)
//   - Host-emulation of multi-CTA 12-bit histogram Top-K (both eq_fits and !eq_fits streaming fallback)
//     vs exact stable-sort reference across ties, masks, ragged n_kv, n_kv <= 2048, 100K, 256K, 1M+
//   - Host-emulation of direct sparse-index builder (ncols1 = 1, 2, 4, 8 incl. Merge-Path)
//     vs exact top_k_mask + flash_attn_mask_to_sparse_indices reference
//   - Real ggml_cgraph structural matcher tests for nemochonk DSA topology & adversarial rejections

#include "ggml.h"
#include "topk-hist-direct-common.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

static int g_fails = 0;

#define CHECK(cond, ...) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
            ++g_fails; \
            return; \
        } \
    } while (0)

// Exact CPU reference matching CUDA stable descending sort with topk_hist_ord_key and lower-col tie-break,
// returning the selected k column indices in strictly ascending column order.
static std::vector<int32_t> ref_topk_asc(const float * row, int ncols, int k) {
    std::vector<int32_t> idx(ncols);
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [&](int32_t a, int32_t b) {
        const uint32_t ka = topk_hist_ord_key(row[a]);
        const uint32_t kb = topk_hist_ord_key(row[b]);
        if (ka != kb) {
            return ka > kb;
        }
        return a < b;
    };
    if (k < ncols) {
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(), cmp);
    }
    idx.resize(k);
    std::sort(idx.begin(), idx.end());
    return idx;
}

// Host emulation of the exact 4-kernel CUDA algorithm in topk-hist-direct.cu:
//   k_topk_hist_identity / (k_topk_hist12_count + k_topk_hist12_thresh + k_topk_hist12_extract + k_topk_hist12_finalize)
static std::vector<int32_t> emu_topk_hist12(const float * row, int ncols, int k, bool * out_eq_fits = nullptr) {
    std::vector<int32_t> dst(k, -1);
    if (ncols == k) {
        std::iota(dst.begin(), dst.end(), 0);
        if (out_eq_fits) *out_eq_fits = true;
        return dst;
    }

    const int tile_cols = ggml_cuda_topk_hist_direct_tile_cols(ncols, 1);
    const int n_tiles   = (ncols + tile_cols - 1) / tile_cols;

    // Kernel 2: multi-CTA 12-bit histogram
    std::vector<int32_t> g_hist(TOPK_HIST_BINS, 0);
    for (int t = 0; t < n_tiles; ++t) {
        const int c0 = t * tile_cols;
        const int c1 = std::min(ncols, c0 + tile_cols);
        std::vector<int32_t> s_hist(TOPK_HIST_BINS, 0);
        for (int c = c0; c < c1; ++c) {
            const uint32_t bin = topk_hist_ord_key(row[c]) >> TOPK_HIST_SHIFT;
            s_hist[bin]++;
        }
        for (int b = 0; b < TOPK_HIST_BINS; ++b) {
            g_hist[b] += s_hist[b];
        }
    }

    // Kernel 3: descending scan for threshold bin
    int b_thresh = -1;
    int n_gt     = 0;
    int rem_eq   = 0;
    int count_eq = 0;
    {
        int above = 0;
        for (int b = TOPK_HIST_BINS - 1; b >= 0; --b) {
            const int h = g_hist[b];
            if (above < k && above + h >= k) {
                b_thresh = b;
                n_gt     = above;
                rem_eq   = k - above;
                count_eq = h;
                break;
            }
            above += h;
        }
    }

    const bool eq_fits = (count_eq <= TOPK_HIST_EQ_CAP);
    if (out_eq_fits) *out_eq_fits = eq_fits;

    // Kernel 4: multi-CTA extract (reverse tile order deliberately scrambles eq_col order to stress tie-breaking!)
    std::vector<uint32_t> eq_key;
    std::vector<int32_t>  eq_col;
    if (eq_fits) {
        eq_key.reserve(count_eq);
        eq_col.reserve(count_eq);
    }
    int gt_cnt = 0;
    if (!(n_gt == 0 && !eq_fits)) {
        for (int t = n_tiles - 1; t >= 0; --t) {
            const int c0 = t * tile_cols;
            const int c1 = std::min(ncols, c0 + tile_cols);
            for (int c = c1 - 1; c >= c0; --c) {
                const uint32_t key = topk_hist_ord_key(row[c]);
                const int      bin = (int) (key >> TOPK_HIST_SHIFT);
                if (bin > b_thresh) {
                    dst[gt_cnt++] = c;
                } else if (bin == b_thresh && eq_fits) {
                    eq_key.push_back(key);
                    eq_col.push_back(c);
                }
            }
        }
    }

    // Kernel 5: finalize
    std::vector<int32_t> s_out(k, -1);
    for (int i = 0; i < n_gt; ++i) {
        s_out[i] = dst[i];
    }
    int write_cnt = n_gt;

    if (count_eq == rem_eq && eq_fits) {
        for (int i = 0; i < rem_eq; ++i) {
            s_out[n_gt + i] = eq_col[i];
        }
        write_cnt = k;
    } else {
        const int n_scan = eq_fits ? count_eq : ncols;
        uint32_t prefix  = (uint32_t) b_thresh << TOPK_HIST_SHIFT;
        uint32_t pmask   = 0xfff00000u;
        int      rank    = rem_eq;
        int      done    = 0;

        if (b_thresh == TOPK_HIST_BIN_NAN || b_thresh == TOPK_HIST_BIN_NINF || b_thresh == TOPK_HIST_BIN_PINF) {
            prefix = (b_thresh == TOPK_HIST_BIN_NAN)  ? 0x00000000u :
                     (b_thresh == TOPK_HIST_BIN_NINF) ? 0x007fffffu : 0xff800000u;
            pmask  = 0xffffffffu;
            done   = (count_eq == rem_eq) ? 1 : 0;
        } else {
            for (int pass = 0; pass < 2; ++pass) {
                const int shift = (pass == 0) ? 10 : 0;
                int32_t s_hist[1024] = {};
                for (int i = 0; i < n_scan; ++i) {
                    const uint32_t key = eq_fits ? eq_key[i] : topk_hist_ord_key(row[i]);
                    if ((key & pmask) == prefix) {
                        s_hist[(key >> shift) & 0x3ffu]++;
                    }
                }
                int above = 0;
                for (int b = 1023; b >= 0; --b) {
                    const int h = s_hist[b];
                    if (above < rank && above + h >= rank) {
                        prefix |= ((uint32_t) b << shift);
                        pmask  |= (0x3ffu << shift);
                        done    = (h == rank - above) ? 1 : 0;
                        rank    = rank - above;
                        break;
                    }
                    above += h;
                }
                if (done) {
                    break;
                }
            }
        }

        if (eq_fits) {
            uint32_t col_prefix = 0u;
            uint32_t col_pmask  = 0u;
            if (!done) {
                int col_rank = rank;
                const int start_shift = (ncols > (1 << 20)) ? 20 : ((ncols > (1 << 10)) ? 10 : 0);
                for (int shift = start_shift; shift >= 0; shift -= 10) {
                    int32_t s_hist[1024] = {};
                    for (int i = 0; i < n_scan; ++i) {
                        const uint32_t key = eq_key[i];
                        const uint32_t col = (uint32_t) eq_col[i];
                        if ((key & pmask) == prefix && (col & col_pmask) == col_prefix) {
                            s_hist[(col >> shift) & 0x3ffu]++;
                        }
                    }
                    int below = 0;
                    int cdone = 0;
                    for (int b = 0; b < 1024; ++b) {
                        const int h = s_hist[b];
                        if (below < col_rank && below + h >= col_rank) {
                            col_prefix |= ((uint32_t) b << shift);
                            col_pmask  |= (0x3ffu << shift);
                            cdone       = (h == col_rank - below) ? 1 : 0;
                            col_rank    = col_rank - below;
                            break;
                        }
                        below += h;
                    }
                    if (cdone) {
                        break;
                    }
                }
            }
            for (int i = 0; i < n_scan; ++i) {
                const uint32_t key = eq_key[i];
                const int32_t  col = eq_col[i];
                const uint32_t mk  = key & pmask;
                const bool take = (mk > prefix) || (mk == prefix && (done || (((uint32_t) col & col_pmask) <= col_prefix)));
                if (take) {
                    s_out[write_cnt++] = col;
                }
            }
        } else {
            int ties_so_far = 0;
            for (int c0 = 0; c0 < ncols; c0 += 512) {
                const int c1 = std::min(ncols, c0 + 512);
                int block_ties = 0;
                for (int c = c0; c < c1; ++c) {
                    const uint32_t key = topk_hist_ord_key(row[c]);
                    const bool in_bkt  = ((int) (key >> TOPK_HIST_SHIFT) == b_thresh);
                    const uint32_t mk  = key & pmask;
                    const bool is_gt_s = in_bkt && (mk > prefix);
                    const bool is_tie  = in_bkt && (mk == prefix);
                    bool take = false;
                    if (done) {
                        take = is_gt_s || is_tie;
                    } else {
                        const int tie_rank = block_ties;
                        if (is_tie) {
                            block_ties++;
                        }
                        take = is_gt_s || (is_tie && (ties_so_far + tie_rank < rank));
                    }
                    if (take) {
                        s_out[write_cnt++] = c;
                    }
                }
                ties_so_far += block_ties;
                if (write_cnt >= k) {
                    break;
                }
            }
        }
    }

    if (write_cnt != k) {
        std::fprintf(stderr, "emu_topk_hist12 internal write_cnt=%d != k=%d\n", write_cnt, k);
        ++g_fails;
    }

    std::sort(s_out.begin(), s_out.end());
    return s_out;
}

// Reference top_k_mask + flash_attn_mask_to_sparse_indices
static void ref_sparse_indices(
        const std::vector<float> & orig_mask, // [n_seqs * m1 * n_kv], finite or -inf
        const std::vector<int32_t> & top_k,   // [n_seqs * n_queries * n_top]
        int n_kv, int n_queries, int n_top, int n_seqs, int m1, int m3, int ncols1, int n_kv_max,
        std::vector<int32_t> & out_indices,
        std::vector<int32_t> & out_counts) {
    const int n_groups = (n_queries + ncols1 - 1) / ncols1;
    const int n_lists  = n_groups * n_seqs;
    out_indices.assign((size_t) n_lists * n_kv_max, -1);
    out_counts.assign(n_lists, 0);

    // Build materialized sel mask per (seq, q, c)
    std::vector<uint8_t> sel_vis((size_t) n_seqs * n_queries * n_kv, 0u);
    for (int seq = 0; seq < n_seqs; ++seq) {
        for (int q = 0; q < n_queries; ++q) {
            const float * mrow = orig_mask.data() + ((size_t) (seq % m3) * m1 + (q % m1)) * n_kv;
            const int32_t * tk = top_k.data() + ((size_t) seq * n_queries + q) * n_top;
            uint8_t * srow = sel_vis.data() + ((size_t) seq * n_queries + q) * n_kv;
            for (int i = 0; i < n_top; ++i) {
                const int32_t c = tk[i];
                if (c >= 0 && c < n_kv && std::isfinite(mrow[c])) {
                    srow[c] = 1u;
                }
            }
        }
    }

    // Scan sel_vis ascending exactly as flash_attn_mask_to_sparse_indices does
    for (int seq = 0; seq < n_seqs; ++seq) {
        for (int g = 0; g < n_groups; ++g) {
            const int q0 = g * ncols1;
            const int q1 = std::min(q0 + ncols1, n_queries);
            const int list_idx = seq * n_groups + g;
            int32_t * out = out_indices.data() + (size_t) list_idx * n_kv_max;
            int cnt = 0;
            for (int c = 0; c < n_kv; ++c) {
                bool vis = false;
                for (int q = q0; q < q1; ++q) {
                    if (sel_vis[((size_t) seq * n_queries + q) * n_kv + c]) {
                        vis = true;
                        break;
                    }
                }
                if (vis) {
                    if (cnt < n_kv_max) {
                        out[cnt] = c;
                    }
                    ++cnt;
                }
            }
            out_counts[list_idx] = std::min(cnt, n_kv_max);
        }
    }
}

// Host emulation of k_direct_sparse_nc1 / k_direct_sparse_multi / k_direct_sparse_merge2
static void emu_direct_sparse_indices(
        const std::vector<float> & orig_mask,
        const std::vector<int32_t> & top_k,
        int n_kv, int n_queries, int n_top, int n_seqs, int m1, int m3, int ncols1, int n_kv_max,
        std::vector<int32_t> & out_indices,
        std::vector<int32_t> & out_counts) {
    const int n_groups = (n_queries + ncols1 - 1) / ncols1;
    const int n_lists  = n_groups * n_seqs;
    out_indices.assign((size_t) n_lists * n_kv_max, -1);
    out_counts.assign(n_lists, 0);

    auto build_sorted_unique = [&](int seq, int q0, int m) {
        std::vector<int32_t> buf;
        buf.reserve((size_t) m * n_top);
        for (int ql = 0; ql < m; ++ql) {
            const int q = q0 + ql;
            const float * mrow = orig_mask.data() + ((size_t) (seq % m3) * m1 + (q % m1)) * n_kv;
            const int32_t * tk = top_k.data() + ((size_t) seq * n_queries + q) * n_top;
            for (int i = 0; i < n_top; ++i) {
                const int32_t c = tk[i];
                if (c >= 0 && c < n_kv && std::isfinite(mrow[c])) {
                    buf.push_back(c);
                }
            }
        }
        std::sort(buf.begin(), buf.end());
        buf.erase(std::unique(buf.begin(), buf.end()), buf.end());
        return buf;
    };

    for (int seq = 0; seq < n_seqs; ++seq) {
        for (int g = 0; g < n_groups; ++g) {
            const int list_idx = seq * n_groups + g;
            int32_t * out = out_indices.data() + (size_t) list_idx * n_kv_max;
            if (ncols1 == 1) {
                const float * mrow = orig_mask.data() + ((size_t) (seq % m3) * m1 + (g % m1)) * n_kv;
                const int32_t * tk = top_k.data() + ((size_t) seq * n_queries + g) * n_top;
                bool is_asc = true;
                for (int i = 1; i < n_top; ++i) {
                    if (tk[i - 1] >= tk[i]) {
                        is_asc = false;
                        break;
                    }
                }
                std::vector<int32_t> s_idx(n_top);
                for (int i = 0; i < n_top; ++i) {
                    const int32_t c = tk[i];
                    s_idx[i] = (c >= 0 && c < n_kv && std::isfinite(mrow[c])) ? c : INT_MAX;
                }
                if (!is_asc) {
                    std::sort(s_idx.begin(), s_idx.end());
                }
                int pos = 0;
                for (int i = 0; i < n_top; ++i) {
                    const int32_t v = s_idx[i];
                    if (v != INT_MAX && (is_asc || i == 0 || v != s_idx[i - 1])) {
                        if (pos < n_kv_max) {
                            out[pos] = v;
                        }
                        ++pos;
                    }
                }
                out_counts[list_idx] = std::min(pos, n_kv_max);
            } else if (ncols1 == 2 || ncols1 == 4) {
                const int q0 = g * ncols1;
                const int m  = std::min(ncols1, n_queries - q0);
                auto res = build_sorted_unique(seq, q0, m);
                const int cnt = std::min((int) res.size(), n_kv_max);
                for (int i = 0; i < cnt; ++i) out[i] = res[i];
                out_counts[list_idx] = cnt;
            } else {
                // Exact emulation of 2-stage Merge-Path (512 threads) for ncols1 == 8
                const int q0 = g * 8;
                const int mA = std::max(0, std::min(4, n_queries - q0));
                const int mB = std::max(0, std::min(4, n_queries - (q0 + 4)));
                const auto A = build_sorted_unique(seq, q0, mA);
                const auto B = build_sorted_unique(seq, q0 + 4, mB);
                const int lenA = (int) A.size();
                const int lenB = (int) B.size();
                const int total_in = lenA + lenB;
                const int per_thr  = (total_in + 511) >> 9;

                int write_pos = 0;
                for (int tid = 0; tid < 512; ++tid) {
                    const int diag0 = std::min(tid * per_thr, total_in);
                    const int diag1 = std::min(diag0 + per_thr, total_in);
                    int lo = std::max(0, diag0 - lenB);
                    int hi = std::min(diag0, lenA);
                    while (lo < hi) {
                        const int mid = (lo + hi + 1) >> 1;
                        const int b   = diag0 - mid;
                        if (A[mid - 1] <= B[b]) {
                            lo = mid;
                        } else {
                            hi = mid - 1;
                        }
                    }
                    int ia = lo;
                    int ib = diag0 - lo;
                    const int steps = diag1 - diag0;
                    for (int s = 0; s < steps; ++s) {
                        const bool take_a = (ia < lenA) && (ib >= lenB || A[ia] <= B[ib]);
                        if (take_a) {
                            if (write_pos < n_kv_max) out[write_pos] = A[ia];
                            ++ia;
                            ++write_pos;
                        } else {
                            const int32_t bv = B[ib++];
                            if (ia == 0 || A[ia - 1] != bv) {
                                if (write_pos < n_kv_max) out[write_pos] = bv;
                                ++write_pos;
                            }
                        }
                    }
                }
                out_counts[list_idx] = std::min(write_pos, n_kv_max);
            }
        }
    }
}

static void test_flags_and_shapes() {
    static_assert(ggml_cuda_topk_hist_direct_flag_enabled("1"), "1 must enable");
    static_assert(!ggml_cuda_topk_hist_direct_flag_enabled(nullptr), "nullptr must disable");
    static_assert(!ggml_cuda_topk_hist_direct_flag_enabled(""), "empty must disable");
    static_assert(!ggml_cuda_topk_hist_direct_flag_enabled("0"), "0 must disable");
    static_assert(!ggml_cuda_topk_hist_direct_flag_enabled("01"), "01 must disable");
    static_assert(!ggml_cuda_topk_hist_direct_flag_enabled("2"), "2 must disable");

    static_assert(ggml_cuda_topk_hist_direct_top_k_fits(100352, 1, 2048), "100K T=1");
    static_assert(ggml_cuda_topk_hist_direct_top_k_fits(97638, 2, 2048), "97K T=2");
    static_assert(ggml_cuda_topk_hist_direct_top_k_fits(262144, 4, 2048), "256K T=4");
    static_assert(ggml_cuda_topk_hist_direct_top_k_fits(1048576, 8, 2048), "1M T=8");
    static_assert(ggml_cuda_topk_hist_direct_top_k_fits(16777216, 1, 2048), "16M T=1");
    static_assert(ggml_cuda_topk_hist_direct_top_k_fits(2048, 3, 2048), "n_kv==2048 identity");
    static_assert(ggml_cuda_topk_hist_direct_top_k_fits(512, 1, 512), "n_kv<=2048 identity");
    static_assert(ggml_cuda_topk_hist_direct_top_k_fits(1, 1, 1), "n_kv==1 identity");

    static_assert(!ggml_cuda_topk_hist_direct_top_k_fits(248320, 4, 64), "small-k vocab excluded");
    static_assert(!ggml_cuda_topk_hist_direct_top_k_fits(100352, 1, 2049), "k>2048 excluded");
    static_assert(!ggml_cuda_topk_hist_direct_top_k_fits(100352, 0, 2048), "nrows==0 excluded");
    static_assert(!ggml_cuda_topk_hist_direct_top_k_fits(100352, 64, 2048), "prefill nrows excluded");
    static_assert(!ggml_cuda_topk_hist_direct_top_k_fits(1024, 1, 2048), "ncols<k excluded");
    static_assert(!ggml_cuda_topk_hist_direct_top_k_fits((1LL << 24) + 1, 1, 2048), "ncols>16M excluded");

    for (int nrows : { 1, 2, 3, 4, 8 }) {
        for (int ncols : { 4096, 100352, 262144, 1048576 }) {
            const int tc = ggml_cuda_topk_hist_direct_tile_cols(ncols, nrows);
            CHECK(tc >= 1024 && (tc % 1024) == 0, "bad tile_cols=%d for ncols=%d nrows=%d", tc, ncols, nrows);
        }
    }
    std::printf("[PASS] test_flags_and_shapes\n");
}

static void test_ord_key_monotonicity() {
    const float nan_q  = std::numeric_limits<float>::quiet_NaN();
    const float nan_s  = std::numeric_limits<float>::signaling_NaN();
    const float nan_n  = -std::numeric_limits<float>::quiet_NaN();
    const float ninf   = -std::numeric_limits<float>::infinity();
    const float pinf   = +std::numeric_limits<float>::infinity();
    const float fmax   = std::numeric_limits<float>::max();
    const float fmin   = std::numeric_limits<float>::min();
    const float fden   = std::numeric_limits<float>::denorm_min();

    CHECK(topk_hist_ord_key(nan_q) == 0u && topk_hist_ord_key(nan_s) == 0u && topk_hist_ord_key(nan_n) == 0u, "NaN -> 0u");
    CHECK((topk_hist_ord_key(ninf) >> TOPK_HIST_SHIFT) == TOPK_HIST_BIN_NINF, "-inf bin");
    CHECK((topk_hist_ord_key(pinf) >> TOPK_HIST_SHIFT) == TOPK_HIST_BIN_PINF, "+inf bin");
    CHECK(topk_hist_ord_key(-0.0f) == topk_hist_ord_key(+0.0f), "-0 == +0");

    // Verify finite floats never land in special bins 0, 7, 4088
    CHECK((topk_hist_ord_key(-fmax) >> TOPK_HIST_SHIFT) > TOPK_HIST_BIN_NINF, "-FLT_MAX > bin 7");
    CHECK((topk_hist_ord_key(+fmax) >> TOPK_HIST_SHIFT) < TOPK_HIST_BIN_PINF, "+FLT_MAX < bin 4088");

    const float ladder[] = { ninf, -fmax, -1000.0f, -1.0f, -fmin, -fden, +0.0f, +fden, +fmin, +1.0f, +1000.0f, +fmax, pinf };
    for (size_t i = 0; i + 1 < sizeof(ladder) / sizeof(ladder[0]); ++i) {
        CHECK(topk_hist_ord_key(ladder[i]) < topk_hist_ord_key(ladder[i + 1]),
              "monotonicity broken at index %zu", i);
    }
    CHECK(topk_hist_ord_key(nan_q) < topk_hist_ord_key(ninf), "NaN < -inf");
    std::printf("[PASS] test_ord_key_monotonicity\n");
}

static void check_topk_case(const char * label, const std::vector<float> & scores, int ncols, int nrows, int k,
                            int expect_eq_fits = -1) {
    for (int r = 0; r < nrows; ++r) {
        const float * row = scores.data() + (size_t) r * ncols;
        bool eq_fits = false;
        const auto got = emu_topk_hist12(row, ncols, k, &eq_fits);
        const auto ref = ref_topk_asc(row, ncols, k);
        if (expect_eq_fits >= 0) {
            CHECK((int) eq_fits == expect_eq_fits, "%s row=%d expected eq_fits=%d got=%d",
                  label, r, expect_eq_fits, (int) eq_fits);
        }
        CHECK(got == ref, "%s row=%d mismatch (ncols=%d k=%d)", label, r, ncols, k);
    }
}

static void test_topk_hist12_emulation() {
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 3.0f);

    // 1. n_kv <= 2048 identity cases
    for (int n : { 1, 17, 512, 2048 }) {
        std::vector<float> s(n * 2);
        for (float & v : s) v = norm(rng);
        check_topk_case("identity_le2048", s, n, 2, n);
    }

    // 2. Boundary widths & diverse k
    for (int n : { 2049, 2050, 4095, 4096, 4097, 8193 }) {
        std::vector<float> s(n * 2);
        for (float & v : s) v = norm(rng);
        check_topk_case("boundary_k2048", s, n, 2, 2048);
        check_topk_case("boundary_k65", s, n, 2, 65);
        check_topk_case("boundary_k1024", s, n, 2, 1024);
    }

    // 3. Realistic Nano 100K (97,638 ragged %4==2 and 100,352) across T=1,2,3,4,8 with causal -inf tail
    for (int n : { 97638, 100352 }) {
        const int nrows = (n == 97638) ? 3 : 4;
        std::vector<float> s((size_t) nrows * n);
        for (int r = 0; r < nrows; ++r) {
            const int causal_end = n - (nrows - 1 - r) * 13 - 7;
            for (int c = 0; c < n; ++c) {
                s[(size_t) r * n + c] = (c < causal_end) ? norm(rng) : -INFINITY;
            }
        }
        check_topk_case("nano_100k", s, n, nrows, 2048, 1);
    }

    // 4. Deep 256K (262,144) and 1M+ (1,048,576 and 1,050,003 ragged)
    {
        const int n = 262144;
        std::vector<float> s((size_t) 2 * n);
        for (float & v : s) v = norm(rng);
        check_topk_case("deep_256k", s, n, 2, 2048);
    }
    {
        const int n = 1048576;
        std::vector<float> s(n);
        for (float & v : s) v = norm(rng);
        check_topk_case("deep_1m", s, n, 1, 2048);
    }
    {
        // 1M+ with exact ties across cols > 2^20 (forces 3rd 10-bit col pass shift=20!)
        const int n = 1050003;
        std::vector<float> s(n, -10.0f);
        for (int i = 0; i < 1500; ++i) s[(i * 697) % n] = 10.0f;
        // 3000 ties at value 5.0f spanning [0 .. 1,050,002] (fits EQ_CAP=16384!)
        for (int i = 0; i < 3000; ++i) {
            const int c = (int) ((int64_t) i * 349 % n);
            if (s[c] < 5.0f) s[c] = 5.0f;
        }
        check_topk_case("deep_1m_plus_ties_col_pass20", s, n, 1, 2048, 1);
    }

    // 5. Heavy ties within EQ_CAP (eq_fits == true) + -0.0f vs +0.0f ties
    {
        const int n = 100352;
        std::vector<float> s(n, -100.0f);
        for (int i = 0; i < 1000; ++i) s[i * 97] = 2.0f;
        for (int i = 0; i < 5000; ++i) {
            const int c = (i * 19 + 3) % n;
            if (s[c] < 0.0f) s[c] = (i & 1) ? -0.0f : +0.0f;
        }
        check_topk_case("ties_neg_pos_zero_eq_fits", s, n, 1, 2048, 1);
    }

    // 6. Boundary overflow (!eq_fits): 50,000 elements in same 12-bit bin (mix of sub-values + exact ties!)
    {
        const int n = 100352;
        std::vector<float> s(n, -INFINITY);
        for (int i = 0; i < 500; ++i) s[i * 199] = 100.0f; // bin > b_thresh
        // Put 50,000 elements in [1.0f, 1.125f) (all same top-12-bit bin!)
        for (int i = 0; i < 50000; ++i) {
            const int c = (i * 2 + 1) % n;
            if (s[c] < 0.0f) {
                if (i % 100 == 0) s[c] = 1.09f;       // > thresh_key inside same 12-bit bin
                else if (i % 5 == 0) s[c] = 1.05f;    // exact tie at thresh_key
                else s[c] = 1.01f;                    // < thresh_key
            }
        }
        check_topk_case("overflow_eq_cap_mixed_subkeys_and_ties", s, n, 1, 2048, 0);
    }

    // 7. Early-position causal mask: 500 finite + 99,852 -INFINITY (b_thresh == 7, !eq_fits)
    {
        const int n = 100352;
        std::vector<float> s(n, -INFINITY);
        for (int i = 0; i < 500; ++i) s[i] = norm(rng);
        check_topk_case("early_causal_ninf_overflow", s, n, 1, 2048, 0);
    }

    // 8. Extreme constant/special rows: all -inf, all +inf, all NaN, mixed NaN + -inf + -0/+0
    {
        const int n = 32768;
        check_topk_case("all_ninf", std::vector<float>(n, -INFINITY), n, 1, 2048, 0);
        check_topk_case("all_pinf", std::vector<float>(n, +INFINITY), n, 1, 2048, 0);
        check_topk_case("all_nan",  std::vector<float>(n, std::numeric_limits<float>::quiet_NaN()), n, 1, 2048, 0);

        std::vector<float> mix(n, std::numeric_limits<float>::quiet_NaN());
        for (int i = 0; i < 1200; ++i) mix[i * 23] = -INFINITY;
        for (int i = 0; i < 100; ++i)  mix[i * 31 + 1] = -0.0f;
        for (int i = 0; i < 100; ++i)  mix[i * 31 + 2] = +0.0f;
        // 31,368 NaNs > EQ_CAP=16384 -> streaming fallback (eq_fits == 0)
        check_topk_case("mixed_nan_ninf_zeros_overflow", mix, n, 1, 2048, 0);

        const int n_fit = 8192;
        std::vector<float> mix_fit(n_fit, std::numeric_limits<float>::quiet_NaN());
        for (int i = 0; i < 1200; ++i) mix_fit[i * 6] = -INFINITY;
        for (int i = 0; i < 100; ++i)  mix_fit[i * 7 + 1] = -0.0f;
        for (int i = 0; i < 100; ++i)  mix_fit[i * 7 + 2] = +0.0f;
        // ~6,792 NaNs <= EQ_CAP=16384 -> eq_fits == 1
        check_topk_case("mixed_nan_ninf_zeros_eq_fits", mix_fit, n_fit, 1, 2048, 1);
    }

    // 9. Exact boundary fit fast path (count_eq == rem_eq && eq_fits)
    {
        const int n = 16384;
        std::vector<float> s(n, -10.0f);
        for (int i = 0; i < 1000; ++i) s[i * 13] = 50.0f;
        int placed = 0;
        for (int i = 0; i < n && placed < 1048; ++i) {
            if (s[i] < 0.0f) {
                s[i] = 10.0f;
                ++placed;
            }
        }
        check_topk_case("exact_count_eq_equals_rem_eq", s, n, 1, 2048, 1);
    }

    std::printf("[PASS] test_topk_hist12_emulation (incl. 100K, 256K, 1M+, ties, NaN/-Inf/+Inf, EQ_CAP overflow)\n");
}

static void test_direct_sparse_indices_emulation() {
    std::mt19937 rng(1234);

    auto run_case = [&](const char * label, int n_kv, int n_queries, int n_top, int n_seqs,
                        int m1, int m3, int ncols1, int n_kv_max, bool scramble_topk, bool all_masked) {
        std::vector<float> orig_mask((size_t) m3 * m1 * n_kv, 0.0f);
        for (int s = 0; s < m3; ++s) {
            for (int q = 0; q < m1; ++q) {
                const int valid_end = all_masked ? 0 : std::max(1, n_kv - (q * 17 + s * 31 + 5));
                for (int c = valid_end; c < n_kv; ++c) {
                    orig_mask[((size_t) s * m1 + q) * n_kv + c] = -INFINITY;
                }
            }
        }

        std::vector<int32_t> top_k((size_t) n_seqs * n_queries * n_top);
        std::uniform_int_distribution<int> dist(0, n_kv - 1);
        for (int s = 0; s < n_seqs; ++s) {
            for (int q = 0; q < n_queries; ++q) {
                int32_t * tk = top_k.data() + ((size_t) s * n_queries + q) * n_top;
                // Shared base + per-query perturbation so multi-query unions have realistic heavy overlap
                std::vector<int32_t> picks;
                picks.reserve(n_top);
                for (int i = 0; i < n_top; ++i) {
                    if (i < n_top / 2) {
                        picks.push_back((i * 37 + s * 11) % n_kv);
                    } else {
                        picks.push_back(dist(rng));
                    }
                }
                if (!scramble_topk) {
                    std::sort(picks.begin(), picks.end());
                    picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
                    while ((int) picks.size() < n_top) {
                        int cand = dist(rng);
                        picks.push_back(cand);
                    }
                    std::sort(picks.begin(), picks.end());
                    // Make strictly ascending
                    for (int i = 1; i < n_top; ++i) {
                        if (picks[i] <= picks[i - 1]) {
                            picks[i] = std::min(n_kv - 1, picks[i - 1] + 1);
                        }
                    }
                    // Rebuild strictly unique ascending if clipped at n_kv-1
                    std::sort(picks.begin(), picks.end());
                    picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
                    for (int c = 0; (int) picks.size() < n_top && c < n_kv; ++c) {
                        if (!std::binary_search(picks.begin(), picks.end(), c)) {
                            picks.push_back(c);
                            std::sort(picks.begin(), picks.end());
                        }
                    }
                } else {
                    // Intentionally unsorted + duplicates + out-of-range sentinels
                    if (n_top >= 4) {
                        picks[0] = -1;
                        picks[1] = n_kv;
                        picks[2] = picks[3];
                    }
                }
                std::memcpy(tk, picks.data(), (size_t) n_top * sizeof(int32_t));
            }
        }

        std::vector<int32_t> ref_idx, ref_cnt, got_idx, got_cnt;
        ref_sparse_indices(orig_mask, top_k, n_kv, n_queries, n_top, n_seqs, m1, m3, ncols1, n_kv_max, ref_idx, ref_cnt);
        emu_direct_sparse_indices(orig_mask, top_k, n_kv, n_queries, n_top, n_seqs, m1, m3, ncols1, n_kv_max, got_idx, got_cnt);

        CHECK(got_cnt == ref_cnt, "%s counts mismatch", label);
        CHECK(got_idx == ref_idx, "%s indices mismatch", label);
    };

    // ncols1 = 1 (Nano T=1..4) — sorted fast path & unsorted/duplicate/OOB fallback, multi-seq, broadcast mask
    run_case("nc1_T1_100k",         100352, 1, 2048, 1, 1, 1, 1, 2048, false, false);
    run_case("nc1_T2_97k_ragged",    97638, 2, 2048, 1, 2, 1, 1, 2048, false, false);
    run_case("nc1_T4_256k_2seq",    262144, 4, 2048, 2, 4, 2, 1, 2048, false, false);
    run_case("nc1_T2_100k_unsorted",100352, 2, 2048, 1, 2, 1, 1, 2048, true,  false);
    run_case("nc1_T2_bcast_mask",    32768, 2, 512,  2, 1, 1, 1, 512,  false, false);
    run_case("nc1_T2_all_masked",    32768, 2, 2048, 1, 2, 1, 1, 2048, false, true);
    run_case("nc1_T2_trunc_kvmax",   32768, 2, 2048, 1, 2, 1, 1, 1024, false, false);

    // ncols1 = 2, 4, 8 (Nano T=5..8 & wide tiles, incl. OOB partial groups and Merge-Path!)
    run_case("nc2_T3_oob",           65536, 3, 2048, 1, 3, 1, 2, 4096, false, false);
    run_case("nc4_T7_oob",           65536, 7, 2048, 1, 7, 1, 4, 8192, false, false);
    run_case("nc8_T5_mergepath",    100352, 5, 2048, 1, 5, 1, 8, 16384, false, false);
    run_case("nc8_T8_mergepath",    100352, 8, 2048, 1, 8, 1, 8, 16384, false, false);
    run_case("nc8_T8_trunc_4096",   100352, 8, 2048, 1, 8, 1, 8, 4096,  true,  false);
    run_case("nc8_T8_all_masked",    32768, 8, 2048, 1, 8, 1, 8, 16384, false, true);
    run_case("nc8_T9_2grp_2seq",     65536, 9, 1024, 2, 9, 2, 8, 8192,  false, false);

    std::printf("[PASS] test_direct_sparse_indices_emulation (ncols1=1,2,4,8 incl. Merge-Path, unsorted, OOB, all-masked)\n");
}

static void test_real_cgraph_matcher() {
    ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr, "ggml_init failed");

    const int64_t n_kv   = 100352;
    const int64_t n_top  = 2048;
    const int64_t dk     = 256;
    const int64_t n_h    = 16;
    const int64_t n_h_kv = 2;

    for (int T : { 1, 2, 3, 4, 5, 8 }) {
        ggml_tensor * Q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dk, T, n_h, 1);
        ggml_tensor * K     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dk, n_kv, n_h_kv, 1);
        ggml_tensor * V     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dk, n_kv, n_h_kv, 1);
        ggml_tensor * mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, T, 1, 1);
        ggml_tensor * score = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_kv, T, 1, 1);

        ggml_tensor * top_k = ggml_top_k(ctx, score, n_top);
        ggml_tensor * tk_4d = ggml_reshape_4d(ctx, top_k, n_top, T, 1, 1);
        ggml_tensor * sel   = ggml_top_k_mask(ctx, mask, tk_4d, nullptr, nullptr, nullptr);
        ggml_tensor * fa    = ggml_flash_attn_ext(ctx, Q, K, V, sel, 1.0f / 16.0f, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(fa, (int32_t) n_top);

        const ggml_tensor * m_sel = nullptr;
        const ggml_tensor * m_orig = nullptr;
        const ggml_tensor * m_tk = nullptr;
        CHECK(ggml_cuda_topk_hist_direct_match_fa_mask(fa, &m_sel, &m_orig, &m_tk),
              "real Nano DSA topology failed to match at T=%d", T);
        CHECK(m_sel == sel && m_orig == mask && m_tk == tk_4d,
              "matched tensors mismatch at T=%d", T);

        // Adversarial 1: sampler_tool op_params[0] != 0 must be rejected
        sel->op_params[0] = 1;
        CHECK(!ggml_cuda_topk_hist_direct_match_fa_mask(fa, nullptr, nullptr, nullptr),
              "sampler_tool op_params[0]!=0 must reject");
        sel->op_params[0] = 0;

        // Adversarial 2: extra score filter (src[2] != nullptr) must be rejected
        sel->src[2] = score;
        CHECK(!ggml_cuda_topk_hist_direct_match_fa_mask(fa, nullptr, nullptr, nullptr),
              "top_k_mask with score filter must reject");
        sel->src[2] = nullptr;

        // Adversarial 3: n_kv_max == 0 must be rejected
        ggml_flash_attn_ext_set_n_kv_max(fa, 0);
        CHECK(!ggml_cuda_topk_hist_direct_match_fa_mask(fa, nullptr, nullptr, nullptr),
              "n_kv_max==0 must reject");
        ggml_flash_attn_ext_set_n_kv_max(fa, (int32_t) n_top);

        // Adversarial 4: k > 2048 must be rejected
        ggml_tensor * big_tk  = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2049, T, 1, 1);
        ggml_tensor * big_sel = ggml_top_k_mask(ctx, mask, big_tk, nullptr, nullptr, nullptr);
        ggml_tensor * big_fa  = ggml_flash_attn_ext(ctx, Q, K, V, big_sel, 1.0f / 16.0f, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(big_fa, 2049);
        CHECK(!ggml_cuda_topk_hist_direct_match_fa_mask(big_fa, nullptr, nullptr, nullptr),
              "k=2049 must reject");

        // Adversarial 5: non-TOP_K_MASK plain mask must be rejected
        ggml_tensor * plain_fa = ggml_flash_attn_ext(ctx, Q, K, V, mask, 1.0f / 16.0f, 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(plain_fa, (int32_t) n_top);
        CHECK(!ggml_cuda_topk_hist_direct_match_fa_mask(plain_fa, nullptr, nullptr, nullptr),
              "plain mask without TOP_K_MASK must reject");
    }

    ggml_free(ctx);
    std::printf("[PASS] test_real_cgraph_matcher (T=1..8 + 5 adversarial rejections)\n");
}

int main() {
    test_flags_and_shapes();
    test_ord_key_monotonicity();
    test_topk_hist12_emulation();
    test_direct_sparse_indices_emulation();
    test_real_cgraph_matcher();
    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL TOPK_HIST_DIRECT CPU/HOST-EMU TESTS PASSED\n");
    return 0;
}
