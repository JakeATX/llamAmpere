// Pure-CPU & host-emulation verification harness for the DSA prefill indexer path
// (causal dead-tile skipping mrange, sub-tiled score+top-k + 1-bit packed selection mask,
// and batched 11-bit / 12-bit histogram radix top-2048 with exact lowest-column tie-breaking).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-top-k-mr.h"
#include "topk-hist-direct-common.h"

#include <algorithm>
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

// Exact CPU reference matching stable descending sort over (topk_hist_ord_key, -col),
// returning the k winning column indices in strictly ascending column order.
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

// Host emulation of the extended 11-bit histogram + in-SMEM radix-select Top-K kernel (k <= 2048, HAS_MASK).
static std::vector<int32_t> emu_hist11_topk(
        const float * row, int ncols, int k, bool has_mask, int raw_lo, int raw_hi, bool * out_eq_fits = nullptr) {
    constexpr uint32_t KEY_NINF = 0x007fffffu;
    constexpr int      BINS     = 2048;
    constexpr int      EQ_CAP   = 2048;

    std::vector<int32_t> out(k, -1);
    const int lo   = has_mask ? std::max(0, std::min(ncols, raw_lo)) : 0;
    const int hi   = has_mask ? std::max(lo, std::min(ncols, raw_hi)) : ncols;
    const int span = hi - lo;

    if (k == ncols || span == 0) {
        std::iota(out.begin(), out.end(), 0);
        if (out_eq_fits) *out_eq_fits = true;
        return out;
    }

    int32_t s_hist[BINS] = {};
    uint32_t lmin = 0xffffffffu;
    uint32_t lmax = 0u;
    int tot_gt  = 0;
    int tot_eq  = 0;
    int tot_nan = 0;

    for (int c = lo; c < hi; ++c) {
        const uint32_t key = topk_hist_ord_key(row[c]);
        lmin = std::min(lmin, key);
        lmax = std::max(lmax, key);
        if (has_mask) {
            tot_gt  += (key > KEY_NINF) ? 1 : 0;
            tot_eq  += (key == KEY_NINF) ? 1 : 0;
            tot_nan += (key == 0u) ? 1 : 0;
        }
        s_hist[key >> 21]++;
    }

    if (has_mask && tot_gt < k) {
        const int need_ninf     = k - tot_gt;
        const int take_pre      = std::min(lo, need_ninf);
        const int rem1          = need_ninf - take_pre;
        const int take_mid_ninf = std::min(tot_eq, rem1);
        const int rem2          = rem1 - take_mid_ninf;
        const int take_suf      = std::min(ncols - hi, rem2);
        const int need_nan      = rem2 - take_suf;

        int pos = 0;
        for (int i = 0; i < take_pre; ++i) {
            out[pos++] = i;
        }
        int mid_eq_seen = 0;
        int nan_seen    = 0;
        for (int c = lo; c < hi; ++c) {
            const uint32_t key = topk_hist_ord_key(row[c]);
            if (key > KEY_NINF) {
                out[pos++] = c;
            } else if (key == KEY_NINF) {
                if (mid_eq_seen < take_mid_ninf) {
                    out[pos++] = c;
                }
                ++mid_eq_seen;
            } else if (key == 0u) {
                if (nan_seen < need_nan) {
                    out[pos++] = c;
                }
                ++nan_seen;
            }
        }
        for (int i = 0; i < take_suf; ++i) {
            out[pos++] = hi + i;
        }
        if (out_eq_fits) *out_eq_fits = true;
        return out;
    }

    if (lmin == lmax) {
        for (int i = 0; i < k; ++i) {
            out[i] = lo + i;
        }
        if (out_eq_fits) *out_eq_fits = true;
        return out;
    }

    int b_thresh = -1, rem_eq = 0, count_eq = 0;
    {
        int above = 0;
        for (int b = BINS - 1; b >= 0; --b) {
            const int h = s_hist[b];
            if (above < k && above + h >= k) {
                b_thresh = b;
                rem_eq   = k - above;
                count_eq = h;
                break;
            }
            above += h;
        }
    }

    const bool eq_fits     = (count_eq <= EQ_CAP);
    const bool take_all_eq = (count_eq == rem_eq);
    if (out_eq_fits) *out_eq_fits = eq_fits;

    if (eq_fits) {
        std::vector<int32_t>  s_out;
        std::vector<uint32_t> s_eq_key;
        std::vector<int32_t>  s_eq_col;
        s_out.reserve(k);
        for (int c = hi - 1; c >= lo; --c) { // reverse scan stresses tie-breaking
            const uint32_t key = topk_hist_ord_key(row[c]);
            const int bin = (int) (key >> 21);
            if (take_all_eq ? (bin >= b_thresh) : (bin > b_thresh)) {
                s_out.push_back(c);
            } else if (!take_all_eq && bin == b_thresh) {
                s_eq_key.push_back(key);
                s_eq_col.push_back(c);
            }
        }
        if (!take_all_eq) {
            uint32_t prefix = (uint32_t) b_thresh << 21;
            uint32_t pmask  = 0xffe00000u;
            int      rank   = rem_eq;
            int      done   = 0;
            constexpr int      pass_shifts[3] = { 13, 5, 0 };
            constexpr uint32_t pass_masks[3]  = { 0xffu, 0xffu, 0x1fu };
            for (int pass = 0; pass < 3; ++pass) {
                int32_t rad[256] = {};
                for (int i = 0; i < count_eq; ++i) {
                    if ((s_eq_key[i] & pmask) == prefix) {
                        rad[(s_eq_key[i] >> pass_shifts[pass]) & pass_masks[pass]]++;
                    }
                }
                int above = 0;
                for (int b = 255; b >= 0; --b) {
                    const int h = rad[b];
                    if (above < rank && above + h >= rank) {
                        prefix |= ((uint32_t) b << pass_shifts[pass]);
                        pmask  |= (pass_masks[pass] << pass_shifts[pass]);
                        done    = (h == rank - above) ? 1 : 0;
                        rank    = rank - above;
                        break;
                    }
                    above += h;
                }
                if (done) break;
            }
            uint32_t col_prefix = 0u, col_pmask = 0u;
            if (!done) {
                int col_rank = rank;
                for (int pass = 0; pass < 3; ++pass) {
                    const int shift = 16 - 8 * pass;
                    int32_t rad[256] = {};
                    for (int i = 0; i < count_eq; ++i) {
                        const uint32_t col = (uint32_t) s_eq_col[i];
                        if ((s_eq_key[i] & pmask) == prefix && (col & col_pmask) == col_prefix) {
                            rad[(col >> shift) & 0xffu]++;
                        }
                    }
                    int below = 0, cdone = 0;
                    for (int b = 0; b < 256; ++b) {
                        const int h = rad[b];
                        if (below < col_rank && below + h >= col_rank) {
                            col_prefix |= ((uint32_t) b << shift);
                            col_pmask  |= (0xffu << shift);
                            cdone       = (h == col_rank - below) ? 1 : 0;
                            col_rank    = col_rank - below;
                            break;
                        }
                        below += h;
                    }
                    if (cdone) break;
                }
            }
            for (int i = 0; i < count_eq; ++i) {
                const uint32_t mk  = s_eq_key[i] & pmask;
                const uint32_t col = (uint32_t) s_eq_col[i];
                if (mk > prefix || (mk == prefix && (done || ((col & col_pmask) <= col_prefix)))) {
                    s_out.push_back(s_eq_col[i]);
                }
            }
        }
        std::sort(s_out.begin(), s_out.end());
        return s_out;
    }

    // !eq_fits streaming fallback over [lo, hi)
    uint32_t prefix = (uint32_t) b_thresh << 21;
    uint32_t pmask  = 0xffe00000u;
    int      rank   = rem_eq;
    constexpr int      pass_shifts[3] = { 13, 5, 0 };
    constexpr uint32_t pass_masks[3]  = { 0xffu, 0xffu, 0x1fu };
    for (int pass = 0; pass < 3; ++pass) {
        int32_t rad[256] = {};
        for (int c = lo; c < hi; ++c) {
            const uint32_t key = topk_hist_ord_key(row[c]);
            if ((key & pmask) == prefix) {
                rad[(key >> pass_shifts[pass]) & pass_masks[pass]]++;
            }
        }
        int above = 0, done = 0;
        for (int b = 255; b >= 0; --b) {
            const int h = rad[b];
            if (above < rank && above + h >= rank) {
                prefix |= ((uint32_t) b << pass_shifts[pass]);
                pmask  |= (pass_masks[pass] << pass_shifts[pass]);
                done    = (h == rank - above) ? 1 : 0;
                rank    = rank - above;
                break;
            }
            above += h;
        }
        if (done) break;
    }
    std::vector<int32_t> s_out;
    s_out.reserve(k);
    int eq_seen = 0;
    for (int c = lo; c < hi; ++c) {
        const uint32_t mk = topk_hist_ord_key(row[c]) & pmask;
        if (mk > prefix) {
            s_out.push_back(c);
        } else if (mk == prefix) {
            if (eq_seen < rank) {
                s_out.push_back(c);
            }
            ++eq_seen;
        }
    }
    return s_out;
}

// Host emulation of multi-CTA 12-bit histogram Top-K with mrange dead-tile skipping (topk-hist-direct.cu).
static std::vector<int32_t> emu_hist12_mrange_topk(
        const float * row, int ncols, int k, int raw_lo, int raw_hi, int * out_skipped_count_tiles = nullptr) {
    if (ncols == k) {
        std::vector<int32_t> id(k);
        std::iota(id.begin(), id.end(), 0);
        return id;
    }
    const int lo = std::max(0, std::min(ncols, raw_lo));
    const int hi = std::max(lo, std::min(ncols, raw_hi));
    const int tile_cols = ggml_cuda_topk_hist_direct_tile_cols(ncols, 1);
    const int n_tiles   = (ncols + tile_cols - 1) / tile_cols;

    int skipped = 0;
    std::vector<int32_t> g_hist(TOPK_HIST_BINS, 0);
    for (int t = 0; t < n_tiles; ++t) {
        const int c0 = t * tile_cols;
        const int c1 = std::min(ncols, c0 + tile_cols);
        const int l0 = std::max(c0, lo);
        const int l1 = std::min(c1, hi);
        if (l0 >= l1) {
            g_hist[TOPK_HIST_BIN_NINF] += (c1 - c0);
            ++skipped;
            continue;
        }
        const int dead_n = (c1 - c0) - (l1 - l0);
        for (int c = l0; c < l1; ++c) {
            g_hist[topk_hist_ord_key(row[c]) >> TOPK_HIST_SHIFT]++;
        }
        if (dead_n > 0) {
            g_hist[TOPK_HIST_BIN_NINF] += dead_n;
        }
    }
    if (out_skipped_count_tiles) {
        *out_skipped_count_tiles = skipped;
    }

    int b_thresh = -1, n_gt = 0, rem_eq = 0, count_eq = 0;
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

    std::vector<int32_t>  s_out;
    std::vector<uint32_t> eq_key;
    std::vector<int32_t>  eq_col;
    s_out.reserve(k);

    if (!(n_gt == 0 && !eq_fits)) {
        for (int t = n_tiles - 1; t >= 0; --t) {
            const int c0 = t * tile_cols;
            const int c1 = std::min(ncols, c0 + tile_cols);
            int l0 = c0, l1 = c1;
            if (b_thresh > TOPK_HIST_BIN_NINF) {
                l0 = std::max(c0, lo);
                l1 = std::min(c1, hi);
                if (l0 >= l1) continue;
            }
            for (int c = l1 - 1; c >= l0; --c) {
                const uint32_t key = topk_hist_ord_key(row[c]);
                const int bin = (int) (key >> TOPK_HIST_SHIFT);
                if (bin > b_thresh) {
                    s_out.push_back(c);
                } else if (bin == b_thresh && eq_fits) {
                    eq_key.push_back(key);
                    eq_col.push_back(c);
                }
            }
        }
    }

    if (count_eq == rem_eq && eq_fits) {
        for (int i = 0; i < rem_eq; ++i) {
            s_out.push_back(eq_col[i]);
        }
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
                int32_t rad[1024] = {};
                for (int i = 0; i < n_scan; ++i) {
                    const uint32_t key = eq_fits ? eq_key[i] : topk_hist_ord_key(row[i]);
                    if ((key & pmask) == prefix) {
                        rad[(key >> shift) & 0x3ffu]++;
                    }
                }
                int above = 0;
                for (int b = 1023; b >= 0; --b) {
                    const int h = rad[b];
                    if (above < rank && above + h >= rank) {
                        prefix |= ((uint32_t) b << shift);
                        pmask  |= (0x3ffu << shift);
                        done    = (h == rank - above) ? 1 : 0;
                        rank    = rank - above;
                        break;
                    }
                    above += h;
                }
                if (done) break;
            }
        }
        if (eq_fits) {
            uint32_t col_prefix = 0u, col_pmask = 0u;
            if (!done) {
                int col_rank = rank;
                const int start_shift = (ncols > (1 << 20)) ? 20 : ((ncols > (1 << 10)) ? 10 : 0);
                for (int shift = start_shift; shift >= 0; shift -= 10) {
                    int32_t rad[1024] = {};
                    for (int i = 0; i < n_scan; ++i) {
                        const uint32_t col = (uint32_t) eq_col[i];
                        if ((eq_key[i] & pmask) == prefix && (col & col_pmask) == col_prefix) {
                            rad[(col >> shift) & 0x3ffu]++;
                        }
                    }
                    int below = 0, cdone = 0;
                    for (int b = 0; b < 1024; ++b) {
                        const int h = rad[b];
                        if (below < col_rank && below + h >= col_rank) {
                            col_prefix |= ((uint32_t) b << shift);
                            col_pmask  |= (0x3ffu << shift);
                            cdone       = (h == col_rank - below) ? 1 : 0;
                            col_rank    = col_rank - below;
                            break;
                        }
                        below += h;
                    }
                    if (cdone) break;
                }
            }
            for (int i = 0; i < n_scan; ++i) {
                const uint32_t mk  = eq_key[i] & pmask;
                const uint32_t col = (uint32_t) eq_col[i];
                if (mk > prefix || (mk == prefix && (done || ((col & col_pmask) <= col_prefix)))) {
                    s_out.push_back(eq_col[i]);
                }
            }
        } else {
            int ties_seen = 0;
            for (int c = 0; c < ncols && (int) s_out.size() < k; ++c) {
                const uint32_t key = topk_hist_ord_key(row[c]);
                if ((int) (key >> TOPK_HIST_SHIFT) != b_thresh) continue;
                const uint32_t mk = key & pmask;
                if (mk > prefix) {
                    s_out.push_back(c);
                } else if (mk == prefix) {
                    if (done || ties_seen < rank) {
                        s_out.push_back(c);
                    }
                    ++ties_seen;
                }
            }
        }
    }
    std::sort(s_out.begin(), s_out.end());
    return s_out;
}

// Test 1: End-to-end ggml_gallocr + ggml_backend_cpu comparison between:
//   (A) Untiled dense F16 mask -> ggml_lightning_indexer -> ggml_top_k -> ggml_top_k_mask
//   (B) Sub-tiled mrange -> ggml_lightning_indexer -> ggml_top_k -> ggml_set_inplace -> ggml_top_k_mask_packed_mrange
// Verifies 0 bit differences AND proves gallocr buffer shrinks with sub-tiling!
static void test_end_to_end_subtiled_cpu(
        int64_t n_kv, int64_t n_tok_s, int64_t n_stream, int64_t idx_tile, int64_t n_top_k, int64_t pos0, bool check_mem_ratio) {
    constexpr int64_t D = 128;
    constexpr int64_t H = 4;

    std::mt19937 rng((uint32_t) (n_kv * 31 + n_tok_s * 17 + pos0 * 7 + n_stream * 3));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> q_data((size_t) D * H * n_tok_s * n_stream);
    std::vector<float> k_data((size_t) D * 1 * n_kv * n_stream);
    std::vector<float> w_data((size_t) H * n_tok_s * n_stream);
    for (float & v : q_data) v = dist(rng);
    for (float & v : k_data) v = dist(rng);
    for (float & v : w_data) v = dist(rng) * 0.5f + 0.5f;

    // Build exact causal mrange [0, hi) and matching dense F16 mask for arbitrary pos0 >= 0.
    std::vector<int32_t> mrange_data((size_t) 2 * n_tok_s * n_stream);
    std::vector<ggml_fp16_t> mask_f16_data((size_t) n_kv * n_tok_s * n_stream);
    const ggml_fp16_t f16_keep = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t f16_drop = ggml_fp32_to_fp16(-INFINITY);
    for (int64_t s = 0; s < n_stream; ++s) {
        const int64_t s_pos0 = pos0 + s * 17; // different per-stream base positions
        for (int64_t t = 0; t < n_tok_s; ++t) {
            const int64_t hi = std::min<int64_t>(n_kv, std::max<int64_t>(0, s_pos0 + t + 1));
            mrange_data[2 * (size_t) (s * n_tok_s + t) + 0] = 0;
            mrange_data[2 * (size_t) (s * n_tok_s + t) + 1] = (int32_t) hi;
            ggml_fp16_t * mrow = mask_f16_data.data() + (size_t) (s * n_tok_s + t) * n_kv;
            for (int64_t c = 0; c < n_kv; ++c) {
                mrow[c] = (c < hi) ? f16_keep : f16_drop;
            }
        }
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr, "cpu backend init failed");
    ggml_backend_cpu_set_n_threads(cpu, 4);

    size_t untiled_buf_bytes = 0;
    std::vector<ggml_fp16_t> ref_sel((size_t) n_kv * n_tok_s * n_stream);
    {
        // (A) Untiled reference graph
        const size_t ctx_size = ggml_tensor_overhead() * 128 + ggml_graph_overhead();
        std::vector<uint8_t> buf(ctx_size);
        ggml_init_params ip = { ctx_size, buf.data(), true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph(ctx);

        ggml_tensor * iq   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, n_tok_s, n_stream);
        ggml_tensor * ik   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, n_kv, n_stream);
        ggml_tensor * iw   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, n_tok_s, 1, n_stream);
        ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_tok_s, 1, n_stream);
        ggml_set_input(iq); ggml_set_input(ik); ggml_set_input(iw); ggml_set_input(mask);

        ggml_tensor * score = ggml_lightning_indexer(ctx, iq, ik, iw, mask);
        ggml_tensor * top_k = ggml_top_k(ctx, score, (int) n_top_k);
        ggml_tensor * sel   = ggml_top_k_mask(ctx, mask, top_k, nullptr, nullptr, nullptr);
        ggml_set_output(sel);
        ggml_build_forward_expand(gf, sel);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(allocr, gf), "untiled alloc failed");
        untiled_buf_bytes = ggml_gallocr_get_buffer_size(allocr, 0);

        ggml_backend_tensor_set(iq, q_data.data(), 0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(ik, k_data.data(), 0, k_data.size() * sizeof(float));
        ggml_backend_tensor_set(iw, w_data.data(), 0, w_data.size() * sizeof(float));
        ggml_backend_tensor_set(mask, mask_f16_data.data(), 0, mask_f16_data.size() * sizeof(ggml_fp16_t));

        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "untiled compute failed");
        ggml_backend_tensor_get(sel, ref_sel.data(), 0, ref_sel.size() * sizeof(ggml_fp16_t));

        ggml_gallocr_free(allocr);
        ggml_free(ctx);
    }

    size_t tiled_buf_bytes = 0;
    std::vector<uint32_t> act_sel((size_t) (n_kv / 32) * n_tok_s * n_stream);
    {
        // (B) Sub-tiled mrange + radix-hint top-k + packed 1-bit selection mask graph
        const size_t n_tiles  = (size_t) ((n_tok_s + idx_tile - 1) / idx_tile);
        const size_t ctx_size = ggml_tensor_overhead() * (64 + n_tiles * 16) + ggml_graph_overhead_custom(4096, false);
        std::vector<uint8_t> buf(ctx_size);
        ggml_init_params ip = { ctx_size, buf.data(), true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 4096, false);

        ggml_tensor * iq     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, n_tok_s, n_stream);
        ggml_tensor * ik     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, n_kv, n_stream);
        ggml_tensor * iw     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, n_tok_s, 1, n_stream);
        ggml_tensor * mrange = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, n_tok_s, 1, n_stream);
        ggml_set_input(iq); ggml_set_input(ik); ggml_set_input(iw); ggml_set_input(mrange);

        ggml_tensor * top_k = nullptr;
        if (n_tok_s > idx_tile) {
            top_k = ggml_fill_inplace(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_top_k, n_tok_s, 1, n_stream), 0.0f);
            for (int64_t t0 = 0; t0 < n_tok_s; t0 += idx_tile) {
                const int64_t tt = std::min<int64_t>(idx_tile, n_tok_s - t0);
                ggml_tensor * iq_t = ggml_view_4d(ctx, iq, D, H, tt, n_stream,
                        iq->nb[1], iq->nb[2], iq->nb[3], t0 * iq->nb[2]);
                ggml_tensor * iw_t = ggml_view_4d(ctx, iw, H, tt, 1, n_stream,
                        iw->nb[1], iw->nb[2], iw->nb[3], t0 * iw->nb[1]);
                ggml_tensor * mk_t = ggml_view_4d(ctx, mrange, 2, tt, 1, n_stream,
                        mrange->nb[1], mrange->nb[2], mrange->nb[3], t0 * mrange->nb[1]);
                ggml_tensor * sc_t = ggml_lightning_indexer(ctx, iq_t, ik, iw_t, mk_t);
                ggml_tensor * tk_t = ggml_top_k(ctx, sc_t, (int) n_top_k);
                ggml_top_k_radix_hint(tk_t);
                CHECK(tk_t->op_params[1] == 1, "radix hint not set");
                top_k = ggml_set_inplace(ctx, top_k, tk_t, top_k->nb[1], top_k->nb[2], top_k->nb[3], t0 * top_k->nb[1]);
                ggml_build_forward_expand(gf, top_k);
            }
        } else {
            ggml_tensor * score = ggml_lightning_indexer(ctx, iq, ik, iw, mrange);
            top_k = ggml_top_k(ctx, score, (int) n_top_k);
            ggml_top_k_radix_hint(top_k);
        }

        ggml_tensor * sel = ggml_top_k_mask_packed_mrange(ctx, mrange, top_k, n_kv);
        ggml_set_output(sel);
        ggml_build_forward_expand(gf, sel);

        ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(allocr, gf), "sub-tiled alloc failed");
        tiled_buf_bytes = ggml_gallocr_get_buffer_size(allocr, 0);

        ggml_backend_tensor_set(iq, q_data.data(), 0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(ik, k_data.data(), 0, k_data.size() * sizeof(float));
        ggml_backend_tensor_set(iw, w_data.data(), 0, w_data.size() * sizeof(float));
        ggml_backend_tensor_set(mrange, mrange_data.data(), 0, mrange_data.size() * sizeof(int32_t));

        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "sub-tiled compute failed");
        ggml_backend_tensor_get(sel, act_sel.data(), 0, act_sel.size() * sizeof(uint32_t));

        ggml_gallocr_free(allocr);
        ggml_free(ctx);
    }

    ggml_backend_free(cpu);

    // Compare packed 1-bit mask against F16 reference mask bit-for-bit across every (stream, row, kv)!
    const int64_t n_words = n_kv / 32;
    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t t = 0; t < n_tok_s; ++t) {
            const int64_t row_idx = s * n_tok_s + t;
            const ggml_fp16_t * rrow = ref_sel.data() + (size_t) row_idx * n_kv;
            const uint32_t    * arow = act_sel.data() + (size_t) row_idx * n_words;
            for (int64_t c = 0; c < n_kv; ++c) {
                const bool ref_vis = std::isfinite(ggml_fp16_to_fp32(rrow[c]));
                const bool act_vis = ((arow[c >> 5] >> (uint32_t) (c & 31)) & 1u) != 0u;
                CHECK(ref_vis == act_vis,
                    "mask mismatch (n_kv=%lld n_tok_s=%lld n_stream=%lld tile=%lld pos0=%lld) s=%lld t=%lld c=%lld: ref=%d act=%d",
                    (long long) n_kv, (long long) n_tok_s, (long long) n_stream, (long long) idx_tile, (long long) pos0,
                    (long long) s, (long long) t, (long long) c, (int) ref_vis, (int) act_vis);
            }
        }
    }

    if (check_mem_ratio) {
        // Subtract fixed shared inputs (iq, ik, iw) so we verify the pure indexer+mask workspace reduction.
        // Untiled workspace: dense F16 mask + full [n_kv, n_tok_s] F32 score (+ top_k / dense F16 sel).
        // Sub-tiled workspace: tiny mrange + 1-tile [n_kv, idx_tile] F32 score + [n_top_k, n_tok_s] I32 + packed sel.
        const size_t fixed_in_bytes = (q_data.size() + k_data.size() + w_data.size()) * sizeof(float);
        const size_t untiled_ws = untiled_buf_bytes > fixed_in_bytes ? (untiled_buf_bytes - fixed_in_bytes) : 0;
        const size_t tiled_ws   = tiled_buf_bytes   > fixed_in_bytes ? (tiled_buf_bytes   - fixed_in_bytes) : 0;
        const size_t full_score_bytes = (size_t) n_kv * (size_t) n_tok_s * (size_t) n_stream * sizeof(float);
        CHECK(tiled_ws < full_score_bytes,
            "expected sub-tiled workspace (%zu B) strictly below untiled score tensor (%zu B)",
            tiled_ws, full_score_bytes);
        CHECK(tiled_ws * 3 < untiled_ws,
            "expected >=3x indexer+mask workspace reduction (untiled_ws=%zu B, tiled_ws=%zu B)",
            untiled_ws, tiled_ws);
        std::printf("  [mem proof] n_kv=%lld n_tok_s=%lld tile=%lld: workspace %.2f MiB -> %.2f MiB (%.1fx smaller)\n",
            (long long) n_kv, (long long) n_tok_s, (long long) idx_tile,
            (double) untiled_ws / (1024.0 * 1024.0),
            (double) tiled_ws / (1024.0 * 1024.0),
            (double) untiled_ws / (double) tiled_ws);
    }
}

// Test 2: Host emulation of extended 11-bit histogram Top-2048 & 12-bit mrange Top-2048 across adversarial distributions.
static void test_radix_top2048_exact() {
    std::mt19937 rng(20261220u);
    std::uniform_real_distribution<float> udist(-10.0f, 10.0f);

    struct case_cfg {
        const char * name;
        int ncols;
        int k;
        int lo;
        int hi;
        int mode; // 0=random, 1=heavy-relu-zeros, 2=all-equal, 3=special-floats, 4=sparse-ties
    };

    const std::vector<case_cfg> cases = {
        { "pos0=0_early_span_lt_k",    8192,   2048, 0, 513,    0 },
        { "pos0=0_span_eq_0",          8192,   2048, 0, 0,      0 },
        { "pos0=0_span_eq_k",          8192,   2048, 0, 2048,   0 },
        { "pos0_mid_32k",              32768,  2048, 0, 12345,  0 },
        { "pos0_mid_98k",              98304,  2048, 0, 49153,  0 },
        { "pos0_tail_98k_full",        98304,  2048, 0, 98304,  0 },
        { "heavy_relu_zeros_gt_eqcap", 65536,  2048, 0, 40000,  1 },
        { "all_equal_finite",          16384,  2048, 0, 10000,  2 },
        { "special_nan_inf_neg0",      32768,  2048, 0, 20000,  3 },
        { "sparse_exact_ties_mid",     65536,  2048, 0, 50000,  4 },
        { "nonzero_lo_window",         32768,  2048, 4096, 16000, 0 },
        { "nonzero_lo_span_lt_k",      16384,  2048, 3000, 3500, 0 },
        { "k_equals_ncols",            2048,   2048, 0, 2048,   0 },
    };

    for (const auto & tc : cases) {
        std::vector<float> row(tc.ncols, -INFINITY);
        const int lo = std::max(0, std::min(tc.ncols, tc.lo));
        const int hi = std::max(lo, std::min(tc.ncols, tc.hi));
        for (int c = lo; c < hi; ++c) {
            if (tc.mode == 0) {
                row[c] = udist(rng);
            } else if (tc.mode == 1) {
                // 98% exact 0.0f (forces !eq_fits streaming fallback past both 2048 and 16384 EQ_CAP!)
                row[c] = (c % 50 == 0) ? (1.0f + (float) (c % 17) * 0.01f) : ((c & 1) ? 0.0f : -0.0f);
            } else if (tc.mode == 2) {
                row[c] = (c & 1) ? 0.0f : -0.0f;
            } else if (tc.mode == 3) {
                const int m = c % 23;
                if (m == 0) row[c] = std::numeric_limits<float>::quiet_NaN();
                else if (m == 1) row[c] = -INFINITY;
                else if (m == 2 && c < lo + 64) row[c] = INFINITY;
                else if (m == 3) row[c] = -0.0f;
                else if (m == 4) row[c] = 0.0f;
                else row[c] = udist(rng);
            } else {
                // Many exact ties right around threshold
                row[c] = (float) ((c * 13) % 7) * 0.25f;
            }
        }

        const auto ref = ref_topk_asc(row.data(), tc.ncols, tc.k);
        bool eq11 = false;
        const auto act11 = emu_hist11_topk(row.data(), tc.ncols, tc.k, true, tc.lo, tc.hi, &eq11);
        int skipped = 0;
        const auto act12 = emu_hist12_mrange_topk(row.data(), tc.ncols, tc.k, tc.lo, tc.hi, &skipped);

        CHECK(act11 == ref, "hist11 mismatch on case %s (eq_fits=%d)", tc.name, (int) eq11);
        CHECK(act12 == ref, "hist12_mrange mismatch on case %s (skipped_tiles=%d)", tc.name, skipped);

        // Verify dead-tile skipping actually skips dead tiles when hi < ncols/2
        if (tc.ncols >= 32768 && tc.hi <= tc.ncols / 2) {
            CHECK(skipped > 0, "expected hist12_mrange to skip dead tiles on case %s", tc.name);
        }
    }
}

int main() {
    std::printf("Running test-nano-idx-prefill-cpu...\n");

    // 1. End-to-end sub-tiled CPU + ggml_gallocr equivalence & memory reduction proofs
    test_end_to_end_subtiled_cpu(/*n_kv=*/ 4096, /*n_tok_s=*/ 128, /*n_stream=*/ 1, /*tile=*/ 32, /*top_k=*/ 256, /*pos0=*/ 0,    /*check_mem=*/ true);
    test_end_to_end_subtiled_cpu(/*n_kv=*/ 4096, /*n_tok_s=*/ 100, /*n_stream=*/ 1, /*tile=*/ 32, /*top_k=*/ 256, /*pos0=*/ 1024, /*check_mem=*/ false); // tail=4 < 8
    test_end_to_end_subtiled_cpu(/*n_kv=*/ 4096, /*n_tok_s=*/ 45,  /*n_stream=*/ 1, /*tile=*/ 32, /*top_k=*/ 256, /*pos0=*/ 3000, /*check_mem=*/ false); // tail=13 in [8,16)
    test_end_to_end_subtiled_cpu(/*n_kv=*/ 4096, /*n_tok_s=*/ 13,  /*n_stream=*/ 1, /*tile=*/ 32, /*top_k=*/ 256, /*pos0=*/ 2048, /*check_mem=*/ false); // single tile < 16
    test_end_to_end_subtiled_cpu(/*n_kv=*/ 4096, /*n_tok_s=*/ 5,   /*n_stream=*/ 1, /*tile=*/ 32, /*top_k=*/ 256, /*pos0=*/ 100,  /*check_mem=*/ false); // span < top_k & single tile < 8
    test_end_to_end_subtiled_cpu(/*n_kv=*/ 4096, /*n_tok_s=*/ 48,  /*n_stream=*/ 2, /*tile=*/ 16, /*top_k=*/ 256, /*pos0=*/ 500,  /*check_mem=*/ false); // multi-stream sub-tiled
    test_end_to_end_subtiled_cpu(/*n_kv=*/ 8192, /*n_tok_s=*/ 256, /*n_stream=*/ 1, /*tile=*/ 32, /*top_k=*/ 2048,/*pos0=*/ 4096, /*check_mem=*/ true);  // full k=2048 @ 8K

    // 2. Host emulation of 11-bit & 12-bit mrange histogram radix top-2048
    test_radix_top2048_exact();

    if (g_fails == 0) {
        std::printf("ALL test-nano-idx-prefill-cpu checks PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d errors\n", g_fails);
    return 1;
}
