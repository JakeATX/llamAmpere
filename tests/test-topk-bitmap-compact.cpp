// Top-K-to-sparse bitmap compaction: host model (topk-bitmap-compact-common.h) and, with GGML_USE_CUDA, the GPU
// launcher, both checked bit for bit against a scatter + sort + unique oracle.

#include "topk-bitmap-compact-common.h"

#ifdef GGML_USE_CUDA
#include "topk-bitmap-compact.cuh"
#endif

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

static int g_fails = 0;
static int g_cases = 0;

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fails; \
        } \
    } while (0)

static const uint16_t HALF_FINITE[] = { 0x0000, 0x8000, 0x3c00, 0xc000, 0x0001, 0x7bff, 0xfbff };
static const uint16_t HALF_NONFINITE[] = { 0xfc00, 0x7c00, 0x7e00, 0xfe00, 0x7c01 };

struct test_case {
    int n_kv, n_queries, n_seqs, n_top, ncols1, n_kv_max, m1, m3;
    int64_t sm1, sm3, sk1, sk3;
    std::vector<uint16_t> mask;
    std::vector<int32_t>  top_k;

    int n_lists() const { return (n_queries + ncols1 - 1) / ncols1 * n_seqs; }
};

enum pick_mode { PICK_RANDOM, PICK_DUPS, PICK_SENTINELS, PICK_DISTINCT };

static test_case make_case(std::mt19937 & rng, int n_kv, int n_queries, int n_seqs, int n_top, int ncols1,
        int n_kv_max, pick_mode mode, int hole_pct, bool broadcast) {
    test_case t;
    t.n_kv = n_kv; t.n_queries = n_queries; t.n_seqs = n_seqs; t.n_top = n_top; t.ncols1 = ncols1; t.n_kv_max = n_kv_max;
    t.m1 = broadcast ? 1 : n_queries;
    t.m3 = broadcast ? 1 : n_seqs;
    // padded strides
    t.sm1 = n_kv + 3;
    t.sm3 = t.sm1 * t.m1 + 5;
    t.sk1 = n_top + 2;
    t.sk3 = t.sk1 * n_queries + 7;
    t.mask.assign((size_t) (t.sm3 * t.m3), 0);
    for (auto & h : t.mask) {
        h = (int) (rng() % 100) < hole_pct ? HALF_NONFINITE[rng() % 5] : HALF_FINITE[rng() % 7];
    }
    t.top_k.assign((size_t) (t.sk3 * n_seqs), 0);
    const int32_t sentinels[] = { -1, n_kv, n_kv + 1, INT_MAX, INT_MIN };
    for (int seq = 0; seq < n_seqs; ++seq) {
        for (int q = 0; q < n_queries; ++q) {
            for (int i = 0; i < n_top; ++i) {
                int32_t c = (int32_t) (rng() % (uint32_t) n_kv);
                if (mode == PICK_DUPS) {
                    c = (int32_t) (rng() % (uint32_t) std::min(n_kv, 5));
                    c = n_kv - 1 - c;
                } else if (mode == PICK_SENTINELS && rng() % 2 == 0) {
                    c = sentinels[rng() % 5];
                } else if (mode == PICK_DISTINCT) {
                    c = (int32_t) (((int64_t) q * n_top + i) % n_kv);
                }
                t.top_k[(size_t) (q * t.sk1 + seq * t.sk3 + i)] = c;
            }
        }
    }
    return t;
}

static void oracle(const test_case & t, std::vector<int32_t> & idx, std::vector<int32_t> & cnt) {
    const int n_groups = (t.n_queries + t.ncols1 - 1) / t.ncols1;
    idx.assign((size_t) t.n_lists() * t.n_kv_max, -1);
    cnt.assign((size_t) t.n_lists(), 0);
    for (int seq = 0; seq < t.n_seqs; ++seq) {
        for (int g = 0; g < n_groups; ++g) {
            std::vector<int32_t> v;
            for (int q = g * t.ncols1; q < std::min((g + 1) * t.ncols1, t.n_queries); ++q) {
                for (int i = 0; i < t.n_top; ++i) {
                    const int32_t c = t.top_k[(size_t) (q * t.sk1 + seq * t.sk3 + i)];
                    if (c >= 0 && c < t.n_kv) {
                        const uint16_t h = t.mask[(size_t) ((q % t.m1) * t.sm1 + (seq % t.m3) * t.sm3 + c)];
                        if ((h & 0x7c00u) != 0x7c00u) {
                            v.push_back(c);
                        }
                    }
                }
            }
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            const size_t l = (size_t) seq * n_groups + g;
            cnt[l] = (int32_t) std::min(v.size(), (size_t) t.n_kv_max);
            std::copy(v.begin(), v.begin() + cnt[l], idx.begin() + l * t.n_kv_max);
        }
    }
}

static void check_host(const test_case & t) {
    std::vector<int32_t> ref_idx, ref_cnt;
    oracle(t, ref_idx, ref_cnt);
    std::vector<int32_t> idx(ref_idx.size(), -7), cnt(ref_cnt.size(), -7);
    CHECK(topk_bitmap_compact_ref(t.mask.data(), t.top_k.data(), idx.data(), cnt.data(), t.n_kv, t.n_queries, t.n_seqs,
                t.n_top, t.ncols1, t.n_kv_max, t.m1, t.m3, t.sm1, t.sm3, t.sk1, t.sk3));
    CHECK(idx == ref_idx);
    CHECK(cnt == ref_cnt);
    ++g_cases;
}

static void test_predicates() {
    for (int nc : { 1, 2, 4, 8 }) {
        CHECK(ggml_cuda_topk_bitmap_compact_eligible(1, nc));
        CHECK(ggml_cuda_topk_bitmap_compact_eligible(131072, nc));
        CHECK(!ggml_cuda_topk_bitmap_compact_eligible(131073, nc));
        CHECK(!ggml_cuda_topk_bitmap_compact_eligible(0, nc));
    }
    for (int nc : { 0, 3, 5, 6, 16 }) {
        CHECK(!ggml_cuda_topk_bitmap_compact_eligible(64, nc));
    }
    CHECK(ggml_cuda_topk_bitmap_compact_tier(36864) == 36864);
    CHECK(ggml_cuda_topk_bitmap_compact_tier(36865) == 65536);
    CHECK(ggml_cuda_topk_bitmap_compact_tier(65537) == 131072);
    CHECK(ggml_cuda_topk_bitmap_compact_flag_enabled(nullptr));
    CHECK(ggml_cuda_topk_bitmap_compact_flag_enabled("1"));
    CHECK(ggml_cuda_topk_bitmap_compact_flag_enabled(""));
    CHECK(!ggml_cuda_topk_bitmap_compact_flag_enabled("0"));
}

static void test_host_matrix() {
    std::mt19937 rng(1234);
    for (int ncols1 : { 1, 2, 4, 8 }) {
        for (int n_kv : { 1, 7, 31, 32, 33, 63, 64, 65, 2048, 36864, 65536, 131072 }) {
            const int n_top = std::min(n_kv + 3, 2048);
            // full group(s) plus partial tail
            const int nq = 2 * ncols1 + (ncols1 > 1 ? ncols1 - 1 : 1);
            check_host(make_case(rng, n_kv, nq, 2, n_top, ncols1, std::min(n_kv, ncols1 * n_top), PICK_RANDOM, 20, false));
            check_host(make_case(rng, n_kv, nq, 2, n_top, ncols1, std::min(n_kv, 64), PICK_DUPS, 30, true));
            check_host(make_case(rng, n_kv, nq, 1, n_top, ncols1, std::min(n_kv, 100), PICK_SENTINELS, 20, false));
            // union larger than n_kv_max
            check_host(make_case(rng, n_kv, ncols1 + 1, 1, n_top, ncols1, std::max(1, std::min(n_kv, n_top) / 3), PICK_DISTINCT, 0, false));
            // everything masked
            check_host(make_case(rng, n_kv, ncols1, 1, n_top, ncols1, 16, PICK_RANDOM, 100, false));
        }
    }
    std::vector<uint16_t> mask(4, 0);
    std::vector<int32_t> tk(1, 0), idx(1, -7), cnt(1, -7);
    CHECK(!topk_bitmap_compact_ref(mask.data(), tk.data(), idx.data(), cnt.data(), 131073, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0));
    CHECK(idx[0] == -7 && cnt[0] == -7);
}

#ifdef GGML_USE_CUDA
static void check_gpu(const test_case & t) {
    std::vector<int32_t> ref_idx, ref_cnt;
    oracle(t, ref_idx, ref_cnt);
    std::vector<int32_t> idx(ref_idx.size(), -7), cnt(ref_cnt.size(), -7);

    void * d_mask = nullptr;
    int32_t * d_tk = nullptr;
    int32_t * d_idx = nullptr;
    int32_t * d_cnt = nullptr;
    const size_t mask_bytes = t.mask.size() * sizeof(uint16_t);
    const size_t tk_bytes   = t.top_k.size() * sizeof(int32_t);
    const size_t idx_bytes  = idx.size() * sizeof(int32_t);
    const size_t cnt_bytes  = cnt.size() * sizeof(int32_t);
    const bool ok =
        cudaMalloc(&d_mask, mask_bytes) == cudaSuccess &&
        cudaMalloc((void **) &d_tk, tk_bytes) == cudaSuccess &&
        cudaMalloc((void **) &d_idx, idx_bytes) == cudaSuccess &&
        cudaMalloc((void **) &d_cnt, cnt_bytes) == cudaSuccess &&
        cudaMemcpy(d_mask, t.mask.data(), mask_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(d_tk, t.top_k.data(), tk_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemset(d_idx, 0x5a, idx_bytes) == cudaSuccess &&
        cudaMemset(d_cnt, 0x5a, cnt_bytes) == cudaSuccess;
    CHECK(ok);
    if (ok) {
        CHECK(ggml_cuda_topk_bitmap_compact_launch(d_mask, d_tk, d_idx, d_cnt, t.n_kv, t.n_queries, t.n_seqs, t.n_top,
                    t.ncols1, t.n_kv_max, t.m1, t.m3, t.sm1, t.sm3, t.sk1, t.sk3, nullptr));
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        CHECK(cudaMemcpy(idx.data(), d_idx, idx_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(cudaMemcpy(cnt.data(), d_cnt, cnt_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(idx == ref_idx);
        CHECK(cnt == ref_cnt);
    }
    cudaFree(d_mask);
    cudaFree(d_tk);
    cudaFree(d_idx);
    cudaFree(d_cnt);
    ++g_cases;
}

static void test_gpu_matrix() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("[SKIP] no CUDA device\n");
        return;
    }
    std::mt19937 rng(5678);
    for (int ncols1 : { 1, 2, 4, 8 }) {
        for (int n_kv : { 1, 33, 2048, 36864, 36865, 65537, 131072 }) {
            const int n_top = std::min(n_kv + 3, 2048);
            const int nq = 2 * ncols1 + (ncols1 > 1 ? ncols1 - 1 : 1);
            check_gpu(make_case(rng, n_kv, nq, 2, n_top, ncols1, std::min(n_kv, ncols1 * n_top), PICK_RANDOM, 20, false));
            check_gpu(make_case(rng, n_kv, nq, 2, n_top, ncols1, std::min(n_kv, 64), PICK_DUPS, 30, true));
            check_gpu(make_case(rng, n_kv, nq, 1, n_top, ncols1, std::min(n_kv, 100), PICK_SENTINELS, 20, false));
            check_gpu(make_case(rng, n_kv, ncols1 + 1, 1, n_top, ncols1, std::max(1, std::min(n_kv, n_top) / 3), PICK_DISTINCT, 0, false));
        }
    }
}
#endif

int main() {
    test_predicates();
    test_host_matrix();
#ifdef GGML_USE_CUDA
    test_gpu_matrix();
#endif
    std::printf("%s: %d cases, %d failures\n", g_fails == 0 ? "PASS" : "FAIL", g_cases, g_fails);
    return g_fails == 0 ? 0 : 1;
}
