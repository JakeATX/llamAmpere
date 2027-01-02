#include "amp_tape_misc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

using namespace amp::tape_misc;

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_failures; \
        return false; \
    } \
} while (0)

#define CUDA_OK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        std::fprintf(stderr, "[FAIL] %s:%d: CUDA error %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        ++g_failures; \
        return false; \
    } \
} while (0)

double rel_l2(const std::vector<float> & got, const std::vector<float> & ref) {
    if (got.size() != ref.size()) {
        return 1e9;
    }
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    if (den == 0.0) {
        return std::sqrt(num);
    }
    return std::sqrt(num / den);
}

double max_rel_err(const std::vector<float> & got, const std::vector<float> & ref) {
    if (got.size() != ref.size()) {
        return 1e9;
    }
    double mx = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            return std::numeric_limits<double>::infinity();
        }
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        const double denom = std::max(std::fabs(static_cast<double>(ref[i])), 1e-12);
        mx = std::max(mx, d / denom);
    }
    return mx;
}

template <typename T>
struct DevBuf {
    T * ptr = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count = 0) { alloc(count); }
    ~DevBuf() { if (ptr) cudaFree(ptr); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    bool alloc(size_t count) {
        if (ptr) { cudaFree(ptr); ptr = nullptr; n = 0; }
        if (count == 0) return true;
        if (cudaMalloc(&ptr, count * sizeof(T)) != cudaSuccess) return false;
        n = count;
        return true;
    }
    bool upload(const std::vector<T> & h) {
        if (h.size() > n && !alloc(h.size())) return false;
        if (h.empty()) return true;
        return cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    bool download(std::vector<T> & h, size_t count) const {
        h.resize(count);
        if (count == 0) return true;
        return cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
};

static inline float eval_bcast_cpu(const std::vector<float> & v, const int64_t ne[4],
                                   int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    const int64_t j0 = (ne[0] == 1) ? 0 : (i0 % ne[0]);
    const int64_t j1 = (ne[1] == 1) ? 0 : (i1 % ne[1]);
    const int64_t j2 = (ne[2] == 1) ? 0 : (i2 % ne[2]);
    const int64_t j3 = (ne[3] == 1) ? 0 : (i3 % ne[3]);
    return v[static_cast<size_t>(((j3 * ne[2] + j2) * ne[1] + j1) * ne[0] + j0)];
}

// -----------------------------------------------------------------------------
// Test 1: Counting-sort MoE grouping vs std::map
// -----------------------------------------------------------------------------
bool test_moe_grouping() {
    std::mt19937 rng(101);
    const int64_t T = 256, n_used = 8, E = 512;
    std::uniform_int_distribution<int32_t> dist(-1, static_cast<int32_t>(E - 1));
    std::vector<int32_t> ids(static_cast<size_t>(T * n_used));
    for (auto & v : ids) v = dist(rng);

    std::map<int32_t, std::vector<std::pair<int32_t, int32_t>>> ref_map;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t rk = 0; rk < n_used; ++rk) {
            const int32_t ex = ids[static_cast<size_t>(t * n_used + rk)];
            if (ex == -1) continue;
            ref_map[ex].push_back({ static_cast<int32_t>(t), static_cast<int32_t>(rk) });
        }
    }

    MoeGroupScratch scratch;
    MoeGrouping got;
    CHECK_TRUE(moe_group_counting_sort(ids.data(), T, n_used, E, false, scratch, got), "counting sort ok");
    CHECK_TRUE(got.active_exps.size() == ref_map.size(), "active count match");
    CHECK_TRUE(got.exp_offsets.size() == ref_map.size() + 1, "offsets count match");

    size_t ai = 0;
    int32_t off = 0;
    for (const auto & kv : ref_map) {
        CHECK_TRUE(got.active_exps[ai] == kv.first, "expert id order match");
        CHECK_TRUE(got.exp_offsets[ai] == off, "offset start match");
        for (size_t s = 0; s < kv.second.size(); ++s) {
            const size_t idx = static_cast<size_t>(off) + s;
            CHECK_TRUE(got.slot_t[idx] == kv.second[s].first, "slot_t match");
            CHECK_TRUE(got.slot_rk[idx] == kv.second[s].second, "slot_rk match");
            CHECK_TRUE(got.slot_flat[idx] == kv.second[s].first * n_used + kv.second[s].second, "slot_flat match");
        }
        off += static_cast<int32_t>(kv.second.size());
        ++ai;
    }
    CHECK_TRUE(got.exp_offsets[ai] == off && got.total_ns == off, "total_ns match");

    ids[3] = -2;
    CHECK_TRUE(!moe_group_counting_sort(ids.data(), T, n_used, E, false, scratch, got), "reject -2 strict");
    CHECK_TRUE(moe_group_counting_sort(ids.data(), T, n_used, E, true, scratch, got), "skip -2 hilo mode");
    ids[3] = static_cast<int32_t>(E);
    CHECK_TRUE(!moe_group_counting_sort(ids.data(), T, n_used, E, true, scratch, got), "reject ex >= E");

    std::vector<int32_t> all_neg(static_cast<size_t>(16 * 4), -1);
    CHECK_TRUE(moe_group_counting_sort(all_neg.data(), 16, 4, 64, false, scratch, got), "all -1 ok");
    CHECK_TRUE(got.active_exps.empty() && got.total_ns == 0 && got.exp_offsets.size() == 1 && got.exp_offsets[0] == 0,
               "all -1 empty result");

    std::printf("[PASS] test_moe_grouping (n_active=%zu, total_ns=%lld)\n",
                ref_map.size(), static_cast<long long>(off));
    return true;
}

// -----------------------------------------------------------------------------
// Test 2: Row-scale FP64 dot kernels (dense + MoE packed + MoE indirect + alias)
// -----------------------------------------------------------------------------
bool test_rowdot() {
    std::mt19937 rng(202);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    {
        const int64_t T = 1024, M = 513;
        std::vector<float> a(static_cast<size_t>(T * M)), b(static_cast<size_t>(T * M));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t r = 0; r < M; ++r) {
                const size_t idx = static_cast<size_t>(t * M + r);
                if (r == 0) {
                    a[idx] = (t == 0) ? 1e4f : ((t == T - 1) ? -1e4f : dist(rng));
                    b[idx] = (t == 0 || t == T - 1) ? 1e4f : 1.0f;
                } else {
                    a[idx] = dist(rng) * 3.0f;
                    b[idx] = dist(rng) * 3.0f;
                }
            }
        }
        std::vector<float> ref(static_cast<size_t>(M), 0.0f);
        for (int64_t r = 0; r < M; ++r) {
            double acc = 0.0;
            for (int64_t t = 0; t < T; ++t) {
                acc += static_cast<double>(a[static_cast<size_t>(t * M + r)]) *
                       static_cast<double>(b[static_cast<size_t>(t * M + r)]);
            }
            ref[static_cast<size_t>(r)] = static_cast<float>(acc);
        }

        DevBuf<float> da, db, dout;
        CHECK_TRUE(da.upload(a) && db.upload(b) && dout.alloc(static_cast<size_t>(M)), "alloc dense");
        // Partial overlap alias check (d_out inside d_a)
        CHECK_TRUE(rowdot_dense_f32_fp64(da.ptr, db.ptr, T, M, da.ptr + 100, false) == LaunchStatus::NOT_STARTED,
                   "dense rowdot partial overlap rejected");
        CHECK_TRUE(rowdot_dense_f32_fp64(da.ptr, db.ptr, T, M, dout.ptr, false) == LaunchStatus::OK, "rowdot_dense");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> got;
        CHECK_TRUE(dout.download(got, static_cast<size_t>(M)), "download dense");
        const double mre = max_rel_err(got, ref);
        CHECK_TRUE(mre <= 1e-6, "dense rowdot max_rel_err <= 1e-6");
        CHECK_TRUE(std::memcmp(got.data(), ref.data(), static_cast<size_t>(M) * sizeof(float)) == 0,
                   "dense rowdot bit-exact vs CPU FP64");

        std::vector<float> init(static_cast<size_t>(M), 0.25f);
        CHECK_TRUE(dout.upload(init), "upload init");
        CHECK_TRUE(rowdot_dense_f32_fp64(da.ptr, db.ptr, T, M, dout.ptr, true) == LaunchStatus::OK, "rowdot_dense accum");
        CUDA_OK(cudaDeviceSynchronize());
        CHECK_TRUE(dout.download(got, static_cast<size_t>(M)), "download dense accum");
        std::vector<float> ref_acc(static_cast<size_t>(M));
        for (int64_t r = 0; r < M; ++r) {
            double acc = 0.0;
            for (int64_t t = 0; t < T; ++t) {
                acc += static_cast<double>(a[static_cast<size_t>(t * M + r)]) *
                       static_cast<double>(b[static_cast<size_t>(t * M + r)]);
            }
            ref_acc[static_cast<size_t>(r)] = static_cast<float>(0.25 + acc);
        }
        CHECK_TRUE(max_rel_err(got, ref_acc) <= 1e-6, "dense rowdot accum max_rel_err <= 1e-6");
        CHECK_TRUE(std::memcmp(got.data(), ref_acc.data(), static_cast<size_t>(M) * sizeof(float)) == 0,
                   "dense rowdot accum bit-exact");
    }

    {
        const int64_t T = 128, top_k = 6, E = 256, M = 300;
        std::uniform_int_distribution<int32_t> edist(-1, static_cast<int32_t>(E - 1));
        std::vector<int32_t> ids(static_cast<size_t>(T * top_k));
        for (auto & v : ids) v = edist(rng);
        MoeGrouping grp;
        CHECK_TRUE(moe_group_counting_sort(ids.data(), T, top_k, E, false, grp), "moe grp");
        const int64_t src_rows = T * top_k;
        const int64_t n_act = static_cast<int64_t>(grp.active_exps.size());

        std::vector<float> a(static_cast<size_t>(src_rows * M)), b(static_cast<size_t>(src_rows * M));
        for (auto & v : a) v = dist(rng) * 2.0f;
        for (auto & v : b) v = dist(rng) * 2.0f;

        std::vector<float> ap(static_cast<size_t>(grp.total_ns * M)), bp(static_cast<size_t>(grp.total_ns * M));
        std::vector<float> ref(static_cast<size_t>(n_act * M), 0.0f);
        for (int64_t ai = 0; ai < n_act; ++ai) {
            const int64_t s0 = grp.exp_offsets[static_cast<size_t>(ai)];
            const int64_t s1 = grp.exp_offsets[static_cast<size_t>(ai + 1)];
            for (int64_t s = s0; s < s1; ++s) {
                const int64_t slot = grp.slot_flat[static_cast<size_t>(s)];
                std::memcpy(ap.data() + static_cast<size_t>(s * M), a.data() + static_cast<size_t>(slot * M), static_cast<size_t>(M) * sizeof(float));
                std::memcpy(bp.data() + static_cast<size_t>(s * M), b.data() + static_cast<size_t>(slot * M), static_cast<size_t>(M) * sizeof(float));
            }
            for (int64_t r = 0; r < M; ++r) {
                double acc = 0.0;
                for (int64_t s = s0; s < s1; ++s) {
                    const int64_t slot = grp.slot_flat[static_cast<size_t>(s)];
                    acc += static_cast<double>(a[static_cast<size_t>(slot * M + r)]) *
                           static_cast<double>(b[static_cast<size_t>(slot * M + r)]);
                }
                ref[static_cast<size_t>(ai * M + r)] = static_cast<float>(acc);
            }
        }

        DevBuf<float> da, db, dap, dbp, dout_p, dout_i;
        DevBuf<int32_t> doff, dslot;
        CHECK_TRUE(da.upload(a) && db.upload(b) && dap.upload(ap) && dbp.upload(bp), "upload moe");
        CHECK_TRUE(doff.upload(grp.exp_offsets) && dslot.upload(grp.slot_flat), "upload moe idx");
        CHECK_TRUE(dout_p.alloc(static_cast<size_t>(n_act * M)) && dout_i.alloc(static_cast<size_t>(n_act * M)), "alloc moe out");

        CHECK_TRUE(rowdot_moe_packed_f32_fp64(dap.ptr, dbp.ptr, doff.ptr, n_act, grp.total_ns, M, dap.ptr + 16, false) == LaunchStatus::NOT_STARTED,
                   "moe packed partial overlap rejected");
        CHECK_TRUE(rowdot_moe_indirect_f32_fp64(da.ptr, db.ptr, doff.ptr, dslot.ptr, n_act, grp.total_ns, src_rows, M, db.ptr + 16, false) == LaunchStatus::NOT_STARTED,
                   "moe indirect partial overlap rejected");

        CHECK_TRUE(rowdot_moe_packed_f32_fp64(dap.ptr, dbp.ptr, doff.ptr, n_act, grp.total_ns, M, dout_p.ptr, false) == LaunchStatus::OK, "rowdot_moe_packed");
        CHECK_TRUE(rowdot_moe_indirect_f32_fp64(da.ptr, db.ptr, doff.ptr, dslot.ptr, n_act, grp.total_ns, src_rows, M, dout_i.ptr, false) == LaunchStatus::OK, "rowdot_moe_indirect");
        CUDA_OK(cudaDeviceSynchronize());

        std::vector<float> got_p, got_i;
        CHECK_TRUE(dout_p.download(got_p, static_cast<size_t>(n_act * M)), "dl packed");
        CHECK_TRUE(dout_i.download(got_i, static_cast<size_t>(n_act * M)), "dl indirect");
        const double mre_p = max_rel_err(got_p, ref);
        const double mre_i = max_rel_err(got_i, ref);
        CHECK_TRUE(mre_p <= 1e-6 && mre_i <= 1e-6, "moe rowdot max_rel_err <= 1e-6");
        CHECK_TRUE(std::memcmp(got_p.data(), ref.data(), ref.size() * sizeof(float)) == 0, "moe packed bit-exact");
        CHECK_TRUE(std::memcmp(got_i.data(), ref.data(), ref.size() * sizeof(float)) == 0, "moe indirect bit-exact");
        std::printf("[PASS] test_rowdot (dense+moe packed/indirect max_rel_err=%.3e / %.3e, bit-exact=1, alias=rejected)\n", mre_p, mre_i);
    }
    return true;
}

// -----------------------------------------------------------------------------
// Test 3: SET_ROWS backward (exact + view + accum+view + stale err + stride)
// -----------------------------------------------------------------------------
bool test_set_rows() {
    std::mt19937 rng(303);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    const int64_t row_w = 131, n_rows = 12, ne2 = 3, ne3 = 2, dst_ne1 = 32;
    const int64_t c1 = 3, c2 = 2;
    const int64_t idx_nel = c1 * c2 * n_rows;

    std::vector<int64_t> h_idx(static_cast<size_t>(idx_nel));
    for (int64_t p = 0; p < c1 * c2; ++p) {
        std::vector<int64_t> perm(static_cast<size_t>(dst_ne1));
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t i1 = 0; i1 < n_rows; ++i1) {
            h_idx[static_cast<size_t>(p * n_rows + i1)] = perm[static_cast<size_t>(i1)];
        }
        // Extreme sentinels testing safe_rdst overflow guard
        h_idx[static_cast<size_t>(p * n_rows + 0)] = std::numeric_limits<int64_t>::min();
        h_idx[static_cast<size_t>(p * n_rows + 1)] = std::numeric_limits<int64_t>::max();
    }

    const size_t src_nel = static_cast<size_t>(ne3 * ne2 * n_rows * row_w);
    const size_t dst_nel = static_cast<size_t>(ne3 * ne2 * dst_ne1 * row_w);
    const int64_t v_base = 17, v_nb1 = row_w + 5, v_nb2 = dst_ne1 * v_nb1 + 7, v_nb3 = ne2 * v_nb2 + 11;
    const size_t view_nel = static_cast<size_t>(v_base + ne3 * v_nb3);

    std::vector<float> h_dst(dst_nel), h_view(view_nel), h_src_init(src_nel);
    for (auto & v : h_dst) v = dist(rng);
    for (auto & v : h_view) v = dist(rng);
    for (auto & v : h_src_init) v = dist(rng) * 0.1f;

    auto cpu_ref = [&](bool accum, std::vector<float> & r_dst, std::vector<float> & r_view, std::vector<float> & r_src) {
        r_dst = h_dst;
        r_view = h_view;
        r_src = accum ? h_src_init : std::vector<float>(src_nel, 0.0f);
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                for (int64_t i1 = n_rows; i1-- > 0;) {
                    const int64_t rdst = h_idx[static_cast<size_t>(((i3 % c2) * c1 + (i2 % c1)) * n_rows + i1)];
                    if (rdst < 0 || rdst >= dst_ne1) continue;
                    const size_t b_pos = static_cast<size_t>(((i3 * ne2 + i2) * n_rows + i1) * row_w);
                    const size_t d_off = static_cast<size_t>(((i3 * ne2 + i2) * dst_ne1 + rdst) * row_w);
                    const size_t v_off = static_cast<size_t>(v_base + i3 * v_nb3 + i2 * v_nb2 + rdst * v_nb1);
                    for (int64_t c = 0; c < row_w; ++c) {
                        const float g = r_dst[d_off + c] + r_view[v_off + c];
                        r_dst[d_off + c] = 0.0f;
                        r_view[v_off + c] = 0.0f;
                        r_src[b_pos + c] = accum ? (r_src[b_pos + c] + g) : g;
                    }
                }
            }
        }
    };

    DevBuf<int64_t> d_idx;
    DevBuf<float> d_dst, d_view, d_src;
    CHECK_TRUE(d_idx.upload(h_idx) && d_dst.upload(h_dst) && d_view.upload(h_view) && d_src.upload(h_src_init), "upload sr");
    SetRowsViewDesc vd{ d_view.ptr, static_cast<int64_t>(view_nel), v_base, v_nb1, v_nb2, v_nb3 };

    // 3a. Non-accumulate with dst + view
    std::vector<float> ref_dst, ref_view, ref_src, got_dst, got_view, got_src;
    cpu_ref(false, ref_dst, ref_view, ref_src);
    CHECK_TRUE(set_rows_bwd_f32(h_idx.data(), d_idx.ptr, idx_nel, row_w, n_rows, ne2, ne3, c1, c2, dst_ne1,
                                d_dst.ptr, &vd, d_src.ptr, false) == LaunchStatus::OK, "set_rows_bwd_f32");
    CUDA_OK(cudaDeviceSynchronize());
    CHECK_TRUE(d_src.download(got_src, src_nel) && d_dst.download(got_dst, dst_nel) && d_view.download(got_view, view_nel), "dl sr");
    CHECK_TRUE(std::memcmp(got_src.data(), ref_src.data(), src_nel * sizeof(float)) == 0, "set_rows src exact");
    CHECK_TRUE(std::memcmp(got_dst.data(), ref_dst.data(), dst_nel * sizeof(float)) == 0, "set_rows dst exact");
    CHECK_TRUE(std::memcmp(got_view.data(), ref_view.data(), view_nel * sizeof(float)) == 0, "set_rows view exact");

    // 3b. Accumulate_src=true WITH BOTH dst AND view (P1-3 regression test: must be bit-exact vs src + (dst + view))
    cpu_ref(true, ref_dst, ref_view, ref_src);
    CHECK_TRUE(d_dst.upload(h_dst) && d_view.upload(h_view) && d_src.upload(h_src_init), "reupload sr accum+view");
    CHECK_TRUE(set_rows_bwd_f32(h_idx.data(), d_idx.ptr, idx_nel, row_w, n_rows, ne2, ne3, c1, c2, dst_ne1,
                                d_dst.ptr, &vd, d_src.ptr, true) == LaunchStatus::OK, "set_rows accum+view");
    CUDA_OK(cudaDeviceSynchronize());
    CHECK_TRUE(d_src.download(got_src, src_nel) && d_dst.download(got_dst, dst_nel) && d_view.download(got_view, view_nel), "dl sr accum+view");
    CHECK_TRUE(std::memcmp(got_src.data(), ref_src.data(), src_nel * sizeof(float)) == 0, "set_rows accum+view src BIT-EXACT");
    CHECK_TRUE(std::memcmp(got_dst.data(), ref_dst.data(), dst_nel * sizeof(float)) == 0, "set_rows accum+view dst exact");
    CHECK_TRUE(std::memcmp(got_view.data(), ref_view.data(), view_nel * sizeof(float)) == 0, "set_rows accum+view view exact");

    // 3c. Stale CUDA error BEFORE set_rows_bwd_f32 (P0-1 regression test):
    // must return NOT_STARTED, clear sticky error, and leave buffers completely untouched.
    CHECK_TRUE(d_dst.upload(h_dst) && d_view.upload(h_view) && d_src.upload(h_src_init), "reupload sr stale");
    void * bad_ptr = nullptr;
    (void) cudaMalloc(&bad_ptr, std::numeric_limits<size_t>::max() / 2); // intentionally triggers sticky error
    CHECK_TRUE(set_rows_bwd_f32(h_idx.data(), d_idx.ptr, idx_nel, row_w, n_rows, ne2, ne3, c1, c2, dst_ne1,
                                d_dst.ptr, &vd, d_src.ptr, false) == LaunchStatus::NOT_STARTED,
               "stale cuda error -> NOT_STARTED");
    CHECK_TRUE(cudaGetLastError() == cudaSuccess, "sticky cuda error cleared");
    CHECK_TRUE(d_dst.download(got_dst, dst_nel) && d_src.download(got_src, src_nel), "dl untouched after stale");
    CHECK_TRUE(std::memcmp(got_dst.data(), h_dst.data(), dst_nel * sizeof(float)) == 0, "d_dst untouched after stale err");
    CHECK_TRUE(std::memcmp(got_src.data(), h_src_init.data(), src_nel * sizeof(float)) == 0, "d_src untouched after stale err");

    // 3d. P1-4 regression: ne2 == 1 && ne3 > 1 with nb2 == 0, nb3 == 0 MUST return NOT_STARTED
    {
        SetRowsViewDesc bad_vd{ d_view.ptr, static_cast<int64_t>(view_nel), 0, row_w, 0, 0 };
        CHECK_TRUE(set_rows_bwd_f32(h_idx.data(), d_idx.ptr, c2 * n_rows, row_w, n_rows, 1, c2, 1, c2, dst_ne1,
                                    d_dst.ptr, &bad_vd, d_src.ptr, false) == LaunchStatus::NOT_STARTED,
                   "ne2=1 ne3>1 nb3=0 race rejected");
    }

    // 3e. Duplicate valid index MUST return NOT_STARTED
    std::vector<int64_t> dup_idx = h_idx;
    dup_idx[3] = dup_idx[2];
    CHECK_TRUE(set_rows_bwd_f32(dup_idx.data(), d_idx.ptr, idx_nel, row_w, n_rows, ne2, ne3, c1, c2, dst_ne1,
                                d_dst.ptr, nullptr, d_src.ptr, false) == LaunchStatus::NOT_STARTED,
               "duplicate index fallback");
    std::printf("[PASS] test_set_rows (exact src/dst/view, accum+view bit-exact, stale err, ne2=1 stride, dup fallback)\n");
    return true;
}

// -----------------------------------------------------------------------------
// Test 4: Exact 1-bit mask unpack
// -----------------------------------------------------------------------------
bool test_mask_unpack() {
    std::mt19937 rng(404);
    const int64_t rows = 137, kv = 523;
    const int64_t words = (kv + 31) / 32;
    const int64_t stride_words = words + 3;
    std::vector<int32_t> packed(static_cast<size_t>(rows * stride_words));
    for (auto & v : packed) v = static_cast<int32_t>(rng());

    std::vector<float> ref(static_cast<size_t>(rows * kv));
    for (int64_t r = 0; r < rows; ++r) {
        const uint32_t * mw = reinterpret_cast<const uint32_t *>(packed.data() + static_cast<size_t>(r * stride_words));
        for (int64_t j = 0; j < kv; ++j) {
            ref[static_cast<size_t>(r * kv + j)] = ((mw[j >> 5] >> (j & 31)) & 1u) ? 0.0f : -INFINITY;
        }
    }

    DevBuf<int32_t> d_in;
    DevBuf<float> d_out(static_cast<size_t>(rows * kv));
    CHECK_TRUE(d_in.upload(packed), "upload mask");
    CHECK_TRUE(mask_unpack_1bit_i32_to_f32(d_in.ptr, words, stride_words, rows, kv, d_out.ptr) == LaunchStatus::OK, "mask unpack");
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<float> got;
    CHECK_TRUE(d_out.download(got, static_cast<size_t>(rows * kv)), "dl mask");
    CHECK_TRUE(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0, "mask bit-exact");
    std::printf("[PASS] test_mask_unpack (rows=%lld, kv=%lld, stride=%lld, bit-exact=1)\n",
                static_cast<long long>(rows), static_cast<long long>(kv), static_cast<long long>(stride_words));
    return true;
}

// -----------------------------------------------------------------------------
// Test 5: DIV backward (broadcast AND same-shape + accumulate)
// -----------------------------------------------------------------------------
bool test_div_bwd() {
    std::mt19937 rng(505);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    // 5a. Broadcast
    {
        const int64_t n0[4] = { 17, 5, 1, 2 };
        const int64_t n1[4] = { 1, 5, 3, 1 };
        const int64_t out_ne[4] = { 17, 5, 3, 2 };
        const int64_t nel0 = 17 * 5 * 1 * 2, nel1 = 1 * 5 * 3 * 1, out_nel = 17 * 5 * 3 * 2;
        std::vector<float> v0(nel0), v1(nel1), go(out_nel);
        for (auto & v : v0) v = dist(rng);
        for (auto & v : v1) v = dist(rng);
        for (auto & v : go) v = dist(rng);
        v1[0] = 0.0f; v1[1] = -0.0f;
        v1[2] = std::numeric_limits<float>::infinity();
        v1[3] = -std::numeric_limits<float>::infinity();
        v1[4] = std::numeric_limits<float>::quiet_NaN();

        std::vector<float> ref_g0(out_nel), ref_g1(out_nel), ref_r0(nel0, 0.0f), ref_r1(nel1, 0.0f);
        for (int64_t i3 = 0; i3 < out_ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < out_ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < out_ne[1]; ++i1) {
                    for (int64_t i0 = 0; i0 < out_ne[0]; ++i0) {
                        const size_t p = static_cast<size_t>(((i3 * out_ne[2] + i2) * out_ne[1] + i1) * out_ne[0] + i0);
                        const double a = static_cast<double>(eval_bcast_cpu(v0, n0, i0, i1, i2, i3));
                        const double b = static_cast<double>(eval_bcast_cpu(v1, n1, i0, i1, i2, i3));
                        const double inv_b = (b != 0.0 && std::isfinite(b)) ? (1.0 / b) : 0.0;
                        const double gv = static_cast<double>(go[p]);
                        ref_g0[p] = static_cast<float>(gv * inv_b);
                        ref_g1[p] = static_cast<float>(-gv * a * inv_b * inv_b);
                        const size_t j0 = static_cast<size_t>((((i3 % n0[3]) * n0[2] + (i2 % n0[2])) * n0[1] + (i1 % n0[1])) * n0[0] + (i0 % n0[0]));
                        const size_t j1 = static_cast<size_t>((((i3 % n1[3]) * n1[2] + (i2 % n1[2])) * n1[1] + (i1 % n1[1])) * n1[0] + (i0 % n1[0]));
                        ref_r0[j0] += ref_g0[p];
                        ref_r1[j1] += ref_g1[p];
                    }
                }
            }
        }
        DevBuf<float> dv0, dv1, dgo, dg0(out_nel), dg1(out_nel), dr0(nel0), dr1(nel1);
        CHECK_TRUE(dv0.upload(v0) && dv1.upload(v1) && dgo.upload(go), "upload div");
        CHECK_TRUE(div_bwd_f32(dv0.ptr, n0, dv1.ptr, n1, dgo.ptr, out_ne, dg0.ptr, dg1.ptr, false) == LaunchStatus::OK, "div_bwd_f32");
        CHECK_TRUE(broadcast_reduce_add_f32(dg0.ptr, out_ne, dr0.ptr, n0, 1.0f, false) == LaunchStatus::OK, "bcast reduce g0");
        CHECK_TRUE(broadcast_reduce_add_f32(dg1.ptr, out_ne, dr1.ptr, n1, 1.0f, false) == LaunchStatus::OK, "bcast reduce g1");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> got_g0, got_g1, got_r0, got_r1;
        CHECK_TRUE(dg0.download(got_g0, out_nel) && dg1.download(got_g1, out_nel), "dl div");
        CHECK_TRUE(dr0.download(got_r0, nel0) && dr1.download(got_r1, nel1), "dl div reduce");
        CHECK_TRUE(rel_l2(got_g0, ref_g0) <= 1e-6 && rel_l2(got_g1, ref_g1) <= 1e-6, "div full rel_l2 <= 1e-6");
        CHECK_TRUE(rel_l2(got_r0, ref_r0) <= 1e-6 && rel_l2(got_r1, ref_r1) <= 1e-6, "div reduced rel_l2 <= 1e-6");
    }

    // 5b. Same-shape DIV (covers fast kSameShape path + accumulate=true)
    {
        const int64_t sh[4] = { 64, 16, 2, 1 };
        const int64_t nel = 64 * 16 * 2;
        std::vector<float> v0(nel), v1(nel), go(nel), g0_init(nel, 0.5f), g1_init(nel, -0.25f);
        for (int64_t i = 0; i < nel; ++i) {
            v0[i] = dist(rng);
            v1[i] = dist(rng);
            if (std::fabs(v1[i]) < 0.05f) v1[i] = 0.25f;
            go[i] = dist(rng);
        }
        std::vector<float> ref_g0(nel), ref_g1(nel);
        for (int64_t i = 0; i < nel; ++i) {
            const double inv_b = 1.0 / static_cast<double>(v1[i]);
            ref_g0[i] = g0_init[i] + static_cast<float>(static_cast<double>(go[i]) * inv_b);
            ref_g1[i] = g1_init[i] + static_cast<float>(-static_cast<double>(go[i]) * static_cast<double>(v0[i]) * inv_b * inv_b);
        }
        DevBuf<float> dv0, dv1, dgo, dg0, dg1;
        CHECK_TRUE(dv0.upload(v0) && dv1.upload(v1) && dgo.upload(go) && dg0.upload(g0_init) && dg1.upload(g1_init), "upload same div");
        CHECK_TRUE(div_bwd_f32(dv0.ptr, sh, dv1.ptr, sh, dgo.ptr, sh, dg0.ptr, dg1.ptr, true) == LaunchStatus::OK, "same div accum");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> got_g0, got_g1;
        CHECK_TRUE(dg0.download(got_g0, nel) && dg1.download(got_g1, nel), "dl same div");
        CHECK_TRUE(std::memcmp(got_g0.data(), ref_g0.data(), nel * sizeof(float)) == 0, "same div g0 bit-exact");
        CHECK_TRUE(std::memcmp(got_g1.data(), ref_g1.data(), nel * sizeof(float)) == 0, "same div g1 bit-exact");
    }
    std::printf("[PASS] test_div_bwd (broadcast + same-shape accum bit-exact)\n");
    return true;
}

// -----------------------------------------------------------------------------
// Test 6: DEPTH_MIX backward + alias rejection
// -----------------------------------------------------------------------------
bool test_depth_mix() {
    std::mt19937 rng(606);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    auto run_case = [&](int64_t n, int64_t T, int64_t nq, int64_t k, float eps, float scale, bool check_alias) -> bool {
        std::vector<float> cur(static_cast<size_t>(T * n));
        std::vector<float> query(static_cast<size_t>(nq * n));
        std::vector<float> stack(static_cast<size_t>(T * k * n));
        std::vector<float> go(static_cast<size_t>(T * nq * n));
        for (auto & v : cur) v = dist(rng);
        for (auto & v : query) v = dist(rng);
        for (auto & v : stack) v = dist(rng);
        for (auto & v : go) v = dist(rng);

        std::vector<float> ref_gc(cur.size(), 0.0f), ref_gs(stack.size(), 0.0f), ref_gq(query.size(), 0.0f);
        std::vector<double> prob(static_cast<size_t>(k + 1)), dp(static_cast<size_t>(k + 1));
        std::vector<float> norm(static_cast<size_t>(n));
        for (int64_t t = 0; t < T; ++t) {
            const float * x = cur.data() + t * n;
            float * dx = ref_gc.data() + t * n;
            double ss = 0.0;
            for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
            const double inv = 1.0 / std::sqrt(ss / n + eps);
            for (int64_t i = 0; i < n; ++i) norm[static_cast<size_t>(i)] = static_cast<float>(x[i] * inv);
            auto state = [&](int64_t j) -> const float * {
                return j == k ? norm.data() : (stack.data() + (t * k + j) * n);
            };
            for (int64_t q = 0; q < nq; ++q) {
                const float * w = query.data() + q * n;
                const float * g = go.data() + (t * nq + q) * n;
                double mx = -INFINITY;
                for (int64_t j = 0; j <= k; ++j) {
                    const float * v = state(j);
                    prob[static_cast<size_t>(j)] = scale * std::inner_product(v, v + n, w, 0.0);
                    dp[static_cast<size_t>(j)] = std::inner_product(v, v + n, g, 0.0);
                    mx = std::max(mx, prob[static_cast<size_t>(j)]);
                }
                double sum = 0.0;
                for (double & p : prob) { p = std::exp(p - mx); sum += p; }
                const double mean = std::inner_product(prob.begin(), prob.end(), dp.begin(), 0.0) / sum;
                for (int64_t j = 0; j <= k; ++j) {
                    const float * v = state(j);
                    float * dv = (j == k) ? dx : (ref_gs.data() + (t * k + j) * n);
                    const float p = static_cast<float>(prob[static_cast<size_t>(j)] / sum);
                    const float ds = static_cast<float>(scale * p * (dp[static_cast<size_t>(j)] - mean));
                    for (int64_t i = 0; i < n; ++i) {
                        dv[i] += p * g[i] + ds * w[i];
                        ref_gq[static_cast<size_t>(q * n + i)] += ds * v[i];
                    }
                }
            }
            const double dot = std::inner_product(norm.begin(), norm.end(), dx, 0.0) / n;
            for (int64_t i = 0; i < n; ++i) dx[i] = static_cast<float>(inv * (dx[i] - norm[static_cast<size_t>(i)] * dot));
        }

        DevBuf<float> dc, dq, ds, dgo, dgc(cur.size()), dgq(query.size()), dgs(stack.size()), dtmp(cur.size());
        CHECK_TRUE(dc.upload(cur) && dq.upload(query) && dgo.upload(go), "upload dm");
        if (k > 0) CHECK_TRUE(ds.upload(stack), "upload dm stack");

        if (check_alias) {
            CHECK_TRUE(depth_mix_bwd_f32(dc.ptr, dq.ptr, ds.ptr, dgo.ptr, n, T, nq, k, eps, scale,
                                         dgo.ptr, dgq.ptr, dgs.ptr) == LaunchStatus::NOT_STARTED, "dm alias d_g_cur==d_g_out");
            CHECK_TRUE(depth_mix_bwd_f32(dc.ptr, dq.ptr, ds.ptr, dgo.ptr, n, T, nq, k, eps, scale,
                                         dgc.ptr, dq.ptr, dgs.ptr) == LaunchStatus::NOT_STARTED, "dm alias d_g_query==d_query");
            CHECK_TRUE(depth_mix_bwd_f32(dc.ptr, dq.ptr, ds.ptr, dgo.ptr, n, T, nq, k, eps, scale,
                                         dgc.ptr, dgq.ptr, ds.ptr) == LaunchStatus::NOT_STARTED, "dm alias d_g_stack==d_stack");
            CHECK_TRUE(depth_mix_bwd_f32(dc.ptr, dq.ptr, ds.ptr, dgo.ptr, n, T, nq, k, eps, scale,
                                         dgc.ptr, dgq.ptr, dgs.ptr, dgc.ptr, true) == LaunchStatus::NOT_STARTED, "dm alias scratch==d_g_cur");
        }

        CHECK_TRUE(depth_mix_bwd_f32(dc.ptr, dq.ptr, k > 0 ? ds.ptr : nullptr, dgo.ptr,
                                     n, T, nq, k, eps, scale,
                                     dgc.ptr, dgq.ptr, k > 0 ? dgs.ptr : nullptr) == LaunchStatus::OK, "depth_mix_bwd_f32");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> got_gc, got_gq, got_gs;
        CHECK_TRUE(dgc.download(got_gc, cur.size()) && dgq.download(got_gq, query.size()), "dl dm");
        const double ec = rel_l2(got_gc, ref_gc);
        const double eq = rel_l2(got_gq, ref_gq);
        double es = 0.0;
        if (k > 0) {
            CHECK_TRUE(dgs.download(got_gs, stack.size()), "dl dm gs");
            es = rel_l2(got_gs, ref_gs);
        }
        CHECK_TRUE(ec <= 1e-5 && eq <= 1e-5 && es <= 1e-5, "depth_mix rel_l2 <= 1e-5");
        std::printf("[PASS] test_depth_mix (n=%lld T=%lld nq=%lld k=%lld ec=%.2e eq=%.2e es=%.2e%s)\n",
                    static_cast<long long>(n), static_cast<long long>(T),
                    static_cast<long long>(nq), static_cast<long long>(k), ec, eq, es,
                    check_alias ? ", alias=rejected" : "");
        return true;
    };

    if (!run_case(311, 24, 3, 7, 1e-6f, 0.25f, true)) return false;
    if (!run_case(512, 16, 2, 0, 1e-5f, 0.5f, false)) return false;
    return true;
}

// -----------------------------------------------------------------------------
// Test 7: QWEN4_ATTN_GATE_MUL backward (including NaN passthrough)
// -----------------------------------------------------------------------------
bool test_qwen4_gate() {
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    const int64_t hd = 128, n_chunks = 37, nel = hd * n_chunks;
    std::vector<float> cur(nel), qf(2 * nel), go(nel);
    for (auto & v : cur) v = dist(rng);
    for (auto & v : qf) v = dist(rng);
    for (auto & v : go) v = dist(rng);
    qf[hd] = 100.0f;
    qf[hd + 1] = -100.0f;
    qf[hd + 2] = std::numeric_limits<float>::quiet_NaN();

    std::vector<float> ref_gc(nel), ref_gqf(2 * nel, 0.0f);
    for (int64_t c = 0; c < n_chunks; ++c) {
        for (int64_t d = 0; d < hd; ++d) {
            const float raw = qf[c * 2 * hd + hd + d];
            const float gv = std::isnan(raw) ? raw : std::clamp(raw, -40.0f, 40.0f);
            const float s = 1.0f / (1.0f + std::exp(-gv));
            const float g = go[c * hd + d];
            ref_gc[c * hd + d] = g * s;
            ref_gqf[c * 2 * hd + hd + d] = g * cur[c * hd + d] * s * (1.0f - s);
        }
    }

    DevBuf<float> dc, dq, dgo, dgc(nel), dgq(2 * nel);
    CHECK_TRUE(dc.upload(cur) && dq.upload(qf) && dgo.upload(go), "upload qwen4");
    std::vector<float> poison(2 * nel, 12345.0f);
    CHECK_TRUE(dgq.upload(poison), "poison first half");
    CHECK_TRUE(qwen4_attn_gate_mul_bwd_f32(dc.ptr, dq.ptr, dgo.ptr, nel, hd, dgc.ptr, dgq.ptr, false) == LaunchStatus::OK, "qwen4 bwd");
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<float> got_gc, got_gqf;
    CHECK_TRUE(dgc.download(got_gc, nel) && dgq.download(got_gqf, 2 * nel), "dl qwen4");
    CHECK_TRUE(std::isnan(got_gc[2]) && std::isnan(got_gqf[hd + 2]), "qwen4 NaN passthrough");
    // Mask NaN slot before L2 check
    got_gc[2] = ref_gc[2] = 0.0f;
    got_gqf[hd + 2] = ref_gqf[hd + 2] = 0.0f;
    CHECK_TRUE(rel_l2(got_gc, ref_gc) <= 1e-6 && rel_l2(got_gqf, ref_gqf) <= 1e-6, "qwen4 rel_l2 <= 1e-6");
    for (int64_t c = 0; c < n_chunks; ++c) {
        for (int64_t d = 0; d < hd; ++d) {
            CHECK_TRUE(got_gqf[c * 2 * hd + d] == 0.0f, "qwen4 first half zero");
        }
    }
    std::printf("[PASS] test_qwen4_gate (ec=%.2e eq=%.2e, NaN=passthrough)\n", rel_l2(got_gc, ref_gc), rel_l2(got_gqf, ref_gqf));
    return true;
}

// -----------------------------------------------------------------------------
// Test 8: MUL_MAT_HILO & MUL_MAT_HILO_ID (incl. lo-tier fail + alias rejection)
// -----------------------------------------------------------------------------
static bool custom_fail_on_lo(void *, int tier_idx, int64_t, int64_t, int64_t, float *, cudaStream_t) {
    return tier_idx == 0;
}

bool test_hilo(cublasHandle_t cublas) {
    std::mt19937 rng(808);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    {
        const int64_t K = 64, m_hi = 25, m_lo = 31, m_packed = m_hi + m_lo, m_logical = 50, T = 17;
        std::vector<int32_t> perm(m_packed, -1);
        std::vector<int32_t> log_ids(m_logical);
        std::iota(log_ids.begin(), log_ids.end(), 0);
        std::shuffle(log_ids.begin(), log_ids.end(), rng);
        for (int64_t i = 0; i < m_logical; ++i) perm[i] = log_ids[i];
        std::shuffle(perm.begin(), perm.end(), rng);

        std::vector<float> w_hi_f(m_hi * K), w_lo_f(m_lo * K), go(T * m_logical);
        std::vector<__half> w_hi_h(m_hi * K);
        std::vector<__nv_bfloat16> w_lo_b(m_lo * K);
        for (size_t i = 0; i < w_hi_f.size(); ++i) { w_hi_h[i] = __float2half(dist(rng)); w_hi_f[i] = __half2float(w_hi_h[i]); }
        for (size_t i = 0; i < w_lo_f.size(); ++i) { w_lo_b[i] = __float2bfloat16(dist(rng)); w_lo_f[i] = __bfloat162float(w_lo_b[i]); }
        for (auto & v : go) v = dist(rng);

        std::vector<float> ref_gin(T * K, 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t p = 0; p < m_packed; ++p) {
                const int32_t lr = perm[p];
                if (lr < 0 || lr >= m_logical) continue;
                const float g = go[t * m_logical + lr];
                const float * wr = (p < m_hi) ? (w_hi_f.data() + p * K) : (w_lo_f.data() + (p - m_hi) * K);
                for (int64_t c = 0; c < K; ++c) ref_gin[t * K + c] += g * wr[c];
            }
        }

        DevBuf<__half> d_hi;
        DevBuf<__nv_bfloat16> d_lo;
        DevBuf<int32_t> d_perm;
        DevBuf<float> d_go, d_gin(T * K), d_wblk(16 * K), d_gblk(T * 16), d_gin_init;
        CHECK_TRUE(d_hi.upload(w_hi_h) && d_lo.upload(w_lo_b) && d_perm.upload(perm) && d_go.upload(go), "upload hilo");

        HiloTierDesc thi{ HiloDtype::F16, d_hi.ptr, m_hi, 0, nullptr, nullptr };
        HiloTierDesc tlo{ HiloDtype::BF16, d_lo.ptr, m_lo, 0, nullptr, nullptr };
        HiloWorkspace ws{ d_wblk.ptr, d_wblk.n, d_gblk.ptr, d_gblk.n, nullptr, 0, 16 };

        // Alias rejection: d_g_in == d_g_out
        CHECK_TRUE(hilo_mul_mat_bwd_f32(cublas, thi, tlo, d_perm.ptr, m_logical, K, 0, d_go.ptr, T, d_go.ptr, false, ws) == LaunchStatus::NOT_STARTED,
                   "hilo alias d_g_in==d_g_out rejected");

        // Missing workspace for lo tier (F32 hi + BF16 lo with null d_w_blk) -> NOT_STARTED, d_g_in untouched (P0-1)
        std::vector<float> sentinel(T * K, 7.25f);
        CHECK_TRUE(d_gin_init.upload(sentinel), "upload sentinel");
        DevBuf<float> d_hi_f32;
        CHECK_TRUE(d_hi_f32.upload(w_hi_f), "upload hi f32");
        HiloTierDesc thi_f32{ HiloDtype::F32, d_hi_f32.ptr, m_hi, 0, nullptr, nullptr };
        HiloWorkspace ws_now{ nullptr, 0, d_gblk.ptr, d_gblk.n, nullptr, 0, 16 };
        CHECK_TRUE(hilo_mul_mat_bwd_f32(cublas, thi_f32, tlo, d_perm.ptr, m_logical, K, 0, d_go.ptr, T, d_gin_init.ptr, true, ws_now) == LaunchStatus::NOT_STARTED,
                   "hilo missing lo workspace -> NOT_STARTED");
        std::vector<float> check_s;
        CHECK_TRUE(d_gin_init.download(check_s, T * K) && std::memcmp(check_s.data(), sentinel.data(), sentinel.size() * sizeof(float)) == 0,
                   "hilo untouched after NOT_STARTED");

        // Mid-loop CUSTOM dequant failure on lo tier with accumulate=true -> FAILED_AFTER_WRITE (P0-1)
        HiloTierDesc thi_c{ HiloDtype::F32, d_hi_f32.ptr, m_hi, 0, nullptr, nullptr };
        HiloTierDesc tlo_fail{ HiloDtype::CUSTOM, nullptr, m_lo, 0, custom_fail_on_lo, nullptr };
        CHECK_TRUE(hilo_mul_mat_bwd_f32(cublas, thi_c, tlo_fail, d_perm.ptr, m_logical, K, 0, d_go.ptr, T, d_gin_init.ptr, true, ws) == LaunchStatus::FAILED_AFTER_WRITE,
                   "hilo lo-tier mid-loop fail -> FAILED_AFTER_WRITE");

        CHECK_TRUE(hilo_mul_mat_bwd_f32(cublas, thi, tlo, d_perm.ptr, m_logical, K, 0, d_go.ptr, T, d_gin.ptr, false, ws) == LaunchStatus::OK, "hilo_mul_mat_bwd");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> got;
        CHECK_TRUE(d_gin.download(got, T * K), "dl hilo");
        const double err = rel_l2(got, ref_gin);
        CHECK_TRUE(err <= 1e-5, "hilo dense rel_l2 <= 1e-5");
        std::printf("[PASS] test_hilo_dense (F16+BF16 err=%.2e, alias+NOT_STARTED+FAILED_AFTER_WRITE ok)\n", err);
    }

    {
        const int64_t K = 48, m_hi = 13, m_lo = 11, m_packed = m_hi + m_lo, m_logical = 20, E = 6;
        const int64_t T = 11, n_used = 4, x_ne1 = 2;
        std::vector<int32_t> perm(E * m_packed, -1);
        for (int64_t e = 0; e < E; ++e) {
            std::vector<int32_t> ids_l(m_logical);
            std::iota(ids_l.begin(), ids_l.end(), 0);
            std::shuffle(ids_l.begin(), ids_l.end(), rng);
            for (int64_t i = 0; i < m_logical; ++i) perm[e * m_packed + i] = ids_l[i];
            std::shuffle(perm.begin() + e * m_packed, perm.begin() + (e + 1) * m_packed, rng);
        }
        std::uniform_int_distribution<int32_t> edist(-2, static_cast<int32_t>(E - 1));
        std::vector<int32_t> ids(T * n_used);
        for (auto & v : ids) v = edist(rng);
        MoeGrouping grp;
        CHECK_TRUE(moe_group_counting_sort(ids.data(), T, n_used, E, true, grp), "hilo_id grp");

        std::vector<float> w_hi(E * m_hi * K), w_lo(E * m_lo * K), go(T * n_used * m_logical);
        for (auto & v : w_hi) v = dist(rng);
        for (auto & v : w_lo) v = dist(rng);
        for (auto & v : go) v = dist(rng);

        std::vector<float> ref_gx(T * x_ne1 * K, 0.0f);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t rk = 0; rk < n_used; ++rk) {
                const int32_t ex = ids[t * n_used + rk];
                if (ex < 0) continue;
                const int32_t * pe = perm.data() + ex * m_packed;
                const float * gt = go.data() + (t * n_used + rk) * m_logical;
                float * dst = ref_gx.data() + (t * x_ne1 + (rk % x_ne1)) * K;
                for (int64_t p = 0; p < m_packed; ++p) {
                    const int32_t lr = pe[p];
                    if (lr < 0 || lr >= m_logical) continue;
                    const float g = gt[lr];
                    const float * wr = (p < m_hi)
                        ? (w_hi.data() + (ex * m_hi + p) * K)
                        : (w_lo.data() + (ex * m_lo + (p - m_hi)) * K);
                    for (int64_t c = 0; c < K; ++c) dst[c] += g * wr[c];
                }
            }
        }

        DevBuf<float> d_hi, d_lo, d_go, d_gx(T * x_ne1 * K);
        DevBuf<int32_t> d_perm, d_st, d_sr;
        const int64_t row_blk = 8;
        DevBuf<float> d_gblk(std::max<int64_t>(1, grp.total_ns) * row_blk);
        DevBuf<float> d_ginex(std::max<int64_t>(1, grp.total_ns) * K);
        CHECK_TRUE(d_hi.upload(w_hi) && d_lo.upload(w_lo) && d_go.upload(go) &&
                   d_perm.upload(perm) && d_st.upload(grp.slot_t) && d_sr.upload(grp.slot_rk), "upload hilo_id");

        HiloTierDesc thi{ HiloDtype::F32, d_hi.ptr, m_hi, m_hi * K, nullptr, nullptr };
        HiloTierDesc tlo{ HiloDtype::F32, d_lo.ptr, m_lo, m_lo * K, nullptr, nullptr };
        HiloWorkspace ws{ nullptr, 0, d_gblk.ptr, d_gblk.n, d_ginex.ptr, d_ginex.n, row_blk };

        CHECK_TRUE(hilo_mul_mat_id_bwd_f32(
                       cublas, thi, tlo, d_perm.ptr, true, m_logical, K, E,
                       grp.active_exps.data(), grp.exp_offsets.data(), static_cast<int64_t>(grp.active_exps.size()),
                       d_st.ptr, d_sr.ptr, grp.total_ns, n_used, T, x_ne1, d_go.ptr, d_go.ptr, false, ws) == LaunchStatus::NOT_STARTED,
                   "hilo_id alias d_gx==d_g_out rejected");

        CHECK_TRUE(hilo_mul_mat_id_bwd_f32(
                       cublas, thi, tlo, d_perm.ptr, true, m_logical, K, E,
                       grp.active_exps.data(), grp.exp_offsets.data(), static_cast<int64_t>(grp.active_exps.size()),
                       d_st.ptr, d_sr.ptr, grp.total_ns, n_used, T, x_ne1, d_go.ptr, d_gx.ptr, false, ws) == LaunchStatus::OK,
                   "hilo_mul_mat_id_bwd");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> got_gx;
        CHECK_TRUE(d_gx.download(got_gx, T * x_ne1 * K), "dl hilo_id");
        const double err = rel_l2(got_gx, ref_gx);
        CHECK_TRUE(err <= 1e-5, "hilo_id rel_l2 <= 1e-5");
        std::printf("[PASS] test_hilo_id (F32 per-expert perm, x_ne1<n_used, err=%.2e, alias=rejected)\n", err);
    }
    return true;
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 2;
    }
    std::printf("Running test_misc on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasCreate failed\n");
        return 2;
    }
    cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH);

    test_moe_grouping();
    test_rowdot();
    test_set_rows();
    test_mask_unpack();
    test_div_bwd();
    test_depth_mix();
    test_qwen4_gate();
    test_hilo(cublas);

    cublasDestroy(cublas);
    if (g_failures == 0) {
        std::printf("ALL S3 TESTS PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "S3 TESTS FAILED (%d failures)\n", g_failures);
    return 1;
}
