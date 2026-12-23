// Standalone CPU unit test verifying non-finite (NaN / +Inf / -Inf) guards in
// llama_token_data_array_partial_sort_inplace and llama_sampler_softmax_impl.
// Mirrors the static helpers in src/llama-sampler.cpp so it runs standalone with:
//   g++ -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -fsanitize=undefined,address tests/test-sampler-nan.cpp -o /tmp/test-sampler-nan && /tmp/test-sampler-nan
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <vector>

using llama_token = int32_t;

struct llama_token_data {
    llama_token id;
    float logit;
    float p;
};

struct llama_token_data_array {
    llama_token_data * data;
    size_t size;
    int64_t selected;
    bool sorted;
};

#define GGML_ASSERT(x) assert(x)
#define LLAMA_LOG_INFO(...) ((void)0)
static inline bool llama_log_once(std::atomic<int> & f) { return f.exchange(0) != 0; }

static inline float llama_logit_sort_key(float v) {
    return std::isnan(v) ? -INFINITY : v;
}

static void llama_token_data_array_partial_sort_impl(const llama_token_data_array & cur, int npartial, std::vector<llama_token_data> & res) {
    static const auto comp = [](const llama_token_data & a, const llama_token_data & b) {
        return llama_logit_sort_key(a.logit) > llama_logit_sort_key(b.logit);
    };

    constexpr int   nbuckets     = 128;
    constexpr float bucket_low   = -10.0f;
    constexpr float bucket_high  =  10.0f;
    constexpr float bucket_scale = nbuckets/(bucket_high - bucket_low);
    constexpr float bucket_inter = -bucket_low * bucket_scale;

    std::vector<int> bucket_idx;
    std::vector<int> histo(nbuckets, 0);
    std::vector<llama_token_data*> bucket_ptrs;
    bucket_idx.reserve(cur.size);

    for (int i = 0; i < (int)cur.size; ++i) {
        const float val = cur.data[i].logit;
        int ib;
        if (std::isnan(val) || val <= bucket_low) {
            ib = 0;
        } else if (val >= bucket_high) {
            ib = nbuckets - 1;
        } else {
            ib = int(bucket_scale * val + bucket_inter);
            ib = std::max(0, std::min(nbuckets - 1, ib));
        }
        bucket_idx.push_back(ib);
        ++histo[ib];
    }
    int nhave = 0;
    int ib = nbuckets - 1;
    for ( ; ib >= 0; --ib) {
        nhave += histo[ib];
        if (nhave >= npartial) {
            break;
        }
    }
    res.resize(nhave);
    auto * ptr = res.data();
    bucket_ptrs.reserve(nbuckets - ib);
    for (int j = nbuckets - 1; j >= ib; --j) {
        bucket_ptrs.push_back(ptr);
        ptr += histo[j];
    }
    for (int i = 0; i < (int)cur.size; ++i) {
        int j = bucket_idx[i];
        if (j >= ib) {
            *bucket_ptrs[nbuckets - 1 - j]++ = cur.data[i];
        }
    }
    ptr = res.data();
    int ndone = 0;
    for (int j = nbuckets - 1; j > ib; --j) {
        std::sort(ptr, ptr + histo[j], comp);
        ptr += histo[j];
        ndone += histo[j];
    }
    std::partial_sort(ptr, ptr + npartial - ndone, ptr + histo[ib], comp);
}

static void llama_token_data_array_partial_sort_inplace(llama_token_data_array * cur_p, int npartial) {
    if (cur_p->size == 0 || npartial <= 0) {
        if (npartial <= 0) {
            cur_p->size = 0;
        }
        cur_p->sorted = true;
        return;
    }

    npartial = std::min(npartial, (int) cur_p->size);

    static const auto comp = [](const llama_token_data & a, const llama_token_data & b) {
        return llama_logit_sort_key(a.logit) > llama_logit_sort_key(b.logit);
    };

    if (npartial <= 128) {
        std::partial_sort(cur_p->data, cur_p->data + npartial, cur_p->data + cur_p->size, comp);
        cur_p->size = npartial;
        cur_p->sorted = true;
        return;
    }

    std::vector<llama_token_data> tmp;
    llama_token_data_array_partial_sort_impl(*cur_p, npartial, tmp);
    std::copy(tmp.data(), tmp.data() + npartial, cur_p->data);
    cur_p->size = npartial;
    cur_p->sorted = true;
}

static void llama_sampler_softmax_impl(llama_token_data_array * cur_p, bool do_sort) {
    GGML_ASSERT(cur_p->size > 0);
    if (do_sort && !cur_p->sorted) {
        llama_token_data_array_partial_sort_inplace(cur_p, cur_p->size);
    }
    float  max_l     = -INFINITY;
    size_t n_pos_inf = 0;
    for (size_t i = 0; i < cur_p->size; ++i) {
        const float l = cur_p->data[i].logit;
        if (std::isfinite(l)) {
            if (l > max_l) {
                max_l = l;
            }
        } else if (l == INFINITY) {
            ++n_pos_inf;
        }
    }
    if (n_pos_inf > 0) {
        const float p_inf = 1.0f / (float) n_pos_inf;
        for (size_t i = 0; i < cur_p->size; ++i) {
            cur_p->data[i].p = (cur_p->data[i].logit == INFINITY) ? p_inf : 0.0f;
        }
        return;
    }
    if (!std::isfinite(max_l)) {
        const float u = 1.0f / (float) cur_p->size;
        for (size_t i = 0; i < cur_p->size; ++i) {
            cur_p->data[i].p = u;
        }
        return;
    }
    float cum_sum = 0.0f;
    for (size_t i = 0; i < cur_p->size; ++i) {
        const float l = cur_p->data[i].logit;
        const float p = std::isfinite(l) ? expf(l - max_l) : 0.0f;
        cur_p->data[i].p = p;
        cum_sum += p;
    }
    if (!(cum_sum > 0.0f) || !std::isfinite(cum_sum)) {
        const float u = 1.0f / (float) cur_p->size;
        for (size_t i = 0; i < cur_p->size; ++i) {
            cur_p->data[i].p = u;
        }
        return;
    }
    for (size_t i = 0; i < cur_p->size; ++i) {
        cur_p->data[i].p /= cum_sum;
    }
}

static void check_finite_dist(const std::vector<llama_token_data> & v, const char * label) {
    float sum = 0.0f;
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(v[i].p) || v[i].p < 0.0f) {
            std::fprintf(stderr, "FAIL [%s]: non-finite/negative p[%zu]=%g\n", label, i, (double) v[i].p);
            std::exit(1);
        }
        sum += v[i].p;
    }
    if (!std::isfinite(sum) || std::fabs(sum - 1.0f) > 1e-4f) {
        std::fprintf(stderr, "FAIL [%s]: bad probability sum=%g\n", label, (double) sum);
        std::exit(1);
    }
}

int main() {
    const float nan  = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // 1. Mixed finite + NaN + -Inf (both small partial_sort and bucket >128 path).
    for (size_t n : { (size_t) 16, (size_t) 512 }) {
        std::vector<llama_token_data> a(n), b(n);
        for (size_t i = 0; i < n; ++i) {
            float l = (i % 5 == 0) ? nan : (i % 7 == 0) ? ninf : (float) ((int) i - 10) * 0.25f;
            a[i] = { (llama_token) i, l, 0.0f };
            b[i] = a[i];
        }
        llama_token_data_array ca{ a.data(), a.size(), -1, false };
        llama_token_data_array cb{ b.data(), b.size(), -1, false };
        llama_sampler_softmax_impl(&ca, true);
        llama_sampler_softmax_impl(&cb, true);
        check_finite_dist(a, n == 16 ? "mixed-16" : "mixed-512");
        for (size_t i = 0; i < n; ++i) {
            assert(a[i].id == b[i].id && a[i].p == b[i].p);
            if (std::isnan(a[i].logit) || a[i].logit == ninf) {
                assert(a[i].p == 0.0f);
            }
        }
        // Highest sorted entry must be finite and strictly >= all others.
        assert(std::isfinite(a[0].logit));
        for (size_t i = 1; i < n; ++i) {
            assert(llama_logit_sort_key(a[i - 1].logit) >= llama_logit_sort_key(a[i].logit));
        }
    }

    // 2. +Inf tie row + NaN + finite: mass splits evenly across +Inf entries only.
    {
        std::vector<llama_token_data> a = {
            { 0, 1.0f, 0.0f }, { 1, nan, 0.0f }, { 2, pinf, 0.0f },
            { 3, ninf, 0.0f }, { 4, pinf, 0.0f }, { 5, 1e30f, 0.0f },
        };
        llama_token_data_array ca{ a.data(), a.size(), -1, false };
        llama_sampler_softmax_impl(&ca, true);
        check_finite_dist(a, "pos-inf-tie");
        assert(a[0].logit == pinf && a[1].logit == pinf);
        assert(std::fabs(a[0].p - 0.5f) < 1e-6f && std::fabs(a[1].p - 0.5f) < 1e-6f);
        for (size_t i = 2; i < a.size(); ++i) {
            assert(a[i].p == 0.0f);
        }
    }

    // 3. Large >128 bucket path with +Inf and NaN (verifies no UB int cast of +/-Inf or NaN).
    {
        const size_t n = 300;
        std::vector<llama_token_data> a(n);
        for (size_t i = 0; i < n; ++i) {
            float l = (i == 42 || i == 250) ? pinf : (i % 3 == 0) ? nan : (i % 11 == 0) ? 1e20f : -2.0f;
            a[i] = { (llama_token) i, l, 0.0f };
        }
        llama_token_data_array ca{ a.data(), a.size(), -1, false };
        llama_token_data_array_partial_sort_inplace(&ca, 200);
        assert(ca.sorted && ca.size == 200);
        assert(a[0].logit == pinf && a[1].logit == pinf);
        for (size_t i = 1; i < ca.size; ++i) {
            assert(llama_logit_sort_key(a[i - 1].logit) >= llama_logit_sort_key(a[i].logit));
        }
        llama_sampler_softmax_impl(&ca, false);
        a.resize(ca.size);
        check_finite_dist(a, "bucket-pos-inf-nan");
        assert(std::fabs(a[0].p - 0.5f) < 1e-6f && std::fabs(a[1].p - 0.5f) < 1e-6f);
    }

    // 4. All-NaN and all--Inf rows fall back deterministically to uniform finite weights.
    for (float fill : { nan, ninf }) {
        std::vector<llama_token_data> a(8);
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = { (llama_token) i, fill, 0.0f };
        }
        llama_token_data_array ca{ a.data(), a.size(), -1, false };
        llama_sampler_softmax_impl(&ca, true);
        check_finite_dist(a, std::isnan(fill) ? "all-nan" : "all-ninf");
        for (const auto & d : a) {
            assert(std::fabs(d.p - 0.125f) < 1e-6f);
        }
    }

    std::printf("test-sampler-nan: PASS\n");
    return 0;
}
