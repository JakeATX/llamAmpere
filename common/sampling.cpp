#include "sampling.h"

#include "arg.h"
#include "common.h"
#include "chat.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"
#include "sampling-hash.h"
#include "speculative-gumbel.h"
#include "spec-tree1seq.h"

#include "../src/llama-ext.h" // staging sampler APIs

#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cctype>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <mutex>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

// not with an MSVC target: __builtin_cpu_supports needs the compiler-rt __cpu_model, which is not linked there
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define COMMON_TOPK_AVX2 1
#else
#define COMMON_TOPK_AVX2 0
#endif

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

// Inspect only complete blocks, stopping before the first block that can alter
// the heap. The caller still visits every winning candidate in original ID order.
#if COMMON_TOPK_AVX2
__attribute__((target("avx2")))
static int32_t common_sampler_topk_skip_avx2(const float * logits, int32_t i, int32_t end, float threshold) {
    const __m256 t = _mm256_set1_ps(threshold);
    while (end - i >= 32) {
        const __m256 a = _mm256_cmp_ps(_mm256_loadu_ps(logits + i), t, _CMP_GT_OQ);
        const __m256 b = _mm256_cmp_ps(_mm256_loadu_ps(logits + i + 8), t, _CMP_GT_OQ);
        const __m256 c = _mm256_cmp_ps(_mm256_loadu_ps(logits + i + 16), t, _CMP_GT_OQ);
        const __m256 d = _mm256_cmp_ps(_mm256_loadu_ps(logits + i + 24), t, _CMP_GT_OQ);
        if (_mm256_movemask_ps(_mm256_or_ps(_mm256_or_ps(a, b), _mm256_or_ps(c, d)))) {
            break;
        }
        i += 32;
    }
    return i;
}

static bool common_sampler_topk_use_avx2() {
    static const bool avx2 = [] {
        const char * enabled = std::getenv("LLAMA_BOOKKEEP_TOPK_AVX2");
        return (!enabled || std::atoi(enabled) != 0) && __builtin_cpu_supports("avx2");  // default on (owner 2026-10-22); 0 turns it off
    }();
    return avx2;
}
#endif

// The same result as llama_sampler_top_k (std::partial_sort with comp a.logit > b.logit over the full
// {id, logit, 0} array), ids and order included for equal logits: the heap select is replayed step by step
// (libstdc++ __heap_select / __adjust_heap / __push_heap). Banned ids are sorted, unique and in range;
// they have -inf in the initial heap and cannot replace its top during the subsequent scan.
static void common_sampler_topk_exact_impl(
        const float * logits, int32_t n, int32_t k, std::vector<llama_token_data> & cur,
        const llama_token * banned, size_t n_banned) {
    static const auto comp = [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit;
    };
    cur.resize(k);
    llama_token_data * h = cur.data();
    for (int32_t i = 0; i < k; ++i) {
        h[i] = llama_token_data{i, logits[i], 0.0f};
    }
    size_t next_ban = 0;
    while (next_ban < n_banned && banned[next_ban] < k) {
        h[banned[next_ban++]].logit = -INFINITY;
    }
    std::make_heap(h, h + k, comp);

    // replace the heap top by v and restore the heap, as libstdc++ __pop_heap(first, middle, i) does
    const auto replace_top = [&](const llama_token_data & v) {
        const int64_t len = k;
        int64_t hole = 0;
        int64_t child = 0;
        while (child < (len - 1) / 2) {
            child = 2 * (child + 1);
            if (comp(h[child], h[child - 1])) {
                child--;
            }
            h[hole] = h[child];
            hole = child;
        }
        if ((len & 1) == 0 && child == (len - 2) / 2) {
            child = 2 * (child + 1);
            h[hole] = h[child - 1];
            hole = child - 1;
        }
        int64_t parent = (hole - 1) / 2;
        while (hole > 0 && comp(h[parent], v)) {
            h[hole] = h[parent];
            hole = parent;
            parent = (hole - 1) / 2;
        }
        h[hole] = v;
    };

#if COMMON_TOPK_AVX2
    const bool avx2 = common_sampler_topk_use_avx2();
#endif
    // A block is skipped only when none of its logits beats the current heap top.
    // Splitting at bans changes no heap operations: -inf never beats that top, even if it is NaN.
    const auto scan_range = [&](int32_t i, const int32_t end) {
        constexpr int32_t B = 32;
        while (i < end) {
#if COMMON_TOPK_AVX2
            if (avx2) {
                i = common_sampler_topk_skip_avx2(logits, i, end, h[0].logit);
                if (i == end) { break; }
            }
#endif
            if (end - i >= B) {
#if COMMON_TOPK_AVX2
                if (!avx2) {
#endif
                const float t = h[0].logit;
                int c = 0;
                for (int32_t j = 0; j < B; ++j) {
                    c += logits[i + j] > t ? 1 : 0;
                }
                if (c == 0) {
                    i += B;
                    continue;
                }
#if COMMON_TOPK_AVX2
                }
#endif
                for (const int32_t block_end = i + B; i < block_end; ++i) {
                    if (logits[i] > h[0].logit) {
                        replace_top(llama_token_data{i, logits[i], 0.0f});
                    }
                }
            } else {
                if (logits[i] > h[0].logit) {
                    replace_top(llama_token_data{i, logits[i], 0.0f});
                }
                ++i;
            }
        }
    };
    int32_t begin = k;
    for (; next_ban < n_banned; ++next_ban) {
        scan_range(begin, banned[next_ban]);
        begin = banned[next_ban] + 1;
    }
    scan_range(begin, n);
    std::sort_heap(h, h + k, comp);
}

void common_sampler_topk_exact(const float * logits, int32_t n, int32_t k, std::vector<llama_token_data> & cur) {
    common_sampler_topk_exact_impl(logits, n, k, cur, nullptr, 0);
}

float common_sampler_min_p_exact(const float * logits, int32_t n, float p, std::vector<llama_token_data> & cur) {
    cur.clear();
    const float log_p = logf(p);
    float max_logit = -FLT_MAX;
    float min_logit = max_logit + log_p;
#if COMMON_TOPK_AVX2
    const bool avx2 = common_sampler_topk_use_avx2();
#endif
    // The running threshold never falls, so a logit below it is also below the final one.
    for (int32_t i = 0; i < n; ) {
#if COMMON_TOPK_AVX2
        if (avx2) {
            // skips on >, and x > the float below min_logit is x >= min_logit
            i = common_sampler_topk_skip_avx2(logits, i, n, std::nextafter(min_logit, -INFINITY));
        }
#endif
        for (const int32_t end = std::min(i + 32, n); i < end; ++i) {
            if (logits[i] >= min_logit) {
                cur.push_back(llama_token_data{i, logits[i], 0.0f});
                max_logit = std::max(max_logit, logits[i]);
                min_logit = max_logit + log_p;
            }
        }
    }
    cur.erase(std::remove_if(cur.begin(), cur.end(), [&](const llama_token_data & c) { return c.logit < min_logit; }), cur.end());
    return max_logit;
}

bool common_sampler_topk_biases_supported(const std::vector<llama_logit_bias> & biases) {
    std::unordered_map<llama_token, float> seen;
    for (const auto & lb : biases) {
        const auto entry = seen.emplace(lb.token, lb.bias);
        if (!entry.second && (entry.first->second != -INFINITY || lb.bias != -INFINITY)) {
            return false;
        }
    }
    return true;
}

bool common_sampler_topk_exact_biased(
        const float * logits, int32_t n, int32_t k, const std::vector<llama_logit_bias> & biases,
        std::vector<float> & scratch, std::vector<llama_token_data> & cur) {
    // Repeated bans are idempotent only when their inputs do not produce a NaN.
    bool only_bans = true;
    for (const auto & lb : biases) {
        only_bans = only_bans && lb.bias == -INFINITY;
        if (lb.token >= 0 && lb.token < n && lb.bias == -INFINITY &&
                !std::isfinite(logits[lb.token]) && logits[lb.token] != -INFINITY) {
            return false;
        }
    }
    if (only_bans) {
        std::vector<llama_token> banned;
        banned.reserve(biases.size());
        for (const auto & lb : biases) {
            if (lb.token >= 0 && lb.token < n) {
                banned.push_back(lb.token);
            }
        }
        std::sort(banned.begin(), banned.end());
        banned.erase(std::unique(banned.begin(), banned.end()), banned.end());
        common_sampler_topk_exact_impl(logits, n, k, cur, banned.data(), banned.size());
    } else {
        scratch.resize(n);
        std::memcpy(scratch.data(), logits, n * sizeof(float));
        for (const auto & lb : biases) {
            if (lb.token >= 0 && lb.token < n) {
                scratch[lb.token] += lb.bias;
            }
        }
        common_sampler_topk_exact(scratch.data(), n, k, cur);
    }
    // The chain still applies its bias sampler to the compact candidates.
    for (auto & c : cur) {
        c.logit = logits[c.id];
    }
    return true;
}

// LLAMA_RTB_HASHSAMPLE=1 (test mode, default off): the chain's final draw is a Gumbel-max keyed by (seed, output
// index, token id), see sampling-hash.h. The output index counts the tokens this sampler accepted.
bool common_sampler_rtb_hash_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_RTB_HASHSAMPLE");
        const bool on = e && (strcmp(e, "1") == 0 || strcmp(e, "on") == 0 || strcmp(e, "true") == 0);
        if (on) {
            LOG_INF("%s: counter-keyed Gumbel-max sampler enabled (LLAMA_RTB_HASHSAMPLE=1, identity check mode)\n", "common_sampler_rtb_hash_enabled");
        }
        return on;
    }();
    return v;
}

namespace {
struct rtb_hash_dist_ctx {
    uint64_t seed;
    uint64_t n; // tokens accepted so far
};

const char * rtb_hash_dist_name(const struct llama_sampler * /*smpl*/) {
    return "rtb-hash-dist";
}

void rtb_hash_dist_accept(struct llama_sampler * smpl, llama_token /*token*/) {
    ((rtb_hash_dist_ctx *) smpl->ctx)->n++;
}

void rtb_hash_dist_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    if (cur_p->size == 0) {
        cur_p->selected = -1;
        return;
    }
    const auto * c = (const rtb_hash_dist_ctx *) smpl->ctx;
    int64_t best = -1;
    double  best_v = -INFINITY;
    float   max_l  = -INFINITY;
    for (size_t i = 0; i < cur_p->size; ++i) {
        const float l = cur_p->data[i].logit;
        if (!std::isfinite(l)) {
            continue;
        }
        if (l > max_l) {
            max_l = l;
        }
        const double v = (double) l + rtb::hash_gumbel(c->seed, c->n, cur_p->data[i].id);
        if (v > best_v || (v == best_v && best >= 0 && cur_p->data[i].id < cur_p->data[best].id)) {
            best_v = v;
            best   = (int64_t) i;
        }
    }
    cur_p->selected = best >= 0 ? best : 0;
    if (std::isfinite(max_l)) {
        double sum = 0.0;
        for (size_t i = 0; i < cur_p->size; ++i) {
            const float l = cur_p->data[i].logit;
            const float p = std::isfinite(l) ? std::exp(l - max_l) : 0.0f;
            cur_p->data[i].p = p;
            sum += (double) p;
        }
        if (sum > 0.0) {
            for (size_t i = 0; i < cur_p->size; ++i) {
                cur_p->data[i].p = (float) ((double) cur_p->data[i].p / sum);
            }
        }
    }
}

void rtb_hash_dist_reset(struct llama_sampler * smpl) {
    ((rtb_hash_dist_ctx *) smpl->ctx)->n = 0;
}

struct llama_sampler * rtb_hash_dist_clone(const struct llama_sampler * smpl);

void rtb_hash_dist_free(struct llama_sampler * smpl) {
    delete (rtb_hash_dist_ctx *) smpl->ctx;
}

void rtb_hash_dist_copy_state(const struct llama_sampler * src, struct llama_sampler * dst) {
    *(rtb_hash_dist_ctx *) dst->ctx = *(const rtb_hash_dist_ctx *) src->ctx;
}

struct llama_sampler_i rtb_hash_dist_iface = {
    /* .name              = */ rtb_hash_dist_name,
    /* .accept            = */ rtb_hash_dist_accept,
    /* .apply             = */ rtb_hash_dist_apply,
    /* .reset             = */ rtb_hash_dist_reset,
    /* .clone             = */ rtb_hash_dist_clone,
    /* .free              = */ rtb_hash_dist_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
    /* .backend_reset     = */ nullptr,
    /* .copy_state        = */ rtb_hash_dist_copy_state,
};

struct llama_sampler * rtb_hash_dist_clone(const struct llama_sampler * smpl) {
    const auto * c = (const rtb_hash_dist_ctx *) smpl->ctx;
    return llama_sampler_init(&rtb_hash_dist_iface, new rtb_hash_dist_ctx { c->seed, c->n });
}

struct shared_gumbel_dist_ctx {
    uint64_t seed;
    uint64_t pos;
    uint32_t domain;
};

const char * shared_gumbel_dist_name(const struct llama_sampler * /*smpl*/) {
    return "shared-gumbel-dist";
}

void shared_gumbel_dist_accept(struct llama_sampler * smpl, llama_token /*token*/) {
    ((shared_gumbel_dist_ctx *) smpl->ctx)->pos++;
}

void shared_gumbel_dist_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    const auto * c = (const shared_gumbel_dist_ctx *) smpl->ctx;
    common_spec_gumbel_select(cur_p, c->seed, c->pos, c->domain);
}

void shared_gumbel_dist_reset(struct llama_sampler * smpl) {
    ((shared_gumbel_dist_ctx *) smpl->ctx)->pos = 0;
}

struct llama_sampler * shared_gumbel_dist_clone(const struct llama_sampler * smpl);

void shared_gumbel_dist_free(struct llama_sampler * smpl) {
    delete (shared_gumbel_dist_ctx *) smpl->ctx;
}

void shared_gumbel_dist_copy_state(const struct llama_sampler * src, struct llama_sampler * dst) {
    *(shared_gumbel_dist_ctx *) dst->ctx = *(const shared_gumbel_dist_ctx *) src->ctx;
}

struct llama_sampler_i shared_gumbel_dist_iface = {
    /* .name              = */ shared_gumbel_dist_name,
    /* .accept            = */ shared_gumbel_dist_accept,
    /* .apply             = */ shared_gumbel_dist_apply,
    /* .reset             = */ shared_gumbel_dist_reset,
    /* .clone             = */ shared_gumbel_dist_clone,
    /* .free              = */ shared_gumbel_dist_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
    /* .backend_reset     = */ nullptr,
    /* .copy_state        = */ shared_gumbel_dist_copy_state,
};

struct llama_sampler * shared_gumbel_dist_clone(const struct llama_sampler * smpl) {
    const auto * c = (const shared_gumbel_dist_ctx *) smpl->ctx;
    return llama_sampler_init(&shared_gumbel_dist_iface, new shared_gumbel_dist_ctx { c->seed, c->pos, c->domain });
}
} // namespace

bool common_sampler_shared_gumbel_enabled() {
    static const bool on = [] {
        const bool v = common_spec_gumbel_env_enabled();
        if (v) {
            LOG_INF("%s: shared position-keyed Philox Gumbel-max sampler enabled (LLAMA_SPEC_SHARED_GUMBEL=1)\n",
                    "common_sampler_shared_gumbel_enabled");
        }
        return v;
    }();
    return on;
}

struct llama_sampler * common_sampler_init_shared_gumbel(uint32_t seed, uint64_t start_pos, uint32_t domain) {
    return llama_sampler_init(&shared_gumbel_dist_iface, new shared_gumbel_dist_ctx { (uint64_t) seed, start_pos, domain });
}

bool common_sampler_coupled_gumbel_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_SPEC_COUPLED_GUMBEL");
        const bool on = e && atoi(e) != 0;
        if (on) {
            LOG_INF("%s: noise-coupled target sampler enabled (LLAMA_SPEC_COUPLED_GUMBEL=1)\n", "common_sampler_coupled_gumbel_enabled");
        }
        return on;
    }();
    return v;
}

struct llama_sampler * common_sampler_init_keyed_dist(uint64_t seed) {
    return llama_sampler_init(&rtb_hash_dist_iface, new rtb_hash_dist_ctx { seed, 0 });
}

bool common_sampler_chain_keyed_state(const struct llama_sampler * chain, uint64_t & seed, uint64_t & n) {
    if (chain == nullptr) {
        return false;
    }
    const llama_sampler * last = llama_sampler_chain_get(const_cast<llama_sampler *>(chain), llama_sampler_chain_n(chain) - 1);
    if (last == nullptr || last->iface != &rtb_hash_dist_iface) {
        return false;
    }
    const auto * c = (const rtb_hash_dist_ctx *) last->ctx;
    seed = c->seed;
    n    = c->n;
    return true;
}

static bool common_sampler_output_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_BOOKKEEP_OUTPUT");
        return !e || atoi(e) != 0;  // default on (owner 2026-10-22); 0 turns it off
    }();
    return enabled;
}

// fork HOSTCPU-2: LLAMA_BOOKKEEP_TIMING=1 counts candidate preparation (diagnostic; off = no clock reads)
static bool common_sampler_bookkeep_timing() {
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_BOOKKEEP_TIMING");
        return e && atoi(e) != 0;
    }();
    return enabled;
}

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    void reset() {
        prev.clear();
        sampled_backend = false;
        sampled_backend_has_probs = false;

        llama_sampler_reset(chain);
        if (greedy_backend) {
            llama_sampler_reset(greedy_backend);
        }
        if (topk_backend) {
            llama_sampler_reset(topk_backend);
        }
    }

    void set_logits(struct llama_context * ctx, int idx, const llama_sampler_output * output = nullptr) {
        const bool timing = common_sampler_bookkeep_timing();
        const auto prepare_timer = common_time_meas(prep_perf.prepare_us, !timing);
        if (timing) { ++prep_perf.prepare_calls; }
        const float *       sampled_probs  = output ? output->probs      : llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = output ? output->logits     : llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = output ? output->candidates : llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = output ? output->probs_count : llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits ? sampled_logits[i] : 0.0f, sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = output ? output->logits_count : llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = output ? output->raw_logits : llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            if (fused_top_k > 0 && fused_top_k < n_vocab && grmr == nullptr && rbudget == nullptr) {
                const auto select_timer = common_time_meas(prep_perf.fused_topk_us, !timing);
                if (timing) { ++prep_perf.fused_topk_calls; }
                bool fused;
                if (fused_topk_bias.empty()) {
                    common_sampler_topk_exact(logits, n_vocab, fused_top_k, cur);
                    fused = true;
                } else {
                    fused = common_sampler_topk_exact_biased(logits, n_vocab, fused_top_k, fused_topk_bias, fused_topk_scratch, cur);
                }
                if (fused) {
                    cur_p = { cur.data(), cur.size(), -1, true };
                    return;
                }
            }
            cur.resize(n_vocab);
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    // fork: loads only the candidates that a leading min-p sampler keeps, in id order, and applies the reasoning budget to them.
    // The kept set follows from the largest logit alone, so it is exact while one candidate with that logit is not banned.
    // Returns false if the full candidate array is needed.
    bool set_logits_min_p(struct llama_context * ctx, int idx, const llama_sampler_output * output) {
        if (!fused_min_p ||
                (output ? output->probs  : llama_get_sampled_probs_ith (ctx, idx)) != nullptr ||
                (output ? output->logits : llama_get_sampled_logits_ith(ctx, idx)) != nullptr) {
            return false;
        }
        const float * logits = output ? output->raw_logits : llama_get_logits_ith(ctx, idx);
        GGML_ASSERT(logits != nullptr);

        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        const bool timing = common_sampler_bookkeep_timing();
        float max_logit;
        {
            const auto prepare_timer = common_time_meas(prep_perf.prepare_us, !timing);
            max_logit = common_sampler_min_p_exact(logits, n_vocab, params.min_p, cur);
        }
        cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(rbudget, &cur_p);

        const bool exact = std::any_of(cur.begin(), cur.end(), [&](const llama_token_data & c) {
            return c.logit == max_logit && std::find(ban_tokens.begin(), ban_tokens.end(), c.id) == ban_tokens.end();
        });
        if (timing && exact) { ++prep_perf.prepare_calls; } // otherwise set_logits counts this call
        return exact;
    }

    // fork: LLAMA_SAMPLER_MIN_P_FUSED (default on): the first live sampler of the chain is min-p
    bool fused_min_p = false;

    // [BLF] Single-sync batched GPU logit filter config + CPU tail start index in `chain`
    llama_logit_filter_config blf_cfg {};
    int32_t                   blf_first_cpu_idx = -1;

    // LLAMA_SAMPLER_TOPK_FUSED=1: exact leading top-k (0 = off). LLAMA_BOOKKEEP_SAMPLER=1 also permits logit bias.
    int32_t fused_top_k = 0;
    std::vector<llama_logit_bias> fused_topk_bias {};
    std::vector<float> fused_topk_scratch {};

    // [V082-TOOLSAMP] GPU top-K / greedy sampling with grammars, reasoning budgets, and multi-row penalties
    int32_t gpu_top_k                  = 0;  // leading top-k eligible for GPU topk_backend (may include active penalties)
    int32_t topk_backend_first_cpu_idx = 0;  // first chain index CPU must still run after GPU topk_backend
    int32_t chain_penalties_idx        = -1; // index of active penalties sampler in `chain`, or -1
    bool    has_active_penalties       = false;
    bool    topk_backend_has_penalties = false; // true ONLY when penalties sit BEFORE top-k in `chain`
    bool    has_pos_inf_bias           = false;
    bool    ids_inputs_ok              = false;
    std::vector<llama_logit_bias> merged_bias_folded {};
    std::vector<llama_logit_bias> finite_biases {};
    std::vector<llama_token>      ban_tokens {};
    std::vector<uint32_t>         grammar_bitmask_buf {};
    std::vector<float>            fallback_logits_buf {};
    std::vector<int32_t>          pen_ids_buf {};
    std::vector<int32_t>          pen_counts_buf {};
    bool    toolsamp_logged            = false;

    // Status of the most recent sample, refreshed before the p/q acceptance check.
    bool sampled_backend = false;
    bool sampled_backend_has_probs = false;
    common_sampler_prep_perf prep_perf {};


    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;
    llama_sampler * greedy_backend = nullptr;
    llama_sampler * topk_backend   = nullptr; // [top-k K] chain for the card-side candidate download
    // true when greedy_backend is [logit-bias, greedy] rather than a bare [greedy]: a biased chain really
    // runs a backend graph, so it has to have been offloaded before it can be trusted
    bool greedy_backend_biased = false;

    // exact p/q verification: its own generator (independent of the chain's dist sampler, whose draws the
    // proof needs untouched) and per-request counters
    uint32_t pq_seed = 0x9e3779b9u;
    std::mt19937 pq_rng{pq_seed};
    common_sampler_pq_stats pq_stats = {};

    // target top-1 probability (request-matched distribution, after the sampler chain) of every position the last
    // sample_and_accept_n_pq call looked at; a free by-product used by the CDEPTH draft-depth policy. -1 = unknown
    std::vector<float> top1_trace {};
    std::vector<float> pq_trace {}; // MTPPUNCT LLAMA_SPEC_TOKLOG: per verified draft position p(d), sum_x min(p, q) (-1 = id match)
    int32_t first_rescue = -1; // [MBFIX] position of the last pq verify call's first mode-biased rescue (-1 = none)
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

// tokens of the generation prompt that the template already placed in the prompt
static std::vector<llama_token> common_sampler_prefill_tokens(const llama_vocab * vocab, const common_params_sampling & params) {
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }
    return prefill_tokens;
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (common_chat_upstream_enabled() && !common_grammar_value(params.grammar).empty()) {
        // [LLAMA_CHAT_UPSTREAM] upstream rule: a grammar can end only on EOG, so a banned EOG leaves no candidate
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    if (common_chat_upstream_enabled()) {
                        llama_sampler_free(chain);
                        throw std::runtime_error("unknown grammar trigger type: " + std::to_string(trigger.type));
                    }
                    GGML_ASSERT(false && "unknown trigger type");
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    const std::vector<llama_token> prefill_tokens = common_sampler_prefill_tokens(vocab, params);

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    std::vector<llama_logit_bias> merged_bias = params.logit_bias;

    // logit bias: user biases + model suppress tokens (-INFINITY)
    {
        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged_bias.push_back({ suppress[i], -INFINITY });
        }

        if (!merged_bias.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged_bias.size(), merged_bias.data()));
        }
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // Keep distribution sampling when callers request probabilities.
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
                 (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            const bool coupled = common_sampler_coupled_gumbel_enabled();
            // the default seed means random: without this every unseeded reply to a prompt would be the same
            const uint32_t key = (coupled || common_sampler_shared_gumbel_enabled()) && params.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : params.seed;
            samplers.push_back(greedy ? llama_sampler_init_greedy()
                                      : (coupled || common_sampler_rtb_hash_enabled() ? common_sampler_init_keyed_dist(key)
                                         : common_sampler_shared_gumbel_enabled() ? common_sampler_init_shared_gumbel(key)
                                                                                  : llama_sampler_init_dist(params.seed)));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng     = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
    };

    {
        // the p/q generator must not replay the chain's dist draws: derive a different stream
        uint32_t seed = params.seed;
        if (seed == LLAMA_DEFAULT_SEED) {
            seed = std::random_device{}();
        }
        result->pq_seed = seed ^ 0x5bd1e995u;
        result->pq_rng.seed(result->pq_seed);
    }

    {
        static const bool topk_fused_env = [] {
            // default on (exact: same kept set and order as the unfused top-k); LLAMA_SAMPLER_TOPK_FUSED=0 turns it off
            const char * e = getenv("LLAMA_SAMPLER_TOPK_FUSED");
            return e == nullptr || atoi(e) != 0;
        }();
        static const bool bookkeep_sampler_env = [] {
            const char * e = getenv("LLAMA_BOOKKEEP_SAMPLER");
            return !e || atoi(e) != 0;  // default on (owner 2026-10-22); 0 turns it off
        }();
        // LLAMA_HOSTCPU_TOPK_SKIP_EMPTY (default on): disabled samplers ("?penalties", "?dry", "?top-n-sigma", ...: their
        // apply and accept do nothing) may sit before top-k. The default sampler order puts three of them
        // first, which kept the fused top-k off for every plain temp/top-k/top-p request.
        // Default on (exact: the skipped samplers do nothing); LLAMA_HOSTCPU_TOPK_SKIP_EMPTY=0 turns it off.
        static const bool hostcpu_skip_empty_env = [] {
            const char * e = getenv("LLAMA_HOSTCPU_TOPK_SKIP_EMPTY");
            return e == nullptr || atoi(e) != 0;
        }();
        static const bool min_p_fused_env = [] {
            // default on (exact: same kept set and order as the full candidate array); LLAMA_SAMPLER_MIN_P_FUSED=0 turns it off
            const char * e = getenv("LLAMA_SAMPLER_MIN_P_FUSED");
            return e == nullptr || atoi(e) != 0;
        }();
        if (min_p_fused_env && params.min_keep >= 0 && params.min_keep <= 1 && std::all_of(merged_bias.begin(), merged_bias.end(),
                    [](const llama_logit_bias & b) { return b.bias == -INFINITY; })) {
            int i = merged_bias.empty() ? 0 : 1; // the bans go through ban_tokens
            while (i < llama_sampler_chain_n(chain) && llama_sampler_name(llama_sampler_chain_get(chain, i))[0] == '?') {
                ++i;
            }
            result->fused_min_p = i < llama_sampler_chain_n(chain) &&
                strcmp(llama_sampler_name(llama_sampler_chain_get(chain, i)), "min-p") == 0;
        }
        if (llama_sample_ids_enabled() && params.top_k > 0 && params.top_k <= 64 && params.top_k <= llama_vocab_n_tokens(vocab)) {
            // fork: SET_ROWS cannot accumulate conflicting biases and requires valid vocabulary indices.
            result->ids_inputs_ok = common_sampler_topk_biases_supported(merged_bias);
            for (const auto & lb : merged_bias) {
                if (lb.token < 0 || lb.token >= llama_vocab_n_tokens(vocab) || !(std::isfinite(lb.bias) || lb.bias == -INFINITY)) {
                    result->ids_inputs_ok = false;
                    break;
                }
            }
        }
        if (topk_fused_env && params.top_k > 0 && params.top_k <= 128) {
            const int bias_idx = merged_bias.empty() ? 0 : 1;
            int top_k_idx = bias_idx;
            if (hostcpu_skip_empty_env) {
                while (top_k_idx < llama_sampler_chain_n(chain) &&
                        llama_sampler_name(llama_sampler_chain_get(chain, top_k_idx))[0] == '?') {
                    ++top_k_idx;
                }
            }
            // Repeated bans are exact; other duplicate biases differ after a candidate shuffle.
            if ((bias_idx == 0 || bookkeep_sampler_env) && common_sampler_topk_biases_supported(merged_bias) &&
                    llama_sampler_chain_n(chain) > top_k_idx &&
                    (bias_idx == 0 || strcmp(llama_sampler_name(llama_sampler_chain_get(chain, 0)), "logit-bias") == 0) &&
                    strcmp(llama_sampler_name(llama_sampler_chain_get(chain, top_k_idx)), "top-k") == 0) {
                result->fused_top_k = params.top_k;
                result->fused_topk_bias = std::move(merged_bias);
                result->gpu_top_k = params.top_k;
                result->topk_backend_first_cpu_idx = top_k_idx;
            } else if (llama_sampler_tool_gpu_enabled() && (bias_idx == 0 || bookkeep_sampler_env) &&
                    common_sampler_topk_biases_supported(merged_bias) &&
                    (bias_idx == 0 || (llama_sampler_chain_n(chain) > 0 &&
                                       strcmp(llama_sampler_name(llama_sampler_chain_get(chain, 0)), "logit-bias") == 0))) {
                // Allow active penalties before top-k on GPU (skip leading empty ?samplers before/after penalties)
                int idx_scan = bias_idx;
                int pen_idx  = -1;
                while (idx_scan < llama_sampler_chain_n(chain)) {
                    const char * sname = llama_sampler_name(llama_sampler_chain_get(chain, idx_scan));
                    if (sname[0] == '?') {
                        ++idx_scan;
                        continue;
                    }
                    if (pen_idx < 0 && strcmp(sname, "penalties") == 0) {
                        pen_idx = idx_scan;
                        ++idx_scan;
                        continue;
                    }
                    break;
                }
                if (pen_idx >= 0 && idx_scan < llama_sampler_chain_n(chain) &&
                        strcmp(llama_sampler_name(llama_sampler_chain_get(chain, idx_scan)), "top-k") == 0) {
                    result->gpu_top_k = params.top_k;
                    result->topk_backend_first_cpu_idx = idx_scan;
                    result->chain_penalties_idx = pen_idx;
                    result->has_active_penalties = true;
                    result->topk_backend_has_penalties = true;
                }
            }
        }

        // Also record active penalties for greedy or general fallback export
        if (result->chain_penalties_idx < 0) {
            for (int i = 0; i < llama_sampler_chain_n(chain); ++i) {
                if (strcmp(llama_sampler_name(llama_sampler_chain_get(chain, i)), "penalties") == 0) {
                    result->chain_penalties_idx = i;
                    result->has_active_penalties = true;
                    break;
                }
            }
        }

        // Pre-fold biases once for GPU backend & masked fallback
        result->merged_bias_folded = common_sampler_greedy_biases(params, vocab);
        for (const auto & b : result->merged_bias_folded) {
            if (b.token < 0 || b.token >= llama_vocab_n_tokens(vocab)) {
                continue;
            }
            if (b.bias == -INFINITY) {
                result->ban_tokens.push_back(b.token);
            } else if (std::isfinite(b.bias)) {
                result->finite_biases.push_back(b);
            } else {
                result->has_pos_inf_bias = true;
            }
        }

        // [BLF] Detect leading stateless GPU-filterable sampler:
        //   [logit-bias (bans only),] [?disabled...] (top-k <= 256 | min-p (min_keep <= 1) | top-p (<1.0))
        if (params.temp > 0.0f && params.mirostat == 0 && params.n_probs == 0 &&
                !result->has_pos_inf_bias && result->finite_biases.empty() &&
                result->ban_tokens.size() <= GGML_BLF_MAX_BANS) {
            const int n_ch = llama_sampler_chain_n(chain);
            int idx = 0;
            if (idx < n_ch && strcmp(llama_sampler_name(llama_sampler_chain_get(chain, idx)), "logit-bias") == 0) {
                ++idx;
            }
            while (idx < n_ch && llama_sampler_name(llama_sampler_chain_get(chain, idx))[0] == '?') {
                ++idx;
            }
            if (idx < n_ch) {
                const char * live_name = llama_sampler_name(llama_sampler_chain_get(chain, idx));
                llama_logit_filter_config cfg{};
                if (strcmp(live_name, "top-k") == 0 && params.top_k > 0 && params.top_k <= GGML_BLF_MAX_KEEP) {
                    cfg.mode  = GGML_BLF_MODE_TOP_K;
                    cfg.top_k = params.top_k;
                } else if (strcmp(live_name, "min-p") == 0 && params.min_p > 0.0f && params.min_p <= 1.0f &&
                        params.min_keep >= 0 && params.min_keep <= 1) {
                    cfg.mode     = GGML_BLF_MODE_MIN_P;
                    cfg.min_p    = params.min_p;
                    cfg.min_keep = std::max<int32_t>(1, (int32_t) params.min_keep);
                } else if (strcmp(live_name, "top-p") == 0 && params.top_p > 0.0f && params.top_p < 1.0f &&
                        params.min_keep <= GGML_BLF_MAX_KEEP) {
                    cfg.mode     = GGML_BLF_MODE_TOP_P;
                    cfg.top_p    = params.top_p;
                    cfg.min_keep = std::max<int32_t>(1, (int32_t) params.min_keep);
                }
                if (cfg.mode != GGML_BLF_MODE_NONE) {
                    cfg.n_bans = (int32_t) result->ban_tokens.size();
                    for (int32_t bi = 0; bi < cfg.n_bans; ++bi) {
                        cfg.bans[bi] = result->ban_tokens[(size_t) bi];
                    }
                    result->blf_cfg           = cfg;
                    result->blf_first_cpu_idx = idx + 1;
                }
            }
        }
    }

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);
    llama_sampler_free(gsmpl->greedy_backend);
    llama_sampler_free(gsmpl->topk_backend);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);
    if (gsmpl->greedy_backend && gsmpl->has_active_penalties) {
        llama_sampler_accept(gsmpl->greedy_backend, token);
    }
    if (gsmpl->topk_backend && gsmpl->topk_backend_has_penalties) {
        llama_sampler_accept(gsmpl->topk_backend, token);
    }

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
    gsmpl->pq_rng.seed(gsmpl->pq_seed);
    gsmpl->pq_stats = {};
    gsmpl->top1_trace.clear();
    gsmpl->pq_trace.clear();
    gsmpl->first_rescue = -1;
}

int32_t common_sampler_n_history(const struct common_sampler * gsmpl) {
    static const bool all = [] {
        const char * e = getenv("LLAMA_SAMPLER_FULL_HISTORY");
        return e != nullptr && atoi(e) != 0;
    }();
    if (gsmpl == nullptr) {
        return 0;
    }
    const auto & params = gsmpl->params;
    const bool   dry    = params.dry_multiplier != 0.0f && params.dry_penalty_last_n != 0;
    if (all || params.penalty_last_n < 0 || (dry && params.dry_penalty_last_n < 0) || common_sampler_rtb_hash_enabled()) { // that one counts its tokens
        return -1;
    }
    return std::max({ (int32_t) gsmpl->prev.capacity, params.penalty_last_n, dry ? params.dry_penalty_last_n : 0 });
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    auto * result = new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .rng     = */ gsmpl->rng,
    };
    result->cur_p.data = gsmpl->cur_p.data ? result->cur.data() + (gsmpl->cur_p.data - gsmpl->cur.data()) : nullptr;
    result->t_total_us = gsmpl->t_total_us;
    result->fused_min_p = gsmpl->fused_min_p;
    result->blf_cfg = gsmpl->blf_cfg;
    result->blf_first_cpu_idx = gsmpl->blf_first_cpu_idx;
    result->fused_top_k = gsmpl->fused_top_k;
    result->fused_topk_bias = gsmpl->fused_topk_bias;
    result->gpu_top_k = gsmpl->gpu_top_k;
    result->topk_backend_first_cpu_idx = gsmpl->topk_backend_first_cpu_idx;
    result->chain_penalties_idx = gsmpl->chain_penalties_idx;
    result->has_active_penalties = gsmpl->has_active_penalties;
    result->topk_backend_has_penalties = gsmpl->topk_backend_has_penalties;
    result->has_pos_inf_bias = gsmpl->has_pos_inf_bias;
    result->ids_inputs_ok = gsmpl->ids_inputs_ok;
    result->merged_bias_folded = gsmpl->merged_bias_folded;
    result->finite_biases = gsmpl->finite_biases;
    result->ban_tokens = gsmpl->ban_tokens;
    result->toolsamp_logged = gsmpl->toolsamp_logged;
    result->sampled_backend = gsmpl->sampled_backend;
    result->sampled_backend_has_probs = gsmpl->sampled_backend_has_probs;
    result->prep_perf = gsmpl->prep_perf;
    result->pq_seed    = gsmpl->pq_seed;
    result->pq_rng     = gsmpl->pq_rng;   // a restored clone must replay the same accept decisions
    result->pq_stats   = gsmpl->pq_stats;
    result->top1_trace = gsmpl->top1_trace;
    result->pq_trace   = gsmpl->pq_trace;
    result->first_rescue = gsmpl->first_rescue;
    return result;
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() + (src->cur_p.data - src->cur.data()) : nullptr;
    dst->rng        = src->rng;
    dst->pq_seed  = src->pq_seed;
    dst->pq_rng   = src->pq_rng;
    dst->pq_stats = src->pq_stats;
    dst->top1_trace = src->top1_trace;
    dst->pq_trace   = src->pq_trace;
    dst->first_rescue = src->first_rescue;
    dst->t_total_us = src->t_total_us;
    dst->fused_min_p = src->fused_min_p;
    dst->blf_cfg = src->blf_cfg;
    dst->blf_first_cpu_idx = src->blf_first_cpu_idx;
    dst->fused_top_k = src->fused_top_k;
    dst->fused_topk_bias = src->fused_topk_bias;
    dst->gpu_top_k = src->gpu_top_k;
    dst->topk_backend_first_cpu_idx = src->topk_backend_first_cpu_idx;
    dst->chain_penalties_idx = src->chain_penalties_idx;
    dst->has_active_penalties = src->has_active_penalties;
    dst->topk_backend_has_penalties = src->topk_backend_has_penalties;
    dst->has_pos_inf_bias = src->has_pos_inf_bias;
    dst->ids_inputs_ok = src->ids_inputs_ok;
    dst->merged_bias_folded = src->merged_bias_folded;
    dst->finite_biases = src->finite_biases;
    dst->ban_tokens = src->ban_tokens;
    dst->toolsamp_logged = src->toolsamp_logged;
    dst->sampled_backend = src->sampled_backend;
    dst->sampled_backend_has_probs = src->sampled_backend_has_probs;
    dst->prep_perf = src->prep_perf;

    if (dst->chain_penalties_idx >= 0) {
        const llama_sampler * src_pen = llama_sampler_chain_get(dst->chain, dst->chain_penalties_idx);
        auto sync_chain_pen = [&](llama_sampler * bchain) {
            if (!bchain || !src_pen) {
                return;
            }
            for (int i = 0; i < llama_sampler_chain_n(bchain); ++i) {
                llama_sampler * s = llama_sampler_chain_get(bchain, i);
                const char * nm = llama_sampler_name(s);
                if (nm && (strcmp(nm, "penalties") == 0 || strcmp(nm, "+penalties") == 0 || strcmp(nm, "-penalties") == 0)) {
                    llama_sampler_copy(src_pen, s);
                    break;
                }
            }
        };
        sync_chain_pen(dst->greedy_backend);
        sync_chain_pen(dst->topk_backend);
    }
}

common_sampler_prep_perf common_sampler_get_prep_perf(const common_sampler * gsmpl) {
    return gsmpl ? gsmpl->prep_perf : common_sampler_prep_perf{};
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);
        LOG_INF("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

uint64_t common_sampler_shared_gumbel_pos(const struct common_sampler * gsmpl) {
    if (!gsmpl || !gsmpl->chain) {
        return 0;
    }
    const int n = llama_sampler_chain_n(gsmpl->chain);
    for (int i = n - 1; i >= 0; --i) {
        struct llama_sampler * s = llama_sampler_chain_get(gsmpl->chain, i);
        if (s && s->iface == &shared_gumbel_dist_iface && s->ctx) {
            return ((const shared_gumbel_dist_ctx *) s->ctx)->pos;
        }
    }
    return 0;
}

bool common_sampler_supports_greedy_backend(const common_params_sampling & params) {
    // logit biases (including the EOG biases that a request with ignore_eos carries) are not listed here:
    // they are applied exactly on the backend, by the same logit-bias sampler the CPU chain uses, in front
    // of the argmax - see common_sampler_get_greedy_backend()
    const bool tool_gpu = llama_sampler_tool_gpu_enabled();
    if (!(params.temp <= 0.0f) || params.dynatemp_range != 0.0f || params.mirostat != 0 ||
            params.n_probs != 0 || (!tool_gpu && !common_grammar_value(params.grammar).empty())) {
        return false;
    }

    bool temperature = false;
    for (const auto type : params.samplers) {
        switch (type) {
            case COMMON_SAMPLER_TYPE_TEMPERATURE:
                temperature = true;
                break;
            case COMMON_SAMPLER_TYPE_TOP_K:
                // Active truncation can reorder tied maxima before temperature runs.
                if (params.top_k > 0) { return false; }
                break;
            case COMMON_SAMPLER_TYPE_TOP_P:
                if (!(params.top_p >= 1.0f)) { return false; }
                break;
            case COMMON_SAMPLER_TYPE_MIN_P:
                if (!(params.min_p <= 0.0f)) { return false; }
                break;
            case COMMON_SAMPLER_TYPE_TYPICAL_P:
                if (!(params.typ_p >= 1.0f)) { return false; }
                break;
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                if (!(params.top_n_sigma < 0.0f)) { return false; }
                break;
            case COMMON_SAMPLER_TYPE_XTC:
                if (!(params.xtc_probability <= 0.0f)) { return false; }
                break;
            case COMMON_SAMPLER_TYPE_DRY:
                if (params.dry_multiplier != 0.0f && params.dry_penalty_last_n != 0) { return false; }
                break;
            case COMMON_SAMPLER_TYPE_PENALTIES:
                if (!tool_gpu && params.penalty_last_n != 0 && (params.penalty_repeat != 1.0f ||
                        params.penalty_freq != 0.0f || params.penalty_present != 0.0f)) { return false; }
                break;
            default:
                return false;
        }
    }
    return temperature;
}

// the biases the CPU chain applies before its greedy argmax: the request's logit_bias (which is where the
// server puts the EOG biases of ignore_eos) followed by the model's suppress tokens at -INFINITY. The set
// is exactly the one common_sampler_init() builds for the CPU chain.
//
// Repeated tokens are summed here. The CPU logit-bias sampler adds every entry to the candidate's logit,
// while the backend one writes the entries into a bias row with ggml_set_rows (last write wins) and adds
// the row once, so without folding a repeated token would silently lose all but its last bias. With it the
// two paths apply the same total bias (a repeated finite bias can still round differently, since the CPU
// adds it in steps). Suppressed ids stay -INFINITY under any sum with a finite bias, and a token that is
// both biased and suppressed is suppressed on both paths.
std::vector<llama_logit_bias> common_sampler_greedy_biases(
        const common_params_sampling & params, const struct llama_vocab * vocab) {
    std::vector<llama_logit_bias> merged;
    std::unordered_map<llama_token, size_t> pos;

    auto add = [&](llama_token token, float bias) {
        const auto it = pos.find(token);
        if (it == pos.end()) {
            pos[token] = merged.size();
            merged.push_back({ token, bias });
        } else {
            merged[it->second].bias += bias;
        }
    };

    for (const auto & lb : params.logit_bias) {
        add(lb.token, lb.bias);
    }

    if (vocab) {
        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            add(suppress[i], -INFINITY);
        }
    }

    return merged;
}

static void common_sampler_sync_backend_penalties(struct common_sampler * gsmpl, llama_sampler * bchain) {
    if (!gsmpl || !bchain || gsmpl->chain_penalties_idx < 0) {
        return;
    }
    const llama_sampler * src_pen = llama_sampler_chain_get(gsmpl->chain, gsmpl->chain_penalties_idx);
    if (!src_pen) {
        return;
    }
    for (int i = 0; i < llama_sampler_chain_n(bchain); ++i) {
        llama_sampler * s = llama_sampler_chain_get(bchain, i);
        const char * nm = llama_sampler_name(s);
        if (nm && (strcmp(nm, "penalties") == 0 || strcmp(nm, "+penalties") == 0 || strcmp(nm, "-penalties") == 0)) {
            llama_sampler_copy(src_pen, s);
            break;
        }
    }
}

struct llama_sampler * common_sampler_get_greedy_backend(struct common_sampler * gsmpl, const struct llama_model * model) {
    const bool tool_gpu = llama_sampler_tool_gpu_enabled();
    if (!gsmpl || (!tool_gpu && (gsmpl->grmr || gsmpl->rbudget)) || !common_sampler_supports_greedy_backend(gsmpl->params)) {
        return nullptr;
    }
    if (!gsmpl->greedy_backend) {
        const struct llama_vocab * vocab = llama_model_get_vocab(model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);

        auto params = llama_sampler_chain_default_params();
        params.no_perf = gsmpl->params.no_perf;
        gsmpl->greedy_backend = llama_sampler_chain_init(params);

        // suppressed / biased ids are forced to -INFINITY in the logit rows before the argmax, which is
        // exactly what the CPU chain does; both sides break ties on the lowest token id (the CPU greedy
        // sampler keeps the first maximum of a candidate list built in id order, and ggml_argmax keeps
        // the lowest column index), so the selected token is identical
        std::vector<llama_logit_bias> biases;
        for (const auto & b : common_sampler_greedy_biases(gsmpl->params, vocab)) {
            if (b.token >= 0 && b.token < n_vocab) {
                biases.push_back(b);
            }
        }
        if (!biases.empty()) {
            llama_sampler_chain_add(gsmpl->greedy_backend,
                    llama_sampler_init_logit_bias(n_vocab, biases.size(), biases.data()));
            gsmpl->greedy_backend_biased = true;
        }

        if (tool_gpu && gsmpl->has_active_penalties) {
            llama_sampler_chain_add(gsmpl->greedy_backend,
                    llama_sampler_init_penalties(n_vocab, gsmpl->params.penalty_last_n,
                        gsmpl->params.penalty_repeat, gsmpl->params.penalty_freq, gsmpl->params.penalty_present));
            common_sampler_sync_backend_penalties(gsmpl, gsmpl->greedy_backend);
            gsmpl->greedy_backend_biased = true;
        }

        llama_sampler_chain_add(gsmpl->greedy_backend, llama_sampler_init_greedy());
        if (gsmpl->grmr || gsmpl->rbudget) {
            llama_sampler_chain_set_needs_full_logits(gsmpl->greedy_backend, true);
        }

        if (tool_gpu && !gsmpl->toolsamp_logged && (gsmpl->grmr || gsmpl->rbudget || gsmpl->has_active_penalties)) {
            gsmpl->toolsamp_logged = true;
            LOG_INF("[TOOLSAMP-GPU] engaged: GPU greedy sampling active (grammar=%d lazy=%d rbudget=%d penalties=%d)\n",
                    gsmpl->grmr != nullptr ? 1 : 0,
                    gsmpl->params.grammar_lazy ? 1 : 0,
                    gsmpl->rbudget != nullptr ? 1 : 0,
                    gsmpl->has_active_penalties ? 1 : 0);
        }
    }
    return gsmpl->greedy_backend;
}

bool common_sampler_greedy_backend_ready(const struct common_sampler * gsmpl) {
    if (!gsmpl || !gsmpl->greedy_backend) {
        return false;
    }
    // a bare [greedy] chain never runs a backend graph of its own: build_sampling emits one argmax over all
    // output rows for it, whether or not the chain was offloaded
    if (!gsmpl->greedy_backend_biased) {
        return true;
    }
    return llama_sampler_backend_rows_ready(gsmpl->greedy_backend);
}

bool common_sampler_supports_backend_verify(const common_params_sampling & params) {
    // Note: spec_lossy (--spec-mb-mtp) is supported because multi-row backend verify exports
    // post-truncation probabilities/candidates (sampled_backend_has_probs = true), allowing CPU
    // mode-biased p/q verification identically to topk_backend while unblocking LLAMA_MTP_DRAFT_AHEAD.
    if (params.temp <= 0.0f) {
        return false; // greedy chains use common_sampler_get_greedy_backend
    }
    if (params.mirostat != 0 || params.n_probs != 0 || params.min_keep > 1 || !common_grammar_value(params.grammar).empty()) {
        return false;
    }

    for (const auto type : params.samplers) {
        switch (type) {
            case COMMON_SAMPLER_TYPE_TEMPERATURE: // temp and dynamic temp run on the backend
            case COMMON_SAMPLER_TYPE_TOP_K:       // truncations run on the backend for any value
            case COMMON_SAMPLER_TYPE_TOP_P:
            case COMMON_SAMPLER_TYPE_MIN_P:
                break;
            case COMMON_SAMPLER_TYPE_TYPICAL_P:
                if (!(params.typ_p >= 1.0f)) { return false; }
                break;
            case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                if (!(params.top_n_sigma < 0.0f)) { return false; }
                break;
            case COMMON_SAMPLER_TYPE_XTC:
                if (!(params.xtc_probability <= 0.0f)) { return false; }
                break;
            case COMMON_SAMPLER_TYPE_DRY:
                if (params.dry_multiplier != 0.0f && params.dry_penalty_last_n != 0) { return false; }
                break;
            case COMMON_SAMPLER_TYPE_PENALTIES:
                // active penalties need the per-row token history (row r sees the draft tokens accepted before it)
                if (params.penalty_last_n != 0 && (params.penalty_repeat != 1.0f ||
                        params.penalty_freq != 0.0f || params.penalty_present != 0.0f)) { return false; }
                break;
            default:
                return false;
        }
    }
    return true;
}

static bool common_sampler_rbudget_is_done_passthrough(const struct common_sampler * gsmpl, bool require_no_bans) {
    if (!gsmpl || !gsmpl->rbudget) {
        return true;
    }
    std::vector<llama_token> done_bans;
    if (!common_reasoning_budget_done_bans(gsmpl->rbudget, done_bans)) {
        return false;
    }
    return !require_no_bans || done_bans.empty();
}

struct llama_sampler * common_sampler_get_backend_verify(struct common_sampler * gsmpl) {
    if (!gsmpl || gsmpl->grmr || !common_sampler_rbudget_is_done_passthrough(gsmpl, /*require_no_bans=*/ true) ||
            !common_sampler_supports_backend_verify(gsmpl->params)) {
        return nullptr;
    }
    if (!llama_sampler_backend_supports_rows(gsmpl->chain)) {
        return nullptr;
    }
    return gsmpl->chain;
}

// LLAMA_TOPK_K128=1 lets the plain (non tool-GPU) top-k handoff export up to 128 candidates per row; pair it with
// GGML_CUDA_TOPK_BISECT=1 so wide rows at K > 64 take the exact bisection top-k instead of a full-row sort
static int32_t common_sampler_topk_kmax(const bool tool_gpu) {
    static const bool k128 = [] {
        const char * e = std::getenv("LLAMA_TOPK_K128");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return k128 && !tool_gpu ? 128 : 64;
}

struct llama_sampler * common_sampler_get_ids_backend(struct common_sampler * gsmpl) {
    if (!gsmpl || !llama_sample_ids_enabled() || gsmpl->grmr || gsmpl->rbudget ||
            common_sampler_id_match_only(gsmpl) || !common_sampler_supports_backend_verify(gsmpl->params) ||
            !llama_sampler_backend_supports_rows(gsmpl->chain) ||
            !std::isfinite(gsmpl->params.temp) || !gsmpl->ids_inputs_ok) {
        return nullptr;
    }

    // fork: a custom order can omit top-k or sort the entire vocabulary before truncation.
    // Repeated stages can also overflow the fixed-size backend probe graph.
    std::set<common_sampler_type> seen;
    for (const auto type : gsmpl->params.samplers) {
        if (!seen.insert(type).second ||
                (type == COMMON_SAMPLER_TYPE_TOP_P && gsmpl->params.top_p < 1.0f && !seen.count(COMMON_SAMPLER_TYPE_TOP_K))) {
            return nullptr;
        }
    }
    if (!seen.count(COMMON_SAMPLER_TYPE_TOP_K)) {
        return nullptr;
    }
    llama_sampler_chain_set_ids_only(gsmpl->chain, true);
    return llama_sampler_chain_ids_only(gsmpl->chain) ? gsmpl->chain : nullptr;
}

static struct llama_sampler * common_sampler_build_topk_backend(
        struct common_sampler * gsmpl,
        const struct llama_model * model,
        const std::vector<llama_token> & extra_bans) {
    const bool tool_gpu = llama_sampler_tool_gpu_enabled();
    const int32_t eff_k = tool_gpu ? gsmpl->gpu_top_k : gsmpl->fused_top_k;
    if (eff_k <= 0 || eff_k > common_sampler_topk_kmax(tool_gpu)) {
        return nullptr;
    }
    if (!tool_gpu) {
        // [HOSTGAP08] the card exports biased logits and the CPU chain applies its own logit-bias sampler again, so only bans
        // (-INFINITY, where twice is still -INFINITY) are exact here; a finite bias takes the full-row path
        for (const auto & b : gsmpl->fused_topk_bias) {
            if (b.bias != -INFINITY) {
                return nullptr;
            }
        }
    } else if (gsmpl->has_pos_inf_bias) {
        return nullptr;
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<llama_logit_bias> biases;
    if (tool_gpu) {
        biases.reserve(gsmpl->merged_bias_folded.size() + extra_bans.size());
        for (const auto & b : gsmpl->merged_bias_folded) {
            if (b.token >= 0 && b.token < n_vocab) {
                biases.push_back(b);
            }
        }
        for (const llama_token tok : extra_bans) {
            if (tok < 0 || tok >= n_vocab) {
                return nullptr;
            }
            bool found = false;
            for (auto & x : biases) {
                if (x.token == tok) {
                    x.bias = -INFINITY;
                    found = true;
                    break;
                }
            }
            if (!found) {
                biases.push_back({ tok, -INFINITY });
            }
        }
    } else {
        biases.reserve(gsmpl->fused_topk_bias.size() + extra_bans.size());
        auto add_ban = [&](llama_token tok) {
            if (tok >= 0 && tok < n_vocab &&
                    std::none_of(biases.begin(), biases.end(), [&](const llama_logit_bias & x) { return x.token == tok; })) {
                biases.push_back({ tok, -INFINITY });
            }
        };
        for (const auto & b : gsmpl->fused_topk_bias) {
            add_ban(b.token);
        }
        for (const llama_token tok : extra_bans) {
            if (tok < 0 || tok >= n_vocab) {
                return nullptr;
            }
            add_ban(tok);
        }
    }

    auto params = llama_sampler_chain_default_params();
    params.no_perf = gsmpl->params.no_perf;
    llama_sampler * chain = llama_sampler_chain_init(params);
    if (!biases.empty()) {
        llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(n_vocab, biases.size(), biases.data()));
    }
    if (tool_gpu && gsmpl->topk_backend_has_penalties) {
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(n_vocab, gsmpl->params.penalty_last_n,
                gsmpl->params.penalty_repeat, gsmpl->params.penalty_freq, gsmpl->params.penalty_present));
        common_sampler_sync_backend_penalties(gsmpl, chain);
    }
    // [HOSTGAP08] K = the chain's own top-k: the CPU chain needs no more candidates than that, and the card's tiled /
    // split top-k paths (ggml-cuda/top-k.cu) take wide rows at any K <= 64 (same set as the full row up to equal logits). LLAMA_MTP_TOPK_K=N raises K to N
    // (the old behavior was 64, which went to the radix select).
    static const int k_min = [] {
        const char * e = std::getenv("LLAMA_MTP_TOPK_K");
        return e ? std::min(64, std::max(0, std::atoi(e))) : 0;  // K <= 64: wider rows go to the slow full-row sort
    }();
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(std::min(n_vocab, std::max(eff_k, k_min))));
    if (gsmpl->grmr || gsmpl->rbudget) {
        llama_sampler_chain_set_needs_full_logits(chain, true);
    }
    return chain;
}

struct llama_sampler * common_sampler_get_topk_backend(struct common_sampler * gsmpl, const struct llama_model * model) {
    // fused_top_k > 0 (or gpu_top_k > 0 with tool_gpu) means the CPU chain's leading live samplers are
    // [logit-bias,] [penalties,] top-k, so the card exports only the K best candidates per row.
    // [HOSTGAP08] K > 64 keeps the full-row path: the card's wide-row top-k at K > 64 is the radix select or a full sort
    const bool tool_gpu = llama_sampler_tool_gpu_enabled();
    const int32_t eff_k = !gsmpl ? 0 : (tool_gpu ? gsmpl->gpu_top_k : gsmpl->fused_top_k);
    if (!gsmpl || !model || (!tool_gpu && (gsmpl->grmr || gsmpl->rbudget)) || eff_k <= 0 || eff_k > common_sampler_topk_kmax(tool_gpu) ||
            (!tool_gpu && gsmpl->params.temp <= 0.0f) || gsmpl->params.mirostat != 0 || gsmpl->params.n_probs != 0) {
        return nullptr;
    }
    if (!gsmpl->topk_backend) {
        gsmpl->topk_backend = common_sampler_build_topk_backend(gsmpl, model, {});
        if (gsmpl->topk_backend && tool_gpu && !gsmpl->toolsamp_logged &&
                (gsmpl->grmr || gsmpl->rbudget || gsmpl->has_active_penalties || !gsmpl->finite_biases.empty())) {
            gsmpl->toolsamp_logged = true;
            LOG_INF("[TOOLSAMP-GPU] engaged: GPU top-K (K=%d) sampling active (grammar=%d lazy=%d rbudget=%d penalties=%d)\n",
                    eff_k,
                    gsmpl->grmr != nullptr ? 1 : 0,
                    gsmpl->params.grammar_lazy ? 1 : 0,
                    gsmpl->rbudget != nullptr ? 1 : 0,
                    gsmpl->has_active_penalties ? 1 : 0);
        }
    }
    return gsmpl->topk_backend;
}

void common_sampler_prepare_backend(struct common_sampler * gsmpl, const llama_token * draft, size_t n_draft) {
    if (!gsmpl || !gsmpl->has_active_penalties) {
        return;
    }
    if (gsmpl->topk_backend && gsmpl->topk_backend_has_penalties) {
        llama_sampler_chain_set_verify_draft(gsmpl->topk_backend, draft, n_draft);
    }
    if (gsmpl->greedy_backend) {
        llama_sampler_chain_set_verify_draft(gsmpl->greedy_backend, draft, n_draft);
    }
}

bool common_sampler_has_tool_gpu_features(const struct common_sampler * gsmpl) {
    if (!gsmpl || !llama_sampler_tool_gpu_enabled()) {
        return false;
    }
    return gsmpl->grmr != nullptr || gsmpl->rbudget != nullptr || gsmpl->has_active_penalties;
}

bool common_sampler_reasoning_done_bans(const struct common_sampler * gsmpl, std::vector<llama_token> & bans) {
    bans.clear();
    if (!gsmpl || !gsmpl->rbudget) {
        return false;
    }
    return common_reasoning_budget_done_bans(gsmpl->rbudget, bans);
}

struct llama_sampler * common_sampler_rearm_topk_backend(struct common_sampler * gsmpl, const struct llama_model * model) {
    if (!gsmpl || !model || gsmpl->grmr || !gsmpl->rbudget || gsmpl->fused_top_k <= 0 || gsmpl->fused_top_k > common_sampler_topk_kmax(false) ||
            gsmpl->params.temp <= 0.0f || gsmpl->params.mirostat != 0 || gsmpl->params.n_probs != 0) {
        return nullptr;
    }
    std::vector<llama_token> done_bans;
    if (!common_reasoning_budget_done_bans(gsmpl->rbudget, done_bans)) {
        return nullptr;
    }
    llama_sampler * next = common_sampler_build_topk_backend(gsmpl, model, done_bans);
    if (!next) {
        return nullptr;
    }
    llama_sampler_free(gsmpl->topk_backend);
    gsmpl->topk_backend = next;
    return gsmpl->topk_backend;
}

bool common_sampler_topk_backend_ready(const struct common_sampler * gsmpl) {
    return gsmpl && gsmpl->topk_backend && llama_sampler_backend_rows_ready(gsmpl->topk_backend);
}

bool common_sampler_gpu_logit_filter_enabled() {
    static const bool on = [] {
        const char * e1 = std::getenv("LLAMA_GPU_LOGIT_FILTER");
        if (e1 != nullptr && e1[0] != '\0') {
            return std::strcmp(e1, "0") != 0 && std::strcmp(e1, "false") != 0 && std::strcmp(e1, "off") != 0;
        }
        const char * e2 = std::getenv("GGML_CUDA_BATCHED_LOGIT_FILTER");
        if (e2 != nullptr && e2[0] != '\0') {
            return std::strcmp(e2, "0") != 0 && std::strcmp(e2, "false") != 0 && std::strcmp(e2, "off") != 0;
        }
        const char * def = std::getenv("LLAMA_DEFAULTS");
        if (def != nullptr && std::strcmp(def, "legacy") == 0) {
            return false;
        }
        return true;
    }();
    return on;
}

bool common_sampler_get_logit_filter(
        const struct common_sampler * gsmpl,
        const struct llama_model    * model,
        struct llama_logit_filter_config * out_cfg) {
    if (!common_sampler_gpu_logit_filter_enabled() || !gsmpl || !model || !out_cfg) {
        return false;
    }
    if (gsmpl->blf_cfg.mode == GGML_BLF_MODE_NONE || gsmpl->blf_first_cpu_idx < 0 ||
            gsmpl->grmr != nullptr || gsmpl->rbudget != nullptr ||
            common_sampler_rtb_hash_enabled()) {
        return false;
    }
    *out_cfg = gsmpl->blf_cfg;
    return true;
}

bool common_sampler_backend_verify_ready(const struct common_sampler * gsmpl) {
    return gsmpl && llama_sampler_chain_is_backend(gsmpl->chain);
}

// [V082-TOOLSAMP] Helpers for lazy grammar verification & GPU packed-bitmask single-row fallback
static bool common_sampler_token_in_list(const std::vector<llama_token> & list, llama_token tok) {
    for (const llama_token t : list) {
        if (t == tok) {
            return true;
        }
    }
    return false;
}

static bool common_sampler_check_grammar_single(llama_sampler * grmr, llama_token id) {
    llama_token_data       td  = { id, 1.0f, 0.0f };
    llama_token_data_array arr = { &td, 1, -1, false };
    llama_sampler_apply(grmr, &arr);
    return arr.data[0].logit != -INFINITY;
}

// Run single-row masked resampling (either on GPU via 31 KB packed 32-bit bitmask directly on last GPU logits,
// or via 1-row D2H CPU fallback). Leaves gsmpl->cur_p populated for non-greedy chains and returns selected token.
static llama_token common_sampler_sample_masked_fallback(
        struct common_sampler * gsmpl,
        struct llama_context  * ctx,
        int                     idx,
        bool                    apply_grammar,
        bool                    greedy) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_words = (n_vocab + 31) / 32;

    bool try_gpu = llama_sampler_tool_gpu_enabled() && !gsmpl->has_pos_inf_bias &&
                   (greedy || (gsmpl->gpu_top_k > 0 && gsmpl->gpu_top_k <= 64));

    if (try_gpu) {
        gsmpl->grammar_bitmask_buf.resize((size_t) n_words);
        uint32_t * bm = gsmpl->grammar_bitmask_buf.data();

        bool mask_ok = true;
        if (apply_grammar && grammar_should_apply(gsmpl)) {
            mask_ok = llama_sampler_grammar_fill_bitmask(gsmpl->grmr, bm, n_vocab);
        } else {
            std::memset(bm, 0xFF, (size_t) n_words * sizeof(uint32_t));
            const int32_t rem = n_vocab & 31;
            if (rem != 0) {
                bm[n_words - 1] = (1u << (uint32_t) rem) - 1u;
            }
        }

        if (mask_ok && gsmpl->rbudget) {
            const llama_token forced = common_reasoning_budget_forced_token(gsmpl->rbudget);
            if (forced != LLAMA_TOKEN_NULL) {
                const bool was_allowed = forced >= 0 && forced < n_vocab &&
                        ((bm[(size_t) forced >> 5] >> (uint32_t) (forced & 31)) & 1u) != 0u;
                std::memset(bm, 0, (size_t) n_words * sizeof(uint32_t));
                if (was_allowed) {
                    bm[(size_t) forced >> 5] = 1u << (uint32_t) (forced & 31);
                }
            } else {
                std::vector<llama_token> done_bans;
                if (common_reasoning_budget_done_bans(gsmpl->rbudget, done_bans)) {
                    for (const llama_token b : done_bans) {
                        if (b >= 0 && b < n_vocab) {
                            bm[(size_t) b >> 5] &= ~(1u << (uint32_t) (b & 31));
                        }
                    }
                }
            }
        }

        if (mask_ok) {
            for (const llama_token b : gsmpl->ban_tokens) {
                if (b >= 0 && b < n_vocab) {
                    bm[(size_t) b >> 5] &= ~(1u << (uint32_t) (b & 31));
                }
            }
            // Verify at least one allowed token exists; degenerate empty mask falls back to CPU for exact tie order
            uint32_t any_bits = 0u;
            for (int32_t w = 0; w < n_words; ++w) {
                any_bits |= bm[w];
            }
            if (any_bits == 0u) {
                mask_ok = false;
            }
        }

        if (mask_ok) {
            int32_t n_pen = 0;
            float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
            const bool apply_gpu_pen = greedy ? (gsmpl->chain_penalties_idx >= 0) : gsmpl->topk_backend_has_penalties;
            if (apply_gpu_pen && gsmpl->chain_penalties_idx >= 0) {
                const llama_sampler * pen_smpl = llama_sampler_chain_get(gsmpl->chain, gsmpl->chain_penalties_idx);
                int32_t n_act = 0;
                if (llama_sampler_penalties_export_state(pen_smpl, nullptr, &pen_repeat, &pen_freq, &pen_present,
                            nullptr, nullptr, 0, &n_act) && n_act > 0) {
                    gsmpl->pen_ids_buf.resize((size_t) n_act);
                    gsmpl->pen_counts_buf.resize((size_t) n_act);
                    if (llama_sampler_penalties_export_state(pen_smpl, nullptr, &pen_repeat, &pen_freq, &pen_present,
                                gsmpl->pen_ids_buf.data(), gsmpl->pen_counts_buf.data(), n_act, &n_act)) {
                        n_pen = n_act;
                    }
                }
            }

            llama_token out_ids[64];
            float       out_logits[64];
            int32_t     out_count = 0;
            const int32_t want_k = greedy ? 0 : gsmpl->gpu_top_k;
            if (llama_context_sample_row_masked_gpu(
                    ctx, idx, bm, n_words,
                    gsmpl->finite_biases.empty() ? nullptr : gsmpl->finite_biases.data(),
                    gsmpl->finite_biases.size(),
                    n_pen > 0 ? gsmpl->pen_ids_buf.data() : nullptr,
                    n_pen > 0 ? gsmpl->pen_counts_buf.data() : nullptr,
                    n_pen, pen_repeat, pen_freq, pen_present,
                    want_k, out_ids, greedy ? nullptr : out_logits, &out_count) && out_count > 0) {
                if (greedy) {
                    gsmpl->cur.clear();
                    gsmpl->cur_p = { nullptr, 0, -1, false };
                    return out_ids[0];
                }
                gsmpl->cur.resize((size_t) out_count);
                for (int32_t k = 0; k < out_count; ++k) {
                    gsmpl->cur[(size_t) k] = llama_token_data{ out_ids[k], out_logits[k], 0.0f };
                }
                gsmpl->cur_p = { gsmpl->cur.data(), gsmpl->cur.size(), -1, false };
                llama_sampler_chain_apply_from(gsmpl->chain, gsmpl->topk_backend_first_cpu_idx, &gsmpl->cur_p);
                GGML_ASSERT(gsmpl->cur_p.selected != -1 && "no selected token during GPU masked fallback");
                return gsmpl->cur_p.data[gsmpl->cur_p.selected].id;
            }
        }
    }

    // Bulletproof single-row D2H fallback for non-CUDA / llguidance / exotic chains
    gsmpl->fallback_logits_buf.resize((size_t) n_vocab);
    const bool got_row = llama_context_get_logits_row_on_demand(ctx, idx, gsmpl->fallback_logits_buf.data(), n_vocab);
    GGML_ASSERT(got_row && "failed to obtain logits row for grammar/rbudget fallback");
    gsmpl->cur.resize((size_t) n_vocab);
    for (llama_token t = 0; t < n_vocab; ++t) {
        gsmpl->cur[(size_t) t] = llama_token_data{ t, gsmpl->fallback_logits_buf[(size_t) t], 0.0f };
    }
    gsmpl->cur_p = { gsmpl->cur.data(), gsmpl->cur.size(), -1, false };
    if (gsmpl->rbudget) {
        llama_sampler_apply(gsmpl->rbudget, &gsmpl->cur_p);
    }
    if (apply_grammar && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(gsmpl->grmr, &gsmpl->cur_p);
    }
    llama_sampler_apply(gsmpl->chain, &gsmpl->cur_p);
    GGML_ASSERT(gsmpl->cur_p.selected != -1 && "no selected token during CPU row fallback");
    return gsmpl->cur_p.data[gsmpl->cur_p.selected].id;
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    // [BLF] Fast path: single-sync GPU-filtered compact row (~4-16 KiB batched D2H, zero full-vocab transfer).
    if (gsmpl->blf_cfg.mode != GGML_BLF_MODE_NONE && gsmpl->blf_first_cpu_idx >= 0 &&
            !gsmpl->grmr && !gsmpl->rbudget && !grammar_first) {
        const llama_logit_filter_row_view blf_row = llama_get_logit_filter_row_ith(ctx, idx);
        if (blf_row.count != 0) {
            const auto tm = gsmpl->tm();
            gsmpl->sampled_backend = false;
            gsmpl->sampled_backend_has_probs = false;
            auto & cur_p = gsmpl->cur_p;
            if (blf_row.count > 0 && blf_row.ids != nullptr && blf_row.logits != nullptr) {
                gsmpl->cur.resize((size_t) blf_row.count);
                for (int32_t k = 0; k < blf_row.count; ++k) {
                    gsmpl->cur[(size_t) k] = llama_token_data{ blf_row.ids[k], blf_row.logits[k], 0.0f };
                }
                cur_p = { gsmpl->cur.data(), gsmpl->cur.size(), -1, (blf_row.flags & GGML_BLF_FLAG_SORTED_DESC) != 0u };
                llama_sampler_chain_apply_from(gsmpl->chain, gsmpl->blf_first_cpu_idx, &cur_p);
                GGML_ASSERT(cur_p.selected != -1 && "no selected token during GPU logit filter sampling");
                return cur_p.data[cur_p.selected].id;
            }
            // Overflow (>256 survivors), NaN/+INF, or top_p boundary tie: pull this 1 row on demand and run exact CPU chain.
            const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
            gsmpl->fallback_logits_buf.resize((size_t) n_vocab);
            const bool got_row = llama_context_get_logits_row_on_demand(ctx, idx, gsmpl->fallback_logits_buf.data(), n_vocab);
            GGML_ASSERT(got_row && "failed to obtain logits row for GPU logit filter fallback");
            bool used_minp = false;
            if (gsmpl->fused_min_p) {
                const float max_l = common_sampler_min_p_exact(gsmpl->fallback_logits_buf.data(), n_vocab, gsmpl->params.min_p, gsmpl->cur);
                const bool exact = std::any_of(gsmpl->cur.begin(), gsmpl->cur.end(), [&](const llama_token_data & c) {
                    return c.logit == max_l && std::find(gsmpl->ban_tokens.begin(), gsmpl->ban_tokens.end(), c.id) == gsmpl->ban_tokens.end();
                });
                if (exact) {
                    cur_p = { gsmpl->cur.data(), gsmpl->cur.size(), -1, false };
                    used_minp = true;
                }
            }
            if (!used_minp) {
                gsmpl->cur.resize((size_t) n_vocab);
                for (llama_token t = 0; t < n_vocab; ++t) {
                    gsmpl->cur[(size_t) t] = llama_token_data{ t, gsmpl->fallback_logits_buf[(size_t) t], 0.0f };
                }
                cur_p = { gsmpl->cur.data(), gsmpl->cur.size(), -1, false };
            }
            llama_sampler_apply(gsmpl->chain, &cur_p);
            GGML_ASSERT(cur_p.selected != -1 && "no selected token during GPU logit filter CPU fallback");
            return cur_p.data[cur_p.selected].id;
        }
    }

    llama_sampler_output snapshot;
    const llama_sampler_output * output = nullptr;
    if (common_sampler_output_enabled()) {
        snapshot = llama_get_sampler_output_ith(ctx, idx);
        output = &snapshot;
    } else {
        llama_synchronize(ctx);
    }

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly (or validate against grammar / rbudget when LLAMA_SAMPLER_TOOL_GPU=1).
    {
        id = output ? output->token : llama_get_sampled_token_ith(ctx, idx);
        gsmpl->sampled_backend = id != LLAMA_TOKEN_NULL;
        gsmpl->sampled_backend_has_probs = false;

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            if ((gsmpl->grmr || gsmpl->rbudget) && llama_sampler_tool_gpu_enabled()) {
                // Fast check for reasoning-budget forced token
                const llama_token forced = rbudget ? common_reasoning_budget_forced_token(rbudget) : LLAMA_TOKEN_NULL;
                if (forced != LLAMA_TOKEN_NULL) {
                    if (!common_sampler_token_in_list(gsmpl->ban_tokens, forced) &&
                            (!grammar_should_apply(gsmpl) || common_sampler_check_grammar_single(grmr, forced))) {
                        gsmpl->cur.clear();
                        cur_p = { nullptr, 0, -1, false };
                        return forced;
                    }
                    return common_sampler_sample_masked_fallback(gsmpl, ctx, idx, /*apply_grammar=*/true, /*greedy=*/true);
                }

                bool rbudget_rejected = false;
                if (rbudget) {
                    std::vector<llama_token> done_bans;
                    if (common_reasoning_budget_done_bans(rbudget, done_bans) &&
                            common_sampler_token_in_list(done_bans, id)) {
                        rbudget_rejected = true;
                    }
                }

                const bool need_grmr = grammar_should_apply(gsmpl);
                if (!grammar_first && !rbudget_rejected && (!need_grmr || common_sampler_check_grammar_single(grmr, id))) {
                    gsmpl->cur.clear();
                    cur_p = { nullptr, 0, -1, false };
                    return id;
                }

                // Rare grammar rejection, grammar_first=true, or rbudget DONE ban hit -> GPU masked argmax
                return common_sampler_sample_masked_fallback(gsmpl, ctx, idx, /*apply_grammar=*/need_grmr, /*greedy=*/true);
            }

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            const bool has_probs  = output ? output->probs  != nullptr : llama_get_sampled_probs_ith(ctx, idx)  != nullptr;
            const bool has_logits = output ? output->logits != nullptr : llama_get_sampled_logits_ith(ctx, idx) != nullptr;
            if (!has_logits && !has_probs) {
                // Compact greedy output has no candidate distribution to materialize.
                gsmpl->cur.clear();
                cur_p = { nullptr, 0, -1, false };
                return id;
            }

            gsmpl->set_logits(ctx, idx, output);
            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }
            gsmpl->sampled_backend_has_probs = has_probs && cur_p.size > 0 && cur_p.selected >= 0;

            return id;
        }
    }

    // Check if this row came from GPU topk_backend (leading [logit-bias, penalties, top-k] already applied on GPU)
    const bool has_sampled_logits = output ? (output->logits != nullptr && output->probs == nullptr)
                                           : (llama_get_sampled_logits_ith(ctx, idx) != nullptr && llama_get_sampled_probs_ith(ctx, idx) == nullptr);
    const bool from_gpu_topk = has_sampled_logits && gsmpl->topk_backend != nullptr &&
                               llama_sampler_chain_is_backend(gsmpl->topk_backend);

    if (from_gpu_topk && llama_sampler_tool_gpu_enabled()) {
        // 1. Handle reasoning budget FORCING directly
        const llama_token forced = rbudget ? common_reasoning_budget_forced_token(rbudget) : LLAMA_TOKEN_NULL;
        if (forced != LLAMA_TOKEN_NULL) {
            if (!common_sampler_token_in_list(gsmpl->ban_tokens, forced) &&
                    (!grammar_should_apply(gsmpl) || common_sampler_check_grammar_single(grmr, forced))) {
                gsmpl->cur = { llama_token_data{ forced, 0.0f, 1.0f } };
                cur_p = { gsmpl->cur.data(), gsmpl->cur.size(), 0, true };
                return forced;
            }
            return common_sampler_sample_masked_fallback(gsmpl, ctx, idx, /*apply_grammar=*/true, /*greedy=*/false);
        }

        // 2. If grammar_first is requested and grammar applies, go directly to GPU masked top-K
        if (grammar_first && grammar_should_apply(gsmpl)) {
            return common_sampler_sample_masked_fallback(gsmpl, ctx, idx, /*apply_grammar=*/true, /*greedy=*/false);
        }

        // 3. Load the K GPU-selected (already biased & penalized) candidates
        gsmpl->set_logits(ctx, idx, output);

        // If rbudget DONE bans overlap with the K candidates, re-select K excluding the banned token(s) on GPU
        bool rbudget_overlap = false;
        if (rbudget) {
            std::vector<llama_token> done_bans;
            if (common_reasoning_budget_done_bans(rbudget, done_bans) && !done_bans.empty()) {
                for (size_t k = 0; k < cur_p.size; ++k) {
                    if (common_sampler_token_in_list(done_bans, cur_p.data[k].id)) {
                        rbudget_overlap = true;
                        break;
                    }
                }
            }
        }
        if (rbudget_overlap) {
            id = common_sampler_sample_masked_fallback(gsmpl, ctx, idx, /*apply_grammar=*/false, /*greedy=*/false);
        } else {
            // Run ONLY the CPU tail starting at top-k (sorts the K candidates, then top-p / min-p / temp / dist)
            llama_sampler_chain_apply_from(chain, gsmpl->topk_backend_first_cpu_idx, &cur_p);
            GGML_ASSERT(cur_p.selected != -1 && "no selected token during GPU top-K sampling");
            id = cur_p.data[cur_p.selected].id;
        }

        if (!grammar_should_apply(gsmpl)) {
            return id;
        }

        // Check if sampled token fits grammar (fast path: 95-99.9% valid!)
        if (common_sampler_check_grammar_single(grmr, id)) {
            return id;
        }

        // Rare grammar rejection: resample grammar-first on GPU via 31 KB packed 32-bit bitmask!
        return common_sampler_sample_masked_fallback(gsmpl, ctx, idx, /*apply_grammar=*/true, /*greedy=*/false);
    }

    const bool grammar_now = grammar_first && grammar_should_apply(gsmpl);

    // fork: a leading min-p loads only the candidates it keeps
    if (grammar_now || !gsmpl->set_logits_min_p(ctx, idx, output)) {
        gsmpl->set_logits(ctx, idx, output);

        // apply reasoning budget first
        llama_sampler_apply(rbudget, &cur_p);
    }

    if (grammar_now) {
        llama_sampler_apply(grmr, &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    // a chain that was offloaded to a backend skips all of its samplers here, so cur_p.selected would stay
    // unset: that means the backend returned no token for this row and there is no valid CPU fallback
    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    gsmpl->set_logits(ctx, idx, output);

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first, const std::function<bool(llama_token, const llama_tokens &)> & is_stop) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    struct blf_sync_hold_guard {
        llama_context * ctx;
        bool            owns_hold;
        explicit blf_sync_hold_guard(llama_context * c)
            : ctx(c), owns_hold(c != nullptr && common_sampler_gpu_logit_filter_enabled() && !llama_synchronize_is_held(c)) {
            if (owns_hold) {
                llama_synchronize_hold(ctx, true);
            }
        }
        ~blf_sync_hold_guard() {
            if (owns_hold) {
                llama_synchronize_hold(ctx, false);
            }
        }
    } sync_hold(ctx);

    gsmpl->first_rescue = -1;
    gsmpl->top1_trace.clear();
    gsmpl->pq_trace.clear();

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        const bool stopped = llama_vocab_is_eog(vocab, id) || (is_stop && is_stop(id, result));
        result.push_back(id);

        // Stop before a bonus draw after a committed end token or stop string.
        if (draft[i] != id || stopped) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const auto & q     = draft_q[i];

        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // Empty draft distribution row signals point-mass id-match (q = delta_{draft[i]}):
        // accept with probability p_x and resample residual norm(max(0, p - delta_{draft[i]})),
        // preserving the exact target distribution p.
        const bool point_mass = q.empty();
        const float q_x = point_mass ? 1.0f : prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float q_k = point_mass
                ? (cur_p->data[k].id == draft[i] ? 1.0f : 0.0f)
                : prob_of(q.data(), q.size(), cur_p->data[k].id);
            const float r = p_of(k) - q_k;
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first, const std::function<bool(llama_token, const llama_tokens &)> & is_stop) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first, is_stop);
}

// vocabulary lookups for common_sampler_grammar_draft; the caller owns the cache (no process-wide map keyed by a
// vocab address that a later model could reuse)
struct common_grammar_draft_vocab {
    const llama_vocab *                          vocab   = nullptr;
    int32_t                                      n_vocab = 0;
    std::unordered_map<std::string, llama_token> by_piece; // text piece -> token (first token with that piece)
    std::vector<std::pair<char, llama_token>>    bytes;    // single-byte pieces, used to probe the grammar one char at a time
    std::array<llama_token, 256>                 by_byte;  // the same, by byte (LLAMA_TOKEN_NULL = none)
    std::vector<llama_token>                     eog;
    size_t                                       max_piece = 0;
};
using grammar_draft_vocab = common_grammar_draft_vocab;

static const grammar_draft_vocab & grammar_draft_vocab_get(const llama_vocab * vocab, common_grammar_draft_vocab_ptr & cache) {
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (cache && cache->vocab == vocab && cache->n_vocab == n_vocab) {
        return *cache;
    }
    auto gv = std::make_shared<common_grammar_draft_vocab>();
    gv->vocab   = vocab;
    gv->n_vocab = n_vocab;
    gv->by_byte.fill(LLAMA_TOKEN_NULL);
    for (llama_token t = 0; t < n_vocab; t++) {
        if (llama_vocab_is_eog(vocab, t)) {
            gv->eog.push_back(t);
            continue;
        }
        const std::string piece = common_token_to_piece(vocab, t, false); // control tokens render empty
        if (piece.empty() || gv->by_piece.count(piece)) {
            continue;
        }
        gv->by_piece.emplace(piece, t);
        gv->max_piece = std::max(gv->max_piece, piece.size());
        if (piece.size() == 1) {
            gv->bytes.emplace_back(piece[0], t);
            gv->by_byte[(unsigned char) piece[0]] = t;
        }
    }
    cache = std::move(gv);
    return *cache;
}

static bool grammar_allows(llama_sampler * grmr, llama_token token) {
    llama_token_data       td  = { token, 0.0f, 0.0f };
    llama_token_data_array arr = { &td, 1, -1, false };
    llama_sampler_apply(grmr, &arr);
    return td.logit != -INFINITY;
}

// the bytes the grammar allows next, checked in one pass
static std::bitset<256> grammar_allowed_bytes(llama_sampler * grmr, const grammar_draft_vocab & gv) {
    std::vector<llama_token_data> data;
    data.reserve(gv.bytes.size());
    for (const auto & e : gv.bytes) {
        data.push_back({ e.second, 0.0f, 0.0f });
    }
    llama_token_data_array arr = { data.data(), data.size(), -1, false };
    llama_sampler_apply(grmr, &arr);
    std::bitset<256> res;
    for (size_t i = 0; i < data.size(); i++) {
        if (data[i].logit != -INFINITY) {
            res.set((unsigned char) gv.bytes[i].first);
        }
    }
    return res;
}

// The whitespace a JSON reply is expected to put at the end of `text`, where the grammar allows any amount of it, guessed
// from the way it was written so far. `text` may end inside that whitespace; false when there is nothing to go by.
static bool grammar_space_rest(const std::string & text, std::string & rest) {
    static const char * ws = " \t\n\r";
    rest.clear();
    const size_t last = text.find_last_not_of(ws);
    if (last == std::string::npos) {
        return true;
    }
    const std::string have = text.substr(last + 1);

    // whitespace between `i` and the next character, which has to be there
    const auto run_after = [&](size_t i, std::string & run) {
        const size_t e = text.find_first_not_of(ws, i + 1);
        if (e == std::string::npos) {
            return false;
        }
        run = text.substr(i + 1, e - i - 1);
        return true;
    };
    // after a key: as after the last key
    std::string colon = " ";
    for (size_t i = text.rfind("\":", last); i != std::string::npos; i = i > 0 ? text.rfind("\":", i - 1) : std::string::npos) {
        if (i + 1 < last && run_after(i + 1, colon)) {
            break;
        }
    }
    // before an entry: as before the last one on the same level; when it is the second one, as the first one if that has a
    // line of its own, else as after a key
    std::string entry = colon.empty() ? "" : " ";
    int         depth = 0;
    for (size_t i = last; i-- > 0; ) {
        const char c = text[i];
        const bool open = c == '{' || c == '[';
        if (c == '}' || c == ']') {
            depth++;
        } else if (open && depth > 0) {
            depth--;
        } else if (depth == 0 && (open || (c == ',' && i > 0 && strchr("\"]}0123456789el", text[i - 1])))) {
            std::string run;
            const bool found = run_after(i, run) && text[i + 1 + run.size()] == '"';
            if (found && (!open || run.find('\n') != std::string::npos)) {
                entry = run;
            }
            if (found || open) {
                break;
            }
        }
    }

    std::string want;
    if (text[last] == ':') {
        want = colon;
    } else if (text[last] == ',') {
        want = entry;
        if (last > 1 && strchr("]}", text[last - 1])) { // after a nested part: as deep as its closing bracket
            const size_t e = text.find_last_not_of(ws, last - 2);
            if (e != std::string::npos && text.find('\n', e + 1) < last - 1) {
                want = text.substr(e + 1, last - 2 - e);
            }
        }
    } else if (entry.find('\n') != std::string::npos || have.find('\n') != std::string::npos) {
        return false; // one entry per line: the first or a deeper or a closing line, its indent is not known
    }
    if (want.compare(0, have.size(), have) != 0) {
        return true; // written in another way this time
    }
    rest = want.substr(have.size());
    return true;
}

// The text the grammar forces from its current state: one char at a time while exactly one byte (and no end of
// generation) can follow; stops at a non-ASCII byte. Between the parts of a JSON reply the grammar allows optional
// whitespace: there the text goes on as the reply did before (`before` = its last text). That part is a guess, which the
// verification checks like every other draft token.
static std::string grammar_forced_text(llama_sampler * grmr, const grammar_draft_vocab & gv, size_t n_max, const std::string & before) {
    std::string out;
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> probe(llama_sampler_clone(grmr), llama_sampler_free);
    const auto push = [&](char c) {
        out += c;
        llama_sampler_accept(probe.get(), gv.by_byte[(unsigned char) c]);
    };
    while (out.size() < n_max) {
        if (std::any_of(gv.eog.begin(), gv.eog.end(), [&](llama_token t) { return grammar_allows(probe.get(), t); })) {
            break;
        }
        auto ok = grammar_allowed_bytes(probe.get(), gv);
        if (ok.count() > 1 && ok[' '] && (ok['\n'] || ok['\t']) && !ok['~']) { // optional whitespace, not free text
            auto next = ok;
            for (const char c : { ' ', '\t', '\n', '\r' }) {
                next.reset((unsigned char) c);
            }
            std::string run;
            if (next.count() == 1 && (next[':'] || next[','])) {
                // nobody writes whitespace there
            } else if (!grammar_space_rest(before + out, run)) {
                break;
            }
            bool fits = true;
            for (const char c : run) {
                if (gv.by_byte[(unsigned char) c] == LLAMA_TOKEN_NULL || !grammar_allows(probe.get(), gv.by_byte[(unsigned char) c])) {
                    fits = false;
                    break;
                }
                push(c);
            }
            if (!fits) {
                break;
            }
            if (!run.empty()) {
                ok = grammar_allowed_bytes(probe.get(), gv);
            }
            for (const char c : { ' ', '\t', '\n', '\r' }) {
                ok.reset((unsigned char) c);
            }
        }
        if (ok.count() != 1) {
            break;
        }
        int c = 0;
        while (!ok[c]) {
            c++;
        }
        if (c >= 0x80) {
            break;
        }
        push((char) c);
    }
    return out;
}

// the tokens of `text` as the tokenizer cuts it, which is how a model writes it; empty when they do not spell `text`
static llama_tokens grammar_tokenize_exact(const llama_vocab * vocab, const std::string & text) {
    llama_tokens res = common_tokenize(vocab, text, /*add_special=*/false, /*parse_special=*/false);
    std::string back;
    for (const llama_token t : res) {
        back += common_token_to_piece(vocab, t, false);
    }
    if (back != text) {
        res.clear();
    }
    return res;
}

common_sampler_grammar_draft_stats common_sampler_grammar_draft(struct common_sampler * gsmpl, const struct llama_vocab * vocab, llama_tokens & draft, std::vector<std::vector<llama_token_data>> & draft_q, int32_t n_max, common_grammar_draft_vocab_ptr & vocab_cache, bool fill_empty) {
    common_sampler_grammar_draft_stats stats;
    if (!gsmpl || (draft.empty() && !fill_empty) || !grammar_should_apply(gsmpl)) {
        return stats;
    }
    const int64_t t_start = ggml_time_us();
    const auto &  gv      = grammar_draft_vocab_get(vocab, vocab_cache);

    llama_sampler * grmr = llama_sampler_clone(gsmpl->grmr);
    try {
        // 1. keep the draft up to and including the first token the grammar rejects
        size_t keep  = 0;
        bool   ended = false; // no grammar state to continue from: an end-of-generation token or a rejected token
        for (; keep < draft.size(); keep++) {
            if (!grammar_allows(grmr, draft[keep])) {
                break;
            }
            if (llama_vocab_is_eog(vocab, draft[keep])) {
                keep++;
                ended = true;
                break;
            }
            llama_sampler_accept(grmr, draft[keep]);
        }
        if (!ended && keep < draft.size()) {
            // The rejected token stays as the last one and nothing is appended after it. The p/q test is exact only for a
            // token drawn from its q: to drop it because of what it is would leave the others tested against the wrong q.
            // Without q (id-match) it may go, but a round needs one token to verify.
            if (keep == 0 || !draft_q.empty()) {
                keep++;
            }
            ended = true;
        }
        if (keep < draft.size()) {
            stats.n_cut = (int32_t) (draft.size() - keep);
            draft.resize(keep);
            if (!draft_q.empty()) {
                draft_q.resize(keep);
            }
        }

        // 2. fill up with forced text, cut by the tokenizer; where that does not spell the text, the longest vocabulary
        // token that is a prefix of it, repeatedly
        if (!ended && (int32_t) draft.size() < n_max) {
            std::string before;
            const auto & prev = gsmpl->prev;
            for (size_t i = std::min<size_t>(prev.size(), 64); i > 0; i--) {
                before += common_token_to_piece(vocab, prev.rat(i - 1), false);
            }
            for (const llama_token t : draft) {
                before += common_token_to_piece(vocab, t, false);
            }
            std::string  forced = grammar_forced_text(grmr, gv, 16*(size_t) (n_max - (int32_t) draft.size()), before);
            // a space at the end belongs to the token of the free text that follows
            while (!forced.empty() && forced.back() == ' ') {
                forced.pop_back();
            }
            const llama_tokens toks = grammar_tokenize_exact(vocab, forced);
            for (size_t i = 0; !forced.empty() && (int32_t) draft.size() < n_max; i++) {
                llama_token tok = LLAMA_TOKEN_NULL;
                size_t      len = 0;
                if (!toks.empty()) {
                    if (i == toks.size()) {
                        break;
                    }
                    tok = toks[i];
                    len = common_token_to_piece(vocab, tok, false).size();
                } else {
                    for (len = std::min(forced.size(), gv.max_piece); len > 0; len--) {
                        const auto it = gv.by_piece.find(forced.substr(0, len));
                        if (it != gv.by_piece.end()) {
                            tok = it->second;
                            break;
                        }
                    }
                }
                if (tok == LLAMA_TOKEN_NULL || !grammar_allows(grmr, tok)) {
                    break;
                }
                llama_sampler_accept(grmr, tok);
                draft.push_back(tok);
                if (!draft_q.empty()) {
                    draft_q.push_back({ { tok, 0.0f, 1.0f } });
                }
                forced.erase(0, len);
                stats.n_forced++;
            }
        }
    } catch (const std::exception & e) {
        LOG_WRN("%s: grammar check of the draft stopped: %s\n", __func__, e.what());
    }
    llama_sampler_free(grmr);

    stats.t_us = std::max<int64_t>(1, ggml_time_us() - t_start); // > 0 marks "the grammar check ran"
    return stats;
}

// an environment switch set to a number that is zero (0, 00, 0.0), off, false, no, n, none or disabled (any case, spaces
// around it do not count) or to spaces only; every other value means on
static bool common_sampler_env_is_off(const char * value) {
    std::string v = value;
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    const size_t i0 = v.find_first_not_of(" \t\r\n");
    if (i0 == std::string::npos) {
        return !v.empty();
    }
    v = v.substr(i0, v.find_last_not_of(" \t\r\n") - i0 + 1);
    char * end = nullptr;
    if (std::strtod(v.c_str(), &end) == 0.0 && end != v.c_str() && *end == '\0') {
        return true;
    }
    return v == "no" || v == "n" || v == "none" || common_arg_utils::is_falsey(v);
}

// [GRAMPQ] LLAMA_SPEC_PQ_GRAMMAR (default on, =0 is the kill switch): exact p/q verification also runs when the slot has a
// grammar (an OpenAI tools request carries a lazy tool-call grammar) or a reasoning budget sampler. Off, such slots fall back to
// id-match. Positions where the grammar applies are verified by common_sampler_verify_pq_grammar() below against the exact law of
// plain grammar sampling, never with mode bias. The reasoning budget sampler is part of the chain's law in both modes.
static bool common_sampler_pq_grammar_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_SPEC_PQ_GRAMMAR");
        const bool v = e == nullptr || !common_sampler_env_is_off(e);
        if (!v) {
            LOG_INF("[GRAMPQ] LLAMA_SPEC_PQ_GRAMMAR=0: grammar / reasoning-budget requests verify drafts by id-match (no exact p/q, no mode bias)\n");
        }
        return v;
    }();
    return on;
}

// [Q4S-DQ] LLAMA_Q4S_DQ=1 (default off): keep exact p/q verification (and mode-bias rescue when enabled)
// active when a reasoning/answer-budget sampler (rbudget) is attached without a grammar. LLAMA_SPEC_PQ_GRAMMAR
// (default on) already covers this case, so it only matters together with LLAMA_SPEC_PQ_GRAMMAR=0.
bool common_sampler_q4s_dq_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_Q4S_DQ");
        if (!e || !*e) {
            return false;
        }
        const bool v = !common_sampler_env_is_off(e);
        if (v) {
            LOG_INF("[Q4S-DQ] engaged: exact p/q verification stays active under reasoning/answer-budget reserve (rbudget without grammar)\n");
        }
        return v;
    }();
    return on;
}

// [GRAMPQ] process-wide counters, logged at the first position and then at powers of two from 64
static void common_sampler_grampq_progress(bool full_pass) {
    static std::atomic<uint64_t> n_pos{0};
    static std::atomic<uint64_t> n_full{0};
    const uint64_t full = n_full.fetch_add(full_pass ? 1 : 0) + (full_pass ? 1 : 0);
    const uint64_t n    = n_pos.fetch_add(1) + 1;
    if (n == 1) {
        LOG_INF("[GRAMPQ] ENGAGED: exact p/q draft verification with a grammar, no mode bias\n");
    }
    if (n >= 64 && (n & (n - 1)) == 0) {
        LOG_INF("[GRAMPQ] grammar verify positions=%llu full_vocab_passes=%llu\n", (unsigned long long) n, (unsigned long long) full);
    }
}

// true if common_sampler_verify_pq_grammar() handles the row: the grammar applies and the row was not sampled on the backend
static bool common_sampler_grammar_row(struct common_sampler * gsmpl, struct llama_context * ctx, int idx) {
    if (!grammar_should_apply(gsmpl)) {
        return false;
    }
    return (common_sampler_output_enabled() ? llama_get_sampler_output_ith(ctx, idx).token : llama_get_sampled_token_ith(ctx, idx)) == LLAMA_TOKEN_NULL;
}

// the two draws of plain grammar sampling: masked = false samples the chain without looking at the grammar, masked = true applies
// the grammar to the full vocab first. Leaves the law of the draw in cur_p.
static llama_token common_sampler_sample_grammar_draw(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool masked) {
    llama_sampler_output snapshot;
    const llama_sampler_output * output = nullptr;
    if (common_sampler_output_enabled()) {
        snapshot = llama_get_sampler_output_ith(ctx, idx);
        output = &snapshot;
    } else {
        llama_synchronize(ctx);
    }
    gsmpl->sampled_backend = false;
    gsmpl->sampled_backend_has_probs = false;
    auto & cur_p = gsmpl->cur_p;
    const bool has_sampled_logits = output ? (output->logits != nullptr && output->probs == nullptr)
                                           : (llama_get_sampled_logits_ith(ctx, idx) != nullptr && llama_get_sampled_probs_ith(ctx, idx) == nullptr);
    const bool from_gpu_topk = has_sampled_logits && gsmpl->topk_backend != nullptr &&
                               llama_sampler_chain_is_backend(gsmpl->topk_backend) &&
                               llama_sampler_tool_gpu_enabled();
    if (from_gpu_topk) {
        bool full_row = masked || (gsmpl->rbudget && common_reasoning_budget_forced_token(gsmpl->rbudget) != LLAMA_TOKEN_NULL);
        if (!full_row) {
            gsmpl->set_logits(ctx, idx, output);
            std::vector<llama_token> done_bans;
            if (gsmpl->rbudget && common_reasoning_budget_done_bans(gsmpl->rbudget, done_bans) && !done_bans.empty()) {
                for (size_t k = 0; k < cur_p.size && !full_row; ++k) {
                    full_row = common_sampler_token_in_list(done_bans, cur_p.data[k].id);
                }
            }
        }
        if (full_row) {
            return common_sampler_sample_masked_fallback(gsmpl, ctx, idx, /*apply_grammar=*/masked, /*greedy=*/false);
        }
        llama_sampler_chain_apply_from(gsmpl->chain, gsmpl->topk_backend_first_cpu_idx, &cur_p);
    } else {
        if (masked || !gsmpl->set_logits_min_p(ctx, idx, output)) {
            gsmpl->set_logits(ctx, idx, output);
            llama_sampler_apply(gsmpl->rbudget, &cur_p);
        }
        if (masked) {
            llama_sampler_apply(gsmpl->grmr, &cur_p);
        }
        llama_sampler_apply(gsmpl->chain, &cur_p);
    }
    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");
    return cur_p.data[cur_p.selected].id;
}

// [GRAMPQ] exact p/q verification under a grammar; x_c and cur_p come from common_sampler_sample_grammar_draw(masked = false).
// c = the chain's law without the grammar, g = the grammar-first law (needs a full-vocab grammar pass), w = the c-mass of the
// tokens the grammar refuses. Plain sampling draws from c and, if that token is refused, from g: L = c*[valid] + w*g.
//
// Step 1 is the ordinary p/q step for the target c in which every refused token stands for one outcome R (q(R) = 0). With
// m(y) = min(c(y)*[valid y], q(y)) and Z = 1 - sum m, it emits a valid y with probability m(y) + Z * (c(y)*[valid y] - m(y))/Z
// = c(y)*[valid y], and R with probability Z * w/Z = w. Step 2 runs only on R and emits a token distributed as g.
// So P(y) = c(y)*[valid y] + w*g(y) = L(y), and g is computed with probability w, exactly as often as in plain sampling.
//
// Given R the draft token is distributed as q2 = (q - m)/Z, so step 2 is again a p/q step, with target g and proposal q2.
// Only the tokens of q and the drawn token are checked against the grammar: any other refused token has q = 0 already.
static common_sampler_pq_multi_result common_sampler_verify_pq_grammar(struct common_sampler * gsmpl, struct llama_context * ctx, int idx,
        const std::vector<llama_token_data> & q, const llama_token * cands, size_t n_cands, llama_token x_c, const llama_vocab * vocab) {
    auto & cur_p = gsmpl->cur_p;
    auto & stats = gsmpl->pq_stats;

    std::vector<llama_token_data> chk;
    chk.reserve(q.size() + n_cands);
    for (const auto & c : q) {
        chk.push_back({ c.id, 0.0f, c.p });
    }
    for (size_t j = 0; j < n_cands; ++j) {
        chk.push_back({ cands[j], 0.0f, 0.0f });
    }
    llama_token_data_array chk_arr = { chk.data(), chk.size(), -1, false };
    llama_sampler_apply(gsmpl->grmr, &chk_arr);
    std::vector<llama_token> refused;
    for (const auto & c : chk) {
        if (c.logit == -INFINITY) {
            refused.push_back(c.id);
        }
    }
    std::sort(refused.begin(), refused.end());

    // relabel the refused tokens of q as R (LLAMA_TOKEN_NULL)
    std::vector<std::pair<size_t, llama_token>> relabeled;
    for (size_t k = 0; k < cur_p.size && !refused.empty(); ++k) {
        if (std::binary_search(refused.begin(), refused.end(), cur_p.data[k].id)) {
            relabeled.emplace_back(k, cur_p.data[k].id);
            cur_p.data[k].id = LLAMA_TOKEN_NULL;
        }
    }
    if (std::binary_search(refused.begin(), refused.end(), x_c)) {
        x_c = LLAMA_TOKEN_NULL;
    }

    auto res = common_sampler_verify_pq_multi(cur_p, q, cands, n_cands, x_c, gsmpl->pq_rng, /*beat=*/false, stats, vocab);
    const bool full_pass = res.accepted_idx < 0 && (res.id == LLAMA_TOKEN_NULL || !grammar_allows(gsmpl->grmr, res.id));
    stats.n_grammar_pos++;
    stats.n_grammar_full += full_pass ? 1 : 0;
    common_sampler_grampq_progress(full_pass);
    if (!full_pass) {
        for (const auto & [k, id] : relabeled) {
            cur_p.data[k].id = id;
        }
        return res;
    }

    std::vector<llama_token_data> q2;
    double z = 0.0;
    if (n_cands == 1) {
        q2 = q;
        for (auto & c : q2) {
            c.p = std::max(0.0f, c.p - prob_of(cur_p.data, cur_p.size, c.id));
            z += c.p;
        }
    }
    const llama_token x_g = common_sampler_sample_grammar_draw(gsmpl, ctx, idx, /*masked=*/true);
    if (z > 0.0) {
        for (auto & c : q2) {
            c.p = (float) (c.p / z);
        }
        common_sampler_pq_stats s2; // the position is already counted as a rejection
        const auto r2 = common_sampler_verify_pq(cur_p, q2, cands[0], x_g, gsmpl->pq_rng, /*beat=*/false, s2, vocab);
        if (r2.accepted) {
            stats.n_rej--;
            stats.n_match += s2.n_match;
            stats.n_extra += s2.n_extra;
        }
        return { r2.id, r2.accepted ? 0 : -1, false };
    }
    // several candidates (tree verify): x_g ~ g is emitted as is, a drafted candidate is kept when it equals x_g
    res = { x_g, -1, false };
    for (size_t j = 0; j < n_cands; ++j) {
        if (cands[j] == x_g) {
            res.accepted_idx = (int32_t) j;
            stats.n_rej--;
            stats.n_match++;
            break;
        }
    }
    return res;
}

bool common_sampler_get_keyed_state(const struct common_sampler * gsmpl, uint64_t & seed, uint64_t & n) {
    return gsmpl && common_sampler_chain_keyed_state(gsmpl->chain, seed, n);
}

bool common_sampler_id_match_only(const struct common_sampler * gsmpl) {
    uint64_t seed, n;
    return common_sampler_rtb_hash_enabled() || common_sampler_shared_gumbel_enabled() || common_sampler_get_keyed_state(gsmpl, seed, n);
}

bool common_sampler_pq_supported(const struct common_sampler * gsmpl) {
    uint64_t seed, n;
    if (!gsmpl || common_sampler_shared_gumbel_enabled() || common_sampler_get_keyed_state(gsmpl, seed, n)) {
        return false;
    }
    if (gsmpl->grmr && !common_sampler_pq_grammar_enabled()) {
        return false;
    }
    if (gsmpl->rbudget && !common_sampler_rbudget_is_done_passthrough(gsmpl, /*require_no_bans=*/ false) &&
            !common_sampler_pq_grammar_enabled() && !common_sampler_q4s_dq_enabled()) {
        return false;
    }
    const auto & params = gsmpl->params;
    return params.temp > 0.0f && params.mirostat == 0 &&
        (!params.spec_lossy || std::find(params.samplers.begin(), params.samplers.end(), COMMON_SAMPLER_TYPE_ADAPTIVE_P) == params.samplers.end());
}

bool common_sampler_peek_pq_draws(const struct common_sampler * gsmpl, double * out_draws, int32_t n_draws) {
    if (!gsmpl || !out_draws || n_draws <= 0) {
        return false;
    }
    if (!common_sampler_pq_supported(gsmpl) ||
            gsmpl->grmr != nullptr ||
            !common_sampler_rbudget_is_done_passthrough(gsmpl, /*require_no_bans=*/ false) ||
            common_sampler_rtb_hash_enabled() ||
            common_sampler_shared_gumbel_enabled()) {
        return false;
    }
    // Under spec_lossy (--spec-mb-mtp), verify_pq consumes pq_rng identically for exact p/q
    // accept/residual before any mode-bias rescue; on the rare rescue rounds actual_accepted > predicted,
    // so ggml_mtp_ahead_check_hit detects MISS_ACCEPT_MISMATCH and falls back cleanly.
    std::mt19937 rng_copy = gsmpl->pq_rng;
    for (int32_t i = 0; i < n_draws; ++i) {
        // Fresh stateless distribution per draw matches common_sampler_verify_pq_impl.
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        out_draws[i] = uniform(rng_copy);
    }
    return true;
}

const common_sampler_pq_stats & common_sampler_get_pq_stats(const struct common_sampler * gsmpl) {
    return gsmpl->pq_stats;
}

double common_sampler_mb_effective_kappa(const common_sampler_mb_params & mb, size_t pos, size_t n_draft) {
    if (!(mb.kappa > 1.0) || !mb.pos_weight || n_draft <= 1) {
        return mb.kappa;
    }
    // continuation value V_j = (1 - a^(n_draft - pos)) / (1 - a) with retention a = 0.8, normalized by its mean over
    // the positions so that the mean of log(kappa_j) is log(kappa): more room early in the block, less at the end
    constexpr double a = 0.80;
    const size_t j = std::min(pos, n_draft - 1);
    const double v_j = (1.0 - std::pow(a, (double) (n_draft - j))) / (1.0 - a);
    double v_sum = 0.0;
    for (size_t k = 0; k < n_draft; ++k) {
        v_sum += (1.0 - std::pow(a, (double) (n_draft - k))) / (1.0 - a);
    }
    return std::exp(std::log(mb.kappa) * (v_j / (v_sum / (double) n_draft)));
}

// rescue probability of the weighted rule for draft d (target p_d, draft q_d) over replacement y (target p_y,
// residual mass mass_y = max(0, p_y - q_y)); kappa <= 1 gives the hard threshold p_d >= alpha * p_y
static inline double common_sampler_mb_rescue_weight(double p_d, double q_d, double p_y, double mass_y,
        const common_sampler_mb_params & mb) {
    if (!(p_d > 0.0) || p_d < mb.alpha * p_y) {
        return 0.0;
    }
    if (!(mb.kappa > 1.0)) {
        return 1.0;
    }
    if (!(p_y > 0.0)) {
        return 0.0;
    }
    // w = min(1, (kappa - 1) / (a + kappa * b)), a = max(0, q(d)/p(d) - 1), b = clamp(mass_y / p(y), 0, 1):
    // keeps p(x) / kappa <= p_mb(x) <= kappa * p(x) for every token x
    const double a = std::max(0.0, q_d / p_d - 1.0);
    const double b = std::clamp(mass_y / p_y, 0.0, 1.0);
    const double denom = a + mb.kappa * b;
    return denom > 0.0 ? std::min(1.0, (mb.kappa - 1.0) / denom) : 1.0;
}

static std::vector<double> common_sampler_pq_mode_distribution_weighted(const llama_token_data_array & p,
        const std::vector<llama_token_data> & q, const std::function<bool(llama_token)> & is_stop,
        const common_sampler_mb_params & mb) {
    std::vector<double> law(p.size), residual(p.size), excess(p.size), qv(p.size);
    double total = 0.0;
    for (size_t k = 0; k < p.size; ++k) {
        double qk = 0.0;
        for (const auto & c : q) {
            if (c.id == p.data[k].id) { qk = c.p; break; }
        }
        qv[k] = qk;
        law[k] = p.data[k].p;
        residual[k] = std::max(0.0, law[k] - qk);
        excess[k] = std::max(0.0, qk - law[k]);
        total += residual[k];
    }
    if (total <= 0.0) { return law; }
    // each rejected-draft/replacement pair's joint mass excess[d] * residual[y] / total moves from y to d with
    // probability w(d, y); drafts outside p (p(d) = 0) never rescue
    for (size_t d = 0; d < p.size; ++d) {
        if (excess[d] <= 0.0 || p.data[d].p <= 0.0f || (is_stop && is_stop(p.data[d].id))) { continue; }
        for (size_t y = 0; y < p.size; ++y) {
            if (residual[y] <= 0.0 || (is_stop && is_stop(p.data[y].id))) { continue; }
            const double w = common_sampler_mb_rescue_weight(p.data[d].p, qv[d], p.data[y].p, residual[y], mb);
            if (w <= 0.0) { continue; }
            const double moved = excess[d] * residual[y] / total * w;
            law[d] += moved;
            law[y] -= moved;
        }
    }
    return law;
}

std::vector<double> common_sampler_pq_mode_distribution(const llama_token_data_array & p,
        const std::vector<llama_token_data> & q, const std::function<bool(llama_token)> & is_stop,
        const common_sampler_mb_params & mb) {
    if (mb.weighted()) {
        return common_sampler_pq_mode_distribution_weighted(p, q, is_stop, mb);
    }
    std::vector<double> law(p.size), residual(p.size), excess(p.size);
    double total = 0.0;
    for (size_t k = 0; k < p.size; ++k) {
        double qk = 0.0;
        for (const auto & c : q) {
            if (c.id == p.data[k].id) { qk = c.p; break; }
        }
        law[k] = p.data[k].p;
        residual[k] = std::max(0.0, law[k] - qk);
        excess[k] = std::max(0.0, qk - law[k]);
        total += residual[k];
    }
    if (total <= 0.0) { return law; }
    // Exact verification emits p. Rescue redirects each rejected-draft/replacement pair's
    // joint mass, excess[d] * residual[y] / total, from y to d when kappa * p(d) >= p(y), scaled by alpha.
    // Drafts outside p have p(d)=0 and cannot beat a positive residual replacement.
    static const double mb_kappa = [] {
        const char * e = std::getenv("LLAMA_SPEC_MB_KAPPA");
        const double v = e && *e ? std::atof(e) : 1.0;
        return (v >= 1.0 && std::isfinite(v)) ? v : 1.0;
    }();
    static const double mb_alpha = [] {
        const char * e = std::getenv("LLAMA_SPEC_MB_ALPHA");
        const double v = e && *e ? std::atof(e) : 1.0;
        return (v >= 0.0 && v <= 1.0 && std::isfinite(v)) ? v : 1.0;
    }();
    for (size_t d = 0; d < p.size; ++d) {
        if (excess[d] <= 0.0 || p.data[d].p <= 0.0f || (is_stop && is_stop(p.data[d].id))) { continue; }
        for (size_t y = 0; y < p.size; ++y) {
            if (residual[y] <= 0.0 || mb_kappa * (double) p.data[d].p < (double) p.data[y].p ||
                    (is_stop && is_stop(p.data[y].id))) { continue; }
            const double moved = mb_alpha * excess[d] * residual[y] / total;
            law[d] += moved;
            law[y] -= moved;
        }
    }
    return law;
}

// weighted = true only for beat with mb.weighted(); weighted = false is the classic rule, unchanged
template<bool cache_q, bool beat, bool weighted>
static common_sampler_pq_result common_sampler_verify_pq_impl(const llama_token_data_array & p, const std::vector<llama_token_data> & q,
        llama_token d, llama_token x, std::mt19937 & rng, common_sampler_pq_stats & stats,
        const llama_vocab * vocab, const std::function<bool(llama_token)> & is_stop, const common_sampler_mb_params & mb) {
    static_assert(!weighted || beat, "the weighted rule is a beat rule");
    GGML_UNUSED(mb);
    // [T5-IDLE] H6: stack-allocated open-addressed hash table for O(1) q lookup when p is wide (e.g. top_k=0)
    // and |q| <= 32, avoiding O(|p|*|q|) linear scan with zero heap allocation and bit-identical results.
    constexpr size_t Q_HASH_SIZE = 64;
    constexpr size_t Q_HASH_MASK = Q_HASH_SIZE - 1;
    const bool use_q_hash = p.size > 16 && q.size() >= 8 && q.size() <= 32;
    llama_token q_hash_keys[Q_HASH_SIZE];
    double      q_hash_vals[Q_HASH_SIZE];
    if (use_q_hash) {
        for (size_t s = 0; s < Q_HASH_SIZE; ++s) {
            q_hash_keys[s] = LLAMA_TOKEN_NULL;
        }
        for (const auto & c : q) {
            size_t slot = ((uint32_t) c.id * 2654435761u) & Q_HASH_MASK;
            while (q_hash_keys[slot] != LLAMA_TOKEN_NULL && q_hash_keys[slot] != c.id) {
                slot = (slot + 1) & Q_HASH_MASK;
            }
            if (q_hash_keys[slot] == LLAMA_TOKEN_NULL) {
                q_hash_keys[slot] = c.id;
                q_hash_vals[slot] = c.p;
            }
        }
    }
    auto q_of = [&](llama_token id) -> double {
        if (use_q_hash) {
            size_t slot = ((uint32_t) id * 2654435761u) & Q_HASH_MASK;
            while (q_hash_keys[slot] != LLAMA_TOKEN_NULL) {
                if (q_hash_keys[slot] == id) {
                    return q_hash_vals[slot];
                }
                slot = (slot + 1) & Q_HASH_MASK;
            }
            return 0.0;
        }
        for (const auto & c : q) {
            if (c.id == id) {
                return c.p;
            }
        }
        return 0.0;
    };
    // Reuse draft probabilities after rejection without changing the residual sum order.
    constexpr size_t n_local = 64;
    double q_local[cache_q ? n_local : 1];
    std::unique_ptr<double[]> q_heap;
    if (cache_q && p.size > n_local) { q_heap.reset(new double[p.size]); }
    double * q_aligned = p.size > n_local ? q_heap.get() : q_local;
    double p_d = 0.0, q_d = 0.0, sum_min = 0.0;
    for (size_t k = 0; k < p.size; ++k) {
        const auto & c = p.data[k];
        const double qk = q_of(c.id);
        if (cache_q) { q_aligned[k] = qk; }
        if (c.id == d) {
            p_d = c.p;
            q_d = qk;
        }
        sum_min += std::min((double) c.p, qk);
    }
    stats.n_pos++;
    if constexpr (weighted) {
        stats.n_mb_weighted++;
    }
    stats.sum_p_d += p_d;
    stats.sum_min += sum_min;

    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    common_sampler_pq_result res{d};
    res.accepted = x == d;
    if (res.accepted) {
        stats.n_match++;
    } else if (p_d > 0.0 && q_d > 0.0 && p_d < 1.0) {
        const double a = std::min(1.0, p_d / q_d);
        const double r = (a - p_d) / (1.0 - p_d);
        if (r > 0.0 && uniform(rng) < r) {
            res.accepted = true;
            stats.n_extra++;
        }
    }
    if (res.accepted) {
        return res;
    }

    double total = 0.0;
    for (size_t k = 0; k < p.size; ++k) {
        const double mass = std::max(0.0, (double) p.data[k].p - (cache_q ? q_aligned[k] : q_of(p.data[k].id)));
        if (cache_q) { q_aligned[k] = mass; }
        total += mass;
    }
    res.id = x;
    [[maybe_unused]] double mass_replacement = 0.0; // residual mass of the replacement (weighted rule only)
    if (total > 0.0) {
        const double target = uniform(rng) * total;
        double run = 0.0;
        for (size_t k = 0; k < p.size; ++k) {
            const auto & c = p.data[k];
            const double mass = cache_q ? q_aligned[k] : std::max(0.0, (double) c.p - q_of(c.id));
            if (beat && mass <= 0.0) {
                continue;
            }
            // Keep the last positive entry as a rounding fallback. Zero residual mass is never selected.
            if (beat) {
                res.id = c.id;
                res.p_replacement = c.p;
                if constexpr (weighted) { mass_replacement = mass; }
            }
            run += mass;
            if (beat ? run > target : run >= target) {
                res.id = c.id;
                res.p_replacement = c.p;
                if constexpr (weighted) { mass_replacement = mass; }
                break;
            }
        }
    } else {
        res.p_replacement = prob_of(p.data, p.size, x);
    }
    res.replacement = res.id;
    const auto ends = [&](llama_token id) {
        return (vocab && llama_vocab_is_eog(vocab, id)) || (is_stop && is_stop(id));
    };
    if constexpr (weighted) {
        // --spec-mb-kappa / --spec-mb-alpha: keep d with probability w(d, y); the LLAMA_SPEC_MB_KAPPA / _ALPHA
        // environment knobs below belong to the classic path and are not read here
        const double w = common_sampler_mb_rescue_weight(p_d, q_d, res.p_replacement, mass_replacement, mb);
        if (w > 0.0 && !ends(d) && !ends(res.replacement) && (w >= 1.0 || uniform(rng) < w)) {
            res.id = d;
            res.accepted = true;
            res.rescued = true;
            stats.n_lossy++;
        } else {
            stats.n_rej++;
        }
        return res;
    }
    // Bounded-KL mode-biasing (OPT7): defaults (kappa=1.0, alpha=1.0) are bit-identical to stock p_d >= p_replacement.
    // Opt-in knobs: LLAMA_SPEC_MB_KAPPA (e.g. 3.0) allows rescuing when kappa * p_d >= p_replacement (bounded ratio <= kappa),
    // LLAMA_SPEC_MB_ALPHA (e.g. 0.5) throttles rescue probability to keep KL bounded.
    static const double mb_kappa = [] {
        const char * e = std::getenv("LLAMA_SPEC_MB_KAPPA");
        const double v = e && *e ? std::atof(e) : 1.0;
        return (v >= 1.0 && std::isfinite(v)) ? v : 1.0;
    }();
    static const double mb_alpha = [] {
        const char * e = std::getenv("LLAMA_SPEC_MB_ALPHA");
        const double v = e && *e ? std::atof(e) : 1.0;
        return (v >= 0.0 && v <= 1.0 && std::isfinite(v)) ? v : 1.0;
    }();
    if (beat && !ends(d) && !ends(res.replacement) && p_d > 0.0 && mb_kappa * p_d >= res.p_replacement &&
            (mb_alpha >= 1.0 || uniform(rng) < mb_alpha)) {
        res.id = d;
        res.accepted = true;
        res.rescued = true;
        stats.n_lossy++;
    } else {
        stats.n_rej++;
    }
    return res;
}

common_sampler_pq_result common_sampler_verify_pq(const llama_token_data_array & p, const std::vector<llama_token_data> & q,
        llama_token d, llama_token x, std::mt19937 & rng, bool beat, common_sampler_pq_stats & stats,
        const llama_vocab * vocab, const std::function<bool(llama_token)> & is_stop, const common_sampler_mb_params & mb) {
    static const bool cache_q = [] {
        const char * e = std::getenv("LLAMA_SPEC_PQ_CACHE");
        return !e || std::atoi(e) != 0;
    }();
    // Tiny supports cost less to scan again than to materialize a probability cache.
    if (beat && mb.weighted()) {
        return p.size <= 4 || !cache_q ?
            common_sampler_verify_pq_impl<false, true, true>(p, q, d, x, rng, stats, vocab, is_stop, mb) :
            common_sampler_verify_pq_impl<true,  true, true>(p, q, d, x, rng, stats, vocab, is_stop, mb);
    }
    if (p.size <= 4 || !cache_q) {
        return beat ? common_sampler_verify_pq_impl<false, true, false>(p, q, d, x, rng, stats, vocab, is_stop, mb) :
                      common_sampler_verify_pq_impl<false, false, false>(p, q, d, x, rng, stats, vocab, is_stop, mb);
    }
    return beat ? common_sampler_verify_pq_impl<true, true, false>(p, q, d, x, rng, stats, vocab, is_stop, mb) :
                  common_sampler_verify_pq_impl<true, false, false>(p, q, d, x, rng, stats, vocab, is_stop, mb);
}

common_sampler_pq_result common_sampler_verify_pq_multi(const llama_token_data_array & p,
        const std::vector<std::vector<llama_token_data>> & qs, const std::vector<llama_token> & drafts,
        llama_token target, std::mt19937 & rng, common_sampler_pq_stats & stats) {
    GGML_ASSERT(qs.size() == drafts.size());
    if (qs.empty() || p.size == 0) {
        return { target, target, (double) prob_of(p.data, p.size, target), false, false };
    }
    if (qs.size() == 1) {
        return common_sampler_verify_pq(p, qs[0], drafts[0], target, rng, false, stats);
    }
    std::vector<double> r(p.size, 0.0);
    double z0 = 0.0;
    for (size_t k = 0; k < p.size; ++k) {
        const double v = std::max(0.0, (double) p.data[k].p);
        r[k] = v;
        z0 += v;
    }
    if (!(z0 > 0.0)) {
        return { target, target, 0.0, false, false };
    }
    const double inv_z0 = 1.0 / z0;
    for (size_t k = 0; k < p.size; ++k) {
        r[k] *= inv_z0;
    }
    auto q_lookup = [](const std::vector<llama_token_data> & q, llama_token id) -> double {
        for (const auto & e : q) {
            if (e.id == id) {
                return std::max(0.0, (double) e.p);
            }
        }
        return 0.0;
    };
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    stats.n_pos++;
    const size_t M = qs.size();
    for (size_t m = 0; m < M; ++m) {
        const auto & qm = qs[m];
        const llama_token dm = drafts[m];
        const double q_d = q_lookup(qm, dm);
        double r_d = 0.0;
        for (size_t k = 0; k < p.size; ++k) {
            if (p.data[k].id == dm) {
                r_d = r[k];
                break;
            }
        }
        if (m == 0) {
            stats.sum_p_d += r_d;
        }
        if (q_d > 0.0 && r_d > 0.0) {
            const double u = uniform(rng);
            if (r_d >= q_d || u * q_d < r_d) {
                if (m == 0) {
                    stats.n_match++;
                } else {
                    stats.n_extra++;
                }
                return { dm, dm, (double) prob_of(p.data, p.size, dm), true, false };
            }
        }
        double Z = 0.0;
        for (size_t k = 0; k < p.size; ++k) {
            const double v = std::max(0.0, r[k] - q_lookup(qm, p.data[k].id));
            r[k] = v;
            Z += v;
        }
        if (!(Z > 1e-15)) {
            stats.n_extra++;
            return { dm, dm, (double) prob_of(p.data, p.size, dm), true, false };
        }
        const double inv_Z = 1.0 / Z;
        for (size_t k = 0; k < p.size; ++k) {
            r[k] *= inv_Z;
        }
    }
    const double u = uniform(rng);
    double run = 0.0;
    llama_token y = target;
    double p_y = prob_of(p.data, p.size, target);
    for (size_t k = 0; k < p.size; ++k) {
        if (r[k] <= 0.0) {
            continue;
        }
        y = p.data[k].id;
        p_y = p.data[k].p;
        run += r[k];
        if (run > u) {
            break;
        }
    }
    stats.n_rej++;
    return { y, y, p_y, false, false };
}

static common_sampler_mb_params common_sampler_mb_params_from(const common_params_sampling & params) {
    common_sampler_mb_params mb;
    mb.kappa      = params.spec_mb_kappa;
    mb.alpha      = params.spec_mb_alpha;
    mb.pos_weight = params.spec_mb_pos_weight;
    mb.no_consec  = params.spec_mb_no_consec;
    return mb;
}

// Mode bias at one draft position: true = the draft may be rescued, with the settings in mb. One place for the chain and
// for trees that follow the chain's rule.
static bool common_sampler_mb_at(struct common_sampler * gsmpl, const common_sampler_mb_params & mb_base, bool grammar_on,
        size_t pos, size_t n_draft, bool prev_rescued, common_sampler_mb_params & mb) {
    // no mode bias where a grammar applies, for drafted and grammar-forced tokens alike: it shifts the choice among valid values
    const bool lossy = gsmpl->params.spec_lossy && !grammar_on;
    // --spec-mb-no-consec: exact verification right after a rescue (unset: the result is lossy)
    const bool no_consec_skip = lossy && mb_base.no_consec && prev_rescued;
    if (no_consec_skip) {
        gsmpl->pq_stats.n_mb_no_consec++;
    }
    const bool beat = lossy && !no_consec_skip;
    mb = mb_base;
    if (beat && mb.kappa > 1.0 && mb.pos_weight) {
        mb.kappa = common_sampler_mb_effective_kappa(mb_base, pos, n_draft);
    }
    return beat;
}

llama_token common_sampler_sample_verify_col(struct common_sampler * gsmpl, struct llama_context * ctx, int idx,
        const std::vector<llama_token_data> * q, llama_token d, const std::function<bool(llama_token)> & is_stop,
        const llama_token_data_array ** p_out,
        const std::vector<llama_token> * alt_children,
        int mb_strict,
        common_sampler_mb_walk * chain_mb) {
    GGML_ASSERT(chain_mb == nullptr || mb_strict == 0);
    const bool pq_ok = common_sampler_pq_supported(gsmpl);
    const bool have_q = q != nullptr && !q->empty() && d != LLAMA_TOKEN_NULL && pq_ok;
    const bool grammar_on = grammar_should_apply(gsmpl);
    const bool grammar_pq = have_q && !common_sampler_id_match_only(gsmpl) && common_sampler_grammar_row(gsmpl, ctx, idx); // [GRAMPQ]
    const llama_token x = grammar_pq ? common_sampler_sample_grammar_draw(gsmpl, ctx, idx, /*masked=*/false)
                                     : common_sampler_sample(gsmpl, ctx, idx, false);
    const auto & p = gsmpl->cur_p;
    const bool have_p = p.size > 0 && p.selected >= 0 && (!gsmpl->sampled_backend || gsmpl->sampled_backend_has_probs);
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    llama_token y = x;
    // By default (mb_strict == 0) the tree column always takes the exact p/q rule (beat=false), even when the chain
    // path runs mode-biased accept. Opt-in LLAMA_SPEC_XTREE_MB_STRICT=1/2 enables strict mode-biased rescue
    // (kappa=1.0: p_child >= p_replacement, never rescuing EOG/stop; slightly different sampling distribution).
    // Never where a grammar applies.
    const bool do_mb = mb_strict >= 1 && !grammar_on;
    if (chain_mb != nullptr && chain_mb->pos == 0) {
        gsmpl->first_rescue = -1; // a new round
    }
    bool rescued = false;
    if (grammar_pq) {
        y = common_sampler_verify_pq_grammar(gsmpl, ctx, idx, *q, &d, 1, x, vocab).id;
    } else if (have_q && have_p && chain_mb != nullptr) {
        common_sampler_mb_params mb;
        const bool beat = common_sampler_mb_at(gsmpl, common_sampler_mb_params_from(gsmpl->params), grammar_on,
                chain_mb->pos, chain_mb->n_draft, chain_mb->rescued, mb);
        const auto res = common_sampler_verify_pq(p, *q, d, x, gsmpl->pq_rng, beat, gsmpl->pq_stats, vocab, is_stop, mb);
        y       = res.id;
        rescued = res.rescued;
        if (rescued && gsmpl->first_rescue < 0) {
            gsmpl->first_rescue = (int32_t) chain_mb->pos;
        }
    } else if (have_q && have_p) {
        y = common_sampler_verify_pq(p, *q, d, x, gsmpl->pq_rng, do_mb, gsmpl->pq_stats, vocab, is_stop).id;
    }
    if (do_mb && mb_strict == 1 && y != d && alt_children != nullptr && !alt_children->empty() && have_p && pq_ok) {
        const auto ends = [&](llama_token id) {
            return (vocab && llama_vocab_is_eog(vocab, id)) || (is_stop && is_stop(id));
        };
        bool already_child = false;
        for (const llama_token c : *alt_children) {
            if (c == y) {
                already_child = true;
                break;
            }
        }
        if (!already_child && !ends(y)) {
            const double p_y = prob_of(p.data, p.size, y);
            llama_token best_c = LLAMA_TOKEN_NULL;
            double best_p = 0.0;
            for (const llama_token c : *alt_children) {
                if (c == LLAMA_TOKEN_NULL || ends(c)) {
                    continue;
                }
                const double p_c = prob_of(p.data, p.size, c);
                if (p_c > 0.0 && p_c >= p_y && p_c > best_p) {
                    best_p = p_c;
                    best_c = c;
                }
            }
            if (best_c != LLAMA_TOKEN_NULL) {
                y = best_c;
                gsmpl->pq_stats.n_lossy++;
            }
        }
    }
    if (chain_mb != nullptr) {
        chain_mb->rescued = rescued;
    }
    if (p_out) {
        *p_out = have_p ? &p : nullptr;
    }
    common_sampler_accept(gsmpl, y, true);
    return y;
}

llama_token common_sampler_sample_verify_col_multi(struct common_sampler * gsmpl, struct llama_context * ctx, int idx,
        const std::vector<std::vector<llama_token_data>> * qs, const std::vector<llama_token> * drafts,
        const std::function<bool(llama_token)> & is_stop,
        const llama_token_data_array ** p_out,
        const std::vector<llama_token> * alt_children,
        int mb_strict) {
    if (qs == nullptr || drafts == nullptr || qs->empty() || qs->size() != drafts->size()) {
        return common_sampler_sample_verify_col(gsmpl, ctx, idx, nullptr, LLAMA_TOKEN_NULL, is_stop, p_out, alt_children, mb_strict);
    }
    if (qs->size() == 1) {
        return common_sampler_sample_verify_col(gsmpl, ctx, idx, &(*qs)[0], (*drafts)[0], is_stop, p_out, alt_children, mb_strict);
    }
    const bool grammar_on = grammar_should_apply(gsmpl);
    const llama_token x = common_sampler_sample(gsmpl, ctx, idx, false);
    const auto & p = gsmpl->cur_p;
    const bool have_p = p.size > 0 && p.selected >= 0 && (!gsmpl->sampled_backend || gsmpl->sampled_backend_has_probs);
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    llama_token y = x;
    bool accepted_drawn = false;
    if (!grammar_on && have_p && common_sampler_pq_supported(gsmpl)) {
        const auto res = common_sampler_verify_pq_multi(p, *qs, *drafts, x, gsmpl->pq_rng, gsmpl->pq_stats);
        y = res.id;
        accepted_drawn = res.accepted;
    }
    if (!grammar_on && mb_strict >= 1 && !accepted_drawn && have_p && common_sampler_pq_supported(gsmpl)) {
        const std::vector<llama_token> * cand_list = (mb_strict == 1 && alt_children != nullptr && !alt_children->empty())
                ? alt_children : drafts;
        const auto ends = [&](llama_token id) {
            return (vocab && llama_vocab_is_eog(vocab, id)) || (is_stop && is_stop(id));
        };
        bool already_child = false;
        for (const llama_token c : *cand_list) {
            if (c == y) {
                already_child = true;
                break;
            }
        }
        if (!already_child && !ends(y)) {
            const double p_y = prob_of(p.data, p.size, y);
            llama_token best_c = LLAMA_TOKEN_NULL;
            double best_p = 0.0;
            for (const llama_token c : *cand_list) {
                if (c == LLAMA_TOKEN_NULL || ends(c)) {
                    continue;
                }
                const double p_c = prob_of(p.data, p.size, c);
                if (p_c > 0.0 && p_c >= p_y && p_c > best_p) {
                    best_p = p_c;
                    best_c = c;
                }
            }
            if (best_c != LLAMA_TOKEN_NULL) {
                y = best_c;
                gsmpl->pq_stats.n_lossy++;
            }
        }
    }
    if (p_out) {
        *p_out = have_p ? &p : nullptr;
    }
    common_sampler_accept(gsmpl, y, true);
    return y;
}

std::vector<llama_token> common_sampler_sample_and_accept_n_pq(struct common_sampler * gsmpl, struct llama_context * ctx,
        const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q,
        bool grammar_first, bool replay, int32_t seq, int64_t generated,
        const std::function<bool(llama_token, const llama_tokens &)> & is_stop) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    if (!common_sampler_pq_supported(gsmpl)) {
        return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first, is_stop);
    }
    struct blf_sync_hold_guard {
        llama_context * ctx;
        bool            owns_hold;
        explicit blf_sync_hold_guard(llama_context * c)
            : ctx(c), owns_hold(c != nullptr && common_sampler_gpu_logit_filter_enabled() && !llama_synchronize_is_held(c)) {
            if (owns_hold) {
                llama_synchronize_hold(ctx, true);
            }
        }
        ~blf_sync_hold_guard() {
            if (owns_hold) {
                llama_synchronize_hold(ctx, false);
            }
        }
    } sync_hold(ctx);
    GGML_ASSERT((!replay || !gsmpl->params.spec_lossy) && "beat replay must restore the saved post-verification sampler");
    std::vector<llama_token> result;
    result.reserve(idxs.size());
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const common_sampler_mb_params mb_base = common_sampler_mb_params_from(gsmpl->params);

    // top-1 probability of the distribution just sampled from (cur_p holds p over the surviving candidates)
    gsmpl->top1_trace.clear();
    gsmpl->pq_trace.clear();
    gsmpl->first_rescue = -1;
    static const bool pq_trace_on = [] { const char * e = std::getenv("LLAMA_SPEC_TOKLOG"); return e && *e; }();
    auto trace_top1 = [&]() {
        float top = -1.0f;
        if (!gsmpl->sampled_backend || gsmpl->sampled_backend_has_probs) {
            for (size_t k = 0; k < gsmpl->cur_p.size; ++k) {
                top = std::max(top, gsmpl->cur_p.data[k].p);
            }
        }
        gsmpl->top1_trace.push_back(top);
    };
    GGML_UNUSED_VARS(seq, generated);
    size_t i = 0;
    bool prev_rescued = false;
    for (; i < draft.size(); ++i) {
        // x ~ p, the target chain's own draw; it also leaves cur_p holding p over the surviving candidates
        // (with grammar_pq: over the chain's candidates before the grammar check)
        const bool have_q = i < draft_q.size() && !draft_q[i].empty();
        const bool grammar_on = grammar_should_apply(gsmpl);
        const bool grammar_pq = have_q && !grammar_first && !(replay && i + 1 == draft.size()) && common_sampler_grammar_row(gsmpl, ctx, idxs[i]); // [GRAMPQ]
        const llama_token x = grammar_pq ? common_sampler_sample_grammar_draw(gsmpl, ctx, idxs[i], /*masked=*/false)
                                         : common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        trace_top1();
        if (replay && i + 1 == draft.size()) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }
        const auto & p = gsmpl->cur_p;
        const bool have_p = p.size > 0 && p.selected >= 0 &&
                (!gsmpl->sampled_backend || gsmpl->sampled_backend_has_probs);
        const auto ends = [&](llama_token id) { return is_stop && is_stop(id, result); };
        common_sampler_pq_result res{x};
        if (have_q && have_p) {
            common_sampler_mb_params mb_i;
            const bool beat_i = common_sampler_mb_at(gsmpl, mb_base, grammar_on, i, draft.size(), prev_rescued, mb_i);
            // Explicit quality-only opt-in. Never draw RNG values or alter sampler state.
            // Compare local sampled-token laws, not unchanged model logits; mb-MTP acts after logits.
            static const int audit_limit = []() {
                const char * e = std::getenv("LLAMA_SPEC_MB_KL");
                return e ? std::max(0, std::min(512, std::atoi(e))) : 0;
            }();
            if (beat_i && gsmpl->pq_stats.n_pos < (size_t) audit_limit) {
                const auto stop = [&](llama_token id) { return llama_vocab_is_eog(vocab, id) || ends(id); };
                const auto law = common_sampler_pq_mode_distribution(p, draft_q[i], stop, mb_i);
                double forward = 0.0, reverse = 0.0, mass = 0.0;
                for (size_t k = 0; k < p.size; ++k) {
                    const double pk = p.data[k].p, sk = std::max(0.0, law[k]);
                    mass += sk;
                    if (pk > 0.0) { forward += sk > 0.0 ? pk * std::log(pk/sk) : INFINITY; }
                    if (sk > 0.0) { reverse += pk > 0.0 ? sk * std::log(sk/pk) : INFINITY; }
                }
                if (mb_i.weighted()) {
                    LOG_INF("mb-mtp local-law: seq=%d generated=%lld draft_pos=%zu kappa=%.4g alpha=%.4g p_to_mb=%.12g mb_to_p=%.12g mass=%.12g\n",
                            seq, (long long) generated, i, mb_i.kappa, mb_i.alpha, forward, reverse, mass);
                } else {
                    LOG_INF("mb-mtp local-law: seq=%d generated=%lld draft_pos=%zu p_to_mb=%.12g mb_to_p=%.12g mass=%.12g\n",
                            seq, (long long) generated, i, forward, reverse, mass);
                }
            }
            const double pd0 = gsmpl->pq_stats.sum_p_d, sm0 = gsmpl->pq_stats.sum_min;
            if (grammar_pq) {
                const auto r = common_sampler_verify_pq_grammar(gsmpl, ctx, idxs[i], draft_q[i], &draft[i], 1, x, vocab);
                res.id       = r.id;
                res.accepted = r.accepted_idx == 0;
            } else {
                res = common_sampler_verify_pq(p, draft_q[i], draft[i], x, gsmpl->pq_rng, beat_i, gsmpl->pq_stats, vocab, ends, mb_i);
            }
            if (gsmpl->rbudget && !gsmpl->grmr && common_sampler_q4s_dq_enabled()) {
                gsmpl->pq_stats.n_rbudget_pos++;
            }
            prev_rescued = res.rescued;
            if (pq_trace_on) {
                gsmpl->pq_trace.push_back((float) (gsmpl->pq_stats.sum_p_d - pd0));
                gsmpl->pq_trace.push_back((float) (gsmpl->pq_stats.sum_min - sm0));
            }
            if (res.rescued && gsmpl->first_rescue < 0) {
                gsmpl->first_rescue = (int32_t) i;
            }
        } else {
            // id-match for this and the remaining positions
            res.accepted = x == draft[i];
            prev_rescued = false;
            if (pq_trace_on) {
                gsmpl->pq_trace.push_back(-1.0f);
                gsmpl->pq_trace.push_back(-1.0f);
            }
        }
        const bool stopped = llama_vocab_is_eog(vocab, res.id) || ends(res.id);
        common_sampler_accept(gsmpl, res.id, true);
        result.push_back(res.id);
        if (!res.accepted || stopped) {
            break;
        }
    }
    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        trace_top1();
        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);
    }
    return result;
}

common_sampler_dev_accept_result common_sampler_dev_accept_batch_pq(
        const std::vector<common_sampler_dev_accept_row> & rows,
        const llama_tokens & draft,
        const std::vector<std::vector<llama_token_data>> & draft_q,
        std::mt19937 & rng,
        bool spec_lossy,
        const common_sampler_mb_params & mb_base,
        common_sampler_pq_stats & stats,
        const llama_vocab * vocab,
        bool replay,
        bool record_pq_trace,
        const std::function<bool(llama_token, const llama_tokens &)> & is_stop) {
    GGML_ASSERT(rows.size() == draft.size() + 1 && "rows.size() must be draft.size() + 1");
    common_sampler_dev_accept_result out;
    out.tokens.reserve(rows.size());
    out.top1_trace.reserve(rows.size());
    if (record_pq_trace) {
        out.pq_trace.reserve(draft.size() * 2);
    }

    size_t i = 0;
    bool prev_rescued = false;
    for (; i < draft.size(); ++i) {
        const auto & row = rows[i];
        out.top1_trace.push_back(row.top1);
        if (replay && i + 1 == draft.size()) {
            out.tokens.push_back(draft[i]);
            continue;
        }
        const bool have_q = i < draft_q.size() && !draft_q[i].empty();
        const bool cpu_p  = row.cpu_p && row.p.size > 0 && row.p.selected >= 0;
        const auto ends = [&](llama_token id) { return is_stop && is_stop(id, out.tokens); };
        common_sampler_pq_result res{row.x};
        if (have_q && cpu_p) {
            const bool no_consec_skip = spec_lossy && mb_base.no_consec && prev_rescued;
            const bool beat_i = spec_lossy && !no_consec_skip;
            if (no_consec_skip) {
                stats.n_mb_no_consec++;
            }
            common_sampler_mb_params mb_i = mb_base;
            if (beat_i && mb_i.kappa > 1.0 && mb_i.pos_weight) {
                mb_i.kappa = common_sampler_mb_effective_kappa(mb_base, i, draft.size());
            }
            const double pd0 = stats.sum_p_d, sm0 = stats.sum_min;
            res = common_sampler_verify_pq(row.p, draft_q[i], draft[i], row.x, rng, beat_i, stats, vocab, ends, mb_i);
            prev_rescued = res.rescued;
            if (record_pq_trace) {
                out.pq_trace.push_back((float) (stats.sum_p_d - pd0));
                out.pq_trace.push_back((float) (stats.sum_min - sm0));
            }
            if (res.rescued && out.first_rescue < 0) {
                out.first_rescue = (int32_t) i;
            }
        } else {
            res.accepted = row.x == draft[i];
            prev_rescued = false;
            if (record_pq_trace) {
                out.pq_trace.push_back(-1.0f);
                out.pq_trace.push_back(-1.0f);
            }
        }
        const bool stopped = (vocab && llama_vocab_is_eog(vocab, res.id)) || ends(res.id);
        out.tokens.push_back(res.id);
        if (!res.accepted || stopped) {
            break;
        }
    }
    if (i == draft.size()) {
        out.top1_trace.push_back(rows[i].top1);
        out.tokens.push_back(rows[i].x);
    }
    return out;
}

std::vector<llama_token> common_sampler_sample_and_accept_dev_pq(struct common_sampler * gsmpl, struct llama_context * ctx,
        const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q,
        bool grammar_first, bool replay, int32_t seq, int64_t generated,
        const std::function<bool(llama_token, const llama_tokens &)> & is_stop) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    // Coalesce synchronization to a single fence before the row loop so per-row backend reads
    // (llama_get_sampled_*_ith / llama_get_logits_ith) never issue redundant sched syncs.
    struct sync_hold_guard {
        llama_context * ctx;
        bool            owns_hold;
        explicit sync_hold_guard(llama_context * c)
            : ctx(c), owns_hold(c != nullptr && !llama_synchronize_is_held(c)) {
            if (owns_hold) {
                llama_synchronize_hold(ctx, true);
            }
        }
        ~sync_hold_guard() {
            if (owns_hold) {
                llama_synchronize_hold(ctx, false);
            }
        }
    } hold(ctx);

    if (!common_sampler_pq_supported(gsmpl)) {
        return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first, is_stop);
    }
    return common_sampler_sample_and_accept_n_pq(gsmpl, ctx, idxs, draft, draft_q, grammar_first, replay, seq, generated, is_stop);
}

std::vector<llama_token> common_sampler_sample_and_accept_dev(struct common_sampler * gsmpl, struct llama_context * ctx,
        const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first,
        const std::function<bool(llama_token, const llama_tokens &)> & is_stop) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    struct sync_hold_guard {
        llama_context * ctx;
        bool            owns_hold;
        explicit sync_hold_guard(llama_context * c)
            : ctx(c), owns_hold(c != nullptr && !llama_synchronize_is_held(c)) {
            if (owns_hold) {
                llama_synchronize_hold(ctx, true);
            }
        }
        ~sync_hold_guard() {
            if (owns_hold) {
                llama_synchronize_hold(ctx, false);
            }
        }
    } hold(ctx);

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first, is_stop);
}

common_sampler_pq_multi_result common_sampler_verify_pq_multi(
        const llama_token_data_array & p,
        const std::vector<llama_token_data> & q_base,
        const llama_token * cands, size_t n_cands,
        llama_token target, std::mt19937 & rng, bool beat, common_sampler_pq_stats & stats,
        const llama_vocab * vocab, const std::function<bool(llama_token)> & is_stop,
        const common_sampler_mb_params & mb) {
    GGML_ASSERT(cands != nullptr && n_cands >= 1);
    if (n_cands == 1) {
        const auto r = common_sampler_verify_pq(p, q_base, cands[0], target, rng, beat, stats, vocab, is_stop, mb);
        return { r.id, r.accepted ? 0 : -1, r.rescued };
    }

    auto q_base_of = [&](llama_token id) -> double {
        double s = 0.0;
        for (const auto & c : q_base) {
            if (c.id == id && c.p > 0.0f) {
                s += (double) c.p;
            }
        }
        return s;
    };

    auto is_tried_before = [&](llama_token id, size_t j) -> bool {
        for (size_t r = 0; r < j; ++r) {
            if (cands[r] == id) {
                return true;
            }
        }
        return false;
    };

    auto q_rem_at = [&](size_t j) -> double {
        double s = 0.0;
        for (const auto & c : q_base) {
            if (c.p > 0.0f && !is_tried_before(c.id, j)) {
                s += (double) c.p;
            }
        }
        return s;
    };

    const size_t K = p.size;
    std::vector<double> cur_p(K, 0.0);
    std::vector<double> next_p(K, 0.0);
    std::vector<double> q_raw(K, 0.0);

    double p_sum = 0.0;
    for (size_t k = 0; k < K; ++k) {
        const double pk = p.data[k].p > 0.0f ? (double) p.data[k].p : 0.0;
        cur_p[k] = pk;
        p_sum += pk;
        q_raw[k] = q_base_of(p.data[k].id);
    }
    if (p_sum > 0.0) {
        for (size_t k = 0; k < K; ++k) {
            cur_p[k] /= p_sum;
        }
    }

    const double q_rem0 = q_rem_at(0);
    const llama_token d0 = cands[0];
    double p_d0 = 0.0;
    double p_d0_raw = 0.0;
    double sum_min = 0.0;
    for (size_t k = 0; k < K; ++k) {
        const double qk0 = q_rem0 > 0.0 ? (q_raw[k] / q_rem0) : 0.0;
        if (p.data[k].id == d0) {
            p_d0 = cur_p[k];
            p_d0_raw = p.data[k].p;
        }
        sum_min += std::min(cur_p[k], qk0);
    }
    const double q_d0 = q_rem0 > 0.0 ? (q_base_of(d0) / q_rem0) : 0.0;

    stats.n_pos++;
    if (beat && mb.weighted()) {
        stats.n_mb_weighted++;
    }
    stats.sum_p_d += p_d0;
    stats.sum_min += sum_min;

    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    // Step j = 0 (chain candidate c_0): exact coupled acceptance test matching common_sampler_verify_pq
    if (target == d0) {
        stats.n_match++;
        return { d0, 0, false };
    }
    if (p_d0 > 0.0 && q_d0 > 0.0 && p_d0 < 1.0) {
        const double a = std::min(1.0, p_d0 / q_d0);
        const double r = (a - p_d0) / (1.0 - p_d0);
        if (r > 0.0 && uniform(rng) < r) {
            stats.n_extra++;
            return { d0, 0, false };
        }
    }

    // Residual p^(1) = norm(max(0, p^(0) - q^(0)))
    double z = 0.0;
    for (size_t k = 0; k < K; ++k) {
        const double qk0 = q_rem0 > 0.0 ? (q_raw[k] / q_rem0) : 0.0;
        const double m = std::max(0.0, cur_p[k] - qk0);
        next_p[k] = m;
        z += m;
    }

    bool residual_ok = false;
    if (z > 0.0) {
        residual_ok = true;
        for (size_t k = 0; k < K; ++k) {
            cur_p[k] = next_p[k] / z;
        }

        // Steps j = 1 .. n_cands - 1 (leaf candidates drawn without replacement from q_base):
        // exact sequential rejection over renormalized q^(j) with residual p^(j+1) = norm(max(0, p^(j) - q^(j)))
        for (size_t j = 1; j < n_cands; ++j) {
            const double q_rem = q_rem_at(j);
            if (!(q_rem > 0.0)) {
                break;
            }
            const llama_token cj = cands[j];
            double p_j = 0.0;
            for (size_t k = 0; k < K; ++k) {
                if (p.data[k].id == cj) {
                    p_j = cur_p[k];
                    break;
                }
            }
            const double q_j = q_base_of(cj) / q_rem;
            const double alpha_j = (p_j > 0.0 && q_j > 0.0) ? std::min(1.0, p_j / q_j) : 0.0;
            if (alpha_j > 0.0 && (alpha_j >= 1.0 || uniform(rng) < alpha_j)) {
                stats.n_extra++;
                return { cj, (int32_t) j, false };
            }

            double z_next = 0.0;
            for (size_t k = 0; k < K; ++k) {
                const double q_kj = is_tried_before(p.data[k].id, j) ? 0.0 : (q_raw[k] / q_rem);
                const double m = std::max(0.0, cur_p[k] - q_kj);
                next_p[k] = m;
                z_next += m;
            }
            if (!(z_next > 0.0)) {
                // Keep valid p^(j) in cur_p for the final residual sample.
                break;
            }
            for (size_t k = 0; k < K; ++k) {
                cur_p[k] = next_p[k] / z_next;
            }
        }
    }

    // All candidates rejected: draw replacement Y from the final residual distribution cur_p
    llama_token repl = target;
    double p_repl = prob_of(p.data, K, target);
    if (residual_ok) {
        const double u = uniform(rng);
        double run = 0.0;
        for (size_t k = 0; k < K; ++k) {
            if (cur_p[k] <= 0.0) {
                continue;
            }
            repl   = p.data[k].id;
            p_repl = p.data[k].p;
            run   += cur_p[k];
            if (beat ? run > u : run >= u) {
                break;
            }
        }
    }

    const auto ends = [&](llama_token id) {
        return (vocab && llama_vocab_is_eog(vocab, id)) || (is_stop && is_stop(id));
    };

    // Chain-only mode-bias rescue (--spec-mb-mtp): leaves are never rescued; only c_0 may be rescued
    // against the final residual replacement when beat == true.
    if (beat) {
        const double q_repl0 = q_rem0 > 0.0 ? (q_base_of(repl) / q_rem0) : 0.0;
        const double mass_repl = std::max(0.0, p_repl - q_repl0);
        if (mb.weighted()) {
            const double w = common_sampler_mb_rescue_weight(p_d0_raw, q_d0, p_repl, mass_repl, mb);
            if (w > 0.0 && !ends(d0) && !ends(repl) && (w >= 1.0 || uniform(rng) < w)) {
                stats.n_lossy++;
                return { d0, 0, true };
            }
        } else {
            static const double mb_kappa = [] {
                const char * e = std::getenv("LLAMA_SPEC_MB_KAPPA");
                const double v = e && *e ? std::atof(e) : 1.0;
                return (v >= 1.0 && std::isfinite(v)) ? v : 1.0;
            }();
            static const double mb_alpha = [] {
                const char * e = std::getenv("LLAMA_SPEC_MB_ALPHA");
                const double v = e && *e ? std::atof(e) : 1.0;
                return (v >= 0.0 && v <= 1.0 && std::isfinite(v)) ? v : 1.0;
            }();
            if (!ends(d0) && !ends(repl) && p_d0_raw > 0.0 && mb_kappa * p_d0_raw >= p_repl &&
                    (mb_alpha >= 1.0 || uniform(rng) < mb_alpha)) {
                stats.n_lossy++;
                return { d0, 0, true };
            }
        }
    }

    stats.n_rej++;
    return { repl, -1, false };
}

common_sampler_tree_pq_result common_sampler_sample_and_accept_tree_pq(
        struct common_sampler * gsmpl, struct llama_context * ctx,
        int32_t b0, const llama_tokens & draft,
        const std::vector<std::vector<llama_token_data>> & draft_q,
        const common_q4s_tree_plan & plan,
        bool grammar_first, int32_t seq, int64_t generated,
        const std::function<bool(llama_token, const llama_tokens &)> & is_stop) {
    GGML_ASSERT(gsmpl != nullptr && ctx != nullptr && b0 >= 0);
    GGML_ASSERT(plan.tree.size() >= draft.size() + 1);
    GGML_UNUSED_VARS(seq, generated);

    struct blf_sync_hold_guard {
        llama_context * ctx;
        bool            owns_hold;
        explicit blf_sync_hold_guard(llama_context * c)
            : ctx(c), owns_hold(c != nullptr && common_sampler_gpu_logit_filter_enabled() && !llama_synchronize_is_held(c)) {
            if (owns_hold) {
                llama_synchronize_hold(ctx, true);
            }
        }
        ~blf_sync_hold_guard() {
            if (owns_hold) {
                llama_synchronize_hold(ctx, false);
            }
        }
    } sync_hold(ctx);

    common_sampler_tree_pq_result out;
    out.tokens.reserve(draft.size() + 1);
    out.keep_cols.reserve(draft.size() + 1);
    out.keep_cols.push_back(0); // anchor col 0 is always committed

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const common_sampler_mb_params mb_base = common_sampler_mb_params_from(gsmpl->params);

    gsmpl->top1_trace.clear();
    gsmpl->pq_trace.clear();
    gsmpl->first_rescue = -1;
    static const bool pq_trace_on = [] { const char * e = std::getenv("LLAMA_SPEC_TOKLOG"); return e && *e; }();
    auto trace_top1 = [&](int32_t row_idx) {
        GGML_UNUSED(row_idx);
        float top = -1.0f;
        if (!gsmpl->sampled_backend || gsmpl->sampled_backend_has_probs) {
            for (size_t k = 0; k < gsmpl->cur_p.size; ++k) {
                top = std::max(top, gsmpl->cur_p.data[k].p);
            }
        }
        gsmpl->top1_trace.push_back(top);
    };

    const bool pq_ok = common_sampler_pq_supported(gsmpl);
    bool prev_rescued = false;
    size_t i = 0;
    for (; i < draft.size(); ++i) {
        const int32_t row_idx = b0 + (int32_t) i;
        const bool have_q = pq_ok && i < draft_q.size() && !draft_q[i].empty();
        const bool grammar_on = grammar_should_apply(gsmpl);
        const bool grammar_pq = have_q && !grammar_first && common_sampler_grammar_row(gsmpl, ctx, row_idx); // [GRAMPQ]
        const llama_token x = grammar_pq ? common_sampler_sample_grammar_draw(gsmpl, ctx, row_idx, /*masked=*/false)
                                         : common_sampler_sample(gsmpl, ctx, row_idx, grammar_first);
        trace_top1(row_idx);

        // Build candidate list for depth i: cands[0] = chain token, cands[1..] = leaves at depth i
        llama_token cands[4];
        size_t n_cands = 1;
        cands[0] = draft[i];
        if (i < plan.depth_leaves.size()) {
            for (const auto & lf : plan.depth_leaves[i]) {
                if (n_cands < 4) {
                    cands[n_cands++] = lf.tok;
                }
            }
        }

        const auto & p = gsmpl->cur_p;
        const bool have_p = p.size > 0 && p.selected >= 0 &&
                (!gsmpl->sampled_backend || gsmpl->sampled_backend_has_probs);
        const auto ends = [&](llama_token id) { return is_stop && is_stop(id, out.tokens); };

        common_sampler_pq_multi_result mres { x, -1, false };
        if (have_q && have_p) {
            const bool lossy = gsmpl->params.spec_lossy && !grammar_on; // as in the chain path
            const bool no_consec_skip = lossy && mb_base.no_consec && prev_rescued;
            const bool beat_i = lossy && !no_consec_skip;
            if (no_consec_skip) {
                gsmpl->pq_stats.n_mb_no_consec++;
            }
            common_sampler_mb_params mb_i = mb_base;
            if (beat_i && mb_i.kappa > 1.0 && mb_i.pos_weight) {
                mb_i.kappa = common_sampler_mb_effective_kappa(mb_base, i, draft.size());
            }
            const double pd0 = gsmpl->pq_stats.sum_p_d, sm0 = gsmpl->pq_stats.sum_min;
            mres = grammar_pq ?
                common_sampler_verify_pq_grammar(gsmpl, ctx, row_idx, draft_q[i], cands, n_cands, x, vocab) :
                common_sampler_verify_pq_multi(p, draft_q[i], cands, n_cands, x, gsmpl->pq_rng,
                    beat_i, gsmpl->pq_stats, vocab, ends, mb_i);
            prev_rescued = mres.rescued;
            if (pq_trace_on) {
                gsmpl->pq_trace.push_back((float) (gsmpl->pq_stats.sum_p_d - pd0));
                gsmpl->pq_trace.push_back((float) (gsmpl->pq_stats.sum_min - sm0));
            }
            if (mres.rescued && gsmpl->first_rescue < 0) {
                gsmpl->first_rescue = (int32_t) i;
            }
        } else {
            // Exact id-match fallback across chain and leaves
            for (size_t j = 0; j < n_cands; ++j) {
                if (x == cands[j]) {
                    mres.accepted_idx = (int32_t) j;
                    break;
                }
            }
            prev_rescued = false;
            if (pq_trace_on) {
                gsmpl->pq_trace.push_back(-1.0f);
                gsmpl->pq_trace.push_back(-1.0f);
            }
        }

        const bool stopped = llama_vocab_is_eog(vocab, mres.id) || ends(mres.id);
        common_sampler_accept(gsmpl, mres.id, true);
        out.tokens.push_back(mres.id);

        if (mres.accepted_idx < 0) {
            break;
        }
        if (mres.accepted_idx == 0) {
            if (stopped) {
                break;
            }
            out.keep_cols.push_back((int32_t) (i + 1));
            continue;
        }

        // Leaf accepted at depth i (j = mres.accepted_idx - 1)
        const auto & lf = plan.depth_leaves[i][(size_t) (mres.accepted_idx - 1)];
        out.leaf_won   = true;
        out.leaf_depth = (int32_t) i;
        out.leaf_tok   = lf.tok;
        if (stopped) {
            break;
        }
        out.leaf_committed = true;
        out.leaf_col       = lf.col;
        out.keep_cols.push_back(lf.col);

        // Leaf has no children: sample bonus token directly from the leaf's target row
        const int32_t bonus_idx = b0 + lf.col;
        const llama_token bonus = common_sampler_sample(gsmpl, ctx, bonus_idx, grammar_first);
        trace_top1(bonus_idx);
        common_sampler_accept(gsmpl, bonus, true);
        out.tokens.push_back(bonus);
        break;
    }

    if (i == draft.size()) {
        const int32_t bonus_idx = b0 + (int32_t) draft.size();
        const llama_token bonus = common_sampler_sample(gsmpl, ctx, bonus_idx, grammar_first);
        trace_top1(bonus_idx);
        common_sampler_accept(gsmpl, bonus, true);
        out.tokens.push_back(bonus);
    }

    GGML_ASSERT(out.keep_cols.size() == out.tokens.size());
    return out;
}

const std::vector<float> & common_sampler_get_top1_trace(const struct common_sampler * gsmpl) {
    return gsmpl->top1_trace;
}

const std::vector<float> & common_sampler_get_pq_trace(const struct common_sampler * gsmpl) {
    return gsmpl->pq_trace;
}

int32_t common_sampler_get_first_rescue(const struct common_sampler * gsmpl) {
    return gsmpl ? gsmpl->first_rescue : -1;
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// fork NOCUTOFF: answer reserve

int32_t common_answer_reserve(int32_t limit, int32_t reserve) {
    if (limit <= 0 || reserve == 0) {
        return 0;
    }
    if (reserve < 0) {
        reserve = std::min(std::max(limit / 4, std::min(512, limit / 2)), 2048); // auto: 1/4 of the limit, capped at 2048
    }
    return std::min(reserve, limit);
}

llama_sampler * common_reasoning_tracker_init(const struct llama_model * model, const common_params_sampling & params, bool force) {
    // [LOOPCD] LLAMA_INK_LOOPCD_NON_THINK=1 with a nonzero LLAMA_INK_LOOPCD_W needs the think tracker even without a reserve
    const char * non_think_env = getenv("LLAMA_INK_LOOPCD_NON_THINK");
    const char * w_env         = getenv("LLAMA_INK_LOOPCD_W");
    const float  w_val         = (w_env && *w_env) ? (float) atof(w_env) : 0.0f;
    const bool need_for_loopcd = non_think_env && atoi(non_think_env) != 0 && std::isfinite(w_val) && w_val != 0.0f;
    if ((!force && params.reasoning_answer_reserve == 0 && !need_for_loopcd) || params.reasoning_budget_start.empty() ||
            params.reasoning_budget_end.empty() || params.reasoning_budget_forced.empty()) {
        return nullptr;
    }
    if (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control) {
        return nullptr; // common_sampler_init builds the chain's own budget sampler; closing forces that one
    }
    // no vocab: the tracker never runs out of budget on its own, so it never waits for UTF-8 completion
    llama_sampler * tracker = common_reasoning_budget_init(nullptr, {params.reasoning_budget_start},
            params.reasoning_budget_end, params.reasoning_budget_forced, INT_MAX);
    for (const llama_token token : common_sampler_prefill_tokens(model ? llama_model_get_vocab(model) : nullptr, params)) {
        llama_sampler_accept(tracker, token);
    }
    return tracker;
}

bool common_sampler_reasoning_close(struct common_sampler * gsmpl, llama_sampler ** tracker) {
    if (!gsmpl) {
        return false;
    }
    if (gsmpl->rbudget) {
        return common_reasoning_budget_force(gsmpl->rbudget);
    }
    if (!tracker || !*tracker || !common_reasoning_budget_force(*tracker)) {
        return false;
    }
    // the tracker has seen exactly the tokens this chain accepted, so it can take the budget sampler's place
    gsmpl->rbudget = *tracker;
    *tracker = nullptr;
    gsmpl->params.backend_sampling = false;
    // a chain that was offloaded to a backend skips its offloaded samplers on the CPU forever: continue on a CPU
    // copy (same sampler states). The caller has already dropped the backend sampler, so the old chain is unused
    llama_sampler * chain = llama_sampler_clone(gsmpl->chain);
    llama_sampler_chain_set_ids_only(chain, false);
    llama_sampler_free(gsmpl->chain);
    gsmpl->chain = chain;
    return true;
}

bool common_sampler_reasoning_in_think(const struct common_sampler * gsmpl, const llama_sampler * tracker) {
    if (!gsmpl) {
        return false;
    }
    const llama_sampler * think = gsmpl->rbudget ? gsmpl->rbudget : tracker;
    return think && common_reasoning_budget_get_state(think) == REASONING_BUDGET_COUNTING;
}

bool common_sampler_reasoning_block_reopen(struct common_sampler * gsmpl) {
    return gsmpl && common_reasoning_budget_block_reopen(gsmpl->rbudget);
}

bool common_sampler_is_thinking(const struct common_sampler * gsmpl, const struct llama_sampler * tracker) {
    const llama_sampler * think = (gsmpl && gsmpl->rbudget) ? gsmpl->rbudget : tracker;
    if (!think) {
        return false;
    }
    const auto st = common_reasoning_budget_get_state(think);
    return st == REASONING_BUDGET_COUNTING || st == REASONING_BUDGET_FORCING || st == REASONING_BUDGET_WAITING_UTF8;
}

llama_token common_sampler_reasoning_rescue_eog(struct common_sampler * gsmpl, llama_sampler ** tracker) {
    if (!gsmpl || gsmpl->params.reasoning_budget_forced.empty()) {
        return LLAMA_TOKEN_NULL;
    }
    const llama_sampler * think = gsmpl->rbudget ? gsmpl->rbudget : (tracker ? *tracker : nullptr);
    if (common_reasoning_budget_get_state(think) != REASONING_BUDGET_COUNTING ||
            !common_sampler_reasoning_close(gsmpl, tracker)) {
        return LLAMA_TOKEN_NULL;
    }
    // the chain already took the end-of-generation token; it now takes the first forced token in its place
    const llama_token first = gsmpl->params.reasoning_budget_forced.front();
    common_sampler_accept(gsmpl, first, true);
    return first;
}

// Served-distribution calibration gate (PIT): the distribution the request's sampler draws from at one position.
// Replays the chain on a full-vocabulary logits row up to, but not including, the final dist sampler, then takes the
// softmax of the surviving candidates' logits (what dist does). Only chains whose samplers are stateless and
// deterministic are replayed: logit-bias, top-k, top-p, min-p, typical, top-n-sigma, temp, temp-ext (and disabled "?x"
// samplers). Penalties, DRY, XTC, mirostat, adaptive-p, grammar and a greedy tail return false with a reason.
static bool common_pit_chain_name_ok(const char * name) {
    if (name == nullptr) {
        return false;
    }
    if (name[0] == '+' || name[0] == '-') { // backend support marker added by the sampler graph
        ++name;
    }
    if (name[0] == '?') {
        return true;
    }
    static const char * ok[] = { "logit-bias", "top-k", "top-p", "min-p", "typical", "top-n-sigma", "temp", "temp-ext" };
    for (const char * o : ok) {
        if (strcmp(name, o) == 0) {
            return true;
        }
    }
    return false;
}

bool common_sampler_pit_chain_supported(const struct llama_sampler * chain, std::string * why) {
    auto fail = [&](const std::string & m) {
        if (why) { *why = m; }
        return false;
    };
    const int32_t n = chain ? llama_sampler_chain_n(chain) : 0;
    if (n < 1) {
        return fail("empty sampler chain");
    }
    for (int32_t i = 0; i + 1 < n; ++i) {
        const char * name = llama_sampler_name(llama_sampler_chain_get(const_cast<llama_sampler *>(chain), i));
        if (!common_pit_chain_name_ok(name)) {
            return fail(std::string("sampler '") + (name ? name : "?") + "' is stateful or random; the PIT gate needs a stateless chain");
        }
    }
    const char * last = llama_sampler_name(llama_sampler_chain_get(const_cast<llama_sampler *>(chain), n - 1));
    if (last == nullptr || (strcmp(last, "dist") != 0 && strcmp(last, "+dist") != 0 && strcmp(last, "-dist") != 0)) {
        return fail(std::string("chain ends in '") + (last ? last : "?") + "', not a distribution draw (greedy and mirostat have no distribution to test)");
    }
    return true;
}

// runs chain[start .. n-2] on `cur` and turns the survivors into (ids, weights); weights are exp(logit - max). Tokens more than 60
// nats below the best keep a floor weight of 1e-27 (support kept, total mass about 1e-22) so a full row costs one exp per likely token only.
static bool common_pit_finish(struct llama_sampler * chain, int32_t start, std::vector<llama_token_data> & cur,
        std::vector<llama_token> & ids, std::vector<double> & weights, std::string * why) {
    ids.clear();
    weights.clear();
    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    const int32_t n = llama_sampler_chain_n(chain);
    for (int32_t i = start; i + 1 < n; ++i) {
        llama_sampler_apply(llama_sampler_chain_get(chain, i), &cur_p);
    }
    float max_l = -INFINITY;
    for (size_t i = 0; i < cur_p.size; ++i) {
        max_l = std::max(max_l, cur_p.data[i].logit);
    }
    if (!std::isfinite(max_l)) {
        if (why) { *why = "no candidate with a finite logit"; }
        return false;
    }
    for (size_t i = 0; i < cur_p.size; ++i) {
        const float l = cur_p.data[i].logit;
        if (l == -INFINITY) {
            continue;
        }
        const double d = (double) l - (double) max_l;
        ids.push_back(cur_p.data[i].id);
        weights.push_back(d > -60.0 ? std::exp(d) : 1e-27);
    }
    return true;
}

bool common_sampler_pit_chain_dist(struct llama_sampler * chain, const float * logits, int32_t n_vocab,
        std::vector<llama_token> & ids, std::vector<double> & weights, std::string * why,
        std::vector<llama_token_data> * scratch) {
    ids.clear();
    weights.clear();
    if (logits == nullptr || n_vocab <= 0) {
        if (why) { *why = "no logits row"; }
        return false;
    }
    if (!common_sampler_pit_chain_supported(chain, why)) {
        return false;
    }
    std::vector<llama_token_data> local;
    std::vector<llama_token_data> & cur = scratch ? *scratch : local;
    cur.resize((size_t) n_vocab);
    for (llama_token t = 0; t < n_vocab; ++t) {
        cur[(size_t) t] = llama_token_data{ t, logits[t], 0.0f };
    }
    return common_pit_finish(chain, 0, cur, ids, weights, why);
}

bool common_sampler_pit_supported(struct common_sampler * gsmpl, std::string * why) {
    if (gsmpl->grmr || gsmpl->rbudget) {
        if (why) { *why = "grammar or reasoning budget active"; }
        return false;
    }
    if (common_sampler_id_match_only(gsmpl)) {
        if (why) { *why = "keyed draws are on (LLAMA_RTB_HASHSAMPLE, LLAMA_SPEC_SHARED_GUMBEL or LLAMA_SPEC_COUPLED_GUMBEL): there is no free draw to test"; }
        return false;
    }
    return common_sampler_pit_chain_supported(gsmpl->chain, why);
}

bool common_sampler_pit_dist(struct common_sampler * gsmpl, const float * logits, int32_t n_vocab,
        std::vector<llama_token> & ids, std::vector<double> & weights, std::string * why,
        std::vector<llama_token_data> * scratch) {
    if (!common_sampler_pit_supported(gsmpl, why)) {
        return false;
    }
    return common_sampler_pit_chain_dist(gsmpl->chain, logits, n_vocab, ids, weights, why, scratch);
}

// a candidate row (ids + logits, e.g. the card's top-K already biased and top-k'd): run chain[start ..] on it
bool common_sampler_pit_chain_dist_cands(struct llama_sampler * chain, int32_t start, const llama_token * cand_ids,
        const float * cand_logits, int32_t n, std::vector<llama_token> & ids, std::vector<double> & weights, std::string * why,
        std::vector<llama_token_data> * scratch) {
    ids.clear();
    weights.clear();
    if (cand_ids == nullptr || cand_logits == nullptr || n <= 0) {
        if (why) { *why = "no candidate row"; }
        return false;
    }
    if (!common_sampler_pit_chain_supported(chain, why)) {
        return false;
    }
    std::vector<llama_token_data> local;
    std::vector<llama_token_data> & cur = scratch ? *scratch : local;
    cur.resize((size_t) n);
    for (int32_t i = 0; i < n; ++i) {
        cur[(size_t) i] = llama_token_data{ cand_ids[i], cand_logits[i], 0.0f };
    }
    return common_pit_finish(chain, start, cur, ids, weights, why);
}

// a GPU top-K candidate row: the chain is replayed from the same split point the production CPU tail starts at, so the
// distribution is the one production draws from on that row
bool common_sampler_pit_dist_topk(struct common_sampler * gsmpl, const llama_token * cand_ids, const float * cand_logits, int32_t n,
        std::vector<llama_token> & ids, std::vector<double> & weights, std::string * why,
        std::vector<llama_token_data> * scratch) {
    if (!common_sampler_pit_supported(gsmpl, why)) {
        ids.clear();
        weights.clear();
        return false;
    }
    if (gsmpl->gpu_top_k <= 0) {
        if (why) { *why = "this chain has no GPU top-K split"; }
        ids.clear();
        weights.clear();
        return false;
    }
    return common_sampler_pit_chain_dist_cands(gsmpl->chain, gsmpl->topk_backend_first_cpu_idx, cand_ids, cand_logits, n,
            ids, weights, why, scratch);
}

// the production sampler has a reasoning budget (a forced think-block close moved the tracker in): its law is "forced token", not the chain's
bool common_sampler_has_rbudget(const struct common_sampler * gsmpl) {
    return gsmpl != nullptr && gsmpl->rbudget != nullptr;
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}
