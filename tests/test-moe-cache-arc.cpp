// Standalone CPU unit test & trace simulator for:
//   1. Scan-Resistant ARC MoE Cache Eviction (LLAMA_MOE_CACHE_ARC=1, default OFF)
//   2. Idle-Window Preemptible Next-Layer Staging-Ring Prefetch (LLAMA_MOE_IDLE_PREFETCH=1, default OFF)
//
// Builds both under CMake (linked with llama) and standalone via:
//   g++ -O2 -std=c++17 -DLLAMA_MOE_ARC_STANDALONE -Isrc -Iggml/include -Iinclude tests/test-moe-cache-arc.cpp

#include "llama-moe-cache-lru.h"
#include "llama-moe-cache-pack.h"
#include "llama-moe-idle-prefetch.h"
#include "llama-moe-kvtail.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifdef LLAMA_MOE_ARC_STANDALONE
extern "C" void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fprintf(stderr, "GGML_ABORT %s:%d: %s\n", file, line, fmt);
    abort();
}
int32_t llama_moe_og_verify_classify(
        const int32_t *, int32_t, int32_t, int32_t, const int32_t *, int32_t, int32_t,
        llama_moe_og_verify_entry *, int32_t, int32_t) {
    return 0;
}
#endif

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static void set_env_var(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) { setenv(k, v, 1); } else { unsetenv(k); }
#endif
}

struct test_cache_harness {
    moe_cache_lru lru;
    std::vector<std::vector<int32_t>> maps;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots, bool use_arc) {
        lru.init(n_layer, n_expert, n_slots);
        maps.assign(n_layer, std::vector<int32_t>(n_expert, lru.empty));
        for (int32_t il = 0; il < n_layer; ++il) {
            lru.slot_map[il] = maps[il].data();
        }
        if (use_arc) {
            lru.set_arc(true);
        }
    }

    size_t step(int32_t il, const std::vector<int32_t> & ids, int64_t n_tokens, int32_t n_used, int scan_hint = -1) {
        size_t n_hit = 0;
        auto no_cpu = [](size_t) { return (size_t) 0; };
        const bool ok = lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, 0, no_cpu,
                fills, cpu, n_hit, /*advance=*/true, /*few_rows=*/0, /*upd=*/nullptr, /*deferred=*/nullptr, scan_hint);
        CHECK(ok);
        return n_hit;
    }
};

// Pure 1-list plain LRU baseline (same slot_map & multi-layer pool) for apples-to-apples hit-rate comparison.
struct plain_lru_sim {
    int32_t n_layer  = 0;
    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    std::vector<int32_t> slot_of; // [n_layer * n_expert], -1 if not cached
    std::vector<int32_t> key_of;  // [n_slots]
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    int32_t head = -1; // LRU
    int32_t tail = -1; // MRU
    std::vector<uint32_t> seen;
    uint32_t seen_gen = 0;

    void init(int32_t layers, int32_t experts, int32_t slots) {
        n_layer  = layers;
        n_expert = experts;
        n_slots  = slots;
        slot_of.assign((size_t) layers * experts, -1);
        key_of.assign(slots, -1);
        prev.resize(slots);
        next.resize(slots);
        for (int32_t s = 0; s < slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < slots ? s + 1 : -1;
        }
        head = slots > 0 ? 0 : -1;
        tail = slots > 0 ? slots - 1 : -1;
        seen.assign(experts, 0);
        seen_gen = 0;
    }

    void touch_mru(int32_t s) {
        if (s == tail) {
            return;
        }
        if (prev[s] >= 0) { next[prev[s]] = next[s]; } else { head = next[s]; }
        if (next[s] >= 0) { prev[next[s]] = prev[s]; } else { tail = prev[s]; }
        prev[s] = tail;
        next[s] = -1;
        if (tail >= 0) { next[tail] = s; } else { head = s; }
        tail = s;
    }

    size_t step(int32_t il, const std::vector<int32_t> & ids) {
        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        std::vector<int32_t> uniq;
        uniq.reserve(ids.size());
        for (int32_t e : ids) {
            if (e >= 0 && e < n_expert && seen[e] != seen_gen) {
                seen[e] = seen_gen;
                uniq.push_back(e);
            }
        }
        size_t hits = 0;
        std::vector<int32_t> misses;
        for (int32_t e : uniq) {
            const int32_t k = il * n_expert + e;
            if (slot_of[k] >= 0) {
                hits++;
                touch_mru(slot_of[k]);
            } else {
                misses.push_back(e);
            }
        }
        for (int32_t e : misses) {
            int32_t v = -1;
            for (int32_t s = head; s >= 0; s = next[s]) {
                const int32_t ok = key_of[s];
                if (ok < 0 || (ok / n_expert) != il || seen[ok % n_expert] != seen_gen) {
                    v = s;
                    break;
                }
            }
            CHECK(v >= 0);
            if (key_of[v] >= 0) {
                slot_of[key_of[v]] = -1;
            }
            const int32_t nk = il * n_expert + e;
            key_of[v]   = nk;
            slot_of[nk] = v;
            touch_mru(v);
        }
        return hits;
    }
};

static void test_defaults_off() {
    set_env_var("LLAMA_MOE_CACHE_ARC", nullptr);
    set_env_var("LLAMA_MOE_IDLE_PREFETCH", nullptr);
    set_env_var("LLAMA_MOE_IDLE_PREFETCH_SLOTS", nullptr);
    set_env_var("LLAMA_MOE_IDLE_PREFETCH_CHUNK_KIB", nullptr);
    set_env_var("LLAMA_MOE_IDLE_PREFETCH_K", nullptr);

    CHECK(!llama_moe_cache_arc_enabled());
    CHECK(!llama_moe_idle_prefetch_enabled());
    CHECK(llama_moe_idle_prefetch_slots() == 24);
    CHECK(llama_moe_idle_prefetch_chunk_bytes() == 512u * 1024u);
    CHECK(llama_moe_idle_prefetch_k() == 4);

    moe_cache_lru lru;
    lru.init(4, 32, 16);
    CHECK(!lru.arc_enabled);

    set_env_var("LLAMA_MOE_CACHE_ARC", "1");
    set_env_var("LLAMA_MOE_IDLE_PREFETCH", "1");
    set_env_var("LLAMA_MOE_IDLE_PREFETCH_SLOTS", "99");
    set_env_var("LLAMA_MOE_IDLE_PREFETCH_CHUNK_KIB", "10");
    set_env_var("LLAMA_MOE_IDLE_PREFETCH_K", "20");
    CHECK(llama_moe_cache_arc_enabled());
    CHECK(llama_moe_idle_prefetch_enabled());
    CHECK(llama_moe_idle_prefetch_slots() == 32);
    CHECK(llama_moe_idle_prefetch_chunk_bytes() == 64u * 1024u);
    CHECK(llama_moe_idle_prefetch_k() == 8);

    set_env_var("LLAMA_MOE_CACHE_ARC", "0");
    set_env_var("LLAMA_MOE_IDLE_PREFETCH", "0");
    CHECK(!llama_moe_cache_arc_enabled());
    CHECK(!llama_moe_idle_prefetch_enabled());

    set_env_var("LLAMA_MOE_CACHE_ARC", nullptr);
    set_env_var("LLAMA_MOE_IDLE_PREFETCH", nullptr);
    set_env_var("LLAMA_MOE_IDLE_PREFETCH_SLOTS", nullptr);
    set_env_var("LLAMA_MOE_IDLE_PREFETCH_CHUNK_KIB", nullptr);
    set_env_var("LLAMA_MOE_IDLE_PREFETCH_K", nullptr);
}

static void test_scan_resistance() {
    const int32_t n_layer  = 8;
    const int32_t n_expert = 256;
    const int32_t n_slots  = 512; // 25% cache
    const int32_t topk     = 8;

    test_cache_harness arc;
    arc.init(n_layer, n_expert, n_slots, /*use_arc=*/true);
    plain_lru_sim lru_plain;
    lru_plain.init(n_layer, n_expert, n_slots);

    // 1. Warm up 24 hot decode experts per layer (192 total) with 3 decode passes so all enter T2.
    for (int pass = 0; pass < 3; ++pass) {
        for (int32_t il = 0; il < n_layer; ++il) {
            for (int32_t blk = 0; blk < 3; ++blk) {
                std::vector<int32_t> ids(topk);
                for (int32_t k = 0; k < topk; ++k) {
                    ids[k] = blk * topk + k;
                }
                arc.step(il, ids, 1, topk);
                lru_plain.step(il, ids);
            }
        }
    }
    CHECK(arc.lru.verify_invariants());
    CHECK(arc.lru.arc_t2_len == n_layer * 24);
    for (int32_t il = 0; il < n_layer; ++il) {
        for (int32_t e = 0; e < 24; ++e) {
            CHECK(arc.lru.resident(il, e));
        }
    }

    // 2. Fill remaining T1 slots with normal decode traffic so the cache is completely full.
    for (int32_t il = 0; il < n_layer; ++il) {
        for (int32_t blk = 3; blk < 8; ++blk) {
            std::vector<int32_t> ids(topk);
            for (int32_t k = 0; k < topk; ++k) {
                ids[k] = blk * topk + k;
            }
            arc.step(il, ids, 1, topk);
            lru_plain.step(il, ids);
        }
    }
    CHECK(arc.lru.n_filled == n_slots);
    CHECK(arc.lru.verify_invariants());

    const int32_t target_before = arc.lru.arc_target;
    const int32_t b1_before     = arc.lru.arc_b1_len;
    const int32_t b2_before     = arc.lru.arc_b2_len;

    // 3. Blast 4 consecutive full-table prefill scan chunks across all 8 layers (rows * topk = 128 * 8 = 1024 >= 3 * 256).
    for (int chunk = 0; chunk < 4; ++chunk) {
        for (int32_t il = 0; il < n_layer; ++il) {
            std::vector<int32_t> scan_ids(128 * topk);
            for (int32_t i = 0; i < 128 * topk; ++i) {
                scan_ids[i] = (i + chunk * 17 + il * 31) % n_expert;
            }
            arc.step(il, scan_ids, 128, topk);
            lru_plain.step(il, scan_ids);
            CHECK(arc.lru.verify_invariants());
        }
    }

    // Target must NOT be perturbed by scan batches.
    CHECK(arc.lru.arc_target == target_before);
    CHECK(arc.lru.arc_scan_batches == (uint64_t) (4 * n_layer));
    CHECK(arc.lru.arc_scan_hits > 0);
    CHECK(arc.lru.arc_scan_misses > 0);
    // Scan-inserted slots recycled at T1 LRU head must not overflow ghosts.
    CHECK(arc.lru.arc_b1_len <= n_slots && arc.lru.arc_b2_len <= n_slots);
    (void) b1_before;
    (void) b2_before;

    // 4. Measure how many of the 192 hot T2 decode experts survived the 4x-cache prefill storm!
    int32_t arc_survived = 0;
    int32_t lru_survived = 0;
    for (int32_t il = 0; il < n_layer; ++il) {
        for (int32_t e = 0; e < 24; ++e) {
            if (arc.lru.resident(il, e)) {
                arc_survived++;
            }
            if (lru_plain.slot_of[il * n_expert + e] >= 0) {
                lru_survived++;
            }
        }
    }
    printf("[test_scan_resistance] hot T2 survival after 4x-cache prefill storm: ARC=%d/192 (%.1f%%) vs PlainLRU=%d/192 (%.1f%%)\n",
            arc_survived, 100.0 * arc_survived / 192.0, lru_survived, 100.0 * lru_survived / 192.0);
    CHECK(arc_survived == 192);
    CHECK(arc_survived > lru_survived * 2);
}

static void test_adaptive_target_convergence() {
    const int32_t n_layer  = 1;
    const int32_t n_slots  = 32;
    const int32_t topk     = 4;

    // Phase A: shifting recency window (each item seen at t and t+36 in a 32-slot cache, then never again).
    // Evicted T1 items hit B1 before their second access while stale T2 items never hit B2 -> arc_target climbs!
    const int32_t n_expert_rec = 512;
    test_cache_harness arc;
    arc.init(n_layer, n_expert_rec, n_slots, /*use_arc=*/true);
    CHECK(arc.lru.arc_target == 0);

    // Seed some stale items into T2 first so T2 is non-empty and competes with T1.
    for (int p = 0; p < 2; ++p) {
        for (int32_t base = 0; base < 16; base += topk) {
            arc.step(0, { base, base + 1, base + 2, base + 3 }, 1, topk, /*scan_hint=*/0);
        }
    }
    // Stream fresh blocks 16, 20, 24, ... where block k is touched once, then touched again 9 blocks (36 items) later.
    std::vector<int32_t> stream_blocks;
    for (int32_t b = 4; b < 90; ++b) {
        stream_blocks.push_back(b);
        if (b >= 13) {
            stream_blocks.push_back(b - 9); // revisits item evicted to B1 ~36 slots ago
        }
    }
    for (int32_t blk : stream_blocks) {
        const int32_t base = (blk * topk) % n_expert_rec;
        arc.step(0, { base, (base + 1) % n_expert_rec, (base + 2) % n_expert_rec, (base + 3) % n_expert_rec },
                1, topk, /*scan_hint=*/0);
        CHECK(arc.lru.verify_invariants());
    }
    const int32_t target_after_recency = arc.lru.arc_target;
    const uint64_t b1_hits_a = arc.lru.arc_b1_hits;
    CHECK(b1_hits_a > 0);
    CHECK(target_after_recency >= 12);

    // Phase B: frequency-dominated working set (24 hot experts 0..23) mixed with one-shot cold noise (40..511).
    // Evicted T2 experts return via B2 hits -> arc_target adapts back down!
    for (int step = 0; step < 300; ++step) {
        std::vector<int32_t> ids(topk);
        if ((step % 3) != 2) {
            const int32_t b = (step * 4) % 24;
            ids = { b, (b + 1) % 24, (b + 2) % 24, (b + 3) % 24 };
        } else {
            const int32_t c = 40 + ((step * 4) % (n_expert_rec - 44));
            ids = { c, c + 1, c + 2, c + 3 };
        }
        arc.step(0, ids, 1, topk, /*scan_hint=*/0);
        CHECK(arc.lru.verify_invariants());
    }
    const int32_t target_after_freq = arc.lru.arc_target;
    printf("[test_adaptive_target] target: init=0 -> recency=%d (b1_hits=%llu) -> frequency=%d (b2_hits=%llu)\n",
            target_after_recency, (unsigned long long) b1_hits_a,
            target_after_freq, (unsigned long long) arc.lru.arc_b2_hits);
    CHECK(arc.lru.arc_b2_hits > 0);
    CHECK(target_after_freq < target_after_recency);
}

static void test_pfprior_floor_preservation() {
    const int32_t n_layer  = 4;
    const int32_t n_expert = 128;
    const int32_t n_slots  = 128;
    const int32_t topk     = 4;

    test_cache_harness arc;
    arc.init(n_layer, n_expert, n_slots, /*use_arc=*/true);

    // Configure PFPRIOR floor: top 32 keys (8 per layer: experts 0..7) get prior_rank 1..32, prior_keep = 0.25.
    arc.lru.prior_rank.assign(arc.lru.crf.size(), 0);
    arc.lru.prior_keep  = 0.25;
    arc.lru.prior_limit = 32;
    arc.lru.prior_class = 4;
    int32_t rank = 1;
    for (int32_t il = 0; il < n_layer; ++il) {
        for (int32_t e = 0; e < 8; ++e) {
            arc.lru.prior_rank[arc.lru.make_key(il, e)] = rank++;
        }
    }

    // Load all 32 floor experts into the cache.
    for (int32_t il = 0; il < n_layer; ++il) {
        arc.step(il, { 0, 1, 2, 3 }, 1, topk);
        arc.step(il, { 4, 5, 6, 7 }, 1, topk);
    }
    for (int32_t il = 0; il < n_layer; ++il) {
        for (int32_t e = 0; e < 8; ++e) {
            CHECK(arc.lru.resident(il, e));
        }
    }

    // Hammer with 600 non-floor decode requests + 16 scan bursts (each touching 64 unique non-floor experts:
    // 64 + 32 = 96 <= 128 slots, so ALL 32 floor experts must stay resident without a single floor eviction!).
    std::mt19937 rng(42);
    for (int step = 0; step < 600; ++step) {
        const int32_t il = step % n_layer;
        std::vector<int32_t> ids(topk);
        for (int32_t k = 0; k < topk; ++k) {
            ids[k] = 8 + (int32_t) (rng() % (n_expert - 8));
        }
        arc.step(il, ids, 1, topk, /*scan_hint=*/0);
        if ((step % 50) == 49) {
            std::vector<int32_t> scan_ids(96 * topk);
            for (size_t i = 0; i < scan_ids.size(); ++i) {
                scan_ids[i] = 8 + (int32_t) ((i + (size_t) step) % 64);
            }
            arc.step(il, scan_ids, 96, topk);
        }
    }
    CHECK(arc.lru.verify_invariants());

    // ZERO floor experts may be evicted while non-floor slots exist!
    int32_t floor_resident = 0;
    for (int32_t il = 0; il < n_layer; ++il) {
        for (int32_t e = 0; e < 8; ++e) {
            if (arc.lru.resident(il, e)) {
                floor_resident++;
            }
        }
    }
    printf("[test_pfprior_floor] floor experts surviving heavy churn+scans: %d/32 (floor_saves=%llu)\n",
            floor_resident, (unsigned long long) arc.lru.arc_floor_saves);
    CHECK(floor_resident == 32);
    CHECK(arc.lru.arc_floor_saves > 0);

    // Pigeonhole pressure test: a single scan touching 120 unique non-floor experts in a 128-slot cache
    // can physically retain at most 8 floor experts -> Pass 2 must gracefully keep the 8 highest-priority
    // floor experts (prior_rank 1..8 = layer 0 experts 0..7) without aborting!
    {
        std::vector<int32_t> huge_scan(120 * topk);
        for (size_t i = 0; i < huge_scan.size(); ++i) {
            huge_scan[i] = 8 + (int32_t) (i % 120);
        }
        arc.step(1, huge_scan, 120, topk);
        CHECK(arc.lru.verify_invariants());
        int32_t top8_kept = 0;
        for (int32_t e = 0; e < 8; ++e) {
            top8_kept += arc.lru.resident(0, e) ? 1 : 0;
        }
        CHECK(top8_kept == 8);
    }

    // Edge case: when prior_limit covers every slot in a small cache, Pass 2 must fall back gracefully without aborting.
    test_cache_harness full_floor;
    full_floor.init(1, 16, 8, /*use_arc=*/true);
    full_floor.lru.prior_rank.assign(16, 0);
    full_floor.lru.prior_keep  = 1.0;
    full_floor.lru.prior_limit = 16;
    for (int32_t e = 0; e < 16; ++e) {
        full_floor.lru.prior_rank[e] = e + 1;
    }
    full_floor.step(0, { 0, 1, 2, 3 }, 1, 4);
    full_floor.step(0, { 4, 5, 6, 7 }, 1, 4);
    full_floor.step(0, { 8, 9, 10, 11 }, 1, 4);
    CHECK(full_floor.lru.verify_invariants());
    // Lowest-rank (highest priority) experts 0..3 must be preserved over higher-rank 4..7!
    for (int32_t e = 0; e < 4; ++e) {
        CHECK(full_floor.lru.resident(0, e));
    }
}

static void test_pfprior_soft_decay() {
    const int32_t n_layer  = 1;
    const int32_t n_expert = 256;
    const int32_t n_slots  = 32;
    const int32_t topk     = 1;

    auto configure_ranked = [&](test_cache_harness & h, double keep, int floor_cls, float soft_mult) {
        h.lru.prior_rank.assign(h.lru.crf.size(), 0);
        h.lru.prior_keep      = keep;
        h.lru.prior_limit     = (int32_t) (keep * h.lru.n_slots);
        h.lru.prior_class     = floor_cls;
        h.lru.prior_soft_mult = soft_mult;
        for (int32_t e = 0; e < 8; ++e) {
            h.lru.prior_rank[e] = e + 1;
        }
    };

    // (c) SOFT_MULT=1.0 with no prior is bit-identical to plain ClassLRU baseline (same resident set & victims).
    {
        test_cache_harness base, sm1;
        base.init(n_layer, n_expert, n_slots, /*use_arc=*/false);
        sm1.init(n_layer, n_expert, n_slots, /*use_arc=*/false);
        sm1.lru.prior_soft_mult = 1.0f;
        std::mt19937 rng(123);
        for (int step = 0; step < 300; ++step) {
            const int32_t e = (int32_t) (rng() % n_expert);
            base.step(0, { e }, 1, topk);
            sm1.step(0, { e }, 1, topk);
            CHECK(base.lru.key_of == sm1.lru.key_of);
            CHECK(base.lru.list_of == sm1.lru.list_of);
            CHECK(base.lru.clock == sm1.lru.clock);
        }
        CHECK(sm1.lru.verify_invariants());
    }

    // (a) With SOFT_MULT=4.0 on ClassLRU, ranked coding experts survive interleaved chat/prose eviction pressure
    // much longer than unranked experts of identical initial recency and CRF.
    auto run_interleaved_survival = [&](float soft_mult, int floor_cls, int n_chat_tokens, bool expect_floor) -> std::pair<int, int> {
        test_cache_harness h;
        h.init(n_layer, n_expert, n_slots, /*use_arc=*/false);
        configure_ranked(h, /*keep=*/0.25, floor_cls, soft_mult); // prior_limit = 8 (experts 0..7)
        // Warm 8 coding-ranked experts (0..7) and 8 unranked control experts (8..15) identically.
        for (int32_t e = 0; e < 16; ++e) {
            h.step(0, { e }, 1, topk);
        }
        // Verify hard-floor vs soft-decay classification directly.
        CHECK(h.lru.is_prior_floor(0) == expect_floor);
        CHECK(h.lru.is_prior_soft(0) == (soft_mult > 1.0f));
        // Fill remaining 16 slots with chat experts 16..31.
        for (int32_t e = 16; e < 32; ++e) {
            h.step(0, { e }, 1, topk);
        }
        // Stream n_chat_tokens unique non-coding experts (starting at 32) with zero references to 0..15.
        for (int i = 0; i < n_chat_tokens; ++i) {
            const int32_t e = 32 + (i % (n_expert - 32));
            h.step(0, { e }, 1, topk);
        }
        CHECK(h.lru.verify_invariants());
        int ranked_alive = 0, unranked_alive = 0;
        for (int32_t e = 0; e < 8; ++e) { ranked_alive += h.lru.resident(0, e) ? 1 : 0; }
        for (int32_t e = 8; e < 16; ++e) { unranked_alive += h.lru.resident(0, e) ? 1 : 0; }
        return { ranked_alive, unranked_alive };
    };

    // After 20 non-coding tokens (>16 slots past 0..15), unranked experts 8..15 are all evicted, while
    // SOFT_MULT=4.0 keeps all 8 coding experts alive (effective age ~1/4 of chat experts).
    const auto soft_mid = run_interleaved_survival(/*soft_mult=*/4.0f, /*floor_cls=*/7, /*n_chat_tokens=*/20, false);
    const auto base_mid = run_interleaved_survival(/*soft_mult=*/1.0f, /*floor_cls=*/0, /*n_chat_tokens=*/20, true);
    CHECK(base_mid.first == 0 && base_mid.second == 0);
    CHECK(soft_mid.first == 8 && soft_mid.second == 0);

    // Also test exact within-list ordering when unranked and soft-boosted share class 0:
    // after 100 chat tokens with active chat cycling over 24 slots (age_chat <= 24), coding age >= 100 > 4 * 24,
    // so SOFT_MULT=4.0 cleanly evicts ALL 8 coding experts, whereas hard floor (class 7 = 128x) keeps ALL 8 locked!
    auto run_sustained_non_coding = [&](float soft_mult, int floor_cls, int n_chat_tokens) -> int {
        test_cache_harness h;
        h.init(n_layer, n_expert, n_slots, /*use_arc=*/false);
        configure_ranked(h, /*keep=*/0.25, floor_cls, soft_mult);
        for (int32_t e = 0; e < 8; ++e) {
            h.step(0, { e }, 1, topk);
        }
        // Sustained non-coding session cycling through 32 disjoint chat experts (100% fills cache without coding).
        for (int i = 0; i < n_chat_tokens; ++i) {
            h.step(0, { 32 + (i % 32) }, 1, topk);
        }
        CHECK(h.lru.verify_invariants());
        int alive = 0;
        for (int32_t e = 0; e < 8; ++e) {
            alive += h.lru.resident(0, e) ? 1 : 0;
        }
        return alive;
    };

    const int soft_after_long = run_sustained_non_coding(/*soft_mult=*/4.0f, /*floor_cls=*/7, /*n_chat_tokens=*/400);
    const int hard_after_long = run_sustained_non_coding(/*soft_mult=*/1.0f, /*floor_cls=*/7, /*n_chat_tokens=*/400);
    CHECK(hard_after_long == 8);
    CHECK(soft_after_long == 0);

    // Resize preservation: prior_soft_mult and prior_limit survive init() (resize).
    {
        test_cache_harness h;
        h.init(n_layer, n_expert, n_slots, /*use_arc=*/false);
        configure_ranked(h, /*keep=*/0.25, 7, 4.0f);
        h.lru.init(n_layer, n_expert, 64);
        CHECK(h.lru.prior_soft_mult == 4.0f);
        CHECK(h.lru.prior_limit == 16);
    }

    // (d) Under ARC, soft-ranked experts are NOT permanently locked in Pass 1 and age out under sustained
    // non-coding traffic whose working set promotes into T2 (repeated accesses).
    {
        test_cache_harness arc;
        arc.init(n_layer, n_expert, n_slots, /*use_arc=*/true);
        configure_ranked(arc, /*keep=*/0.25, 7, 4.0f);
        for (int32_t e = 0; e < 8; ++e) {
            arc.step(0, { e }, 1, topk);
        }
        CHECK(arc.lru.is_prior_soft(0) && !arc.lru.is_prior_floor(0));
        // Cycle through 32 disjoint non-coding experts repeatedly so they become hot T2 residents and displace coding.
        for (int i = 0; i < 400; ++i) {
            arc.step(0, { 32 + (i % 32) }, 1, topk, /*scan_hint=*/0);
        }
        CHECK(arc.lru.verify_invariants());
        int alive = 0;
        for (int32_t e = 0; e < 8; ++e) {
            alive += arc.lru.resident(0, e) ? 1 : 0;
        }
        CHECK(alive == 0);
        CHECK(arc.lru.arc_floor_saves == 0);
    }

    printf("[test_pfprior_soft_decay] PASS (baseline identical, soft4x mid=%d/8 vs base=%d/8, long=%d/8 vs hard=%d/8, resize+ARC ok)\n",
            soft_mid.first, base_mid.first, soft_after_long, hard_after_long);
}

static void test_snapshot_kvtail_and_resident_api() {
    test_cache_harness arc;
    arc.init(2, 32, 16, /*use_arc=*/true);
    CHECK(!arc.lru.resident(-1, 0));
    CHECK(!arc.lru.resident(0, -1));
    CHECK(!arc.lru.resident(0, 32));
    CHECK(!arc.lru.resident(2, 0));

    for (int step = 0; step < 12; ++step) {
        arc.step(step & 1, { (step * 3) % 32, (step * 3 + 1) % 32, (step * 3 + 2) % 32, (step * 3 + 3) % 32 }, 1, 4);
    }
    CHECK(arc.lru.verify_invariants());

    // Snapshot -> mutate heavily -> restore -> verify exact identity.
    moe_cache_lru::policy_snapshot snap;
    arc.lru.save_policy_snapshot(snap);
    const int32_t saved_target = arc.lru.arc_target;
    const int32_t saved_t1     = arc.lru.arc_t1_len;
    const int32_t saved_t2     = arc.lru.arc_t2_len;
    const int32_t saved_b1     = arc.lru.arc_b1_len;
    const int32_t saved_b2     = arc.lru.arc_b2_len;
    const std::vector<int32_t> saved_keys = arc.lru.key_of;

    for (int step = 0; step < 10; ++step) {
        arc.step(0, { (step * 5 + 7) % 32, (step * 5 + 8) % 32, (step * 5 + 9) % 32, (step * 5 + 10) % 32 }, 1, 4);
    }
    arc.lru.restore_policy_snapshot(snap);
    CHECK(arc.lru.verify_invariants());
    CHECK(arc.lru.arc_target == saved_target);
    CHECK(arc.lru.arc_t1_len == saved_t1);
    CHECK(arc.lru.arc_t2_len == saved_t2);
    CHECK(arc.lru.arc_b1_len == saved_b1);
    CHECK(arc.lru.arc_b2_len == saved_b2);
    CHECK(arc.lru.key_of == saved_keys);

    // kvtail retire & revive compatibility with ARC.
    for (int32_t s = 15; s >= 12; --s) {
        llama_moe_kvtail_retire(arc.lru, s);
    }
    arc.step(0, { 0, 1, 2, 3 }, 1, 4);
    CHECK(arc.lru.verify_invariants());
    CHECK(arc.lru.n_dead == 4);
    for (int32_t s = 15; s >= 12; --s) {
        llama_moe_kvtail_revive(arc.lru, s);
    }
    arc.step(1, { 4, 5, 6, 7 }, 1, 4);
    CHECK(arc.lru.verify_invariants());
    CHECK(arc.lru.n_dead == 0);
}

static void test_arc_vs_lru_mixed_zipf_benchmark() {
    // Mixed prefill + decode Zipf simulation modeled on Mistral 5 Nano 95B-A7B geometry:
    // 28 MoE layers x 512 experts, 3580 pooled VRAM slots (~25% cache), top-10 routed experts.
    const int32_t n_layer  = 28;
    const int32_t n_expert = 512;
    const int32_t n_slots  = 3580;
    const int32_t topk     = 10;
    const double  alpha    = 1.15;

    // Precompute Zipf CDF over 512 ranks.
    std::vector<double> cdf(n_expert);
    double sum = 0.0;
    for (int i = 0; i < n_expert; ++i) {
        sum += 1.0 / std::pow((double) (i + 1), alpha);
        cdf[i] = sum;
    }
    for (double & v : cdf) { v /= sum; }

    const uint32_t seeds[3] = { 101u, 202u, 303u };
    double tot_plain_pct = 0.0, tot_class_pct = 0.0, tot_arc_pct = 0.0;
    double tot_post_plain = 0.0, tot_post_class = 0.0, tot_post_arc = 0.0;

    printf("\n[BENCH] Mixed Prefill (256-tok chunks) + Decode (Zipf alpha=%.2f) | 28L x 512E, %d slots (25%%), top-%d\n",
            alpha, n_slots, topk);
    for (uint32_t seed : seeds) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        // Random per-layer expert permutation so hot experts are scattered across IDs.
        std::vector<std::vector<int32_t>> perm(n_layer, std::vector<int32_t>(n_expert));
        for (int32_t il = 0; il < n_layer; ++il) {
            for (int32_t e = 0; e < n_expert; ++e) { perm[il][e] = e; }
            std::shuffle(perm[il].begin(), perm[il].end(), rng);
        }

        auto sample_zipf = [&](int32_t il, int32_t shift, std::vector<int32_t> & out) {
            out.clear();
            while ((int32_t) out.size() < topk) {
                const double u = u01(rng);
                const int32_t r = (int32_t) (std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                const int32_t e = perm[il][(r + shift) % n_expert];
                if (std::find(out.begin(), out.end(), e) == out.end()) {
                    out.push_back(e);
                }
            }
        };

        plain_lru_sim      plain;
        test_cache_harness clru;
        test_cache_harness arc;
        plain.init(n_layer, n_expert, n_slots);
        clru.init(n_layer, n_expert, n_slots, /*use_arc=*/false);
        arc.init(n_layer, n_expert, n_slots, /*use_arc=*/true);

        uint64_t dec_routes = 0, dec_hit_plain = 0, dec_hit_class = 0, dec_hit_arc = 0;
        uint64_t post_routes = 0, post_hit_plain = 0, post_hit_class = 0, post_hit_arc = 0;

        // 4 multi-turn cycles: 120 decode tokens -> 256-tok prefill chunk (tool/RAG injection) -> 40 post-prefill decode tokens.
        std::vector<int32_t> ids;
        ids.reserve(topk);
        for (int turn = 0; turn < 4; ++turn) {
            const int32_t shift = turn * 12; // mild topic drift between turns
            for (int tok = 0; tok < 120; ++tok) {
                for (int32_t il = 0; il < n_layer; ++il) {
                    sample_zipf(il, shift, ids);
                    const size_t hp = plain.step(il, ids);
                    const size_t hc = clru.step(il, ids, 1, topk);
                    const size_t ha = arc.step(il, ids, 1, topk);
                    if (turn > 0 || tok >= 40) {
                        dec_routes    += topk;
                        dec_hit_plain += hp;
                        dec_hit_class += hc;
                        dec_hit_arc   += ha;
                    }
                }
            }

            // 256-token prefill chunk (broad/scan expert coverage: rows * topk = 2560 >= 3 * 512).
            for (int32_t il = 0; il < n_layer; ++il) {
                std::vector<int32_t> pf_ids(256 * topk);
                for (size_t i = 0; i < pf_ids.size(); ++i) {
                    pf_ids[i] = (int32_t) (rng() % n_expert);
                }
                plain.step(il, pf_ids);
                clru.step(il, pf_ids, 256, topk);
                arc.step(il, pf_ids, 256, topk);
            }

            // 40 post-prefill decode tokens (measures immediate recovery after prefill scan).
            for (int tok = 0; tok < 40; ++tok) {
                for (int32_t il = 0; il < n_layer; ++il) {
                    sample_zipf(il, shift, ids);
                    const size_t hp = plain.step(il, ids);
                    const size_t hc = clru.step(il, ids, 1, topk);
                    const size_t ha = arc.step(il, ids, 1, topk);
                    dec_routes     += topk;
                    dec_hit_plain  += hp;
                    dec_hit_class  += hc;
                    dec_hit_arc    += ha;
                    post_routes    += topk;
                    post_hit_plain += hp;
                    post_hit_class += hc;
                    post_hit_arc   += ha;
                }
            }
        }
        CHECK(arc.lru.verify_invariants());
        CHECK(clru.lru.verify_invariants());

        const double pp = 100.0 * (double) dec_hit_plain / (double) dec_routes;
        const double pc = 100.0 * (double) dec_hit_class / (double) dec_routes;
        const double pa = 100.0 * (double) dec_hit_arc   / (double) dec_routes;
        const double r_p = 100.0 * (double) post_hit_plain / (double) post_routes;
        const double r_c = 100.0 * (double) post_hit_class / (double) post_routes;
        const double r_a = 100.0 * (double) post_hit_arc   / (double) post_routes;
        tot_plain_pct += pp; tot_class_pct += pc; tot_arc_pct += pa;
        tot_post_plain += r_p; tot_post_class += r_c; tot_post_arc += r_a;

        printf("  seed=%u: Decode Hit%% PlainLRU=%.2f%% ClassLRU=%.2f%% ARC=%.2f%% (+%.2fpp vs LRU, %+.2fpp vs ClassLRU) | "
               "Post-Prefill 40-tok: PlainLRU=%.2f%% ClassLRU=%.2f%% ARC=%.2f%%\n",
               seed, pp, pc, pa, pa - pp, pa - pc, r_p, r_c, r_a);
        CHECK(pa > pp + 3.0);
        CHECK(r_a > r_p + 10.0);
        CHECK(r_a > r_c);
    }
    printf("  MEAN (3 seeds): Decode Hit%% PlainLRU=%.2f%% ClassLRU=%.2f%% ARC=%.2f%% | "
           "Post-Prefill: PlainLRU=%.2f%% ClassLRU=%.2f%% ARC=%.2f%%\n\n",
           tot_plain_pct / 3.0, tot_class_pct / 3.0, tot_arc_pct / 3.0,
           tot_post_plain / 3.0, tot_post_class / 3.0, tot_post_arc / 3.0);
}

static void test_idle_prefetch_invariants() {
    // Nano expert size: 2 * 1,671,168 B = 3,342,336 B -> 7 chunks of <= 512 KiB.
    const size_t expert_bytes = 3342336u;
    const size_t chunk_bytes  = 512u * 1024u;
    const int32_t stage_base  = 3580;

    moe_idle_prefetch_engine eng;
    eng.init(/*layers=*/28, /*experts=*/512, /*ring_slots=*/24, stage_base, chunk_bytes);
    CHECK(eng.verify_invariants());

    // 1. Invariant 1: demand_done_seq < arm_seq -> ZERO chunks issued (no PCIe contention with exact demand!).
    uint64_t doorbell = 10;
    uint64_t copied_chunks = 0;
    const int32_t pred1[2] = { 101, 202 };
    auto res_busy = eng.run_idle_window(
            /*arm_seq=*/10, /*demand_done_seq=*/9, /*next_il=*/5, pred1, 2, expert_bytes,
            [&]() { return doorbell; },
            [&](int32_t, int32_t, int32_t, size_t, size_t) { copied_chunks++; return true; });
    CHECK(res_busy == MOE_IDLE_RES_BUSY);
    CHECK(copied_chunks == 0);
    CHECK(eng.stats.issued == 0);
    CHECK(eng.verify_invariants());

    // 2. Invariant 2: immediate doorbell halt after chunk 2 of 7 -> discard partial slot (ZERO torn reads!).
    copied_chunks = 0;
    auto res_preempt = eng.run_idle_window(
            /*arm_seq=*/10, /*demand_done_seq=*/10, /*next_il=*/5, pred1, 2, expert_bytes,
            [&]() { return doorbell; },
            [&](int32_t bank_slot, int32_t il, int32_t e, size_t off, size_t len) {
                CHECK(bank_slot >= stage_base && bank_slot < stage_base + 24);
                CHECK(il == 5 && e == 101);
                CHECK(len <= chunk_bytes && off + len <= expert_bytes);
                copied_chunks++;
                if (copied_chunks == 2) {
                    doorbell = 11; // exact doorbell for layer L+1 fires mid-expert!
                }
                return true;
            });
    CHECK(res_preempt == MOE_IDLE_RES_PREEMPTED);
    CHECK(copied_chunks == 2);
    CHECK(eng.stats.issued == 1);
    CHECK(eng.stats.preempted == 1);
    CHECK(eng.stats.wasted == 1);
    CHECK(eng.stats.chunks_copied == 2);
    CHECK(eng.stats.chunks_aborted == 5 + 7); // 5 remaining of expert 101 + 7 of expert 202
    int32_t taken_slot = -1;
    CHECK(!eng.try_takeover(5, 101, taken_slot)); // partial slot MUST NEVER be taken over!
    CHECK(eng.verify_invariants());

    // 3. Invariant 3: full idle completion -> READY -> in-place zero-copy takeover -> TAKEN!
    doorbell = 12;
    copied_chunks = 0;
    size_t copied_bytes_check = 0;
    auto res_done = eng.run_idle_window(
            /*arm_seq=*/12, /*demand_done_seq=*/12, /*next_il=*/6, pred1, 2, expert_bytes,
            [&]() { return doorbell; },
            [&](int32_t, int32_t, int32_t, size_t, size_t len) {
                copied_chunks++;
                copied_bytes_check += len;
                return true;
            });
    CHECK(res_done == MOE_IDLE_RES_DONE);
    CHECK(copied_chunks == 14);
    CHECK(copied_bytes_check == 2 * expert_bytes);
    CHECK(eng.verify_invariants());

    int32_t slot_a = -1, slot_b = -1;
    CHECK(eng.try_takeover(6, 101, slot_a));
    CHECK(slot_a >= stage_base && slot_a < stage_base + 24);
    CHECK(!eng.try_takeover(6, 101, slot_b)); // already TAKEN, cannot double-take
    CHECK(eng.try_takeover(6, 202, slot_b));
    CHECK(slot_b != slot_a && slot_b >= stage_base && slot_b < stage_base + 24);
    CHECK(eng.stats.taken == 2);
    CHECK(eng.stats.bytes_saved == 2 * expert_bytes);

    // 4. Invariant 4: TAKEN slots are NEVER overwritten even when filling > 24 experts around the ring!
    const int32_t pinned_idx_a = slot_a - stage_base;
    const int32_t pinned_idx_b = slot_b - stage_base;
    for (int32_t k = 0; k < 30; ++k) {
        const int32_t e = 300 + k;
        auto r = eng.run_idle_window(
                /*arm_seq=*/12, /*demand_done_seq=*/12, /*next_il=*/7, &e, 1, chunk_bytes,
                [&]() { return doorbell; },
                [](int32_t, int32_t, int32_t, size_t, size_t) { return true; });
        CHECK(r == MOE_IDLE_RES_DONE);
    }
    CHECK(eng.ring[pinned_idx_a].state == MOE_IDLE_SLOT_TAKEN && eng.ring[pinned_idx_a].expert == 101);
    CHECK(eng.ring[pinned_idx_b].state == MOE_IDLE_SLOT_TAKEN && eng.ring[pinned_idx_b].expert == 202);
    CHECK(eng.stats.wasted > 1); // unused READY slots wrapped & counted as wasted
    CHECK(eng.verify_invariants());

    eng.release_layer(6);
    CHECK(eng.ring[pinned_idx_a].state == MOE_IDLE_SLOT_EMPTY);
    CHECK(eng.ring[pinned_idx_b].state == MOE_IDLE_SLOT_EMPTY);
    CHECK(eng.verify_invariants());

    // 5. Predictor test: router[L+1] lookahead overrides temporal routes and filters permanent/READY experts.
    std::vector<int32_t> slot_map(512, 3580); // all non-resident
    slot_map[10] = 0; // expert 10 is already resident in permanent cache
    const int32_t obs[4] = { 10, 20, 30, 40 };
    eng.observe_layer(8, obs, 4);
    const int32_t rpred[3] = { 10, 77, 88 };
    eng.set_router_prediction(8, rpred, 3, /*epoch=*/50);
    int32_t out_p[4] = {};
    const int32_t np = eng.predict_next_missing(8, slot_map.data(), 3580, 3, out_p, /*min_router_epoch=*/50);
    CHECK(np == 3);
    CHECK(out_p[0] == 77 && out_p[1] == 88); // router predictions first, skipping resident expert 10
    CHECK(out_p[2] == 20 || out_p[2] == 30 || out_p[2] == 40); // filled from temporal fallback

    // 6. Telemetry formatting & conservation check.
    char buf[256];
    const int n_ch = eng.format_telemetry(buf, sizeof(buf));
    CHECK(n_ch > 0 && strstr(buf, "[IDLE-PF] issued=") == buf);
    CHECK(strstr(buf, "taken=") != nullptr && strstr(buf, "wasted=") != nullptr && strstr(buf, "preempted=") != nullptr);
    printf("[test_idle_prefetch] %s\n", buf);
}

// Regression test (MAJOR 1): a key evicted into B1/B2 and then made resident outside plan()
// (prefetch_next, stage_window, run_rounds, kvtail) must be removed from its ghost list by move()
// so verify_invariants() and verify rollback/commit never abort.
static void test_ghost_removed_on_external_move() {
    test_cache_harness arc;
    arc.init(/*n_layer=*/1, /*n_expert=*/32, /*n_slots=*/8, /*use_arc=*/true);

    // Fill 8 slots with experts 0..7, then evict 0..3 into B1 via 8..11.
    arc.step(0, { 0, 1, 2, 3 }, 1, 4, /*scan_hint=*/0);
    arc.step(0, { 4, 5, 6, 7 }, 1, 4, /*scan_hint=*/0);
    arc.step(0, { 8, 9, 10, 11 }, 1, 4, /*scan_hint=*/0);
    CHECK(arc.lru.verify_invariants());
    CHECK(!arc.lru.resident(0, 0));
    CHECK(arc.lru.arc_ghost_list[0] == 1); // expert 0 is in B1

    // Snapshot before external insert (mirrors verify pre-snap).
    moe_cache_lru::policy_snapshot snap;
    arc.lru.save_policy_snapshot(snap);

    // Re-insert expert 0 directly outside plan() exactly as prefetch_next / stage_window / run_rounds do.
    moe_cache_lru & lru = arc.lru;
    if (++lru.seen_gen == 0) {
        std::fill(lru.seen.begin(), lru.seen.end(), 0);
        lru.seen_gen = 1;
    }
    const int32_t s = lru.victim(0);
    const int32_t old_k = lru.key_of[s];
    if (old_k >= 0) {
        lru.slot_map[lru.key_layer(old_k)][lru.key_expert(old_k)] = lru.empty;
    } else {
        lru.n_filled++;
    }
    const int32_t key0 = lru.make_key(0, 0);
    lru.key_of[s]      = key0;
    lru.slot_map[0][0] = s;
    lru.move(s, lru.class_of(key0));

    CHECK(lru.resident(0, 0));
    CHECK(lru.arc_ghost_list[key0] == 0);
    CHECK(lru.verify_invariants());

    // Rollback must also pass GGML_ASSERT(verify_invariants()) cleanly.
    std::vector<moe_cache_lru::bank_reconcile_op> ops;
    bool map_changed = false;
    lru.rollback_verify_to_snapshot(snap, ops, map_changed);
    CHECK(map_changed);
    CHECK(lru.verify_invariants());
    CHECK(lru.arc_ghost_list[key0] == 1);
    printf("[test_ghost_removed_on_external_move] PASS (external insert evicted ghost and passed verify_invariants + rollback)\n");
}

// Regression test (MAJOR 2): multi-user / speculative-verify decode batches (e.g. 16 rows touching
// >= half the experts on a 128-expert, top-6 model) must NOT be misclassified as prefill scans.
static void test_multiuser_verify_not_scan() {
    const int32_t n_expert = 128;
    const int32_t n_slots  = 96;
    const int32_t topk     = 6;

    test_cache_harness arc;
    arc.init(/*n_layer=*/1, n_expert, n_slots, /*use_arc=*/true);

    // Seed experts 0..15 in T1.
    for (int32_t b = 0; b < 16; b += 4) {
        arc.step(0, { b, b + 1, b + 2, b + 3 }, 1, 4, /*scan_hint=*/0);
    }
    CHECK(arc.lru.arc_t2_len == 0);

    // 16-row multi-user verify decode (4 users x 4 verify rows, top-6 = 96 IDs < 3*128=384) touching 64 distinct experts.
    std::vector<int32_t> dec16(16 * topk);
    for (int32_t i = 0; i < 16 * topk; ++i) {
        dec16[i] = i % 64;
    }
    const float crf0_before = arc.lru.crf[0];
    arc.step(0, dec16, /*n_tokens=*/16, topk);
    CHECK(arc.lru.verify_invariants());
    CHECK(arc.lru.arc_scan_batches == 0);   // must NOT be treated as a scan!
    CHECK(arc.lru.crf[0] > crf0_before);    // CRF must still update!
    CHECK(arc.lru.arc_t2_len >= 16);        // hits on 0..15 must promote T1 -> T2!

    // 65-row prefill chunk touching 64 distinct experts (rows > 64 && 2 * uniq >= experts) MUST classify as scan.
    std::vector<int32_t> pf65(65 * topk);
    for (int32_t i = 0; i < 65 * topk; ++i) {
        pf65[i] = i % 64;
    }
    arc.step(0, pf65, /*n_tokens=*/65, topk);
    CHECK(arc.lru.verify_invariants());
    CHECK(arc.lru.arc_scan_batches == 1);
    printf("[test_multiuser_verify_not_scan] PASS (16-row decode -> non-scan, promoted T2; 65-row prefill -> scan)\n");
}

static void test_tight_pack_hetero_ne2_and_vstage_ring() {
    // 2 layers sharing one LRU with different expert counts (layer 0 = 16 + B2 sentinel row, layer 1 = 32).
    // ASan catches any out-of-bounds read/write past slot_map[0].size() == 17.
    std::vector<int32_t> map0(17, 24);
    map0[16] = -1; // B2 sentinel row for skipped other-bucket routes
    std::vector<int32_t> map1(32, 24);

    moe_cache_lru lru;
    lru.init(/*n_layer=*/2, /*n_expert=*/32, /*n_slots=*/24);
    lru.layer_n_expert = { 16, 32 };
    lru.slot_map[0] = map0.data();
    lru.slot_map[1] = map1.data();

    std::vector<moe_cache_lru::fill> fills, cpu;
    size_t n_hit = 0;
    auto no_cpu = [](size_t) { return (size_t) 0; };

    // Feed layer 0 all 16 experts + sentinel 16 + out-of-range 20: sentinel/OOB must be ignored cleanly.
    std::vector<int32_t> ids0 = { 0, 1, 2, 3, 16, 20, 4, 5 };
    CHECK(lru.plan(0, ids0.data(), ids0.size(), 1, (int32_t) ids0.size(), 0, no_cpu, fills, cpu, n_hit));
    CHECK(fills.size() == 6);
    CHECK(map0[16] == -1);
    for (int32_t e = 6; e < 16; ++e) {
        std::vector<int32_t> one = { e, 16 };
        CHECK(lru.plan(0, one.data(), one.size(), 1, 2, 0, no_cpu, fills, cpu, n_hit));
    }
    CHECK(lru.layer_all_resident(0));
    CHECK(!lru.layer_all_resident(1));
    CHECK(map0[16] == -1);
    CHECK(lru.verify_invariants());

    // Snapshot & restore must copy exactly exp_limit(0)==16 entries into map0 without touching map0[16].
    moe_cache_lru::policy_snapshot snap;
    lru.save_policy_snapshot(snap);
    std::vector<int32_t> ids1 = { 0, 1, 2, 3, 28, 29, 30, 31 };
    CHECK(lru.plan(1, ids1.data(), ids1.size(), 1, (int32_t) ids1.size(), 0, no_cpu, fills, cpu, n_hit));
    lru.restore_policy_snapshot(snap);
    CHECK(map0[16] == -1);
    CHECK(lru.layer_all_resident(0));
    CHECK(lru.verify_invariants());

    // Verify vstage ring cursor across 3 rounds sharing n_vstage = 8 slots (no overwrite until ring wraps).
    std::vector<int32_t> vmap0(17, 24); vmap0[16] = -1;
    std::vector<int32_t> vmap1(32, 24);
    moe_cache_lru vlru;
    vlru.init(/*n_layer=*/2, /*n_expert=*/32, /*n_slots=*/24);
    vlru.layer_n_expert = { 16, 32 };
    vlru.slot_map[0] = vmap0.data();
    vlru.slot_map[1] = vmap1.data();

    int32_t cursor = 0;
    int32_t out_slots[6] = {};
    // n_used=3, n_rows=2, n_guaranteed=1 (3 misses + B2 sentinel 16)
    const int32_t v0_clean[6] = { 0, 1, 16, 0, 2, 16 };
    CHECK(vlru.plan_verify(0, v0_clean, 6, 3, 1, /*n_vstage=*/8, fills, out_slots, n_hit, nullptr, nullptr, 0, false, &cursor));
    CHECK(fills.size() == 3);
    CHECK(fills[0].slot == 24 && fills[1].slot == 25 && fills[2].slot == 26);
    CHECK(cursor == 3);
    CHECK(out_slots[2] == -1 && out_slots[5] == -1);
    CHECK(vmap0[16] == -1);

    const int32_t v1[6] = { 10, 11, 12, 10, 11, 13 }; // 4 misses -> slots 27, 28, 29, 30
    CHECK(vlru.plan_verify(1, v1, 6, 3, 1, /*n_vstage=*/8, fills, out_slots, n_hit, nullptr, nullptr, 0, false, &cursor));
    CHECK(fills.size() == 4);
    CHECK(fills[0].slot == 27 && fills[1].slot == 28 && fills[2].slot == 29 && fills[3].slot == 30);
    CHECK(cursor == 7);

    const int32_t v2[6] = { 20, 21, 22, 20, 21, 22 }; // 3 misses -> wraps cleanly to slots 31, 24, 25
    CHECK(vlru.plan_verify(1, v2, 6, 3, 1, /*n_vstage=*/8, fills, out_slots, n_hit, nullptr, nullptr, 0, false, &cursor));
    CHECK(fills.size() == 3);
    CHECK(fills[0].slot == 31 && fills[1].slot == 24 && fills[2].slot == 25);
    CHECK(cursor == 2);
    CHECK(vlru.verify_invariants());

    // Also test rollback_verify_to_snapshot() and reconcile_verify_commit() on hetero ne[2] group.
    moe_cache_lru::policy_snapshot vsnap;
    vlru.save_policy_snapshot(vsnap);
    std::vector<moe_cache_lru::bank_reconcile_op> ops;
    bool map_changed = false;
    moe_cache_lru::verify_replay_step step;
    step.ci = 0;
    step.advance = true;
    step.n_rows = 2;
    step.n_guaranteed = 1;
    step.n_used = 3;
    step.ids = v0_clean;
    vlru.reconcile_verify_commit(vsnap, &step, 1, /*n_accepted_rows=*/1, ops, map_changed);
    CHECK(vlru.verify_invariants());
    CHECK(vmap0[16] == -1);
    CHECK(vlru.resident(0, 0) && vlru.resident(0, 1));
    CHECK(!vlru.resident(0, 2)); // rejected speculative row must NOT be promoted!
    vlru.rollback_verify_to_snapshot(vsnap, ops, map_changed);
    CHECK(vlru.verify_invariants());
    CHECK(vmap0[16] == -1);
    printf("[test_tight_pack_hetero_ne2_and_vstage_ring] PASS (hetero ne[2]+sentinel bounds, snapshot, reconcile/rollback, vstage ring wrap)\n");
}

static void test_pack_grouping_and_leftover_fill() {
    // unset (also the LLAMA_DEFAULTS=legacy case), empty and 0 are off
    CHECK(!llama_moe_cache_switch_on(nullptr));
    CHECK(!llama_moe_cache_switch_on(""));
    CHECK(!llama_moe_cache_switch_on("0"));
    CHECK(llama_moe_cache_switch_on("1"));

    ggml_init_params ip = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx != nullptr);
    std::vector<ggml_tensor *> a  = { ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 4, 16) };
    std::vector<ggml_tensor *> b  = { ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 4, 32) };
    std::vector<ggml_tensor *> a2 = { ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 4, 16) };
    std::vector<ggml_tensor *> r  = { ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 2, 16) };
    std::vector<ggml_tensor *> t  = { ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 8, 4, 16) };
    // switch off: the old grouping (same shape only)
    CHECK(llama_moe_cache_same_layout(a, a2, llama_moe_cache_switch_on(nullptr)));
    CHECK(!llama_moe_cache_same_layout(a, b, llama_moe_cache_switch_on(nullptr)));
    // switch on: only the expert count may differ
    CHECK(llama_moe_cache_same_layout(a, b, true));
    CHECK(!llama_moe_cache_same_layout(a, r, true));
    CHECK(!llama_moe_cache_same_layout(a, t, true));
    ggml_free(ctx);

    struct pack_group { int32_t id; int32_t max_slots_cap; size_t slot_bytes; };
    auto cost = [](const pack_group & g, int32_t n) { return g.slot_bytes * (size_t) n; };
    // group 2 has no slots (dropped), group 3 is on another device: neither may change or count against the budget
    const std::vector<pack_group> groups = { { 0, 10, 100 }, { 0, 4, 100 }, { 0, 8, 10 }, { 1, 8, 10 } };
    std::vector<int32_t> slots = { 2, 2, 0, 1 };
    CHECK(llama_moe_cache_fill_leftover(groups, 0, 750, slots, cost) == 3); // 400 used, 350 left
    CHECK(slots[0] + slots[1] == 7 && slots[2] == 0 && slots[3] == 1);
    CHECK(cost(groups[0], slots[0]) + cost(groups[1], slots[1]) <= 750);
    slots = { 2, 2, 0, 1 };
    CHECK(llama_moe_cache_fill_leftover(groups, 0, 100000, slots, cost) == 10); // stops at every group's expert count
    CHECK(slots[0] == 10 && slots[1] == 4 && slots[2] == 0 && slots[3] == 1);
    slots = { 2, 2, 0, 1 };
    CHECK(llama_moe_cache_fill_leftover(groups, 0, 400, slots, cost) == 0); // budget already used
    CHECK(llama_moe_cache_fill_leftover(groups, 0, 499, slots, cost) == 0); // less than one slot left
    printf("[test_pack_grouping_and_leftover_fill] PASS (switch values, old/merged grouping, budget cap, zero-slot group)\n");
}

int main() {
    test_pack_grouping_and_leftover_fill();
    test_defaults_off();
    test_scan_resistance();
    test_adaptive_target_convergence();
    test_pfprior_floor_preservation();
    test_pfprior_soft_decay();
    test_snapshot_kvtail_and_resident_api();
    test_ghost_removed_on_external_move();
    test_multiuser_verify_not_scan();
    test_tight_pack_hetero_ne2_and_vstage_ring();
    test_arc_vs_lru_mixed_zipf_benchmark();
    test_idle_prefetch_invariants();

    if (n_fail != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", n_fail);
        return 1;
    }
    printf("ALL TESTS PASSED\n");
    return 0;
}
