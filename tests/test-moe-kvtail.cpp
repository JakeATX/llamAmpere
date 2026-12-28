// fork (ING-S1, LLAMA_MOE_KVTAIL): pure checks of the tail-slot accounting and of the slot list operations of a
// give-back / take-again (no model, no GPU). The device is a page map: a read or write of an unmapped page fails.
#include "../src/llama-moe-kvtail.h"
#include "../src/llama-moe-cache.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

// two groups, two banks each, laid out one after the other with an alignment gap, as the cache's VMM buffer
static llama_moe_kvtail make_tail(size_t page, int32_t n0, int32_t n1, int32_t floor0, int32_t floor1, size_t * size) {
    llama_moe_kvtail t;
    t.page = page;
    const int32_t n_pad = 17; // zero + staging + spare
    size_t off = 0;
    const int32_t n[2]     = { n0, n1 };
    const int32_t floor[2] = { floor0, floor1 };
    const size_t  slot[2][2] = { { 3000, 1500 }, { 7001, 333 } };
    for (int ig = 0; ig < 2; ++ig) {
        llama_moe_kvtail_group g;
        g.n_slots = n[ig];
        g.n_pad   = n_pad;
        g.n_floor = floor[ig];
        g.n_live  = n[ig];
        for (int ib = 0; ib < 2; ++ib) {
            g.banks.push_back({ off, slot[ig][ib] });
            off += (size_t) (n[ig] + n_pad)*slot[ig][ib];
            off  = (off + 255)/256*256;
        }
        t.groups.push_back(g);
    }
    *size = off;
    return t;
}

// the pages a set of ranges maps
static std::vector<uint8_t> page_map(const llama_moe_kvtail & t, const std::vector<int32_t> & live, size_t size) {
    std::vector<uint8_t> map((size + t.page - 1)/t.page, 0);
    std::vector<size_t> off, len;
    t.ranges(live, off, len);
    for (size_t i = 0; i < off.size(); ++i) {
        for (size_t p = off[i]/t.page; len[i] > 0 && p <= (off[i] + len[i] - 1)/t.page; ++p) {
            map[p] = 1;
        }
    }
    return map;
}

static size_t count(const std::vector<uint8_t> & map) {
    size_t n = 0;
    for (uint8_t m : map) {
        n += m;
    }
    return n;
}

// every byte of the live slots and of the pad slots of every bank is on a mapped page
static bool live_is_mapped(const llama_moe_kvtail & t, const std::vector<int32_t> & live, const std::vector<uint8_t> & map) {
    for (size_t ig = 0; ig < t.groups.size(); ++ig) {
        const auto & g = t.groups[ig];
        for (const auto & b : g.banks) {
            for (int32_t s = 0; s < g.n_slots + g.n_pad; ++s) {
                if (s >= live[ig] && s < g.n_slots) {
                    continue;
                }
                const size_t first = b.first + (size_t) s*b.second;
                for (size_t p = first/t.page; p <= (first + b.second - 1)/t.page; ++p) {
                    if (!map[p]) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

static void test_accounting() {
    for (size_t page : { (size_t) 4096, (size_t) 65536, (size_t) 2 << 20 }) {
        size_t size = 0;
        llama_moe_kvtail t = make_tail(page, 900, 400, 300, 100, &size);
        CHECK(t.armed());
        const std::vector<int32_t> all = t.live();
        CHECK(t.mapped() == count(page_map(t, all, size))*page);
        CHECK(t.retired() == 0);
        CHECK(t.droppable() == t.mapped() - t.mapped({ 300, 100 }));

        std::mt19937 rng(7);
        size_t prev_freed = 0;
        for (size_t bytes = 1; bytes < size; bytes += 1 + rng() % (size/97)) {
            std::vector<int32_t> out;
            const bool ok = t.plan_drop(bytes, out);
            const auto map = page_map(t, out, size);
            CHECK(t.mapped(out) == count(map)*page);        // the accounting is the page map
            CHECK(live_is_mapped(t, out, map));             // no live or pad slot loses a page
            CHECK(out[0] >= 300 && out[0] <= 900 && out[1] >= 100 && out[1] <= 400);
            const size_t freed = t.mapped() - t.mapped(out);
            CHECK(freed >= prev_freed);                     // monotone in the request
            prev_freed = freed;
            if (ok) {
                CHECK(freed >= bytes);                      // the KV gets what it asked for
            } else {
                CHECK(out[0] == 300 && out[1] == 100);      // short: everything above the floor went
                CHECK(freed < bytes && freed == t.droppable());
            }
        }

        // drop then take again: never more than allowed, and all of it comes back with enough room
        std::vector<int32_t> out;
        CHECK(t.plan_drop(t.droppable()/2, out));
        t.set_live(out);
        CHECK(t.retired() >= t.droppable()/4);
        for (size_t bytes : { (size_t) 0, page, 10*page, t.retired()/2, t.retired(), 2*t.retired() + page }) {
            std::vector<int32_t> up;
            t.plan_grow(bytes, up);
            CHECK(up[0] >= out[0] && up[1] >= out[1] && up[0] <= 900 && up[1] <= 400);
            CHECK(t.mapped(up) - t.mapped() <= bytes);
            if (bytes >= t.retired()) {
                CHECK(up[0] == 900 && up[1] == 400);
            }
        }
    }
    // not armed: nothing to drop, nothing to take
    llama_moe_kvtail off;
    std::vector<int32_t> out;
    CHECK(!off.plan_drop(1 << 20, out) && out.empty());
    CHECK(off.droppable() == 0 && off.retired() == 0);
}

// stand-in for moe_cache_lru: the members the list operations use, and its victim rule for unused slots
struct mini_lru {
    static constexpr int n_class = 8;
    int32_t n_expert = 0, n_slots = 0, empty = 0, n_filled = 0, n_dead = 0;
    std::vector<int32_t *> slot_map;
    std::vector<int32_t> map0;
    std::vector<int32_t> key_of, prev, next;
    std::vector<int8_t>  list_of;
    int32_t head[n_class], tail[n_class];

    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    void init(int32_t n_e, int32_t n_s) {
        n_expert = n_e;
        n_slots  = n_s;
        empty    = n_s;
        map0.assign(n_e, empty);
        slot_map.assign(1, map0.data());
        key_of.assign(n_s, -1);
        prev.resize(n_s);
        next.resize(n_s);
        for (int32_t s = 0; s < n_s; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_s ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_s - 1;
        list_of.assign(n_s, 0);
    }
    void move(int32_t s, int c) { // as moe_cache_lru::move
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) { next[prev[s]] = next[s]; } else { head[from] = next[s]; }
        if (next[s] >= 0) { prev[next[s]] = prev[s]; } else { tail[from] = prev[s]; }
        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) { next[tail[c]] = s; } else { head[c] = s; }
        tail[c] = s;
        list_of[s] = (int8_t) c;
    }
    int32_t victim() const { // the first list with a slot: its least recently used one (an unused slot wins in list 0)
        for (int c = 0; c < n_class; ++c) {
            if (head[c] >= 0) {
                return head[c];
            }
        }
        return -1;
    }
    void put(int32_t e, int c) {
        const int32_t s = victim();
        if (key_of[s] >= 0) {
            map0[key_of[s]] = empty;
        } else {
            n_filled++;
        }
        key_of[s] = e;
        map0[e]   = s;
        move(s, c);
    }
    // list invariants: every slot that is not retired is in exactly one list, links are consistent, counts add up
    bool check(int32_t n_live) const {
        std::vector<int> seen(n_slots, 0);
        int32_t filled = 0;
        for (int c = 0; c < n_class; ++c) {
            int32_t p = -1;
            for (int32_t s = head[c]; s >= 0; p = s, s = next[s]) {
                if (prev[s] != p || list_of[s] != c || seen[s]++) {
                    return false;
                }
            }
            if (tail[c] != p) {
                return false;
            }
        }
        int32_t dead = 0;
        for (int32_t s = 0; s < n_slots; ++s) {
            const bool is_dead = list_of[s] < 0;
            dead += is_dead;
            if (is_dead != (seen[s] == 0) || (is_dead && key_of[s] >= 0) || (s >= n_live) != is_dead) {
                return false;
            }
            if (key_of[s] >= 0) {
                filled++;
                if (map0[key_of[s]] != s) {
                    return false;
                }
            }
        }
        // no expert reads a retired slot: the map only points at live slots that hold that expert
        for (int32_t e = 0; e < n_expert; ++e) {
            if (map0[e] != empty && (map0[e] >= n_live || key_of[map0[e]] != e)) {
                return false;
            }
        }
        return dead == n_dead && filled == n_filled;
    }
};

// a KV that grows and is cut at random against a fixed VRAM budget: the cache gives slots back before the KV maps
// (never both), takes them again after a cut, and no lookup ever lands on a retired slot
static void test_give_back() {
    const size_t page = 4096;
    llama_moe_kvtail t;
    t.page = page;
    llama_moe_kvtail_group g;
    g.n_slots = 512;
    g.n_pad   = 9;
    g.n_floor = 96;
    g.n_live  = 512;
    g.banks   = { { 0, 2500 }, { (size_t) 521*2500 + 60, 1200 } };
    t.groups.push_back(g);

    mini_lru lru;
    lru.init(2048, g.n_slots);
    CHECK(lru.check(512));

    const size_t kv_all  = (size_t) 300*page; // KV records at the full context
    const size_t budget  = t.mapped({ 96 }) + kv_all + 16*page; // fitted at boot: floor cache + whole KV + a margin
    size_t kv = 0;
    // boot state of the loan: the KV tail is unmapped and the cache was sized into it
    {
        std::vector<int32_t> out;
        t.plan_drop(t.mapped() > budget ? t.mapped() - budget : 0, out);
        for (int32_t s = t.groups[0].n_live - 1; s >= out[0]; --s) {
            llama_moe_kvtail_retire(lru, s);
        }
        t.set_live(out);
    }
    std::mt19937 rng(11);
    size_t n_drop = 0, n_grow = 0;
    for (int step = 0; step < 4000; ++step) {
        // decode: route to random experts; misses fill unused slots or evict
        for (int k = 0; k < 8; ++k) {
            const int32_t e = (int32_t) (rng() % 2048);
            if (lru.map0[e] == lru.empty) {
                lru.put(e, (int) (rng() % mini_lru::n_class));
            } else {
                CHECK(lru.map0[e] < t.groups[0].n_live); // a hit reads a mapped slot
                lru.move(lru.map0[e], (int) (rng() % mini_lru::n_class));
            }
        }
        // the KV frontier moves: mostly forward, sometimes a cut (new chat, context shift)
        size_t want = kv;
        if (rng() % 50 == 0) {
            want = (rng() % 4)*kv/4;
        } else {
            want = std::min(kv_all, kv + (rng() % 3)*page);
        }
        if (want > kv) {
            const size_t need = want - kv;
            const size_t free = budget - kv - t.mapped();
            if (free < need) {
                std::vector<int32_t> out;
                CHECK(t.plan_drop(need - free, out)); // the floor was fitted with the whole KV: always enough
                for (int32_t s = t.groups[0].n_live - 1; s >= out[0]; --s) {
                    llama_moe_kvtail_retire(lru, s);
                }
                t.set_live(out);
                n_drop++;
            }
            CHECK(kv + need + t.mapped() <= budget); // the cap holds at the moment the KV maps
            kv = want;
        } else if (want < kv) {
            kv = want;
            std::vector<int32_t> out;
            t.plan_grow(budget - kv - t.mapped(), out);
            for (int32_t s = out[0] - 1; s >= t.groups[0].n_live; --s) {
                llama_moe_kvtail_revive(lru, s);
            }
            n_grow += out[0] > t.groups[0].n_live;
            t.set_live(out);
        }
        CHECK(kv + t.mapped() <= budget);
        CHECK(t.groups[0].n_live >= 96);
        CHECK(lru.n_filled <= t.groups[0].n_live);
        if (step % 16 == 0 || step > 3990) {
            CHECK(lru.check(t.groups[0].n_live));
        }
        // a revived slot is found before any eviction
        if (lru.n_filled < t.groups[0].n_live) {
            const int32_t v = lru.victim();
            CHECK(v >= 0 && lru.key_of[v] < 0 && v < t.groups[0].n_live);
        }
    }
    CHECK(n_drop > 10 && n_grow > 10);
    // retire and revive are idempotent
    const int32_t dead = lru.n_dead;
    llama_moe_kvtail_revive(lru, 0);
    CHECK(lru.n_dead == dead);
    if (t.groups[0].n_live < 512) {
        llama_moe_kvtail_retire(lru, 511);
        CHECK(lru.n_dead == dead);
    }
}

// fork (ING-S1c item 1): the pre-arm planning: offsets as the default allocator lays them out, the slot count of a share,
// and the keep-best move (the hottest experts end below n_live, the retire then drops only colder ones)
static void test_prearm_plan() {
    {
        std::vector<size_t> off;
        size_t total = 0;
        CHECK(llama_moe_kvtail_plan_offsets({ 1000, 0, 4096, 1 }, 512, 1 << 20, off, &total));
        CHECK(off[0] == 0 && off[1] == 0 && off[2] == 1024 && off[3] == 1024 + 4096 && total == 1024 + 4096 + 512);
        CHECK(!llama_moe_kvtail_plan_offsets({ 1000, 1000 }, 512, 1500, off));
        CHECK(llama_moe_kvtail_plan_offsets({}, 512, 0, off) && off.empty());
    }
    {
        // bank bytes of n slots: (n + pad) * slot bytes, padded to 256
        auto gb = [](int32_t n) { return (size_t) ((n + 9)*2500 + 255)/256*256; };
        const int32_t n_slots = 400;
        const size_t  all     = gb(n_slots); // one group: its share is everything
        CHECK(llama_moe_kvtail_count_slots(all, all, 8, n_slots, gb) == n_slots);
        CHECK(llama_moe_kvtail_count_slots(0, all, 8, n_slots, gb) == 8);            // never below n_min
        const int32_t n = llama_moe_kvtail_count_slots(gb(100) + 100, all, 8, n_slots, gb);
        CHECK(n == 100);
        CHECK(llama_moe_kvtail_count_slots(all, all, 500, n_slots, gb) == n_slots); // n_min past n_slots: n_slots
        // monotonic in the bytes
        int32_t last = 0;
        for (size_t b = 0; b <= all; b += all/97) {
            const int32_t c = llama_moe_kvtail_count_slots(b, all, 8, n_slots, gb);
            CHECK(c >= last && gb(c) <= std::max(b, gb(8)));
            last = c;
        }
    }
    std::mt19937 rng(5);
    for (int rep = 0; rep < 200; ++rep) {
        mini_lru lru;
        const int32_t n_slots = 16 + (int32_t) (rng() % 200);
        lru.init(4*n_slots, n_slots);
        const int32_t n_fill = (int32_t) (rng() % (n_slots + 1));
        for (int32_t k = 0; k < n_fill; ++k) {
            int32_t e;
            do { e = (int32_t) (rng() % lru.n_expert); } while (lru.map0[e] != lru.empty);
            lru.put(e, (int) (rng() % mini_lru::n_class));
        }
        std::vector<double> score(n_slots);
        for (auto & x : score) {
            x = (double) (rng() % 1000);
        }
        const int32_t n_live = (int32_t) (rng() % (n_slots + 1));
        // the experts that should stay: the n_live lowest scores (ties by slot), by expert id
        std::vector<std::pair<double, int32_t>> f;
        for (int32_t s = 0; s < n_slots; ++s) {
            if (lru.key_of[s] >= 0) {
                f.push_back({ score[s], s });
            }
        }
        std::sort(f.begin(), f.end());
        std::vector<int32_t> want;
        for (size_t k = 0; k < f.size() && (int32_t) k < n_live; ++k) {
            want.push_back(lru.key_of[f[k].second]);
        }
        llama_moe_kvtail_keep_best(lru, n_live, n_slots, score);
        std::vector<char> is_want(lru.n_expert, 0);
        for (int32_t e : want) {
            is_want[e] = 1;
        }
        for (int32_t s = n_live; s < n_slots; ++s) {
            CHECK(lru.key_of[s] < 0 || !is_want[lru.key_of[s]]); // no kept expert above n_live: the retire drops only colder ones
        }
        for (int32_t s = n_slots - 1; s >= n_live; --s) {
            llama_moe_kvtail_retire(lru, s);
        }
        CHECK(lru.check(n_live));
        for (int32_t e : want) {
            CHECK(lru.map0[e] != lru.empty && lru.map0[e] < n_live);
        }
        CHECK(lru.n_filled == (int32_t) want.size());
    }
}

// [CACHE-PRIOR] the router prior lives in its own buffer, outside the elastic banks: no KVTAIL range may touch it, and the
// bonus derived from residency must drop an expert whose tail slot was retired (the refresh the cache marks dirty)
static void test_cache_prior_kvtail() {
    const size_t page = 4096;
    llama_moe_kvtail t;
    t.page = page;
    llama_moe_kvtail_group g;
    g.n_slots = 64;
    g.n_pad   = 9;
    g.n_floor = 16;
    g.n_live  = 64;
    g.banks   = { { 0, 2500 }, { (size_t) 73*2500 + 60, 1200 } };
    t.groups.push_back(g);
    // the prior tensors of the old layout sat after the last bank: a page past the banks' last range
    const size_t banks_end = g.banks[1].first + (size_t) (g.n_slots + g.n_pad)*g.banks[1].second;
    const size_t prior_off = (banks_end + 255)/256*256;

    mini_lru lru;
    lru.init(256, g.n_slots);
    // fill 40 slots, then the tail expert: it lands above the 16-slot floor (asserted, not assumed)
    for (int32_t e = 0; e < 40; ++e) {
        lru.put(e, 0);
    }
    const int32_t e_tail = 200, e_head = 3;
    lru.put(e_tail, 0);
    const int32_t s_tail = lru.map0[e_tail];
    CHECK(s_tail >= 16 && s_tail < g.n_slots);
    CHECK(lru.map0[e_head] != lru.empty && lru.map0[e_head] < 16);
    auto bonus_of = [&](int32_t e) {
        std::vector<uint8_t> res(256, 0u);
        for (int32_t x = 0; x < 256; ++x) {
            res[x] = lru.map0[x] != lru.empty ? 2u : 0u;
        }
        std::vector<float> b(256, 0.0f);
        llama_moe_cache_prior_fill_bonus(res.data(), 256, 0.08f, 0.03f, b.data());
        return b[e];
    };
    CHECK(bonus_of(e_tail) == 0.08f && bonus_of(e_head) == 0.08f);

    // give back the tail down to the floor: every live range stays below the prior's offset (it is not in the elastic buffer)
    std::vector<int32_t> out;
    t.plan_drop(t.mapped() - t.mapped({ 16 }), out);
    CHECK(out[0] <= s_tail);
    for (int32_t s = t.groups[0].n_live - 1; s >= out[0]; --s) {
        llama_moe_kvtail_retire(lru, s);
    }
    t.set_live(out);
    std::vector<size_t> off, len;
    t.ranges(out, off, len);
    for (size_t i = 0; i < off.size(); ++i) {
        CHECK(off[i] + len[i] <= prior_off);
    }
    // the retired slot's expert reads as not cached: the refreshed bonus is zero, a kept expert keeps its bonus
    CHECK(lru.map0[e_tail] == lru.empty);
    CHECK(bonus_of(e_tail) == 0.0f);
    CHECK(bonus_of(e_head) == 0.08f);
}

// [CACHE-PRIOR] a looped layer's visits share one canonical cache layer: a change to it must reach every visit's prior
static void test_cache_prior_canon_members() {
    // 4 model layers; visit 3 loops back onto layer 1, visit 2 is its own; cold bucket layers (4..7) alias the same way
    const std::vector<int32_t> canon = { 0, 1, 2, 1, 4, 5, 6, 5 };
    const auto m = llama_moe_cache_canon_members(canon);
    CHECK((m[1] == std::vector<int32_t>{ 1, 3 }));
    CHECK((m[5] == std::vector<int32_t>{ 5, 7 }));
    CHECK((m[0] == std::vector<int32_t>{ 0 }) && (m[2] == std::vector<int32_t>{ 2 }));
    CHECK(m[3].empty() && m[7].empty()); // an alias owns no members of its own
}

// [CACHE-PRIOR] uploads are deferred to the next compute's input step: marks made during a compute upload nothing,
// the drain uploads each dirty layer once, `all` uploads every layer, and a second drain is empty
static void test_cache_prior_deferred_drain() {
    std::vector<uint8_t> dirty(6, 0u);
    bool all = false;
    std::vector<int32_t> uploaded;
    auto up = [&](int32_t l) { uploaded.push_back(l); };
    // during a compute: layer 0's callback evicts the expert layer 1 holds; both are marked, nothing is uploaded
    dirty[0] = 1u; dirty[1] = 1u; dirty[1] = 1u;
    CHECK(uploaded.empty());
    CHECK(llama_moe_cache_prior_drain(dirty, all, up) == 2);
    CHECK((uploaded == std::vector<int32_t>{ 0, 1 }));
    uploaded.clear();
    CHECK(llama_moe_cache_prior_drain(dirty, all, up) == 0 && uploaded.empty());
    all = true; // KVTAIL / rounds / RAM eviction
    CHECK(llama_moe_cache_prior_drain(dirty, all, up) == 6 && !all);
    CHECK(llama_moe_cache_prior_drain(dirty, all, up) == 6 - 6 + 0);
}

// the resume after a whole-cache loan to a prompt (prompt_buffers_resize): the give-back skips a suspended cache, so a
// long prompt maps KV records on the VRAM the tail slots had, and the resume then maps every live slot again. When that
// no longer fits the free VRAM the tail slots the KV took are retired first, down to free - margin (as far as the floor
// allows); when it fits nothing changes.
static void test_resume_fit() {
    for (size_t page : { (size_t) 4096, (size_t) 65536, (size_t) 2 << 20 }) {
        size_t size = 0;
        // more slots than test_accounting, so that even at 2 MiB pages the tail above the floor is many pages
        llama_moe_kvtail t = make_tail(page, 9000, 4000, 3000, 1000, &size);
        const std::vector<int32_t> all = t.live();
        const size_t full   = t.mapped();
        const size_t floor  = t.mapped({ 3000, 1000 });
        const size_t margin = 3*page;
        std::vector<int32_t> out;
        CHECK(full > floor + margin + 8*page);

        // the live slots fit the free VRAM: nothing is retired, whatever the margin (the resume maps as before)
        for (size_t free : { full, full + 1, 2*full }) {
            CHECK(!t.plan_resume_fit(free, margin, out));
            CHECK(out == all);
        }

        // the KV took part of the tail while the cache was lent: the live slots no longer fit, so the resume maps at
        // most free - margin, with the fewest slots retired, and no live or pad slot loses a page
        for (size_t took : { (size_t) 1, page, 7*page + 123, (full - floor)/3, full - floor - margin }) {
            const size_t free = full - took;
            CHECK(t.plan_resume_fit(free, margin, out));
            const auto map = page_map(t, out, size);
            CHECK(t.mapped(out) <= free - margin);
            CHECK(t.mapped(out) == count(map)*page);
            CHECK(live_is_mapped(t, out, map));
            CHECK(out[0] >= 3000 && out[0] <= 9000 && out[1] >= 1000 && out[1] <= 4000);
            std::vector<int32_t> drop;
            CHECK(t.plan_drop(full - (free - margin), drop) && drop == out); // the same choice as a decode give-back
        }

        // less free VRAM than the floor (or a margin larger than the free VRAM): everything above the floor goes, the
        // resume maps the floor and its own fallback decides what happens next
        for (size_t free : { floor, floor/2, (size_t) 0 }) {
            CHECK(t.plan_resume_fit(free, margin, out));
            CHECK(out[0] == 3000 && out[1] == 1000);
        }
        CHECK(t.plan_resume_fit(full - 1, full, out));
        CHECK(out[0] == 3000 && out[1] == 1000);

        // a grown loan whose fit reached the floor is no longer grown (the floor is the boot size: kvtail_arm(boot)),
        // one that kept slots above the floor still is, and a loan that was not grown never becomes grown
        CHECK(t.plan_resume_fit(floor/2, margin, out));
        CHECK(!llama_moe_kvtail_still_grown(true, t.mapped(out), floor));
        CHECK(t.plan_resume_fit(full - page, margin, out));
        CHECK(llama_moe_kvtail_still_grown(true, t.mapped(out), floor));
        CHECK(!llama_moe_kvtail_still_grown(false, t.mapped(out), 0));

        // already at the floor and still over: nothing left to retire
        t.set_live({ 3000, 1000 });
        CHECK(!t.plan_resume_fit(floor/2, margin, out));
        CHECK(out[0] == 3000 && out[1] == 1000);
    }
    // not armed: nothing to plan
    llama_moe_kvtail off;
    std::vector<int32_t> out;
    CHECK(!off.plan_resume_fit(0, 0, out) && out.empty());
}

// stand-in for llama_moe_cache in the step before the resume: the tail accounting only, size() = the live bytes
struct mini_cache {
    llama_moe_kvtail t;
    bool susp = true;
    bool part = false;
    int  n_fit = 0;
    bool   kvtail_armed() const { return t.armed(); }
    bool   suspended() const { return susp; }
    bool   partial() const { return part; }
    size_t kvtail_live_bytes() const { return t.armed() ? t.mapped() : 0; }
    size_t size() const { return t.mapped(); }
    size_t kvtail_fit_suspended(size_t free, size_t margin) {
        n_fit++;
        std::vector<int32_t> out;
        if (!t.armed() || !susp || part || !t.plan_resume_fit(free, margin, out)) {
            return 0;
        }
        const size_t before = t.mapped();
        t.set_live(out);
        return before - t.mapped();
    }
};

// llama_moe_kvtail_fit_before_resume(), as prompt_buffers_resize() runs it before every resume: the fit and the grown
// loan state it hands back (published as ink_loan_grown)
static void test_fit_before_resume() {
    const size_t page = 65536;
    size_t size = 0;
    const llama_moe_kvtail base = make_tail(page, 9000, 4000, 3000, 1000, &size);
    const size_t full   = base.mapped();
    const size_t boot   = base.mapped({ 3000, 1000 }); // kvtail_arm(boot): the floor is the boot size
    const size_t margin = 3*page;
    int n_free = 0;
    auto free_of = [&](size_t v) { return [&n_free, v]() { n_free++; return v; }; };

    {   // fits: nothing retired, a grown loan stays grown
        mini_cache c; c.t = base;
        bool grown = true;
        const auto r = llama_moe_kvtail_fit_before_resume(c, free_of(full), margin, boot, grown);
        CHECK(!r.over && r.retired == 0 && c.n_fit == 0 && grown && c.size() == full);
    }
    {   // the KV took a little of the tail: retired down to free - margin, still above the boot size: still grown
        mini_cache c; c.t = base;
        bool grown = true;
        const auto r = llama_moe_kvtail_fit_before_resume(c, free_of(full - page), margin, boot, grown);
        CHECK(r.over && r.live == full && r.free == full - page && r.retired > 0);
        CHECK(c.size() <= full - page - margin && c.size() > boot);
        CHECK(grown);
    }
    {   // less free VRAM than the boot size: the fit reaches the floor, the loan is no longer grown
        mini_cache c; c.t = base;
        bool grown = true;
        const auto r = llama_moe_kvtail_fit_before_resume(c, free_of(boot/2), margin, boot, grown);
        CHECK(r.over && r.retired == full - boot && c.size() == boot);
        CHECK(!grown);
    }
    {   // a loan that was not grown (LLAMA_INK_CACHE_LOAN=0: nothing is ever grown) stays not grown
        mini_cache c; c.t = base;
        bool grown = false;
        const auto r = llama_moe_kvtail_fit_before_resume(c, free_of(full - page), margin, boot, grown);
        CHECK(r.over && !grown);
    }
    {   // not suspended, a partial loan, or no tail: the step does nothing and reads no free VRAM
        n_free = 0;
        mini_cache a; a.t = base; a.susp = false;
        mini_cache b; b.t = base; b.part = true;
        mini_cache o;
        for (mini_cache * c : { &a, &b, &o }) {
            bool grown = true;
            const auto r = llama_moe_kvtail_fit_before_resume(*c, free_of(0), margin, boot, grown);
            CHECK(!r.over && r.retired == 0 && c->n_fit == 0 && grown);
        }
        CHECK(n_free == 0);
        CHECK(a.size() == full && b.size() == full);
    }
}

int main() {
    test_cache_prior_deferred_drain();
    test_cache_prior_kvtail();
    test_cache_prior_canon_members();
    test_accounting();
    test_give_back();
    test_prearm_plan();
    test_resume_fit();
    test_fit_before_resume();
    if (n_fail) {
        fprintf(stderr, "test-moe-kvtail: %d FAILED\n", n_fail);
        return 1;
    }
    fprintf(stderr, "test-moe-kvtail: OK\n");
    return 0;
}
