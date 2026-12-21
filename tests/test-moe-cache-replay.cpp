// fork (EXPTRACE-REPLAY): CPU checks of the MCT1 reader and the expert-cache replay (tools/moe-cache-replay)
//   - reader: header fields and records round-trip; bad magic, cut header and cut record are rejected; append checks the header
//   - slot count from MiB = the ctor's linear growth (brute force), uncached below one token's experts
//   - replay = moe_cache_lru driven by hand on the same lookups (hits, misses, uploads), deterministic across runs
//   - max_batch bypass, CPU share (misses on the CPU, fewer uploads), PFPRIOR floor (keep share, hot experts survive a scan),
//     soft-decay availability, ARC and NEXTPF run and keep the counts consistent
#include "moe-cache-replay.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

struct lookup {
    int32_t il;
    int32_t n_used;
    std::vector<int32_t> ids;
};

// writes the layout of write_trace_header() / write_trace() in src/llama-moe-cache.cpp
static void write_mct(const std::string & path, uint32_t n_layer, uint32_t n_used, uint32_t n_expert, const std::vector<int32_t> & layers,
        const std::vector<uint64_t> & nb2, uint64_t align, const std::vector<lookup> & recs, size_t cut = 0) {
    std::vector<char> buf;
    auto put = [&](const void * p, size_t n) { buf.insert(buf.end(), (const char *) p, (const char *) p + n); };
    auto u32 = [&](uint32_t v) { put(&v, 4); };
    auto u64 = [&](uint64_t v) { put(&v, 8); };
    auto f64 = [&](double v) { put(&v, 8); };
    put("MCT1", 4);
    u32(n_layer);
    u32(n_used);
    u32(1);
    u32(0);
    u32(n_expert);
    u32((uint32_t) layers.size());
    for (int32_t il : layers) {
        u32((uint32_t) il);
    }
    f64(1.0);
    f64(1.0);
    uint64_t eb = 0;
    for (uint64_t x : nb2) {
        eb += x;
    }
    u64(eb * n_expert * layers.size());
    u64(eb * n_expert * layers.size());
    u64(align);
    u32((uint32_t) nb2.size());
    for (uint64_t x : nb2) {
        u64(x);
    }
    for (const lookup & r : recs) {
        const int32_t rec[3] = { r.il, r.n_used, (int32_t) r.ids.size() };
        put(rec, sizeof(rec));
        put(r.ids.data(), r.ids.size() * 4);
    }
    if (cut > 0 && cut < buf.size()) {
        buf.resize(buf.size() - cut);
    }
    FILE * f = fopen(path.c_str(), "wb");
    CHECK(f != nullptr);
    if (f) {
        fwrite(buf.data(), 1, buf.size(), f);
        fclose(f);
    }
}

// Zipf-like routing with drift: a token picks n_used distinct experts; the hot set rotates every `phase` tokens
static std::vector<lookup> make_lookups(int n_tok, const std::vector<int32_t> & layers, int n_expert, int n_used, uint32_t seed,
        int phase = 400, int every_multi = 0, int multi_rows = 4) {
    std::mt19937 rng(seed);
    std::vector<lookup> out;
    std::vector<double> w(n_expert);
    for (int e = 0; e < n_expert; ++e) {
        w[e] = 1.0 / std::pow(1.0 + e, 1.1);
    }
    for (int t = 0; t < n_tok; ++t) {
        const int rows = every_multi > 0 && t % every_multi == every_multi - 1 ? multi_rows : 1;
        for (int32_t il : layers) {
            lookup r { il, n_used, {} };
            for (int row = 0; row < rows; ++row) {
                std::discrete_distribution<int> d(w.begin(), w.end());
                std::vector<int32_t> pick;
                while ((int) pick.size() < n_used) {
                    const int32_t e = (int32_t) ((d(rng) + il * 7 + (t / phase) * 13) % n_expert);
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) {
                        pick.push_back(e);
                    }
                }
                r.ids.insert(r.ids.end(), pick.begin(), pick.end());
            }
            out.push_back(std::move(r));
        }
    }
    return out;
}

// writes the layout of write_trace_scores() in src/llama-moe-cache.cpp: per record i32 layer, rows, scores per row, f32 scores;
// the recorded ids get the top scores in pick order, a <= 8-row lookup has scores, a larger one none. bad_rec: a record whose
// first row scores do not rank its ids first; layer_off: a wrong layer in record 0; drop: records left out at the end
static void write_mcs(const std::string & path, uint32_t n_layer, int n_expert, const std::vector<lookup> & recs, uint32_t seed,
        int bad_rec = -1, int layer_off = 0, size_t drop = 0) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<char> buf;
    auto put = [&](const void * p, size_t n) { buf.insert(buf.end(), (const char *) p, (const char *) p + n); };
    put("MCS1", 4);
    put(&n_layer, 4);
    for (size_t i = 0; i + drop < recs.size(); ++i) {
        const lookup & r = recs[i];
        const int32_t rows = (int32_t) (r.ids.size() / r.n_used);
        const int32_t n_sc = rows <= 8 ? n_expert : 0;
        const int32_t rec[3] = { r.il + (i == 0 ? layer_off : 0), rows, n_sc };
        put(rec, sizeof(rec));
        for (int32_t t = 0; t < rows && n_sc > 0; ++t) {
            std::vector<float> sc(n_expert);
            for (float & v : sc) {
                v = u(rng);
            }
            for (int32_t j = 0; j < r.n_used; ++j) {
                sc[r.ids[t * r.n_used + j]] = 2.0f - 0.01f * j;
            }
            if ((int) i == bad_rec && t == 0) {
                sc[r.ids[0]] = -1.0f;
            }
            put(sc.data(), sc.size() * 4);
        }
    }
    FILE * f = fopen(path.c_str(), "wb");
    CHECK(f != nullptr);
    if (f) {
        fwrite(buf.data(), 1, buf.size(), f);
        fclose(f);
    }
}

// the same lookups through moe_cache_lru by hand (no CPU share, no prior)
static void by_hand(const std::vector<lookup> & recs, uint32_t n_layer, const std::vector<int32_t> & layers, int32_t n_expert,
        int32_t n_slots, uint64_t expert_bytes, uint64_t & hits, uint64_t & misses, uint64_t & bytes, bool arc = false) {
    moe_cache_lru lru;
    lru.init((int32_t) n_layer, n_expert, n_slots);
    std::vector<std::vector<int32_t>> maps(n_layer);
    for (int32_t il : layers) {
        maps[il].assign(n_expert, lru.empty);
        lru.slot_map[il] = maps[il].data();
    }
    if (arc) {
        lru.set_arc(true);
    }
    std::vector<moe_cache_lru::fill> fills, cpu;
    auto no_cpu = [](size_t) { return (size_t) 0; };
    hits = misses = bytes = 0;
    for (const lookup & r : recs) {
        const int64_t n_tok = (int64_t) r.ids.size() / r.n_used;
        if (n_tok > 32) {
            continue;
        }
        size_t n_hit = 0;
        CHECK(lru.plan(r.il, r.ids.data(), r.ids.size(), n_tok, r.n_used, 0, no_cpu, fills, cpu, n_hit, true, 0, nullptr, nullptr));
        if (r.ids.size() <= (size_t) 8 * r.n_used) {
            hits   += n_hit;
            misses += fills.size();
            bytes  += fills.size() * expert_bytes;
        }
    }
    CHECK(lru.verify_invariants());
}

int main() {
    std::string dir = "/tmp";
    for (const char * v : { "TMPDIR", "TEMP", "TMP" }) {
        const char * t = getenv(v);
        if (t && t[0]) {
            dir = t;
            break;
        }
    }
    const std::string path = dir + "/test-moe-cache-replay-" + std::to_string(std::random_device{}()) + ".mct";
    const uint32_t n_layer = 6, n_used = 4, n_expert = 64;
    const std::vector<int32_t> layers = { 1, 2, 4, 5 }; // layers 0 and 3 are dense (not in the group)
    const std::vector<uint64_t> nb2 = { 1000, 2000 };
    const uint64_t eb = 3000;

    // reader round trip, with 4-row lookups every 50 tokens and one 64-row prompt chunk (over max_batch)
    std::vector<lookup> recs = make_lookups(3000, layers, n_expert, n_used, 1, 400, 50);
    {
        std::vector<lookup> chunk = make_lookups(64, layers, n_expert, n_used, 9);
        lookup big { layers[0], (int32_t) n_used, {} };
        for (const lookup & r : chunk) {
            if (r.il == layers[0]) {
                big.ids.insert(big.ids.end(), r.ids.begin(), r.ids.end());
            }
        }
        recs.insert(recs.begin() + 40, big);
    }
    write_mct(path, n_layer, n_used, n_expert, layers, nb2, 128, recs);
    mct_trace tr;
    std::string err;
    CHECK(mct_read(path, tr, err));
    CHECK(tr.n_layer == n_layer && tr.n_expert_used == n_used && tr.groups.size() == 1);
    CHECK(tr.groups[0].layers == layers && tr.groups[0].n_expert == n_expert && tr.groups[0].expert_bytes == eb && tr.groups[0].alignment == 128);
    CHECK(tr.recs.size() == recs.size());
    bool same = tr.recs.size() == recs.size();
    for (size_t i = 0; same && i < recs.size(); ++i) {
        same = tr.recs[i].il == recs[i].il && tr.recs[i].n_ids == recs[i].ids.size() &&
               std::equal(recs[i].ids.begin(), recs[i].ids.end(), tr.ids.begin() + tr.recs[i].off);
    }
    CHECK(same);

    // rejected inputs
    {
        mct_trace t2;
        const std::string p2 = path + ".cut";
        write_mct(p2, n_layer, n_used, n_expert, layers, nb2, 128, recs, 6);
        CHECK(!mct_read(p2, t2, err) && err.find("truncated") != std::string::npos);
        write_mct(p2, n_layer, n_used, n_expert, layers, nb2, 128, {}, 0);
        CHECK(mct_read(p2, t2, err) && t2.recs.empty());
        FILE * f = fopen(p2.c_str(), "wb");
        fwrite("MCT2", 1, 4, f);
        fclose(f);
        CHECK(!mct_read(p2, t2, err));
        f = fopen(p2.c_str(), "wb");
        fwrite("MCT1\x06\x00", 1, 6, f);
        fclose(f);
        CHECK(!mct_read(p2, t2, err));
        // append: same header passes, another expert count fails
        mct_trace t3;
        CHECK(mct_read(path, t3, err));
        CHECK(mct_read(path, t3, err, true) && t3.recs.size() == 2 * recs.size() && t3.file_start.size() == 2);
        write_mct(p2, n_layer, n_used, 32, layers, nb2, 128, {}, 0);
        CHECK(!mct_read(p2, t3, err, true));
        remove(p2.c_str());
    }

    // slot count from MiB = linear growth of the ctor
    for (double mib : { 0.0, 0.001, 0.01, 0.05, 0.2, 0.5, 1.0, 10.0 }) {
        const mct_group & g = tr.groups[0];
        const size_t budget = (size_t) (mib * 1024.0 * 1024.0);
        auto alloc = [&](int64_t n, int32_t extra) {
            uint64_t res = 0;
            for (uint64_t x : g.nb2) {
                res += (x * (n + extra + 1) + 127) / 128 * 128;
            }
            return res;
        };
        for (int32_t extra : { 0, 4 }) {
            int64_t n = 0;
            const int64_t max_slots = (int64_t) g.layers.size() * g.n_expert;
            while (n < max_slots && alloc(n + 1, extra) <= budget) {
                n++;
            }
            const int32_t want = n >= (int64_t) n_used ? (int32_t) n : 0;
            CHECK(mct_slots_for_mib(g, mib, extra, n_used) == want);
        }
    }

    // replay = moe_cache_lru by hand
    const int32_t S = 64; // a quarter of the 256 cached experts
    for (bool arc : { false, true }) {
        mct_config c;
        c.slots = S;
        c.arc = arc;
        mct_result r1, r2;
        CHECK(mct_replayer(tr, c).run(r1, err));
        CHECK(mct_replayer(tr, c).run(r2, err));
        uint64_t h, m, b;
        by_hand(recs, n_layer, layers, n_expert, S, eb, h, m, b, arc);
        CHECK(r1.small.hits == h && r1.small.misses == m && r1.small.bytes == b);
        CHECK(r1.small.hits == r2.small.hits && r1.small.misses == r2.small.misses && r1.small.copies == r2.small.copies);
        CHECK(r1.bypassed == 1);            // the 64-row chunk (max_batch 32)
        CHECK(r1.tokens_small == 3000 - 3000 / 50 + 3000 / 50 * 4); // the 64-row chunk counts as a large lookup
        CHECK(r1.tokens_large == 64);
        CHECK(r1.small.copies > 0 && r1.small.copies <= r1.small.misses * nb2.size());
        CHECK(r1.small.hits > 0 && r1.small.misses > 0);
        fprintf(stderr, "%s: slots %d hits %llu misses %llu (%.1f%%) copies %llu\n", arc ? "arc" : "classlru", S,
                (unsigned long long) r1.small.hits, (unsigned long long) r1.small.misses,
                100.0 * r1.small.hits / (r1.small.hits + r1.small.misses), (unsigned long long) r1.small.copies);
    }
    // more slots, more hits (monotone on this trace); every expert cached: only cold misses
    {
        uint64_t prev = 0;
        for (int32_t s : { 16, 32, 64, 128, 256 }) {
            mct_config c;
            c.slots = s;
            mct_result r;
            CHECK(mct_replayer(tr, c).run(r, err));
            CHECK(r.small.hits >= prev);
            prev = r.small.hits;
            if (s == 256) {
                CHECK(r.small.misses <= (uint64_t) layers.size() * n_expert);
            }
        }
        mct_config c;
        c.slots = 2; // below one token's experts: the group is not cached
        mct_result r;
        CHECK(mct_replayer(tr, c).run(r, err));
        CHECK(r.n_slots[0] == 0 && r.small.lookups == 0);
        c = {};
        c.slots = S;
        c.max_batch = 2; // the 4-row lookups bypass too
        CHECK(mct_replayer(tr, c).run(r, err));
        CHECK(r.bypassed == 1 + 3000 / 50 * layers.size());
        c = {};
        c.slots = S;
        c.skip_tokens = 1000;
        mct_result rs, rf;
        CHECK(mct_replayer(tr, c).run(rs, err));
        c.skip_tokens = 0;
        CHECK(mct_replayer(tr, c).run(rf, err));
        CHECK(rs.tokens_small < rf.tokens_small && rs.small.lookups < rf.small.lookups && rs.small.lookups > 0);
    }

    // CPU share: half the misses once full go to the CPU (zero slots), uploads drop, total lookups unchanged
    {
        mct_config c;
        c.slots = S;
        mct_result r0, r1;
        CHECK(mct_replayer(tr, c).run(r0, err));
        c.cpu_share = 0.5f;
        CHECK(mct_replayer(tr, c).run(r1, err));
        CHECK(r1.small.cpu > 0 && r1.small.bytes < r0.small.bytes);
        CHECK(r1.small.hits + r1.small.misses == r0.small.hits + r0.small.misses);
    }

    // PFPRIOR: rank the experts that are hot in the first phase; a long run of other experts (a scan) then must not evict the
    // floor-ranked ones, so they hit when the first phase's routing comes back
    {
        const std::string pp = path + ".prior";
        std::vector<lookup> a = make_lookups(40, layers, n_expert, n_used, 3, 100000);      // phase A: short, the hot experts gain a low class
        std::vector<lookup> b = make_lookups(600, layers, n_expert, n_used, 4, 100000);     // phase B: shifted hot set
        for (lookup & r : b) {
            for (int32_t & e : r.ids) {
                e = (e + 32) % n_expert;
            }
        }
        std::vector<lookup> seq = a;
        seq.insert(seq.end(), b.begin(), b.end());
        std::vector<lookup> a2 = make_lookups(600, layers, n_expert, n_used, 5, 100000);
        seq.insert(seq.end(), a2.begin(), a2.end());
        const std::string p3 = path + ".ab";
        write_mct(p3, n_layer, n_used, n_expert, layers, nb2, 128, seq);
        mct_trace t3;
        CHECK(mct_read(p3, t3, err));
        FILE * f = fopen(pp.c_str(), "w");
        fprintf(f, "# layer expert count\n");
        for (int32_t il : layers) {
            for (int e = 0; e < 24; ++e) {
                fprintf(f, "%d %d %d\n", il, (e + il * 7) % n_expert, 1000 - e);
            }
        }
        fclose(f);
        mct_config c;
        c.slots = 48;
        c.skip_tokens = 640; // score the return of phase A only
        mct_result rn, rp;
        CHECK(mct_replayer(t3, c).run(rn, err));
        c.prior_path = pp;
        c.prior_keep = 0.5;
        CHECK(mct_replayer(t3, c).run(rp, err));
        CHECK(rp.prior_floor[0] == 24);
        CHECK(rp.small.hits > rn.small.hits);
        fprintf(stderr, "prior: phase A return hit rate %.1f%% without, %.1f%% with the floor (keep 0.5)\n",
                100.0 * rn.small.hits / (rn.small.hits + rn.small.misses), 100.0 * rp.small.hits / (rp.small.hits + rp.small.misses));
        // keep 0: ranking ignored; a bad line: prior off (as prior_load)
        c.prior_keep = 0.0;
        mct_result rk;
        CHECK(mct_replayer(t3, c).run(rk, err));
        CHECK(rk.small.hits == rn.small.hits && rk.prior_floor[0] == 0);
        f = fopen(pp.c_str(), "a");
        fprintf(f, "1 2 x\n");
        fclose(f);
        c.prior_keep = 0.5;
        CHECK(mct_replayer(t3, c).run(rk, err));
        CHECK(rk.small.hits == rn.small.hits && rk.warn.find("prior off") != std::string::npos);
        // soft decay: works where the build has it, a clear error otherwise
        f = fopen(pp.c_str(), "w");
        for (int32_t il : layers) {
            for (int e = 0; e < 24; ++e) {
                fprintf(f, "%d %d %d\n", il, (e + il * 7) % n_expert, 1000 - e);
            }
        }
        fclose(f);
        moe_cache_lru probe;
        const bool has_soft = mct_set_soft_mult(probe, 4.0f, 0);
        c.prior_soft_mult = 4.0f;
        mct_result rsft;
        const bool ok = mct_replayer(t3, c).run(rsft, err);
        CHECK(ok == has_soft);
        if (!has_soft) {
            CHECK(err.find("soft-decay") != std::string::npos);
        }
        fprintf(stderr, "soft-decay prior in this build: %s\n", has_soft ? "yes" : "no");
        // CPU share turns the prior off (prior_load does)
        c.prior_soft_mult = 1.0f;
        c.cpu_share = 0.25f;
        CHECK(mct_replayer(t3, c).run(rk, err));
        CHECK(rk.prior_floor[0] == 0 && rk.warn.find("CPU share") != std::string::npos);
        remove(pp.c_str());
        remove(p3.c_str());
    }

    // NEXTPF: uploads ahead, counts stay consistent, and some prefetched experts are used
    {
        mct_config c;
        c.slots = S;
        c.nextpf = 8;
        mct_result r, r0;
        CHECK(mct_replayer(tr, c).run(r, err));
        c.nextpf = 0;
        CHECK(mct_replayer(tr, c).run(r0, err));
        CHECK(r.pf_experts > 0 && r.pf_used <= r.pf_experts);
        CHECK(r.small.hits + r.small.misses == r0.small.hits + r0.small.misses);
        fprintf(stderr, "nextpf 8: %llu prefetched, %llu used; demand misses %llu vs %llu without\n", (unsigned long long) r.pf_experts,
                (unsigned long long) r.pf_used, (unsigned long long) r.small.misses, (unsigned long long) r0.small.misses);
    }

    // reset per file: two copies of the trace replay as two cold starts
    {
        mct_trace t2;
        CHECK(mct_read(path, t2, err));
        CHECK(mct_read(path, t2, err, true));
        mct_config c;
        c.slots = S;
        mct_result one, two, sess;
        CHECK(mct_replayer(tr, c).run(one, err));
        c.reset_per_file = true;
        CHECK(mct_replayer(t2, c).run(two, err));
        CHECK(two.small.hits == 2 * one.small.hits && two.small.misses == 2 * one.small.misses);
        c.nextpf = 8; // per-file NEXTPF counters add up over the predictor restarts
        mct_result pf1, pf2;
        CHECK(mct_replayer(tr, c).run(pf1, err));
        CHECK(mct_replayer(t2, c).run(pf2, err));
        CHECK(pf2.pf_experts == 2 * pf1.pf_experts && pf2.pf_used == 2 * pf1.pf_used && pf1.pf_experts > 0);
        c.nextpf = 0;
        c.reset_per_file = false;
        CHECK(mct_replayer(t2, c).run(sess, err));
        CHECK(sess.small.misses != two.small.misses); // the cache state carries into the second file (the hot set drifts, so not fewer)
    }

    // an expert id outside the group is rejected by the reader (no out-of-range slot map or prefetch writes)
    {
        std::vector<lookup> bad = make_lookups(5, layers, n_expert, n_used, 3);
        bad[7].ids[1] = (int32_t) n_expert;
        const std::string pb = path + ".badid";
        write_mct(pb, n_layer, n_used, n_expert, layers, nb2, 128, bad);
        mct_trace tb;
        CHECK(!mct_read(pb, tb, err) && err.find("expert id") != std::string::npos);
        bad[7].ids[1] = -1;
        write_mct(pb, n_layer, n_used, n_expert, layers, nb2, 128, bad);
        mct_trace tb2;
        CHECK(!mct_read(pb, tb2, err));
        remove(pb.c_str());
    }

    // score traces (LLAMA_MOE_CACHE_TRACE_SCORES) and the decode router bias replay
    {
        const std::string sp = path + ".mcs";
        write_mcs(sp, n_layer, n_expert, recs, 5);
        mct_trace ts;
        CHECK(mct_read(path, ts, err));
        CHECK(mct_read_scores(sp, ts, 0, err));
        CHECK(ts.score_off.size() == ts.recs.size() && ts.score_off[40] < 0); // the 64-row chunk has no scores
        mct_config c;
        c.slots = S;
        mct_result plain, sc0, big, prot;
        CHECK(mct_replayer(tr, c).run(plain, err));
        CHECK(mct_replayer(ts, c).run(sc0, err)); // scores, no bias: the recorded routing
        CHECK(sc0.small.hits == plain.small.hits && sc0.small.misses == plain.small.misses);
        CHECK(sc0.score_rows > 0 && sc0.score_rows_match == sc0.score_rows && sc0.bias_rows == 0);
        CHECK(sc0.score_rows == (3000 - 3000 / 50 + 3000 / 50 * 4) * layers.size());
        c.prior_bonus = 100.0f; // every resident expert wins: the routes follow the cache
        CHECK(mct_replayer(ts, c).run(big, err));
        CHECK(big.bias_rows == sc0.score_rows && big.routes_changed > 0);
        CHECK(big.small.hits > plain.small.hits);
        // (hits + misses count distinct experts per lookup, which the new routes change)
        CHECK((double) big.small.hits / (big.small.hits + big.small.misses) > 0.95);
        c.protect_top = (int32_t) n_used - 1; // only the last pick may move
        CHECK(mct_replayer(ts, c).run(prot, err));
        CHECK(prot.routes_changed > 0 && prot.routes_changed <= prot.bias_rows);
        CHECK(prot.routes_changed < big.routes_changed);
        c.protect_top = (int32_t) n_used; // the server turns the prior off
        CHECK(!mct_replayer(ts, c).run(prot, err));
        c.protect_top = 0;
        mct_result nos;
        CHECK(!mct_replayer(tr, c).run(nos, err) && err.find("score trace") != std::string::npos); // bias without scores
        c.nextpf = 8;
        CHECK(!mct_replayer(ts, c).run(nos, err)); // NEXTPF is off with the prior in the server
        c.nextpf = 0;
        c.prior_bonus = 0.0f;
        // a stale score row is caught by the top-k check
        write_mcs(sp, n_layer, n_expert, recs, 5, 7);
        mct_trace tb;
        CHECK(mct_read(path, tb, err) && mct_read_scores(sp, tb, 0, err));
        mct_result rb;
        CHECK(mct_replayer(tb, c).run(rb, err));
        CHECK(rb.score_rows_match + 1 == rb.score_rows);
        // a wrong layer, a cut file, a second file without a trace
        write_mcs(sp, n_layer, n_expert, recs, 5, -1, 1);
        mct_trace tl;
        CHECK(mct_read(path, tl, err) && !mct_read_scores(sp, tl, 0, err) && err.find("does not match") != std::string::npos);
        write_mcs(sp, n_layer, n_expert, recs, 5, -1, 0, 3);
        mct_trace tc;
        CHECK(mct_read(path, tc, err) && !mct_read_scores(sp, tc, 0, err) && err.find("no score record") != std::string::npos);
        CHECK(!mct_read_scores(sp, tc, 1, err));
        remove(sp.c_str());
    }

    remove(path.c_str());
    if (n_fail == 0) {
        printf("test-moe-cache-replay: ALL TESTS PASSED\n");
        return 0;
    }
    printf("test-moe-cache-replay: %d FAILED\n", n_fail);
    return 1;
}
