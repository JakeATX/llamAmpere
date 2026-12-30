// fork (UBSTEP): pure checks of the dynamic ub fine rungs and the topped-up KV loan plan (no model, no GPU)
#include "../src/llama-ub-step.h"

#include <cstdio>
#include <vector>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); n_fail++; } } while (0)

static constexpr size_t MiB = 1048576;

int main() {
    // rungs: base halves, fine adds 3/4 steps on 256-row multiples, never below the floor
    CHECK(llama_ub_step_next(4096, 512, false) == 2048);
    CHECK(llama_ub_step_next(1024, 512, false) == 512);
    {
        const uint32_t want[] = { 3072, 2048, 1536, 1024, 768, 512 };
        uint32_t r = 4096;
        for (uint32_t w : want) {
            r = llama_ub_step_next(r, 512, true);
            CHECK(r == w);
        }
        CHECK(llama_ub_step_next(512, 512, true) == 512);
    }
    CHECK(llama_ub_step_next(3000, 512, true) == 2048);
    CHECK(llama_ub_step_next(8192, 512, true) == 6144);
    CHECK(llama_ub_step_next(768, 256, true) == 512);
    CHECK(llama_ub_step_next(512, 256, true) == 256);   // 384 is not a 256 multiple
    CHECK(llama_ub_step_next(1024, 1000, true) == 1000); // floor wins
    // LLAMA_UB_STEP_MID on the failure path: its floor stays 256, and from 768 rows it must reach 512, never 384
    CHECK(llama_ub_step_next(llama_ub_step_next(1024, 256, true), 256, true) == 512);

    // HOME 24ink -ub 4096 262K case (11-26): 1024 rung compute ~1393 MiB, 8 SJ-KVaRN tails of ~230.5 MiB each
    // (2015 groups, 292 guarded, 4 x 35,073 B records). The base loan tries 116 MiB chunks (bytes/12): one per tail,
    // 8 of 14 -> declined although 1,844 MiB is loanable. The plan fits 2 chunks per tail with no owned memory.
    const size_t align = 128;
    const size_t tail = (size_t) (2015 - 292) * 4 * 35073;
    std::vector<size_t> tails(8, tail - tail % align);
    {
        const size_t bytes = 1393 * MiB;
        const size_t largest = 75 * MiB;
        const auto p = llama_ub_loan_plan(bytes, largest, align, tails, 0);
        CHECK(p.ok);
        CHECK(p.n_owned == 0);
        CHECK(p.n_kv == p.n_total);
        CHECK(p.n_total <= 16);
        CHECK(p.chunk * (p.n_total - 2) >= bytes);
        CHECK(p.kv_bytes > bytes);
        // base chunk (bytes/12 padded) holds one per tail: the decline the base hit
        const size_t base_chunk = llama_ub_align_up(bytes / 12, align);
        CHECK(tail / base_chunk == 1);
    }
    {
        // 2048 rung (~3240 MiB): more than the KV tails; owned top-up within budget 2504-1140 MiB
        const size_t bytes = 3240 * MiB;
        const auto none = llama_ub_loan_plan(bytes, 150 * MiB, align, tails, 0);
        CHECK(!none.ok);
        const auto p = llama_ub_loan_plan(bytes, 150 * MiB, align, tails, (2504 - 1140) * MiB);
        if (p.ok) {
            CHECK(p.n_owned * p.chunk <= (2504 - 1140) * MiB);
            CHECK(p.chunk * (p.n_total - 2) >= bytes);
        }
        // 1536 rung (~2300 MiB) must fit with a top-up
        const auto q = llama_ub_loan_plan(2300 * MiB, 110 * MiB, align, tails, (2504 - 1140) * MiB);
        CHECK(q.ok);
        CHECK(q.n_owned > 0);
        CHECK(q.n_owned * q.chunk <= (2504 - 1140) * MiB);
        CHECK(q.n_kv <= 16 && q.n_total <= 16);
    }
    {
        // no tails / tensor bigger than every tail / too many chunks
        CHECK(!llama_ub_loan_plan(100 * MiB, 10 * MiB, align, {}, 1000 * MiB).ok);
        const auto big = llama_ub_loan_plan(500 * MiB, 400 * MiB, align, std::vector<size_t>(4, 100 * MiB), 0);
        CHECK(!big.ok);
        // a chunk no smaller than 1.25x the largest tensor
        const auto p = llama_ub_loan_plan(400 * MiB, 80 * MiB, align, std::vector<size_t>(8, 210 * MiB), 0);
        CHECK(p.ok);
        CHECK(p.chunk >= 100 * MiB);
        CHECK(p.chunk % align == 0);
    }
    {
        // one spare chunk (LLAMA_UB_STEP_FINE=2): never more chunks than two spares, payload still covers the compute
        const size_t bytes = 1393 * MiB;
        const auto p2 = llama_ub_loan_plan(bytes, 75 * MiB, align, tails, 0, 16, 2);
        const auto p1 = llama_ub_loan_plan(bytes, 75 * MiB, align, tails, 0, 16, 1);
        CHECK(p1.ok && p2.ok);
        CHECK(p1.n_total <= p2.n_total);
        CHECK(p1.chunk * (p1.n_total - 1) >= bytes);
    }
    {
        // fine error path: floor 512 (or -ub when smaller); every rung reachable from any start is a tested size
        CHECK(llama_ub_fine_floor(256, 4096) == 512);
        CHECK(llama_ub_fine_floor(256, 384) == 384);
        CHECK(llama_ub_fine_floor(1024, 4096) == 1024);
        const uint32_t ok[] = { 4096, 3072, 2048, 1536, 1024, 768, 512 };
        for (uint32_t start : { 4096u, 3072u, 2048u, 1536u, 1024u, 768u }) {
            const uint32_t fl = llama_ub_fine_floor(256, 4096);
            for (uint32_t r = start; r > fl;) {
                r = llama_ub_step_next(r, fl, true);
                bool in = false;
                for (uint32_t o : ok) { in = in || r == o; }
                CHECK(in);
                CHECK(r >= 512);
            }
        }
        CHECK(llama_ub_step_next(768, llama_ub_fine_floor(256, 4096), true) == 512);
        CHECK(llama_ub_step_next(768, 256, false) == 384); // base (flag off) unchanged
    }
    {
        // HOME gate 11-26 (24ink NQ q8d + DSpark, -ub 4096, FINE=1): every cell declined at the 1024 rung with
        // "no KV tail holds one chunk: compute 1847 MiB, loanable 1844 MiB in 8 KV tails, largest tensor 480 MiB,
        // owned budget 1782 MiB". Not a 3 MiB rounding miss: the equal plan needs chunks >= 1.25 x 480 = 600 MiB and
        // each tail is ~230 MiB. The mixed plan lends the 8 tails whole and puts the big tensors in one owned chunk.
        const std::vector<size_t> t8(8, llama_ub_align_down(1844 * MiB / 8, align));
        const size_t bytes = 1847 * MiB, largest = 480 * MiB, budget = 1782 * MiB;
        const auto eq = llama_ub_loan_plan(bytes, largest, align, t8, budget);
        CHECK(!eq.ok);
        const auto m = llama_ub_loan_plan_mixed(bytes, largest, align, t8, budget);
        CHECK(m.ok && m.mixed);
        CHECK(m.n_kv == 8 && m.n_owned == 1 && m.n_total == 9);
        CHECK(m.chunk == t8[0]);
        CHECK(m.owned_chunk >= largest + largest / 4);           // the big tensor fits the owned chunk
        CHECK(m.owned_chunk <= budget);                          // never past free - headroom (card line)
        CHECK(m.n_kv * m.chunk + m.owned_chunk >= bytes + 2 * m.chunk);
        CHECK(m.owned_chunk == llama_ub_align_up(largest + (largest >> 2), align));
        // 1536 rung (compute ~2770 MiB, largest ~720 MiB): one owned chunk holds the rest, within the budget
        const auto r = llama_ub_loan_plan_mixed(2770 * MiB, 720 * MiB, align, t8, budget);
        CHECK(r.ok && r.n_kv >= 8 && r.n_total <= 15 && r.owned_chunk <= budget);
        CHECK(r.n_kv * r.chunk + r.owned_chunk >= 2770 * MiB + 2 * r.chunk);
        // budget too small for the owned chunk -> declined (no loan past the cap)
        CHECK(!llama_ub_loan_plan_mixed(bytes, largest, align, t8, 500 * MiB).ok);
        // later in the prompt the tails shrink (loanable 1041 MiB): the owned chunk grows, still checked vs budget
        const std::vector<size_t> t8b(8, llama_ub_align_down(1041 * MiB / 8, align));
        const auto l = llama_ub_loan_plan_mixed(bytes, largest, align, t8b, 1727 * MiB);
        CHECK(l.ok && l.owned_chunk <= 1727 * MiB && l.n_kv * l.chunk + l.owned_chunk >= bytes + 2 * l.chunk);
        // regrade: fewer KV chunks than planned grow the owned chunk; none -> declined
        auto g = m;
        CHECK(llama_ub_loan_regrade(g, 6, align, budget));
        CHECK(g.n_kv == 6 && g.n_owned == 1 && g.n_kv * g.chunk + g.owned_chunk >= bytes + 2 * g.chunk);
        auto g0 = m;
        CHECK(!llama_ub_loan_regrade(g0, 0, align, budget));
        auto gs = m;
        CHECK(!llama_ub_loan_regrade(gs, 1, align, 1000 * MiB)); // 1 tail lent -> owned > budget
        // equal plan regrade keeps the base top-up rule
        const auto e = llama_ub_loan_plan(1393 * MiB, 75 * MiB, align, tails, (2504 - 1140) * MiB);
        auto eg = e;
        CHECK(llama_ub_loan_regrade(eg, e.n_total - 1, align, (2504 - 1140) * MiB));
        CHECK(eg.n_owned == 1 && eg.owned_chunk == e.chunk);
        // the 3 MiB case with a small largest tensor: all-KV is short, the equal plan tops it up with owned chunks
        CHECK(!llama_ub_loan_plan(bytes, 75 * MiB, align, t8, 0).ok);
        const auto e3 = llama_ub_loan_plan(bytes, 75 * MiB, align, t8, budget);
        CHECK(e3.ok && e3.n_owned > 0 && e3.n_owned * e3.owned_chunk <= budget);
    }
    {
        // fine row cap: default 1536 (largest KLD-proven), LLAMA_UB_STEP_FINE_MAX overrides, never below 512
        CHECK(llama_ub_fine_max_parse(nullptr) == 1536);
        CHECK(llama_ub_fine_max_parse("") == 1536);
        CHECK(llama_ub_fine_max_parse("0") == 1536);
        CHECK(llama_ub_fine_max_parse(nullptr, true) == 1u << 20); // second try: no cap of its own
        CHECK(llama_ub_fine_max_parse("1024", true) == 1024);
        CHECK(llama_ub_fine_max_parse("2048") == 2048);
        CHECK(llama_ub_fine_max_parse("100") == 512);
        // a capped start walks only tested rungs
        CHECK(llama_ub_step_next(1536, 512, true) == 1024);
        CHECK(llama_ub_step_next(2048, 512, true) == 1536);
    }
    {
        // GH #299 (Muse Glimmer 1.5 -np 2 --slot-ctx 262144,262144, LLAMA_UB_STEP_FINE=1):
        // 13 full-attention KV tails of 135.90 MiB each (loanable 1767 MiB), owned_budget 1834 MiB.
        // All 4 big tensors (2 per-stream masks + 2 FA solo-reserve nodes) are simultaneously live and > 135.90 MiB.
        const size_t tail13 = llama_ub_align_down((size_t) (135.90 * MiB), align);
        const std::vector<size_t> t13(13, tail13);
        const size_t budget299 = 1834 * MiB;

        // Faithful model of ggml_dyn_tallocr_alloc (ggml/src/ggml-alloc.c) for the overflow sentinel check.
        auto sim_chunk_alloc = [&](const std::vector<size_t> & limits, const std::vector<size_t> & live_allocs,
                size_t & out_owned_used, int & out_n_chunks) -> std::vector<size_t> {
            struct blk { size_t off; size_t sz; };
            struct chk { std::vector<blk> free_b; size_t max_sz = 0; };
            std::vector<chk> chunks;
            for (size_t cap : limits) {
                chk ch;
                ch.free_b.push_back({0, cap});
                chunks.push_back(ch);
            }
            for (size_t sz : live_allocs) {
                const size_t asz = llama_ub_align_up(sz, align);
                int best_c = -1;
                int64_t best_reuse = INT64_MIN;
                for (int c = 0; c < (int) chunks.size(); ++c) {
                    if (chunks[c].free_b.empty()) { continue; }
                    const blk & b = chunks[c].free_b.back();
                    const int64_t reuse = (int64_t) chunks[c].max_sz - (int64_t) b.off - (int64_t) asz;
                    const bool better_reuse = best_reuse < 0 && reuse > best_reuse;
                    const bool better_fit = reuse >= 0 && reuse < best_reuse;
                    if (b.sz >= asz && (better_reuse || better_fit)) {
                        best_c = c;
                        best_reuse = reuse;
                    }
                }
                if (best_c == -1) {
                    chk ch;
                    ch.free_b.push_back({0, SIZE_MAX / 2});
                    chunks.push_back(ch);
                    best_c = (int) chunks.size() - 1;
                }
                blk & b = chunks[best_c].free_b.back();
                const size_t off = b.off;
                b.off += asz;
                b.sz -= asz;
                if (b.sz == 0) { chunks[best_c].free_b.pop_back(); }
                if (off + asz > chunks[best_c].max_sz) { chunks[best_c].max_sz = off + asz; }
            }
            out_n_chunks = (int) chunks.size();
            out_owned_used = chunks.size() >= limits.size() ? chunks[limits.size() - 1].max_sz : 0;
            std::vector<size_t> maxes;
            for (const auto & ch : chunks) { maxes.push_back(ch.max_sz); }
            return maxes;
        };

        // 1536 rows: compute 2694.47 MiB, largest 768 MiB -> old plan picks 13 x 135.90 + 1 x 1199.61 MiB.
        const size_t bytes1536 = (size_t) (2694.47 * MiB);
        const size_t largest1536 = 768 * MiB;
        const size_t c1536 = 408 * MiB + 256; // 24 MiB dst + 384 MiB solo_cap + 256 B alignment
        const size_t live1536 = 2 * largest1536 + 2 * c1536; // 2352 MiB + 512 B
        const auto old1536 = llama_ub_loan_plan_mixed(bytes1536, largest1536, align, t13, budget299);
        CHECK(old1536.ok && old1536.n_kv == 13 && old1536.n_owned == 1 && old1536.n_total == 14);
        CHECK(old1536.owned_chunk > 1199 * MiB && old1536.owned_chunk < 1200 * MiB);
        // Reproduces exact GH #299 chunk 14 overflow: 1233125632 bytes.
        {
            std::vector<size_t> limits(13, old1536.chunk);
            limits.push_back(old1536.owned_chunk);
            size_t owned_used = 0; int n_chunks = 0;
            const auto maxes = sim_chunk_alloc(limits, { largest1536, c1536, largest1536, c1536 }, owned_used, n_chunks);
            CHECK(n_chunks == 15);
            CHECK(maxes[14] == 1233125632ULL);
        }
        // With min_owned = live1536 (2352 MiB > 1834 MiB budget), mixed plan declines cleanly.
        CHECK(!llama_ub_loan_plan_mixed(bytes1536, largest1536, align, t13, budget299, 16, 2, live1536).ok);
        auto fit1536 = old1536;
        CHECK(!llama_ub_loan_mixed_fit_owned(fit1536, live1536, align, budget299));

        // 1024 rows: 512 MiB per-stream masks + 400 MiB + 256 B FA nodes -> exact chunk 14 = 1375732224 bytes.
        {
            const size_t m1024 = 512 * MiB;
            const size_t c1024 = 400 * MiB + 256;
            const size_t live1024 = 2 * m1024 + 2 * c1024; // 1824 MiB + 512 B
            std::vector<size_t> limits(13, tail13);
            limits.push_back(llama_ub_align_up(m1024 + (m1024 >> 2), align)); // 640 MiB
            size_t owned_used = 0; int n_chunks = 0;
            const auto maxes = sim_chunk_alloc(limits, { m1024, c1024, m1024, c1024 }, owned_used, n_chunks);
            CHECK(n_chunks == 15);
            CHECK(maxes[14] == 1375732224ULL);
            // If budget holds 1824 MiB + 512 B, raising owned_chunk fits cleanly with 14 chunks.
            const auto ok1024 = llama_ub_loan_plan_mixed(2050 * MiB, m1024, align, t13, budget299, 16, 2, live1024);
            CHECK(ok1024.ok && ok1024.owned_chunk >= live1024 && ok1024.owned_chunk <= budget299);
            std::vector<size_t> ok_limits(ok1024.n_kv, ok1024.chunk);
            ok_limits.push_back(ok1024.owned_chunk);
            const auto ok_maxes = sim_chunk_alloc(ok_limits, { m1024, c1024, m1024, c1024 }, owned_used, n_chunks);
            CHECK(n_chunks == (int) ok_limits.size() && ok_maxes.back() <= ok1024.owned_chunk);
        }

        // 768 rows: 384 MiB per-stream masks + 396 MiB + 256 B FA nodes -> exact chunk 14 = 1233125888 bytes.
        {
            const size_t m768 = 384 * MiB;
            const size_t c768 = 396 * MiB + 256;
            const size_t live768 = 2 * m768 + 2 * c768; // 1560 MiB + 512 B
            std::vector<size_t> limits(13, tail13);
            limits.push_back(llama_ub_align_up(c768 + (c768 >> 2), align)); // 495 MiB
            size_t owned_used = 0; int n_chunks = 0;
            const auto maxes = sim_chunk_alloc(limits, { m768, c768, m768, c768 }, owned_used, n_chunks);
            CHECK(n_chunks == 15);
            CHECK(maxes[14] == 1233125888ULL);
            // Dry-run raises owned_chunk via llama_ub_loan_mixed_fit_owned and regrade preserves it.
            auto p768 = llama_ub_loan_plan_mixed(1760 * MiB, c768, align, t13, budget299);
            CHECK(p768.ok && p768.owned_chunk < live768);
            CHECK(llama_ub_loan_mixed_fit_owned(p768, live768, align, budget299));
            CHECK(p768.owned_chunk >= live768 && p768.owned_chunk <= budget299);
            CHECK(llama_ub_loan_regrade(p768, p768.n_kv, align, budget299));
            CHECK(p768.owned_chunk >= live768);
            // And regrade with fewer KV chunks keeps big >= live768 (still declining if budget is exceeded).
            CHECK(!llama_ub_loan_regrade(p768, 1, align, 1000 * MiB));
        }
    }
    if (n_fail) {
        fprintf(stderr, "test-ub-step: %d failures\n", n_fail);
        return 1;
    }
    printf("test-ub-step: OK\n");
    return 0;
}
