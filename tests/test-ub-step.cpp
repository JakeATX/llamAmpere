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
        CHECK(llama_ub_fine_max_parse("2048") == 2048);
        CHECK(llama_ub_fine_max_parse("100") == 512);
        // a capped start walks only tested rungs
        CHECK(llama_ub_step_next(1536, 512, true) == 1024);
        CHECK(llama_ub_step_next(2048, 512, true) == 1536);
    }
    if (n_fail) {
        fprintf(stderr, "test-ub-step: %d failures\n", n_fail);
        return 1;
    }
    printf("test-ub-step: OK\n");
    return 0;
}
