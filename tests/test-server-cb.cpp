// CB-ONECARD-96U: LLAMA_SERVER_CB rules (env, claims, admission, FIFO queue, draft gate) and a fake step scheduler with
// 96 users on one KV pool (pure functions, no model). The scheduler's cost model is a MODEL, not a measurement.

#include "server-cb.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>
#include <vector>

static int n_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++n_fail; } } while (0)

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static const char * ENVS[] = {
    "LLAMA_SERVER_CB", "LLAMA_SERVER_CB_KV_BUDGET", "LLAMA_SERVER_CB_GEN_RESERVE", "LLAMA_SERVER_CB_MARGIN",
    "LLAMA_SERVER_CB_MAX_ACTIVE", "LLAMA_SERVER_CB_QUEUE_MAX", "LLAMA_SERVER_CB_FIFO", "LLAMA_SERVER_CB_SPEC_OFF_ABOVE",
    "LLAMA_SERVER_CB_SPEC_ON_AT",
};

static void clear_env() {
    for (const char * e : ENVS) {
        set_env(e, nullptr);
    }
}

static void test_env() {
    clear_env();
    auto c = server_cb::from_env();
    CHECK(!c.on && c.kv_budget == 0 && c.gen_reserve == 1024 && c.margin == 256 && c.max_active == 0 && c.queue_max == 0);
    CHECK(c.fifo && c.spec_off_above == 0 && c.spec_on_at == 0);

    set_env("LLAMA_SERVER_CB", "1");
    set_env("LLAMA_SERVER_CB_KV_BUDGET", "200000");
    set_env("LLAMA_SERVER_CB_GEN_RESERVE", "512");
    set_env("LLAMA_SERVER_CB_MARGIN", "64");
    set_env("LLAMA_SERVER_CB_MAX_ACTIVE", "48");
    set_env("LLAMA_SERVER_CB_QUEUE_MAX", "100");
    set_env("LLAMA_SERVER_CB_FIFO", "0");
    set_env("LLAMA_SERVER_CB_SPEC_OFF_ABOVE", "32");
    c = server_cb::from_env();
    CHECK(c.on && c.kv_budget == 200000 && c.gen_reserve == 512 && c.margin == 64 && c.max_active == 48 && c.queue_max == 100);
    CHECK(!c.fifo && c.spec_off_above == 32 && c.spec_on_at == 28); // 32 - 32/8

    set_env("LLAMA_SERVER_CB_SPEC_ON_AT", "40"); // above OFF: clamped to OFF
    CHECK(server_cb::from_env().spec_on_at == 32);
    set_env("LLAMA_SERVER_CB_SPEC_ON_AT", "16");
    CHECK(server_cb::from_env().spec_on_at == 16);
    set_env("LLAMA_SERVER_CB_SPEC_ON_AT", "x");  // invalid: default
    CHECK(server_cb::from_env().spec_on_at == 28);
    set_env("LLAMA_SERVER_CB_SPEC_OFF_ABOVE", "4");
    set_env("LLAMA_SERVER_CB_SPEC_ON_AT", nullptr);
    CHECK(server_cb::from_env().spec_on_at == 3);

    set_env("LLAMA_SERVER_CB", "0");
    CHECK(!server_cb::from_env().on);
    set_env("LLAMA_SERVER_CB", "-1"); // invalid: default off
    CHECK(!server_cb::from_env().on);
    set_env("LLAMA_SERVER_CB_MARGIN", "abc");
    CHECK(server_cb::from_env().margin == 256);
    clear_env();
}

static void test_claims() {
    server_cb c;
    c.gen_reserve = 1000;
    c.margin      = 100;
    CHECK(c.pool(65536, 0) == 65536);
    CHECK(c.pool(65536, 40000) == 40000);
    CHECK(c.pool(65536, 90000) == 65536);
    c.kv_budget = 30000;
    CHECK(c.pool(65536, 40000) == 30000);

    CHECK(c.claim(500, 200, true, 65536) == 500 + 200 + 100);   // n_predict set
    CHECK(c.claim(500, -1, true, 65536) == 500 + 1000 + 100);   // unset: gen reserve
    CHECK(c.claim(500, 0, true, 65536) == 500 + 100);
    CHECK(c.claim(500, -1, false, 65536) == 500 + 100);         // embeddings: no reply
    CHECK(c.claim(60000, 9000, true, 65536) == 65536 + 100);    // capped to the slot context
    CHECK(c.busy_claim(1600, 300) == 1600);
    CHECK(c.busy_claim(1600, 2000) == 2100);                    // reply past its reservation
}

static void test_decide() {
    server_cb c;
    // alone: always admitted, even over the pool
    CHECK(c.decide(1, 999999, 0, 1000, 0, 4) == server_cb::ADMIT);
    // budget
    CHECK(c.decide(2, 300, 800, 1000, 1, 4) == server_cb::WAIT_BUDGET);
    CHECK(c.waiting.count(2) == 1);
    // FIFO: a younger small request waits behind 2
    CHECK(c.decide(3, 10, 800, 1000, 1, 4) == server_cb::WAIT_FIFO);
    // 2 fits after a release, then 3 goes
    CHECK(c.decide(2, 300, 500, 1000, 1, 4) == server_cb::ADMIT);
    CHECK(c.waiting.count(2) == 0 && c.n_waited == 1);
    CHECK(c.decide(3, 10, 800, 1000, 2, 4) == server_cb::ADMIT);
    CHECK(c.waiting.empty());
    // active cap; a request with 2 children needs 3 places
    CHECK(c.decide(4, 10, 0, 1000, 4, 4) == server_cb::WAIT_ACTIVE);
    CHECK(c.decide(4, 10, 0, 1000, 3, 4) == server_cb::ADMIT);
    CHECK(c.decide(5, 10, 0, 1000, 2, 4, 3) == server_cb::WAIT_ACTIVE);
    CHECK(c.decide(5, 10, 0, 1000, 1, 4, 3) == server_cb::ADMIT);
    // no budget (split KV): only the cap applies
    CHECK(c.decide(6, 999999, 999999, 0, 1, 4) == server_cb::ADMIT);
    // FIFO off: a younger request passes a waiting one
    server_cb d;
    d.fifo = false;
    CHECK(d.decide(10, 900, 500, 1000, 1, 0) == server_cb::WAIT_BUDGET);
    CHECK(d.decide(11, 100, 500, 1000, 1, 0) == server_cb::ADMIT);
    // queue limit: new requests past QUEUE_MAX get 503, a waiting one keeps its place
    server_cb q;
    q.queue_max = 2;
    CHECK(q.decide(20, 900, 500, 1000, 1, 0) == server_cb::WAIT_BUDGET);
    CHECK(q.decide(21, 900, 500, 1000, 1, 0) == server_cb::WAIT_FIFO);
    CHECK(q.decide(22, 900, 500, 1000, 1, 0) == server_cb::REJECT_FULL);
    CHECK(q.waiting.size() == 2 && q.n_rejected == 1);
    CHECK(q.decide(20, 900, 500, 1000, 1, 0) == server_cb::WAIT_BUDGET); // retry of a waiting one: never rejected
    // prune: a cancelled head no longer blocks
    const size_t n = q.prune([](int id) { return id != 20; }, -1);
    CHECK(n == 1 && q.waiting.size() == 1 && *q.waiting.begin() == 21);
    CHECK(q.decide(21, 400, 500, 1000, 1, 0) == server_cb::ADMIT);
    // prune never drops the task being decided
    server_cb r;
    r.waiting = {30, 31};
    CHECK(r.prune([](int) { return false; }, 31) == 1 && r.waiting.count(31) == 1);
}

static void test_spec_gate() {
    server_cb c;
    CHECK(c.spec_allowed(1000)); // OFF_ABOVE 0: never gated
    c.spec_off_above = 32;
    c.spec_on_at     = 28;
    CHECK(c.spec_allowed(32));
    CHECK(!c.spec_allowed(33));
    CHECK(!c.spec_allowed(30)); // hysteresis: still off
    CHECK(!c.spec_allowed(29));
    CHECK(c.spec_allowed(28));
    CHECK(c.spec_allowed(31));
    CHECK(c.n_spec_off_rounds == 3);
}

// ---- fake scheduler: requests arrive, each round the queue is offered in arrival order (deferred first, as
// pop_deferred_task(all) does), admitted users read their prompt in one round and then add one cell per round.
struct sim_req {
    int     id;
    int64_t arrive;    // round
    int64_t n_prompt;
    int64_t n_predict; // -1 = unset (generates `n_real`)
    int64_t n_real;    // tokens it really generates
};

struct sim_res {
    int64_t rounds       = 0;
    int64_t overflow     = 0;  // rounds where held cells > pool (base: "Context size has been exceeded" path)
    int64_t peak_held    = 0;
    int64_t peak_active  = 0;
    int     done         = 0;
    bool    fifo_ok      = true;
    double  mean_active  = 0;
    int64_t max_wait     = 0;
};

static sim_res simulate(const std::vector<sim_req> & reqs, int64_t pool, int32_t np, bool cb_on, bool fifo) {
    server_cb c;
    c.on          = cb_on;
    c.fifo        = fifo;
    c.gen_reserve = 512;
    c.margin      = 64;
    struct act { const sim_req * r; int64_t held; int64_t gen; int64_t claim; };
    std::vector<act>              active;
    std::deque<const sim_req *>   queue; // deferred + new, arrival order
    size_t                        next = 0;
    sim_res                       res;
    int                           last_admit_id = -1;
    double                        act_sum = 0;
    while (res.done < (int) reqs.size() && res.rounds < 2000000) {
        while (next < reqs.size() && reqs[next].arrive <= res.rounds) {
            queue.push_back(&reqs[next++]);
        }
        // offer the queue (one pass, like process_new_tasks after a pop-all)
        std::deque<const sim_req *> keep;
        for (const sim_req * r : queue) {
            const int64_t claim = c.claim(r->n_prompt, r->n_predict, true, pool);
            bool admit;
            if (cb_on) {
                int64_t reserved = 0;
                for (const auto & a : active) {
                    reserved += c.busy_claim(a.claim, a.held);
                }
                admit = c.decide(r->id, claim, reserved, pool, (int32_t) active.size(), np) == server_cb::ADMIT;
            } else {
                admit = (int32_t) active.size() < np; // base: any free slot
            }
            if (admit) {
                if (fifo && r->id < last_admit_id) {
                    res.fifo_ok = false;
                }
                last_admit_id = std::max(last_admit_id, r->id);
                res.max_wait  = std::max(res.max_wait, res.rounds - r->arrive);
                active.push_back({ r, r->n_prompt, 0, claim });
            } else {
                keep.push_back(r);
            }
        }
        queue.swap(keep);
        // one decode round
        int64_t held = 0;
        for (auto & a : active) {
            a.held += 1;
            a.gen  += 1;
            held   += a.held;
        }
        res.peak_held   = std::max(res.peak_held, held);
        res.peak_active = std::max<int64_t>(res.peak_active, (int64_t) active.size());
        act_sum += (double) active.size();
        if (held > pool) {
            res.overflow++;
        }
        // finished users leave in the round they finish
        const size_t before = active.size();
        active.erase(std::remove_if(active.begin(), active.end(), [](const act & a) { return a.gen >= a.r->n_real; }),
                     active.end());
        res.done += (int) (before - active.size());
        res.rounds++;
    }
    res.mean_active = act_sum / std::max<int64_t>(1, res.rounds);
    return res;
}

static void test_sim() {
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> dp(200, 3000), dg(64, 900), da(0, 400);
    for (const bool set_n_predict : { true, false }) {
        std::vector<sim_req> reqs;
        for (int i = 0; i < 300; ++i) {
            const int64_t g = dg(rng);
            reqs.push_back({ i, 0, (int64_t) dp(rng), set_n_predict ? g : -1, set_n_predict ? g : std::min<int64_t>(g, 512) });
        }
        // arrivals: bursts of 96, then a trickle
        for (int i = 0; i < 300; ++i) {
            reqs[i].arrive = i < 96 ? 0 : 50 + da(rng) + i;
        }
        std::stable_sort(reqs.begin(), reqs.end(), [](const sim_req & a, const sim_req & b) { return a.arrive < b.arrive; });
        for (int i = 0; i < 300; ++i) {
            reqs[i].id = i;
        }
        const int64_t pool = 96 * 1024; // 96 users, 1K cells each on average: far below the burst's need
        const sim_res off = simulate(reqs, pool, 96, false, true);
        const sim_res on  = simulate(reqs, pool, 96, true, true);
        const sim_res onf = simulate(reqs, pool, 96, true, false);
        printf("SIM n_predict %s pool %lld: OFF rounds %lld overflow %lld peak %lld act peak %lld mean %.1f | "
               "ON rounds %lld overflow %lld peak %lld act peak %lld mean %.1f max wait %lld fifo %d | "
               "ON fifo=0 rounds %lld overflow %lld mean %.1f\n",
               set_n_predict ? "set" : "unset", (long long) pool,
               (long long) off.rounds, (long long) off.overflow, (long long) off.peak_held, (long long) off.peak_active, off.mean_active,
               (long long) on.rounds, (long long) on.overflow, (long long) on.peak_held, (long long) on.peak_active, on.mean_active,
               (long long) on.max_wait, (int) on.fifo_ok,
               (long long) onf.rounds, (long long) onf.overflow, onf.mean_active);
        CHECK(off.done == 300 && on.done == 300 && onf.done == 300);
        CHECK(off.overflow > 0);                 // the base over-fills the pool in this burst
        CHECK(on.overflow == 0 && onf.overflow == 0); // replies stay within their reservation here (n_real <= reserve)
        CHECK(on.peak_held <= pool);
        CHECK(on.fifo_ok);
        CHECK(on.peak_active <= 96);
        CHECK(on.mean_active > 8);               // the card stays busy: many users per round
    }
}

int main() {
    test_env();
    test_claims();
    test_decide();
    test_spec_gate();
    test_sim();
    if (n_fail) {
        fprintf(stderr, "%d check(s) FAILED\n", n_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
