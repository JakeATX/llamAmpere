// SWP-CHUNKSTALL rules (pure, no model): chunk pick, latency controller, restored-prompt alternation, and a fake
// scheduler that replays the server's per-round batch rule (writers first, then prompt rows up to n_batch or the cap)
// for 3 writers + 1 long prompt, flag off vs on.

#include "server-chunkstall.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

static void test_env() {
    set_env("LLAMA_SERVER_CHUNKSTALL", nullptr);
    set_env("LLAMA_SERVER_CHUNKSTALL_MAX", nullptr);
    set_env("LLAMA_SERVER_CHUNKSTALL_MIN", nullptr);
    set_env("LLAMA_SERVER_CHUNKSTALL_TARGET_MS", nullptr);
    set_env("LLAMA_SERVER_CHUNKSTALL_RESTORED", nullptr);
    auto c = server_chunkstall::from_env();
    CHECK(!c.on && c.restored && c.max_rows == 0 && c.min_rows == 1024 && c.target_ms == 0.0);
    set_env("LLAMA_SERVER_CHUNKSTALL", "1");
    set_env("LLAMA_SERVER_CHUNKSTALL_MAX", "2048");
    set_env("LLAMA_SERVER_CHUNKSTALL_MIN", "256");
    set_env("LLAMA_SERVER_CHUNKSTALL_TARGET_MS", "200");
    set_env("LLAMA_SERVER_CHUNKSTALL_RESTORED", "0");
    c = server_chunkstall::from_env();
    CHECK(c.on && !c.restored && c.max_rows == 2048 && c.min_rows == 256 && c.target_ms == 200.0);
    set_env("LLAMA_SERVER_CHUNKSTALL", "garbage");
    set_env("LLAMA_SERVER_CHUNKSTALL_MAX", "-5");
    c = server_chunkstall::from_env();
    CHECK(!c.on && c.max_rows == 0);
    set_env("LLAMA_SERVER_CHUNKSTALL", "0");
    CHECK(!server_chunkstall::from_env().on);
    set_env("LLAMA_SERVER_CHUNKSTALL", nullptr);
    set_env("LLAMA_SERVER_CHUNKSTALL_MAX", nullptr);
    set_env("LLAMA_SERVER_CHUNKSTALL_MIN", nullptr);
    set_env("LLAMA_SERVER_CHUNKSTALL_TARGET_MS", nullptr);
    set_env("LLAMA_SERVER_CHUNKSTALL_RESTORED", nullptr);
}

static void test_pick() {
    server_chunkstall c;
    c.on = true;
    // no target: chunk = ub ceiling (bounded by n_batch)
    CHECK(c.pick(4096, 4096) == 4096);
    CHECK(c.pick(1024, 4096) == 1024);
    c.max_rows = 8192;
    CHECK(c.pick(4096, 4096) == 4096); // never above n_batch
    c.max_rows = 0;
    // target but no measurement yet: max
    c.target_ms = 250.0;
    c.cur = 0;
    CHECK(c.pick(4096, 4096) == 4096);
    // writer step 20 ms, 0.2 ms/row: 4096 -> 839 ms, 2048 -> 430, 1024 -> 225 ms fits 250
    c.t_dec_ms = 20.0; c.ms_per_row = 0.2;
    CHECK(c.pick(4096, 4096) == 1024);
    // floor: 0.5 ms/row -> 1024 = 532 ms > target, but MIN 1024 holds
    c.ms_per_row = 0.5;
    CHECK(c.pick(4096, 4096) == 1024);
    c.min_rows = 256;
    // 0.5 ms/row: 1024 -> 532, 512 -> 276 > 250, 256 -> 148 fits
    CHECK(c.pick(4096, 4096) == 256);
    // hysteresis: 0.4 ms/row: 512 -> 224.8 fits the target but not 0.85 x 250 = 212.5 -> stay 256
    c.ms_per_row = 0.4;
    CHECK(c.pick(4096, 4096) == 256);
    // 0.3 ms/row: 512 -> 173.6 <= 212.5 grows; 1024 -> 327 no
    c.ms_per_row = 0.3;
    CHECK(c.pick(4096, 4096) == 512);
    // fast prompt: grows back to max, rung by rung in one pick
    c.ms_per_row = 0.01;
    CHECK(c.pick(4096, 4096) == 4096);
    // only halvings of max (plus the floor) are ever used
    c.max_rows = 3000; c.min_rows = 1000; c.cur = 0; c.ms_per_row = 0.1; c.t_dec_ms = 10.0;
    for (int i = 0; i < 50; ++i) {
        c.ms_per_row = 0.02 + 0.3 * (i % 7) / 6.0;
        const int32_t k = c.pick(4096, 8192);
        CHECK(k == 3000 || k == 1500 || k == 1000);
    }
    CHECK(server_chunkstall::larger_rung(1000, 3000) == 1500);
    CHECK(server_chunkstall::larger_rung(1500, 3000) == 3000);
    CHECK(server_chunkstall::larger_rung(256, 4096) == 512);
    CHECK(server_chunkstall::larger_rung(4096, 4096) == 4096);
    // prompt cap: writer rows count against the chunk, never below 1
    CHECK(server_chunkstall::prompt_cap(1024, 3) == 1021);
    CHECK(server_chunkstall::prompt_cap(8, 12) == 1);
    CHECK(server_chunkstall::prompt_cap(1024, -1) == 1024);
}

static void test_observe() {
    server_chunkstall c;
    c.on = true;
    c.observe(3, 1000, 300.0); // no writer baseline yet: whole round charged to the prompt rows
    CHECK(std::fabs(c.ms_per_row - 0.3) < 1e-9);
    c.ms_per_row = -1.0;
    c.observe(3, 0, 20.0);
    CHECK(std::fabs(c.t_dec_ms - 20.0) < 1e-9);
    c.observe(3, 0, 30.0);
    CHECK(std::fabs(c.t_dec_ms - 23.0) < 1e-9);
    c.observe(3, 1000, 223.0);
    CHECK(std::fabs(c.ms_per_row - 0.2) < 1e-9);
    c.observe(0, 1000, 400.0); // restored prompt alone: no writer share
    CHECK(std::fabs(c.ms_per_row - (0.7 * 0.2 + 0.3 * 0.4)) < 1e-9);
    c.observe(0, 0, 5.0); // empty round: nothing
    CHECK(std::fabs(c.t_dec_ms - 23.0) < 1e-9);
    server_chunkstall off;
    off.observe(3, 0, 20.0);
    CHECK(off.t_dec_ms < 0.0); // off: never learns, never changes anything
}

static void test_alternation() {
    server_chunkstall c;
    c.on = true;
    CHECK(!c.restored_round_is_writers()); // prompt first
    CHECK(c.restored_round_is_writers());
    CHECK(!c.restored_round_is_writers());
    CHECK(c.n_restored_prompt == 2 && c.n_restored_writer == 1);
}

// ---- fake scheduler: replays the server's round rule.
// Off: writers add 1 row each, then prompt rows fill up to n_batch; a checkpoint-restored prompt makes the writers sit
// out every round. On: the call holds at most `chunk` rows (writers included); restored rounds alternate.
// Cost model: round = t_dec (if writers in batch) + ms_per_row x prompt rows. Returns per-writer step gaps.
struct sim_result {
    std::vector<double> gaps;     // time between consecutive writer steps, all writers
    double              t_prompt_done = 0.0;
    int                 writer_steps  = 0;
    std::vector<int>    prompt_order; // positions read, in order
    std::vector<std::vector<int>> writer_pos; // positions each writer emitted, in order
};

static sim_result simulate(bool on, bool restored, int n_prompt, int n_batch, int n_ubatch, double target_ms) {
    const int    n_writers = 3;
    const double t_dec = 20.0, ms_row = 0.15;
    server_chunkstall cs;
    cs.on = on;
    cs.target_ms = target_ms;
    cs.min_rows = 256;
    sim_result r;
    r.writer_pos.resize(n_writers);
    std::vector<double> last(n_writers, 0.0);
    std::vector<int>    wpos(n_writers, 0);
    int    read = 0;
    double t = 0.0;
    for (int round = 0; round < 100000 && (read < n_prompt || r.writer_steps < 300); ++round) {
        const bool prompt_pending = read < n_prompt;
        const bool restored_now   = restored && prompt_pending;
        bool writers_in = true;
        if (restored_now) {
            writers_in = on && cs.restored ? cs.restored_round_is_writers() : false;
        }
        int rows = 0;
        const int writer_rows = writers_in ? n_writers : 0;
        rows += writer_rows;
        int cap = -1;
        if (on && (writer_rows > 0 || restored_now)) {
            cap = server_chunkstall::prompt_cap(cs.pick(n_ubatch, n_batch), writer_rows);
        }
        int prompt_rows = 0;
        // the restored prompt never shares a batch with writer rows
        const bool prompt_may = prompt_pending && !(restored_now && writer_rows > 0);
        while (prompt_may && read < n_prompt && rows < n_batch && (cap < 0 || prompt_rows < cap)) {
            r.prompt_order.push_back(read++);
            ++rows;
            ++prompt_rows;
        }
        const double dt = (writer_rows > 0 ? t_dec : 0.0) + ms_row * prompt_rows + (rows == 0 ? 1.0 : 0.0);
        t += dt;
        cs.observe(writer_rows, prompt_rows, dt);
        if (writer_rows > 0) {
            for (int w = 0; w < n_writers; ++w) {
                r.gaps.push_back(t - last[w]);
                last[w] = t;
                r.writer_pos[w].push_back(wpos[w]++);
            }
            ++r.writer_steps;
        }
        if (prompt_pending && read == n_prompt) {
            r.t_prompt_done = t;
        }
    }
    return r;
}

static double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[(size_t) std::min<double>(v.size() - 1, p * (v.size() - 1))];
}

static void test_sim() {
    const int N = 100000;
    for (int restored = 0; restored <= 1; ++restored) {
        for (int ub : {1024, 4096}) {
            const auto off  = simulate(false, restored, N, 4096, ub, 0.0);
            const auto on   = simulate(true,  restored, N, 4096, ub, 0.0);
            const auto on_t = simulate(true,  restored, N, 4096, ub, 250.0);
            // every prompt row read exactly once, in order, in all arms
            for (const auto * r : {&off, &on, &on_t}) {
                CHECK((int) r->prompt_order.size() == N);
                bool in_order = true;
                for (int i = 0; i < (int) r->prompt_order.size(); ++i) { in_order &= r->prompt_order[i] == i; }
                CHECK(in_order);
                for (const auto & w : r->writer_pos) {
                    bool seq = true;
                    for (int i = 0; i < (int) w.size(); ++i) { seq &= w[i] == i; }
                    CHECK(seq);
                }
            }
            printf("sim restored=%d ub=%4d | off: max gap %8.1f ms p99 %7.1f prefill %7.0f ms | on: max gap %6.1f p99 %6.1f prefill %7.0f | on+250ms: max gap %6.1f p99 %6.1f prefill %7.0f\n",
                   restored, ub, pct(off.gaps, 1.0), pct(off.gaps, 0.99), off.t_prompt_done,
                   pct(on.gaps, 1.0), pct(on.gaps, 0.99), on.t_prompt_done,
                   pct(on_t.gaps, 1.0), pct(on_t.gaps, 0.99), on_t.t_prompt_done);
            // on: the worst writer gap is one chunk (+ writer step), never the whole prefill
            CHECK(pct(on.gaps, 1.0) <= 20.0 + 0.15 * ub + 1e-6 + 20.0);
            CHECK(pct(on_t.gaps, 1.0) <= pct(on.gaps, 1.0) + 1e-6);
            CHECK(pct(on_t.gaps, 0.99) <= 250.0); // the latency target holds after the first measured round
            if (restored) {
                CHECK(pct(off.gaps, 1.0) >= 0.15 * N); // off: writers stall the whole restored read
            }
            if (ub == 1024) {
                CHECK(pct(on.gaps, 1.0) < pct(off.gaps, 1.0)); // ub < n_batch: on cuts the gap at fixed chunk
            }
        }
    }
}

int main() {
    test_env();
    test_pick();
    test_observe();
    test_alternation();
    test_sim();
    if (n_fail) {
        fprintf(stderr, "test-server-chunkstall: %d FAILED\n", n_fail);
        return 1;
    }
    printf("test-server-chunkstall: OK\n");
    return 0;
}
