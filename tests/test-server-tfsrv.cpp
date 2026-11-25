// CPU unit tests for server rows:
//   #236 heat gate (hysteresis, wait cap, unreadable sensor, off = no reads, file source, off = nothing loaded)
//   #230 benchmark receipt (token-id hash: known vector, order sensitivity, JSON only when asked)
//   --spec-grammar-forced timings fields only when used

#include "server-common.h"
#include "server-heat-gate.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef _WIN32
#include <stdlib.h>
static int setenv(const char * name, const char * value, int) { return _putenv_s(name, value); }
static int unsetenv(const char * name) { return _putenv_s(name, ""); }
#endif

static int g_failures = 0;
static int g_checks   = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        g_checks++;                                              \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            g_failures++;                                        \
        }                                                        \
    } while (0)

// a scripted temperature sequence; each read returns the next value (the last one repeats)
struct scripted {
    std::vector<int> seq;
    size_t           i = 0;
    int              n_reads = 0;
    int operator()() {
        n_reads++;
        const int v = seq[std::min(i, seq.size() - 1)];
        i++;
        return v;
    }
};

static void test_heat_gate() {
    int slept = 0;
    auto fake_sleep = [&](int ms) { slept += ms; };

    server_heat_gate_cfg cfg;
    cfg.high_c = 80;
    cfg.low_c  = 75;
    cfg.poll_ms = 100;
    cfg.max_wait_ms = 1000;

    {   // off: never reads, never waits
        server_heat_gate_cfg off;
        scripted s{{99}};
        server_heat_gate_stats st;
        const int64_t w = server_heat_gate_wait(off, [&]() { return s(); }, st, fake_sleep);
        CHECK(w == 0 && s.n_reads == 0 && st.n_checks == 0, "off gate must not read or wait");
    }
    {   // cool: one read, no wait
        scripted s{{60}};
        server_heat_gate_stats st;
        slept = 0;
        const int64_t w = server_heat_gate_wait(cfg, [&]() { return s(); }, st, fake_sleep);
        CHECK(w == 0 && slept == 0 && s.n_reads == 1 && st.n_pauses == 0, "cool card: no wait");
    }
    {   // hysteresis: 82 -> 79 -> 77 -> 75: 79 and 77 are below HIGH but above LOW, so it keeps waiting until 75
        scripted s{{82, 79, 77, 75, 70}};
        server_heat_gate_stats st;
        slept = 0;
        const int64_t w = server_heat_gate_wait(cfg, [&]() { return s(); }, st, fake_sleep);
        CHECK(w == 300 && slept == 300 && st.n_pauses == 1 && st.n_timeout == 0 && st.last_c == 75,
              "hysteresis: waited %lld ms, last %d C", (long long) w, st.last_c);
    }
    {   // exactly HIGH pauses
        scripted s{{80, 74}};
        server_heat_gate_stats st;
        const int64_t w = server_heat_gate_wait(cfg, [&]() { return s(); }, st, fake_sleep);
        CHECK(w == 100 && st.n_pauses == 1, "temperature == HIGH must pause");
    }
    {   // never cools: the cap ends the wait, the chunk runs anyway
        scripted s{{90}};
        server_heat_gate_stats st;
        slept = 0;
        const int64_t w = server_heat_gate_wait(cfg, [&]() { return s(); }, st, fake_sleep);
        CHECK(w == cfg.max_wait_ms && st.n_timeout == 1 && st.t_wait_ms == cfg.max_wait_ms, "wait cap: waited %lld", (long long) w);
    }
    {   // unreadable sensor: no wait, counted
        scripted s{{-1}};
        server_heat_gate_stats st;
        const int64_t w = server_heat_gate_wait(cfg, [&]() { return s(); }, st, fake_sleep);
        CHECK(w == 0 && st.n_unread == 1, "unreadable sensor must not block");
    }
    {   // sensor lost while paused: stop waiting
        scripted s{{85, -1}};
        server_heat_gate_stats st;
        const int64_t w = server_heat_gate_wait(cfg, [&]() { return s(); }, st, fake_sleep);
        CHECK(w == 100, "sensor lost while paused: stop after one poll (waited %lld)", (long long) w);
    }
    {   // file source (LLAMA_HEAT_GATE_TEMP_FILE), as the server reads it
        const char * path = "test-server-tfsrv.temp";
        FILE * f = fopen(path, "w");
        CHECK(f != nullptr, "cannot write %s in the current folder", path);
        if (f == nullptr) {
            return;
        }
        fprintf(f, "71\n");
        fclose(f);
        setenv("LLAMA_HEAT_GATE_TEMP_FILE", path, 1);
        server_heat_gate_nvml src;
        std::string err;
        CHECK(src.open(0, "", err) && src.read() == 71, "file temperature source");
        unsetenv("LLAMA_HEAT_GATE_TEMP_FILE");
        remove(path);
        CHECK(src.read() == -1, "missing file reads as unknown");
    }
    {   // a source that was never opened loads nothing and reads as unknown
        server_heat_gate_nvml src;
        CHECK(src.lib == nullptr && src.read() == -1, "unopened source: nothing loaded, unknown temperature");
    }
    {   // real sleep path (empty sleep function): one short poll, then cool
        server_heat_gate_cfg c2 = cfg;
        c2.poll_ms = 1;
        scripted s{{85, 60}};
        server_heat_gate_stats st;
        const int64_t w = server_heat_gate_wait(c2, [&]() { return s(); }, st);
        CHECK(w == 1 && st.n_pauses == 1, "real sleep path: waited %lld", (long long) w);
    }
}

static void test_receipt() {
    // FNV-1a 64 over int32 little-endian token ids; empty = offset basis
    server_slot_stats a;
    CHECK(a.receipt_hash == 0xcbf29ce484222325ULL && a.receipt_n == 0, "empty receipt");

    // reference computed independently byte by byte
    auto ref = [](const std::vector<int32_t> & toks) {
        uint64_t h = 0xcbf29ce484222325ULL;
        for (int32_t t : toks) {
            const uint8_t * p = (const uint8_t *) &t; // little-endian host
            for (int b = 0; b < 4; b++) {
                h ^= p[b];
                h *= 0x100000001b3ULL;
            }
        }
        return h;
    };
    const std::vector<int32_t> toks = { 151644, 872, 198, 9707, 0, 248044 };
    for (auto t : toks) {
        a.receipt_add(t);
    }
    CHECK(a.receipt_hash == ref(toks) && a.receipt_n == toks.size(), "receipt hash matches the reference");

    server_slot_stats b;
    for (auto it = toks.rbegin(); it != toks.rend(); ++it) {
        b.receipt_add(*it);
    }
    CHECK(b.receipt_hash != a.receipt_hash, "receipt hash depends on token order");

    // JSON: absent unless asked; cache_state from the server's own cached-token count
    json j0 = a.to_json();
    CHECK(!j0.contains("receipt"), "no receipt field unless the request asked for it");
    a.receipt         = true;
    a.n_prompt_cached = 0;
    json j1 = a.to_json();
    CHECK(j1.contains("receipt") && j1["receipt"]["cache_state"] == "cold" && j1["receipt"]["cache_n"] == 0 &&
          j1["receipt"]["n_tokens"] == toks.size(), "cold receipt: %s", j1.dump().c_str());
    char hex[32];
    snprintf(hex, sizeof(hex), "%016llx", (unsigned long long) ref(toks));
    CHECK(j1["receipt"]["token_hash"] == std::string(hex), "receipt token_hash hex");
    a.n_prompt_cached = 42;
    json j2 = a.to_json();
    CHECK(j2["receipt"]["cache_state"] == "reused" && j2["receipt"]["cache_n"] == 42, "reused receipt");

    // the default timings JSON carries no new fields (normal path unchanged)
    server_slot_stats c;
    c.n_draft_tokens = 10;
    c.n_draft_accepted = 7;
    c.n_draft_verif_steps = 3;
    json jc = c.to_json();
    CHECK(!jc.contains("draft_rounds") && !jc.contains("draft_grammar_cut") && !jc.contains("receipt"),
          "default timings unchanged: %s", jc.dump().c_str());
    c.t_grammar_us = 5;
    c.n_grammar_forced = 2;
    json jg = c.to_json();
    CHECK(jg.contains("draft_rounds") && jg["draft_grammar_forced"] == 2, "grammar-forced stats when used");
}

int main() {
    test_heat_gate();
    test_receipt();
    printf("test-server-tfsrv: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
