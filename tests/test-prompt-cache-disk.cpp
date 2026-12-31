// Unit tests of the server prompt-cache defaults and disk tier (no model needed):
//   RAM tier selection from mocked host memory, eviction (including the order rebuilt from mtimes after a
//   restart), the free-space guard, key mismatch, corrupt / partial / outdated entry cleanup, the
//   supersede / dedupe rules, least-recently-used order and age limit, and prompts with media chunks.

#if defined(__GNUC__) && !defined(__clang__)
// the replaced global operator new below returns malloc memory on purpose
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
#include "server-prompt-cache-disk.h"
#include "server-task.h"

#include "common.h"
#include "ggml.h"
#include "log.h"
#include "mtmd.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <string>
#include <algorithm>
#include <cstdint>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace allocation_probe {
static thread_local bool active = false;
static thread_local size_t bytes = 0;
static thread_local size_t hits = 0;
}

void * operator new(size_t n) {
    if (allocation_probe::active && n == allocation_probe::bytes) {
        ++allocation_probe::hits;
    }
    if (void * p = std::malloc(n ? n : 1)) {
        return p;
    }
    throw std::bad_alloc();
}
void operator delete(void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }
void * operator new[](size_t n) { return ::operator new(n); }
void operator delete[](void * p) noexcept { ::operator delete(p); }
void operator delete[](void * p, size_t) noexcept { ::operator delete(p); }

static int n_fail = 0;
static int n_pass = 0;

#define CHECK(cond) do { \
    if (cond) { n_pass++; } else { n_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

static const uint64_t GiB = 1024ull*1024*1024;
static const uint64_t MiB = 1024ull*1024;

static void test_routing_key() {
    const std::string mixed_name = "gGmL_pRoMpT_CaChE_tEsT_mIxEd";
    const std::string mixed_saved = common_get_env(mixed_name);
    common_set_env(mixed_name, "");
    const std::vector<std::string> names = {"GGML_MOE_CPU_SPLIT", "GGML_CUDA_GRAPH_OPT",
        "GGML_CUDA_MOE_CACHE_MODE", "GGML_CUDA_MOE_CACHE",
        "GGML_CUDA_MOE_CACHE_BUDGET_MB", "GGML_CUDA_MOE_CACHE_RESERVE_MB",
        "GGML_PROMPT_CACHE_TEST", "GGML_PROMPT_CACHE_TEST0", "PROMPT_CACHE_TEST_OTHER"};
    std::vector<std::string> saved;
    for (const auto & name : names) {
        saved.push_back(common_get_env(name));
        common_set_env(name, "");
    }
    common_moe_cache_params params;
    const std::string prefix = "model=fixed;build=fixed;ctk=q8_0;ctv=q8_0;";
    auto key = [&]() { return prefix + server_prompt_cache_routing_key(params); };
    const std::string base = key();
    CHECK(base == key());
    CHECK(base.substr(0, prefix.size()) == prefix);
    for (const auto mode : {COMMON_MOE_CACHE_MODE_OFF, COMMON_MOE_CACHE_MODE_ON, COMMON_MOE_CACHE_MODE_SOFT}) {
        params.mode = mode;
        CHECK(key() != base);
    }
    params.mode = COMMON_MOE_CACHE_MODE_AUTO;
    // Exercise real environment lookup, including implicit AUTO + --fit off.
    for (size_t i = 0; i + 1 < names.size(); ++i) {
        common_set_env(names[i], i == 2 ? "off" : i >= 4 ? "4096" : "1");
        CHECK(key() != base);
        CHECK(key().substr(0, prefix.size()) == prefix);
        if (i == 2) {
            const std::string off = key();
            common_set_env(names[i], "on");
            CHECK(key() != off);
        }
        common_set_env(names[i], "");
        CHECK(key() == base);
    }
    common_set_env(names.back(), "1");
    CHECK(key() == base);
    common_set_env(names.back(), "");
    // Environment insertion order must not change the key.
    common_set_env(names[6], "a;=b:2");
    common_set_env(names[7], "c");
    const std::string ordered = key();
    CHECK(ordered != base);
    CHECK(ordered.find("22:GGML_PROMPT_CACHE_TEST") < ordered.find("23:GGML_PROMPT_CACHE_TEST0"));
    common_set_env(names[6], "");
    common_set_env(names[7], "");
    common_set_env(names[7], "c");
    common_set_env(names[6], "a;=b:2");
    CHECK(key() == ordered);
    common_set_env(names[6], "a");
    common_set_env(names[7], ";=b:2c");
    CHECK(key() != ordered);
    common_set_env(names[6], "");
    common_set_env(names[7], "");
    CHECK(key() == base);
    common_set_env(mixed_name, "0");
    const std::string mixed_off = key();
    common_set_env(mixed_name, "1");
    const std::string mixed_on = key();
#ifdef _WIN32
    CHECK(common_get_env("GGML_PROMPT_CACHE_TEST_MIXED") == "1");
    CHECK(mixed_off != base);
    CHECK(mixed_on != mixed_off);
    common_set_env(mixed_name, "");
    common_set_env("GGML_PROMPT_CACHE_TEST_MIXED", "1");
    CHECK(key() == mixed_on);
#else
    CHECK(mixed_off == base);
    CHECK(mixed_on == base);
#endif
    common_set_env(mixed_name, "");
    CHECK(key() == base);
    params.mode_explicit = true;
    CHECK(key() != base);
    params.mode_explicit = false;
    params.budget_mib = 4096;
    CHECK(key() != base);
    params.budget_mib = 0;
    params.fit_selected = true;
    CHECK(key() != base);
    params.fit_selected = false;
    CHECK(key() == base);
    for (size_t i = 0; i < names.size(); ++i) {
        common_set_env(names[i], saved[i]);
    }
    common_set_env(mixed_name, mixed_saved);
}

static void test_split_identity(const std::string & root) {
    const std::string first = root + "/model-00001-of-00002.gguf";
    const std::string second = root + "/model-00002-of-00002.gguf";
    const std::string payload(2*MiB, 'x');
    for (const auto & path : {first, second}) {
        std::ofstream f(path, std::ios::binary);
        f.write(payload.data(), payload.size());
        CHECK(f.good());
    }
    const std::string key = server_prompt_cache_file_identity(first, 2);
    CHECK(key == server_prompt_cache_file_identity(first, 2));
    CHECK(key != server_prompt_cache_file_identity(first));
    for (const uint64_t off : {uint64_t(0), 2*MiB - 1}) {
        const std::string first_key = server_prompt_cache_file_identity(first);
        const std::string prior = server_prompt_cache_file_identity(first, 2);
        std::fstream f(second, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(off);
        f.put('y');
        f.close();
        CHECK(fs::file_size(second) == payload.size());
        CHECK(first_key == server_prompt_cache_file_identity(first));
        CHECK(prior != server_prompt_cache_file_identity(first, 2));
    }
    fs::remove(second);
    bool rejected = false;
    try {
        server_prompt_cache_file_identity(first, 2);
    } catch (const std::exception &) {
        rejected = true;
    }
    CHECK(rejected);
    rejected = false;
    try {
        server_prompt_cache_file_identity(first, 3);
    } catch (const std::exception &) {
        rejected = true;
    }
    CHECK(rejected);
}

static void test_ram_tiers() {
    std::string why;

    // nominal sizes as the kernel reports them (a "64 GB" box shows ~60.7 GiB)
    CHECK(common_prompt_cache_ram_auto_mib( 8*GiB,   6*GiB, why) == 2048);
    CHECK(common_prompt_cache_ram_auto_mib(15*GiB,  12*GiB, why) == 4096);   // a 16 GB box
    CHECK(common_prompt_cache_ram_auto_mib(31*GiB,  20*GiB, why) == 8192);   // a 32 GB box
    CHECK(common_prompt_cache_ram_auto_mib(63660456ull*1024, 40*GiB, why) == 12288); // this host's MemTotal
    CHECK(common_prompt_cache_ram_auto_mib(94*GiB,  80*GiB, why) == 16384);
    CHECK(common_prompt_cache_ram_auto_mib(125*GiB, 100*GiB, why) == 20480);
    CHECK(common_prompt_cache_ram_auto_mib(512*GiB, 400*GiB, why) == 20480);
    CHECK(common_prompt_cache_ram_auto_mib(12*GiB,  10*GiB, why) == 2048);

    // clamp to half of MemAvailable
    CHECK(common_prompt_cache_ram_auto_mib(63*GiB, 10*GiB, why) == 5120);
    CHECK(why.find("clamped") != std::string::npos);
    CHECK(common_prompt_cache_ram_auto_mib(63*GiB, 40*GiB, why) == 12288);
    CHECK(why.find("clamped") == std::string::npos);

    // unknown host memory
    CHECK(common_prompt_cache_ram_auto_mib(0, 0, why) == 2048);

    // macOS has a total-memory query but no supported free-memory query here.
    uint64_t total = 0, avail = 0;
#if defined(__APPLE__) && defined(__MACH__)
    CHECK(!common_host_memory(total, avail));
    CHECK(total > 0 && avail == 0);
#else
    CHECK(common_host_memory(total, avail));
    CHECK(total > 0 && avail > 0 && avail <= total);
#endif

    // the default directory follows XDG_CACHE_HOME
#ifndef _WIN32
    const char * old = getenv("XDG_CACHE_HOME");
    const std::string old_s = old ? old : "";
    setenv("XDG_CACHE_HOME", "/tmp/xdg-test", 1);
    CHECK(common_prompt_cache_default_dir() == fs::path("/tmp/xdg-test/llamampere/prompt-cache"));
    unsetenv("XDG_CACHE_HOME");
    CHECK(common_prompt_cache_default_dir().string().find(".cache/llamampere/prompt-cache") != std::string::npos);
    if (old) {
        setenv("XDG_CACHE_HOME", old_s.c_str(), 1);
    }
#endif
}

struct entry_data {
    llama_tokens tokens;
    std::vector<uint8_t> main, drft, spec;
    std::list<common_prompt_checkpoint> ckpts;
};

static entry_data make_entry(int id, size_t n_tokens, size_t main_bytes, int n_ckpt = 1) {
    entry_data e;
    for (size_t i = 0; i < n_tokens; ++i) {
        e.tokens.push_back((llama_token) (id * 100000 + i));
    }
    e.main.resize(main_bytes);
    for (size_t i = 0; i < main_bytes; ++i) {
        e.main[i] = (uint8_t) (i * 31 + id);
    }
    e.drft.resize(main_bytes / 8 + 3);
    for (size_t i = 0; i < e.drft.size(); ++i) {
        e.drft[i] = (uint8_t) (i * 7 + id);
    }
    e.spec = std::vector<uint8_t>(31, (uint8_t) id);
    for (int c = 0; c < n_ckpt; ++c) {
        common_prompt_checkpoint ck;
        ck.n_tokens = 10 + c;
        ck.id_task  = c;
        ck.pos_min  = c;
        ck.pos_max  = 100 + c;
        ck.data_tgt = std::vector<uint8_t>(1000 + c, (uint8_t) (id + c));
        ck.data_dft = std::vector<uint8_t>(17, (uint8_t) c);
        ck.data_spec = std::vector<uint8_t>(13 + c, (uint8_t) (id + c));
        e.ckpts.push_back(std::move(ck));
    }
    return e;
}

static bool write_entry(server_prompt_disk_tier & t, const entry_data & e) {
    return t.write(e.tokens, e.main, e.drft, e.ckpts, e.spec);
}

static server_prompt_disk_tier make_tier(const std::string & dir, const std::string & key, size_t limit, int64_t max_age_s = 0) {
    server_prompt_disk_tier t;
    t.max_age_s = max_age_s;
    // plenty of room unless a test says otherwise
    t.space_fn = [](const std::string &, uint64_t & cap, uint64_t & avail) { cap = 1000*GiB; avail = 900*GiB; return true; };
    std::string err;
    const bool ok = t.open(dir, key, limit, err);
    if (!ok) {
        fprintf(stderr, "open failed: %s\n", err.c_str());
    }
    CHECK(ok);
    return t;
}

static std::list<server_prompt_disk_entry>::iterator find_entry(server_prompt_disk_tier & t, const llama_tokens & tokens) {
    for (auto it = t.entries.begin(); it != t.entries.end(); ++it) {
        if (it->match && it->tokens == tokens) {
            return it;
        }
    }
    return t.entries.end();
}

static bool same(const server_prompt_disk_record & r, const entry_data & e) {
    if (r.tokens != e.tokens || r.main != e.main || r.drft != e.drft || r.spec != e.spec || r.checkpoints.size() != e.ckpts.size()) {
        return false;
    }
    auto a = r.checkpoints.begin();
    auto b = e.ckpts.begin();
    for (; a != r.checkpoints.end(); ++a, ++b) {
        if (a->n_tokens != b->n_tokens || a->id_task != b->id_task || a->pos_min != b->pos_min || a->pos_max != b->pos_max ||
            a->data_tgt != b->data_tgt || a->data_dft != b->data_dft || a->data_spec != b->data_spec) {
            return false;
        }
    }
    return true;
}

static size_t count_files(const std::string & dir, const char * suffix) {
    size_t n = 0;
    for (const auto & de : fs::directory_iterator(dir)) {
        const std::string name = de.path().filename().string();
        if (name.size() >= strlen(suffix) && name.compare(name.size() - strlen(suffix), strlen(suffix), suffix) == 0) {
            n++;
        }
    }
    return n;
}

static void set_mtime_offset(const std::string & file, int seconds) {
    fs::last_write_time(file, fs::file_time_type::clock::now() + std::chrono::seconds(seconds));
}

static void test_dir_creation(const std::string & root) {
    // a missing nested directory is created
    const std::string dir = root + "/a/b/c";
    server_prompt_disk_tier t = make_tier(dir, "k", 0);
    CHECK(fs::is_directory(dir));
    CHECK(t.enabled());

#ifndef _WIN32
    // an unwritable directory is refused (RAM-only fallback in the server)
    if (getuid() != 0) {
        const std::string ro = root + "/ro";
        fs::create_directories(ro);
        fs::permissions(ro, fs::perms::owner_read | fs::perms::owner_exec);
        server_prompt_disk_tier t2;
        std::string err;
        CHECK(!t2.open(ro, "k", 0, err));
        CHECK(!t2.enabled());
        CHECK(!err.empty());
        fs::permissions(ro, fs::perms::owner_all);
    }
    // a path under a regular file cannot be created
    {
        std::ofstream(root + "/file") << "x";
        server_prompt_disk_tier t3;
        std::string err;
        CHECK(!t3.open(root + "/file/sub", "k", 0, err));
    }
#endif
}

static void test_roundtrip_and_key(const std::string & root) {
    const std::string dir = root + "/key";
    const entry_data a = make_entry(1, 500, 300000, 2);

    {
        server_prompt_disk_tier t = make_tier(dir, "model=A;ctk=tq5_0;ctv=turbo4;", 0);
        CHECK(write_entry(t, a));
        CHECK(t.n_match() == 1);
    }
    {
        // another KV configuration on the same directory: indexed, never restorable, not deleted
        server_prompt_disk_tier t = make_tier(dir, "model=A;ctk=q8_0;ctv=turbo4;", 0);
        CHECK(t.entries.size() == 1);
        CHECK(t.n_match() == 0);
        CHECK(t.entries.front().tokens.empty());
        CHECK(count_files(dir, ".bin") == 1);
        // and its writes do not supersede the other config's entry
        CHECK(write_entry(t, a));
        CHECK(t.n_match() == 1);
        CHECK(count_files(dir, ".bin") == 2);
    }
    {
        // a different model: no match either
        server_prompt_disk_tier t = make_tier(dir, "model=B;ctk=tq5_0;ctv=turbo4;", 0);
        CHECK(t.n_match() == 0);
        CHECK(t.entries.size() == 2);
    }
    {
        // the original key restores the data bit-exactly, and the file stays on disk after the read
        server_prompt_disk_tier t = make_tier(dir, "model=A;ctk=tq5_0;ctv=turbo4;", 0);
        CHECK(t.n_match() == 1);
        auto it = find_entry(t, a.tokens);
        CHECK(it != t.entries.end());
        server_prompt_disk_record r;
        CHECK(t.read(it, r));
        CHECK(same(r, a));
        CHECK(t.n_match() == 1);
        CHECK(count_files(dir, ".bin") == 2);
    }
}

static void test_fifo(const std::string & root) {
    const std::string dir = root + "/fifo";

    const entry_data e1 = make_entry(11, 100, 1*MiB, 0);
    const entry_data e2 = make_entry(12, 100, 1*MiB, 0);
    const entry_data e3 = make_entry(13, 100, 1*MiB, 0);
    const entry_data e4 = make_entry(14, 100, 1*MiB, 0);

    // room for two entries (each ~1.13 MiB)
    const size_t limit = (size_t) (2.5 * MiB);

    {
        server_prompt_disk_tier t = make_tier(dir, "k", limit);
        CHECK(write_entry(t, e1));
        CHECK(write_entry(t, e2));
        CHECK(t.n_match() == 2);
        CHECK(write_entry(t, e3)); // evicts e1, the oldest write
        CHECK(t.n_match() == 2);
        CHECK(find_entry(t, e1.tokens) == t.entries.end());
        CHECK(find_entry(t, e2.tokens) != t.entries.end());
        CHECK(find_entry(t, e3.tokens) != t.entries.end());
        CHECK(t.size() <= limit);
        CHECK(count_files(dir, ".bin") == 2);

        // make e3 look older than e2 on disk: the restart must order by mtime, not by name
        set_mtime_offset(find_entry(t, e3.tokens)->file, -100);
        set_mtime_offset(find_entry(t, e2.tokens)->file, -10);
    }
    {
        server_prompt_disk_tier t = make_tier(dir, "k", limit);
        CHECK(t.entries.size() == 2);
        CHECK(t.entries.front().tokens == e3.tokens);
        CHECK(write_entry(t, e4)); // evicts e3 (oldest mtime)
        CHECK(find_entry(t, e3.tokens) == t.entries.end());
        CHECK(find_entry(t, e2.tokens) != t.entries.end());
        CHECK(find_entry(t, e4.tokens) != t.entries.end());
    }
    {
        // reopening with a smaller limit trims the oldest at startup
        server_prompt_disk_tier t = make_tier(dir, "k", (size_t) (1.5 * MiB));
        CHECK(t.entries.size() == 1);
        CHECK(t.entries.front().tokens == e4.tokens);
    }
    {
        // an entry larger than the whole limit is refused and evicts nothing
        server_prompt_disk_tier t = make_tier(dir, "k", (size_t) (1.5 * MiB));
        const entry_data big = make_entry(15, 100, 2*MiB, 0);
        CHECK(!write_entry(t, big));
        CHECK(t.entries.size() == 1);
    }
    {
        // limit 0 = no limit (only the free-space guard applies)
        server_prompt_disk_tier t = make_tier(dir, "k", 0);
        for (int i = 0; i < 5; ++i) {
            CHECK(write_entry(t, make_entry(20 + i, 100, 1*MiB, 0)));
        }
        CHECK(t.n_match() == 6);
    }
}

static void test_guard(const std::string & root) {
    const std::string dir = root + "/guard";

    server_prompt_disk_tier t = make_tier(dir, "k", 0);

    uint64_t cap = 100*GiB, avail = 9*GiB;
    t.space_fn = [&](const std::string &, uint64_t & c, uint64_t & a) { c = cap; a = avail; return true; };
    // the max(frac, abs) arithmetic without an upper bound (the old default, still what guard_cap = 0 gives)
    t.guard_frac = 0.10; t.guard_abs = 8*GiB; t.guard_cap = 0;

    // 100 GiB disk: reserve = max(10 GiB, 8 GiB) = 10 GiB
    CHECK(!write_entry(t, make_entry(1, 10, 1000)));
    CHECK(t.n_guard_skips == 1);
    CHECK(t.guard_active);
    CHECK(!write_entry(t, make_entry(2, 10, 1000)));
    CHECK(t.n_guard_skips == 2);
    CHECK(t.entries.empty());
    CHECK(count_files(dir, ".bin") == 0);

    avail = 11*GiB;
    CHECK(write_entry(t, make_entry(3, 10, 1000)));
    CHECK(!t.guard_active);

    // small disk: the absolute 8 GiB floor dominates
    cap = 40*GiB; avail = 7*GiB;
    CHECK(!write_entry(t, make_entry(4, 10, 1000)));
    avail = 9*GiB;
    CHECK(write_entry(t, make_entry(5, 10, 1000)));

    // big disk: 10% dominates (910 GiB disk with 88 GiB free = skip)
    cap = 910*GiB; avail = 88*GiB;
    CHECK(!write_entry(t, make_entry(6, 10, 1000)));
    avail = 104*GiB;
    CHECK(write_entry(t, make_entry(7, 10, 1000)));

    // the entry's own size counts toward the room needed
    t.guard_abs  = 0;
    t.guard_frac = 0.0;
    avail = 500; // bytes, less than one ~1.1 KiB entry
    CHECK(!write_entry(t, make_entry(8, 10, 1000)));
    avail = 1*MiB;
    CHECK(write_entry(t, make_entry(9, 10, 1000)));
}

// the default floor: 5% of the filesystem, at least 8 GiB, at most 32 GiB. A big, mostly full volume still gets a
// disk cache (the old max(10%, 8 GiB) kept 183 GiB free on a 1.8 TB drive and wrote nothing); explicit settings
// (guard_cap = 0, as --cache-disk-min-free sets) keep their exact meaning.
static void test_guard_default(const std::string & root) {
    const std::string dir = root + "/guard-default";
    server_prompt_disk_tier t = make_tier(dir, "k", 0);
    CHECK(t.guard_frac == 0.05 && t.guard_abs == 8*GiB && t.guard_cap == 32*GiB);

    uint64_t cap = 1863*GiB, avail = 100*GiB; // 2 TB drive (1.82 TiB) at 95% full
    t.space_fn = [&](const std::string &, uint64_t & c, uint64_t & a) { c = cap; a = avail; return true; };
    CHECK(t.guard_floor(cap) == 32*GiB);
    CHECK(t.space_check().state == server_prompt_disk_tier::SPACE_OK);
    CHECK(write_entry(t, make_entry(1, 10, 1000)));
    CHECK(t.n_guard_skips == 0 && count_files(dir, ".bin") == 1);
    avail = 33*GiB;  // 1 GiB above the cap floor: still writes
    CHECK(write_entry(t, make_entry(2, 10, 1000)));
    avail = 31*GiB;  // below it: skipped, counted
    CHECK(!write_entry(t, make_entry(3, 10, 1000)));
    CHECK(t.n_guard_skips == 1);

    cap = 916*GiB; avail = 27*GiB;   // 97% full 1 TB volume: floor 32 GiB (5% = 45.8 capped) -> skip
    CHECK(t.guard_floor(cap) == 32*GiB);
    CHECK(!write_entry(t, make_entry(4, 10, 1000)));
    avail = 40*GiB;
    CHECK(write_entry(t, make_entry(5, 10, 1000)));

    cap = 400*GiB;                   // mid-size: 5% = 20 GiB inside the bounds
    CHECK(t.guard_floor(cap) == 20*GiB);
    cap = 64*GiB;                    // small: the 8 GiB minimum
    CHECK(t.guard_floor(cap) == 8*GiB);
    avail = 9*GiB;
    CHECK(write_entry(t, make_entry(6, 10, 1000)));
    avail = 7*GiB;
    CHECK(!write_entry(t, make_entry(7, 10, 1000)));

    // explicit overrides as server-context applies them: N% = frac only, N MiB = abs only, both uncapped
    t.guard_frac = 0.10; t.guard_abs = 0; t.guard_cap = 0;
    CHECK(t.guard_floor(1863*GiB) == (uint64_t) (0.10 * (double) (1863*GiB)));
    t.guard_frac = 0.0; t.guard_abs = 100*GiB; t.guard_cap = 0;
    CHECK(t.guard_floor(1863*GiB) == 100*GiB);
    t.guard_frac = 0.0; t.guard_abs = 0; t.guard_cap = 0; // --cache-disk-min-free 0
    CHECK(t.guard_floor(1863*GiB) == 0);
}

// the guard must be visible: a startup state that says writes are (about to be) skipped, a rate-limited
// repeated warning while skipping, and counters for /metrics
static void test_guard_visibility(const std::string & root) {
    const std::string dir = root + "/guard-vis";

    server_prompt_disk_tier t = make_tier(dir, "k", 16*GiB);

    uint64_t cap = 1000*GiB, avail = 900*GiB;
    bool     queryable = true;
    t.space_fn = [&](const std::string &, uint64_t & c, uint64_t & a) { c = cap; a = avail; return queryable; };

    int64_t now = 1000000;
    t.clock_us_fn = [&]() { return now; };
    t.guard_warn_interval_s = 60.0;
    t.guard_frac = 0.10; t.guard_abs = 8*GiB; t.guard_cap = 0; // uncapped max(10%, 8 GiB) rule for these numbers

    // startup states: floor = max(10% of 1000 GiB, 8 GiB) = 100 GiB, the tier wants its 16 GiB limit above it
    auto st = t.space_check();
    CHECK(st.state == server_prompt_disk_tier::SPACE_OK);
    CHECK(st.reserve == 100*GiB && st.want == 16*GiB);
    avail = 110*GiB;   // 10 GiB above the floor < 16 GiB wanted
    CHECK(t.space_check().state == server_prompt_disk_tier::SPACE_NEAR);
    avail = 100*GiB;   // exactly at the floor (the PDLA case: 91 GiB free with a 90.9 GiB floor is the same)
    CHECK(t.space_check().state == server_prompt_disk_tier::SPACE_BELOW);
    avail = 50*GiB;
    CHECK(t.space_check().state == server_prompt_disk_tier::SPACE_BELOW);
    queryable = false;
    CHECK(t.space_check().state == server_prompt_disk_tier::SPACE_UNKNOWN);
    queryable = true;

    // no size limit: "near" means less than guard_abs (8 GiB) above the floor
    {
        server_prompt_disk_tier u = make_tier(dir + "-nolimit", "k", 0);
        u.space_fn = t.space_fn;
        u.guard_frac = 0.10; u.guard_abs = 8*GiB; u.guard_cap = 0;
        avail = 105*GiB;
        CHECK(u.space_check().state == server_prompt_disk_tier::SPACE_NEAR);
        avail = 109*GiB;
        CHECK(u.space_check().state == server_prompt_disk_tier::SPACE_OK);
    }

    // a percentage floor (--cache-disk-min-free 5%): guard_frac 0.05, guard_abs 0 -> floor 50 GiB
    t.guard_frac = 0.05;
    t.guard_abs  = 0;
    avail = 60*GiB;
    st = t.space_check();
    CHECK(st.reserve == 50*GiB && st.state == server_prompt_disk_tier::SPACE_NEAR);
    CHECK(write_entry(t, make_entry(1, 10, 1000)));
    avail = 49*GiB;
    CHECK(!write_entry(t, make_entry(2, 10, 1000)));
    CHECK(t.guard_active);
    t.guard_frac = 0.10;
    t.guard_abs  = 8*GiB;
    avail = 500*GiB;
    CHECK(write_entry(t, make_entry(3, 10, 1000)));   // recovered: the next skip starts a new episode
    CHECK(!t.guard_active);

    // skipping: one warning at the start, then at most one per interval, every skip counted with its bytes
    const size_t n_skip0 = t.n_guard_skips;
    const size_t n_warn0 = t.n_guard_warnings;
    avail = 90*GiB;
    for (int i = 0; i < 10; ++i) {
        CHECK(!write_entry(t, make_entry(10 + i, 10, 1000)));
        now += 5*1000000ll; // 5 s apart: 50 s in total, inside one interval
    }
    CHECK(t.n_guard_skips == n_skip0 + 10);
    CHECK(t.n_guard_warnings == n_warn0 + 1);
    CHECK(t.guard_active);
    CHECK(t.bytes_guard_skips > 10 * 1000);
    CHECK(count_files(dir, ".bin") == 2);

    now += 20*1000000ll; // 70 s after the first warning
    CHECK(!write_entry(t, make_entry(30, 10, 1000)));
    CHECK(t.n_guard_warnings == n_warn0 + 2);
    CHECK(!write_entry(t, make_entry(31, 10, 1000)));
    CHECK(t.n_guard_warnings == n_warn0 + 2);

    // interval 0 = warn on every skip
    t.guard_warn_interval_s = 0.0;
    CHECK(!write_entry(t, make_entry(32, 10, 1000)));
    CHECK(!write_entry(t, make_entry(33, 10, 1000)));
    CHECK(t.n_guard_warnings == n_warn0 + 4);
    t.guard_warn_interval_s = 60.0;

    // recovery clears the active flag but keeps the totals; a new episode warns again at once
    const size_t   n_skip1 = t.n_guard_skips;
    const uint64_t b_skip1 = t.bytes_guard_skips;
    avail = 500*GiB;
    CHECK(write_entry(t, make_entry(40, 10, 1000)));
    CHECK(!t.guard_active);
    CHECK(t.n_guard_skips == n_skip1 && t.bytes_guard_skips == b_skip1);
    avail = 90*GiB;
    now += 1000000ll;
    CHECK(!write_entry(t, make_entry(41, 10, 1000)));
    CHECK(t.n_guard_warnings == n_warn0 + 5);

    // the RAM tier's shutdown flush goes through the same guard and counts its skips
    {
        server_prompt_cache pc(1024, 0);
        std::string err;
        pc.disk.space_fn    = t.space_fn;
        pc.disk.clock_us_fn = t.clock_us_fn;
        pc.disk.guard_frac  = 0.10; pc.disk.guard_abs = 8*GiB; pc.disk.guard_cap = 0;
        CHECK(pc.disk_open(dir + "-flush", "k", 0, err)); // logs the BELOW state
        server_prompt p;
        p.tokens = server_tokens(llama_tokens{1, 2, 3, 4}, false);
        auto * en = pc.alloc(p, 1*MiB, 0);
        CHECK(en != nullptr && en->data.main.size() == 1*MiB);
        pc.flush_to_disk();
        CHECK(pc.disk.n_guard_skips == 1);
        CHECK(pc.disk.n_guard_warnings == 1);
        CHECK(count_files(dir + "-flush", ".bin") == 0);
    }
}

static void test_corrupt_cleanup(const std::string & root) {
    const std::string dir = root + "/corrupt";

    const entry_data a = make_entry(1, 200, 100000);
    const entry_data b = make_entry(2, 200, 100000);
    const entry_data c = make_entry(3, 200, 100000);
    std::string file_a, file_b, file_c;
    {
        server_prompt_disk_tier t = make_tier(dir, "k", 0);
        CHECK(write_entry(t, a));
        CHECK(write_entry(t, b));
        CHECK(write_entry(t, c));
        file_a = find_entry(t, a.tokens)->file;
        file_b = find_entry(t, b.tokens)->file;
        file_c = find_entry(t, c.tokens)->file;
    }

    // a: truncated (partial copy left by an older writer)
    fs::resize_file(file_a, fs::file_size(file_a) - 1000);
    // b: flip one payload byte (header intact, so only the checksum can catch it)
    {
        std::fstream f(file_b, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp((std::streamoff) (fs::file_size(file_b) - 5000));
        char ch = 0;
        f.read(&ch, 1);
        ch ^= 0x5a;
        f.seekp((std::streamoff) (fs::file_size(file_b) - 5000));
        f.write(&ch, 1);
    }
    // garbage named like an entry
    std::ofstream(dir + "/pc-garbage.bin") << "not a prompt cache file";
    // a version-1 file (unkeyed, can never be restored safely)
    {
        std::ofstream f(dir + "/pc-0000000000000001.bin", std::ios::binary);
        f.write("LCPC", 4);
        const uint32_t v = 1;
        f.write((const char *) &v, 4);
        const uint64_t n = 0;
        f.write((const char *) &n, 8);
    }
    // a stale temp file of a crashed writer, and a fresh one of a live writer
    std::ofstream(dir + "/.pc-stale.bin.tmp") << "partial";
    set_mtime_offset(dir + "/.pc-stale.bin.tmp", -3600);
    std::ofstream(dir + "/.pc-live.bin.tmp") << "partial";
    // an unrelated file is left alone
    std::ofstream(dir + "/README") << "user file";

    server_prompt_disk_tier t = make_tier(dir, "k", 0);

    CHECK(!fs::exists(file_a));
    CHECK(!fs::exists(dir + "/pc-garbage.bin"));
    CHECK(!fs::exists(dir + "/pc-0000000000000001.bin"));
    CHECK(!fs::exists(dir + "/.pc-stale.bin.tmp"));
    CHECK(fs::exists(dir + "/.pc-live.bin.tmp"));
    CHECK(fs::exists(dir + "/README"));
    CHECK(t.n_removed_bad == 4);

    // b passes the header scan, fails the checksum at read time and is deleted then
    CHECK(t.n_match() == 2);
    auto it_b = find_entry(t, b.tokens);
    CHECK(it_b != t.entries.end());
    server_prompt_disk_record r;
    CHECK(!t.read(it_b, r));
    CHECK(!fs::exists(file_b));
    CHECK(t.n_match() == 1);

    auto it_c = find_entry(t, c.tokens);
    CHECK(it_c != t.entries.end());
    CHECK(t.read(it_c, r));
    CHECK(same(r, c));

    // an entry deleted behind our back (another server sharing the directory) fails cleanly
    fs::remove(file_c);
    it_c = find_entry(t, c.tokens);
    CHECK(!t.read(it_c, r));
    CHECK(t.n_match() == 0);
}

static void test_supersede_dedupe(const std::string & root) {
    const std::string dir = root + "/supersede";
    server_prompt_disk_tier t = make_tier(dir, "k", 0);

    entry_data a = make_entry(1, 300, 10000);
    entry_data a_short = a;
    a_short.tokens.resize(200);
    entry_data a_long = a;
    for (int i = 0; i < 50; ++i) {
        a_long.tokens.push_back(7);
    }

    CHECK(write_entry(t, a));
    // a prefix of a stored prompt is already covered: nothing written
    CHECK(write_entry(t, a_short));
    CHECK(t.n_match() == 1);
    CHECK(count_files(dir, ".bin") == 1);
    // a longer prompt with the stored one as prefix supersedes it once written
    CHECK(write_entry(t, a_long));
    CHECK(t.n_match() == 1);
    CHECK(t.entries.front().tokens == a_long.tokens);
    CHECK(count_files(dir, ".bin") == 1);
    // a sibling (diverging) prompt is kept alongside
    entry_data sib = a;
    sib.tokens.back() = 99;
    CHECK(write_entry(t, sib));
    CHECK(t.n_match() == 2);
}

// [#187] recycled RAM-tier state buffers: reuse without a fresh allocation, bounded count, trimmed to the limit
static void test_spare_pool() {
    server_prompt_cache pc(1024, 0);
    std::vector<uint8_t> a = pc.take_buffer(64*MiB);
    CHECK(a.size() == 64*MiB && a.capacity() >= 72*MiB); // 1/8 headroom
    a[0] = 42;
    const uint8_t * pa = a.data();
    pc.recycle(a);
    CHECK(a.empty() && pc.spare.size() == 1 && pc.spare_size() >= 72*MiB);

    // a slightly longer save of the same conversation fits the recycled buffer: same memory, no fresh allocation
    std::vector<uint8_t> b = pc.take_buffer(70*MiB);
    CHECK(b.data() == pa && b.size() == 70*MiB && pc.spare.empty());

    // too large for every spare: a fresh buffer, the spare stays
    pc.recycle(b);
    std::vector<uint8_t> c = pc.take_buffer(100*MiB);
    CHECK(c.data() != pa && pc.spare.size() == 1);
    // the smallest fitting spare is chosen
    pc.recycle(c);
    std::vector<uint8_t> d = pc.take_buffer(50*MiB);
    CHECK(d.data() == pa && pc.spare.size() == 1);
    d.clear(); d.shrink_to_fit();

    // small buffers are not kept; empty requests take nothing
    std::vector<uint8_t> small(1*MiB);
    pc.recycle(small);
    CHECK(pc.spare.size() == 1 && small.empty());
    CHECK(pc.take_buffer(0).empty() && pc.spare.size() == 1);

    // at most spare_max_n buffers: the smallest is dropped
    pc.spare.clear();
    for (size_t mb : {20, 30, 40, 50, 60}) {
        std::vector<uint8_t> v(mb*MiB);
        pc.recycle(v);
    }
    CHECK(pc.spare.size() == 4);
    size_t min_cap = SIZE_MAX;
    for (const auto & v : pc.spare) {
        min_cap = std::min(min_cap, v.capacity());
    }
    CHECK(min_cap == 30*MiB);

    // spares count against the RAM limit and the largest go first
    pc.limit_size = 100*MiB;
    pc.trim_spare(0);
    CHECK(pc.spare_size() <= 100*MiB && pc.spare.size() == 2); // 30 + 40 left
    pc.trim_spare(50*MiB);
    CHECK(pc.spare.size() == 1 && pc.spare_size() == 30*MiB);
    pc.update();
    CHECK(pc.spare.size() == 1);
}

// [#187] alloc(.., hand_over) moves the checkpoints into the entry instead of copying them; holds() tracks the entry
static void test_hand_over() {
    server_prompt_cache pc(1024, 0);
    server_prompt p;
    p.tokens = server_tokens(llama_tokens{1, 2, 3, 4, 5, 6, 7, 8}, false);
    for (int i = 0; i < 3; ++i) {
        auto & c = p.checkpoints.emplace_back();
        c.n_tokens = 2*(i + 1); c.pos_min = 0; c.pos_max = 2*(i + 1) - 1;
        c.data_tgt.assign(1*MiB, (uint8_t) i);
    }
    const uint8_t * d0 = p.checkpoints.front().data_tgt.data();

    auto * e = pc.alloc(p, 4*MiB, 0, &p.checkpoints);
    CHECK(e != nullptr && pc.holds(e));
    CHECK(p.checkpoints.empty() && e->prompt.checkpoints.size() == 3);
    CHECK(e->prompt.checkpoints.front().data_tgt.data() == d0); // moved, not copied
    CHECK(e->size() == 4*MiB + 3*MiB && pc.size() == 7*MiB);

    // without hand_over the slot keeps its own list, sharing immutable checkpoint bytes
    server_prompt q;
    q.tokens = server_tokens(llama_tokens{9, 10, 11}, false);
    q.checkpoints.emplace_back().data_tgt.assign(1*MiB, 7);
    q.checkpoints.front().data_dft.assign(128, 3);
    auto fork = q.clone();
    CHECK(fork.checkpoints.front().data_tgt.data() == q.checkpoints.front().data_tgt.data());
    CHECK(fork.checkpoints.front().data_dft.data() == q.checkpoints.front().data_dft.data());
    fork.checkpoints.front().data_dft.clear();
    CHECK(q.checkpoints.front().data_dft.read().front() == 3);
    auto * f = pc.alloc(q, 1*MiB, 0);
    CHECK(f != nullptr && q.checkpoints.size() == 1 && f->prompt.checkpoints.size() == 1);
    CHECK(f->prompt.checkpoints.front().data_tgt.data() == q.checkpoints.front().data_tgt.data());
    CHECK(q.checkpoints.front().data_tgt.take_unique().empty());
    q.checkpoints.front().data_tgt.assign(1*MiB, 9);
    CHECK(f->prompt.checkpoints.front().data_tgt.read().front() == 7);
    CHECK(q.checkpoints.front().data_tgt.read().front() == 9);
    CHECK(q.checkpoints.front().data_tgt.take_unique().size() == 1*MiB);

    // an evicted entry is no longer held
    const server_prompt_cache_state * none = nullptr;
    CHECK(!pc.holds(none) && pc.holds(f));
    pc.limit_size = 2*MiB;
    pc.update();
    CHECK(!pc.holds(e));
}

// --cache-ram-checkpoints: the keep-newest-plus-doubling selection, and alloc() thinning a RAM entry (the slot
// keeps its full list, also when alloc is asked to hand the checkpoints over by move)
static void test_ram_ckpt_keep() {
    // 31 checkpoints, one every 900 tokens, entry of 28000 tokens
    entry_data e = make_entry(7, 28000, 4096, 31);
    int c = 0;
    for (auto & ck : e.ckpts) {
        ck.pos_min = 0;
        ck.pos_max = 900 * (c + 1) - 1;
        ck.n_tokens = 900 * (c + 1);
        c++;
    }
    CHECK(server_prompt_keep_checkpoints(e.ckpts, e.tokens.size(), 0).size() == 31);
    CHECK(server_prompt_keep_checkpoints(e.ckpts, e.tokens.size(), 31).size() == 31);
    const auto k = server_prompt_keep_checkpoints(e.ckpts, e.tokens.size(), 4);
    std::vector<int> pos;
    for (auto * p : k) {
        pos.push_back(p->pos_max);
    }
    CHECK(pos.size() >= 5 && pos.size() <= 8);
    CHECK(std::is_sorted(pos.begin(), pos.end()));      // list order
    for (int i = 0; i < 4; ++i) {
        CHECK(pos[pos.size() - 1 - i] == 900 * (31 - i) - 1); // the 4 newest
    }
    CHECK(pos.front() < 15000);                        // something near the middle survives for branches
    CHECK(pos.front() == 899);                         // GH #143: earliest checkpoint survives thinning
    CHECK(server_prompt_keep_checkpoints(e.ckpts, e.tokens.size(), 8).size() > k.size());

    // GH #143: Lancelot's checkpoint layout (8192, 16384, 20480 pinned, 25779, 33017 in 36333 tokens, keep=4)
    // previously dropped 8192 because 2 * (36333 - 16384) > 36333; earliest must now survive.
    {
        entry_data l143 = make_entry(9, 36333, 4096, 5);
        const int64_t pts[5] = { 8192, 16384, 20480, 25779, 33017 };
        int idx_c = 0;
        for (auto & ck : l143.ckpts) {
            ck.pos_min  = (int32_t) pts[idx_c] - 1024;
            ck.pos_max  = (int32_t) pts[idx_c] - 1;
            ck.n_tokens = pts[idx_c];
            ck.pinned   = (pts[idx_c] == 20480);
            idx_c++;
        }
        const auto kept_143 = server_prompt_keep_checkpoints(l143.ckpts, l143.tokens.size(), 4);
        CHECK(kept_143.size() == 5);
        CHECK(!kept_143.empty() && kept_143.front()->n_tokens == 8192);
    }

    server_prompt p;
    p.tokens = server_tokens(e.tokens, false);
    for (const auto & ck : e.ckpts) {
        p.checkpoints.push_back(ck);
    }
    size_t kept_size = 0;
    for (auto * ck : k) {
        kept_size += ck->size();
    }
    {
        server_prompt_cache pc(1024, 0);
        pc.ram_ckpt_keep = 4;
        auto * en = pc.alloc(p, 1*MiB, 0, &p.checkpoints);
        CHECK(en != nullptr && en->prompt.checkpoints.size() == k.size());
        CHECK(p.checkpoints.size() == 31);             // thinned: copied, the slot keeps all
        CHECK(en->size() == 1*MiB + kept_size);
        CHECK(pc.n_ram_ckpt_dropped == 31 - k.size());
        CHECK(en->prompt.checkpoints.back().pos_max == 900 * 31 - 1);
    }
    {
        server_prompt_cache pc(1024, 0);               // 0 = all, hand-over still moves
        auto * en = pc.alloc(p, 1*MiB, 0, &p.checkpoints);
        CHECK(en != nullptr && en->prompt.checkpoints.size() == 31 && p.checkpoints.empty());
        CHECK(pc.n_ram_ckpt_dropped == 0);
    }
}

// [#35] with --mmproj loaded every prompt has has_mtmd set; a text-only prompt (no media chunks) must still reach
// the disk tier, both from a RAM entry and through the over-limit staging area
static void test_mtmd_text_only_spills(const std::string & root) {
    const std::string dir = root + "/mtmd";
    server_prompt_cache pc(1024, 0);
    pc.disk = make_tier(dir, "k", 0);

    server_prompt p;
    p.tokens = server_tokens(make_entry(3, 300, 0).tokens, /* has_mtmd = */ true);
    CHECK(p.tokens.has_mtmd && !p.tokens.has_media());

    auto * e = pc.alloc(p, 1*MiB, 0, nullptr, std::vector<uint8_t>(31, 42));
    CHECK(e != nullptr && e->prompt.tokens.has_mtmd);
    CHECK(e->size() == 1*MiB + 31);
    pc.flush_to_disk();
    CHECK(pc.disk.n_match() == 1);
    server_prompt_disk_record record;
    CHECK(pc.disk.read(pc.disk.entries.begin(), record));
    CHECK(record.spec == e->data.spec);

    // over the RAM limit: staged for the disk tier instead of skipped
    server_prompt q;
    q.tokens = server_tokens(make_entry(4, 300, 0).tokens, /* has_mtmd = */ true);
    pc.limit_size = 1*MiB;
    auto * st = pc.alloc(q, 2*MiB, 0, nullptr, std::vector<uint8_t>(17, 7));
    CHECK(st != nullptr && pc.staging_pending);
    pc.update();
    CHECK(!pc.staging_pending && pc.disk.n_match() == 2);
    CHECK(pc.disk.read(find_entry(pc.disk, q.tokens.get_text_tokens()), record));
    CHECK(record.spec == std::vector<uint8_t>(17, 7));
}

static void test_max_age_and_touch(const std::string & root) {
    const std::string dir = root + "/age";
    const int64_t week = 7 * 86400;
    const entry_data e1 = make_entry(41, 100, 64*1024, 0);
    const entry_data e2 = make_entry(42, 100, 64*1024, 0);
    const entry_data e3 = make_entry(43, 100, 64*1024, 0);

    {
        server_prompt_disk_tier t = make_tier(dir, "k", 0);
        CHECK(write_entry(t, e1));
        CHECK(write_entry(t, e2));
        set_mtime_offset(find_entry(t, e1.tokens)->file, -8 * 86400);
        set_mtime_offset(find_entry(t, e2.tokens)->file, -8 * 86400);
    }
    {
        // no age limit: both kept, oldest first; touching e1 (a restore) moves it to the end and restarts its age
        server_prompt_disk_tier t = make_tier(dir, "k", 0);
        CHECK(t.entries.size() == 2);
        t.touch(find_entry(t, e1.tokens));
        CHECK(t.entries.back().tokens == e1.tokens);
    }
    {
        // a week: e2 (unused for 8 days) is deleted at startup, the touched e1 stays
        server_prompt_disk_tier t = make_tier(dir, "k", 0, week);
        CHECK(t.entries.size() == 1 && t.entries.front().tokens == e1.tokens);
        CHECK(count_files(dir, ".bin") == 1);

        // an entry that ages while the server runs is deleted on the next write
        find_entry(t, e1.tokens)->mtime -= (int64_t) 8 * 86400 * 1000000000LL;
        CHECK(write_entry(t, e3));
        CHECK(t.entries.size() == 1 && t.entries.front().tokens == e3.tokens);
        CHECK(count_files(dir, ".bin") == 1);
    }
}

// mtmd's test chunks (5 text tokens, then the image "image_1") with the image renamed to image_id, then n_text tokens
static server_tokens make_media_prompt(const char * image_id, int seed, size_t n_text) {
    mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
    server_tokens st(chunks, true);
    for (size_t i = 0; i < n_text; ++i) {
        st.push_back((llama_token) (seed * 100000 + i));
    }
    std::vector<char> buf = st.serialize();
    std::string bytes(buf.begin(), buf.end());
    const size_t pos = bytes.find("image_1");
    CHECK(pos != std::string::npos && strlen(image_id) == 7);
    memcpy(buf.data() + pos, image_id, 7);
    llama_tokens packed(buf.size() / sizeof(llama_token));
    memcpy(packed.data(), buf.data(), packed.size() * sizeof(llama_token));
    return server_tokens::deserialize(packed, true);
}

static void test_media_entries(const std::string & root) {
    const std::string dir = root + "/media";
    const entry_data d = make_entry(31, 1, 256*1024, 1);
    server_tokens a = make_media_prompt("image_1", 31, 300);
    CHECK(a.has_media() && a.size() > 5 + 300);

    {
        server_prompt_disk_tier t = make_tier(dir, "k", 0);
        CHECK(t.write({}, d.main, d.drft, d.ckpts, d.spec, {}, SIZE_MAX, &a));
        CHECK(t.n_match() == 1);
        CHECK(t.entries.front().media != nullptr);
        CHECK(t.entries.front().tokens.size() == a.size());
        CHECK(t.entries.front().tokens[5] == LLAMA_TOKEN_NULL);
        // the same prompt again: already on disk, nothing written
        CHECK(t.write({}, d.main, d.drft, d.ckpts, d.spec, {}, SIZE_MAX, &a));
        CHECK(count_files(dir, ".bin") == 1);
    }
    {
        // after a restart the entry is indexed with its chunk
        server_prompt_disk_tier t = make_tier(dir, "k", 0);
        CHECK(t.n_match() == 1);
        const auto & e = t.entries.front();
        CHECK(e.media != nullptr && e.tokens.size() == a.size());

        server_tokens longer = make_media_prompt("image_1", 31, 400);
        CHECK(server_prompt_disk_lcp(e, longer) == a.size());
        // another image at the same place, or text where the image was: the prefix ends at the image
        server_tokens other = make_media_prompt("image_2", 31, 400);
        CHECK(server_prompt_disk_lcp(e, other) == 5);
        server_tokens text(llama_tokens{1, 2, 3, 4, 5, 6, 7}, true);
        CHECK(server_prompt_disk_lcp(e, text) == 5);

        // the read returns the serialized prompt, which deserializes to the same cells and chunk
        server_prompt_disk_record r;
        CHECK(t.read(t.entries.begin(), r));
        CHECK(r.main == d.main && r.checkpoints.size() == d.ckpts.size());
        server_tokens back = server_tokens::deserialize(r.tokens, true);
        CHECK(back.has_media() && back.size() == a.size());
        CHECK(back.get_common_prefix(a) == a.size());

        // a longer prompt with the same image supersedes it; one with another image does not
        CHECK(t.write({}, d.main, d.drft, d.ckpts, d.spec, {}, SIZE_MAX, &longer));
        CHECK(t.n_match() == 1 && t.entries.front().tokens.size() == longer.size());
        CHECK(t.write({}, d.main, d.drft, d.ckpts, d.spec, {}, SIZE_MAX, &other));
        CHECK(t.n_match() == 2);
    }
    {
        // the RAM tier spills a prompt with media to disk
        const std::string dir2 = root + "/media-spill";
        server_prompt_cache pc(1024, 0);
        pc.disk = make_tier(dir2, "k", 0);
        server_prompt p;
        p.tokens = make_media_prompt("image_1", 32, 100);
        CHECK(pc.alloc(p, 1*MiB, 0, nullptr, {}) != nullptr);
        pc.flush_to_disk();
        CHECK(pc.disk.n_match() == 1 && pc.disk.entries.front().media != nullptr);
    }
}
// a cache entry keeps the adapter scales its KV state was computed with: in RAM, through the staging area, and on disk
static void test_lora_scales(const std::string & root) {
    const std::string dir = root + "/lora";
    server_prompt_cache pc(1024, 0);
    pc.disk = make_tier(dir, "k", 0);

    server_prompt p;
    p.tokens      = server_tokens(make_entry(5, 300, 0).tokens, false);
    p.lora_scales = {0.0f, 0.5f};

    auto * e = pc.alloc(p, 1*MiB, 0);
    CHECK(e != nullptr && e->prompt.lora_scales == p.lora_scales);
    CHECK(e->prompt.clone().lora_scales == p.lora_scales);
    pc.flush_to_disk();

    server_prompt q;
    q.tokens      = server_tokens(make_entry(6, 300, 0).tokens, false);
    q.lora_scales = {1.0f};
    pc.limit_size = 1*MiB;
    auto * st = pc.alloc(q, 2*MiB, 0);
    CHECK(st != nullptr && pc.staging_pending && st->prompt.lora_scales == q.lora_scales);
    pc.update();

    server_prompt_disk_tier t = make_tier(dir, "k", 0);
    CHECK(t.n_match() == 2);
    server_prompt_disk_record r;
    CHECK(t.read(find_entry(t, p.tokens.get_text_tokens()), r) && r.lora_scales == p.lora_scales);
    CHECK(t.read(find_entry(t, q.tokens.get_text_tokens()), r) && r.lora_scales == q.lora_scales);

    // no adapters: an empty list round-trips
    const entry_data n = make_entry(8, 50, 4096);
    CHECK(write_entry(t, n));
    CHECK(t.read(find_entry(t, n.tokens), r) && r.lora_scales.empty() && same(r, n));
}

static void test_disk_lookup_ram(const std::string & root) {
    server_prompt_cache cache(16, 0);
    cache.fit_ram = true;
    cache.disk = make_tier(root + "/fit-lookup", "k", 0);
    const auto data = make_entry(40, 256 * 1024, 1, 0);
    CHECK(write_entry(cache.disk, data));
    if (cache.disk.entries.empty()) {
        return;
    }
    const std::string file = cache.disk.entries.front().file;
    int ram_reads = 0;
    cache.available_ram = [&]() { ++ram_reads; return 4 * GiB; };

    server_tokens request(data.tokens, true);
    server_prompt prompt;
    allocation_probe::bytes = data.tokens.size() * sizeof(llama_token);
    allocation_probe::hits = 0;
    allocation_probe::active = true;
    {
        const server_tokens copied(data.tokens, false);
        allocation_probe::active = false;
        CHECK(copied.size() == data.tokens.size());
    }
    CHECK(allocation_probe::hits == 1);
    allocation_probe::hits = 0;
    allocation_probe::active = true;
    const bool loaded = cache.load(prompt, request, nullptr, nullptr, 0, nullptr);
    allocation_probe::active = false;
    CHECK(!loaded && ram_reads == 1 && prompt.tokens.empty());
    CHECK(allocation_probe::hits == 0);
    CHECK(fs::exists(file) && cache.disk.n_match() == 1 && cache.disk.n_removed_bad == 0);

    // A different first token has no disk match and must not reach state restore.
    request = server_tokens(llama_tokens{1}, true);
    ram_reads = 0;
    CHECK(cache.load(prompt, request, nullptr, nullptr, 0, nullptr));
    CHECK(ram_reads == 0 && prompt.tokens.empty());

    for (size_t count : {data.tokens.size() / 4 - 1, data.tokens.size() / 4}) {
        request = server_tokens(data.tokens, true);
        request.keep_first(count);
        ram_reads = 0;
        const bool too_short = count < data.tokens.size() / 4;
        CHECK(cache.load(prompt, request, nullptr, nullptr, 0, nullptr) == too_short);
        CHECK(ram_reads == (too_short ? 0 : 1) && prompt.tokens.empty());
    }
    request = server_tokens(llama_tokens{LLAMA_TOKEN_NULL}, true);
    ram_reads = 0;
    CHECK(cache.load(prompt, request, nullptr, nullptr, 0, nullptr));
    CHECK(ram_reads == 0);

    // The skipped entry remains readable when RAM is available again.
    server_prompt_disk_record record;
    CHECK(cache.disk.read(cache.disk.entries.begin(), record));
    CHECK(same(record, data));
}

static void test_disk_restore_full_ram_cache(const std::string & root) {
    // A restored disk entry goes to the slot, not into the RAM entries, so a nearly full --cache-ram must not refuse it.
    server_prompt_cache cache(16, 0);
    cache.fit_ram = true;
    cache.spare_max_n = 0;
    cache.available_ram = []() { return 16 * GiB; };
    cache.disk = make_tier(root + "/full-ram-cache", "k", 0);
    const auto data = make_entry(41, 4096, 4 * MiB, 0);
    CHECK(write_entry(cache.disk, data));

    server_prompt other;
    other.tokens = server_tokens(llama_tokens{1}, false);
    CHECK(cache.alloc(other, 14 * MiB, 0) != nullptr);
    CHECK(cache.disk_read_budget() < 4 * MiB);

    // The admission check sees a disk entry only after its read, so it proves the read without a llama_context.
    size_t n_read = 0;
    cache.admit = [&](const server_prompt & p, uint64_t, uint64_t, bool, int32_t, common_speculative *) {
        n_read = p.tokens.size();
        return pc_admit::reason::spec_unsupported;
    };
    server_prompt prompt;
    CHECK(cache.load(prompt, server_tokens(data.tokens, false), nullptr, nullptr, 0, nullptr));
    CHECK(n_read == data.tokens.size());
    CHECK(cache.states.size() == 1 && cache.size() <= cache.limit_size);

    // Low free host RAM still refuses it.
    cache.admit_refused_disk.clear();
    cache.available_ram = []() { return 4 * GiB; };
    n_read = 0;
    CHECK(!cache.load(prompt, server_tokens(data.tokens, false), nullptr, nullptr, 0, nullptr));
    CHECK(n_read == 0 && cache.disk.n_match() == 1);
}

static void test_disk_pin_hit_below_25pct(const std::string & root) {
    // GH #143: A 51K conversation on disk with a 6K pinned system+lorebook checkpoint (~11.7% < 25%)
    // must hit the disk tier for a new tab sharing that 6K prefix (both immediately and after restart!).
    const std::string dir = root + "/disk-pin-hit";
    entry_data big = make_entry(70, 51200, 128, 0);
    {
        common_prompt_checkpoint ck;
        ck.n_tokens = 6000;
        ck.id_task  = 1;
        ck.pos_min  = 0;
        ck.pos_max  = 5999;
        ck.pinned   = true;
        ck.data_tgt = std::vector<uint8_t>(256, 0x42);
        big.ckpts.push_back(std::move(ck));
    }

    auto verify_hits = [&](server_prompt_cache & cache) {
        int ram_reads = 0;
        // Return 4 GiB (< 5 GiB floor) so disk_read_budget() == 0: load() hits the disk entry,
        // invokes available_ram exactly once, and cleanly refuses the read without needing a llama_context!
        cache.fit_ram = true;
        cache.available_ram = [&]() { ++ram_reads; return 4 * GiB; };

        // 1. New 8K tab sharing the 6K prefix (f_keep = 6000 / 51200 = 0.117 < 0.25) -> MUST hit disk!
        llama_tokens tab_toks(big.tokens.begin(), big.tokens.begin() + 6000);
        for (int i = 0; i < 2000; ++i) {
            tab_toks.push_back(900000 + i);
        }
        server_tokens req_hit(tab_toks, true);
        server_prompt prompt_empty;
        ram_reads = 0;
        CHECK(!cache.load(prompt_empty, req_hit, nullptr, nullptr, 0, nullptr));
        CHECK(ram_reads == 1);

        // 2. Even when the slot currently holds a shorter 3K prompt sharing 500 tokens (f_keep = 0.167 > 0.117),
        //    the 6K disk checkpoint hit MUST still win over the 500-token slot prefix!
        llama_tokens slot_toks(big.tokens.begin(), big.tokens.begin() + 500);
        for (int i = 0; i < 2500; ++i) {
            slot_toks.push_back(800000 + i);
        }
        server_prompt prompt_slot;
        prompt_slot.tokens = server_tokens(slot_toks, true);
        ram_reads = 0;
        CHECK(!cache.load(prompt_slot, req_hit, nullptr, nullptr, 0, nullptr));
        CHECK(ram_reads == 1);

        // 3. New tab sharing only 1,500 tokens (< 2,048 pin_hit_min and < 6,000 checkpoint) -> MUST NOT hit disk!
        llama_tokens short_toks(big.tokens.begin(), big.tokens.begin() + 1500);
        for (int i = 0; i < 2500; ++i) {
            short_toks.push_back(950000 + i);
        }
        server_tokens req_short(short_toks, true);
        server_prompt prompt_short;
        ram_reads = 0;
        CHECK(cache.load(prompt_short, req_short, nullptr, nullptr, 0, nullptr));
        CHECK(ram_reads == 0);
    };

    // Pass 1: In-session write()
    {
        server_prompt_cache cache(16, 0);
        cache.disk = make_tier(dir, "k-pin", 0);
        CHECK(write_entry(cache.disk, big));
        CHECK(cache.disk.entries.size() == 1);
        CHECK(cache.disk.entries.front().checkpoint_n_tokens.size() == 1);
        CHECK(cache.disk.entries.front().checkpoint_n_tokens[0] == 6000);
        verify_hits(cache);
    }

    // Pass 2: After restart (parse_header() recovers checkpoint_n_tokens from v5 file on disk!)
    {
        server_prompt_cache cache(16, 0);
        cache.disk = make_tier(dir, "k-pin", 0);
        CHECK(cache.disk.entries.size() == 1);
        CHECK(cache.disk.entries.front().checkpoint_n_tokens.size() == 1);
        CHECK(cache.disk.entries.front().checkpoint_n_tokens[0] == 6000);
        verify_hits(cache);
    }
}

static void test_owned_spec_state(const std::string & root) {
    const size_t payload = 8 * MiB;
    for (const bool fit : {false, true}) {
        for (const uint64_t gib : {16, 32, 64, 128}) {
            server_prompt_cache pc(16, 1024);
            pc.fit_ram = fit;
            pc.available_ram = [gib]() { return gib * GiB; };
            pc.disk = make_tier(root + "/owned-spec-" + std::to_string(fit) + "-" + std::to_string(gib), "k", 0);
            server_prompt p;
            p.tokens = server_tokens(llama_tokens{31, 32}, false);
            std::vector<uint8_t> spec(payload, 91);
            const uint8_t * storage = spec.data();
            allocation_probe::bytes = payload;
            allocation_probe::hits = 0;
            allocation_probe::active = true;
            auto * entry = pc.alloc(p, MiB, 0, nullptr, std::move(spec));
            allocation_probe::active = false;
            CHECK(allocation_probe::hits == 0);
            CHECK(entry != nullptr);
            if (!entry) {
                continue;
            }
            CHECK(entry->data.spec.data() == storage && entry->data.spec.size() == payload);
            CHECK(std::all_of(entry->data.spec.begin(), entry->data.spec.end(), [](uint8_t b) { return b == 91; }));
            pc.flush_to_disk();
            CHECK(pc.disk.n_match() == 1);
            if (pc.disk.entries.empty()) {
                continue;
            }
            server_prompt_disk_record rec;
            CHECK(pc.disk.read(pc.disk.entries.begin(), rec));
            CHECK(rec.tokens == p.tokens.get_text_tokens() && rec.spec == entry->data.spec);
        }
    }

    // Moving a short vector still transfers its full backing storage.
    server_prompt_cache pc(16, 1024);
    pc.fit_ram = true;
    pc.available_ram = []() { return 16 * GiB; };
    server_prompt p;
    p.tokens = server_tokens(llama_tokens{31, 32}, false);
    std::vector<uint8_t> spec(1, 91);
    spec.reserve(17 * MiB);
    CHECK(pc.alloc(p, MiB, 0, nullptr, std::move(spec)) == nullptr);
    CHECK(pc.states.empty() && !pc.staging_pending);
    spec = std::vector<uint8_t>(1, 91);
    spec.reserve(7 * MiB);
    auto * entry = pc.alloc(p, 8 * MiB, 0, nullptr, std::move(spec));
    CHECK(entry && entry->data.spec.size() == 1 && entry->data.spec[0] == 91);
    CHECK(pc.size() >= 15 * MiB && pc.size() <= pc.limit_size);
}

static void test_fit_ram(const std::string & root) {
    std::unique_ptr<server_prompt_cache> pc;
    server_prompt_cache::configure(pc, 16, 1024, true);
    CHECK(pc && pc->fit_ram && pc->spare_max_n == 0);
    pc->available_ram = []() { return 6 * GiB; };
    pc->disk = make_tier(root + "/fit", "k", 0);

    server_prompt p;
    p.tokens = server_tokens(make_entry(3, 300, 0).tokens, false);
    CHECK(pc->alloc(p, 17 * MiB, 0) == nullptr);
    CHECK(!pc->staging_pending && pc->size() == 0);
    CHECK(pc->alloc(p, SIZE_MAX, 1) == nullptr);

    auto * entry = pc->alloc(p, MiB, 0);
    CHECK(entry != nullptr && pc->size() <= pc->limit_size);
    CHECK(entry && entry->data.main.capacity() == MiB);
    pc->flush_to_disk();
    CHECK(pc->disk.n_match() == 1);

    // Budget failures keep the disk file; a later read with room still works.
    const auto it = pc->disk.entries.begin();
    const std::string file = it->file;
    server_prompt_disk_record rec;
    CHECK(!pc->disk.read(it, rec, 4 * MiB));
    CHECK(rec.main.empty() && rec.tokens.empty() && fs::exists(file));
    CHECK(pc->disk.n_match() == 1);
    CHECK(pc->disk.read(it, rec, 6 * MiB));
    CHECK(rec.main.size() == MiB && rec.tokens == p.tokens.get_text_tokens());

    // Every allocation debit matters: one byte below the full independently summed
    // budget must fail, and the exact budget must restore the complete record.
    for (int variant = 0; variant < 6; ++variant) {
        auto data = make_entry(20 + variant, variant == 0 ? 1000 : 3, variant == 1 ? 1000 : 1, variant == 2 ? 1 : 0);
        if (variant == 4) { data.drft.resize(1000, 27); }
        if (variant == 5) { data.spec.resize(1000, 35); }
        const std::vector<float> scales(variant == 3 ? 1000 : 0, 0.5f);
        auto tier = make_tier(root + "/fit-debits-" + std::to_string(variant), "k", 0);
        CHECK(tier.write(data.tokens, data.main, data.drft, data.ckpts, data.spec, scales));
        const auto record = tier.entries.begin();
        size_t need = 4 * MiB + 2 + 2 * data.tokens.size() * sizeof(llama_token) + data.main.size() + data.drft.size() + data.spec.size() + scales.size() * sizeof(float);
        for (const auto & checkpoint : data.ckpts) {
            need += sizeof(common_prompt_checkpoint) + 2 * sizeof(void *) + checkpoint.data_tgt.size() + checkpoint.data_dft.size() + checkpoint.data_spec.size();
        }
        CHECK(!tier.read(record, rec, need - 1));
        CHECK(fs::exists(record->file) && tier.n_removed_bad == 0 && rec.main.empty());
        CHECK(tier.read(record, rec, need));
        CHECK(same(rec, data) && rec.lora_scales == scales);
    }

    // Retained checkpoint capacity counts when the slot hands it over by move.
    server_prompt move_prompt;
    move_prompt.tokens = server_tokens(llama_tokens{100, 101}, false);
    auto & checkpoint = move_prompt.checkpoints.emplace_back();
    checkpoint.data_tgt.reserve(9 * MiB);
    checkpoint.data_tgt.assign(8 * MiB, 0);
    CHECK(pc->alloc(move_prompt, 7 * MiB, 0, &move_prompt.checkpoints) == nullptr);
    CHECK(move_prompt.checkpoints.size() == 1);
    auto * moved = pc->alloc(move_prompt, 6 * MiB, 0, &move_prompt.checkpoints);
    CHECK(moved && move_prompt.checkpoints.empty());
    CHECK(moved && moved->prompt.checkpoints.front().data_tgt.capacity() >= 9 * MiB);
    CHECK(pc->size() >= 15 * MiB && pc->size() <= pc->limit_size);

    // Low live RAM blocks both flush and eviction before writer buffers/token copies.
    server_prompt_cache low(16, 0);
    low.fit_ram = true;
    low.spare_max_n = 0;
    low.available_ram = []() { return 6 * GiB; };
    low.disk = make_tier(root + "/fit-low-writer", "k", 0);
    CHECK(low.alloc(p, 12 * MiB, 0) != nullptr);
    low.available_ram = []() { return 4 * GiB; };
    low.flush_to_disk();
    CHECK(low.disk.n_match() == 0 && low.states.size() == 1);
    server_prompt low_next;
    low_next.tokens = server_tokens(llama_tokens{999}, false);
    CHECK(low.alloc(low_next, 8 * MiB, 0) == nullptr);
    CHECK(low.disk.n_match() == 0 && low.states.empty());
    CHECK(!low.disk.write({1}, {2}, {}, {}, {}, {}, 4 * MiB));
    CHECK(low.disk.entries.empty());

    // A cached token vector can retain storage after a prefix is kept.
    // Its unused backing memory must force eviction before another allocation.
    server_prompt_cache retained(16, 0);
    retained.fit_ram = true;
    retained.spare_max_n = 0;
    retained.available_ram = []() { return 6 * GiB; };
    auto * retained_entry = retained.alloc(p, MiB, 0);
    CHECK(retained_entry != nullptr);
    if (retained_entry) {
        while (retained_entry->prompt.tokens.size() < MiB) {
            retained_entry->prompt.tokens.push_back(1);
        }
        retained_entry->prompt.tokens.keep_first(p.tokens.size());
        CHECK(retained.size() >= 5 * MiB);
        server_prompt next;
        next.tokens = server_tokens(llama_tokens{999}, false);
        CHECK(retained.alloc(next, 13 * MiB, 0) != nullptr);
        CHECK(retained.states.size() == 1 && retained.size() <= retained.limit_size);
    }

    // A loaded projector marks even text-only prompts as multimodal-capable.
    // Automatic RAM accounting must not use the text-only get_tokens accessor.
    server_prompt_cache projector(16, 0);
    projector.fit_ram = true;
    projector.spare_max_n = 0;
    projector.available_ram = []() { return 6 * GiB; };
    projector.disk = make_tier(root + "/fit-projector", "k", 0);
    server_prompt text;
    text.tokens = server_tokens(llama_tokens{41, 42, 43}, true);
    CHECK(text.tokens.has_mtmd && !text.tokens.has_media());
    auto * text_entry = projector.alloc(text, MiB, 0);
    CHECK(text_entry != nullptr);
    if (text_entry) {
        CHECK(text_entry->prompt.tokens.has_mtmd);
        const size_t token_bytes = text_entry->prompt.tokens.capacity() * sizeof(llama_token);
        CHECK(token_bytes >= 3 * sizeof(llama_token));
        CHECK(projector.size() >= MiB + token_bytes);
        projector.flush_to_disk();
        CHECK(projector.disk.n_match() == 1);
        server_prompt_disk_record restored;
        CHECK(projector.disk.read(projector.disk.entries.begin(), restored, projector.disk_read_budget()));
        CHECK(restored.tokens == text.tokens.get_text_tokens() && restored.main.size() == MiB);
    }

    // Automatic RAM accounting (fit_ram=true) must also cache prompts with media chunks as placeholders
    // and spill/flush them to the disk tier while respecting the 5 GiB RAM floor.
    {
        server_prompt media_p;
        media_p.tokens = make_media_prompt("image_3", 55, 120);
        CHECK(media_p.tokens.has_media());
        auto * media_entry = projector.alloc(media_p, MiB, 0);
        CHECK(media_entry != nullptr);
        if (media_entry) {
            CHECK(media_entry->prompt.tokens.has_media());
            CHECK(projector.size() >= 2 * MiB + media_entry->prompt.tokens.media_placeholder_ram_bytes());
            projector.flush_to_disk();
            bool saw_media = false;
            for (auto it_m = projector.disk.entries.begin(); it_m != projector.disk.entries.end(); ++it_m) {
                if (it_m->media != nullptr) {
                    saw_media = true;
                    server_prompt_disk_record restored;
                    CHECK(projector.disk.read(it_m, restored, projector.disk_read_budget()));
                    server_tokens back = server_tokens::deserialize(restored.tokens, true);
                    CHECK(back.has_media() && back.size() == media_p.tokens.size());
                }
            }
            CHECK(saw_media);
        }

        // Over-limit media prompt under explicit --cache-ram (fit_ram=false) stages directly to disk.
        server_prompt_cache small_ram(1, 0);
        small_ram.disk = make_tier(root + "/media-overlimit-stage", "k", 0);
        server_prompt big_media;
        big_media.tokens = make_media_prompt("image_4", 56, 120);
        auto * staged = small_ram.alloc(big_media, 2 * MiB, 0);
        CHECK(staged == &small_ram.staging && small_ram.staging_pending);
        if (staged) {
            std::fill(staged->data.main.begin(), staged->data.main.end(), uint8_t(7));
            small_ram.flush_to_disk();
            CHECK(!small_ram.staging_pending && small_ram.disk.n_match() == 1);
            CHECK(small_ram.disk.entries.front().media != nullptr);
        }
    }

    // The live floor can stop a sub-limit save after RAM use grows.
    pc->available_ram = []() { return 5 * GiB + MiB; };
    server_prompt q;
    q.tokens = server_tokens(make_entry(9, 300, 0).tokens, false);
    CHECK(pc->alloc(q, 2 * MiB, 0) == nullptr);
    CHECK(!pc->staging_pending);
    CHECK(pc->disk_read_budget() == MiB - MiB / 5);
    pc->available_ram = []() { return 4 * GiB; };
    CHECK(pc->disk_read_budget() == 0);

    // Reload must drop a prior positive cache when the new fit selects zero.
    server_prompt_cache::configure(pc, 0, 1024, true);
    CHECK(!pc);
    server_prompt_cache::configure(pc, 16, 1024, true);
    CHECK(pc && pc->states.empty() && pc->spare.empty() && !pc->staging_pending);
    CHECK(pc->limit_size == 16 * MiB);
    server_prompt_cache::configure(pc, 0, 1024, true);
    CHECK(!pc);
}

static void test_loop_passes_disk(const std::string & root) {
    const std::string dir = root + "/loop-passes";
    server_prompt_disk_tier t = make_tier(dir, "k", 0);
    entry_data e2 = make_entry(1, 20, 512);
    entry_data e4 = make_entry(1, 20, 512);
    e4.main[0] ^= 0xff;
    // Different loop pass counts on identical token prefixes must neither dedupe nor supersede each other.
    CHECK(t.write(e2.tokens, e2.main, e2.drft, e2.ckpts, e2.spec, {}, SIZE_MAX, nullptr, 2));
    CHECK(t.write(e4.tokens, e4.main, e4.drft, e4.ckpts, e4.spec, {}, SIZE_MAX, nullptr, 4));
    CHECK(t.entries.size() == 2);

    // Reopen directory to exercise header scanning and verify loop_passes survives restart + checksum.
    server_prompt_disk_tier t2 = make_tier(dir, "k", 0);
    CHECK(t2.entries.size() == 2);
    int n_p2 = 0, n_p4 = 0;
    for (auto it = t2.entries.begin(); it != t2.entries.end(); ++it) {
        server_prompt_disk_record rec;
        CHECK(t2.read(it, rec, SIZE_MAX));
        CHECK(rec.loop_passes == it->loop_passes);
        if (rec.loop_passes == 2) {
            CHECK(rec.main == e2.main);
            n_p2++;
        } else if (rec.loop_passes == 4) {
            CHECK(rec.main == e4.main);
            n_p4++;
        }
    }
    CHECK(n_p2 == 1 && n_p4 == 1);
}

// GH #143: on hybrid/recurrent/SWA models (require_ckpt_on_cut), load() must skip partial-prefix RAM entries
// whose checkpoints are all past the common prefix instead of spending 0.7-0.8 s restoring and erasing them.
static void test_skip_unresumable_restore() {
    server_prompt_cache pc(64, 0);
    pc.require_ckpt_on_cut = true;
    pc.live_cut_max        = 0;
    pc.n_swa_window        = 0;
    pc.ckpt_needs_dft      = false;

    // Cached entry of 100 tokens with a single checkpoint at token 60 (past lcp=40).
    llama_tokens toks_cached(100);
    for (int i = 0; i < 100; ++i) {
        toks_cached[i] = 1000 + i;
    }
    server_prompt cached;
    cached.tokens = server_tokens(toks_cached, false);
    auto & ck = cached.checkpoints.emplace_back();
    ck.pos_min  = 50;
    ck.pos_max  = 59;
    ck.n_tokens = 60;
    ck.data_tgt.assign(16, 1);

    auto * ent = pc.alloc(cached, 64, 0);
    CHECK(ent != nullptr);
    if (ent) {
        std::fill(ent->data.main.begin(), ent->data.main.end(), uint8_t(3));
    }
    CHECK(pc.states.size() == 1);

    // New prompt shares 40 tokens (f_keep = 0.40 >= 0.25) — no checkpoint <= 40, so load() must skip without
    // touching ctx_tgt (nullptr) and without erasing the RAM entry!
    llama_tokens toks_new(100);
    for (int i = 0; i < 40; ++i) {
        toks_new[i] = 1000 + i;
    }
    for (int i = 40; i < 100; ++i) {
        toks_new[i] = 9000 + i;
    }
    server_tokens query(toks_new, false);
    server_prompt slot_prompt;
    CHECK(pc.load(slot_prompt, query, nullptr, nullptr, 0));
    CHECK(slot_prompt.tokens.empty());
    CHECK(pc.states.size() == 1); // doomed entry preserved in RAM, not destroyed

    // Verify that with a checkpoint at token 32 (<= 40), load() DOES pick it (admit hook observes selection).
    if (!pc.states.empty()) {
        auto & ck2 = pc.states.front().prompt.checkpoints.emplace_front();
        ck2.pos_min  = 24;
        ck2.pos_max  = 31;
        ck2.n_tokens = 32;
        ck2.data_tgt.assign(16, 2);
    }
    bool saw_admit_call = false;
    pc.admit = [&](const server_prompt &, uint64_t, uint64_t, bool, int32_t, common_speculative *) {
        saw_admit_call = true;
        return pc_admit::reason::empty_target_state; // refuse before restore() dereferences null ctx_tgt
    };
    CHECK(pc.load(slot_prompt, query, nullptr, nullptr, 0));
    CHECK(saw_admit_call);

    // Two-entry fallback: Entry A has higher f_keep (0.40) but no checkpoint <= 40; Entry B has lower f_keep (0.30)
    // with a valid checkpoint at 24. load() must skip A and pick B.
    server_prompt_cache pc2(64, 0);
    pc2.require_ckpt_on_cut = true;
    server_prompt ent_a;
    ent_a.tokens = server_tokens(toks_cached, false);
    auto & cka = ent_a.checkpoints.emplace_back();
    cka.pos_min = 50; cka.pos_max = 59; cka.n_tokens = 60; cka.data_tgt.assign(16, 1);
    CHECK(pc2.alloc(ent_a, 64, 0) != nullptr);

    llama_tokens toks_b(100);
    for (int i = 0; i < 30; ++i) toks_b[i] = 1000 + i;
    for (int i = 30; i < 100; ++i) toks_b[i] = 7000 + i;
    server_prompt ent_b;
    ent_b.tokens = server_tokens(toks_b, false);
    auto & ckb = ent_b.checkpoints.emplace_back();
    ckb.pos_min = 16; ckb.pos_max = 23; ckb.n_tokens = 24; ckb.data_tgt.assign(16, 2);
    CHECK(pc2.alloc(ent_b, 64, 0) != nullptr);

    int picked_ckpts = -1;
    int64_t picked_ckpt_n = -1;
    pc2.admit = [&](const server_prompt & pr, uint64_t, uint64_t, bool, int32_t, common_speculative *) {
        picked_ckpts = (int) pr.checkpoints.size();
        picked_ckpt_n = pr.checkpoints.empty() ? -1 : pr.checkpoints.front().n_tokens;
        return pc_admit::reason::empty_target_state;
    };
    CHECK(pc2.load(slot_prompt, query, nullptr, nullptr, 0));
    CHECK(picked_ckpts == 1 && picked_ckpt_n == 24);
}

// states computed with another vector, strength, mode or layer range must not be found again
static void test_cvec_key(const std::string & root) {
    const std::string a = root + "/cvec-a.gguf";
    const std::string b = root + "/cvec-b.gguf";
    std::ofstream(a) << "vector a";
    std::ofstream(b) << "vector b, longer";

    common_params params;
    params.control_vector_layer_start = 4;
    CHECK(server_prompt_cache_cvec_key(params).empty()); // a range without a vector does nothing

    params.control_vectors = {{ 1.0f, a }};
    params.control_vector_layer_start = 1;
    params.control_vector_layer_end   = 48;
    const std::string base = server_prompt_cache_cvec_key(params);
    CHECK(!base.empty() && base == server_prompt_cache_cvec_key(params));

    std::vector<std::string> keys = { base };
    auto differs = [&](common_params p) {
        const std::string k = server_prompt_cache_cvec_key(p);
        CHECK(std::find(keys.begin(), keys.end(), k) == keys.end());
        keys.push_back(k);
    };
    common_params p = params; p.control_vector_layer_start = 2;                differs(p);
    p = params; p.control_vector_layer_end = 47;                              differs(p);
    p = params; p.control_vector_layer_start = 14; p.control_vector_layer_end = 8; differs(p);
    p = params; p.control_vector_mode = LLAMA_CVEC_MODE_PROJECT;              differs(p);
    p = params; p.control_vectors[0].strength = 0.5f;                         differs(p);
    p = params; p.control_vectors[0].fname = b;                               differs(p);
    p = params; p.control_vectors.push_back({ 1.0f, b });                     differs(p);
}

static void test_ckpt_div_plan_helpers() {
    // GH #143: common_prefix 10,188 with earliest checkpoint above it (e.g. 10,240 -> restarted at 0)
    // snaps down to ubatch boundary 8,192 (for both ub 2048 and ub 4096).
    CHECK(server_ckpt_div_should_hint(10188, 0, 20000, 2048));
    CHECK(server_ckpt_plan_div_target(0, 20000, 2048, 10188) == 8192);
    CHECK(server_ckpt_div_should_hint(10188, 0, 20000, 4096));
    CHECK(server_ckpt_plan_div_target(0, 20000, 4096, 10188) == 8192);

    // Restart already at or above the snapped ubatch boundary: no hint needed
    CHECK(!server_ckpt_div_should_hint(10188, 8192, 20000, 2048));
    CHECK(!server_ckpt_div_should_hint(10188, 10188, 20000, 2048));

    // Restart at 4,096 with ub 2,048 still benefits from pinning 8,192
    CHECK(server_ckpt_div_should_hint(10188, 4096, 20000, 2048));
    CHECK(server_ckpt_plan_div_target(4096, 20000, 2048, 10188) == 8192);

    // Non-aligned plan_base snaps relative to plan_base so batch.size() % n_ubatch == 0
    CHECK(server_ckpt_plan_div_target(5000, 20000, 2048, 10188) == 9096);

    // Substantial-prefix guard (>= max(2048, n_ubatch))
    CHECK(!server_ckpt_div_should_hint(1500, 0, 20000, 512));
    CHECK(!server_ckpt_div_should_hint(2047, 0, 20000, 512));
    CHECK(server_ckpt_div_should_hint(2048, 0, 20000, 512));

    // Cold plan_base == 0 guard when snapped boundary < n_ubatch (e.g. 2500 with ub 4096)
    CHECK(server_ckpt_plan_div_target(0, 20000, 4096, 2500) == -1);
    CHECK(!server_ckpt_div_should_hint(2500, 0, 20000, 4096));

    // Invalid / out-of-range guards
    CHECK(server_ckpt_plan_div_target(0, 20000, 2048, -1) == -1);
    CHECK(server_ckpt_plan_div_target(0, 20000, 0, 10188) == -1);
    CHECK(server_ckpt_plan_div_target(0, 8192, 2048, 10188) == -1);
    CHECK(server_ckpt_plan_div_target(8192, 20000, 2048, 9000) == -1);

    // Insert helper: appends (pos, 5) once and skips duplicates at the same position
    std::vector<std::pair<int64_t, int>> targets = { {4096, 0}, {16384, 4} };
    CHECK(server_ckpt_plan_insert_div_target(targets, 0, 20000, 2048, 10188, 5) == 8192);
    CHECK(targets.size() == 3 && targets.back().first == 8192 && targets.back().second == 5);
    // Duplicate at 8192 skipped
    CHECK(server_ckpt_plan_insert_div_target(targets, 0, 20000, 2048, 10188, 5) == -1);
    CHECK(targets.size() == 3);
    // Duplicate against existing sys-pin at 4096 skipped
    CHECK(server_ckpt_plan_insert_div_target(targets, 0, 20000, 2048, 5000, 5) == -1);
    CHECK(targets.size() == 3);
}

static void test_ram_pin_hit_below_25pct() {
    // GH #143 parity with disk tier: a RAM entry with ANY valid saved checkpoint >= pin_hit_min()
    // (even unpinned!) inside the common prefix must qualify below 25% overlap and beat a shorter slot prefix,
    // without removing the entry from RAM.
    auto make_big_prompt = [](int seed, bool pinned, bool has_tgt, bool has_dft) {
        server_prompt p;
        llama_tokens toks(51200);
        for (size_t i = 0; i < toks.size(); ++i) {
            toks[i] = (llama_token) (seed * 100000 + i);
        }
        p.tokens = server_tokens(toks, true);
        common_prompt_checkpoint ck;
        ck.n_tokens = 6000;
        ck.id_task  = 1;
        ck.pos_min  = 0;
        ck.pos_max  = 5999;
        ck.pinned   = pinned;
        if (has_tgt) { ck.data_tgt.assign(256, 0x42); }
        if (has_dft) { ck.data_dft.assign(64, 0x24); }
        p.checkpoints.push_back(std::move(ck));
        return p;
    };

    // 1. Unpinned valid saved checkpoint hits below 25% (f_keep = 6000/51200 = 0.117 < 0.25)
    {
        server_prompt_cache pc(64, 0);
        pc.require_ckpt_on_cut = true;
        server_prompt big = make_big_prompt(71, /*pinned=*/ false, /*has_tgt=*/ true, /*has_dft=*/ false);
        auto * ent = pc.alloc(big, 128, 0);
        CHECK(ent != nullptr);
        std::fill(ent->data.main.begin(), ent->data.main.end(), uint8_t(5));

        llama_tokens tab_toks(big.tokens.size());
        tab_toks.resize(8000);
        for (int i = 0; i < 6000; ++i) { tab_toks[i] = big.tokens[i]; }
        for (int i = 6000; i < 8000; ++i) { tab_toks[i] = 900000 + i; }
        server_tokens req_hit(tab_toks, true);

        bool saw_hit = false;
        pc.admit = [&](const server_prompt & pr, uint64_t, uint64_t, bool, int32_t, common_speculative *) {
            saw_hit = pr.tokens.size() == 51200;
            return pc_admit::reason::empty_target_state; // stop before restore() touches null ctx_tgt
        };

        server_prompt prompt_empty;
        CHECK(pc.load(prompt_empty, req_hit, nullptr, nullptr, 0));
        CHECK(saw_hit);
        CHECK(pc.states.size() == 1);

        // Even when the slot already holds a 3K prompt sharing 500 tokens (f_keep = 0.167 > 0.117),
        // the 6K unpinned RAM checkpoint still wins (matches disk tier beats_best rule).
        llama_tokens slot_toks(3000);
        for (int i = 0; i < 500; ++i) { slot_toks[i] = big.tokens[i]; }
        for (int i = 500; i < 3000; ++i) { slot_toks[i] = 800000 + i; }
        server_prompt prompt_slot;
        prompt_slot.tokens = server_tokens(slot_toks, true);
        saw_hit = false;
        CHECK(pc.load(prompt_slot, req_hit, nullptr, nullptr, 0));
        CHECK(saw_hit);
        CHECK(pc.states.size() == 1);

        // Sharing only 1,500 tokens (< 2,048 pin_hit_min and < 6,000 checkpoint) must NOT hit
        llama_tokens short_toks(4000);
        for (int i = 0; i < 1500; ++i) { short_toks[i] = big.tokens[i]; }
        for (int i = 1500; i < 4000; ++i) { short_toks[i] = 950000 + i; }
        saw_hit = false;
        CHECK(pc.load(prompt_empty, server_tokens(short_toks, true), nullptr, nullptr, 0));
        CHECK(!saw_hit);

        // When ckpt_needs_dft is true, empty data_dft must disqualify the checkpoint
        pc.ckpt_needs_dft = true;
        saw_hit = false;
        CHECK(pc.load(prompt_empty, req_hit, nullptr, nullptr, 0));
        CHECK(!saw_hit);
    }

    // 2. Empty data_tgt disqualifies; non-empty data_dft qualifies when ckpt_needs_dft is true
    {
        server_prompt_cache pc(64, 0);
        pc.require_ckpt_on_cut = true;
        pc.ckpt_needs_dft = true;
        server_prompt empty_tgt = make_big_prompt(72, false, false, true);
        auto * ent = pc.alloc(empty_tgt, 128, 0);
        CHECK(ent != nullptr);
        std::fill(ent->data.main.begin(), ent->data.main.end(), uint8_t(5));

        llama_tokens tab_toks(8000);
        for (int i = 0; i < 6000; ++i) { tab_toks[i] = empty_tgt.tokens[i]; }
        for (int i = 6000; i < 8000; ++i) { tab_toks[i] = 900000 + i; }
        bool saw_hit = false;
        pc.admit = [&](const server_prompt &, uint64_t, uint64_t, bool, int32_t, common_speculative *) {
            saw_hit = true;
            return pc_admit::reason::empty_target_state;
        };
        server_prompt prompt_empty;
        CHECK(pc.load(prompt_empty, server_tokens(tab_toks, true), nullptr, nullptr, 0));
        CHECK(!saw_hit);

        pc.states.front().prompt.checkpoints.front().data_tgt.assign(256, 0x42);
        CHECK(pc.load(prompt_empty, server_tokens(tab_toks, true), nullptr, nullptr, 0));
        CHECK(saw_hit);
        CHECK(pc.states.size() == 1);
    }
}

int main() {
    // Windows ggml_time_us() divides by the timer frequency set here; the server gets it from backend init.
    ggml_time_init();
    const std::string root = (fs::temp_directory_path() / ("llama.cpp-pcdisk-test-" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()))).string();
    fs::create_directories(root);

    test_routing_key();
    test_cvec_key(root);
    test_split_identity(root);
    test_ram_tiers();
    test_dir_creation(root);
    test_roundtrip_and_key(root);
    test_fifo(root);
    test_guard(root);
    test_guard_visibility(root);
    test_guard_default(root);
    test_corrupt_cleanup(root);
    test_supersede_dedupe(root);
    test_spare_pool();
    test_hand_over();
    test_ram_ckpt_keep();
    test_mtmd_text_only_spills(root);
    test_lora_scales(root);
    test_loop_passes_disk(root);
    test_owned_spec_state(root);
    test_fit_ram(root);
    test_disk_lookup_ram(root);
    test_disk_restore_full_ram_cache(root);
    test_disk_pin_hit_below_25pct(root);
    test_max_age_and_touch(root);
    test_media_entries(root);
    test_skip_unresumable_restore();
    test_ckpt_div_plan_helpers();
    test_ram_pin_hit_below_25pct();

    std::error_code ec;
    fs::remove_all(root, ec);

    printf("test-prompt-cache-disk: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
