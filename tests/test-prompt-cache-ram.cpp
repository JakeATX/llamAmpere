// LLAMA_CACHE_RAM_FOLLOW: the limit of the RAM prompt cache follows free host memory. The real cache with a host of
// made-up size: free memory = what the host has left minus what the cache holds. No model, CPU only.
#include "server-prompt-cache-ram.h"
#include "server-task.h"
#include "ggml.h"

#include <chrono>
#include <cstdio>
#include <filesystem>

static int n_fail = 0;
#define CHECK(cond) do { if (!(cond)) { n_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

static constexpr uint64_t MiB = 1ull << 20;

static int64_t later() { return ggml_time_us() + 10000000; }

// a host with `spare` bytes above the floor before the cache takes any
struct host {
    server_prompt_cache pc;
    uint64_t spare;
    int      next = 0;

    host(int32_t base_mib, uint64_t spare_mib, size_t full_tokens, bool follow = true) : pc(base_mib, 1 << 20), spare(spare_mib*MiB) {
        pc.fit_ram     = true;
        pc.spare_max_n = 0;
        pc.ram_follow  = follow;
        pc.limit_base  = pc.limit_size;
        pc.full_tokens = full_tokens;
        pc.available_ram = [this]() { const uint64_t all = pc.ram_floor + spare; return all - std::min<uint64_t>(all, pc.size()); };
    }
    // one chat of 2,048 tokens, all different from the others
    bool save(uint64_t mib) {
        server_prompt p;
        p.tokens = server_tokens(llama_tokens(2048, ++next), false);
        const bool ok = pc.alloc(p, mib*MiB, 0) != nullptr;
        pc.update();
        return ok;
    }
    bool has(int id) const {
        for (const auto & s : pc.states) {
            if (s.prompt.tokens[0] == id) {
                return true;
            }
        }
        return false;
    }
};

int main() {
    using namespace pc_ram;
    CHECK(limit(8, 0, 100, 20, 1000) == 40);  // half of what is free above the floor
    CHECK(limit(8, 30, 70, 20, 1000) == 40);  // what the cache holds counts as free: the limit does not creep
    CHECK(limit(8, 0, 100, 20, 25) == 25);    // not more than one full slot more than there are slots
    CHECK(limit(8, 0, 100, 20, 0) == 8);      // not known yet
    CHECK(limit(8, 0, 10, 20, 1000) == 8);    // never under the size chosen at the start
    CHECK(room(100, 20) == 64 && room(20, 20) == 0 && room(10, 20) == 0);

    {   // room: more chats stay than at the first limit, and nothing is taken before the first save
        host h(8, 100, 1 << 20);
        CHECK(h.pc.size() == 0 && h.pc.limit_size == 8*MiB);
        for (int i = 0; i < 6; ++i) { CHECK(h.save(6)); }
        CHECK(h.pc.states.size() == 6 && h.pc.limit_size <= 50*MiB && h.pc.limit_size >= 49*MiB);
        for (int i = 0; i < 6; ++i) { CHECK(h.save(6)); }
        CHECK(h.pc.size() <= h.pc.limit_size && h.pc.states.size() == 8 && !h.has(4) && h.has(5)); // oldest first
    }
    {   // the same host without the switch: the first limit holds
        host h(8, 100, 1 << 20, false);
        for (int i = 0; i < 6; ++i) { CHECK(h.save(6)); }
        CHECK(h.pc.states.size() == 1 && h.pc.limit_size == 8*MiB);
        h.spare = 0;
        h.pc.available_ram = [&h]() { return h.pc.ram_floor / 2; };
        h.pc.ram_give_back(later());
        CHECK(h.pc.states.size() == 1);
    }
    {   // another process takes the memory: the cache gives back what is missing, the oldest first, not more
        host h(8, 100, 1 << 20);
        for (int i = 0; i < 6; ++i) { CHECK(h.save(6)); }
        h.spare = 20*MiB; // 36 held: 16 and the headers are missing
        const int64_t t0 = later(); // update() has looked already
        h.pc.ram_give_back(t0);
        CHECK(h.pc.states.size() == 3 && !h.has(3) && h.has(4));
        h.spare = 0;
        h.pc.ram_give_back(t0 + 10); // too soon after the last look
        CHECK(h.pc.states.size() == 3);
        h.pc.ram_give_back(t0 + 10000000);
        CHECK(h.pc.states.empty());
        // nothing free above the floor: a save is refused
        CHECK(!h.save(6) && h.pc.states.empty());
        h.spare = 100*MiB;
        CHECK(h.save(6)); // and works again later
    }
    {   // free memory is short but over the floor: the oldest make room, a chat that cannot fit at all drops none
        host h(64, 40, 1 << 20);
        for (int i = 0; i < 4; ++i) { CHECK(h.save(8)); }
        CHECK(h.pc.states.size() == 4);
        CHECK(!h.save(50) && h.pc.states.size() == 4);
        CHECK(h.save(8) && !h.has(1) && h.pc.size() <= 40*MiB);
    }
    {   // a disk tier: chats dropped because free memory is short are written there first, on the main loop
        namespace fs = std::filesystem;
        const std::string dir = (fs::temp_directory_path() / ("llama.cpp-pcram-test-" +
                std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()))).string();
        {
            host h(8, 100, 1 << 20);
            h.pc.disk.space_fn = [](const std::string &, uint64_t & capacity, uint64_t & available) {
                capacity = available = 1ull << 40;
                return true;
            };
            std::string err;
            CHECK(h.pc.disk_open(dir, "k", 0, err));
            for (int i = 0; i < 4; ++i) { CHECK(h.save(6)); }
            const auto on_disk = [&]() {
                int n = 0;
                for (const auto & f : fs::directory_iterator(dir)) { n += f.path().extension() == ".bin"; }
                return n;
            };
            CHECK(on_disk() == 0);
            h.spare = 0;
            h.pc.ram_give_back(later());
            CHECK(h.pc.states.empty() && on_disk() == 4);
            // under the floor between two looks: a drop for the limit is written, too
            h.spare = 100*MiB;
            for (int i = 0; i < 2; ++i) { CHECK(h.save(6)); }
            h.spare = 0;
            h.pc.t_ram_check = INT64_MAX;
            h.pc.update();
            CHECK(h.pc.states.size() == 1 && on_disk() == 5);
        }
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
    {   // an allocation fails though free memory reads high: the cache shrinks and the limit does not come back
        host h(1 << 30, 1ull << 31, 1 << 20);
        for (int i = 0; i < 4; ++i) { CHECK(h.save(6)); }
        CHECK(h.pc.states.size() == 4);
        CHECK(!h.save(1ull << 29) && h.pc.states.size() == 1);
        for (int i = 0; i < 3; ++i) { CHECK(h.save(6)); }
        CHECK(h.pc.states.size() == 1 && h.pc.limit_size < 10*MiB);
    }
#endif
    printf("test-prompt-cache-ram: %s\n", n_fail ? "FAILED" : "OK");
    return n_fail != 0;
}
