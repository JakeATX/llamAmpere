// CPU test of the swap-pool residency scan (ggml/src/ggml-cuda/moe-swap-residency.h, GGML_MOE_SWAP_RESIDENCY_SCAN):
// for every (table, expert) the scan must answer exactly what the planner's per-candidate map lookup answers.
#include "../ggml/src/ggml-cuda/moe-swap-residency.h"

#include <cstdio>
#include <memory>
#include <random>
#include <unordered_map>
#include <unordered_set>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

struct key {
    const void * tensor = nullptr;
    int32_t expert = -1;
    bool operator==(const key & o) const { return tensor == o.tensor && expert == o.expert; }
};
struct key_hash {
    size_t operator()(const key & k) const { return std::hash<const void *>()(k.tensor) ^ (size_t) (uint32_t) k.expert * 0x9e3779b97f4a7c15ULL; }
};
struct pool { std::unordered_map<key, int, key_hash> map; };
struct table_desc { int32_t n_expert = 0; };
struct table { table_desc desc; size_t count_offset = 0; pool * swap_pool = nullptr; };

int main() {
    std::mt19937 rng(1234);
    size_t all_checks = 0, all_present = 0;
    for (int round = 0; round < 200; ++round) {
        // 2-4 pools, 1-12 tables (some share a pool, some have none), experts 1-160 each
        std::vector<std::unique_ptr<pool>> pools;
        const int n_pools = 2 + (int) (rng() % 3);
        for (int i = 0; i < n_pools; ++i) { pools.emplace_back(new pool()); }
        static char tensors[16];
        std::unordered_map<const void *, table> tables;
        size_t n = 0;
        const int n_tables = 1 + (int) (rng() % 12);
        for (int t = 0; t < n_tables; ++t) {
            table tb;
            tb.desc.n_expert = 1 + (int32_t) (rng() % 160);
            tb.count_offset = n;
            n += (size_t) tb.desc.n_expert;
            tb.swap_pool = rng() % 6 == 0 ? nullptr : pools[rng() % n_pools].get();
            tables[&tensors[t]] = tb;
        }
        // pool contents: experts of any table in any pool (a shared-type pool holds other tables' experts too),
        // out-of-range experts, negative experts and tensors with no table
        for (auto & p : pools) {
            const int n_items = (int) (rng() % 300);
            for (int i = 0; i < n_items; ++i) {
                const int t = (int) (rng() % 16);
                const int32_t e = (int32_t) (rng() % 200) - (rng() % 20 == 0 ? 210 : 0);
                p->map[{ &tensors[t], e }] = i;
            }
        }
        std::vector<uint8_t> resident(n, 0);
        bool ok = true;
        for (auto & p : pools) { ok = moe_swap_residency_mark(resident, p.get(), tables) && ok; }
        CHECK(ok);
        size_t checks = 0, present = 0;
        for (auto & [tensor, tb] : tables) {
            if (!tb.swap_pool) { continue; }
            for (int32_t e = 0; e < tb.desc.n_expert; ++e) {
                const bool lookup = tb.swap_pool->map.count({ tensor, e }) != 0;
                const bool scan = resident[tb.count_offset + e] != 0;
                CHECK(scan == lookup);
                ++checks; present += lookup;
            }
        }
        all_checks += checks; all_present += present;
    }
    std::printf("200 rounds: %zu scan-vs-lookup checks, %zu resident\n", all_checks, all_present);
    CHECK(all_present > 100);
    {   // inconsistent offsets: refused instead of writing out of range
        pool p; static char t0;
        std::unordered_map<const void *, table> tables;
        table tb; tb.desc.n_expert = 8; tb.count_offset = 4; tb.swap_pool = &p;
        tables[&t0] = tb;
        p.map[{ &t0, 7 }] = 0;
        std::vector<uint8_t> resident(8, 0);
        CHECK(!moe_swap_residency_mark(resident, &p, tables));
    }
    std::printf("test-moe-swap-residency: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
