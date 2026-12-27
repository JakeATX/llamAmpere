// --cache-evict value pick rule and the shared checkpoint limit (pure functions, no model)
#include "server-ckpt-cap.h"
#include "server-prompt-cache-evict.h"

#include <cstdio>
#include <cstdlib>

static void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "cache evict check failed: %s\n", what);
        std::exit(1);
    }
}

static pc_evict::evict_item item(double recompute, uint64_t bytes, uint64_t age, bool in_use = false) {
    pc_evict::evict_item it;
    it.recompute = recompute;
    it.bytes     = bytes;
    it.age       = age;
    it.in_use    = in_use;
    return it;
}

int main() {
    using namespace pc_evict;

    require(evict_pick({}) == -1, "empty list");
    require(evict_pick({item(100, 10, 1)}) == 0, "single entry");
    require(evict_pick({item(100, 10, 1, true)}) == 0, "single protected entry is the last resort");

    // lowest work per byte goes first, whatever its age
    require(evict_pick({item(1000, 100, 3), item(100, 100, 2), item(1000, 50, 1)}) == 1, "lowest score");
    // equal scores: the older entry (list order is oldest first, as in the server)
    require(evict_pick({item(100, 10, 3), item(200, 20, 2), item(300, 30, 1)}) == 0, "tie goes to the oldest");
    require(evict_pick({item(100, 10, 1), item(200, 20, 3), item(300, 30, 2)}) == 1, "tie follows age, not index");
    // a protected entry is skipped while another one is left
    require(evict_pick({item(1, 100, 2, true), item(1000, 100, 1)}) == 1, "protected entry is skipped");
    require(evict_pick({item(5, 100, 2, true), item(1, 100, 1, true)}) == 1, "all protected: lowest score");
    // W-REC-4 F3: a value choice needs >= 2 unprotected entries (2-entry cache with the newest protected = forced pick)
    require(n_unprotected({item(1, 100, 2), item(1000, 100, 1, true)}) == 1, "2 entries, newest protected: forced");
    require(n_unprotected({item(1, 100, 3), item(5, 100, 2), item(1000, 100, 1, true)}) == 2, "3 entries: a real choice");
    require(n_unprotected({item(1, 100, 2), item(1000, 100, 1)}) == 2, "newest unprotected (protect_back off): a real choice");
    require(evict_pick({item(1000, 100, 2), item(1, 100, 1)}) == 1, "protect_back off: the newest can be the value pick");
    require(n_unprotected({}) == 0, "empty");
    // an entry without bytes is never worth evicting before one that holds memory
    require(evict_pick({item(0, 0, 9), item(1e9, 1, 1)}) == 1, "zero bytes scores highest");
    // negative work counts as zero
    require(evict_score(item(-5, 10, 1)) == 0.0, "negative work clamps to zero");

    // checkpoint marginal tokens: each one saves the distance to the next one below it (list order kept)
    require(checkpoint_marginal_tokens({}).empty(), "no checkpoints");
    require(checkpoint_marginal_tokens({4096, 1024, 8192}) == std::vector<int64_t>({3072, 1024, 4096}), "marginal tokens");
    require(checkpoint_marginal_tokens({2048, 2048, -5}) == std::vector<int64_t>({2048, 0, 0}), "duplicates and negatives");

    // checkpoints of all slots together: an eighth of the RAM, 4 GiB to 4 GiB a slot
    const uint64_t GiB = 1ull << 30;
    require(server_ckpt_total_cap(nullptr, false, 32*GiB, 4) == 4*GiB, "32 GiB of RAM");
    require(server_ckpt_total_cap("", false, 96*GiB, 4) == 12*GiB, "96 GiB of RAM");
    require(server_ckpt_total_cap(nullptr, false, 256*GiB, 4) == 16*GiB, "not over 4 GiB a slot");
    require(server_ckpt_total_cap(nullptr, false, 256*GiB, 2) == 8*GiB, "two slots");
    require(server_ckpt_total_cap(nullptr, false, 0, 4) == 4*GiB, "unknown RAM");
    require(server_ckpt_total_cap(nullptr, true, 96*GiB, 4) == 0, "legacy: no shared limit");
    require(server_ckpt_total_cap("0", false, 96*GiB, 4) == 0, "switched off");
    require(server_ckpt_total_cap("6000", true, 96*GiB, 4) == 6000ull << 20, "a given limit");
    std::printf("cache evict: OK\n");
    return 0;
}
