// [RADIX] the RAM prompt cache side of LLAMA_CACHE_RADIX / LLAMA_CACHE_RADIX_SHARE (both default off): the index follows
// the entry list by uid, gives the compared prefix lengths, and share_pick takes the entry with the deepest resume point
#include "server-task.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

static llama_tokens row(size_t n_shared, size_t n_own, llama_token own) {
    llama_tokens t;
    for (size_t i = 0; i < n_shared; ++i) {
        t.push_back((llama_token) (1000 + i % 97));
    }
    for (size_t i = 0; i < n_own; ++i) {
        t.push_back(own);
    }
    return t;
}

static common_prompt_checkpoint ckpt(int64_t n_tokens, bool with_data = true) {
    common_prompt_checkpoint c;
    c.n_tokens = n_tokens;
    c.pos_min  = 0;
    c.pos_max  = (llama_pos) n_tokens - 1;
    if (with_data) {
        c.data_tgt.assign(8, 1);
    }
    return c;
}

static uint64_t add(server_prompt_cache & cache, llama_tokens t, std::vector<int64_t> ckpts, bool with_state = true) {
    server_prompt_cache_state st;
    st.prompt.tokens = server_tokens(std::move(t), false);
    for (const int64_t n : ckpts) {
        st.prompt.checkpoints.push_back(ckpt(n));
    }
    if (with_state) {
        st.data.main.assign(16, 2);
    }
    const uint64_t uid = st.uid;
    cache.states.push_back(std::move(st));
    return uid;
}

static void check_index(server_prompt_cache & cache, const llama_tokens & q) {
    const server_tokens query(q, false);
    const auto hits = cache.radix_lcp(query);
    CHECK(hits.size() == cache.states.size());
    for (const auto & s : cache.states) {
        CHECK(hits.count(s.uid) == 1);
        CHECK(hits.at(s.uid) == s.prompt.tokens.get_common_prefix(query));
    }
}

int main() {
    common_init();
    server_prompt_cache cache(64, 0);

    // three chats with one 20,000-token start (system prompt + tools), and one unrelated chat
    const uint64_t a = add(cache, row(20000, 80000, 5), {1024, 16384, 19968, 60000, 99000});
    const uint64_t b = add(cache, row(20000, 3000, 6),  {1024, 19000, 22000});
    const uint64_t c = add(cache, row(0, 5000, 7),      {4000});
    CHECK(a != b && b != c);
    const llama_tokens q = row(20000, 700, 8); // a new chat with the same start
    check_index(cache, q);
    CHECK(cache.radix.size() == 3);

    const common_prompt_checkpoint * ck = nullptr;
    size_t depth = 0;
    const server_tokens query(q, false);
    // recurrent / hybrid memory: the deepest checkpoint inside the shared 20,000 tokens is 19,968 of entry a, although
    // only a fifth of that entry is shared (the plain load skips it: f_keep < 0.25)
    const auto * e = cache.share_pick(query, 0, 1024, false, false, 0, ck, depth);
    CHECK(e != nullptr && e->uid == a && ck != nullptr && ck->n_tokens == 19968 && depth == 19968);
    // the slot already resumes at 19,000: a gain of 968 is under the minimum of 1,024, over a minimum of 512
    CHECK(cache.share_pick(query, 19000, 1024, false, false, 0, ck, depth) == nullptr && ck == nullptr && depth == 19000);
    e = cache.share_pick(query, 19000, 512, false, false, 0, ck, depth);
    CHECK(e != nullptr && e->uid == a && depth == 19968);
    // --slot-ctx cap below entry a: entry b's 19,000 is the best left
    e = cache.share_pick(query, 0, 1024, false, false, 50000, ck, depth);
    CHECK(e != nullptr && e->uid == b && depth == 19000);
    // a drafter part is needed and no checkpoint has one: nothing to share
    CHECK(cache.share_pick(query, 0, 1024, false, true, 0, ck, depth) == nullptr);
    // memory that can be cut anywhere: the common prefix itself, no checkpoint
    e = cache.share_pick(query, 0, 1024, true, false, 0, ck, depth);
    CHECK(e != nullptr && depth == 20000 && ck == nullptr);
    // the same prompt as entry b: its own newest checkpoint beats entry a's 19,968
    const server_tokens same(row(20000, 3000, 6), false);
    e = cache.share_pick(same, 0, 1024, false, false, 0, ck, depth);
    CHECK(e != nullptr && e->uid == b && depth == 22000);

    // an entry without state bytes is never picked; the index still follows the list when entries go and come
    cache.states.pop_front(); // a
    check_index(cache, q);
    CHECK(cache.radix.size() == 2 && !cache.radix.contains(a));
    const uint64_t d = add(cache, row(20000, 9000, 9), {19968}, false);
    check_index(cache, q);
    CHECK(cache.radix.contains(d));
    e = cache.share_pick(query, 0, 1024, false, false, 0, ck, depth);
    CHECK(e != nullptr && e->uid == b && depth == 19000);
    cache.states.clear();
    check_index(cache, q);
    CHECK(cache.radix.size() == 0 && cache.radix.n_nodes() == 0);
    CHECK(cache.share_pick(query, 0, 1, false, false, 0, ck, depth) == nullptr);

    // [XFER] checkpoints_ram is the rule size() uses: size() off fit_ram, capacity + list node on it
    {
        std::list<common_prompt_checkpoint> held;
        held.push_back(ckpt(100));
        held.back().data_tgt.reserve(64); // capacity 64, size 8
        CHECK(cache.checkpoints_ram(held) == 8);
        server_prompt_cache fit(64, 0);
        fit.fit_ram = true;
        const size_t node = sizeof(common_prompt_checkpoint) + 2 * sizeof(void *);
        CHECK(fit.checkpoints_ram(held) == held.back().data_tgt.capacity() + node);
        add(fit, row(0, 0, 1), {});
        const size_t empty_entry = fit.size();
        fit.states.clear();
        add(fit, row(0, 0, 1), {});
        fit.states.back().prompt.checkpoints = held; // a copy: what an entry holding these copies counts
        CHECK(fit.size() == empty_entry + fit.checkpoints_ram(fit.states.back().prompt.checkpoints));
    }

    std::printf("test-prompt-cache-radix: PASS\n");
    return 0;
}
