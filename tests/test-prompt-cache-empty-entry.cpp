// GH #245: a RAM prompt-cache entry that holds no target state bytes (a failed restore that had already released the
// buffers) must not "restore" with 0 == 0 bytes and hand the slot cached tokens over an empty KV cache. load() has to
// report a miss and drop the entry. No model: the check fires before any context is touched.
#include "server-task.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

int main() {
    common_init();
    server_prompt_cache cache(64, 0);

    llama_tokens t;
    for (int i = 0; i < 200; ++i) {
        t.push_back((llama_token) (1000 + i));
    }
    server_prompt_cache_state st;
    st.prompt.tokens = server_tokens(t, false);
    // data.main left empty on purpose
    cache.states.push_back(std::move(st));
    CHECK(cache.states.size() == 1);

    llama_tokens q = t;
    q.push_back(7);
    server_prompt cur;
    const bool ok = cache.load(cur, server_tokens(q, false), nullptr, nullptr, 0, nullptr, 0, nullptr, nullptr, 0);
    CHECK(!ok);                     // a miss, not a restore of nothing
    CHECK(cache.states.empty());    // the unusable entry is gone
    CHECK(cur.n_tokens() == 0);     // the slot prompt was not replaced
    std::printf("prompt cache empty entry: OK\n");
    return 0;
}
