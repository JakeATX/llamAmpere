#include "server-park.h"

#include "server-common.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

int32_t server_park_env_mib() {
    static const int32_t v = [] {
        const char * e = getenv("LLAMA_SERVER_PARK_MIB");
        if (e == nullptr || *e == '\0') {
            return 0;
        }
        const long long n = atoll(e);
        return (int32_t) std::clamp<long long>(n, 0, 1 << 20); // at most 1 TiB; negative or junk = off
    }();
    return v;
}

bool server_park_idle_enabled() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_SERVER_PARK_IDLE");
        return !(e != nullptr && *e != '\0' && atoi(e) == 0);
    }();
    return v;
}

int32_t server_park_ckpt_env_mib(int32_t pool_mib) {
    const char * e = getenv("LLAMA_SERVER_PARK_CKPT_MIB");
    if (e == nullptr || *e == '\0') {
        return std::max(0, pool_mib / 2);
    }
    return (int32_t) std::clamp<long long>(atoll(e), 0, 1 << 20);
}

server_park_pool::~server_park_pool() {
    entries.clear();
    if (buf != nullptr) {
        ggml_backend_buffer_free(buf);
        buf  = nullptr;
        base = nullptr;
    }
}

bool server_park_pool::init(size_t bytes) {
    ggml_backend_buffer_type_t buft = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && buft == nullptr; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            buft = ggml_backend_dev_host_buffer_type(dev); // CUDA: cudaMallocHost (page-locked, portable under UVA)
        }
    }
    ggml_backend_buffer_type_t cpu_buft = nullptr;
    if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        cpu_buft = ggml_backend_dev_buffer_type(cpu);
    }
    if (buft == nullptr) {
        buft = cpu_buft;
    }
    if (buft == nullptr) {
        return false;
    }

    const size_t min_bytes = 256ull << 20;
    const size_t req = bytes / server_park_arena::ALIGN * server_park_arena::ALIGN;
    // a CUDA host buffer type falls back to plain memory by itself when cudaMallocHost fails (and always under
    // GGML_CUDA_NO_PINNED): such a buffer is freed and a smaller PINNED pool tried first; plain memory of the asked size
    // only when not even 256 MiB can be pinned
    const char * no_pinned = getenv("GGML_CUDA_NO_PINNED");
    const bool   try_pinned = buft != cpu_buft && !(no_pinned != nullptr && *no_pinned != '\0');
    for (size_t want = req; try_pinned && want > 0;) {
        buf = ggml_backend_buft_alloc_buffer(buft, want);
        if (buf != nullptr && ggml_backend_buffer_get_type(buf) != cpu_buft) {
            break; // pinned
        }
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
            buf = nullptr;
        }
        if (want <= min_bytes) {
            break;
        }
        want = std::max(min_bytes, want / 2 / server_park_arena::ALIGN * server_park_arena::ALIGN);
    }
    if (buf == nullptr) {
        ggml_backend_buffer_type_t plain = cpu_buft != nullptr ? cpu_buft : buft;
        for (size_t want = req; want > 0;) {
            buf = ggml_backend_buft_alloc_buffer(plain, want);
            if (buf != nullptr || want <= min_bytes) {
                break;
            }
            want = std::max(min_bytes, want / 2 / server_park_arena::ALIGN * server_park_arena::ALIGN);
        }
    }
    if (buf == nullptr) {
        return false;
    }
    if (!ggml_backend_buffer_is_host(buf)) {
        ggml_backend_buffer_free(buf);
        buf = nullptr;
        return false;
    }
    base = (uint8_t *) ggml_backend_buffer_get_base(buf);
    const size_t got = ggml_backend_buffer_get_size(buf);
    // a CUDA host buffer type falls back to plain memory under GGML_CUDA_NO_PINNED or a failed cudaMallocHost
    pinned    = ggml_backend_buffer_get_type(buf) != cpu_buft;
    buft_name = ggml_backend_buft_name(ggml_backend_buffer_get_type(buf));
    arena.reset(got);
    return base != nullptr && arena.capacity() > 0;
}

std::list<server_park_entry>::iterator server_park_pool::erase(std::list<server_park_entry>::iterator it) {
    give(*it);
    ckpt_bytes -= std::min(ckpt_bytes, it->n_ckpt);
    return entries.erase(it);
}

void server_park_pool::push(server_park_entry && e) {
    ckpt_bytes += e.n_ckpt;
    entries.push_back(std::move(e));
}

bool server_park_pool::evict_front(server_prompt_cache * cache) {
    auto it = entries.begin();
    while (it != entries.end() && protect_uid != 0 && it->uid == protect_uid) {
        ++it;
    }
    if (it == entries.end()) {
        return false;
    }
    evict(cache, it);
    return true;
}

void server_park_pool::evict(server_prompt_cache * cache, std::list<server_park_entry>::iterator it) {
    server_prompt_cache_state * cur = nullptr;
    if (cache != nullptr) {
        const int64_t t0 = ggml_time_us();
        // hands the checkpoints over by move, as prompt_save(.., true) does; alloc() may refuse (already cached,
        // over its limit, RAM fit) and returns nullptr then
        cur = cache->alloc(it->prompt, it->n_tgt, it->n_dft, &it->prompt.checkpoints, std::move(it->spec));
        if (cur != nullptr) {
            if (cur->data.main.size() == it->n_tgt && cur->data.drft.size() == it->n_dft) {
                memcpy(cur->data.main.data(), at(it->off), it->n_tgt);
                if (it->n_dft > 0) {
                    memcpy(cur->data.drft.data(), at(it->off + it->n_tgt), it->n_dft);
                }
                cur->t_kv_nonempty_us = it->t_kv_nonempty_us;
                cur->n_prompt_prev    = it->n_prompt_prev;
                if (cur == &cache->staging) {
                    cache->update(); // spill the staged (over --cache-ram) entry to the disk tier now: a second demotion
                                     // before the caller's update() would overwrite the single staging slot
                }
                n_demote++;
                SRV_INF("park pool: demoted the least recently used conversation (%d tokens, %.1f MiB) to the RAM prompt cache in %.2f ms\n",
                        it->prompt.n_tokens(), it->n_span() / (1024.0 * 1024.0), (ggml_time_us() - t0) / 1000.0);
            } else {
                // never leave an entry with unwritten state bytes in the cache (GH #245)
                if (cur == &cache->staging) {
                    cache->staging_pending = false;
                    cache->staging = server_prompt_cache_state();
                } else if (!cache->states.empty() && cur == &cache->states.back()) {
                    cache->states.pop_back();
                }
                cur = nullptr;
            }
        }
    }
    if (cur == nullptr) {
        n_drop++;
        SRV_WRN("park pool: dropped the least recently used conversation (%d tokens, %.1f MiB): the RAM prompt cache did not take it\n",
                it->prompt.n_tokens(), it->n_span() / (1024.0 * 1024.0));
    }
    erase(it);
}

void server_park_pool::demote_all(server_prompt_cache * cache) {
    while (evict_front(cache)) {
    }
}
