#include "llama-moe-ram-tier.h"

// fork (MOE-RAM-TIER, issue #196): model-loader integration for the bounded hot-expert RAM tier.
// Lives in its own translation unit so llama-moe-ram-tier.cpp can be unit-tested without llama-model.

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model-loader.h"
#include "llama-model.h"
#include "llama-moe-arena.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#define LLAMA_MOE_RAM_SETUP_LINUX 1
#define LLAMA_MOE_RAM_SETUP_ACTIVE 1
#elif defined(_WIN32)
#define LLAMA_MOE_RAM_SETUP_ACTIVE 1
#endif

#ifdef LLAMA_MOE_RAM_SETUP_ACTIVE

static size_t ram_setup_env_mib(const char * name, bool & is_set) {
    is_set = false;
    const char * v = getenv(name);
    if (v == nullptr || *v == '\0') {
        return 0;
    }
    char * end = nullptr;
    errno = 0;
    const long long mib = strtoll(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || mib < 0) {
        return 0;
    }
    is_set = true;
    const uint64_t capped = std::min<uint64_t>((uint64_t) mib, (uint64_t) (SIZE_MAX >> 20));
    return (size_t) (capped << 20);
}

static size_t ram_setup_headroom_bytes() {
    bool set = false;
    const size_t custom = ram_setup_env_mib("LLAMA_MOE_RAM_TIER_HEADROOM_MIB", set);
    if (set) {
        return custom;
    }
    return llama_moe_arena::ram_headroom();
}

static size_t ram_setup_reserve_bytes() {
    bool set = false;
    return ram_setup_env_mib("LLAMA_MOE_RAM_RESERVE_MIB", set);
}

static int ram_setup_threads() {
    const char * v = getenv("LLAMA_MOE_RAM_THREADS");
    if (v == nullptr || *v == '\0') {
        return 8;
    }
    return std::clamp(atoi(v), 1, 64);
}
#endif

bool llama_moe_ram_tier_should_skip_prefetch(size_t total_expert_bytes) {
#ifdef LLAMA_MOE_RAM_SETUP_ACTIVE
    if (total_expert_bytes == 0) {
        return false;
    }
    size_t explicit_bytes = 0;
    const llama_moe_ram_mode mode = llama_moe_ram_tier_env_mode(&explicit_bytes);
    if (mode == llama_moe_ram_mode::off) {
        return false;
    }
    if (mode == llama_moe_ram_mode::explicit_mib) {
        return explicit_bytes > 0;
    }
    llama_moe_ram_budget_input in;
    in.mode              = mode;
    in.host_expert_bytes = total_expert_bytes;
    in.available_bytes   = llama_moe_arena::available_memory();
    in.headroom_bytes    = ram_setup_headroom_bytes();
    in.reserve_bytes     = ram_setup_reserve_bytes();
    return llama_moe_ram_tier_plan_budget(in).engage;
#else
    (void) total_expert_bytes;
    return false;
#endif
}

#ifdef LLAMA_MOE_RAM_SETUP_ACTIVE
// Parse optional STRP expert ranking profile (--moe-profile / GGML_MOE_CACHE_PROFILE_LOAD).
static std::vector<std::pair<int32_t, int32_t>> load_strp_ranked(const char * path, size_t skip_top) {
    std::vector<std::pair<int32_t, int32_t>> out;
    if (path == nullptr || *path == '\0') {
        return out;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return out;
    }
    std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    uint32_t head[6] = {};
    if (data.size() < sizeof(head) || memcmp(data.data(), "STRP", 4) != 0) {
        return out;
    }
    memcpy(head, data.data(), sizeof(head));
    const uint32_t ver      = head[1];
    const uint32_t n_layer  = head[2];
    const uint32_t n_expert = head[3];
    const uint32_t count    = head[5];
    const size_t n_slots    = (size_t) n_layer * n_expert;
    const size_t pair_bytes = sizeof(head) + (size_t) count * sizeof(uint32_t);
    if (ver != 1 || n_layer == 0 || n_layer > 4096 || n_expert == 0 || n_expert > 4096 ||
            count == 0 || count > head[4] || head[4] > n_slots ||
            (data.size() != pair_bytes && data.size() != pair_bytes + n_slots * sizeof(uint32_t))) {
        return out;
    }
    if (skip_top >= count) {
        return out;
    }
    out.reserve(count - skip_top);
    for (uint32_t i = (uint32_t) skip_top; i < count; ++i) {
        uint32_t p = 0;
        memcpy(&p, data.data() + sizeof(head) + (size_t) i * sizeof(p), sizeof(p));
        const int32_t il = (int32_t) (p & 0xFFFFu);
        const int32_t e  = (int32_t) (p >> 16);
        if (il >= 0 && (uint32_t) il < n_layer && e >= 0 && (uint32_t) e < n_expert) {
            out.emplace_back(il, e);
        }
    }
    return out;
}
#endif

void llama_moe_ram_tier_setup(const llama_model & model, llama_model_loader & ml, const char * moe_mirror_dir) {
    size_t explicit_bytes = 0;
    const llama_moe_ram_mode mode = llama_moe_ram_tier_env_mode(&explicit_bytes);
    if (mode == llama_moe_ram_mode::off) {
        return;
    }
#ifndef LLAMA_MOE_RAM_SETUP_ACTIVE
    if (mode == llama_moe_ram_mode::explicit_mib) {
        LLAMA_LOG_WARN("%s: [MOE-RAM-TIER] --moe-ram-mib is not supported on this platform; disabled\n", __func__);
    }
    (void) model;
    (void) ml;
    (void) moe_mirror_dir;
    return;
#else
    if (!ml.use_mmap || ml.mappings.empty()) {
        if (mode == llama_moe_ram_mode::explicit_mib) {
            LLAMA_LOG_WARN("%s: [MOE-RAM-TIER] model is not memory-mapped; hot-expert RAM tier disabled\n", __func__);
        }
        return;
    }

    const char * mirror_dir = (moe_mirror_dir && *moe_mirror_dir) ? moe_mirror_dir : getenv("LLAMA_MOE_MIRROR_DIR");
    std::vector<std::string> mirror_paths(ml.files.size());
    size_t n_mirror_shards = 0;
    if (mirror_dir != nullptr && *mirror_dir != '\0') {
        const std::filesystem::path mdir(mirror_dir);
        for (size_t fi = 0; fi < ml.files.size(); ++fi) {
            if (!ml.files[fi]) {
                continue;
            }
            const std::filesystem::path src_path(ml.files[fi]->path());
            const std::filesystem::path cand_path = mdir / src_path.filename();
            std::error_code ec;
            if (!std::filesystem::is_regular_file(cand_path, ec) || ec) {
                LLAMA_LOG_WARN("%s: [MOE-RAM-TIER] mirror shard missing for %s (%s); using primary only\n",
                        __func__, src_path.filename().string().c_str(), cand_path.string().c_str());
                continue;
            }
            const uintmax_t msize = std::filesystem::file_size(cand_path, ec);
            if (ec || msize != ml.files[fi]->size()) {
                LLAMA_LOG_WARN("%s: [MOE-RAM-TIER] mirror shard size mismatch for %s (mirror %llu != primary %zu); using primary only\n",
                        __func__, src_path.filename().string().c_str(),
                        (unsigned long long) msize, ml.files[fi]->size());
                continue;
            }
            mirror_paths[fi] = cand_path.string();
            n_mirror_shards++;
        }
    }

    struct cand {
        const ggml_tensor * tensor;
        int                 fd;
        size_t              file_idx;
        size_t              offs;
        size_t              nbytes;
        int32_t             layer;
    };
    std::vector<cand> cands;
    std::set<const void *> seen;
    size_t total_host_bytes = 0;
    size_t skipped = 0;

    for (size_t il = 0; il < model.layers.size(); ++il) {
        const auto & layer = model.layers[il];
        std::vector<const ggml_tensor *> layer_exps = {
            layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps
        };
        if (layer.has_moe_bucket_split()) {
            layer_exps.push_back(layer.ffn_gate_up_exps_hot);
            layer_exps.push_back(layer.ffn_gate_exps_hot);
            layer_exps.push_back(layer.ffn_up_exps_hot);
            layer_exps.push_back(layer.ffn_down_exps_hot);
            layer_exps.push_back(layer.ffn_gate_up_exps_cold);
            layer_exps.push_back(layer.ffn_gate_exps_cold);
            layer_exps.push_back(layer.ffn_up_exps_cold);
            layer_exps.push_back(layer.ffn_down_exps_cold);
        }
        for (const ggml_tensor * t : layer_exps) {
            if (t == nullptr || t->buffer == nullptr || t->data == nullptr || t->view_src != nullptr || t->extra != nullptr ||
                    ggml_type_is_exl3_nt(t->type) ||
                    !ggml_backend_buffer_is_host(t->buffer) || !ggml_is_contiguous(t) || t->ne[3] != 1 || t->ne[2] <= 0) {
                continue;
            }
            if (!seen.insert(t->data).second) {
                continue; // looped layer sharing physical expert weights
            }
            const auto it = ml.weights_map.find(ggml_get_name(t));
            if (it == ml.weights_map.end() || it->second.idx >= ml.mappings.size() || !ml.mappings[it->second.idx]) {
                continue;
            }
            const auto & w = it->second;
            const size_t nb = ggml_nbytes(t);
            if ((const uint8_t *) t->data != (const uint8_t *) ml.mappings[w.idx]->addr() + w.offs ||
                    t->nb[2] * (size_t) t->ne[2] != nb) {
                skipped++;
                continue;
            }
            const int fd = ml.files.at(w.idx)->file_id();
            cands.push_back({ t, fd, w.idx, w.offs, nb, (int32_t) il });
            total_host_bytes += nb;
        }
    }

    if (cands.empty()) {
        if (mode == llama_moe_ram_mode::explicit_mib) {
            LLAMA_LOG_WARN("%s: [MOE-RAM-TIER] no mapped host expert tensors (%zu skipped); disabled\n", __func__, skipped);
        }
        return;
    }

    llama_moe_ram_budget_input in;
    in.mode              = mode;
    in.explicit_bytes    = explicit_bytes;
    in.host_expert_bytes = total_host_bytes;
    in.available_bytes   = llama_moe_arena::available_memory();
    in.headroom_bytes    = ram_setup_headroom_bytes();
    in.reserve_bytes     = ram_setup_reserve_bytes();

    const llama_moe_ram_budget_plan plan = llama_moe_ram_tier_plan_budget(in);
    if (!plan.engage) {
        if (mode == llama_moe_ram_mode::explicit_mib) {
            LLAMA_LOG_WARN("%s: [MOE-RAM-TIER] not engaged (%s)\n", __func__, plan.reason);
        } else {
            LLAMA_LOG_INFO("%s: [MOE-RAM-TIER] auto inactive (%s; %.2f GiB host experts, %.2f GiB available, %.2f GiB headroom)\n",
                    __func__, plan.reason, total_host_bytes / 1073741824.0,
                    in.available_bytes / 1073741824.0, in.headroom_bytes / 1073741824.0);
        }
        return;
    }

    const int n_threads = ram_setup_threads();
    auto tier = std::make_unique<llama_moe_ram_tier>(plan.budget_bytes, n_threads);

#ifdef LLAMA_MOE_RAM_SETUP_LINUX
    const char * drop_env = getenv("LLAMA_MOE_RAM_DROP");
    const bool drop = drop_env == nullptr || strcmp(drop_env, "0") != 0;
#endif
    size_t n_reg = 0;
    for (const cand & c : cands) {
        const char * mpath = (c.file_idx < mirror_paths.size() && !mirror_paths[c.file_idx].empty())
            ? mirror_paths[c.file_idx].c_str() : nullptr;
        if (tier->add(c.tensor->data, c.fd, c.offs, c.tensor->nb[2], c.tensor->ne[2], c.layer, &model, mpath)) {
            n_reg++;
#ifdef LLAMA_MOE_RAM_SETUP_LINUX
            if (drop) {
                posix_fadvise(c.fd, (off_t) c.offs, (off_t) c.nbytes, POSIX_FADV_DONTNEED);
            }
#endif
        }
    }
    if (n_reg == 0 || !tier->finalize(true)) {
        LLAMA_LOG_WARN("%s: [MOE-RAM-TIER] failed to allocate bounded %.1f MiB hot-expert RAM pool; staying on mmap\n",
                __func__, plan.budget_bytes / 1048576.0);
        return;
    }

    // Optional STRP warm-seeding when --moe-profile is supplied.
    size_t n_prefilled = 0;
    const char * prefill_env = getenv("LLAMA_MOE_RAM_PREFILL");
    const bool want_prefill = prefill_env == nullptr || strcmp(prefill_env, "0") != 0;
    if (want_prefill) {
        const char * prof = getenv("GGML_MOE_CACHE_PROFILE_LOAD");
        if (prof && *prof) {
            const char * skip_env = getenv("LLAMA_MOE_RAM_PROFILE_SKIP");
            const size_t skip_top = (skip_env && *skip_env) ? (size_t) std::max(0L, strtol(skip_env, nullptr, 10)) : 0;
            const auto ranked = load_strp_ranked(prof, skip_top);
            if (!ranked.empty()) {
                n_prefilled = tier->prefill_ranked(ranked);
            }
        }
    }

    const llama_moe_ram_stats st = tier->stats();
    llama_moe_ram_tier_global_set(std::move(tier));
#ifdef LLAMA_MOE_RAM_SETUP_LINUX
    const char * page_cache_mode = drop ? "dropped" : "kept";
#else
    const char * page_cache_mode = "OS-managed";
#endif
    LLAMA_LOG_WARN("%s: [MOE-RAM-TIER] active (%s): %zu expert tensors (%.2f GiB on storage) behind %.1f / %.1f MiB "
            "bounded hot-RAM pool (%zu slots across %zu size classes, %s, direct-IO %llu/%zu (%zu open handles), "
            "dual-NVMe mirror %llu/%zu (%zu shards, %zu open handles), %d threads, %s page cache%s)\n",
            __func__, plan.reason, n_reg, total_host_bytes / 1073741824.0,
            st.allocated / 1048576.0, st.budget / 1048576.0,
            st.total_slots, st.n_pools,
            st.pinned ? "CUDA-pinned" : "unpinned",
            (unsigned long long) st.direct_files, n_reg, st.open_primary_handles,
            (unsigned long long) st.mirror_files, n_reg, n_mirror_shards, st.open_mirror_handles,
            n_threads,
            page_cache_mode,
            n_prefilled > 0 ? ", STRP warm-seeded" : "");
#endif
}
