// fork (SURGE-cache, elastic KV): the record pages of a single-sequence SJ-KVaRN cache past the live context are
// unmapped so the MoE expert cache can use that VRAM, and mapped again before the context reaches them.
// Opt-in: LLAMA_ELASTIC_KV=1 (off: the pools stay in the plain KV buffer, nothing here runs).
// LLAMA_ELASTIC_KV_STEP=N: mapping step in positions (default 16384; rounded to whole record groups).
// The record pool of layer l holds group g (positions sink + g*G .. sink + (g+1)*G) of every head at bytes
// [g*H*rec_bytes, (g+1)*H*rec_bytes) (group-major, see the seal kernel), so the groups below a position are a prefix.

#include "llama-kv-cache.h"
#include "llama-split-buft.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-kv-moe-lend.h"
#include "llama-smallfit.h"
#include "llama-vram-ledger.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

using elastic_set_fn    = bool   (*)(ggml_backend_buffer_t, const size_t *, const size_t *, int);
using elastic_mapped_fn = size_t (*)(ggml_backend_buffer_t);

static void * elastic_proc(ggml_backend_buffer_t buf, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf));
    return dev ? ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), name) : nullptr;
}

// fork (ELASTICMEM): true when the fit (or user) set a runtime keep line (LLAMA_ELASTIC_KV_KEEP_MIB).
static bool elastic_has_keep_env() { const char * e = getenv("LLAMA_ELASTIC_KV_KEEP_MIB"); return e != nullptr && e[0] != '\0'; }

// LLAMA_ELASTIC_KV_SOFT_FLOOR=0: the --fit-target margin is never used for KV growth (the call fails instead).
static size_t elastic_soft_floor(size_t fit_floor, size_t min_keep) {
    static const bool on = [] { const char * e = getenv("LLAMA_ELASTIC_KV_SOFT_FLOOR"); return !(e && strcmp(e, "0") == 0); }();
    return llama_kv_elastic_soft_floor(fit_floor, min_keep, llama_vram_ledger::keep_margin_bytes(),
            LLAMA_KV_ELASTIC_HARD_FLOOR_MIB << 20, on);
}

static void elastic_warn_soft_floor(size_t fit_floor, size_t soft) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) {
        LLAMA_LOG_WARN("[ELASTICKV] VRAM is short: the KV cache grows into the --fit-target margin of %zu MiB, down to %zu MiB free "
                "(LLAMA_ELASTIC_KV_SOFT_FLOOR=0 fails the request instead)\n", fit_floor >> 20, soft >> 20);
    }
}

// fork (ELASTICMEM): read LLAMA_ELASTIC_KV_MU_PCT dynamically (default 80) so fit step-down propagates to boot.
static long elastic_mu_pct_env() {
    const char * p = getenv("LLAMA_ELASTIC_KV_MU_PCT");
    return std::min(100l, std::max(0l, p && p[0] ? strtol(p, nullptr, 10) : 80l));
}

uint32_t llama_kv_cache::elastic_mu_boot_groups() const {
    // fork (ELASTICMEM): without a fit-derived keep (e.g. --fit off), map 100% at boot unless
    // on-demand KV->MoE lending is active (then start at one mapping step and lend the rest).
    if (!ctxs_bufs.no_alloc && !elastic_has_keep_env()) {
        if (elastic_kv_lend_active && sj_kvarn.group > 0) {
            const uint32_t step_g = std::max<uint32_t>(1u, (llama_kv_moe_lend_step_pos() + sj_kvarn.group - 1u) / sj_kvarn.group);
            return std::min(sj_kvarn_n_groups, step_g);
        }
        return sj_kvarn_n_groups;
    }
    const long pct = elastic_mu_pct_env();
    return (uint32_t) std::min<uint64_t>(sj_kvarn_n_groups, ((uint64_t) sj_kvarn_n_groups * pct + 99) / 100);
}

static size_t elastic_plan_boot_ranges(const ggml_context * ctx, ggml_backend_buffer_type_t buft,
        uint32_t n_groups, uint32_t boot_groups, std::vector<size_t> & off, std::vector<size_t> & len) {
    off.clear(); len.clear();
    size_t total = 0;
    if (!ctx || !buft || n_groups == 0) { return 0; }
    const size_t align = ggml_backend_buft_get_alignment(buft);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src != nullptr || t->data != nullptr) { continue; }
        off.push_back(total);
        len.push_back((ggml_nbytes(t) / n_groups) * boot_groups);
        total += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
    }
    return total;
}

size_t llama_kv_cache::elastic_boot_mapped_estimate(const ggml_context * ctx, ggml_backend_buffer_type_t buft) const {
    const uint32_t boot_groups = elastic_mu_boot_groups();
    std::vector<size_t> off, len;
    const size_t total = elastic_plan_boot_ranges(ctx, buft, sj_kvarn_n_groups, boot_groups, off, len);
    if (total == 0 || boot_groups == 0) { return 0; }
    if (boot_groups >= sj_kvarn_n_groups) { return total; }
    constexpr size_t page = size_t(2) << 20; // CUDA VMM granularity (matches ggml_cuda_elastic_set_ranges)
    const size_t total_pages = std::max<size_t>(1, (total + page - 1) / page);
    size_t n_pages = 0, next_page = 0;
    for (size_t i = 0; i < off.size(); ++i) {
        if (len[i] == 0) { continue; }
        const size_t lo = std::max(off[i] / page, next_page);
        const size_t hi = std::min(total_pages - 1, (off[i] + len[i] - 1) / page);
        if (hi + 1 > lo) { n_pages += hi + 1 - lo; next_page = hi + 1; }
    }
    return n_pages * page;
}

uint32_t llama_kv_cache::kv_tier_boot_groups() const {
    return sj_kvarn_n_groups > 0 ? std::min<uint32_t>(sj_kvarn_n_groups, 128u) : 0u;
}

uint32_t llama_kv_cache::kv_tier_boot_groups_for(ggml_backend_buffer_type_t buft) const {
    const uint32_t base = kv_tier_boot_groups();
    if (base == 0 || !buft) {
        return base;
    }
    auto cap_for = [&](ggml_backend_buffer_type_t b) -> uint32_t {
        auto it = kv_tier_pending.find(b);
        if (it == kv_tier_pending.end()) {
            return base;
        }
        const uint32_t rec_cells = it->second.spec.record_cells > 0 ? it->second.spec.record_cells : sj_kvarn.group;
        uint32_t g_base = base;
        if (it->second.dev != nullptr && g_base > 16u) {
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(it->second.dev, &free_b, &total_b);
            if (total_b > 0 && (total_b <= (size_t(12) << 30) || free_b < (size_t(1536) << 20))) {
                g_base = std::min<uint32_t>(g_base, 16u);
            }
        }
        return llama_kv_tier_boot_groups_capped(g_base, sj_kvarn_n_groups, rec_cells, it->second.hot_ceiling_cells);
    };
    if (llama_buft_is_kv_tier_simple(buft)) {
        return cap_for(buft);
    }
    const size_t n_sub = ggml_backend_meta_buft_n_bufts(buft);
    if (n_sub > 0) {
        uint32_t g = base;
        for (size_t j = 0; j < n_sub; ++j) {
            g = std::min(g, cap_for(ggml_backend_meta_buft_simple_buft(buft, j)));
        }
        return g;
    }
    return base;
}

uint32_t llama_kv_cache::kv_tier_full_groups_for(ggml_backend_buffer_type_t buft) const {
    const uint32_t base = sj_kvarn_n_groups;
    if (base == 0 || !buft) {
        return base;
    }
    auto cap_for = [&](ggml_backend_buffer_type_t b) -> uint32_t {
        auto it = kv_tier_pending.find(b);
        if (it == kv_tier_pending.end()) {
            return base;
        }
        const uint32_t rec_cells = it->second.spec.record_cells > 0 ? it->second.spec.record_cells : sj_kvarn.group;
        return llama_kv_tier_boot_groups_capped(base, sj_kvarn_n_groups, rec_cells, it->second.hot_ceiling_cells);
    };
    if (llama_buft_is_kv_tier_simple(buft)) {
        return cap_for(buft);
    }
    const size_t n_sub = ggml_backend_meta_buft_n_bufts(buft);
    if (n_sub > 0) {
        uint32_t g = base;
        for (size_t j = 0; j < n_sub; ++j) {
            g = std::min(g, cap_for(ggml_backend_meta_buft_simple_buft(buft, j)));
        }
        return g;
    }
    return base;
}

size_t llama_kv_cache::kv_tier_mapped_estimate_groups(const ggml_context * ctx, ggml_backend_buffer_type_t buft, uint32_t groups) const {
    std::vector<size_t> off, len;
    const size_t total = elastic_plan_boot_ranges(ctx, buft, sj_kvarn_n_groups, groups, off, len);
    if (total == 0 || groups == 0) { return 0; }
    if (groups >= sj_kvarn_n_groups) { return total; }
    constexpr size_t page = size_t(2) << 20;
    const size_t total_pages = std::max<size_t>(1, (total + page - 1) / page);
    size_t n_pages = 0, next_page = 0;
    for (size_t i = 0; i < off.size(); ++i) {
        if (len[i] == 0) { continue; }
        const size_t lo = std::max(off[i] / page, next_page);
        const size_t hi = std::min(total_pages - 1, (off[i] + len[i] - 1) / page);
        if (hi + 1 > lo) { n_pages += hi + 1 - lo; next_page = hi + 1; }
    }
    return n_pages * page;
}

size_t llama_kv_cache::kv_tier_boot_mapped_estimate(const ggml_context * ctx, ggml_backend_buffer_type_t buft) const {
    return kv_tier_mapped_estimate_groups(ctx, buft, kv_tier_boot_groups_for(buft));
}

// The records mapped at the start, or with LLAMA_FIT_COUNT_GROWTH=1 what the cache cannot do without once the context is full.
size_t llama_kv_cache::kv_tier_fit_estimate(const ggml_context * ctx, ggml_backend_buffer_type_t buft) const {
    const size_t boot_b = kv_tier_boot_mapped_estimate(ctx, buft);
    auto it = kv_tier_pending.find(buft);
    if (!llama_fit_count_growth() || boot_b == 0 || it == kv_tier_pending.end()) {
        return boot_b;
    }
    // set by the start while it chooses the context; below 0 = the whole cache is to stay on the card
    const char * covered = std::getenv("LLAMA_FIT_COUNT_COVERED_MIB");
    if (covered != nullptr && std::atoi(covered) < 0) {
        return kv_tier_mapped_estimate_groups(ctx, buft, kv_tier_full_groups_for(buft));
    }
    size_t n_layers = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        n_layers += t->view_src == nullptr && ggml_nelements(t) != 0 ? 1 : 0;
    }
    const auto & p      = it->second;
    const size_t full_b = kv_tier_mapped_estimate_groups(ctx, buft, kv_tier_full_groups_for(buft));
    const int64_t cells = llama_kv_tier_sat_min_cells(
            llama_kv_tier_least_floor(p.floor_cells > 0 ? p.floor_cells : llama_kv_tier_cfg().floor_cells, llama_kv_tier_cfg().floor_cells, llama_kv_tier_cfg().floor_explicit,
                p.lsa_active, p.has_hot_ceiling),
            int64_t(sj_kvarn.sink), std::max<int64_t>(0, p.window_cells), int64_t(sj_kvarn_n_groups) * int64_t(sj_kvarn.group));
    const size_t least_b = llama_kv_tier_least_bytes(sj_kvarn_n_groups, p.spec.record_cells, p.spec.unit_cells, n_layers, p.spec.heads_local,
            p.spec.unit_head_bytes, p.spec.meta_head_bytes, cells, size_t(2) << 20, full_b);
    // one cache of a device asks for the line
    size_t line_b = 0, covered_b = 0;
    const bool first = std::find_if(kv_tier_pending.begin(), kv_tier_pending.end(), [&](const auto & o) { return o.second.dev == p.dev; }) == it;
    if (covered != nullptr && first && p.dev != nullptr) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(p.dev, &free_b, &total_b);
        line_b    = llama_kv_tier_spill_line(int64_t(total_b), p.dev); // with what --fit-target asks beyond the reserve: the cache never sees that part
        covered_b = size_t(std::max(0, std::atoi(covered))) << 20;
    }
    const size_t meta_b = llama_kv_tier_meta_later_bytes(sj_kvarn_n_groups, 0, n_layers, p.spec.heads_local, p.spec.meta_head_bytes, size_t(2) << 20);
    return llama_kv_tier_fit_bytes(boot_b, least_b, meta_b, line_b, covered_b, full_b);
}

size_t llama_kv_cache::kv_tier_unmapped_growth_estimate(const ggml_context * ctx, ggml_backend_buffer_type_t buft) const {
    const size_t boot_b = kv_tier_fit_estimate(ctx, buft);
    const size_t full_b = kv_tier_mapped_estimate_groups(ctx, buft, kv_tier_full_groups_for(buft));
    return full_b > boot_b ? (full_b - boot_b) : 0;
}

llama_kv_cache::elastic_first_fn llama_kv_cache::elastic_arm_boot_ranges(const ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    const char * bname = buft ? ggml_backend_buft_name(buft) : nullptr;
    if (ctxs_bufs.no_alloc || bname == nullptr) {
        return nullptr;
    }
    // Contiguous elastic VMM backing for plain long-ctx KV (q8_0/f16/etc.) and 8-bit indexer KV across 1..N GPUs.
    // Map only stream 0 [0, boot_cells) at boot on each GPU independently so unused reserved tail stays 0 MiB physical.
    if (sj_kvarn_n_groups == 0 && elastic_idx_step > 0 && strstr(bname, "_Elastic") != nullptr) {
        const uint32_t kv_rows    = get_size();
        const uint32_t boot_pref  = elastic_idx_boot_target > 0 ? elastic_idx_boot_target : elastic_idx_step;
        const uint32_t boot_cells = std::min<uint32_t>(kv_rows, boot_pref);
        if (boot_cells >= kv_rows && n_stream <= 1) {
            return nullptr;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        auto first_fn = dev ? (elastic_first_fn) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_elastic_first_ranges") : nullptr;
        if (first_fn == nullptr) {
            return nullptr;
        }
        std::vector<size_t> off, len;
        size_t total = 0;
        const size_t align = ggml_backend_buft_get_alignment(buft);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (t->view_src != nullptr || t->data != nullptr) {
                continue;
            }
            const size_t t_bytes = ggml_nbytes(t);
            size_t row_b = elastic_idx_row_bytes > 0 ? elastic_idx_row_bytes : t->nb[1];
            size_t pad_b = elastic_idx_row_bytes > 0 ? 512 : 0;
            auto mit = elastic_idx_raw_meta.find(t);
            if (mit != elastic_idx_raw_meta.end()) {
                row_b = mit->second.first;
                pad_b = mit->second.second;
            }
            if (boot_cells > 0 && row_b > 0 && t_bytes > 0) {
                const size_t map_b = std::min<size_t>(t_bytes, (size_t) boot_cells * row_b + pad_b);
                off.push_back(total);
                len.push_back(map_b);
            }
            total += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
        }
        first_fn(off.data(), len.data(), (int) off.size());
        elastic_idx_boot_partial = true;
        elastic_idx_boot_partial_cnt++;
        elastic_idx_boot_cells   = boot_cells;
        return first_fn;
    }
    if (sj_kvarn_n_groups == 0) {
        return nullptr;
    }
    // B1 + H1: Dynamic Tiered KV Cache (CUDA_KV_Tier_* or Meta-wrapped CUDA_KV_Tier_*):
    // - Single-device: arm exact initial Stage 1 boot ranges at allocation time so startup never allocates full VMM.
    // - Meta 2-card: arm deferred 0-page boot (n == -2) so EVERY physical card reserves virtual address space with
    //   0 MiB physical VRAM during ggml_backend_meta_buffer_type_alloc_buffer_n, then attach() maps exact local
    //   init_groups per card (zero peak VRAM spike even at 1M ctx or asymmetric head splits!).
    if (llama_buft_is_kv_tier_simple(buft)) {
        const uint32_t boot_groups = kv_tier_boot_groups_for(buft);
        if (boot_groups == 0 || boot_groups >= sj_kvarn_n_groups) {
            return nullptr;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        auto first_fn = dev ? (elastic_first_fn) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_kv_tier_first_ranges") : nullptr;
        if (first_fn == nullptr) {
            return nullptr;
        }
        std::vector<size_t> off, len;
        elastic_plan_boot_ranges(ctx, buft, sj_kvarn_n_groups, boot_groups, off, len);
        first_fn(off.data(), len.data(), (int) off.size());
        return first_fn;
    }
    if (llama_buft_is_kv_tier(buft)) {
        const size_t n_sub = ggml_backend_meta_buft_n_bufts(buft);
        for (size_t j = 0; j < n_sub; ++j) {
            ggml_backend_buffer_type_t sbuft = ggml_backend_meta_buft_simple_buft(buft, j);
            if (!llama_buft_is_kv_tier_simple(sbuft)) {
                continue;
            }
            ggml_backend_dev_t sdev = ggml_backend_buft_get_device(sbuft);
            auto first_fn = sdev ? (elastic_first_fn) ggml_backend_reg_get_proc_address(
                    ggml_backend_dev_backend_reg(sdev), "ggml_backend_cuda_kv_tier_first_ranges") : nullptr;
            if (first_fn != nullptr) {
                first_fn(nullptr, nullptr, -2); // defer physical mapping to per-card attach()
                return first_fn;
            }
        }
        return nullptr;
    }
    // Single-sequence SJ-KVaRN body: arm compact boot ranges on every GPU independently so
    // unused reserved KV tail stays 0 MiB physical at boot (32K default for dense models, 16K or
    // LLAMA_ELASTIC_KV_STEP when explicit or lending KV tail to MoE cache).
    if (!sj_kvarn_paged && strstr(bname, "_Elastic") != nullptr) {
        const uint32_t step_pos      = llama_kv_moe_lend_step_pos();
        const bool     step_explicit = llama_elastic_kv_step_explicit(
                std::getenv("LLAMA_KV_MOE_LEND_STEP"), std::getenv("LLAMA_ELASTIC_KV_STEP"));
        const uint32_t boot_pos      = llama_elastic_kv_boot_pos_from(
                step_pos, step_explicit, elastic_kv_lend_active, get_size());
        const uint32_t boot_g        = std::max<uint32_t>(1u, (boot_pos + sj_kvarn.group - 1u) / sj_kvarn.group);
        const uint32_t boot_groups   = std::min(sj_kvarn_n_groups, boot_g);
        if (boot_groups < sj_kvarn_n_groups) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            auto first_fn = dev ? (elastic_first_fn) ggml_backend_reg_get_proc_address(
                    ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_elastic_first_ranges") : nullptr;
            if (first_fn != nullptr) {
                std::vector<size_t> off, len;
                elastic_plan_boot_ranges(ctx, buft, sj_kvarn_n_groups, boot_groups, off, len);
                first_fn(off.data(), len.data(), (int) off.size());
                elastic_boot_partial = true;
                elastic_boot_partial_cnt++;
                elastic_boot_groups  = boot_groups;
                return first_fn;
            }
        }
        return nullptr;
    }
    if (!sj_kvarn.elastic_mu_owner || !sj_kvarn_paged || !sj_kvarn_shared_pool ||
            strstr(bname, "_Elastic") == nullptr) { return nullptr; }
    const uint32_t boot_groups = elastic_mu_boot_groups();
    if (boot_groups >= sj_kvarn_n_groups) { return nullptr; }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    auto first_fn = dev ? (elastic_first_fn) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_elastic_first_ranges") : nullptr;
    if (first_fn == nullptr) { return nullptr; }
    std::vector<size_t> off, len;
    elastic_plan_boot_ranges(ctx, buft, sj_kvarn_n_groups, boot_groups, off, len);
    first_fn(off.data(), len.data(), (int) off.size());
    elastic_boot_partial = true;
    elastic_boot_partial_cnt++;
    elastic_boot_groups  = boot_groups;
    return first_fn;
}

void llama_kv_cache::elastic_init() {
    elastic_bufs.clear();
    elastic_buf = nullptr;
    elastic_idx_bufs.clear();
    elastic_idx_buf = nullptr;
    if (ctxs_bufs.no_alloc) {
        return;
    }
    auto add_unique_buf = [](std::vector<elastic_buf_entry> & list, ggml_backend_buffer_t buf) {
        if (buf == nullptr) { return; }
        const char * name = ggml_backend_buffer_name(buf);
        if (name == nullptr || strstr(name, "_Elastic") == nullptr) { return; }
        for (const auto & e : list) {
            if (e.buf == buf) { return; }
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf));
        list.push_back({ dev, buf, nullptr });
    };
    // Check for contiguous elastic plain / 8-bit indexer KV buffers across 1..N GPUs.
    if (!sj_kvarn.enabled() && elastic_idx_step > 0) {
        for (const auto & layer : layers) {
            if (layer.k != nullptr && layer.k->buffer != nullptr) {
                add_unique_buf(elastic_idx_bufs, layer.k->buffer);
            }
            if (layer.v != nullptr && layer.v->buffer != nullptr) {
                add_unique_buf(elastic_idx_bufs, layer.v->buffer);
            }
        }
        bool all_ok = !elastic_idx_bufs.empty();
        for (const auto & e : elastic_idx_bufs) {
            if (elastic_proc(e.buf, "ggml_backend_cuda_elastic_set_ranges") == nullptr) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) {
            elastic_idx_bufs.clear();
        } else {
            elastic_idx_buf = elastic_idx_bufs[0].buf;
            const uint32_t kv_rows  = get_size();
            const uint32_t boot_pref = elastic_idx_boot_target > 0 ? elastic_idx_boot_target : elastic_idx_step;
            const uint32_t boot_c   = std::min<uint32_t>(kv_rows, boot_pref);
            elastic_idx_mapped_cells.assign(n_stream, 0);
            if (elastic_idx_boot_partial && elastic_idx_boot_partial_cnt >= elastic_idx_bufs.size()) {
                if (n_stream > 0) {
                    elastic_idx_mapped_cells[0] = std::min(kv_rows, elastic_idx_boot_cells);
                }
            } else {
                std::fill(elastic_idx_mapped_cells.begin(), elastic_idx_mapped_cells.end(), kv_rows);
                elastic_idx_boot_cells = boot_c;
                if (boot_c < kv_rows || n_stream > 1) {
                    std::vector<uint32_t> target(n_stream, 0);
                    if (n_stream > 0) { target[0] = boot_c; }
                    (void) elastic_idx_fit_cells(target, /*allow_unmap=*/true);
                }
            }
            LLAMA_LOG_INFO("%s: [%s] on across %zu GPU(s): %.1f/%.1f MiB mapped at boot in VMM (%u/%u cells on stream 0, "
                    "step %u cells, %u stream(s); %s=0 off)\n", __func__,
                    elastic_plain_active ? "ELASTICKV" : "ELASTICKV-IDX",
                    elastic_idx_bufs.size(),
                    elastic_idx_mapped() / 1048576.0, elastic_idx_reserved() / 1048576.0,
                    n_stream > 0 ? elastic_idx_mapped_cells[0] : 0u, kv_rows, elastic_idx_step, n_stream,
                    elastic_plain_active ? "LLAMA_ELASTIC_KV" : "LLAMA_KV_MOE_LEND_IDX");
        }
    }
    for (const auto & layer : layers) {
        if (layer.body != nullptr && layer.body->buffer != nullptr) {
            add_unique_buf(elastic_bufs, layer.body->buffer);
        }
    }
    if (elastic_bufs.empty()) {
        return;
    }
    for (const auto & e : elastic_bufs) {
        if (elastic_proc(e.buf, "ggml_backend_cuda_elastic_set_ranges") == nullptr) {
            elastic_bufs.clear();
            return;
        }
    }
    elastic_buf = elastic_bufs[0].buf;
    const uint32_t step_pos      = llama_kv_moe_lend_step_pos();
    const bool     step_explicit = llama_elastic_kv_step_explicit(
            std::getenv("LLAMA_KV_MOE_LEND_STEP"), std::getenv("LLAMA_ELASTIC_KV_STEP"));
    elastic_step     = std::max<uint32_t>(1, (uint32_t) ((step_pos + sj_kvarn.group - 1)/sj_kvarn.group));
    elastic_n_groups = sj_kvarn_n_groups; // all mapped at boot unless partial boot ranges armed
    if (sj_kvarn_paged) {
        // fork (ELASTICMEM): the shared pool maps only its boot share at boot and keeps it as the floor.
        elastic_floor_groups = elastic_mu_boot_groups();
        if (elastic_boot_partial && elastic_boot_partial_cnt >= elastic_bufs.size()) {
            elastic_n_groups = elastic_boot_groups;
        } else if (elastic_floor_groups < sj_kvarn_n_groups) {
            elastic_fit_groups(elastic_floor_groups, true);
        }
        const long pct = sj_kvarn_n_groups > 0
                ? (long) (((uint64_t) elastic_n_groups * 100u + sj_kvarn_n_groups / 2u) / sj_kvarn_n_groups)
                : 100l;
        // the free list is a stack: lowest id on top (it starts that way; sj_kvarn_free_put keeps it so)
        std::sort(sj_kvarn_free.begin(), sj_kvarn_free.end(), std::greater<int32_t>());
        LLAMA_LOG_WARN("%s: [ELASTICKV-MU] shared record pool of %u slots across %zu GPU(s): %.0f/%.0f MiB mapped at boot in VMM "
                "(%u/%u groups/head, %ld%% floor, step %u groups; LLAMA_ELASTIC_KV_MU=0 off)\n", __func__, n_stream,
                elastic_bufs.size(),
                elastic_mapped()/1048576.0, elastic_bytes(sj_kvarn_n_groups)/1048576.0,
                elastic_n_groups, sj_kvarn_n_groups, pct, elastic_step);
        return;
    }
    const uint32_t boot_pos = llama_elastic_kv_boot_pos_from(
            step_pos, step_explicit, elastic_kv_lend_active, get_size());
    const uint32_t boot_g = std::min(sj_kvarn_n_groups,
            std::max<uint32_t>(1u, (boot_pos + sj_kvarn.group - 1u) / sj_kvarn.group));
    if (elastic_boot_partial && elastic_boot_partial_cnt >= elastic_bufs.size()) {
        elastic_n_groups = elastic_boot_groups;
    } else {
        elastic_boot_groups = boot_g;
        if (boot_g < sj_kvarn_n_groups) {
            (void) elastic_fit_groups(boot_g, true);
        }
    }
    LLAMA_LOG_WARN("%s: [ELASTICKV] on across %zu GPU(s): %.1f/%.1f MiB of SJ-KVaRN record pools mapped at boot in VMM "
            "(%u/%u groups/head, step %u groups; LLAMA_ELASTIC_KV=0 off)\n", __func__,
            elastic_bufs.size(),
            elastic_mapped()/1048576.0, elastic_bytes(sj_kvarn_n_groups)/1048576.0,
            elastic_n_groups, sj_kvarn_n_groups, elastic_step);
}

// ---- contiguous plain KV & 8-bit indexer KV elastic VMM helpers (1..N GPUs) ------------------------------------------

ggml_backend_dev_t llama_kv_cache::elastic_idx_device() const {
    return elastic_idx_bufs.empty() ? nullptr : elastic_idx_bufs[0].dev;
}

std::vector<ggml_backend_dev_t> llama_kv_cache::elastic_idx_devices() const {
    std::vector<ggml_backend_dev_t> devs;
    for (const auto & e : elastic_idx_bufs) {
        if (e.dev && std::find(devs.begin(), devs.end(), e.dev) == devs.end()) {
            devs.push_back(e.dev);
        }
    }
    return devs;
}

size_t llama_kv_cache::elastic_idx_mapped() const {
    size_t total = 0;
    for (const auto & e : elastic_idx_bufs) {
        auto fn = (elastic_mapped_fn) elastic_proc(e.buf, "ggml_backend_cuda_elastic_mapped");
        if (fn) { total += fn(e.buf); }
    }
    return total;
}

size_t llama_kv_cache::elastic_idx_mapped_dev(ggml_backend_dev_t dev) const {
    size_t total = 0;
    for (const auto & e : elastic_idx_bufs) {
        if (e.dev != dev) { continue; }
        auto fn = (elastic_mapped_fn) elastic_proc(e.buf, "ggml_backend_cuda_elastic_mapped");
        if (fn) { total += fn(e.buf); }
    }
    return total;
}

size_t llama_kv_cache::elastic_idx_reserved() const {
    size_t total = 0;
    for (const auto & e : elastic_idx_bufs) {
        total += ggml_backend_buffer_get_size(e.buf);
    }
    return total;
}

size_t llama_kv_cache::elastic_idx_reserved_dev(ggml_backend_dev_t dev) const {
    size_t total = 0;
    for (const auto & e : elastic_idx_bufs) {
        if (e.dev == dev) {
            total += ggml_backend_buffer_get_size(e.buf);
        }
    }
    return total;
}

size_t llama_kv_cache::elastic_idx_live_bytes() const {
    if (elastic_idx_bufs.empty()) {
        return 0;
    }
    size_t row_sum = 0;
    for (const auto & layer : layers) {
        if (layer.k != nullptr && is_elastic_idx_buf(layer.k->buffer)) {
            row_sum += layer.k->nb[1];
        }
        if (layer.v != nullptr && is_elastic_idx_buf(layer.v->buffer)) {
            row_sum += layer.v->nb[1];
        }
    }
    uint64_t live_cells = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        live_cells += v_cells[s].used_max_p1();
    }
    return (size_t) live_cells * row_sum;
}

size_t llama_kv_cache::elastic_idx_live_bytes_dev(ggml_backend_dev_t dev) const {
    if (elastic_idx_bufs.empty() || dev == nullptr) {
        return 0;
    }
    size_t row_sum = 0;
    for (const auto & layer : layers) {
        for (ggml_tensor * t : { layer.k, layer.v }) {
            if (t != nullptr && is_elastic_idx_buf(t->buffer) &&
                    ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) == dev) {
                row_sum += t->nb[1];
            }
        }
    }
    uint64_t live_cells = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        live_cells += v_cells[s].used_max_p1();
    }
    return (size_t) live_cells * row_sum;
}

uint32_t llama_kv_cache::elastic_idx_used_max_p1(uint32_t strm) const {
    return strm < n_stream ? v_cells[strm].used_max_p1() : 0u;
}

std::vector<llama_kv_cache::elastic_dev_need> llama_kv_cache::elastic_idx_need_per_device(
        const std::vector<uint32_t> & want_cells) const {
    std::vector<elastic_dev_need> res;
    if (elastic_idx_bufs.empty()) {
        return res;
    }
    using elastic_page_fn = size_t (*)(ggml_backend_buffer_t);
    const uint32_t kv_rows = get_size();
    for (const auto & entry : elastic_idx_bufs) {
        auto page_fn = (elastic_page_fn) elastic_proc(entry.buf, "ggml_backend_cuda_elastic_page");
        size_t page_sz = page_fn != nullptr ? page_fn(entry.buf) : 0;
        if (page_sz == 0) {
            page_sz = size_t(2) << 20;
        }
        auto align_down = [page_sz](size_t v) { return (v / page_sz) * page_sz; };
        auto align_up   = [page_sz](size_t v) { return ((v + page_sz - 1) / page_sz) * page_sz; };

        const uint8_t * base     = (const uint8_t *) ggml_backend_buffer_get_base(entry.buf);
        const size_t    buf_size = ggml_backend_buffer_get_size(entry.buf);
        size_t dev_add = 0;
        for (const auto & layer : layers) {
            for (ggml_tensor * t : { layer.k, layer.v }) {
                if (t == nullptr || t->buffer != entry.buf) {
                    continue;
                }
                const size_t t_off = (size_t) ((const uint8_t *) t->data - base);
                const size_t raw_b = t->view_src != nullptr ? ggml_nbytes(t->view_src) : ggml_nbytes(t);
                const size_t pad_b = ggml_is_quantized(t->type) ? 512 : 0;
                for (uint32_t s = 0; s < n_stream && s < want_cells.size(); ++s) {
                    const uint32_t cur = s < elastic_idx_mapped_cells.size() ? elastic_idx_mapped_cells[s] : 0u;
                    const uint32_t w   = std::min<uint32_t>(want_cells[s], kv_rows);
                    if (w <= cur) {
                        continue;
                    }
                    const size_t s_off = (size_t) s * t->nb[2];
                    const size_t max_l = (t_off + s_off < buf_size)
                            ? std::min(raw_b > s_off ? raw_b - s_off : 0, buf_size - (t_off + s_off))
                            : 0;
                    const size_t cur_l = cur > 0 ? std::min<size_t>(max_l, (size_t) cur * t->nb[1] + pad_b) : 0;
                    const size_t new_l = std::min<size_t>(max_l, (size_t) w * t->nb[1] + pad_b);
                    if (new_l <= cur_l) {
                        continue;
                    }
                    const size_t off0 = t_off + s_off;
                    const size_t pg_lo = align_down(off0);
                    const size_t cur_pg = cur_l > 0 ? (align_up(off0 + cur_l) - pg_lo) : 0;
                    const size_t new_pg = align_up(off0 + new_l) - pg_lo;
                    if (new_pg > cur_pg) {
                        dev_add += (new_pg - cur_pg);
                    }
                }
            }
        }
        if (dev_add > 0 && entry.dev != nullptr) {
            auto it = std::find_if(res.begin(), res.end(),
                    [dev = entry.dev](const elastic_dev_need & x) { return x.dev == dev; });
            if (it != res.end()) {
                it->bytes += dev_add;
            } else {
                res.push_back({ entry.dev, dev_add });
            }
        }
    }
    return res;
}

size_t llama_kv_cache::elastic_idx_need_bytes(const std::vector<uint32_t> & want_cells) const {
    size_t total = 0;
    for (const auto & dn : elastic_idx_need_per_device(want_cells)) {
        total += dn.bytes;
    }
    return total;
}

bool llama_kv_cache::elastic_idx_fit_cells(const std::vector<uint32_t> & want_cells, bool allow_unmap) {
    if (elastic_idx_bufs.empty()) {
        return true;
    }
    const uint32_t kv_rows = get_size();
    std::vector<uint32_t> target(n_stream, 0);
    bool changed = false;
    for (uint32_t s = 0; s < n_stream; ++s) {
        const uint32_t cur = s < elastic_idx_mapped_cells.size() ? elastic_idx_mapped_cells[s] : 0u;
        const uint32_t w   = s < want_cells.size() ? std::min(want_cells[s], kv_rows) : 0u;
        target[s] = allow_unmap ? w : std::max(cur, w);
        if (target[s] != cur) {
            changed = true;
        }
    }
    if (!changed) {
        return true;
    }
    auto apply_entry = [&](const elastic_buf_entry & entry, const std::vector<uint32_t> & cells_vec) -> bool {
        std::vector<size_t> off;
        std::vector<size_t> len;
        const uint8_t * base     = (const uint8_t *) ggml_backend_buffer_get_base(entry.buf);
        const size_t    buf_size = ggml_backend_buffer_get_size(entry.buf);
        for (const auto & layer : layers) {
            for (ggml_tensor * t : { layer.k, layer.v }) {
                if (t == nullptr || t->buffer != entry.buf) {
                    continue;
                }
                const size_t t_off = (size_t) ((const uint8_t *) t->data - base);
                const size_t raw_b = t->view_src != nullptr ? ggml_nbytes(t->view_src) : ggml_nbytes(t);
                const size_t pad_b = ggml_is_quantized(t->type) ? 512 : 0;
                for (uint32_t s = 0; s < n_stream; ++s) {
                    const uint32_t cs = s < cells_vec.size() ? cells_vec[s] : 0u;
                    if (cs == 0) {
                        continue;
                    }
                    const size_t s_off = (size_t) s * t->nb[2];
                    const size_t max_l = (t_off + s_off < buf_size)
                            ? std::min(raw_b > s_off ? raw_b - s_off : 0, buf_size - (t_off + s_off))
                            : 0;
                    const size_t req_l = std::min<size_t>(max_l, (size_t) cs * t->nb[1] + pad_b);
                    if (req_l > 0) {
                        off.push_back(t_off + s_off);
                        len.push_back(req_l);
                    }
                }
            }
        }
        ggml_backend_t be = entry.be;
        if (be == nullptr && elastic_be != nullptr && ggml_backend_get_device(elastic_be) == entry.dev) {
            be = elastic_be;
        }
        using elastic_set_stream_fn = bool (*)(ggml_backend_t, ggml_backend_buffer_t, const size_t *, const size_t *, int);
        auto set_stream = be ? (elastic_set_stream_fn) elastic_proc(entry.buf, "ggml_backend_cuda_elastic_set_ranges_stream") : nullptr;
        auto set        = (elastic_set_fn) elastic_proc(entry.buf, "ggml_backend_cuda_elastic_set_ranges");
        return set_stream ? set_stream(be, entry.buf, off.data(), len.data(), (int) off.size())
                          : (set != nullptr && set(entry.buf, off.data(), len.data(), (int) off.size()));
    };

    // Atomic across all GPUs: if GPU i fails to map, roll back GPUs 0..i-1 cleanly.
    for (size_t i = 0; i < elastic_idx_bufs.size(); ++i) {
        if (!apply_entry(elastic_idx_bufs[i], target)) {
            for (size_t j = 0; j < i; ++j) {
                (void) apply_entry(elastic_idx_bufs[j], elastic_idx_mapped_cells);
            }
            return false;
        }
    }
    elastic_idx_mapped_cells = std::move(target);
    return true;
}

std::vector<uint32_t> llama_kv_cache::elastic_idx_compute_want(
        const slot_info             * active_sinfo,
        const std::vector<uint32_t> * extra_raw,
        bool                        * full_reset_out) const {
    if (elastic_idx_bufs.empty()) {
        if (full_reset_out != nullptr) {
            *full_reset_out = true;
        }
        return {};
    }
    const uint32_t kv_rows = get_size();
    const uint32_t pad     = std::max<uint32_t>(256u, nk_kv_pad_step());
    std::vector<uint32_t> used_p1(n_stream, 0);
    for (uint32_t s = 0; s < n_stream; ++s) {
        used_p1[s] = v_cells[s].used_max_p1();
    }
    uint32_t sinfo_n_kv = 0;
    std::vector<uint32_t> sinfo_strms;
    uint32_t sinfo_s0 = 0, sinfo_s1 = 0;
    bool has_sinfo_range = false;
    if (active_sinfo != nullptr && !active_sinfo->empty()) {
        const uint32_t n_tps = (uint32_t) active_sinfo->size_max();
        sinfo_n_kv = get_n_kv(*active_sinfo);
        sinfo_strms.reserve(active_sinfo->n_stream());
        for (uint32_t k = 0; k < active_sinfo->n_stream(); ++k) {
            const uint32_t s = active_sinfo->strm[k];
            if (s >= n_stream) {
                continue;
            }
            sinfo_strms.push_back(s);
            uint32_t end_s = used_p1[s];
            for (const uint32_t c : active_sinfo->idxs[k]) {
                end_s = std::max(end_s, c + 1u);
            }
            if (end_s > 0) {
                const uint32_t n_pad  = std::max(pad, nk_kv_pad_for(end_s, n_tps));
                const uint32_t padded = (uint32_t) std::min<uint64_t>(kv_rows,
                        std::max<uint64_t>(n_pad, (((uint64_t) end_s + n_pad - 1u) / n_pad) * n_pad));
                sinfo_n_kv = std::max(sinfo_n_kv, padded);
            }
        }
        sinfo_s0        = active_sinfo->s0;
        sinfo_s1        = active_sinfo->s1;
        has_sinfo_range = sinfo_s0 <= sinfo_s1;
    }
    return llama_kv_moe_lend_compute_idx_want(
            n_stream, kv_rows, pad, elastic_idx_step, elastic_idx_boot_cells,
            used_p1, extra_raw,
            sc_info.ssrc, sc_info.sdst, sc_info.n_cells,
            sinfo_n_kv, &sinfo_strms, sinfo_s0, sinfo_s1, has_sinfo_range,
            full_reset_out);
}

static bool elastic_idx_all_devs_fit_cap(
        const std::vector<llama_kv_cache::elastic_dev_need> & needs,
        size_t fit_floor, size_t min_keep, size_t cushion) {
    for (const auto & dn : needs) {
        if (!llama_kv_moe_lend_idx_fits_cap(llama_vram_ledger::dev_free(dn.dev), fit_floor, min_keep, dn.bytes, cushion)) {
            return false;
        }
    }
    return true;
}

template <typename F>
static bool elastic_idx_below_floor_multi(
        const std::vector<llama_kv_cache::elastic_dev_need> & needs,
        size_t fit_floor, size_t min_keep, size_t cushion, F fit) {
    const size_t soft = elastic_soft_floor(fit_floor, min_keep);
    if (soft >= min_keep || !elastic_idx_all_devs_fit_cap(needs, soft, soft, cushion) || !fit()) {
        return false;
    }
    elastic_warn_soft_floor(fit_floor, soft);
    return true;
}

bool llama_kv_cache::elastic_idx_sync(const slot_info * active_sinfo, bool allow_unmap) {
    if (elastic_idx_bufs.empty()) {
        return true;
    }
    const std::vector<uint32_t> want = elastic_idx_compute_want(active_sinfo, nullptr, nullptr);
    const auto needs = elastic_idx_need_per_device(want);
    if (!needs.empty()) {
        const size_t fit_floor = elastic_fit_keep_mib > 0 ? ((size_t) elastic_fit_keep_mib << 20) : 0;
        const size_t min_keep  = std::max(llama_vram_ledger::keep_margin_bytes(), fit_floor);
        const size_t cushion   = size_t(64) << 20;
        const auto & mr        = elastic_make_room_prepare ? elastic_make_room_prepare : elastic_make_room;
        if (mr) {
            for (const auto & dn : needs) {
                const size_t req   = dn.bytes + cushion;
                const size_t free0 = llama_vram_ledger::dev_free(dn.dev);
                if (free0 < min_keep || free0 - min_keep < req) {
                    const size_t ask = (free0 < min_keep + req) ? (min_keep + req - free0) : req;
                    mr(dn.dev, ask);
                }
            }
        }
        auto fits_cap = [&]() {
            return elastic_idx_all_devs_fit_cap(needs, fit_floor, min_keep, cushion);
        };
        bool ok = fits_cap() && elastic_idx_fit_cells(want, false);
        if (!ok && mr) {
            for (const auto & dn : needs) {
                const size_t req = dn.bytes + cushion;
                const size_t f1  = llama_vram_ledger::dev_free(dn.dev);
                const size_t ask = (f1 < min_keep + req) ? (min_keep + req - f1) : req;
                mr(dn.dev, ask);
            }
            ok = fits_cap() && elastic_idx_fit_cells(want, false);
        }
        if (!ok && !elastic_idx_below_floor_multi(needs, fit_floor, min_keep, cushion,
                [&]() { return elastic_idx_fit_cells(want, false); })) {
            return false;
        }
    }
    if (allow_unmap) {
        (void) elastic_idx_fit_cells(want, true);
    }
    return true;
}

bool llama_kv_cache::elastic_idx_ensure_stream_cells(uint32_t strm, uint32_t n_cells) {
    if (elastic_idx_bufs.empty() || strm >= n_stream || n_cells == 0) {
        return true;
    }
    const uint32_t kv_rows  = get_size();
    const uint32_t target_c = llama_kv_moe_lend_quantize_cells(n_cells, elastic_idx_step, strm == 0 ? elastic_idx_boot_cells : 0u, kv_rows);
    if (strm < elastic_idx_mapped_cells.size() && elastic_idx_mapped_cells[strm] >= target_c) {
        return true;
    }
    std::vector<uint32_t> want = elastic_idx_mapped_cells;
    if (want.size() < n_stream) {
        want.resize(n_stream, 0);
    }
    want[strm] = std::max(want[strm], target_c);
    const auto needs = elastic_idx_need_per_device(want);
    if (!needs.empty()) {
        const size_t fit_floor = elastic_fit_keep_mib > 0 ? ((size_t) elastic_fit_keep_mib << 20) : 0;
        const size_t min_keep  = std::max(llama_vram_ledger::keep_margin_bytes(), fit_floor);
        const size_t cushion   = size_t(64) << 20;
        const auto & mr        = elastic_make_room_prepare ? elastic_make_room_prepare : elastic_make_room;
        if (mr) {
            for (const auto & dn : needs) {
                const size_t req   = dn.bytes + cushion;
                const size_t free0 = llama_vram_ledger::dev_free(dn.dev);
                if (free0 < min_keep || free0 - min_keep < req) {
                    mr(dn.dev, min_keep + req - free0);
                }
            }
        }
        auto fits_cap = [&]() {
            return elastic_idx_all_devs_fit_cap(needs, fit_floor, min_keep, cushion);
        };
        bool ok = fits_cap() && elastic_idx_fit_cells(want, false);
        if (!ok && mr) {
            for (const auto & dn : needs) {
                const size_t req = dn.bytes + cushion;
                const size_t f1  = llama_vram_ledger::dev_free(dn.dev);
                const size_t ask = (f1 < min_keep + req) ? (min_keep + req - f1) : req;
                mr(dn.dev, ask);
            }
            ok = fits_cap() && elastic_idx_fit_cells(want, false);
        }
        return ok || elastic_idx_below_floor_multi(needs, fit_floor, min_keep, cushion,
                [&]() { return elastic_idx_fit_cells(want, false); });
    }
    return true;
}

uint32_t llama_kv_cache::elastic_stream_used_cells(uint32_t strm) const {
    if (strm >= n_stream) {
        return 0u;
    }
    uint32_t used = v_cells[strm].used_max_p1();
    if (sj_kvarn.enabled() && strm < sj_kvarn_st.size()) {
        const auto & st = sj_kvarn_st[strm];
        used = std::max(used, st.N);
        if (st.B > sj_kvarn.sink) {
            used = std::max(used, st.B);
        }
        if (st.B_pending > sj_kvarn.sink) {
            used = std::max(used, st.B_pending);
        }
    }
    return used;
}

uint32_t llama_kv_cache::elastic_seq_used_cells(llama_seq_id seq_id) const {
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return elastic_used_cells_max();
    }
    return elastic_stream_used_cells(seq_to_stream[(size_t) seq_id]);
}

uint32_t llama_kv_cache::elastic_used_cells_max() const {
    uint32_t used = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        used = std::max(used, elastic_stream_used_cells(s));
    }
    return used;
}

uint32_t llama_kv_cache::elastic_groups_for(uint32_t n_cells) const {
    // a cell seals only once it is `tail` cells behind the end, so this over-counts by the tail at most
    const uint32_t min_g = elastic_boot_groups > 0 ? elastic_boot_groups : elastic_step;
    const uint32_t g = llama_kv_moe_lend_elastic_groups_for(
            n_cells, sj_kvarn.sink, sj_kvarn.group, elastic_step, sj_kvarn_n_groups);
    return std::min(sj_kvarn_n_groups, std::max(g, min_g));
}

size_t llama_kv_cache::elastic_bytes(uint32_t g) const {
    size_t res = 0;
    for (const auto & layer : layers) {
        if (layer.body != nullptr && is_elastic_buf(layer.body->buffer)) {
            res += (size_t) g*hparams.n_head_kv(layer.il)*layer.sj_kvarn_rec_bytes;
        }
    }
    return res;
}

size_t llama_kv_cache::elastic_mapped() const {
    size_t total = 0;
    for (const auto & e : elastic_bufs) {
        auto fn = (elastic_mapped_fn) elastic_proc(e.buf, "ggml_backend_cuda_elastic_mapped");
        if (fn) { total += fn(e.buf); }
    }
    return total;
}

size_t llama_kv_cache::elastic_mapped_dev(ggml_backend_dev_t dev) const {
    size_t total = 0;
    for (const auto & e : elastic_bufs) {
        if (e.dev != dev) { continue; }
        auto fn = (elastic_mapped_fn) elastic_proc(e.buf, "ggml_backend_cuda_elastic_mapped");
        if (fn) { total += fn(e.buf); }
    }
    return total;
}

ggml_backend_dev_t llama_kv_cache::elastic_device() const {
    return elastic_bufs.empty() ? nullptr : elastic_bufs[0].dev;
}

std::vector<ggml_backend_dev_t> llama_kv_cache::elastic_devices() const {
    std::vector<ggml_backend_dev_t> devs;
    for (const auto & e : elastic_bufs) {
        if (e.dev && std::find(devs.begin(), devs.end(), e.dev) == devs.end()) {
            devs.push_back(e.dev);
        }
    }
    return devs;
}

void llama_kv_cache::elastic_bind_backend(ggml_backend_t be) {
    if (be == nullptr) {
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    for (auto & e : elastic_bufs) {
        if (e.dev == dev && e.be == nullptr) {
            e.be = be;
        }
    }
    for (auto & e : elastic_idx_bufs) {
        if (e.dev == dev && e.be == nullptr) {
            e.be = be;
        }
    }
    if (elastic_be == nullptr && (elastic_device() == dev || elastic_idx_device() == dev)) {
        elastic_be = be;
    }
}

size_t llama_kv_cache::elastic_reserved() const {
    size_t total = 0;
    for (const auto & e : elastic_bufs) {
        total += ggml_backend_buffer_get_size(e.buf);
    }
    return total;
}

size_t llama_kv_cache::elastic_reserved_dev(ggml_backend_dev_t dev) const {
    size_t total = 0;
    for (const auto & e : elastic_bufs) {
        if (e.dev == dev) {
            total += ggml_backend_buffer_get_size(e.buf);
        }
    }
    return total;
}

size_t llama_kv_cache::elastic_live_bytes() const {
    if (elastic_bufs.empty()) {
        return 0;
    }
    if (sj_kvarn_paged) {
        uint64_t live = elastic_records_hw();
        for (const auto & st : sj_kvarn_st) {
            const uint32_t base = std::max(st.B, sj_kvarn.sink);
            if (st.N > base) {
                live += (st.N - base + sj_kvarn.group - 1) / sj_kvarn.group;
            }
        }
        return elastic_bytes((uint32_t) std::min<uint64_t>(sj_kvarn_n_groups, live));
    }
    const uint32_t n_pos = sj_kvarn_st.empty() ? 0 : sj_kvarn_st[0].N;
    const uint32_t g = n_pos > sj_kvarn.sink ? (n_pos - sj_kvarn.sink + sj_kvarn.group - 1) / sj_kvarn.group : 0;
    return elastic_bytes(std::min(sj_kvarn_n_groups, g));
}

size_t llama_kv_cache::elastic_live_bytes_dev(ggml_backend_dev_t dev) const {
    if (elastic_bufs.empty() || dev == nullptr) {
        return 0;
    }
    uint32_t g = 0;
    if (sj_kvarn_paged) {
        uint64_t live = elastic_records_hw();
        for (const auto & st : sj_kvarn_st) {
            const uint32_t base = std::max(st.B, sj_kvarn.sink);
            if (st.N > base) {
                live += (st.N - base + sj_kvarn.group - 1) / sj_kvarn.group;
            }
        }
        g = (uint32_t) std::min<uint64_t>(sj_kvarn_n_groups, live);
    } else {
        const uint32_t n_pos = sj_kvarn_st.empty() ? 0 : sj_kvarn_st[0].N;
        const uint32_t raw_g = n_pos > sj_kvarn.sink ? (n_pos - sj_kvarn.sink + sj_kvarn.group - 1) / sj_kvarn.group : 0;
        g = std::min(sj_kvarn_n_groups, raw_g);
    }
    size_t res = 0;
    for (const auto & layer : layers) {
        if (layer.body != nullptr && is_elastic_buf(layer.body->buffer) &&
                ggml_backend_buft_get_device(ggml_backend_buffer_get_type(layer.body->buffer)) == dev) {
            res += (size_t) g * hparams.n_head_kv(layer.il) * layer.sj_kvarn_rec_bytes;
        }
    }
    return res;
}

// fork (ELASTICMEM): per-device bytes still to map to grow from elastic_n_groups to target_groups
std::vector<llama_kv_cache::elastic_dev_need> llama_kv_cache::elastic_need_per_device(uint32_t target_groups) const {
    std::vector<elastic_dev_need> res;
    const uint32_t g = std::min(target_groups, sj_kvarn_n_groups);
    if (elastic_bufs.empty() || g <= elastic_n_groups) { return res; }
    const uint32_t dg = g - elastic_n_groups;
    for (const auto & layer : layers) {
        if (layer.body == nullptr || !is_elastic_buf(layer.body->buffer)) { continue; }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(layer.body->buffer));
        const size_t bytes = (size_t) dg * hparams.n_head_kv(layer.il) * layer.sj_kvarn_rec_bytes;
        if (!dev || bytes == 0) { continue; }
        auto it = std::find_if(res.begin(), res.end(), [dev](const elastic_dev_need & x) { return x.dev == dev; });
        if (it != res.end()) { it->bytes += bytes; } else { res.push_back({ dev, bytes }); }
    }
    return res;
}

// fork (ELASTICMEM): ask make_room(dev, shortfall) for each short device; if none was short, call fallback(need_i) on each
template <typename MakeRoomFn, typename FallbackFn>
static void elastic_cover_devices(const std::vector<llama_kv_cache::elastic_dev_need> & needs,
        size_t keep, MakeRoomFn && make_room, FallbackFn && fallback) {
    bool any_short = false;
    for (const auto & dn : needs) {
        const size_t room = llama_smallfit_elastic_room(dn.bytes + (size_t(64) << 20), llama_vram_ledger::dev_free(dn.dev), keep);
        if (room > 0) { any_short = true; make_room(dn.dev, room); }
    }
    if (!any_short) {
        for (const auto & dn : needs) {
            const size_t ask = fallback(dn.bytes + (size_t(64) << 20));
            if (ask > 0) { make_room(dn.dev, ask); }
        }
    }
}

// fork (ELASTICMEM): per-device shortfall against keep_fn(dev) (which already includes the 64 MiB VMM rounding).
template <typename KeepFn, typename MakeRoomFn, typename FallbackFn>
static void elastic_cover_devices_keep(const std::vector<llama_kv_cache::elastic_dev_need> & needs,
        KeepFn && keep_fn, MakeRoomFn && make_room, FallbackFn && fallback) {
    bool any_short = false;
    for (const auto & dn : needs) {
        const size_t keep = keep_fn(dn.dev);
        const size_t free = llama_vram_ledger::dev_free(dn.dev);
        const size_t need = dn.bytes > SIZE_MAX - keep ? SIZE_MAX : dn.bytes + keep;
        const size_t room = free < need ? need - free : 0;
        if (room > 0) { any_short = true; make_room(dn.dev, room); }
    }
    if (!any_short) {
        for (const auto & dn : needs) {
            const size_t ask = fallback(dn.bytes + (size_t(64) << 20));
            if (ask > 0) { make_room(dn.dev, ask); }
        }
    }
}

// fork (ELASTICMEM): runtime keep line for paged MU elastic KV growth = fit free target
// (LLAMA_ELASTIC_KV_KEEP_MIB) + remaining transient growth (max(0, peak - cur)) + 64 MiB rounding; 0 if unset.
size_t llama_kv_cache::elastic_keep_line(ggml_backend_dev_t dev) const {
    const char * e = getenv("LLAMA_ELASTIC_KV_KEEP_MIB");
    if (e == nullptr || e[0] == '\0') { return 0; }
    const long mib = std::max<long>(0l, strtol(e, nullptr, 10));
    const size_t reserve   = (size_t) mib << 20;
    const size_t transient = elastic_transient_growth ? elastic_transient_growth(dev) : 0;
    const size_t rounding  = mib > 0 ? (size_t(128) << 20) : (size_t(64) << 20);
    const size_t sum = reserve > SIZE_MAX - transient ? SIZE_MAX : reserve + transient;
    return sum > SIZE_MAX - rounding ? SIZE_MAX : sum + rounding;
}

// fork (ELASTICMEM): single keep-line cap check used by every paged MU map site (only active when fit set keep).
bool llama_kv_cache::elastic_can_map_groups(uint32_t g) const {
    g = std::min(g, sj_kvarn_n_groups);
    if (elastic_buf == nullptr || !sj_kvarn_paged || g <= elastic_n_groups || !elastic_has_keep_env()) {
        return true;
    }
    for (const auto & dn : elastic_need_per_device(g)) {
        const size_t keep = elastic_keep_line(dn.dev);
        const size_t free = llama_vram_ledger::dev_free(dn.dev);
        if (free < keep || free - keep < dn.bytes) {
            return false;
        }
    }
    return true;
}

int32_t llama_kv_cache::elastic_oom_seq_delta(llama_seq_id seq_id) const {
    if (seq_id < 0 || (size_t) seq_id >= elastic_oom_seq_deltas.size()) {
        return 0;
    }
    return elastic_oom_seq_deltas[(size_t) seq_id];
}

uint32_t llama_kv_cache::elastic_mapped_pos() const {
    if (elastic_buf == nullptr || !sj_kvarn_paged) {
        return 0;
    }
    const uint64_t pos = (uint64_t) elastic_n_groups * sj_kvarn.group +
            (uint64_t) n_stream * (sj_kvarn.sink + sj_kvarn.tail);
    return (uint32_t) std::min<uint64_t>(UINT32_MAX, pos);
}

// fork (ELASTICMEM): real paged record-pool capacity in positions under elastic_keep_line =
// mapped groups + additional groups mappable under the same keep-line check as elastic_can_map_groups.
uint32_t llama_kv_cache::elastic_capacity_pos() const {
    if (elastic_buf == nullptr || !sj_kvarn_paged) {
        return 0;
    }
    uint32_t cap_g = std::min(elastic_n_groups, sj_kvarn_n_groups);
    if (cap_g < sj_kvarn_n_groups) {
        const uint32_t rem = sj_kvarn_n_groups - cap_g;
        uint32_t add_g = rem;
        const auto per_group = elastic_need_per_device(cap_g + 1);
        if (per_group.empty()) {
            return 0;
        }
        for (const auto & dn : per_group) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dn.dev, &free, &total);
            if (total == 0) {
                return 0;
            }
            const size_t keep = elastic_keep_line(dn.dev);
            const size_t room = free > keep ? free - keep : 0;
            add_g = std::min<uint32_t>(add_g, (uint32_t) std::min<size_t>(rem, room / dn.bytes));
        }
        cap_g += add_g;
    }
    const uint64_t pos = (uint64_t) cap_g * sj_kvarn.group;
    return (uint32_t) std::min<uint64_t>(UINT32_MAX, pos);
}

// fork (ELASTICMEM): sealed record positions referenced exclusively by seq_id (refcount == 1).
// Shared records (seq_cp, n>1 siblings, shared prefixes) have refcount > 1 and are not counted.
uint32_t llama_kv_cache::elastic_seq_owned_pos(llama_seq_id seq_id) const {
    if (!sj_kvarn_paged || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return 0;
    }
    const uint32_t strm = seq_to_stream[(size_t) seq_id];
    if (strm >= sj_kvarn_st.size()) {
        return 0;
    }
    uint64_t owned = 0;
    for (const int32_t r : sj_kvarn_st[strm].table) {
        if (r >= 0 && (size_t) r < sj_kvarn_ref.size() && sj_kvarn_ref[(size_t) r] == 1) {
            ++owned;
        }
    }
    const uint64_t pos = owned * sj_kvarn.group;
    return (uint32_t) std::min<uint64_t>(UINT32_MAX, pos);
}

// fork (ELASTICMEM): records not owned exclusively by any active sequence (shared ref > 1, idle/non-active, lent scratch).
uint32_t llama_kv_cache::elastic_unowned_pos(
        uint32_t capacity_pos, const llama_seq_id * active_seqs, int32_t n_active,
        uint32_t * active_shared_pos, uint32_t * fixed_slot_pos) const {
    if (fixed_slot_pos) { *fixed_slot_pos = 0; }
    if (active_shared_pos && n_active > 0) { std::fill(active_shared_pos, active_shared_pos + n_active, 0u); }
    if (elastic_buf == nullptr || !sj_kvarn_paged) { return 0; }
    if (fixed_slot_pos) { *fixed_slot_pos = sj_kvarn.sink + sj_kvarn.tail; }
    std::vector<uint8_t> active_owned(sj_kvarn_ref.size(), 0);
    for (int32_t i = 0; active_seqs && i < n_active; ++i) {
        const llama_seq_id seq_id = active_seqs[i];
        if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) { continue; }
        const uint32_t strm = seq_to_stream[(size_t) seq_id];
        if (strm >= sj_kvarn_st.size()) { continue; }
        uint64_t shared = 0;
        for (const int32_t r : sj_kvarn_st[strm].table) {
            if (r < 0 || (size_t) r >= sj_kvarn_ref.size()) { continue; }
            if (sj_kvarn_ref[(size_t) r] == 1) { active_owned[(size_t) r] = 1; }
            else if (sj_kvarn_ref[(size_t) r] > 1) { ++shared; }
        }
        if (active_shared_pos) {
            active_shared_pos[i] = (uint32_t) std::min<uint64_t>(UINT32_MAX, shared * sj_kvarn.group);
        }
    }
    uint64_t unowned = 0;
    for (size_t r = 0; r < sj_kvarn_ref.size(); ++r) {
        if (sj_kvarn_ref[r] > 1 || (sj_kvarn_ref[r] == 1 && !active_owned[r])) { ++unowned; }
    }
    if (!scratch.records.empty()) {
        const uint32_t cap_g = sj_kvarn.group > 0 ? capacity_pos / sj_kvarn.group : 0;
        const uint32_t bound = cap_g > 0 ? cap_g : std::min(elastic_n_groups, sj_kvarn_n_groups);
        for (const int32_t r : scratch.records) {
            if (r >= 0 && (uint32_t) r < bound && (size_t) r < sj_kvarn_ref.size() && sj_kvarn_ref[(size_t) r] == 0) { ++unowned; }
        }
    }
    return (uint32_t) std::min<uint64_t>(UINT32_MAX, unowned * sj_kvarn.group);
}

bool llama_kv_cache::elastic_fit(uint32_t n_cells, bool shrink) {
    if (elastic_buf == nullptr) {
        return true;
    }
    return elastic_fit_groups(elastic_groups_for(n_cells), shrink);
}

void llama_kv_cache::sj_kvarn_free_put(int32_t r) {
    // B3: Keep sj_kvarn_free sorted descending (lowest ID on top for pop_back()) for BOTH elastic_buf AND kv_tier!
    if ((elastic_buf == nullptr && !kv_tier.active()) || !sj_kvarn_paged) {
        sj_kvarn_free.push_back(r);
        return;
    }
    elastic_map_capped = false;
    // descending order, so pop_back() keeps handing out the lowest free record
    sj_kvarn_free.insert(std::lower_bound(sj_kvarn_free.begin(), sj_kvarn_free.end(), r, std::greater<int32_t>()), r);
}

uint32_t llama_kv_cache::elastic_records_hw() const {
    uint32_t hw = sj_kvarn_n_groups;
    while (hw > 0 && sj_kvarn_ref[hw - 1] == 0) {
        --hw;
    }
    return hw;
}

// fork (ELASTICMEM): lowest mapped bound covering this call's records from sj_kvarn_free (reuses mapped holes below hw).
uint32_t llama_kv_cache::elastic_paged_min_groups(uint32_t n_tokens) const {
    const uint32_t hw = elastic_records_hw();
    const uint64_t k_need = (n_tokens + sj_kvarn.group - 1)/sj_kvarn.group + 2ull*n_stream;
    if (k_need == 0 || sj_kvarn_free.empty()) {
        return hw;
    }
    const size_t idx = sj_kvarn_free.size() >= k_need ? sj_kvarn_free.size() - (size_t) k_need : 0;
    return std::max<uint32_t>(hw, (uint32_t) sj_kvarn_free[idx] + 1);
}

uint32_t llama_kv_cache::elastic_paged_want(uint32_t n_tokens) const {
    // the records one call can take: its tokens' groups plus a partial group and a flush step per stream; a larger
    // flush maps more at prepare() / sj_kvarn_alloc_groups (elastic_require_groups)
    const uint64_t need = elastic_paged_min_groups(n_tokens);
    const uint64_t step = std::max<uint32_t>(1, elastic_step);
    uint64_t g = std::max<uint64_t>((need + step - 1)/step*step, elastic_floor_groups);
    if (scratch.user != nullptr) {
        // a lent KV tail points into the mapped pages: none of them go while it is out (and the lent records are off
        // the free list, so mapping more for them would only take memory nobody can use)
        g = std::max<uint64_t>(g, elastic_n_groups);
    }
    return (uint32_t) std::min<uint64_t>(sj_kvarn_n_groups, g);
}

bool llama_kv_cache::elastic_try_map_groups(uint32_t g, size_t need_total) {
    g = std::min(g, sj_kvarn_n_groups);
    if (elastic_buf == nullptr || g <= elastic_n_groups) {
        return true;
    }
    // fork (ELASTICMEM): enforce the keep-line cap before every map; when called from prepare() / require_groups()
    // use elastic_make_room_prepare (capped below PRIO_COMPUTE_ROWS so compute rows never shrink after batch split)
    // and recompute target_g if a give-back returned records to sj_kvarn_free.
    if (elastic_can_map_groups(g) && elastic_fit_groups(g, false)) {
        return true;
    }
    const auto & mr = elastic_make_room_prepare ? elastic_make_room_prepare : elastic_make_room;
    if (mr) {
        const auto needs = elastic_need_per_device(g);
        elastic_cover_devices_keep(needs,
                [this](ggml_backend_dev_t d) { return elastic_keep_line(d); },
                mr, [](size_t need_i) { return need_i; });
        if (need_total > 0 && sj_kvarn_paged && need_total <= sj_kvarn_free.size()) {
            g = std::min(sj_kvarn_n_groups, (uint32_t) sj_kvarn_free[sj_kvarn_free.size() - need_total] + 1);
        }
        if (g <= elastic_n_groups || elastic_fit_groups(g, false)) {
            return true;
        }
    }
    return false;
}

void llama_kv_cache::elastic_require_groups(uint32_t g) {
    const uint32_t g_min = std::min(g, sj_kvarn_n_groups);
    if (elastic_buf == nullptr || g_min <= elastic_n_groups) {
        return;
    }
    const uint64_t step = std::max<uint32_t>(1, elastic_step);
    const uint32_t g_step = (uint32_t) std::min<uint64_t>(sj_kvarn_n_groups, ((uint64_t) g_min + step - 1)/step*step);
    if (elastic_try_map_groups(g_step) || (g_min < g_step && elastic_try_map_groups(g_min))) {
        return;
    }
    elastic_set_map_failed(g_min);
    LLAMA_LOG_ERROR("%s: [ELASTICKV-MU] no VRAM to map %u record groups (%.0f MiB more)\n", __func__, g_min,
            elastic_bytes(g_min - elastic_n_groups)/1048576.0);
    throw std::runtime_error("elastic KV: out of VRAM for the records of the context");
}

bool llama_kv_cache::elastic_fit_groups(uint32_t g, bool shrink) {
    if (elastic_bufs.empty()) {
        return true;
    }
    if (g == elastic_n_groups || (g < elastic_n_groups && !shrink)) {
        return true;
    }
    // fork (ELASTICMEM): cap runtime growth of the paged MU pool at the keep line (reserve + transient peak + 64 MiB)
    if (g > elastic_n_groups && sj_kvarn_paged && !elastic_can_map_groups(g)) {
        LLAMA_LOG_DEBUG("%s: [ELASTICKV-MU] map %u -> %u groups capped by keep line\n", __func__, elastic_n_groups, g);
        return false;
    }
    auto apply_entry = [&](const elastic_buf_entry & entry, uint32_t target_g) -> bool {
        std::vector<size_t> off;
        std::vector<size_t> len;
        const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(entry.buf);
        for (const auto & layer : layers) {
            if (layer.body != nullptr && layer.body->buffer == entry.buf) {
                off.push_back((size_t) ((const uint8_t *) layer.body->data - base));
                len.push_back((size_t) target_g * hparams.n_head_kv(layer.il) * layer.sj_kvarn_rec_bytes);
            }
        }
        // fork (ELASTICMEM): prefer stream-scoped VMM map/unmap (no cudaDeviceSynchronize) when owning backend is bound
        ggml_backend_t be = entry.be;
        if (be == nullptr && elastic_be != nullptr && ggml_backend_get_device(elastic_be) == entry.dev) {
            be = elastic_be;
        }
        using elastic_set_stream_fn = bool (*)(ggml_backend_t, ggml_backend_buffer_t, const size_t *, const size_t *, int);
        auto set_stream = be ? (elastic_set_stream_fn) elastic_proc(entry.buf, "ggml_backend_cuda_elastic_set_ranges_stream") : nullptr;
        auto set        = (elastic_set_fn) elastic_proc(entry.buf, "ggml_backend_cuda_elastic_set_ranges");
        return set_stream ? set_stream(be, entry.buf, off.data(), len.data(), (int) off.size())
                          : (set != nullptr && set(entry.buf, off.data(), len.data(), (int) off.size()));
    };
    const uint32_t prev_g = elastic_n_groups;
    // Atomic across all GPUs: if GPU i fails to map, roll back GPUs 0..i-1 to prev_g cleanly.
    for (size_t i = 0; i < elastic_bufs.size(); ++i) {
        if (!apply_entry(elastic_bufs[i], g)) {
            for (size_t j = 0; j < i; ++j) {
                (void) apply_entry(elastic_bufs[j], prev_g);
            }
            return false;
        }
    }
    LLAMA_LOG_DEBUG("%s: [ELASTICKV] %u -> %u groups/head mapped across %zu GPU(s) (%.0f MiB)\n",
            __func__, elastic_n_groups, g, elastic_bufs.size(), elastic_mapped()/1048576.0);
    elastic_n_groups   = g;
    elastic_map_capped = false;
    return true;
}

static bool elastic_devices_fit(const std::vector<llama_kv_cache::elastic_dev_need> & needs, size_t floor_bytes) {
    for (const auto & dn : needs) {
        const size_t need_i = dn.bytes + (size_t(64) << 20);
        if (llama_vram_ledger::dev_free(dn.dev) < need_i + floor_bytes) {
            return false;
        }
    }
    return true;
}

void llama_kv_cache::elastic_require(uint32_t n_cells) {
    const uint32_t g = elastic_groups_for(n_cells);
    if (elastic_buf == nullptr || g <= elastic_n_groups) {
        return;
    }
    // fork (ELASTICMEM): check and cover shortfall per device holding elastic record pages
    const auto   needs = elastic_need_per_device(g);
    // fork (SMALLFIT): keep the fit line's free VRAM (+ 128 MiB guard) when LLAMA_SMALLFIT=1 or fit_margin_free_mib > 0
    const llama_smallfit_cfg sf = llama_smallfit_get();
    const size_t fit_keep = (!sf.on || sf.elastic_keep) && elastic_fit_keep_mib > 0
            ? (((size_t) elastic_fit_keep_mib + 128u) << 20)
            : 0;
    const size_t keep = std::max(llama_smallfit_elastic_keep(sf), fit_keep);
    const size_t min_keep = elastic_fit_keep_mib > 0 ? ((size_t) elastic_fit_keep_mib << 20) : 0;
    size_t total_need = 0;
    for (const auto & dn : needs) {
        total_need += dn.bytes + (size_t(64) << 20);
    }
    if (elastic_devices_fit(needs, keep) && elastic_fit(n_cells, false)) {
        return;
    }
    if (elastic_make_room) {
        elastic_cover_devices(needs, keep, elastic_make_room, [](size_t) { return size_t(64) << 20; });
        if (elastic_devices_fit(needs, min_keep) && elastic_fit(n_cells, false)) {
            return;
        }
    }
    if (keep > min_keep && elastic_devices_fit(needs, min_keep) && elastic_fit(n_cells, false)) {
        return;
    }
    const size_t soft = elastic_soft_floor(min_keep, min_keep);
    if (soft < min_keep && elastic_devices_fit(needs, soft) && elastic_fit(n_cells, false)) {
        elastic_warn_soft_floor(min_keep, soft);
        return;
    }
    LLAMA_LOG_ERROR("%s: [ELASTICKV] no VRAM to map the KV records of %u cells (%.0f MiB more)\n", __func__, n_cells, total_need/1048576.0);
    throw std::runtime_error("elastic KV: out of VRAM for the records of the context");
}

// ---- context side ----------------------------------------------------------------------------------------------------

#include "llama-context.h"
#include "llama-moe-cache.h"
#include "llama-batch.h"

// fork (ELASTICMEM): device `dev`'s share of a cache-wide metric from moe_cache->memory_breakdown().
static size_t moe_dev_share(const llama_moe_cache * mc, ggml_backend_dev_t dev, size_t total) {
    if (!mc || !dev || total == 0) { return 0; }
    size_t dev_b = 0, all_b = 0;
    for (const auto & [buft, sz] : mc->memory_breakdown()) {
        if (sz == 0 || ggml_backend_buft_is_host(buft)) { continue; }
        ggml_backend_dev_t d = ggml_backend_buft_get_device(buft);
        if (!d || ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
        all_b += sz;
        if (d == dev) { dev_b += sz; }
    }
    if (dev_b == 0 || all_b == 0) { return 0; }
    return dev_b == all_b ? total : (size_t) ((double) total * ((double) dev_b / (double) all_b));
}

static ggml_backend_dev_t elastic_first_gpu_dev(const std::vector<ggml_backend_t> & backends, ggml_backend_t skip) {
    for (ggml_backend_t backend : backends) {
        if (backend == skip) {
            continue; // [TSPLITBS] sampler-only card
        }
        auto dev = ggml_backend_get_device(backend);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            return dev;
        }
    }
    return nullptr;
}

using cuda_mem_usage_fn          = bool   (*)(ggml_backend_t, size_t *, size_t *, size_t *, size_t *);
using cuda_graph_reset_stream_fn = bool   (*)(ggml_backend_t);
using cuda_pool_trim_stream_fn   = size_t (*)(ggml_backend_t, ggml_backend_t);

static void vram_add_cuda_transient(
        llama_vram_ledger & ledger, ggml_backend_t be, ggml_backend_dev_t dev,
        const char * pool_name, const char * graph_name,
        std::function<bool()> can_trim = nullptr,
        std::function<ggml_backend_t()> peer_backend = nullptr,
        std::vector<uint64_t> * ids = nullptr) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto fn    = (cuda_mem_usage_fn)          ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mem_usage");
    auto reset = (cuda_graph_reset_stream_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_reset_stream");
    auto trim  = (cuda_pool_trim_stream_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_trim_stream");
    if (fn == nullptr) {
        return;
    }
    auto add = [&](llama_vram_entry e) {
        const uint64_t id = ledger.add_entry(std::move(e));
        if (ids != nullptr && id != 0) { ids->push_back(id); }
    };
    // fork (ELASTICMEM, DESIGN 7.11): stream-scoped TRANSIENT trim callbacks (never device-wide sync; skip if the
    // backend does not expose stream-scoped reset/trim). Priority > PRIO_LOAN_MAX so non-evicting passes skip them;
    // graph resets (55) run strictly before pool trim (56), which trims the shared pool after both graphs are empty.
    if (graph_name != nullptr) {
        using cuda_graph_mem_enable_fn = void (*)(ggml_backend_t);
        if (auto enable = (cuda_graph_mem_enable_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_mem_enable")) {
            enable(be);
        }
        std::function<size_t(size_t)> gb;
        if (reset) {
            gb = [be, dev, reset, can_trim](size_t) -> size_t {
                if (can_trim && !can_trim()) { return 0; }
                ggml_backend_synchronize(be);
                const size_t f0 = llama_vram_ledger::dev_free(dev);
                if (!reset(be)) { return 0; }
                const size_t f1 = llama_vram_ledger::dev_free(dev);
                return f1 > f0 ? f1 - f0 : 0;
            };
        }
        add({ graph_name, dev, LLAMA_VRAM_TRANSIENT, LLAMA_VRAM_PRIO_TRANSIENT_GRAPH,
            [be, fn]() -> size_t { size_t c = 0; fn(be, nullptr, nullptr, &c, nullptr); return c; },
            [be, fn]() -> size_t { size_t p = 0; fn(be, nullptr, nullptr, nullptr, &p); return p; }, std::move(gb) });
    }
    if (pool_name != nullptr) {
        std::function<size_t(size_t)> gb;
        if (trim) {
            gb = [be, trim, can_trim, peer_backend](size_t) -> size_t {
                if (can_trim && !can_trim()) { return 0; }
                ggml_backend_t peer_be = peer_backend ? peer_backend() : nullptr;
                ggml_backend_synchronize(be);
                if (peer_be != nullptr) { ggml_backend_synchronize(peer_be); }
                return trim(be, peer_be);
            };
        }
        add({ pool_name, dev, LLAMA_VRAM_TRANSIENT, LLAMA_VRAM_PRIO_TRANSIENT_POOL,
            [be, fn]() -> size_t { size_t c = 0; fn(be, &c, nullptr, nullptr, nullptr); return c; },
            [be, fn]() -> size_t { size_t p = 0; fn(be, nullptr, &p, nullptr, nullptr); return p; }, std::move(gb) });
    }
}

// fork (ELASTICMEM): register per-device KV owners, borrowers (in today's give-back order), and CUDA transient trackers.
void llama_context::vram_ledger_init() {
    vram_ledger = std::make_unique<llama_vram_ledger>();

    const char * sp_env = getenv("LLAMA_SHARED_POOL");
    const bool shared_pool = sp_env == nullptr || sp_env[0] != '0';
    auto can_trim = [this]() -> bool {
        return !mtp_pipe.pending && (compute_peer == nullptr || !compute_peer->mtp_pipe.pending);
    };

    std::vector<ggml_backend_dev_t> seen_devs;
    for (ggml_backend_t be : backend_ptrs) {
        if (be == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
        ggml_backend_dev_t dev = ggml_backend_get_device(be);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
        vram_ledger->add_device(dev);
        std::function<ggml_backend_t()> peer_be_fn;
        if (shared_pool) {
            peer_be_fn = [this, dev]() -> ggml_backend_t {
                if (compute_peer == nullptr) { return nullptr; }
                for (ggml_backend_t pb : compute_peer->backend_ptrs) {
                    if (pb != compute_peer->backend_tsplit_sampler && ggml_backend_get_device(pb) == dev) {
                        return pb;
                    }
                }
                return nullptr;
            };
        }
        vram_add_cuda_transient(*vram_ledger, be, dev, "cuda_pool", "cuda_graph", can_trim, std::move(peer_be_fn));

        if (std::find(seen_devs.begin(), seen_devs.end(), dev) != seen_devs.end()) { continue; }
        seen_devs.push_back(dev);

        const size_t boot_compute_bytes = sched ? ggml_backend_sched_get_buffer_size(sched.get(), be) : 0;
        vram_ledger->add_entry({ "compute_rows", dev, LLAMA_VRAM_BORROWER, LLAMA_VRAM_PRIO_COMPUTE_ROWS,
            [this, be]() -> size_t { return sched ? ggml_backend_sched_get_buffer_size(sched.get(), be) : 0; },
            [this, be, boot_compute_bytes]() -> size_t {
                const size_t cur = sched ? ggml_backend_sched_get_buffer_size(sched.get(), be) : 0;
                return (!dynamic_ubatch || elastic_boot_rows == 0 || sched_reserve_tokens <= elastic_boot_rows)
                        ? cur : std::min(cur, boot_compute_bytes);
            },
            [this, dev, be](size_t need) -> size_t {
                const size_t buf0  = sched ? ggml_backend_sched_get_buffer_size(sched.get(), be) : 0;
                if (buf0 == 0 || !dynamic_ubatch || elastic_boot_rows == 0 || sched_reserve_tokens <= elastic_boot_rows) { return 0; }
                const size_t free0 = llama_vram_ledger::dev_free(dev);
                if (!elastic_kv_shrink_compute(need + (size_t(64) << 20), dev)) { return 0; }
                const size_t free1 = llama_vram_ledger::dev_free(dev);
                const size_t buf1  = sched ? ggml_backend_sched_get_buffer_size(sched.get(), be) : 0;
                return std::max(free1 > free0 ? free1 - free0 : size_t(0), buf0 > buf1 ? buf0 - buf1 : size_t(0));
            },
        });
    }

    if (memory) {
        for (ggml_backend_dev_t dev : seen_devs) {
            auto fixed_kv = [this, dev]() -> size_t {
                if (!memory) { return 0; }
                size_t total = 0;
                for (const auto & [buft, sz] : memory->memory_breakdown()) {
                    if (!ggml_backend_buft_is_host(buft) && ggml_backend_buft_get_device(buft) == dev) { total += sz; }
                }
                if (elastic_kv && elastic_kv->elastic_on()) {
                    const size_t res = elastic_kv->elastic_reserved_dev(dev);
                    total = total > res ? total - res : 0;
                }
                if (elastic_idx_kv && elastic_idx_kv->elastic_idx_on()) {
                    const size_t res = elastic_idx_kv->elastic_idx_reserved_dev(dev);
                    total = total > res ? total - res : 0;
                }
                return total;
            };
            vram_ledger->add_entry({ "kv_fixed", dev, LLAMA_VRAM_KV_OWNER, 0, fixed_kv, fixed_kv, nullptr });
        }
    }

    if (elastic_kv && elastic_kv->elastic_on()) {
        for (ggml_backend_t be : backend_ptrs) {
            if (be != backend_tsplit_sampler) {
                elastic_kv->elastic_bind_backend(be);
            }
        }
        for (ggml_backend_dev_t edev : elastic_kv->elastic_devices()) {
            vram_ledger->add_entry({ "kv_elastic", edev, LLAMA_VRAM_KV_OWNER, 0,
                [this, edev]() -> size_t { return elastic_kv ? elastic_kv->elastic_mapped_dev(edev)     : 0; },
                [this, edev]() -> size_t { return elastic_kv ? elastic_kv->elastic_live_bytes_dev(edev) : 0; }, nullptr });
        }
    }
    if (elastic_idx_kv && elastic_idx_kv->elastic_idx_on()) {
        for (ggml_backend_t be : backend_ptrs) {
            if (be != backend_tsplit_sampler) {
                elastic_idx_kv->elastic_bind_backend(be);
            }
        }
        for (ggml_backend_dev_t idev : elastic_idx_kv->elastic_idx_devices()) {
            vram_ledger->add_entry({ "kv_idx_elastic", idev, LLAMA_VRAM_KV_OWNER, 0,
                [this, idev]() -> size_t { return elastic_idx_kv ? elastic_idx_kv->elastic_idx_mapped_dev(idev)     : 0; },
                [this, idev]() -> size_t { return elastic_idx_kv ? elastic_idx_kv->elastic_idx_live_bytes_dev(idev) : 0; }, nullptr });
        }
    }

    if (moe_cache) {
        // fork (ELASTICMEM): register MoE cache borrowers on every GPU holding cache memory; each entry reports that
        // device's bytes from memory_breakdown(), while give_back acts on the whole cache (per-device shrink is a later turn).
        std::vector<ggml_backend_dev_t> moe_devs;
        for (const auto & [buft, sz] : moe_cache->memory_breakdown()) {
            if (sz == 0 || ggml_backend_buft_is_host(buft)) { continue; }
            ggml_backend_dev_t d = ggml_backend_buft_get_device(buft);
            if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                    std::find(moe_devs.begin(), moe_devs.end(), d) == moe_devs.end()) {
                moe_devs.push_back(d);
            }
        }
        if (moe_devs.empty()) {
            if (ggml_backend_dev_t d = elastic_first_gpu_dev(backend_ptrs, backend_tsplit_sampler)) { moe_devs.push_back(d); }
        }
        auto zero = []() -> size_t { return 0; };
        for (ggml_backend_dev_t moe_dev : moe_devs) {
            vram_ledger->add_entry({ "ploan", moe_dev, LLAMA_VRAM_BORROWER, LLAMA_VRAM_PRIO_PLOAN,
                [this, moe_dev]() -> size_t { return moe_cache && moe_cache->partial() ? moe_dev_share(moe_cache.get(), moe_dev, moe_cache->kept_bytes()) : 0; }, zero,
                [this](size_t) -> size_t {
                    if (!moe_cache || !moe_cache->partial()) { return 0; }
                    const size_t kept = moe_cache->kept_bytes();
                    ink_ploan_give_back("KV records need them");
                    return kept;
                } });
            vram_ledger->add_entry({ "kvtail", moe_dev, LLAMA_VRAM_BORROWER, LLAMA_VRAM_PRIO_KVTAIL,
                [this, moe_dev]() -> size_t { return moe_cache && !moe_cache->suspended() ? moe_dev_share(moe_cache.get(), moe_dev, moe_cache->kvtail_droppable()) : 0; }, zero,
                [this](size_t need) -> size_t { return elastic_kv_give_back_kvtail(need); } });
            vram_ledger->add_entry({ "cache_loan", moe_dev, LLAMA_VRAM_BORROWER, LLAMA_VRAM_PRIO_CACHELOAN,
                [this, moe_dev]() -> size_t {
                    if (!moe_cache || !ink_loan || moe_cache->suspended()) { return 0; }
                    const size_t sz = moe_cache->size(), above = sz > ink_loan_boot ? sz - ink_loan_boot : 0;
                    const size_t tail = moe_cache->kvtail_droppable();
                    return moe_dev_share(moe_cache.get(), moe_dev, above > tail ? above - tail : 0);
                }, zero,
                [this, moe_dev](size_t need) -> size_t { return elastic_kv_give_back_cache_loan(need, moe_dev); } });
            vram_ledger->add_entry({ "moe_evict", moe_dev, LLAMA_VRAM_BORROWER, LLAMA_VRAM_PRIO_MOE_EVICT,
                [this, moe_dev]() -> size_t {
                    if (!moe_cache || moe_cache->suspended() || !ink_loan || !ink_stream) { return 0; }
                    return moe_dev_share(moe_cache.get(), moe_dev, std::min(moe_cache->size(), ink_loan_boot));
                }, zero,
                [this, moe_dev](size_t need) -> size_t {
                    if (!moe_cache || moe_cache->suspended() || !ink_loan || !ink_stream) { return 0; }
                    const size_t free0 = llama_vram_ledger::dev_free(moe_dev), size0 = moe_cache->size();
                    elastic_kv_evict(need > SIZE_MAX - free0 ? SIZE_MAX : free0 + need, moe_dev);
                    const size_t free1 = llama_vram_ledger::dev_free(moe_dev);
                    const size_t size1 = moe_cache->suspended() ? 0 : moe_cache->size();
                    return std::max(size0 > size1 ? size0 - size1 : size_t(0), free1 > free0 ? free1 - free0 : size_t(0));
                } });
        }
    }

    vram_ledger->log_summary("boot", GGML_LOG_LEVEL_INFO);
}

void llama_context::vram_ledger_attach_peer(llama_context * target) {
    if (target == nullptr || !target->vram_ledger) { return; }
    if (dloan_kv != nullptr) {
        if (ggml_backend_dev_t ddev = dloan_kv->dwin_device()) {
            auto floor_fn = [this]() -> size_t {
                return dloan_kv ? (size_t) dloan_kv->dwin_cells_floor() * dloan_kv->swa_cell_bytes() : 0;
            };
            vram_peer_entries.push_back(target->vram_ledger->add_entry({
                "draft_kv_floor", ddev, LLAMA_VRAM_KV_OWNER, 0, floor_fn, floor_fn, nullptr }));
            vram_peer_entries.push_back(target->vram_ledger->add_entry({
                "dloan", ddev, LLAMA_VRAM_BORROWER, LLAMA_VRAM_PRIO_DLOAN,
                [this]() -> size_t { return dloan_kv ? (size_t) dloan_kv->get_size() * dloan_kv->swa_cell_bytes() : 0; },
                floor_fn,
                [this](size_t need) -> size_t {
                    return dloan_kv ? dloan_give_back(need + (size_t(64) << 20), "KV records need the memory") : 0;
                } }));
        }
    }
    const char * sp_env = getenv("LLAMA_SHARED_POOL");
    const bool shared_pool = sp_env == nullptr || sp_env[0] != '0';
    auto can_trim = [this, target]() -> bool {
        return !mtp_pipe.pending && !target->mtp_pipe.pending;
    };
    for (ggml_backend_t be : backend_ptrs) {
        if (be == backend_tsplit_sampler) { continue; }
        ggml_backend_dev_t dev = ggml_backend_get_device(be);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
        vram_add_cuda_transient(*target->vram_ledger, be, dev,
                shared_pool ? nullptr : "draft_cuda_pool", "draft_cuda_graph",
                can_trim, nullptr, &vram_peer_entries);
    }
}

void llama_context::vram_ledger_detach_peer() {
    if (compute_peer != nullptr && compute_peer->vram_ledger) {
        for (uint64_t id : vram_peer_entries) {
            compute_peer->vram_ledger->remove_entry(id);
        }
    }
    vram_peer_entries.clear();
}

// the prompt compute buffer grown past its boot rows on VRAM the KV lent (dynamic ub ladder) gives it back: halve the rows
// down to the boot reserve until `bytes` additional bytes are free. False if the rows are at the boot reserve already.
bool llama_context::elastic_kv_shrink_compute(size_t bytes, ggml_backend_dev_t dev) {
    if (!dynamic_ubatch || elastic_boot_rows == 0 || sched_reserve_tokens <= elastic_boot_rows) {
        return false;
    }
    if (dev == nullptr) {
        dev = elastic_kv ? elastic_kv->elastic_device() : elastic_first_gpu_dev(backend_ptrs, backend_tsplit_sampler);
    }
    const int64_t  t0   = ggml_time_us();
    const uint32_t rows0 = sched_reserve_tokens;
    const size_t   want_free = llama_vram_ledger::dev_free(dev) + bytes;
    synchronize();
    for (ggml_backend_t backend : backend_ptrs) {
        auto bdev = ggml_backend_get_device(backend);
        if (!bdev || ggml_backend_dev_type(bdev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        using trim_fn  = size_t (*)(ggml_backend_t);
        using reset_fn = bool (*)(ggml_backend_t);
        auto reg   = ggml_backend_dev_backend_reg(bdev);
        auto trim  = (trim_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_trim");
        auto reset = (reset_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_reset");
        if (reset && !reset(backend)) {
            return false;
        }
        if (trim) {
            trim(backend);
        }
    }
    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_prev_active = nullptr;
    while (sched_reserve_tokens > elastic_boot_rows && llama_vram_ledger::dev_free(dev) < want_free) {
        const uint32_t rows = std::max(elastic_boot_rows, sched_reserve_tokens/2);
        sched_reserve_tokens = rows;
        dynamic_ubatch_rows  = rows;
        sched_need_reserve   = true;
        sched_reserve(false);
    }
    // the ladder grows again only once the KV has stopped needing the room (its next check)
    dynamic_ubatch_pp_check_us = ggml_time_us() + 2000000;
    LLAMA_LOG_WARN("%s: [ELASTICKV] prompt compute buffer %u -> %u rows for %.0f MiB of KV records (%.1f ms)\n", __func__,
            rows0, sched_reserve_tokens, bytes/1048576.0, (ggml_time_us() - t0)/1000.0);
    return true;
}

// fork (ELASTICON / ELASTICMEM): thin wrapper over the per-device VRAM ledger (give-backs plus MoE eviction;
// DESIGN 7.11 TRANSIENT trim enabled only for the paged MU elastic pool).
bool llama_context::elastic_kv_make_room(ggml_backend_dev_t dev, size_t bytes) {
    if (!vram_ledger) {
        return false;
    }
    if (dev == nullptr) {
        dev = elastic_kv ? elastic_kv->elastic_device()
                         : elastic_first_gpu_dev(backend_ptrs, backend_tsplit_sampler);
    }
    const bool paged_mu = elastic_kv != nullptr && elastic_kv->elastic_paged();
    return vram_ledger->make_room(dev, bytes, "elastic_kv", LLAMA_VRAM_PRIO_ALL, paged_mu);
}

// fork (ELASTICMEM): prepare()-safe give-back chain capped strictly below PRIO_COMPUTE_ROWS so compute rows
// never shrink after turn_ubatch and sched_reserve() have already split the batch.
bool llama_context::elastic_kv_make_room_prepare(ggml_backend_dev_t dev, size_t bytes) {
    if (!vram_ledger) {
        return false;
    }
    if (dev == nullptr) {
        dev = elastic_kv ? elastic_kv->elastic_device()
                         : elastic_first_gpu_dev(backend_ptrs, backend_tsplit_sampler);
    }
    return vram_ledger->make_room(dev, bytes, "elastic_kv_prepare", LLAMA_VRAM_PRIO_COMPUTE_ROWS - 1, false);
}

bool llama_context::elastic_kv_evict(size_t want_free, ggml_backend_dev_t dev) {
    // only with the cache loan and the prompt streamer: their refill sizes the cache again (each prompt, and every 64 decode
    // calls while it is suspended); without them an evicted cache would stay small or off for the rest of the process
    if (!moe_cache || moe_cache->suspended() || !ink_loan || !ink_stream) {
        return false;
    }
    if (dev == nullptr) {
        dev = elastic_kv ? elastic_kv->elastic_device() : elastic_first_gpu_dev(backend_ptrs, backend_tsplit_sampler);
    }
    const int64_t t0   = ggml_time_us();
    const size_t free0 = llama_vram_ledger::dev_free(dev);
    if (free0 >= want_free) {
        return true;
    }
    synchronize(); // no graph in flight reads a bank that goes
    for (ggml_backend_t backend : backend_ptrs) {
        auto bdev = ggml_backend_get_device(backend);
        if (!bdev || ggml_backend_dev_type(bdev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        using trim_fn  = size_t (*)(ggml_backend_t);
        using reset_fn = bool (*)(ggml_backend_t);
        auto reg   = ggml_backend_dev_backend_reg(bdev);
        auto trim  = (trim_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_trim");
        auto reset = (reset_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_reset");
        if (reset && !reset(backend)) {
            return false; // a graph still holds the banks: nothing is freed (as elastic_kv_shrink_compute)
        }
        if (trim) {
            trim(backend);
        }
    }
    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_prev_active = nullptr;
    const size_t size0 = moe_cache->size();
    const size_t slack = size_t(32) << 20; // page rounding of the pools
    const size_t free1 = llama_vram_ledger::dev_free(dev); // after the pool trim
    if (free1 >= want_free) {
        return true; // the pool trim was enough: the cache stays
    }
    // + the KV margin (LLAMA_ELASTIC_KV_MARGIN_MIB, default 128): the map and the CUDA pool regrowth after the trim need room
    // past the bare shortfall, or a hog that keeps growing ends in a pool OOM abort instead of a smaller cache
    const size_t evict_margin = llama_vram_ledger::keep_margin_bytes();
    const size_t short_b = free1 < want_free ? want_free - free1 + evict_margin : 0;
    moe_cache->suspend();
    // the smallest cut that covers the shortfall; resize() refuses a size under the cache's floor (one expert set per bank):
    // then the cache stays suspended (no banks). A resume that does not allocate is retried at half the size, 3 times.
    bool ok = false;
    if (short_b > 0 && size0 > short_b + slack) {
        size_t target = size0 - short_b - slack;
        for (int i = 0; i < 4 && !ok; ++i) {
            ok = moe_cache->resize(target) && moe_cache->size() <= size0 - short_b && moe_cache->resume();
            if (!ok && !moe_cache->suspended()) {
                moe_cache->suspend();
            }
            target /= 2;
        }
    }
    if (!ok && !moe_cache->suspended()) {
        moe_cache->suspend();
    }
    ink_loan_grown     = false;
    ink_loan_regrown   = false;
    // no ink_swa_set(false) here: under LLAMA_INK_SWA_GROW=1 that grows the window cache back to its boot cells, i.e. takes
    // VRAM while the KV is short; the window stays at its decode size until the next refill decides
    sched_need_reserve = true;
    const size_t free2 = llama_vram_ledger::dev_free(dev);
    LLAMA_LOG_WARN("%s: [ELASTICKV] EVICT: MoE cache %.0f -> %.0f MiB%s (boot size %.0f MiB) for %.0f MiB the KV records lack; free %.0f -> %.0f MiB (%.1f ms)\n",
            __func__, size0/1048576.0, ok ? moe_cache->size()/1048576.0 : 0.0, ok ? "" : " (suspended: decode experts on the host until a refill fits)",
            ink_loan_boot/1048576.0, short_b/1048576.0, free0/1048576.0, free2/1048576.0, (ggml_time_us() - t0)/1000.0);
    return free2 >= want_free;
}

void llama_context::kv_moe_lend_init_boot() {
    kv_moe_lender.reset();
    if (!llama_kv_moe_lend_enabled() || !moe_cache || moe_cache->suspended()) {
        return;
    }
    const size_t body_res = (elastic_kv && elastic_kv->elastic_on()) ? elastic_kv->elastic_reserved() : 0;
    const size_t body_map = (elastic_kv && elastic_kv->elastic_on()) ? elastic_kv->elastic_mapped()   : 0;
    const size_t body_unm = body_res > body_map ? (body_res - body_map) : 0;

    const size_t idx_res  = (elastic_idx_kv && elastic_idx_kv->elastic_idx_on()) ? elastic_idx_kv->elastic_idx_reserved() : 0;
    const size_t idx_map  = (elastic_idx_kv && elastic_idx_kv->elastic_idx_on()) ? elastic_idx_kv->elastic_idx_mapped()   : 0;
    const size_t idx_unm  = idx_res > idx_map ? (idx_res - idx_map) : 0;

    const size_t kv_unmapped_boot = body_unm + idx_unm;
    if (kv_unmapped_boot == 0) {
        return;
    }
    if (!moe_cache->kvtail_supported()) {
        LLAMA_LOG_INFO("%s: [KV-MOE-LEND] disabled: MoE cache VMM tail unavailable (non-VMM or multi-GPU); "
                "%.1f MiB of KV tail remains elastic without MoE slot lending\n",
                __func__, kv_unmapped_boot / 1048576.0);
        return;
    }
    const size_t moe_sz      = moe_cache->size();
    const size_t floor_bytes = llama_kv_moe_lend_compute_floor_bytes(moe_sz, kv_unmapped_boot, 0);
    if (!moe_cache->kvtail_arm(floor_bytes)) {
        LLAMA_LOG_INFO("%s: [KV-MOE-LEND] inactive: MoE cache %.1f MiB already at minimum slot floor (%.1f MiB unmapped KV tail)\n",
                __func__, moe_sz / 1048576.0, kv_unmapped_boot / 1048576.0);
        return;
    }
    kv_moe_lender.init(
            kv_unmapped_boot,
            moe_sz,
            floor_bytes,
            moe_cache->kvtail_live_slots(),
            moe_cache->kvtail_total_slots(),
            moe_cache->kvtail_floor_slots(),
            llama_kv_moe_lend_hyst_steps(),
            llama_kv_moe_lend_cooldown());
    LLAMA_LOG_WARN("%s: [KV-MOE-LEND] active: lent %.1f MiB of unmapped KV tail (body %.1f + idx %.1f MiB) -> "
            "MoE cache %.1f MiB (%d/%d live/total slots, floor %.1f MiB / %d slots, droppable %.1f MiB, "
            "hyst=%u steps, cooldown=%u; LLAMA_KV_MOE_LEND=0 off)\n",
            __func__,
            kv_unmapped_boot / 1048576.0,
            body_unm / 1048576.0,
            idx_unm / 1048576.0,
            moe_sz / 1048576.0,
            kv_moe_lender.boot_live_slots,
            kv_moe_lender.boot_total_slots,
            floor_bytes / 1048576.0,
            kv_moe_lender.boot_floor_slots,
            moe_cache->kvtail_droppable() / 1048576.0,
            kv_moe_lender.hyst_steps,
            kv_moe_lender.cooldown_calls);
}

void llama_context::kv_moe_lend_rearm(const char * why) {
    if (!kv_moe_lender.active || !moe_cache || moe_cache->suspended()) {
        return;
    }
    if (moe_cache->kvtail_armed()) {
        return;
    }
    const size_t body_res = (elastic_kv && elastic_kv->elastic_on()) ? elastic_kv->elastic_reserved() : 0;
    const size_t body_map = (elastic_kv && elastic_kv->elastic_on()) ? elastic_kv->elastic_mapped()   : 0;
    const size_t body_unm = body_res > body_map ? (body_res - body_map) : 0;

    const size_t idx_res  = (elastic_idx_kv && elastic_idx_kv->elastic_idx_on()) ? elastic_idx_kv->elastic_idx_reserved() : 0;
    const size_t idx_map  = (elastic_idx_kv && elastic_idx_kv->elastic_idx_on()) ? elastic_idx_kv->elastic_idx_mapped()   : 0;
    const size_t idx_unm  = idx_res > idx_map ? (idx_res - idx_map) : 0;

    const size_t rem_unmapped = body_unm + idx_unm;
    const size_t cur_sz       = moe_cache->size();
    size_t floor_bytes        = cur_sz;
    if (!llama_kv_moe_lend_rearm_floor(cur_sz, rem_unmapped, floor_bytes) || !moe_cache->kvtail_arm(floor_bytes)) {
        kv_moe_lender.active = false;
        LLAMA_LOG_INFO("%s: [KV-MOE-LEND] disarmed (%s): MoE cache %.1f MiB at floor (remaining unmapped KV %.1f MiB)\n",
                __func__, why ? why : "-", cur_sz / 1048576.0, rem_unmapped / 1048576.0);
        return;
    }
    kv_moe_lender.boot_moe_bytes   = cur_sz;
    kv_moe_lender.boot_floor_bytes = floor_bytes;
    kv_moe_lender.boot_live_slots  = moe_cache->kvtail_live_slots();
    kv_moe_lender.boot_total_slots = moe_cache->kvtail_total_slots();
    kv_moe_lender.boot_floor_slots = moe_cache->kvtail_floor_slots();
    LLAMA_LOG_WARN("%s: [KV-MOE-LEND] re-armed (%s): MoE cache %.1f MiB (%d/%d live/total slots, floor %.1f MiB / %d slots, "
            "droppable %.1f MiB for remaining %.1f MiB unmapped KV tail)\n",
            __func__, why ? why : "-", cur_sz / 1048576.0,
            kv_moe_lender.boot_live_slots, kv_moe_lender.boot_total_slots,
            floor_bytes / 1048576.0, kv_moe_lender.boot_floor_slots,
            moe_cache->kvtail_droppable() / 1048576.0, rem_unmapped / 1048576.0);
}

void llama_context::kv_moe_lend_try_return(ggml_backend_dev_t dev, bool full_reset, const char * why) {
    if (!kv_moe_lender.active || !moe_cache || moe_cache->suspended() || moe_cache->kvtail_retired() == 0) {
        return;
    }
    if (!kv_moe_lender.can_return_to_moe(full_reset)) {
        return;
    }
    if (dev == nullptr) {
        dev = elastic_kv ? elastic_kv->elastic_device()
                         : (elastic_idx_kv ? elastic_idx_kv->elastic_idx_device()
                                           : elastic_first_gpu_dev(backend_ptrs, backend_tsplit_sampler));
    }
    const size_t fit_keep = cparams.fit_margin_free_mib > 0 ? (((size_t) cparams.fit_margin_free_mib + 128u) << 20) : 0;
    const size_t keep     = std::max(llama_vram_ledger::keep_margin_bytes() + (size_t(64) << 20), fit_keep);
    const size_t free     = llama_vram_ledger::dev_free(dev);
    if (free <= keep) {
        return;
    }
    const size_t size0 = moe_cache->size();
    const size_t got   = moe_cache->kvtail_grow(free - keep);
    if (got > 0) {
        kv_moe_lender.note_return(got);
        LLAMA_LOG_WARN("%s: [KV-MOE-LEND] return (%s): +%.1f MiB -> MoE cache %.1f -> %.1f MiB (%d/%d live slots, "
                "retired=%.1f MiB, total_returned=%.1f MiB across %llu event(s))\n",
                __func__, why ? why : "-",
                got / 1048576.0, size0 / 1048576.0, moe_cache->size() / 1048576.0,
                moe_cache->kvtail_live_slots(), moe_cache->kvtail_total_slots(),
                moe_cache->kvtail_retired() / 1048576.0,
                kv_moe_lender.bytes_returned / 1048576.0,
                (unsigned long long) kv_moe_lender.n_returns);
    }
}

size_t llama_context::elastic_kv_give_back_kvtail(size_t bytes) {
    // fork (ING-S1, LLAMA_MOE_KVTAIL=1 / LLAMA_KV_MOE_LEND=1; llama-moe-kvtail.h): the cache's tail slots go first,
    // slot by slot: their experts fall back to the host copies and their pages are unmapped BEFORE the KV maps its own.
    // No bank rebuild, no upload of the experts that stay, the graphs stay.
    if (!moe_cache || moe_cache->suspended() || moe_cache->kvtail_droppable() == 0) {
        return 0;
    }
    const int64_t t0    = ggml_time_us();
    const size_t  size0 = moe_cache->size();
    synchronize(); // no graph in flight reads a slot that goes
    bool needs_graph_reset = false;
    const size_t got = moe_cache->kvtail_drop(bytes + (size_t(8) << 20), &needs_graph_reset);
    if (needs_graph_reset) {
        // Live slots dropped below max_batch * n_expert_used: invalidate cached CUDA graphs and graph plans
        // so subsequent batches rebuild against the reduced n_live capacity.
        const char * shared_experts = getenv("GGML_MOE_CACHE_MTP_SHARED");
        if (shared_experts && strcmp(shared_experts, "1") == 0 && compute_peer &&
                cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
            compute_peer->synchronize();
            (void) compute_peer->b1_cache_graph_reset();
            if (compute_peer->sched) {
                ggml_backend_sched_reset(compute_peer->sched.get());
                compute_peer->sched_need_reserve = true;
            }
        }
        for (ggml_backend_t backend : backend_ptrs) {
            auto bdev = ggml_backend_get_device(backend);
            if (!bdev || ggml_backend_dev_type(bdev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            using reset_fn = bool (*)(ggml_backend_t);
            auto reg   = ggml_backend_dev_backend_reg(bdev);
            auto reset = (reset_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_reset");
            if (reset) {
                (void) reset(backend);
            }
        }
        for (auto & res : gf_res_prev) {
            res.reset();
        }
        gf_res_prev_active = nullptr;
        sched_need_reserve = true;
    }
    ink_loan_grown = ink_loan && moe_cache->size() > ink_loan_boot;
    if (!ink_loan_grown) {
        ink_loan_regrown = false; // fork (ING-S1c rev5): a REGROW loan given back to the floor here is not regrown any more
    }
    if (got > 0 && kv_moe_lender.active) {
        const size_t kv_map_now = (elastic_kv && elastic_kv->elastic_on() ? elastic_kv->elastic_mapped() : 0) +
                                  (elastic_idx_kv && elastic_idx_kv->elastic_idx_on() ? elastic_idx_kv->elastic_idx_mapped() : 0);
        kv_moe_lender.note_reclaim(got, kv_map_now, kv_moe_lender.high_water_tokens);
        LLAMA_LOG_WARN("%s: [KV-MOE-LEND] reclaim: MoE cache %.1f -> %.1f MiB (-%.1f MiB for %.1f MiB KV ask, "
                "%d/%d live slots, droppable=%.1f MiB, hw=%u tok, %.1f ms)\n",
                __func__, size0 / 1048576.0, moe_cache->size() / 1048576.0, got / 1048576.0, bytes / 1048576.0,
                moe_cache->kvtail_live_slots(), moe_cache->kvtail_total_slots(),
                moe_cache->kvtail_droppable() / 1048576.0,
                kv_moe_lender.high_water_tokens,
                (ggml_time_us() - t0) / 1000.0);
    } else {
        LLAMA_LOG_WARN("%s: [KVTAIL] MoE cache %.0f -> %.0f MiB: %.0f MiB of tail slots for %.0f MiB of KV records (%.1f ms)\n", __func__,
                size0/1048576.0, moe_cache->size()/1048576.0, got/1048576.0, bytes/1048576.0, (ggml_time_us() - t0)/1000.0);
    }
    return got;
}

size_t llama_context::elastic_kv_give_back_cache_loan(size_t bytes, ggml_backend_dev_t dev) {
    if (!moe_cache || !ink_loan || moe_cache->suspended() || moe_cache->size() <= ink_loan_boot) {
        return 0;
    }
    const int64_t t0    = ggml_time_us();
    const size_t  free0 = llama_vram_ledger::dev_free(dev);
    synchronize();
    for (ggml_backend_t backend : backend_ptrs) {
        auto bdev = ggml_backend_get_device(backend);
        if (!bdev || ggml_backend_dev_type(bdev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        using trim_fn  = size_t (*)(ggml_backend_t);
        using reset_fn = bool (*)(ggml_backend_t);
        auto reg   = ggml_backend_dev_backend_reg(bdev);
        auto trim  = (trim_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_trim");
        auto reset = (reset_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_reset");
        if (reset && reset(backend) && trim) {
            trim(backend);
        }
    }
    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_prev_active = nullptr;
    const size_t size0  = moe_cache->size();
    const size_t slack  = size_t(32) << 20; // page rounding of the pools
    const size_t target = size0 > bytes + slack + ink_loan_boot ? size0 - bytes - slack : ink_loan_boot;
    moe_cache->suspend();
    moe_cache->resize(target);
    bool ok = moe_cache->resume();
    if (!ok && moe_cache->size() > ink_loan_boot) {
        moe_cache->suspend();
        moe_cache->resize(ink_loan_boot);
        ok = moe_cache->resume();
    }
    ink_loan_grown   = moe_cache->size() > ink_loan_boot;
    ink_loan_regrown = false;
    sched_need_reserve = true;
    LLAMA_LOG_WARN("%s: [ELASTICKV] MoE cache %.0f -> %.0f MiB for %.0f MiB of KV records (%.1f ms)%s\n", __func__,
            size0/1048576.0, moe_cache->size()/1048576.0, bytes/1048576.0, (ggml_time_us() - t0)/1000.0, ok ? "" : ", refill failed");
    const size_t size1  = moe_cache->suspended() ? 0 : moe_cache->size();
    const size_t free1  = llama_vram_ledger::dev_free(dev);
    const size_t d_size = size0 > size1 ? size0 - size1 : 0;
    const size_t d_free = free1 > free0 ? free1 - free0 : 0;
    return std::max(d_size, d_free);
}

// fork (ELASTICMEM): thin wrapper over the per-device VRAM ledger (give-backs only, no MoE eviction or TRANSIENT trim).
bool llama_context::elastic_kv_make_room_loan(ggml_backend_dev_t dev, size_t bytes) {
    if (!vram_ledger) {
        return false;
    }
    if (dev == nullptr) {
        dev = elastic_kv ? elastic_kv->elastic_device()
                         : elastic_first_gpu_dev(backend_ptrs, backend_tsplit_sampler);
    }
    return vram_ledger->make_room(dev, bytes, "elastic_kv_loan", LLAMA_VRAM_PRIO_LOAN_MAX, false);
}

bool llama_context::elastic_kv_prepare(const llama_batch_ext & batch) {
    llama_kv_cache * kv     = elastic_kv;
    llama_kv_cache * idx_kv = elastic_idx_kv;
    const bool body_on = kv != nullptr && kv->elastic_on();
    const bool idx_on  = idx_kv != nullptr && idx_kv->elastic_idx_on();
    if (!body_on && !idx_on) {
        return true;
    }
    ggml_backend_dev_t dev = body_on ? kv->elastic_device() : idx_kv->elastic_idx_device();
    // Compute physical KV cell depth per stream for this batch (used for single-stream SJ-KVaRN VMM sizing
    // and lender telemetry so 2D/3D M-RoPE multi-image/video sessions never lag behind 1D temporal pos[0]).
    auto compute_cache_cells_end = [&](const llama_kv_cache * c) -> uint32_t {
        if (c == nullptr) {
            return 0u;
        }
        const uint32_t ns = c->get_n_stream();
        if (ns == 0) {
            return 0u;
        }
        std::vector<uint32_t> used_cells(ns, 0);
        std::vector<uint32_t> batch_cells(ns, 0);
        for (uint32_t s = 0; s < ns; ++s) {
            used_cells[s] = c->elastic_stream_used_cells(s);
        }
        if (ns == 1) {
            batch_cells[0] = (uint32_t) std::min<size_t>(UINT32_MAX, batch.tokens.size());
        } else {
            std::vector<uint8_t> seen(ns, 0);
            for (const auto & token : batch.tokens) {
                for (const llama_seq_id sid : token.seq_ids) {
                    if (sid >= 0) {
                        const uint32_t strm = c->get_stream(sid);
                        if (strm < ns && !seen[strm]) {
                            seen[strm] = 1;
                            batch_cells[strm] += 1u;
                        }
                    }
                }
                for (const llama_seq_id sid : token.seq_ids) {
                    if (sid >= 0) {
                        const uint32_t strm = c->get_stream(sid);
                        if (strm < ns) {
                            seen[strm] = 0;
                        }
                    }
                }
            }
        }
        return llama_kv_moe_lend_body_cells_end(used_cells, batch_cells);
    };
    const uint32_t body_cells_end = body_on ? compute_cache_cells_end(kv)     : 0u;
    const uint32_t idx_cells_end  = idx_on  ? compute_cache_cells_end(idx_kv) : 0u;
    llama_pos p_end_all = 0;
    for (llama_seq_id s = 0; s < (llama_seq_id) n_seq_max(); ++s) {
        p_end_all = std::max(p_end_all, memory->seq_pos_max(s) + 1);
    }
    for (const auto & token : batch.tokens) {
        p_end_all = std::max(p_end_all, token.pos[0] + 1);
    }
    const uint32_t active_tokens_hw = std::max({
        (uint32_t) std::max<llama_pos>(0, p_end_all),
        body_cells_end,
        idx_cells_end,
    });
    const size_t total_kv_mapped0 = (body_on ? kv->elastic_mapped() : 0) + (idx_on ? idx_kv->elastic_idx_mapped() : 0);
    kv_moe_lender.tick_call(active_tokens_hw, total_kv_mapped0);

    // Helper: build desired indexer KV cell counts per stream for this batch, reusing
    // elastic_idx_compute_want() so pending deferred seq_cp() source streams and nk_kv_pad_step()
    // rounding are always preserved identically to elastic_idx_sync().
    auto compute_idx_want = [&](bool & full_reset_out, std::vector<uint8_t> * in_batch_out = nullptr) -> std::vector<uint32_t> {
        full_reset_out = true;
        if (in_batch_out != nullptr) {
            in_batch_out->clear();
        }
        if (!idx_on) {
            return {};
        }
        const uint32_t ns = idx_kv->get_n_stream();
        std::vector<uint32_t> extra_raw(ns, 0);
        if (in_batch_out != nullptr) {
            in_batch_out->assign(ns, 0);
        }
        if (ns == 1) {
            const uint64_t end0 = (uint64_t) idx_kv->elastic_idx_used_max_p1(0) + (uint64_t) batch.tokens.size();
            extra_raw[0] = (uint32_t) std::min<uint64_t>(UINT32_MAX, end0);
            if (in_batch_out != nullptr && ns > 0) {
                (*in_batch_out)[0] = 1;
            }
        } else {
            for (uint32_t s = 0; s < ns; ++s) {
                extra_raw[s] = idx_kv->elastic_idx_used_max_p1(s);
            }
            std::vector<uint8_t> seen(ns, 0);
            for (const auto & token : batch.tokens) {
                for (const llama_seq_id sid : token.seq_ids) {
                    if (sid >= 0) {
                        const uint32_t strm = idx_kv->get_stream(sid);
                        if (strm < ns && !seen[strm]) {
                            seen[strm] = 1;
                            if (extra_raw[strm] < UINT32_MAX) {
                                extra_raw[strm] += 1u;
                            }
                            if (in_batch_out != nullptr) {
                                (*in_batch_out)[strm] = 1;
                            }
                        }
                    }
                }
                for (const llama_seq_id sid : token.seq_ids) {
                    if (sid >= 0) {
                        const uint32_t strm = idx_kv->get_stream(sid);
                        if (strm < ns) {
                            seen[strm] = 0;
                        }
                    }
                }
            }
        }
        return idx_kv->elastic_idx_compute_want(nullptr, &extra_raw, &full_reset_out);
    };

    // Helper: grow/shrink elastic contiguous/indexer KV with strict evict-before-map ordering across 1..N GPUs.
    auto sync_idx_kv = [&](bool allow_shrink, bool body_reset) -> bool {
        if (!idx_on) {
            return true;
        }
        bool idx_reset = false;
        std::vector<uint8_t> in_batch;
        const std::vector<uint32_t> idx_want = compute_idx_want(idx_reset, allow_shrink ? &in_batch : nullptr);
        const auto idx_needs = idx_kv->elastic_idx_need_per_device(idx_want);
        if (!idx_needs.empty()) {
            const size_t fit_floor  = cparams.fit_margin_free_mib > 0 ? ((size_t) cparams.fit_margin_free_mib << 20) : 0;
            const size_t min_keep   = std::max(llama_vram_ledger::keep_margin_bytes(), fit_floor);
            const size_t cushion    = size_t(64) << 20;
            for (const auto & dn : idx_needs) {
                const size_t req   = dn.bytes + cushion;
                const size_t free0 = llama_vram_ledger::dev_free(dn.dev);
                if (free0 < min_keep + req) {
                    elastic_kv_make_room_loan(dn.dev, (min_keep + req) - free0);
                }
            }
            auto fits_cap = [&]() {
                return elastic_idx_all_devs_fit_cap(idx_needs, fit_floor, min_keep, cushion);
            };
            bool ok = fits_cap() && idx_kv->elastic_idx_fit_cells(idx_want, false);
            if (!ok) {
                for (const auto & dn : idx_needs) {
                    const size_t req = dn.bytes + cushion;
                    const size_t f1  = llama_vram_ledger::dev_free(dn.dev);
                    const size_t ask = (f1 < min_keep + req) ? (min_keep + req - f1) : req;
                    elastic_kv_make_room(dn.dev, ask);
                }
                ok = fits_cap() && idx_kv->elastic_idx_fit_cells(idx_want, false);
            }
            if (!ok) {
                ok = elastic_idx_below_floor_multi(idx_needs, fit_floor, min_keep, cushion,
                        [&]() { return idx_kv->elastic_idx_fit_cells(idx_want, false); });
            }
            if (!ok) {
                size_t total_need = 0;
                for (const auto & dn : idx_needs) { total_need += dn.bytes; }
                LLAMA_LOG_ERROR("%s: [ELASTICKV-IDX] no VRAM to map indexer KV cells (%.1f MiB more)\n",
                        __func__, total_need / 1048576.0);
                return false;
            }
            LLAMA_LOG_INFO("%s: [ELASTICKV-IDX] indexer KV mapped: %.1f/%.1f MiB\n",
                    __func__, idx_kv->elastic_idx_mapped() / 1048576.0, idx_kv->elastic_idx_reserved() / 1048576.0);
            return true;
        }
        if (allow_shrink) {
            std::vector<uint32_t> shrink_want = idx_want;
            llama_kv_moe_lend_align_shared_batch_want(shrink_want, in_batch, idx_reset || body_reset);
            const auto & cur = idx_kv->elastic_idx_mapped_vec();
            std::vector<uint32_t> shrink_target;
            if (llama_kv_moe_lend_plan_stream_shrink(
                    kv_moe_lender, cur, shrink_want,
                    idx_kv->elastic_idx_step_cells(),
                    idx_kv->elastic_idx_boot_cells_count(),
                    idx_reset || body_reset,
                    shrink_target)) {
                const size_t before = idx_kv->elastic_idx_mapped();
                if (idx_kv->elastic_idx_fit_cells(shrink_target, true)) {
                    const size_t after = idx_kv->elastic_idx_mapped();
                    if (before > after) {
                        LLAMA_LOG_INFO("%s: [ELASTICKV-IDX] indexer KV shrunk: %.1f -> %.1f MiB (freed %.1f MiB)\n",
                                __func__, before / 1048576.0, after / 1048576.0, (before - after) / 1048576.0);
                    }
                    kv_moe_lend_try_return(idx_kv->elastic_idx_device(), idx_reset || body_reset, "idx-shrink");
                }
            }
        }
        return true;
    };

    if (!body_on) {
        if (!sync_idx_kv(/*allow_shrink=*/true, /*body_reset=*/false)) {
            return false;
        }
        bool idx_reset = false;
        (void) compute_idx_want(idx_reset);
        kv_moe_lend_try_return(dev, idx_reset, "idx-idle");
        return true;
    }
    // fork (ELASTICMEM): test-only hook (default off, read once): LLAMA_VRAM_TEST_ASK=first|second, LLAMA_VRAM_TEST_EVERY=N
    static const int vram_test_mode = [] {
        const char * e = getenv("LLAMA_VRAM_TEST_ASK");
        return (e && strcmp(e, "first") == 0) ? 1 : (e && strcmp(e, "second") == 0) ? 2 : 0;
    }();
    static const uint64_t vram_test_every = [] {
        const char * e = getenv("LLAMA_VRAM_TEST_EVERY");
        return (uint64_t) std::max(1l, e && e[0] ? strtol(e, nullptr, 10) : 64l);
    }();
    if (vram_test_mode != 0 && vram_ledger && dev != nullptr && ++vram_test_calls % vram_test_every == 0) {
        const auto cands = vram_ledger->reclaimable_borrowers(dev, LLAMA_VRAM_PRIO_LOAN_MAX);
        size_t ask = 0;
        std::string plan;
        if (vram_test_mode == 1 && !cands.empty() && cands[0].reclaimable > (size_t(96) << 20)) {
            ask = cands[0].reclaimable - (size_t(32) << 20);
            plan = cands[0].name;
        } else if (vram_test_mode == 2 && cands.size() >= 2 && cands[1].reclaimable >= (size_t(128) << 20)) {
            ask = cands[0].reclaimable + (size_t(64) << 20);
            plan = cands[0].name + "," + cands[1].name;
        }
        if (ask > 0) {
            LLAMA_LOG_WARN("%s: [VRAM] TEST ask=%s %.1f MiB plan=%s\n",
                    __func__, vram_test_mode == 1 ? "first" : "second", ask / 1048576.0, plan.c_str());
            vram_ledger->make_room(dev, ask, "test", LLAMA_VRAM_PRIO_LOAN_MAX);
        }
    }
    if (kv->elastic_paged()) {
        // fork (ELASTICMEM): shared record pool of several slots. Run the full give-back chain here before
        // turn_ubatch is fixed; when already capped, decide and ask only for min_g (the batch's real need)
        // and skip the chain when min_g <= have so borrowers are not drained for a rounded look-ahead.
        kv->elastic_reset_call_failed();
        const uint32_t n_tok = (uint32_t) batch.tokens.size();
        uint32_t want = kv->elastic_paged_want(n_tok);
        const uint32_t have = kv->elastic_groups();
        if (want > have) {
            const bool was_capped = kv->elastic_is_map_capped();
            const uint32_t min_g0 = std::min(want, kv->elastic_paged_min_groups(n_tok));
            uint32_t target = was_capped ? min_g0 : want;
            bool run_chain = false;
            std::vector<llama_kv_cache::elastic_dev_need> needs;
            if (!was_capped) {
                needs = kv->elastic_need_per_device(target);
                run_chain = true;
            } else if (min_g0 > have) {
                needs = kv->elastic_need_per_device(target);
                run_chain = kv->elastic_can_map_groups(target) ||
                        (dynamic_ubatch && elastic_boot_rows > 0 && sched_reserve_tokens > elastic_boot_rows);
                if (!run_chain && vram_ledger) {
                    for (const auto & dn : needs) {
                        if (!vram_ledger->reclaimable_borrowers(dn.dev, LLAMA_VRAM_PRIO_ALL).empty()) {
                            run_chain = true;
                            break;
                        }
                    }
                }
            }
            auto keep_fn = [this, kv](ggml_backend_dev_t d) {
                const size_t kl = kv->elastic_keep_line(d);
                if (!kv_moe_lender.active) {
                    return kl;
                }
                const size_t fit_k   = cparams.fit_margin_free_mib > 0 ? (((size_t) cparams.fit_margin_free_mib + 128u) << 20) : 0;
                const size_t floor_k = std::max(llama_vram_ledger::keep_margin_bytes() + (size_t(64) << 20), fit_k);
                return std::max(kl, floor_k);
            };
            auto fold_idx_need = [&](std::vector<llama_kv_cache::elastic_dev_need> & dev_needs) {
                if (!idx_on) {
                    return;
                }
                bool idx_r = false;
                for (const auto & idn : idx_kv->elastic_idx_need_per_device(compute_idx_want(idx_r))) {
                    auto it = std::find_if(dev_needs.begin(), dev_needs.end(),
                            [idev = idn.dev](const llama_kv_cache::elastic_dev_need & x) { return x.dev == idev; });
                    if (it != dev_needs.end()) {
                        it->bytes += idn.bytes;
                    } else if (idn.dev != nullptr) {
                        dev_needs.push_back(idn);
                    }
                }
            };
            auto refresh_target = [&]() -> uint32_t {
                want = kv->elastic_paged_want(n_tok);
                return was_capped ? std::min(want, kv->elastic_paged_min_groups(n_tok)) : want;
            };
            bool mapped = false;
            if (run_chain) {
                fold_idx_need(needs);
                // fork (ELASTICMEM): per-device margin request against keep line (no-evict give-backs, no TRANSIENT trim)
                elastic_cover_devices_keep(needs, keep_fn,
                        [this](ggml_backend_dev_t d, size_t b) { elastic_kv_make_room_loan(d, b); },
                        [](size_t) { return size_t(0); });
                target = refresh_target();
                if (target <= kv->elastic_groups()) {
                    if (want > kv->elastic_groups()) { kv->elastic_set_map_failed(want); }
                    return sync_idx_kv(/*allow_shrink=*/false, /*body_reset=*/false);
                }
                mapped = kv->elastic_fit_groups(target, false);
                if (!mapped) {
                    // shortfall only (full chain + 7.11 TRANSIENT trim), recompute target, and retry
                    needs = kv->elastic_need_per_device(target);
                    fold_idx_need(needs);
                    elastic_cover_devices_keep(needs, keep_fn,
                            [this](ggml_backend_dev_t d, size_t b) { elastic_kv_make_room(d, b); },
                            [](size_t need_i) { return need_i; });
                    target = refresh_target();
                    if (target <= kv->elastic_groups()) {
                        if (want > kv->elastic_groups()) { kv->elastic_set_map_failed(want); }
                        return sync_idx_kv(/*allow_shrink=*/false, /*body_reset=*/false);
                    }
                    mapped = kv->elastic_fit_groups(target, false);
                }
            }
            if (!mapped) {
                const uint32_t min_g = std::min(want, kv->elastic_paged_min_groups(n_tok));
                const uint32_t cur_g = kv->elastic_groups();
                if (!was_capped && min_g > cur_g && min_g < want && kv->elastic_fit_groups(min_g, false)) {
                    // mapped min_g but want failed: stay capped for want so dloan_tick does not grow into the remaining sliver
                    kv->elastic_set_map_failed(want);
                    LLAMA_LOG_INFO("%s: [ELASTICKV-MU] KV records mapped: %u -> %u groups/head (%.0f MiB, capped below %u)\n",
                            __func__, have, kv->elastic_groups(), kv->elastic_mapped()/1048576.0, want);
                    return sync_idx_kv(/*allow_shrink=*/false, /*body_reset=*/false);
                }
                kv->elastic_set_map_failed(min_g > cur_g ? min_g : want);
                return sync_idx_kv(/*allow_shrink=*/false, /*body_reset=*/false);
            }
            if (target < want) {
                // fork (ELASTICMEM): mapped min_g while capped; stay capped below want so dloan_tick stays paused
                kv->elastic_set_map_failed(want);
                LLAMA_LOG_INFO("%s: [ELASTICKV-MU] KV records mapped: %u -> %u groups/head (%.0f MiB, capped below %u)\n",
                        __func__, have, kv->elastic_groups(), kv->elastic_mapped()/1048576.0, want);
                return sync_idx_kv(/*allow_shrink=*/false, /*body_reset=*/false);
            }
            LLAMA_LOG_INFO("%s: [ELASTICKV-MU] KV records mapped: %u -> %u groups/head (%.0f MiB)\n", __func__, have,
                    kv->elastic_groups(), kv->elastic_mapped()/1048576.0);
        } else if (have > want && kv_moe_lender.should_shrink(
                have, want, kv->elastic_step_groups(), kv->elastic_boot_groups_count(),
                want <= kv->elastic_boot_groups_count())) {
            const bool is_reset = want <= kv->elastic_boot_groups_count();
            const size_t before = kv->elastic_mapped();
            if (kv->elastic_fit_groups(want, true)) {
                LLAMA_LOG_INFO("%s: [ELASTICKV-MU] KV records: %u -> %u groups/head mapped (%.0f -> %.0f MiB, the rest is lent)\n",
                        __func__, have, want, before/1048576.0, kv->elastic_mapped()/1048576.0);
                kv_moe_lend_try_return(dev, is_reset, "mu-shrink");
            }
        }
        // Paged multi-user pools keep an 80% boot floor, so want <= elastic_boot_groups_count()
        // is normal steady-state decode rather than a full context clear; let idx_reset govern resets.
        if (!sync_idx_kv(/*allow_shrink=*/true, /*body_reset=*/false)) {
            return false;
        }
        kv_moe_lend_try_return(dev, want <= kv->elastic_boot_groups_count(), "mu-post");
        return true;
    }
    // physical KV cells this call can reach across streams (not 1D temporal pos[0], which lags on 2D/3D M-RoPE)
    const uint32_t n_cells = body_cells_end;
    const uint32_t want    = kv->elastic_groups_for(n_cells);
    const uint32_t have    = kv->elastic_groups();
    if (want > have) {
        // fork (ING-S1c rev3, LLAMA_MOE_KVTAIL_TEST_FLOOR=1, default off, gate emulation only): every armed tail slot is
        // given back at the first KV step, as a KV that took the whole loan would; the cache is then at its floor with the
        // tail armed (the state LLAMA_MOE_KVTAIL_REGROW and the PLOAN keep path start from). The slots' VRAM stays free.
        // rev4: once per refill: a loan taken again by REGROW (ink_loan_regrown, reset by the refill) is not dropped again,
        // so its slots stay for the decode that reads them and its own give-back path runs.
        static const bool test_floor = [] { const char * e = getenv("LLAMA_MOE_KVTAIL_TEST_FLOOR"); return e && atoi(e) == 1; }();
        if (test_floor && moe_cache && ink_loan_grown && !ink_loan_regrown && !moe_cache->suspended() && moe_cache->kvtail_droppable() > 0) {
            const size_t size0 = moe_cache->size();
            synchronize(); // no graph in flight reads a slot that goes
            moe_cache->kvtail_drop(moe_cache->kvtail_droppable());
            ink_loan_grown = moe_cache->size() > ink_loan_boot;
            LLAMA_LOG_WARN("%s: [KVTAIL] TEST-FLOOR: MoE cache %.0f -> %.0f MiB, tail given back to the floor (emulation, LLAMA_MOE_KVTAIL_TEST_FLOOR=1)\n",
                    __func__, size0/1048576.0, moe_cache->size()/1048576.0);
        }
        // fork (SMALLFIT / ELASTICMEM): per-device margin keep (LLAMA_SMALLFIT=1 or fit_margin_free_mib > 0 keeps line + 128 MiB guard)
        const llama_smallfit_cfg sf = llama_smallfit_get();
        const size_t fit_floor = cparams.fit_margin_free_mib > 0 ? ((size_t) cparams.fit_margin_free_mib << 20) : 0;
        const size_t fit_keep = (!sf.on || sf.elastic_keep) && cparams.fit_margin_free_mib > 0
                ? (((size_t) cparams.fit_margin_free_mib + 128u) << 20)
                : 0;
        const size_t min_keep = std::max(llama_vram_ledger::keep_margin_bytes(), fit_floor);
        const size_t margin = std::max(min_keep,
                std::max(llama_smallfit_elastic_keep(sf), fit_keep));
        auto needs_with_idx = [&](uint32_t cur_want) {
            auto out = kv->elastic_need_per_device(cur_want);
            if (idx_on) {
                bool idx_r = false;
                for (const auto & idn : idx_kv->elastic_idx_need_per_device(compute_idx_want(idx_r))) {
                    auto it = std::find_if(out.begin(), out.end(),
                            [idev = idn.dev](const llama_kv_cache::elastic_dev_need & x) { return x.dev == idev; });
                    if (it != out.end()) {
                        it->bytes += idn.bytes;
                    } else if (idn.dev != nullptr) {
                        out.push_back(idn);
                    }
                }
            }
            return out;
        };
        auto needs = needs_with_idx(want);
        // the margin: give-backs only (ELASTICON: no eviction below the boot size for it)
        elastic_cover_devices(needs, margin,
                [this](ggml_backend_dev_t d, size_t b) { elastic_kv_make_room_loan(d, b); },
                [](size_t) { return size_t(0); });
        // Enforce fit_margin_free_mib before mapping so VMM expansion never overruns headed VRAM caps.
        bool mapped = elastic_devices_fit(needs_with_idx(want), min_keep) && kv->elastic_fit(n_cells, false);
        if (!mapped) {
            elastic_cover_devices(needs, min_keep,
                    [this](ggml_backend_dev_t d, size_t b) { elastic_kv_make_room(d, b); },
                    [](size_t) { return size_t(64) << 20; });
            mapped = elastic_devices_fit(needs_with_idx(want), min_keep) && kv->elastic_fit(n_cells, false);
        }
        if (!mapped) {
            // nothing else can give room: the margin of --fit-target is not worth a failed request
            const size_t soft = elastic_soft_floor(fit_floor, min_keep);
            if (soft < min_keep && elastic_devices_fit(needs_with_idx(want), soft) && kv->elastic_fit(n_cells, false)) {
                elastic_warn_soft_floor(fit_floor, soft);
                mapped = true;
            }
        }
        if (!mapped) {
            LLAMA_LOG_ERROR("%s: [ELASTICKV] no VRAM to map the KV records for %u cells\n", __func__, n_cells);
            return false;
        }
        LLAMA_LOG_INFO("%s: [ELASTICKV] KV records mapped for %u cells: %.0f MiB\n", __func__, n_cells, kv->elastic_mapped()/1048576.0);
        if (!sync_idx_kv(/*allow_shrink=*/false, /*body_reset=*/false)) {
            return false;
        }
    } else if (have > want) {
        const bool is_reset = want <= kv->elastic_boot_groups_count();
        const bool do_shrink = kv_moe_lender.should_shrink(
                have, want, kv->elastic_step_groups(), kv->elastic_boot_groups_count(), is_reset);
        if (do_shrink) {
            // a whole step or more past the need (the context was cut): lend the pages back to the MoE cache
            const size_t before = kv->elastic_mapped();
            if (kv->elastic_fit(n_cells, true)) {
                LLAMA_LOG_WARN("%s: [ELASTICKV] KV records for %u cells: %.0f -> %.0f MiB mapped (the rest goes to the MoE cache)\n",
                        __func__, n_cells, before/1048576.0, kv->elastic_mapped()/1048576.0);
            }
        }
        if (!sync_idx_kv(/*allow_shrink=*/do_shrink, /*body_reset=*/is_reset)) {
            return false;
        }
        if (do_shrink && kv_moe_lender.active) {
            kv_moe_lend_try_return(dev, is_reset, is_reset ? "kv-reset" : "kv-shrink");
        } else if (do_shrink) {
            // Legacy LLAMA_MOE_KVTAIL=1 / LLAMA_MOE_KVTAIL_REGROW=1 path (when kv_moe_lender is off)
            static const bool regrow = [] { const char * e = getenv("LLAMA_MOE_KVTAIL_REGROW"); return e && atoi(e) == 1; }();
            if (moe_cache && (ink_loan_grown || (regrow && ink_loan)) && !moe_cache->suspended() && moe_cache->kvtail_retired() > 0) {
                const size_t keep  = llama_vram_ledger::keep_margin_bytes() + (size_t(64) << 20);
                const size_t free  = llama_vram_ledger::dev_free(dev);
                const size_t size0 = moe_cache->size();
                const size_t got   = free > keep ? moe_cache->kvtail_grow(free - keep) : 0;
                if (got > 0) {
                    LLAMA_LOG_WARN("%s: [KVTAIL] MoE cache %.0f -> %.0f MiB: tail slots mapped again, empty (%.0f MiB free before)\n", __func__,
                            size0/1048576.0, moe_cache->size()/1048576.0, free/1048576.0);
                    if (regrow && !ink_loan_grown && moe_cache->size() > ink_loan_boot) {
                        ink_loan_grown   = true;
                        ink_loan_regrown = true; // a prompt past the crossover gives it back by retiring, not by a shrink
                        LLAMA_LOG_WARN("%s: [KVTAIL] REGROW: take-again from the floor, the cache holds the loan again\n", __func__);
                    }
                }
            }
        }
    } else {
        // Steady depth (have == want): still sync indexer KV and allow deferred post-clear/post-cooldown returns.
        const bool is_reset = want <= kv->elastic_boot_groups_count();
        if (!sync_idx_kv(/*allow_shrink=*/true, /*body_reset=*/is_reset)) {
            return false;
        }
        kv_moe_lend_try_return(dev, is_reset, "steady");
    }
    return true;
}
