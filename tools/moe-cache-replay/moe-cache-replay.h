#pragma once

// fork (EXPTRACE-REPLAY): offline replay of recorded MoE routing traces (LLAMA_MOE_CACHE_TRACE, formats MCT1 and MCT2) through the
// expert-cache policy the server runs (moe_cache_lru in src/llama-moe-cache-lru.h: ClassLRU, ARC, the PFPRIOR class floor
// and, when the build has it, the soft-decay multiplier; NEXTPF with the real predictor of src/llama-moe-prefetch.h).
//
// What is the server's own code here: every admission/eviction/hit decision (moe_cache_lru::plan, victim_keep, class_of,
// set_arc, the prior fields), the prior line parser (llama_moe_cache_parse_prior) and the NEXTPF predictor. What is a copy of
// the driver in src/llama-moe-cache.cpp (marked "mirrors" below, keep them in step): the slot count from a MiB budget
// (impl ctor: alloc_size / budget split), the lookup gate (get_slot_map: max_batch, slots), the CPU-share carry (copy()),
// the ranking step of prior_load(), prefetch_next() and the stats split (ubatch <= 8 rows vs larger).
//
// Not modelled: multi-device water-filling of an explicit size (one device or tensor split only), bucket-split (B2) prior
// mapping, looped layers (canon != il), round/staged admission, KVTAIL give-backs, the RAM/NVMe tiers, ONEGRAPH tail slots
// other than as a slot reservation (--tail-slots).
//
// Routing: a trace holds the experts the router picked. The decode router bias (LLAMA_MOE_CACHE_PRIOR_BONUS, and protect-top)
// changes those picks, so it is replayed only from a score trace (LLAMA_MOE_CACHE_TRACE_SCORES, recorded with the bias off):
// per <= 8-row lookup the router's selection scores; the replay adds the server's bonus (llama_moe_cache_prior_fill_bonus) for
// the experts resident at the start of the decode step and takes the top k again. First order only: the model's later tokens
// and routes would change with the bias, the recorded ones do not. The replay checks that the top k of the recorded scores is
// the recorded ids (a recorder that read stale scores would fail that check).

#include "llama-moe-cache.h"
#include "llama-moe-cache-lru.h"
#include "llama-moe-cache-policy.h"
#include "llama-moe-prefetch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct mct_group {
    uint32_t device   = 0;
    uint32_t n_expert = 0;
    std::vector<int32_t>  layers;
    std::vector<uint32_t> layer_n_expert; // one per entry of layers, <= n_expert (the group's largest)
    double   split     = 0.0;
    double   split_sum = 0.0;
    uint64_t host_bytes     = 0;
    uint64_t dev_host_bytes = 0;
    uint64_t alignment      = 0;
    std::vector<uint64_t> nb2;      // bytes of one expert of each tensor
    uint64_t expert_bytes   = 0;    // sum of nb2: bytes uploaded per missed expert
};

// experts of layer il in group g (the group's largest count for a layer not listed)
static inline uint32_t mct_layer_experts(const mct_group & g, int32_t il) {
    for (size_t i = 0; i < g.layers.size() && i < g.layer_n_expert.size(); ++i) {
        if (g.layers[i] == il) {
            return g.layer_n_expert[i];
        }
    }
    return g.n_expert;
}

// slots that hold every expert of every listed layer
static inline int64_t mct_max_slots(const mct_group & g) {
    int64_t n = 0;
    for (int32_t il : g.layers) {
        n += mct_layer_experts(g, il);
    }
    return n;
}

struct mct_record {
    int32_t  il;
    int32_t  n_used;
    uint32_t n_ids;
    size_t   off;   // into mct_trace::ids
};

struct mct_trace {
    uint32_t n_layer       = 0;
    uint32_t n_expert_used = 0;
    std::vector<mct_group>  groups;
    std::vector<mct_record> recs;
    std::vector<int32_t>    ids;
    std::vector<size_t>     file_start; // first record of each file read with mct_read(append = true)
    // score trace (MCS1), aligned with recs; empty when none was read
    std::vector<int64_t> score_off;  // [recs] offset into scores, -1: no scores for this record
    std::vector<int32_t> score_n;    // [recs] scores per row
    std::vector<float>   scores;
};

// Reads one MCT1 file (see write_trace_header() in src/llama-moe-cache.cpp). append: the records are added after those of
// a trace read before, whose header must match (several runs of the same model and cache groups replay as one session).
static bool mct_read(const std::string & path, mct_trace & tr, std::string & err, bool append = false) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    bool ok = true;
    auto take = [&](void * dst, size_t n) {
        if (!ok || data.size() - pos < n) {
            ok = false;
            return;
        }
        memcpy(dst, data.data() + pos, n);
        pos += n;
    };
    auto u32 = [&]() { uint32_t v = 0; take(&v, 4); return v; };
    auto u64 = [&]() { uint64_t v = 0; take(&v, 8); return v; };
    auto f64 = [&]() { double   v = 0; take(&v, 8); return v; };
    const bool mixed = data.size() >= 4 && memcmp(data.data(), "MCT2", 4) == 0;
    if (data.size() < 4 || (!mixed && memcmp(data.data(), "MCT1", 4) != 0)) {
        err = path + ": not an MCT1/MCT2 MoE cache trace";
        return false;
    }
    pos = 4;
    mct_trace h;
    h.n_layer       = u32();
    h.n_expert_used = u32();
    const uint32_t n_group = u32();
    if (!ok || h.n_layer == 0 || h.n_layer > 65536 || h.n_expert_used == 0 || n_group > h.n_layer) {
        err = path + ": bad header";
        return false;
    }
    for (uint32_t ig = 0; ig < n_group && ok; ++ig) {
        mct_group g;
        g.device   = u32();
        g.n_expert = u32();
        const uint32_t n_layers = u32();
        if (!ok || g.n_expert == 0 || g.n_expert > (1u << 20) || n_layers == 0 || n_layers > h.n_layer) {
            err = path + ": bad group header";
            return false;
        }
        for (uint32_t i = 0; i < n_layers; ++i) {
            const uint32_t il = u32();
            if (il >= h.n_layer) {
                err = path + ": group layer out of range";
                return false;
            }
            g.layers.push_back((int32_t) il);
        }
        for (uint32_t i = 0; i < n_layers; ++i) {
            const uint32_t ne = mixed ? u32() : g.n_expert;
            if (ne == 0 || ne > g.n_expert) {
                err = path + ": bad layer expert count";
                return false;
            }
            g.layer_n_expert.push_back(ne);
        }
        g.split          = f64();
        g.split_sum      = f64();
        g.host_bytes     = u64();
        g.dev_host_bytes = u64();
        g.alignment      = u64();
        const uint32_t n_tensors = u32();
        if (!ok || n_tensors == 0 || n_tensors > 64) {
            err = path + ": bad tensor count";
            return false;
        }
        for (uint32_t i = 0; i < n_tensors; ++i) {
            g.nb2.push_back(u64());
            g.expert_bytes += g.nb2.back();
        }
        h.groups.push_back(std::move(g));
    }
    if (!ok) {
        err = path + ": truncated header";
        return false;
    }
    if (append && !tr.groups.empty()) {
        bool same = tr.n_layer == h.n_layer && tr.n_expert_used == h.n_expert_used && tr.groups.size() == h.groups.size();
        for (size_t ig = 0; same && ig < h.groups.size(); ++ig) {
            same = tr.groups[ig].n_expert == h.groups[ig].n_expert && tr.groups[ig].layers == h.groups[ig].layers &&
                   tr.groups[ig].layer_n_expert == h.groups[ig].layer_n_expert &&
                   tr.groups[ig].nb2 == h.groups[ig].nb2;
        }
        if (!same) {
            err = path + ": header differs from the first trace (another model or cache layout)";
            return false;
        }
    } else {
        tr = std::move(h);
    }
    tr.file_start.push_back(tr.recs.size());
    // the expert count of each layer's group (the largest group's for a layer in none): every id must be below it
    uint32_t max_expert = 0;
    std::vector<uint32_t> layer_expert(tr.n_layer, 0);
    for (const mct_group & g : tr.groups) {
        max_expert = std::max(max_expert, g.n_expert);
        for (int32_t il : g.layers) {
            if (il >= 0 && (uint32_t) il < tr.n_layer) {
                layer_expert[il] = mct_layer_experts(g, il);
            }
        }
    }
    while (pos < data.size()) {
        int32_t rec[3];
        if (data.size() - pos < sizeof(rec)) {
            err = path + ": truncated record (the trace is cut; the run may still be writing it)";
            return false;
        }
        memcpy(rec, data.data() + pos, sizeof(rec));
        pos += sizeof(rec);
        if (rec[0] < 0 || (uint32_t) rec[0] >= tr.n_layer || rec[1] <= 0 || rec[2] < 0 || rec[2] % rec[1] != 0 ||
                (size_t) rec[2] * 4 > data.size() - pos) {
            err = path + ": bad or truncated record";
            return false;
        }
        mct_record r = { rec[0], rec[1], (uint32_t) rec[2], tr.ids.size() };
        tr.ids.resize(tr.ids.size() + rec[2]);
        memcpy(tr.ids.data() + r.off, data.data() + pos, (size_t) rec[2] * 4);
        pos += (size_t) rec[2] * 4;
        const uint32_t ne = layer_expert[rec[0]] > 0 ? layer_expert[rec[0]] : max_expert;
        for (uint32_t i = 0; i < r.n_ids; ++i) {
            const int32_t e = tr.ids[r.off + i];
            if (e < 0 || (uint32_t) e >= ne) {
                err = path + ": record " + std::to_string(tr.recs.size() - tr.file_start.back()) + " has expert id " +
                      std::to_string(e) + " outside 0.." + std::to_string(ne) + " (masked or corrupt routes are not supported)";
                return false;
            }
        }
        tr.recs.push_back(r);
    }
    return true;
}

// Reads the MCS1 score file of trace file number `file` (in mct_read order): one record per trace record of that file
// (written by write_trace_scores() in src/llama-moe-cache.cpp): i32 layer, rows, scores per row (0 = none), then the f32 scores.
static bool mct_read_scores(const std::string & path, mct_trace & tr, size_t file, std::string & err) {
    if (file >= tr.file_start.size()) {
        err = "score file " + path + " has no trace file";
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    uint32_t n_layer = 0;
    if (data.size() < 8 || memcmp(data.data(), "MCS1", 4) != 0) {
        err = path + ": not an MCS1 score trace";
        return false;
    }
    memcpy(&n_layer, data.data() + 4, 4);
    if (n_layer != tr.n_layer) {
        err = path + ": layer count differs from the trace";
        return false;
    }
    if (tr.score_off.size() != tr.recs.size()) {
        tr.score_off.resize(tr.recs.size(), -1);
        tr.score_n.resize(tr.recs.size(), 0);
    }
    const size_t r0 = tr.file_start[file];
    const size_t r1 = file + 1 < tr.file_start.size() ? tr.file_start[file + 1] : tr.recs.size();
    size_t pos = 8, ir = r0;
    while (pos < data.size()) {
        int32_t rec[3];
        if (data.size() - pos < sizeof(rec)) {
            err = path + ": truncated record";
            return false;
        }
        memcpy(rec, data.data() + pos, sizeof(rec));
        pos += sizeof(rec);
        if (ir >= r1) {
            err = path + ": more score records than trace records";
            return false;
        }
        const mct_record & r = tr.recs[ir];
        if (rec[0] != r.il || rec[1] != (int32_t) (r.n_ids / r.n_used) || rec[2] < 0 || rec[2] > (1 << 20)) {
            err = path + ": record " + std::to_string(ir - r0) + " does not match the trace (layer/rows)";
            return false;
        }
        const size_t n = (size_t) rec[1] * (size_t) rec[2];
        if (n * 4 > data.size() - pos) {
            err = path + ": truncated scores";
            return false;
        }
        if (rec[2] > 0) {
            tr.score_off[ir] = (int64_t) tr.scores.size();
            tr.score_n[ir]   = rec[2];
            tr.scores.resize(tr.scores.size() + n);
            memcpy(tr.scores.data() + tr.score_off[ir], data.data() + pos, n * 4);
        }
        pos += n * 4;
        ir++;
    }
    if (ir != r1) {
        err = path + ": " + std::to_string(r1 - ir) + " trace records have no score record (cut file?)";
        return false;
    }
    return true;
}

// one replayed configuration
struct mct_config {
    std::string name;
    double  cache_mib  = -1.0; // MoE cache size (as --moe-cache-mib), split like the impl ctor; < 0: use slots or frac
    int32_t slots      = 0;    // > 0: fixed slot count per group (LLAMA_MOE_CACHE_SLOTS form)
    double  frac       = -1.0; // > 0: slots = round(frac * cached experts of the group) (for policy studies only)
    int32_t tail_slots = 0;    // slots reserved per group that hold no demand expert (ONEGRAPH-PF / exact-PF tail)
    int64_t max_batch  = 32;   // LLAMA_MOE_CACHE_MAX_BATCH
    float   cpu_share  = 0.0f; // --moe-cache-cpu-share
    bool    arc        = false;
    // PFPRIOR (LLAMA_MOE_CACHE_PRIOR, _KEEP, _CLASS, _SOFT_MULT)
    std::string prior_path;
    double  prior_keep  = 0.25;
    int     prior_class = moe_cache_lru::n_class - 1;
    float   prior_soft_mult = 1.0f;
    int32_t nextpf = 0;        // LLAMA_MOE_CACHE_NEXT_PREFETCH
    float   prior_bonus = 0.0f; // LLAMA_MOE_CACHE_PRIOR_BONUS (decode router bonus for VRAM-resident experts; needs scores)
    int32_t protect_top = 0;    // top-R unbiased picks kept (LLAMA_MOE_CACHE_PRIOR_PROTECT_TOP; replay-side router math)
    int64_t skip_tokens = 0;   // decode tokens of warm-up not counted
    bool    reset_per_file = false;
};

struct mct_stats {
    uint64_t lookups = 0, hits = 0, misses = 0, cpu = 0, bytes = 0, copies = 0;
};

struct mct_result {
    std::string name;
    std::vector<int32_t> n_slots;    // per group
    std::vector<int32_t> prior_floor; // per group: prior_limit
    mct_stats small, large;          // ubatch <= 8 rows, larger (as llama_moe_cache::log_stats)
    uint64_t  tokens_small = 0;      // tokens of the first cached layer in <= 8-row lookups (decode tokens)
    uint64_t  tokens_large = 0;
    uint64_t  bypassed     = 0;      // lookups the cache would not serve (too many tokens or experts for the slots)
    uint64_t  pf_experts = 0, pf_used = 0, pf_bytes = 0;
    bool      soft_mult_supported = true;
    uint64_t  score_rows = 0, score_rows_match = 0;   // scored rows; of them, top k of the scores == the recorded ids
    uint64_t  bias_rows = 0, routes_changed = 0;      // rows the bias was applied to; routes it changed (vs the recorded picks)
    std::string warn;
};

// The soft-decay field exists only in builds with the soft-decay change (LLAMA_MOE_CACHE_PRIOR_SOFT_MULT): set it when the
// member is there, report "unsupported" otherwise, so this file builds on both sides of that merge.
template <typename L>
static auto mct_set_soft_mult(L & lru, float v, int) -> decltype(lru.prior_soft_mult = v, bool()) {
    lru.prior_soft_mult = v;
    return true;
}
template <typename L>
static bool mct_set_soft_mult(L &, float v, long) {
    return !(v > 1.0f);
}

// mirrors the impl ctor (src/llama-moe-cache.cpp): budget of a group from the total size, then the most slots whose banks fit
static int32_t mct_slots_for_mib(const mct_group & g, double mib, int32_t n_extra, int32_t n_expert_used) {
    const size_t size   = (size_t) (mib * 1024.0 * 1024.0);
    const size_t dev_b  = g.dev_host_bytes > 0 && g.split_sum > 0.0 ? (size_t) ((double) size * g.split / g.split_sum) : 0;
    const size_t budget = g.dev_host_bytes > 0 ? (size_t) ((double) dev_b * g.host_bytes / g.dev_host_bytes) : 0;
    const uint64_t align = g.alignment > 0 ? g.alignment : 1;
    auto alloc_size = [&](int64_t n) {
        uint64_t res = 0;
        for (uint64_t nb : g.nb2) {
            const uint64_t b = nb * (uint64_t) (n + n_extra + 1);
            res += (b + align - 1) / align * align;
        }
        return res;
    };
    const int64_t max_slots = mct_max_slots(g);
    int64_t lo = 0, hi = max_slots;
    if (alloc_size(0) > budget) {
        return 0;
    }
    while (lo < hi) { // alloc_size is monotonic: the same answer as the ctor's linear growth
        const int64_t mid = (lo + hi + 1) / 2;
        if (alloc_size(mid) <= budget) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo >= n_expert_used ? (int32_t) lo : 0;
}

// appends a warning once (a reset per file or a repeated lookup does not repeat it)
static void add_warn(mct_result & res, const std::string & w) {
    if (res.warn.find(w) == std::string::npos) {
        res.warn += w;
    }
}

class mct_replayer {
public:
    mct_replayer(const mct_trace & tr, const mct_config & cfg) : tr(tr), cfg(cfg) {}

    bool run(mct_result & res, std::string & err) {
        res = {};
        res.name = cfg.name;
        if (!setup(res, err)) {
            return false;
        }
        size_t next_file = 1;
        for (size_t ir = 0; ir < tr.recs.size(); ++ir) {
            if (cfg.reset_per_file && next_file < tr.file_start.size() && ir == tr.file_start[next_file]) {
                next_file++;
                if (prefetch) {
                    res.pf_used += prefetch->n_used; // setup() starts a new predictor
                }
                if (!setup(res, err)) {
                    return false;
                }
            }
            step(tr.recs[ir], res);
        }
        if (prefetch) {
            res.pf_used += prefetch->n_used;
        }
        return true;
    }

private:
    struct cgroup {
        moe_cache_lru lru;
        std::vector<std::vector<int32_t>> maps;
        int32_t n_slots = 0;
        int32_t n_zero  = 0;
    };

    const mct_trace & tr;
    const mct_config & cfg;
    std::vector<cgroup> groups;
    std::vector<int32_t> group_of;   // [n_layer] -1: not cached
    std::vector<uint64_t> cpu_acc;   // [n_layer] CPU-share carry
    int32_t first_layer = -1;
    uint64_t tokens_seen = 0; // decode tokens of this file (or run)
    bool     counting = true;
    uint32_t cpu_share_q = 0;
    std::unique_ptr<llama_moe_prefetch> prefetch;
    std::vector<uint32_t> pf_pred;
    uint32_t pf_gen = 0;
    std::vector<moe_cache_lru::fill> fills, cpu, pf_fills;
    std::vector<int32_t> pf_experts;
    // router bias: residency at the start of the decode step (the server uploads the bonus at a compute's input step)
    std::vector<std::vector<uint8_t>> res_snap; // [n_layer][n_expert] 2 = VRAM resident
    std::vector<int32_t> new_ids, order;
    std::vector<float>   biased, bonus;
    bool warned_scores = false;

    bool setup(mct_result & res, std::string & err) {
        const int32_t n_used = (int32_t) tr.n_expert_used;
        const bool cpu_tier = cfg.cpu_share > 0.0f;
        const int32_t n_zero = cpu_tier ? std::min<int32_t>(n_used, 64) : 0;
        cpu_share_q = (uint32_t) std::lround(cfg.cpu_share * 65536.0f);
        groups.clear();
        groups.resize(tr.groups.size());
        group_of.assign(tr.n_layer, -1);
        cpu_acc.assign(tr.n_layer, 0);
        first_layer = -1;
        res.n_slots.assign(tr.groups.size(), 0);
        res.prior_floor.assign(tr.groups.size(), 0);
        for (size_t ig = 0; ig < tr.groups.size(); ++ig) {
            const mct_group & tg = tr.groups[ig];
            cgroup & g = groups[ig];
            const int32_t max_slots = (int32_t) std::min<int64_t>(mct_max_slots(tg), INT32_MAX);
            int32_t n = 0;
            if (cfg.slots > 0) {
                n = std::min(cfg.slots, max_slots);
            } else if (cfg.frac > 0.0) {
                n = (int32_t) std::lround(std::min(1.0, cfg.frac) * max_slots);
            } else if (cfg.cache_mib >= 0.0) {
                n = mct_slots_for_mib(tg, cfg.cache_mib, n_zero + cfg.tail_slots, n_used);
            } else {
                err = "no cache size (cache_mib, slots or frac)";
                return false;
            }
            if (n < n_used) {
                n = 0; // the ctor leaves such a group uncached
            }
            g.n_slots = n;
            g.n_zero  = n_zero;
            res.n_slots[ig] = n;
            if (n == 0) {
                continue;
            }
            g.lru.init((int32_t) tr.n_layer, (int32_t) tg.n_expert, n);
            g.maps.assign(tr.n_layer, {});
            g.lru.layer_n_expert.assign(tr.n_layer, 0);
            for (int32_t il : tg.layers) {
                g.lru.layer_n_expert[il] = (int32_t) mct_layer_experts(tg, il);
                g.maps[il].assign(mct_layer_experts(tg, il), g.lru.empty);
                g.lru.slot_map[il] = g.maps[il].data();
                group_of[il] = (int32_t) ig;
                if (first_layer < 0 || il < first_layer) {
                    first_layer = il;
                }
            }
            if (cfg.arc) {
                g.lru.set_arc(true);
            }
        }
        if (!cfg.prior_path.empty()) {
            if (cpu_tier) {
                add_warn(res, "PFPRIOR is off with a CPU share (as in prior_load); ");
            } else if (!load_prior(res, err)) {
                return false;
            }
        }
        if (cfg.prior_bonus > 0.0f || cfg.protect_top > 0) {
            if (tr.score_off.size() != tr.recs.size()) {
                err = "the router bias needs a score trace (LLAMA_MOE_CACHE_TRACE_SCORES, --scores)";
                return false;
            }
            if (cfg.nextpf > 0) {
                err = "NEXTPF is off with the router prior in the server; drop one of them";
                return false;
            }
            if (cfg.protect_top >= n_used) {
                err = "protect-top must be below the experts per token (the server turns the prior off otherwise)";
                return false;
            }
            res_snap.assign(tr.n_layer, {});
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                for (int32_t il : tr.groups[ig].layers) {
                    res_snap[il].assign(mct_layer_experts(tr.groups[ig], il), 0);
                }
            }
        }
        prefetch.reset();
        if (cfg.nextpf > 0) {
            prefetch = std::make_unique<llama_moe_prefetch>((int32_t) tr.n_layer, std::min<int32_t>(cfg.nextpf, 64));
            pf_pred.assign(1u << 20, 0);
            pf_gen = 0;
        }
        tokens_seen = 0;
        counting = cfg.skip_tokens <= 0;
        warned_scores = false;
        return true;
    }

    // mirrors prior_load() (src/llama-moe-cache.cpp) without bucket maps or canon: router id = bank id, cache layer = model layer
    bool load_prior(mct_result & res, std::string & err) {
        std::ifstream f(cfg.prior_path);
        if (!f) {
            err = "cannot read the prior " + cfg.prior_path;
            return false;
        }
        std::vector<std::unordered_map<int32_t, double>> cand(groups.size());
        size_t n_lines = 0, n_used = 0, n_bad = 0;
        std::string line;
        while (std::getline(f, line)) {
            n_lines++;
            int32_t il, e;
            double c;
            if (!llama_moe_cache_parse_prior(line, il, e, c) || il < 0 || (uint32_t) il >= tr.n_layer) {
                n_bad++;
                continue;
            }
            if (!(c > 0.0)) {
                continue;
            }
            const int32_t ig = group_of[il];
            if (ig < 0 || e < 0 || e >= groups[ig].lru.exp_limit(il)) {
                continue;
            }
            double & total = cand[ig][groups[ig].lru.make_key(il, e)];
            total += c;
            if (!std::isfinite(total)) {
                n_bad++;
            }
            n_used++;
        }
        if (n_bad > 0 || n_used == 0) {
            add_warn(res, "prior " + cfg.prior_path + ": " + std::to_string(n_bad) + " bad lines, " + std::to_string(n_used) +
                " usable of " + std::to_string(n_lines) + ": prior off (as the server); ");
            return true;
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            cgroup & g = groups[ig];
            auto & v = cand[ig];
            if (g.n_slots <= 0 || v.empty() || cfg.prior_keep == 0.0) {
                continue;
            }
            std::vector<std::pair<double, int32_t>> u;
            u.reserve(v.size());
            for (const auto & p : v) {
                u.emplace_back(p.second, p.first);
            }
            std::sort(u.begin(), u.end(), [](const auto & a, const auto & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            moe_cache_lru & lru = g.lru;
            lru.prior_rank.assign(lru.crf.size(), 0);
            lru.prior_class = cfg.prior_class;
            lru.prior_keep  = cfg.prior_keep;
            lru.prior_limit = (int32_t) (cfg.prior_keep * g.n_slots);
            if (!mct_set_soft_mult(lru, cfg.prior_soft_mult, 0)) {
                res.soft_mult_supported = false;
                err = "this build has no soft-decay prior (moe_cache_lru::prior_soft_mult): rebuild on a branch with "
                      "LLAMA_MOE_CACHE_PRIOR_SOFT_MULT or drop --prior-soft-mult";
                return false;
            }
            for (size_t k = 0; k < u.size(); ++k) {
                lru.prior_rank[u[k].second] = (int32_t) k + 1;
            }
            res.prior_floor[ig] = lru.prior_limit;
        }
        return true;
    }

    void step(const mct_record & r, mct_result & res) {
        const int32_t il = r.il;
        const int32_t ig = group_of[il];
        const int32_t n_used = r.n_used;
        const int64_t n_tok = r.n_ids / n_used;
        const bool small_ub = r.n_ids <= (size_t) 8 * n_used;
        if (il == first_layer && !res_snap.empty() && small_ub) {
            snapshot();
        }
        if (il == first_layer) {
            // --skip-tokens counts decode (<= 8-row) tokens only; prompt chunks before the warm-up ends are not counted either
            if (small_ub) {
                tokens_seen += n_tok;
            }
            counting = cfg.skip_tokens <= 0 || tokens_seen > (uint64_t) cfg.skip_tokens;
            if (counting) {
                (small_ub ? res.tokens_small : res.tokens_large) += n_tok;
            }
        }
        if (ig < 0) {
            return; // the layer has no cache in this configuration
        }
        const bool count = counting;
        cgroup & g = groups[ig];
        const mct_group & tg = tr.groups[ig];
        // mirrors get_slot_map(): the cache serves a lookup only up to max_batch tokens and when its experts fit the slots
        if (n_tok == 0 || n_tok > cfg.max_batch || std::min<int64_t>(n_tok * n_used, mct_layer_experts(tg, r.il)) > g.n_slots) {
            res.bypassed += count ? 1 : 0;
            return;
        }
        const int32_t * ids = tr.ids.data() + r.off;
        const size_t irec = (size_t) (&r - tr.recs.data());
        if (!tr.score_off.empty() && tr.score_off[irec] >= 0 && small_ub) {
            ids = rescore(irec, r, g, tg, count, res);
        }
        const bool pf_decode = prefetch && n_tok <= 8;
        if (pf_decode) {
            prefetch->account(il, ids, r.n_ids);
            prefetch->record(il, ids, r.n_ids);
        }
        // mirrors copy(): the CPU share applies once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = g.n_zero > 0 && g.lru.n_filled == g.lru.n_slots - g.lru.n_dead ? cpu_share_q : 0;
        uint64_t & acc_l = cpu_acc[il];
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss * share_q + acc_l;
            acc_l = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids, r.n_ids, n_tok, n_used, g.n_zero, n_cpu, fills, cpu, n_hit, true, 0, nullptr, nullptr)) {
            add_warn(res, "a lookup selected more experts than there are slots; ");
            return;
        }
        if (count) {
            mct_stats & st = small_ub ? res.small : res.large;
            st.lookups++;
            st.hits   += n_hit;
            st.misses += fills.size() + cpu.size();
            st.cpu    += cpu.size();
            st.bytes  += (uint64_t) fills.size() * tg.expert_bytes;
            // copy(): consecutive experts going to consecutive slots are uploaded together, one copy per tensor
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n &&
                        fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                st.copies += tg.nb2.size();
                i += n;
            }
        }
        if (pf_decode) {
            prefetch_next(il, g, tg, count, res);
        }
    }

    void snapshot() {
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const cgroup & g = groups[ig];
            if (g.n_slots <= 0) {
                continue;
            }
            for (int32_t il : tr.groups[ig].layers) {
                const int32_t * m = g.lru.slot_map[il];
                for (size_t e = 0; e < res_snap[il].size(); ++e) {
                    res_snap[il][e] = m[e] < g.n_slots ? 2 : 0;
                }
            }
        }
    }

    // top k of v (descending, ties to the lower id), excluding ids with skip[e] != 0; appended to out
    void top_k(const float * v, int32_t n, int32_t k, const std::vector<uint8_t> * skip, std::vector<int32_t> & out) {
        order.clear();
        for (int32_t e = 0; e < n; ++e) {
            if (!skip || !(*skip)[e]) {
                order.push_back(e);
            }
        }
        k = std::min<int32_t>(k, (int32_t) order.size());
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
            return v[a] != v[b] ? v[a] > v[b] : a < b;
        });
        out.insert(out.end(), order.begin(), order.begin() + k);
    }

    // the recorded scores of a decode lookup: check them against the recorded ids, and with the router bias pick the experts
    // again with the server's bonus for the experts resident at the step start (protect-top: the top R unbiased picks first)
    const int32_t * rescore(size_t irec, const mct_record & r, cgroup & g, const mct_group & tg, bool count, mct_result & res) {
        const int32_t n_used = r.n_used;
        const int32_t n_sc   = tr.score_n[irec];
        const int64_t n_tok  = r.n_ids / n_used;
        const int32_t * rec_ids = tr.ids.data() + r.off;
        if (n_sc != (int32_t) mct_layer_experts(tg, r.il) || n_sc < n_used) {
            if (!warned_scores) {
                warned_scores = true;
                add_warn(res, "score rows do not match the group's experts (bucket split?): those lookups keep the recorded ids; ");
            }
            return rec_ids;
        }
        const bool bias = (cfg.prior_bonus > 0.0f || cfg.protect_top > 0) && !res_snap.empty();
        new_ids.clear();
        std::vector<uint8_t> skip_mask;
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * s = tr.scores.data() + tr.score_off[irec] + t * n_sc;
            const int32_t * rrow = rec_ids + t * n_used;
            // check: the recorded ids are the top k of the recorded scores (as a set)
            const size_t base = new_ids.size();
            top_k(s, n_sc, n_used, nullptr, new_ids);
            bool match = true;
            for (int32_t j = 0; j < n_used && match; ++j) {
                match = std::find(rrow, rrow + n_used, new_ids[base + j]) != rrow + n_used;
            }
            if (count) {
                res.score_rows++;
                res.score_rows_match += match ? 1 : 0;
            }
            if (!bias) {
                new_ids.resize(base);
                new_ids.insert(new_ids.end(), rrow, rrow + n_used);
                continue;
            }
            new_ids.resize(base);
            bonus.assign(n_sc, 0.0f);
            llama_moe_cache_prior_fill_bonus(res_snap[r.il].data(), n_sc, cfg.prior_bonus, 0.0f, bonus.data());
            biased.resize(n_sc);
            for (int32_t e = 0; e < n_sc; ++e) {
                biased[e] = s[e] + bonus[e] * 1.0f; // llama_moe_cache_prior_apply: probs + prior_b * scale, scale 1 in decode
            }
            if (cfg.protect_top > 0) {
                top_k(s, n_sc, cfg.protect_top, nullptr, new_ids);
                skip_mask.assign(n_sc, 0);
                for (size_t j = base; j < new_ids.size(); ++j) {
                    skip_mask[new_ids[j]] = 1;
                }
                top_k(biased.data(), n_sc, n_used - cfg.protect_top, &skip_mask, new_ids);
            } else {
                top_k(biased.data(), n_sc, n_used, nullptr, new_ids);
            }
            if (count) {
                res.bias_rows++;
                for (int32_t j = 0; j < n_used; ++j) {
                    res.routes_changed += std::find(rrow, rrow + n_used, new_ids[base + j]) == rrow + n_used ? 1 : 0;
                }
            }
        }
        (void) g;
        return new_ids.data();
    }

    // mirrors prefetch_next() (src/llama-moe-cache.cpp), canon = identity, no H2D budget
    void prefetch_next(int32_t il, cgroup & g, const mct_group & tg, bool count, mct_result & res) {
        const int32_t nl = il + 1;
        if (nl >= (int32_t) tr.n_layer || group_of[nl] != group_of[il]) {
            return;
        }
        int32_t * slots = g.lru.slot_map[nl];
        const std::vector<int32_t> & pred = prefetch->predicted(nl);
        if (slots == nullptr || pred.empty()) {
            return;
        }
        if (++pf_gen == 0) {
            std::fill(pf_pred.begin(), pf_pred.end(), 0);
            pf_gen = 1;
        }
        for (int32_t e : pred) {
            if (e >= 0 && (size_t) e < pf_pred.size()) {
                pf_pred[e] = pf_gen;
            }
        }
        moe_cache_lru & lru = g.lru;
        auto keep = [&](int32_t s) {
            const int32_t key = lru.key_of[s];
            return key >= 0 && lru.key_layer(key) == nl && pf_pred[lru.key_expert(key)] == pf_gen;
        };
        pf_fills.clear();
        pf_experts.clear();
        for (int32_t e : pred) {
            if (e < 0 || e >= lru.exp_limit(nl) || slots[e] < g.n_slots) {
                continue;
            }
            if ((int32_t) pf_fills.size() >= prefetch->budget()) {
                break;
            }
            const int32_t s = lru.victim_keep(il, keep);
            if (s < 0) {
                break;
            }
            if (lru.key_of[s] >= 0) {
                lru.slot_map[lru.key_layer(lru.key_of[s])][lru.key_expert(lru.key_of[s])] = lru.empty;
            } else {
                lru.n_filled++;
            }
            const int32_t key = lru.make_key(nl, e);
            lru.key_of[s] = key;
            slots[e]      = s;
            lru.move(s, lru.class_of(key));
            pf_fills.push_back({ e, s });
            pf_experts.push_back(e);
        }
        if (pf_fills.empty()) {
            return;
        }
        prefetch->mark(nl, pf_experts);
        if (count) {
            res.pf_experts += pf_fills.size();
            res.pf_bytes   += (uint64_t) pf_fills.size() * tg.expert_bytes;
        }
    }
};
