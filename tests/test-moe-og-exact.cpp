// Exact router-first overlapped MoE miss copy (LLAMA_NANO_EXACT_PF=1) GPU verification test.
// Compares the unified two-phase overlapped path (EXACT_BEGIN + concurrent compute + EXACT_WAIT)
// against the existing synchronous ONEGRAPH path (GGML_MOE_OG_MODE_SLOTS) on the first GPU:
//   1. All-hits N=1 top-10 parity (50 rounds): exact slot parity, 0 misses, 0 copied bytes.
//   2. Mixed hits/misses N=1 top-10 with LRU eviction & concurrent matmul compute (200 rounds,
//      CUDA graph capture & replay): exact slot, map, and bank-byte parity vs legacy ONEGRAPH;
//      verifies exact_hits == misses, copied_experts == misses, copied_bytes == misses * EB, still_missing == 0.
//   3. Multi-layer 4-layer single-graph chain with shared bank & cross-layer evictions (80 replays):
//      verifies bank-slot consumer reads exact bytes before layer L+1 can evict them (0 race/corruption).
//   4. Non-16B-aligned copy size parity (4,099 B/expert).
//   5. Timeout safety (no hang, in-range slots, ring->error & still_missing set) and unjoined BEGIN safety.
//   6. Projection-level pipelining (Section 7.3, 100 rounds): separate up_bank & down_bank, WAIT_UP ->
//      up consumer + concurrent matmul -> WAIT_DOWN -> down consumer; verifies bit-exact up & down rows,
//      0 duplicate/skipped bytes (copied_bytes == misses * (EB_UP + EB_DN)), up_ready+up_waited == miss_layers.
//   7. Verify-aware MTP multi-row admission (Section 9, 3-row x top-10 = 30 IDs, CUDA graph replay):
//      verifies guaranteed row-0 & multi-row reused misses enter permanent map, single-row speculative-only
//      misses copy into temporary staging slots [n_slots, n_slots + n_vstage) with ZERO permanent eviction
//      or map mutation, passive speculative hits do not reorder LRU, clock advances by 1 (not 3), and all
//      30 rows read bit-exact weights from the unified bank.
// Exits 0 with SKIP if no GPU is available.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-moe-onegraph.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <list>
#include <thread>
#include <unordered_map>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

static constexpr int N_EXPERT = 512;
static constexpr int N_ROWS   = 4;
static constexpr int N_SLOTS  = 128; // 25% of 512 experts per row (or pooled across 4 rows in test 3)
static constexpr int N_USED   = 10;  // Nano top-10
static constexpr int EMPTY    = N_SLOTS;

// Local node builder matching llama_moe_og_exact_build_{begin,wait} (avoids private libllama symbols on Windows DLL).
static ggml_tensor * make_exact_node(
        ggml_context * ctx,
        ggml_tensor  * src0,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        int32_t        op_mode,
        ggml_tensor  * src3 = nullptr) {
    ggml_tensor * node = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ggml_nelements(src0));
    int32_t op_p[8] = { row, layer, n_slots, n_used, timeout_ms, op_mode, 0, 0 };
    const int64_t ring_i = (int64_t) (intptr_t) ring_dev;
    memcpy(op_p + 6, &ring_i, sizeof(ring_i));
    memcpy(node->op_params, op_p, sizeof(op_p));
    node->op     = GGML_OP_MOE_OG_SLOTS;
    node->src[0] = src0;
    node->src[1] = map;
    node->src[2] = ctrl;
    node->src[3] = src3;
    return node;
}

static ggml_tensor * make_exact_begin(
        ggml_context * ctx, ggml_tensor * ids, ggml_tensor * map, ggml_tensor * ctrl,
        void * ring_dev, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used, int32_t timeout_ms,
        ggml_tensor * down_bank = nullptr, ggml_tensor * up_bank = nullptr, bool proj_pipe = false) {
    ggml_tensor * node = make_exact_node(ctx, ids, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms, GGML_MOE_OG_MODE_EXACT_BEGIN, down_bank);
    node->src[4] = up_bank;
    const int32_t flags = proj_pipe ? GGML_MOE_OG_EXACT_FLAG_PROJ_PIPE : 0;
    memcpy((int32_t *) node->op_params + 8, &flags, sizeof(flags));
    return node;
}

static ggml_tensor * make_exact_wait(
        ggml_context * ctx, ggml_tensor * begin_slots, ggml_tensor * map, ggml_tensor * ctrl,
        void * ring_dev, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used, int32_t timeout_ms,
        ggml_tensor * ids_keep = nullptr) {
    return make_exact_node(ctx, begin_slots, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms, GGML_MOE_OG_MODE_EXACT_WAIT, ids_keep);
}

static ggml_tensor * make_exact_wait_up(
        ggml_context * ctx, ggml_tensor * begin_slots, ggml_tensor * map, ggml_tensor * ctrl,
        void * ring_dev, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used, int32_t timeout_ms,
        ggml_tensor * ids_keep = nullptr) {
    return make_exact_node(ctx, begin_slots, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms, GGML_MOE_OG_MODE_EXACT_WAIT_UP, ids_keep);
}

static ggml_tensor * make_exact_wait_down(
        ggml_context * ctx, ggml_tensor * up_slots, ggml_tensor * map, ggml_tensor * ctrl,
        void * ring_dev, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used, int32_t timeout_ms) {
    return make_exact_node(ctx, up_slots, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms, GGML_MOE_OG_MODE_EXACT_WAIT_DOWN);
}

static ggml_tensor * make_exact_verify(
        ggml_context * ctx, ggml_tensor * ids, ggml_tensor * map, ggml_tensor * ctrl,
        void * ring_dev, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used, int32_t timeout_ms,
        ggml_tensor * down_bank = nullptr, ggml_tensor * up_bank = nullptr) {
    ggml_tensor * node = make_exact_node(ctx, ids, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms, GGML_MOE_OG_MODE_EXACT_VERIFY, down_bank);
    node->src[4] = up_bank;
    const int32_t guar = 1;
    memcpy((int32_t *) node->op_params + 8, &guar, sizeof(guar));
    return node;
}

// Deterministic simple pooled LRU matching ONEGRAPH host worker behavior (distinct keys in upd[]).
struct simple_lru {
    int n_rows   = 0;
    int n_expert = 0;
    int n_slots  = 0;
    std::vector<int32_t> map;    // [n_rows * n_expert]
    std::vector<int32_t> key_of; // [n_slots]
    std::list<int32_t>   order;  // front = LRU, back = MRU
    std::vector<std::list<int32_t>::iterator> pos;

    void init(int rows, int experts, int slots) {
        n_rows   = rows;
        n_expert = experts;
        n_slots  = slots;
        map.assign((size_t) rows * experts, slots);
        key_of.assign(slots, -1);
        order.clear();
        pos.resize(slots);
        for (int s = 0; s < slots; ++s) {
            order.push_back(s);
            pos[s] = std::prev(order.end());
        }
    }

    void touch(int s) {
        order.erase(pos[s]);
        order.push_back(s);
        pos[s] = std::prev(order.end());
    }

    // Plans one lookup; writes upd[] (deduped by key) and copy[] into out.
    void serve(const ggml_moe_og_rec & rec,
               ggml_moe_og_rec * out,
               const uint8_t * host_dev_base,
               uint8_t * bank_dev_base,
               size_t expert_bytes) {
        std::vector<int32_t> uniq;
        std::vector<uint8_t> seen(n_expert, 0);
        for (int i = 0; i < rec.n_ids; ++i) {
            const int e = rec.ids[i];
            if (e >= 0 && e < n_expert && !seen[e]) {
                seen[e] = 1;
                uniq.push_back(e);
            }
        }
        std::vector<int32_t> misses;
        for (int e : uniq) {
            const int key = rec.row * n_expert + e;
            const int s = map[key];
            if (s < n_slots) {
                touch(s);
            } else {
                misses.push_back(e);
            }
        }
        std::unordered_map<int32_t, int32_t> upds;
        int nc = 0;
        for (int e : misses) {
            int victim = -1;
            for (int cand : order) {
                const int k = key_of[cand];
                if (k < 0 || (k / n_expert) != rec.row || !seen[k % n_expert]) {
                    victim = cand;
                    break;
                }
            }
            GGML_ASSERT(victim >= 0);
            if (key_of[victim] >= 0) {
                const int old_k = key_of[victim];
                map[old_k]  = n_slots;
                upds[old_k] = n_slots;
            }
            const int key = rec.row * n_expert + e;
            key_of[victim] = key;
            map[key]       = victim;
            upds[key]      = victim;
            touch(victim);
            out->copy[nc].src   = (uint64_t) (uintptr_t) (host_dev_base + (size_t) (rec.row * n_expert + e) * expert_bytes);
            out->copy[nc].dst   = (uint64_t) (uintptr_t) (bank_dev_base + (size_t) victim * expert_bytes);
            out->copy[nc].bytes = (uint64_t) expert_bytes;
            nc++;
        }
        int nu = 0;
        for (const auto & kv : upds) {
            out->upd[nu][0] = kv.first;
            out->upd[nu][1] = kv.second;
            nu++;
        }
        out->n_copy = nc;
        out->n_upd  = nu;
    }

    // Two-projection variant matching og_serve() order: all up copies first, then all down copies.
    void serve_two_proj(const ggml_moe_og_rec & rec,
                        ggml_moe_og_rec * out,
                        const uint8_t * host_up_dev,
                        uint8_t * bank_up_dev,
                        size_t up_bytes,
                        const uint8_t * host_dn_dev,
                        uint8_t * bank_dn_dev,
                        size_t dn_bytes) {
        std::vector<int32_t> uniq;
        std::vector<uint8_t> seen(n_expert, 0);
        for (int i = 0; i < rec.n_ids; ++i) {
            const int e = rec.ids[i];
            if (e >= 0 && e < n_expert && !seen[e]) {
                seen[e] = 1;
                uniq.push_back(e);
            }
        }
        std::vector<int32_t> misses;
        for (int e : uniq) {
            const int key = rec.row * n_expert + e;
            const int s = map[key];
            if (s < n_slots) {
                touch(s);
            } else {
                misses.push_back(e);
            }
        }
        std::unordered_map<int32_t, int32_t> upds;
        std::vector<std::pair<int32_t, int32_t>> fills;
        fills.reserve(misses.size());
        for (int e : misses) {
            int victim = -1;
            for (int cand : order) {
                const int k = key_of[cand];
                if (k < 0 || (k / n_expert) != rec.row || !seen[k % n_expert]) {
                    victim = cand;
                    break;
                }
            }
            GGML_ASSERT(victim >= 0);
            if (key_of[victim] >= 0) {
                const int old_k = key_of[victim];
                map[old_k]  = n_slots;
                upds[old_k] = n_slots;
            }
            const int key = rec.row * n_expert + e;
            key_of[victim] = key;
            map[key]       = victim;
            upds[key]      = victim;
            touch(victim);
            fills.emplace_back(e, victim);
        }
        int nc = 0;
        for (const auto & fv : fills) {
            out->copy[nc].src   = (uint64_t) (uintptr_t) (host_up_dev + (size_t) (rec.row * n_expert + fv.first) * up_bytes);
            out->copy[nc].dst   = (uint64_t) (uintptr_t) (bank_up_dev + (size_t) fv.second * up_bytes);
            out->copy[nc].bytes = (uint64_t) up_bytes;
            nc++;
        }
        for (const auto & fv : fills) {
            out->copy[nc].src   = (uint64_t) (uintptr_t) (host_dn_dev + (size_t) (rec.row * n_expert + fv.first) * dn_bytes);
            out->copy[nc].dst   = (uint64_t) (uintptr_t) (bank_dn_dev + (size_t) fv.second * dn_bytes);
            out->copy[nc].bytes = (uint64_t) dn_bytes;
            nc++;
        }
        int nu = 0;
        for (const auto & kv : upds) {
            out->upd[nu][0] = kv.first;
            out->upd[nu][1] = kv.second;
            nu++;
        }
        out->n_copy = nc;
        out->n_upd  = nu;
    }

    // Verify-aware multi-row MTP admission planner matching moe_cache_lru::plan_verify() (Section 9).
    struct verify_counts {
        uint64_t lookups        = 0;
        uint64_t clock          = 0;
        uint64_t hits_touch     = 0;
        uint64_t hits_passive   = 0;
        uint64_t admit_row0     = 0;
        uint64_t admit_reuse    = 0;
        uint64_t staged_spec    = 0;
        uint64_t stage_overflow = 0;
    };

    void serve_verify(const ggml_moe_og_rec & rec,
                      ggml_moe_og_rec * out,
                      ggml_moe_og_rec_ext * out_ext,
                      int32_t n_vstage,
                      const uint8_t * host_dev_base,
                      uint8_t * bank_dev_base,
                      size_t expert_bytes,
                      verify_counts & vc) {
        struct ent { int32_t e; int32_t first_row; int32_t row_count; uint64_t mask; };
        std::vector<ent> entries;
        std::vector<uint8_t> seen(n_expert, 0);
        for (int i = 0; i < rec.n_ids; ++i) {
            const int e = rec.ids[i];
            if (e < 0 || e >= n_expert) { continue; }
            const int r = i / rec.n_used;
            const uint64_t bit = r < 64 ? (1ULL << r) : 0ULL;
            int idx = -1;
            for (int j = 0; j < (int) entries.size(); ++j) {
                if (entries[j].e == e) { idx = j; break; }
            }
            if (idx < 0) {
                seen[e] = 1;
                entries.push_back({ e, r, 1, bit });
            } else {
                if (r < entries[idx].first_row) { entries[idx].first_row = r; }
                if (bit && (entries[idx].mask & bit) == 0ULL) {
                    entries[idx].mask |= bit;
                    entries[idx].row_count++;
                }
            }
        }
        std::vector<int32_t> perm_misses, spec_misses;
        for (const auto & x : entries) {
            const int key = rec.row * n_expert + x.e;
            const int s = map[key];
            if (s < n_slots) {
                if (x.first_row == 0 || x.row_count >= 2) {
                    touch(s);
                    vc.hits_touch++;
                } else {
                    vc.hits_passive++;
                }
            } else if (x.first_row == 0) {
                perm_misses.push_back(x.e);
                vc.admit_row0++;
            } else if (x.row_count >= 2) {
                perm_misses.push_back(x.e);
                vc.admit_reuse++;
            } else {
                spec_misses.push_back(x.e);
            }
        }
        if ((int32_t) spec_misses.size() > n_vstage) {
            for (size_t i = (size_t) n_vstage; i < spec_misses.size(); ++i) {
                perm_misses.push_back(spec_misses[i]);
                vc.stage_overflow++;
            }
            spec_misses.resize((size_t) n_vstage);
        }
        std::unordered_map<int32_t, int32_t> upds;
        int nc = 0;
        for (int e : perm_misses) {
            int victim = -1;
            for (int cand : order) {
                const int k = key_of[cand];
                if (k < 0 || (k / n_expert) != rec.row || !seen[k % n_expert]) {
                    victim = cand;
                    break;
                }
            }
            GGML_ASSERT(victim >= 0);
            if (key_of[victim] >= 0) {
                const int old_k = key_of[victim];
                map[old_k]  = n_slots;
                upds[old_k] = n_slots;
            }
            const int key = rec.row * n_expert + e;
            key_of[victim] = key;
            map[key]       = victim;
            upds[key]      = victim;
            touch(victim);
            out->copy[nc].src   = (uint64_t) (uintptr_t) (host_dev_base + (size_t) (rec.row * n_expert + e) * expert_bytes);
            out->copy[nc].dst   = (uint64_t) (uintptr_t) (bank_dev_base + (size_t) victim * expert_bytes);
            out->copy[nc].bytes = (uint64_t) expert_bytes;
            nc++;
        }
        std::unordered_map<int32_t, int32_t> staged_slot;
        int32_t n_staged = 0;
        for (int e : spec_misses) {
            const int32_t vs = n_slots + n_staged++;
            staged_slot[e] = vs;
            vc.staged_spec++;
            out->copy[nc].src   = (uint64_t) (uintptr_t) (host_dev_base + (size_t) (rec.row * n_expert + e) * expert_bytes);
            out->copy[nc].dst   = (uint64_t) (uintptr_t) (bank_dev_base + (size_t) vs * expert_bytes);
            out->copy[nc].bytes = (uint64_t) expert_bytes;
            nc++;
        }
        int nu = 0;
        for (const auto & kv : upds) {
            out->upd[nu][0] = kv.first;
            out->upd[nu][1] = kv.second;
            nu++;
        }
        if (out_ext) {
            out_ext->has_out_slots = nc > 0 ? 1 : 0;
            if (out_ext->has_out_slots) {
                for (int i = 0; i < rec.n_ids; ++i) {
                    const int e = rec.ids[i];
                    if (e < 0 || e >= n_expert) {
                        out_ext->out_slots[i] = -1;
                    } else {
                        const auto it = staged_slot.find(e);
                        out_ext->out_slots[i] = (it != staged_slot.end()) ? it->second : map[rec.row * n_expert + e];
                    }
                }
            }
        }
        out->n_copy = nc;
        out->n_upd  = nu;
        vc.lookups++;
        vc.clock += 1;
    }
};

// Deterministic zipf-like top-10 distinct expert generator (yields ~70-85% hit rate on 25% cache).
static void make_top10(int round, int row, int32_t * dst) {
    uint64_t h = (uint64_t) (round + 1) * 0x9e3779b97f4a7c15ULL ^ ((uint64_t) (row + 7) * 0xbf58476d1ce4e5b9ULL);
    auto next_u32 = [&]() -> uint32_t {
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27; h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        return (uint32_t) h;
    };
    int n = 0;
    while (n < N_USED) {
        const uint32_t r = next_u32();
        // 75% hot pool [0..111], 25% full space [0..511] -> realistic ~1.5-2.5 misses/layer
        const int32_t e = (r % 4 != 0) ? (int32_t) (next_u32() % 112) : (int32_t) (next_u32() % N_EXPERT);
        bool dup = false;
        for (int j = 0; j < n; ++j) {
            if (dst[j] == e) { dup = true; break; }
        }
        if (!dup) {
            dst[n++] = e;
        }
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        printf("SKIP: no GPU\n");
        return 0;
    }
    ggml_backend_t main_b = ggml_backend_dev_init(dev, nullptr);
    CHECK(main_b);
    ggml_backend_buffer_type_t buft      = ggml_backend_dev_buffer_type(dev);
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    CHECK(host_buft);

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto host_alias = (void * (*)(ggml_backend_t, void *, size_t))
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_host_alias");
    auto host_alias_v2 = (void * (*)(ggml_backend_t, void *, size_t, uint32_t, size_t, size_t, size_t, size_t))
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_host_alias_v2");
    auto v2_unbind = (void (*)(void *))
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_v2_unbind");
    auto exact_sync = (void (*)(ggml_backend_t))
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_exact_sync");
    CHECK(host_alias_v2 && v2_unbind);
    auto to_dev = [&](void * p, size_t sz) -> void * {
        if (!host_alias) { return p; }
        void * d = host_alias(main_b, p, sz);
        return d ? d : p;
    };

    // Allocate pinned rings, exact sidecar ext, and exact stats for candidate & reference paths.
    ggml_backend_buffer_t buf_ring_ref = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_ring));
    ggml_backend_buffer_t buf_ring_ex  = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_ring));
    ggml_backend_buffer_t buf_ext_ex   = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_exact_ext));
    ggml_backend_buffer_t buf_stats    = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_exact_stats));
    CHECK(buf_ring_ref && buf_ring_ex && buf_ext_ex && buf_stats);
    auto * ring_ref   = (ggml_moe_og_ring *) ggml_backend_buffer_get_base(buf_ring_ref);
    auto * ring_ex    = (ggml_moe_og_ring *) ggml_backend_buffer_get_base(buf_ring_ex);
    auto * ext_ex     = (ggml_moe_og_exact_ext *) ggml_backend_buffer_get_base(buf_ext_ex);
    auto * stats_host = (ggml_moe_og_exact_stats *) ggml_backend_buffer_get_base(buf_stats);
    auto * ring_ref_d = (ggml_moe_og_ring *) to_dev(ring_ref, sizeof(ggml_moe_og_ring));
    auto * ring_ex_d  = (ggml_moe_og_ring *) host_alias_v2(main_b, ring_ex, sizeof(ggml_moe_og_ring),
            GGML_MOE_OG_PROTO_VERSION, sizeof(ggml_moe_og_rec), sizeof(ggml_moe_og_ring),
            sizeof(ggml_moe_og_exact_ext), GGML_MOE_OG_CTRL_BYTES_EXACT);
    CHECK(ring_ex_d != nullptr);
    void * ext_dev    = to_dev(ext_ex, sizeof(ggml_moe_og_exact_ext));
    void * stats_dev  = to_dev(stats_host, sizeof(ggml_moe_og_exact_stats));
    memset(ring_ref,   0, sizeof(*ring_ref));
    memset(ring_ex,    0, sizeof(*ring_ex));
    memset(ext_ex,     0, sizeof(*ext_ex));
    memset(stats_host, 0, sizeof(*stats_host));
    ext_ex->proto_tag        = GGML_MOE_OG_PROTO_TAG_V2;
    ring_ex->proto_tag       = GGML_MOE_OG_PROTO_TAG_V2;
    ring_ex->exact_ext_ptr   = (uint64_t) (uintptr_t) ext_dev;
    ring_ex->exact_stats_ptr = (uint64_t) (uintptr_t) stats_dev;

    // Persistent device tensors: map_ref, ctrl_ref, map_ex, ctrl_ex, ids, plus small compute weights for overlap window.
    ggml_init_params pp = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(pp);
    ggml_tensor * map_ref  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, N_EXPERT, N_ROWS);
    ggml_tensor * ctrl_ref = ggml_new_tensor_1d(ctx_w, GGML_TYPE_I32, GGML_MOE_OG_CTRL_BYTES / 4);
    ggml_tensor * map_ex   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, N_EXPERT, N_ROWS);
    ggml_tensor * ctrl_ex  = ggml_new_tensor_1d(ctx_w, GGML_TYPE_I32, GGML_MOE_OG_CTRL_BYTES_EXACT / 4);
    ggml_tensor * ids_t    = ggml_new_tensor_1d(ctx_w, GGML_TYPE_I32, N_USED);
    // Dummy compute matrix [1024, 1024] x [1024, 1] to create a real concurrent compute window between BEGIN and WAIT
    ggml_tensor * comp_w     = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, 1024, 1024);
    ggml_tensor * comp_x     = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, 1024, 1);
    ggml_tensor * dummy_bank = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, 64, N_SLOTS);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
    CHECK(buf_w);
    ggml_backend_buffer_clear(buf_w, 0);
    {
        std::vector<float> ones(1024 * 1024, 0.001f);
        ggml_backend_tensor_set(comp_w, ones.data(), 0, ggml_nbytes(comp_w));
        std::vector<float> xv(1024, 1.0f);
        ggml_backend_tensor_set(comp_x, xv.data(), 0, ggml_nbytes(comp_x));
    }

    // -------------------------------------------------------------------------
    // 1. All-hits N=1 top-10 parity (50 rounds)
    // -------------------------------------------------------------------------
    {
        printf("1: all-hits parity vs legacy ONEGRAPH\n");
        std::vector<int32_t> tbl((size_t) N_EXPERT * N_ROWS);
        for (int r = 0; r < N_ROWS; ++r) {
            for (int e = 0; e < N_EXPERT; ++e) {
                tbl[(size_t) r * N_EXPERT + e] = (e * 7 + r * 3) % N_SLOTS;
            }
        }
        ggml_backend_tensor_set(map_ref, tbl.data(), 0, ggml_nbytes(map_ref));
        ggml_backend_tensor_set(map_ex,  tbl.data(), 0, ggml_nbytes(map_ex));

        ggml_init_params gp = { 32 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * out_ref = ggml_moe_og_slots(gctx, ids_t, map_ref, ctrl_ref, ring_ref_d, 1, 1, N_SLOTS, N_USED, 2000);
        ggml_set_output(out_ref);
        ggml_cgraph * gf_ref  = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf_ref, out_ref);

        ggml_tensor * beg_ex  = make_exact_begin(gctx, ids_t, map_ex, ctrl_ex, ring_ex_d, 1, 1, N_SLOTS, N_USED, 2000, dummy_bank);
        ggml_tensor * mid     = ggml_mul_mat(gctx, comp_w, comp_x);
        ggml_tensor * out_ex  = make_exact_wait(gctx, beg_ex, map_ex, ctrl_ex, ring_ex_d, 1, 1, N_SLOTS, N_USED, 2000);
        ggml_set_output(out_ex);
        ggml_cgraph * gf_ex   = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf_ex, beg_ex);
        ggml_build_forward_expand(gf_ex, mid);
        ggml_build_forward_expand(gf_ex, out_ex);

        ggml_gallocr_t ga_ref = ggml_gallocr_new(buft);
        ggml_gallocr_t ga_ex  = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga_ref, gf_ref));
        CHECK(ggml_gallocr_alloc_graph(ga_ex,  gf_ex));

        int32_t h_ids[N_USED], got_ref[N_USED], got_ex[N_USED];
        for (int round = 0; round < 50; ++round) {
            make_top10(round, 1, h_ids);
            ggml_backend_tensor_set(ids_t, h_ids, 0, sizeof(h_ids));
            CHECK(ggml_backend_graph_compute(main_b, gf_ref) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out_ref, got_ref, 0, sizeof(got_ref));
            CHECK(ggml_backend_graph_compute(main_b, gf_ex) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out_ex, got_ex, 0, sizeof(got_ex));
            CHECK(memcmp(got_ref, got_ex, sizeof(got_ref)) == 0);
        }
        ggml_backend_synchronize(main_b);
        if (exact_sync) { exact_sync(main_b); }
        CHECK(ring_ref->error == 0 && ring_ex->error == 0);
        CHECK(stats_host->layers_begun == 50);
        CHECK(stats_host->layers_all_hit == 50);
        CHECK(stats_host->layers_with_miss == 0);
        CHECK(stats_host->cache_hits == 50 * N_USED);
        CHECK(stats_host->misses == 0 && stats_host->exact_hits == 0 && stats_host->still_missing == 0);
        CHECK(stats_host->copied_experts == 0 && stats_host->copied_bytes == 0 && stats_host->errors == 0);

        ggml_gallocr_free(ga_ref);
        ggml_gallocr_free(ga_ex);
        ggml_free(gctx);
        printf("ok 1: 50 all-hit N=1 top-10 rounds identical, 0 copied bytes\n");
    }

    // -------------------------------------------------------------------------
    // 2. Mixed hits & misses N=1 top-10 (200 rounds, CUDA graph replay + concurrent compute)
    // -------------------------------------------------------------------------
    {
        printf("2: mixed hits/misses parity vs legacy ONEGRAPH (200 rounds, concurrent compute)\n");
        const int ROUNDS = 200;
        const size_t EB = 64 * 1024; // 64 KiB per expert (16B aligned)
        ggml_backend_buffer_t buf_host = ggml_backend_buft_alloc_buffer(host_buft, EB * N_ROWS * N_EXPERT);
        CHECK(buf_host);
        uint8_t * hx = (uint8_t *) ggml_backend_buffer_get_base(buf_host);
        uint8_t * hx_dev = (uint8_t *) to_dev(hx, EB * N_ROWS * N_EXPERT);
        for (size_t i = 0; i < EB * N_ROWS * N_EXPERT; ++i) {
            hx[i] = (uint8_t) ((i / EB) * 31u + (i & 0xffu) * 13u + 7u);
        }

        ggml_init_params bp = { 4 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_b = ggml_init(bp);
        ggml_tensor * bank_ref = ggml_new_tensor_2d(ctx_b, GGML_TYPE_I8, (int64_t) EB, N_SLOTS);
        ggml_tensor * bank_ex  = ggml_new_tensor_2d(ctx_b, GGML_TYPE_I8, (int64_t) EB, N_SLOTS);
        ggml_backend_buffer_t buf_b = ggml_backend_alloc_ctx_tensors_from_buft(ctx_b, buft);
        CHECK(buf_b);
        ggml_backend_buffer_clear(buf_b, 0);

        simple_lru lru_ref, lru_ex;
        lru_ref.init(N_ROWS, N_EXPERT, N_SLOTS);
        lru_ex.init(N_ROWS, N_EXPERT, N_SLOTS);
        ggml_backend_tensor_set(map_ref, lru_ref.map.data(), 0, ggml_nbytes(map_ref));
        ggml_backend_tensor_set(map_ex,  lru_ex.map.data(),  0, ggml_nbytes(map_ex));
        memset(stats_host, 0, sizeof(*stats_host));

        std::atomic<bool> stop_ref{false}, stop_ex{false};
        std::atomic<uint64_t> served_ref{ring_ref->last}, served_ex{ring_ex->last};
        std::thread worker_ref([&] {
            uint64_t next = ring_ref->last + 1;
            ggml_moe_og_rec rec;
            while (!stop_ref.load()) {
                const uint64_t s = ggml_moe_og_poll(ring_ref, next, &rec);
                if (s == 0) { std::this_thread::yield(); continue; }
                ggml_moe_og_rec * out = &ring_ref->rec[s % GGML_MOE_OG_RING];
                lru_ref.serve(rec, out, hx_dev, (uint8_t *) bank_ref->data, EB);
                if (rec.need) { ggml_moe_og_answer(out, s); }
                served_ref.store(s, std::memory_order_release);
                next = s + 1;
            }
        });
        std::thread worker_ex([&] {
            uint64_t next = ring_ex->last + 1;
            ggml_moe_og_rec rec;
            while (!stop_ex.load()) {
                const uint64_t s = ggml_moe_og_poll(ring_ex, next, &rec);
                if (s == 0) { std::this_thread::yield(); continue; }
                ggml_moe_og_rec * out = &ring_ex->rec[s % GGML_MOE_OG_RING];
                lru_ex.serve(rec, out, hx_dev, (uint8_t *) bank_ex->data, EB);
                if (rec.need) { ggml_moe_og_answer(out, s); }
                served_ex.store(s, std::memory_order_release);
                next = s + 1;
            }
        });

        ggml_init_params gp = { 48 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * out_ref = ggml_moe_og_slots(gctx, ids_t, map_ref, ctrl_ref, ring_ref_d, 2, 2, N_SLOTS, N_USED, 5000);
        ggml_set_output(out_ref);
        ggml_cgraph * gf_ref  = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf_ref, out_ref);

        // Use a graph-allocated intermediate copy of ids (ggml_dup) to verify src[3] = ids_keep
        // prevents ggml_gallocr from reusing the IDs buffer during concurrent mixer matmuls.
        ggml_tensor * ids_tmp = ggml_dup(gctx, ids_t);
        ggml_tensor * beg_ex = make_exact_begin(gctx, ids_tmp, map_ex, ctrl_ex, ring_ex_d, 2, 2, N_SLOTS, N_USED, 5000, bank_ex);
        // Simulate mixer + shared expert compute window between BEGIN and WAIT
        ggml_tensor * c0 = ggml_mul_mat(gctx, comp_w, comp_x);
        ggml_tensor * c1 = ggml_mul_mat(gctx, comp_w, c0);
        ggml_tensor * c2 = ggml_mul_mat(gctx, comp_w, c1);
        ggml_tensor * out_ex = make_exact_wait(gctx, beg_ex, map_ex, ctrl_ex, ring_ex_d, 2, 2, N_SLOTS, N_USED, 5000, ids_tmp);
        ggml_set_output(out_ex);
        ggml_cgraph * gf_ex = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf_ex, beg_ex);
        ggml_build_forward_expand(gf_ex, c2);
        ggml_build_forward_expand(gf_ex, out_ex);

        ggml_gallocr_t ga_ref = ggml_gallocr_new(buft);
        ggml_gallocr_t ga_ex  = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga_ref, gf_ref));
        CHECK(ggml_gallocr_alloc_graph(ga_ex,  gf_ex));

        int32_t h_ids[N_USED], got_ref[N_USED], got_ex[N_USED];
        std::vector<uint8_t> b_ref(EB * N_SLOTS), b_ex(EB * N_SLOTS);
        std::vector<int32_t> dm_ref((size_t) N_EXPERT * N_ROWS), dm_ex((size_t) N_EXPERT * N_ROWS);

        for (int round = 0; round < ROUNDS; ++round) {
            make_top10(round, 2, h_ids);
            ggml_backend_tensor_set(ids_t, h_ids, 0, sizeof(h_ids));
            CHECK(ggml_backend_graph_compute(main_b, gf_ref) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out_ref, got_ref, 0, sizeof(got_ref));

            CHECK(ggml_backend_graph_compute(main_b, gf_ex) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out_ex, got_ex, 0, sizeof(got_ex));

            if (ring_ref->error != 0 || ring_ex->error != 0 || memcmp(got_ref, got_ex, sizeof(got_ref)) != 0) {
                fprintf(stderr, "FAIL round %d: err_ref=%llu err_ex=%llu slot mismatch\n",
                        round, (unsigned long long) ring_ref->error, (unsigned long long) ring_ex->error);
                stop_ref = true; stop_ex = true; worker_ref.join(); worker_ex.join();
                return 1;
            }
            // Spot-check bank bytes every 20 rounds and on the last round
            if (round % 20 == 19 || round == ROUNDS - 1) {
                ggml_backend_tensor_get(bank_ref, b_ref.data(), 0, b_ref.size());
                ggml_backend_tensor_get(bank_ex,  b_ex.data(),  0, b_ex.size());
                for (int k = 0; k < N_USED; ++k) {
                    const int s = got_ex[k];
                    const int e = h_ids[k];
                    CHECK(s >= 0 && s < N_SLOTS);
                    CHECK(memcmp(b_ex.data() + (size_t) s * EB, hx + (size_t) (2 * N_EXPERT + e) * EB, EB) == 0);
                    CHECK(memcmp(b_ex.data() + (size_t) s * EB, b_ref.data() + (size_t) s * EB, EB) == 0);
                }
            }
        }
        ggml_backend_synchronize(main_b);
        if (exact_sync) { exact_sync(main_b); }
        while (served_ref.load() < ring_ref->last || served_ex.load() < ring_ex->last) { std::this_thread::yield(); }
        stop_ref = true; stop_ex = true;
        worker_ref.join(); worker_ex.join();

        ggml_backend_tensor_get(map_ref, dm_ref.data(), 0, ggml_nbytes(map_ref));
        ggml_backend_tensor_get(map_ex,  dm_ex.data(),  0, ggml_nbytes(map_ex));
        CHECK(memcmp(dm_ref.data(), dm_ex.data(), ggml_nbytes(map_ref)) == 0);

        CHECK(ring_ref->error == 0 && ring_ex->error == 0);
        CHECK(stats_host->layers_begun == (uint64_t) ROUNDS);
        CHECK(stats_host->cache_hits + stats_host->misses == (uint64_t) ROUNDS * N_USED);
        CHECK(stats_host->misses > 0);
        CHECK(stats_host->exact_hits == stats_host->misses);
        CHECK(stats_host->copied_experts == stats_host->misses);
        CHECK(stats_host->copied_bytes == stats_host->misses * EB);
        CHECK(stats_host->still_missing == 0);
        CHECK(stats_host->errors == 0);
        CHECK(stats_host->ready_before_wait + stats_host->waited_layers == stats_host->layers_with_miss);
        printf("  stats: layers=%llu hits=%llu misses=%llu exact_hits=%llu still_missing=%llu copied=%llu bytes=%llu ready_no_wait=%llu waited=%llu\n",
               (unsigned long long) stats_host->layers_begun,
               (unsigned long long) stats_host->cache_hits,
               (unsigned long long) stats_host->misses,
               (unsigned long long) stats_host->exact_hits,
               (unsigned long long) stats_host->still_missing,
               (unsigned long long) stats_host->copied_experts,
               (unsigned long long) stats_host->copied_bytes,
               (unsigned long long) stats_host->ready_before_wait,
               (unsigned long long) stats_host->waited_layers);

        ggml_gallocr_free(ga_ref); ggml_gallocr_free(ga_ex); ggml_free(gctx);
        ggml_backend_buffer_free(buf_b); ggml_free(ctx_b); ggml_backend_buffer_free(buf_host);
        printf("ok 2: %d mixed rounds bit-exact vs legacy ONEGRAPH, exact_hits=%llu/%llu, copied_bytes==misses*EB, still_missing=0\n",
               ROUNDS, (unsigned long long) stats_host->exact_hits, (unsigned long long) stats_host->misses);
    }

    // -------------------------------------------------------------------------
    // 3. Multi-layer 4-layer chain inside ONE graph with shared bank & cross-layer eviction check
    // -------------------------------------------------------------------------
    {
        printf("3: 4-layer single-graph chain with shared bank & GPU consumer (80 replays)\n");
        const int ROUNDS = 80;
        const int DIM    = 256; // floats per expert row (1024 B/expert, 16B aligned)
        const size_t EB  = DIM * sizeof(float);
        const int SMALL_SLOTS = 24; // tight pooled bank across 4 layers -> heavy cross-layer evictions every step!

        ggml_backend_buffer_t buf_host = ggml_backend_buft_alloc_buffer(host_buft, EB * N_ROWS * N_EXPERT);
        CHECK(buf_host);
        float * hxf = (float *) ggml_backend_buffer_get_base(buf_host);
        uint8_t * hx_dev = (uint8_t *) to_dev(hxf, EB * N_ROWS * N_EXPERT);
        for (int r = 0; r < N_ROWS; ++r) {
            for (int e = 0; e < N_EXPERT; ++e) {
                const float base = (float) (r * 1000 + e) * 0.25f;
                for (int d = 0; d < DIM; ++d) {
                    hxf[((size_t) r * N_EXPERT + e) * DIM + d] = base + (float) d * 0.001f;
                }
            }
        }

        ggml_init_params bp = { 16 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_b = ggml_init(bp);
        ggml_tensor * bank_f = ggml_new_tensor_2d(ctx_b, GGML_TYPE_F32, DIM, SMALL_SLOTS);
        ggml_tensor * ids_l[N_ROWS];
        for (int r = 0; r < N_ROWS; ++r) {
            ids_l[r] = ggml_new_tensor_1d(ctx_b, GGML_TYPE_I32, N_USED);
        }
        ggml_backend_buffer_t buf_b = ggml_backend_alloc_ctx_tensors_from_buft(ctx_b, buft);
        CHECK(buf_b);
        ggml_backend_buffer_clear(buf_b, 0);

        simple_lru lru;
        lru.init(N_ROWS, N_EXPERT, SMALL_SLOTS);
        ggml_backend_tensor_set(map_ex, lru.map.data(), 0, ggml_nbytes(map_ex));
        memset(stats_host, 0, sizeof(*stats_host));

        std::atomic<bool> stop{false};
        std::atomic<uint64_t> served{ring_ex->last};
        std::thread worker([&] {
            uint64_t next = ring_ex->last + 1;
            ggml_moe_og_rec rec;
            while (!stop.load()) {
                const uint64_t s = ggml_moe_og_poll(ring_ex, next, &rec);
                if (s == 0) { std::this_thread::yield(); continue; }
                ggml_moe_og_rec * out = &ring_ex->rec[s % GGML_MOE_OG_RING];
                lru.serve(rec, out, hx_dev, (uint8_t *) bank_f->data, EB);
                if (rec.need) { ggml_moe_og_answer(out, s); }
                served.store(s, std::memory_order_release);
                next = s + 1;
            }
        });

        ggml_init_params gp = { 128 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_tensor * layer_out[N_ROWS] = {};
        for (int r = 0; r < N_ROWS; ++r) {
            ggml_tensor * ids_tmp = ggml_dup(gctx, ids_l[r]);
            ggml_tensor * beg = make_exact_begin(gctx, ids_tmp, map_ex, ctrl_ex, ring_ex_d, r, r, SMALL_SLOTS, N_USED, 5000, bank_f);
            ggml_build_forward_expand(gf, beg);
            // Concurrent compute window
            ggml_tensor * work = ggml_mul_mat(gctx, comp_w, comp_x);
            ggml_build_forward_expand(gf, work);
            ggml_tensor * w = make_exact_wait(gctx, beg, map_ex, ctrl_ex, ring_ex_d, r, r, SMALL_SLOTS, N_USED, 5000, ids_tmp);
            ggml_build_forward_expand(gf, w);
            // GPU consumer reading the bank slots of layer r BEFORE layer r+1's BEGIN can evict them!
            ggml_tensor * gathered = ggml_get_rows(gctx, bank_f, w);
            ggml_set_output(gathered);
            ggml_build_forward_expand(gf, gathered);
            layer_out[r] = gathered;
        }

        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));

        int32_t h_ids[N_ROWS][N_USED];
        std::vector<float> got(DIM * N_USED);
        for (int round = 0; round < ROUNDS; ++round) {
            for (int r = 0; r < N_ROWS; ++r) {
                make_top10(round * 4 + r, r, h_ids[r]);
                ggml_backend_tensor_set(ids_l[r], h_ids[r], 0, sizeof(h_ids[r]));
            }
            CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
            for (int r = 0; r < N_ROWS; ++r) {
                ggml_backend_tensor_get(layer_out[r], got.data(), 0, got.size() * sizeof(float));
                for (int k = 0; k < N_USED; ++k) {
                    const float * ref_p = hxf + ((size_t) r * N_EXPERT + h_ids[r][k]) * DIM;
                    if (memcmp(got.data() + (size_t) k * DIM, ref_p, EB) != 0) {
                        fprintf(stderr, "FAIL multi-layer round %d layer %d k %d expert %d: eviction hazard / wrong bytes!\n",
                                round, r, k, h_ids[r][k]);
                        stop = true; worker.join();
                        return 1;
                    }
                }
            }
        }
        ggml_backend_synchronize(main_b);
        if (exact_sync) { exact_sync(main_b); }
        while (served.load() < ring_ex->last) { std::this_thread::yield(); }
        stop = true; worker.join();

        CHECK(ring_ex->error == 0);
        CHECK(stats_host->layers_begun == (uint64_t) ROUNDS * N_ROWS);
        CHECK(stats_host->exact_hits == stats_host->misses);
        CHECK(stats_host->copied_experts == stats_host->misses);
        CHECK(stats_host->copied_bytes == stats_host->misses * EB);
        CHECK(stats_host->still_missing == 0 && stats_host->errors == 0);

        ggml_gallocr_free(ga); ggml_free(gctx);
        ggml_backend_buffer_free(buf_b); ggml_free(ctx_b); ggml_backend_buffer_free(buf_host);
        printf("ok 3: %d x %d-layer single-graph replays passed with 0 eviction hazards, exact_hits=%llu/%llu\n",
               ROUNDS, N_ROWS, (unsigned long long) stats_host->exact_hits, (unsigned long long) stats_host->misses);
    }

    // -------------------------------------------------------------------------
    // 4. Non-16B-aligned copy size (4,099 bytes/expert)
    // -------------------------------------------------------------------------
    {
        printf("4: non-16B-aligned copy fallback check\n");
        const size_t EB = 4099;
        ggml_backend_buffer_t buf_host = ggml_backend_buft_alloc_buffer(host_buft, EB * N_EXPERT);
        CHECK(buf_host);
        uint8_t * hx = (uint8_t *) ggml_backend_buffer_get_base(buf_host);
        uint8_t * hx_dev = (uint8_t *) to_dev(hx, EB * N_EXPERT);
        for (size_t i = 0; i < EB * N_EXPERT; ++i) { hx[i] = (uint8_t) ((i * 19u + 3u) & 0xffu); }

        ggml_init_params bp = { 2 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_b = ggml_init(bp);
        ggml_tensor * bank = ggml_new_tensor_2d(ctx_b, GGML_TYPE_I8, (int64_t) EB, N_SLOTS);
        ggml_backend_buffer_t buf_b = ggml_backend_alloc_ctx_tensors_from_buft(ctx_b, buft);
        CHECK(buf_b);
        ggml_backend_buffer_clear(buf_b, 0);

        simple_lru lru;
        lru.init(N_ROWS, N_EXPERT, N_SLOTS);
        ggml_backend_tensor_set(map_ex, lru.map.data(), 0, ggml_nbytes(map_ex));
        memset(stats_host, 0, sizeof(*stats_host));

        std::atomic<bool> stop{false};
        std::atomic<uint64_t> served{ring_ex->last};
        std::thread worker([&] {
            uint64_t next = ring_ex->last + 1;
            ggml_moe_og_rec rec;
            while (!stop.load()) {
                const uint64_t s = ggml_moe_og_poll(ring_ex, next, &rec);
                if (s == 0) { std::this_thread::yield(); continue; }
                ggml_moe_og_rec * out = &ring_ex->rec[s % GGML_MOE_OG_RING];
                lru.serve(rec, out, hx_dev, (uint8_t *) bank->data, EB);
                if (rec.need) { ggml_moe_og_answer(out, s); }
                served.store(s, std::memory_order_release);
                next = s + 1;
            }
        });

        ggml_init_params gp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * beg = make_exact_begin(gctx, ids_t, map_ex, ctrl_ex, ring_ex_d, 0, 0, N_SLOTS, N_USED, 5000, bank);
        ggml_tensor * w   = make_exact_wait(gctx, beg, map_ex, ctrl_ex, ring_ex_d, 0, 0, N_SLOTS, N_USED, 5000);
        ggml_cgraph * gf  = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, beg);
        ggml_build_forward_expand(gf, w);
        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));

        int32_t h_ids[N_USED], got_s[N_USED];
        make_top10(11, 0, h_ids);
        ggml_backend_tensor_set(ids_t, h_ids, 0, sizeof(h_ids));
        CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(w, got_s, 0, sizeof(got_s));
        ggml_backend_synchronize(main_b);
        if (exact_sync) { exact_sync(main_b); }
        while (served.load() < ring_ex->last) { std::this_thread::yield(); }
        stop = true; worker.join();

        std::vector<uint8_t> bank_h(EB * N_SLOTS);
        ggml_backend_tensor_get(bank, bank_h.data(), 0, bank_h.size());
        for (int k = 0; k < N_USED; ++k) {
            CHECK(got_s[k] >= 0 && got_s[k] < N_SLOTS);
            CHECK(memcmp(bank_h.data() + (size_t) got_s[k] * EB, hx + (size_t) h_ids[k] * EB, EB) == 0);
        }
        CHECK(stats_host->copied_bytes == (uint64_t) N_USED * EB && stats_host->still_missing == 0);

        ggml_gallocr_free(ga); ggml_free(gctx);
        ggml_backend_buffer_free(buf_b); ggml_free(ctx_b); ggml_backend_buffer_free(buf_host);
        printf("ok 4: non-16B-aligned (%zu B) exact copy verified byte-for-byte\n", EB);
    }

    // -------------------------------------------------------------------------
    // 5. Timeout safety & unjoined BEGIN (graph_end) safety
    // -------------------------------------------------------------------------
    {
        printf("5: timeout & unjoined-BEGIN safety check\n");
        std::vector<int32_t> empty_row(N_EXPERT, EMPTY);
        ggml_backend_tensor_set(map_ex, empty_row.data(), (size_t) 3 * N_EXPERT * sizeof(int32_t), N_EXPERT * sizeof(int32_t));
        memset(stats_host, 0, sizeof(*stats_host));
        ring_ex->error = 0;

        ggml_init_params gp = { 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * beg = make_exact_begin(gctx, ids_t, map_ex, ctrl_ex, ring_ex_d, 3, 3, N_SLOTS, N_USED, 50, dummy_bank);
        ggml_tensor * w   = make_exact_wait(gctx, beg, map_ex, ctrl_ex, ring_ex_d, 3, 3, N_SLOTS, N_USED, 50);
        ggml_cgraph * gf  = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, beg);
        ggml_build_forward_expand(gf, w);
        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));

        int32_t h_ids[N_USED], got_s[N_USED];
        make_top10(99, 3, h_ids);
        ggml_backend_tensor_set(ids_t, h_ids, 0, sizeof(h_ids));
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(w, got_s, 0, sizeof(got_s));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ring_ex->error == ring_ex->last && ring_ex->error != 0);
        CHECK(stats_host->errors == 1 && stats_host->still_missing == N_USED && stats_host->exact_hits == 0);
        for (int k = 0; k < N_USED; ++k) {
            CHECK(got_s[k] >= 0 && got_s[k] < N_SLOTS);
        }
        CHECK(ms >= 45.0 && ms < 2000.0);

        // Unjoined BEGIN graph (all hits on row 0): verifies ggml_cuda_moe_og_exact_graph_end joins cleanly.
        std::vector<int32_t> hit_row(N_EXPERT);
        for (int e = 0; e < N_EXPERT; ++e) { hit_row[e] = e % N_SLOTS; }
        ggml_backend_tensor_set(map_ex, hit_row.data(), 0, N_EXPERT * sizeof(int32_t));
        ggml_tensor * beg_only = make_exact_begin(gctx, ids_t, map_ex, ctrl_ex, ring_ex_d, 0, 0, N_SLOTS, N_USED, 500, dummy_bank);
        ggml_cgraph * gf_only  = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf_only, beg_only);
        ggml_gallocr_t ga_only = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga_only, gf_only));
        for (int r = 0; r < 5; ++r) {
            CHECK(ggml_backend_graph_compute(main_b, gf_only) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_synchronize(main_b);
        if (exact_sync) { exact_sync(main_b); }

        ggml_gallocr_free(ga_only); ggml_gallocr_free(ga); ggml_free(gctx);
        printf("ok 5: timeout after %.1f ms (still_missing=%llu, slots in range) & unjoined-BEGIN graph_end clean\n",
               ms, (unsigned long long) stats_host->still_missing);
    }

    // -------------------------------------------------------------------------
    // 6. Projection-level pipelining (Section 7.3): WAIT_UP before up consumer, WAIT_DOWN before down consumer
    // -------------------------------------------------------------------------
    {
        printf("6: projection-level pipelining (WAIT_UP -> up_exps -> WAIT_DOWN -> down_exps, 100 rounds)\n");
        const int ROUNDS  = 100;
        const int DIM_UP  = 4096; // 16 KiB per expert up slice (16B aligned)
        const int DIM_DN  = 4096; // 16 KiB per expert down slice (16B aligned)
        const size_t EB_UP = DIM_UP * sizeof(float);
        const size_t EB_DN = DIM_DN * sizeof(float);

        ggml_backend_buffer_t buf_h_up = ggml_backend_buft_alloc_buffer(host_buft, EB_UP * N_EXPERT);
        ggml_backend_buffer_t buf_h_dn = ggml_backend_buft_alloc_buffer(host_buft, EB_DN * N_EXPERT);
        CHECK(buf_h_up && buf_h_dn);
        float * hx_up = (float *) ggml_backend_buffer_get_base(buf_h_up);
        float * hx_dn = (float *) ggml_backend_buffer_get_base(buf_h_dn);
        uint8_t * hx_up_dev = (uint8_t *) to_dev(hx_up, EB_UP * N_EXPERT);
        uint8_t * hx_dn_dev = (uint8_t *) to_dev(hx_dn, EB_DN * N_EXPERT);
        for (int e = 0; e < N_EXPERT; ++e) {
            const float bu = (float) (e + 1) * 0.5f;
            const float bd = (float) (e + 1) * -0.25f;
            for (int d = 0; d < DIM_UP; ++d) {
                hx_up[(size_t) e * DIM_UP + d] = bu + (float) (d & 63) * 0.001f;
            }
            for (int d = 0; d < DIM_DN; ++d) {
                hx_dn[(size_t) e * DIM_DN + d] = bd - (float) (d & 63) * 0.002f;
            }
        }

        ggml_init_params bp = { 8 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_b = ggml_init(bp);
        ggml_tensor * up_bank = ggml_new_tensor_2d(ctx_b, GGML_TYPE_F32, DIM_UP, N_SLOTS);
        ggml_tensor * dn_bank = ggml_new_tensor_2d(ctx_b, GGML_TYPE_F32, DIM_DN, N_SLOTS);
        ggml_backend_buffer_t buf_b = ggml_backend_alloc_ctx_tensors_from_buft(ctx_b, buft);
        CHECK(buf_b);
        ggml_backend_buffer_clear(buf_b, 0);

        simple_lru lru;
        lru.init(N_ROWS, N_EXPERT, N_SLOTS);
        ggml_backend_tensor_set(map_ex, lru.map.data(), 0, ggml_nbytes(map_ex));
        memset(stats_host, 0, sizeof(*stats_host));
        ring_ex->error = 0;

        std::atomic<bool> stop{false};
        std::atomic<uint64_t> served{ring_ex->last};
        std::thread worker([&] {
            uint64_t next = ring_ex->last + 1;
            ggml_moe_og_rec rec;
            while (!stop.load()) {
                const uint64_t s = ggml_moe_og_poll(ring_ex, next, &rec);
                if (s == 0) { std::this_thread::yield(); continue; }
                ggml_moe_og_rec * out = &ring_ex->rec[s % GGML_MOE_OG_RING];
                lru.serve_two_proj(rec, out,
                        hx_up_dev, (uint8_t *) up_bank->data, EB_UP,
                        hx_dn_dev, (uint8_t *) dn_bank->data, EB_DN);
                if (rec.need) { ggml_moe_og_answer(out, s); }
                served.store(s, std::memory_order_release);
                next = s + 1;
            }
        });

        ggml_init_params gp = { 48 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * ids_tmp = ggml_dup(gctx, ids_t);
        ggml_tensor * beg     = make_exact_begin(gctx, ids_tmp, map_ex, ctrl_ex, ring_ex_d, 0, 0, N_SLOTS, N_USED, 5000, dn_bank, up_bank, /*proj_pipe=*/true);
        ggml_tensor * c0      = ggml_mul_mat(gctx, comp_w, comp_x);
        ggml_tensor * w_up    = make_exact_wait_up(gctx, beg, map_ex, ctrl_ex, ring_ex_d, 0, 0, N_SLOTS, N_USED, 5000, ids_tmp);
        ggml_tensor * up_rows = ggml_get_rows(gctx, up_bank, w_up);
        ggml_tensor * c1      = ggml_mul_mat(gctx, comp_w, c0);
        ggml_tensor * w_dn    = make_exact_wait_down(gctx, w_up, map_ex, ctrl_ex, ring_ex_d, 0, 0, N_SLOTS, N_USED, 5000);
        ggml_tensor * dn_rows = ggml_get_rows(gctx, dn_bank, w_dn);
        ggml_set_output(w_up);
        ggml_set_output(up_rows);
        ggml_set_output(w_dn);
        ggml_set_output(dn_rows);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, beg);
        ggml_build_forward_expand(gf, c0);
        ggml_build_forward_expand(gf, w_up);
        ggml_build_forward_expand(gf, up_rows);
        ggml_build_forward_expand(gf, c1);
        ggml_build_forward_expand(gf, w_dn);
        ggml_build_forward_expand(gf, dn_rows);

        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));

        int32_t h_ids[N_USED], got_wu[N_USED], got_wd[N_USED];
        std::vector<float> got_up(DIM_UP * N_USED), got_dn(DIM_DN * N_USED);
        for (int round = 0; round < ROUNDS; ++round) {
            make_top10(round + 500, 0, h_ids);
            ggml_backend_tensor_set(ids_t, h_ids, 0, sizeof(h_ids));
            CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(w_up, got_wu, 0, sizeof(got_wu));
            ggml_backend_tensor_get(w_dn, got_wd, 0, sizeof(got_wd));
            ggml_backend_tensor_get(up_rows, got_up.data(), 0, got_up.size() * sizeof(float));
            ggml_backend_tensor_get(dn_rows, got_dn.data(), 0, got_dn.size() * sizeof(float));
            if (memcmp(got_wu, got_wd, sizeof(got_wu)) != 0) {
                fprintf(stderr, "FAIL test 6 round %d: WAIT_UP and WAIT_DOWN slot mismatch\n", round);
                stop = true; worker.join();
                return 1;
            }
            for (int k = 0; k < N_USED; ++k) {
                const int e = h_ids[k];
                if (memcmp(got_up.data() + (size_t) k * DIM_UP, hx_up + (size_t) e * DIM_UP, EB_UP) != 0 ||
                    memcmp(got_dn.data() + (size_t) k * DIM_DN, hx_dn + (size_t) e * DIM_DN, EB_DN) != 0) {
                    fprintf(stderr, "FAIL test 6 round %d k %d expert %d: projection slice corruption!\n", round, k, e);
                    stop = true; worker.join();
                    return 1;
                }
            }
        }
        ggml_backend_synchronize(main_b);
        if (exact_sync) { exact_sync(main_b); }
        while (served.load() < ring_ex->last) { std::this_thread::yield(); }
        stop = true; worker.join();

        CHECK(ring_ex->error == 0);
        CHECK(stats_host->layers_begun == (uint64_t) ROUNDS);
        CHECK(stats_host->misses > 0);
        CHECK(stats_host->exact_hits == stats_host->misses);
        CHECK(stats_host->copied_experts == stats_host->misses);
        CHECK(stats_host->copied_bytes == stats_host->misses * (EB_UP + EB_DN));
        CHECK(stats_host->still_missing == 0 && stats_host->errors == 0);
        CHECK(stats_host->up_ready_before_wait + stats_host->up_waited_layers == stats_host->layers_with_miss);
        CHECK(stats_host->ready_before_wait + stats_host->waited_layers == stats_host->layers_with_miss);
        printf("  stats: misses=%llu exact_hits=%llu copied_bytes=%llu up_ready=%llu/%llu full_ready=%llu/%llu\n",
               (unsigned long long) stats_host->misses,
               (unsigned long long) stats_host->exact_hits,
               (unsigned long long) stats_host->copied_bytes,
               (unsigned long long) stats_host->up_ready_before_wait,
               (unsigned long long) stats_host->layers_with_miss,
               (unsigned long long) stats_host->ready_before_wait,
               (unsigned long long) stats_host->layers_with_miss);

        ggml_gallocr_free(ga); ggml_free(gctx);
        ggml_backend_buffer_free(buf_b); ggml_free(ctx_b);
        ggml_backend_buffer_free(buf_h_up); ggml_backend_buffer_free(buf_h_dn);
        printf("ok 6: %d projection-pipelined rounds bit-exact (0 duplicate/skipped bytes, up_ready=%llu/%llu)\n",
               ROUNDS, (unsigned long long) stats_host->up_ready_before_wait, (unsigned long long) stats_host->layers_with_miss);
    }

    // -------------------------------------------------------------------------
    // 7. Verify-aware MTP multi-row admission (Section 9): 3-row x top-10 = 30 IDs
    // -------------------------------------------------------------------------
    {
        printf("7: verify-aware MTP multi-row admission (3 rows x top-10, temporary staging, 0 spec eviction)\n");
        const int V_ROWS    = 3;
        const int V_NIDS    = V_ROWS * N_USED; // 30 IDs (<= 64)
        const int V_SLOTS   = 32;              // permanent cache slots
        const int V_STAGE   = 24;              // temporary staging slots [32..55]
        const int DIM       = 1024;            // 4 KiB/expert (16B aligned)
        const size_t EB     = DIM * sizeof(float);

        ggml_backend_buffer_t buf_host = ggml_backend_buft_alloc_buffer(host_buft, EB * N_EXPERT);
        CHECK(buf_host);
        float * hxf = (float *) ggml_backend_buffer_get_base(buf_host);
        uint8_t * hx_dev = (uint8_t *) to_dev(hxf, EB * N_EXPERT);
        for (int e = 0; e < N_EXPERT; ++e) {
            const float base = (float) (e + 1) * 0.125f;
            for (int d = 0; d < DIM; ++d) {
                hxf[(size_t) e * DIM + d] = base + (float) (d & 31) * 0.003f;
            }
        }

        ggml_init_params bp = { 8 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_b = ggml_init(bp);
        // Unified bank with permanent slots [0..V_SLOTS) + temporary staging slots [V_SLOTS..V_SLOTS+V_STAGE)
        ggml_tensor * v_bank = ggml_new_tensor_2d(ctx_b, GGML_TYPE_F32, DIM, V_SLOTS + V_STAGE);
        ggml_tensor * v_ids  = ggml_new_tensor_1d(ctx_b, GGML_TYPE_I32, V_NIDS);
        ggml_backend_buffer_t buf_b = ggml_backend_alloc_ctx_tensors_from_buft(ctx_b, buft);
        CHECK(buf_b);
        ggml_backend_buffer_clear(buf_b, 0);

        simple_lru lru;
        lru.init(N_ROWS, N_EXPERT, V_SLOTS);
        // Pre-populate permanent slots 0..V_SLOTS-1 with experts 0..V_SLOTS-1 on row 0
        for (int s = 0; s < V_SLOTS; ++s) {
            lru.key_of[s] = s;
            lru.map[s]    = s;
            ggml_backend_tensor_set(v_bank, hxf + (size_t) s * DIM, (size_t) s * EB, EB);
        }
        ggml_backend_tensor_set(map_ex, lru.map.data(), 0, ggml_nbytes(map_ex));
        ring_ex->error      = 0;
        ext_ex->vstage_slots = (uint64_t) V_STAGE;

        simple_lru::verify_counts vc;
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> served{ring_ex->last};
        std::atomic<bool> bad_flags{false};
        std::thread worker([&] {
            uint64_t next = ring_ex->last + 1;
            ggml_moe_og_rec rec;
            ggml_moe_og_rec_ext rec_ext;
            while (!stop.load()) {
                const uint64_t s = ggml_moe_og_poll_ext(ring_ex, ext_ex, next, &rec, &rec_ext);
                if (s == 0) { std::this_thread::yield(); continue; }
                if ((rec_ext.flags & GGML_MOE_OG_REC_VERIFY) == 0) {
                    bad_flags.store(true);
                }
                ggml_moe_og_rec     * out     = &ring_ex->rec[s % GGML_MOE_OG_RING];
                ggml_moe_og_rec_ext * out_ext = &ext_ex->rec[s % GGML_MOE_OG_RING];
                lru.serve_verify(rec, out, out_ext, V_STAGE, hx_dev, (uint8_t *) v_bank->data, EB, vc);
                if (rec.need) { ggml_moe_og_answer(out, s); }
                served.store(s, std::memory_order_release);
                next = s + 1;
            }
        });

        ggml_init_params gp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * v_slots = make_exact_verify(gctx, v_ids, map_ex, ctrl_ex, ring_ex_d, 0, 0, V_SLOTS, N_USED, 5000, v_bank);
        ggml_tensor * v_rows  = ggml_get_rows(gctx, v_bank, v_slots);
        ggml_set_output(v_slots);
        ggml_set_output(v_rows);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, v_slots);
        ggml_build_forward_expand(gf, v_rows);
        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));

        std::vector<int32_t> dm_before((size_t) N_EXPERT * N_ROWS), dm_after((size_t) N_EXPERT * N_ROWS);
        std::vector<float> got_rows((size_t) V_NIDS * DIM);
        int32_t h_vids[V_NIDS], got_s[V_NIDS];

        // 7a: Row 0 all hits (0..9); Row 1 has 5 passive hits (10..14) + 5 spec-only misses (100..104);
        //     Row 2 has 5 passive hits (15..19) + 5 spec-only misses (200..204).
        //     Must produce ZERO permanent evictions and ZERO device map mutations!
        ggml_backend_tensor_get(map_ex, dm_before.data(), 0, ggml_nbytes(map_ex));
        for (int k = 0; k < N_USED; ++k) { h_vids[k] = k; }
        for (int k = 0; k < 5; ++k) {
            h_vids[10 + k] = 10 + k;
            h_vids[15 + k] = 100 + k;
            h_vids[20 + k] = 15 + k;
            h_vids[25 + k] = 200 + k;
        }
        ggml_backend_tensor_set(v_ids, h_vids, 0, sizeof(h_vids));
        CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(v_slots, got_s, 0, sizeof(got_s));
        ggml_backend_tensor_get(v_rows, got_rows.data(), 0, got_rows.size() * sizeof(float));
        ggml_backend_tensor_get(map_ex, dm_after.data(), 0, ggml_nbytes(map_ex));
        CHECK(memcmp(dm_before.data(), dm_after.data(), ggml_nbytes(map_ex)) == 0);
        for (int i = 0; i < V_NIDS; ++i) {
            const int e = h_vids[i];
            if (e >= 100) {
                CHECK(got_s[i] >= V_SLOTS && got_s[i] < V_SLOTS + V_STAGE);
            } else {
                CHECK(got_s[i] >= 0 && got_s[i] < V_SLOTS);
            }
            CHECK(memcmp(got_rows.data() + (size_t) i * DIM, hxf + (size_t) e * DIM, EB) == 0);
        }
        // Passive hits 10..19 must NOT have been touched in LRU order (slot 10 stays at front after 0..9 moved to back)
        while (served.load(std::memory_order_acquire) < ring_ex->last) { std::this_thread::yield(); }
        CHECK(lru.order.front() == 10);
        CHECK(vc.staged_spec == 10 && vc.admit_row0 == 0 && vc.admit_reuse == 0 && vc.hits_passive == 10 && vc.clock == 1);

        // 7b: 40 mixed rounds: guaranteed row-0 misses + multi-row reused spec misses + single-row spec misses
        for (int round = 0; round < 40; ++round) {
            const int r0_miss  = 300 + round * 2;     // guaranteed row-0 miss -> permanent admission
            const int reuse_m  = 300 + round * 2 + 1; // reused in row 1 & row 2 -> permanent admission
            const int spec1_m  = 400 + (round % 40);  // row-1-only spec miss -> staged
            const int spec2_m  = 450 + (round % 40);  // row-2-only spec miss -> staged
            // Row 0: 8 hits (0..7) + 2 misses (r0_miss, and 8)
            for (int k = 0; k < 9; ++k) { h_vids[k] = k; }
            h_vids[9] = r0_miss;
            // Row 1: 8 hits + reuse_m + spec1_m
            for (int k = 0; k < 8; ++k) { h_vids[10 + k] = k; }
            h_vids[18] = reuse_m;
            h_vids[19] = spec1_m;
            // Row 2: 8 hits + reuse_m + spec2_m
            for (int k = 0; k < 8; ++k) { h_vids[20 + k] = k; }
            h_vids[28] = reuse_m;
            h_vids[29] = spec2_m;

            ggml_backend_tensor_set(v_ids, h_vids, 0, sizeof(h_vids));
            CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(v_slots, got_s, 0, sizeof(got_s));
            ggml_backend_tensor_get(v_rows, got_rows.data(), 0, got_rows.size() * sizeof(float));

            // Row-0 miss & multi-row reused miss must receive permanent slots < V_SLOTS (and reused gets SAME slot)
            CHECK(got_s[9] >= 0 && got_s[9] < V_SLOTS);
            CHECK(got_s[18] >= 0 && got_s[18] < V_SLOTS && got_s[18] == got_s[28]);
            // Single-row spec-only misses must receive distinct temporary staging slots >= V_SLOTS
            CHECK(got_s[19] >= V_SLOTS && got_s[19] < V_SLOTS + V_STAGE);
            CHECK(got_s[29] >= V_SLOTS && got_s[29] < V_SLOTS + V_STAGE && got_s[19] != got_s[29]);
            for (int i = 0; i < V_NIDS; ++i) {
                const int e = h_vids[i];
                if (memcmp(got_rows.data() + (size_t) i * DIM, hxf + (size_t) e * DIM, EB) != 0) {
                    fprintf(stderr, "FAIL test 7b round %d pos %d expert %d slot %d: wrong bytes!\n",
                            round, i, e, got_s[i]);
                    stop = true; worker.join();
                    return 1;
                }
            }
        }

        // 7c: All-hit verify round (rec.need == 0 fast path)
        for (int i = 0; i < V_NIDS; ++i) { h_vids[i] = i % 8; }
        ggml_backend_tensor_set(v_ids, h_vids, 0, sizeof(h_vids));
        CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(v_rows, got_rows.data(), 0, got_rows.size() * sizeof(float));
        for (int i = 0; i < V_NIDS; ++i) {
            CHECK(memcmp(got_rows.data() + (size_t) i * DIM, hxf + (size_t) (i % 8) * DIM, EB) == 0);
        }

        ggml_backend_synchronize(main_b);
        while (served.load() < ring_ex->last) { std::this_thread::yield(); }
        stop = true; worker.join();

        ggml_backend_tensor_get(map_ex, dm_after.data(), 0, ggml_nbytes(map_ex));
        CHECK(!bad_flags.load());
        CHECK(ring_ex->error == 0);
        CHECK(memcmp(dm_after.data(), lru.map.data(), ggml_nbytes(map_ex)) == 0);
        // Single-row spec-only experts 100..104, 200..204, 400..489 must NEVER have entered permanent map!
        for (int e = 400; e < 490; ++e) {
            CHECK(dm_after[e] == V_SLOTS);
        }
        CHECK(vc.lookups == 42 && vc.clock == 42);
        CHECK(vc.admit_row0 == 40 && vc.admit_reuse == 40 && vc.staged_spec == 90 && vc.stage_overflow == 0);
        ext_ex->vstage_slots = 0;

        ggml_gallocr_free(ga); ggml_free(gctx);
        ggml_backend_buffer_free(buf_b); ggml_free(ctx_b); ggml_backend_buffer_free(buf_host);
        printf("ok 7: 42 verify rounds bit-exact (admit_row0=%llu admit_reuse=%llu staged_spec=%llu overflow=0, 0 spec evictions, clock=42)\n",
               (unsigned long long) vc.admit_row0, (unsigned long long) vc.admit_reuse, (unsigned long long) vc.staged_spec);
    }

    v2_unbind(ring_ex_d);
    ggml_backend_buffer_free(buf_w);
    ggml_backend_buffer_free(buf_stats);
    ggml_backend_buffer_free(buf_ext_ex);
    ggml_backend_buffer_free(buf_ring_ex);
    ggml_backend_buffer_free(buf_ring_ref);
    ggml_free(ctx_w);
    ggml_backend_free(main_b);
    printf("PASS test-moe-og-exact\n");
    return 0;
}
