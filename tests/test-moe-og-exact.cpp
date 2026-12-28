// Production GPU verification suite for exact router-first overlapped MoE miss copy (LLAMA_NANO_EXACT_PF=1).
// Uses ONLY production builders (llama_moe_og_exact_build_*), production host worker (llama_moe_og),
// production ClassLRU planner/reconciliation (moe_cache_lru), and production scheduler splits (ggml_backend_sched)
// against an independent accepted-only reference.
//
// Requires an actual CUDA GPU (fails non-zero if unavailable; NEVER silently skips).
//
// Coverage:
//   1. Blocker #8 bidirectional protocol handshake (proto_info_v2, host_alias_v2 rejection matrix) +
//      Should-Fix #2 backend supports_op negative validation (64B ctrl, strided map, OOB row, alignment, divisibility, mode).
//   2. Production N=1 whole-expert overlap vs legacy demand ONEGRAPH (200 rounds, captured replay proof via
//      candidate-only ggml_cuda_graph_replay_count, PROFILE=0 zero arrival-marker check + PROFILE=1 timing check).
//   3. Multi-layer 4-layer single-graph chain with pooled evictions & 5x ring wrap (320 records, captured replay).
//   4. Projection-level pipelining (WAIT_UP -> up consumer + concurrent compute -> WAIT_DOWN -> down consumer,
//      100 rounds, captured replay, PROFILE=1) + non-16B-aligned tail copy parity (4,099 B/expert).
//   5. Blocker #4 forced scheduler splits: independent Test 5a (cut ONLY after BEGIN) and Test 5b (cut ONLY
//      after WAIT_UP) using real {CUDA, CPU} ggml_backend_sched with demonstrated captured replay counts.
//   6. Blocker #2/#3 GPU fault-injection & timeout safety with race-free RAII fault_worker_guard:
//      up-only, dup-up, trunc-dn, wrong-slot, live-hit collision, missing pooled eviction, swapped sources,
//      duplicate wire keys, verify faults, and 50 ms timeout.
//   7. Blocker #7 production acceptance-aware MTP verify parity on GPU vs independent accepted-only reference:
//      A-vs-B victim test, widths 2..6 with 30 & 50 staging slots, 0/partial/full acceptance, duplicate routes,
//      GPU bank byte parity, dev_map parity, and eager/captured replay assertions.
//   8. Two independent CUDA contexts on one GPU (B4/S4 context isolation & clean teardown).
//   9. Should-Fix #2 real production llama_moe_cache + native GGML_TYPE_MXFP4 MUL_MAT_ID integration fixture
//      (real in-memory 2-layer LLM_ARCH_NEMOCHONK model, C-off vs whole-expert vs proj-pipe + real verify API).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-moe-onegraph.h"
#include "llama-context.h"
#include "llama-moe-cache-lru.h"
#include "llama-moe-og-exact.h"
#include "llama-moe-onegraph.h"
#include "test-moe-og-nemochonk-fixture.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

static void set_env_var(const char * k, const char * v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
#endif
}

// Deterministic zipf-like top-10 distinct expert generator (~70-85% hit rate on 25% cache).
static void make_top10(int round, int row, int n_expert, int n_used, int32_t * dst) {
    uint64_t h = (uint64_t) (round + 1) * 0x9e3779b97f4a7c15ULL ^ ((uint64_t) (row + 7) * 0xbf58476d1ce4e5b9ULL);
    auto next_u32 = [&]() -> uint32_t {
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27; h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        return (uint32_t) h;
    };
    int k = 0;
    while (k < n_used) {
        const uint32_t r = next_u32();
        int e = (r % 100u < 75u) ? (int) (r % (uint32_t) std::min(96, n_expert)) : (int) (r % (uint32_t) n_expert);
        bool dup = false;
        for (int j = 0; j < k; ++j) {
            if (dst[j] == e) { dup = true; break; }
        }
        if (!dup) {
            dst[k++] = e;
        }
    }
}

static float expert_val(int proj, int row, int e, int d) {
    return (float) ((proj + 1) * 100000 + row * 10000 + e * 13 + (d % 97)) * 0.01f;
}

// Race-free RAII worker guard for low-level GPU fault-injection tests:
// snapshots next0 = ring->last + 1 BEFORE launching std::thread, bounds all completion waits, and always joins.
struct fault_worker_guard {
    std::atomic<bool>     stop{false};
    std::atomic<uint64_t> served{0};
    std::thread           th;

    template <typename Fn>
    fault_worker_guard(ggml_moe_og_ring * ring, ggml_moe_og_exact_ext * ext, Fn fn) {
        const uint64_t last0 = ggml_moe_og_load_acq(&ring->last);
        const uint64_t next0 = last0 + 1ULL;
        served.store(last0, std::memory_order_release);
        th = std::thread([this, ring, ext, next0, fn = std::move(fn)]() mutable {
            uint64_t next = next0;
            ggml_moe_og_rec rec = {};
            ggml_moe_og_rec_ext rec_ext = {};
            while (!stop.load(std::memory_order_acquire)) {
                const uint64_t s = ggml_moe_og_poll_ext(ring, ext, next, &rec, &rec_ext);
                if (s == 0) {
                    std::this_thread::yield();
                    continue;
                }
                ggml_moe_og_rec     * out     = &ring->rec[s % GGML_MOE_OG_RING];
                ggml_moe_og_rec_ext * out_ext = ext ? &ext->rec[s % GGML_MOE_OG_RING] : nullptr;
                fn(s, rec, rec_ext, out, out_ext);
                if (rec.need) {
                    ggml_moe_og_answer(out, s);
                }
                served.store(s, std::memory_order_release);
                next = s + 1ULL;
            }
        });
    }

    bool wait_served(uint64_t target, int timeout_ms = 5000) const {
        const auto t0 = std::chrono::steady_clock::now();
        while (served.load(std::memory_order_acquire) < target) {
            if (std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count() > timeout_ms) {
                return false;
            }
            std::this_thread::yield();
        }
        return true;
    }

    void join() {
        stop.store(true, std::memory_order_release);
        if (th.joinable()) {
            th.join();
        }
    }

    ~fault_worker_guard() { join(); }
};

// Production cache + llama_moe_og harness (REAL moe_cache_lru + REAL llama_moe_og worker + REAL layer_geoms).
struct prod_cache_harness {
    struct verify_step_rec {
        int32_t ci           = -1;
        int32_t n_rows       = 0;
        int32_t n_guaranteed = 1;
        int32_t n_used       = 0;
        int32_t skip         = 0;
        int32_t ids[GGML_MOE_OG_MAX_IDS] = {};
    };

    int32_t n_rows   = 0;
    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t n_vstage = 0;
    int32_t n_proj   = 0;
    size_t  eb[2]    = {};

    moe_cache_lru                     lru;
    std::vector<std::vector<int32_t>> slot_maps;
    moe_cache_lru::policy_snapshot    verify_pre_snap;
    std::vector<verify_step_rec>      pending_steps;

    ggml_backend_buffer_t buf_host[2]  = {};
    uint8_t             * host_ptr[2]  = {};
    ggml_context        * ctx_banks    = nullptr;
    ggml_backend_buffer_t buf_banks    = nullptr;
    ggml_tensor         * banks[2]     = {}; // [0] = down_bank, [1] = up_bank (optional)
    std::unique_ptr<llama_moe_og> og;

    bool init(ggml_backend_t be, ggml_backend_buffer_type_t buft, ggml_backend_buffer_type_t host_buft,
              int32_t rows, int32_t experts, int32_t slots, int32_t vstage,
              int32_t projs, const int32_t * dims_f32, const size_t * raw_bytes_override,
              bool enable_exact_pf) {
        n_rows   = rows;
        n_expert = experts;
        n_slots  = slots;
        n_vstage = vstage;
        n_proj   = projs;

        lru.init(n_rows, n_expert, n_slots);
        slot_maps.assign(n_rows, std::vector<int32_t>(n_expert, lru.empty));
        for (int32_t r = 0; r < n_rows; ++r) {
            lru.slot_map[r] = slot_maps[r].data();
        }

        ggml_init_params bp = { 8 * ggml_tensor_overhead(), nullptr, true };
        ctx_banks = ggml_init(bp);
        if (!ctx_banks) {
            return false;
        }
        std::vector<std::pair<void *, size_t>> pins;
        for (int32_t p = 0; p < n_proj; ++p) {
            if (raw_bytes_override && raw_bytes_override[p] > 0) {
                eb[p] = raw_bytes_override[p];
                banks[p] = ggml_new_tensor_2d(ctx_banks, GGML_TYPE_I8, (int64_t) eb[p], n_slots + n_vstage);
            } else {
                eb[p] = (size_t) dims_f32[p] * sizeof(float);
                banks[p] = ggml_new_tensor_2d(ctx_banks, GGML_TYPE_F32, dims_f32[p], n_slots + n_vstage);
            }
            const size_t hbytes = (size_t) n_rows * (size_t) n_expert * eb[p];
            buf_host[p] = ggml_backend_buft_alloc_buffer(host_buft, hbytes);
            if (!buf_host[p]) {
                return false;
            }
            host_ptr[p] = (uint8_t *) ggml_backend_buffer_get_base(buf_host[p]);
            if (raw_bytes_override && raw_bytes_override[p] > 0) {
                for (int32_t r = 0; r < n_rows; ++r) {
                    for (int32_t e = 0; e < n_expert; ++e) {
                        uint8_t * dst = host_ptr[p] + ((size_t) r * n_expert + e) * eb[p];
                        for (size_t b = 0; b < eb[p]; ++b) {
                            dst[b] = (uint8_t) ((p * 53 + r * 29 + e * 37 + b * 17 + 7) & 0xffu);
                        }
                    }
                }
            } else {
                auto * hf = (float *) host_ptr[p];
                for (int32_t r = 0; r < n_rows; ++r) {
                    for (int32_t e = 0; e < n_expert; ++e) {
                        for (int32_t d = 0; d < dims_f32[p]; ++d) {
                            hf[((size_t) r * n_expert + e) * dims_f32[p] + d] = expert_val(p, r, e, d);
                        }
                    }
                }
            }
            pins.emplace_back(host_ptr[p], hbytes);
        }

        buf_banks = ggml_backend_alloc_ctx_tensors_from_buft(ctx_banks, buft);
        if (!buf_banks) {
            return false;
        }
        ggml_backend_buffer_clear(buf_banks, 0);

        auto serve_cb = [this](const ggml_moe_og_rec & rec, std::vector<ggml_moe_og_copy> & copies,
                               std::vector<std::pair<int32_t, int32_t>> & upd, ggml_moe_og_cs_slot *) -> int {
            std::vector<moe_cache_lru::fill> fills, cpu;
            size_t n_hit = 0;
            auto no_cpu = [](size_t) { return (size_t) 0; };
            const int64_t n_tok = rec.n_used > 0 ? rec.n_ids / rec.n_used : 1;
            if (!lru.plan(rec.row, rec.ids, (size_t) rec.n_ids, n_tok, rec.n_used, 0, no_cpu,
                          fills, cpu, n_hit, /*advance=*/true, 0, &upd)) {
                return 0;
            }
            for (int32_t p = 0; p < n_proj; ++p) {
                const uint8_t * hrow = host_ptr[p] + (size_t) rec.row * n_expert * eb[p];
                const uint8_t * bptr = (const uint8_t *) banks[p]->data;
                for (size_t i = 0; i < fills.size();) {
                    size_t n = 1;
                    while (i + n < fills.size() &&
                            fills[i + n].expert == fills[i].expert + (int32_t) n &&
                            fills[i + n].slot == fills[i].slot + (int32_t) n) {
                        n++;
                    }
                    copies.push_back({
                        (uint64_t) (uintptr_t) (hrow + (size_t) fills[i].expert * eb[p]),
                        (uint64_t) (uintptr_t) (bptr + (size_t) fills[i].slot   * eb[p]),
                        (uint64_t) (n * eb[p]),
                    });
                    i += n;
                }
            }
            return fills.empty() ? 0 : 1;
        };

        auto snap_cb = [this](int32_t * table) {
            for (int32_t r = 0; r < n_rows; ++r) {
                memcpy(table + (size_t) r * n_expert, slot_maps[r].data(), (size_t) n_expert * sizeof(int32_t));
            }
        };

        og.reset(llama_moe_og::create(be, buft, n_expert, n_rows, pins, serve_cb, snap_cb,
                /*mode_val=*/1, /*pf_k=*/0, /*pf_budget=*/0, /*pre_pinned=*/true, enable_exact_pf));
        if (!og) {
            return false;
        }
        if (enable_exact_pf && !og->exact_pf_active()) {
            return false;
        }

        std::vector<llama_moe_og_layer_geom> geoms(n_rows);
        const uint64_t row_mask = (n_rows < 64) ? ((1ULL << n_rows) - 1ULL) : ~0ULL;
        for (int32_t r = 0; r < n_rows; ++r) {
            geoms[r].n_proj = n_proj;
            geoms[r].group_row_mask[0] = row_mask;
            for (int32_t p = 0; p < n_proj; ++p) {
                geoms[r].proj[p].bank_base     = (uint64_t) (uintptr_t) banks[p]->data;
                geoms[r].proj[p].bank_stride   = (uint64_t) eb[p];
                geoms[r].proj[p].max_slots     = n_slots + n_vstage;
                geoms[r].proj[p].host_base     = (uint64_t) (uintptr_t) (host_ptr[p] + (size_t) r * n_expert * eb[p]);
                geoms[r].proj[p].host_stride   = (uint64_t) eb[p];
                geoms[r].proj[p].host_bytes    = (uint64_t) ((size_t) n_expert * eb[p]);
                geoms[r].proj[p].bank_slot_idx = (p == 0) ? 0 : 1;
                geoms[r].proj[p].is_down       = (p == 0);
            }
        }
        og->set_layer_geoms(std::move(geoms), true);

        if (enable_exact_pf && n_vstage > 0) {
            og->set_verify_serve(n_vstage,
                [this](const ggml_moe_og_rec & rec, int32_t n_guaranteed,
                       int32_t n_skip_prefix, bool is_replay,
                       std::vector<ggml_moe_og_copy> & copies,
                       std::vector<std::pair<int32_t, int32_t>> & upd,
                       int32_t * out_slots, int32_t & has_out_slots,
                       llama_moe_og_verify_stats * vstats) -> int {
                    has_out_slots = 0;
                    const bool had_snap = verify_pre_snap.valid;
                    if (!had_snap) {
                        lru.save_policy_snapshot(verify_pre_snap);
                    }
                    std::vector<moe_cache_lru::fill> fills;
                    size_t n_hit = 0;
                    const int32_t nrows_b = rec.n_used > 0 ? rec.n_ids / rec.n_used : 1;
                    const int32_t n_skip  = std::clamp(n_skip_prefix, 0, nrows_b);
                    const int32_t n_guar  = n_guaranteed > 0 ? std::min(n_guaranteed, nrows_b - n_skip) : 1;
                    if (!lru.plan_verify(rec.row, rec.ids, rec.n_ids, rec.n_used, n_guar, n_vstage,
                                         fills, out_slots, n_hit, &upd, vstats, n_skip, is_replay)) {
                        if (!had_snap) {
                            verify_pre_snap.valid = false;
                        }
                        return 0;
                    }
                    verify_step_rec sr;
                    sr.ci           = rec.row;
                    sr.n_rows       = nrows_b;
                    sr.n_guaranteed = n_guar;
                    sr.n_used       = rec.n_used;
                    sr.skip         = n_skip;
                    memcpy(sr.ids, rec.ids, (size_t) rec.n_ids * sizeof(int32_t));
                    pending_steps.push_back(sr);

                    size_t cbytes = 0;
                    for (int32_t p = 0; p < n_proj; ++p) {
                        const uint8_t * hrow = host_ptr[p] + (size_t) rec.row * n_expert * eb[p];
                        const uint8_t * bptr = (const uint8_t *) banks[p]->data;
                        for (size_t i = 0; i < fills.size();) {
                            size_t n = 1;
                            while (i + n < fills.size() &&
                                    fills[i + n].expert == fills[i].expert + (int32_t) n &&
                                    fills[i + n].slot == fills[i].slot + (int32_t) n) {
                                n++;
                            }
                            copies.push_back({
                                (uint64_t) (uintptr_t) (hrow + (size_t) fills[i].expert * eb[p]),
                                (uint64_t) (uintptr_t) (bptr + (size_t) fills[i].slot   * eb[p]),
                                (uint64_t) (n * eb[p]),
                            });
                            cbytes += n * eb[p];
                            i += n;
                        }
                    }
                    if (vstats) {
                        vstats->copied_bytes += (uint64_t) cbytes;
                    }
                    if (!fills.empty()) {
                        has_out_slots = 1;
                        return 1;
                    }
                    return 0;
                });
        }
        return true;
    }

    // Production accepted-only verify commit + GPU bank materialization + dev_map reconciliation (Blocker #7).
    void commit_verify(int32_t n_accepted_rows) {
        og->quiesce();
        std::lock_guard<std::mutex> lock(og->mu);
        if (verify_pre_snap.valid) {
            std::vector<moe_cache_lru::verify_replay_step> steps;
            steps.reserve(pending_steps.size());
            for (const auto & sr : pending_steps) {
                steps.push_back({ sr.ci, true, sr.n_rows, sr.n_guaranteed, sr.n_used, sr.ids, sr.skip });
            }
            std::vector<moe_cache_lru::bank_reconcile_op> ops;
            bool map_changed = false;
            lru.reconcile_verify_commit(verify_pre_snap, steps.data(), steps.size(), n_accepted_rows, ops, map_changed);
            verify_pre_snap.valid = false;
            for (const auto & op : ops) {
                for (int32_t p = 0; p < n_proj; ++p) {
                    const uint8_t * src = host_ptr[p] + ((size_t) op.il * n_expert + op.expert) * eb[p];
                    ggml_backend_tensor_set(banks[p], src, (size_t) op.slot * eb[p], eb[p]);
                }
            }
            if (map_changed) {
                og->mark_dirty();
            }
        }
        pending_steps.clear();
    }

    void teardown() {
        og.reset();
        if (buf_banks)   { ggml_backend_buffer_free(buf_banks); buf_banks = nullptr; }
        if (ctx_banks)   { ggml_free(ctx_banks); ctx_banks = nullptr; }
        for (int p = 0; p < 2; ++p) {
            if (buf_host[p]) { ggml_backend_buffer_free(buf_host[p]); buf_host[p] = nullptr; }
            host_ptr[p] = nullptr;
            banks[p]    = nullptr;
        }
    }

    ~prod_cache_harness() { teardown(); }
};

static bool check_lru_equal(const moe_cache_lru & a, const moe_cache_lru & b,
                            const std::vector<std::vector<int32_t>> & sma,
                            const std::vector<std::vector<int32_t>> & smb) {
    if (!a.verify_invariants() || !b.verify_invariants()) { return false; }
    if (a.n_filled != b.n_filled || a.key_of != b.key_of || a.prev != b.prev ||
            a.next != b.next || a.list_of != b.list_of || a.clock != b.clock ||
            a.last_use != b.last_use || sma != smb) {
        return false;
    }
    for (int c = 0; c < moe_cache_lru::n_class; ++c) {
        if (a.head[c] != b.head[c] || a.tail[c] != b.tail[c]) {
            return false;
        }
    }
    if (a.crf.size() != b.crf.size()) { return false; }
    for (size_t i = 0; i < a.crf.size(); ++i) {
        if (std::fabs(a.crf[i] - b.crf[i]) > 1e-6f) {
            return false;
        }
    }
    return true;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    set_env_var("LLAMA_NANO_EXACT_PF_PROFILE", "0");

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        fprintf(stderr, "FAIL: CUDA GPU required for test-moe-og-exact (no silent SKIP)\n");
        return 1;
    }
    ggml_backend_t main_b = ggml_backend_dev_init(dev, nullptr);
    CHECK(main_b != nullptr);
    ggml_backend_buffer_type_t buft      = ggml_backend_dev_buffer_type(dev);
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    CHECK(buft != nullptr && host_buft != nullptr);

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    CHECK(reg != nullptr);
    CHECK(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_host_alias") == nullptr);
    auto host_alias = (void * (*)(ggml_backend_t, void *, size_t))
        ggml_backend_reg_get_proc_address(reg, GGML_MOE_OG_HOST_ALIAS);
    auto host_alias_v2 = (void * (*)(ggml_backend_t, void *, size_t, uint32_t, size_t, size_t, size_t, size_t))
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_host_alias_v2");
    auto v2_unbind = (void (*)(void *))
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_v2_unbind");
    auto proto_info_v2 = (void (*)(uint32_t *, size_t *, size_t *, size_t *, size_t *, size_t *))
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_proto_info_v2");
    auto exact_sync = (void (*)(ggml_backend_t))
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_exact_sync");
    auto replay_count = (uint64_t (*)())
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_graph_replay_count");
    auto og_replays = (uint64_t (*)(int))
        ggml_backend_reg_get_proc_address(reg, "ggml_cuda_moe_og_replay_count");
    if (!og_replays || !host_alias || !host_alias_v2 || !v2_unbind || !proto_info_v2 || !exact_sync || !replay_count) {
        fprintf(stderr, "FAIL: CUDA backend missing ONEGRAPH v2 / exact-PF / graph replay symbols\n");
        ggml_backend_free(main_b);
        return 1;
    }
    // Should-Fix #2: support BOTH captured (default, require replays > 0) and eager (GGML_CUDA_DISABLE_GRAPHS=1,
    // require replays == 0) runs without skipping any test.
    const char * dg_env = std::getenv("GGML_CUDA_DISABLE_GRAPHS");
    const bool graphs_disabled = (dg_env != nullptr && dg_env[0] != '\0' && std::atoi(dg_env) != 0);
    auto check_replays = [&](uint64_t r) -> bool {
        return graphs_disabled ? (r == 0ULL) : (r > 0ULL);
    };

    // -----------------------------------------------------------------------------------------------
    // Test 1: Blocker #8 bidirectional protocol handshake + Should-Fix #2 backend supports_op checks
    // -----------------------------------------------------------------------------------------------
    {
        printf("1: Blocker #8 protocol handshake & Should-Fix #2 supports_op negative checks\n");
        uint32_t be_ver = 0;
        size_t be_rec = 0, be_ring = 0, be_ext = 0, be_cleg = 0, be_cex = 0;
        proto_info_v2(&be_ver, &be_rec, &be_ring, &be_ext, &be_cleg, &be_cex);
        const size_t ext_sz = sizeof(ggml_moe_og_exact_ext);
        CHECK(be_ver == GGML_MOE_OG_PROTO_VERSION);
        CHECK(be_rec == 7024 && be_ring == 449600 && be_ext == ext_sz && be_cleg == 64 && be_cex == GGML_MOE_OG_CTRL_BYTES_EXACT);

        ggml_backend_buffer_t b_ring = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_ring));
        CHECK(b_ring != nullptr);
        auto * h_ring = (ggml_moe_og_ring *) ggml_backend_buffer_get_base(b_ring);
        memset(h_ring, 0, sizeof(*h_ring));
        // Reject mismatched version, old rec/ring sizes, missing ext, 64B/128B exact ctrl, truncated size
        CHECK(host_alias_v2(main_b, h_ring, sizeof(*h_ring), 3, 6960, 445504, ext_sz, GGML_MOE_OG_CTRL_BYTES_EXACT) == nullptr);
        CHECK(host_alias_v2(main_b, h_ring, sizeof(*h_ring), 2, 7024, 449600, 27712, GGML_MOE_OG_CTRL_BYTES_EXACT) == nullptr);
        CHECK(host_alias_v2(main_b, h_ring, sizeof(*h_ring), 1, 7024, 449600, ext_sz, GGML_MOE_OG_CTRL_BYTES_EXACT) == nullptr);
        CHECK(host_alias_v2(main_b, h_ring, sizeof(*h_ring), be_ver, 7232, 462912, ext_sz, GGML_MOE_OG_CTRL_BYTES_EXACT) == nullptr);
        CHECK(host_alias_v2(main_b, h_ring, sizeof(*h_ring), be_ver, 7024, 449600, 0,      GGML_MOE_OG_CTRL_BYTES_EXACT) == nullptr);
        CHECK(host_alias_v2(main_b, h_ring, sizeof(*h_ring), be_ver, 7024, 449600, ext_sz, 64)  == nullptr);
        CHECK(host_alias_v2(main_b, h_ring, sizeof(*h_ring), be_ver, 7024, 449600, ext_sz, 128) == nullptr);
        CHECK(host_alias_v2(main_b, h_ring, sizeof(*h_ring) - 8, be_ver, 7024, 449600, ext_sz, GGML_MOE_OG_CTRL_BYTES_EXACT) == nullptr);
        void * d_ring = host_alias_v2(main_b, h_ring, sizeof(*h_ring), be_ver, 7024, 449600, ext_sz, GGML_MOE_OG_CTRL_BYTES_EXACT);
        CHECK(d_ring != nullptr);

        // Backend supports_op negative validation
        ggml_init_params gp = { 64 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        CHECK(gctx != nullptr);
        ggml_tensor * ids_ok   = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 10);
        ggml_tensor * ids_bad  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 11);
        ggml_tensor * vids_ok  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 20);
        ggml_tensor * map_ok   = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 128, 4);
        ggml_tensor * map_str  = ggml_view_2d(gctx, map_ok, 64, 4, map_ok->nb[1], 0);
        ggml_tensor * ctrl_64  = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, GGML_MOE_OG_CTRL_BYTES / 4);
        ggml_tensor * ctrl_128 = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, GGML_MOE_OG_CTRL_BYTES_EXACT / 4);
        ggml_tensor * bank_ok  = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 32, 64);

        ggml_tensor * ok_node = llama_moe_og_exact_build_begin(gctx, ids_ok, map_ok, ctrl_128, d_ring, 0, 0, 64, 10, 5000, bank_ok);
        CHECK(ok_node && ggml_backend_dev_supports_op(dev, ok_node));

        // Mutate copies to hit every negative check inside ggml_cuda_moe_og_supported()
        ggml_tensor * bad_ctrl64 = llama_moe_og_exact_build_begin(gctx, ids_ok, map_ok, ctrl_128, d_ring, 0, 0, 64, 10, 5000, bank_ok);
        bad_ctrl64->src[2] = ctrl_64;
        CHECK(!ggml_backend_dev_supports_op(dev, bad_ctrl64));

        ggml_tensor * bad_map = llama_moe_og_exact_build_begin(gctx, ids_ok, map_ok, ctrl_128, d_ring, 0, 0, 64, 10, 5000, bank_ok);
        bad_map->src[1] = map_str;
        CHECK(!ggml_backend_dev_supports_op(dev, bad_map));

        ggml_tensor * bad_row = llama_moe_og_exact_build_begin(gctx, ids_ok, map_ok, ctrl_128, d_ring, 0, 0, 64, 10, 5000, bank_ok);
        ((int32_t *) bad_row->op_params)[0] = 4;
        CHECK(!ggml_backend_dev_supports_op(dev, bad_row));

        ggml_tensor * bad_div = llama_moe_og_exact_build_begin(gctx, ids_ok, map_ok, ctrl_128, d_ring, 0, 0, 64, 10, 5000, bank_ok);
        bad_div->src[0] = ids_bad;
        CHECK(!ggml_backend_dev_supports_op(dev, bad_div));

        ggml_tensor * bad_mode = llama_moe_og_exact_build_begin(gctx, ids_ok, map_ok, ctrl_128, d_ring, 0, 0, 64, 10, 5000, bank_ok);
        ((int32_t *) bad_mode->op_params)[5] = 77;
        CHECK(!ggml_backend_dev_supports_op(dev, bad_mode));

        ggml_tensor * bad_ver = llama_moe_og_exact_build_verify(gctx, vids_ok, map_ok, ctrl_128, d_ring, 0, 0, 64, 10, 5000, 1, bank_ok);
        CHECK(bad_ver && ggml_backend_dev_supports_op(dev, bad_ver));
        ((int32_t *) bad_ver->op_params)[8] = 2; // ordinary verify n_guaranteed == n_rows -> reject
        CHECK(!ggml_backend_dev_supports_op(dev, bad_ver));

        ggml_tensor * ok_rep0 = llama_moe_og_exact_build_verify(gctx, vids_ok, map_ok, ctrl_128, d_ring, 0, 0, 64, 10, 5000, 2, bank_ok, nullptr, nullptr, /*n_skip_prefix=*/0, /*is_replay=*/true);
        CHECK(ok_rep0 && ggml_backend_dev_supports_op(dev, ok_rep0));
        ok_rep0->op_params[1] = GGML_MOE_OG_PF_MAX_LAYERS;
        CHECK(!ggml_backend_dev_supports_op(dev, ok_rep0) && !llama_moe_og_exact_validate_op(ok_rep0));
        ok_rep0->op_params[1] = 0;
        ggml_tensor * ok_rep1 = llama_moe_og_exact_build_verify(gctx, vids_ok, map_ok, ctrl_128, d_ring, 0, 0, 64, 10, 5000, 1, bank_ok, nullptr, nullptr, /*n_skip_prefix=*/1, /*is_replay=*/true);
        CHECK(ok_rep1 && ggml_backend_dev_supports_op(dev, ok_rep1));
        ((int32_t *) ok_rep0->op_params)[9] |= (1 << 20); // reserved bit in op_params[9] -> reject!
        CHECK(!ggml_backend_dev_supports_op(dev, ok_rep0));
        ((int32_t *) ok_rep0->op_params)[9] = ggml_moe_og_verify_pack_meta(0, 1); // restore legal replay
        CHECK(ggml_backend_dev_supports_op(dev, ok_rep0));
        ggml_tensor * pf_ids2d  = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 10, 2);
        ggml_tensor * pf_bank3d = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, 32, 16, 64);
        ggml_tensor * pf_exps[1] = { pf_bank3d };
        const uint8_t pf_is_dn[1] = { 1 };
        CHECK( llama_moe_og_exact_preflight_layer_ops(main_b, gctx, ok_rep0, pf_ids2d, pf_exps, pf_is_dn, 1));
        CHECK(!llama_moe_og_exact_preflight_layer_ops(main_b, gctx, bad_ver, pf_ids2d, pf_exps, pf_is_dn, 1));

        ggml_free(gctx);
        v2_unbind(d_ring);
        ggml_backend_buffer_free(b_ring);
        printf("ok 1: protocol v2 handshake & backend supports_op negative validation passed\n");
    }

    // -----------------------------------------------------------------------------------------------
    // Test 2: Production N=1 Whole-Expert Overlap vs Legacy Demand ONEGRAPH (200 rounds, captured)
    //         Verifies candidate-only positive CUDA graph replay counts, PROFILE=0 vs PROFILE=1.
    // -----------------------------------------------------------------------------------------------
    {
        printf("2: Production N=1 whole-expert overlap vs legacy demand (200 rounds, PROFILE=0 & PROFILE=1)\n");
        constexpr int32_t T_ROWS = 4, T_EXP = 512, T_SLOTS = 128, T_USED = 10, DIM = 1024;
        const int32_t dims[1] = { DIM };
        prod_cache_harness h_ref, h_ex;
        CHECK(h_ref.init(main_b, buft, host_buft, T_ROWS, T_EXP, T_SLOTS, 0, 1, dims, nullptr, /*exact=*/false));
        CHECK(h_ex.init( main_b, buft, host_buft, T_ROWS, T_EXP, T_SLOTS, 0, 1, dims, nullptr, /*exact=*/true));

        ggml_init_params wp = { 16 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_w = ggml_init(wp);
        ggml_tensor * ids_t  = ggml_new_tensor_1d(ctx_w, GGML_TYPE_I32, T_USED);
        ggml_tensor * comp_w = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, 1024, 1024);
        ggml_tensor * comp_x = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, 1024, 1);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
        CHECK(buf_w != nullptr);
        {
            std::vector<float> cw(1024 * 1024, 0.001f), cx(1024, 1.0f);
            ggml_backend_tensor_set(comp_w, cw.data(), 0, ggml_nbytes(comp_w));
            ggml_backend_tensor_set(comp_x, cx.data(), 0, ggml_nbytes(comp_x));
        }

        // Precompute all 200 rounds of top-10 IDs so reference and candidate run in separate clean replay phases
        constexpr int ROUNDS = 200;
        std::vector<std::vector<int32_t>> round_ids(ROUNDS, std::vector<int32_t>(T_USED));
        for (int r = 0; r < ROUNDS; ++r) {
            make_top10(r, 2, T_EXP, T_USED, round_ids[r].data());
        }

        std::vector<std::vector<int32_t>> ref_slots_all(ROUNDS, std::vector<int32_t>(T_USED));
        std::vector<std::vector<float>>   ref_rows_all(ROUNDS, std::vector<float>((size_t) T_USED * DIM));
        {
            ggml_init_params gp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * sl   = h_ref.og->slots(gctx, ids_t, 2, 2, T_SLOTS, T_USED);
            ggml_tensor * rows = ggml_get_rows(gctx, h_ref.banks[0], sl);
            ggml_set_output(sl);
            ggml_set_output(rows);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, sl);
            ggml_build_forward_expand(gf, rows);
            ggml_gallocr_t ga = ggml_gallocr_new(buft);
            CHECK(ggml_gallocr_alloc_graph(ga, gf));
            for (int r = 0; r < ROUNDS; ++r) {
                ggml_backend_tensor_set(ids_t, round_ids[r].data(), 0, ggml_nbytes(ids_t));
                h_ref.og->prepare();
                CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(sl,   ref_slots_all[r].data(), 0, ggml_nbytes(sl));
                ggml_backend_tensor_get(rows, ref_rows_all[r].data(),  0, ggml_nbytes(rows));
            }
            h_ref.og->quiesce();
            h_ref.og->check_result();
            ggml_gallocr_free(ga);
            ggml_free(gctx);
        }

        // Candidate Phase A: rounds 0..99 with PROFILE=0 (no arrival markers, candidate-only replay count!)
        set_env_var("LLAMA_NANO_EXACT_PF_PROFILE", "0");
        uint64_t cand_replays_p0 = 0;
        ggml_moe_og_exact_stats st_p0 = {};
        {
            ggml_init_params gp = { 24 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * beg  = h_ex.og->exact_begin(gctx, ids_t, 2, 2, T_SLOTS, T_USED, h_ex.banks[0]);
            ggml_tensor * mm   = ggml_mul_mat(gctx, comp_w, comp_x);
            ggml_tensor * wait = h_ex.og->exact_wait(gctx, beg, 2, 2, T_SLOTS, T_USED, ids_t);
            ggml_tensor * rows = ggml_get_rows(gctx, h_ex.banks[0], wait);
            ggml_set_output(mm);
            ggml_set_output(wait);
            ggml_set_output(rows);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, beg);
            ggml_build_forward_expand(gf, mm);
            ggml_build_forward_expand(gf, wait);
            ggml_build_forward_expand(gf, rows);
            ggml_gallocr_t ga = ggml_gallocr_new(buft);
            CHECK(ggml_gallocr_alloc_graph(ga, gf));

            std::vector<int32_t> got_s(T_USED);
            std::vector<float>   got_r((size_t) T_USED * DIM);
            const uint64_t rep0 = replay_count();
            for (int r = 0; r < 100; ++r) {
                ggml_backend_tensor_set(ids_t, round_ids[r].data(), 0, ggml_nbytes(ids_t));
                h_ex.og->prepare();
                CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(wait, got_s.data(), 0, ggml_nbytes(wait));
                ggml_backend_tensor_get(rows, got_r.data(), 0, ggml_nbytes(rows));
                CHECK(got_s == ref_slots_all[r]);
                CHECK(memcmp(got_r.data(), ref_rows_all[r].data(), got_r.size() * sizeof(float)) == 0);
            }
            cand_replays_p0 = replay_count() - rep0;
            h_ex.og->quiesce();
            h_ex.og->check_result();
            CHECK(h_ex.og->get_exact_stats(st_p0));
            ggml_gallocr_free(ga);
            ggml_free(gctx);
        }
        CHECK(check_replays(cand_replays_p0));
        CHECK(st_p0.layers_begun == 100 && st_p0.misses > 0);
        CHECK(st_p0.exact_hits == st_p0.misses && st_p0.copied_experts == st_p0.misses);
        CHECK(st_p0.copied_bytes == st_p0.misses * h_ex.eb[0]);
        CHECK(st_p0.still_missing == 0 && st_p0.errors == 0);
        // PROFILE=0 must record ZERO timing/arrival markers!
        CHECK(st_p0.ready_before_wait == 0 && st_p0.waited_layers == 0 && st_p0.overlap_window_ns == 0 && st_p0.wait_stall_ns == 0);

        // Candidate Phase B: rounds 100..199 with PROFILE=1 (fresh graph capture -> arrival markers enabled!)
        set_env_var("LLAMA_NANO_EXACT_PF_PROFILE", "1");
        uint64_t cand_replays_p1 = 0;
        ggml_moe_og_exact_stats st_p1 = {};
        {
            ggml_backend_t profile_b = ggml_backend_dev_init(dev, nullptr);
            CHECK(profile_b != nullptr);
            ggml_init_params gp = { 24 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * beg  = h_ex.og->exact_begin(gctx, ids_t, 2, 2, T_SLOTS, T_USED, h_ex.banks[0]);
            ggml_tensor * mm   = ggml_mul_mat(gctx, comp_w, comp_x);
            ggml_tensor * wait = h_ex.og->exact_wait(gctx, beg, 2, 2, T_SLOTS, T_USED, ids_t);
            ggml_tensor * rows = ggml_get_rows(gctx, h_ex.banks[0], wait);
            ggml_set_output(mm);
            ggml_set_output(wait);
            ggml_set_output(rows);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, beg);
            ggml_build_forward_expand(gf, mm);
            ggml_build_forward_expand(gf, wait);
            ggml_build_forward_expand(gf, rows);
            ggml_gallocr_t ga = ggml_gallocr_new(buft);
            CHECK(ggml_gallocr_alloc_graph(ga, gf));

            std::vector<int32_t> got_s(T_USED);
            std::vector<float>   got_r((size_t) T_USED * DIM);
            const uint64_t rep0 = replay_count();
            for (int r = 100; r < ROUNDS; ++r) {
                ggml_backend_tensor_set(ids_t, round_ids[r].data(), 0, ggml_nbytes(ids_t));
                h_ex.og->prepare();
                CHECK(ggml_backend_graph_compute(profile_b, gf) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(wait, got_s.data(), 0, ggml_nbytes(wait));
                ggml_backend_tensor_get(rows, got_r.data(), 0, ggml_nbytes(rows));
                CHECK(got_s == ref_slots_all[r]);
                CHECK(memcmp(got_r.data(), ref_rows_all[r].data(), got_r.size() * sizeof(float)) == 0);
            }
            cand_replays_p1 = replay_count() - rep0;
            h_ex.og->quiesce();
            h_ex.og->check_result();
            CHECK(h_ex.og->get_exact_stats(st_p1));
            ggml_backend_free(profile_b);
            ggml_gallocr_free(ga);
            ggml_free(gctx);
        }
        set_env_var("LLAMA_NANO_EXACT_PF_PROFILE", "0");

        CHECK(check_replays(cand_replays_p1));
        CHECK(st_p1.layers_begun == ROUNDS && st_p1.exact_hits == st_p1.misses && st_p1.copied_experts == st_p1.misses);
        CHECK(st_p1.copied_bytes == st_p1.misses * h_ex.eb[0] && st_p1.still_missing == 0 && st_p1.errors == 0);
        const uint64_t p1_miss_layers = st_p1.layers_with_miss - st_p0.layers_with_miss;
        CHECK(st_p1.ready_before_wait + st_p1.waited_layers == p1_miss_layers);
        CHECK(st_p1.overlap_window_ns > 0);

        // Full map & GPU bank byte parity after 200 rounds
        std::vector<int32_t> dm_ref((size_t) T_ROWS * T_EXP), dm_ex((size_t) T_ROWS * T_EXP);
        ggml_backend_tensor_get(h_ref.og->dev_map(), dm_ref.data(), 0, ggml_nbytes(h_ref.og->dev_map()));
        ggml_backend_tensor_get(h_ex.og->dev_map(),  dm_ex.data(),  0, ggml_nbytes(h_ex.og->dev_map()));
        CHECK(dm_ref == dm_ex);
        std::vector<uint8_t> b_ref(ggml_nbytes(h_ref.banks[0])), b_ex(ggml_nbytes(h_ex.banks[0]));
        ggml_backend_tensor_get(h_ref.banks[0], b_ref.data(), 0, b_ref.size());
        ggml_backend_tensor_get(h_ex.banks[0],  b_ex.data(),  0, b_ex.size());
        CHECK(b_ref == b_ex);

        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
        printf("ok 2: 200 production rounds bit-exact (replays p0=%llu p1=%llu, misses=%llu, PROFILE=0/1 verified)\n",
               (unsigned long long) cand_replays_p0, (unsigned long long) cand_replays_p1,
               (unsigned long long) st_p1.misses);
    }

    // -----------------------------------------------------------------------------------------------
    // Test 3: Multi-layer 4-layer chain with pooled evictions & 5x ring wrap (320 records, captured)
    // -----------------------------------------------------------------------------------------------
    {
        printf("3: Multi-layer 4-layer chain with pooled evictions & ring wrap (80x4 = 320 records)\n");
        constexpr int32_t T_ROWS = 4, T_EXP = 256, SMALL_SLOTS = 32, T_USED = 10, DIM = 256;
        const int32_t dims[1] = { DIM };
        prod_cache_harness h;
        CHECK(h.init(main_b, buft, host_buft, T_ROWS, T_EXP, SMALL_SLOTS, 0, 1, dims, nullptr, /*exact=*/true));

        ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_i = ggml_init(ip);
        ggml_tensor * ids_4 = ggml_new_tensor_2d(ctx_i, GGML_TYPE_I32, T_USED, T_ROWS);
        ggml_backend_buffer_t buf_i = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, buft);
        CHECK(buf_i != nullptr);

        ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);

        ggml_tensor * row_out[T_ROWS];
        ggml_cgraph * gf = ggml_new_graph(gctx);
        for (int r = 0; r < T_ROWS; ++r) {
            ggml_tensor * ir = ggml_view_1d(gctx, ids_4, T_USED, (size_t) r * T_USED * sizeof(int32_t));
            ggml_tensor * beg = h.og->exact_begin(gctx, ir, r, r, SMALL_SLOTS, T_USED, h.banks[0]);
            ggml_tensor * w   = h.og->exact_wait(gctx, beg, r, r, SMALL_SLOTS, T_USED, ir);
            row_out[r] = ggml_get_rows(gctx, h.banks[0], w);
            ggml_set_output(row_out[r]);
            ggml_build_forward_expand(gf, beg);
            ggml_build_forward_expand(gf, row_out[r]);
        }
        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));

        std::vector<int32_t> h_ids(T_ROWS * T_USED);
        std::vector<float> got((size_t) T_USED * DIM);
        const uint64_t rep0 = replay_count();
        for (int round = 0; round < 80; ++round) {
            for (int r = 0; r < T_ROWS; ++r) {
                make_top10(round + 500, r, T_EXP, T_USED, h_ids.data() + r * T_USED);
            }
            ggml_backend_tensor_set(ids_4, h_ids.data(), 0, ggml_nbytes(ids_4));
            h.og->prepare();
            CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
            for (int r = 0; r < T_ROWS; ++r) {
                ggml_backend_tensor_get(row_out[r], got.data(), 0, ggml_nbytes(row_out[r]));
                for (int k = 0; k < T_USED; ++k) {
                    const int e = h_ids[r * T_USED + k];
                    const float * exp_p = (const float *) h.host_ptr[0] + ((size_t) r * T_EXP + e) * DIM;
                    CHECK(memcmp(got.data() + (size_t) k * DIM, exp_p, (size_t) DIM * sizeof(float)) == 0);
                }
            }
        }
        const uint64_t cand_replays = replay_count() - rep0;
        h.og->quiesce();
        h.og->check_result();
        ggml_moe_og_exact_stats st = {};
        CHECK(h.og->get_exact_stats(st));
        CHECK(check_replays(cand_replays));
        CHECK(st.layers_begun == 320 && st.misses > 0);
        CHECK(st.exact_hits == st.misses && st.copied_experts == st.misses);
        CHECK(st.copied_bytes == st.misses * h.eb[0] && st.still_missing == 0 && st.errors == 0);

        ggml_gallocr_free(ga);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf_i);
        ggml_free(ctx_i);
        printf("ok 3: 4-layer pooled chain & 5x ring wrap passed (replays=%llu, misses=%llu)\n",
               (unsigned long long) cand_replays, (unsigned long long) st.misses);
    }

    // -----------------------------------------------------------------------------------------------
    // Test 4: Projection-level pipelining (WAIT_UP -> up consumer + matmul -> WAIT_DOWN -> down consumer)
    //         + non-16B-aligned tail copy parity (4,099 B/expert)
    // -----------------------------------------------------------------------------------------------
    {
        printf("4: Projection-level pipelining (100 rounds, PROFILE=1) & 4,099 B non-16B tail copy\n");
        set_env_var("LLAMA_NANO_EXACT_PF_PROFILE", "1");
        constexpr int32_t T_ROWS = 2, T_EXP = 256, T_SLOTS = 64, T_USED = 10, DIM_DN = 1024, DIM_UP = 1024;
        const int32_t dims[2] = { DIM_DN, DIM_UP };
        prod_cache_harness h;
        CHECK(h.init(main_b, buft, host_buft, T_ROWS, T_EXP, T_SLOTS, 0, 2, dims, nullptr, /*exact=*/true));

        ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_i = ggml_init(ip);
        ggml_tensor * ids_t  = ggml_new_tensor_1d(ctx_i, GGML_TYPE_I32, T_USED);
        ggml_tensor * comp_w = ggml_new_tensor_2d(ctx_i, GGML_TYPE_F32, 512, 512);
        ggml_tensor * comp_x = ggml_new_tensor_2d(ctx_i, GGML_TYPE_F32, 512, 1);
        ggml_backend_buffer_t buf_i = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, buft);
        CHECK(buf_i != nullptr);
        {
            std::vector<float> cw(512 * 512, 0.001f), cx(512, 1.0f);
            ggml_backend_tensor_set(comp_w, cw.data(), 0, ggml_nbytes(comp_w));
            ggml_backend_tensor_set(comp_x, cx.data(), 0, ggml_nbytes(comp_x));
        }

        ggml_init_params gp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);

        ggml_tensor * beg     = h.og->exact_begin(gctx, ids_t, 0, 0, T_SLOTS, T_USED, h.banks[0], h.banks[1], nullptr, /*proj_pipe=*/true);
        ggml_tensor * mm1     = ggml_mul_mat(gctx, comp_w, comp_x);
        ggml_tensor * wup     = h.og->exact_wait_up(gctx, beg, 0, 0, T_SLOTS, T_USED, ids_t);
        ggml_tensor * up_rows = ggml_get_rows(gctx, h.banks[1], wup);
        ggml_tensor * mm2     = ggml_mul_mat(gctx, comp_w, comp_x);
        ggml_tensor * wdn     = h.og->exact_wait_down(gctx, wup, 0, 0, T_SLOTS, T_USED);
        ggml_tensor * dn_rows = ggml_get_rows(gctx, h.banks[0], wdn);
        ggml_set_output(mm1); ggml_set_output(mm2); ggml_set_output(up_rows); ggml_set_output(dn_rows);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, beg);
        ggml_build_forward_expand(gf, mm1);
        ggml_build_forward_expand(gf, up_rows);
        ggml_build_forward_expand(gf, mm2);
        ggml_build_forward_expand(gf, dn_rows);
        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));

        std::vector<int32_t> h_ids(T_USED);
        std::vector<float> got_u((size_t) T_USED * DIM_UP), got_d((size_t) T_USED * DIM_DN);
        const uint64_t rep0 = replay_count();
        for (int round = 0; round < 100; ++round) {
            make_top10(round + 900, 0, T_EXP, T_USED, h_ids.data());
            ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));
            h.og->prepare();
            CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(up_rows, got_u.data(), 0, ggml_nbytes(up_rows));
            ggml_backend_tensor_get(dn_rows, got_d.data(), 0, ggml_nbytes(dn_rows));
            for (int k = 0; k < T_USED; ++k) {
                const int e = h_ids[k];
                const float * exp_u = (const float *) h.host_ptr[1] + (size_t) e * DIM_UP;
                const float * exp_d = (const float *) h.host_ptr[0] + (size_t) e * DIM_DN;
                CHECK(memcmp(got_u.data() + (size_t) k * DIM_UP, exp_u, (size_t) DIM_UP * sizeof(float)) == 0);
                CHECK(memcmp(got_d.data() + (size_t) k * DIM_DN, exp_d, (size_t) DIM_DN * sizeof(float)) == 0);
            }
        }
        const uint64_t cand_replays = replay_count() - rep0;
        h.og->quiesce();
        h.og->check_result();
        ggml_moe_og_exact_stats st = {};
        CHECK(h.og->get_exact_stats(st));
        CHECK(check_replays(cand_replays));
        CHECK(st.layers_begun == 100 && st.misses > 0);
        CHECK(st.exact_hits == st.misses && st.copied_experts == st.misses);
        CHECK(st.copied_bytes == st.misses * (h.eb[0] + h.eb[1]));
        CHECK(st.up_ready_before_wait + st.up_waited_layers == st.layers_with_miss);
        CHECK(st.ready_before_wait    + st.waited_layers    == st.layers_with_miss);
        CHECK(st.still_missing == 0 && st.errors == 0);
        set_env_var("LLAMA_NANO_EXACT_PF_PROFILE", "0");
        ggml_gallocr_free(ga);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf_i);
        ggml_free(ctx_i);

        // 4b: Non-16B-aligned copy size (4,099 B/expert) byte-exact check
        {
            const size_t odd_eb[1] = { 4099 };
            prod_cache_harness h_odd;
            CHECK(h_odd.init(main_b, buft, host_buft, 1, 64, 16, 0, 1, nullptr, odd_eb, /*exact=*/true));
            ggml_init_params oip = { 4 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * octx_i = ggml_init(oip);
            ggml_tensor * oids = ggml_new_tensor_1d(octx_i, GGML_TYPE_I32, 4);
            ggml_backend_buffer_t obuf = ggml_backend_alloc_ctx_tensors_from_buft(octx_i, buft);
            CHECK(obuf != nullptr);
            ggml_init_params ogp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * octx = ggml_init(ogp);
            ggml_tensor * obeg = h_odd.og->exact_begin(octx, oids, 0, 0, 16, 4, h_odd.banks[0]);
            ggml_tensor * ow   = h_odd.og->exact_wait(octx, obeg, 0, 0, 16, 4, oids);
            ggml_set_output(ow);
            ggml_cgraph * ogf = ggml_new_graph(octx);
            ggml_build_forward_expand(ogf, obeg);
            ggml_build_forward_expand(ogf, ow);
            ggml_gallocr_t oga = ggml_gallocr_new(buft);
            CHECK(ggml_gallocr_alloc_graph(oga, ogf));
            std::vector<uint8_t> bank_got(ggml_nbytes(h_odd.banks[0]));
            int32_t h_oids[4], got_s[4];
            for (int r = 0; r < 12; ++r) {
                for (int k = 0; k < 4; ++k) { h_oids[k] = (r * 4 + k) % 64; }
                ggml_backend_tensor_set(oids, h_oids, 0, sizeof(h_oids));
                h_odd.og->prepare();
                CHECK(ggml_backend_graph_compute(main_b, ogf) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(ow, got_s, 0, sizeof(got_s));
                ggml_backend_tensor_get(h_odd.banks[0], bank_got.data(), 0, bank_got.size());
                for (int k = 0; k < 4; ++k) {
                    CHECK(got_s[k] >= 0 && got_s[k] < 16);
                    CHECK(memcmp(bank_got.data() + (size_t) got_s[k] * 4099,
                                 h_odd.host_ptr[0] + (size_t) h_oids[k] * 4099, 4099) == 0);
                }
            }
            h_odd.og->quiesce();
            h_odd.og->check_result();
            ggml_gallocr_free(oga);
            ggml_free(octx);
            ggml_backend_buffer_free(obuf);
            ggml_free(octx_i);
        }
        // 4c: Blocker #1 concurrent WAIT_UP vs large down-copy stress (tiny up 1 KiB, heavy down 256 KiB;
        //     zero main-stream work between BEGIN and WAIT_UP so finish_up executes concurrently with copy(phase=1))
        {
            const int32_t race_dims[2] = { 65536, 256 }; // down = 256 KiB/expert, up = 1 KiB/expert
            prod_cache_harness h_race;
            CHECK(h_race.init(main_b, buft, host_buft, 1, 128, 32, 0, 2, race_dims, nullptr, /*exact=*/true));
            ggml_init_params rip = { 4 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * rctx_i = ggml_init(rip);
            ggml_tensor * rids = ggml_new_tensor_1d(rctx_i, GGML_TYPE_I32, 8);
            ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors_from_buft(rctx_i, buft);
            CHECK(rbuf != nullptr);
            ggml_init_params rgp = { 24 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * rctx = ggml_init(rgp);
            ggml_tensor * rbeg = h_race.og->exact_begin(rctx, rids, 0, 0, 32, 8, h_race.banks[0], h_race.banks[1], nullptr, /*proj_pipe=*/true);
            ggml_tensor * rwup = h_race.og->exact_wait_up(rctx, rbeg, 0, 0, 32, 8, rids);
            ggml_tensor * rup  = ggml_get_rows(rctx, h_race.banks[1], rwup);
            ggml_tensor * rwdn = h_race.og->exact_wait_down(rctx, rwup, 0, 0, 32, 8);
            ggml_tensor * rdn  = ggml_get_rows(rctx, h_race.banks[0], rwdn);
            ggml_set_output(rup); ggml_set_output(rdn);
            ggml_cgraph * rgf = ggml_new_graph(rctx);
            ggml_build_forward_expand(rgf, rbeg);
            ggml_build_forward_expand(rgf, rup);
            ggml_build_forward_expand(rgf, rdn);
            ggml_gallocr_t rga = ggml_gallocr_new(buft);
            CHECK(ggml_gallocr_alloc_graph(rga, rgf));
            set_env_var("LLAMA_NANO_EXACT_PF_PROFILE", "1");
            std::vector<int32_t> hr_ids(8);
            std::vector<float> got_ru(8 * 256), got_rd(8 * 65536);
            for (int r = 0; r < 24; ++r) {
                make_top10(r + 3300, 0, 128, 8, hr_ids.data());
                ggml_backend_tensor_set(rids, hr_ids.data(), 0, ggml_nbytes(rids));
                h_race.og->prepare();
                CHECK(ggml_backend_graph_compute(main_b, rgf) == GGML_STATUS_SUCCESS);
                ggml_backend_tensor_get(rup, got_ru.data(), 0, ggml_nbytes(rup));
                ggml_backend_tensor_get(rdn, got_rd.data(), 0, ggml_nbytes(rdn));
                for (int k = 0; k < 8; ++k) {
                    const int e = hr_ids[k];
                    CHECK(memcmp(got_ru.data() + (size_t) k * 256,   (const float *) h_race.host_ptr[1] + (size_t) e * 256,   256   * sizeof(float)) == 0);
                    CHECK(memcmp(got_rd.data() + (size_t) k * 65536, (const float *) h_race.host_ptr[0] + (size_t) e * 65536, 65536 * sizeof(float)) == 0);
                }
            }
            h_race.og->quiesce();
            h_race.og->check_result();
            ggml_moe_og_exact_stats rst = {};
            CHECK(h_race.og->get_exact_stats(rst));
            CHECK(rst.layers_begun == 24 && rst.exact_hits == rst.misses && rst.copied_experts == rst.misses);
            CHECK(rst.copied_bytes == rst.misses * (h_race.eb[0] + h_race.eb[1]));
            CHECK(rst.up_ready_before_wait + rst.up_waited_layers == rst.layers_with_miss);
            CHECK(rst.ready_before_wait + rst.waited_layers == rst.layers_with_miss);
            CHECK(rst.still_missing == 0 && rst.errors == 0);
            set_env_var("LLAMA_NANO_EXACT_PF_PROFILE", "0");
            ggml_gallocr_free(rga);
            ggml_free(rctx);
            ggml_backend_buffer_free(rbuf);
            ggml_free(rctx_i);
        }
        printf("ok 4: proj-pipe (replays=%llu, up_ready=%llu/%llu), 4,099 B tail & B1 race stress passed\n",
               (unsigned long long) cand_replays,
               (unsigned long long) st.up_ready_before_wait, (unsigned long long) st.layers_with_miss);
    }

    // -----------------------------------------------------------------------------------------------
    // Test 5: Blocker #4 + Should-Fix #2 independent forced scheduler splits via {CUDA, CPU} sched:
    //   5a: cut ONLY after BEGIN (between BEGIN and WAIT_UP) with demonstrated replay count
    //   5b: cut ONLY after WAIT_UP (between WAIT_UP and WAIT_DOWN) with demonstrated replay count
    // -----------------------------------------------------------------------------------------------
    {
        printf("5: Blocker #4 independent forced scheduler splits (5a: after BEGIN; 5b: after WAIT_UP)\n");
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        CHECK(cpu_dev != nullptr);
        ggml_backend_t cpu_b = ggml_backend_dev_init(cpu_dev, nullptr);
        CHECK(cpu_b != nullptr);
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);

        auto run_split_case = [&](bool cut_after_begin, bool cut_after_wait_up, int seed_off, uint64_t & out_replays) -> bool {
            constexpr int32_t T_ROWS = 1, T_EXP = 128, T_SLOTS = 32, T_USED = 10, DIM = 256;
            const int32_t dims[2] = { DIM, DIM };
            prod_cache_harness h;
            if (!h.init(main_b, buft, host_buft, T_ROWS, T_EXP, T_SLOTS, 0, 2, dims, nullptr, /*exact=*/true)) {
                return false;
            }
            ggml_backend_t backends[2] = { main_b, cpu_b };
            ggml_backend_buffer_type_t bufts[2] = { buft, cpu_buft };
            ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 1024, false, true);
            if (!sched) {
                return false;
            }
            ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * ctx_in = ggml_init(ip);
            ggml_context * ctx_cm = ggml_init(ip);
            ggml_tensor * ids_t   = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, T_USED);
            ggml_tensor * mid_in  = ggml_new_tensor_1d(ctx_cm, GGML_TYPE_F32, 16);
            ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors_from_buft(ctx_in, buft);
            ggml_backend_buffer_t buf_cm = ggml_backend_alloc_ctx_tensors_from_buft(ctx_cm, cpu_buft);
            if (!buf_in || !buf_cm) {
                return false;
            }
            std::vector<float> mid_vals(16, 2.0f);
            ggml_backend_tensor_set(mid_in, mid_vals.data(), 0, ggml_nbytes(mid_in));

            ggml_init_params gp = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * beg     = h.og->exact_begin(gctx, ids_t, 0, 0, T_SLOTS, T_USED, h.banks[0], h.banks[1], nullptr, /*proj_pipe=*/true);
            ggml_tensor * cpu_mid = cut_after_begin   ? ggml_scale(gctx, mid_in, 3.0f) : nullptr;
            ggml_tensor * wup     = h.og->exact_wait_up(gctx, beg, 0, 0, T_SLOTS, T_USED, ids_t);
            ggml_tensor * up_rows = ggml_get_rows(gctx, h.banks[1], wup);
            ggml_tensor * cpu_act = cut_after_wait_up ? ggml_scale(gctx, mid_in, 5.0f) : nullptr;
            ggml_tensor * wdn     = h.og->exact_wait_down(gctx, wup, 0, 0, T_SLOTS, T_USED);
            ggml_tensor * dn_rows = ggml_get_rows(gctx, h.banks[0], wdn);
            if (cpu_mid) { ggml_set_output(cpu_mid); }
            if (cpu_act) { ggml_set_output(cpu_act); }
            ggml_set_output(up_rows);
            ggml_set_output(dn_rows);

            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, beg);
            if (cpu_mid) { ggml_build_forward_expand(gf, cpu_mid); }
            ggml_build_forward_expand(gf, up_rows);
            if (cpu_act) { ggml_build_forward_expand(gf, cpu_act); }
            ggml_build_forward_expand(gf, dn_rows);

            ggml_backend_sched_reset(sched);
            ggml_backend_sched_set_tensor_backend(sched, beg, main_b);
            if (cpu_mid) { ggml_backend_sched_set_tensor_backend(sched, cpu_mid, cpu_b); }
            ggml_backend_sched_set_tensor_backend(sched, wup, main_b);
            ggml_backend_sched_set_tensor_backend(sched, up_rows, main_b);
            if (cpu_act) { ggml_backend_sched_set_tensor_backend(sched, cpu_act, cpu_b); }
            ggml_backend_sched_set_tensor_backend(sched, wdn, main_b);
            ggml_backend_sched_set_tensor_backend(sched, dn_rows, main_b);
            bool ok = ggml_backend_sched_alloc_graph(sched, gf);
            const int n_splits = ggml_backend_sched_get_n_splits(sched);
            ok = ok && (n_splits >= 2);
            ok = ok && ((((const int32_t *) beg->op_params)[8] & GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED) != 0);
            ok = ok && ((((const int32_t *) wup->op_params)[8] & GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED) != 0);
            ok = ok && ((((const int32_t *) wdn->op_params)[8] & GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED) != 0);

            std::vector<int32_t> h_ids(T_USED);
            std::vector<float> got_u((size_t) T_USED * DIM), got_d((size_t) T_USED * DIM);
            const uint64_t before_begin = og_replays(GGML_MOE_OG_MODE_EXACT_BEGIN);
            const uint64_t before_up    = og_replays(GGML_MOE_OG_MODE_EXACT_WAIT_UP);
            const uint64_t before_down  = og_replays(GGML_MOE_OG_MODE_EXACT_WAIT_DOWN);
            for (int r = 0; ok && r < 20; ++r) {
                make_top10(r + seed_off, 0, T_EXP, T_USED, h_ids.data());
                ggml_backend_tensor_set(ids_t, h_ids.data(), 0, ggml_nbytes(ids_t));
                h.og->prepare();
                if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
                    ok = false;
                    break;
                }
                ggml_backend_tensor_get(up_rows, got_u.data(), 0, ggml_nbytes(up_rows));
                ggml_backend_tensor_get(dn_rows, got_d.data(), 0, ggml_nbytes(dn_rows));
                for (int k = 0; k < T_USED; ++k) {
                    const int e = h_ids[k];
                    if (memcmp(got_u.data() + (size_t) k * DIM, (const float *) h.host_ptr[1] + (size_t) e * DIM, (size_t) DIM * sizeof(float)) != 0 ||
                        memcmp(got_d.data() + (size_t) k * DIM, (const float *) h.host_ptr[0] + (size_t) e * DIM, (size_t) DIM * sizeof(float)) != 0) {
                        ok = false;
                        break;
                    }
                }
            }
            out_replays = og_replays(GGML_MOE_OG_MODE_EXACT_BEGIN) - before_begin;
            const uint64_t up   = og_replays(GGML_MOE_OG_MODE_EXACT_WAIT_UP) - before_up;
            const uint64_t down = og_replays(GGML_MOE_OG_MODE_EXACT_WAIT_DOWN) - before_down;
            printf("split after %s replays begin=%llu up=%llu down=%llu\n", cut_after_begin ? "begin" : "up",
                    (unsigned long long) out_replays, (unsigned long long) up, (unsigned long long) down);
            h.og->quiesce();
            h.og->check_result();
            ggml_moe_og_exact_stats st = {};
            ok = ok && h.og->get_exact_stats(st);
            ok = ok && (st.layers_begun == 20 && st.exact_hits == st.misses && st.copied_experts == st.misses && st.errors == 0);
            ok = ok && check_replays(out_replays) && check_replays(up) && check_replays(down);

            ggml_backend_sched_free(sched);
            ggml_free(gctx);
            ggml_backend_buffer_free(buf_in);
            ggml_backend_buffer_free(buf_cm);
            ggml_free(ctx_in);
            ggml_free(ctx_cm);
            h.teardown();
            return ok;
        };

        uint64_t rep_5a = 0, rep_5b = 0;
        CHECK(run_split_case(/*cut_after_begin=*/true,  /*cut_after_wait_up=*/false, 1200, rep_5a));
        CHECK(run_split_case(/*cut_after_begin=*/false, /*cut_after_wait_up=*/true,  1400, rep_5b));
        ggml_backend_free(cpu_b);
        printf("ok 5: Blocker #4 independent splits passed (5a replays=%llu, 5b replays=%llu)\n",
               (unsigned long long) rep_5a, (unsigned long long) rep_5b);
    }

    // -----------------------------------------------------------------------------------------------
    // Test 6: Blocker #3 GPU fault-injection & timeout safety (race-free RAII fault_worker_guard)
    // -----------------------------------------------------------------------------------------------
    {
        printf("6: Blocker #2/#3 GPU fault-injection (up-only, dup-up, trunc-dn, wrong-slot, live-hit, missing-evict, swapped-src, dup-key, verify) & timeout\n");
        constexpr int32_t F_ROWS = 2, F_EXP = 64, F_SLOTS = 16, F_VSTAGE = 8, F_USED = 4, F_DIM = 64;
        constexpr size_t  F_EB   = (size_t) F_DIM * sizeof(float);

        ggml_backend_buffer_t b_ring = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_ring));
        ggml_backend_buffer_t b_ext  = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_exact_ext));
        ggml_backend_buffer_t b_src  = ggml_backend_buft_alloc_buffer(host_buft, 2 * (size_t) F_EXP * F_EB);
        CHECK(b_ring && b_ext && b_src);
        auto * f_ring = (ggml_moe_og_ring *) ggml_backend_buffer_get_base(b_ring);
        auto * f_ext  = (ggml_moe_og_exact_ext *) ggml_backend_buffer_get_base(b_ext);
        uint8_t * f_src = (uint8_t *) ggml_backend_buffer_get_base(b_src);
        memset(f_ring, 0, sizeof(*f_ring));
        memset(f_ext,  0, sizeof(*f_ext));
        memset(f_src,  0x5a, 2 * (size_t) F_EXP * F_EB);

        auto * f_ring_d = (ggml_moe_og_ring *) host_alias_v2(main_b, f_ring, sizeof(*f_ring),
                GGML_MOE_OG_PROTO_VERSION, sizeof(ggml_moe_og_rec), sizeof(ggml_moe_og_ring),
                sizeof(ggml_moe_og_exact_ext), GGML_MOE_OG_CTRL_BYTES_EXACT);
        void * f_ext_d = host_alias(main_b, f_ext, sizeof(*f_ext));
        uint8_t * f_src_d = (uint8_t *) host_alias(main_b, f_src, 2 * (size_t) F_EXP * F_EB);
        CHECK(f_ring_d && f_ext_d && f_src_d);

        ggml_init_params fp = { 16 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * fctx = ggml_init(fp);
        ggml_tensor * fmap   = ggml_new_tensor_2d(fctx, GGML_TYPE_I32, F_EXP, F_ROWS);
        ggml_tensor * fctrl  = ggml_new_tensor_1d(fctx, GGML_TYPE_I32, GGML_MOE_OG_CTRL_BYTES_EXACT / 4);
        ggml_tensor * fstats = ggml_new_tensor_1d(fctx, GGML_TYPE_I8,  (int64_t) sizeof(ggml_moe_og_exact_stats));
        ggml_tensor * fids   = ggml_new_tensor_1d(fctx, GGML_TYPE_I32, F_USED);
        ggml_tensor * fvids  = ggml_new_tensor_1d(fctx, GGML_TYPE_I32, F_USED * 2);
        ggml_tensor * fdn    = ggml_new_tensor_2d(fctx, GGML_TYPE_F32, F_DIM, F_SLOTS + F_VSTAGE);
        ggml_tensor * fup    = ggml_new_tensor_2d(fctx, GGML_TYPE_F32, F_DIM, F_SLOTS + F_VSTAGE);
        ggml_backend_buffer_t fbuf = ggml_backend_alloc_ctx_tensors_from_buft(fctx, buft);
        CHECK(fbuf != nullptr);
        ggml_backend_buffer_clear(fbuf, 0);

        const uint64_t up_src0 = (uint64_t) (uintptr_t) f_src_d;
        const uint64_t dn_src0 = (uint64_t) (uintptr_t) (f_src_d + (size_t) F_EXP * F_EB);
        const uint64_t up_dst  = (uint64_t) (uintptr_t) fup->data;
        const uint64_t dn_dst  = (uint64_t) (uintptr_t) fdn->data;

        f_ext->proto_tag                 = GGML_MOE_OG_PROTO_TAG_V2;
        f_ext->vstage_slots              = F_VSTAGE;
        f_ext->layers[0].group_row_mask[0] = 3ULL; // pooled rows 0 & 1 share the bank
        f_ext->layers[0].host_base[0]    = dn_src0; // op->src[3] = down_bank
        f_ext->layers[0].host_stride[0]  = F_EB;
        f_ext->layers[0].src_mode[0]     = GGML_MOE_OG_EXACT_SRC_DIRECT;
        f_ext->layers[0].host_base[1]    = up_src0; // op->src[4] = up_bank
        f_ext->layers[0].host_stride[1]  = F_EB;
        f_ext->layers[0].src_mode[1]     = GGML_MOE_OG_EXACT_SRC_DIRECT;
        f_ring->proto_tag                = GGML_MOE_OG_PROTO_TAG_V2;
        f_ring->exact_ext_ptr            = (uint64_t) (uintptr_t) f_ext_d;
        f_ring->exact_stats_ptr          = (uint64_t) (uintptr_t) fstats->data;

        // Faults 0..8 and positive control 9 on EXACT_BEGIN + WAIT_UP + WAIT_DOWN:
        //   0=up-only, 1=dup-up, 2=trunc-dn, 3=wrong-slot,
        //   4=live-hit collision (7->slot 0 while hit 0 owns slot 0),
        //   5=missing eviction invalidation of pooled owner (row 1 expert 5 owns slot 3),
        //   6=equal-sized swapped projection sources (dn_src->up_bank & up_src->dn_bank),
        //   7=duplicate wire update keys, 8=swapped RAM sources, 9=valid RAM sources
        for (int fault = 0; fault < 10; ++fault) {
            for (int k = 0; k < 2; ++k) {
                f_ext->layers[0].src_mode[k] = fault >= 8 ? GGML_MOE_OG_EXACT_SRC_RAM : GGML_MOE_OG_EXACT_SRC_DIRECT;
            }
            std::vector<int32_t> init_map((size_t) F_ROWS * F_EXP, F_SLOTS);
            init_map[0 * F_EXP + 0] = 0; init_map[0 * F_EXP + 1] = 1; init_map[0 * F_EXP + 2] = 2; // row 0 hits
            if (fault == 5) {
                init_map[1 * F_EXP + 5] = 3; // pooled unselected owner in row 1 holds slot 3!
            }
            ggml_backend_tensor_set(fmap, init_map.data(), 0, ggml_nbytes(fmap));
            ggml_moe_og_exact_stats zero_st = {};
            ggml_backend_tensor_set(fstats, &zero_st, 0, sizeof(zero_st));
            // Poison slot 0 with sentinel 0x33 to confirm live-hit collision (fault 4) never overwrites live slot 0!
            std::vector<uint8_t> slot0_before(F_EB, 0x33);
            ggml_backend_tensor_set(fup, slot0_before.data(), 0, F_EB);
            ggml_backend_tensor_set(fdn, slot0_before.data(), 0, F_EB);

            const int32_t qids[F_USED] = { 0, 1, 2, 7 };
            ggml_backend_tensor_set(fids, qids, 0, sizeof(qids));
            f_ring->error = 0;

            fault_worker_guard wg(f_ring, f_ext, [&](uint64_t seq, const ggml_moe_og_rec &, const ggml_moe_og_rec_ext &,
                                                     ggml_moe_og_rec * out, ggml_moe_og_rec_ext *) {
                if (fault >= 8) {
                    auto & ram = f_ext->ram[seq % GGML_MOE_OG_RING];
                    ram.seq = seq;
                    ram.src[0][0] = dn_src0 + 7 * F_EB;
                    ram.src[0][1] = up_src0 + 7 * F_EB;
                }
                out->upd[0][0] = 7;
                out->upd[0][1] = 3; // default: assign miss expert 7 -> slot 3
                out->n_upd = 1;
                if (fault == 0) { // up-only (0 down bytes)
                    out->copy[0] = { up_src0 + 7 * F_EB, up_dst + 3 * F_EB, F_EB };
                    out->n_copy = 1;
                } else if (fault == 1) { // duplicate up descriptor (same total bytes, 0 down)
                    out->copy[0] = { up_src0 + 7 * F_EB, up_dst + 3 * F_EB, F_EB };
                    out->copy[1] = { up_src0 + 7 * F_EB, up_dst + 3 * F_EB, F_EB };
                    out->n_copy = 2;
                } else if (fault == 2) { // truncated down descriptor
                    out->copy[0] = { up_src0 + 7 * F_EB, up_dst + 3 * F_EB, F_EB };
                    out->copy[1] = { dn_src0 + 7 * F_EB, dn_dst + 3 * F_EB, F_EB / 2 };
                    out->n_copy = 2;
                } else if (fault == 3) { // wrong slot (slot 4 instead of planned slot 3)
                    out->copy[0] = { up_src0 + 7 * F_EB, up_dst + 3 * F_EB, F_EB };
                    out->copy[1] = { dn_src0 + 7 * F_EB, dn_dst + 4 * F_EB, F_EB };
                    out->n_copy = 2;
                } else if (fault == 4) { // live-hit collision: assign 7 -> slot 0 while active hit 0 owns slot 0
                    out->upd[0][0] = 7; out->upd[0][1] = 0;
                    out->n_upd = 1;
                    out->copy[0] = { up_src0 + 7 * F_EB, up_dst + 0 * F_EB, F_EB };
                    out->copy[1] = { dn_src0 + 7 * F_EB, dn_dst + 0 * F_EB, F_EB };
                    out->n_copy = 2;
                } else if (fault == 5) { // missing pooled eviction invalidation: row 1 expert 5 still mapped to slot 3!
                    out->upd[0][0] = 7; out->upd[0][1] = 3;
                    out->n_upd = 1;
                    out->copy[0] = { up_src0 + 7 * F_EB, up_dst + 3 * F_EB, F_EB };
                    out->copy[1] = { dn_src0 + 7 * F_EB, dn_dst + 3 * F_EB, F_EB };
                    out->n_copy = 2;
                } else if (fault == 6 || fault == 8) { // equal-sized swapped projection sources (dn_src->up_dst, up_src->dn_dst)
                    out->copy[0] = { dn_src0 + 7 * F_EB, up_dst + 3 * F_EB, F_EB };
                    out->copy[1] = { up_src0 + 7 * F_EB, dn_dst + 3 * F_EB, F_EB };
                    out->n_copy = 2;
                } else if (fault == 9) {
                    out->copy[0] = { up_src0 + 7 * F_EB, up_dst + 3 * F_EB, F_EB };
                    out->copy[1] = { dn_src0 + 7 * F_EB, dn_dst + 3 * F_EB, F_EB };
                    out->n_copy = 2;
                } else { // duplicate wire update keys
                    out->upd[0][0] = 7; out->upd[0][1] = 4;
                    out->upd[1][0] = 7; out->upd[1][1] = 3;
                    out->n_upd = 2;
                    out->copy[0] = { up_src0 + 7 * F_EB, up_dst + 3 * F_EB, F_EB };
                    out->copy[1] = { dn_src0 + 7 * F_EB, dn_dst + 3 * F_EB, F_EB };
                    out->n_copy = 2;
                }
            });

            ggml_init_params gp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * beg = llama_moe_og_exact_build_begin(gctx, fids, fmap, fctrl, f_ring_d, 0, 0, F_SLOTS, F_USED, 2000, fdn, fup, nullptr, true);
            ggml_tensor * wup = llama_moe_og_exact_build_wait_up(gctx, beg, fmap, fctrl, f_ring_d, 0, 0, F_SLOTS, F_USED, 2000, fids);
            ggml_tensor * wdn = llama_moe_og_exact_build_wait_down(gctx, wup, fmap, fctrl, f_ring_d, 0, 0, F_SLOTS, F_USED, 2000);
            ggml_set_output(wdn);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, beg);
            ggml_build_forward_expand(gf, wup);
            ggml_build_forward_expand(gf, wdn);
            ggml_gallocr_t ga = ggml_gallocr_new(buft);
            CHECK(ggml_gallocr_alloc_graph(ga, gf));
            CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(main_b);
            exact_sync(main_b);
            CHECK(wg.wait_served(ggml_moe_og_load_acq(&f_ring->last), 5000));
            wg.join();

            uint64_t cw[GGML_MOE_OG_CTRL_BYTES_EXACT / 8] = {};
            ggml_backend_tensor_get(fctrl, cw, 0, sizeof(cw));
            std::vector<int32_t> after_map((size_t) F_ROWS * F_EXP);
            ggml_backend_tensor_get(fmap, after_map.data(), 0, ggml_nbytes(fmap));
            ggml_moe_og_exact_stats st = {};
            ggml_backend_tensor_get(fstats, &st, 0, sizeof(st));

            if (fault == 9) {
                CHECK(ggml_moe_og_load_acq(&f_ring->error) == 0);
                CHECK(after_map[7] == 3 && st.exact_hits == 1 && st.errors == 0);
                ggml_gallocr_free(ga);
                ggml_free(gctx);
                continue;
            }
            CHECK(after_map == init_map);
            CHECK(ggml_moe_og_load_acq(&f_ring->error) != 0);
            CHECK(cw[GGML_MOE_OG_CTRL_STATE] == 2ULL);
            CHECK(cw[GGML_MOE_OG_CTRL_UP_VERDICT] == 2ULL && cw[GGML_MOE_OG_CTRL_DN_VERDICT] == 2ULL);
            CHECK(after_map[7] == F_SLOTS); // map_base NOT mutated on rejected response!
            if (fault == 4) {
                std::vector<uint8_t> slot0_up(F_EB), slot0_dn(F_EB);
                ggml_backend_tensor_get(fup, slot0_up.data(), 0, F_EB);
                ggml_backend_tensor_get(fdn, slot0_dn.data(), 0, F_EB);
                CHECK(slot0_up == slot0_before && slot0_dn == slot0_before); // live hit weights untouched!
            }
            CHECK(st.exact_hits == 0 && st.still_missing > 0 && st.errors > 0);
            ggml_gallocr_free(ga);
            ggml_free(gctx);
        }

        f_ext->layers[0].src_mode[0] = GGML_MOE_OG_EXACT_SRC_DIRECT;
        f_ext->layers[0].src_mode[1] = GGML_MOE_OG_EXACT_SRC_DIRECT;
        // Faults on EXACT_VERIFY: missing down, live-hit collision, equal-sized swapped sources -> ALL rejected!
        for (int vfault = 0; vfault < 3; ++vfault) {
            std::vector<int32_t> init_map((size_t) F_ROWS * F_EXP, F_SLOTS);
            init_map[0] = 0; init_map[1] = 1; init_map[2] = 2; init_map[3] = 3;
            ggml_backend_tensor_set(fmap, init_map.data(), 0, ggml_nbytes(fmap));
            const int32_t vq[F_USED * 2] = { 0, 1, 2, 9,   0, 1, 2, 12 }; // 9 guar miss, 12 spec miss
            ggml_backend_tensor_set(fvids, vq, 0, sizeof(vq));
            f_ring->error = 0;

            fault_worker_guard wg(f_ring, f_ext, [&](uint64_t, const ggml_moe_og_rec &, const ggml_moe_og_rec_ext &,
                                                     ggml_moe_og_rec * out, ggml_moe_og_rec_ext * out_ext) {
                if (vfault == 0) { // missing down copies
                    out->upd[0][0] = 9; out->upd[0][1] = 4;
                    out->n_upd = 1;
                    out->copy[0] = { up_src0 + 9  * F_EB, up_dst + 4 * F_EB, F_EB };
                    out->copy[1] = { up_src0 + 12 * F_EB, up_dst + (size_t) F_SLOTS * F_EB, F_EB };
                    out->n_copy = 2;
                    out_ext->has_out_slots = 1;
                    const int32_t os[8] = { 0, 1, 2, 4,  0, 1, 2, F_SLOTS };
                    memcpy(out_ext->out_slots, os, sizeof(os));
                } else if (vfault == 1) { // live-hit collision (9 -> slot 0 while active hit 0 owns slot 0)
                    out->upd[0][0] = 9; out->upd[0][1] = 0;
                    out->n_upd = 1;
                    out->copy[0] = { up_src0 + 9  * F_EB, up_dst + 0 * F_EB, F_EB };
                    out->copy[1] = { dn_src0 + 9  * F_EB, dn_dst + 0 * F_EB, F_EB };
                    out->copy[2] = { up_src0 + 12 * F_EB, up_dst + (size_t) F_SLOTS * F_EB, F_EB };
                    out->copy[3] = { dn_src0 + 12 * F_EB, dn_dst + (size_t) F_SLOTS * F_EB, F_EB };
                    out->n_copy = 4;
                    out_ext->has_out_slots = 1;
                    const int32_t os[8] = { 0, 1, 2, 0,  0, 1, 2, F_SLOTS };
                    memcpy(out_ext->out_slots, os, sizeof(os));
                } else { // swapped equal-sized projection sources
                    out->upd[0][0] = 9; out->upd[0][1] = 4;
                    out->n_upd = 1;
                    out->copy[0] = { dn_src0 + 9  * F_EB, up_dst + 4 * F_EB, F_EB };
                    out->copy[1] = { up_src0 + 9  * F_EB, dn_dst + 4 * F_EB, F_EB };
                    out->copy[2] = { dn_src0 + 12 * F_EB, up_dst + (size_t) F_SLOTS * F_EB, F_EB };
                    out->copy[3] = { up_src0 + 12 * F_EB, dn_dst + (size_t) F_SLOTS * F_EB, F_EB };
                    out->n_copy = 4;
                    out_ext->has_out_slots = 1;
                    const int32_t os[8] = { 0, 1, 2, 4,  0, 1, 2, F_SLOTS };
                    memcpy(out_ext->out_slots, os, sizeof(os));
                }
            });

            ggml_init_params gp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * ver = llama_moe_og_exact_build_verify(gctx, fvids, fmap, fctrl, f_ring_d, 0, 0, F_SLOTS, F_USED, 2000, 1, fdn, fup);
            ggml_set_output(ver);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, ver);
            ggml_gallocr_t ga = ggml_gallocr_new(buft);
            CHECK(ggml_gallocr_alloc_graph(ga, gf));
            CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(main_b);
            CHECK(wg.wait_served(ggml_moe_og_load_acq(&f_ring->last), 5000));
            wg.join();

            std::vector<int32_t> after_map((size_t) F_ROWS * F_EXP);
            ggml_backend_tensor_get(fmap, after_map.data(), 0, ggml_nbytes(fmap));
            CHECK(ggml_moe_og_load_acq(&f_ring->error) != 0);
            CHECK(after_map[9] == F_SLOTS); // map_base untouched!
            ggml_gallocr_free(ga);
            ggml_free(gctx);
        }

        // Fault 11: 50 ms timeout with NO worker -> no hang, in-range slots, ring->error & still_missing set
        {
            std::vector<int32_t> init_map((size_t) F_ROWS * F_EXP, F_SLOTS);
            ggml_backend_tensor_set(fmap, init_map.data(), 0, ggml_nbytes(fmap));
            ggml_moe_og_exact_stats zero_st = {};
            ggml_backend_tensor_set(fstats, &zero_st, 0, sizeof(zero_st));
            const int32_t qids[F_USED] = { 1, 2, 3, 4 };
            ggml_backend_tensor_set(fids, qids, 0, sizeof(qids));
            f_ring->error = 0;

            ggml_init_params gp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_tensor * beg = llama_moe_og_exact_build_begin(gctx, fids, fmap, fctrl, f_ring_d, 0, 0, F_SLOTS, F_USED, 50, fdn);
            ggml_tensor * w   = llama_moe_og_exact_build_wait(gctx, beg, fmap, fctrl, f_ring_d, 0, 0, F_SLOTS, F_USED, 50, fids);
            ggml_set_output(w);
            ggml_cgraph * gf = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf, beg);
            ggml_build_forward_expand(gf, w);
            ggml_gallocr_t ga = ggml_gallocr_new(buft);
            CHECK(ggml_gallocr_alloc_graph(ga, gf));
            CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(main_b);
            exact_sync(main_b);

            int32_t got_s[F_USED] = {};
            ggml_backend_tensor_get(w, got_s, 0, sizeof(got_s));
            for (int k = 0; k < F_USED; ++k) {
                CHECK(got_s[k] >= 0 && got_s[k] < F_SLOTS);
            }
            ggml_moe_og_exact_stats st = {};
            ggml_backend_tensor_get(fstats, &st, 0, sizeof(st));
            CHECK(ggml_moe_og_load_acq(&f_ring->error) != 0);
            CHECK(st.still_missing == F_USED && st.errors > 0 && st.exact_hits == 0);
            ggml_gallocr_free(ga);
            ggml_free(gctx);
        }

        v2_unbind(f_ring_d);
        ggml_backend_buffer_free(fbuf);
        ggml_free(fctx);
        ggml_backend_buffer_free(b_src);
        ggml_backend_buffer_free(b_ext);
        ggml_backend_buffer_free(b_ring);
        printf("ok 6: all 5 Blocker #3 GPU fault injections + 50 ms timeout rejected cleanly with zero map corruption\n");
    }

    // -----------------------------------------------------------------------------------------------
    // Test 7: Blocker #7 production acceptance-aware MTP verify parity on GPU vs independent reference
    //         (A-vs-B victim, widths 2..6 with 30 & 50 staging slots, 0/partial/full acceptance,
    //          duplicate routes, eager/captured replay count, GPU bank bytes & dev_map parity)
    // -----------------------------------------------------------------------------------------------
    {
        printf("7: Blocker #7 production MTP verify parity on GPU (A-vs-B victim, widths 2..6, 30 & 50 stages)\n");

        // 7a: A-vs-B victim test on GPU (4 permanent slots, 4 staging slots)
        {
            constexpr int32_t V_EXP = 32, V_SLOTS = 4, V_VSTAGE = 4, V_USED = 2, V_DIM = 128;
            const int32_t dims[1] = { V_DIM };
            prod_cache_harness h;
            CHECK(h.init(main_b, buft, host_buft, 1, V_EXP, V_SLOTS, V_VSTAGE, 1, dims, nullptr, /*exact=*/true));

            moe_cache_lru ref_lru;
            ref_lru.init(1, V_EXP, V_SLOTS);
            std::vector<std::vector<int32_t>> ref_sm(1, std::vector<int32_t>(V_EXP, ref_lru.empty));
            ref_lru.slot_map[0] = ref_sm[0].data();
            std::vector<moe_cache_lru::fill> rf, rc;
            size_t rh = 0;
            auto no_cpu = [](size_t) { return (size_t) 0; };

            // Warm both GPU cache and independent reference identically: {0,1}, {2,3}, {3,2} -> A=0 oldest, B=1 next
            const int32_t warms[3][2] = { {0, 1}, {2, 3}, {3, 2} };
            ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * ctx_i = ggml_init(ip);
            ggml_tensor * ids1 = ggml_new_tensor_1d(ctx_i, GGML_TYPE_I32, V_USED);
            ggml_tensor * ids2 = ggml_new_tensor_1d(ctx_i, GGML_TYPE_I32, V_USED * 2);
            ggml_backend_buffer_t bi = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, buft);
            CHECK(bi != nullptr);

            ggml_init_params gp = { 24 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);

            ggml_tensor * s1 = h.og->slots(gctx, ids1, 0, 0, V_SLOTS, V_USED);
            ggml_set_output(s1);
            ggml_cgraph * gf1 = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf1, s1);
            ggml_gallocr_t ga1 = ggml_gallocr_new(buft);
            CHECK(ggml_gallocr_alloc_graph(ga1, gf1));
            for (int w = 0; w < 3; ++w) {
                ggml_backend_tensor_set(ids1, warms[w], 0, sizeof(warms[w]));
                h.og->prepare();
                CHECK(ggml_backend_graph_compute(main_b, gf1) == GGML_STATUS_SUCCESS);
                CHECK(ref_lru.plan(0, warms[w], V_USED, 1, V_USED, 0, no_cpu, rf, rc, rh, true));
            }
            h.og->quiesce();
            const int32_t slot_A = ref_sm[0][0];
            const int32_t slot_B = ref_sm[0][1];

            // Verify batch: row 0 (guaranteed) = [X=10, C=2], row 1 (rejected) = [A=0, D=3]
            ggml_tensor * vs   = h.og->exact_verify(gctx, ids2, 0, 0, V_SLOTS, V_USED, /*n_guaranteed=*/1, h.banks[0]);
            ggml_tensor * vrow = ggml_get_rows(gctx, h.banks[0], vs);
            ggml_set_output(vs); ggml_set_output(vrow);
            ggml_cgraph * gf2 = ggml_new_graph(gctx);
            ggml_build_forward_expand(gf2, vs);
            ggml_build_forward_expand(gf2, vrow);
            ggml_gallocr_t ga2 = ggml_gallocr_new(buft);
            CHECK(ggml_gallocr_alloc_graph(ga2, gf2));

            const int32_t vids[4] = { 10, 2,  0, 3 };
            ggml_backend_tensor_set(ids2, vids, 0, sizeof(vids));
            h.og->prepare();
            CHECK(ggml_backend_graph_compute(main_b, gf2) == GGML_STATUS_SUCCESS);
            // Both row 0 and row 1 must read exact weights during verify execution!
            std::vector<float> got_r(4 * V_DIM);
            ggml_backend_tensor_get(vrow, got_r.data(), 0, ggml_nbytes(vrow));
            for (int k = 0; k < 4; ++k) {
                CHECK(memcmp(got_r.data() + (size_t) k * V_DIM,
                             (const float *) h.host_ptr[0] + (size_t) vids[k] * V_DIM,
                             (size_t) V_DIM * sizeof(float)) == 0);
            }

            // Commit ONLY row 0 -> accepted-only demand MUST evict A (NOT B), materialize X=10 in slot_A, and reconcile dev_map!
            h.commit_verify(/*n_accepted_rows=*/1);
            h.og->prepare();
            CHECK(ref_lru.plan(0, vids, V_USED, 1, V_USED, 0, no_cpu, rf, rc, rh, true));
            CHECK(check_lru_equal(h.lru, ref_lru, h.slot_maps, ref_sm));
            CHECK(ref_sm[0][0] == ref_lru.empty && ref_sm[0][1] == slot_B && ref_sm[0][10] == slot_A);

            std::vector<int32_t> dm(V_EXP);
            ggml_backend_tensor_get(h.og->dev_map(), dm.data(), 0, ggml_nbytes(h.og->dev_map()));
            CHECK(dm == ref_sm[0]);
            std::vector<float> bank_got((size_t) (V_SLOTS + V_VSTAGE) * V_DIM);
            ggml_backend_tensor_get(h.banks[0], bank_got.data(), 0, ggml_nbytes(h.banks[0]));
            for (int32_t s = 0; s < V_SLOTS; ++s) {
                const int32_t k = ref_lru.key_of[s];
                CHECK(k >= 0);
                CHECK(memcmp(bank_got.data() + (size_t) s * V_DIM,
                             (const float *) h.host_ptr[0] + (size_t) ref_lru.key_expert(k) * V_DIM,
                             (size_t) V_DIM * sizeof(float)) == 0);
            }
            ggml_gallocr_free(ga2); ggml_gallocr_free(ga1);
            ggml_free(gctx);
            ggml_backend_buffer_free(bi);
            ggml_free(ctx_i);
        }

        // 7b: Multi-width GPU stress (widths 2..4 with vstage=30 & widths 5..6 with vstage=50, captured replay)
        for (int cfg = 0; cfg < 2; ++cfg) {
            const int32_t V_VSTAGE = (cfg == 0) ? 30 : 50;
            const int32_t W_MIN    = (cfg == 0) ? 2 : 5;
            const int32_t W_MAX    = (cfg == 0) ? 4 : 6;
            constexpr int32_t V_EXP = 256, V_SLOTS = 48, V_USED = 10, V_DIM = 128;
            const int32_t dims[1] = { V_DIM };

            prod_cache_harness h;
            CHECK(h.init(main_b, buft, host_buft, 1, V_EXP, V_SLOTS, V_VSTAGE, 1, dims, nullptr, /*exact=*/true));
            moe_cache_lru ref_lru;
            ref_lru.init(1, V_EXP, V_SLOTS);
            std::vector<std::vector<int32_t>> ref_sm(1, std::vector<int32_t>(V_EXP, ref_lru.empty));
            ref_lru.slot_map[0] = ref_sm[0].data();
            auto no_cpu = [](size_t) { return (size_t) 0; };

            uint32_t rng = 0x77112233u ^ (uint32_t) (cfg * 99991);
            auto next_u32 = [&]() {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                return rng;
            };

            for (int width = W_MIN; width <= W_MAX; ++width) {
                const int n_ids = width * V_USED;
                const int n_rounds = (width == W_MAX) ? 12 : 4;
                ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
                ggml_context * ctx_i = ggml_init(ip);
                ggml_tensor * vids_t = ggml_new_tensor_1d(ctx_i, GGML_TYPE_I32, n_ids);
                ggml_backend_buffer_t bi = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, buft);
                CHECK(bi != nullptr);

                ggml_init_params gp = { 24 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
                ggml_context * gctx = ggml_init(gp);

                ggml_tensor * vs   = h.og->exact_verify(gctx, vids_t, 0, 0, V_SLOTS, V_USED, /*n_guaranteed=*/1, h.banks[0]);
                ggml_tensor * vrow = ggml_get_rows(gctx, h.banks[0], vs);
                ggml_set_output(vs); ggml_set_output(vrow);
                ggml_cgraph * gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, vs);
                ggml_build_forward_expand(gf, vrow);
                ggml_gallocr_t ga = ggml_gallocr_new(buft);
                CHECK(ggml_gallocr_alloc_graph(ga, gf));

                std::vector<int32_t> h_vids(n_ids);
                std::vector<float>   got_r((size_t) n_ids * V_DIM);
                std::vector<int32_t> dm(V_EXP);
                std::vector<float>   bank_got((size_t) (V_SLOTS + V_VSTAGE) * V_DIM);

                const uint64_t rep0 = og_replays(GGML_MOE_OG_MODE_EXACT_VERIFY);
                for (int r = 0; r < n_rounds; ++r) {
                    for (int row = 0; row < width; ++row) {
                        for (int k = 0; k < V_USED; ++k) {
                            h_vids[row * V_USED + k] = (int32_t) (next_u32() % (uint32_t) V_EXP);
                        }
                    }
                    // Inject an explicit duplicate expert inside row 0 on even rounds
                    if ((r & 1) == 0) {
                        h_vids[1] = h_vids[0];
                    }
                    ggml_backend_tensor_set(vids_t, h_vids.data(), 0, ggml_nbytes(vids_t));
                    h.og->prepare();
                    CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
                    ggml_backend_tensor_get(vrow, got_r.data(), 0, ggml_nbytes(vrow));
                    for (int i = 0; i < n_ids; ++i) {
                        CHECK(memcmp(got_r.data() + (size_t) i * V_DIM,
                                     (const float *) h.host_ptr[0] + (size_t) h_vids[i] * V_DIM,
                                     (size_t) V_DIM * sizeof(float)) == 0);
                    }

                    const int32_t n_acc = (r % 4 == 0) ? 0 : (r % 4 == 1) ? 1 : (r % 4 == 2) ? width : std::min(width, 2);
                    h.commit_verify(n_acc);
                    h.og->prepare();
                    h.og->check_result();

                    std::vector<moe_cache_lru::fill> rf, rc;
                    size_t rh = 0;
                    for (int a = 0; a < n_acc; ++a) {
                        CHECK(ref_lru.plan(0, h_vids.data() + a * V_USED, V_USED, 1, V_USED, 0, no_cpu, rf, rc, rh, true));
                    }
                    CHECK(check_lru_equal(h.lru, ref_lru, h.slot_maps, ref_sm));
                    ggml_backend_tensor_get(h.og->dev_map(), dm.data(), 0, ggml_nbytes(h.og->dev_map()));
                    CHECK(dm == ref_sm[0]);
                    ggml_backend_tensor_get(h.banks[0], bank_got.data(), 0, ggml_nbytes(h.banks[0]));
                    for (int32_t s = 0; s < V_SLOTS; ++s) {
                        const int32_t k = ref_lru.key_of[s];
                        if (k >= 0) {
                            CHECK(memcmp(bank_got.data() + (size_t) s * V_DIM,
                                         (const float *) h.host_ptr[0] + (size_t) ref_lru.key_expert(k) * V_DIM,
                                         (size_t) V_DIM * sizeof(float)) == 0);
                        }
                    }
                }
                const uint64_t verify_replays = og_replays(GGML_MOE_OG_MODE_EXACT_VERIFY) - rep0;
                printf("verify width=%d graph replays=%llu\n", width, (unsigned long long) verify_replays);
                CHECK(check_replays(verify_replays));
                ggml_gallocr_free(ga);
                ggml_free(gctx);
                ggml_backend_buffer_free(bi);
                ggml_free(ctx_i);
            }
        }
        // Alternate verify and both replay variants with identical dimensions.
        {
            constexpr int32_t V_EXP = 64, V_SLOTS = 16, V_VSTAGE = 12, V_USED = 4, V_DIM = 128;
            const int32_t dims[1] = { V_DIM };
            prod_cache_harness h;
            CHECK(h.init(main_b, buft, host_buft, 1, V_EXP, V_SLOTS, V_VSTAGE, 1, dims, nullptr, /*exact=*/true));
            moe_cache_lru ref_lru;
            ref_lru.init(1, V_EXP, V_SLOTS);
            std::vector<std::vector<int32_t>> ref_sm(1, std::vector<int32_t>(V_EXP, ref_lru.empty));
            ref_lru.slot_map[0] = ref_sm[0].data();
            auto no_cpu = [](size_t) { return (size_t) 0; };

            ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * ctx_i = ggml_init(ip);
            ggml_tensor * vids_t = ggml_new_tensor_1d(ctx_i, GGML_TYPE_I32, 2 * V_USED);
            ggml_backend_buffer_t bi = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, buft);
            CHECK(bi != nullptr);

            struct vcase_cfg { int32_t guar; int32_t skip; bool is_replay; int32_t n_acc; };
            const vcase_cfg vcases[3] = {
                { 1, 0, false, 1 }, // ordinary verify (2 rows, 1 guar, 1 spec)
                { 2, 0, true,  2 }, // zero-skip replay (2 rows, 2 guar, 0 skip)
                { 1, 1, true,  1 }, // skip-prefix replay (2 rows, 1 skip, 1 newly accepted)
            };

            ggml_init_params gp = { 48 * ggml_tensor_overhead() + 3 * ggml_graph_overhead(), nullptr, true };
            ggml_context * gctx = ggml_init(gp);
            ggml_cgraph  * gfs[3]   = {};
            ggml_tensor  * vrows[3] = {};
            ggml_gallocr_t gas[3]   = {};
            for (int c = 0; c < 3; ++c) {
                ggml_tensor * vs = h.og->exact_verify(gctx, vids_t, 0, 0, V_SLOTS, V_USED,
                        vcases[c].guar, h.banks[0], nullptr, nullptr, vcases[c].skip, vcases[c].is_replay);
                CHECK(vs != nullptr && ggml_backend_dev_supports_op(dev, vs));
                vrows[c] = ggml_get_rows(gctx, h.banks[0], vs);
                ggml_set_output(vs);
                ggml_set_output(vrows[c]);
                gfs[c] = ggml_new_graph(gctx);
                ggml_build_forward_expand(gfs[c], vs);
                ggml_build_forward_expand(gfs[c], vrows[c]);
                gas[c] = ggml_gallocr_new(buft);
                CHECK(ggml_gallocr_alloc_graph(gas[c], gfs[c]));
            }

            std::vector<float>   got_r((size_t) 2 * V_USED * V_DIM);
            std::vector<int32_t> dm(V_EXP);
            uint64_t variant_replays[3] = { 0, 0, 0 };
            for (int rep = 0; rep < 4; ++rep) {
                for (int c = 0; c < 3; ++c) {
                    const int base_e = (rep * 17 + c * 7) % (V_EXP - 8);
                    const int32_t q[8] = {
                        base_e + 0, base_e + 1, base_e + 2, base_e + 3,
                        base_e + 0, base_e + 4, base_e + 5, base_e + 6,
                    };
                    ggml_backend_tensor_set(vids_t, q, 0, sizeof(q));
                    h.og->prepare();
                    const uint64_t r0 = og_replays(GGML_MOE_OG_MODE_EXACT_VERIFY);
                    CHECK(ggml_backend_graph_compute(main_b, gfs[c]) == GGML_STATUS_SUCCESS);
                    variant_replays[c] += (og_replays(GGML_MOE_OG_MODE_EXACT_VERIFY) - r0);

                    ggml_backend_tensor_get(vrows[c], got_r.data(), 0, ggml_nbytes(vrows[c]));
                    for (int i = 0; i < 8; ++i) {
                        CHECK(memcmp(got_r.data() + (size_t) i * V_DIM,
                                     (const float *) h.host_ptr[0] + (size_t) q[i] * V_DIM,
                                     (size_t) V_DIM * sizeof(float)) == 0);
                    }
                    h.commit_verify(vcases[c].n_acc);
                    h.og->prepare();
                    h.og->check_result();

                    std::vector<moe_cache_lru::fill> rf, rc;
                    size_t rh = 0;
                    for (int a = 0; a < vcases[c].n_acc; ++a) {
                        CHECK(ref_lru.plan(0, q + (vcases[c].skip + a) * V_USED, V_USED, 1, V_USED, 0, no_cpu, rf, rc, rh, true));
                    }
                    CHECK(check_lru_equal(h.lru, ref_lru, h.slot_maps, ref_sm));
                    ggml_backend_tensor_get(h.og->dev_map(), dm.data(), 0, ggml_nbytes(h.og->dev_map()));
                    CHECK(dm == ref_sm[0]);
                }
            }
            for (int c = 0; c < 3; ++c) {
                CHECK(check_replays(variant_replays[c]));
                ggml_gallocr_free(gas[c]);
            }
            ggml_free(gctx);
            ggml_backend_buffer_free(bi);
            ggml_free(ctx_i);
        }
        printf("ok 7: Blocker #7 GPU MTP verify (A-vs-B victim, widths 2..6 @ 30/50 stages, 0/partial/full acc, replay variants, bank+map parity) passed\n");
    }

    // -----------------------------------------------------------------------------------------------
    // Test 8: Two independent CUDA contexts on the same GPU (B4/S4 isolation & clean teardown)
    // -----------------------------------------------------------------------------------------------
    {
        printf("8: Two independent CUDA contexts on the same GPU (B4/S4 isolation)\n");
        ggml_backend_t second_b = ggml_backend_dev_init(dev, nullptr);
        CHECK(second_b != nullptr);
        constexpr int32_t T_EXP = 64, T_SLOTS = 16, T_USED = 4, DIM = 128;
        const int32_t dims[1] = { DIM };
        prod_cache_harness ha, hb;
        CHECK(ha.init(main_b,   buft, host_buft, 1, T_EXP, T_SLOTS, 0, 1, dims, nullptr, /*exact=*/true));
        CHECK(hb.init(second_b, buft, host_buft, 1, T_EXP, T_SLOTS, 0, 1, dims, nullptr, /*exact=*/true));

        ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx_i = ggml_init(ip);
        ggml_tensor * ia = ggml_new_tensor_1d(ctx_i, GGML_TYPE_I32, T_USED);
        ggml_tensor * ib = ggml_new_tensor_1d(ctx_i, GGML_TYPE_I32, T_USED);
        ggml_backend_buffer_t bi = ggml_backend_alloc_ctx_tensors_from_buft(ctx_i, buft);
        CHECK(bi != nullptr);

        ggml_init_params gp = { 32 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);

        ggml_tensor * ba = ha.og->exact_begin(gctx, ia, 0, 0, T_SLOTS, T_USED, ha.banks[0]);
        ggml_tensor * wa = ha.og->exact_wait(gctx, ba, 0, 0, T_SLOTS, T_USED, ia);
        ggml_tensor * ra = ggml_get_rows(gctx, ha.banks[0], wa);
        ggml_set_output(ra);
        ggml_cgraph * gfa = ggml_new_graph(gctx);
        ggml_build_forward_expand(gfa, ba); ggml_build_forward_expand(gfa, ra);

        ggml_tensor * bb = hb.og->exact_begin(gctx, ib, 0, 0, T_SLOTS, T_USED, hb.banks[0]);
        ggml_tensor * wb = hb.og->exact_wait(gctx, bb, 0, 0, T_SLOTS, T_USED, ib);
        ggml_tensor * rb = ggml_get_rows(gctx, hb.banks[0], wb);
        ggml_set_output(rb);
        ggml_cgraph * gfb = ggml_new_graph(gctx);
        ggml_build_forward_expand(gfb, bb); ggml_build_forward_expand(gfb, rb);

        ggml_gallocr_t gaa = ggml_gallocr_new(buft);
        ggml_gallocr_t gab = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(gaa, gfa));
        CHECK(ggml_gallocr_alloc_graph(gab, gfb));

        std::vector<float> got_a((size_t) T_USED * DIM), got_b((size_t) T_USED * DIM);
        for (int r = 0; r < 16; ++r) {
            const int32_t qa[4] = { (r * 4) % T_EXP, (r * 4 + 1) % T_EXP, (r * 4 + 2) % T_EXP, (r * 4 + 3) % T_EXP };
            const int32_t qb[4] = { (r * 3 + 5) % T_EXP, (r * 3 + 6) % T_EXP, (r * 3 + 7) % T_EXP, (r * 3 + 8) % T_EXP };
            ggml_backend_tensor_set(ia, qa, 0, sizeof(qa));
            ggml_backend_tensor_set(ib, qb, 0, sizeof(qb));
            ha.og->prepare();
            hb.og->prepare();
            CHECK(ggml_backend_graph_compute(main_b,   gfa) == GGML_STATUS_SUCCESS);
            CHECK(ggml_backend_graph_compute(second_b, gfb) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(ra, got_a.data(), 0, ggml_nbytes(ra));
            ggml_backend_tensor_get(rb, got_b.data(), 0, ggml_nbytes(rb));
            for (int k = 0; k < 4; ++k) {
                CHECK(memcmp(got_a.data() + (size_t) k * DIM, (const float *) ha.host_ptr[0] + (size_t) qa[k] * DIM, (size_t) DIM * sizeof(float)) == 0);
                CHECK(memcmp(got_b.data() + (size_t) k * DIM, (const float *) hb.host_ptr[0] + (size_t) qb[k] * DIM, (size_t) DIM * sizeof(float)) == 0);
            }
        }
        ha.og->quiesce(); ha.og->check_result();
        hb.og->quiesce(); hb.og->check_result();
        ggml_gallocr_free(gab); ggml_gallocr_free(gaa);
        ggml_free(gctx);
        ggml_backend_buffer_free(bi);
        ggml_free(ctx_i);
        hb.teardown();
        ha.teardown();
        ggml_backend_free(second_b);
        printf("ok 8: two independent CUDA contexts on one GPU isolated & torn down cleanly\n");
    }

    // -----------------------------------------------------------------------------------------------
    // Test 9: Should-Fix #2 real production llama_moe_cache + native GGML_TYPE_MXFP4 MUL_MAT_ID
    //         integration fixture (2-layer LLM_ARCH_NEMOCHONK, C-off vs whole-expert vs proj-pipe
    //         vs real llama_moe_verify_begin_v2/commit with actual GPU host->bank ONEGRAPH evictions)
    // -----------------------------------------------------------------------------------------------
    {
        printf("9: Should-Fix #2 production llama_moe_cache + native MXFP4 MUL_MAT_ID integration fixture\n");
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        CHECK(cpu_dev != nullptr);
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);
        CHECK(cpu_buft != nullptr);

        nemochonk_fixture_cfg cfg;
        cfg.n_expert_used = 10;
        cfg.bias_step     = 0.0f; // more experts than slots over the steps, so that the arms evict
        set_env_var("LLAMA_MOE_CACHE_SLOTS", "16");
        struct gguf_context * gctx = nemochonk_fixture_make_gguf(cfg);
        CHECK(gctx != nullptr);

        ggml_backend_dev_t devs[2] = { dev, nullptr };
        const llama_model_tensor_buft_override ov[2] = {
            { "blk\\.1\\.ffn_(up|down)_exps\\.weight", cpu_buft },
            { nullptr, nullptr },
        };
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers          = 99;
        mp.devices               = devs;
        mp.tensor_buft_overrides = ov;
        mp.progress_callback     = [](float, void *) { return true; };

        llama_model * model = llama_model_init_from_user(gctx, nemochonk_fixture_set_tensor_data, &cfg, mp);
        gguf_free(gctx);
        CHECK(model != nullptr);

        constexpr int N_STEPS = 16;
        std::vector<llama_token> toks(N_STEPS);
        for (int i = 0; i < N_STEPS; ++i) {
            toks[i] = (llama_token) ((i * 19 + 5) % (int) cfg.n_vocab);
        }

        auto run_prod_arm = [&](const char * exact_env, const char * proj_env, int expect_mode,
                                std::vector<float> & out_all, bool early = false) -> bool {
            set_env_var("LLAMA_MOE_ONEGRAPH", "1");
            set_env_var("LLAMA_NANO_EARLY_DEMAND", early ? "1" : "0");
            set_env_var("LLAMA_NANO_EXACT_PF", exact_env);
            set_env_var("LLAMA_NANO_EXACT_PF_PROJ", proj_env);
            set_env_var("LLAMA_NANO_EXACT_PF_VERIFY", "0");
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = cfg.n_ctx;
            cp.n_batch         = 16;
            cp.n_ubatch        = 16;
            cp.n_threads       = 2;
            cp.n_threads_batch = 2;
            cp.moe_prefetch    = early ? 1 : 0;
            cp.moe_cache_size  = 2u * 1024u * 1024u;
            llama_context * lctx = llama_init_from_model(model, cp);
            if (!lctx) {
                return false;
            }
            // Verify real production src/models/nemochonk.cpp graph topology for this arm
            ggml_cgraph * gf = llama_graph_reserve(lctx, 1, 1, 1);
            if (!gf) {
                llama_free(lctx);
                return false;
            }
            int idx_attn = -1, idx_logits = -1, idx_og = -1;
            int idx_beg = -1, idx_w = -1, idx_wup = -1, idx_wdn = -1;
            const int n_nodes = ggml_graph_n_nodes(gf);
            for (int i = 0; i < n_nodes; ++i) {
                const ggml_tensor * node = ggml_graph_node(gf, i);
                if (!node || !node->name[0]) { continue; }
                if (std::strcmp(node->name, "attn_norm-1") == 0 && idx_attn < 0)                 { idx_attn   = i; }
                if (std::strcmp(node->name, "ffn_moe_logits-1") == 0 && idx_logits < 0)          { idx_logits = i; }
                if (std::strcmp(node->name, "ffn_moe_og_slots-1") == 0 && idx_og < 0)            { idx_og     = i; }
                if (std::strcmp(node->name, "ffn_moe_og_exact_begin-1") == 0 && idx_beg < 0)     { idx_beg    = i; }
                if (std::strcmp(node->name, "ffn_moe_og_exact_wait-1") == 0 && idx_w < 0)        { idx_w      = i; }
                if (std::strcmp(node->name, "ffn_moe_og_exact_wait_up-1") == 0 && idx_wup < 0)   { idx_wup    = i; }
                if (std::strcmp(node->name, "ffn_moe_og_exact_wait_down-1") == 0 && idx_wdn < 0) { idx_wdn    = i; }
            }
            bool ok = false;
            if (expect_mode == 0) {
                // GGML_CUDA_SHORTCUT_MIXER_OVERLAP (default on) moves the router in front of the attention, the order of the
                // model code is only left with it off
                const char * overlap  = getenv("GGML_CUDA_SHORTCUT_MIXER_OVERLAP");
                const char * defaults = getenv("LLAMA_DEFAULTS");
                const bool   in_order = (overlap && std::strcmp(overlap, "0") == 0) || (defaults && std::strcmp(defaults, "legacy") == 0);
                ok = idx_attn >= 0 && idx_logits >= 0 && (!in_order || idx_logits > idx_attn) && idx_og > idx_logits && idx_beg < 0;
            } else if (expect_mode == 1) {
                ok = (idx_beg >= 0 && idx_attn > idx_beg && idx_w > idx_attn && idx_wup < 0);
            } else {
                ok = (idx_beg >= 0 && idx_attn > idx_beg && idx_wup > idx_attn && idx_wdn > idx_wup);
            }
            out_all.clear();
            for (int s = 0; ok && s < N_STEPS; ++s) {
                std::vector<float> step_l;
                ok = nemochonk_fixture_decode_batch(lctx, { toks[s] }, (llama_pos) s, 0, cfg.n_vocab, step_l);
                for (float v : step_l) {
                    if (!std::isfinite(v)) { ok = false; break; }
                }
                out_all.insert(out_all.end(), step_l.begin(), step_l.end());
            }
            llama_moe_og_stats st;
            ok = ok && lctx->get_moe_cache() && lctx->get_moe_cache()->og_stats(1, st);
            const auto & ex = st.exact;
            const uint64_t bytes = 2ULL * cfg.n_ff * cfg.moe_latent / 32 * 17;
            ok = ok && st.slots == 16 && st.visits == N_STEPS && st.clock == N_STEPS && st.misses > 0 &&
                    st.evictions > 0 && st.misses == st.evictions + st.filled && !ex.errors && !ex.still_missing;
            if (expect_mode == 0) {
                ok = ok && !ex.layers_begun && !ex.copied_experts;
            } else {
                ok = ok && ex.layers_begun == N_STEPS && ex.misses == st.misses && ex.exact_hits == ex.misses &&
                        ex.copied_experts == ex.misses && ex.copied_bytes == ex.misses * bytes;
            }
            printf("arm %d visits=%llu misses=%zu evictions=%llu copied=%llu\n", expect_mode,
                    (unsigned long long) st.visits, st.misses, (unsigned long long) st.evictions,
                    (unsigned long long) ex.copied_bytes);
            llama_free(lctx);
            return ok;
        };

        std::vector<float> logits_off, logits_whole, logits_proj;
        CHECK(run_prod_arm("0", "0", 0, logits_off));
        CHECK(run_prod_arm("1", "0", 1, logits_whole));
        CHECK(run_prod_arm("1", "1", 2, logits_proj));

        auto identical = [](const std::vector<float> & a, const std::vector<float> & b) {
            return !a.empty() && a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0 &&
                    std::all_of(a.begin(), a.end(), [](float v) { return std::isfinite(v); });
        };
        CHECK(identical(logits_off, logits_whole));
        CHECK(identical(logits_off, logits_proj));
        CHECK(run_prod_arm("1", "0", 1, logits_whole, true));
        CHECK(run_prod_arm("1", "1", 2, logits_proj, true));
        CHECK(identical(logits_off, logits_whole));
        CHECK(identical(logits_off, logits_proj));
        set_env_var("LLAMA_NANO_EARLY_DEMAND", nullptr);

        set_env_var("LLAMA_MOE_CACHE_SLOTS", "40");
        set_env_var("LLAMA_NANO_EXACT_PF_VSTAGE", "30");
        std::vector<float> reference;
        for (bool enabled : { false, true }) {
            set_env_var("LLAMA_NANO_EXACT_PF", enabled ? "1" : "0");
            set_env_var("LLAMA_NANO_EXACT_PF_VERIFY", enabled ? "1" : "0");
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = cfg.n_ctx;
            cp.n_batch = cp.n_ubatch = 16;
            cp.n_threads = cp.n_threads_batch = 2;
            cp.moe_prefetch = 0;
            cp.moe_cache_size = 4u * 1024u * 1024u;
            llama_context * ctx = llama_init_from_model(model, cp);
            CHECK(ctx && ctx->get_moe_cache());
            std::vector<float> all, logits;
            CHECK(nemochonk_fixture_decode_batch(ctx, { toks[0] }, 0, 0, cfg.n_vocab, logits));
            int pos = 1;
            int64_t expected_clock = 1;
            uint64_t visits = 0, replay_visits = 0, rows = 0;
            for (int width : { 2, 2, 3, 4 }) {
                std::vector<uint8_t> checkpoint(llama_state_seq_get_size(ctx, 0));
                CHECK(!checkpoint.empty());
                CHECK(llama_state_seq_get_data(ctx, checkpoint.data(), checkpoint.size(), 0) == checkpoint.size());
                const std::vector<llama_token> batch(toks.begin() + pos, toks.begin() + pos + width);
                const int skip = width == 2 && pos == 1 ? 1 : width == 4 ? 2 : 0;
                // Cancel, restore, accept a prefix, restore and replay the complete batch.
                for (int pass = 0; pass < 3; ++pass) {
                    if (pass > 0) {
                        CHECK(llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1));
                        CHECK(llama_state_seq_set_data(ctx, checkpoint.data(), checkpoint.size(), 0) == checkpoint.size());
                    }
                    const bool replay = pass == 2;
                    const int accepted = replay ? width - skip : pass == 1 ? skip : 0;
                    const uint64_t token = replay ? llama_moe_verify_begin_ex(ctx, 0, skip, width - skip, width, true)
                                                  : llama_moe_verify_begin_v2(ctx, 0, 1, width);
                    CHECK((token != 0) == enabled);
                    CHECK(nemochonk_fixture_decode_batch(ctx, batch, pos, 0, cfg.n_vocab, logits));
                    all.insert(all.end(), logits.begin(), logits.end());
                    if (enabled) {
                        CHECK(llama_moe_verify_commit_v2(ctx, 0, token, accepted));
                        ++visits;
                        replay_visits += replay;
                        rows += width;
                        expected_clock += accepted;
                        llama_moe_og_stats st;
                        CHECK(ctx->get_moe_cache()->og_stats(1, st) && st.slots == 40);
                        CHECK(st.verify.lookups == visits && st.verify.total_rows == rows);
                        CHECK(st.verify.replay_lookups == replay_visits && st.verify.committed_rounds == visits);
                        CHECK(st.verify.committed_rows == (uint64_t) (expected_clock - 1) && st.clock == expected_clock);
                        CHECK(!st.verify.unsupported_width && !st.verify.unsupported_vstage && !st.verify.unsupported_other);
                        CHECK(!st.verify.unsupported_graph && !st.verify.stage_overflow && st.verify.copied_bytes > 0);
                        printf("verify width=%d replay=%d accepted=%d lookups=%llu replay_lookups=%llu\n",
                                width, replay, accepted, (unsigned long long) visits, (unsigned long long) replay_visits);
                    }
                }
                pos += width;
            }
            if (enabled) {
                CHECK(identical(reference, all));
            } else {
                reference = std::move(all);
            }
            llama_free(ctx);
        }

        set_env_var("LLAMA_MOE_CACHE_SLOTS", "64");
        set_env_var("LLAMA_NANO_SPEC_CACHE", "1");
        for (int width : { 5, 6, 7, 8 }) {
            const std::vector<llama_token> batch(toks.begin(), toks.begin() + width);
            for (int stages : { 0, 30, 50 }) {
                set_env_var("LLAMA_NANO_EXACT_PF", stages ? "1" : "0");
                set_env_var("LLAMA_NANO_EXACT_PF_VERIFY", stages ? "1" : "0");
                set_env_var("LLAMA_NANO_EXACT_PF_VSTAGE", stages == 50 ? "50" : "30");
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = cfg.n_ctx;
                cp.n_batch = cp.n_ubatch = 16;
                cp.moe_prefetch = 0;
                cp.moe_cache_size = 8u * 1024u * 1024u;
                llama_context * ctx = llama_init_from_model(model, cp);
                CHECK(ctx && ctx->get_moe_cache());
                const uint64_t token = llama_moe_verify_begin_v2(ctx, 0, 1, width);
                CHECK((token != 0) == (stages != 0));
                if (token) {
                    CHECK(llama_moe_cache_verify(ctx, 0, width, 0));
                }
                std::vector<float> logits;
                CHECK(nemochonk_fixture_decode_batch(ctx, batch, 0, 0, cfg.n_vocab, logits));
                if (stages == 0) {
                    reference = std::move(logits);
                } else {
                    CHECK(identical(reference, logits));
                    const bool eligible = width <= 6 && stages == 50;
                    const int accepted = eligible ? width : width % 2 + 2;
                    llama_moe_og_stats st;
                    CHECK(llama_moe_cache_verify(ctx, 0, width, accepted));
                    if (!eligible) {
                        CHECK(ctx->get_moe_cache()->og_stats(1, st) && !st.clock && !st.filled);
                        CHECK(st.visits == 1);
                    }
                    CHECK(llama_moe_verify_commit_v2(ctx, 0, token, accepted));
                    CHECK(!llama_moe_verify_commit_v2(ctx, 0, token, accepted));
                    CHECK(ctx->get_moe_cache()->og_stats(1, st) && st.slots == 64);
                    CHECK(st.verify.lookups == (uint64_t) eligible);
                    CHECK(st.verify.unsupported_width == (uint64_t) (width > 6));
                    CHECK(st.verify.unsupported_vstage == (uint64_t) (width <= 6 && stages == 30));
                    CHECK(!st.verify.unsupported_other && !st.verify.unsupported_graph && !st.verify.stage_overflow);
                    CHECK(st.clock == accepted && st.verify.committed_rows == (uint64_t) accepted);
                }
                llama_free(ctx);
            }
        }

        set_env_var("LLAMA_NANO_SPEC_CACHE", nullptr);
        set_env_var("LLAMA_MOE_CACHE_SLOTS", "40");
        set_env_var("LLAMA_NANO_EXACT_PF_VSTAGE", "30");
        for (int accept_b : { 0, 2 }) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = cfg.n_ctx;
            cp.n_seq_max = 2;
            cp.n_batch = cp.n_ubatch = 16;
            cp.moe_prefetch = 0;
            cp.moe_cache_size = 4u * 1024u * 1024u;
            llama_context * ctx = llama_init_from_model(model, cp);
            CHECK(ctx && ctx->get_moe_cache());
            std::vector<float> logits;
            const uint64_t a = llama_moe_verify_begin_v2(ctx, 0, 1, 2);
            CHECK(a && nemochonk_fixture_decode_batch(ctx, { toks[0], toks[1] }, 0, 0, cfg.n_vocab, logits));
            const uint64_t b = llama_moe_verify_begin_v2(ctx, 1, 1, 2);
            CHECK(b && nemochonk_fixture_decode_batch(ctx, { toks[2], toks[3] }, 0, 1, cfg.n_vocab, logits));
            CHECK(llama_moe_verify_commit_v2(ctx, 0, a, 2));
            CHECK(llama_moe_verify_commit_v2(ctx, 1, b, accept_b));
            llama_moe_og_stats st;
            CHECK(ctx->get_moe_cache()->og_stats(1, st) && st.clock == 2 + accept_b && st.verify.lookups == 2);

            // Leave ordinary demand in flight across the fallback boundary, without fetching logits.
            llama_batch_ext * demand = llama_batch_ext_init(ctx);
            CHECK(demand);
            for (int seq = 0; seq < 2; ++seq) {
                const llama_pos pos = 2;
                const int idx = llama_batch_ext_add_token(demand, seq, toks[seq]);
                CHECK(idx >= 0 && llama_batch_ext_set_pos(demand, idx, &pos));
                CHECK(llama_batch_ext_set_output_logits(demand, idx, true));
            }
            CHECK(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, demand) == 0);
            llama_batch_ext_free(demand);

            llama_batch_ext * mixed = llama_batch_ext_init(ctx);
            CHECK(mixed);
            uint64_t tokens[2] = {};
            for (int seq = 0; seq < 2; ++seq) {
                tokens[seq] = accept_b ? llama_moe_verify_begin_ex(ctx, seq, 1, 1, 2, true)
                                       : llama_moe_verify_begin_v2(ctx, seq, 1, 2);
                CHECK(tokens[seq]);
                for (llama_pos pos = 3; pos < 5; ++pos) {
                    const int idx = llama_batch_ext_add_token(mixed, seq, toks[pos + 2 * seq]);
                    CHECK(idx >= 0 && llama_batch_ext_set_pos(mixed, idx, &pos));
                    CHECK(llama_batch_ext_set_output_logits(mixed, idx, true));
                }
            }
            CHECK(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, mixed) == 0);
            llama_batch_ext_free(mixed);
            CHECK(ctx->get_moe_cache()->og_stats(1, st) && st.clock == 4 + accept_b);
            CHECK(llama_moe_verify_commit_v2(ctx, 0, tokens[0], 1));
            CHECK(llama_moe_verify_commit_v2(ctx, 1, tokens[1], 1));
            CHECK(ctx->get_moe_cache()->og_stats(1, st) && st.clock == 6 + accept_b);
            CHECK(st.verify.unsupported_other > 0 && st.verify.lookups == 2);
            llama_free(ctx);
        }

        set_env_var("LLAMA_MOE_CACHE_SLOTS", nullptr);
        set_env_var("LLAMA_NANO_EXACT_PF_VSTAGE", "12");
        for (bool keep : { false, true }) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = cfg.n_ctx;
            cp.n_batch = cp.n_ubatch = 16;
            cp.moe_prefetch = 0;
            cp.moe_cache_size = 2u * 1024u * 1024u;
            llama_context * ctx = llama_init_from_model(model, cp);
            CHECK(ctx && ctx->get_moe_cache());
            auto * cache = ctx->get_moe_cache();
            const size_t size = cache->size();
            cache->og_exact_verify_submit(0, 1, 1, 2);
            CHECK(!cache->og_exact_verify_commit(0, 1, 1));
            cache->og_exact_verify_submit(0, 1, 1, 2);
            cache->og_exact_verify_detach(0, 1);
            CHECK(!cache->og_exact_verify_commit(0, 1, 1));
            const uint64_t token = llama_moe_verify_begin_v2(ctx, 0, 1, 2);
            std::vector<float> logits;
            CHECK(token && nemochonk_fixture_decode_batch(ctx, { toks[0], toks[1] }, 0, 0, cfg.n_vocab, logits));
            CHECK(cache->verify_tracker().submitted.active);
            if (keep) {
                cache->suspend_keep(size / 2);
            } else {
                cache->suspend();
            }
            CHECK(!cache->verify_tracker().submitted.active && cache->verify_tracker().detached_by_token.empty());
            CHECK(cache->suspended());
            if (!keep) {
                CHECK(cache->resize(size));
            }
            CHECK(cache->resume());
            CHECK(!llama_moe_verify_commit_v2(ctx, 0, token, 2));
            const uint64_t fresh = llama_moe_verify_begin_v2(ctx, 0, 1, 2);
            CHECK(fresh > token);
            cache->suspend();
            CHECK(cache->verify_tracker().armed_by_seq.empty() && cache->resume());
            CHECK(!llama_moe_verify_commit_v2(ctx, 0, fresh, 0));
            llama_free(ctx);
        }

        // Force capacity, max_batch and split-ubatch replay through the actual target graph.
        set_env_var("LLAMA_NANO_EARLY_DEMAND", "1");
        for (int mode : { 0, 1, 2 }) {
            set_env_var("LLAMA_MOE_CACHE_SLOTS", mode == 0 ? "32" : "64");
            set_env_var("LLAMA_MOE_CACHE_MAX_BATCH", mode == 1 ? "8" : "32");
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = cfg.n_ctx;
            cp.n_batch = 16;
            cp.n_ubatch = mode == 2 ? 2 : 16;
            cp.moe_prefetch = 1;
            cp.moe_cache_size = 4u * 1024u * 1024u;
            llama_context * ctx = llama_init_from_model(model, cp);
            CHECK(ctx && ctx->get_moe_cache());
            const int count = mode == 0 ? 4 : 9;
            const int skip = mode == 0 ? 2 : 6;
            if (mode != 2) {
                CHECK(!ctx->get_moe_cache()->get_slot_map(1, count, cfg.n_expert_used, false));
            }
            std::vector<float> logits;
            const uint64_t token = llama_moe_verify_begin_ex(ctx, 0, skip, count - skip, count, true);
            CHECK(token && nemochonk_fixture_decode_batch(ctx, std::vector<llama_token>(toks.begin(), toks.begin() + count),
                    0, 0, cfg.n_vocab, logits));
            llama_moe_og_stats stats;
            CHECK(ctx->get_moe_cache()->og_stats(1, stats) && stats.clock == 0);
            CHECK(llama_moe_verify_commit_v2(ctx, 0, token, count - skip));
            CHECK(ctx->get_moe_cache()->og_stats(1, stats));
            CHECK(stats.clock == count - skip && stats.verify.committed_rows == (uint64_t) (count - skip));
            CHECK(stats.verify.lookups == 0 && stats.verify.unsupported_other > 0 && stats.filled > 0);
            CHECK(!llama_moe_verify_commit_v2(ctx, 0, token, count - skip));
            llama_free(ctx);
        }
        set_env_var("LLAMA_MOE_CACHE_SLOTS", nullptr);
        set_env_var("LLAMA_MOE_CACHE_MAX_BATCH", nullptr);
        set_env_var("LLAMA_NANO_EARLY_DEMAND", nullptr);
        set_env_var("LLAMA_MOE_ONEGRAPH", nullptr);
        set_env_var("LLAMA_NANO_EXACT_PF", nullptr);
        set_env_var("LLAMA_NANO_EXACT_PF_PROJ", nullptr);
        set_env_var("LLAMA_NANO_EXACT_PF_VERIFY", nullptr);
        set_env_var("LLAMA_NANO_EXACT_PF_VSTAGE", nullptr);
        llama_model_free(model);
        printf("ok 9: production llama_moe_cache + native MXFP4 MUL_MAT_ID (C-off/whole/proj + real verify API) passed\n");
    }

    ggml_backend_free(main_b);
    printf("PASS test-moe-og-exact\n");
    return 0;
}
