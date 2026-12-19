// fork (ONEGRAPH, backlog #101): the doorbell handshake of ggml_moe_og_slots (ggml/include/ggml-moe-onegraph.h)
// against a host worker thread, on the first GPU. Not a ctest (needs a GPU); exits 0 with SKIP if there is none.
//   1. all hits, no worker: the kernel publishes a record per call and does not wait
//   2. misses, worker thread: the worker answers with copies (pinned host -> device bank) and slot map changes, which
//      the GPU carries out; many rounds of the same graph (so the backend may replay it as a captured CUDA graph)
//   3. a miss and no worker: the kernel times out, sets ring->error and writes in-range slots
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-moe-onegraph.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

static constexpr int N_EXPERT = 128;
static constexpr int N_ROWS   = 4;
static constexpr int N_SLOTS  = 80;  // >= 80: a lookup never reuses a slot
static constexpr int N_USED   = 10;
static constexpr int N_TOK    = 8;   // 80 ids: the widest record
static constexpr int EMPTY    = N_SLOTS;

static int slot_of(int row, int e) { return (e*7 + row*3) % N_SLOTS; }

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

    ggml_backend_buffer_t buf_ring = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_ring));
    CHECK(buf_ring && ggml_backend_buffer_get_type(buf_ring) == host_buft);
    auto * ring = (ggml_moe_og_ring *) ggml_backend_buffer_get_base(buf_ring);
    memset(ring, 0, sizeof(*ring));
    auto reg = ggml_backend_dev_backend_reg(dev);
    CHECK(reg);
    auto host_alias = (void * (*)(ggml_backend_t, void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_host_alias");
    auto count = (int64_t (*)(ggml_backend_t, const char *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fusion_count");
    CHECK(host_alias && count);
    void * ring_dev = host_alias(main_b, ring, sizeof(*ring));
    CHECK(ring_dev);

    // persistent tensors: map, ctrl, ids
    ggml_init_params pp = { 8*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(pp);
    ggml_tensor * map  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, N_EXPERT, N_ROWS);
    ggml_tensor * ctrl = ggml_new_tensor_1d(ctx_w, GGML_TYPE_I32, GGML_MOE_OG_CTRL_BYTES/4);
    ggml_tensor * ids  = ggml_new_tensor_1d(ctx_w, GGML_TYPE_I32, N_USED*N_TOK);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
    CHECK(buf_w);
    ggml_backend_buffer_clear(buf_w, 0);

    auto build = [&](ggml_context ** pctx, int row, int timeout_ms) {
        ggml_init_params gp = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        *pctx = ggml_init(gp);
        ggml_tensor * out = ggml_moe_og_slots(*pctx, ids, map, ctrl, ring_dev, row, 100 + row, N_SLOTS, N_USED, timeout_ms);
        ggml_cgraph * gf = ggml_new_graph(*pctx);
        ggml_build_forward_expand(gf, out);
        return std::make_pair(gf, out);
    };

    std::vector<int32_t> table((size_t) N_EXPERT*N_ROWS), host_ids(N_USED*N_TOK), got(N_USED*N_TOK);
    auto make_ids = [&](int round) {
        for (int t = 0; t < N_TOK; ++t) {
            for (int k = 0; k < N_USED; ++k) {
                host_ids[t*N_USED + k] = (round*13 + t*29 + k*17) % N_EXPERT;
            }
        }
    };

    // 1. all hits, no worker
    {
        printf("1: start\n");
        for (int r = 0; r < N_ROWS; ++r) {
            for (int e = 0; e < N_EXPERT; ++e) {
                table[(size_t) r*N_EXPERT + e] = slot_of(r, e);
            }
        }
        ggml_backend_tensor_set(map, table.data(), 0, ggml_nbytes(map));
        ggml_context * gctx; auto [gf, out] = build(&gctx, 1, 2000);
        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));
        for (int round = 0; round < 50; ++round) {
            make_ids(round);
            ggml_backend_tensor_set(ids, host_ids.data(), 0, ggml_nbytes(ids));
            CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
            for (int i = 0; i < N_USED*N_TOK; ++i) {
                CHECK(got[i] == slot_of(1, host_ids[i]));
            }
            ggml_moe_og_rec rec;
            const uint64_t s = ggml_moe_og_poll(ring, round + 1, &rec);
            CHECK(s == (uint64_t) round + 1 && rec.need == 0 && rec.layer == 101 && rec.n_ids == N_USED*N_TOK && rec.n_used == N_USED);
            CHECK(memcmp(rec.ids, host_ids.data(), sizeof(int32_t)*N_USED*N_TOK) == 0);
        }
        CHECK(ring->error == 0 && ring->last == 50);
        ggml_gallocr_free(ga); ggml_free(gctx);
        printf("ok 1: 50 all-hit lookups, no wait\n");
    }

    // 2. Poison the banks before each pair. Both gathers must see the uploads inside the graph.
    for (int mode : { 0, 1, 2, 3, 4 }) {
        const bool early = mode != 0 && mode != 4;
        const bool shared = mode == 2 || mode == 4;
        constexpr int rounds = 40;
        const int used = mode == 0 ? 8 : N_USED;
        const int rows = mode == 3 ? 7 : N_TOK;
        const int n_ids = used*rows;
        constexpr size_t bytes = 64*1024;
        const size_t span = n_ids*bytes;
        constexpr int counts[] = { 0, 1, 63, 64, 65, 127, 128, 192 };
        auto copies = [&](int round, int b) {
            const int n = counts[(round + b) % 8];
            return shared && b && !n ? 1 : n;
        };
        auto base = [=](int round, int b) { return (round*13 + b*23) % (N_EXPERT - n_ids + 1); };
        auto slot = [=](int round, int i) { return (i*17 + round*7) % n_ids; };

        const size_t host_bytes = 2*N_EXPERT*bytes;
        auto buf_host = ggml_backend_buft_alloc_buffer(host_buft, host_bytes);
        CHECK(buf_host && ggml_backend_buffer_get_type(buf_host) == host_buft);
        auto * hx = (float *) ggml_backend_buffer_get_base(buf_host);
        void * hx_dev = host_alias(main_b, hx, host_bytes);
        CHECK(hx_dev);
        for (size_t i = 0; i < host_bytes/sizeof(float); ++i) {
            hx[i] = float(i + 1);
        }
        auto offset = [&](int round, int b) { return (b*N_EXPERT + base(round, b))*bytes; };
        ggml_context * ctx_b = ggml_init({ 4*ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * bank[2] = {};
        ggml_tensor * input[2] = {};
        for (int b = 0; b < 2; ++b) {
            bank[b] = shared && b ? bank[0] : ggml_new_tensor_2d(ctx_b, GGML_TYPE_F32, bytes/sizeof(float), N_SLOTS);
            input[b] = ggml_new_tensor_1d(ctx_b, GGML_TYPE_I32, n_ids);
        }
        auto buf_b = ggml_backend_alloc_ctx_tensors_from_buft(ctx_b, buft);
        CHECK(buf_b);

        ggml_context * gctx = ggml_init({ 24*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        auto * gf = ggml_new_graph(gctx);
        ggml_tensor * lookup[2] = {};
        ggml_tensor * read[2] = {};
        auto publish = [&](int b, bool async) {
            lookup[b] = ggml_moe_og_slots(gctx, input[b], map, ctrl, ring_dev, b, 100 + b, N_SLOTS, used, 2000);
            if (async) {
                lookup[b]->op_params[5] = GGML_MOE_OG_EARLY;
            }
            ggml_set_output(lookup[b]);
            ggml_build_forward_expand(gf, lookup[b]);
        };
        auto consume = [&](int b) {
            auto * slots = ggml_reshape_2d(gctx, lookup[b], used, rows);
            if (lookup[b]->op_params[5] == GGML_MOE_OG_EARLY) {
                slots->src[1] = input[b];
            }
            read[b] = ggml_get_rows(gctx, bank[b], ggml_reshape_1d(gctx, slots, n_ids));
            ggml_set_output(read[b]);
            ggml_build_forward_expand(gf, read[b]);
        };
        publish(0, early);
        if (!shared) {
            publish(1, early);
        }
        ggml_build_forward_expand(gf, ggml_dup(gctx, input[0]));
        consume(0);
        if (shared) {
            publish(1, false); // every cold fill overwrites a hot slot
        }
        consume(1);
        auto ga = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));

        const int64_t async_before = count(main_b, "moe_og_async");
        const int64_t joins_before = count(main_b, "moe_og_join");
        const int64_t fallbacks_before = count(main_b, "moe_og_fallback");
        const int64_t replays_before = count(main_b, "cuda_graph_replays");
        CHECK(async_before >= 0 && joins_before >= 0 && fallbacks_before >= 0);
        const uint64_t first = ring->last + 1;
        std::atomic<bool> stop{false}, bad{false};
        std::thread worker([&] {
            uint64_t next = first;
            while (!stop.load() && next < first + 2*rounds) {
                ggml_moe_og_rec rec;
                const uint64_t s = ggml_moe_og_poll(ring, next, &rec);
                if (!s) { std::this_thread::yield(); continue; }
                const int round = int((next - first)/2);
                const int b = int((next - first)%2);
                if (s != next || rec.row != b || rec.layer != 100 + b || rec.need != 1 || rec.n_ids != n_ids || rec.n_used != used) {
                    bad = true;
                    return;
                }
                auto & out = ring->rec[s % GGML_MOE_OG_RING];
                out.n_upd = n_ids;
                for (int i = 0; i < n_ids; ++i) {
                    const int v = slot(round, i);
                    if (rec.ids[i] != base(round, b) + v) {
                        bad = true;
                        return;
                    }
                    out.upd[i][0] = b*N_EXPERT + rec.ids[i];
                    out.upd[i][1] = v;
                }
                // Split the same consecutive fills at both aligned and unaligned byte offsets.
                out.n_copy = copies(round, b);
                for (int i = 0; i < out.n_copy; ++i) {
                    const size_t lo = span*i/out.n_copy;
                    const size_t hi = span*(i + 1)/out.n_copy;
                    out.copy[i] = { (uintptr_t) hx_dev + offset(round, b) + lo, (uintptr_t) bank[b]->data + lo, hi - lo };
                }
                ggml_moe_og_answer(&out, s);
                ++next;
            }
        });
        auto run_pairs = [&]() -> int {
            std::vector<int32_t> empty(table), dmap(table.size());
            std::fill_n(empty.begin(), 2*N_EXPERT, EMPTY);
            std::vector<uint8_t> data(span);
            for (int round = 0; round < rounds; ++round) {
                ggml_backend_buffer_clear(buf_b, 0);
                ggml_backend_tensor_set(map, empty.data(), 0, ggml_nbytes(map));
                for (int b = 0; b < 2; ++b) {
                    for (int i = 0; i < n_ids; ++i) {
                        host_ids[i] = base(round, b) + slot(round, i);
                    }
                    ggml_backend_tensor_set(input[b], host_ids.data(), 0, ggml_nbytes(input[b]));
                    if (copies(round, b) == 0) {
                        ggml_backend_tensor_set(bank[b], (uint8_t *) hx + offset(round, b), 0, span);
                    }
                }
                CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
                CHECK(!bad && !ring->error && ring->last == first + 2*round + 1);
                ggml_backend_tensor_get(map, dmap.data(), 0, ggml_nbytes(map));
                for (int b = 0; b < 2; ++b) {
                    const auto * src = (const uint8_t *) hx + offset(round, b);
                    ggml_backend_tensor_get(lookup[b], got.data(), 0, ggml_nbytes(lookup[b]));
                    ggml_backend_tensor_get(read[b], data.data(), 0, span);
                    for (int i = 0; i < n_ids; ++i) {
                        const int v = slot(round, i);
                        CHECK(got[i] == v && dmap[b*N_EXPERT + base(round, b) + v] == v);
                        CHECK(memcmp(data.data() + i*bytes, src + v*bytes, bytes) == 0);
                    }
                    if (!shared || b) {
                        ggml_backend_tensor_get(bank[b], data.data(), 0, span);
                        CHECK(memcmp(data.data(), src, span) == 0);
                    }
                }
            }
            return 0;
        };
        const int rc = run_pairs();
        stop = true;
        worker.join();
        CHECK(rc == 0 && !bad);
        const int64_t launches = count(main_b, "moe_og_async") - async_before;
        const int64_t joins = count(main_b, "moe_og_join") - joins_before;
        const int64_t replays = count(main_b, "cuda_graph_replays") - replays_before;
        CHECK(count(main_b, "moe_og_fallback") == fallbacks_before);
        CHECK(early ? joins > 0 && joins + replays == rounds && launches == (shared ? 1 : 2)*joins : launches == 0 && joins == 0);
        const char * require_replay = std::getenv("GGML_TEST_REQUIRE_GRAPH_REPLAY");
        CHECK(!require_replay || !std::atoi(require_replay) || replays > 0);
        printf("ok 2: mode %d, %d pairs, %lld async launches, %lld joins, %lld replays\n",
                mode, rounds, (long long) launches, (long long) joins, (long long) replays);
        ggml_backend_tensor_set(map, table.data(), 0, ggml_nbytes(map));
        ggml_gallocr_free(ga);
        ggml_free(gctx);
        ggml_backend_buffer_free(buf_b);
        ggml_free(ctx_b);
        ggml_backend_buffer_free(buf_host);
    }

    // 2b. [B2] masked/sentinel bucket route IDs (-1, N_EXPERT sentinel, and padded smaller-bucket tail):
    //     both fast-hit path (need == 0) and miss-wakeup path (need == 1) MUST preserve -1 in out[t]
    //     with ZERO spurious cache misses and exact parity with non-ONEGRAPH slot_map lookup.
    {
        printf("2b: start (B2 masked/sentinel routes)\n");
        const int E_BUCKET = 32; // heterogeneous cold bucket (< N_EXPERT); [E_BUCKET..N_EXPERT) padded with -1
        std::vector<int32_t> btable(table);
        for (int e = 0; e < E_BUCKET; ++e) {
            btable[(size_t) 1 * N_EXPERT + e] = slot_of(1, e);
        }
        for (int e = E_BUCKET; e < N_EXPERT; ++e) {
            btable[(size_t) 1 * N_EXPERT + e] = -1; // padded tail of smaller bucket
        }
        ggml_backend_tensor_set(map, btable.data(), 0, ggml_nbytes(map));

        // 2b-i. Fast-hit path: valid hits + (-1) + (N_EXPERT sentinel) + (E_BUCKET padded-tail sentinel)
        ggml_context * gctx_h; auto [gf_h, out_h] = build(&gctx_h, 1, 2000);
        ggml_gallocr_t ga_h = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga_h, gf_h));
        for (int i = 0; i < N_USED * N_TOK; ++i) {
            if (i % 4 == 0)      { host_ids[i] = -1; }          // masked other-bucket route
            else if (i % 4 == 1) { host_ids[i] = N_EXPERT; }    // explicit sentinel == n_expert
            else if (i % 4 == 2) { host_ids[i] = E_BUCKET; }    // padded tail entry (map_row[e] == -1)
            else                 { host_ids[i] = (i * 5) % E_BUCKET; }
        }
        const uint64_t seq_before = ring->last;
        ggml_backend_tensor_set(ids, host_ids.data(), 0, ggml_nbytes(ids));
        CHECK(ggml_backend_graph_compute(main_b, gf_h) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out_h, got.data(), 0, ggml_nbytes(out_h));
        ggml_moe_og_rec rec_h;
        CHECK(ggml_moe_og_poll(ring, seq_before + 1, &rec_h) == seq_before + 1);
        CHECK(rec_h.need == 0); // ZERO spurious cache misses!
        for (int i = 0; i < N_USED * N_TOK; ++i) {
            const int e = host_ids[i];
            const int exp_slot = (e >= 0 && e < E_BUCKET) ? slot_of(1, e) : -1;
            CHECK(got[i] == exp_slot);
            CHECK(rec_h.ids[i] == ((e >= 0 && e < E_BUCKET) ? e : -1));
        }
        ggml_gallocr_free(ga_h); ggml_free(gctx_h);

        // 2b-ii. Miss-wakeup path: mix of hits, misses, -1, N_EXPERT sentinel, and padded tail E_BUCKET
        std::vector<int32_t> wtable_m(btable);
        for (int e = 0; e < E_BUCKET; ++e) {
            wtable_m[(size_t) 2 * N_EXPERT + e] = (e % 2 == 0) ? slot_of(2, e) : EMPTY; // even hit, odd miss
        }
        for (int e = E_BUCKET; e < N_EXPERT; ++e) {
            wtable_m[(size_t) 2 * N_EXPERT + e] = -1;
        }
        ggml_backend_tensor_set(map, wtable_m.data(), 0, ggml_nbytes(map));

        ggml_context * gctx_m; auto [gf_m, out_m] = build(&gctx_m, 2, 2000);
        ggml_gallocr_t ga_m = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga_m, gf_m));
        for (int i = 0; i < N_USED * N_TOK; ++i) {
            if (i % 5 == 0)      { host_ids[i] = -1; }
            else if (i % 5 == 1) { host_ids[i] = N_EXPERT; }
            else if (i % 5 == 2) { host_ids[i] = E_BUCKET + (i % 7); }
            else                 { host_ids[i] = (i * 3) % E_BUCKET; } // hits & misses
        }
        ggml_backend_tensor_set(ids, host_ids.data(), 0, ggml_nbytes(ids));
        std::atomic<bool> stop_m{false};
        std::atomic<bool> bad_worker_id{false};
        int waited_m = 0;
        const uint64_t first_m = ring->last + 1;
        std::thread worker_m([&] {
            uint64_t next = first_m;
            ggml_moe_og_rec rec;
            while (!stop_m.load()) {
                const uint64_t s = ggml_moe_og_poll(ring, next, &rec);
                if (s == 0) { std::this_thread::yield(); continue; }
                if (s != next || rec.layer != 102 || rec.row != 2 || rec.n_ids != N_USED*N_TOK) {
                    bad_worker_id = true;
                    return;
                }
                const int row = rec.row;
                ggml_moe_og_rec * out_r = &ring->rec[s % GGML_MOE_OG_RING];
                int nu = 0, next_slot = 40;
                for (int i = 0; i < rec.n_ids; ++i) {
                    const int e = rec.ids[i];
                    if (e < 0) {
                        continue; // masked/skipped route: ignore cleanly
                    }
                    if (e >= E_BUCKET) {
                        bad_worker_id = true;
                        continue;
                    }
                    int32_t & v = wtable_m[(size_t) row * N_EXPERT + e];
                    if (v >= N_SLOTS) {
                        v = next_slot++;
                        out_r->upd[nu][0] = row * N_EXPERT + e;
                        out_r->upd[nu][1] = v;
                        nu++;
                    }
                }
                if (rec.need) {
                    out_r->n_copy = 0;
                    out_r->n_upd  = nu;
                    ggml_moe_og_answer(out_r, s);
                    waited_m++;
                }
                return;
            }
        });

        const auto status = ggml_backend_graph_compute(main_b, gf_m);
        stop_m = true;
        worker_m.join();
        CHECK(status == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out_m, got.data(), 0, ggml_nbytes(out_m));
        CHECK(!bad_worker_id.load());
        CHECK(ring->error == 0);
        CHECK(waited_m == 1);
        for (int i = 0; i < N_USED * N_TOK; ++i) {
            const int e = host_ids[i];
            const int exp_slot = (e >= 0 && e < E_BUCKET) ? wtable_m[(size_t) 2 * N_EXPERT + e] : -1;
            CHECK(got[i] == exp_slot);
            if (e < 0 || e >= E_BUCKET) {
                CHECK(got[i] == -1);
            } else {
                CHECK(got[i] >= 0 && got[i] < N_SLOTS);
            }
        }
        ggml_gallocr_free(ga_m); ggml_free(gctx_m);
        ggml_backend_tensor_set(map, table.data(), 0, ggml_nbytes(map));
        printf("ok 2b: B2 masked/sentinel routes preserved -1 on hit & miss paths (0 spurious misses)\n");
    }

    // 3. a miss and no worker: timeout path
    {
        for (int e = 0; e < N_EXPERT; ++e) { table[(size_t) 3*N_EXPERT + e] = EMPTY; }
        ggml_backend_tensor_set(map, table.data() + (size_t) 3*N_EXPERT, (size_t) 3*N_EXPERT*sizeof(int32_t), N_EXPERT*sizeof(int32_t));
        ggml_context * gctx; auto [gf, out] = build(&gctx, 3, 50);
        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));
        make_ids(7);
        ggml_backend_tensor_set(ids, host_ids.data(), 0, ggml_nbytes(ids));
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ring->error == ring->last && ring->error != 0);
        for (int i = 0; i < N_USED*N_TOK; ++i) {
            CHECK(got[i] >= 0 && got[i] < N_SLOTS);
        }
        CHECK(ms >= 45.0 && ms < 2000.0);
        ggml_gallocr_free(ga); ggml_free(gctx);
        printf("ok 3: timeout after %.1f ms, ring->error = %llu, slots in range\n", ms, (unsigned long long) ring->error);
    }

    ggml_backend_buffer_free(buf_w);
    ggml_backend_buffer_free(buf_ring);
    ggml_free(ctx_w);
    ggml_backend_free(main_b);
    printf("PASS test-moe-onegraph\n");
    return 0;
}
