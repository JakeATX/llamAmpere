// fork (PFPRIOR): the ONEGRAPH prefetch submit node (ggml_moe_og_slots op mode 1, F32 router scores) with and without the
// router-id -> bank-local remap table of split hot/cold banks, on the first GPU. Not a ctest (needs a GPU); exits 0 with
// SKIP if there is none. For 1..8 score rows, every k/budget and both banks of a split layer, the submitted prefetch record
// must hold exactly the CPU reference: top-k router experts by the max score over the rows, kept only if they are in this
// bank (remap >= 0) and not resident (map >= n_slots), at most `budget` of them, in score order, as bank-local ids.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-moe-onegraph.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

static constexpr int N_ROUTE  = 512; // router width (scores)
static constexpr int N_EXPERT = 384; // bank map width (the widest bank)
static constexpr int N_ROWS   = 4;   // row 0: no remap (identity, N_EXPERT wide scores); rows 1/2: hot/cold banks; row 3: hot again
static constexpr int N_SLOTS  = 40;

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
    auto pf_bind = (void (*)(void *, void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_pf_bind");
    auto host_alias = (void * (*)(ggml_backend_t, void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_host_alias");
    CHECK(pf_bind && host_alias);

    ggml_backend_buffer_t buf_ring = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_ring));
    ggml_backend_buffer_t buf_pf   = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_pf_ring));
    CHECK(buf_ring && buf_pf);
    auto * ring = (ggml_moe_og_ring *) ggml_backend_buffer_get_base(buf_ring);
    auto * pf   = (ggml_moe_og_pf_ring *) ggml_backend_buffer_get_base(buf_pf);
    memset(ring, 0, sizeof(*ring));
    memset(pf, 0, sizeof(*pf));
    void * ring_dev = host_alias(main_b, ring, sizeof(*ring));
    void * pf_dev   = host_alias(main_b, pf, sizeof(*pf));
    CHECK(ring_dev && pf_dev);

    ggml_init_params pp = { 16*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(pp);
    ggml_tensor * ids    = ggml_new_tensor_1d(ctx_w, GGML_TYPE_I32, 2);
    ggml_tensor * map    = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, N_EXPERT, N_ROWS);
    ggml_tensor * remap  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_I32, N_ROUTE, N_ROWS);
    ggml_tensor * ctrl   = ggml_new_tensor_1d(ctx_w, GGML_TYPE_I32, GGML_MOE_OG_CTRL_BYTES/4);
    ggml_tensor * tags   = ggml_new_tensor_1d(ctx_w, GGML_TYPE_I64, GGML_MOE_OG_PF_MAX_LAYERS*GGML_MOE_OG_PF_MAX_K);
    ggml_tensor * stamp  = ggml_new_tensor_1d(ctx_w, GGML_TYPE_I64, GGML_MOE_OG_PF_MAX_LAYERS);
    ggml_tensor * sc_w   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_ROUTE, 8);   // remapped rows: router-wide scores
    ggml_tensor * sc_n   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_EXPERT, 8);  // row 0: map-wide scores
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
    CHECK(buf_w);
    ggml_backend_buffer_clear(buf_w, 0);

    pf->d_tags_ptr  = (uint64_t) (uintptr_t) tags->data;
    pf->d_stamp_ptr = (uint64_t) (uintptr_t) stamp->data;
    pf->n_layers    = N_ROWS;
    for (int r = 0; r < N_ROWS; ++r) {
        pf->layers[r].pf_base = N_SLOTS;
        pf->layers[r].tail = r == 3 ? 1 : r; // simulate two visits sharing a tail
        pf->layers[r].set = ggml_moe_og_pf_set(pf->layers[r].tail);
    }
    pf->enabled     = 1; // layers[].n_tensors == 0: the copy worker submits nothing, the records stay for the check
    ring->pf_ring_ptr = (uint64_t) (uintptr_t) pf_dev;
    pf_bind(ring_dev, pf);

    std::mt19937 rng(1234);
    // bank layout: router experts split hot (row 1 and 3) / cold (row 2) by a random permutation
    std::vector<int> perm(N_ROUTE);
    for (int i = 0; i < N_ROUTE; ++i) { perm[i] = i; }
    std::shuffle(perm.begin(), perm.end(), rng);
    const int n_hot = N_ROUTE - N_EXPERT; // 128 hot, 384 cold
    std::vector<int32_t> h_remap((size_t) N_ROUTE*N_ROWS, -1), h_map((size_t) N_EXPERT*N_ROWS, -1);
    for (int i = 0; i < N_ROUTE; ++i) {
        const int e = perm[i];
        if (i < n_hot) {
            h_remap[(size_t) 1*N_ROUTE + e] = i;
            h_remap[(size_t) 3*N_ROUTE + e] = i;
        } else {
            h_remap[(size_t) 2*N_ROUTE + e] = i - n_hot;
        }
    }
    for (int r = 0; r < N_ROWS; ++r) {
        const int width = r == 0 ? N_EXPERT : (r == 2 ? N_EXPERT : n_hot);
        for (int l = 0; l < N_EXPERT; ++l) {
            // padded entries beyond a smaller bank stay -1 (never "not resident"); about half of each bank is resident
            h_map[(size_t) r*N_EXPERT + l] = l < width ? ((rng() % 2) ? (int) (rng() % N_SLOTS) : N_SLOTS) : -1;
        }
    }
    ggml_backend_tensor_set(map, h_map.data(), 0, ggml_nbytes(map));
    ggml_backend_tensor_set(remap, h_remap.data(), 0, ggml_nbytes(remap));

    int n_checked = 0, n_records = 0;
    uint64_t seq_seen = 0;
    for (int round = 0; round < 240; ++round) {
        const int  row    = round % N_ROWS;
        const bool use_rm = row != 0;
        const int  n_tok  = 1 + (round / N_ROWS) % 8;
        const int  k_pf   = 1 + (int) (rng() % GGML_MOE_OG_PF_MAX_K);
        const int  budget = (round % 3 == 0) ? 0 : 1 + (int) (rng() % k_pf);
        const int  width  = use_rm ? N_ROUTE : N_EXPERT;
        pf->k_pf   = k_pf;
        pf->budget = budget;
        // distinct scores (no ties: the kernel and the reference pick the same order)
        std::vector<float> sc((size_t) width*8);
        std::vector<int> ord(width*8);
        for (int i = 0; i < width*8; ++i) { ord[i] = i; }
        std::shuffle(ord.begin(), ord.end(), rng);
        for (int i = 0; i < width*8; ++i) { sc[(size_t) ord[i]] = (float) i * 0.25f - 100.0f; }
        ggml_tensor * src = use_rm ? sc_w : sc_n;
        ggml_backend_tensor_set(src, sc.data(), 0, ggml_nbytes(src));

        ggml_init_params gp = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * pred = ggml_view_2d(gctx, src, width, n_tok, src->nb[1], 0);
        ggml_tensor * node = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        int32_t op_p[8] = { row, row, N_SLOTS, k_pf, 1000, 1, 0, 0 };
        const int64_t ring_i = (int64_t) (intptr_t) ring_dev;
        memcpy(op_p + 6, &ring_i, sizeof(ring_i));
        memcpy(node->op_params, op_p, sizeof(op_p));
        node->op     = GGML_OP_MOE_OG_SLOTS;
        node->src[0] = pred;
        node->src[1] = map;
        node->src[2] = ctrl;
        node->src[3] = use_rm ? remap : nullptr;
        CHECK(ggml_backend_supports_op(main_b, node));
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, node);
        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));
        CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(main_b);

        // CPU reference
        std::vector<float> mx(width);
        for (int e = 0; e < width; ++e) {
            float v = sc[(size_t) e];
            for (int t = 1; t < n_tok; ++t) { v = std::max(v, sc[(size_t) t*width + e]); }
            mx[e] = v;
        }
        std::vector<int> idx(width);
        for (int e = 0; e < width; ++e) { idx[e] = e; }
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return mx[a] > mx[b]; });
        const int k_top = std::min(k_pf, GGML_MOE_OG_PF_MAX_K);
        const int lim   = budget > 0 ? std::min(budget, k_top) : k_top;
        std::vector<int> want;
        for (int p = 0; p < k_top && p < width && (int) want.size() < lim; ++p) {
            const int e   = idx[p];
            const int loc = use_rm ? h_remap[(size_t) row*N_ROUTE + e] : e;
            if (loc >= 0 && loc < N_EXPERT && h_map[(size_t) row*N_EXPERT + loc] >= N_SLOTS) {
                want.push_back(loc);
            }
        }
        const uint64_t last = pf->last;
        if (want.empty()) {
            CHECK(last == seq_seen); // no record
        } else {
            CHECK(last == seq_seen + 1);
            seq_seen = last;
            const ggml_moe_og_pf_rec & rec = pf->rec[last % GGML_MOE_OG_PF_RING];
            CHECK(rec.seq == last && rec.layer == row && rec.n_cold == (int) want.size());
            for (size_t i = 0; i < want.size(); ++i) {
                if (rec.experts[i] != want[i]) {
                    fprintf(stderr, "FAIL round %d row %d n_tok %d k %d budget %d: expert %zu got %d want %d\n", round, row, n_tok, k_pf,
                            budget, i, rec.experts[i], want[i]);
                    return 1;
                }
            }
            n_records++;
        }
        n_checked++;
        ggml_gallocr_free(ga);
        ggml_free(gctx);
    }

    // The last submit (row 3) supersedes row 1 without an intervening lookup. Simulate an old tag during DMA, then completion.
    uint64_t claim = 0;
    ggml_backend_tensor_get(stamp, &claim, sizeof(claim), sizeof(claim));
    CHECK((claim & 0xffff) == 3 && (claim >> 16) == (uint64_t) n_checked);
    const int32_t local = 7;
    const int32_t repeated[] = { local, local };
    ggml_backend_tensor_set(ids, repeated, 0, sizeof(repeated));
    pf->budget = pf->k_pf = 1;
    for (int step = 0; step < 3; ++step) {
        const int row = step == 0 ? 1 : 3;
        const uint64_t tag = (((claim >> 16) - (step == 0 ? 2 : 0)) << 32) | ((uint64_t) row << 22) | local;
        ggml_backend_tensor_set(tags, &tag, GGML_MOE_OG_PF_MAX_K * sizeof(tag), sizeof(tag));
        ggml_backend_tensor_set(map, &N_SLOTS, (row * N_EXPERT + local) * sizeof(int32_t), sizeof(int32_t));
        const uint64_t seq = step + 1;
        ggml_moe_og_rec & rec = ring->rec[seq];
        rec.n_upd = 1;
        rec.upd[0][0] = row * N_EXPERT + local;
        rec.upd[0][1] = 5;
        ggml_moe_og_answer(&rec, seq);
        ggml_init_params gp = { 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * out = ggml_moe_og_slots(gctx, ids, map, ctrl, ring_dev, row, row, N_SLOTS, 1, 1000);
        ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, out);
        ggml_gallocr_t ga = ggml_gallocr_new(buft);
        CHECK(ggml_gallocr_alloc_graph(ga, gf));
        CHECK(ggml_backend_graph_compute(main_b, gf) == GGML_STATUS_SUCCESS);
        int32_t got = -1;
        ggml_backend_tensor_get(out, &got, 0, sizeof(got));
        CHECK(ring->error == 0 && rec.seq == seq && rec.need == (step != 1));
        CHECK(got == (step == 1 ? N_SLOTS + 1 : 5)); // only the matching owner may consume the tag, once
        ggml_gallocr_free(ga);
        ggml_free(gctx);
    }

    CHECK(pf->stat_hits == 2 && pf->stat_used_copies == 1 && pf->stat_demand_misses == 4);

    // a split row's scores without the table, or a table of the wrong width, are refused
    {
        ggml_init_params gp = { 4*ggml_tensor_overhead(), nullptr, true };
        ggml_context * gctx = ggml_init(gp);
        ggml_tensor * node = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, 1);
        int32_t op_p[8] = { 1, 1, N_SLOTS, 4, 1000, 1, 0, 0 };
        const int64_t ring_i = (int64_t) (intptr_t) ring_dev;
        memcpy(op_p + 6, &ring_i, sizeof(ring_i));
        memcpy(node->op_params, op_p, sizeof(op_p));
        node->op     = GGML_OP_MOE_OG_SLOTS;
        node->src[0] = sc_w;
        node->src[1] = map;
        node->src[2] = ctrl;
        CHECK(!ggml_backend_supports_op(main_b, node)); // 512-wide scores, 384-wide map, no table
        node->src[0] = sc_n;
        node->src[3] = remap;
        CHECK(!ggml_backend_supports_op(main_b, node)); // table 512 wide, scores 384 wide
        node->src[0] = sc_w;
        CHECK(ggml_backend_supports_op(main_b, node));
        for (int index : { 0, 1 }) {
            for (int bad : { -1, N_ROWS }) {
                memcpy((char *) node->op_params + index * sizeof(int32_t), &bad, sizeof(bad));
                CHECK(!ggml_backend_supports_op(main_b, node));
            }
            memcpy(node->op_params, op_p, sizeof(op_p));
        }
        node->src[3] = ggml_view_2d(gctx, remap, N_ROUTE, N_ROWS - 1, remap->nb[1], 0);
        CHECK(!ggml_backend_supports_op(main_b, node));
        node->src[3] = remap;
        node->src[2] = ids; // too small for the control words
        CHECK(!ggml_backend_supports_op(main_b, node));
        ggml_free(gctx);
    }

    ggml_moe_og_store_rel(&pf->stop_req, 1);
    for (int i = 0; i < 2000 && ggml_moe_og_load_acq(&pf->worker_started) && !ggml_moe_og_load_acq(&pf->stopped); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(ggml_moe_og_load_acq(&pf->stopped));
    pf_bind(ring_dev, nullptr);
    printf("ok: %d prefetch submits checked (%d records; 1-8 rows, k 1-%d, budgets, identity row + hot/cold remap rows)\n",
            n_checked, n_records, GGML_MOE_OG_PF_MAX_K);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    ggml_backend_buffer_free(buf_pf);
    ggml_backend_buffer_free(buf_ring);
    ggml_backend_free(main_b);
    return 0;
}
