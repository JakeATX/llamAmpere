// [TSPVOCAB] shard-local top-K under the meta backend (-sm tensor), checked against the full-row top-K.
// A head W [n_embd, V] split by vocab rows (axis 1, unequal slices) times a mirrored x gives logits split on axis 0, as
// the real LM head does. The graph runs the two marked meta ops build_sampling uses (TOP_K and GET_ROWS with
// GGML_BACKEND_META_SHARD_LOCAL); the host then adds each card's first vocab id, takes the top-K of the n_dev x K
// candidates and compares with the top-K of the full logits row read back from the cards.
// PASS: for every row the K kept values equal the full-row top-K values exactly (sorted), every kept id holds the value it
// claims, ids are unique. Rows include forced ties across the slice boundary. Exits 77 with fewer than 2 GPUs.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-backend-meta-shard.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

static int64_t g_v0 = 0, g_v1 = 0;

static ggml_backend_meta_split_state split_cb(const ggml_tensor * t, void * ud) {
    (void) ud;
    ggml_backend_meta_split_state ss = {};
    ss.nr[0] = 1;
    ss.n_segments = 1;
    if (strcmp(t->name, "head") == 0) {
        ss.axis = GGML_BACKEND_SPLIT_AXIS_1;
        ss.ne[0] = g_v0;
        ss.ne[1] = g_v1;
    } else {
        ss.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    }
    return ss;
}

static int run(ggml_backend_dev_t * devs, int64_t V, int64_t v0, int K, int n_rows, int seed) {
    g_v0 = v0; g_v1 = V - v0;
    const int64_t n_embd = 64;
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs, 2, split_cb, nullptr);
    ggml_backend_t meta = ggml_backend_dev_init(meta_dev, nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(meta_dev);

    ggml_init_params ip = { 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(cw, GGML_TYPE_F32, n_embd, V); ggml_set_name(W, "head");
    ggml_tensor * x = ggml_new_tensor_2d(cw, GGML_TYPE_F32, n_embd, n_rows); ggml_set_name(x, "x");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(cw, buft);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> w((size_t) n_embd * V), xv((size_t) n_embd * n_rows);
    for (auto & f : w) f = nd(rng);
    for (auto & f : xv) f = nd(rng);
    // ties: copy some rows from slice 0 into slice 1 (equal logits on both cards), and a block of identical rows
    for (int i = 0; i < 40; ++i) {
        const int64_t src = rng() % v0, dst = v0 + (rng() % (V - v0));
        memcpy(&w[dst*n_embd], &w[src*n_embd], n_embd*sizeof(float));
    }
    for (int64_t r = 1; r < 8; ++r) {
        memcpy(&w[(v0 - 4 + r)*n_embd], &w[(v0 - 4)*n_embd], n_embd*sizeof(float));
    }
    // make row v0-4 large so the tied block sits inside the top-K of some rows
    for (int64_t c = 0; c < n_embd; ++c) w[(v0 - 4)*n_embd + c] *= 3.0f;
    ggml_backend_tensor_set(W, w.data(), 0, ggml_nbytes(W));
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));

    ggml_context * cg = ggml_init({ 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * gf = ggml_new_graph(cg);
    ggml_tensor * logits = ggml_mul_mat(cg, W, x);                      // [V, n_rows], split on axis 0
    ggml_set_output(logits);
    ggml_tensor * ids = ggml_top_k(cg, logits, 2*K);
    ids->op_params[0] = GGML_BACKEND_META_SHARD_LOCAL;
    ggml_set_output(ids);
    ggml_tensor * v3 = ggml_get_rows(cg, ggml_reshape_3d(cg, logits, 1, V, n_rows), ids);
    v3->op_params[0] = GGML_BACKEND_META_SHARD_LOCAL;
    ggml_tensor * vals = ggml_reshape_2d(cg, v3, 2*K, n_rows);
    ggml_set_output(vals);
    ggml_build_forward_expand(gf, logits);
    ggml_build_forward_expand(gf, ids);
    ggml_build_forward_expand(gf, vals);
    ggml_gallocr_t ga = ggml_gallocr_new(buft);
    if (!ggml_gallocr_alloc_graph(ga, gf)) { fprintf(stderr, "alloc failed\n"); return 1; }
    if (ggml_backend_graph_compute(meta, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); return 1; }

    std::vector<float> L((size_t) V * n_rows), cv((size_t) 2*K * n_rows);
    std::vector<int32_t> ci((size_t) 2*K * n_rows);
    ggml_backend_tensor_get(logits, L.data(), 0, ggml_nbytes(logits));
    ggml_backend_tensor_get(ids, ci.data(), 0, ggml_nbytes(ids));
    ggml_backend_tensor_get(vals, cv.data(), 0, ggml_nbytes(vals));

    int bad = 0, tie_rows = 0;
    const int64_t offs[2] = { 0, v0 };
    for (int r = 0; r < n_rows; ++r) {
        const float * row = &L[(size_t) r*V];
        std::vector<std::pair<float, int64_t>> cand;
        for (int j = 0; j < 2*K; ++j) {
            const int64_t local = ci[(size_t) r*2*K + j];
            const int dev = j / K;
            const int64_t width = dev == 0 ? v0 : V - v0;
            if (local < 0 || local >= width) { bad++; fprintf(stderr, "row %d cand %d local id %lld out of slice\n", r, j, (long long) local); continue; }
            const int64_t id = local + offs[dev];
            const float v = cv[(size_t) r*2*K + j];
            if (v != row[id]) { bad++; fprintf(stderr, "row %d id %lld value %.9g != logit %.9g\n", r, (long long) id, v, row[id]); }
            cand.push_back({ v, id });
        }
        std::sort(cand.begin(), cand.end(), [](auto a, auto b) { return a.first > b.first; });
        std::vector<float> full(row, row + V);
        std::sort(full.begin(), full.end(), std::greater<float>());
        std::set<int64_t> seen;
        for (int k = 0; k < K; ++k) {
            if ((int) cand.size() <= k || cand[k].first != full[k]) { bad++; fprintf(stderr, "row %d rank %d merged %.9g full %.9g\n", r, k, cand.size() > (size_t) k ? cand[k].first : -1.0f, full[k]); }
            if (cand.size() > (size_t) k && !seen.insert(cand[k].second).second) { bad++; fprintf(stderr, "row %d duplicate id\n", r); }
        }
        if (full[K-1] == full[K]) tie_rows++;
    }
    printf("TSPVOCAB V=%lld slices %lld/%lld K=%d rows=%d seed=%d: %s (bad %d, rows with a tie at the K boundary %d)\n",
           (long long) V, (long long) v0, (long long) (V - v0), K, n_rows, seed, bad ? "FAIL" : "PASS", bad, tie_rows);

    ggml_gallocr_free(ga);
    ggml_free(cg);
    ggml_backend_buffer_free(wbuf);
    ggml_free(cw);
    ggml_backend_free(meta);
    return bad ? 1 : 0;
}

int main() {
    ggml_backend_load_all();
    std::vector<ggml_backend_dev_t> gpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) gpus.push_back(d);
    }
    if (gpus.size() < 2) { printf("SKIP: fewer than 2 GPUs\n"); return 77; }
    int rc = 0;
    rc |= run(gpus.data(), 248320, 124160, 20, 8, 1);   // 27B vocab, even split, verify width 7 + 1
    rc |= run(gpus.data(), 248320, 131072, 20, 1, 2);   // uneven split, one row
    rc |= run(gpus.data(), 248320, 100000, 64, 5, 3);   // K = 64 (largest the path takes)
    rc |= run(gpus.data(), 151936, 75968, 40, 3, 4);    // another vocab
    printf("TSPVOCAB-UNIT %s\n", rc ? "FAIL" : "PASS");
    return rc;
}
