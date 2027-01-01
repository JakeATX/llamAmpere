// FITQ on the CUDA backend through the public ggml API: what tests/test-fitq-cuda.cu (kernels only) cannot see.
//   activations as views (permuted, strided, several matrices), experts, what must be refused
//   MUL_MAT + ADD and MUL_MAT, MUL_MAT, GLU in one graph, against the same nodes with every result kept
//   a weight written again in every way, with another code
//   rows of a FITQ table in host memory through the scheduler
// The reference is the CPU reader of ggml-fitq.c. Exits 77 (skip) without a CUDA device, 1 on a failure.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-fitq.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

static std::mt19937 rng(42);
static int n_ok = 0, n_fail = 0;

static void verdict(const bool ok, const std::string & what) {
    ok ? ++n_ok : ++n_fail;
    if (!ok) {
        printf("FAIL %s\n", what.c_str());
    }
}

static void need(const bool ok, const char * what) {
    if (!ok) {
        printf("FAIL cannot run: %s\n", what);
        exit(1);
    }
}

using blob = std::vector<uint8_t>;

// one record per code, random contents
static blob make_blob(const std::vector<int> & codes, const int N, const int K, const int rot_in, const int rot_out, const int a8, const bool rows) {
    const int kind = rows ? GGML_FITQ_PACKEDROW : GGML_FITQ_PACKED;
    std::vector<size_t> at;
    size_t size = ggml_fitq_table_bytes((uint32_t) codes.size());
    for (const int c : codes) {
        const size_t n = ggml_fitq_record_init(nullptr, kind, c, N, K, 0.125f, rot_in, rot_out, a8);
        need(n != 0, "record_init refused a shape");
        at.push_back(size);
        size += n;
    }
    blob b(size);
    ggml_fitq_table_init(b.data(), (uint32_t) codes.size());
    for (size_t i = 0; i < codes.size(); i++) {
        uint8_t * rec = b.data() + at[i];
        ggml_fitq_record_init(rec, kind, codes[i], N, K, 0.125f, rot_in, rot_out, a8);
        ggml_fitq_table_set(b.data(), (uint32_t) i, at[i]);
        const ggml_fitq_hdr * h = (const ggml_fitq_hdr *) rec;
        uint32_t * w = (uint32_t *) (rec + h->off_streams);
        const size_t nw = rows ? (size_t) N*h->W : (size_t) (N/16)*(K/16)*h->W;
        for (size_t k = 0; k < nw; k++) {
            w[k] = (uint32_t) rng();
        }
        for (int r = 0; r < N; r++) {
            if (rows) {
                ((uint16_t *) (rec + h->off_srow))[r] = (uint16_t) (0x2C00 + rng() % 0x1000);
            } else {
                ((float *) (rec + h->off_srow))[r] = (0.005f + 0.00001f*(rng() % 1000))*(rng() & 1 ? 1.0f : -1.0f);
            }
        }
        for (int k = 0; rot_in > 1 && k < K/32; k++) {
            ((uint32_t *) (rec + h->off_sign_in))[k] = (uint32_t) rng();
        }
        for (int k = 0; rot_out > 1 && k < N/32; k++) {
            ((uint32_t *) (rec + h->off_out_signs))[k] = (uint32_t) rng();
        }
    }
    return b;
}

static std::vector<float> random_floats(const size_t n) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v(n);
    for (float & f : v) {
        f = nd(rng);
    }
    return v;
}

static std::vector<float> ref_mul(const blob & b, const int e, const float * x) {
    const ggml_fitq_hdr * h = ggml_fitq_record(b.data(), (uint32_t) e);
    std::vector<float> y(h->N);
    std::vector<double> work(ggml_fitq_mul_work_size(h, 1)/sizeof(double) + 64);
    ggml_fitq_record_mul(h, x, 1, h->K, y.data(), h->N, 0, ggml_fitq_mul_blocks(h), work.data());
    return y;
}

// relative difference of two vectors, infinite if one holds a NaN
static double rel(const float * a, const float * want, const size_t n) {
    double e = 0, r = 0;
    for (size_t i = 0; i < n; i++) {
        e += ((double) a[i] - want[i])*((double) a[i] - want[i]);
        r += (double) want[i]*want[i];
    }
    const double d = std::sqrt(e/r);
    return d == d ? d : INFINITY;
}

// Card and CPU may round an activation that lies on a tie to different neighbours. That is one step, largest activation/127, in one
// of K inputs: about 0.0013 of the product for K = 256. A wrong row, expert or code is off by about 1.
static const double TOL = 3e-3;

struct model { // tensors in a weight and a data buffer on the card
    ggml_context_ptr cw, cd;
    ggml_backend_buffer_ptr bw, bd;
    model() {
        cw.reset(ggml_init({ 64*ggml_tensor_overhead(), nullptr, true }));
        cd.reset(ggml_init({ 256*ggml_tensor_overhead() + 8*ggml_graph_overhead(), nullptr, true }));
    }
    void alloc(ggml_backend_t be) {
        if (ggml_get_first_tensor(cw.get())) {
            bw.reset(ggml_backend_alloc_ctx_tensors(cw.get(), be));
            need(bw != nullptr, "weight buffer");
            ggml_backend_buffer_set_usage(bw.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        bd.reset(ggml_backend_alloc_ctx_tensors(cd.get(), be));
        need(bd != nullptr, "data buffer");
    }
};

static ggml_tensor * fitq_tensor(ggml_context * ctx, const ggml_type type, const blob & b) {
    const ggml_fitq_hdr * h = ggml_fitq_record(b.data(), 0);
    ggml_tensor * t = ggml_new_tensor_4d(ctx, type, h->K, h->N, ggml_fitq_n_records(b.data()), (int64_t) (b.size()/256));
    need(ggml_nbytes(t) == b.size(), "size of a FITQ tensor");
    return t;
}

template <typename T> static void set(ggml_tensor * t, const std::vector<T> & v) {
    need(v.size()*sizeof(T) == ggml_nbytes(t), "size of an input");
    ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
}

static std::vector<float> get(const ggml_tensor * t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

// three times: eager, captured as a CUDA graph, replayed
static void run(ggml_backend_t be, ggml_cgraph * gf, const std::function<void(int)> & check) {
    for (int i = 0; i < 3; i++) {
        need(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "graph_compute");
        check(i);
    }
}

static void test_views(ggml_backend_t be) {
    const int K = 256, N = 128, M = 9, S = 3;
    const blob b = make_blob({ 8 }, N, K, 128, 16, 128, false);
    for (const std::string kind : { "[K,M] plain", "[K,1,M] permuted", "[K,M,S] plain", "[K,S,M] permuted", "[K,M] strided", "[K,1] strided",
                                    "[K,M,S] strided" }) {
        model m;
        ggml_context * c = m.cd.get();
        ggml_tensor * w = fitq_tensor(m.cw.get(), GGML_TYPE_FITQ, b);
        ggml_tensor * base, * x;
        if (kind == "[K,M] plain") {
            x = base = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, M);
        } else if (kind == "[K,1,M] permuted") {
            base = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, M);
            x    = ggml_permute(c, base, 0, 2, 1, 3);
        } else if (kind == "[K,M,S] plain") {
            x = base = ggml_new_tensor_3d(c, GGML_TYPE_F32, K, M, S);
        } else if (kind == "[K,S,M] permuted") {
            base = ggml_new_tensor_3d(c, GGML_TYPE_F32, K, M, S);
            x    = ggml_permute(c, base, 0, 2, 1, 3);
        } else if (kind == "[K,M] strided") {
            base = ggml_new_tensor_2d(c, GGML_TYPE_F32, K + 48, M);
            x    = ggml_view_2d(c, base, K, M, base->nb[1], 32*sizeof(float));
        } else if (kind == "[K,1] strided") {
            base = ggml_new_tensor_2d(c, GGML_TYPE_F32, K + 48, M);
            x    = ggml_view_2d(c, base, K, 1, base->nb[1], 2*base->nb[1] + 32*sizeof(float));
        } else {
            base = ggml_new_tensor_3d(c, GGML_TYPE_F32, K + 48, M, S);
            x    = ggml_view_3d(c, base, K, M, S, base->nb[1], base->nb[2], 32*sizeof(float));
        }
        ggml_tensor * y = ggml_mul_mat(c, w, x);
        ggml_cgraph * gf = ggml_new_graph(c);
        ggml_build_forward_expand(gf, y);
        m.alloc(be);
        if (!ggml_backend_supports_op(be, y)) {
            verdict(false, "x " + kind + ": refused");
            continue;
        }
        set(w, b);
        const std::vector<float> vx = random_floats(ggml_nelements(base));
        set(base, vx);
        run(be, gf, [&](const int i) {
            const std::vector<float> vy = get(y);
            double worst = 0;
            for (int64_t i2 = 0; i2 < x->ne[2]; i2++) for (int64_t i1 = 0; i1 < x->ne[1]; i1++) {
                const float * row = vx.data() + (x->view_offs + i1*x->nb[1] + i2*x->nb[2])/sizeof(float);
                worst = std::max(worst, rel(vy.data() + (i2*x->ne[1] + i1)*N, ref_mul(b, 0, row).data(), N));
            }
            verdict(worst < TOL, "x " + kind + " run " + std::to_string(i) + ": error " + std::to_string(worst));
        });
    }
}

static void test_experts(ggml_backend_t be) {
    const int K = 256, N = 128, M = 7, U = 4, E = 6;
    const blob b = make_blob({ 8, 6, 8, 10, 2, 8 }, N, K, 128, 16, 128, false);
    for (const int nx : { 1, U, 2 }) { // inputs per token; 2 of 4 is refused
        model m;
        ggml_context * c = m.cd.get();
        ggml_tensor * w   = fitq_tensor(m.cw.get(), GGML_TYPE_FITQ, b);
        ggml_tensor * x   = ggml_new_tensor_3d(c, GGML_TYPE_F32, K, nx, M);
        ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, U, M);
        ggml_tensor * y   = ggml_mul_mat_id(c, w, x, ids);
        const std::string what = "experts, " + std::to_string(nx) + " inputs for 4";
        const bool can = ggml_backend_supports_op(be, y);
        verdict(can == (nx != 2), what + (can ? ": accepted" : ": refused"));
        if (!can || nx == 2) {
            continue;
        }
        ggml_cgraph * gf = ggml_new_graph(c);
        ggml_build_forward_expand(gf, y);
        m.alloc(be);
        set(w, b);
        const std::vector<float> vx = random_floats((size_t) K*nx*M);
        std::vector<int32_t> vi;
        for (int t = 0; t < M; t++) for (int u = 0; u < U; u++) {
            vi.push_back((t*5 + u) % E);
        }
        set(x, vx);
        set(ids, vi);
        run(be, gf, [&](const int i) {
            const std::vector<float> vy = get(y);
            double worst = 0;
            for (int t = 0; t < M; t++) for (int u = 0; u < U; u++) {
                worst = std::max(worst, rel(vy.data() + (size_t) (t*U + u)*N, ref_mul(b, vi[t*U + u], vx.data() + (size_t) (t*nx + u % nx)*K).data(), N));
            }
            verdict(worst < TOL, what + " run " + std::to_string(i) + ": error " + std::to_string(worst));
        });
    }
}

// The same nodes twice: as a model has them, and with every intermediate result marked as an output, which no fusion may skip.
// Both take the same kernels, so the results must be equal to the bit, and right.
static void test_fusion(ggml_backend_t be) {
    const int K = 512, N = 1024;
    const blob b1 = make_blob({ 8 }, N, K, 128, 128, 128, false), b2 = make_blob({ 10 }, N, K, 128, 128, 128, false);
    for (const bool glu : { false, true }) for (const int M : { 1, 2, 8, 9, 64, 65, 512 }) {
        const std::vector<float> vx = random_floats((size_t) K*M), vb = random_floats(N);
        std::vector<float> out[2];
        for (const bool keep : { false, true }) {
            model m;
            ggml_context * c = m.cd.get();
            ggml_tensor * w1 = fitq_tensor(m.cw.get(), GGML_TYPE_FITQ, b1);
            ggml_tensor * w2 = fitq_tensor(m.cw.get(), GGML_TYPE_FITQ, b2);
            ggml_tensor * bias = ggml_new_tensor_1d(m.cw.get(), GGML_TYPE_F32, N);
            ggml_tensor * x  = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, M);
            ggml_tensor * y1 = ggml_mul_mat(c, w1, x), * y2 = nullptr, * z;
            if (glu) {
                y2 = ggml_mul_mat(c, w2, x);
                z  = ggml_swiglu_split(c, y1, y2);
            } else {
                z  = ggml_add(c, y1, bias);
            }
            if (keep) {
                ggml_set_output(y1);
                if (y2) {
                    ggml_set_output(y2);
                }
            }
            ggml_set_output(z);
            ggml_cgraph * gf = ggml_new_graph(c);
            ggml_build_forward_expand(gf, z);
            m.alloc(be);
            set(w1, b1);
            set(w2, b2);
            set(bias, vb);
            set(x, vx);
            const std::string what = std::string(glu ? "MUL_MAT,MUL_MAT,GLU" : "MUL_MAT+ADD") + " rows " + std::to_string(M) + (keep ? " kept" : "");
            run(be, gf, [&](const int i) {
                const std::vector<float> v = get(z);
                if (i == 0) {
                    out[keep] = v;
                }
                verdict(v.size() == out[keep].size() && memcmp(v.data(), out[keep].data(), v.size()*sizeof(float)) == 0,
                        what + " run " + std::to_string(i) + " differs from run 0");
            });
            if (!keep) {
                double worst = 0;
                for (int t = 0; t < M; t += std::max(1, M/8)) {
                    std::vector<float> r = ref_mul(b1, 0, vx.data() + (size_t) t*K);
                    const std::vector<float> r2 = ref_mul(b2, 0, vx.data() + (size_t) t*K);
                    for (int n = 0; n < N; n++) {
                        r[n] = glu ? r[n]/(1.0f + std::exp(-r[n]))*r2[n] : r[n] + vb[n];
                    }
                    worst = std::max(worst, rel(out[0].data() + (size_t) t*N, r.data(), N));
                }
                verdict(worst < TOL, what + ": error " + std::to_string(worst));
            }
        }
        verdict(out[0] == out[1], std::string(glu ? "GLU" : "ADD") + " rows " + std::to_string(M) + ": one graph and kept nodes differ");
    }
}

// a used weight gets a blob of another code in each way the backend has to write one
static void test_rewrite(ggml_backend_t be) {
    const int K = 256, N = 128, M = 3;
    const blob b[2] = { make_blob({ 8 }, N, K, 128, 16, 128, false), make_blob({ 10 }, N, K, 16, 128, 0, false) };
    blob big[2] = { b[0], b[1] };
    const size_t size = std::max(b[0].size(), b[1].size());
    big[0].resize(size);
    big[1].resize(size);

    model m;
    // the type of the source of a copy has to match
    ggml_tensor * w   = ggml_new_tensor_4d(m.cw.get(), GGML_TYPE_FITQ, K, N, 1, (int64_t) (size/256));
    ggml_tensor * src = ggml_new_tensor_4d(m.cw.get(), GGML_TYPE_FITQ, K, N, 1, (int64_t) (size/256));
    ggml_tensor * x   = ggml_new_tensor_2d(m.cd.get(), GGML_TYPE_F32, K, M);
    // A CUDA graph holds the kernels of the code it was captured with, and no model changes a weight under a graph. Every blob gets
    // its own product, computed once and therefore not captured, so that only the cached headers are on trial.
    std::vector<ggml_tensor *> ys;
    for (int i = 0; i < 16; i++) {
        ys.push_back(ggml_mul_mat(m.cd.get(), w, x));
    }
    m.alloc(be);
    const std::vector<float> vx = random_floats((size_t) K*M);
    set(x, vx);

    const std::vector<std::pair<std::string, std::function<void(const blob &)>>> ways = {
        { "set",            [&](const blob & v) { ggml_backend_tensor_set(w, v.data(), 0, size); } },
        { "set_async",      [&](const blob & v) { ggml_backend_tensor_set_async(be, w, v.data(), 0, size); } },
        { "set_2d",         [&](const blob & v) { ggml_backend_tensor_set_2d(w, v.data(), 0, 256, size/256, 256, 256); } },
        { "set_2d_async",   [&](const blob & v) { ggml_backend_tensor_set_2d_async(be, w, v.data(), 0, 256, size/256, 256, 256); } },
        { "copy",           [&](const blob & v) { ggml_backend_tensor_set(src, v.data(), 0, size); ggml_backend_tensor_copy(src, w); } },
        { "copy_async",     [&](const blob & v) { ggml_backend_tensor_set(src, v.data(), 0, size); ggml_backend_tensor_copy_async(be, be, src, w); } },
        { "memset and set", [&](const blob & v) { ggml_backend_tensor_memset(w, 0, 0, size); ggml_backend_tensor_set(w, v.data(), 0, size); } },
        { "clear and set",  [&](const blob & v) { ggml_backend_buffer_clear(m.bw.get(), 0); ggml_backend_tensor_set(w, v.data(), 0, size); } },
    };
    need(ys.size() == 2*ways.size(), "one product for each write");
    for (size_t i = 0; i < ys.size(); i++) {
        const auto & way = ways[i/2];
        const blob & v   = big[i % 2];
        ggml_tensor * y  = ys[i];
        way.second(v);
        ggml_context_ptr cg(ggml_init({ ggml_graph_overhead(), nullptr, true }));
        ggml_cgraph * gf = ggml_new_graph(cg.get());
        ggml_build_forward_expand(gf, y);
        need(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "graph_compute");
        const std::vector<float> vy = get(y);
        double worst = 0;
        for (int t = 0; t < M; t++) {
            worst = std::max(worst, rel(vy.data() + (size_t) t*N, ref_mul(v, 0, vx.data() + (size_t) t*K).data(), N));
        }
        verdict(worst < TOL, "after " + way.first + ": error " + std::to_string(worst));
    }
}

// several rows of a table in host memory. Not pinned: the lookup runs on the CPU. Pinned under the name of the token embedding, as
// the loader does it: on the card, up to 32 rows.
static void test_host_table(ggml_backend_t be, ggml_backend_t cpu, ggml_backend_reg_t reg) {
    auto pin   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin");
    auto unpin = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_unpin");
    need(pin && unpin, "no host pin in the CUDA backend");
    const char * env = getenv("LLAMA_EMBD_HOST");
    const bool   on  = env == nullptr || atoi(env) != 0;
    const int d = 512, R = 999;
    for (const int code : { 8, 4 }) {
        const blob b = make_blob({ code }, R, d, 1, 1, 0, true);
        ggml_context_ptr cw(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
        ggml_tensor * w = fitq_tensor(cw.get(), GGML_TYPE_FITQ_ROWS, b);
        ggml_set_name(w, "token_embd.weight");
        ggml_backend_buffer_ptr bw(ggml_backend_alloc_ctx_tensors_from_buft(cw.get(), ggml_backend_cpu_buffer_type()));
        need(bw != nullptr, "host buffer");
        ggml_backend_buffer_set_usage(bw.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        set(w, b);
        for (const bool pinned : { false, true }) {
            if (pinned) {
                need(pin(w->data, ggml_nbytes(w)), "pin");
            }
            for (const int n : { 1, 2, 8, 32, 33 }) {
                ggml_backend_t backends[2] = { be, cpu };
                ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true));
                for (int i = 0; i < 3; i++) { // new ids each time
                    ggml_context_ptr c(ggml_init({ 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
                    ggml_tensor * ids = ggml_new_tensor_1d(c.get(), GGML_TYPE_I32, n);
                    ggml_set_input(ids);
                    ggml_tensor * y = ggml_get_rows(c.get(), w, ids);
                    ggml_tensor * z = ggml_scale(c.get(), y, 2.0f); // something for the card to do
                    ggml_set_output(z);
                    ggml_cgraph * gf = ggml_new_graph(c.get());
                    ggml_build_forward_expand(gf, z);
                    ggml_backend_sched_reset(sched.get());
                    ggml_backend_sched_set_tensor_backend(sched.get(), z, be);
                    need(ggml_backend_sched_alloc_graph(sched.get(), gf), "sched_alloc_graph");
                    std::vector<int32_t> vi;
                    for (int k = 0; k < n; k++) {
                        vi.push_back(k == 0 ? R - 1 : (int32_t) (rng() % R));
                    }
                    set(ids, vi);
                    need(ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS, "sched_graph_compute");
                    const bool card = ggml_backend_sched_get_tensor_backend(sched.get(), y) == be;
                    const std::vector<float> v = get(z);
                    std::vector<float> row(d);
                    double worst = 0;
                    for (int k = 0; k < n; k++) {
                        ggml_fitq_record_row(ggml_fitq_record(b.data(), 0), vi[k], row.data());
                        for (float & f : row) {
                            f *= 2.0f;
                        }
                        worst = std::max(worst, rel(v.data() + (size_t) k*d, row.data(), d));
                    }
                    const std::string what = std::string("host table, code ") + std::to_string(code) + (pinned ? ", pinned, " : ", ") + std::to_string(n) + " rows";
                    verdict(worst < 1e-6, what + ": error " + std::to_string(worst));
                    verdict(card == (on && pinned && n <= 32), what + (card ? ": ran on the card" : ": ran on the CPU"));
                    ggml_backend_sched_synchronize(sched.get());
                }
            }
            if (pinned) {
                unpin(w->data);
            }
        }
    }
}

int main() {
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        printf("no CUDA device: skipped\n");
        return 77;
    }
    ggml_backend_ptr be(ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!be || !cpu) {
        printf("cannot start the CUDA or CPU backend\n");
        return 1;
    }
    const std::pair<const char *, std::function<void()>> parts[] = {
        { "views",      [&] { test_views(be.get()); } },
        { "experts",    [&] { test_experts(be.get()); } },
        { "fusion",     [&] { test_fusion(be.get()); } },
        { "rewrite",    [&] { test_rewrite(be.get()); } },
        { "host table", [&] { test_host_table(be.get(), cpu.get(), reg); } },
    };
    for (const auto & p : parts) {
        const int ok = n_ok, fail = n_fail;
        p.second();
        printf("%-10s %d ok, %d failed\n", p.first, n_ok - ok, n_fail - fail);
        fflush(stdout);
    }
    printf("%d ok, %d failed\n", n_ok, n_fail);
    return n_fail != 0;
}
