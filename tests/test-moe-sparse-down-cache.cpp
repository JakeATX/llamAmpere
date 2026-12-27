// Layout bookkeeping of the sparse ReLU^2 MoE down banks in the CUDA backend (moe-sparse-down-bank.cu), through
// real graphs: a bank an expert cache manages (read through a view of whole slots) and a plain weight bank
// read directly. Checks when prepare switches a bank to channel-major and back, that whole-slot writes and
// device copies keep a channel-major managed bank coherent, that reads and partial writes put it back in
// row-major (for good for a plain bank), and that every output matches a host reference over the row-major
// bytes the test wrote. Exits 77 (skip) without a CUDA device or when the backend does not manage the bank
// (feature off, pre-Ampere card, whole-graph mode).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-nano-mmid2.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;

#define EXPECT(c, ...) do { if (!(c)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)

typedef bool (*manage_fn)(const ggml_tensor *, bool);
typedef bool (*is_cm_fn)(const ggml_tensor *);

static const int64_t K      = 2048;
static const int64_t M      = 768;
static const int     SLOTS  = 9;
static const int     N_VIEW = 8; // the cache view covers slots 1..8
static const int     N_USED = 4;

static size_t g_nb = 0; // bytes per slot

static std::vector<uint8_t> random_slots(int n, std::mt19937 & rng) {
    std::vector<uint8_t> v(g_nb * n);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_int_distribution<int> ex(118, 130);
    for (size_t i = 0; i < v.size(); i += 17) {
        v[i] = (uint8_t) ex(rng);
        for (int j = 1; j < 17; ++j) { v[i + j] = (uint8_t) byte(rng); }
    }
    return v;
}

struct mmid_graph {
    ggml_context * ctx    = nullptr;
    ggml_cgraph *  gf     = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_tensor *  h      = nullptr;
    ggml_tensor *  ids    = nullptr;
    ggml_tensor *  out    = nullptr;
    int            n_tok  = 0;
    int            slot0  = 0; // bank slot of expert 0 of the graph
    std::vector<float>   h_host;
    std::vector<int32_t> ids_host;
};

// tagged down MUL_MAT_ID over N_VIEW experts of bank starting at slot0 (a view, or the bank itself when slot0 < 0)
static mmid_graph make_graph(ggml_backend_t backend, ggml_tensor * bank, int slot0, int n_tok, std::mt19937 & rng) {
    mmid_graph g;
    g.n_tok = n_tok;
    g.slot0 = slot0 < 0 ? 0 : slot0;
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(ip);
    ggml_tensor * w = slot0 < 0 ? bank : ggml_view_3d(g.ctx, bank, K, M, N_VIEW, bank->nb[1], bank->nb[2], (size_t) slot0 * bank->nb[2]);
    g.h   = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, K, N_USED, n_tok);
    g.ids = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, N_USED, n_tok);
    ggml_set_input(g.h);
    ggml_set_input(g.ids);
    g.out = ggml_mul_mat_id(g.ctx, w, g.h, g.ids);
    g.out->op_params[GGML_MMID_SPARSE_DOWN_PARAM] = GGML_MMID_SPARSE_DOWN_TAG;
    ggml_set_output(g.out);
    g.gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gf, g.out);
    g.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(g.galloc, g.gf)) {
        std::fprintf(stderr, "graph allocation failed\n");
        std::exit(1);
    }

    // ReLU^2 input: about 80% exact zeros
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    g.h_host.resize((size_t) K * N_USED * n_tok);
    for (auto & v : g.h_host) {
        const float x = u(rng);
        v = x < 0.8f ? 0.0f : (x - 0.8f) * (x - 0.8f) * 25.0f;
    }
    g.ids_host.resize((size_t) N_USED * n_tok);
    for (int t = 0; t < n_tok; ++t) {
        for (int j = 0; j < N_USED; ++j) { g.ids_host[(size_t) t * N_USED + j] = (3 * t + 2 * j) % N_VIEW; }
    }
    ggml_backend_tensor_set(g.h, g.h_host.data(), 0, ggml_nbytes(g.h));
    ggml_backend_tensor_set(g.ids, g.ids_host.data(), 0, ggml_nbytes(g.ids));
    return g;
}

static void free_graph(mmid_graph & g) {
    ggml_gallocr_free(g.galloc);
    ggml_free(g.ctx);
}

static std::vector<float> run(ggml_backend_t backend, mmid_graph & g) {
    if (ggml_backend_graph_compute(backend, g.gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "graph compute failed\n");
        std::exit(1);
    }
    std::vector<float> out(ggml_nelements(g.out));
    ggml_backend_tensor_get(g.out, out.data(), 0, ggml_nbytes(g.out));
    return out;
}

// sparse kernel: f32 FMA chains; dense MUL_MAT_ID: q8_1 activations
static const double TOL_SPARSE = 1e-4;
static const double TOL_DENSE  = 2e-2;

// out against a double reference over the row-major bank bytes, error relative to the sum of |terms|
static void check(const mmid_graph & g, const std::vector<float> & out, const std::vector<uint8_t> & bank, const char * what, double tol = TOL_SPARSE) {
    const auto * tt = ggml_get_type_traits(GGML_TYPE_MXFP4);
    std::vector<float> w(K);
    int bad = 0;
    for (int t = 0; t < g.n_tok; ++t) {
        for (int j = 0; j < N_USED; ++j) {
            const int slot = g.slot0 + g.ids_host[(size_t) t * N_USED + j];
            const float * h = g.h_host.data() + ((size_t) t * N_USED + j) * K;
            for (int64_t r = 0; r < M; ++r) {
                tt->to_float(bank.data() + (size_t) slot * g_nb + (size_t) r * (g_nb / M), w.data(), K);
                double acc = 0.0, mag = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    acc += (double) w[k] * h[k];
                    mag += std::fabs((double) w[k] * h[k]);
                }
                const float got = out[((size_t) t * N_USED + j) * M + r];
                if (!(std::fabs(got - acc) <= tol * mag + 1e-30)) {
                    if (bad++ < 3) {
                        std::fprintf(stderr, "  %s: token %d route %d row %lld: got %.9g want %.9g\n", what, t, j, (long long) r, got, acc);
                    }
                }
            }
        }
    }
    EXPECT(bad == 0, "%s: %d outputs off the reference", what, bad);
}

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int main() {
#ifdef _WIN32
    _putenv_s("LLAMA_CUDA_MOE_SPARSE_DOWN_HYST", "2");
#else
    setenv("LLAMA_CUDA_MOE_SPARSE_DOWN_HYST", "2", 1);
#endif
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    auto manage = (manage_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_sparse_down_manage");
    auto is_cm  = (is_cm_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_sparse_down_is_cm");
    if (manage == nullptr || is_cm == nullptr) {
        std::printf("sparse down procs missing: skipped\n");
        return 77;
    }
    ggml_backend_t backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    if (backend == nullptr) {
        std::printf("CUDA backend init failed: skipped\n");
        return 77;
    }

    // cache buffer: the managed bank and a two-slot staging tensor; weight buffer: a plain bank
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * cctx = ggml_init(ip);
    ggml_context * wctx = ggml_init(ip);
    ggml_tensor * bank  = ggml_new_tensor_3d(cctx, GGML_TYPE_MXFP4, K, M, SLOTS);
    ggml_tensor * stage = ggml_new_tensor_3d(cctx, GGML_TYPE_MXFP4, K, M, 2);
    ggml_tensor * plain = ggml_new_tensor_3d(wctx, GGML_TYPE_MXFP4, K, M, N_VIEW);
    ggml_set_name(bank, "cache_down_exps");
    ggml_set_name(plain, "blk.0.ffn_down_exps.weight");
    ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, backend);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    g_nb = bank->nb[2];

    std::mt19937 rng(77);
    std::vector<uint8_t> host = random_slots(SLOTS, rng);
    ggml_backend_tensor_set(bank, host.data(), 0, host.size());

    if (!manage(bank, true)) {
        std::printf("backend does not manage the bank (feature off, card or mode): skipped\n");
        ggml_backend_buffer_free(cbuf);
        ggml_backend_buffer_free(wbuf);
        ggml_free(cctx);
        ggml_free(wctx);
        ggml_backend_free(backend);
        return 77;
    }
    EXPECT(!is_cm(bank), "a newly managed bank is row-major");

    mmid_graph g4  = make_graph(backend, bank, 1, 4, rng);
    mmid_graph g32 = make_graph(backend, bank, 1, 32, rng);
    std::vector<uint8_t> view_host(host.begin() + g_nb, host.end());

    auto run_to_cm = [&](mmid_graph & g, ggml_tensor * t, const std::vector<uint8_t> & ref, const char * what) {
        const auto a = run(backend, g);
        EXPECT(!is_cm(t), "%s: one graph does not switch the bank", what);
        const auto b = run(backend, g);
        EXPECT(is_cm(t), "%s: the second graph switches the bank to channel-major", what);
        EXPECT(same_bits(a, b), "%s: row-major and channel-major outputs differ", what);
        check(g, b, ref, what);
    };

    // 1. prepare switches the managed bank through the view after HYST graphs
    run_to_cm(g4, bank, host, "managed view");
    {
        ggml_context * vctx = ggml_init(ip);
        ggml_tensor * v = ggml_view_3d(vctx, bank, K, M, 2, bank->nb[1], bank->nb[2], 1 * bank->nb[2]);
        ggml_backend_view_init(v);
        EXPECT(is_cm(v), "a view of a channel-major bank is reported channel-major");
        ggml_free(vctx);
    }

    // 2. whole-slot write into a channel-major bank is packed on the way in
    {
        const auto s = random_slots(1, rng);
        ggml_backend_tensor_set(bank, s.data(), 3 * g_nb, g_nb);
        std::memcpy(host.data() + 3 * g_nb, s.data(), g_nb);
        EXPECT(is_cm(bank), "a whole-slot write keeps the bank channel-major");
        check(g4, run(backend, g4), host, "after whole-slot write");
    }

    // 3. device copies: out of the bank (unpacked), back in (packed), and bank to bank (raw)
    {
        ggml_context * vctx = ggml_init(ip);
        ggml_tensor * v12 = ggml_view_3d(vctx, bank, K, M, 2, bank->nb[1], bank->nb[2], 1 * bank->nb[2]);
        ggml_tensor * v45 = ggml_view_3d(vctx, bank, K, M, 2, bank->nb[1], bank->nb[2], 4 * bank->nb[2]);
        ggml_tensor * v67 = ggml_view_3d(vctx, bank, K, M, 2, bank->nb[1], bank->nb[2], 6 * bank->nb[2]);
        ggml_backend_view_init(v12);
        ggml_backend_view_init(v45);
        ggml_backend_view_init(v67);

        ggml_backend_tensor_copy(v12, stage);
        EXPECT(is_cm(bank), "a whole-slot copy out keeps the bank channel-major");
        std::vector<uint8_t> got(2 * g_nb);
        ggml_backend_tensor_get(stage, got.data(), 0, got.size());
        EXPECT(std::memcmp(got.data(), host.data() + 1 * g_nb, got.size()) == 0, "a copy out of a channel-major bank is row-major");

        const auto s = random_slots(2, rng);
        ggml_backend_tensor_set(stage, s.data(), 0, s.size());
        ggml_backend_tensor_copy(stage, v45);
        std::memcpy(host.data() + 4 * g_nb, s.data(), s.size());
        EXPECT(is_cm(bank), "a whole-slot copy in keeps the bank channel-major");

        ggml_backend_tensor_copy(v12, v67);
        std::memcpy(host.data() + 6 * g_nb, host.data() + 1 * g_nb, 2 * g_nb);
        EXPECT(is_cm(bank), "a bank-to-bank copy keeps the bank channel-major");
        check(g4, run(backend, g4), host, "after device copies");
        ggml_free(vctx);
    }

    // 4. a read puts the managed bank back in row-major until prepare switches it again
    {
        std::vector<uint8_t> got(host.size());
        ggml_backend_tensor_get(bank, got.data(), 0, got.size());
        EXPECT(got == host, "a read of a managed bank returns its row-major bytes");
        EXPECT(!is_cm(bank), "a read switches the managed bank to row-major");
        run_to_cm(g4, bank, host, "after read");
    }

    // 5. a partial write does the same
    {
        const uint8_t b[17] = { 125, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
        const size_t off = 3 * g_nb + 17 * 5;
        ggml_backend_tensor_set(bank, b, off, sizeof(b));
        std::memcpy(host.data() + off, b, sizeof(b));
        EXPECT(!is_cm(bank), "a partial write switches the managed bank to row-major");
        run_to_cm(g4, bank, host, "after partial write");
    }

    // 6. a graph the sparse kernel does not run (32 tokens) needs row-major
    check(g32, run(backend, g32), host, "32 tokens", TOL_DENSE);
    EXPECT(!is_cm(bank), "a 32-token reader switches the bank to row-major");
    run_to_cm(g4, bank, host, "after 32 tokens");

    // 7. unmanaged, a view of the bank is never switched
    EXPECT(manage(bank, false), "unmanage");
    EXPECT(!is_cm(bank), "unmanage leaves the bank row-major");
    for (int i = 0; i < 3; ++i) {
        check(g4, run(backend, g4), host, "unmanaged view", TOL_DENSE);
    }
    EXPECT(!is_cm(bank), "an unmanaged view does not switch the bank");
    {
        std::vector<uint8_t> got(host.size());
        ggml_backend_tensor_get(bank, got.data(), 0, got.size());
        EXPECT(got == host, "the unmanaged bank holds its row-major bytes");
    }

    // 8. a plain weight bank read directly: switched by prepare, back to row-major for good after a read
    {
        std::vector<uint8_t> phost = random_slots(N_VIEW, rng);
        ggml_backend_tensor_set(plain, phost.data(), 0, phost.size());
        mmid_graph gp = make_graph(backend, plain, -1, 4, rng);
        run_to_cm(gp, plain, phost, "plain bank");
        std::vector<uint8_t> got(phost.size());
        ggml_backend_tensor_get(plain, got.data(), 0, got.size());
        EXPECT(got == phost, "a read of a plain bank returns its row-major bytes");
        EXPECT(!is_cm(plain), "a read switches the plain bank to row-major");
        for (int i = 0; i < 3; ++i) {
            check(gp, run(backend, gp), phost, "plain bank after read", TOL_DENSE);
        }
        EXPECT(!is_cm(plain), "a plain bank that was read stays row-major");
        free_graph(gp);
    }

    free_graph(g4);
    free_graph(g32);
    ggml_backend_buffer_free(cbuf);
    ggml_backend_buffer_free(wbuf);
    ggml_free(cctx);
    ggml_free(wctx);
    ggml_backend_free(backend);

    if (g_fail != 0) {
        std::printf("%d FAILED\n", g_fail);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
