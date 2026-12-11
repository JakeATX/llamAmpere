// [SSDEPTH] meta backend (-sm tensor) split-state lookup on a long dependency chain, 2 CPU devices.
// The split state of a compute tensor is derived from its sources; the result is cached per buffer, and a lookup on a
// tensor whose cached header changed clears that whole cache. A lookup that then starts cold used to recurse once per
// node at ~23 KB of stack each, so a few hundred nodes (4 users, -sm tensor --replicas off, 27B) overran the 8 MB stack.
// Graph: y = x + w + w + ... (4,000 ADDs), p = y + w, q = p + w; allocation fills the cache in graph order.
// p's header changes, then q is looked up: the stale entry for p clears the cache, and p's state is rebuilt from a cold
// cache all the way down the chain. (A changed header on q itself does not do this: the lookup uses another cache key.)
// Checks: the lookup returns MIRRORED without aborting; the graph then computes x + (N+2)*w.
// Negative control: GGML_META_SS_PREFILL=0 test-tsplit-ssdepth must abort ("split-state stack nearly exhausted" on
// Linux, depth ~310) or crash.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static ggml_backend_meta_split_state split_cb(const ggml_tensor * t, void * ud) {
    (void) t;
    (void) ud;
    ggml_backend_meta_split_state ss = {};
    ss.axis       = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    ss.nr[0]      = 1;
    ss.n_segments = 1;
    return ss;
}

static int run_case(ggml_backend_dev_t meta_dev) {
    ggml_backend_t meta = ggml_backend_dev_init(meta_dev, nullptr);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(meta_dev);
    const int64_t ne0 = 64, ne1 = 4;
    const int     N   = 4000;

    ggml_context * cw = ggml_init({ 4*ggml_tensor_overhead(), nullptr, true });
    ggml_tensor * w = ggml_new_tensor_2d(cw, GGML_TYPE_F32, ne0, ne1); ggml_set_name(w, "w");
    ggml_tensor * x = ggml_new_tensor_2d(cw, GGML_TYPE_F32, ne0, ne1); ggml_set_name(x, "x");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(cw, buft);
    std::vector<float> wv(ne0*ne1), xv(ne0*ne1);
    for (int64_t i = 0; i < ne0*ne1; ++i) {
        wv[i] = 0.001f * (float) ((i % 7) + 1);
        xv[i] = (float) (i % 5) - 2.0f;
    }
    ggml_backend_tensor_set(w, wv.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));

    const size_t n_nodes = N + 16;
    ggml_context * cg = ggml_init({ n_nodes*ggml_tensor_overhead() + ggml_graph_overhead_custom(n_nodes, false), nullptr, true });
    ggml_cgraph * gf = ggml_new_graph_custom(cg, n_nodes, false);
    ggml_tensor * y = x;
    for (int i = 0; i < N; ++i) {
        y = ggml_add(cg, y, w);
    }
    ggml_tensor * p = ggml_add(cg, y, w); ggml_set_name(p, "p");
    ggml_tensor * q = ggml_add(cg, p, w); ggml_set_name(q, "q");
    ggml_set_output(q);
    ggml_build_forward_expand(gf, q);
    ggml_gallocr_t ga = ggml_gallocr_new(buft);
    if (!ggml_gallocr_alloc_graph(ga, gf)) {
        fprintf(stderr, "FAIL: alloc\n");
        return 1;
    }

    // a changed header at a cached address (as when a new graph reuses addresses)
    ggml_set_name(p, "p_changed");

    int bad = 0;
    ggml_backend_meta_split_state ss = {};
    size_t n_devs = 0;
    const bool got = ggml_backend_meta_get_tensor_split_state(q, &ss, &n_devs);
    const bool ss_ok = got && ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && n_devs == 2;
    printf("%s p changed below the lookup: q at the end of a %d-node chain: axis=%s n_devs=%zu\n", ss_ok ? "ok  " : "FAIL",
           N + 2, ggml_backend_meta_split_axis_name(ss.axis), n_devs);
    bad += !ss_ok;

    if (ggml_backend_graph_compute(meta, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: compute\n");
        return 1;
    }
    std::vector<float> out(ne0*ne1);
    ggml_backend_tensor_get(q, out.data(), 0, ggml_nbytes(q));
    double max_err = 0.0;
    for (int64_t i = 0; i < ne0*ne1; ++i) {
        const double ref = (double) xv[i] + (double) (N + 2) * (double) wv[i];
        max_err = fmax(max_err, fabs((double) out[i] - ref));
    }
    const bool val_ok = max_err < 0.01; // 4,002 fp32 adds of <= 0.007: rounding stays far below 0.01
    printf("%s compute: max_err vs x + (N+2)*w = %.6f\n", val_ok ? "ok  " : "FAIL", max_err);
    bad += !val_ok;

    ggml_gallocr_free(ga);
    ggml_free(cg);
    ggml_backend_buffer_free(wbuf);
    ggml_free(cw);
    ggml_backend_free(meta);
    return bad;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        printf("SKIP: no CPU device\n");
        return 77;
    }
    ggml_backend_dev_t devs[2] = { cpu, cpu };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs, 2, split_cb, nullptr);
    const int bad = run_case(meta_dev);
    printf("SSDEPTH-UNIT %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
