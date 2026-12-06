// fork HOSTCPU-2: LLAMA_BOOKKEEP_TIMING counters. Default run: the flag is set here before first use, so the
// scheduler counts its CPU split and the sampler chain times its child. "off": flag unset, every counter stays zero.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-bookkeep.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

int main(int argc, char ** argv) {
    const bool on = !(argc > 1 && strcmp(argv[1], "off") == 0);
#ifdef _WIN32
    _putenv_s("LLAMA_BOOKKEEP_TIMING", on ? "1" : "0");
#else
    if (on) { setenv("LLAMA_BOOKKEEP_TIMING", "1", 1); } else { unsetenv("LLAMA_BOOKKEEP_TIMING"); }
#endif

    if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        ggml_backend_load_all();
    }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    CHECK(cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, false);
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_set_input(a);
    ggml_tensor * out = ggml_scale(ctx, a, 2.0f);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    CHECK(ggml_backend_sched_alloc_graph(sched, gf));
    std::vector<float> x(64, 1.5f);
    ggml_backend_tensor_set(a, x.data(), 0, x.size() * sizeof(float));
    CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
    float y = 0.0f;
    ggml_backend_tensor_get(out, &y, 0, sizeof(y));
    CHECK(y == 3.0f); // same result either way

    const auto p = ggml_backend_sched_get_bookkeep_perf(sched);
    CHECK(p.gpu_split_calls == 0 && p.other_split_calls == 0);
    CHECK(on ? p.cpu_split_calls == 1 : (p.cpu_split_calls == 0 && p.cpu_compute_host_us == 0 && p.session_host_us == 0));

    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(2));
    llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    std::vector<llama_token_data> cur = { {0, 0.1f, 0.0f}, {1, 0.9f, 0.0f}, {2, 0.5f, 0.0f} };
    llama_token_data_array arr = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(chain, &arr);
    CHECK(arr.selected >= 0 && arr.data[arr.selected].id == 1);
    const auto kids = llama_perf_sampler_children(chain);
    CHECK(on ? (kids.size() == 2 && kids[0].calls == 1 && kids[1].calls == 1 && strcmp(kids[0].name, "top-k") == 0) : kids.empty());
    llama_sampler * clone = llama_sampler_clone(chain);
    CHECK(llama_perf_sampler_children(clone).size() == kids.size());
    llama_perf_sampler_reset(chain);
    CHECK(llama_perf_sampler_children(chain).empty());
    CHECK(llama_perf_bookkeep_context(nullptr).sync_calls == 0);
    CHECK(llama_perf_bookkeep_context(nullptr).bucket == -1);

    llama_sampler_free(clone);
    llama_sampler_free(chain);
    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    printf("test-bookkeep-timing %s: OK\n", on ? "on" : "off");
    return 0;
}
