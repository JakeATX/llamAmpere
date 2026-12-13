// fork (KVCAL): calibrated SJ-KVaRN K/V transform files (SJWU) for --sjkvarn-transform.
//
//   collect: llama-kvcal -m model.gguf -f calib.txt -c 4096 -b 512 -ub 512 --chunks 8 -ngl 99 -o stats.kvcs
//            runs the model over the text with a plain KV cache and accumulates, per full-attention layer and KV head,
//            sum k, sum k k^T (post-RoPE K), sum q q^T (post-RoPE Q of the head's query group) and sum v v^T, read from
//            the graph's Qcur/Kcur/Vcur nodes through the eval callback (no runtime change). Qwen 3.5/3.6 naming
//            (kvcal-capture.h); head dim 256 only (the loader's limit); other naming, e.g. Gemma 4, stops with an error.
//            Statistics are post-RoPE over positions 0..c-1: slow RoPE channels barely turn there, so judge a file
//            with a deep-context KLD screen too, not only short windows.
//   fit:     llama-kvcal fit --stats stats.kvcs -o model.sjwu [--ridge 0.05] [--only k|v] [--identity] [-t N]
//            fits the transforms (see kvcal-fit.h) and prints the model error against the built-in Hadamard per layer.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "kvcal-capture.h"
#include "kvcal-fit.h"

#include <atomic>
#include <cmath>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

struct collector {
    int D = 0, H = 0;              // head dim, KV heads (from the first captured K)
    int n_threads = 8;
    std::map<int, kvcal::layer_stats> layers;
    std::vector<char> host;
    std::vector<float> rows;
    std::map<std::string, int> names_asked;
};
collector g_col;

bool collect_cb(ggml_tensor * t, bool ask, void *) {
    collector & c = g_col;
    int il = -1;
    const int kind = kvcal::classify(t, il);
    if (kind < 0) { return ask ? false : true; }
    if (ask) {
        return true;
    }
    const int64_t D = t->ne[0], nh = t->ne[1], T = t->ne[2];
    if (c.D == 0 && kind != 0) { // Q (n_head wide) may come first: dropped until K/V fix H
        if (D != 256) {
            LOG_ERR("kvcal: head dim %lld, the SJWU loader takes 256 only\n", (long long) D);
            exit(1);
        }
        c.D = (int) D; c.H = (int) nh;
    }
    if (c.D == 0 || D != c.D || (kind != 0 && nh != c.H) || (kind == 0 && nh % c.H != 0)) {
        return true; // geometry differs from the cache's (e.g. a mixed-shape layer): not a transform layer
    }

    // copy to host and gather rows [T*nh][D] as f32, whatever the strides
    const size_t nbytes = ggml_nbytes(t);
    c.host.resize(nbytes);
    ggml_backend_tensor_get(t, c.host.data(), 0, nbytes);
    c.rows.resize((size_t) T*nh*D);
    for (int64_t tt = 0; tt < T; ++tt) for (int64_t h = 0; h < nh; ++h) {
        const char * src = c.host.data() + tt*t->nb[2] + h*t->nb[1];
        float * dst = c.rows.data() + ((size_t) h*T + tt)*D; // head-major: rows of one head are contiguous
        for (int64_t d = 0; d < D; ++d) {
            dst[d] = t->type == GGML_TYPE_F32 ? *(const float *) (src + d*t->nb[0]) : ggml_fp16_to_fp32(*(const ggml_fp16_t *) (src + d*t->nb[0]));
        }
    }

    auto & L = c.layers[il];
    if (L.heads.empty()) {
        L.il = il;
        L.heads.resize(c.H);
        for (auto & h : L.heads) { h.init(c.D); }
    }
    const int64_t gsz = kind == 0 ? nh / c.H : 1; // query heads per KV head (KV head g owns query heads [g*gsz, (g+1)*gsz))
    for (int g = 0; g < c.H; ++g) {
        kvcal::head_stats & hs = L.heads[g];
        const float * X = c.rows.data() + (size_t) g*gsz*T*D;
        const int64_t n = gsz*T;
        std::vector<double> & S = kind == 0 ? hs.sqq : kind == 1 ? hs.skk : hs.svv;
        std::vector<std::thread> th;
        for (int i = 0; i < c.n_threads; ++i) {
            th.emplace_back([&, i] { kvcal::accum_xxt(S.data(), X, n, D, (int) D, i, c.n_threads); });
        }
        for (auto & x : th) { x.join(); }
        if (kind == 1) {
            for (int64_t r = 0; r < n; ++r) for (int64_t d = 0; d < D; ++d) { hs.sk[d] += X[r*D + d]; }
        }
        (kind == 0 ? hs.n_q : kind == 1 ? hs.n_k : hs.n_v) += (double) n;
    }
    return true;
}

int run_fit(int argc, char ** argv) {
    std::string in, out;
    kvcal::fit_opts o;
    bool identity = false;
    int nt = (int) std::max(1u, std::thread::hardware_concurrency());
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) { fprintf(stderr, "kvcal fit: %s needs a value\n", a.c_str()); exit(1); } return argv[++i]; };
        if (a == "--stats") { in = next(); }
        else if (a == "-o" || a == "--output") { out = next(); }
        else if (a == "--ridge") { o.ridge = atof(next()); }
        else if (a == "--only") { const std::string v = next(); o.fit_k = v == "k"; o.fit_v = v == "v"; if (v != "k" && v != "v") { fprintf(stderr, "kvcal fit: --only k|v\n"); return 1; } }
        else if (a == "--identity") { identity = true; }
        else if (a == "-t" || a == "--threads") { nt = std::max(1, atoi(next())); }
        else { fprintf(stderr, "usage: llama-kvcal fit --stats FILE -o FILE.sjwu [--ridge R] [--only k|v] [--identity] [-t N]\n"); return 1; }
    }
    if (in.empty() || out.empty() || !(o.ridge >= 0.0)) {
        fprintf(stderr, "usage: llama-kvcal fit --stats FILE -o FILE.sjwu [--ridge R>=0] [--only k|v] [--identity] [-t N]\n");
        return 1;
    }
    int D = 0, H = 0;
    std::vector<kvcal::layer_stats> L;
    if (!kvcal::read_stats(in, D, H, L)) { fprintf(stderr, "kvcal fit: cannot read statistics %s\n", in.c_str()); return 1; }
    if (D != 256) { fprintf(stderr, "kvcal fit: head dim %d, the SJWU loader takes 256 only\n", D); return 1; }
    if (identity) { o.fit_k = o.fit_v = false; } // the built-in Hadamard written as a file: control arm
    fprintf(stderr, "kvcal fit: %zu layers, %d KV heads, D=%d, ridge %.4f (min %.4f), fit K %d V %d\n", L.size(), H, D, o.ridge, kvcal::min_ridge, o.fit_k, o.fit_v);

    std::vector<std::vector<kvcal::head_fit>> fits(L.size(), std::vector<kvcal::head_fit>(H));
    std::atomic<size_t> next_job{0};
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i) {
        th.emplace_back([&] {
            for (size_t j; (j = next_job++) < L.size()*H; ) { fits[j / H][j % H] = kvcal::fit_head(L[j / H].heads[j % H], D, o); }
        });
    }
    for (auto & x : th) { x.join(); }

    std::vector<int32_t> ils;
    double sk_h = 0, sk_f = 0, sv_h = 0, sv_f = 0;
    for (size_t l = 0; l < L.size(); ++l) {
        ils.push_back(L[l].il);
        double kh = 0, kf = 0, vh = 0, vf = 0;
        for (const auto & r : fits[l]) { kh += r.ek_had; kf += r.ek_fit; vh += r.ev_had; vf += r.ev_fit; }
        fprintf(stderr, "kvcal fit: layer %3d  tokens %.0f  model error fit/Hadamard  K %.4f  V %.4f\n",
                L[l].il, L[l].heads[0].n_k, kf/std::max(kh, 1e-300), vf/std::max(vh, 1e-300));
        sk_h += kh; sk_f += kf; sv_h += vh; sv_f += vf;
    }
    fprintf(stderr, "kvcal fit: all layers  model error fit/Hadamard  K %.4f  V %.4f (model only: the KLD screen decides)\n",
            sk_f/std::max(sk_h, 1e-300), sv_f/std::max(sv_h, 1e-300));
    for (size_t l = 0; l < L.size(); ++l) for (int h = 0; h < H; ++h) {
        if (!kvcal::fit_ok(fits[l][h])) {
            fprintf(stderr, "kvcal fit: layer %d head %d: non-finite or degenerate fit (raise --ridge); nothing written\n", L[l].il, h);
            return 1;
        }
    }
    if (!kvcal::write_sjwu(out, D, H, ils, fits)) { fprintf(stderr, "kvcal fit: cannot write %s\n", out.c_str()); return 1; }
    fprintf(stderr, "kvcal fit: wrote %s\n", out.c_str());
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc > 1 && strcmp(argv[1], "fit") == 0) {
        return run_fit(argc - 1, argv + 1);
    }

    common_params params;
    params.out_file = "kvcal.kvcs";
    params.n_ctx = 4096;
    params.n_chunks = 8;
    params.escape = false;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_IMATRIX)) {
        return 1;
    }
    params.n_batch = std::min(params.n_batch, params.n_ctx);
    params.warmup = false;
    g_col.n_threads = std::max(1, params.cpuparams.n_threads);

    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval = collect_cb;
    params.cb_eval_user_data = nullptr;
    auto llama_init = common_init_from_params(params);
    llama_context * ctx = llama_init->context();
    if (llama_init->model() == nullptr || ctx == nullptr) {
        LOG_ERR("kvcal: failed to load the model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(llama_init->model());
    const int n_ctx = (int) llama_n_ctx(ctx);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true, params.parse_special);
    const int n_chunk = std::min<int>(params.n_chunks < 0 ? INT32_MAX : params.n_chunks, (int) (tokens.size() / n_ctx));
    if (n_chunk < 1) {
        LOG_ERR("kvcal: the text has %zu tokens, need at least one chunk of %d (-c)\n", tokens.size(), n_ctx);
        return 1;
    }
    LOG_WRN("kvcal: collecting K/V/Q statistics over %d chunks of %d tokens (batch %d)\n", n_chunk, n_ctx, params.n_batch);

    common_batch batch(ctx);
    {
        // probe: one short decode fixes D and the KV head count before Q (n_head wide) arrives, then is discarded
        batch.clear();
        for (int k = 0; k < std::min(8, n_ctx); ++k) { batch.add(tokens[k], k, 0, false); }
        batch.set_output(batch.size() - 1, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) || g_col.D == 0) {
            LOG_ERR("kvcal: probe decode found no Kcur/Vcur capture node: this model's graph names differ\n");
            return 1;
        }
        g_col.layers.clear();
    }
    for (int ch = 0; ch < n_chunk; ++ch) {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int p = 0; p < n_ctx; p += params.n_batch) {
            batch.clear();
            const int nb = std::min(params.n_batch, n_ctx - p);
            for (int k = 0; k < nb; ++k) {
                const llama_token tok = (p + k == 0 && llama_vocab_get_add_bos(vocab)) ? llama_vocab_bos(vocab) : tokens[(size_t) ch*n_ctx + p + k];
                batch.add(tok, p + k, 0, p + k == n_ctx - 1);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("kvcal: decode failed\n");
                return 1;
            }
            if (ch == 0 && p + params.n_batch >= n_ctx) {
                // fail fast: every captured layer must have all three of q, k and v
                size_t full = 0;
                for (const auto & [il, L] : g_col.layers) { full += L.heads[0].n_q > 0 && L.heads[0].n_k > 0 && L.heads[0].n_v > 0; }
                if (g_col.layers.empty() || full != g_col.layers.size()) {
                    LOG_ERR("kvcal: no complete post-RoPE Qcur/Kcur + Vcur capture (%zu layers seen, %zu complete): this model's graph names differ\n",
                            g_col.layers.size(), full);
                    return 1;
                }
                LOG_WRN("kvcal: capturing %zu attention layers, D=%d, %d KV heads\n", g_col.layers.size(), g_col.D, g_col.H);
            }
        }
        LOG_WRN("kvcal: chunk %d/%d done\n", ch + 1, n_chunk);
    }

    std::vector<kvcal::layer_stats> out;
    for (auto & [il, L] : g_col.layers) {
        for (auto & h : L.heads) { kvcal::sym_fill(h.skk, g_col.D); kvcal::sym_fill(h.sqq, g_col.D); kvcal::sym_fill(h.svv, g_col.D); }
        out.push_back(std::move(L));
    }
    for (const auto & l : out) for (const auto & h : l.heads) for (const auto * m : { &h.skk, &h.sqq, &h.svv, &h.sk }) {
        for (double x : *m) {
            if (!std::isfinite(x)) { LOG_ERR("kvcal: non-finite statistics in layer %d (model output NaN/inf?); nothing written\n", l.il); return 1; }
        }
    }
    if (!kvcal::write_stats(params.out_file, g_col.D, g_col.H, out)) {
        LOG_ERR("kvcal: cannot write %s\n", params.out_file.c_str());
        return 1;
    }
    LOG_WRN("kvcal: wrote statistics for %zu layers to %s\n", out.size(), params.out_file.c_str());
    llama_backend_free();
    return 0;
}
