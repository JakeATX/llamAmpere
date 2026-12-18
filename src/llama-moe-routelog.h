#pragma once

// Opt-in routed-expert traffic log (LLAMA_MOE_ROUTE_LOG=<path>, default off; nothing is added to the graph when unset).
// Per layer and expert it accumulates: hits (routes), sum of routing weights and sum of squared routing weights, where
// the weights are the final per-route weights of build_moe_ffn (after the model's normalisation and scale), measured
// on the ORIGINAL expert ids (before any hot/cold bucket remap). Used to rank experts for the B2 hot/cold split.
// The graph hook is ggml_map_custom2(weights, selected_experts, llama_moe_routelog_op); it copies weights through
// and runs single threaded on the CPU backend (a logging run, not a speed run).
//
// File (JSON, rewritten atomically on exit and every LLAMA_MOE_ROUTE_LOG_EVERY calls, default 4000):
//   {"version":1,"layers":{"<il>":{"n_expert":E,"tokens":T,"hits":[E],"wsum":[E],"w2sum":[E]}, ...}}

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

struct llama_moe_routelog {
    struct layer {
        int64_t               n_expert = 0;
        uint64_t              tokens   = 0;
        std::vector<uint64_t> hits;
        std::vector<double>   wsum;
        std::vector<double>   w2sum;
    };

    std::mutex            mtx;
    std::map<int, layer>  layers;
    std::string           path;
    uint64_t              calls = 0;
    uint64_t              every = 4000;

    static llama_moe_routelog & get() {
        static llama_moe_routelog inst;
        return inst;
    }
    ~llama_moe_routelog() { dump(); }

    bool enabled() const { return !path.empty(); }

    void init_from_env() {
        const char * p = getenv("LLAMA_MOE_ROUTE_LOG");
        path = (p && *p) ? p : "";
        const char * e = getenv("LLAMA_MOE_ROUTE_LOG_EVERY");
        if (e && atoll(e) > 0) every = (uint64_t) atoll(e);
    }

    // sel: i32 ids [n_used, n_tok] with strides (bytes); w: f32 weights [1, n_used, n_tok]. ids < 0 or >= n_expert skipped.
    void add(int il, int64_t n_expert, int64_t n_used, int64_t n_tok,
             const char * sel, size_t sel_nb0, size_t sel_nb1, const char * w, size_t w_nb1, size_t w_nb2) {
        std::lock_guard<std::mutex> lk(mtx);
        layer & L = layers[il];
        if (L.n_expert == 0) {
            L.n_expert = n_expert;
            L.hits.assign((size_t) n_expert, 0);
            L.wsum.assign((size_t) n_expert, 0.0);
            L.w2sum.assign((size_t) n_expert, 0.0);
        }
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t k = 0; k < n_used; ++k) {
                int32_t id; float wv;
                memcpy(&id, sel + k * sel_nb0 + t * sel_nb1, 4);
                memcpy(&wv, w + k * w_nb1 + t * w_nb2, 4);
                if (id < 0 || id >= n_expert) continue;
                L.hits[(size_t) id] += 1;
                L.wsum[(size_t) id] += wv;
                L.w2sum[(size_t) id] += (double) wv * wv;
            }
        }
        L.tokens += (uint64_t) n_tok;
        if (++calls % every == 0) dump_locked();
    }

    void dump() {
        std::lock_guard<std::mutex> lk(mtx);
        dump_locked();
    }

    void dump_locked() const {
        if (path.empty() || layers.empty()) return;
        const std::string tmp = path + ".tmp";
        FILE * f = fopen(tmp.c_str(), "w");
        if (!f) return;
        fprintf(f, "{\"version\":1,\"layers\":{");
        bool first = true;
        for (const auto & kv : layers) {
            const layer & L = kv.second;
            fprintf(f, "%s\"%d\":{\"n_expert\":%lld,\"tokens\":%llu,\"hits\":[", first ? "" : ",", kv.first, (long long) L.n_expert, (unsigned long long) L.tokens);
            for (size_t e = 0; e < L.hits.size(); ++e) fprintf(f, "%s%llu", e ? "," : "", (unsigned long long) L.hits[e]);
            fprintf(f, "],\"wsum\":[");
            for (size_t e = 0; e < L.wsum.size(); ++e) fprintf(f, "%s%.9g", e ? "," : "", L.wsum[e]);
            fprintf(f, "],\"w2sum\":[");
            for (size_t e = 0; e < L.w2sum.size(); ++e) fprintf(f, "%s%.9g", e ? "," : "", L.w2sum[e]);
            fprintf(f, "]}");
            first = false;
        }
        fprintf(f, "}}\n");
        fclose(f);
        rename(tmp.c_str(), path.c_str());
    }
};

static inline bool llama_moe_routelog_enabled() {
    static const bool on = [] { llama_moe_routelog::get().init_from_env(); return llama_moe_routelog::get().enabled(); }();
    return on;
}

// userdata = (void *) (intptr_t) ((il + 1) | (n_expert << 16))   (il < 65535)
static inline void * llama_moe_routelog_pack(int il, int64_t n_expert) {
    return (void *) (intptr_t) ((int64_t) (il + 1) | (n_expert << 16));
}

static inline void llama_moe_routelog_op(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int /*nth*/, void * ud) {
    if (ith != 0) return;
    GGML_ASSERT(a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_nelements(a) == ggml_nelements(dst) && a->ne[0] == 1);
    const int64_t pk = (int64_t) (intptr_t) ud;
    const int il = (int) (pk & 0xFFFF) - 1;
    const int64_t n_expert = pk >> 16;
    const int64_t n_used = a->ne[1], n_tok = a->ne[2];
    GGML_ASSERT(b->ne[0] == n_used && b->ne[1] == n_tok);
    // copy through, respecting a's strides
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t k = 0; k < n_used; ++k)
            memcpy((char *) dst->data + k * dst->nb[1] + t * dst->nb[2], (const char *) a->data + k * a->nb[1] + t * a->nb[2], 4);
    llama_moe_routelog::get().add(il, n_expert, n_used, n_tok, (const char *) b->data, b->nb[0], b->nb[1],
                                  (const char *) a->data, a->nb[1], a->nb[2]);
}
