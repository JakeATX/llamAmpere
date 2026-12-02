#pragma once
// [KLM-TYPECOV] GGML_CUDA_PATH_LOG=1 (default off, read once): every slow-path sink prints one line per (sink, weight type, width bucket),
//   PATHLOG sink=<cublas|ai4-ref|ai4-id-ref|ait-ref|ait-ref-exact|ai65nl-ref|exl3-cublas|tq4_1s-cublas> type=<ggml type> n=<1|2-8|9-32|33-511|512+> tensor=<name> ne=<ne0>,<ne1>
// so a per-preset run (decode + prefill) shows whether any shipped weight type lands on the cuBLAS-dequant or reference path.
// The checker (/mnt/data/surge/wq/tq/h/klm_typecov.py) fails a preset on any PATHLOG line whose type is a quantized weight type.
// Host-only; at most 4096 distinct lines per translation unit (static state is per .cu file); no effect when the variable is unset.
#include "common.cuh"
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>

static inline void ggml_cuda_path_log(const char * sink, const ggml_tensor * w, int64_t n_tok) {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_PATH_LOG");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (!on || w == nullptr) {
        return;
    }
    const char * nb = n_tok <= 1 ? "1" : n_tok <= 8 ? "2-8" : n_tok <= 32 ? "9-32" : n_tok < 512 ? "33-511" : "512+";
    static std::mutex mu;
    static std::set<std::string> seen;
    const std::string key = std::string(sink) + '|' + ggml_type_name(w->type) + '|' + nb;
    {
        std::lock_guard<std::mutex> lock(mu);
        if (seen.size() >= 4096 || !seen.insert(key).second) {
            return;
        }
    }
    GGML_LOG_INFO("PATHLOG sink=%s type=%s n=%s tensor=%s ne=%lld,%lld\n", sink, ggml_type_name(w->type), nb, w->name,
                  (long long) w->ne[0], (long long) w->ne[1]);
}
