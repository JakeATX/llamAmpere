#pragma once
// [KLM-TYPECOV] GGML_CUDA_PATH_LOG=<level> (default off, parsed once and cached; a host-only log, never touches a kernel or its output):
//   1  slow-path sinks only: one line per (sink, weight type, width bucket)
//        PATHLOG sink=<cublas|ai4-ref|ai4-id-ref|ait-ref|ait-ref-exact|ai65nl-ref|exl3-cublas|tq4_1s-cublas> type=<ggml type> n=<1|2-8|9-32|33-511|512+> tensor=<name> ne=<ne0>,<ne1>
//   2  level 1 + the CHOSEN kernel family of every weight matmul / get_rows, one line per (family, op, type, width bucket)
//        PATHFAM fam=<mmvq|mmq|mmq-few|mmvf|mmf|ai4|ai4-decode-fast|ait-fast|ait-mmq|cublas|...> op=<mul_mat|mul_mat_id|get_rows> type=<ggml type> n=<bucket> nx=<exact n> tensor=<name> ne=<ne0>,<ne1>,<ne2>
//   3  as 2, but the dedupe key is the exact (n, ne0, ne1, ne2, tensor name) instead of the bucket (used by tests/test-typecov.cpp, one line per case and width)
// so a per-preset run (decode + prefill) shows whether any shipped weight type lands on the cuBLAS-dequant or reference path.
// The old checker (tq/h/klm_typecov.py) only reads PATHLOG lines; PATHFAM lines are new and ignored by it, level 1 output is unchanged.
// Host-only; at most 4096 distinct lines per process (PATHFAM) / per translation unit (PATHLOG); no effect when the variable is unset.
// GGML_CUDA_PATH_LOG_MMID_ONLY=1 reserves PATHFAM coverage for mul_mat_id on long multi-width runs.
// Level 2/3 builds a string key and takes a mutex per dispatch until the cap: use it for coverage runs only, NEVER in a speed / ABBA run.
// Family names ending ":entry" are dispatcher entry points (no leaf logged yet); the tool warns when a case shows only those.
#include "common.cuh"
#include "path-log-format.h"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

// plain inline (one instance per library, so every .cu agrees)
inline int ggml_cuda_path_log_level() {
    static const int level = [] {
        const char * e = std::getenv("GGML_CUDA_PATH_LOG");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    return level;
}

inline const char * ggml_cuda_path_log_bucket(int64_t n_tok) {   // PATHLOG (level 1): unchanged
    return n_tok <= 1 ? "1" : n_tok <= 8 ? "2-8" : n_tok <= 32 ? "9-32" : n_tok < 512 ? "33-511" : "512+";
}

// PATHFAM buckets split 33-511 at 64 (the AIF mmq minimum), so a decode-mmv line at 33..63 (by design) and one at >= 64 (mmq declined)
// never share a dedupe key at level 2
inline const char * ggml_cuda_path_fam_bucket(int64_t n_tok) {
    return n_tok <= 1 ? "1" : n_tok <= 8 ? "2-8" : n_tok <= 32 ? "9-32" : n_tok < 64 ? "33-63" : n_tok < 512 ? "64-511" : "512+";
}

static inline void ggml_cuda_path_log(const char * sink, const ggml_tensor * w, int64_t n_tok) {
    const int level = ggml_cuda_path_log_level();
    if (level == 0 || w == nullptr) {
        return;
    }
    const char * nb = ggml_cuda_path_log_bucket(n_tok);
    static std::mutex mu;
    static std::set<std::string> seen;
    std::string key = std::string(sink) + '|' + ggml_type_name(w->type) + '|' + nb;
    if (level >= 3) {
        key += '|' + std::to_string(n_tok) + '|' + std::to_string(w->ne[0]) + '|' + std::to_string(w->ne[1]) + '|' + std::to_string(w->ne[2]) + '|' + w->name;
    }
    {
        std::lock_guard<std::mutex> lock(mu);
        if (seen.size() >= 4096 || !seen.insert(key).second) {
            return;
        }
    }
    GGML_LOG_INFO(GGML_CUDA_PATHLOG_FMT, sink, ggml_type_name(w->type), nb, w->name,
                  (long long) w->ne[0], (long long) w->ne[1]);
}

// chosen-family line (level >= 2). `type` + `ne*` are given explicitly so call sites deep in a dispatcher that only hold (type, M, N, K) can log too.
// One definition for the whole library (plain inline): the dedupe set is shared by every .cu that includes this header.
inline void ggml_cuda_path_fam_raw(const char * fam, const char * op, ggml_type type, int64_t n_tok,
                                   int64_t ne0, int64_t ne1, int64_t ne2, const char * name) {
    if (ggml_cuda_path_log_level() < 2) {
        return;
    }
    static const bool mmid_only = [] {
        const char * e = std::getenv("GGML_CUDA_PATH_LOG_MMID_ONLY");
        return e && std::atoi(e) != 0;
    }();
    if (mmid_only && std::strcmp(op, "mul_mat_id") != 0) {
        return;
    }
    static std::atomic<size_t> n_seen{0};
    if (n_seen.load(std::memory_order_relaxed) >= 4096) {
        return;   // the cap is reached: no string building, no lock
    }
    const char * nb = ggml_cuda_path_fam_bucket(n_tok);
    static std::mutex mu;
    static std::set<std::string> seen;
    std::string key = std::string(fam) + '|' + op + '|' + ggml_type_name(type) + '|' + nb;
    if (ggml_cuda_path_log_level() >= 3) {
        key += '|' + std::to_string(n_tok) + '|' + std::to_string(ne0) + '|' + std::to_string(ne1) + '|' + std::to_string(ne2) + '|' + (name != nullptr ? name : "");
    }
    {
        std::lock_guard<std::mutex> lock(mu);
        if (seen.size() >= 4096 || !seen.insert(key).second) {
            return;
        }
        n_seen.store(seen.size(), std::memory_order_relaxed);
    }
    GGML_LOG_INFO(GGML_CUDA_PATHFAM_FMT, fam, op, ggml_type_name(type), nb,
                  (long long) n_tok, name != nullptr && name[0] != 0 ? name : "-", (long long) ne0, (long long) ne1, (long long) ne2);
}

static inline void ggml_cuda_path_fam(const char * fam, const char * op, const ggml_tensor * w, int64_t n_tok) {
    if (ggml_cuda_path_log_level() < 2 || w == nullptr) {
        return;
    }
    ggml_cuda_path_fam_raw(fam, op, w->type, n_tok, w->ne[0], w->ne[1], w->ne[2], w->name);
}

// call-site macro: evaluates its arguments only when the level is >= 2 (one cached int compare when off)
#define GGML_CUDA_PATH_FAM(fam, op, w, n_tok) \
    do { if (ggml_cuda_path_log_level() >= 2) { ggml_cuda_path_fam((fam), (op), (w), (n_tok)); } } while (0)
#define GGML_CUDA_PATH_FAM_RAW(fam, op, type, n_tok, ne0, ne1, ne2, name) \
    do { if (ggml_cuda_path_log_level() >= 2) { ggml_cuda_path_fam_raw((fam), (op), (type), (n_tok), (ne0), (ne1), (ne2), (name)); } } while (0)
