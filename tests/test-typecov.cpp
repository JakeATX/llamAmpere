// [KLM-TYPECOV] type x op x width coverage check (test-backend-ops style).
//
//   test-typecov selftest [MODEL.gguf ...]   CPU only: plan + classifier unit tests (no weights loaded; optional real headers)
//   test-typecov plan MODEL.gguf             CPU only: list each (op, type, shape) the model uses for matmul-like ops (headers only)
//   test-typecov run  MODEL.gguf [options]   CUDA: for each (type, shape) at N = 1,4,8,512 build a one-node ggml graph with random
//                                            weights of that type, run it, read the kernel family from GGML_CUDA_PATH_LOG=3, and FAIL
//                                            when a quantized type lands on a reference / dequant+cuBLAS / sorted-per-expert / CPU path.
//   test-typecov check LOGFILE               classify PATHFAM / PATHLOG lines captured from a normal run (no GGUF, no GPU)
//
// Only tensor HEADERS are read (gguf_init_from_file with no_alloc and a no-data ggml context). No weight file is ever loaded: the run mode
// allocates ONE synthetic weight of the planned shape on the GPU and fills it with pseudo-random bytes (valid for every block format as a
// bit pattern, so the choice of kernel is real; the numbers are meaningless and are not checked).
//
// Verdict per case: PASS (a tuned family), ALLOWED (slow family listed in the allow file), WARN (float weight on cuBLAS, generic ai4 mm
// kernels, or no family line logged), FAIL (quantized type on a slow family, or the CUDA backend refuses the op = CPU fallback).
// Exit code 0 = no FAIL, 1 = at least one FAIL, 2 = could not run.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------------------------------------------------
// plan: header-only tensor census
// ---------------------------------------------------------------------------------------------------------------------

enum class tc_op { MUL_MAT, MUL_MAT_ID, GET_ROWS };

static const char * tc_op_name(tc_op op) {
    switch (op) {
        case tc_op::MUL_MAT:    return "MUL_MAT";
        case tc_op::MUL_MAT_ID: return "MUL_MAT_ID";
        case tc_op::GET_ROWS:   return "GET_ROWS";
    }
    return "?";
}

struct tc_entry {
    tc_op       op = tc_op::MUL_MAT;
    ggml_type   type = GGML_TYPE_F32;
    int64_t     ne[3] = { 1, 1, 1 };     // weight shape [K, M, experts-or-batch]
    bool        per_expert_rows = false; // MUL_MAT_ID only: src1 has n_used rows per token (ffn_down) instead of 1
    int         count = 0;               // tensors sharing this exact (op, type, shape)
    uint64_t    bytes = 0;               // total bytes over those tensors
    std::string example;                 // first tensor name
    std::string note;                    // e.g. "tied lm head"
};

struct tc_plan {
    std::vector<tc_entry> entries;
    int      n_expert_used = 0;   // from <arch>.expert_used_count (0 = not a MoE / not present)
    uint64_t total_bytes = 0;
    int      n_tensors = 0;
    int      n_skipped = 0;       // 1D / norms / convs / biases
};

static bool contains(const std::string & s, const char * sub) { return s.find(sub) != std::string::npos; }

static bool ends_with(const std::string & s, const char * suf) {
    const size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

// Decide from the tensor NAME + shape which op uses the tensor. Returns false if the tensor is not a matmul-like weight.
static bool tc_classify_tensor(const std::string & name, int n_dims, const int64_t * ne, tc_op & op) {
    if (n_dims < 2 || ne[0] <= 1) {
        return false;                                  // vectors, scalars
    }
    if (!ends_with(name, ".weight")) {
        return false;                                  // .bias, .scale, a_log, ... are not matmul weights
    }
    static const char * const skip[] = { "norm", "conv1d", "rope_freqs", "ssm_a", "rel_b", "position_embd", "pos_embd" };
    for (const char * s : skip) {
        if (contains(name, s)) {
            return false;
        }
    }
    if (contains(name, "token_embd") || contains(name, "tok_embd") || contains(name, "embed_tokens")) {
        op = tc_op::GET_ROWS;                          // embedding / PLE lookup
        return true;
    }
    if (n_dims >= 3 && contains(name, "exps")) {
        op = tc_op::MUL_MAT_ID;
        return true;
    }
    if (ne[1] <= 1) {
        return false;                                  // [K,1] gates ggml folds into elementwise ops
    }
    op = tc_op::MUL_MAT;
    return true;
}

static std::string tc_entry_key(const tc_entry & e) {
    char key[256];
    snprintf(key, sizeof(key), "%d|%d|%lld|%lld|%lld|%d", (int) e.op, (int) e.type, (long long) e.ne[0], (long long) e.ne[1],
             (long long) e.ne[2], (int) e.per_expert_rows);
    return key;
}

static bool tc_plan_from_gguf(const char * path, tc_plan & plan, std::string & err) {
    ggml_context * meta = nullptr;
    gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ &meta };
    gguf_context * g = gguf_init_from_file(path, ip);
    if (!g) {
        err = std::string("cannot read GGUF header: ") + path;
        return false;
    }
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka >= 0) {
        const std::string arch = gguf_get_val_str(g, ka);
        const int64_t k = gguf_find_key(g, (arch + ".expert_used_count").c_str());
        if (k >= 0) {
            plan.n_expert_used = (int) gguf_get_val_u32(g, k);
        }
    }
    std::map<std::string, size_t> index;
    bool have_output = false;
    tc_entry tied;
    bool have_tied = false;
    const int64_t nt = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < nt; ++i) {
        const char * cname = gguf_get_tensor_name(g, i);
        const std::string name = cname;
        const ggml_tensor * t = ggml_get_tensor(meta, cname);
        if (!t) {
            continue;
        }
        plan.n_tensors++;
        const uint64_t nbytes = gguf_get_tensor_size(g, i);
        plan.total_bytes += nbytes;
        if (name == "output.weight" || name == "lm_head.weight") {
            have_output = true;
        }
        tc_op op;
        if (!tc_classify_tensor(name, ggml_n_dims(t), t->ne, op)) {
            plan.n_skipped++;
            continue;
        }
        tc_entry e;
        e.op = op;
        e.type = t->type;
        e.ne[0] = t->ne[0]; e.ne[1] = t->ne[1]; e.ne[2] = t->ne[2] * t->ne[3];
        e.per_expert_rows = op == tc_op::MUL_MAT_ID && contains(name, "down");
        e.example = name;
        e.count = 1;
        e.bytes = nbytes;
        if (op == tc_op::GET_ROWS && name == "token_embd.weight") {
            tied = e;                                   // becomes the lm head if the file has no output.weight
            tied.op = tc_op::MUL_MAT;
            tied.note = "tied lm head (no output.weight in file)";
            have_tied = true;
        }
        const std::string key = tc_entry_key(e);
        auto it = index.find(key);
        if (it == index.end()) {
            index[key] = plan.entries.size();
            plan.entries.push_back(e);
        } else {
            plan.entries[it->second].count++;
            plan.entries[it->second].bytes += nbytes;
        }
    }
    if (have_tied && !have_output) {
        const std::string key = tc_entry_key(tied);
        auto it = index.find(key);
        if (it == index.end()) {
            tied.bytes = 0;   // the bytes already count under GET_ROWS
            plan.entries.push_back(tied);
        } else {
            plan.entries[it->second].count++;
            plan.entries[it->second].note = tied.note;
        }
    }
    std::stable_sort(plan.entries.begin(), plan.entries.end(), [](const tc_entry & a, const tc_entry & b) { return a.bytes > b.bytes; });
    gguf_free(g);
    ggml_free(meta);
    return true;
}

static void tc_print_plan(const tc_plan & plan) {
    printf("TYPECOV plan: %d tensors, %d skipped (norm/1D/bias/conv), %zu distinct (op,type,shape), expert_used_count=%d, %.3f GB\n",
           plan.n_tensors, plan.n_skipped, plan.entries.size(), plan.n_expert_used, plan.total_bytes / 1e9);
    std::map<std::string, uint64_t> by_type;
    for (const auto & e : plan.entries) {
        by_type[ggml_type_name(e.type)] += e.bytes;
        printf("PLAN op=%s type=%s ne=%lld,%lld,%lld count=%d bytes=%.1fMB name=%s%s%s\n", tc_op_name(e.op), ggml_type_name(e.type),
               (long long) e.ne[0], (long long) e.ne[1], (long long) e.ne[2], e.count, e.bytes / 1e6, e.example.c_str(),
               e.note.empty() ? "" : " note=", e.note.c_str());
    }
    for (const auto & kv : by_type) {
        printf("PLAN-TYPE %s %.1f%% of file bytes\n", kv.first.c_str(), plan.total_bytes ? 100.0 * kv.second / plan.total_bytes : 0.0);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// log parsing + classification (pure, no GPU)
// ---------------------------------------------------------------------------------------------------------------------

struct tc_logline {
    bool        fam = false;   // PATHFAM (chosen family) vs PATHLOG (slow sink)
    std::string name;          // family or sink
    std::string type;
};

static std::string tc_lower(std::string s) {
    for (auto & c : s) { c = (char) tolower((unsigned char) c); }
    return s;
}

static bool tc_parse_line(const std::string & line, tc_logline & out) {
    size_t p = line.find("PATHFAM ");
    out.fam = p != std::string::npos;
    if (!out.fam) {
        p = line.find("PATHLOG ");
        if (p == std::string::npos) {
            return false;
        }
    }
    std::istringstream ss(line.substr(p + 8));
    std::string tok;
    bool have_name = false, have_type = false;
    while (ss >> tok) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) { continue; }
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if ((k == "fam" && out.fam) || (k == "sink" && !out.fam)) { out.name = v; have_name = true; }
        else if (k == "type") { out.type = tc_lower(v); have_type = true; }
    }
    return have_name && have_type;
}

static bool tc_is_float_type(const std::string & t) { return t == "f32" || t == "f16" || t == "bf16"; }

// families that are a reference / dequant + cuBLAS / sorted-per-expert generic path
static bool tc_is_slow_family(const std::string & f) {
    static const std::set<std::string> slow = { "cublas", "sorted-per-expert-loop" };
    return slow.count(f) != 0 || ends_with(f, "-ref") || ends_with(f, "-ref-exact") || ends_with(f, "-cublas");
}

// untuned generic kernels: reported as WARN, not FAIL
static bool tc_is_generic_family(const std::string & f) { return f == "ai4-mm-default"; }

struct tc_allow {
    std::string type, fam, op;   // "*" = any
    int64_t nmin = 0, nmax = INT64_MAX;
    std::string why;
};

static bool tc_load_allow(const std::string & path, std::vector<tc_allow> & out, std::string & err) {
    std::ifstream f(path);
    if (!f) {
        err = "cannot open allow file " + path;
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        std::string why;
        const size_t h = line.find('#');
        if (h != std::string::npos) { why = line.substr(h + 1); line = line.substr(0, h); }
        std::istringstream ss(line);
        std::string spec;
        if (!(ss >> spec)) { continue; }
        std::vector<std::string> parts;
        std::stringstream ps(spec);
        std::string p;
        while (std::getline(ps, p, ':')) { parts.push_back(p); }
        if (parts.size() < 2) { err = "bad allow line: " + line; return false; }
        tc_allow a;
        a.type = tc_lower(parts[0]);
        a.fam = parts[1];
        a.op = parts.size() > 2 ? parts[2] : "*";
        if (parts.size() > 3) {
            const size_t d = parts[3].find('-');
            if (d == std::string::npos) { err = "bad N range: " + line; return false; }
            a.nmin = atoll(parts[3].substr(0, d).c_str());
            a.nmax = atoll(parts[3].substr(d + 1).c_str());
        }
        a.why = why;
        out.push_back(a);
    }
    return true;
}

static bool tc_allowed(const std::vector<tc_allow> & al, const std::string & type, const std::string & fam, const char * op, int64_t n) {
    for (const auto & a : al) {
        if ((a.type == "*" || a.type == type) && (a.fam == "*" || a.fam == fam) && (a.op == "*" || a.op == op) && n >= a.nmin && n <= a.nmax) {
            return true;
        }
    }
    return false;
}

enum class tc_sev { PASS = 0, ALLOWED = 1, WARN = 2, FAIL = 3 };

static const char * tc_sev_name(tc_sev s) {
    switch (s) {
        case tc_sev::PASS:    return "PASS";
        case tc_sev::ALLOWED: return "ALLOWED";
        case tc_sev::WARN:    return "WARN";
        case tc_sev::FAIL:    return "FAIL";
    }
    return "?";
}

struct tc_verdict {
    tc_sev      sev = tc_sev::PASS;
    std::string families;   // comma list
    std::string reason;
};

// lines: the log lines captured while ONE case ran (all lines belong to this weight type). cpu_fallback: backend refused the op.
// A line starting with "TYPECOV-ERROR" (the run itself failed) is a FAIL.
static tc_verdict tc_classify(const std::string & type_in, const char * op, int64_t n, const std::vector<std::string> & lines, bool cpu_fallback,
                              const std::vector<tc_allow> & allow) {
    tc_verdict v;
    const std::string type = tc_lower(type_in);
    std::set<std::string> fams;
    auto raise = [&](tc_sev s, const std::string & why) {
        if (s > v.sev) { v.sev = s; }
        v.reason += why + "; ";
    };
    for (const auto & l : lines) {
        tc_logline p;
        if (l.rfind("TYPECOV-ERROR", 0) == 0) {
            raise(tc_sev::FAIL, l);
        } else if (tc_parse_line(l, p)) {
            fams.insert(p.name);
        } else if (l.find("PATHFAM") != std::string::npos || l.find("PATHLOG") != std::string::npos) {
            raise(tc_sev::FAIL, "unparsable log line");   // a dropped / garbled line must never read as PASS
        }
    }
    for (const auto & f : fams) {
        v.families += (v.families.empty() ? "" : ",") + f;
    }
    if (cpu_fallback) {
        if (tc_allowed(allow, type, "cpu", op, n)) { raise(tc_sev::ALLOWED, "CPU fallback allow-listed"); }
        else                                       { raise(tc_sev::FAIL, "CUDA backend does not support this op: CPU fallback"); }
        return v;
    }
    for (const auto & f : fams) {
        if (tc_is_slow_family(f)) {
            if (tc_allowed(allow, type, f, op, n)) {
                raise(tc_sev::ALLOWED, "slow family '" + f + "' allow-listed");
            } else if (tc_is_float_type(type)) {
                raise(tc_sev::WARN, "float weight on slow family '" + f + "'");
            } else {
                raise(tc_sev::FAIL, "quantized type on slow family '" + f + "'");
            }
        } else if (tc_is_generic_family(f)) {
            if (tc_allowed(allow, type, f, op, n)) { raise(tc_sev::ALLOWED, "generic family '" + f + "' allow-listed"); }
            else                                   { raise(tc_sev::WARN, "generic untuned family '" + f + "'"); }
        }
    }
    if (fams.empty() && v.sev < tc_sev::WARN) {
        raise(tc_sev::WARN, "no PATHFAM/PATHLOG line (route not instrumented, or a libggml-cuda without GGML_CUDA_PATH_LOG=3)");
    }
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// CUDA run mode
// ---------------------------------------------------------------------------------------------------------------------

struct tc_capture {
    std::vector<std::string> * sink = nullptr;
    bool                       verbose = false;
};

static tc_capture g_cap;

static void tc_log_cb(ggml_log_level level, const char * text, void *) {
    if (text && (strstr(text, "PATHFAM") || strstr(text, "PATHLOG"))) {
        if (g_cap.sink) {
            std::string s = text;
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) { s.pop_back(); }
            g_cap.sink->push_back(s);
        }
        return;
    }
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR || g_cap.verbose) {
        fputs(text, stderr);
    }
}

static void tc_setenv(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

struct tc_rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

static std::vector<int64_t> tc_parse_ns(const std::string & s) {
    std::vector<int64_t> r;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) {
        if (!t.empty()) { r.push_back(atoll(t.c_str())); }
    }
    return r;
}

struct tc_run_opts {
    std::vector<int64_t> ns = { 1, 4, 8, 512 };
    int64_t max_weight_mb = 3072;       // reduce experts / skip above this (GPU memory, never host RAM: the fill uses one 8 MB host buffer)
    int device = 0;
    std::string allow_file;
    std::set<std::string> only_types;   // empty = all
    bool verbose = false;
};

static int tc_run(const char * model, const tc_run_opts & opt) {
    tc_plan plan;
    std::string err;
    if (!tc_plan_from_gguf(model, plan, err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    tc_print_plan(plan);
    std::vector<tc_allow> allow;
    if (!opt.allow_file.empty() && !tc_load_allow(opt.allow_file, allow, err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    tc_setenv("GGML_CUDA_PATH_LOG", "3");   // exact (n, shape, name) dedupe, read once by libggml-cuda at its first call
    ggml_log_set(tc_log_cb, nullptr);
    g_cap.verbose = opt.verbose;
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    int di = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU && strstr(ggml_backend_dev_name(d), "CUDA") != nullptr) {
            if (di++ == opt.device) { dev = d; break; }
        }
    }
    if (!dev) {
        fprintf(stderr, "TYPECOV: no CUDA device #%d (this mode needs the GPU; CPU-only machines use 'plan' / 'selftest')\n", opt.device);
        return 2;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        fprintf(stderr, "TYPECOV: cannot init %s\n", ggml_backend_dev_name(dev));
        return 2;
    }
    printf("TYPECOV device: %s\n", ggml_backend_dev_description(dev));

    std::vector<uint8_t> fill(8u << 20);
    tc_rng rng;
    for (size_t i = 0; i + 8 <= fill.size(); i += 8) {
        const uint64_t r = rng.next();
        memcpy(fill.data() + i, &r, 8);
    }

    int n_pass = 0, n_allowed = 0, n_warn = 0, n_fail = 0, n_notrun = 0;
    std::map<std::string, int> fail_types;
    for (size_t ei = 0; ei < plan.entries.size(); ++ei) {
        const tc_entry & e = plan.entries[ei];
        const std::string tname = ggml_type_name(e.type);
        if (!opt.only_types.empty() && !opt.only_types.count(tc_lower(tname))) { continue; }
        int64_t ne2 = e.ne[2];
        const int64_t row_bytes = (int64_t) ggml_row_size(e.type, e.ne[0]);
        const int64_t cap = opt.max_weight_mb << 20;
        std::string reduced;
        if (row_bytes * e.ne[1] * ne2 > cap && e.op == tc_op::MUL_MAT_ID) {
            const int64_t keep = std::max<int64_t>(std::max(1, plan.n_expert_used) * 2, cap / std::max<int64_t>(1, row_bytes * e.ne[1]));
            if (keep < ne2) {
                reduced = "experts " + std::to_string(ne2) + "->" + std::to_string(keep);
                ne2 = keep;
            }
        }
        if (row_bytes * e.ne[1] * ne2 > cap * 2) {
            printf("TYPECOV case op=%s type=%s ne=%lld,%lld,%lld n=* verdict=NOTRUN reason=weight %.0f MB over --max-weight-mb\n", tc_op_name(e.op),
                   tname.c_str(), (long long) e.ne[0], (long long) e.ne[1], (long long) ne2, row_bytes * e.ne[1] * ne2 / 1048576.0);
            n_notrun++;
            continue;
        }
        // one weight per entry, reused for every N (its own context + buffer)
        ggml_init_params wp = { ggml_tensor_overhead() * 4, nullptr, true };
        ggml_context * wctx = ggml_init(wp);
        ggml_tensor * w = e.op == tc_op::MUL_MAT_ID ? ggml_new_tensor_3d(wctx, e.type, e.ne[0], e.ne[1], ne2)
                        : e.op == tc_op::GET_ROWS   ? ggml_new_tensor_2d(wctx, e.type, e.ne[0], e.ne[1])
                        : e.ne[2] > 1               ? ggml_new_tensor_3d(wctx, e.type, e.ne[0], e.ne[1], e.ne[2])
                                                    : ggml_new_tensor_2d(wctx, e.type, e.ne[0], e.ne[1]);
        char wname[64];
        snprintf(wname, sizeof(wname), "tc%zu", ei);
        ggml_set_name(w, wname);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        if (!wbuf) {
            printf("TYPECOV case op=%s type=%s ne=%lld,%lld,%lld n=* verdict=NOTRUN reason=cannot allocate %.0f MB on the GPU\n", tc_op_name(e.op),
                   tname.c_str(), (long long) e.ne[0], (long long) e.ne[1], (long long) ne2, ggml_nbytes(w) / 1048576.0);
            ggml_free(wctx);
            n_notrun++;
            continue;
        }
        for (size_t off = 0; off < ggml_nbytes(w); off += fill.size()) {
            ggml_backend_tensor_set(w, fill.data(), off, std::min(fill.size(), ggml_nbytes(w) - off));
        }

        for (int64_t n : opt.ns) {
            ggml_init_params cp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() + (1u << 16), nullptr, true };
            ggml_context * ctx = ggml_init(cp);
            ggml_tensor * x = nullptr; ggml_tensor * ids = nullptr; ggml_tensor * y = nullptr;
            const int n_used = (int) std::min<int64_t>(std::max(1, plan.n_expert_used), ne2);
            if (e.op == tc_op::GET_ROWS) {
                ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
                y = ggml_get_rows(ctx, w, ids);
            } else if (e.op == tc_op::MUL_MAT_ID) {
                x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, e.ne[0], e.per_expert_rows ? n_used : 1, n);
                ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n);
                y = ggml_mul_mat_id(ctx, w, x, ids);
            } else {
                x = e.ne[2] > 1 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, e.ne[0], n, e.ne[2]) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, e.ne[0], n);
                y = ggml_mul_mat(ctx, w, x);
            }
            ggml_set_name(y, "tc_out");
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buf) {
                printf("TYPECOV case op=%s type=%s ne=%lld,%lld,%lld n=%lld verdict=NOTRUN reason=cannot allocate activations\n", tc_op_name(e.op),
                       tname.c_str(), (long long) e.ne[0], (long long) e.ne[1], (long long) ne2, (long long) n);
                ggml_free(ctx);
                n_notrun++;
                continue;
            }
            if (x) {
                std::vector<float> xv(ggml_nelements(x));
                for (auto & f : xv) { f = (float) ((int64_t) (rng.next() % 2001) - 1000) / 1000.0f; }
                ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
            }
            if (ids) {
                std::vector<int32_t> iv(ggml_nelements(ids));
                if (e.op == tc_op::GET_ROWS) {
                    for (auto & i : iv) { i = (int32_t) (rng.next() % (uint64_t) e.ne[1]); }
                } else {
                    for (int64_t t = 0; t < n; ++t) {            // distinct experts inside one token
                        std::vector<int32_t> pool(ne2);
                        for (int64_t k = 0; k < ne2; ++k) { pool[k] = (int32_t) k; }
                        for (int k = 0; k < n_used; ++k) {
                            const size_t j = k + rng.next() % (uint64_t) (ne2 - k);
                            std::swap(pool[k], pool[j]);
                            iv[t * n_used + k] = pool[k];
                        }
                    }
                }
                ggml_backend_tensor_set(ids, iv.data(), 0, ggml_nbytes(ids));
            }
            std::vector<std::string> lines;
            const bool supported = ggml_backend_supports_op(backend, y);
            if (supported) {
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y);
                g_cap.sink = &lines;
                const ggml_status st = ggml_backend_graph_compute(backend, gf);
                ggml_backend_synchronize(backend);
                g_cap.sink = nullptr;
                if (st != GGML_STATUS_SUCCESS) {
                    lines.push_back("TYPECOV-ERROR graph_compute failed");
                }
            }
            const tc_verdict v = tc_classify(tname, tc_op_name(e.op), n, lines, !supported, allow);
            printf("TYPECOV case op=%s type=%s ne=%lld,%lld,%lld n=%lld verdict=%s fam=%s%s%s%s%s\n", tc_op_name(e.op), tname.c_str(),
                   (long long) e.ne[0], (long long) e.ne[1], (long long) ne2, (long long) n, tc_sev_name(v.sev), v.families.empty() ? "-" : v.families.c_str(),
                   v.reason.empty() ? "" : " reason=", v.reason.c_str(), reduced.empty() ? "" : " reduced=", reduced.c_str());
            switch (v.sev) {
                case tc_sev::PASS:    n_pass++; break;
                case tc_sev::ALLOWED: n_allowed++; break;
                case tc_sev::WARN:    n_warn++; break;
                case tc_sev::FAIL:    n_fail++; fail_types[tname]++; break;
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }
    ggml_backend_free(backend);
    printf("TYPECOV summary: %d PASS, %d ALLOWED, %d WARN, %d FAIL, %d NOTRUN (N = ", n_pass, n_allowed, n_warn, n_fail, n_notrun);
    for (size_t i = 0; i < opt.ns.size(); ++i) { printf("%s%lld", i ? "," : "", (long long) opt.ns[i]); }
    printf(")\n");
    for (const auto & kv : fail_types) { printf("TYPECOV failing type %s: %d case(s)\n", kv.first.c_str(), kv.second); }
    printf("VERDICT %s\n", n_fail ? "FAIL" : (n_notrun ? "PASS-WITH-NOTRUN" : "PASS"));
    return n_fail ? 1 : 0;
}

// check: classify a captured server / bench log (weight type is read from each line; case = every line of that type)
static int tc_check_log(const char * path, const std::string & allow_file) {
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return 2;
    }
    std::vector<tc_allow> allow;
    std::string err;
    if (!allow_file.empty() && !tc_load_allow(allow_file, allow, err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    std::map<std::string, std::vector<std::string>> by_type;
    std::string line;
    while (std::getline(f, line)) {
        tc_logline p;
        if (tc_parse_line(line, p)) { by_type[p.type].push_back(line); }
        else if (line.find("PATHFAM") != std::string::npos || line.find("PATHLOG") != std::string::npos) { by_type["?"].push_back(line); }
    }
    int fails = 0;
    for (const auto & kv : by_type) {
        const tc_verdict v = tc_classify(kv.first, "*", 0, kv.second, false, allow);
        printf("TYPECOV type=%s verdict=%s fam=%s%s%s\n", kv.first.c_str(), tc_sev_name(v.sev), v.families.c_str(), v.reason.empty() ? "" : " reason=", v.reason.c_str());
        fails += v.sev == tc_sev::FAIL;
    }
    if (by_type.empty()) {
        printf("VERDICT INVALID: no PATHFAM / PATHLOG line in %s (was GGML_CUDA_PATH_LOG=2 set?)\n", path);
        return 2;
    }
    printf("VERDICT %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// selftest (CPU only)
// ---------------------------------------------------------------------------------------------------------------------

static int g_fail = 0;
#define TC_CHECK(c) do { if (!(c)) { fprintf(stderr, "selftest FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static std::string tc_tmp_path() {
    const char * d = getenv("TMPDIR");
    return std::string(d && *d ? d : ".") + "/test-typecov-synth.gguf";
}

static void tc_write_synth(const std::string & path, bool with_output) {
    ggml_init_params p = { 1u << 24, nullptr, false };
    ggml_context * c = ggml_init(p);
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "synth");
    gguf_set_val_u32(g, "synth.expert_used_count", 2);
    auto add = [&](const char * name, ggml_type t, int64_t a, int64_t b, int64_t cdim) {
        ggml_tensor * x = cdim ? ggml_new_tensor_3d(c, t, a, b, cdim) : b ? ggml_new_tensor_2d(c, t, a, b) : ggml_new_tensor_1d(c, t, a);
        ggml_set_name(x, name);
        memset(x->data, 0, ggml_nbytes(x));
        gguf_add_tensor(g, x);
    };
    add("token_embd.weight", GGML_TYPE_Q8_0, 256, 100, 0);
    add("blk.0.attn_norm.weight", GGML_TYPE_F32, 256, 0, 0);
    add("blk.0.attn_q.weight", GGML_TYPE_Q4_0, 256, 128, 0);
    add("blk.0.attn_k.weight", GGML_TYPE_Q4_0, 256, 128, 0);          // same shape: counted twice
    add("blk.0.ffn_gate_exps.weight", GGML_TYPE_Q4_0, 256, 64, 8);
    add("blk.0.ffn_down_exps.weight", GGML_TYPE_Q4_0, 64, 256, 8);
    add("blk.0.ffn_gate_inp.weight", GGML_TYPE_F32, 256, 8, 0);
    add("blk.0.ssm_conv1d.weight", GGML_TYPE_F32, 4, 256, 0);          // not a matmul
    add("blk.0.attn_q.bias", GGML_TYPE_F32, 128, 0, 0);
    if (with_output) {
        add("output.weight", GGML_TYPE_Q6_K, 256, 100, 0);
    }
    gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(c);
}

static const tc_entry * tc_find(const tc_plan & pl, tc_op op, const char * name) {
    for (const auto & e : pl.entries) {
        if (e.op == op && e.example == name) { return &e; }
    }
    return nullptr;
}

static int tc_selftest(const std::vector<std::string> & real) {
    // --- plan on a synthetic header (tied head) ---
    const std::string path = tc_tmp_path();
    tc_write_synth(path, false);
    tc_plan pl;
    std::string err;
    TC_CHECK(tc_plan_from_gguf(path.c_str(), pl, err));
    TC_CHECK(pl.n_expert_used == 2);
    const tc_entry * q = tc_find(pl, tc_op::MUL_MAT, "blk.0.attn_q.weight");
    TC_CHECK(q && q->count == 2 && q->type == GGML_TYPE_Q4_0 && q->ne[0] == 256 && q->ne[1] == 128);
    const tc_entry * eg = tc_find(pl, tc_op::MUL_MAT_ID, "blk.0.ffn_gate_exps.weight");
    TC_CHECK(eg && eg->ne[2] == 8 && !eg->per_expert_rows);
    const tc_entry * ed = tc_find(pl, tc_op::MUL_MAT_ID, "blk.0.ffn_down_exps.weight");
    TC_CHECK(ed && ed->per_expert_rows);
    TC_CHECK(tc_find(pl, tc_op::GET_ROWS, "token_embd.weight") != nullptr);
    const tc_entry * head = tc_find(pl, tc_op::MUL_MAT, "token_embd.weight");
    TC_CHECK(head && !head->note.empty());                              // tied lm head became a MUL_MAT
    TC_CHECK(tc_find(pl, tc_op::MUL_MAT, "blk.0.ffn_gate_inp.weight") != nullptr);
    TC_CHECK(tc_find(pl, tc_op::MUL_MAT, "blk.0.ssm_conv1d.weight") == nullptr);
    TC_CHECK(tc_find(pl, tc_op::MUL_MAT, "blk.0.attn_norm.weight") == nullptr);
    TC_CHECK(pl.n_skipped == 3);                                         // norm, conv1d, bias
    tc_write_synth(path, true);                                          // with output.weight: no tied head
    tc_plan pl2;
    TC_CHECK(tc_plan_from_gguf(path.c_str(), pl2, err));
    TC_CHECK(tc_find(pl2, tc_op::MUL_MAT, "token_embd.weight") == nullptr);
    TC_CHECK(tc_find(pl2, tc_op::MUL_MAT, "output.weight") != nullptr);
    remove(path.c_str());
    tc_plan pl3;
    TC_CHECK(!tc_plan_from_gguf("/nonexistent/none.gguf", pl3, err));

    // --- classifier with positive controls ---
    const std::vector<tc_allow> none;
    auto fam = [](const char * f, const char * t) { return std::string("PATHFAM fam=") + f + " op=mul_mat type=" + t + " n=1 nx=1 tensor=x ne=1,2,1"; };
    auto sink = [](const char * s, const char * t) { return std::string("PATHLOG sink=") + s + " type=" + t + " n=1 tensor=x ne=1,2"; };
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, { fam("mmvq", "q4_0") }, false, none).sev == tc_sev::PASS);
    TC_CHECK(tc_classify("ait3_u", "MUL_MAT", 1, { fam("ai4", "ait3_u"), fam("ai4-decode-fast", "ait3_u") }, false, none).sev == tc_sev::PASS);
    // positive controls: a quantized type on each slow sink must FAIL
    for (const char * s : { "cublas", "ai4-ref", "ai4-id-ref", "ait-ref", "ait-ref-exact", "ai65nl-ref", "exl3-cublas", "tq4_1s-cublas" }) {
        TC_CHECK(tc_classify("q4_0", "MUL_MAT", 512, { sink(s, "q4_0") }, false, none).sev == tc_sev::FAIL);
    }
    TC_CHECK(tc_classify("q4_0", "MUL_MAT_ID", 8, { fam("sorted-per-expert-loop", "q4_0") }, false, none).sev == tc_sev::FAIL);
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, { fam("mmvq", "q4_0"), sink("cublas", "q4_0") }, false, none).sev == tc_sev::FAIL);   // any slow line fails
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, {}, true, none).sev == tc_sev::FAIL);                                                    // CPU fallback
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, { "TYPECOV-ERROR graph_compute failed" }, false, none).sev == tc_sev::FAIL);
    TC_CHECK(tc_classify("f16", "MUL_MAT", 512, { fam("cublas", "f16") }, false, none).sev == tc_sev::WARN);                              // float weight on cuBLAS: warn
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, {}, false, none).sev == tc_sev::WARN);                                                   // nothing logged: never a silent PASS
    TC_CHECK(tc_classify("ait2_u2", "MUL_MAT", 4, { fam("ai4", "ait2_u2"), fam("ai4-mm-default", "ait2_u2") }, false, none).sev == tc_sev::WARN);
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, { "PATHFAM garbage" }, false, none).sev == tc_sev::FAIL);                                // garbled line
    // allow-list: type:family:op:Nmin-Nmax
    const std::string af = tc_tmp_path() + ".allow";
    { std::ofstream o(af); o << "# comment\nf32:cublas:*:2-511  # Inkling short prefill\nq4_0:cublas:MUL_MAT:512-512\n"; }
    std::vector<tc_allow> al;
    TC_CHECK(tc_load_allow(af, al, err) && al.size() == 2);
    remove(af.c_str());
    TC_CHECK(tc_classify("f32", "MUL_MAT", 8, { sink("cublas", "f32") }, false, al).sev == tc_sev::ALLOWED);
    TC_CHECK(tc_classify("f32", "MUL_MAT", 1, { sink("cublas", "f32") }, false, al).sev == tc_sev::WARN);                             // outside the N range
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 512, { sink("cublas", "q4_0") }, false, al).sev == tc_sev::ALLOWED);
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 8, { sink("cublas", "q4_0") }, false, al).sev == tc_sev::FAIL);
    TC_CHECK(tc_classify("q4_0", "MUL_MAT_ID", 512, { sink("cublas", "q4_0") }, false, al).sev == tc_sev::FAIL);                      // the rule names op MUL_MAT only
    tc_logline pl_;
    TC_CHECK(tc_parse_line("[I] PATHFAM fam=mmq op=mul_mat_id type=NVFP4 n=512+ nx=512 tensor=tc3 ne=2048,768,128", pl_) && pl_.type == "nvfp4" && pl_.fam);
    TC_CHECK(!tc_parse_line("something else", pl_));

    // --- real headers (optional): the plan must be non-empty and cover most bytes, nothing is loaded ---
    for (const auto & f : real) {
        tc_plan rp;
        const bool ok = tc_plan_from_gguf(f.c_str(), rp, err);
        TC_CHECK(ok);
        if (ok) {
            uint64_t covered = 0;
            for (const auto & e : rp.entries) { covered += e.bytes; }
            printf("selftest real header %s\n", f.c_str());
            tc_print_plan(rp);
            TC_CHECK(!rp.entries.empty());
            TC_CHECK(rp.total_bytes == 0 || covered > rp.total_bytes / 2);
        }
    }
    printf("test-typecov selftest: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

static void usage() {
    fprintf(stderr,
        "usage: test-typecov selftest [MODEL.gguf ...]\n"
        "       test-typecov plan MODEL.gguf\n"
        "       test-typecov run MODEL.gguf [--n 1,4,8,512] [--allow FILE] [--device I] [--types q4_0,nvfp4] [--max-weight-mb MB] [-v]\n"
        "       test-typecov check LOGFILE [--allow FILE]\n");
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        usage();
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "selftest") {
        std::vector<std::string> real;
        for (int i = 2; i < argc; ++i) { real.push_back(argv[i]); }
        return tc_selftest(real);
    }
    if (argc < 3) {
        usage();
        return 2;
    }
    if (mode == "plan") {
        tc_plan pl;
        std::string err;
        if (!tc_plan_from_gguf(argv[2], pl, err)) {
            fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
        tc_print_plan(pl);
        return 0;
    }
    tc_run_opts opt;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--n") { opt.ns = tc_parse_ns(next()); }
        else if (a == "--allow") { opt.allow_file = next(); }
        else if (a == "--device") { opt.device = atoi(next().c_str()); }
        else if (a == "--max-weight-mb") { opt.max_weight_mb = atoll(next().c_str()); }
        else if (a == "--types") { std::stringstream ss(next()); std::string t; while (std::getline(ss, t, ',')) { opt.only_types.insert(tc_lower(t)); } }
        else if (a == "-v") { opt.verbose = true; }
        else { usage(); return 2; }
    }
    if (mode == "run")   { return tc_run(argv[2], opt); }
    if (mode == "check") { return tc_check_log(argv[2], opt.allow_file); }
    usage();
    return 2;
}
