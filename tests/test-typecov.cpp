// [KLM-TYPECOV] type x op x width coverage check (test-backend-ops style).
//
//   test-typecov selftest [--allow-file F] [MODEL.gguf ...]   CPU only: plan, classifier, check-mode and verdict unit tests
//   test-typecov plan MODEL.gguf                              CPU only: each (op, type, shape) the model uses for matmul-like ops (headers only)
//   test-typecov run  MODEL.gguf [options]                    CUDA: every (type, shape) at each width as a one-node graph, one child process per
//                                                             type; the kernel family comes from GGML_CUDA_PATH_LOG=3
//   test-typecov check LOGFILE [--allow F] [--no-offload-check]   classify PATHFAM / PATHLOG lines (and the offloaded-layers line) of a real run
//
// Only tensor HEADERS are read (gguf_init_from_file with no_alloc and a no-data ggml context). No weight file is ever loaded: run mode
// allocates ONE synthetic weight of the planned shape on the GPU. Fill: random N(0,1) rows quantized with the type's own CPU quantizer
// for the standard formats (valid blocks), zeros for every other format (scale 0 / index 0 are always in range, so a codebook format cannot
// index out of bounds). Numbers are never checked; only the chosen kernel family is.
//
// Run options: --n 1,2,3,... (default 1,2,3,4,8,9,16,24,32,48,64,128,512,4096 + the preset's -ub), --allow FILE, --device I, --types a,b,
//   --preset NAME [--headless] (applies the preset's GGML_* env + the arch-default env of the model; skips tensors the preset keeps on the CPU),
//   --max-weight-mb MB (default 6144), --max-act-mb MB (default 2048), -v.
//
// Verdict per case: PASS | ALLOWED (slow family named in the allow file) | WARN | FAIL | FAIL-CRASH (the child process died) | NOTRUN.
// Whole run: FAIL (exit 1) / INVALID (exit 2: zero captured log lines, or > 20% of the cases without one, or nothing ran) / PASS[-WITH-WARN][-WITH-NOTRUN] (exit 0).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "common.h"
#include "preset.h"
#include "arch-defaults.h"
#include "path-log-format.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
extern char ** environ;
#endif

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
    std::string arch;
};

static bool contains(const std::string & s, const char * sub) { return s.find(sub) != std::string::npos; }

static bool ends_with(const std::string & s, const char * suf) {
    const size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

static std::string tc_lower(std::string s) {
    for (auto & c : s) { c = (char) tolower((unsigned char) c); }
    return s;
}

static std::string tc_upper(std::string s) {
    for (auto & c : s) { c = (char) toupper((unsigned char) c); }
    return s;
}

// Decide from the tensor NAME + shape which op uses the tensor. Returns false if the tensor is not a matmul-like weight.
static bool tc_classify_tensor(const std::string & name, int n_dims, const int64_t * ne, tc_op & op) {
    if (n_dims < 2 || ne[0] <= 1) {
        return false;                                  // vectors, scalars
    }
    if (!ends_with(name, ".weight")) {
        return false;                                  // .bias, .scale, a_log, ... are not matmul weights
    }
    // rel_b (Inkling rel-bias) and patch_embd (a 4D conv of the vision tower) are not weight matmuls of this check
    static const char * const skip[] = { "norm", "conv1d", "rope_freqs", "ssm_a", "rel_b", "position_embd", "pos_embd", "patch_embd" };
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
        plan.arch = gguf_get_val_str(g, ka);
        const int64_t k = gguf_find_key(g, (plan.arch + ".expert_used_count").c_str());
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
    printf("TYPECOV plan: arch=%s %d tensors, %d skipped (norm/1D/bias/conv/rel_b/patch_embd), %zu distinct (op,type,shape), expert_used_count=%d, %.3f GB\n",
           plan.arch.c_str(), plan.n_tensors, plan.n_skipped, plan.entries.size(), plan.n_expert_used, plan.total_bytes / 1e9);
    std::map<std::string, uint64_t> by_type;
    for (size_t i = 0; i < plan.entries.size(); ++i) {
        const auto & e = plan.entries[i];
        by_type[ggml_type_name(e.type)] += e.bytes;
        printf("PLAN #%zu op=%s type=%s ne=%lld,%lld,%lld count=%d bytes=%.1fMB name=%s%s%s\n", i, tc_op_name(e.op), ggml_type_name(e.type),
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

// one log line = one routing fact: family, weight type, op and the width range it covers
struct tc_item {
    bool        sink = false;   // PATHLOG (a slow-path sink) vs PATHFAM
    std::string name;           // family or sink
    std::string type;           // lowercase
    std::string op;             // MUL_MAT | MUL_MAT_ID | GET_ROWS
    std::string tensor;
    int64_t     nlo = 0, nhi = INT64_MAX;
};

static bool tc_parse_bucket(const std::string & b, int64_t & lo, int64_t & hi) {
    if (b == "1")      { lo = 1;   hi = 1; return true; }
    if (b == "2-8")    { lo = 2;   hi = 8; return true; }
    if (b == "9-32")   { lo = 9;   hi = 32; return true; }
    if (b == "33-511") { lo = 33;  hi = 511; return true; }
    if (b == "33-63")  { lo = 33;  hi = 63; return true; }
    if (b == "64-511") { lo = 64;  hi = 511; return true; }
    if (b == "512+")   { lo = 512; hi = INT64_MAX; return true; }
    return false;
}

// exact: take a PATHFAM line's nx as the width (run mode, level 3: one line per width). Otherwise the line stands for its whole bucket
// (check mode on a level-2 server log, where nx is only the first width seen in the bucket).
static bool tc_parse_line(const std::string & line, tc_item & out, bool exact = true) {
    size_t p = line.find("PATHFAM ");
    out.sink = false;
    if (p == std::string::npos) {
        p = line.find("PATHLOG ");
        if (p == std::string::npos) {
            return false;
        }
        out.sink = true;
    }
    std::istringstream ss(line.substr(p + 8));
    std::string tok, bucket;
    int64_t nx = -1;
    bool have_name = false, have_type = false;
    while (ss >> tok) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) { continue; }
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if ((k == "fam" && !out.sink) || (k == "sink" && out.sink)) { out.name = v; have_name = !v.empty(); }
        else if (k == "type") { out.type = tc_lower(v); have_type = !v.empty(); }
        else if (k == "op") { out.op = tc_upper(v); }
        else if (k == "n") { bucket = v; }
        else if (k == "tensor") { out.tensor = v; }
        else if (k == "nx") { nx = atoll(v.c_str()); }
    }
    if (!have_name || !have_type) {
        return false;
    }
    if (!out.sink && nx >= 0 && exact) {
        out.nlo = out.nhi = nx;                        // exact width
    } else if (!tc_parse_bucket(bucket, out.nlo, out.nhi)) {
        return false;
    }
    if (out.sink) {
        out.op = out.name == "ai4-id-ref" ? "MUL_MAT_ID" : "MUL_MAT";   // PATHLOG carries no op: every sink but this one is a mul_mat
    }
    return !out.op.empty();
}

static bool tc_is_float_type(const std::string & t) { return t == "f32" || t == "f16" || t == "bf16"; }

// families that are a reference / dequant + cuBLAS / sorted-per-expert generic path
static bool tc_is_slow_family(const std::string & f) {
    static const std::set<std::string> slow = { "cublas", "sorted-per-expert-loop", "ait-f16slab" };
    return slow.count(f) != 0 || ends_with(f, "-ref") || ends_with(f, "-ref-exact") || ends_with(f, "-cublas");
}

struct tc_allow {
    std::string type, fam, op;   // "*" = any (op stored upper case)
    int64_t nmin = 0, nmax = INT64_MAX;
    std::string tensor;          // regex searched in the tensor name ("" = any)
    std::string why;
};

// type:family[:op[:range[:tensor-regex]]]  # reason   (reason required; fam '*' only for a float type; 512- or 512+ = open end)
static bool tc_load_allow(const std::string & path, std::vector<tc_allow> & out, std::string & err) {
    std::ifstream f(path);
    if (!f) {
        err = "cannot open allow file " + path;
        return false;
    }
    std::string line;
    int ln = 0;
    while (std::getline(f, line)) {
        ++ln;
        std::string why;
        const size_t h = line.find('#');
        if (h != std::string::npos) { why = line.substr(h + 1); line = line.substr(0, h); }
        std::istringstream ss(line);
        std::string spec;
        if (!(ss >> spec)) { continue; }
        const std::string where = path + ":" + std::to_string(ln) + ": ";
        std::vector<std::string> parts;
        std::stringstream ps(spec);
        std::string p;
        while (std::getline(ps, p, ':')) { parts.push_back(p); }
        if (parts.size() > 5) { err = where + "too many ':' fields"; return false; }
        if (parts.size() < 2 || parts[0].empty() || parts[1].empty()) { err = where + "bad allow line (need type:family)"; return false; }
        tc_allow a;
        a.type = tc_lower(parts[0]);
        a.fam = parts[1];
        a.op = parts.size() > 2 && !parts[2].empty() ? tc_upper(parts[2]) : "*";
        if (parts.size() > 3) {
            std::string r = parts[3];
            const size_t d = r.find('-');
            if (d == std::string::npos) {
                if (!r.empty() && r.back() == '+') { a.nmin = atoll(r.c_str()); a.nmax = INT64_MAX; }
                else { err = where + "bad N range (use A-B, A- or A+)"; return false; }
            } else {
                a.nmin = atoll(r.substr(0, d).c_str());
                const std::string hi = r.substr(d + 1);
                a.nmax = hi.empty() ? INT64_MAX : atoll(hi.c_str());
            }
            if (a.nmin > a.nmax) { err = where + "N range has min > max"; return false; }
        }
        if (parts.size() > 4) {
            a.tensor = parts[4];
            try { std::regex test(a.tensor); } catch (const std::regex_error &) { err = where + "bad tensor regex"; return false; }
        }
        size_t b = why.find_first_not_of(" \t");
        if (b == std::string::npos) { err = where + "an allow entry needs a reason after '#'"; return false; }
        a.why = why.substr(b);
        if (a.fam == "*" && !tc_is_float_type(a.type)) {
            err = where + "family '*' is only allowed for a float type (it would silence every slow path)";
            return false;
        }
        out.push_back(a);
    }
    return true;
}

static bool tc_allowed(const std::vector<tc_allow> & al, const std::string & type, const std::string & fam, const std::string & op,
                       int64_t nlo, int64_t nhi, const std::string & tensor = std::string()) {
    for (const auto & a : al) {
        if ((a.type == "*" || a.type == type) && (a.fam == "*" || a.fam == fam) && (a.op == "*" || a.op == op) &&
                nlo >= a.nmin && nhi <= a.nmax && (a.tensor.empty() || std::regex_search(tensor, std::regex(a.tensor)))) {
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
    int         n_lines = 0; // parsed lines that belong to this weight type
};

// the routing facts of ONE case (or of one weight type in check mode). cpu_fallback: the CUDA backend refused the op.
// A raw line starting with "TYPECOV-ERROR" (the run itself failed) is a FAIL; an unparsable PATH line is a FAIL.
static tc_verdict tc_classify(const std::string & type_in, const char * op, int64_t n, const std::vector<std::string> & lines, bool cpu_fallback,
                              const std::vector<tc_allow> & allow, bool exact_n = true) {
    tc_verdict v;
    const std::string type = tc_lower(type_in);
    auto raise = [&](tc_sev s, const std::string & why) {
        if (s > v.sev) { v.sev = s; }
        v.reason += why + "; ";
    };
    std::vector<tc_item> items;
    for (const auto & l : lines) {
        tc_item it;
        if (l.rfind("TYPECOV-ERROR", 0) == 0) {
            raise(tc_sev::FAIL, l);
        } else if (tc_parse_line(l, it, exact_n)) {
            if (it.type == type || type.empty() || type == "*") { items.push_back(it); }
        } else if (l.find("PATHFAM") != std::string::npos || l.find("PATHLOG") != std::string::npos) {
            raise(tc_sev::FAIL, "unparsable log line");   // a dropped / garbled line must never read as PASS
        }
    }
    v.n_lines = (int) items.size();
    std::set<std::string> fams;
    for (const auto & it : items) { fams.insert(it.name); }
    for (const auto & f : fams) {
        v.families += (v.families.empty() ? "" : ",") + f;
    }
    if (cpu_fallback) {
        if (tc_allowed(allow, type, "cpu", op, n, n)) { raise(tc_sev::ALLOWED, "CPU fallback allow-listed"); }
        else                                          { raise(tc_sev::FAIL, "CUDA backend does not support this op: CPU fallback"); }
        return v;
    }
    bool leaf = false;
    std::set<std::string> done;
    for (const auto & it : items) {
        const std::string key = it.name + "|" + it.op + "|" + std::to_string(it.nlo) + "|" + std::to_string(it.nhi);
        if (!done.insert(key).second) { continue; }
        const std::string & f = it.name;
        auto allowed = [&]() { return tc_allowed(allow, it.type, f, it.op, it.nlo, it.nhi, it.tensor); };
        if (tc_is_slow_family(f)) {
            // f16 / bf16 weights on cuBLAS from 33 columns up ARE the dense tensor-core GEMM (no dequant): not a slow path
            if ((it.type == "f16" || it.type == "bf16") && f == "cublas" && it.nlo >= 33) { leaf = true; continue; }
            if (allowed())                        { raise(tc_sev::ALLOWED, "slow family '" + f + "' allow-listed"); }
            else if (tc_is_float_type(it.type))   { raise(tc_sev::WARN, "float weight on slow family '" + f + "' (n " + std::to_string(it.nlo) + ")"); }
            else                                  { raise(tc_sev::FAIL, "quantized type on slow family '" + f + "' (n " + std::to_string(it.nlo) + ")"); }
        } else if (ends_with(f, ":entry")) {
            // dispatcher entry point: says nothing about the kernel actually taken
        } else if (f == "aif-mmv" || f == "aif-mmvx") {
            // the AIF decode kernel is the tuned path at decode / verify widths; for a prompt it is a generic kernel
            if (it.nlo >= 64)       { if (allowed()) { raise(tc_sev::ALLOWED, "prompt on decode mmv allow-listed"); } else { raise(tc_sev::FAIL, "prompt (n " + std::to_string(it.nlo) + ") on the AIF decode mmv: mmq declined"); } }
            else if (it.nlo >= 33)  { if (allowed()) { raise(tc_sev::ALLOWED, "33..63 on decode mmv allow-listed"); } else { raise(tc_sev::WARN, "n " + std::to_string(it.nlo) + " on the AIF decode mmv (below the mmq minimum of 64)"); } }
            else                    { leaf = true; }
        } else if (ends_with(f, "-default") || ends_with(f, "-fallback")) {
            if (allowed()) { raise(tc_sev::ALLOWED, "generic family '" + f + "' allow-listed"); }
            else           { raise(tc_sev::WARN, "generic untuned family '" + f + "' (n " + std::to_string(it.nlo) + ")"); }
        } else {
            leaf = true;
        }
        if (!ends_with(f, ":entry")) { leaf = true; }   // anything but a dispatcher entry line names the route taken (the verdict above says how good it is)
    }
    if (items.empty()) {
        raise(tc_sev::WARN, "no PATHFAM/PATHLOG line for this type (route not instrumented, or a libggml-cuda without GGML_CUDA_PATH_LOG=3)");
    } else if (!leaf && v.sev < tc_sev::WARN) {
        raise(tc_sev::WARN, "only dispatcher entry lines (no leaf kernel family logged)");
    }
    return v;
}

// whole-run verdict from the case counters (pure, selftested)
struct tc_counts {
    int pass = 0, allowed = 0, warn = 0, fail = 0, crash = 0, hang = 0, notrun = 0, skipped = 0, approx = 0;
    int cases_run = 0;     // cases that actually executed (PASS/ALLOWED/WARN/FAIL)
    int noline = 0;        // executed cases with zero lines for their type
    long long lines = 0;   // captured PATHFAM/PATHLOG lines over the whole run
};

static std::string tc_overall(const tc_counts & c, int & rc) {
    if (c.cases_run + c.fail + c.crash + c.hang == 0) { rc = 2; return "INVALID (no case ran)"; }
    if (c.lines == 0 && c.crash + c.hang == 0) { rc = 2; return "INVALID (zero PATHFAM/PATHLOG lines captured: the library has no path log, the env did not reach it, or the log callback was not wired)"; }
    if (c.noline * 5 > c.cases_run)          { rc = 2; return "INVALID (" + std::to_string(c.noline) + " of " + std::to_string(c.cases_run) + " cases captured no line for their type)"; }
    if (c.fail > 0 || c.crash > 0 || c.hang > 0) { rc = 1; return "FAIL"; }
    rc = 0;
    std::string s = "PASS";
    if (c.warn > 0)   { s += "-WITH-WARN"; }
    if (c.notrun > 0) { s += "-WITH-NOTRUN"; }
    if (c.approx > 0) { s += "-ROUTE-APPROX"; }
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------
// fill: valid blocks where a CPU quantizer exists for a standard format, zeros elsewhere
// ---------------------------------------------------------------------------------------------------------------------

struct tc_rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    float unit() { return (float) ((next() >> 11) * (1.0 / 9007199254740992.0)); }
    float normal() { const float u1 = std::max(unit(), 1e-7f), u2 = unit(); return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2); }
};

static bool tc_standard_format(ggml_type t) {
    static const std::set<std::string> ok = { "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "iq4_nl", "iq4_xs",
                                              "iq3_s", "iq3_xxs", "iq2_s", "iq2_xs", "iq2_xxs", "iq1_s", "iq1_m", "nvfp4", "mxfp4" };
    return ok.count(tc_lower(ggml_type_name(t))) != 0;
}

// one tile of 32 rows of the weight, row-aligned; kind = "float" | "quantized" | "zero"
static std::vector<uint8_t> tc_make_tile(ggml_type t, int64_t K, tc_rng & rng, std::string & kind) {
    const int64_t R = 32;
    const size_t row_bytes = ggml_row_size(t, K);
    std::vector<uint8_t> tile(row_bytes * R, 0);
    std::vector<float> src((size_t) (K * R));
    for (auto & f : src) { f = rng.normal(); }
    if (t == GGML_TYPE_F32) {
        memcpy(tile.data(), src.data(), tile.size());
        kind = "float";
    } else if (t == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src.data(), (ggml_fp16_t *) tile.data(), K * R);
        kind = "float";
    } else if (t == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(src.data(), (ggml_bf16_t *) tile.data(), K * R);
        kind = "float";
    } else if (tc_standard_format(t) && ggml_get_type_traits(t)->from_float_ref != nullptr && K % ggml_blck_size(t) == 0) {
        std::vector<float> ones;
        const float * im = nullptr;
        if (ggml_quantize_requires_imatrix(t)) { ones.assign((size_t) K, 1.0f); im = ones.data(); }
        const size_t got = ggml_quantize_chunk(t, src.data(), tile.data(), 0, R, K, im);
        if (got == tile.size()) {
            kind = "quantized";
        } else {
            std::fill(tile.begin(), tile.end(), 0);
            kind = "zero";
        }
    } else {
        kind = "zero";
    }
    return tile;
}

// ---------------------------------------------------------------------------------------------------------------------
// CUDA run mode (one child process per weight type)
// ---------------------------------------------------------------------------------------------------------------------

struct tc_capture {
    std::vector<std::string> * sink = nullptr;
    long long                  lines = 0;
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
        g_cap.lines++;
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
    // the widths where routing changes: 1, 2..3 (mmq-few / kqrows), 4..8 (decode / verify), 9..32 (q8p-wide, q8tc, mu-groups, ai23 tiles, aif narrow),
    // 33..63 (aif mmv), 64+ (aif mmq minimum), 128, 512 (prompt), 4096 (dense tensor cores, the dynamic-ub ceiling)
    std::vector<int64_t> ns = { 1, 2, 3, 4, 8, 9, 16, 24, 32, 48, 64, 128, 512, 1024, 4096 };
    bool ns_given = false;
    int64_t max_weight_mb = 6144;       // GPU memory only (the host fill buffer is 8 MB); MoE experts are reduced above this (route-approx)
    int64_t max_act_mb = 2048;          // activations + dst; a wider-than-fits MUL_MAT is run on the first M' rows of the weight (m_cut)
    int device = 0;
    int timeout_s = 120;                // per child (one weight type); 0 = none. POSIX only (the `timeout` tool)
    std::string allow_file;
    std::set<std::string> only_types;   // empty = all
    std::string preset;
    bool headless = false;
    bool verbose = false;
    std::vector<int> entries;           // child: entry indices to run
};

static std::string tc_shell_quote(const std::string & s) {
#ifdef _WIN32
    return "\"" + s + "\"";
#else
    std::string r = "'";
    for (char c : s) { if (c == '\'') { r += "'\\''"; } else { r += c; } }
    return r + "'";
#endif
}

// child: run the given plan entries on the GPU, one line per case, "TYPECOV-BEGIN i" before each entry so the parent can name a crash
static int tc_run_child(const char * model, const tc_run_opts & opt) {
    tc_plan plan;
    std::string err;
    if (!tc_plan_from_gguf(model, plan, err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    std::vector<tc_allow> allow;
    if (!opt.allow_file.empty() && !tc_load_allow(opt.allow_file, allow, err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    tc_setenv("GGML_CUDA_PATH_LOG", "3");   // exact (n, shape, tensor name) dedupe, read once by libggml-cuda at its first call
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
    tc_rng rng;
    int n_fail = 0, n_cases = 0, n_noline = 0, n_approx = 0;
    for (int ei : opt.entries) {
        if (ei < 0 || ei >= (int) plan.entries.size()) { continue; }
        const tc_entry & e = plan.entries[ei];
        const std::string tname = ggml_type_name(e.type);
        printf("TYPECOV-BEGIN %d\n", ei);
        fflush(stdout);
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
        if (row_bytes * e.ne[1] * ne2 > cap) {
            printf("TYPECOV case op=%s type=%s ne=%lld,%lld,%lld n=* verdict=NOTRUN reason=weight %.0f MB over --max-weight-mb\n", tc_op_name(e.op),
                   tname.c_str(), (long long) e.ne[0], (long long) e.ne[1], (long long) ne2, row_bytes * e.ne[1] * ne2 / 1048576.0);
            fflush(stdout);
            continue;
        }
        // one weight per entry, reused for every N (its own context + buffer), named and flagged like a model weight
        ggml_init_params wp = { ggml_tensor_overhead() * 4, nullptr, true };
        ggml_context * wctx = ggml_init(wp);
        ggml_tensor * w = e.op == tc_op::MUL_MAT_ID ? ggml_new_tensor_3d(wctx, e.type, e.ne[0], e.ne[1], ne2)
                        : e.op == tc_op::GET_ROWS   ? ggml_new_tensor_2d(wctx, e.type, e.ne[0], e.ne[1])
                        : e.ne[2] > 1               ? ggml_new_tensor_3d(wctx, e.type, e.ne[0], e.ne[1], e.ne[2])
                                                    : ggml_new_tensor_2d(wctx, e.type, e.ne[0], e.ne[1]);
        ggml_set_name(w, e.example.c_str());
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
        if (!wbuf) {
            printf("TYPECOV case op=%s type=%s ne=%lld,%lld,%lld n=* verdict=NOTRUN reason=cannot allocate %.0f MB on the GPU\n", tc_op_name(e.op),
                   tname.c_str(), (long long) e.ne[0], (long long) e.ne[1], (long long) ne2, ggml_nbytes(w) / 1048576.0);
            fflush(stdout);
            ggml_free(wctx);
            continue;
        }
        ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::string fill_kind;
        const std::vector<uint8_t> tile = tc_make_tile(e.type, e.ne[0], rng, fill_kind);
        const size_t nbytes = ggml_nbytes(w);
        // TQ4_1S converts to Q8_0 at load only for a whole-tensor set: do that one in a single call (host buffer <= 1 GiB)
        const bool whole = e.type == GGML_TYPE_TQ4_1S && nbytes <= ((size_t) 1 << 30);
        std::vector<uint8_t> fillbuf(whole ? nbytes : std::max(tile.size(), ((size_t) 8 << 20) / tile.size() * tile.size()));
        for (size_t off = 0; off < fillbuf.size(); off += tile.size()) {
            memcpy(fillbuf.data() + off, tile.data(), std::min(tile.size(), fillbuf.size() - off));
        }
        for (size_t off = 0; off < nbytes; off += fillbuf.size()) {
            ggml_backend_tensor_set(w, fillbuf.data(), off, std::min(fillbuf.size(), nbytes - off));
        }

        for (int64_t n : opt.ns) {
            // activations + dst must fit --max-act-mb: a MUL_MAT whose dst would not fit runs on the first M' rows of the weight
            int64_t m_use = e.ne[1];
            std::string cut;
            const int64_t act_cap = opt.max_act_mb << 20;
            if (e.op == tc_op::MUL_MAT && e.ne[2] == 1 && m_use * n * 4 > act_cap) {
                m_use = std::max<int64_t>(256, act_cap / (n * 4) / 256 * 256);
                if (m_use >= e.ne[1]) { m_use = e.ne[1]; } else { cut = "m_cut=" + std::to_string(e.ne[1]) + "->" + std::to_string(m_use); }
            }
            const int64_t n_used0 = std::min<int64_t>(std::max(1, plan.n_expert_used), ne2);
            const int64_t dst_bytes = e.op == tc_op::MUL_MAT_ID ? e.ne[1] * n_used0 * n * 4 : e.op == tc_op::GET_ROWS ? e.ne[0] * n * 4 : m_use * n * 4;
            const int64_t x_bytes = e.ne[0] * n * 4 * (e.op == tc_op::MUL_MAT_ID && e.per_expert_rows ? n_used0 : 1);
            if (dst_bytes + x_bytes > act_cap + (act_cap >> 1)) {
                printf("TYPECOV case op=%s type=%s ne=%lld,%lld,%lld n=%lld verdict=NOTRUN reason=activations %.0f MB over --max-act-mb\n", tc_op_name(e.op),
                       tname.c_str(), (long long) e.ne[0], (long long) e.ne[1], (long long) ne2, (long long) n, (dst_bytes + x_bytes) / 1048576.0);
                fflush(stdout);
                continue;
            }
            ggml_init_params cp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() + (1u << 16), nullptr, true };
            ggml_context * ctx = ggml_init(cp);
            ggml_tensor * x = nullptr; ggml_tensor * ids = nullptr; ggml_tensor * y = nullptr;
            const int n_used = (int) n_used0;
            if (e.op == tc_op::GET_ROWS) {
                ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
                y = ggml_get_rows(ctx, w, ids);
            } else if (e.op == tc_op::MUL_MAT_ID) {
                x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, e.ne[0], e.per_expert_rows ? n_used : 1, n);
                ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n);
                y = ggml_mul_mat_id(ctx, w, x, ids);
            } else {
                ggml_tensor * wv = w;
                if (!cut.empty()) { wv = ggml_view_2d(ctx, w, e.ne[0], m_use, w->nb[1], 0); ggml_set_name(wv, e.example.c_str()); }
                x = e.ne[2] > 1 ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, e.ne[0], n, e.ne[2]) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, e.ne[0], n);
                y = ggml_mul_mat(ctx, wv, x);
            }
            ggml_set_name(y, "tc_out");
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buf) {
                printf("TYPECOV case op=%s type=%s ne=%lld,%lld,%lld n=%lld verdict=NOTRUN reason=cannot allocate activations\n", tc_op_name(e.op),
                       tname.c_str(), (long long) e.ne[0], (long long) e.ne[1], (long long) ne2, (long long) n);
                fflush(stdout);
                ggml_free(ctx);
                continue;
            }
            if (x) {
                std::vector<float> xv(ggml_nelements(x));
                for (auto & f : xv) { f = rng.normal() * 0.5f; }
                ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
            }
            if (ids) {
                std::vector<int32_t> iv(ggml_nelements(ids));
                if (e.op == tc_op::GET_ROWS) {
                    for (auto & i : iv) { i = (int32_t) (rng.next() % (uint64_t) e.ne[1]); }
                } else {
                    std::vector<int32_t> pool(ne2);
                    for (int64_t t = 0; t < n; ++t) {            // distinct experts inside one token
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
            tc_verdict v = tc_classify(tname, tc_op_name(e.op), n, lines, !supported, allow);
            if (supported && v.n_lines == 0) { n_noline++; }
            if (!reduced.empty()) { n_approx++; }
            n_cases++;
            if (v.sev == tc_sev::FAIL) { n_fail++; }
            printf("TYPECOV case op=%s type=%s ne=%lld,%lld,%lld n=%lld fill=%s verdict=%s fam=%s%s%s%s%s%s%s\n", tc_op_name(e.op), tname.c_str(),
                   (long long) e.ne[0], (long long) e.ne[1], (long long) ne2, (long long) n, fill_kind.c_str(), tc_sev_name(v.sev),
                   v.families.empty() ? "-" : v.families.c_str(), v.reason.empty() ? "" : " reason=", v.reason.c_str(),
                   reduced.empty() ? "" : " route-approx=", reduced.c_str(), cut.empty() ? "" : " ", cut.c_str());
            fflush(stdout);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }
    ggml_backend_free(backend);
    printf("TYPECOV-CHILD lines=%lld cases=%d noline=%d approx=%d fail=%d\n", g_cap.lines, n_cases, n_noline, n_approx, n_fail);
    fflush(stdout);
    return n_fail ? 1 : 0;
}

static std::string tc_self_exe(const char * argv0) {
#ifdef __linux__
    std::error_code ec;
    const auto p = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) { return p.string(); }
#endif
    return argv0;
}

static bool tc_token(const std::string & line, const char * key, std::string & out) {
    const std::string k = std::string(" ") + key + "=";
    const size_t p = line.find(k);
    if (p == std::string::npos) { return false; }
    const size_t b = p + k.size();
    const size_t e = line.find(' ', b);
    out = line.substr(b, e == std::string::npos ? std::string::npos : e - b);
    return true;
}

// preset env: only GGML_* values reach the CUDA library; "env set by the shell wins" like the real launcher
static void tc_apply_preset(const tc_run_opts & opt, const char * model, std::vector<std::pair<std::string, std::string>> & applied,
                            std::vector<std::regex> & cpu_patterns, bool & cpu_moe, std::vector<int64_t> & extra_ns) {
    if (!opt.preset.empty()) {
        const common_card_preset & card = common_card_preset_get(opt.preset, opt.headless);
        for (const auto & kv : card.env) {
            if (kv.first.compare(0, 5, "GGML_") == 0 && !getenv(kv.first.c_str())) {
                tc_setenv(kv.first.c_str(), kv.second.c_str());
                applied.push_back(kv);
            }
        }
        for (const auto & kv : card.options) {
            if (kv.first == "--override-tensor" || kv.first == "-ot") {
                std::stringstream ss(kv.second);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    const size_t eq = item.rfind('=');
                    if (eq != std::string::npos && tc_lower(item.substr(eq + 1)) == "cpu") {
                        cpu_patterns.emplace_back(item.substr(0, eq));
                    }
                }
            } else if (kv.first == "--cpu-moe" || kv.first == "-cmoe") {
                cpu_moe = true;
            } else if (kv.first == "--ubatch-size" || kv.first == "-ub") {
                extra_ns.push_back(atoll(kv.second.c_str()));
            }
        }
        if (card.ub_cap > 0) { extra_ns.push_back(card.ub_cap); }
    }
    // the per-arch default env of the model (the arch table sets values the shell did not)
    common_params params;
    params.model.path = model;
    common_arch_defaults_apply(params);
}

static int tc_run_parent(const char * argv0, const char * model, const tc_run_opts & opt) {
    tc_plan plan;
    std::string err;
    if (!tc_plan_from_gguf(model, plan, err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    if (!opt.allow_file.empty()) {   // a bad allow file is the user's error, not a missing GPU: say so before any child starts
        std::vector<tc_allow> probe;
        if (!tc_load_allow(opt.allow_file, probe, err)) {
            fprintf(stderr, "TYPECOV: bad allow file: %s\n", err.c_str());
            printf("VERDICT INVALID (bad allow file)\n");
            return 2;
        }
    }
    tc_print_plan(plan);
    std::vector<std::pair<std::string, std::string>> applied;
    std::vector<std::regex> cpu_patterns;
    bool cpu_moe = false;
    std::vector<int64_t> extra_ns;
    try {
        tc_apply_preset(opt, model, applied, cpu_patterns, cpu_moe, extra_ns);
    } catch (const std::exception & ex) {
        fprintf(stderr, "TYPECOV: %s\n", ex.what());
        return 2;
    }
    tc_run_opts o = opt;
    for (int64_t n : extra_ns) {
        if (n > 0 && std::find(o.ns.begin(), o.ns.end(), n) == o.ns.end()) { o.ns.push_back(n); }
    }
    std::sort(o.ns.begin(), o.ns.end());
    printf("TYPECOV config: preset=%s arch=%s device=%d widths=", opt.preset.empty() ? "-" : opt.preset.c_str(), plan.arch.c_str(), opt.device);
    for (size_t i = 0; i < o.ns.size(); ++i) { printf("%s%lld", i ? "," : "", (long long) o.ns[i]); }
    printf("\n");
    for (const auto & kv : applied) { printf("TYPECOV env %s=%s (from preset %s)\n", kv.first.c_str(), kv.second.c_str(), opt.preset.c_str()); }
#ifndef _WIN32
    for (char ** e = environ; e && *e; ++e) {
        if (strncmp(*e, "GGML_CUDA_", 10) == 0 || strncmp(*e, "GGML_MOE_", 9) == 0) { printf("TYPECOV env-effective %s\n", *e); }
    }
#endif
    tc_counts c;
    std::set<std::string> fail_types;
    // entries to run, grouped by type (one child per type: an abort loses one entry, not the run)
    std::map<std::string, std::vector<int>> groups;
    std::vector<std::string> order;
    for (size_t i = 0; i < plan.entries.size(); ++i) {
        const tc_entry & e = plan.entries[i];
        const std::string tname = ggml_type_name(e.type);
        if (!opt.only_types.empty() && !opt.only_types.count(tc_lower(tname))) { continue; }
        bool on_cpu = e.op == tc_op::MUL_MAT_ID && cpu_moe;
        for (const auto & re : cpu_patterns) { if (std::regex_search(e.example, re)) { on_cpu = true; } }
        if (on_cpu) {
            printf("TYPECOV case op=%s type=%s ne=%lld,%lld,%lld n=* verdict=SKIPPED reason=kept on the CPU by preset %s (design); not checked here\n",
                   tc_op_name(e.op), tname.c_str(), (long long) e.ne[0], (long long) e.ne[1], (long long) e.ne[2], opt.preset.c_str());
            c.skipped++;
            continue;
        }
        if (!groups.count(tname)) { order.push_back(tname); }
        groups[tname].push_back((int) i);
    }
    const std::string exe = tc_self_exe(argv0);
    bool cannot_run = false;
#ifndef _WIN32
    const bool have_timeout = system("command -v timeout >/dev/null 2>&1") == 0;
    if (!have_timeout && opt.timeout_s > 0) { printf("TYPECOV note: no `timeout` tool on PATH: a hung child cannot be stopped\n"); }
#else
    const bool have_timeout = false;
    if (opt.timeout_s > 0) { printf("TYPECOV note: --timeout is not enforced on Windows (a hung child hangs the run)\n"); }
#endif
    for (const std::string & tname : order) {
        std::vector<int> todo = groups[tname];
        while (!todo.empty() && !cannot_run) {
            std::string cmd = tc_shell_quote(exe) + " run-child " + tc_shell_quote(model) + " --entries ";
            for (size_t i = 0; i < todo.size(); ++i) { cmd += (i ? "," : "") + std::to_string(todo[i]); }
            cmd += " --n ";
            for (size_t i = 0; i < o.ns.size(); ++i) { cmd += (i ? "," : "") + std::to_string(o.ns[i]); }
            cmd += " --device " + std::to_string(o.device) + " --max-weight-mb " + std::to_string(o.max_weight_mb) + " --max-act-mb " + std::to_string(o.max_act_mb);
            if (!o.allow_file.empty()) { cmd += " --allow " + tc_shell_quote(o.allow_file); }
            if (o.verbose) { cmd += " -v"; }
#ifdef _WIN32
            cmd = "\"" + cmd + "\"";      // cmd.exe /c strips the first and last quote of a line with more than two
#else
            if (have_timeout && o.timeout_s > 0) { cmd = "timeout -k 10 " + std::to_string(o.timeout_s) + " " + cmd; }
#endif
            fflush(stdout);
            FILE * pipe =
#ifdef _WIN32
                _popen(cmd.c_str(), "r");
#else
                popen(cmd.c_str(), "r");
#endif
            if (!pipe) { fprintf(stderr, "TYPECOV: cannot start a child process\n"); return 2; }
            int last_begun = -1, last_done = -1, cases_seen = 0;
            char buf[8192];
            while (fgets(buf, sizeof(buf), pipe)) {
                std::string line = buf;
                while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) { line.pop_back(); }
                if (line.rfind("TYPECOV-BEGIN ", 0) == 0) {
                    if (last_begun >= 0) { last_done = last_begun; }
                    last_begun = atoi(line.c_str() + 14);
                    continue;
                }
                if (line.rfind("TYPECOV-CHILD ", 0) == 0) {
                    std::string v;
                    if (tc_token(line, "lines", v)) { c.lines += atoll(v.c_str()); }
                    if (tc_token(line, "noline", v)) { c.noline += atoi(v.c_str()); }
                    if (tc_token(line, "approx", v)) { c.approx += atoi(v.c_str()); }
                    continue;
                }
                puts(line.c_str());
                std::string v;
                if (line.rfind("TYPECOV case ", 0) == 0 && tc_token(line, "verdict", v)) {
                    ++cases_seen;
                    if (v == "PASS") { c.pass++; c.cases_run++; }
                    else if (v == "ALLOWED") { c.allowed++; c.cases_run++; }
                    else if (v == "WARN") { c.warn++; c.cases_run++; }
                    else if (v == "FAIL") { c.fail++; c.cases_run++; fail_types.insert(tname); }
                    else if (v == "NOTRUN") { c.notrun++; }
                }
            }
#ifdef _WIN32
            const int st = _pclose(pipe);
            const bool crashed = st != 0 && st != 1 && st != 2;
            const int code = st;
            const bool hung = false;
#else
            const int st = pclose(pipe);
            const bool signaled = st != -1 && WIFSIGNALED(st);
            const int code = st != -1 && WIFEXITED(st) ? WEXITSTATUS(st) : -1;
            const bool crashed = signaled || code < 0 || code > 2;
            // `timeout` exits 124 when it stopped the child (137 when the TERM was ignored and it had to KILL)
            const bool hung = have_timeout && o.timeout_s > 0 && (code == 124 || code == 137);
#endif
            if (code == 2 && cases_seen == 0 && !crashed) { cannot_run = true; break; }
            if (!crashed) { break; }
            // the entry that was running (the last BEGIN) died: report it, then restart the child on the entries after it
            (void) last_done;
            const int dead = last_begun;
            if (dead < 0) { printf("TYPECOV case type=%s verdict=%s reason=child died before its first entry (exit %d)\n", tname.c_str(), hung ? "FAIL-HANG" : "FAIL-CRASH", code); (hung ? c.hang : c.crash)++; break; }
            const tc_entry & e = plan.entries[dead];
            if (hung) {
                printf("TYPECOV case op=%s type=%s ne=%lld,%lld,%lld n=* verdict=FAIL-HANG reason=no result within --timeout %d s (killed; exit %d) while running this entry\n",
                       tc_op_name(e.op), tname.c_str(), (long long) e.ne[0], (long long) e.ne[1], (long long) e.ne[2], o.timeout_s, code);
                c.hang++;
            } else {
                printf("TYPECOV case op=%s type=%s ne=%lld,%lld,%lld n=* verdict=FAIL-CRASH reason=child process died (exit %d, e.g. a kernel assert / illegal address) while running this entry\n",
                       tc_op_name(e.op), tname.c_str(), (long long) e.ne[0], (long long) e.ne[1], (long long) e.ne[2], code);
                c.crash++;
            }
            fail_types.insert(tname);
            std::vector<int> rest;
            bool after = false;
            for (int i : todo) { if (after) { rest.push_back(i); } if (i == dead) { after = true; } }
            if (!after) { break; }
            todo = rest;
        }
        if (cannot_run) { break; }
    }
    if (cannot_run) {
        fprintf(stderr, "TYPECOV: the child could not initialise a CUDA device\n");
        printf("VERDICT INVALID (no CUDA device / child could not start)\n");
        return 2;
    }
    printf("TYPECOV summary: %d PASS, %d ALLOWED, %d WARN, %d FAIL, %d FAIL-CRASH, %d FAIL-HANG, %d NOTRUN, %d SKIPPED(by preset design); %d cases without a line, %lld log lines, %d route-approx\n",
           c.pass, c.allowed, c.warn, c.fail, c.crash, c.hang, c.notrun, c.skipped, c.noline, c.lines, c.approx);
    for (const auto & t : fail_types) { printf("TYPECOV failing type %s\n", t.c_str()); }
    int rc = 0;
    const std::string v = tc_overall(c, rc);
    printf("VERDICT %s\n", v.c_str());
    return rc;
}

// ---------------------------------------------------------------------------------------------------------------------
// check mode: a log of a real run
// ---------------------------------------------------------------------------------------------------------------------

static int tc_check_log(const char * path, const std::string & allow_file, bool offload_check) {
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
    int fails = 0, warns = 0, n_path = 0;
    bool have_off = false;
    static const std::regex off_re("offloaded ([0-9]+)/([0-9]+) layers to GPU");
    while (std::getline(f, line)) {
        std::smatch m;
        if (std::regex_search(line, m, off_re)) {
            have_off = true;
            if (atoi(m[1].str().c_str()) < atoi(m[2].str().c_str())) {
                printf("TYPECOV FAIL CPU layers: offloaded %s/%s layers to GPU\n", m[1].str().c_str(), m[2].str().c_str());
                fails++;
            }
        }
        tc_item it;
        if (tc_parse_line(line, it, false)) { by_type[it.type].push_back(line); n_path++; }
        else if (line.find("PATHFAM") != std::string::npos || line.find("PATHLOG") != std::string::npos) { by_type["?"].push_back(line); n_path++; }
    }
    for (const auto & kv : by_type) {
        const tc_verdict v = tc_classify(kv.first == "?" ? "*" : kv.first, "*", 0, kv.second, false, allow, /*exact_n =*/ false);
        printf("TYPECOV type=%s verdict=%s fam=%s%s%s\n", kv.first.c_str(), tc_sev_name(v.sev), v.families.c_str(), v.reason.empty() ? "" : " reason=", v.reason.c_str());
        fails += v.sev == tc_sev::FAIL;
        warns += v.sev == tc_sev::WARN;
    }
    if (n_path == 0) {
        printf("VERDICT INVALID: no PATHFAM / PATHLOG line in %s (was GGML_CUDA_PATH_LOG=2 set, and is this libggml-cuda built with the path log?)\n", path);
        return 2;
    }
    if (offload_check && !have_off) {
        printf("VERDICT INVALID: no 'offloaded X/Y layers to GPU' line in %s (a CPU layer could not be ruled out; --no-offload-check for a log without one)\n", path);
        return 2;
    }
    printf("VERDICT %s\n", fails ? "FAIL" : warns ? "PASS-WITH-WARN" : "PASS");
    return fails ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// selftest (CPU only)
// ---------------------------------------------------------------------------------------------------------------------

static int g_fail = 0;
#define TC_CHECK(c) do { if (!(c)) { fprintf(stderr, "selftest FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

static std::string tc_tmp_path(const char * suffix) {
    const char * d = getenv("TMPDIR");
    return std::string(d && *d ? d : ".") + "/test-typecov-" +
#ifndef _WIN32
        std::to_string((long long) getpid()) +
#else
        "w" +
#endif
        suffix;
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
    add("v.patch_embd.weight", GGML_TYPE_F16, 16, 16, 3);               // vision conv: skipped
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

static void tc_write_text(const std::string & path, const std::string & text) {
    std::ofstream o(path);
    o << text;
}

static int tc_selftest(const std::string & shipped_allow, const std::vector<std::string> & real) {
    // --- plan on a synthetic header (tied head) ---
    const std::string path = tc_tmp_path(".gguf");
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
    TC_CHECK(tc_find(pl, tc_op::MUL_MAT, "v.patch_embd.weight") == nullptr);
    TC_CHECK(pl.n_skipped == 4);                                         // norm, conv1d, bias, patch_embd
    tc_write_synth(path, true);                                          // with output.weight: no tied head
    tc_plan pl2;
    TC_CHECK(tc_plan_from_gguf(path.c_str(), pl2, err));
    TC_CHECK(tc_find(pl2, tc_op::MUL_MAT, "token_embd.weight") == nullptr);
    TC_CHECK(tc_find(pl2, tc_op::MUL_MAT, "output.weight") != nullptr);
    remove(path.c_str());
    tc_plan pl3;
    TC_CHECK(!tc_plan_from_gguf("/nonexistent/none.gguf", pl3, err));

    // --- the fill: float / quantized / zero kinds, row aligned ---
    {
        tc_rng rng;
        std::string kind;
        auto t1 = tc_make_tile(GGML_TYPE_Q4_0, 256, rng, kind);
        TC_CHECK(kind == "quantized" && t1.size() == 32 * ggml_row_size(GGML_TYPE_Q4_0, 256));
        auto t2 = tc_make_tile(GGML_TYPE_F16, 256, rng, kind);
        TC_CHECK(kind == "float" && t2.size() == 32 * 512);
        auto t3 = tc_make_tile(GGML_TYPE_AIT3_U, 256, rng, kind);
        TC_CHECK(kind == "zero" && std::all_of(t3.begin(), t3.end(), [](uint8_t b) { return b == 0; }));
    }

    // --- golden: the printer's format strings parse back (path-log-format.h is shared with path-log.cuh) ---
    {
        char b[512];
        snprintf(b, sizeof(b), GGML_CUDA_PATHFAM_FMT, "mmq-id", "mul_mat_id", "nvfp4", "512+", 4096LL, "tc3", 2048LL, 768LL, 128LL);
        tc_item it;
        TC_CHECK(tc_parse_line(std::string("[I] ") + b, it) && !it.sink && it.name == "mmq-id" && it.op == "MUL_MAT_ID" && it.type == "nvfp4" &&
                 it.nlo == 4096 && it.nhi == 4096);
        snprintf(b, sizeof(b), GGML_CUDA_PATHLOG_FMT, "ait-ref", "ait3_u", "33-511", "blk.0.ffn_up.weight", 5120LL, 17408LL);
        TC_CHECK(tc_parse_line(b, it) && it.sink && it.name == "ait-ref" && it.nlo == 33 && it.nhi == 511 && it.op == "MUL_MAT");
        snprintf(b, sizeof(b), GGML_CUDA_PATHLOG_FMT, "ai4-id-ref", "ait3_u", "512+", "x", 1LL, 2LL);
        TC_CHECK(tc_parse_line(b, it) && it.op == "MUL_MAT_ID" && it.nhi == INT64_MAX);
        TC_CHECK(!tc_parse_line("something else", it));
    }

    // --- classifier with positive controls ---
    const std::vector<tc_allow> none;
    // the PATHFAM bucket as ggml_cuda_path_fam_bucket() prints it
    auto bucket = [](int64_t n) { return n <= 1 ? "1" : n <= 8 ? "2-8" : n <= 32 ? "9-32" : n < 64 ? "33-63" : n < 512 ? "64-511" : "512+"; };
    auto fam = [&](const char * f, const char * t, const char * op = "mul_mat", int n = 1, const char * tensor = "w") {
        char b[256];
        snprintf(b, sizeof(b), GGML_CUDA_PATHFAM_FMT, f, op, t, bucket(n), (long long) n, tensor, 1LL, 2LL, 1LL);
        return std::string(b);
    };
    auto sink = [](const char * s, const char * t, const char * bucket = "1") {
        char b[256];
        snprintf(b, sizeof(b), GGML_CUDA_PATHLOG_FMT, s, t, bucket, "w", 1LL, 2LL);
        return std::string(b);
    };
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, { fam("mmvq", "q4_0") }, false, none).sev == tc_sev::PASS);
    TC_CHECK(tc_classify("ait3_u", "MUL_MAT", 1, { fam("ai4:entry", "ait3_u"), fam("ai4-decode-fast", "ait3_u") }, false, none).sev == tc_sev::PASS);
    TC_CHECK(tc_classify("ait3_u", "MUL_MAT", 1, { fam("ai4:entry", "ait3_u") }, false, none).sev == tc_sev::WARN);                  // entry only
    for (const char * s : { "cublas", "ai4-ref", "ai4-id-ref", "ait-ref", "ait-ref-exact", "ai65nl-ref", "exl3-cublas", "tq4_1s-cublas" }) {
        TC_CHECK(tc_classify("q4_0", "MUL_MAT", 512, { sink(s, "q4_0", "512+") }, false, none).sev == tc_sev::FAIL);            // positive controls
    }
    TC_CHECK(tc_classify("q4_0", "MUL_MAT_ID", 8, { fam("sorted-per-expert-loop", "q4_0", "mul_mat_id", 8) }, false, none).sev == tc_sev::FAIL);
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 4, { fam("ai4-smallm-ref", "q4_0", "mul_mat", 4) }, false, none).sev == tc_sev::FAIL);
    TC_CHECK(tc_classify("ait2_u", "MUL_MAT", 1, { fam("ait-f16slab", "ait2_u") }, false, none).sev == tc_sev::FAIL);                // dequant + cuBLAS GemmEx
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, { fam("mmvq", "q4_0"), sink("cublas", "q4_0") }, false, none).sev == tc_sev::FAIL);   // any slow line fails
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, {}, true, none).sev == tc_sev::FAIL);                                                    // CPU fallback
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, { "TYPECOV-ERROR graph_compute failed" }, false, none).sev == tc_sev::FAIL);
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, { "PATHFAM garbage" }, false, none).sev == tc_sev::FAIL);                                // garbled line
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, {}, false, none).sev == tc_sev::WARN);                                                   // nothing logged
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 1, { fam("mmvq", "q6_k") }, false, none).n_lines == 0);                                     // another type's line does not count
    TC_CHECK(tc_classify("f16", "MUL_MAT", 4096, { fam("cublas", "f16", "mul_mat", 4096) }, false, none).sev == tc_sev::PASS);        // dense tensor-core GEMM
    TC_CHECK(tc_classify("bf16", "MUL_MAT", 4096, { fam("cublas", "bf16", "mul_mat", 4096) }, false, none).sev == tc_sev::PASS);
    TC_CHECK(tc_classify("f16", "MUL_MAT", 1, { fam("cublas", "f16", "mul_mat", 1) }, false, none).sev == tc_sev::WARN);              // decode on cuBLAS: a missed mmvf route
    TC_CHECK(tc_classify("f32", "MUL_MAT", 512, { fam("cublas", "f32", "mul_mat", 512) }, false, none).sev == tc_sev::WARN);
    TC_CHECK(tc_classify("q4_k", "MUL_MAT", 4096, { fam("dense-tc-bf16", "q4_k", "mul_mat", 4096) }, false, none).sev == tc_sev::PASS);   // intended dense-TC path
    TC_CHECK(tc_classify("ait2_u2", "MUL_MAT", 4, { fam("ai4:entry", "ait2_u2"), fam("ai4-mmv-default", "ait2_u2", "mul_mat", 4) }, false, none).sev == tc_sev::WARN);
    TC_CHECK(tc_classify("ait2_u", "MUL_MAT", 512, { fam("ai4:entry", "ait2_u"), fam("ai4-gemm128", "ait2_u", "mul_mat", 512) }, false, none).sev == tc_sev::PASS);
    TC_CHECK(tc_classify("aif25_u2", "MUL_MAT", 8, { fam("aif25:entry", "aif25_u2", "mul_mat", 8), fam("aif-mmv", "aif25_u2", "mul_mat", 8) }, false, none).sev == tc_sev::PASS);
    TC_CHECK(tc_classify("aif25_u2", "MUL_MAT", 48, { fam("aif25:entry", "aif25_u2", "mul_mat", 48), fam("aif-mmv", "aif25_u2", "mul_mat", 48) }, false, none).sev == tc_sev::WARN);
    TC_CHECK(tc_classify("aif25_u2", "MUL_MAT", 512, { fam("aif25:entry", "aif25_u2", "mul_mat", 512), fam("aif-mmv", "aif25_u2", "mul_mat", 512) }, false, none).sev == tc_sev::FAIL);   // mmq declined: the prompt runs on mmv
    TC_CHECK(tc_classify("aif25_u2", "MUL_MAT", 512, { fam("aif25:entry", "aif25_u2", "mul_mat", 512), fam("aif-mmq", "aif25_u2", "mul_mat", 512) }, false, none).sev == tc_sev::PASS);

    // moe-cache: an umbrella alone is a WARN, its leaf kernel family makes it a PASS
    TC_CHECK(tc_classify("nvfp4", "MUL_MAT_ID", 8, { fam("moe-cache:entry", "nvfp4", "mul_mat_id", 8) }, false, none).sev == tc_sev::WARN);
    TC_CHECK(tc_classify("nvfp4", "MUL_MAT_ID", 8, { fam("moe-cache:entry", "nvfp4", "mul_mat_id", 8), fam("moe-cache-hf-table-mmv", "nvfp4", "mul_mat_id", 8) }, false, none).sev == tc_sev::PASS);
    // ai8h: the reference kernels fail, the entry alone warns
    TC_CHECK(tc_classify("ai8h", "MUL_MAT", 4, { fam("ai8h:entry", "ai8h", "mul_mat", 4) }, false, none).sev == tc_sev::WARN);
    TC_CHECK(tc_classify("ai8h", "MUL_MAT", 4, { fam("ai8h:entry", "ai8h", "mul_mat", 4), fam("ai8h-ref", "ai8h", "mul_mat", 4) }, false, none).sev == tc_sev::FAIL);
    TC_CHECK(tc_classify("ai8h", "MUL_MAT_ID", 4, { fam("ai8h:entry", "ai8h", "mul_mat_id", 4), fam("ai8h-ref", "ai8h", "mul_mat_id", 4) }, false, none).sev == tc_sev::FAIL);
    TC_CHECK(tc_classify("ai8h", "MUL_MAT", 4, { fam("ai8h:entry", "ai8h", "mul_mat", 4), fam("ai8h-a16", "ai8h", "mul_mat", 4) }, false, none).sev == tc_sev::PASS);
    TC_CHECK(tc_classify("q8_0", "GET_ROWS", 8, { fam("get_rows-mapped-host-fallback", "q8_0", "get_rows", 8) }, false, none).sev == tc_sev::WARN);

    // --- allow-list: type:family[:op[:range]] # reason ---
    const std::string af = tc_tmp_path(".allow");
    tc_write_text(af, "# comment\nf32:cublas:mul_mat:2-511  # Inkling short prefill\nq4_0:cublas:MUL_MAT:512+  # test\nq4_0:ait-ref:*:33-  # open range\n");
    std::vector<tc_allow> al;
    TC_CHECK(tc_load_allow(af, al, err) && al.size() == 3);
    TC_CHECK(al.size() == 3 && al[0].op == "MUL_MAT");                                                                                  // the op compares case-insensitively
    TC_CHECK(tc_classify("f32", "MUL_MAT", 8, { fam("cublas", "f32", "mul_mat", 8) }, false, al).sev == tc_sev::ALLOWED);
    TC_CHECK(tc_classify("f32", "MUL_MAT", 1, { fam("cublas", "f32", "mul_mat", 1) }, false, al).sev == tc_sev::WARN);              // outside the range
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 4096, { fam("cublas", "q4_0", "mul_mat", 4096) }, false, al).sev == tc_sev::ALLOWED);
    TC_CHECK(tc_classify("q4_0", "MUL_MAT", 8, { fam("cublas", "q4_0", "mul_mat", 8) }, false, al).sev == tc_sev::FAIL);
    TC_CHECK(tc_classify("q4_0", "MUL_MAT_ID", 512, { fam("cublas", "q4_0", "mul_mat_id", 512) }, false, al).sev == tc_sev::FAIL);  // the rule names MUL_MAT only
    remove(af.c_str());
    const char * bad[] = { "q4_0:cublas\n", "q4_0:*:*  # r\n", "*:*  # r\n", "q4_0:cublas:*:9-3  # r\n", "q4_0:cublas:*:512  # r\n", "q4_0:cublas:*:4-8\n" };
    for (const char * b : bad) {
        tc_write_text(af, b);
        std::vector<tc_allow> x;
        TC_CHECK(!tc_load_allow(af, x, err));                                                                                           // no reason / fam '*' / bad range
        remove(af.c_str());
    }
    tc_write_text(af, "f32:cublas:MUL_MAT:2-511:rel_b|relb  # only the rel-bias products\n");
    { std::vector<tc_allow> x; TC_CHECK(tc_load_allow(af, x, err) && x.size() == 1 && x[0].tensor == "rel_b|relb");
      TC_CHECK(tc_classify("f32", "MUL_MAT", 8, { fam("cublas", "f32", "mul_mat", 8, "blk.0.attn_rel_b.weight") }, false, x).sev == tc_sev::ALLOWED);
      TC_CHECK(tc_classify("f32", "MUL_MAT", 8, { fam("cublas", "f32", "mul_mat", 8, "blk.0.ffn_up.weight") }, false, x).sev == tc_sev::WARN); }
    tc_write_text(af, "f32:cublas:MUL_MAT:2-511:(unclosed  # bad regex\n");
    { std::vector<tc_allow> x; TC_CHECK(!tc_load_allow(af, x, err) && err.find("regex") != std::string::npos); }
    tc_write_text(af, "f16:*  # a float type may allow a whole family\n");
    { std::vector<tc_allow> x; TC_CHECK(tc_load_allow(af, x, err) && x.size() == 1); }
    remove(af.c_str());

    // --- the shipped allow file loads, and names what the code can log ---
    if (!shipped_allow.empty()) {
        std::vector<tc_allow> sa;
        TC_CHECK(tc_load_allow(shipped_allow, sa, err));
        TC_CHECK(!sa.empty());
        // only the Inkling rel-bias product at short-prefill widths is excused; any other f32 cuBLAS product keeps warning
        TC_CHECK(tc_classify("f32", "MUL_MAT", 8, { fam("cublas", "f32", "mul_mat", 8, "blk.3.attn_rel_b.weight") }, false, sa).sev == tc_sev::ALLOWED);
        TC_CHECK(tc_classify("f32", "MUL_MAT", 8, { fam("cublas", "f32", "mul_mat", 8, "blk.3.ffn_gate_inp.weight") }, false, sa).sev == tc_sev::WARN);
        TC_CHECK(tc_classify("f32", "MUL_MAT", 512, { fam("cublas", "f32", "mul_mat", 512, "blk.3.attn_rel_b.weight") }, false, sa).sev == tc_sev::WARN);
        TC_CHECK(tc_classify("ait2_u", "MUL_MAT", 1, { fam("ai4:entry", "ait2_u"), fam("ai4-smallm-ref", "ait2_u", "mul_mat", 1) }, false, sa).sev == tc_sev::ALLOWED);
        TC_CHECK(tc_classify("ait2_u", "MUL_MAT", 16, { fam("ai4:entry", "ait2_u"), fam("ai4-smallm-ref", "ait2_u", "mul_mat", 16) }, false, sa).sev == tc_sev::FAIL);   // smallm-ref only at 1-8
        TC_CHECK(tc_classify("q4_0", "MUL_MAT", 512, { fam("cublas", "q4_0", "mul_mat", 512) }, false, sa).sev == tc_sev::FAIL);        // nothing silences a quantized cuBLAS fallback
    } else {
        printf("selftest: no --allow-file given, shipped allow file not checked\n");
    }

    // --- whole-run verdict: zero lines and missing lines are INVALID, never PASS ---
    {
        int rc = -1;
        tc_counts hang;
        hang.pass = 5; hang.cases_run = 5; hang.lines = 5; hang.hang = 1;
        TC_CHECK(tc_overall(hang, rc) == "FAIL" && rc == 1);                                              // a hung child is a FAIL, never a PASS
        tc_counts c;
        c.pass = 10; c.cases_run = 10; c.lines = 10;
        TC_CHECK(tc_overall(c, rc) == "PASS" && rc == 0);
        c.warn = 1; c.cases_run = 11;
        TC_CHECK(tc_overall(c, rc) == "PASS-WITH-WARN" && rc == 0);
        c.lines = 0;
        TC_CHECK(tc_overall(c, rc).rfind("INVALID", 0) == 0 && rc == 2);
        c.lines = 5; c.noline = 5;
        TC_CHECK(tc_overall(c, rc).rfind("INVALID", 0) == 0 && rc == 2);
        c.noline = 1; c.fail = 1;
        TC_CHECK(tc_overall(c, rc) == "FAIL" && rc == 1);
        tc_counts d;
        TC_CHECK(tc_overall(d, rc).rfind("INVALID", 0) == 0 && rc == 2);
        tc_counts e;
        e.crash = 1;
        TC_CHECK(tc_overall(e, rc) == "FAIL" && rc == 1);
    }

    // --- check mode on log files ---
    {
        const std::string lf = tc_tmp_path(".log");
        const std::string alf = tc_tmp_path(".allow2");
        tc_write_text(alf, "f32:cublas:MUL_MAT:2-511  # Inkling short prefill\n");
        const std::string off_ok = "load_tensors: offloaded 65/65 layers to GPU\n";
        // allowed, scoped by op and width: bucket 2-8 sits inside 2-511
        tc_write_text(lf, off_ok + sink("cublas", "f32", "2-8") + "\n" + fam("cublas", "f32", "mul_mat", 8) + "\n" + fam("mmvq", "q4_0") + "\n");
        TC_CHECK(tc_check_log(lf.c_str(), alf, true) == 0);
        // the same exception at width 1 is not covered (WARN, still rc 0), but at width 4096 + quantized it is a FAIL
        tc_write_text(lf, off_ok + sink("cublas", "q4_0", "512+") + "\n");
        TC_CHECK(tc_check_log(lf.c_str(), alf, true) == 1);
        tc_write_text(lf, off_ok + sink("cublas", "f32", "512+") + "\n");                       // 512+ is outside 2-511: not allowed (WARN for a float)
        TC_CHECK(tc_check_log(lf.c_str(), alf, true) == 0);
        tc_write_text(lf, "load_tensors: offloaded 60/65 layers to GPU\n" + fam("mmvq", "q4_0") + "\n");   // a CPU layer
        TC_CHECK(tc_check_log(lf.c_str(), alf, true) == 1);
        tc_write_text(lf, fam("mmvq", "q4_0") + "\n");                                          // no offload line: cannot rule out a CPU layer
        TC_CHECK(tc_check_log(lf.c_str(), alf, true) == 2);
        TC_CHECK(tc_check_log(lf.c_str(), alf, false) == 0);
        tc_write_text(lf, off_ok + "nothing logged here\n");                                    // zero path lines: INVALID
        TC_CHECK(tc_check_log(lf.c_str(), alf, true) == 2);
        tc_write_text(lf, off_ok + "PATHFAM broken line\n");
        TC_CHECK(tc_check_log(lf.c_str(), alf, true) == 1);
        // level-2 log: the bucket decides, not the first width seen. aif-mmv at 33-63 is a WARN by design, but a later 64-511 line is a FAIL
        tc_write_text(lf, off_ok + fam("aif-mmv", "aif25_u2", "mul_mat", 40) + "\n" + fam("aif-mmv", "aif25_u2", "mul_mat", 300) + "\n");
        TC_CHECK(tc_check_log(lf.c_str(), alf, true) == 1);
        tc_write_text(lf, off_ok + fam("aif-mmv", "aif25_u2", "mul_mat", 40) + "\n");
        TC_CHECK(tc_check_log(lf.c_str(), alf, true) == 0);
        // a width-scoped allow entry must cover the whole bucket of a check-mode line (nx is only the first width seen): 2-8 inside 2-511, 33-63/64-511 too
        tc_write_text(lf, off_ok + fam("cublas", "f32", "mul_mat", 100) + "\n");
        TC_CHECK(tc_check_log(lf.c_str(), alf, true) == 0);                                   // 64-511 lies inside 2-511 (ALLOWED)
        tc_write_text(lf, off_ok + fam("cublas", "q4_0", "mul_mat", 100) + "\n");
        TC_CHECK(tc_check_log(lf.c_str(), alf, true) == 1);
        // moe-cache umbrella alone in a log: a WARN (rc 0 but PASS-WITH-WARN), never a silent PASS
        tc_write_text(lf, off_ok + fam("moe-cache:entry", "nvfp4", "mul_mat_id", 4) + "\n");
        TC_CHECK(tc_check_log(lf.c_str(), alf, true) == 0);
        remove(lf.c_str());
        remove(alf.c_str());
    }

    // --- run mode with a bad allow file stops with that error before any child starts (rc 2, not "no CUDA device") ---
    {
        const std::string gg = tc_tmp_path(".run.gguf"), bad = tc_tmp_path(".bad");
        tc_write_synth(gg, true);
        tc_write_text(bad, "q4_0:cublas\n");                                                     // no reason
        tc_run_opts ro;
        ro.allow_file = bad;
        TC_CHECK(tc_run_parent("test-typecov", gg.c_str(), ro) == 2);
        remove(gg.c_str());
        remove(bad.c_str());
    }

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
            TC_CHECK(rp.total_bytes == 0 || covered * 10 > rp.total_bytes * 9);               // matmul-like tensors are > 90% of the file bytes
        }
    }
    printf("test-typecov selftest: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

static void usage() {
    fprintf(stderr,
        "usage: test-typecov selftest [--allow-file F] [MODEL.gguf ...]\n"
        "       test-typecov plan MODEL.gguf\n"
        "       test-typecov run MODEL.gguf [--n 1,4,...] [--allow FILE] [--device I] [--types q4_0,nvfp4] [--preset NAME [--headless]]\n"
        "                                   [--max-weight-mb MB] [--max-act-mb MB] [--timeout SEC (default 120 per weight type, 0 = none)] [-v]\n"
        "       test-typecov check LOGFILE [--allow FILE] [--no-offload-check]\n");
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
        std::string allow_file;
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "--allow-file" && i + 1 < argc) { allow_file = argv[++i]; }
            else { real.push_back(argv[i]); }
        }
        return tc_selftest(allow_file, real);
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
    bool offload_check = true;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--n") { opt.ns = tc_parse_ns(next()); opt.ns_given = true; }
        else if (a == "--allow") { opt.allow_file = next(); }
        else if (a == "--device") { opt.device = atoi(next().c_str()); }
        else if (a == "--max-weight-mb") { opt.max_weight_mb = atoll(next().c_str()); }
        else if (a == "--max-act-mb") { opt.max_act_mb = atoll(next().c_str()); }
        else if (a == "--timeout") { opt.timeout_s = atoi(next().c_str()); }
        else if (a == "--preset") { opt.preset = next(); }
        else if (a == "--headless") { opt.headless = true; }
        else if (a == "--types") { std::stringstream ss(next()); std::string t; while (std::getline(ss, t, ',')) { opt.only_types.insert(tc_lower(t)); } }
        else if (a == "--entries") { std::stringstream ss(next()); std::string t; while (std::getline(ss, t, ',')) { opt.entries.push_back(atoi(t.c_str())); } }
        else if (a == "--no-offload-check") { offload_check = false; }
        else if (a == "-v") { opt.verbose = true; }
        else { usage(); return 2; }
    }
    if (mode == "run")       { return tc_run_parent(argv[0], argv[2], opt); }
    if (mode == "run-child") { return tc_run_child(argv[2], opt); }
    if (mode == "check")     { return tc_check_log(argv[2], opt.allow_file, offload_check); }
    usage();
    return 2;
}
