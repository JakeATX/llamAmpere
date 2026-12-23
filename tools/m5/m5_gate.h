#pragma once

// Router gate mass tally shared by llama-m5-trace and its unit test (tests/test-encfix-a in tools/amp-quant).
// Per layer and ORIGINAL expert id: routed hits, sum of the final (normalised and scaled) gate weights, sum of their squares.
// Same quantities LLAMA_MOE_ROUTE_LOG records (commit 8deb780b3) and the .ampcal v4 gate-mass block stores.

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct M5GateTally {
    int64_t               n_expert = 0;
    uint64_t              events   = 0;      // routed (token, slot) pairs counted
    uint64_t              nonfinite = 0;     // gate weights skipped because NaN/Inf (a hard error for the caller)
    uint64_t              out_of_range = 0;  // expert ids outside [0, n_expert) (a hard error for the caller)
    std::vector<uint64_t> hits;
    std::vector<double>   sum;
    std::vector<double>   sq;

    void init(int64_t e) {
        n_expert = e;
        hits.assign((size_t) e, 0u);
        sum.assign((size_t) e, 0.0);
        sq.assign((size_t) e, 0.0);
    }
    // ids and w are [n_tok][n_used] row-major, same order.
    void add(const int32_t * ids, const float * w, int64_t n_used, int64_t n_tok) {
        for (int64_t i = 0; i < n_used * n_tok; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert) { ++out_of_range; continue; }
            if (!std::isfinite(w[i])) { ++nonfinite; continue; }
            hits[(size_t) e] += 1u;
            sum[(size_t) e]  += (double) w[i];
            sq[(size_t) e]   += (double) w[i] * (double) w[i];
            ++events;
        }
    }
    double total_sum() const { double t = 0.0; for (double v : sum) t += v; return t; }
};

// 64-bit FNV-1a (offset basis 14695981039346656037, prime 1099511628211); known answer: fnv64("a") = 0xaf63dc4c8601ec8c.
inline uint64_t m5_fnv64_update(uint64_t h, const void * data, size_t n) {
    const unsigned char * p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
static constexpr uint64_t M5_FNV64_BASIS = 14695981039346656037ull;

// ---- trace generation manifest (ENCFIX-A) ---------------------------------------------------------------------------------
// <prefix>.manifest lists "<name> <size> <fnv64>" for counts_all.tsv, counts_decode.tsv, meta.txt and seq. llama-m5-trace removes it before it
// replaces any of the four files and writes it LAST, so a reader that verifies it can never combine files of two different traces.
inline bool m5_file_size_fnv(const std::string & path, uint64_t & size, uint64_t & h) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    h = M5_FNV64_BASIS; size = 0;
    std::string buf(1 << 20, '\0');
    while (f) {
        f.read(&buf[0], (std::streamsize) buf.size());
        const size_t n = (size_t) f.gcount();
        h = m5_fnv64_update(h, buf.data(), n); size += n;
    }
    return true;
}
inline std::string m5_manifest_line(const std::string & name, const std::string & path) {
    uint64_t sz = 0, h = 0;
    if (!m5_file_size_fnv(path, sz, h)) return std::string();
    return name + " " + std::to_string((unsigned long long) sz) + " " + std::to_string((unsigned long long) h) + "\n";
}
// Verifies the four files next to <prefix> against <prefix>.manifest. err says what is missing or differs.
inline bool m5_verify_manifest(const std::string & prefix, std::string * err) {
    auto fail = [&](const std::string & m) { if (err) *err = m; return false; };
    std::ifstream mf(prefix + ".manifest");
    if (!mf) return fail("no " + prefix + ".manifest: the trace is incomplete, being rewritten, or predates manifests; re-run llama-m5-trace");
    std::string line; std::getline(mf, line);
    if (line != "m5trace-manifest 1") return fail("unknown manifest header '" + line + "'");
    int n_seen = 0;
    while (std::getline(mf, line)) {
        std::istringstream ls(line);
        std::string name; unsigned long long sz = 0, h = 0;
        if (!(ls >> name >> sz >> h)) return fail("bad manifest line '" + line + "'");
        uint64_t asz = 0, ah = 0;
        if (!m5_file_size_fnv(prefix + "." + name, asz, ah)) return fail("manifest lists " + name + " but " + prefix + "." + name + " cannot be read");
        if (asz != sz || ah != h) return fail(prefix + "." + name + " does not match the manifest (files from different trace runs, or a run was interrupted)");
        ++n_seen;
    }
    if (n_seen != 4) return fail("manifest lists " + std::to_string(n_seen) + " files, expected 4");
    return true;
}
