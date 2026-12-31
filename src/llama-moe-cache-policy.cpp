#include "llama-moe-cache-policy.h"

#include "llama-impl.h"

#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

// fork (INKCACHEUX): see llama-moe-cache-policy.h

static const char * env_str(const char * name) {
    const char * v = getenv(name);
    return v && v[0] ? v : nullptr;
}

bool llama_moe_cache_parse_prior(const std::string & line, int32_t & il, int32_t & expert, double & count) {
    std::istringstream in(line);
    in >> std::ws;
    if (in.eof() || in.peek() == '#') {
        il = expert = 0;
        count = 0;
        return true;
    }
    if (!(in >> il) || il < 0 || !std::isspace(in.peek()) ||
        !(in >> expert) || expert < 0 || !std::isspace(in.peek()) ||
        !(in >> count) || !std::isfinite(count) || count < 0) {
        return false;
    }
    in >> std::ws;
    return in.eof() || in.peek() == '#';
}

bool llama_moe_cache_parse_layers(const char * text, int32_t n_layer, std::vector<uint8_t> & mask, std::string & err) {
    mask.assign(std::max(n_layer, 0), 0);
    const char * p = text;
    bool any = false;
    while (*p) {
        char * end = nullptr;
        const long a = strtol(p, &end, 10);
        if (end == p) {
            err = std::string("bad layer list: ") + text;
            return false;
        }
        long b = a;
        p = end;
        if (*p == '-') {
            ++p;
            b = strtol(p, &end, 10);
            if (end == p) {
                err = std::string("bad layer range: ") + text;
                return false;
            }
            p = end;
        }
        if (a < 0 || b < a || b >= n_layer) {
            err = std::string("layer out of range (0..") + std::to_string(n_layer - 1) + "): " + text;
            return false;
        }
        for (long i = a; i <= b; ++i) {
            mask[i] = 1;
        }
        any = true;
        if (*p == ',') {
            ++p;
        } else if (*p) {
            err = std::string("bad layer list: ") + text;
            return false;
        }
    }
    if (!any) {
        err = "empty layer list";
        return false;
    }
    return true;
}

bool llama_moe_cache_parse_mib_list(const char * text, std::vector<double> & mib) {
    mib.clear();
    const char * p = text;
    while (*p) {
        char * end = nullptr;
        const double v = strtod(p, &end);
        if (end == p || !std::isfinite(v) || v < 0.0) {
            return false;
        }
        mib.push_back(v);
        p = end;
        if (*p == ',') {
            ++p;
            if (!*p) {
                return false;
            }
        } else if (*p) {
            return false;
        }
    }
    return !mib.empty();
}

void llama_moe_cache_controls::from_env(int32_t n_layer) {
    if (const char * v = env_str("LLAMA_MOE_CACHE_DEV_MIB")) {
        if (!llama_moe_cache_parse_mib_list(v, dev_mib)) {
            LLAMA_LOG_WARN("%s: ignoring LLAMA_MOE_CACHE_DEV_MIB=%s (want a MiB list like 4096,2048)\n", __func__, v);
            dev_mib.clear();
        }
    }
    if (const char * v = env_str("LLAMA_MOE_CACHE_SLOTS")) {
        slots = std::max(0, atoi(v));
        if (slots > 0 && !dev_mib.empty()) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_SLOTS and LLAMA_MOE_CACHE_DEV_MIB are both set, using the slot count\n", __func__);
            dev_mib.clear();
        }
    }
    if (const char * v = env_str("LLAMA_MOE_CACHE_SLOT_FLOOR"); v && atoi(v) != 0 && slots == 0 && dev_mib.empty()) {
        const char * t = env_str("LLAMA_MOE_CACHE_ROUND_TOKENS");
        floor_tokens = std::max(1, t ? atoi(t) : 1);
    }
    if (const char * v = env_str("LLAMA_MOE_CACHE_LAYERS")) {
        std::string err;
        if (!llama_moe_cache_parse_layers(v, n_layer, layers, err)) {
            LLAMA_LOG_WARN("%s: ignoring LLAMA_MOE_CACHE_LAYERS: %s\n", __func__, err.c_str());
            layers.clear();
        }
    }
    if (const char * v = env_str("LLAMA_MOE_CACHE_REQ_STATS")) {
        req_stats = atoi(v) != 0;
    }
    if (const char * v = env_str("LLAMA_MOE_CACHE_BOUNDARY")) {
        boundary = atoi(v) != 0;
    }
}

bool llama_moe_cache_slot_floor(std::vector<llama_moe_cache_floor_group> & groups, const std::function<size_t(size_t ig, int32_t slots)> & bytes_any) {
    // a group without slots has no bank at all, so its pad and stage slots take nothing either
    const auto bytes = [&](size_t ig, int32_t slots) { return slots > 0 ? bytes_any(ig, slots) : (size_t) 0; };
    size_t limit = 0; // the bytes in use now
    size_t need  = 0; // those of the floors alone
    size_t used  = 0; // those after the raise
    bool   low   = false;
    for (size_t ig = 0; ig < groups.size(); ++ig) {
        const auto & g = groups[ig];
        limit += bytes(ig, g.slots);
        need  += bytes(ig, g.floor);
        used  += bytes(ig, std::max(g.slots, g.floor));
        low    = low || g.slots < g.floor;
        if (g.floor > g.n_expert) {
            return false; // out of reach even with every expert cached
        }
    }
    if (!low || need > limit) {
        return false;
    }
    std::vector<int32_t> now(groups.size());
    for (size_t ig = 0; ig < groups.size(); ++ig) {
        now[ig] = std::max(groups[ig].slots, groups[ig].floor);
    }
    while (used > limit) {
        size_t from = groups.size();
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (now[ig] > groups[ig].floor && (from == groups.size() ||
                    (int64_t) now[ig]*groups[from].n_expert > (int64_t) now[from]*groups[ig].n_expert)) {
                from = ig;
            }
        }
        if (from == groups.size()) {
            return false; // not reached: the floors alone fit
        }
        used -= bytes(from, now[from]) - bytes(from, now[from] - 1);
        now[from]--;
    }
    for (size_t ig = 0; ig < groups.size(); ++ig) {
        groups[ig].slots = now[ig];
    }
    return true;
}

double llama_moe_cache_controls::dev_budget_mib(size_t id) const {
    if (dev_mib.empty()) {
        return -1.0;
    }
    if (dev_mib.size() == 1) {
        return dev_mib[0];
    }
    return id < dev_mib.size() ? dev_mib[id] : 0.0;
}

//
// GS4 heat profile
//

// file, little endian: "MCH1", u32 n_layer, u32 n_expert, u64 fingerprint, u64 rows (all sessions so far),
// then f32 rate[n_layer*n_expert] (decode rows routed to the key / decode rows of its layer)

void llama_moe_cache_fp::add_tensor(int32_t il, const ggml_tensor * t) {
    add(&il, sizeof(il));
    add(t->name, strnlen(t->name, GGML_MAX_NAME));
    const int32_t type = (int32_t) t->type;
    add(&type, sizeof(type));
    add(t->ne, sizeof(t->ne));
}

void llama_moe_cache_heat::init(int32_t n_layer, int32_t n_expert, uint64_t fingerprint) {
    const char * p = env_str("LLAMA_MOE_CACHE_HEAT");
    if (!p) {
        return;
    }
    path = p;
    this->n_layer     = n_layer;
    this->n_expert    = n_expert;
    this->fingerprint = fingerprint;
    if (const char * w = env_str("LLAMA_MOE_CACHE_HEAT_WEIGHT")) {
        weight = std::clamp(atof(w), 0.0, 1.0);
    }
    if (const char * s = env_str("LLAMA_MOE_CACHE_HEAT_SAVE_S")) {
        save_s = std::max(0, atoi(s));
    }
    uses.assign((size_t) n_layer*n_expert, 0);
    rows.assign(n_layer, 0);
    t_save = std::chrono::steady_clock::now();
}

bool llama_moe_cache_heat::load() {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        LLAMA_LOG_WARN("%s: [HEAT] no profile at %s yet, starting cold\n", __func__, path.c_str());
        return false;
    }
    char magic[4];
    uint32_t nl = 0, ne = 0;
    uint64_t fp = 0, nrows = 0;
    bool ok = fread(magic, 1, 4, f) == 4 && memcmp(magic, "MCH1", 4) == 0 &&
        fread(&nl, sizeof(nl), 1, f) == 1 && fread(&ne, sizeof(ne), 1, f) == 1 &&
        fread(&fp, sizeof(fp), 1, f) == 1 && fread(&nrows, sizeof(nrows), 1, f) == 1;
    ok = ok && (int32_t) nl == n_layer && (int32_t) ne == n_expert && fp == fingerprint;
    std::vector<float> r;
    if (ok) {
        r.resize((size_t) n_layer*n_expert);
        ok = fread(r.data(), sizeof(float), r.size(), f) == r.size();
        for (float & x : r) {
            if (!std::isfinite(x) || x < 0.0f) {
                x = 0.0f;
            } else if (x > 1.0f) {
                x = 1.0f; // a use rate per decode row
            }
        }
    }
    fclose(f);
    if (!ok) {
        LLAMA_LOG_WARN("%s: [HEAT] %s is not a profile of this model and cache layout, ignored (it is replaced at the next save)\n",
                __func__, path.c_str());
        return false;
    }
    rate_old = std::move(r);
    LLAMA_LOG_WARN("%s: [HEAT] loaded %s (%llu decode rows)\n", __func__, path.c_str(), (unsigned long long) nrows);
    return true;
}

void llama_moe_cache_heat::observe(int32_t il, const int32_t * ids, size_t n_ids) {
    uint64_t * u = uses.data() + (size_t) il*n_expert;
    for (size_t i = 0; i < n_ids; ++i) {
        if (ids[i] >= 0 && ids[i] < n_expert) {
            u[ids[i]]++;
        }
    }
}

std::vector<float> llama_moe_cache_heat::rates() const {
    std::vector<float> res((size_t) n_layer*n_expert, 0.0f);
    for (int32_t il = 0; il < n_layer; ++il) {
        const bool have_new = rows[il] > 0;
        for (int32_t e = 0; e < n_expert; ++e) {
            const size_t key = (size_t) il*n_expert + e;
            const double r_new = have_new ? (double) uses[key]/rows[il] : 0.0;
            const double r_old = rate_old.empty() ? 0.0 : rate_old[key];
            double r;
            if (!have_new) {
                r = r_old;
            } else if (rate_old.empty()) {
                r = r_new;
            } else {
                r = (1.0 - weight)*r_old + weight*r_new;
            }
            res[key] = (float) r;
        }
    }
    return res;
}

bool llama_moe_cache_heat::save() {
    uint64_t total = 0;
    for (uint64_t r : rows) {
        total += r;
    }
    if (total == 0 || total == rows_saved) {
        return false; // nothing new learned
    }
    const std::vector<float> r = rates();
    const std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) {
        LLAMA_LOG_WARN("%s: [HEAT] cannot write %s\n", __func__, tmp.c_str());
        return false;
    }
    const uint32_t nl = (uint32_t) n_layer, ne = (uint32_t) n_expert;
    bool ok = fwrite("MCH1", 1, 4, f) == 4 && fwrite(&nl, sizeof(nl), 1, f) == 1 && fwrite(&ne, sizeof(ne), 1, f) == 1 &&
        fwrite(&fingerprint, sizeof(fingerprint), 1, f) == 1 && fwrite(&total, sizeof(total), 1, f) == 1 &&
        fwrite(r.data(), sizeof(float), r.size(), f) == r.size();
    ok = fclose(f) == 0 && ok;
    if (ok) {
#ifdef _WIN32
        std::remove(path.c_str()); // Windows rename does not replace
#endif
        ok = std::rename(tmp.c_str(), path.c_str()) == 0;
    }
    if (!ok) {
        std::remove(tmp.c_str());
        LLAMA_LOG_WARN("%s: [HEAT] failed to save %s\n", __func__, path.c_str());
        return false;
    }
    rows_saved = total;
    t_save = std::chrono::steady_clock::now();
    LLAMA_LOG_WARN("%s: [HEAT] saved %s (%llu decode rows this session)\n", __func__, path.c_str(), (unsigned long long) total);
    return true;
}

void llama_moe_cache_heat::maybe_save() {
    uint64_t total = 0;
    for (uint64_t r : rows) {
        total += r;
    }
    const auto age = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t_save).count();
    if (total > rows_saved && age >= save_s) {
        save();
    }
}

//
// #249 + GS9 miss split
//

void llama_moe_split_policy::ewls::add(const double * x, double y) {
    constexpr double lambda = 0.995;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            A[i][j] = lambda*A[i][j] + x[i]*x[j];
        }
        b[i] = lambda*b[i] + x[i]*y;
    }
    n++;
}

// nonnegative coefficients; the CPU branch keeps its contention term d (theta[2]) at or below c (theta[1])
void llama_moe_split_policy::ewls::solve(bool cpu_branch) {
    double M[3][4];
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            M[i][j] = A[i][j];
        }
        M[i][k] = b[i];
    }
    for (int i = 1; i < k; ++i) {
        M[i][i] += 1e-3*A[0][0]; // slope regularization, relative to the intercept weight
    }
    for (int c = 0; c < k; ++c) {
        int p = c;
        for (int r = c + 1; r < k; ++r) {
            if (std::fabs(M[r][c]) > std::fabs(M[p][c])) {
                p = r;
            }
        }
        if (std::fabs(M[p][c]) < 1e-12) {
            return; // singular: keep the previous fit
        }
        for (int j = 0; j <= k; ++j) {
            std::swap(M[c][j], M[p][j]);
        }
        for (int r = 0; r < k; ++r) {
            if (r != c) {
                const double f = M[r][c]/M[c][c];
                for (int j = c; j <= k; ++j) {
                    M[r][j] -= f*M[c][j];
                }
            }
        }
    }
    for (int i = 0; i < k; ++i) {
        theta[i] = std::max(0.0, M[i][k]/M[i][i]);
    }
    if (cpu_branch && k == 3) {
        theta[2] = std::min(theta[2], theta[1]);
    }
}

void llama_moe_split_policy::init(float cpu_share) {
    cpu.k = 3;
    gpu.k = 2;
    share_q_cfg = (uint32_t) std::lround(std::clamp(cpu_share, 0.0f, 1.0f)*65536.0f);
    const char * m = env_str("LLAMA_MOE_CACHE_SPLIT");
    const char * q = env_str("LLAMA_MOE_CACHE_SPLIT_Q256");
    if (!m && !q) {
        return;
    }
    if (cpu_share <= 0.0f) {
        LLAMA_LOG_WARN("%s: [SPLIT] LLAMA_MOE_CACHE_SPLIT needs --moe-cache-cpu-share > 0 (it builds the CPU part), off\n", __func__);
        return;
    }
    if (q) {
        mode = FIXED;
        frac = std::clamp(atoi(q), 0, 256)/256.0;
    } else if (strcmp(m, "minimax") == 0 || strcmp(m, "1") == 0) {
        mode = MINIMAX;
    } else if (strcmp(m, "sched") == 0 || strcmp(m, "2") == 0) {
        mode = SCHED;
        frac = std::clamp(1.0 - cpu_share, 0.10, 0.60);
    } else {
        LLAMA_LOG_WARN("%s: [SPLIT] unknown LLAMA_MOE_CACHE_SPLIT=%s (minimax|sched), off\n", __func__, m);
        return;
    }
    if (const char * c = env_str("LLAMA_MOE_CACHE_SPLIT_CAL"); c && mode != FIXED && strcmp(c, "0") != 0) {
        cal_want = true;
        if (sscanf(c, "%lf,%lf", &cal_c, &cal_g) != 2 || cal_c <= 0.0 || cal_g <= 0.0) {
            cal_c = cal_g = 0.0; // "1": time them
        }
    }
    frac_hist.push_back(frac);
    static const char * names[] = { "off", "minimax", "sched", "fixed" };
    LLAMA_LOG_WARN("%s: [SPLIT] miss split policy %s, PCIe fraction %.3f, fallback CPU share %.3f\n", __func__,
            names[mode], mode == MINIMAX ? 0.0 : frac, cpu_share);
}

void llama_moe_split_policy::seed(double c, double g) {
    if ((mode != MINIMAX && mode != SCHED) || !(c > 0.0) || !(g > 0.0)) {
        return;
    }
    // prior on the slopes only, worth ~8 samples of a few experts: the intercepts get a negligible weight at 0
    // (the layer time is left to the samples), the CPU contention term d a prior of 0
    constexpr double w = 32.0;
    cpu.A[0][0] += 1e-3;
    gpu.A[0][0] += 1e-3;
    cpu.A[1][1] += w; cpu.b[1] += w*c;
    cpu.A[2][2] += w;
    gpu.A[1][1] += w; gpu.b[1] += w*g;
    cpu.solve(true);
    gpu.solve(false);
    cpu.n      = std::max<int64_t>(cpu.n, 8);
    gpu.n      = std::max<int64_t>(gpu.n, 8);
    n_gpu_pcie = std::max<int64_t>(n_gpu_pcie, 4);
    cal_seeded = true;
    if (mode == SCHED) {
        frac = std::clamp(std::round(c/(c + 1.85*g)/0.05)*0.05, 0.05, 0.95);
        frac_hist.push_back(frac);
    }
    LLAMA_LOG_WARN("llama_moe_cache: [SPLITCAL] split prior: CPU %.4f ms, PCIe %.4f ms per expert%s, fit ready%s%s\n",
            c, g, cal_c > 0.0 ? " (given)" : " (boot timing)", mode == SCHED ? ", PCIe fraction " : "",
            mode == SCHED ? std::to_string(frac).substr(0, 4).c_str() : "");
}

void llama_moe_split_policy::on_ids(int32_t il, int64_t n_rows) {
    const auto t = std::chrono::steady_clock::now();
    if (il <= prev_il) {
        window_end();
    }
    if (have_pending && il > prev_il && n_rows == prev_rows && n_rows <= 8) {
        const double dt = std::chrono::duration<double, std::milli>(t - t_prev).count();
        const size_t n = pend_n, m = pend_m, kc = n - m;
        if (dt > 0.0 && dt < 1000.0) {
            n_obs++;
            const double xc[3] = { 1.0, (double) kc, (double) m };
            const double xg[2] = { 1.0, (double) m };
            bool to_cpu;
            if (kc == 0) {
                to_cpu = false;
            } else if (m == 0) {
                to_cpu = true;
            } else if (route_ready()) {
                to_cpu = cpu.predict(xc) >= gpu.predict(xg); // the branch that bounds this layer
            } else {
                to_cpu = kc >= m;
            }
            if (to_cpu) {
                n_real_cpu++;
                cpu.add(xc, dt);
                cpu.solve(true);
            } else {
                n_real_gpu++;
                gpu.add(xg, dt);
                gpu.solve(false);
                n_gpu_pcie += m > 0 ? 1 : 0;
            }
        } else {
            n_drop++;
        }
    }
    have_pending = false;
    prev_il   = il;
    prev_rows = n_rows;
    t_prev    = t;
}

size_t llama_moe_split_policy::n_cpu(size_t n_miss, uint32_t & carry) {
    n_lookups++;
    auto by_share = [&](uint32_t share_q) {
        const uint64_t acc = (uint64_t) n_miss*share_q + carry;
        carry = acc & 0xffff;
        return (size_t) (acc >> 16);
    };
    if (n_miss == 0) {
        return 0;
    }
    if (mode == SCHED || mode == FIXED) {
        return by_share((uint32_t) std::lround((1.0 - frac)*65536.0));
    }
    if (!ready()) {
        return by_share(share_q_cfg);
    }
    // m* = argmin over 0 <= m <= n of max(CPU cost, GPU cost); no CPU work costs the CPU nothing
    size_t best_m = n_miss;
    double best = 1e300;
    for (size_t m = 0; m <= n_miss; ++m) {
        const size_t kc = n_miss - m;
        const double xc[3] = { 1.0, (double) kc, (double) m };
        const double xg[2] = { 1.0, (double) m };
        const double c = kc > 0 ? cpu.predict(xc) : 0.0;
        const double g = gpu.predict(xg);
        const double v = std::max(c, g);
        if (v < best - 1e-6) {
            best   = v;
            best_m = m;
        }
    }
    // keep observing the alternatives: every 64th lookup steps one expert off an all-CPU or all-PCIe choice
    if (n_lookups % 64 == 0 && n_miss > 1) {
        if (best_m == 0) {
            best_m = 1;
            n_explore++;
        } else if (best_m == n_miss) {
            best_m = n_miss - 1;
            n_explore++;
        }
    }
    return n_miss - best_m;
}

void llama_moe_split_policy::record(size_t n_cpu, size_t n_pcie) {
    have_pending = true;
    pend_n = n_cpu + n_pcie;
    pend_m = n_pcie;
}

void llama_moe_split_policy::window_end() {
    if (prev_il < 0) {
        return;
    }
    have_pending = false;
    prev_il = -1;
    if (prev_rows > 8) {
        return; // only all-generation windows count
    }
    n_windows++;
    if (mode != SCHED || n_updates >= 3) {
        return;
    }
    const int64_t at[3] = { 48, 144, 240 }; // after 48, 96 and 96 windows
    if (n_windows != at[n_updates]) {
        return;
    }
    n_updates++;
    if (!ready() || cpu.theta[1] <= 0.0 || gpu.theta[1] <= 0.0) {
        return;
    }
    // PCIe share from the link rate (1/g experts per ms) against the CPU rate (1/c), CPU weighted by 1.85
    const double c = cpu.theta[1], g = gpu.theta[1];
    double f = c/(c + 1.85*g);
    f = std::round(f/0.05)*0.05;
    frac = cal_seeded ? std::clamp(f, 0.05, 0.95) : std::clamp(f, 0.10, 0.60);
    frac_hist.push_back(frac);
    LLAMA_LOG_WARN("llama_moe_cache: [SPLIT] update %d after %lld windows: c %.4f ms, g %.4f ms per expert -> PCIe fraction %.2f\n",
            n_updates, (long long) n_windows, c, g, frac);
}

void llama_moe_split_policy::log_summary() const {
    if (mode == OFF) {
        return;
    }
    std::string hist;
    for (double f : frac_hist) {
        hist += (hist.empty() ? "" : " -> ") + std::to_string(f).substr(0, 5);
    }
    LLAMA_LOG_WARN("llama_moe_cache: [SPLIT] %lld lookups, %lld windows, %lld samples (%lld dropped), %lld explore; "
            "CPU %.4f + %.4f*cpu + %.4f*pcie ms (n %lld), GPU %.4f + %.4f*pcie ms (n %lld, %lld with PCIe)%s%s\n",
            (long long) n_lookups, (long long) n_windows, (long long) n_obs, (long long) n_drop, (long long) n_explore,
            cpu.theta[0], cpu.theta[1], cpu.theta[2], (long long) cpu.n, gpu.theta[0], gpu.theta[1], (long long) gpu.n,
            (long long) n_gpu_pcie, mode == MINIMAX ? "" : "; fraction ", mode == MINIMAX ? "" : hist.c_str());
}

std::vector<size_t> llama_moe_cache_plan_auto_budgets(
        const std::vector<llama_moe_cache_dev_auto_input> & devs,
        size_t min_device_bytes,
        size_t slack_bytes) {
    std::vector<size_t> out(devs.size(), 0);
    for (size_t i = 0; i < devs.size(); ++i) {
        const auto & d = devs[i];
        if (d.host_bytes == 0 || d.free_bytes <= d.reserve_bytes) {
            continue;
        }
        const size_t avail = d.free_bytes - d.reserve_bytes;
        const size_t cap = d.host_bytes <= SIZE_MAX - slack_bytes ? d.host_bytes + slack_bytes : SIZE_MAX;
        const size_t want = std::min(avail, cap);
        if (want >= min_device_bytes) {
            out[i] = want;
        }
    }
    return out;
}

double llama_moe_cache_auto_reserve_mib(const llama_moe_cache_auto_reserve_in & in) {
    const double rows_above = std::max(0.0, (double) in.boot_rows - 512.0);
    return in.ep2
        ? (900.0 + 256.0 + (double) in.n_ctx * 1.0 / 1024.0 + rows_above * 1.45 + in.swa_extra_mib + in.extra_mib)
        : (900.0 + 256.0 + (double) in.n_ctx * in.ctx_mib_per_k / 1024.0 + rows_above * 1.9 + in.swa_extra_mib + in.extra_mib);
}

double llama_moe_cache_auto_size_mib(double free_mib, double reserve_mib, double kv_tier_extra_mib, double host_cap_mib) {
    return std::min(free_mib - (reserve_mib + kv_tier_extra_mib), host_cap_mib);
}

llama_moe_cache_boot_fit_out llama_moe_cache_boot_fit(const llama_moe_cache_boot_fit_in & in) {
    llama_moe_cache_boot_fit_out out;
    out.new_cache_bytes = in.cache_bytes;
    const size_t want = in.need_bytes + in.headroom_bytes + in.later_bytes;
    out.shortfall_bytes = want > in.free_bytes ? want - in.free_bytes : 0;
    out.fits = out.shortfall_bytes == 0;
    const size_t cut = std::max(out.shortfall_bytes, in.force_min_bytes);
    if (cut == 0) {
        return out;
    }
    const size_t step = std::max<size_t>(1, in.step_bytes);
    if (cut >= in.cache_bytes || in.cache_bytes - cut < in.min_cache_bytes) {
        out.new_cache_bytes = 0;
        return out;
    }
    out.new_cache_bytes = (in.cache_bytes - cut) / step * step;
    if (out.new_cache_bytes < in.min_cache_bytes) {
        out.new_cache_bytes = 0;
    }
    return out;
}

size_t llama_moe_cache_keep_free_mib() {
    const char * e = getenv("LLAMA_MOE_CACHE_KEEP_FREE_MIB");
    if (e == nullptr || e[0] == '\0') {
        return 0;
    }
    char * end = nullptr;
    const long v = strtol(e, &end, 10);
    return (end != e && *end == '\0' && v > 0 && v <= 65536) ? (size_t) v : 0;
}

bool llama_moe_cache_env_sizes_explicit(int32_t n_layer) {
    llama_moe_cache_controls ux;
    ux.from_env(n_layer);
    return ux.slots > 0 || !ux.dev_mib.empty();
}

bool llama_moe_boot_log_arming(const llama_moe_boot_arm_in & a) {
    return a.enabled && a.has_cache && a.auto_sized && !a.no_alloc;
}

bool llama_moe_boot_armed(const llama_moe_boot_arm_in & a) {
    const bool owned = !a.one_keep && (a.ink_stream || a.ink_loan || a.elastic_kv || a.kv_tier);
    return llama_moe_boot_log_arming(a) && !owned && !a.ub_loan &&
            !a.phase_arena_exists && !a.phase_arena_configured && !a.moe_peer && !a.compute_peer;
}

llama_moe_boot_result llama_moe_boot_run(const llama_moe_boot_cfg & cfg, const llama_moe_boot_ops & ops) {
    llama_moe_boot_result res;
    llama_moe_boot_fail fail;
    if (!cfg.enabled) {
        res.reserves = 1;
        res.ok = ops.reserve(fail);
        res.why = res.ok ? "" : "retry off";
        return res;
    }
    size_t headroom_seen = 0;
    bool ever_failed = false;
    // fork (MOECACHE-FIT): when no further cut is possible and the last reserve worked, the boot is accepted as it stands,
    // short of the floor (res.short_keep), also after an earlier failed reserve: it booted, as it would with no cache.
    // A last reserve that failed after a failure stays failed (the old throw).
    auto accept_short = [&](bool state_valid, bool last_ok) {
        if (ever_failed && !last_ok) {
            return false;
        }
        if (!state_valid) {
            res.reserves++;
            llama_moe_boot_fail f2;
            if (!ops.reserve(f2)) {
                return false;
            }
        }
        res.ok = true;
        res.short_keep = true;
        return true;
    };
    for (;;) {
        res.reserves++;
        fail = {};
        const bool ok = ops.reserve(fail);
        ever_failed = ever_failed || !ok;
        headroom_seen = std::max(headroom_seen, fail.headroom_bytes);
        llama_moe_cache_boot_fit_in in;
        in.later_bytes     = cfg.later_bytes;
        in.min_cache_bytes = cfg.min_cache_bytes;
        in.step_bytes      = cfg.step_bytes;
        // the check_first floor (KEEP_FREE_MIB as set) until a reserve fails; after a failure the cut floor (max(1,024, N))
        const size_t keep = (!ever_failed && cfg.first_keep_bytes > 0) ? cfg.first_keep_bytes : cfg.keep_bytes;
        const size_t headroom = std::max({ headroom_seen, cfg.margin_bytes, keep });
        in.headroom_bytes  = headroom;
        if (ok) {
            if (res.shrinks == 0 && !cfg.check_first) {
                res.ok = true; // nothing was cut: the first reserve worked
                return res;
            }
            in.free_bytes = ops.free_bytes();
            in.need_bytes = 0;
            if (in.free_bytes >= headroom + cfg.later_bytes) {
                res.ok = true;
                return res;
            }
            res.why = "the buffer fits but leaves less than the headroom free";
        } else {
            in.free_bytes      = fail.free_bytes;
            in.need_bytes      = fail.need_bytes;
            in.force_min_bytes = cfg.force_min_bytes;
            res.why = "the prompt compute buffer does not fit";
        }
        if (res.reserves >= cfg.max_reserves) {
            accept_short(ok, ok);
            return res;
        }
        const size_t before = ops.cache_bytes();
        if (before == 0) {
            res.why = "no cache left to cut";
            accept_short(ok, ok);
            return res;
        }
        in.cache_bytes = before;
        const auto plan = llama_moe_cache_boot_fit(in);
        const size_t actual = ops.rebuild(plan.new_cache_bytes);
        if (actual >= before) {
            res.why = "the rebuilt cache did not shrink";
            accept_short(false, ok); // the rebuild freed the scheduler: reserve once more (if the last reserve worked)
            return res;
        }
        res.shrinks++;
        if (ops.on_shrunk) {
            ops.on_shrunk(before, plan.new_cache_bytes, actual, ok ? llama_moe_boot_fail{ 0, in.free_bytes, headroom } : fail);
        }
    }
}

std::vector<size_t> llama_moe_cache_plan_explicit_budgets(
        const std::vector<llama_moe_cache_dev_explicit_input> & devs,
        size_t total_budget,
        size_t slack_bytes) {
    const size_t n = devs.size();
    std::vector<size_t> out(n, 0);
    if (n == 0 || total_budget == 0) {
        return out;
    }

    std::vector<size_t> caps(n, 0);
    std::vector<double> weights(n, 0.0);
    double wsum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (devs[i].host_bytes == 0) {
            continue;
        }
        size_t cap = devs[i].host_bytes <= SIZE_MAX - slack_bytes ? devs[i].host_bytes + slack_bytes : SIZE_MAX;
        if (devs[i].free_bytes > 0) {
            cap = std::min(cap, devs[i].free_bytes);
        }
        caps[i] = cap;
        if (cap > 0 && devs[i].split > 0.0 && std::isfinite(devs[i].split)) {
            weights[i] = devs[i].split;
            wsum += weights[i];
        }
    }
    if (wsum <= 0.0) {
        for (size_t i = 0; i < n; ++i) {
            if (caps[i] > 0) {
                weights[i] = 1.0;
                wsum += 1.0;
            }
        }
    }
    if (wsum <= 0.0) {
        return out;
    }

    // Water-fill proportional shares across uncapped devices; if any device saturates its cap,
    // lock it at its cap and redistribute the remaining budget to devices that still have headroom.
    std::vector<uint8_t> done(n, 0);
    size_t remaining = total_budget;
    for (size_t iter = 0; iter < n && remaining > 0; ++iter) {
        double active_w = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (!done[i] && weights[i] > 0.0 && out[i] < caps[i]) {
                active_w += weights[i];
            }
        }
        if (active_w <= 0.0) {
            break;
        }
        bool any_capped = false;
        size_t capped_used = 0;
        for (size_t i = 0; i < n; ++i) {
            if (done[i] || weights[i] <= 0.0 || out[i] >= caps[i]) {
                continue;
            }
            const size_t share = (size_t) ((double) remaining * (weights[i] / active_w));
            const size_t room  = caps[i] - out[i];
            if (share >= room) {
                out[i]       = caps[i];
                done[i]      = 1;
                capped_used += room;
                any_capped   = true;
            }
        }
        if (any_capped) {
            remaining = remaining > capped_used ? remaining - capped_used : 0;
            continue;
        }
        for (size_t i = 0; i < n; ++i) {
            if (done[i] || weights[i] <= 0.0 || out[i] >= caps[i]) {
                continue;
            }
            const size_t share = (size_t) ((double) remaining * (weights[i] / active_w));
            out[i] += std::min(share, caps[i] - out[i]);
        }
        break;
    }
    return out;
}

int llama_moe_ssd_skip_select(
        const float   * weights,
        const uint8_t * fast,
        int             n_used,
        float           budget,
        int             rank_floor,
        uint8_t       * drop,
        const uint8_t * prior_drop) {
    if (!weights || !fast || !drop || n_used <= 0) {
        return 0;
    }
    for (int j = 0; j < n_used; ++j) {
        drop[j] = 0;
    }
    if (budget <= 0.0f || rank_floor >= n_used) {
        return 0;
    }
    const int floor_clamped = std::max(1, rank_floor);
    if (floor_clamped >= n_used) {
        return 0;
    }
    int order[64];
    const int n = std::min(n_used, 64);
    double total = 0.0;
    double dropped_mass = 0.0;
    for (int j = 0; j < n; ++j) {
        order[j] = j;
        if (weights[j] > 0.0f) {
            total += (double) weights[j];
            if (prior_drop && prior_drop[j]) {
                dropped_mass += (double) weights[j];
            }
        }
    }
    if (total <= 0.0) {
        return 0;
    }
    // Sort descending by original router weight (ties preserve original rank index).
    std::sort(order, order + n, [&](int a, int b) {
        return weights[a] != weights[b] ? weights[a] > weights[b] : a < b;
    });
    const double max_drop = (double) budget * total + 1e-12 * total;
    int n_dropped = 0;
    // Walk lowest-weight tail ranks [n-1 .. floor_clamped]; top [0 .. floor_clamped-1] are always protected.
    for (int r = n - 1; r >= floor_clamped; --r) {
        const int idx = order[r];
        if (fast[idx] || (prior_drop && prior_drop[idx])) {
            continue;
        }
        const double w = weights[idx] > 0.0f ? (double) weights[idx] : 0.0;
        if (dropped_mass + w <= max_drop) {
            drop[idx] = 1;
            dropped_mass += w;
            n_dropped++;
        }
    }
    return n_dropped;
}

int llama_moe_ssd_skip_reconcile_and_weights(
        const int32_t * ids,
        const float   * weights,
        const uint8_t * fast,
        int             n_tokens,
        int             n_used,
        float           budget,
        int             rank_floor,
        bool            renorm,
        uint8_t       * drop,
        float         * out_weights,
        const uint8_t * prior_drop) {
    if (!ids || !weights || !fast || !drop || !out_weights || n_tokens <= 0 || n_used <= 0) {
        return 0;
    }
    const int total_routes = n_tokens * n_used;
    int n_dropped = 0;
    for (int t = 0; t < n_tokens; ++t) {
        n_dropped += llama_moe_ssd_skip_select(
                weights + t * n_used,
                fast    + t * n_used,
                n_used, budget, rank_floor,
                drop    + t * n_used,
                prior_drop ? prior_drop + t * n_used : nullptr);
    }
    if (n_dropped > 0 && n_tokens > 1) {
        // Multi-token decode: if any other token in the batch keeps expert e, un-drop e everywhere (zero extra SSD I/O).
        for (int i = 0; i < total_routes; ++i) {
            if (!drop[i]) {
                continue;
            }
            const int32_t e = ids[i];
            if (e < 0) {
                continue;
            }
            for (int j = 0; j < total_routes; ++j) {
                if (!drop[j] && ids[j] == e) {
                    drop[i] = 0;
                    n_dropped--;
                    break;
                }
            }
        }
    }
    for (int t = 0; t < n_tokens; ++t) {
        const int base = t * n_used;
        double total_w = 0.0;
        double kept_w  = 0.0;
        bool any_tok_drop = false;
        for (int k = 0; k < n_used; ++k) {
            const double w = (double) weights[base + k];
            total_w += w;
            const bool is_dropped = drop[base + k] != 0 || (prior_drop != nullptr && prior_drop[base + k] != 0);
            if (is_dropped) {
                any_tok_drop = true;
            } else {
                kept_w += w;
            }
        }
        const float scale = (any_tok_drop && renorm && kept_w > 0.0) ? (float) (total_w / kept_w) : 1.0f;
        for (int k = 0; k < n_used; ++k) {
            const bool is_dropped = drop[base + k] != 0 || (prior_drop != nullptr && prior_drop[base + k] != 0);
            out_weights[base + k] = is_dropped ? 0.0f : weights[base + k] * scale;
        }
    }
    return n_dropped;
}
