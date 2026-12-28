#include "llama-moe-og-cpu-split.h"
#include "llama-moe-og-cpu-kernels.h"

#include "llama-impl.h"
#include "ggml-aif25v3.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/prctl.h>
#include <time.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

using clk = std::chrono::steady_clock;

static inline int env_int(const char * name, int def, int lo, int hi) {
    const char * v = std::getenv(name);
    if (!v || !*v) {
        return def;
    }
    return std::max(lo, std::min(hi, std::atoi(v)));
}

static inline float env_float(const char * name, float def, float lo, float hi) {
    const char * v = std::getenv(name);
    if (!v || !*v) {
        return def;
    }
    return std::max(lo, std::min(hi, (float) std::atof(v)));
}

static inline bool is_env_legacy_str(const char * v) {
    if (!v || !*v) {
        return false;
    }
    std::string s(v);
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s == "legacy";
}

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

static inline int ctz64_u(uint64_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (int) idx;
#else
    return __builtin_ctzll(x);
#endif
}

enum cs_layer_fmt {
    CS_FMT_MXFP4  = 0,
    CS_FMT_AIF25  = 1,
    CS_FMT_Q4_K   = 2,
    CS_FMT_IQ4_XS = 3,
    CS_FMT_COUNT  = 4,
};

// Number of lowest physical cores kept free of pool workers. By default 2 when >= 4 cores are available
// (server/CUDA submit + ONEGRAPH doorbell), so spinning CPU-split workers never starve host dispatch or MTP drafting.
static size_t reserved_leaders(size_t n_leaders, int reserve_cores) {
    if (reserve_cores >= 0) {
        return n_leaders > (size_t) reserve_cores ? (size_t) reserve_cores : 0;
    }
    return n_leaders >= 4 ? 2 : (n_leaders >= 3 ? 1 : 0);
}

static int reserve_cores_env() {
    return std::getenv("GGML_MOE_CPU_SPLIT_RESERVE_CORES") ? env_int("GGML_MOE_CPU_SPLIT_RESERVE_CORES", 0, 0, 16) : -1;
}

// Discover physical core leaders within the process CPU affinity mask (Linux sysfs; Windows: the caller's processor group).
// Ordered highest physical core ID first so low cores (OS/CUDA submit) are picked last when using fewer than all cores.
static std::vector<int> discover_pool_cpus(bool smt, bool all_cores, int reserve_cores = -1) {
    std::vector<int> avail;
    (void) all_cores;
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    const bool have_aff = sched_getaffinity(0, sizeof(allowed), &allowed) == 0;
    const int hw_n      = (int) std::thread::hardware_concurrency();
    const int scan_n    = have_aff ? CPU_SETSIZE : std::min(hw_n, CPU_SETSIZE);
    std::set<std::pair<int, int>> seen;
    std::vector<int> leaders;
    std::vector<int> allowed_list;
    bool topo_ok = true;
    for (int c = 0; c < scan_n; ++c) {
        if (have_aff && !CPU_ISSET(c, &allowed)) {
            continue;
        }
        allowed_list.push_back(c);
        if (!topo_ok) {
            continue;
        }
        int core = -1, pkg = 0;
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        if (FILE * f = std::fopen((base + "core_id").c_str(), "r")) {
            if (std::fscanf(f, "%d", &core) != 1) { core = -1; }
            std::fclose(f);
        }
        if (FILE * f = std::fopen((base + "physical_package_id").c_str(), "r")) {
            if (std::fscanf(f, "%d", &pkg) != 1) { pkg = 0; }
            std::fclose(f);
        }
        if (core < 0) {
            topo_ok = false;
            leaders.clear();
            continue;
        }
        if (seen.insert({ pkg, core }).second) {
            leaders.push_back(c);
        }
    }
    if (leaders.empty() && !allowed_list.empty()) {
        leaders = allowed_list;
    }

    const size_t skip_n = reserved_leaders(leaders.size(), reserve_cores);
    for (size_t i = leaders.size(); i-- > skip_n;) {
        avail.push_back(leaders[i]);
    }
    if (smt && !avail.empty()) {
        const size_t n_lead = avail.size();
        for (size_t i = 0; i < n_lead; ++i) {
            const std::string fn = "/sys/devices/system/cpu/cpu" + std::to_string(avail[i]) + "/topology/thread_siblings_list";
            FILE * f = std::fopen(fn.c_str(), "r");
            if (!f) { continue; }
            char buf[128] = {};
            if (!std::fgets(buf, sizeof(buf), f)) { buf[0] = 0; }
            std::fclose(f);
            for (char * c = buf; *c;) {
                if (*c < '0' || *c > '9') { ++c; continue; }
                const int lo = (int) std::strtol(c, &c, 10);
                int hi = lo;
                if (*c == '-') { ++c; hi = (int) std::strtol(c, &c, 10); }
                for (int v = lo; v <= hi; ++v) {
                    if (v != avail[i] && (!have_aff || (v >= 0 && v < CPU_SETSIZE && CPU_ISSET(v, &allowed))) &&
                            std::find(avail.begin(), avail.end(), v) == avail.end()) {
                        avail.push_back(v);
                    }
                }
            }
        }
    }
#elif defined(_WIN32)
    // Cores of the calling thread's processor group only; a cpu id is group*64 + bit (see pin_this_thread).
    // A process affinity spanning several groups reports 0, then the thread's own group affinity is the filter.
    GROUP_AFFINITY cur;
    ZeroMemory(&cur, sizeof(cur));
    if (!GetThreadGroupAffinity(GetCurrentThread(), &cur)) {
        cur.Group = 0;
        cur.Mask  = 0;
    }
    DWORD_PTR proc_mask = 0;
    DWORD_PTR sys_mask  = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask)) {
        proc_mask = 0;
    }
    const unsigned long long allow = proc_mask != 0 ? (unsigned long long) proc_mask : (unsigned long long) cur.Mask;
    std::vector<unsigned long long> cores; // logical cpus of each physical core, ordered by lowest cpu
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len);
    if (len && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
        for (DWORD off = 0; off < len;) {
            const auto * e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *) (buf.data() + off);
            if (e->Relationship == RelationProcessorCore && e->Processor.GroupMask[0].Group == cur.Group) {
                unsigned long long m = (unsigned long long) e->Processor.GroupMask[0].Mask;
                if (allow != 0) {
                    m &= allow;
                }
                if (m != 0) {
                    cores.push_back(m);
                }
            }
            off += e->Size;
        }
    }
    const auto low_bit = [](unsigned long long m) { return m & (~m + 1ull); };
    std::sort(cores.begin(), cores.end(), [&](unsigned long long a, unsigned long long b) { return low_bit(a) < low_bit(b); });
    const auto bit_index = [&](unsigned long long b) {
        int i = 0;
        while (b > 1ull) {
            b >>= 1;
            ++i;
        }
        return 64 * (int) cur.Group + i;
    };

    const size_t skip_n = reserved_leaders(cores.size(), reserve_cores);
    std::vector<unsigned long long> picked;
    for (size_t i = cores.size(); i-- > skip_n;) {
        avail.push_back(bit_index(low_bit(cores[i])));
        picked.push_back(cores[i]);
    }
    if (smt) {
        for (unsigned long long m : picked) {
            for (unsigned long long rest = m & (m - 1ull); rest != 0; rest &= rest - 1ull) {
                avail.push_back(bit_index(low_bit(rest)));
            }
        }
    }
#else
    (void) smt;
    (void) reserve_cores;
#endif
    return avail;
}

static void pin_this_thread(int cpu) {
#if defined(__linux__)
    if (cpu < 0 || cpu >= CPU_SETSIZE) { return; }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#elif defined(_WIN32)
    if (cpu < 0 || cpu % 64 >= (int) (8 * sizeof(KAFFINITY))) { return; }
    GROUP_AFFINITY ga;
    ZeroMemory(&ga, sizeof(ga));
    ga.Group = (WORD) (cpu / 64);
    ga.Mask  = (KAFFINITY) 1 << (cpu % 64);
    (void) SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr);
#else
    (void) cpu;
#endif
}

struct layer_desc {
    bool         ok         = false;
    bool         has_gate   = false;
    cs_layer_fmt fmt        = CS_FMT_MXFP4;
    ggml_type    type       = GGML_TYPE_COUNT;
    int64_t      K1         = 0;   // input / latent dim (e.g. 768)
    int64_t      F          = 0;   // expert intermediate dim (e.g. 4096)
    int64_t      n_expert   = 0;
    size_t       gt_rb      = 0;
    size_t       up_rb      = 0;
    size_t       dn_rb      = 0;
    size_t       gt_eb      = 0;
    size_t       up_eb      = 0;
    size_t       dn_eb      = 0;
    size_t       exp_bytes  = 0;   // total bytes for 1 expert (gate + up + down)
    const char * gt_base    = nullptr;
    const char * up_base    = nullptr;
    const char * dn_base    = nullptr;
    float        relu_clamp = 16.0f;
};

static constexpr size_t Q_CAP = 32; // SPSC queue capacity (power of 2)

static inline int up_span_for_layer(const layer_desc & L) {
    switch (L.fmt) {
        case CS_FMT_MXFP4:  return 64;
        case CS_FMT_AIF25:  return ggml_aif25_v3_span(L.type);
        case CS_FMT_Q4_K:
        case CS_FMT_IQ4_XS: return 256;
        default:            return 64;
    }
}

} // namespace

struct llama_moe_og_cpu_pool::impl {
    std::vector<layer_desc> layers;
    bool running = false;
    std::atomic<bool> stop{false};

    int threads      = 12;
    int spin_us      = 50000;
    int max_exp      = GGML_MOE_OG_CS_MAX_EXPERTS;
    int max_route    = GGML_MOE_OG_CS_MAX_ROUTES;
    int max_r_per_e  = GGML_MOE_OG_CS_MAX_TOKENS;
    int min_misses_v = 2;
    int buckets_mode = 0; // 0 = all, 1 = cold (AIF25_V3) only, 2 = hot (MXFP4) only

    llama_moe_cs_isa isa_fmt[CS_FMT_COUNT] = {
        LLAMA_MOE_CS_ISA_SCALAR,
        LLAMA_MOE_CS_ISA_SCALAR,
        LLAMA_MOE_CS_ISA_SCALAR,
        LLAMA_MOE_CS_ISA_SCALAR,
    };

    bool adapt_on    = true;
    bool first_on    = false;
    bool admit2_on   = true;
    bool expjob_on   = false;
    bool flow_on     = true;  // 1-barrier up/gate -> down work-stealing pipeline
    bool skip_zero   = true;
    float overlap_us = 160.0f;
    float floor_us   = 100.0f;
    float gbps       = 20.0f;

    // Probed / adapted CPU cost in us per expert (for 1 route) and marginal per extra route
    std::atomic<float> cpu_base_us[CS_FMT_COUNT]  = { 60.0f, 60.0f, 70.0f, 70.0f };
    std::atomic<float> cpu_route_us[CS_FMT_COUNT] = { 12.0f, 12.0f, 15.0f, 15.0f };
    float fixed_us = 6.0f;

    // Per-layer 2-hit shadow filter for ADMIT2=1
    std::vector<uint32_t> seen_stamp;
    std::vector<uint32_t> layer_tick;
    uint32_t              admit2_win = 32;

    // SPSC ring queue (ONEGRAPH worker -> pool leader)
    llama_moe_og_cs_job               q[Q_CAP];
    alignas(64) std::atomic<uint64_t> q_head{0};
    alignas(64) std::atomic<uint64_t> q_tail{0};

    // Active job state shared across pool workers
    llama_moe_og_cs_job cur_job;
    const layer_desc *  cur_layer = nullptr;
    int                 n_tok_uniq = 0;
    int                 tok_list[GGML_MOE_OG_CS_MAX_TOKENS] = {};
    int                 tok_slot[GGML_MOE_OG_CS_MAX_TOKENS] = {};
    int                 exp_ord[GGML_MOE_OG_CS_MAX_EXPERTS] = {};

    static constexpr int64_t MAX_F     = 8192;
    static constexpr int     MAX_SPANS = MAX_F / 256; // 32

    // Quantized input rows (per unique token, contiguous SoA)
    std::vector<int8_t>               xq_mxfp4;   // [8][MAX_K1]
    std::vector<float>                xd_mxfp4;   // [8][MAX_K1/32]
    std::vector<int8_t>               xq_aif25;   // [8][MAX_K1]
    std::vector<float>                xd_aif25;   // [8][MAX_K1/128]
    std::vector<float>                xs_aif25;   // [8][MAX_K1/128]
    std::vector<llama_moe_cs_q8k_blk> xq_q8k;     // [8][MAX_K1/256]

    // Quantized hidden rows (per route in job)
    std::vector<int8_t>               hq_mxfp4;   // [80][MAX_F]
    std::vector<float>                hd_mxfp4;   // [80][MAX_F/32]
    std::vector<int8_t>               hq_aif25;   // [80][MAX_F]
    std::vector<float>                hd_aif25;   // [80][MAX_F/128]
    std::vector<float>                hs_aif25;   // [80][MAX_F/128]
    std::vector<llama_moe_cs_q8k_blk> hq_q8k;     // [80][MAX_F/256]

    // Intermediate activated FP32 hidden buffer, used when sub-span splitting is active (n_exp <= 2)
    // and for experts that take the sparse down path (raw FP32 h, no Q8_0)
    std::vector<float>                up_f_buf;   // [80][MAX_F]

    // Sparse ReLU^2 down: per-expert channel-major plane views built lazily on a background thread.
    // view[e] is published once with release and never changes until teardown.
    struct sd_layer_state {
        std::unique_ptr<std::atomic<const uint8_t *>[]> view;
        std::vector<uint8_t>                             misses; // leader thread only
    };
    bool                              sd_on      = false;
    size_t                            sd_cap     = 0;
    std::atomic<size_t>               sd_used{0}; // reserved bytes, written by the leader thread only
    std::atomic<bool>                 sd_armed{false};
    std::vector<sd_layer_state>       sd_layers;
    std::mutex                        sd_mu;
    std::condition_variable           sd_cv;
    std::deque<std::pair<int, int>>   sd_req;
    std::vector<uint8_t *>            sd_owned;
    bool                              sd_stop = false;
    std::thread                       sd_thread;

    // Per-job sparse down state (indexed by expert index ei / chunk first route q0)
    const uint8_t *                   sd_view[GGML_MOE_OG_CS_MAX_EXPERTS] = {};
    alignas(64) std::atomic<int>      sd_state[GGML_MOE_OG_CS_MAX_EXPERTS];
    int                               sd_np[GGML_MOE_OG_CS_MAX_ROUTES] = {};
    std::vector<uint16_t>             sd_pairs; // [80][MAX_F/2]

    std::atomic<uint64_t> st_sd_built{0};
    std::atomic<uint64_t> st_sd_sparse{0};
    std::atomic<uint64_t> st_sd_dense{0};
    std::atomic<uint64_t> st_sd_pairs{0};

    // Worker pool synchronization
    alignas(64) std::atomic<uint64_t> gen{0};
    alignas(64) std::atomic<int>      next_up{0};
    alignas(64) std::atomic<int>      next_dn{0};
    alignas(64) std::atomic<uint64_t> fin_up{0};
    alignas(64) std::atomic<uint64_t> fin_dn{0};

    // 1-barrier up/gate -> down flow state (single launch per job)
    bool                              flow_split_span = false;
    int                               flow_up_tile    = 64;
    int                               flow_bu         = 0; // up tasks per expert
    int                               flow_bd         = 0; // down tasks per expert
    int                               flow_n_spans    = 0; // 256-row spans per expert when split_span
    alignas(64) std::atomic<uint64_t> ready_mask{0};
    alignas(64) std::atomic<int>      dn_left{0};
    alignas(64) std::atomic<int>      up_rem[GGML_MOE_OG_CS_MAX_EXPERTS];
    alignas(64) std::atomic<int>      dn_next[GGML_MOE_OG_CS_MAX_EXPERTS];
    alignas(64) std::atomic<int>      span_rem[2 * MAX_SPANS]; // used only when flow_split_span (n_exp <= 2)

    alignas(64) std::atomic<int>      sleepers{0};
    alignas(64) std::atomic<int>      workers_ready{0};
    std::mutex                        sleep_mu;
    std::condition_variable           sleep_cv;
    std::vector<std::thread>          workers;

    // Telemetry
    std::atomic<uint64_t> st_jobs{0};
    std::atomic<uint64_t> st_exp_fmt[CS_FMT_COUNT]    = { 0, 0, 0, 0 };
    std::atomic<uint64_t> st_jobs_fmt[CS_FMT_COUNT]   = { 0, 0, 0, 0 };
    std::atomic<uint64_t> st_busy_ns_fmt[CS_FMT_COUNT] = { 0, 0, 0, 0 };
    std::atomic<uint64_t> st_routes{0};
    std::atomic<uint64_t> st_busy_ns{0};

    ~impl() {
        sd_shutdown();
    }

    void alloc_scratch() {
        const size_t k_blk = GGML_MOE_OG_CS_MAX_EMBD / 32;
        const size_t k_ch  = GGML_MOE_OG_CS_MAX_EMBD / 128;
        const size_t k_q8k = GGML_MOE_OG_CS_MAX_EMBD / 256;
        const size_t f_blk = MAX_F / 32;
        const size_t f_ch  = MAX_F / 128;
        const size_t f_q8k = MAX_F / 256;

        xq_mxfp4.assign(GGML_MOE_OG_CS_MAX_TOKENS * GGML_MOE_OG_CS_MAX_EMBD, 0);
        xd_mxfp4.assign(GGML_MOE_OG_CS_MAX_TOKENS * k_blk, 0.0f);
        xq_aif25.assign(GGML_MOE_OG_CS_MAX_TOKENS * GGML_MOE_OG_CS_MAX_EMBD, 0);
        xd_aif25.assign(GGML_MOE_OG_CS_MAX_TOKENS * k_ch, 0.0f);
        xs_aif25.assign(GGML_MOE_OG_CS_MAX_TOKENS * k_ch, 0.0f);
        xq_q8k.assign(GGML_MOE_OG_CS_MAX_TOKENS * k_q8k, {});

        hq_mxfp4.assign(GGML_MOE_OG_CS_MAX_ROUTES * MAX_F, 0);
        hd_mxfp4.assign(GGML_MOE_OG_CS_MAX_ROUTES * f_blk, 0.0f);
        hq_aif25.assign(GGML_MOE_OG_CS_MAX_ROUTES * MAX_F, 0);
        hd_aif25.assign(GGML_MOE_OG_CS_MAX_ROUTES * f_ch, 0.0f);
        hs_aif25.assign(GGML_MOE_OG_CS_MAX_ROUTES * f_ch, 0.0f);
        hq_q8k.assign(GGML_MOE_OG_CS_MAX_ROUTES * f_q8k, {});

        up_f_buf.assign(GGML_MOE_OG_CS_MAX_ROUTES * MAX_F, 0.0f);
        if (sd_on) {
            sd_pairs.assign(GGML_MOE_OG_CS_MAX_ROUTES * (MAX_F / 2), 0);
        }
    }

    static bool sd_layer_eligible(const layer_desc & L) {
        return L.ok && L.fmt == CS_FMT_MXFP4 && !L.has_gate && L.F % 32 == 0;
    }

    void sd_builder_loop() {
#if defined(__linux__)
        sched_param sp = {};
        (void) pthread_setschedparam(pthread_self(), SCHED_IDLE, &sp);
#endif
        for (;;) {
            std::pair<int, int> rq;
            {
                std::unique_lock<std::mutex> lk(sd_mu);
                sd_cv.wait(lk, [&] { return sd_stop || !sd_req.empty(); });
                if (sd_stop) { return; }
                rq = sd_req.front();
                sd_req.pop_front();
            }
            const layer_desc & L = layers[rq.first];
            const size_t nb = llama_moe_cs_plane_view_nbytes(false, L.K1, L.F);
            uint8_t * buf = static_cast<uint8_t *>(::operator new(nb, std::align_val_t(64), std::nothrow));
            if (!buf) { continue; }
            llama_moe_cs_plane_view_build_mxfp4(
                isa_fmt[CS_FMT_MXFP4], L.dn_base + (size_t) rq.second * L.dn_eb, L.dn_rb, L.K1, L.F, buf);
            {
                std::lock_guard<std::mutex> lk(sd_mu);
                sd_owned.push_back(buf);
            }
            sd_layers[rq.first].view[rq.second].store(buf, std::memory_order_release);
            st_sd_built.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void sd_shutdown() {
        {
            std::lock_guard<std::mutex> lk(sd_mu);
            sd_stop = true;
        }
        sd_cv.notify_all();
        if (sd_thread.joinable()) { sd_thread.join(); }
        for (uint8_t * p : sd_owned) {
            ::operator delete(p, std::align_val_t(64));
        }
        sd_owned.clear();
    }

    // Leader thread: pick up ready plane views for this job and request a build on the 2nd miss.
    void sd_prepare_job() {
        const layer_desc & L = *cur_layer;
        bool any = false;
        for (int ei = 0; ei < cur_job.n_exp; ++ei) { sd_view[ei] = nullptr; }
        if (!sd_armed.load(std::memory_order_acquire) || !sd_layer_eligible(L)) { return; }
        sd_layer_state & S = sd_layers[cur_job.layer];
        if (!S.view) { return; }
        const size_t nb = llama_moe_cs_plane_view_nbytes(false, L.K1, L.F);
        for (int ei = 0; ei < cur_job.n_exp; ++ei) {
            const int e = cur_job.expert[ei];
            const uint8_t * v = S.view[e].load(std::memory_order_acquire);
            if (v) {
                sd_view[ei] = v;
                sd_state[ei].store(0, std::memory_order_relaxed);
                continue;
            }
            if (S.misses[e] < 255) { ++S.misses[e]; }
            if (S.misses[e] == 2 && sd_used.load(std::memory_order_relaxed) + nb <= sd_cap) {
                sd_used.fetch_add(nb, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(sd_mu);
                sd_req.emplace_back(cur_job.layer, e);
                any = true;
            }
        }
        if (any) { sd_cv.notify_one(); }
    }

    // Once per expert, after all of its up spans are done: collect active input pairs per route chunk and
    // pick the sparse plane kernel (n_pairs <= F/4) or quantize h to Q8_0 for the row-major kernel.
    void sd_finalize(int ei) {
        if (sd_state[ei].load(std::memory_order_acquire) == 2) { return; }
        int expect = 0;
        if (!sd_state[ei].compare_exchange_strong(expect, 1, std::memory_order_acq_rel)) {
            while (sd_state[ei].load(std::memory_order_acquire) != 2) { cpu_relax(); }
            return;
        }
        const layer_desc & L = *cur_layer;
        const llama_moe_cs_isa isa = isa_fmt[L.fmt];
        const int q_begin = cur_job.first[ei];
        const int q_end   = cur_job.first[ei + 1];
        for (int q0 = q_begin; q0 < q_end; q0 += LLAMA_MOE_CS_MAX_NT) {
            const int nt = std::min(LLAMA_MOE_CS_MAX_NT, q_end - q0);
            const float * hp[LLAMA_MOE_CS_MAX_NT];
            for (int t = 0; t < nt; ++t) { hp[t] = up_f_buf.data() + (size_t) (q0 + t) * MAX_F; }
            const int np = llama_moe_cs_scan_active_pairs(isa, nt, hp, L.F, sd_pairs.data() + (size_t) q0 * (MAX_F / 2));
            if (np <= L.F / 4) {
                sd_np[q0] = np;
                st_sd_sparse.fetch_add(1, std::memory_order_relaxed);
                st_sd_pairs.fetch_add((uint64_t) np, std::memory_order_relaxed);
            } else {
                sd_np[q0] = -1;
                for (int t = 0; t < nt; ++t) {
                    quant_hidden_span(L, q0 + t, 0, (int) L.F, hp[t]);
                }
                st_sd_dense.fetch_add(1, std::memory_order_relaxed);
            }
        }
        sd_state[ei].store(2, std::memory_order_release);
    }

    // Compute raw up (and optional gate) projections for rows [r0, r1), apply activation, and write into `dst_h[t][0..nr-1]`.
    void compute_up_act_tile(
            const layer_desc & L, int e, int q0, int nt, int64_t r0, int64_t r1,
            float * const * dst_h) {
        const int64_t nr = r1 - r0;
        const llama_moe_cs_isa isa = isa_fmt[L.fmt];
        alignas(64) float gbuf[LLAMA_MOE_CS_MAX_NT][256];
        float * gp[LLAMA_MOE_CS_MAX_NT];
        for (int t = 0; t < nt; ++t) { gp[t] = gbuf[t]; }

        if (L.fmt == CS_FMT_MXFP4) {
            const char * w_up = L.up_base + (size_t) e * L.up_eb;
            const char * w_gt = L.has_gate ? (L.gt_base + (size_t) e * L.gt_eb) : nullptr;
            const size_t k_blk = GGML_MOE_OG_CS_MAX_EMBD / 32;
            const int8_t * yqp[LLAMA_MOE_CS_MAX_NT];
            const float *  ydf[LLAMA_MOE_CS_MAX_NT];
            for (int t = 0; t < nt; ++t) {
                const int tok = cur_job.tok_of[q0 + t];
                const int ti  = (tok >= 0 && tok < GGML_MOE_OG_CS_MAX_TOKENS) ? tok_slot[tok] : -1;
                if (ti < 0) { return; }
                yqp[t] = xq_mxfp4.data() + (size_t) ti * GGML_MOE_OG_CS_MAX_EMBD;
                ydf[t] = xd_mxfp4.data() + (size_t) ti * k_blk;
            }
            const float * e8m0 = llama_moe_cs_e8m0_half_lut();
            llama_moe_cs_dot_mxfp4(isa, w_up, L.up_rb, r0, r1, L.K1, nt, yqp, ydf, e8m0, dst_h, false);
            if (w_gt) {
                llama_moe_cs_dot_mxfp4(isa, w_gt, L.gt_rb, r0, r1, L.K1, nt, yqp, ydf, e8m0, gp, false);
            }
        } else if (L.fmt == CS_FMT_AIF25) {
            const uint8_t * w_up = (const uint8_t *) (L.up_base + (size_t) e * L.up_eb);
            const uint8_t * w_gt = L.has_gate ? (const uint8_t *) (L.gt_base + (size_t) e * L.gt_eb) : nullptr;
            const size_t slab_b  = ggml_aif25_v3_slab_nbytes(L.type, L.K1);
            const size_t k_ch    = GGML_MOE_OG_CS_MAX_EMBD / 128;
            const int span       = ggml_aif25_v3_span(L.type);
            const int8_t * xqp[LLAMA_MOE_CS_MAX_NT];
            const float *  xdp[LLAMA_MOE_CS_MAX_NT];
            const float *  xsp[LLAMA_MOE_CS_MAX_NT];
            for (int t = 0; t < nt; ++t) {
                const int tok = cur_job.tok_of[q0 + t];
                const int ti  = (tok >= 0 && tok < GGML_MOE_OG_CS_MAX_TOKENS) ? tok_slot[tok] : -1;
                if (ti < 0) { return; }
                xqp[t] = xq_aif25.data() + (size_t) ti * GGML_MOE_OG_CS_MAX_EMBD;
                xdp[t] = xd_aif25.data() + (size_t) ti * k_ch;
                xsp[t] = xs_aif25.data() + (size_t) ti * k_ch;
            }
            for (int64_t r = r0; r < r1; r += AIF25_V3_SLAB_ROWS) {
                float * op[LLAMA_MOE_CS_MAX_NT];
                for (int t = 0; t < nt; ++t) { op[t] = dst_h[t] + (r - r0); }
                const size_t off = (size_t) (r / AIF25_V3_SLAB_ROWS) * slab_b;
                llama_moe_cs_dot_aif25(isa, span, w_up + off, L.K1, nt, xqp, xdp, xsp, op, false);
                if (w_gt) {
                    float * gop[LLAMA_MOE_CS_MAX_NT];
                    for (int t = 0; t < nt; ++t) { gop[t] = gbuf[t] + (r - r0); }
                    llama_moe_cs_dot_aif25(isa, span, w_gt + off, L.K1, nt, xqp, xdp, xsp, gop, false);
                }
            }
        } else {
            // Q4_K or IQ4_XS
            const char * w_up = L.up_base + (size_t) e * L.up_eb;
            const char * w_gt = L.has_gate ? (L.gt_base + (size_t) e * L.gt_eb) : nullptr;
            const size_t k_q8k = GGML_MOE_OG_CS_MAX_EMBD / 256;
            const llama_moe_cs_q8k_blk * yp[LLAMA_MOE_CS_MAX_NT];
            for (int t = 0; t < nt; ++t) {
                const int tok = cur_job.tok_of[q0 + t];
                const int ti  = (tok >= 0 && tok < GGML_MOE_OG_CS_MAX_TOKENS) ? tok_slot[tok] : -1;
                if (ti < 0) { return; }
                yp[t] = xq_q8k.data() + (size_t) ti * k_q8k;
            }
            if (L.fmt == CS_FMT_Q4_K) {
                llama_moe_cs_dot_q4_k(isa, w_up, L.up_rb, r0, r1, L.K1, nt, yp, dst_h, false);
                if (w_gt) {
                    llama_moe_cs_dot_q4_k(isa, w_gt, L.gt_rb, r0, r1, L.K1, nt, yp, gp, false);
                }
            } else {
                llama_moe_cs_dot_iq4_xs(isa, w_up, L.up_rb, r0, r1, L.K1, nt, yp, dst_h, false);
                if (w_gt) {
                    llama_moe_cs_dot_iq4_xs(isa, w_gt, L.gt_rb, r0, r1, L.K1, nt, yp, gp, false);
                }
            }
        }

        if (L.has_gate) {
            for (int t = 0; t < nt; ++t) {
                llama_moe_cs_act_swiglu(gbuf[t], dst_h[t], dst_h[t], nr);
            }
        } else {
            for (int t = 0; t < nt; ++t) {
                llama_moe_cs_act_relu2_clamp(dst_h[t], nr, L.relu_clamp);
            }
        }
    }

    // Quantize one completed activation tile [r0, r0 + span) for one route into the hidden scratch.
    void quant_hidden_span(const layer_desc & L, int route, int64_t r0, int span, const float * h_src) {
        const llama_moe_cs_isa isa = isa_fmt[L.fmt];
        if (L.fmt == CS_FMT_MXFP4) {
            const size_t f_blk = MAX_F / 32;
            llama_moe_cs_quant_q8_0(
                isa, h_src,
                hq_mxfp4.data() + (size_t) route * MAX_F + (size_t) r0,
                hd_mxfp4.data() + (size_t) route * f_blk + (size_t) (r0 / 32),
                span);
        } else if (L.fmt == CS_FMT_AIF25) {
            const size_t f_ch = MAX_F / 128;
            const int sc_n    = span / 128;
            const int bi      = (int) (r0 / span);
            llama_moe_cs_aif25_prep(
                isa, span, h_src, span,
                hq_aif25.data() + (size_t) route * MAX_F + (size_t) r0,
                hd_aif25.data() + (size_t) route * f_ch  + (size_t) bi * sc_n,
                hs_aif25.data() + (size_t) route * f_ch  + (size_t) bi * sc_n);
        } else {
            const size_t f_q8k = MAX_F / 256;
            llama_moe_cs_quant_q8_k(
                isa, h_src,
                hq_q8k.data() + (size_t) route * f_q8k + (size_t) (r0 / 256),
                span);
        }
    }

    // Standard full-span up task: compute up (+ optional gate+SwiGLU / clamped ReLU^2) + quantize in L1d.
    void run_up_span(int ei, int bi) {
        const layer_desc & L = *cur_layer;
        const int span       = up_span_for_layer(L);
        const int64_t r0     = (int64_t) bi * span;
        const int64_t r1     = r0 + span;
        const int e          = cur_job.expert[ei];
        const int q_begin    = cur_job.first[ei];
        const int q_end      = cur_job.first[ei + 1];

        for (int q0 = q_begin; q0 < q_end; q0 += LLAMA_MOE_CS_MAX_NT) {
            const int nt = std::min(LLAMA_MOE_CS_MAX_NT, q_end - q0);
            alignas(64) float hbuf[LLAMA_MOE_CS_MAX_NT][256];
            float * hp[LLAMA_MOE_CS_MAX_NT];
            if (sd_view[ei]) {
                for (int t = 0; t < nt; ++t) { hp[t] = up_f_buf.data() + (size_t) (q0 + t) * MAX_F + (size_t) r0; }
                compute_up_act_tile(L, e, q0, nt, r0, r1, hp);
                continue;
            }
            for (int t = 0; t < nt; ++t) { hp[t] = hbuf[t]; }
            compute_up_act_tile(L, e, q0, nt, r0, r1, hp);
            for (int t = 0; t < nt; ++t) {
                quant_hidden_span(L, q0 + t, r0, span, hbuf[t]);
            }
        }
    }

    // Sub-span split up task (64 rows of a 256-row span) for small n_exp so all physical cores stay saturated.
    // Returns true if this call finished the 4th sub-tile and quantized the full 256-row span.
    bool run_up_subspan(int oi, int ei, int bi) {
        const layer_desc & L = *cur_layer;
        const int64_t r0     = (int64_t) bi * 64;
        const int64_t r1     = r0 + 64;
        const int e          = cur_job.expert[ei];
        const int q_begin    = cur_job.first[ei];
        const int q_end      = cur_job.first[ei + 1];

        for (int q0 = q_begin; q0 < q_end; q0 += LLAMA_MOE_CS_MAX_NT) {
            const int nt = std::min(LLAMA_MOE_CS_MAX_NT, q_end - q0);
            float * hp[LLAMA_MOE_CS_MAX_NT];
            for (int t = 0; t < nt; ++t) {
                hp[t] = up_f_buf.data() + (size_t) (q0 + t) * MAX_F + (size_t) r0;
            }
            compute_up_act_tile(L, e, q0, nt, r0, r1, hp);
        }

        const int sp = (int) (r0 >> 8);
        if (span_rem[oi * flow_n_spans + sp].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const int64_t sp_r0 = (int64_t) sp * 256;
            for (int route = q_begin; route < q_end; ++route) {
                quant_hidden_span(L, route, sp_r0, 256, up_f_buf.data() + (size_t) route * MAX_F + (size_t) sp_r0);
            }
            return true;
        }
        return false;
    }

    // Down projection for 16 output rows (1 slab) of expert index `ei`, writing directly to cs_slot->out.
    void run_dn_tile(int ei, int bi) {
        const layer_desc & L = *cur_layer;
        constexpr int tile_rows = 16;
        const int64_t r0        = (int64_t) bi * tile_rows;
        const int64_t r1        = r0 + tile_rows;
        const int e             = cur_job.expert[ei];
        const int q_begin       = cur_job.first[ei];
        const int q_end         = cur_job.first[ei + 1];
        float * out_base        = cur_job.slot->out;
        const llama_moe_cs_isa isa = isa_fmt[L.fmt];

        if (L.fmt == CS_FMT_MXFP4) {
            const char * w_exp = L.dn_base + (size_t) e * L.dn_eb;
            const size_t f_blk = MAX_F / 32;
            const float * e8m0 = llama_moe_cs_e8m0_half_lut();
            const uint8_t * view = sd_view[ei];
            if (view) {
                sd_finalize(ei);
            }
            for (int q0 = q_begin; q0 < q_end; q0 += LLAMA_MOE_CS_MAX_NT) {
                const int nt = std::min(LLAMA_MOE_CS_MAX_NT, q_end - q0);
                if (view && sd_np[q0] >= 0) {
                    // the sparse kernel works on 64-row tiles: tile bi % 4 == 0 covers the next 64 rows
                    if (bi % 4 != 0) { continue; }
                    const int64_t s1 = std::min<int64_t>(r0 + 64, L.K1);
                    const float * hp[LLAMA_MOE_CS_MAX_NT];
                    float *       op[LLAMA_MOE_CS_MAX_NT];
                    for (int t = 0; t < nt; ++t) {
                        hp[t] = up_f_buf.data() + (size_t) (q0 + t) * MAX_F;
                        op[t] = out_base + (size_t) (q0 + t) * (size_t) L.K1 + r0;
                    }
                    llama_moe_cs_dot_mxfp4_sparse_planes(
                        isa, view, L.K1, r0, s1, nt, hp, sd_pairs.data() + (size_t) q0 * (MAX_F / 2), sd_np[q0], e8m0, op);
                    continue;
                }
                const int8_t * yqp[LLAMA_MOE_CS_MAX_NT];
                const float *  ydf[LLAMA_MOE_CS_MAX_NT];
                float *        op[LLAMA_MOE_CS_MAX_NT];
                for (int t = 0; t < nt; ++t) {
                    const int route = q0 + t;
                    yqp[t] = hq_mxfp4.data() + (size_t) route * MAX_F;
                    ydf[t] = hd_mxfp4.data() + (size_t) route * f_blk;
                    op[t]  = out_base + (size_t) route * (size_t) L.K1 + r0;
                }
                llama_moe_cs_dot_mxfp4(isa, w_exp, L.dn_rb, r0, r1, L.F, nt, yqp, ydf, e8m0, op, skip_zero);
            }
        } else if (L.fmt == CS_FMT_AIF25) {
            const uint8_t * w_exp = (const uint8_t *) (L.dn_base + (size_t) e * L.dn_eb);
            const size_t slab_b   = ggml_aif25_v3_slab_nbytes(L.type, L.F);
            const size_t f_ch     = MAX_F / 128;
            const int span        = ggml_aif25_v3_span(L.type);
            const uint8_t * sp    = w_exp + (size_t) bi * slab_b;
            for (int q0 = q_begin; q0 < q_end; q0 += LLAMA_MOE_CS_MAX_NT) {
                const int nt = std::min(LLAMA_MOE_CS_MAX_NT, q_end - q0);
                const int8_t * xqp[LLAMA_MOE_CS_MAX_NT];
                const float *  xdp[LLAMA_MOE_CS_MAX_NT];
                const float *  xsp[LLAMA_MOE_CS_MAX_NT];
                float *        op[LLAMA_MOE_CS_MAX_NT];
                for (int t = 0; t < nt; ++t) {
                    const int route = q0 + t;
                    xqp[t] = hq_aif25.data() + (size_t) route * MAX_F;
                    xdp[t] = hd_aif25.data() + (size_t) route * f_ch;
                    xsp[t] = hs_aif25.data() + (size_t) route * f_ch;
                    op[t]  = out_base + (size_t) route * (size_t) L.K1 + r0;
                }
                llama_moe_cs_dot_aif25(isa, span, sp, L.F, nt, xqp, xdp, xsp, op, skip_zero);
            }
        } else {
            const char * w_exp = L.dn_base + (size_t) e * L.dn_eb;
            const size_t f_q8k = MAX_F / 256;
            for (int q0 = q_begin; q0 < q_end; q0 += LLAMA_MOE_CS_MAX_NT) {
                const int nt = std::min(LLAMA_MOE_CS_MAX_NT, q_end - q0);
                const llama_moe_cs_q8k_blk * yp[LLAMA_MOE_CS_MAX_NT];
                float * op[LLAMA_MOE_CS_MAX_NT];
                for (int t = 0; t < nt; ++t) {
                    const int route = q0 + t;
                    yp[t] = hq_q8k.data() + (size_t) route * f_q8k;
                    op[t] = out_base + (size_t) route * (size_t) L.K1 + r0;
                }
                if (L.fmt == CS_FMT_Q4_K) {
                    llama_moe_cs_dot_q4_k(isa, w_exp, L.dn_rb, r0, r1, L.F, nt, yp, op, skip_zero);
                } else {
                    llama_moe_cs_dot_iq4_xs(isa, w_exp, L.dn_rb, r0, r1, L.F, nt, yp, op, skip_zero);
                }
            }
        }
    }

    void run_job_worker(uint64_t g, int worker, bool lead) {
        (void) g;
        (void) worker;
        const layer_desc & L = *cur_layer;
        const uint64_t target = (uint64_t) threads;

        if (expjob_on && cur_job.n_exp >= 2) {
            const int bu = (int) (L.F / up_span_for_layer(L));
            const int bd = (int) (L.K1 / 16);
            for (int oi = next_up.fetch_add(1, std::memory_order_relaxed); oi < cur_job.n_exp;
                     oi = next_up.fetch_add(1, std::memory_order_relaxed)) {
                const int ei = exp_ord[oi];
                for (int b = 0; b < bu; ++b) { run_up_span(ei, b); }
                for (int b = 0; b < bd; ++b) { run_dn_tile(ei, b); }
            }
            fin_dn.fetch_add(1, std::memory_order_acq_rel);
            if (lead) {
                while (fin_dn.load(std::memory_order_acquire) < target) { cpu_relax(); }
            }
            return;
        }

        if (flow_on && cur_job.n_exp <= GGML_MOE_OG_CS_MAX_EXPERTS) {
            // Single-barrier work-stealing up/gate -> down flow pipeline:
            //   - Workers prioritize down tiles from ready_mask (keeping quantized hidden rows L2/L3 hot).
            //   - Otherwise claim up/gate tiles; completing an expert publishes its bit into ready_mask.
            //   - Only ONE completion barrier (fin_dn) per layer!
            const int bu   = flow_bu;
            const int bd   = flow_bd;
            const int n_up = cur_job.n_exp * bu;
            const int n_dn = cur_job.n_exp * bd;
            const int chunk_up = flow_split_span ? 1 : std::max(1, std::min(4, n_up / (3 * threads)));
            const int chunk_dn = std::max(1, std::min(2, n_dn / (3 * threads)));

            auto drain_ready_down = [&]() -> bool {
                uint64_t mask = ready_mask.load(std::memory_order_acquire);
                while (mask != 0ULL) {
                    const int oi = ctz64_u(mask);
                    mask &= mask - 1ULL;
                    const int b0 = dn_next[oi].fetch_add(chunk_dn, std::memory_order_relaxed);
                    if (b0 >= bd) {
                        ready_mask.fetch_and(~(1ULL << oi), std::memory_order_acq_rel);
                        continue;
                    }
                    const int b1 = std::min(b0 + chunk_dn, bd);
                    if (b1 >= bd) {
                        ready_mask.fetch_and(~(1ULL << oi), std::memory_order_acq_rel);
                    }
                    const int ei = exp_ord[oi];
                    for (int b = b0; b < b1; ++b) {
                        run_dn_tile(ei, b);
                    }
                    dn_left.fetch_sub(b1 - b0, std::memory_order_release);
                    return true;
                }
                return false;
            };

            for (;;) {
                if (drain_ready_down()) {
                    continue;
                }
                const int b0 = next_up.fetch_add(chunk_up, std::memory_order_relaxed);
                if (b0 < n_up) {
                    const int b1 = std::min(b0 + chunk_up, n_up);
                    for (int it = b0; it < b1; ++it) {
                        const int oi = it / bu;
                        const int bi = it % bu;
                        const int ei = exp_ord[oi];
                        if (flow_split_span) {
                            if (run_up_subspan(oi, ei, bi)) {
                                if (up_rem[oi].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                    ready_mask.fetch_or(1ULL << oi, std::memory_order_release);
                                }
                            }
                        } else {
                            run_up_span(ei, bi);
                            if (up_rem[oi].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                                ready_mask.fetch_or(1ULL << oi, std::memory_order_release);
                            }
                        }
                    }
                    continue;
                }
                if (dn_left.load(std::memory_order_acquire) <= 0) {
                    break;
                }
                cpu_relax();
            }
            fin_dn.fetch_add(1, std::memory_order_acq_rel);
            if (lead) {
                while (fin_dn.load(std::memory_order_acquire) < target) { cpu_relax(); }
            }
            return;
        }

        // Legacy 2-barrier Phase 1 -> Phase 2 fallback (GGML_MOE_CPU_SPLIT_FLOW=0 or LLAMA_DEFAULTS=legacy)
        const int bu   = (int) (L.F / up_span_for_layer(L));
        const int bd   = (int) (L.K1 / 16);
        const int n_up = cur_job.n_exp * bu;
        const int n_dn = cur_job.n_exp * bd;
        const int chunk_up = std::max(1, std::min(4, n_up / (3 * threads)));
        for (int b0 = next_up.fetch_add(chunk_up, std::memory_order_relaxed); b0 < n_up;
                 b0 = next_up.fetch_add(chunk_up, std::memory_order_relaxed)) {
            const int b1 = std::min(b0 + chunk_up, n_up);
            for (int it = b0; it < b1; ++it) {
                run_up_span(exp_ord[it / bu], it % bu);
            }
        }
        fin_up.fetch_add(1, std::memory_order_acq_rel);
        while (fin_up.load(std::memory_order_acquire) < target) { cpu_relax(); }

        const int chunk_dn = std::max(1, std::min(2, n_dn / (3 * threads)));
        for (int b0 = next_dn.fetch_add(chunk_dn, std::memory_order_relaxed); b0 < n_dn;
                 b0 = next_dn.fetch_add(chunk_dn, std::memory_order_relaxed)) {
            const int b1 = std::min(b0 + chunk_dn, n_dn);
            for (int it = b0; it < b1; ++it) {
                run_dn_tile(exp_ord[it / bd], it % bd);
            }
        }
        fin_dn.fetch_add(1, std::memory_order_acq_rel);
        if (lead) {
            while (fin_dn.load(std::memory_order_acquire) < target) { cpu_relax(); }
        }
    }

    void worker_loop(int idx, int cpu) {
        pin_this_thread(cpu);
        workers_ready.fetch_add(1, std::memory_order_release);
        uint64_t seen = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const auto spin_until = clk::now() + std::chrono::microseconds(spin_us);
            uint64_t g = seen;
            int polls = 0;
            while (!stop.load(std::memory_order_relaxed) && (g = gen.load(std::memory_order_acquire)) == seen) {
                cpu_relax();
                if (++polls == 1024) {
                    polls = 0;
                    if (clk::now() > spin_until) {
                        std::unique_lock<std::mutex> lk(sleep_mu);
                        sleepers.fetch_add(1, std::memory_order_seq_cst);
                        sleep_cv.wait(lk, [&] {
                            return stop.load(std::memory_order_seq_cst) || gen.load(std::memory_order_seq_cst) != seen;
                        });
                        sleepers.fetch_sub(1, std::memory_order_seq_cst);
                    }
                }
            }
            if (stop.load(std::memory_order_relaxed)) { break; }
            seen = g;
            run_job_worker(g, idx, false);
        }
    }

    void leader_loop(int cpu) {
        pin_this_thread(cpu);
#if defined(__linux__)
        (void) prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);
#endif
        workers_ready.fetch_add(1, std::memory_order_release);
        uint64_t cur_gen = 0;
        auto spin_until = clk::now() + std::chrono::microseconds(spin_us);
        while (!stop.load(std::memory_order_relaxed)) {
            const uint64_t tail = q_tail.load(std::memory_order_relaxed);
            if (q_head.load(std::memory_order_acquire) == tail) {
                if (clk::now() < spin_until) {
                    for (int i = 0; i < 64; ++i) { cpu_relax(); }
                } else {
                    std::unique_lock<std::mutex> lk(sleep_mu);
                    sleepers.fetch_add(1, std::memory_order_seq_cst);
                    sleep_cv.wait_for(lk, std::chrono::milliseconds(1), [&] {
                        return stop.load(std::memory_order_seq_cst) || q_head.load(std::memory_order_seq_cst) != tail;
                    });
                    sleepers.fetch_sub(1, std::memory_order_seq_cst);
                }
                continue;
            }
            const auto t0 = clk::now();
            cur_job   = q[tail & (Q_CAP - 1)];
            cur_layer = (cur_job.layer >= 0 && cur_job.layer < (int) layers.size() && layers[cur_job.layer].ok)
                ? &layers[cur_job.layer] : nullptr;

            bool job_ok = cur_layer != nullptr && cur_job.slot != nullptr &&
                cur_job.n_exp > 0 && cur_job.n_exp <= GGML_MOE_OG_CS_MAX_EXPERTS &&
                cur_job.n_route > 0 && cur_job.n_route <= GGML_MOE_OG_CS_MAX_ROUTES &&
                cur_job.slot->n_tokens > 0 && cur_job.slot->n_tokens <= GGML_MOE_OG_CS_MAX_TOKENS &&
                cur_job.slot->n_embd == (int32_t) cur_layer->K1 &&
                cur_job.first[0] == 0 && cur_job.first[cur_job.n_exp] == cur_job.n_route;
            if (job_ok) {
                for (int ei = 0; ei < cur_job.n_exp; ++ei) {
                    if (cur_job.expert[ei] < 0 || cur_job.expert[ei] >= cur_layer->n_expert ||
                            cur_job.first[ei] < 0 || cur_job.first[ei + 1] < cur_job.first[ei] ||
                            cur_job.first[ei + 1] > cur_job.n_route) {
                        job_ok = false;
                        break;
                    }
                }
            }
            if (job_ok) {
                for (int r = 0; r < cur_job.n_route; ++r) {
                    if (cur_job.tok_of[r] < 0 || cur_job.tok_of[r] >= cur_job.slot->n_tokens) {
                        job_ok = false;
                        break;
                    }
                }
            }

            if (job_ok) {
                const layer_desc & L = *cur_layer;
                const llama_moe_cs_isa isa = isa_fmt[L.fmt];

                // 1. Deduplicate & quantize unique input tokens once.
                n_tok_uniq = 0;
                for (int t = 0; t < GGML_MOE_OG_CS_MAX_TOKENS; ++t) { tok_slot[t] = -1; }
                for (int r = 0; r < cur_job.n_route; ++r) {
                    const int tok = cur_job.tok_of[r];
                    if (tok_slot[tok] < 0) {
                        tok_slot[tok] = n_tok_uniq;
                        tok_list[n_tok_uniq++] = tok;
                    }
                }
                const size_t k_blk = GGML_MOE_OG_CS_MAX_EMBD / 32;
                const size_t k_ch  = GGML_MOE_OG_CS_MAX_EMBD / 128;
                const size_t k_q8k = GGML_MOE_OG_CS_MAX_EMBD / 256;
                for (int i = 0; i < n_tok_uniq; ++i) {
                    const float * x_row = cur_job.slot->x + (size_t) tok_list[i] * (size_t) L.K1;
                    if (L.fmt == CS_FMT_MXFP4) {
                        llama_moe_cs_quant_q8_0(
                            isa, x_row,
                            xq_mxfp4.data() + (size_t) i * GGML_MOE_OG_CS_MAX_EMBD,
                            xd_mxfp4.data() + (size_t) i * k_blk,
                            L.K1);
                    } else if (L.fmt == CS_FMT_AIF25) {
                        llama_moe_cs_aif25_prep(
                            isa, ggml_aif25_v3_span(L.type), x_row, L.K1,
                            xq_aif25.data() + (size_t) i * GGML_MOE_OG_CS_MAX_EMBD,
                            xd_aif25.data() + (size_t) i * k_ch,
                            xs_aif25.data() + (size_t) i * k_ch);
                    } else {
                        llama_moe_cs_quant_q8_k(isa, x_row, xq_q8k.data() + (size_t) i * k_q8k, L.K1);
                    }
                }

                sd_prepare_job();

                // 2. LPT expert ordering when T >= 4 (heaviest route-count experts launch first).
                for (int ei = 0; ei < cur_job.n_exp; ++ei) { exp_ord[ei] = ei; }
                if (cur_job.n_exp > 1 && cur_job.n_tokens >= 4) {
                    std::sort(exp_ord, exp_ord + cur_job.n_exp, [&](int a, int b) {
                        const int ca = cur_job.first[a + 1] - cur_job.first[a];
                        const int cb = cur_job.first[b + 1] - cur_job.first[b];
                        return ca != cb ? (ca > cb) : (a < b);
                    });
                }

                // 3. Configure 1-barrier flow state (including sub-span split for small n_exp on 256-row spans).
                const int up_span = up_span_for_layer(L);
                const int n_spans = (int) (L.F / up_span);
                flow_split_span = flow_on && !expjob_on && (up_span == 256) &&
                                  (cur_job.n_exp <= 2) && (n_spans <= MAX_SPANS) &&
                                  (cur_job.n_exp * n_spans < 2 * threads);
                flow_up_tile = flow_split_span ? 64 : up_span;
                flow_bu      = (int) (L.F / flow_up_tile);
                flow_bd      = (int) (L.K1 / 16);
                flow_n_spans = n_spans;

                if (flow_on && !expjob_on && cur_job.n_exp <= GGML_MOE_OG_CS_MAX_EXPERTS) {
                    ready_mask.store(0ULL, std::memory_order_relaxed);
                    dn_left.store(cur_job.n_exp * flow_bd, std::memory_order_relaxed);
                    for (int oi = 0; oi < cur_job.n_exp; ++oi) {
                        up_rem[oi].store(flow_split_span ? n_spans : flow_bu, std::memory_order_relaxed);
                        dn_next[oi].store(0, std::memory_order_relaxed);
                        if (flow_split_span) {
                            for (int sp = 0; sp < n_spans; ++sp) {
                                span_rem[oi * n_spans + sp].store(4, std::memory_order_relaxed);
                            }
                        }
                    }
                }

                // 4. Wake workers & execute single-barrier job.
                ++cur_gen;
                next_up.store(0, std::memory_order_relaxed);
                next_dn.store(0, std::memory_order_relaxed);
                fin_up.store(0, std::memory_order_relaxed);
                fin_dn.store(0, std::memory_order_relaxed);
                gen.store(cur_gen, std::memory_order_seq_cst);
                if (sleepers.load(std::memory_order_seq_cst) > 0) {
                    std::lock_guard<std::mutex> lk(sleep_mu);
                    sleep_cv.notify_all();
                }
                run_job_worker(cur_gen, 0, true);

                const uint64_t busy = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count();
                cur_job.slot->busy_ns = busy;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                ggml_moe_og_store_rel(&cur_job.slot->done, cur_job.seq);

                // 5. Telemetry + online ADAPT EMA.
                const int tidx = (int) L.fmt;
                st_jobs.fetch_add(1, std::memory_order_relaxed);
                st_routes.fetch_add((uint64_t) cur_job.n_route, std::memory_order_relaxed);
                st_busy_ns.fetch_add(busy, std::memory_order_relaxed);
                st_exp_fmt[tidx].fetch_add((uint64_t) cur_job.n_exp, std::memory_order_relaxed);
                st_jobs_fmt[tidx].fetch_add(1, std::memory_order_relaxed);
                st_busy_ns_fmt[tidx].fetch_add(busy, std::memory_order_relaxed);

                if (adapt_on && cur_job.n_exp > 0) {
                    const float busy_us = (float) busy * 1e-3f;
                    const float per_exp = std::max(10.0f, std::min(1000.0f, (busy_us - fixed_us) / (float) cur_job.n_exp));
                    const float prev    = cpu_base_us[tidx].load(std::memory_order_relaxed);
                    cpu_base_us[tidx].store(prev + (per_exp - prev) * 0.0625f, std::memory_order_relaxed);
                }
            } else if (cur_job.slot != nullptr) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                ggml_moe_og_store_rel(&cur_job.slot->done, cur_job.seq);
            }

            q_tail.store(tail + 1, std::memory_order_release);
            spin_until = clk::now() + std::chrono::microseconds(spin_us);
        }
    }

    double probe_layer_us(int32_t cache_il, int n_exp, int nt_per_exp) {
        const layer_desc & L = layers[cache_il];
        if (!L.ok || L.n_expert < 1) { return -1.0; }
        std::unique_ptr<ggml_moe_og_cs_slot> tmp(new ggml_moe_og_cs_slot());
        std::memset(tmp.get(), 0, sizeof(ggml_moe_og_cs_slot));
        tmp->n_tokens = nt_per_exp;
        tmp->n_embd   = (int32_t) L.K1;
        for (int t = 0; t < nt_per_exp; ++t) {
            for (int64_t c = 0; c < L.K1; ++c) {
                tmp->x[(size_t) t * (size_t) L.K1 + c] = 0.05f * (float) (((t * 131 + c * 7919) % 101) - 50);
            }
        }
        const int n_pool = std::min<int>((int) L.n_expert, 64);
        double best_us = 1e30;
        for (int rep = 0; rep < 20; ++rep) {
            llama_moe_og_cs_job job;
            job.seq      = (uint64_t) (rep + 1);
            job.layer    = cache_il;
            job.n_exp    = n_exp;
            job.n_route  = n_exp * nt_per_exp;
            job.n_tokens = nt_per_exp;
            job.slot     = tmp.get();
            for (int i = 0; i < n_exp; ++i) {
                job.expert[i] = (rep * n_exp + i) % n_pool;
                job.first[i]  = i * nt_per_exp;
                for (int t = 0; t < nt_per_exp; ++t) {
                    job.tok_of[i * nt_per_exp + t] = t;
                }
            }
            job.first[n_exp] = job.n_route;
            tmp->done = 0;
            const auto t0 = clk::now();
            const uint64_t h = q_head.load(std::memory_order_relaxed);
            q[h & (Q_CAP - 1)] = job;
            q_head.store(h + 1, std::memory_order_seq_cst);
            if (sleepers.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(sleep_mu);
                sleep_cv.notify_all();
            }
            while (ggml_moe_og_load_acq(&tmp->done) < job.seq) { cpu_relax(); }
            const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
            if (rep >= 8) { best_us = std::min(best_us, us); }
        }
        return best_us;
    }
};

bool llama_moe_og_cpu_pool::enabled() {
    const char * v = std::getenv("GGML_MOE_CPU_SPLIT");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool llama_moe_og_cpu_pool::legacy_defaults() {
    if (const char * v2 = std::getenv("GGML_MOE_CPU_SPLIT_V2"); v2 && *v2) {
        return std::strcmp(v2, "0") == 0;
    }
    if (const char * leg = std::getenv("GGML_MOE_CPU_SPLIT_LEGACY"); leg && *leg) {
        return std::strcmp(leg, "1") == 0;
    }
    return is_env_legacy_str(std::getenv("LLAMA_DEFAULTS"));
}

std::vector<int> llama_moe_og_cpu_pool::discover_pool_cpus_for_test(bool smt) {
    const bool all_cores = !legacy_defaults() && env_int("GGML_MOE_CPU_SPLIT_ALL_CORES", 1, 0, 1) != 0;
    return discover_pool_cpus(smt, all_cores);
}

static int pool_threads_uncapped(size_t n_cpus) {
    int raw_def = (int) n_cpus;
    if (raw_def <= 0) {
        // no core list (unknown topology): approximate physical cores and keep the same host reserve
        raw_def = std::max(1, (int) std::thread::hardware_concurrency() / 2);
        raw_def = std::max(1, raw_def - (int) reserved_leaders((size_t) raw_def, reserve_cores_env()));
    }
    const bool legacy_cap = llama_moe_og_cpu_pool::legacy_defaults() || env_int("GGML_MOE_CPU_SPLIT_ALL_CORES", 1, 0, 1) == 0;
    if (legacy_cap) {
        return std::max(1, std::min(raw_def, 8));
    }
    return std::max(1, std::min(raw_def, 64));
}

int llama_moe_og_cpu_pool::default_pool_threads(size_t n_cpus, size_t n_phys) {
    const int def = pool_threads_uncapped(n_cpus);
    if (env_int("LLAMA_MOE_CPU_THREADS_CAP", 0, 0, 1) == 0) {
        return def;
    }
    // n_cpus is counted after reserved_leaders() took the host cores out (and includes SMT siblings under
    // GGML_MOE_CPU_SPLIT_SMT=1), so half of it is not half the machine: 16 cores - 2 reserved = 14 -> 7, not 8.
    // The cap is half of the physical cores before the reserve; min() keeps it within the cpus the pool may use.
    if (n_phys == 0) {
        n_phys = n_cpus > 0 ? n_cpus : std::max(1u, std::thread::hardware_concurrency() / 2);
    }
    return std::min(def, std::max(1, std::min((int) (n_phys / 2), 16)));
}

llama_moe_og_cpu_pool::llama_moe_og_cpu_pool() : pimpl(new impl()) {}

llama_moe_og_cpu_pool::~llama_moe_og_cpu_pool() {
    if (pimpl && pimpl->running) {
        drain();
        pimpl->stop.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(pimpl->sleep_mu);
            pimpl->sleep_cv.notify_all();
        }
        for (auto & th : pimpl->workers) {
            if (th.joinable()) { th.join(); }
        }
        pimpl->running = false;
    }
}

bool llama_moe_og_cpu_pool::register_layer(int32_t cache_il, const ggml_tensor * up, const ggml_tensor * down, float relu_clamp) {
    return register_layer(cache_il, nullptr, up, down, relu_clamp);
}

bool llama_moe_og_cpu_pool::register_layer(
        int32_t cache_il, const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down, float relu_clamp) {
    if (cache_il < 0 || cache_il >= GGML_MOE_OG_PF_MAX_LAYERS || !up || !down || !up->data || !down->data) {
        return false;
    }
    if (gate && !gate->data) {
        return false;
    }
    if (up->type != down->type || (gate && gate->type != up->type)) {
        return false;
    }

    cs_layer_fmt fmt;
    if (up->type == GGML_TYPE_MXFP4) {
        fmt = CS_FMT_MXFP4;
    } else if (ggml_is_aif25_v3(up->type)) {
        fmt = CS_FMT_AIF25;
    } else if (up->type == GGML_TYPE_Q4_K) {
        fmt = CS_FMT_Q4_K;
    } else if (up->type == GGML_TYPE_IQ4_XS) {
        fmt = CS_FMT_IQ4_XS;
    } else {
        return false;
    }

    const int64_t K1 = up->ne[0];
    const int64_t F  = up->ne[1];
    const int64_t E  = up->ne[2];
    if (K1 <= 0 || K1 > GGML_MOE_OG_CS_MAX_EMBD || F <= 0 || F > impl::MAX_F || E <= 0 ||
            up->ne[3] != 1 || down->ne[3] != 1 ||
            down->ne[0] != F || down->ne[1] != K1 || down->ne[2] != E) {
        return false;
    }
    if (gate && (gate->ne[0] != K1 || gate->ne[1] != F || gate->ne[2] != E || gate->ne[3] != 1)) {
        return false;
    }

    if (fmt == CS_FMT_MXFP4 || fmt == CS_FMT_Q4_K || fmt == CS_FMT_IQ4_XS) {
        const int64_t k_align = (fmt == CS_FMT_MXFP4) ? 32 : 256;
        const int64_t f_align = (fmt == CS_FMT_MXFP4) ? 64 : 256;
        if (K1 % k_align != 0 || F % f_align != 0 || K1 % 16 != 0) {
            return false;
        }
        const size_t up_min_rb = ggml_row_size(up->type, K1);
        const size_t dn_min_rb = ggml_row_size(down->type, F);
        if (up->nb[0] != ggml_type_size(up->type) || down->nb[0] != ggml_type_size(down->type) ||
                up->nb[1] < up_min_rb || down->nb[1] < dn_min_rb ||
                up->nb[2] < up->nb[1] * (size_t) F || down->nb[2] < down->nb[1] * (size_t) K1) {
            return false;
        }
        if (gate && (gate->nb[0] != ggml_type_size(gate->type) || gate->nb[1] < up_min_rb ||
                gate->nb[2] < gate->nb[1] * (size_t) F)) {
            return false;
        }
    } else {
        const int span = ggml_aif25_v3_span(up->type);
        if (span == 0 || K1 % span != 0 || F % span != 0 || K1 % AIF25_V3_SLAB_ROWS != 0 || F % AIF25_V3_SLAB_ROWS != 0) {
            return false;
        }
        const size_t up_slab = ggml_aif25_v3_slab_nbytes(up->type, K1);
        const size_t dn_slab = ggml_aif25_v3_slab_nbytes(down->type, F);
        if (!ggml_is_contiguous(up) || !ggml_is_contiguous(down) ||
                up->nb[2] < (size_t) (F / AIF25_V3_SLAB_ROWS) * up_slab ||
                down->nb[2] < (size_t) (K1 / AIF25_V3_SLAB_ROWS) * dn_slab) {
            return false;
        }
        if (gate && (!ggml_is_contiguous(gate) || gate->nb[2] < (size_t) (F / AIF25_V3_SLAB_ROWS) * up_slab)) {
            return false;
        }
    }

    if ((int32_t) pimpl->layers.size() <= cache_il) {
        pimpl->layers.resize((size_t) cache_il + 1);
    }
    layer_desc & L = pimpl->layers[cache_il];
    L.ok         = true;
    L.has_gate   = gate != nullptr;
    L.fmt        = fmt;
    L.type       = up->type;
    L.K1         = K1;
    L.F          = F;
    L.n_expert   = E;
    L.gt_rb      = gate ? gate->nb[1] : 0;
    L.up_rb      = up->nb[1];
    L.dn_rb      = down->nb[1];
    L.gt_eb      = gate ? gate->nb[2] : 0;
    L.up_eb      = up->nb[2];
    L.dn_eb      = down->nb[2];
    L.exp_bytes  = (gate ? gate->nb[1] * (size_t) F : 0) + up->nb[1] * (size_t) F + down->nb[1] * (size_t) K1;
    L.gt_base    = gate ? (const char *) gate->data : nullptr;
    L.up_base    = (const char *) up->data;
    L.dn_base    = (const char *) down->data;
    L.relu_clamp = relu_clamp;
    return true;
}

bool llama_moe_og_cpu_pool::start_and_probe(bool early_demand) {
    if (pimpl->running) {
        return true;
    }

    const bool has_rt_avx2 = llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX2);
    if (!has_rt_avx2 && env_int("GGML_MOE_CPU_SPLIT_ALLOW_SCALAR", 0, 0, 1) == 0) {
        LLAMA_LOG_INFO("llama_moe_og_cpu_split: off (CPU lacks AVX2+FMA; set GGML_MOE_CPU_SPLIT_ALLOW_SCALAR=1 to force scalar)\n");
        return false;
    }

    const bool legacy = legacy_defaults();

    // Runtime CPUID ISA selection per format (honors optional per-format or global ISA override).
    const char * global_isa_env = std::getenv("GGML_MOE_CPU_SPLIT_ISA");
    auto pick_fmt_isa = [&](const char * specific_env) -> llama_moe_cs_isa {
        const char * sp = std::getenv(specific_env);
        if (sp && *sp) {
            return llama_moe_cs_isa_select(specific_env);
        }
        if (global_isa_env && *global_isa_env) {
            return llama_moe_cs_isa_select("GGML_MOE_CPU_SPLIT_ISA");
        }
        if (legacy) {
            return has_rt_avx2 ? LLAMA_MOE_CS_ISA_AVX2 : LLAMA_MOE_CS_ISA_SCALAR;
        }
        return llama_moe_cs_isa_select(nullptr);
    };
    pimpl->isa_fmt[CS_FMT_MXFP4]  = pick_fmt_isa("GGML_MOE_CPU_SPLIT_MXFP4_ISA");
    pimpl->isa_fmt[CS_FMT_AIF25]  = pick_fmt_isa("GGML_MOE_CPU_SPLIT_AIF25_ISA");
    pimpl->isa_fmt[CS_FMT_Q4_K]   = pick_fmt_isa("GGML_MOE_CPU_SPLIT_Q4K_ISA");
    pimpl->isa_fmt[CS_FMT_IQ4_XS] = pick_fmt_isa("GGML_MOE_CPU_SPLIT_IQ4XS_ISA");

    int n_fmt[CS_FMT_COUNT]     = { 0, 0, 0, 0 };
    int first_fmt[CS_FMT_COUNT] = { -1, -1, -1, -1 };
    int total_layers = 0;
    for (int i = 0; i < (int) pimpl->layers.size(); ++i) {
        if (!pimpl->layers[i].ok) { continue; }
        const int f = (int) pimpl->layers[i].fmt;
        ++n_fmt[f];
        ++total_layers;
        if (first_fmt[f] < 0) { first_fmt[f] = i; }
    }
    if (total_layers == 0) {
        return false;
    }

    const bool smt       = env_int("GGML_MOE_CPU_SPLIT_SMT", 0, 0, 1) != 0;
    const bool all_cores = !legacy && env_int("GGML_MOE_CPU_SPLIT_ALL_CORES", 1, 0, 1) != 0;
    const int  reserve_c = reserve_cores_env();
    std::vector<int> cpus = discover_pool_cpus(smt, all_cores, reserve_c);
    const int max_cpus    = !cpus.empty() ? (int) cpus.size() : std::max(1, (int) std::thread::hardware_concurrency());
    const size_t n_phys   = discover_pool_cpus(/*smt=*/false, all_cores, /*reserve_cores=*/0).size();
    const int def_threads = llama_moe_og_cpu_pool::default_pool_threads(cpus.size(), n_phys);
    const char * thr_env  = std::getenv("GGML_MOE_CPU_SPLIT_THREADS");
    pimpl->threads        = std::min(max_cpus, env_int("GGML_MOE_CPU_SPLIT_THREADS", def_threads, 1, 64));
    const int uncapped    = pool_threads_uncapped(cpus.size());
    if (def_threads < uncapped && !(thr_env && *thr_env)) {
        LLAMA_LOG_WARN("llama_moe_og_cpu_split: LLAMA_MOE_CPU_THREADS_CAP=1: %d -> %d worker threads (%zu physical cores)\n", uncapped, def_threads, n_phys);
    }
    pimpl->spin_us        = env_int("GGML_MOE_CPU_SPLIT_SPIN_US", 50000, 0, 60000000);

    // GGML_MOE_CPU_SPLIT_AUTO=1: no fixed per-layer caps, plan_split's cost model (probed + adapted CPU us per expert against the
    // PCIe time) decides how many experts to take; 0: the fixed caps 4 / 16 / 2. Unset: 1, with LLAMA_DEFAULTS=legacy 0.
    // Explicit MAX_* settings still win.
    const bool auto_caps    = env_int("GGML_MOE_CPU_SPLIT_AUTO", legacy ? 0 : 1, 0, 1) != 0;
    const int def_max_exp   = auto_caps ? GGML_MOE_OG_CS_MAX_EXPERTS : 4;
    const int def_max_route = auto_caps ? GGML_MOE_OG_CS_MAX_ROUTES  : 16;
    const int def_max_r     = auto_caps ? GGML_MOE_OG_CS_MAX_TOKENS  : 2;
    if (const char * v = std::getenv("GGML_MOE_CPU_SPLIT_AUTO"); v && *v) {
        LLAMA_LOG_WARN("llama_moe_og_cpu_split: %s caps engaged (GGML_MOE_CPU_SPLIT_AUTO=%d)\n", auto_caps ? "auto" : "fixed", (int) auto_caps);
    }
    pimpl->max_exp      = env_int("GGML_MOE_CPU_SPLIT_MAX_EXPERTS", def_max_exp, 1, GGML_MOE_OG_CS_MAX_EXPERTS);
    pimpl->max_route    = env_int("GGML_MOE_CPU_SPLIT_MAX_ROUTES", def_max_route, 1, GGML_MOE_OG_CS_MAX_ROUTES);
    pimpl->max_r_per_e  = env_int("GGML_MOE_CPU_SPLIT_MAX_R", def_max_r, 1, GGML_MOE_OG_CS_MAX_TOKENS);
    pimpl->min_misses_v = env_int("GGML_MOE_CPU_SPLIT_MIN_MISSES", early_demand ? 2 : 1, 1, GGML_MOE_OG_CS_MAX_ROUTES);
    pimpl->adapt_on     = env_int("GGML_MOE_CPU_SPLIT_ADAPT", 1, 0, 1) != 0;
    pimpl->first_on     = env_int("GGML_MOE_CPU_SPLIT_FIRST", early_demand ? 0 : 1, 0, 1) != 0;
    pimpl->admit2_on    = env_int("GGML_MOE_CPU_SPLIT_ADMIT2", 1, 0, 1) != 0;
    pimpl->admit2_win   = (uint32_t) env_int("GGML_MOE_CPU_SPLIT_ADMIT2_WIN", 32, 1, 100000);
    pimpl->expjob_on    = env_int("GGML_MOE_CPU_SPLIT_EXPJOB", 0, 0, 1) != 0;
    pimpl->flow_on      = env_int("GGML_MOE_CPU_SPLIT_FLOW", legacy ? 0 : 1, 0, 1) != 0;
    pimpl->skip_zero    = env_int("GGML_MOE_CPU_SPLIT_SKIP_ZERO", 1, 0, 1) != 0;
    pimpl->gbps         = env_float("GGML_MOE_CPU_SPLIT_GBPS", 20.0f, 1.0f, 200.0f);

    const bool two_bucket_nano = n_fmt[CS_FMT_MXFP4] > 0 && n_fmt[CS_FMT_AIF25] > 0;
    const char * bm_env        = std::getenv("GGML_MOE_CPU_SPLIT_BUCKETS");
    const bool bm_explicit     = bm_env && *bm_env;
    pimpl->buckets_mode        = (legacy && two_bucket_nano) ? 1 : 0;
    if (bm_explicit) {
        if (std::strcmp(bm_env, "cold") == 0 || std::strcmp(bm_env, "aif25") == 0) { pimpl->buckets_mode = 1; }
        else if (std::strcmp(bm_env, "hot") == 0 || std::strcmp(bm_env, "mxfp4") == 0) { pimpl->buckets_mode = 2; }
        else { pimpl->buckets_mode = 0; }
    }

    int sd_first = -1;
    {
        const int sd_mb = env_int("LLAMA_CPU_MOE_SPARSE_DOWN_MB", 2048, 0, 1 << 20);
        int n_sd = 0;
        for (size_t il = 0; il < pimpl->layers.size(); ++il) {
            if (impl::sd_layer_eligible(pimpl->layers[il])) {
                sd_first = n_sd++ == 0 ? (int) il : sd_first;
            }
        }
        pimpl->sd_on  = env_int("LLAMA_CPU_MOE_SPARSE_DOWN", legacy ? 0 : 1, 0, 1) != 0 && sd_mb > 0 && n_sd > 0;
        pimpl->sd_cap = (size_t) sd_mb << 20;
        if (pimpl->sd_on) {
            pimpl->sd_layers.resize(pimpl->layers.size());
            for (size_t il = 0; il < pimpl->layers.size(); ++il) {
                const layer_desc & L = pimpl->layers[il];
                if (!impl::sd_layer_eligible(L)) { continue; }
                impl::sd_layer_state & S = pimpl->sd_layers[il];
                S.view.reset(new std::atomic<const uint8_t *>[(size_t) L.n_expert]);
                for (int64_t e = 0; e < L.n_expert; ++e) { S.view[e].store(nullptr, std::memory_order_relaxed); }
                S.misses.assign((size_t) L.n_expert, 0);
            }
        }
    }

    pimpl->seen_stamp.assign(pimpl->layers.size() * 512u, 0u);
    pimpl->layer_tick.assign(pimpl->layers.size(), 1u);
    pimpl->alloc_scratch();
    pimpl->running = true;

    const int pin_mode = env_int("GGML_MOE_CPU_SPLIT_PIN", -1, -1, 1);
    auto cpu_of = [&](int i) {
        if (pin_mode == 0 || cpus.empty()) { return -1; }
        // When explicitly unreserved (reserve_c == 0) and using every core, leave the final worker unpinned
        // (inheriting process sched_getaffinity) so it runs on core 0 when idle without 6ms CFS stalls when core 0 is busy.
        if (pin_mode < 0 && reserve_c == 0 && all_cores && pimpl->threads >= (int) cpus.size() && pimpl->threads > 1 && i == pimpl->threads - 1) {
            return -1;
        }
        return cpus[(size_t) i % cpus.size()];
    };
    pimpl->workers_ready.store(0, std::memory_order_relaxed);
    pimpl->workers.emplace_back(&impl::leader_loop, pimpl.get(), cpu_of(0));
    for (int i = 1; i < pimpl->threads; ++i) {
        pimpl->workers.emplace_back(&impl::worker_loop, pimpl.get(), i, cpu_of(i));
    }
    while (pimpl->workers_ready.load(std::memory_order_acquire) < pimpl->threads) {
        std::this_thread::yield();
    }

    std::string cpu_str;
    for (int i = 0; i < pimpl->threads; ++i) {
        cpu_str += (i ? "," : "") + std::to_string(cpu_of(i));
    }

    // Calibrate actual host compute cost per expert on real weights for every registered format.
    double probe_1[CS_FMT_COUNT] = { -1.0, -1.0, -1.0, -1.0 };
    double probe_4[CS_FMT_COUNT] = { -1.0, -1.0, -1.0, -1.0 };
    for (int f = 0; f < CS_FMT_COUNT; ++f) {
        if (first_fmt[f] < 0) { continue; }
        probe_1[f] = pimpl->probe_layer_us(first_fmt[f], 1, 1);
        probe_4[f] = pimpl->probe_layer_us(first_fmt[f], 1, 4);
        if (probe_1[f] > 0.0) {
            pimpl->cpu_base_us[f].store((float) probe_1[f], std::memory_order_relaxed);
            const double marg = (probe_4[f] > probe_1[f]) ? ((probe_4[f] - probe_1[f]) / 3.0) : 5.0;
            pimpl->cpu_route_us[f].store((float) std::max(3.0, marg), std::memory_order_relaxed);
        }
    }

    // Modern mode defaults to buckets=all (both hot MXFP4 and cold AIF25_V3 eligible);
    // plan_split() uses probed + online-adapted CPU cost vs PCIe cost to seamlessly handle both DDR5 and DDR4 hosts.
    (void) bm_explicit;

    const float def_floor = early_demand ? (pimpl->buckets_mode == 1 ? 100.0f : 120.0f) : 0.0f;
    pimpl->overlap_us     = env_float("GGML_MOE_CPU_SPLIT_OVERLAP_US", early_demand ? 160.0f : 0.0f, 0.0f, 5000.0f);
    pimpl->floor_us       = env_float("GGML_MOE_CPU_SPLIT_FLOOR_US", def_floor, 0.0f, 5000.0f);

    if (const char * r = std::getenv("GGML_MOE_CPU_SPLIT_ROUTE_US"); r && *r) {
        const float v = std::max(1.0f, (float) std::atof(r));
        for (int f = 0; f < CS_FMT_COUNT; ++f) {
            pimpl->cpu_base_us[f].store(v, std::memory_order_relaxed);
        }
    }

    // Arm sparse down tracking after the probes so calibration jobs do not count as misses.
    if (pimpl->sd_on) {
        pimpl->sd_thread = std::thread(&impl::sd_builder_loop, pimpl.get());
        pimpl->sd_armed.store(true, std::memory_order_release);
        const layer_desc & L0 = pimpl->layers[sd_first];
        LLAMA_LOG_INFO("llama_moe_og_cpu_split: sparse ReLU^2 down on (plane views built on 2nd miss, cap %zu MB, %zu KB/expert)\n",
                pimpl->sd_cap >> 20, llama_moe_cs_plane_view_nbytes(false, L0.K1, L0.F) >> 10);
    }

    // Reset telemetry so production stats exclude probe runs.
    pimpl->st_jobs    = 0;
    pimpl->st_routes  = 0;
    pimpl->st_busy_ns = 0;
    for (int f = 0; f < CS_FMT_COUNT; ++f) {
        pimpl->st_exp_fmt[f]     = 0;
        pimpl->st_jobs_fmt[f]    = 0;
        pimpl->st_busy_ns_fmt[f] = 0;
    }

    auto gbps_of = [&](int f) -> double {
        if (first_fmt[f] < 0 || probe_1[f] <= 0.0) { return 0.0; }
        return (double) pimpl->layers[first_fmt[f]].exp_bytes / (probe_1[f] * 1e3);
    };

    static const char * bnames[3] = { "all", "cold-only(aif25)", "hot-only(mxfp4)" };
    LLAMA_LOG_WARN("llama_moe_og_cpu_split: ENGAGED (GGML_MOE_CPU_SPLIT=1%s): %d threads (cpus %s), "
            "layers=(mxfp4=%d aif25=%d q4k=%d iq4xs=%d), isa=(mxfp4=%s aif25=%s q4k=%s iq4xs=%s) "
            "flow=%d all_cores=%d buckets=%s, min_misses=%d max_exp=%d max_route=%d max_r=%d "
            "floor=%.0f us overlap=%.0f us gbps=%.1f first=%d adapt=%d admit2=%d(win=%u) expjob=%d\n",
            legacy ? ", legacy" : "", pimpl->threads, cpu_str.c_str(),
            n_fmt[CS_FMT_MXFP4], n_fmt[CS_FMT_AIF25], n_fmt[CS_FMT_Q4_K], n_fmt[CS_FMT_IQ4_XS],
            llama_moe_cs_isa_label(pimpl->isa_fmt[CS_FMT_MXFP4]),
            llama_moe_cs_isa_label(pimpl->isa_fmt[CS_FMT_AIF25]),
            llama_moe_cs_isa_label(pimpl->isa_fmt[CS_FMT_Q4_K]),
            llama_moe_cs_isa_label(pimpl->isa_fmt[CS_FMT_IQ4_XS]),
            (int) pimpl->flow_on, (int) all_cores, bnames[pimpl->buckets_mode],
            pimpl->min_misses_v, pimpl->max_exp, pimpl->max_route, pimpl->max_r_per_e,
            pimpl->floor_us, pimpl->overlap_us, pimpl->gbps,
            (int) pimpl->first_on, (int) pimpl->adapt_on, (int) pimpl->admit2_on, pimpl->admit2_win, (int) pimpl->expjob_on);
    LLAMA_LOG_WARN("llama_moe_og_cpu_split: probe: mxfp4 1t=%.1f us 4t=%.1f us (%.1f GB/s) | "
            "aif25 1t=%.1f us 4t=%.1f us (%.1f GB/s) | q4k 1t=%.1f us (%.1f GB/s) | iq4xs 1t=%.1f us (%.1f GB/s)\n",
            probe_1[CS_FMT_MXFP4], probe_4[CS_FMT_MXFP4], gbps_of(CS_FMT_MXFP4),
            probe_1[CS_FMT_AIF25], probe_4[CS_FMT_AIF25], gbps_of(CS_FMT_AIF25),
            probe_1[CS_FMT_Q4_K],  gbps_of(CS_FMT_Q4_K),
            probe_1[CS_FMT_IQ4_XS], gbps_of(CS_FMT_IQ4_XS));
    return true;
}

bool llama_moe_og_cpu_pool::is_running() const {
    return pimpl && pimpl->running;
}

bool llama_moe_og_cpu_pool::layer_ok(int32_t cache_il) const {
    if (!pimpl || !pimpl->running || cache_il < 0 || cache_il >= (int32_t) pimpl->layers.size()) {
        return false;
    }
    const layer_desc & L = pimpl->layers[cache_il];
    if (!L.ok) { return false; }
    if (pimpl->buckets_mode == 1 && L.fmt != CS_FMT_AIF25) { return false; }
    if (pimpl->buckets_mode == 2 && L.fmt != CS_FMT_MXFP4) { return false; }
    return true;
}

int llama_moe_og_cpu_pool::num_threads() const {
    return pimpl ? pimpl->threads : 0;
}

int llama_moe_og_cpu_pool::min_misses() const {
    return pimpl ? pimpl->min_misses_v : 1;
}

void llama_moe_og_cpu_pool::plan_split(
        int32_t cache_il,
        const std::vector<llama_moe_og_cs_plan_item> & misses,
        std::vector<int32_t> & cpu_experts) {
    cpu_experts.clear();
    if (!layer_ok(cache_il) || misses.empty()) {
        return;
    }
    const layer_desc & L = pimpl->layers[cache_il];
    const int tidx       = (int) L.fmt;
    const float base_us  = pimpl->cpu_base_us[tidx].load(std::memory_order_relaxed);
    const float extra_us = pimpl->cpu_route_us[tidx].load(std::memory_order_relaxed);
    const float pcie_us  = (float) L.exp_bytes / (pimpl->gbps * 1000.0f);

    std::vector<llama_moe_og_cs_plan_item> cand;
    cand.reserve(misses.size());
    const uint32_t tick = ++pimpl->layer_tick[(size_t) cache_il];
    for (const auto & m : misses) {
        if (m.count <= 0 || m.count > pimpl->max_r_per_e) {
            continue;
        }
        if (pimpl->admit2_on && m.expert >= 0 && m.expert < 512) {
            const size_t key    = (size_t) cache_il * 512u + (size_t) m.expert;
            const uint32_t prev = pimpl->seen_stamp[key];
            if (prev != 0 && (tick - prev) <= pimpl->admit2_win) {
                // Repeat miss within window: let GPU admit it to VRAM instead of re-computing on CPU.
                pimpl->seen_stamp[key] = 0;
                continue;
            }
        }
        cand.push_back(m);
    }
    if (cand.empty()) {
        return;
    }
    std::sort(cand.begin(), cand.end(), [](const llama_moe_og_cs_plan_item & a, const llama_moe_og_cs_plan_item & b) {
        return a.count != b.count ? a.count < b.count : a.expert < b.expert;
    });

    float gpu_us   = (float) misses.size() * pcie_us;
    float cur_cost = std::max(pimpl->floor_us, gpu_us);
    float cpu_us   = pimpl->fixed_us;
    int taken_exp    = 0;
    int taken_routes = 0;

    for (const auto & c : cand) {
        if (taken_exp >= pimpl->max_exp || taken_routes + c.count > pimpl->max_route) {
            break;
        }
        const float add_cpu   = base_us + (float) std::max(0, c.count - 1) * extra_us;
        const float next_cpu  = cpu_us + add_cpu;
        const float next_gpu  = std::max(0.0f, gpu_us - pcie_us);
        const float eff_cpu   = std::max(0.0f, next_cpu - pimpl->overlap_us);
        const float next_cost = std::max(eff_cpu, std::max(pimpl->floor_us, next_gpu));
        if (pimpl->first_on ? (next_cost <= cur_cost) : (next_cost < cur_cost)) {
            cpu_experts.push_back(c.expert);
            cpu_us   = next_cpu;
            gpu_us   = next_gpu;
            cur_cost = next_cost;
            taken_exp++;
            taken_routes += c.count;
            if (pimpl->admit2_on && c.expert >= 0 && c.expert < 512) {
                pimpl->seen_stamp[(size_t) cache_il * 512u + (size_t) c.expert] = tick;
            }
        } else {
            break;
        }
    }
}

void llama_moe_og_cpu_pool::submit(const llama_moe_og_cs_job & job) {
    uint64_t h = pimpl->q_head.load(std::memory_order_relaxed);
    while (h - pimpl->q_tail.load(std::memory_order_acquire) >= Q_CAP) {
        cpu_relax();
    }
    pimpl->q[h & (Q_CAP - 1)] = job;
    pimpl->q_head.store(h + 1, std::memory_order_seq_cst);
    if (pimpl->sleepers.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(pimpl->sleep_mu);
        pimpl->sleep_cv.notify_all();
    }
}

void llama_moe_og_cpu_pool::drain() {
    if (!pimpl || !pimpl->running) { return; }
    const uint64_t target = pimpl->q_head.load(std::memory_order_acquire);
    while (pimpl->q_tail.load(std::memory_order_acquire) < target) {
        cpu_relax();
    }
}

void llama_moe_og_cpu_pool::sparse_down_stats(uint64_t & views, uint64_t & sparse_chunks, uint64_t & dense_chunks) const {
    views         = pimpl ? pimpl->st_sd_built.load(std::memory_order_acquire) : 0;
    sparse_chunks = pimpl ? pimpl->st_sd_sparse.load(std::memory_order_acquire) : 0;
    dense_chunks  = pimpl ? pimpl->st_sd_dense.load(std::memory_order_acquire) : 0;
}

void llama_moe_og_cpu_pool::log_summary(const ggml_moe_og_cs_ring * cs_ring) const {
    if (!pimpl || !pimpl->running) { return; }
    const uint64_t jobs   = pimpl->st_jobs.load();
    const uint64_t em     = pimpl->st_exp_fmt[CS_FMT_MXFP4].load();
    const uint64_t ea     = pimpl->st_exp_fmt[CS_FMT_AIF25].load();
    const uint64_t eq     = pimpl->st_exp_fmt[CS_FMT_Q4_K].load();
    const uint64_t ei     = pimpl->st_exp_fmt[CS_FMT_IQ4_XS].load();
    const uint64_t routes = pimpl->st_routes.load();
    const uint64_t bns    = pimpl->st_busy_ns.load();
    const uint64_t jm     = pimpl->st_jobs_fmt[CS_FMT_MXFP4].load();
    const uint64_t ja     = pimpl->st_jobs_fmt[CS_FMT_AIF25].load();
    const double   m_us   = jm ? (double) pimpl->st_busy_ns_fmt[CS_FMT_MXFP4].load() / ((double) jm * 1e3) : 0.0;
    const double   a_us   = ja ? (double) pimpl->st_busy_ns_fmt[CS_FMT_AIF25].load() / ((double) ja * 1e3) : 0.0;
    const uint64_t gjoins = cs_ring ? ggml_moe_og_load_acq(&cs_ring->gpu_joins) : 0;
    const uint64_t gwait  = cs_ring ? ggml_moe_og_load_acq(&cs_ring->gpu_wait_ns) : 0;
    const uint64_t gto    = cs_ring ? ggml_moe_og_load_acq(&cs_ring->gpu_timeouts) : 0;
    LLAMA_LOG_WARN("llama_moe_og_cpu_split: summary: jobs=%llu cpu_experts=%llu (mxfp4=%llu aif25=%llu q4k=%llu iq4xs=%llu) "
            "cpu_routes=%llu mean_busy=%.1f us/job (mxfp4=%.1f aif25=%.1f) | gpu_joins=%llu mean_gpu_wait=%.1f us/join timeouts=%llu "
            "| adapted_us=(mxfp4=%.1f aif25=%.1f q4k=%.1f iq4xs=%.1f)\n",
            (unsigned long long) jobs, (unsigned long long) (em + ea + eq + ei),
            (unsigned long long) em, (unsigned long long) ea, (unsigned long long) eq, (unsigned long long) ei,
            (unsigned long long) routes, jobs ? (double) bns / ((double) jobs * 1e3) : 0.0, m_us, a_us,
            (unsigned long long) gjoins, gjoins ? (double) gwait / ((double) gjoins * 1e3) : 0.0,
            (unsigned long long) gto,
            (double) pimpl->cpu_base_us[CS_FMT_MXFP4].load(),
            (double) pimpl->cpu_base_us[CS_FMT_AIF25].load(),
            (double) pimpl->cpu_base_us[CS_FMT_Q4_K].load(),
            (double) pimpl->cpu_base_us[CS_FMT_IQ4_XS].load());
    if (pimpl->sd_on) {
        const uint64_t ns = pimpl->st_sd_sparse.load();
        const uint64_t nd = pimpl->st_sd_dense.load();
        LLAMA_LOG_WARN("llama_moe_og_cpu_split: sparse down: views=%llu (%.0f MB) sparse_chunks=%llu dense_chunks=%llu mean_pairs=%.0f\n",
                (unsigned long long) pimpl->st_sd_built.load(), (double) pimpl->sd_used.load() / (1024.0 * 1024.0),
                (unsigned long long) ns, (unsigned long long) nd, ns ? (double) pimpl->st_sd_pairs.load() / (double) ns : 0.0);
    }
}
