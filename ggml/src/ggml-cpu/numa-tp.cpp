#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "numa-tp.h"

#include "ggml-ai4-decode.h"
#include "ggml-ai8h.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-ait5v.h"
#include "ggml-aitvl.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-s4g64.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#ifndef MPOL_F_NODE
#define MPOL_F_NODE (1 << 0)
#endif
#ifndef MPOL_F_ADDR
#define MPOL_F_ADDR (1 << 1)
#endif
#ifndef MPOL_MF_STRICT
#define MPOL_MF_STRICT (1 << 0)
#endif
#ifndef MPOL_MF_MOVE
#define MPOL_MF_MOVE (1 << 1)
#endif
#endif

#if defined(__gnu_linux__)
#include <pthread.h>
#include <sched.h>
#endif

// kernels may read a few bytes past the last row
static constexpr size_t NUMA_TP_TAIL_PAD = 64;

//
// topology
//

struct numa_tp_topology {
    uint32_t n_nodes   = 0;
    bool     simulated = false;
    int      phys[GGML_NUMA_MAX_NODES] = {};
    std::vector<uint32_t> cpus[GGML_NUMA_MAX_NODES];
};

static numa_tp_topology g_topo;

static std::atomic<int>  g_mbind_errno{0};
static std::atomic<bool> g_mbind_done{false};

bool ggml_numa_tp_allowed(void) {
    const char * env = getenv("GGML_NUMA_TP");
    return env == nullptr || strcmp(env, "0") != 0;
}

uint32_t ggml_numa_tp_init(struct ggml_numa_node * nodes, uint32_t n_nodes, const uint32_t * cpus, uint32_t n_cpus, uint32_t n_test_nodes) {
    g_topo = numa_tp_topology();
    g_mbind_errno = 0;
    g_mbind_done  = false;

    if (n_test_nodes == 0) {
        const char * env = getenv("GGML_NUMA_TP_TEST_NODES");
        const int    val = env ? atoi(env) : 0;
        n_test_nodes = val > 0 ? (uint32_t) val : 0;
    }
    n_test_nodes = std::min<uint32_t>(n_test_nodes, GGML_NUMA_MAX_NODES);

    if (n_test_nodes > 0) {
        g_topo.n_nodes   = n_test_nodes;
        g_topo.simulated = true;
        for (uint32_t s = 0; s < n_test_nodes; ++s) {
            g_topo.phys[s] = n_nodes > 0 ? (int) (s % n_nodes) : 0;
            const uint32_t first = n_cpus*s/n_test_nodes;
            const uint32_t last  = n_cpus*(s + 1)/n_test_nodes;
            for (uint32_t i = first; i < last; ++i) {
                g_topo.cpus[s].push_back(cpus[i]);
            }
            if (first == last && n_cpus > 0) {
                g_topo.cpus[s].push_back(cpus[s % n_cpus]);
            }
        }
    } else {
        for (uint32_t n = 0; n < n_nodes; ++n) {
            std::vector<uint32_t> usable;
            for (uint32_t i = 0; i < nodes[n].n_cpus; ++i) {
                if (std::find(cpus, cpus + n_cpus, nodes[n].cpus[i]) != cpus + n_cpus) {
                    usable.push_back(nodes[n].cpus[i]);
                }
            }
            if (!usable.empty()) {
                g_topo.phys[g_topo.n_nodes] = (int) n;
                g_topo.cpus[g_topo.n_nodes] = std::move(usable);
                g_topo.n_nodes++;
            }
        }
    }

    for (uint32_t s = 0; s < g_topo.n_nodes; ++s) {
        nodes[s].n_cpus = (uint32_t) g_topo.cpus[s].size();
        std::copy(g_topo.cpus[s].begin(), g_topo.cpus[s].end(), nodes[s].cpus);
    }

    if (g_topo.n_nodes > 1) {
        GGML_LOG_INFO("%s: tensor parallelism over %u %s NUMA nodes\n", __func__, g_topo.n_nodes, g_topo.simulated ? "simulated" : "real");
        for (uint32_t s = 0; s < g_topo.n_nodes; ++s) {
            GGML_LOG_INFO("%s: node %u: %zu CPUs, memory on physical node %d\n", __func__, s, g_topo.cpus[s].size(), g_topo.phys[s]);
        }
    } else {
        GGML_LOG_INFO("%s: only %u usable NUMA node(s), tensor parallelism is off\n", __func__, g_topo.n_nodes);
    }
    return g_topo.n_nodes;
}

uint32_t ggml_numa_tp_n_nodes(void) {
    return g_topo.n_nodes;
}

bool ggml_numa_tp_enabled(void) {
    return g_topo.n_nodes > 1;
}

const char * ggml_numa_tp_mbind_mode(void) {
    if (!g_mbind_done) {
        return "unavailable, first-touch only";
    }
    if (g_mbind_errno != 0) {
        return "partial, first-touch for the rest";
    }
    return g_topo.simulated ? "simulated nodes" : "real";
}

static void numa_tp_pin_thread(uint32_t node) {
#if defined(__gnu_linux__)
    if (g_topo.cpus[node].empty()) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (uint32_t cpu : g_topo.cpus[node]) {
        if (cpu < CPU_SETSIZE) {
            CPU_SET(cpu, &set);
        }
    }
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    GGML_UNUSED(node);
#endif
}

//
// node memory
//

static void * numa_tp_alloc(size_t size, int phys_node, size_t * alloc_size, bool * bound) {
    *bound = false;
#if defined(__linux__)
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    *alloc_size = GGML_PAD(size, page);
    void * ptr = mmap(nullptr, *alloc_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return nullptr;
    }
    int err = ENOSYS;
#if defined(SYS_mbind)
    unsigned long mask[1] = { 1ul << phys_node };
    // the kernel reads maxnode - 1 bits
    if (syscall(SYS_mbind, ptr, *alloc_size, MPOL_BIND, mask, sizeof(mask)*8 + 1, MPOL_MF_STRICT | MPOL_MF_MOVE) == 0) {
        *bound = true;
        g_mbind_done = true;
        return ptr;
    }
    err = errno;
#endif
    if (g_mbind_errno.exchange(err) == 0) {
        GGML_LOG_WARN("%s: mbind to node %d failed (%s), pages are placed by first touch\n", __func__, phys_node, strerror(err));
    }
    return ptr;
#else
    GGML_UNUSED(phys_node);
    *alloc_size = size;
    return ggml_aligned_malloc(size);
#endif
}

static void numa_tp_free(void * ptr, size_t alloc_size) {
    if (ptr == nullptr) {
        return;
    }
#if defined(__linux__)
    munmap(ptr, alloc_size);
#else
    ggml_aligned_free(ptr, alloc_size);
#endif
}

int ggml_numa_tp_page_node(const void * ptr) {
#if defined(__linux__) && defined(SYS_get_mempolicy)
    int node = -1;
    if (syscall(SYS_get_mempolicy, &node, nullptr, 0, ptr, MPOL_F_NODE | MPOL_F_ADDR) == 0) {
        return node;
    }
#else
    GGML_UNUSED(ptr);
#endif
    return -1;
}

// Free plus reclaimable memory of a node. A bound allocation cannot spill to another node, so running out would mean the OOM killer.
static size_t numa_tp_node_available(int phys_node) {
#if defined(__linux__)
    char path[64];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/meminfo", phys_node);
    FILE * f = fopen(path, "r");
    if (f == nullptr) {
        return SIZE_MAX;
    }
    size_t total = 0;
    bool   found = false;
    char   line[256];
    while (fgets(line, sizeof(line), f)) {
        char     key[64];
        uint64_t kib;
        if (sscanf(line, "Node %*d %63[^:]: %" SCNu64, key, &kib) != 2) {
            continue;
        }
        if (strcmp(key, "MemFree") == 0 || strcmp(key, "Active(file)") == 0 || strcmp(key, "Inactive(file)") == 0) {
            total += (size_t) kib*1024;
            found  = true;
        }
    }
    fclose(f);
    return found ? total : SIZE_MAX;
#else
    GGML_UNUSED(phys_node);
    return SIZE_MAX;
#endif
}

static bool numa_tp_node_has_room(int phys_node, size_t size, size_t reserve) {
    if (g_topo.simulated) {
        return true;
    }
    const size_t available = numa_tp_node_available(phys_node);
    return available >= reserve && available - reserve >= size;
}

// Only whole pages strictly inside the range, and only in a read-only file mapping: a writable one may hold private changes.
static void numa_tp_drop_source(const void * data, size_t size) {
#if defined(__linux__)
    const uintptr_t page  = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t first = GGML_PAD((uintptr_t) data, page);
    const uintptr_t last  = ((uintptr_t) data + size) & ~(page - 1);
    if (first >= last) {
        return;
    }
    FILE * f = fopen("/proc/self/maps", "r");
    if (f == nullptr) {
        return;
    }
    char line[4096 + 256];
    while (fgets(line, sizeof(line), f)) {
        uint64_t lo;
        uint64_t hi;
        uint64_t inode;
        char     perms[8];
        if (sscanf(line, "%" SCNx64 "-%" SCNx64 " %7s %*x %*s %" SCNu64, &lo, &hi, perms, &inode) != 4) {
            continue;
        }
        const uintptr_t b = std::max<uintptr_t>(first, (uintptr_t) lo);
        const uintptr_t e = std::min<uintptr_t>(last,  (uintptr_t) hi);
        if (b < e && inode != 0 && perms[1] == '-') {
            madvise((void *) b, e - b, MADV_DONTNEED);
        }
    }
    fclose(f);
#else
    GGML_UNUSED(data);
    GGML_UNUSED(size);
#endif
}

//
// weight layouts
//

static constexpr int64_t NUMA_TP_SLAB_ROWS = 16;

// types stored and computed in whole 16-row slabs (the unit paths of ggml_compute_forward_mul_mat)
static bool numa_tp_is_slab_type(enum ggml_type type) {
    return ggml_is_aif25_v3(type) || ggml_is_aif35_v3(type) || ggml_ai4_rate(type) != 0 || type == GGML_TYPE_AI8H ||
           type == GGML_TYPE_S4G64 || type == GGML_TYPE_AI65NL || ggml_is_aitv(type) || ggml_is_aitvl(type);
}

// types whose blocks along ne[0] are independent, so that a dot product is the sum of the dot products of its parts
static bool numa_tp_is_col_type(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return true;
        default:
            return false;
    }
}

int64_t ggml_numa_tp_min_row_unit(enum ggml_type type) {
    if (numa_tp_is_slab_type(type)) {
        return NUMA_TP_SLAB_ROWS;
    }
    if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
        return 4; // the float gemm kernels need a multiple of 4 rows
    }
    return std::max<int64_t>(1, ggml_get_type_traits_cpu(type)->nrows);
}

static int64_t numa_tp_col_unit(enum ggml_type type) {
    const enum ggml_type vec_dot_type = ggml_get_type_traits_cpu(type)->vec_dot_type;
    return std::max<int64_t>({ 64, ggml_blck_size(type), ggml_blck_size(vec_dot_type) });
}

static bool numa_tp_can_split_rows(const struct ggml_tensor * t) {
    if (t->ne[1] < 2) {
        return false;
    }
    if (numa_tp_is_slab_type(t->type)) {
        return t->ne[1] % NUMA_TP_SLAB_ROWS == 0 && t->ne[1] > NUMA_TP_SLAB_ROWS;
    }
    return ggml_get_type_traits_cpu(t->type)->vec_dot != nullptr && ggml_exl3_bits(t->type) == 0 && !ggml_type_is_exl3_nt(t->type);
}

static bool numa_tp_can_split_cols(const struct ggml_tensor * t, uint32_t n_nodes) {
    return numa_tp_is_col_type(t->type) && t->ne[0]/numa_tp_col_unit(t->type) >= (int64_t) n_nodes;
}

// The slowest node sets the time of the op: few wide blocks can give one node far more columns than the others.
static bool numa_tp_cols_balanced(const struct ggml_tensor * t, uint32_t n_nodes) {
    const int64_t unit     = numa_tp_col_unit(t->type);
    const int64_t n_blocks = (t->ne[0] + unit - 1)/unit;
    return (n_blocks + n_nodes - 1)/n_nodes*unit*n_nodes <= t->ne[0] + t->ne[0]/8;
}

static bool numa_tp_layout_ok(const struct ggml_tensor * t) {
    return t->data != nullptr && t->extra == nullptr && ggml_n_dims(t) >= 2 && t->ne[3] == 1 &&
           t->nb[0] == ggml_type_size(t->type) && t->nb[1] == ggml_row_size(t->type, t->ne[0]) &&
           t->nb[2] == t->nb[1]*t->ne[1] && t->nb[3] == t->nb[2]*t->ne[2] && ggml_nbytes(t) == t->nb[3];
}

static bool numa_tp_starts_with(const std::string & s, const char * prefix) {
    return s.compare(0, strlen(prefix), prefix) == 0;
}

bool ggml_numa_tp_eligible(const struct ggml_tensor * t, enum ggml_numa_tp_split_dim * split) {
    if (!ggml_numa_tp_enabled() || t == nullptr || t->view_src != nullptr || t->op != GGML_OP_NONE || t->buffer == nullptr) {
        return false;
    }
    if (!ggml_backend_buffer_is_host(t->buffer) || ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }

    size_t min_bytes = 1024*1024;
    if (const char * env = getenv("GGML_NUMA_TP_MIN_BYTES")) {
        min_bytes = (size_t) strtoull(env, nullptr, 10);
    }
    if (!numa_tp_layout_ok(t) || ggml_nbytes(t) < min_bytes || !numa_tp_can_split_rows(t)) {
        return false;
    }

    std::string name = t->name;
    const std::string suffix = ".weight";
    if (name.size() <= suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return false;
    }
    name.resize(name.size() - suffix.size());
    // weights that are looked up, added or multiplied elementwise rather than used by a matrix product
    for (const char * skip : { "embd", "norm", "rope", "conv", "scale", "bias", "_map", "_perm", "_idx", "_slot" }) {
        if (name.find(skip) != std::string::npos) {
            return false;
        }
    }

    const size_t dot = name.rfind("blk.");
    if (dot != std::string::npos) {
        const size_t end = name.find('.', dot + 4);
        name = end == std::string::npos ? name : name.substr(end + 1);
    }
    const bool want_col = numa_tp_starts_with(name, "ffn_down") || numa_tp_starts_with(name, "attn_output");
    const uint32_t n_nodes = ggml_numa_tp_n_nodes();
    *split = want_col && numa_tp_can_split_cols(t, n_nodes) && numa_tp_cols_balanced(t, n_nodes) ? GGML_NUMA_TP_SPLIT_COL : GGML_NUMA_TP_SPLIT_ROW;
    return true;
}

//
// registry: open addressing, lock-free readers, writers under a mutex
//

struct numa_tp_slot {
    std::atomic<uintptr_t> key{0};
    std::atomic<ggml_numa_tp_tensor_meta *> meta{nullptr};
};

static constexpr size_t    NUMA_TP_SLOTS     = 1u << 14;
static constexpr size_t    NUMA_TP_MAX_USED  = NUMA_TP_SLOTS/4*3;
static constexpr uintptr_t NUMA_TP_EMPTY     = 0;
static constexpr uintptr_t NUMA_TP_TOMBSTONE = 1;

static numa_tp_slot     g_slots[NUMA_TP_SLOTS];
static std::atomic<int> g_n_active{0};
static size_t           g_n_used = 0; // live slots and tombstones
static std::mutex       g_mutex;

static size_t numa_tp_hash(uintptr_t key) {
    return (size_t) (((uint64_t) key*UINT64_C(0x9E3779B97F4A7C15)) >> 50) & (NUMA_TP_SLOTS - 1);
}

static numa_tp_slot * numa_tp_find(uintptr_t key) {
    for (size_t i = 0, h = numa_tp_hash(key); i < NUMA_TP_SLOTS; ++i, h = (h + 1) & (NUMA_TP_SLOTS - 1)) {
        const uintptr_t k = g_slots[h].key.load(std::memory_order_acquire);
        if (k == key) {
            return &g_slots[h];
        }
        if (k == NUMA_TP_EMPTY) {
            return nullptr;
        }
    }
    return nullptr;
}

static bool numa_tp_matches(const ggml_numa_tp_tensor_meta * m, const struct ggml_tensor * t) {
    return m->type == t->type && memcmp(m->ne, t->ne, sizeof(m->ne)) == 0 && memcmp(m->nb, t->nb, sizeof(m->nb)) == 0;
}

static void numa_tp_free_shards(ggml_numa_tp_tensor_meta * m) {
    for (uint32_t s = 0; s < m->n_nodes; ++s) {
        numa_tp_free(m->shards[s].data, m->shards[s].alloc_size);
    }
    m->n_nodes = 0;
}

struct numa_tp_meta_deleter {
    void operator()(ggml_numa_tp_tensor_meta * m) const {
        numa_tp_free_shards(m);
        delete m;
    }
};

using numa_tp_meta_ptr = std::unique_ptr<ggml_numa_tp_tensor_meta, numa_tp_meta_deleter>;

static void numa_tp_scratch_cache_clear();

static bool numa_tp_plan(ggml_numa_tp_tensor_meta & m) {
    const bool col = m.split == GGML_NUMA_TP_SPLIT_COL;
    const int64_t n    = col ? m.ne[0] : m.ne[1];
    const int64_t unit = col ? numa_tp_col_unit(m.type) : ggml_numa_tp_row_unit(n, (int) m.n_nodes, ggml_numa_tp_min_row_unit(m.type));
    for (uint32_t s = 0; s < m.n_nodes; ++s) {
        ggml_numa_tp_shard & sh = m.shards[s];
        ggml_numa_tp_range(n, unit, (int) s, (int) m.n_nodes, &sh.begin, &sh.end);
        const int64_t len = sh.end - sh.begin;
        sh.phys_node = g_topo.phys[s];
        sh.nb[0] = m.nb[0];
        sh.nb[1] = col ? ggml_row_size(m.type, len) : m.nb[1];
        sh.nb[2] = sh.nb[1]*(size_t) (col ? m.ne[1] : len);
        sh.nb[3] = sh.nb[2]*(size_t) m.ne[2];
        sh.size  = sh.nb[3];
        if (sh.size == 0) {
            continue;
        }
        if (!numa_tp_node_has_room(sh.phys_node, sh.size, (size_t) 1 << 30)) {
            return false;
        }
        sh.data = numa_tp_alloc(sh.size + NUMA_TP_TAIL_PAD, sh.phys_node, &sh.alloc_size, &sh.bound);
        if (sh.data == nullptr) {
            return false;
        }
    }
    return true;
}

// rows [first, last) of the shard, counted over all slices
static void numa_tp_copy_rows(const ggml_numa_tp_tensor_meta & m, const ggml_numa_tp_shard & sh, int64_t first, int64_t last) {
    const bool    col    = m.split == GGML_NUMA_TP_SPLIT_COL;
    const int64_t n_rows = col ? m.ne[1] : sh.end - sh.begin;
    const size_t  offset = col ? ggml_row_size(m.type, sh.begin) : (size_t) sh.begin*m.nb[1];
    for (int64_t r = first; r < last; ++r) {
        const char * src = (const char *) m.base + offset + (size_t) (r / n_rows)*m.nb[2] + (size_t) (r % n_rows)*m.nb[1];
        memcpy((char *) sh.data + (size_t) r*sh.nb[1], src, sh.nb[1]);
    }
}

// The copy is the first touch of the pages, so it runs on threads pinned to the node.
static void numa_tp_copy(const ggml_numa_tp_tensor_meta & m) {
    std::vector<std::thread> threads;
    for (uint32_t s = 0; s < m.n_nodes; ++s) {
        const ggml_numa_tp_shard & sh = m.shards[s];
        if (sh.data == nullptr) {
            continue;
        }
        const int64_t n_rows  = (int64_t) (sh.size/sh.nb[1]);
        const size_t  n_cpus  = std::max<size_t>(1, g_topo.cpus[s].size());
        const int     n_parts = (int) std::min<size_t>({ 4, n_cpus, sh.size/(8*1024*1024) + 1, (size_t) n_rows });
        for (int i = 0; i < n_parts; ++i) {
            const int64_t first = n_rows*i/n_parts;
            const int64_t last  = n_rows*(i + 1)/n_parts;
            try {
                threads.emplace_back([&m, &sh, s, first, last] {
                    numa_tp_pin_thread(s);
                    numa_tp_copy_rows(m, sh, first, last);
                });
            } catch (const std::exception &) {
                numa_tp_copy_rows(m, sh, first, last);
            }
        }
    }
    for (auto & t : threads) {
        t.join();
    }
}

const struct ggml_numa_tp_tensor_meta * ggml_numa_tp_register(
        const struct ggml_tensor * t, enum ggml_numa_tp_split_dim split, bool drop_source) {
    if (!ggml_numa_tp_enabled() || t == nullptr || !numa_tp_layout_ok(t) || !numa_tp_can_split_rows(t)) {
        return nullptr;
    }
    const uintptr_t key = (uintptr_t) t->data;

    std::lock_guard<std::mutex> lock(g_mutex);
    if (numa_tp_slot * slot = numa_tp_find(key)) {
        ggml_numa_tp_tensor_meta * m = slot->meta.load(std::memory_order_relaxed);
        if (m->n_nodes == 0 || !numa_tp_matches(m, t)) {
            return nullptr;
        }
        m->refs++;
        return m;
    }
    if (g_n_used >= NUMA_TP_MAX_USED) {
        return nullptr;
    }

    numa_tp_meta_ptr meta(new (std::nothrow) ggml_numa_tp_tensor_meta());
    if (!meta) {
        return nullptr;
    }
    meta->base    = t->data;
    meta->type    = t->type;
    meta->split   = numa_tp_can_split_cols(t, g_topo.n_nodes) ? split : GGML_NUMA_TP_SPLIT_ROW;
    meta->n_nodes = g_topo.n_nodes;
    meta->refs    = 1;
    std::copy(t->ne, t->ne + GGML_MAX_DIMS, meta->ne);
    std::copy(t->nb, t->nb + GGML_MAX_DIMS, meta->nb);
    if (!numa_tp_plan(*meta)) {
        return nullptr;
    }
    numa_tp_copy(*meta);
    if (drop_source) {
        numa_tp_drop_source(t->data, ggml_nbytes(t));
    }

    size_t h = numa_tp_hash(key);
    uintptr_t k;
    while ((k = g_slots[h].key.load(std::memory_order_relaxed)) != NUMA_TP_EMPTY && k != NUMA_TP_TOMBSTONE) {
        h = (h + 1) & (NUMA_TP_SLOTS - 1);
    }
    if (k == NUMA_TP_EMPTY) {
        g_n_used++;
    }
    ggml_numa_tp_tensor_meta * res = meta.release();
    g_slots[h].meta.store(res, std::memory_order_relaxed);
    g_slots[h].key.store(key, std::memory_order_release);
    g_n_active.fetch_add(1, std::memory_order_release);
    return res;
}

static void numa_tp_dec_active() {
    if (g_n_active.fetch_sub(1, std::memory_order_release) == 1) {
        numa_tp_scratch_cache_clear();
    }
}

void ggml_numa_tp_invalidate(const void * data) {
    std::lock_guard<std::mutex> lock(g_mutex);
    numa_tp_slot * slot = data ? numa_tp_find((uintptr_t) data) : nullptr;
    ggml_numa_tp_tensor_meta * m = slot ? slot->meta.load(std::memory_order_relaxed) : nullptr;
    if (m == nullptr || m->n_nodes == 0) {
        return;
    }
    numa_tp_free_shards(m);
    numa_tp_dec_active();
}

void ggml_numa_tp_unregister(const void * data) {
    std::lock_guard<std::mutex> lock(g_mutex);
    numa_tp_slot * slot = data ? numa_tp_find((uintptr_t) data) : nullptr;
    if (slot == nullptr) {
        return;
    }
    ggml_numa_tp_tensor_meta * m = slot->meta.load(std::memory_order_relaxed);
    if (--m->refs > 0) {
        return;
    }
    const bool active = m->n_nodes > 0;
    slot->key.store(NUMA_TP_TOMBSTONE, std::memory_order_release);
    slot->meta.store(nullptr, std::memory_order_relaxed);
    numa_tp_meta_deleter()(m);

    // no probe sequence continues past an empty slot, so tombstones in front of one can be reused as empty
    size_t h = (size_t) (slot - g_slots);
    if (g_slots[(h + 1) & (NUMA_TP_SLOTS - 1)].key.load(std::memory_order_relaxed) == NUMA_TP_EMPTY) {
        while (g_slots[h].key.load(std::memory_order_relaxed) == NUMA_TP_TOMBSTONE) {
            g_slots[h].key.store(NUMA_TP_EMPTY, std::memory_order_release);
            g_n_used--;
            h = (h - 1) & (NUMA_TP_SLOTS - 1);
        }
    }
    if (active) {
        numa_tp_dec_active();
    }
}

bool ggml_numa_tp_active(void) {
    return g_n_active.load(std::memory_order_acquire) > 0;
}

const struct ggml_numa_tp_tensor_meta * ggml_numa_tp_lookup(const struct ggml_tensor * t) {
    if (!ggml_numa_tp_active() || t->data == nullptr) {
        return nullptr;
    }
    const numa_tp_slot * slot = numa_tp_find((uintptr_t) t->data);
    const ggml_numa_tp_tensor_meta * m = slot ? slot->meta.load(std::memory_order_relaxed) : nullptr;
    return m && m->n_nodes > 0 && numa_tp_matches(m, t) ? m : nullptr;
}

const struct ggml_numa_tp_api * ggml_numa_tp_get_api(void) {
    static const struct ggml_numa_tp_api api = {
        /* .enabled         = */ ggml_numa_tp_enabled,
        /* .n_nodes         = */ ggml_numa_tp_n_nodes,
        /* .mbind_mode      = */ ggml_numa_tp_mbind_mode,
        /* .eligible        = */ ggml_numa_tp_eligible,
        /* .register_tensor = */ ggml_numa_tp_register,
        /* .unregister      = */ ggml_numa_tp_unregister,
        /* .invalidate      = */ ggml_numa_tp_invalidate,
    };
    return &api;
}

//
// work split
//

int ggml_numa_tp_slab_parts(const struct ggml_compute_params * params, const struct ggml_tensor * weight, int64_t n_slabs,
        struct ggml_numa_tp_slab_part parts[GGML_NUMA_MAX_NODES]) {
    const ggml_numa_tp_tensor_meta * m = params->use_ref ? nullptr : ggml_numa_tp_lookup(weight);
    if (m == nullptr) {
        parts[0] = { (const char *) weight->data, weight->nb[2], weight->nb[3], 0, params->ith, n_slabs, params->nth };
        return 1;
    }
    int n_parts = 0;
    for (uint32_t s = 0; s < m->n_nodes; ++s) {
        const ggml_numa_tp_shard & sh = m->shards[s];
        int idx;
        int cnt;
        if (sh.data == nullptr || !ggml_numa_tp_thread_slot(m->n_nodes, s, params->ith, params->nth, &idx, &cnt)) {
            continue;
        }
        const int64_t origin = sh.begin/NUMA_TP_SLAB_ROWS;
        int64_t begin;
        int64_t end;
        ggml_numa_tp_range(sh.end/NUMA_TP_SLAB_ROWS - origin, 1, idx, cnt, &begin, &end);
        parts[n_parts++] = { (const char *) sh.data, sh.nb[2], sh.nb[3], origin, origin + begin, origin + end, 1 };
    }
    return n_parts;
}

//
// scratch
//

struct ggml_numa_tp_scratch {
    uint32_t n_nodes = 0;
    size_t   size    = 0;
    int      phys[GGML_NUMA_MAX_NODES]       = {};
    void   * data[GGML_NUMA_MAX_NODES]       = {};
    size_t   alloc_size[GGML_NUMA_MAX_NODES] = {};

    void clear() {
        for (uint32_t s = 0; s < n_nodes; ++s) {
            numa_tp_free(data[s], alloc_size[s]);
            data[s] = nullptr;
        }
        n_nodes = 0;
        size    = 0;
    }

    ~ggml_numa_tp_scratch() {
        clear();
    }
};

// buffers of freed threadpools: a graph computed without a threadpool creates and frees one every time
static std::vector<std::unique_ptr<ggml_numa_tp_scratch>> g_scratch_cache;
static std::mutex g_scratch_mutex;

static void numa_tp_scratch_cache_clear() {
    std::lock_guard<std::mutex> lock(g_scratch_mutex);
    g_scratch_cache.clear();
}

bool ggml_numa_tp_scratch_reserve(struct ggml_numa_tp_scratch ** scratch, uint32_t n_nodes, size_t size) {
    if (*scratch == nullptr) {
        std::lock_guard<std::mutex> lock(g_scratch_mutex);
        if (!g_scratch_cache.empty()) {
            *scratch = g_scratch_cache.back().release();
            g_scratch_cache.pop_back();
        } else {
            *scratch = new (std::nothrow) ggml_numa_tp_scratch();
        }
    }
    ggml_numa_tp_scratch * sc = *scratch;
    if (sc == nullptr) {
        return false;
    }
    if (sc->n_nodes == n_nodes && sc->size >= size && std::equal(sc->phys, sc->phys + n_nodes, g_topo.phys)) {
        return true;
    }
    size = std::max(size, sc->n_nodes == n_nodes ? sc->size + sc->size/2 : 0);
    sc->clear();
    sc->n_nodes = n_nodes;
    sc->size    = size;
    for (uint32_t s = 0; s < n_nodes; ++s) {
        bool bound;
        sc->phys[s] = g_topo.phys[s];
        // a smaller reserve than for the weights, which may have used up all the memory above theirs
        const bool room = numa_tp_node_has_room(sc->phys[s], size, (size_t) 256 << 20);
        sc->data[s] = room ? numa_tp_alloc(size, sc->phys[s], &sc->alloc_size[s], &bound) : nullptr;
        if (sc->data[s] == nullptr) {
            delete sc;
            *scratch = nullptr;
            return false;
        }
    }
    return true;
}

void * ggml_numa_tp_scratch_data(const struct ggml_numa_tp_scratch * scratch, uint32_t node) {
    return scratch->data[node];
}

void ggml_numa_tp_scratch_free(struct ggml_numa_tp_scratch * scratch) {
    if (scratch == nullptr) {
        return;
    }
    std::unique_ptr<ggml_numa_tp_scratch> owned(scratch);
    std::lock_guard<std::mutex> lock(g_scratch_mutex);
    if (ggml_numa_tp_active() && g_scratch_cache.size() < 8) {
        g_scratch_cache.push_back(std::move(owned));
    }
}
