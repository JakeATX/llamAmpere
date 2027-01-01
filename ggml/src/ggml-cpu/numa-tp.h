#pragma once

// NUMA tensor parallelism for the CPU backend (--numa tp).
// Every eligible weight is copied into one shard per NUMA node, in memory bound to that node. The compute threads are split
// into one contiguous group per node, and each group reads only the shard of its own node.
//   row split: a node owns a range of output rows (ne[1]) and writes it straight into dst
//   col split: a node owns a range of input elements (ne[0]) and writes a partial sum, reduced after one barrier

#include "ggml.h"
#include "ggml-backend.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_NUMA_MAX_NODES 8
#define GGML_NUMA_MAX_CPUS 512

struct ggml_numa_node {
    uint32_t cpus[GGML_NUMA_MAX_CPUS]; // hardware threads on this node
    uint32_t n_cpus;
};

enum ggml_numa_tp_split_dim {
    GGML_NUMA_TP_SPLIT_ROW = 0, // ne[1]
    GGML_NUMA_TP_SPLIT_COL = 1, // ne[0], in whole blocks
};

struct ggml_numa_tp_shard {
    void  * data;       // NULL when the node owns nothing
    size_t  size;       // weight bytes
    size_t  alloc_size; // allocated bytes
    int64_t begin;      // first row (row split) or first element of a row (col split)
    int64_t end;
    size_t  nb[GGML_MAX_DIMS];
    int     phys_node;  // node the memory was bound to
    bool    bound;      // false: placed by first touch only
};

struct ggml_numa_tp_tensor_meta {
    const void * base; // data pointer of the original tensor
    enum ggml_type type;
    enum ggml_numa_tp_split_dim split;
    int64_t  ne[GGML_MAX_DIMS];
    size_t   nb[GGML_MAX_DIMS];
    uint32_t n_nodes; // 0: invalidated, no shards left
    int      refs;
    struct ggml_numa_tp_shard shards[GGML_NUMA_MAX_NODES];
};

//
// topology
//

// false when GGML_NUMA_TP=0
GGML_BACKEND_API bool ggml_numa_tp_allowed(void);

// Turns the detected nodes into the nodes used for sharding and returns their number (0 or 1: sharding stays off).
// Nodes without a usable CPU are dropped. n_test_nodes > 0, or GGML_NUMA_TP_TEST_NODES, splits the usable CPUs over that
// many simulated nodes instead.
uint32_t ggml_numa_tp_init(struct ggml_numa_node * nodes, uint32_t n_nodes, const uint32_t * cpus, uint32_t n_cpus, uint32_t n_test_nodes);

GGML_BACKEND_API uint32_t ggml_numa_tp_n_nodes(void);
GGML_BACKEND_API bool     ggml_numa_tp_enabled(void); // more than one node

// For tests: re-runs the NUMA detection with GGML_NUMA_STRATEGY_TP and n_nodes simulated nodes (0: the real ones).
// No shard may be registered and no graph may be running.
GGML_BACKEND_API void ggml_numa_tp_test_init(uint32_t n_nodes);

//
// shard registry, keyed by the data pointer of the original tensor
//

// true when the tensor is worth sharding by its name, type, shape, size and buffer; split is the suggested dimension
GGML_BACKEND_API bool ggml_numa_tp_eligible(const struct ggml_tensor * tensor, enum ggml_numa_tp_split_dim * split);

// Copies the tensor into node-local shards. Falls back to a row split when the columns cannot be split.
// drop_source: release the resident pages of the original when they belong to a read-only file mapping.
// Returns NULL when the tensor cannot be sharded, which leaves it on the normal path.
// Registering the same tensor again adds a reference.
GGML_BACKEND_API const struct ggml_numa_tp_tensor_meta * ggml_numa_tp_register(
        const struct ggml_tensor * tensor, enum ggml_numa_tp_split_dim split, bool drop_source);

// Drops one reference. Must be called before the original data is freed, while no graph reads the tensor.
GGML_BACKEND_API void ggml_numa_tp_unregister(const void * data);

// Frees the shards for all holders of a reference, for callers that change the original data. Lookups fail and the tensor
// cannot be registered again until every holder has unregistered it. No graph may read the tensor during the call.
GGML_BACKEND_API void ggml_numa_tp_invalidate(const void * data);

// true when at least one tensor has shards
GGML_BACKEND_API bool ggml_numa_tp_active(void);

// lock-free; NULL when the tensor has no shards or its type or shape differs from the registered one
GGML_BACKEND_API const struct ggml_numa_tp_tensor_meta * ggml_numa_tp_lookup(const struct ggml_tensor * tensor);

// how the shards are placed, for logs
GGML_BACKEND_API const char * ggml_numa_tp_mbind_mode(void);

// node that holds the page at ptr, -1 when unknown
GGML_BACKEND_API int ggml_numa_tp_page_node(const void * ptr);

// for libllama, which reaches the CPU backend through ggml_backend_reg_get_proc_address("ggml_backend_cpu_numa_tp_api")
struct ggml_numa_tp_api {
    bool         (*enabled)   (void);
    uint32_t     (*n_nodes)   (void);
    const char * (*mbind_mode)(void);
    bool         (*eligible)  (const struct ggml_tensor * tensor, enum ggml_numa_tp_split_dim * split);
    const struct ggml_numa_tp_tensor_meta * (*register_tensor)(const struct ggml_tensor * tensor, enum ggml_numa_tp_split_dim split, bool drop_source);
    void         (*unregister)(const void * data);
    void         (*invalidate)(const void * data);
};

typedef const struct ggml_numa_tp_api * (*ggml_numa_tp_api_t)(void);

const struct ggml_numa_tp_api * ggml_numa_tp_get_api(void);

//
// work split
//

// node of thread ith: contiguous groups, the first nth % n_nodes groups have one more thread
static inline uint32_t ggml_numa_tp_thread_node(uint32_t n_nodes, int ith, int nth) {
    const int n = (int) n_nodes;
    if (nth <= n) {
        return (uint32_t) ith;
    }
    const int base  = nth / n;
    const int extra = nth % n;
    const int split = extra*(base + 1);
    return (uint32_t) (ith < split ? ith / (base + 1) : extra + (ith - split) / base);
}

// true when thread ith works on this node, as thread idx of cnt. A node without a thread of its own goes to thread node % nth.
static inline bool ggml_numa_tp_thread_slot(uint32_t n_nodes, uint32_t node, int ith, int nth, int * idx, int * cnt) {
    const int n = (int) n_nodes;
    const int s = (int) node;
    if (nth < n) {
        *idx = 0;
        *cnt = 1;
        return s % nth == ith;
    }
    const int base  = nth / n;
    const int extra = nth % n;
    const int first = s*base + (s < extra ? s : extra);
    *cnt = base + (s < extra ? 1 : 0);
    *idx = ith - first;
    return *idx >= 0 && *idx < *cnt;
}

// part idx of cnt of [0, n), cut at multiples of unit
static inline void ggml_numa_tp_range(int64_t n, int64_t unit, int idx, int cnt, int64_t * begin, int64_t * end) {
    const int64_t n_units = (n + unit - 1) / unit;
    const int64_t b = n_units*idx/cnt*unit;
    const int64_t e = n_units*(idx + 1)/cnt*unit;
    *begin = b < n ? b : n;
    *end   = e < n ? e : n;
}

// Largest unit of at most 16 rows (a cache line of dst) that keeps the biggest of cnt parts within 1/8 of the mean.
static inline int64_t ggml_numa_tp_row_unit(int64_t n, int cnt, int64_t min_unit) {
    int64_t unit = 16;
    while (unit > min_unit && (((n + unit - 1)/unit + cnt - 1)/cnt)*unit*cnt > n + n/8) {
        unit /= 2;
    }
    return unit > min_unit ? unit : min_unit;
}

// smallest number of rows that can be split off without changing the kernel that computes them
int64_t ggml_numa_tp_min_row_unit(enum ggml_type type);

// 16-row slab types: the slabs of a weight that one thread computes, from the original data or from the shards
struct ggml_numa_tp_slab_part {
    const char * data; // slab `origin` of slice 0
    size_t  nb2;
    size_t  nb3;
    int64_t origin;
    int64_t begin;     // for (g = begin; g < end; g += step), the weight slab is g - origin
    int64_t end;
    int64_t step;
};

struct ggml_compute_params;

int ggml_numa_tp_slab_parts(const struct ggml_compute_params * params, const struct ggml_tensor * weight, int64_t n_slabs,
        struct ggml_numa_tp_slab_part parts[GGML_NUMA_MAX_NODES]);

//
// node-local partial sums of the col split, owned by a threadpool
//

struct ggml_numa_tp_scratch;

// Makes room for size bytes on each node. On failure *scratch is freed and set to NULL.
bool   ggml_numa_tp_scratch_reserve(struct ggml_numa_tp_scratch ** scratch, uint32_t n_nodes, size_t size);
void * ggml_numa_tp_scratch_data(const struct ggml_numa_tp_scratch * scratch, uint32_t node);
void   ggml_numa_tp_scratch_free(struct ggml_numa_tp_scratch * scratch);

#ifdef __cplusplus
}
#endif
