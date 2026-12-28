#pragma once

// Crash flight recorder: the last GGML_CUDA_FLIGHT_NODES nodes each backend context dispatched, printed by ggml_cuda_error.
// CUDA errors are asynchronous: the failing call often only reports work launched earlier, possibly by another context.
// The rings are static storage that is never freed, so a dump takes no lock and is safe while another thread destroys its
// context. Each ring has one writer (the thread computing on that context); an entry being written during a dump may print
// mixed fields. Host code with no CUDA headers, so tests/test-cuda-flight-recorder.cpp checks it on the CPU.

#include "ggml.h"

#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define GGML_CUDA_FLIGHT_NODES 32
#define GGML_CUDA_FLIGHT_RINGS 64 // contexts past this many are not recorded

enum ggml_cuda_flight_mode : int32_t {
    GGML_CUDA_FLIGHT_EAGER,
    GGML_CUDA_FLIGHT_CAPTURE,
    GGML_CUDA_FLIGHT_REPLAY, // launch of a whole captured graph; the entry shows the graph's last node
};

struct ggml_cuda_flight_entry {
    char    name[GGML_MAX_NAME];
    int64_t ne[4];
    int64_t src_ne[2];
    int64_t rows;     // batch rows of the graph, -1 = unknown
    int32_t op;
    int32_t type;
    int32_t src_type; // -1 = no src0
    int32_t mode;
    int32_t node;
    int32_t n_nodes;
    int32_t n_fused;  // nodes covered by the launch
};

struct ggml_cuda_flight_ring {
    std::atomic<const void *> owner;
    std::atomic<uint64_t>     n; // nodes recorded so far
    int                       device;
    char                      label[16];
    ggml_cuda_flight_entry    entries[GGML_CUDA_FLIGHT_NODES];

    void record(const ggml_tensor * t, ggml_cuda_flight_mode mode, int node, int n_nodes, int64_t rows) {
        const uint64_t cur = n.load(std::memory_order_relaxed);
        ggml_cuda_flight_entry & e = entries[cur % GGML_CUDA_FLIGHT_NODES];
        const ggml_tensor * src = t->src[0];
        memcpy(e.name, t->name, sizeof(e.name));
        memcpy(e.ne, t->ne, sizeof(e.ne));
        e.src_ne[0] = src ? src->ne[0] : 0;
        e.src_ne[1] = src ? src->ne[1] : 0;
        e.rows      = rows;
        e.op        = t->op;
        e.type      = t->type;
        e.src_type  = src ? (int32_t) src->type : -1;
        e.mode      = mode;
        e.node      = node;
        e.n_nodes   = n_nodes;
        e.n_fused   = 1;
        n.store(cur + 1, std::memory_order_release);
    }

    // the last recorded node was the head of a fused launch
    void fused(int n_fused) {
        entries[(n.load(std::memory_order_relaxed) - 1) % GGML_CUDA_FLIGHT_NODES].n_fused = n_fused;
    }

    void set_label(const char * s, size_t len) {
        snprintf(label, sizeof(label), "%.*s", (int) (len < sizeof(label) ? len : sizeof(label) - 1), s);
    }
};

struct ggml_cuda_flight_recorder {
    ggml_cuda_flight_ring rings[GGML_CUDA_FLIGHT_RINGS];

    ggml_cuda_flight_ring * find(const void * ctx) {
        for (auto & r : rings) {
            if (r.owner.load(std::memory_order_acquire) == ctx) {
                return &r;
            }
        }
        return nullptr;
    }

    void claim(const void * ctx, int device) {
        for (auto & r : rings) {
            const void * expected = nullptr;
            if (r.owner.compare_exchange_strong(expected, ctx, std::memory_order_acq_rel)) {
                r.device = device;
                return;
            }
        }
    }

    void release(const void * ctx) {
        if (ggml_cuda_flight_ring * r = find(ctx)) {
            r->n.store(0, std::memory_order_relaxed);
            r->label[0] = '\0';
            r->owner.store(nullptr, std::memory_order_release);
        }
    }

    // oldest to newest for every live context that has dispatched something
    void dump(FILE * out) const {
        static const char * const modes[] = { "eager", "capture", "replay" };
        for (const auto & r : rings) {
            const void *   ctx = r.owner.load(std::memory_order_acquire);
            const uint64_t n   = r.n.load(std::memory_order_acquire);
            if (ctx == nullptr || n == 0) {
                continue;
            }
            const uint64_t first = n > GGML_CUDA_FLIGHT_NODES ? n - GGML_CUDA_FLIGHT_NODES : 0;
            fprintf(out, "flight recorder: device %d, context %p (%.*s), last %d of %" PRIu64 " dispatched nodes, newest last\n",
                    r.device, ctx, (int) sizeof(r.label), r.label[0] ? r.label : "unlabeled", (int) (n - first), n);
            for (uint64_t i = first; i < n; ++i) {
                const ggml_cuda_flight_entry & e = r.entries[i % GGML_CUDA_FLIGHT_NODES];
                fprintf(out, "  [%3d] %-7s node %d/%d rows %" PRId64 " fused %d: %s '%.*s' %s [%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "]",
                        -(int) (n - 1 - i), modes[e.mode], e.node, e.n_nodes, e.rows, e.n_fused, ggml_op_name((ggml_op) e.op),
                        (int) sizeof(e.name), e.name, ggml_type_name((ggml_type) e.type), e.ne[0], e.ne[1], e.ne[2], e.ne[3]);
                if (e.src_type >= 0) {
                    fprintf(out, " src0 %s [%" PRId64 ",%" PRId64 "]", ggml_type_name((ggml_type) e.src_type), e.src_ne[0], e.src_ne[1]);
                }
                fputc('\n', out);
            }
        }
        fflush(out);
    }
};
