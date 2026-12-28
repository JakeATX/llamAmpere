#pragma once

// Tables of slots for static per-context device memory (arrival counters, small scratch rings).
// A backend context takes a slot on its first use and keeps it until it is destroyed; the destructor of the context gives it
// back (release). Without that, a process that makes many contexts (a server that sleeps and wakes, a program that loads model after
// model) runs out of slots, and every later context silently takes the paths for "no slot", which are slower and round differently.
//
// The tables and the list of them are never destroyed: a context can outlive the static objects of this library at process exit.

#include "ggml-impl.h"

#include <mutex>
#include <unordered_map>
#include <vector>

class ggml_cuda_slot_table {
public:
    ggml_cuda_slot_table(const char * name, int n_slots) : name(name), used((size_t) n_slots, false) {
        std::lock_guard<std::mutex> lock(tables_mtx());
        tables().push_back(this);
    }

    // the slot of this key (a backend context or one of its streams); -1 when every slot belongs to a living key
    int get(const void * key) {
        std::lock_guard<std::mutex> lock(mtx);
        const auto it = slots.find(key);
        if (it != slots.end()) {
            return it->second;
        }
        for (size_t s = 0; s < used.size(); ++s) {
            if (!used[s]) {
                used[s] = true;
                slots.emplace(key, (int) s);
                return (int) s;
            }
        }
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("[CTX-SLOTS] %s: all %zu slots are in use, further contexts take the path without a slot\n", name, used.size());
        }
        return -1;
    }

    // true when a table holds a slot for this key
    static bool holds(const void * key) {
        std::lock_guard<std::mutex> lock(tables_mtx());
        for (ggml_cuda_slot_table * t : tables()) {
            std::lock_guard<std::mutex> tlock(t->mtx);
            if (t->slots.count(key) != 0) {
                return true;
            }
        }
        return false;
    }

    // gives the slots of this key back; no launch that uses them may still be running
    static void release(const void * key) {
        std::lock_guard<std::mutex> lock(tables_mtx());
        for (ggml_cuda_slot_table * t : tables()) {
            std::lock_guard<std::mutex> tlock(t->mtx);
            const auto it = t->slots.find(key);
            if (it != t->slots.end()) {
                t->used[(size_t) it->second] = false;
                t->slots.erase(it);
            }
        }
    }

private:
    static std::mutex & tables_mtx() {
        static std::mutex * m = new std::mutex;
        return *m;
    }
    static std::vector<ggml_cuda_slot_table *> & tables() {
        static std::vector<ggml_cuda_slot_table *> * v = new std::vector<ggml_cuda_slot_table *>;
        return *v;
    }

    const char *                          name;
    std::mutex                            mtx;
    std::vector<bool>                     used;
    std::unordered_map<const void *, int> slots;
    bool                                  warned = false;
};
