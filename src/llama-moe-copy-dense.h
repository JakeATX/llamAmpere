#pragma once

// fork (GS12): dense penalty table for expert copy coalescing. LLAMA_MOE_COPY_DENSE=1, default off.
//
// Where: the scheduler's expert copy callback (llama_context::sched_copy_experts), the path a prompt chunk takes when a
// MUL_MAT_ID on host-resident experts is offloaded and no prompt streamer serves it. It uploads only the experts the
// chunk routes to, one copy per run of consecutive used experts (plus a 512 B pad copy inside the same call).
//
// Spec. Two used runs separated by a gap of unused experts can go up as ONE dense copy that also carries the gap.
//   cost of the dense copy  = gap bytes sent over the link for nothing (the "dense penalty")
//   cost of the split copy  = one more copy call (driver call, and for pageable memory a staged, blocking copy)
// A gap is bridged when gap_experts * expert_size <= the table entry of the memory the experts sit in:
//   row 0  pageable host experts (model file pages or plain RAM): the gap pages may also not be resident, so the
//          entry is the smaller one
//   row 1  page-locked host experts (LLAMA_INK_HOST_PIN): DMA straight from RAM, resident by construction
// Defaults are ESTIMATES (one copy call ~ 20-30 us against ~5 GiB/s pageable, ~8 us against ~20 GiB/s pinned), not
// measurements: LLAMA_MOE_COPY_DENSE_KIB="<pageable>,<pinned>" (KiB, one value sets both) overrides the table for the gate.
//
// Exactness. The gap bytes are the real weights of experts no route of the chunk reads; the destination is the
// scheduler's copy of the expert stack, where those experts are otherwise left as they were. The used experts and the
// 512 B after each run get the same bytes as before (the pad of a bridged run is the first bytes of the next expert,
// which is what the split copy sent). So the outputs are token-identical; only the number and size of the copies change.
// Off (unset or 0): the caller keeps its own loop and none of this runs.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

struct llama_moe_copy_dense_table {
    bool   on = false;
    size_t gap_bytes[2] = { (size_t) 128 << 10, (size_t) 192 << 10 }; // [pageable, page-locked]: estimates, see above
};

// parse the two env values (nullptr = unset). Malformed or negative KiB values keep the default row.
inline llama_moe_copy_dense_table llama_moe_copy_dense_parse(const char * on, const char * kib) {
    llama_moe_copy_dense_table t;
    t.on = on != nullptr && atoi(on) != 0;
    if (kib != nullptr && *kib != '\0') {
        char * end = nullptr;
        const long long a = strtoll(kib, &end, 10);
        const bool ok_a = end != kib && a >= 0 && a <= ((long long) 1 << 30);
        long long b = a;
        bool ok_b = ok_a;
        if (end != nullptr && *end == ',') {
            const char * p = end + 1;
            b = strtoll(p, &end, 10);
            ok_b = end != p && b >= 0 && b <= ((long long) 1 << 30);
        }
        if (ok_a) { t.gap_bytes[0] = (size_t) a << 10; }
        if (ok_b) { t.gap_bytes[1] = (size_t) b << 10; }
    }
    return t;
}

inline const llama_moe_copy_dense_table & llama_moe_copy_dense_get() {
    static const llama_moe_copy_dense_table t = llama_moe_copy_dense_parse(getenv("LLAMA_MOE_COPY_DENSE"), getenv("LLAMA_MOE_COPY_DENSE_KIB"));
    return t;
}

struct llama_moe_copy_dense_run {
    int64_t last        = 0; // last expert of the run (used)
    int64_t n_gaps      = 0; // gaps bridged inside [first, last]
    int64_t gap_experts = 0; // unused experts carried by them
};

// The dense run that starts at the used expert `first`: consecutive used experts, extended over every following gap of
// unused experts whose bytes fit max_gap_bytes and that a used expert follows. max_gap_bytes == 0 gives the plain run
// of consecutive used experts (no gap is ever bridged). A trailing gap (no used expert after it) is never taken.
template <typename used_t>
inline llama_moe_copy_dense_run llama_moe_copy_dense_extend(const used_t & used, int64_t n_expert, int64_t first,
                                                            size_t expert_size, size_t max_gap_bytes) {
    llama_moe_copy_dense_run r;
    r.last = first;
    for (;;) {
        while (r.last + 1 < n_expert && used[r.last + 1]) {
            r.last++;
        }
        int64_t next = r.last + 1;
        while (next < n_expert && !used[next]) {
            next++;
        }
        const int64_t gap = next - r.last - 1;
        if (next >= n_expert || gap <= 0 || expert_size == 0 || (size_t) gap > max_gap_bytes / expert_size) {
            return r;
        }
        r.n_gaps++;
        r.gap_experts += gap;
        r.last = next;
    }
}
