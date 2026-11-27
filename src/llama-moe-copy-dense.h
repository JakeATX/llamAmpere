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
//
// Cached-gap row (W-SPEC item 5), LLAMA_MOE_COPY_DENSE_CACHED=1, default off, independent of the flag above. Inside one
// run, a short stretch of experts the MoE cache holds splits the upload into upload + device copy + upload. When an
// upload is pending before the stretch, the expert right after it is NOT cached (so the upload really goes on after it),
// and all stretches re-uploaded into this one pending upload together fit row 2 (default 128 KiB, an ESTIMATE; third
// value of LLAMA_MOE_COPY_DENSE_KIB), the stretch goes up from the host with the rest. Exact as long as the cache bank
// holds the host bytes of those experts (it is a plain copy of them; the identity gate checks it).
// Experts larger than the row are never re-uploaded: with 0.3-1.3 MB experts the default row engages nothing.
//
// Boot calibration (W-SPEC item 3), LLAMA_MOE_COPY_DENSE_CAL=1, default off, read only when one of the two flags above is
// on and LLAMA_MOE_COPY_DENSE_KIB is unset. On the first copy from pageable (or page-locked) host experts the callback
// times, synchronized, a few small copies (the call cost) and one large copy (the link rate) of the real expert bytes
// into their own place in the destination (the same bytes the copies send anyway), and sets that memory kind's row
// to the bytes the link moves in one call's time, and the cached row to twice that (a re-upload saves two calls: the
// device copy and the second upload). A warm-up copy of the same bytes runs first, so file-backed pages are resident
// before the timed copies (no page fault inside the timing). One result per (device, memory kind). Cost: a few ms once.
// LLAMA_MOE_COPY_DENSE_CAL=1 alone (no other flag) only measures and logs: the copies themselves are unchanged.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

struct llama_moe_copy_dense_table {
    bool   on = false;
    size_t gap_bytes[3] = { (size_t) 128 << 10, (size_t) 192 << 10, (size_t) 128 << 10 }; // [pageable, page-locked, cached]: estimates
    bool   cached = false; // LLAMA_MOE_COPY_DENSE_CACHED=1
    bool   cal    = false; // LLAMA_MOE_COPY_DENSE_CAL=1 (and no KIB override)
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
        if (end != nullptr && *end == ',') { // third value: the cached row
            const char * p = end + 1;
            const long long c = strtoll(p, &end, 10);
            if (end != p && c >= 0 && c <= ((long long) 1 << 30)) { t.gap_bytes[2] = (size_t) c << 10; }
        }
    }
    return t;
}

inline const llama_moe_copy_dense_table & llama_moe_copy_dense_get() {
    static const llama_moe_copy_dense_table t = [] {
        const char * kib = getenv("LLAMA_MOE_COPY_DENSE_KIB");
        llama_moe_copy_dense_table r = llama_moe_copy_dense_parse(getenv("LLAMA_MOE_COPY_DENSE"), kib);
        const char * cached = getenv("LLAMA_MOE_COPY_DENSE_CACHED");
        const char * cal    = getenv("LLAMA_MOE_COPY_DENSE_CAL");
        r.cached = cached != nullptr && atoi(cached) != 0;
        r.cal    = cal != nullptr && atoi(cal) != 0 && (kib == nullptr || *kib == '\0');
        return r;
    }();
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

// Calibrated row from the timings: t_small_us = mean host time of one synchronized copy of small_bytes (the call cost),
// t_large_us = one synchronized copy of large_bytes. Row = bytes the link moves in one call's time, at most 4 MiB.
// 0 = timings unusable (keep the table entry).
inline size_t llama_moe_copy_dense_cal_bytes(double t_small_us, double t_large_us, size_t small_bytes, size_t large_bytes) {
    if (!(t_small_us > 0.0) || !(t_large_us > t_small_us) || large_bytes <= small_bytes) {
        return 0;
    }
    const double rate = (double) (large_bytes - small_bytes) / (t_large_us - t_small_us); // bytes per us
    const double b    = t_small_us * rate;
    return b >= (double) ((size_t) 4 << 20) ? (size_t) 4 << 20 : (size_t) b;
}

// The cached-gap plan of one run [first, last] (LLAMA_MOE_COPY_DENSE_CACHED=1):
//   peek(e)        -> length of the cached stretch at e that the device copy would take (0 = expert e not cached)
//   dev(e, last)   -> device-copies that stretch, returns its length (the caller's copy_experts)
//   up(from, to)   -> uploads host experts [from, to) (to > from)
// A stretch is re-uploaded (left in the pending upload) only when an upload is pending before it, the expert after it is in
// the run and not cached, and the experts re-uploaded into this pending upload, this stretch included, fit max_bytes.
// Returns the first expert of the tail the caller still uploads (with its 512 B pad); *n_reup = experts re-uploaded.
template <typename peek_t, typename dev_t, typename up_t>
inline int64_t llama_moe_copy_dense_cached_run(int64_t first, int64_t last, size_t expert_size, size_t max_bytes,
                                               peek_t && peek, dev_t && dev, up_t && up, int64_t * n_reup) {
    const int64_t cap = expert_size > 0 ? (int64_t) (max_bytes / expert_size) : 0;
    int64_t next = first, pending = 0;
    *n_reup = 0;
    for (int64_t e = first; e <= last; ) {
        const int64_t n = peek(e);
        if (n == 0) {
            e++;
            continue;
        }
        if (next < e && e + n <= last && pending + n <= cap && peek(e + n) == 0) {
            pending += n;
            *n_reup += n;
            e += n;
            continue;
        }
        const int64_t c = dev(e, last);
        if (c == 0) {
            e++;
            continue;
        }
        if (next < e) {
            up(next, e);
        }
        e      += c;
        next    = e;
        pending = 0;
    }
    return next;
}
