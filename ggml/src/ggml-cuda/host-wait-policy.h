#pragma once

// MEGAK3-SPIN: opt-in host-wait policy for discrete GPUs (default off; off = no flag set, no poll, identical to the base).
//
// LLAMA_CUDA_SPIN selects the device schedule flag set once at device init (before the context is created):
//   unset / 0        off: CUDA default (cudaDeviceScheduleAuto: spins while the process has fewer active contexts than
//                    logical CPUs, else yields - on a 24-thread Linux box with 1-2 GPUs that is usually already a spin)
//   1 / spin         cudaDeviceScheduleSpin: every sync spins in the driver until the GPU is done (unbounded)
//   yield            cudaDeviceScheduleYield: the waiting thread yields its core between checks
//   bounded / 2      cudaDeviceScheduleBlockingSync plus a bounded poll: the waiting thread polls the stream/event
//                    for up to LLAMA_CUDA_SPIN_US, then falls back to the blocking sync (sleeps on an interrupt)
// LLAMA_CUDA_SPIN_US (default 250 when the policy is on, 0 = no poll): the poll budget in microseconds before the
// blocking sync, applied in every on-mode at the backend synchronize and event synchronize calls (the decode path's
// host waits). The poll runs on the thread that is already waiting (no extra thread, no extra core), and it only runs
// while a sync is in progress, so an idle server spins nothing.
// Only when the host notices the GPU is done changes: results are bit-identical.

#include <cstdint>
#include <cstdlib>
#include <cstring>

struct ggml_cuda_host_wait_policy {
    enum mode_t { OFF = 0, SPIN, YIELD, BOUNDED };

    mode_t  mode    = OFF;
    int64_t spin_us = 0;

    bool on() const { return mode != OFF; }

    static const char * mode_name(mode_t m) {
        switch (m) {
            case OFF:     return "off";
            case SPIN:    return "spin";
            case YIELD:   return "yield";
            case BOUNDED: return "bounded";
        }
        return "?";
    }

    // pure: parse the two env values (nullptr = unset); unknown values = off
    static ggml_cuda_host_wait_policy parse(const char * spin, const char * spin_us) {
        ggml_cuda_host_wait_policy p;
        if (spin && spin[0]) {
            if (!strcmp(spin, "1") || !strcmp(spin, "spin")) {
                p.mode = SPIN;
            } else if (!strcmp(spin, "yield")) {
                p.mode = YIELD;
            } else if (!strcmp(spin, "2") || !strcmp(spin, "bounded")) {
                p.mode = BOUNDED;
            }
        }
        if (!p.on()) {
            return p;
        }
        p.spin_us = 250;
        if (spin_us && spin_us[0]) {
            char * end = nullptr;
            const long long v = strtoll(spin_us, &end, 10);
            if (end != spin_us && *end == '\0' && v >= 0) {
                p.spin_us = v > 1000000 ? 1000000 : (int64_t) v; // at most 1 s
            }
        }
        return p;
    }

    static const ggml_cuda_host_wait_policy & get() {
        static const ggml_cuda_host_wait_policy p = parse(getenv("LLAMA_CUDA_SPIN"), getenv("LLAMA_CUDA_SPIN_US"));
        return p;
    }
};
