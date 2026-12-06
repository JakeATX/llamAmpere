#pragma once

// fork HOSTCPU-2: opt-in scheduler host diagnostics (LLAMA_BOOKKEEP_TIMING=1, default off; off = all zero, no clock
// read). Input-sync time is nested in input-copy time; compute time measures submission and any host waits, not GPU
// events. Read only when the scheduler is not being used by another thread.

#include "ggml-backend.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

    struct ggml_backend_sched_bookkeep_perf {
        uint64_t session_host_us;
        uint64_t transition_host_us;
        uint64_t input_copy_host_us;
        uint64_t user_input_sync_host_us;
        uint64_t cpu_compute_host_us;
        uint64_t gpu_compute_host_us;
        uint64_t other_compute_host_us;
        uint64_t cpu_split_calls;
        uint64_t gpu_split_calls;
        uint64_t other_split_calls;
    };

    GGML_API struct ggml_backend_sched_bookkeep_perf ggml_backend_sched_get_bookkeep_perf(ggml_backend_sched_t sched);

#ifdef __cplusplus
}
#endif
