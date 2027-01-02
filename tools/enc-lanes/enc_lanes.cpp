#include "enc_lanes.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

namespace amp {
namespace enc_lanes {

namespace {

bool parse_strict_uint64(const char * s, uint64_t * out) {
    if (s == nullptr || out == nullptr) {
        return false;
    }
    const char * p = s;
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) {
        ++p;
    }
    if (*p == '\0' || *p == '+' || *p == '-') {
        return false;
    }
    uint64_t val = 0;
    const char * digits_start = p;
    while (*p != '\0' && std::isdigit(static_cast<unsigned char>(*p))) {
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) {
            return false;
        }
        val = val * 10ULL + d;
        ++p;
    }
    if (p == digits_start) {
        return false;
    }
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) {
        ++p;
    }
    if (*p != '\0') {
        return false;
    }
    *out = val;
    return true;
}

bool is_empty_or_whitespace(const char * s) {
    if (s == nullptr) {
        return true;
    }
    while (*s != '\0') {
        if (!std::isspace(static_cast<unsigned char>(*s))) {
            return false;
        }
        ++s;
    }
    return true;
}

void append_warning(std::string & dst, const std::string & msg) {
    if (msg.empty()) {
        return;
    }
    if (!dst.empty()) {
        dst += "; ";
    }
    dst += msg;
}

uint64_t now_ns() {
    const auto t = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
}

int set_env_var(const char * name, const char * value) {
#if defined(_WIN32)
    return _putenv_s(name, value);
#else
    return ::setenv(name, value, 1);
#endif
}

struct ThreadJoinGuard {
    std::vector<std::thread> & threads;
    ~ThreadJoinGuard() {
        for (std::thread & t : threads) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
};

struct SlotGuard {
    const LaneCallbacks & callbacks;
    LaneSlot &            slot;
    bool                  created = false;
    ~SlotGuard() {
        if (created && callbacks.destroy_slot) {
            try {
                callbacks.destroy_slot(slot.lane_id, slot.user_ctx);
            } catch (...) {
                // Swallow exceptions during worker teardown.
            }
        }
    }
};

struct JobState {
    LaneJob  job;
    uint32_t attempts    = 0;
    uint32_t oom_retries = 0;
    size_t   head_skips  = 0;
    bool     force_alone = false;
};

bool better_largest_first(const JobState & a, const JobState & b) {
    if (a.job.vram_bytes != b.job.vram_bytes) {
        return a.job.vram_bytes > b.job.vram_bytes;
    }
    if (a.job.work_estimate != b.job.work_estimate) {
        return a.job.work_estimate > b.job.work_estimate;
    }
    return a.job.index < b.job.index;
}

bool fits_static_budget(
    uint64_t job_bytes,
    bool     has_static_budget,
    uint64_t usable_static_budget,
    uint64_t in_flight_vram_bytes) {
    if (!has_static_budget) {
        return true;
    }
    if (in_flight_vram_bytes > usable_static_budget) {
        return false;
    }
    return job_bytes <= (usable_static_budget - in_flight_vram_bytes);
}

bool fits_live_budget(
    uint64_t job_bytes,
    bool     has_live_free,
    uint64_t live_free_bytes,
    uint64_t in_flight_vram_bytes,
    uint64_t reserve_bytes) {
    if (!has_live_free) {
        return true;
    }
    const uint64_t live_usable = (live_free_bytes > reserve_bytes)
        ? (live_free_bytes - reserve_bytes)
        : 0ULL;
    if (in_flight_vram_bytes > live_usable) {
        return false;
    }
    return job_bytes <= (live_usable - in_flight_vram_bytes);
}

} // namespace

EnvLaneResolution parse_env_lane_count(
    const char * env_val,
    size_t       default_lanes,
    size_t       max_cap) {
    EnvLaneResolution res;
    const size_t cap = (max_cap == 0) ? kDefaultMaxLanesCap : max_cap;
    size_t base = (default_lanes == 0) ? 1 : default_lanes;
    if (base > cap) {
        base = cap;
        res.clamped_to_cap = true;
    }
    res.effective_lanes = base;

    if (is_empty_or_whitespace(env_val)) {
        return res;
    }

    uint64_t parsed = 0;
    if (!parse_strict_uint64(env_val, &parsed) || parsed == 0) {
        res.override_invalid = true;
        res.warning = std::string("ignored invalid AMP_ENC_LANES='") + env_val +
                      "' (expected positive integer)";
        return res;
    }

    res.override_applied = true;
    if (parsed > static_cast<uint64_t>(cap)) {
        res.effective_lanes = cap;
        res.clamped_to_cap = true;
        res.warning = "clamped AMP_ENC_LANES=" + std::to_string(parsed) +
                      " to max_lanes_cap=" + std::to_string(cap);
    } else {
        res.effective_lanes = static_cast<size_t>(parsed);
    }
    return res;
}

EnvLaneResolution resolve_lane_count(const LaneConfig & config) {
    const char * env_val = config.ignore_env ? nullptr : std::getenv("AMP_ENC_LANES");
    return parse_env_lane_count(env_val, config.max_lanes, config.max_lanes_cap);
}

CudaConnectionsStatus evaluate_cuda_max_connections(
    const char * env_val,
    uint32_t     min_connections) {
    CudaConnectionsStatus st;
    if (is_empty_or_whitespace(env_val)) {
        st.was_set = false;
        st.value_valid = false;
        st.effective_value = 0;
        st.meets_minimum = false;
        st.warning = "CUDA_DEVICE_MAX_CONNECTIONS is unset (CUDA defaults to 8); "
                     "recommend " + std::to_string(min_connections) +
                     " before CUDA init";
        return st;
    }

    st.was_set = true;
    uint64_t parsed = 0;
    if (!parse_strict_uint64(env_val, &parsed) ||
        parsed == 0 ||
        parsed > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        st.value_valid = false;
        st.effective_value = 0;
        st.meets_minimum = false;
        st.warning = std::string("CUDA_DEVICE_MAX_CONNECTIONS='") + env_val +
                     "' is invalid; recommend " + std::to_string(min_connections) +
                     " before CUDA init";
        return st;
    }

    st.value_valid = true;
    st.previous_value = static_cast<uint32_t>(parsed);
    st.effective_value = st.previous_value;
    st.meets_minimum = (st.effective_value >= min_connections);
    if (!st.meets_minimum) {
        st.warning = "CUDA_DEVICE_MAX_CONNECTIONS=" +
                     std::to_string(st.effective_value) +
                     " is below recommended " + std::to_string(min_connections) +
                     " (may falsely serialize concurrent streams)";
    } else if (st.effective_value > kMaxDocumentedCudaConnections) {
        st.warning = "CUDA_DEVICE_MAX_CONNECTIONS=" +
                     std::to_string(st.effective_value) +
                     " exceeds documented CUDA max " +
                     std::to_string(kMaxDocumentedCudaConnections) +
                     " (driver may clamp it)";
    }
    return st;
}

CudaConnectionsStatus ensure_cuda_max_connections(
    uint32_t min_connections,
    bool     force) {
    const uint32_t target = (min_connections == 0) ? 1U : min_connections;
    const char * env_val = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
    CudaConnectionsStatus st = evaluate_cuda_max_connections(env_val, target);

    if (st.meets_minimum) {
        return st;
    }

    if (st.was_set && !force) {
        return st;
    }

    const std::string target_str = std::to_string(target);
    if (set_env_var("CUDA_DEVICE_MAX_CONNECTIONS", target_str.c_str()) != 0) {
        append_warning(st.warning, "failed to set CUDA_DEVICE_MAX_CONNECTIONS");
        return st;
    }

    st.changed = true;
    st.effective_value = target;
    st.meets_minimum = true;
    st.warning.clear();
    return st;
}

RunSummary LaneScheduler::run(
    std::vector<LaneJob>  jobs,
    const LaneConfig &    config,
    const LaneCallbacks & callbacks) {
    if (!callbacks.commit) {
        throw std::invalid_argument("LaneScheduler::run: callbacks.commit must be non-null");
    }

    RunSummary summary;
    const EnvLaneResolution env_res = resolve_lane_count(config);
    summary.env_override_applied = env_res.override_applied;
    summary.env_override_invalid = env_res.override_invalid;
    append_warning(summary.warning, env_res.warning);

    summary.total_jobs = jobs.size();
    bool has_static_budget = (config.vram_total_bytes > 0);
    uint64_t usable_static_budget = has_static_budget
        ? ((config.vram_total_bytes > config.vram_reserve_bytes)
               ? (config.vram_total_bytes - config.vram_reserve_bytes)
               : 0ULL)
        : 0ULL;
    summary.has_static_vram_budget = has_static_budget;
    summary.usable_vram_budget_bytes = usable_static_budget;

    if (jobs.empty()) {
        summary.effective_lanes = 0;
        return summary;
    }

    const size_t effective_lanes = std::max<size_t>(1, std::min(env_res.effective_lanes, jobs.size()));
    summary.effective_lanes = effective_lanes;

    const size_t default_window = (effective_lanes == 1) ? 1 : std::max<size_t>(effective_lanes * 16, 64);
    const size_t window_size = std::max<size_t>(
        (config.max_pending_commits == 0) ? default_window : config.max_pending_commits,
        effective_lanes);

    std::vector<JobState> ready;
    ready.reserve(jobs.size());
    for (size_t i = 0; i < jobs.size(); ++i) {
        JobState st;
        st.job = std::move(jobs[i]);
        st.job.index = i;
        ready.push_back(std::move(st));
    }

    std::mutex mu;
    std::condition_variable cv_worker;
    std::condition_variable cv_caller;

    size_t   active_workers       = 0;
    size_t   slots_initialized    = 0;
    size_t   slots_ready          = 0;
    size_t   slots_failed         = 0;
    bool     all_slots_failed     = false;
    bool     caller_abort         = false;
    bool     worker_fatal_error   = false;
    std::string fatal_worker_msg;

    size_t   in_flight_count      = 0;
    uint64_t in_flight_vram_bytes = 0;
    bool     alone_active         = false;

    size_t   next_commit          = 0;
    bool     has_earliest_failure = false;
    size_t   earliest_failure     = 0;

    bool     probe_fail_warned    = false;
    bool     live_stall_warned    = false;
    bool     live_stall_active    = false;
    std::chrono::steady_clock::time_point live_stall_start{};

    std::unordered_map<uint64_t, size_t> active_hessian_counts;
    std::map<size_t, LaneCommit>         pending_commits;

    std::string slot_failure_warning;
    std::string first_slot_error;
    std::string runtime_warnings;

    auto record_permanent_failure_locked = [&](size_t idx, const std::string & msg) {
        if (!has_earliest_failure || idx < earliest_failure) {
            has_earliest_failure = true;
            earliest_failure = idx;
            summary.has_first_error = true;
            summary.first_error_index = idx;
            summary.first_error_message = msg;
        }
    };

    auto push_commit_locked = [&](LaneCommit c) {
        const size_t idx = c.index;
        if (c.status != LaneStatus::Ok) {
            record_permanent_failure_locked(idx, c.error_message);
        }
        pending_commits.emplace(idx, std::move(c));
        cv_caller.notify_one();
    };

    auto drop_above_failure_locked = [&]() {
        if (!config.stop_on_failure || !has_earliest_failure) {
            return;
        }
        ready.erase(
            std::remove_if(ready.begin(), ready.end(), [&](const JobState & s) {
                return s.job.index > earliest_failure;
            }),
            ready.end());
    };

    auto fail_disallowed_oversized_locked = [&]() {
        if (!has_static_budget || config.allow_oversized_alone) {
            return;
        }
        for (size_t i = 0; i < ready.size(); ) {
            const JobState & s = ready[i];
            if (s.job.vram_bytes > usable_static_budget) {
                LaneCommit c;
                c.index = s.job.index;
                c.name = s.job.name;
                c.status = LaneStatus::Failed;
                c.vram_bytes = s.job.vram_bytes;
                c.hessian_key = s.job.hessian_key;
                c.error_message = "declared vram_bytes (" + std::to_string(s.job.vram_bytes) +
                                  ") exceeds usable VRAM budget (" +
                                  std::to_string(usable_static_budget) + ")";
                ready.erase(ready.begin() + static_cast<std::ptrdiff_t>(i));
                push_commit_locked(std::move(c));
                continue;
            }
            ++i;
        }
        drop_above_failure_locked();
    };

    auto pick_job_locked = [&](bool has_live_free, uint64_t live_free_bytes,
                               bool probe_failed_no_static,
                               bool * out_ran_alone, bool * out_oversized_alone,
                               bool * out_live_stall_failed,
                               int * out_failed_pos) -> int {
        *out_live_stall_failed = false;
        *out_failed_pos = -1;

        if (ready.empty() || alone_active || caller_abort || worker_fatal_error) {
            return -1;
        }

        // Sliding commit window keeps multiple lanes busy even when early
        // indices finish slowly, while strictly bounding buffered payloads.
        // `next_commit` (distance 0) is always eligible so progress never stalls.
        auto is_eligible = [&](const JobState & s) -> bool {
            if (config.stop_on_failure && has_earliest_failure && s.job.index > earliest_failure) {
                return false;
            }
            if (s.job.index < next_commit) {
                return false;
            }
            return (s.job.index - next_commit) < window_size;
        };

        // Single-lane kill-switch rollback runs strictly in original index order.
        if (effective_lanes == 1) {
            int best_idx = -1;
            for (size_t i = 0; i < ready.size(); ++i) {
                const JobState & s = ready[i];
                if (!is_eligible(s)) {
                    continue;
                }
                if (best_idx < 0 || s.job.index < ready[static_cast<size_t>(best_idx)].job.index) {
                    best_idx = static_cast<int>(i);
                }
            }
            if (best_idx < 0) {
                return -1;
            }
            const JobState & s = ready[static_cast<size_t>(best_idx)];
            const bool oversized_static = has_static_budget && (s.job.vram_bytes > usable_static_budget);
            const bool live_ok = fits_live_budget(
                s.job.vram_bytes, has_live_free, live_free_bytes,
                in_flight_vram_bytes, config.vram_reserve_bytes);
            if (!oversized_static && !live_ok) {
                const auto now = std::chrono::steady_clock::now();
                if (!live_stall_active) {
                    live_stall_active = true;
                    live_stall_start = now;
                }
                const auto waited_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - live_stall_start).count();
                if (waited_ms < static_cast<int64_t>(config.live_vram_stall_timeout_ms)) {
                    return -1;
                }
                live_stall_active = false;
                if (!config.allow_oversized_alone) {
                    *out_live_stall_failed = true;
                    *out_failed_pos = best_idx;
                    return -1;
                }
                if (!live_stall_warned) {
                    live_stall_warned = true;
                    append_warning(runtime_warnings,
                                   "live free VRAM stayed below job requirement + reserve; running alone");
                }
                *out_ran_alone = true;
                *out_oversized_alone = true;
                return best_idx;
            }
            live_stall_active = false;
            *out_ran_alone = true;
            *out_oversized_alone = oversized_static;
            return best_idx;
        }

        // If the live VRAM probe failed and no static total is known, fall back
        // safely to running strictly one job at a time.
        const bool force_serial_fallback = probe_failed_no_static;

        // Check for any eligible force_alone (OOM-requeued) job. No new normal
        // jobs start while a force_alone job waits, draining to 0 promptly.
        int best_alone = -1;
        for (size_t i = 0; i < ready.size(); ++i) {
            const JobState & s = ready[i];
            if (!is_eligible(s) || !s.force_alone) {
                continue;
            }
            if (best_alone < 0 || better_largest_first(s, ready[static_cast<size_t>(best_alone)])) {
                best_alone = static_cast<int>(i);
            }
        }
        if (best_alone >= 0) {
            if (in_flight_count == 0) {
                live_stall_active = false;
                const JobState & s = ready[static_cast<size_t>(best_alone)];
                *out_ran_alone = true;
                *out_oversized_alone = has_static_budget && (s.job.vram_bytes > usable_static_budget);
                return best_alone;
            }
            return -1;
        }

        // Find the largest eligible ready job ("head").
        int head_pos = -1;
        for (size_t i = 0; i < ready.size(); ++i) {
            const JobState & s = ready[i];
            if (!is_eligible(s)) {
                continue;
            }
            if (head_pos < 0 || better_largest_first(s, ready[static_cast<size_t>(head_pos)])) {
                head_pos = static_cast<int>(i);
            }
        }
        if (head_pos < 0) {
            return -1;
        }

        if (force_serial_fallback) {
            if (in_flight_count == 0) {
                live_stall_active = false;
                *out_ran_alone = true;
                *out_oversized_alone = false;
                return head_pos;
            }
            return -1;
        }

        const JobState & head = ready[static_cast<size_t>(head_pos)];
        const bool head_oversized_static =
            has_static_budget && (head.job.vram_bytes > usable_static_budget);
        const bool head_starving =
            (config.max_head_skips == 0) || (head.head_skips >= config.max_head_skips);

        auto job_fits_now = [&](const JobState & s) -> bool {
            if (has_static_budget && s.job.vram_bytes > usable_static_budget) {
                return false;
            }
            return fits_static_budget(s.job.vram_bytes, has_static_budget,
                                      usable_static_budget, in_flight_vram_bytes) &&
                   fits_live_budget(s.job.vram_bytes, has_live_free, live_free_bytes,
                                    in_flight_vram_bytes, config.vram_reserve_bytes);
        };

        // 1. Shared-Hessian co-scheduling: prefer the largest fitting eligible
        //    job whose non-zero hessian_key is currently active in flight.
        if (!head_starving && !active_hessian_counts.empty()) {
            int best_shared = -1;
            for (size_t i = 0; i < ready.size(); ++i) {
                const JobState & s = ready[i];
                if (!is_eligible(s) || s.job.hessian_key == 0) {
                    continue;
                }
                auto it = active_hessian_counts.find(s.job.hessian_key);
                if (it == active_hessian_counts.end() || it->second == 0) {
                    continue;
                }
                if (!job_fits_now(s)) {
                    continue;
                }
                if (best_shared < 0 || better_largest_first(s, ready[static_cast<size_t>(best_shared)])) {
                    best_shared = static_cast<int>(i);
                }
            }
            if (best_shared >= 0) {
                if (best_shared != head_pos) {
                    ++ready[static_cast<size_t>(head_pos)].head_skips;
                }
                live_stall_active = false;
                *out_ran_alone = false;
                *out_oversized_alone = false;
                return best_shared;
            }
        }

        // 2. Try the largest eligible job (head).
        if (head_oversized_static) {
            if (in_flight_count == 0) {
                live_stall_active = false;
                *out_ran_alone = true;
                *out_oversized_alone = true;
                return head_pos;
            }
        } else if (job_fits_now(head)) {
            live_stall_active = false;
            *out_ran_alone = false;
            *out_oversized_alone = false;
            return head_pos;
        }

        // 3. Backfill with the largest fitting smaller eligible job unless head
        //    has reached its anti-starvation skip cap.
        if (!head_starving) {
            int best_fit = -1;
            for (size_t i = 0; i < ready.size(); ++i) {
                if (static_cast<int>(i) == head_pos) {
                    continue;
                }
                const JobState & s = ready[i];
                if (!is_eligible(s) || !job_fits_now(s)) {
                    continue;
                }
                if (best_fit < 0 || better_largest_first(s, ready[static_cast<size_t>(best_fit)])) {
                    best_fit = static_cast<int>(i);
                }
            }
            if (best_fit >= 0) {
                ++ready[static_cast<size_t>(head_pos)].head_skips;
                live_stall_active = false;
                *out_ran_alone = false;
                *out_oversized_alone = false;
                return best_fit;
            }
        }

        // 4. Deadlock/hang guard for live VRAM: if nothing is in flight and the
        //    head job passes static budget checks but fails the live VRAM check,
        //    wait up to live_vram_stall_timeout_ms, then run alone (marked
        //    oversized_alone=true) or fail cleanly if allow_oversized_alone=false.
        if (in_flight_count == 0 && !head_oversized_static && has_live_free &&
            !fits_live_budget(head.job.vram_bytes, has_live_free, live_free_bytes,
                              0ULL, config.vram_reserve_bytes)) {
            const auto now = std::chrono::steady_clock::now();
            if (!live_stall_active) {
                live_stall_active = true;
                live_stall_start = now;
            }
            const auto waited_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                now - live_stall_start).count();
            if (waited_ms >= static_cast<int64_t>(config.live_vram_stall_timeout_ms)) {
                live_stall_active = false;
                if (!config.allow_oversized_alone) {
                    *out_live_stall_failed = true;
                    *out_failed_pos = head_pos;
                    return -1;
                }
                if (!live_stall_warned) {
                    live_stall_warned = true;
                    append_warning(runtime_warnings,
                                   "live free VRAM stayed below job requirement + reserve; running alone");
                }
                *out_ran_alone = true;
                *out_oversized_alone = true;
                return head_pos;
            }
        } else if (in_flight_count > 0) {
            live_stall_active = false;
        }

        return -1;
    };

    // Fail disallowed oversized jobs upfront so commit ordering handles them cleanly.
    {
        std::lock_guard<std::mutex> lk(mu);
        fail_disallowed_oversized_locked();
    }

    auto has_more_work_locked = [&]() -> bool {
        if (caller_abort || all_slots_failed || worker_fatal_error) {
            return false;
        }
        drop_above_failure_locked();
        return !ready.empty();
    };

    std::vector<std::thread> workers;
    workers.reserve(effective_lanes);
    ThreadJoinGuard join_guard{workers};

    try {
        for (size_t lane_id = 0; lane_id < effective_lanes; ++lane_id) {
            {
                std::lock_guard<std::mutex> lk(mu);
                ++active_workers;
            }
            try {
                workers.emplace_back([&, lane_id]() {
                    try {
                        LaneSlot slot;
                        slot.lane_id = lane_id;
                        SlotGuard slot_guard{callbacks, slot, false};

                        if (callbacks.create_slot) {
                            std::string err;
                            void * ctx = nullptr;
                            bool ok = false;
                            try {
                                ok = callbacks.create_slot(lane_id, &ctx, &err);
                            } catch (const std::exception & e) {
                                ok = false;
                                err = std::string("create_slot threw: ") + e.what();
                            } catch (...) {
                                ok = false;
                                err = "create_slot threw unknown exception";
                            }
                            if (!ok) {
                                std::lock_guard<std::mutex> lk(mu);
                                ++slots_initialized;
                                ++slots_failed;
                                if (first_slot_error.empty()) {
                                    first_slot_error = err.empty()
                                        ? ("create_slot failed for lane " + std::to_string(lane_id))
                                        : err;
                                }
                                append_warning(slot_failure_warning,
                                               "lane " + std::to_string(lane_id) + " slot init failed: " +
                                                   (err.empty() ? "unknown error" : err));
                                --active_workers;
                                if (slots_initialized == effective_lanes && slots_ready == 0) {
                                    all_slots_failed = true;
                                }
                                cv_worker.notify_all();
                                cv_caller.notify_one();
                                return;
                            }
                            slot.user_ctx = ctx;
                            slot_guard.created = true;
                        }

                        {
                            std::lock_guard<std::mutex> lk(mu);
                            ++slots_initialized;
                            ++slots_ready;
                            cv_caller.notify_one();
                        }

                        for (;;) {
                            bool has_live_free = false;
                            uint64_t live_free_bytes = 0;
                            uint64_t live_total_bytes = 0;
                            bool probe_failed = false;
                            if (config.query_free_vram_bytes) {
                                uint64_t f = 0;
                                uint64_t t = 0;
                                try {
                                    if (config.query_free_vram_bytes(&f, &t)) {
                                        has_live_free = true;
                                        live_free_bytes = f;
                                        live_total_bytes = t;
                                    } else {
                                        probe_failed = true;
                                    }
                                } catch (...) {
                                    probe_failed = true;
                                }
                            }

                            JobState chosen;
                            bool ran_alone = false;
                            bool oversized_alone = false;
                            bool has_job = false;

                            {
                                std::unique_lock<std::mutex> lk(mu);
                                // Adopt total VRAM from probe if no static total was configured.
                                if (has_live_free && !has_static_budget && live_total_bytes > 0) {
                                    has_static_budget = true;
                                    usable_static_budget = (live_total_bytes > config.vram_reserve_bytes)
                                        ? (live_total_bytes - config.vram_reserve_bytes)
                                        : 0ULL;
                                    summary.has_static_vram_budget = true;
                                    summary.usable_vram_budget_bytes = usable_static_budget;
                                    fail_disallowed_oversized_locked();
                                }

                                const bool probe_failed_no_static = probe_failed && !has_static_budget;
                                if (probe_failed_no_static && !probe_fail_warned) {
                                    probe_fail_warned = true;
                                    append_warning(runtime_warnings,
                                                   "query_free_vram_bytes failed with no static vram_total_bytes; "
                                                   "falling back to single-job-at-a-time execution");
                                }

                                while (!has_job) {
                                    if (!has_more_work_locked()) {
                                        --active_workers;
                                        cv_worker.notify_all();
                                        cv_caller.notify_one();
                                        return;
                                    }

                                    bool live_stall_failed = false;
                                    int failed_pos = -1;
                                    const int pos = pick_job_locked(
                                        has_live_free, live_free_bytes, probe_failed_no_static,
                                        &ran_alone, &oversized_alone,
                                        &live_stall_failed, &failed_pos);

                                    if (live_stall_failed && failed_pos >= 0) {
                                        JobState fs = std::move(ready[static_cast<size_t>(failed_pos)]);
                                        ready.erase(ready.begin() + failed_pos);
                                        LaneCommit c;
                                        c.index = fs.job.index;
                                        c.name = std::move(fs.job.name);
                                        c.status = LaneStatus::Failed;
                                        c.vram_bytes = fs.job.vram_bytes;
                                        c.hessian_key = fs.job.hessian_key;
                                        c.error_message = "live free VRAM stayed below job requirement (" +
                                                          std::to_string(fs.job.vram_bytes) +
                                                          ") + reserve (" +
                                                          std::to_string(config.vram_reserve_bytes) + ")";
                                        push_commit_locked(std::move(c));
                                        drop_above_failure_locked();
                                        cv_worker.notify_all();
                                        continue;
                                    }

                                    if (pos >= 0) {
                                        chosen = std::move(ready[static_cast<size_t>(pos)]);
                                        ready.erase(ready.begin() + pos);

                                        ++in_flight_count;
                                        in_flight_vram_bytes += chosen.job.vram_bytes;
                                        if (ran_alone) {
                                            alone_active = true;
                                        }
                                        if (oversized_alone) {
                                            ++summary.oversized_dispatches;
                                        }
                                        if (in_flight_count > summary.max_in_flight_observed) {
                                            summary.max_in_flight_observed = in_flight_count;
                                        }
                                        if (in_flight_vram_bytes > summary.peak_vram_reserved_bytes) {
                                            summary.peak_vram_reserved_bytes = in_flight_vram_bytes;
                                        }
                                        if (chosen.job.hessian_key != 0) {
                                            ++active_hessian_counts[chosen.job.hessian_key];
                                        }
                                        has_job = true;
                                        break;
                                    }

                                    if (in_flight_count == 0) {
                                        cv_worker.wait_for(lk, std::chrono::milliseconds(2));
                                    } else {
                                        cv_worker.wait(lk);
                                    }

                                    if (config.query_free_vram_bytes) {
                                        break;
                                    }
                                }
                            }

                            if (!has_job) {
                                continue;
                            }

                            const uint32_t attempt_idx = chosen.attempts;
                            ++chosen.attempts;
                            const uint64_t t0 = now_ns();
                            LaneJobResult res;
                            if (!chosen.job.execute) {
                                res.status = LaneStatus::Failed;
                                res.error_message = "job execute callback is null";
                            } else {
                                try {
                                    res = chosen.job.execute(slot, ran_alone, attempt_idx);
                                } catch (const std::exception & e) {
                                    res.status = LaneStatus::Failed;
                                    res.error_message = std::string("job threw: ") + e.what();
                                } catch (...) {
                                    res.status = LaneStatus::Failed;
                                    res.error_message = "job threw unknown exception";
                                }
                            }
                            const uint64_t elapsed = now_ns() - t0;

                            {
                                std::lock_guard<std::mutex> lk(mu);
                                --in_flight_count;
                                in_flight_vram_bytes -= chosen.job.vram_bytes;
                                if (ran_alone) {
                                    alone_active = false;
                                }
                                if (chosen.job.hessian_key != 0) {
                                    auto it = active_hessian_counts.find(chosen.job.hessian_key);
                                    if (it != active_hessian_counts.end()) {
                                        if (--it->second == 0) {
                                            active_hessian_counts.erase(it);
                                        }
                                    }
                                }

                                const bool can_retry_oom =
                                    (res.status == LaneStatus::Oom) &&
                                    (chosen.oom_retries < config.max_oom_retries) &&
                                    (!ran_alone || config.allow_retry_when_alone) &&
                                    !caller_abort &&
                                    (!config.stop_on_failure || !has_earliest_failure ||
                                     chosen.job.index <= earliest_failure);

                                if (can_retry_oom) {
                                    ++chosen.oom_retries;
                                    ++summary.oom_requeues;
                                    chosen.force_alone = true;
                                    chosen.head_skips = 0;
                                    ready.push_back(std::move(chosen));
                                } else if (!caller_abort &&
                                           (!config.stop_on_failure || !has_earliest_failure ||
                                            chosen.job.index <= earliest_failure)) {
                                    LaneCommit c;
                                    c.index           = chosen.job.index;
                                    c.name            = std::move(chosen.job.name);
                                    c.status          = res.status;
                                    c.lane_id         = lane_id;
                                    c.attempts        = chosen.attempts;
                                    c.oom_retries     = chosen.oom_retries;
                                    c.ran_alone       = ran_alone;
                                    c.oversized_alone = oversized_alone;
                                    c.vram_bytes      = chosen.job.vram_bytes;
                                    c.hessian_key     = chosen.job.hessian_key;
                                    c.elapsed_ns      = elapsed;
                                    c.error_message   = std::move(res.error_message);
                                    c.payload         = std::move(res.payload);
                                    push_commit_locked(std::move(c));
                                }

                                drop_above_failure_locked();
                                cv_worker.notify_all();
                                cv_caller.notify_one();
                            }
                        }
                    } catch (const std::exception & e) {
                        std::lock_guard<std::mutex> lk(mu);
                        worker_fatal_error = true;
                        if (fatal_worker_msg.empty()) {
                            fatal_worker_msg = std::string("worker internal error: ") + e.what();
                        }
                        if (active_workers > 0) {
                            --active_workers;
                        }
                        cv_worker.notify_all();
                        cv_caller.notify_one();
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(mu);
                        worker_fatal_error = true;
                        if (fatal_worker_msg.empty()) {
                            fatal_worker_msg = "worker internal unknown error";
                        }
                        if (active_workers > 0) {
                            --active_workers;
                        }
                        cv_worker.notify_all();
                        cv_caller.notify_one();
                    }
                });
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (active_workers > 0) {
                        --active_workers;
                    }
                    caller_abort = true;
                    cv_worker.notify_all();
                }
                throw;
            }
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lk(mu);
            caller_abort = true;
            cv_worker.notify_all();
        }
        for (std::thread & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        throw;
    }

    // Caller thread drains commits strictly in original index order (0, 1, 2, ...).
    std::exception_ptr commit_exception;
    for (;;) {
        LaneCommit to_commit;
        bool have_commit = false;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_caller.wait(lk, [&]() {
                if (pending_commits.find(next_commit) != pending_commits.end()) {
                    return true;
                }
                if (all_slots_failed || worker_fatal_error) {
                    return true;
                }
                if (config.stop_on_failure && has_earliest_failure && next_commit > earliest_failure) {
                    return true;
                }
                if (active_workers == 0 && in_flight_count == 0) {
                    return true;
                }
                return false;
            });

            auto it = pending_commits.find(next_commit);
            if (it != pending_commits.end()) {
                to_commit = std::move(it->second);
                pending_commits.erase(it);
                ++next_commit;
                have_commit = true;
                cv_worker.notify_all();
            } else {
                break;
            }
        }

        if (have_commit) {
            if (to_commit.status == LaneStatus::Ok) {
                ++summary.succeeded_jobs;
            } else {
                ++summary.failed_jobs;
            }
            ++summary.committed_jobs;
            try {
                callbacks.commit(to_commit);
            } catch (...) {
                commit_exception = std::current_exception();
                std::lock_guard<std::mutex> lk(mu);
                caller_abort = true;
                summary.aborted = true;
                cv_worker.notify_all();
                break;
            }
            if (config.stop_on_failure && to_commit.status != LaneStatus::Ok) {
                std::lock_guard<std::mutex> lk(mu);
                summary.aborted = true;
                cv_worker.notify_all();
                break;
            }
        }
    }

    for (std::thread & t : workers) {
        if (t.joinable()) {
            t.join();
        }
    }

    summary.slots_created = slots_ready;
    summary.slots_failed = slots_failed;
    append_warning(summary.warning, slot_failure_warning);
    append_warning(summary.warning, runtime_warnings);

    if (all_slots_failed) {
        summary.aborted = true;
        summary.has_first_error = true;
        summary.first_error_index = 0;
        summary.first_error_message = first_slot_error.empty()
            ? "all lane slots failed to initialize"
            : first_slot_error;
    } else if (worker_fatal_error) {
        summary.aborted = true;
        if (!summary.has_first_error) {
            summary.has_first_error = true;
            summary.first_error_index = next_commit;
            summary.first_error_message = fatal_worker_msg;
        }
    } else if (!summary.aborted && !config.stop_on_failure && summary.committed_jobs != summary.total_jobs) {
        summary.aborted = true;
        append_warning(summary.warning,
                       "internal invariant mismatch: committed_jobs (" +
                           std::to_string(summary.committed_jobs) +
                           ") != total_jobs (" + std::to_string(summary.total_jobs) + ")");
    }

    if (commit_exception) {
        std::rethrow_exception(commit_exception);
    }

    return summary;
}

} // namespace enc_lanes
} // namespace amp
