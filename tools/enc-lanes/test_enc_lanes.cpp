#include "enc_lanes.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32) && !defined(__MINGW32__)
static inline int setenv(const char * name, const char * value, int) { return _putenv_s(name, value); }
static inline int unsetenv(const char * name) { return _putenv_s(name, ""); }
#endif

using namespace amp::enc_lanes;

namespace {

std::atomic<int> g_failures{0};

void check(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        g_failures.fetch_add(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void sleep_ms(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

// 1. Original tensor order commit even with inverted completion times.
void test_commit_order() {
    std::vector<LaneJob> jobs;
    const size_t N = 16;
    for (size_t i = 0; i < N; ++i) {
        LaneJob j;
        j.name = "tensor_" + std::to_string(i);
        j.vram_bytes = 100ULL;
        j.execute = [i](const LaneSlot & slot, bool /*ran_alone*/, uint32_t /*attempt*/) {
            sleep_ms(static_cast<int>((N - i) * 3));
            LaneJobResult r;
            r.status = LaneStatus::Ok;
            auto val = std::make_shared<size_t>(i * 1000 + slot.lane_id);
            r.payload = val;
            return r;
        };
        jobs.push_back(std::move(j));
    }

    LaneConfig cfg;
    cfg.max_lanes = 4;
    cfg.ignore_env = true;

    std::vector<size_t> committed_indices;
    std::vector<size_t> committed_values;
    const std::thread::id caller_tid = std::this_thread::get_id();

    LaneCallbacks cb;
    cb.commit = [&](const LaneCommit & c) {
        CHECK(std::this_thread::get_id() == caller_tid);
        CHECK(c.status == LaneStatus::Ok);
        committed_indices.push_back(c.index);
        CHECK(c.payload != nullptr);
        const size_t v = *std::static_pointer_cast<size_t>(c.payload);
        committed_values.push_back(v / 1000);
    };

    LaneScheduler sched;
    const RunSummary s = sched.run(std::move(jobs), cfg, cb);
    CHECK(s.effective_lanes == 4);
    CHECK(s.committed_jobs == N);
    CHECK(s.succeeded_jobs == N);
    CHECK(s.failed_jobs == 0);
    CHECK(!s.aborted);
    CHECK(s.max_in_flight_observed >= 2);
    CHECK(committed_indices.size() == N);
    for (size_t i = 0; i < N; ++i) {
        CHECK(committed_indices[i] == i);
        CHECK(committed_values[i] == i);
    }
}

// 2. Worker slot ownership: create_slot and destroy_slot run on same worker thread.
void test_slot_thread_affinity() {
    struct SlotData {
        size_t          lane_id = 0;
        std::thread::id tid;
        size_t          jobs_run = 0;
    };

    std::mutex mu;
    size_t created_count = 0;
    size_t destroyed_count = 0;
    std::set<std::thread::id> slot_threads;

    LaneCallbacks cb;
    cb.create_slot = [&](size_t lane_id, void ** out_ctx, std::string * /*out_err*/) {
        auto * d = new SlotData();
        d->lane_id = lane_id;
        d->tid = std::this_thread::get_id();
        *out_ctx = d;
        std::lock_guard<std::mutex> lk(mu);
        ++created_count;
        slot_threads.insert(d->tid);
        return true;
    };
    cb.destroy_slot = [&](size_t lane_id, void * user_ctx) {
        auto * d = static_cast<SlotData *>(user_ctx);
        CHECK(d != nullptr);
        CHECK(d->lane_id == lane_id);
        CHECK(d->tid == std::this_thread::get_id());
        delete d;
        std::lock_guard<std::mutex> lk(mu);
        ++destroyed_count;
    };
    cb.commit = [&](const LaneCommit & c) {
        CHECK(c.status == LaneStatus::Ok);
    };

    std::vector<LaneJob> jobs;
    for (size_t i = 0; i < 12; ++i) {
        LaneJob j;
        j.vram_bytes = 1;
        j.execute = [&](const LaneSlot & slot, bool, uint32_t) {
            auto * d = static_cast<SlotData *>(slot.user_ctx);
            CHECK(d != nullptr);
            CHECK(d->lane_id == slot.lane_id);
            CHECK(d->tid == std::this_thread::get_id());
            ++d->jobs_run;
            sleep_ms(5);
            return LaneJobResult{};
        };
        jobs.push_back(std::move(j));
    }

    LaneConfig cfg;
    cfg.max_lanes = 3;
    cfg.ignore_env = true;

    LaneScheduler sched;
    const RunSummary s = sched.run(std::move(jobs), cfg, cb);
    CHECK(s.slots_created == 3);
    CHECK(s.slots_failed == 0);
    CHECK(created_count == 3);
    CHECK(destroyed_count == 3);
    CHECK(slot_threads.size() == 3);
    CHECK(s.committed_jobs == 12);
}

// 3. Slot creation failure: partial degradation and total failure handling.
void test_slot_init_failures() {
    {
        std::atomic<size_t> destroyed{0};
        LaneCallbacks cb;
        cb.create_slot = [](size_t lane_id, void ** out_ctx, std::string * out_err) {
            if (lane_id == 1) {
                *out_err = "simulated stream init failure";
                return false;
            }
            *out_ctx = reinterpret_cast<void *>(lane_id + 100);
            return true;
        };
        cb.destroy_slot = [&](size_t lane_id, void * ctx) {
            CHECK(lane_id != 1);
            CHECK(ctx == reinterpret_cast<void *>(lane_id + 100));
            ++destroyed;
        };
        cb.commit = [](const LaneCommit & c) {
            CHECK(c.status == LaneStatus::Ok);
            CHECK(c.lane_id != 1);
        };

        std::vector<LaneJob> jobs;
        for (size_t i = 0; i < 6; ++i) {
            LaneJob j;
            j.execute = [](const LaneSlot & slot, bool, uint32_t) {
                CHECK(slot.lane_id != 1);
                sleep_ms(3);
                return LaneJobResult{};
            };
            jobs.push_back(std::move(j));
        }

        LaneConfig cfg;
        cfg.max_lanes = 3;
        cfg.ignore_env = true;

        LaneScheduler sched;
        const RunSummary s = sched.run(std::move(jobs), cfg, cb);
        CHECK(!s.aborted);
        CHECK(s.slots_created == 2);
        CHECK(s.slots_failed == 1);
        CHECK(destroyed.load() == 2);
        CHECK(s.committed_jobs == 6);
    }

    {
        LaneCallbacks cb;
        cb.create_slot = [](size_t, void **, std::string * out_err) {
            *out_err = "no device";
            return false;
        };
        cb.commit = [](const LaneCommit &) {
            CHECK(false);
        };

        std::vector<LaneJob> jobs(2);
        for (auto & j : jobs) {
            j.execute = [](const LaneSlot &, bool, uint32_t) {
                CHECK(false);
                return LaneJobResult{};
            };
        }

        LaneConfig cfg;
        cfg.max_lanes = 2;
        cfg.ignore_env = true;

        LaneScheduler sched;
        const RunSummary s = sched.run(std::move(jobs), cfg, cb);
        CHECK(s.aborted);
        CHECK(s.has_first_error);
        CHECK(s.slots_created == 0);
        CHECK(s.slots_failed == 2);
        CHECK(s.committed_jobs == 0);
    }
}

// 4. VRAM budget gating with 1.5 GiB reserve respected strictly.
void test_vram_budget_gate() {
    constexpr uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
    std::atomic<uint64_t> active_bytes{0};
    std::atomic<uint64_t> peak_bytes{0};
    std::atomic<size_t> active_cnt{0};
    std::atomic<size_t> peak_cnt{0};

    std::vector<LaneJob> jobs;
    for (size_t i = 0; i < 8; ++i) {
        LaneJob j;
        j.vram_bytes = 4ULL * GiB;
        j.execute = [&](const LaneSlot &, bool, uint32_t) {
            const uint64_t cur_b = active_bytes.fetch_add(4ULL * GiB) + 4ULL * GiB;
            const size_t cur_c = active_cnt.fetch_add(1) + 1;
            uint64_t prev_b = peak_bytes.load();
            while (cur_b > prev_b && !peak_bytes.compare_exchange_weak(prev_b, cur_b)) {}
            size_t prev_c = peak_cnt.load();
            while (cur_c > prev_c && !peak_cnt.compare_exchange_weak(prev_c, cur_c)) {}
            sleep_ms(12);
            active_bytes.fetch_sub(4ULL * GiB);
            active_cnt.fetch_sub(1);
            return LaneJobResult{};
        };
        jobs.push_back(std::move(j));
    }

    LaneConfig cfg;
    cfg.max_lanes = 6;
    cfg.ignore_env = true;
    cfg.vram_total_bytes = 10ULL * GiB + 512ULL * 1024ULL * 1024ULL; // 10.5 GiB
    cfg.vram_reserve_bytes = kDefaultVramReserveBytes;               // 1.5 GiB

    size_t committed = 0;
    LaneCallbacks cb;
    cb.commit = [&](const LaneCommit & c) {
        CHECK(c.status == LaneStatus::Ok);
        CHECK(c.index == committed);
        ++committed;
    };

    LaneScheduler sched;
    const RunSummary s = sched.run(std::move(jobs), cfg, cb);
    CHECK(s.usable_vram_budget_bytes == 9ULL * GiB);
    CHECK(s.peak_vram_reserved_bytes <= 9ULL * GiB);
    CHECK(peak_bytes.load() == 8ULL * GiB);
    CHECK(peak_cnt.load() == 2);
    CHECK(s.max_in_flight_observed == 2);
    CHECK(committed == 8);
}

// 5. Largest-first + shared-Hessian co-scheduling using deterministic barriers.
void test_largest_first_and_shared_hessian() {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<size_t> start_order;
    size_t wave1_arrived = 0;
    size_t wave2_arrived = 0;

    // 4 jobs across 2 lanes:
    //   idx 0: vram=100, H=10
    //   idx 1: vram=900, H=20
    //   idx 2: vram=500, H=20
    //   idx 3: vram=1000, H=10
    // Expected pairing: first {3, 0} (H=10), then {1, 2} (H=20).
    const uint64_t vrams[4]    = { 100, 900, 500, 1000 };
    const uint64_t hessians[4] = {  10,  20,  20,   10 };

    std::vector<LaneJob> jobs;
    for (size_t i = 0; i < 4; ++i) {
        LaneJob j;
        j.vram_bytes = vrams[i];
        j.hessian_key = hessians[i];
        j.execute = [&, i](const LaneSlot &, bool, uint32_t) {
            {
                std::unique_lock<std::mutex> lk(mu);
                start_order.push_back(i);
                if (i == 3 || i == 0) {
                    ++wave1_arrived;
                    cv.notify_all();
                    cv.wait_for(lk, std::chrono::seconds(2), [&]() { return wave1_arrived == 2; });
                } else {
                    ++wave2_arrived;
                    cv.notify_all();
                    cv.wait_for(lk, std::chrono::seconds(2), [&]() { return wave2_arrived == 2; });
                }
            }
            return LaneJobResult{};
        };
        jobs.push_back(std::move(j));
    }

    LaneConfig cfg;
    cfg.max_lanes = 2;
    cfg.ignore_env = true;
    cfg.vram_total_bytes = 2000 + kDefaultVramReserveBytes;
    cfg.vram_reserve_bytes = kDefaultVramReserveBytes;

    std::vector<size_t> commit_order;
    LaneCallbacks cb;
    cb.commit = [&](const LaneCommit & c) {
        commit_order.push_back(c.index);
    };

    LaneScheduler sched;
    const RunSummary s = sched.run(std::move(jobs), cfg, cb);
    CHECK(s.committed_jobs == 4);
    CHECK(commit_order == (std::vector<size_t>{0, 1, 2, 3}));
    CHECK(wave1_arrived == 2);
    CHECK(wave2_arrived == 2);
    CHECK(start_order.size() == 4);
    if (start_order.size() == 4) {
        const std::set<size_t> first_pair{start_order[0], start_order[1]};
        const std::set<size_t> second_pair{start_order[2], start_order[3]};
        CHECK(first_pair == (std::set<size_t>{3, 0}));
        CHECK(second_pair == (std::set<size_t>{1, 2}));
    }
}

// 6. Single-lane rollback runs strictly in original index order (0..N-1).
void test_serial_rollback_original_order() {
    std::vector<size_t> exec_order;
    const uint64_t vrams[5] = { 200, 800, 500, 800, 100 };
    std::vector<LaneJob> jobs;
    for (size_t i = 0; i < 5; ++i) {
        LaneJob j;
        j.vram_bytes = vrams[i];
        j.execute = [&, i](const LaneSlot &, bool ran_alone, uint32_t) {
            CHECK(ran_alone);
            exec_order.push_back(i);
            return LaneJobResult{};
        };
        jobs.push_back(std::move(j));
    }

    LaneConfig cfg;
    cfg.max_lanes = 1;
    cfg.ignore_env = true;

    std::vector<size_t> commit_order;
    LaneCallbacks cb;
    cb.commit = [&](const LaneCommit & c) {
        commit_order.push_back(c.index);
    };

    LaneScheduler sched;
    const RunSummary s = sched.run(std::move(jobs), cfg, cb);
    CHECK(s.effective_lanes == 1);
    CHECK(exec_order == (std::vector<size_t>{0, 1, 2, 3, 4}));
    CHECK(commit_order == (std::vector<size_t>{0, 1, 2, 3, 4}));
}

// 7. OOM requeue alone: job 1 fails with OOM when overlapping, succeeds alone.
void test_oom_requeue_alone() {
    std::atomic<int> in_flight{0};
    std::atomic<int> job1_attempts{0};
    std::atomic<int> job1_alone_in_flight_max{0};

    std::vector<LaneJob> jobs;
    for (size_t i = 0; i < 4; ++i) {
        LaneJob j;
        j.vram_bytes = 100;
        j.execute = [&, i](const LaneSlot &, bool ran_alone, uint32_t attempt) {
            const int cur = in_flight.fetch_add(1) + 1;
            LaneJobResult r;
            if (i == 1) {
                job1_attempts.fetch_add(1);
                if (!ran_alone) {
                    sleep_ms(15);
                    r.status = LaneStatus::Oom;
                    r.error_message = "simulated transient OOM";
                } else {
                    int prev = job1_alone_in_flight_max.load();
                    while (cur > prev && !job1_alone_in_flight_max.compare_exchange_weak(prev, cur)) {}
                    CHECK(attempt == 1);
                    CHECK(cur == 1);
                    sleep_ms(15);
                    r.status = LaneStatus::Ok;
                }
            } else {
                sleep_ms(20);
                r.status = LaneStatus::Ok;
            }
            in_flight.fetch_sub(1);
            return r;
        };
        jobs.push_back(std::move(j));
    }

    LaneConfig cfg;
    cfg.max_lanes = 4;
    cfg.ignore_env = true;
    cfg.max_oom_retries = 1;

    std::vector<LaneCommit> commits;
    LaneCallbacks cb;
    cb.commit = [&](const LaneCommit & c) {
        commits.push_back(c);
    };

    LaneScheduler sched;
    const RunSummary s = sched.run(std::move(jobs), cfg, cb);
    CHECK(s.oom_requeues == 1);
    CHECK(s.committed_jobs == 4);
    CHECK(s.succeeded_jobs == 4);
    CHECK(s.failed_jobs == 0);
    CHECK(!s.aborted);
    CHECK(job1_attempts.load() == 2);
    CHECK(job1_alone_in_flight_max.load() == 1);
    CHECK(commits.size() == 4);
    CHECK(commits[1].index == 1);
    CHECK(commits[1].ran_alone);
    CHECK(commits[1].oom_retries == 1);
    CHECK(commits[1].attempts == 2);
}

// 8. OOM retry exhaustion: persistent OOM fails cleanly (no infinite loop).
void test_oom_exhausted() {
    std::atomic<int> job0_calls{0};
    std::atomic<int> job1_calls{0};

    std::vector<LaneJob> jobs;
    for (size_t i = 0; i < 4; ++i) {
        LaneJob j;
        j.vram_bytes = 100;
        j.execute = [&, i](const LaneSlot &, bool, uint32_t) {
            if (i == 0) {
                job0_calls.fetch_add(1);
                sleep_ms(10);
                return LaneJobResult{LaneStatus::Ok, nullptr, ""};
            }
            if (i == 1) {
                job1_calls.fetch_add(1);
                sleep_ms(10);
                return LaneJobResult{LaneStatus::Oom, nullptr, "still OOM alone"};
            }
            sleep_ms(10);
            return LaneJobResult{LaneStatus::Ok, nullptr, ""};
        };
        jobs.push_back(std::move(j));
    }

    LaneConfig cfg;
    cfg.max_lanes = 2;
    cfg.ignore_env = true;
    cfg.max_oom_retries = 3;
    cfg.stop_on_failure = true;

    std::vector<LaneCommit> commits;
    LaneCallbacks cb;
    cb.commit = [&](const LaneCommit & c) {
        commits.push_back(c);
    };

    LaneScheduler sched;
    const RunSummary s = sched.run(std::move(jobs), cfg, cb);
    CHECK(s.aborted);
    CHECK(s.has_first_error);
    CHECK(s.first_error_index == 1);
    CHECK(s.failed_jobs == 1);
    CHECK(s.oom_requeues == 1);
    CHECK(job1_calls.load() == 2);
    CHECK(job0_calls.load() == 1);
    CHECK(commits.size() == 2);
    CHECK(commits[0].index == 0 && commits[0].status == LaneStatus::Ok);
    CHECK(commits[1].index == 1 && commits[1].status == LaneStatus::Oom);
}

// 9. Oversized jobs: run alone when allowed, fail cleanly when disallowed.
void test_oversized_jobs() {
    constexpr uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
    std::atomic<int> in_flight{0};

    {
        std::vector<LaneJob> jobs;
        for (size_t i = 0; i < 3; ++i) {
            LaneJob j;
            j.vram_bytes = (i == 0) ? (12ULL * GiB) : (2ULL * GiB);
            j.execute = [&, i](const LaneSlot &, bool ran_alone, uint32_t) {
                const int cur = in_flight.fetch_add(1) + 1;
                if (i == 0) {
                    CHECK(ran_alone);
                    CHECK(cur == 1);
                }
                sleep_ms(10);
                in_flight.fetch_sub(1);
                return LaneJobResult{};
            };
            jobs.push_back(std::move(j));
        }

        LaneConfig cfg;
        cfg.max_lanes = 3;
        cfg.ignore_env = true;
        cfg.vram_total_bytes = 8ULL * GiB; // usable = 6.5 GiB
        cfg.allow_oversized_alone = true;

        std::vector<LaneCommit> commits;
        LaneCallbacks cb;
        cb.commit = [&](const LaneCommit & c) { commits.push_back(c); };

        LaneScheduler sched;
        const RunSummary s = sched.run(std::move(jobs), cfg, cb);
        CHECK(!s.aborted);
        CHECK(s.oversized_dispatches == 1);
        CHECK(s.committed_jobs == 3);
        CHECK(commits[0].oversized_alone);
        CHECK(commits[0].ran_alone);
    }

    {
        std::vector<LaneJob> jobs;
        for (size_t i = 0; i < 3; ++i) {
            LaneJob j;
            j.vram_bytes = (i == 1) ? (12ULL * GiB) : (2ULL * GiB);
            j.execute = [i](const LaneSlot &, bool, uint32_t) {
                CHECK(i != 1);
                return LaneJobResult{};
            };
            jobs.push_back(std::move(j));
        }

        LaneConfig cfg;
        cfg.max_lanes = 2;
        cfg.ignore_env = true;
        cfg.vram_total_bytes = 8ULL * GiB;
        cfg.allow_oversized_alone = false;
        cfg.stop_on_failure = true;

        std::vector<LaneCommit> commits;
        LaneCallbacks cb;
        cb.commit = [&](const LaneCommit & c) { commits.push_back(c); };

        LaneScheduler sched;
        const RunSummary s = sched.run(std::move(jobs), cfg, cb);
        CHECK(s.aborted);
        CHECK(s.has_first_error);
        CHECK(s.first_error_index == 1);
        CHECK(commits.size() == 2);
        CHECK(commits[0].index == 0 && commits[0].status == LaneStatus::Ok);
        CHECK(commits[1].index == 1 && commits[1].status == LaneStatus::Failed);
    }
}

// 10. Sliding commit window keeps concurrency > 1 even with rising sizes by index.
void test_sliding_window_concurrency_and_oom() {
    std::atomic<int> in_flight{0};
    std::atomic<int> late_phase_peak{0};
    std::vector<LaneJob> jobs;
    const size_t N = 24;
    for (size_t i = 0; i < N; ++i) {
        LaneJob j;
        j.vram_bytes = 100 + i * 10; // strictly rising sizes (worst case for fixed-head window)
        j.hessian_key = (i / 4) + 1;
        j.execute = [&, i](const LaneSlot &, bool ran_alone, uint32_t) {
            const int cur = in_flight.fetch_add(1) + 1;
            if (ran_alone) {
                CHECK(cur == 1);
            }
            if (i >= 8 && i < 20) {
                int prev = late_phase_peak.load();
                while (cur > prev && !late_phase_peak.compare_exchange_weak(prev, cur)) {}
            }
            sleep_ms(6);
            in_flight.fetch_sub(1);
            if ((i == 2 || i == 11) && !ran_alone) {
                return LaneJobResult{LaneStatus::Oom, nullptr, "oom retry"};
            }
            return LaneJobResult{};
        };
        jobs.push_back(std::move(j));
    }

    LaneConfig cfg;
    cfg.max_lanes = 4;
    cfg.ignore_env = true;
    cfg.max_pending_commits = 6;
    cfg.max_oom_retries = 1;

    size_t committed = 0;
    LaneCallbacks cb;
    cb.commit = [&](const LaneCommit & c) {
        CHECK(c.status == LaneStatus::Ok);
        CHECK(c.index == committed);
        ++committed;
    };

    LaneScheduler sched;
    const RunSummary s = sched.run(std::move(jobs), cfg, cb);
    CHECK(!s.aborted);
    CHECK(committed == N);
    CHECK(s.succeeded_jobs == N);
    CHECK(late_phase_peak.load() >= 2);
}

// 11. Exception safety: execute exception becomes Failed; commit exception aborts & joins.
void test_exception_safety() {
    {
        std::vector<LaneJob> jobs(2);
        jobs[0].execute = [](const LaneSlot &, bool, uint32_t) { return LaneJobResult{}; };
        jobs[1].execute = [](const LaneSlot &, bool, uint32_t) -> LaneJobResult {
            throw std::runtime_error("boom in execute");
        };

        LaneConfig cfg;
        cfg.max_lanes = 2;
        cfg.ignore_env = true;
        cfg.stop_on_failure = false;

        std::vector<LaneCommit> commits;
        LaneCallbacks cb;
        cb.commit = [&](const LaneCommit & c) { commits.push_back(c); };

        LaneScheduler sched;
        const RunSummary s = sched.run(std::move(jobs), cfg, cb);
        CHECK(s.committed_jobs == 2);
        CHECK(s.failed_jobs == 1);
        CHECK(commits[1].status == LaneStatus::Failed);
        CHECK(commits[1].error_message.find("boom in execute") != std::string::npos);
    }

    {
        std::atomic<int> finished{0};
        std::vector<LaneJob> jobs(4);
        for (size_t i = 0; i < 4; ++i) {
            jobs[i].execute = [&, i](const LaneSlot &, bool, uint32_t) {
                sleep_ms(static_cast<int>(i * 5));
                finished.fetch_add(1);
                return LaneJobResult{};
            };
        }

        LaneConfig cfg;
        cfg.max_lanes = 4;
        cfg.ignore_env = true;

        bool caught = false;
        LaneCallbacks cb;
        cb.commit = [](const LaneCommit & c) {
            if (c.index == 0) {
                throw std::runtime_error("boom in commit");
            }
        };

        LaneScheduler sched;
        try {
            (void) sched.run(std::move(jobs), cfg, cb);
        } catch (const std::runtime_error & e) {
            caught = (std::string(e.what()) == "boom in commit");
        }
        CHECK(caught);
    }
}

// 12. Kill switch & env parsing (AMP_ENC_LANES) + CUDA_DEVICE_MAX_CONNECTIONS helper.
void test_env_and_cuda_helpers() {
    auto r1 = parse_env_lane_count(nullptr, 8, 64);
    CHECK(r1.effective_lanes == 8 && !r1.override_applied && !r1.override_invalid);

    auto r2 = parse_env_lane_count("", 8, 64);
    CHECK(r2.effective_lanes == 8 && !r2.override_applied && !r2.override_invalid);

    auto r3 = parse_env_lane_count("1", 8, 64); // kill switch
    CHECK(r3.effective_lanes == 1 && r3.override_applied && !r3.override_invalid);

    auto r4 = parse_env_lane_count(" 12 ", 4, 64);
    CHECK(r4.effective_lanes == 12 && r4.override_applied && !r4.clamped_to_cap);

    auto r5 = parse_env_lane_count("999", 4, 32);
    CHECK(r5.effective_lanes == 32 && r5.override_applied && r5.clamped_to_cap);

    auto r6 = parse_env_lane_count("0", 8, 64);
    CHECK(r6.effective_lanes == 8 && r6.override_invalid);

    auto r7 = parse_env_lane_count("-4", 8, 64);
    CHECK(r7.effective_lanes == 8 && r7.override_invalid);

    auto r8 = parse_env_lane_count("4x", 8, 64);
    CHECK(r8.effective_lanes == 8 && r8.override_invalid);

    auto c1 = evaluate_cuda_max_connections(nullptr, 32);
    CHECK(!c1.was_set && !c1.meets_minimum && !c1.warning.empty());

    auto c2 = evaluate_cuda_max_connections("8", 32);
    CHECK(c2.was_set && c2.value_valid && c2.previous_value == 8 && !c2.meets_minimum);

    auto c3 = evaluate_cuda_max_connections("32", 32);
    CHECK(c3.was_set && c3.value_valid && c3.effective_value == 32 && c3.meets_minimum && c3.warning.empty());

    auto c4 = evaluate_cuda_max_connections("64", 32);
    CHECK(c4.was_set && c4.value_valid && c4.effective_value == 64 && c4.meets_minimum && !c4.warning.empty());

    auto c5 = evaluate_cuda_max_connections("bad", 32);
    CHECK(c5.was_set && !c5.value_valid && !c5.meets_minimum);

    unsetenv("CUDA_DEVICE_MAX_CONNECTIONS");
    auto e1 = ensure_cuda_max_connections(32, false);
    CHECK(e1.changed && e1.meets_minimum && e1.effective_value == 32);
    const char * got1 = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
    CHECK(got1 != nullptr && std::string(got1) == "32");

    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "8", 1);
    auto e2 = ensure_cuda_max_connections(32, false);
    CHECK(!e2.changed && !e2.meets_minimum && e2.effective_value == 8);
    auto e3 = ensure_cuda_max_connections(32, true);
    CHECK(e3.changed && e3.meets_minimum && e3.effective_value == 32);

    setenv("AMP_ENC_LANES", "1", 1);
    std::vector<LaneJob> jobs(4);
    for (auto & j : jobs) {
        j.execute = [](const LaneSlot &, bool ran_alone, uint32_t) {
            CHECK(ran_alone);
            return LaneJobResult{};
        };
    }
    LaneConfig cfg;
    cfg.max_lanes = 8;
    cfg.ignore_env = false;
    LaneCallbacks cb;
    cb.commit = [](const LaneCommit & c) { CHECK(c.status == LaneStatus::Ok); };
    LaneScheduler sched;
    const RunSummary s = sched.run(std::move(jobs), cfg, cb);
    CHECK(s.env_override_applied);
    CHECK(s.effective_lanes == 1);
    CHECK(s.max_in_flight_observed == 1);
    unsetenv("AMP_ENC_LANES");
}

// 13. Live VRAM probe: prevents double-spend without static budget, avoids
//     permanent hang when live free stays below requirement, and falls back
//     to serial execution + warning when probe fails with no static total.
void test_live_vram_probe_and_hang_guard() {
    constexpr uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;

    // 13a: NO static budget, probe always returns 10 GiB (usable = 8.5 GiB).
    // Four 6 GiB jobs must NOT all start concurrently (in-flight subtracted!).
    {
        std::atomic<size_t> active{0};
        std::atomic<size_t> peak{0};
        std::vector<LaneJob> jobs;
        for (size_t i = 0; i < 4; ++i) {
            LaneJob j;
            j.vram_bytes = 6ULL * GiB;
            j.execute = [&](const LaneSlot &, bool, uint32_t) {
                const size_t cur = active.fetch_add(1) + 1;
                size_t prev = peak.load();
                while (cur > prev && !peak.compare_exchange_weak(prev, cur)) {}
                sleep_ms(12);
                active.fetch_sub(1);
                return LaneJobResult{};
            };
            jobs.push_back(std::move(j));
        }

        LaneConfig cfg;
        cfg.max_lanes = 4;
        cfg.ignore_env = true;
        cfg.vram_total_bytes = 0; // rely on probe only!
        cfg.vram_reserve_bytes = kDefaultVramReserveBytes;
        cfg.query_free_vram_bytes = [](uint64_t * out_free, uint64_t * out_total) {
            if (out_free) *out_free = 10ULL * GiB;
            if (out_total) *out_total = 0;
            return true;
        };

        LaneCallbacks cb;
        cb.commit = [](const LaneCommit & c) { CHECK(c.status == LaneStatus::Ok); };

        LaneScheduler sched;
        const RunSummary s = sched.run(std::move(jobs), cfg, cb);
        CHECK(peak.load() == 1);
        CHECK(s.committed_jobs == 4);
    }

    // 13b: Live probe always returns 1 GiB (< reserve + 3 GiB job). Must NOT hang!
    // allow_oversized_alone = true -> runs alone with oversized_alone=true.
    {
        std::vector<LaneJob> jobs(1);
        jobs[0].vram_bytes = 3ULL * GiB;
        jobs[0].execute = [](const LaneSlot &, bool ran_alone, uint32_t) {
            CHECK(ran_alone);
            return LaneJobResult{};
        };

        LaneConfig cfg;
        cfg.max_lanes = 2;
        cfg.ignore_env = true;
        cfg.vram_total_bytes = 0;
        cfg.vram_reserve_bytes = kDefaultVramReserveBytes;
        cfg.live_vram_stall_timeout_ms = 20;
        cfg.allow_oversized_alone = true;
        cfg.query_free_vram_bytes = [](uint64_t * out_free, uint64_t * out_total) {
            if (out_free) *out_free = 1ULL * GiB;
            if (out_total) *out_total = 0;
            return true;
        };

        LaneCommit got;
        LaneCallbacks cb;
        cb.commit = [&](const LaneCommit & c) { got = c; };

        LaneScheduler sched;
        const RunSummary s = sched.run(std::move(jobs), cfg, cb);
        CHECK(!s.aborted);
        CHECK(s.committed_jobs == 1);
        CHECK(s.oversized_dispatches == 1);
        CHECK(got.oversized_alone);
        CHECK(got.ran_alone);
        CHECK(!s.warning.empty());
    }

    // 13c: Live probe always returns 1 GiB with allow_oversized_alone = false -> fails cleanly.
    {
        std::vector<LaneJob> jobs(1);
        jobs[0].vram_bytes = 3ULL * GiB;
        jobs[0].execute = [](const LaneSlot &, bool, uint32_t) {
            CHECK(false);
            return LaneJobResult{};
        };

        LaneConfig cfg;
        cfg.max_lanes = 2;
        cfg.ignore_env = true;
        cfg.vram_total_bytes = 0;
        cfg.vram_reserve_bytes = kDefaultVramReserveBytes;
        cfg.live_vram_stall_timeout_ms = 20;
        cfg.allow_oversized_alone = false;
        cfg.query_free_vram_bytes = [](uint64_t * out_free, uint64_t * out_total) {
            if (out_free) *out_free = 1ULL * GiB;
            if (out_total) *out_total = 0;
            return true;
        };

        LaneCommit got;
        LaneCallbacks cb;
        cb.commit = [&](const LaneCommit & c) { got = c; };

        LaneScheduler sched;
        const RunSummary s = sched.run(std::move(jobs), cfg, cb);
        CHECK(s.aborted);
        CHECK(s.failed_jobs == 1);
        CHECK(got.status == LaneStatus::Failed);
    }

    // 13d: Probe fails with no static total -> warns and runs strictly 1 at a time.
    {
        std::atomic<size_t> active{0};
        std::atomic<size_t> peak{0};
        std::vector<LaneJob> jobs(4);
        for (auto & j : jobs) {
            j.vram_bytes = 1ULL * GiB;
            j.execute = [&](const LaneSlot &, bool ran_alone, uint32_t) {
                CHECK(ran_alone);
                const size_t cur = active.fetch_add(1) + 1;
                size_t prev = peak.load();
                while (cur > prev && !peak.compare_exchange_weak(prev, cur)) {}
                sleep_ms(8);
                active.fetch_sub(1);
                return LaneJobResult{};
            };
        }

        LaneConfig cfg;
        cfg.max_lanes = 4;
        cfg.ignore_env = true;
        cfg.vram_total_bytes = 0;
        cfg.query_free_vram_bytes = [](uint64_t *, uint64_t *) { return false; };

        LaneCallbacks cb;
        cb.commit = [](const LaneCommit & c) { CHECK(c.status == LaneStatus::Ok); };

        LaneScheduler sched;
        const RunSummary s = sched.run(std::move(jobs), cfg, cb);
        CHECK(peak.load() == 1);
        CHECK(s.committed_jobs == 4);
        CHECK(s.warning.find("query_free_vram_bytes failed") != std::string::npos);
    }

    // 13e: Probe supplies total VRAM when vram_total_bytes == 0.
    {
        std::vector<LaneJob> jobs(1);
        jobs[0].vram_bytes = 2ULL * GiB;
        jobs[0].execute = [](const LaneSlot &, bool, uint32_t) { return LaneJobResult{}; };

        LaneConfig cfg;
        cfg.max_lanes = 2;
        cfg.ignore_env = true;
        cfg.vram_total_bytes = 0;
        cfg.vram_reserve_bytes = kDefaultVramReserveBytes;
        cfg.query_free_vram_bytes = [](uint64_t * out_free, uint64_t * out_total) {
            if (out_free) *out_free = 8ULL * GiB;
            if (out_total) *out_total = 10ULL * GiB;
            return true;
        };

        LaneCallbacks cb;
        cb.commit = [](const LaneCommit & c) { CHECK(c.status == LaneStatus::Ok); };

        LaneScheduler sched;
        const RunSummary s = sched.run(std::move(jobs), cfg, cb);
        CHECK(s.has_static_vram_budget);
        CHECK(s.usable_vram_budget_bytes == 10ULL * GiB - kDefaultVramReserveBytes);
    }
}

// 14. TSan stress test with mixed sizes, Hessian groups, OOMs, and empty run.
void test_empty_and_tsan_stress() {
    LaneCallbacks cb;
    cb.commit = [](const LaneCommit &) { CHECK(false); };
    LaneConfig cfg;
    cfg.max_lanes = 4;
    cfg.ignore_env = true;
    LaneScheduler sched;
    const RunSummary empty_s = sched.run({}, cfg, cb);
    CHECK(empty_s.total_jobs == 0 && empty_s.committed_jobs == 0 && !empty_s.aborted);

    const size_t N = 100;
    std::atomic<int> in_flight{0};
    std::vector<LaneJob> jobs;
    jobs.reserve(N);
    for (size_t i = 0; i < N; ++i) {
        LaneJob j;
        j.name = "j" + std::to_string(i);
        j.vram_bytes = 100 + ((i * 73) % 400);
        j.hessian_key = (i % 7 == 0) ? 0 : ((i % 5) + 1);
        j.execute = [&, i](const LaneSlot &, bool ran_alone, uint32_t) {
            const int cur = in_flight.fetch_add(1) + 1;
            if (ran_alone) {
                CHECK(cur == 1);
            }
            if ((i % 13 == 0) && !ran_alone) {
                in_flight.fetch_sub(1);
                return LaneJobResult{LaneStatus::Oom, nullptr, "stress oom"};
            }
            std::this_thread::yield();
            in_flight.fetch_sub(1);
            auto p = std::make_shared<size_t>(i);
            return LaneJobResult{LaneStatus::Ok, p, ""};
        };
        jobs.push_back(std::move(j));
    }

    cfg.max_lanes = 8;
    cfg.vram_total_bytes = 1200 + kDefaultVramReserveBytes;
    cfg.vram_reserve_bytes = kDefaultVramReserveBytes;
    cfg.max_pending_commits = 10;
    cfg.max_oom_retries = 1;

    size_t expected = 0;
    cb.commit = [&](const LaneCommit & c) {
        CHECK(c.status == LaneStatus::Ok);
        CHECK(c.index == expected);
        CHECK(*std::static_pointer_cast<size_t>(c.payload) == expected);
        ++expected;
    };

    const RunSummary s = sched.run(std::move(jobs), cfg, cb);
    CHECK(!s.aborted);
    CHECK(expected == N);
    CHECK(s.succeeded_jobs == N);
    CHECK(s.peak_vram_reserved_bytes <= 1200);
}

} // namespace

int main() {
    test_commit_order();
    test_slot_thread_affinity();
    test_slot_init_failures();
    test_vram_budget_gate();
    test_largest_first_and_shared_hessian();
    test_serial_rollback_original_order();
    test_oom_requeue_alone();
    test_oom_exhausted();
    test_oversized_jobs();
    test_sliding_window_concurrency_and_oom();
    test_exception_safety();
    test_env_and_cuda_helpers();
    test_live_vram_probe_and_hang_guard();
    test_empty_and_tsan_stress();

    if (g_failures.load() == 0) {
        std::printf("[PASS] all enc-lanes tests passed\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d checks failed\n", g_failures.load());
    return 1;
}
