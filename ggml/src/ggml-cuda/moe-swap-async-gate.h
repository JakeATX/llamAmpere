#pragma once
// Measured choice between the blocking and the async swap planner (GGML_MOE_SWAP_ASYNC_AUTO=1, default off).
// Pure host logic, no CUDA: tests/test-moe-swap-async-gate.cpp drives it with synthetic timings.
//
// The gate starts blocking. Over `windows` scopes it sums the scope wall time (time between two consecutive
// swap scopes) and the time the blocking planner held the scope. If the planner held less than `min_share`
// of the wall time, it stays blocking for good. Otherwise it runs the async planner for `windows` scopes and
// keeps it unless the async mean scope time is more than `max_slowdown` above the blocking mean.
// Only decode scopes count: the caller passes decode = false for prompt chunks and mixed windows (the scheduler's
// window hint, ggml_backend_sched_moe_cache_set_decode_window); such a scope also drops the partial window, because a
// window must not straddle a phase change. The first decode scope after a prompt scope is not counted either: its
// interval holds the planner run that followed the last prompt chunk and the gap before the reply started. Scopes longer than `gap_ms` (idle gaps between requests) are not counted.
// A final decision is re-checked: after `recheck` counted decode scopes the gate measures again (0 = never).
// The decision changes only when planning runs, never what a plan contains.

#include <cstdint>

enum class moe_swap_async_gate_phase : int {
    measure_blocking = 0,
    trial_async      = 1,
    keep_blocking    = 2,
    keep_async       = 3,
};

struct moe_swap_async_gate {
    // knobs
    uint32_t windows      = 64;
    double   min_share    = 0.05;
    double   max_slowdown = 0.02;
    double   gap_ms       = 1000.0;
    uint32_t recheck      = 4096;

    // state
    moe_swap_async_gate_phase phase = moe_swap_async_gate_phase::measure_blocking;
    uint32_t n         = 0;   // counted scopes in the current phase
    double   wall_ms   = 0.0; // their wall time
    double   plan_ms   = 0.0; // blocking planner time inside them (measure phase only)
    double   blocking_mean_ms = 0.0;
    double   async_mean_ms    = 0.0;
    double   plan_share       = 0.0;
    uint32_t n_decided        = 0; // counted decode scopes since the last final decision
    uint32_t n_decisions      = 0; // final decisions so far
    bool     after_prompt     = false; // the last scope was a prompt scope: skip the next decode scope

    bool use_async() const {
        return phase == moe_swap_async_gate_phase::trial_async || phase == moe_swap_async_gate_phase::keep_async;
    }
    bool decided() const {
        return phase == moe_swap_async_gate_phase::keep_blocking || phase == moe_swap_async_gate_phase::keep_async;
    }
    void reset_window() {
        n = 0;
        wall_ms = 0.0;
        plan_ms = 0.0;
        after_prompt = false;
    }

    // One finished scope: scope_ms = wall time since the previous scope, blocking_plan_ms = time the blocking
    // planner ran inside it (0 when no plan ran or the plan ran async), decode = the scope was a decode / verify
    // window. Returns true when the phase changed.
    bool on_scope(double scope_ms, double blocking_plan_ms, bool decode = true) {
        if (!decode) {
            n = 0; // a window never mixes prompt and decode scopes
            wall_ms = 0.0;
            plan_ms = 0.0;
            after_prompt = true;
            return false;
        }
        if (after_prompt) {
            after_prompt = false;
            return false;
        }
        if (!(scope_ms > 0.0) || scope_ms > gap_ms) {
            return false;
        }
        if (decided()) {
            if (recheck == 0 || ++n_decided < recheck) {
                return false;
            }
            n_decided = 0;
            phase = moe_swap_async_gate_phase::measure_blocking;
            return true;
        }
        ++n;
        wall_ms += scope_ms;
        plan_ms += blocking_plan_ms > 0.0 ? blocking_plan_ms : 0.0;
        if (n < windows) {
            return false;
        }
        const double mean = wall_ms / n;
        if (phase == moe_swap_async_gate_phase::measure_blocking) {
            blocking_mean_ms = mean;
            plan_share = plan_ms / wall_ms;
            phase = plan_share >= min_share ? moe_swap_async_gate_phase::trial_async : moe_swap_async_gate_phase::keep_blocking;
        } else {
            async_mean_ms = mean;
            phase = async_mean_ms > blocking_mean_ms * (1.0 + max_slowdown) ?
                moe_swap_async_gate_phase::keep_blocking : moe_swap_async_gate_phase::keep_async;
        }
        if (decided()) {
            n_decided = 0;
            ++n_decisions;
        }
        n = 0;
        wall_ms = 0.0;
        plan_ms = 0.0;
        return true;
    }
};
