// LLAMA_SERVER_WARM_STAGGER rules (pure functions, no model)
#include "server-warm-stagger.h"

#include <cstdio>
#include <cstdlib>

static void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "warm stagger check failed: %s\n", what);
        std::exit(1);
    }
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

int main() {
    using S = server_warm_stagger;

    // off: the base rule, whatever the counters say
    S off;
    require(!off.on(), "default is off");
    require(off.launch_rule(0, 0) == S::LAUNCH, "off: idle server launches");
    require(off.launch_rule(0, 1) == S::DROP && off.launch_rule(1, 0) == S::DROP, "off: busy server drops");
    for (int i = 0; i < 8; i++) {
        require(!off.hold(true) && !off.hold(false), "off: never holds");
    }
    require(off.n_writer_rounds == 0, "off: no round is counted");
    require(off.piece_tokens(true, 2048) == 2048 && off.piece_tokens(false, 512) == 512, "off: one ubatch");

    // on: writers are fine, a prompt in flight makes the task wait
    S on;
    on.period = 4;
    on.piece  = 256;
    require(on.launch_rule(0, 0) == S::LAUNCH && on.launch_rule(0, 3) == S::LAUNCH, "on: launches next to writers");
    require(on.launch_rule(1, 0) == S::WAIT && on.launch_rule(2, 2) == S::WAIT, "on: waits for prompts");

    // one piece every K-th writer round, rounds without writers neither hold nor count
    int n_run = 0;
    for (int i = 0; i < 40; i++) {
        require(!on.hold(false), "on: no writer, no hold");
        n_run += on.hold(true) ? 0 : 1;
    }
    require(n_run == 10 && on.n_writer_rounds == 40, "on: 1 of 4 writer rounds runs");

    require(on.piece_tokens(true, 2048) == 256, "on: piece with writers");
    require(on.piece_tokens(true, 128) == 128, "on: piece is capped at one ubatch");
    require(on.piece_tokens(false, 2048) == 2048, "on: one ubatch without writers");
    on.piece = 0;
    require(on.piece_tokens(true, 2048) == 2048, "on: piece 0 = one ubatch");

    // only a new request parks the rest of a stopped warm task: after a slot erase the parked task would read the
    // erased conversation back in, after a restore it would overwrite the restored state
    on.piece = 256;
    require(on.park_on_stop(S::STOP_NEW_REQUEST), "on: a new request parks");
    require(!on.park_on_stop(S::STOP_SLOT_ERASE), "on: a slot erase never parks");
    require(!on.park_on_stop(S::STOP_SLOT_RESTORE), "on: a slot restore never parks");
    require(!on.park_on_stop(S::STOP_SLOT_SAVE), "on: a slot save never parks");
    require(!off.park_on_stop(S::STOP_NEW_REQUEST) && !off.park_on_stop(S::STOP_SLOT_ERASE), "off: nothing parks");

    // a slot erase / restore also forgets a task parked earlier for that slot, and only that slot
    {
        const int ids[3] = { 0, 1, 2 };
        bool keep[3] = { false, false, false };
        require(S::drop_parked_for(ids, keep, 3, 1) == 1 && keep[0] && !keep[1] && keep[2], "erase of slot 1 drops its parked task only");
        require(S::drop_parked_for(ids, keep, 3, 7) == 0 && keep[0] && keep[1] && keep[2], "restore of another slot drops nothing");
        require(S::drop_parked_for(ids, keep, 3, -1) == 3 && !keep[0] && !keep[1] && !keep[2], "unknown slot drops all");
    }

    // slot prompt state counter: a parked warm task relaunches only when the slot's prompt state is unchanged
    {
        const uint64_t s0 = 10;
        // unchanged case: slot prompt was not cleared or replaced after park -> waits during prompt, relaunches next to writers or when idle
        require(on.parked_state_matches(s0, s0), "unchanged slot state matches");
        require(on.relaunch_rule(s0, s0, 1, 0) == S::WAIT, "unchanged: waits while another slot reads prompt");
        require(on.relaunch_rule(s0, s0, 0, 1) == S::LAUNCH, "unchanged: relaunches next to writers");
        require(on.relaunch_rule(s0, s0, 0, 0) == S::LAUNCH, "unchanged: relaunches when idle");

        // clear by idle slot save (cache_idle_slots + unified KV saves and calls prompt_clear, bumping state)
        const uint64_t after_idle_save_clear = S::next_slot_state(s0);
        require(after_idle_save_clear != s0, "idle slot save clear bumps state counter");
        require(!on.parked_state_matches(s0, after_idle_save_clear), "idle slot save clear mismatches parked state");
        require(on.relaunch_rule(s0, after_idle_save_clear, 1, 0) == S::DROP, "idle slot save clear drops parked task during prompt");
        require(on.relaunch_rule(s0, after_idle_save_clear, 0, 1) == S::DROP, "idle slot save clear drops parked task next to writers");
        require(on.relaunch_rule(s0, after_idle_save_clear, 0, 0) == S::DROP, "idle slot save clear drops parked task when idle");

        // clear by try_clear_idle_slots under unified KV (purges idle slot via prompt_clear, bumping state)
        const uint64_t s_parked = 25;
        const uint64_t after_try_clear = S::next_slot_state(s_parked);
        require(!on.parked_state_matches(s_parked, after_try_clear), "try_clear_idle_slots mismatches parked state");
        require(on.relaunch_rule(s_parked, after_try_clear, 0, 1) == S::DROP, "try_clear_idle_slots drops parked task next to writers");
        require(on.relaunch_rule(s_parked, after_try_clear, 0, 0) == S::DROP, "try_clear_idle_slots drops parked task when idle");

        // flag off: never approves a parked relaunch
        require(!off.parked_state_matches(s0, s0), "off: parked state never matches");
        require(off.relaunch_rule(s0, s0, 0, 0) == S::DROP, "off: parked task never relaunches");
    }

    // proof line: once per warm task, and only for a piece that shares its batch with writer rows
    require(!on.piece_engaged(41, 0) && on.n_pieces == 0, "a piece alone in its batch is no proof and is not counted");
    require(on.piece_engaged(41, 2) && on.n_pieces == 1, "first overlapped piece of a task prints");
    require(!on.piece_engaged(41, 2) && on.n_pieces == 2, "later pieces of the task count but do not print");
    require(on.piece_engaged(42, 1) && on.n_pieces == 3, "the next warm task prints again");
    require(!off.piece_engaged(1, 4) && off.n_pieces == 0, "off: never");
    // W-REC-4 F1: an isolated staggered piece (writers sat out for a checkpoint-restored warm prompt) is counted apart
    require(!on.piece_engaged(43, 0, false) && on.n_pieces == 3 && on.n_pieces_isolated == 0, "alone without the stagger reason: still no proof");
    require(on.piece_engaged(43, 0, true) && on.n_pieces_isolated == 1 && on.n_pieces == 3, "first isolated staggered piece of a task prints");
    require(!on.piece_engaged(43, 0, true) && on.n_pieces_isolated == 2, "later isolated pieces count but do not print");
    require(!on.piece_engaged(43, 2) && on.n_pieces == 4 && on.n_pieces_isolated == 2, "co-batched piece of the same task: counted, no second print");
    require(!off.piece_engaged(2, 0, true) && off.n_pieces_isolated == 0, "off: isolated never");

    // a request pinned to a slot busy with a foreground task is deferred without stopping warm slots
    require(on.defer_pinned_keep_warm(true, true, false), "pinned slot busy with a foreground task: keep warm slots");
    require(!on.defer_pinned_keep_warm(true, true, true), "pinned slot runs the warm task: stop it (base)");
    require(!on.defer_pinned_keep_warm(true, false, false), "pinned slot free: base path");
    require(!on.defer_pinned_keep_warm(false, true, false), "unknown pinned slot: base path");
    require(!off.defer_pinned_keep_warm(true, true, false), "off: base path");

    // env parsing: unset and garbage are off
    set_env("LLAMA_SERVER_WARM_STAGGER", nullptr);
    set_env("LLAMA_SERVER_WARM_STAGGER_PIECE", nullptr);
    require(!S::from_env().on(), "unset env is off");
    set_env("LLAMA_SERVER_WARM_STAGGER", "-3");
    require(!S::from_env().on(), "negative is off");
    set_env("LLAMA_SERVER_WARM_STAGGER", "8");
    set_env("LLAMA_SERVER_WARM_STAGGER_PIECE", "512");
    require(S::from_env().period == 8 && S::from_env().piece == 512, "env values are read");

    std::printf("warm stagger: OK\n");
    return 0;
}
