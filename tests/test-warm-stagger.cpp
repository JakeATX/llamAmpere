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
