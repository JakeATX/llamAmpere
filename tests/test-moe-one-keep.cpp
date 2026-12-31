// (ONEKEEP) the automatic expert cache keeps one line free: the numbers of an 8 GB and a 12 GB card start (MiB), and the
// cases that stay as they were
#include "../src/llama-moe-reserve.h"

#include <cmath>
#include <cstdio>

static int fails = 0;

static void check(const char * what, double got, double want) {
    if (std::fabs(got - want) > 0.5) {
        fails++;
        fprintf(stderr, "FAIL %s: got %.1f, want %.1f\n", what, got, want);
    }
}

int main() {
    using namespace llama_moe_reserve;
    check("off unless asked: unset", one_keep_on(nullptr), 0);
    check("off unless asked: empty", one_keep_on(""), 0);
    check("=0 stays off", one_keep_on("0"), 0);
    check("=1 turns it on", one_keep_on("1"), 1);
    one_keep_input in;
    in.total_mib      = 7859;
    in.moe_margin_mib = 544; // 256 + 288 of the fit target
    in.tier_keep_mib  = 736; // 1024 - 544, + 256 hysteresis (the 48 MiB of late driver bytes are not given back)
    check("8 GB, one user", one_keep_give_back_mib(in), 780);
    // free 4,682, reserve 3,748, tiers 876: 58 MiB before, 838 after
    check("8 GB cache", 4682.0 - (3748 - one_keep_give_back_mib(in)) - 876, 838);
    in.total_mib = 11909;
    check("12 GB cache", 8688.0 - (3748 - one_keep_give_back_mib(in)) - 876, 4844);
    in.n_users = 4;
    check("several users, nothing measured (--fit off), keep the old cushion", one_keep_give_back_mib(in), 0);
    in.measured_limit = true;
    check("several users keep 700", one_keep_give_back_mib(in), 580);
    in.n_users         = 1;
    in.measured_limit  = false;
    in.keep_target_mib = 800;
    check("the screen floor of a plain start counts", one_keep_give_back_mib(in), 352);
    in.keep_target_mib = 1024;
    check("a given fit target is kept", one_keep_give_back_mib(in), 128);
    in.keep_target_mib = 4096;
    check("a large target gives nothing back and takes nothing", one_keep_give_back_mib(in), 0);
    in.keep_target_mib = 100;
    check("a small target keeps the line", one_keep_give_back_mib(in), 780);
    in.keep_target_mib  = 0;
    in.calibrated_floor = true;
    check("calibrated reserves stay", one_keep_give_back_mib(in), 0);
    in.calibrated_floor = false;
    in.tier_keep_mib    = 0;
    check("no KV tiers", one_keep_give_back_mib(in), 0);
    in.tier_keep_mib = 736;
    in.total_mib     = 24576;
    check("24 GB stays", one_keep_give_back_mib(in), 0);
    in.total_mib = 0;
    check("unknown card stays", one_keep_give_back_mib(in), 0);
    // prompt call rows: the same rule streamed and released, whatever other users hold
    check("513 tokens", prompt_call_rows(513, 4096, 16), 1024);
    check("2,048 tokens", prompt_call_rows(2048, 4096, 16), 2048);
    check("3,072 tokens", prompt_call_rows(3072, 4096, 512), 3072);
    check("4,096 tokens", prompt_call_rows(4096, 4096, 512), 4096);
    check("the ubatch caps", prompt_call_rows(9000, 2048, 512), 2048);
    check("a small call keeps the reserve", prompt_call_rows(100, 4096, 1024), 1024);
    // release or stream, 8 GB card (1,024 rows need 3,959, two slots 984, free with the cache released about 4,100)
    check("8 GB releases the cache", prompt_release_cache(1024, 512, 3959, 984, 4100, 100), 1);
    check("a large card streams", prompt_release_cache(2048, 512, 6376, 984, 8000, 100), 0);
    check("nothing above the boot rows: stream", prompt_release_cache(512, 512, 2309, 984, 3000, 100), 0);
    check("no owned-memory fit (KV loan): stream", prompt_release_cache(1024, 512, 0, 984, 0, 100), 0);
    // two users: a release must never leave fewer rows than the streamer, which may need 128 MiB less and lends the head
    check("the streamer may still fit these rows: stream", prompt_release_cache(1024, 512, 3959, 984, 4820, 0), 0);
    check("a head larger than the slots: stream", prompt_release_cache(1024, 512, 3959, 984, 3000, 900), 0);
    if (fails == 0) {
        printf("test-moe-one-keep: OK\n");
    }
    return fails ? 1 : 0;
}
