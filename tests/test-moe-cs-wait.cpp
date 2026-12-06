// fork CPUSPLIT88: the CPU-split join's wait rule (moe_cs_wait_over): ready, pending, the 2 s deadline, the old
// break-and-read past it, and the GGML_MOE_CPU_SPLIT_TIMEOUT_ABORT=1 abort before any result read.
#include "../ggml/src/ggml-cuda/moe-cpu-split.h"

#include <initializer_list>

#if !defined(_WIN32)
#include <cerrno>
#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

int main() {
    volatile unsigned long long timeouts = 0;
    const int32_t off = 0, on = 1;
    for (const int32_t * abort_late : {(const int32_t *) nullptr, &off, &on}) {
        if (!moe_cs_wait_over(7, 7, 3000000000ULL, &timeouts, abort_late) ||
            !moe_cs_wait_over(8, 7, 3000000000ULL, &timeouts, abort_late) ||
            moe_cs_wait_over(6, 7, 0, &timeouts, abort_late) ||
            moe_cs_wait_over(6, 7, 2000000000ULL, &timeouts, abort_late) || timeouts != 0) {
            return 1;
        }
    }
    // flag off: a late job stops the wait and counts one timeout (base behaviour)
    if (!moe_cs_wait_over(6, 7, 2000000001ULL, &timeouts, &off) || timeouts != 1) {
        return 1;
    }
#if !defined(_WIN32)
    const pid_t child = fork();
    if (child < 0) {
        return 1;
    }
    if (child == 0) {
        const rlimit no_core = { 0, 0 };
        if (setrlimit(RLIMIT_CORE, &no_core) != 0) {
            _exit(2);
        }
        moe_cs_wait_over(6, 7, 2000000001ULL, &timeouts, &on);
        _exit(3); // a late job must never reach its result reader
    }
    int status = 0;
    pid_t waited;
    do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    if (waited != child || !WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT) {
        return 1;
    }
    puts("CPU split wait: ready/pending/deadline/late break/late abort PASS");
#else
    puts("CPU split wait: ready/pending/deadline/late break PASS; late abort not checked on Windows");
#endif
    return 0;
}
