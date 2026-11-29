#include "ggml-impl.h"

#include <atomic>
#include <cstdlib>
#include <exception>

static std::atomic<int> ggml_log_once_epoch_cur{0};

int ggml_log_once_epoch(void) {
    return ggml_log_once_epoch_cur.load(std::memory_order_relaxed);
}

void ggml_log_once_new_epoch(void) {
    ggml_log_once_epoch_cur.fetch_add(1, std::memory_order_relaxed);
}

static std::terminate_handler previous_terminate_handler;

GGML_NORETURN static void ggml_uncaught_exception() {
    ggml_print_backtrace();
    if (previous_terminate_handler) {
        previous_terminate_handler();
    }
    abort(); // unreachable unless previous_terminate_handler was nullptr
}

static bool ggml_uncaught_exception_init = []{
    const char * GGML_NO_BACKTRACE = getenv("GGML_NO_BACKTRACE");
    if (GGML_NO_BACKTRACE) {
        return false;
    }
    const auto prev{std::get_terminate()};
    GGML_ASSERT(prev != ggml_uncaught_exception);
    previous_terminate_handler = prev;
    std::set_terminate(ggml_uncaught_exception);
    return true;
}();
