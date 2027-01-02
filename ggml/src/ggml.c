#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-version.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-sparse-mqa.h"
#include "ggml-threading.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "ggml-inkrel.h"
#include "ggml-fa-kqpos.h"
#include "ggml-moe-onegraph.h"

// FIXME: required here for quantization functions
#include "ggml-quants.h"
#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-ait5v.h"
#include "ggml-aitvl.h"
#include "ggml-ai65nl.h"

#ifdef GGML_USE_CPU_HBM
#include <hbwmalloc.h>
#endif

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>
#endif

#define UNUSED GGML_UNUSED

static_assert(GGML_VERSION_MAJOR == 1, "major version update requires attending to all [TAG_GGML_VERSION_MAJOR_UPDATE] tags");

uint64_t ggml_graph_next_uid(void) {
#ifdef _MSC_VER
#if defined(_WIN32)
    static volatile LONG counter = 1;
    return (uint64_t) InterlockedIncrement(&counter) - 1;
#else
    static volatile long long counter = 1;
    return (uint64_t) _InterlockedIncrement64(&counter) - 1;
#endif
#else
    static uint64_t counter = 1;
    return __atomic_fetch_add(&counter, 1, __ATOMIC_RELAXED);
#endif
}

// Needed for ggml_fp32_to_bf16_row()
#if defined(__AVX512BF16__)
#if defined(_MSC_VER) && !defined(__clang__)
#define m512i(p) p
#else
#include <immintrin.h>
#define m512i(p) (__m512i)(p)
#endif // defined(_MSC_VER) && !defined(__clang__)
#endif // defined(__AVX512BF16__)

#if defined(__linux__) || \
    defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__) || \
    (defined(__APPLE__) && !TARGET_OS_TV && !TARGET_OS_WATCH)

#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/wait.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif

#if defined(__ANDROID__)
#include <unwind.h>
#include <dlfcn.h>
#include <stdio.h>

struct backtrace_state {
    void ** current;
    void ** end;
};

static _Unwind_Reason_Code unwind_callback(struct _Unwind_Context* context, void* arg) {
    struct backtrace_state * state = (struct backtrace_state *)arg;
    uintptr_t pc = _Unwind_GetIP(context);
    if (pc) {
        if (state->current == state->end) {
            return _URC_END_OF_STACK;
        } else {
            *state->current++ = (void*)pc;
        }
    }
    return _URC_NO_REASON;
}

static void ggml_print_backtrace_symbols(void) {
    const int max = 100;
    void* buffer[max];

    struct backtrace_state state = {buffer, buffer + max};
    _Unwind_Backtrace(unwind_callback, &state);

    int count = state.current - buffer;

    for (int idx = 0; idx < count; ++idx) {
        const void * addr = buffer[idx];
        const char * symbol = "";

        Dl_info info;
        if (dladdr(addr, &info) && info.dli_sname) {
            symbol = info.dli_sname;
        }

        fprintf(stderr, "%d: %p %s\n", idx, addr, symbol);
    }
}
#elif defined(__linux__) && defined(__GLIBC__)
#include <execinfo.h>
static void ggml_print_backtrace_symbols(void) {
    void * trace[100];
    int nptrs = backtrace(trace, sizeof(trace)/sizeof(trace[0]));
    backtrace_symbols_fd(trace, nptrs, STDERR_FILENO);
}
#elif defined(__APPLE__)
#include <execinfo.h>
static void ggml_print_backtrace_symbols(void) {
    void * trace[100];
    int nptrs = backtrace(trace, sizeof(trace)/sizeof(trace[0]));
    backtrace_symbols_fd(trace, nptrs, STDERR_FILENO);
}
#else
static void ggml_print_backtrace_symbols(void) {
    // platform not supported
}
#endif

void ggml_print_backtrace(void) {
    const char * GGML_NO_BACKTRACE = getenv("GGML_NO_BACKTRACE");
    if (GGML_NO_BACKTRACE) {
        return;
    }
#if defined(__APPLE__)
    // On macOS, fork+debugger attachment is problematic due to:
    // 1. libdispatch "poisons" forked child processes
    // 2. lldb has issues attaching to parent from forked child
    // Use simple backtrace() instead to avoid Terminal.app crashes
    const char * GGML_BACKTRACE_LLDB = getenv("GGML_BACKTRACE_LLDB");
    if (!GGML_BACKTRACE_LLDB) {
        fprintf(stderr, "WARNING: Using native backtrace. Set GGML_BACKTRACE_LLDB for more info.\n");
        fprintf(stderr, "WARNING: GGML_BACKTRACE_LLDB may cause native MacOS Terminal.app to crash.\n");
        fprintf(stderr, "See: https://github.com/ggml-org/llama.cpp/pull/17869\n");
        ggml_print_backtrace_symbols();
        return;
    }
#endif
#if defined(__linux__)
    FILE * f = fopen("/proc/self/status", "r");
    size_t size = 0;
    char * line = NULL;
    ssize_t length = 0;
    while ((length = getline(&line, &size, f)) > 0) {
        if (!strncmp(line, "TracerPid:", sizeof("TracerPid:") - 1) &&
            (length != sizeof("TracerPid:\t0\n") - 1 || line[length - 2] != '0')) {
            // Already being debugged, and the breakpoint is the later abort()
            free(line);
            fclose(f);
            return;
        }
    }
    free(line);
    fclose(f);
    int lock[2] = { -1, -1 };
    (void) !pipe(lock); // Don't start gdb until after PR_SET_PTRACER
#endif
    const int parent_pid = getpid();
    const int child_pid = fork();
    if (child_pid < 0) { // error
#if defined(__linux__)
        close(lock[1]);
        close(lock[0]);
#endif
        return;
    } else if (child_pid == 0) { // child
        char attach[32];
        snprintf(attach, sizeof(attach), "attach %d", parent_pid);
#if defined(__linux__)
        close(lock[1]);
        (void) !read(lock[0], lock, 1);
        close(lock[0]);
#endif
        // try gdb
        execlp("gdb", "gdb", "--batch",
            "-ex", "set style enabled on",
            "-ex", attach,
            "-ex", "bt -frame-info source-and-location",
            "-ex", "detach",
            "-ex", "quit",
            (char *) NULL);
        // try lldb
        execlp("lldb", "lldb", "--batch",
            "-o", "bt",
            "-o", "quit",
            "-p", &attach[sizeof("attach ") - 1],
            (char *) NULL);
        // gdb failed, fallback to backtrace_symbols
        ggml_print_backtrace_symbols();
        _Exit(0);
    } else { // parent
#if defined(__linux__)
        prctl(PR_SET_PTRACER, child_pid);
        close(lock[1]);
        close(lock[0]);
#endif
        waitpid(child_pid, NULL, 0);
    }
}
#else
void ggml_print_backtrace(void) {
    // platform not supported
}
#endif

static ggml_abort_callback_t g_abort_callback = NULL;

// Set the abort callback (passing null will restore original abort functionality: printing a message to stdout)
GGML_API ggml_abort_callback_t ggml_set_abort_callback(ggml_abort_callback_t callback) {
    ggml_abort_callback_t ret_val = g_abort_callback;
    g_abort_callback = callback;
    return ret_val;
}

void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fflush(stdout);

    char message[2048];
    int offset = snprintf(message, sizeof(message), "%s:%d: ", file, line);

    va_list args;
    va_start(args, fmt);
    vsnprintf(message + offset, sizeof(message) - offset, fmt, args);
    va_end(args);

    if (g_abort_callback) {
        g_abort_callback(message);
    } else {
        // default: print error and backtrace to stderr
        fprintf(stderr, "%s\n", message);
        ggml_print_backtrace();
    }

    abort();
}

// ggml_print_backtrace is registered with std::set_terminate by ggml.cpp

//
// logging
//

struct ggml_logger_state {
    ggml_log_callback log_callback;
    void * log_callback_user_data;
};
static struct ggml_logger_state g_logger_state = {ggml_log_callback_default, NULL};

static void ggml_log_internal_v(enum ggml_log_level level, const char * format, va_list args) {
    if (format == NULL) {
        return;
    }
    va_list args_copy;
    va_copy(args_copy, args);
    char buffer[128];
    int len = vsnprintf(buffer, 128, format, args);
    if (len < 128) {
        g_logger_state.log_callback(level, buffer, g_logger_state.log_callback_user_data);
    } else {
        char * buffer2 = (char *) calloc(len + 1, sizeof(char));
        vsnprintf(buffer2, len + 1, format, args_copy);
        buffer2[len] = 0;
        g_logger_state.log_callback(level, buffer2, g_logger_state.log_callback_user_data);
        free(buffer2);
    }
    va_end(args_copy);
}

void ggml_log_internal(enum ggml_log_level level, const char * format, ...) {
    va_list args;
    va_start(args, format);
    ggml_log_internal_v(level, format, args);
    va_end(args);
}

void ggml_log_callback_default(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    fputs(text, stderr);
    fflush(stderr);
}

//
// end of logging block
//

#ifdef GGML_USE_ACCELERATE
// uncomment to use vDSP for soft max computation
// note: not sure if it is actually faster
//#define GGML_SOFT_MAX_ACCELERATE
#endif


// the thread sanitizer does not intercept vm_allocate and vm_deallocate, so it produces false positives
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif

void * ggml_aligned_malloc(size_t size) {
#if defined(__s390x__)
    const int alignment = 256;
#else
    const int alignment = 64;
#endif

#if defined(_MSC_VER) || defined(__MINGW32__)
    return _aligned_malloc(size, alignment);
#else
    if (size == 0) {
        GGML_LOG_WARN("Behavior may be unexpected when allocating 0 bytes for ggml_aligned_malloc!\n");
        return NULL;
    }
    void * aligned_memory = NULL;
  #ifdef GGML_USE_CPU_HBM
    int result = hbw_posix_memalign(&aligned_memory, alignment, size);
  #elif defined(__APPLE__) && !defined(GGML_TSAN_ENABLED)
    // libmalloc can keep freed pages in the process footprint, vm_deallocate returns them at once
    GGML_UNUSED(alignment);
    kern_return_t alloc_status = vm_allocate((vm_map_t) mach_task_self(), (vm_address_t *) &aligned_memory, size, VM_FLAGS_ANYWHERE);
    int result = EFAULT;
    switch (alloc_status) {
        case KERN_SUCCESS:
            result = 0;
            break;
        case KERN_INVALID_ADDRESS:
            result = EINVAL;
            break;
        case KERN_NO_SPACE:
            result = ENOMEM;
            break;
        default:
            result = EFAULT;
            break;
    }
  #else
    int result = posix_memalign(&aligned_memory, alignment, size);
  #endif
    if (result != 0) {
        // Handle allocation failure
        const char *error_desc = "unknown allocation error";
        switch (result) {
            case EINVAL:
                error_desc = "invalid alignment value";
                break;
            case ENOMEM:
                error_desc = "insufficient memory";
                break;
        }
        GGML_LOG_ERROR("%s: %s (attempted to allocate %6.2f MB)\n", __func__, error_desc, size/(1024.0*1024.0));
        return NULL;
    }
    return aligned_memory;
#endif
}

void ggml_aligned_free(void * ptr, size_t size) {
    GGML_UNUSED(size);
#if defined(_MSC_VER) || defined(__MINGW32__)
    _aligned_free(ptr);
#elif GGML_USE_CPU_HBM
    if (ptr != NULL) {
        hbw_free(ptr);
    }
#elif defined(__APPLE__) && !defined(GGML_TSAN_ENABLED)
    if (ptr != NULL) {
        vm_deallocate((vm_map_t)mach_task_self(), (vm_address_t)ptr, size);
    }
#else
    free(ptr);
#endif
}


inline static void * ggml_malloc(size_t size) {
    if (size == 0) {
        GGML_LOG_WARN("Behavior may be unexpected when allocating 0 bytes for ggml_malloc!\n");
        return NULL;
    }
    void * result = malloc(size);
    if (result == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %6.2f MB\n", __func__, size/(1024.0*1024.0));
        GGML_ABORT("fatal error");
    }
    return result;
}

// calloc
inline static void * ggml_calloc(size_t num, size_t size) {
    if (num == 0 || size == 0) {
        GGML_LOG_WARN("Behavior may be unexpected when allocating 0 bytes for ggml_calloc!\n");
        return NULL;
    }
    void * result = calloc(num, size);
    if (result == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %6.2f MB\n", __func__, size/(1024.0*1024.0));
        GGML_ABORT("fatal error");
    }
    return result;
}

#define GGML_MALLOC(size)      ggml_malloc(size)
#define GGML_CALLOC(num, size) ggml_calloc(num, size)

#define GGML_FREE(ptr) free(ptr)

const char * ggml_status_to_string(enum ggml_status status) {
    switch (status) {
        case GGML_STATUS_ALLOC_FAILED: return "GGML status: error (failed to allocate memory)";
        case GGML_STATUS_FAILED:       return "GGML status: error (operation failed)";
        case GGML_STATUS_SUCCESS:      return "GGML status: success";
        case GGML_STATUS_ABORTED:      return "GGML status: warning (operation aborted)";
    }

    return "GGML status: unknown";
}

float ggml_fp16_to_fp32(ggml_fp16_t x) {
#define ggml_fp16_to_fp32 do_not_use__ggml_fp16_to_fp32__in_ggml
    return GGML_FP16_TO_FP32(x);
}

ggml_fp16_t ggml_fp32_to_fp16(float x) {
#define ggml_fp32_to_fp16 do_not_use__ggml_fp32_to_fp16__in_ggml
    return GGML_FP32_TO_FP16(x);
}

float ggml_bf16_to_fp32(ggml_bf16_t x) {
#define ggml_bf16_to_fp32 do_not_use__ggml_bf16_to_fp32__in_ggml
    return GGML_BF16_TO_FP32(x);  // it just left shifts
}

ggml_bf16_t ggml_fp32_to_bf16(float x) {
#define ggml_fp32_to_bf16 do_not_use__ggml_fp32_to_bf16__in_ggml
    return GGML_FP32_TO_BF16(x);
}

void ggml_fp16_to_fp32_row(const ggml_fp16_t * x, float * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = GGML_FP16_TO_FP32(x[i]);
    }
}

void ggml_fp32_to_fp16_row(const float * x, ggml_fp16_t * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = GGML_FP32_TO_FP16(x[i]);
    }
}

void ggml_bf16_to_fp32_row(const ggml_bf16_t * x, float * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

void ggml_fp32_to_bf16_row_ref(const float * x, ggml_bf16_t * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = ggml_compute_fp32_to_bf16(x[i]);
    }
}

void ggml_fp32_to_bf16_row(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX512BF16__)
  // subnormals are flushed to zero on this platform
  for (; i + 32 <= n; i += 32) {
        _mm512_storeu_si512(
            (__m512i *)(y + i),
            m512i(_mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + i + 16),
                                _mm512_loadu_ps(x + i))));
  }
#endif
    for (; i < n; i++) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

bool ggml_guid_matches(ggml_guid_t guid_a, ggml_guid_t guid_b) {
    return memcmp(guid_a, guid_b, sizeof(ggml_guid)) == 0;
}

const char * ggml_version(void) {
    return GGML_VERSION;
}

const char * ggml_commit(void) {
    return GGML_COMMIT;
}

//
// timing
//

#if defined(_MSC_VER) || defined(__MINGW32__)
static int64_t timer_freq, timer_start;
static BOOL CALLBACK ggml_time_init_once(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    UNUSED(once);
    UNUSED(param);
    UNUSED(ctx);

    LARGE_INTEGER t;
    QueryPerformanceFrequency(&t);
    timer_freq = t.QuadPart;

    QueryPerformanceCounter(&t);
    timer_start = t.QuadPart;

    return TRUE;
}
void ggml_time_init(void) {
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    InitOnceExecuteOnce(&once, ggml_time_init_once, NULL, NULL);
}
int64_t ggml_time_ms(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (int64_t) (((double) (t.QuadPart - timer_start) / timer_freq) * 1000);
}
int64_t ggml_time_us(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (int64_t) (((double) (t.QuadPart - timer_start) / timer_freq) * 1000000);
}
#else
void ggml_time_init(void) {}
int64_t ggml_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec*1000 + (int64_t)ts.tv_nsec/1000000;
}

int64_t ggml_time_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec*1000000 + (int64_t)ts.tv_nsec/1000;
}
#endif

int64_t ggml_cycles(void) {
    return clock();
}

int64_t ggml_cycles_per_ms(void) {
    return CLOCKS_PER_SEC/1000;
}

//
// cross-platform UTF-8 file paths
//

#ifdef _WIN32
static wchar_t * ggml_mbstowcs(const char * mbs) {
    int wlen = MultiByteToWideChar(CP_UTF8, 0, mbs, -1, NULL, 0);
    if (!wlen) {
        errno = EINVAL;
        return NULL;
    }

    wchar_t * wbuf = GGML_MALLOC(wlen * sizeof(wchar_t));
    wlen = MultiByteToWideChar(CP_UTF8, 0, mbs, -1, wbuf, wlen);
    if (!wlen) {
        GGML_FREE(wbuf);
        errno = EINVAL;
        return NULL;
    }

    return wbuf;
}
#endif

FILE * ggml_fopen(const char * fname, const char * mode) {
#ifdef _WIN32
    FILE * file = NULL;

    // convert fname (UTF-8)
    wchar_t * wfname = ggml_mbstowcs(fname);
    if (wfname) {
        // convert mode (UTF-8)
        wchar_t * wmode = ggml_mbstowcs(mode);
        if (wmode) {
            // open file
            file = _wfopen(wfname, wmode);
            GGML_FREE(wmode);
        }

        GGML_FREE(wfname);
    }

    return file;
#else
    return fopen(fname, mode);
#endif

}

static const struct ggml_type_traits type_traits[GGML_TYPE_COUNT] = {
    [GGML_TYPE_I8] = {
        .type_name                = "i8",
        .blck_size                = 1,
        .type_size                = sizeof(int8_t),
        .is_quantized             = false,
    },
    [GGML_TYPE_I16] = {
        .type_name                = "i16",
        .blck_size                = 1,
        .type_size                = sizeof(int16_t),
        .is_quantized             = false,
    },
    [GGML_TYPE_I32] = {
        .type_name                = "i32",
        .blck_size                = 1,
        .type_size                = sizeof(int32_t),
        .is_quantized             = false,
    },
    [GGML_TYPE_I64] = {
        .type_name                = "i64",
        .blck_size                = 1,
        .type_size                = sizeof(int64_t),
        .is_quantized             = false,
    },
    [GGML_TYPE_F64] = {
        .type_name                = "f64",
        .blck_size                = 1,
        .type_size                = sizeof(double),
        .is_quantized             = false,
    },
    [GGML_TYPE_F32] = {
        .type_name                = "f32",
        .blck_size                = 1,
        .type_size                = sizeof(float),
        .is_quantized             = false,
    },
    [GGML_TYPE_F16] = {
        .type_name                = "f16",
        .blck_size                = 1,
        .type_size                = sizeof(ggml_fp16_t),
        .is_quantized             = false,
        .to_float                 = (ggml_to_float_t) ggml_fp16_to_fp32_row,
        .from_float_ref           = (ggml_from_float_t) ggml_fp32_to_fp16_row,
    },
    [GGML_TYPE_Q1_0] = {
        .type_name                = "q1_0",
        .blck_size                = QK1_0,
        .type_size                = sizeof(block_q1_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q1_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q1_0_ref,
    },
    [GGML_TYPE_Q2_0] = {
        .type_name                = "q2_0",
        .blck_size                = QK2_0,
        .type_size                = sizeof(block_q2_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q2_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q2_0_ref,
    },
    [GGML_TYPE_PQ2_0] = {
        .type_name                = "pq2_0",
        .blck_size                = QK_PQ2_0,
        .type_size                = sizeof(block_pq2_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_pq2_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_pq2_0_ref,
    },
    [GGML_TYPE_PTQ1_0] = {
        .type_name                = "ptq1_0",
        .blck_size                = QK_PTQ1_0,
        .type_size                = sizeof(block_ptq1_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_ptq1_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_ptq1_0_ref,
    },
    [GGML_TYPE_Q4_0] = {
        .type_name                = "q4_0",
        .blck_size                = QK4_0,
        .type_size                = sizeof(block_q4_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q4_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q4_0_ref,
    },
    [GGML_TYPE_Q4_1] = {
        .type_name                = "q4_1",
        .blck_size                = QK4_1,
        .type_size                = sizeof(block_q4_1),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q4_1,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q4_1_ref,
    },
    [4] = { // GGML_TYPE_Q4_2
        .type_name                = "REMOVED",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [5] = { // GGML_TYPE_Q4_3
        .type_name                = "REMOVED",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [GGML_TYPE_Q5_0] = {
        .type_name                = "q5_0",
        .blck_size                = QK5_0,
        .type_size                = sizeof(block_q5_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q5_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q5_0_ref,
    },
    [GGML_TYPE_Q5_1] = {
        .type_name                = "q5_1",
        .blck_size                = QK5_1,
        .type_size                = sizeof(block_q5_1),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q5_1,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q5_1_ref,
    },
    [GGML_TYPE_Q8_0] = {
        .type_name                = "q8_0",
        .blck_size                = QK8_0,
        .type_size                = sizeof(block_q8_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q8_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q8_0_ref,
    },
    [GGML_TYPE_Q8_1] = {
        .type_name                = "q8_1",
        .blck_size                = QK8_1,
        .type_size                = sizeof(block_q8_1),
        .is_quantized             = true,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q8_1_ref,
    },
    [GGML_TYPE_Q8_CR] = {
        .type_name                = "q8_cr",
        .blck_size                = QK8_CR,
        .type_size                = sizeof(block_q8_cr),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q8_cr,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q8_cr_ref,
    },
    [GGML_TYPE_Q5_CR] = {
        .type_name                = "q5_cr",
        .blck_size                = QK8_CR,
        .type_size                = sizeof(block_q5_cr),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q5_cr,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q5_cr_ref,
    },
    [GGML_TYPE_Q6_CR] = {
        .type_name                = "q6_cr",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q6_cr),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q6_cr,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q6_cr_ref,
    },
    [GGML_TYPE_EXL3_2] = {
        .type_name                = "exl3_2",
        .blck_size                = 256,
        .type_size                = 32 * 2,
        .is_quantized             = true,
        .to_float                 = NULL, // not row-addressable: ggml_exl3_dequantize_row_group
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_EXL3_3] = {
        .type_name                = "exl3_3",
        .blck_size                = 256,
        .type_size                = 32 * 3,
        .is_quantized             = true,
        .to_float                 = NULL, // not row-addressable: ggml_exl3_dequantize_row_group
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_EXL3_4] = {
        .type_name                = "exl3_4",
        .blck_size                = 256,
        .type_size                = 32 * 4,
        .is_quantized             = true,
        .to_float                 = NULL, // not row-addressable: ggml_exl3_dequantize_row_group
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_EXL3_5] = {
        .type_name                = "exl3_5",
        .blck_size                = 256,
        .type_size                = 32 * 5,
        .is_quantized             = true,
        .to_float                 = NULL, // not row-addressable: ggml_exl3_dequantize_row_group
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_EXL3_6] = {
        .type_name                = "exl3_6",
        .blck_size                = 256,
        .type_size                = 32 * 6,
        .is_quantized             = true,
        .to_float                 = NULL, // not row-addressable: ggml_exl3_dequantize_row_group
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_EXL3_7] = {
        .type_name                = "exl3_7",
        .blck_size                = 256,
        .type_size                = 32 * 7,
        .is_quantized             = true,
        .to_float                 = NULL, // not row-addressable: ggml_exl3_dequantize_row_group
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_EXL3_8] = {
        .type_name                = "exl3_8",
        .blck_size                = 256,
        .type_size                = 32 * 8,
        .is_quantized             = true,
        .to_float                 = NULL, // not row-addressable: ggml_exl3_dequantize_row_group
        .from_float_ref           = NULL,
    },

    [GGML_TYPE_AIT5_U] = {
        .type_name                = "ait5_u",
        .blck_size                = 128,
        .type_size                = 82,   // per row and 128 K (fp16 scale + 128 x 5 bits), stored as 16-row units
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row units, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT2_U] = {
        .type_name                = "ait2_u",
        .blck_size                = 128,
        .type_size                = 34,
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row units, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT2P_U] = {
        .type_name                = "ait2p_u",
        .blck_size                = 128,
        .type_size                = 34,   // AIT2_U bytes; levels from the AIT2P pair table
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row units, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT2_U2] = {
        .type_name                = "ait2_u2",
        .blck_size                = 640,
        .type_size                = 162,
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row blocks, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT3_U2] = {
        .type_name                = "ait3_u2",
        .blck_size                = 640,
        .type_size                = 242,
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row blocks, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT2_U2_512] = {
        .type_name                = "ait2_u2_512",
        .blck_size                = 512,
        .type_size                = 130,
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row blocks, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT3_U2_512] = {
        .type_name                = "ait3_u2_512",
        .blck_size                = 512,
        .type_size                = 194,
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row blocks, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT4_U2_512] = {
        .type_name                = "ait4_u2_512",
        .blck_size                = 512,
        .type_size                = 258,
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row blocks, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT5V_U2_512] = {
        .type_name                = "ait5v_u2_512",
        .blck_size                = 512,
        .type_size                = 322,
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row blocks, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT4V_U2_512] = {
        .type_name                = "ait4v_u2_512",
        .blck_size                = 512,
        .type_size                = 258,
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row blocks, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT2V] = {
        .type_name                = "ait2v",
        .blck_size                = 256,
        .type_size                = 64,   // payload/256; exact row_size = K/4 + 6 B via ggml_aitvl_row_size
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT25V] = {
        .type_name                = "ait25v",
        .blck_size                = 256,
        .type_size                = 80,   // payload/256; exact row_size = 5K/16 + ceil(K/2048)*2 B via ggml_aitvl_row_size
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT3V] = {
        .type_name                = "ait3v",
        .blck_size                = 256,
        .type_size                = 96,   // payload/256; exact row_size = 3K/8 + 2 B via ggml_aitvl_row_size
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT35V] = {
        .type_name                = "ait35v",
        .blck_size                = 256,
        .type_size                = 112,  // payload/256; exact row_size = 7K/16 + 4 B via ggml_aitvl_row_size
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT175V] = {
        .type_name                = "ait175v",
        .blck_size                = 256,
        .type_size                = 56,   // payload/256; exact row_size = 7K/32 + 6 B via ggml_aitvl_row_size
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT3V2] = {
        .type_name                = "ait3v2",
        .blck_size                = 256,
        .type_size                = 96,   // payload/256; exact row_size = 3K/8 + 2 B via ggml_aitvl_row_size
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT35V2] = {
        .type_name                = "ait35v2",
        .blck_size                = 256,
        .type_size                = 112,  // payload/256; exact row_size = 7K/16 + 4 B via ggml_aitvl_row_size
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT25V2] = {
        .type_name                = "ait25v2",
        .blck_size                = 256,
        .type_size                = 80,   // payload/256; exact row_size = 5K/16 + 4 B via ggml_aitvl_row_size
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT1V] = {
        // Legacy/retired type 144 (may hold IH4_ROT_0C [0..60] or pre-split TRI-2B): kept in traits for header inspection; refused on load.
        .type_name                = "ait1v",
        .blck_size                = 256,
        .type_size                = 32,
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT1V_T2B] = {
        .type_name                = "ait1v_t2b",
        .blck_size                = 256,
        .type_size                = 32,   // payload/256; exact row_size = K/8 + 2 B via ggml_aitvl_row_size
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT4_U2] = {
        .type_name                = "ait4_u2",
        .blck_size                = 640,
        .type_size                = 322,
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row blocks, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT3_U] = {
        .type_name                = "ait3_u",
        .blck_size                = 128,
        .type_size                = 50,
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row units, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIF25_U] = {
        .type_name                = "aif25_u",
        .blck_size                = 128,
        .type_size                = 42,
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row units; not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIF175_U2] = {
        .type_name                = "aif175_u2",
        .blck_size                = 512,
        .type_size                = 114,
        .is_quantized             = true,
        .to_float                 = NULL, // whole 16-row blocks
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIF25_U2] = {
        .type_name                = "aif25_u2",
        .blck_size                = 640,
        .type_size                = 202,
        .is_quantized             = true,
        .to_float                 = NULL, // whole 16-row blocks
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIF25_U2_512] = {
        .type_name                = "aif25_u2_512",
        .blck_size                = 512,
        .type_size                = 162,
        .is_quantized             = true,
        .to_float                 = NULL, // whole 16-row blocks
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIF25_V3] = {
        .type_name                = "aif25_v3",
        .blck_size                = 256,
        .type_size                = 82,   // 16 x 256 slab = 1,312 B (2.5625 bpw)
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row slabs; use ggml_aif25_v3_dequantize_slab
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIF25_V3_128] = {
        .type_name                = "aif25_v3_128",
        .blck_size                = 128,
        .type_size                = 42,   // 16 x 128 slab = 672 B (2.6250 bpw)
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row slabs; use ggml_aif25_v3_dequantize_slab
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIF35_V3] = {
        .type_name                = "aif35_v3",
        .blck_size                = 256,
        .type_size                = 114,  // 16 x 256 slab = 1,824 B (3.5625 bpw)
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row slabs; use ggml_aif35_v3_dequantize_slab
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_PRQ2] = {
        .type_name                = "prq2",
        .blck_size                = 128,
        .type_size                = 33,
        .is_quantized             = true,
    },
    [GGML_TYPE_PRQ2_G32] = {
        .type_name                = "prq2_g32",
        .blck_size                = 128,
        .type_size                = 36,
        .is_quantized             = true,
    },
    [GGML_TYPE_PRQ2_G16] = {
        .type_name                = "prq2_g16",
        .blck_size                = 128,
        .type_size                = 40,
        .is_quantized             = true,
    },
    [GGML_TYPE_PRQ1] = {
        .type_name                = "prq1",
        .blck_size                = 128,
        .type_size                = 17,
        .is_quantized             = true,
    },
    [GGML_TYPE_PRQ3] = {
        .type_name                = "prq3",
        .blck_size                = 128,
        .type_size                = 49,
        .is_quantized             = true,
    },
    [GGML_TYPE_FITQ] = {
        .type_name                = "fitq",
        .blck_size                = 16,
        .type_size                = 16,   // nominal: the data size is ne[3]*256, see ggml_nbytes()
        .is_quantized             = true,
    },
    [GGML_TYPE_FITQ_ROWS] = {
        .type_name                = "fitq_rows",
        .blck_size                = 16,
        .type_size                = 16,   // nominal: the data size is ne[3]*256, see ggml_nbytes()
        .is_quantized             = true,
    },
    [GGML_TYPE_PRQ3_G16] = {
        .type_name                = "prq3_g16",
        .blck_size                = 128,
        .type_size                = 56,
        .is_quantized             = true,
    },
    [GGML_TYPE_AIF35_V3_128] = {
        .type_name                = "aif35_v3_128",
        .blck_size                = 128,
        .type_size                = 58,   // 16 x 128 slab = 928 B (3.6250 bpw)
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row slabs; use ggml_aif35_v3_dequantize_slab
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT4_U] = {
        .type_name                = "ait4_u",
        .blck_size                = 128,
        .type_size                = 66,
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row units, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AI8H] = {
        .type_name                = "ai8h",
        .blck_size                = 128,
        .type_size                = 132,  // 2112 B per 16x128 unit (64 B ds[16] + 2048 B int8 q) -> 132 B/row-block (8.250 bpw)
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row units, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_S4G64] = {
        .type_name                = "s4g64",
        .blck_size                = 64,
        .type_size                = 34,   // 544 B per 16x64 unit (32 B d[16] + 512 B int4 q) -> 34 B/row-block (4.250 bpw)
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row units, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AI65NL] = {
        .type_name                = "ai65nl",
        .blck_size                = 128,
        .type_size                = 106, // per row and 128 K (1696 B per 16-row slab, 6.625 bpw)
        .is_quantized             = true,
        .to_float                 = NULL, // 16-row units, not row-addressable
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT2] = {
        .type_name                = "ait2",
        .blck_size                = 512,
        .type_size                = 130,  // 64 * 2 + 2 (ggml-ait.h chunk / 32 rows)
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT3] = {
        .type_name                = "ait3",
        .blck_size                = 512,
        .type_size                = 194,  // 64 * 3 + 2 (ggml-ait.h chunk / 32 rows)
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT4] = {
        .type_name                = "ait4",
        .blck_size                = 512,
        .type_size                = 258,  // 64 * 4 + 2 (ggml-ait.h chunk / 32 rows)
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_AIT2P] = {
        .type_name                = "ait2p",
        .blck_size                = 512,
        .type_size                = 130,  // AIT2 bytes, pair-table level map
        .is_quantized             = true,
        .to_float                 = NULL,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_MXFP4] = {
        .type_name                = "mxfp4",
        .blck_size                = QK_MXFP4,
        .type_size                = sizeof(block_mxfp4),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_mxfp4,
        .from_float_ref           = (ggml_from_float_t)quantize_row_mxfp4_ref,
    },
    [GGML_TYPE_NVFP4] = {
        .type_name                = "nvfp4",
        .blck_size                = QK_NVFP4,
        .type_size                = sizeof(block_nvfp4),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_nvfp4,
        .from_float_ref           = (ggml_from_float_t)quantize_row_nvfp4_ref,
    },
    [GGML_TYPE_TURBO3_0] = {
        .type_name                = "turbo3",
        .blck_size                = QK_TURBO3,
        .type_size                = sizeof(block_turbo3_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_turbo3_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_turbo3_0_ref,
    },
    [GGML_TYPE_TURBO4_0] = {
        .type_name                = "turbo4",
        .blck_size                = QK_TURBO4,
        .type_size                = sizeof(block_turbo4_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_turbo4_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_turbo4_0_ref,
    },
    [GGML_TYPE_TQ6_0] = {
        .type_name                = "tq6_0",
        .blck_size                = QK_TQ6,
        .type_size                = sizeof(block_tq6_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_tq6_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_tq6_0_ref,
    },
    [GGML_TYPE_TQ5_0] = {
        .type_name                = "tq5_0",
        .blck_size                = QK_TQ5,
        .type_size                = sizeof(block_tq5_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_tq5_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_tq5_0_ref,
    },
    [GGML_TYPE_TURBO2_0] = {
        .type_name                = "turbo2",
        .blck_size                = QK_TURBO2,
        .type_size                = sizeof(block_turbo2_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_turbo2_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_turbo2_0_ref,
    },
    [GGML_TYPE_TQ3_1S] = {
        .type_name                = "tq3_1s",
        .blck_size                = QK_TQ3_0,
        .type_size                = sizeof(block_tq3_1s),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_tq3_1s,
        .from_float_ref           = (ggml_from_float_t) quantize_row_tq3_1s_ref,
    },
    [GGML_TYPE_TQ4_1S] = {
        .type_name                = "tq4_1s",
        .blck_size                = QK_TQ4_1S,
        .type_size                = sizeof(block_tq4_1s),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_tq4_1s,
        .from_float_ref           = (ggml_from_float_t) quantize_row_tq4_1s_ref,
    },
    [GGML_TYPE_F8_E4M3] = {
        .type_name                = "f8_e4m3",
        .blck_size                = 1,
        .type_size                = sizeof(ggml_fp8_e4m3_t),
        .is_quantized             = false,
        .to_float                 = (ggml_to_float_t) dequantize_row_f8_e4m3,
        .from_float_ref           = (ggml_from_float_t) quantize_row_f8_e4m3_ref,
    },
    [GGML_TYPE_EXL3B_1] = {
        .type_name                = "exl3b_1",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(1),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3B_2] = {
        .type_name                = "exl3b_2",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(2),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3B_3] = {
        .type_name                = "exl3b_3",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(3),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3B_4] = {
        .type_name                = "exl3b_4",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(4),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3B_5] = {
        .type_name                = "exl3b_5",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(5),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3B_6] = {
        .type_name                = "exl3b_6",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(6),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3B_7] = {
        .type_name                = "exl3b_7",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(7),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3B_8] = {
        .type_name                = "exl3b_8",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(8),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3M_1] = {
        .type_name                = "exl3m_1",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(1),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3M_2] = {
        .type_name                = "exl3m_2",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(2),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3M_3] = {
        .type_name                = "exl3m_3",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(3),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3M_4] = {
        .type_name                = "exl3m_4",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(4),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3M_5] = {
        .type_name                = "exl3m_5",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(5),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3M_6] = {
        .type_name                = "exl3m_6",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(6),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3M_7] = {
        .type_name                = "exl3m_7",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(7),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3M_8] = {
        .type_name                = "exl3m_8",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(8),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3T_1] = {
        .type_name                = "exl3t_1",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(1),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3T_2] = {
        .type_name                = "exl3t_2",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(2),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3T_3] = {
        .type_name                = "exl3t_3",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(3),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3T_4] = {
        .type_name                = "exl3t_4",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(4),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3T_5] = {
        .type_name                = "exl3t_5",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(5),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3T_6] = {
        .type_name                = "exl3t_6",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(6),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3T_7] = {
        .type_name                = "exl3t_7",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(7),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3T_8] = {
        .type_name                = "exl3t_8",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES(8),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3_2_5] = {
        .type_name                = "exl3_2_5",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES_HB(5),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3_3_5] = {
        .type_name                = "exl3_3_5",
        .blck_size                = QK_EXL3,
        .type_size                = GGML_EXL3_TILE_BYTES_HB(7),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3_MIX] = {
        .type_name                = "exl3_mix",
        .blck_size                = 1,
        .type_size                = 1,
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3,
    },
    [GGML_TYPE_EXL3N_2] = {
        .type_name                = "exl3n_2",
        .blck_size                = QK_EXL3N,
        .type_size                = GGML_EXL3N_ROW_BYTES(2),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n_2,
    },
    [GGML_TYPE_EXL3N_3] = {
        .type_name                = "exl3n_3",
        .blck_size                = QK_EXL3N,
        .type_size                = GGML_EXL3N_ROW_BYTES(3),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n_3,
    },
    [GGML_TYPE_EXL3N_4] = {
        .type_name                = "exl3n_4",
        .blck_size                = QK_EXL3N,
        .type_size                = GGML_EXL3N_ROW_BYTES(4),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n_4,
    },
    [GGML_TYPE_EXL3N_5] = {
        .type_name                = "exl3n_5",
        .blck_size                = QK_EXL3N,
        .type_size                = GGML_EXL3N_ROW_BYTES(5),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n_5,
    },
    [GGML_TYPE_EXL3N_6] = {
        .type_name                = "exl3n_6",
        .blck_size                = QK_EXL3N,
        .type_size                = GGML_EXL3N_ROW_BYTES(6),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n_6,
    },
    [GGML_TYPE_EXL3N_7] = {
        .type_name                = "exl3n_7",
        .blck_size                = QK_EXL3N,
        .type_size                = GGML_EXL3N_ROW_BYTES(7),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n_7,
    },
    [GGML_TYPE_EXL3N_8] = {
        .type_name                = "exl3n_8",
        .blck_size                = QK_EXL3N,
        .type_size                = GGML_EXL3N_ROW_BYTES(8),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n_8,
    },
    [GGML_TYPE_EXL3N128_2] = {
        .type_name                = "exl3n128_2",
        .blck_size                = QK_EXL3N128,
        .type_size                = GGML_EXL3N128_ROW_BYTES(2),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n128_2,
    },
    [GGML_TYPE_EXL3N128_3] = {
        .type_name                = "exl3n128_3",
        .blck_size                = QK_EXL3N128,
        .type_size                = GGML_EXL3N128_ROW_BYTES(3),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n128_3,
    },
    [GGML_TYPE_EXL3N128_4] = {
        .type_name                = "exl3n128_4",
        .blck_size                = QK_EXL3N128,
        .type_size                = GGML_EXL3N128_ROW_BYTES(4),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n128_4,
    },
    [GGML_TYPE_EXL3N128_5] = {
        .type_name                = "exl3n128_5",
        .blck_size                = QK_EXL3N128,
        .type_size                = GGML_EXL3N128_ROW_BYTES(5),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n128_5,
    },
    [GGML_TYPE_EXL3N128_6] = {
        .type_name                = "exl3n128_6",
        .blck_size                = QK_EXL3N128,
        .type_size                = GGML_EXL3N128_ROW_BYTES(6),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n128_6,
    },
    [GGML_TYPE_EXL3N128_7] = {
        .type_name                = "exl3n128_7",
        .blck_size                = QK_EXL3N128,
        .type_size                = GGML_EXL3N128_ROW_BYTES(7),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n128_7,
    },
    [GGML_TYPE_EXL3N128_8] = {
        .type_name                = "exl3n128_8",
        .blck_size                = QK_EXL3N128,
        .type_size                = GGML_EXL3N128_ROW_BYTES(8),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_exl3n128_8,
    },
    [GGML_TYPE_F8_E8M0] = {
        .type_name                = "f8_e8m0",
        .blck_size                = 1,
        .type_size                = sizeof(uint8_t),
        .is_quantized             = false,
        .to_float                 = (ggml_to_float_t) dequantize_row_f8_e8m0,
    },
    [GGML_TYPE_Q2_K] = {
        .type_name                = "q2_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q2_K),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
    },
    [GGML_TYPE_Q3_K] = {
        .type_name                = "q3_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q3_K),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q3_K,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q3_K_ref,
    },
    [GGML_TYPE_Q4_K] = {
        .type_name                = "q4_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q4_K),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q4_K,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q4_K_ref,
    },
    [GGML_TYPE_Q5_K] = {
        .type_name                = "q5_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q5_K),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q5_K,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q5_K_ref,
    },
    [GGML_TYPE_Q6_K] = {
        .type_name                = "q6_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q6_K),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q6_K,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q6_K_ref,
    },
    [GGML_TYPE_IQ2_XXS] = {
        .type_name                = "iq2_xxs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq2_xxs),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq2_xxs,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_IQ2_XS] = {
        .type_name                = "iq2_xs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq2_xs),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq2_xs,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_IQ3_XXS] = {
        .type_name                = "iq3_xxs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq3_xxs),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq3_xxs,
        .from_float_ref           = (ggml_from_float_t)quantize_row_iq3_xxs_ref,
    },
    [GGML_TYPE_IQ3_S] = {
        .type_name                = "iq3_s",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq3_s),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq3_s,
        .from_float_ref           = (ggml_from_float_t)quantize_row_iq3_s_ref,
    },
    [GGML_TYPE_IQ2_S] = {
        .type_name                = "iq2_s",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq2_s),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq2_s,
        .from_float_ref           = (ggml_from_float_t)quantize_row_iq2_s_ref,
    },
    [GGML_TYPE_IQ1_S] = {
        .type_name                = "iq1_s",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq1_s),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq1_s,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_IQ1_M] = {
        .type_name                = "iq1_m",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq1_m),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq1_m,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_IQ4_NL] = {
        .type_name                = "iq4_nl",
        .blck_size                = QK4_NL,
        .type_size                = sizeof(block_iq4_nl),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq4_nl,
        .from_float_ref           = (ggml_from_float_t)quantize_row_iq4_nl_ref,
    },
    [GGML_TYPE_IQ4_XS] = {
        .type_name                = "iq4_xs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq4_xs),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq4_xs,
        .from_float_ref           = (ggml_from_float_t)quantize_row_iq4_xs_ref,
    },
    [GGML_TYPE_Q8_K] = {
        .type_name                = "q8_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q8_K),
        .is_quantized             = true,
    },
    [GGML_TYPE_BF16] = {
        .type_name                = "bf16",
        .blck_size                = 1,
        .type_size                = sizeof(ggml_bf16_t),
        .is_quantized             = false,
        .to_float                 = (ggml_to_float_t) ggml_bf16_to_fp32_row,
        .from_float_ref           = (ggml_from_float_t) ggml_fp32_to_bf16_row_ref,
    },
    [31] = { // GGML_TYPE_Q4_0_4_4
        .type_name                = "TYPE_Q4_0_4_4 REMOVED, use Q4_0 with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [32] = { // GGML_TYPE_Q4_0_4_8
        .type_name                = "TYPE_Q4_0_4_8 REMOVED, use Q4_0 with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [33] = { // GGML_TYPE_Q4_0_8_8
        .type_name                = "TYPE_Q4_0_8_8 REMOVED, use Q4_0 with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [GGML_TYPE_TQ1_0] = {
        .type_name                = "tq1_0",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_tq1_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_tq1_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_tq1_0_ref,
    },
    [GGML_TYPE_TQ2_0] = {
        .type_name                = "tq2_0",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_tq2_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_tq2_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_tq2_0_ref,
    },
    [36] = { // GGML_TYPE_IQ4_NL_4_4
        .type_name                = "TYPE_IQ4_NL_4_4 REMOVED, use IQ4_NL with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [37] = { // GGML_TYPE_IQ4_NL_4_8
        .type_name                = "TYPE_IQ4_NL_4_8 REMOVED, use IQ4_NL with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [38] = { // GGML_TYPE_IQ4_NL_8_8
        .type_name                = "TYPE_IQ4_NL_8_8 REMOVED, use IQ4_NL with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
};

const struct ggml_type_traits * ggml_get_type_traits(enum ggml_type type) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    return &type_traits[type];
}

//
// ggml object
//

struct ggml_object {
    size_t offs;
    size_t size;

    struct ggml_object * next;

    enum ggml_object_type type;

    char padding[4];
};

static const size_t GGML_OBJECT_SIZE = sizeof(struct ggml_object);

//
// ggml context
//

struct ggml_context {
    size_t mem_size;
    void * mem_buffer;
    bool   mem_buffer_owned;
    bool   no_alloc;

    int    n_objects;

    struct ggml_object * objects_begin;
    struct ggml_object * objects_end;
};

//
// data types
//

static const char * GGML_OP_NAME[GGML_OP_COUNT] = {
    "NONE",

    "DUP",
    "ADD",
    "ADD_ID",
    "ACC",
    "SUB",
    "MUL",
    "DIV",
    "SQR",
    "SQRT",
    "LOG",
    "SIN",
    "COS",
    "SUM",
    "SUM_ROWS",
    "CUMSUM",
    "MEAN",
    "ARGMAX",
    "COUNT_EQUAL",
    "REPEAT",
    "REPEAT_BACK",
    "CONCAT",
    "SILU_BACK",
    "NORM",
    "RMS_NORM",
    "RMS_NORM_BACK",
    "GROUP_NORM",
    "L2_NORM",

    "MUL_MAT",
    "MUL_MAT_ID",
    "OUT_PROD",

    "SCALE",
    "SET",
    "CPY",
    "CONT",
    "RESHAPE",
    "VIEW",
    "PERMUTE",
    "TRANSPOSE",
    "GET_ROWS",
    "GET_ROWS_BACK",
    "SET_ROWS",
    "DIAG",
    "SOFT_MAX",
    "SOFT_MAX_BACK",
    "ROPE",
    "ROPE_BACK",
    "CLAMP",
    "CONV_TRANSPOSE_1D",
    "IM2COL",
    "IM2COL_BACK",
    "IM2COL_3D",
    "COL2IM_1D",
    "CONV_2D",
    "CONV_3D",
    "CONV_2D_DW",
    "CONV_TRANSPOSE_2D",
    "POOL_1D",
    "POOL_2D",
    "POOL_2D_BACK",
    "UPSCALE",
    "PAD",
    "PAD_REFLECT_1D",
    "ROLL",
    "ARANGE",
    "TIMESTEP_EMBEDDING",
    "ARGSORT",
    "TOP_K",
    "LEAKY_RELU",
    "TRI",
    "FILL",

    "FLASH_ATTN_EXT",
    "FLASH_ATTN_BACK",
    "SSM_CONV",
    "SSM_SCAN",
    "WIN_PART",
    "WIN_UNPART",
    "GET_REL_POS",
    "ADD_REL_POS",
    "RWKV_WKV6",
    "GATED_LINEAR_ATTN",
    "RWKV_WKV7",
    "SOLVE_TRI",
    "GATED_DELTA_NET",
    "TURBO_WHT",
    "LIGHTNING_INDEXER",
    "SJKVARN_SEAL",
    "DSV4_HC_COMB",
    "DSV4_HC_PRE",
    "DSV4_HC_POST",
    "DSV4_HC_DOWN",
    "DSV4_HC_UP",
    "TOP_K_MASK",
    "LSA_BLOCK_SELECT",
    "LSA_COMP_MERGE",
    "LSA_UNIT_LSE",
    "LSA_PREFETCH",
    "LSA_R2_MASS",
    "DEPTH_MIX",
    "LOOP_GATE",
    "QSA_POOL_UPDATE",
    "TOP_K_ROWS_PACKED",
    "QWEN4_ATTN_GATE_MUL",
    "QWEN4_MTP_COMB",
    "DFLASH2_CONV",

    "UNARY",

    "MAP_CUSTOM1",
    "MAP_CUSTOM2",
    "MAP_CUSTOM3",

    "CUSTOM",

    "CROSS_ENTROPY_LOSS",
    "CROSS_ENTROPY_LOSS_BACK",
    "OPT_STEP_ADAMW",
    "OPT_STEP_SGD",

    "GLU",

    "MOE_OG_SLOTS",
    "SLEEP",

    "SIGMOID_BACK",

    "GDP_NET",

    "SPARSE_MQA",

    "M5_RES",

    "M5_MOE",

    "GUMBEL_SAMPLE",

    "MUL_MAT_HILO",

    "MUL_MAT_HILO_ID",
};

static_assert(GGML_OP_COUNT == 125, "GGML_OP_COUNT != 125");

static const char * GGML_OP_SYMBOL[GGML_OP_COUNT] = {
    "none",

    "x",
    "x+y",
    "x[i]+y",
    "view(x,nb,offset)+=y->x",
    "x-y",
    "x*y",
    "x/y",
    "x^2",
    "√x",
    "log(x)",
    "sin(x)",
    "cos(x)",
    "Σx",
    "Σx_k",
    "cumsum(x)",
    "Σx/n",
    "argmax(x)",
    "count_equal(x)",
    "repeat(x)",
    "repeat_back(x)",
    "concat(x, y)",
    "silu_back(x)",
    "norm(x)",
    "rms_norm(x)",
    "rms_norm_back(x)",
    "group_norm(x)",
    "l2_norm(x)",

    "X*Y",
    "X[i]*Y",
    "X*Y",

    "x*v",
    "y-\\>view(x)",
    "x-\\>y",
    "cont(x)",
    "reshape(x)",
    "view(x)",
    "permute(x)",
    "transpose(x)",
    "get_rows(x)",
    "get_rows_back(x)",
    "set_rows(x)",
    "diag(x)",
    "soft_max(x)",
    "soft_max_back(x)",
    "rope(x)",
    "rope_back(x)",
    "clamp(x)",
    "conv_transpose_1d(x)",
    "im2col(x)",
    "im2col_back(x)",
    "im2col_3d(x)",
    "col2im_1d(x)",
    "conv_2d(x)",
    "conv_3d(x)",
    "conv_2d_dw(x)",
    "conv_transpose_2d(x)",
    "pool_1d(x)",
    "pool_2d(x)",
    "pool_2d_back(x)",
    "upscale(x)",
    "pad(x)",
    "pad_reflect_1d(x)",
    "roll(x)",
    "arange(start, stop, step)",
    "timestep_embedding(timesteps, dim, max_period)",
    "argsort(x)",
    "top_k(x)",
    "leaky_relu(x)",
    "tri(x)",
    "fill(x, c)",

    "flash_attn_ext(x)",
    "flash_attn_back(x)",
    "ssm_conv(x)",
    "ssm_scan(x)",
    "win_part(x)",
    "win_unpart(x)",
    "get_rel_pos(x)",
    "add_rel_pos(x)",
    "rwkv_wkv6(k, v, r, tf, td, s)",
    "gated_linear_attn(k, v, q, gate, s)",
    "rwkv_wkv7(r, w, k, v, a, b, s)",
    "A X = B, A triangular, solve X",
    "gated_delta_net(q, k, v, g, beta, s)",
    "turbo_wht(a)",
    "lightning_indexer(q, k, weights, mask)",
    "sj_kvarn_seal(k,v)",
    "dsv4_hc_comb(mixes, scale, base)",
    "dsv4_hc_pre(x, weights)",
    "dsv4_hc_post(x, residual, post, comb)",
    "dsv4_hc_down(x, w_norm, w_down, w_inject)",
    "dsv4_hc_up(x, w_norm, down, w_up)",
    "top_k_mask(mask, top_k, score, blocks, extra)",
    "lsa_block_select(s, cell_pos, q_pos)",
    "lsa_comp_merge(o, lse, q, kmean, vmean, nd)",
    "lsa_unit_lse(k, q, mask)",
    "lsa_prefetch(desc, body, units)",
    "lsa_r2_mass(k, q, msk)",
    "depth_mix(stack, cur, query)",
    "loop_gate(x, m, down, gain, forget)",
    "qsa_pool_update(pooled, raw, norm_w, idxs, dst_rows, pos)",
    "top_k_rows_packed(top_k, score, blocks, extra)",
    "qwen4_attn_gate_mul(cur, q_full)",
    "qwen4_mtp_comb(token, hidden)",
    "dflash2_conv(hidden, dynamic, base)",

    "unary(x)",

    "map_custom(x)",
    "map_custom(x,y)",
    "map_custom(x,y,z)",

    "custom(x)",

    "cross_entropy_loss(x,y)",
    "cross_entropy_loss_back(x,y)",
    "adamw(x)",
    "sgd(x)",

    "glu(x)",

    "moe_og_slots(ids, map, ctrl)",
    "sleep(x)",

    "sigmoid_back(x)",

    "gdp_net(q, k, v, beta, decay, state)",

    "sparse_mqa(q, k, v, indices, desc, body)",

    "m5_res(streams, update, mix, wscale, rd0, gamma0)",

    "m5_moe(x, ids, up, down)",

    "gumbel_sample(logits, keys)",

    "mul_mat_hilo(hi, lo, x, perm)",

    "mul_mat_hilo_id(hi, lo, x, ids, perm)",
};

static_assert(GGML_OP_COUNT == 125, "GGML_OP_COUNT != 125");

static_assert(GGML_OP_POOL_COUNT == 2, "GGML_OP_POOL_COUNT != 2");

static const char * GGML_UNARY_OP_NAME[GGML_UNARY_OP_COUNT] = {
    "ABS",
    "SGN",
    "NEG",
    "STEP",
    "TANH",
    "ELU",
    "RELU",
    "SIGMOID",
    "GELU",
    "GELU_QUICK",
    "SILU",
    "HARDSWISH",
    "HARDSIGMOID",
    "EXP",
    "EXPM1",
    "SOFTPLUS",
    "GELU_ERF",
    "XIELU",
    "FLOOR",
    "CEIL",
    "ROUND",
    "TRUNC",
};

static_assert(GGML_UNARY_OP_COUNT == 22, "GGML_UNARY_OP_COUNT != 22");

static const char * GGML_GLU_OP_NAME[GGML_GLU_OP_COUNT] = {
    "REGLU",
    "GEGLU",
    "SWIGLU",
    "SWIGLU_OAI",
    "GEGLU_ERF",
    "GEGLU_QUICK",
    "SWIGLU_CLAMP",
};

static_assert(GGML_GLU_OP_COUNT == 7, "GGML_GLU_OP_COUNT != 7");

static_assert(sizeof(struct ggml_object)%GGML_MEM_ALIGN == 0, "ggml_object size must be a multiple of GGML_MEM_ALIGN");
static_assert(sizeof(struct ggml_tensor)%GGML_MEM_ALIGN == 0, "ggml_tensor size must be a multiple of GGML_MEM_ALIGN");


////////////////////////////////////////////////////////////////////////////////

void ggml_print_object(const struct ggml_object * obj) {
    GGML_LOG_INFO(" - ggml_object: type = %d, offset = %zu, size = %zu, next = %p\n",
            obj->type, obj->offs, obj->size, (const void *) obj->next);
}

void ggml_print_objects(const struct ggml_context * ctx) {
    struct ggml_object * obj = ctx->objects_begin;

    GGML_LOG_INFO("%s: objects in context %p:\n", __func__, (const void *) ctx);

    while (obj != NULL) {
        ggml_print_object(obj);
        obj = obj->next;
    }

    GGML_LOG_INFO("%s: --- end ---\n", __func__);
}

int64_t ggml_nelements(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return tensor->ne[0]*tensor->ne[1]*tensor->ne[2]*tensor->ne[3];
}

int64_t ggml_nrows(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return tensor->ne[1]*tensor->ne[2]*tensor->ne[3];
}

size_t ggml_nbytes(const struct ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) {
            return 0;
        }
    }

    if (ggml_type_is_fitq(tensor->type)) {
        return (size_t) tensor->ne[3]*256;
    }

    size_t nbytes;
    const size_t blck_size = ggml_blck_size(tensor->type);
    if (blck_size == 1) {
        nbytes = ggml_type_size(tensor->type);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            nbytes += (tensor->ne[i] - 1)*tensor->nb[i];
        }
    }
    else {
        nbytes = ggml_is_aitvl(tensor->type)
            ? ggml_aitvl_row_size(tensor->type, tensor->ne[0])
            : tensor->ne[0]*tensor->nb[0]/blck_size;
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            nbytes += (tensor->ne[i] - 1)*tensor->nb[i];
        }
    }

    return nbytes;
}

size_t ggml_nbytes_pad(const struct ggml_tensor * tensor) {
    return GGML_PAD(ggml_nbytes(tensor), GGML_MEM_ALIGN);
}

int64_t ggml_blck_size(enum ggml_type type) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    return type_traits[type].blck_size;
}

size_t ggml_type_size(enum ggml_type type) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    return type_traits[type].type_size;
}

size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    assert(ne % ggml_blck_size(type) == 0);
    if (ggml_is_aitvl(type)) {
        return ggml_aitvl_row_size(type, ne);
    }
    return ggml_type_size(type)*ne/ggml_blck_size(type);
}

const char * ggml_type_name(enum ggml_type type) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    return type_traits[type].type_name;
}

bool ggml_is_quantized(enum ggml_type type) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    return type_traits[type].is_quantized;
}

int ggml_exl3_bits(enum ggml_type type) {
    return (type >= GGML_TYPE_EXL3_2 && type <= GGML_TYPE_EXL3_8) ? 2 + (int) (type - GGML_TYPE_EXL3_2) : 0;
}

// ---- AI+ unit types (ggml-ai4.h): rate, layout and the per-type decoder constant / encoder scale seed ----
int ggml_ai4_rate(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_AIT2_U:
        case GGML_TYPE_AIT2_U2:
        case GGML_TYPE_AIT2_U2_512:
        case GGML_TYPE_AIT2P_U: return 2;
        case GGML_TYPE_AIT3_U:
        case GGML_TYPE_AIT3_U2_512:
        case GGML_TYPE_AIT3_U2: return 3;
        case GGML_TYPE_AIT4_U:
        case GGML_TYPE_AIT4_U2_512:
        case GGML_TYPE_AIT4_U2: return 4;
        case GGML_TYPE_AIT5_U:  return 5;
        default:                return 0;
    }
}

int ggml_ai4v2_rate(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_AIT2_U2_512:
        case GGML_TYPE_AIT2_U2: return 2;
        case GGML_TYPE_AIT3_U2_512:
        case GGML_TYPE_AIT3_U2: return 3;
        case GGML_TYPE_AIT4_U2_512:
        case GGML_TYPE_AIT4_U2: return 4;
        default:                return 0;
    }
}

int ggml_ai4v2_chunks(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_AIT2_U2:
        case GGML_TYPE_AIT3_U2:
        case GGML_TYPE_AIT4_U2:     return 5;   // one row scale per 640 K
        case GGML_TYPE_AIT2_U2_512:
        case GGML_TYPE_AIT3_U2_512:
        case GGML_TYPE_AIT4_U2_512: return 4;   // one row scale per 512 K
        default:                    return 0;
    }
}

uint32_t ggml_ai4v2_trellis_mul(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_AIT2_U2_512:
        case GGML_TYPE_AIT2_U2: return 0xC3CCD12Du;
        case GGML_TYPE_AIT3_U2_512:
        case GGML_TYPE_AIT3_U2: return 0x87D8D12Du;
        case GGML_TYPE_AIT4_U2_512:
        case GGML_TYPE_AIT4_U2: return 0xAA73876Bu;
        default:                return 0u;
    }
}

int ggml_ait_rate(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_AIT2:    return 2;
        case GGML_TYPE_AIT3:    return 3;
        case GGML_TYPE_AIT4:    return 4;
        case GGML_TYPE_AIT2P:   return 2;
        default:                return 0;
    }
}

int ggml_ait_code(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_AIT2:
        case GGML_TYPE_AIT3:
        case GGML_TYPE_AIT4:    return 0;
        case GGML_TYPE_AIT2P:   return 1;
        default:                return -1;
    }
}

bool ggml_ai4_is_unit(enum ggml_type type) {
    return ggml_ai4_rate(type) != 0;
}

// 1 = unit-128 (the only AI+ unit byte layout), -1 = not an AI+ unit type
int ggml_ai4_layout(enum ggml_type type) {
    return ggml_ai4_rate(type) == 0 ? -1 : 1;
}

int ggml_ai4_code(enum ggml_type type) {
    if (ggml_ai4_rate(type) == 0) {
        return -1;
    }
    return type == GGML_TYPE_AIT2P_U ? 1 : 0;
}

// The level of a 16-bit state is ((bytesum(state * C) + 2) >> 2) - 128, so C is part of the type. AIT2P_U has no C (0):
// its levels come from the AIT2P pair table, and the shared decoders treat C == 0 as that code.
uint32_t ggml_ai4_trellis_mul(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_AIT2_U:
        case GGML_TYPE_AIT2_U2_512:
        case GGML_TYPE_AIT2_U2: return 0xC3CCD12Du;
        case GGML_TYPE_AIT3_U:
        case GGML_TYPE_AIT3_U2_512:
        case GGML_TYPE_AIT3_U2: return 0x87D8D12Du;
        case GGML_TYPE_AIT4_U:
        case GGML_TYPE_AIT4_U2:
        case GGML_TYPE_AIT4_U2_512:
        case GGML_TYPE_AIT5_U:  return 0xAA73876Bu;
        default:                return 0u;
    }
}

// Encoder scale seed = group rms / level rms * this (per-rate probe value; the encoder, not the decoder, uses it).
float ggml_ai4_scale_mul(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_AIT2_U:
        case GGML_TYPE_AIT2_U2:
        case GGML_TYPE_AIT2_U2_512:
        case GGML_TYPE_AIT2P_U: return 1.00f;
        case GGML_TYPE_AIT3_U:
        case GGML_TYPE_AIT3_U2_512:
        case GGML_TYPE_AIT3_U2: return 1.05f;
        case GGML_TYPE_AIT4_U:
        case GGML_TYPE_AIT4_U2:
        case GGML_TYPE_AIT4_U2_512:
        case GGML_TYPE_AIT5_U:  return 1.09f;
        default:                return 0.0f;
    }
}

bool ggml_needs_scale(enum ggml_type type) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    switch (type) {
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

const char * ggml_op_name(enum ggml_op op) {
    return GGML_OP_NAME[op];
}

const char * ggml_op_symbol(enum ggml_op op) {
    return GGML_OP_SYMBOL[op];
}

const char * ggml_unary_op_name(enum ggml_unary_op op) {
    return GGML_UNARY_OP_NAME[op];
}

const char * ggml_glu_op_name(enum ggml_glu_op op) {
    return GGML_GLU_OP_NAME[op];
}

const char * ggml_op_desc(const struct ggml_tensor * t) {
    if (t->op == GGML_OP_UNARY) {
        enum ggml_unary_op uop = ggml_get_unary_op(t);
        return ggml_unary_op_name(uop);
    }
    if (t->op == GGML_OP_GLU) {
        enum ggml_glu_op gop = ggml_get_glu_op(t);
        return ggml_glu_op_name(gop);
    }
    const char * id = ggml_internal_op_id(t);
    if (id != NULL) {
        return id;
    }
    return ggml_op_name(t->op);
}

size_t ggml_element_size(const struct ggml_tensor * tensor) {
    return ggml_type_size(tensor->type);
}

bool ggml_is_scalar(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return tensor->ne[0] == 1 && tensor->ne[1] == 1 && tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

bool ggml_is_vector(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return tensor->ne[1] == 1 && tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

bool ggml_is_matrix(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

bool ggml_is_3d(const struct ggml_tensor * tensor) {
    return tensor->ne[3] == 1;
}

int ggml_n_dims(const struct ggml_tensor * tensor) {
    for (int i = GGML_MAX_DIMS - 1; i >= 1; --i) {
        if (tensor->ne[i] > 1) {
            return i + 1;
        }
    }
    return 1;
}

enum ggml_type ggml_ftype_to_ggml_type(enum ggml_ftype ftype) {
    enum ggml_type wtype = GGML_TYPE_COUNT;

    switch (ftype) {
        case GGML_FTYPE_ALL_F32:              wtype = GGML_TYPE_F32;   break;
        case GGML_FTYPE_MOSTLY_F16:           wtype = GGML_TYPE_F16;   break;
        case GGML_FTYPE_MOSTLY_BF16:          wtype = GGML_TYPE_BF16;  break;
        case GGML_FTYPE_MOSTLY_Q4_0:          wtype = GGML_TYPE_Q4_0;  break;
        case GGML_FTYPE_MOSTLY_Q4_1:          wtype = GGML_TYPE_Q4_1;  break;
        case GGML_FTYPE_MOSTLY_Q1_0:          wtype = GGML_TYPE_Q1_0;  break;
        case GGML_FTYPE_MOSTLY_Q2_0:          wtype = GGML_TYPE_Q2_0;  break;
        case GGML_FTYPE_MOSTLY_PQ2_0:     wtype = GGML_TYPE_PQ2_0; break;
        case GGML_FTYPE_MOSTLY_PTQ1_0:    wtype = GGML_TYPE_PTQ1_0; break;
        case GGML_FTYPE_MOSTLY_Q5_0:          wtype = GGML_TYPE_Q5_0;  break;
        case GGML_FTYPE_MOSTLY_Q5_1:          wtype = GGML_TYPE_Q5_1;  break;
        case GGML_FTYPE_MOSTLY_Q8_0:          wtype = GGML_TYPE_Q8_0;  break;
        case GGML_FTYPE_MOSTLY_Q8_CR:         wtype = GGML_TYPE_Q8_CR; break;
        case GGML_FTYPE_MOSTLY_Q5_CR:         wtype = GGML_TYPE_Q5_CR; break;
        case GGML_FTYPE_MOSTLY_Q6_CR:         wtype = GGML_TYPE_Q6_CR; break;
        case GGML_FTYPE_MOSTLY_MXFP4:         wtype = GGML_TYPE_MXFP4; break;
        case GGML_FTYPE_MOSTLY_NVFP4:         wtype = GGML_TYPE_NVFP4; break;
        case GGML_FTYPE_MOSTLY_F8_E4M3:       wtype = GGML_TYPE_F8_E4M3; break;
        case GGML_FTYPE_MOSTLY_AI8H:          wtype = GGML_TYPE_AI8H;    break;
        case GGML_FTYPE_MOSTLY_S4G64:         wtype = GGML_TYPE_S4G64;   break;
        case GGML_FTYPE_MOSTLY_AIF25_V3:      wtype = GGML_TYPE_AIF25_V3; break;
        case GGML_FTYPE_MOSTLY_AIF35_V3:      wtype = GGML_TYPE_AIF35_V3; break;
        case GGML_FTYPE_MOSTLY_Q2_K:          wtype = GGML_TYPE_Q2_K;  break;
        case GGML_FTYPE_MOSTLY_Q3_K:          wtype = GGML_TYPE_Q3_K;  break;
        case GGML_FTYPE_MOSTLY_Q4_K:          wtype = GGML_TYPE_Q4_K;  break;
        case GGML_FTYPE_MOSTLY_Q5_K:          wtype = GGML_TYPE_Q5_K;  break;
        case GGML_FTYPE_MOSTLY_Q6_K:          wtype = GGML_TYPE_Q6_K;  break;
        case GGML_FTYPE_MOSTLY_IQ2_XXS:       wtype = GGML_TYPE_IQ2_XXS;  break;
        case GGML_FTYPE_MOSTLY_IQ2_XS:        wtype = GGML_TYPE_IQ2_XS;   break;
        case GGML_FTYPE_MOSTLY_IQ3_XXS:       wtype = GGML_TYPE_IQ3_XXS;  break;
        case GGML_FTYPE_MOSTLY_IQ1_S:         wtype = GGML_TYPE_IQ1_S;    break;
        case GGML_FTYPE_MOSTLY_IQ1_M:         wtype = GGML_TYPE_IQ1_M;    break;
        case GGML_FTYPE_MOSTLY_IQ4_NL:        wtype = GGML_TYPE_IQ4_NL;   break;
        case GGML_FTYPE_MOSTLY_IQ4_XS:        wtype = GGML_TYPE_IQ4_XS;   break;
        case GGML_FTYPE_MOSTLY_IQ3_S:         wtype = GGML_TYPE_IQ3_S;    break;
        case GGML_FTYPE_MOSTLY_IQ2_S:         wtype = GGML_TYPE_IQ2_S;    break;
        case GGML_FTYPE_UNKNOWN:              wtype = GGML_TYPE_COUNT; break;
        case GGML_FTYPE_MOSTLY_Q4_1_SOME_F16: wtype = GGML_TYPE_COUNT; break;
    }

    GGML_ASSERT(wtype != GGML_TYPE_COUNT);

    return wtype;
}

size_t ggml_tensor_overhead(void) {
    return GGML_OBJECT_SIZE + GGML_TENSOR_SIZE;
}

bool ggml_is_transposed(const struct ggml_tensor * tensor) {
    return tensor->nb[0] > tensor->nb[1];
}

static bool ggml_is_contiguous_m_n(const struct ggml_tensor * tensor, int m, int n) {
    size_t next_nb = ggml_type_size(tensor->type);
    if (tensor->ne[0] != ggml_blck_size(tensor->type) && tensor->nb[0] != next_nb) {
        return false;
    }
    next_nb = ggml_is_aitvl(tensor->type)
        ? ggml_aitvl_row_size(tensor->type, tensor->ne[0])
        : next_nb * (tensor->ne[0]/ggml_blck_size(tensor->type));
    for (int i = 1; i < n; i++) {
        if (i > m) {
            if (tensor->ne[i] != 1 && tensor->nb[i] != next_nb) {
                return false;
            }
            next_nb *= tensor->ne[i];
        } else {
            // this dimension does not need to be contiguous
            next_nb = tensor->ne[i]*tensor->nb[i];
        }
    }
    return true;
}

bool ggml_is_contiguous(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_0(tensor);
}

bool ggml_is_contiguous_0(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_m_n(tensor, 0, GGML_MAX_DIMS);
}

bool ggml_is_contiguous_1(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_m_n(tensor, 1, GGML_MAX_DIMS);
}

bool ggml_is_contiguous_2(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_m_n(tensor, 2, GGML_MAX_DIMS);
}

bool ggml_is_contiguous_to_1(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_m_n(tensor, 0, 1);
}

bool ggml_is_contiguous_to_2(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_m_n(tensor, 0, 2);
}

bool ggml_is_contiguous_to_3(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_m_n(tensor, 0, 3);
}

bool ggml_is_contiguously_allocated(const struct ggml_tensor * tensor) {
    if (ggml_is_aitvl(tensor->type)) {
        return tensor->ne[0] == 0 ? (ggml_nbytes(tensor) == 0)
            : (ggml_nbytes(tensor) == (size_t) (ggml_nelements(tensor) / tensor->ne[0]) * ggml_aitvl_row_size(tensor->type, tensor->ne[0]));
    }
    return ggml_nbytes(tensor) == ggml_nelements(tensor) * ggml_type_size(tensor->type)/ggml_blck_size(tensor->type);
}

bool ggml_is_permuted(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return tensor->nb[0] > tensor->nb[1] || tensor->nb[1] > tensor->nb[2] || tensor->nb[2] > tensor->nb[3];
}

bool ggml_is_contiguous_channels(const struct ggml_tensor * tensor) {
    return
        tensor->nb[0] > tensor->nb[2] &&
        tensor->nb[1] > tensor->nb[0] &&
        tensor->nb[2] == ggml_type_size(tensor->type);
}

bool ggml_is_contiguous_rows(const struct ggml_tensor * tensor) {
    return
        tensor->ne[0] == ggml_blck_size(tensor->type) ||
        tensor->nb[0] == ggml_type_size(tensor->type);
}

static inline bool ggml_is_padded_1d(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return
        tensor->nb[0] == ggml_type_size(tensor->type) &&
        tensor->nb[2] == tensor->nb[1]*tensor->ne[1] &&
        tensor->nb[3] == tensor->nb[2]*tensor->ne[2];
}

bool ggml_is_empty(const struct ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] == 0) {
            // empty if any dimension has no elements
            return true;
        }
    }
    return false;
}

bool ggml_are_same_shape(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return
        (t0->ne[0] == t1->ne[0]) &&
        (t0->ne[1] == t1->ne[1]) &&
        (t0->ne[2] == t1->ne[2]) &&
        (t0->ne[3] == t1->ne[3]);
}

bool ggml_are_same_stride(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return
        (t0->nb[0] == t1->nb[0]) &&
        (t0->nb[1] == t1->nb[1]) &&
        (t0->nb[2] == t1->nb[2]) &&
        (t0->nb[3] == t1->nb[3]);
}

bool ggml_is_view(const struct ggml_tensor * t) {
    return ggml_impl_is_view(t);
}

// check if t1 can be represented as a repetition of t0
bool ggml_can_repeat(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return ggml_is_empty(t0) ? ggml_is_empty(t1) :
        (t1->ne[0]%t0->ne[0] == 0) &&
        (t1->ne[1]%t0->ne[1] == 0) &&
        (t1->ne[2]%t0->ne[2] == 0) &&
        (t1->ne[3]%t0->ne[3] == 0);
}

static inline bool ggml_can_repeat_rows(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return (t0->ne[0] == t1->ne[0]) && ggml_can_repeat(t0, t1);
}

// assert that pointer is aligned to GGML_MEM_ALIGN
#define GGML_ASSERT_ALIGNED(ptr) \
    GGML_ASSERT(((uintptr_t) (ptr))%GGML_MEM_ALIGN == 0)

////////////////////////////////////////////////////////////////////////////////

struct ggml_context * ggml_init(struct ggml_init_params params) {
    static bool is_first_call = true;

    ggml_critical_section_start();

    if (is_first_call) {
        // initialize time system (required on Windows)
        ggml_time_init();

        is_first_call = false;
    }

    ggml_critical_section_end();

    struct ggml_context * ctx = GGML_MALLOC(sizeof(struct ggml_context));

    // allow to call ggml_init with 0 size
    if (params.mem_size == 0) {
        params.mem_size = GGML_MEM_ALIGN;
    }

    const size_t mem_size = params.mem_buffer ? params.mem_size : GGML_PAD(params.mem_size, GGML_MEM_ALIGN);

    *ctx = (struct ggml_context) {
        /*.mem_size           =*/ mem_size,
        /*.mem_buffer         =*/ params.mem_buffer ? params.mem_buffer : ggml_aligned_malloc(mem_size),
        /*.mem_buffer_owned   =*/ params.mem_buffer ? false : true,
        /*.no_alloc           =*/ params.no_alloc,
        /*.n_objects          =*/ 0,
        /*.objects_begin      =*/ NULL,
        /*.objects_end        =*/ NULL,
    };

    GGML_ASSERT(ctx->mem_buffer != NULL);

    GGML_ASSERT_ALIGNED(ctx->mem_buffer);

    GGML_PRINT_DEBUG("%s: context initialized\n", __func__);

    return ctx;
}

void ggml_reset(struct ggml_context * ctx) {
    if (ctx == NULL) {
        return;
    }

    ctx->n_objects     = 0;
    ctx->objects_begin = NULL;
    ctx->objects_end   = NULL;
}

void ggml_free(struct ggml_context * ctx) {
    if (ctx == NULL) {
        return;
    }

    if (ctx->mem_buffer_owned) {
        ggml_aligned_free(ctx->mem_buffer, ctx->mem_size);
    }

    GGML_FREE(ctx);
}

size_t ggml_used_mem(const struct ggml_context * ctx) {
    return ctx->objects_end == NULL ? 0 : ctx->objects_end->offs + ctx->objects_end->size;
}

bool ggml_get_no_alloc(struct ggml_context * ctx) {
    return ctx->no_alloc;
}

void ggml_set_no_alloc(struct ggml_context * ctx, bool no_alloc) {
    ctx->no_alloc = no_alloc;
}

void * ggml_get_mem_buffer(const struct ggml_context * ctx) {
    return ctx->mem_buffer;
}

size_t ggml_get_mem_size(const struct ggml_context * ctx) {
    return ctx->mem_size;
}

size_t ggml_get_max_tensor_size(const struct ggml_context * ctx) {
    size_t max_size = 0;

    for (struct ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor != NULL; tensor = ggml_get_next_tensor(ctx, tensor)) {
        size_t bytes = ggml_nbytes(tensor);
        max_size = MAX(max_size, bytes);
    }

    return max_size;
}

////////////////////////////////////////////////////////////////////////////////

static struct ggml_object * ggml_new_object(struct ggml_context * ctx, enum ggml_object_type type, size_t size) {
    // always insert objects at the end of the context's memory pool
    struct ggml_object * obj_cur = ctx->objects_end;

    const size_t cur_offs = obj_cur == NULL ? 0 : obj_cur->offs;
    const size_t cur_size = obj_cur == NULL ? 0 : obj_cur->size;
    const size_t cur_end  = cur_offs + cur_size;

    // align to GGML_MEM_ALIGN
    GGML_ASSERT(size <= SIZE_MAX - (GGML_MEM_ALIGN - 1));
    size_t size_needed = GGML_PAD(size, GGML_MEM_ALIGN);

    char * const mem_buffer = ctx->mem_buffer;
    struct ggml_object * const obj_new = (struct ggml_object *)(mem_buffer + cur_end);

    // integer overflow checks
    if (cur_end > SIZE_MAX - size_needed) {
        GGML_LOG_WARN("%s: overflow detected in cur_end (%zu) + size_needed (%zu)\n", __func__, cur_end, size_needed);
        return NULL;
    }
    if (cur_end + size_needed > SIZE_MAX - GGML_OBJECT_SIZE) {
        GGML_LOG_WARN("%s: overflow detected in cur_end (%zu) + size_needed (%zu) + GGML_OBJECT_SIZE (%zu)\n", __func__,
                cur_end, size_needed, (size_t) GGML_OBJECT_SIZE);
        return NULL;
    }

    if (cur_end + size_needed + GGML_OBJECT_SIZE > ctx->mem_size) {
        GGML_LOG_WARN("%s: not enough space in the context's memory pool (needed %zu, available %zu)\n",
                __func__, cur_end + size_needed + GGML_OBJECT_SIZE, ctx->mem_size);
#ifndef NDEBUG
        GGML_ABORT("not enough space in the context's memory pool");
#endif
        return NULL;
    }

    *obj_new = (struct ggml_object) {
        .offs = cur_end + GGML_OBJECT_SIZE,
        .size = size_needed,
        .next = NULL,
        .type = type,
    };

    GGML_ASSERT_ALIGNED(mem_buffer + obj_new->offs);

    if (obj_cur != NULL) {
        obj_cur->next = obj_new;
    } else {
        // this is the first object in this context
        ctx->objects_begin = obj_new;
    }

    ctx->objects_end = obj_new;

    //printf("%s: inserted new object at %zu, size = %zu\n", __func__, cur_end, obj_new->size);

    return obj_new;
}

static struct ggml_tensor * ggml_new_tensor_impl(
        struct ggml_context * ctx,
        enum   ggml_type      type,
        int                   n_dims,
        const int64_t       * ne,
        const size_t        * nb,
        struct ggml_tensor  * view_src,
        size_t                view_offs) {

    GGML_ASSERT(type >= 0 && type < GGML_TYPE_COUNT);
    GGML_ASSERT(n_dims >= 1 && n_dims <= GGML_MAX_DIMS);

    // find the base tensor and absolute offset
    if (view_src != NULL && view_src->view_src != NULL) {
        view_offs += view_src->view_offs;
        view_src   = view_src->view_src;
    }

    // validate number of elements to fit in int64_t
    int64_t current_nelements = ne[0];
    for (int i = 1; i < n_dims; i++) {
        if (ne[i] > 1) {
            GGML_ASSERT(INT64_MAX / ne[i] > current_nelements);
            current_nelements *= ne[i];
        }
    }

    size_t data_size = ggml_row_size(type, ne[0]);
    for (int i = 1; i < n_dims; i++) {
        data_size *= ne[i];
    }

    void * data = view_src != NULL ? view_src->data : NULL;
    if (data != NULL) {
        data = (char *) data + view_offs;
    }

    size_t obj_alloc_size = 0;

    if (view_src == NULL && !ctx->no_alloc) {
        // allocate tensor data in the context's memory pool
        obj_alloc_size = data_size;
    }

    GGML_ASSERT(GGML_TENSOR_SIZE <= SIZE_MAX - obj_alloc_size);

    struct ggml_object * const obj_new = ggml_new_object(ctx, GGML_OBJECT_TYPE_TENSOR, GGML_TENSOR_SIZE + obj_alloc_size);
    GGML_ASSERT(obj_new);

    struct ggml_tensor * const result = (struct ggml_tensor *)((char *)ctx->mem_buffer + obj_new->offs);

    *result = (struct ggml_tensor) {
        /*.type         =*/ type,
        /*.buffer       =*/ NULL,
        /*.ne           =*/ { 1, 1, 1, 1 },
        /*.nb           =*/ { 0, 0, 0, 0 },
        /*.op           =*/ GGML_OP_NONE,
        /*.op_params    =*/ { 0 },
        /*.flags        =*/ 0,
        /*.src          =*/ { NULL },
        /*.view_src     =*/ view_src,
        /*.view_offs    =*/ view_offs,
        /*.data         =*/ obj_alloc_size > 0 ? (void *)(result + 1) : data,
        /*.name         =*/ { 0 },
        /*.extra        =*/ NULL,
        /*.padding      =*/ { 0 },
    };

    // TODO: this should not be needed as long as we don't rely on aligned SIMD loads
    //GGML_ASSERT_ALIGNED(result->data);

    for (int i = 0; i < n_dims; i++) {
        result->ne[i] = ne[i];
    }

    // a view built with strides takes them from the caller, any other tensor is contiguous
    if (nb != NULL) {
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            result->nb[i] = nb[i];
        }
    } else {
        result->nb[0] = ggml_type_size(type);
        result->nb[1] = ggml_is_aitvl(type) ? ggml_aitvl_row_size(type, result->ne[0]) : result->nb[0]*(result->ne[0]/ggml_blck_size(type));
        for (int i = 2; i < GGML_MAX_DIMS; i++) {
            result->nb[i] = result->nb[i - 1]*result->ne[i - 1];
        }
    }

    // a view stays inside its source, over the bytes its strides actually reach
    const size_t view_size = ggml_nbytes(result);
    GGML_ASSERT(view_src == NULL || view_size == 0 || view_size + view_offs <= ggml_nbytes(view_src));

    ctx->n_objects++;

    return result;
}

struct ggml_tensor * ggml_new_tensor(
        struct ggml_context * ctx,
        enum   ggml_type      type,
        int                   n_dims,
        const int64_t       * ne) {
    return ggml_new_tensor_impl(ctx, type, n_dims, ne, NULL, NULL, 0);
}

struct ggml_tensor * ggml_new_tensor_1d(
        struct ggml_context * ctx,
        enum   ggml_type      type,
        int64_t ne0) {
    return ggml_new_tensor(ctx, type, 1, &ne0);
}

struct ggml_tensor * ggml_new_tensor_2d(
        struct ggml_context * ctx,
        enum   ggml_type      type,
        int64_t ne0,
        int64_t ne1) {
    const int64_t ne[2] = { ne0, ne1 };
    return ggml_new_tensor(ctx, type, 2, ne);
}

struct ggml_tensor * ggml_new_tensor_3d(
        struct ggml_context * ctx,
        enum   ggml_type      type,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2) {
    const int64_t ne[3] = { ne0, ne1, ne2 };
    return ggml_new_tensor(ctx, type, 3, ne);
}

struct ggml_tensor * ggml_new_tensor_4d(
        struct ggml_context * ctx,
        enum   ggml_type type,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        int64_t ne3) {
    const int64_t ne[4] = { ne0, ne1, ne2, ne3 };
    return ggml_new_tensor(ctx, type, 4, ne);
}

void * ggml_new_buffer(struct ggml_context * ctx, size_t nbytes) {
    struct ggml_object * obj = ggml_new_object(ctx, GGML_OBJECT_TYPE_WORK_BUFFER, nbytes);

    return (uint8_t *)ctx->mem_buffer + obj->offs;
}

struct ggml_tensor * ggml_dup_tensor(struct ggml_context * ctx, const struct ggml_tensor * src) {
    return ggml_new_tensor(ctx, src->type, GGML_MAX_DIMS, src->ne);
}

void ggml_unravel_index(const struct ggml_tensor * tensor, int64_t i, int64_t * i0, int64_t * i1, int64_t * i2, int64_t * i3) {
    const int64_t ne2 = tensor->ne[2];
    const int64_t ne1 = tensor->ne[1];
    const int64_t ne0 = tensor->ne[0];

    const int64_t i3_ = (i/(ne2*ne1*ne0));
    const int64_t i2_ = (i - i3_*ne2*ne1*ne0)/(ne1*ne0);
    const int64_t i1_ = (i - i3_*ne2*ne1*ne0 - i2_*ne1*ne0)/ne0;
    const int64_t i0_ = (i - i3_*ne2*ne1*ne0 - i2_*ne1*ne0 - i1_*ne0);

    if (i0) {
        * i0 = i0_;
    }
    if (i1) {
        * i1 = i1_;
    }
    if (i2) {
        * i2 = i2_;
    }
    if (i3) {
        * i3 = i3_;
    }
}

void * ggml_get_data(const struct ggml_tensor * tensor) {
    return tensor->data;
}

float * ggml_get_data_f32(const struct ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);
    return (float *)(tensor->data);
}

enum ggml_unary_op ggml_get_unary_op(const struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor->op == GGML_OP_UNARY);
    return (enum ggml_unary_op) ggml_get_op_params_i32(tensor, 0);
}

enum ggml_glu_op ggml_get_glu_op(const struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor->op == GGML_OP_GLU);
    return (enum ggml_glu_op) ggml_get_op_params_i32(tensor, 0);
}

const char * ggml_get_name(const struct ggml_tensor * tensor) {
    return tensor->name;
}

struct ggml_tensor * ggml_set_name(struct ggml_tensor * tensor, const char * name) {
    size_t i;
    for (i = 0; i < sizeof(tensor->name) - 1 && name[i] != '\0'; i++) {
        tensor->name[i] = name[i];
    }
    tensor->name[i] = '\0';
    return tensor;
}

struct ggml_tensor * ggml_format_name(struct ggml_tensor * tensor, const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(tensor->name, sizeof(tensor->name), fmt, args);
    va_end(args);
    return tensor;
}

struct ggml_tensor * ggml_view_tensor(
        struct ggml_context * ctx,
        struct ggml_tensor  * src) {
    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, src->type, GGML_MAX_DIMS, src->ne, src->nb, src, 0);
    ggml_format_name(result, "%s (view)", src->name);

    return result;
}

struct ggml_tensor * ggml_get_first_tensor(const struct ggml_context * ctx) {
    struct ggml_object * obj = ctx->objects_begin;

    char * const mem_buffer = ctx->mem_buffer;

    while (obj != NULL) {
        if (obj->type == GGML_OBJECT_TYPE_TENSOR) {
            return (struct ggml_tensor *)(mem_buffer + obj->offs);
        }

        obj = obj->next;
    }

    return NULL;
}

struct ggml_tensor * ggml_get_next_tensor(const struct ggml_context * ctx, struct ggml_tensor * tensor) {
    struct ggml_object * obj = (struct ggml_object *) ((char *)tensor - GGML_OBJECT_SIZE);
    obj = obj->next;

    char * const mem_buffer = ctx->mem_buffer;

    while (obj != NULL) {
        if (obj->type == GGML_OBJECT_TYPE_TENSOR) {
            return (struct ggml_tensor *)(mem_buffer + obj->offs);
        }

        obj = obj->next;
    }

    return NULL;
}

struct ggml_tensor * ggml_get_tensor(struct ggml_context * ctx, const char * name) {
    struct ggml_object * obj = ctx->objects_begin;

    char * const mem_buffer = ctx->mem_buffer;

    while (obj != NULL) {
        if (obj->type == GGML_OBJECT_TYPE_TENSOR) {
            struct ggml_tensor * cur = (struct ggml_tensor *)(mem_buffer + obj->offs);
            if (strcmp(cur->name, name) == 0) {
                return cur;
            }
        }

        obj = obj->next;
    }

    return NULL;
}

////////////////////////////////////////////////////////////////////////////////

// ggml_dup

static struct ggml_tensor * ggml_dup_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_DUP;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_dup(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_dup_impl(ctx, a, false);
}

struct ggml_tensor * ggml_dup_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_dup_impl(ctx, a, true);
}

// ggml_add

static struct ggml_tensor * ggml_add_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        bool                  inplace) {
    GGML_ASSERT(ggml_can_repeat(b, a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_ADD;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_add(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_add_impl(ctx, a, b, false);
}

struct ggml_tensor * ggml_add_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_add_impl(ctx, a, b, true);
}

// ggml_add_cast

static struct ggml_tensor * ggml_add_cast_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        enum   ggml_type      type) {
    // TODO: support less-strict constraint
    //       GGML_ASSERT(ggml_can_repeat(b, a));
    GGML_ASSERT(ggml_can_repeat_rows(b, a));

    // currently only supported for quantized input and f16
    GGML_ASSERT(ggml_is_quantized(a->type) ||
                a->type == GGML_TYPE_F16 ||
                a->type == GGML_TYPE_BF16);

    struct ggml_tensor * result = ggml_new_tensor(ctx, type, GGML_MAX_DIMS, a->ne);

    result->op     = GGML_OP_ADD;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_add_cast(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        enum   ggml_type      type) {
    return ggml_add_cast_impl(ctx, a, b, type);
}

struct ggml_tensor * ggml_add_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * ids) {

    GGML_ASSERT(a->ne[0] == b->ne[0]);
    GGML_ASSERT(a->ne[1] == ids->ne[0]);
    GGML_ASSERT(a->ne[2] == ids->ne[1]);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_ADD_ID;
    result->src[0] = a;
    result->src[1] = b;
    result->src[2] = ids;

    return result;
}

// ggml_acc

static struct ggml_tensor * ggml_acc_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset,
        bool                  inplace) {
    GGML_ASSERT(ggml_nelements(b) <= ggml_nelements(a));
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(b->type == GGML_TYPE_F32);

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    GGML_ASSERT(offset < (size_t)(1 << 30));
    int32_t params[] = { nb1, nb2, nb3, offset, inplace ? 1 : 0 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_ACC;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_acc(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    return ggml_acc_impl(ctx, a, b, nb1, nb2, nb3, offset, false);
}

struct ggml_tensor * ggml_acc_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    return ggml_acc_impl(ctx, a, b, nb1, nb2, nb3, offset, true);
}

// ggml_sub

static struct ggml_tensor * ggml_sub_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        bool                  inplace) {
    GGML_ASSERT(ggml_can_repeat(b, a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SUB;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_sub(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_sub_impl(ctx, a, b, false);
}

struct ggml_tensor * ggml_sub_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_sub_impl(ctx, a, b, true);
}

// ggml_mul

static struct ggml_tensor * ggml_mul_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        bool                  inplace) {
    GGML_ASSERT(ggml_can_repeat(b, a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_MUL;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_mul(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_mul_impl(ctx, a, b, false);
}

struct ggml_tensor * ggml_mul_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_mul_impl(ctx, a, b, true);
}

// ggml_div

static struct ggml_tensor * ggml_div_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        bool                  inplace) {
    GGML_ASSERT(ggml_can_repeat(b, a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_DIV;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_div(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_div_impl(ctx, a, b, false);
}

struct ggml_tensor * ggml_div_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_div_impl(ctx, a, b, true);
}

// ggml_sqr

static struct ggml_tensor * ggml_sqr_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SQR;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_sqr(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_sqr_impl(ctx, a, false);
}

struct ggml_tensor * ggml_sqr_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_sqr_impl(ctx, a, true);
}

// ggml_sqrt

static struct ggml_tensor * ggml_sqrt_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SQRT;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_sqrt(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_sqrt_impl(ctx, a, false);
}

struct ggml_tensor * ggml_sqrt_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_sqrt_impl(ctx, a, true);
}

// ggml_log

static struct ggml_tensor * ggml_log_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_LOG;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_log(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_log_impl(ctx, a, false);
}

struct ggml_tensor * ggml_log_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_log_impl(ctx, a, true);
}

struct ggml_tensor * ggml_expm1(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_EXPM1);
}

struct ggml_tensor * ggml_expm1_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_EXPM1);
}

struct ggml_tensor * ggml_softplus(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_SOFTPLUS);
}

struct ggml_tensor * ggml_softplus_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_SOFTPLUS);
}

// ggml_sin

static struct ggml_tensor * ggml_sin_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SIN;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_sin(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_sin_impl(ctx, a, false);
}

struct ggml_tensor * ggml_sin_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_sin_impl(ctx, a, true);
}

// ggml_cos

static struct ggml_tensor * ggml_cos_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_COS;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_cos(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_cos_impl(ctx, a, false);
}

struct ggml_tensor * ggml_cos_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_cos_impl(ctx, a, true);
}

// ggml_sum

struct ggml_tensor * ggml_sum(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, a->type, 1);

    result->op     = GGML_OP_SUM;
    result->src[0] = a;

    return result;
}

// ggml_sum_rows

struct ggml_tensor * ggml_sum_rows(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    int64_t ne[GGML_MAX_DIMS] = { 1 };
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        ne[i] = a->ne[i];
    }

    struct ggml_tensor * result = ggml_new_tensor(ctx, a->type, GGML_MAX_DIMS, ne);

    result->op     = GGML_OP_SUM_ROWS;
    result->src[0] = a;

    return result;
}

// ggml_cumsum

struct ggml_tensor * ggml_cumsum(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    GGML_ASSERT(a->type == GGML_TYPE_F32);

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_CUMSUM;
    result->src[0] = a;

    return result;
}

// ggml_mean

struct ggml_tensor * ggml_mean(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    int64_t ne[4] = { 1, a->ne[1], a->ne[2], a->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_MEAN;
    result->src[0] = a;

    return result;
}

// ggml_argmax

struct ggml_tensor * ggml_argmax(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    GGML_ASSERT(ggml_is_matrix(a));
    GGML_ASSERT(a->ne[0] <= INT32_MAX);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, a->ne[1]);

    result->op     = GGML_OP_ARGMAX;
    result->src[0] = a;

    return result;
}

// ggml_count_equal

struct ggml_tensor * ggml_count_equal(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(ggml_are_same_shape(a, b));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);

    result->op     = GGML_OP_COUNT_EQUAL;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_repeat

struct ggml_tensor * ggml_repeat(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(ggml_can_repeat(a, b));

    struct ggml_tensor * result = ggml_new_tensor(ctx, a->type, GGML_MAX_DIMS, b->ne);

    result->op     = GGML_OP_REPEAT;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_repeat_4d(
        struct ggml_context * ctx,
        struct ggml_tensor * a,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    const bool can_repeat = ggml_is_empty(a) || (
        (ne0 % a->ne[0] == 0) &&
        (ne1 % a->ne[1] == 0) &&
        (ne2 % a->ne[2] == 0) &&
        (ne3 % a->ne[3] == 0)
    );
    GGML_ASSERT(can_repeat);

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, a->type, ne0, ne1, ne2, ne3);

    result->op     = GGML_OP_REPEAT;
    result->src[0] = a;

    return result;
}

// ggml_repeat_back

struct ggml_tensor * ggml_repeat_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(ggml_can_repeat(b, a));

    struct ggml_tensor * result = ggml_new_tensor(ctx, a->type, GGML_MAX_DIMS, b->ne);

    result->op     = GGML_OP_REPEAT_BACK;
    result->src[0] = a;

    return result;
}

// ggml_concat

struct ggml_tensor * ggml_concat(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    struct ggml_tensor  * b,
    int                   dim) {
    GGML_ASSERT(dim >= 0 && dim < GGML_MAX_DIMS);
    GGML_ASSERT(a->type == b->type);

    int64_t ne[GGML_MAX_DIMS];
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (d == dim) {
            ne[d] = a->ne[d] + b->ne[d];
            continue;
        }
        GGML_ASSERT(a->ne[d] == b->ne[d]);
        ne[d] = a->ne[d];
    }

    struct ggml_tensor * result = ggml_new_tensor(ctx, a->type, GGML_MAX_DIMS, ne);

    ggml_set_op_params_i32(result, 0, dim);

    result->op     = GGML_OP_CONCAT;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_abs

struct ggml_tensor * ggml_abs(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_ABS);
}

struct ggml_tensor * ggml_abs_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_ABS);
}

// ggml_sgn

struct ggml_tensor * ggml_sgn(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_SGN);
}

struct ggml_tensor * ggml_sgn_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_SGN);
}

// ggml_neg

struct ggml_tensor * ggml_neg(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_NEG);
}

struct ggml_tensor * ggml_neg_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_NEG);
}

// ggml_step

struct ggml_tensor * ggml_step(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_STEP);
}

struct ggml_tensor * ggml_step_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_STEP);
}

// ggml_tanh

struct ggml_tensor * ggml_tanh(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_TANH);
}

struct ggml_tensor * ggml_tanh_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_TANH);
}

// ggml_elu

struct ggml_tensor * ggml_elu(
    struct ggml_context * ctx,
    struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_ELU);
}

struct ggml_tensor * ggml_elu_inplace(
    struct ggml_context * ctx,
    struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_ELU);
}

// ggml_relu

struct ggml_tensor * ggml_relu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_RELU);
}

struct ggml_tensor * ggml_relu_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_RELU);
}

// ggml_leaky_relu

struct ggml_tensor * ggml_leaky_relu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 negative_slope,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params(result, &negative_slope, sizeof(negative_slope));

    result->op     = GGML_OP_LEAKY_RELU;
    result->src[0] = a;

    return result;
}

// ggml_sigmoid

struct ggml_tensor * ggml_sigmoid(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_SIGMOID);
}

struct ggml_tensor * ggml_sigmoid_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_SIGMOID);
}

// ggml_gelu

struct ggml_tensor * ggml_gelu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_GELU);
}

struct ggml_tensor * ggml_gelu_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_GELU);
}

// ggml_gelu_erf

struct ggml_tensor * ggml_gelu_erf(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_GELU_ERF);
}

struct ggml_tensor * ggml_gelu_erf_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_GELU_ERF);
}

// ggml_gelu_quick

struct ggml_tensor * ggml_gelu_quick(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_GELU_QUICK);
}

struct ggml_tensor * ggml_gelu_quick_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_GELU_QUICK);
}

// ggml_silu

struct ggml_tensor * ggml_silu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_SILU);
}

struct ggml_tensor * ggml_silu_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_SILU);
}

// ggml_xielu

struct ggml_tensor * ggml_xielu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float alpha_n,
        float alpha_p,
        float beta,
        float eps) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    ggml_set_op_params_i32(result, 0, (int32_t) GGML_UNARY_OP_XIELU);
    ggml_set_op_params_f32(result, 1, beta + ggml_compute_softplus_f32(alpha_n));
    ggml_set_op_params_f32(result, 2, ggml_compute_softplus_f32(alpha_p));
    ggml_set_op_params_f32(result, 3, beta);
    ggml_set_op_params_f32(result, 4, eps);

    result->op     = GGML_OP_UNARY;
    result->src[0] = a;

    return result;
}

// ggml_silu_back

struct ggml_tensor * ggml_silu_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SILU_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_sigmoid_back

struct ggml_tensor * ggml_sigmoid_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SIGMOID_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml hardswish

struct ggml_tensor * ggml_hardswish(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_HARDSWISH);
}

// ggml hardsigmoid

struct ggml_tensor * ggml_hardsigmoid(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_HARDSIGMOID);
}

// ggml exp

struct ggml_tensor * ggml_exp(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_EXP);
}

struct ggml_tensor * ggml_exp_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_EXP);
}

// ggml_glu

static struct ggml_tensor * ggml_glu_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        enum ggml_glu_op      op,
        bool                  swapped) {
    GGML_ASSERT(ggml_is_contiguous_1(a));

    if (b) {
        GGML_ASSERT(ggml_is_contiguous_1(b));
        GGML_ASSERT(ggml_are_same_shape(a, b));
        GGML_ASSERT(a->type == b->type);
    }

    int64_t ne[GGML_MAX_DIMS] = { a->ne[0] / 2 }; for (int i = 1; i < GGML_MAX_DIMS; i++) ne[i] = a->ne[i];
    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, GGML_MAX_DIMS, b ? a->ne : ne, NULL, NULL, 0);

    ggml_set_op_params_i32(result, 0, (int32_t) op);
    ggml_set_op_params_i32(result, 1, (int32_t) swapped);

    result->op     = GGML_OP_GLU;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_floor

struct ggml_tensor * ggml_floor(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_FLOOR);
}

struct ggml_tensor * ggml_floor_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_FLOOR);
}

// ggml_ceil

struct ggml_tensor * ggml_ceil(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_CEIL);
}

struct ggml_tensor * ggml_ceil_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_CEIL);
}

//ggml_round

struct ggml_tensor * ggml_round(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_ROUND);
}

struct ggml_tensor * ggml_round_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_ROUND);
}

//ggml_trunc

struct ggml_tensor * ggml_trunc(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_TRUNC);
}

struct ggml_tensor * ggml_trunc_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_TRUNC);
}

struct ggml_tensor * ggml_glu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum ggml_glu_op      op,
        bool                  swapped) {
    return ggml_glu_impl(ctx, a, NULL, op, swapped);
}

struct ggml_tensor * ggml_glu_split(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        enum ggml_glu_op      op) {
    return ggml_glu_impl(ctx, a, b, op, false);
}

// ggml_reglu

struct ggml_tensor * ggml_reglu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_REGLU, false);
}

struct ggml_tensor * ggml_reglu_swapped(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_REGLU, true);
}

struct ggml_tensor * ggml_reglu_split(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_glu_impl(ctx, a, b, GGML_GLU_OP_REGLU, false);
}

// ggml_geglu

struct ggml_tensor * ggml_geglu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_GEGLU, false);
}

struct ggml_tensor * ggml_geglu_swapped(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_GEGLU, true);
}

struct ggml_tensor * ggml_geglu_split(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_glu_impl(ctx, a, b, GGML_GLU_OP_GEGLU, false);
}

// ggml_swiglu

struct ggml_tensor * ggml_swiglu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_SWIGLU, false);
}

struct ggml_tensor * ggml_swiglu_swapped(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_SWIGLU, true);
}

struct ggml_tensor * ggml_swiglu_split(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_glu_impl(ctx, a, b, GGML_GLU_OP_SWIGLU, false);
}

// ggml_geglu_erf

struct ggml_tensor * ggml_geglu_erf(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_GEGLU_ERF, false);
}

struct ggml_tensor * ggml_geglu_erf_swapped(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_GEGLU_ERF, true);
}

struct ggml_tensor * ggml_geglu_erf_split(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_glu_impl(ctx, a, b, GGML_GLU_OP_GEGLU_ERF, false);
}

// ggml_geglu_quick

struct ggml_tensor * ggml_geglu_quick(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_GEGLU_QUICK, false);
}

struct ggml_tensor * ggml_geglu_quick_swapped(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_GEGLU_QUICK, true);
}

struct ggml_tensor * ggml_geglu_quick_split(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_glu_impl(ctx, a, b, GGML_GLU_OP_GEGLU_QUICK, false);
}

struct ggml_tensor * ggml_swiglu_oai(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 alpha,
        float                 limit) {
    struct ggml_tensor * result = ggml_glu_impl(ctx, a, b, GGML_GLU_OP_SWIGLU_OAI, false);
    ggml_set_op_params_f32(result, 2, alpha);
    ggml_set_op_params_f32(result, 3, limit);

    return result;
}

struct ggml_tensor * ggml_swiglu_clamp(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 limit) {
    struct ggml_tensor * result = ggml_glu_impl(ctx, a, b, GGML_GLU_OP_SWIGLU_CLAMP, false);
    ggml_set_op_params_f32(result, 3, limit);

    return result;
}

// ggml_norm

static struct ggml_tensor * ggml_norm_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params(result, &eps, sizeof(eps));

    result->op     = GGML_OP_NORM;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_norm(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps) {
    return ggml_norm_impl(ctx, a, eps, false);
}

struct ggml_tensor * ggml_norm_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps) {
    return ggml_norm_impl(ctx, a, eps, true);
}

// ggml_rms_norm

static struct ggml_tensor * ggml_rms_norm_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params(result, &eps, sizeof(eps));

    result->op     = GGML_OP_RMS_NORM;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_rms_norm(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps) {
    return ggml_rms_norm_impl(ctx, a, eps, false);
}

struct ggml_tensor * ggml_rms_norm_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps) {
    return ggml_rms_norm_impl(ctx, a, eps, true);
}

// ggml_rms_norm_back

struct ggml_tensor * ggml_rms_norm_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 eps) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    ggml_set_op_params(result, &eps, sizeof(eps));

    result->op     = GGML_OP_RMS_NORM_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_group_norm

static struct ggml_tensor * ggml_group_norm_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   n_groups,
        float                 eps,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params_i32(result, 0, n_groups);
    ggml_set_op_params_f32(result, 1, eps);

    result->op     = GGML_OP_GROUP_NORM;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_group_norm(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   n_groups,
        float                 eps) {
    return ggml_group_norm_impl(ctx, a, n_groups, eps, false);
}

struct ggml_tensor * ggml_group_norm_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   n_groups,
        float                 eps) {
    return ggml_group_norm_impl(ctx, a, n_groups, eps, true);
}

// ggml_l2_norm

static struct ggml_tensor * ggml_l2_norm_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params_f32(result, 0, eps);

    result->op     = GGML_OP_L2_NORM;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_l2_norm(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps) {
    return ggml_l2_norm_impl(ctx, a, eps, false);
}

struct ggml_tensor * ggml_l2_norm_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps) {
    return ggml_l2_norm_impl(ctx, a, eps, true);
}

// ggml_prec

bool ggml_prec_set_acc(
        struct ggml_tensor * a,
        enum ggml_prec       prec) {
    switch (a->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                const int32_t prec_i32 = (int32_t) prec;
                ggml_set_op_params_i32(a, 0, prec_i32);
            }
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                const int32_t prec_i32 = (int32_t) prec;
                ggml_set_op_params_i32(a, 3, prec_i32);
            }
            break;
        case GGML_OP_MUL_MAT_HILO:
        case GGML_OP_MUL_MAT_HILO_ID:
            {
                const int32_t flags = ggml_get_op_params_i32(a, 1);
                ggml_set_op_params_i32(a, 1, prec == GGML_PREC_F32 ? flags | GGML_HILO_FLAG_FP32_ACC : flags & ~GGML_HILO_FLAG_FP32_ACC);
            }
            break;
        default:
            return false;
    };

    return true;
}

bool ggml_prec_set_src(
        struct ggml_tensor * a,
        enum ggml_prec       prec,
        int                  idx) {
    GGML_ASSERT(idx >= 0 && idx < GGML_MAX_SRC);

    switch (a->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                if (idx != 1) {
                    return false;
                }

                const int32_t prec_i32 = (int32_t) prec;
                ggml_set_op_params_i32(a, 2 + idx, prec_i32);
            }
            break;
        default:
            return false;
    };

    return true;
}

enum ggml_prec ggml_prec_get_acc(
        const struct ggml_tensor * a) {
    switch (a->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            return (enum ggml_prec) ggml_get_op_params_i32(a, 0);
        case GGML_OP_FLASH_ATTN_EXT:
            return (enum ggml_prec) ggml_get_op_params_i32(a, 3);
        default:
            return GGML_PREC_UNDEFINED;
    };
}

enum ggml_prec ggml_prec_get_src(
        const struct ggml_tensor * a,
        int                        idx) {
    GGML_ASSERT(idx >= 0 && idx < GGML_MAX_SRC);

    switch (a->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            if (idx != 1) {
                return GGML_PREC_UNDEFINED;
            }
            return (enum ggml_prec) ggml_get_op_params_i32(a, 2 + idx);
        default:
            return GGML_PREC_UNDEFINED;
    };
}

// ggml_mul_mat

static inline bool ggml_can_mul_mat(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return (t0->ne[0]           == t1->ne[0])  &&
           (t1->ne[2]%t0->ne[2] == 0)          && // verify t0 is broadcastable
           (ggml_type_is_fitq(t0->type) || t1->ne[3]%t0->ne[3] == 0);
}

struct ggml_tensor * ggml_mul_mat(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    // [UPSYNC] NVFP4 / F8_E4M3 without a scale stay allowed here: this fork's graphs apply their per-tensor scales
    // after the matmul (llm_graph_context::build_lora_mm), as before the upstream scale API
    return ggml_mul_mat_ext(ctx, a, b, NULL, NULL);
}

struct ggml_tensor * ggml_mul_mat_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * scale_weight,
        struct ggml_tensor  * scale_activations) {
    GGML_ASSERT(ggml_can_mul_mat(a, b));
    GGML_ASSERT(!ggml_is_transposed(a));
    if (ggml_needs_scale(b->type)) {
        GGML_LOG_ERROR("%s: tensor type %s is currently not supported as operand b\n",
                __func__, ggml_type_name(b->type));
        GGML_ABORT("fatal error");
    }
    GGML_ASSERT(scale_weight == NULL || scale_weight->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_activations == NULL || scale_activations->type == GGML_TYPE_F32);

    const int64_t ne[4] = { a->ne[1], b->ne[1], b->ne[2], b->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_MUL_MAT;
    result->src[0] = a;
    result->src[1] = b;

    if (scale_weight) {
        GGML_ASSERT(ggml_is_scalar(scale_weight) || (ggml_is_vector(scale_weight) && scale_weight->ne[0] == a->ne[1]));
        result->src[GGML_MM_SRC_SCALE] = scale_weight; // upstream: src[2]
    }

    if (scale_activations) {
        GGML_ASSERT(ggml_is_scalar(scale_activations));
        result->src[GGML_MM_SRC_SCALE + 1] = scale_activations; // upstream: src[3]
    }

    return result;
}

void ggml_mul_mat_set_hint(
        struct ggml_tensor * a,
        enum ggml_op_hint    hint) {
    GGML_ASSERT(a->op == GGML_OP_MUL_MAT);

    const int32_t hint_i32 = (int32_t) hint;

    ggml_set_op_params_i32(a, 1, hint_i32);
}

// ggml_mul_mat_id

/*
    c = ggml_mul_mat_id(ctx, as, b, ids);

    as  -> [cols, rows, n_expert]
    b   -> [cols, n_expert_used, n_tokens]
    ids -> [n_expert_used, n_tokens] (i32)
    c   -> [rows, n_expert_used, n_tokens]

    in b, n_expert_used can be broadcasted to match the n_expert_used of ids

    c ~= as[:,:,i] @ b[:,i%r,t], i = ids[e,t] for all e,t in ids

    an id of -1 skips the slot: no matrix is selected, c[:,e,t] is set to zero
*/
struct ggml_tensor * ggml_mul_mat_id(
        struct ggml_context * ctx,
        struct ggml_tensor  * as,
        struct ggml_tensor  * b,
        struct ggml_tensor  * ids) {
    // [UPSYNC] see ggml_mul_mat
    return ggml_mul_mat_id_ext(ctx, as, b, ids, NULL, NULL);
}

struct ggml_tensor * ggml_mul_mat_id_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * as,
        struct ggml_tensor  * b,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * scale_weight,
        struct ggml_tensor  * scale_activations) {
    GGML_ASSERT(!ggml_is_transposed(as));
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    if (ggml_needs_scale(b->type)) {
        GGML_LOG_ERROR("%s: tensor type %s is currently not supported as operand b\n",
                __func__, ggml_type_name(b->type));
        GGML_ABORT("fatal error");
    }
    GGML_ASSERT(scale_weight == NULL || scale_weight->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_activations == NULL || scale_activations->type == GGML_TYPE_F32);

    GGML_ASSERT(as->ne[3] == 1 || as->type == GGML_TYPE_FITQ); // as is 3d (one matrix per expert)
    GGML_ASSERT(b->ne[3] == 1); // b is 3d
    GGML_ASSERT(ids->ne[2] == 1 && ids->ne[3] == 1); // ids is 2d
    GGML_ASSERT(ids->ne[1] == b->ne[2]); // must have an expert list per b row
    GGML_ASSERT(as->ne[0] == b->ne[0]); // can_mul_mat
    GGML_ASSERT(ids->ne[0] % b->ne[1] == 0); // can broadcast

    const int64_t ne[4] = { as->ne[1], ids->ne[0], b->ne[2], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_MUL_MAT_ID;
    result->src[0] = as;
    result->src[1] = b;
    result->src[2] = ids;

    if (scale_weight) {
        struct ggml_tensor * s = scale_weight;
        const bool per_tensor = ggml_is_scalar(s);
        const bool per_expert = ggml_is_vector(s) && s->ne[0] == as->ne[2];
        const bool per_ch_exp = s->ne[0] == as->ne[1] && s->ne[1] == as->ne[2] && s->ne[2] == 1 && s->ne[3] == 1;
        GGML_ASSERT(per_tensor || per_expert || per_ch_exp);
        result->src[GGML_MM_SRC_SCALE] = s; // upstream: src[3]
    }

    if (scale_activations) {
        struct ggml_tensor * s = scale_activations;
        const bool per_tensor = ggml_is_scalar(s);
        const bool per_expert = ggml_is_vector(s) && s->ne[0] == as->ne[2];
        GGML_ASSERT(per_tensor || per_expert);
        result->src[GGML_MM_SRC_SCALE + 1] = scale_activations; // upstream: src[4]
    }

    return result;
}

// ggml_mul_mat_hilo

static void ggml_hilo_check_tiers(const struct ggml_tensor * w_hi, const struct ggml_tensor * w_lo,
                                  const struct ggml_tensor * x, const struct ggml_tensor * row_perm, int64_t n_maps) {
    GGML_ASSERT(!ggml_is_transposed(w_hi) && !ggml_is_transposed(w_lo));
    GGML_ASSERT(w_hi->ne[0] == w_lo->ne[0] && w_hi->ne[0] == x->ne[0]);
    GGML_ASSERT(w_hi->ne[2] == w_lo->ne[2] && w_hi->ne[3] == w_lo->ne[3]);
    GGML_ASSERT(w_hi->ne[1] > 0 && w_lo->ne[1] > 0);
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(row_perm->type == GGML_TYPE_I32 && row_perm->ne[0] == w_hi->ne[1] + w_lo->ne[1]);
    GGML_ASSERT(row_perm->ne[2] == 1 && row_perm->ne[3] == 1);
    GGML_ASSERT(row_perm->ne[1] == 1 || row_perm->ne[1] == n_maps);
}

struct ggml_tensor * ggml_mul_mat_hilo(
        struct ggml_context * ctx,
        struct ggml_tensor  * w_hi,
        struct ggml_tensor  * w_lo,
        struct ggml_tensor  * x,
        struct ggml_tensor  * row_perm,
        int32_t               m_logical,
        int32_t               flags) {
    ggml_hilo_check_tiers(w_hi, w_lo, x, row_perm, 1);
    GGML_ASSERT(x->ne[2] % w_hi->ne[2] == 0 && x->ne[3] % w_hi->ne[3] == 0);
    const int64_t m_packed = w_hi->ne[1] + w_lo->ne[1];
    if (m_logical <= 0) {
        m_logical = (int32_t) m_packed;
    }
    GGML_ASSERT(m_logical <= m_packed);

    const int64_t ne[4] = { m_logical, x->ne[1], x->ne[2], x->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_i32(result, 0, m_logical);
    ggml_set_op_params_i32(result, 1, flags);

    result->op     = GGML_OP_MUL_MAT_HILO;
    result->src[0] = w_hi;
    result->src[1] = w_lo;
    result->src[2] = x;
    result->src[3] = row_perm;

    return result;
}

struct ggml_tensor * ggml_mul_mat_hilo_id(
        struct ggml_context * ctx,
        struct ggml_tensor  * w_hi,
        struct ggml_tensor  * w_lo,
        struct ggml_tensor  * x,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * row_perm,
        int32_t               m_logical,
        int32_t               flags) {
    ggml_hilo_check_tiers(w_hi, w_lo, x, row_perm, w_hi->ne[2]);
    GGML_ASSERT(w_hi->ne[3] == 1 && x->ne[3] == 1);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(ids->ne[1] == x->ne[2] && ids->ne[0] % x->ne[1] == 0);
    const int64_t m_packed = w_hi->ne[1] + w_lo->ne[1];
    if (m_logical <= 0) {
        m_logical = (int32_t) m_packed;
    }
    GGML_ASSERT(m_logical <= m_packed);

    const int64_t ne[4] = { m_logical, ids->ne[0], ids->ne[1], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_i32(result, 0, m_logical);
    ggml_set_op_params_i32(result, 1, flags);

    result->op     = GGML_OP_MUL_MAT_HILO_ID;
    result->src[0] = w_hi;
    result->src[1] = w_lo;
    result->src[2] = x;
    result->src[3] = ids;
    result->src[4] = row_perm;

    return result;
}

// ggml_out_prod

static inline bool ggml_can_out_prod(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return (t0->ne[1] == t1->ne[1])   &&
           (t1->ne[2]%t0->ne[2] == 0) && // verify t0 is broadcastable
           (t1->ne[3]%t0->ne[3] == 0);
}

struct ggml_tensor * ggml_out_prod(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(ggml_can_out_prod(a, b));
    GGML_ASSERT(!ggml_is_transposed(a));

    // a is broadcastable to b for ne[2] and ne[3] -> use b->ne[2] and b->ne[3]
    const int64_t ne[4] = { a->ne[0], b->ne[0], b->ne[2], b->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_OUT_PROD;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_scale

static struct ggml_tensor * ggml_scale_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s,
        float                 b,
        bool                  inplace) {
    GGML_ASSERT(ggml_is_contiguous_rows(a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    float params[2] = { s, b };
    ggml_set_op_params(result, &params, sizeof(params));

    result->op     = GGML_OP_SCALE;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_scale(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s) {
    return ggml_scale_impl(ctx, a, s, 0.0, false);
}

struct ggml_tensor * ggml_scale_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s) {
    return ggml_scale_impl(ctx, a, s, 0.0, true);
}

struct ggml_tensor * ggml_scale_bias(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s,
        float                 b) {
    return ggml_scale_impl(ctx, a, s, b, false);
}

struct ggml_tensor * ggml_scale_bias_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s,
        float                 b) {
    return ggml_scale_impl(ctx, a, s, b, true);
}

// ggml_set

static struct ggml_tensor * ggml_set_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset,
        bool                  inplace) {
    GGML_ASSERT(ggml_nelements(a) >= ggml_nelements(b));

    // make a view of the destination
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    GGML_ASSERT(offset < (size_t)(1 << 30));
    int32_t params[] = { nb1, nb2, nb3, offset, inplace ? 1 : 0 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_SET;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_set(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    return ggml_set_impl(ctx, a, b, nb1, nb2, nb3, offset, false);
}

struct ggml_tensor * ggml_set_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    return ggml_set_impl(ctx, a, b, nb1, nb2, nb3, offset, true);
}

struct ggml_tensor * ggml_set_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                offset) {
    return ggml_set_impl(ctx, a, b, a->nb[1], a->nb[2], a->nb[3], offset, false);
}

struct ggml_tensor * ggml_set_1d_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                offset) {
    return ggml_set_impl(ctx, a, b, a->nb[1], a->nb[2], a->nb[3], offset, true);
}

struct ggml_tensor * ggml_set_2d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                offset) {
    return ggml_set_impl(ctx, a, b, nb1, a->nb[2], a->nb[3], offset, false);
}

struct ggml_tensor * ggml_set_2d_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                offset) {
    return ggml_set_impl(ctx, a, b, nb1, a->nb[2], a->nb[3], offset, true);
}

// ggml_cpy

static struct ggml_tensor * ggml_cpy_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(ggml_nelements(a) == ggml_nelements(b));

    // make a view of the destination
    struct ggml_tensor * result = ggml_view_tensor(ctx, b);
    if (strlen(b->name) > 0) {
        ggml_format_name(result, "%s (copy of %s)", b->name, a->name);
    } else {
        ggml_format_name(result, "%s (copy)", a->name);
    }

    result->op     = GGML_OP_CPY;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_cpy(
        struct ggml_context * ctx,
        struct ggml_tensor * a,
        struct ggml_tensor * b) {
    return ggml_cpy_impl(ctx, a, b);
}

struct ggml_tensor * ggml_cast(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum   ggml_type      type) {
    struct ggml_tensor * result = ggml_new_tensor(ctx, type, GGML_MAX_DIMS, a->ne);
    ggml_format_name(result, "%s (copy)", a->name);

    result->op     = GGML_OP_CPY;
    result->src[0] = a;
    result->src[1] = result; // note: this self-reference might seem redundant, but it's actually needed by some
                             //       backends for consistency with ggml_cpy_impl() above

    return result;
}

// ggml_cont

static struct ggml_tensor * ggml_cont_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);
    ggml_format_name(result, "%s (cont)", a->name);

    result->op     = GGML_OP_CONT;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_cont(
        struct ggml_context * ctx,
        struct ggml_tensor * a) {
    return ggml_cont_impl(ctx, a);
}

// make contiguous, with new shape
GGML_API struct ggml_tensor * ggml_cont_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0) {
    return ggml_cont_4d(ctx, a, ne0, 1, 1, 1);
}

GGML_API struct ggml_tensor * ggml_cont_2d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1) {
    return ggml_cont_4d(ctx, a, ne0, ne1, 1, 1);
}

GGML_API struct ggml_tensor * ggml_cont_3d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2) {
    return ggml_cont_4d(ctx, a, ne0, ne1, ne2, 1);
}

struct ggml_tensor * ggml_cont_4d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3) {
    GGML_ASSERT(ggml_nelements(a) == (ne0*ne1*ne2*ne3));

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, a->type, ne0, ne1, ne2, ne3);
    ggml_format_name(result, "%s (cont)", a->name);

    result->op     = GGML_OP_CONT;
    result->src[0] = a;

    return result;
}

// ggml_reshape

struct ggml_tensor * ggml_reshape(
        struct ggml_context * ctx,
        struct ggml_tensor * a,
        struct ggml_tensor * b) {
    GGML_ASSERT(ggml_is_contiguous(a));
    // as only the shape of b is relevant, and not its memory layout, b is allowed to be non contiguous.
    GGML_ASSERT(ggml_nelements(a) == ggml_nelements(b));

    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, GGML_MAX_DIMS, b->ne, NULL, a, 0);
    ggml_format_name(result, "%s (reshaped)", a->name);

    result->op     = GGML_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_reshape_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0) {
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(a) == ne0);

    const int64_t ne[1] = { ne0 };
    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, 1, ne, NULL, a, 0);
    ggml_format_name(result, "%s (reshaped)", a->name);

    result->op     = GGML_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_reshape_2d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1) {
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(a) == ne0*ne1);

    const int64_t ne[2] = { ne0, ne1 };
    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, 2, ne, NULL, a, 0);
    ggml_format_name(result, "%s (reshaped)", a->name);

    result->op     = GGML_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_reshape_3d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2) {
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(a) == ne0*ne1*ne2);

    const int64_t ne[3] = { ne0, ne1, ne2 };
    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, 3, ne, NULL, a, 0);
    ggml_format_name(result, "%s (reshaped)", a->name);

    result->op     = GGML_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_reshape_4d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3) {
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(a) == ne0*ne1*ne2*ne3);

    const int64_t ne[4] = { ne0, ne1, ne2, ne3 };
    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, 4, ne, NULL, a, 0);
    ggml_format_name(result, "%s (reshaped)", a->name);

    result->op     = GGML_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

static struct ggml_tensor * ggml_view_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   n_dims,
        const int64_t       * ne,
        const size_t        * nb,
        size_t                offset) {
    // a strided view counts its strides from elements that are contiguous along dim 0 of its source
    GGML_ASSERT(nb == NULL || a->nb[0] == ggml_type_size(a->type));

    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, n_dims, ne, nb, a, offset);
    ggml_format_name(result, "%s (view)", a->name);

    ggml_set_op_params(result, &offset, sizeof(offset));

    result->op     = GGML_OP_VIEW;
    result->src[0] = a;

    return result;
}

// ggml_view_1d

struct ggml_tensor * ggml_view_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        size_t                offset) {
    struct ggml_tensor * result = ggml_view_impl(ctx, a, 1, &ne0, NULL, offset);

    return result;
}

// ggml_view_2d

struct ggml_tensor * ggml_view_2d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        size_t                nb1,
        size_t                offset) {
    const int64_t ne[2] = { ne0, ne1 };
    const size_t  nb[4] = { ggml_type_size(a->type), nb1, nb1*ne1, nb1*ne1 };

    struct ggml_tensor * result = ggml_view_impl(ctx, a, 2, ne, nb, offset);

    return result;
}

// ggml_view_3d

struct ggml_tensor * ggml_view_3d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        size_t                nb1,
        size_t                nb2,
        size_t                offset) {
    const int64_t ne[3] = { ne0, ne1, ne2 };
    const size_t  nb[4] = { ggml_type_size(a->type), nb1, nb2, nb2*ne2 };

    struct ggml_tensor * result = ggml_view_impl(ctx, a, 3, ne, nb, offset);

    return result;
}

// ggml_view_4d

struct ggml_tensor * ggml_view_4d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    const int64_t ne[4] = { ne0, ne1, ne2, ne3 };
    const size_t  nb[4] = { ggml_type_size(a->type), nb1, nb2, nb3 };

    struct ggml_tensor * result = ggml_view_impl(ctx, a, 4, ne, nb, offset);

    return result;
}

// ggml_permute

struct ggml_tensor * ggml_permute(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   axis0,
        int                   axis1,
        int                   axis2,
        int                   axis3) {
    GGML_ASSERT(axis0 >= 0 && axis0 < GGML_MAX_DIMS);
    GGML_ASSERT(axis1 >= 0 && axis1 < GGML_MAX_DIMS);
    GGML_ASSERT(axis2 >= 0 && axis2 < GGML_MAX_DIMS);
    GGML_ASSERT(axis3 >= 0 && axis3 < GGML_MAX_DIMS);

    GGML_ASSERT(axis0 != axis1);
    GGML_ASSERT(axis0 != axis2);
    GGML_ASSERT(axis0 != axis3);
    GGML_ASSERT(axis1 != axis2);
    GGML_ASSERT(axis1 != axis3);
    GGML_ASSERT(axis2 != axis3);

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);
    ggml_format_name(result, "%s (permuted)", a->name);

    int64_t ne[GGML_MAX_DIMS];
    size_t nb[GGML_MAX_DIMS];

    ne[axis0] = a->ne[0];
    ne[axis1] = a->ne[1];
    ne[axis2] = a->ne[2];
    ne[axis3] = a->ne[3];

    nb[axis0] = a->nb[0];
    nb[axis1] = a->nb[1];
    nb[axis2] = a->nb[2];
    nb[axis3] = a->nb[3];

    result->ne[0] = ne[0];
    result->ne[1] = ne[1];
    result->ne[2] = ne[2];
    result->ne[3] = ne[3];

    result->nb[0] = nb[0];
    result->nb[1] = nb[1];
    result->nb[2] = nb[2];
    result->nb[3] = nb[3];

    result->op     = GGML_OP_PERMUTE;
    result->src[0] = a;

    int32_t params[] = { axis0, axis1, axis2, axis3 };
    ggml_set_op_params(result, params, sizeof(params));

    return result;
}

// ggml_transpose

struct ggml_tensor * ggml_transpose(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    struct ggml_tensor * result = ggml_view_tensor(ctx, a);
    ggml_format_name(result, "%s (transposed)", a->name);

    result->ne[0] = a->ne[1];
    result->ne[1] = a->ne[0];

    result->nb[0] = a->nb[1];
    result->nb[1] = a->nb[0];

    result->op     = GGML_OP_TRANSPOSE;
    result->src[0] = a;

    return result;
}

// ggml_get_rows

struct ggml_tensor * ggml_get_rows(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(a->ne[2] == b->ne[1]);
    GGML_ASSERT(ggml_type_is_fitq(a->type) ? b->ne[2] == 1 : a->ne[3] == b->ne[2]);
    GGML_ASSERT(b->ne[3] == 1);
    GGML_ASSERT(b->type == GGML_TYPE_I32);

    // TODO: implement non F32 return
    enum ggml_type type = GGML_TYPE_F32;
    if (a->type == GGML_TYPE_I32) {
        type = a->type;
    }
    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, type, a->ne[0], b->ne[0], b->ne[1], b->ne[2]);

    result->op     = GGML_OP_GET_ROWS;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_get_rows_back

struct ggml_tensor * ggml_get_rows_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c) {
    GGML_ASSERT(ggml_is_matrix(a) && ggml_is_vector(b) && b->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_matrix(c) && (a->ne[0] == c->ne[0]));

    // TODO: implement non F32 return
    //struct ggml_tensor * result = ggml_new_tensor_2d(ctx, a->type, a->ne[0], b->ne[0]);
    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c->ne[0], c->ne[1]);

    result->op     = GGML_OP_GET_ROWS_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_set_rows

static struct ggml_tensor * ggml_set_rows_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        bool stream_rows) {
    GGML_ASSERT(a->ne[0] == b->ne[0]);
    GGML_ASSERT(stream_rows ? b->ne[2] == 1 : a->ne[2] == b->ne[2]);
    GGML_ASSERT(a->ne[3] == b->ne[3]);
    GGML_ASSERT(b->ne[1] == c->ne[0]);
    GGML_ASSERT(b->ne[2] % c->ne[1] == 0);
    GGML_ASSERT(b->ne[3] % c->ne[2] == 0);
    GGML_ASSERT(c->ne[3] == 1);
    GGML_ASSERT(b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16 || b->type == GGML_TYPE_BF16);
    GGML_ASSERT(c->type == GGML_TYPE_I64 || c->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous_rows(a));
    GGML_ASSERT(ggml_is_contiguous_rows(b));

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);

    result->op     = GGML_OP_SET_ROWS;
    result->src[0] = b;
    result->src[1] = c;
    result->src[2] = a; // note: order is weird due to legacy reasons (https://github.com/ggml-org/llama.cpp/pull/16063#discussion_r2385795931)

    return result;
}

struct ggml_tensor * ggml_set_rows(
        struct ggml_context * ctx,
        struct ggml_tensor * a,
        struct ggml_tensor * b,
        struct ggml_tensor * c) {
    return ggml_set_rows_impl(ctx, a, b, c, false);
}

struct ggml_tensor * ggml_set_rows_tq6_rotated(
        struct ggml_context * ctx, struct ggml_tensor * a,
        struct ggml_tensor * b, struct ggml_tensor * c) {
    GGML_ASSERT(a->type == GGML_TYPE_TQ6_0 && b->type == GGML_TYPE_F32);
    struct ggml_tensor * result = ggml_set_rows(ctx, a, b, c);
    ggml_set_op_params_i32(result, 1, 1);
    return result;
}

// SJ-KVaRN fused write rotation (llamAmpere #139): see ggml.h
struct ggml_tensor * ggml_set_rows_sj_kvarn_rot(
        struct ggml_context * ctx, struct ggml_tensor * a,
        struct ggml_tensor * b, struct ggml_tensor * c, int group) {
    GGML_ASSERT((a->type == GGML_TYPE_TQ6_0 || a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_F16) && b->type == GGML_TYPE_F32);
    GGML_ASSERT((group == 256 || group == 128) && b->ne[0] % group == 0);
    GGML_ASSERT(b->nb[0] == sizeof(float));
    const bool stream_rows = a->ne[2] > 1 && b->ne[2] == 1;
    GGML_ASSERT(!stream_rows || a->ne[3] == 1);
    struct ggml_tensor * result = ggml_set_rows_impl(ctx, a, b, c, stream_rows);
    ggml_set_op_params_i32(result, 1, group == 256 ? GGML_SET_ROWS_SJKVARN_ROT256 : GGML_SET_ROWS_SJKVARN_ROT128);
    ggml_set_op_params_i32(result, 5, stream_rows ? a->ne[1] : 0);
    return result;
}

// ggml_diag

struct ggml_tensor * ggml_diag(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    GGML_ASSERT(a->ne[1] == 1);

    const int64_t ne[4] = { a->ne[0], a->ne[0], a->ne[2], a->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, a->type, 4, ne);

    result->op     = GGML_OP_DIAG;
    result->src[0] = a;

    return result;
}

// ggml_clamp

static struct ggml_tensor * ggml_clamp_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 min,
        float                 max,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    float params[] = { min, max };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_CLAMP;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_clamp(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    float                 min,
    float                 max) {
    return ggml_clamp_impl(ctx, a, min, max, false);
}

struct ggml_tensor * ggml_clamp_inplace(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    float                 min,
    float                 max) {
    return ggml_clamp_impl(ctx, a, min, max, true);
}

// ggml_soft_max

static struct ggml_tensor * ggml_soft_max_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * mask,
        float                 scale,
        float                 max_bias,
        bool                  inplace) {
    GGML_ASSERT(ggml_is_contiguous(a));

    if (mask) {
        GGML_ASSERT(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(mask));
        GGML_ASSERT(mask->ne[0] == a->ne[0]);
        GGML_ASSERT(mask->ne[1] >= a->ne[1]);
        GGML_ASSERT(a->ne[2]%mask->ne[2] == 0);
        GGML_ASSERT(a->ne[3]%mask->ne[3] == 0);
    }

    if (max_bias > 0.0f) {
        GGML_ASSERT(mask);
    }

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    float params[] = { scale, max_bias };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_SOFT_MAX;
    result->src[0] = a;
    result->src[1] = mask;

    return result;
}

struct ggml_tensor * ggml_soft_max(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_soft_max_impl(ctx, a, NULL, 1.0f, 0.0f, false);
}

struct ggml_tensor * ggml_soft_max_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_soft_max_impl(ctx, a, NULL, 1.0f, 0.0f, true);
}

struct ggml_tensor * ggml_soft_max_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * mask,
        float                 scale,
        float                 max_bias) {
    return ggml_soft_max_impl(ctx, a, mask, scale, max_bias, false);
}

struct ggml_tensor * ggml_soft_max_ext_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * mask,
        float                 scale,
        float                 max_bias) {
    return ggml_soft_max_impl(ctx, a, mask, scale, max_bias, true);
}

void ggml_soft_max_add_sinks(
        struct ggml_tensor * a,
        struct ggml_tensor * sinks) {
    if (!sinks) {
        a->src[2] = NULL;
        return;
    }

    GGML_ASSERT(a->op == GGML_OP_SOFT_MAX);
    GGML_ASSERT(a->src[2] == NULL);
    GGML_ASSERT(a->src[0]->ne[2] == sinks->ne[0]);
    GGML_ASSERT(sinks->type == GGML_TYPE_F32);

    a->src[2] = sinks;
}

// ggml_soft_max_ext_back

static struct ggml_tensor * ggml_soft_max_ext_back_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 scale,
        float                 max_bias,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SOFT_MAX_BACK;
    result->src[0] = a;
    result->src[1] = b;

    memcpy((float *) result->op_params + 0, &scale,    sizeof(float));
    memcpy((float *) result->op_params + 1, &max_bias, sizeof(float));

    return result;
}

struct ggml_tensor * ggml_soft_max_ext_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 scale,
        float                 max_bias) {
    return ggml_soft_max_ext_back_impl(ctx, a, b, scale, max_bias, false);
}

struct ggml_tensor * ggml_soft_max_ext_back_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 scale,
        float                 max_bias) {
    return ggml_soft_max_ext_back_impl(ctx, a, b, scale, max_bias, true);
}

// ggml_rope

static struct ggml_tensor * ggml_rope_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   sections[GGML_MROPE_SECTIONS],
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        bool                  inplace) {
    GGML_ASSERT((mode & 1) == 0 && "mode & 1 == 1 is no longer supported");

    GGML_ASSERT(ggml_is_vector(b));
    GGML_ASSERT(b->type == GGML_TYPE_I32);

    bool mrope_used = mode & GGML_ROPE_TYPE_MROPE;
    if (mrope_used) {
        GGML_ASSERT(a->ne[2] * 4 == b->ne[0]); // mrope expecting 4 position ids per token
    } else {
        GGML_ASSERT(a->ne[2] == b->ne[0]);
    }

    if (c) {
        GGML_ASSERT(c->type == GGML_TYPE_F32);
        GGML_ASSERT(c->ne[0] >= n_dims / 2);
    }

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    int32_t params[16] = { /*n_past*/ 0, n_dims, mode, /*no_trunc*/ 0, n_ctx_orig };
    memcpy(params +  5, &freq_base,    sizeof(float));
    memcpy(params +  6, &freq_scale,   sizeof(float));
    memcpy(params +  7, &ext_factor,   sizeof(float));
    memcpy(params +  8, &attn_factor,  sizeof(float));
    memcpy(params +  9, &beta_fast,    sizeof(float));
    memcpy(params + 10, &beta_slow,    sizeof(float));
    if (mrope_used && sections) {
        memcpy(params + 11, sections,  sizeof(int32_t) * GGML_MROPE_SECTIONS);
    } else {
        memset(params + 11, 0,         sizeof(int32_t) * GGML_MROPE_SECTIONS);
    }
    params[15] = 0; // n_offs, set via ggml_rope_set_offset()

    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_ROPE;
    result->src[0] = a;
    result->src[1] = b;
    result->src[2] = c;

    return result;
}

struct ggml_tensor * ggml_rope(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   n_dims,
        int                   mode) {
    return ggml_rope_impl(
        ctx, a, b, NULL, n_dims, NULL, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, false
    );
}

struct ggml_tensor * ggml_rope_multi(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   sections[GGML_MROPE_SECTIONS],
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    return ggml_rope_impl(
        ctx, a, b, c, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, false
    );
}

struct ggml_tensor * ggml_rope_multi_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   sections[GGML_MROPE_SECTIONS],
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    return ggml_rope_impl(
        ctx, a, b, c, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, true
    );
}

struct ggml_tensor * ggml_rope_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   n_dims,
        int                   mode) {
    return ggml_rope_impl(
        ctx, a, b, NULL, n_dims, NULL, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, true
    );
}

struct ggml_tensor * ggml_rope_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    return ggml_rope_impl(
        ctx, a, b, c, n_dims, NULL, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, false
    );
}

struct ggml_tensor * ggml_rope_ext_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    return ggml_rope_impl(
        ctx, a, b, c, n_dims, NULL, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, true
    );
}

// Apparently solving `n_rot = 2pi * x * base^((2 * max_pos_emb) / n_dims)` for x, we get
// `corr_dim(n_rot) = n_dims * log(max_pos_emb / (n_rot * 2pi)) / (2 * log(base))`
static float ggml_rope_yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * logf(n_ctx_orig / (n_rot * 2 * (float)M_PI)) / (2 * logf(base));
}

void ggml_rope_yarn_corr_dims(
    int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow, bool truncate, float dims[2]
) {
    // start and end correction dims
    float start = ggml_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base);
    float end   = ggml_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base);
    if (truncate) {
        start = floorf(start);
        end   = ceilf(end);
    }
    dims[0] = MAX(0, start);
    dims[1] = MIN(n_dims - 1, end);
}

// ggml_rope_back

struct ggml_tensor * ggml_rope_ext_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    struct ggml_tensor * result = ggml_rope_ext(
        ctx, a, b, c, n_dims, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    result->op = GGML_OP_ROPE_BACK;
    return result;
}

struct ggml_tensor * ggml_rope_multi_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   sections[4],
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    struct ggml_tensor * result = ggml_rope_multi(
        ctx, a, b, c, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    result->op = GGML_OP_ROPE_BACK;
    return result;
}

struct ggml_tensor * ggml_rope_set_offset(
        struct ggml_tensor  * a,
        int                   n_offs) {
    GGML_ASSERT(a->op == GGML_OP_ROPE || a->op == GGML_OP_ROPE_BACK);
    GGML_ASSERT(n_offs >= 0);

    const int32_t mode = ggml_get_op_params_i32(a, 2);
    GGML_ASSERT(mode != GGML_ROPE_TYPE_VISION);

    ggml_set_op_params_i32(a, 15, n_offs);
    return a;
}

struct ggml_tensor * ggml_rope_set_truncate(
        struct ggml_tensor * a,
        bool                 truncate) {
    GGML_ASSERT(a->op == GGML_OP_ROPE || a->op == GGML_OP_ROPE_BACK);
    ggml_set_op_params_i32(a, 3, !truncate);
    return a;
}

bool ggml_rope_get_truncate(const struct ggml_tensor * a) {
    GGML_ASSERT(a->op == GGML_OP_ROPE || a->op == GGML_OP_ROPE_BACK);
    return ggml_get_op_params_i32(a, 3) == 0;
}

static int64_t ggml_calc_conv_output_size(int64_t ins, int64_t ks, int s, int p, int d) {
    return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
}

// im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
// a: [OC，IC, KH, KW]
// b: [N, IC, IH, IW]
// result: [N, OH, OW, IC*KH*KW]
struct ggml_tensor * ggml_im2col(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   s1,
        int                   p0,
        int                   p1,
        int                   d0,
        int                   d1,
        bool                  is_2D,
        enum ggml_type        dst_type) {
    if (is_2D) {
        GGML_ASSERT(a->ne[2] == b->ne[2]);
    } else {
        //GGML_ASSERT(b->ne[1] % a->ne[1] == 0);
        GGML_ASSERT(b->ne[1] == a->ne[1]);
        GGML_ASSERT(b->ne[3] == 1);
    }

    const int64_t OH = is_2D ? ggml_calc_conv_output_size(b->ne[1], a->ne[1], s1, p1, d1) : 0;
    const int64_t OW =         ggml_calc_conv_output_size(b->ne[0], a->ne[0], s0, p0, d0);

    GGML_ASSERT((!is_2D || OH > 0) && "b too small compared to a");
    GGML_ASSERT((OW > 0)           && "b too small compared to a");

    const int64_t ne[4] = {
        is_2D ? (a->ne[2] * a->ne[1] * a->ne[0]) : a->ne[1] * a->ne[0],
        OW,
        is_2D ? OH : b->ne[2],
        is_2D ?      b->ne[3] : 1,
    };

    struct ggml_tensor * result = ggml_new_tensor(ctx, dst_type, 4, ne);
    int32_t params[] = { s0, s1, p0, p1, d0, d1, (is_2D ? 1 : 0) };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_IM2COL;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_im2col_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int64_t             * ne,
        int                   s0,
        int                   s1,
        int                   p0,
        int                   p1,
        int                   d0,
        int                   d1,
        bool                  is_2D) {
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    int32_t params[] = { s0, s1, p0, p1, d0, d1, (is_2D ? 1 : 0) };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_IM2COL_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_conv_1d

struct ggml_tensor * ggml_conv_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   p0,
        int                   d0) {
    struct ggml_tensor * im2col = ggml_im2col(ctx, a, b, s0, 0, p0, 0, d0, 0, false, a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16); // [N, OL, IC * K]

    struct ggml_tensor * result =
        ggml_mul_mat(ctx,
                ggml_reshape_2d(ctx, im2col, im2col->ne[0], (im2col->ne[2] * im2col->ne[1])), // [N, OL, IC * K] => [N*OL, IC * K]
                ggml_reshape_2d(ctx, a, (a->ne[0] * a->ne[1]), a->ne[2]));                    // [OC，IC, K] => [OC, IC * K]

    result = ggml_reshape_3d(ctx, result, im2col->ne[1], im2col->ne[2], a->ne[2]); // [OC, N, OL]
    result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 2, 1, 3));                // [N, OC, OL]

    return result;
}

// ggml_conv_1d_ph

struct ggml_tensor* ggml_conv_1d_ph(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s,
        int                   d) {
    return ggml_conv_1d(ctx, a, b, s, a->ne[0] / 2, d);
}

// ggml_conv_1d_dw

struct ggml_tensor * ggml_conv_1d_dw(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   p0,
        int                   d0) {
    struct ggml_tensor * new_b = ggml_reshape_4d(ctx, b, b->ne[0], 1, b->ne[1], b->ne[2]);

    struct ggml_tensor * im2col = ggml_im2col(ctx, a, new_b, s0, 0, p0, 0, d0, 0, false, a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16);

    struct ggml_tensor * result = ggml_mul_mat(ctx, im2col, a);

    result = ggml_reshape_3d(ctx, result, result->ne[0], result->ne[2], 1);

    return result;
}

// ggml_conv_1d_dw_ph

struct ggml_tensor * ggml_conv_1d_dw_ph(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   d0) {
    return ggml_conv_1d_dw(ctx, a, b, s0, a->ne[0] / 2, d0);
}

// ggml_col2im_1d

struct ggml_tensor * ggml_col2im_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   s0,
        int                   oc,
        int                   p0) {
    GGML_ASSERT(ggml_is_matrix(a));
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16);
    GGML_ASSERT(s0 > 0);
    GGML_ASSERT(oc > 0);
    GGML_ASSERT(p0 >= 0);

    const int64_t K_OC = a->ne[0];
    const int64_t T_in = a->ne[1];
    const int64_t K = K_OC / oc;
    const int64_t T_out = (T_in - 1) * s0 + K - 2 * p0;

    GGML_ASSERT(K_OC == K * oc);  // a->ne[0] must be a whole number of oc blocks
    GGML_ASSERT(K > 0 && T_out > 0);

    const int64_t ne[4] = { T_out, oc, 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, a->type, 2, ne);

    int32_t params[] = { s0, (int32_t)oc, (int32_t)p0 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_COL2IM_1D;
    result->src[0] = a;

    return result;
}

// ggml_conv_transpose_1d

static int64_t ggml_calc_conv_transpose_1d_output_size(int64_t ins, int64_t ks, int s, int p, int d) {
    return (ins - 1) * s - 2 * p + d * (ks - 1) + 1;
}

GGML_API struct ggml_tensor * ggml_conv_transpose_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   p0,
        int                   d0) {
    GGML_ASSERT(ggml_is_matrix(b));
    GGML_ASSERT(a->ne[2] == b->ne[1]);
    GGML_ASSERT(a->ne[3] == 1);

    GGML_ASSERT(p0 == 0);
    GGML_ASSERT(d0 == 1);

    const int64_t ne[4] = {
        ggml_calc_conv_transpose_1d_output_size(b->ne[0], a->ne[0], s0, 0 /*p0*/, 1 /*d0*/),
        a->ne[1], b->ne[2], 1,
    };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    int32_t params[] = { s0, p0, d0 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_CONV_TRANSPOSE_1D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_conv_2d

// a: [OC，IC, KH, KW]
// b: [N, IC, IH, IW]
// result: [N, OC, OH, OW]
struct ggml_tensor * ggml_conv_2d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   s1,
        int                   p0,
        int                   p1,
        int                   d0,
        int                   d1) {
    struct ggml_tensor * im2col = ggml_im2col(ctx, a, b, s0, s1, p0, p1, d0, d1, true, a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16); // [N, OH, OW, IC * KH * KW]

    struct ggml_tensor * result =
        ggml_mul_mat(ctx,
                ggml_reshape_2d(ctx, im2col, im2col->ne[0],  im2col->ne[3] * im2col->ne[2] * im2col->ne[1]), // [N, OH, OW, IC * KH * KW] => [N*OH*OW, IC * KH * KW]
                ggml_reshape_2d(ctx, a, (a->ne[0] * a->ne[1] * a->ne[2]),  a->ne[3]));                       // [OC，IC, KH, KW] => [OC, IC * KH * KW]

    result = ggml_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2], im2col->ne[3], a->ne[3]); // [OC, N, OH, OW]
    result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2)); // [N, OC, OH, OW]


    return result;
}

// a: [OC*IC, KD, KH, KW]
// b: [N*IC, ID, IH, IW]
// result: [N*OD, OH, OW, IC * KD * KH * KW]
struct ggml_tensor * ggml_im2col_3d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int64_t               IC,
        int                   s0, // stride width
        int                   s1, // stride height
        int                   s2, // stride depth
        int                   p0, // padding width
        int                   p1, // padding height
        int                   p2, // padding depth
        int                   d0, // dilation width
        int                   d1, // dilation height
        int                   d2, // dilation depth
        enum ggml_type        dst_type) {
    const int64_t N = b->ne[3] / IC;
    const int64_t ID = b->ne[2];
    const int64_t IH = b->ne[1];
    const int64_t IW = b->ne[0];

    const int64_t OC = a->ne[3] / IC;
    UNUSED(OC);
    const int64_t KD = a->ne[2];
    const int64_t KH = a->ne[1];
    const int64_t KW = a->ne[0];
    const int64_t OD = ggml_calc_conv_output_size(ID, KD, s2, p2, d2);
    const int64_t OH = ggml_calc_conv_output_size(IH, KH, s1, p1, d1);
    const int64_t OW = ggml_calc_conv_output_size(IW, KW, s0, p0, d0);

    GGML_ASSERT((OD > 0)  && "b too small compared to a");
    GGML_ASSERT((OH > 0)  && "b too small compared to a");
    GGML_ASSERT((OW > 0)  && "b too small compared to a");


    const int64_t ne[4] = {KW*KH*KD*IC, OW, OH, OD*N};

    struct ggml_tensor * result = ggml_new_tensor(ctx, dst_type, 4, ne);
    int32_t params[] = { s0, s1, s2, p0, p1, p2, d0, d1, d2, (int32_t)IC};
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_IM2COL_3D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// a: [OC*IC, KD, KH, KW]
// b: [N*IC, ID, IH, IW]
// result: [N*OC, OD, OH, OW]
struct ggml_tensor * ggml_conv_3d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int64_t               IC,
        int                   s0, // stride width
        int                   s1, // stride height
        int                   s2, // stride depth
        int                   p0, // padding width
        int                   p1, // padding height
        int                   p2, // padding depth
        int                   d0, // dilation width
        int                   d1, // dilation height
        int                   d2  // dilation depth
        ) {
    struct ggml_tensor * im2col = ggml_im2col_3d(ctx, a, b, IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16); // [N*OD, OH, OW, IC * KD * KH * KW]

    int64_t OC = a->ne[3] / IC;
    int64_t N = b->ne[3] / IC;
    struct ggml_tensor * result =
        ggml_mul_mat(ctx,
                ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[3] * im2col->ne[2] * im2col->ne[1]), // [N*OD, OH, OW, IC * KD * KH * KW] => [N*OD*OH*OW, IC * KD * KH * KW]
                ggml_reshape_2d(ctx, a, (a->ne[0] * a->ne[1] * a->ne[2] * IC), OC));                          // [OC*IC, KD, KH, KW] => [OC, IC * KD * KH * KW]

    int64_t OD = im2col->ne[3] / N;
    result = ggml_reshape_4d(ctx, result, im2col->ne[1]*im2col->ne[2], OD, N, OC); // [OC, N*OD*OH*OW] => [OC, N, OD, OH*OW]
    result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2)); // [N, OC, OD, OH*OW]
    result = ggml_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2], OD, OC * N); // [N*OC, OD, OH, OW]

    return result;
}

// ggml_conv_2d_sk_p0

struct ggml_tensor * ggml_conv_2d_sk_p0(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_conv_2d(ctx, a, b, a->ne[0], a->ne[1], 0, 0, 1, 1);
}

// ggml_conv_2d_s1_ph

struct ggml_tensor * ggml_conv_2d_s1_ph(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_conv_2d(ctx, a, b, 1, 1, a->ne[0] / 2, a->ne[1] / 2, 1, 1);
}

// ggml_conv_2d_dw

struct ggml_tensor * ggml_conv_2d_dw(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   s1,
        int                   p0,
        int                   p1,
        int                   d0,
        int                   d1) {
    struct ggml_tensor * new_a = ggml_reshape_4d(ctx, a, a->ne[0], a->ne[1], 1, a->ne[2] * a->ne[3]);
    struct ggml_tensor * im2col = ggml_im2col(ctx, new_a,
                                        ggml_reshape_4d(ctx, b, b->ne[0], b->ne[1], 1, b->ne[2] * b->ne[3]),
                                        s0, s1, p0, p1, d0, d1, true, a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16); // [N * IC, OH, OW, KH * KW]
    struct ggml_tensor * new_b = ggml_reshape_4d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1], b->ne[2], b->ne[3]); // [N * IC, OH, OW, KH * KW] => [N, IC, OH * OW, KH * KW]

    new_a = ggml_reshape_4d(ctx, new_a, (new_a->ne[0] * new_a->ne[1]), new_a->ne[2],  new_a->ne[3], 1);                       // [OC，1, KH, KW] => [1, OC, 1, KH * KW]
    struct ggml_tensor * result = ggml_mul_mat(ctx, new_a, new_b);
    result = ggml_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2], b->ne[2], b->ne[3]); // [N, OC, OH, OW]

    return result;
}

// ggml_conv_2d_dw_direct

struct ggml_tensor * ggml_conv_2d_dw_direct(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   stride0,
        int                   stride1,
        int                   pad0,
        int                   pad1,
        int                   dilation0,
        int                   dilation1) {
    GGML_ASSERT(a->ne[2] == 1);
    GGML_ASSERT(a->ne[3] == b->ne[2]);
    int64_t ne[4];
    ne[0] = ggml_calc_conv_output_size(b->ne[0], a->ne[0], stride0, pad0, dilation0);
    ne[1] = ggml_calc_conv_output_size(b->ne[1], a->ne[1], stride1, pad1, dilation1);
    ne[2] = b->ne[2];
    ne[3] = b->ne[3];

    struct ggml_tensor * result = ggml_new_tensor(ctx, b->type, 4, ne);

    if (ggml_is_contiguous_channels(b)) {
        // Result will be permuted the same way as input (CWHN order)
        const int64_t type_size = ggml_type_size(result->type);
        GGML_ASSERT(ggml_blck_size(result->type) == 1);
        result->nb[0] = result->ne[2] * type_size;
        result->nb[1] = result->ne[0] * result->nb[0];
        result->nb[2] = type_size;
    }

    int32_t params[] = { stride0, stride1, pad0, pad1, dilation0, dilation1 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_CONV_2D_DW;
    result->src[0] = a;
    result->src[1] = b;
    return result;
}

// ggml_conv_2d_direct

struct ggml_tensor * ggml_conv_2d_direct(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,   // convolution kernel [KW, KH, IC, OC]
        struct ggml_tensor  * b,   // input data [W, H, C, N]
        int                   s0,  // stride dimension 0
        int                   s1,  // stride dimension 1
        int                   p0,  // padding dimension 0
        int                   p1,  // padding dimension 1
        int                   d0,  // dilation dimension 0
        int                   d1) {// dilation dimension 1

    GGML_ASSERT(a->ne[2] == b->ne[2]);
    //GGML_ASSERT(a->type == b->type);

    int64_t ne[4];
    ne[0] = ggml_calc_conv_output_size(b->ne[0], a->ne[0], s0, p0, d0);
    ne[1] = ggml_calc_conv_output_size(b->ne[1], a->ne[1], s1, p1, d1);
    ne[2] = a->ne[3];
    ne[3] = b->ne[3];

    struct ggml_tensor * result = ggml_new_tensor(ctx, b->type, 4, ne);

    ggml_set_op_params_i32(result, 0, s0);
    ggml_set_op_params_i32(result, 1, s1);
    ggml_set_op_params_i32(result, 2, p0);
    ggml_set_op_params_i32(result, 3, p1);
    ggml_set_op_params_i32(result, 4, d0);
    ggml_set_op_params_i32(result, 5, d1);

    result->op = GGML_OP_CONV_2D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_conv_3d_direct

struct ggml_tensor * ggml_conv_3d_direct(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   s1,
        int                   s2,
        int                   p0,
        int                   p1,
        int                   p2,
        int                   d0,
        int                   d1,
        int                   d2,
        int                   c,
        int                   n,
        int                   oc) {

    GGML_ASSERT(a->ne[3] == (int64_t) c * oc);
    GGML_ASSERT(b->ne[3] == (int64_t) c * n);

    int64_t ne[4];
    ne[0] = ggml_calc_conv_output_size(b->ne[0], a->ne[0], s0, p0, d0);
    ne[1] = ggml_calc_conv_output_size(b->ne[1], a->ne[1], s1, p1, d1);
    ne[2] = ggml_calc_conv_output_size(b->ne[2], a->ne[2], s2, p2, d2);
    ne[3] = (int64_t) oc * n;

    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_i32(result, 0,  s0);
    ggml_set_op_params_i32(result, 1,  s1);
    ggml_set_op_params_i32(result, 2,  s2);
    ggml_set_op_params_i32(result, 3,  p0);
    ggml_set_op_params_i32(result, 4,  p1);
    ggml_set_op_params_i32(result, 5,  p2);
    ggml_set_op_params_i32(result, 6,  d0);
    ggml_set_op_params_i32(result, 7,  d1);
    ggml_set_op_params_i32(result, 8,  d2);
    ggml_set_op_params_i32(result, 9,  c);
    ggml_set_op_params_i32(result, 10, n);
    ggml_set_op_params_i32(result, 11, oc);

    result->op = GGML_OP_CONV_3D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_conv_transpose_2d_p0

static int64_t ggml_calc_conv_transpose_output_size(int64_t ins, int64_t ks, int s, int p) {
    return (ins - 1) * s - 2 * p + ks;
}

struct ggml_tensor * ggml_conv_transpose_2d_p0(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   stride) {
    GGML_ASSERT(a->ne[3] == b->ne[2]);

    const int64_t ne[4] = {
        ggml_calc_conv_transpose_output_size(b->ne[0], a->ne[0], stride, 0 /*p0*/),
        ggml_calc_conv_transpose_output_size(b->ne[1], a->ne[1], stride, 0 /*p1*/),
        a->ne[2], b->ne[3],
    };

    struct ggml_tensor* result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_i32(result, 0, stride);

    result->op     = GGML_OP_CONV_TRANSPOSE_2D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_pool_*

static int64_t ggml_calc_pool_output_size(int64_t ins, int ks, int s, float p) {
    return (ins + 2 * p - ks) / s + 1;
}

// ggml_pool_1d

struct ggml_tensor * ggml_pool_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum ggml_op_pool     op,
        int                   k0,
        int                   s0,
        int                   p0) {
    const int64_t ne[4] = {
        ggml_calc_pool_output_size(a->ne[0], k0, s0, p0),
        a->ne[1],
        a->ne[2],
        a->ne[3],
    };
    GGML_ASSERT(ne[0] > 0);

    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    int32_t params[] = { op, k0, s0, p0 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_POOL_1D;
    result->src[0] = a;

    return result;
}

// ggml_pool_2d

struct ggml_tensor * ggml_pool_2d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum ggml_op_pool     op,
        int                   k0,
        int                   k1,
        int                   s0,
        int                   s1,
        float                 p0,
        float                 p1) {
    struct ggml_tensor * result;
    const int64_t ne[4] = {
        ggml_calc_pool_output_size(a->ne[0], k0, s0, p0),
        ggml_calc_pool_output_size(a->ne[1], k1, s1, p1),
        a->ne[2],
        a->ne[3],
    };
    GGML_ASSERT(ne[0] > 0);
    GGML_ASSERT(ne[1] > 0);

    result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    int32_t params[] = { op, k0, k1, s0, s1, p0, p1 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_POOL_2D;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_pool_2d_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * af,
        enum ggml_op_pool     op,
        int                   k0,
        int                   k1,
        int                   s0,
        int                   s1,
        float                 p0,
        float                 p1) {
    struct ggml_tensor * result;
    result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, af->ne);

    int32_t params[] = { op, k0, k1, s0, s1, p0, p1 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_POOL_2D_BACK;
    result->src[0] = a;
    result->src[1] = af;

    return result;
}

// ggml_upscale / ggml_interpolate

static struct ggml_tensor * ggml_interpolate_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        uint32_t              mode) {
    GGML_ASSERT((mode & 0xFF) < GGML_SCALE_MODE_COUNT);
    // TODO: implement antialias for modes other than bilinear
    GGML_ASSERT(!(mode & GGML_SCALE_FLAG_ANTIALIAS) || (mode & 0xFF) == GGML_SCALE_MODE_BILINEAR);
    GGML_ASSERT(a->type == GGML_TYPE_F32);

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, a->type, ne0, ne1, ne2, ne3);

    ggml_set_op_params_i32(result, 0, (int32_t)mode);

    result->op     = GGML_OP_UPSCALE;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_upscale(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   scale_factor,
        enum ggml_scale_mode  mode) {
    GGML_ASSERT(scale_factor > 1);
    return ggml_interpolate_impl(ctx, a, a->ne[0] * scale_factor, a->ne[1] * scale_factor, a->ne[2], a->ne[3], mode);
}

struct ggml_tensor * ggml_interpolate(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        uint32_t              mode) {
    return ggml_interpolate_impl(ctx, a, ne0, ne1, ne2, ne3, mode);
}

// ggml_pad

struct ggml_tensor * ggml_pad(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   p0,
        int                   p1,
        int                   p2,
        int                   p3) {
    return ggml_pad_ext(ctx, a, 0, p0, 0, p1, 0, p2, 0, p3);
}

// ggml_pad_circular

struct ggml_tensor * ggml_pad_circular(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   p0,
        int                   p1,
        int                   p2,
        int                   p3) {
    return ggml_pad_ext_circular(ctx, a, 0, p0, 0, p1, 0, p2, 0, p3);
}

struct ggml_tensor * ggml_pad_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                  lp0,
            int                  rp0,
            int                  lp1,
            int                  rp1,
            int                  lp2,
            int                  rp2,
            int                  lp3,
            int                  rp3
            ) {
    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, a->type,
            a->ne[0] + lp0 + rp0,
            a->ne[1] + lp1 + rp1,
            a->ne[2] + lp2 + rp2,
            a->ne[3] + lp3 + rp3);

    ggml_set_op_params_i32(result, 0, lp0);
    ggml_set_op_params_i32(result, 1, rp0);
    ggml_set_op_params_i32(result, 2, lp1);
    ggml_set_op_params_i32(result, 3, rp1);
    ggml_set_op_params_i32(result, 4, lp2);
    ggml_set_op_params_i32(result, 5, rp2);
    ggml_set_op_params_i32(result, 6, lp3);
    ggml_set_op_params_i32(result, 7, rp3);
    ggml_set_op_params_i32(result, 8, 0); // not circular by default


    result->op     = GGML_OP_PAD;
    result->src[0] = a;

    return result;
}

// ggml_pad_ext_circular

struct ggml_tensor * ggml_pad_ext_circular(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                  lp0,
        int                  rp0,
        int                  lp1,
        int                  rp1,
        int                  lp2,
        int                  rp2,
        int                  lp3,
        int                  rp3
        ) {
    struct ggml_tensor * result = ggml_pad_ext(ctx, a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3);
    ggml_set_op_params_i32(result, 8, 1); // circular
    return result;
}

// ggml_pad_reflect_1d

struct ggml_tensor * ggml_pad_reflect_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   p0,
        int                   p1) {
    GGML_ASSERT(p0 >= 0);
    GGML_ASSERT(p1 >= 0);

    GGML_ASSERT(p0 < a->ne[0]); // padding length on each size must be less than the
    GGML_ASSERT(p1 < a->ne[0]); // existing length of the dimension being padded

    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(a->type == GGML_TYPE_F32);

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, a->type,
            a->ne[0] + p0 + p1,
            a->ne[1],
            a->ne[2],
            a->ne[3]);

    int32_t params[] = { p0, p1 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_PAD_REFLECT_1D;
    result->src[0] = a;

    return result;
}

// ggml_roll

struct ggml_tensor * ggml_roll(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   shift0,
        int                   shift1,
        int                   shift2,
        int                   shift3) {
    GGML_ASSERT(a->nb[0] == ggml_type_size(a->type));
    GGML_ASSERT(shift0 > -a->ne[0] && shift0 < a->ne[0]);
    GGML_ASSERT(shift1 > -a->ne[1] && shift1 < a->ne[1]);
    GGML_ASSERT(shift2 > -a->ne[2] && shift2 < a->ne[2]);
    GGML_ASSERT(shift3 > -a->ne[3] && shift3 < a->ne[3]);

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    ggml_set_op_params_i32(result, 0, shift0);
    ggml_set_op_params_i32(result, 1, shift1);
    ggml_set_op_params_i32(result, 2, shift2);
    ggml_set_op_params_i32(result, 3, shift3);

    result->op     = GGML_OP_ROLL;
    result->src[0] = a;

    return result;
}

// ggml_timestep_embedding

struct ggml_tensor * ggml_timestep_embedding(
        struct ggml_context * ctx,
        struct ggml_tensor  * timesteps,
        int                   dim,
        int                   max_period) {

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, timesteps->ne[0]);

    ggml_set_op_params_i32(result, 0, dim);
    ggml_set_op_params_i32(result, 1, max_period);

    result->op     = GGML_OP_TIMESTEP_EMBEDDING;
    result->src[0] = timesteps;

    return result;
}

// ggml_tri

struct ggml_tensor * ggml_tri(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    enum ggml_tri_type    type) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16);

    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(a->ne[0] == a->ne[1]);

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    ggml_set_op_params_i32(result, 0, type);

    result->op = GGML_OP_TRI;
    result->src[0] = a;

    return result;
}

// ggml_fill

static struct ggml_tensor * ggml_fill_impl(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    float                 c,
    bool                  inplace) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16 || a->type == GGML_TYPE_Q8_0 ||
                a->type == GGML_TYPE_I32); // I32: the value is truncated to an integer
    GGML_ASSERT(ggml_is_contiguous(a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params_f32(result, 0, c);

    result->op = GGML_OP_FILL;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_fill(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    float                 c) {
    return ggml_fill_impl(ctx, a, c, false);
}

struct ggml_tensor * ggml_fill_inplace(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    float                 c) {
    return ggml_fill_impl(ctx, a, c, true);
}

// ggml_argsort

struct ggml_tensor * ggml_argsort(
        struct ggml_context  * ctx,
        struct ggml_tensor   * a,
        enum ggml_sort_order   order) {
    GGML_ASSERT(a->ne[0] <= INT32_MAX);

    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_I32, GGML_MAX_DIMS, a->ne);

    ggml_set_op_params_i32(result, 0, (int32_t) order);

    result->op     = GGML_OP_ARGSORT;
    result->src[0] = a;

    return result;
}

// ggml_argsort_top_k

struct ggml_tensor * ggml_argsort_top_k(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   k) {
    GGML_ASSERT(a->ne[0] >= k);

    struct ggml_tensor * result = ggml_argsort(ctx, a, GGML_SORT_ORDER_DESC);

    result = ggml_view_4d(ctx, result,
                k, result->ne[1], result->ne[2], result->ne[3],
                   result->nb[1], result->nb[2], result->nb[3],
                0);

    return result;
}

// ggml_top_k

struct ggml_tensor * ggml_top_k(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   k) {
    GGML_ASSERT(a->ne[0] >= k);

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, k, a->ne[1], a->ne[2], a->ne[3]);

    result->op     = GGML_OP_TOP_K;
    result->src[0] = a;

    return result;
}

// ggml_lsa_block_select

struct ggml_tensor * ggml_lsa_block_select(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * cell_pos,
        struct ggml_tensor  * q_pos,
        int                   B,
        int                   window,
        int                   sinks,
        int                   kb,
        int                   shared) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 && cell_pos->type == GGML_TYPE_F32 && q_pos->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(a) && ggml_is_contiguous(cell_pos) && ggml_is_contiguous(q_pos));
    GGML_ASSERT(a->ne[2] == 1 && a->ne[3] == 1);
    GGML_ASSERT(B >= 1 && kb >= 1);
    GGML_ASSERT(ggml_nelements(cell_pos) == a->ne[0] || ggml_nelements(cell_pos) >= a->ne[0]*B); // one per block or per cell
    GGML_ASSERT(ggml_nelements(q_pos) == a->ne[1]);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a->ne[0], a->ne[1]);

    int32_t params[] = { B, window, sinks, kb, shared < 0 ? 0 : shared > 2 ? 2 : shared, 0, 0 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_LSA_BLOCK_SELECT;
    result->src[0] = a;
    result->src[1] = cell_pos;
    result->src[2] = q_pos;

    return result;
}

struct ggml_tensor * ggml_lsa_block_select_cells(
        struct ggml_context * ctx,
        struct ggml_tensor  * s,
        struct ggml_tensor  * mask,
        struct ggml_tensor  * cell_pos,
        struct ggml_tensor  * q_pos,
        int                   B,
        float                 tau,
        int                   window,
        int                   sinks,
        int                   kb,
        int                   shared) {
    GGML_ASSERT(s->type == GGML_TYPE_F32 && cell_pos->type == GGML_TYPE_F32 && q_pos->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(s) && ggml_is_contiguous(cell_pos) && ggml_is_contiguous(q_pos));
    GGML_ASSERT(s->ne[2] == 1 && s->ne[3] == 1);
    GGML_ASSERT(B >= 1 && kb >= 1);
    const int64_t nbs = (s->ne[0] + B - 1)/B;
    GGML_ASSERT(ggml_nelements(cell_pos) == nbs || ggml_nelements(cell_pos) >= s->ne[0]); // one per block or per cell
    GGML_ASSERT(ggml_nelements(q_pos) == s->ne[1]);
    if (mask) {
        GGML_ASSERT(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32);
        GGML_ASSERT(mask->ne[0] == s->ne[0] && mask->ne[1] >= s->ne[1] && mask->nb[0] == ggml_type_size(mask->type));
    }

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nbs, s->ne[1]);

    int32_t params[] = { B, window, sinks, kb, shared < 0 ? 0 : shared > 2 ? 2 : shared, 1, 0 };
    memcpy(&params[6], &tau, sizeof(float));
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_LSA_BLOCK_SELECT;
    result->src[0] = s;
    result->src[1] = cell_pos;
    result->src[2] = q_pos;
    result->src[3] = mask;

    return result;
}

struct ggml_tensor * ggml_lsa_block_select_sum(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * smx,
        struct ggml_tensor  * smn,
        struct ggml_tensor  * cell_pos,
        struct ggml_tensor  * q_pos,
        int                   nbs,
        int                   B,
        float                 tau,
        int                   sum_mode,
        int                   window,
        int                   sinks,
        int                   kb,
        int                   shared) {
    GGML_ASSERT(q->type == GGML_TYPE_F32 && ggml_is_contiguous(q) && q->ne[2] == 1 && q->ne[3] == 1);
    GGML_ASSERT(smx->type == GGML_TYPE_F16 && smn->type == GGML_TYPE_F16);
    GGML_ASSERT(smx->ne[0] == q->ne[0] && smn->ne[0] == q->ne[0] && smx->nb[0] == 2 && smn->nb[0] == 2);
    GGML_ASSERT(smx->nb[1] == smn->nb[1] && smx->ne[1] >= nbs && smn->ne[1] >= nbs);
    GGML_ASSERT(cell_pos->type == GGML_TYPE_F32 && q_pos->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(cell_pos) && ggml_is_contiguous(q_pos));
    GGML_ASSERT(B >= 1 && kb >= 1 && nbs >= 1 && (sum_mode == 1 || sum_mode == 2));
    GGML_ASSERT(ggml_nelements(cell_pos) == nbs || ggml_nelements(cell_pos) >= (int64_t) nbs*B);
    GGML_ASSERT(ggml_nelements(q_pos) == q->ne[1]);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nbs, q->ne[1]);

    int32_t params[] = { B, window, sinks, kb, shared < 0 ? 0 : shared > 2 ? 2 : shared, 2, 0, 1, sum_mode };
    memcpy(&params[6], &tau, sizeof(float));
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_LSA_BLOCK_SELECT;
    result->src[0] = q;
    result->src[1] = cell_pos;
    result->src[2] = q_pos;
    result->src[5] = smx;
    result->src[6] = smn;

    return result;
}

struct ggml_tensor * ggml_lsa_block_select_cells_gated(
        struct ggml_context * ctx,
        struct ggml_tensor  * s,
        struct ggml_tensor  * mask,
        struct ggml_tensor  * cell_pos,
        struct ggml_tensor  * q_pos,
        int                   B,
        float                 tau,
        int                   window,
        int                   sinks,
        int                   kb,
        struct ggml_tensor  * gate,
        int                   gate_div) {
    return ggml_lsa_block_select_cells_gated_ext(ctx, s, mask, cell_pos, q_pos, B, tau, window, sinks, kb, gate, gate_div, 0);
}

struct ggml_tensor * ggml_lsa_block_select_cells_gated_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * s,
        struct ggml_tensor  * mask,
        struct ggml_tensor  * cell_pos,
        struct ggml_tensor  * q_pos,
        int                   B,
        float                 tau,
        int                   window,
        int                   sinks,
        int                   kb,
        struct ggml_tensor  * gate,
        int                   gate_div,
        int                   shared) {
    struct ggml_tensor * result = ggml_lsa_block_select_cells(ctx, s, mask, cell_pos, q_pos, B, tau, window, sinks, kb, shared);
    GGML_ASSERT(gate && gate->type == GGML_TYPE_F32 && ggml_is_contiguous(gate) && gate_div >= 1);
    GGML_ASSERT(gate->ne[1] == s->ne[1] && gate->ne[2] == 1 && gate->ne[3] == 1);
    GGML_ASSERT(gate->ne[0]*gate_div >= result->ne[0]);
    ggml_set_op_params_i32(result, 7, gate_div);
    result->src[4] = gate;
    return result;
}

// ggml_depth_mix

struct ggml_tensor * ggml_depth_mix(
        struct ggml_context * ctx,
        struct ggml_tensor  * stack,
        struct ggml_tensor  * cur,
        struct ggml_tensor  * query,
        float                 eps,
        float                 scale) {
    GGML_ASSERT(cur->type == GGML_TYPE_F32 && query->type == GGML_TYPE_F32);
    GGML_ASSERT(cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));
    GGML_ASSERT(query->ne[0] == cur->ne[0] && query->ne[2] == 1 && query->ne[3] == 1 && cur->ne[2] == 1 && cur->ne[3] == 1);
    if (stack) {
        GGML_ASSERT(stack->type == GGML_TYPE_F32 && stack->nb[0] == sizeof(float) && stack->ne[3] == 1);
        GGML_ASSERT(stack->ne[0] == cur->ne[0] && stack->ne[2] == cur->ne[1]);
    }

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cur->ne[0], query->ne[1], cur->ne[1]);

    float params[2] = { eps, scale };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_DEPTH_MIX;
    result->src[0] = cur;
    result->src[1] = query;
    result->src[2] = stack;

    return result;
}

// ggml_loop_gate

struct ggml_tensor * ggml_loop_gate(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * m,
        struct ggml_tensor  * down,
        struct ggml_tensor  * gain,
        struct ggml_tensor  * forget,
        float                 eps) {
    const int64_t n = x->ne[0];
    const int64_t R = down->ne[1];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && m->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && m->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_are_same_shape(x, m) && x->ne[2] == 1 && x->ne[3] == 1);
    GGML_ASSERT(down->ne[0] == 2*n && gain->ne[0] == R && gain->ne[1] == n && ggml_are_same_shape(gain, forget));
    GGML_ASSERT(ggml_is_contiguous(down) && ggml_is_contiguous(gain) && ggml_is_contiguous(forget));
    GGML_ASSERT(gain->type == forget->type);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, x->ne[1]);

    ggml_set_op_params_f32(result, 0, eps);

    result->op     = GGML_OP_LOOP_GATE;
    result->src[0] = x;
    result->src[1] = m;
    result->src[2] = down;
    result->src[3] = gain;
    result->src[4] = forget;

    return result;
}

// ggml_lsa_unit_lse

struct ggml_tensor * ggml_lsa_unit_lse(
        struct ggml_context * ctx,
        struct ggml_tensor  * k,
        struct ggml_tensor  * q,
        struct ggml_tensor  * mask,
        int                   F,
        float                 tau) {
    GGML_ASSERT(k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32 || (k->type == GGML_TYPE_Q8_0 && k->ne[0] % 32 == 0));
    GGML_ASSERT(q->type == GGML_TYPE_F32 && ggml_is_contiguous(q));
    GGML_ASSERT(k->ne[0] == q->ne[0] && k->nb[0] == ggml_type_size(k->type) && k->ne[2] == 1 && k->ne[3] == 1);
    GGML_ASSERT(q->ne[2] == 1 && q->ne[3] == 1);
    GGML_ASSERT(F >= 1 && F <= 128 && (F & (F - 1)) == 0 && k->ne[1] % F == 0);
    if (mask) {
        GGML_ASSERT(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32);
        GGML_ASSERT(mask->ne[0] == k->ne[1] && mask->ne[1] >= q->ne[1] && mask->nb[0] == ggml_type_size(mask->type));
    }

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k->ne[1]/F, q->ne[1]);

    int32_t params[2] = { F, 0 };
    memcpy(&params[1], &tau, sizeof(float));
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_LSA_UNIT_LSE;
    result->src[0] = k;
    result->src[1] = q;
    result->src[2] = mask;

    return result;
}

// ggml_lsa_r2_mass

struct ggml_tensor * ggml_lsa_r2_mass(
        struct ggml_context * ctx,
        struct ggml_tensor  * k,
        struct ggml_tensor  * q,
        struct ggml_tensor  * msk,
        int                   n_head_kv,
        float                 scale) {
    GGML_ASSERT(k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(q->type == GGML_TYPE_F32 && ggml_is_contiguous(q));
    GGML_ASSERT(msk->type == GGML_TYPE_F32 && ggml_is_contiguous(msk));
    GGML_ASSERT(n_head_kv > 0 && q->ne[1] % n_head_kv == 0);
    GGML_ASSERT(k->ne[0] == q->ne[0]*n_head_kv && k->nb[0] == ggml_type_size(k->type) && k->ne[2] == 1 && k->ne[3] == 1);
    GGML_ASSERT(q->ne[3] == 1);
    GGML_ASSERT(msk->ne[0] == k->ne[1] && msk->ne[1] == q->ne[2] && msk->ne[2] == 1 && msk->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, msk->ne[0], q->ne[2]);

    int32_t params[5] = { n_head_kv, 0, 0, 0, 0 };
    memcpy(&params[1], &scale, sizeof(float));
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_LSA_R2_MASS;
    result->src[0] = k;
    result->src[1] = q;
    result->src[2] = msk;

    return result;
}

// ggml_lsa_r2_mass_sj

struct ggml_tensor * ggml_lsa_r2_mass_sj(
        struct ggml_context * ctx,
        struct ggml_tensor  * k_ring,
        struct ggml_tensor  * q,
        struct ggml_tensor  * msk,
        struct ggml_tensor  * body,
        struct ggml_tensor  * desc,
        int                   n_head_kv,
        float                 scale,
        int                   bits_k,
        int                   bits_v,
        int                   rot_group) {
    GGML_ASSERT(k_ring->type == GGML_TYPE_F16 || k_ring->type == GGML_TYPE_Q8_0 || k_ring->type == GGML_TYPE_TQ6_0);
    GGML_ASSERT(q->type == GGML_TYPE_F32 && ggml_is_contiguous(q) && q->ne[3] == 1);
    GGML_ASSERT(msk->type == GGML_TYPE_F32 && ggml_is_contiguous(msk) && msk->ne[2] == 1 && msk->ne[3] == 1);
    GGML_ASSERT(body != NULL && desc != NULL && desc->type == GGML_TYPE_I32 && desc->ne[0] >= GGML_SJKVARN_DESC_N_ENTRIES);
    GGML_ASSERT(n_head_kv > 0 && q->ne[1] % n_head_kv == 0);
    GGML_ASSERT(k_ring->ne[0] == q->ne[0] && k_ring->ne[2] == n_head_kv && k_ring->ne[3] == 1);
    GGML_ASSERT(msk->ne[1] == q->ne[2] && (rot_group == 0 || rot_group == 256));

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, msk->ne[0], q->ne[2]);

    int32_t params[5] = {
        n_head_kv,
        0,
        (bits_k << 8) | (bits_v & 0xff),
        ggml_get_op_params_i32(body, 7),
        rot_group
    };
    memcpy(&params[1], &scale, sizeof(float));
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_LSA_R2_MASS;
    result->src[0] = k_ring;
    result->src[1] = q;
    result->src[2] = msk;
    result->src[3] = body;
    result->src[4] = desc;

    return result;
}

// ggml_moe_og_slots (fork ONEGRAPH)

struct ggml_tensor * ggml_moe_og_slots(
        struct ggml_context * ctx,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * map,
        struct ggml_tensor  * ctrl,
        void                * ring,
        int                   row,
        int                   layer,
        int                   n_slots,
        int                   n_used,
        int                   timeout_ms) {
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && ggml_nelements(ids) <= GGML_MOE_OG_RECORD_IDS);
    GGML_ASSERT(map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && row >= 0 && row < map->ne[1]);
    GGML_ASSERT(ggml_nbytes(ctrl) >= 64 && ring != NULL && n_slots > 0 && n_used > 0);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, ggml_nelements(ids));

    int32_t params[8] = { row, layer, n_slots, n_used, timeout_ms, 0, 0, 0 };
    const int64_t ring_i = (int64_t) (intptr_t) ring;
    memcpy(params + 6, &ring_i, sizeof(ring_i));
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_MOE_OG_SLOTS;
    result->src[0] = ids;
    result->src[1] = map;
    result->src[2] = ctrl;

    return result;
}

struct ggml_tensor * ggml_moe_og_slots_skip(
        struct ggml_context * ctx,
        struct ggml_tensor  * slots,
        struct ggml_tensor  * weights,
        float                 budget,
        int                   rank_floor) {
    GGML_UNUSED(ctx);
    GGML_ASSERT(slots->op == GGML_OP_MOE_OG_SLOTS && slots->src[3] == NULL);
    const int32_t n_used = ((const int32_t *) slots->op_params)[3];
    GGML_ASSERT(isfinite(budget) && budget > 0.0f && rank_floor >= 1 && n_used > 0 && ggml_nelements(slots->src[0]) % n_used == 0);
    GGML_ASSERT(weights->type == GGML_TYPE_F32 && ggml_is_contiguous(weights) && ggml_nelements(weights) == ggml_nelements(slots->src[0]));
    int32_t bits;
    memcpy(&bits, &budget, sizeof(bits));
    // op_params[8] is reserved for the bank-order flag and [9] for EXACT_VERIFY metadata; store skip params at [10..11]
    ((int32_t *) slots->op_params)[10] = bits;
    ((int32_t *) slots->op_params)[11] = rank_floor;
    slots->src[3] = weights;
    return slots;
}

// ggml_lsa_prefetch

struct ggml_tensor * ggml_lsa_prefetch(
        struct ggml_context * ctx,
        struct ggml_tensor  * desc,
        struct ggml_tensor  * body,
        struct ggml_tensor  * units,
        int                   unit,
        int                   flags,
        int                   src) {
    GGML_ASSERT(desc->type == GGML_TYPE_I32 && ggml_is_contiguous(desc));
    GGML_ASSERT(src >= 0 && src < GGML_LSA_PREFETCH_SOURCES);
    GGML_ASSERT((flags & ~(GGML_LSA_PREFETCH_UNITS | GGML_LSA_PREFETCH_PREV | GGML_LSA_PREFETCH_PROTECT_PREV)) == 0);
    GGML_ASSERT(((flags & GGML_LSA_PREFETCH_UNITS) != 0) == (units != NULL));
    if (units) {
        GGML_ASSERT(units->type == GGML_TYPE_F32 && ggml_is_contiguous(units) && units->ne[2] == 1 && units->ne[3] == 1);
        GGML_ASSERT(unit >= 1 && unit <= 128 && (unit & (unit - 1)) == 0);
    }

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    int32_t params[3] = { unit, flags, src };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_LSA_PREFETCH;
    result->src[0] = desc;
    result->src[1] = body;
    result->src[2] = units;

    return result;
}

// ggml_lsa_comp_merge

struct ggml_tensor * ggml_lsa_comp_merge(
        struct ggml_context * ctx,
        struct ggml_tensor  * o_kept,
        struct ggml_tensor  * lse,
        struct ggml_tensor  * q,
        struct ggml_tensor  * kmv,
        struct ggml_tensor  * vmv,
        struct ggml_tensor  * nd,
        int                   H_kv,
        float                 scale,
        float                 bias) {
    GGML_ASSERT(o_kept->type == GGML_TYPE_F32 && lse->type == GGML_TYPE_F32 && q->type == GGML_TYPE_F32 &&
                nd->type == GGML_TYPE_F32 &&
                (kmv->type == GGML_TYPE_F16 || kmv->type == GGML_TYPE_Q8_0) && vmv->type == kmv->type);
    const int64_t D = q->ne[0], H = q->ne[1], T = q->ne[2], nbs = nd->ne[0];
    GGML_ASSERT(H_kv >= 1 && H % H_kv == 0 && q->ne[3] == 1);
    GGML_ASSERT(kmv->ne[0] == D*H_kv && vmv->ne[0] % H_kv == 0);
    const int64_t Dv = vmv->ne[0]/H_kv;
    GGML_ASSERT(D % ggml_blck_size(kmv->type) == 0 && Dv % ggml_blck_size(vmv->type) == 0);
    GGML_ASSERT(kmv->ne[1] >= nbs && vmv->ne[1] >= nbs && nd->ne[1] == T && ggml_nrows(nd) == T);
    GGML_ASSERT(o_kept->ne[0] == Dv*H && ggml_nrows(o_kept) == T && ggml_nelements(lse) == H*T && lse->ne[0] == H);
    GGML_ASSERT(q->nb[0] == sizeof(float) && o_kept->nb[0] == sizeof(float) && nd->nb[0] == sizeof(float) &&
                kmv->nb[0] == ggml_type_size(kmv->type) && vmv->nb[0] == ggml_type_size(vmv->type) && ggml_is_contiguous(lse));

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Dv*H, T);

    int32_t params[3] = { H_kv, 0, 0 };
    memcpy(&params[1], &scale, sizeof(float));
    memcpy(&params[2], &bias,  sizeof(float));
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_LSA_COMP_MERGE;
    result->src[0] = o_kept;
    result->src[1] = lse;
    result->src[2] = q;
    result->src[3] = kmv;
    result->src[4] = vmv;
    result->src[5] = nd;

    return result;
}

// ggml_arange

struct ggml_tensor * ggml_arange(
        struct ggml_context * ctx,
        float                 start,
        float                 stop,
        float                 step) {
    GGML_ASSERT(stop > start);

    const int64_t steps = (int64_t) ceilf((stop - start) / step);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, steps);

    ggml_set_op_params_f32(result, 0, start);
    ggml_set_op_params_f32(result, 1, stop);
    ggml_set_op_params_f32(result, 2, step);

    result->op = GGML_OP_ARANGE;

    return result;
}

// ggml_flash_attn_ext

bool ggml_flash_attn_ext_mask_packed(const struct ggml_tensor * mask) {
    return mask != NULL && mask->type == GGML_TYPE_I32;
}

static struct ggml_tensor * ggml_flash_attn_ext_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * mask,
        struct ggml_tensor  * kv_rows,
        float                 scale,
        float                 max_bias,
        float                 logit_softcap) {
    const bool ragged_planes = !kv_rows && q->ne[3] == 1 && k->ne[3] > 1 && k->ne[3] == v->ne[3];
    if (ragged_planes) {
        // ragged multi-stream window attention: Q rows are packed stream-major on ne[1], each group selects one K/V plane on ne[3]
        GGML_ASSERT(k->ne[0] == q->ne[0] && q->ne[2] % k->ne[2] == 0);
    } else {
        GGML_ASSERT(ggml_can_mul_mat(k, q));
    }
    // TODO: check if vT can be multiplied by (k*qT)

    if (kv_rows) {
        // k and v are shared by all q slices, kv_rows picks the rows of each slice
        GGML_ASSERT((mask == NULL || mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_I32) &&
                "kv_rows (ggml_flash_attn_ext_rows) requires a NULL, F16, or packed I32 mask");
        GGML_ASSERT(!mask || mask->ne[0]*(mask->type == GGML_TYPE_I32 ? 32 : 1) == kv_rows->ne[0]);
        GGML_ASSERT(kv_rows->type == GGML_TYPE_I32 && ggml_is_contiguous(kv_rows));
        GGML_ASSERT(kv_rows->ne[1] == q->ne[3] && kv_rows->ne[2] == 1 && kv_rows->ne[3] == 1);
        GGML_ASSERT(k->ne[3] == 1);
        GGML_ASSERT(v->ne[3] == 1);
    } else if (!ragged_planes) {
        GGML_ASSERT(q->ne[3] == k->ne[3]);
        GGML_ASSERT(q->ne[3] == v->ne[3]);
    }

    // KQPOS (ggml-fa-kqpos.h): a position descriptor instead of a mask table; views of one are not allowed
    const bool kqpos = ggml_kqpos_input_is(mask);
    GGML_ASSERT(!(mask && mask->view_src && ggml_kqpos_input_is(mask->view_src)) && "KQPOS: no views of a position mask");
    if (kqpos) {
        GGML_ASSERT(!kv_rows && !ragged_planes && max_bias == 0.0f && ggml_is_contiguous(mask) &&
                mask->op_params[0] == k->ne[1] && mask->ne[1] == 1 && mask->ne[2] == 1 && mask->ne[3] == 1 &&
                mask->ne[0] >= ggml_kqpos_ints(k->ne[1], q->ne[1], 1));
    } else if (mask) {
        GGML_ASSERT(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_I32 || mask->type == GGML_TYPE_I64);
        GGML_ASSERT(mask->type != GGML_TYPE_I64 || (mask->ne[0] == 1 && mask->ne[1] >= q->ne[1] && mask->ne[2] == 1 && max_bias == 0.0f));
        if (ggml_flash_attn_ext_mask_packed(mask)) {
            // the width is checked against the K rows only for a plain cache: an SJ-KVaRN K view spans the whole sink +
            // ring, the node attends n_kv_pad positions and ggml_flash_attn_ext_set_sj_kvarn checks the mask against that
            GGML_ASSERT(mask->ne[1] >= q->ne[1] && max_bias == 0.0f);
        }
        // rows may be strided (the CPU and CUDA kernels index the mask by nb[1..3])
        GGML_ASSERT(ggml_is_contiguous_rows(mask));
        //GGML_ASSERT(ggml_can_repeat_rows(mask, qk));

        GGML_ASSERT(q->ne[2] % mask->ne[2] == 0);
        GGML_ASSERT(q->ne[3] % mask->ne[3] == 0);
    }

    if (max_bias > 0.0f) {
        GGML_ASSERT(mask && mask->type == GGML_TYPE_F16);
    }

    // permute(0, 2, 1, 3)
    int64_t ne[4] = { v->ne[0], q->ne[2], q->ne[1], q->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    float params[] = { scale, max_bias, logit_softcap };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_FLASH_ATTN_EXT;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = mask;
    // kv_rows: src[9] here (upstream uses src[5], taken by SJ-KVaRN)
    result->src[9] = kv_rows;
    if (kqpos) {
        result->op_params[GGML_FA_KQPOS_PARAM] |= GGML_FA_KQPOS_BIT;
    }

    return result;
}

struct ggml_tensor * ggml_flash_attn_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * mask,
        float                 scale,
        float                 max_bias,
        float                 logit_softcap) {
    return ggml_flash_attn_ext_impl(ctx, q, k, v, mask, NULL, scale, max_bias, logit_softcap);
}

struct ggml_tensor * ggml_flash_attn_ext_rows(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * mask,
        struct ggml_tensor  * kv_rows,
        float                 scale,
        float                 max_bias,
        float                 logit_softcap) {
    return ggml_flash_attn_ext_impl(ctx, q, k, v, mask, kv_rows, scale, max_bias, logit_softcap);
}


enum ggml_prec ggml_flash_attn_ext_get_prec(
        const struct ggml_tensor * a) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);

    const int32_t prec_i32 = ggml_get_op_params_i32(a, 3);

    return (enum ggml_prec) prec_i32;
}

void ggml_flash_attn_ext_set_n_kv_max(
        struct ggml_tensor * a,
        int32_t              n_kv_max) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT(n_kv_max >= 0);
    GGML_ASSERT(n_kv_max == 0 || ggml_flash_attn_ext_get_kv_rows(a) == NULL);

    ggml_set_op_params_i32(a, 4, n_kv_max);
}

void ggml_flash_attn_ext_set_kv_rows_counts(
        struct ggml_tensor * a,
        struct ggml_tensor * counts) {
    GGML_ASSERT(a && a->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT(ggml_flash_attn_ext_get_kv_rows(a) != NULL);
    GGML_ASSERT(ggml_get_op_params_i32(a, 4) == 0);
    GGML_ASSERT(!ggml_flash_attn_ext_is_inkrel(a) && !ggml_flash_attn_ext_get_lsa_vk(a));
    GGML_ASSERT(a->src[8] == NULL);
    GGML_ASSERT(counts && counts->type == GGML_TYPE_I32 && ggml_is_contiguous(counts));
    GGML_ASSERT(ggml_nelements(counts) == a->src[0]->ne[3]);
    a->src[8] = counts;
}

struct ggml_tensor * ggml_flash_attn_ext_get_kv_rows_counts(
        const struct ggml_tensor * a) {
    if (!a || a->op != GGML_OP_FLASH_ATTN_EXT || ggml_flash_attn_ext_get_kv_rows(a) == NULL ||
            ggml_flash_attn_ext_is_inkrel(a) || ggml_flash_attn_ext_get_lsa_vk(a)) {
        return NULL;
    }
    return a->src[8] != NULL && a->src[8]->type == GGML_TYPE_I32 ? a->src[8] : NULL;
}

void ggml_flash_attn_ext_set_sinks(
        struct ggml_tensor * a,
        struct ggml_tensor * sinks) {
    if (!sinks) {
        a->src[4] = NULL;
        return;
    }

    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT(a->src[0]->ne[2] == sinks->ne[0]);
    GGML_ASSERT(sinks->type == GGML_TYPE_F32);

    a->src[4] = sinks;
}

void ggml_flash_attn_ext_set_sj_kvarn(
        struct ggml_tensor * a,
        struct ggml_tensor * body,
        struct ggml_tensor * desc,
        int32_t              bits_k,
        int32_t              bits_v,
        int32_t              n_kv_pad) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT(a->src[3] == NULL || a->src[3]->type == GGML_TYPE_F16 || a->src[3]->type == GGML_TYPE_I32); // standard FA mask convention (F16 or packed)
    GGML_ASSERT((a->src[1]->type == GGML_TYPE_F16 || a->src[1]->type == GGML_TYPE_Q8_0 || a->src[1]->type == GGML_TYPE_TQ6_0) && a->src[1]->type == a->src[2]->type);
    GGML_ASSERT(body->type == GGML_TYPE_I8 && ggml_is_contiguous(body));
    GGML_ASSERT(desc->type == GGML_TYPE_I32 && ggml_nelements(desc) >= GGML_SJKVARN_DESC_N_ENTRIES);
    GGML_ASSERT(bits_k >= 2 && bits_k <= 8 && bits_v >= 2 && bits_v <= 8);
    GGML_ASSERT(n_kv_pad > 0 && n_kv_pad % 64 == 0);
    {
        const struct ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(a);
        GGML_ASSERT(kv_rows == NULL || (bits_k == 4 && bits_v == 4 &&
                ggml_get_op_params_i32(body, 7) != GGML_TYPE_TURBO4_0 && ggml_get_op_params_i32(body, 7) != GGML_TYPE_I16));
        if (a->src[3]) {
            const int64_t mask_width = a->src[3]->ne[0]*(a->src[3]->type == GGML_TYPE_I32 ? 32 : 1);
            GGML_ASSERT(mask_width >= (kv_rows ? kv_rows->ne[0] : n_kv_pad));
        }
    }

    ggml_set_op_params_i32(a, 7, ggml_get_op_params_i32(body, 7));
    a->src[5] = body;
    a->src[6] = desc;
    ggml_set_op_params_i32(a, 5, (bits_k << 8) | bits_v);
    ggml_set_op_params_i32(a, 6, n_kv_pad);
}

bool ggml_flash_attn_ext_is_sj_kvarn(const struct ggml_tensor * a) {
    return a->op == GGML_OP_FLASH_ATTN_EXT && a->src[6] != NULL;
}

#define GGML_LSA_VK_PARAM 10

// Interleaved across slots {13, 9, 11, 14} so slots 13 (u0|u2<<16) and 9 (u1|u3<<16) are always non-zero for S >= 2.
static const int GGML_SJKVARN_MS_PARAMS[4] = { 13, 9, 11, 14 };
static const int GGML_SJKVARN_MS_LO[4]     = {  0, 1,  4,  5 };
static const int GGML_SJKVARN_MS_HI[4]     = {  2, 3,  6,  7 };

void ggml_flash_attn_ext_set_sj_kvarn_streams(
        struct ggml_tensor * a,
        const int32_t      * n_kv_streams,
        int32_t              n_streams) {
    GGML_ASSERT(ggml_flash_attn_ext_is_sj_kvarn(a));
    GGML_ASSERT(a->src[7] == NULL && a->src[8] == NULL && ggml_get_op_params_i32(a, GGML_LSA_VK_PARAM) == 0);
    for (int k = 0; k < 4; ++k) {
        GGML_ASSERT(ggml_get_op_params_i32(a, GGML_SJKVARN_MS_PARAMS[k]) == 0 &&
                    "FLASH_ATTN_EXT multi-stream op_params slot already in use");
    }
    GGML_ASSERT(n_streams >= 2 && n_streams <= GGML_SJKVARN_MAX_STREAMS);
    GGML_ASSERT(n_kv_streams != NULL);
    GGML_ASSERT(a->src[0]->ne[3] == n_streams && a->src[1]->ne[3] == n_streams && a->src[2]->ne[3] == n_streams);
    GGML_ASSERT(a->src[3] == NULL || a->src[3]->ne[3] == n_streams);
    GGML_ASSERT(a->src[6]->ne[1] == n_streams && a->src[6]->ne[2] == 1 && a->src[6]->ne[3] == 1);

    const int32_t n_kv_pad = ggml_get_op_params_i32(a, 6);
    uint16_t units[GGML_SJKVARN_MAX_STREAMS] = { 0 };
    int32_t max_nkv = 0;
    for (int32_t s = 0; s < n_streams; ++s) {
        const int32_t n_kv = n_kv_streams[s];
        GGML_ASSERT(n_kv > 0 && n_kv % 64 == 0);
        const int32_t u = n_kv / 64;
        GGML_ASSERT(u >= 1 && u <= 65535);
        units[s] = (uint16_t) u;
        if (n_kv > max_nkv) {
            max_nkv = n_kv;
        }
    }
    GGML_ASSERT(n_kv_pad >= max_nkv);

    for (int k = 0; k < 4; ++k) {
        const uint32_t w = (uint32_t) units[GGML_SJKVARN_MS_LO[k]] |
                           ((uint32_t) units[GGML_SJKVARN_MS_HI[k]] << 16);
        ggml_set_op_params_i32(a, GGML_SJKVARN_MS_PARAMS[k], (int32_t) w);
    }
}

int32_t ggml_flash_attn_ext_get_sj_kvarn_streams(
        const struct ggml_tensor * a,
        int32_t                  * n_kv_streams,
        int32_t                    max_streams) {
    if (!ggml_flash_attn_ext_is_sj_kvarn(a)) {
        return 0;
    }
    if (a->src[7] != NULL || a->src[8] != NULL || ggml_get_op_params_i32(a, GGML_LSA_VK_PARAM) != 0) {
        return 0;
    }
    const int64_t ns = a->src[0]->ne[3];
    if (ns < 2 || ns > GGML_SJKVARN_MAX_STREAMS) {
        return 0;
    }
    uint16_t units[GGML_SJKVARN_MAX_STREAMS];
    for (int k = 0; k < 4; ++k) {
        const uint32_t w = (uint32_t) ggml_get_op_params_i32(a, GGML_SJKVARN_MS_PARAMS[k]);
        units[GGML_SJKVARN_MS_LO[k]] = (uint16_t) (w & 0xFFFFu);
        units[GGML_SJKVARN_MS_HI[k]] = (uint16_t) (w >> 16);
    }
    for (int32_t s = 0; s < GGML_SJKVARN_MAX_STREAMS; ++s) {
        if (s < ns ? units[s] == 0 : units[s] != 0) {
            return 0;
        }
    }
    if (n_kv_streams != NULL) {
        const int32_t n_copy = (int32_t) ns < max_streams ? (int32_t) ns : max_streams;
        for (int32_t s = 0; s < n_copy; ++s) {
            n_kv_streams[s] = (int32_t) units[s] * 64;
        }
    }
    return (int32_t) ns;
}

void ggml_flash_attn_ext_set_lse(struct ggml_tensor * a, struct ggml_tensor * lse) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT(ggml_get_op_params_i32(a, GGML_LSA_VK_PARAM) == 0);
    GGML_ASSERT(lse->type == GGML_TYPE_F32 && ggml_is_contiguous(lse));
    GGML_ASSERT(a->src[9] == NULL); // src[9] is free: no kv_rows (ggml_flash_attn_ext_rows) on an LSE node
    GGML_ASSERT(lse->ne[0] == a->src[0]->ne[2] && lse->ne[1] == a->src[0]->ne[1] && lse->ne[2] == a->src[0]->ne[3] && lse->ne[3] == 1);
    a->src[9] = lse;
}

void ggml_flash_attn_ext_set_lsa_blocks(struct ggml_tensor * a, struct ggml_tensor * sel, int32_t block) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT && a->src[8] == NULL);
    GGML_ASSERT(sel->type == GGML_TYPE_F32 && ggml_is_contiguous(sel) && ggml_nelements(sel) == sel->ne[0] && sel->ne[0] >= 1);
    GGML_ASSERT(block >= 1 && (block & (block - 1)) == 0); // any power of 2: the kernels resolve the pick per position
    GGML_ASSERT(a->src[3] != NULL && a->src[3]->type == GGML_TYPE_F16);
    a->src[8] = sel;
    ggml_set_op_params_i32(a, 9, block);
}

static void ggml_flash_attn_ext_set_lsa_vk_impl(struct ggml_tensor * a, struct ggml_tensor * ndsel, int32_t block,
        int32_t n_vk, struct ggml_tensor * km, struct ggml_tensor * vm, float bias) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT && a->src[7] == NULL && a->src[8] == NULL && a->src[9] == NULL);
    GGML_ASSERT(ggml_flash_attn_ext_is_sj_kvarn(a));
    const struct ggml_tensor * q = a->src[0];
    const struct ggml_tensor * k = a->src[1];
    GGML_ASSERT(ndsel->type == GGML_TYPE_F32 && ggml_is_contiguous(ndsel) && ndsel->ne[0] >= 1 && ndsel->ne[1] == q->ne[1] &&
                ndsel->ne[2] == 1 && ndsel->ne[3] == 1);
    // block = mean block (n_vk == 0, >= 16) or the unit of the pick after the means (n_vk > 0, any power of 2)
    GGML_ASSERT(block >= (n_vk > 0 ? 1 : 16) && (block & (block - 1)) == 0);
    GGML_ASSERT(n_vk >= 0 && n_vk < ndsel->ne[0]); // n_vk > 0: means [0, n_vk), unit pick after them
    const int64_t nm = n_vk > 0 ? n_vk : ndsel->ne[0];
    GGML_ASSERT(a->src[3] != NULL && a->src[3]->type == GGML_TYPE_F16 && q->ne[3] == 1);
    for (int i = 0; i < 2; ++i) {
        const struct ggml_tensor * m = i == 0 ? km : vm;
        const int64_t d = i == 0 ? q->ne[0] : a->src[2]->ne[0];
        GGML_ASSERT(m->type == GGML_TYPE_F16 && m->ne[0] == d*k->ne[2] && m->ne[1] >= nm && m->nb[0] == sizeof(ggml_fp16_t) &&
                    m->ne[2] == 1 && m->ne[3] == 1);
    }
    float softcap;
    memcpy(&softcap, (const float *) a->op_params + 2, sizeof(float));
    GGML_ASSERT(softcap == 0.0f);
    a->src[7] = km;
    a->src[8] = ndsel;
    a->src[9] = vm;
    ggml_set_op_params_i32(a, 9, block);
    ggml_set_op_params_i32(a, GGML_LSA_VK_PARAM, 1);
    ggml_set_op_params_f32(a, GGML_LSA_VK_PARAM + 1, bias);
    ggml_set_op_params_i32(a, GGML_LSA_VK_PARAM + 2, n_vk);
}

void ggml_flash_attn_ext_set_lsa_vk(struct ggml_tensor * a, struct ggml_tensor * ndsel, int32_t block,
        struct ggml_tensor * km, struct ggml_tensor * vm, float bias) {
    ggml_flash_attn_ext_set_lsa_vk_impl(a, ndsel, block, 0, km, vm, bias);
}

void ggml_flash_attn_ext_set_lsa_vk_units(struct ggml_tensor * a, struct ggml_tensor * ndsel, int32_t unit,
        int32_t n_vk, struct ggml_tensor * km, struct ggml_tensor * vm, float bias) {
    GGML_ASSERT(n_vk >= 1);
    ggml_flash_attn_ext_set_lsa_vk_impl(a, ndsel, unit, n_vk, km, vm, bias);
}

int32_t ggml_flash_attn_ext_get_lsa_sel_off(const struct ggml_tensor * a) {
    return ggml_flash_attn_ext_get_lsa_vk(a) ? ggml_get_op_params_i32(a, GGML_LSA_VK_PARAM + 2) : 0;
}

int32_t ggml_flash_attn_ext_get_lsa_vk_n(const struct ggml_tensor * a) {
    if (!ggml_flash_attn_ext_get_lsa_vk(a)) {
        return 0;
    }
    const int32_t off = ggml_flash_attn_ext_get_lsa_sel_off(a);
    return off > 0 ? off : (int32_t) a->src[8]->ne[0];
}

bool ggml_flash_attn_ext_get_lsa_vk(const struct ggml_tensor * a) {
    return a->op == GGML_OP_FLASH_ATTN_EXT && ggml_get_op_params_i32(a, GGML_LSA_VK_PARAM) != 0;
}

struct ggml_tensor * ggml_flash_attn_ext_get_lse(const struct ggml_tensor * a) {
    return ggml_flash_attn_ext_get_lsa_vk(a) || ggml_flash_attn_ext_get_kv_rows(a) ? NULL : a->src[9];
}

// FLASH_ATTN_EXT src[9] has three users in this tree: upstream kv_rows (I32 row lists, ggml_flash_attn_ext_rows), the
// LSA LSE output (F32, ggml_flash_attn_ext_set_lse) and the LSA virtual-key V means (F16, ggml_flash_attn_ext_set_lsa_vk).
// Each setter asserts src[9] is free and fixes the type, so the type tells them apart.
struct ggml_tensor * ggml_flash_attn_ext_get_kv_rows(const struct ggml_tensor * a) {
    return a->op == GGML_OP_FLASH_ATTN_EXT && a->src[9] != NULL && a->src[9]->type == GGML_TYPE_I32 ? a->src[9] : NULL;
}

struct ggml_tensor * ggml_flash_attn_ext_get_lsa_vk_vm(const struct ggml_tensor * a) {
    return ggml_flash_attn_ext_get_lsa_vk(a) ? a->src[9] : NULL;
}

bool ggml_flash_attn_ext_uses_src9(const struct ggml_tensor * a) {
    return a->op == GGML_OP_FLASH_ATTN_EXT && a->src[9] != NULL;
}

int32_t ggml_flash_attn_ext_get_lsa_block(const struct ggml_tensor * a) {
    return a->op == GGML_OP_FLASH_ATTN_EXT && a->src[8] != NULL && a->src[8]->type == GGML_TYPE_F32 ?
        ggml_get_op_params_i32(a, 9) : 0;
}

void ggml_flash_attn_ext_set_lsa_spec_recall(struct ggml_tensor * a, struct ggml_tensor * sel) {
    GGML_ASSERT(ggml_flash_attn_ext_is_sj_kvarn(a) && a->src[8] == NULL);
    GGML_ASSERT(ggml_get_op_params_i32(a, 9) == 0 && !ggml_flash_attn_ext_get_lsa_vk(a));
    GGML_ASSERT(sel->type == GGML_TYPE_F32 && ggml_is_contiguous(sel) &&
            sel->ne[1] == a->src[0]->ne[1] && sel->ne[2] == 3 && sel->ne[3] == 4);
    a->src[8] = sel;
    ggml_set_op_params_i32(a, 14, 1);
}

struct ggml_tensor * ggml_flash_attn_ext_get_lsa_spec_recall(const struct ggml_tensor * a) {
    return a->op == GGML_OP_FLASH_ATTN_EXT && ggml_get_op_params_i32(a, 14) == 1 ? a->src[8] : NULL;
}

// op_params[12]: free on FA nodes (13/9/11/14 = interleaved multi-stream SJ-KVaRN n_kv_s/64 when ne[3] > 1 and
// src[8] == NULL, with slots 13 and 9 always non-zero for S >= 2; otherwise 9 = LSA block, 11 = LSA VK bias,
// 13 = INK SJ D128, 14/15 = INKREL / INKSJ markers and LSA recall)
#define GGML_FA_ROW_GROUPS_PARAM 12

void ggml_flash_attn_ext_set_row_groups(struct ggml_tensor * a, uint32_t groups) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT(groups == 0 || ((groups & 1u) && a->src[0]->ne[1] <= 32));
    ggml_set_op_params_i32(a, GGML_FA_ROW_GROUPS_PARAM, (int32_t) groups);
}

uint32_t ggml_flash_attn_ext_get_row_groups(const struct ggml_tensor * a) {
    return a->op == GGML_OP_FLASH_ATTN_EXT ? (uint32_t) ggml_get_op_params_i32(a, GGML_FA_ROW_GROUPS_PARAM) : 0u;
}

#define GGML_SJKVARN_ROT_PARAM 8

void ggml_flash_attn_ext_set_sj_kvarn_rot(struct ggml_tensor * a, int32_t group) {
    GGML_ASSERT(ggml_flash_attn_ext_is_sj_kvarn(a));
    GGML_ASSERT(group == 0 || (group == 256 && (a->src[0]->ne[0] == 256 || a->src[0]->ne[0] == 512) && a->src[2]->ne[0] == a->src[0]->ne[0]));
    GGML_ASSERT(group == 0 || ggml_get_op_params_i32(a, 7) != GGML_TYPE_TURBO4_0); // grouped signed basis: unfused only
    ggml_set_op_params_i32(a, GGML_SJKVARN_ROT_PARAM, group);
}

int32_t ggml_flash_attn_ext_get_sj_kvarn_rot(const struct ggml_tensor * a) {
    return ggml_flash_attn_ext_is_sj_kvarn(a) ? ggml_get_op_params_i32(a, GGML_SJKVARN_ROT_PARAM) : 0;
}

#ifndef GGML_SJKVARN_FUSED_ROT_DEFAULT
#define GGML_SJKVARN_FUSED_ROT_DEFAULT 1
#endif

int ggml_sj_kvarn_vcenter_flags(void) {
    static int flags = -1;
    if (flags < 0) {
        const char * e = getenv("GGML_SJKVARN_VCENTER");
        flags = e != NULL && atoi(e) != 0 ? 1 : 0;
    }
    return flags;
}

bool ggml_sj_kvarn_fused_rot_enabled(void) {
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = getenv("GGML_SJKVARN_FUSED_ROT");
        enabled = e != NULL ? (atoi(e) != 0) : (GGML_SJKVARN_FUSED_ROT_DEFAULT != 0);
    }
    return enabled != 0;
}

// ggml_sj_kvarn_seal

size_t ggml_sj_kvarn_rec_bytes(int32_t D, int32_t G, int32_t bits_k, int32_t bits_v) {
    const size_t payload = (size_t) G * D * bits_k / 8 + (size_t) G * D * bits_v / 8;
    const size_t meta    = 2 * (3 * (size_t) D + 3 * (size_t) G);
    return payload + meta;
}

static struct ggml_tensor * ggml_sj_kvarn_seal_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * dst,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * desc,
        int32_t               D,
        int32_t               G,
        int32_t               bits_k,
        int32_t               bits_v,
        int32_t               iters,
        int32_t               n_groups_max) {
    GGML_ASSERT((k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_TQ6_0) && k->type == v->type);
    GGML_ASSERT(dst->type == GGML_TYPE_I8 && ggml_is_contiguous(dst));
    GGML_ASSERT(k->ne[0] == v->ne[0] && k->ne[1] == v->ne[1]);
    GGML_ASSERT(k->ne[0] % D == 0);
    GGML_ASSERT((D & (D - 1)) == 0 && D >= 32 && "head dim must be a power of two");
    GGML_ASSERT(G % 8 == 0 && "group size must be a multiple of the reduction lanes");
    GGML_ASSERT(((int64_t) D * bits_k) % 8 == 0 && ((int64_t) D * bits_v) % 8 == 0);
    const int64_t hkv = k->ne[0] / D;
    const int32_t body_type = ggml_get_op_params_i32(dst, 7);
    GGML_ASSERT(body_type == GGML_TYPE_F32 || body_type == GGML_TYPE_TURBO4_0 || body_type == GGML_TYPE_I16);
    GGML_ASSERT(body_type != GGML_TYPE_TURBO4_0 || D % 128 == 0);
    GGML_ASSERT(body_type != GGML_TYPE_I16 || (bits_k >= 2 && bits_k <= 4 && bits_v >= 2 && bits_v <= 4 && G % 16 == 0)); // trellis: 4-bit fragment or 3-bit/2-bit stream payloads
    const size_t rec_bytes = body_type == GGML_TYPE_TURBO4_0 ? 2*G*ggml_row_size(GGML_TYPE_TURBO4_0, D) : ggml_sj_kvarn_rec_bytes(D, G, bits_k, bits_v);
    if (desc == NULL) {
        GGML_ASSERT(k->ne[1] % G == 0);
        const int64_t n_groups = k->ne[1] / G;
        GGML_ASSERT((int64_t) ggml_nelements(dst) == (int64_t) rec_bytes * hkv * n_groups);
    } else {
        GGML_ASSERT(desc->type == GGML_TYPE_I32 && ggml_nelements(desc) >= GGML_SJKVARN_DESC_N_ENTRIES);
        GGML_ASSERT(n_groups_max > 0);
        GGML_ASSERT((int64_t) ggml_nelements(dst) % ((int64_t) rec_bytes * hkv) == 0);
    }

    struct ggml_tensor * result = ggml_view_tensor(ctx, dst);

    int32_t params[] = { D, G, bits_k, bits_v, iters, desc == NULL ? 0 : n_groups_max, 0, body_type };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_SJKVARN_SEAL;
    result->src[0] = k;
    result->src[1] = v;
    result->src[2] = desc;

    return result;
}

struct ggml_tensor * ggml_sj_kvarn_seal(
        struct ggml_context * ctx,
        struct ggml_tensor  * dst,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        int32_t               D,
        int32_t               G,
        int32_t               bits_k,
        int32_t               bits_v,
        int32_t               iters) {
    return ggml_sj_kvarn_seal_impl(ctx, dst, k, v, NULL, D, G, bits_k, bits_v, iters, 0);
}

struct ggml_tensor * ggml_sj_kvarn_seal_dyn(
        struct ggml_context * ctx,
        struct ggml_tensor  * dst,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * desc,
        int32_t               D,
        int32_t               G,
        int32_t               bits_k,
        int32_t               bits_v,
        int32_t               iters,
        int32_t               n_groups_max) {
    GGML_ASSERT(desc != NULL);
    return ggml_sj_kvarn_seal_impl(ctx, dst, k, v, desc, D, G, bits_k, bits_v, iters, n_groups_max);
}

// deprecated
void ggml_flash_attn_ext_add_sinks(
        struct ggml_tensor * a,
        struct ggml_tensor * sinks) {
    ggml_flash_attn_ext_set_sinks(a, sinks);
}

// deprecated
bool ggml_flash_attn_ext_has_indexed_bias(const struct ggml_tensor * a) {
    return ggml_flash_attn_ext_bias_is_indexed(a);
}

static bool ggml_flash_attn_ext_set_bias_validate(const struct ggml_tensor * a) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);

    if (!ggml_flash_attn_ext_has_bias(a)) {
        return a->src[GGML_FA_SRC_BIAS_IDXS] == NULL;
    }
    // [UPSYNC] the bias is not combined with this fork's SJ-KVaRN body/desc (src[5]/[6]) or LSA VK (src[7]/[8])
    if (a->src[5] || a->src[6] || a->src[7] || a->src[8]) {
        return false;
    }

    const struct ggml_tensor * q         = a->src[0];
    const struct ggml_tensor * k         = a->src[1];
    const struct ggml_tensor * mask      = a->src[3];
    const struct ggml_tensor * rows      = ggml_flash_attn_ext_get_kv_rows(a); // src[9] here (upstream: src[5])
    const struct ggml_tensor * bias      = a->src[GGML_FA_SRC_BIAS];
    const struct ggml_tensor * bias_idxs = a->src[GGML_FA_SRC_BIAS_IDXS];

    if (!q || !k || !a->src[2] || !mask) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask)) {
        return false;
    }
    if (mask->ne[0] != (rows ? rows->ne[0] : k->ne[1]) || mask->ne[1] != q->ne[1]) {
        return false;
    }
    if (mask->ne[2] != 1 || mask->ne[3] != q->ne[3]) {
        return false;
    }
    if (rows && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) ||
                !ggml_is_matrix(rows) || rows->ne[1] != q->ne[3])) {
        return false;
    }
    if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
        return false;
    }

    if (!bias_idxs) {
        // TODO: support dense bias in the backends
        GGML_ASSERT(false);
        return false;
    }

    if (bias->ne[0] == 0 || bias->ne[1] != q->ne[2] || bias->ne[3] != 1) {
        return false;
    }
    if (q->ne[1] != 0 && q->ne[3] > INT64_MAX/q->ne[1]) {
        return false;
    }
    if (bias->ne[2] != q->ne[1]*q->ne[3]) {
        return false;
    }
    if (bias_idxs->type != GGML_TYPE_I32 || !ggml_is_contiguous(bias_idxs) || !ggml_is_matrix(bias_idxs)) {
        return false;
    }
    if (bias_idxs->ne[0] != mask->ne[0] || bias_idxs->ne[1] != bias->ne[2]) {
        return false;
    }
    return true;
}

void ggml_flash_attn_ext_set_bias(
        struct ggml_tensor * a,
        struct ggml_tensor * bias,
        struct ggml_tensor * bias_idxs) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    a->src[GGML_FA_SRC_BIAS]      = bias;
    a->src[GGML_FA_SRC_BIAS_IDXS] = bias_idxs;
    GGML_ASSERT(ggml_flash_attn_ext_set_bias_validate(a));
}

// deprecated
void ggml_flash_attn_ext_add_indexed_bias(
        struct ggml_tensor * a,
        struct ggml_tensor * bias,
        struct ggml_tensor * bias_idxs) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT((bias == NULL) == (bias_idxs == NULL));
    ggml_flash_attn_ext_set_bias(a, bias, bias_idxs);
}

// ggml_flash_attn_back

struct ggml_tensor * ggml_flash_attn_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * d,
        bool                  masked) {
    GGML_ABORT("TODO: adapt to ggml_flash_attn_ext() changes");

    GGML_ASSERT(ggml_can_mul_mat(k, q));
    // TODO: check if vT can be multiplied by (k*qT)

    // d shape [D,N,ne2,ne3]
    // q shape [D,N,ne2,ne3]
    // k shape [D,M,kvne2,ne3]
    // v shape [M,D,kvne2,ne3]

    const int64_t     D = q->ne[0];
    const int64_t     N = q->ne[1];
    const int64_t     M = k->ne[1];
    const int64_t   ne2 = q->ne[2];
    const int64_t   ne3 = q->ne[3];
    const int64_t kvne2 = k->ne[2];

    GGML_ASSERT(k->ne[0] == D);
    GGML_ASSERT(v->ne[0] == M);
    GGML_ASSERT(v->ne[1] == D);
    GGML_ASSERT(d->ne[0] == D);
    GGML_ASSERT(d->ne[1] == N);
    GGML_ASSERT(k->ne[2] == kvne2);
    GGML_ASSERT(k->ne[3] == ne3);
    GGML_ASSERT(v->ne[2] == kvne2);
    GGML_ASSERT(v->ne[3] == ne3);
    GGML_ASSERT(d->ne[2] == ne2);
    GGML_ASSERT(d->ne[3] == ne3);

    GGML_ASSERT(ne2 % kvne2 == 0);

    // store gradients of q, k and v as continuous tensors concatenated in result.
    // note: v and gradv are actually transposed, i.e. v->ne[0] != D.
    const int64_t elem_q = ggml_nelements(q);
    const int64_t elem_k = ggml_nelements(k);
    const int64_t elem_v = ggml_nelements(v);

    enum ggml_type result_type = GGML_TYPE_F32;
    GGML_ASSERT(ggml_blck_size(result_type) == 1);
    const size_t tsize = ggml_type_size(result_type);

    const size_t offs_q = 0;
    const size_t offs_k = offs_q + GGML_PAD(elem_q * tsize, GGML_MEM_ALIGN);
    const size_t offs_v = offs_k + GGML_PAD(elem_k * tsize, GGML_MEM_ALIGN);
    const size_t end    = offs_v + GGML_PAD(elem_v * tsize, GGML_MEM_ALIGN);

    const size_t nelements = (end + tsize - 1)/tsize;

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nelements);

    int32_t masked_i = masked ? 1 : 0;
    ggml_set_op_params(result, &masked_i, sizeof(masked_i));

    result->op     = GGML_OP_FLASH_ATTN_BACK;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = d;

    return result;
}

// ggml_ssm_conv

struct ggml_tensor * ggml_ssm_conv(
        struct ggml_context * ctx,
        struct ggml_tensor  * sx,
        struct ggml_tensor  * c) {
    GGML_ASSERT(ggml_is_3d(sx));
    GGML_ASSERT(ggml_is_matrix(c));

    const int64_t d_conv  = c->ne[0];
    const int64_t d_inner = c->ne[1];
    const int64_t n_t     = sx->ne[0] - d_conv + 1; // tokens per sequence
    const int64_t n_s     = sx->ne[2];

    // TODO: maybe support other strides than 1?
    GGML_ASSERT(sx->ne[0] == d_conv - 1 + n_t);
    GGML_ASSERT(sx->ne[1] == d_inner);
    GGML_ASSERT(n_t >= 0);

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_inner, n_t, n_s);

    result->op     = GGML_OP_SSM_CONV;
    result->src[0] = sx;
    result->src[1] = c;

    return result;
}

// ggml_ssm_scan

struct ggml_tensor * ggml_ssm_scan(
        struct ggml_context * ctx,
        struct ggml_tensor  * s,
        struct ggml_tensor  * x,
        struct ggml_tensor  * dt,
        struct ggml_tensor  * A,
        struct ggml_tensor  * B,
        struct ggml_tensor  * C,
        struct ggml_tensor  * ids,
        int64_t               K) {
    GGML_ASSERT(K >= 1);
    GGML_ASSERT(K <= INT32_MAX);
    GGML_ASSERT(ggml_is_contiguous(s));
    GGML_ASSERT(ggml_is_contiguous(dt));
    GGML_ASSERT(ggml_is_contiguous(A));
    GGML_ASSERT(x->nb[0] == ggml_type_size(x->type));
    GGML_ASSERT(B->nb[0] == ggml_type_size(B->type));
    GGML_ASSERT(C->nb[0] == ggml_type_size(C->type));
    GGML_ASSERT(x->nb[1] == x->ne[0]*x->nb[0]);
    GGML_ASSERT(B->nb[1] == B->ne[0]*B->nb[0]);
    GGML_ASSERT(C->nb[1] == C->ne[0]*C->nb[0]);
    GGML_ASSERT(ggml_are_same_shape(B, C));
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    {
        const int64_t d_state      = s->ne[0];
        const int64_t head_dim     = x->ne[0];
        const int64_t n_head       = x->ne[1];
        const int64_t n_seq_tokens = x->ne[2];
        const int64_t n_seqs       = x->ne[3];

        GGML_ASSERT(dt->ne[0] == n_head);
        GGML_ASSERT(dt->ne[1] == n_seq_tokens);
        GGML_ASSERT(dt->ne[2] == n_seqs);
        GGML_ASSERT(ggml_is_3d(dt));
        GGML_ASSERT(s->ne[1] == head_dim);
        GGML_ASSERT(s->ne[2] == n_head);
        GGML_ASSERT(B->ne[0] == d_state);
        GGML_ASSERT(B->ne[2] == n_seq_tokens);
        GGML_ASSERT(B->ne[3] == n_seqs);
        GGML_ASSERT(ids->ne[0] == n_seqs);
        GGML_ASSERT(ggml_is_vector(ids));
        GGML_ASSERT(A->ne[1] == n_head);
        GGML_ASSERT(ggml_is_matrix(A));

        if (A->ne[0] != 1) {
            // Mamba-1 has more granular decay factors
            GGML_ASSERT(A->ne[0] == d_state);
            GGML_ASSERT(K == 1);
        }
    }

    // concatenated y + ssm_states
    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ggml_nelements(x) + K*s->ne[0]*s->ne[1]*s->ne[2]*ids->ne[0]);

    result->op   = GGML_OP_SSM_SCAN;
    result->src[0] = s;
    result->src[1] = x;
    result->src[2] = dt;
    result->src[3] = A;
    result->src[4] = B;
    result->src[5] = C;
    result->src[6] = ids;

    ggml_set_op_params_i32(result, 0, (int32_t) K);

    return result;
}

// ggml_win_part

struct ggml_tensor * ggml_win_part(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   w) {
    GGML_ASSERT(a->ne[3] == 1);
    GGML_ASSERT(a->type  == GGML_TYPE_F32);

    // padding
    const int px = (w - a->ne[1]%w)%w;
    const int py = (w - a->ne[2]%w)%w;

    const int npx = (px + a->ne[1])/w;
    const int npy = (py + a->ne[2])/w;
    const int np  = npx*npy;

    const int64_t ne[4] = { a->ne[0], w, w, np, };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    int32_t params[] = { npx, npy, w };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_WIN_PART;
    result->src[0] = a;

    return result;
}

// ggml_win_unpart

struct ggml_tensor * ggml_win_unpart(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   w0,
        int                   h0,
        int                   w) {
    GGML_ASSERT(a->type == GGML_TYPE_F32);

    const int64_t ne[4] = { a->ne[0], w0, h0, 1, };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 3, ne);

    int32_t params[] = { w };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_WIN_UNPART;
    result->src[0] = a;

    return result;
}

// ggml_get_rel_pos

struct ggml_tensor * ggml_get_rel_pos(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   qh,
        int                   kh) {
    GGML_ASSERT(qh == kh);
    GGML_ASSERT(2*MAX(qh, kh) - 1 == a->ne[1]);

    const int64_t ne[4] = { a->ne[0], kh, qh, 1, };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F16, 3, ne);

    result->op     = GGML_OP_GET_REL_POS;
    result->src[0] = a;

    return result;
}

// ggml_add_rel_pos

static struct ggml_tensor * ggml_add_rel_pos_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * pw,
        struct ggml_tensor  * ph,
        bool                  inplace) {
    GGML_ASSERT(ggml_are_same_shape(pw, ph));
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_is_contiguous(pw));
    GGML_ASSERT(ggml_is_contiguous(ph));
    GGML_ASSERT(ph->type == GGML_TYPE_F32);
    GGML_ASSERT(pw->type == GGML_TYPE_F32);
    GGML_ASSERT(pw->ne[3] == a->ne[2]);
    GGML_ASSERT(pw->ne[0]*pw->ne[0] == a->ne[0]);
    GGML_ASSERT(pw->ne[1]*pw->ne[2] == a->ne[1]);

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);
    ggml_set_op_params_i32(result, 0, inplace ? 1 : 0);

    result->op     = GGML_OP_ADD_REL_POS;
    result->src[0] = a;
    result->src[1] = pw;
    result->src[2] = ph;

    return result;
}

struct ggml_tensor * ggml_add_rel_pos(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * pw,
        struct ggml_tensor  * ph) {
    return ggml_add_rel_pos_impl(ctx, a, pw, ph, false);
}

struct ggml_tensor * ggml_add_rel_pos_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * pw,
        struct ggml_tensor  * ph) {
    return ggml_add_rel_pos_impl(ctx, a, pw, ph, true);
}

// ggml_rwkv_wkv6

struct ggml_tensor * ggml_rwkv_wkv6(
        struct ggml_context * ctx,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * r,
        struct ggml_tensor  * tf,
        struct ggml_tensor  * td,
        struct ggml_tensor  * state) {
    GGML_ASSERT(ggml_is_contiguous(k));
    GGML_ASSERT(ggml_is_contiguous(v));
    GGML_ASSERT(ggml_is_contiguous(r));
    GGML_ASSERT(ggml_is_contiguous(tf));
    GGML_ASSERT(ggml_is_contiguous(td));
    GGML_ASSERT(ggml_is_contiguous(state));

    const int64_t S = k->ne[0];
    const int64_t H = k->ne[1];
    const int64_t n_tokens = k->ne[2];
    const int64_t n_seqs = state->ne[1];
    {
        GGML_ASSERT(v->ne[0] == S && v->ne[1] == H && v->ne[2] == n_tokens);
        GGML_ASSERT(r->ne[0] == S && r->ne[1] == H && r->ne[2] == n_tokens);
        GGML_ASSERT(td->ne[0] == S && td->ne[1] == H && td->ne[2] == n_tokens);
        GGML_ASSERT(ggml_nelements(state) == S * S * H * n_seqs);
    }

    // concat output and new_state
    const int64_t ne[4] = { S * H, n_tokens + S * n_seqs, 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_RWKV_WKV6;
    result->src[0] = k;
    result->src[1] = v;
    result->src[2] = r;
    result->src[3] = tf;
    result->src[4] = td;
    result->src[5] = state;

    return result;
}

// ggml_gated_linear_attn

struct ggml_tensor * ggml_gated_linear_attn(
        struct ggml_context * ctx,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * q,
        struct ggml_tensor  * g,
        struct ggml_tensor  * state,
        float scale) {
    GGML_ASSERT(ggml_is_contiguous(k));
    GGML_ASSERT(ggml_is_contiguous(v));
    GGML_ASSERT(ggml_is_contiguous(q));
    GGML_ASSERT(ggml_is_contiguous(g));
    GGML_ASSERT(ggml_is_contiguous(state));

    const int64_t S = k->ne[0];
    const int64_t H = k->ne[1];
    const int64_t n_tokens = k->ne[2];
    const int64_t n_seqs = state->ne[1];
    {
        GGML_ASSERT(v->ne[0] == S && v->ne[1] == H && v->ne[2] == n_tokens);
        GGML_ASSERT(q->ne[0] == S && q->ne[1] == H && q->ne[2] == n_tokens);
        GGML_ASSERT(g->ne[0] == S && g->ne[1] == H && g->ne[2] == n_tokens);
        GGML_ASSERT(ggml_nelements(state) == S * S * H * n_seqs);
    }

    // concat output and new_state
    const int64_t ne[4] = { S * H, n_tokens + S * n_seqs, 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_f32(result, 0, scale);

    result->op     = GGML_OP_GATED_LINEAR_ATTN;
    result->src[0] = k;
    result->src[1] = v;
    result->src[2] = q;
    result->src[3] = g;
    result->src[4] = state;

    return result;
}

// ggml_rwkv_wkv7

struct ggml_tensor * ggml_rwkv_wkv7(
        struct ggml_context * ctx,
        struct ggml_tensor  * r,
        struct ggml_tensor  * w,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * state) {
    GGML_ASSERT(ggml_is_contiguous(r));
    GGML_ASSERT(ggml_is_contiguous(w));
    GGML_ASSERT(ggml_is_contiguous(k));
    GGML_ASSERT(ggml_is_contiguous(v));
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_is_contiguous(b));
    GGML_ASSERT(ggml_is_contiguous(state));

    const int64_t S = k->ne[0];
    const int64_t H = k->ne[1];
    const int64_t n_tokens = k->ne[2];
    const int64_t n_seqs = state->ne[1];
    {
        GGML_ASSERT(w->ne[0] == S && w->ne[1] == H && w->ne[2] == n_tokens);
        GGML_ASSERT(k->ne[0] == S && k->ne[1] == H && k->ne[2] == n_tokens);
        GGML_ASSERT(v->ne[0] == S && v->ne[1] == H && v->ne[2] == n_tokens);
        GGML_ASSERT(a->ne[0] == S && a->ne[1] == H && a->ne[2] == n_tokens);
        GGML_ASSERT(b->ne[0] == S && b->ne[1] == H && b->ne[2] == n_tokens);
        GGML_ASSERT(ggml_nelements(state) == S * S * H * n_seqs);
    }

    // concat output and new_state
    const int64_t ne[4] = { S * H, n_tokens + S * n_seqs, 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_RWKV_WKV7;
    result->src[0] = r;
    result->src[1] = w;
    result->src[2] = k;
    result->src[3] = v;
    result->src[4] = a;
    result->src[5] = b;
    result->src[6] = state;

    return result;
}

// ggml_unary

static struct ggml_tensor * ggml_unary_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum ggml_unary_op    op,
        bool                  inplace) {
    GGML_ASSERT(ggml_is_contiguous_rows(a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params_i32(result, 0, (int32_t) op);

    result->op     = GGML_OP_UNARY;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_unary(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum ggml_unary_op    op) {
    return ggml_unary_impl(ctx, a, op, false);
}

struct ggml_tensor * ggml_unary_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum ggml_unary_op    op) {
    return ggml_unary_impl(ctx, a, op, true);
}

// ggml_map_custom1

static struct ggml_tensor * ggml_map_custom1_impl(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        const  ggml_custom1_op_t   fun,
        int                        n_tasks,
        void                     * userdata,
        bool                       inplace) {
    GGML_ASSERT(n_tasks == GGML_N_TASKS_MAX || n_tasks > 0);

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    struct ggml_map_custom1_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    ggml_set_op_params(result, &params, sizeof(params));

    result->op     = GGML_OP_MAP_CUSTOM1;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_map_custom1(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        const  ggml_custom1_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return ggml_map_custom1_impl(ctx, a, fun, n_tasks, userdata, false);
}

struct ggml_tensor * ggml_map_custom1_inplace(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        const  ggml_custom1_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return ggml_map_custom1_impl(ctx, a, fun, n_tasks, userdata, true);
}

// ggml_map_custom2

static struct ggml_tensor * ggml_map_custom2_impl(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        struct ggml_tensor       * b,
        const  ggml_custom2_op_t   fun,
        int                        n_tasks,
        void                     * userdata,
        bool                       inplace) {
    GGML_ASSERT(n_tasks == GGML_N_TASKS_MAX || n_tasks > 0);

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    struct ggml_map_custom2_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    ggml_set_op_params(result, &params, sizeof(params));

    result->op     = GGML_OP_MAP_CUSTOM2;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_map_custom2(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        struct ggml_tensor       * b,
        const  ggml_custom2_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return ggml_map_custom2_impl(ctx, a, b, fun, n_tasks, userdata, false);
}

struct ggml_tensor * ggml_map_custom2_inplace(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        struct ggml_tensor       * b,
        const  ggml_custom2_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return ggml_map_custom2_impl(ctx, a, b, fun, n_tasks, userdata, true);
}

// ggml_map_custom3

static struct ggml_tensor * ggml_map_custom3_impl(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        struct ggml_tensor       * b,
        struct ggml_tensor       * c,
        const  ggml_custom3_op_t   fun,
        int                        n_tasks,
        void                     * userdata,
        bool                       inplace) {
    GGML_ASSERT(n_tasks == GGML_N_TASKS_MAX || n_tasks > 0);

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    struct ggml_map_custom3_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    ggml_set_op_params(result, &params, sizeof(params));

    result->op     = GGML_OP_MAP_CUSTOM3;
    result->src[0] = a;
    result->src[1] = b;
    result->src[2] = c;

    return result;
}

struct ggml_tensor * ggml_map_custom3(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        struct ggml_tensor       * b,
        struct ggml_tensor       * c,
        const  ggml_custom3_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return ggml_map_custom3_impl(ctx, a, b, c, fun, n_tasks, userdata, false);
}

struct ggml_tensor * ggml_map_custom3_inplace(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        struct ggml_tensor       * b,
        struct ggml_tensor       * c,
        const  ggml_custom3_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return ggml_map_custom3_impl(ctx, a, b, c, fun, n_tasks, userdata, true);
}

// the params of an internal op follow the custom op params
static_assert(sizeof(struct ggml_custom_op_params) <= GGML_INTERNAL_OP_PARAMS*sizeof(int32_t), "GGML_INTERNAL_OP_PARAMS is too small");

struct ggml_tensor * ggml_custom_4d(
        struct ggml_context * ctx,
        enum ggml_type        type,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        struct ggml_tensor ** args,
        int                   n_args,
        ggml_custom_op_t      fun,
        int                   n_tasks,
        void                * userdata) {

    GGML_ASSERT(n_args < GGML_MAX_SRC);
    GGML_ASSERT(fun != NULL || userdata != NULL); // an internal op needs its id

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);

    struct ggml_custom_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    ggml_set_op_params(result, &params, sizeof(params));

    result->op = GGML_OP_CUSTOM;
    for (int i = 0; i < n_args; i++) {
        result->src[i] = args[i];
    }

    return result;
}

struct ggml_tensor * ggml_custom_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor ** args,
        int                   n_args,
        ggml_custom_op_t      fun,
        int                   n_tasks,
        void                * userdata) {

    GGML_ASSERT(n_args < GGML_MAX_SRC - 1);
    GGML_ASSERT(fun != NULL || userdata != NULL); // an internal op needs its id

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);

    struct ggml_custom_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    ggml_set_op_params(result, &params, sizeof(params));

    result->op = GGML_OP_CUSTOM;
    result->src[0] = a;
    for (int i = 0; i < n_args; i++) {
        result->src[i + 1] = args[i];
    }

    return result;
}

// ggml_sleep

// the result aliases a, the op only delays and never touches the data
struct ggml_tensor * ggml_sleep(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int32_t               us) {
    GGML_ASSERT(us >= 0);

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);
    ggml_format_name(result, "%s (sleep)", a->name);

    ggml_set_op_params_i32(result, 0, us);

    result->op     = GGML_OP_SLEEP;
    result->src[0] = a;

    return result;
}

// ggml_cross_entropy_loss

struct ggml_tensor * ggml_cross_entropy_loss(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(ggml_are_same_shape(a, b));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, a->type, 1);

    result->op     = GGML_OP_CROSS_ENTROPY_LOSS;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_cross_entropy_loss_back

struct ggml_tensor * ggml_cross_entropy_loss_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c) {
    GGML_ASSERT(ggml_is_scalar(a));
    GGML_ASSERT(ggml_are_same_shape(b, c));

    struct ggml_tensor * result = ggml_dup_tensor(ctx, b);

    result->op     = GGML_OP_CROSS_ENTROPY_LOSS_BACK;
    result->src[0] = a;
    result->src[1] = b;
    result->src[2] = c;

    return result;
}

// opt_step_adamw

struct ggml_tensor * ggml_opt_step_adamw(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * grad,
        struct ggml_tensor  * m,
        struct ggml_tensor  * v,
        struct ggml_tensor  * adamw_params) {
    GGML_ASSERT(a->flags & GGML_TENSOR_FLAG_PARAM);
    GGML_ASSERT(ggml_are_same_shape(a, grad));
    GGML_ASSERT(ggml_are_same_shape(a, m));
    GGML_ASSERT(ggml_are_same_shape(a, v));
    GGML_ASSERT(adamw_params->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_nelements(adamw_params) == 7);

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);

    result->op     = GGML_OP_OPT_STEP_ADAMW;
    result->src[0] = a;
    result->src[1] = grad;
    result->src[2] = m;
    result->src[3] = v;
    result->src[4] = adamw_params;

    return result;
}

// opt_step_sgd

struct ggml_tensor * ggml_opt_step_sgd(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * grad,
        struct ggml_tensor  * params) {
    GGML_ASSERT(a->flags & GGML_TENSOR_FLAG_PARAM);
    GGML_ASSERT(ggml_are_same_shape(a, grad));
    GGML_ASSERT(params->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_nelements(params) == 2);

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);

    result->op     = GGML_OP_OPT_STEP_SGD;
    result->src[0] = a;
    result->src[1] = grad;
    result->src[2] = params;

    return result;
}

// solve_tri

struct ggml_tensor * ggml_solve_tri(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        bool                  left,
        bool                  lower,
        bool                  uni) {
    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(b->type == GGML_TYPE_F32);

    // A must be square and lower diagonal
    GGML_ASSERT(a->ne[0] == a->ne[1]);
    // B must have same outer dimension as A
    GGML_ASSERT(a->ne[1] == b->ne[1]);

    // batch dimensions must be equal
    GGML_ASSERT(a->ne[2] == b->ne[2]);
    GGML_ASSERT(a->ne[3] == b->ne[3]);

    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_is_contiguous(b));

    GGML_ASSERT(lower && left && !uni); // TODO: support other variants

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, b->ne[0], b->ne[1], b->ne[2], b->ne[3]);

    result->op     = GGML_OP_SOLVE_TRI;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_gated_delta_net

struct ggml_tensor * ggml_gated_delta_net(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * g,
        struct ggml_tensor  * beta,
        struct ggml_tensor  * state,
        int64_t               K,
        int32_t               emit_mode) {
    GGML_ASSERT(emit_mode >= 0 && emit_mode <= 2);
    GGML_ASSERT(ggml_is_contiguous_rows(q));
    GGML_ASSERT(ggml_is_contiguous_rows(k));
    GGML_ASSERT(ggml_is_contiguous_rows(v));
    GGML_ASSERT(ggml_is_contiguous(g));
    GGML_ASSERT(ggml_is_contiguous(beta));
    GGML_ASSERT(ggml_is_contiguous(state));

    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(k->type == GGML_TYPE_F32);
    GGML_ASSERT(v->type == GGML_TYPE_F32);
    GGML_ASSERT(g->type == GGML_TYPE_F32);
    GGML_ASSERT(beta->type == GGML_TYPE_F32);
    GGML_ASSERT(state->type == GGML_TYPE_F32);

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    // gate: scalar [1, H, T, B] or vector [S_v, H, T, B] (KDA)
    GGML_ASSERT(g->ne[0] == 1 || g->ne[0] == S_v);
    GGML_ASSERT(beta->ne[0] == 1);

    // state holds the initial state s0 only: [S_v, S_v, H, n_seqs]. K (snapshot slot count) is an op param.
    GGML_ASSERT(state->ne[0] == S_v);
    GGML_ASSERT(state->ne[1] == S_v);
    GGML_ASSERT(state->ne[2] == H);
    GGML_ASSERT(state->ne[3] == n_seqs);
    GGML_ASSERT(K >= 1);
    // emit_mode == 0: K full [S_v, S_v, H] snapshots -> K * S_v rows per snap.
    // emit_mode == 1: K ingredient sets (k, v, g, beta), each width S_v -> K * 4 rows per snap,
    //                 plus one trailing full [S_v, S_v, H] final-state block (S_v rows, not
    //                 scaled by K) so the true end-of-batch state is always available, plus (only
    //                 when n_tokens > K, or n_tokens <= K with ggml_gated_delta_net_set_prefix) one
    //                 further such block: the state immediately before the K-token retained window
    //                 starts, free to capture since the recurrence already passes through it.
    // emit_mode == 2: compact slots (g and beta stored once per head), padded to whole rows.
    const bool    needs_ckpt  = emit_mode != 0 && n_tokens > K;
    const int64_t state_rows  = emit_mode == 0
        ? K * S_v * n_seqs
        : ggml_gated_delta_net_ingr_region(S_v, g->ne[0], H, n_seqs, K, emit_mode) / (S_v * H) +
          S_v * n_seqs + (needs_ckpt ? S_v * n_seqs : 0);
    const int64_t ne[4] = { S_v * H, n_tokens * n_seqs + state_rows, 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_i32(result, 0, (int32_t) K);
    ggml_set_op_params_i32(result, 1, emit_mode);

    result->op     = GGML_OP_GATED_DELTA_NET;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = g;
    result->src[4] = beta;
    result->src[5] = state;

    return result;
}

void ggml_gated_delta_net_set_prefix(
        struct ggml_tensor * gdn,
        struct ggml_tensor * ring,
        struct ggml_tensor * w,
        int32_t              ring_mode) {
    GGML_ASSERT(gdn->op == GGML_OP_GATED_DELTA_NET && ggml_get_op_params_i32(gdn, 1) != 0);
    GGML_ASSERT(ring->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32);
    GGML_ASSERT(ring->nb[0] == sizeof(float) && ggml_is_contiguous(w));
    const struct ggml_tensor * v = gdn->src[2];
    // w is [P] (one mask for all seqs) or [P, n_seqs] (one mask per seq)
    const int64_t P = w->ne[0];
    GGML_ASSERT(ggml_n_dims(w) <= 2 && (w->ne[1] == 1 || w->ne[1] == v->ne[3]));
    GGML_ASSERT(P >= 1 && ring->ne[1] == v->ne[3]);
    GGML_ASSERT(P * ggml_gated_delta_net_ingr_width(v->ne[0], gdn->src[3]->ne[0], ring_mode) * v->ne[1] <= ring->ne[0]);
    // n_tokens <= K: the state after the prefix is the checkpoint, so the output gains the trailing block that
    // n_tokens > K always has (set before allocation, so only the shape changes)
    if (v->ne[2] <= ggml_get_op_params_i32(gdn, 0) && ggml_get_op_params_i32(gdn, 2) == 0) {
        GGML_ASSERT(gdn->data == NULL && gdn->buffer == NULL && gdn->view_src == NULL);
        gdn->ne[1] += v->ne[0] * v->ne[3];
        gdn->nb[2]  = gdn->nb[1] * gdn->ne[1];
        gdn->nb[3]  = gdn->nb[2] * gdn->ne[2];
    }
    ggml_set_op_params_i32(gdn, 2, (int32_t) P);
    ggml_set_op_params_i32(gdn, 3, ring_mode);
    gdn->src[6] = ring;
    gdn->src[7] = w;
}

void ggml_gated_delta_net_set_state_dst(
        struct ggml_tensor * gdn,
        struct ggml_tensor * final_dst,
        struct ggml_tensor * ckpt_dst) {
    GGML_ASSERT(gdn->op == GGML_OP_GATED_DELTA_NET && ggml_get_op_params_i32(gdn, 1) != 0);
    const struct ggml_tensor * v = gdn->src[2];
    const int64_t D = v->ne[0] * v->ne[0] * v->ne[1] * v->ne[3];
    GGML_ASSERT(final_dst != NULL && final_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(final_dst) && ggml_nelements(final_dst) == D);
    // the checkpoint block exists when n_tokens > K or with a prefix (ggml_gated_delta_net_set_prefix first)
    GGML_ASSERT(ckpt_dst == NULL || (ckpt_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(ckpt_dst) && ggml_nelements(ckpt_dst) == D &&
        (v->ne[2] > ggml_get_op_params_i32(gdn, 0) || ggml_get_op_params_i32(gdn, 2) > 0)));
    gdn->src[8] = final_dst;
    gdn->src[9] = ckpt_dst;
}

int64_t ggml_gated_delta_net_ingr_width(int64_t S_v, int64_t g_width, int32_t emit_mode) {
    GGML_ASSERT(emit_mode == 1 || emit_mode == 2);
    return emit_mode == 1 ? 4 * S_v : 2 * S_v + g_width + 1;
}

int64_t ggml_gated_delta_net_ingr_region(int64_t S_v, int64_t g_width, int64_t H, int64_t n_seqs, int64_t K, int32_t emit_mode) {
    const int64_t n   = K * ggml_gated_delta_net_ingr_width(S_v, g_width, emit_mode) * H * n_seqs;
    const int64_t row = S_v * H; // the op's output row
    return (n + row - 1) / row * row;
}

void ggml_gated_delta_net_set_no_record(struct ggml_tensor * gdn, bool no_record) {
    GGML_ASSERT(gdn->op == GGML_OP_GATED_DELTA_NET);
    GGML_ASSERT(!no_record || ggml_get_op_params_i32(gdn, 1) != 0);
    int32_t flags = ggml_get_op_params_i32(gdn, 4);
    if (no_record) {
        flags |= GGML_GDN_FLAG_NO_RECORD;
    } else {
        flags &= ~GGML_GDN_FLAG_NO_RECORD;
    }
    ggml_set_op_params_i32(gdn, 4, flags);
}

bool ggml_gated_delta_net_get_no_record(const struct ggml_tensor * gdn) {
    GGML_ASSERT(gdn->op == GGML_OP_GATED_DELTA_NET);
    return (ggml_get_op_params_i32(gdn, 4) & GGML_GDN_FLAG_NO_RECORD) != 0;
}

// ggml_turbo_wht

struct ggml_tensor * ggml_turbo_wht(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   direction,
        int                   group_size,
        struct ggml_tensor  * scale) {
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(direction == 0 || direction == 1);

    // Auto-detect group size from tensor dimension if not specified
    if (group_size == 0) {
        group_size = (a->ne[0] % 128 == 0) ? 128 : 64;
    }
    // 256 = plain orthonormal Sylvester Hadamard over the whole 256-wide head (no sign arrays, no InnerQ),
    // used by the SJ-KVaRN cache mode. It is an involution, so direction is irrelevant there.
    GGML_ASSERT(group_size == 32 || group_size == 64 || group_size == 128 || group_size == 256);
    GGML_ASSERT(group_size != 256 || scale == NULL);
    GGML_ASSERT(a->ne[0] % group_size == 0);

    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, a->ne);

    result->op = GGML_OP_TURBO_WHT;
    result->src[0] = a;
    result->src[1] = scale;  // InnerQ scale_inv (NULL = no scaling)

    // Store direction and group_size in op_params
    memcpy(result->op_params + 0, &direction, sizeof(int));
    memcpy(result->op_params + sizeof(int), &group_size, sizeof(int));

    return result;
}

// ggml_lightning_indexer

struct ggml_tensor * ggml_lightning_indexer(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * weights,
        struct ggml_tensor  * mask) {

    // mask: F16 [n_kv, n_tokens, 1, ns] added to the scores, or (fork, opt-in) a range mask:
    //   I32 [2, n_tokens, 1, ns]: keys [lo, hi) get 0, others -inf
    //   I32 [4, n_tokens, 1, ns]: keys [lo0, hi0) U [lo1, hi1) get 0, others -inf (windowed SWA + sinks)
    const bool mrange = mask->type == GGML_TYPE_I32;
    GGML_ASSERT(       q->type == GGML_TYPE_F32);
    GGML_ASSERT( weights->type == GGML_TYPE_F32);
    GGML_ASSERT(    mask->type == GGML_TYPE_F16 || (mrange && (mask->ne[0] == 2 || mask->ne[0] == 4)));
    GGML_ASSERT(      q->ne[0] == k->ne[0]);
    GGML_ASSERT(mrange || mask->ne[0] == k->ne[2]);
    GGML_ASSERT(      q->ne[1] == weights->ne[0]);
    GGML_ASSERT(      k->ne[1] == 1);
    GGML_ASSERT(   mask->ne[1] == q->ne[2]);
    GGML_ASSERT(      q->ne[2] == weights->ne[1]);
    GGML_ASSERT(weights->ne[2] == 1);
    GGML_ASSERT(   mask->ne[2] == 1);
    GGML_ASSERT(      q->ne[3] == k->ne[3]);
    GGML_ASSERT(      k->ne[3] == weights->ne[3]);
    GGML_ASSERT(weights->ne[3] % mask->ne[3] == 0);

    int64_t ne[4] = { k->ne[2], q->ne[2], 1, q->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op   = GGML_OP_LIGHTNING_INDEXER;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = weights;
    result->src[3] = mask;

    return result;
}

// ggml_sparse_mqa

struct ggml_tensor * ggml_sparse_mqa(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * indices,
        struct ggml_tensor  * desc,
        float                 scale) {
    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_TQ6_0);
    GGML_ASSERT(v->type == k->type);
    GGML_ASSERT(indices->type == GGML_TYPE_I32 && desc->type == GGML_TYPE_I32);
    GGML_ASSERT(q->ne[0] == k->ne[0] && k->ne[0] == v->ne[0]);   // one head size for q, k and v
    GGML_ASSERT(k->ne[2] == 1 && v->ne[2] == 1);                  // ONE shared key/value head
    GGML_ASSERT(k->ne[1] == v->ne[1] && k->ne[3] == v->ne[3]);
    GGML_ASSERT(q->ne[3] == k->ne[3]);                            // streams
    GGML_ASSERT(indices->ne[1] == q->ne[2] && indices->ne[2] == 1 && indices->ne[3] == q->ne[3]);
    GGML_ASSERT(desc->ne[1] == q->ne[3] && desc->ne[0] >= GGML_SJKVARN_DESC_N_ENTRIES);
    GGML_ASSERT(q->nb[0] == sizeof(float));

    int64_t ne[4] = { q->ne[0], q->ne[1], q->ne[2], q->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_f32(result, 0, scale);
    ggml_set_op_params_i32(result, 1, 0);   // bits_k << 8 | bits_v, 0 = no sealed body
    ggml_set_op_params_i32(result, 2, 0);   // flags, reserved
    ggml_set_op_params_i32(result, 3, 0);   // body format (body->op_params[7] at set time)
    ggml_set_op_params_i32(result, 4, 0);   // tokens per record G

    result->op     = GGML_OP_SPARSE_MQA;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = indices;
    result->src[4] = desc;
    result->src[5] = NULL;                  // body

    return result;
}

void ggml_sparse_mqa_set_sj_kvarn(
        struct ggml_tensor * a,
        struct ggml_tensor * body,
        int32_t              bits_k,
        int32_t              bits_v,
        int32_t              group) {
    GGML_ASSERT(a->op == GGML_OP_SPARSE_MQA);
    GGML_ASSERT(body->type == GGML_TYPE_I8);
    GGML_ASSERT(bits_k >= 2 && bits_k <= 8 && bits_v >= 2 && bits_v <= 8);
    GGML_ASSERT(group > 0 && group % 8 == 0);
    a->src[5] = body;
    a->op_params[1] = (bits_k << 8) | bits_v;
    a->op_params[3] = body->op_params[7]; // body format as the cache set it: 0 = scalar SJ-KVaRN, GGML_TYPE_I16 = trellis, ...
    a->op_params[4] = group;
}

bool ggml_sparse_mqa_is_sj_kvarn(const struct ggml_tensor * a) {
    return a->op == GGML_OP_SPARSE_MQA && a->src[5] != NULL;
}

bool ggml_sparse_mqa_valid(const struct ggml_tensor * op) {
    return ggml_smqa_valid_impl(op, false); // the CPU reference's requirements; CUDA adds its own (ggml_sparse_mqa_cuda_ok)
}

struct ggml_tensor * ggml_sparse_mqa_select(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * weights,
        struct ggml_tensor  * mask,
        int32_t               topk,
        size_t                max_score_bytes) {
    GGML_ASSERT(topk > 0 && k->ne[2] >= topk); // at or below topk keys nothing is selected: use plain attention
    if (max_score_bytes == 0) {
        max_score_bytes = (size_t) 512 << 20;
    }
    // a tile is at least one token: its F32 scores over all streams are 4*n_kv*ns bytes, a smaller budget cannot be honoured
    GGML_ASSERT(max_score_bytes >= sizeof(float)*(size_t) k->ne[2]*(size_t) q->ne[3]);
    const int64_t T = q->ne[2];
    // F32 scores of one tile are [n_kv, tile, 1, ns]
    int64_t tile = (int64_t) (max_score_bytes / (sizeof(float) * (size_t) k->ne[2] * (size_t) q->ne[3]));
    tile = tile < 1 ? 1 : tile > T ? T : tile;

    struct ggml_tensor * out = NULL;
    for (int64_t t0 = 0; t0 < T; t0 += tile) {
        const int64_t n = t0 + tile <= T ? tile : T - t0;
        struct ggml_tensor * q_t = n == T ? q : ggml_view_4d(ctx, q, q->ne[0], q->ne[1], n, q->ne[3],
                q->nb[1], q->nb[2], q->nb[3], t0*q->nb[2]);
        struct ggml_tensor * w_t = n == T ? weights : ggml_view_4d(ctx, weights, weights->ne[0], n, weights->ne[2], weights->ne[3],
                weights->nb[1], weights->nb[2], weights->nb[3], t0*weights->nb[1]);
        struct ggml_tensor * m_t = n == T ? mask : ggml_view_4d(ctx, mask, mask->ne[0], n, mask->ne[2], mask->ne[3],
                mask->nb[1], mask->nb[2], mask->nb[3], t0*mask->nb[1]);
        struct ggml_tensor * scores = ggml_lightning_indexer(ctx, q_t, k, w_t, m_t);
        struct ggml_tensor * picks  = ggml_top_k(ctx, scores, topk);
        out = out ? ggml_concat(ctx, out, picks, 1) : picks;
    }
    return out;
}

bool ggml_sparse_mqa_prefer_gather(int64_t depth, int64_t n_tokens, int64_t topk) {
    if (depth <= topk) {
        return false; // at or below topk every key is picked: dense flash attention, whatever the setting says
    }
    // read on every call (a getenv and a strtoll: negligible next to a graph build), so there is no shared state to race on
    int64_t xover = 8192; // estimate, see the M5-ATTN handoff
    const char * e = getenv("GGML_SMQA_XOVER");
    if (e != NULL && *e != '\0') {
        char * end = NULL;
        const long long parsed = strtoll(e, &end, 10);
        if (end != e) {
            xover = (int64_t) parsed;
        }
    }
    if (xover == 0) {
        return true;
    }
    if (xover < 0) {
        return false;
    }
    // a single token or a few draft tokens read the picks directly at any depth above topk
    return n_tokens <= 8 || depth >= xover;
}

// ggml_dsv4_hc_comb

struct ggml_tensor * ggml_dsv4_hc_comb(
        struct ggml_context * ctx,
        struct ggml_tensor  * mixes,
        struct ggml_tensor  * scale,
        struct ggml_tensor  * base,
        float                 eps,
        int32_t               n_iter) {
    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(n_iter > 0);

    const int64_t hc_mix_dim = mixes->ne[0];
    const int64_t n_tokens   = mixes->ne[1];

    int64_t hc = 0;
    for (int64_t i = 1; i*i + 2*i <= hc_mix_dim; ++i) {
        if ((2 + i)*i == hc_mix_dim) {
            hc = i;
            break;
        }
    }

    GGML_ASSERT(hc > 0);
    GGML_ASSERT(hc == 4);
    GGML_ASSERT(mixes->ne[2] == 1);
    GGML_ASSERT(mixes->ne[3] == 1);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(scale->ne[1] == 1);
    GGML_ASSERT(scale->ne[2] == 1);
    GGML_ASSERT(scale->ne[3] == 1);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);
    GGML_ASSERT(base->ne[1] == 1);
    GGML_ASSERT(base->ne[2] == 1);
    GGML_ASSERT(base->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, n_tokens);

    ggml_set_op_params_f32(result, 0, eps);
    ggml_set_op_params_i32(result, 1, n_iter);

    result->op     = GGML_OP_DSV4_HC_COMB;
    result->src[0] = mixes;
    result->src[1] = scale;
    result->src[2] = base;

    return result;
}

// ggml_dsv4_hc_pre

static struct ggml_tensor * ggml_dsv4_hc_pre_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * weights,
        float                 scale,
        bool                  gated) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == x->type);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    GGML_ASSERT(hc > 0);
    GGML_ASSERT(x->ne[3] == 1);
    if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
        GGML_ASSERT(weights->ne[2] == 1);
    }
    GGML_ASSERT(weights->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, x->type, n_embd, n_tokens);

    ggml_set_op_params_f32(result, 0, scale);
    ggml_set_op_params_i32(result, 1, gated ? 1 : 0);

    result->op     = GGML_OP_DSV4_HC_PRE;
    result->src[0] = x;
    result->src[1] = weights;

    return result;
}

struct ggml_tensor * ggml_dsv4_hc_pre(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * weights) {
    return ggml_dsv4_hc_pre_impl(ctx, x, weights, 1.0f, false);
}

struct ggml_tensor * ggml_dsv4_hc_pre_gated(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * gate,
        float                 scale) {
    return ggml_dsv4_hc_pre_impl(ctx, x, gate, scale, true);
}

// ggml_dsv4_hc_post

struct ggml_tensor * ggml_dsv4_hc_post(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * residual,
        struct ggml_tensor  * post,
        struct ggml_tensor  * comb) {
    GGML_ASSERT(residual->type == GGML_TYPE_F32 || residual->type == GGML_TYPE_BF16);
    GGML_ASSERT(x->type == residual->type);
    GGML_ASSERT(post->type == residual->type);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    GGML_ASSERT(hc > 0);
    GGML_ASSERT(x->ne[2] == 1);
    GGML_ASSERT(x->ne[3] == 1);

    GGML_ASSERT(residual->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[2] == n_tokens);
    GGML_ASSERT(residual->ne[3] == 1);

    GGML_ASSERT(post->ne[0] == hc);
    GGML_ASSERT(post->ne[1] == n_tokens);
    GGML_ASSERT(post->ne[2] == 1);
    GGML_ASSERT(post->ne[3] == 1);

    if (comb) {
        GGML_ASSERT(comb->type == residual->type);
        GGML_ASSERT(comb->ne[0] == hc);
        GGML_ASSERT(comb->ne[1] == hc);
        GGML_ASSERT(comb->ne[2] == n_tokens);
        GGML_ASSERT(comb->ne[3] == 1);
    }

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, residual->type, n_embd, hc, n_tokens);

    result->op     = GGML_OP_DSV4_HC_POST;
    result->src[0] = x;
    result->src[1] = residual;
    result->src[2] = post;
    result->src[3] = comb;

    return result;
}

// ggml_dsv4_hc_down / ggml_dsv4_hc_up

struct ggml_tensor * ggml_dsv4_hc_down(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * w_norm,
        struct ggml_tensor  * w_down,
        struct ggml_tensor  * w_inject,
        float                 eps,
        float                 lo_scale,
        float                 inj_scale) {
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(w_norm->type == GGML_TYPE_F32);
    GGML_ASSERT(w_down->type == GGML_TYPE_BF16 || w_down->type == GGML_TYPE_Q8_0 || w_down->type == GGML_TYPE_Q5_K);

    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t T      = x->ne[2];
    const int64_t R      = w_down->ne[1];

    GGML_ASSERT(x->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(x));
    GGML_ASSERT(w_norm->ne[0] == n_embd && w_norm->ne[1] == hc && w_norm->ne[2] == 1 && w_norm->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(w_norm));
    GGML_ASSERT(w_down->ne[0] == hc*n_embd && w_down->ne[2] == 1 && w_down->ne[3] == 1);
    GGML_ASSERT(w_down->ne[0] % ggml_blck_size(w_down->type) == 0);
    GGML_ASSERT(w_down->nb[0] == ggml_type_size(w_down->type));

    int32_t hc_inj = 0;
    if (w_inject) {
        GGML_ASSERT(w_inject->type == GGML_TYPE_BF16 || w_inject->type == GGML_TYPE_Q8_0 || w_inject->type == GGML_TYPE_Q5_K);
        GGML_ASSERT(w_inject->ne[0] == hc*n_embd && w_inject->ne[1] == hc && w_inject->ne[2] == 1 && w_inject->ne[3] == 1);
        GGML_ASSERT(w_inject->ne[0] % ggml_blck_size(w_inject->type) == 0);
        GGML_ASSERT(w_inject->nb[0] == ggml_type_size(w_inject->type));
        hc_inj = (int32_t) hc;
    }

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (R + hc_inj + hc)*T);

    ggml_set_op_params_f32(result, 0, eps);
    ggml_set_op_params_i32(result, 1, hc_inj);
    ggml_set_op_params_f32(result, 2, lo_scale);
    ggml_set_op_params_f32(result, 3, inj_scale);

    result->op     = GGML_OP_DSV4_HC_DOWN;
    result->src[0] = x;
    result->src[1] = w_norm;
    result->src[2] = w_down;
    result->src[3] = w_inject;

    return result;
}

struct ggml_tensor * ggml_dsv4_hc_up(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * w_norm,
        struct ggml_tensor  * down,
        struct ggml_tensor  * w_up,
        float                 out_scale) {
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(w_norm->type == GGML_TYPE_F32);
    GGML_ASSERT(down->type == GGML_TYPE_F32 && down->op == GGML_OP_DSV4_HC_DOWN);
    GGML_ASSERT(w_up->type == GGML_TYPE_BF16 || w_up->type == GGML_TYPE_Q8_0 || w_up->type == GGML_TYPE_Q6_K || w_up->type == GGML_TYPE_Q5_K);

    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t T      = x->ne[2];
    const int64_t R      = w_up->ne[0];
    const int32_t hc_inj = ggml_get_op_params_i32(down, 1);

    GGML_ASSERT(ggml_is_contiguous(x));
    GGML_ASSERT(w_norm->ne[0] == n_embd && w_norm->ne[1] == hc);
    GGML_ASSERT(down->src[0] == x && down->src[1] == w_norm);
    GGML_ASSERT(down->ne[0] == (R + hc_inj + hc)*T);
    GGML_ASSERT(w_up->ne[1] == hc*n_embd && w_up->ne[2] == 1 && w_up->ne[3] == 1);
    GGML_ASSERT(w_up->ne[0] % ggml_blck_size(w_up->type) == 0);
    GGML_ASSERT(w_up->nb[0] == ggml_type_size(w_up->type));

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, T);

    ggml_set_op_params_f32(result, 0, out_scale);
    ggml_set_op_params_i32(result, 1, hc_inj);

    result->op     = GGML_OP_DSV4_HC_UP;
    result->src[0] = x;
    result->src[1] = w_norm;
    result->src[2] = down;
    result->src[3] = w_up;

    return result;
}

// ggml_top_k_mask

struct ggml_tensor * ggml_top_k_mask(
        struct ggml_context * ctx,
        struct ggml_tensor  * mask,
        struct ggml_tensor  * top_k,
        struct ggml_tensor  * score,
        struct ggml_tensor  * blocks,
        struct ggml_tensor  * extra) {
    GGML_ASSERT(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32);
    GGML_ASSERT(mask->nb[0] == ggml_type_size(mask->type));
    GGML_ASSERT(top_k->type == GGML_TYPE_I32);
    GGML_ASSERT(top_k->ne[1] % mask->ne[1] == 0 && top_k->ne[2] % mask->ne[2] == 0 && top_k->ne[3] % mask->ne[3] == 0);

    if (score) {
        GGML_ASSERT(score->type == GGML_TYPE_F32);
        GGML_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    }

    if (blocks) {
        GGML_ASSERT(blocks->type == GGML_TYPE_I32);
        GGML_ASSERT(blocks->ne[2] == 1 && blocks->ne[3] == 1);
        GGML_ASSERT(!score || blocks->ne[1] == score->ne[0]);
    }

    if (extra) {
        GGML_ASSERT(extra->type == GGML_TYPE_I32);
        GGML_ASSERT(extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]);
    }

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, mask->type, mask->ne[0], top_k->ne[1], top_k->ne[2], top_k->ne[3]);

    result->op     = GGML_OP_TOP_K_MASK;
    result->src[0] = mask;
    result->src[1] = top_k;
    result->src[2] = score;
    result->src[3] = blocks;
    result->src[4] = extra;

    return result;
}

struct ggml_tensor * ggml_top_k_mask_packed_mrange(
        struct ggml_context * ctx,
        struct ggml_tensor  * mrange,
        struct ggml_tensor  * top_k,
        int64_t               n_kv) {
    GGML_ASSERT(mrange != NULL && mrange->type == GGML_TYPE_I32 && mrange->ne[0] == 2 && mrange->nb[0] == sizeof(int32_t));
    GGML_ASSERT(top_k != NULL && top_k->type == GGML_TYPE_I32 && top_k->nb[0] == sizeof(int32_t));
    GGML_ASSERT(top_k->ne[1] % mrange->ne[1] == 0 && top_k->ne[2] % mrange->ne[2] == 0 && top_k->ne[3] % mrange->ne[3] == 0);
    GGML_ASSERT(n_kv > 0 && n_kv <= INT32_MAX && (n_kv % 32) == 0);

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_kv / 32, top_k->ne[1], top_k->ne[2], top_k->ne[3]);

    result->op     = GGML_OP_TOP_K_MASK;
    result->src[0] = mrange;
    result->src[1] = top_k;
    ggml_set_op_params_i32(result, 0, 3);
    ggml_set_op_params_i32(result, 1, (int32_t) n_kv);

    return result;
}

struct ggml_tensor * ggml_sampler_grammar_bitmask(
        struct ggml_context * ctx,
        struct ggml_tensor  * logits,
        struct ggml_tensor  * bitmask) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(logits->nb[0] == sizeof(float));
    GGML_ASSERT(bitmask->type == GGML_TYPE_I32);
    GGML_ASSERT(bitmask->nb[0] == sizeof(int32_t));
    GGML_ASSERT(bitmask->ne[0] >= (logits->ne[0] + 31) / 32);
    GGML_ASSERT(bitmask->ne[1] % logits->ne[1] == 0 && bitmask->ne[2] % logits->ne[2] == 0 && bitmask->ne[3] % logits->ne[3] == 0);

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, logits->ne[0], bitmask->ne[1], bitmask->ne[2], bitmask->ne[3]);

    result->op     = GGML_OP_TOP_K_MASK;
    result->src[0] = logits;
    result->src[1] = bitmask;
    ggml_set_op_params_i32(result, 0, 1);

    return result;
}

struct ggml_tensor * ggml_sampler_penalties_rows(
        struct ggml_context * ctx,
        struct ggml_tensor  * logits,
        struct ggml_tensor  * step_meta,
        struct ggml_tensor  * base_table,
        float                 penalty_repeat,
        float                 penalty_freq,
        float                 penalty_present) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(logits->nb[0] == sizeof(float));
    GGML_ASSERT(step_meta->type == GGML_TYPE_I32);
    GGML_ASSERT(step_meta->ne[0] == 4);
    GGML_ASSERT(step_meta->ne[1] >= logits->ne[1] && step_meta->ne[2] == logits->ne[2] && step_meta->ne[3] == logits->ne[3]);
    GGML_ASSERT(base_table->type == GGML_TYPE_I32);
    GGML_ASSERT(base_table->ne[0] == 2 && base_table->ne[1] >= 1 && base_table->ne[2] == 1 && base_table->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, logits->ne[0], logits->ne[1], logits->ne[2], logits->ne[3]);

    result->op     = GGML_OP_TOP_K_MASK;
    result->src[0] = logits;
    result->src[1] = step_meta;
    result->src[3] = base_table;
    ggml_set_op_params_i32(result, 0, 2);
    ggml_set_op_params_f32(result, 1, penalty_repeat);
    ggml_set_op_params_f32(result, 2, penalty_freq);
    ggml_set_op_params_f32(result, 3, penalty_present);

    return result;
}

// ggml_top_k_rows_packed

struct ggml_tensor * ggml_top_k_rows_packed(
        struct ggml_context * ctx,
        struct ggml_tensor  * top_k,
        struct ggml_tensor  * score,
        struct ggml_tensor  * blocks,
        struct ggml_tensor  * extra,
        int64_t               n_kv,
        int64_t               n_res,
        int32_t               n_group,
        bool                  emit_bits) {
    GGML_ASSERT(top_k && top_k->type == GGML_TYPE_I32 && ggml_is_contiguous_rows(top_k));
    GGML_ASSERT(n_kv > 0 && n_kv <= INT32_MAX);
    GGML_ASSERT(n_res > 0 && n_res <= INT32_MAX && n_res % 256 == 0);
    GGML_ASSERT(n_group >= 1 && n_group <= 32);
    GGML_ASSERT(top_k->ne[1] % n_group == 0);
    // Callers needing exact retention size n_res >= min(n_kv, n_group*(K*kpool + n_extra));
    // any excess beyond n_res deterministically truncates to the lowest n_res cell ids.

    if (score) {
        GGML_ASSERT(score->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(score));
        GGML_ASSERT(score->ne[0] >= top_k->ne[0]);
        GGML_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    }
    if (blocks) {
        GGML_ASSERT(blocks->type == GGML_TYPE_I32 && ggml_is_contiguous_rows(blocks));
        GGML_ASSERT(blocks->ne[0] >= 1 && blocks->ne[2] == 1 && blocks->ne[3] == 1);
        GGML_ASSERT(!score || blocks->ne[1] == score->ne[0]);
    }
    if (extra) {
        GGML_ASSERT(extra->type == GGML_TYPE_I32 && ggml_is_contiguous_rows(extra));
        GGML_ASSERT(extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]);
    }

    const int64_t n_grp1   = top_k->ne[1] / n_group;
    const int64_t n_groups = n_grp1 * top_k->ne[2] * top_k->ne[3];
    const int64_t bits_i32 = emit_bits ? (int64_t) n_group * (n_res / 32) : 0;
    const int64_t total_i32 = n_groups * (n_res + bits_i32 + 1);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, total_i32);
    result->op     = GGML_OP_TOP_K_ROWS_PACKED;
    result->src[0] = top_k;
    result->src[1] = score;
    result->src[2] = blocks;
    result->src[3] = extra;

    ggml_set_op_params_i32(result, 0, (int32_t) n_kv);
    ggml_set_op_params_i32(result, 1, (int32_t) n_res);
    ggml_set_op_params_i32(result, 2, n_group);
    ggml_set_op_params_i32(result, 3, emit_bits ? 1 : 0);

    return result;
}

struct ggml_tensor * ggml_top_k_rows_packed_rows(
        struct ggml_context * ctx,
        struct ggml_tensor  * packed) {
    GGML_ASSERT(packed && packed->op == GGML_OP_TOP_K_ROWS_PACKED);
    const struct ggml_tensor * top_k = packed->src[0];
    const int64_t n_res   = ggml_get_op_params_i32(packed, 1);
    const int32_t n_group = ggml_get_op_params_i32(packed, 2);
    const int64_t n_grp1  = top_k->ne[1] / n_group;
    const size_t  s1      = (size_t) n_res * sizeof(int32_t);
    const size_t  s2      = (size_t) n_grp1 * s1;
    const size_t  s3      = (size_t) top_k->ne[2] * s2;
    return ggml_view_4d(ctx, packed, n_res, n_grp1, top_k->ne[2], top_k->ne[3], s1, s2, s3, 0);
}

struct ggml_tensor * ggml_top_k_rows_packed_bits(
        struct ggml_context * ctx,
        struct ggml_tensor  * packed) {
    GGML_ASSERT(packed && packed->op == GGML_OP_TOP_K_ROWS_PACKED);
    if (ggml_get_op_params_i32(packed, 3) == 0) {
        return NULL;
    }
    const struct ggml_tensor * top_k = packed->src[0];
    const int64_t n_res    = ggml_get_op_params_i32(packed, 1);
    const int32_t n_group  = ggml_get_op_params_i32(packed, 2);
    const int64_t n_grp1   = top_k->ne[1] / n_group;
    const int64_t n_groups = n_grp1 * top_k->ne[2] * top_k->ne[3];
    const int64_t w_row    = n_res / 32;
    const size_t  off      = (size_t) n_groups * n_res * sizeof(int32_t);
    const size_t  s1       = (size_t) w_row * sizeof(int32_t);
    const size_t  s2       = (size_t) top_k->ne[1] * s1;
    const size_t  s3       = (size_t) top_k->ne[2] * s2;
    return ggml_view_4d(ctx, packed, w_row, top_k->ne[1], top_k->ne[2], top_k->ne[3], s1, s2, s3, off);
}

struct ggml_tensor * ggml_top_k_rows_packed_counts(
        struct ggml_context * ctx,
        struct ggml_tensor  * packed) {
    GGML_ASSERT(packed && packed->op == GGML_OP_TOP_K_ROWS_PACKED);
    const struct ggml_tensor * top_k = packed->src[0];
    const int64_t n_res    = ggml_get_op_params_i32(packed, 1);
    const int32_t n_group  = ggml_get_op_params_i32(packed, 2);
    const int32_t emit     = ggml_get_op_params_i32(packed, 3);
    const int64_t n_grp1   = top_k->ne[1] / n_group;
    const int64_t n_groups = n_grp1 * top_k->ne[2] * top_k->ne[3];
    const int64_t bits_i32 = emit ? (int64_t) n_group * (n_res / 32) : 0;
    const size_t  off      = (size_t) n_groups * (n_res + bits_i32) * sizeof(int32_t);
    const size_t  s1       = (size_t) n_grp1 * sizeof(int32_t);
    const size_t  s2       = (size_t) top_k->ne[2] * s1;
    return ggml_view_3d(ctx, packed, n_grp1, top_k->ne[2], top_k->ne[3], s1, s2, off);
}

bool ggml_qsa_pool_update_types_ok(enum ggml_type raw, enum ggml_type pooled) {
    return (raw == GGML_TYPE_F16 || raw == GGML_TYPE_Q8_0) && (pooled == GGML_TYPE_F16 || pooled == GGML_TYPE_Q8_0);
}

struct ggml_tensor * ggml_qsa_pool_update(
        struct ggml_context * ctx,
        struct ggml_tensor  * pooled,
        struct ggml_tensor  * raw,
        struct ggml_tensor  * norm_w,
        struct ggml_tensor  * src_idxs,
        struct ggml_tensor  * dst_rows,
        struct ggml_tensor  * pos,
        struct ggml_tensor  * freq_factors,
        float                 eps_norm,
        int32_t               n_dims,
        int32_t               rope_mode,
        int32_t               n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        const int32_t       * sections,
        int32_t               n_offs,
        bool                  truncate) {
    GGML_ASSERT(raw && pooled && src_idxs && dst_rows && pos);
    GGML_ASSERT(raw->type == GGML_TYPE_F16 || raw->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(pooled->type == GGML_TYPE_F16 || pooled->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(raw->ne[0] == pooled->ne[0] && raw->ne[0] > 0 && raw->ne[0] % 2 == 0);
    GGML_ASSERT(raw->type != GGML_TYPE_Q8_0 || raw->ne[0] % QK8_0 == 0);
    GGML_ASSERT(pooled->type != GGML_TYPE_Q8_0 || pooled->ne[0] % QK8_0 == 0);
    GGML_ASSERT(raw->ne[2] == 1 && raw->ne[3] == 1 && pooled->ne[2] == 1 && pooled->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous_rows(raw) && ggml_is_contiguous_rows(pooled));
    GGML_ASSERT(!norm_w || (norm_w->type == GGML_TYPE_F32 && norm_w->ne[0] == raw->ne[0] &&
                            norm_w->ne[1] == 1 && norm_w->ne[2] == 1 && norm_w->ne[3] == 1 && ggml_is_contiguous(norm_w)));
    GGML_ASSERT(src_idxs->type == GGML_TYPE_I32 && src_idxs->ne[0] >= 1 &&
                src_idxs->ne[2] == 1 && src_idxs->ne[3] == 1 && ggml_is_contiguous_rows(src_idxs));
    GGML_ASSERT(dst_rows->type == GGML_TYPE_I64 && dst_rows->ne[0] == src_idxs->ne[1] &&
                dst_rows->ne[1] == 1 && dst_rows->ne[2] == 1 && dst_rows->ne[3] == 1 && ggml_is_contiguous(dst_rows));
    GGML_ASSERT(pos->type == GGML_TYPE_I32 && ggml_is_contiguous(pos));
    GGML_ASSERT(pos->ne[0] >= ((rope_mode & GGML_ROPE_TYPE_MROPE) ? 4 * dst_rows->ne[0] : dst_rows->ne[0]));
    GGML_ASSERT(n_dims >= 0 && n_dims % 2 == 0 && n_offs >= 0 && n_offs % 2 == 0 && n_offs + n_dims <= raw->ne[0]);
    GGML_ASSERT(rope_mode != GGML_ROPE_TYPE_VISION);
    GGML_ASSERT(!freq_factors || (freq_factors->type == GGML_TYPE_F32 && freq_factors->ne[0] >= n_dims / 2 &&
                                  ggml_is_contiguous(freq_factors)));

    int32_t sects[4] = { 0, 0, 0, 0 };
    if (sections != NULL) {
        memcpy(sects, sections, sizeof(sects));
    }
    if (n_dims > 0 && (rope_mode & GGML_ROPE_TYPE_MROPE)) {
        GGML_ASSERT(sects[0] > 0 || sects[1] > 0 || sects[2] > 0);
    }

    struct ggml_tensor * result = ggml_view_tensor(ctx, pooled);
    result->op     = GGML_OP_QSA_POOL_UPDATE;
    result->src[0] = raw;
    result->src[1] = norm_w;
    result->src[2] = src_idxs;
    result->src[3] = dst_rows;
    result->src[4] = pos;
    result->src[5] = pooled;
    result->src[6] = freq_factors;

    int32_t params[16] = { 0 };
    memcpy(params +  0, &eps_norm,    sizeof(float));
    params[1]  = n_dims;
    params[2]  = rope_mode;
    params[3]  = !truncate;
    params[4]  = n_ctx_orig;
    memcpy(params +  5, &freq_base,   sizeof(float));
    memcpy(params +  6, &freq_scale,  sizeof(float));
    memcpy(params +  7, &ext_factor,  sizeof(float));
    memcpy(params +  8, &attn_factor, sizeof(float));
    memcpy(params +  9, &beta_fast,   sizeof(float));
    memcpy(params + 10, &beta_slow,   sizeof(float));
    memcpy(params + 11, sects,        sizeof(sects));
    params[15] = n_offs;
    ggml_set_op_params(result, params, sizeof(params));

    return result;
}

struct ggml_tensor * ggml_qwen4_attn_gate_mul(
        struct ggml_context * ctx,
        struct ggml_tensor  * cur,
        struct ggml_tensor  * q_full,
        int32_t               head_dim) {
    GGML_ASSERT(cur && q_full);
    GGML_ASSERT(cur->type == GGML_TYPE_F32 && q_full->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(cur) && ggml_is_contiguous(q_full));
    GGML_ASSERT(head_dim > 0 && cur->ne[0] % head_dim == 0);
    GGML_ASSERT(q_full->ne[0] == 2 * cur->ne[0]);
    GGML_ASSERT(q_full->ne[1] == cur->ne[1] && q_full->ne[2] == cur->ne[2] && q_full->ne[3] == cur->ne[3]);

    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, cur->ne);
    result->op     = GGML_OP_QWEN4_ATTN_GATE_MUL;
    result->src[0] = cur;
    result->src[1] = q_full;

    ggml_set_op_params_i32(result, 0, head_dim);
    return result;
}

struct ggml_tensor * ggml_qwen4_mtp_comb(
        struct ggml_context * ctx,
        struct ggml_tensor  * token,
        struct ggml_tensor  * hidden,
        struct ggml_tensor  * w_enorm,
        struct ggml_tensor  * w_hnorm,
        struct ggml_tensor  * su_eh,
        float                 eps,
        int32_t               hc) {
    GGML_ASSERT(token && hidden && w_enorm && w_hnorm);
    GGML_ASSERT(token->type == GGML_TYPE_F32 && hidden->type == GGML_TYPE_F32);
    GGML_ASSERT(w_enorm->type == GGML_TYPE_F32 || w_enorm->type == GGML_TYPE_F16 || w_enorm->type == GGML_TYPE_BF16);
    GGML_ASSERT(w_hnorm->type == GGML_TYPE_F32 || w_hnorm->type == GGML_TYPE_F16 || w_hnorm->type == GGML_TYPE_BF16);
    GGML_ASSERT(ggml_is_contiguous(token) && ggml_is_contiguous(hidden));
    GGML_ASSERT(ggml_is_contiguous(w_enorm) && ggml_is_contiguous(w_hnorm));
    GGML_ASSERT(eps >= 0.0f && hc > 0 && hc <= 16);

    const int64_t E = token->ne[0];
    const int64_t W = token->ne[1];
    GGML_ASSERT(E > 0 && W > 0 && token->ne[2] == 1 && token->ne[3] == 1);
    GGML_ASSERT(ggml_nelements(hidden) == E * hc * W);
    GGML_ASSERT(w_enorm->ne[0] == E && ggml_nelements(w_enorm) == E);
    GGML_ASSERT(w_hnorm->ne[0] == E && (ggml_nelements(w_hnorm) == E || (w_hnorm->ne[1] == hc && ggml_nelements(w_hnorm) == E * hc)));
    if (su_eh) {
        GGML_ASSERT(su_eh->type == GGML_TYPE_F32 && ggml_is_contiguous(su_eh));
        GGML_ASSERT(su_eh->ne[0] == 2 * E && (ggml_nelements(su_eh) == 2 * E || (su_eh->ne[1] == hc && ggml_nelements(su_eh) == 2 * E * hc)));
    }

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * E, hc, W);
    result->op     = GGML_OP_QWEN4_MTP_COMB;
    result->src[0] = token;
    result->src[1] = hidden;
    result->src[2] = w_enorm;
    result->src[3] = w_hnorm;
    result->src[4] = su_eh;

    int32_t params[2] = { 0, hc };
    memcpy(params + 0, &eps, sizeof(float));
    ggml_set_op_params(result, params, sizeof(params));
    return result;
}

struct ggml_tensor * ggml_gumbel_sample(
        struct ggml_context * ctx,
        struct ggml_tensor  * logits,
        struct ggml_tensor  * keys) {
    GGML_ASSERT(logits && keys);
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && keys->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(logits) && ggml_is_contiguous(keys));
    GGML_ASSERT(logits->ne[2] == 1 && logits->ne[3] == 1 && logits->ne[0] > 0 && logits->ne[1] > 0);
    GGML_ASSERT(keys->ne[0] == 2 && keys->ne[1] == logits->ne[1] && keys->ne[2] == 1 && keys->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, logits->ne[1]);
    result->op     = GGML_OP_GUMBEL_SAMPLE;
    result->src[0] = logits;
    result->src[1] = keys;
    return result;
}

struct ggml_tensor * ggml_dflash2_conv(
        struct ggml_context * ctx,
        struct ggml_tensor  * hidden,
        struct ggml_tensor  * dynamic,
        struct ggml_tensor  * base,
        int32_t               n_blocks,
        int32_t               kernel_size,
        int32_t               group_size,
        int32_t               side) {
    GGML_ASSERT(hidden && dynamic && base);
    GGML_ASSERT(hidden->type == GGML_TYPE_F32 && dynamic->type == GGML_TYPE_F32 && base->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(hidden) && ggml_is_contiguous(dynamic) && ggml_is_contiguous(base));
    GGML_ASSERT(n_blocks > 0 && kernel_size > 0 && group_size > 0 && (side == 0 || side == 1));

    const int64_t C        = hidden->ne[0];
    const int64_t n_tokens = hidden->ne[1];
    GGML_ASSERT(C > 0 && C % group_size == 0);
    GGML_ASSERT(n_tokens > 0 && n_tokens % n_blocks == 0 && hidden->ne[2] == 1 && hidden->ne[3] == 1);

    const int64_t G = C / group_size;
    const int64_t B = n_tokens / n_blocks;
    GGML_ASSERT(dynamic->ne[0] == 2 * kernel_size * G && dynamic->ne[1] == n_tokens && dynamic->ne[2] == 1 && dynamic->ne[3] == 1);
    GGML_ASSERT(base->ne[0] == C && base->ne[1] == kernel_size && base->ne[2] == 2 && base->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, hidden->ne);
    result->op     = GGML_OP_DFLASH2_CONV;
    result->src[0] = hidden;
    result->src[1] = dynamic;
    result->src[2] = base;

    int32_t params[5] = { (int32_t) B, n_blocks, kernel_size, group_size, side };
    ggml_set_op_params(result, params, sizeof(params));
    return result;
}

// ggml_gdp_net

static bool gdp_mul(int64_t a, int64_t b, int64_t * r) {
    if (a < 0 || b < 0 || (a != 0 && b > INT64_MAX / a)) {
        return false;
    }
    *r = a * b;
    return true;
}

// the view offset chain and every present data pointer are multiples of `a` bytes
static bool gdp_aligned(const struct ggml_tensor * t, size_t a) {
    const struct ggml_tensor * cur = t;
    for (int depth = 0; cur != NULL; ++depth) {
        if (depth >= 64) {
            return false;
        }
        if (cur->view_src != NULL && cur->view_offs % a != 0) {
            return false;
        }
        if (cur->data != NULL && (uintptr_t) cur->data % a != 0) {
            return false;
        }
        cur = cur->view_src;
    }
    return true;
}

// q, k, v: rows of floats, strides and the view offset multiples of the element size
static bool gdp_float_view_ok(const struct ggml_tensor * t) {
    if (t->nb[0] != sizeof(float) || !ggml_is_contiguous_rows(t)) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (t->nb[i] % sizeof(float) != 0) {
            return false;
        }
    }
    return gdp_aligned(t, sizeof(float));
}

// shared by the constructor and ggml_gdp_net_valid; out_ne = the result's ne[0], ne[1]
static bool gdp_net_check(
        const struct ggml_tensor * q, const struct ggml_tensor * k, const struct ggml_tensor * v,
        const struct ggml_tensor * beta, const struct ggml_tensor * decay, const struct ggml_tensor * state,
        const struct ggml_tensor * lens, int64_t n_snap, int64_t out_ne[2]) {
    if (!q || !k || !v || !beta || !decay || !state) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
        beta->type != GGML_TYPE_F32 || decay->type != GGML_TYPE_F32 || state->type != GGML_TYPE_F32) {
        return false;
    }
    if (!gdp_float_view_ok(q) || !gdp_float_view_ok(k) || !gdp_float_view_ok(v)) {
        return false;
    }
    const struct ggml_tensor * flat[3] = { beta, decay, state };
    for (int i = 0; i < 3; ++i) {
        if (!ggml_is_contiguous(flat[i]) || !gdp_aligned(flat[i], sizeof(float))) {
            return false;
        }
    }
    if (n_snap < 1 || n_snap > GGML_GDP_MAX_SNAP) {
        return false;
    }

    const int64_t D  = q->ne[0];
    const int64_t H  = q->ne[1];
    const int64_t N  = q->ne[2];
    const int64_t R  = k->ne[2];
    const int64_t Dv = v->ne[0];
    const int64_t S  = state->ne[3];

    if (D < 1 || D > 4096 || Dv < 1 || Dv > 4096 || R < 1 || R > 16 || H < 1 || H > 65535 || S < 1 || S > 65535 || N < 1) {
        return false;
    }
    if (q->ne[3] != 1 || k->ne[3] != N || v->ne[3] != N || k->ne[0] != D || k->ne[1] != H ||
        v->ne[1] != H || v->ne[2] != R) {
        return false;
    }
    if (beta->ne[0] != H || beta->ne[1] != R || beta->ne[2] != N || beta->ne[3] != 1 ||
        decay->ne[0] != H || decay->ne[1] != N || decay->ne[2] != 1 || decay->ne[3] != 1 ||
        state->ne[0] != D || state->ne[1] != Dv || state->ne[2] != H) {
        return false;
    }
    if (N % S != 0 || N / S > GGML_GDP_MAX_TOKENS_PER_SEQ) {
        return false;
    }
    if (lens != NULL && (lens->type != GGML_TYPE_I32 || !ggml_is_contiguous(lens) || ggml_nelements(lens) != S ||
            !gdp_aligned(lens, sizeof(int32_t)))) {
        return false;
    }

    // result [Dv*H, N + n_snap*D*S] F32: every product checked, and the byte count must fit
    int64_t snap_rows, rows, ne0, elems, bytes;
    if (!gdp_mul(n_snap, D, &snap_rows) || !gdp_mul(snap_rows, S, &snap_rows) || snap_rows > INT64_MAX - N) {
        return false;
    }
    rows = N + snap_rows;
    if (!gdp_mul(Dv, H, &ne0) || !gdp_mul(ne0, rows, &elems) || !gdp_mul(elems, (int64_t) sizeof(float), &bytes)) {
        return false;
    }
    if ((uint64_t) bytes > (uint64_t) SIZE_MAX) {
        return false;
    }
    out_ne[0] = ne0;
    out_ne[1] = rows;
    return true;
}

int64_t ggml_gdp_tapefold_tape_elems_per_tok(int64_t H, int64_t D, int64_t Dv, int64_t R) {
    if (H < 1 || D < 1 || Dv < 1 || R < 1) {
        return 0;
    }
    int64_t kv_sum, r_kv, head_elems, tok_elems;
    if (D > INT64_MAX - Dv) {
        return 0;
    }
    kv_sum = D + Dv;
    if (!gdp_mul(R, kv_sum, &r_kv) || r_kv > INT64_MAX - D) {
        return 0;
    }
    const int64_t c_head = D + r_kv;
    if (c_head > INT64_MAX - R - 1) {
        return 0;
    }
    head_elems = c_head + R + 1;
    if (!gdp_mul(H, head_elems, &tok_elems)) {
        return 0;
    }
    return tok_elems;
}

static bool gdp_tf_f32_2d_rows_ok(const struct ggml_tensor * t, int64_t n0, int64_t n1) {
    return t != NULL && t->type == GGML_TYPE_F32 &&
           t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == 1 && t->ne[3] == 1 &&
           t->nb[0] == sizeof(float) && ggml_is_contiguous_rows(t) &&
           t->nb[1] >= (size_t) n0 * sizeof(float) && (t->nb[1] % sizeof(float)) == 0 &&
           gdp_aligned(t, sizeof(float));
}

static bool gdp_tf_f32_contig_2d(const struct ggml_tensor * t, int64_t n0, int64_t n1) {
    return t != NULL && t->type == GGML_TYPE_F32 &&
           t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == 1 && t->ne[3] == 1 &&
           ggml_is_contiguous(t) && gdp_aligned(t, sizeof(float));
}

static bool gdp_tapefold_check(
        const struct ggml_tensor * state,
        const struct ggml_tensor * conv_state,
        const struct ggml_tensor * tape,
        const struct ggml_tensor * conv_w,
        const struct ggml_tensor * ctrl,
        const struct ggml_tensor * lparams,
        const struct ggml_tensor * raw_q,
        const struct ggml_tensor * raw_k,
        const struct ggml_tensor * raw_v,
        const struct ggml_tensor * raw_beta,
        const struct ggml_tensor * raw_alpha,
        const struct ggml_tensor * raw_wg,
        int64_t H, int64_t D, int64_t Dv, int64_t R, int64_t T, int64_t max_tape,
        float l2_eps, float rms_eps, float decay_min,
        int64_t out_ne[2]) {
    if (H < 1 || H > 256 || D < 1 || D > 4096 || Dv < 1 || Dv > 4096 || R < 1 || R > 16) {
        return false;
    }
    if (max_tape < 1 || max_tape > GGML_GDP_TAPE_MAX_TOK || T < 0 || T > max_tape) {
        return false;
    }
    if (!isfinite(l2_eps) || l2_eps <= 0.0f || !isfinite(rms_eps) || rms_eps <= 0.0f || !isfinite(decay_min)) {
        return false;
    }
    if (!state || !conv_state || !tape || !conv_w || !ctrl) {
        return false;
    }
    if (ctrl->type != GGML_TYPE_I32 || ctrl->ne[0] != GGML_GDP_TF_CTRL_STRIDE ||
            ctrl->ne[1] < 1 || ctrl->ne[1] > 65535 || ctrl->ne[2] != 1 || ctrl->ne[3] != 1 ||
            !ggml_is_contiguous(ctrl) || !gdp_aligned(ctrl, sizeof(int32_t))) {
        return false;
    }
    const int64_t S = ctrl->ne[1];
    const int64_t mem_size = state->ne[1];
    if (mem_size < 1 || mem_size > 65535) {
        return false;
    }

    int64_t k_conv = conv_w->ne[0];
    if (k_conv < 2 || k_conv > 16) {
        return false;
    }

    int64_t d_dv, state_w, c_head, c_conv, conv_st_w, tape_tok, tape_w;
    if (!gdp_mul(D, Dv, &d_dv) || !gdp_mul(d_dv, H, &state_w)) {
        return false;
    }
    if (!gdp_mul(R, D + Dv, &c_head) || c_head > INT64_MAX - D) {
        return false;
    }
    c_head += D;
    if (!gdp_mul(H, c_head, &c_conv) || !gdp_mul(k_conv - 1, c_conv, &conv_st_w)) {
        return false;
    }
    tape_tok = ggml_gdp_tapefold_tape_elems_per_tok(H, D, Dv, R);
    if (tape_tok <= 0 || !gdp_mul(2 * max_tape, tape_tok, &tape_w)) {
        return false;
    }

    if (!gdp_tf_f32_2d_rows_ok(state, state_w, mem_size) ||
        !gdp_tf_f32_2d_rows_ok(conv_state, conv_st_w, mem_size) ||
        !gdp_tf_f32_2d_rows_ok(tape, tape_w, mem_size) ||
        !gdp_tf_f32_contig_2d(conv_w, k_conv, c_conv)) {
        return false;
    }

    if (T == 0) {
        if (lparams != NULL || raw_q != NULL || raw_k != NULL || raw_v != NULL ||
            raw_beta != NULL || raw_alpha != NULL || raw_wg != NULL) {
            return false;
        }
        out_ne[0] = 1;
        out_ne[1] = 1;
        return true;
    }

    int64_t N, d_h, d_h_r, dv_h, dv_h_r, h_r, lp_w, elems, bytes;
    if (!gdp_mul(T, S, &N) || !gdp_mul(D, H, &d_h) || !gdp_mul(d_h, R, &d_h_r) ||
        !gdp_mul(Dv, H, &dv_h) || !gdp_mul(dv_h, R, &dv_h_r) || !gdp_mul(H, R, &h_r) ||
        dv_h > INT64_MAX - 2 * H) {
        return false;
    }
    lp_w = dv_h + 2 * H;

    if (!gdp_tf_f32_contig_2d(lparams, lp_w, 1) ||
        !gdp_tf_f32_contig_2d(raw_q, d_h, N) ||
        !gdp_tf_f32_contig_2d(raw_k, d_h_r, N) ||
        !gdp_tf_f32_contig_2d(raw_v, dv_h_r, N) ||
        !gdp_tf_f32_contig_2d(raw_beta, h_r, N) ||
        !gdp_tf_f32_contig_2d(raw_alpha, H, N) ||
        !gdp_tf_f32_contig_2d(raw_wg, dv_h, N)) {
        return false;
    }

    if (!gdp_mul(dv_h, N, &elems) || !gdp_mul(elems, (int64_t) sizeof(float), &bytes) ||
        (uint64_t) bytes > (uint64_t) SIZE_MAX) {
        return false;
    }
    out_ne[0] = dv_h;
    out_ne[1] = N;
    return true;
}

bool ggml_gdp_net_valid(const struct ggml_tensor * op) {
    if (op == NULL || op->op != GGML_OP_GDP_NET || op->type != GGML_TYPE_F32) {
        return false;
    }
    const int32_t mode = ggml_get_op_params_i32(op, 1);
    int64_t ne[2];
    if (mode == GGML_GDP_MODE_TAPEFOLD) {
        const int32_t max_tape = ggml_get_op_params_i32(op, 0);
        const int32_t H        = ggml_get_op_params_i32(op, 2);
        const int32_t D        = ggml_get_op_params_i32(op, 3);
        const int32_t Dv       = ggml_get_op_params_i32(op, 4);
        const int32_t R        = ggml_get_op_params_i32(op, 5);
        const int32_t T        = ggml_get_op_params_i32(op, 6);
        const float   l2_eps   = ggml_get_op_params_f32(op, 7);
        const float   rms_eps  = ggml_get_op_params_f32(op, 8);
        const float   dec_min  = ggml_get_op_params_f32(op, 9);
        if (!gdp_tapefold_check(
                op->src[0], op->src[1], op->src[2], op->src[3], op->src[4], op->src[5],
                op->src[6], op->src[7], op->src[8], op->src[9], op->src[10], op->src[11],
                H, D, Dv, R, T, max_tape, l2_eps, rms_eps, dec_min, ne)) {
            return false;
        }
        return op->ne[0] == ne[0] && op->ne[1] == ne[1] && op->ne[2] == 1 && op->ne[3] == 1 &&
               ggml_is_contiguous(op) && gdp_aligned(op, sizeof(float));
    }
    if (mode != GGML_GDP_MODE_STANDARD) {
        return false;
    }
    const int32_t n_snap = ggml_get_op_params_i32(op, 0);
    if (!gdp_net_check(op->src[0], op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6], n_snap, ne)) {
        return false;
    }
    return op->ne[0] == ne[0] && op->ne[1] == ne[1] && op->ne[2] == 1 && op->ne[3] == 1 && ggml_is_contiguous(op) &&
           gdp_aligned(op, sizeof(float)); // the destination is written as float*
}

struct ggml_tensor * ggml_gdp_net(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * beta,
        struct ggml_tensor  * decay,
        struct ggml_tensor  * state,
        int64_t               n_snap) {
    int64_t ne2[2];
    GGML_ASSERT(gdp_net_check(q, k, v, beta, decay, state, NULL, n_snap, ne2) && "ggml_gdp_net: invalid shapes, types or strides");

    const int64_t ne[4] = { ne2[0], ne2[1], 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_i32(result, 0, (int32_t) n_snap);
    ggml_set_op_params_i32(result, 1, GGML_GDP_MODE_STANDARD);

    result->op     = GGML_OP_GDP_NET;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = beta;
    result->src[4] = decay;
    result->src[5] = state;

    return result;
}

struct ggml_tensor * ggml_gdp_net_tapefold(
        struct ggml_context * ctx,
        struct ggml_tensor  * state,
        struct ggml_tensor  * conv_state,
        struct ggml_tensor  * tape,
        struct ggml_tensor  * conv_w,
        struct ggml_tensor  * ctrl,
        struct ggml_tensor  * lparams,
        struct ggml_tensor  * raw_q,
        struct ggml_tensor  * raw_k,
        struct ggml_tensor  * raw_v,
        struct ggml_tensor  * raw_beta,
        struct ggml_tensor  * raw_alpha,
        struct ggml_tensor  * raw_wg,
        int64_t               H,
        int64_t               D,
        int64_t               Dv,
        int64_t               R,
        int64_t               T,
        int64_t               max_tape,
        float                 l2_eps,
        float                 rms_eps,
        float                 decay_min) {
    int64_t ne2[2];
    GGML_ASSERT(gdp_tapefold_check(
            state, conv_state, tape, conv_w, ctrl, lparams,
            raw_q, raw_k, raw_v, raw_beta, raw_alpha, raw_wg,
            H, D, Dv, R, T, max_tape, l2_eps, rms_eps, decay_min, ne2) &&
            "ggml_gdp_net_tapefold: invalid shapes, types or strides");

    const int64_t ne[4] = { ne2[0], ne2[1], 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_i32(result, 0, (int32_t) max_tape);
    ggml_set_op_params_i32(result, 1, GGML_GDP_MODE_TAPEFOLD);
    ggml_set_op_params_i32(result, 2, (int32_t) H);
    ggml_set_op_params_i32(result, 3, (int32_t) D);
    ggml_set_op_params_i32(result, 4, (int32_t) Dv);
    ggml_set_op_params_i32(result, 5, (int32_t) R);
    ggml_set_op_params_i32(result, 6, (int32_t) T);
    ggml_set_op_params_f32(result, 7, l2_eps);
    ggml_set_op_params_f32(result, 8, rms_eps);
    ggml_set_op_params_f32(result, 9, decay_min);

    result->op      = GGML_OP_GDP_NET;
    result->src[0]  = state;
    result->src[1]  = conv_state;
    result->src[2]  = tape;
    result->src[3]  = conv_w;
    result->src[4]  = ctrl;
    result->src[5]  = lparams;
    result->src[6]  = raw_q;
    result->src[7]  = raw_k;
    result->src[8]  = raw_v;
    result->src[9]  = raw_beta;
    result->src[10] = raw_alpha;
    result->src[11] = raw_wg;

    return result;
}

void ggml_gdp_net_set_seq_len(struct ggml_tensor * gdp, struct ggml_tensor * lens) {
    GGML_ASSERT(gdp->op == GGML_OP_GDP_NET && ggml_get_op_params_i32(gdp, 1) == GGML_GDP_MODE_STANDARD);
    GGML_ASSERT(lens->type == GGML_TYPE_I32 && ggml_is_contiguous(lens) && gdp_aligned(lens, sizeof(int32_t)));
    GGML_ASSERT(ggml_nelements(lens) == gdp->src[5]->ne[3]);
    gdp->src[6] = lens;
}

// ggml_m5_res ([M5-RES])

// F32, contiguous, ne = {n0, n1, 1, 1} exactly (the documented shape), 4-byte aligned data and view offset
static bool m5_res_f32_shape(const struct ggml_tensor * t, int64_t n0, int64_t n1) {
    return t != NULL && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
           t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == 1 && t->ne[3] == 1 &&
           (t->data == NULL || (uintptr_t) t->data % sizeof(float) == 0) &&
           (t->view_src == NULL || t->view_offs % sizeof(float) == 0);
}

// shared by the constructor and ggml_m5_res_valid; the shape of the result is derived from the sources
static bool m5_res_check(
        const struct ggml_tensor * streams, const struct ggml_tensor * update, const struct ggml_tensor * mix,
        const struct ggml_tensor * wscale, const struct ggml_tensor * rd0, const struct ggml_tensor * gamma0,
        const struct ggml_tensor * rd1, const struct ggml_tensor * gamma1, float eps, int64_t out_ne[3]) {
    if (streams == NULL || streams->type != GGML_TYPE_F32 || !(eps >= 0.0f)) {
        return false;
    }
    const int64_t E = streams->ne[0];
    const int64_t T = streams->ne[2];
    if (E < 1 || E > GGML_M5_RES_MAX_EMBD || streams->ne[1] != 3 || T < 1 || T > INT32_MAX || streams->ne[3] != 1) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (streams->nb[i] % sizeof(float) != 0) {
            return false;
        }
    }
    if (streams->data != NULL && (uintptr_t) streams->data % sizeof(float) != 0) {
        return false;
    }
    if (streams->view_src != NULL && streams->view_offs % sizeof(float) != 0) {
        return false;
    }
    const bool has_update = update != NULL;
    if (has_update) {
        if (update->type != GGML_TYPE_F32 || update->ne[0] != E || update->ne[1] != T || update->ne[2] != 1 || update->ne[3] != 1 ||
            update->nb[0] != sizeof(float) || update->nb[1] % sizeof(float) != 0 ||
            (update->data != NULL && (uintptr_t) update->data % sizeof(float) != 0) ||
            (update->view_src != NULL && update->view_offs % sizeof(float) != 0)) {
            return false;
        }
        if (!m5_res_f32_shape(mix, 3, 3) || !m5_res_f32_shape(wscale, 3, 1)) {
            return false;
        }
    } else if (mix != NULL || wscale != NULL) {
        return false;
    }
    if (!m5_res_f32_shape(rd0, 3, 1) || !m5_res_f32_shape(gamma0, E, 1)) {
        return false;
    }
    if ((rd1 == NULL) != (gamma1 == NULL)) {
        return false;
    }
    int64_t n_read = 1;
    if (rd1 != NULL) {
        if (!m5_res_f32_shape(rd1, 3, 1) || !m5_res_f32_shape(gamma1, E, 1)) {
            return false;
        }
        n_read = 2;
    }
    out_ne[0] = E;
    out_ne[1] = (has_update ? 3 : 0) + n_read;
    out_ne[2] = T;
    return true;
}

struct ggml_tensor * ggml_m5_res(
        struct ggml_context * ctx,
        struct ggml_tensor  * streams,
        struct ggml_tensor  * update,
        struct ggml_tensor  * mix,
        struct ggml_tensor  * wscale,
        struct ggml_tensor  * rd0,
        struct ggml_tensor  * gamma0,
        struct ggml_tensor  * rd1,
        struct ggml_tensor  * gamma1,
        float                 eps) {
    int64_t ne[3];
    GGML_ASSERT(m5_res_check(streams, update, mix, wscale, rd0, gamma0, rd1, gamma1, eps, ne));

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2]);

    result->op     = GGML_OP_M5_RES;
    result->src[0] = streams;
    result->src[1] = update;
    result->src[2] = mix;
    result->src[3] = wscale;
    result->src[4] = rd0;
    result->src[5] = gamma0;
    result->src[6] = rd1;
    result->src[7] = gamma1;

    int32_t params[3] = { 0, rd1 != NULL ? 2 : 1, update != NULL ? 1 : 0 };
    memcpy(params + 0, &eps, sizeof(float));
    ggml_set_op_params(result, params, sizeof(params));
    return result;
}

bool ggml_m5_res_valid(const struct ggml_tensor * op) {
    if (op == NULL || op->op != GGML_OP_M5_RES || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    float eps;
    memcpy(&eps, op->op_params, sizeof(float));
    int64_t ne[3];
    if (!m5_res_check(op->src[0], op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6], op->src[7], eps, ne)) {
        return false;
    }
    for (int i = 8; i < GGML_MAX_SRC; ++i) {
        if (op->src[i] != NULL) {
            return false;
        }
    }
    const int32_t n_read = ggml_get_op_params_i32(op, 1);
    const int32_t has_up = ggml_get_op_params_i32(op, 2);
    return op->ne[0] == ne[0] && op->ne[1] == ne[1] && op->ne[2] == ne[2] && op->ne[3] == 1 &&
           n_read == (op->src[6] != NULL ? 2 : 1) && has_up == (op->src[1] != NULL ? 1 : 0);
}

struct ggml_tensor * ggml_m5_res_streams(struct ggml_context * ctx, struct ggml_tensor * res) {
    GGML_ASSERT(res->op == GGML_OP_M5_RES && ggml_get_op_params_i32(res, 2) == 1);
    return ggml_view_3d(ctx, res, res->ne[0], 3, res->ne[2], res->nb[1], res->nb[2], 0);
}

struct ggml_tensor * ggml_m5_res_read(struct ggml_context * ctx, struct ggml_tensor * res, int j) {
    GGML_ASSERT(res->op == GGML_OP_M5_RES && j >= 0 && j < ggml_get_op_params_i32(res, 1));
    const int slot = (ggml_get_op_params_i32(res, 2) == 1 ? 3 : 0) + j;
    return ggml_view_2d(ctx, res, res->ne[0], res->ne[2], res->nb[2], (size_t) slot*res->nb[1]);
}

// ggml_m5_moe (Mistral 5 Nano routed experts: up, clamped squared ReLU, down, weighted sum)

int32_t ggml_m5_moe_mode(const struct ggml_tensor * t) {
    GGML_ASSERT(t->op == GGML_OP_M5_MOE);
    return ggml_get_op_params_i32(t, 0);
}

// the one validator of GGML_OP_M5_MOE nodes, see ggml.h; never reads a source it has not checked for NULL
static bool ggml_m5_moe_pos(const struct ggml_tensor * t) {
    return t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0;
}

static bool ggml_m5_moe_valid_group(const struct ggml_tensor * x, const struct ggml_tensor * const * g) {
    const struct ggml_tensor * ids = g[0], * map = g[1], * up = g[2], * dn = g[3], * rs = g[4];
    if (!ids || !up || !dn || !ggml_m5_moe_pos(ids) || !ggml_m5_moe_pos(up) || !ggml_m5_moe_pos(dn)) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(int32_t) ||
            ids->nb[1] < (size_t) ids->ne[0] * sizeof(int32_t) || ids->ne[1] != x->ne[1]) {
        return false;
    }
    if (up->ne[3] != 1 || dn->ne[3] != 1 || up->ne[0] != x->ne[0] || dn->ne[1] != x->ne[0] || up->ne[1] != dn->ne[0] || up->ne[2] != dn->ne[2]) {
        return false;
    }
    for (int i = 0; i < 2; ++i) {   // rows dense in the type, experts at least one matrix apart (extents of every read)
        const struct ggml_tensor * w = i == 0 ? up : dn;
        if (w->nb[0] != ggml_type_size(w->type) || w->ne[0] % ggml_blck_size(w->type) != 0 ||
                w->nb[1] != ggml_row_size(w->type, w->ne[0]) || w->nb[2] < w->nb[1] * (size_t) w->ne[1]) {
            return false;
        }
    }
    if (map && (map->type != GGML_TYPE_F32 || !ggml_is_contiguous(map) || !ggml_m5_moe_pos(map) || map->ne[0] < 2 || map->ne[1] != 1 || map->ne[2] != 1 || map->ne[3] != 1)) {
        return false;
    }
    if (rs && (rs->type != GGML_TYPE_F32 || !ggml_is_contiguous(rs) || rs->ne[0] != ids->ne[0] || rs->ne[1] != ids->ne[1] || rs->ne[2] != 2 || rs->ne[3] != 1)) {
        return false;
    }
    return true;
}

bool ggml_m5_moe_valid(const struct ggml_tensor * t) {
    if (!t || t->op != GGML_OP_M5_MOE || t->type != GGML_TYPE_F32 || !ggml_m5_moe_pos(t)) {
        return false;
    }
    const int32_t mode = ggml_get_op_params_i32(t, 0);
    const float f1 = ggml_get_op_params_f32(t, 1), f2 = ggml_get_op_params_f32(t, 2);
    switch (mode) {
        case GGML_M5_MOE_ACT: {
            const struct ggml_tensor * a = t->src[0];
            return a && a->type == GGML_TYPE_F32 && ggml_is_contiguous(a) && ggml_are_same_shape(a, t) && ggml_is_contiguous(t) &&
                   f1 > 0.0f && f1 < INFINITY;
        }
        case GGML_M5_MOE_REDUCE: {
            const struct ggml_tensor * y0 = t->src[0], * wts = t->src[1], * nw = t->src[2], * y1 = t->src[3];
            if (!y0 || !wts || y0->type != GGML_TYPE_F32 || wts->type != GGML_TYPE_F32 || !ggml_m5_moe_pos(y0) || y0->ne[3] != 1 ||
                    !ggml_is_contiguous(y0) || !ggml_is_contiguous(wts) || ggml_nelements(wts) != y0->ne[1] * y0->ne[2]) {
                return false;
            }
            if (y1 && (y1->type != GGML_TYPE_F32 || !ggml_are_same_shape(y0, y1) || !ggml_is_contiguous(y1))) {
                return false;
            }
            if (nw && (nw->type != GGML_TYPE_F32 || !ggml_is_contiguous(nw) || ggml_nelements(nw) != y0->ne[0] || !(f2 >= 0.0f && f2 < INFINITY))) {
                return false;
            }
            return t->ne[0] == y0->ne[0] && t->ne[1] == y0->ne[2] && t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
        }
        case GGML_M5_MOE_EXPERTS: {
            const struct ggml_tensor * x = t->src[0];
            if (!x || x->type != GGML_TYPE_F32 || !ggml_m5_moe_pos(x) || !ggml_is_contiguous(x) || x->ne[2] != 1 || x->ne[3] != 1 ||
                    !(f1 > 0.0f && f1 < INFINITY) || !ggml_is_contiguous(t)) {
                return false;
            }
            if (!ggml_m5_moe_valid_group(x, (const struct ggml_tensor * const *) &t->src[1])) {
                return false;
            }
            const bool two = t->src[6] != NULL;
            if (two) {
                if (!ggml_m5_moe_valid_group(x, (const struct ggml_tensor * const *) &t->src[6]) ||
                        t->src[6]->ne[0] != t->src[1]->ne[0] || t->src[8]->ne[1] != t->src[3]->ne[1]) {
                    return false;
                }
            } else if (t->src[7] || t->src[8] || t->src[9] || t->src[10]) {
                return false;
            }
            return t->ne[0] == x->ne[0] && t->ne[1] == t->src[1]->ne[0] && t->ne[2] == x->ne[1] && t->ne[3] == 1;
        }
        default:
            return false;
    }
}

static void ggml_m5_moe_check_group(const struct ggml_tensor * x, const struct ggml_m5_moe_group * g) {
    GGML_ASSERT(g && g->ids && g->up && g->down);
    GGML_ASSERT(g->ids->type == GGML_TYPE_I32 && g->ids->ne[2] == 1 && g->ids->ne[3] == 1 && g->ids->nb[0] == sizeof(int32_t));
    GGML_ASSERT(g->ids->ne[1] == x->ne[1]);
    GGML_ASSERT(g->up->ne[0] == x->ne[0] && g->down->ne[1] == x->ne[0] && g->up->ne[1] == g->down->ne[0]);
    GGML_ASSERT(g->up->ne[2] == g->down->ne[2] && g->up->ne[3] == 1 && g->down->ne[3] == 1);
    if (g->map) {
        GGML_ASSERT(g->map->type == GGML_TYPE_F32 && ggml_is_contiguous(g->map) && g->map->ne[0] >= 2 &&
                    g->map->ne[1] == 1 && g->map->ne[2] == 1 && g->map->ne[3] == 1); // one-dimensional, as documented
    }
    if (g->rs) {
        GGML_ASSERT(g->rs->type == GGML_TYPE_F32 && ggml_is_contiguous(g->rs));
        GGML_ASSERT(g->rs->ne[0] == g->ids->ne[0] && g->rs->ne[1] == g->ids->ne[1] && g->rs->ne[2] == 2 && g->rs->ne[3] == 1);
    }
}

struct ggml_tensor * ggml_m5_moe_experts(
        struct ggml_context            * ctx,
        struct ggml_tensor             * x,
        const struct ggml_m5_moe_group * g0,
        const struct ggml_m5_moe_group * g1,
        float                            limit) {
    GGML_ASSERT(x && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[2] == 1 && x->ne[3] == 1);
    GGML_ASSERT(limit > 0.0f);
    ggml_m5_moe_check_group(x, g0);
    if (g1) {
        ggml_m5_moe_check_group(x, g1);
        GGML_ASSERT(g1->ids->ne[0] == g0->ids->ne[0] && g1->up->ne[1] == g0->up->ne[1]);
    }

    const int64_t ne[4] = { x->ne[0], g0->ids->ne[0], x->ne[1], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_i32(result, 0, GGML_M5_MOE_EXPERTS);
    ggml_set_op_params_f32(result, 1, limit);

    result->op     = GGML_OP_M5_MOE;
    result->src[0] = x;
    const struct ggml_m5_moe_group * gs[2] = { g0, g1 };
    for (int i = 0; i < 2; ++i) {
        if (gs[i]) {
            result->src[1 + 5*i] = gs[i]->ids;
            result->src[2 + 5*i] = gs[i]->map;
            result->src[3 + 5*i] = gs[i]->up;
            result->src[4 + 5*i] = gs[i]->down;
            result->src[5 + 5*i] = gs[i]->rs;
        }
    }
    GGML_ASSERT(ggml_m5_moe_valid(result));
    return result;
}

struct ggml_tensor * ggml_m5_moe_act(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 limit) {
    GGML_ASSERT(a && a->type == GGML_TYPE_F32 && ggml_is_contiguous(a) && limit > 0.0f);
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, a->ne);

    ggml_set_op_params_i32(result, 0, GGML_M5_MOE_ACT);
    ggml_set_op_params_f32(result, 1, limit);

    result->op     = GGML_OP_M5_MOE;
    result->src[0] = a;
    GGML_ASSERT(ggml_m5_moe_valid(result));
    return result;
}

struct ggml_tensor * ggml_m5_moe_reduce(
        struct ggml_context * ctx,
        struct ggml_tensor  * y0,
        struct ggml_tensor  * y1,
        struct ggml_tensor  * wts,
        struct ggml_tensor  * norm_w,
        float                 eps) {
    GGML_ASSERT(y0 && wts && y0->type == GGML_TYPE_F32 && wts->type == GGML_TYPE_F32);
    GGML_ASSERT(y0->ne[3] == 1 && ggml_is_contiguous(y0) && ggml_is_contiguous(wts));
    GGML_ASSERT(ggml_nelements(wts) == y0->ne[1] * y0->ne[2]);
    if (y1) {
        GGML_ASSERT(y1->type == GGML_TYPE_F32 && ggml_are_same_shape(y0, y1) && ggml_is_contiguous(y1));
    }
    if (norm_w) {
        GGML_ASSERT(norm_w->type == GGML_TYPE_F32 && ggml_nelements(norm_w) == y0->ne[0] && ggml_is_contiguous(norm_w));
        GGML_ASSERT(eps >= 0.0f);
    }

    const int64_t ne[4] = { y0->ne[0], y0->ne[2], 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_i32(result, 0, GGML_M5_MOE_REDUCE);
    ggml_set_op_params_f32(result, 2, eps);

    result->op     = GGML_OP_M5_MOE;
    result->src[0] = y0;
    result->src[1] = wts;
    result->src[2] = norm_w;
    result->src[3] = y1;
    GGML_ASSERT(ggml_m5_moe_valid(result));
    return result;
}

////////////////////////////////////////////////////////////////////////////////

struct ggml_hash_set ggml_hash_set_new(size_t size) {
    size = ggml_hash_size(size);
    struct ggml_hash_set result;
    result.size = size;
    result.keys = GGML_MALLOC(sizeof(struct ggml_tensor *) * size);
    result.used = GGML_CALLOC(ggml_bitset_size(size), sizeof(ggml_bitset_t));
    return result;
}

void ggml_hash_set_reset(struct ggml_hash_set * hash_set) {
    memset(hash_set->used, 0, sizeof(ggml_bitset_t) * ggml_bitset_size(hash_set->size));
}

void ggml_hash_set_free(struct ggml_hash_set * hash_set) {
    GGML_FREE(hash_set->used);
    GGML_FREE(hash_set->keys);
}

size_t ggml_hash_size(size_t min_sz) {
    // next primes after powers of two
    static const size_t primes[] = {
        2, 3, 5, 11, 17, 37, 67, 131, 257, 521, 1031,
        2053, 4099, 8209, 16411, 32771, 65537, 131101,
        262147, 524309, 1048583, 2097169, 4194319, 8388617,
        16777259, 33554467, 67108879, 134217757, 268435459,
        536870923, 1073741827, 2147483659
    };
    static const size_t n_primes = sizeof(primes)/sizeof(primes[0]);

    // find the smallest prime that is larger or equal than min_sz
    size_t l = 0;
    size_t r = n_primes;
    while (l < r) {
        size_t m = (l + r)/2;
        if (primes[m] < min_sz) {
            l = m + 1;
        } else {
            r = m;
        }
    }
    size_t sz = l < n_primes ? primes[l] : min_sz | 1;
    return sz;
}

struct hash_map {
    struct ggml_hash_set set;
    struct ggml_tensor ** vals;
};

static struct hash_map * ggml_new_hash_map(size_t size) {
    struct hash_map * result = GGML_MALLOC(sizeof(struct hash_map));
    result->set = ggml_hash_set_new(size);
    result->vals = GGML_CALLOC(result->set.size, sizeof(struct ggml_tensor *));
    return result;
}

static void ggml_hash_map_free(struct hash_map * map) {
    ggml_hash_set_free(&map->set);
    GGML_FREE(map->vals);
    GGML_FREE(map);
}

// utility functions to change gradients
// isrc is the index of tensor in cgraph->visited_has_set.keys
// the corresponding gradient (accumulators) are also at position isrc
// if tensor has a gradient accumulator, modify that accumulator in-place
// else if there is no gradient for tensor, set the corresponding value
// else, just add/subtract/etc. the gradients

static void ggml_add_or_set(
        struct ggml_context * ctx,
        struct ggml_cgraph  * cgraph,
        size_t                isrc,
        struct ggml_tensor  * tensor) {
    struct ggml_tensor * src = cgraph->visited_hash_set.keys[isrc];
    GGML_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = ggml_add_impl(ctx, cgraph->grads[isrc], tensor, /*inplace =*/ cgraph->grad_accs[isrc]);
    } else {
        cgraph->grads[isrc] = tensor;
    }
    ggml_format_name(cgraph->grads[isrc], "grad for %s", src->name);
    ggml_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

static void ggml_acc_or_set(
        struct ggml_context * ctx,
        struct ggml_cgraph  * cgraph,
        size_t                isrc,
        struct ggml_tensor  * tensor,
        const  size_t         nb1,
        const  size_t         nb2,
        const  size_t         nb3,
        const  size_t         offset) {
    struct ggml_tensor * src = cgraph->visited_hash_set.keys[isrc];
    GGML_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = ggml_acc_impl(ctx, cgraph->grads[isrc], tensor, nb1, nb2, nb3, offset, cgraph->grad_accs[isrc]);
    } else {
        struct ggml_tensor * a_zero = ggml_scale(ctx, src, 0.0f); // FIXME this is going to produce NaN if a contains inf/NaN
        cgraph->grads[isrc] = ggml_acc_impl(ctx, a_zero, tensor, nb1, nb2, nb3, offset, false);
    }
    ggml_format_name(cgraph->grads[isrc], "grad for %s", cgraph->visited_hash_set.keys[isrc]->name);
    ggml_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

static void ggml_sub_or_set(
        struct ggml_context * ctx,
        struct ggml_cgraph  * cgraph,
        size_t                isrc,
        struct ggml_tensor  * tensor) {
    struct ggml_tensor * src = cgraph->visited_hash_set.keys[isrc];
    GGML_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = ggml_sub_impl(ctx, cgraph->grads[isrc], tensor, cgraph->grad_accs[isrc]);
    } else {
        cgraph->grads[isrc] = ggml_neg(ctx, tensor);
    }
    ggml_format_name(cgraph->grads[isrc], "grad for %s", src->name);
    ggml_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

static void ggml_compute_backward(
        struct ggml_context * ctx, struct ggml_cgraph * cgraph, int i, const bool * grads_needed) {
    struct ggml_tensor * tensor = cgraph->nodes[i];
    struct ggml_tensor * grad   = ggml_graph_get_grad(cgraph, tensor);

    if (!grad) {
        return;
    }

    struct ggml_tensor * src0 = tensor->src[0];
    struct ggml_tensor * src1 = tensor->src[1];
    struct ggml_tensor * src2 = tensor->src[2];
    struct ggml_hash_set * hash_set = &cgraph->visited_hash_set;
    const size_t isrc0 = src0 ? ggml_hash_find(hash_set, src0) : (size_t) -1;
    const size_t isrc1 = src1 ? ggml_hash_find(hash_set, src1) : (size_t) -1;
    const size_t isrc2 = src2 ? ggml_hash_find(hash_set, src2) : (size_t) -1;
    const bool src0_needs_grads = src0 && isrc0 != GGML_HASHSET_FULL && ggml_bitset_get(hash_set->used, isrc0) && grads_needed[isrc0];
    const bool src1_needs_grads = src1 && isrc1 != GGML_HASHSET_FULL && ggml_bitset_get(hash_set->used, isrc1) && grads_needed[isrc1];
    const bool src2_needs_grads = src2 && isrc2 != GGML_HASHSET_FULL && ggml_bitset_get(hash_set->used, isrc2) && grads_needed[isrc2];

    switch (tensor->op) {
        case GGML_OP_DUP: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
        } break;
        case GGML_OP_ADD: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                struct ggml_tensor * tmp = grad;
                if (!ggml_are_same_shape(src0, src1)) {
                    tmp = ggml_repeat_back(ctx, tmp, src1);
                }
                ggml_add_or_set(ctx, cgraph, isrc1, tmp);
            }
        } break;
        case GGML_OP_ACC: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                const size_t nb1    = ((int32_t *) tensor->op_params)[0];
                const size_t nb2    = ((int32_t *) tensor->op_params)[1];
                const size_t nb3    = ((int32_t *) tensor->op_params)[2];
                const size_t offset = ((int32_t *) tensor->op_params)[3];

                struct ggml_tensor * tensor_grad_view = ggml_view_4d(ctx,
                    grad, src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    nb1, nb2, nb3, offset);

                ggml_add_or_set(ctx, cgraph, isrc1, ggml_reshape(ctx, ggml_cont(ctx, tensor_grad_view), src1));
            }
        } break;
        case GGML_OP_SUB: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                ggml_sub_or_set(ctx, cgraph, isrc1, grad);
            }
        } break;
        case GGML_OP_MUL: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, src1));
            }
            if (src1_needs_grads) {
                struct ggml_tensor * tmp = ggml_mul(ctx, src0, grad);
                if (!ggml_are_same_shape(src0, src1)) {
                    tmp = ggml_repeat_back(ctx, tmp, src1);
                }
                ggml_add_or_set(ctx, cgraph, isrc1, tmp);
            }
        } break;
        case GGML_OP_DIV: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_div(ctx, grad, src1));
            }
            if (src1_needs_grads) {
                ggml_sub_or_set(ctx, cgraph, isrc1, ggml_mul(ctx, grad, ggml_div(ctx, tensor, src1)));
            }
        } break;
        case GGML_OP_SQR: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_scale(ctx, ggml_mul(ctx, src0, grad), 2.0f));
            }
        } break;
        case GGML_OP_SQRT: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_scale(ctx, ggml_div(ctx, grad, tensor), 0.5f));
            }
        } break;
        case GGML_OP_LOG: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_div(ctx, grad, src0));
            }
        } break;
        case GGML_OP_SIN: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_cos(ctx, src0)));
            }
        } break;
        case GGML_OP_COS: {
            if (src0_needs_grads) {
                ggml_sub_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_sin(ctx, src0)));
            }
        } break;
        case GGML_OP_SUM: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat(ctx, grad, src0));
            }
        } break;
        case GGML_OP_SUM_ROWS: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat(ctx, grad, src0));
            }
        } break;
        case GGML_OP_MEAN: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat(ctx, ggml_scale_impl(ctx, grad, 1.0f/src0->ne[0], 0.0, false), src0));
            }
        } break;
        case GGML_OP_REPEAT: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat_back(ctx, grad, src0));
            }
        } break;
        case GGML_OP_REPEAT_BACK: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat(ctx, grad, src0));
            }
        } break;
        case GGML_OP_RMS_NORM: {
            if (src0_needs_grads) {
                float eps;
                memcpy(&eps, tensor->op_params, sizeof(float));
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_rms_norm_back(ctx, grad, src0, eps));
            }
        } break;
        case GGML_OP_MUL_MAT: {
            // https://cs231n.github.io/optimization-2/#staged
            // # forward pass
            // s0 = np.random.randn(5, 10)
            // s1 = np.random.randn(10, 3)
            // t = s0.dot(s1)

            // # now suppose we had the gradient on t from above in the circuit
            // dt = np.random.randn(*t.shape) # same shape as t
            // ds0 = dt.dot(s1.T) #.T gives the transpose of the matrix
            // ds1 = t.T.dot(dt)

            // tensor.shape [m,p,qq,rr]
            // src0.shape   [n,m,q1,r1]
            // src1.shape   [n,p,qq,rr]

            if (src0_needs_grads) {
                GGML_ASSERT(grad->ne[2] == src1->ne[2]);
                GGML_ASSERT(grad->ne[3] == src1->ne[3]);
                struct ggml_tensor * tmp =
                    ggml_out_prod(ctx, // [n,m,qq,rr]
                        src1,          // [n,p,qq,rr]
                        grad);         // [m,p,qq,rr]
                if (!ggml_are_same_shape(tmp, src0)) {
                    GGML_ASSERT(tmp->ne[0] == src0->ne[0]);
                    GGML_ASSERT(tmp->ne[1] == src0->ne[1]);
                    GGML_ASSERT(tmp->ne[3] == 1);

                    const int64_t nr2 = tmp->ne[2] / src0->ne[2];
                    const size_t nb2 = tmp->nb[2] * nr2;
                    const size_t nb3 = tmp->nb[2];

                    tmp = ggml_view_4d(ctx, tmp, src0->ne[0], src0->ne[1], src0->ne[2], nr2, tmp->nb[1], nb2, nb3, 0);
                    tmp = ggml_repeat_back(ctx, tmp, src0);
                }
                ggml_add_or_set(ctx, cgraph, isrc0, tmp);
            }
            if (src1_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc1,
                        // ggml_mul_mat(ctx,                   // [n,p,qq,rr]
                        //     ggml_cont(ctx,                  // [m,n,q1,r1]
                        //         ggml_transpose(ctx, src0)), // [m,n,q1,r1]
                        //     grad),                          // [m,p,qq,rr]

                        // when src0 is bigger than tensor->grad (this is mostly the case in llama),
                        // avoid transpose of src0, rather transpose smaller tensor->grad
                        // and then use ggml_out_prod
                        ggml_out_prod(ctx,      // [n,p,qq,rr]
                            src0,               // [n,m,q1,r1]
                            ggml_transpose(ctx, // [p,m,qq,rr]
                                grad)));        // [m,p,qq,rr]
            }
        } break;
        case GGML_OP_SCALE: {
            if (src0_needs_grads) {
                float s;
                memcpy(&s, tensor->op_params, sizeof(float));
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_scale_impl(ctx, grad, s, 0.0, false));
            }
        } break;
        case GGML_OP_SET: {
            const size_t nb1    = ((const int32_t *) tensor->op_params)[0];
            const size_t nb2    = ((const int32_t *) tensor->op_params)[1];
            const size_t nb3    = ((const int32_t *) tensor->op_params)[2];
            const size_t offset = ((const int32_t *) tensor->op_params)[3];

            struct ggml_tensor * tensor_grad_view = NULL;

            if (src0_needs_grads || src1_needs_grads) {
                GGML_ASSERT(src0->type == tensor->type);
                GGML_ASSERT(!cgraph->grads[isrc0] ||                      cgraph->grads[isrc0]->type == grad->type);
                GGML_ASSERT(!cgraph->grads[isrc1] || !src1_needs_grads || cgraph->grads[isrc1]->type == grad->type);

                tensor_grad_view = ggml_view_4d(ctx,
                    grad, src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    nb1, nb2, nb3, offset);
            }

            if (src0_needs_grads) {
                struct ggml_tensor * tmp = ggml_neg(ctx, tensor_grad_view);
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_acc_impl(ctx, grad, tmp, nb1, nb2, nb3, offset, false));
            }

            if (src1_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc1, ggml_reshape(ctx, ggml_cont(ctx, tensor_grad_view), src1));
            }
        } break;
        case GGML_OP_CPY: {
            // cpy overwrites value of src1 by src0 and returns view(src1)
            // the overwriting is mathematically equivalent to:
            // tensor = src0 * 1 + src1 * 0
            if (src0_needs_grads) {
                // dsrc0 = dtensor * 1
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_reshape(ctx, grad, src0));
            }
            if (src1_needs_grads) {
                // dsrc1 = dtensor * 0 -> noop
            }
        } break;
        case GGML_OP_CONT: {
            // same as cpy
            if (src0_needs_grads) {
                GGML_ASSERT(!cgraph->grads[isrc0] || ggml_is_contiguous(cgraph->grads[isrc0]));
                GGML_ASSERT(ggml_is_contiguous(grad));
                GGML_ASSERT(ggml_nelements(tensor) == ggml_nelements(src0));
                ggml_add_or_set(ctx, cgraph, isrc0,
                    ggml_are_same_shape(tensor, src0) ? grad : ggml_reshape(ctx, grad, src0));
            }
        } break;
        case GGML_OP_RESHAPE: {
            if (src0_needs_grads) {
                struct ggml_tensor * grad_cont = ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_reshape(ctx, grad_cont, src0));
            }
        } break;
        case GGML_OP_VIEW: {
            if (src0_needs_grads) {
                size_t offset;

                memcpy(&offset, tensor->op_params, sizeof(offset));

                size_t nb1 = tensor->nb[1];
                size_t nb2 = tensor->nb[2];
                size_t nb3 = tensor->nb[3];

                if (cgraph->grads[isrc0] && src0->type != cgraph->grads[isrc0]->type) {
                    // gradient is typically F32, but src0 could be other type
                    size_t ng = ggml_element_size(cgraph->grads[isrc0]);
                    size_t n0 = ggml_element_size(src0);
                    GGML_ASSERT(offset % n0 == 0);
                    GGML_ASSERT(nb1 % n0 == 0);
                    GGML_ASSERT(nb2 % n0 == 0);
                    GGML_ASSERT(nb3 % n0 == 0);
                    offset = (offset / n0) * ng;
                    nb1 = (nb1 / n0) * ng;
                    nb2 = (nb2 / n0) * ng;
                    nb3 = (nb3 / n0) * ng;
                }

                ggml_acc_or_set(ctx, cgraph, isrc0, grad, nb1, nb2, nb3, offset);
            }
        } break;
        case GGML_OP_PERMUTE: {
            if (src0_needs_grads) {
                const int32_t * axes = (const int32_t *) tensor->op_params;
                const int axis0 = axes[0] & 0x3;
                const int axis1 = axes[1] & 0x3;
                const int axis2 = axes[2] & 0x3;
                const int axis3 = axes[3] & 0x3;
                int axb[4] = {0,0,0,0}; // axes backward
                axb[axis0] = 0;
                axb[axis1] = 1;
                axb[axis2] = 2;
                axb[axis3] = 3;
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_permute(ctx, grad, axb[0], axb[1], axb[2], axb[3]));
            }
        } break;
        case GGML_OP_TRANSPOSE: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_transpose(ctx, grad));
            }
        } break;
        case GGML_OP_GET_ROWS: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_get_rows_back(ctx, grad, src1, src0));
            }
            if (src1_needs_grads) {
                // noop
            }
        } break;
        case GGML_OP_TRI: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_tri(ctx, grad, (enum ggml_tri_type) ggml_get_op_params_i32(tensor, 0)));
            }
        } break;
        case GGML_OP_SOFT_MAX: {
            if (src0_needs_grads) {
                float scale    = 1.0f;
                float max_bias = 0.0f;

                memcpy(&scale,    (const float *) tensor->op_params + 0, sizeof(float));
                memcpy(&max_bias, (const float *) tensor->op_params + 1, sizeof(float));

                ggml_add_or_set(ctx, cgraph, isrc0, ggml_soft_max_ext_back(ctx, grad, tensor, scale, max_bias));
            }
            GGML_ASSERT((!src1 || !src1_needs_grads) && "backward pass for softmax mask not implemented");
        } break;
        case GGML_OP_ROPE: {
            if (src0_needs_grads) {
                //const int n_past = ((int32_t *) tensor->op_params)[0];
                const int n_dims     = ((const int32_t *) tensor->op_params)[1];
                const int mode       = ((const int32_t *) tensor->op_params)[2];
                const int n_ctx_orig = ((const int32_t *) tensor->op_params)[4];
                float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
                int sections[4] = {0, 0, 0, 0};

                memcpy(&freq_base,   (const float *) tensor->op_params +  5, sizeof(float));
                memcpy(&freq_scale,  (const float *) tensor->op_params +  6, sizeof(float));
                memcpy(&ext_factor,  (const float *) tensor->op_params +  7, sizeof(float));
                memcpy(&attn_factor, (const float *) tensor->op_params +  8, sizeof(float));
                memcpy(&beta_fast,   (const float *) tensor->op_params +  9, sizeof(float));
                memcpy(&beta_slow,   (const float *) tensor->op_params + 10, sizeof(float));
                memcpy(&sections,                    tensor->op_params + 11, sizeof(sections));

                struct ggml_tensor * rope_back = grad->ne[2] == src1->ne[0] ?
                    ggml_rope_ext_back(ctx, grad, src1, src2, n_dims,
                        mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow) :
                    ggml_rope_multi_back(ctx, grad, src1, src2, n_dims, sections,
                        mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                ggml_rope_set_truncate(rope_back, ggml_rope_get_truncate(tensor));
                ggml_add_or_set(ctx, cgraph, isrc0, rope_back);
            }
            GGML_ASSERT((!src2 || !src2_needs_grads) && "gradients for freq factors not implemented");
        } break;
        case GGML_OP_IM2COL: {
            if (src1_needs_grads) {
                const int32_t s0    = ggml_get_op_params_i32(tensor, 0);
                const int32_t s1    = ggml_get_op_params_i32(tensor, 1);
                const int32_t p0    = ggml_get_op_params_i32(tensor, 2);
                const int32_t p1    = ggml_get_op_params_i32(tensor, 3);
                const int32_t d0    = ggml_get_op_params_i32(tensor, 4);
                const int32_t d1    = ggml_get_op_params_i32(tensor, 5);
                const bool    is_2D = ggml_get_op_params_i32(tensor, 6) == 1;

                ggml_add_or_set(ctx, cgraph, isrc1, ggml_im2col_back(ctx, grad, src0, src1->ne, s0, s1, p0, p1, d0, d1, is_2D));
            }
        } break;
        case GGML_OP_POOL_2D: {
            if (src0_needs_grads) {
                const enum ggml_op_pool op = ggml_get_op_params_i32(tensor, 0);
                const      int32_t      k0 = ggml_get_op_params_i32(tensor, 1);
                const      int32_t      k1 = ggml_get_op_params_i32(tensor, 2);
                const      int32_t      s0 = ggml_get_op_params_i32(tensor, 3);
                const      int32_t      s1 = ggml_get_op_params_i32(tensor, 4);
                const      int32_t      p0 = ggml_get_op_params_i32(tensor, 5);
                const      int32_t      p1 = ggml_get_op_params_i32(tensor, 6);

                ggml_add_or_set(ctx, cgraph, isrc0, ggml_pool_2d_back(ctx, grad, src0, op, k0, k1, s0, s1, p0, p1));
            }
        } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_UNARY: {
            switch (ggml_get_unary_op(tensor)) {
                case GGML_UNARY_OP_ABS: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, ggml_sgn(ctx, src0), grad));
                    }
                } break;
                case GGML_UNARY_OP_SGN: {
                    // noop
                } break;
                case GGML_UNARY_OP_NEG: {
                    if (src0_needs_grads) {
                        ggml_sub_or_set(ctx, cgraph, isrc0, grad);
                    }
                } break;
                case GGML_UNARY_OP_STEP: {
                    // noop
                } break;
                case GGML_UNARY_OP_RELU: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, ggml_step(ctx, src0), grad));
                    }
                } break;
                case GGML_UNARY_OP_SILU: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_silu_back(ctx, grad, src0));
                    }
                } break;
                case GGML_UNARY_OP_SIGMOID: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_sigmoid_back(ctx, grad, src0));
                    }
                } break;
                case GGML_UNARY_OP_EXP: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, tensor, grad));
                    }
                } break;
                case GGML_UNARY_OP_EXPM1: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_exp(ctx, src0)));
                    }
                } break;
                case GGML_UNARY_OP_SOFTPLUS: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_sigmoid(ctx, src0)));
                    }
                } break;
                case GGML_UNARY_OP_TANH: {
                    if (src0_needs_grads) {
                        struct ggml_tensor * tanh_sq  = ggml_sqr(ctx, tensor);
                        struct ggml_tensor * one_m_sq = ggml_scale_bias(ctx, tanh_sq, -1.0f, 1.0f);
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, one_m_sq));
                    }
                } break;
                default: {
                    fprintf(stderr, "%s: unsupported unary op for backward pass: %s\n",
                        __func__, ggml_unary_op_name(ggml_get_unary_op(tensor)));
                    GGML_ABORT("fatal error");
                } //break;
            }
        } break;
        case GGML_OP_CROSS_ENTROPY_LOSS: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_cross_entropy_loss_back(ctx, grad, src0, src1));
            }
            GGML_ASSERT(!src1_needs_grads && "backward pass for labels not implemented");
        } break;
        case GGML_OP_GLU: {
            switch (ggml_get_glu_op(tensor)) {
                case GGML_GLU_OP_SWIGLU: {
                    if (src0_needs_grads) {
                        GGML_ASSERT(src1 && "backward pass only implemented for split swiglu");
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_silu_back(ctx, ggml_mul(ctx, grad, src1), src0));
                    }
                    if (src1_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc1, ggml_mul(ctx, ggml_silu(ctx, src0), grad));
                    }
                } break;
                default: {
                    GGML_ABORT("unsupported glu op for backward pass: %s", ggml_glu_op_name(ggml_get_glu_op(tensor)));
                } //break;
            }
        } break;
        case GGML_OP_CONCAT: {
            const int32_t dim = ggml_get_op_params_i32(tensor, 0);
            if (src0_needs_grads) {
                size_t offset = 0;
                struct ggml_tensor * grad_a = ggml_view_4d(ctx, grad,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                    grad->nb[1], grad->nb[2], grad->nb[3], offset);
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_cont(ctx, grad_a));
            }
            if (src1_needs_grads) {
                size_t offset = src0->ne[dim] * grad->nb[dim];
                struct ggml_tensor * grad_b = ggml_view_4d(ctx, grad,
                    src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    grad->nb[1], grad->nb[2], grad->nb[3], offset);
                ggml_add_or_set(ctx, cgraph, isrc1, ggml_cont(ctx, grad_b));
            }
        } break;
        case GGML_OP_NONE: {
            // noop
        } break;
        case GGML_OP_COUNT:
        default: {
            GGML_ABORT("%s: unsupported ggml op for backward pass: %s\n", __func__, ggml_op_name(tensor->op));
        } //break;
    }

    GGML_ASSERT(!src0_needs_grads || ggml_are_same_shape(src0, cgraph->grads[isrc0]));
    GGML_ASSERT(!src1_needs_grads || ggml_are_same_shape(src1, cgraph->grads[isrc1]));
    GGML_ASSERT(!src2_needs_grads || ggml_are_same_shape(src2, cgraph->grads[isrc2]));
}

static size_t ggml_visit_parents_graph(struct ggml_cgraph * cgraph, struct ggml_tensor * node, bool compute) {
    if (node->op != GGML_OP_NONE && compute) {
        node->flags |= GGML_TENSOR_FLAG_COMPUTE;
    }

    const size_t node_hash_pos = ggml_hash_find(&cgraph->visited_hash_set, node);
    GGML_ASSERT(node_hash_pos != GGML_HASHSET_FULL);

    if (ggml_bitset_get(cgraph->visited_hash_set.used, node_hash_pos)) {
        // already visited

        if (compute) {
            // update the compute flag regardless
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                struct ggml_tensor * src = node->src[i];
                if (src && ((src->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)) {
                    ggml_visit_parents_graph(cgraph, src, true);
                }
            }
        }

        return node_hash_pos;
    }

    // This is the first time we see this node in the current graph.
    cgraph->visited_hash_set.keys[node_hash_pos] = node;
    ggml_bitset_set(cgraph->visited_hash_set.used, node_hash_pos);
    cgraph->use_counts[node_hash_pos] = 0;

    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        const int k =
            (cgraph->order == GGML_CGRAPH_EVAL_ORDER_LEFT_TO_RIGHT) ? i :
            (cgraph->order == GGML_CGRAPH_EVAL_ORDER_RIGHT_TO_LEFT) ? (GGML_MAX_SRC-1-i) :
            /* unknown order, just fall back to using i */ i;

        struct ggml_tensor * src = node->src[k];
        if (src) {
            const size_t src_hash_pos = ggml_visit_parents_graph(cgraph, src, compute);

            // Update the use count for this operand.
            cgraph->use_counts[src_hash_pos]++;
        }
    }

    if (node->op == GGML_OP_NONE && !(node->flags & GGML_TENSOR_FLAG_PARAM)) {
        // reached a leaf node, not part of the gradient graph (e.g. a constant)
        GGML_ASSERT(cgraph->n_leafs < cgraph->size);

        if (strlen(node->name) == 0) {
            ggml_format_name(node, "leaf_%d", cgraph->n_leafs);
        }

        cgraph->leafs[cgraph->n_leafs] = node;
        cgraph->n_leafs++;
    } else {
        GGML_ASSERT(cgraph->n_nodes < cgraph->size);

        if (strlen(node->name) == 0) {
            ggml_format_name(node, "node_%d", cgraph->n_nodes);
        }

        cgraph->nodes[cgraph->n_nodes] = node;
        cgraph->n_nodes++;
    }

    return node_hash_pos;
}

static void ggml_build_forward_impl(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor, bool expand, bool compute) {
    if (!expand) {
        // TODO: this branch isn't accessible anymore, maybe move this to ggml_build_forward_expand
        ggml_graph_clear(cgraph);
    }

    const int n_old = cgraph->n_nodes;

    ggml_visit_parents_graph(cgraph, tensor, compute);

    const int n_new = cgraph->n_nodes - n_old;
    GGML_PRINT_DEBUG("%s: visited %d new nodes\n", __func__, n_new);

    if (n_new > 0) {
        // the last added node should always be starting point
        GGML_ASSERT(cgraph->nodes[cgraph->n_nodes - 1] == tensor);
    }
}

struct ggml_tensor * ggml_build_forward_select(
        struct ggml_cgraph  * cgraph,
        struct ggml_tensor ** tensors,
        int                   n_tensors,
        int                   idx) {
    GGML_ASSERT(idx >= 0 && idx < n_tensors);

    for (int i = 0; i < n_tensors; i++) {
        ggml_build_forward_impl(cgraph, tensors[i], true, i == idx ? true : false);
    }

    return tensors[idx];
}

void ggml_build_forward_expand(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor) {
    ggml_build_forward_impl(cgraph, tensor, true, true);
}

void ggml_build_forward_order(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor) {
    ggml_build_forward_impl(cgraph, tensor, true, false);
}

void ggml_build_backward_expand(
        struct ggml_context *  ctx,
        struct ggml_cgraph  *  cgraph,
        struct ggml_tensor  ** grad_accs) {
    GGML_ASSERT(cgraph->n_nodes > 0);
    GGML_ASSERT(cgraph->grads);
    GGML_ASSERT(cgraph->grad_accs);

    const int n_nodes_f = cgraph->n_nodes;

    memset(cgraph->grads,     0, cgraph->visited_hash_set.size*sizeof(struct ggml_tensor *));
    memset(cgraph->grad_accs, 0, cgraph->visited_hash_set.size*sizeof(struct ggml_tensor *));
    bool * grads_needed = calloc(cgraph->visited_hash_set.size, sizeof(bool));

    {
        bool any_params = false;
        bool any_loss   = false;
        for (int i = 0; i < n_nodes_f; ++i) {
            struct ggml_tensor * node = cgraph->nodes[i];
            any_params = any_params || (node->flags & GGML_TENSOR_FLAG_PARAM);
            any_loss   = any_loss   || (node->flags & GGML_TENSOR_FLAG_LOSS);
        }
        GGML_ASSERT(any_params && "no trainable parameters found, did you forget to call ggml_set_param?");
        GGML_ASSERT(any_loss && "no training loss found, did you forget to call ggml_set_loss?");
    }

    for (int i = 0; i < n_nodes_f; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if (node->type == GGML_TYPE_I32) {
            continue;
        }

        bool node_needs_grad = (node->flags & GGML_TENSOR_FLAG_PARAM) || (node->flags & GGML_TENSOR_FLAG_LOSS);
        bool ignore_src[GGML_MAX_SRC] = {false};
        switch (node->op) {
            // gradients in node->src[0] for one reason or another have no effect on output gradients
            case GGML_OP_IM2COL:      // only used for its shape
            case GGML_OP_IM2COL_BACK: // same as IM2COL
                ignore_src[0] = true;
                break;
            case GGML_OP_UNARY: {
                const enum ggml_unary_op uop = ggml_get_unary_op(node);
                // SGN and STEP unary ops are piecewise constant
                if (uop == GGML_UNARY_OP_SGN || uop == GGML_UNARY_OP_STEP) {
                    ignore_src[0] = true;
                }
            } break;

            // gradients in node->src[1] for one reason or another have no effect on output gradients
            case GGML_OP_CPY:           // gradients in CPY target are irrelevant
            case GGML_OP_GET_ROWS:      // row indices not differentiable
            case GGML_OP_GET_ROWS_BACK: // same as for GET_ROWS
            case GGML_OP_ROPE:          // positions not differentiable
                ignore_src[1] = true;
                break;

            default:
                break;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (!node->src[j] || ignore_src[j] || !grads_needed[ggml_hash_find(&cgraph->visited_hash_set, node->src[j])]) {
                continue;
            }
            GGML_ASSERT(node->src[j]->type == GGML_TYPE_F32 || node->src[j]->type == GGML_TYPE_F16);
            node_needs_grad = true;
            break;
        }
        if (!node_needs_grad) {
            continue;
        }

        // inplace operations are currently not supported
        GGML_ASSERT(!node->view_src || node->op == GGML_OP_CPY || node->op == GGML_OP_SET_ROWS || node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE ||
            node->op == GGML_OP_QSA_POOL_UPDATE);

        const size_t ihash = ggml_hash_find(&cgraph->visited_hash_set, node);
        GGML_ASSERT(ihash != GGML_HASHSET_FULL);
        GGML_ASSERT(ggml_bitset_get(cgraph->visited_hash_set.used, ihash));
        if (grad_accs && grad_accs[i]) {
            cgraph->grad_accs[ihash] = grad_accs[i];
            cgraph->grads[ihash]     = cgraph->grad_accs[ihash];
        } else if (node->flags & GGML_TENSOR_FLAG_LOSS) {
            // loss tensors always need a gradient accumulator
            cgraph->grad_accs[ihash] = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
            cgraph->grads[ihash]     = cgraph->grad_accs[ihash];
        }
        grads_needed[ihash] = true;
    }

    for (int i = n_nodes_f - 1; i >= 0; --i) {
        // inplace operations to add gradients are not created by ggml_compute_backward except for gradient accumulation
        // use allocator to automatically make inplace operations
        ggml_compute_backward(ctx, cgraph, i, grads_needed);
    }

    free(grads_needed);
}

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {
    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

static size_t ggml_graph_nbytes(size_t size, bool grads) {
    size_t hash_size = ggml_hash_size(size * 2);
    void * p = (char *) 1024; // workaround for ubsan error "applying non-zero offset X to null pointer"
    incr_ptr_aligned(&p, sizeof(struct ggml_cgraph), 1);
    incr_ptr_aligned(&p, size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // nodes
    incr_ptr_aligned(&p, size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // leafs
    incr_ptr_aligned(&p, hash_size * sizeof(int32_t), sizeof(int32_t)); // use_counts
    incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // hash keys
    if (grads) {
        incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // grads
        incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // grad_accs
    }
    incr_ptr_aligned(&p, ggml_bitset_size(hash_size) * sizeof(ggml_bitset_t), sizeof(ggml_bitset_t));

    size_t nbytes = (size_t) p;
    return nbytes - 1024;
}

size_t ggml_graph_overhead_custom(size_t size, bool grads) {
    return GGML_OBJECT_SIZE + GGML_PAD(ggml_graph_nbytes(size, grads), GGML_MEM_ALIGN);
}

size_t ggml_graph_overhead(void) {
    return ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, false);
}

struct ggml_cgraph * ggml_new_graph_custom(struct ggml_context * ctx, size_t size, bool grads) {
    const size_t obj_size = ggml_graph_nbytes(size, grads);
    struct ggml_object * obj = ggml_new_object(ctx, GGML_OBJECT_TYPE_GRAPH, obj_size);
    struct ggml_cgraph * cgraph = (struct ggml_cgraph *) ((char *) ctx->mem_buffer + obj->offs);

    // the size of the hash table is doubled since it needs to hold both nodes and leafs
    size_t hash_size = ggml_hash_size(size * 2);

    void * p = cgraph + 1;

    struct ggml_tensor ** nodes_ptr      =         incr_ptr_aligned(&p, size      * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *));
    struct ggml_tensor ** leafs_ptr      =         incr_ptr_aligned(&p, size      * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *));
    int32_t             * use_counts_ptr =         incr_ptr_aligned(&p, hash_size * sizeof(int32_t), sizeof(int32_t));
    struct ggml_tensor ** hash_keys_ptr  =         incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *));
    struct ggml_tensor ** grads_ptr      = grads ? incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)) : NULL;
    struct ggml_tensor ** grad_accs_ptr  = grads ? incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)) : NULL;

    ggml_bitset_t * hash_used = incr_ptr_aligned(&p, ggml_bitset_size(hash_size) * sizeof(ggml_bitset_t), sizeof(ggml_bitset_t));

    // check that we allocated the correct amount of memory
    assert(obj_size == (size_t)((char *)p - (char *)cgraph));

    *cgraph = (struct ggml_cgraph) {
        /*.size         =*/ size,
        /*.n_nodes      =*/ 0,
        /*.n_leafs      =*/ 0,
        /*.nodes        =*/ nodes_ptr,
        /*.grads        =*/ grads_ptr,
        /*.grad_accs    =*/ grad_accs_ptr,
        /*.leafs        =*/ leafs_ptr,
        /*.use_counts   =*/ use_counts_ptr,
        /*.hash_table   =*/ { hash_size, hash_used, hash_keys_ptr },
        /*.order        =*/ GGML_CGRAPH_EVAL_ORDER_LEFT_TO_RIGHT,
        /*.uid          =*/ 0,
    };

    ggml_hash_set_reset(&cgraph->visited_hash_set);
    if (grads) {
        memset(cgraph->grads,     0, hash_size*sizeof(struct ggml_tensor *));
        memset(cgraph->grad_accs, 0, hash_size*sizeof(struct ggml_tensor *));
    }

    return cgraph;
}

struct ggml_cgraph * ggml_new_graph(struct ggml_context * ctx) {
    return ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, false);
}

struct ggml_cgraph ggml_graph_view(struct ggml_cgraph * cgraph0, int i0, int i1) {
    struct ggml_cgraph cgraph = {
        /*.size             =*/ 0,
        /*.n_nodes          =*/ i1 - i0,
        /*.n_leafs          =*/ 0,
        /*.nodes            =*/ cgraph0->nodes + i0,
        /*.grads            =*/ NULL, // gradients would need visited_hash_set
        /*.grad_accs        =*/ NULL,
        /*.leafs            =*/ NULL,
        /*.use_counts       =*/ cgraph0->use_counts,
        /*.visited_hash_set =*/ cgraph0->visited_hash_set,
        /*.order            =*/ cgraph0->order,
        /*.uid              =*/ 0
    };

    return cgraph;
}

void ggml_graph_cpy(struct ggml_cgraph * src, struct ggml_cgraph * dst) {
    GGML_ASSERT(dst->size >= src->n_leafs);
    GGML_ASSERT(dst->size >= src->n_nodes);
    GGML_ASSERT(dst->visited_hash_set.size >= src->visited_hash_set.size);

    dst->n_leafs = src->n_leafs;
    dst->n_nodes = src->n_nodes;
    dst->order   = src->order;

    for (int i = 0; i < src->n_leafs; ++i) {
        dst->leafs[i] = src->leafs[i];
    }

    for (int i = 0; i < src->n_nodes; ++i) {
        dst->nodes[i] = src->nodes[i];
    }

    for (size_t i = 0; i < src->visited_hash_set.size; ++i) {
        // copy all hashset keys (tensors) that are in use
        if (ggml_bitset_get(src->visited_hash_set.used, i)) {
            size_t new_hash_pos = ggml_hash_insert(&dst->visited_hash_set, src->visited_hash_set.keys[i]);
            dst->use_counts[new_hash_pos] = src->use_counts[i];
        }
    }

    if (dst->grads) {
        memset(dst->grads,     0, dst->visited_hash_set.size*sizeof(struct ggml_tensor *));
        memset(dst->grad_accs, 0, dst->visited_hash_set.size*sizeof(struct ggml_tensor *));
    }
    if (src->grads) {
        GGML_ASSERT(dst->grads     != NULL);
        GGML_ASSERT(dst->grad_accs != NULL);
        for (int i = 0; i < src->n_nodes; ++i) {
            const size_t igrad_src = ggml_hash_find(&src->visited_hash_set, src->nodes[i]);
            const size_t igrad_dst = ggml_hash_find(&dst->visited_hash_set, dst->nodes[i]);

            GGML_ASSERT(igrad_src != GGML_HASHSET_FULL);
            GGML_ASSERT(ggml_bitset_get(src->visited_hash_set.used, igrad_src));
            GGML_ASSERT(igrad_dst != GGML_HASHSET_FULL);
            GGML_ASSERT(ggml_bitset_get(dst->visited_hash_set.used, igrad_dst));

            dst->grads[igrad_dst]     = src->grads[igrad_src];
            dst->grad_accs[igrad_dst] = src->grad_accs[igrad_src];
        }
    }
}

struct ggml_cgraph * ggml_graph_dup(struct ggml_context * ctx, struct ggml_cgraph * cgraph, bool force_grads) {
    struct ggml_cgraph * result = ggml_new_graph_custom(ctx, cgraph->size, cgraph->grads || force_grads);
    ggml_graph_cpy(cgraph, result);
    return result;
}

struct ggml_tensor * ggml_set_zero(struct ggml_tensor * tensor) {
    if (ggml_is_empty(tensor)) {
        return tensor;
    }
    if (tensor->buffer) {
        ggml_backend_tensor_memset(tensor, 0, 0, ggml_nbytes(tensor));
    } else {
        GGML_ASSERT(tensor->data);
        memset(tensor->data, 0, ggml_nbytes(tensor));
    }
    return tensor;
}

void ggml_graph_reset(struct ggml_cgraph * cgraph) {
    if (!cgraph) {
        return;
    }
    GGML_ASSERT(cgraph->grads != NULL);

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node     = cgraph->nodes[i];
        struct ggml_tensor * grad_acc = ggml_graph_get_grad_acc(cgraph, node);

        if (node->op == GGML_OP_OPT_STEP_ADAMW) {
            // clear momenta
            ggml_set_zero(node->src[2]);
            ggml_set_zero(node->src[3]);
        }

        // initial gradients of loss should be 1, 0 otherwise
        if (grad_acc) {
            if (node->flags & GGML_TENSOR_FLAG_LOSS) {
                GGML_ASSERT(grad_acc->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_scalar(grad_acc));

                const float onef = 1.0f;
                if (grad_acc->buffer) {
                    ggml_backend_tensor_set(grad_acc, &onef, 0, sizeof(float));
                } else {
                    GGML_ASSERT(grad_acc->data);
                    *((float *) grad_acc->data) = onef;
                }
            } else {
                ggml_set_zero(grad_acc);
            }
        }
    }
}

void ggml_graph_clear(struct ggml_cgraph * cgraph) {
    cgraph->n_leafs = 0;
    cgraph->n_nodes = 0;
    ggml_hash_set_reset(&cgraph->visited_hash_set);
}

void ggml_graph_rebuild(struct ggml_cgraph * cgraph) {
    const int n_nodes = cgraph->n_nodes;
    if (n_nodes == 0) {
        return;
    }
    struct ggml_tensor ** nodes = (struct ggml_tensor **) GGML_MALLOC((size_t) n_nodes * sizeof(struct ggml_tensor *));
    memcpy(nodes, cgraph->nodes, (size_t) n_nodes * sizeof(struct ggml_tensor *));
    ggml_graph_clear(cgraph);
    for (int i = 0; i < n_nodes; ++i) {
        ggml_visit_parents_graph(cgraph, nodes[i], (nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0);
    }
    GGML_FREE(nodes);
}

int ggml_graph_size(struct ggml_cgraph * cgraph) {
    return cgraph->size;
}

struct ggml_tensor * ggml_graph_node(struct ggml_cgraph * cgraph, int i) {
    if (i < 0) {
        GGML_ASSERT(cgraph->n_nodes + i >= 0);
        return cgraph->nodes[cgraph->n_nodes + i];
    }

    GGML_ASSERT(i < cgraph->n_nodes);
    return cgraph->nodes[i];
}

struct ggml_tensor ** ggml_graph_nodes(struct ggml_cgraph * cgraph) {
    return cgraph->nodes;
}

int ggml_graph_n_nodes(struct ggml_cgraph * cgraph) {
    return cgraph->n_nodes;
}

void ggml_graph_add_node(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor) {
    GGML_ASSERT(cgraph->size > cgraph->n_nodes);
    cgraph->nodes[cgraph->n_nodes] = tensor;
    cgraph->n_nodes++;
}

struct ggml_tensor * ggml_graph_get_tensor(const struct ggml_cgraph * cgraph, const char * name) {
    for (int i = 0; i < cgraph->n_leafs; i++) {
        struct ggml_tensor * leaf = cgraph->leafs[i];

        if (strcmp(leaf->name, name) == 0) {
            return leaf;
        }
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if (strcmp(node->name, name) == 0) {
            return node;
        }
    }

    return NULL;
}

struct ggml_tensor * ggml_graph_get_grad(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node) {
    const size_t igrad = ggml_hash_find(&cgraph->visited_hash_set, node);
    return igrad != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, igrad) && cgraph->grads ? cgraph->grads[igrad] : NULL;
}

struct ggml_tensor * ggml_graph_get_grad_acc(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node) {
    const size_t igrad = ggml_hash_find(&cgraph->visited_hash_set, node);
    return igrad != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, igrad) && cgraph->grad_accs ? cgraph->grad_accs[igrad] : NULL;
}

void ggml_graph_print(const struct ggml_cgraph * cgraph) {
    GGML_LOG_INFO("=== GRAPH ===\n");

    GGML_LOG_INFO("n_nodes = %d\n", cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        GGML_LOG_INFO(" - %3d: [ %5" PRId64 ", %5" PRId64 ", %5" PRId64 "] %16s %s\n",
                i,
                node->ne[0], node->ne[1], node->ne[2],
                ggml_op_name(node->op), (node->flags & GGML_TENSOR_FLAG_PARAM) ? "x" :
                      ggml_graph_get_grad(cgraph, node) ? "g" : " ");
    }

    GGML_LOG_INFO("n_leafs = %d\n", cgraph->n_leafs);
    for (int i = 0; i < cgraph->n_leafs; i++) {
        struct ggml_tensor * node = cgraph->leafs[i];

        GGML_LOG_INFO(" - %3d: [ %5" PRId64 ", %5" PRId64 "] %8s %16s\n",
                i,
                node->ne[0], node->ne[1],
                ggml_op_name(node->op),
                ggml_get_name(node));
    }

    GGML_LOG_INFO("========================================\n");
}

static int ggml_node_list_find_tensor(const struct ggml_cgraph * cgraph,
                                      const int *                idxs,
                                      int                        count,
                                      const struct ggml_tensor * tensor) {
    GGML_ASSERT(cgraph && idxs);
    for (int i = 0; i < count; ++i) {
        const int node_idx = idxs[i];

        if (node_idx >= cgraph->n_nodes) {
            return -1;
        }
        if (cgraph->nodes[node_idx] == tensor) {
            return i;
        }
    }
    return -1;
}

static bool ggml_is_constant(const struct ggml_tensor * tensor) {
    return tensor->buffer != NULL && ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && (tensor->flags & GGML_TENSOR_FLAG_PARAM) == 0;
}

bool ggml_can_fuse_subgraph_ext(const struct ggml_cgraph * cgraph,
                                const int *                node_idxs,
                                int                        count,
                                const enum ggml_op *       ops,
                                const int *                outputs,
                                int                        num_outputs) {
    GGML_ASSERT(outputs && num_outputs > 0);

    for (int i = 0; i < count; ++i) {
        if (node_idxs[i] >= cgraph->n_nodes) {
            return false;
        }

        const struct ggml_tensor * node = cgraph->nodes[node_idxs[i]];

        if (node->op != ops[i]) {
            return false;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }

        if (ggml_node_list_find_tensor(cgraph, outputs, num_outputs, node) != -1) {
            continue;
        }

        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }

        int subgraph_uses = 0;
        for (int j = i + 1; j < count; ++j) {
            const struct ggml_tensor * other_node = cgraph->nodes[node_idxs[j]];
            for (int src_idx = 0; src_idx < GGML_MAX_SRC; src_idx++) {
                if (other_node->src[src_idx] == node) {
                    subgraph_uses++;
                }
            }
        }

        if (subgraph_uses != ggml_node_get_use_count(cgraph, node_idxs[i])) {
            return false;
        }

        // if node is a view, check if the view_src and all its parent view_srcs are within the subgraph.
        // external view sources are allowed only for weight tensors, which are constant for this graph execution.
        struct ggml_tensor * view_src = node->view_src;
        while (view_src) {
            if (ggml_node_list_find_tensor(cgraph, node_idxs, count, view_src) == -1 && !ggml_is_constant(view_src)) {
                return false;
            }
            view_src = view_src->view_src;
        }
    }

    return true;
}

// check if node is part of the graph
static bool ggml_graph_find(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node) {
    if (cgraph == NULL) {
        return true;
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i] == node) {
            return true;
        }
    }

    return false;
}

static struct ggml_tensor * ggml_graph_get_parent(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * parent = cgraph->nodes[i];
        struct ggml_tensor * grad = ggml_graph_get_grad(cgraph, parent);

        if (grad == node) {
            return parent;
        }
    }

    return NULL;
}

static void ggml_graph_dump_dot_node_edge(FILE * fp, const struct ggml_cgraph * gb, struct ggml_tensor * node, struct ggml_tensor * parent, const char * label)  {
    struct ggml_tensor * gparent = ggml_graph_get_parent(gb, node);
    struct ggml_tensor * gparent0 = ggml_graph_get_parent(gb, parent);
    fprintf(fp, "  \"%p\" -> \"%p\" [ arrowhead = %s; style = %s; label = \"%s\"; ]\n",
            gparent0 ? (void *) gparent0 : (void *) parent,
            gparent ? (void *) gparent : (void *) node,
            gparent ? "empty" : "vee",
            gparent ? "dashed" : "solid",
            label);
}

static void ggml_graph_dump_dot_leaf_edge(FILE * fp, struct ggml_tensor * node, struct ggml_tensor * parent, const char * label)  {
    fprintf(fp, "  \"%p\" -> \"%p\" [ label = \"%s\"; ]\n",
            (void *) parent,
            (void *) node,
            label);
}

void ggml_graph_dump_dot(const struct ggml_cgraph * gb, const struct ggml_cgraph * cgraph, const char * filename) {
    char color[16];

    FILE * fp = ggml_fopen(filename, "w");
    GGML_ASSERT(fp);

    fprintf(fp, "digraph G {\n");
    fprintf(fp, "  newrank = true;\n");
    fprintf(fp, "  rankdir = TB;\n");

    for (int i = 0; i < gb->n_nodes; i++) {
        struct ggml_tensor * node = gb->nodes[i];
        struct ggml_tensor * grad = ggml_graph_get_grad(gb, node);

        if (ggml_graph_get_parent(gb, node) != NULL) {
            continue;
        }

        if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            snprintf(color, sizeof(color), "yellow");
        } else if (grad) {
            if (ggml_graph_find(cgraph, node)) {
                snprintf(color, sizeof(color), "green");
            } else {
                snprintf(color, sizeof(color), "lightblue");
            }
        } else {
            snprintf(color, sizeof(color), "white");
        }

        fprintf(fp, "  \"%p\" [ "
                    "style = filled; fillcolor = %s; shape = record; "
                    "label=\"",
                (void *) node, color);

        if (strlen(node->name) > 0) {
            fprintf(fp, "%s (%s)|", node->name, ggml_type_name(node->type));
        } else {
            fprintf(fp, "(%s)|", ggml_type_name(node->type));
        }

        if (ggml_is_matrix(node)) {
            fprintf(fp, "%d [%" PRId64 ", %" PRId64 "] | <x>%s", i, node->ne[0], node->ne[1], ggml_op_symbol(node->op));
        } else {
            fprintf(fp, "%d [%" PRId64 ", %" PRId64 ", %" PRId64 "] | <x>%s", i, node->ne[0], node->ne[1], node->ne[2], ggml_op_symbol(node->op));
        }

        if (grad) {
            fprintf(fp, " | <g>%s\"; ]\n", ggml_op_symbol(grad->op));
        } else {
            fprintf(fp, "\"; ]\n");
        }
    }

    for (int i = 0; i < gb->n_leafs; i++) {
        struct ggml_tensor * node = gb->leafs[i];

        snprintf(color, sizeof(color), "pink");

        fprintf(fp, "  \"%p\" [ "
                    "style = filled; fillcolor = %s; shape = record; "
                    "label=\"<x>",
                (void *) node, color);

        if (strlen(node->name) > 0) {
            fprintf(fp, "%s (%s)|", node->name, ggml_type_name(node->type));
        } else {
            fprintf(fp, "(%s)|", ggml_type_name(node->type));
        }

        fprintf(fp, "CONST %d [%" PRId64 ", %" PRId64 "]", i, node->ne[0], node->ne[1]);
        if (ggml_nelements(node) < 5 && node->data != NULL) {
            fprintf(fp, " | (");
            for (int j = 0; j < ggml_nelements(node); j++) {
                // FIXME: use ggml-backend to obtain the tensor data
                //if (node->type == GGML_TYPE_I8 || node->type == GGML_TYPE_I16 || node->type == GGML_TYPE_I32) {
                //    fprintf(fp, "%d", ggml_get_i32_1d(node, j));
                //}
                //else if (node->type == GGML_TYPE_F32 ||
                //         node->type == GGML_TYPE_F16 ||
                //         node->type == GGML_TYPE_BF16) {
                //    fprintf(fp, "%.1e", (double)ggml_get_f32_1d(node, j));
                //}
                //else
                {
                    fprintf(fp, "#");
                }
                if (j < ggml_nelements(node) - 1) {
                    fprintf(fp, ", ");
                }
            }
            fprintf(fp, ")");
        }
        fprintf(fp, "\"; ]\n");
    }

    for (int i = 0; i < gb->n_nodes; i++) {
        struct ggml_tensor * node = gb->nodes[i];

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j]) {
                char label[16];
                snprintf(label, sizeof(label), "src %d", j);
                ggml_graph_dump_dot_node_edge(fp, gb, node, node->src[j], label);
            }
        }
    }

    for (int i = 0; i < gb->n_leafs; i++) {
        struct ggml_tensor * node = gb->leafs[i];

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j]) {
                char label[16];
                snprintf(label, sizeof(label), "src %d", j);
                ggml_graph_dump_dot_leaf_edge(fp, node, node->src[j], label);
            }
        }
    }

    fprintf(fp, "}\n");

    fclose(fp);

    GGML_LOG_INFO("%s: dot -Tpng %s -o %s.png && open %s.png\n", __func__, filename, filename, filename);
}

////////////////////////////////////////////////////////////////////////////////

void ggml_set_input(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor->op == GGML_OP_NONE);
    tensor->flags |= GGML_TENSOR_FLAG_INPUT;
}

void ggml_set_output(struct ggml_tensor * tensor) {
    for (struct ggml_tensor * cur = tensor; cur != NULL; cur = cur->view_src) {
        cur->flags |= GGML_TENSOR_FLAG_OUTPUT;
    }
}

void ggml_set_param(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor->op == GGML_OP_NONE);
    tensor->flags |= GGML_TENSOR_FLAG_PARAM;
}

void ggml_set_loss(struct ggml_tensor * tensor) {
    GGML_ASSERT(ggml_is_scalar(tensor));
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    tensor->flags |= GGML_TENSOR_FLAG_LOSS;
}

////////////////////////////////////////////////////////////////////////////////

void ggml_quantize_init(enum ggml_type type) {
    ggml_critical_section_start();

    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:   iq2xs_init_impl(type); break;
        case GGML_TYPE_IQ3_XXS: iq3xs_init_impl(256); break;
        case GGML_TYPE_IQ3_S:   iq3xs_init_impl(512); break;
        default: // nothing
            break;
    }

    ggml_critical_section_end();
}

void ggml_quantize_free(void) {
    ggml_critical_section_start();

    iq2xs_free_impl(GGML_TYPE_IQ2_XXS);
    iq2xs_free_impl(GGML_TYPE_IQ2_XS);
    iq2xs_free_impl(GGML_TYPE_IQ2_S);
    iq2xs_free_impl(GGML_TYPE_IQ1_S);
    iq2xs_free_impl(GGML_TYPE_IQ1_M);
    iq3xs_free_impl(256);
    iq3xs_free_impl(512);

    ggml_critical_section_end();
}

bool ggml_quantize_requires_imatrix(enum ggml_type type) {
    return
        type == GGML_TYPE_IQ2_XXS ||
        type == GGML_TYPE_IQ2_XS  ||
        type == GGML_TYPE_IQ1_S;//   ||
        //type == GGML_TYPE_IQ1_M;
}

size_t ggml_quantize_chunk(
        enum ggml_type   type,
           const float * src,
                  void * dst,
               int64_t   start,
               int64_t   nrows,
               int64_t   n_per_row,
           const float * imatrix) {
    const int64_t n = nrows * n_per_row;

    if (ggml_quantize_requires_imatrix(type)) {
        GGML_ASSERT(imatrix != NULL);
    }

    GGML_ASSERT(start % type_traits[type].blck_size == 0);
    GGML_ASSERT(start % n_per_row == 0);

    ggml_quantize_init(type); // this is noop if already initialized

    const size_t start_row = start / n_per_row;
    const size_t row_size  = ggml_row_size(type, n_per_row);

    size_t result = 0;

    switch (type) {
        case GGML_TYPE_Q1_0:    result = quantize_q1_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q2_0:    result = quantize_q2_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_PQ2_0: result = quantize_pq2_0(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_PTQ1_0: result = quantize_ptq1_0(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q4_0:    result = quantize_q4_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q4_1:    result = quantize_q4_1   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q5_0:    result = quantize_q5_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q5_1:    result = quantize_q5_1   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q8_0:    result = quantize_q8_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q8_CR:   result = quantize_q8_cr  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AI8H:    result = quantize_ai8h   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_S4G64:   result = quantize_s4g64  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q5_CR:   result = quantize_q5_cr  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q6_CR:   result = quantize_q6_cr  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_MXFP4:   result = quantize_mxfp4  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_NVFP4:   result = quantize_nvfp4  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_F8_E4M3: result = quantize_f8_e4m3(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q2_K:    result = quantize_q2_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q3_K:    result = quantize_q3_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q4_K:    result = quantize_q4_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q5_K:    result = quantize_q5_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q6_K:    result = quantize_q6_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TQ1_0:   result = quantize_tq1_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TQ2_0:   result = quantize_tq2_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ2_XXS: result = quantize_iq2_xxs(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ2_XS:  result = quantize_iq2_xs (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ3_XXS: result = quantize_iq3_xxs(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ3_S:   result = quantize_iq3_s  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ2_S:   result = quantize_iq2_s  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ1_S:   result = quantize_iq1_s  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ1_M:   result = quantize_iq1_m  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ4_NL:  result = quantize_iq4_nl (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ4_XS:  result = quantize_iq4_xs (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TURBO3_0: result = quantize_turbo3_0(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TURBO4_0: result = quantize_turbo4_0(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TURBO2_0: result = quantize_turbo2_0(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TQ6_0:   result = quantize_tq6_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TQ5_0:   result = quantize_tq5_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TQ3_1S:  result = quantize_tq3_1s(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TQ4_1S:  result = quantize_tq4_1s(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIF25_V3:     result = quantize_aif25_v3    (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIF25_V3_128: result = quantize_aif25_v3_128(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIF35_V3:     result = quantize_aif35_v3    (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIF35_V3_128: result = quantize_aif35_v3_128(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIT5V_U2_512: result = quantize_ait5v_u2_512(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIT4V_U2_512: result = quantize_ait4v_u2_512(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIT2V:        result = quantize_ait2v (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIT25V:       result = quantize_ait25v(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIT3V:        result = quantize_ait3v (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIT35V:       result = quantize_ait35v (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIT175V:      result = quantize_ait175v(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIT3V2:       result = quantize_ait3v2 (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIT35V2:      result = quantize_ait35v2(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIT25V2:      result = quantize_ait25v2(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AIT1V:        GGML_ABORT("legacy AIT1V (type 144) layout is incompatible with v0.9.6.5+ TRI-2B; re-encode this file as AIT1V_T2B (type 145)");
        case GGML_TYPE_AIT1V_T2B:    result = quantize_ait1v_t2b(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_AI65NL:
            {
                GGML_ASSERT(nrows % AI65NL_SLAB_ROWS == 0 && n_per_row % AI65NL_SPAN == 0);
                const size_t slab_bytes = ai65nl_slab_bytes(n_per_row);
                const float * src_p = src + start;
                char * dst_p = (char *) dst + start_row * row_size;
                for (int64_t r = 0; r < nrows; r += AI65NL_SLAB_ROWS) {
                    const bool ok = ai65nl_quantize_slab(src_p + r * n_per_row, n_per_row, dst_p + (size_t) (r / AI65NL_SLAB_ROWS) * slab_bytes);
                    GGML_ASSERT(ok);
                }
                result = (size_t) nrows * row_size;
            } break;
        case GGML_TYPE_F16:
            {
                size_t elemsize = sizeof(ggml_fp16_t);
                ggml_fp32_to_fp16_row(src + start, (ggml_fp16_t *)dst + start, n);
                result = n * elemsize;
            } break;
        case GGML_TYPE_BF16:
            {
                size_t elemsize = sizeof(ggml_bf16_t);
                ggml_fp32_to_bf16_row_ref(src + start, (ggml_bf16_t *)dst + start, n);
                result = n * elemsize;
            } break;
        case GGML_TYPE_F32:
            {
                size_t elemsize = sizeof(float);
                result = n * elemsize;
                memcpy((uint8_t *)dst + start * elemsize, src + start, result);
            } break;
        default:
            assert(false);
    }

    GGML_ASSERT(result == nrows * row_size);

    return result;
}

////////////////////////////////////////////////////////////////////////////////

void ggml_log_get(ggml_log_callback * log_callback, void ** user_data) {
    *log_callback = g_logger_state.log_callback;
    *user_data    = g_logger_state.log_callback_user_data;
}

void ggml_log_set(ggml_log_callback log_callback, void * user_data) {
    g_logger_state.log_callback = log_callback ? log_callback : ggml_log_callback_default;
    g_logger_state.log_callback_user_data = user_data;
}

void ggml_threadpool_params_init(struct ggml_threadpool_params * p, int n_threads) {
    p->n_threads  = n_threads;
    p->prio       = 0;     // default priority (usually means normal or inherited)
    p->poll       = 50;    // hybrid-polling enabled
    p->strict_cpu = false; // no strict placement (all threads share same cpumask)
    p->paused     = false; // threads are ready to go
    memset(p->cpumask, 0, GGML_MAX_N_THREADS); // all-zero means use the default affinity (usually inherited)
}

struct ggml_threadpool_params ggml_threadpool_params_default(int n_threads) {
    struct ggml_threadpool_params p;
    ggml_threadpool_params_init(&p, n_threads);
    return p;
}

bool ggml_threadpool_params_match(const struct ggml_threadpool_params * p0, const struct ggml_threadpool_params * p1) {
    if (p0->n_threads  != p1->n_threads  ) return false;
    if (p0->prio       != p1->prio       ) return false;
    if (p0->poll       != p1->poll       ) return false;
    if (p0->strict_cpu != p1->strict_cpu ) return false;
    return memcmp(p0->cpumask, p1->cpumask, GGML_MAX_N_THREADS) == 0;
}

// MoE always-resident expert bank table (see ggml.h). Written only at model load, before compute.
#define GGML_MOE_BANK_MAX_TENSORS 512
#define GGML_MOE_BANK_MAX_EXPERTS 512

struct ggml_moe_bank_entry_s {
    const void * data;
    int32_t      layer;
    int32_t      n_expert;
    bool         has_bank;
    uint8_t      in_bank[GGML_MOE_BANK_MAX_EXPERTS];
    // fork AIPFIX ONEPATH: the bank rows of this tensor's experts (bank tensor data, type, expert stride, slot or -1)
    const void * rows_data;
    int32_t      rows_type;
    size_t       rows_nb2;
    int16_t      rows_slot[GGML_MOE_BANK_MAX_EXPERTS];
};

static struct ggml_moe_bank_entry_s g_moe_bank[GGML_MOE_BANK_MAX_TENSORS];
static int g_moe_bank_n = 0;
static bool g_moe_bank_any = false; // some registered tensor has bank experts (recomputed on register/unregister)

static void ggml_moe_bank_refresh_any(void) {
    g_moe_bank_any = false;
    for (int i = 0; i < g_moe_bank_n; ++i) {
        g_moe_bank_any = g_moe_bank_any || g_moe_bank[i].has_bank;
    }
}

void ggml_moe_bank_register(const void * weight_data, int32_t layer, int32_t n_expert, const uint8_t * in_bank) {
    if (!weight_data || n_expert <= 0 || n_expert > GGML_MOE_BANK_MAX_EXPERTS) {
        return;
    }
    struct ggml_moe_bank_entry_s * e = NULL;
    for (int i = 0; i < g_moe_bank_n; ++i) {
        if (g_moe_bank[i].data == weight_data) {
            e = &g_moe_bank[i];
            break;
        }
    }
    if (!e) {
        if (g_moe_bank_n >= GGML_MOE_BANK_MAX_TENSORS) {
            GGML_LOG_WARN("%s: table full, tensor not registered\n", __func__);
            return;
        }
        e = &g_moe_bank[g_moe_bank_n++];
    }
    memset(e, 0, sizeof(*e));
    e->data     = weight_data;
    e->layer    = layer;
    e->n_expert = n_expert;
    if (in_bank) {
        for (int32_t i = 0; i < n_expert; ++i) {
            e->in_bank[i] = in_bank[i] ? 1 : 0;
            e->has_bank   = e->has_bank || in_bank[i];
        }
    }
    ggml_moe_bank_refresh_any();
}

void ggml_moe_bank_unregister(const void * weight_data) {
    for (int i = 0; i < g_moe_bank_n; ++i) {
        if (g_moe_bank[i].data == weight_data) {
            g_moe_bank[i] = g_moe_bank[--g_moe_bank_n];
            ggml_moe_bank_refresh_any();
            return;
        }
    }
}

bool ggml_moe_bank_any(void) {
    return g_moe_bank_any;
}

#ifdef _MSC_VER
static volatile LONG g_moe_bucket_split_refs = 0;
#else
static int g_moe_bucket_split_refs = 0;
#endif

void ggml_moe_bucket_split_add_ref(int delta) {
#ifdef _MSC_VER
    const LONG after = InterlockedExchangeAdd(&g_moe_bucket_split_refs, (LONG) delta) + (LONG) delta;
    GGML_ASSERT(after >= 0);
#else
    const int after = __atomic_add_fetch(&g_moe_bucket_split_refs, delta, __ATOMIC_ACQ_REL);
    GGML_ASSERT(after >= 0);
#endif
}

bool ggml_moe_bucket_split_any(void) {
#ifdef _MSC_VER
    return InterlockedCompareExchange(&g_moe_bucket_split_refs, 0, 0) > 0;
#else
    return __atomic_load_n(&g_moe_bucket_split_refs, __ATOMIC_ACQUIRE) > 0;
#endif
}

// fork AIPFIX ONEPATH: set by the CUDA expert cache while its device tables hold the bank rows of every banked tensor
#ifdef _MSC_VER
static volatile LONG g_moe_bank_onepath_live = 0;
#else
static int g_moe_bank_onepath_live = 0;
#endif

void ggml_moe_bank_onepath_set_live(bool live) {
#ifdef _MSC_VER
    InterlockedExchange(&g_moe_bank_onepath_live, live ? 1 : 0);
#else
    __atomic_store_n(&g_moe_bank_onepath_live, live ? 1 : 0, __ATOMIC_RELEASE);
#endif
}

bool ggml_moe_bank_onepath_live(void) {
#ifdef _MSC_VER
    return InterlockedCompareExchange(&g_moe_bank_onepath_live, 0, 0) != 0;
#else
    return __atomic_load_n(&g_moe_bank_onepath_live, __ATOMIC_ACQUIRE) != 0;
#endif
}

const uint8_t * ggml_moe_bank_lookup(const void * weight_data) {
    // no tensor with a bank (every model without hot-bank tensors): nothing to look up
    if (!g_moe_bank_any) {
        return NULL;
    }
    static int skip = -1;
    if (skip < 0) {
        const char * v = getenv("GGML_MOE_BANK_SKIP");
        skip = !(v && strcmp(v, "0") == 0);
    }
    if (!skip || !weight_data) {
        return NULL;
    }
    for (int i = 0; i < g_moe_bank_n; ++i) {
        if (g_moe_bank[i].data == weight_data) {
            return g_moe_bank[i].has_bank ? g_moe_bank[i].in_bank : NULL;
        }
    }
    return NULL;
}

void ggml_moe_bank_register_rows(const void * weight_data, const void * bank_data, int32_t bank_type, size_t bank_nb2,
        const int32_t * slot) {
    for (int i = 0; i < g_moe_bank_n; ++i) {
        struct ggml_moe_bank_entry_s * e = &g_moe_bank[i];
        if (e->data != weight_data || !e->has_bank) {
            continue;
        }
        e->rows_data = bank_data;
        e->rows_type = bank_type;
        e->rows_nb2  = bank_nb2;
        for (int32_t x = 0; x < e->n_expert; ++x) {
            e->rows_slot[x] = (int16_t) (e->in_bank[x] && slot[x] >= 0 ? slot[x] : -1);
        }
        return;
    }
}

bool ggml_moe_bank_rows(const void * weight_data, const void ** bank_data, int32_t * bank_type, size_t * bank_nb2,
        const int16_t ** slot) {
    if (!ggml_moe_bank_lookup(weight_data)) {
        return false;
    }
    for (int i = 0; i < g_moe_bank_n; ++i) {
        const struct ggml_moe_bank_entry_s * e = &g_moe_bank[i];
        if (e->data == weight_data) {
            if (!e->rows_data) {
                return false;
            }
            *bank_data = e->rows_data;
            *bank_type = e->rows_type;
            *bank_nb2  = e->rows_nb2;
            *slot      = e->rows_slot;
            return true;
        }
    }
    return false;
}

bool ggml_moe_bank_entry(int index, const void ** weight_data, int32_t * layer, int32_t * n_expert, const uint8_t ** in_bank) {
    if (index < 0 || index >= g_moe_bank_n) {
        return false;
    }
    const struct ggml_moe_bank_entry_s * e = &g_moe_bank[index];
    if (weight_data) { *weight_data = e->data; }
    if (layer)       { *layer       = e->layer; }
    if (n_expert)    { *n_expert    = e->n_expert; }
    if (in_bank)     { *in_bank     = e->in_bank; }
    return true;
}

bool ggml_moe_bank_census(bool (*resident)(void * user, const void * weight_data, int32_t expert), void * user,
        int32_t * layer_min, int32_t * layer_max, size_t * cache, size_t * bank, size_t * both) {
    *layer_min = INT32_MAX; *layer_max = -1; *cache = 0; *bank = 0; *both = 0;
    for (int i = 0; i < g_moe_bank_n; ++i) {
        const int32_t layer = g_moe_bank[i].layer;
        bool first = true; // count each layer once, at its first registered tensor
        for (int j = 0; j < i; ++j) {
            first = first && g_moe_bank[j].layer != layer;
        }
        if (!first || layer < 0) {
            continue;
        }
        *layer_min = MIN(*layer_min, layer);
        *layer_max = MAX(*layer_max, layer);
        for (int32_t e = 0; e < g_moe_bank[i].n_expert; ++e) {
            bool in_bank = false, complete = true;
            for (int j = i; j < g_moe_bank_n; ++j) {
                if (g_moe_bank[j].layer != layer) {
                    continue;
                }
                in_bank  = in_bank  || (e < g_moe_bank[j].n_expert && g_moe_bank[j].in_bank[e]);
                complete = complete && e < g_moe_bank[j].n_expert && resident(user, g_moe_bank[j].data, e);
            }
            *bank  += in_bank;
            *cache += complete && !in_bank;
            *both  += complete && in_bank;
        }
    }
    return *layer_max >= 0;
}
