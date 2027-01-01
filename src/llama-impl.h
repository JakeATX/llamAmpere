#pragma once

#include "ggml.h" // for ggml_log_level

#include <string>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <type_traits>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

#ifdef __GNUC__
#    if defined(__MINGW32__) && !defined(__clang__)
#        define LLAMA_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#    else
#        define LLAMA_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#    endif
#else
#    define LLAMA_ATTRIBUTE_FORMAT(...)
#endif

//
// logging
//

LLAMA_ATTRIBUTE_FORMAT(2, 3)
void llama_log_internal        (ggml_log_level level, const char * format, ...);
void llama_log_callback_default(ggml_log_level level, const char * text, void * user_data);

#define LLAMA_LOG(...)       llama_log_internal(GGML_LOG_LEVEL_NONE , __VA_ARGS__)
#define LLAMA_LOG_INFO(...)  llama_log_internal(GGML_LOG_LEVEL_INFO , __VA_ARGS__)
#define LLAMA_LOG_WARN(...)  llama_log_internal(GGML_LOG_LEVEL_WARN , __VA_ARGS__)
#define LLAMA_LOG_ERROR(...) llama_log_internal(GGML_LOG_LEVEL_ERROR, __VA_ARGS__)

// one-shot log line guard that the muted --fit trial pass does not use up (see ggml_log_once_epoch);
// declare the guard as: static std::atomic<int> g{-1};  log-only, never gate behaviour on it
static inline bool llama_log_once(std::atomic<int> & seen) {
    const int e = ggml_log_once_epoch();
    return seen.load(std::memory_order_relaxed) != e && seen.exchange(e, std::memory_order_relaxed) != e;
}
#define LLAMA_LOG_DEBUG(...) llama_log_internal(GGML_LOG_LEVEL_DEBUG, __VA_ARGS__)
#define LLAMA_LOG_CONT(...)  llama_log_internal(GGML_LOG_LEVEL_CONT , __VA_ARGS__)

//
// helpers
//

static inline void * llama_aligned_alloc(size_t alignment, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    void * ptr = nullptr;
    return posix_memalign(&ptr, alignment, size) == 0 ? ptr : nullptr;
#endif
}

static inline void llama_aligned_free(void * ptr) {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

template <typename T>
struct no_init {
    T value;
    no_init() = default;
};

template <typename dst_t, typename src_t>
static inline dst_t llama_cast(src_t v) {
    if constexpr (std::is_same_v<src_t, dst_t>) {
        return v;
    } else if constexpr (std::is_same_v<src_t, ggml_fp16_t> && std::is_same_v<dst_t, float>) {
        return ggml_fp16_to_fp32(v);
    } else if constexpr (std::is_same_v<src_t, float> && std::is_same_v<dst_t, ggml_fp16_t>) {
        return ggml_fp32_to_fp16(v);
    } else {
        static_assert(std::is_same_v<dst_t, void>, "unsupported type combination");
    }
}

// Helper: apply Hadamard rotation matrix to the last dimension via mul_mat
static inline ggml_tensor * llama_mul_mat_hadamard(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * rot) {
    const auto n = rot->ne[0];

    ggml_tensor * res;

    if (!ggml_is_contiguous(cur)) {
        res = ggml_cont_2d(ctx, cur, n, ggml_nelements(cur)/n);
    } else {
        res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur)/n);
    }
    res = ggml_mul_mat(ctx, rot, res);
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);

    return res;
}

// Prefetch the host pages needed to gather these rows.
void llama_prefetch_rows(const ggml_tensor * tensor, const int32_t * rows, size_t n_rows,
                         std::atomic<size_t> * remaining = nullptr);

struct time_meas {
    time_meas(int64_t & t_acc, bool disable = false);
    ~time_meas();

    const int64_t t_start_us;

    int64_t & t_acc;
};

template <typename T>
struct buffer_view {
    T * data;
    size_t size = 0;

    bool has_data() const {
        return data && size > 0;
    }
};

void llama_clear_tensor_data(ggml_tensor * t, size_t offset, size_t size);

// [PFGAP] helper threads created from a thread pinned to one CPU inherit that single CPU, so they compete with it for
// time. When the calling thread is pinned to exactly one CPU, give t every CPU except that one (Linux only; a no-op
// otherwise or when LLAMA_NO_THREAD_UNPIN=1). Only where threads run changes, never what they compute.
void llama_thread_off_caller_cpu(std::thread & t);

void replace_all(std::string & s, const std::string & search, const std::string & replace);

// TODO: rename to llama_format ?
LLAMA_ATTRIBUTE_FORMAT(1, 2)
std::string format(const char * fmt, ...);

std::string llama_format_tensor_shape(const std::vector<int64_t> & ne);
std::string llama_format_tensor_shape(const struct ggml_tensor * t);

// [SELFCOMMIT] LLAMA_SELFCOMMIT / GGML_CUDA_SELFCOMMIT (0/unset = off, 1 = on, check = on + bit-exact verify)
static inline int llama_parse_mode_flag(const char * e) {
    if (e == nullptr || e[0] == '\0') {
        return 0;
    }
    if (std::strcmp(e, "check") == 0) {
        return 2;
    }
    if (std::strcmp(e, "0") == 0 ||
            std::strcmp(e, "off") == 0 || std::strcmp(e, "OFF") == 0 ||
            std::strcmp(e, "false") == 0 || std::strcmp(e, "FALSE") == 0 ||
            std::strcmp(e, "no") == 0 || std::strcmp(e, "NO") == 0) {
        return 0;
    }
    if (std::strcmp(e, "true") == 0 || std::strcmp(e, "TRUE") == 0 ||
            std::strcmp(e, "on") == 0 || std::strcmp(e, "ON") == 0 ||
            std::strcmp(e, "yes") == 0 || std::strcmp(e, "YES") == 0) {
        return 1;
    }
    return std::atoi(e) != 0 ? 1 : 0;
}

static inline int llama_selfcommit_mode() {
    static const int mode = [] {
        const char * e = std::getenv("LLAMA_SELFCOMMIT");
        if (e == nullptr || e[0] == '\0') {
            e = std::getenv("GGML_CUDA_SELFCOMMIT");
        }
        return llama_parse_mode_flag(e);
    }();
    return mode;
}

static inline bool llama_selfcommit_enabled() {
    return llama_selfcommit_mode() != 0;
}

// [Q4S-WIN] LLAMA_Q4S_WIN / GGML_CUDA_Q4S_WIN (0/unset = off, 1 = on, check = on + bit-exact verify)
// Whole-window single-graph capture & zero-sync verify/decode path for qwen4exp.
// One value for the process, not one per context: llama_context's constructor asks for a new read, as a memory estimate (a
// no-allocation context) can run with the switch set and the start then go on without it. A later context built after the
// variable changed also changes what an earlier one reads.
inline std::atomic<int> & llama_q4s_win_cache() {
    static std::atomic<int> cache{-1}; // -1 = read at the next use
    return cache;
}

static inline void llama_q4s_win_reread() {
    llama_q4s_win_cache().store(-1, std::memory_order_relaxed);
}

static inline int llama_q4s_win_mode() {
    int mode = llama_q4s_win_cache().load(std::memory_order_relaxed);
    if (mode < 0) {
        const char * e = std::getenv("LLAMA_Q4S_WIN");
        if (e == nullptr || e[0] == '\0') {
            e = std::getenv("GGML_CUDA_Q4S_WIN");
        }
        mode = llama_parse_mode_flag(e);
        llama_q4s_win_cache().store(mode, std::memory_order_relaxed);
    }
    return mode;
}

static inline bool llama_q4s_win_enabled() {
    return llama_q4s_win_mode() != 0;
}

// arrays are rendered only until the result is longer than max_len
std::string gguf_kv_to_str(const struct gguf_context * ctx_gguf, int i, size_t max_len = SIZE_MAX);
