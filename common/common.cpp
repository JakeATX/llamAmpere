#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include "build-info.h"
#include "common.h"
#include "ggml-defaults.h"
#include "decensor.h"
#include "glp.h"
#include "arch-defaults.h"
#include "feature-status.h"

#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-ink-admit.h"

#include "fit.h"
#include "log.h"
#include "llama.h"
#include "sampling.h"
#include "spec-defaults.h"
#include "speculative.h"
#include "preset.h"
#include "preset-auto.h"
#include "unicode.h"

#include <algorithm>
#include <cerrno>
#include <atomic>
#include <cctype>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <chrono>
#include <cstdarg>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(__APPLE__) && defined(__MACH__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <locale>
#include <windows.h>
#include <string.h>
#include <fcntl.h>
#include <io.h>
#ifndef fileno
#define fileno _fileno
#endif
#ifndef isatty
#define isatty _isatty
#endif
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#if !defined(_WIN32)
#include <sys/types.h>
#include <pwd.h>
#endif

#if defined(_AIX)
#include <sys/systemcfg.h>
#endif

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

common_time_meas::common_time_meas(int64_t & t_acc, bool disable) : t_start_us(disable ? -1 : ggml_time_us()), t_acc(t_acc) {}

common_time_meas::~common_time_meas() {
    if (t_start_us >= 0) {
        t_acc += ggml_time_us() - t_start_us;
    }
}

//
// CPU utils
//

int32_t common_cpu_get_num_physical_cores() {
#if defined(_AIX)
    int32_t logical_cpus = _system_configuration.ncpus;
    int32_t smt_threads = _system_configuration.smt_threads;
    if (smt_threads > 0) {
        return static_cast<int32_t>(logical_cpus / smt_threads);
    }
    if (logical_cpus > 0) {
        return static_cast<int32_t>(logical_cpus);
    }
#elif defined(__linux__)
    // enumerate the set of thread siblings, num entries is num cores
    std::unordered_set<std::string> siblings;
    for (uint32_t cpu=0; cpu < UINT32_MAX; ++cpu) {
        std::ifstream thread_siblings("/sys/devices/system/cpu/cpu"
            + std::to_string(cpu) + "/topology/thread_siblings");
        if (!thread_siblings.is_open()) {
            break; // no more cpus
        }
        std::string line;
        if (std::getline(thread_siblings, line)) {
            siblings.insert(line);
        }
    }
    if (!siblings.empty()) {
        return static_cast<int32_t>(siblings.size());
    }
#elif defined(__APPLE__) && defined(__MACH__)
    int32_t num_physical_cores;
    size_t len = sizeof(num_physical_cores);
    int result = sysctlbyname("hw.perflevel0.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
    result = sysctlbyname("hw.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
#elif defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    unsigned int n_threads_win = std::thread::hardware_concurrency();
    unsigned int default_threads = n_threads_win > 0 ? (n_threads_win <= 4 ? n_threads_win : n_threads_win / 2) : 4;

    DWORD buffer_size = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buffer_size)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
            return default_threads;
        }
    }

    std::vector<char> buffer(buffer_size);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &buffer_size)) {
        return default_threads;
    }

    int32_t num_physical_cores = 0;
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    while (buffer_size > 0) {
        if (info->Relationship == RelationProcessorCore) {
            num_physical_cores += info->Processor.GroupCount;
        }
        buffer_size -= info->Size;
        info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(reinterpret_cast<char*>(info) + info->Size);
    }

    return num_physical_cores > 0 ? num_physical_cores : default_threads;
#endif
    unsigned int n_threads = std::thread::hardware_concurrency();
    return n_threads > 0 ? (n_threads <= 4 ? n_threads : n_threads / 2) : 4;
}

#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
#include <pthread.h>

static void cpuid(unsigned leaf, unsigned subleaf,
                  unsigned *eax, unsigned *ebx, unsigned *ecx, unsigned *edx) {
    __asm__("movq\t%%rbx,%%rsi\n\t"
            "cpuid\n\t"
            "xchgq\t%%rbx,%%rsi"
            : "=a"(*eax), "=S"(*ebx), "=c"(*ecx), "=d"(*edx)
            : "0"(leaf), "2"(subleaf));
}

static int pin_cpu(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
}

static bool is_hybrid_cpu(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(7, 0, &eax, &ebx, &ecx, &edx);
    return !!(edx & (1u << 15));
}

static bool is_running_on_efficiency_core(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(0x1a, 0, &eax, &ebx, &ecx, &edx);
    int intel_atom = 0x20;
    int core_type = (eax & 0xff000000u) >> 24;
    return core_type == intel_atom;
}

static int cpu_count_math_cpus(int n_cpu) {
    int result = 0;
    for (int cpu = 0; cpu < n_cpu; ++cpu) {
        if (pin_cpu(cpu)) {
            return -1;
        }
        if (is_running_on_efficiency_core()) {
            continue; // efficiency cores harm lockstep threading
        }
        ++cpu; // hyperthreading isn't useful for linear algebra
        ++result;
    }
    return result;
}

#endif // __x86_64__ && __linux__

/**
 * Returns number of CPUs on system that are useful for math.
 */
int32_t common_cpu_get_num_math() {
#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
    int n_cpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_cpu < 1) {
        return common_cpu_get_num_physical_cores();
    }
    if (is_hybrid_cpu()) {
        cpu_set_t affinity;
        if (!pthread_getaffinity_np(pthread_self(), sizeof(affinity), &affinity)) {
            int result = cpu_count_math_cpus(n_cpu);
            pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity);
            if (result > 0) {
                return result;
            }
        }
    }
#elif defined(__riscv) && defined(__linux__)
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    int32_t n_a100 = 0;
    while (std::getline(cpuinfo, line)) {
        std::istringstream fields(line);
        std::string key;
        std::string separator;
        uint64_t marchid;
        if (fields >> key >> separator >> std::hex >> marchid &&
            key == "marchid" && separator == ":" && marchid == UINT64_C(0x8000000041000002)) {
            ++n_a100;
        }
    }
    if (n_a100 > 0) {
        return n_a100;
    }
#elif defined(__powerpc64__) || defined(__powerpc__)
    int32_t smt_factor = 1;
    int phy_cpus = common_cpu_get_num_physical_cores();
    int logical_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (phy_cpus > 0 && logical_cpus > phy_cpus) {
        smt_factor = logical_cpus / phy_cpus;
    }
    return phy_cpus * std::min(smt_factor, 2);
#endif
    return common_cpu_get_num_physical_cores();
}

// Helper for setting process priority

#if defined(_WIN32)

bool set_process_priority(enum ggml_sched_priority prio) {
    if (prio == GGML_SCHED_PRIO_NORMAL) {
        return true;
    }

    DWORD p = NORMAL_PRIORITY_CLASS;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = BELOW_NORMAL_PRIORITY_CLASS; break;
        case GGML_SCHED_PRIO_NORMAL:   p = NORMAL_PRIORITY_CLASS;       break;
        case GGML_SCHED_PRIO_MEDIUM:   p = ABOVE_NORMAL_PRIORITY_CLASS; break;
        case GGML_SCHED_PRIO_HIGH:     p = HIGH_PRIORITY_CLASS;         break;
        case GGML_SCHED_PRIO_REALTIME: p = REALTIME_PRIORITY_CLASS;     break;
    }

    if (!SetPriorityClass(GetCurrentProcess(), p)) {
        COM_WRN("failed to set process priority class %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#else // MacOS and POSIX
#include <sys/types.h>
#include <sys/resource.h>

bool set_process_priority(enum ggml_sched_priority prio) {
    if (prio == GGML_SCHED_PRIO_NORMAL) {
        return true;
    }

    int p = 0;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p =  5;  break;
        case GGML_SCHED_PRIO_NORMAL:   p =  0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   p = -5;  break;
        case GGML_SCHED_PRIO_HIGH:     p = -10; break;
        case GGML_SCHED_PRIO_REALTIME: p = -20; break;
    }

    if (setpriority(PRIO_PROCESS, 0, p) != 0) {
        COM_WRN("failed to set process priority %d : %s (%d)\n", prio, strerror(errno), errno);
        return false;
    }
    return true;
}

#endif

//
// CLI argument parsing
//


void postprocess_cpu_params(common_cpu_params & cpuparams, const common_cpu_params * role_model) {
    int32_t n_set = 0;

    if (cpuparams.n_threads < 0) {
        // Assuming everything about cpuparams is invalid
        if (role_model != nullptr) {
            cpuparams = *role_model;
        } else {
            cpuparams.n_threads = common_cpu_get_num_math();
        }
    }

    for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (cpuparams.cpumask[i]) {
            n_set++;
        }
    }

    if (n_set && n_set < cpuparams.n_threads) {
        // Not enough set bits, may experience performance issues.
        COM_WRN("Not enough set bits in CPU mask (%d) to satisfy requested thread count: %d\n", n_set, cpuparams.n_threads);
    }
}

bool parse_cpu_range(const std::string & range, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    size_t dash_loc = range.find('-');
    if (dash_loc == std::string::npos) {
        COM_ERR("%s", "Format of CPU range is invalid! Expected [<start>]-[<end>].\n");
        return false;
    }

    size_t start_i;
    size_t end_i;

    if (dash_loc == 0) {
        start_i = 0;
    } else {
        start_i = std::stoull(range.substr(0, dash_loc));
        if (start_i >= GGML_MAX_N_THREADS) {
            COM_ERR("%s", "Start index out of bounds!\n");
            return false;
        }
    }

    if (dash_loc == range.length() - 1) {
        end_i = GGML_MAX_N_THREADS - 1;
    } else {
        end_i = std::stoull(range.substr(dash_loc + 1));
        if (end_i >= GGML_MAX_N_THREADS) {
            COM_ERR("%s", "End index out of bounds!\n");
            return false;
        }
    }

    for (size_t i = start_i; i <= end_i; i++) {
        boolmask[i] = true;
    }

    return true;
}

bool parse_cpu_mask(const std::string & mask, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    // Discard potential 0x prefix
    size_t start_i = 0;
    if (mask.length() >= 2 && mask.substr(0, 2) == "0x") {
        start_i = 2;
    }

    size_t num_digits = mask.length() - start_i;
    num_digits = std::min<size_t>(num_digits, 128);

    size_t end_i = num_digits + start_i;

    for (size_t i = start_i, n = (num_digits*4 - 1); i < end_i; i++, n-=4) {
        char c = mask.at(i);
        int8_t id = c;

        if ((c >= '0' && c <= '9')) {
            id -= '0';
        } else if (c >= 'a' && c <= 'f') {
            id -= 'a' - 10;
        } else if (c >= 'A' && c <= 'F') {
            id -= 'A' - 10;
        } else {
            COM_ERR("Invalid hex character '%c' at position %d\n", c, int32_t(i));
            return false;
        }

        boolmask[  n  ] = boolmask[  n  ] || ((id & 8) != 0);
        boolmask[n - 1] = boolmask[n - 1] || ((id & 4) != 0);
        boolmask[n - 2] = boolmask[n - 2] || ((id & 2) != 0);
        boolmask[n - 3] = boolmask[n - 3] || ((id & 1) != 0);
    }

    return true;
}

void common_init() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    common_log_set_prefix(common_log_main(), true);
    common_log_set_timestamps(common_log_main(), true);

    llama_log_set(common_log_default_callback, NULL);
}

void common_params_print_info(const common_params & params, bool print_devices) {
#ifdef NDEBUG
    const char * build_type = "";
#else
    const char * build_type = " (debug)";
#endif
    COM_TRC("%s: build %d (%s) with %s for %s%s\n", __func__, llama_build_number(), llama_commit(), llama_compiler(), llama_build_target(), build_type);

    const int verbosity = common_log_get_verbosity_thold();
    COM_INF("%s: verbosity = %d (adjust with the `-lv N` CLI arg)\n", __func__, verbosity);

    // device enumeration creates a primary context on CUDA backends, skip it when the caller does not own any device
    if (print_devices && verbosity >= LOG_LEVEL_TRACE) {
        COM_TRC("%s", "device_info:\n");
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            size_t free, total;
            ggml_backend_dev_memory(dev, &free, &total);
            COM_TRC("  - %-8s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), total / 1024 / 1024, free / 1024 / 1024);
        }
    }
    COM_TRC("%s\n", common_params_get_system_info(params).c_str());
}

std::string common_params_get_system_info(const common_params & params) {
    std::ostringstream os;

    os << "system_info: n_threads = " << params.cpuparams.n_threads;
    if (params.cpuparams_batch.n_threads != -1) {
        os << " (n_threads_batch = " << params.cpuparams_batch.n_threads << ")";
    }
#if defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    DWORD logicalProcessorCount = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    os << " / " << logicalProcessorCount << " | " << llama_print_system_info();
#else
    os << " / " << std::thread::hardware_concurrency() << " | " << llama_print_system_info();
#endif

    return os.str();
}

//
// String utils
//

std::string string_format(const char * fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int size = vsnprintf(NULL, 0, fmt, ap);
    GGML_ASSERT(size >= 0 && size < INT_MAX); // NOLINT
    std::vector<char> buf(size + 1);
    int size2 = vsnprintf(buf.data(), size + 1, fmt, ap2);
    GGML_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), size);
}

std::string string_strip(const std::string & str) {
    size_t start = 0;
    size_t end = str.size();
    while (start < end && std::isspace(str[start])) {
        start++;
    }
    while (end > start && std::isspace(str[end - 1])) {
        end--;
    }
    return str.substr(start, end - start);
}

std::string string_lcs(std::string_view a, std::string_view b) {
    if (a.empty() || b.empty()) return {};

    std::vector<std::vector<size_t>> dp(a.size() + 1, std::vector<size_t>(b.size() + 1, 0));
    size_t best_len = 0;
    size_t best_end_a = 0;

    for (size_t i = 1; i <= a.size(); ++i) {
        for (size_t j = 1; j <= b.size(); ++j) {
            if (a[i - 1] == b[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1] + 1;
                if (dp[i][j] > best_len) {
                    best_len = dp[i][j];
                    best_end_a = i;
                }
            }
        }
    }
    return std::string(a.substr(best_end_a - best_len, best_len));
}

std::string string_get_sortable_timestamp() {
    using clock = std::chrono::system_clock;

    const clock::time_point current_time = clock::now();
    const time_t as_time_t = clock::to_time_t(current_time);
    char timestamp_no_ns[100];
    std::strftime(timestamp_no_ns, 100, "%Y_%m_%d-%H_%M_%S", std::localtime(&as_time_t));

    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        current_time.time_since_epoch() % 1000000000).count();
    char timestamp_ns[11];
    snprintf(timestamp_ns, 11, "%09" PRId64, ns);

    return std::string(timestamp_no_ns) + "." + std::string(timestamp_ns);
}

void string_replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) {
        return;
    }
    std::string builder;
    builder.reserve(s.length());
    size_t pos = 0;
    size_t last_pos = 0;
    while ((pos = s.find(search, last_pos)) != std::string::npos) {
        builder.append(s, last_pos, pos - last_pos);
        builder.append(replace);
        last_pos = pos + search.length();
    }
    builder.append(s, last_pos, std::string::npos);
    s = std::move(builder);
}

std::string regex_escape(const std::string & s) {
    static const std::regex special_chars("[.^$|()*+?\\[\\]{}\\\\]");
    return std::regex_replace(s, special_chars, "\\$&");
}

std::string string_join(const std::vector<std::string> & values, const std::string & separator) {
    std::ostringstream result;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            result << separator;
        }
        result << values[i];
    }
    return result.str();
}

std::vector<std::string> string_split(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);

    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }

    parts.push_back(str.substr(start));

    return parts;
}

std::string string_repeat(const std::string & str, size_t n) {
    if (n == 0) {
        return "";
    }

    std::string result;
    result.reserve(str.length() * n);

    for (size_t i = 0; i < n; ++i) {
        result += str;
    }

    return result;
}

std::string string_from(bool value) {
    return value ? "true" : "false";
}

std::string string_from(const std::vector<int> & values) {
    std::stringstream buf;

    buf << "[ ";
    bool first = true;
    for (auto e : values) {
        if (first) {
            first = false;
        } else {
            buf << ", ";
        }
        buf << std::to_string(e);
    }
    buf << " ]";

    return buf.str();
}

std::string string_from(const struct llama_context * ctx, const std::vector<llama_token> & tokens) {
    std::stringstream buf;

    buf << "[ ";

    bool first = true;
    for (const auto & token : tokens) {
        if (!first) {
            buf << ", ";
        } else {
            first = false;
        }

        auto detokenized = common_token_to_piece(ctx, token);

        buf << "'" << detokenized << "'"
            << ":" << std::to_string(token);
    }

    buf << " ]";

    return buf.str();
}

void string_process_escapes(std::string & input) {
    std::size_t input_len = input.length();
    std::size_t output_idx = 0;

    for (std::size_t input_idx = 0; input_idx < input_len; ++input_idx) {
        if (input[input_idx] == '\\' && input_idx + 1 < input_len) {
            switch (input[++input_idx]) {
                case 'n':  input[output_idx++] = '\n'; break;
                case 'r':  input[output_idx++] = '\r'; break;
                case 't':  input[output_idx++] = '\t'; break;
                case '\'': input[output_idx++] = '\''; break;
                case '\"': input[output_idx++] = '\"'; break;
                case '\\': input[output_idx++] = '\\'; break;
                case 'x':
                    // Handle \x12, etc
                    if (input_idx + 2 < input_len) {
                        const char x[3] = { input[input_idx + 1], input[input_idx + 2], 0 };
                        char *err_p = nullptr;
                        const long val = std::strtol(x, &err_p, 16);
                        if (err_p == x + 2) {
                            input_idx += 2;
                            input[output_idx++] = char(val);
                            break;
                        }
                    }
                    // fall through
                default:   input[output_idx++] = '\\';
                           input[output_idx++] = input[input_idx]; break;
            }
        } else {
            input[output_idx++] = input[input_idx];
        }
    }

    input.resize(output_idx);
}

bool string_parse_kv_override(const char * data, std::vector<llama_model_kv_override> & overrides) {
    const char * sep = strchr(data, '=');
    if (sep == nullptr || sep - data >= 128) {
        COM_ERR("%s: malformed KV override '%s'\n", __func__, data);
        return false;
    }
    llama_model_kv_override kvo;
    std::strncpy(kvo.key, data, sep - data);
    kvo.key[sep - data] = 0;
    sep++;
    if (strncmp(sep, "int:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        kvo.val_i64 = std::atol(sep);
    } else if (strncmp(sep, "float:", 6) == 0) {
        sep += 6;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_FLOAT;
        kvo.val_f64 = std::atof(sep);
    } else if (strncmp(sep, "bool:", 5) == 0) {
        sep += 5;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
        if (std::strcmp(sep, "true") == 0) {
            kvo.val_bool = true;
        } else if (std::strcmp(sep, "false") == 0) {
            kvo.val_bool = false;
        } else {
            COM_ERR("%s: invalid boolean value for KV override '%s'\n", __func__, data);
            return false;
        }
    } else if (strncmp(sep, "str:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        if (strlen(sep) > 127) {
            COM_ERR("%s: malformed KV override '%s', value cannot exceed 127 chars\n", __func__, data);
            return false;
        }
        strncpy(kvo.val_str, sep, 127);
        kvo.val_str[127] = '\0';
    } else {
        COM_ERR("%s: invalid type for KV override '%s'\n", __func__, data);
        return false;
    }
    overrides.emplace_back(std::move(kvo));
    return true;
}

static inline bool glob_class_match(const char c, const char * pattern, const char * class_end) {
    const char * class_start = pattern;
    bool negated = false;

    if (*class_start == '!') {
        negated = true;
        class_start++;
    }

    // If first character after negation is ']' or '-', treat it as literal
    if (*class_start == ']' || *class_start == '-') {
        if (class_start < class_end && *class_start == c) {
            return !negated;
        }
        class_start++;
    }

    bool matched = false;

    while (class_start < class_end) {
        if (class_start + 2 < class_end && class_start[1] == '-' && class_start[2] != ']') {
            char start_char = *class_start;
            char end_char = class_start[2];
            if (c >= start_char && c <= end_char) {
                matched = true;
                break;
            }
            class_start += 3;
        } else {
            if (*class_start == c) {
                matched = true;
                break;
            }
            class_start++;
        }
    }

    return negated ? !matched : matched;
}

// simple glob: * matches non-/ chars, ** matches anything including /, [] matches character class
// only wildcards recurse, too many wildcards: no match
static bool glob_match(const char * pattern, const char * str, int depth = 0) {
    if (depth >= COMMON_RECURSIVE_LIMIT) {
        return false;
    }
    while (*pattern != '\0') {
        if (pattern[0] == '*' && pattern[1] == '*') {
            const char * p = pattern + 2;
            for (;; str++) {
                if (glob_match(p, str, depth + 1)) return true;
                if (*str == '\0') return false;
            }
        }
        if (*pattern == '*') {
            const char * p = pattern + 1;
            for (; *str != '\0' && *str != '/'; str++) {
                if (glob_match(p, str, depth + 1)) return true;
            }
            return glob_match(p, str, depth + 1);
        }
        if (*pattern == '?' && *str != '\0' && *str != '/') {
            pattern++;
            str++;
            continue;
        }
        if (*pattern == '[') {
            const char * class_end = pattern + 1;
            // If first character after '[' is ']' or '-', treat it as literal
            if (*class_end == ']' || *class_end == '-') {
                class_end++;
            }
            while (*class_end != '\0' && *class_end != ']') {
                class_end++;
            }
            if (*class_end == ']') {
                if (*str == '\0' || !glob_class_match(*str, pattern + 1, class_end)) return false;
                pattern = class_end + 1;
                str++;
                continue;
            }
            if (*str != '[') return false;
            pattern++;
            str++;
            continue;
        }
        if (*pattern != *str) return false;
        pattern++;
        str++;
    }
    return *str == '\0';
}

bool glob_match(const std::string & pattern, const std::string & str) {
    return glob_match(pattern.c_str(), str.c_str());
}

//
// Filesystem utils
//

// Validate if a filename is safe to use
// To validate a full path, split the path by the OS-specific path separator, and validate each part with this function
bool fs_validate_filename(const std::string & filename, bool allow_subdirs) {
    if (!filename.length()) {
        // Empty filename invalid
        return false;
    }
    if (filename.length() > 255) {
        // Limit at common largest possible filename on Linux filesystems
        // to avoid unnecessary further validation
        // (On systems with smaller limits it will be caught by the OS)
        return false;
    }

    size_t offset = 0;
    while (offset < filename.size()) {
        utf8_parse_result result = common_parse_utf8_codepoint(filename, offset);

        if (result.status != utf8_parse_result::SUCCESS) {
            return false;
        }
        uint32_t c = result.codepoint;

        if ((result.bytes_consumed == 2 && c < 0x80) ||
            (result.bytes_consumed == 3 && c < 0x800) ||
            (result.bytes_consumed == 4 && c < 0x10000)) {
            return false;
        }

        // Check for forbidden codepoints:
        // - Control characters
        // - Unicode equivalents of illegal characters
        // - UTF-16 surrogate pairs
        // - UTF-8 replacement character
        // - Byte order mark (BOM)
        // - Illegal characters: / \ : * ? " < > |
        if (c <= 0x1F // Control characters (C0)
            || c == 0x7F // Control characters (DEL)
            || (c >= 0x80 && c <= 0x9F) // Control characters (C1)
            || c == 0xFF0E // Fullwidth Full Stop (period equivalent)
            || c == 0x2215 // Division Slash (forward slash equivalent)
            || c == 0x2216 // Set Minus (backslash equivalent)
            || (c >= 0xD800 && c <= 0xDFFF) // UTF-16 surrogate pairs
            || c > 0x10FFFF // Max Unicode limit
            || c == 0xFFFD // Replacement Character (UTF-8)
            || c == 0xFEFF // Byte Order Mark (BOM)
            || c == ':' || c == '*' // Illegal characters
            || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            return false;
        }
        if (!allow_subdirs && (c == '/' || c == '\\')) {
            // Subdirectories not allowed, reject path separators
            return false;
        }
        offset += result.bytes_consumed;
    }

    // Reject any leading or trailing ' ', or any trailing '.', these are stripped on Windows and will cause a different filename
    // Unicode and other whitespace is not affected, only 0x20 space
    if (filename.front() == ' ' || filename.back() == ' ' || filename.back() == '.') {
        return false;
    }

    // Reject any ".." (currently stricter than necessary, it should be fine to just check for == ".." instead)
    if (filename.find("..") != std::string::npos) {
        return false;
    }

    // Reject "."
    if (filename == ".") {
        return false;
    }

    return true;
}

#ifdef _WIN32
std::string wstring_to_utf8(const std::wstring & str) {
    if (str.empty()) {
        return std::string();
    }

    int size = WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int)str.size(), NULL, 0, NULL, NULL);

    if (size <= 0) {
        return std::string();
    }

    std::string utf8(size, 0);
    WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int)str.size(), &utf8[0], size, NULL, NULL);

    return utf8;
}
#endif

void fs_write_atomic(const std::filesystem::path & path, const std::string & data) {
    // a random suffix gives every writer its own temporary file, across processes and containers
    std::random_device rd;
    const uint64_t id = ((uint64_t) rd() << 32) | rd();

    std::error_code ec;
    std::filesystem::path path_tmp = path;
    path_tmp += "." + std::to_string(id) + ".tmp";

    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream file(path_tmp, std::ios::binary);
    file << data;
    file.close();

    if (!file.fail()) {
        std::filesystem::rename(path_tmp, path, ec);
    }

    if (file.fail() || ec) {
        std::filesystem::remove(path_tmp, ec);
        throw std::runtime_error("failed to write file: " + path.string());
    }
}

bool fs_is_directory(const std::string & path) {
    std::filesystem::path dir(path);
    return std::filesystem::exists(dir) && std::filesystem::is_directory(dir);
}

std::string common_get_env(const std::string & name) {
#if defined(_WIN32)
    std::wstring wname;
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, name.c_str(), (int) name.size(), NULL, 0);
    if (wlen > 0) {
        wname.resize((size_t) wlen);
        MultiByteToWideChar(CP_UTF8, 0, name.c_str(), (int) name.size(), &wname[0], wlen);
        const wchar_t * wval = _wgetenv(wname.c_str());
        return wval == nullptr ? "" : wstring_to_utf8(wval);
    }
    return "";
#else
    const char * value = std::getenv(name.c_str());
    return value == nullptr ? "" : value;
#endif
}

void common_set_env(const std::string & name, const std::string & value) {
#if defined(_WIN32)
    _putenv_s(name.c_str(), value.c_str());
#else
    if (value.empty()) {
        unsetenv(name.c_str());
    } else {
        setenv(name.c_str(), value.c_str(), 1);
    }
#endif
}

#if !defined(_WIN32)
static std::filesystem::path get_home_directory() {
    std::filesystem::path home = common_get_env("HOME");
    if (!home.empty()) {
        return home;
    }
    const struct passwd * pw = getpwuid(getuid());
    if (!pw || !pw->pw_dir || !*pw->pw_dir) {
        throw std::runtime_error("Failed to find $HOME directory");
    }
    return pw->pw_dir;
}
#endif

std::filesystem::path fs_get_cache_directory() {
    std::filesystem::path cache_directory = common_get_env("LLAMA_CACHE");
    if (!cache_directory.empty()) {
        return cache_directory;
    }
#if defined(_WIN32)
    cache_directory = common_get_env("LOCALAPPDATA");
    if (cache_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
#elif defined(__APPLE__)
    cache_directory = get_home_directory() / "Library/Caches";
#else
    cache_directory = common_get_env("XDG_CACHE_HOME");
    if (cache_directory.empty()) {
        cache_directory = get_home_directory() / ".cache";
    }
#endif
    return cache_directory / "llama.cpp";
}

//
// Prompt-cache defaults
//

bool common_host_memory(uint64_t & total, uint64_t & available) {
    total     = 0;
    available = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        total     = st.ullTotalPhys;
        available = st.ullAvailPhys;
    }
#elif defined(__APPLE__) && defined(__MACH__)
    uint64_t memsize = 0;
    size_t   len     = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
        total = memsize;
    }
    // Total RAM cannot prove free RAM. Automatic fit stays off without a live query.
    return false;
#else
    std::ifstream f("/proc/meminfo");
    bool available_read = false;
    std::string   key;
    uint64_t      value = 0;
    std::string   unit;
    while (f >> key >> value >> unit) {
        if (key == "MemTotal:") {
            total = value * 1024;
        } else if (key == "MemAvailable:") {
            available = value * 1024;
            available_read = true;
        }
    }
    if (total == 0) {
        long pages = sysconf(_SC_PHYS_PAGES);
        long psize = sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && psize > 0) {
            total = (uint64_t) pages * (uint64_t) psize;
        }
    }
    if (!available_read) {
        return false; // unknown free RAM: callers must not budget from MemTotal
    }
    // gh-135 RAMTIER F1: a cgroup v2 limit (container, systemd slice) binds as it does for the expert arena;
    // /proc/meminfo shows the whole host there
    uint64_t cg_limit = 0, cg_room = 0;
    if (llama_host_ram_cgroup(&cg_limit, &cg_room)) {
        total     = std::min(total, cg_limit);
        available = std::min(available, cg_room);
    }
#endif
    return total > 0;
}

int32_t common_default_min_free_vram_mib() {
#ifdef _WIN32
    return 512;
#else
    return 256;
#endif
}

int32_t common_resolve_min_free_vram_mib(int32_t cli_mib, const char * env_val, bool * out_explicit) {
    if (out_explicit != nullptr) {
        *out_explicit = false;
    }
    constexpr uint64_t k_mib = 1024ull * 1024ull;
    const uint64_t max_mib = std::min<uint64_t>(
            (uint64_t) INT32_MAX,
            (uint64_t) (SIZE_MAX / k_mib));
    if (cli_mib == 0) {
        if (out_explicit != nullptr) {
            *out_explicit = true;
        }
        return 0;
    }
    if (cli_mib > 0) {
        if ((uint64_t) cli_mib > max_mib) {
            throw std::invalid_argument("min_free_vram_mib exceeds the supported size");
        }
        if (out_explicit != nullptr) {
            *out_explicit = true;
        }
        return cli_mib;
    }
    if (env_val == nullptr || *env_val == '\0') {
        return common_default_min_free_vram_mib();
    }
    std::string s(env_val);
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return common_default_min_free_vram_mib();
    }
    const size_t last = s.find_last_not_of(" \t\r\n");
    s = s.substr(first, last - first + 1);
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument(
                string_format("invalid min-free-vram-mib '%s': expected a non-negative integer number of MiB (0 disables)", s.c_str()));
    }
    unsigned long long parsed = 0;
    try {
        size_t pos = 0;
        parsed = std::stoull(s, &pos, 10);
        if (pos != s.size()) {
            throw std::invalid_argument("trailing characters");
        }
    } catch (const std::exception &) {
        throw std::invalid_argument(
                string_format("invalid min-free-vram-mib '%s': value out of range", s.c_str()));
    }
    if (parsed > max_mib) {
        throw std::invalid_argument(
                string_format("min-free-vram-mib %llu exceeds the supported maximum (%llu MiB)",
                        parsed, (unsigned long long) max_mib));
    }
    if (out_explicit != nullptr) {
        *out_explicit = true;
    }
    return (int32_t) parsed;
}

common_vram_headroom_result common_eval_vram_headroom(
        uint64_t free_bytes,
        uint64_t total_bytes,
        int32_t  floor_mib,
        bool     defaults_legacy,
        bool     strict_refuse) {
    common_vram_headroom_result r;
    r.floor_mib   = floor_mib;
    r.free_bytes  = free_bytes;
    r.total_bytes = total_bytes;
    if (floor_mib <= 0 || total_bytes == 0) {
        return r;
    }
    const uint64_t floor_bytes = (uint64_t) floor_mib * 1024ull * 1024ull;
    if (free_bytes < floor_bytes) {
        r.below_floor = true;
        r.refuse      = strict_refuse && !defaults_legacy;
    }
    return r;
}

int32_t common_prompt_cache_ram_auto_mib(uint64_t total, uint64_t available, std::string & why) {
    static const struct { uint32_t gb; int32_t mib; } tiers[] = {
        { 128, 20480 }, { 96, 16384 }, { 64, 12288 }, { 32, 8192 }, { 16, 4096 },
    };
    const uint64_t GiB = 1024ull*1024ull*1024ull;

    if (total == 0) {
        why = "host memory unknown, using the smallest tier";
        return 2048;
    }

    int32_t  mib  = 2048;
    uint32_t tier = 0;
    for (const auto & t : tiers) {
        // within 10% below the nominal size counts: a 64 GB machine reports ~61 GiB
        if ((double) total >= 0.9 * (double) t.gb * (double) GiB) {
            mib  = t.mib;
            tier = t.gb;
            break;
        }
    }

    char buf[256];
    if (tier > 0) {
        snprintf(buf, sizeof(buf), "%.1f GiB total host memory (>= %u GB tier)", total / (double) GiB, tier);
    } else {
        snprintf(buf, sizeof(buf), "%.1f GiB total host memory (< 16 GB tier)", total / (double) GiB);
    }
    why = buf;

    const uint64_t half_avail_mib = available / 2 / (1024*1024);
    if (available > 0 && (uint64_t) mib > half_avail_mib) {
        mib = (int32_t) std::max<uint64_t>(half_avail_mib, 1);
        snprintf(buf, sizeof(buf), ", clamped to half of the %.1f GiB available", available / (double) GiB);
        why += buf;
    }

    return mib;
}

std::filesystem::path common_prompt_cache_default_dir() try {
    std::filesystem::path base;
#if defined(_WIN32)
    const wchar_t * wbase = _wgetenv(L"LOCALAPPDATA");
    if (wbase == nullptr || wbase[0] == L'\0') {
        return {};
    }
    base = std::filesystem::path(wbase);
#elif defined(__APPLE__)
    base = get_home_directory() / "Library/Caches";
#else
    base = common_get_env("XDG_CACHE_HOME");
    if (base.empty()) {
        base = get_home_directory() / ".cache";
    }
#endif
    return base / "llamampere" / "prompt-cache";
} catch (const std::exception &) {
    return {}; // no home directory: the server runs without a disk tier
}

std::filesystem::path fs_get_config_directory() {
    std::filesystem::path config_directory;
#if defined(_WIN32)
    config_directory = common_get_env("APPDATA");
    if (config_directory.empty()) {
        throw std::runtime_error("Failed to find %APPDATA% directory");
    }
#else
    config_directory = common_get_env("XDG_CONFIG_HOME");
    if (config_directory.empty()) {
        config_directory = get_home_directory() / ".config";
    }
#endif
    return config_directory / "llama.cpp";
}

std::filesystem::path fs_get_cache_file(const std::string & filename) {
    GGML_ASSERT(filename.find(DIRECTORY_SEPARATOR) == std::string::npos);
    const std::filesystem::path cache_directory = fs_get_cache_directory();
    std::error_code ec;
    common_create_directories(cache_directory, ec);
    if (ec) {
        throw std::runtime_error("failed to create cache directory: " + cache_directory.string());
    }
    return cache_directory / filename;
}

//
// TTY utils
//

bool common_is_tty(FILE * file) {
#if defined(_WIN32)
    return _isatty(_fileno(file));
#else
    return isatty(fileno(file));
#endif
}

bool tty_can_use_colors() {
    // Check NO_COLOR environment variable (https://no-color.org/)
    if (const char * no_color = std::getenv("NO_COLOR")) {
        if (no_color[0] != '\0') {
            return false;
        }
    }

    // Check TERM environment variable
    if (const char * term = std::getenv("TERM")) {
        if (std::strcmp(term, "dumb") == 0) {
            return false;
        }
    }

    // Check if stdout and stderr are connected to a terminal
    // We check both because log messages can go to either
    return common_is_tty(stdout) || common_is_tty(stderr);
}

bool tty_enable_ansi() {
#if defined(_WIN32)
    // a Windows console renders ANSI sequences only in virtual terminal mode, pipes and files take them as is
    for (DWORD id : { STD_OUTPUT_HANDLE, STD_ERROR_HANDLE }) {
        HANDLE h    = GetStdHandle(id);
        DWORD  mode = 0;
        if (GetConsoleMode(h, &mode) && !SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
            return false;
        }
    }
#endif
    return true;
}

//
// Model utils
//

// TODO: move to common/sampling
static void common_init_sampler_from_model(
    const llama_model * model,
    common_params_sampling & sparams) {

    const uint64_t config = sparams.user_sampling_config;

    auto get_int32 = [&](const char * key, int32_t & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[64] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            int32_t v = strtol(buf, &end, 10);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    auto get_float = [&](const char * key, float & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[128] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            float v = strtof(buf, &end);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    // Sampling sequence
    if (!(config & common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS)) {
        char buf[512] = {0};
        if (llama_model_meta_val_str(model, llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE), buf, sizeof(buf)) > 0) {
            const std::vector<std::string> sampler_names = string_split<std::string>(std::string(buf), ';');
            if (!sampler_names.empty()) {
                sparams.samplers = common_sampler_types_from_names(sampler_names);
            }
        }
    }

    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TOP_K),           sparams.top_k,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_K);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TOP_P),           sparams.top_p,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_P);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIN_P),           sparams.min_p,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIN_P);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY), sparams.xtc_probability, common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD),   sparams.xtc_threshold,   common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TEMP),            sparams.temp,            common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TEMP);
    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N),  sparams.penalty_last_n,  common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT),  sparams.penalty_repeat,  common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT);
    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT),        sparams.mirostat,        common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU),    sparams.mirostat_tau,    common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA),    sparams.mirostat_eta,    common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA);
}

struct common_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top

    common_threadpools threadpools;

    llama_model_ptr   model;
    llama_context_ptr context;

    std::vector<llama_adapter_lora_ptr> lora;

    std::vector<common_sampler_ptr> samplers;
    std::vector<llama_sampler_seq_config> samplers_seq_config;
};

static const std::map<common_decision_type, std::string> COMMON_DECISION_TYPE_NAMES = {
    { COMMON_DECISION_TYPE_OPENJEV,        "openjev"       },
    { COMMON_DECISION_TYPE_LEV,            "lev"           },
    { COMMON_DECISION_TYPE_KEV,            "kev"           },
    { COMMON_DECISION_TYPE_NIMBLE,         "nimble"        },
    { COMMON_DECISION_TYPE_LAYA,           "laya"          },
    { COMMON_DECISION_TYPE_CLEF,           "clef"          },
    { COMMON_DECISION_TYPE_PPLX_DECIDER,   "pplx-decider"  },
    { COMMON_DECISION_TYPE_VLLM_DECISION2, "vllm-decision2" },
    { COMMON_DECISION_TYPE_VLLM_D3,        "vllm-d3"        },
    { COMMON_DECISION_TYPE_LFM2_D1,        "lfm2-d1"       },
    { COMMON_DECISION_TYPE_LFM2_D1_OMNI,   "lfm2-d1-omni"  },
    { COMMON_DECISION_TYPE_GRANITE_SWITCH, "granite-switch"},
    { COMMON_DECISION_TYPE_H2O_LIGHTNING,  "h2o-lightning" },
    { COMMON_DECISION_TYPE_NEMOTRON_DECISION, "nvidia-nemotron-decision" },
    { COMMON_DECISION_TYPE_MINICPM_OCR_JEV, "openbmb-minicpm-ocr-jev" },
    { COMMON_DECISION_TYPE_LFM3_D1,        "lfm3-d1"       },
    { COMMON_DECISION_TYPE_LFM3_D1_OMNI,   "lfm3-d1-omni"  },
    // for future models, ALWAYS add org name prefix to avoid name collisions, e.g. "orgname-modelname"
};

static common_decision_type common_decision_type_from_string(const std::string & str) {
    for (const auto & pair : COMMON_DECISION_TYPE_NAMES) {
        if (pair.second == str) {
            return pair.first;
        }
    }
    return COMMON_DECISION_TYPE_UNKNOWN;
}

common_decision_type common_get_decision_type(const struct llama_model * model) {
    char buf[64];
    if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    const std::string key = std::string(buf) + ".decision.type";
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    return common_decision_type_from_string(buf);
}

std::string common_sjkvarn_unfit_reason(const std::string & fname) {
    gguf_context_ptr gguf_ctx(llama_model_load_metadata(fname.c_str()));
    if (!gguf_ctx) {
        return "the model metadata cannot be read";
    }
    const gguf_context * ctx = gguf_ctx.get();
    const int64_t arch_id = gguf_find_key(ctx, "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(ctx, arch_id) != GGUF_TYPE_STRING) {
        return "the model metadata cannot be read";
    }
    const std::string arch = gguf_get_val_str(ctx, arch_id);
    const auto key = [&](const char * suffix) { return gguf_find_key(ctx, (arch + "." + suffix).c_str()); };
    // one unsigned value per entry: a scalar key gives one entry, an array one per layer
    const auto get = [&](const char * suffix) {
        std::vector<uint64_t> out;
        const int64_t id = key(suffix);
        if (id < 0) {
            return out;
        }
        const bool      arr = gguf_get_kv_type(ctx, id) == GGUF_TYPE_ARRAY;
        const gguf_type t   = arr ? gguf_get_arr_type(ctx, id) : gguf_get_kv_type(ctx, id);
        const size_t    n   = arr ? gguf_get_arr_n(ctx, id) : 1;
        const void * data   = arr ? gguf_get_arr_data(ctx, id) : gguf_get_val_data(ctx, id);
        for (size_t i = 0; i < n; ++i) {
            if (t == GGUF_TYPE_UINT32 || t == GGUF_TYPE_INT32) {
                out.push_back(static_cast<const uint32_t *>(data)[i]);
            } else if (t == GGUF_TYPE_UINT64 || t == GGUF_TYPE_INT64) {
                out.push_back(static_cast<const uint64_t *>(data)[i]);
            }
        }
        return out;
    };
    const auto first = [&](const char * suffix, uint64_t def) {
        const std::vector<uint64_t> v = get(suffix);
        return v.empty() ? def : v[0];
    };

    // architectures whose memory class does not take the SJ-KVaRN settings (llama_model::create_memory)
    for (const char * own : { "deepseek2", "deepseek2-ocr", "deepseek32", "deepseek4", "deepseek41", "glm-dsa", "glm5-next",
                              "minimax-m3", "moshi", "mistral-large4", "hy_v4", "hy_v4_flash", "dots3note", "t5", "t5encoder" }) {
        if (arch == own) {
            return "this architecture has its own KV cache";
        }
    }
    const std::vector<uint64_t> pooling = get("pooling_type"); // a value that does not exist (-1 in older files) = not set
    if ((!pooling.empty() && pooling[0] <= LLAMA_POOLING_TYPE_RANK) || (key("attention.causal") >= 0 && !gguf_get_val_bool(ctx, key("attention.causal")))) {
        return "not a text generation model";
    }
    if (first("attention.key_length_mla", 0) != 0) {
        return "MLA attention";
    }
    if (first("attention.shared_kv_layers", 0) != 0 || arch == "gemma3n") {
        return "layers that share the KV of another layer";
    }

    const uint64_t n_head = first("attention.head_count", 0);
    const uint64_t n_embd = first("embedding_length", 0);
    const uint64_t def    = n_head != 0 ? n_embd/n_head : 0;
    const uint64_t k      = first("attention.key_length", def);
    const uint64_t v      = first("attention.value_length", def);
    std::vector<std::pair<uint64_t, uint64_t>> widths = { { k, v } };
    if (first("attention.sliding_window", 0) != 0) {
        widths.push_back({ first("attention.key_length_swa", k), first("attention.value_length_swa", v) });
    }
    std::vector<uint64_t> n_head_kv = get("attention.head_count_kv");
    if (n_head_kv.empty()) {
        n_head_kv = get("attention.head_count");
    }
    bool pair = false;
    for (const auto & w : widths) {
        if (w.first != w.second || (w.first != 128 && w.first != 256 && w.first != 512)) {
            return string_format("%u/%u-wide K/V heads", (unsigned) w.first, (unsigned) w.second);
        }
        pair = pair || w.first == 128;
    }
    if (pair) {
        // 128-wide heads are stored as pairs: an even KV head count everywhere, one width per cache, the generic graph
        if (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp" || arch == "dflash") {
            return "128-wide heads in this architecture's own attention graph";
        }
        for (const uint64_t n : n_head_kv) {
            if (n % 2 != 0) {
                return "128-wide heads with an odd KV head count";
            }
        }
        if (first("nextn_predict_layers", 0) != 0) {
            return "128-wide heads with a built-in MTP drafter that shares the KV cache";
        }
    }
    return "";
}

bool common_sjkvarn_kv_on_cpu(int32_t n_gpu_layers, uint32_t n_layer) {
    // -ngl counts the output layer first: every layer that owns a KV cache is on a GPU from n_layer + 1 on (or -1 = all)
    return n_gpu_layers >= 0 && n_layer > 0 && (uint32_t) n_gpu_layers <= n_layer;
}

int32_t common_ub_small_card_ceiling(size_t gpu_total_mib, int32_t arch_ceiling) {
    const char * e = getenv("LLAMA_UB_SMALL_CARD_CEILING");
    if (!e || !e[0] || gpu_total_mib == 0 || gpu_total_mib >= 23552) {
        return 0;
    }
    char * end = nullptr;
    errno = 0;
    const long rows = strtol(e, &end, 10);
    if (errno != 0 || *end != '\0' || rows < 64 || rows > 65536) {
        return 0;
    }
    return std::min((int32_t) rows, arch_ceiling);
}

// memory of the smallest GPU in use in bytes, 0 = no GPU
static size_t common_min_gpu_total(const common_params & params, int * n_gpus = nullptr) {
    size_t min_total = 0;
    int    n         = 0;
    auto consider = [&](ggml_backend_dev_t dev) {
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            return;
        }
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        min_total = min_total ? std::min(min_total, total) : total;
        n++;
    };
    if (!params.devices.empty()) {
        for (auto * dev : params.devices) {
            consider(dev);
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            consider(ggml_backend_dev_get(i));
        }
    }
    if (n_gpus != nullptr) {
        *n_gpus = n;
    }
    return min_total;
}

static int common_gpu_count(const common_params & params) {
    int n = 0;
    common_min_gpu_total(params, &n);
    return n;
}

size_t common_fit_work_bytes(uint32_t n_ubatch, uint32_t n_users) {
    // Measured on an RTX 3090 with Q8_0 (3,584 wide) and AI-format (6,656 wide) dense models, batches of 256 to 4,096 rows: 80 to 306 MiB for
    // one user, 26 to 36 more for four. The amount does not depend on the context.
    return (size_t(110) << 20) + (size_t(25) << 20) * n_ubatch / 512 + (size_t(12) << 20) * (std::max(n_users, 1u) - 1);
}

int common_fit_keep_ctx_mode(const char * env, bool defaults_legacy) {
    if (env != nullptr && env[0] != '\0') {
        return std::clamp(atoi(env), 0, 3);
    }
    return defaults_legacy ? 0 : 3;
}

uint32_t common_fit_ctx_floor(const common_gguf_info & info, bool kv_4bit, size_t gpu_total_mib, uint32_t n_slots) {
    const uint32_t step = 256 * std::max<uint32_t>(1, n_slots);
    const auto whole = [&](uint32_t n) {
        n = (n + step - 1) / step * step;
        return info.n_ctx_train > 0 && n > info.n_ctx_train ? std::max<uint32_t>(1, info.n_ctx_train / step) * step : n;
    };
    // 200K on the 8 GB class, 250K on 10 and 12 GB (classes as in --preset auto), only where experts leave the card, never the context.
    // A dense model would have to move layers to the CPU for it.
    if (gpu_total_mib > 0 && gpu_total_mib < 15616 && info.n_expert > 0 && info.has_expert_tensors && info.kv_values > 0) {
        const uint32_t n = whole(gpu_total_mib < 9472 ? 204800 : 250112);
        // 4/4: 4 bits and about half a bit of scales a value. 2 GiB: the margin and the smallest useful expert cache
        const uint64_t kv = info.kv_values * n * (kv_4bit ? 9 : 32) / 16;
        if (info.card_bytes + kv + (uint64_t(2) << 30) <= (uint64_t(gpu_total_mib) << 20)) {
            return n;
        }
    }
    return whole(32768);
}

// the shapes common_fit_ctx_floor needs
static void common_gguf_floor_shape(const gguf_context * ctx, const std::string & arch, common_gguf_info & info) {
    // layers with a sliding window keep a fixed number of tokens
    const int64_t   pat_id = gguf_find_key(ctx, (arch + ".attention.sliding_window_pattern").c_str());
    const int8_t  * window = nullptr;
    size_t          n_pat  = 0;
    if (info.n_swa > 0 && pat_id >= 0 && gguf_get_kv_type(ctx, pat_id) == GGUF_TYPE_ARRAY && gguf_get_arr_type(ctx, pat_id) == GGUF_TYPE_BOOL) {
        window = static_cast<const int8_t *>(gguf_get_arr_data(ctx, pat_id));
        n_pat  = gguf_get_arr_n(ctx, pat_id);
    }
    std::map<int, uint64_t> fused; // attn_qkv by layer
    std::set<int>           recurrent;
    for (int64_t i = 0; i < gguf_get_n_tensors(ctx); ++i) {
        const std::string name = gguf_get_tensor_name(ctx, i);
        if (name.find("_exps.") != std::string::npos || name.find("_exps_") != std::string::npos) { // also hot, cold and bucket tensors
            info.has_expert_tensors = true;
            continue;
        }
        if (name.rfind("token_embd", 0) == 0 || name.rfind("per_layer_token_embd", 0) == 0) {
            continue;
        }
        info.card_bytes += gguf_get_tensor_size(ctx, i);
        int layer = -1;
        char part[32] = {};
        if (sscanf(name.c_str(), "blk.%d.%31s", &layer, part) != 2 || layer < 0 || ((size_t) layer < n_pat && window[layer])) {
            continue;
        }
        // the width of the K and V projections is what a token takes in the cache. A recurrent layer keeps none: its projections are
        // not attention ones, even where one of them is named attn_qkv
        if (strncmp(part, "ssm_", 4) == 0) {
            recurrent.insert(layer);
        }
        const uint64_t width = gguf_get_tensor_ne(ctx, i)[1];
        if (strcmp(part, "attn_k.weight") == 0 || strcmp(part, "attn_v.weight") == 0) {
            info.kv_values += width;
        } else if (strcmp(part, "attn_qkv.weight") == 0) {
            fused[layer] += width * 2 / 3; // at most
        }
    }
    for (const auto & f : fused) {
        info.kv_values += recurrent.count(f.first) ? 0 : f.second;
    }
}

common_gguf_info common_get_gguf_info(const std::string & fname) {
    common_gguf_info info;

    gguf_context_ptr gguf_ctx(llama_model_load_metadata(fname.c_str()));
    if (!gguf_ctx) {
        return info; // missing or unreadable file
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return info; // no architecture in the metadata
    }
    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch.empty()) {
        return info;
    }
    info.arch = arch;
    info.family = common_arch_family_of_header(gguf_ctx.get(), arch);
    info.has_ssm_state = gguf_find_key(gguf_ctx.get(), (arch + ".ssm.state_size").c_str()) >= 0;
    info.has_latent    = gguf_find_key(gguf_ctx.get(), (arch + ".moe_latent_size").c_str()) >= 0 ||
                         gguf_find_key(gguf_ctx.get(), (arch + ".expert_latent_length").c_str()) >= 0;

    const int64_t type_id = gguf_find_key(gguf_ctx.get(), (arch + ".decision.type").c_str());
    if (type_id < 0) {
        info.decision_type = COMMON_DECISION_TYPE_NONE;
    } else if (gguf_get_kv_type(gguf_ctx.get(), type_id) == GGUF_TYPE_STRING) {
        info.decision_type = common_decision_type_from_string(gguf_get_val_str(gguf_ctx.get(), type_id));
    }

    // same key and type as the model loader
    auto get_u32 = [&](const char * suffix, uint32_t def) -> uint32_t {
        const int64_t idx = gguf_find_key(gguf_ctx.get(), (arch + "." + suffix).c_str());
        if (idx < 0) {
            return def;
        }
        switch (gguf_get_kv_type(gguf_ctx.get(), idx)) {
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(gguf_ctx.get(), idx);
            case GGUF_TYPE_INT32:  return (uint32_t) std::max<int32_t>(0, gguf_get_val_i32(gguf_ctx.get(), idx));
            default: return def;
        }
    };
    info.n_ctx_train   = get_u32("context_length", 0);
    info.head_k        = get_u32("attention.key_length", 0);
    info.n_layer       = get_u32("block_count", 0);
    info.n_layer_nextn = get_u32("nextn_predict_layers", 0);
    info.n_embd        = get_u32("embedding_length", 0);
    info.n_expert      = get_u32("expert_count", 0);
    info.n_swa         = get_u32("attention.sliding_window", 0);
    info.head_v        = get_u32("attention.value_length", info.head_k);
    info.n_head_kv     = get_u32("attention.head_count_kv", 0);
    if (info.n_head_kv == 0) {
        const int64_t hk_id = gguf_find_key(gguf_ctx.get(), (arch + ".attention.head_count_kv").c_str());
        if (hk_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), hk_id) == GGUF_TYPE_ARRAY && gguf_get_arr_n(gguf_ctx.get(), hk_id) > 0) {
            const gguf_type at = gguf_get_arr_type(gguf_ctx.get(), hk_id);
            const void * data = gguf_get_arr_data(gguf_ctx.get(), hk_id);
            if (data != nullptr) {
                if (at == GGUF_TYPE_UINT32) {
                    info.n_head_kv = static_cast<const uint32_t *>(data)[0];
                } else if (at == GGUF_TYPE_INT32) {
                    info.n_head_kv = (uint32_t) std::max<int32_t>(0, static_cast<const int32_t *>(data)[0]);
                }
            }
        }
    }
    // the shape llama_kv_cache_iswa takes for SJ-KVaRN on the full-attention layers only (LLAMA_SJKV_GLIM_GLOBAL_ONLY)
    if (info.n_swa > 0 && info.family != "dflash" && get_u32("attention.relative_length", 0) == 0 &&
            get_u32("attention.relative_extent", 0) == 0) {
        auto per_layer = [&](const char * suffix, uint32_t il, uint32_t def) -> uint32_t {
            const int64_t idx = gguf_find_key(gguf_ctx.get(), (arch + "." + suffix).c_str());
            if (idx < 0 || gguf_get_kv_type(gguf_ctx.get(), idx) != GGUF_TYPE_ARRAY) {
                return get_u32(suffix, def);
            }
            const gguf_type at = gguf_get_arr_type(gguf_ctx.get(), idx);
            if (il >= gguf_get_arr_n(gguf_ctx.get(), idx) || (at != GGUF_TYPE_UINT32 && at != GGUF_TYPE_INT32)) {
                return 0;
            }
            return static_cast<const uint32_t *>(gguf_get_arr_data(gguf_ctx.get(), idx))[il];
        };
        // which layers see the whole context: a true/false array, or every N-th layer for a number
        const int64_t pid = gguf_find_key(gguf_ctx.get(), (arch + ".attention.sliding_window_pattern").c_str());
        const bool     bools  = pid >= 0 && gguf_get_kv_type(gguf_ctx.get(), pid) == GGUF_TYPE_ARRAY &&
                                gguf_get_arr_type(gguf_ctx.get(), pid) == GGUF_TYPE_BOOL;
        const uint32_t period = bools ? 0 : get_u32("attention.sliding_window_pattern", 0);
        bool any = false, fits = true;
        for (uint32_t il = 0; il < info.n_layer && fits; ++il) {
            const bool full = bools ? il < gguf_get_arr_n(gguf_ctx.get(), pid) &&
                                      !static_cast<const int8_t *>(gguf_get_arr_data(gguf_ctx.get(), pid))[il]
                                    : period > 0 && (il + 1) % period == 0;
            if (!full) {
                continue;
            }
            const uint32_t n_head = per_layer("attention.head_count", il, 0);
            const uint32_t n_kv   = per_layer("attention.head_count_kv", il, n_head);
            const uint32_t def    = n_head > 0 ? info.n_embd/n_head : 0;
            fits = n_kv > 0 && n_kv % 2 == 0 && n_head == 16*n_kv &&
                   per_layer("attention.key_length", il, def) == 128 && per_layer("attention.value_length", il, def) == 128;
            any = true;
        }
        info.sj_global_pair16 = any && fits;
    }
    info.indexer_top_k = get_u32("attention.indexer.top_k", get_u32("attention.indexer_top_k", 0));
    info.indexer_n_head = get_u32("attention.indexer.head_count", 0);
    info.hc_streams    = get_u32("hyper_connection.count", 0);
    {
        const int64_t tok_id = gguf_find_key(gguf_ctx.get(), "tokenizer.ggml.tokens");
        if (tok_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), tok_id) == GGUF_TYPE_ARRAY) {
            info.n_vocab = (uint32_t) gguf_get_arr_n(gguf_ctx.get(), tok_id);
        }
    }

    const int64_t cr_id = gguf_find_key(gguf_ctx.get(), (arch + ".attention.compress_ratios").c_str());
    if (cr_id >= 0) {
        info.has_compress_ratios = true;
        const gguf_type cr_type = gguf_get_kv_type(gguf_ctx.get(), cr_id);
        if (cr_type == GGUF_TYPE_UINT32) {
            info.has_qsa_clock_pool = gguf_get_val_u32(gguf_ctx.get(), cr_id) == 4u;
        } else if (cr_type == GGUF_TYPE_INT32) {
            info.has_qsa_clock_pool = gguf_get_val_i32(gguf_ctx.get(), cr_id) == 4;
        } else if (cr_type == GGUF_TYPE_ARRAY) {
            const gguf_type arr_type = gguf_get_arr_type(gguf_ctx.get(), cr_id);
            const size_t n = gguf_get_arr_n(gguf_ctx.get(), cr_id);
            const void * data = gguf_get_arr_data(gguf_ctx.get(), cr_id);
            if (data != nullptr) {
                bool any_four = false;
                bool any_other_nonzero = false;
                if (arr_type == GGUF_TYPE_UINT32) {
                    const auto * vals = static_cast<const uint32_t *>(data);
                    for (size_t i = 0; i < n; ++i) {
                        if (vals[i] == 4u) {
                            any_four = true;
                        } else if (vals[i] != 0u) {
                            any_other_nonzero = true;
                        }
                    }
                } else if (arr_type == GGUF_TYPE_INT32) {
                    const auto * vals = static_cast<const int32_t *>(data);
                    for (size_t i = 0; i < n; ++i) {
                        if (vals[i] == 4) {
                            any_four = true;
                        } else if (vals[i] != 0) {
                            any_other_nonzero = true;
                        }
                    }
                }
                info.has_qsa_clock_pool = any_four && !any_other_nonzero;
            }
        }
    }

    // same key as llama_model_chat_template(model, nullptr)
    info.has_chat_tmpl = gguf_find_key(gguf_ctx.get(), "tokenizer.chat_template") >= 0;

    info.is_enc_dec = gguf_find_key(gguf_ctx.get(), (arch + ".decoder_start_token_id").c_str()) >= 0;
    common_gguf_floor_shape(gguf_ctx.get(), arch, info);

    return info;
}

// fork: the full fit (n-cpu-moe auto, MoE-cache aware placement, VRAM floors, rollback on failure), shared by
// common_init_result and common_measure_memory; *verify_compact_fit_safe reports whether AI+ compact verify may stay on

// fork (DFIT): LLAMA_MOE_CACHE_AUTO_RESERVE_MIB is written by common (1400 default, then the fit's drafter
// measurement); a value the user set (anything common did not write) is kept
static std::string g_moe_cache_auto_reserve_mib;
static bool        g_slot_reserve_applied = false;

static bool common_moe_cache_auto_reserve_is_default() {
    const char * v = getenv("LLAMA_MOE_CACHE_AUTO_RESERVE_MIB");
    return v == nullptr || g_moe_cache_auto_reserve_mib == v;
}

static void common_moe_cache_auto_reserve_set(const std::string & mib) {
    g_moe_cache_auto_reserve_mib = mib;
    common_set_env("LLAMA_MOE_CACHE_AUTO_RESERVE_MIB", mib);
}

static void common_moe_cache_auto_reserve_dev_set(const std::string & dev_spec) {
    common_set_env("LLAMA_MOE_CACHE_AUTO_RESERVE_DEV_MIB", dev_spec);
}

static const char * const g_fit_env_names[] = {
    "LLAMA_MOE_ARENA",
    "LLAMA_MOEPLACE",
    "LLAMA_ELASTIC_KV_MU_PCT",
    "LLAMA_ELASTIC_KV_KEEP_MIB",
    "LLAMA_MOE_CACHE_AUTO_RESERVE_MIB",
    "LLAMA_MOE_CACHE_AUTO_RESERVE_DEV_MIB",
    "LLAMA_MOE_CACHE_AUTO_MMPROJ_MIB",
    "LLAMA_LSA_RESIDENT_MARGIN_MIB",
    "LLAMA_LSA_RESIDENT_MARGIN_FROM",
    "GGML_CUDA_MOE_CACHE_RESERVE_MB",
    "GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB",
    "GGML_CUDA_AI23_VERIFY_COMPACT",
    "LLAMA_RS_KEEP_BASE",
    "GGML_CUDA_WSTABLE",
    "GGML_MOE_CPU_SPLIT",
};

static std::recursive_mutex & common_fit_env_mutex();

void common_fit_env_snapshot::save() {
    std::lock_guard<std::recursive_mutex> fit_env_lock(common_fit_env_mutex());
    entries.clear();
    for (const char * name : g_fit_env_names) {
        const char * val = std::getenv(name);
        entries.push_back({ name, val != nullptr, val != nullptr ? std::string(val) : std::string() });
    }
    moe_cache_auto_reserve_g = g_moe_cache_auto_reserve_mib;
    slot_reserve_applied     = g_slot_reserve_applied;
    drafter_env              = common_arch_base_drafter_save();
}

void common_fit_env_snapshot::restore() const {
    std::lock_guard<std::recursive_mutex> fit_env_lock(common_fit_env_mutex());
    for (const auto & e : entries) {
        common_set_env(e.name, e.was_set ? e.value : std::string());
    }
    g_moe_cache_auto_reserve_mib = moe_cache_auto_reserve_g;
    g_slot_reserve_applied       = slot_reserve_applied;
    common_arch_base_drafter_restore(drafter_env);
}

static size_t common_fit_active_gpu_count(const common_params & params);

static size_t common_fit_tbo_count(const std::vector<llama_model_tensor_buft_override> & v) {
    size_t n = 0;
    for (const auto & t : v) {
        if (t.pattern == nullptr) {
            break;
        }
        n++;
    }
    return n;
}

// The PCI addresses of these cards; empty if one of them is not known
static std::vector<std::string> common_fit_card_addresses(const std::vector<ggml_backend_dev_t> & cards) {
    std::vector<std::string> res;
    for (ggml_backend_dev_t dev : cards) {
        ggml_backend_dev_props props = {};
        ggml_backend_dev_get_props(dev, &props);
        if (props.device_id == nullptr) {
            return {};
        }
        res.emplace_back(props.device_id);
    }
    return res;
}

static std::vector<ggml_backend_dev_t> common_fit_all_cards() {
    std::vector<ggml_backend_dev_t> cards;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            cards.push_back(ggml_backend_dev_get(i));
        }
    }
    return cards;
}

// The cards the model and its drafter go on
static std::vector<ggml_backend_dev_t> common_fit_cards(const common_params & params) {
    std::vector<ggml_backend_dev_t> cards;
    for (ggml_backend_dev_t dev : params.devices) {
        if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            cards.push_back(dev);
        }
    }
    if (params.devices.empty()) {
        cards = common_fit_all_cards();
    }
    if (params.split_mode == LLAMA_SPLIT_MODE_NONE && params.main_gpu >= 0 && (size_t) params.main_gpu < cards.size()) {
        cards = { cards[params.main_gpu] };
    }
    for (ggml_backend_dev_t dev : params.speculative.draft.devices) {
        if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU && std::find(cards.begin(), cards.end(), dev) == cards.end()) {
            cards.push_back(dev);
        }
    }
    return cards;
}

// LLAMA_FIT_SCREEN_LINE=1 (default 0): with a screen on the card 1,024 MiB less what others (the screen) use when the server starts stay free,
// 500 MiB at least, instead of 800 MiB. Needs LLAMA_FIT_DISPLAY_CARD. A --fit-target of the user wins.
// The largest value of these cards; each card is read once, a later reading holds the model, too
static size_t common_fit_screen_line(const std::vector<ggml_backend_dev_t> & cards) {
    static std::mutex mu;
    static std::map<ggml_backend_dev_t, size_t> at_start;
    std::lock_guard<std::mutex> lock(mu);
    size_t line = 0;
    for (ggml_backend_dev_t dev : cards) {
        if (at_start.count(dev) == 0) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            at_start[dev] = common_fit_vram_margin_screen(total, free);
            COM_INF("%s: %zu of %zu MiB in use at the start with the server's own part, %zu MiB stay free with a screen\n",
                ggml_backend_dev_name(dev), (total - std::min(total, free)) >> 20, total >> 20, at_start[dev] >> 20);
        }
        line = std::max(line, at_start[dev]);
    }
    return line;
}

// What stays free on a card at least: more with a screen on it. LLAMA_FIT_DISPLAY_CARD=1 (default 0): a screen on another card (often
// the one of the board) does not count, otherwise every output of the machine does. The KV tier reads its answer once for the whole
// process, so it gets the one for all cards of the machine then: several models in one process can be on different cards.
static size_t common_fit_detect_floor(const common_params & params) {
    const bool session = !common_get_env("DISPLAY").empty() || !common_get_env("WAYLAND_DISPLAY").empty();
#if defined(__linux__)
    const std::string drm_root = "/sys/class/drm";
#else
    const std::string drm_root;
#endif
    if (!common_fit_display_card_on(std::getenv("LLAMA_FIT_DISPLAY_CARD"))) {
        return common_fit_vram_floor_detect(drm_root, session);
    }
    const bool   by_line = common_fit_screen_line_on(); // asked before LLAMA_KV_TIER_HEADLESS is set below
    const auto   devs  = common_fit_cards(params);
    const auto   cards = common_fit_card_addresses(devs);
    size_t       floor = common_fit_vram_floor_detect(drm_root, session, cards, common_gpu_display_active);
    static std::once_flag tier_once;
    std::call_once(tier_once, [&] {
        const auto all = common_fit_card_addresses(common_fit_all_cards());
        if (!all.empty() && std::getenv("LLAMA_KV_TIER_HEADLESS") == nullptr) { // the user's wins
            const bool screen = common_fit_vram_floor_detect(drm_root, session, all, common_gpu_display_active) == common_fit_vram_floor(true);
            // with the screen line the tier keeps its 500 MiB, and what a card needs beyond them comes from llama_kv_tier_set_keep_free()
            common_set_env("LLAMA_KV_TIER_HEADLESS", screen && !by_line ? "0" : "1");
        }
    });
    if (!cards.empty()) {
        const bool screen = floor == common_fit_vram_floor(true);
        if (by_line) {
            const size_t line = common_fit_screen_line(devs); // read in any case: for a second model the first one is in use, too
            if (!common_params_should_fit_device_memory(params) || !params.fit_params_target_explicit) { // else the fit sets the user's values
                floor = screen ? line : floor;
                for (ggml_backend_dev_t dev : devs) {
                    llama_kv_tier_set_keep_free(dev, screen ? line : 0);
                }
            }
        }
        static std::mutex  logged_mu;
        static std::string logged;
        std::lock_guard<std::mutex> lock(logged_mu);
        const std::string text = string_format("%s: %s", string_join(cards, ", ").c_str(), screen ?
            "a screen, or no way to tell: more memory stays free" : "no screen on it");
        if (text != logged) {
            logged = text;
            COM_INF("card %s\n", text.c_str());
        }
    }
    return floor;
}

// LLAMA_FIT_COUNT_GROWTH: a tiered cache fills the card down to its reserve, 500 MiB on a card below 16 GiB without a screen, and a start that
// was filled to the end had exactly those left. Drivers and kernels differ by some MiB, so 32 more. 0 = not such a start.
static size_t common_fit_count_keep(const common_params & params, size_t vram_floor) {
    return std::atoi(common_get_env("LLAMA_FIT_COUNT_COVERED_MIB").c_str()) > 0 && !params.fit_params_target_explicit &&
        vram_floor <= common_fit_vram_floor(false) && common_min_gpu_total(params) < (size_t(16) << 30) ? size_t(500 + 32) << 20 : 0;
}

static std::vector<size_t> common_fit_detect_targets(const common_params & params, uint32_t n_seq_max, size_t * out_vram_floor = nullptr) {
    const size_t vram_floor = common_fit_detect_floor(params);
    if (out_vram_floor != nullptr) {
        *out_vram_floor = vram_floor;
    }
    auto targets = common_fit_vram_targets(params, vram_floor, n_seq_max);
    for (size_t & target : targets) {
        target = std::max(target, common_fit_count_keep(params, vram_floor));
    }
    if (params.speculative.uses_selfdraft()) {
        // the suffix adapter is loaded after the model, beside the layers it belongs to
        std::error_code ec;
        const auto size = std::filesystem::file_size(std::filesystem::u8path(params.speculative.selfdraft.adapter), ec);
        const size_t n_gpu = std::max<size_t>(1, common_fit_active_gpu_count(params));
        for (size_t & target : targets) {
            target += ec ? 0 : (size_t) (size + n_gpu - 1)/n_gpu;
        }
    }
    // LLAMA_FIT_USERS_MARGIN=1 (off until tested): several users on cards up to 16 GB plan with 700 MiB free in place of 1,024, so that
    // about 500 stay free under load; with a display the difference to the headless floor comes on top
    const char * um = std::getenv("LLAMA_FIT_USERS_MARGIN");
    if (um && std::strcmp(um, "1") == 0 && n_seq_max > 1 && params.fit_params && !params.fit_params_target_explicit &&
            !params.card_preset_fit_target) {
        const size_t total = common_min_gpu_total(params);
        const size_t half  = common_fit_vram_margin_auto(0); // 500 MiB
        const size_t plan  = (size_t(700) << 20) + (common_fit_vram_margin_auto(vram_floor) - half);
        if (total > 0 && total <= (size_t(16) << 30) && plan < (size_t(1024) << 20)) {
            for (size_t i = 0; i < targets.size(); i++) {
                if (targets[i] == (size_t(1024) << 20)) { // a reserve added on top stays
                    targets[i] = plan;
                }
            }
        }
    }
    // LLAMA_FIT_USERS_ROOM_MIB (128, 0 = off): several users without -c on a card above 16 GB. The graphs kept for their check passes grow
    // by about 400 MiB under load, more than with one user; the context gives way, so that 500 MiB stay free with every chat full.
    const std::string room_env = common_get_env("LLAMA_FIT_USERS_ROOM_MIB");
    const int room = room_env.empty() ? (ggml_defaults_legacy() ? 0 : 128) : std::atoi(room_env.c_str());
    if (room > 0 && n_seq_max > 1 && params.n_ctx == 0 && params.fit_params && !params.fit_params_target_explicit &&
            common_min_gpu_total(params) > (size_t(16) << 30)) {
        for (size_t & target : targets) {
            if (target == (size_t(1024) << 20)) { // a larger reserve already covers it
                target += size_t(room) << 20;
            }
        }
    }
    return targets;
}

bool common_gguf_qsa_clock_capable(const common_gguf_info & info) {
    const bool head_ok = info.head_k == 256 && (info.head_v == 0 || info.head_v == 256);
    if (!head_ok) {
        return false;
    }
    if (info.has_compress_ratios) {
        return info.has_qsa_clock_pool;
    }
    return info.family == "qwen4exp" || info.arch == "deepseek4" || info.arch == "deepseek41";
}

uint32_t common_qsa_clock_min_cells(uint32_t sink, uint32_t tail, uint32_t tail_max, uint32_t indexer_top_k) {
    constexpr uint64_t group       = 128ULL;
    constexpr uint64_t group_pages = group / 4ULL; // 32 four-cell CLOCK pages per 128-cell group
    const uint64_t exact      = uint64_t(sink) + std::max(tail, tail_max);
    const uint64_t top_k      = indexer_top_k > 0 ? uint64_t(indexer_top_k) : 2048ULL;
    const uint64_t min_pages  = 8ULL * ((top_k + 3ULL) / 4ULL + 1ULL);
    const uint64_t min_groups = std::max<uint64_t>(1ULL, (min_pages + group_pages - 1ULL) / group_pages);
    const uint64_t min_cells  = exact + min_groups * group;
    const uint64_t padded     = ((min_cells + 4095ULL) / 4096ULL) * 4096ULL;
    return (uint32_t) std::min<uint64_t>(UINT32_MAX, padded);
}

bool common_kvgpu_auto_size_enabled() {
    const char * e = std::getenv("LLAMA_KVGPU_AUTO_SIZE");
    if (e == nullptr || e[0] == '\0') {
        return true;
    }
    std::string v(e);
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return !(v == "0" || v == "off" || v == "false" || v == "no");
}

size_t common_kvgpu_auto_size_margin_bytes(size_t fit_target_bytes, uint32_t n_seq_max, uint32_t n_ctx) {
    // Honor GPU total - 1,024 MiB (+/- 100 MiB) without double-counting per-slot cushions:
    // - single-user (-np 1): keep 896 MiB floor when headless fit_target_bytes is smaller (300/500 MiB)
    // - multi-user (-np > 1): keep 1,024 MiB floor matching common_fit_vram_targets, plus the extra
    //   shared-kpool QSA indexer compute growth beyond single-seq fit (ub_fit=512 score [n_pool, 512] F32
    //   + gathered keys [128, n_pool] F32 = 2,560 B per extra pool across the other n_seq_max - 1 slots).
    if (const char * e = std::getenv("LLAMA_KVGPU_AUTO_MARGIN_MIB"); e != nullptr && e[0] != '\0') {
        const size_t margin_mib = (size_t) std::max<long>(0, std::strtol(e, nullptr, 10));
        return std::max<size_t>(fit_target_bytes, margin_mib << 20);
    }
    const size_t base_mib = n_seq_max > 1 ? 1024 : 896;
    size_t extra_bytes = 0;
    if (n_seq_max > 1 && n_ctx > 0) {
        const uint64_t extra_pools = (uint64_t(n_ctx) * uint64_t(n_seq_max - 1)) / (4ULL * uint64_t(n_seq_max));
        extra_bytes = (size_t) (extra_pools * 2560ULL);
    }
    const size_t base_bytes = std::max<size_t>(fit_target_bytes, base_mib << 20);
    return extra_bytes <= SIZE_MAX - base_bytes ? base_bytes + extra_bytes : SIZE_MAX;
}

int common_default_draft_window_cap(int n_parallel, bool small_card) {
    const int np = std::max(1, n_parallel);
    if (small_card) {
        // Small cards (< 16 GiB: 8 / 10 / 12 GB, 360-448 GB/s): 16K + 128 sinks for 1 user keeps ~96% of 64K
        // MTP acceptance while outperforming 64K and 4K on deep decode speed and saving ~240 MiB VRAM.
        // Multi-user keeps <= 32K total split evenly (12288 / 10240 / 8192 / 4096), floor 4096.
        const int total_budget = np == 1 ? 16384 : (np == 2 ? 24576 : 32768);
        const int aligned = ((total_budget / np) / 1024) * 1024;
        return std::max(4096, aligned);
    }
    // 24 GB+ cards: 1u..3u keep 250K / 300K / 350K total (249856 / 149504 / 116736 per user)
    // so 100K prompts stay unclipped for MTP acceptance; 4+u cap at 192K/np (49152 at 4u, 24576 at 8u, floor 4096)
    // based on 3-seed depth sweeps (401.2 vs 371.2 tok/s at 4u 100K without starvation).
    // Kill switch: LLAMA_DRAFT_WINDOW_CAP=off keeps full slot context (or =N sets an explicit cap).
    if (np <= 3) {
        const int total_budget = np == 1 ? 250000 : (np == 2 ? 300000 : 350000);
        const int aligned = ((total_budget / np + 512) / 1024) * 1024;
        const int capped  = np == 1 ? std::min(aligned, 256000) : aligned;
        return std::max(4096, capped);
    }
    const int aligned = ((196608 / np) / 1024) * 1024;
    return std::max(4096, aligned);
}

bool common_is_small_card_preset_or_gpu(const common_params & params) {
    if (!params.card_preset.empty()) {
        return string_starts_with(params.card_preset, "8") ||
               string_starts_with(params.card_preset, "10") ||
               string_starts_with(params.card_preset, "12");
    }
    if (params.no_kv_offload || params.n_gpu_layers == 0) {
        return false;
    }
    // Check smallest active GPU total VRAM (< 16 GiB = small-card class 8 / 10 / 12 GB).
    std::vector<ggml_backend_dev_t> devs;
    if (!params.devices.empty()) {
        for (ggml_backend_dev_t d : params.devices) {
            if (d != nullptr && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                devs.push_back(d);
            }
        }
    } else {
        ggml_backend_load_all();
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
            ggml_backend_dev_props p = {};
            ggml_backend_dev_get_props(d, &p);
            const bool dup = p.device_id != nullptr && std::any_of(devs.begin(), devs.end(), [&](ggml_backend_dev_t e) {
                ggml_backend_dev_props ep = {};
                ggml_backend_dev_get_props(e, &ep);
                return ep.device_id != nullptr && std::strcmp(p.device_id, ep.device_id) == 0;
            });
            if (!dup) { devs.push_back(d); }
        }
    }
    if (devs.empty()) {
        return false;
    }
    size_t min_total = SIZE_MAX;
    if (params.split_mode == LLAMA_SPLIT_MODE_NONE && params.main_gpu >= 0 && (size_t) params.main_gpu < devs.size()) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(devs[params.main_gpu], &free_b, &total_b);
        if (total_b > 0) { min_total = total_b; }
    } else {
        for (ggml_backend_dev_t d : devs) {
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(d, &free_b, &total_b);
            if (total_b > 0 && total_b < min_total) { min_total = total_b; }
        }
    }
    return min_total != SIZE_MAX && min_total < (size_t(16) << 30);
}

bool common_ub_auto_vram_qualifies(
        size_t min_gpu_mib,
        size_t sum_gpu_mib,
        int    n_gpus,
        enum llama_split_mode split_mode,
        bool   is_dense) {
    if (n_gpus <= 0 || min_gpu_mib == 0) {
        return false;
    }
    if (min_gpu_mib >= 23552) {
        return true;
    }
    if (n_gpus > 1 && split_mode == LLAMA_SPLIT_MODE_LAYER && is_dense) {
        return sum_gpu_mib >= 23552 || (min_gpu_mib >= 11264 && sum_gpu_mib >= 22528);
    }
    return false;
}

// collect active GPUs respecting params.devices and LLAMA_SPLIT_MODE_NONE;
// sets *has_rpc_out = true when any active device comes from the RPC backend.
std::vector<ggml_backend_dev_t> common_active_gpu_devs(const common_params & params, bool * has_rpc_out) {
    std::vector<ggml_backend_dev_t> gpus;
    bool has_rpc = false;
    auto push = [&](ggml_backend_dev_t dev) {
        if (!dev) {
            return;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg && std::strcmp(ggml_backend_reg_name(reg), "RPC") == 0) {
            has_rpc = true;
        }
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            return;
        }
        ggml_backend_dev_props props = {};
        ggml_backend_dev_get_props(dev, &props);
        const bool dup = std::any_of(gpus.begin(), gpus.end(), [&](ggml_backend_dev_t ex) {
            if (ex == dev) { return true; }
            ggml_backend_dev_props ep = {};
            ggml_backend_dev_get_props(ex, &ep);
            return props.device_id != nullptr && ep.device_id != nullptr &&
                   std::strcmp(props.device_id, ep.device_id) == 0;
        });
        if (!dup) {
            gpus.push_back(dev);
        }
    };
    if (!params.devices.empty()) {
        for (auto * dev : params.devices) {
            if (dev == nullptr) { break; }
            push(dev);
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            push(ggml_backend_dev_get(i));
        }
    }
    if (params.split_mode == LLAMA_SPLIT_MODE_NONE && params.main_gpu >= 0 &&
            (size_t) params.main_gpu < gpus.size()) {
        gpus = { gpus[(size_t) params.main_gpu] };
    }
    if (has_rpc_out != nullptr) { *has_rpc_out = has_rpc; }
    return gpus;
}

// min and sum VRAM (bytes) across the active GPUs; 0 = no GPU
static void common_gpu_vram_totals(const common_params & params, size_t * min_total_out, size_t * sum_total_out, int * n_gpus_out) {
    const auto gpus = common_active_gpu_devs(params);
    size_t min_total = 0;
    size_t sum_total = 0;
    for (ggml_backend_dev_t dev : gpus) {
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        min_total = min_total ? std::min(min_total, total) : total;
        sum_total = sum_total > SIZE_MAX - total ? SIZE_MAX : (sum_total + total);
    }
    if (min_total_out != nullptr) { *min_total_out = min_total; }
    if (sum_total_out != nullptr) { *sum_total_out = sum_total; }
    if (n_gpus_out    != nullptr) { *n_gpus_out    = (int) gpus.size(); }
}

common_layer_split_plan common_balance_dense_layer_split(
        const std::vector<uint64_t> & layer_bytes,
        uint64_t                      output_bytes,
        const std::vector<uint64_t> & gpu_free_bytes,
        const std::vector<uint64_t> * gpu_target_bytes,
        const std::vector<float>    * baseline_split) {
    common_layer_split_plan plan;
    const size_t n_layer = layer_bytes.size();
    const size_t nd      = gpu_free_bytes.size();
    if (n_layer == 0 || nd < 2) {
        return plan;
    }

    // Per-card effective budget above its reserved target (e.g. --fit-target margin + vision projector room).
    // Uses signed int64_t so negative budgets are handled cleanly rather than clamped to zero.
    std::vector<int64_t> gpu_budget(nd, 0);
    for (size_t g = 0; g < nd; ++g) {
        const uint64_t tgt = (gpu_target_bytes != nullptr && g < gpu_target_bytes->size()) ? (*gpu_target_bytes)[g] : 0;
        gpu_budget[g] = (int64_t) gpu_free_bytes[g] - (int64_t) tgt;
    }

    // Prefix sums of per-layer bytes for O(1) range sums.
    std::vector<uint64_t> pref(n_layer + 1, 0);
    for (size_t i = 0; i < n_layer; ++i) {
        pref[i + 1] = pref[i] + layer_bytes[i];
    }

    // Evaluate baseline split: use the fit's split when provided, else llama-model.cpp's free-proportional split.
    const size_t total_slots = n_layer + 1;
    std::vector<double> def_splits(nd, 0.0);
    double weight_sum = 0.0;
    bool use_baseline = false;
    if (baseline_split != nullptr && baseline_split->size() >= nd) {
        double bs_sum = 0.0;
        for (size_t g = 0; g < nd; ++g) {
            if ((*baseline_split)[g] > 0.0f) { bs_sum += (double) (*baseline_split)[g]; }
        }
        if (bs_sum > 0.0) {
            use_baseline = true;
            double acc = 0.0;
            for (size_t g = 0; g < nd; ++g) {
                acc += std::max(0.0, (double) (*baseline_split)[g]);
                def_splits[g] = acc / bs_sum;
            }
        }
    }
    if (!use_baseline) {
        for (size_t g = 0; g < nd; ++g) {
            weight_sum += (double) gpu_free_bytes[g];
            def_splits[g] = weight_sum;
        }
        if (weight_sum <= 0.0) {
            for (size_t g = 0; g < nd; ++g) {
                def_splits[g] = double(g + 1) / double(nd);
            }
        } else {
            for (size_t g = 0; g < nd; ++g) {
                def_splits[g] /= weight_sum;
            }
        }
    }
    std::vector<uint64_t> def_used(nd, 0);
    for (size_t il = 0; il < n_layer; ++il) {
        const float frac = float(il) / float(total_slots);
        size_t g = (size_t) std::min<ptrdiff_t>(
                std::upper_bound(def_splits.begin(), def_splits.end(), (double) frac) - def_splits.begin(),
                (ptrdiff_t) (nd - 1));
        def_used[g] += layer_bytes[il];
    }
    def_used[nd - 1] += output_bytes;

    int64_t def_min_free = INT64_MAX;
    for (size_t g = 0; g < nd; ++g) {
        const int64_t rem = gpu_budget[g] - (int64_t) def_used[g];
        def_min_free = std::min(def_min_free, rem);
    }
    plan.default_min_free = def_min_free;

    // Exact DP partitioning 0..n_layer across GPUs 0..nd-1 (last GPU also holds output_bytes),
    // maximizing minimum remaining headroom above each GPU's target (tie-break: minimize max used imbalance).
    const int64_t NEG_INF = INT64_MIN / 4;
    std::vector<std::vector<int64_t>> dp(nd + 1, std::vector<int64_t>(n_layer + 1, NEG_INF));
    std::vector<std::vector<int64_t>> spread(nd + 1, std::vector<int64_t>(n_layer + 1, INT64_MAX));
    std::vector<std::vector<size_t>>  parent(nd + 1, std::vector<size_t>(n_layer + 1, 0));

    // Base case: GPU 0 takes layers [0, end)
    for (size_t end = 0; end <= n_layer; ++end) {
        const uint64_t used = pref[end] + (nd == 1 ? output_bytes : 0);
        dp[1][end]     = gpu_budget[0] - (int64_t) used;
        spread[1][end] = 0;
        parent[1][end] = 0;
    }

    for (size_t g = 2; g <= nd; ++g) {
        const bool is_last = (g == nd);
        for (size_t end = 0; end <= n_layer; ++end) {
            if (is_last && end != n_layer) {
                continue;
            }
            for (size_t prev = 0; prev <= end; ++prev) {
                if (dp[g - 1][prev] <= NEG_INF) {
                    continue;
                }
                const uint64_t used = (pref[end] - pref[prev]) + (is_last ? output_bytes : 0);
                const int64_t  rem  = gpu_budget[g - 1] - (int64_t) used;
                const int64_t  cand_min = std::min(dp[g - 1][prev], rem);
                // Estimate spread between this card's headroom and the running min
                const int64_t  cand_spread = std::max<int64_t>(spread[g - 1][prev], (int64_t) std::llabs(rem - dp[g - 1][prev]));
                if (cand_min > dp[g][end] || (cand_min == dp[g][end] && cand_spread < spread[g][end])) {
                    dp[g][end]     = cand_min;
                    spread[g][end] = cand_spread;
                    parent[g][end] = prev;
                }
            }
        }
    }

    std::vector<size_t> cuts(nd + 1, 0);
    cuts[nd] = n_layer;
    for (size_t g = nd; g >= 1; --g) {
        cuts[g - 1] = parent[g][cuts[g]];
    }

    plan.slots_per_gpu.assign(nd, 0);
    plan.est_bytes_per_gpu.assign(nd, 0);
    for (size_t g = 0; g < nd; ++g) {
        const size_t n_blk = cuts[g + 1] - cuts[g];
        plan.slots_per_gpu[g]     = (uint32_t) (n_blk + (g + 1 == nd ? 1u : 0u));
        plan.est_bytes_per_gpu[g] = (pref[cuts[g + 1]] - pref[cuts[g]]) + (g + 1 == nd ? output_bytes : 0);
    }
    plan.balanced_min_free = dp[nd][n_layer];
    constexpr int64_t k_min_gain = 128ll << 20;
    plan.improved = (plan.balanced_min_free > plan.default_min_free + k_min_gain) ||
                    (plan.default_min_free < 0 && plan.balanced_min_free > plan.default_min_free);
    return plan;
}

static bool common_balance_verify_dry_fit(
        const common_params & params_in,
        const llama_model_params & mparams_in,
        const llama_context_params & cparams_in,
        const std::vector<float> & cand_split,
        const std::vector<size_t> & fit_targets);

static bool common_maybe_balance_dense_layer_split(
        common_params & params,
        llama_model_params & mparams,
        const llama_context_params & cparams,
        bool verify_with_fit = false,
        const std::vector<size_t> * targets_in = nullptr) {
    if (ggml_defaults_legacy() || !llama_env_01("LLAMA_MGPU_BALANCE_SPLIT", false)) {
        return false;
    }
    if (mparams.split_mode != LLAMA_SPLIT_MODE_LAYER || !cparams.offload_kqv || params.model.path.empty()) {
        return false;
    }
    bool has_rpc = false;
    const auto gpus = common_active_gpu_devs(params, &has_rpc);
    if (has_rpc || gpus.size() < 2) {
        return false; // skip when RPC is present (device ordering differs) or < 2 GPUs
    }
    if (params.model.get_paths().size() > 1) {
        return false; // skip split GGUFs: shard 0 alone omits later-shard layer weights
    }
    const common_gguf_info info = common_get_gguf_info(params.model.path);
    if (info.n_layer == 0 || info.n_expert > 0) {
        return false; // dense models only
    }
    if (mparams.n_gpu_layers >= 0 && (uint32_t) mparams.n_gpu_layers <= info.n_layer) {
        return false; // partial GPU offload: leave placement alone
    }

    // Open GGUF metadata (no_alloc) to read exact per-layer weight sizes, output head size, and SWA pattern.
    struct gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    struct gguf_context * gguf = gguf_init_from_file(params.model.path.c_str(), gp);
    if (!gguf) {
        return false;
    }
    const int64_t split_cnt_id = gguf_find_key(gguf, "split.count");
    if (split_cnt_id >= 0 && gguf_get_kv_type(gguf, split_cnt_id) == GGUF_TYPE_UINT16 &&
            gguf_get_val_u16(gguf, split_cnt_id) > 1) {
        gguf_free(gguf);
        return false; // skip split GGUFs
    }
    const std::string arch = info.arch;
    auto get_u32 = [&](const std::string & suffix, uint32_t def) -> uint32_t {
        const int64_t id = gguf_find_key(gguf, (arch + "." + suffix).c_str());
        if (id < 0) { return def; }
        switch (gguf_get_kv_type(gguf, id)) {
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(gguf, id);
            case GGUF_TYPE_INT32:  return (uint32_t) std::max(0, gguf_get_val_i32(gguf, id));
            default:               return def;
        }
    };

    const uint32_t n_layer = info.n_layer;
    std::vector<uint64_t> layer_bytes(n_layer, 0);
    uint64_t output_bytes = 0;
    uint64_t token_embd_bytes = 0;
    bool     has_output_weight = false;
    const int64_t n_tensors = gguf_get_n_tensors(gguf);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gguf, i);
        const uint64_t sz = (uint64_t) gguf_get_tensor_size(gguf, i);
        int il = -1;
        if (std::sscanf(name, "blk.%d.", &il) == 1 && il >= 0 && (uint32_t) il < n_layer) {
            layer_bytes[(size_t) il] += sz;
        } else if (std::strcmp(name, "output.weight") == 0 ||
                   std::strncmp(name, "output_tier", 11) == 0) {
            has_output_weight = true;
            output_bytes += sz;
        } else if (std::strcmp(name, "output_norm.weight") == 0) {
            output_bytes += sz;
        } else if (std::strcmp(name, "token_embd.weight") == 0) {
            token_embd_bytes += sz;
        }
    }
    // Tied-embedding models (no output.weight) load a second copy of token_embd on the output GPU.
    if (!has_output_weight && token_embd_bytes > 0) {
        output_bytes += token_embd_bytes;
    }

    // Per-layer KV cache bytes (global vs SWA).
    const uint32_t n_head_def    = get_u32("attention.head_count", 0);
    const uint32_t n_head_kv_def = get_u32("attention.head_count_kv", n_head_def);
    const uint32_t n_embd        = get_u32("embedding_length", 0);
    const uint32_t head_k        = info.head_k > 0 ? info.head_k : (n_head_def > 0 ? n_embd / n_head_def : 0);
    const uint32_t head_v        = info.head_v > 0 ? info.head_v : head_k;
    const uint32_t n_swa         = info.n_swa;
    const uint32_t n_vocab       = get_u32("vocab_size", 0);

    std::vector<bool> is_swa(n_layer, false);
    if (n_swa > 0) {
        const int64_t pid = gguf_find_key(gguf, (arch + ".attention.sliding_window_pattern").c_str());
        if (pid >= 0 && gguf_get_kv_type(gguf, pid) == GGUF_TYPE_ARRAY) {
            const size_t n = std::min<size_t>(n_layer, gguf_get_arr_n(gguf, pid));
            const gguf_type at = gguf_get_arr_type(gguf, pid);
            const void * data  = gguf_get_arr_data(gguf, pid);
            if (data != nullptr && at == GGUF_TYPE_BOOL) {
                const auto * arr = static_cast<const int8_t *>(data);
                for (size_t i = 0; i < n; ++i) { is_swa[i] = arr[i] != 0; }
            }
        } else if (pid >= 0 && (gguf_get_kv_type(gguf, pid) == GGUF_TYPE_UINT32 || gguf_get_kv_type(gguf, pid) == GGUF_TYPE_INT32)) {
            const uint32_t pat = get_u32("attention.sliding_window_pattern", 0);
            if (pat > 0) {
                for (uint32_t i = 0; i < n_layer; ++i) { is_swa[i] = ((i + 1) % pat) != 0; }
            }
        } else if (arch == "gemma3") {
            // Gemma 3 sets its 5:1 sliding/global pattern in code (every 6th layer is global).
            for (uint32_t i = 0; i < n_layer; ++i) { is_swa[i] = ((i + 1) % 6u) != 0; }
        } else if (arch == "gemma3n") {
            // Gemma 3n sets its 4:1 sliding/global pattern in code (every 5th layer is global).
            for (uint32_t i = 0; i < n_layer; ++i) { is_swa[i] = ((i + 1) % 5u) != 0; }
        } else {
            is_swa.assign(n_layer, true);
        }
    }

    std::vector<uint32_t> n_head_kv_arr(n_layer, n_head_kv_def);
    {
        const int64_t hkid = gguf_find_key(gguf, (arch + ".attention.head_count_kv").c_str());
        if (hkid >= 0 && gguf_get_kv_type(gguf, hkid) == GGUF_TYPE_ARRAY) {
            const size_t n = std::min<size_t>(n_layer, gguf_get_arr_n(gguf, hkid));
            const void * data = gguf_get_arr_data(gguf, hkid);
            const gguf_type at = gguf_get_arr_type(gguf, hkid);
            if (data != nullptr && at == GGUF_TYPE_UINT32) {
                const auto * arr = static_cast<const uint32_t *>(data);
                for (size_t i = 0; i < n; ++i) { n_head_kv_arr[i] = arr[i]; }
            } else if (data != nullptr && at == GGUF_TYPE_INT32) {
                const auto * arr = static_cast<const int32_t *>(data);
                for (size_t i = 0; i < n; ++i) { n_head_kv_arr[i] = (uint32_t) std::max(0, arr[i]); }
            }
        }
    }

    gguf_free(gguf);

    const uint32_t n_seq_max = std::max<uint32_t>(1, cparams.n_seq_max);
    const uint32_t eff_ctx   = cparams.n_ctx > 0 ? cparams.n_ctx : info.n_ctx_train;
    const uint32_t n_ctx_seq = cparams.kv_unified ? GGML_PAD(eff_ctx, 256) : GGML_PAD(eff_ctx / n_seq_max, 256);
    const uint32_t n_streams = cparams.kv_unified ? 1u : n_seq_max;
    const uint32_t n_ub      = std::max<uint32_t>(512u, cparams.n_ubatch);
    const bool sj44          = cparams.sj_kvarn_bits_k == 4 && cparams.sj_kvarn_bits_v == 4;
    const char * env_global = getenv("LLAMA_SJKV_GLIM_GLOBAL_ONLY"); // as in llama_kv_cache_iswa: unset = off
    const bool glim_global_only = sj44 && info.sj_global_pair16 && env_global != nullptr && atoi(env_global) != 0;

    if (head_k > 0 && head_v > 0 && eff_ctx > 0) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            const uint32_t hkv = n_head_kv_arr[il];
            if (hkv == 0) { continue; }
            if (is_swa[il] && !cparams.swa_full) {
                const uint64_t cells = (uint64_t) GGML_PAD(std::min(n_ctx_seq, n_swa * (cparams.kv_unified ? n_seq_max : 1u) + n_ub), 256) * n_streams;
                const ggml_type tk = glim_global_only ? GGML_TYPE_F16 : cparams.type_k;
                const ggml_type tv = glim_global_only ? GGML_TYPE_F16 : cparams.type_v;
                const uint64_t row_b = (uint64_t) ggml_row_size(tk, (int64_t) hkv * head_k) +
                                       (uint64_t) ggml_row_size(tv, (int64_t) hkv * head_v);
                layer_bytes[il] += cells * row_b;
            } else {
                const uint64_t cells = (uint64_t) n_ctx_seq * n_streams;
                uint64_t row_b = 0;
                if (sj44) {
                    // SJ-KVaRN 4/4 effective footprint (~0.56 B/elem incl. scales, records, sink & warm ring)
                    row_b = ((uint64_t) hkv * (head_k + head_v) * 9u) / 16u;
                } else {
                    row_b = (uint64_t) ggml_row_size(cparams.type_k, (int64_t) hkv * head_k) +
                            (uint64_t) ggml_row_size(cparams.type_v, (int64_t) hkv * head_v);
                }
                layer_bytes[il] += cells * row_b;
            }
        }
    }

    // Account for output-GPU-resident buffers:
    // (1) Non-server callers with n_outputs_max == 0 reserve n_ubatch full-vocab F32 logits on dev_output.
    if (cparams.n_outputs_max == 0 && !cparams.embeddings && n_vocab > 0) {
        const uint64_t full_logits = (uint64_t) n_vocab * n_ub * sizeof(float);
        output_bytes += (full_logits * 3u) / 4u;
    }
    // (2) DFlash/DSpark target feature injection buffer (layer_inp_dev) lives on dev_output.
    if (params.speculative.has_dft() && common_get_env("LLAMA_DSPARK_DEV_INJECT") != "0") {
        const std::string darch = common_arch_of_model(params.speculative.draft.mparams.path);
        if (darch == "dflash" && n_embd > 0) {
            struct gguf_context * dg = gguf_init_from_file(params.speculative.draft.mparams.path.c_str(), gp);
            uint32_t n_ext = 0;
            if (dg) {
                int64_t tid = gguf_find_key(dg, "dflash.target_layers");
                if (tid < 0) {
                    tid = gguf_find_key(dg, "dflash.target_layer_ids");
                }
                if (tid >= 0 && gguf_get_kv_type(dg, tid) == GGUF_TYPE_ARRAY) {
                    n_ext = (uint32_t) gguf_get_arr_n(dg, tid);
                }
                gguf_free(dg);
            }
            if (n_ext > 0) {
                output_bytes += (uint64_t) n_ext * n_embd * std::max<uint32_t>(512u, cparams.n_batch) * sizeof(float);
            }
        }
    }

    std::vector<uint64_t> gpu_free(gpus.size(), 0);
    std::vector<uint64_t> gpu_targets(gpus.size(), 0);
    for (size_t g = 0; g < gpus.size(); ++g) {
        size_t f = 0, t = 0;
        ggml_backend_dev_memory(gpus[g], &f, &t);
        gpu_free[g] = f;
        if (targets_in != nullptr && g < targets_in->size()) {
            gpu_targets[g] = (*targets_in)[g];
        } else if (params.fit_params && params.fit_params_target_explicit && g < params.fit_params_target.size()) {
            gpu_targets[g] = params.fit_params_target[g];
        }
    }

    // (3) If llama-server pinned a separate drafter to a single primary GPU (draft.devices[0]), account for its
    // weight footprint on that card (adding to output_bytes when pinned to the last GPU so default-split
    // comparison matches llama-model.cpp's actual equal-free split).
    if (params.speculative.has_dft() && !params.speculative.draft.devices.empty() &&
            params.speculative.draft.devices[0] != nullptr) {
        std::error_code ec;
        const auto d_sz = std::filesystem::file_size(params.speculative.draft.mparams.path, ec);
        if (!ec && d_sz > 0) {
            if (params.speculative.draft.devices[0] == gpus.back()) {
                output_bytes += (uint64_t) d_sz;
            } else {
                for (size_t g = 0; g + 1 < gpus.size(); ++g) {
                    if (gpus[g] == params.speculative.draft.devices[0]) {
                        gpu_free[g] = gpu_free[g] > (uint64_t) d_sz ? gpu_free[g] - (uint64_t) d_sz : 0;
                        break;
                    }
                }
            }
        }
    }

    // Use the fit's tensor_split as baseline when already populated.
    std::vector<float> cur_split(gpus.size(), 0.0f);
    bool has_cur_split = false;
    for (size_t g = 0; g < gpus.size() && g < llama_max_devices(); ++g) {
        cur_split[g] = params.tensor_split[g];
        if (cur_split[g] > 0.0f) { has_cur_split = true; }
    }

    const common_layer_split_plan plan = common_balance_dense_layer_split(
            layer_bytes, output_bytes, gpu_free, &gpu_targets, has_cur_split ? &cur_split : nullptr);
    if (!plan.improved) {
        return false;
    }

    std::vector<float> cand_split(llama_max_devices(), 0.0f);
    std::string split_desc;
    for (size_t g = 0; g < plan.slots_per_gpu.size() && g < llama_max_devices(); ++g) {
        cand_split[g] = (float) plan.slots_per_gpu[g];
        if (!split_desc.empty()) { split_desc += "/"; }
        split_desc += std::to_string(plan.slots_per_gpu[g]);
    }

    // Re-run dry fit with candidate split when --fit is active; keep previous split if any card misses its target.
    if (verify_with_fit && targets_in != nullptr) {
        if (!common_balance_verify_dry_fit(params, mparams, cparams, cand_split, *targets_in)) {
            LOG_INF("mgpu-balance: candidate split [%s] failed dry-fit target verification; keeping prior split\n",
                    split_desc.c_str());
            return false;
        }
    }

    std::copy(cand_split.begin(), cand_split.end(), params.tensor_split);
    mparams.tensor_split = params.tensor_split;
    LOG_INF("mgpu-balance: balanced -sm layer split [%s] across %zu GPUs (est min headroom %+.0f MiB -> %+.0f MiB; LLAMA_MGPU_BALANCE_SPLIT=1)\n",
            split_desc.c_str(), gpus.size(),
            plan.default_min_free / 1048576.0, plan.balanced_min_free / 1048576.0);
    return true;
}

common_kvgpu_joint_policy common_kvgpu_compute_joint_policy(
        size_t   fit_target_bytes,
        uint32_t n_seq_max,
        size_t   host_expert_bytes,
        bool     moe_cache_enabled,
        size_t   moe_cache_explicit_bytes,
        bool     moe_arena_active,
        uint32_t n_ctx) {
    constexpr size_t MiB                = size_t(1) << 20;
    // Match llama-context.cpp auto MoE cache cap (host_expert_bytes + 64 MiB) plus 128 MiB pool/table slack.
    constexpr size_t k_expert_cap_pad   = 64 * MiB;
    constexpr size_t k_expert_table_pad = 128 * MiB;

    common_kvgpu_joint_policy policy;
    policy.base_margin_bytes = common_kvgpu_auto_size_margin_bytes(fit_target_bytes, n_seq_max, n_ctx);

    if (moe_arena_active && host_expert_bytes == 0) {
        // Host arena active without a measured host-expert footprint: stay conservative so expert cache is never starved.
        policy.total_min_free_bytes = policy.base_margin_bytes;
        policy.allow_full_gpu_kv    = false;
        policy.allow_auto_grow      = false;
        return policy;
    }

    if (host_expert_bytes > 0 && (moe_cache_enabled || moe_arena_active)) {
        if (moe_cache_explicit_bytes > 0 && moe_cache_explicit_bytes != SIZE_MAX) {
            // Explicit --moe-cache-mib N is already accounted for in no_alloc fit memory_breakdown();
            // keep 128 MiB table/staging slack so we neither double-deduct N nor starve cache overhead.
            policy.expert_cache_reserve_bytes = k_expert_table_pad;
        } else {
            // Auto MoE cache is sized at runtime after fit (not counted in no_alloc fit): reserve
            // full-GPU expert residency (host_expert_bytes + 64 MiB) + 128 MiB table/staging slack.
            const size_t want_expert = host_expert_bytes <= SIZE_MAX - k_expert_cap_pad
                ? host_expert_bytes + k_expert_cap_pad
                : SIZE_MAX;
            policy.expert_cache_reserve_bytes = want_expert <= SIZE_MAX - k_expert_table_pad
                ? want_expert + k_expert_table_pad
                : SIZE_MAX;
        }
    }

    policy.total_min_free_bytes = policy.expert_cache_reserve_bytes <= SIZE_MAX - policy.base_margin_bytes
        ? policy.base_margin_bytes + policy.expert_cache_reserve_bytes
        : SIZE_MAX;
    return policy;
}

uint32_t common_kvgpu_auto_size_search(
        uint32_t kvgpu_min,
        uint32_t max_ctx,
        size_t   min_free_bytes,
        bool     auto_size_enabled,
        const std::function<bool(uint32_t kv_tokens, size_t & out_free_bytes)> & probe,
        size_t   free_at_min) {
    constexpr uint32_t k_step = 8192u;
    if (!auto_size_enabled || max_ctx <= kvgpu_min) {
        return kvgpu_min;
    }
    const uint32_t base_k = kvgpu_min / k_step;
    uint32_t lo_k = base_k + 1;
    uint32_t hi_k = max_ctx / k_step;
    uint32_t best_k = base_k;
    // each probe is a whole fit. What stays free falls evenly with the cells: with two measured sizes the next one is read off the line
    // (free_at_min = free bytes at kvgpu_min, 0 = unknown: halve the range as before)
    std::pair<double, double> at[2] = { { double(kvgpu_min) / k_step, double(free_at_min) }, { 0, 0 } };
    int slow = 0;
    while (lo_k <= hi_k) {
        uint32_t mid_k = lo_k + (hi_k - lo_k) / 2;
        const double fall = at[1].second > 0 && at[1].first != at[0].first ? (at[0].second - at[1].second) / (at[1].first - at[0].first) : 0;
        const bool line = free_at_min > 0 && fall > 0 && slow < 2;
        if (line) {
            const double k = at[0].first + (at[0].second - double(min_free_bytes)) / fall;
            mid_k = uint32_t(std::min<double>(hi_k, std::max<double>(lo_k, std::floor(k))));
        }
        const uint32_t range = hi_k - lo_k + 1;
        size_t free_bytes = 0;
        const bool ok = probe(mid_k * k_step, free_bytes);
        if (free_bytes > 0) {
            at[1] = { double(mid_k), double(free_bytes) };
        }
        if (ok && free_bytes >= min_free_bytes) {
            best_k = mid_k;
            lo_k   = mid_k + 1;
        } else {
            hi_k   = mid_k - 1;
        }
        slow = line && lo_k <= hi_k && hi_k - lo_k + 1 > range / 2 ? slow + 1 : 0;
    }
    // Step back 1 quantum (8192 tokens) as a safety cushion for Turn-1/Turn-2 compute + dynamic ub.
    if (best_k <= base_k + 1) {
        return kvgpu_min;
    }
    return (best_k - 1) * k_step;
}

static bool common_mmproj_is_vision_only(const std::string & path) {
    if (path.empty()) {
        return false;
    }
    struct gguf_init_params gp = { /* no_alloc = */ true, /* ctx = */ nullptr };
    struct gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) {
        return false;
    }
    auto get_bool_key = [&](const char * key) -> bool {
        const int64_t idx = gguf_find_key(g, key);
        return idx >= 0 && gguf_get_kv_type(g, idx) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, idx);
    };
    const bool has_vision    = get_bool_key("clip.has_vision_encoder");
    const bool has_audio     = get_bool_key("clip.has_audio_encoder");
    const bool has_gen_audio = get_bool_key("clip.has_gen_audio_encoder");
    gguf_free(g);
    return has_vision && !has_audio && !has_gen_audio;
}

bool common_mmproj_on_demand_effective(const common_params & params) {
    return params.mmproj_on_demand && !params.no_mmproj && !params.mmproj.path.empty() &&
           params.mmproj_use_gpu && params.n_gpu_layers != 0;
}

bool common_mmproj_stream_effective(const common_params & params) {
    return params.mmproj_stream && !params.no_mmproj && !params.mmproj.path.empty() && params.mmproj_use_gpu;
}

bool common_mmproj_dynamic_effective(const common_params & params) {
    if (common_mmproj_stream_effective(params)) {
        return false;
    }
    const bool on_demand = common_mmproj_on_demand_effective(params);
    if (params.mmproj.path.empty() || !(params.mmproj_dynamic || on_demand) || !params.mmproj_use_gpu ||
            params.mmproj_host_weights || params.n_gpu_layers == 0) {
        return false;
    }
    const char * dyn_env = std::getenv("LLAMA_VISION_DYNAMIC");
    if (dyn_env && std::strcmp(dyn_env, "0") == 0) {
        return false;
    }
    return common_mmproj_is_vision_only(params.mmproj.path);
}

static bool common_fit_apply_mmproj_reserve(
        const common_params & params,
        std::vector<size_t> & fit_targets,
        size_t min_floor) {
    // on-demand holds no projector weights on the device: either they live in host RAM, or the server loads
    // them only for an encode, borrowing VRAM from the LLM; a streamed projector is always in host RAM
    const bool mmproj_no_resident = common_mmproj_dynamic_effective(params) || common_mmproj_on_demand_effective(params) ||
                                    common_mmproj_stream_effective(params);
    size_t mmproj_reserve = 0;
    if (!params.mmproj.path.empty() && params.mmproj_use_gpu && !mmproj_no_resident) {
        std::error_code ec;
        const auto mm_sz = std::filesystem::file_size(params.mmproj.path, ec);
        if (ec || mm_sz == 0) {
            return false; // GPU mmproj footprint unknown -> avoid risking post-load OOM
        }
        // Account for actual mmproj file weights plus warmup/compute buffer overhead, even with explicit --fit-target.
        mmproj_reserve = std::max<size_t>(size_t(1024) << 20, (size_t) mm_sz + (size_t(512) << 20));
    }
    for (size_t & t : fit_targets) {
        const size_t t_with_mm = mmproj_reserve <= SIZE_MAX - t ? t + mmproj_reserve : SIZE_MAX;
        const size_t floor_mm  = mmproj_reserve <= SIZE_MAX - min_floor ? min_floor + mmproj_reserve : SIZE_MAX;
        t = std::max(t_with_mm, floor_mm);
    }
    return true;
}

static bool common_fit_probe_has_gpu(const common_params & params) {
    if (!params.devices.empty()) {
        for (auto * dev : params.devices) {
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                return true;
            }
        }
        return false;
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            return true;
        }
    }
    return false;
}

static void common_fit_rethrow_if_missing_ple(common_params_fit_status status, const common_params & params) {
    if (status == COMMON_PARAMS_FIT_STATUS_ERROR &&
            !params.model.path.empty() && common_arch_of_model(params.model.path) == "qwen4exp") {
        const char * load_err = llama_model_last_load_error();
        if (load_err &&
                std::strstr(load_err, "per_layer_token_embd.weight") != nullptr &&
                std::strstr(load_err, "not found") != nullptr) {
            throw std::runtime_error("missing Qwen4 N-gram table: pass --ple <path-to-qwen4_ple_*.gguf>");
        }
    }
}

static std::string common_sjkv_heads_veto(const common_params & params); // fork (SJKVG4), below

// A probe answers a question and its placement is not used: what it measures for --kv-tier auto must not stand beside that of the fit that is
struct common_fit_probe_compute {
    const size_t had  = llama_kv_tier_compute();
    const size_t keep = llama_moe_cache_get_auto_keep_free(); // the expert cache's limit: the same
    ~common_fit_probe_compute() { llama_kv_tier_set_compute(had); llama_moe_cache_set_auto_keep_free(keep); }
};

struct common_fit_draft_extra_state {
    bool                            active = false;
    common_params                   params_dft;
    llama_model_params              mparams_dft{};
    std::vector<ggml_backend_dev_t> pin_devs_dft;
    std::vector<float>              pin_split_dft;
    llama_context_params            cparams_dft{};
    common_fit_extra_model          extra{};

    common_fit_draft_extra_state() = default;
    common_fit_draft_extra_state(const common_fit_draft_extra_state &) = delete;
    common_fit_draft_extra_state & operator=(const common_fit_draft_extra_state &) = delete;
    common_fit_draft_extra_state(common_fit_draft_extra_state &&) = delete;
    common_fit_draft_extra_state & operator=(common_fit_draft_extra_state &&) = delete;
};

static std::recursive_mutex & common_fit_env_mutex() {
    static std::recursive_mutex mtx;
    return mtx;
}

// Forward declarations used by common_fit_env_snapshot above must appear after common_fit_env_mutex? No, keep mutex before or use function declaration.

static const common_fit_extra_model * common_fit_build_draft_extra(
        const common_params &          params,
        bool                           force_single_parallel_dft,
        common_fit_draft_extra_state & s) {
    s.active = false;
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp  = std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end() ||
                           std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params.speculative.types.end();
    if (!has_draft && !spec_mtp) {
        return nullptr;
    }
    s.active     = true;
    s.params_dft = common_base_params_to_speculative(params);

    const char * shared_experts = std::getenv("GGML_MOE_CACHE_MTP_SHARED");
    if (has_draft && spec_mtp && shared_experts && strcmp(shared_experts, "1") == 0) {
        if (!s.params_dft.tensor_buft_overrides.empty() && s.params_dft.tensor_buft_overrides.back().pattern == nullptr) {
            s.params_dft.tensor_buft_overrides.pop_back();
        }
        s.params_dft.tensor_buft_overrides.insert(s.params_dft.tensor_buft_overrides.begin(), llm_ffn_exps_cpu_override());
        s.params_dft.tensor_buft_overrides.push_back({nullptr, nullptr});
    }
    s.mparams_dft = common_model_params_to_llama(s.params_dft);
    if (params.speculative.draft.compact_moe && has_draft) {
        s.mparams_dft.compact_draft_moe_mode = params.speculative.draft.compact_moe_load_mode;
    }
    // fork (SJKVG4): the Gemma 4 assistant reads the main model's SJ-KVaRN cache in place (SJMTP), so under -sm tensor its
    // attention must be laid out like the main model's: replicated when the main attention is replicated, split by the
    // same KV heads when it is head-split. Before this its Q was split by heads over a replicated cache, so each card
    // paired its Q heads with the wrong KV heads (draft acceptance 0.000 on 2x RTX 3090, Gemma 4 31B, 12-10).
    if ((params.sj_kvarn_bits_k > 0 || params.sj_kvarn_bits_v > 0) && has_draft &&
            common_arch_of_model(s.params_dft.model.path) == "gemma4-assistant") {
        s.mparams_dft.sj_kvarn        = true;
        s.mparams_dft.sjkv_heads_veto = !common_sjkv_heads_veto(params).empty();
    } else if (has_draft) {
        // Match common_speculative_init: external -md drafters (non-Gemma4-assistant) keep attention replicated.
        s.mparams_dft.sjkv_heads_veto = true;
    }
    common_speculative_mtp_pin_fit(s.params_dft, s.mparams_dft, s.pin_devs_dft, s.pin_split_dft);
    s.cparams_dft = common_context_params_to_llama(s.params_dft);
    if (spec_mtp) {
        s.cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        if (!has_draft) {
            common_speculative_mtp_cparams(s.params_dft, s.cparams_dft);
        } else {
            common_speculative_mtp_file_cparams(s.params_dft, s.cparams_dft);
        }
    } else if (has_draft && std::find(params.speculative.types.begin(), params.speculative.types.end(),
            COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params.speculative.types.end()) {
        common_speculative_dspark_cparams(s.params_dft, s.cparams_dft);
    }
    // LLAMA_FIT_COUNT_GROWTH: the draft vocabulary head (67.5 MiB on a 27B file) is made after the fit; count it where the fit chooses the context
    if (spec_mtp && llama_fit_count_growth() && params.card_preset.empty() &&
            (params.n_ctx == 0 || !common_get_env("LLAMA_FIT_COUNT_COVERED_MIB").empty())) { // a context that a step of the fit tries
        const auto & draft = s.params_dft.speculative.draft;
        if (!draft.vocab_map.empty() && draft.vocab_map != "none") {
            s.cparams_dft.draft_vocab_map = draft.vocab_map.c_str();
            s.cparams_dft.draft_vocab_hot = draft.vocab_hot;
        }
    }
    // Match common/speculative.cpp: apply DFlash fit-side output/ubatch bounds ONLY for type DFLASH
    // (NOT DSpark, which also has arch "dflash"), and honor LLAMA_DEFAULTS=legacy.
    const bool spec_dflash_type = has_draft && !spec_mtp && (params.speculative.draft.dflash ||
            std::any_of(params.speculative.types.begin(), params.speculative.types.end(),
                [](common_speculative_type t) { return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH; }));
    if (spec_dflash_type && !ggml_defaults_legacy()) {
        const uint32_t n_par   = std::max<uint32_t>(1u, s.cparams_dft.n_seq_max);
        const uint32_t per_seq = (uint32_t) std::max(16, params.speculative.draft.n_max + 1);
        const uint32_t max_out = n_par * per_seq;
        if (s.cparams_dft.n_outputs_max == 0 || s.cparams_dft.n_outputs_max > max_out) {
            s.cparams_dft.n_outputs_max = max_out;
        }
        if (s.cparams_dft.n_outputs_max_per_seq == 0 || s.cparams_dft.n_outputs_max_per_seq > per_seq) {
            s.cparams_dft.n_outputs_max_per_seq = per_seq;
        }
        if (params.speculative.draft.n_ubatch < 0) {
            const uint32_t ub_auto = std::max<uint32_t>(64u, 32u * n_par);
            const char *   ub_env  = std::getenv("LLAMA_DFLASH_DRAFT_UB");
            const uint32_t ub_cap  = (ub_env && *ub_env) ? (uint32_t) std::max(0, std::atoi(ub_env))
                                                         : (common_is_small_card_preset_or_gpu(params) ? ub_auto : 0u);
            if (ub_cap > 0 && s.cparams_dft.n_ubatch > ub_cap) {
                s.cparams_dft.n_ubatch = ub_cap;
            }
        }
    }
    s.cparams_dft.n_rs_seq = 0;
    s.cparams_dft.no_lsa   = !spec_mtp; // as common_speculative_init_result: LSA is the target's only
    if (!spec_mtp) {
        s.cparams_dft.kv_tier_mode = 2; // off: separate drafters keep their own small KV cache untouched
    }
    if (force_single_parallel_dft || !spec_mtp) {
        s.cparams_dft.n_parallel = 1;
    }
    if (params.speculative.draft.compact_moe) {
        s.cparams_dft.compact_draft_moe_cache_bytes = (size_t) params.speculative.draft.compact_moe_cache_mib << 20;
        s.cparams_dft.compact_draft_moe_mtp_only    = !has_draft;
    }

    const char * shared_compute_env = std::getenv("LLAMA_SHARED_COMPUTE");
    const bool   shared_compute     = shared_compute_env == nullptr || shared_compute_env[0] != '0';
    s.extra = {
        /*.paths_model    =*/ s.params_dft.model.get_paths(),
        /*.mparams        =*/ &s.mparams_dft,
        /*.cparams        =*/ &s.cparams_dft,
        /*.shares_model   =*/ !has_draft,
        /*.shares_compute =*/ spec_mtp && shared_compute,
    };
    return &s.extra;
}

// Under --fit off, models whose target (+ configured drafter) and requested context fit wholly in GPU VRAM should
// not fall back to the host expert arena; returns true without mutating LLAMA_MOE_ARENA permanently.
static bool common_fit_off_probe_gpu_resident(
        const common_params & params_in,
        const llama_model_params & mparams_in,
        const llama_context_params & cparams_in,
        bool say = true) {
    std::lock_guard<std::recursive_mutex> fit_env_lock(common_fit_env_mutex());
    const common_fit_probe_compute compute_guard;
    if (mparams_in.no_alloc || mparams_in.vocab_only ||
            !common_get_env("LLAMA_MOE_ARENA").empty() ||
            common_get_env("LLAMA_MOEPLACE") == "0" ||
            mparams_in.n_gpu_layers == 0 ||
            params_in.n_cpu_moe_set ||
            (!params_in.tensor_buft_overrides.empty() && params_in.tensor_buft_overrides[0].pattern != nullptr) ||
            params_in.moe_cache.mode == COMMON_MOE_CACHE_MODE_ON ||
            params_in.moe_cache.mode == COMMON_MOE_CACHE_MODE_SOFT ||
            mparams_in.split_mode == LLAMA_SPLIT_MODE_NONE ||
            params_in.fit_ram_only ||
            params_in.kv_stream_arena_mib != 0 ||
            !common_fit_probe_has_gpu(params_in)) {
        return false;
    }
    common_params p_probe = params_in;
    p_probe.fit_params = true;
    p_probe.n_cpu_moe_auto = false;
    if (p_probe.tensor_buft_overrides.size() < llama_max_tensor_buft_overrides()) {
        p_probe.tensor_buft_overrides.resize(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
    }
    auto m_probe = mparams_in;
    auto c_probe = cparams_in;
    m_probe.tensor_split = p_probe.tensor_split;
    m_probe.tensor_buft_overrides = p_probe.tensor_buft_overrides.empty() ? nullptr : p_probe.tensor_buft_overrides.data();
    // With --fit off and omitted -c (n_ctx == 0), llama_context requests n_ctx_train total across streams.
    if (c_probe.n_ctx == 0) {
        const uint32_t n_ctx_train = common_get_gguf_info(p_probe.model.path).n_ctx_train;
        if (n_ctx_train == 0) {
            return false;
        }
        p_probe.n_ctx = n_ctx_train;
        c_probe.n_ctx = n_ctx_train;
    }

    size_t vram_floor = 0;
    auto fit_targets = common_fit_detect_targets(p_probe, c_probe.n_seq_max, &vram_floor);
    if (!common_fit_apply_mmproj_reserve(params_in, fit_targets, vram_floor)) {
        return false;
    }
    common_fit_draft_extra_state draft_state;
    const auto * draft_extra = common_fit_build_draft_extra(p_probe, /*force_single_parallel_dft=*/false, draft_state);

    const std::string arena_before = common_get_env("LLAMA_MOE_ARENA");
    const std::string mupct_before = common_get_env("LLAMA_ELASTIC_KV_MU_PCT");
    const std::string keep_before  = common_get_env("LLAMA_ELASTIC_KV_KEEP_MIB");
    common_set_env("LLAMA_MOE_ARENA", "off");
    // Testing pure GPU-resident placement (host arena off); disable MoE cache so verify_final_fit does not reject GPU residency.
    p_probe.moe_cache.mode          = COMMON_MOE_CACHE_MODE_OFF;
    p_probe.moe_cache.mode_explicit = true;
    c_probe.moe_cache_mode          = LLAMA_MOE_CACHE_MODE_OFF;
    c_probe.moe_cache_size          = SIZE_MAX;
    const uint32_t probe_min_ctx = c_probe.n_ctx;
    bool probe_margins_verified = false;
    common_fit_moe_placement moe_probe;
    const auto status = common_fit_params(
        p_probe.model.get_paths(), &m_probe, &c_probe,
        p_probe.tensor_split, p_probe.tensor_buft_overrides.data(),
        &p_probe.moe_cache, fit_targets.data(), probe_min_ctx,
        draft_extra, GGML_LOG_LEVEL_ERROR,
        &probe_margins_verified, 0, false, nullptr, nullptr,
        false, COMMON_FIT_MOE_EXPLICIT, &moe_probe, p_probe.kv_gpu_tokens_explicit, p_probe.op_offload_explicit);
    const bool arena_kept_off = common_get_env("LLAMA_MOE_ARENA") == "off";
    common_set_env("LLAMA_MOE_ARENA", arena_before);
    common_set_env("LLAMA_ELASTIC_KV_MU_PCT", mupct_before);
    common_fit_set_elastic_keep_mib(keep_before);
    common_fit_rethrow_if_missing_ple(status, params_in);

    const bool ctx_unreduced = c_probe.n_ctx >= probe_min_ctx;
    const bool fit_ok =
        status == COMMON_PARAMS_FIT_STATUS_SUCCESS &&
        probe_margins_verified &&
        arena_kept_off &&
        m_probe.n_gpu_layers == mparams_in.n_gpu_layers &&
        moe_probe.n_cpu_moe == 0 &&
        !p_probe.moe_cache.fit_selected &&
        common_fit_tbo_count(p_probe.tensor_buft_overrides) == common_fit_tbo_count(params_in.tensor_buft_overrides) &&
        ctx_unreduced;
    if (fit_ok && say) {
        COM_INF("--fit off: model fits in GPU memory at ctx %u; keeping routed experts on GPU for this load\n",
                c_probe.n_ctx);
    }
    return fit_ok;
}

// A separate draft model (--spec-type draft-simple) keeps a cache of its own over the whole context, F16 unless -ctkd / -ctvd
// say otherwise. When that cache would push weights of the main model into host RAM or cut the context, and a q8_0 one would
// not, take q8_0 for it. The draft cache never changes what is answered, only how many drafts are kept.
// On by default; LLAMA_DRAFT_KV_Q8_BEFORE_SPILL=0 or LLAMA_DEFAULTS=legacy turns it off. Qwen3-30B-A3B with a 0.6B draft model, 40,960
// cells, RTX 3090 300 W: replies +84% behind 3,000 tokens and +68% behind 13,000, the experts of 7 layers stay on the card.
static void common_draft_kv_q8_before_spill(common_params & params, const llama_model_params & mparams, const llama_context_params & cparams) {
    const char * env = std::getenv("LLAMA_DRAFT_KV_Q8_BEFORE_SPILL");
    auto & draft = params.speculative.draft;
    if (!((env && env[0]) ? std::atoi(env) != 0 : !ggml_defaults_legacy()) || params.model.path.empty() || !params.speculative.has_dft() || params.no_kv_offload ||
            params.embedding || draft.cache_type_k != GGML_TYPE_COUNT || draft.cache_type_v != GGML_TYPE_COUNT || draft.sj_kvarn) {
        return;
    }
    bool simple = false;
    for (const auto t : params.speculative.types) {
        simple = simple || t == COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE;
        if (t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE ||
                t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) {
            return;
        }
    }
    if (!simple) {
        return;
    }
    try {
        const common_params p_dft = common_base_params_to_speculative(params);
        if (p_dft.cache_type_k != GGML_TYPE_F16 || p_dft.cache_type_v != GGML_TYPE_F16 ||
                p_dft.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED ||
                common_fit_off_probe_gpu_resident(params, mparams, cparams, false)) {
            return;
        }
        common_params p_q8 = params;
        p_q8.speculative.draft.cache_type_k = p_q8.speculative.draft.cache_type_v = GGML_TYPE_Q8_0;
        if (!common_fit_off_probe_gpu_resident(p_q8, mparams, cparams, false)) {
            return;
        }
    } catch (const std::exception & e) {
        COM_TRC("q8_0 KV cache of the draft model not tried: %s\n", e.what());
        return;
    }
    draft.cache_type_k     = draft.cache_type_v = GGML_TYPE_Q8_0;
    draft.cache_type_k_row = true; // not the user's choice
    COM_INF("%s", "q8_0 KV cache for the draft model: with F16 the main model and its context would not all fit on the GPU "
            "(-ctkd f16 -ctvd f16 keeps F16)\n");
}

static bool common_fit_probe_auto_dflash2(
        const common_params & params_in,
        const llama_model_params & mparams_in,
        const llama_context_params & cparams_in,
        bool target_gpu_resident) {
    std::lock_guard<std::recursive_mutex> fit_env_lock(common_fit_env_mutex());
    const common_fit_probe_compute compute_guard;
    common_params p_probe = params_in;
    p_probe.fit_params = true;
    p_probe.n_cpu_moe_auto = false;
    if (p_probe.tensor_buft_overrides.size() < llama_max_tensor_buft_overrides()) {
        p_probe.tensor_buft_overrides.resize(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
    }
    auto m_probe = mparams_in;
    auto c_probe = cparams_in;
    m_probe.tensor_split = p_probe.tensor_split;
    m_probe.tensor_buft_overrides = p_probe.tensor_buft_overrides.empty() ? nullptr : p_probe.tensor_buft_overrides.data();
    // With --fit off and omitted -c (n_ctx == 0), llama_context requests n_ctx_train total across streams.
    if (c_probe.n_ctx == 0) {
        const uint32_t n_ctx_train = common_get_gguf_info(p_probe.model.path).n_ctx_train;
        if (n_ctx_train == 0) {
            return false;
        }
        p_probe.n_ctx = n_ctx_train;
        c_probe.n_ctx = n_ctx_train;
    }

    size_t vram_floor = 0;
    auto fit_targets = common_fit_detect_targets(p_probe, c_probe.n_seq_max, &vram_floor);
    const size_t min_base = std::max<size_t>(vram_floor, size_t(800) << 20);
    if (!common_fit_apply_mmproj_reserve(params_in, fit_targets, min_base)) {
        return false;
    }

    common_fit_draft_extra_state draft_state;
    const auto * draft_extra = common_fit_build_draft_extra(p_probe, /*force_single_parallel_dft=*/true, draft_state);

    const std::string arena_before    = common_get_env("LLAMA_MOE_ARENA");
    const std::string moeplace_before = common_get_env("LLAMA_MOEPLACE");
    const std::string mupct_before    = common_get_env("LLAMA_ELASTIC_KV_MU_PCT");
    const std::string keep_before     = common_get_env("LLAMA_ELASTIC_KV_KEEP_MIB");
    const bool expect_arena_off = arena_before == "off" || target_gpu_resident;
    if (expect_arena_off) {
        common_set_env("LLAMA_MOE_ARENA", "off");
        // Probing all-GPU placement; disable MoE cache so verify_final_fit does not reject uncacheable expert shapes.
        p_probe.moe_cache.mode          = COMMON_MOE_CACHE_MODE_OFF;
        p_probe.moe_cache.mode_explicit = true;
        c_probe.moe_cache_mode          = LLAMA_MOE_CACHE_MODE_OFF;
        c_probe.moe_cache_size          = SIZE_MAX;
    } else {
        // Under --fit off, keep LLAMA_MOE_ARENA consistent with what the real loader uses (do not secretly probe with LLAMA_MOE_ARENA=off).
        common_set_env("LLAMA_MOEPLACE", "0");
    }
    const uint32_t probe_min_ctx = c_probe.n_ctx;
    bool probe_margins_verified = false;
    common_fit_moe_placement moe_probe;
    const auto status = common_fit_params(
        p_probe.model.get_paths(), &m_probe, &c_probe,
        p_probe.tensor_split, p_probe.tensor_buft_overrides.data(),
        &p_probe.moe_cache, fit_targets.data(), probe_min_ctx,
        draft_extra, GGML_LOG_LEVEL_ERROR,
        &probe_margins_verified, 0, false, nullptr, nullptr,
        true, COMMON_FIT_MOE_DEFAULT, &moe_probe, p_probe.kv_gpu_tokens_explicit, p_probe.op_offload_explicit);
    const bool arena_kept_off = common_get_env("LLAMA_MOE_ARENA") == "off" && expect_arena_off;
    common_set_env("LLAMA_MOE_ARENA", arena_before);
    common_set_env("LLAMA_MOEPLACE", moeplace_before);
    common_set_env("LLAMA_ELASTIC_KV_MU_PCT", mupct_before);
    common_fit_set_elastic_keep_mib(keep_before);
    common_fit_rethrow_if_missing_ple(status, params_in);

    const bool no_spill =
        arena_kept_off &&
        m_probe.n_gpu_layers == mparams_in.n_gpu_layers &&
        moe_probe.n_cpu_moe == 0 &&
        !p_probe.moe_cache.fit_selected &&
        common_fit_tbo_count(p_probe.tensor_buft_overrides) == common_fit_tbo_count(params_in.tensor_buft_overrides);
    const bool ctx_unreduced = c_probe.n_ctx >= probe_min_ctx;
    return status == COMMON_PARAMS_FIT_STATUS_SUCCESS &&
           probe_margins_verified &&
           no_spill &&
           ctx_unreduced;
}

static bool common_balance_verify_dry_fit(
        const common_params & params_in,
        const llama_model_params & mparams_in,
        const llama_context_params & cparams_in,
        const std::vector<float> & cand_split,
        const std::vector<size_t> & fit_targets) {
    common_params p_chk = params_in;
    p_chk.fit_params = true;
    p_chk.n_cpu_moe_auto = false;
    if (p_chk.tensor_buft_overrides.size() < llama_max_tensor_buft_overrides()) {
        p_chk.tensor_buft_overrides.resize(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
    }
    std::copy(cand_split.begin(), cand_split.end(), p_chk.tensor_split);
    auto m_chk = mparams_in;
    auto c_chk = cparams_in;
    m_chk.tensor_split = p_chk.tensor_split;
    m_chk.tensor_buft_overrides = p_chk.tensor_buft_overrides.empty() ? nullptr : p_chk.tensor_buft_overrides.data();

    common_fit_draft_extra_state draft_state;
    const auto * draft_extra = common_fit_build_draft_extra(p_chk, /*force_single_parallel_dft=*/false, draft_state);

    bool margins_verified = false;
    const uint32_t min_ctx = cparams_in.n_ctx;
    const auto status = common_fit_params(
            p_chk.model.get_paths(), &m_chk, &c_chk,
            p_chk.tensor_split, p_chk.tensor_buft_overrides.data(),
            &p_chk.moe_cache, fit_targets.data(), min_ctx,
            draft_extra, GGML_LOG_LEVEL_ERROR,
            &margins_verified, 0, false, nullptr, nullptr,
            true, COMMON_FIT_MOE_DEFAULT, nullptr,
            p_chk.kv_gpu_tokens_explicit, p_chk.op_offload_explicit);
    return status == COMMON_PARAMS_FIT_STATUS_SUCCESS &&
           margins_verified &&
           m_chk.n_gpu_layers == mparams_in.n_gpu_layers &&
           c_chk.n_ctx >= min_ctx;
}

static uint32_t common_mgpu_ub_fit_ctx_probe(const common_params & params_in, int32_t ub_rows) {
    std::unique_lock<std::recursive_mutex> fit_env_lock(common_fit_env_mutex());
    common_params p_chk = params_in;
    p_chk.n_ubatch = ub_rows;
    p_chk.n_batch  = std::max(p_chk.n_batch, ub_rows);
    p_chk.fit_params = true;
    p_chk.n_cpu_moe_auto = false;
    if (p_chk.tensor_buft_overrides.size() < llama_max_tensor_buft_overrides()) {
        p_chk.tensor_buft_overrides.resize(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
    }
    auto m_chk = common_model_params_to_llama(p_chk);
    auto c_chk = common_context_params_to_llama(p_chk);
    m_chk.tensor_split = p_chk.tensor_split;
    m_chk.tensor_buft_overrides = p_chk.tensor_buft_overrides.empty() ? nullptr : p_chk.tensor_buft_overrides.data();
    size_t vram_floor = 0;
    auto fit_targets = common_fit_detect_targets(p_chk, c_chk.n_seq_max, &vram_floor);
    const bool server_has_mmproj = std::any_of(
            params_in.fit_params_mmproj.begin(), params_in.fit_params_mmproj.end(),
            [](size_t b) { return b > 0; });
    if (!server_has_mmproj && !common_fit_apply_mmproj_reserve(params_in, fit_targets, vram_floor)) {
        return 0u;
    }
    common_fit_draft_extra_state draft_state;
    const auto * draft_extra = common_fit_build_draft_extra(p_chk, /*force_single_parallel_dft=*/false, draft_state);
    bool margins_verified = false;
    const auto status = common_fit_params(
            p_chk.model.get_paths(), &m_chk, &c_chk,
            p_chk.tensor_split, p_chk.tensor_buft_overrides.data(),
            &p_chk.moe_cache, fit_targets.data(), params_in.fit_params_min_ctx,
            draft_extra, GGML_LOG_LEVEL_ERROR,
            &margins_verified, 0, false, nullptr, nullptr,
            true, COMMON_FIT_MOE_DEFAULT, nullptr,
            p_chk.kv_gpu_tokens_explicit, p_chk.op_offload_explicit);
    return (status == COMMON_PARAMS_FIT_STATUS_SUCCESS && margins_verified) ? c_chk.n_ctx : 0u;
}

static size_t common_fit_active_gpu_count(const common_params & params) {
    size_t n_gpu = 0;
    if (!params.devices.empty()) {
        for (auto * dev : params.devices) {
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                ++n_gpu;
            }
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                ++n_gpu;
            }
        }
    }
    return std::max<size_t>(n_gpu, 1);
}

static bool common_has_cuda_qsa_gpu(const common_params & params, const char ** fail_reason = nullptr) {
    if (params.no_kv_offload) {
        if (fail_reason) {
            *fail_reason = "--kv-gpu-tokens > 0 cannot be used with --no-kv-offload (-nkvo); omit -nkvo for QSA CLOCK host KV paging";
        }
        return false;
    }
    if (params.n_gpu_layers == 0) {
        if (fail_reason) {
            *fail_reason = "--kv-gpu-tokens > 0 requires GPU layers (-ngl != 0)";
        }
        return false;
    }
    if (params.split_mode == LLAMA_SPLIT_MODE_NONE && params.main_gpu < 0) {
        if (fail_reason) {
            *fail_reason = "--kv-gpu-tokens > 0 requires a valid GPU device (-mg)";
        }
        return false;
    }
    auto dev_ok = [](ggml_backend_dev_t dev) {
        return dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                ggml_backend_reg_get_proc_address(
                        ggml_backend_dev_backend_reg(dev),
                        "ggml_backend_cuda_qsa_resident_buffer_type") != nullptr;
    };
    std::vector<ggml_backend_dev_t> devs;
    if (!params.devices.empty()) {
        for (auto * dev : params.devices) {
            if (dev != nullptr) {
                devs.push_back(dev);
            }
        }
    } else {
        if (ggml_backend_dev_count() == 0) {
            return true; // backends not loaded yet (e.g. parser unit tests)
        }
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                auto * dev = ggml_backend_dev_get(i);
                if (dev && ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devs.push_back(dev);
                }
            }
        } else {
            std::vector<ggml_backend_dev_t> rpc_devs, gpu_devs, igpu_devs;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                auto * dev = ggml_backend_dev_get(i);
                if (!dev) {
                    continue;
                }
                const auto dtype = ggml_backend_dev_type(dev);
                if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    auto * reg = ggml_backend_dev_backend_reg(dev);
                    if (reg && std::string(ggml_backend_reg_name(reg)) == "RPC") {
                        rpc_devs.push_back(dev);
                    } else {
                        ggml_backend_dev_props props{};
                        ggml_backend_dev_get_props(dev, &props);
                        const bool dup = props.device_id != nullptr && std::any_of(gpu_devs.begin(), gpu_devs.end(), [&](ggml_backend_dev_t existing) {
                            ggml_backend_dev_props ep{};
                            ggml_backend_dev_get_props(existing, &ep);
                            return ep.device_id != nullptr && strcmp(props.device_id, ep.device_id) == 0;
                        });
                        if (!dup) {
                            gpu_devs.push_back(dev);
                        }
                    }
                } else if (dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    if (igpu_devs.empty() || ggml_backend_dev_backend_reg(dev) == ggml_backend_dev_backend_reg(igpu_devs.back())) {
                        igpu_devs.push_back(dev);
                    }
                }
            }
            devs.insert(devs.end(), rpc_devs.begin(), rpc_devs.end());
            devs.insert(devs.end(), gpu_devs.begin(), gpu_devs.end());
            if (gpu_devs.empty()) {
                devs.insert(devs.end(), igpu_devs.begin(), igpu_devs.end());
            }
        }
        if (devs.empty()) {
            return true; // CPU-only (dev_layer stays CPU)
        }
    }
    if (params.split_mode == LLAMA_SPLIT_MODE_NONE && params.main_gpu >= 0) {
        if ((size_t) params.main_gpu >= devs.size()) {
            if (fail_reason) {
                *fail_reason = "--kv-gpu-tokens > 0 requires an in-range GPU index (-mg)";
            }
            return false;
        }
        devs = { devs[params.main_gpu] };
    }
    bool has_offload_dev = false;
    for (auto * dev : devs) {
        const auto dtype = ggml_backend_dev_type(dev);
        if (dtype == GGML_BACKEND_DEVICE_TYPE_CPU || dtype == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            continue;
        }
        has_offload_dev = true;
        if (!dev_ok(dev)) {
            if (fail_reason) {
                *fail_reason = "--kv-gpu-tokens > 0 requires a CUDA QSA-resident GPU backend";
            }
            return false;
        }
    }
    if (!has_offload_dev && fail_reason) {
        *fail_reason = "--kv-gpu-tokens > 0 requires a CUDA QSA-resident GPU device";
    }
    return has_offload_dev;
}

static bool common_qsa_clock_multi_stream_ok(const llama_context_params & cparams, const common_gguf_info & info) {
    const char * clock_env = std::getenv("GGML_CUDA_QSA_RESIDENT_CLOCK");
    const bool clock_ok = !clock_env || std::atoi(clock_env) != 0;
    return clock_ok &&
            cparams.sj_kvarn_bits_k == 4 && cparams.sj_kvarn_bits_v == 4 &&
            (cparams.sj_kvarn_body_type == GGML_TYPE_F32 || cparams.sj_kvarn_body_type == GGML_TYPE_COUNT) &&
            common_gguf_qsa_clock_capable(info);
}

static void common_fit_apply_default_margin(
        const common_params & params,
        const llama_model_params & mparams,
        llama_context_params & cparams) {
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || cparams.ctx_other != nullptr ||
            params.fit_ram_only || !common_fit_probe_has_gpu(params) || mparams.n_gpu_layers == 0) {
        return;
    }
    common_fit_detect_floor(params); // also with --fit-target or --fit off: the KV tier reads its answer
    llama_moe_cache_set_keep_target(params.fit_params_target_explicit && !params.fit_params_target.empty()
            ? *std::max_element(params.fit_params_target.begin(), params.fit_params_target.end()) >> 20 : 0);
    size_t keep_bytes = 0;
    if (params.fit_params_target_explicit && !params.fit_params_target.empty()) {
        const size_t n_fit = std::min(common_fit_active_gpu_count(params), params.fit_params_target.size());
        keep_bytes = *std::max_element(params.fit_params_target.begin(), params.fit_params_target.begin() + n_fit);
        if (params.fit_params && !params.fit_params_mmproj.empty()) {
            const size_t n_mm = std::min(n_fit, params.fit_params_mmproj.size());
            const size_t mm_bytes = *std::max_element(params.fit_params_mmproj.begin(), params.fit_params_mmproj.begin() + n_mm);
            keep_bytes = keep_bytes > mm_bytes ? keep_bytes - mm_bytes : 0;
        }
    } else {
        size_t vram_floor = 0;
        common_fit_detect_targets(params, cparams.n_seq_max, &vram_floor);
        // fork (ONEKEEP): the floor of a card with a screen counts for the expert cache like a typed target
        if (vram_floor >= common_fit_vram_floor(true)) {
            llama_moe_cache_set_keep_target(vram_floor >> 20);
        }
        keep_bytes = cparams.n_parallel > 1
            ? std::max<size_t>(vram_floor, size_t(1024) << 20)
            : common_fit_vram_margin_auto(vram_floor);
    }
    const size_t keep_mib = keep_bytes == 0 ? 0 : (keep_bytes + (size_t(1) << 20) - 1) >> 20;
    cparams.fit_margin_free_mib = (uint32_t) std::min<size_t>(UINT32_MAX, keep_mib);
}

static void common_inkling_sync_host_moe_op_offload(
        common_params & params,
        const llama_model_params & mparams,
        llama_context_params & cparams) {
    if (params.op_offload_explicit || params.no_op_offload || params.model.path.empty()) {
        return;
    }
    const std::string arch = common_arch_of_model(params.model.path);
    if (arch != "inkling2" && arch != "inkling2_loop") {
        return;
    }
    for (const auto * tbo = mparams.tensor_buft_overrides; tbo && (tbo->pattern || tbo->buft); ++tbo) {
        if (tbo->pattern &&
                (std::strstr(tbo->pattern, "ffn") != nullptr || std::strstr(tbo->pattern, "exps") != nullptr) &&
                tbo->buft && ggml_backend_buft_is_host(tbo->buft)) {
            params.no_op_offload = true;
            cparams.op_offload = false;
            COM_INF("%s", "Inkling 2 with host MoE experts: disabling op_offload (experts stream/cache cleanly without multi-GiB staging; pass --op-offload explicitly to override)\n");
            return;
        }
    }
}

bool common_fit_probe_single_gpu_replica(const common_params & params_in) {
    if (params_in.model.path.empty() || !common_fit_probe_has_gpu(params_in) ||
            params_in.no_kv_offload || params_in.n_gpu_layers == 0) {
        return false;
    }

    std::lock_guard<std::recursive_mutex> fit_env_lock(common_fit_env_mutex());
    common_fit_env_snapshot env_snap;
    env_snap.save();
    struct env_restore_guard {
        const common_fit_env_snapshot & snap;
        ~env_restore_guard() { snap.restore(); }
    } env_guard { env_snap };
    const common_fit_probe_compute compute_guard;

    common_params p_probe = params_in;
    p_probe.fit_params     = true;
    p_probe.n_cpu_moe_auto = false;
    if (p_probe.tensor_buft_overrides.size() < llama_max_tensor_buft_overrides()) {
        p_probe.tensor_buft_overrides.resize(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
    }
    auto m_probe = common_model_params_to_llama(p_probe);
    auto c_probe = common_context_params_to_llama(p_probe);
    m_probe.tensor_split          = p_probe.tensor_split;
    m_probe.tensor_buft_overrides = p_probe.tensor_buft_overrides.empty() ? nullptr : p_probe.tensor_buft_overrides.data();

    const common_gguf_info probe_info = common_get_gguf_info(p_probe.model.path);
    const uint32_t requested_ctx = c_probe.n_ctx;
    if (c_probe.n_ctx == 0) {
        const uint32_t n_ctx_train = probe_info.n_ctx_train;
        if (n_ctx_train == 0) {
            return false;
        }
        p_probe.n_ctx = n_ctx_train;
        c_probe.n_ctx = n_ctx_train;
        if (!p_probe.kv_gpu_tokens_set && c_probe.n_seq_max > 1 && c_probe.kv_gpu_tokens == 0 &&
                common_has_cuda_qsa_gpu(p_probe) && common_qsa_clock_multi_stream_ok(c_probe, probe_info)) {
            const uint32_t min_tok = common_qsa_clock_min_cells(
                    c_probe.sj_kvarn_sink, c_probe.sj_kvarn_tail, c_probe.sj_kvarn_tail_max, probe_info.indexer_top_k);
            const uint32_t def_tok = std::max<uint32_t>(32768u, min_tok);
            c_probe.kv_gpu_tokens = def_tok;
            p_probe.kv_gpu_tokens = def_tok;
        }
    }
    const uint32_t probe_min_ctx = requested_ctx > 0
        ? requested_ctx
        : std::min<uint32_t>(c_probe.n_ctx, std::max<uint32_t>((uint32_t) std::max<int32_t>(1, p_probe.fit_params_min_ctx), 32768u));

    size_t vram_floor = 0;
    auto fit_targets = common_fit_detect_targets(p_probe, c_probe.n_seq_max, &vram_floor);
    if (!common_fit_apply_mmproj_reserve(p_probe, fit_targets, vram_floor)) {
        return false;
    }

    auto try_probe = [&](int32_t draft_window) -> bool {
        env_snap.restore();
        common_params p_try = p_probe;
        p_try.speculative.draft.attn_window = draft_window;
        llama_model_params m_try = m_probe;
        llama_context_params c_try = c_probe;
        m_try.tensor_split          = p_try.tensor_split;
        m_try.tensor_buft_overrides = p_try.tensor_buft_overrides.empty() ? nullptr : p_try.tensor_buft_overrides.data();

        common_fit_draft_extra_state draft_state;
        const auto * draft_extra = common_fit_build_draft_extra(p_try, /*force_single_parallel_dft=*/false, draft_state);

        common_set_env("LLAMA_MOE_ARENA", "off");
        p_try.moe_cache.mode          = COMMON_MOE_CACHE_MODE_OFF;
        p_try.moe_cache.mode_explicit = true;
        c_try.moe_cache_mode          = LLAMA_MOE_CACHE_MODE_OFF;
        c_try.moe_cache_size          = SIZE_MAX;

        bool probe_margins_verified = false;
        common_fit_moe_placement moe_probe;
        common_params_fit_status status = COMMON_PARAMS_FIT_STATUS_FAILURE;
        try {
            status = common_fit_params(
                p_try.model.get_paths(), &m_try, &c_try,
                p_try.tensor_split, p_try.tensor_buft_overrides.data(),
                &p_try.moe_cache, fit_targets.data(), probe_min_ctx,
                draft_extra, GGML_LOG_LEVEL_ERROR,
                &probe_margins_verified, p_try.card_preset_ctx_default ? c_try.n_ctx : 0, p_try.card_preset_fit_target,
                nullptr, nullptr,
                false, COMMON_FIT_MOE_EXPLICIT, &moe_probe, p_try.kv_gpu_tokens_explicit, p_try.op_offload_explicit);
        } catch (const std::exception &) {
            return false;
        }

        const bool arena_kept_off = common_get_env("LLAMA_MOE_ARENA") == "off";
        const bool no_spill =
            arena_kept_off &&
            m_try.n_gpu_layers == params_in.n_gpu_layers &&
            moe_probe.n_cpu_moe == 0 &&
            !p_try.moe_cache.fit_selected &&
            common_fit_tbo_count(p_try.tensor_buft_overrides) == common_fit_tbo_count(params_in.tensor_buft_overrides);

        return status == COMMON_PARAMS_FIT_STATUS_SUCCESS &&
               probe_margins_verified &&
               no_spill &&
               c_try.n_ctx >= probe_min_ctx;
    };

    if (try_probe(p_probe.speculative.draft.attn_window)) {
        return true;
    }

    const bool spec_mtp = std::find(p_probe.speculative.types.begin(), p_probe.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != p_probe.speculative.types.end() ||
                          std::find(p_probe.speculative.types.begin(), p_probe.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != p_probe.speculative.types.end();
    if (spec_mtp && !p_probe.speculative.has_dft() &&
            (p_probe.speculative.draft.attn_window == 0 || p_probe.speculative.draft.attn_window > 4096) &&
            !p_probe.speculative.draft.attn_window_set) {
        auto lower_env = [](const char * name) {
            std::string v = common_get_env(name);
            std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
            return v;
        };
        auto is_off = [](const std::string & v) { return v == "off" || v == "0" || v == "false" || v == "no"; };
        const bool cap_off = is_off(lower_env("LLAMA_DRAFT_WINDOW_CAP")) || is_off(lower_env("LLAMA_PRESET_MU_WIN0"));
        const int n_slot = c_probe.n_ctx > 0 ? (int) (c_probe.n_ctx / (p_probe.kv_unified ? 1 : std::max(1, p_probe.n_parallel))) : 0;
        if (!cap_off && n_slot > 4096) {
            return try_probe(4096);
        }
    }
    return false;
}

static void common_apply_qwen4_mtp_draft_cap(
        common_params & params,
        const llama_context_params & cparams,
        const common_gguf_info & info,
        bool allow_ladder) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp  = std::find(params.speculative.types.begin(), params.speculative.types.end(),
            COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end() ||
                           std::find(params.speculative.types.begin(), params.speculative.types.end(),
            COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params.speculative.types.end();
    const int np = std::max(1, params.n_parallel);
    const bool small_card_lt16 = common_is_small_card_preset_or_gpu(params);
    const bool card_16g_mu     = !small_card_lt16 && np > 1 && string_starts_with(params.card_preset, "16");
    const bool small_card_budget = small_card_lt16 || card_16g_mu;
    const bool card_ok = params.card_preset.empty() || string_starts_with(params.card_preset, "24") ||
            string_starts_with(params.card_preset, "16qwen4") ||
            (small_card_budget && params.speculative.draft.attn_window == 0);
    if (!card_ok || !spec_mtp || has_draft || params.speculative.draft.attn_window_set ||
            params.speculative.draft.attn_window_max != 0) {
        return;
    }
    auto lower_env = [](const char * name) {
        std::string v = common_get_env(name);
        std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return (char) std::tolower(c); });
        return v;
    };
    auto is_off = [](const std::string & v) { return v == "off" || v == "0" || v == "false" || v == "no"; };
    const std::string cap_env = lower_env("LLAMA_DRAFT_WINDOW_CAP");
    const bool cap_off = is_off(cap_env) || is_off(lower_env("LLAMA_PRESET_MU_WIN0"));
    const uint32_t eff_ctx = cparams.n_ctx > 0 ? cparams.n_ctx : info.n_ctx_train;
    const int n_slot = eff_ctx > 0 ? (int) (eff_ctx / (params.kv_unified ? 1 : np)) : 0;
    // Apply the default drafter KV budget cap on non-DSJ MTP heads (e.g. qwen4exp at -np 1 where arg.cpp
    // left attn_window == 0 because the trunk uses SJ-KVaRN while the QSA MTP drafter uses tq5_0/turbo4).
    // Never assign a window or step-down ladder when SJ-KVaRN drafting is explicitly requested (incompatible).
    if (!cap_off && !params.speculative.draft.sj_kvarn && params.speculative.draft.attn_window == 0 &&
            common_arch_memory_family(info.arch, info.family, info.n_layer, info.n_layer_nextn, info.n_embd) == "qwen4exp" && n_slot > 0) {
        const bool cap_default = cap_env.empty() || cap_env == "on" || cap_env == "true" || cap_env == "yes";
        const int default_cap  = card_16g_mu
                ? std::max(4096, ((65536 / np) / 1024) * 1024)
                : common_default_draft_window_cap(np, small_card_lt16);
        const int cap = cap_default ? default_cap : std::max(0, std::atoi(cap_env.c_str()));
        if (cap > 0 && n_slot > cap) {
            params.speculative.draft.attn_window = cap;
            COM_INF("draft window 0 -> %d (qwen4exp MTP default %s budget cap for -np %d, slot ctx %d; LLAMA_DRAFT_WINDOW_CAP=off keeps 0)\n",
                    cap, small_card_budget ? "small-card" : "24GB+", np, n_slot);
        }
    }
    if (allow_ladder && !cap_off && !params.speculative.draft.sj_kvarn && params.draft_window_ladder.empty() && n_slot > 4096) {
        const int eff_w = params.speculative.draft.attn_window > 0
                ? std::min(params.speculative.draft.attn_window, n_slot) : n_slot;
        for (int w : {65536, 16384, 4096}) {
            if (w < eff_w) {
                params.draft_window_ladder.push_back(w);
            }
        }
    }
}

int32_t common_server_default_slots(const common_params & params, bool legacy) {
    if (params.n_parallel >= 0) {
        return params.n_parallel;
    }
    if (legacy || params.embedding || params.kv_unified_set || !params.slot_ctx.empty() || params.kv_unified_per_slot > 0) {
        return common_params::n_parallel_auto_slots;
    }
    std::string gemma = common_get_env("LLAMA_GEMMA4_ONE_SLOT");
    std::transform(gemma.begin(), gemma.end(), gemma.begin(), [](unsigned char ch) { return (char) std::tolower(ch); });
    if ((gemma == "0" || gemma == "off" || gemma == "false" || gemma == "no") && !params.model.path.empty() &&
            common_arch_model_matches_shape("gemma4", params.model.path)) {
        return common_params::n_parallel_auto_slots;
    }
    return 1;
}

bool common_fit_outcome_clean(const common_fit_outcome & o, uint32_t n_ctx_asked, int32_t ngl_asked, size_t n_tbo_asked) {
    if (!o.success || o.n_gpu_layers != ngl_asked) {
        return false;
    }
    if (o.moe) {
        return true;
    }
    return !(n_ctx_asked > 0 && o.n_ctx < n_ctx_asked) && o.n_tbo <= n_tbo_asked && o.n_cpu_moe == 0;
}

bool common_fit_outcome_better(const common_fit_outcome & a, const common_fit_outcome & b, uint32_t n_ctx_asked) {
    if (!a.success) {
        return false;
    }
    if (!b.success) {
        return true;
    }
    const auto ngl = [](int32_t n) { return n < 0 ? INT32_MAX : n; };
    if (ngl(a.n_gpu_layers) > ngl(b.n_gpu_layers)) {
        return true;
    }
    if (a.moe || b.moe) {
        return false;
    }
    return (n_ctx_asked > 0 && std::min(a.n_ctx, n_ctx_asked) > b.n_ctx) || a.n_tbo < b.n_tbo || a.n_cpu_moe < b.n_cpu_moe;
}

uint32_t common_fit_slots_ctx(uint32_t n_had, int64_t over_had, uint32_t n_min, uint32_t align, const std::function<int64_t(uint32_t)> & over) {
    n_min = (n_min + align - 1)/align*align;
    if (over_had <= 0 || n_min >= n_had) {
        return 0;
    }
    uint32_t lo = n_min, hi = n_had;
    int64_t over_lo = over(lo), over_hi = over_had;
    if (over_lo > 0) {
        return 0;
    }
    int none = 0;
    for (int i = 0; i < 4; ++i) { // the need grows almost evenly with the context
        none += over_hi == INT64_MAX;
        const double part = none == 0 ? (double) -over_lo/((double) over_hi - (double) over_lo) : none == 1 ? 0.875 : 0.5;
        const uint32_t n  = (lo + (uint32_t) (part*(hi - lo)))/align*align;
        if (n <= lo + lo/32) {
            break;
        }
        const int64_t o = over(n);
        (o <= 0 ? lo : hi) = n;
        (o <= 0 ? over_lo : over_hi) = o;
    }
    return lo;
}

int64_t common_fit_cells_lack(const common_fit_outcome & o, uint32_t cells) {
    if (!o.success || o.n_ctx == 0) {
        return INT64_MAX;
    }
    return int64_t(double(o.kv_grow) * std::min(cells, o.n_ctx) / o.n_ctx) - o.left;
}

int64_t common_fit_whole_lack(const common_fit_outcome & o) {
    return o.success && o.n_ctx > 0 ? o.kv_over + int64_t(LLAMA_LATE_DRIVER_BYTES) : INT64_MAX;
}

uint32_t common_fit_cells_ctx_min(size_t gpu_total_mib, uint32_t n_ctx_train, uint32_t align) {
    uint32_t n = gpu_total_mib == 0 || gpu_total_mib >= 15616 ? 262144 : gpu_total_mib < 9472 ? 204800 : 250112; // classes as in common_fit_ctx_floor
    align = std::max<uint32_t>(1, align);
    n = (n + align - 1)/align*align;
    return n_ctx_train > 0 && n > n_ctx_train ? std::max<uint32_t>(1, n_ctx_train/align)*align : n;
}

uint32_t common_fit_cells_ctx_most(size_t gpu_total_mib, uint32_t n_had, bool map) {
    return map && gpu_total_mib > 0 && gpu_total_mib < 15616 ? std::min(n_had, COMMON_FIT_CELLS_CTX_MAP) : n_had;
}

uint32_t common_fit_cells_ctx(uint32_t n_had, uint32_t n_min, uint32_t n_most, uint32_t align, const std::function<int64_t(uint32_t)> & lack) {
    const uint32_t hi   = n_had <= n_most ? n_had : std::min(n_had, std::max(n_min, n_most/align*align)); // n_had itself is never rounded
    const int64_t  over = lack(hi);
    if (over <= 0 || n_min >= hi) {
        return hi;
    }
    const uint32_t n = common_fit_slots_ctx(hi, over, n_min, align, lack);
    return n > 0 ? n : n_min; // not enough at the smallest context either: it still leaves the most
}

std::vector<common_fit_drafter_rung> common_fit_drafter_rungs(bool ub_over_512, bool replay) {
    std::vector<common_fit_drafter_rung> rungs;
    if (ub_over_512) {
        rungs.push_back(COMMON_FIT_RUNG_UBATCH);
    }
    if (replay) {
        rungs.push_back(COMMON_FIT_RUNG_REPLAY);
    }
    rungs.push_back(COMMON_FIT_RUNG_DROP);
    return rungs;
}

common_fit_drafter_choice common_fit_drafter_ladder(const common_fit_outcome & first, uint32_t n_ctx_asked,
        int32_t ngl_asked, size_t n_tbo_asked, const std::vector<common_fit_drafter_rung> & rungs,
        const std::function<common_fit_outcome(common_fit_drafter_rung)> & fit) {
    if (common_fit_outcome_clean(first, n_ctx_asked, ngl_asked, n_tbo_asked)) {
        return COMMON_FIT_DRAFTER_KEPT;
    }
    for (const auto rung : rungs) {
        const common_fit_outcome o = fit(rung);
        if (rung == COMMON_FIT_RUNG_DROP) {
            // when the model does not fit either way, the drafter goes only if that keeps more on the card
            return common_fit_outcome_better(o, first, n_ctx_asked) ? COMMON_FIT_DRAFTER_DROPPED : COMMON_FIT_DRAFTER_KEPT_NO_GAIN;
        }
        if (common_fit_outcome_clean(o, n_ctx_asked, ngl_asked, n_tbo_asked)) {
            return rung == COMMON_FIT_RUNG_REPLAY ? COMMON_FIT_DRAFTER_KEPT_REPLAY : COMMON_FIT_DRAFTER_KEPT_UBATCH;
        }
    }
    return COMMON_FIT_DRAFTER_KEPT_NO_GAIN;
}

// draft_needs_host: the last fit of the pass did not take a placement that fits only with the model's own draft layer in host RAM
static void common_fit_apply_pass(common_params & params, llama_model_params & mparams, llama_context_params & cparams, bool * verify_compact_fit_safe,
        size_t * verified_free_min_out, bool * auto_dflash2_fit_ok_out, bool * force_moe_arena_off_out,
        common_fit_outcome * outcome_out, int64_t * no_host_room_ctx, bool & draft_needs_host) {
    if (force_moe_arena_off_out != nullptr) {
        *force_moe_arena_off_out = false;
    }
    if (outcome_out != nullptr) {
        *outcome_out = {};
    }
    if (verified_free_min_out != nullptr) {
        *verified_free_min_out = 0; // 0 = the fit did not verify a margin (no headroom known)
    }
    if (auto_dflash2_fit_ok_out != nullptr) {
        *auto_dflash2_fit_ok_out = false;
    }
    bool verify_compact_fit_safe_local = false;
    if (verify_compact_fit_safe == nullptr) {
        verify_compact_fit_safe = &verify_compact_fit_safe_local;
    }
    *verify_compact_fit_safe = false;

    // --n-cpu-moe auto (#224): let the fit place the layers (whole layers on the GPU front to back, the routed experts
    // of the remaining layers in the CPU) instead of the user's -ngl, and without the MoE-cache placement candidate,
    // so spare VRAM holds resident expert layers rather than a hot-expert cache
    bool ncmoe_auto = params.n_cpu_moe_auto;
    auto ncmoe_all_cpu = [&]() {
        // fallback = --cpu-moe with the user's -ngl
        params.tensor_buft_overrides[0] = llm_ffn_exps_cpu_override();
        params.tensor_buft_overrides[1] = {nullptr, nullptr};
        mparams.n_gpu_layers          = params.n_gpu_layers;
        mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
        if (mparams.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
            common_set_env("LLAMA_MOE_ARENA", "off");
            cparams.moe_cache_mode = LLAMA_MOE_CACHE_MODE_OFF;
            cparams.moe_cache_size = SIZE_MAX;
            params.moe_cache.mode = COMMON_MOE_CACHE_MODE_OFF;
            params.moe_cache.mode_explicit = true;
            params.moe_cache.fit_selected = false;
        }
    };
    if (ncmoe_auto) {
        if (params.n_cpu_moe_set || (!params.tensor_buft_overrides.empty() && params.tensor_buft_overrides[0].pattern != nullptr)) {
            throw std::invalid_argument("--n-cpu-moe auto cannot be combined with -ot/--cpu-moe/--n-cpu-moe N");
        }
        if (params.tensor_buft_overrides.size() < 2) {
            params.tensor_buft_overrides.resize(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
            mparams.tensor_buft_overrides = nullptr;
        }
        if (params.kv_stream_arena_mib != 0) {
            COM_WRN("%s", "--n-cpu-moe auto needs the device-memory fit, which a shared KV/compute arena disables: keeping all experts in the CPU\n");
            ncmoe_all_cpu();
            ncmoe_auto = false;
        } else {
            if (params.n_gpu_layers != -1) {
                COM_INF("--n-cpu-moe auto: -ngl %d is replaced by the fitted layer count\n", params.n_gpu_layers);
            }
            mparams.n_gpu_layers = -1;
        }
    }

    if (params.fit_params && !common_params_should_fit_device_memory(params)) {
        COM_INF("%s", "skipping device-memory auto-fit because a shared KV/compute arena is explicitly configured\n");
    }
    if (common_params_should_fit_device_memory(params) || ncmoe_auto) {
        if (params.tensor_buft_overrides.size() < llama_max_tensor_buft_overrides()) {
            params.tensor_buft_overrides.resize(llama_max_tensor_buft_overrides(), {nullptr, nullptr});
            mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
        }
        size_t vram_floor = 0;
        auto fit_targets = common_fit_detect_targets(params, cparams.n_seq_max, &vram_floor);
        // LSA resident auto sizing (opt-in) keeps the same free margin as an explicit --fit-target; it reads its config
        // once, so set this before the fit's memory-check context. An explicit LLAMA_LSA_RESIDENT_MARGIN_MIB wins.
        if (params.fit_params_target_explicit && common_get_env("LLAMA_LSA_RESIDENT") == "auto" &&
                std::getenv("LLAMA_LSA_RESIDENT_MARGIN_MIB") == nullptr && !fit_targets.empty()) {
            const size_t n_gpu = std::min(common_fit_active_gpu_count(params), fit_targets.size());
            const size_t m = *std::max_element(fit_targets.begin(), fit_targets.begin() + n_gpu);
            common_set_env("LLAMA_LSA_RESIDENT_MARGIN_MIB", std::to_string(m >> 20));
            common_set_env("LLAMA_LSA_RESIDENT_MARGIN_FROM", "--fit-target");
        }
        // the same for a cache whose old cells go to host memory (--kv-tier): it fills the card down to its own reserve.
        // The values go to the cards in the order in which the model takes them. With one server per card each has its own
        // fit: it sets its own card and leaves the others.
        const size_t count_keep = common_fit_count_keep(params, vram_floor);
        if (!params.fit_params_target_explicit && count_keep == 0) {
            if (!common_fit_screen_line_on()) { // else common_fit_detect_floor() has set the cards of this model
                llama_kv_tier_set_keep_free(nullptr, 0);
            }
        } else {
            std::vector<ggml_backend_dev_t> cards;
            for (ggml_backend_dev_t dev : params.devices) {
                if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    cards.push_back(dev);
                }
            }
            for (size_t i = 0; params.devices.empty() && i < ggml_backend_dev_count(); ++i) {
                if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    cards.push_back(ggml_backend_dev_get(i));
                }
            }
            if (params.split_mode == LLAMA_SPLIT_MODE_NONE && params.main_gpu >= 0 && (size_t) params.main_gpu < cards.size()) {
                cards = { cards[params.main_gpu] };
            }
            for (size_t i = 0; i < std::min(cards.size(), fit_targets.size()); ++i) {
                llama_kv_tier_set_keep_free(cards[i], count_keep > 0 ? count_keep : fit_targets[i]);
            }
        }
        COM_TRC("%s", "fitting params to device memory ...\n");
        COM_TRC("%s", "(for bugs during this step try to reproduce them with -fit off, or provide --verbose logs if the bug only occurs with -fit on)\n");
        common_draft_kv_q8_before_spill(params, mparams, cparams);
        // Snapshot the pre-fit state before any temporary fit mutations so failed-fit rollback is exact.
        const llama_model_params mparams_before = mparams;
        llama_context_params cparams_before = cparams; // n_ubatch: the SWA reserve step below may lower it
        const std::vector<float> tensor_split_before(
                params.tensor_split, params.tensor_split + llama_max_devices());
        const std::vector<llama_model_tensor_buft_override> tbo_before =
            params.tensor_buft_overrides;
        const common_moe_cache_params moe_cache_before = params.moe_cache;
        const uint32_t params_kvgpu_before = params.kv_gpu_tokens;
        const common_gguf_info kvgpu_info = params.model.path.empty() ? common_gguf_info{} : common_get_gguf_info(params.model.path);
        // Multi-slot (-np > 1) with omitted -c (n_ctx == 0) starts with kv_gpu_tokens == 0 before fit resolves n_ctx;
        // restore CLOCK default before fitting any QSA CLOCK-capable model on CUDA so KVGPU decides full-GPU vs CLOCK once n_ctx is known.
        if (!params.kv_gpu_tokens_set && cparams.n_seq_max > 1 && cparams.kv_gpu_tokens == 0 && cparams.n_ctx == 0 &&
                common_has_cuda_qsa_gpu(params)) {
            if (common_qsa_clock_multi_stream_ok(cparams, kvgpu_info)) {
                const uint32_t min_tok = common_qsa_clock_min_cells(
                        cparams.sj_kvarn_sink, cparams.sj_kvarn_tail, cparams.sj_kvarn_tail_max, kvgpu_info.indexer_top_k);
                const uint32_t def_tok = std::max<uint32_t>(32768u, min_tok);
                cparams.kv_gpu_tokens = def_tok;
                params.kv_gpu_tokens  = def_tok;
            }
        }

        // the draft context is created from the same base params and follows the main context, fit both together
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp  = std::find(params.speculative.types.begin(), params.speculative.types.end(),
            COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end() ||
                               std::find(params.speculative.types.begin(), params.speculative.types.end(),
            COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params.speculative.types.end();

        bool fit_margins_verified = false;
        size_t verified_free_min = 0;
        size_t verified_full_kv_past_margin = 0;
        size_t extra_device_bytes = 0;
        std::vector<std::pair<std::string, size_t>> extra_device_bytes_by_name;
        common_fit_moe_placement moe_placement;
        const auto moe_mode = ncmoe_auto ? COMMON_FIT_MOE_AUTO :
            params.n_cpu_moe_set ? COMMON_FIT_MOE_EXPLICIT : COMMON_FIT_MOE_DEFAULT;
        const bool elastic_keep_env_user_set = !common_get_env("LLAMA_ELASTIC_KV_KEEP_MIB").empty();
        // fork (MULTI08-WIN0 default): one fit run = the draft cparams from the current params + common_fit_params
        auto run_fit = [&](bool allow_kv_share_stepdown, bool skip_partial_moe = false) -> common_params_fit_status {
            fit_margins_verified = false;
            verified_free_min = 0;
            verified_full_kv_past_margin = 0;
            extra_device_bytes = 0;
            extra_device_bytes_by_name.clear();
            common_fit_draft_extra_state draft_state;
            const auto * draft_extra = common_fit_build_draft_extra(params, /*force_single_parallel_dft=*/false, draft_state);

            const common_params_fit_status status = common_fit_params(
                params.model.get_paths(), &mparams, &cparams,
                params.tensor_split,
                params.tensor_buft_overrides.data(),
                // fork (INKSMALL2): *ink presets cache experts in llama_moe_cache (sized after the fit from what it leaves
                // free); the provider pool allocates nothing there, so its 1 GiB minimum must not fail the 8 GB boot fit.
                // 24ink keeps every expert on the GPU and takes the default path. Small *qwen4 presets pass &params.moe_cache
                // so try_partial cannot disable llama_moe_cache (fit.cpp skips the provider floor unless binding).
                (string_ends_with(params.card_preset, "ink") && params.card_preset != "24ink")
                    ? nullptr : &params.moe_cache,
                fit_targets.data(),
                params.fit_params_min_ctx,
                draft_extra,
                params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR,
                &fit_margins_verified, params.card_preset_ctx_default ? cparams.n_ctx : 0, params.card_preset_fit_target,
                &verified_free_min, draft_state.active ? &extra_device_bytes : nullptr,
                allow_kv_share_stepdown, skip_partial_moe ? COMMON_FIT_MOE_EXPLICIT : moe_mode, &moe_placement, params.kv_gpu_tokens_explicit, params.op_offload_explicit,
                &verified_full_kv_past_margin, draft_state.active ? &extra_device_bytes_by_name : nullptr);
            draft_needs_host = common_fit_draft_needs_host();
            return status;
        };
        // fork (KVGPU, COORD 12-04): Qwen4 with SJ-KVaRN 4/4 QSA KV. The default --kv-gpu-tokens 32768 seals older QSA cells
        // into pinned host RAM even when the whole body fits on the card; decode attention then reads host pages in the
        // generic flash-attn kernel (HOME 3090 Ti, UD-IQ4_XS, 100K: 98.4 tok/s vs 141.8 with every cell on the card). Unless
        // --kv-gpu-tokens is given: fit as before (32768), then fit again with every cell on the card (main and MTP context)
        // and keep that only when its outcome equals the 32768 one: success with the margin proved, same context, GPU
        // layers, expert overrides, partial placement count, arena and MoE cache choice. Otherwise the 32768 fit is redone.
        // Only with a context size given and without --n-cpu-moe auto. LLAMA_KVGPU_AUTO=0 = old behaviour (32768 always).
        // The DRAFTCAP ladder below keeps the choice made here.
        // fork (ELASTICMEM): a fit may step the shared KV pool boot share down (LLAMA_ELASTIC_KV_MU_PCT) instead of the context;
        // the pre-fit value is restored with the rest of the pre-fit state and the share is part of the KVGPU outcome compare
        common_apply_qwen4_mtp_draft_cap(params, cparams, kvgpu_info, /*allow_ladder=*/true);
        const bool has_draft_ladder = !params.draft_window_ladder.empty() && (has_draft || spec_mtp);
        const char * kvgpu_env = std::getenv("LLAMA_KVGPU_AUTO");
        const bool kvgpu_clock_ok = cparams.n_seq_max <= 1 || common_qsa_clock_multi_stream_ok(cparams, kvgpu_info);
        const bool kvgpu_eligible_base = !params.kv_gpu_tokens_set && cparams.kv_gpu_tokens > 0 && !ncmoe_auto &&
            cparams.sj_kvarn_bits_k == 4 && cparams.sj_kvarn_bits_v == 4 &&
            (cparams.sj_kvarn_body_type == GGML_TYPE_F32 || cparams.sj_kvarn_body_type == GGML_TYPE_COUNT) &&
            !(kvgpu_env && kvgpu_env[0] == '0') &&
            common_gguf_qsa_clock_capable(kvgpu_info) &&
            kvgpu_clock_ok;
        const uint32_t kvgpu_default = cparams.kv_gpu_tokens;
        uint32_t kvgpu_keep = kvgpu_default;
        bool kvgpu_no_host_experts = true;
        const std::string arena_env_before = common_get_env("LLAMA_MOE_ARENA");
        const std::string mu_pct_before    = common_get_env("LLAMA_ELASTIC_KV_MU_PCT");
        uint32_t  sj_keep_tail_max = cparams_before.sj_kvarn_tail_max;
        ggml_type sj_keep_sink     = cparams_before.sj_kvarn_sink_type;
        auto restore_prefit = [&]() {
            mparams = mparams_before;
            cparams = cparams_before;
            cparams.sj_kvarn_tail_max  = sj_keep_tail_max;
            cparams.sj_kvarn_sink_type = sj_keep_sink;
            params.kv_gpu_tokens = params_kvgpu_before;
            std::copy(tensor_split_before.begin(), tensor_split_before.end(), params.tensor_split);
            params.tensor_buft_overrides = tbo_before;
            params.moe_cache = moe_cache_before;
            mparams.tensor_split = params.tensor_split;
            mparams.tensor_buft_overrides = params.tensor_buft_overrides.empty()
                ? nullptr : params.tensor_buft_overrides.data();
            if (common_get_env("LLAMA_MOE_ARENA") != arena_env_before) {
                common_set_env("LLAMA_MOE_ARENA", arena_env_before);
            }
            common_set_env("LLAMA_ELASTIC_KV_MU_PCT", mu_pct_before); // the fit's KV pool share step-down sets it
        };
        bool allow_kv_share = !has_draft_ladder;
        llama_kv_tier_set_fit_short(false);
        common_params_fit_status fit_status = run_fit(allow_kv_share);
        // SJ-KVaRN v1 VRAM cap safety ladder: if the larger default warm ceiling (8192) or F16 sink prevents
        // proving the hard VRAM margin at the requested context / GPU layers, step down non-explicit headroom
        // (tail_max 8192 -> 4864 -> sink staging) before shrinking context or spilling layers.
        if (cparams_before.sj_kvarn_bits_k > 0 && cparams_before.sj_kvarn_bits_v > 0 &&
                cparams_before.sj_kvarn_staging_type == GGML_TYPE_Q8_0) {
            auto sj1_fits = [&]() {
                return fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && fit_margins_verified &&
                    (cparams_before.n_ctx == 0 || cparams.n_ctx >= cparams_before.n_ctx) &&
                    mparams.n_gpu_layers == mparams_before.n_gpu_layers;
            };
            const bool sink_user_set = !params.sj_kvarn_tail_from_preset && params.sj_kvarn_sink_type_set;
            const bool can_step_tail = !params.sj_kvarn_tail_max_set && sj_keep_tail_max > 4864u && 4864u >= cparams_before.sj_kvarn_tail;
            const bool can_step_sink = !sink_user_set && sj_keep_sink == GGML_TYPE_F16;
            if (!sj1_fits() && (can_step_tail || can_step_sink)) {
                struct sj1_step { uint32_t tmax; ggml_type stype; const char * label; };
                std::vector<sj1_step> steps;
                uint32_t cur_tmax = sj_keep_tail_max;
                ggml_type cur_snk = sj_keep_sink;
                if (can_step_tail) {
                    cur_tmax = std::max<uint32_t>(4864u, cparams_before.sj_kvarn_tail);
                    steps.push_back({cur_tmax, cur_snk, "tail_max 8192 -> 4864"});
                }
                if (can_step_sink) {
                    cur_snk = GGML_TYPE_COUNT;
                    steps.push_back({cur_tmax, cur_snk, "sink f16 -> staging"});
                }
                for (const auto & st : steps) {
                    sj_keep_tail_max = st.tmax;
                    sj_keep_sink     = st.stype;
                    restore_prefit();
                    fit_status = run_fit(allow_kv_share);
                    COM_INF("SJ-KVaRN fit step-down: %s (fit=%d verified=%d ctx=%u)\n",
                            st.label, (int) fit_status, (int) fit_margins_verified, cparams.n_ctx);
                    if (sj1_fits()) {
                        break;
                    }
                }
            }
        }
        // fork (SWAFIT): a sliding-window cache holds window + ubatch cells per sequence, so the auto ub ceiling can push
        // layers to the CPU. Layers come first: with layers spilled, take the largest ceiling that keeps as many as 512 rows.
        if (params.n_ubatch_auto && kvgpu_info.n_swa > 0 && cparams.n_ubatch > 512 &&
                fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && mparams.n_gpu_layers != mparams_before.n_gpu_layers) {
            const uint32_t ub_max = cparams.n_ubatch;
            const auto layers_at = [&](uint32_t ub) -> int64_t {
                restore_prefit();
                cparams.n_ubatch = ub;
                fit_status = run_fit(allow_kv_share);
                if (fit_status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
                    return -1;
                }
                return mparams.n_gpu_layers == mparams_before.n_gpu_layers ? INT32_MAX : mparams.n_gpu_layers;
            };
            const int64_t layers_max = mparams.n_gpu_layers;
            const uint32_t ub = common_fit_swa_ubatch(ub_max, layers_max, layers_at);
            restore_prefit();
            cparams.n_ubatch = ub;
            fit_status = run_fit(allow_kv_share);
            if (ub < ub_max) {
                cparams_before.n_ubatch = ub;
                params.n_ubatch         = ub;
                // an untouched layer count (-1, the default) means that every layer stays
                const std::string kept = mparams.n_gpu_layers == mparams_before.n_gpu_layers && mparams.n_gpu_layers < 0 ?
                        "all" : std::to_string(mparams.n_gpu_layers);
                COM_INF("fit: sliding-window cache: ub ceiling %u -> %u so that %s layers stay on the GPU instead of %d "
                        "(-ub N keeps a ceiling of your choice)\n", ub_max, ub, kept.c_str(), (int) layers_max);
            }
        }
        // fork (SWAUSERS): the same cache with several slots: an auto ub ceiling over 2048 stays only when it costs less than a
        // quarter of the context per slot (gemma-4-31B-it-IQ4_XS, 3 slots, 3090 Ti: 4,096 tokens a slot at 4096 rows, 24,832
        // at 2048). Only without -c and -ub; one slot is untouched. LLAMA_FIT_SWA_USERS=0 = off.
        const char * swa_users_env = std::getenv("LLAMA_FIT_SWA_USERS");
        const bool swa_users_on = swa_users_env && swa_users_env[0] ? atoi(swa_users_env) != 0 : !ggml_defaults_legacy();
        constexpr uint32_t swa_users_ub = 2048;
        if (swa_users_on && params.n_ubatch_auto && kvgpu_info.n_swa > 0 && cparams.n_seq_max > 1 && cparams.n_ubatch > swa_users_ub &&
                cparams_before.n_ctx == 0 && fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && mparams.n_gpu_layers == mparams_before.n_gpu_layers) {
            const uint32_t n_div    = cparams.kv_unified ? 1 : cparams.n_seq_max; // caches the context is split over
            const uint32_t ub_high  = cparams.n_ubatch;
            const uint32_t ctx_high = cparams.n_ctx/n_div;
            if (kvgpu_info.n_ctx_train == 0 || ctx_high < kvgpu_info.n_ctx_train) { // else nothing to win
                restore_prefit();
                cparams.n_ubatch = swa_users_ub;
                fit_status = run_fit(allow_kv_share);
                const bool     ok      = fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && mparams.n_gpu_layers == mparams_before.n_gpu_layers;
                const uint32_t ctx_low = ok ? cparams.n_ctx/n_div : 0;
                const bool     keep    = common_fit_swa_keep_ubatch(cparams.n_seq_max, ctx_high, ctx_low,
                        kvgpu_info.n_ctx_train > 0 ? kvgpu_info.n_ctx_train : UINT32_MAX, cparams.kv_unified);
                if (keep) {
                    restore_prefit();
                    fit_status = run_fit(allow_kv_share);
                } else {
                    cparams_before.n_ubatch = swa_users_ub;
                    params.n_ubatch         = swa_users_ub;
                }
                COM_INF("fit: sliding-window cache, %u slots: ub ceiling %u%s: %u tokens per slot at %u rows, %u at %u rows "
                        "(-ub N keeps a ceiling of your choice, LLAMA_FIT_SWA_USERS=0 = always %u)\n", cparams.n_seq_max, ub_high,
                        keep ? " kept" : " -> 2048", ctx_high, ub_high, ctx_low, swa_users_ub, ub_high);
            }
        }
        // fork (DRAFTCAP, Jake 12-04): the default draft window cap (arg.cpp) may make the draft KV larger than the old
        // window. Keep it only when the fit with that draft KV still proves the margin at the same context and GPU layers;
        // otherwise step down the ladder (pre-fit state restored, fit rerun each time) and say why. Last step = old window.
        // It also keeps the larger window only without moving more experts to the CPU.
        // Run DRAFTCAP before KVGPU auto-sizing so QSA KV sees the settled draft window and host-expert placement.
        if (has_draft_ladder) {
            const std::vector<int32_t> ladder = params.draft_window_ladder;
            params.draft_window_ladder.clear();
            auto fits = [&]() {
                return fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && fit_margins_verified &&
                    cparams.n_ctx >= cparams_before.n_ctx && mparams.n_gpu_layers == mparams_before.n_gpu_layers;
            };
            auto fit_window = [&](int32_t w, bool allow_kv_share_stepdown = false) {
                restore_prefit();
                cparams.kv_gpu_tokens = kvgpu_keep;
                params.kv_gpu_tokens  = kvgpu_keep;
                params.speculative.draft.attn_window = w;
                allow_kv_share = allow_kv_share_stepdown;
                fit_status = run_fit(allow_kv_share);
            };
            uint32_t cpu_moe_limit = UINT32_MAX;
            bool need_arena_off = false;
            bool checked_old_window = false;
            // without experts there is no placement to compare: the two extra fits only delay the start
            const bool dense_model = !kvgpu_info.arch.empty() && kvgpu_info.n_expert == 0 &&
                !moe_placement.has_moe_experts && moe_placement.n_cpu_moe == 0 && !params.moe_cache.fit_selected;
            for (size_t i = 0; i <= ladder.size(); i++) {
                if (fit_status == COMMON_PARAMS_FIT_STATUS_ERROR) {
                    break;
                }
                const int32_t w = params.speculative.draft.attn_window;
                if (!checked_old_window && i < ladder.size() && fits() && !dense_model &&
                        (moe_placement.n_cpu_moe > 0 || params.moe_cache.fit_selected ||
                         (arena_env_before.empty() && common_get_env("LLAMA_MOE_ARENA") != "off"))) {
                    checked_old_window = true;
                    const uint32_t n_ctx = cparams.n_ctx;
                    fit_window(ladder.back());
                    if (fits() && cparams.n_ctx == n_ctx && !params.moe_cache.fit_selected &&
                            common_get_env("LLAMA_MOE_ARENA") == "off") {
                        cpu_moe_limit  = moe_placement.n_cpu_moe;
                        need_arena_off = true;
                    }
                    fit_window(w);
                }
                const bool keeps_experts = (cpu_moe_limit == UINT32_MAX && !need_arena_off) ||
                    (moe_placement.n_cpu_moe <= cpu_moe_limit && !params.moe_cache.fit_selected &&
                     common_get_env("LLAMA_MOE_ARENA") == "off");
                if (fits() && (keeps_experts || i == ladder.size())) {
                    COM_INF("draft window %d fits (ctx %u kept, margin verified)\n", w, cparams.n_ctx);
                    break;
                }
                if (i == ladder.size() && fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && fit_margins_verified &&
                        mparams.n_gpu_layers == mparams_before.n_gpu_layers && cparams.n_ctx < cparams_before.n_ctx) {
                    // fork (KVMU27): the context was lowered to what the whole shared KV pool holds (fit.cpp says why)
                    COM_INF("draft window %d fits (ctx %u -> %u, margin verified)\n", w, cparams_before.n_ctx, cparams.n_ctx);
                    break;
                }
                if (i == ladder.size()) {
                    COM_WRN("draft window %d: the fit still does not prove the margin (this is the old window)\n", w);
                    break;
                }
                COM_WRN("draft window %d does not fit (fit %s, margin %s, ctx %u -> %u, gpu layers %d -> %d, CPU expert placement %s); "
                        "stepping down to draft window %d\n", w,
                        fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS ? "ok" : "failed",
                        fit_margins_verified ? "verified" : "not verified", cparams_before.n_ctx, cparams.n_ctx,
                        mparams_before.n_gpu_layers, mparams.n_gpu_layers, keeps_experts ? "kept" : "requires more host experts", ladder[i]);
                const std::string old_flag = " --spec-draft-window " + std::to_string(w);
                const size_t pos = params.card_preset_flags.find(old_flag);
                if (pos != std::string::npos) {
                    params.card_preset_flags.replace(pos, old_flag.size(), " --spec-draft-window " + std::to_string(ladder[i]));
                }
                // fork (ELASTICMEM): allow KV pool boot-share step-down once the draft window reaches its floor
                fit_window(ladder[i], i + 1 == ladder.size());
            }
        }
        // A context given with -c that just does not fit: --kv-tier auto counts a fixed amount beside the cache, the fit the
        // real buffers and its margin. Between the two the cache stayed whole and layers went to the CPU, or the start failed.
        // Old cells in host memory cost far less than layers there. LLAMA_KV_TIER_FIT=0 = as before.
        // -c 0 asks for the full context of the model for each slot; without -c the fit takes a smaller context instead.
        const bool ctx_full  = cparams_before.n_ctx == 0 && (uint32_t) params.fit_params_min_ctx == UINT32_MAX;
        const bool ctx_given = ctx_full || (cparams_before.n_ctx > 0 && !params.card_preset_ctx_default);
        if (ctx_given && cparams.sj_kvarn_bits_k > 0 && cparams.sj_kvarn_bits_v > 0 && common_get_env("LLAMA_KV_TIER_FIT") != "0" &&
                (fit_status != COMMON_PARAMS_FIT_STATUS_SUCCESS || mparams.n_gpu_layers != mparams_before.n_gpu_layers)) {
            const uint32_t kv_gpu_tokens = params.kv_gpu_tokens;
            const uint32_t  tail_max = sj_keep_tail_max;
            const ggml_type sink     = sj_keep_sink;
            const auto whole = [&]() {
                return fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && fit_margins_verified && cparams.n_ctx >= cparams_before.n_ctx &&
                    mparams.n_gpu_layers == mparams_before.n_gpu_layers;
            };
            const auto fit_again = [&](bool move_cells, bool first_tail) {
                llama_kv_tier_set_fit_short(move_cells);
                // the tail and sink were made smaller for a cache that stays whole
                sj_keep_tail_max = first_tail ? cparams_before.sj_kvarn_tail_max  : tail_max;
                sj_keep_sink     = first_tail ? cparams_before.sj_kvarn_sink_type : sink;
                restore_prefit();
                cparams.kv_gpu_tokens = kv_gpu_tokens;
                params.kv_gpu_tokens  = kv_gpu_tokens;
                fit_status = run_fit(allow_kv_share);
            };
            // The whole cache on the card at a smaller prompt batch beats cells in host memory. Each batch size starts from the
            // first tail and sink, and takes the smaller ones of the fit above only where those do not fit.
            const uint32_t ub_max = cparams_before.n_ubatch;
            bool refit = false; // the last fit is not the one to go back to
            if (!whole() && params.n_ubatch_auto && ub_max > 512) {
                refit = true;
                const auto whole_at = [&](uint32_t n) -> int64_t {
                    cparams_before.n_ubatch = n;
                    fit_again(false, true);
                    if (!whole() && (tail_max != cparams_before.sj_kvarn_tail_max || sink != cparams_before.sj_kvarn_sink_type)) {
                        fit_again(false, false);
                    }
                    return whole() ? INT32_MAX : -1;
                };
                const uint32_t ub = common_fit_swa_ubatch(ub_max, -1, whole_at);
                cparams_before.n_ubatch = ub;
                if (ub < ub_max) {
                    whole_at(ub);
                    params.n_ubatch = ub;
                    COM_INF("fit: ub ceiling %u -> %u so that the whole KV cache stays on the GPU (-ub N keeps a ceiling of your choice)\n", ub_max, ub);
                }
            }
            // An earlier fit of this start was refused at this context. The cells that would move are the same at every prompt
            // batch, except in a sliding-window cache, which holds the batch, too. With experts the free host memory depends on
            // how many of them the fit leaves there.
            const bool said = no_host_room_ctx != nullptr && *no_host_room_ctx == (int64_t) cparams_before.n_ctx;
            if (!whole() && !(said && kvgpu_info.n_swa == 0 && kvgpu_info.n_expert == 0)) {
                llama_kv_tier_set_host_short(0, 0);
                fit_again(true, true);
                refit = true;
            }
            if (whole() && !llama_kv_tier_fit_short()) {
                // a smaller batch was enough
            } else if (whole()) {
                COM_INF("fit: the whole KV cache at ctx %u leaves no room for all layers on the GPU: the oldest cells go to host "
                        "memory once the card is full (a smaller -c keeps all on the GPU)\n", cparams.n_ctx);
            } else {
                int64_t need = 0, have = 0;
                llama_kv_tier_get_host_short(&need, &have);
                if (need > 0 && no_host_room_ctx != nullptr) {
                    *no_host_room_ctx = cparams_before.n_ctx;
                }
                if (need > 0 && !said) {
                    COM_WRN("fit: the KV cache at ctx %u does not fit on the GPU beside all layers, and its oldest cells cannot go to host "
                            "memory: they need %.1f GiB there, %.1f GiB may be used. A smaller -c keeps all layers on the GPU\n",
                            cparams_before.n_ctx, need / 1073741824.0, std::max<int64_t>(0, have) / 1073741824.0);
                }
                if (refit) {
                    fit_again(false, false);
                }
            }
        }
        const bool kvgpu_try = kvgpu_eligible_base && cparams.n_ctx > 0;
        if (kvgpu_try && fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && fit_margins_verified) {
            struct fit_outcome {
                uint32_t n_ctx; int32_t ngl; size_t n_tbo; uint32_t n_cpu_moe; bool cache_selected; int cache_mode; std::string arena; std::string mu_pct;
                std::vector<float> split;
                bool operator==(const fit_outcome & o) const {
                    return n_ctx == o.n_ctx && ngl == o.ngl && n_tbo == o.n_tbo && n_cpu_moe == o.n_cpu_moe && cache_selected == o.cache_selected &&
                        cache_mode == o.cache_mode && arena == o.arena && mu_pct == o.mu_pct && split == o.split;
                }
            };
            auto outcome = [&]() {
                fit_outcome o = { cparams.n_ctx, mparams.n_gpu_layers, 0, moe_placement.n_cpu_moe, params.moe_cache.fit_selected,
                    (int) params.moe_cache.mode, common_get_env("LLAMA_MOE_ARENA"), common_get_env("LLAMA_ELASTIC_KV_MU_PCT"),
                    std::vector<float>(params.tensor_split, params.tensor_split + llama_max_devices()) };
                for (const auto & t : params.tensor_buft_overrides) { if (t.pattern == nullptr) { break; } o.n_tbo++; }
                return o;
            };
            const fit_outcome spill = outcome();
            const size_t spill_free_min = verified_free_min;
            const size_t spill_host_expert_bytes = moe_placement.host_expert_bytes;
            const bool moe_arena_active = moe_placement.has_moe_experts && spill.arena != "off";
            kvgpu_no_host_experts = !moe_arena_active && spill_host_expert_bytes == 0;
            const bool moe_cache_auto_off = common_get_env("LLAMA_MOE_CACHE_AUTO") == "0";
            const bool moe_cache_explicit_off =
                (params.moe_cache.mode_explicit && params.moe_cache.mode == COMMON_MOE_CACHE_MODE_OFF) ||
                params.moe_cache_size == SIZE_MAX ||
                cparams.moe_cache_mode == LLAMA_MOE_CACHE_MODE_OFF;
            const bool moe_cache_enabled = !moe_cache_explicit_off &&
                (!moe_cache_auto_off || (params.moe_cache_size > 0 && params.moe_cache_size != SIZE_MAX) ||
                 params.moe_cache.fit_selected ||
                 (params.moe_cache.mode_explicit && params.moe_cache.mode != COMMON_MOE_CACHE_MODE_OFF));
            const bool moe_cache_env_sentinel =
                !common_get_env("LLAMA_MOE_CACHE_SLOTS").empty() ||
                !common_get_env("LLAMA_MOE_CACHE_DEV_MIB").empty();
            const size_t moe_cache_explicit_bytes = moe_cache_env_sentinel ? 0 : params.moe_cache_size;
            const size_t max_target = fit_targets.empty() ? 0 : *std::max_element(fit_targets.begin(), fit_targets.end());
            const common_kvgpu_joint_policy joint_policy = common_kvgpu_compute_joint_policy(
                    max_target, cparams.n_seq_max, spill_host_expert_bytes, moe_cache_enabled,
                    moe_cache_explicit_bytes, moe_arena_active, spill.n_ctx);
            const char * arch_label = kvgpu_info.arch.empty() ? "QSA" : kvgpu_info.arch.c_str();
            const bool protect_expert_cache = !joint_policy.allow_full_gpu_kv ||
                    (joint_policy.expert_cache_reserve_bytes > 0 && spill_free_min < joint_policy.total_min_free_bytes);
            if (!protect_expert_cache) {
                restore_prefit();
                cparams.kv_gpu_tokens = 0;
                params.kv_gpu_tokens  = 0; // the MTP draft context in run_fit is built from params
                fit_status = run_fit(allow_kv_share);
                const common_params_fit_status whole_fit_status = fit_status;
                const bool whole_margins_verified = fit_margins_verified;
                const fit_outcome whole = outcome();
                const bool whole_ok = whole_fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && whole_margins_verified &&
                        whole == spill &&
                        moe_placement.host_expert_bytes <= spill_host_expert_bytes &&
                        (joint_policy.expert_cache_reserve_bytes == 0 ||
                         (verified_free_min >= joint_policy.total_min_free_bytes &&
                          verified_full_kv_past_margin >= joint_policy.expert_cache_reserve_bytes));
                if (whole_ok) {
                    kvgpu_keep = 0;
                    COM_INF("KV on the card: %s QSA KV keeps every cell on the GPU at ctx %u (-np %u, same placement as host spill; "
                            "--kv-gpu-tokens N or LLAMA_KVGPU_AUTO=0 seals older cells into host RAM)\n",
                            arch_label, cparams.n_ctx, cparams.n_seq_max);
                } else {
                    const size_t min_free = joint_policy.total_min_free_bytes;
                    const bool try_auto_size = joint_policy.allow_auto_grow &&
                            common_kvgpu_auto_size_enabled() &&
                            spill.n_ctx > kvgpu_default &&
                            spill_free_min >= min_free;
                    const uint32_t picked = try_auto_size
                        ? common_kvgpu_auto_size_search(kvgpu_default, spill.n_ctx, min_free, true,
                                [&](uint32_t cand, size_t & out_free) {
                                    restore_prefit();
                                    cparams.kv_gpu_tokens = cand;
                                    params.kv_gpu_tokens  = cand;
                                    fit_status = run_fit(allow_kv_share, /*skip_partial_moe=*/spill.n_cpu_moe == 0);
                                    out_free   = verified_free_min;
                                    return fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && fit_margins_verified &&
                                           outcome() == spill &&
                                           moe_placement.host_expert_bytes <= spill_host_expert_bytes;
                                }, common_fit_probe_on() ? spill_free_min : 0)
                        : kvgpu_default;
                    kvgpu_keep = picked;
                    restore_prefit();
                    cparams.kv_gpu_tokens = kvgpu_keep;
                    params.kv_gpu_tokens  = kvgpu_keep;
                    fit_status = run_fit(allow_kv_share);
                    auto kvgpu_valid = [&]() {
                        return fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS &&
                               fit_margins_verified &&
                               verified_free_min >= min_free &&
                               outcome() == spill &&
                               moe_placement.host_expert_bytes <= spill_host_expert_bytes;
                    };
                    for (int retry = 0; kvgpu_keep > kvgpu_default && !kvgpu_valid(); ++retry) {
                        kvgpu_keep = (retry < 2 && kvgpu_keep - kvgpu_default >= 8192u)
                            ? (kvgpu_keep - 8192u)
                            : kvgpu_default;
                        restore_prefit();
                        cparams.kv_gpu_tokens = kvgpu_keep;
                        params.kv_gpu_tokens  = kvgpu_keep;
                        fit_status = run_fit(allow_kv_share);
                    }
                    if (kvgpu_keep > kvgpu_default) {
                        if (joint_policy.expert_cache_reserve_bytes > 0) {
                            COM_INF("KV on the card: auto-sized %s GPU KV page cache to %u / %u tokens (-np %u, was %u, verified free %zu MiB >= %zu MiB "
                                    "[%zu MiB cushion + %zu MiB expert cache reserve]; --kv-gpu-tokens N or LLAMA_KVGPU_AUTO_SIZE=0 disables)\n",
                                    arch_label, kvgpu_keep, spill.n_ctx, cparams.n_seq_max, kvgpu_default,
                                    verified_free_min >> 20, min_free >> 20,
                                    joint_policy.base_margin_bytes >> 20, joint_policy.expert_cache_reserve_bytes >> 20);
                        } else {
                            COM_INF("KV on the card: auto-sized %s GPU KV page cache to %u / %u tokens (-np %u, was %u, verified free %zu MiB >= %zu MiB cushion; "
                                    "--kv-gpu-tokens N or LLAMA_KVGPU_AUTO_SIZE=0 disables)\n",
                                    arch_label, kvgpu_keep, spill.n_ctx, cparams.n_seq_max, kvgpu_default,
                                    verified_free_min >> 20, min_free >> 20);
                        }
                    } else {
                        COM_INF("KV on the card: the whole %s QSA KV changes the placement at ctx %u (-np %u, fit %s, margin %s, ctx %u -> %u, "
                                "gpu layers %d -> %d, expert overrides %zu -> %zu, CPU expert prefix %u -> %u, expert arena '%s' -> '%s'); older cells beyond %u go "
                                "to pinned host RAM\n", arch_label, spill.n_ctx, cparams.n_seq_max,
                                whole_fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS ? "ok" : "failed",
                                whole_margins_verified ? "verified" : "not verified", spill.n_ctx, whole.n_ctx, spill.ngl, whole.ngl,
                                spill.n_tbo, whole.n_tbo, spill.n_cpu_moe, whole.n_cpu_moe, spill.arena.c_str(), whole.arena.c_str(), kvgpu_keep);
                    }
                }
            } else {
                COM_INF("KV on the card: keeping default %u-token %s QSA GPU KV page cache at ctx %u (-np %u) so spare VRAM (%zu MiB) "
                        "stays with the GPU expert cache, less the context's reserve (host experts %zu MiB, reserve %zu MiB + %zu MiB cushion)\n",
                        kvgpu_default, arch_label, spill.n_ctx, cparams.n_seq_max, spill_free_min >> 20,
                        spill_host_expert_bytes >> 20, joint_policy.expert_cache_reserve_bytes >> 20,
                        joint_policy.base_margin_bytes >> 20);
            }
        }
        if (fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && (has_draft || spec_mtp) && extra_device_bytes > 0 &&
                cparams.moe_cache_size == 0 && params.moe_cache_size == 0 && common_moe_cache_auto_reserve_is_default()) {
            // fork (DFIT): the drafter/MTP loads after the target context; leave the fit's measurement of its weights + KV +
            // compute growth at the fitted ctx out of the auto-sized expert cache instead of only the fixed floor.
            const bool compact_moe = params.speculative.draft.compact_moe;
            const size_t min_mib = compact_moe
                    ? (size_t) params.speculative.draft.compact_moe_reserve_mib
                    : (size_t) (has_draft ? 1400 : 256);
            const size_t pad_mib = compact_moe
                    ? (size_t) params.speculative.draft.compact_moe_cache_mib + (has_draft ? 64u : 32u)
                    : (size_t) (has_draft ? 64 : 0);
            const size_t mib = std::max<size_t>((extra_device_bytes + (1u << 20) - 1) / (1u << 20) + pad_mib, min_mib);
            params.moe_cache.auto_reserve_mib = (uint32_t) mib;
            common_moe_cache_auto_reserve_set(std::to_string(mib));
            if (!extra_device_bytes_by_name.empty()) {
                std::string dev_spec;
                for (const auto & [dname, dbytes] : extra_device_bytes_by_name) {
                    const size_t dmib = dbytes > 0 ? ((dbytes + (1u << 20) - 1) / (1u << 20) + pad_mib) : 0;
                    if (!dev_spec.empty()) {
                        dev_spec += ",";
                    }
                    dev_spec += dname + "=" + std::to_string(dmib);
                }
                common_moe_cache_auto_reserve_dev_set(dev_spec);
                COM_INF("%s at ctx %u: %zu MiB of VRAM (fit measurement; per-device: %s) stay out of the auto-sized expert cache\n",
                        has_draft ? "drafter" : "built-in MTP", cparams.n_ctx, mib - pad_mib, dev_spec.c_str());
            } else {
                common_moe_cache_auto_reserve_dev_set("");
                COM_INF("%s at ctx %u: %zu MiB of VRAM (fit measurement) stay out of the auto-sized expert cache\n",
                        has_draft ? "drafter" : "built-in MTP", cparams.n_ctx, mib - pad_mib);
            }
        }
        if (outcome_out != nullptr) {
            outcome_out->success      = fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && fit_margins_verified;
            outcome_out->n_ctx        = cparams.n_ctx;
            outcome_out->n_gpu_layers = mparams.n_gpu_layers;
            outcome_out->n_cpu_moe    = moe_placement.n_cpu_moe;
            outcome_out->kv_over      = moe_placement.kv_over;
            outcome_out->kv_grow      = moe_placement.kv_grow;
            outcome_out->left         = moe_placement.left;
            outcome_out->moe          = kvgpu_info.n_expert > 0 || moe_placement.has_moe_experts || moe_placement.n_cpu_moe > 0;
            for (const auto & t : params.tensor_buft_overrides) {
                if (t.pattern == nullptr) {
                    break;
                }
                outcome_out->n_tbo++;
            }
        }
        *verify_compact_fit_safe = common_fit_verify_compact_margins(fit_margins_verified, fit_targets,
            vram_floor, params.card_preset_fit_target, verified_free_min);
        if (verified_free_min_out != nullptr && fit_status == COMMON_PARAMS_FIT_STATUS_SUCCESS && fit_margins_verified) {
            // headroom left beyond each device's margin after reserving unmapped Stage 1 Dynamic Tiered KV growth
            // (or Stage 2 floor reserve when the configured context genuinely exceeds VRAM): never promote optional
            // boot consumers (e.g. 24ink ub 2048 or extra GDN snapshots) into unmapped Stage 1 KV VRAM.
            *verified_free_min_out = std::max<size_t>(verified_full_kv_past_margin, 1); // 1 = verified, no headroom
        }
        if (fit_status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
            restore_prefit();
        }
        common_fit_rethrow_if_missing_ple(fit_status, params);
        if (fit_status == COMMON_PARAMS_FIT_STATUS_ERROR) {
            const char * fit_err = common_fit_last_error();
            if (fit_err && std::strstr(fit_err, "LLAMA_DSV41_EP2=1") != nullptr) {
                throw std::runtime_error(fit_err);
            }
            throw std::runtime_error(
                "failed to fit parameters to device memory (hard error); retry with -fit off");
        }
        if (fit_status == COMMON_PARAMS_FIT_STATUS_NO_ROOM) {
            throw std::runtime_error(
                "not enough device memory for these settings, even with every layer in system memory (see the fit message above)");
        }
        if (!params.card_preset.empty() && (fit_status != COMMON_PARAMS_FIT_STATUS_SUCCESS || !fit_margins_verified)) {
            const std::string lsa_missing = common_card_preset_lsa_map_missing();
            throw std::runtime_error("card preset fit could not prove the memory margin; adjust -c/-ub or use -fit off" +
                (lsa_missing.empty() ? std::string() : "; " + common_card_preset_lsa_map_hint(lsa_missing)));
        }
        if (fit_status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
            COM_ERR("%s", "fit could not prove a viable placement; restoring the pre-fit parameters\n");
            common_fit_apply_default_margin(params, mparams, cparams);
            common_inkling_sync_host_moe_op_offload(params, mparams, cparams);
            if (ncmoe_auto) {
                COM_WRN("%s", "--n-cpu-moe auto: no fitted placement, keeping all experts in the CPU (as --cpu-moe)\n");
                ncmoe_all_cpu();
            }
        } else {
            params.kv_gpu_tokens      = cparams.kv_gpu_tokens;
            params.sj_kvarn_tail_max  = cparams.sj_kvarn_tail_max;
            params.sj_kvarn_sink_type = cparams.sj_kvarn_sink_type;
            common_inkling_sync_host_moe_op_offload(params, mparams, cparams);
            if (!params.op_offload_explicit && !cparams.op_offload) {
                params.no_op_offload = true;
            }
            // Subtract pre-load mmproj weight reserve from runtime fit_margin_free_mib once mmproj loads into VRAM,
            // so MoE cache / [CACHELOAN] / ub_fit_rows do not double-deduct mmproj alongside LLAMA_MOE_CACHE_AUTO_MMPROJ_MIB.
            if (!params.fit_params_mmproj.empty()) {
                const size_t mm_bytes = *std::max_element(params.fit_params_mmproj.begin(), params.fit_params_mmproj.end());
                const uint32_t mm_mib = (uint32_t) std::min<size_t>(UINT32_MAX, (mm_bytes + (size_t(1) << 20) - 1) >> 20);
                if (mm_mib > 0 && cparams.fit_margin_free_mib > 0) {
                    cparams.fit_margin_free_mib = cparams.fit_margin_free_mib > mm_mib ? cparams.fit_margin_free_mib - mm_mib : 0;
                    if (!elastic_keep_env_user_set && !common_get_env("LLAMA_ELASTIC_KV_KEEP_MIB").empty()) {
                        common_fit_set_elastic_keep_mib(std::to_string(cparams.fit_margin_free_mib));
                    }
                }
            }
            if (auto_dflash2_fit_ok_out != nullptr) {
                const uint32_t min_auto_ctx = cparams_before.n_ctx > 0
                    ? cparams_before.n_ctx
                    : (uint32_t) std::max<int32_t>(1, params.n_parallel) * 32768u;
                const bool no_spill =
                    mparams.n_gpu_layers == mparams_before.n_gpu_layers &&
                    moe_placement.n_cpu_moe == 0 &&
                    !params.moe_cache.fit_selected &&
                    common_fit_tbo_count(params.tensor_buft_overrides) == common_fit_tbo_count(tbo_before);
                const bool kv_gpu_ok = !kvgpu_try || (kvgpu_no_host_experts && (kvgpu_keep == 0 ||
                    (common_kvgpu_auto_size_enabled() &&
                     kvgpu_keep >= std::min<uint32_t>(cparams.n_ctx, 131072u))));
                *auto_dflash2_fit_ok_out =
                    fit_margins_verified &&
                    no_spill &&
                    kv_gpu_ok &&
                    cparams.n_ctx >= min_auto_ctx;
            }
            moe_placement.log();
            if (moe_placement.n_cpu_moe == 0 && ncmoe_auto) {
                int n_cpu_layers = 0;
                for (const auto & tbo : params.tensor_buft_overrides) {
                    if (tbo.pattern == nullptr) {
                        break;
                    }
                    n_cpu_layers++;
                }
                COM_INF("--n-cpu-moe auto: fitted -ngl %d (-1 = all layers), %d of those layers keep (part of) their FFN/experts in the CPU\n",
                    mparams.n_gpu_layers, n_cpu_layers);
            }
        }
    } else {
        const common_gguf_info info = params.model.path.empty() ? common_gguf_info{} : common_get_gguf_info(params.model.path);
        common_apply_qwen4_mtp_draft_cap(params, cparams, info, /*allow_ladder=*/false);
        if (!params.kv_gpu_tokens_set && cparams.n_seq_max > 1 && cparams.kv_gpu_tokens == 0 && cparams.n_ctx == 0 &&
                common_has_cuda_qsa_gpu(params)) {
            if (common_qsa_clock_multi_stream_ok(cparams, info)) {
                const uint32_t def_tok = std::max<uint32_t>(32768u,
                        common_qsa_clock_min_cells(cparams.sj_kvarn_sink, cparams.sj_kvarn_tail, cparams.sj_kvarn_tail_max, info.indexer_top_k));
                if (info.n_ctx_train == 0 || info.n_ctx_train > def_tok) {
                    cparams.kv_gpu_tokens = def_tok;
                    params.kv_gpu_tokens  = def_tok;
                }
            }
        }
        common_inkling_sync_host_moe_op_offload(params, mparams, cparams);
        const bool target_gpu_resident = common_fit_off_probe_gpu_resident(params, mparams, cparams);
        if (force_moe_arena_off_out != nullptr) {
            *force_moe_arena_off_out = target_gpu_resident;
        }
        if (auto_dflash2_fit_ok_out != nullptr) {
            *auto_dflash2_fit_ok_out = common_fit_probe_auto_dflash2(params, mparams, cparams, target_gpu_resident);
        }
        common_fit_apply_default_margin(params, mparams, cparams);
    }
    // fork (DRAFTCAP): the fit did not check the larger default draft KV (fit off or skipped): keep the old window
    if (!params.draft_window_ladder.empty()) {
        const int32_t old = params.draft_window_ladder.back();
        COM_INF("draft window %d -> %d: the device-memory fit did not check the larger draft KV (fit off or skipped, or "
                "no draft context); the default draft window cap needs the fit\n", params.speculative.draft.attn_window, old);
        params.speculative.draft.attn_window = old;
        params.draft_window_ladder.clear();
    }
}

void common_fit_apply(common_params & params, llama_model_params & mparams, llama_context_params & cparams, bool * verify_compact_fit_safe,
        size_t * verified_free_min_out, bool * auto_dflash2_fit_ok_out, bool * force_moe_arena_off_out,
        common_fit_outcome * outcome_out, int64_t * no_host_room_ctx) {
    std::lock_guard<std::recursive_mutex> fit_env_lock(common_fit_env_mutex());
    const common_fit_probe_scope probe_scope;
    const common_params        params_before  = params;
    const llama_model_params   mparams_before = mparams;
    const llama_context_params cparams_before = cparams;
    const int64_t              no_room_before = no_host_room_ctx != nullptr ? *no_host_room_ctx : -1;
    common_fit_env_snapshot env_before;
    env_before.save();
    bool draft_needs_host = false;
    const auto pass = [&](bool draft_may_leave) {
        struct may_leave_scope {
            explicit may_leave_scope(bool on) { common_fit_set_draft_may_leave(on); }
            ~may_leave_scope() { common_fit_set_draft_may_leave(false); }
        } scope(draft_may_leave);
        draft_needs_host = false;
        common_fit_apply_pass(params, mparams, cparams, verify_compact_fit_safe, verified_free_min_out, auto_dflash2_fit_ok_out,
                force_moe_arena_off_out, outcome_out, no_host_room_ctx, draft_needs_host);
    };
    try {
        pass(false);
    } catch (const std::exception &) {
        if (!draft_needs_host) {
            throw;
        }
    }
    if (!draft_needs_host) {
        return;
    }
    // #308: no draft window leaves room for the model's own draft layer. The context goes before the speed of the drafter: once more from
    // the start, and now this layer may go to host RAM (common_fit_moe_placement::log says so)
    params  = params_before;
    mparams = mparams_before;
    cparams = cparams_before;
    mparams.tensor_split          = params.tensor_split;
    mparams.tensor_buft_overrides = params.tensor_buft_overrides.empty() ? nullptr : params.tensor_buft_overrides.data();
    mparams.kv_overrides          = params.kv_overrides.empty() ? nullptr : params.kv_overrides.data();
    mparams.devices               = params.devices.empty() ? mparams.devices : params.devices.data();
    env_before.restore();
    common_fit_set_elastic_keep_mib(common_get_env("LLAMA_ELASTIC_KV_KEEP_MIB"));
    if (no_host_room_ctx != nullptr) {
        *no_host_room_ctx = no_room_before;
    }
    pass(true);
}

// A context given with -c made layers leave the card: says it in one line, with the largest -c that keeps them. That context comes from the
// same fit with the same margins on copies of the settings; nothing of the placement that was chosen changes. A start whose layers all
// stay never gets here. A model that is too large at every context gets no line: a smaller -c would not help it.
static void common_fit_warn_layers_off(
        const common_params & asked, const common_params & settled, const llama_model_params & mparams, const llama_context_params & cparams,
        const common_fit_env_snapshot & env_asked, bool ub_steps) {
    const int64_t t0 = llama_time_us();
    const uint32_t n_ctx  = cparams.n_ctx;
    const uint32_t n_slot = std::max<uint32_t>(1, cparams.n_seq_max);
    uint32_t keep   = 0;
    int      n_fits = 0;
    bool     limited = false;
    {
        const struct restore_state {
            common_fit_kept_state   kept;
            common_fit_probe_compute compute;
            common_fit_env_snapshot env;
            bool    fit_short = llama_kv_tier_fit_short();
            int64_t need = 0, have = 0;
            int     verbosity = common_log_get_verbosity_thold();
            restore_state() {
                env.save();
                llama_kv_tier_get_host_short(&need, &have);
                if (verbosity < LOG_LEVEL_DEBUG) {
                    common_log_set_verbosity_thold(-1); // the lines of these fits name contexts nobody asked for
                }
            }
            ~restore_state() {
                common_log_set_verbosity_thold(verbosity);
                llama_kv_tier_set_host_short(need, have);
                llama_kv_tier_set_fit_short(fit_short);
                env.restore();
            }
        } state;
        const auto left = [&](uint32_t n) -> int64_t {
            env_asked.restore();
            common_params p = asked;
            // the drafter as the start settled it; one that a default dropped to make room counts, as at a start with this context
            if (!settled.speculative.default_dropped) {
                p.speculative           = settled.speculative;
                p.n_outputs_max         = settled.n_outputs_max;
                p.n_outputs_max_per_seq = settled.n_outputs_max_per_seq;
            }
            p.n_ctx = n;
            if (ub_steps) {
                p.n_ubatch      = std::min(p.n_ubatch, 512); // the last step of a start before a layer leaves
                p.n_ubatch_auto = false;
            }
            auto mp = common_model_params_to_llama(p);
            auto cp = common_context_params_to_llama(p);
            cp.n_rs_seq = std::min(cp.n_rs_seq, cparams.n_rs_seq);
            common_fit_outcome o;
            size_t bytes = 0;
            n_fits++;
            try {
                common_fit_apply(p, mp, cp, nullptr, &bytes, nullptr, nullptr, &o);
            } catch (const std::exception &) {
                return -1;
            }
            return common_fit_outcome_clean(o, n, asked.n_gpu_layers, common_fit_tbo_count(asked.tensor_buft_overrides)) ? (int64_t) bytes : -1;
        };
        // one fit takes about 1 to 2 s: none is begun after 4 s when the search is past its first halving, and none after 8 s
        keep = common_fit_ctx_all_layers(n_ctx, 4096 * n_slot, 1024 * n_slot, left, [&](bool refined) {
            const bool stop = llama_time_us() - t0 > (refined ? 4000000 : 8000000);
            limited |= stop;
            return stop;
        });
    }
    COM_TRC("fit: largest context with all layers on the GPU: %u%s, %d fits in %.2f s\n", keep, limited ? " (time limit)" : "", n_fits,
            (llama_time_us() - t0) / 1e6);
    if (keep == 0) {
        return;
    }
    const uint32_t n_layer = common_get_gguf_info(settled.model.path).n_layer;
    COM_WRN("%s", common_fit_layers_off_text(n_ctx, asked.n_ctx == 0, mparams.n_gpu_layers, n_layer, keep).c_str());
}

// SJTAIL (Jake 11-28): Gemma 4 keeps its 50 SWA layers wholly in the SJ-KVaRN tail, so it defaults to a q8_0 tail
// (sink inherits) instead of tq6_0. LLAMA_SJKVARN_GEMMA_Q8TAIL=0/false/off is the kill switch.
static bool common_sjkvarn_env_off(const char * name) {
    const char * v = getenv(name);
    if (!v) {
        return false;
    }
    std::string s(v);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return s == "0" || s == "false" || s == "off" || s == "no";
}

// LLAMA_SJKVARN_3TIER=1: q8_0 rows with an F16 sink and up to 8192 of them, the default of v0.9.4. Off by default: no faster, the short
// turns of a long chat are slower (31K chat: 231 against 184 ms), and the rows more cost memory in every slot
static bool common_sjkvarn_3tier_on() {
    const char * v = getenv("LLAMA_SJKVARN_3TIER");
    return v && v[0] != '\0' && !common_sjkvarn_env_off("LLAMA_SJKVARN_3TIER");
}

bool common_sjkvarn_gemma_q8tail(const std::string & model_path) {
    if (common_sjkvarn_env_off("LLAMA_SJKVARN_GEMMA_Q8TAIL")) {
        return false;
    }
    return common_arch_of_model(model_path) == "gemma4";
}

// SJKV128 (Jake 12-12): Nanbeige (all layers full attention, 128-wide heads) defaults to a q8_0 ring with the sink
// following it (q8_0) instead of the TQ6 ring + f16 sink. Kill switches: an explicit --sjkvarn-staging-type tq6_0 (or any
// explicit staging/sink type), or LLAMA_SJKVARN_NANBEIGE_Q8RING=0/false/off.
bool common_sjkvarn_nanbeige_q8ring(const std::string & model_path) {
    if (common_sjkvarn_env_off("LLAMA_SJKVARN_NANBEIGE_Q8RING")) {
        return false;
    }
    return common_arch_of_model(model_path) == "nanbeige";
}

// One place for every common_params path (common_init_result, common_measure_memory, batched-bench, fit-params):
// an explicit --sjkvarn-staging-type / --sjkvarn-sink-type / --tiered-tq (CLI or env) wins; a card preset's values do not.
void common_sjkvarn_tail_default_apply(common_params & params) {
    if (params.sj_kvarn_bits_k == 0 && params.sj_kvarn_bits_v == 0) {
        return;
    }
    const bool staging_set = !params.sj_kvarn_tail_from_preset && params.sj_kvarn_staging_type_set;
    const bool sink_set    = !params.sj_kvarn_tail_from_preset && params.sj_kvarn_sink_type_set;
    const std::string arch = common_arch_of_model(params.model.path);
    const bool global_off  = common_sjkvarn_env_off("LLAMA_SJKVARN_Q8_STAGING");
    const bool gemma_off   = arch == "gemma4" && common_sjkvarn_env_off("LLAMA_SJKVARN_GEMMA_Q8TAIL");
    const bool nanb_off    = arch == "nanbeige" && common_sjkvarn_env_off("LLAMA_SJKVARN_NANBEIGE_Q8RING");
    const bool v1_off      = !common_sjkvarn_3tier_on();
    const bool f16_sink_off = common_sjkvarn_env_off("LLAMA_SJKVARN_F16_SINK");
    // the ceiling of the tail: LLAMA_SJKVARN_TAIL_MAX (a multiple of 128, 0 = fixed tail), else what the row type has, never under the tail
    const auto tail_ceiling = [&](uint32_t target) -> uint32_t {
        if (const char * tm = std::getenv("LLAMA_SJKVARN_TAIL_MAX"); tm && tm[0] != '\0') {
            const long v = std::strtol(tm, nullptr, 10);
            if (v >= 0 && v % 128 == 0) {
                target = (uint32_t) v;
            }
        }
        return target == 0 ? 0u : std::max<uint32_t>(target, params.sj_kvarn_tail);
    };
    if (global_off || gemma_off || nanb_off) {
        bool changed = false;
        if (!staging_set) {
            if (params.sj_kvarn_staging_type != GGML_TYPE_TQ6_0) {
                params.sj_kvarn_staging_type = GGML_TYPE_TQ6_0;
                changed = true;
            }
            if (!sink_set && params.sj_kvarn_sink_type != GGML_TYPE_F16) {
                params.sj_kvarn_sink_type = GGML_TYPE_F16;
                changed = true;
            }
        }
        if (!params.sj_kvarn_tail_max_set && params.sj_kvarn_tail_max != 0) {
            const uint32_t wanted = tail_ceiling(params.sj_kvarn_staging_type == GGML_TYPE_TQ6_0 ? 8192u : 4864u);
            if (params.sj_kvarn_tail_max != wanted) {
                params.sj_kvarn_tail_max = wanted;
                changed = true;
            }
        }
        if (changed) {
            LOG_INF("SJ-KVaRN staging=%s sink=%s tail_max=%u (%s=0)\n",
                    ggml_type_name(params.sj_kvarn_staging_type),
                    params.sj_kvarn_sink_type == GGML_TYPE_F16 ? "f16" : "staging",
                    params.sj_kvarn_tail_max,
                    global_off ? "LLAMA_SJKVARN_Q8_STAGING" : gemma_off ? "LLAMA_SJKVARN_GEMMA_Q8TAIL" : "LLAMA_SJKVARN_NANBEIGE_Q8RING");
        }
        return;
    }
    if (v1_off) {
        if (!sink_set && params.sj_kvarn_staging_type == GGML_TYPE_Q8_0) {
            params.sj_kvarn_sink_type = GGML_TYPE_COUNT;
        }
        if (!params.sj_kvarn_tail_max_set && params.sj_kvarn_tail_max != 0) {
            params.sj_kvarn_tail_max = tail_ceiling(params.sj_kvarn_staging_type == GGML_TYPE_TQ6_0 ? 8192u : 4864u);
        }
    } else {
        if (!sink_set && params.sj_kvarn_staging_type != GGML_TYPE_F16) {
            params.sj_kvarn_sink_type = f16_sink_off ? GGML_TYPE_COUNT : GGML_TYPE_F16;
        }
        if (!params.sj_kvarn_tail_max_set && params.sj_kvarn_tail_max != 0) {
            params.sj_kvarn_tail_max = tail_ceiling(8192u);
        }
    }
    if (params.sj_kvarn_staging_type != GGML_TYPE_TQ6_0) {
        return;
    }
    if (staging_set || sink_set) {
        return;
    }
    const bool gemma    = common_sjkvarn_gemma_q8tail(params.model.path);
    const bool nanbeige = !gemma && common_sjkvarn_nanbeige_q8ring(params.model.path);
    if (!gemma && !nanbeige) {
        return;
    }
    params.sj_kvarn_staging_type = GGML_TYPE_Q8_0;
    params.sj_kvarn_sink_type    = (v1_off || f16_sink_off) ? GGML_TYPE_COUNT : GGML_TYPE_F16;
    if (gemma) {
        LOG_INF("SJ-KVaRN tail q8_0 (Gemma default%s)\n", params.sj_kvarn_tail_from_preset ? ", over the card preset's tq6_0" : "");
    } else {
        LOG_INF("SJ-KVaRN ring q8_0%s (Nanbeige default%s; --sjkvarn-staging-type tq6_0 or "
                "LLAMA_SJKVARN_NANBEIGE_Q8RING=0 = TQ6 ring + f16 sink)\n",
                params.sj_kvarn_sink_type == GGML_TYPE_F16 ? ", f16 sink" : ", sink follows",
                params.sj_kvarn_tail_from_preset ? ", over the card preset's tq6_0" : "");
    }
}

common_init_result::common_init_result(common_params & params, bool model_only, bool nano_anon_off) :
    pimpl(new impl{}) {
    // [EXACTHEAD] LLAMA_D1_HEAD=@model/<file>: the exact-head add-on file beside the model (off when unset)
    if (const char * d1 = std::getenv("LLAMA_D1_HEAD"); d1 && std::strncmp(d1, "@model/", 7) == 0) {
        const std::string path = (std::filesystem::path(params.model.path).parent_path() / (d1 + 7)).string();
        common_set_env("LLAMA_D1_HEAD", path);
        LOG_INF("LLAMA_D1_HEAD=%s\n", path.c_str());
    }
    if (!params.card_preset.empty()) {
        const auto & card = common_card_preset_get(params.card_preset);
        const std::string preset_env = common_card_preset_apply_env(params);
        LOG_INF("card preset %s v%s [%s]; applied defaults:%s; effective -c %d -np %d -b %d -ub %d; profile env:%s\n",
                card.name.c_str(), card.version.c_str(), card.status.c_str(), params.card_preset_flags.c_str(),
                params.n_ctx, params.n_parallel, params.n_batch, params.n_ubatch, preset_env.c_str());
        // FIT8: a preset LSA map not beside the model turns LSA off; say so here, not only as a later fit failure
        const std::string lsa_missing = common_card_preset_lsa_map_missing();
        if (!lsa_missing.empty()) {
            LOG_WRN("card preset %s: %s\n", card.name.c_str(), common_card_preset_lsa_map_hint(lsa_missing).c_str());
        }
    }
    // fork DEFPATH: the arch table's env values (LLAMA_LEAN_PROMPT per card class, ...) before anything reads them
    common_arch_defaults_apply(params);
    common_arch_defaults_sync_spec(params);
    common_sjkvarn_tail_default_apply(params); // SJTAIL: Gemma 4 q8_0 tail default
    // fork UBDEFAULT (Jake 11-22): no -ub/-b given -> the dynamic ub ladder's ceiling follows the card. A 24 GB-class
    // card (smallest used GPU total >= 23,552 MiB) gets -ub 4096 -b >= 4096; smaller cards keep the default (512) and
    // their presets' values. The boot reserve and the memory fit stay at LLAMA_UB_FIT_ROWS (512) rows, so the ceiling
    // costs no context, KV or expert cache: prompt rows above it come from free memory or the unused KV tail.
    // fork DEFPATH: LLAMA_UBDEFAULT=0 skips this block (pre-UBDEFAULT -ub/-b); the per-arch values come from the table.
    const char * ubdefault_env = getenv("LLAMA_UBDEFAULT");
    const bool ub_fixed_env = ubdefault_env && ubdefault_env[0] == '0';
    // fork (UBALL, Jake 12-03: "make dynamic ub the default path. turned off by flag. we can have model specific peak
    // caps"): a card preset runs the dynamic ub ladder from its peak cap on any card (presets are sized per card):
    // the arch table's ub.preset_caps row for this model, else the preset's ub_cap (ub_cap_mu with -np > 1);
    // LLAMA_UB_CEILING overrides. The boot reserve and fit stay at LLAMA_UB_FIT_ROWS rows. An explicit -ub/-b,
    // LLAMA_UBDEFAULT=0 or --no-ub-auto (= the v0.8.0.1 rule) keep the preset's fixed -ub/-b; 24dense one slot and 24ink
    // (cap 0) take the arch-table block below, where LLAMA_UB_CEILING only raises (v0.8.0.1 behaviour).
    // preset cap 0 (24dense one slot, 24ink) = the arch table's 24 GB ceiling: the block below, as with no preset
    int32_t preset_ub_cap = 0;
    std::string preset_ub_src;
    if (!params.card_preset.empty()) {
        const auto & card = common_card_preset_get(params.card_preset, params.card_preset_headless);
        preset_ub_cap = params.n_parallel > 1 && card.ub_cap_mu > 0 ? card.ub_cap_mu : card.ub_cap;
        preset_ub_src = "preset " + card.name;
        if (params.n_ubatch_auto && params.ub_auto && !ub_fixed_env && common_arch_defaults_enabled()) {
            const std::string ub_arch = common_arch_memory_of_model(params.model.path);
            if (const int32_t a = common_arch_preset_ub_cap(ub_arch, card.name); a > 0) {
                preset_ub_cap = a;
                preset_ub_src = "arch " + ub_arch + " x preset " + card.name;
            }
        }
    }
    // fork (NANODEF): the Nano ub policy (ceiling 1024 with host experts) is decided after the model is loaded and placed (it needs the Nano test and
    // the real host expert bytes); here only the facts that must be read before the ub is touched
    // LLAMA_UB_CEILING for Nano: a complete positive decimal (clamped); 0 / empty / garbage / trailing junk / negative = unset
    auto nano_ub_env = []() -> int32_t {
        const char * e = getenv("LLAMA_UB_CEILING");
        if (!e || !e[0]) { return 0; }
        char * end = nullptr;
        errno = 0;
        const long v = strtol(e, &end, 10);
        if (errno != 0 || end == e || *end != '\0' || v <= 0) { return 0; }
        return (int32_t) std::max(64L, std::min(65536L, v));
    };
    const char * nano_uc_env = getenv("LLAMA_UB_CEILING");
    const bool nano_ub_env_invalid = nano_uc_env && nano_uc_env[0] && nano_ub_env() == 0; // set but not a positive decimal: the pre-load rules above misread it
    const char * nano_ladder_env = getenv("LLAMA_DEEPCTX_LADDER");
    const char * nano_ubdef_env  = getenv("LLAMA_UBDEFAULT");
    const bool nano_ub_policy_ok = params.n_ubatch_auto && params.ub_auto && !ub_fixed_env && common_arch_defaults_enabled() &&
            !(nano_ladder_env && nano_ladder_env[0] && strcmp(nano_ladder_env, "0") == 0) && !(nano_ubdef_env && nano_ubdef_env[0] == '0');
    bool    qwen4_stream_post_fit_check = false;
    int32_t qwen4_stream_ceiling        = 0;
    int32_t qwen4_stream_batch_24g      = 0;
    auto apply_auto_ub_ceiling = [&](int32_t new_ceiling, int32_t arch_batch_24g) {
        // The draft contexts have no ladder of their own: an auto draft ub keeps the old ceiling (speculative.cpp).
        params.speculative.draft.n_ubatch_auto_cap = params.n_ubatch;
        params.n_ubatch = new_ceiling;
        params.n_batch = arch_batch_24g > 0 ? std::max(new_ceiling, arch_batch_24g) : std::max(params.n_batch, std::max(new_ceiling, 4096));
        if (!params.card_preset.empty()) {
            // log only (the preset line above printed before this block; the final -ub/-b are in the line below)
            for (const char * from : {" --ubatch-size 2048", " --ubatch-size 1024"}) {
                const size_t pos = params.card_preset_flags.find(from);
                if (pos != std::string::npos) {
                    params.card_preset_flags.replace(pos, strlen(from), " --ubatch-size " + std::to_string(new_ceiling));
                }
            }
        }
    };
    if (!params.card_preset.empty() && (preset_ub_cap > 0 || !params.n_ubatch_auto || ub_fixed_env)) {
        const auto & card = common_card_preset_get(params.card_preset, params.card_preset_headless);
        const int32_t fixed_ub = params.n_ubatch, fixed_b = params.n_batch;
        if (params.n_ubatch_auto && !ub_fixed_env) {
            int32_t ceiling = preset_ub_cap;
            std::string src = preset_ub_src;
            if (const char * e = getenv("LLAMA_UB_CEILING"); e && e[0] && atoi(e) > 0) { // 0 / garbage = unset
                ceiling = std::max(64, std::min(65536, atoi(e)));                     // may lower the cap too
                src = "LLAMA_UB_CEILING";
            }
            const char * ladder = getenv("LLAMA_DEEPCTX_LADDER");
            const bool ladder_on = !ladder || !ladder[0] || strcmp(ladder, "0") != 0;
            if (ceiling > 0 && ceiling != params.n_ubatch && ladder_on && params.n_gpu_layers != 0) {
                if (ceiling > params.n_ubatch) {
                    // the draft contexts have no ladder of their own: an auto draft ub keeps the fixed ub (speculative.cpp)
                    params.speculative.draft.n_ubatch_auto_cap = params.n_ubatch;
                }
                const std::string from = " --ubatch-size " + std::to_string(params.n_ubatch);
                if (const size_t pos = params.card_preset_flags.find(from); pos != std::string::npos) {
                    params.card_preset_flags.replace(pos, from.size(), " --ubatch-size " + std::to_string(ceiling));
                }
                params.n_ubatch = ceiling;
                params.n_batch  = std::max(params.n_batch, ceiling);
            } else if (!(ladder_on && params.n_gpu_layers != 0)) {
                src += " (not applied: ladder off or no GPU layers)";
            }
            params.n_ubatch_cap_src = src;
            const char * fr = getenv("LLAMA_UB_FIT_ROWS"); // same rule as llama-context (out of range = 512)
            const long fr_v = fr && fr[0] ? strtol(fr, nullptr, 10) : 512;
            const int32_t fit_rows = fr_v >= 64 && fr_v <= 65536 ? (int32_t) fr_v : 512;
            std::string steps = std::to_string(params.n_ubatch);
            for (int32_t r = params.n_ubatch / 2; r >= fit_rows; r /= 2) {
                steps += ">" + std::to_string(r);
            }
            LOG_INF("card preset %s: dynamic ub ceiling %d rows (%s), -b %d; ladder %s (halves when the rows do not fit, "
                    "fit/boot reserve %d rows); fixed path -ub %d -b %d (--no-ub-auto / LLAMA_UBDEFAULT=0)\n",
                    card.name.c_str(), params.n_ubatch, src.c_str(), params.n_batch, steps.c_str(),
                    std::min(fit_rows, params.n_ubatch), fixed_ub, fixed_b);
        } else {
            LOG_INF("card preset %s: fixed -ub %d -b %d (%s; dynamic cap %d, 0 = arch 24 GB table)\n", card.name.c_str(),
                    fixed_ub, fixed_b, ub_fixed_env ? "LLAMA_UBDEFAULT=0" : params.n_ubatch_fixed_why.c_str(), preset_ub_cap);
        }
    } else if (params.n_ubatch_auto && !ub_fixed_env) {
        size_t min_total = 0;
        size_t sum_total = 0;
        int    n_gpus    = 0;
        common_gpu_vram_totals(params, &min_total, &sum_total, &n_gpus);
        const char * ladder = getenv("LLAMA_DEEPCTX_LADDER");
        const bool ladder_on = !ladder || !ladder[0] || strcmp(ladder, "0") != 0;
        // Inkling (iSWA + relative bias): each prompt row attends n_swa + n_ubatch SWA cells and the bias of those
        // cells is materialised per head, so the work per row grows with the ub. UBDEFAULT sweep (3090, 4/4,
        // c 131,072, cold prefill tok/s 3K/32K/100K): 512 1883/1835/1399, 1024 1772/2073/1514, 2048 1369/2082/1456,
        // 4096 1851/1620/1191 -> 1024. LLAMA_UB_CEILING=<rows> overrides the auto ceiling for any model.
        // fork DEFPATH: per-arch ceilings live in common/arch-defaults.cpp (same values: 4096, qwen35 2048,
        // inkling2 1024 only with -c). Qwen3.5/3.8 27B (P76): 4096 vs 2048 no prefill gain, 16-token replies -26%/-29%.
        // Inkling: the SWA cache grows by the ub (n_swa + n_ubatch cells); at the fitted default ctx the 512-row boot
        // reserve leaves no room for wider prompt rows, so a wider ceiling would only cost context.
        const common_gguf_info ub_info = params.model.path.empty() ? common_gguf_info{} : common_get_gguf_info(params.model.path);
        const bool ub_is_dense = ub_info.n_expert == 0;
        const std::string ub_arch = common_arch_memory_of_model(params.model.path);
        bool ub_needs_ctx = false;
        int32_t ceiling = common_arch_ub_ceiling_24g(ub_arch, &ub_needs_ctx);
        // fork UBDEFAULT: with LLAMA_UB_KV_BOUND=1 (prompt reserves sized over used cells, llama-context) the wider rows
        // fit at the fitted default ctx too, so the needs-ctx ceiling (inkling2 1024) then applies without -c as well.
        // Opt-in only: the Inkling default-ctx speed gate has not run (KLD A file 4/4 c2048: ub 1024 0.007698 vs 512
        // 0.007756, -0.7 SE). Without LLAMA_UB_KV_BOUND=1 the table rule above is unchanged.
        const char * ub_kv_bound = getenv("LLAMA_UB_KV_BOUND");
        // fork (INKUB): the 24ink preset fixes its own context (262,144) and its fit sizes the 512-row boot reserve; the
        // ladder borrows wider rows from free memory or the unused KV tail and steps down when they do not fit.
        const bool ub_ctx_waived = (ub_kv_bound && ub_kv_bound[0] == '1') || params.card_preset == "24ink";
        if (ub_needs_ctx && !ub_ctx_waived && !(params.n_ctx > 0 && !params.card_preset_ctx_default)) {
            ceiling = params.n_ubatch;
        }
        // -b on a 24 GB card: the table's batch_24g (Inkling 2048: INKCOMP F262 -ub 1024 -b 2048), else the UBDEFAULT rule
        const int32_t batch_24g = common_arch_defaults_enabled() ? common_arch_batch_24g(ub_arch) : 0;
        if (const char * e = getenv("LLAMA_UB_CEILING"); e && e[0]) {
            ceiling = std::max(64, std::min(65536, atoi(e)));
        }
        const char * stream_env = getenv("LLAMA_INK_STREAM");
        const bool stream_on = !stream_env || !stream_env[0] || atoi(stream_env) != 0;
        const bool mgpu_ub_env_on = llama_env_01("LLAMA_MGPU_UB_AUTO", false); // opt-in: not measured on two cards yet
        const bool is_single_24g = (min_total >> 20) >= 23552;
        const bool mgpu_ub_policy_ok = is_single_24g ||
                (!ggml_defaults_legacy() && params.fit_params && mgpu_ub_env_on);
        const bool ub_vram_ok = mgpu_ub_policy_ok && common_ub_auto_vram_qualifies(
                min_total >> 20, sum_total >> 20, n_gpus, params.split_mode, ub_is_dense);
        if (ladder_on && params.n_gpu_layers != 0 && ceiling > params.n_ubatch) {
            if (ub_vram_ok) {
                const int32_t old_ub = params.n_ubatch;
                const int32_t old_b  = params.n_batch;
                apply_auto_ub_ceiling(ceiling, batch_24g);
                // Guard SWA context cost on multi-GPU dense auto-ub when -c was not given:
                // compare against a 512-row fit context and fall back if raised ub shrinks ctx.
                if (!is_single_24g && n_gpus > 1 && ub_is_dense && ub_info.n_swa > 0 &&
                        params.fit_params && params.n_ctx == 0) {
                    const uint32_t ctx_512 = common_mgpu_ub_fit_ctx_probe(params, 512);
                    const uint32_t ctx_new = common_mgpu_ub_fit_ctx_probe(params, params.n_ubatch);
                    if (ctx_512 == 0 || ctx_new < ctx_512) {
                        LOG_INF("%s: multi-GPU auto ub %d shrunk or failed SWA ctx probe (%u vs %u at ub 512); keeping ub %d\n",
                                __func__, params.n_ubatch, ctx_new, ctx_512, old_ub);
                        params.n_ubatch = old_ub;
                        params.n_batch  = old_b;
                    }
                }
            } else if (stream_on && ub_arch == "qwen4exp") {
                qwen4_stream_post_fit_check = true;
                qwen4_stream_ceiling        = ceiling;
                qwen4_stream_batch_24g      = batch_24g;
            } else if (const int32_t small = common_ub_small_card_ceiling(min_total >> 20, ceiling); small > params.n_ubatch) {
                // the ladder and the fit's own step down (LLAMA_FIT_UB_STEPDOWN) give the rows back where they do not fit
                apply_auto_ub_ceiling(small, 0);
            }
        }
        // say why the rows stay low: nothing else in the log tells it
        const char * ub_kept = params.n_ubatch > 512 || qwen4_stream_post_fit_check || !ladder_on || params.n_gpu_layers == 0 ? "" :
            (min_total >> 20) < 23552 ? "; the rows stay low because the card is below 24 GB (LLAMA_UB_SMALL_CARD_CEILING=2048 raises them)" :
            ub_needs_ctx && !ub_ctx_waived ? "; the rows stay low because this model needs -c for more (or LLAMA_UB_KV_BOUND=1)" : "";
        const std::string vram_desc = n_gpus > 1
            ? string_format("smallest GPU total %zu MiB (%zu MiB across %d GPUs)", min_total >> 20, sum_total >> 20, n_gpus)
            : string_format("smallest GPU total %zu MiB", min_total >> 20);
        LOG_INF("%s: dynamic ub ceiling %d (-b %d) for the %s (auto: no -ub/-b given; "
                "24 GB-class >= 23552 MiB -> per-arch table (common/arch-defaults.cpp), LLAMA_UB_CEILING, LLAMA_UBDEFAULT=0 off)%s\n",
                __func__, params.n_ubatch, params.n_batch, vram_desc.c_str(), ub_kept);
    }
    // an explicit -ub/-b keeps that value: note the automatic ceiling it turned off, where there was one to lose
    params.ub_ceiling_lost = 0;
    params.ub_lost_by.clear();
    // only where removing -ub/-b would bring the ceiling back (not: embedding, perplexity, imatrix, --no-ub-auto on a preset)
    const char * ink_ub = getenv("LLAMA_INK_UBAUTO");
    if (!params.n_ubatch_auto && (params.ubatch_size_explicit || params.batch_size_explicit) && !ub_fixed_env &&
            common_arch_defaults_enabled() && !params.embedding && !params.all_logits_tool && params.n_gpu_layers != 0 &&
            (params.ub_auto || params.card_preset.empty() || (params.card_preset == "24dense" && params.n_parallel == 1)) &&
            !(params.card_preset == "24ink" && ink_ub && ink_ub[0] == '0')) {
        const char * ladder    = getenv("LLAMA_DEEPCTX_LADDER");
        const char * ceil_env  = getenv("LLAMA_UB_CEILING");
        const char * kv_bound  = getenv("LLAMA_UB_KV_BOUND");
        const std::string arch = common_arch_memory_of_model(params.model.path);
        int32_t ceiling = preset_ub_cap;
        if (!params.card_preset.empty()) {
            if (const int32_t a = common_arch_preset_ub_cap(arch, params.card_preset); a > 0) {
                ceiling = a;
            }
        }
        if (ceiling == 0 && (common_min_gpu_total(params) >> 20) >= 23552) {
            bool needs_ctx = false;
            const int32_t a = common_arch_ub_ceiling_24g(arch, &needs_ctx);
            const bool waived = (kv_bound && kv_bound[0] == '1') || params.card_preset == "24ink";
            ceiling = needs_ctx && !waived && !(params.n_ctx > 0 && !params.card_preset_ctx_default) ? 0 : a;
        }
        if (ceiling > 0 && ceil_env && atoi(ceil_env) > 0) {
            ceiling = std::max(64, std::min(65536, atoi(ceil_env)));
        }
        if ((!ladder || !ladder[0] || strcmp(ladder, "0") != 0) && ceiling > params.n_ubatch) {
            params.ub_ceiling_lost = ceiling;
            params.ub_lost_by = params.ubatch_size_explicit ? "-ub " + std::to_string(params.n_ubatch) : "-b " + std::to_string(params.n_batch);
        }
    }
    // Plan Compact Partial MoE Drafter placement (10-12 GB cards, general across built-in MoE MTP & -md MoE drafters)
    // before fit & model load so both --fit dry-run and real allocation keep drafter routed experts in host RAM.
    common_speculative_plan_compact_moe(params);

    // Protect fit env mutations (LLAMA_MOE_ARENA, LLAMA_MOEPLACE, LLAMA_ELASTIC_KV_*) across the fit probe +
    // model load window so concurrent common_init_from_params() calls in the same process cannot race.
    std::unique_lock<std::recursive_mutex> fit_env_lock(common_fit_env_mutex());
    // V1 FIT: a drafter that WE switched on must not cost GPU layers, context or experts on the card. Off with
    // LLAMA_FIT_DRAFTER_LADDER=0; never used with a card preset, -ngl, --fit off or a user-given --spec-type / -md.
    const char * fd_env = getenv("LLAMA_FIT_DRAFTER_LADDER");
    const bool fd_on = !(fd_env && fd_env[0] == '0') && params.fit_params && params.n_gpu_layers == -1 &&
        params.card_preset.empty() && !params.n_cpu_moe_auto && common_params_should_fit_device_memory(params) &&
        (params.speculative.auto_family_default || params.speculative.auto_file_default ||
         params.speculative.auto_qwen4_dflash2);
    // [FIT-UB] An auto-raised n_ubatch (>512, e.g. 4096) scales sliding-window (iSWA) KV buffers proportionally to
    // (n_swa + n_ubatch) * n_parallel and can push layers off the GPU when the card is near capacity. Step an
    // auto-raised n_ubatch down (4096 -> 2048 -> 1024 -> 512) before accepting layer offload or context cuts.
    // Also with a user -ngl (the fit keeps those layers, a smaller auto ub is what lets them fit); not with -ngl 0.
    // Kill switch: LLAMA_FIT_UB_STEPDOWN=0 or LLAMA_DEFAULTS=legacy.
    const char * fub_env = getenv("LLAMA_FIT_UB_STEPDOWN");
    const bool fub_on = ((fub_env && fub_env[0]) ? (atoi(fub_env) != 0) : !ggml_defaults_legacy()) &&
        params.n_ubatch_auto && params.n_ubatch > 512 && params.fit_params && params.n_gpu_layers != 0 &&
        params.card_preset.empty() && !params.n_cpu_moe_auto && common_params_should_fit_device_memory(params);
    // [FIT-CELLS] LLAMA_FIT_CACHE_MARGIN=1 (off): see the step before the drafter ladder. With a sparse attention map (LSA) other limits hold
    const char * cm_env = getenv("LLAMA_FIT_CACHE_MARGIN");
    const bool cm_on = cm_env && atoi(cm_env) != 0 && params.fit_params && params.n_ctx == 0 && (uint32_t) params.fit_params_min_ctx != UINT32_MAX &&
        params.card_preset.empty() && !params.n_cpu_moe_auto && common_get_env("LLAMA_LSA_MODE").find("quest") == std::string::npos && // selects without a map
        common_params_should_fit_device_memory(params);
    const std::string cm_lsa = common_get_env("LLAMA_LSA_MODE"); // the modes that need a map, as in llama_lsa_cfg_from_env
    const bool cm_map = !common_get_env("LLAMA_LSA_MAP").empty() && common_card_preset_lsa_map_missing().empty() &&
        (cm_lsa == "key" || cm_lsa == "lsa" || cm_lsa == "1" || cm_lsa == "pos" || cm_lsa == "lsa-pos" || cm_lsa == "oracle" || cm_lsa == "lsa-oracle" ||
         cm_lsa == "mass" || cm_lsa == "lsa-mass");
    // LLAMA_FIT_COUNT_GROWTH=1 (off): the fit chooses the context, so it leaves room for what comes after the start.
    // Every card: a tiered KV cache begins with its whole free-memory line beside the metadata of a full context (llama_kv_tier_fit_bytes); it is
    // told what the fit leaves free anyway. On larger cards 64 MiB of that are used by the start itself, where no buffer of the fit shows them.
    // Cards below 16 GiB: the stack of the largest attention kernel (compute units * 1,536 threads * 544 bytes: 67 MiB on an RTX 3090 Ti, 54 on a
    // 3080, 22 on a 3060) and one step of the prompt buffer (31 MiB, 256 -> 384 rows), at least 128 MiB. The sum passes 128 MiB only above 120
    // compute units, more than any card of this class has. Models with experts size their cache by rules of their own.
    // LLAMA_FIT_COUNT_GROWTH=2: the same, and with several users the context is what the card holds with the whole cache on it. Cells in host
    // memory cross the bus in every round of replies, those of all users: full slots then answer several times slower. -c allows more.
    // That fit runs without the tier: --kv-tier auto counts at least 1 GiB beside the cache, so with small work buffers it would take over
    // although all cells fit, and send some of them away. Not for attention that reads few cells of the host, a shared pool or a chosen --kv-tier.
    bool late_set = false, covered_set = false;
    const auto count_growth_end = [&]() { // the fits of other models are not concerned
        if (late_set) {
            common_set_env("LLAMA_FIT_COUNT_SCRATCH", "");
        }
        if (covered_set) {
            common_set_env("LLAMA_FIT_COUNT_COVERED_MIB", "");
        }
        late_set = covered_set = false;
    };
    const struct at_return { // a load that ends early
        const std::function<void()> end;
        ~at_return() { end(); }
    } count_growth_guard { count_growth_end };
    const bool count_growth = llama_fit_count_growth() && params.fit_params && params.n_ctx == 0 && params.card_preset.empty() &&
        common_params_should_fit_device_memory(params) && common_min_gpu_total(params) > 0 && common_get_gguf_info(params.model.path).n_expert == 0;
    // With -c as well: a cache without sparse attention may give cells back down to 2,048 while its metadata grows. With the default floor of
    // 51,072 cells it stops there, and a full context ends below the reserve.
    bool reads_all   = false; // every round reads every cell
    bool whole_cache = false; // LLAMA_FIT_COUNT_GROWTH=2 for this start
    if (llama_fit_count_growth() && params.fit_params && params.card_preset.empty() && (cm_lsa.empty() || cm_lsa == "none" || cm_lsa == "off" || cm_lsa == "0")) {
        const common_gguf_info info = common_get_gguf_info(params.model.path);
        reads_all = info.n_expert == 0 && info.indexer_top_k == 0 && !common_gguf_qsa_clock_capable(info);
    }
    if (reads_all && common_get_env("LLAMA_KV_TIER_FLOOR_CELLS").empty() && common_get_env("LLAMA_LSA_KEEP_MIN_CELLS").empty()) {
        // stays: the cache reads it once, when the first context is made. As for every setting of the tier, that holds for all models of the process
        common_set_env("LLAMA_KV_TIER_FLOOR_CELLS", "2048");
    }
    // -c 0 asks for the full context, which only the tier can hold where the card cannot
    if (count_growth && reads_all && (uint32_t) params.fit_params_min_ctx != UINT32_MAX && params.n_parallel > 1 && !params.kv_unified &&
            params.kv_tier_mode < 0 && common_get_env("LLAMA_KV_TIER").empty() &&
            std::atoi(common_get_env("LLAMA_FIT_COUNT_GROWTH").c_str()) == 2) {
        whole_cache = true;
        params.kv_tier_mode = 2; // off
        common_set_env("LLAMA_FIT_COUNT_COVERED_MIB", "-1"); // the whole cache, see kv_tier_fit_estimate and common_fit_vram_targets
        covered_set = true;
    }
    const auto count_covered = [&]() { // for a cache with the tier
        const bool small = common_min_gpu_total(params) < (size_t(16) << 30);
        if (small && common_get_env("LLAMA_FIT_COUNT_SCRATCH").empty()) {
            common_set_env("LLAMA_FIT_COUNT_SCRATCH", "128");
            late_set = true;
        }
        common_set_env("LLAMA_FIT_COUNT_COVERED_MIB", "1"); // for common_fit_count_keep
        const std::vector<size_t> targets = common_fit_detect_targets(params, std::max(1, params.n_parallel));
        const int64_t target_mib = targets.empty() ? 0 : int64_t(*std::min_element(targets.begin(), targets.end()) >> 20);
        const int64_t late_mib   = small ? std::max(0, std::atoi(common_get_env("LLAMA_FIT_COUNT_SCRATCH").c_str())) : -64;
        common_set_env("LLAMA_FIT_COUNT_COVERED_MIB", std::to_string(std::max<int64_t>(1, target_mib + late_mib)));
        covered_set = true;
    };
    if (count_growth && !whole_cache) {
        count_covered();
    }
    // [FIT-REPLAY] LLAMA_FIT_REPLAY (1 with a given context and without LLAMA_DEFAULTS=legacy, and with LLAMA_FIT_COUNT_GROWTH; else 0): several slots, a hybrid model. The drafter keeps one more copy of the recurrent state
    // for every token it drafts: 27B, four users, n-max 4: 2,992 instead of 598 MiB. --gdn-replay keeps one state a user and small records
    // instead (801 MiB), as the 24dense preset does with several slots. 1 = tried before a default drafter is given up, taken only if the whole cache stays on the card; 2 = from the start.
    // Only qwen35: there one state a user is enough and users with different replays share a round (LLAMA_GDN_REPLAY_LANES, on)
    const char * fr_env = getenv("LLAMA_FIT_REPLAY");
    // Without a context (-c) the fit would shorten it for the drafter (27B Q5_K_XL, 24 GB, four users: 262,144 -> 56,576 tokens a user), and a
    // prompt that fits today would be refused. To turn it on there too: drop the n_ctx test below
    // LLAMA_FIT_COUNT_GROWTH turns it on as well, for one user too
    const int  replay_asked = fr_env ? atoi(fr_env) : ((params.n_ctx > 0 && !ggml_defaults_legacy()) || count_growth) ? 1 : 0;
    // 1 needs one GPU: the fit measures the cells left in host memory (kv_over) on one card only; with more it reads 0 and replay could be
    // taken with old cells in host memory
    const int  replay_mode  = replay_asked == 1 && params.split_mode != LLAMA_SPLIT_MODE_NONE && common_fit_active_gpu_count(params) > 1 ? 0 : replay_asked;
    const bool replay_known = (params.n_parallel > 1 || count_growth || replay_mode == 2) && params.split_mode != LLAMA_SPLIT_MODE_TENSOR && params.speculative.need_n_rs_seq() > 0 &&
        !params.gdn_replay_explicit && common_arch_of_model(params.model.path) == "qwen35";
    if (replay_mode == 2 && replay_known && !params.gdn_replay) {
        params.gdn_replay = true;
        LOG_INF("speculative: --gdn-replay for %d users (one recurrent state a user instead of %u); LLAMA_FIT_REPLAY=0 = off\n",
                params.n_parallel, params.speculative.need_n_rs_seq() + 1);
    }
    // Several users without -c (LLAMA_FIT_USERS_CTX, 1; 0 or LLAMA_DEFAULTS=legacy = off): the context is what the card holds with its
    // cache, so that no old cells go to host memory as the slots fill. With sparse attention (LSA, or the model's own) it is 262,144 a user
    // and the tiered cache takes the rest. Applied after the steps below, see common_fit_users_ctx_pick
    common_fit_users_ctx_opt uc;
    {
        const char * e = getenv("LLAMA_FIT_USERS_CTX");
        uc.enabled     = e && *e ? std::strcmp(e, "0") != 0 : !ggml_defaults_legacy();
    }
    uc.n_users     = uint32_t(std::max(1, params.n_parallel));
    uc.ctx_given   = params.n_ctx != 0 || (uint32_t) params.fit_params_min_ctx == UINT32_MAX || !params.card_preset.empty();
    uc.fit_on      = params.fit_params && common_params_should_fit_device_memory(params) && common_min_gpu_total(params) > 0;
    uc.kv_unified  = params.kv_unified;
    uc.tier_chosen = params.kv_tier_mode >= 0 || !common_get_env("LLAMA_KV_TIER").empty();
    uc.tier_off    = common_fit_kv_tier_off(params.kv_tier_mode, common_get_env("LLAMA_KV_TIER"));
    uc.lsa_on      = common_fit_lsa_on(cm_lsa, !common_get_env("LLAMA_LSA_MAP").empty() && common_card_preset_lsa_map_missing().empty());
    common_fit_users_ctx_kind uc_kind = common_fit_users_ctx_rule(uc);
    common_gguf_info uc_info;
    uc.sparse_arch = true; // the file is read only if sparse attention of its own can make a difference
    const bool uc_read = common_fit_users_ctx_rule(uc) != COMMON_FIT_USERS_CTX_AS_BEFORE;
    uc.sparse_arch = false;
    if (uc_read) {
        uc_info        = common_get_gguf_info(params.model.path);
        uc.sparse_arch = common_fit_sparse_arch(uc_info.indexer_top_k, uc_info.indexer_n_head, uc_info.has_qsa_clock_pool);
        uc_kind        = common_fit_users_ctx_rule(uc);
    }
    if (whole_cache) {
        uc_kind = COMMON_FIT_USERS_CTX_AS_BEFORE; // LLAMA_FIT_COUNT_GROWTH=2 has done it
    }
    const bool save_pre_fit = fd_on || fub_on || cm_on;
    common_params params_pre_fd        = save_pre_fit ? params : common_params{};
    const std::string pre_fd_arena     = save_pre_fit ? common_get_env("LLAMA_MOE_ARENA") : std::string{};
    const std::string pre_fd_mupct     = save_pre_fit ? common_get_env("LLAMA_ELASTIC_KV_MU_PCT") : std::string{};
    const std::string pre_fd_keep      = save_pre_fit ? common_get_env("LLAMA_ELASTIC_KV_KEEP_MIB") : std::string{};
    const std::string pre_fd_res_env     = save_pre_fit ? common_get_env("LLAMA_MOE_CACHE_AUTO_RESERVE_MIB") : std::string{};
    const std::string pre_fd_res_dev_env = save_pre_fit ? common_get_env("LLAMA_MOE_CACHE_AUTO_RESERVE_DEV_MIB") : std::string{};
    const std::string pre_fd_res_g       = g_moe_cache_auto_reserve_mib;
    common_fit_outcome fd_first;
    // [FIT-ORDER] A context that nobody asked for shrinks to --fit-ctx before a layer leaves, and stays that small even when the layer
    // leaves all the same: a cache that grows as it fills costs next to nothing at the start, so 32,768 -> 4,096 tokens freed 1 MiB where
    // 88 were missing (Qwen2.5 7B Q8_0 on 8 GB). So, by LLAMA_FIT_KEEP_CTX, the context stops at common_fit_ctx_floor in such a start, then
    // 1 = the cache goes to host memory and layers only after it, 2 = layers go and take their part of the cache along, 3 = layers go and the
    // SJ-KVaRN cache of all layers stays on the card at its full size (one GPU; default). 0 = off, also with LLAMA_DEFAULTS=legacy.
    const bool   ctx_asked = params.n_ctx != 0 || (uint32_t) params.fit_params_min_ctx == UINT32_MAX; // -c: 3 keeps the cache on the card at that size
    const int    keep_all  = params.fit_params &&
        params.n_gpu_layers == -1 && params.card_preset.empty() && !params.no_kv_offload && !params.n_cpu_moe_auto &&
        common_params_should_fit_device_memory(params) ? common_fit_keep_ctx_mode(getenv("LLAMA_FIT_KEEP_CTX"), ggml_defaults_legacy()) : 0;
    const int    keep_mode = ctx_asked ? 0 : keep_all;
    const bool snap = params.speculative.auto_qwen4_dflash2 || params.sj_kvarn_default || keep_mode > 0 ||
        uc_kind != COMMON_FIT_USERS_CTX_AS_BEFORE;
    // V1-GENERIC: the drafter of an unlisted architecture must never cost context. The memory fit of this start runs once with
    // it and once without; a smaller context, fewer layers or more experts in host memory with it, and the start goes on as one without a drafter.
    // (also with -ngl at or above all layers, where the ladder below does not run)
    if (params.speculative.auto_base_default && common_params_should_fit_device_memory(params)) {
        common_fit_env_snapshot env;
        env.save();
        const auto try_fit = [&](bool drafter) {
            common_params p = params;
            if (!drafter) {
                common_speculative_drop_default(p.speculative);
                p.draft_window_ladder.clear();
            }
            auto mp = common_model_params_to_llama(p);
            auto cp = common_context_params_to_llama(p);
            common_fit_outcome o;
            try {
                common_fit_apply(p, mp, cp, nullptr, nullptr, nullptr, nullptr, &o);
            } catch (const std::exception & e) {
                LOG_WRN("%s: %s\n", __func__, e.what());
                o = {};
            }
            env.restore();
            return o;
        };
        common_fit_outcome       with    = try_fit(true);
        const common_fit_outcome without = try_fit(false);
        const auto layers = [](const common_fit_outcome & o) { return o.n_gpu_layers < 0 ? INT32_MAX : o.n_gpu_layers; };
        const auto loses = [&]() {
            const bool experts = with.n_tbo > without.n_tbo || with.n_cpu_moe > without.n_cpu_moe; // more tensors in host memory
            return !with.success || with.n_ctx < without.n_ctx || (without.success && (layers(with) < layers(without) || experts));
        };
        // the deeper draft of the confidence stop keeps more rollback states: try the row's depth before giving the drafter up
        if (loses() && common_speculative_shallow_default(params.speculative)) {
            env.save();
            with = try_fit(true);
        }
        if (loses()) {
            LOG_WRN("speculative: default drafter off: context %u with it, %u without it (layers %d and %d, -1 = all; tensors kept off the "
                    "card %zu and %zu, expert layers %u and %u); --spec-type draft-mtp-adaptive forces it\n", with.n_ctx, without.n_ctx,
                    with.n_gpu_layers, without.n_gpu_layers, with.n_tbo, without.n_tbo, with.n_cpu_moe, without.n_cpu_moe);
            common_speculative_drop_default(params.speculative);
            params.draft_window_ladder.clear();
        }
    }
    const common_params params_pre_df2 = snap ? params : common_params{};
    const std::string pre_df2_arena   = snap ? common_get_env("LLAMA_MOE_ARENA") : std::string{};
    const std::string pre_df2_mupct   = snap ? common_get_env("LLAMA_ELASTIC_KV_MU_PCT") : std::string{};
    const std::string pre_df2_keep    = snap ? common_get_env("LLAMA_ELASTIC_KV_KEEP_MIB") : std::string{};
    const std::string pre_df2_res_env     = snap ? common_get_env("LLAMA_MOE_CACHE_AUTO_RESERVE_MIB") : std::string{};
    const std::string pre_df2_res_dev_env = snap ? common_get_env("LLAMA_MOE_CACHE_AUTO_RESERVE_DEV_MIB") : std::string{};
    const std::string pre_df2_res_g       = g_moe_cache_auto_reserve_mib;

    // for the warning after the last fit: what was asked for, when the context comes from -c (0 = the full one)
    const char * ch_env = getenv("LLAMA_FIT_CTX_HINT");
    const bool ch_on = !(ch_env && ch_env[0] == '0') && params.fit_params && !params.card_preset_ctx_default &&
        (params.n_ctx > 0 || (uint32_t) params.fit_params_min_ctx == UINT32_MAX) && !params.n_cpu_moe_auto &&
        common_params_should_fit_device_memory(params);
    const common_params params_asked = ch_on ? params : common_params{};
    common_fit_env_snapshot env_asked;
    env_asked.save();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);
    bool user_tensor_split_set = false;
    for (size_t i = 0; i < llama_max_devices(); ++i) {
        if (params.tensor_split[i] != 0.0f) {
            user_tensor_split_set = true;
            break;
        }
    }
    // Upfront balancing is intentionally skipped when --fit is off because per-card margins,
    // vision projector room, and drafter allocations are unmeasured without the fit dry-run.
    bool verify_compact_fit_safe = false;

    // COPYFIX item 2 (LLAMA_RTB_COPYCTL_RSBUDGET, on unless 0): copy-first on a DFlash target raises n_rs_seq to the
    // span cap (32), and on dense Qwen 27B each recurrent snapshot is a full GDN state (~144 MiB), so the raise
    // (+2.7 GiB measured) did not fit the 24dense preset at 262K (model load OOM). With the budget the fit runs at the
    // drafter's own n_rs_seq, and after the model loads only the snapshots that fit the fit's verified headroom are
    // added (the server caps copy spans at n_rs_seq). DSpark (Inkling short-conv snapshots, a few KiB) is unchanged.
    // Headroom is only known from a card-preset fit (verified_free_min). With the fit off (the 24dense DSpine row has
    // "fit": "off") or without a preset there is no verified headroom, so no snapshot is added and copy spans stay at
    // the drafter's own n_rs_seq (n-max 7 on 24dense): copy-first then fits wherever copy-off fits. Longer spans on
    // dense 27B need cheaper snapshots (GDNCOPY-SNAP), not more VRAM.
    auto compute_rs_copy_want = [&]() -> uint32_t {
        uint32_t want = 0;
        const auto & types = params.speculative.types;
        const bool dflash = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != types.end();
        const char * env = std::getenv("LLAMA_RTB_COPYCTL_RSBUDGET");
        const bool budget_off = env != nullptr && (!strcmp(env, "0") || !strcmp(env, "off") || !strcmp(env, "false") || !strcmp(env, "no"));
        if (!budget_off && dflash && params.speculative.copy_first > 0 && params.speculative.n_rs_seq_override < 0) {
            auto spec_base = params.speculative;
            spec_base.copy_first = 0;
            const uint32_t base = spec_base.need_n_rs_seq();
            if (base > 0 && cparams.n_rs_seq > base) {
                want             = cparams.n_rs_seq;
                cparams.n_rs_seq = base;
            }
        }
        return want;
    };
    uint32_t rs_copy_want = compute_rs_copy_want();
    size_t fit_headroom = 0; // bytes the fit verified free beyond its margin (0 = not verified)
    int64_t no_host_room_ctx = -1; // set by the first fit that finds no host memory for old cells of the KV cache

    // fork (INKUB): 24ink with the auto ceiling asks the fit for its verified headroom too (read-only out value)
    const bool ink_ub_check = params.card_preset == "24ink" && params.n_ubatch_auto && cparams.n_ubatch > 1024;
    bool dflash2_fit_ok = true;
    bool force_moe_arena_off = false;
    std::optional<common_fit_probe_scope> probe_scope(std::in_place); // one for all fits of this start, ends before the load
    std::string fub_first_err; // the first fit failed at the auto ub: the [FIT-UB] rungs below retry, else this error stands
    bool fit_ok = false; // did any fit of this start succeed
    std::string first_fit_err;
    try {
        common_fit_apply(params, mparams, cparams, &verify_compact_fit_safe,
                (rs_copy_want > 0 || ink_ub_check) ? &fit_headroom : nullptr,
                params.speculative.auto_qwen4_dflash2 ? &dflash2_fit_ok : nullptr,
                &force_moe_arena_off, save_pre_fit ? &fd_first : nullptr, &no_host_room_ctx);
        fit_ok = true;
    } catch (const std::exception & e) {
        const bool is_hard_asset_err =
                std::strstr(e.what(), "missing Qwen4 N-gram table") != nullptr;
        if (fd_on && !params.speculative.auto_qwen4_dflash2 && !is_hard_asset_err) {
            // the drafter may be what does not fit: the ladder below retries without it
            LOG_WRN("%s: %s\n", __func__, e.what());
            first_fit_err = e.what();
        } else if (fub_on && !params.speculative.auto_qwen4_dflash2 && !is_hard_asset_err) {
            // e.g. -ngl 99 locks the layers and the auto ub does not fit: the [FIT-UB] rungs below retry at smaller ub
            LOG_WRN("%s: %s (trying a smaller auto ubatch)\n", __func__, e.what());
            fub_first_err = e.what();
            fd_first = {};
        } else if (!params.speculative.auto_qwen4_dflash2 || is_hard_asset_err) {
            // a fit that cannot load the model (e.g. -sm tensor on an architecture without it, or missing --ple) is a load failure: the
            // caller sees no model and exits with its error, instead of an uncaught exception aborting the tool (rc 134)
            LOG_ERR("%s: %s\n", __func__, e.what());
            return;
        }
        dflash2_fit_ok = false;
    }
    if (params.speculative.auto_qwen4_dflash2 && !dflash2_fit_ok) {
        LOG_WRN("%s", "speculative: Qwen4 DFlash 2 companion does not fit cleanly with current VRAM/context headroom; falling back to built-in MTP predictor\n");
        params = params_pre_df2;
        common_set_env("LLAMA_MOE_ARENA", pre_df2_arena);
        common_set_env("LLAMA_ELASTIC_KV_MU_PCT", pre_df2_mupct);
        common_fit_set_elastic_keep_mib(pre_df2_keep);
        common_set_env("LLAMA_MOE_CACHE_AUTO_RESERVE_MIB", pre_df2_res_env);
        common_set_env("LLAMA_MOE_CACHE_AUTO_RESERVE_DEV_MIB", pre_df2_res_dev_env);
        g_moe_cache_auto_reserve_mib = pre_df2_res_g;

        common_speculative_fallback_qwen4_mtp(params);
        if (params.n_outputs_max > 0 && params.speculative.copy_snap && std::getenv("LLAMA_RS_KEEP_BASE") == nullptr) {
            const char * ci = std::getenv("LLAMA_SPEC_COPY_INPLACE");
            if (ci == nullptr || std::strcmp(ci, "0") != 0) {
                common_set_env("LLAMA_RS_KEEP_BASE", "1");
            }
        }
        mparams = common_model_params_to_llama(params);
        cparams = common_context_params_to_llama(params);
        rs_copy_want = compute_rs_copy_want();
        fit_headroom = 0;
        force_moe_arena_off = false;
        try {
            common_fit_apply(params, mparams, cparams, &verify_compact_fit_safe,
                    (rs_copy_want > 0 || ink_ub_check) ? &fit_headroom : nullptr,
                    nullptr, &force_moe_arena_off, save_pre_fit ? &fd_first : nullptr, &no_host_room_ctx);
            fit_ok = true;
        } catch (const std::exception & e) {
            LOG_ERR("%s: %s\n", __func__, e.what());
            return;
        }
    }
    // fits once more from the state before the first fit, with another auto ubatch (n_ctx > 0: at that context, kv_tier >= 0: with that
    // --kv-tier mode); the speculative settings stay as `from` settled them
    auto try_ub_rung = [&](const common_params & from, int32_t cand_ub, uint32_t n_ctx = 0, int32_t kv_tier = -1) -> common_fit_outcome {
        params = params_pre_fd;
        common_set_env("LLAMA_MOE_ARENA", pre_fd_arena);
        common_set_env("LLAMA_ELASTIC_KV_MU_PCT", pre_fd_mupct);
        common_fit_set_elastic_keep_mib(pre_fd_keep);
        common_set_env("LLAMA_MOE_CACHE_AUTO_RESERVE_MIB", pre_fd_res_env);
        common_set_env("LLAMA_MOE_CACHE_AUTO_RESERVE_DEV_MIB", pre_fd_res_dev_env);
        g_moe_cache_auto_reserve_mib = pre_fd_res_g;
        params.speculative           = from.speculative;
        params.n_outputs_max         = from.n_outputs_max;
        params.n_outputs_max_per_seq = from.n_outputs_max_per_seq;
        params.n_ubatch              = cand_ub;
        params.n_ctx                 = n_ctx > 0 ? n_ctx : params.n_ctx;
        params.kv_tier_mode          = kv_tier >= 0 ? kv_tier : params.kv_tier_mode;
        params.n_batch               = std::max(params.n_batch, cand_ub);
        const bool saved_ub_auto     = params.n_ubatch_auto;
        params.n_ubatch_auto         = false;
        mparams = common_model_params_to_llama(params);
        cparams = common_context_params_to_llama(params);
        rs_copy_want = compute_rs_copy_want();
        fit_headroom = 0;
        force_moe_arena_off = false;
        common_fit_outcome o;
        try {
            common_fit_apply(params, mparams, cparams, &verify_compact_fit_safe,
                    (rs_copy_want > 0 || ink_ub_check) ? &fit_headroom : nullptr,
                    nullptr, &force_moe_arena_off, &o, &no_host_room_ctx);
            fit_ok = true;
        } catch (const std::exception & e) {
            LOG_WRN("%s: [FIT-UB] rung -ub %d failed: %s\n", __func__, cand_ub, e.what());
            o = {};
        }
        params.n_ubatch_auto = saved_ub_auto;
        return o;
    };
    if (fub_on) {
        size_t tbo_asked_ub = 0;
        for (const auto & t : params_pre_fd.tensor_buft_overrides) {
            if (t.pattern == nullptr) {
                break;
            }
            tbo_asked_ub++;
        }
        const uint32_t ctx_asked_ub = params_pre_fd.n_ctx;
        if (!common_fit_outcome_clean(fd_first, ctx_asked_ub, params_pre_fd.n_gpu_layers, tbo_asked_ub)) {
            const common_params      orig_params  = params;
            const common_fit_outcome orig_outcome = fd_first;

            common_fit_outcome best_o = fd_first;
            const int32_t settled_ub = params.n_ubatch;
            int32_t best_ub = settled_ub;
            bool picked_smaller = false;

            for (int32_t cand_ub = settled_ub / 2; cand_ub >= 512; cand_ub /= 2) {
                const common_fit_outcome cand_o = try_ub_rung(orig_params, cand_ub);
                if (common_fit_outcome_better(cand_o, best_o, ctx_asked_ub)) {
                    best_o = cand_o;
                    best_ub = cand_ub;
                    picked_smaller = true;
                    if (common_fit_outcome_clean(best_o, ctx_asked_ub, params_pre_fd.n_gpu_layers, tbo_asked_ub)) {
                        break;
                    }
                }
            }
            if (picked_smaller) {
                if (params.n_ubatch != best_ub) {
                    best_o = try_ub_rung(orig_params, best_ub);
                }
                LOG_WRN("%s: [FIT-UB] auto ubatch %d -> %d to keep layers/context on GPU "
                        "(layers %d -> %d, ctx %u -> %u; -1 = all layers; LLAMA_FIT_UB_STEPDOWN=0 disables)\n",
                        __func__, params_pre_fd.n_ubatch, best_ub,
                        orig_outcome.n_gpu_layers, best_o.n_gpu_layers,
                        orig_outcome.n_ctx, best_o.n_ctx);
                params_pre_fd.n_ubatch = best_ub;
                params_pre_fd.n_batch  = std::max(params_pre_fd.n_batch, best_ub);
                fd_first = best_o;
            } else if (!fub_first_err.empty()) {
                LOG_ERR("%s: %s\n", __func__, fub_first_err.c_str());
                return;
            } else {
                fd_first = try_ub_rung(orig_params, settled_ub);
            }
        }
    }
    // [FIT-SLOTS] LLAMA_FIT_SLOTS=1 (off until chosen): several slots with a cache each. The tiered cache keeps the full
    // context of every slot by sending old cells to host memory; the kernels that decode a slot's rows in one launch do not
    // read those, and a full card drops the prompt ubatch to 512. Each slot also has a ring of open rows sized for two ubatches.
    // So: the largest ubatch, not under 1024, at which all of it stays on the card, else (no -c given) the largest context at 1024 rows,
    // not under 16,384 cells a slot, without the tier. Neither: as before
    const char * fs_env = getenv("LLAMA_FIT_SLOTS");
    const bool fs_on = fub_on && fs_env && atoi(fs_env) != 0 && params_pre_fd.n_parallel > 1 &&
        !params_pre_fd.kv_unified && params_pre_fd.kv_tier_mode <= 0 && common_get_env("LLAMA_KV_TIER").empty() &&
        fd_first.success && fd_first.kv_over > 0 &&
        common_get_gguf_info(params_pre_fd.model.path).indexer_top_k == 0; // attention on selected cells only: its kernels read host cells too
    if (fs_on) {
        const common_params from = params;
        const common_fit_outcome had = fd_first;
        const uint32_t n_ctx_had = cparams.n_ctx;
        const uint32_t align     = 256u * (uint32_t) params_pre_fd.n_parallel;
        constexpr int32_t  ub_min   = 1024;
        constexpr uint32_t slot_min = 16384;
        // the fit does not see what a drafter adds after it (short output layer, staging: 253 MiB on a 27B); without room for it the prompts
        // drop to 512 rows
        const int64_t spare = params_pre_fd.speculative.has_dft() || params_pre_fd.speculative.types !=
            std::vector<enum common_speculative_type>{ COMMON_SPECULATIVE_TYPE_NONE } ? int64_t(288) << 20 : 0;
        int32_t  ub    = 0;
        uint32_t n_ctx = 0;
        int64_t  over  = had.kv_over;
        const auto kept = [&](const common_fit_outcome & o) { return o.success && o.n_gpu_layers == had.n_gpu_layers && o.n_cpu_moe == 0; };
        if (had.n_cpu_moe == 0) {
            for (int32_t cand = from.n_ubatch / 2; cand >= ub_min && ub == 0; cand /= 2) {
                const auto o = try_ub_rung(from, cand, n_ctx_had);
                if (kept(o)) {
                    over = o.kv_over;
                    if (over <= 0) {
                        ub    = cand;
                        n_ctx = n_ctx_had;
                    }
                }
            }
            if (ub == 0 && params_pre_fd.n_ctx == 0) {
                const int32_t cand = std::min(ub_min, from.n_ubatch);
                n_ctx = common_fit_slots_ctx(n_ctx_had, over, slot_min*(uint32_t) params_pre_fd.n_parallel, align, [&](uint32_t n) {
                    const auto o = try_ub_rung(from, cand, n);
                    return kept(o) ? o.kv_over + spare : INT64_MAX;
                });
                ub = n_ctx > 0 ? cand : 0;
            }
        }
        common_fit_outcome o;
        for (int i = 0; ub > 0 && i < 4 && !kept(o); ++i) { // without the tier the whole cache counts
            o = try_ub_rung(from, ub, n_ctx - i*2*align, /*kv_tier =*/ 2);
        }
        if (kept(o)) {
            LOG_INF("%s: [FIT-SLOTS] %d slots: the whole KV cache stays on the GPU with ub %d -> %d and ctx %u -> %u (%u a slot); before, %" PRId64
                    " MiB of it would have gone to host memory (-c / -ub / --kv-tier on choose otherwise; LLAMA_FIT_SLOTS=0 disables)\n", __func__,
                    params_pre_fd.n_parallel, from.n_ubatch, ub, n_ctx_had, cparams.n_ctx, cparams.n_ctx/(uint32_t) params_pre_fd.n_parallel, had.kv_over >> 20);
            params_pre_fd.n_ubatch = ub;
            fd_first = o;
        } else {
            fd_first = try_ub_rung(from, from.n_ubatch);
        }
    }
    // [FIT-CELLS] LLAMA_FIT_CACHE_MARGIN=1 (off until tested): without -c the context is the largest whose START fits, but a tiered cache then
    // grows into the margin and most of a long chat is read from host memory (Glimmer 30B on 10 GB: 568,064 tokens, 80 MiB free, 26 tok/s at
    // 100,000 tokens where 250,112 gave 52). So the context shrinks until its newest 102,400 cells fit beside the margin and the prompt's work
    // memory, never below common_fit_cells_ctx_min. The cache itself keeps the margin by the same switch (llama_kv_tier_margin_floor).
    // With a sparse attention map the chat reads few cells from host memory, so fewer count, but the start fills the card and the index and the
    // work memory then come out of the margin (Glimmer 30B on 10 GB: 628,992 tokens, 34 MiB free). At most 262,144 tokens then
    // on cards up to 12 GB. Larger cards keep the context if nothing lacks.
    // A cache that is wholly on the card gives up only what the driver takes late (left == 0: nothing measured, several cards).
    // A later refit from params_pre_fd would start without -c again: the drafter ladder below runs only after an unclean fit, and that one has
    // already gone to the least context.
    const bool cm_whole = cm_on && fd_first.kv_over <= 0 && fd_first.left != 0 && common_fit_whole_lack(fd_first) > 0;
    if (cm_on && fd_first.success && (fd_first.kv_over > 0 || cm_whole) && params_pre_fd.n_gpu_layers < 0 && !fd_first.moe && fd_first.n_cpu_moe == 0 &&
        (params_pre_fd.n_parallel <= 1 || params_pre_fd.kv_unified)) {
        const common_params      from = params;
        const common_fit_outcome had  = fd_first;
        const uint32_t align = 256u * (uint32_t) std::max(1, params_pre_fd.n_parallel);
        const uint32_t n_min = std::max(common_fit_cells_ctx_min(common_min_gpu_total(params) >> 20,
                common_get_gguf_info(params_pre_fd.model.path).n_ctx_train, align), (uint32_t) std::max(0, params_pre_fd.fit_params_min_ctx)); // --fit-ctx
        const auto     kept  = [&](const common_fit_outcome & o) { return o.success && o.n_gpu_layers == had.n_gpu_layers && o.n_tbo == had.n_tbo; };
        const int64_t  floor = std::min<int64_t>(std::atoll(common_get_env("LLAMA_LSA_KEEP_MIN_CELLS").c_str()), had.n_ctx); // set by hand
        const uint32_t cells = cm_map ? COMMON_FIT_CELLS_ON_CARD_MAP + (uint32_t) std::max<int64_t>(0, floor - 51072) : COMMON_FIT_CELLS_ON_CARD;
        const auto     lack  = [&](const common_fit_outcome & o) { return cm_whole ? common_fit_whole_lack(o) : common_fit_cells_lack(o, cells); };
        const uint32_t most  = common_fit_cells_ctx_most(common_min_gpu_total(params) >> 20, had.n_ctx, cm_map && !cm_whole);
        const uint32_t n     = common_fit_cells_ctx(had.n_ctx, n_min, most, align, [&](uint32_t c) {
            const auto o = c == had.n_ctx ? had : try_ub_rung(from, from.n_ubatch, c);
            return kept(o) ? lack(o) : INT64_MAX;
        });
        if (n < had.n_ctx) {
            const auto o = try_ub_rung(from, from.n_ubatch, n);
            if (kept(o)) {
                const int64_t still = lack(o);
                LOG_WRN("fit: context %u instead of %u, so that a long chat %s%s; -c %u gives the larger one, "
                        "LLAMA_FIT_CACHE_MARGIN=0 = off\n", o.n_ctx, had.n_ctx, cm_map || cm_whole ? "leaves the margin free" : "keeps its cells on the GPU",
                        still > 0 ? string_format(" (%" PRId64 " MiB still lack for %u tokens)", still >> 20, cm_whole ? o.n_ctx : cells).c_str() : "", had.n_ctx);
                fd_first = o;
            } else {
                fd_first = try_ub_rung(from, from.n_ubatch);
            }
        }
    }
    const bool fd_drafting = params.speculative.has_dft() ||
        params.speculative.types != std::vector<enum common_speculative_type>{ COMMON_SPECULATIVE_TYPE_NONE };
    if (fd_on && fd_drafting) {
        const common_params params_first = params; // with the draft window (and df2 fallback) already settled
        const uint32_t ctx_asked = params_pre_fd.n_ctx;
        size_t tbo_asked = 0;
        for (const auto & t : params_pre_fd.tensor_buft_overrides) {
            if (t.pattern == nullptr) {
                break;
            }
            tbo_asked++;
        }
        const char * ladder_env = getenv("LLAMA_DEEPCTX_LADDER");
        const bool ub_ladder = params.ub_auto && !(ladder_env && ladder_env[0] == '0');
        // with the dynamic ub ladder the fit prices LLAMA_UB_FIT_ROWS (512) rows, so only a fixed auto ub or a draft
        // ub can be priced above that
        const int32_t draft_ub = params.speculative.draft.n_ubatch >= 0 ? params.speculative.draft.n_ubatch : 0;
        const bool main_over  = params.n_ubatch_auto && !ub_ladder && params.n_ubatch > 512;
        const bool draft_over = draft_ub > 512 && params.speculative.auto_file_default;
        const bool replay_rung = replay_mode == 1 && replay_known && !params_pre_fd.gdn_replay;
        auto fd_fit = [&](common_fit_drafter_rung rung, bool redo_first = false, int32_t ub = 0) -> common_fit_outcome {
            params = params_pre_fd;
            common_set_env("LLAMA_MOE_ARENA", pre_fd_arena);
            common_set_env("LLAMA_ELASTIC_KV_MU_PCT", pre_fd_mupct);
            common_fit_set_elastic_keep_mib(pre_fd_keep);
            common_set_env("LLAMA_MOE_CACHE_AUTO_RESERVE_MIB", pre_fd_res_env);
            common_set_env("LLAMA_MOE_CACHE_AUTO_RESERVE_DEV_MIB", pre_fd_res_dev_env);
            g_moe_cache_auto_reserve_mib = pre_fd_res_g;
            // keep the drafter settings the first fit settled on (draft window, Qwen4 DFlash 2 fallback); with replay there is room again
            // for the longer draft window that the first fit gave up
            if (rung != COMMON_FIT_RUNG_REPLAY || redo_first) {
                params.speculative = params_first.speculative;
            }
            params.n_outputs_max         = params_first.n_outputs_max;
            params.n_outputs_max_per_seq = params_first.n_outputs_max_per_seq;
            if (!redo_first) {
                if (main_over) {
                    params.n_ubatch = 512;
                }
                if (draft_over) {
                    params.speculative.draft.n_ubatch = 512;
                }
                if (rung == COMMON_FIT_RUNG_REPLAY) {
                    params.gdn_replay = true;
                    if (ub > 0) { // priced as in try_ub_rung
                        params.n_ubatch      = ub;
                        params.n_ubatch_auto = false;
                    }
                }
                if (rung == COMMON_FIT_RUNG_DROP) {
                    auto & spec = params.speculative;
                    spec.types               = { COMMON_SPECULATIVE_TYPE_NONE };
                    spec.draft.mparams       = {};
                    spec.draft.dflash        = false;
                    spec.draft.compact_moe             = false;
                    spec.draft.compact_moe_load_mode   = 0;
                    spec.draft.compact_moe_cache_mib   = 0;
                    spec.draft.compact_moe_reserve_mib = 0;
                    spec.draft.compact_moe_non_exp_mib = 0;
                    spec.draft.compact_moe_exp_mib     = 0;
                    spec.auto_family_default = false;
                    spec.auto_base_default   = false;
                    spec.auto_file_default   = false;
                    spec.auto_qwen4_dflash2  = false;
                    spec.default_dropped     = true;
                    params.draft_window_ladder.clear();
                }
            }
            mparams = common_model_params_to_llama(params);
            cparams = common_context_params_to_llama(params);
            rs_copy_want = compute_rs_copy_want();
            fit_headroom = 0;
            force_moe_arena_off = false;
            common_fit_outcome o;
            try {
                common_fit_apply(params, mparams, cparams, &verify_compact_fit_safe,
                        (rs_copy_want > 0 || ink_ub_check) ? &fit_headroom : nullptr,
                        nullptr, &force_moe_arena_off, &o, &no_host_room_ctx);
                fit_ok = true;
            } catch (const std::exception & e) {
                LOG_WRN("%s: %s\n", __func__, e.what());
                o = {};
            }
            params.n_ubatch_auto = params_pre_fd.n_ubatch_auto;
            return o;
        };
        std::string drafter_name = "drafter";
        for (const auto type : params.speculative.types) {
            if (type != COMMON_SPECULATIVE_TYPE_NONE) {
                drafter_name = common_speculative_type_to_str(type); // the list may start with "none"
                break;
            }
        }
        // a replay fit is taken only with the whole cache on the card (not with its old cells in host memory)
        bool replay_spills = false;
        const auto choice = common_fit_drafter_ladder(fd_first, ctx_asked, params_pre_fd.n_gpu_layers, tbo_asked,
                common_fit_drafter_rungs(main_over || draft_over, replay_rung),
                [&](common_fit_drafter_rung rung) {
                    const int64_t no_room_before = no_host_room_ctx;
                    const auto clean = [&](const common_fit_outcome & x) {
                        return common_fit_outcome_clean(x, ctx_asked, params_pre_fd.n_gpu_layers, tbo_asked);
                    };
                    common_fit_outcome o = fd_fit(rung);
                    for (int32_t ub = params_pre_fd.n_ubatch/2; rung == COMMON_FIT_RUNG_REPLAY && fub_on && !main_over && ub >= 512 &&
                            !(clean(o) && o.kv_over <= 0); ub /= 2) {
                        o = fd_fit(rung, false, ub);
                    }
                    if (rung == COMMON_FIT_RUNG_REPLAY && !(clean(o) && o.kv_over <= 0)) {
                        replay_spills    = clean(o);
                        o.success        = false;
                        no_host_room_ctx = no_room_before; // the next fit runs as if replay had not been tried
                    }
                    return o;
                });
        switch (choice) {
            case COMMON_FIT_DRAFTER_KEPT:
                break;
            case COMMON_FIT_DRAFTER_KEPT_UBATCH:
                LOG_INF("speculative: %s drafter kept: fits with the ubatch priced at 512 rows\n", drafter_name.c_str());
                break;
            case COMMON_FIT_DRAFTER_KEPT_REPLAY:
                LOG_INF("speculative: %s drafter kept for %d users with --gdn-replay (one recurrent state a user), ubatch %d; LLAMA_FIT_REPLAY=0 = off\n",
                        drafter_name.c_str(), params_pre_fd.n_parallel, params.n_ubatch);
                break;
            case COMMON_FIT_DRAFTER_DROPPED: {
                std::string how = replay_known && !params_pre_fd.gdn_replay && (!replay_rung || replay_spills) ? "--gdn-replay, " : "";
                how += params_pre_fd.sj_kvarn_bits_k == 4 && params_pre_fd.sj_kvarn_bits_v == 4 ? "" : "-ctk sjkvarn4 -ctv sjkvarn4, ";
                how += params_pre_fd.n_parallel > 1 ? "fewer users (-np), " : "";
                LOG_WRN("speculative: default %s drafter OFF: with it the model does not stay whole on the GPU at this context "
                        "(layers %d, ctx %u; without it layers %d, ctx %u; -1 = all layers). To keep it: %sa smaller -c, "
                        "or force it with --spec-type %s (layers may move to the CPU)\n",
                        drafter_name.c_str(), fd_first.n_gpu_layers, fd_first.n_ctx, mparams.n_gpu_layers, cparams.n_ctx, how.c_str(),
                        drafter_name.c_str());
                break;
            }
            case COMMON_FIT_DRAFTER_KEPT_NO_GAIN:
                (void) fd_fit(COMMON_FIT_RUNG_DROP, /*redo_first=*/true);
                LOG_INF("speculative: %s drafter kept: the model is not whole on the GPU without it either\n", drafter_name.c_str());
                break;
        }
    }
    // one more fit from the settings of before, with the ubatch and the drafter that the steps above settled; false: the fit threw
    bool refit_is_trial = false; // a trial that fails is no error of the start
    const auto refit_settled = [&](const common_params & settled, const std::function<void(common_params &)> & edit, common_fit_outcome * o) {
        params = params_pre_df2;
        edit(params);
        common_set_env("LLAMA_MOE_ARENA", pre_df2_arena);
        common_set_env("LLAMA_ELASTIC_KV_MU_PCT", pre_df2_mupct);
        common_fit_set_elastic_keep_mib(pre_df2_keep);
        common_set_env("LLAMA_MOE_CACHE_AUTO_RESERVE_MIB", pre_df2_res_env);
        common_set_env("LLAMA_MOE_CACHE_AUTO_RESERVE_DEV_MIB", pre_df2_res_dev_env);
        g_moe_cache_auto_reserve_mib = pre_df2_res_g;

        params.n_ubatch              = settled.n_ubatch;
        params.n_batch               = settled.n_batch;
        params.speculative           = settled.speculative;
        params.draft_window_ladder   = settled.draft_window_ladder;
        params.gdn_replay            = settled.gdn_replay;
        params.n_outputs_max         = settled.n_outputs_max;
        params.n_outputs_max_per_seq = settled.n_outputs_max_per_seq;
        mparams = common_model_params_to_llama(params);
        cparams = common_context_params_to_llama(params);
        rs_copy_want = compute_rs_copy_want();
        fit_headroom = 0;
        force_moe_arena_off = false;
        try {
            common_fit_apply(params, mparams, cparams, &verify_compact_fit_safe,
                    (rs_copy_want > 0 || ink_ub_check) ? &fit_headroom : nullptr, nullptr, &force_moe_arena_off, o);
            fit_ok = true;
        } catch (const std::exception & e) {
            if (refit_is_trial) {
                LOG_WRN("%s: trial: %s\n", __func__, e.what());
            } else {
                LOG_ERR("%s: %s\n", __func__, e.what());
            }
            return false;
        }
        return true;
    };
    const auto f16_cache = [](common_params & p) {
        if (p.sj_kvarn_default) {
            p.sj_kvarn_default = false;
            p.sj_kvarn_bits_k = p.sj_kvarn_bits_v = 0;
        }
    };
    // LLAMA_FIT_COUNT_GROWTH: before the context gives way, the copies of the recurrent state do (one state and small records instead of a state
    // for every token the drafter may take back; same result up to rounding)
    // not where a step above set the context itself (LLAMA_FIT_SLOTS, LLAMA_FIT_CACHE_MARGIN)
    if (count_growth && snap && params.n_ctx == 0 && replay_mode == 1 && replay_known && !params.gdn_replay && params.speculative.need_n_rs_seq() > 0 && cparams.n_ctx > 0 &&
            cparams.n_ctx < common_get_gguf_info(params.model.path).n_ctx_train * (params.kv_unified ? 1u : uint32_t(std::max(1, params.n_parallel)))) {
        const common_params settled = params;
        const uint32_t      ctx_was = cparams.n_ctx;
        const int32_t       ngl_was = mparams.n_gpu_layers;
        common_params       replay  = params;
        replay.gdn_replay = true;
        common_fit_outcome o;
        if (refit_settled(replay, [](common_params &) {}, &o) && o.success && mparams.n_gpu_layers == ngl_was && cparams.n_ctx > ctx_was) {
            LOG_INF("fit: context %u instead of %u with --gdn-replay (one recurrent state a user); LLAMA_FIT_REPLAY=0 = off\n", cparams.n_ctx, ctx_was);
        } else if (!refit_settled(settled, [](common_params &) {}, nullptr)) {
            return;
        }
    }
    // LLAMA_FIT_COUNT_GROWTH=2: a cache that stays on the card is there for speed. With 262,144 tokens a user on it the context is large either way:
    // then it is not made smaller than the tier allows
    if (whole_cache && snap && cparams.n_ctx/uint32_t(params.n_parallel) >= 262144 &&
            cparams.n_ctx/uint32_t(params.n_parallel) < common_get_gguf_info(params.model.path).n_ctx_train) {
        const common_params settled = params;
        const uint32_t      ctx_was = cparams.n_ctx;
        const int32_t       ngl_was = mparams.n_gpu_layers;
        common_fit_outcome o;
        count_covered();
        if (refit_settled(settled, [](common_params & p) { p.kv_tier_mode = -1; }, &o) && o.success && mparams.n_gpu_layers == ngl_was && cparams.n_ctx > ctx_was) {
            LOG_INF("fit: context %u instead of %u: old cells may go to host memory (--kv-tier off keeps all on the GPU)\n", cparams.n_ctx, ctx_was);
        } else {
            count_growth_end();
            common_set_env("LLAMA_FIT_COUNT_COVERED_MIB", "-1");
            covered_set = true;
            if (!refit_settled(settled, [](common_params &) {}, nullptr)) {
                return;
            }
        }
    }
    // SJ-KVaRN by default only while every KV layer is on a GPU: the CPU attention of that cache is many times slower than
    // F16's. A partial layout (asked for with -ngl, or left by the fit after the steps above) is fitted again with the F16
    // cache; ubatch and drafter stay as these steps settled them.
    // No layer-count comparison: per CPU layer SJ cost 20x F16 on replies (73 vs 3.6 ms) and 5x on prompts, growing with depth.
    // LLAMA_SJKV_ON_GPU (llama-context.cpp): no layer's cache is on the CPU, whatever -ngl says
    bool sj_on_gpu = common_get_env("LLAMA_SJKV_ON_GPU") == "1" && common_gpu_count(params) == 1;
    if (keep_all == 3 && params.sj_kvarn_default && common_gpu_count(params) == 1) {
        const auto     info  = common_get_gguf_info(params.model.path);
        const uint32_t floor = ctx_asked ? 0 : common_fit_ctx_floor(info,
                params.sj_kvarn_bits_k == 4 && params.sj_kvarn_bits_v == 4, common_min_gpu_total(params) >> 20, cparams.n_seq_max);
        if (common_sjkvarn_kv_on_cpu(mparams.n_gpu_layers, info.n_layer) && (ctx_asked || cparams.n_ctx < floor)) {
            const common_params settled = params;
            const uint32_t      ctx_was = cparams.n_ctx;
            const int32_t       ngl_was = mparams.n_gpu_layers;
            common_set_env("LLAMA_SJKV_ON_GPU", "1");
            common_fit_outcome o;
            // The cache is made at its full size, not grown as it fills: the fit then counts all of it, and a full context leaves the margin
            // free. On top of the margin comes what the kernels take while they work, which no buffer of the fit holds.
            const std::vector<size_t> targets = common_fit_detect_targets(params, cparams.n_seq_max);
            const uint32_t            keep    = cparams.fit_margin_free_mib;
            sj_on_gpu = refit_settled(settled, [&](common_params & p) {
                p.n_ctx = ctx_asked ? p.n_ctx : floor;
                if (p.kv_tier_mode < 0 && common_get_env("LLAMA_KV_TIER").empty()) {
                    p.kv_tier_mode = 2; // off
                }
                p.fit_params_target = targets;
                for (size_t & t : p.fit_params_target) {
                    t += common_fit_work_bytes(settled.n_ubatch, cparams.n_seq_max);
                }
            }, &o) && o.success && cparams.n_ctx >= floor;
            if (sj_on_gpu) {
                params.fit_params_target    = settled.fit_params_target;
                cparams.fit_margin_free_mib = keep;
            }
            if (sj_on_gpu && ctx_asked) {
                COM_WRN("fit: the SJ-KVaRN cache of all layers is on the GPU, %d of %u layers on the GPU; LLAMA_FIT_KEEP_CTX=0 = F16 cache next to its layers\n",
                        mparams.n_gpu_layers < 0 ? (int) info.n_layer + 1 : mparams.n_gpu_layers, info.n_layer + 1);
            } else if (sj_on_gpu) {
                COM_WRN("fit: context %u instead of %u: the SJ-KVaRN cache of all layers is on the GPU, %d of %u layers on the GPU (%d with the smaller "
                        "context); -c sets another context, LLAMA_FIT_KEEP_CTX=0 = old order\n", cparams.n_ctx, ctx_was,
                        mparams.n_gpu_layers < 0 ? (int) info.n_layer + 1 : mparams.n_gpu_layers, info.n_layer + 1, ngl_was);
            } else {
                common_set_env("LLAMA_SJKV_ON_GPU", "");
                (void) refit_settled(settled, [](common_params &) {}, nullptr);
            }
        }
    }
    if (params.sj_kvarn_default && !sj_on_gpu) {
        const uint32_t n_layer = common_get_gguf_info(params.model.path).n_layer;
        if (common_sjkvarn_kv_on_cpu(mparams.n_gpu_layers, n_layer)) {
            LOG_INF("%s: F16 KV cache: SJ-KVaRN 4/4 does not fit (%d of %u layers on the GPU, KV on the CPU); -ctk sjkvarn4 -ctv sjkvarn4 keeps it\n",
                    __func__, std::max(0, mparams.n_gpu_layers - 1), n_layer);
            if (!refit_settled(common_params(params), f16_cache, nullptr)) {
                return;
            }
        }
    }
    if (keep_mode > 0 && !sj_on_gpu) {
        const auto     info    = common_get_gguf_info(params.model.path);
        const uint32_t n_slots = std::max<uint32_t>(1, cparams.n_seq_max);
        // this step fits with f16_cache: a cache that is SJ-KVaRN by default only becomes F16
        const bool     kv_4bit = !params.sj_kvarn_default && params.sj_kvarn_bits_k == 4 && params.sj_kvarn_bits_v == 4;
        const uint32_t floor   = common_fit_ctx_floor(info, kv_4bit, common_min_gpu_total(params) >> 20, n_slots);
        if (common_sjkvarn_kv_on_cpu(mparams.n_gpu_layers, info.n_layer) && cparams.n_ctx < floor) {
            const common_params settled = params;
            const uint32_t      ctx_was = cparams.n_ctx;
            const int32_t       ngl_was = mparams.n_gpu_layers;
            // SJ-KVaRN that was asked for is never moved to the CPU, where it is slow; the cache of a model with experts stays on the card
            const bool cache_first = keep_mode == 1 && info.n_expert == 0 && params_pre_df2.sj_kvarn_default == (params_pre_df2.sj_kvarn_bits_k > 0);
            bool kept = false;
            for (const bool host_cache : { true, false }) {
                if (kept || (host_cache && !cache_first)) {
                    continue;
                }
                common_fit_outcome o;
                kept = refit_settled(settled, [&](common_params & p) {
                    f16_cache(p);
                    p.n_ctx         = floor;
                    p.no_kv_offload = host_cache;
                }, &o) && o.success && cparams.n_ctx >= floor;
            }
            if (kept) {
                COM_WRN("fit: context %u instead of %u: %s, %d of %u layers on the GPU (%d with the smaller context); "
                        "-c sets another context, LLAMA_FIT_KEEP_CTX=0 = old order\n", cparams.n_ctx, ctx_was,
                        params.no_kv_offload ? "the KV cache is in host memory" : "layers on the CPU keep their KV cache there",
                        mparams.n_gpu_layers < 0 ? (int) info.n_layer + 1 : mparams.n_gpu_layers, info.n_layer + 1, ngl_was);
            } else if (!refit_settled(settled, f16_cache, nullptr)) { // no room for that context either: as without the switch
                return;
            }
        }
    }
    // not where the SJ-KVaRN step left layers on the CPU with the cache on the card: such a start is no candidate for more context, and a
    // refit would not repeat what that step kept free
    if (uc_kind != COMMON_FIT_USERS_CTX_AS_BEFORE && snap && fit_ok && cparams.n_ctx > 0 && !params.no_kv_offload &&
            !(sj_on_gpu && common_sjkvarn_kv_on_cpu(mparams.n_gpu_layers, uc_info.n_layer))) {
        const common_params settled = params;
        const uint32_t      ctx_was = cparams.n_ctx;
        const int32_t       ngl_was = mparams.n_gpu_layers;
        const size_t        tbo_was = common_fit_tbo_count(params.tensor_buft_overrides);
        const uint32_t      floor   = common_fit_users_ctx_least(uc_kind, common_min_gpu_total(params) >> 20, uc_info.n_ctx_train,
                (uint32_t) std::max(0, settled.fit_params_min_ctx), uc.n_users);
        // a default drafter was checked against the experts of the first fit: they stay where it put them
        const auto & spec       = settled.speculative;
        const bool   drafter_on = spec.auto_family_default || spec.auto_file_default || spec.auto_base_default || spec.auto_qwen4_dflash2;
        // the cache type that the steps above settled, on another context
        const auto same_cache = [&](common_params & p) {
            p.sj_kvarn_default = settled.sj_kvarn_default;
            p.sj_kvarn_bits_k  = settled.sj_kvarn_bits_k;
            p.sj_kvarn_bits_v  = settled.sj_kvarn_bits_v;
        };
        // the first fit again, as it was
        const auto as_before = [&](common_params & p) {
            same_cache(p);
            p.n_ctx        = settled.n_ctx;
            p.kv_tier_mode = settled.kv_tier_mode;
        };
        bool tried = false;
        bool moved = false; // the state is no longer the first fit's
        const char * refused = nullptr; // why the first context asked for was not taken
        common_fit_outcome had; // the placement of the first fit, as a fit reports it
        refit_is_trial = true;
        const bool stands = common_fit_users_ctx_pick(uc_kind, uc.n_users, uc_info.n_ctx_train, floor, ctx_was,
                [&](uint32_t n_ctx, bool all_on_card) -> uint32_t {
            if (!tried) {
                tried = true;
                if (!refit_settled(settled, as_before, &had)) {
                    had   = {};
                    moved = true;
                }
            }
            if (!had.success) {
                return 0; // every other fit would be refused for the same reason
            }
            moved = true;
            common_fit_outcome o;
            const bool ran = refit_settled(settled, [&](common_params & p) {
                same_cache(p);
                p.n_ctx = n_ctx;
                if (all_on_card) {
                    p.kv_tier_mode = 2; // off: the fit counts the whole cache
                }
            }, &o);
            // with sparse attention the context is set as by -c: experts may move for it, layers may not
            const bool experts_kept = (uc_kind == COMMON_FIT_USERS_CTX_SPARSE && !drafter_on) ||
                    (o.n_cpu_moe <= had.n_cpu_moe && common_fit_tbo_count(params.tensor_buft_overrides) <= tbo_was);
            const char * why = !ran || !o.success ? "the fit failed" : mparams.n_gpu_layers != ngl_was ? "layers would leave the card" :
                    !experts_kept ? "experts would leave the card" : nullptr;
            if (why && !refused) {
                refused = why;
            }
            return why ? 0 : cparams.n_ctx;
        }, drafter_on);
        refit_is_trial = false;
        if (!stands && moved && !refit_settled(settled, as_before, nullptr)) {
            return;
        }
        const uint32_t users = uc.n_users;
        const uint32_t n     = cparams.n_ctx;
        std::string note;
        if (tried && !had.success) {
            note = "the first fit did not prove its margin, its context stays";
        } else if (uc_kind == COMMON_FIT_USERS_CTX_SPARSE) {
            const uint32_t want = common_fit_users_ctx_sparse_want(users, uc_info.n_ctx_train, floor);
            if (refused) {
                note = string_format("sparse attention: %u a user was refused (%s)%s; ", want/users, refused, stands ? "" : ", the context of the first fit stays");
            } else {
                note = "sparse attention; ";
            }
            note += params.sj_kvarn_bits_k > 0 ? "what the card cannot hold of the KV cache goes to host memory as the slots fill" :
                    "this KV cache type has no host tier";
        } else if (stands) {
            note = params.kv_tier_mode == 2 || uc.tier_off ? "what the card holds with the whole KV cache" :
                    "the whole KV cache of this context does not fit on the card, the rest goes to host memory as the slots fill";
        } else {
            note = tried ? "no context with the whole KV cache on the card was accepted, the context of the first fit stays" :
                    "the context of the first fit is at the least already";
        }
        LOG_INF("fit: %u users: context %u in all, %u a user (%u before): %s; -c sets it, LLAMA_FIT_USERS_CTX=0 = off\n",
                users, n, n/users, ctx_was, note.c_str());
    }
    if (ch_on) {
        common_fit_outcome o;
        o.success      = true;
        o.n_ctx        = cparams.n_ctx;
        o.n_gpu_layers = mparams.n_gpu_layers;
        o.n_tbo        = common_fit_tbo_count(params.tensor_buft_overrides);
        o.moe          = common_get_gguf_info(params.model.path).n_expert > 0;
        if (!common_fit_outcome_clean(o, params_asked.n_ctx, params_asked.n_gpu_layers, common_fit_tbo_count(params_asked.tensor_buft_overrides))) {
            common_fit_warn_layers_off(params_asked, params, mparams, cparams, env_asked, /*ub_steps =*/ fub_on);
        }
    }
    if (params.speculative.auto_qwen4_dflash2 || params.speculative.draft.dflash2_tune) {
        common_qwen4_dflash2_runtime_defaults(params);
        if (params.speculative.draft.dflash2_tune && std::getenv("LLAMA_DSPINE_PIPE") == nullptr) {
            cparams.dspine_pipe_mode = 1;
        }
    }
    if (ink_ub_check) {
        // fork (INKUB): the SWA ring and restore grid are sized by n_ubatch at boot, so a 2048 ceiling the ladder cannot
        // use (2048 prompt rows need ~2.9 GiB of compute; NQ at 262,144 leaves ~1.5 GiB past the margin) only costs KV
        // and speed (screen: NQ -2% 32K, -3.6% 100K prefill). Keep 1024 unless the fit verified LLAMA_INK_UB2048_MIB
        // (default 3072) past its margin; 0 = not verified -> 1024. v5d leaves ~4.6 GiB and keeps 2048.
        const char * e = getenv("LLAMA_INK_UB2048_MIB");
        const size_t need = (size_t) (e && e[0] ? std::max(0, atoi(e)) : 3072) << 20;
        if (fit_headroom < need) {
            LOG_INF("card preset 24ink: ub %u -> 1024: fit headroom %zu MiB past the margin < %zu MiB for 2048 prompt rows "
                    "(LLAMA_INK_UB2048_MIB)\n", cparams.n_ubatch, fit_headroom >> 20, need >> 20);
            cparams.n_ubatch = 1024;
            params.n_ubatch  = 1024;
        } else {
            LOG_INF("card preset 24ink: ub %u kept: fit headroom %zu MiB past the margin (>= %zu MiB)\n",
                    cparams.n_ubatch, fit_headroom >> 20, need >> 20);
        }
        if (rs_copy_want == 0) {
            fit_headroom = 0; // the copy-first budget below reads it only when it asked for it
        }
    }
    if (!params.card_preset.empty()) {
        const uint32_t n_ctx_asked = params.n_ctx;
        params.n_ctx = cparams.n_ctx;
        LOG_INF("card preset %s: chosen context %u, ubatch %u; fit margin %zu MiB\n",
                params.card_preset.c_str(), cparams.n_ctx, cparams.n_ubatch, params.fit_params_target.front() >> 20);
        if (n_ctx_asked > 0 && cparams.n_ctx < n_ctx_asked && !common_card_preset_lsa_map_missing().empty()) {
            LOG_WRN("card preset %s: context %u instead of %u without the LSA map (the warning above says where to get it)\n",
                    params.card_preset.c_str(), cparams.n_ctx, n_ctx_asked);
        }
        if ((string_ends_with(params.card_preset, "ink") || params.card_preset == "24ink-mu4") && n_ctx_asked > 0 && cparams.n_ctx < n_ctx_asked) {
            LOG_WRN("card preset %s: not enough free VRAM for ctx %u with the preset margin and the expert-cache floor "
                    "(other programs use part of the card); context reduced to %u. Close other GPU programs to get it back\n",
                    params.card_preset.c_str(), n_ctx_asked, cparams.n_ctx);
        }
    }

    if (!verify_compact_fit_safe) {
        // fork: a smaller requested margin or an unproven fit cannot enable compact verification.
        common_set_env("GGML_CUDA_AI23_VERIFY_COMPACT", "0");
        COM_INF("%s", "AI+ compact verification off: fit must guarantee at least 300 MiB of free device memory\n");
    }

    if (params.moe_cache.mode_explicit || params.moe_cache.fit_selected) {
        const char * mode = params.moe_cache.mode == COMMON_MOE_CACHE_MODE_OFF ? "off" :
            params.moe_cache.mode == COMMON_MOE_CACHE_MODE_AUTO ? "auto" :
            params.moe_cache.mode == COMMON_MOE_CACHE_MODE_SOFT ? "soft" : "on";
        const char * placement = params.moe_cache.fit_selected ? " placement=cache-aware-fit" : "";
        if (params.moe_cache.mode == COMMON_MOE_CACHE_MODE_OFF) {
            COM_INF("%s", "MoE cache: mode=off\n");
        } else if (params.moe_cache.budget_mib > 0) {
            COM_INF("MoE cache: mode=%s budget=%zu MiB/device%s; use -lv 4 for resolved backend state, actual pools, and statistics\n", mode, params.moe_cache.budget_mib, placement);
        } else {
            COM_INF("MoE cache: mode=%s budget=free-minus-reserve%s; use -lv 4 for resolved backend state, actual pools, and statistics\n", mode, placement);
        }
    }

    // several users: no fit succeeded and one found no place for weights the CPU cannot run, or no room for the users: loading
    // would only run out of memory (some ATX weight types have a GPU kernel only, so their layers cannot leave the card)
    if (params.fit_params) {
        const std::vector<std::string> errors = { first_fit_err, fub_first_err, std::string(common_fit_last_error()) };
        if (const char * why = common_fit_load_refusal(fit_ok, cparams.n_seq_max, errors)) {
            LOG_ERR("%s: %s\n", __func__, why);
            return;
        }
    }

    // LLAMA_MGPU_BALANCE_SPLIT=1 (off by default): balance dense multi-GPU -sm layer splits before loading weights when user did not set -ts and all layers
    // remain on GPU (preserves per-card --fit-target margins & vision projector room, and verifies via dry fit).
    if (llama_env_01("LLAMA_MGPU_BALANCE_SPLIT", false) && !user_tensor_split_set && mparams.split_mode == LLAMA_SPLIT_MODE_LAYER && params.fit_params) {
        size_t vram_floor = 0;
        auto fit_targets = common_fit_detect_targets(params, cparams.n_seq_max, &vram_floor);
        const bool server_has_mmproj = std::any_of(
                params.fit_params_mmproj.begin(), params.fit_params_mmproj.end(),
                [](size_t b) { return b > 0; });
        if (server_has_mmproj || common_fit_apply_mmproj_reserve(params, fit_targets, vram_floor)) {
            common_maybe_balance_dense_layer_split(params, mparams, cparams, /*verify_with_fit=*/true, &fit_targets);
        }
    }

    llama_model * model = nullptr;
    {
        struct moe_arena_scope {
            bool active = false;
            std::string prev;
            explicit moe_arena_scope(bool enable) : active(enable) {
                if (active) {
                    prev = common_get_env("LLAMA_MOE_ARENA");
                    common_set_env("LLAMA_MOE_ARENA", "off");
                }
            }
            ~moe_arena_scope() {
                if (active) {
                    common_set_env("LLAMA_MOE_ARENA", prev);
                }
            }
        } arena_scope(force_moe_arena_off && !params.fit_params);
        // the cache decision of THIS load, from the FINAL context parameters (what the context will really build: an explicit size builds a cache even with
        // mode off, SIZE_MAX = off, 0 = auto needs the auto flag, the mode and LLAMA_MOE_CACHE_AUTO != "0" exactly as the context reads it), and only for
        // loads that reach a context. Known ONEGRAPH incompatibilities (trace, round admission, few-row CPU, CPU share) decline before RAM is spent.
        {
            auto env_on = [](const char * n) { const char * e = getenv(n); return e && e[0] && strcmp(e, "0") != 0; };
            auto env_set = [](const char * n) { const char * e = getenv(n); return e && e[0]; }; // as the cache reads them: any nonempty value
            const char * ssd = getenv("LLAMA_MOE_SSD_SKIP_BUDGET");
            const char * auto_env = getenv("LLAMA_MOE_CACHE_AUTO");
            const bool explicit_size = cparams.moe_cache_size != 0 && cparams.moe_cache_size != SIZE_MAX;
            const bool auto_cache = cparams.moe_cache_size == 0 && cparams.moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF &&
                    !(auto_env && strcmp(auto_env, "0") == 0);
            const char * og_skip_env = getenv("LLAMA_MOE_OG_SKIP");
            const bool og_skip_on = og_skip_env && og_skip_env[0] && atoi(og_skip_env) == 1;
            const bool layers_filtered = env_set("LLAMA_MOE_CACHE_LAYERS"); // a layer list may select no expert layer at all: the 45 GiB would be spent for nothing
            const bool incompatible = layers_filtered || env_set("LLAMA_MOE_CACHE_TRACE") || env_on("LLAMA_MOE_CACHE_ROUND") || env_on("LLAMA_MOE_CACHE_FEWROW_CPU") ||
                    (ssd && ssd[0] && atof(ssd) > 0.0 && !og_skip_on) || env_on("GGML_CUDA_NO_PINNED") || cparams.moe_cache_cpu_share > 0.0f;
            // an obviously undersized explicit budget would throw in the cache constructor after the 45 GiB were spent: decline (>= 64 slots, >= 1 GiB).
            // Resolved in the constructor's precedence order: slots, then device MiB, then the total bytes (a --moe-cache-slots run leaves a 1 MiB placeholder size).
            // the cache's own parsing (src/llama-moe-cache-policy.cpp from_env): slots = max(0, atoi), a valid positive count wins over the device MiB list;
            // the list must parse completely (finite, >= 0, comma separated) or it is ignored and the byte size applies
            const char * slots_env = getenv("LLAMA_MOE_CACHE_SLOTS");
            const int    slots_n   = (slots_env && slots_env[0]) ? std::max(0, atoi(slots_env)) : 0;
            double dev_min = -1.0;
            if (const char * dm = getenv("LLAMA_MOE_CACHE_DEV_MIB"); dm && dm[0] && slots_n <= 0) {
                bool ok = true; double mn = 1e300;
                for (const char * q = dm; *q && ok; ) {
                    char * e = nullptr; const double v = strtod(q, &e);
                    if (e == q || !(v >= 0.0) || v > 1e300) { ok = false; break; }
                    mn = std::min(mn, v); q = e;
                    if (*q == ',') { ++q; if (!*q) { ok = false; } } else if (*q) { ok = false; }
                }
                if (ok) { dev_min = mn; }
            }
            const bool undersized = slots_n > 0 ? slots_n < 64 : dev_min >= 0.0 ? dev_min < 1024.0 : (explicit_size && cparams.moe_cache_size < ((size_t) 1 << 30));
            // a user-set reserve / provider override makes the auto size unpredictable (the reserve common itself writes for MTP / a drafter is fine)
            const bool unpredictable = !common_moe_cache_auto_reserve_is_default() || env_set("GGML_CUDA_MOE_CACHE_MODE");
            mparams.moe_cache_expected = !model_only && !nano_anon_off && (explicit_size || auto_cache) && !incompatible && !undersized && !unpredictable;
        }
        probe_scope.reset();
        model = common_model_load(params.model.get_paths(), mparams);
    }
    count_growth_end();
    fit_env_lock.unlock();
    if (model == NULL) {
        return;
    }

    pimpl->model.reset(model);

    if (rs_copy_want > 0) {
        const uint32_t base = cparams.n_rs_seq;
        // priced as full-state snapshots even when gdn_replay is asked for (tensor split falls back to them): over-counts
        // replay, never under-counts; x2 sequences when the context doubles n_seq_max below
        const size_t   per  = llama_model_rs_seq_bytes(model, cparams.type_s, false) * std::max<uint32_t>(1, cparams.n_seq_max) *
                              (llama_model_classifier_free_guidance(model) ? 2 : 1);
        // headroom 1 = verified, none left; keep a 256 MiB guard for compute-buffer growth with the wider batch rows
        const size_t   guard = (size_t) 256 << 20;
        const size_t   spare = fit_headroom > guard ? fit_headroom - guard : 0;
        const uint32_t add   = per > 0 ? (uint32_t) std::min<size_t>(rs_copy_want - base, spare / per) : rs_copy_want - base;
        cparams.n_rs_seq = base + add;
        LOG_INF("%s: copy-first snapshot budget: %.1f MiB per snapshot, fit headroom %.0f MiB%s (guard 256), n_rs_seq %u -> %u "
                "(asked %u; copy spans capped at %u; LLAMA_RTB_COPYCTL_RSBUDGET=0 = old full raise)\n", __func__,
                per / 1048576.0, fit_headroom / 1048576.0, fit_headroom == 0 ? " (not verified: fit off or no card preset)" : "",
                base, cparams.n_rs_seq, rs_copy_want, cparams.n_rs_seq);
    }

    if (!params.card_preset.empty() && !string_ends_with(params.card_preset, "ink") && params.card_preset != "24ink-mu4") {
        char arch[64] = {};
        llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
        if (string_ends_with(params.card_preset, "glim")) {
            if (std::string(arch) != "muse-glimmer" || llama_model_n_layer(model) != 52 || llama_model_n_embd(model) != 6656) {
                LOG_WRN("card preset %s was made for Muse Glimmer 1.5 30B; this model differs, continuing with the chosen settings\n",
                        params.card_preset.c_str());
            }
        } else if (string_ends_with(params.card_preset, "qwen4")) {
            if (std::string(arch) != "qwen4exp" || llama_model_n_layer(model) != 40 || llama_model_n_embd(model) != 2048) {
                LOG_WRN("card preset %s was made for Qwen4-35B-A3B; this model differs, continuing with the chosen settings\n",
                        params.card_preset.c_str());
            }
        } else {
            // fork (LOOPQ): a looped-core file counts its pass slots in n_layer
            char loop_start[16] = {};
            const bool looped = llama_model_meta_val_str(model, "qwen35.loop.start", loop_start, sizeof(loop_start)) > 0;
            if (std::string(arch) != "qwen35" || (!looped && llama_model_n_layer(model) != 64) || llama_model_n_embd(model) != 5120) {
                LOG_WRN("card preset %s was made for dense Qwen 27B; this model differs, continuing with the chosen settings\n",
                        params.card_preset.c_str());
            }
        }
    }

    // fork (FNFALLBACK): an expert-arena model whose experts could not be pinned (RAM short at load) keeps the same
    // cache defaults. Keying them on the pinned size dropped them on the fallback: the card cache kept the 3072 MiB
    // built-in reserve (about 2 GiB smaller) and started without the usage profile, so fewer experts hit the card.
    const bool moe_arena_model = llama_model_moe_arena_size(model) || llama_model_moe_unpinned_size(model);
    if (moe_arena_model && !std::getenv("GGML_CUDA_MOE_CACHE_RESERVE_MB")) {
        // Flash-Next keeps 928 MiB free with trimmed prompt scratch and host-backed raw indexer history.
        // Other arena models keep 2560 MiB.
        char arch[64] = {0};
        const bool flashnext = llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0 &&
            std::string(arch) == "qwen4exp";
        common_set_env("GGML_CUDA_MOE_CACHE_RESERVE_MB", flashnext ? "928" : "2560");
    }
    // Two or more server slots: every extra slot needs card memory after the
    // expert cache has filled the card (prompt scratch, handoff staging and
    // temporary pools sized per sequence). With reserve 1024 the two-user smoke
    // peaked at 23,682 MiB whole-card, 130 MiB over the 23,552 cap, while one
    // user peaks at 23,397. So the reserve grows by LLAMA_MOE_CACHE_SLOT_RESERVE_MB
    // (default 256, 0 = off) for each slot past the first. One slot: unchanged.
    if (moe_arena_model && params.n_parallel > 1 && !g_slot_reserve_applied) {
        g_slot_reserve_applied = true;
        long long slot_mb = 256;
        if (const char * text = std::getenv("LLAMA_MOE_CACHE_SLOT_RESERVE_MB")) {
            char * end = nullptr;
            const long long parsed = std::strtoll(text, &end, 10);
            if (end != text && *end == '\0' && parsed >= 0 && parsed <= 8192) {
                slot_mb = parsed;
            }
        }
        const char * reserve_text = std::getenv("GGML_CUDA_MOE_CACHE_RESERVE_MB");
        char * end = nullptr;
        const long long reserve_mb = reserve_text ? std::strtoll(reserve_text, &end, 10) : -1;
        if (slot_mb > 0 && reserve_text && end != reserve_text && *end == '\0' && reserve_mb >= 0) {
            const long long total_mb = reserve_mb + slot_mb * (long long) (params.n_parallel - 1);
            common_set_env("GGML_CUDA_MOE_CACHE_RESERVE_MB", std::to_string(total_mb));
            COM_INF("MoE cache: %d slots, reserve %lld MiB + %lld MiB per extra slot = %lld MiB\n",
                params.n_parallel, reserve_mb, slot_mb, total_mb);
        }
    }
    if (moe_arena_model && !std::getenv("GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB")) {
        common_set_env("GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB", "1");
    }
    if (moe_arena_model && !std::getenv("GGML_MOE_CACHE_PROFILE_LOAD")) {
#ifdef LLAMA_MOE_PROFILE_SOURCE
        const char * profiles[] = { LLAMA_MOE_PROFILE_SOURCE, LLAMA_MOE_PROFILE_INSTALL };
        for (const char * profile : profiles) {
            std::error_code error;
            if (std::filesystem::is_regular_file(profile, error)) {
                common_set_env("GGML_MOE_CACHE_PROFILE_LOAD", profile);
                COM_INF("MoE arena: startup usage profile %s\n", profile);
                break;
            }
        }
#endif
    }

    if (model_only) {
        return;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // these decision models return a score for each token via the embeddings output
    // TODO: maybe improve this in the future
    const auto decision_type = common_get_decision_type(model);
    // minicpm-ocr-jev reads its class scores from the pooled output, the pooling type is the one of the GGUF
    if (decision_type == COMMON_DECISION_TYPE_LAYA || decision_type == COMMON_DECISION_TYPE_KEV || decision_type == COMMON_DECISION_TYPE_CLEF ||
        decision_type == COMMON_DECISION_TYPE_LFM2_D1_OMNI || decision_type == COMMON_DECISION_TYPE_VLLM_DECISION2 ||
        decision_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV) {
        const auto pooling_type = decision_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV ? LLAMA_POOLING_TYPE_UNSPECIFIED : LLAMA_POOLING_TYPE_NONE;

        params.embedding    = true;
        params.pooling_type = pooling_type;

        cparams.embeddings            = true;
        cparams.pooling_type          = pooling_type;
        cparams.n_outputs_max         = cparams.n_batch;
        cparams.n_outputs_max_per_seq = 1;

        LOG_INF("%s", "decision model reads the embeddings output, enabling embedding mode\n");
    }

    if (llama_model_classifier_free_guidance(model)) {
        params.kv_unified   = true;
        cparams.kv_unified  = true;
        cparams.n_seq_max  *= 2;
    }

    const char * moe_cache_auto_env = getenv("LLAMA_MOE_CACHE_AUTO");
    const bool qwen4_auto_cache_on = params.moe_cache_size != SIZE_MAX &&
            params.moe_cache.mode != COMMON_MOE_CACHE_MODE_OFF &&
            (!moe_cache_auto_env || strcmp(moe_cache_auto_env, "0") != 0);
    if (qwen4_stream_post_fit_check && qwen4_auto_cache_on && params.n_gpu_layers != 0 && mparams.n_gpu_layers != 0 &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
            cparams.attention_type != LLAMA_ATTENTION_TYPE_NON_CAUSAL &&
            (cparams.pooling_type == LLAMA_POOLING_TYPE_NONE || cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) &&
            !cparams.embeddings && !params.embedding && params.kv_stream_arena_mib == 0 &&
            llama_model_host_expert_bytes(model) > 0 && qwen4_stream_ceiling > params.n_ubatch) {
        apply_auto_ub_ceiling(qwen4_stream_ceiling, qwen4_stream_batch_24g);
        cparams.n_ubatch = std::max<uint32_t>(cparams.n_ubatch, params.n_ubatch);
        cparams.n_batch  = std::max<uint32_t>(cparams.n_batch, params.n_batch);
        LOG_INF("%s: fitted host experts with Qwen4 streamer -> dynamic ub ceiling %d (-b %d)\n",
                __func__, cparams.n_ubatch, cparams.n_batch);
    }
    // fork: several users on a small card (arg.cpp): the fit above sized the context at the usual rows; with experts left
    // in host memory the wider prompt rows arm the streamer
    if (params.users_stream_ubatch > params.n_ubatch && params.n_ubatch_auto && params.n_gpu_layers != 0 &&
            mparams.n_gpu_layers != 0 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.embeddings &&
            !params.embedding && llama_model_host_expert_bytes(model) > 0) {
        apply_auto_ub_ceiling(params.users_stream_ubatch, params.users_stream_batch);
        cparams.n_ubatch = std::max<uint32_t>(cparams.n_ubatch, params.n_ubatch);
        cparams.n_batch  = std::max<uint32_t>(cparams.n_batch, params.n_batch);
        LOG_INF("%s: %d users, experts in host memory on a small card: prompt rows up to %d (-b %d) through the streamer "
                "(LLAMA_SMALL_CARD_MU_STREAM=0 = off)\n", __func__, params.n_parallel, cparams.n_ubatch, cparams.n_batch);
    }

    // fork (MOESTREAM, LLAMA_MOE_STREAM_ANY=1): a model admitted by tensor structure: the fit above sized the context at
    // the usual rows; wider prompt rows arm the streamer. No streamer after all = the usual rows again (below).
    const uint32_t moe_any_ubatch    = cparams.n_ubatch;
    const uint32_t moe_any_batch     = cparams.n_batch;
    const auto     moe_any_p_ubatch  = params.n_ubatch;
    const auto     moe_any_p_batch   = params.n_batch;
    const auto     moe_any_draft_cap = params.speculative.draft.n_ubatch_auto_cap;
    const auto     moe_any_flags     = params.card_preset_flags;
    bool           moe_any_raised    = false;
    if (llama_model_moe_stream_by_structure(model)) {
        llama_ink_admit_rows_in in;
        in.auto_rows     = nano_ub_policy_ok;
        in.plain_context = params.n_gpu_layers != 0 && mparams.n_gpu_layers != 0 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
                cparams.attention_type != LLAMA_ATTENTION_TYPE_NON_CAUSAL &&
                (cparams.pooling_type == LLAMA_POOLING_TYPE_NONE || cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) &&
                !cparams.embeddings && !params.embedding && params.kv_stream_arena_mib == 0;
        in.cache_on      = cparams.moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF && cparams.moe_cache_size != SIZE_MAX &&
                (cparams.moe_cache_size != 0 || !moe_cache_auto_env || strcmp(moe_cache_auto_env, "0") != 0);
        in.nano_b1       = llama_model_nano_b1_eligible(model, &cparams);
        in.rows          = cparams.n_ubatch;
        in.ceiling_env   = (uint32_t) nano_ub_env();
        in.ceiling_bad   = nano_ub_env_invalid;
        in.typed_batch   = params.batch_size_explicit ? (uint32_t) params.n_batch : 0;
        if (const uint32_t rows = llama_ink_admit_rows(in); rows > 0) {
            apply_auto_ub_ceiling((int32_t) rows, 0);
            if (params.batch_size_explicit) {
                params.n_batch = moe_any_p_batch;
            }
            cparams.n_ubatch = std::max<uint32_t>(cparams.n_ubatch, params.n_ubatch);
            cparams.n_batch  = std::max<uint32_t>(cparams.n_batch, params.n_batch);
            moe_any_raised   = true;
            LOG_INF("%s: experts in host memory: prompt rows up to %d (-b %d) through the streamer "
                    "(LLAMA_MOE_STREAM_ANY=0 = off)\n", __func__, cparams.n_ubatch, cparams.n_batch);
        }
    }

    if (nano_ub_policy_ok && !nano_ub_env_invalid && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && params.n_gpu_layers != 0 && llama_model_is_nano(model) &&
            llama_model_host_expert_bytes(model) > 0) {
        // Lifting the dynamic ub ceiling above 1024 only avoids permanent decode MoE cache loss when either
        // moe_boot_rows_cap (--no-op-offload) or nano_b1_cap (LLAMA_NANO_B1_PREFILL, default ON) caps the permanent reserve
        // at 512 rows. With default op-offload when B1 is disabled (LLAMA_NANO_B1_PREFILL=0 / LLAMA_DEFAULTS=legacy)
        // or LLAMA_MOE_BOOT_ROWS_CAP=0 without B1, keep the 1024 ceiling cut so ~5.8 GiB of decode expert cache is preserved
        // (LLAMA_NANO_UB_DEFAULT=0 off).
        const char * nub = getenv("LLAMA_NANO_UB_DEFAULT");
        const bool nano_off = nub && nub[0] && atoi(nub) == 0; // exact rollback: the whole Nano post-load adjustment is off, ceilings included
        const bool nano_b1_on = llama_model_nano_b1_eligible(model, &cparams) && !params.embedding;
        const char * moe_cap_env = getenv("LLAMA_MOE_BOOT_ROWS_CAP");
        const bool moe_cap_off = moe_cap_env && moe_cap_env[0] && atoi(moe_cap_env) == 0;
        const char * pp_dir_env = getenv("LLAMA_MOE_CACHE_PP_DIRECT");
        const bool pp_dir_on = (pp_dir_env && pp_dir_env[0]) ? (atoi(pp_dir_env) != 0) : !ggml_defaults_legacy();
        const char * ubdef_env = getenv("LLAMA_UBDEFAULT");
        const char * ladder_env = getenv("LLAMA_DEEPCTX_LADDER");
        const bool pp_dir_dyn_ub = !(ubdef_env && ubdef_env[0] == '0') &&
                (!ladder_env || !ladder_env[0] || strcmp(ladder_env, "0") != 0);
        const bool nano_mgpu_pp_direct = pp_dir_on && pp_dir_dyn_ub && !nano_b1_on &&
                !params.embedding && !cparams.embeddings &&
                cparams.attention_type != LLAMA_ATTENTION_TYPE_NON_CAUSAL &&
                cparams.op_offload && !moe_cap_off &&
                (qwen4_auto_cache_on || params.moe_cache_size > 0) &&
                llama_model_n_devices(model) > 1 && params.split_mode == LLAMA_SPLIT_MODE_LAYER;
        const int32_t uc_v = nano_ub_env();
        int32_t target = 0;
        if (!nano_off) {
            if (uc_v > 0) {
                target = uc_v;
            } else if ((ggml_defaults_legacy() || cparams.op_offload || moe_cap_off) && !nano_b1_on && !nano_mgpu_pp_direct) {
                target = 1024;
            }
        }
        if (nano_b1_on && !nano_off && uc_v <= 0) {
            LOG_INF("%s: [NANOUB] LLAMA_NANO_B1_PREFILL: keeping dynamic ub ceiling %d (layer-major prefill preserves full decode MoE cache; LLAMA_NANO_B1_PREFILL=0 or LLAMA_DEFAULTS=legacy disables)\n",
                    __func__, cparams.n_ubatch);
        } else if (nano_mgpu_pp_direct && !nano_off && uc_v <= 0) {
            LOG_INF("%s: [NANOUB] LLAMA_MOE_CACHE_PP_DIRECT: keeping dynamic ub ceiling %d on multi-GPU layer split (reserve stays capped at 1024 rows; LLAMA_MOE_CACHE_PP_DIRECT=0 restores 1024 cap)\n",
                    __func__, cparams.n_ubatch);
        }
        if (uc_v > 0 && !nano_off) {
            params.n_ubatch_cap_src = "LLAMA_UB_CEILING";
        }
        const bool apply = target > 0 && target < (int32_t) params.n_ubatch;
        if (apply) {
            const uint32_t old_ub = params.n_ubatch;
            params.n_ubatch  = target;
            cparams.n_ubatch = std::min<uint32_t>(cparams.n_ubatch, (uint32_t) target);
            const char * cap_reason = uc_v > 0 ? "LLAMA_UB_CEILING"
                    : (ggml_defaults_legacy() ? "legacy 1024 cap"
                    : (cparams.op_offload ? "op-offload 1024 cap" : "boot-cap off 1024 cap"));
            params.n_ubatch_cap_src = uc_v > 0 ? "LLAMA_UB_CEILING"
                    : (ggml_defaults_legacy() ? "Nano host experts (legacy)" : "Nano host experts");
            if (!params.card_preset.empty()) {
                const std::string from = " --ubatch-size " + std::to_string(old_ub);
                const size_t pos = params.card_preset_flags.find(from);
                if (pos != std::string::npos) { params.card_preset_flags.replace(pos, from.size(), " --ubatch-size " + std::to_string(target)); }
            }
            LOG_INF("%s: [NANOUB] Nano with host experts: dynamic ub ceiling %d (%s); LLAMA_NANO_UB_DEFAULT=0 restores the table\n", __func__,
                    target, cap_reason);
        }
    }

    // Nano layer-major prefill (LLAMA_NANO_B1_PREFILL, default ON; =0 or LLAMA_DEFAULTS=legacy disables) and
    // multi-GPU pipelined PP-DIRECT prefill (LLAMA_MOE_CACHE_PP_PIPE, default ON; =0 disables): raise logical
    // n_batch automatically so single-slot prompts up to 128K run in a single pass instead of slicing at -b 4096.
    // Respects explicit -b/--batch-size/LLAMA_ARG_BATCH, multi-slot (-np > 1 with LLAMA_NANO_B1_MU=0), embeddings/perplexity/imatrix, and low-RAM hosts.
    {
        const bool nano_b1_on = llama_model_nano_b1_eligible(model, &cparams) && !params.embedding;
        const char * pp_dir_env = getenv("LLAMA_MOE_CACHE_PP_DIRECT");
        const char * pp_pipe_env = getenv("LLAMA_MOE_CACHE_PP_PIPE");
        const char * moe_cap_env = getenv("LLAMA_MOE_BOOT_ROWS_CAP");
        const bool moe_cap_off = moe_cap_env && moe_cap_env[0] && atoi(moe_cap_env) == 0;
        const bool pp_dir_on = (pp_dir_env && pp_dir_env[0]) ? (atoi(pp_dir_env) != 0) : !ggml_defaults_legacy();
        const bool pp_pipe_on = pp_dir_on && ((pp_pipe_env && pp_pipe_env[0]) ? (atoi(pp_pipe_env) != 0) : !ggml_defaults_legacy());
        const char * mtp_dev_env = getenv("GGML_MTP_PREFILL_DEVICE");
        const char * mtp_async_env = getenv("GGML_MTP_PREFILL_ASYNC");
        const char * mtp_scratch_env = getenv("LLAMA_MTP_PREFILL_SCRATCH");
        const bool mtp_hidden_env = !(mtp_scratch_env && strcmp(mtp_scratch_env, "1") == 0) &&
                ((mtp_dev_env && strcmp(mtp_dev_env, "1") == 0) || (mtp_async_env && strcmp(mtp_async_env, "1") == 0));
        bool spec_uses_layer_inp = false;
        for (const auto st : params.speculative.types) {
            if (st == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                st == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
                st == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3) {
                spec_uses_layer_inp = true;
                break;
            }
        }
        size_t min_gpu_total = 0;
        auto consider_gpu = [&](ggml_backend_dev_t dev) {
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                return;
            }
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            if (total_b > 0) {
                min_gpu_total = min_gpu_total ? std::min(min_gpu_total, total_b) : total_b;
            }
        };
        if (!params.devices.empty()) {
            for (auto * dev : params.devices) { consider_gpu(dev); }
        } else {
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) { consider_gpu(ggml_backend_dev_get(i)); }
        }
        const bool mgpu_full_vram = min_gpu_total >= (size_t(16) << 30);
        const bool nano_mgpu_pp_pipe = pp_pipe_on && !nano_b1_on && mgpu_full_vram &&
                !mtp_hidden_env && !spec_uses_layer_inp &&
                llama_model_is_nano(model) && llama_model_host_expert_bytes(model) > 0 &&
                !params.embedding && !cparams.embeddings &&
                cparams.attention_type != LLAMA_ATTENTION_TYPE_NON_CAUSAL &&
                cparams.op_offload && !moe_cap_off && cparams.n_seq_max <= 1 &&
                (qwen4_auto_cache_on || params.moe_cache_size > 0) &&
                llama_model_n_devices(model) > 1 && params.split_mode == LLAMA_SPLIT_MODE_LAYER;
        const char * batch_env = getenv("LLAMA_NANO_B1_BATCH");
        const int64_t batch_cfg = batch_env && batch_env[0] ? atoll(batch_env) : 131072LL;
        if ((nano_b1_on || nano_mgpu_pp_pipe) && batch_cfg > 0 && !params.batch_size_explicit && !params.all_logits_tool &&
                params.n_gpu_layers != 0) {
            uint32_t target_b = (uint32_t) std::clamp<int64_t>(batch_cfg, 4096LL, 524288LL);
            const uint32_t ctx_raw = cparams.n_ctx > 0 ? cparams.n_ctx : (uint32_t) llama_model_n_ctx_train(model);
            const uint32_t ctx_eff = (params.kv_unified || cparams.n_seq_max <= 1)
                ? ctx_raw
                : ctx_raw / std::max<uint32_t>(1u, cparams.n_seq_max);
            if (ctx_eff > 0) {
                target_b = std::min(target_b, ctx_eff);
            }
            // Guard temporary host MTP hidden buffer (12 KiB/tok, shrunk back on decode) on low-RAM hosts.
            uint64_t ram_total = 0, ram_avail = 0;
            if (!batch_env && common_host_memory(ram_total, ram_avail)) {
                if (ram_avail < (uint64_t(4) << 30)) {
                    target_b = std::min<uint32_t>(target_b, 16384u);
                } else if (ram_avail < (uint64_t(8) << 30)) {
                    target_b = std::min<uint32_t>(target_b, 32768u);
                }
            }
            if (target_b > cparams.n_batch) {
                const uint32_t old_b = cparams.n_batch;
                cparams.n_batch = target_b;
                params.n_batch  = (int32_t) target_b;
                if (nano_b1_on) {
                    LOG_INF("%s: [NANO-B1] auto n_batch %u -> %u for single-pass layer-major prefill (LLAMA_NANO_B1_BATCH=0 or explicit -b overrides)\n",
                            __func__, old_b, target_b);
                } else {
                    LOG_INF("%s: [PP-PIPE] auto n_batch %u -> %u for pipelined multi-GPU prefill (LLAMA_MOE_CACHE_PP_PIPE=0 or explicit -b overrides)\n",
                            __func__, old_b, target_b);
                }
            }
        }
    }

    // embeddings need the whole batch in one ubatch, so n_batch must not be larger than n_ubatch
    // (server.cpp does this check for --embedding, but before the model is loaded)
    if (cparams.embeddings && cparams.n_batch > cparams.n_ubatch) {
        LOG_WRN("embeddings enabled: setting n_batch = n_ubatch = %u\n", cparams.n_ubatch);
        cparams.n_batch = cparams.n_ubatch;
        params.n_batch  = params.n_ubatch;
    }

    // load and optionally apply lora adapters
    for (auto & la : params.lora_adapters) {
        llama_adapter_lora_ptr lora;
        lora.reset(llama_adapter_lora_init(model, la.path.c_str()));
        if (lora == nullptr) {
            COM_ERR("failed to load lora adapter '%s'\n", la.path.c_str());
            return;
        }

        char buf[1024];
        la.ptr = lora.get();
        llama_adapter_meta_val_str(la.ptr, "adapter.lora.task_name", buf, sizeof(buf));
        la.task_name = buf;
        llama_adapter_meta_val_str(la.ptr, "adapter.lora.prompt_prefix", buf, sizeof(buf));
        la.prompt_prefix = buf;
        pimpl->lora.emplace_back(std::move(lora)); // copy to list of loaded adapters
    }

    // before the context, which sizes its graphs and its memory with the adapter in place
    params.speculative.selfdraft.lora = nullptr;
    if (params.speculative.uses_selfdraft()) {
        const std::string & path = params.speculative.selfdraft.adapter;
        llama_adapter_lora_ptr lora(llama_adapter_lora_init(model, path.c_str()));
        if (lora == nullptr) {
            COM_ERR("failed to load the self-draft adapter '%s'\n", path.c_str());
            return;
        }
        params.speculative.selfdraft.lora = lora.get();
        pimpl->lora.emplace_back(std::move(lora));
    }

    // updates params.sampling
    // TODO: fix naming
    common_init_sampler_from_model(model, params.sampling);

    if (params.sampling.ignore_eos && llama_vocab_eos(vocab) == LLAMA_TOKEN_NULL) {
        COM_WRN("%s", "vocab does not have an EOS token, ignoring --ignore-eos\n");
        params.sampling.ignore_eos = false;
    }

    // initialize once
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
        if (llama_vocab_is_eog(vocab, i)) {
            COM_TRC("added %s logit bias = %f\n", common_token_to_piece(vocab, i).c_str(), -INFINITY);
            params.sampling.logit_bias_eog.push_back({i, -INFINITY});
        }
    }

    if (params.sampling.ignore_eos) {
        // add EOG biases to the active set of logit biases
        params.sampling.logit_bias.insert(
                params.sampling.logit_bias.end(),
                params.sampling.logit_bias_eog.begin(), params.sampling.logit_bias_eog.end());
    }

    // init the backend samplers as part of the context creation
    pimpl->samplers.resize(cparams.n_seq_max);
    pimpl->samplers_seq_config.resize(cparams.n_seq_max);

    for (int i = 0; i < (int) cparams.n_seq_max; ++i) {
        pimpl->samplers[i].reset(common_sampler_init(model, params.sampling));
        pimpl->samplers_seq_config[i] = { i, common_sampler_get(pimpl->samplers[i].get()) };
    }

    if (params.sampling.backend_sampling) {
        cparams.samplers   = pimpl->samplers_seq_config.data();
        cparams.n_samplers = pimpl->samplers_seq_config.size();
    }

    if (const char * v = std::getenv("LLAMA_MOE_CACHE_SLOT_FLOOR"); v != nullptr && std::atoi(v) != 0) {
        static std::string written; // a value that did not come from here is the user's
        if (const std::string old = common_get_env("LLAMA_MOE_CACHE_ROUND_TOKENS"); old.empty() || old == written) {
            written = std::to_string(std::max(1, params.n_parallel)*params.speculative.usual_round_tokens());
            common_set_env("LLAMA_MOE_CACHE_ROUND_TOKENS", written);
        }
    }

    // the context takes this one-shot value; a second try has to see it again
    const size_t moe_any_keep_free = moe_any_raised ? llama_moe_cache_get_auto_keep_free() : 0;
    llama_context * lctx = llama_init_from_model(model, cparams);
    if (moe_any_raised && !llama_context_moe_stream_on(lctx)) {
        COM_WRN("no prompt expert streamer at %u prompt rows, starting at %u\n", cparams.n_ubatch, moe_any_ubatch);
        if (lctx != NULL) {
            llama_free(lctx);
        }
        cparams.n_ubatch = moe_any_ubatch;
        cparams.n_batch  = moe_any_batch;
        params.n_ubatch  = moe_any_p_ubatch;
        params.n_batch   = moe_any_p_batch;
        params.speculative.draft.n_ubatch_auto_cap = moe_any_draft_cap;
        params.card_preset_flags = moe_any_flags;
        llama_moe_cache_set_auto_keep_free(moe_any_keep_free);
        lctx = llama_init_from_model(model, cparams);
    }
    if (lctx == NULL) {
        COM_ERR("failed to create context with model '%s'\n", params.model.path.c_str());
        return;
    }

    pimpl->context.reset(lctx);

    // fork (NANODEF): checked right here, before adapters, warmup and any other observable work: the anonymous Nano load needs its ONEGRAPH cache
    if (llama_model_nano_anon_loaded(model) && !llama_context_og_active(lctx)) {
        nano_anon_no_cache = true;
        return;
    }

    // a size the user asked for must not end without a cache in silence (--moe-cache off with a size has its own warning)
    if (params.moe_cache_size != 0 && params.moe_cache_size != SIZE_MAX && lctx->moe_cache_bytes() == 0) {
        COM_WRN("the expert cache you asked for (--moe-cache-mib, --moe-cache-dev-mib or --moe-cache-slots) is NOT in use: %s\n",
                llama_model_n_expert(model) == 0 ? "this model has no experts" :
                "it needs layers with all of their experts in host memory (--cpu-moe or --n-cpu-moe N) and a GPU that can "
                "run them from a cache");
    }

    // fork DEFPATH: one WARN block, every speed lever on/off/overridden and why (LLAMA_ENGAGED_REPORT=0 hides it)
    common_arch_defaults_report(params, model, lctx);
    // fork (FEATLOG): feature status block + FEATURE-WHY-NOT lines, WARN level (log only; LLAMA_LOG_FEATURES=0 hides them)
    // a layout that keeps KV layers on the CPU takes F16 anyway (the fallback above): the cache arguments cost nothing there
    if (!params.sj_kvarn_lost_by.empty()) {
        const common_gguf_info info = common_get_gguf_info(params.model.path);
        const bool keeps = info.family == "inkling2" || info.family == "inkling2_loop" || info.family == "qwen4exp" || info.family == "nemochonk";
        if (!keeps && common_sjkvarn_kv_on_cpu(mparams.n_gpu_layers, info.n_layer)) {
            params.sj_kvarn_lost_by.clear();
        }
    }
    common_feature_status_report(params, model, lctx);

    set_process_priority(params.cpuparams.priority);

    pimpl->threadpools.init(lctx, params);
}

llama_model * common_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_init_result::context() {
    return pimpl->context.get();
}

common_sampler * common_init_result::sampler(llama_seq_id seq_id) {
    if (seq_id < 0 || seq_id >= (int) pimpl->samplers.size()) {
        return nullptr;
    }
    return pimpl->samplers[seq_id].get();
}

void common_init_result::reset_samplers() {
    for (int i = 0; i < (int) pimpl->samplers.size(); ++i) {
        llama_sampler_reset(common_sampler_get(pimpl->samplers[i].get()));
    }
}

std::vector<llama_adapter_lora_ptr> & common_init_result::lora() {
    return pimpl->lora;
}

// only for warmup and probe decodes, fill zeros as dummy input
static void common_batch_set_zero_state(common_batch & batch, const llama_model * model, std::vector<float> & zeros) {
    zeros.assign(llama_model_n_embd_nextn(model), 0.0f);
    for (int32_t i = 0; i < batch.size(); ++i) {
        batch.set_embd_state(i, { zeros.data(), 1, zeros.size() });
    }
}

static common_init_result_ptr common_init_from_params_once(common_params & params, bool model_only, bool nano_anon_off) {
    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        // the guard itself runs at -sm parsing (common/arg.cpp); ggml-cuda logs the value it actually uses ([Q4-AUX])
        const char * e = getenv("GGML_CUDA_Q4_AUX_STREAM");
        COM_INF("%s: -sm tensor: GGML_CUDA_Q4_AUX_STREAM=%s\n", __func__, e ? e : "(unset)");
    }
    common_init_result_ptr res(new common_init_result(params, model_only, nano_anon_off));
    if (res->nano_anon_no_cache) { return res; } // the wrapper reloads with mmap

    llama_model * model = res->model();
    if (model == NULL) {
        COM_ERR("failed to load model '%s'\n", params.model.path.c_str());
        return res;
    }

    if (model_only) {
        return res;
    }

    llama_context * lctx = res->context();
    if (lctx == NULL) {
        COM_ERR("failed to create context with model '%s'\n", params.model.path.c_str());
        return res;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (params.ctx_shift && !llama_memory_can_shift(llama_get_memory(lctx))) {
        COM_WRN("%s", "KV cache shifting is not supported for this context, disabling KV cache shifting\n");
        params.ctx_shift = false;
    }

    const bool cvec_has_glp = std::any_of(params.control_vectors.begin(), params.control_vectors.end(),
            [](const common_control_vector_load_info & info) { return common_glp_is_glp_file(info.fname); });

    if (cvec_has_glp) {
        common_glp_load_params glp_params;
        glp_params.n_layer     = llama_model_n_layer(model);
        glp_params.n_embd      = llama_model_n_embd(model);
        glp_params.n_streams   = llama_model_n_residual_streams(model);
        glp_params.layer_start = params.control_vector_layer_start;
        glp_params.layer_end   = params.control_vector_layer_end;

        if (params.control_vectors.size() == 1 && params.control_vector_mode != LLAMA_CVEC_MODE_ADD) {
            COM_WRN("%s", "--control-vector-mode is ignored: a GLP file defines its own mode\n");
        }

        common_glp_data glp;
        std::string err;
        if (!common_glp_load_set(params.control_vectors, params.control_vector_mode, glp_params, glp, err)) {
            // never continue without the requested edit
            throw std::runtime_error(err);
        }
        if (!common_glp_apply(lctx, glp)) {
            throw std::runtime_error("failed to apply the GLP control vector");
        }
        if (params.control_vector_think_start >= 0) {
            llama_set_adapter_cvec_rows(lctx, true, nullptr, 0); // reserve the graph that limits the rows, no row yet
        }
        if (glp.n_active > 0) {
            res->cvec_cache_salt = glp.cache_salt;
        }
        if (!params.decensor_spec.empty()) {
            COM_WRN("%s", "decensor: explicit --control-vector supplied; skipping --decensor\n");
        }
    } else if (!params.control_vectors.empty()) {
        if (params.control_vector_layer_start <= 0) params.control_vector_layer_start = 1;
        if (params.control_vector_layer_end   <= 0) params.control_vector_layer_end   = llama_model_n_layer(model);

        const auto cvec = common_control_vector_load(params.control_vectors, llama_model_n_layer(model), params.control_vector_mode);
        if (cvec.n_embd == -1) {
            return res;
        }

        int err = llama_set_adapter_cvec_ex(
                lctx,
                cvec.data.data(),
                cvec.data.size(),
                cvec.n_embd,
                cvec.n_dir,
                params.control_vector_layer_start,
                params.control_vector_layer_end,
                params.control_vector_mode,
                cvec.scale);
        if (err) {
            return res;
        }
        if (params.control_vector_think_start >= 0) {
            // before the buffers are reserved; the server names the rows for every batch
            llama_set_adapter_cvec_rows(lctx, true, nullptr, 0);
        }
        if (!params.decensor_spec.empty()) {
            COM_WRN("%s", "decensor: explicit --control-vector supplied; skipping --decensor\n");
        }
    } else if (!params.decensor_spec.empty() && !common_decensor_spec_is_off(params.decensor_spec)) {
        common_decensor_params dp;
        dp.spec          = params.decensor_spec;
        dp.cache_dir     = params.decensor_dir;
        dp.hf_repo       = params.decensor_repo;
        dp.hf_token      = params.hf_token;
        dp.chat_template = params.chat_template;
        dp.strength      = params.decensor_strength;
        dp.strength_explicit = params.decensor_strength_explicit;
        dp.layer_start   = params.control_vector_layer_start;
        dp.layer_end     = params.control_vector_layer_end;
        dp.offline       = params.offline;
        dp.is_embedding  = params.embedding;
        dp.restore_cb_eval = params.cb_eval;
        dp.restore_cb_eval_user_data = params.cb_eval_user_data;
        std::string dp_id;
        const bool dp_ok = common_decensor_apply(model, lctx, params.model.path, dp, &dp_id);
        const std::string & spec = params.decensor_spec;
        if (!dp_ok) {
            if (common_decensor_spec_is_local_file(spec)) {
                throw std::runtime_error("decensor: failed to load explicit decensor map '" + spec + "'");
            }
            COM_WRN("%s", "decensor: failed to apply runtime decensoring map; continuing without it\n");
        } else if (params.decensor_strength > 0.0f && !dp_id.empty()) {
            res->decensor_applied = true;
            res->decensor_id      = std::move(dp_id);
        }
    }

    if (llama_pooling_type(lctx) == LLAMA_POOLING_TYPE_RANK) {
        bool ok = true;

        if (llama_vocab_bos(vocab) == LLAMA_TOKEN_NULL) {
            COM_WRN("%s", "vocab does not have a  BOS token, reranking will not work\n");
            ok = false;
        }

        bool has_eos = llama_vocab_eos(vocab) != LLAMA_TOKEN_NULL;
        bool has_sep = llama_vocab_sep(vocab) != LLAMA_TOKEN_NULL;
        bool has_rerank_prompt = llama_model_chat_template(model, "rerank") != NULL;

        if (!has_eos && !has_sep && !has_rerank_prompt) {
            COM_WRN("%s", "vocab does not have an EOS token, SEP token, or rerank prompt. Reranking will not work\n");
            ok = false;
        } else if (!has_eos) {
            COM_WRN("%s", "vocab does not have an EOS token, using SEP token as fallback\n");
        }

        if (!ok) {
            return res;
        }
    }

    if (!params.lora_init_without_apply) {
        common_set_adapter_lora(lctx, params.lora_adapters);
    }

    if (params.warmup) {
        COM_TRC("%s", "warming up the model with an empty run - please wait ... (--no-warmup to disable)\n");

        std::vector<llama_token> tmp;
        llama_token bos = llama_vocab_bos(vocab);
        llama_token eos = llama_vocab_eos(vocab);

        // some models (e.g. T5) don't have a BOS token
        if (bos != LLAMA_TOKEN_NULL) {
            tmp.push_back(bos);
        }
        if (eos != LLAMA_TOKEN_NULL) {
            tmp.push_back(eos);
        }
        if (tmp.empty()) {
            tmp.push_back(0);
        }

        // a fatal error in the warmup (e.g. a compute buffer that cannot be allocated) fails every later decode
        // too: report it as an init error instead of starting a context that cannot run. the context is freed, so
        // callers take their existing "failed to create context" path
        const auto check_warmup = [](int32_t ret, const char * what) {
            if (ret < 0) {
                COM_ERR("warmup %s failed, ret = %d\n", what, ret);
                return false;
            }
            if (ret != 0) {
                COM_WRN("warmup %s did not complete, ret = %d\n", what, ret);
            }
            return true;
        };
        bool warmup_ok = true;

        if (llama_model_has_encoder(model)) {
            common_batch batch = common_batch_get_one(lctx, tmp);
            // an encoder warmup failure only warns (some encoder GGUFs carry special token ids it cannot run)
            const int32_t ret = llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get());
            if (ret != 0) {
                COM_WRN("warmup encode did not complete, ret = %d\n", ret);
            }
            llama_token decoder_start_token_id = llama_model_decoder_start_token(model);
            if (decoder_start_token_id == LLAMA_TOKEN_NULL) {
                decoder_start_token_id = bos;
            }
            tmp.clear();
            tmp.push_back(decoder_start_token_id);
        }
        if (llama_model_has_decoder(model)) {
            tmp.resize(std::min(tmp.size(), (size_t) params.n_batch));
            common_batch batch = common_batch_get_one(lctx, tmp);
            std::vector<float> zeros;
            common_batch_set_zero_state(batch, model, zeros);
            warmup_ok = check_warmup(llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()), "decode");

            // fork PROMPTWARM: also run batches of other widths, so the first prompt and the first short message after the start
            // do not pay the lazy loading of their kernels. LLAMA_WARMUP_PROMPT: unset/0 = off, else a list of row counts, one
            // batch each ("7,45,512"; 1 = one n_ubatch; "u" = one row for each sequence the context can hold: several users' step)
            const char * pw_env = getenv("LLAMA_WARMUP_PROMPT");
            int n_pw_last = 0; // rows the memory holds after the last of them
            for (const auto & item : string_split<std::string>(pw_env ? pw_env : "", ',')) {
                const bool users = item == "u"; // needs a memory with a stream or a place per sequence, as the server's own steps do
                const int pw_req = users ? (int) llama_n_seq_max(lctx) : atoi(item.c_str());
                int n_pw = pw_req == 1 ? (int) llama_n_ubatch(lctx) : pw_req;
                n_pw = std::min({ n_pw, (int) llama_n_ubatch(lctx), (int) llama_n_batch(lctx), (int) llama_n_ctx_seq(lctx) - 1 });
                if (!warmup_ok || n_pw <= (users ? 1 : (int) tmp.size())) {
                    continue;
                }
                const int64_t t_pw = ggml_time_us();
                llama_memory_clear(llama_get_memory(lctx), true);
                common_batch pbatch(lctx);
                for (int i = 0; i < n_pw; ++i) {
                    pbatch.add(tmp[0], users ? 0 : i, users ? i : 0, users || i == n_pw - 1);
                }
                std::vector<float> pzeros;
                common_batch_set_zero_state(pbatch, model, pzeros);
                warmup_ok = check_warmup(llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, pbatch.get()), "prompt decode");
                llama_synchronize(lctx);
                COM_INF("warmup: batch of %d rows%s, %.0f ms\n", n_pw, users ? ", one a sequence" : "", (ggml_time_us() - t_pw)/1000.0);
                n_pw_last = users ? n_pw_last : n_pw;
            }
            // a full sliding window is as large as in any later checkpoint: page-lock the buffer the copies go through now
            const int n_swa = llama_model_n_swa(model);
            if (warmup_ok && params.warmup_ckpt && n_swa > 0 && n_pw_last >= n_swa) {
                llama_state_seq_async_reserve(lctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }
        }
        if (!warmup_ok) {
            res->free_context();
            return res;
        }
        if (params.warmup_ckpt && (llama_model_is_hybrid(model) || llama_model_is_recurrent(model))) { // whose state has one size, whatever the sequence holds
            llama_state_seq_async_reserve(lctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        }
        llama_memory_clear(llama_get_memory(lctx), true);
        llama_synchronize(lctx);
        llama_perf_context_reset(lctx);

        // reset samplers to reset RNG state after warmup to the seeded state
        res->reset_samplers();
    }

    return res;
}

void common_init_result::free_context() {
    pimpl->samplers.clear();
    pimpl->samplers_seq_config.clear();
    pimpl->context.reset();
}

common_init_result::~common_init_result() = default;

std::string common_get_model_endpoint() {
    std::string endpoint = common_get_env("MODEL_ENDPOINT");
    if (endpoint.empty()) {
        // the HF_ENDPOINT variable is respected for backward compatibility
        endpoint = common_get_env("HF_ENDPOINT");
    }
    if (endpoint.empty()) {
        return "https://huggingface.co/";
    }
    if (endpoint.back() != '/') {
        endpoint += '/';
    }
    return endpoint;
}

char * common_get_model_or_exit(int argc, char * argv[]) {
    if (argc > 1) {
        return argv[1];
    }

    char * path = getenv("LLAMACPP_TEST_MODELFILE");
    if (!path || strlen(path) == 0) {
        fprintf(stderr, "\033[33mWARNING: No model file provided. Skipping this test. Set LLAMACPP_TEST_MODELFILE=<gguf_model_path> to silence this warning and run this test.\n\033[0m");
        exit(EXIT_SUCCESS);
    }

    return path;
}

common_context_seq_rm_type common_context_can_seq_rm(llama_context * ctx) {
    auto * mem = llama_get_memory(ctx);
    if (mem == nullptr) {
        return COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    }

    if (llama_n_rs_seq(ctx) > 0) {
        COM_TRC("%s", "the context supports bounded partial sequence removal\n");
        return COMMON_CONTEXT_SEQ_RM_TYPE_RS;
    }

    common_context_seq_rm_type res = COMMON_CONTEXT_SEQ_RM_TYPE_PART;

    llama_memory_clear(mem, true);

    // eval 2 tokens to check if the context is compatible
    std::vector<llama_token> tmp;
    tmp.push_back(0);
    tmp.push_back(0);

    {
        // On MTP/draft contexts (ctx_other != nullptr), probe KV sequence removal with output=false
        // so we do not invoke the full LM head or trigger a false draft shortlist fallback before
        // speculative initialization attaches backend samplers.
        const bool is_draft_probe = llama_get_ctx_other(ctx) != nullptr;
        common_batch batch(ctx);
        if (is_draft_probe) {
            llama_pos pos = llama_memory_seq_pos_max(mem, 0) + 1;
            for (const llama_token tok : tmp) {
                batch.add(tok, pos++, 0, /*output=*/ false);
            }
        } else {
            batch = common_batch_get_one(ctx, tmp);
        }
        std::vector<float> zeros;
        common_batch_set_zero_state(batch, llama_get_model(ctx), zeros);
        for (int32_t off = 0; off < batch.size();) {
            const int32_t n = std::min<uint32_t>(llama_n_batch(ctx), batch.size() - off);
            const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(off, n));
            if (ret != 0) {
                COM_ERR("llama_process() failed: %d\n", ret);
                res = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
                goto done;
            }
            off += n;
        }
    }

    // try to remove the last tokens
    if (!llama_memory_seq_rm(mem, 0, 1, -1)) {
        COM_TRC("%s", "the context does not support partial sequence removal\n");
        res = COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        goto done;
    }

done:
    llama_memory_clear(mem, true);
    llama_synchronize(ctx);

    return res;
}

static void common_context_seq_rm(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    auto * mem = llama_get_memory(ctx);
    if (!llama_memory_seq_rm(mem, seq_id, p0, p1)) {
        GGML_ABORT("%s", string_format("failed to remove sequence %d with p0=%d, p1=%d\n", seq_id, p0, p1).c_str());
    }
}

static void common_context_seq_cp(llama_context * ctx, llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_cp(mem, seq_id_src, seq_id_dst, p0, p1);
}

static void common_context_seq_add(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_add(mem, seq_id, p0, p1, delta);
}

void common_memory::init(llama_context * ctx_tgt, llama_context * ctx_dft) {
    this->ctx_tgt = ctx_tgt;
    this->ctx_dft = ctx_dft;
}

void common_memory::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    common_context_seq_rm(ctx_tgt, seq_id, p0, p1);
    if (ctx_dft) {
        common_context_seq_rm(ctx_dft, seq_id, p0, p1);
    }
}

bool common_memory::try_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1, const char ** who) const {
    if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, p0, p1)) {
        if (who) { *who = "target"; }
        return false;
    }
    if (ctx_dft && !llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, p0, p1)) {
        if (who) { *who = "draft"; }
        return false;
    }
    return true;
}

void common_memory::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) const {
    common_context_seq_cp(ctx_tgt, seq_id_src, seq_id_dst, p0, p1);
    if (ctx_dft) {
        // Cross-stream seq_cp copies GPU KV buffers directly; finish any pending async draft inject first.
        if (llama_context_dspine_pipe_mode(ctx_dft) == 1) {
            llama_synchronize(ctx_dft);
        }
        common_context_seq_cp(ctx_dft, seq_id_src, seq_id_dst, p0, p1);
    }
}

void common_memory::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) const {
    common_context_seq_add(ctx_tgt, seq_id, p0, p1, delta);
    if (ctx_dft) {
        if (llama_context_dspine_pipe_mode(ctx_dft) == 1) {
            llama_synchronize(ctx_dft);
        }
        common_context_seq_add(ctx_dft, seq_id, p0, p1, delta);
    }
}

void common_set_adapter_lora(struct llama_context * ctx, std::vector<common_adapter_lora_info> & lora) {
    std::vector<llama_adapter_lora *> loras;
    std::vector<float> scales;

    for (auto & la: lora) {
        loras.push_back(la.ptr);
        scales.push_back(la.scale);
    }

    llama_set_adapters_lora(ctx, loras.data(), loras.size(), scales.data());
}

// fork (SJKV-HEADS): Qwen 3.5 and Gemma 4 run SJ-KVaRN attention head-split under -sm tensor by default
// (LLAMA_TSPLIT_SJKV_HEADS unset). Settings the split cannot serve and that only the caller knows are checked here,
// before the load: any of them keeps the attention replicated with one log line (load_tensors checks -ngl, -ot, LSA,
// and elastic KV itself). LLAMA_TSPLIT_SJKV_HEADS=1 skips this and keeps named errors; =0 turns the split off.
static std::string common_sjkv_heads_veto(const common_params & params) {
    const char * env = getenv("LLAMA_TSPLIT_SJKV_HEADS");
    const std::string arch = common_arch_of_model(params.model.path);
    if ((env != nullptr && env[0] != '\0') || params.split_mode != LLAMA_SPLIT_MODE_TENSOR ||
            (params.sj_kvarn_bits_k == 0 && params.sj_kvarn_bits_v == 0) ||
            (arch != "gemma4" && arch != "qwen35")) {
        return {};
    }
    if (params.no_kv_offload) {
        return "--no-kv-offload";
    }
    if (params.sj_kvarn_edge_layers > 0) {
        return "--sjkvarn-edge-layers";
    }
    if (!params.sj_kvarn_transform.empty()) {
        return "--sjkvarn-transform (WUSH)";
    }
    if (params.kv_stream_arena_mib != 0) {
        return "the KV stream arena";
    }
    if (const char * ee = getenv("LLAMA_ELASTIC_KV"); ee && atoi(ee) != 0) {
        return "LLAMA_ELASTIC_KV";
    }
    const auto & d = params.speculative.draft;
    if (!params.speculative.has_dft() || common_arch_of_model(d.mparams.path) != "gemma4-assistant") {
        return {};
    }
    // the drafter reads the main cache in place: it must be fully offloaded on the same devices in the same order
    if (const char * one = getenv("GGML_TS_DRAFT_ONE_CARD"); one != nullptr && one[0] != '\0' &&
            strcmp(one, "off") != 0 && strcmp(one, "-1") != 0) {
        return "GGML_TS_DRAFT_ONE_CARD pins the drafter to one card";
    }
    const common_gguf_info di = common_get_gguf_info(d.mparams.path);
    if (d.n_gpu_layers >= 0 && (di.n_layer == 0 || d.n_gpu_layers < (int32_t) di.n_layer + 1)) {
        return "-ngld below all drafter layers";
    }
    auto strip = [](const std::vector<ggml_backend_dev_t> & v) {
        std::vector<ggml_backend_dev_t> r;
        for (auto * x : v) { if (x != nullptr) { r.push_back(x); } }
        return r;
    };
    if (!d.devices.empty() && strip(d.devices).empty()) {
        return "-devd none (drafter on the CPU)";
    }
    if (!d.devices.empty() && strip(d.devices) != strip(params.devices)) {
        return "-devd differs from -dev";
    }
    static const char * names[] = { "attn_q.weight", "attn_output.weight", "attn_q_norm.weight", "rope_freqs.weight" };
    for (const auto & o : d.tensor_buft_overrides) {
        if (o.pattern == nullptr) {
            continue;
        }
        const std::regex re(o.pattern);
        for (uint32_t il = 0; il < std::max<uint32_t>(di.n_layer, 8); ++il) {
            for (const char * n : names) {
                if (std::regex_search("blk." + std::to_string(il) + "." + n, re)) {
                    return std::string("-otd '") + o.pattern + "' moves drafter attention weights";
                }
            }
        }
    }
    return {};
}

struct llama_model_params common_model_params_to_llama(common_params & params) {
    auto mparams = llama_model_default_params();

    if (!params.devices.empty()) {
        mparams.devices = params.devices.data();
    }

    mparams.n_gpu_layers    = params.n_gpu_layers;
    mparams.main_gpu        = params.main_gpu;
    mparams.split_mode      = params.split_mode;
    mparams.load_mode       = params.load_mode;
    mparams.lazy_mode       = params.lazy_mode;
    mparams.repack_cache    = params.repack_cache.empty() ? nullptr : params.repack_cache.c_str();
    mparams.moe_mirror_dir  = params.moe_mirror_dir.empty() ? nullptr : params.moe_mirror_dir.c_str();
    mparams.tensor_split    = params.tensor_split;
    mparams.check_tensors   = params.check_tensors;
    mparams.use_extra_bufts = !params.no_extra_bufts;
    mparams.no_host         = params.no_host;
    // fork: the launcher can budget host RAM while keeping device auto-fit off (LLAMA_LAUNCHER_FIT_RAM=1)
    mparams.fit_ram         = params.fit_params || params.fit_ram_only;
    mparams.fit_ram_full_arena = params.fit_ram_only;
    mparams.moe_keep_on_gpu = false; // the start decides the expert placement itself (--fit, or the check under --fit off)
    mparams.sj_kvarn        = params.sj_kvarn_bits_k > 0 || params.sj_kvarn_bits_v > 0;
    if (params.speculative.draft.compact_moe && !params.speculative.has_dft()) {
        mparams.compact_draft_moe_mode = params.speculative.draft.compact_moe_load_mode;
    }
    if (const std::string why = common_sjkv_heads_veto(params); !why.empty()) {
        mparams.sjkv_heads_veto = true;
        static bool logged = false;
        if (!logged) {
            logged = true;
            LOG_INF("%s: SJ-KVaRN attention runs replicated on every device (the default head split is off: %s; "
                    "LLAMA_TSPLIT_SJKV_HEADS=1 forces it)\n", __func__, why.c_str());
        }
    }

    if (params.kv_overrides.empty()) {
        mparams.kv_overrides = NULL;
    } else {
        GGML_ASSERT(params.kv_overrides.back().key[0] == 0 && "KV overrides not terminated with empty key");
        mparams.kv_overrides = params.kv_overrides.data();
    }

    if (params.tensor_buft_overrides.empty()) {
        mparams.tensor_buft_overrides = NULL;
    } else {
        GGML_ASSERT(params.tensor_buft_overrides.back().pattern == nullptr && "Tensor buffer overrides not terminated with empty pattern");
        mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
    }

    mparams.progress_callback           = params.load_progress_callback;
    mparams.progress_callback_user_data = params.load_progress_callback_user_data;
    mparams.no_alloc                    = params.no_alloc;
    mparams.load_mtp                    = params.load_mtp ||
                                          std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end() ||
                                          std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params.speculative.types.end();

    return mparams;
}

int32_t common_context_n_batch(const common_params & params) {
    const uint32_t n_rs_seq = params.speculative.need_n_rs_seq();
    return n_rs_seq > 0 ? std::max<int32_t>(params.n_batch, (int32_t) n_rs_seq + 2) : params.n_batch;
}

struct llama_model * common_model_load(const std::vector<std::string> & paths, const struct llama_model_params & mparams) {
    if (paths.size() == 1) {
        return llama_model_load_from_file(paths[0].c_str(), mparams);
    }

    std::vector<const char *> c_paths;
    c_paths.reserve(paths.size());
    for (const auto & path : paths) {
        c_paths.push_back(path.c_str());
    }
    return llama_model_load_from_splits(c_paths.data(), c_paths.size(), mparams);
}

struct llama_context_params common_context_params_to_llama(const common_params & params) {
    auto cparams = llama_context_default_params();

    cparams.n_ctx             = params.n_ctx;
    cparams.n_seq_max         = params.n_parallel;
    cparams.n_parallel        = params.n_parallel > 0 ? (uint32_t) params.n_parallel : 1u;
    cparams.n_outputs_max     = params.n_outputs_max;
    cparams.n_rs_seq          = params.speculative.need_n_rs_seq();
    cparams.gdn_replay        = params.gdn_replay;
    cparams.n_outputs_max     = std::max(params.n_outputs_max, 0);
    cparams.n_outputs_max_per_seq = std::max(params.n_outputs_max_per_seq, 0);
    cparams.dspine_pipe_mode  = (params.speculative.draft.dflash2_tune && std::getenv("LLAMA_DSPINE_PIPE") == nullptr) ? 1 : -1;
    cparams.n_batch           = params.n_batch;
    cparams.n_ubatch          = params.n_ubatch;

    if (cparams.n_rs_seq > 0) {
        const uint32_t n_batch_min = cparams.n_rs_seq + 2;
        cparams.n_batch  = (uint32_t) common_context_n_batch(params);
        cparams.n_ubatch = std::max(cparams.n_ubatch, n_batch_min);
    }

    cparams.n_threads         = params.cpuparams.n_threads;
    cparams.n_threads_batch   = params.cpuparams_batch.n_threads == -1 ?
                                params.cpuparams.n_threads : params.cpuparams_batch.n_threads;
    cparams.embeddings        = params.embedding;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.rope_freq_base    = params.rope_freq_base;
    cparams.rope_freq_scale   = params.rope_freq_scale;
    cparams.yarn_ext_factor   = params.yarn_ext_factor;
    cparams.yarn_attn_factor  = params.yarn_attn_factor;
    cparams.yarn_beta_fast    = params.yarn_beta_fast;
    cparams.yarn_beta_slow    = params.yarn_beta_slow;
    cparams.yarn_orig_ctx     = params.yarn_orig_ctx;
    cparams.pooling_type      = params.pooling_type;
    cparams.attention_type    = params.attention_type;
    cparams.flash_attn_type   = params.flash_attn_type;
    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;
    cparams.offload_kqv       = !params.no_kv_offload;
    cparams.no_perf           = params.no_perf;
    cparams.op_offload        = !params.no_op_offload;
    cparams.swa_full          = params.swa_full;
    cparams.kv_unified        = params.kv_unified;
    {
        // --slot-ctx with reserved caps only: the graph reserve is sized for the largest cap, not the shared pool.
        // A shared slot (0) may grow to the shared budget, so the whole-pool reserve stays.
        // MERGE17 (cand12, flag-off rule): opt-in, LLAMA_SLOT_CTX_RESERVE=1 turns it on; unset = the whole-pool reserve as before
        const char * e = getenv("LLAMA_SLOT_CTX_RESERVE");
        int32_t cap = 0;
        bool    ok  = params.kv_unified && (int) params.slot_ctx.size() == params.n_parallel && e && strcmp(e, "1") == 0;
        for (const int32_t n : params.slot_ctx) {
            ok  = ok && n > 0;
            cap = std::max(cap, n);
        }
        cparams.n_ctx_seq_cap = ok ? (uint32_t) cap : 0;
    }
    if (params.n_seq_tree > 0) {
        // UZU-1T: the tree paths are sequences of their own next to the slot's, over the slot's whole context
        cparams.n_seq_max  = params.n_parallel + params.n_seq_tree;
        cparams.kv_unified = true;
    }

    cparams.type_k = params.cache_type_k;
    cparams.type_v = params.cache_type_v;
    cparams.kv_stream_arena_mib = params.kv_stream_arena_mib;

    cparams.sj_kvarn_bits_k = params.sj_kvarn_bits_k;
    cparams.sj_kvarn_bits_v = params.sj_kvarn_bits_v;
    cparams.sj_kvarn_tail   = params.sj_kvarn_tail;
    cparams.sj_kvarn_sink   = params.sj_kvarn_sink;
    cparams.sj_kvarn_staging_type = params.sj_kvarn_staging_type;
    cparams.sj_kvarn_sink_type = params.sj_kvarn_sink_type;
    cparams.sj_kvarn_body_type = params.sj_kvarn_body_type;
    cparams.sj_kvarn_tail_max = params.sj_kvarn_tail_max;
    cparams.sj_kvarn_edge_layers = params.sj_kvarn_edge_layers;
    cparams.sj_kvarn_edge_bits_k = params.sj_kvarn_edge_bits_k;
    cparams.sj_kvarn_edge_bits_v = params.sj_kvarn_edge_bits_v;
    cparams.sj_kvarn_flush_chunk = params.sj_kvarn_flush_chunk;
    cparams.kv_gpu_tokens = params.kv_gpu_tokens;
    cparams.kv_gpu_tokens_explicit = params.kv_gpu_tokens_explicit;
    cparams.kv_tier_mode = params.kv_tier_mode;
    // QSA CLOCK resident KV requires CUDA QSA resident buffer support and D=256 QSA heads.
    const common_gguf_info kv_model_info = params.model.path.empty() ? common_gguf_info{} : common_get_gguf_info(params.model.path);
    const bool sj_enabled = params.sj_kvarn_bits_k > 0 || params.sj_kvarn_bits_v > 0;
    const bool qsa_clock_fmt_ok = sj_enabled &&
            params.sj_kvarn_bits_k == 4 && params.sj_kvarn_bits_v == 4 &&
            (params.sj_kvarn_body_type == GGML_TYPE_F32 || params.sj_kvarn_body_type == GGML_TYPE_COUNT);
    const bool is_qsa_clock_model = common_gguf_qsa_clock_capable(kv_model_info);
    const bool known_qsa_family = kv_model_info.arch == "qwen4exp" || kv_model_info.arch == "deepseek4" || kv_model_info.arch == "deepseek41";
    const bool qsa_clock_head_ok = kv_model_info.arch.empty() || is_qsa_clock_model ||
            (!kv_model_info.has_compress_ratios && !known_qsa_family);
    const char * cuda_qsa_fail_reason = nullptr;
    const bool cuda_qsa_gpu_ok = common_has_cuda_qsa_gpu(params, &cuda_qsa_fail_reason);
    if (is_qsa_clock_model &&
            params.kv_gpu_tokens_set && cparams.kv_gpu_tokens > 0 && (!qsa_clock_fmt_ok || !cuda_qsa_gpu_ok)) {
        if (!sj_enabled) {
            throw std::invalid_argument("--kv-gpu-tokens > 0 requires SJ-KVaRN 4/4 (-ctk sjkvarn4 -ctv sjkvarn4); incompatible with -ctk " +
                    std::string(ggml_type_name(params.cache_type_k)) + " -ctv " + std::string(ggml_type_name(params.cache_type_v)));
        }
        if (!qsa_clock_fmt_ok) {
            throw std::invalid_argument("--kv-gpu-tokens > 0 requires scalar SJ-KVaRN 4/4 (F32 body); omit --sjkvarn-body-type sjkvarn4t/turbo4 and use -ctk sjkvarn4 -ctv sjkvarn4");
        }
        throw std::invalid_argument(cuda_qsa_fail_reason
                ? cuda_qsa_fail_reason
                : "--kv-gpu-tokens > 0 requires a CUDA QSA-resident GPU backend");
    }
    if (!params.kv_gpu_tokens_set && cparams.kv_gpu_tokens > 0 &&
            (!qsa_clock_head_ok || !qsa_clock_fmt_ok || !cuda_qsa_gpu_ok)) {
        cparams.kv_gpu_tokens = 0;
        if (is_qsa_clock_model) {
            const std::string arch_name = kv_model_info.arch.empty() ? "QSA" : kv_model_info.arch;
            std::string warn_msg;
            if (params.no_kv_offload) {
                warn_msg = arch_name + " QSA CLOCK host KV paging disabled by --no-kv-offload (-nkvo): all KV lives in slow host RAM (omit -nkvo for fast GPU CLOCK paging)";
            } else if (!sj_enabled) {
                warn_msg = string_format("%s QSA CLOCK host KV paging disabled because KV cache is %s/%s: entire KV cache and uncompacted indexer stay in VRAM (use -ctk sjkvarn4 -ctv sjkvarn4 for host KV paging)",
                        arch_name.c_str(), ggml_type_name(params.cache_type_k), ggml_type_name(params.cache_type_v));
            } else if (!qsa_clock_fmt_ok) {
                warn_msg = string_format("%s QSA CLOCK host KV paging disabled for SJ-KVaRN %u/%u (body=%s; requires scalar 4/4 with F32 body): full KV stays in VRAM and leaves less room for expert cache",
                        arch_name.c_str(), params.sj_kvarn_bits_k, params.sj_kvarn_bits_v,
                        params.sj_kvarn_body_type == GGML_TYPE_I16 ? "sjkvarn4t" : ggml_type_name(params.sj_kvarn_body_type));
            } else if (params.n_gpu_layers == 0) {
                warn_msg = arch_name + " QSA CLOCK host KV paging disabled (-ngl 0): running KV on CPU";
            } else {
                warn_msg = arch_name + " QSA CLOCK host KV paging disabled: no CUDA QSA-resident backend available";
            }
            static std::mutex clock_warn_mtx;
            static std::string clock_warn_last;
            std::lock_guard<std::mutex> lk(clock_warn_mtx);
            if (clock_warn_last != warn_msg) {
                clock_warn_last = warn_msg;
                LOG_WRN("%s: %s\n", __func__, warn_msg.c_str());
            }
        }
    }
    // fork (KVNP / CLOCK-MU): CUDA_QSA_Clock_ (--kv-gpu-tokens > 0) supports multi-stream scalar SJ-KVaRN 4/4
    // with F32 body and D=256 on QSA CLOCK-capable models (per-stream union_ids + per-stream desc table). Keep default
    // when n_ctx > 0 (under both --fit on and --fit off) so multi-slot configs stay protected against VRAM KV blowups.
    const bool multi_stream_clock_ok = common_qsa_clock_multi_stream_ok(cparams, kv_model_info);
    if (!params.kv_gpu_tokens_set && cparams.kv_gpu_tokens > 0 && cparams.n_seq_max > 1 &&
            !(multi_stream_clock_ok && cparams.n_ctx > 0)) {
        cparams.kv_gpu_tokens = 0;
        static std::atomic<bool> kvnp_logged{false};
        if (params.sj_kvarn_bits_k > 0 && params.sj_kvarn_bits_v > 0 && !kvnp_logged.exchange(true)) {
            LOG_WRN("%s: [KVNP] %u sequences: --kv-gpu-tokens defaults to 0 (all QSA KV on the GPU)\n",
                    __func__, cparams.n_seq_max);
        }
    }
    // Auto-raise default --kv-gpu-tokens when a larger --sjkvarn-tail-max or indexer_top_k shrinks CLOCK page slots below 8 selections.
    if (!params.kv_gpu_tokens_set && cparams.kv_gpu_tokens > 0 && multi_stream_clock_ok) {
        const uint32_t raised = common_qsa_clock_min_cells(
                cparams.sj_kvarn_sink, cparams.sj_kvarn_tail, cparams.sj_kvarn_tail_max, kv_model_info.indexer_top_k);
        if (cparams.kv_gpu_tokens < raised) {
            const uint64_t exact = uint64_t(cparams.sj_kvarn_sink) + std::max(cparams.sj_kvarn_tail, cparams.sj_kvarn_tail_max);
            LOG_INF("%s: raising default --kv-gpu-tokens %u -> %u to keep minimum CLOCK page slots for sink+tail-max=%" PRIu64 "\n",
                    __func__, cparams.kv_gpu_tokens, raised, exact);
            cparams.kv_gpu_tokens = raised;
        }
    }
    cparams.sj_kvarn_transform = params.sj_kvarn_transform.empty() ? nullptr : params.sj_kvarn_transform.c_str();
    cparams.type_s = params.cache_type_s;

    if (params.moe_cache.mode_explicit || params.moe_cache.fit_selected) {
        switch (params.moe_cache.mode) {
            case COMMON_MOE_CACHE_MODE_OFF:
                cparams.moe_cache_mode = LLAMA_MOE_CACHE_MODE_OFF;
                break;
            case COMMON_MOE_CACHE_MODE_AUTO:
                cparams.moe_cache_mode = params.moe_cache.fit_selected
                    ? LLAMA_MOE_CACHE_MODE_ON
                    : LLAMA_MOE_CACHE_MODE_AUTO;
                break;
            case COMMON_MOE_CACHE_MODE_ON:
            case COMMON_MOE_CACHE_MODE_SOFT:
                cparams.moe_cache_mode = LLAMA_MOE_CACHE_MODE_ON;
                break;
        }
    }
    cparams.moe_cache_budget_mib = params.moe_cache.budget_mib;
    cparams.moe_skip_tail = params.moe_cache.skip_tail;
    cparams.moe_skip_mass = params.moe_cache.skip_budget > 0.0f;
    if (params.moe_cache.skip_rank_floor >= 0) {
        common_set_env("GGML_MOE_SKIP_RANK_FLOOR", std::to_string(params.moe_cache.skip_rank_floor));
    }
    if (params.moe_cache.skip_budget > 0.0f) {
        // the engine reads the drop policy from the environment at graph build time
        const std::string policy = common_get_env("GGML_MOE_SKIP_POLICY");
        if (!policy.empty() && policy != "cumulative") {
            throw std::invalid_argument("--moe-skip-budget conflicts with GGML_MOE_SKIP_POLICY=" + policy);
        }
        char budget[32];
        snprintf(budget, sizeof(budget), "%.6g", params.moe_cache.skip_budget);
        common_set_env("GGML_MOE_SKIP_POLICY", "cumulative");
        common_set_env("GGML_MOE_SKIP_THRESHOLD", budget);
    }
    cparams.moe_prefetch = params.moe_prefetch;

    cparams.moe_cache_size      = common_moe_cache_effective_size(params);
    const bool has_mtp = std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end() ||
                         std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE) != params.speculative.types.end();
    // fork (DFIT): a value common wrote itself is reset on every load (a fit's measurement from an earlier load in the
    // same process must not carry over); a user's value is kept. Unset and "0" are the same to the context.
    if (params.moe_cache_size == 0 && !params.speculative.has_dft() && !has_mtp && getenv("LLAMA_MOE_CACHE_AUTO_RESERVE_MIB") &&
            common_moe_cache_auto_reserve_is_default()) {
        common_moe_cache_auto_reserve_set("0");
        common_moe_cache_auto_reserve_dev_set("");
    }
    if (params.moe_cache_size == 0 && !params.speculative.has_dft() && has_mtp && common_moe_cache_auto_reserve_is_default()) {
        // Built-in GPU MTP weights reside on the model before context creation; reserve at least 256 MiB for
        // post-target MTP KV/idx/scratch, or the compact MoE drafter hot-expert cache reserve, or fit's measurement.
        if (params.moe_cache.auto_reserve_mib == 0) {
            common_moe_cache_auto_reserve_dev_set("");
        }
        const size_t floor_mib = params.speculative.draft.compact_moe
                ? (size_t) params.speculative.draft.compact_moe_reserve_mib
                : 256u;
        const size_t mib = std::max<size_t>(floor_mib, params.moe_cache.auto_reserve_mib);
        common_moe_cache_auto_reserve_set(std::to_string(mib));
    }
    if (params.moe_cache_size == 0 && params.speculative.has_dft() && common_moe_cache_auto_reserve_is_default()) {
        // (process-wide on purpose: the router/reload paths rebuild the same target + drafter pair)
        // fork (INKSMALL2): the drafter loads after the target context, so its weights + KV + compute (measured
        // 1,307-1,327 MiB for the Inkling DSpark Q8_0 fold drafter at ctx 16K-40K) stay out of the auto-sized cache
        // (fork DFIT: a fit replaces this with its measurement of the drafter at the fitted ctx, common_fit_apply)
        if (params.moe_cache.auto_reserve_mib == 0) {
            common_moe_cache_auto_reserve_dev_set("");
        }
        const size_t floor_mib = params.speculative.draft.compact_moe
                ? (size_t) params.speculative.draft.compact_moe_reserve_mib
                : 1400u;
        const size_t mib = std::max<size_t>(floor_mib, params.moe_cache.auto_reserve_mib);
        common_moe_cache_auto_reserve_set(std::to_string(mib));
    }
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;
    cparams.moe_draft_keep = params.moe_draft_keep;
    cparams.moe_keep_map   = params.moe_keep_map.empty() ? nullptr : params.moe_keep_map.c_str();

    return cparams;
}

size_t common_moe_cache_effective_size(const common_params & params) {
    return params.moe_cache.user_off ? SIZE_MAX : params.moe_cache_size;
}

bool common_params_should_fit_device_memory(const common_params & params) {
    return params.fit_params && params.kv_stream_arena_mib == 0;
}

//
// Threadpool utils
//

struct ggml_threadpool_params ggml_threadpool_params_from_cpu_params(const common_cpu_params & params) {
    struct ggml_threadpool_params tpp;

    ggml_threadpool_params_init(&tpp, params.n_threads); // setup the defaults

    if (params.mask_valid) {
        std::memcpy(&tpp.cpumask, &params.cpumask, GGML_MAX_N_THREADS);
    }

    tpp.prio       = params.priority;
    tpp.poll       = params.poll;
    tpp.strict_cpu = params.strict_cpu;

    return tpp;
}

void common_speculative_mtp_cparams(const common_params & params, llama_context_params & cparams) {
    const auto & dp = params.speculative.draft;

    if (dp.attn_window > 0) {
        cparams.draft_attn_window = dp.attn_window;
        cparams.draft_attn_sink   = dp.attn_sink >= 0 ? dp.attn_sink : 128;
        cparams.draft_attn_window_max = dp.attn_window_max; // fork (WIN0LOAN): 0 = fixed, < 0 = whole context
    }
}

void common_speculative_mtp_file_cparams(const common_params & params, llama_context_params & cparams) {
    const auto & dp = params.speculative.draft;

    if (dp.file_mtp_window > 0) {
        cparams.draft_attn_window = dp.file_mtp_window;
        cparams.draft_attn_sink   = dp.attn_sink >= 0 ? dp.attn_sink : 128;
    }
}

void common_speculative_dspark_cparams(const common_params & params, llama_context_params & cparams) {
    const auto & dp = params.speculative.draft;

    if (dp.dspark_window > 0) {
        cparams.draft_attn_window = dp.dspark_window;
        cparams.draft_attn_sink   = dp.dspark_window_sink >= 0 ? dp.dspark_window_sink : 128;
    }
}

common_threadpools::~common_threadpools() {
    if (!free_fn) {
        return;
    }
    free_fn(threadpool);
    free_fn(threadpool_batch);
}

void common_threadpools::init(llama_context * ctx, const common_params & params) {
    GGML_ASSERT(!threadpool);
    GGML_ASSERT(!threadpool_batch);

    COM_INF("llama threadpool init, n_threads = %d\n", (int) params.cpuparams.n_threads);

    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        COM_WRN("%s", "no CPU backend found\n");
        return;
    }
    auto * reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto * ggml_threadpool_new_fn = (decltype(ggml_threadpool_new) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
    free_fn = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");

    struct ggml_threadpool_params tpp_batch =
            ggml_threadpool_params_from_cpu_params(params.cpuparams_batch);
    struct ggml_threadpool_params tpp =
            ggml_threadpool_params_from_cpu_params(params.cpuparams);

    // each pool needs to match the respective n_threads exactly
    // see: https://github.com/ggml-org/llama.cpp/pull/27138#issuecomment-5332307332
    if (!ggml_threadpool_params_match(&tpp, &tpp_batch)) {
        threadpool_batch = ggml_threadpool_new_fn(&tpp_batch);
        if (!threadpool_batch) {
            COM_WRN("batch threadpool create failed : n_threads %d\n", tpp_batch.n_threads);
            return;
        }

        // start the non-batch threadpool in the paused state
        tpp.paused = true;
    }

    threadpool = ggml_threadpool_new_fn(&tpp);
    if (!threadpool) {
        COM_WRN("threadpool create failed : n_threads %d\n", tpp.n_threads);
        free_fn(threadpool_batch);
        threadpool_batch = nullptr;
        return;
    }

    llama_attach_threadpool(ctx, threadpool, threadpool_batch);
}

void common_batch_clear(struct llama_batch & batch) {
    batch.n_tokens = 0;
}

void common_batch_add(
                 struct llama_batch & batch,
                        llama_token   id,
                          llama_pos   pos,
    const std::vector<llama_seq_id> & seq_ids,
                               bool   logits) {
    GGML_ASSERT(batch.seq_id[batch.n_tokens] && "llama_batch size exceeded");

    batch.token   [batch.n_tokens] = id;
    batch.pos     [batch.n_tokens] = pos;
    batch.n_seq_id[batch.n_tokens] = seq_ids.size();
    for (size_t i = 0; i < seq_ids.size(); ++i) {
        batch.seq_id[batch.n_tokens][i] = seq_ids[i];
    }
    batch.logits  [batch.n_tokens] = logits;

    batch.n_tokens++;
}

//
// Vocab utils
//

std::vector<llama_token> common_tokenize(
  const struct llama_context * ctx,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_tokenize(vocab, text, add_special, parse_special);
}

std::vector<llama_token> common_tokenize(
    const struct llama_vocab * vocab,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    // upper limit for the number of tokens
    int n_tokens = text.length() + 2 * add_special;
    std::vector<llama_token> result(n_tokens);
    n_tokens = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
    if (n_tokens == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Tokenization failed: input text too large, tokenization result exceeds int32_t limit");
    }
    if (n_tokens < 0) {
        result.resize(-n_tokens);
        int check = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
        GGML_ASSERT(check == -n_tokens);
    } else {
        result.resize(n_tokens);
    }
    return result;
}

std::string common_token_to_piece(const struct llama_context * ctx, llama_token token, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_token_to_piece(vocab, token, special);
}

std::string common_token_to_piece(const struct llama_vocab * vocab, llama_token token, bool special) {
    std::string piece;
    piece.resize(piece.capacity());  // using string internal cache, 15 bytes + '\n'
    const int n_chars = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
    if (n_chars < 0) {
        piece.resize(-n_chars);
        int check = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
        GGML_ASSERT(check == -n_chars);
    }
    else {
        piece.resize(n_chars);
    }

    return piece;
}

std::string common_detokenize(const struct llama_context * ctx, const std::vector<llama_token> & tokens, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_detokenize(vocab, tokens, special);
}

std::string common_detokenize(const struct llama_vocab * vocab, const std::vector<llama_token> & tokens, bool special) {
    std::string text;
    text.resize(std::max(text.capacity(), tokens.size()));
    int32_t n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
    if (n_chars == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Detokenization failed: output text too large, detokenization result exceeds int32_t limit");
    }
    if (n_chars < 0) {
        text.resize(-n_chars);
        n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
        GGML_ASSERT(n_chars <= (int32_t)text.size());  // whitespace trimming is performed after per-token detokenization
    }

    text.resize(n_chars);

    // NOTE: the original tokenizer decodes bytes after collecting the pieces.
    return text;
}

//
// Embedding utils
//

void common_embd_normalize(const float * inp, float * out, int n, int embd_norm) {
    double sum = 0.0;

    switch (embd_norm) {
        case -1: // no normalisation
            sum = 1.0;
            break;
        case 0: // max absolute
            for (int i = 0; i < n; i++) {
                if (sum < std::abs(inp[i])) {
                    sum = std::abs(inp[i]);
                }
            }
            sum /= 32760.0; // make an int16 range
            break;
        case 2: // euclidean
            for (int i = 0; i < n; i++) {
                sum += inp[i] * inp[i];
            }
            sum = std::sqrt(sum);
            break;
        default: // p-norm (euclidean is p-norm p=2)
            for (int i = 0; i < n; i++) {
                sum += std::pow(std::abs(inp[i]), embd_norm);
            }
            sum = std::pow(sum, 1.0 / embd_norm);
            break;
    }

    const float norm = sum > 0.0 ? 1.0 / sum : 0.0f;

    for (int i = 0; i < n; i++) {
        out[i] = inp[i] * norm;
    }
}

float common_embd_similarity_cos(const float * embd1, const float * embd2, int n){
    double sum  = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;

    for (int i = 0; i < n; i++) {
        sum  += embd1[i] * embd2[i];
        sum1 += embd1[i] * embd1[i];
        sum2 += embd2[i] * embd2[i];
    }

    // Handle the case where one or both vectors are zero vectors
    if (sum1 == 0.0 || sum2 == 0.0) {
        if (sum1 == 0.0 && sum2 == 0.0) {
            return 1.0f; // two zero vectors are similar
        }
        return 0.0f;
    }

    return sum / (sqrt(sum1) * sqrt(sum2));
}

//
// Control vector utils
//

static common_control_vector_data common_control_vector_load_one(
        const common_control_vector_load_info & load_info,
        int32_t n_layer,
        enum llama_cvec_mode mode) {
    common_control_vector_data result = { -1, 1, 1.0f, {} };

    ggml_context * ctx = nullptr;
    struct gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ false,
        /* .ctx      = */ &ctx,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(load_info.fname.c_str(), meta_gguf_params);
    if (!ctx_gguf) {
        COM_ERR("failed to load control vector file from %s\n", load_info.fname.c_str());
        return result;
    }

    int32_t n_tensors = gguf_get_n_tensors(ctx_gguf);
    if (n_tensors == 0) {
        COM_WRN("no direction tensors found in %s\n", load_info.fname.c_str());
    }

    const bool is_project = (mode != LLAMA_CVEC_MODE_ADD);
    int32_t max_layer = 0;
    int32_t max_dir   = 1;
    struct parsed_dir {
        int32_t layer_idx;
        const ggml_tensor * tensor;
    };
    std::vector<parsed_dir> parsed;
    parsed.reserve(n_tensors);

    for (int i = 0; i < n_tensors; i++) {
        std::string name = gguf_get_tensor_name(ctx_gguf, i);

        int layer_idx = -1;

        // split on '.'
        size_t dotpos = name.find('.');
        if (dotpos != std::string::npos && name.substr(0, dotpos) == "direction") {
            try {
                layer_idx = std::stoi(name.substr(dotpos + 1));
            } catch (...) {
                layer_idx = -1;
            }
        }
        if (layer_idx < 0) {
            COM_ERR("invalid/unparsable direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (layer_idx == 0) {
            COM_ERR("invalid (zero) direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (layer_idx > n_layer) {
            COM_ERR("direction tensor layer index %d exceeds the model layer count %d in %s\n", layer_idx, n_layer, load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        struct ggml_tensor * tensor = ggml_get_tensor(ctx, name.c_str());
        if (tensor->type != GGML_TYPE_F32) {
            COM_ERR("invalid (non-F32) direction tensor type in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }
        const int n_dims = ggml_n_dims(tensor);
        if (is_project) {
            if (n_dims != 1 && n_dims != 2) {
                COM_ERR("invalid (non-1D/2D) direction tensor shape in %s\n", load_info.fname.c_str());
                result.n_embd = -1;
                break;
            }
        } else if (n_dims != 1) {
            COM_ERR("invalid (non-1D) direction tensor shape in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        const int32_t t_embd = (int32_t) tensor->ne[0];
        const int32_t t_dir  = is_project ? (int32_t) tensor->ne[1] : 1;
        if (result.n_embd == -1) {
            result.n_embd = t_embd;
        } else if (t_embd != result.n_embd) {
            COM_ERR("direction tensor in %s does not match previous dimensions\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        max_layer = std::max(max_layer, layer_idx);
        max_dir   = std::max(max_dir, t_dir);
        parsed.push_back({ layer_idx, tensor });
    }

    if (result.n_embd != -1 && max_layer > 0) {
        result.n_dir = is_project ? max_dir : 1;
        result.scale = is_project ? load_info.strength : 1.0f;
        const size_t layer_stride = (size_t) result.n_embd * (size_t) result.n_dir;
        result.data.assign((size_t) max_layer * layer_stride, 0.0f);

        for (const auto & item : parsed) {
            const float * src = (const float *) item.tensor->data;
            float * dst = result.data.data() + (size_t) (item.layer_idx - 1) * layer_stride;
            if (is_project) {
                const size_t n_copy = (size_t) result.n_embd * (size_t) item.tensor->ne[1];
                std::memcpy(dst, src, n_copy * sizeof(float));
            } else {
                for (int j = 0; j < result.n_embd; j++) {
                    dst[j] += src[j] * load_info.strength; // allows multiple directions for same layer in same file
                }
            }
        }
    }

    if (result.n_embd == -1) {
        COM_WRN("skipping %s due to invalid direction tensors\n", load_info.fname.c_str());
        result.data.clear();
    }

    gguf_free(ctx_gguf);
    ggml_free(ctx);

    return result;
}

common_control_vector_data common_control_vector_load(
        const std::vector<common_control_vector_load_info> & load_infos,
        int32_t n_layer,
        enum llama_cvec_mode mode) {
    common_control_vector_data result = { -1, 1, 1.0f, {} };
    const bool is_project = (mode != LLAMA_CVEC_MODE_ADD);

    for (const auto & info : load_infos) {
        auto cur = common_control_vector_load_one(info, n_layer, mode);

        if (cur.n_embd == -1) {
            result.n_embd = -1;
            break;
        }
        if (result.n_embd != -1 && result.n_embd != cur.n_embd) {
            COM_ERR("control vectors in %s does not match previous dimensions\n", info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result = std::move(cur);
        } else if (!is_project) {
            result.data.resize(std::max(result.data.size(), cur.data.size()), 0.0f);  // extend if necessary
            for (size_t i = 0; i < cur.data.size(); i++) {
                result.data[i] += cur.data[i];
            }
        } else {
            if (cur.scale != result.scale) {
                COM_WRN("control vector projection mode uses a uniform scale (%.3f); ignoring differing scale %.3f for %s\n",
                        result.scale, cur.scale, info.fname.c_str());
            }
            const size_t res_stride = (size_t) result.n_embd * (size_t) result.n_dir;
            const size_t cur_stride = (size_t) cur.n_embd * (size_t) cur.n_dir;
            const size_t res_layers = res_stride ? result.data.size() / res_stride : 0;
            const size_t cur_layers = cur_stride ? cur.data.size() / cur_stride : 0;
            const size_t out_layers = std::max(res_layers, cur_layers);
            const int32_t out_dir   = result.n_dir + cur.n_dir;
            const size_t out_stride = (size_t) result.n_embd * (size_t) out_dir;

            std::vector<float> merged(out_layers * out_stride, 0.0f);
            for (size_t l = 0; l < out_layers; ++l) {
                float * dst = merged.data() + l * out_stride;
                if (l < res_layers) {
                    std::memcpy(dst, result.data.data() + l * res_stride, res_stride * sizeof(float));
                }
                if (l < cur_layers) {
                    std::memcpy(dst + res_stride, cur.data.data() + l * cur_stride, cur_stride * sizeof(float));
                }
            }
            result.n_dir = out_dir;
            result.data  = std::move(merged);
        }
    }

    if (result.n_embd == -1) {
        COM_ERR("%s", "no valid control vector files passed\n");
        result.data.clear();
    }

    return result;
}

ggml_opt_dataset_t common_opt_dataset_init(struct llama_context * ctx, const std::vector<llama_token> & tokens, int64_t stride) {
    const int64_t ne_datapoint = llama_n_ctx(ctx);
    const int64_t ndata        = (tokens.size() - ne_datapoint - 1) / stride;
    ggml_opt_dataset_t result = ggml_opt_dataset_init(
        GGML_TYPE_I32, GGML_TYPE_I32, ne_datapoint, ne_datapoint, ndata, /*ndata_shard =*/ 1);

    llama_token * data   = (llama_token *) ggml_opt_dataset_data(result)->data;
    llama_token * labels = (llama_token *) ggml_opt_dataset_labels(result)->data;

    for (int64_t idata = 0; idata < ndata; ++idata) {
        memcpy(data   + idata*ne_datapoint, tokens.data() + idata*stride + 0, ne_datapoint*sizeof(llama_token));
        memcpy(labels + idata*ne_datapoint, tokens.data() + idata*stride + 1, ne_datapoint*sizeof(llama_token));
    }

    return result;
}

ggml_opt_optimizer_params common_opt_lr_pars(void * userdata) {
    ggml_opt_optimizer_params result = ggml_opt_get_default_optimizer_params(nullptr);
    const lr_opt &            d      = *(lr_opt *) userdata;
    result.adamw.alpha = result.sgd.alpha = d.get_lr(d.epoch);
    result.sgd.wd = result.adamw.wd = d.wd;
    return result;
}

// TODO make all command line args case-insensitive
static inline bool eq_case_insensitive(char const* a, char const* b) {
    return !
#if defined(_MSC_VER)
        _stricmp
#else
        strcasecmp
#endif // defined(_MSC_VER)
        (a, b);
}

enum ggml_opt_optimizer_type common_opt_get_optimizer(const char * n) {
    if (eq_case_insensitive("adamw", n)) {
        return GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    }
    if (eq_case_insensitive("sgd", n)) {
        return GGML_OPT_OPTIMIZER_TYPE_SGD;
    }
    return GGML_OPT_OPTIMIZER_TYPE_COUNT;
}

// TODO simplify to use just log and exp
static float const k_log_2 = std::log(2.f);

void lr_opt::init() {
    if (lr_min > 0 && lr_min < lr0) {
        float nhalf = std::log(lr0 / lr_min) / k_log_2;
        float e     = epochs;
        if (decay_epochs > 0 && decay_epochs < e) {
            e = decay_epochs;
        } else {
            decay_epochs = e;
        }
        scale_epoch = nhalf / e;
    }
}

float lr_opt::get_lr(float epoch) const {
    float r = lr_min <= 0 ? lr0 :
        epoch >= decay_epochs ? lr_min :
        lr0 * std::pow(0.5f, epoch * scale_epoch);
    LOG_INF("epoch %.2g lr=%.2g\n", epoch, r);
    return r;
}

bool common_replay_last_token(struct llama_context * ctx, llama_token last_token, int32_t pos) {
    common_batch batch(ctx);
    batch.add(last_token, pos, 0, true);

    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("%s: failed to replay last token\n", __func__);
        return false;
    }
    return true;
}

common_batch::common_batch(llama_context * ctx) : batch(llama_batch_ext_init(ctx)) {
    const auto rope_type = llama_model_rope_type(llama_get_model(ctx));
    n_pos = rope_type == LLAMA_ROPE_TYPE_MROPE || rope_type == LLAMA_ROPE_TYPE_IMROPE ? GGML_MROPE_SECTIONS : 1;
}

void common_batch::clear() {
    tokens.clear();
}

int32_t common_batch::add(llama_token id, llama_pos pos, llama_seq_id seq_id, bool output) {
    tokens.push_back({ id, { pos, 0, 0, 0 }, seq_id, output, { nullptr, 0, 0 }, { nullptr, 0, 0 }, {} });
    return size() - 1;
}

int32_t common_batch::add(llama_token id, llama_pos pos, const std::vector<llama_seq_id> & seq_ids, bool output) {
    GGML_ASSERT(!seq_ids.empty());

    const int32_t idx = add(id, pos, seq_ids[0], output);
    for (size_t s = 1; s < seq_ids.size(); ++s) {
        add_seq(idx, seq_ids[s]);
    }
    return idx;
}

bool common_batch::add_seq(int32_t idx, llama_seq_id seq_id) {
    if (idx < 0 || idx >= size()) {
        return false;
    }
    tokens[idx].seq_ids_extra.push_back(seq_id);
    return true;
}

bool common_batch::set_output(int32_t idx, bool value) {
    if (idx < 0 || idx >= size()) {
        return false;
    }
    tokens[idx].output = value;
    return true;
}

bool common_batch::set_embd(int32_t idx, llama_embd embd) {
    if (idx < 0 || idx >= size() || tokens[idx].embd.data != nullptr) {
        return false;
    }
    tokens[idx].embd = embd;
    return true;
}

bool common_batch::set_embd_state(int32_t idx, llama_embd state) {
    if (idx < 0 || idx >= size() || tokens[idx].state.data != nullptr) {
        return false;
    }
    tokens[idx].state = state;
    return true;
}

bool common_batch::set_embd_state_row(int32_t idx, int32_t row) {
    if (idx < 0 || idx >= size() || row < 0 || tokens[idx].state.data != nullptr || tokens[idx].state_row >= 0) {
        return false;
    }
    tokens[idx].state_row = row;
    return true;
}

int32_t common_batch::add_embd(llama_embd embd, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    token t = { LLAMA_TOKEN_NULL, { 0, 0, 0, 0 }, seq_id, output, embd, { nullptr, 0, 0 }, {} };
    for (int32_t j = 0; j < n_pos; ++j) {
        t.pos[j] = pos[j];
    }
    tokens.push_back(t);
    return size() - 1;
}

int32_t common_batch::add_embd_row(int32_t row, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    token t = { LLAMA_TOKEN_NULL, { 0, 0, 0, 0 }, seq_id, output, { nullptr, 0, 0 }, { nullptr, 0, 0 }, {} };
    t.embd_row = row;
    for (int32_t j = 0; j < n_pos; ++j) {
        t.pos[j] = pos[j];
    }
    tokens.push_back(t);
    return size() - 1;
}

llama_batch_ext * common_batch::get_sub_batch(int32_t off, int32_t n) {
    GGML_ASSERT(batch && "common_batch was not initialized with a context");
    GGML_ASSERT(off >= 0 && n >= 0 && off + n <= size());

    llama_batch_ext * res = batch.get();
    llama_batch_ext_clear(res);

    for (int32_t i = off; i < off + n; ++i) {
        const token & t = tokens[i];

        int32_t idx;
        if (t.id != LLAMA_TOKEN_NULL) {
            idx = llama_batch_ext_add_token(res, t.seq_id, t.id);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add token %d at index %d (error %d, n = %d)\n", __func__, t.id, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
            if (t.embd.data && !llama_batch_ext_set_embd_token(res, idx, t.embd)) {
                GGML_ABORT("%s: failed to set the embedding of token %d at index %d\n", __func__, t.id, i);
            }
        } else if (t.embd_row >= 0) {
            idx = llama_batch_ext_add_embd_row(res, t.seq_id, t.embd_row);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add embd row %d at index %d (error %d, n = %d)\n", __func__, t.embd_row, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
        } else {
            idx = llama_batch_ext_add_embd(res, t.seq_id, t.embd);
            if (idx < 0) {
                GGML_ABORT("%s: failed to add embedding at index %d (error %d, n = %d)\n", __func__, i, idx, n);
            }
            llama_batch_ext_set_pos(res, idx, t.pos.data());
        }
        GGML_ASSERT(idx == i - off);

        for (const llama_seq_id seq_id : t.seq_ids_extra) {
            if (!llama_batch_ext_add_seq(res, idx, seq_id)) {
                GGML_ABORT("%s: failed to add seq %d to the entry at index %d\n", __func__, seq_id, i);
            }
        }
        if (t.output) {
            llama_batch_ext_set_output_logits(res, idx, true);
        }
        if (t.state.data) {
            llama_batch_ext_set_embd_state(res, idx, t.state); // contexts without a state input ignore it
        }
        if (t.state_row >= 0 && !llama_batch_ext_set_embd_state_row(res, idx, t.state_row)) {
            GGML_ABORT("%s: failed to set the state row of the entry at index %d\n", __func__, i);
        }
        if (t.decision_order != 0) {
            llama_batch_ext_set_decision_order(res, idx, (llama_decision_order) t.decision_order);
        }
    }

    return res;
}

common_batch common_batch_get_one(llama_context * ctx, const llama_token * tokens, int32_t n_tokens) {
    common_batch batch(ctx);

    auto mem = llama_get_memory(ctx);
    llama_pos pos = llama_memory_seq_pos_max(mem, 0) + 1; // -1 + 1 == 0 when the memory is empty

    for (int32_t i = 0; i < n_tokens; ++i) {
        const bool output = i == n_tokens - 1;
        batch.add(tokens[i], pos, 0, output);
        pos++;
    }

    return batch;
}

common_batch common_batch_get_one(llama_context * ctx, const llama_tokens & tokens) {
    return common_batch_get_one(ctx, tokens.data(), (int32_t) tokens.size());
}

bool common_prompt_batch_decode(
              struct llama_context * ctx,
                const llama_tokens & all_tokens,
                               int   n_new,
                               int & n_past,
                               int   n_batch,
                  std::string_view   state_path,
                              bool   save_state) {
    if (n_new == 0) {
        return true;
    }
    const int offset = all_tokens.size() - n_new;

    if (save_state && n_new > 1) {
        const int n_tokens_before_last = n_new - 1;

        GGML_ASSERT(n_new <= n_batch);

        // Decode all but the last token so we can save the memory state before decoding the last token.
        // This is done so we can restore the session state later and replay the last token.
        // Memory implementations in recurrent/hybrid models don't support removing tokens from their
        // memory, so we can't just remove the last token from the memory and replay the last token which
        // is the reason for this logic.
        llama_tokens prefix_tokens(all_tokens.begin() + offset, all_tokens.begin() + offset + n_tokens_before_last);
        common_batch batch_prefix = common_batch_get_one(ctx, prefix_tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_prefix.get())) {
            COM_ERR("%s", "failed to eval\n");
            return false;
        }
        n_past += n_tokens_before_last;

        llama_state_save_file(ctx, state_path.data(), all_tokens.data(), all_tokens.size());
        COM_INF("saved session before last token to %s, n_new = %zu\n", state_path.data(), all_tokens.size());

        common_batch batch_last(ctx);
        batch_last.add(all_tokens.back(), n_past, 0, true);

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_last.get())) {
            COM_ERR("%s", "failed to eval last token\n");
            return false;
        }
        n_past++;
    } else {
        llama_tokens new_tokens(all_tokens.begin() + offset, all_tokens.begin() + offset + n_new);
        common_batch batch = common_batch_get_one(ctx, new_tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            COM_ERR("%s", "failed to eval\n");
            return false;
        }
        n_past += n_new;
    }

    return true;
}

size_t common_prompt_checkpoint::size() const {
    size_t n = data_tgt.size() + data_dft.size() + data_spec.size();
    for (const auto & r : sj_rows) {
        n += r->data.size() / (size_t) std::max<long>(1, r.use_count());
    }
    return n;
}

static size_t common_ckpt_join(const common_prompt_checkpoint & c, uint8_t * dst, size_t size) {
    std::vector<llama_sj_kvarn_rows> rows;
    for (const auto & r : c.sj_rows) {
        rows.push_back({ r->from, r->to, r->data.data() });
    }
    return llama_sj_kvarn_ckpt_join(c.data_tgt.data(), c.data_tgt.size(), c.sj_lo, c.sj_hi, rows.data(), rows.size(), dst, size);
}

size_t common_prompt_checkpoint::tgt_joined_size() const {
    return sj_lo < 0 ? data_tgt.size() : common_ckpt_join(*this, nullptr, 0);
}

common_checkpoint_blob common_prompt_checkpoint::tgt_joined() const {
    if (sj_lo < 0) {
        return data_tgt;
    }
    std::vector<uint8_t> full;
    common_buf_resize(full, tgt_joined_size());
    if (common_ckpt_join(*this, full.data(), full.size()) != full.size()) {
        full.clear();
    }
    common_checkpoint_blob res;
    res = std::move(full);
    return res;
}

bool common_prompt_checkpoint::empty() const {
    return data_tgt.empty();
}

void common_prompt_checkpoint::clear() {
    n_tokens = 0;

    pos_min = 0;
    pos_max = 0;

    branch = false;
    pinned = false;
    turn_pin = false;

    data_tgt.clear();
    data_dft.clear();
    data_spec.clear();

    sj_lo = sj_hi = sj_next = -1;
    sj_rows.clear();
}

void common_buf_resize(std::vector<uint8_t> & buf, size_t n, size_t cap) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    static const bool huge = [] {
        const char * e = getenv("LLAMA_HOST_HUGEPAGES");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    cap = std::max(cap, n);
    if (huge && n > buf.capacity() && n >= (size_t(32) << 20)) {
        std::vector<uint8_t> grown;
        grown.reserve(cap);
        const uintptr_t align = uintptr_t(2) << 20;
        const uintptr_t beg = ((uintptr_t) grown.data() + align - 1) & ~(align - 1);
        const uintptr_t end = ((uintptr_t) grown.data() + cap) & ~(align - 1);
        if (end > beg) {
            // advisory: a refusal (THP off, old kernel) leaves 4 KiB pages
            madvise((void *) beg, end - beg, MADV_HUGEPAGE);
        }
        grown.assign(buf.begin(), buf.end()); // within the reserved capacity: no reallocation
        grown.resize(n);
        buf.swap(grown);
        return;
    }
#endif
    if (cap > buf.capacity()) {
        buf.reserve(cap);
    }
    buf.resize(n);
}

int common_ckpt_land() {
    static const int bits = [] {
        const char * e = getenv("LLAMA_CKPT_LAND");
        return e != nullptr && e[0] != '\0' ? atoi(e) : 0;
    }();
    return bits;
}

bool common_ckpt_spare_fits(const std::vector<uint8_t> & spare, size_t n) {
    const size_t have = common_ckpt_land() & 2 ? spare.capacity() : spare.size();
    return n > 0 && have >= n && have - n <= n/8;
}

void common_buf_free(std::vector<uint8_t> && buf) {
    std::vector<uint8_t> old = std::move(buf);
    if ((common_ckpt_land() & 2) == 0 || old.capacity() < (size_t(16) << 20)) {
        return; // freed here
    }
    try {
        std::thread([](std::vector<uint8_t>) {}, std::move(old)).detach();
    } catch (const std::exception &) {
        // no thread or no memory to be had: freed here
    }
}

// the state of a sequence into `blob`; its bytes may still be on their way when this returns
static void common_ckpt_save(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags, common_checkpoint_blob & blob, std::vector<uint8_t> * spare) {
    const size_t ckpt_size = llama_state_seq_get_size_ext(ctx, seq_id, flags);

    auto & bytes = blob.overwrite();
    if (spare != nullptr && bytes.capacity() < ckpt_size && common_ckpt_spare_fits(*spare, ckpt_size)) {
        bytes.swap(*spare);
        spare->clear();
        spare->shrink_to_fit();
    }

    const bool land = (common_ckpt_land() & 1) != 0 && (flags & LLAMA_STATE_SEQ_FLAGS_ASYNC) != 0;
    common_buf_resize(bytes, ckpt_size, common_ckpt_land() & 2 ? ckpt_size + ckpt_size/64 : 0);

    const size_t n = llama_state_seq_get_data_ext(ctx, bytes.data(), ckpt_size, seq_id, flags | (land ? LLAMA_STATE_SEQ_FLAGS_LAND : 0));
    if (n != ckpt_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", ckpt_size, n);
    }
    if (land) {
        blob.set_landing(llama_state_seq_landing(ctx));
    }
}

void common_prompt_checkpoint::update_pos(
        int64_t n_tokens,
        llama_pos pos_min,
        llama_pos pos_max) {
    this->n_tokens = n_tokens;
    this->pos_min  = pos_min;
    this->pos_max  = pos_max;
}

void common_prompt_checkpoint::update_tgt(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags,
        std::vector<uint8_t> * spare) {
    if (ctx == nullptr) {
        return;
    }

    common_ckpt_save(ctx, seq_id, flags, data_tgt, spare);
}

void common_prompt_checkpoint::update_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    if (ctx == nullptr) {
        return;
    }

    common_ckpt_save(ctx, seq_id, flags, data_dft, nullptr);
}

bool common_prompt_checkpoint::load_tgt(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (ctx == nullptr) {
        return true;
    }

    if (data_tgt.empty()) {
        return true;
    }

    const size_t n = llama_state_seq_set_data_ext(ctx, data_tgt.data(), data_tgt.size(), seq_id, flags);
    return n == data_tgt.size();
}

bool common_prompt_checkpoint::load_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (ctx == nullptr) {
        return true;
    }

    if (data_dft.empty()) {
        return true;
    }

    const size_t n = llama_state_seq_set_data_ext(ctx, data_dft.data(), data_dft.size(), seq_id, flags);
    return n == data_dft.size();
}

void common_prompt_checkpoint::clear_tgt() {
    data_tgt.clear();
}

void common_prompt_checkpoint::clear_dft() {
    data_dft.clear();
    data_spec.clear();
}

// fork (NANODEF): the Nano auto default loads the 46 GiB of host experts into anonymous memory so ONEGRAPH can page-lock them. If the context then ends
// without a ONEGRAPH cache (auto sizing came out below the minimum, a provider/reserve override, ...), that RAM would be held for nothing:
// free everything and load again with mmap, loudly. One retry, params restored first.
static common_init_result_ptr common_init_from_params_nano(common_params & params, bool model_only) {
    const common_params saved = params;
    common_init_result_ptr res = common_init_from_params_once(params, model_only, false);
    if (res && res->nano_anon_no_cache) {
        COM_WRN("%s", "[NANOOG] FALLBACK: the Nano model was loaded into anonymous memory but no ONEGRAPH expert cache came up in the context "
                      "(automatic sizing below the minimum, or an override): freeing it and loading again with mmap (set LLAMA_NANO_OG_AUTO=0 to skip the first load)\n");
        res.reset();
        params = saved;
        res = common_init_from_params_once(params, model_only, true);
    }
    return res;
}

// the fit's own dry run with the preset's values, on copies: true when it keeps the context with the margin
static bool common_small_moe_fits(const common_params & params) {
    // the several-users rows leave the fit as it is: nothing to try ahead of the load
    if (!params.fit_params || params.users_stream_ubatch > 0) {
        return true;
    }
    common_params p = params;
    common_fit_env_snapshot env;
    env.save();
    bool ok = false;
    try {
        auto mparams = common_model_params_to_llama(p);
        auto cparams = common_context_params_to_llama(p);
        const uint32_t asked = cparams.n_ctx;
        bool compact_safe = false;
        common_fit_apply(p, mparams, cparams, &compact_safe, nullptr, nullptr, nullptr, nullptr, nullptr);
        ok = cparams.n_ctx >= asked;
    } catch (const std::exception & e) {
        COM_WRN("%s: %s\n", __func__, e.what());
    }
    env.restore();
    common_fit_set_elastic_keep_mib(common_get_env("LLAMA_ELASTIC_KV_KEEP_MIB"));
    return ok;
}

common_init_result_ptr common_init_from_params(common_params & params, bool model_only) {
    if (!params.card_preset_today) {
        return common_init_from_params_nano(params, model_only);
    }
    // a preset nobody named (LLAMA_SMALL_CARD_MOE_PRESET, or --preset auto beside a config.ini) may not refuse a start
    common_init_result_ptr res;
    common_small_moe_load(params, common_small_moe_fits, [&](common_params & p) {
        res.reset();
        res = common_init_from_params_nano(p, model_only);
        return res && res->model() && (model_only || res->context());
    });
    return res;
}
