#include "amp_multigpu.h"
#include "amp_portability.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <deque>
#include <fstream>
#include <functional>
#include <numeric>
#include <thread>

#ifdef GGML_USE_CUDA
#include <cuda_runtime.h>
#endif

#if !defined(_WIN32)
#  include <cerrno>
#  include <sys/types.h>
#  include <sys/wait.h>
#  if defined(__linux__)
#    include <sys/prctl.h>
#  endif
extern char ** environ;
#endif

namespace fs = std::filesystem;

namespace amp {

const char * const CUDA_DEVICE_COUNT_FLAG = "--internal-cuda-device-count";

namespace {

constexpr const char * CVD = "CUDA_VISIBLE_DEVICES";

// exit code = base + count: clear of ordinary error codes and of 126..255 (exec failures and signals)
constexpr int COUNT_EXIT_BASE = 20;
constexpr int COUNT_EXIT_MAX  = 64;

std::string trim(const std::string & s) {
    const size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return std::string();
    return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

std::vector<std::string> split_commas(const std::string & s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        const size_t comma = s.find(',', start);
        out.push_back(trim(s.substr(start, comma == std::string::npos ? std::string::npos : comma - start)));
        if (comma == std::string::npos) return out;
        start = comma + 1;
    }
}

bool is_uuid_token(const std::string & t) {
    return (t.rfind("GPU-", 0) == 0 || t.rfind("MIG-", 0) == 0) && t.size() > 4;
}

// Decimal digits only; leading zeros are dropped so that "00" and "0" are the same GPU.
bool canonical_index(const std::string & t, std::string & out) {
    if (t.empty() || t.size() > 9 || t.find_first_not_of("0123456789") != std::string::npos) return false;
    out = std::to_string(std::atoi(t.c_str()));
    return true;
}

} // namespace

bool parse_gpu_spec(const std::string & spec, bool & is_auto, std::vector<std::string> & tokens, std::string & error) {
    is_auto = false;
    tokens.clear();
    error.clear();
    const std::string s = trim(spec);
    std::string lower = s;
    for (char & c : lower) {
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    }
    if (lower == "auto" || lower == "all") {
        is_auto = true;
        return true;
    }
    if (s.empty()) {
        error = "--gpus needs a GPU list such as 0,1,2,3, or auto";
        return false;
    }
    for (const std::string & t : split_commas(s)) {
        std::string idx;
        if (t.empty()) {
            error = "empty entry in --gpus '" + spec + "'";
        } else if (canonical_index(t, idx)) {
            tokens.push_back(idx);
        } else if (is_uuid_token(t)) {
            tokens.push_back(t);
        } else {
            error = "invalid GPU '" + t + "' in --gpus '" + spec + "' (expected non-negative GPU indices such as 0,1,2,3, or auto)";
        }
        if (!error.empty()) {
            tokens.clear();
            return false;
        }
    }
    return true;
}

GpuSelection resolve_gpu_selection(
        const std::string & spec,
        bool                auto_multi_gpu,
        const char        * parent_cuda_visible_devices,
        int                 detected_cuda_count) {
    GpuSelection sel;
    bool is_auto = false;
    std::vector<std::string> wanted;
    if (spec.empty() && auto_multi_gpu) {
        is_auto = true;
    } else if (!parse_gpu_spec(spec, is_auto, wanted, sel.error)) {
        return sel;
    }

    std::vector<std::string> picked, labels;
    if (parent_cuda_visible_devices) {
        const std::string parent = parent_cuda_visible_devices;
        std::vector<std::string> slots;
        for (const std::string & t : split_commas(parent)) {
            std::string idx;
            if (canonical_index(t, idx)) {
                slots.push_back(idx);
            } else if (is_uuid_token(t)) {
                slots.push_back(t);
            } else {   // CUDA stops reading the list at the first invalid entry
                if (!slots.empty()) {
                    sel.warnings.push_back("WARNING: CUDA_VISIBLE_DEVICES='" + parent + "': CUDA ignores everything from the invalid entry '" + t + "' on");
                }
                break;
            }
        }
        if (slots.empty()) {
            sel.error = "CUDA_VISIBLE_DEVICES='" + parent + "' exposes no GPU";
            return sel;
        }
        if (is_auto) {
            picked = labels = slots;
        }
        for (const std::string & w : wanted) {
            if (is_uuid_token(w)) {
                if (std::find(slots.begin(), slots.end(), w) == slots.end()) {
                    sel.error = "GPU '" + w + "' is not in CUDA_VISIBLE_DEVICES='" + parent + "'";
                    return sel;
                }
                picked.push_back(w);
                labels.push_back(w);
                continue;
            }
            const size_t i = (size_t) std::atoi(w.c_str());
            if (i >= slots.size()) {
                sel.error = "GPU index " + w + " is out of range: CUDA_VISIBLE_DEVICES='" + parent + "' exposes " + std::to_string(slots.size()) +
                            " GPU(s), and --gpus counts positions in that list from 0";
                return sel;
            }
            picked.push_back(slots[i]);
            labels.push_back(slots[i] == w ? w : slots[i] + " (index " + w + " of CUDA_VISIBLE_DEVICES)");
        }
    }
    if (detected_cuda_count == 0) {
        sel.error = "no CUDA GPUs are available";
        return sel;
    }
    if (!parent_cuda_visible_devices) {
        if (is_auto) {
            if (detected_cuda_count < 0) {
                sel.error = "could not detect the CUDA GPUs; list them explicitly, for example --gpus 0,1";
                return sel;
            }
            for (int i = 0; i < detected_cuda_count; ++i) picked.push_back(std::to_string(i));
        }
        for (const std::string & w : wanted) {
            if (is_uuid_token(w)) {
                sel.error = "GPU '" + w + "': --gpus takes a UUID only if CUDA_VISIBLE_DEVICES lists it; use GPU indices instead";
                return sel;
            }
            if (detected_cuda_count >= 0 && std::atoi(w.c_str()) >= detected_cuda_count) {
                sel.error = "GPU index " + w + " is out of range: " + std::to_string(detected_cuda_count) + " CUDA GPU(s) detected (valid: 0.." +
                            std::to_string(detected_cuda_count - 1) + ")";
                return sel;
            }
            picked.push_back(w);
        }
        labels = picked;
    }

    for (size_t i = 0; i < picked.size(); ++i) {
        if (std::find(sel.resolved_gpu_tokens.begin(), sel.resolved_gpu_tokens.end(), picked[i]) != sel.resolved_gpu_tokens.end()) {
            sel.warnings.push_back("WARNING: duplicate GPU '" + picked[i] + "' ignored; enforcing strictly 1 worker per physical GPU");
            continue;
        }
        sel.resolved_gpu_tokens.push_back(picked[i]);
        sel.display_labels.push_back(labels[i]);
    }
    sel.ok = true;
    return sel;
}

std::string join_gpu_tokens(const std::vector<std::string> & tokens) {
    std::string out;
    for (const std::string & t : tokens) {
        if (!out.empty()) out += ",";
        out += t;
    }
    return out;
}

int detect_cuda_device_count() {
#ifdef GGML_USE_CUDA
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0 ? n : 0;
#else
    return 0;
#endif
}

int cuda_device_count_exit_code() {
    return COUNT_EXIT_BASE + std::min(detect_cuda_device_count(), COUNT_EXIT_MAX);
}

int detect_cuda_device_count_isolated(const fs::path & exe, const std::string * cuda_visible_devices) {
#ifdef GGML_USE_CUDA
    const int rc = run_single_child(exe, { CUDA_DEVICE_COUNT_FLAG }, cuda_visible_devices);
    return (rc >= COUNT_EXIT_BASE && rc <= COUNT_EXIT_BASE + COUNT_EXIT_MAX) ? rc - COUNT_EXIT_BASE : -1;
#else
    (void) exe;
    (void) cuda_visible_devices;
    return 0;
#endif
}

bool set_cuda_visible_devices(const std::string & value) {
#if defined(_WIN32)
    return _putenv_s(CVD, value.c_str()) == 0;
#else
    return setenv(CVD, value.c_str(), 1) == 0;
#endif
}

std::vector<int> assign_shards_lpt(const std::vector<uint64_t> & costs, int n_workers) {
    std::vector<int> worker_of(costs.size(), 0);
    if (n_workers <= 1) return worker_of;
    std::vector<size_t> order(costs.size());
    std::iota(order.begin(), order.end(), (size_t) 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return costs[a] != costs[b] ? costs[a] > costs[b] : a < b;
    });
    std::vector<uint64_t> load((size_t) n_workers, 0u);
    for (const size_t i : order) {
        const size_t w = (size_t) (std::min_element(load.begin(), load.end()) - load.begin());
        worker_of[i] = (int) w;
        load[w] += costs[i];
    }
    return worker_of;
}

// ---------------------------------------------------------------------------------------------
// child argv
// ---------------------------------------------------------------------------------------------

namespace {

using arg_list = std::vector<std::string>;

arg_list strip_args(const arg_list & args, const arg_list & with_value, const arg_list & switches) {
    arg_list out;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string & a = args[i];
        if (std::find(switches.begin(), switches.end(), a) != switches.end()) continue;
        if (std::find(with_value.begin(), with_value.end(), a) != with_value.end()) {
            ++i;
            continue;
        }
        if (a.rfind("--gpus=", 0) == 0) continue;
        out.push_back(a);
    }
    return out;
}

arg_list build_child_argv(
        const arg_list & user_args, arg_list with_value, arg_list switches,
        const std::string & work_dir, const std::string & cal_path, const std::string & yaqa_path) {
    with_value.insert(with_value.end(), { "--gpus", "--work-dir" });
    switches.push_back("--auto-multi-gpu");
    if (!cal_path.empty())  with_value.push_back("--cal");
    if (!yaqa_path.empty()) with_value.push_back("--yaqa-file");
    arg_list out = strip_args(user_args, with_value, switches);
    if (!cal_path.empty())  out.insert(out.end(), { "--cal", cal_path });
    if (!yaqa_path.empty()) out.insert(out.end(), { "--yaqa-file", yaqa_path });
    out.insert(out.end(), { "--work-dir", work_dir });
    return out;
}

} // namespace

std::vector<std::string> build_worker_argv(
        const std::vector<std::string> & user_args,
        const std::string              & work_dir,
        const std::string              & cal_path,
        const std::string              & yaqa_path,
        int                              worker_m,
        int                              worker_r,
        int                              worker_threads) {
    arg_list out = build_child_argv(user_args, { "--m5-report", "--manifest-out", "--dump-plan" }, { "--kl-polish" }, work_dir, cal_path, yaqa_path);
    const bool user_threads = std::any_of(user_args.begin(), user_args.end(), [](const std::string & a) { return a == "-t" || a == "--threads"; });
    if (!user_threads && worker_threads > 0) out.insert(out.end(), { "--threads", std::to_string(worker_threads) });
    out.insert(out.end(), { "--shard-worker", std::to_string(worker_m), std::to_string(worker_r) });
    return out;
}

std::vector<std::string> build_assemble_argv(
        const std::vector<std::string> & user_args,
        const std::string              & work_dir,
        const std::string              & cal_path,
        const std::string              & yaqa_path) {
    // --no-resume already applied to the workers; here it would discard the shards they just wrote
    return build_child_argv(user_args, {}, { "--no-resume" }, work_dir, cal_path, yaqa_path);
}

std::vector<std::string> build_yaqa_prepass_argv(
        const std::vector<std::string> & user_args,
        const std::string              & work_dir,
        const std::string              & cal_path,
        const std::string              & yaqa_out_path) {
    arg_list out = build_child_argv(user_args, { "--m5-report", "--manifest-out", "--dump-plan", "-o", "--out" }, { "--kl-polish" }, work_dir, cal_path, "");
    out.insert(out.end(), { "--yaqa-only", yaqa_out_path });
    return out;
}

// ---------------------------------------------------------------------------------------------
// process runner
// ---------------------------------------------------------------------------------------------

std::wstring quote_windows_arg(const std::wstring & arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
    std::wstring out = L"\"";
    size_t backslashes = 0;
    for (const wchar_t c : arg) {
        if (c == L'\\') {
            ++backslashes;
            continue;
        }
        // backslashes are literal unless a quote follows them
        out.append(c == L'"' ? backslashes * 2 + 1 : backslashes, L'\\');
        backslashes = 0;
        out.push_back(c);
    }
    out.append(backslashes * 2, L'\\');
    out.push_back(L'"');
    return out;
}

namespace {

struct ChildSpec {
    fs::path            exe;
    arg_list            args;
    const std::string * cuda_visible_devices = nullptr; // nullptr: inherit
    fs::path            log;                            // empty: inherit stdout / stderr
};

#if defined(_WIN32)

std::atomic<bool> g_cancelled{false};

BOOL WINAPI on_console_ctrl(DWORD) {
    g_cancelled = true;
    return TRUE;
}

class CancelGuard {
public:
    CancelGuard() {
        g_cancelled = false;
        SetConsoleCtrlHandler(on_console_ctrl, TRUE);
    }
    ~CancelGuard() { SetConsoleCtrlHandler(on_console_ctrl, FALSE); }
    CancelGuard(const CancelGuard &) = delete;
    CancelGuard & operator=(const CancelGuard &) = delete;

    static bool cancelled() { return g_cancelled; }
    static int  exit_code() { return 130; }
};

std::string win_error(const char * what) {
    return std::string(what) + " failed with error " + std::to_string(GetLastError());
}

std::wstring widen(const std::string & s) {   // argv and paths of this process are in the ANSI code page
    if (s.empty()) return std::wstring();
    const int n = MultiByteToWideChar(CP_ACP, 0, s.data(), (int) s.size(), nullptr, 0);
    std::wstring out((size_t) std::max(n, 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_ACP, 0, s.data(), (int) s.size(), &out[0], n);
    return out;
}

// Double-NUL terminated copy of this environment with CUDA_VISIBLE_DEVICES replaced, sorted by name as CreateProcessW expects.
std::vector<wchar_t> environment_block(const std::string & cuda_visible_devices) {
    const auto name_of = [](const std::wstring & e) { return e.substr(0, e.find(L'=', 1)); };   // hidden "=C:" entries start with '='
    const auto less_name = [&](const std::wstring & a, const std::wstring & b) {
        const std::wstring na = name_of(a), nb = name_of(b);
        return CompareStringOrdinal(na.c_str(), (int) na.size(), nb.c_str(), (int) nb.size(), TRUE) == CSTR_LESS_THAN;
    };
    const std::wstring entry = widen(std::string(CVD) + "=" + cuda_visible_devices);
    std::vector<std::wstring> env;
    if (wchar_t * block = GetEnvironmentStringsW()) {
        for (const wchar_t * p = block; *p; p += std::wcslen(p) + 1) {
            const std::wstring e = p;
            if (less_name(e, entry) || less_name(entry, e)) env.push_back(e);
        }
        FreeEnvironmentStringsW(block);
    }
    env.push_back(entry);
    std::stable_sort(env.begin(), env.end(), less_name);
    std::vector<wchar_t> out;
    for (const std::wstring & e : env) {
        out.insert(out.end(), e.begin(), e.end());
        out.push_back(L'\0');
    }
    out.push_back(L'\0');
    return out;
}

// Children live in a job object that the system kills when its last handle closes, so they cannot outlive this process.
class ChildGroup {
public:
    ChildGroup() = default;
    ChildGroup(const ChildGroup &) = delete;
    ChildGroup & operator=(const ChildGroup &) = delete;
    ~ChildGroup() {
        force_stop();
        for (HANDLE h : procs_) {
            if (!h) continue;
            WaitForSingleObject(h, 5000);
            CloseHandle(h);
        }
        if (job_) CloseHandle(job_);
    }

    bool init(std::string & err) {
        job_ = CreateJobObjectW(nullptr, nullptr);
        if (!job_) {
            err = win_error("CreateJobObjectW");
            return false;
        }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &info, sizeof(info))) {
            err = win_error("SetInformationJobObject");
            return false;
        }
        return true;
    }

    bool spawn(const ChildSpec & spec, std::string & err) {
        const std::wstring exe = spec.exe.wstring();
        std::wstring cmd = quote_windows_arg(exe);
        for (const std::string & a : spec.args) cmd += L" " + quote_windows_arg(widen(a));
        std::vector<wchar_t> cmd_buf(cmd.begin(), cmd.end());
        cmd_buf.push_back(L'\0');
        std::vector<wchar_t> env;
        if (spec.cuda_visible_devices) env = environment_block(*spec.cuda_visible_devices);

        SECURITY_ATTRIBUTES inherit{};
        inherit.nLength        = sizeof(inherit);
        inherit.bInheritHandle = TRUE;
        HANDLE h_in  = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING, 0, nullptr);
        HANDLE h_log = INVALID_HANDLE_VALUE;
        STARTUPINFOW si{};
        si.cb        = sizeof(si);
        si.dwFlags   = STARTF_USESTDHANDLES;
        si.hStdInput = h_in;
        if (!spec.log.empty()) {
            h_log = CreateFileW(spec.log.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_DELETE, &inherit, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h_log == INVALID_HANDLE_VALUE) {
                err = "cannot create log '" + spec.log.string() + "': " + win_error("CreateFileW");
                if (h_in != INVALID_HANDLE_VALUE) CloseHandle(h_in);
                return false;
            }
            si.hStdOutput = si.hStdError = h_log;
        } else {
            si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
            si.hStdError  = GetStdHandle(STD_ERROR_HANDLE);
            SetHandleInformation(si.hStdOutput, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
            SetHandleInformation(si.hStdError,  HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
        }

        // Suspended until it is in the job. Its own process group keeps Ctrl-C away from it: this process handles the cancel.
        PROCESS_INFORMATION pi{};
        const DWORD flags = CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | CREATE_NEW_PROCESS_GROUP;
        const BOOL created = CreateProcessW(exe.c_str(), cmd_buf.data(), nullptr, nullptr, TRUE, flags, env.empty() ? nullptr : (LPVOID) env.data(), nullptr, &si, &pi);
        if (!created) err = "cannot start '" + spec.exe.string() + "': " + win_error("CreateProcessW");
        if (h_in  != INVALID_HANDLE_VALUE) CloseHandle(h_in);
        if (h_log != INVALID_HANDLE_VALUE) CloseHandle(h_log);
        if (!created) return false;

        const bool started = AssignProcessToJobObject(job_, pi.hProcess) && ResumeThread(pi.hThread) != (DWORD) -1;
        if (!started) {
            err = win_error("AssignProcessToJobObject / ResumeThread");
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 5000);
            CloseHandle(pi.hProcess);
        }
        CloseHandle(pi.hThread);
        if (started) procs_.push_back(pi.hProcess);
        return started;
    }

    bool poll(size_t i, int & code) {
        if (WaitForSingleObject(procs_[i], 0) != WAIT_OBJECT_0) return false;
        DWORD c = 1;
        if (!GetExitCodeProcess(procs_[i], &c)) c = 1;
        CloseHandle(procs_[i]);
        procs_[i] = nullptr;
        code = (int) c;
        return true;
    }

    void request_stop() { force_stop(); }

    void force_stop() {
        if (job_) TerminateJobObject(job_, 1);
    }

    void wait_tick() {
        std::vector<HANDLE> live;
        for (HANDLE h : procs_) {
            if (h && live.size() < MAXIMUM_WAIT_OBJECTS) live.push_back(h);
        }
        if (!live.empty()) WaitForMultipleObjects((DWORD) live.size(), live.data(), FALSE, 100);
    }

private:
    HANDLE              job_ = nullptr;
    std::vector<HANDLE> procs_;
};

#else

volatile std::sig_atomic_t g_cancel_signal = 0;

extern "C" void amp_multigpu_on_signal(int sig) {
    g_cancel_signal = sig;
}

class CancelGuard {
public:
    CancelGuard() {
        g_cancel_signal = 0;
        struct sigaction sa{};
        sigemptyset(&sa.sa_mask);
        for (size_t i = 0; i < N; ++i) {
            sigaction(SIGNALS[i], nullptr, &old_[i]);
            if (SIGNALS[i] != SIGCHLD && old_[i].sa_handler == SIG_IGN) continue;   // nohup and background shells
            sa.sa_handler = SIGNALS[i] == SIGCHLD ? SIG_DFL : amp_multigpu_on_signal;   // an ignored SIGCHLD would discard exit codes
            sigaction(SIGNALS[i], &sa, nullptr);
        }
    }
    ~CancelGuard() {
        for (size_t i = 0; i < N; ++i) sigaction(SIGNALS[i], &old_[i], nullptr);
    }
    CancelGuard(const CancelGuard &) = delete;
    CancelGuard & operator=(const CancelGuard &) = delete;

    static bool cancelled() { return g_cancel_signal != 0; }
    static int  exit_code() { return 128 + (int) g_cancel_signal; }

private:
    static constexpr size_t N = 4;
    static constexpr int SIGNALS[N] = { SIGINT, SIGTERM, SIGHUP, SIGCHLD };
    struct sigaction old_[N];
};

class ChildGroup {
public:
    ChildGroup() = default;
    ChildGroup(const ChildGroup &) = delete;
    ChildGroup & operator=(const ChildGroup &) = delete;
    ~ChildGroup() {
        force_stop();
        for (pid_t pid : pids_) {
            int st = 0;
            while (pid > 0 && ::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        }
    }

    bool init(std::string &) { return true; }

    bool spawn(const ChildSpec & spec, std::string & err) {
        // everything that allocates happens before the fork: the child may only make async-signal-safe calls
        const std::string exe = spec.exe.string();
        arg_list args = spec.args;
        args.insert(args.begin(), exe);
        arg_list env;
        const std::string prefix = std::string(CVD) + "=";
        for (char ** e = environ; e && *e; ++e) {
            if (!spec.cuda_visible_devices || std::strncmp(*e, prefix.c_str(), prefix.size()) != 0) env.emplace_back(*e);
        }
        if (spec.cuda_visible_devices) env.push_back(prefix + *spec.cuda_visible_devices);
        const auto pointers = [](arg_list & v) {
            std::vector<char *> p;
            for (std::string & s : v) p.push_back(&s[0]);
            p.push_back(nullptr);
            return p;
        };
        std::vector<char *> argv_p = pointers(args), env_p = pointers(env);

        int log_fd = -1;
        if (!spec.log.empty()) {
            log_fd = ::open(spec.log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (log_fd < 0) {
                err = "cannot create log '" + spec.log.string() + "': " + std::strerror(errno);
                return false;
            }
        }
        const int null_fd = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
        const pid_t parent = ::getpid();
        const pid_t pid = ::fork();
        if (pid == 0) {
            ::setpgid(0, 0);   // a terminal Ctrl-C reaches only the parent, which then stops the group
#if defined(__linux__)
            ::prctl(PR_SET_PDEATHSIG, SIGTERM);   // covers a parent that is killed with SIGKILL
            if (::getppid() != parent) ::_exit(127);
#endif
            if (null_fd >= 0) ::dup2(null_fd, 0);
            if (log_fd >= 0) {
                ::dup2(log_fd, 1);
                ::dup2(log_fd, 2);
            }
            ::execve(argv_p[0], argv_p.data(), env_p.data());
            static const char msg[] = "ERROR: cannot execute the worker binary\n";
            (void) !::write(2, msg, sizeof(msg) - 1);
            ::_exit(127);
        }
        (void) parent;
        const int fork_errno = errno;
        if (log_fd  >= 0) ::close(log_fd);
        if (null_fd >= 0) ::close(null_fd);
        if (pid < 0) {
            err = std::string("fork failed: ") + std::strerror(fork_errno);
            return false;
        }
        ::setpgid(pid, pid);   // also here, so that the group exists before the first kill()
        pids_.push_back(pid);
        return true;
    }

    bool poll(size_t i, int & code) {
        int st = 0;
        const pid_t r = ::waitpid(pids_[i], &st, WNOHANG);
        if (r == 0 || (r < 0 && errno == EINTR)) return false;
        pids_[i] = -1;
        code = r < 0 ? 255 : WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
        return true;
    }

    void request_stop() { signal_all(SIGTERM); }
    void force_stop()   { signal_all(SIGKILL); }
    void wait_tick()    { std::this_thread::sleep_for(std::chrono::milliseconds(25)); }

private:
    void signal_all(int sig) {
        for (pid_t pid : pids_) {
            if (pid > 0 && ::kill(-pid, sig) != 0) ::kill(pid, sig);
        }
    }

    std::vector<pid_t> pids_;
};

#endif

using exit_cb = std::function<void(size_t i, int code, bool stopped, double seconds)>;

WorkerRunResult run_children(const std::vector<ChildSpec> & specs, int term_grace_ms, const exit_cb & on_exit) {
    using clock = std::chrono::steady_clock;
    WorkerRunResult res;
    res.worker_exit_codes.assign(specs.size(), -1);

    std::fflush(stdout);
    std::fflush(stderr);
    CancelGuard guard;
    ChildGroup  group;
    if (!group.init(res.error)) return res;

    const auto t0 = clock::now();
    std::vector<bool> live;
    for (const ChildSpec & spec : specs) {
        if (CancelGuard::cancelled()) break;
        if (!group.spawn(spec, res.error)) {
            res.failed_worker = (int) live.size();
            break;
        }
        live.push_back(true);
    }

    size_t n_live = live.size();
    bool stopping = false, killed = false;
    clock::time_point deadline;
    while (n_live > 0) {
        bool ended = false;
        for (size_t i = 0; i < live.size(); ++i) {
            int code = 0;
            if (!live[i] || !group.poll(i, code)) continue;
            live[i] = false;
            --n_live;
            ended = true;
            res.worker_exit_codes[i] = code;
            const bool stopped = stopping || CancelGuard::cancelled();
            if (code != 0 && !stopped && res.failed_worker < 0) res.failed_worker = (int) i;
            if (on_exit) on_exit(i, code, stopped, std::chrono::duration<double>(clock::now() - t0).count());
        }
        if (!stopping && (CancelGuard::cancelled() || res.failed_worker >= 0)) {
            stopping = true;
            deadline = clock::now() + std::chrono::milliseconds(term_grace_ms);
            group.request_stop();
        } else if (stopping && !killed && clock::now() >= deadline) {
            killed = true;
            group.force_stop();
        }
        if (n_live > 0 && !ended) group.wait_tick();
    }

    if (CancelGuard::cancelled()) {
        res.interrupted = true;
        res.exit_code   = CancelGuard::exit_code();
    } else if (res.failed_worker >= 0) {
        const int code = res.worker_exit_codes[(size_t) res.failed_worker];
        res.exit_code  = code > 0 ? code : 1;
    } else {
        res.exit_code = 0;
    }
    return res;
}

void print_log_tail(const fs::path & log, size_t n_lines) {
    std::ifstream f(log, std::ios::binary);
    std::deque<std::string> tail;
    std::string line;
    while (std::getline(f, line)) {
        tail.push_back(line);
        if (tail.size() > n_lines) tail.pop_front();
    }
    std::fprintf(stderr, "[multi-gpu] ---- last %zu line(s) of '%s' ----\n", tail.size(), log.string().c_str());
    for (const std::string & l : tail) std::fprintf(stderr, "%s\n", l.c_str());
    std::fprintf(stderr, "[multi-gpu] ---- end of log ----\n");
}

} // namespace

fs::path worker_log_path(const fs::path & log_dir, int worker, const std::string & gpu_token) {
    std::string id = gpu_token;
    for (char & c : id) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-';
        if (!ok) c = '_';
    }
    return log_dir / ("multigpu_worker_" + std::to_string(worker) + "_gpu_" + id + ".log");
}

WorkerRunResult run_multigpu_workers(const std::vector<WorkerJob> & jobs, const WorkerRunOptions & opts) {
    WorkerRunResult bad;
    std::vector<std::string> gpus;
    for (const WorkerJob & job : jobs) {
        if (job.gpu_token.empty() || std::find(gpus.begin(), gpus.end(), job.gpu_token) != gpus.end()) {
            bad.error = "refusing to start: every worker needs its own GPU (got '" + job.gpu_token + "' " + (job.gpu_token.empty() ? "for a worker" : "twice") + ")";
        }
        gpus.push_back(job.gpu_token);
    }
    if (jobs.empty()) bad.error = "no workers to run";
    std::error_code ec;
    fs::create_directories(opts.log_dir, ec);
    if (ec) bad.error = "cannot create the log directory '" + opts.log_dir.string() + "': " + ec.message();
    if (!bad.error.empty()) {
        std::fprintf(stderr, "[multi-gpu] ERROR: %s\n", bad.error.c_str());
        return bad;
    }

    const size_t n = jobs.size();
    std::vector<ChildSpec> specs(n);
    std::printf("[multi-gpu] Launching %zu workers (1 worker per GPU): %s\n", n, join_gpu_tokens(gpus).c_str());
    for (size_t i = 0; i < n; ++i) {
        specs[i].exe                  = opts.exe;
        specs[i].args                 = jobs[i].args;
        specs[i].cuda_visible_devices = &jobs[i].gpu_token;
        specs[i].log                  = worker_log_path(opts.log_dir, (int) i, jobs[i].gpu_token);
        std::printf("[multi-gpu]   worker %zu/%zu: GPU %s, log '%s'\n", i, n, jobs[i].label.c_str(), specs[i].log.string().c_str());
    }

    const WorkerRunResult res = run_children(specs, opts.term_grace_ms, [&](size_t i, int code, bool stopped, double seconds) {
        if (code == 0) {
            std::printf("[multi-gpu] Worker %zu/%zu (GPU %s) finished in %.1fs\n", i, n, jobs[i].label.c_str(), seconds);
        } else if (stopped) {
            std::printf("[multi-gpu] Worker %zu/%zu (GPU %s) stopped after %.1fs\n", i, n, jobs[i].label.c_str(), seconds);
        } else {
            std::fprintf(stderr, "[multi-gpu] ERROR: worker %zu/%zu (GPU %s) failed with exit code %d after %.1fs; stopping the other workers\n",
                         i, n, jobs[i].label.c_str(), code, seconds);
            print_log_tail(specs[i].log, opts.tail_lines);
        }
        std::fflush(stdout);
        std::fflush(stderr);
    });
    if (!res.error.empty()) std::fprintf(stderr, "[multi-gpu] ERROR: %s\n", res.error.c_str());
    if (res.exit_code == 0 && !opts.keep_logs) {
        for (const ChildSpec & s : specs) fs::remove(s.log, ec);
    }
    return res;
}

int run_single_child(const fs::path & exe, const std::vector<std::string> & args, const std::string * cuda_visible_devices) {
    ChildSpec spec;
    spec.exe                  = exe;
    spec.args                 = args;
    spec.cuda_visible_devices = cuda_visible_devices;
    const WorkerRunResult res = run_children({ spec }, 3000, exit_cb());
    if (!res.error.empty()) std::fprintf(stderr, "[multi-gpu] ERROR: %s\n", res.error.c_str());
    return res.exit_code;
}

} // namespace amp
