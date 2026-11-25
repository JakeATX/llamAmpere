#include "nv-p0.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

static bool nv_p0_valid_proc_name(const std::string & proc_name) {
    if (proc_name.empty() || proc_name.size() > 200) {
        return false;
    }
    if (proc_name == "." || proc_name == "..") {
        return false;
    }
    for (const char c : proc_name) {
        if (!std::isalnum((unsigned char) c) && c != '.' && c != '_' && c != '+' && c != '-') {
            return false;
        }
    }
    return true;
}

static bool nv_p0_parse_positive_pid(const std::string & s, int64_t & pid_out) {
    if (s.empty() || s[0] < '1' || s[0] > '9') {
        return false;
    }
    const int64_t max_pid = (int64_t) std::numeric_limits<int32_t>::max();
    int64_t v = 0;
    for (const char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
        const int64_t d = (int64_t) (c - '0');
        if (v > (max_pid - d) / 10) {
            return false;
        }
        v = v * 10 + d;
    }
    pid_out = v;
    return true;
}

std::string common_nv_p0_profile_json(const std::string & proc_name) {
    if (!nv_p0_valid_proc_name(proc_name)) {
        return {};
    }
    return "{\n"
           "    \"rules\": [\n"
           "        { \"pattern\": { \"feature\": \"procname\", \"matches\": \"" + proc_name + "\" }, \"profile\": \"llamAmpereCudaP0\" }\n"
           "    ],\n"
           "    \"profiles\": [\n"
           "        { \"name\": \"llamAmpereCudaP0\", \"settings\": [ \"0x166c5e\", 0 ] }\n"
           "    ]\n"
           "}\n";
}

std::string common_nv_p0_profile_filename(const std::string & proc_name, int64_t pid) {
    if (!nv_p0_valid_proc_name(proc_name) || pid <= 0 || pid > (int64_t) std::numeric_limits<int32_t>::max()) {
        return {};
    }
    return "llamampere-cuda-p0-" + proc_name + "-" + std::to_string(pid) + ".json";
}

bool common_nv_p0_parse_profile_filename(const std::string & filename, const std::string & proc_name, int64_t & pid_out) {
    if (!nv_p0_valid_proc_name(proc_name)) {
        return false;
    }
    const std::string prefix = "llamampere-cuda-p0-" + proc_name + "-";
    const std::string suffix = ".json";
    if (filename.size() <= prefix.size() + suffix.size()) {
        return false;
    }
    if (filename.compare(0, prefix.size(), prefix) != 0 ||
            filename.compare(filename.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return false;
    }
    return nv_p0_parse_positive_pid(filename.substr(prefix.size(), filename.size() - prefix.size() - suffix.size()), pid_out);
}

std::vector<std::string> common_nv_p0_split_cmdline(const std::string & raw) {
    std::vector<std::string> args;
    size_t i = 0;
    while (i < raw.size()) {
        const size_t e = raw.find('\0', i);
        if (e == std::string::npos) {
            args.emplace_back(raw.substr(i)); // no final NUL (truncated image): take the rest
            break;
        }
        args.emplace_back(raw.substr(i, e - i));
        i = e + 1;
    }
    return args;
}

#if defined(__linux__)

#include <algorithm>
#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <signal.h>
#include <sstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

static std::string            g_nv_p0_path;
static bool                   g_nv_p0_atexit_registered = false;
static char                   g_nv_p0_sig_path[4096];
static volatile sig_atomic_t  g_nv_p0_sig_armed         = 0;
static volatile sig_atomic_t  g_nv_p0_installed_sigint  = 0;
static volatile sig_atomic_t  g_nv_p0_installed_sigterm = 0;
static struct sigaction       g_nv_p0_prev_sigint;
static struct sigaction       g_nv_p0_prev_sigterm;

static void nv_p0_signal_handler(int sig) {
    const int saved_errno = errno;
    if (g_nv_p0_sig_armed) {
        g_nv_p0_sig_armed = 0;
        (void) unlink(g_nv_p0_sig_path);
    }
    const struct sigaction * prev = nullptr;
    if (sig == SIGINT && g_nv_p0_installed_sigint) {
        prev = &g_nv_p0_prev_sigint;
    } else if (sig == SIGTERM && g_nv_p0_installed_sigterm) {
        prev = &g_nv_p0_prev_sigterm;
    }
    if (prev != nullptr) {
        (void) sigaction(sig, prev, nullptr);
    } else {
        struct sigaction dfl = {};
        dfl.sa_handler = SIG_DFL;
        sigemptyset(&dfl.sa_mask);
        (void) sigaction(sig, &dfl, nullptr);
    }
    errno = saved_errno;
    (void) raise(sig);
}

static void nv_p0_install_signal_handlers(const std::string & path) {
    if (path.empty() || path.size() >= sizeof(g_nv_p0_sig_path)) {
        return;
    }
    std::memcpy(g_nv_p0_sig_path, path.c_str(), path.size() + 1);
    g_nv_p0_sig_armed = 1;

    struct sigaction act = {};
    act.sa_handler = nv_p0_signal_handler;
    sigemptyset(&act.sa_mask);
    act.sa_flags = 0;

    if (!g_nv_p0_installed_sigint) {
        if (sigaction(SIGINT, nullptr, &g_nv_p0_prev_sigint) == 0 &&
                ((g_nv_p0_prev_sigint.sa_flags & SA_SIGINFO) || g_nv_p0_prev_sigint.sa_handler != SIG_IGN)) {
            g_nv_p0_installed_sigint = 1;
            if (sigaction(SIGINT, &act, nullptr) != 0) {
                g_nv_p0_installed_sigint = 0;
            }
        }
    }
    if (!g_nv_p0_installed_sigterm) {
        if (sigaction(SIGTERM, nullptr, &g_nv_p0_prev_sigterm) == 0 &&
                ((g_nv_p0_prev_sigterm.sa_flags & SA_SIGINFO) || g_nv_p0_prev_sigterm.sa_handler != SIG_IGN)) {
            g_nv_p0_installed_sigterm = 1;
            if (sigaction(SIGTERM, &act, nullptr) != 0) {
                g_nv_p0_installed_sigterm = 0;
            }
        }
    }
}

static void nv_p0_uninstall_signal_handlers() {
    g_nv_p0_sig_armed = 0;
    if (g_nv_p0_installed_sigint) {
        struct sigaction cur = {};
        if (sigaction(SIGINT, nullptr, &cur) == 0 && !(cur.sa_flags & SA_SIGINFO) && cur.sa_handler == nv_p0_signal_handler) {
            (void) sigaction(SIGINT, &g_nv_p0_prev_sigint, nullptr);
        }
        g_nv_p0_installed_sigint = 0;
    }
    if (g_nv_p0_installed_sigterm) {
        struct sigaction cur = {};
        if (sigaction(SIGTERM, nullptr, &cur) == 0 && !(cur.sa_flags & SA_SIGINFO) && cur.sa_handler == nv_p0_signal_handler) {
            (void) sigaction(SIGTERM, &g_nv_p0_prev_sigterm, nullptr);
        }
        g_nv_p0_installed_sigterm = 0;
    }
}

static void nv_p0_remove_at_exit() {
    if (!g_nv_p0_path.empty()) {
        (void) unlink(g_nv_p0_path.c_str());
        g_nv_p0_path.clear();
    }
    nv_p0_uninstall_signal_handlers();
}

static void nv_p0_arm_cleanup(const std::string & path) {
    g_nv_p0_path = path;
    if (!g_nv_p0_atexit_registered) {
        std::atexit(nv_p0_remove_at_exit);
        g_nv_p0_atexit_registered = true;
    }
    nv_p0_install_signal_handlers(path);
}

static void nv_p0_disarm_and_unlink() {
    if (!g_nv_p0_path.empty()) {
        (void) unlink(g_nv_p0_path.c_str());
        g_nv_p0_path.clear();
    }
    nv_p0_uninstall_signal_handlers();
}

static bool nv_p0_pid_alive(int64_t pid) {
    if (pid <= 0 || pid > (int64_t) std::numeric_limits<pid_t>::max()) {
        return false;
    }
    const pid_t p = (pid_t) pid;
    if (kill(p, 0) != 0) {
        if (errno == ESRCH || errno == EPERM) {
            return false; // gone, or pid now owned by another user
        }
        return true;
    }
    // treat zombie/dead tasks as no longer alive
    char stat_path[64];
    std::snprintf(stat_path, sizeof(stat_path), "/proc/%lld/stat", (long long) pid);
    const int fd = open(stat_path, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        char buf[512];
        ssize_t n = -1;
        do {
            n = read(fd, buf, sizeof(buf) - 1);
        } while (n < 0 && errno == EINTR);
        (void) close(fd);
        if (n > 0) {
            buf[n] = '\0';
            const char * rp = std::strrchr(buf, ')');
            if (rp != nullptr && rp[1] == ' ' && (rp[2] == 'Z' || rp[2] == 'X')) {
                return false;
            }
        }
    }
    return true;
}

static bool nv_p0_parse_tmp_filename(const std::string & filename, const std::string & proc_name, int64_t & pid_out) {
    if (!nv_p0_valid_proc_name(proc_name)) {
        return false;
    }
    const std::string prefix = ".llamampere-cuda-p0-" + proc_name + "-";
    const std::string suffix = ".tmp";
    if (filename.size() <= prefix.size() + suffix.size()) {
        return false;
    }
    if (filename.compare(0, prefix.size(), prefix) != 0 ||
            filename.compare(filename.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return false;
    }
    return nv_p0_parse_positive_pid(filename.substr(prefix.size(), filename.size() - prefix.size() - suffix.size()), pid_out);
}

std::vector<std::string> common_nv_p0_cleanup_stale(
        const std::string & dir,
        const std::string & proc_name,
        int64_t self_pid,
        bool remove_self,
        bool remove_legacy,
        const std::function<bool(int64_t)> & is_pid_alive) {
    if (dir.empty() || !nv_p0_valid_proc_name(proc_name)) {
        return {};
    }
    DIR * dp = opendir(dir.c_str());
    if (dp == nullptr) {
        return {};
    }

    const std::string legacy_name = "llamampere-cuda-p0-" + proc_name + ".json";
    auto check_alive = [&](int64_t pid) -> bool {
        return is_pid_alive ? is_pid_alive(pid) : nv_p0_pid_alive(pid);
    };

    std::vector<std::string> stale_profiles;
    std::vector<std::string> stale_tmps;
    while (struct dirent * ent = readdir(dp)) {
        const std::string fname = ent->d_name;
        if (fname == "." || fname == "..") {
            continue;
        }
        int64_t pid = 0;
        if (common_nv_p0_parse_profile_filename(fname, proc_name, pid)) {
            const bool should_remove = (pid == self_pid) ? remove_self : !check_alive(pid);
            if (should_remove) {
                stale_profiles.push_back(dir + "/" + fname);
            }
            continue;
        }
        if (remove_legacy && fname == legacy_name) {
            stale_profiles.push_back(dir + "/" + fname);
            continue;
        }
        if (nv_p0_parse_tmp_filename(fname, proc_name, pid)) {
            const bool should_remove = (pid == self_pid) ? remove_self : !check_alive(pid);
            if (should_remove) {
                stale_tmps.push_back(dir + "/" + fname);
            }
        }
    }
    closedir(dp);

    std::sort(stale_profiles.begin(), stale_profiles.end());
    for (const auto & p : stale_tmps) {
        (void) unlink(p.c_str());
    }

    std::vector<std::string> removed;
    for (const auto & p : stale_profiles) {
        if (unlink(p.c_str()) == 0) {
            removed.push_back(p);
        } else if (errno != ENOENT) {
            std::fprintf(stderr, "cuda p0 profile: cannot remove stale %s (%s)\n", p.c_str(), std::strerror(errno));
        }
    }
    return removed;
}

static bool nv_p0_own_file_ready(const std::string & path, const std::string & expected_text) {
    struct stat st = {};
    if (lstat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || (st.st_mode & 0777) != 0600) {
        return false;
    }
    if ((uint64_t) st.st_size != (uint64_t) expected_text.size()) {
        return false;
    }
    int open_flags = O_RDONLY | O_CLOEXEC;
#ifdef O_NOFOLLOW
    open_flags |= O_NOFOLLOW;
#endif
    const int fd = open(path.c_str(), open_flags);
    if (fd < 0) {
        return false;
    }
    struct stat fst = {};
    if (fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode) || (fst.st_mode & 0777) != 0600 ||
            (uint64_t) fst.st_size != (uint64_t) expected_text.size()) {
        (void) close(fd);
        return false;
    }
    std::string have(expected_text.size(), '\0');
    size_t off = 0;
    while (off < have.size()) {
        const ssize_t r = read(fd, &have[off], have.size() - off);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            (void) close(fd);
            return false;
        }
        if (r == 0) {
            (void) close(fd);
            return false;
        }
        off += (size_t) r;
    }
    char extra = 0;
    ssize_t tail = -1;
    do {
        tail = read(fd, &extra, 1);
    } while (tail < 0 && errno == EINTR);
    (void) close(fd);
    return tail == 0 && have == expected_text;
}

static bool nv_p0_write_atomic_0600(
        const std::string & dir,
        const std::string & tmp_name,
        const std::string & final_name,
        const std::string & text) {
    const std::string tmp  = dir + "/" + tmp_name;
    const std::string path = dir + "/" + final_name;

    if (unlink(tmp.c_str()) != 0 && errno != ENOENT) {
        std::fprintf(stderr, "cuda p0 profile: cannot clear temp file %s (%s)\n", tmp.c_str(), std::strerror(errno));
        return false;
    }

    int open_flags = O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC;
#ifdef O_NOFOLLOW
    open_flags |= O_NOFOLLOW;
#endif
    const int fd = open(tmp.c_str(), open_flags, (mode_t) 0600);
    if (fd < 0) {
        std::fprintf(stderr, "cuda p0 profile: cannot create %s (%s)\n", tmp.c_str(), std::strerror(errno));
        return false;
    }

    bool ok = fchmod(fd, (mode_t) 0600) == 0;
    if (!ok) {
        std::fprintf(stderr, "cuda p0 profile: cannot chmod 0600 %s (%s)\n", tmp.c_str(), std::strerror(errno));
    }

    size_t off = 0;
    while (ok && off < text.size()) {
        const ssize_t w = write(fd, text.data() + off, text.size() - off);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            std::fprintf(stderr, "cuda p0 profile: cannot write %s (%s)\n", tmp.c_str(), std::strerror(errno));
            ok = false;
            break;
        }
        off += (size_t) w;
    }

    if (close(fd) != 0 && ok) {
        std::fprintf(stderr, "cuda p0 profile: cannot close %s (%s)\n", tmp.c_str(), std::strerror(errno));
        ok = false;
    }

    if (!ok) {
        (void) unlink(tmp.c_str());
        return false;
    }

    if (rename(tmp.c_str(), path.c_str()) != 0) {
        std::fprintf(stderr, "cuda p0 profile: cannot rename to %s (%s)\n", path.c_str(), std::strerror(errno));
        (void) unlink(tmp.c_str());
        return false;
    }
    return true;
}

static std::vector<std::string> nv_p0_read_cmdline() {
    std::ifstream in("/proc/self/cmdline", std::ios::binary);
    std::stringstream raw;
    raw << in.rdbuf();
    return common_nv_p0_split_cmdline(raw.str());
}

void common_nv_p0_profile(char ** argv) {
    (void) argv;
    const char * e    = std::getenv("LLAMA_CUDA_P0_PROFILE");
    const bool   want = e != nullptr && e[0] == '1' && e[1] == '\0';
    // the one-restart guard is for this process only: child processes (router mode) decide for themselves
    const bool restarted = std::getenv("LLAMA_CUDA_P0_PROFILE_REEXEC") != nullptr;
    if (restarted) {
        unsetenv("LLAMA_CUDA_P0_PROFILE_REEXEC");
    }
    const char * home = std::getenv("HOME");
    char exe[4096];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (home == nullptr || home[0] != '/' || n <= 0 || (size_t) n >= sizeof(exe) - 1) {
        if (want) {
            std::fprintf(stderr, "cuda p0 profile: no HOME or no /proc/self/exe, profile not written\n");
        }
        return;
    }
    exe[n] = '\0';

    size_t home_len = std::strlen(home);
    while (home_len > 1 && home[home_len - 1] == '/') {
        --home_len;
    }
    const std::string base_home(home, home_len);
    const std::string nv  = (base_home == "/" ? std::string() : base_home) + "/.nv";
    const std::string dir = nv + "/nvidia-application-profiles-rc.d";

    struct stat dir_st = {};
    const bool dir_exists = stat(dir.c_str(), &dir_st) == 0 && S_ISDIR(dir_st.st_mode);
    if (!want && !dir_exists) {
        return; // normal run: flag off, no profile directory (3 getenv, 1 readlink, 1 stat, no output)
    }

    const char *      slash = std::strrchr(exe, '/');
    const std::string name  = slash ? slash + 1 : exe;
    const std::string text  = common_nv_p0_profile_json(name);
    if (text.empty()) {
        if (want) {
            std::fprintf(stderr, "cuda p0 profile: executable name '%s' cannot be used in a driver profile, not written\n", name.c_str());
        }
        return;
    }

    const int64_t     self_pid = (int64_t) getpid();
    const std::string fname    = common_nv_p0_profile_filename(name, self_pid);
    if (fname.empty()) {
        if (want) {
            std::fprintf(stderr, "cuda p0 profile: invalid pid %lld, profile not written\n", (long long) self_pid);
        }
        return;
    }
    const std::string tmp_name = ".llamampere-cuda-p0-" + name + "-" + std::to_string(self_pid) + ".tmp";
    const std::string path     = dir + "/" + fname;

    // remove stale files from dead pids (plus self/legacy when the flag is off)
    std::vector<std::string> removed_stale;
    if (dir_exists) {
        removed_stale = common_nv_p0_cleanup_stale(dir, name, self_pid, /* remove_self = */ !want, /* remove_legacy = */ !want);
    }

    if (!want) {
        if (removed_stale.empty()) {
            return; // flag off, no leftover files for this executable: silent
        }
        if (restarted) {
            std::fprintf(stderr, "cuda p0 profile: removed %zu leftover profile file(s) (%s) after restart, continuing\n",
                    removed_stale.size(), removed_stale.front().c_str());
            return;
        }
        std::vector<std::string> args = nv_p0_read_cmdline();
        if (args.empty()) {
            std::fprintf(stderr, "cuda p0 profile: removed %zu leftover profile file(s) (%s), no /proc/self/cmdline to restart\n",
                    removed_stale.size(), removed_stale.front().c_str());
            return;
        }
        std::vector<char *> av;
        av.reserve(args.size() + 1);
        for (auto & a : args) {
            av.push_back(a.data());
        }
        av.push_back(nullptr);
        setenv("LLAMA_CUDA_P0_PROFILE_REEXEC", "1", 1);
        std::fprintf(stderr, "cuda p0 profile: removed %zu leftover profile file(s) (%s), restarting once\n",
                removed_stale.size(), removed_stale.front().c_str());
        std::fflush(stderr);
        execv(exe, av.data());
        unsetenv("LLAMA_CUDA_P0_PROFILE_REEXEC");
        std::fprintf(stderr, "cuda p0 profile: restart failed (%s); continuing\n", std::strerror(errno));
        return;
    }

    if (nv_p0_own_file_ready(path, text)) {
        nv_p0_arm_cleanup(path);
        return;
    }

    if (restarted) {
        std::fprintf(stderr, "cuda p0 profile: profile missing after restart, not restarting again\n");
        return;
    }

    // 0700 as the driver's own ~/.nv; an existing directory is left as it is
    if ((mkdir(nv.c_str(), 0700) != 0 && errno != EEXIST) || (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST)) {
        std::fprintf(stderr, "cuda p0 profile: cannot create %s (%s), not written\n", dir.c_str(), std::strerror(errno));
        return;
    }
    if (stat(dir.c_str(), &dir_st) != 0 || !S_ISDIR(dir_st.st_mode)) {
        std::fprintf(stderr, "cuda p0 profile: %s is not a directory, not written\n", dir.c_str());
        return;
    }

    if (!nv_p0_write_atomic_0600(dir, tmp_name, fname, text)) {
        return;
    }
    // guard the file against SIGINT/SIGTERM/exit before execv replaces the image
    nv_p0_arm_cleanup(path);

    // the process's own command line, not the caller's argv: under the unified binary argv[0] is the subcommand
    std::vector<std::string> args = nv_p0_read_cmdline();
    if (args.empty()) {
        nv_p0_disarm_and_unlink();
        std::fprintf(stderr, "cuda p0 profile: no /proc/self/cmdline to restart, profile removed and not engaged\n");
        return;
    }
    std::vector<char *> av;
    av.reserve(args.size() + 1);
    for (auto & a : args) {
        av.push_back(a.data());
    }
    av.push_back(nullptr);
    setenv("LLAMA_CUDA_P0_PROFILE_REEXEC", "1", 1);
    std::fflush(stderr);
    execv(exe, av.data());
    unsetenv("LLAMA_CUDA_P0_PROFILE_REEXEC");
    nv_p0_disarm_and_unlink();
    std::fprintf(stderr, "cuda p0 profile: restart failed (%s), profile removed and not engaged\n", std::strerror(errno));
}

bool common_nv_p0_after_init() {
    if (g_nv_p0_path.empty()) {
        return false;
    }
    const std::string path = g_nv_p0_path;
    const int rc  = unlink(path.c_str());
    const int err = rc == 0 ? 0 : errno;
    const bool removed = rc == 0;
    nv_p0_uninstall_signal_handlers();
    if (removed || err == ENOENT) {
        g_nv_p0_path.clear();
    }
    std::fprintf(stderr, "cuda p0 profile: ENGAGED file=%s removed_after_init=%d\n",
            path.c_str(), removed ? 1 : 0);
    std::fflush(stderr);
    return removed;
}

#else

void common_nv_p0_profile(char ** argv) {
    (void) argv;
}

bool common_nv_p0_after_init() {
    return false;
}

std::vector<std::string> common_nv_p0_cleanup_stale(
        const std::string & dir,
        const std::string & proc_name,
        int64_t self_pid,
        bool remove_self,
        bool remove_legacy,
        const std::function<bool(int64_t)> & is_pid_alive) {
    (void) dir;
    (void) proc_name;
    (void) self_pid;
    (void) remove_self;
    (void) remove_legacy;
    (void) is_pid_alive;
    return {};
}

#endif
