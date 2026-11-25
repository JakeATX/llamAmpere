// ING-7: unit tests for LLAMA_CUDA_P0_PROFILE (JSON, cmdline split, per-process name, stale-pid cleanup, post-init removal)
#include "nv-p0.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <signal.h>
#include <sstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

static int failures = 0;

static void expect(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        failures++;
    }
}

#if defined(__linux__)

static bool path_exists(const std::string & p) {
    struct stat st = {};
    return lstat(p.c_str(), &st) == 0;
}

static bool write_text_file(const std::string & p, const std::string & content, mode_t mode = 0600) {
    const int fd = open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, mode);
    if (fd < 0) {
        return false;
    }
    (void) fchmod(fd, mode);
    size_t off = 0;
    while (off < content.size()) {
        const ssize_t w = write(fd, content.data() + off, content.size() - off);
        if (w <= 0) {
            (void) close(fd);
            return false;
        }
        off += (size_t) w;
    }
    return close(fd) == 0;
}

static std::string read_text_file(const std::string & p) {
    std::ifstream in(p, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

static std::string read_all_fd(int fd) {
    std::string out;
    char buf[512];
    while (true) {
        const ssize_t n = read(fd, buf, sizeof(buf));
        if (n > 0) {
            out.append(buf, (size_t) n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    return out;
}

static void remove_tree(const std::string & path) {
    struct stat st = {};
    if (lstat(path.c_str(), &st) != 0) {
        return;
    }
    if (S_ISDIR(st.st_mode)) {
        DIR * dp = opendir(path.c_str());
        if (dp != nullptr) {
            while (struct dirent * ent = readdir(dp)) {
                const std::string name = ent->d_name;
                if (name == "." || name == "..") {
                    continue;
                }
                remove_tree(path + "/" + name);
            }
            closedir(dp);
        }
        (void) rmdir(path.c_str());
    } else {
        (void) unlink(path.c_str());
    }
}

static std::string make_temp_dir() {
    char tmpl[] = "/tmp/test-nv-p0-XXXXXX";
    char * d = mkdtemp(tmpl);
    return d != nullptr ? std::string(d) : std::string();
}

static std::string self_exe_path() {
    char exe[4096];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n <= 0 || (size_t) n >= sizeof(exe) - 1) {
        return {};
    }
    exe[n] = '\0';
    return std::string(exe);
}

static std::string basename_of(const std::string & path) {
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

static int64_t make_dead_pid() {
    const pid_t pid = fork();
    if (pid == 0) {
        _exit(0);
    }
    if (pid < 0) {
        return -1;
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    return (int64_t) pid;
}

static void dummy_sig_handler(int) {
}

static int run_reexec_probe(char ** argv, const std::string & home_dir) {
    // test with permissive umask to prove file mode 0600 is enforced explicitly
    umask(0000);
    // on the post-restart run, install a custom SIGINT handler beforehand to prove after_init restores it cleanly
    const bool post_restart = std::getenv("LLAMA_CUDA_P0_PROFILE_REEXEC") != nullptr;
    if (post_restart) {
        struct sigaction custom = {};
        custom.sa_handler = dummy_sig_handler;
        sigemptyset(&custom.sa_mask);
        if (sigaction(SIGINT, &custom, nullptr) != 0) {
            return 9;
        }
    }
    common_nv_p0_profile(argv);
    if (std::getenv("LLAMA_CUDA_P0_PROFILE_REEXEC") != nullptr) {
        return 10;
    }
    const std::string exe_name = basename_of(self_exe_path());
    const std::string expected = home_dir + "/.nv/nvidia-application-profiles-rc.d/" +
            common_nv_p0_profile_filename(exe_name, (int64_t) getpid());
    struct stat st = {};
    if (lstat(expected.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || (st.st_mode & 0777) != 0600) {
        return 11;
    }
    if (read_text_file(expected) != common_nv_p0_profile_json(exe_name)) {
        return 12;
    }
    if (!common_nv_p0_after_init()) {
        return 13;
    }
    if (path_exists(expected)) {
        return 14;
    }
    // second call must be a silent no-op
    if (common_nv_p0_after_init()) {
        return 15;
    }
    // temporary pre-init handlers must have been restored (custom SIGINT and default SIGTERM)
    struct sigaction cur = {};
    if (sigaction(SIGINT, nullptr, &cur) != 0 || cur.sa_handler != dummy_sig_handler) {
        return 16;
    }
    if (sigaction(SIGTERM, nullptr, &cur) != 0 || cur.sa_handler != SIG_DFL) {
        return 17;
    }
    return 0;
}

static int run_unset_probe(char ** argv) {
    common_nv_p0_profile(argv);
    if (std::getenv("LLAMA_CUDA_P0_PROFILE_REEXEC") != nullptr) {
        return 19;
    }
    if (common_nv_p0_after_init()) {
        return 20;
    }
    return 0;
}

static int run_noloop_probe(char ** argv) {
    common_nv_p0_profile(argv);
    if (std::getenv("LLAMA_CUDA_P0_PROFILE_REEXEC") != nullptr) {
        return 25;
    }
    if (common_nv_p0_after_init()) {
        return 26;
    }
    return 0;
}

static int run_sigterm_probe(char ** argv, const std::string & home_dir) {
    common_nv_p0_profile(argv);
    const std::string exe_name = basename_of(self_exe_path());
    const std::string expected = home_dir + "/.nv/nvidia-application-profiles-rc.d/" +
            common_nv_p0_profile_filename(exe_name, (int64_t) getpid());
    if (!path_exists(expected)) {
        return 30;
    }
    (void) kill(getpid(), SIGTERM);
    return 31; // should have died by SIGTERM
}

static int run_sibling_probe(char ** argv, int ready_fd, int go_fd) {
    common_nv_p0_profile(argv);
    const char r = 'R';
    const ssize_t w = write(ready_fd, &r, 1);
    (void) w;
    (void) close(ready_fd);
    char g = 0;
    ssize_t n = -1;
    do {
        n = read(go_fd, &g, 1);
    } while (n < 0 && errno == EINTR);
    (void) close(go_fd);
    if (n != 1 || g != 'G') {
        return 40;
    }
    if (!common_nv_p0_after_init()) {
        return 41;
    }
    return 0;
}

static void test_linux_stale_cleanup_predicate() {
    const std::string dir = make_temp_dir();
    expect(!dir.empty(), "stale-cleanup: mkdtemp succeeded");
    if (dir.empty()) {
        return;
    }

    const std::string dead_f   = dir + "/llamampere-cuda-p0-llama-server-101.json";
    const std::string live_f   = dir + "/llamampere-cuda-p0-llama-server-202.json";
    const std::string self_f   = dir + "/llamampere-cuda-p0-llama-server-303.json";
    const std::string legacy_f = dir + "/llamampere-cuda-p0-llama-server.json";
    const std::string other_f  = dir + "/llamampere-cuda-p0-other-bin-101.json";
    const std::string user_f   = dir + "/user-custom.json";
    const std::string dead_tmp = dir + "/.llamampere-cuda-p0-llama-server-101.tmp";
    const std::string live_tmp = dir + "/.llamampere-cuda-p0-llama-server-202.tmp";

    expect(write_text_file(dead_f, "{}"),   "stale-cleanup: create dead profile");
    expect(write_text_file(live_f, "{}"),   "stale-cleanup: create live profile");
    expect(write_text_file(self_f, "{}"),   "stale-cleanup: create self profile");
    expect(write_text_file(legacy_f, "{}"), "stale-cleanup: create legacy profile");
    expect(write_text_file(other_f, "{}"),  "stale-cleanup: create other-exe profile");
    expect(write_text_file(user_f, "{}"),   "stale-cleanup: create user profile");
    expect(write_text_file(dead_tmp, "{}"), "stale-cleanup: create dead tmp");
    expect(write_text_file(live_tmp, "{}"), "stale-cleanup: create live tmp");

    auto alive = [](int64_t pid) { return pid == 202 || pid == 303; };

    const auto r1 = common_nv_p0_cleanup_stale(dir, "llama-server", 303, false, false, alive);
    expect(r1.size() == 1 && r1[0] == dead_f, "stale-cleanup (flag on): removes only dead pid profile");
    expect(!path_exists(dead_f),   "stale-cleanup (flag on): dead profile removed");
    expect(!path_exists(dead_tmp), "stale-cleanup (flag on): dead tmp removed silently");
    expect(path_exists(live_f),    "stale-cleanup (flag on): live sibling profile kept");
    expect(path_exists(live_tmp),  "stale-cleanup (flag on): live sibling tmp kept");
    expect(path_exists(self_f),    "stale-cleanup (flag on): self profile kept");
    expect(path_exists(legacy_f),  "stale-cleanup (flag on): legacy profile kept when remove_legacy=false");
    expect(path_exists(other_f),   "stale-cleanup (flag on): other executable profile untouched");
    expect(path_exists(user_f),    "stale-cleanup (flag on): unrelated user profile untouched");

    const auto r2 = common_nv_p0_cleanup_stale(dir, "llama-server", 303, true, true, alive);
    expect(r2.size() == 2,        "stale-cleanup (flag off): removes self and legacy profiles");
    expect(!path_exists(self_f),   "stale-cleanup (flag off): self profile removed");
    expect(!path_exists(legacy_f), "stale-cleanup (flag off): legacy profile removed");
    expect(path_exists(live_f),    "stale-cleanup (flag off): live sibling still kept");
    expect(path_exists(other_f),   "stale-cleanup (flag off): other executable still untouched");
    expect(path_exists(user_f),    "stale-cleanup (flag off): unrelated user profile still untouched");

    remove_tree(dir);
}

static void test_linux_stale_cleanup_real_os() {
    const std::string dir = make_temp_dir();
    const int64_t dead_pid = make_dead_pid();
    const int64_t live_pid = (int64_t) getpid();
    expect(!dir.empty() && dead_pid > 0, "stale-cleanup-os: setup succeeded");
    if (dir.empty() || dead_pid <= 0) {
        remove_tree(dir);
        return;
    }

    const std::string dead_f = dir + "/" + common_nv_p0_profile_filename("llama-server", dead_pid);
    const std::string live_f = dir + "/" + common_nv_p0_profile_filename("llama-server", live_pid);
    expect(write_text_file(dead_f, "{}"), "stale-cleanup-os: create dead-pid file");
    expect(write_text_file(live_f, "{}"), "stale-cleanup-os: create live-pid file");

    const auto removed = common_nv_p0_cleanup_stale(dir, "llama-server", -1, false, false);
    expect(removed.size() == 1 && removed[0] == dead_f, "stale-cleanup-os: real OS check removes dead pid only");
    expect(!path_exists(dead_f), "stale-cleanup-os: dead-pid file gone");
    expect(path_exists(live_f),  "stale-cleanup-os: live-pid file preserved");

    remove_tree(dir);
}

static void test_linux_reexec_and_after_init() {
    const std::string home = make_temp_dir();
    const std::string exe  = self_exe_path();
    expect(!home.empty() && !exe.empty(), "reexec-after-init: setup succeeded");
    if (home.empty() || exe.empty()) {
        remove_tree(home);
        return;
    }

    int errpipe[2] = { -1, -1 };
    if (pipe(errpipe) != 0) {
        expect(false, "reexec-after-init: pipe");
        remove_tree(home);
        return;
    }
    const pid_t pid = fork();
    if (pid == 0) {
        (void) close(errpipe[0]);
        (void) dup2(errpipe[1], STDERR_FILENO);
        (void) close(errpipe[1]);
        signal(SIGINT, SIG_DFL);
        signal(SIGTERM, SIG_DFL);
        setenv("HOME", home.c_str(), 1);
        setenv("LLAMA_CUDA_P0_PROFILE", "1", 1);
        unsetenv("LLAMA_CUDA_P0_PROFILE_REEXEC");
        execl(exe.c_str(), exe.c_str(), "--reexec-probe", home.c_str(), (char *) nullptr);
        _exit(99);
    }
    (void) close(errpipe[1]);
    if (pid < 0) {
        (void) close(errpipe[0]);
        expect(false, "reexec-after-init: fork");
        remove_tree(home);
        return;
    }
    const std::string stderr_out = read_all_fd(errpipe[0]);
    (void) close(errpipe[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }

    const std::string expected_file = home + "/.nv/nvidia-application-profiles-rc.d/" +
            common_nv_p0_profile_filename(basename_of(exe), (int64_t) pid);
    const std::string expected_line = "cuda p0 profile: ENGAGED file=" + expected_file + " removed_after_init=1\n";
    expect(WIFEXITED(status) && WEXITSTATUS(status) == 0, "reexec-after-init: child exited 0 (re-exec + 0600 + after_init + handler restore)");
    expect(!path_exists(expected_file), "reexec-after-init: profile removed after init");
    expect(stderr_out == expected_line, "reexec-after-init: exactly one ENGAGED log line with expected format");

    remove_tree(home);
}

static void test_linux_no_restart_loop() {
    const std::string home = make_temp_dir();
    const std::string exe  = self_exe_path();
    expect(!home.empty() && !exe.empty(), "no-loop: setup succeeded");
    if (home.empty() || exe.empty()) {
        remove_tree(home);
        return;
    }

    int errpipe[2] = { -1, -1 };
    if (pipe(errpipe) != 0) {
        expect(false, "no-loop: pipe");
        remove_tree(home);
        return;
    }
    const pid_t pid = fork();
    if (pid == 0) {
        (void) close(errpipe[0]);
        (void) dup2(errpipe[1], STDERR_FILENO);
        (void) close(errpipe[1]);
        setenv("HOME", home.c_str(), 1);
        setenv("LLAMA_CUDA_P0_PROFILE", "1", 1);
        setenv("LLAMA_CUDA_P0_PROFILE_REEXEC", "1", 1);
        execl(exe.c_str(), exe.c_str(), "--noloop-probe", (char *) nullptr);
        _exit(99);
    }
    (void) close(errpipe[1]);
    if (pid < 0) {
        (void) close(errpipe[0]);
        expect(false, "no-loop: fork");
        remove_tree(home);
        return;
    }
    const std::string stderr_out = read_all_fd(errpipe[0]);
    (void) close(errpipe[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }

    expect(WIFEXITED(status) && WEXITSTATUS(status) == 0, "no-loop: child exited 0 without restarting");
    expect(!path_exists(home + "/.nv"), "no-loop: no profile written when already restarted");
    expect(stderr_out.find("not restarting again") != std::string::npos, "no-loop: logged refusal to loop");

    remove_tree(home);
}

static void test_linux_unset_no_file() {
    const std::string home = make_temp_dir();
    const std::string exe  = self_exe_path();
    expect(!home.empty() && !exe.empty(), "unset-no-file: setup succeeded");
    if (home.empty() || exe.empty()) {
        remove_tree(home);
        return;
    }

    int errpipe[2] = { -1, -1 };
    if (pipe(errpipe) != 0) {
        expect(false, "unset-no-file: pipe");
        remove_tree(home);
        return;
    }
    const pid_t pid = fork();
    if (pid == 0) {
        (void) close(errpipe[0]);
        (void) dup2(errpipe[1], STDERR_FILENO);
        (void) close(errpipe[1]);
        setenv("HOME", home.c_str(), 1);
        unsetenv("LLAMA_CUDA_P0_PROFILE");
        unsetenv("LLAMA_CUDA_P0_PROFILE_REEXEC");
        execl(exe.c_str(), exe.c_str(), "--unset-probe", (char *) nullptr);
        _exit(99);
    }
    (void) close(errpipe[1]);
    if (pid < 0) {
        (void) close(errpipe[0]);
        expect(false, "unset-no-file: fork");
        remove_tree(home);
        return;
    }
    const std::string stderr_out = read_all_fd(errpipe[0]);
    (void) close(errpipe[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }

    expect(WIFEXITED(status) && WEXITSTATUS(status) == 0, "unset-no-file: child exited 0");
    expect(stderr_out.empty(), "unset-no-file: nothing printed");
    expect(!path_exists(home + "/.nv"), "unset-no-file: ~/.nv not created");

    remove_tree(home);
}

static void test_linux_unset_leftover_file() {
    const std::string home     = make_temp_dir();
    const std::string exe      = self_exe_path();
    const int64_t     dead_pid = make_dead_pid();
    expect(!home.empty() && !exe.empty() && dead_pid > 0, "unset-leftover: setup succeeded");
    if (home.empty() || exe.empty() || dead_pid <= 0) {
        remove_tree(home);
        return;
    }

    const std::string nv  = home + "/.nv";
    const std::string dir = nv + "/nvidia-application-profiles-rc.d";
    expect(mkdir(nv.c_str(), 0700) == 0 && mkdir(dir.c_str(), 0700) == 0, "unset-leftover: create profile dir");

    const std::string name   = basename_of(exe);
    const std::string dead_f = dir + "/" + common_nv_p0_profile_filename(name, dead_pid);
    const std::string live_f = dir + "/" + common_nv_p0_profile_filename(name, (int64_t) getpid());
    expect(write_text_file(dead_f, common_nv_p0_profile_json(name)), "unset-leftover: write dead-pid leftover");
    expect(write_text_file(live_f, common_nv_p0_profile_json(name)), "unset-leftover: write live-sibling file");

    int errpipe[2] = { -1, -1 };
    if (pipe(errpipe) != 0) {
        expect(false, "unset-leftover: pipe");
        remove_tree(home);
        return;
    }
    const pid_t pid = fork();
    if (pid == 0) {
        (void) close(errpipe[0]);
        (void) dup2(errpipe[1], STDERR_FILENO);
        (void) close(errpipe[1]);
        setenv("HOME", home.c_str(), 1);
        unsetenv("LLAMA_CUDA_P0_PROFILE");
        unsetenv("LLAMA_CUDA_P0_PROFILE_REEXEC");
        execl(exe.c_str(), exe.c_str(), "--unset-probe", (char *) nullptr);
        _exit(99);
    }
    (void) close(errpipe[1]);
    if (pid < 0) {
        (void) close(errpipe[0]);
        expect(false, "unset-leftover: fork");
        remove_tree(home);
        return;
    }
    const std::string stderr_out = read_all_fd(errpipe[0]);
    (void) close(errpipe[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }

    size_t newlines = 0;
    for (const char c : stderr_out) {
        if (c == '\n') {
            newlines++;
        }
    }
    expect(WIFEXITED(status) && WEXITSTATUS(status) == 0, "unset-leftover: child exited 0");
    expect(!path_exists(dead_f), "unset-leftover: dead-pid leftover removed");
    expect(path_exists(live_f),  "unset-leftover: live sibling file preserved");
    expect(newlines == 1 && stderr_out.find(dead_f) != std::string::npos, "unset-leftover: exactly one log line naming removed leftover");

    remove_tree(home);
}

static void test_linux_pre_init_sigterm_cleanup() {
    const std::string home = make_temp_dir();
    const std::string exe  = self_exe_path();
    expect(!home.empty() && !exe.empty(), "sigterm-cleanup: setup succeeded");
    if (home.empty() || exe.empty()) {
        remove_tree(home);
        return;
    }

    const pid_t pid = fork();
    if (pid == 0) {
        signal(SIGINT, SIG_DFL);
        signal(SIGTERM, SIG_DFL);
        setenv("HOME", home.c_str(), 1);
        setenv("LLAMA_CUDA_P0_PROFILE", "1", 1);
        unsetenv("LLAMA_CUDA_P0_PROFILE_REEXEC");
        execl(exe.c_str(), exe.c_str(), "--sigterm-probe", home.c_str(), (char *) nullptr);
        _exit(99);
    }
    if (pid < 0) {
        expect(false, "sigterm-cleanup: fork");
        remove_tree(home);
        return;
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }

    const std::string file = home + "/.nv/nvidia-application-profiles-rc.d/" +
            common_nv_p0_profile_filename(basename_of(exe), (int64_t) pid);
    expect(WIFSIGNALED(status) && WTERMSIG(status) == SIGTERM, "sigterm-cleanup: child terminated by re-raised SIGTERM");
    expect(!path_exists(file), "sigterm-cleanup: profile removed on SIGTERM before after_init");

    remove_tree(home);
}

static void test_linux_two_siblings_independent() {
    const std::string home = make_temp_dir();
    const std::string exe  = self_exe_path();
    expect(!home.empty() && !exe.empty(), "two-siblings: setup succeeded");
    if (home.empty() || exe.empty()) {
        remove_tree(home);
        return;
    }

    int a_ready[2] = { -1, -1 }, a_go[2] = { -1, -1 }, a_err[2] = { -1, -1 };
    int b_ready[2] = { -1, -1 }, b_go[2] = { -1, -1 }, b_err[2] = { -1, -1 };
    if (pipe(a_ready) != 0 || pipe(a_go) != 0 || pipe(a_err) != 0 ||
        pipe(b_ready) != 0 || pipe(b_go) != 0 || pipe(b_err) != 0) {
        expect(false, "two-siblings: pipes");
        remove_tree(home);
        return;
    }

    const pid_t pid_a = fork();
    if (pid_a == 0) {
        (void) close(a_ready[0]);
        (void) close(a_go[1]);
        (void) close(a_err[0]);
        (void) close(b_ready[0]); (void) close(b_ready[1]);
        (void) close(b_go[0]);    (void) close(b_go[1]);
        (void) close(b_err[0]);   (void) close(b_err[1]);
        (void) dup2(a_err[1], STDERR_FILENO);
        (void) close(a_err[1]);
        setenv("HOME", home.c_str(), 1);
        setenv("LLAMA_CUDA_P0_PROFILE", "1", 1);
        unsetenv("LLAMA_CUDA_P0_PROFILE_REEXEC");
        const std::string s_r = std::to_string(a_ready[1]);
        const std::string s_g = std::to_string(a_go[0]);
        execl(exe.c_str(), exe.c_str(), "--sibling-probe", s_r.c_str(), s_g.c_str(), (char *) nullptr);
        _exit(99);
    }

    const pid_t pid_b = fork();
    if (pid_b == 0) {
        (void) close(b_ready[0]);
        (void) close(b_go[1]);
        (void) close(b_err[0]);
        (void) close(a_ready[0]); (void) close(a_ready[1]);
        (void) close(a_go[0]);    (void) close(a_go[1]);
        (void) close(a_err[0]);   (void) close(a_err[1]);
        (void) dup2(b_err[1], STDERR_FILENO);
        (void) close(b_err[1]);
        setenv("HOME", home.c_str(), 1);
        setenv("LLAMA_CUDA_P0_PROFILE", "1", 1);
        unsetenv("LLAMA_CUDA_P0_PROFILE_REEXEC");
        const std::string s_r = std::to_string(b_ready[1]);
        const std::string s_g = std::to_string(b_go[0]);
        execl(exe.c_str(), exe.c_str(), "--sibling-probe", s_r.c_str(), s_g.c_str(), (char *) nullptr);
        _exit(99);
    }

    (void) close(a_ready[1]); (void) close(a_go[0]); (void) close(a_err[1]);
    (void) close(b_ready[1]); (void) close(b_go[0]); (void) close(b_err[1]);

    if (pid_a < 0 || pid_b < 0) {
        expect(false, "two-siblings: fork");
        (void) close(a_ready[0]); (void) close(a_go[1]); (void) close(a_err[0]);
        (void) close(b_ready[0]); (void) close(b_go[1]); (void) close(b_err[0]);
        int st = 0;
        if (pid_a > 0) { (void) kill(pid_a, SIGKILL); while (waitpid(pid_a, &st, 0) < 0 && errno == EINTR) {} }
        if (pid_b > 0) { (void) kill(pid_b, SIGKILL); while (waitpid(pid_b, &st, 0) < 0 && errno == EINTR) {} }
        remove_tree(home);
        return;
    }

    char ca = 0, cb = 0;
    ssize_t ra = -1, rb = -1;
    do { ra = read(a_ready[0], &ca, 1); } while (ra < 0 && errno == EINTR);
    do { rb = read(b_ready[0], &cb, 1); } while (rb < 0 && errno == EINTR);
    (void) close(a_ready[0]);
    (void) close(b_ready[0]);
    expect(ra == 1 && ca == 'R' && rb == 1 && cb == 'R', "two-siblings: both siblings ready after re-exec");

    const std::string dir    = home + "/.nv/nvidia-application-profiles-rc.d";
    const std::string name   = basename_of(exe);
    const std::string file_a = dir + "/" + common_nv_p0_profile_filename(name, (int64_t) pid_a);
    const std::string file_b = dir + "/" + common_nv_p0_profile_filename(name, (int64_t) pid_b);
    expect(file_a != file_b,     "two-siblings: distinct per-process paths");
    expect(path_exists(file_a),  "two-siblings: sibling A file present");
    expect(path_exists(file_b),  "two-siblings: sibling B file present");

    const char g = 'G';
    const ssize_t wa = write(a_go[1], &g, 1);
    (void) wa;
    (void) close(a_go[1]);
    int st_a = 0;
    while (waitpid(pid_a, &st_a, 0) < 0 && errno == EINTR) {
    }
    const std::string err_a = read_all_fd(a_err[0]);
    (void) close(a_err[0]);

    expect(WIFEXITED(st_a) && WEXITSTATUS(st_a) == 0, "two-siblings: sibling A exited 0");
    expect(!path_exists(file_a), "two-siblings: sibling A removed its own file");
    expect(path_exists(file_b),  "two-siblings: sibling A did NOT remove sibling B's file");
    expect(err_a == "cuda p0 profile: ENGAGED file=" + file_a + " removed_after_init=1\n",
            "two-siblings: sibling A logged its own ENGAGED line");

    const ssize_t wb = write(b_go[1], &g, 1);
    (void) wb;
    (void) close(b_go[1]);
    int st_b = 0;
    while (waitpid(pid_b, &st_b, 0) < 0 && errno == EINTR) {
    }
    const std::string err_b = read_all_fd(b_err[0]);
    (void) close(b_err[0]);

    expect(WIFEXITED(st_b) && WEXITSTATUS(st_b) == 0, "two-siblings: sibling B exited 0");
    expect(!path_exists(file_b), "two-siblings: sibling B removed its own file");
    expect(err_b == "cuda p0 profile: ENGAGED file=" + file_b + " removed_after_init=1\n",
            "two-siblings: sibling B logged its own ENGAGED line");

    remove_tree(home);
}

#endif

int main(int argc, char ** argv) {
#if defined(__linux__)
    if (argc == 3 && std::strcmp(argv[1], "--reexec-probe") == 0) {
        return run_reexec_probe(argv, argv[2]);
    }
    if (argc == 2 && std::strcmp(argv[1], "--unset-probe") == 0) {
        return run_unset_probe(argv);
    }
    if (argc == 2 && std::strcmp(argv[1], "--noloop-probe") == 0) {
        return run_noloop_probe(argv);
    }
    if (argc == 3 && std::strcmp(argv[1], "--sigterm-probe") == 0) {
        return run_sigterm_probe(argv, argv[2]);
    }
    if (argc == 4 && std::strcmp(argv[1], "--sibling-probe") == 0) {
        return run_sibling_probe(argv, std::atoi(argv[2]), std::atoi(argv[3]));
    }
#else
    (void) argc;
    (void) argv;
#endif

    // profile JSON formatting and proc_name validation
    const std::string text = common_nv_p0_profile_json("llama-server");
    expect(text.find("\"feature\": \"procname\", \"matches\": \"llama-server\"") != std::string::npos, "rule matches the executable name");
    expect(text.find("\"settings\": [ \"0x166c5e\", 0 ]") != std::string::npos, "profile carries the stable-perf-limit setting = 0");
    expect(text.find("\"profile\": \"llamAmpereCudaP0\"") != std::string::npos && text.find("\"name\": \"llamAmpereCudaP0\"") != std::string::npos,
            "rule and profile share one name");
    expect(!text.empty() && text.front() == '{' && text.back() == '\n', "one JSON object, newline at the end");
    expect(common_nv_p0_profile_json("llama-server_v0.8+x.bin").size() > 0, "plain name characters are taken");
    expect(common_nv_p0_profile_json("").empty(), "empty name refused");
    expect(common_nv_p0_profile_json(".").empty(), "dot name refused");
    expect(common_nv_p0_profile_json("..").empty(), "dotdot name refused");
    expect(common_nv_p0_profile_json("a\"b").empty(), "quote refused");
    expect(common_nv_p0_profile_json("a\\b").empty(), "backslash refused");
    expect(common_nv_p0_profile_json("a/b").empty(), "slash refused");
    expect(common_nv_p0_profile_json("a b").empty(), "space refused");
    expect(common_nv_p0_profile_json(std::string(201, 'a')).empty(), "over-long name refused");

    // the restart's argument list = the process's own command line (unified binary: "llama", "serve", ...)
    {
        const std::string raw("llama\0serve\0-m\0a b.gguf\0\0--port\0" "8080\0", 37);
        const std::vector<std::string> args = common_nv_p0_split_cmdline(raw);
        expect(args.size() == 7, "cmdline: seven arguments, the empty one kept");
        expect(args.size() == 7 && args[0] == "llama" && args[1] == "serve" && args[3] == "a b.gguf" && args[4].empty() && args[6] == "8080",
                "cmdline: order, spaces and the empty argument survive");
        expect(common_nv_p0_split_cmdline("").empty(), "cmdline: empty image, no arguments");
        expect(common_nv_p0_split_cmdline(std::string("a\0b", 3)).size() == 2, "cmdline: a missing final NUL keeps the last argument");
    }

    // per-process filename generation and parsing
    {
        const std::string f1 = common_nv_p0_profile_filename("llama-server", 4242);
        const std::string f2 = common_nv_p0_profile_filename("llama-server", 4243);
        expect(f1 == "llamampere-cuda-p0-llama-server-4242.json", "per-process name includes exe and pid");
        expect(f1 != f2, "different pids produce distinct filenames");
        expect(common_nv_p0_profile_filename("llama-server", 0).empty(), "pid 0 refused");
        expect(common_nv_p0_profile_filename("llama-server", -7).empty(), "negative pid refused");
        expect(common_nv_p0_profile_filename("llama-server", (int64_t) std::numeric_limits<int32_t>::max() + 1).empty(), "overflow pid refused");
        expect(common_nv_p0_profile_filename("a/b", 123).empty(), "invalid exe name refused");

        int64_t pid = -1;
        expect(common_nv_p0_parse_profile_filename(f1, "llama-server", pid) && pid == 4242, "parse valid per-process filename");
        expect(common_nv_p0_parse_profile_filename("llamampere-cuda-p0-llama-1.json", "llama", pid) && pid == 1, "parse pid 1");
        expect(common_nv_p0_parse_profile_filename("llamampere-cuda-p0-llama-2147483647.json", "llama", pid) && pid == 2147483647, "parse INT32_MAX pid");
        expect(!common_nv_p0_parse_profile_filename("llamampere-cuda-p0-llama-server.json", "llama-server", pid), "legacy pid-less name not parsed as pid file");
        expect(!common_nv_p0_parse_profile_filename("llamampere-cuda-p0-llama-server-extra-4242.json", "llama-server", pid), "different hyphenated exe rejected");
        expect(!common_nv_p0_parse_profile_filename("llamampere-cuda-p0-llama-4242.json", "llama-server", pid), "other exe rejected");
        expect(!common_nv_p0_parse_profile_filename("llamampere-cuda-p0-llama-server-042.json", "llama-server", pid), "leading zero pid rejected");
        expect(!common_nv_p0_parse_profile_filename("llamampere-cuda-p0-llama-server-0.json", "llama-server", pid), "zero pid rejected");
        expect(!common_nv_p0_parse_profile_filename("llamampere-cuda-p0-llama-server--5.json", "llama-server", pid), "negative pid rejected");
        expect(!common_nv_p0_parse_profile_filename("llamampere-cuda-p0-llama-server-2147483648.json", "llama-server", pid), "overflow pid rejected");
        expect(!common_nv_p0_parse_profile_filename("llamampere-cuda-p0-llama-server-4294967297.json", "llama-server", pid), "32-bit wraparound pid rejected");
        expect(!common_nv_p0_parse_profile_filename("llamampere-cuda-p0-llama-server-12a.json", "llama-server", pid), "non-digit pid rejected");
        expect(!common_nv_p0_parse_profile_filename("llamampere-cuda-p0-llama-server-4242.tmp", "llama-server", pid), "wrong suffix rejected");
        expect(!common_nv_p0_parse_profile_filename("custom.json", "llama-server", pid), "unrelated file rejected");
    }

#if defined(__linux__)
    test_linux_stale_cleanup_predicate();
    test_linux_stale_cleanup_real_os();
    test_linux_reexec_and_after_init();
    test_linux_no_restart_loop();
    test_linux_unset_no_file();
    test_linux_unset_leftover_file();
    test_linux_pre_init_sigterm_cleanup();
    test_linux_two_siblings_independent();
#else
    // non-Linux: compile and run as no-op
    common_nv_p0_profile(nullptr);
    expect(!common_nv_p0_after_init(), "non-Linux after_init is a no-op");
    expect(common_nv_p0_cleanup_stale("/tmp", "llama-server", 1, true, true).empty(), "non-Linux stale cleanup is a no-op");
#endif

    if (failures == 0) {
        std::printf("test-nv-p0: OK\n");
    }
    return failures == 0 ? 0 : 1;
}
