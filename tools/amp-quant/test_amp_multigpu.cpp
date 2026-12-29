// CPU tests for the multi-GPU encode orchestration (no GPU needed):
// GPU list parsing and CUDA_VISIBLE_DEVICES mapping, one worker per GPU, LPT sharding, child argv, the process runner
// (this binary re-runs itself as mock workers), and llama-amp-quantize itself sharded on the CPU backend.
// Usage: test-amp-multigpu   (needs llama-amp-quantize next to the binary)

#include "amp_multigpu.h"
#include "amp_portability.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <csignal>
#endif

namespace fs = std::filesystem;
using strings = std::vector<std::string>;

static int g_failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_failures; } } while (0)

static std::string read_all(const fs::path & p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static void write_all(const fs::path & p, const std::string & s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << s;
}
static bool has(const std::string & hay, const std::string & needle) { return hay.find(needle) != std::string::npos; }
static bool has_arg(const strings & v, const std::string & a) { return std::find(v.begin(), v.end(), a) != v.end(); }
static std::string value_of(const strings & v, const std::string & a) {   // last one wins, as in the CLI
    std::string out;
    for (size_t i = 0; i + 1 < v.size(); ++i) {
        if (v[i] == a) out = v[i + 1];
    }
    return out;
}
static double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
static bool wait_for(const std::vector<fs::path> & files, double timeout_s) {
    const auto t0 = std::chrono::steady_clock::now();
    while (true) {
        if (std::all_of(files.begin(), files.end(), [](const fs::path & p) { return fs::exists(p); })) return true;
        if (seconds_since(t0) > timeout_s) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

// ---------------------------------------------------------------------------------------------
// mock worker: test-amp-multigpu --mock-worker <mode> <dir> <M> <R> [extra args]
// ---------------------------------------------------------------------------------------------
static int mock_worker(int argc, char ** argv) {
    if (argc < 6) return 90;
    const std::string mode = argv[2];
    const fs::path dir = argv[3];
    const int m = std::atoi(argv[4]), r = std::atoi(argv[5]);
    const auto file = [&](const std::string & stem, int i) { return dir / (stem + std::to_string(i)); };
    const auto all_files = [&](const std::string & stem) {
        std::vector<fs::path> v;
        for (int i = 0; i < m; ++i) v.push_back(file(stem, i));
        return v;
    };
    printf("mock worker %d/%d mode=%s\n", r, m, mode.c_str());

    if (mode == "report") {   // returns only once every worker has started, which needs them all running at the same time
        const char * cvd = std::getenv("CUDA_VISIBLE_DEVICES");
        const char * inherited = std::getenv("AMP_MULTIGPU_TEST_ENV");
        std::string s = std::string("cvd=") + (cvd ? cvd : "<unset>") + "\nenv=" + (inherited ? inherited : "<unset>") + "\n";
        for (int i = 6; i < argc; ++i) s += "arg=" + std::string(argv[i]) + "\n";
        write_all(file("report_", r), s);
        write_all(file("started_", r), "1");
        return wait_for(all_files("started_"), 20.0) ? 0 : 91;
    }
    if (mode == "fail1" || mode == "sleep") {
        write_all(file("started_", r), "1");
        if (mode == "fail1" && r == 1) {
            if (!wait_for(all_files("started_"), 20.0)) return 91;
            for (int i = 0; i < 50; ++i) printf("log line %d\n", i);
            return 7;
        }
        std::this_thread::sleep_for(std::chrono::seconds(15));
        write_all(file("survived_", r), "1");
        return 0;
    }
#if !defined(_WIN32)
    if (mode == "stubborn") {   // ignores SIGTERM: only SIGKILL ends it
        if (r == 0) std::signal(SIGTERM, SIG_IGN);
        write_all(file("started_", r), "1");
        if (r == 1) return wait_for(all_files("started_"), 20.0) ? 9 : 91;
        std::this_thread::sleep_for(std::chrono::seconds(15));
        write_all(file("survived_", r), "1");
        return 0;
    }
#endif
    if (mode == "shards") {   // two shards per worker; worker 1 fails after its first one while the file "fail" exists
        const std::string run = argc > 6 ? argv[6] : "";
        for (int k = 0; k < 2; ++k) {
            const int id = r + k * m;
            if (fs::exists(file("shard_", id))) {
                printf("reused shard %d\n", id);
                continue;
            }
            if (r == 1 && k == 1 && fs::exists(dir / "fail")) {
                for (int i = 0; i < m * 2; ++i) {
                    if (i != id && !wait_for({ file("shard_", i) }, 20.0)) return 91;
                }
                return 5;
            }
            const fs::path tmp = file("tmp_", id);
            write_all(tmp, run + ":" + std::to_string(id) + "\n");
            fs::rename(tmp, file("shard_", id));
        }
        return 0;
    }
    if (mode == "assemble") {
        std::string out;
        for (int i = 0; i < m * 2; ++i) {
            if (!fs::exists(file("shard_", i))) return 6;
            out += read_all(file("shard_", i));
        }
        write_all(dir / "assembled", out);
        return 0;
    }
    return 92;
}

static std::vector<amp::WorkerJob> mock_jobs(const std::string & mode, const fs::path & dir, const strings & gpus, const strings & extra = {}) {
    std::vector<amp::WorkerJob> jobs;
    for (size_t r = 0; r < gpus.size(); ++r) {
        amp::WorkerJob j;
        j.gpu_token = j.label = gpus[r];
        j.args = { "--mock-worker", mode, dir.string(), std::to_string(gpus.size()), std::to_string(r) };
        j.args.insert(j.args.end(), extra.begin(), extra.end());
        jobs.push_back(j);
    }
    return jobs;
}

// ---------------------------------------------------------------------------------------------
// GPU selection
// ---------------------------------------------------------------------------------------------
static void check_unique(const amp::GpuSelection & s) {
    CHECK(std::set<std::string>(s.resolved_gpu_tokens.begin(), s.resolved_gpu_tokens.end()).size() == s.resolved_gpu_tokens.size(), "resolved GPUs are unique");
    CHECK(s.display_labels.size() == s.resolved_gpu_tokens.size(), "one label per GPU");
    CHECK(s.ok == s.error.empty(), "an error message exactly when the selection failed");
}

static void expect_gpus(const char * what, const amp::GpuSelection & s, const strings & want, size_t n_warnings) {
    check_unique(s);
    CHECK(s.ok, (std::string(what) + ": " + s.error).c_str());
    CHECK(s.resolved_gpu_tokens == want, (std::string(what) + ": got " + amp::join_gpu_tokens(s.resolved_gpu_tokens)).c_str());
    CHECK(s.warnings.size() == n_warnings, (std::string(what) + ": warning count").c_str());
}

static void expect_error(const char * what, const amp::GpuSelection & s, const char * needle) {
    check_unique(s);
    CHECK(!s.ok && has(s.error, needle), (std::string(what) + ": got '" + s.error + "'").c_str());
    CHECK(s.resolved_gpu_tokens.empty(), (std::string(what) + ": no GPU is returned with an error").c_str());
}

static void test_gpu_lists() {
    const auto sel = [](const char * spec, int n) { return amp::resolve_gpu_selection(spec, false, nullptr, n); };
    expect_gpus("list",        sel("0,1,2,3", 4),     { "0", "1", "2", "3" }, 0);
    expect_gpus("whitespace",  sel(" 0 , 2 , 1 ", 4), { "0", "2", "1" }, 0);
    expect_gpus("auto",        sel("auto", 3),        { "0", "1", "2" }, 0);
    expect_gpus("all",         sel("all", 2),         { "0", "1" }, 0);
    expect_gpus("AUTO",        sel("AUTO", 1),        { "0" }, 0);
    expect_gpus("unknown count accepts a list", sel("0,5", -1), { "0", "5" }, 0);
    expect_gpus("--auto-multi-gpu",             amp::resolve_gpu_selection("", true, nullptr, 2), { "0", "1" }, 0);
    expect_gpus("a list wins over --auto-multi-gpu", amp::resolve_gpu_selection("1", true, nullptr, 2), { "1" }, 0);

    expect_error("empty",          sel("", 4),       "needs a GPU list");
    expect_error("blank",          sel("  ", 4),     "needs a GPU list");
    expect_error("trailing comma", sel("0,1,", 4),   "empty entry");
    expect_error("double comma",   sel("0,,1", 4),   "empty entry");
    expect_error("negative",       sel("-1", 4),     "invalid GPU '-1'");
    expect_error("word",           sel("foo", 4),    "invalid GPU 'foo'");
    expect_error("hex",            sel("0x1", 4),    "invalid GPU '0x1'");
    expect_error("trailing junk",  sel("0a", 4),     "invalid GPU '0a'");
    expect_error("overflow",       sel("99999999999", 4), "invalid GPU");
    expect_error("auto in a list", sel("0,auto", 4), "invalid GPU 'auto'");
    expect_error("out of range",   sel("0,4", 4),    "out of range");
    expect_error("no GPU, list",   sel("0", 0),      "no CUDA GPUs are available");
    expect_error("no GPU, auto",   sel("auto", 0),   "no CUDA GPUs are available");
    expect_error("unknown count, auto", sel("auto", -1), "could not detect");
    expect_error("UUID without a parent list", sel("GPU-aaa", 4), "use GPU indices");
}

static void test_parent_visible_devices() {
    const auto sel = [](const char * spec, const char * parent) { return amp::resolve_gpu_selection(spec, false, parent, -1); };
    expect_gpus("numeric auto",     sel("auto", "2,3"),  { "2", "3" }, 0);
    expect_gpus("numeric explicit", sel("0,1", "2,3"),   { "2", "3" }, 0);
    expect_gpus("numeric reorder",  sel("1,0", " 2 , 3 "), { "3", "2" }, 0);
    CHECK(has(sel("1", "2,3").display_labels[0], "3 (index 1"), "a mapped GPU names both numbers");
    expect_error("numeric out of range", sel("2", "2,3"), "out of range");

    expect_gpus("UUID auto",     sel("auto", "GPU-aaa,GPU-bbb"),    { "GPU-aaa", "GPU-bbb" }, 0);
    expect_gpus("UUID explicit", sel("0,1", "GPU-aaa,GPU-bbb"),     { "GPU-aaa", "GPU-bbb" }, 0);
    expect_gpus("UUID direct",   sel("GPU-bbb", "GPU-aaa,GPU-bbb"), { "GPU-bbb" }, 0);
    expect_gpus("UUID direct and by index", sel("GPU-bbb,1", "GPU-aaa,GPU-bbb"), { "GPU-bbb" }, 1);
    expect_error("unknown UUID", sel("GPU-ccc", "GPU-aaa,GPU-bbb"), "is not in CUDA_VISIBLE_DEVICES");

    for (const char * none : { "", "  ", "-1", "NoDevFiles" }) {
        expect_error("no visible GPU, auto", sel("auto", none), "exposes no GPU");
        expect_error("no visible GPU, list", sel("0", none), "exposes no GPU");
    }
    expect_gpus("CUDA stops at an invalid entry", sel("auto", "0,-1,1"), { "0" }, 1);
}

static void test_one_worker_per_gpu() {
    const auto sel = [](const char * spec, const char * parent) { return amp::resolve_gpu_selection(spec, false, parent, 4); };
    expect_gpus("0,1,0",       sel("0,1,0", nullptr),  { "0", "1" }, 1);
    expect_gpus("2,2,2",       sel("2,2,2", nullptr),  { "2" }, 2);
    expect_gpus("0,00",        sel("0,00", nullptr),   { "0" }, 1);
    expect_gpus("parent 3,3",  sel("auto", "3,3"),     { "3" }, 1);
    expect_gpus("parent 3,3 by index", sel("0,1", "3,3"), { "3" }, 1);
    CHECK(has(sel("0,1,0", nullptr).warnings[0], "duplicate GPU '0' ignored"), "the warning names the GPU");
}

// ---------------------------------------------------------------------------------------------
// LPT
// ---------------------------------------------------------------------------------------------
static void test_lpt() {
    CHECK(amp::assign_shards_lpt({}, 4).empty(), "no items");
    CHECK(amp::assign_shards_lpt({ 5, 1, 9 }, 1) == std::vector<int>({ 0, 0, 0 }), "one worker gets everything");
    CHECK(amp::assign_shards_lpt({ 7, 7, 7 }, 8) == std::vector<int>({ 0, 1, 2 }), "fewer items than workers; ties go by index");
    CHECK(amp::assign_shards_lpt({ 4, 4, 4, 4 }, 2) == std::vector<int>({ 0, 1, 0, 1 }), "equal costs alternate");
    CHECK(amp::assign_shards_lpt({ 1, 10, 6, 5 }, 2) == std::vector<int>({ 0, 0, 1, 1 }), "largest first, then the least-loaded worker");

    std::mt19937 rng(7u);
    std::vector<uint64_t> costs;
    for (int i = 0; i < 400; ++i) costs.push_back(1000u + rng() % 100000u);
    uint64_t total = 0, largest = 0;
    for (uint64_t c : costs) { total += c; largest = std::max(largest, c); }
    for (int n : { 2, 4, 8 }) {
        const std::vector<int> a = amp::assign_shards_lpt(costs, n);
        CHECK(a == amp::assign_shards_lpt(costs, n), "deterministic");
        std::vector<uint64_t> load((size_t) n, 0u);
        for (size_t i = 0; i < a.size(); ++i) {
            CHECK(a[i] >= 0 && a[i] < n, "worker index in range");
            load[(size_t) a[i]] += costs[i];
        }
        const uint64_t hi = *std::max_element(load.begin(), load.end()), lo = *std::min_element(load.begin(), load.end());
        CHECK(hi - lo <= largest, "loads differ by at most one item");
        CHECK((double) hi <= 1.02 * (double) total / n, "the longest worker is within 2% of an even split");
    }
}

// ---------------------------------------------------------------------------------------------
// argv
// ---------------------------------------------------------------------------------------------
static void test_argv() {
    const strings user = { "-m", "in.gguf", "--gpus", "0,1", "--auto-multi-gpu", "--gpus=0,1", "--cal", "a.ampcal", "--cal", "b.ampcal", "--no-resume", "--kl-polish", "--yaqa",
                           "--m5-report", "r.tsv", "--manifest-out", "m.json", "--dump-plan", "p.txt", "--work-dir", "old", "--bpw", "4.6", "-o", "out dir/out.gguf" };
    const strings w = amp::build_worker_argv(user, "wd", "merged.ampcal", "f.ampyaqa", 4, 2, 6);
    const strings a = amp::build_assemble_argv(user, "wd", "merged.ampcal", "f.ampyaqa");
    const strings y = amp::build_yaqa_prepass_argv(user, "wd", "merged.ampcal", "f.ampyaqa");
    for (const strings * v : { &w, &a, &y }) {
        CHECK(!has_arg(*v, "--gpus") && !has_arg(*v, "--gpus=0,1") && !has_arg(*v, "--auto-multi-gpu") && !has_arg(*v, "0,1"), "GPU flags are stripped");
        CHECK(value_of(*v, "--work-dir") == "wd" && !has_arg(*v, "old"), "the resolved work dir replaces the user's");
        CHECK(value_of(*v, "--cal") == "merged.ampcal" && !has_arg(*v, "a.ampcal") && !has_arg(*v, "b.ampcal"), "the merged calibration replaces the parts");
        CHECK(value_of(*v, "-m") == "in.gguf" && value_of(*v, "--bpw") == "4.6", "other options are kept");
    }
    for (const strings * v : { &w, &y }) {
        for (const char * f : { "--m5-report", "r.tsv", "--manifest-out", "m.json", "--dump-plan", "p.txt", "--kl-polish" }) {
            CHECK(!has_arg(*v, f), "assembling-pass options are stripped from workers and the YAQA pass");
        }
        CHECK(has_arg(*v, "--no-resume"), "--no-resume reaches the passes that compute");
    }
    CHECK(value_of(a, "--m5-report") == "r.tsv" && value_of(a, "--manifest-out") == "m.json" && value_of(a, "--dump-plan") == "p.txt" && has_arg(a, "--kl-polish"),
          "the assembling pass keeps report, manifest, plan and polish");
    CHECK(!has_arg(a, "--no-resume") && !has_arg(a, "--shard-worker"), "the assembling pass resumes from the shards");
    CHECK(value_of(a, "-o") == "out dir/out.gguf" && value_of(a, "--yaqa-file") == "f.ampyaqa", "the assembling pass keeps -o and reads the shared factors");
    CHECK(w.size() > 3 && strings(w.end() - 3, w.end()) == strings({ "--shard-worker", "4", "2" }), "worker M R");
    CHECK(value_of(w, "--threads") == "6" && value_of(w, "--yaqa-file") == "f.ampyaqa", "threads are divided, factors are shared");
    CHECK(!has_arg(y, "-o") && !has_arg(y, "out dir/out.gguf") && value_of(y, "--yaqa-only") == "f.ampyaqa" && !has_arg(y, "--yaqa-file"), "the YAQA pass writes only the factor file");

    const strings t = amp::build_worker_argv({ "-m", "in.gguf", "-t", "12", "--cal", "a.ampcal", "--yaqa-file", "u.ampyaqa" }, "wd", "", "", 2, 0, 6);
    CHECK(!has_arg(t, "--threads") && value_of(t, "-t") == "12", "an explicit -t is not divided");
    CHECK(value_of(t, "--cal") == "a.ampcal" && value_of(t, "--yaqa-file") == "u.ampyaqa", "the user's own files are kept without an override");
    CHECK(!has_arg(amp::build_worker_argv({ "--threads", "3" }, "wd", "", "", 2, 0, 6), "6"), "an explicit --threads is not divided");
}

static void test_windows_quoting() {
    CHECK(amp::quote_windows_arg(L"plain") == L"plain", "plain");
    CHECK(amp::quote_windows_arg(L"") == L"\"\"", "empty");
    CHECK(amp::quote_windows_arg(L"C:\\a b\\") == L"\"C:\\a b\\\\\"", "a trailing backslash is doubled before the closing quote");
    CHECK(amp::quote_windows_arg(L"a\"b") == L"\"a\\\"b\"", "quote");
    CHECK(amp::quote_windows_arg(L"a\\\"b") == L"\"a\\\\\\\"b\"", "backslash before a quote");
    CHECK(amp::quote_windows_arg(L"C:\\a\\b") == L"C:\\a\\b", "a path without spaces is unchanged");
}

// ---------------------------------------------------------------------------------------------
// process runner
// ---------------------------------------------------------------------------------------------
static amp::WorkerRunOptions run_opts(const fs::path & self, const fs::path & dir) {
    amp::WorkerRunOptions o;
    o.exe     = self;
    o.log_dir = dir;
    return o;
}

static void set_env(const char * k, const char * v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static void test_runner_success(const fs::path & self, const fs::path & dir) {
    fs::create_directories(dir);
    set_env("AMP_MULTIGPU_TEST_ENV", "inherited");
    const strings gpus = { "0", "1", "GPU-ab:c" };
    const strings extra = { "two words", "quote\"d", "back\\slash \\", "" };
    amp::WorkerRunOptions o = run_opts(self, dir);
    amp::WorkerRunResult res = amp::run_multigpu_workers(mock_jobs("report", dir, gpus, extra), o);
    CHECK(res.exit_code == 0 && !res.interrupted && res.failed_worker == -1, "three parallel workers succeed");
    CHECK(res.worker_exit_codes == std::vector<int>({ 0, 0, 0 }), "every worker exits 0");
    for (size_t r = 0; r < gpus.size(); ++r) {
        std::string want = "cvd=" + gpus[r] + "\nenv=inherited\n";
        for (const std::string & e : extra) want += "arg=" + e + "\n";
        CHECK(read_all(dir / ("report_" + std::to_string(r))) == want, "a worker sees its own GPU, the parent environment and unchanged arguments");
        CHECK(!fs::exists(amp::worker_log_path(dir, (int) r, gpus[r])), "logs of a clean run are removed");
    }
    o.keep_logs = true;
    res = amp::run_multigpu_workers(mock_jobs("report", dir, gpus), o);
    CHECK(res.exit_code == 0 && has(read_all(dir / "multigpu_worker_2_gpu_GPU-ab_c.log"), "mock worker 2/3"), "keep_logs keeps the worker output under a safe file name");

    CHECK(amp::run_multigpu_workers(mock_jobs("report", dir, { "0", "1", "0" }), o).exit_code != 0, "two workers on one GPU are refused");
    CHECK(amp::run_multigpu_workers({}, o).exit_code != 0, "an empty job list is an error");
    o.exe = dir / "no-such-binary";
    CHECK(amp::run_multigpu_workers(mock_jobs("report", dir, gpus), o).exit_code != 0, "a missing binary is an error");
}

static void test_runner_failure(const fs::path & self, const fs::path & dir) {
    fs::create_directories(dir);
    auto t0 = std::chrono::steady_clock::now();
    amp::WorkerRunResult res = amp::run_multigpu_workers(mock_jobs("fail1", dir, { "0", "1", "2" }), run_opts(self, dir));
    CHECK(seconds_since(t0) < 5.0, "a failure does not wait for the other workers");
    CHECK(res.exit_code == 7 && res.failed_worker == 1 && !res.interrupted, "the failing worker and its exit code are reported");
    CHECK(res.worker_exit_codes.size() == 3 && res.worker_exit_codes[0] != 0 && res.worker_exit_codes[1] == 7 && res.worker_exit_codes[2] != 0, "the other workers were stopped");
    CHECK(!fs::exists(dir / "survived_0") && !fs::exists(dir / "survived_2"), "no stopped worker ran on");
    CHECK(has(read_all(amp::worker_log_path(dir, 1, "1")), "log line 49"), "logs of a failed run are kept");

#if !defined(_WIN32)
    const fs::path sdir = dir / "stubborn";
    fs::create_directories(sdir);
    amp::WorkerRunOptions o = run_opts(self, sdir);
    o.term_grace_ms = 300;
    t0 = std::chrono::steady_clock::now();
    res = amp::run_multigpu_workers(mock_jobs("stubborn", sdir, { "0", "1" }), o);
    CHECK(seconds_since(t0) < 5.0 && res.exit_code == 9, "a worker that ignores SIGTERM does not block the shutdown");
    CHECK(res.worker_exit_codes.size() == 2 && res.worker_exit_codes[0] == 128 + SIGKILL, "it is ended with SIGKILL");

    const fs::path cdir = dir / "cancel";
    fs::create_directories(cdir);
    std::thread killer([&]() {
        if (wait_for({ cdir / "started_0", cdir / "started_1" }, 10.0)) ::kill(::getpid(), SIGTERM);
    });
    t0 = std::chrono::steady_clock::now();
    res = amp::run_multigpu_workers(mock_jobs("sleep", cdir, { "0", "1" }), run_opts(self, cdir));
    killer.join();
    CHECK(seconds_since(t0) < 5.0 && res.interrupted && res.exit_code == 128 + SIGTERM && res.failed_worker == -1, "SIGTERM stops the run and is reported as an interruption");
    CHECK(res.worker_exit_codes == std::vector<int>({ 128 + SIGTERM, 128 + SIGTERM }), "both workers were stopped");
#endif
}

static void test_runner_resume(const fs::path & self, const fs::path & dir) {
    fs::create_directories(dir);
    write_all(dir / "fail", "1");
    const strings gpus = { "0", "1", "2" };
    const strings assemble = { "--mock-worker", "assemble", dir.string(), "3", "0" };
    amp::WorkerRunOptions o = run_opts(self, dir);
    o.keep_logs = true;
    CHECK(amp::run_multigpu_workers(mock_jobs("shards", dir, gpus, { "run1" }), o).exit_code == 5, "the first run fails");
    for (int i : { 0, 1, 2, 3, 5 }) CHECK(read_all(dir / ("shard_" + std::to_string(i))) == "run1:" + std::to_string(i) + "\n", "finished shards survive the failure");
    CHECK(!fs::exists(dir / "shard_4"), "the failed shard is missing");
    CHECK(amp::run_single_child(self, assemble, nullptr) == 6, "assembling without a shard fails and its exit code comes back");

    fs::remove(dir / "fail");
    CHECK(amp::run_multigpu_workers(mock_jobs("shards", dir, gpus, { "run2" }), o).exit_code == 0, "the retry succeeds");
    CHECK(amp::run_single_child(self, assemble, nullptr) == 0, "the assembling pass succeeds");
    CHECK(read_all(dir / "assembled") == "run1:0\nrun1:1\nrun1:2\nrun1:3\nrun2:4\nrun1:5\n", "only the missing shard was made again");
}

// ---------------------------------------------------------------------------------------------
// llama-amp-quantize
// ---------------------------------------------------------------------------------------------
static int run_cli(const fs::path & exe, const std::string & args, const fs::path & log, std::string & out) {
    std::string cmd = "\"" + exe.string() + "\" " + args + " > \"" + log.string() + "\" 2>&1";
#if defined(_WIN32)
    cmd = "\"" + cmd + "\"";
#endif
    const int rc = std::system(cmd.c_str());
    out = read_all(log);
    return rc;
}

static void test_cli_validation(const fs::path & q_exe, const fs::path & dir) {
    fs::create_directories(dir);
    amp::set_cuda_visible_devices("-1");   // same result with and without a GPU in the machine
    const std::string base = "-m missing.gguf -o \"" + (dir / "out.gguf").string() + "\" --draft-encode ";
    const struct { const char * args; const char * needle; } cases[] = {
        { "--gpus -1",                                       "invalid GPU '-1'" },
        { "--gpus abc",                                      "invalid GPU 'abc'" },
        { "--gpus=0,,1",                                     "empty entry" },
        { "--gpus",                                          "needs a GPU list" },
        { "--gpus 0,1 --cpu-only",                           "cannot be combined with --cpu-only" },
        { "--gpus 0,1 --shard-worker 2 0",                   "cannot be combined with --shard-worker" },
        { "--gpus 0,1 --moe-bucket-auto",                    "cannot be combined with --moe-bucket-auto" },
        { "--gpus 0,1 --moe-bucket-split 0.5",               "cannot be combined with --moe-bucket-split" },
        { "--auto-multi-gpu --check-release x.gguf",         "cannot be combined with --check-release" },
        { "--auto-multi-gpu --tui",                          "cannot be combined with --tui" },
        { "--gpus 0,1",                                      "Run llama-amp-cal once first" },
        { "--gpus 0,1 --cal x.ampcal",                       "exposes no GPU" },
        { "--auto-multi-gpu --no-cal --allow-unweighted",    "exposes no GPU" },
    };
    for (const auto & c : cases) {
        std::string out;
        const int rc = run_cli(q_exe, base + c.args, dir / "cli.log", out);
        CHECK(rc != 0, (std::string("must fail: ") + c.args).c_str());
        CHECK(has(out, c.needle), (std::string(c.args) + ": expected '" + c.needle + "', got: " + out).c_str());
    }
    CHECK(!fs::exists(dir / "out.gguf") && !fs::exists(dir / "out.gguf.work"), "a refused run writes nothing");
}

static void make_tiny_model(const fs::path & path) {
    ggml_context * ctx = ggml_init({ 32u * 1024u * 1024u, nullptr, false });
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.block_count", 2u);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", 4u);
    gguf_set_val_u32(g, "llama.attention.key_length", 128u);
    amp::PortableRng rng(2026u);
    const auto add = [&](const std::string & name, int64_t k, int64_t m) {
        ggml_tensor * t = m == 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
        ggml_set_name(t, name.c_str());
        float * p = (float *) t->data;
        for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = m == 1 ? 1.0f : 0.05f * rng.next_normal_f32();
        gguf_add_tensor(g, t);
    };
    add("token_embd.weight", 512, 64);
    add("output_norm.weight", 512, 1);
    add("output.weight", 512, 64);
    for (int l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add(p + "attn_norm.weight", 512, 1);
        add(p + "ffn_gate.weight", 512, 64);
        add(p + "ffn_up.weight",   512, 64);
        add(p + "ffn_down.weight", 512, 64);
    }
    gguf_write_to_file(g, path.string().c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
}

// The real encoder through the same argv builders and runner as --gpus, on the CPU backend.
static void test_sharded_encode(const fs::path & q_exe, const fs::path & dir) {
    fs::create_directories(dir);
    const fs::path model = dir / "tiny.gguf", ref = dir / "ref.gguf", out = dir / "out.gguf", work = dir / "shared work";
    make_tiny_model(model);
    set_env("AMP_AIT5V_KEEP", "32");   // narrow trellis beam: the full one takes minutes on a CPU
    const strings common = { "-m", model.string(), "--no-cal", "--allow-unweighted", "--draft-encode", "--quality", "fast", "--smoke-tokens", "0", "--cpu-only", "--bpw", "4.0" };
    strings ref_args = common, args = common;
    ref_args.insert(ref_args.end(), { "-o", ref.string() });
    args.insert(args.end(), { "-o", out.string(), "--gpus", "0,1", "--no-resume" });
    CHECK(amp::run_single_child(q_exe, ref_args, nullptr) == 0, "single-process reference encode");

    std::vector<amp::WorkerJob> jobs(2);
    for (int r = 0; r < 2; ++r) {
        jobs[(size_t) r].gpu_token = jobs[(size_t) r].label = std::to_string(r);
        jobs[(size_t) r].args = amp::build_worker_argv(args, work.string(), "", "", 2, r, 1);
    }
    CHECK(amp::run_multigpu_workers(jobs, run_opts(q_exe, work)).exit_code == 0, "two shard workers in one work dir");
    CHECK(!fs::exists(out), "workers write no output file");
    size_t n_shards = 0, n_locks = 0;
    for (const auto & e : fs::recursive_directory_iterator(work)) {
        n_shards += e.path().extension() == ".shard";
        n_locks  += e.path().extension() == ".lock";
    }
    CHECK(n_shards > 1 && n_locks == 0, "workers leave shards and no lock files");

    strings assemble = amp::build_assemble_argv(args, work.string(), "", "");
    const fs::path manifest = dir / "manifest.json";
    assemble.insert(assemble.end(), { "--manifest-out", manifest.string() });
    CHECK(amp::run_single_child(q_exe, assemble, nullptr) == 0, "assembling pass");
    const std::string a = read_all(ref), b = read_all(out);
    CHECK(!a.empty() && a == b, "the sharded encode is byte-identical to the single-process encode");
    CHECK(has(read_all(manifest), "\"resumed_tensors\": " + std::to_string(n_shards)), "the assembling pass reused every shard, also after --no-resume");
    CHECK(fs::is_empty(work), "the assembling pass cleans the work dir");
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "--mock-worker") return mock_worker(argc, argv);

    std::error_code ec;
    const fs::path self = amp::amp_self_executable_path(ec);
    if (ec) {
        fprintf(stderr, "cannot find the path of this executable\n");
        return 1;
    }
    fs::path q_exe = self.parent_path() / "llama-amp-quantize";
#if defined(_WIN32)
    q_exe += ".exe";
#endif
    const fs::path work = amp::make_unique_tmp_path(fs::temp_directory_path() / "test-amp-multigpu");
    fs::create_directories(work);

    test_gpu_lists();
    test_parent_visible_devices();
    test_one_worker_per_gpu();
    test_lpt();
    test_argv();
    test_windows_quoting();
    test_runner_success(self, work / "ok");
    test_runner_failure(self, work / "fail");
    test_runner_resume(self, work / "resume");
    if (fs::exists(q_exe)) {
        test_cli_validation(q_exe, work / "cli");
        test_sharded_encode(q_exe, work / "encode");
    } else {
        CHECK(false, "llama-amp-quantize is not next to this test");
    }

    if (g_failures == 0) {
        fs::remove_all(work, ec);
        printf("test-amp-multigpu: all tests passed\n");
        return 0;
    }
    fprintf(stderr, "test-amp-multigpu: %d check(s) failed, files kept in '%s'\n", g_failures, work.string().c_str());
    return 1;
}
