#pragma once

// Multi-GPU encode orchestration: GPU selection, LPT tensor sharding, child argv construction and a process-group runner.
// One worker process is started per physical GPU; each sees only its own GPU through CUDA_VISIBLE_DEVICES.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace amp {

// ---- GPU selection ----

struct GpuSelection {
    bool                     ok = false;
    std::string              error;
    std::vector<std::string> warnings;
    std::vector<std::string> resolved_gpu_tokens; // CUDA_VISIBLE_DEVICES value of each worker, unique, in first-seen order
    std::vector<std::string> display_labels;      // one per token
};

// Splits a --gpus value. "auto" / "all" (any case) set is_auto; otherwise tokens receives canonical GPU indices or GPU- / MIG- UUIDs.
bool parse_gpu_spec(const std::string & spec, bool & is_auto, std::vector<std::string> & tokens, std::string & error);

// parent_cuda_visible_devices: nullptr when the variable is unset. detected_cuda_count: < 0 when unknown.
// An explicit spec wins over auto_multi_gpu. With a parent list, indices are positions in that list, as CUDA itself numbers them.
GpuSelection resolve_gpu_selection(
        const std::string & spec,
        bool                auto_multi_gpu,
        const char        * parent_cuda_visible_devices,
        int                 detected_cuda_count);

std::string join_gpu_tokens(const std::vector<std::string> & tokens);

// Number of CUDA devices visible to this process, 0 without a device or a CUDA build. No context is created, but the driver reads
// CUDA_VISIBLE_DEVICES on this call and ignores later changes, so a process that still has to pin itself must use the isolated variant.
int detect_cuda_device_count();

// Same count, taken in a short-lived child (exe --internal-cuda-device-count) so the calling process stays free of CUDA state.
// cuda_visible_devices: value for the child, nullptr to inherit. Returns -1 when the child could not report a count.
int detect_cuda_device_count_isolated(const std::filesystem::path & exe, const std::string * cuda_visible_devices);

// main() of an executable used with detect_cuda_device_count_isolated returns this for the flag above.
extern const char * const CUDA_DEVICE_COUNT_FLAG;
int cuda_device_count_exit_code();

bool set_cuda_visible_devices(const std::string & value);

// ---- tensor sharding ----

// Longest-Processing-Time-first: items by descending cost (ties by index) go to the least-loaded worker (ties to the lowest worker).
std::vector<int> assign_shards_lpt(const std::vector<uint64_t> & costs, int n_workers);

// ---- child argv (all take the user's argv without argv[0]) ----

// Empty cal_path / yaqa_path keep the user's own flags. worker_threads applies only without a user -t / --threads.
std::vector<std::string> build_worker_argv(
        const std::vector<std::string> & user_args,
        const std::string              & work_dir,
        const std::string              & cal_path,
        const std::string              & yaqa_path,
        int                              worker_m,
        int                              worker_r,
        int                              worker_threads);

std::vector<std::string> build_assemble_argv(
        const std::vector<std::string> & user_args,
        const std::string              & work_dir,
        const std::string              & cal_path,
        const std::string              & yaqa_path);

std::vector<std::string> build_yaqa_prepass_argv(
        const std::vector<std::string> & user_args,
        const std::string              & work_dir,
        const std::string              & cal_path,
        const std::string              & yaqa_out_path);

// ---- process runner ----

// Quotes one argument so that the MSVC runtime of the child parses it back unchanged.
std::wstring quote_windows_arg(const std::wstring & arg);

struct WorkerJob {
    std::string              gpu_token; // CUDA_VISIBLE_DEVICES of the child
    std::string              label;
    std::vector<std::string> args;      // argv[1..]
};

struct WorkerRunOptions {
    std::filesystem::path exe;
    std::filesystem::path log_dir;
    bool                  keep_logs     = false; // logs of a failed or interrupted run are always kept
    int                   term_grace_ms = 3000;  // POSIX: time between SIGTERM and SIGKILL
    size_t                tail_lines    = 30;
};

struct WorkerRunResult {
    int              exit_code     = 1;     // 0 only if every worker exited 0
    bool             interrupted   = false;
    int              failed_worker = -1;    // first worker that failed on its own
    std::string      error;
    std::vector<int> worker_exit_codes;     // 128 + signal for a POSIX child ended by a signal, -1 if never started
};

std::filesystem::path worker_log_path(const std::filesystem::path & log_dir, int worker, const std::string & gpu_token);

// Runs all jobs in parallel. The first failure, Ctrl-C or SIGTERM stops every other worker; no child outlives the call.
WorkerRunResult run_multigpu_workers(const std::vector<WorkerJob> & jobs, const WorkerRunOptions & opts);

// Runs one child on the caller's stdout / stderr and returns its exit code (128 + signal when interrupted).
// cuda_visible_devices: nullptr to inherit.
int run_single_child(const std::filesystem::path & exe, const std::vector<std::string> & args, const std::string * cuda_visible_devices);

} // namespace amp
