#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// fork (ING-7): LLAMA_CUDA_P0_PROFILE=1 (opt-in, Linux only; unset or 0 = off).
// On an NVIDIA card a CUDA-only process runs in the driver's "stable performance" state (P2: on an RTX 3090 with
// driver 595 the memory clock sits at 9,501 instead of 9,751 MHz, -2.6%). The driver lifts that limit for processes
// named in an application profile (setting 0x166c5e = 0, the driver's own "CudaNoStablePerfLimit" profile, driver
// >= 595). With the flag set, the server writes one per-process, per-user profile file (mode 0600, atomic tmp + rename)
//   $HOME/.nv/nvidia-application-profiles-rc.d/llamampere-cuda-p0-<executable name>-<pid>.json
// and starts itself over once (keeping the same pid) so the driver library reads it. Nothing needs root; no power
// limit, clock, or fan setting is touched: the driver picks the state inside the card's existing power limit.
// The restart uses the process's ORIGINAL command line (/proc/self/cmdline), not the caller's argv: under the
// unified binary (llama serve ...) the server entry sees argv[0] = "serve". The one-restart guard env is cleared
// at entry so restarts cannot loop and router children decide for themselves.
//
// File lifetime and leftover conditions:
// - common_nv_p0_after_init() removes the process's own file right after llama_backend_init() (the driver has read
//   it by then), shrinking its lifetime from the process life to the brief startup window before CUDA init finishes.
//   Ctrl+C, SIGTERM, SIGKILL, or a crash during model load or serving cannot leave a file behind.
// - Inside that startup window, atexit and temporary SIGINT/SIGTERM handlers (unlink + restore + re-raise, restored
//   by common_nv_p0_after_init() before the server installs its own handlers) cover normal exit and signals.
// - A file can therefore be left behind only inside the startup window before common_nv_p0_after_init(), by:
//   SIGKILL, any other terminating signal that is not SIGINT/SIGTERM (SIGHUP, SIGQUIT, SIGUSR1/2, SIGALRM, ...),
//   a fatal crash, a signal between the first rename and the handler install or in the brief execv handoff before
//   main() re-arms the handler, a second signal landing inside the handler before its unlink, or any unlink error
//   other than ENOENT (EACCES, EPERM, EROFS, EIO, ...). A .tmp file can be left by a signal before the rename.
// - Per-process filenames keep sibling servers and router children independent: a process does not remove a file
//   whose pid it sees as a live process. A leftover file (or .tmp file) from a pid it sees as dead is removed only
//   by the next SERVER start of a build that contains this change (llama-server, or `llama serve`, of the same
//   executable name), with or without the env. With the env unset, a removed leftover .json file prints one log
//   line and restarts once so the driver does not keep it; a .tmp-only leftover is removed silently, with no log
//   line and no restart. Until such a server starts, every process of that executable name runs under the
//   leftover profile and does not remove it: llama-server binaries from other builds without this change (the
//   base branch, release binaries, build bundles), and the other subcommands of the unified binary (e.g. bench,
//   batched-bench, completion, perplexity, cli, fit-params, quantize), which share the executable name but never
//   run the cleanup.
// - Known gaps: a leftover whose pid was reused by a live process of the same user is kept; a live server in
//   another pid namespace sharing $HOME looks dead; kill() returning EPERM is treated as dead, so the file of a
//   live server of another user sharing $HOME (e.g. sudo -E) is removed (lost tuning for that server, not a
//   leftover); a restarted process that finds its own file present but not byte-exact (outside tampering)
//   reports it as missing and leaves that file in place.
// - With the env unset and no profile directory/files present, nothing is written or printed (three getenv, one
//   readlink, one stat when ~/.nv/nvidia-application-profiles-rc.d does not exist).
//
// Compiles to a no-op on non-Linux / Windows.
// Call common_nv_p0_profile() first in main(), before any CUDA call. Returns unless it re-executes the process.
void common_nv_p0_profile(char ** argv);

// Remove this process's profile file right after first driver/CUDA init (llama_backend_init()), restore temporary
// pre-init signal handlers, and emit the single ENGAGED log line. No-op when not engaged or non-Linux.
// Returns true if this call removed the profile file.
bool common_nv_p0_after_init();

// The argument list in a /proc/<pid>/cmdline image (NUL-terminated strings, one per argument, empty ones kept).
// Exposed for the unit test.
std::vector<std::string> common_nv_p0_split_cmdline(const std::string & raw);

// The profile file's text for one executable name; empty if the name cannot be written as a plain JSON string
// (only letters, digits, '.', '_', '+', '-' are taken). Exposed for the unit test.
std::string common_nv_p0_profile_json(const std::string & proc_name);

// Per-process profile filename: llamampere-cuda-p0-<proc_name>-<pid>.json; empty if proc_name or pid is invalid.
// Exposed for the unit test.
std::string common_nv_p0_profile_filename(const std::string & proc_name, int64_t pid);

// Parse a per-process profile filename for proc_name and extract its positive pid. Exposed for the unit test.
bool common_nv_p0_parse_profile_filename(const std::string & filename, const std::string & proc_name, int64_t & pid_out);

// Remove leftover profile files for proc_name in dir whose owner pid is dead (plus self_pid when remove_self is true,
// and the legacy pid-less filename when remove_legacy is true). is_pid_alive defaults to the OS liveness check when
// empty. Returns the full paths of removed profile files. No-op on non-Linux. Exposed for the unit test.
std::vector<std::string> common_nv_p0_cleanup_stale(
        const std::string & dir,
        const std::string & proc_name,
        int64_t self_pid,
        bool remove_self,
        bool remove_legacy,
        const std::function<bool(int64_t)> & is_pid_alive = {});
