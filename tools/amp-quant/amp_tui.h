#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace amp {

struct AmpTuiModelInfo {
    bool        ok              = false;
    std::string path;
    std::string arch;
    uint32_t    n_layers        = 0;
    uint32_t    n_experts       = 0;
    uint64_t    n_params        = 0;
    uint64_t    file_bytes      = 0;
    bool        has_native_fp4  = false;
    std::string dtype_summary;  // e.g. "bf16 (290 tensors)" or "nvfp4 (144) + q8_0 (96)"
    std::string error_msg;
};

struct AmpTuiHardwareInfo {
    uint32_t    n_gpus         = 0;
    uint64_t    total_vram_mib = 0;
    uint64_t    free_vram_mib  = 0;
    uint64_t    avail_ram_mib  = 0;
    std::string gpu_summary;
};

enum AmpTuiCalMode {
    AMP_TUI_CAL_SELFGEN = 0, // Built-in 40/25/20/15 + 10% @ 100K + on-policy --self-gen (Recommended)
    AMP_TUI_CAL_BUILTIN = 1, // Built-in 40/25/20/15 + 10% @ 100K fallback corpus (Fastest)
    AMP_TUI_CAL_AMPCAL  = 2, // Reuse existing .ampcal file
    AMP_TUI_CAL_CUSTOM  = 3, // Custom text corpus file
};

struct AmpTuiConfig {
    std::string   model_path;
    std::string   out_path;
    std::string   cal_path;
    std::string   calib_file;
    int           preset_idx        = 0;       // 0=24G HQ, 1=24G 1M, 2=16G, 3=12G, 4=10G, 5=8G, 6=Custom bpw
    uint64_t      vram_mib          = 24576;
    uint32_t      target_ctx        = 262144;
    double        target_bpw        = 4.0;
    bool          headed            = true;
    AmpTuiCalMode cal_mode          = AMP_TUI_CAL_SELFGEN;
    int64_t       cal_tokens        = 1048576;
    int64_t       self_gen_tokens   = 8192;
    bool          enable_deep_100k  = true;
    bool          enable_yaqa       = true;
    bool          enable_kl_polish  = true;
    bool          preserve_fp4      = false;
    std::string   quality           = "standard";
    int32_t       ngl               = -1;      // -1 = auto full-VRAM vs partial offload
    bool          cpu_only          = false;
};

// Returns true if both stdin and stdout are connected to an interactive terminal.
bool amp_tui_is_interactive_tty();

// Inspect GGUF header metadata (zero weight allocation) for instant wizard model card display.
AmpTuiModelInfo amp_tui_inspect_model(const std::string & model_path);

// Detect visible GPUs (VRAM) and host RAM for auto full-VRAM vs partial-offload recommendation.
AmpTuiHardwareInfo amp_tui_detect_hardware();

// Apply one of the 7 standard card/size presets (0..6) to cfg.
void amp_tui_apply_preset(AmpTuiConfig & cfg, int preset_idx);

// Render the exact copy-pasteable CLI command corresponding to cfg.
std::string amp_tui_build_cli_command(const std::string & prog, const AmpTuiConfig & cfg);

// Render a single-line ANSI progress bar with percentage, elapsed time, and ETA.
std::string amp_tui_render_progress_bar(
        const std::string & stage,
        double fraction,
        double elapsed_sec,
        const std::string & detail);

// Print live stage progress update (ANSI carriage return on TTY, clean line on redirected logs).
void amp_tui_print_progress(
        const std::string & stage,
        double fraction,
        double elapsed_sec,
        const std::string & detail);

// Run the zero-dependency 4-step cross-platform interactive wizard. Returns true if user confirmed launch.
bool amp_tui_run_wizard(const std::string & prog, AmpTuiConfig & cfg_io);

} // namespace amp
