#include "amp_tui.h"
#include "amp_cal_engine.h"
#include "amp_mckp_alloc.h"
#include "amp_portability.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <sstream>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#ifndef ENABLE_VIRTUAL_TERMINAL_PROCESSING
#define ENABLE_VIRTUAL_TERMINAL_PROCESSING 0x0004
#endif
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace amp {

namespace {

static void enable_vt_console_once() {
#if defined(_WIN32)
    static bool done = false;
    if (done) return;
    done = true;
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    if (hOut != INVALID_HANDLE_VALUE) {
        DWORD mode = 0;
        if (GetConsoleMode(hOut, &mode)) {
            SetConsoleMode(hOut, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        }
    }
#endif
}

static std::string shell_quote(const std::string & s) {
    if (s.empty()) return "\"\"";
    bool need = false;
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '"' || c == '\'' || c == '(' || c == ')') { need = true; break; }
    }
    if (!need) return s;
    return "\"" + s + "\"";
}

static std::string fmt_gib(uint64_t bytes) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.2f GiB", (double) bytes / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

static std::string fmt_params(uint64_t n) {
    char buf[64];
    if (n >= 1000000000ULL) std::snprintf(buf, sizeof(buf), "%.2fB", (double) n / 1e9);
    else if (n >= 1000000ULL) std::snprintf(buf, sizeof(buf), "%.1fM", (double) n / 1e6);
    else std::snprintf(buf, sizeof(buf), "%llu", (unsigned long long) n);
    return buf;
}

static bool prompt_line_checked(const std::string & label, const std::string & def_val, std::string & out) {
    printf("  \033[1;36m%s\033[0m", label.c_str());
    if (!def_val.empty()) printf(" [\033[2m%s\033[0m]", def_val.c_str());
    printf(": ");
    fflush(stdout);
    std::string line;
    if (!std::getline(std::cin, line)) {
        out = def_val;
        return false;
    }
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
    size_t s = 0;
    while (s < line.size() && line[s] == ' ') ++s;
    line = line.substr(s);
    out = line.empty() ? def_val : line;
    return true;
}

static std::string prompt_line(const std::string & label, const std::string & def_val) {
    std::string out;
    (void) prompt_line_checked(label, def_val, out);
    return out;
}

static int prompt_choice(const std::string & title, const std::vector<std::string> & options, int def_idx) {
    printf("\n\033[1;33m%s\033[0m\n", title.c_str());
    for (size_t i = 0; i < options.size(); ++i) {
        const bool is_def = ((int) i == def_idx);
        printf("  %s[%zu]\033[0m %s%s\n",
               is_def ? "\033[1;32m" : "\033[36m",
               i + 1,
               options[i].c_str(),
               is_def ? " \033[1;32m(default)\033[0m" : "");
    }
    const std::string ans = prompt_line("Select option [1-" + std::to_string(options.size()) + "]",
                                        std::to_string(def_idx + 1));
    const int v = std::atoi(ans.c_str());
    if (v >= 1 && v <= (int) options.size()) return v - 1;
    return def_idx;
}

static bool prompt_yes_no(const std::string & label, bool def_yes) {
    const std::string ans = prompt_line(label + (def_yes ? " (Y/n)" : " (y/N)"), def_yes ? "y" : "n");
    if (ans.empty()) return def_yes;
    const char c = ans[0];
    return (c == 'y' || c == 'Y' || c == '1');
}

} // namespace

bool amp_tui_is_interactive_tty() {
#if defined(_WIN32)
    return _isatty(_fileno(stdin)) != 0 && _isatty(_fileno(stdout)) != 0;
#else
    return isatty(STDIN_FILENO) != 0 && isatty(STDOUT_FILENO) != 0;
#endif
}

AmpTuiModelInfo amp_tui_inspect_model(const std::string & model_path) {
    AmpTuiModelInfo info;
    info.path = model_path;
    std::error_code ec;
    info.file_bytes = fs::file_size(fs::path(model_path), ec);
    if (ec || info.file_bytes == 0) {
        info.error_msg = "file not found or empty: " + model_path;
        return info;
    }

    struct ggml_context * gctx = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&gctx };
    struct gguf_context * gf = gguf_init_from_file(model_path.c_str(), gp);
    if (!gf || !gctx) {
        if (gf) gguf_free(gf);
        if (gctx) ggml_free(gctx);
        info.error_msg = "failed parsing GGUF header: " + model_path;
        return info;
    }

    info.arch = "unknown";
    const int64_t aid = gguf_find_key(gf, "general.architecture");
    if (aid >= 0 && gguf_get_kv_type(gf, aid) == GGUF_TYPE_STRING) {
        info.arch = gguf_get_val_str(gf, aid);
    }
    const int64_t lid = gguf_find_key(gf, (info.arch + ".block_count").c_str());
    if (lid >= 0 && gguf_get_kv_type(gf, lid) == GGUF_TYPE_UINT32) {
        info.n_layers = gguf_get_val_u32(gf, lid);
    }
    const int64_t eid = gguf_find_key(gf, (info.arch + ".expert_count").c_str());
    if (eid >= 0 && gguf_get_kv_type(gf, eid) == GGUF_TYPE_UINT32) {
        info.n_experts = gguf_get_val_u32(gf, eid);
    }

    std::map<std::string, uint32_t> type_counts;
    const int64_t nt = gguf_get_n_tensors(gf);
    for (int64_t i = 0; i < nt; ++i) {
        const char * nm = gguf_get_tensor_name(gf, i);
        const ggml_tensor * t = ggml_get_tensor(gctx, nm);
        if (!t) continue;
        info.n_params += (uint64_t) ggml_nelements(t);
        type_counts[ggml_type_name(t->type)] += 1u;
        if (t->type == GGML_TYPE_NVFP4 || t->type == GGML_TYPE_MXFP4) {
            info.has_native_fp4 = true;
        }
    }

    std::ostringstream oss;
    bool first = true;
    for (const auto & kv : type_counts) {
        if (!first) oss << " + ";
        oss << kv.first << " (" << kv.second << ")";
        first = false;
    }
    info.dtype_summary = oss.str();

    gguf_free(gf);
    ggml_free(gctx);
    info.ok = true;
    return info;
}

AmpTuiHardwareInfo amp_tui_detect_hardware() {
    llama_backend_init();
    AmpTuiHardwareInfo hw;
    const uint64_t ram_b = get_available_host_ram_bytes();
    hw.avail_ram_mib = ram_b / (1024ULL * 1024ULL);

    const size_t n_dev = ggml_backend_dev_count();
    std::ostringstream oss;
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto dt = ggml_backend_dev_type(dev);
        if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            hw.n_gpus += 1u;
            hw.total_vram_mib += (uint64_t) (total_b / (1024ULL * 1024ULL));
            hw.free_vram_mib  += (uint64_t) (free_b  / (1024ULL * 1024ULL));
            if (hw.n_gpus > 1) oss << ", ";
            const char * desc = ggml_backend_dev_description(dev);
            oss << (desc ? desc : "GPU") << " (" << (total_b / (1024ULL * 1024ULL)) << " MiB)";
        }
    }
    hw.gpu_summary = (hw.n_gpus > 0) ? oss.str() : "CPU-only (no CUDA GPU detected)";
    return hw;
}

void amp_tui_apply_preset(AmpTuiConfig & cfg, int preset_idx) {
    cfg.preset_idx = preset_idx;
    switch (preset_idx) {
        case 0: // 24 GB High Quality (256K ctx)
            cfg.vram_mib = 24576; cfg.target_ctx = 262144; cfg.headed = true; break;
        case 1: // 24 GB 1M Context
            cfg.vram_mib = 24576; cfg.target_ctx = 1048576; cfg.headed = true; break;
        case 2: // 16 GB (256K ctx)
            cfg.vram_mib = 16384; cfg.target_ctx = 262144; cfg.headed = true; break;
        case 3: // 12 GB (250K ctx)
            cfg.vram_mib = 12288; cfg.target_ctx = 256000; cfg.headed = true; break;
        case 4: // 10 GB (250K ctx)
            cfg.vram_mib = 10240; cfg.target_ctx = 256000; cfg.headed = true; break;
        case 5: // 8 GB (200K ctx)
            cfg.vram_mib = 8192;  cfg.target_ctx = 204800; cfg.headed = true; break;
        default: // Custom bpw
            cfg.vram_mib = 0; break;
    }
}

std::string amp_tui_build_cli_command(const std::string & prog, const AmpTuiConfig & cfg) {
    std::ostringstream oss;
    oss << shell_quote(prog.empty() ? "llama-amp-quantize" : prog)
        << " -m " << shell_quote(cfg.model_path)
        << " -o " << shell_quote(cfg.out_path);
    if (cfg.vram_mib > 0) {
        oss << " --target-vram " << cfg.vram_mib << "m --ctx " << cfg.target_ctx;
        oss << (cfg.headed ? " --headed" : " --headless");
    } else {
        char bbuf[32];
        std::snprintf(bbuf, sizeof(bbuf), "%.2f", cfg.target_bpw);
        oss << " --bpw " << bbuf;
    }
    if (cfg.cal_mode == AMP_TUI_CAL_AMPCAL && !cfg.cal_path.empty()) {
        oss << " --cal " << shell_quote(cfg.cal_path);
    } else {
        if (cfg.cal_mode == AMP_TUI_CAL_CUSTOM && !cfg.calib_file.empty()) {
            oss << " -f " << shell_quote(cfg.calib_file);
        }
        oss << " --cal-tokens " << cfg.cal_tokens;
        if (!cfg.enable_deep_100k) oss << " --deep-frac 0";
        if (cfg.cal_mode == AMP_TUI_CAL_SELFGEN) {
            oss << " --self-gen --self-gen-tokens " << cfg.self_gen_tokens;
        }
    }
    if (cfg.enable_yaqa)      oss << " --yaqa";
    if (cfg.enable_kl_polish) oss << " --kl-polish";
    if (cfg.preserve_fp4)     oss << " --preserve-nvfp4";
    if (cfg.quality != "standard") oss << " --quality " << cfg.quality;
    if (cfg.quality == "fast" || !cfg.enable_yaqa || !cfg.enable_kl_polish) oss << " --draft-encode";
    if (cfg.cpu_only)         oss << " --cpu-only";
    else if (cfg.ngl >= 0)    oss << " -ngl " << cfg.ngl;
    return oss.str();
}

std::string amp_tui_render_progress_bar(
        const std::string & stage,
        double fraction,
        double elapsed_sec,
        const std::string & detail) {
    const double f = std::clamp(fraction, 0.0, 1.0);
    constexpr int kWidth = 28;
    const int filled = (int) std::llround(f * kWidth);
    std::string bar;
    bar.reserve((size_t) kWidth + 2);
    for (int i = 0; i < kWidth; ++i) bar.push_back(i < filled ? '#' : '-');

    char eta_buf[32] = "--";
    if (f > 0.01 && elapsed_sec > 0.2) {
        const double rem = elapsed_sec * (1.0 - f) / f;
        if (rem < 60.0) std::snprintf(eta_buf, sizeof(eta_buf), "%.0fs", rem);
        else            std::snprintf(eta_buf, sizeof(eta_buf), "%.1fm", rem / 60.0);
    }

    char line[256];
    std::snprintf(line, sizeof(line), "[%-14s] [%s] %5.1f%% | %.1fs (ETA %s) | %s",
                  stage.c_str(), bar.c_str(), f * 100.0, elapsed_sec, eta_buf, detail.c_str());
    return line;
}

void amp_tui_print_progress(
        const std::string & stage,
        double fraction,
        double elapsed_sec,
        const std::string & detail) {
    enable_vt_console_once();
    const std::string line = amp_tui_render_progress_bar(stage, fraction, elapsed_sec, detail);
    if (amp_tui_is_interactive_tty()) {
        printf("\r\033[K\033[36m%s\033[0m%s", line.c_str(), (fraction >= 0.999) ? "\n" : "");
    } else {
        printf("%s\n", line.c_str());
    }
    fflush(stdout);
}

bool amp_tui_run_wizard(const std::string & prog, AmpTuiConfig & cfg) {
    enable_vt_console_once();

    printf("\n\033[1;36m========================================================================\033[0m\n");
    printf("\033[1;37m  llamAmpere Native AmpInt+ Quantizer -- Interactive Wizard (Zero-Deps) \033[0m\n");
    printf("\033[1;36m========================================================================\033[0m\n");

    const AmpTuiHardwareInfo hw = amp_tui_detect_hardware();
    printf("  Hardware: %s | Avail Host RAM: %.1f GiB\n",
           hw.gpu_summary.c_str(), (double) hw.avail_ram_mib / 1024.0);

    // ---------------------------------------------------------------------------------------------
    // Step 1: Model Selection & Instant Header Inspection
    // ---------------------------------------------------------------------------------------------
    printf("\n\033[1;33m[Step 1/4] Source Model Selection (BF16 / F16 / F32 / Q8_0 / NVFP4 / MXFP4)\033[0m\n");
    AmpTuiModelInfo minfo;
    while (!minfo.ok) {
        if (!prompt_line_checked("Input GGUF model path", cfg.model_path, cfg.model_path)) return false;
        if (cfg.model_path.empty()) return false;
        minfo = amp_tui_inspect_model(cfg.model_path);
        if (!minfo.ok) {
            printf("  \033[1;31mERROR:\033[0m %s\n", minfo.error_msg.c_str());
        }
    }
    printf("  \033[32mLoaded header:\033[0m arch=%s | layers=%u | %s | params=%s | size=%s\n",
           minfo.arch.c_str(), minfo.n_layers,
           minfo.n_experts > 1 ? ("MoE (" + std::to_string(minfo.n_experts) + " experts)").c_str() : "Dense",
           fmt_params(minfo.n_params).c_str(), fmt_gib(minfo.file_bytes).c_str());
    printf("  \033[32mSource dtypes:\033[0m %s\n", minfo.dtype_summary.c_str());

    if (cfg.out_path.empty()) {
        const fs::path mp(cfg.model_path);
        cfg.out_path = (mp.parent_path() / (mp.stem().string() + "-ampint.gguf")).string();
    }
    cfg.out_path = prompt_line("Output quantized GGUF path", cfg.out_path);

    // ---------------------------------------------------------------------------------------------
    // Step 2: Target Card / Size Preset
    // ---------------------------------------------------------------------------------------------
    const std::vector<std::string> presets = {
        "24 GB High Quality (256K SJ-KVaRN 4/4 KV)",
        "24 GB 1M Context   (1M SJ-KVaRN 4/4 KV)",
        "16 GB GPU          (256K SJ-KVaRN 4/4 KV)",
        "12 GB GPU          (250K SJ-KVaRN 4/4 KV)",
        "10 GB GPU          (250K SJ-KVaRN 4/4 KV)",
        " 8 GB GPU          (200K SJ-KVaRN 4/4 KV)",
        "Custom bits-per-weight (bpw)",
    };
    const int p_sel = prompt_choice("[Step 2/4] Target Card / Size Preset", presets, cfg.preset_idx);
    amp_tui_apply_preset(cfg, p_sel);
    if (p_sel == 6) {
        const std::string bs = prompt_line("Target bits-per-weight (e.g. 4.0, 3.5, 2.6)", "4.0");
        const double b = std::atof(bs.c_str());
        if (b >= 2.0 && b <= 8.5) cfg.target_bpw = b;
    }

    // ---------------------------------------------------------------------------------------------
    // Step 3: Calibration & Whole-Model Optimization Mode
    // ---------------------------------------------------------------------------------------------
    const std::vector<std::string> cal_opts = {
        "Built-in 40/25/20/15 + 100K depth + On-policy --self-gen (Recommended)",
        "Built-in 40/25/20/15 + 100K depth fallback corpus (Fastest)",
        "Reuse existing .ampcal calibration file",
        "Custom text corpus file",
    };
    cfg.cal_mode = (AmpTuiCalMode) prompt_choice("[Step 3/4] Calibration & Optimization Mode", cal_opts, (int) cfg.cal_mode);
    if (cfg.cal_mode == AMP_TUI_CAL_AMPCAL) {
        cfg.cal_path = prompt_line("Existing .ampcal path", cfg.cal_path);
    } else {
        if (cfg.cal_mode == AMP_TUI_CAL_CUSTOM) {
            cfg.calib_file = prompt_line("Custom calibration text path", cfg.calib_file);
        }
        const std::vector<std::string> tok_opts = {
            "1,048,576 tokens (1M -- Recommended full quality)",
            "  524,288 tokens (512K -- Balanced)",
            "  131,072 tokens (128K -- Fast)",
            "   32,768 tokens (32K -- Quick preview)",
        };
        const int t_sel = prompt_choice("Calibration token budget", tok_opts, 0);
        const int64_t t_vals[4] = { 1048576, 524288, 131072, 32768 };
        cfg.cal_tokens = t_vals[t_sel];
        cfg.enable_deep_100k = prompt_yes_no("Include 10% continuous 100K-depth calibration slice?", true);
    }
    cfg.enable_yaqa      = prompt_yes_no("Enable experimental YAQA Kronecker Fisher + Two-Sided Wavefront LDLQ?", false);
    cfg.enable_kl_polish = prompt_yes_no("Enable experimental Post-Encode Whole-Model Logit-KL Polishing (0 extra bytes)?", false);
    if (minfo.has_native_fp4) {
        cfg.preserve_fp4 = prompt_yes_no("Native NVFP4/MXFP4 weights detected -- keep them verbatim?", false);
    }

    // ---------------------------------------------------------------------------------------------
    // Step 4: Hardware Summary, Equivalent CLI Command, & Launch Confirmation
    // ---------------------------------------------------------------------------------------------
    printf("\n\033[1;33m[Step 4/4] Hardware Mode & Launch Review\033[0m\n");
    cfg.cpu_only = (hw.n_gpus == 0);
    const int32_t est_ngl = amp_estimate_auto_ngl(cfg.model_path, minfo.file_bytes, cfg.cpu_only, 0.0, 3.5);
    printf("  Execution Mode : %s (auto ngl=%d)\n",
           cfg.cpu_only ? "CPU-only" : (est_ngl >= 999 ? "Full-VRAM GPU Streaming" : "Automatic Partial-Offload Streaming"),
           est_ngl);
    printf("  Pipeline Stages: %sCalibrate -> %sMCKP Alloc -> Encode -> %sVerify\n",
           cfg.cal_mode == AMP_TUI_CAL_SELFGEN ? "Self-Gen -> " : "",
           cfg.enable_yaqa ? "YAQA Fisher -> " : "",
           cfg.enable_kl_polish ? "KL Polish -> " : "");

    const std::string cli_cmd = amp_tui_build_cli_command(prog, cfg);
    printf("\n  \033[1;37mEquivalent CLI command (copy-paste for automation):\033[0m\n  \033[2m%s\033[0m\n\n", cli_cmd.c_str());

    return prompt_yes_no("Launch quantization now?", true);
}

} // namespace amp
