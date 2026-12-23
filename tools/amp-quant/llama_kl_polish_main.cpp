#include "amp_kl_polish.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static void print_usage(const char * prog) {
    printf("Usage: %s --teacher <bf16.gguf> --student <quant.gguf> [options]\n\n"
           "Standalone post-encode whole-model KL polish (1D norms + zero-byte-overhead FP16 slab row scales).\n"
           "Supports S4G64, AI65NL, AI8H, AITk, AIF25_V3, AIF35_V3; patches student atomically ONLY if val improves.\n\n"
           "Options:\n"
           "  --teacher <path>      Teacher BF16/F16/exact-parent GGUF (required)\n"
           "  --student <path>      Student GGUF to polish in-place atomically (required)\n"
           "  -f, --calib <path>    Optional calibration text file (else built-in 40/25/20/15 corpus)\n"
           "  --loss <name>         kl (default) | ear100 | ear50 | sampler-kl | soft-ear20 | kl-p999 | kl-ear100\n"
           "  --steps <N>           AdamW steps (default: 48)\n"
           "  --seqs-per-step <N>   Sequences per step (default: 4)\n"
           "  --val-every <N>       Validation cadence in steps (default: 8)\n"
           "  --seq-len <N>         Window length (default: 512)\n"
           "  --train-tokens <N>    Train token pool (default: 98304)\n"
           "  --val-tokens <N>      Held-out validation tokens (default: 4096)\n"
           "  --lr-norms <float>    LR for 1D norms (default: 1.8e-3)\n"
           "  --lr-scales <float>   LR for FP16 row scales (default: 1.5e-3)\n"
           "  --max-scale-delta <f> Max abs log-scale delta (default: 0.25)\n"
           "  --norms-only          Polish 1D norms only (skip row scales)\n"
           "  --scales-only         Polish row scales only (skip 1D norms)\n"
           "  --ffn-only            Polish token-local FFN blocks only\n"
           "  --freeze-output-norm  Keep final output_norm.weight fixed\n"
           "  --guard-val-kl        Require validation KL <= pre-polish KL\n"
           "  --no-strict-tape      Do not abort on dropped non-zero grads\n"
           "  -ngl <N>              GPU layers (-1 = auto VRAM fit)\n"
           "  -t <N>                CPU threads (0 = auto)\n"
           "  --cpu-only            Disable CUDA\n"
           "  -v, --verbose         Verbose per-step logging\n",
           prog);
}

static bool parse_loss(const std::string & s, amp::AmpPolishLoss & out) {
    if (s == "kl")         { out = amp::AMP_POLISH_KL; return true; }
    if (s == "ear100")     { out = amp::AMP_POLISH_EAR100; return true; }
    if (s == "ear50")      { out = amp::AMP_POLISH_EAR50; return true; }
    if (s == "sampler-kl") { out = amp::AMP_POLISH_SAMPLER_KL; return true; }
    if (s == "soft-ear20") { out = amp::AMP_POLISH_SOFT_EAR20; return true; }
    if (s == "kl-p999")    { out = amp::AMP_POLISH_KL_P999; return true; }
    if (s == "kl-ear100")  { out = amp::AMP_POLISH_KL_EAR100; return true; }
    return false;
}

int main(int argc, char ** argv) {
    amp::AmpKlPolishOptions opts;
    opts.n_steps = 48;
    opts.train_tokens = 98304;
    opts.val_tokens = 4096;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--teacher" && i + 1 < argc) opts.teacher_model_path = argv[++i];
        else if (a == "--student" && i + 1 < argc) opts.student_gguf_path = argv[++i];
        else if ((a == "-f" || a == "--calib") && i + 1 < argc) opts.calib_text_path = argv[++i];
        else if (a == "--loss" && i + 1 < argc) {
            if (!parse_loss(argv[++i], opts.loss_type)) {
                fprintf(stderr, "ERROR: invalid --loss\n");
                return 2;
            }
        }
        else if (a == "--steps" && i + 1 < argc) opts.n_steps = std::atoi(argv[++i]);
        else if (a == "--seqs-per-step" && i + 1 < argc) opts.seqs_per_step = std::atoi(argv[++i]);
        else if (a == "--val-every" && i + 1 < argc) opts.val_every = std::atoi(argv[++i]);
        else if (a == "--seq-len" && i + 1 < argc) opts.seq_len = std::atoi(argv[++i]);
        else if (a == "--train-tokens" && i + 1 < argc) opts.train_tokens = std::atoll(argv[++i]);
        else if (a == "--val-tokens" && i + 1 < argc) opts.val_tokens = std::atoll(argv[++i]);
        else if (a == "--lr-norms" && i + 1 < argc) opts.lr_norms = std::atof(argv[++i]);
        else if (a == "--lr-scales" && i + 1 < argc) opts.lr_scales = std::atof(argv[++i]);
        else if (a == "--max-scale-delta" && i + 1 < argc) opts.max_scale_delta = std::atof(argv[++i]);
        else if (a == "--norms-only") { opts.polish_norms = true; opts.polish_row_scales = false; }
        else if (a == "--scales-only") { opts.polish_norms = false; opts.polish_row_scales = true; }
        else if (a == "--ffn-only") opts.ffn_only = true;
        else if (a == "--freeze-output-norm") opts.freeze_output_norm = true;
        else if (a == "--guard-val-kl") opts.guard_val_kl = true;
        else if (a == "--no-strict-tape") opts.strict_tape = false;
        else if (a == "-ngl" && i + 1 < argc) opts.n_gpu_layers = std::atoi(argv[++i]);
        else if (a == "-t" && i + 1 < argc) opts.n_threads = std::atoi(argv[++i]);
        else if (a == "--cpu-only") opts.cpu_only = true;
        else if (a == "-v" || a == "--verbose") opts.verbose = true;
        else {
            fprintf(stderr, "ERROR: unknown argument '%s'\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }
    if (opts.teacher_model_path.empty() || opts.student_gguf_path.empty()) {
        fprintf(stderr, "ERROR: --teacher and --student are required\n");
        print_usage(argv[0]);
        return 1;
    }

    const auto sum = amp::amp_run_kl_polish(opts);
    printf("[llama-kl-polish] ok=%d applied=%d val_loss=%.6f->%.6f val_kl=%.6f->%.6f trim1=%.6f->%.6f "
           "flip90=%.3f%%->%.3f%% red=%.2f%% norms=%u/%u/%u scales=%u/%u/%u(%u) elapsed=%.1fs\n",
           sum.ok ? 1 : 0, sum.applied ? 1 : 0,
           sum.val_loss_before, sum.val_loss_after,
           sum.val_kl_before, sum.val_kl_after,
           sum.val_trim1_kl_before, sum.val_trim1_kl_after,
           sum.val_flip_p90_before * 100.0, sum.val_flip_p90_after * 100.0,
           sum.kl_reduction_pct,
           sum.n_norms_patched, sum.n_norms_captured, sum.n_norms_requested,
           sum.n_tensors_scaled, sum.n_scales_captured, sum.n_scales_requested, sum.n_scales_updated,
           sum.elapsed_sec);
    if (!sum.ok) {
        fprintf(stderr, "ERROR: %s\n", sum.error_msg.c_str());
        return 2;
    }
    return 0;
}
