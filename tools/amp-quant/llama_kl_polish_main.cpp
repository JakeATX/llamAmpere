#include "amp_depth_sched.h"
#include "amp_encode_provenance.h"
#include "amp_kl_polish.h"
#include "amp_log_filter.h"

#include <charconv>
#include <climits>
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
           "  --ple <path>          Optional external per-layer embedding GGUF\n"
           "  -f, --calib <path>    Optional calibration text file (else four-domain built-in snippets)\n"
           "                        Separate distinct documents with <|endoftext|> or three newlines.\n"
           "  --calib-chat <path>   Optional model-native chat-template / reasoning traces file\n"
           "  --chat-mix-frac <f>   Fraction [0, 0.50] of sequences from --calib-chat (default: 0.20)\n"
           "  --guard-text <path>   Extra full-vocabulary KL rollback corpus (default tolerance 0%%)\n"
           "  --guard-tokens <N>    Guard tokens (default: 2048)\n"
           "  --guard-max-regress-pct <f>  Allowed guard regression in percent\n"
           "  --polish-norm-mode <m> mult (default) or add\n"
           "  --loss <name>         kl (default) | sym-kl | kl-mass | ear100 | ear50 | sampler-kl | soft-ear20 | kl-p999 | kl-ear100\n"
           "  --rev-kl-w <w>        Reverse-KL weight in [0, 1] for --loss sym-kl (default: 0.5)\n"
           "  --kl-topk <K>         Top-K cap for kl-mass (1..1024, default: 100)\n"
           "  --kl-mass <p>         Cumulative mass target in (0, 1] for kl-mass (default: 0.99)\n"
           "  --hybrid-ear-w <f>    EAR@100 weight inside kl-ear100 (default: 1.0)\n"
           "  --margin-w <f>        Top-1 margin hinge weight (default: 0 = off)\n"
           "  --tail-weight-beta <f> High-confidence KL weight beta (0 = legacy unweighted, e.g. 2.0..4.0)\n"
           "  --tail-weight-tau <f> Sigmoid midpoint on teacher p_top1 (default: 0.85)\n"
           "  --tail-weight-temp <f> Sigmoid temperature for tail weighting (default: 0.05)\n"
           "  --tail-margin-w <f>   Smooth-gated top-K rival margin hinge weight (0.80->0.90 smoothstep; default: 0 = off)\n"
           "  --tail-margin-sigma0 <f> Margin noise scale sigma0 (> 0; default: 1.0)\n"
           "  --tail-margin-max-gap <f> Target margin cap in nats for --tail-margin-w (default: 3.0; 0 = uncapped)\n"
           "  --tail-margin-top-rivals <K> Top-K student rivals in smooth log-sum-exp max (1..64, default: 8)\n"
           "  --moe-lr-mult <f>     MoE routed-expert LR multiplier (default: 1.0 = legacy; e.g. 4.0..8.0)\n"
           "  --moe-lr-hit-norm     Sqrt-hit-normalized per-expert MoE LR: mult * sqrt(max(1, T_step / hits_e))\n"
           "  --no-moe-lr-hit-norm  Disable sqrt-hit-normalized per-expert MoE LR\n"
           "  --moe-lr-max-mult <f> Upper clamp on effective MoE per-expert LR multiplier (default: 8.0)\n"
           "  --guard-val-flip-p90  Reject validation steps that regress flip_p90\n"
           "  --no-guard-val-flip-p90 Disable validation flip_p90 regression guard\n"
           "  --guard-val-flip-p90-tol <f> Allowed absolute flip_p90 rate increase (implies --guard-val-flip-p90)\n"
           "  --guard-coding-text <path> Dedicated held-out coding/agentic guard corpus (dual-slice val gate)\n"
           "  --guard-coding-tokens <N>  Tokens scored for coding/agentic guard slice (default: 4096)\n"
           "  --guard-coding-kl     Reject validation steps that regress coding guard KL (auto-on with --guard-coding-text)\n"
           "  --no-guard-coding-kl  Disable coding guard KL gate\n"
           "  --guard-coding-kl-tol <f>  Allowed relative coding KL tolerance (implies --guard-coding-kl)\n"
           "  --guard-coding-flip-p90    Reject validation steps that regress coding guard flip_p90\n"
           "  --no-guard-coding-flip-p90 Disable coding guard flip_p90 gate\n"
           "  --guard-coding-flip-p90-tol <f> Allowed absolute coding flip_p90 increase (implies --guard-coding-flip-p90)\n"
           "  --early-stop-patience <N>  Stop early after N consecutive non-improving validations (default: 0 = off)\n"
           "  --tmask               --calib is masked agent sessions; score model-written positions only\n"
           "  --deep-frac <f>       Fraction [0, 0.75] of windows prefilled at long context (default: 0.35; pass 0 to disable)\n"
           "  --deep-ctx <N>        Max prefix + window length for --deep-frac (default: 4608, max 16384; auto-capped by VRAM)\n"
           "  --loss-start <N>      Deep-tail scoring start position (0 = score all; >0 = score abs_pos >= N)\n"
           "  --polish-recipe <r>   Preset recipe: 'nov' (262144 train tokens, deep_ctx=12288, loss_start=8192, VRAM-capped)\n"
           "  --depth-sample <MIN:MAX>  Take polish windows from positions [MIN, MAX) of long documents\n"
           "  --l2-anchor <f>       L2 pull toward the pre-polish parameters (default: 5e-4)\n"
           "  --polish-biases       Also polish 1D F32/F16/BF16 bias tensors\n"
           "  --polish-bias-pattern <p>  Comma-separated substring filter for --polish-biases\n"
           "  --polish-input-scales Opt-in: optimize input-side log-scales (suh); folds into float weights, exports sidecar for quantized\n"
           "  --lr-input-scales <f> LR for input-side log-scales (default: 1.5e-3)\n"
           "  --max-input-scale-delta <f> Max abs input log-scale delta (default: 0.25)\n"
           "  --input-scales-out <path>   Optional JSON sidecar exporting learned input-side scales (suh)\n"
           "  --skip-ssm            Freeze recurrent SSM parameters\n"
           "  --guard-val-kl-tol <f>  Require validation KL256+tail <= baseline * (1 + f)\n"
           "  --vram-cap-gib <f>    Peak VRAM cap for streamed weights (default: 20.0)\n"
           "  --no-gdn-grad         Drop the GDN + SSM_CONV backward (diagnostic)\n"
           "  --steps <N>           Adam steps (default: 96)\n"
           "  --seqs-per-step <N>   Sequences per step (default: 4)\n"
           "  --val-every <N>       Validation cadence in steps (default: 8)\n"
           "  --seq-len <N>         Window length (default: 512)\n"
           "  --train-tokens <N>    Train token pool (default: 196608)\n"
           "  --val-tokens <N>      Held-out validation tokens (default: 32768 = 64 seqs @ 512)\n"
           "  --val-reject-se <f>   Reject val step only above +f paired SE (default: 1.0)\n"
           "  --lr-norms <float>    LR for 1D norms (default: 1.8e-3)\n"
           "  --lr-scales <float>   LR for FP16 row scales (default: 1.5e-3)\n"
           "  --lr-scales-moe <f>   Optional LR for 3D MoE row scales (default: 0 = inherit --lr-scales)\n"
           "  --max-scale-delta <f> Max abs log-scale delta (default: 0.25)\n"
           "  --warmup-steps <N>    Linear LR warmup over the first N steps (default: 4)\n"
           "  --min-layer <N>       Polish only blk.N.* with N >= this (plus output_norm) (default: 0 = all)\n"
           "  --fd-check <N>        Check the tape gradients against central finite differences on N val seqs,\n"
           "                        print one row per parameter group and exit (student file is not modified)\n"
           "  --fd-no-fa            Disable flash attention in both FD forwards to isolate K/V casts\n"
           "  --fd-eps-scale <f>    FD step on row log-scales (default: 0.004)\n"
           "  --fd-eps-norm <f>     FD relative step on norm weights (default: 0.002)\n"
           "  --norms-only          Polish 1D norms only (skip row scales)\n"
           "  --scales-only         Polish row scales only (skip 1D norms)\n"
           "  --ffn-only            Polish token-local FFN blocks only\n"
           "  --freeze-output       Keep output.weight row scales fixed (default: unfrozen when row-scale-patchable)\n"
           "  --freeze-output-norm  Keep final output_norm.weight fixed\n"
           "  --guard-val-kl        Require validation KL <= pre-polish KL (default: ON)\n"
           "  --no-guard-val-kl     Disable validation KL regression guard\n"
           "  --polish-safe-copy    Use full-file GGUF copy on commit instead of rollback-journal seek-patch\n"
           "  --no-strict-tape      Do not abort on dropped non-zero grads\n"
           "  -ngl <N>              GPU layers (-1 = auto VRAM fit)\n"
           "  -t <N>                CPU threads (0 = auto)\n"
           "  --cpu-only            Disable CUDA\n"
           "  --ckpt <path>         Atomically checkpoint best validated state here for resume after interruption\n"
           "  --no-resume           Ignore any existing --ckpt file and start fresh (still overwrites --ckpt)\n"
           "  -v, --verbose         Verbose per-step logging\n"
           "Env vars:\n"
           "  AMP_POLISH_EVAL_BATCH=<1..8>  Equal-(T,pre) eval batch size for teacher/guard/val/loss (default: 4; 1=off)\n"
           "  AMP_POLISH_TRIAL_REUSE=<0|1>  FP16 header-hash trial reuse in line search (default: 1; 0=off)\n",
           prog);
}

static bool parse_f64(const char * s, double & out) {
    char * end = nullptr;
    out = std::strtod(s, &end);
    return end != s && *end == '\0' && std::isfinite(out);
}

static bool parse_i64(const char * s, int64_t & out) {
    const char * end = s + std::strlen(s);
    const auto parsed = std::from_chars(s, end, out);
    return parsed.ec == std::errc{} && parsed.ptr == end;
}

static bool parse_loss(const std::string & s, amp::AmpPolishLoss & out) {
    if (s == "kl")         { out = amp::AMP_POLISH_KL; return true; }
    if (s == "sym-kl")     { out = amp::AMP_POLISH_SYM_KL; return true; }
    if (s == "kl-mass")    { out = amp::AMP_POLISH_KL_TOPK_MASS; return true; }
    if (s == "ear100")     { out = amp::AMP_POLISH_EAR100; return true; }
    if (s == "ear50")      { out = amp::AMP_POLISH_EAR50; return true; }
    if (s == "sampler-kl") { out = amp::AMP_POLISH_SAMPLER_KL; return true; }
    if (s == "soft-ear20") { out = amp::AMP_POLISH_SOFT_EAR20; return true; }
    if (s == "kl-p999")    { out = amp::AMP_POLISH_KL_P999; return true; }
    if (s == "kl-ear100")  { out = amp::AMP_POLISH_KL_EAR100; return true; }
    return false;
}

int main(int argc, char ** argv) {
    amp::amp_install_log_filter(argc, argv);
    amp::AmpKlPolishOptions opts;
    opts.n_steps = 96;
    opts.train_tokens = 196608;
    opts.val_tokens = 32768;
    bool has_steps = false, has_train_tokens = false, has_deep_ctx = false, has_loss_start = false;
    bool explicit_no_guard_coding_kl = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--teacher" && i + 1 < argc) opts.teacher_model_path = argv[++i];
        else if (a == "--ple" && i + 1 < argc) opts.ple_path = argv[++i];
        else if (a == "--student" && i + 1 < argc) opts.student_gguf_path = argv[++i];
        else if ((a == "-f" || a == "--calib") && i + 1 < argc) opts.calib_text_path = argv[++i];
        else if (a == "--calib-chat" && i + 1 < argc) opts.calib_chat_path = argv[++i];
        else if (a == "--loss" && i + 1 < argc) {
            if (!parse_loss(argv[++i], opts.loss_type)) {
                fprintf(stderr, "ERROR: invalid --loss\n");
                return 2;
            }
        }
        else if (a == "--polish-norm-mode" && i + 1 < argc) {
            const std::string mode = argv[++i];
            if (mode == "add") opts.norm_mode = amp::AMP_POLISH_NORM_ADD;
            else if (mode == "mult") opts.norm_mode = amp::AMP_POLISH_NORM_MULT;
            else { fprintf(stderr, "ERROR: expected add or mult\n"); return 2; }
        }
        else if (a == "--guard-text" && i + 1 < argc) opts.guard_text_path = argv[++i];
        else if (a == "--guard-tokens" && i + 1 < argc) opts.guard_tokens = std::atoll(argv[++i]);
        else if (a == "--guard-max-regress-pct" && i + 1 < argc) opts.guard_max_regress_pct = std::atof(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) { opts.n_steps = std::atoi(argv[++i]); has_steps = true; }
        else if (a == "--seqs-per-step" && i + 1 < argc) opts.seqs_per_step = std::atoi(argv[++i]);
        else if (a == "--val-every" && i + 1 < argc) opts.val_every = std::atoi(argv[++i]);
        else if (a == "--seq-len" && i + 1 < argc) opts.seq_len = std::atoi(argv[++i]);
        else if (a == "--train-tokens" && i + 1 < argc) { opts.train_tokens = std::atoll(argv[++i]); has_train_tokens = true; }
        else if (a == "--val-tokens" && i + 1 < argc) opts.val_tokens = std::atoll(argv[++i]);
        else if (a == "--val-reject-se" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.val_reject_se) || opts.val_reject_se < 0.0) {
                fprintf(stderr, "ERROR: --val-reject-se expects a non-negative finite number\n");
                return 2;
            }
        }
        else if (a == "--lr-norms" && i + 1 < argc) opts.lr_norms = std::atof(argv[++i]);
        else if (a == "--lr-scales" && i + 1 < argc) opts.lr_scales = std::atof(argv[++i]);
        else if (a == "--lr-scales-moe" && i + 1 < argc) opts.lr_scales_moe = std::atof(argv[++i]);
        else if (a == "--max-scale-delta" && i + 1 < argc) opts.max_scale_delta = std::atof(argv[++i]);
        else if (a == "--warmup-steps" && i + 1 < argc) opts.warmup_steps = std::atoi(argv[++i]);
        else if (a == "--min-layer" && i + 1 < argc) opts.min_layer = std::atoi(argv[++i]);
        else if (a == "--fd-check" && i + 1 < argc) {
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(value, end, opts.fd_check_seqs);
            if (parsed.ec != std::errc{} || parsed.ptr != end || opts.fd_check_seqs <= 0) {
                fprintf(stderr, "ERROR: --fd-check requires a positive sequence count\n");
                return 2;
            }
        }
        else if (a == "--fd-no-fa") opts.fd_no_fa = true;
        else if (a == "--fd-eps-scale" && i + 1 < argc) opts.fd_check_eps_scale = std::atof(argv[++i]);
        else if (a == "--fd-eps-norm" && i + 1 < argc) opts.fd_check_eps_norm = std::atof(argv[++i]);
        else if (a == "--norms-only") { opts.polish_norms = true; opts.polish_row_scales = false; }
        else if (a == "--scales-only") { opts.polish_norms = false; opts.polish_row_scales = true; }
        else if (a == "--ffn-only") opts.ffn_only = true;
        else if (a == "--freeze-output") opts.freeze_output = true;
        else if (a == "--freeze-output-norm") opts.freeze_output_norm = true;
        else if (a == "--guard-val-kl") opts.guard_val_kl = true;
        else if (a == "--no-guard-val-kl") opts.guard_val_kl = false;
        else if (a == "--moe-lr-hit-norm") opts.moe_lr_hit_norm = true;
        else if (a == "--no-moe-lr-hit-norm") opts.moe_lr_hit_norm = false;
        else if (a == "--guard-val-flip-p90") opts.guard_val_flip_p90 = true;
        else if (a == "--no-guard-val-flip-p90") opts.guard_val_flip_p90 = false;
        else if (a == "--guard-coding-text" && i + 1 < argc) {
            opts.guard_coding_text_path = argv[++i];
            if (!explicit_no_guard_coding_kl) opts.guard_coding_kl = true;
        }
        else if (a == "--guard-coding-tokens" && i + 1 < argc) {
            int64_t v = 0;
            if (!parse_i64(argv[++i], v) || v <= 0) {
                fprintf(stderr, "ERROR: --guard-coding-tokens expects a positive integer\n");
                return 2;
            }
            opts.guard_coding_tokens = v;
        }
        else if (a == "--guard-coding-kl") { opts.guard_coding_kl = true; explicit_no_guard_coding_kl = false; }
        else if (a == "--no-guard-coding-kl") { opts.guard_coding_kl = false; explicit_no_guard_coding_kl = true; }
        else if (a == "--guard-coding-flip-p90") opts.guard_coding_flip_p90 = true;
        else if (a == "--no-guard-coding-flip-p90") opts.guard_coding_flip_p90 = false;
        else if (a == "--early-stop-patience" && i + 1 < argc) {
            int64_t v = 0;
            if (!parse_i64(argv[++i], v) || v < 0 || v > INT32_MAX) {
                fprintf(stderr, "ERROR: --early-stop-patience expects a non-negative integer\n");
                return 2;
            }
            opts.early_stop_patience = (int32_t) v;
        }
        else if (a == "--tail-margin-top-rivals" && i + 1 < argc) {
            int64_t v = 0;
            if (!parse_i64(argv[++i], v) || v < 1 || v > 64) {
                fprintf(stderr, "ERROR: --tail-margin-top-rivals must be in [1, 64]\n");
                return 2;
            }
            opts.tail_margin_top_rivals = (int32_t) v;
        }
        else if ((a == "--tail-weight-beta" || a == "--tail-weight-tau" || a == "--tail-weight-temp" ||
                  a == "--tail-margin-w" || a == "--tail-margin-sigma0" || a == "--tail-margin-max-gap" ||
                  a == "--moe-lr-mult" || a == "--moe-lr-max-mult" ||
                  a == "--guard-val-flip-p90-tol" || a == "--guard-coding-kl-tol" ||
                  a == "--guard-coding-flip-p90-tol") && i + 1 < argc) {
            double v = 0.0;
            if (!parse_f64(argv[++i], v)) {
                fprintf(stderr, "ERROR: %s expects a finite number\n", a.c_str());
                return 2;
            }
            if (a == "--tail-weight-beta") {
                if (v < 0.0 || v > 100.0) { fprintf(stderr, "ERROR: --tail-weight-beta must be in [0, 100]\n"); return 2; }
                opts.tail_weight_beta = v;
            } else if (a == "--tail-weight-tau") {
                if (v < 0.0 || v > 1.0) { fprintf(stderr, "ERROR: --tail-weight-tau must be in [0, 1]\n"); return 2; }
                opts.tail_weight_tau = v;
            } else if (a == "--tail-weight-temp") {
                if (!(v >= 1e-4 && v <= 10.0)) { fprintf(stderr, "ERROR: --tail-weight-temp must be in [1e-4, 10]\n"); return 2; }
                opts.tail_weight_temp = v;
            } else if (a == "--tail-margin-w") {
                if (v < 0.0) { fprintf(stderr, "ERROR: --tail-margin-w must be >= 0\n"); return 2; }
                opts.tail_margin_w = v;
            } else if (a == "--tail-margin-sigma0") {
                if (!(v > 0.0 && v <= 20.0)) { fprintf(stderr, "ERROR: --tail-margin-sigma0 must be in (0, 20]\n"); return 2; }
                opts.tail_margin_sigma0 = v;
            } else if (a == "--tail-margin-max-gap") {
                if (v < 0.0) { fprintf(stderr, "ERROR: --tail-margin-max-gap must be >= 0\n"); return 2; }
                opts.tail_margin_max_gap = v;
            } else if (a == "--moe-lr-mult") {
                if (!(v > 0.0 && v <= 64.0)) { fprintf(stderr, "ERROR: --moe-lr-mult must be in (0, 64]\n"); return 2; }
                opts.moe_lr_mult = v;
            } else if (a == "--moe-lr-max-mult") {
                if (!(v >= 1.0 && v <= 64.0)) { fprintf(stderr, "ERROR: --moe-lr-max-mult must be in [1, 64]\n"); return 2; }
                opts.moe_lr_max_mult = v;
            } else if (a == "--guard-val-flip-p90-tol") {
                if (v < 0.0 || v > 1.0) { fprintf(stderr, "ERROR: --guard-val-flip-p90-tol must be in [0, 1]\n"); return 2; }
                opts.guard_val_flip_p90 = true;
                opts.guard_val_flip_p90_tol = v;
            } else if (a == "--guard-coding-kl-tol") {
                if (v < 0.0) { fprintf(stderr, "ERROR: --guard-coding-kl-tol must be >= 0\n"); return 2; }
                opts.guard_coding_kl = true;
                opts.guard_coding_kl_tol = v;
            } else {
                if (v < 0.0 || v > 1.0) { fprintf(stderr, "ERROR: --guard-coding-flip-p90-tol must be in [0, 1]\n"); return 2; }
                opts.guard_coding_flip_p90 = true;
                opts.guard_coding_flip_p90_tol = v;
            }
        }
        else if (a == "--polish-safe-copy" || a == "--safe-copy") opts.safe_full_copy = true;
        else if ((a == "--rev-kl-w" || a == "--chat-mix-frac" || a == "--kl-mass" || a == "--hybrid-ear-w" || a == "--margin-w" || a == "--deep-frac" ||
                  a == "--l2-anchor" || a == "--guard-val-kl-tol" || a == "--vram-cap-gib") && i + 1 < argc) {
            double v = 0.0;
            if (!parse_f64(argv[++i], v)) {
                fprintf(stderr, "ERROR: %s expects a finite number\n", a.c_str());
                return 2;
            }
            if (a == "--rev-kl-w") {
                if (!(v >= 0.0 && v <= 1.0)) { fprintf(stderr, "ERROR: --rev-kl-w must be in [0, 1]\n"); return 2; }
                opts.rev_kl_w = v;
            } else if (a == "--chat-mix-frac") {
                if (!(v >= 0.0 && v <= 0.50)) { fprintf(stderr, "ERROR: --chat-mix-frac must be in [0, 0.50]\n"); return 2; }
                opts.chat_mix_frac = v;
            } else if (a == "--kl-mass") {
                if (!(v > 0.0 && v <= 1.0)) { fprintf(stderr, "ERROR: --kl-mass must be in (0, 1]\n"); return 2; }
                opts.kl_mass = v;
            } else if (a == "--hybrid-ear-w") {
                opts.hybrid_ear_w = v;
            } else if (a == "--margin-w") {
                if (v < 0.0) { fprintf(stderr, "ERROR: --margin-w must be >= 0\n"); return 2; }
                opts.margin_w = v;
            } else if (a == "--deep-frac") {
                if (!(v >= 0.0 && v <= 0.75)) { fprintf(stderr, "ERROR: --deep-frac must be in [0, 0.75]\n"); return 2; }
                opts.deep_frac = v;
            } else if (a == "--l2-anchor") {
                opts.l2_anchor = v;
            } else if (a == "--guard-val-kl-tol") {
                if (v < 0.0) { fprintf(stderr, "ERROR: --guard-val-kl-tol must be >= 0\n"); return 2; }
                opts.guard_val_kl = true;
                opts.guard_val_kl_tol = v;
            } else {
                opts.polish_vram_cap_gib = v;
            }
        }
        else if ((a == "--kl-topk" || a == "--deep-ctx" || a == "--loss-start") && i + 1 < argc) {
            int64_t v = 0;
            if (!parse_i64(argv[++i], v) || v < (a == "--loss-start" ? 0 : 1) || v > INT32_MAX) {
                fprintf(stderr, "ERROR: %s expects a %s integer\n", a.c_str(), a == "--loss-start" ? "non-negative" : "positive");
                return 2;
            }
            if (a == "--kl-topk") {
                if (v > 1024) { fprintf(stderr, "ERROR: --kl-topk must be in [1, 1024]\n"); return 2; }
                opts.kl_topk = (int32_t) v;
            } else if (a == "--loss-start") {
                opts.loss_start = (int32_t) v;
                has_loss_start = true;
            } else {
                opts.deep_ctx = (int32_t) v;
                has_deep_ctx = true;
            }
        }
        else if (a == "--polish-recipe" && i + 1 < argc) {
            const std::string r = argv[++i];
            if (r != "nov") {
                fprintf(stderr, "ERROR: --polish-recipe must be 'nov' (got '%s')\n", r.c_str());
                return 2;
            }
            opts.recipe = r;
        }
        else if (a == "--depth-sample" && i + 1 < argc) {
            std::string err;
            if (!amp::amp_parse_depth_schedule(argv[++i], opts.depth_sched, &err)) {
                fprintf(stderr, "ERROR: %s\n", err.c_str());
                return 2;
            }
        }
        else if (a == "--tmask") opts.tmask = true;
        else if (a == "--polish-biases") opts.polish_biases = true;
        else if (a == "--polish-bias-pattern" && i + 1 < argc) { opts.polish_bias_pattern = argv[++i]; opts.polish_biases = true; }
        else if (a == "--polish-input-scales") opts.polish_input_scales = true;
        else if (a == "--lr-input-scales" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.lr_input_scales) || !(opts.lr_input_scales > 0.0)) {
                fprintf(stderr, "ERROR: invalid --lr-input-scales\n");
                return 2;
            }
        }
        else if (a == "--max-input-scale-delta" && i + 1 < argc) {
            if (!parse_f64(argv[++i], opts.max_input_scale_delta) || !(opts.max_input_scale_delta > 0.0)) {
                fprintf(stderr, "ERROR: invalid --max-input-scale-delta\n");
                return 2;
            }
        }
        else if (a == "--input-scales-out" && i + 1 < argc) { opts.input_scales_out_path = argv[++i]; opts.polish_input_scales = true; }
        else if (a == "--skip-ssm") opts.skip_ssm_layers = true;
        else if (a == "--no-gdn-grad") opts.enable_gdn_grad = false;
        else if (a == "--no-strict-tape") opts.strict_tape = false;
        else if (a == "-ngl" && i + 1 < argc) opts.n_gpu_layers = std::atoi(argv[++i]);
        else if (a == "-t" && i + 1 < argc) opts.n_threads = std::atoi(argv[++i]);
        else if (a == "--cpu-only") opts.cpu_only = true;
        else if (a == "--ckpt" && i + 1 < argc) opts.ckpt_path = argv[++i];
        else if (a == "--no-resume") opts.ckpt_resume = false;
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
    if (opts.recipe == "nov") {
        if (!has_train_tokens) opts.train_tokens = 262144;
        if (!has_steps)        opts.n_steps      = 128;
        if (!has_deep_ctx)     opts.deep_ctx     = 12288;
        if (!has_loss_start)   opts.loss_start   = 8192;
        printf("[llama-kl-polish] recipe=nov: train_tokens=%lld steps=%d deep_ctx=%d loss_start=%d (auto-capped by VRAM)\n",
               (long long) opts.train_tokens, opts.n_steps, opts.deep_ctx, opts.loss_start);
    }

    const auto sum = amp::amp_run_kl_polish(opts);
    printf("[llama-kl-polish] ok=%d applied=%d val_loss=%.6f->%.6f val_kl=%.6f->%.6f trim1=%.6f->%.6f "
           "flip90=%.3f%%->%.3f%% (%llu->%llu/%llu) red=%.2f%% norms=%u/%u/%u scales=%u/%u/%u(%u) in_scales=%u/%u/%u elapsed=%.1fs",
           sum.ok ? 1 : 0, sum.applied ? 1 : 0,
           sum.val_loss_before, sum.val_loss_after,
           sum.val_kl_before, sum.val_kl_after,
           sum.val_trim1_kl_before, sum.val_trim1_kl_after,
           sum.val_flip_p90_before * 100.0, sum.val_flip_p90_after * 100.0,
           (unsigned long long) sum.val_flips_p90_before, (unsigned long long) sum.val_flips_p90_after,
           (unsigned long long) sum.n_val_p90,
           sum.kl_reduction_pct,
           sum.n_norms_patched, sum.n_norms_captured, sum.n_norms_requested,
           sum.n_tensors_scaled, sum.n_scales_captured, sum.n_scales_requested, sum.n_scales_updated,
           sum.n_input_scales_captured, sum.n_input_scales_folded, sum.n_input_scales_exported,
           sum.elapsed_sec);
    if (sum.coding_guard_checked) {
        printf(" coding_kl=%.6f->%.6f coding_flip90=%.3f%%->%.3f%%",
               sum.val_coding_kl_before, sum.val_coding_kl_after,
               sum.val_coding_flip_p90_before * 100.0, sum.val_coding_flip_p90_after * 100.0);
    }
    if (sum.early_stopped) {
        printf(" early_stop=%d", sum.steps_completed);
    }
    printf("\n");
    if (!sum.ok) {
        fprintf(stderr, "ERROR: %s\n", sum.error_msg.c_str());
        return 2;
    }
    if (sum.applied && opts.fd_check_seqs <= 0) {
        const int pu = amp::amp_provenance_update_polish(opts.student_gguf_path, amp::AMP_POLISH_STATE_APPLIED);
        if (pu < 0) {
            fprintf(stderr, "ERROR: encode provenance keys are malformed or could not be updated after KL polish; file metadata is stale\n");
            return 4;
        }
        if (pu == 0) {
            fprintf(stderr, "WARNING: student has no encode provenance keys; the polished file is not release-eligible\n");
        } else {
            printf("[llama-kl-polish] updated encode provenance: polish=applied\n");
        }
    }
    return 0;
}
