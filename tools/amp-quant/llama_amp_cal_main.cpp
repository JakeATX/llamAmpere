#include "amp_cal_engine.h"

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

static void print_usage(const char * prog) {
    printf("Usage:\n"
           "  %s -m <model.gguf> -o <model.ampcal> [options]\n\n"
           "Architecture-agnostic native C++/CUDA Hessian + graph topology + sensitivity calibrator.\n"
           "Supports BF16, F16, F32, Q8_0, native NVFP4, and MXFP4 source models.\n"
           "Zero Python, zero PyTorch, works on any model supported by llama.cpp.\n\n"
           "Options:\n"
           "  -m, --model <path>         Input BF16/F16/F32/Q8_0/NVFP4/MXFP4 GGUF model (required)\n"
           "  --ple <path>               Optional external PLE/shard GGUF loaded alongside -m via llama_model_load_from_splits\n"
           "  -o, --out <path>           Output .ampcal calibration file (required)\n"
           "  --cal-layer-range <L0:L1>  Accumulate only layers [L0..L1] (+ non-layer tensors when L0==0) to bound host RAM\n"
           "  --merge-cal <a.ampcal> <b.ampcal> [more...]  Merge disjoint --cal-layer-range .ampcal files into -o\n"
           "  --reuse-hess <in.ampcal>   Reuse Pass-1 Hessians/topology from an existing .ampcal and re-run Pass-2 probe only\n"
           "  -f, --file <path>          Optional calibration text file (default: built-in 40/25/20/15 + 100K corpus)\n"
           "  --probe-file <path>        Optional dedicated multi-domain text file for Pass-2 sensitivity probe\n"
           "  --cal-tier <t>             Calibration token preset: standard (1M, default) | moe4m (4M) | flagship (4M)\n"
           "  --tokens <N>               Total calibration tokens (default: 1048576)\n"
           "  --chunk, --ub <N>          Dynamic ubatch ceiling (auto-steps 4096->2048->1024->512; default: 4096)\n"
           "  --calib-mix <v2|legacy>    v2: 40/25/20/15 + 10%% @ 100K (default); legacy: 25/25/25/25 short chunks\n"
           "  --deep-frac <float>        Fraction of tokens at continuous deep context (default: 0.10)\n"
           "  --deep-ctx <N>             Target continuous deep-context length (default: 100000)\n"
           "  --depth-sample <MIN:MAX>   Calibrate at depth (default off): Pass-1B Hessians only from positions [MIN,MAX)\n"
           "                             of long unpacked docs (e.g. 50k:100k agent sessions); earlier positions are a\n"
           "                             forward-only prefill. --deep-frac may then go up to 1.0 (all Hessian tokens deep)\n"
           "  --depth-win <N>            Sampled window length inside the band (default: 512)\n"
           "  --depth-no-probe           Keep the Pass-2 probe on short chunks (default with --depth-sample: probe at depth)\n"
           "  --depth-probe-span <N>     Contiguous scored span per deep probe doc (default: 1024)\n"
           "  --depth-probe-docs <N>     Max deep probe docs / state snapshots (default: 4)\n"
           "  --self-gen                 Generate on-policy tokens directly from target model and blend in\n"
           "  --self-gen-tokens <N>      Number of on-policy tokens for --self-gen (default: 8192)\n"
           "  --self-gen-out <path>      Optional cache file for --self-gen text\n"
           "  -ngl, --gpu-layers <N>     GPU layers to offload (-1 = auto VRAM fit, default: -1)\n"
           "  --vram-budget <GiB>        Optional VRAM cap per GPU during auto-ngl\n"
           "  -t, --threads <N>          CPU threads (default: auto)\n"
           "  --probe / --no-probe       Run fast forward-only sensitivity probe (default: ON)\n"
           "  --probe-metric <m>         Probe objective: kld (default), ear50, ear100, sampler-ear, kl-p999\n"
           "  --sampler-top-k <N>        Runtime sampler top-k for sampler-ear probe (default: 20)\n"
           "  --sampler-temp <float>     Runtime sampler temperature (default: 1.0)\n"
           "  --sampler-top-p <float>    Runtime sampler top-p (default: 0.95)\n"
           "  --sampler-min-p <float>    Runtime sampler min-p (default: 0.0)\n"
           "  --probe-tokens <N>         Tokens used for sensitivity probing (default: 4096)\n"
           "  --probe-max <N>            Max tensors to directly probe (0 = all, default: 0)\n"
           "  --tmask                    -f / --probe-file are masked agent sessions (tmask_build.py): the Pass-2 probe scores\n"
           "                             only model-written (assistant) positions; Pass-1 Hessians still use every token (default: off)\n"
           "  --agentic-weight           Enable 4x structural/tool/code/<think> token weighting + 3x high-entropy probe weighting\n"
           "  --structural-weight <W>    Weight multiplier [1..16] for tool/JSON/code/<think> tokens in Hessian & probe (default: 1.0)\n"
           "  --entropy-weight <W>       Weight multiplier [1..16] for high-entropy branching tokens in probe (default: 1.0)\n"
           "  --entropy-nats <H>         Entropy threshold in nats for --entropy-weight (default: 1.5)\n"
           "  --compact-cal              Diagonal-only compact calibration (small disk footprint)\n"
           "  --max-full-k <K>           Max K for full dense Hessian (default: 32768)\n"
           "  --moe-small-k <K>          Max K for per-expert full Hessian in MoE (default: 1024, max: 4096)\n"
           "  --max-acc-ram <GiB>        Max host RAM budget for Pass 1 accumulators (default: auto 50%% avail)\n"
           "  --cpu-only                 Disable CUDA and run pure CPU\n"
           "  -v, --verbose              Verbose per-chunk and per-probe logging\n"
           "  -h, --help                 Show this help\n",
           prog);
}

int main(int argc, char ** argv) {
    amp::AmpCalOptions opts;
    std::vector<std::string> merge_inputs;
    std::string cal_tier = "standard";
    bool has_tokens = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if ((a == "-m" || a == "--model") && i + 1 < argc) {
            opts.model_path = argv[++i];
        } else if (a == "--ple" && i + 1 < argc) {
            opts.ple_path = argv[++i];
        } else if ((a == "-o" || a == "--out") && i + 1 < argc) {
            opts.out_path = argv[++i];
        } else if (a == "--cal-layer-range" && i + 1 < argc) {
            const std::string spec = argv[++i];
            const size_t colon = spec.find(':');
            if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) {
                fprintf(stderr, "ERROR: --cal-layer-range expects L0:L1 (got '%s')\n", spec.c_str());
                return 1;
            }
            char * e0 = nullptr;
            char * e1 = nullptr;
            const std::string s0 = spec.substr(0, colon);
            const std::string s1 = spec.substr(colon + 1);
            errno = 0;
            const long v0 = std::strtol(s0.c_str(), &e0, 10);
            const long v1 = std::strtol(s1.c_str(), &e1, 10);
            if (errno == ERANGE || !e0 || *e0 != '\0' || !e1 || *e1 != '\0' ||
                v0 < 0 || v1 < v0 || v1 > INT32_MAX) {
                fprintf(stderr, "ERROR: --cal-layer-range expects non-negative int32 L0<=L1 (got '%s')\n", spec.c_str());
                return 1;
            }
            opts.cal_layer_min = (int32_t) v0;
            opts.cal_layer_max = (int32_t) v1;
        } else if (a == "--merge-cal") {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                merge_inputs.emplace_back(argv[++i]);
            }
            if (merge_inputs.size() < 2) {
                fprintf(stderr, "ERROR: --merge-cal requires at least 2 input .ampcal paths\n");
                return 1;
            }
        } else if (a == "--reuse-hess" && i + 1 < argc) {
            opts.reuse_hess_path = argv[++i];
        } else if ((a == "-f" || a == "--file") && i + 1 < argc) {
            opts.calib_text_path = argv[++i];
        } else if (a == "--probe-file" && i + 1 < argc) {
            opts.probe_text_path = argv[++i];
        } else if (a == "--cal-tier" && i + 1 < argc) {
            cal_tier = argv[++i];
            if (cal_tier != "standard" && cal_tier != "moe4m" && cal_tier != "flagship") {
                fprintf(stderr, "ERROR: --cal-tier must be 'standard', 'moe4m', or 'flagship' (got '%s')\n", cal_tier.c_str());
                return 1;
            }
        } else if (a == "--tokens" && i + 1 < argc) {
            opts.n_tokens = std::atoll(argv[++i]);
            has_tokens = true;
        } else if ((a == "--chunk" || a == "--ub") && i + 1 < argc) {
            opts.chunk_size = std::atoi(argv[++i]);
        } else if (a == "--calib-mix" && i + 1 < argc) {
            const std::string m = argv[++i];
            if (m == "legacy") opts.legacy_mix = true;
            else if (m == "v2") opts.legacy_mix = false;
            else {
                fprintf(stderr, "ERROR: --calib-mix must be 'v2' or 'legacy' (got '%s')\n", m.c_str());
                return 1;
            }
        } else if (a == "--deep-frac" && i + 1 < argc) {
            opts.deep_frac = std::atof(argv[++i]);
        } else if (a == "--deep-ctx" && i + 1 < argc) {
            opts.deep_ctx_len = std::atoi(argv[++i]);
        } else if (a == "--depth-sample" && i + 1 < argc) {
            std::string derr;
            if (!amp::amp_parse_depth_schedule(argv[++i], opts.depth_sched, &derr)) {
                fprintf(stderr, "ERROR: %s\n", derr.c_str());
                return 1;
            }
        } else if (a == "--depth-win" && i + 1 < argc) {
            opts.depth_win = std::atoi(argv[++i]);
            if (opts.depth_win < 16) {
                fprintf(stderr, "ERROR: --depth-win must be >= 16\n");
                return 1;
            }
        } else if (a == "--depth-no-probe") {
            opts.depth_probe = false;
        } else if (a == "--depth-probe-span" && i + 1 < argc) {
            opts.depth_probe_span = std::atoi(argv[++i]);
            if (opts.depth_probe_span < 32) {
                fprintf(stderr, "ERROR: --depth-probe-span must be >= 32\n");
                return 1;
            }
        } else if (a == "--depth-probe-docs" && i + 1 < argc) {
            opts.depth_probe_docs = std::atoi(argv[++i]);
            if (opts.depth_probe_docs < 1) {
                fprintf(stderr, "ERROR: --depth-probe-docs must be >= 1\n");
                return 1;
            }
        } else if (a == "--self-gen") {
            opts.self_gen = true;
        } else if (a == "--self-gen-tokens" && i + 1 < argc) {
            opts.self_gen_tokens = std::atoll(argv[++i]);
        } else if (a == "--self-gen-out" && i + 1 < argc) {
            opts.self_gen_out_path = argv[++i];
        } else if ((a == "-ngl" || a == "--gpu-layers") && i + 1 < argc) {
            opts.n_gpu_layers = std::atoi(argv[++i]);
        } else if (a == "--vram-budget" && i + 1 < argc) {
            opts.vram_budget_gib = std::atof(argv[++i]);
        } else if ((a == "-t" || a == "--threads") && i + 1 < argc) {
            opts.n_threads = std::atoi(argv[++i]);
        } else if (a == "--probe") {
            opts.run_probe = true;
        } else if (a == "--no-probe") {
            opts.run_probe = false;
        } else if (a == "--probe-metric" && i + 1 < argc) {
            const std::string pm = argv[++i];
            if (pm == "kld") opts.probe_metric = amp::AMP_PROBE_KLD;
            else if (pm == "ear50") opts.probe_metric = amp::AMP_PROBE_EAR50;
            else if (pm == "ear100") opts.probe_metric = amp::AMP_PROBE_EAR100;
            else if (pm == "sampler-ear") opts.probe_metric = amp::AMP_PROBE_SAMPLER_EAR;
            else if (pm == "kl-p999") opts.probe_metric = amp::AMP_PROBE_KL_P999;
            else {
                fprintf(stderr, "ERROR: --probe-metric must be kld|ear50|ear100|sampler-ear|kl-p999 (got '%s')\n", pm.c_str());
                return 1;
            }
        } else if (a == "--sampler-top-k" && i + 1 < argc) {
            opts.sampler_top_k = std::atoi(argv[++i]);
        } else if (a == "--sampler-temp" && i + 1 < argc) {
            opts.sampler_temp = std::atof(argv[++i]);
        } else if (a == "--sampler-top-p" && i + 1 < argc) {
            opts.sampler_top_p = std::atof(argv[++i]);
        } else if (a == "--sampler-min-p" && i + 1 < argc) {
            opts.sampler_min_p = std::atof(argv[++i]);
        } else if (a == "--probe-tokens" && i + 1 < argc) {
            opts.probe_tokens = std::atoll(argv[++i]);
        } else if (a == "--probe-max" && i + 1 < argc) {
            opts.probe_max_count = std::atoi(argv[++i]);
        } else if (a == "--tmask") {
            opts.tmask = true;
        } else if (a == "--agentic-weight") {
            opts.structural_token_weight = 4.0;
            opts.high_entropy_weight     = 3.0;
        } else if (a == "--structural-weight" && i + 1 < argc) {
            const char * s = argv[++i];
            char * endp = nullptr;
            errno = 0;
            const double v = std::strtod(s, &endp);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || !std::isfinite(v) || v < 1.0 || v > 16.0) {
                fprintf(stderr, "ERROR: --structural-weight must be a finite number in [1.0, 16.0], got '%s'\n", s);
                return 2;
            }
            opts.structural_token_weight = v;
        } else if (a == "--entropy-weight" && i + 1 < argc) {
            const char * s = argv[++i];
            char * endp = nullptr;
            errno = 0;
            const double v = std::strtod(s, &endp);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || !std::isfinite(v) || v < 1.0 || v > 16.0) {
                fprintf(stderr, "ERROR: --entropy-weight must be a finite number in [1.0, 16.0], got '%s'\n", s);
                return 2;
            }
            opts.high_entropy_weight = v;
        } else if (a == "--entropy-nats" && i + 1 < argc) {
            const char * s = argv[++i];
            char * endp = nullptr;
            errno = 0;
            const double v = std::strtod(s, &endp);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || !std::isfinite(v) || v < 0.0 || v > 20.0) {
                fprintf(stderr, "ERROR: --entropy-nats must be a finite number in [0.0, 20.0], got '%s'\n", s);
                return 2;
            }
            opts.high_entropy_nats = v;
        } else if (a == "--compact-cal") {
            opts.compact_cal = true;
        } else if (a == "--max-full-k" && i + 1 < argc) {
            opts.max_full_k = std::atoll(argv[++i]);
        } else if (a == "--moe-small-k" && i + 1 < argc) {
            opts.moe_small_k_cap = std::atoll(argv[++i]);
        } else if (a == "--max-acc-ram" && i + 1 < argc) {
            opts.max_acc_ram_gib = std::atof(argv[++i]);
        } else if (a == "--cpu-only") {
            opts.cpu_only = true;
        } else if (a == "-v" || a == "--verbose") {
            opts.verbose = true;
        } else {
            fprintf(stderr, "ERROR: unknown argument '%s'\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!has_tokens) {
        if (cal_tier == "moe4m" || cal_tier == "flagship") {
            opts.n_tokens = 4194304;
        } else {
            opts.n_tokens = 1048576;
        }
    }

    if (!merge_inputs.empty()) {
        if (opts.out_path.empty()) {
            fprintf(stderr, "ERROR: --merge-cal requires -o/--out <out.ampcal>\n");
            return 1;
        }
        std::string merr;
        if (!amp::amp_merge_calibrations(merge_inputs, opts.out_path, &merr)) {
            fprintf(stderr, "[llama-amp-cal] MERGE ERROR: %s\n", merr.c_str());
            return 2;
        }
        return 0;
    }

    if (opts.model_path.empty() || opts.out_path.empty()) {
        fprintf(stderr, "ERROR: -m/--model and -o/--out are required\n");
        print_usage(argv[0]);
        return 1;
    }

    const amp::AmpCalSummary res = amp::amp_run_calibration(opts);
    if (!res.ok) {
        fprintf(stderr, "[llama-amp-cal] ERROR: %s\n", res.error_msg.c_str());
        return 2;
    }
    if (opts.depth_sched.enabled) {
        printf("[llama-amp-cal] DEPTH-SAMPLE band=%s docs=%u sampled=%llu prefill=%llu probe_positions=%llu\n",
               amp::amp_depth_schedule_str(opts.depth_sched).c_str(), res.depth_docs_used,
               (unsigned long long) res.depth_sampled_tokens, (unsigned long long) res.depth_prefill_tokens,
               (unsigned long long) res.depth_probe_positions);
    }

    printf("[llama-amp-cal] DONE in %.2f s | arch=%s | tokens=%llu (deep=%llu@%d, selfgen=%llu) | ub=%d | %.0f tok/s | "
           "tensors=%u | groups=%u | pis=%u | swiglu=%u | head_norm=%u | probes=%u -> %s\n",
           res.elapsed_sec,
           res.arch.c_str(),
           (unsigned long long) res.tokens_processed,
           (unsigned long long) res.deep_tokens_processed,
           res.deep_ctx_achieved,
           (unsigned long long) res.self_gen_tokens_generated,
           res.ub_used,
           res.cal_tokens_per_sec,
           res.n_tensors,
           res.n_hess_groups,
           res.n_pis_groups,
           res.n_swiglu_trips,
           res.n_head_folds,
           res.n_probes,
           opts.out_path.c_str());
    return 0;
}
