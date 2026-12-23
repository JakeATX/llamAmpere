#include "amp_cal_engine.h"

#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>

static bool cal_parse_i64(const char * s, int64_t & out) {
    if (!s || !s[0] || std::isspace((unsigned char) s[0])) return false;
    errno = 0;
    char * endp = nullptr;
    const long long v = std::strtoll(s, &endp, 10);
    if (!endp || endp == s || *endp != '\0' || errno == ERANGE) return false;
    out = (int64_t) v;
    return true;
}

static bool cal_parse_i32(const char * s, int32_t & out) {
    int64_t v = 0;
    if (!cal_parse_i64(s, v) || v < INT32_MIN || v > INT32_MAX) return false;
    out = (int32_t) v;
    return true;
}

static bool cal_parse_f64(const char * s, double & out) {
    if (!s || !s[0] || std::isspace((unsigned char) s[0])) return false;
    errno = 0;
    char * endp = nullptr;
    const double v = std::strtod(s, &endp);
    if (!endp || endp == s || *endp != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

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
           "  -f, --file <path>          Calibration text file; strongly recommended for release builds (default: built-in procedural 40/25/20/15 + 100K smoke-test corpus)\n"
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
           "  --cpu-moe                  Keep routed expert tensors in host memory, offload everything else (same layout as llama.cpp --cpu-moe; -ngl 99 unless -ngl is given)\n"
           "  --vram-budget <GiB>        Optional VRAM cap per GPU during auto-ngl\n"
           "  -t, --threads <N>          CPU threads (default: auto)\n"
           "  --probe / --no-probe       Run fast forward-only sensitivity probe (default: ON)\n"
           "  --probe-metric <m>         Probe objective: kld (default), ear50, ear100, sampler-ear, kl-p999\n"
           "  --probe-raw-mean           Use untrimmed raw weighted mean in Pass-2 probe (default: 99th-pct Winsorized)\n"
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
           "  --ckpt-every-tokens <N>    Optional token-count checkpoint trigger every N calibration tokens (default: 0 = off; uses --ckpt-every-min)\n"
           "  --ckpt-every-min <M>       Wall-clock checkpoint interval in minutes (default: 30; 0 = off). Default mode also floors the interval at 20x the last write time (<=5%% overhead)\n"
           "  --resume <file.ckpt>       Continue Pass 1 from a checkpoint (refuses if model/corpus/options differ). A compatible <out>.ckpt is resumed automatically\n"
           "  --source-degraded          Treat the --reuse-hess source as degraded although its header has no flag (legacy files, e.g. a calibration that accepted repeated evidence); the result is flagged; needs --allow-degraded-cal\n"
           "  --require-deep             The deep-context slice must be allocated and reach >= half of --deep-ctx; --allow-degraded-cal does not waive it (result then written as .degraded)\n"
           "  --keep-ckpt                Keep <out>.ckpt after the final .ampcal is written (verify the output, then delete it yourself)\n"
           "  --legacy-resources         Pre-checkpoint resource policy: threads = hw/2, no VRAM rebalance, loader's own device split, internal ub ladder untouched\n"
           "  --ckpt-strict              Stop safely (error, last checkpoint kept) if a checkpoint cannot be written or the disk cannot hold the checkpoint peak; default: warn and carry on\n"
           "  --merge-slices <a.ampcal> <b.ampcal> [more...]  Merge token-slice calibrations of the SAME model/layers/options (different token ranges) into -o:\n"
           "                             Hessians weighted by tokens (per expert by counts), counts and gate sums added. Exact for unweighted runs; see README\n"
           "  --no-ckpt                  Disable Pass-1 checkpointing (not recommended for long runs)\n"
           "  --allow-degraded-cal       Accept repeated corpus text, a missing deep-context slice or short --self-gen (loud line; default: error)\n"
           "  --cal-all-outputs          Request an output row for every calibration token (automatic for qwen4exp)\n"
           "  --allow-incomplete-routed-cal  Write the .ampcal even if a routed layer has no group, zero route mass or no gate mass (loud line)\n"
           "  --hessdown-select <sel>    HESSDOWN targeted pass: accumulate ONLY full per-expert X^T X (fp32) for the ffn_down_exps (layer, expert)\n"
           "                             pairs of a llama-hessdown-rank selection; needs --no-probe; -o gets MOE_SUBSET_FULL groups only (encoder overlay)\n"
           "  --hessdown-shard <i/n>     Keep selection ranks r with r %% n == i (one pass per shard when the accumulators exceed host RAM)\n"
           "  --hessdown-buf-rows <N>    Rows buffered per selected expert before one rank-N update (default 128)\n"
           "  --cpu-only                 Disable CUDA and run pure CPU\n"
           "  -v, --verbose              Verbose per-chunk and per-probe logging\n"
           "\nCheckpointing : Pass 1 state (up to ~40 GiB of Hessians) is streamed to <out>.ckpt\n"
           "(tmp + rename; the previous one is kept until the new one is whole; free disk is checked first and a failure only warns). Resume =\n"
           "re-run the SAME command line (the <out>.ckpt is picked up) or add --resume <out>.ckpt. The checkpoint is removed after the final .ampcal\n"
           "is written; if an end-of-run check fails the result is written as <out>.degraded (header-flagged) and the checkpoint is kept.\n\n"
           "  -h, --help                 Show this help\n",
           prog);
}

int main(int argc, char ** argv) {
    amp::AmpCalOptions opts;
    std::vector<std::string> merge_inputs;
    std::vector<std::string> slice_inputs;
    std::string cal_tier = "standard";
    bool has_tokens = false;
    bool has_hessdown_option = false;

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
            if (!cal_parse_i64(argv[++i], opts.n_tokens) || opts.n_tokens <= 0) {
                fprintf(stderr, "ERROR: --tokens expects a positive integer (got '%s')\n", argv[i]);
                return 2;
            }
            has_tokens = true;
        } else if ((a == "--chunk" || a == "--ub") && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], opts.chunk_size) || opts.chunk_size <= 0) {
                fprintf(stderr, "ERROR: %s expects a positive integer (got '%s')\n", a.c_str(), argv[i]);
                return 2;
            }
        } else if (a == "--calib-mix" && i + 1 < argc) {
            const std::string m = argv[++i];
            if (m == "legacy") opts.legacy_mix = true;
            else if (m == "v2") opts.legacy_mix = false;
            else {
                fprintf(stderr, "ERROR: --calib-mix must be 'v2' or 'legacy' (got '%s')\n", m.c_str());
                return 1;
            }
        } else if (a == "--deep-frac" && i + 1 < argc) {
            if (!cal_parse_f64(argv[++i], opts.deep_frac) || opts.deep_frac < 0.0 || opts.deep_frac > 1.0) {
                fprintf(stderr, "ERROR: --deep-frac expects a finite number in [0, 1] (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--deep-ctx" && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], opts.deep_ctx_len) || opts.deep_ctx_len < 0) {
                fprintf(stderr, "ERROR: --deep-ctx expects a non-negative integer (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--depth-sample" && i + 1 < argc) {
            std::string derr;
            if (!amp::amp_parse_depth_schedule(argv[++i], opts.depth_sched, &derr)) {
                fprintf(stderr, "ERROR: %s\n", derr.c_str());
                return 1;
            }
        } else if (a == "--depth-win" && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], opts.depth_win) || opts.depth_win < 16) {
                fprintf(stderr, "ERROR: --depth-win must be an integer >= 16\n");
                return 1;
            }
        } else if (a == "--depth-no-probe") {
            opts.depth_probe = false;
        } else if (a == "--depth-probe-span" && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], opts.depth_probe_span) || opts.depth_probe_span < 32) {
                fprintf(stderr, "ERROR: --depth-probe-span must be an integer >= 32\n");
                return 1;
            }
        } else if (a == "--depth-probe-docs" && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], opts.depth_probe_docs) || opts.depth_probe_docs < 1) {
                fprintf(stderr, "ERROR: --depth-probe-docs must be an integer >= 1\n");
                return 1;
            }
        } else if (a == "--self-gen") {
            opts.self_gen = true;
        } else if (a == "--self-gen-tokens" && i + 1 < argc) {
            if (!cal_parse_i64(argv[++i], opts.self_gen_tokens) || opts.self_gen_tokens < 0) {
                fprintf(stderr, "ERROR: --self-gen-tokens expects a non-negative integer (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--self-gen-out" && i + 1 < argc) {
            opts.self_gen_out_path = argv[++i];
        } else if ((a == "-ngl" || a == "--gpu-layers") && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], opts.n_gpu_layers) || opts.n_gpu_layers < -1) {
                fprintf(stderr, "ERROR: %s expects an integer >= -1 (got '%s')\n", a.c_str(), argv[i]);
                return 2;
            }
        } else if (a == "--cpu-moe") {
            opts.cpu_moe = true;
        } else if (a == "--vram-budget" && i + 1 < argc) {
            if (!cal_parse_f64(argv[++i], opts.vram_budget_gib) || opts.vram_budget_gib < 0.0) {
                fprintf(stderr, "ERROR: --vram-budget expects a non-negative finite number (got '%s')\n", argv[i]);
                return 2;
            }
        } else if ((a == "-t" || a == "--threads") && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], opts.n_threads) || opts.n_threads < 0) {
                fprintf(stderr, "ERROR: %s expects a non-negative integer (got '%s')\n", a.c_str(), argv[i]);
                return 2;
            }
        } else if (a == "--probe") {
            opts.run_probe = true;
        } else if (a == "--no-probe") {
            opts.run_probe = false;
        } else if (a == "--probe-raw-mean") {
            opts.probe_raw_mean = true;
        } else if (a == "--no-ckpt") {
            opts.ckpt_enable = false;
        } else if (a == "--source-degraded") {
            opts.source_degraded = true;
        } else if (a == "--require-deep") {
            opts.require_deep = true;
        } else if (a == "--keep-ckpt") {
            opts.ckpt_keep = true;
        } else if (a == "--legacy-resources") {
            opts.legacy_resources = true;
        } else if (a == "--ckpt-strict") {
            opts.ckpt_strict = true;
        } else if (a == "--merge-slices") {
            while (i + 1 < argc && argv[i + 1][0] != '-') slice_inputs.emplace_back(argv[++i]);
            if (slice_inputs.size() < 2) { fprintf(stderr, "ERROR: --merge-slices requires at least 2 input .ampcal paths\n"); return 1; }
        } else if (a == "--ckpt-every-tokens" && i + 1 < argc) {
            if (!cal_parse_i64(argv[++i], opts.ckpt_every_tokens) || opts.ckpt_every_tokens < 0) {
                fprintf(stderr, "ERROR: --ckpt-every-tokens expects a non-negative integer (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--ckpt-every-min" && i + 1 < argc) {
            double mins = 0.0;
            if (!cal_parse_f64(argv[++i], mins) || mins < 0.0) {
                fprintf(stderr, "ERROR: --ckpt-every-min expects a non-negative finite number (got '%s')\n", argv[i]);
                return 2;
            }
            opts.ckpt_every_sec = mins * 60.0;
            opts.ckpt_every_sec_explicit = true;
        } else if (a == "--hessdown-select" && i + 1 < argc) {
            has_hessdown_option = true;
            opts.hessdown_select_path = argv[++i];
        } else if (a == "--hessdown-shard" && i + 1 < argc) {
            const std::string spec = argv[++i];
            int si = -1, sn = -1;
            has_hessdown_option = true;
            std::istringstream in(spec);
            char slash;
            if (!(in >> si >> slash >> sn) || !in.eof() || slash != '/' || sn < 1 || si < 0 || si >= sn) {
                fprintf(stderr, "ERROR: --hessdown-shard expects i/n with 0 <= i < n (got '%s')\n", spec.c_str());
                return 1;
            }
            opts.hessdown_shard_i = si;
            opts.hessdown_shard_n = sn;
        } else if (a == "--hessdown-buf-rows" && i + 1 < argc) {
            has_hessdown_option = true;
            std::istringstream in(argv[++i]);
            if (!(in >> opts.hessdown_buf_rows) || !in.eof()) {
                fprintf(stderr, "ERROR: invalid --hessdown-buf-rows\n");
                return 1;
            }
        } else if (a == "--resume" && i + 1 < argc) {
            opts.resume_path = argv[++i];
        } else if (a == "--allow-degraded-cal") {
            opts.allow_degraded_cal = true;
        } else if (a == "--cal-all-outputs") {
            opts.cal_all_outputs = true;
        } else if (a == "--allow-incomplete-routed-cal") {
            opts.allow_incomplete_routed_cal = true;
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
            if (!cal_parse_i32(argv[++i], opts.sampler_top_k) || opts.sampler_top_k <= 0) {
                fprintf(stderr, "ERROR: --sampler-top-k expects a positive integer (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--sampler-temp" && i + 1 < argc) {
            if (!cal_parse_f64(argv[++i], opts.sampler_temp) || opts.sampler_temp <= 0.0) {
                fprintf(stderr, "ERROR: --sampler-temp expects a positive finite number (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--sampler-top-p" && i + 1 < argc) {
            if (!cal_parse_f64(argv[++i], opts.sampler_top_p) || opts.sampler_top_p <= 0.0 || opts.sampler_top_p > 1.0) {
                fprintf(stderr, "ERROR: --sampler-top-p expects a finite number in (0, 1] (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--sampler-min-p" && i + 1 < argc) {
            if (!cal_parse_f64(argv[++i], opts.sampler_min_p) || opts.sampler_min_p < 0.0 || opts.sampler_min_p > 1.0) {
                fprintf(stderr, "ERROR: --sampler-min-p expects a finite number in [0, 1] (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--probe-tokens" && i + 1 < argc) {
            if (!cal_parse_i64(argv[++i], opts.probe_tokens) || opts.probe_tokens < 0) {
                fprintf(stderr, "ERROR: --probe-tokens expects a non-negative integer (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--probe-max" && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], opts.probe_max_count) || opts.probe_max_count < 0) {
                fprintf(stderr, "ERROR: --probe-max expects a non-negative integer (got '%s')\n", argv[i]);
                return 2;
            }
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
            if (!cal_parse_i64(argv[++i], opts.max_full_k) || opts.max_full_k < 0) {
                fprintf(stderr, "ERROR: --max-full-k expects a non-negative integer (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--moe-small-k" && i + 1 < argc) {
            if (!cal_parse_i64(argv[++i], opts.moe_small_k_cap) || opts.moe_small_k_cap < 0) {
                fprintf(stderr, "ERROR: --moe-small-k expects a non-negative integer (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--max-acc-ram" && i + 1 < argc) {
            if (!cal_parse_f64(argv[++i], opts.max_acc_ram_gib) || opts.max_acc_ram_gib < 0.0) {
                fprintf(stderr, "ERROR: --max-acc-ram expects a non-negative finite number (got '%s')\n", argv[i]);
                return 2;
            }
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

    if (has_hessdown_option && (opts.hessdown_select_path.empty() || !merge_inputs.empty() || !slice_inputs.empty())) {
        fprintf(stderr, "ERROR: HESSDOWN options require --hessdown-select and cannot be used with merge modes\n");
        return 1;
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

    if (!slice_inputs.empty()) {
        if (opts.out_path.empty()) { fprintf(stderr, "ERROR: --merge-slices requires -o/--out <out.ampcal>\n"); return 1; }
        std::string merr;
        if (!amp::amp_merge_token_slices(slice_inputs, opts.out_path, &merr)) {
            fprintf(stderr, "[llama-amp-cal] SLICE MERGE ERROR: %s\n", merr.c_str());
            return 2;
        }
        return 0;
    }

    if (opts.model_path.empty() || opts.out_path.empty()) {
        fprintf(stderr, "ERROR: -m/--model and -o/--out are required\n");
        print_usage(argv[0]);
        return 1;
    }

    if (!opts.ckpt_enable) {
        fprintf(stderr, "[llama-amp-cal] WARNING *** --no-ckpt: this run writes NO checkpoint; a failure at any point loses everything. ***\n");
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
