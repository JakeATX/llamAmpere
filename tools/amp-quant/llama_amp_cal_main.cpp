#include "amp_cal_engine.h"
#include "amp_cal_preset.h"
#include "amp_floor_meter.h"
#include "amp_log_filter.h"
#include "amp_yaqa.h"

#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>

#include "gguf.h"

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

// Stage 1 handoff: measured probes of the written .ampcal -> per-weight sensitivity file for the floor meter
// (llama-amp-floor-meter --sens / llama-amp-quantize --floor-sens) plus the per-group / per-depth sensitivity map.
static bool write_probe_sens(const amp::AmpCalOptions & opts, const std::string & sens_path, std::string * err) {
    amp::AmpCalReader rd;
    if (!rd.open(opts.out_path, err)) return false;
    amp::AmpModelSource src;
    if (!amp::amp_inspect_model_sources(opts.model_path, opts.ple_path, src, err)) return false;
    std::unordered_map<std::string, double> params;
    for (const auto & sp : src.split_paths) {
        struct ggml_context * mc = nullptr;
        gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ &mc };
        gguf_context * g = gguf_init_from_file(sp.c_str(), gp);
        if (!g) { if (err) *err = "cannot read GGUF header '" + sp + "'"; return false; }
        for (ggml_tensor * t = ggml_get_first_tensor(mc); t; t = ggml_get_next_tensor(mc, t)) {
            params[ggml_get_name(t)] = (double) ggml_nelements(t);
        }
        gguf_free(g);
        ggml_free(mc);
    }
    std::vector<amp::AmpFloorProbe> pr;
    size_t n_skip = 0;
    for (const auto & p : rd.meta().probes) {
        if (!p.is_measured_ok()) { ++n_skip; continue; }
        pr.push_back(amp::amp_floor_probe(p));
    }
    std::vector<amp::AmpFloorProbeSens> sens;
    if (!amp::amp_floor_sens_from_probes(pr, params, sens, err)) return false;
    char hdr[512];
    snprintf(hdr, sizeof hdr, "stage-1 sensitivities from %s\nmodel %s, %llu calibration tokens, %zu probes used, %zu not measured",
             opts.out_path.c_str(), opts.model_path.c_str(), (unsigned long long) rd.meta().n_tokens_cal, sens.size(), n_skip);
    if (!amp::amp_floor_write_sens(sens_path, sens, hdr, err)) return false;
    amp::amp_floor_print_sens_map(sens, (int32_t) rd.meta().n_layers, 8, stdout);
    printf("[llama-amp-cal] SENS %zu tensors -> %s (feed to llama-amp-floor-meter --sens / llama-amp-quantize --floor-sens)\n",
           sens.size(), sens_path.c_str());
    if (n_skip) printf("[llama-amp-cal] SENS %zu probe record(s) not measured (skipped / failed): those tensors keep the group prior\n", n_skip);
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
           "  --cal-preset <lang>-1m|4m  Select a multilingual primary-language calibration pack (zh-hans, yue, es, ru, ja, ko, fr, de, it, ar x 1m|4m)\n"
           "  --cal-pack-dir <dir>       Directory containing calibration packs for --cal-preset (default: AMP_CAL_PACK_DIR or ~/ampint_cal_packs)\n"
           "  --list-cal-presets         Print all supported --cal-preset names, token sizes, and relative paths and exit\n"
           "  --probe-file <path>        Optional dedicated multi-domain text file for Pass-2 sensitivity probe\n"
           "  --cal-tier <t>             Calibration token preset: standard (1M, default) | moe4m (4M) | flagship (4M) |\n"
           "                             coarse (Stage 1: 64K tokens, diagonal-only, no deep-context slice, probes on, writes <out>.sens.txt)\n"
           "  --coarse-cal               Same as --cal-tier coarse. Stage 1 of the default encode workflow: a minutes-scale\n"
           "                             per-channel importance + per-tensor sensitivity map (< 50 MB) for recipe exploration\n"
           "                             with --scalar-sketch; the full 1M calibration is only needed for the final trellis encode\n"
           "  --sens-out <path>          Write per-weight sensitivities from the measured probes ('<tensor> <s>' lines for\n"
           "                             llama-amp-floor-meter --sens / llama-amp-quantize --floor-sens) and print the map\n"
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
           "  --compute-q-flip           Compute smooth quadratic Mode-A Q_flip per probed tensor and write durable <out>.qflip.tsv sidecar\n"
           "  --flip-cal-sigma <float>   Margin noise scale sigma0 in nats for --compute-q-flip (default: 0.65)\n"
           "  --flip-cal-nu <float>      Student-t tail df nu for --compute-q-flip (default: 3.5; >=1e5 Gaussian)\n"
           "  --flip-cal-p-lo <float>    Smoothstep lower confidence ramp p_lo (default: 0.80)\n"
           "  --flip-cal-p-hi <float>    Smoothstep upper confidence ramp p_hi (default: 0.90)\n"
           "  --flip-cal-topk <1..16>    Number of top rivals for Q_flip (default: 8)\n"
           "  --flip-cal-mcut <float>    Optional hard margin cutoff m > mcut*sigma0 (default: 0 = off)\n"
           "  --sampler-top-k <N>        Runtime sampler top-k for sampler-ear probe (default: 20)\n"
           "  --sampler-temp <float>     Runtime sampler temperature (default: 1.0)\n"
           "  --sampler-top-p <float>    Runtime sampler top-p (default: 0.95)\n"
           "  --sampler-min-p <float>    Runtime sampler min-p (default: 0.0)\n"
           "  --probe-tokens <N>         Tokens used for sensitivity probing (default: 4096)\n"
           "  --probe-max-pos <N>        Max scored probe positions (default: 512; liftable up to RAM budget, max 16384)\n"
           "  --probe-max <N>            Max tensors to directly probe (0 = all, default: 0)\n"
           "  --probe-long-ctx <N>       Continuous document window (default 2048, 0 disables)\n"
           "  --probe-long-frac <f>      Fraction of scored positions at long context (default: 0.25; 0 disables)\n"
           "  --probe-diff-mult <M>      Differenced probe: probe each tensor at rel_mse and M x rel_mse and keep the slope,\n"
           "                             which cancels the forward-pass rounding floor (default: 10; 0 disables)\n"
           "  --probe-stratified         Stratified probe panel covering all depth bands x projection roles (up/gate/down/attn/router/shared/ssm/output)\n"
           "  --probe-bands <N>          Number of depth bands for --probe-stratified (default: 4)\n"
           "  --fisher-trace-sens <path> Stage-1 scalable trace-only Fisher downstream sensitivity pass -> <path> (bypasses coupled-ALS & dense A/B)\n"
           "  --fisher-only              Run ONLY trace-only Fisher sensitivity (no Pass-1 Hessians / no .ampcal required; needs --fisher-trace-sens)\n"
           "  --fisher-tokens <N>        Tokens for --fisher-trace-sens (default: 8192)\n"
           "  --fisher-draws <1..8>      Independent full-vocab softmax draws per token for --fisher-trace-sens (default: 2)\n"
           "  --fisher-seq-len <N>       Sequence length for --fisher-trace-sens (default: 256)\n"
           "  --tmask                    -f / --probe-file are masked agent sessions (tmask_build.py): the Pass-2 probe scores\n"
           "                             only model-written (assistant) positions; Pass-1 Hessians still use every token (default: off)\n"
           "  --agentic-weight           Enable 4x structural/tool/code/<think> token weighting + 3x high-entropy probe weighting\n"
           "  --structural-weight <W>    Weight multiplier [1..16] for tool/JSON/code/<think> tokens in Hessian & probe (default: 1.0)\n"
           "  --entropy-weight <W>       Weight multiplier [1..16] for high-entropy branching tokens in probe (default: 1.0)\n"
           "  --entropy-nats <H>         Entropy threshold in nats for --entropy-weight (default: 1.5)\n"
           "  --compact-cal              Diagonal-only compact calibration (small disk footprint)\n"
           "  --moe-pool-aligned         Layer-pool aligned MoE input Hessians (ffn_up/ffn_gate -> shared H + per-expert diag; default: ON)\n"
           "  --no-moe-pool-aligned      Disable layer-pooled MoE input Hessians (legacy per-expert full H when K <= --moe-small-k)\n"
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
           "  --stream-layers            Layer-by-layer GPU streaming calibration: 1 pass, 1 layer in VRAM, zero Hessian demotions, atomic per-layer checkpoints\n"
           "  --stream-cache-dir <dir>   Directory for ping-pong hidden-state files when streaming spills off RAM (default: <out>.streamcache)\n"
           "  --stream-dtype <t>         Hidden-state cache dtype for --stream-layers: f32 (default, exact parity) | fp16 | bf16\n"
           "  --allow-degraded-cal       Accept repeated corpus text, a missing deep-context slice or short --self-gen (loud line; default: error)\n"
           "  --cal-all-outputs          Request an output row for every calibration token (automatic for models with routed experts)\n"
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
    amp::amp_install_log_filter(argc, argv);
    amp::AmpCalOptions opts;
    std::vector<std::string> merge_inputs;
    std::vector<std::string> slice_inputs;
    std::string cal_tier = "standard";
    bool has_cal_tier = false;
    std::string cal_preset;
    std::string cal_pack_dir;
    bool has_tokens = false;
    bool has_deep_frac = false;
    bool has_long_frac = false;
    bool has_diff_mult = false;
    std::string sens_out;
    bool has_hessdown_option = false;
    std::string fisher_sens_out;
    bool fisher_only = false;
    int64_t fisher_tokens = 8192;
    int32_t fisher_draws = 2;
    int32_t fisher_seq_len = 256;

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
        } else if (a == "--cal-preset" && i + 1 < argc) {
            cal_preset = argv[++i];
        } else if (a == "--cal-pack-dir" && i + 1 < argc) {
            cal_pack_dir = argv[++i];
        } else if (a == "--list-cal-presets") {
            amp::amp_print_cal_presets(stdout);
            return 0;
        } else if (a == "--probe-file" && i + 1 < argc) {
            opts.probe_text_path = argv[++i];
        } else if (a == "--cal-tier" && i + 1 < argc) {
            cal_tier = argv[++i];
            has_cal_tier = true;
            if (cal_tier != "standard" && cal_tier != "moe4m" && cal_tier != "flagship" && cal_tier != "coarse") {
                fprintf(stderr, "ERROR: --cal-tier must be 'standard', 'moe4m', 'flagship' or 'coarse' (got '%s')\n", cal_tier.c_str());
                return 1;
            }
        } else if (a == "--coarse-cal") {
            cal_tier = "coarse";
            has_cal_tier = true;
        } else if (a == "--sens-out" && i + 1 < argc) {
            sens_out = argv[++i];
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
            has_deep_frac = true;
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
        } else if (a == "--stream-layers") {
            opts.stream_layers = true;
        } else if (a == "--stream-cache-dir" && i + 1 < argc) {
            opts.stream_cache_dir = argv[++i];
        } else if (a == "--stream-dtype" && i + 1 < argc) {
            const std::string dt = argv[++i];
            if (dt != "f32" && dt != "fp16" && dt != "bf16") {
                fprintf(stderr, "ERROR: --stream-dtype must be f32|fp16|bf16 (got '%s')\n", dt.c_str());
                return 2;
            }
            opts.stream_dtype = dt;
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
        } else if (a == "--probe-long-ctx" && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], opts.probe_long_ctx) || opts.probe_long_ctx < 0) {
                fprintf(stderr, "ERROR: --probe-long-ctx expects a non-negative integer\n");
                return 2;
            }
        } else if (a == "--probe-long-frac" && i + 1 < argc) {
            has_long_frac = true;
            if (!cal_parse_f64(argv[++i], opts.probe_long_frac) || opts.probe_long_frac < 0.0 || opts.probe_long_frac > 1.0) {
                fprintf(stderr, "ERROR: --probe-long-frac expects a finite number in [0, 1]\n");
                return 2;
            }
        } else if (a == "--probe-diff-mult" && i + 1 < argc) {
            opts.probe_diff_mult = std::atof(argv[++i]);
            has_diff_mult = true;
            if (!(opts.probe_diff_mult == 0.0 || (opts.probe_diff_mult > 1.0 && opts.probe_diff_mult <= 64.0))) {
                fprintf(stderr, "ERROR: --probe-diff-mult expects 0 (off) or a value in (1, 64] (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--probe-max" && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], opts.probe_max_count) || opts.probe_max_count < 0) {
                fprintf(stderr, "ERROR: --probe-max expects a non-negative integer (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--compute-q-flip" || a == "--flip-aware-cal") {
            opts.compute_q_flip = true;
        } else if (a == "--flip-cal-sigma" && i + 1 < argc) {
            if (!cal_parse_f64(argv[++i], opts.flip_margin_gate.sigma0) || !(opts.flip_margin_gate.sigma0 > 1e-6)) {
                fprintf(stderr, "ERROR: --flip-cal-sigma expects a positive finite number\n");
                return 2;
            }
        } else if (a == "--flip-cal-nu" && i + 1 < argc) {
            if (!cal_parse_f64(argv[++i], opts.flip_margin_gate.nu) || !(opts.flip_margin_gate.nu > 0.5)) {
                fprintf(stderr, "ERROR: --flip-cal-nu expects a finite number > 0.5\n");
                return 2;
            }
        } else if (a == "--flip-cal-p-lo" && i + 1 < argc) {
            if (!cal_parse_f64(argv[++i], opts.flip_margin_gate.p_lo) || opts.flip_margin_gate.p_lo < 0.0 || opts.flip_margin_gate.p_lo > 1.0) {
                fprintf(stderr, "ERROR: --flip-cal-p-lo expects a value in [0, 1]\n");
                return 2;
            }
        } else if (a == "--flip-cal-p-hi" && i + 1 < argc) {
            if (!cal_parse_f64(argv[++i], opts.flip_margin_gate.p_hi) || opts.flip_margin_gate.p_hi < 0.0 || opts.flip_margin_gate.p_hi > 1.0) {
                fprintf(stderr, "ERROR: --flip-cal-p-hi expects a value in [0, 1]\n");
                return 2;
            }
        } else if (a == "--flip-cal-topk" && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], opts.flip_margin_gate.top_k) || opts.flip_margin_gate.top_k < 1 || opts.flip_margin_gate.top_k > amp::AMP_MARGIN_GATE_MAX_K) {
                fprintf(stderr, "ERROR: --flip-cal-topk expects an integer in [1, %d]\n", amp::AMP_MARGIN_GATE_MAX_K);
                return 2;
            }
        } else if (a == "--flip-cal-mcut" && i + 1 < argc) {
            if (!cal_parse_f64(argv[++i], opts.flip_margin_gate.m_cut_mult) || opts.flip_margin_gate.m_cut_mult < 0.0) {
                fprintf(stderr, "ERROR: --flip-cal-mcut expects a finite number >= 0\n");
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
        } else if (a == "--moe-pool-aligned") {
            opts.moe_pool_aligned = true;
        } else if (a == "--no-moe-pool-aligned") {
            opts.moe_pool_aligned = false;
        } else if (a == "--probe-max-pos" && i + 1 < argc) {
            if (!cal_parse_i64(argv[++i], opts.probe_max_positions) || opts.probe_max_positions <= 0 || opts.probe_max_positions > 16384) {
                fprintf(stderr, "ERROR: --probe-max-pos expects an integer in [1, 16384] (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--probe-stratified") {
            opts.probe_stratified = true;
        } else if (a == "--probe-bands" && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], opts.probe_bands) || opts.probe_bands < 1 || opts.probe_bands > 64) {
                fprintf(stderr, "ERROR: --probe-bands expects an integer in [1, 64] (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--fisher-trace-sens" && i + 1 < argc) {
            fisher_sens_out = argv[++i];
        } else if (a == "--fisher-only") {
            fisher_only = true;
        } else if (a == "--fisher-tokens" && i + 1 < argc) {
            if (!cal_parse_i64(argv[++i], fisher_tokens) || fisher_tokens <= 0) {
                fprintf(stderr, "ERROR: --fisher-tokens expects a positive integer (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--fisher-draws" && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], fisher_draws) || fisher_draws < 1 || fisher_draws > 8) {
                fprintf(stderr, "ERROR: --fisher-draws expects an integer in [1, 8] (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (a == "--fisher-seq-len" && i + 1 < argc) {
            if (!cal_parse_i32(argv[++i], fisher_seq_len) || fisher_seq_len < 16 || fisher_seq_len > 8192) {
                fprintf(stderr, "ERROR: --fisher-seq-len expects an integer in [16, 8192] (got '%s')\n", argv[i]);
                return 2;
            }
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

    if (!cal_pack_dir.empty() && cal_preset.empty()) {
        fprintf(stderr, "ERROR: --cal-pack-dir requires --cal-preset <lang>-1m|4m\n");
        return 2;
    }
    if (!cal_preset.empty()) {
        if (!opts.calib_text_path.empty()) {
            fprintf(stderr, "ERROR: --cal-preset '%s' cannot be combined with -f/--file '%s' (choose one)\n",
                    cal_preset.c_str(), opts.calib_text_path.c_str());
            return 2;
        }
        amp::AmpCalPresetInfo pinfo;
        std::string resolved;
        std::string perr;
        if (!amp::amp_resolve_cal_preset_path(cal_preset, cal_pack_dir, pinfo, resolved, &perr)) {
            fprintf(stderr, "ERROR: %s\n", perr.c_str());
            return 2;
        }
        opts.calib_text_path = resolved;
        if (!has_cal_tier) cal_tier = pinfo.cal_tier;
        if (!has_tokens && cal_tier != "coarse") {
            opts.n_tokens = pinfo.target_tokens;
            has_tokens = true;
        }
        printf("[llama-amp-cal] Calibration preset '%s' (%s): file='%s' tokens=%lld tier=%s\n",
               pinfo.name.c_str(), pinfo.lang_display.c_str(), resolved.c_str(),
               (long long) opts.n_tokens, cal_tier.c_str());
    }

    const bool coarse = cal_tier == "coarse";
    if (!has_tokens) {
        if (cal_tier == "moe4m" || cal_tier == "flagship") {
            opts.n_tokens = 4194304;
        } else if (coarse) {
            opts.n_tokens = 65536;
        } else {
            opts.n_tokens = 1048576;
        }
    }

    if (coarse) {
        // Stage 1: diagonal statistics + measured per-tensor probes only. No 100K deep slice (it alone would be larger than
        // the whole 64K budget); the probe still runs on every eligible tensor.
        opts.compact_cal = true;
        if (!has_deep_frac) opts.deep_frac = 0.0;
        // Global defaults already enable long-context (0.25) and differenced (10x) probing across
        // standard/moe4m/flagship/coarse unless explicitly overridden (0 = kill switch).
        if (!has_long_frac) opts.probe_long_frac = 0.25;
        if (!has_diff_mult) opts.probe_diff_mult = 10.0;
        if (!opts.run_probe) {
            fprintf(stderr, "ERROR: --coarse-cal needs the sensitivity probe (drop --no-probe)\n");
            return 1;
        }
        if (opts.n_tokens < 32768 || opts.n_tokens > 65536) {
            fprintf(stderr, "[llama-amp-cal] WARNING: --coarse-cal with --tokens %lld (Stage 1 is specified for 32768..65536)\n",
                    (long long) opts.n_tokens);
        }
        if (opts.calib_text_path.empty()) {
            fprintf(stderr, "[llama-amp-cal] WARNING: --coarse-cal without -f: the built-in corpus has no Japanese/Chinese/math; "
                            "use the balanced Stage 1 corpus (tools/amp-quant/stage1_corpus.py)\n");
        }
        if (sens_out.empty() && !opts.out_path.empty()) sens_out = opts.out_path + ".sens.txt";
        if (const char * e = std::getenv("AMP_CAL_PROBE_REL_MSE")) {   // diagnostic: probe strength (linearity checks)
            const double v = std::atof(e);
            if (v > 0.0 && v < 1.0) { opts.probe_rel_mse = v; printf("[llama-amp-cal] probe rel_mse overridden to %.6g (AMP_CAL_PROBE_REL_MSE)\n", v); }
        }
        printf("[llama-amp-cal] STAGE1 coarse: tokens=%lld compact(diag)=1 deep_frac=%.2f probe_tokens=%lld probe_rel_mse=%.6g diff_mult=%.6g sens=%s\n",
               (long long) opts.n_tokens, opts.deep_frac, (long long) opts.probe_tokens, opts.probe_rel_mse, opts.probe_diff_mult, sens_out.c_str());
    }
    if (!sens_out.empty() && !opts.run_probe) {
        fprintf(stderr, "ERROR: --sens-out needs the sensitivity probe (drop --no-probe)\n");
        return 1;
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

    auto run_fisher_trace_pass = [&](const std::string & cal_path_opt) -> int {
        amp::AmpYaqaOptions yopts;
        yopts.model_path          = opts.model_path;
        yopts.ple_path            = opts.ple_path;
        yopts.cal_path            = cal_path_opt;
        yopts.calib_text_path     = !opts.probe_text_path.empty() ? opts.probe_text_path : opts.calib_text_path;
        yopts.trace_only          = true;
        yopts.include_output_head = true;
        yopts.sens_out_path       = fisher_sens_out;
        yopts.n_tokens            = fisher_tokens;
        yopts.yaqa_draws          = fisher_draws;
        yopts.seq_len             = fisher_seq_len;
        yopts.n_gpu_layers        = opts.n_gpu_layers;
        yopts.vram_budget_gib     = opts.vram_budget_gib;
        yopts.n_threads           = opts.n_threads;
        yopts.cpu_only            = opts.cpu_only;
        yopts.tmask               = opts.tmask;
        yopts.verbose             = opts.verbose;
        const amp::AmpYaqaSummary yres = amp::amp_run_yaqa_collection(yopts);
        if (!yres.ok) {
            fprintf(stderr, "[llama-amp-cal] FISHER TRACE ERROR: %s\n", yres.error_msg.c_str());
            return 2;
        }
        printf("[llama-amp-cal] FISHER-TRACE DONE in %.2f s | tensors=%u | tokens=%lld | draws=%d -> %s\n",
               yres.elapsed_sec, yres.n_tensors, (long long) fisher_tokens, fisher_draws,
               fisher_sens_out.empty() ? "(stdout only)" : fisher_sens_out.c_str());
        return 0;
    };

    if (fisher_only) {
        if (opts.model_path.empty()) {
            fprintf(stderr, "ERROR: --fisher-only requires -m/--model\n");
            return 1;
        }
        if (fisher_sens_out.empty() && !opts.out_path.empty()) {
            fisher_sens_out = opts.out_path;
        }
        return run_fisher_trace_pass(opts.reuse_hess_path);
    }

    if (opts.model_path.empty() || opts.out_path.empty()) {
        fprintf(stderr, "ERROR: -m/--model and -o/--out are required\n");
        print_usage(argv[0]);
        return 1;
    }
    if (opts.compute_q_flip) {
        if (opts.flip_margin_gate.p_lo > opts.flip_margin_gate.p_hi) {
            fprintf(stderr, "ERROR: --flip-cal-p-lo (%.4g) must be <= --flip-cal-p-hi (%.4g)\n",
                    opts.flip_margin_gate.p_lo, opts.flip_margin_gate.p_hi);
            return 2;
        }
        if (!opts.run_probe || opts.probe_tokens <= 0) {
            fprintf(stderr, "[llama-amp-cal] WARNING: --compute-q-flip has no effect when probing is disabled (--no-probe / --probe-tokens 0)\n");
        }
    }

    if (!opts.ckpt_enable) {
        fprintf(stderr, "[llama-amp-cal] WARNING *** --no-ckpt: this run writes NO checkpoint; a failure at any point loses everything. ***\n");
    }
    const amp::AmpCalSummary res = amp::amp_run_calibration(opts);
    if (!res.ok) {
        fprintf(stderr, "[llama-amp-cal] ERROR: %s\n", res.error_msg.c_str());
        return 2;
    }
    if (!fisher_sens_out.empty()) {
        const int frc = run_fisher_trace_pass(opts.out_path);
        if (frc != 0) return frc;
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
    if (!sens_out.empty()) {
        std::string serr;
        if (!write_probe_sens(opts, sens_out, &serr)) {
            fprintf(stderr, "[llama-amp-cal] ERROR: --sens-out: %s\n", serr.c_str());
            return 2;
        }
    }
    return 0;
}
