#include "amp_cal_engine.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static void print_usage(const char * prog) {
    printf("Usage:\n"
           "  %s -m <model-bf16.gguf> -o <model.ampcal> [options]\n\n"
           "Architecture-agnostic native C++/CUDA Hessian + graph topology + sensitivity calibrator.\n"
           "Zero Python, zero PyTorch, works on any model supported by llama.cpp.\n\n"
           "Options:\n"
           "  -m, --model <path>         Input BF16/F16/F32 GGUF model (required)\n"
           "  -o, --out <path>           Output .ampcal calibration file (required)\n"
           "  -f, --file <path>          Optional calibration text file (default: built-in mixed corpus)\n"
           "  --tokens <N>               Total calibration tokens (default: 32768)\n"
           "  --chunk <N>                Tokens per forward pass chunk (default: 512)\n"
           "  -ngl, --gpu-layers <N>     GPU layers to offload (-1 = auto VRAM fit, default: -1)\n"
           "  -t, --threads <N>          CPU threads (default: auto)\n"
           "  --probe / --no-probe       Run fast forward-only KLD sensitivity probe (default: ON)\n"
           "  --probe-tokens <N>         Tokens used for sensitivity probing (default: 2048)\n"
           "  --probe-max <N>            Max tensors to directly probe (0 = all, default: 0)\n"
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

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if ((a == "-m" || a == "--model") && i + 1 < argc) {
            opts.model_path = argv[++i];
        } else if ((a == "-o" || a == "--out") && i + 1 < argc) {
            opts.out_path = argv[++i];
        } else if ((a == "-f" || a == "--file") && i + 1 < argc) {
            opts.calib_text_path = argv[++i];
        } else if (a == "--tokens" && i + 1 < argc) {
            opts.n_tokens = std::atoll(argv[++i]);
        } else if (a == "--chunk" && i + 1 < argc) {
            opts.chunk_size = std::atoi(argv[++i]);
        } else if ((a == "-ngl" || a == "--gpu-layers") && i + 1 < argc) {
            opts.n_gpu_layers = std::atoi(argv[++i]);
        } else if ((a == "-t" || a == "--threads") && i + 1 < argc) {
            opts.n_threads = std::atoi(argv[++i]);
        } else if (a == "--probe") {
            opts.run_probe = true;
        } else if (a == "--no-probe") {
            opts.run_probe = false;
        } else if (a == "--probe-tokens" && i + 1 < argc) {
            opts.probe_tokens = std::atoll(argv[++i]);
        } else if (a == "--probe-max" && i + 1 < argc) {
            opts.probe_max_count = std::atoi(argv[++i]);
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

    printf("[llama-amp-cal] DONE in %.2f s | arch=%s | tokens=%llu | tensors=%u | groups=%u "
           "| pis=%u | swiglu=%u | head_norm=%u | probes=%u -> %s\n",
           res.elapsed_sec,
           res.arch.c_str(),
           (unsigned long long) res.tokens_processed,
           res.n_tensors,
           res.n_hess_groups,
           res.n_pis_groups,
           res.n_swiglu_trips,
           res.n_head_folds,
           res.n_probes,
           opts.out_path.c_str());
    return 0;
}
