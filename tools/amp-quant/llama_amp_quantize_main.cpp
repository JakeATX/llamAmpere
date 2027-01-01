#include "ai4_v3_encode.h"
#include "ait5v_encode.h"
#include "aitvl_encode.h"
#include "amp_cal_engine.h"
#include "amp_cal_preset.h"
#include "amp_log_filter.h"
#include "amp_cal_format.h"
#include "amp_hessdown.h"
#include "amp_default_calib.h"
#include "amp_fold.h"
#include "amp_kl_polish.h"
#include "amp_encode_provenance.h"
#include "amp_reuse_gguf.h"
#include "amp_m5_alloc.h"
#include "amp_m5_tiers.h"
#include "amp_mckp_alloc.h"
#include "amp_multigpu.h"
#include "amp_portability.h"
#include "amp_encfix_c.h"
#include "amp_floor_meter.h"
#include "amp_global_alloc.h"
#include "amp_hilo.h"
#include "../../src/llama-hilo.h"
#include "amp_tui.h"
#include "amp_yaqa.h"
#include "amp_dkl_alloc.h"
#include "amp_dead_neuron.h"
#include "enc_lanes.h"
#ifdef GGML_USE_CUDA
#include <cuda_runtime.h>
#endif

#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-aif25v3.h"
#include "amp_aif175.h"
#include "ggml-aif35v3.h"
#include "ggml-aitvl.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <ctime>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <fstream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <string>
#include <sstream>
#include <unordered_set>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

extern char const * LLAMA_COMMIT;

// Integration hooks for parallel packages P1 (tools/ai4-v3-encode) and P2 (ggml/include/ggml.h):
//   - P1 exports (global C++ linkage):
//       const char * aitvl_encoder_revision(void);
//       bool         ai4_v3_format_supports_sink(enum ggml_type type);
//   - P2 adds (via ggml.h + ggml-aitvl.h):
//       GGML_TYPE_AIT1V_T2B = 145 and #define AIT1V_T2B_L_BITS 18
#if defined(AIT1V_T2B_L_BITS) || defined(GGML_HAVE_AIT1V_T2B)
#  define AMP_CASE_AIT1V_T2B case GGML_TYPE_AIT1V_T2B:
#  define AMP_PUSH_W_SWITCH
#  define AMP_POP_W_SWITCH
#else
#  define AMP_CASE_AIT1V_T2B case (enum ggml_type) 145: /* GGML_TYPE_AIT1V_T2B (auto-activates when P2 defines AIT1V_T2B_L_BITS) */
#  if defined(__GNUC__) || defined(__clang__)
#    define AMP_PUSH_W_SWITCH _Pragma("GCC diagnostic push") _Pragma("GCC diagnostic ignored \"-Wswitch\"")
#    define AMP_POP_W_SWITCH  _Pragma("GCC diagnostic pop")
#  else
#    define AMP_PUSH_W_SWITCH
#    define AMP_POP_W_SWITCH
#  endif
#endif

#if !defined(AITVL_ENCODER_REVISION_DECLARED) && (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
extern const char * aitvl_encoder_revision(void) __attribute__((weak));
#endif
#if !defined(AI4_V3_FORMAT_SUPPORTS_SINK_DECLARED) && (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
extern bool ai4_v3_format_supports_sink(enum ggml_type type) __attribute__((weak));
#endif

namespace fs = std::filesystem;

namespace {

struct expert_progress {
    using clock = std::chrono::steady_clock;
    const std::string & name;
    int64_t total;
    int64_t to_encode;
    int64_t done = 0;
    int64_t encoded = 0;
    clock::time_point start = clock::now();
    clock::time_point last = start;

    void finish(bool ran_encoder) {
        ++done;
        encoded += ran_encoder;
        if (total <= 1) return;
        const auto now = clock::now();
        if (now - last < std::chrono::seconds(30)) return;
        last = now;
        const double elapsed = std::chrono::duration<double>(now - start).count();
        // Native copies can be clustered at either end of the permutation.
        const double eta = encoded ? elapsed * (to_encode - encoded) / encoded : elapsed * (total - done) / done;
        fprintf(stderr, "[encode] %s experts %lld/%lld elapsed %.0fs ETA %.0fs\n",
                name.c_str(), (long long) done, (long long) total, elapsed, eta);
        fflush(stderr);
    }
};

static void print_usage(const char * prog) {
    printf("Usage:\n"
           "  %s -m <model.gguf> -o <model-out.gguf> [options]\n"
           "  %s --tui  (interactive cross-platform terminal wizard)\n\n"
           "One-command native C++/CUDA AmpInt+ quantizer for any GGUF architecture supported by llama.cpp.\n"
           "Supports BF16, F16, F32, Q8_0, native NVFP4, and MXFP4 source models.\n"
           "Zero Python, zero PyTorch, YAQA Kronecker Fisher, whole-model KL polish, resumable shards & verification.\n\n"
           "Targeting options:\n"
           "  --tui                      Launch zero-dependency interactive terminal UI wizard\n"
           "  --preset <name>            v1.0 preset: small35 (3.5 bpw), balanced46 (4.6 bpw), dense55 (5.5 bpw + AI8H non-FFN), hq65 (6.5 bpw), agentic (4.6 bpw + 4.0/3.0 token weights)\n"
           "                             Unless --draft-encode or --scalar-sketch: also --yaqa, --kl-polish with deep sequences (0.35) and the\n"
           "                             KL guard on the built-in general-domain text (--guard-text overrides; --no-yaqa / --no-kl-polish opt out of a step and need --draft-encode)\n"
           "                             Presets enable quant-unobserved, agentic-protect, final-2 floor, unpair-swiglu-hi, Q8_0 token_embd, and balanced 1.5/1.5 (or 4.0/3.0 for agentic) weights (override via --no-* flags)\n"
           "  -m, --model <path>         Input BF16/F16/F32/Q8_0/NVFP4/MXFP4 GGUF model (required)\n"
           "  -o, --out <path>           Output quantized GGUF path (required unless --dry-run)\n"
           "  --bpw <float>              Target bits per weight across trunk+head (default: 4.0)\n"
           "  --target-bytes <N>         Hard cap on total output payload bytes incl. passthrough tensors (overrides --bpw sizing; not combinable with --target-vram)\n"
           "  --gpus <list|auto|all>     Multi-GPU encode: one worker process per listed GPU (e.g. 0,1,2,3; auto = every visible GPU), then an automatic\n"
           "                             assembling pass writes the output. Needs --cal or --no-cal. Indices follow CUDA_VISIBLE_DEVICES when it is set.\n"
           "                             A repeated GPU is dropped; one GPU runs as a normal single-process encode pinned to it\n"
           "  --auto-multi-gpu           Same as --gpus auto (an explicit --gpus list wins)\n"
           "  --shard-worker <M> <R>     Encode worker R of M by hand (LPT load balancing) into resumable shards (*.shard, *.b2shard, *.hshard) in --work-dir, then exit without an output file.\n"
           "                             Workers on one machine can share a --work-dir; across machines use one --work-dir each and copy their contents into\n"
           "                             the assembling pass's work dir, then run a normal pass to assemble. --gpus does all of this on one machine\n"
           "  --always-on-ai8h           Non-FFN linears use AI8H (8.25 bpw): structural (hc_*, shexp, indexers, small ssm) and MTP non-FFN fixed; attn/ssm_out/qkv_gate/output/latent-proj choose AI65NL vs AI8H by sensitivity; bulk FFN (MoE _exps and dense ffn_{gate,up,down}) stays on main ladder; routers stay Q8_0; token_embd uses --embd-fmt\n"
           "  --no-always-on-ai8h        Opt out of --always-on-ai8h (useful to override a preset)\n"
           "  --experts-ai8h             Allow AI8H (8.25 bpw) as a surplus top rung on the MoE expert MCKP ladder (never downgrades experts below AI65NL to fund AI8H)\n"
           "  --no-ait3                  Disallow <4-bit rungs (AIT3_U2_512/AIT2_U2_512/AIF25_V3) so all tensors bottom out at 4-bit or higher\n"
           "  --no-ait4v                 Remove AIT4V_U2_512 (4.03125 bpw, K %% 512 == 0) from the MCKP and global ladders (default: on; it replaces AIT4_U2_512 at equal bytes)\n"
           "  --latent-fmt <m>           Target format for detected shared MoE bottlenecks (e.g. ffn_latent_up/down): auto|ai65nl|ai8h|bf16|off (default: auto, >=6.5 bpw floor reserved before experts)\n"
           "  --expert-cache-target      Target uses runtime MoE expert caching (auto-on for <=16 GB VRAM / M5; excludes AIF35 from routed experts)\n"
           "  --quant-unobserved         Quantize unobserved non-lookup 2D/3D weights (e.g. MTP blk.40/64) to AI65NL (FFN/experts) / Q8_0 or AI8H (non-FFN) instead of leaving BF16\n"
           "  --mtp-experts-native       Keep native MXFP4 NextN/MTP routed experts verbatim when a trunk-only calibration does not cover them (default: error)\n"
           "  --no-quant-unobserved      Opt out of --quant-unobserved (useful to override a preset)\n"
           "  --embd-q6k                 Quantize token_embd.weight to Q6_K (alias for --embd-fmt q6_k; falls back to Q8_0/KEEP if K%%256!=0)\n"
           "  --unpair-swiglu-hi         Allow independent ffn_gate/ffn_up bit-widths when target bpw >= 4.0 (never drops either side below 4-bit)\n"
           "  --no-unpair-swiglu-hi      Opt out of --unpair-swiglu-hi (useful to override a preset)\n"
           "  --agentic-protect          Compounding-drift protection: routers F32, indexers BF16, hc_*/shexp Q8_0 fast path, SSM/GDN >=6.5 bpw\n"
           "  --no-agentic-protect       Opt out of --agentic-protect (useful to override a preset)\n"
           "  --keep-structural-full     Keep router, residual mixing (hc_*), decay/beta/alpha, conv and indexer tensors in source precision\n"
           "  --m5-plan <file>           Per-expert hot/cold plan from llama-m5-plan (ungated up + down routed experts): every layer keeps both groups\n"
           "  --m5-nvfp4-shift <m>       none|pow2 (default pow2): per-expert power-of-two scale tensor for MXFP4->NVFP4 repack\n"
           "  --m5-nvfp4-inexact <m>     refuse|flush (default refuse): policy for an expert whose MXFP4 scales do not fit NVFP4\n"
           "  --m5-report <file.tsv>     Write one row per expert matrix: tier, exactness, flushed blocks, lost energy\n"
           "  --keep-routers-f32         Keep MoE router gates in source F32/BF16 precision (never quantize to Q8_0)\n"
           "  --keep-indexers-bf16       Keep sparse/Lightning indexer weights in source BF16/F16/F32 precision\n"
           "  --keep-hc-shexp-q8         Keep Qwen-4 hc_* and _shexp weights in Q8_0 fast path under --always-on-ai8h\n"
           "  --pin-bottlenecks          Enable tiered always-active bottleneck pins: shared_expert->BF16 (>=10G), hc_*->BF16 & lm_head->AI8H (>=12G / >=3.5bpw), attn/GDN AI65NL (10-12G) -> AI8H (16-24G) -> BF16 (>=5.5bpw / 32G+)\n"
           "  --no-pin-bottlenecks       Disable tiered always-active bottleneck pins\n"
           "  --pin-shexp-bf16 / --no-pin-shexp-bf16   Force or opt out of shared_expert BF16 pin\n"
           "  --pin-hc-bf16 / --no-pin-hc-bf16         Force or opt out of hyper-connection (hc_*) BF16 pin\n"
           "  --pin-head-ai8h / --no-pin-head-ai8h     Force or opt out of output.weight (lm_head) AI8H pin\n"
           "  --pin-attn-tier / --no-pin-attn-tier     Force or opt out of tiered attention/GDN pins\n"
           "  --tensor-type <name>=<dt>  Explicit per-tensor target format override (repeatable; overrides auto pins and floors)\n"
           "  --protect-early-moe        Apply the early-layer floor to blk.0..7 3D routed MoE experts: >=4-bit at an effective target >= 3.2 bpw; below 3.2 bpw only blk.0 is held (3-bit) (default: OFF)\n"
           "  --no-protect-early-moe     Exempt blk.0..7 3D routed MoE experts from early >=4-bit floor at <=3.7 bpw (default)\n"
           "  --ple <path>               Optional external PLE/shard GGUF loaded across cal, YAQA, KL polish, and smoke check\n"
           "  --target-vram <size>       Auto-fit budget for GPU VRAM (e.g. 24g, 12g, 10g, 8g, or MiB)\n"
           "  --ctx <tokens>             Context window reserved with --target-vram (e.g. 256k, 250k; default: 256k)\n"
           "  --headed / --headless      Small-card display headroom (-1024 MiB vs -500 MiB; default: --headed)\n"
           "  --preserve-nvfp4           Keep native NVFP4/MXFP4 source tensors verbatim\n"
           "  --mckp-allow-passthrough-fp4 Allow selective per-layer native NVFP4/MXFP4 pass-through (0.0 error) on MCKP ladder\n"
           "  --dump-plan <path>         Write resolved <tensor_name> <ggml_type> plan to file (works with --dry-run)\n"
           "  --plan-file <path>         Override target tensor types from <tensor_name> <ggml_type> plan file\n"
           "  --floor-meter              Print the rate-distortion floor meter even when the plan has no trellis tensor\n"
           "                             (printed by default before any AITk/AIF encode and on every --dry-run)\n"
           "  --no-floor-meter           Skip the floor meter\n"
           "  --floor-meter-tensors      Floor meter: add the per-tensor table\n"
           "  --floor-sens <file>        Floor meter: per-weight sensitivity overrides ('<tensor-or-group> <s>' lines)\n"
           "  --floor-measured-kld <x>   Floor meter: measured KLD of this exact plan (prints absolute per-group projections)\n"
           "  --scalar-sketch            Two-phase encode, phase 1: plan as usual, then swap every trellis/lattice tensor\n"
           "                             (AIT2/3/4/5, AIF25/35) to its fast k-quant twin (Q2_K/Q3_K/Q4_K/Q5_K) and encode in\n"
           "                             minutes. Writes <out>.trellis-plan.txt (the exact trellis plan) and marks the file\n"
           "                             DRAFT. Phase 2: rerun with --plan-file <out>.trellis-plan.txt and no --scalar-sketch\n"
           "  --no-global-alloc          Keep the MCKP plan (alias --legacy-alloc). Default: the global cross-layer Lagrangian allocator\n"
           "                             re-solves the MCKP candidates (same floors and source caps) under the same byte budget\n"
           "  --global-sens-file <tsv>   Multi-domain / per-expert sensitivity TSV (<tensor> <expert|-1> <domain|*> <score>) for the global allocator\n"
           "  --no-hilo                  No HiLo row splits. Default: the global allocator may split a tensor by rows, the most sensitive\n"
           "                             rows in the higher of two rungs (<base>.hi), the rest in the lower one (<base>.lo), mapped by\n"
           "                             <base>.row_perm; only formats with a CUDA HiLo kernel (ait2/ait3/ait4/ait4v/ait5v_u2_512, ai65nl)\n"
           "  --hilo-grid-steps <n>      HiLo split fractions k/n, snapped to 16 rows (default: 8; 0: every 16-row boundary)\n"
           "  --hilo-per-expert-perm     HiLo on 3D expert tensors: one row map per expert (default: one shared map)\n"
           "  --hilo-non-adjacent        HiLo: also pair rungs that are not neighbours in the ladder\n"
           "  --hilo-spec <t>=<spec>     Force a HiLo split of tensor <t>: hilo:<type_hi>:<rows|pct%%>:<type_lo> (repeatable;\n"
           "                             --plan-file lines take the same spec in place of a type)\n"
           "  --row-sens-file <tsv>      HiLo row ranking: '<tensor> <expert|-1> <row> <score>' lines (default: input-Hessian\n"
           "                             weighted row energy diag(W H W^T) when calibrated, else the row norm)\n"
           "  --depth-rebalance-beta <f> Routed-expert late-layer emphasis for the global allocator (default: 1.2; 0 disables)\n"
           "  --domain-outlier-cap <f>   Multi-domain Winsorization cap for the global allocator (default: 2.5x median)\n"
           "  --max-expert-codes <N>     Formats per routed-expert tensor in the global allocator: 1 = one, 2 = hot/cold expert banks\n"
           "                             per layer (default: 2 where per-expert routing or sensitivity is ranked and the runtime loader\n"
           "                             takes the split, else 1)\n"
           "  --cal-all-outputs          Automatic calibration requests an output row for every token (needed when a final FFN is cropped to output rows; automatic for models with routed experts)\n"
           "  --auto-errsink             Auto-mask verified exact-zero dead columns for live-only ridge + optional error sinking (default: ON; env AMP_AUTO_ERRSINK)\n"
           "  --no-auto-errsink          Disable automated dead-column masking\n"
           "  --auto-errsink-min-obs <N> Minimum calibration tokens before dead-column masking activates (default: 1000000)\n"
           "  --sink-cap <f>             Bounded nullspace error-sinking cap |Delta| <= f * rms(W_r) (default: 0.0 = live-only ridge; env AMP_SINK_CAP)\n"
           "  --zero-hit-prior-floor <f> Non-zero routing-weight prior floor as fraction of uniform expert share (default: 0.05; env AMP_ZERO_HIT_PRIOR_FLOOR)\n"
           "  --expert-id-map <file>     Per layer (or '*'): 'layer id0 id1 ...' = original expert id of each local expert of a subset/permuted GGUF; required when --cal has more experts than the tensor\n"
           "\nCalibration options:\n"
           "  --cal <file.ampcal>        Reuse precomputed .ampcal calibration file (skips auto-calibration). Repeat it (or give a\n"
           "                             comma list) for disjoint --cal-layer-range shards: they are merged once into the work dir\n"
           "  -f, --calib-file <txt>     Custom calibration text file for auto-calibration (default: built-in 40/25/20/15+100K)\n"
           "  --cal-preset <lang>-1m|4m  Select a multilingual primary-language calibration pack (zh-hans, yue, es, ru, ja, ko, fr, de, it, ar x 1m|4m)\n"
           "  --cal-pack-dir <dir>       Directory containing calibration packs for --cal-preset (default: AMP_CAL_PACK_DIR or ~/ampint_cal_packs)\n"
           "  --list-cal-presets         Print all supported --cal-preset names, token sizes, and relative paths and exit\n"
           "  --probe-file <txt>         Optional custom text file for Pass-2 sensitivity probing (defaults to tail of -f or built-in pool)\n"
           "  --cal-tier <t>             Calibration token preset: standard (1M cal / 256K yaqa; dense default) | moe4m (4M cal / 1M yaqa; auto-default for routed MoE) | flagship\n"
           "  --cal-tokens <N>           Tokens for auto-calibration (default: 1048576 dense; 4194304 auto-default for routed MoE)\n"
           "  --cal-ub <N>               Dynamic ubatch ceiling for calibration (default: 4096)\n"
           "  --calib-mix <v2|legacy>    v2: 40/25/20/15 + 10%% @ 100K (default); legacy: 25/25/25/25 short chunks\n"
           "  --deep-frac <float>        Share of tokens at continuous deep context (default: 0.10)\n"
           "  --deep-ctx <N>             Target continuous deep-context depth (default: 100000)\n"
           "  --depth-sample <MIN:MAX>   Calibrate at depth (default off): Hessians, probe, YAQA Fisher and polish targets\n"
           "                             sampled only at positions [MIN,MAX) of long docs (e.g. 50k:100k agent sessions)\n"
           "  --depth-win <N>            Hessian window length inside the band (default: 512)\n"
           "  --depth-no-probe / --depth-no-yaqa / --depth-no-polish   Keep that stage on short slices\n"
           "  --self-gen                 Generate on-policy target-model tokens directly and blend into calibration\n"
           "  --self-gen-tokens <N>      On-policy tokens generated by --self-gen (default: 8192)\n"
           "  --cal-probe / --no-probe   Run sensitivity probing during auto-calibration (default: ON)\n"
           "  --tmask                    -f / --probe-file / --polish-calib-file are masked agent sessions (tmask_build.py):\n"
           "                             auto-cal probe, YAQA output Fisher and KL polish score only model-written (assistant)\n"
           "                             positions; tool output and file text stay as context. Pass-1 Hessians unchanged (default: off)\n"
           "  --agentic-weight           Enable decision/structural token weighting in auto-cal (structural=4.0, entropy=3.0)\n"
           "  --no-agentic-weight        Disable decision/structural token weighting override (reset weights to 1.0)\n"
           "  --structural-weight <W>    Hessian/probe weight [1..16] on tool-call, JSON/code syntax, and <think> tokens (default: 1.0)\n"
           "  --entropy-weight <W>       Extra probe weight [1..16] on high-entropy branching tokens (default: 1.0)\n"
           "  --entropy-nats <H>         Entropy threshold [0..20] in nats for --entropy-weight (default: 1.5)\n"
           "  --probe-metric <m>         Probe objective: kld (default), ear50, ear100, sampler-ear, kl-p999\n"
           "  --sampler-top-k <N>        Runtime sampler top-k for EAR probe/polish/YAQA (default: 20)\n"
           "  --sampler-temp <float>     Runtime sampler temperature (default: 1.0)\n"
           "  --sampler-top-p <float>    Runtime sampler top-p (default: 0.95)\n"
           "  --sampler-min-p <float>    Runtime sampler min-p (default: 0.0)\n"
           "  --compact-cal              Use compact diagonal calibration if auto-calibrating\n"
           "  --max-acc-ram <GiB>        Max host RAM budget for calibration accumulators (default: auto)\n"
           "  --yaqa-max-m <M>           Dense M x M YAQA output Fisher up to this output dim; wider tensors use a diagonal (default: auto from free host RAM; >=16384 when >=64 GiB free)\n"
           "  --vram-budget <GiB>        Optional VRAM cap per GPU during auto-ngl\n"
           "  --hess-down-full <a[,b..]> [HESSDOWN] subset .ampcal overlays (llama-amp-cal --hessdown-select): selected ffn_down_exps experts are\n"
           "  --hess-down-allow-hot      [HESSDOWN] also apply full-H overlay to hot-tier v3-encoded experts in 2-bucket MoE layers (default: cold-tier only)\n"
           "  --diag-h-only              Drop off-diagonal input Hessian H_full and use diagonal h_diag only (controlled diagonal-vs-full-H A/B)\n"
           "  --sens-file <path>         Stage-1 per-weight sensitivity file (from --fisher-trace-sens or probes): feeds BOTH MCKP allocator and floor meter\n"
           "                             encoded with their FULL Hessian instead of the diagonal; all other slices unchanged. Needs --cal\n"
           "  --hess-down-shrink <a>     [HESSDOWN] off-diagonal shrink toward the expert's own diagonal, w = n/(n + a*K) (default 1; 0 = raw)\n"
           "  --allow-partial-hessdown   [HESSDOWN] allow missing overlay targets (default: fail if any requested target was not applied)\n"
           "  --no-cal                   Skip calibration entirely (requires --allow-unweighted)\n"
           "  --moe-pick <json>          B2 split from an explicit pick: {\"hot\": {\"<layer>\": [expert ids]}} or {\"cold\": {...}}; requires --moe-bucket-split\n"
           "\nWhole-model optimization options:\n"
           "  --yaqa / --no-yaqa         Enable/disable native C++/CUDA YAQA Kronecker Fisher + Two-Sided Wavefront LDLQ\n"
           "  --yaqa-file <file.ampyaqa> Reuse precomputed .ampyaqa Kronecker Fisher factors\n"
           "  --yaqa-level <token|seq>   YAQA Fisher sample unit (default: token)\n"
           "  --yaqa-iters <N>           YAQA ALS power-iteration passes (default: 2)\n"
           "  --yaqa-tokens <N>          Calibration tokens per YAQA pass (default: 262144 dense; 1048576 with --cal-tier moe4m|flagship or routed MoE auto-default)\n"
           "  --yaqa-draws <1..4>        Stochastic softmax label draws per token in YAQA Fisher (default: 2)\n"
           "  --flip-aware-cal / --no-flip-aware-cal  Split draws into Draw 0 = KL + Draw 1 = gated top-K rival margin draw (default: OFF; env AMP_CAL_FLIP_AWARE=1)\n"
           "  --flip-cal-sigma <float>   Margin noise scale sigma0 in nats for --flip-aware-cal (default: 0.65; env AMP_CAL_FLIP_SIGMA)\n"
           "  --flip-cal-nu <float>      Student-t tail df nu for --flip-aware-cal (default: 3.5; >=1e5 Gaussian; env AMP_CAL_FLIP_NU)\n"
           "  --flip-cal-p-lo <float>    Smoothstep lower confidence ramp p_lo (default: 0.80)\n"
           "  --flip-cal-p-hi <float>    Smoothstep upper confidence ramp p_hi (default: 0.90)\n"
           "  --flip-cal-topk <1..16>    Number of top rivals in margin draw (default: 8)\n"
           "  --flip-cal-mcut <float>    Optional hard margin cutoff m > mcut*sigma0 (default: 0 = off)\n"
           "  --flip-lambda <float>      Linear weight lambda_90 on flip-risk sensitivity in allocator (default: 0.0; env AMP_CAL_FLIP_LAMBDA)\n"
           "  --flip-qflip-probes <path> Mode-A Q_flip sidecar (.qflip.tsv), journal (.probes), or TSV for Spearman >= 0.6 guard\n"
           "  --allow-unverified-flip-lambda  Allow --flip-lambda > 0 without Mode-A Q_flip Spearman verification (loud ablation opt-in)\n"
           "  --yaqa-spike-cap <float>   Microbatch gradient-energy spike cap multiple of median (default: 25.0; 0 disables)\n"
           "  --yaqa-sens-out <tsv>      Export fused single-pass sensitivity TSV alongside .ampyaqa\n"
           "  --yaqa-moe-diag / --no-yaqa-moe-diag  Collect [E,M] per-expert diag(H_out) for 3D MoE experts (default: ON)\n"
           "  --yaqa-damp-out <float>    Output-factor damping for two-sided LDLQ (default: 0.05)\n"
           "  --yaqa-row-block <N>       Row block size (multiple of 16) for two-sided wavefront LDLQ (default: 16; env AMP_YAQA_ROW_BLK)\n"
           "  --diag-h-only              Use only the diagonal of the .ampcal input Hessian when encoding (ablation)\n"
           "  --yaqa-target <t>          YAQA Fisher target: full (default), ear50, sampler20\n"
           "  --yaqa-keep-cal-b[=0|1]    Keep 1M-token .ampcal input Hessian B instead of YAQA B (default: 1; =0 disables)\n"
           "  --yaqa-gdn-grad[=0|1]      Exact recurrent GDN + SSM_CONV backward in YAQA & KL polish (default: 1; =0 disables)\n"
           "  --moe-rare-damp[=0|1]      Adaptive initial damping for under-sampled MoE experts (default: 1; =0 disables)\n"
           "  --kl-polish / --no-kl-polish  Enable/disable post-encode whole-model polishing (0 extra bytes; on with --preset)\n"
           "  --polish-loss <l>          Polish objective: kl (default), sym-kl, kl-mass, ear100, ear50, sampler-kl, soft-ear20, kl-p999, kl-ear100\n"
           "  --polish-rev-kl-w <w>      Reverse-KL weight in [0, 1] for --polish-loss sym-kl (default: 0.5)\n"
           "  --polish-calib-chat <path> Optional model-native chat-template / reasoning traces file for polish\n"
           "  --polish-chat-mix-frac <f> Fraction [0, 0.50] of polish sequences from --polish-calib-chat (default: 0.20)\n"
           "  --polish-kl-topk <K>       Top-K cap for kl-mass & val_kl_mass telemetry (1..1024, default: 100)\n"
           "  --polish-kl-mass <p>       Cumulative mass target in (0, 1] for kl-mass & val_kl_mass (default: 0.99)\n"
           "  --polish-margin-w <float>  Opt-in top-1 margin hinge-squared weight (default: 0.0)\n"
           "  --polish-norm-mode <m>     1D norm AdamW update mode: mult (default, sign-preserving) or add\n"
           "  --polish-biases            Opt-in: polish 1D F32/F16/BF16 bias tensors (flag-OFF, 0 extra bytes)\n"
           "  --polish-bias-pattern <p>  Optional comma-separated substring filter for --polish-biases\n"
           "  --polish-calib-file <txt>  Optional calibration text file for polishing (defaults to --calib-file)\n"
           "  --polish-only <quant.gguf> Skip encoding and polish an existing quantized GGUF into -o (same bytes)\n"
           "  --kl-polish-warmup <N>     Linear warmup steps (default: 4)\n"
           "  --kl-polish-min-layer <N>  First trainable layer (default: 0)\n"
           "  --kl-polish-steps <N>      AdamW steps for post-encode polishing (default: 96)\n"
           "  --kl-polish-tokens <N>     Training tokens for post-encode polishing (default: 196608)\n"
           "  --polish-val-tokens <N>    Validation tokens for post-encode polishing (default: 32768 = 64 seqs @ 512)\n"
           "  --polish-val-reject-se <f> Reject polish validation only when paired loss increase > +f * SE (default: 1.0)\n"
           "  --polish-seqs-per-step <N> Sequences per AdamW step for polishing (default: 4)\n"
           "  --polish-seq-len <N>       Sequence length per polish backward pass (32..512, default: 512)\n"
           "  --polish-deep-frac <float> Fraction [0..0.75] of polish windows prefilled at long context (default: 0.35; pass 0 to disable)\n"
           "  --polish-deep-ctx <N>      Max total context length for long-context polish windows (1024..16384, default: 4608; VRAM-capped)\n"
           "  --polish-loss-start <N>    Deep-tail scoring start position (0 = score all; >0 = score abs_pos >= N)\n"
           "  --polish-recipe <r>        Preset recipe: 'nov' (262144 train tokens, deep_ctx=12288, loss_start=8192, VRAM-capped)\n"
           "  --kl-polish-lr <float>     Base learning rate for post-encode polishing (default: 0.0015)\n"
           "  --polish-lr-moe <float>    Optional LR for 3D MoE row scales (default: 0 = inherit --kl-polish-lr)\n"
           "  --polish-ckpt <path>       Resumable KL polish checkpoint path (default: <out>.polish.ckpt)\n"
           "  --no-polish-resume         Ignore any existing polish checkpoint and start fresh\n"
           "  --polish-safe-copy         Use full-file GGUF copy on polish commit instead of rollback-journal seek-patch\n"
           "  --polish-l2 <float>        L2 anchor weight toward pre-polish params (default: 0.0005)\n"
           "  --polish-max-delta <float> Max abs log-scale change for row scales (default: 0.25)\n"
           "  --polish-hybrid-ear-w <f>  Weight on EAR@100 inside --polish-loss kl-ear100 (default: 1.0)\n"
           "  --polish-norms-only        Polish 1D norm weights only (freeze FP16 row scales)\n"
           "  --polish-skip-ssm          Opt-in: freeze recurrent SSM layers during polishing (polish only FFN + full-attn)\n"
           "  --polish-ffn-only          Opt-in: polish ONLY token-local FFN blocks (ffn_* + post_attention_norm; freezes attn/SSM/output_norm)\n"
           "  --polish-val-every <N>     Evaluate validation revert guard every N polish steps (default: 8)\n"
           "  --polish-freeze-output     Opt-in: freeze output.weight row scales (default: unfrozen when row-scale-patchable)\n"
           "  --polish-freeze-output-norm Opt-in: freeze final output_norm.weight during polishing\n"
           "  --polish-guard-kl          Opt-in: require validation KL256+tail <= baseline in early-stop/revert guard\n"
           "                             (teacher top-256 + one lumped tail bucket: a LOWER BOUND on full-vocab KL; it cannot\n"
           "                             see mass moved inside the tail. Gate releases on llama-perplexity --kl-divergence)\n"
           "  --guard-val-kl-tol <frac>  Enable the KL256+tail guard allowing up to +<frac> relative regression (e.g. 0.02 = +2%%)\n"
           "  --guard-text <txt>         General-domain text file for post-FP16-rounding TRUE full-vocab rollback guard\n"
           "  --guard-max-regress-pct <f> Max allowed general-domain full-vocab KL regression %% before alpha-blend/rollback (default: 0)\n"
           "  --guard-tokens <N>         Tokens evaluated for general-domain full-vocab guard (default: 2048)\n"
           "  --polish-vram-cap-gib <f>  Peak VRAM cap (GiB) enforcing host-streamed weights during KL polish (default: 20.0)\n"
           "\nEncoder & safety options:\n"
           "  --draft-encode             Mark the output a DRAFT (required when skipping YAQA, KL polish, or calibration; draft files are not release-eligible)\n"
           "  --check-release <file.gguf> Verify a finished GGUF records quality standard/ultra + YAQA on + KL polish applied + not draft; exit 0 only then\n"
           "  --quality <fast|standard|ultra> fast: 1-pass; standard: 2-pass+MM+auto-blk8 (default); ultra: always blk8 LDLQ\n"
           "  --psp / --no-psp           Enable/disable full-tile Per-Survivor Processing (PSP) intra-tile feedback in AITk Viterbi (default: ON)\n"
           "  --damp-floor <float>       Minimum relative input damping (default: 0.025, bounded trace for 512-column rings)\n"
           "  --manifest-out <json>      Write atomic JSON reproducibility manifest (digests, commit, formats, damping, verify stats, timers)\n"
           "  --ai4-no-psp               Same as --no-psp (llama-s4g64-quantize spelling)\n"
           "  --ai4-refine-passes <N>    Scale+Viterbi refine passes for AITk/AIF25 (1..2; default from --quality: fast 1, else 2)\n"
           "  --ai4-mm-iters <N>         MM-Viterbi proximal iterations for AITk/AIF25 (0..4; default from --quality: fast 0, else 2)\n"
           "  --ai4-cta-cap <N>          AITk GPU Viterbi CTAs in flight, all k (0 = auto: 256 for k=2, 164 for k=3, 1 per SM for k=4/5;\n"
           "                             env AI4_V3_AITK_CTA_CAP). Output is identical for every value; only speed changes\n"
           "  --vernier-br <N>           Vernier two-sided row batch ceiling (0 = default 16; 16..256, multiple of 16;\n"
           "                             env AMP_AITVL_MAX_BR). Values > 16 require --allow-coarse-vernier-br\n"
           "  --print-encoder-id         Print AMP_QUANT_ENCODER_VERSION, aitvl revision, and identity SHA-256, then exit\n"
           "  --no-fold                  Disable on-the-fly algebraic norm/SwiGLU folding\n"
           "  --embd-fmt <q8_0|q6_k|bf16|keep> Token embedding format (bf16 requires a BF16 token_embd.weight)\n"
           "  --host-embd                Budget token_embd.weight on the host (automatic for bf16 at >=12 GiB VRAM). Per-layer token tables always use host memory.\n"
           "  --work-dir <dir>           Resumable checkpoint directory (default: <out>.work)\n"
           "  --reuse-gguf <donor.gguf>  Reuse raw tensor bytes verbatim from donor GGUF (repeatable; first matching name+shape+format wins)\n"
           "  --splice-only              Zero-GPU fast GGUF assembly strictly from --reuse-gguf donor(s); fails closed listing any missing tensors\n"
           "  --allow-reuse-polished     Allow --reuse-gguf from an already KL-polished donor GGUF (loud warning; unsafe by default)\n"
           "  --allow-unverified-donor   Allow --reuse-gguf donors lacking amp.encode.* / source_model_sha256 metadata (marks output non-release)\n"
           "  --no-resume                Ignore existing checkpoint shards in work-dir\n"
           "  --keep-work                Keep checkpoint shard directory after successful completion\n"
           "  --clean-cal                Also remove cached auto.ampcal on completion (default: preserve)\n"
           "  --verify / --no-verify     100%% slab verification + 64-token live smoke check (default: ON)\n"
           "  --smoke-tokens <N>         Tokens for live post-encode smoke check (0 disables; default: 64)\n"
           "  --smoke-gen <N>            Greedy decode tokens [0..4096] for diagnostic quant-vs-source length-ratio reporting (0 disables; default: 0)\n"
           "  --dry-run                  Print discovered plan, exact size, and bit breakdown, then exit\n"
           "  -ngl, --gpu-layers <N>     GPU layers during calibration/smoke check (-1 = auto)\n"
           "  -t, --threads <N>          CPU threads (default: auto)\n"
           "  --cpu-only                 Pure CPU encoding & calibration (zero CUDA init)\n"
           "  -v, --verbose              Verbose per-tensor logging\n"
           "  -h, --help                 Show this help\n"
           "\nUnsafe / Debug overrides (not for production releases):\n"
           "  --allow-exp-formats        Allow experimental formats (and Inkling-only legacy formats 113 and 115-121 when arch=inkling2)\n"
           "  --allow-aif35-experts      Allow AIF35_V3/_128 on routed experts even when runtime expert caching is active\n"
           "  --allow-yaqa-a-drop        Allow dropping a YAQA A-factor row plan if Cholesky/unpack fails (default: fail; marks output non-release)\n"
           "  --no-auto-promote          Disable automatic promotion of single extreme outlier tensors failing <4-bit cosine verification to ait4v_u2_512/ait4_u\n"
           "  --allow-yaqa-noop          Allow proceeding when >5%% of YAQA-eligible slices would be silent no-ops (default: fail exit 2; marks output non-release)\n"
           "  --allow-coarse-vernier-br  Allow --vernier-br / AMP_AITVL_MAX_BR > 16 (degrades two-sided row-block LDLQ coupling; non-release debug only)\n"
           "  --allow-flat-sens          Allow role-prior/flat sensitivity when --cal lacks probe records (default: fail closed)\n"
           "  --allow-unweighted         Permit encoding without a calibration file (--no-cal)\n"
           "  --allow-unpolished         Publish output even if requested KL polish fails\n"
           "  --allow-unverified         Publish output even if requested live smoke check cannot load/evaluate\n"
           "  --allow-degraded-cal       Permit auto-calibration with repeated corpus / skipped deep slice / short self-gen, or loading a DEGRADED --hess-down-full overlay\n"
           "  --allow-incomplete-routed-cal  Permit auto-calibration with incomplete routed-expert coverage\n"
           "  --allow-low-confidence-ranking Accept thin hot/cold ranking evidence (ties or event-count mismatch)\n"
           "  --allow-partial-cal        Match --cal by tensor name/shape on a partial/per-layer GGUF\n"
           "  --allow-cross-precision-cal Accept a .ampcal built from a lower-precision copy of the same model\n"
           "  --allow-partial-tape       Disable strict reverse-tape coverage check during YAQA / KL polish\n"
           "  --allow-unranked-experts / --allow-positional-split  Split buckets in expert-ID order when scores are absent\n"
           "  --force-plan               Allow --plan-file overrides to bypass protected-tensor, floor, and budget checks\n",
           prog, prog);
}

static uint64_t parse_vram_mib(const std::string & s) {
    if (s.empty()) return 0;
    std::string l = s;
    for (char & c : l) c = (char) std::tolower((unsigned char) c);
    char * end = nullptr;
    const double val = std::strtod(l.c_str(), &end);
    if (val <= 0.0 || !end) return 0;
    const std::string unit(end);
    if (unit == "g" || unit == "gb" || unit == "gib") return (uint64_t) std::llround(val * 1024.0);
    if (unit == "m" || unit == "mb" || unit == "mib" || unit.empty()) return (uint64_t) std::llround(val);
    return 0;
}

static uint32_t parse_ctx_tokens(const std::string & s, bool & ok_out) {
    ok_out = true;
    if (s.empty()) return 262144u;
    std::string l = s;
    for (char & c : l) c = (char) std::tolower((unsigned char) c);
    char * end = nullptr;
    const double val = std::strtod(l.c_str(), &end);
    if (!std::isfinite(val) || val <= 0.0 || !end) { ok_out = false; return 0; }
    const std::string unit(end);
    double scaled = val;
    if (unit == "k") scaled = val * 1024.0;
    else if (unit == "m") scaled = val * 1024.0 * 1024.0;
    else if (!unit.empty()) { ok_out = false; return 0; }
    if (scaled < 1.0 || scaled > (double) (1ULL << 30)) { ok_out = false; return 0; }
    return (uint32_t) std::llround(scaled);
}

static int64_t read_gguf_kv_i64(struct gguf_context * gf, const char * key, int64_t def) {
    const int64_t kid = gguf_find_key(gf, key);
    if (kid < 0) return def;
    switch (gguf_get_kv_type(gf, kid)) {
        case GGUF_TYPE_UINT16: return (int64_t) gguf_get_val_u16(gf, kid);
        case GGUF_TYPE_INT16:  return (int64_t) gguf_get_val_i16(gf, kid);
        case GGUF_TYPE_UINT32: return (int64_t) gguf_get_val_u32(gf, kid);
        case GGUF_TYPE_INT32:  return (int64_t) gguf_get_val_i32(gf, kid);
        case GGUF_TYPE_UINT64: return (int64_t) gguf_get_val_u64(gf, kid);
        case GGUF_TYPE_INT64:  return (int64_t) gguf_get_val_i64(gf, kid);
        default:               return def;
    }
}

static double min_cos_floor_for_type(ggml_type t, bool has_hess) {
    if (has_hess) {
        AMP_PUSH_W_SWITCH
        switch (t) {
            case GGML_TYPE_Q8_0:         return 0.9980;
            case GGML_TYPE_AI8H:         return 0.9985;
            case GGML_TYPE_AI65NL:       return 0.9950;
            case GGML_TYPE_Q6_K:         return 0.9940;
            case GGML_TYPE_AIT5V_U2_512: return 0.9880;
            case GGML_TYPE_AIT5_U:       return 0.9850;
            case GGML_TYPE_AIT4_U:
            case GGML_TYPE_AIT4_U2:
            case GGML_TYPE_AIT4_U2_512:
            case GGML_TYPE_AIT4V_U2_512: return 0.9600;
            case GGML_TYPE_AIT35V:
            case GGML_TYPE_AIT35V2:
            case GGML_TYPE_AIF35_V3:
            case GGML_TYPE_AIF35_V3_128: return 0.9450;
            case GGML_TYPE_AIT3V:
            case GGML_TYPE_AIT3V2:
            case GGML_TYPE_AIT3_U:
            case GGML_TYPE_AIT3_U2:
            case GGML_TYPE_AIT3_U2_512:  return 0.9200;
            case GGML_TYPE_AIT25V:
            case GGML_TYPE_AIT25V2:
            case GGML_TYPE_AIF25_V3:
            case GGML_TYPE_AIF25_V3_128: return 0.9000;
            case GGML_TYPE_AIT2V:
            case GGML_TYPE_AIT2_U:
            case GGML_TYPE_AIT2_U2:
            case GGML_TYPE_AIT2_U2_512:  return 0.8700;
            case GGML_TYPE_AIT175V:      return 0.8400;
            case GGML_TYPE_AIT1V:
            AMP_CASE_AIT1V_T2B           return 0.7200;
            default:                     return 0.9000;
        }
        AMP_POP_W_SWITCH
    }
    AMP_PUSH_W_SWITCH
    switch (t) {
        case GGML_TYPE_Q8_0:         return 0.9990;
        case GGML_TYPE_AI8H:         return 0.9990;
        case GGML_TYPE_AI65NL:       return 0.9980;
        case GGML_TYPE_AIT5V_U2_512: return 0.9940;
        case GGML_TYPE_AIT5_U:       return 0.9920;
        case GGML_TYPE_AIT4_U:
        case GGML_TYPE_AIT4_U2:
        case GGML_TYPE_AIT4_U2_512:
        case GGML_TYPE_AIT4V_U2_512: return 0.9850;
        case GGML_TYPE_AIT35V:
        case GGML_TYPE_AIT35V2:
        case GGML_TYPE_AIF35_V3:
        case GGML_TYPE_AIF35_V3_128: return 0.9780;
        case GGML_TYPE_AIT3V:
        case GGML_TYPE_AIT3V2:
        case GGML_TYPE_AIT3_U:
        case GGML_TYPE_AIT3_U2:
        case GGML_TYPE_AIT3_U2_512:  return 0.9650;
        case GGML_TYPE_AIT25V:
        case GGML_TYPE_AIT25V2:
        case GGML_TYPE_AIF25_V3:
        case GGML_TYPE_AIF25_V3_128: return 0.9500;
        case GGML_TYPE_AIT2V:        return 0.9200;
        case GGML_TYPE_AIT175V:      return 0.8900;
        case GGML_TYPE_AIT1V:
        AMP_CASE_AIT1V_T2B           return 0.8200;
        default:                     return 0.9200;
    }
    AMP_POP_W_SWITCH
}

// Worker threads for the per-slice dequant and standard encode below (set once from -t in main). Rows are independent in
// both, so splitting them into ranges gives the same bytes as one thread.
static int g_slice_threads = 1;

static void slice_parallel_rows(int64_t n_rows, int64_t K, const std::function<void(int64_t, int64_t)> & fn) {
    int nt = std::max(1, g_slice_threads);
    if (n_rows * K < ((int64_t) 1 << 18)) nt = 1;
    nt = (int) std::min<int64_t>(nt, n_rows);
    if (nt <= 1) { fn(0, n_rows); return; }
    std::vector<std::thread> th;
    th.reserve((size_t) nt);
    for (int t = 0; t < nt; ++t) th.emplace_back([&, t]() { fn(n_rows * t / nt, n_rows * (t + 1) / nt); });
    for (auto & x : th) x.join();
}

static bool convert_raw_slice_to_f32(ggml_type src_type, const uint8_t * src, int64_t M, int64_t K, std::vector<float> & out) {
    out.resize((size_t) M * (size_t) K);
    const size_t row_bytes = ggml_row_size(src_type, K);
    if (src_type == GGML_TYPE_F32) {
        std::memcpy(out.data(), src, (size_t) M * (size_t) K * sizeof(float));
        return true;
    }
    const auto * tr = ggml_get_type_traits(src_type);
    if (src_type != GGML_TYPE_F16 && src_type != GGML_TYPE_BF16 && (!tr || !tr->to_float)) return false;
    slice_parallel_rows(M, K, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t * s = src + (size_t) r * row_bytes;
            float * d = out.data() + (size_t) r * (size_t) K;
            if (src_type == GGML_TYPE_F16)       ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(s), d, K);
            else if (src_type == GGML_TYPE_BF16) ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(s), d, K);
            else                                 tr->to_float(s, d, K);
        }
    });
    return true;
}

static bool encode_f32_to_raw_type(const float * src, int64_t n_rows, int64_t K, ggml_type dst_type, const float * imat_w, std::vector<uint8_t> & out) {
    if (dst_type == GGML_TYPE_F32) {
        out.resize((size_t) n_rows * (size_t) K * sizeof(float));
        std::memcpy(out.data(), src, out.size());
        return true;
    }
    if (dst_type == GGML_TYPE_F16) {
        out.resize((size_t) n_rows * (size_t) K * sizeof(ggml_fp16_t));
        slice_parallel_rows(n_rows, K, [&](int64_t r0, int64_t r1) {
            ggml_fp32_to_fp16_row(src + (size_t) r0 * (size_t) K, reinterpret_cast<ggml_fp16_t *>(out.data()) + (size_t) r0 * (size_t) K, (r1 - r0) * K);
        });
        return true;
    }
    if (dst_type == GGML_TYPE_BF16) {
        out.resize((size_t) n_rows * (size_t) K * sizeof(ggml_bf16_t));
        slice_parallel_rows(n_rows, K, [&](int64_t r0, int64_t r1) {
            ggml_fp32_to_bf16_row_ref(src + (size_t) r0 * (size_t) K, reinterpret_cast<ggml_bf16_t *>(out.data()) + (size_t) r0 * (size_t) K, (r1 - r0) * K);
        });
        return true;
    }
    if (dst_type == GGML_TYPE_AIF175_U2) {
        if (n_rows % 16 != 0 || K % 512 != 0) return false;
        out.resize((size_t) n_rows * ggml_row_size(dst_type, K));
        return amp::aif175_encode_matrix(src, n_rows, K, out.data(), out.size());
    }
    const int64_t blck = ggml_blck_size(dst_type);
    if (blck <= 0 || (K % blck) != 0) return false;
    const size_t row_sz = ggml_row_size(dst_type, K);
    out.resize((size_t) n_rows * row_sz);
    ggml_quantize_init(dst_type);
    const float * eff_imat = (dst_type == GGML_TYPE_Q8_0 || dst_type == GGML_TYPE_NVFP4 || dst_type == GGML_TYPE_MXFP4) ? nullptr : imat_w;
    // only stock row-local types go parallel; anything else (e.g. a type with tensor-wide state) stays on one thread
    bool row_local = false;
    switch (dst_type) {
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: row_local = true; break;
        default: break;
    }
    if (!row_local) return ggml_quantize_chunk(dst_type, src, out.data(), 0, n_rows, K, eff_imat) == out.size();
    std::atomic<size_t> got{0};
    slice_parallel_rows(n_rows, K, [&](int64_t r0, int64_t r1) {
        got += ggml_quantize_chunk(dst_type, src, out.data(), r0 * K, r1 - r0, K, eff_imat);
    });
    return got.load() == out.size();
}

static bool write_padding_zeros(std::ofstream & fout, size_t nbytes) {
    static const char zeros[4096] = {};
    while (nbytes > 0) {
        const size_t chunk = std::min(nbytes, sizeof(zeros));
        fout.write(zeros, (std::streamsize) chunk);
        if (!fout.good()) return false;
        nbytes -= chunk;
    }
    return true;
}

static inline const char * amp_aitvl_encoder_revision_safe() {
#if defined(AITVL_ENCODER_REVISION_DECLARED)
    const char * r = aitvl_encoder_revision();
    return (r && r[0]) ? r : "null";
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
    const char * (*volatile fn)(void) = &aitvl_encoder_revision;
    if (fn) {
        const char * r = fn();
        return (r && r[0]) ? r : "null";
    }
    return "base-unversioned";
#else
#  if defined(_WIN32)
#    pragma message("P3 NOTE: build does not define AITVL_ENCODER_REVISION_DECLARED; define it when merging P1 so Windows hashes aitvl_encoder_revision().")
#  endif
    return "base-unversioned";
#endif
}

static inline bool amp_ai4_v3_format_supports_sink_safe(ggml_type type) {
#if defined(AI4_V3_FORMAT_SUPPORTS_SINK_DECLARED)
    return ai4_v3_format_supports_sink(type);
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
    bool (*volatile fn)(enum ggml_type) = &ai4_v3_format_supports_sink;
    if (fn) {
        return fn(type);
    }
    // Base-commit fallback (ab94690ac7): only AIT4V_U2_512 / AIT5V_U2_512 implement sink_cap/dead_col_mask.
    return (type == GGML_TYPE_AIT4V_U2_512 || type == GGML_TYPE_AIT5V_U2_512);
#else
#  if defined(_WIN32)
#    pragma message("P3 NOTE: build does not define AI4_V3_FORMAT_SUPPORTS_SINK_DECLARED; define it when merging P1 on Windows.")
#  endif
    return (type == GGML_TYPE_AIT4V_U2_512 || type == GGML_TYPE_AIT5V_U2_512);
#endif
}

// C++17 SFINAE hook for P4's AmpKlPolishOptions::val_reject_se (auto-activates when P4 merges).
template <typename T, typename = void>
struct amp_has_val_reject_se : std::false_type {};
template <typename T>
struct amp_has_val_reject_se<T, std::void_t<decltype(std::declval<T &>().val_reject_se)>> : std::true_type {};
template <typename T>
static inline void amp_set_val_reject_se_if_present(T & opts, double v, bool explicit_flag) {
    if constexpr (amp_has_val_reject_se<T>::value) {
        opts.val_reject_se = v;
        (void) explicit_flag;
    } else {
        (void) opts;
        if (explicit_flag) {
            fprintf(stderr, "[llama-amp-quantize] NOTE: --polish-val-reject-se %.3g parsed, inactive until P4 merges\n", v);
        }
    }
}

static std::string amp_compute_fold_sha256_hex(const amp::AmpFoldPlan & fold_plan, bool enable_fold, bool have_cal) {
    if (!enable_fold || !have_cal ||
        (fold_plan.norm_overrides_f32.empty() && fold_plan.col_div_by_tensor.empty() && fold_plan.row_mul_by_tensor.empty())) {
        return "none";
    }
    amp::Sha256 fs;
    fs.update_str("amp-fold-v1");
    std::vector<std::string> keys;
    keys.reserve(fold_plan.norm_overrides_f32.size() + fold_plan.col_div_by_tensor.size() + fold_plan.row_mul_by_tensor.size());
    for (const auto & kv : fold_plan.norm_overrides_f32) keys.push_back("N:" + kv.first);
    for (const auto & kv : fold_plan.col_div_by_tensor)    keys.push_back("C:" + kv.first);
    for (const auto & kv : fold_plan.row_mul_by_tensor)    keys.push_back("R:" + kv.first);
    std::sort(keys.begin(), keys.end());
    for (const auto & k : keys) {
        fs.update_str(k);
        const auto & v = (k[0] == 'N') ? fold_plan.norm_overrides_f32.at(k.substr(2))
                       : (k[0] == 'C') ? fold_plan.col_div_by_tensor.at(k.substr(2))
                                       : fold_plan.row_mul_by_tensor.at(k.substr(2));
        const uint64_t vn = (uint64_t) v.size();
        fs.update_pod(vn);
        if (!v.empty()) fs.update(v.data(), v.size() * sizeof(float));
    }
    return amp::Sha256::to_hex(fs.finish());
}

static inline void amp_update_encoder_identity(amp::Sha256 & s, const char * enc_ver, const char * aitvl_rev) {
    s.update_str(enc_ver ? enc_ver : "");
    s.update_str(aitvl_rev ? aitvl_rev : "");
}

// Resumable checkpoint shard header (96 bytes, bound to exact input + fold + YAQA + encoder config SHA-256).
struct ShardHeader {
    char     magic[8]; // "AMPSHD03" (ordinary) or "AMPB2S03" (B2 hot+cold bucket pair)
    int32_t  dst_type;
    uint32_t reserved;
    int64_t  K;
    int64_t  M;
    int64_t  E;
    uint64_t payload_bytes;
    uint8_t  config_sha256[32];
    uint8_t  payload_sha256[32];
};

static std::string g_expert_map_canon;   // canonical --expert-id-map text, mixed into shard config hashes
static std::string g_sink_cfg_canon;     // canonical effective CLI/env sink config (P1-7), mixed into shard_env_tag()

static constexpr const char * AMP_QUANT_ENCODER_VERSION = "enc-v1.5-v097";

static bool g_diag_h_only = false; // --diag-h-only: encode against diag(H_in) only

static int32_t amp_effective_yaqa_row_blk(ggml_type type, int64_t M, int32_t yaqa_row_blk, bool yaqa_row_blk_set) {
    // Only true cross-block trellis formats (AITk, AIT4V, AIT5V) raise default row_blk to 512.
    // Vernier (AITVL), AIF25/35_V3, AI65NL, and AI8H keep yaqa_row_blk (default 16) so output-side A coupling stays intact.
    const bool is_cross_blk_fmt = ai4_v3_is_aitk_type(type) ||
                                  type == GGML_TYPE_AIT5V_U2_512 ||
                                  type == GGML_TYPE_AIT4V_U2_512;
    if (!yaqa_row_blk_set && is_cross_blk_fmt) {
        return (int32_t) std::min<int64_t>(M, std::max<int64_t>(yaqa_row_blk, 512));
    }
    return yaqa_row_blk;
}

// Encode-time switches that change shard bytes without changing the inputs hashed below.
// Review-D B1 + F1: Effective v2 beam search tag (never hash unset env var as empty).
// Default is exact search (AMP_AITVL_V2_BEAM=0); approximate beam requires explicit opt-in.
static std::string g_aitvl_v2_search_tag = "fast-exact";

static std::string shard_env_tag() {
    std::string t = "twosided-v2;" + amp::amp_output_shrink_tag();
    if (g_diag_h_only) t += ";diag-h-only";
    if (!g_sink_cfg_canon.empty()) t += ";cli_sink=" + g_sink_cfg_canon;
    t += ";v2_search=" + g_aitvl_v2_search_tag;
    for (const char * k : {
            "AMP_ROW_PLAN_W", "AMP_FOLD_ROW_W", "AMP_YAQA_FOLD", "AMP_YAQA_ROW_BLK",
            "AMP_AIT5V_KEEP", "AMP_AIT5V_STARTS", "AMP_AITVL_MAX_BR",
            "AMP_AIT4V_KEEP", "AMP_AIT4V_STARTS", "AMP_AIT175V_BEAM", "AMP_AIT175V_EXACT",
            "AMP_AITVL_NO_HREFINE", "AMP_AIT175V_KEEP", "AMP_AIT2V_KEEP", "AMP_AIT3V_KEEP",
            "AI4_V3_AIF35_EDGES",
            "AMP_AITVL_PAR_ENC", "AMP_AIT25V2_SKIP_HREF", "AMP_AIT2V_COOP_G",
            "AMP_AITVL_V2_EXACT", "AMP_AITVL_V2_P1", "AMP_AITVL_V2_COOP_G",
            "AMP_AITVL_V2_NCLOSE", "AMP_AITVL_V2_LEGACY_STEER",
            "AMP_AITVL_LEGACY_FP16_U2", "AMP_AITVL_SHIFTED_BEAM", "AMP_AITVL_INTRA_LDLQ",
            "AMP_AIT5V_LEGACY_ENC", "AMP_AIT5V_LEGACY_BEAM", "AMP_CHOLESKY_HOST_FALLBACK",
            "AMP_AIT5V_PREBEAM_SINK", "AMP_AIT5V_PREBEAM_ITERS",
            "AMP_AUTO_ERRSINK", "AMP_SINK_CAP", "AMP_ZERO_HIT_PRIOR_FLOOR", "AMP_YAQA_GPU_ACC" }) {
        const char * v = std::getenv(k);
        t += ";";
        t += k;
        t += "=";
        t += v ? v : "";
    }
    return t;
}

// A_rho = (1 - rho) I + rho A_norm (A_norm: symmetric, mean diagonal 1), then the SwiGLU fold P^-1 A_rho P^-1
// (W_r <- p_r W_r makes H_O[i, j] <- H_O[i, j] / (p_i p_j)). rho >= 1 leaves A_norm unmixed.
static void make_shrunk_folded_output_factor(
        const std::vector<double> & A_norm, int64_t M, double rho, const std::vector<float> * row_mul,
        std::vector<double> & out) {
    out = A_norm;
    if (rho < 1.0) {
        for (int64_t i = 0; i < M; ++i) {
            double * oi = out.data() + (size_t) i * (size_t) M;
            for (int64_t j = 0; j < M; ++j) oi[j] *= rho;
            oi[i] += 1.0 - rho;
        }
    }
    if (row_mul && (int64_t) row_mul->size() >= M) {
        for (int64_t r = 0; r < M; ++r) {
            const double inv_pr = ((*row_mul)[(size_t) r] != 0.0f) ? (1.0 / (double) (*row_mul)[(size_t) r]) : 1.0;
            for (int64_t c = 0; c < M; ++c) {
                const double inv_pc = ((*row_mul)[(size_t) c] != 0.0f) ? (1.0 / (double) (*row_mul)[(size_t) c]) : 1.0;
                out[(size_t) r * (size_t) M + (size_t) c] *= inv_pr * inv_pc;
            }
        }
    }
}

static std::array<uint8_t, 32> compute_shard_config_sha256(
        const std::array<uint8_t, 32> & model_sha,
        bool have_cal,
        const std::array<uint8_t, 32> & cal_meta_toc_sha,
        bool have_yaqa,
        const std::array<uint8_t, 32> & yaqa_toc_sha,
        double yaqa_damp_out,
        int32_t yaqa_row_block,
        bool yaqa_keep_cal_b,
        bool moe_rare_damp_active,
        bool enable_fold,
        const std::vector<float> * col_div,
        const std::vector<float> * row_mul,
        const std::string & quality_str,
        const ai4_v3_encode_opts & enc_opts,
        bool allow_unwt,
        ggml_type dst_type) {
    amp::Sha256 s;
    s.update_str("amp-quant-shard-v7");
    amp_update_encoder_identity(s, AMP_QUANT_ENCODER_VERSION, amp_aitvl_encoder_revision_safe());
    s.update_str(g_expert_map_canon);
    s.update(model_sha.data(), 32);
    const uint8_t flags = (have_cal ? 1u : 0u) | (enable_fold ? 2u : 0u) | (allow_unwt ? 4u : 0u) |
                          (enc_opts.hess_scale ? 8u : 0u) | (enc_opts.verify_cpu ? 16u : 0u) | (have_yaqa ? 32u : 0u) |
                          (yaqa_keep_cal_b ? 64u : 0u) | (moe_rare_damp_active ? 128u : 0u);
    s.update_pod(flags);
    if (have_cal) s.update(cal_meta_toc_sha.data(), 32);
    if (have_yaqa) {
        s.update(yaqa_toc_sha.data(), 32);
        s.update_pod(yaqa_damp_out);
        s.update_pod(yaqa_row_block);
    }
    s.update_str(shard_env_tag());
    const uint64_t cd_n = col_div ? (uint64_t) col_div->size() : 0u;
    const uint64_t rm_n = row_mul ? (uint64_t) row_mul->size() : 0u;
    s.update_pod(cd_n);
    if (col_div && !col_div->empty()) s.update(col_div->data(), col_div->size() * sizeof(float));
    s.update_pod(rm_n);
    if (row_mul && !row_mul->empty()) s.update(row_mul->data(), row_mul->size() * sizeof(float));
    s.update_str(quality_str);
    const int32_t ldlq_i = (int32_t) enc_opts.ldlq_mode;
    const int32_t dst_i  = (int32_t) dst_type;
    const uint8_t psp_u8 = enc_opts.use_psp ? 1u : 0u;
    s.update_pod(ldlq_i);
    s.update_pod(enc_opts.mm_iters);
    s.update_pod(enc_opts.refine_passes);
    s.update_pod(psp_u8);
    s.update_pod(dst_i);
    return s.finish();
}

static std::array<uint8_t, 32> compute_bucket_shard_config_sha256(
        const std::array<uint8_t, 32> & model_sha,
        bool have_cal,
        const std::array<uint8_t, 32> & cal_meta_toc_sha,
        bool have_yaqa,
        const std::array<uint8_t, 32> & yaqa_toc_sha,
        double yaqa_damp_out,
        int32_t yaqa_row_block,
        bool yaqa_keep_cal_b,
        bool moe_rare_damp_active,
        bool enable_fold,
        const std::vector<float> * col_div,
        const std::vector<float> * row_mul,
        const std::string & quality_str,
        const ai4_v3_encode_opts & enc_opts,
        bool allow_unwt,
        ggml_type t_hot,
        ggml_type t_cold,
        int64_t n_hot,
        int64_t n_cold,
        const std::vector<uint16_t> & perm) {
    amp::Sha256 s;
    s.update_str("amp-quant-b2shard-v7");
    amp_update_encoder_identity(s, AMP_QUANT_ENCODER_VERSION, amp_aitvl_encoder_revision_safe());
    s.update_str(g_expert_map_canon);
    s.update(model_sha.data(), 32);
    const uint8_t flags = (have_cal ? 1u : 0u) | (enable_fold ? 2u : 0u) | (allow_unwt ? 4u : 0u) |
                          (enc_opts.hess_scale ? 8u : 0u) | (enc_opts.verify_cpu ? 16u : 0u) | (have_yaqa ? 32u : 0u) |
                          (yaqa_keep_cal_b ? 64u : 0u) | (moe_rare_damp_active ? 128u : 0u);
    s.update_pod(flags);
    if (have_cal) s.update(cal_meta_toc_sha.data(), 32);
    if (have_yaqa) {
        s.update(yaqa_toc_sha.data(), 32);
        s.update_pod(yaqa_damp_out);
        s.update_pod(yaqa_row_block);
    }
    s.update_str(shard_env_tag());
    const uint64_t cd_n = col_div ? (uint64_t) col_div->size() : 0u;
    const uint64_t rm_n = row_mul ? (uint64_t) row_mul->size() : 0u;
    s.update_pod(cd_n);
    if (col_div && !col_div->empty()) s.update(col_div->data(), col_div->size() * sizeof(float));
    s.update_pod(rm_n);
    if (row_mul && !row_mul->empty()) s.update(row_mul->data(), row_mul->size() * sizeof(float));
    s.update_str(quality_str);
    const int32_t ldlq_i = (int32_t) enc_opts.ldlq_mode;
    const int32_t th_i   = (int32_t) t_hot;
    const int32_t tc_i   = (int32_t) t_cold;
    const uint8_t psp_u8 = enc_opts.use_psp ? 1u : 0u;
    s.update_pod(ldlq_i);
    s.update_pod(enc_opts.mm_iters);
    s.update_pod(enc_opts.refine_passes);
    s.update_pod(psp_u8);
    s.update_pod(th_i);
    s.update_pod(tc_i);
    s.update_pod(n_hot);
    s.update_pod(n_cold);
    const uint64_t perm_n = (uint64_t) perm.size();
    s.update_pod(perm_n);
    if (!perm.empty()) s.update(perm.data(), perm.size() * sizeof(uint16_t));
    return s.finish();
}

static bool try_load_shard(
        const fs::path & shard_path,
        ggml_type expected_type,
        int64_t K, int64_t M, int64_t E,
        size_t expected_bytes,
        const std::array<uint8_t, 32> & expected_cfg_sha,
        std::vector<uint8_t> & out_payload) {
    std::ifstream ifs(shard_path, std::ios::binary);
    if (!ifs) return false;
    ShardHeader hdr{};
    ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (ifs.gcount() != (std::streamsize) sizeof(hdr)) return false;
    if (std::memcmp(hdr.magic, "AMPSHD03", 8) != 0) return false;
    if (hdr.dst_type != (int32_t) expected_type || hdr.K != K || hdr.M != M || hdr.E != E ||
        hdr.payload_bytes != (uint64_t) expected_bytes) {
        return false;
    }
    if (std::memcmp(hdr.config_sha256, expected_cfg_sha.data(), 32) != 0) {
        return false; // config/cal/fold/options changed -> reject stale shard!
    }
    out_payload.resize(expected_bytes);
    ifs.read(reinterpret_cast<char *>(out_payload.data()), (std::streamsize) expected_bytes);
    if ((size_t) ifs.gcount() != expected_bytes) return false;

    amp::Sha256 sha;
    sha.update(out_payload.data(), out_payload.size());
    const auto got = sha.finish();
    return std::memcmp(got.data(), hdr.payload_sha256, 32) == 0;
}

static bool save_shard_atomic(
        const fs::path & shard_path,
        ggml_type dst_type,
        int64_t K, int64_t M, int64_t E,
        const std::array<uint8_t, 32> & cfg_sha,
        const std::vector<uint8_t> & payload) {
    ShardHeader hdr{};
    std::memcpy(hdr.magic, "AMPSHD03", 8);
    hdr.dst_type      = (int32_t) dst_type;
    hdr.K             = K;
    hdr.M             = M;
    hdr.E             = E;
    hdr.payload_bytes = (uint64_t) payload.size();
    std::memcpy(hdr.config_sha256, cfg_sha.data(), 32);
    amp::Sha256 sha;
    sha.update(payload.data(), payload.size());
    const auto dig = sha.finish();
    std::memcpy(hdr.payload_sha256, dig.data(), 32);

    const fs::path tmp = amp::make_unique_tmp_path(shard_path);
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char *>(payload.data()), (std::streamsize) payload.size());
    ofs.flush();
    const bool ok = ofs.good();
    ofs.close();
    if (!ok) {
        std::error_code ec;
        fs::remove(tmp, ec);
        return false;
    }
    return amp::atomic_replace_file(tmp, shard_path);
}

static bool try_load_bucket_shard(
        const fs::path & shard_path,
        ggml_type expected_hot,
        ggml_type expected_cold,
        int64_t K, int64_t M, int64_t E,
        size_t expected_hot_bytes,
        size_t expected_cold_bytes,
        const std::array<uint8_t, 32> & expected_cfg_sha,
        std::vector<uint8_t> & out_hot,
        std::vector<uint8_t> & out_cold) {
    std::ifstream ifs(shard_path, std::ios::binary);
    if (!ifs) return false;
    ShardHeader hdr{};
    ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (ifs.gcount() != (std::streamsize) sizeof(hdr)) return false;
    if (std::memcmp(hdr.magic, "AMPB2S03", 8) != 0) return false;
    const uint64_t tot_bytes = (uint64_t) expected_hot_bytes + (uint64_t) expected_cold_bytes;
    if (hdr.dst_type != (int32_t) expected_hot || hdr.reserved != (uint32_t) expected_cold ||
        hdr.K != K || hdr.M != M || hdr.E != E || hdr.payload_bytes != tot_bytes) {
        return false;
    }
    if (std::memcmp(hdr.config_sha256, expected_cfg_sha.data(), 32) != 0) return false;
    out_hot.resize(expected_hot_bytes);
    out_cold.resize(expected_cold_bytes);
    ifs.read(reinterpret_cast<char *>(out_hot.data()), (std::streamsize) expected_hot_bytes);
    if ((size_t) ifs.gcount() != expected_hot_bytes) return false;
    ifs.read(reinterpret_cast<char *>(out_cold.data()), (std::streamsize) expected_cold_bytes);
    if ((size_t) ifs.gcount() != expected_cold_bytes) return false;
    amp::Sha256 sha;
    sha.update(out_hot.data(), out_hot.size());
    sha.update(out_cold.data(), out_cold.size());
    const auto got = sha.finish();
    return std::memcmp(got.data(), hdr.payload_sha256, 32) == 0;
}

static bool save_bucket_shard_atomic(
        const fs::path & shard_path,
        ggml_type t_hot,
        ggml_type t_cold,
        int64_t K, int64_t M, int64_t E,
        const std::array<uint8_t, 32> & cfg_sha,
        const std::vector<uint8_t> & hot_payload,
        const std::vector<uint8_t> & cold_payload) {
    ShardHeader hdr{};
    std::memcpy(hdr.magic, "AMPB2S03", 8);
    hdr.dst_type      = (int32_t) t_hot;
    hdr.reserved      = (uint32_t) t_cold;
    hdr.K             = K;
    hdr.M             = M;
    hdr.E             = E;
    hdr.payload_bytes = (uint64_t) hot_payload.size() + (uint64_t) cold_payload.size();
    std::memcpy(hdr.config_sha256, cfg_sha.data(), 32);
    amp::Sha256 sha;
    sha.update(hot_payload.data(), hot_payload.size());
    sha.update(cold_payload.data(), cold_payload.size());
    const auto psha = sha.finish();
    std::memcpy(hdr.payload_sha256, psha.data(), 32);

    const fs::path tmp = amp::make_unique_tmp_path(shard_path);
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char *>(hot_payload.data()), (std::streamsize) hot_payload.size());
    ofs.write(reinterpret_cast<const char *>(cold_payload.data()), (std::streamsize) cold_payload.size());
    ofs.flush();
    const bool ok = ofs.good();
    ofs.close();
    if (!ok) {
        std::error_code ec;
        fs::remove(tmp, ec);
        return false;
    }
    return amp::atomic_replace_file(tmp, shard_path);
}

// [M5] One atomic, hashed file per tensor: hot payload, cold payload, the NVFP4 per-expert scales and the report rows. The scales can
// never be paired with weights from another run because they live in the same checksummed payload (no sidecar).
static bool save_m5_shard_atomic(
        const fs::path & shard_path, ggml_type t_hot, ggml_type t_cold, int64_t K, int64_t M, int64_t E,
        const std::array<uint8_t, 32> & cfg_sha,
        const std::vector<uint8_t> & hot, const std::vector<uint8_t> & cold,
        const std::vector<float> & sc_hot, const std::vector<float> & sc_cold, const std::string & rows) {
    ShardHeader hdr{};
    std::memcpy(hdr.magic, "AMPM5S01", 8);
    hdr.dst_type = (int32_t) t_hot;
    hdr.reserved = (uint32_t) t_cold;
    hdr.K = K; hdr.M = M; hdr.E = E;
    hdr.payload_bytes = (uint64_t) hot.size() + cold.size() + sc_hot.size() * sizeof(float) + sc_cold.size() * sizeof(float) + rows.size();
    std::memcpy(hdr.config_sha256, cfg_sha.data(), 32);
    amp::Sha256 sha;
    sha.update(hot.data(), hot.size());
    sha.update(cold.data(), cold.size());
    sha.update(sc_hot.data(), sc_hot.size() * sizeof(float));
    sha.update(sc_cold.data(), sc_cold.size() * sizeof(float));
    sha.update(rows.data(), rows.size());
    const auto psha = sha.finish();
    std::memcpy(hdr.payload_sha256, psha.data(), 32);
    const fs::path tmp = amp::make_unique_tmp_path(shard_path);
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char *>(hot.data()), (std::streamsize) hot.size());
    ofs.write(reinterpret_cast<const char *>(cold.data()), (std::streamsize) cold.size());
    ofs.write(reinterpret_cast<const char *>(sc_hot.data()), (std::streamsize) (sc_hot.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char *>(sc_cold.data()), (std::streamsize) (sc_cold.size() * sizeof(float)));
    ofs.write(rows.data(), (std::streamsize) rows.size());
    ofs.flush();
    const bool ok = ofs.good();
    ofs.close();
    if (!ok) { std::error_code ec; fs::remove(tmp, ec); return false; }
    return amp::atomic_replace_file(tmp, shard_path);
}

static bool try_load_m5_shard(
        const fs::path & shard_path, ggml_type t_hot, ggml_type t_cold, int64_t K, int64_t M, int64_t E,
        const std::array<uint8_t, 32> & cfg_sha,
        std::vector<uint8_t> & hot, std::vector<uint8_t> & cold,
        std::vector<float> & sc_hot, std::vector<float> & sc_cold, std::string & rows) {
    // Nothing read from a shard is visible to the caller unless the whole file validates: a rejected shard leaves the
    // scales at 1.0 and the rows empty, so a fresh encode starts from a clean state (no rows or scales of a corrupt file).
    auto reject = [&]() {
        rows.clear();
        std::fill(sc_hot.begin(), sc_hot.end(), 1.0f);
        std::fill(sc_cold.begin(), sc_cold.end(), 1.0f);
        return false;
    };
    rows.clear();
    std::ifstream ifs(shard_path, std::ios::binary);
    if (!ifs) return reject();
    ShardHeader hdr{};
    ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (ifs.gcount() != (std::streamsize) sizeof(hdr) || std::memcmp(hdr.magic, "AMPM5S01", 8) != 0) return reject();
    if (hdr.dst_type != (int32_t) t_hot || hdr.reserved != (uint32_t) t_cold || hdr.K != K || hdr.M != M || hdr.E != E) return reject();
    if (std::memcmp(hdr.config_sha256, cfg_sha.data(), 32) != 0) return reject();
    const uint64_t fixed = (uint64_t) hot.size() + cold.size() + sc_hot.size() * sizeof(float) + sc_cold.size() * sizeof(float);
    if (hdr.payload_bytes < fixed || hdr.payload_bytes - fixed > (64ull << 20)) return reject(); // the exact payload length is part of the contract
    std::string tmp_rows((size_t) (hdr.payload_bytes - fixed), '\0');
    ifs.read(reinterpret_cast<char *>(hot.data()), (std::streamsize) hot.size());
    ifs.read(reinterpret_cast<char *>(cold.data()), (std::streamsize) cold.size());
    ifs.read(reinterpret_cast<char *>(sc_hot.data()), (std::streamsize) (sc_hot.size() * sizeof(float)));
    ifs.read(reinterpret_cast<char *>(sc_cold.data()), (std::streamsize) (sc_cold.size() * sizeof(float)));
    if (!tmp_rows.empty()) ifs.read(&tmp_rows[0], (std::streamsize) tmp_rows.size());
    if (!ifs) return reject();
    char extra = 0;
    ifs.read(&extra, 1);
    if (ifs.gcount() != 0) return reject(); // trailing bytes: not our file
    amp::Sha256 sha;
    sha.update(hot.data(), hot.size());
    sha.update(cold.data(), cold.size());
    sha.update(sc_hot.data(), sc_hot.size() * sizeof(float));
    sha.update(sc_cold.data(), sc_cold.size() * sizeof(float));
    sha.update(tmp_rows.data(), tmp_rows.size());
    const auto got = sha.finish();
    if (std::memcmp(got.data(), hdr.payload_sha256, 32) != 0) return reject();
    rows = std::move(tmp_rows); // published only after the checksum matched
    return true;
}

// [HiLo] Per-tensor checksummed resume shard (*.hshard): metadata + row_perm + enc_hi + enc_lo in one atomic file.
struct HiloShardMeta {
    uint64_t yaqa_hi;
    uint64_t yaqa_lo;
    double   hi_share;
    double   min_cos;
    uint32_t rank_source;
    uint8_t  yaqa_used;
    uint8_t  yaqa_dropped;
    uint8_t  verified;
    uint8_t  reserved;
};
static_assert(sizeof(HiloShardMeta) == 40, "HiloShardMeta must be 40 packed bytes");

static std::array<uint8_t, 32> compute_hilo_shard_config_sha256(
        const std::array<uint8_t, 32> & model_sha,
        bool have_cal,
        const std::array<uint8_t, 32> & cal_meta_toc_sha,
        bool have_yaqa,
        const std::array<uint8_t, 32> & yaqa_toc_sha,
        double yaqa_damp_out,
        int32_t yaqa_row_block,
        bool yaqa_row_block_set,
        bool yaqa_keep_cal_b,
        bool moe_rare_damp_active,
        bool enable_fold,
        const std::vector<float> * col_div,
        const std::vector<float> * row_mul,
        const std::vector<double> * row_sens,
        const std::string & quality_str,
        const ai4_v3_encode_opts & enc_opts,
        bool allow_unwt,
        ggml_type type_hi,
        ggml_type type_lo,
        int64_t m_hi,
        int64_t m_lo,
        int64_t m_packed,
        bool per_expert) {
    amp::Sha256 s;
    s.update_str("amp-quant-hshard-v1");
    amp_update_encoder_identity(s, AMP_QUANT_ENCODER_VERSION, amp_aitvl_encoder_revision_safe());
    s.update_str(g_expert_map_canon);
    s.update(model_sha.data(), 32);
    const uint16_t flags = (have_cal ? 1u : 0u) | (enable_fold ? 2u : 0u) | (allow_unwt ? 4u : 0u) |
                           (enc_opts.hess_scale ? 8u : 0u) | (enc_opts.verify_cpu ? 16u : 0u) | (have_yaqa ? 32u : 0u) |
                           (yaqa_keep_cal_b ? 64u : 0u) | (moe_rare_damp_active ? 128u : 0u) |
                           (per_expert ? 256u : 0u) | (yaqa_row_block_set ? 512u : 0u);
    s.update_pod(flags);
    if (have_cal) s.update(cal_meta_toc_sha.data(), 32);
    if (have_yaqa) {
        s.update(yaqa_toc_sha.data(), 32);
        s.update_pod(yaqa_damp_out);
        s.update_pod(yaqa_row_block);
    }
    s.update_str(shard_env_tag());
    const uint64_t cd_n = col_div ? (uint64_t) col_div->size() : 0u;
    const uint64_t rm_n = row_mul ? (uint64_t) row_mul->size() : 0u;
    const uint64_t rs_n = row_sens ? (uint64_t) row_sens->size() : 0u;
    s.update_pod(cd_n);
    if (col_div && !col_div->empty()) s.update(col_div->data(), col_div->size() * sizeof(float));
    s.update_pod(rm_n);
    if (row_mul && !row_mul->empty()) s.update(row_mul->data(), row_mul->size() * sizeof(float));
    s.update_pod(rs_n);
    if (row_sens && !row_sens->empty()) s.update(row_sens->data(), row_sens->size() * sizeof(double));
    s.update_str(quality_str);
    const int32_t ldlq_i = (int32_t) enc_opts.ldlq_mode;
    const int32_t th_i   = (int32_t) type_hi;
    const int32_t tl_i   = (int32_t) type_lo;
    const uint8_t psp_u8 = enc_opts.use_psp ? 1u : 0u;
    s.update_pod(ldlq_i);
    s.update_pod(enc_opts.mm_iters);
    s.update_pod(enc_opts.refine_passes);
    s.update_pod(psp_u8);
    s.update_pod(th_i);
    s.update_pod(tl_i);
    s.update_pod(m_hi);
    s.update_pod(m_lo);
    s.update_pod(m_packed);
    return s.finish();
}

static bool save_hilo_shard_atomic(
        const fs::path & shard_path,
        ggml_type type_hi,
        ggml_type type_lo,
        int64_t K, int64_t M, int64_t E,
        const std::array<uint8_t, 32> & cfg_sha,
        const HiloShardMeta & meta,
        const std::vector<int32_t> & row_perm,
        const std::vector<uint8_t> & enc_hi,
        const std::vector<uint8_t> & enc_lo) {
    const uint64_t perm_bytes = (uint64_t) row_perm.size() * sizeof(int32_t);
    ShardHeader hdr{};
    std::memcpy(hdr.magic, "AMPHLS01", 8);
    hdr.dst_type      = (int32_t) type_hi;
    hdr.reserved      = (uint32_t) type_lo;
    hdr.K             = K;
    hdr.M             = M;
    hdr.E             = E;
    hdr.payload_bytes = (uint64_t) sizeof(HiloShardMeta) + perm_bytes + (uint64_t) enc_hi.size() + (uint64_t) enc_lo.size();
    std::memcpy(hdr.config_sha256, cfg_sha.data(), 32);
    amp::Sha256 sha;
    sha.update(&meta, sizeof(meta));
    if (perm_bytes > 0) sha.update(row_perm.data(), (size_t) perm_bytes);
    if (!enc_hi.empty()) sha.update(enc_hi.data(), enc_hi.size());
    if (!enc_lo.empty()) sha.update(enc_lo.data(), enc_lo.size());
    const auto psha = sha.finish();
    std::memcpy(hdr.payload_sha256, psha.data(), 32);

    const fs::path tmp = amp::make_unique_tmp_path(shard_path);
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char *>(&meta), sizeof(meta));
    if (perm_bytes > 0) ofs.write(reinterpret_cast<const char *>(row_perm.data()), (std::streamsize) perm_bytes);
    if (!enc_hi.empty()) ofs.write(reinterpret_cast<const char *>(enc_hi.data()), (std::streamsize) enc_hi.size());
    if (!enc_lo.empty()) ofs.write(reinterpret_cast<const char *>(enc_lo.data()), (std::streamsize) enc_lo.size());
    ofs.flush();
    const bool ok = ofs.good();
    ofs.close();
    if (!ok) {
        std::error_code ec;
        fs::remove(tmp, ec);
        return false;
    }
    return amp::atomic_replace_file(tmp, shard_path);
}

static bool try_load_hilo_shard(
        const fs::path & shard_path,
        ggml_type expected_hi,
        ggml_type expected_lo,
        int64_t K, int64_t M, int64_t E,
        int64_t m_hi, int64_t m_packed, bool per_expert,
        size_t expected_hi_bytes,
        size_t expected_lo_bytes,
        const std::array<uint8_t, 32> & expected_cfg_sha,
        HiloShardMeta & out_meta,
        std::vector<int32_t> & out_perm,
        std::vector<uint8_t> & out_hi,
        std::vector<uint8_t> & out_lo) {
    std::error_code ec;
    if (!fs::exists(shard_path, ec) || ec) return false;
    auto reject = [&](const char * why) {
        fprintf(stderr, "WARNING: rejecting HiLo shard '%s' (%s); re-encoding\n", shard_path.string().c_str(), why);
        return false;
    };
    std::ifstream ifs(shard_path, std::ios::binary);
    if (!ifs) return reject("unreadable");
    ShardHeader hdr{};
    ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (ifs.gcount() != (std::streamsize) sizeof(hdr)) return reject("truncated header");
    if (std::memcmp(hdr.magic, "AMPHLS01", 8) != 0) return reject("bad magic");
    if (hdr.dst_type != (int32_t) expected_hi || hdr.reserved != (uint32_t) expected_lo ||
        hdr.K != K || hdr.M != M || hdr.E != E) {
        return reject("dimension or type mismatch");
    }
    if (std::memcmp(hdr.config_sha256, expected_cfg_sha.data(), 32) != 0) {
        return reject("config/fingerprint mismatch");
    }
    const int64_t n_maps = per_expert ? E : 1;
    size_t perm_count = 0, perm_bytes = 0, expected_payload = 0;
    if (m_packed <= 0 || n_maps <= 0 ||
        !amp::safe_mul_size((size_t) m_packed, (size_t) n_maps, perm_count) ||
        !amp::safe_mul_size(perm_count, sizeof(int32_t), perm_bytes) ||
        expected_hi_bytes > std::numeric_limits<size_t>::max() - sizeof(HiloShardMeta) ||
        perm_bytes > std::numeric_limits<size_t>::max() - (sizeof(HiloShardMeta) + expected_hi_bytes) ||
        expected_lo_bytes > std::numeric_limits<size_t>::max() - (sizeof(HiloShardMeta) + expected_hi_bytes + perm_bytes)) {
        return reject("invalid expected sizes");
    }
    expected_payload = sizeof(HiloShardMeta) + perm_bytes + expected_hi_bytes + expected_lo_bytes;
    if (hdr.payload_bytes != (uint64_t) expected_payload) return reject("payload size mismatch");

    HiloShardMeta tmp_meta{};
    std::vector<int32_t> tmp_perm(perm_count);
    std::vector<uint8_t> tmp_hi(expected_hi_bytes);
    std::vector<uint8_t> tmp_lo(expected_lo_bytes);
    ifs.read(reinterpret_cast<char *>(&tmp_meta), sizeof(tmp_meta));
    if (perm_bytes > 0) ifs.read(reinterpret_cast<char *>(tmp_perm.data()), (std::streamsize) perm_bytes);
    if (!tmp_hi.empty()) ifs.read(reinterpret_cast<char *>(tmp_hi.data()), (std::streamsize) tmp_hi.size());
    if (!tmp_lo.empty()) ifs.read(reinterpret_cast<char *>(tmp_lo.data()), (std::streamsize) tmp_lo.size());
    if (!ifs) return reject("truncated payload");
    char extra = 0;
    ifs.read(&extra, 1);
    if (ifs.gcount() != 0) return reject("trailing bytes");

    amp::Sha256 sha;
    sha.update(&tmp_meta, sizeof(tmp_meta));
    if (perm_bytes > 0) sha.update(tmp_perm.data(), perm_bytes);
    if (!tmp_hi.empty()) sha.update(tmp_hi.data(), tmp_hi.size());
    if (!tmp_lo.empty()) sha.update(tmp_lo.data(), tmp_lo.size());
    const auto got = sha.finish();
    if (std::memcmp(got.data(), hdr.payload_sha256, 32) != 0) return reject("payload SHA-256 mismatch");
    if (tmp_meta.rank_source > (uint32_t) amp::AMP_HILO_RANK_CURVATURE ||
        tmp_meta.yaqa_used > 1u || tmp_meta.yaqa_dropped > 1u || tmp_meta.verified > 1u ||
        !std::isfinite(tmp_meta.hi_share) || !std::isfinite(tmp_meta.min_cos)) {
        return reject("corrupt metadata");
    }
    if (!llama_hilo_validate_perm(tmp_perm.data(), m_hi, m_packed, n_maps, M).empty()) {
        return reject("invalid row_perm");
    }
    out_meta = tmp_meta;
    out_perm = std::move(tmp_perm);
    out_hi   = std::move(tmp_hi);
    out_lo   = std::move(tmp_lo);
    return true;
}

enum class SmokeStatus {
    PASS = 0,
    LOAD_FAILED = 1, // OOM / host too small -> WARN and preserve output GGUF!
    CORRUPT = 2,     // NaN / Inf / degenerate logits -> FAIL and delete broken temp output!
};

struct SmokeRouteCapture {
    bool    active     = false;
    int32_t max_tokens = 16;
    std::map<int32_t, amp::AmpRoutingSample> by_layer;
};

static bool smoke_route_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cap = static_cast<SmokeRouteCapture *>(user_data);
    if (!cap || !cap->active || !t) return false;
    int layer = -1, parsed = 0;
    const bool is_topk =
        std::sscanf(t->name, "ffn_moe_topk-%d%n", &layer, &parsed) == 1 &&
        parsed > 0 && t->name[parsed] == '\0' && layer >= 0 &&
        t->type == GGML_TYPE_I32 && t->ne[0] > 0 && t->ne[0] <= 64 &&
        t->ne[1] > 0 && t->ne[2] == 1 && t->ne[3] == 1 &&
        t->nb[0] == sizeof(int32_t);
    if (ask) return is_topk;
    if (!is_topk) return true;
    const int32_t top_k  = (int32_t) t->ne[0];
    const int32_t n_take = (int32_t) std::min<int64_t>(t->ne[1], (int64_t) cap->max_tokens);
    if (n_take <= 0) return true;
    amp::AmpRoutingSample sample;
    sample.layer_name = "blk." + std::to_string(layer);
    sample.top_k      = top_k;
    sample.expert_ids.resize((size_t) top_k * (size_t) n_take);
    const size_t row_bytes = (size_t) top_k * sizeof(int32_t);
    ggml_backend_tensor_get_2d(t, sample.expert_ids.data(), 0, row_bytes, (size_t) n_take, t->nb[1], row_bytes);
    cap->by_layer[layer] = std::move(sample);
    return true;
}

struct SmokeGenResult {
    bool    ok        = false;
    bool    hit_eog   = false;
    bool    hit_cap   = false;
    bool    nonfinite = false;
    int32_t tokens    = 0;
};

static SmokeGenResult run_greedy_smoke_gen(
        llama_context * lctx,
        const llama_vocab * vocab,
        int32_t start_pos,
        int32_t first_logit_idx,
        int32_t max_gen_toks) {
    SmokeGenResult res;
    if (!lctx || !vocab || max_gen_toks <= 0) return res;
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) return res;
    auto argmax_tok = [&](const float * logits, bool & nonfin_out) -> llama_token {
        nonfin_out = false;
        if (!logits) return -1;
        if (!std::isfinite(logits[0])) { nonfin_out = true; return -1; }
        llama_token best = 0;
        float best_v = logits[0];
        for (int v = 1; v < n_vocab; ++v) {
            if (!std::isfinite(logits[v])) { nonfin_out = true; return -1; }
            if (logits[v] > best_v) {
                best_v = logits[v];
                best   = (llama_token) v;
            }
        }
        return best;
    };
    bool nonfin = false;
    llama_token next_tok = argmax_tok(llama_get_logits_ith(lctx, first_logit_idx), nonfin);
    if (nonfin) { res.nonfinite = true; return res; }
    if (next_tok < 0) return res;
    int32_t generated = 0;
    int32_t pos = start_pos;
    while (generated < max_gen_toks) {
        if (llama_vocab_is_eog(vocab, next_tok)) {
            res.ok      = true;
            res.hit_eog = true;
            res.tokens  = generated;
            return res;
        }
        ++generated;
        if (generated >= max_gen_toks) {
            res.ok      = true;
            res.hit_cap = true;
            res.tokens  = generated;
            return res;
        }
        common_batch gbatch(lctx);
        gbatch.add(next_tok, pos, 0, true);
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, gbatch.get()) != 0) {
            res.tokens = generated;
            return res;
        }
        ++pos;
        next_tok = argmax_tok(llama_get_logits_ith(lctx, 0), nonfin);
        if (nonfin) { res.nonfinite = true; res.tokens = generated; return res; }
        if (next_tok < 0) { res.tokens = generated; return res; }
    }
    res.ok      = true;
    res.hit_cap = true;
    res.tokens  = generated;
    return res;
}

// Live 64-token forward-pass smoke verification loading the newly written GGUF through llama.cpp itself.
// Uses amp_estimate_auto_ngl (never hardcoded 999), never deletes output on VRAM/RAM load failure,
// and tightens PPL/distribution checks against uniform-random failure & source-model drift.
static SmokeStatus run_live_smoke_check(
        const std::string & quant_gguf_path,
        const std::string & src_gguf_path,
        const std::string & ple_path,
        uint64_t quant_file_size,
        uint64_t src_file_size,
        int32_t smoke_tokens,
        int32_t smoke_gen_toks,
        int32_t ngl,
        int32_t n_threads,
        bool cpu_only,
        std::string & err_out) {
    if (smoke_tokens <= 0) return SmokeStatus::PASS;
    llama_backend_init();

    const int32_t eff_ngl = (ngl >= 0)
        ? (cpu_only ? 0 : ngl)
        : amp::amp_estimate_auto_ngl(quant_gguf_path, quant_file_size, cpu_only);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = eff_ngl;

    auto load_with_ple = [&](const std::string & base_path, const llama_model_params & mp, bool skip_if_present) -> llama_model * {
        amp::AmpModelSource src;
        if (!amp::amp_inspect_model_sources(base_path, ple_path, src, nullptr, skip_if_present)) {
            return nullptr;
        }
        return amp::amp_load_model_with_sources(src, mp);
    };

    llama_model * model = load_with_ple(quant_gguf_path, mparams, true);
    if (!model) {
        err_out = "smoke check skipped (load/VRAM failure at ngl=" + std::to_string(eff_ngl) + ")";
        return SmokeStatus::LOAD_FAILED;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string text = amp::build_default_calibration_corpus(4096);
    std::vector<llama_token> toks = common_tokenize(vocab, text, false, true);
    const int32_t n_eval = std::min<int32_t>(smoke_tokens, (int32_t) toks.size());
    if (n_eval < 4) {
        llama_model_free(model);
        err_out = "smoke check skipped (tokenizer returned < 4 tokens)";
        return SmokeStatus::LOAD_FAILED;
    }

    const int32_t n_ref_pos = std::min<int32_t>(16, n_eval - 1);
    const int32_t eff_gen_toks = std::clamp<int32_t>(smoke_gen_toks, 0, 4096);

    SmokeRouteCapture quant_routes;
    quant_routes.active     = true;
    quant_routes.max_tokens = n_ref_pos;

    llama_context_params cparams = llama_context_default_params();
    const uint64_t q_ctx_need = (uint64_t) std::max<int32_t>(64, n_eval) + (uint64_t) eff_gen_toks + 4u;
    cparams.n_ctx           = (uint32_t) std::min<uint64_t>(q_ctx_need, 1048576u);
    cparams.n_batch         = (uint32_t) std::max<int32_t>(64, n_eval);
    cparams.n_ubatch        = cparams.n_batch;
    cparams.n_threads       = (n_threads > 0) ? n_threads : 4;
    cparams.n_threads_batch = cparams.n_threads;
    cparams.cb_eval         = smoke_route_eval_cb;
    cparams.cb_eval_user_data = &quant_routes;

    llama_context * lctx = llama_init_from_model(model, cparams);
    if (!lctx) {
        llama_model_free(model);
        err_out = "smoke check skipped (llama_init_from_model OOM/failure)";
        return SmokeStatus::LOAD_FAILED;
    }

    common_batch batch(lctx);
    const llama_token bos = llama_vocab_bos(vocab);
    const bool use_bos    = (bos >= 0 && llama_vocab_get_add_bos(vocab));
    for (int32_t k = 0; k < n_eval; ++k) {
        batch.add((k == 0 && use_bos) ? bos : toks[(size_t) k], k, 0, true);
    }
    const int rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    quant_routes.active = false;
    if (rc != 0) {
        llama_free(lctx);
        llama_model_free(model);
        err_out = "smoke check failed: forward pass returned rc=" + std::to_string(rc);
        return SmokeStatus::CORRUPT;
    }

    const int n_vocab = llama_vocab_n_tokens(vocab);
    double nll_sum = 0.0;
    int n_scored = 0;
    std::vector<std::vector<float>> quant_logp;
    std::vector<int32_t> quant_top1;
    quant_logp.reserve((size_t) std::max<int32_t>(0, n_ref_pos));
    quant_top1.reserve((size_t) std::max<int32_t>(0, n_ref_pos));

    for (int32_t k = 0; k + 1 < n_eval; ++k) {
        const float * logits = llama_get_logits_ith(lctx, k);
        if (!logits) {
            llama_free(lctx);
            llama_model_free(model);
            err_out = "smoke check failed: null logits at pos " + std::to_string(k);
            return SmokeStatus::CORRUPT;
        }
        float max_l = -1e30f;
        int32_t best_v = 0;
        for (int v = 0; v < n_vocab; ++v) {
            if (!std::isfinite(logits[v])) {
                llama_free(lctx);
                llama_model_free(model);
                err_out = "smoke check failed: non-finite logit detected at pos " + std::to_string(k);
                return SmokeStatus::CORRUPT;
            }
            if (logits[v] > max_l) {
                max_l  = logits[v];
                best_v = v;
            }
        }
        double sum_e = 0.0;
        for (int v = 0; v < n_vocab; ++v) sum_e += std::exp((double) (logits[v] - max_l));
        const double lse = (double) max_l + std::log(std::max(sum_e, 1e-30));
        const llama_token next_tok = toks[(size_t) (k + 1)];
        if (next_tok >= 0 && next_tok < n_vocab) {
            nll_sum += lse - (double) logits[next_tok];
            ++n_scored;
        }
        if (k < n_ref_pos && n_vocab > 0 && n_vocab <= 300000) {
            std::vector<float> lp((size_t) n_vocab);
            for (int v = 0; v < n_vocab; ++v) lp[(size_t) v] = (float) ((double) logits[v] - lse);
            quant_logp.push_back(std::move(lp));
            quant_top1.push_back(best_v);
        }
    }

    SmokeGenResult quant_gen;
    if (eff_gen_toks > 0) {
        // Re-prefill the exact same n_ref_pos+1 prompt tokens used by the reference model so length ratio is apples-to-apples.
        llama_memory_clear(llama_get_memory(lctx), true);
        common_batch pbatch(lctx);
        for (int32_t k = 0; k <= n_ref_pos; ++k) {
            pbatch.add((k == 0 && use_bos) ? bos : toks[(size_t) k], k, 0, (k == n_ref_pos));
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, pbatch.get()) == 0) {
            quant_gen = run_greedy_smoke_gen(lctx, vocab, n_ref_pos + 1, n_ref_pos, eff_gen_toks);
        }
    }

    llama_free(lctx);
    llama_model_free(model);

    if (quant_gen.nonfinite) {
        err_out = "smoke check failed: non-finite logit detected during greedy generation";
        return SmokeStatus::CORRUPT;
    }

    const double mean_nll = (n_scored > 0) ? (nll_sum / (double) n_scored) : 100.0;
    const double ppl = std::exp(std::min(mean_nll, 50.0));
    // Tighten absolute ceiling well below uniform-random vocab PPL (e.g. < 5000 and < 0.1 * n_vocab)!
    const double max_ok_ppl = std::max(50.0, std::min(5000.0, 0.10 * (double) std::max(1, n_vocab)));
    if (!std::isfinite(ppl) || ppl > max_ok_ppl) {
        err_out = "smoke check failed: degenerate perplexity (" + std::to_string(ppl) +
                  " > threshold " + std::to_string(max_ok_ppl) + ")";
        return SmokeStatus::CORRUPT;
    }

    // Optional fast 16-token source-vs-quant KLD + Top-1 + MoE routing agreement + length-inflation gate.
    double ref_kld = -1.0;
    amp::AmpAgenticGateMetrics gate;
    const uint64_t avail_ram = amp::get_available_host_ram_bytes();
    if (!src_gguf_path.empty() && !quant_logp.empty() &&
        (avail_ram == 0 || src_file_size <= (avail_ram * 60u) / 100u)) {
        llama_model_params sp = llama_model_default_params();
        sp.n_gpu_layers = (ngl >= 0) ? (cpu_only ? 0 : ngl) : amp::amp_estimate_auto_ngl(src_gguf_path, src_file_size, cpu_only);
        llama_model * smodel = load_with_ple(src_gguf_path, sp, false);
        if (smodel) {
            SmokeRouteCapture ref_routes;
            ref_routes.active     = !quant_routes.by_layer.empty();
            ref_routes.max_tokens = n_ref_pos;

            llama_context_params sc = llama_context_default_params();
            const uint64_t s_ctx_need = (uint64_t) std::max<int32_t>(32, n_ref_pos + 1) + (uint64_t) eff_gen_toks + 4u;
            sc.n_ctx           = (uint32_t) std::min<uint64_t>(s_ctx_need, 1048576u);
            sc.n_batch         = (uint32_t) std::max<int32_t>(32, n_ref_pos + 1);
            sc.n_ubatch        = sc.n_batch;
            sc.n_threads       = (n_threads > 0) ? n_threads : 4;
            sc.n_threads_batch = sc.n_threads;
            if (ref_routes.active) {
                sc.cb_eval           = smoke_route_eval_cb;
                sc.cb_eval_user_data = &ref_routes;
            }
            llama_context * sctx = llama_init_from_model(smodel, sc);
            if (sctx) {
                common_batch sbatch(sctx);
                for (int32_t k = 0; k <= n_ref_pos; ++k) {
                    sbatch.add((k == 0 && use_bos) ? bos : toks[(size_t) k], k, 0, true);
                }
                if (llama_process(sctx, LLAMA_PROCESS_TYPE_DECODE, sbatch.get()) == 0) {
                    ref_routes.active = false;
                    double kl_sum = 0.0;
                    int kl_n = 0;
                    int top1_ok = 0;
                    for (int32_t k = 0; k < (int32_t) quant_logp.size(); ++k) {
                        const float * slog = llama_get_logits_ith(sctx, k);
                        if (!slog) break;
                        float mx = -1e30f;
                        int32_t ref_top1 = 0;
                        for (int v = 0; v < n_vocab; ++v) {
                            if (slog[v] > mx) {
                                mx       = slog[v];
                                ref_top1 = v;
                            }
                        }
                        if ((size_t) k < quant_top1.size() && quant_top1[(size_t) k] == ref_top1) {
                            ++top1_ok;
                        }
                        double se = 0.0;
                        for (int v = 0; v < n_vocab; ++v) se += std::exp((double) (slog[v] - mx));
                        const double lse_s = (double) mx + std::log(std::max(se, 1e-30));
                        double kl = 0.0;
                        for (int v = 0; v < n_vocab; ++v) {
                            const double lp_s = (double) slog[v] - lse_s;
                            const double p_s  = std::exp(lp_s);
                            if (p_s > 0.0) kl += p_s * (lp_s - (double) quant_logp[(size_t) k][(size_t) v]);
                        }
                        kl_sum += std::max(0.0, kl);
                        ++kl_n;
                    }
                    if (kl_n > 0) {
                        ref_kld = kl_sum / (double) kl_n;
                        gate.kld = ref_kld;
                        gate.top1_agreement = (double) top1_ok / (double) kl_n;
                    }
                    if (!ref_routes.by_layer.empty() && !quant_routes.by_layer.empty()) {
                        std::vector<amp::AmpRoutingSample> r_vec, q_vec;
                        for (const auto & kv : ref_routes.by_layer) {
                            auto it = quant_routes.by_layer.find(kv.first);
                            if (it != quant_routes.by_layer.end()) {
                                r_vec.push_back(kv.second);
                                q_vec.push_back(it->second);
                            }
                        }
                        gate.routing_agreement = amp::amp_compute_routing_agreement(
                            r_vec, q_vec, &gate.routing_tokens_checked, &gate.routing_layers_checked);
                    }
                    SmokeGenResult ref_gen;
                    if (eff_gen_toks > 0 && quant_gen.ok) {
                        const llama_vocab * svocab = llama_model_get_vocab(smodel);
                        ref_gen = run_greedy_smoke_gen(sctx, svocab, n_ref_pos + 1, n_ref_pos, eff_gen_toks);
                        if (ref_gen.ok) {
                            gate.ref_gen_tokens     = (uint32_t) std::max<int32_t>(0, ref_gen.tokens);
                            gate.student_gen_tokens = (uint32_t) std::max<int32_t>(0, quant_gen.tokens);
                            gate.length_ratio = amp::amp_compute_length_inflation_ratio(
                                gate.student_gen_tokens, gate.ref_gen_tokens);
                        }
                    }
                }
                llama_free(sctx);
            }
            llama_model_free(smodel);
        }
    }

    if (ref_kld >= 0.0 && (!std::isfinite(ref_kld) || ref_kld > 5.0)) {
        err_out = "smoke check failed: severe distribution divergence vs source (KLD=" + std::to_string(ref_kld) + " > 5.0)";
        return SmokeStatus::CORRUPT;
    }

    if (ref_kld >= 0.0) {
        printf("[llama-amp-quantize] Live smoke check PASS (%d tokens, 0 NaNs, sanity PPL=%.2f, 16-tok KLD=%.4f",
               n_eval, ppl, ref_kld);
        if (gate.top1_agreement >= 0.0) {
            printf(" | diag: top1=%.1f%%", 100.0 * gate.top1_agreement);
        }
        if (gate.routing_agreement >= 0.0) {
            printf(", moe-route=%.1f%% (%u layers)", 100.0 * gate.routing_agreement, gate.routing_layers_checked);
        }
        if (gate.length_ratio >= 0.0) {
            printf(", len-ratio=%.2fx (%u/%u tok%s)", gate.length_ratio, gate.student_gen_tokens, gate.ref_gen_tokens,
                   quant_gen.hit_cap ? ", cap" : "");
        }
        printf(")\n");
    } else {
        printf("[llama-amp-quantize] Live smoke check PASS (%d tokens, 0 NaNs, sanity PPL=%.2f)\n", n_eval, ppl);
    }
    return SmokeStatus::PASS;
}

} // namespace

// Whether the runtime loader of this model takes a routed-expert hot/cold layout on `layers`. The planned header (every
// splittable *_exps tensor of those layers as one hot expert, the rest cold, plus the expert map) goes to a sparse file that
// is loaded without allocating, after the unchanged model loads the same way. 1: it loads, 0: only the unchanged model loads,
// -1: inconclusive (the unchanged model does not load here, or the probe file cannot be written).
static int amp_probe_bucket_runtime(gguf_context * gf_in, ggml_context * ggml_in, const std::string & model_path,
                                    const std::string & ple_path, const std::set<int32_t> & layers) {
    if (layers.empty()) return -1;
    ggml_log_callback prev_cb = nullptr;
    void * prev_ud = nullptr;
    llama_log_get(&prev_cb, &prev_ud);
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.no_alloc     = true;
    mp.load_mode    = LLAMA_LOAD_MODE_NONE;   // a mapped context asserts under no_alloc (same as the memory-fit pass)
    auto loads = [&](const std::string & path) -> bool {
        amp::AmpModelSource src;
        if (!amp::amp_inspect_model_sources(path, ple_path, src, nullptr, true)) return false;
        llama_model * m = amp::amp_load_model_with_sources(src, mp);
        if (!m) return false;
        llama_model_free(m);
        return true;
    };
    int verdict = -1;
    if (loads(model_path)) {
        gguf_context * g = gguf_init_empty();
        gguf_set_kv(g, gf_in);
        for (const char * k : { "split.no", "split.count", "split.tensors.count" }) gguf_remove_key(g, k);
        const int64_t n_t = gguf_get_n_tensors(gf_in);
        ggml_init_params ip = { (size_t) (2 * n_t + 16 + (int64_t) layers.size()) * ggml_tensor_overhead(), nullptr, true };
        ggml_context * meta = ggml_init(ip);
        std::set<int32_t> perm_done;
        for (int64_t i = 0; i < n_t; ++i) {
            const char * name = gguf_get_tensor_name(gf_in, i);
            const ggml_tensor * t = ggml_get_tensor(ggml_in, name);
            if (t == nullptr) continue;
            auto add = [&](const std::string & nm, ggml_type ty, int64_t ne2) {
                ggml_tensor * nt = ggml_new_tensor_4d(meta, ty, t->ne[0], t->ne[1], ne2, t->ne[3]);
                ggml_set_name(nt, nm.c_str());
                gguf_add_tensor(g, nt);
            };
            int il = -1;
            std::string hn, cn, pn;
            if (t->ne[2] < 2 || t->ne[3] != 1 || std::sscanf(name, "blk.%d.", &il) != 1 || layers.count(il) == 0 ||
                !amp::amp_bucket_split_tensor_names(name, hn, cn, pn)) {
                add(name, t->type, t->ne[2]);
                continue;
            }
            add(hn, t->type, 1);
            add(cn, t->type, t->ne[2] - 1);
            if (perm_done.insert(il).second) {
                ggml_tensor * pt = ggml_new_tensor_1d(meta, GGML_TYPE_I16, t->ne[2]);
                ggml_set_name(pt, pn.c_str());
                gguf_add_tensor(g, pt);
            }
        }
        std::error_code ec;
        fs::path probe = amp::make_unique_tmp_path(fs::temp_directory_path(ec) / "amp-bucket-probe");
        probe += ".gguf";
        if (!ec && gguf_write_to_file(g, probe.string().c_str(), /*only_meta=*/true)) {
            const size_t align = gguf_get_alignment(g);
            size_t data = 0;
            for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
                data = std::max(data, gguf_get_tensor_offset(g, i) + GGML_PAD(gguf_get_tensor_size(g, i), align));
            }
            fs::resize_file(probe, (uintmax_t) (gguf_get_meta_size(g) + data), ec);   // sparse where the filesystem allows
            if (!ec) verdict = loads(probe.string()) ? 1 : 0;
        }
        fs::remove(probe, ec);
        ggml_free(meta);
        gguf_free(g);
    }
    llama_log_set(prev_cb, prev_ud);
    return verdict;
}

// Merges several --cal shards into merge_dir/cal_merged_<hash>.ampcal, or reuses that file. Prints its own errors.
static bool merge_cal_shards(const std::vector<std::string> & cal_paths, const fs::path & merge_dir, std::string & merged_path) {
    uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&](const std::string & str) {
        for (unsigned char c : str) { h ^= c; h *= 0x100000001b3ULL; }
        h ^= 0xff; h *= 0x100000001b3ULL;
    };
    for (const auto & cp : cal_paths) {
        std::error_code e1, e2, e3;
        const fs::path canon = fs::weakly_canonical(fs::path(cp), e1);
        const auto sz = fs::file_size(cp, e2);
        const auto mt = fs::last_write_time(cp, e3);
        if (e2 || e3) {
            fprintf(stderr, "ERROR: cannot stat --cal '%s'\n", cp.c_str());
            return false;
        }
        mix(e1 ? cp : canon.string());
        mix(std::to_string((unsigned long long) sz));
        mix(std::to_string((long long) mt.time_since_epoch().count()));
    }
    char hbuf[17];
    snprintf(hbuf, sizeof(hbuf), "%016llx", (unsigned long long) h);
    std::error_code ec;
    fs::create_directories(merge_dir, ec);
    const fs::path merged = merge_dir / (std::string("cal_merged_") + hbuf + ".ampcal");
    amp::AmpCalReader probe;
    std::string merr;
    if (fs::exists(merged, ec) && probe.open(merged.string(), &merr)) {
        printf("[llama-amp-quantize] Reusing merged calibration '%s' (%zu shards)\n", merged.string().c_str(), cal_paths.size());
    } else {
        printf("[llama-amp-quantize] Merging %zu --cal shards into '%s'...\n", cal_paths.size(), merged.string().c_str());
        fflush(stdout);
        merr.clear();
        if (!amp::amp_merge_calibrations(cal_paths, merged.string(), &merr)) {
            fprintf(stderr, "ERROR: merging --cal shards failed: %s\n", merr.c_str());
            return false;
        }
    }
    merged_path = merged.string();
    return true;
}

struct MultiGpuEncode {
    amp::GpuSelection        gpus;
    fs::path                 exe;
    std::vector<std::string> args;      // the user's argv[1..]
    std::string              out_path;
    std::string              work_dir;  // empty: <out>.work
    std::vector<std::string> cal_paths;
    bool                     collect_yaqa = false;
    bool                     do_resume    = true;
    bool                     keep_work    = false;
    int                      n_threads    = 1;
};

// One shard worker per GPU (including HiLo splits via atomic .hshard files), then one assembling pass that writes the GGUF and runs KL polish.
static int run_multi_gpu_encode(const MultiGpuEncode & mg) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<std::string> & gpus = mg.gpus.resolved_gpu_tokens;
    const std::string all_gpus = amp::join_gpu_tokens(gpus);
    const int n_workers = (int) gpus.size();
    const std::string work_dir = mg.work_dir.empty() ? mg.out_path + ".work" : mg.work_dir;
    std::error_code ec;
    fs::create_directories(work_dir, ec);
    const fs::path lock_path = fs::path(work_dir) / "amp_quant.multigpu.lock";
    amp::FileLock lock;
    if (!lock.try_lock(lock_path)) {
        fprintf(stderr, "ERROR: cannot lock '%s': another multi-GPU encode uses this work dir, or the directory is not writable\n", lock_path.string().c_str());
        return 2;
    }
    auto finish = [&](int rc) {
        std::error_code e;
        lock.unlock();
        fs::remove(lock_path, e);
        if (rc == 0 && !mg.keep_work && mg.work_dir.empty() && fs::is_empty(work_dir, e) && !e) fs::remove(work_dir, e);
        return rc;
    };

    std::string merged_cal;
    if (mg.cal_paths.size() > 1) {
        if (!merge_cal_shards(mg.cal_paths, work_dir, merged_cal)) return finish(2);
        if (merged_cal.find(',') != std::string::npos) {
            fprintf(stderr, "ERROR: the work dir '%s' contains a comma, which --cal reads as a list separator; pass another --work-dir\n", work_dir.c_str());
            return finish(2);
        }
    }

    std::string yaqa_path;
    if (mg.collect_yaqa) {
        yaqa_path = (fs::path(work_dir) / "multigpu_auto.ampyaqa").string();
        printf("[llama-amp-quantize] Multi-GPU mode: collecting the YAQA factors once on GPUs [%s] -> '%s'\n", all_gpus.c_str(), yaqa_path.c_str());
        const int rc = amp::run_single_child(mg.exe, amp::build_yaqa_prepass_argv(mg.args, work_dir, merged_cal, yaqa_path), &all_gpus);
        if (rc != 0) {
            fprintf(stderr, "ERROR: the YAQA collection pass failed with exit code %d\n", rc);
            return finish(rc);
        }
    }

    printf("[llama-amp-quantize] Multi-GPU mode: %d workers (strictly 1 worker per GPU) on GPUs [%s] -> work dir '%s'\n", n_workers, all_gpus.c_str(), work_dir.c_str());
    std::vector<amp::WorkerJob> jobs((size_t) n_workers);
    for (int r = 0; r < n_workers; ++r) {
        amp::WorkerJob & job = jobs[(size_t) r];
        job.gpu_token = gpus[(size_t) r];
        job.label     = mg.gpus.display_labels[(size_t) r];
        job.args      = amp::build_worker_argv(mg.args, work_dir, merged_cal, yaqa_path, n_workers, r, std::max(1, mg.n_threads / n_workers));
    }
    amp::WorkerRunOptions ropts;
    ropts.exe       = mg.exe;
    ropts.log_dir   = work_dir;
    ropts.keep_logs = mg.keep_work;
    const amp::WorkerRunResult res = amp::run_multigpu_workers(jobs, ropts);
    if (res.exit_code != 0) {
        fprintf(stderr, "ERROR: multi-GPU encode %s; finished shards and worker logs are kept in '%s'. Run the same command%s to resume\n",
                res.interrupted ? "interrupted" : "failed", work_dir.c_str(), mg.do_resume ? "" : " without --no-resume");
        return finish(res.exit_code);
    }

    printf("[llama-amp-quantize] Multi-GPU mode: all %d workers finished in %.1f s, assembling '%s'\n", n_workers,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), mg.out_path.c_str());
    const int rc = amp::run_single_child(mg.exe, amp::build_assemble_argv(mg.args, work_dir, merged_cal, yaqa_path), &all_gpus);
    if (rc != 0) {
        fprintf(stderr, "ERROR: the assembling pass failed with exit code %d; finished shards are kept in '%s'. Run the same command%s to resume\n",
                rc, work_dir.c_str(), mg.do_resume ? "" : " without --no-resume");
    } else {
        printf("[llama-amp-quantize] Multi-GPU encode done in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return finish(rc);
}

int main(int argc, char ** argv) {
    amp::amp_install_log_filter(argc, argv);
    // progress lines must reach a redirected log as they happen
#if defined(_WIN32)
    setvbuf(stdout, nullptr, _IONBF, 0);   // the MSVC runtime has no line buffering and aborts on _IOLBF with size 0
#else
    setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
#ifdef GGML_USE_CUDA
    // Must execute before any CUDA driver/runtime initialization (default 8 falsely serializes >8 streams).
    {
        const auto conn_st = amp::enc_lanes::ensure_cuda_max_connections(
            amp::enc_lanes::kRecommendedCudaMaxConnections, /*force=*/false);
        if (!conn_st.warning.empty()) {
            fprintf(stderr, "[llama-amp-quantize] NOTE: %s\n", conn_st.warning.c_str());
        }
    }
#endif
    const auto t_start = std::chrono::steady_clock::now();
    const auto utc_now_iso = []() -> std::string {
        const std::time_t now_tt = std::time(nullptr);
        std::tm tm_utc{};
#if defined(_WIN32)
        gmtime_s(&tm_utc, &now_tt);
#else
        gmtime_r(&now_tt, &tm_utc);
#endif
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                      (tm_utc.tm_year + 1900) % 10000, (tm_utc.tm_mon + 1) % 100, tm_utc.tm_mday % 100,
                      tm_utc.tm_hour % 100, tm_utc.tm_min % 100, tm_utc.tm_sec % 100);
        return std::string(buf);
    };
    const std::string timestamp_start_utc = utc_now_iso();

    std::vector<std::string> cal_paths;
    std::string model_path, out_path, cal_path, calib_file, probe_file, work_dir, yaqa_path, polish_calib_file, polish_only_in;
    std::vector<std::string> reuse_gguf_paths;
    std::string quality_str   = "standard";
    std::string embd_fmt      = "q8_0";
    double      target_bpw    = 4.0;
    uint64_t    vram_mib      = 0;
    uint64_t    target_bytes  = 0;     // --target-bytes: hard cap on the total GGUF payload (trunk + passthrough tensors)
    std::string preset_name;             // --preset small35|balanced46|dense55|hq65|agentic
    bool        has_bpw              = false;
    bool        host_embd            = false;
    bool        has_embd_fmt         = false;
    bool        has_always_on_ai8h   = false;
    bool        has_quant_unobserved = false;
    bool        has_unpair_swiglu_hi = false;
    bool        has_protect_agentic  = false;
    bool        has_struct_w         = false;
    bool        has_entropy_w        = false;
    bool        always_on_ai8h   = false; // --always-on-ai8h
    bool        experts_ai8h     = false; // --experts-ai8h
    bool        allow_ait3       = true;  // --no-ait3 sets false
    bool        allow_ait4v      = true;  // --no-ait4v sets false
    amp::AmpLatentFormat latent_fmt = amp::AMP_LATENT_FMT_AUTO; // --latent-fmt auto|ai65nl|ai8h|bf16|off
    std::string latent_fmt_str   = "auto";
    bool        allow_exp_formats = false; // --allow-exp-formats
    bool        expert_cache_target = false; // --expert-cache-target (also auto-on for <=16 GB VRAM or M5)
    bool        allow_aif35_experts = false; // --allow-aif35-experts
    bool        allow_yaqa_a_drop   = false; // --allow-yaqa-a-drop (fail closed on YAQA A-factor row-plan drop by default)
    bool        auto_promote_outliers = true; // --no-auto-promote disables <4-bit extreme outlier auto-promotion to ait4v_u2_512/ait4_u
    bool        allow_yaqa_noop     = false; // --allow-yaqa-noop (fail closed if >5% of YAQA-eligible slices are silent no-ops)
    bool        allow_flat_sens   = false; // --allow-flat-sens (missing probes fail closed by default)
    bool        quant_unobserved = true; // Default ON: never waste GiBs leaving unobserved MTP weights in BF16 (disable via --no-quant-unobserved)
    bool        allow_unpolished = false;    // --allow-unpolished
    bool        allow_reuse_polished = false; // --allow-reuse-polished
    bool        allow_unverified_donor = false; // --allow-unverified-donor (Review-D B3)
    bool        splice_only      = false;     // --splice-only
    bool        allow_unverified = false;    // --allow-unverified
    bool        m5_allow_shifted = (std::getenv("AMP_M5_ALLOW_SHIFTED_NVFP4") != nullptr &&
                                    std::strcmp(std::getenv("AMP_M5_ALLOW_SHIFTED_NVFP4"), "0") != 0);
    bool        mtp_experts_native = false; // --mtp-experts-native
    bool        unpair_swiglu_hi = false; // --unpair-swiglu-hi
    bool        protect_agentic  = false; // --agentic-protect
    bool        keep_routers_f32 = false; // --keep-routers-f32
    bool        keep_structural_full = false; // --keep-structural-full [M5]
    std::string m5_plan_path;                 // --m5-plan [M5]
    bool        allow_unbound_m5_plan = false; // --allow-unbound-m5-plan: accept an M5PLAN 1 file or one made from another model / calibration (loud)
    bool        m5_budget_only = false;       // --m5-budget-only [M5]: pin the protected non-expert formats, report the expert bytes left, exit
    std::string m5_budget_hot = "mx4", m5_budget_cold = "aif25", m5_budget_out; // --m5-budget-hot/-cold/-out
    std::string m5_shift_str   = "pow2";      // --m5-nvfp4-shift
    std::string m5_inexact_str = "refuse";    // --m5-nvfp4-inexact
    std::string m5_report_path;               // --m5-report
    fs::path    m5_report_tmp;                // unique temp the report is written to, then atomically moved onto m5_report_path
    std::ofstream m5_report;
    bool        keep_indexers_bf16 = false; // --keep-indexers-bf16
    bool        keep_hc_shexp_q8 = false; // --keep-hc-shexp-q8
    bool        pin_bottlenecks  = false; // --pin-bottlenecks / --no-pin-bottlenecks
    amp::AmpPinToggle pin_shexp_bf16 = amp::AMP_PIN_AUTO;
    amp::AmpPinToggle pin_hc_bf16    = amp::AMP_PIN_AUTO;
    amp::AmpPinToggle pin_head_ai8h  = amp::AMP_PIN_AUTO;
    amp::AmpPinToggle pin_attn_tier  = amp::AMP_PIN_AUTO;
    std::unordered_map<std::string, ggml_type> cli_tensor_types; // --tensor-type <name>=<type>
    bool        protect_early_moe = false; // --protect-early-moe
    bool        tmask            = false; // --tmask (EXTREV-MTOKLOSS): probe / YAQA / polish losses on model-written tokens only
    double      cal_struct_w     = 1.0;   // --structural-weight / --agentic-weight
    double      cal_entropy_w    = 1.0;   // --entropy-weight / --agentic-weight
    double      cal_entropy_nats = 1.5;   // --entropy-nats
    std::string ple_path;                 // --ple <path>
    int         shard_worker_m = 0;     // --shard-worker M R: encode only the tensors LPT assigns to worker R, write resumable shards, then exit (parallel encode; run a normal pass after to assemble)
    int         shard_worker_r = 0;
    uint32_t    target_ctx    = 262144u;
    bool        headed        = true;
    bool        preserve_fp4  = false;
    bool        mckp_passthrough_fp4 = false;
    std::string dump_plan_path;
    std::string plan_file_path;
    bool        force_plan        = false;
    bool        allow_partial_cal = false;
    bool        allow_incomplete_routed_cal = false;
    bool        allow_degraded_cal = false;
    bool        cal_all_outputs = false;
    bool        auto_errsink    = [] { const char * v = std::getenv("AMP_AUTO_ERRSINK"); return !(v && (v[0] == '0' || v[0] == 'n' || v[0] == 'N')); }(); // --auto-errsink / --no-auto-errsink
    int64_t     auto_errsink_min_obs = 1000000; // --auto-errsink-min-obs <N>
    float       sink_cap        = [] {
        const char * v = std::getenv("AMP_SINK_CAP");
        if (!v || !v[0]) return 0.0f;
        char * endp = nullptr;
        const float f = std::strtof(v, &endp);
        return (endp && *endp == '\0' && std::isfinite(f) && f >= 0.0f) ? f : 0.0f;
    }(); // --sink-cap <f>
    double      zero_hit_prior_floor = [] { const char * v = std::getenv("AMP_ZERO_HIT_PRIOR_FLOOR"); return (v && v[0]) ? std::max(0.0, std::atof(v)) : 0.05; }(); // --zero-hit-prior-floor <f>
    int64_t     cal_tokens    = 1048576;
    bool        has_cal_tokens = false;
    bool        has_cal_tier   = false;
    std::string cal_tier      = "standard";
    std::string cal_preset;
    std::string cal_pack_dir;
    int32_t     cal_ub        = 4096;
    bool        legacy_mix    = false;
    double      deep_frac     = 0.10;
    int32_t     deep_ctx      = 100000;
    amp::AmpDepthSchedule depth_sched;   // EXTREV-LONGCAL (default off)
    int32_t     depth_win       = 512;
    bool        depth_probe     = true;
    bool        depth_yaqa      = true;
    bool        depth_polish    = true;
    bool        self_gen      = false;
    int64_t     self_gen_toks = 8192;
    bool        cal_probe     = true;
    amp::AmpProbeMetric probe_metric = amp::AMP_PROBE_KLD;
    int32_t     sampler_top_k = 20;
    double      sampler_temp  = 1.0;
    double      sampler_top_p = 0.95;
    double      sampler_min_p = 0.0;
    bool        compact_cal      = false;
    bool        moe_pool_aligned = true;
    double      max_acc_ram      = 0.0;
    double      vram_budget   = 0.0;
    bool        no_cal        = false;
    bool        allow_unwt    = false;
    std::vector<std::string> hess_down_full_paths;   // [HESSDOWN] subset full-Hessian overlays for ffn_down_exps (empty = off)
    bool        have_hd_shrink = false;
    double      hess_down_shrink = 1.0;              // [HESSDOWN] off-diagonal shrink alpha: w = n / (n + alpha K)
    bool        allow_partial_hessdown = false;      // [HESSDOWN] allow requested overlay targets to miss (default: fail closed)
    bool        hess_down_allow_hot = false;         // [HESSDOWN] also apply full-H overlay to hot-tier v3-encoded experts in B2 bucketed layers
    bool        diag_h_only         = false;         // Drop off-diagonal H_full and keep diagonal h_diag only (controlled A/B)
    std::string alloc_sens_path;                     // --sens-file: Stage-1 per-weight sensitivity map applied to BOTH MCKP allocator & floor meter
    bool        allow_unranked_experts = false; // [B2/M5] explicit override: encode a bucket split without per-expert scores
    std::string expert_id_map_path;                 // --expert-id-map: original expert ids of a subset / permuted expert tensor
    std::string moe_pick_path;                      // --moe-pick <json>: explicit hot (or cold) expert sets per layer
    amp::AmpMoePick moe_pick;
    bool        allow_low_conf_rank = false;    // explicit override: hot/cold ranking evidence is thin (ties across the cutoff, event total off)
    bool        enable_yaqa   = false;
    amp::AmpYaqaLevel  yaqa_level  = amp::AMP_YAQA_TOKEN;
    amp::AmpYaqaTarget yaqa_target = amp::AMP_YAQA_TARGET_FULL;
    bool        yaqa_keep_cal_b = true;
    int64_t     yaqa_max_m    = 0;      // --yaqa-max-m: largest output dim M that gets a dense M x M output Fisher (0 = library default 4096)
    bool        yaqa_gdn_grad   = true;
    bool        strict_tape     = true;
    bool        yaqa_moe_diag   = true;
    bool        moe_rare_damp   = true;
    int32_t     yaqa_iters    = 2;
    int64_t     yaqa_tokens   = 262144;
    bool        has_yaqa_tokens = false;
    int32_t     yaqa_draws    = 2;
    bool        flip_aware_cal       = false;
    bool        flip_aware_force_off = false;
    bool        flip_sigma_cli_set   = false;
    bool        flip_nu_cli_set      = false;
    bool        has_flip_cal_param   = false;
    amp::AmpMarginGate flip_margin_gate;
    double      flip_lambda_90       = 0.0;
    std::string flip_qflip_probes_path;
    bool        allow_unverified_flip_lambda = false;
    if (const char * ev = std::getenv("AMP_CAL_FLIP_LAMBDA")) {
        char * endp = nullptr;
        const double v = std::strtod(ev, &endp);
        if (endp != ev && std::isfinite(v) && v >= 0.0) flip_lambda_90 = v;
    }
    if (const char * ev = std::getenv("AMP_CAL_FLIP_SIGMA")) {
        char * endp = nullptr;
        const double v = std::strtod(ev, &endp);
        if (endp != ev && std::isfinite(v) && v > 1e-6) flip_margin_gate.sigma0 = v;
    }
    if (const char * ev = std::getenv("AMP_CAL_FLIP_NU")) {
        char * endp = nullptr;
        const double v = std::strtod(ev, &endp);
        if (endp != ev && std::isfinite(v) && v > 0.5) flip_margin_gate.nu = v;
    }
    double      yaqa_damp_out = 0.05;
    int32_t     yaqa_row_blk  = 16;
    bool        yaqa_row_blk_set = false;
    bool        enable_kl_pol = false;
    bool        no_kl_pol_flag = false;
    amp::AmpPolishLoss polish_loss = amp::AMP_POLISH_KL;
    int32_t     kl_steps      = 96;
    int64_t     kl_tokens     = 196608;
    int64_t     kl_val_tokens = 32768;
    double      kl_val_reject_se = 1.0;
    bool        has_kl_val_reject_se = false;
    int32_t     kl_sps        = 4;
    int32_t     kl_seq_len    = 512;
    bool        has_kl_seq_len = false;
    double      kl_deep_frac  = 0.35;
    bool        has_kl_deep_frac = false;
    int32_t     kl_deep_ctx   = 4608;
    bool        has_kl_deep_ctx = false;
    int32_t     kl_loss_start = 0;
    bool        has_kl_loss_start = false;
    std::string kl_recipe;
    bool        has_kl_steps  = false;
    bool        has_kl_tokens = false;
    int32_t     kl_warmup     = 4;
    int32_t     kl_min_layer  = 0;
    double      kl_lr         = 0.0015;
    double      kl_lr_moe     = 0.0;
    std::string kl_ckpt_path;
    bool        kl_ckpt_resume = true;
    bool        kl_safe_copy   = false;
    double      kl_l2         = 5e-4;
    double      kl_max_delta  = 0.25;
    double      kl_hybrid_w   = 1.0;
    double      kl_rev_kl_w   = 0.5;
    std::string kl_calib_chat;
    double      kl_chat_mix   = 0.20;
    int32_t     kl_topk       = 100;
    double      kl_mass       = 0.99;
    double      kl_margin_w   = 0.0;
    amp::AmpPolishNormMode kl_norm_mode = amp::AMP_POLISH_NORM_MULT;
    bool        kl_biases     = false;
    std::string kl_bias_pattern;
    bool        kl_norms_only = false;
    bool        kl_skip_ssm   = false;
    bool        kl_ffn_only   = false;
    int32_t     kl_val_every  = 8;
    bool        kl_freeze_out = false;
    bool        kl_freeze_out_w = false;
    bool        kl_guard_kl   = false;
    double      kl_guard_kl_tol = 0.0;
    std::string kl_guard_text;
    bool        kl_guard_builtin = false; // a preset without --guard-text uses the built-in general-domain text
    double      kl_guard_max_regress_pct = 0.0;
    int64_t     kl_guard_tokens = 2048;
    double      kl_vram_cap_gib = 20.0;
    double      yaqa_spike_cap  = 25.0;
    bool        yaqa_spike_cap_set = false; // explicit --yaqa-spike-cap also sets the per-token winsorizer cap
    std::string yaqa_sens_out;
    bool        use_global_alloc = true;  // --no-global-alloc / --legacy-alloc keep the MCKP plan
    std::string global_sens_file;
    double      depth_rebalance_beta = 1.2;
    double      domain_outlier_cap   = 2.5;
    int32_t     max_expert_codes     = -1; // -1: 2 when the routed experts are ranked and the runtime takes hot/cold layers, else 1
    bool        enable_fold   = true;
    bool        use_psp       = true;
    double      damp_floor    = 0.025;
    bool        has_damp_floor = false;
    std::string manifest_out_path;
    const bool  log_tensor_timers = (std::getenv("AMP_QUANT_TIMERS") != nullptr &&
                                     std::strcmp(std::getenv("AMP_QUANT_TIMERS"), "0") != 0);
    int         ai4_refine_passes = -1; // -1 = from --quality
    int         ai4_mm_iters      = -1; // -1 = from --quality
    int         ai4_cta_cap       = 0;
    int         vernier_br        = 0;
    bool        allow_coarse_vernier_br = false;
    bool        print_encoder_id  = false;
    double      moe_bucket_split = 0.0; // [B2] >0 in (0,1): static 2-bucket hot/cold split fraction
    bool        moe_bucket_auto  = false; // [B2] Joint per-layer 2-bucket search inside MCKP optimizer
    bool        probe_raw_mean   = false; // [Probe] Use untrimmed raw weighted mean in auto-cal Pass-2 probe
    std::string moe_bucket_hot_str;
    std::string moe_bucket_cold_str;
    bool        do_resume     = true;
    bool        keep_work     = false;
    bool        clean_cal     = false;
    bool        verify        = true;
    int32_t     smoke_toks    = 64;
    int32_t     smoke_gen     = 0;
    bool        dry_run       = false;
    bool        draft_encode  = false;
    int         floor_meter_mode = 0;   // 0 auto (trellis plans + dry runs), 1 always, -1 never
    bool        floor_meter_tensors = false;
    std::string floor_sens_path;
    double      floor_measured_kld = 0.0;
    bool        scalar_sketch = false;
    bool        enable_hilo   = true;   // --no-hilo
    int32_t     hilo_grid_steps = 8;
    bool        hilo_per_expert_perm = false;
    bool        hilo_non_adjacent = false;
    std::vector<std::pair<std::string, std::string>> hilo_spec_args;
    std::string row_sens_file;
    bool        allow_cross_prec_cal = false;
    bool        no_yaqa_flag  = false;
    int32_t     yaqa_ckpt_every_min = 0;
    std::string yaqa_only_out;
    std::string check_release_path;
    int32_t     ngl           = -1;
    int32_t     n_threads     = 0;
    bool        cpu_only      = false;
    bool        verbose       = false;
    bool        use_tui       = (argc == 1 && amp::amp_tui_is_interactive_tty());
    std::string gpus_spec;               // --gpus <list|auto|all>
    bool        auto_multi_gpu = false;

    if (argc == 2 && std::strcmp(argv[1], amp::CUDA_DEVICE_COUNT_FLAG) == 0) return amp::cuda_device_count_exit_code();

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        bool a_rest = false;
        if (a == "--auto-multi-gpu") { auto_multi_gpu = true; continue; }
        if (a == "--gpus" || a.rfind("--gpus=", 0) == 0) {
            const bool inline_val = a.size() > 6;
            gpus_spec = inline_val ? a.substr(7) : (i + 1 < argc ? argv[++i] : "");
            bool gpus_auto = false;
            std::vector<std::string> gpus_list;
            std::string gerr;
            if (!amp::parse_gpu_spec(gpus_spec, gpus_auto, gpus_list, gerr)) {
                fprintf(stderr, "ERROR: %s\n", gerr.c_str());
                return 2;
            }
            continue;
        }
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--tui")                                      use_tui       = true;
        else if (a == "--preset" && i + 1 < argc)                   preset_name   = argv[++i];
        else if ((a == "-m" || a == "--model") && i + 1 < argc)     model_path    = argv[++i];
        else if ((a == "-o" || a == "--out") && i + 1 < argc)       out_path      = argv[++i];
        else if (a == "--bpw" && i + 1 < argc)                      { target_bpw = std::atof(argv[++i]); has_bpw = true; }
        else if (a == "--target-bytes" && i + 1 < argc) {
            char * endp = nullptr; const char * tb = argv[++i];
            while (*tb && std::isspace((unsigned char) *tb)) ++tb;
            errno = 0;
            target_bytes = (uint64_t) std::strtoull(tb, &endp, 10);
            if (!tb[0] || tb[0] == '-' || !endp || *endp != '\0' || target_bytes == 0 || errno == ERANGE) {
                fprintf(stderr, "ERROR: --target-bytes needs a positive integer byte count, got '%s'\n", argv[i]);
                return 2;
            }
        }
        else if (a == "--always-on-ai8h")                           { always_on_ai8h   = true;  has_always_on_ai8h   = true; }
        else if (a == "--no-always-on-ai8h")                        { always_on_ai8h   = false; has_always_on_ai8h   = true; }
        else if (a == "--experts-ai8h")                             experts_ai8h     = true;
        else if (a == "--no-ait3")                                  allow_ait3       = false;
        else if (a == "--allow-ait4v")                              allow_ait4v      = true;
        else if (a == "--no-ait4v")                                 allow_ait4v      = false;
        else if (a == "--latent-fmt" && i + 1 < argc) {
            latent_fmt_str = argv[++i];
            if      (latent_fmt_str == "auto")   latent_fmt = amp::AMP_LATENT_FMT_AUTO;
            else if (latent_fmt_str == "ai65nl") latent_fmt = amp::AMP_LATENT_FMT_AI65NL;
            else if (latent_fmt_str == "ai8h")   latent_fmt = amp::AMP_LATENT_FMT_AI8H;
            else if (latent_fmt_str == "bf16")   latent_fmt = amp::AMP_LATENT_FMT_BF16;
            else if (latent_fmt_str == "off")    latent_fmt = amp::AMP_LATENT_FMT_OFF;
            else {
                fprintf(stderr, "ERROR: --latent-fmt must be auto|ai65nl|ai8h|bf16|off (got '%s')\n", latent_fmt_str.c_str());
                return 2;
            }
        }
        else if (a == "--allow-exp-formats")                        allow_exp_formats = true;
        else if (a == "--expert-cache-target")                      expert_cache_target = true;
        else if (a == "--allow-aif35-experts")                      allow_aif35_experts = true;
        else if (a == "--allow-yaqa-a-drop")                        allow_yaqa_a_drop   = true;
        else if (a == "--no-auto-promote")                          auto_promote_outliers = false;
        else if (a == "--allow-yaqa-noop")                          allow_yaqa_noop     = true;
        else if (a == "--allow-coarse-vernier-br")                  allow_coarse_vernier_br = true;
        else if (a == "--print-encoder-id")                         print_encoder_id    = true;
        else if (a == "--allow-flat-sens")                          allow_flat_sens   = true;
        else if (a == "--quant-unobserved")                         { quant_unobserved = true;  has_quant_unobserved = true; }
        else if (a == "--no-quant-unobserved")                      { quant_unobserved = false; has_quant_unobserved = true; }
        else if (a == "--allow-unpolished")                         allow_unpolished = true;
        else if (a == "--allow-reuse-polished")                     allow_reuse_polished = true;
        else if (a == "--allow-unverified-donor")                   allow_unverified_donor = true;
        else if (a == "--splice-only")                              { splice_only = true; cpu_only = true; }
        else if (a == "--allow-unverified")                         allow_unverified = true;
        else if (a == "--mtp-experts-native")                       mtp_experts_native = true;
        else if (a == "--embd-q6k")                                 { embd_fmt         = "q6_k"; has_embd_fmt        = true; }
        else if (a == "--unpair-swiglu-hi")                         { unpair_swiglu_hi = true;  has_unpair_swiglu_hi = true; }
        else if (a == "--no-unpair-swiglu-hi")                      { unpair_swiglu_hi = false; has_unpair_swiglu_hi = true; }
        else if (a == "--agentic-protect")                          { protect_agentic  = true;  has_protect_agentic  = true; }
        else if (a == "--no-agentic-protect")                       { protect_agentic  = false; has_protect_agentic  = true; }
        else if (a == "--keep-routers-f32")                         keep_routers_f32 = true;
        else if (a == "--keep-structural-full")                     keep_structural_full = true;
        else if (a == "--m5-plan" && i + 1 < argc)                  m5_plan_path = argv[++i];
        else if (a == "--m5-budget-only")                           m5_budget_only = true;
        else if (a == "--allow-unbound-m5-plan")                    allow_unbound_m5_plan = true;
        else if (a == "--m5-budget-hot" && i + 1 < argc)            m5_budget_hot = argv[++i];
        else if (a == "--m5-budget-cold" && i + 1 < argc)           m5_budget_cold = argv[++i];
        else if (a == "--m5-budget-out" && i + 1 < argc)            m5_budget_out = argv[++i];
        else if (a == "--m5-nvfp4-shift" && i + 1 < argc)           m5_shift_str = argv[++i];
        else if (a == "--m5-nvfp4-inexact" && i + 1 < argc)         m5_inexact_str = argv[++i];
        else if (a == "--m5-report" && i + 1 < argc)                m5_report_path = argv[++i];
        else if (a == "--keep-indexers-bf16")                       keep_indexers_bf16 = true;
        else if (a == "--keep-hc-shexp-q8")                         keep_hc_shexp_q8 = true;
        else if (a == "--pin-bottlenecks")                          pin_bottlenecks  = true;
        else if (a == "--no-pin-bottlenecks")                       pin_bottlenecks  = false;
        else if (a == "--pin-shexp-bf16")                           pin_shexp_bf16   = amp::AMP_PIN_ON;
        else if (a == "--no-pin-shexp-bf16")                        pin_shexp_bf16   = amp::AMP_PIN_OFF;
        else if (a == "--pin-hc-bf16")                              pin_hc_bf16      = amp::AMP_PIN_ON;
        else if (a == "--no-pin-hc-bf16")                           pin_hc_bf16      = amp::AMP_PIN_OFF;
        else if (a == "--pin-head-ai8h")                            pin_head_ai8h    = amp::AMP_PIN_ON;
        else if (a == "--no-pin-head-ai8h")                         pin_head_ai8h    = amp::AMP_PIN_OFF;
        else if (a == "--pin-attn-tier")                            pin_attn_tier    = amp::AMP_PIN_ON;
        else if (a == "--no-pin-attn-tier")                         pin_attn_tier    = amp::AMP_PIN_OFF;
        else if (a == "--tensor-type" && i + 1 < argc) {
            const std::string spec = argv[++i];
            const size_t eq = spec.find('=');
            if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
                fprintf(stderr, "ERROR: --tensor-type expects <tensor_name>=<ggml_type> (got '%s')\n", spec.c_str());
                return 2;
            }
            const std::string tname = spec.substr(0, eq);
            const std::string tstr  = spec.substr(eq + 1);
            ggml_type dt = GGML_TYPE_COUNT;
            for (int ti = 0; ti < (int) GGML_TYPE_COUNT; ++ti) {
                const char * tn = ggml_type_name((ggml_type) ti);
                if (!tn) continue;
                const char * a1 = tstr.c_str();
                const char * b1 = tn;
                while (*a1 && *b1 && std::tolower((unsigned char) *a1) == std::tolower((unsigned char) *b1)) { ++a1; ++b1; }
                if (*a1 == '\0' && *b1 == '\0') { dt = (ggml_type) ti; break; }
            }
            if (dt == GGML_TYPE_COUNT) {
                fprintf(stderr, "ERROR: unknown ggml type '%s' in --tensor-type '%s'\n", tstr.c_str(), spec.c_str());
                return 2;
            }
            auto it = cli_tensor_types.find(tname);
            if (it != cli_tensor_types.end() && it->second != dt) {
                fprintf(stderr, "ERROR: conflicting duplicate --tensor-type for '%s' (%s vs %s)\n",
                        tname.c_str(), ggml_type_name(it->second), ggml_type_name(dt));
                return 2;
            }
            cli_tensor_types[tname] = dt;
        }
        else if (a == "--protect-early-moe")                        protect_early_moe = true;
        else if (a == "--no-protect-early-moe")                     protect_early_moe = false;
        else if (a == "--ple" && i + 1 < argc)                      ple_path         = argv[++i];
        else if (a == "--shard-worker") {
            if (i + 2 >= argc) {
                fprintf(stderr, "ERROR: --shard-worker requires two integer arguments M R\n");
                return 2;
            }
            char * em = nullptr; char * er = nullptr;
            errno = 0;
            const long vm = std::strtol(argv[++i], &em, 10);
            const long vr = std::strtol(argv[++i], &er, 10);
            if (errno == ERANGE || !em || *em != '\0' || !er || *er != '\0' || vm < 2 || vr < 0 || vr >= vm || vm > 1000000L) {
                fprintf(stderr, "ERROR: --shard-worker needs integer M>=2 and 0<=R<M\n");
                return 2;
            }
            shard_worker_m = (int) vm;
            shard_worker_r = (int) vr;
        }
        else if (a == "--target-vram" && i + 1 < argc)              vram_mib      = parse_vram_mib(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) {
            bool ctx_ok = false;
            target_ctx = parse_ctx_tokens(argv[++i], ctx_ok);
            if (!ctx_ok) {
                fprintf(stderr, "ERROR: invalid --ctx value '%s'\n", argv[i]);
                return 2;
            }
        }
        else if (a == "--headed")                                   headed        = true;
        else if (a == "--headless")                                 headed        = false;
        else if (a == "--preserve-nvfp4")                           preserve_fp4  = true;
        else if (a == "--mckp-allow-passthrough-fp4")               mckp_passthrough_fp4 = true;
        else if (a == "--dump-plan" && i + 1 < argc)                dump_plan_path = argv[++i];
        else if (a == "--plan-file" && i + 1 < argc)                plan_file_path = argv[++i];
        else if (a == "--force-plan")                               force_plan = true;
        else if (a == "--allow-partial-cal")                        allow_partial_cal = true;
        else if (a == "--allow-incomplete-routed-cal")              allow_incomplete_routed_cal = true;
        else if (a == "--allow-degraded-cal")                       allow_degraded_cal = true;
        else if (a == "--cal-all-outputs")                          cal_all_outputs = true;
        else if (a == "--auto-errsink")                             auto_errsink = true;
        else if (a == "--no-auto-errsink")                          auto_errsink = false;
        else if (a == "--auto-errsink-min-obs" && i + 1 < argc)     auto_errsink_min_obs = std::max<int64_t>(256, std::atoll(argv[++i]));
        else if (a == "--sink-cap" && i + 1 < argc) {
            const char * sc_s = argv[++i];
            char * endp = nullptr;
            errno = 0;
            const double sc_v = std::strtod(sc_s, &endp);
            if (!sc_s[0] || !endp || *endp != '\0' || errno == ERANGE || !std::isfinite(sc_v) || sc_v < 0.0) {
                fprintf(stderr, "ERROR: --sink-cap must be a finite number >= 0, got '%s'\n", sc_s);
                return 2;
            }
            sink_cap = (float) sc_v;
        }
        else if (a == "--zero-hit-prior-floor" && i + 1 < argc)     zero_hit_prior_floor = std::max(0.0, std::atof(argv[++i]));
        else if (a == "--cal" && i + 1 < argc) {
            const std::string v = argv[++i];
            size_t start = 0;
            while (true) {
                const size_t comma = v.find(',', start);
                const std::string tok = v.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                if (tok.empty()) {
                    fprintf(stderr, "ERROR: empty path in --cal '%s'\n", v.c_str());
                    return 1;
                }
                if (std::find(cal_paths.begin(), cal_paths.end(), tok) == cal_paths.end()) cal_paths.push_back(tok);
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
            cal_path = cal_paths.front();
        }
        else if ((a == "-f" || a == "--calib-file") && i + 1 < argc) calib_file   = argv[++i];
        else if (a == "--cal-preset" && i + 1 < argc)               cal_preset    = argv[++i];
        else if (a == "--cal-pack-dir" && i + 1 < argc)             cal_pack_dir  = argv[++i];
        else if (a == "--list-cal-presets") {
            amp::amp_print_cal_presets(stdout);
            return 0;
        }
        else if (a == "--probe-file" && i + 1 < argc)               probe_file    = argv[++i];
        else if (a == "--cal-tier" && i + 1 < argc) {
            cal_tier = argv[++i];
            has_cal_tier = true;
            if (cal_tier != "standard" && cal_tier != "moe4m" && cal_tier != "flagship") {
                fprintf(stderr, "ERROR: --cal-tier must be 'standard', 'moe4m', or 'flagship' (got '%s')\n", cal_tier.c_str());
                return 2;
            }
        }
        else if (a == "--cal-tokens" && i + 1 < argc)               { cal_tokens = std::atoll(argv[++i]); has_cal_tokens = true; }
        else if (a == "--cal-ub" && i + 1 < argc)                   cal_ub        = std::atoi(argv[++i]);
        else if (a == "--calib-mix" && i + 1 < argc) {
            const std::string m = argv[++i];
            if (m == "legacy") legacy_mix = true;
            else if (m == "v2") legacy_mix = false;
            else { fprintf(stderr, "ERROR: --calib-mix must be 'v2' or 'legacy'\n"); return 2; }
        }
        else if (a == "--deep-frac" && i + 1 < argc)                deep_frac     = std::atof(argv[++i]);
        else if (a == "--deep-ctx" && i + 1 < argc)                 deep_ctx      = std::atoi(argv[++i]);
        else if (a == "--depth-sample" && i + 1 < argc) {
            std::string derr;
            if (!amp::amp_parse_depth_schedule(argv[++i], depth_sched, &derr)) { fprintf(stderr, "ERROR: %s\n", derr.c_str()); return 2; }
        }
        else if (a == "--depth-win" && i + 1 < argc) {
            depth_win = std::atoi(argv[++i]);
            if (depth_win < 16) { fprintf(stderr, "ERROR: --depth-win must be >= 16\n"); return 2; }
        }
        else if (a == "--depth-no-probe")                           depth_probe   = false;
        else if (a == "--depth-no-yaqa")                            depth_yaqa    = false;
        else if (a == "--depth-no-polish")                          depth_polish  = false;
        else if (a == "--self-gen")                                 self_gen      = true;
        else if (a == "--self-gen-tokens" && i + 1 < argc)          self_gen_toks = std::atoll(argv[++i]);
        else if (a == "--cal-probe")                                cal_probe     = true;
        else if (a == "--no-probe")                                 cal_probe     = false;
        else if (a == "--tmask")                                    tmask         = true;
        else if (a == "--agentic-weight")                           { cal_struct_w = 4.0; cal_entropy_w = 3.0; has_struct_w = true; has_entropy_w = true; }
        else if (a == "--no-agentic-weight")                        { cal_struct_w = 1.0; cal_entropy_w = 1.0; has_struct_w = true; has_entropy_w = true; }
        else if (a == "--structural-weight" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            const double v = std::strtod(s, &endp);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || !std::isfinite(v) || v < 1.0 || v > 16.0) {
                fprintf(stderr, "ERROR: --structural-weight must be a finite number in [1.0, 16.0], got '%s'\n", s);
                return 2;
            }
            cal_struct_w = v;
            has_struct_w = true;
        }
        else if (a == "--entropy-weight" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            const double v = std::strtod(s, &endp);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || !std::isfinite(v) || v < 1.0 || v > 16.0) {
                fprintf(stderr, "ERROR: --entropy-weight must be a finite number in [1.0, 16.0], got '%s'\n", s);
                return 2;
            }
            cal_entropy_w = v;
            has_entropy_w = true;
        }
        else if (a == "--entropy-nats" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            const double v = std::strtod(s, &endp);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || !std::isfinite(v) || v < 0.0 || v > 20.0) {
                fprintf(stderr, "ERROR: --entropy-nats must be a finite number in [0.0, 20.0], got '%s'\n", s);
                return 2;
            }
            cal_entropy_nats = v;
        }
        else if (a == "--probe-metric" && i + 1 < argc) {
            const std::string pm = argv[++i];
            if (pm == "kld") probe_metric = amp::AMP_PROBE_KLD;
            else if (pm == "ear50") probe_metric = amp::AMP_PROBE_EAR50;
            else if (pm == "ear100") probe_metric = amp::AMP_PROBE_EAR100;
            else if (pm == "sampler-ear") probe_metric = amp::AMP_PROBE_SAMPLER_EAR;
            else if (pm == "kl-p999") probe_metric = amp::AMP_PROBE_KL_P999;
            else { fprintf(stderr, "ERROR: --probe-metric must be kld|ear50|ear100|sampler-ear|kl-p999\n"); return 2; }
        }
        else if (a == "--sampler-top-k" && i + 1 < argc)            sampler_top_k = std::atoi(argv[++i]);
        else if (a == "--sampler-temp" && i + 1 < argc)             sampler_temp  = std::atof(argv[++i]);
        else if (a == "--sampler-top-p" && i + 1 < argc)            sampler_top_p = std::atof(argv[++i]);
        else if (a == "--sampler-min-p" && i + 1 < argc)            sampler_min_p = std::atof(argv[++i]);
        else a_rest = true;
        // Split option chain to stay under MSVC C1061 nesting limit.
        if (!a_rest) continue;
        a_rest = false;
        if (a == "--compact-cal")                              compact_cal   = true;
        else if (a == "--moe-pool-aligned")                    moe_pool_aligned = true;
        else if (a == "--no-moe-pool-aligned")                 moe_pool_aligned = false;
        else if (a == "--max-acc-ram" && i + 1 < argc)              max_acc_ram   = std::atof(argv[++i]);
        else if (a == "--vram-budget" && i + 1 < argc)              vram_budget   = std::atof(argv[++i]);
        else if (a == "--no-cal")                                   no_cal        = true;
        else if (a == "--allow-unweighted")                         allow_unwt    = true;
        else if (a == "--hess-down-full" && i + 1 < argc) {
            if (!amp::hd_parse_paths(argv[++i], hess_down_full_paths)) {
                fprintf(stderr, "ERROR: --hess-down-full requires a nonempty list of file paths\n");
                return 2;
            }
        }
        else if (a == "--hess-down-shrink" && i + 1 < argc) {
            have_hd_shrink = true;
            if (!amp::hd_parse_shrink(argv[++i], hess_down_shrink)) {
                fprintf(stderr, "ERROR: --hess-down-shrink must be a finite value >= 0\n");
                return 2;
            }
        }
        else if (a == "--allow-partial-hessdown")                   allow_partial_hessdown = true;
        else if (a == "--hess-down-allow-hot")                      hess_down_allow_hot = true;
        else if (a == "--diag-h-only")                              { diag_h_only = true; g_diag_h_only = true; }
        else if (a == "--allow-unranked-experts")                   allow_unranked_experts = true;
        else if (a == "--allow-positional-split")                   allow_unranked_experts = true; // same switch: expert-ID order is allowed, loudly
        else if (a == "--moe-pick" && i + 1 < argc)                 moe_pick_path = argv[++i];
        else if (a == "--allow-low-confidence-ranking")             allow_low_conf_rank = true;
        else if (a == "--expert-id-map" && i + 1 < argc)            expert_id_map_path = argv[++i];
        else if (a == "--yaqa")                                     enable_yaqa   = true;
        else if (a == "--no-yaqa")                                  { enable_yaqa = false; no_yaqa_flag = true; yaqa_path.clear(); }
        else if (a == "--draft-encode")                             draft_encode  = true;
        else if (a == "--allow-cross-precision-cal")                allow_cross_prec_cal = true;
        else if (a == "--check-release" && i + 1 < argc)            check_release_path = argv[++i];
        else if (a == "--yaqa-file" && i + 1 < argc)                { yaqa_path = argv[++i]; enable_yaqa = true; }
        else if (a == "--yaqa-only" && i + 1 < argc)                { yaqa_only_out = argv[++i]; enable_yaqa = true; }
        else if ((a == "--yaqa-ckpt-every-min" || a == "--ckpt-every-min") && i + 1 < argc) { yaqa_ckpt_every_min = std::atoi(argv[++i]); }
        else if (a == "--yaqa-level" && i + 1 < argc) {
            const std::string lv = argv[++i];
            if (lv == "token") yaqa_level = amp::AMP_YAQA_TOKEN;
            else if (lv == "seq") yaqa_level = amp::AMP_YAQA_SEQ;
            else { fprintf(stderr, "ERROR: --yaqa-level must be 'token' or 'seq'\n"); return 2; }
        }
        else if (a == "--yaqa-iters" && i + 1 < argc)               yaqa_iters    = std::atoi(argv[++i]);
        else if (a == "--yaqa-tokens" && i + 1 < argc)              { yaqa_tokens = std::atoll(argv[++i]); has_yaqa_tokens = true; }
        else if (a == "--yaqa-draws" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            const long v = std::strtol(s, &endp, 10);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || v < 1 || v > 4) {
                fprintf(stderr, "ERROR: --yaqa-draws must be an integer in [1, 4], got '%s'\n", s);
                return 2;
            }
            yaqa_draws = (int32_t) v;
        }
        else if (a == "--flip-aware-cal" || a == "--flip-aware-cal=1")   { flip_aware_cal = true; flip_aware_force_off = false; }
        else if (a == "--no-flip-aware-cal" || a == "--flip-aware-cal=0"){ flip_aware_cal = false; flip_aware_force_off = true; }
        else if (a == "--flip-cal-sigma" && i + 1 < argc) {
            const double v = std::atof(argv[++i]);
            if (!std::isfinite(v) || !(v > 1e-6)) { fprintf(stderr, "ERROR: --flip-cal-sigma must be > 0\n"); return 2; }
            flip_margin_gate.sigma0 = v;
            flip_sigma_cli_set = true;
            has_flip_cal_param = true;
        }
        else if (a == "--flip-cal-nu" && i + 1 < argc) {
            const double v = std::atof(argv[++i]);
            if (!std::isfinite(v) || !(v > 0.5)) { fprintf(stderr, "ERROR: --flip-cal-nu must be > 0.5\n"); return 2; }
            flip_margin_gate.nu = v;
            flip_nu_cli_set = true;
            has_flip_cal_param = true;
        }
        else if (a == "--flip-cal-p-lo" && i + 1 < argc) {
            const double v = std::atof(argv[++i]);
            if (!std::isfinite(v) || v < 0.0 || v > 1.0) { fprintf(stderr, "ERROR: --flip-cal-p-lo must be in [0, 1]\n"); return 2; }
            flip_margin_gate.p_lo = v;
            has_flip_cal_param = true;
        }
        else if (a == "--flip-cal-p-hi" && i + 1 < argc) {
            const double v = std::atof(argv[++i]);
            if (!std::isfinite(v) || v < 0.0 || v > 1.0) { fprintf(stderr, "ERROR: --flip-cal-p-hi must be in [0, 1]\n"); return 2; }
            flip_margin_gate.p_hi = v;
            has_flip_cal_param = true;
        }
        else if (a == "--flip-cal-topk" && i + 1 < argc) {
            const int v = std::atoi(argv[++i]);
            if (v < 1 || v > amp::AMP_MARGIN_GATE_MAX_K) { fprintf(stderr, "ERROR: --flip-cal-topk must be in [1, %d]\n", amp::AMP_MARGIN_GATE_MAX_K); return 2; }
            flip_margin_gate.top_k = (int32_t) v;
            has_flip_cal_param = true;
        }
        else if (a == "--flip-cal-mcut" && i + 1 < argc) {
            const double v = std::atof(argv[++i]);
            if (!std::isfinite(v) || v < 0.0) { fprintf(stderr, "ERROR: --flip-cal-mcut must be >= 0\n"); return 2; }
            flip_margin_gate.m_cut_mult = v;
            has_flip_cal_param = true;
        }
        else if (a == "--flip-lambda" && i + 1 < argc) {
            const double v = std::atof(argv[++i]);
            if (!std::isfinite(v) || v < 0.0) { fprintf(stderr, "ERROR: --flip-lambda must be finite and >= 0\n"); return 2; }
            flip_lambda_90 = v;
        }
        else if (a == "--flip-qflip-probes" && i + 1 < argc) {
            flip_qflip_probes_path = argv[++i];
        }
        else if (a == "--allow-unverified-flip-lambda") {
            allow_unverified_flip_lambda = true;
        }
        else if (a == "--yaqa-spike-cap" && i + 1 < argc)            { yaqa_spike_cap = std::atof(argv[++i]); yaqa_spike_cap_set = true; }
        else if (a == "--yaqa-sens-out" && i + 1 < argc)             yaqa_sens_out  = argv[++i];
        else if (a == "--yaqa-moe-diag")                            yaqa_moe_diag = true;
        else if (a == "--no-yaqa-moe-diag")                         yaqa_moe_diag = false;
        else if (a == "--yaqa-damp-out" && i + 1 < argc)            yaqa_damp_out = std::atof(argv[++i]);
        else if (a == "--yaqa-row-block" && i + 1 < argc)           { yaqa_row_blk = std::atoi(argv[++i]); yaqa_row_blk_set = true; }
        else if (a == "--yaqa-target" && i + 1 < argc) {
            const std::string yt = argv[++i];
            if (yt == "full") yaqa_target = amp::AMP_YAQA_TARGET_FULL;
            else if (yt == "ear50") yaqa_target = amp::AMP_YAQA_TARGET_EAR50;
            else if (yt == "sampler20") yaqa_target = amp::AMP_YAQA_TARGET_SAMPLER20;
            else { fprintf(stderr, "ERROR: --yaqa-target must be full|ear50|sampler20\n"); return 2; }
        }
        else if (a == "--yaqa-keep-cal-b" || a == "--yaqa-keep-cal-b=1") yaqa_keep_cal_b = true;
        else if (a == "--yaqa-max-m" && i + 1 < argc)               yaqa_max_m    = std::atoll(argv[++i]);
        else if (a == "--yaqa-keep-cal-b=0" || a == "--no-yaqa-keep-cal-b") yaqa_keep_cal_b = false;
        else if (a == "--yaqa-gdn-grad" || a == "--yaqa-gdn-grad=1") yaqa_gdn_grad = true;
        else if (a == "--yaqa-gdn-grad=0" || a == "--no-yaqa-gdn-grad") yaqa_gdn_grad = false;
        else if (a == "--allow-partial-tape" || a == "--no-strict-tape") strict_tape = false;
        else if (a == "--strict-tape")                               strict_tape = true;
        else if (a == "--moe-rare-damp" || a == "--moe-rare-damp=1") moe_rare_damp = true;
        else if (a == "--moe-rare-damp=0" || a == "--no-moe-rare-damp") moe_rare_damp = false;
        else if (a == "--damp-floor" && i + 1 < argc) {
            const char * df_s = argv[++i];
            char * endp = nullptr;
            errno = 0;
            const double df_v = std::strtod(df_s, &endp);
            if (!df_s[0] || !endp || *endp != '\0' || errno == ERANGE || !std::isfinite(df_v) || df_v <= 0.0 || df_v >= 1.0) {
                fprintf(stderr, "ERROR: --damp-floor must be a finite number in (0, 1), got '%s'\n", df_s);
                return 2;
            }
            damp_floor     = df_v;
            has_damp_floor = true;
        }
        else if (a == "--manifest-out" && i + 1 < argc) {
            manifest_out_path = argv[++i];
            if (manifest_out_path.empty()) {
                fprintf(stderr, "ERROR: --manifest-out requires a non-empty file path\n");
                return 2;
            }
        }
        else a_rest = true;
        // Split option chain to stay under MSVC C1061 nesting limit.
        if (!a_rest) continue;
        a_rest = false;
        if (a == "--kl-polish")                                { enable_kl_pol = true; no_kl_pol_flag = false; }
        else if (a == "--no-kl-polish")                             { enable_kl_pol = false; no_kl_pol_flag = true; }
        else if (a == "--polish-loss" && i + 1 < argc) {
            const std::string pl = argv[++i];
            if (pl == "kl") polish_loss = amp::AMP_POLISH_KL;
            else if (pl == "ear100") polish_loss = amp::AMP_POLISH_EAR100;
            else if (pl == "ear50") polish_loss = amp::AMP_POLISH_EAR50;
            else if (pl == "sampler-kl") polish_loss = amp::AMP_POLISH_SAMPLER_KL;
            else if (pl == "soft-ear20") polish_loss = amp::AMP_POLISH_SOFT_EAR20;
            else if (pl == "kl-p999") polish_loss = amp::AMP_POLISH_KL_P999;
            else if (pl == "kl-ear100") polish_loss = amp::AMP_POLISH_KL_EAR100;
            else if (pl == "kl-mass") polish_loss = amp::AMP_POLISH_KL_TOPK_MASS;
            else if (pl == "sym-kl") polish_loss = amp::AMP_POLISH_SYM_KL;
            else { fprintf(stderr, "ERROR: --polish-loss must be kl|sym-kl|kl-mass|ear100|ear50|sampler-kl|soft-ear20|kl-p999|kl-ear100\n"); return 2; }
        }
        else if (a == "--polish-kl-topk" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            const long v = std::strtol(s, &endp, 10);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || v < 1 || v > 1024) {
                fprintf(stderr, "ERROR: --polish-kl-topk must be an integer in [1, 1024] (got '%s')\n", s);
                return 2;
            }
            kl_topk = (int32_t) v;
        }
        else if (a == "--polish-kl-mass" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            const double v = std::strtod(s, &endp);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || !std::isfinite(v) || v <= 0.0 || v > 1.0) {
                fprintf(stderr, "ERROR: --polish-kl-mass must be a finite float in (0, 1] (got '%s')\n", s);
                return 2;
            }
            kl_mass = v;
        }
        else if (a == "--polish-margin-w" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            const double v = std::strtod(s, &endp);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || !std::isfinite(v) || v < 0.0) {
                fprintf(stderr, "ERROR: --polish-margin-w must be a finite float >= 0 (got '%s')\n", s);
                return 2;
            }
            kl_margin_w = v;
        }
        else if (a == "--polish-norm-mode" && i + 1 < argc) {
            const std::string nm = argv[++i];
            if (nm == "add") kl_norm_mode = amp::AMP_POLISH_NORM_ADD;
            else if (nm == "mult") kl_norm_mode = amp::AMP_POLISH_NORM_MULT;
            else { fprintf(stderr, "ERROR: --polish-norm-mode must be add|mult (got '%s')\n", nm.c_str()); return 2; }
        }
        else if (a == "--polish-biases")                            kl_biases = true;
        else if (a == "--polish-bias-pattern" && i + 1 < argc)      { kl_bias_pattern = argv[++i]; kl_biases = true; }
        else if (a == "--polish-calib-file" && i + 1 < argc)        polish_calib_file = argv[++i];
        else if (a == "--polish-only" && i + 1 < argc)              { polish_only_in = argv[++i]; enable_kl_pol = true; }
        else if (a == "--kl-polish-warmup" && i + 1 < argc)         kl_warmup     = std::atoi(argv[++i]);
        else if (a == "--kl-polish-min-layer" && i + 1 < argc)      kl_min_layer  = std::atoi(argv[++i]);
        else if (a == "--kl-polish-steps" && i + 1 < argc)          { kl_steps      = std::atoi(argv[++i]); has_kl_steps = true; }
        else if (a == "--kl-polish-tokens" && i + 1 < argc)         { kl_tokens     = std::atoll(argv[++i]); has_kl_tokens = true; }
        else if (a == "--polish-val-tokens" && i + 1 < argc)        kl_val_tokens = std::atoll(argv[++i]);
        else if (a == "--polish-val-reject-se" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            kl_val_reject_se = std::strtod(s, &endp);
            if (!endp || endp == s || *endp != '\0' || errno == ERANGE || !std::isfinite(kl_val_reject_se) || kl_val_reject_se < 0.0) {
                fprintf(stderr, "ERROR: --polish-val-reject-se must be a finite number >= 0 (got '%s')\n", s);
                return 2;
            }
            has_kl_val_reject_se = true;
        }
        else if (a == "--polish-seqs-per-step" && i + 1 < argc)     kl_sps        = std::atoi(argv[++i]);
        else if (a == "--polish-seq-len" && i + 1 < argc) {
            const char * s = argv[++i];
            if (!s || !s[0] || std::isspace((unsigned char) s[0])) {
                fprintf(stderr, "ERROR: --polish-seq-len expects an integer (got '%s')\n", s ? s : "");
                return 2;
            }
            errno = 0; char * endp = nullptr;
            const long v = std::strtol(s, &endp, 10);
            if (!endp || endp == s || *endp != '\0' || errno == ERANGE || v < 1 || v > INT32_MAX) {
                fprintf(stderr, "ERROR: --polish-seq-len expects a positive integer (got '%s')\n", s);
                return 2;
            }
            kl_seq_len = (int) v;
            has_kl_seq_len = true;
        }
        else if (a == "--polish-deep-frac" && i + 1 < argc)         { kl_deep_frac = std::atof(argv[++i]); has_kl_deep_frac = true; }
        else if (a == "--polish-deep-ctx" && i + 1 < argc)          { kl_deep_ctx   = std::atoi(argv[++i]); has_kl_deep_ctx = true; }
        else if (a == "--polish-loss-start" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            const long v = std::strtol(s, &endp, 10);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || v < 0 || v > INT32_MAX) {
                fprintf(stderr, "ERROR: --polish-loss-start expects a non-negative integer (got '%s')\n", s);
                return 2;
            }
            kl_loss_start = (int32_t) v;
            has_kl_loss_start = true;
        }
        else if (a == "--polish-recipe" && i + 1 < argc) {
            const std::string r = argv[++i];
            if (r != "nov") {
                fprintf(stderr, "ERROR: --polish-recipe must be 'nov' (got '%s')\n", r.c_str());
                return 2;
            }
            kl_recipe = r;
        }
        else if (a == "--kl-polish-lr" && i + 1 < argc)             kl_lr         = std::atof(argv[++i]);
        else if (a == "--polish-lr-moe" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            const double v = std::strtod(s, &endp);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || !std::isfinite(v) || v < 0.0 || v > 1.0) {
                fprintf(stderr, "ERROR: --polish-lr-moe must be a finite float in [0, 1] (got '%s')\n", s);
                return 2;
            }
            kl_lr_moe = v;
        }
        else if (a == "--polish-ckpt" && i + 1 < argc)              kl_ckpt_path   = argv[++i];
        else if (a == "--no-polish-resume")                         kl_ckpt_resume = false;
        else if (a == "--polish-safe-copy")                         kl_safe_copy   = true;
        else if (a == "--kl-polish-warmup" && i + 1 < argc)         kl_warmup     = std::atoi(argv[++i]);
        else if (a == "--polish-l2" && i + 1 < argc)                kl_l2         = std::atof(argv[++i]);
        else if (a == "--polish-max-delta" && i + 1 < argc)         kl_max_delta  = std::atof(argv[++i]);
        else if (a == "--polish-hybrid-ear-w" && i + 1 < argc)      kl_hybrid_w   = std::atof(argv[++i]);
        else if (a == "--polish-rev-kl-w" && i + 1 < argc) {
            const char * s = argv[++i];
            char * end = nullptr;
            kl_rev_kl_w = std::strtod(s, &end);
            if (end == s || *end != '\0' || !(kl_rev_kl_w >= 0.0 && kl_rev_kl_w <= 1.0)) {
                fprintf(stderr, "ERROR: --polish-rev-kl-w must be a float in [0, 1] (got '%s')\n", s);
                return 2;
            }
        }
        else a_rest = true;
        // Split option chain to stay under MSVC C1061 nesting limit.
        if (!a_rest) continue;
        if (a == "--polish-calib-chat" && i + 1 < argc)          kl_calib_chat = argv[++i];
        else if (a == "--polish-chat-mix-frac" && i + 1 < argc) {
            const char * s = argv[++i];
            char * end = nullptr;
            kl_chat_mix = std::strtod(s, &end);
            if (end == s || *end != '\0' || !(kl_chat_mix >= 0.0 && kl_chat_mix <= 0.50)) {
                fprintf(stderr, "ERROR: --polish-chat-mix-frac must be a float in [0, 0.50] (got '%s')\n", s);
                return 2;
            }
        }
        else if (a == "--polish-norms-only")                        kl_norms_only = true;
        else if (a == "--polish-skip-ssm")                          kl_skip_ssm   = true;
        else if (a == "--polish-ffn-only")                          kl_ffn_only   = true;
        else if (a == "--polish-val-every" && i + 1 < argc)         kl_val_every  = std::atoi(argv[++i]);
        else if (a == "--polish-freeze-output")                     kl_freeze_out_w = true;
        else if (a == "--polish-freeze-output-norm")                kl_freeze_out = true;
        else if (a == "--polish-guard-kl")                          kl_guard_kl   = true;
        else if (a == "--guard-val-kl-tol" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            const double v = std::strtod(s, &endp);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || !std::isfinite(v) || v < 0.0 || v > 10.0) {
                fprintf(stderr, "ERROR: --guard-val-kl-tol must be a finite float in [0, 10] (got '%s')\n", s);
                return 2;
            }
            kl_guard_kl     = true;
            kl_guard_kl_tol = v;
        }
        else if (a == "--guard-text" && i + 1 < argc)                kl_guard_text = argv[++i];
        else if (a == "--guard-max-regress-pct" && i + 1 < argc)     kl_guard_max_regress_pct = std::atof(argv[++i]);
        else if (a == "--guard-tokens" && i + 1 < argc)              kl_guard_tokens = std::atoll(argv[++i]);
        else if (a == "--polish-vram-cap-gib" && i + 1 < argc)       kl_vram_cap_gib = std::atof(argv[++i]);
        else if (a == "--quality" && i + 1 < argc)                  quality_str   = argv[++i];
        else if (a == "--psp")                                      use_psp       = true;
        else if (a == "--no-psp" || a == "--ai4-no-psp")            use_psp       = false;
        else if (a == "--ai4-refine-passes" && i + 1 < argc)        ai4_refine_passes = std::atoi(argv[++i]);
        else if (a == "--ai4-mm-iters" && i + 1 < argc)             ai4_mm_iters      = std::atoi(argv[++i]);
        else if (a == "--ai4-cta-cap" && i + 1 < argc)              ai4_cta_cap       = std::atoi(argv[++i]);
        else if (a == "--vernier-br" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            const long v = std::strtol(s, &endp, 10);
            if (!endp || endp == s || *endp != '\0' || errno == ERANGE || v < 0 || v > 256) {
                fprintf(stderr, "ERROR: --vernier-br must be an integer in [0..256] (got '%s')\n", s);
                return 2;
            }
            vernier_br = (int) v;
        }
        else if (a == "--no-fold")                                  enable_fold   = false;
        else if (a == "--host-embd")                                host_embd = true;
        else if (a == "--embd-fmt" && i + 1 < argc)                 { embd_fmt      = argv[++i]; has_embd_fmt = true; }
        else if (a == "--work-dir" && i + 1 < argc)                 work_dir      = argv[++i];
        else if (a == "--reuse-gguf" && i + 1 < argc)               reuse_gguf_paths.push_back(argv[++i]);
        else if (a == "--no-resume")                                do_resume     = false;
        else if (a == "--keep-work")                                keep_work     = true;
        else if (a == "--clean-cal")                                clean_cal     = true;
        else if (a == "--verify")                                   verify        = true;
        else if (a == "--no-verify")                                verify        = false;
        else if (a == "--smoke-tokens" && i + 1 < argc)             smoke_toks    = std::atoi(argv[++i]);
        else if (a == "--smoke-gen" && i + 1 < argc) {
            const char * s = argv[++i]; char * endp = nullptr; errno = 0;
            const long v = std::strtol(s, &endp, 10);
            if (!s[0] || !endp || *endp != '\0' || errno == ERANGE || v < 0 || v > 4096) {
                fprintf(stderr, "ERROR: --smoke-gen must be an integer in [0, 4096], got '%s'\n", s);
                return 2;
            }
            smoke_gen = (int32_t) v;
        }
        else if (a == "--dry-run")                                  dry_run       = true;
        else if (a == "--floor-meter")                              floor_meter_mode = 1;
        else if (a == "--no-floor-meter")                           floor_meter_mode = -1;
        else if (a == "--floor-meter-tensors")                      { floor_meter_tensors = true; if (floor_meter_mode == 0) floor_meter_mode = 1; }
        else if (a == "--floor-sens" && i + 1 < argc)               floor_sens_path = argv[++i];
        else if (a == "--sens-file" && i + 1 < argc)                alloc_sens_path = argv[++i];
        else if (a == "--floor-measured-kld" && i + 1 < argc)       floor_measured_kld = std::atof(argv[++i]);
        else if (a == "--scalar-sketch")                            { scalar_sketch = true; draft_encode = true; }
        else if (a == "--global-alloc")                             use_global_alloc = true;
        else if (a == "--no-global-alloc" || a == "--legacy-alloc") use_global_alloc = false;
        else if (a == "--enable-hilo")                              { enable_hilo = true; use_global_alloc = true; }
        else if (a == "--no-hilo")                                  enable_hilo = false;
        else if (a == "--hilo-grid-steps" && i + 1 < argc)          hilo_grid_steps = std::atoi(argv[++i]);
        else if (a == "--hilo-per-expert-perm")                     hilo_per_expert_perm = true;
        else if (a == "--hilo-non-adjacent")                        hilo_non_adjacent = true;
        else if (a == "--row-sens-file" && i + 1 < argc)            row_sens_file = argv[++i];
        else if (a == "--hilo-spec" && i + 1 < argc) {
            const std::string v = argv[++i];
            const size_t eq = v.find('=');
            if (eq == std::string::npos || eq == 0) {
                fprintf(stderr, "ERROR: --hilo-spec expects <tensor>=hilo:<type_hi>:<rows|pct%%>:<type_lo>, got '%s'\n", v.c_str());
                return 1;
            }
            hilo_spec_args.emplace_back(v.substr(0, eq), v.substr(eq + 1));
        }
        else if (a == "--global-sens-file" && i + 1 < argc)         global_sens_file = argv[++i];
        else if (a == "--depth-rebalance-beta" && i + 1 < argc)     depth_rebalance_beta = std::atof(argv[++i]);
        else if (a == "--domain-outlier-cap" && i + 1 < argc)       domain_outlier_cap   = std::atof(argv[++i]);
        else if (a == "--max-expert-codes" && i + 1 < argc) {
            const char * s = argv[++i];
            if (std::strcmp(s, "1") != 0 && std::strcmp(s, "2") != 0) {
                fprintf(stderr, "ERROR: --max-expert-codes must be 1 (one format per routed-expert tensor) or 2 (hot/cold layer split), got '%s'\n", s);
                return 2;
            }
            max_expert_codes = std::atoi(s);
        }
        else if ((a == "-ngl" || a == "--gpu-layers") && i + 1 < argc) ngl        = std::atoi(argv[++i]);
        else if ((a == "-t" || a == "--threads") && i + 1 < argc)   n_threads     = std::atoi(argv[++i]);
        else if (a == "--cpu-only")                                 cpu_only      = true;
        else if (a == "-v" || a == "--verbose")                     verbose       = true;
        else if (a == "--moe-bucket-split" && i + 1 < argc) {
            const char * arg = argv[++i];
            char * end = nullptr;
            moe_bucket_split = std::strtod(arg, &end);
            if (!end || end == arg || *end != '\0' || !std::isfinite(moe_bucket_split)) {
                fprintf(stderr, "ERROR: invalid --moe-bucket-split value '%s'\n", arg);
                return 2;
            }
        }
        else if (a == "--moe-bucket-auto")                          moe_bucket_auto = true;
        else if (a == "--probe-raw-mean")                           probe_raw_mean = true;
        else if (a == "--moe-bucket-hot-type" && i + 1 < argc)      moe_bucket_hot_str = argv[++i];
        else if (a == "--moe-bucket-cold-type" && i + 1 < argc)     moe_bucket_cold_str = argv[++i];
        else {
            fprintf(stderr, "ERROR: unknown argument '%s'\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }
    // Review-D B1 + F1: Resolve effective v2 search mode and default AMP_AITVL_V2_BEAM=0 (fast-exact)
    // so approximate beam search is explicit opt-in, logged, hashed into shards, and recorded in GGUF.
    {
        const char * ev_ex = std::getenv("AMP_AITVL_V2_EXACT");
        const char * ev_bm = std::getenv("AMP_AITVL_V2_BEAM");
        if (ev_ex && ev_ex[0] && std::atoi(ev_ex) != 0) {
            g_aitvl_v2_search_tag = "exact";
        } else if (ev_bm && ev_bm[0]) {
            char * endp = nullptr; errno = 0;
            const long bv = std::strtol(ev_bm, &endp, 10);
            if (!endp || endp == ev_bm || *endp != '\0' || errno == ERANGE || bv < 0) {
                fprintf(stderr, "ERROR: AMP_AITVL_V2_BEAM must be a non-negative integer (0 = exact; got '%s')\n", ev_bm);
                return 2;
            }
            if (bv == 0) {
                g_aitvl_v2_search_tag = "fast-exact";
            } else {
                g_aitvl_v2_search_tag = "beam-" + std::to_string(bv);
                fprintf(stderr, "[llama-amp-quantize] NOTE: approximate v2 beam search enabled (AMP_AITVL_V2_BEAM=%ld; exact search is AMP_AITVL_V2_BEAM=0)\n", bv);
            }
        } else {
            g_aitvl_v2_search_tag = "fast-exact";
#ifdef _WIN32
            _putenv_s("AMP_AITVL_V2_BEAM", "0");
#else
            setenv("AMP_AITVL_V2_BEAM", "0", 1);
#endif
        }
    }
    // Canonical effective CLI/env sink configuration mixed into ALL 3 shard keys (P1-7).
    {
        char sbuf[128];
        std::snprintf(sbuf, sizeof(sbuf), "ae=%d,min=%lld,cap=%.9g",
                      auto_errsink ? 1 : 0, (long long) auto_errsink_min_obs, (double) sink_cap);
        g_sink_cfg_canon = sbuf;
    }
    if (print_encoder_id) {
        const char * ev = AMP_QUANT_ENCODER_VERSION;
        const char * rv = amp_aitvl_encoder_revision_safe();
        amp::Sha256 is;
        amp_update_encoder_identity(is, ev, rv);
        is.update_str(shard_env_tag());
        const std::string hex = amp::Sha256::to_hex(is.finish());
        printf("encoder_version=%s\naitvl_revision=%s\nv2_search=%s\nsink_cfg=%s\nidentity_sha256=%s\n",
               ev, rv, g_aitvl_v2_search_tag.c_str(), g_sink_cfg_canon.c_str(), hex.c_str());
        return 0;
    }
    if (vernier_br != 0 && (vernier_br < 16 || vernier_br > 256 || (vernier_br % 16) != 0)) {
        fprintf(stderr, "ERROR: --vernier-br must be 0 (default 16) or a multiple of 16 in [16..256] (got %d)\n", vernier_br);
        return 2;
    }
    if (vernier_br == 0) {
        if (const char * ev_br = std::getenv("AMP_AITVL_MAX_BR"); ev_br && ev_br[0]) {
            char * endp = nullptr; errno = 0;
            const long env_v = std::strtol(ev_br, &endp, 10);
            if (!endp || endp == ev_br || *endp != '\0' || errno == ERANGE || env_v < 16 || env_v > 256 || (env_v % 16) != 0) {
                fprintf(stderr, "ERROR: AMP_AITVL_MAX_BR must be a multiple of 16 in [16..256] (got '%s')\n", ev_br);
                return 2;
            }
            if (env_v > 16 && !allow_coarse_vernier_br) {
                fprintf(stderr, "ERROR: AMP_AITVL_MAX_BR=%ld (> 16) degrades two-sided row-block LDLQ coupling; keep 16 or pass --allow-coarse-vernier-br (non-release debug only)\n", env_v);
                return 2;
            }
        }
    } else if (vernier_br > 16 && !allow_coarse_vernier_br) {
        fprintf(stderr, "ERROR: --vernier-br %d (> 16) degrades two-sided row-block LDLQ coupling; keep 16 or pass --allow-coarse-vernier-br (non-release debug only)\n", vernier_br);
        return 2;
    }
    if (!yaqa_row_blk_set) {
        if (const char * e = std::getenv("AMP_YAQA_ROW_BLK")) {
            if (e[0]) yaqa_row_blk = std::atoi(e);
        }
    }
    if (yaqa_row_blk < 16 || (yaqa_row_blk % 16) != 0) {
        const int32_t fixed = std::max<int32_t>(16, (yaqa_row_blk / 16) * 16);
        fprintf(stderr, "[llama-amp-quantize] WARNING: YAQA row block %d is not a positive multiple of 16; using %d\n", yaqa_row_blk, fixed);
        yaqa_row_blk = fixed;
    }
    // P1-2: --yaqa-row-block / AMP_YAQA_ROW_BLK > 16 sets row_plan->br, which becomes max_br in aitvl_encode.cu.
    if (yaqa_row_blk > 16 && !allow_coarse_vernier_br) {
        fprintf(stderr, "ERROR: --yaqa-row-block / AMP_YAQA_ROW_BLK=%d (> 16) degrades two-sided row-block LDLQ coupling; keep 16 or pass --allow-coarse-vernier-br (non-release debug only)\n", yaqa_row_blk);
        return 2;
    }

    const bool multi_gpu = auto_multi_gpu || !gpus_spec.empty();
    if (multi_gpu) {
        const char * clash = shard_worker_m > 0            ? "--shard-worker"
                           : cpu_only                      ? "--cpu-only"
                           : moe_bucket_split != 0.0       ? "--moe-bucket-split"
                           : moe_bucket_auto               ? "--moe-bucket-auto"
                           : !check_release_path.empty()   ? "--check-release"
                           : use_tui                       ? "--tui"
                                                           : nullptr;
        if (clash) {
            fprintf(stderr, "ERROR: --gpus / --auto-multi-gpu cannot be combined with %s\n", clash);
            return 2;
        }
    }

    if (!check_release_path.empty()) {
        std::string why;
        if (amp::amp_check_release_file(check_release_path, &why)) {
            printf("[llama-amp-quantize] RELEASE-OK: '%s' records a full-quality encode (quality standard/ultra, YAQA on, KL polish applied, not draft)\n",
                   check_release_path.c_str());
            return 0;
        }
        fprintf(stderr, "RELEASE-REFUSED: '%s' is not a full-quality encode: %s\n", check_release_path.c_str(), why.c_str());
        return 6;
    }

    if (!cal_pack_dir.empty() && cal_preset.empty()) {
        fprintf(stderr, "ERROR: --cal-pack-dir requires --cal-preset <lang>-1m|4m\n");
        return 2;
    }
    if (!cal_preset.empty()) {
        if (!calib_file.empty()) {
            fprintf(stderr, "ERROR: --cal-preset '%s' cannot be combined with -f/--calib-file '%s' (choose one)\n",
                    cal_preset.c_str(), calib_file.c_str());
            return 2;
        }
        amp::AmpCalPresetInfo pinfo;
        std::string resolved;
        std::string perr;
        if (!amp::amp_resolve_cal_preset_path(cal_preset, cal_pack_dir, pinfo, resolved, &perr)) {
            fprintf(stderr, "ERROR: %s\n", perr.c_str());
            return 2;
        }
        calib_file = resolved;
        if (!has_cal_tier)   { cal_tier    = pinfo.cal_tier;      has_cal_tier = true; }
        if (!has_cal_tokens) { cal_tokens  = pinfo.target_tokens; has_cal_tokens = true; }
        if (!has_yaqa_tokens){ yaqa_tokens = pinfo.yaqa_tokens;   has_yaqa_tokens = true; }
        printf("[llama-amp-quantize] Calibration preset '%s' (%s): file='%s' cal_tokens=%lld yaqa_tokens=%lld\n",
               pinfo.name.c_str(), pinfo.lang_display.c_str(), resolved.c_str(),
               (long long) cal_tokens, (long long) yaqa_tokens);
    }

    if (cal_tier == "moe4m" || cal_tier == "flagship") {
        if (!has_cal_tokens)  cal_tokens  = 4194304;
        if (!has_yaqa_tokens) yaqa_tokens = 1048576;
    }
    if (has_cal_tier) {
        printf("[llama-amp-quantize] Calibration tier '%s': cal_tokens=%lld yaqa_tokens=%lld yaqa_draws=%d moe_diag=%s\n",
               cal_tier.c_str(), (long long) cal_tokens, (long long) yaqa_tokens,
               yaqa_draws, yaqa_moe_diag ? "ON" : "OFF");
    }

    if (!preset_name.empty()) {
        double preset_bpw = 4.6;
        bool preset_ai8h = false;
        double preset_struct_w = 1.5;
        double preset_entropy_w = 1.5;
        if (preset_name == "small35") {
            preset_bpw  = 3.5;
            preset_ai8h = false;
        } else if (preset_name == "balanced46") {
            preset_bpw  = 4.6;
            preset_ai8h = false;
        } else if (preset_name == "dense55") {
            preset_bpw  = 5.5;
            preset_ai8h = true;
        } else if (preset_name == "hq65") {
            preset_bpw  = 6.5;
            preset_ai8h = true;
        } else if (preset_name == "agentic") {
            preset_bpw       = 4.6;
            preset_ai8h      = false;
            preset_struct_w  = 4.0;
            preset_entropy_w = 3.0;
        } else {
            fprintf(stderr, "ERROR: --preset must be 'small35', 'balanced46', 'dense55', 'hq65', or 'agentic' (got '%s')\n",
                    preset_name.c_str());
            return 2;
        }
        if (!has_bpw)              target_bpw       = preset_bpw;
        if (!has_quant_unobserved) quant_unobserved = true;
        if (!has_protect_agentic)  protect_agentic  = true;
        if (!has_unpair_swiglu_hi) unpair_swiglu_hi = true;
        if (!has_always_on_ai8h)   always_on_ai8h   = preset_ai8h;
        if (!has_embd_fmt)         embd_fmt         = "q8_0";
        if (!has_struct_w)         cal_struct_w     = preset_struct_w;
        if (!has_entropy_w)        cal_entropy_w    = preset_entropy_w;
        // a preset is a production recipe: YAQA, KL polish with the general-domain guard and deep polish sequences,
        // unless the run is a draft or a scalar sketch, or the step is switched off by name
        const bool preset_full = !draft_encode && !scalar_sketch;
        if (preset_full) {
            if (!no_yaqa_flag)     enable_yaqa   = true;
            if (!no_kl_pol_flag)   enable_kl_pol = true;
            if (!has_kl_deep_frac) kl_deep_frac  = 0.35;
            kl_guard_kl = true;
            kl_guard_builtin = kl_guard_text.empty();
        }
        printf("[llama-amp-quantize] Preset '%s': bpw=%.2f always_on_ai8h=%s quant_unobs=%s agentic_protect=%s unpair_hi=%s embd=%s cal_w=%.1f/%.1f yaqa=%s kl_polish=%s polish_deep=%.2f guard=%s\n",
               preset_name.c_str(), target_bpw, always_on_ai8h ? "ON" : "OFF",
               quant_unobserved ? "ON" : "OFF", protect_agentic ? "ON" : "OFF",
               unpair_swiglu_hi ? "ON" : "OFF", embd_fmt.c_str(), cal_struct_w, cal_entropy_w,
               enable_yaqa ? "ON" : "OFF", enable_kl_pol ? "ON" : "OFF", kl_deep_frac,
               !kl_guard_text.empty() ? kl_guard_text.c_str() : (preset_full ? "built-in" : "off"));
    }
    if (flip_lambda_90 > 0.0) {
        if (!enable_yaqa && yaqa_path.empty()) {
            fprintf(stderr, "ERROR: --flip-lambda=%.4g requires --yaqa (with --flip-aware-cal) or --yaqa-file <v6.ampyaqa>\n",
                    flip_lambda_90);
            return 2;
        }
        if (yaqa_path.empty()) {
            amp::AmpYaqaOptions tmp_yo;
            tmp_yo.flip_aware_cal       = flip_aware_cal;
            tmp_yo.flip_aware_force_off = flip_aware_force_off;
            tmp_yo.flip_sigma_cli_set   = flip_sigma_cli_set;
            tmp_yo.flip_nu_cli_set      = flip_nu_cli_set;
            tmp_yo.margin_gate          = flip_margin_gate;
            bool eff_fl = false;
            amp::AmpMarginGate eff_fg{};
            amp::amp_yaqa_effective_flip_cfg(tmp_yo, eff_fl, eff_fg);
            if (!eff_fl) {
                fprintf(stderr, "ERROR: --flip-lambda=%.4g requires --flip-aware-cal (or AMP_CAL_FLIP_AWARE=1) when collecting YAQA on the fly, or pass --yaqa-file <v6.ampyaqa>\n",
                        flip_lambda_90);
                return 2;
            }
        }
    }

    // Optional zero-dependency cross-platform interactive TUI wizard (--tui or 0-arg TTY launch)
    if (use_tui) {
        amp::AmpTuiConfig tcfg;
        tcfg.model_path       = model_path;
        tcfg.out_path         = out_path;
        tcfg.cal_path         = cal_path;
        tcfg.calib_file       = calib_file;
        tcfg.target_bpw       = target_bpw;
        tcfg.vram_mib         = vram_mib > 0 ? vram_mib : 24576;
        tcfg.target_ctx       = target_ctx;
        tcfg.headed           = headed;
        tcfg.cal_tokens       = cal_tokens;
        tcfg.self_gen_tokens  = self_gen_toks;
        tcfg.enable_deep_100k = (deep_frac > 0.0);
        tcfg.enable_yaqa      = enable_yaqa;
        tcfg.enable_kl_polish = enable_kl_pol;
        tcfg.preserve_fp4     = preserve_fp4;
        tcfg.quality          = quality_str;
        tcfg.ngl              = ngl;
        tcfg.cpu_only         = cpu_only;
        if (!amp::amp_tui_run_wizard(argv[0], tcfg)) {
            printf("Cancelled.\n");
            return 0;
        }
        model_path    = tcfg.model_path;
        out_path      = tcfg.out_path;
        cal_path      = (tcfg.cal_mode == amp::AMP_TUI_CAL_AMPCAL) ? tcfg.cal_path : "";
        if (cal_paths.empty() || cal_path != cal_paths.front()) {
            cal_paths.clear();
            if (!cal_path.empty()) cal_paths.push_back(cal_path);
        }
        calib_file    = (tcfg.cal_mode == amp::AMP_TUI_CAL_CUSTOM) ? tcfg.calib_file : "";
        vram_mib      = tcfg.vram_mib;
        target_ctx    = tcfg.target_ctx;
        target_bpw    = tcfg.target_bpw;
        headed        = tcfg.headed;
        cal_tokens    = tcfg.cal_tokens;
        self_gen      = (tcfg.cal_mode == amp::AMP_TUI_CAL_SELFGEN);
        self_gen_toks = tcfg.self_gen_tokens;
        deep_frac     = tcfg.enable_deep_100k ? 0.10 : 0.0;
        enable_yaqa   = tcfg.enable_yaqa;
        enable_kl_pol = tcfg.enable_kl_polish;
        preserve_fp4  = tcfg.preserve_fp4;
        quality_str   = tcfg.quality;
        if (quality_str == "fast" || !enable_yaqa || !enable_kl_pol) draft_encode = true; // the wizard chose a reduced path: say so in the file
        ngl           = tcfg.ngl;
        cpu_only      = tcfg.cpu_only;
    }

    amp::AmpProgressCb progress_cb;
    if (moe_bucket_split != 0.0 && (!std::isfinite(moe_bucket_split) || moe_bucket_split <= 0.0 || moe_bucket_split >= 1.0)) {
        fprintf(stderr, "ERROR: --moe-bucket-split must be 0 or strictly inside (0, 1) (got %g)\n", moe_bucket_split);
        return 2;
    }
    if (moe_bucket_auto && moe_bucket_split > 0.0) {
        fprintf(stderr, "ERROR: --moe-bucket-auto cannot be combined with explicit --moe-bucket-split\n");
        return 2;
    }
    if (!moe_pick_path.empty()) {
        if (moe_bucket_auto) { fprintf(stderr, "ERROR: --moe-pick cannot be combined with --moe-bucket-auto (the allocator chooses its own hot count)\n"); return 2; }
        if (!(moe_bucket_split > 0.0)) { fprintf(stderr, "ERROR: --moe-pick needs --moe-bucket-split (the byte plan needs a nominal hot fraction)\n"); return 2; }
        std::ifstream pf(moe_pick_path, std::ios::binary);
        if (!pf) { fprintf(stderr, "ERROR: cannot read --moe-pick '%s'\n", moe_pick_path.c_str()); return 2; }
        std::stringstream pss; pss << pf.rdbuf();
        std::string perr_pick;
        if (!amp::amp_parse_moe_pick(pss.str(), moe_pick, &perr_pick)) { fprintf(stderr, "ERROR: %s\n", perr_pick.c_str()); return 2; }
        printf("[llama-amp-quantize] --moe-pick: %zu layer(s), the listed experts are the %s bucket\n", moe_pick.layers.size(), moe_pick.is_hot ? "HOT" : "COLD");
    }
    if (moe_bucket_auto && !plan_file_path.empty()) {
        fprintf(stderr, "ERROR: --moe-bucket-auto cannot be combined with --plan-file\n");
        return 2;
    }
    if (moe_bucket_auto && (!moe_bucket_hot_str.empty() || !moe_bucket_cold_str.empty())) {
        fprintf(stderr, "ERROR: --moe-bucket-auto cannot be combined with --moe-bucket-hot-type or --moe-bucket-cold-type\n");
        return 2;
    }
    if ((moe_bucket_split > 0.0 || moe_bucket_auto) && shard_worker_m > 0) {
        fprintf(stderr, "ERROR: --moe-bucket-split / --moe-bucket-auto cannot be combined with --shard-worker parallel worker sharding\n");
        return 2;
    }
    // [M5] Per-expert hot/cold plan. Everything is validated before any model byte is read.
    if (have_hd_shrink && hess_down_full_paths.empty()) {
        fprintf(stderr, "ERROR: --hess-down-shrink requires --hess-down-full\n");
        return 2;
    }
    if (!verify) {
        fprintf(stderr, "WARNING *** --no-verify: slab verification and live smoke check are DISABLED; output will be marked unverified and NOT release-eligible ***\n");
    }
    if (!hess_down_full_paths.empty() && (no_cal || cal_path.empty() || !polish_only_in.empty() || m5_budget_only)) {
        fprintf(stderr, "ERROR: --hess-down-full requires an encode with explicit --cal\n");
        return 2;
    }
    const bool m5_active = !m5_plan_path.empty();
    amp::AmpM5Plan        m5_plan;
    amp::AmpM5Tier        m5_hot, m5_cold;
    amp::AmpM5ExpertShape m5_shape;
    amp::AmpM5ShiftMode   m5_shift = amp::AMP_M5_SHIFT_POW2;
    bool                  m5_allow_inexact = false;
    std::unordered_map<int32_t, size_t> m5_layer_pos;
    if (m5_active) {
        std::string m5err;
        if (moe_bucket_split > 0.0 || !moe_bucket_hot_str.empty() || !moe_bucket_cold_str.empty()) {
            fprintf(stderr, "ERROR: --m5-plan replaces --moe-bucket-split / --moe-bucket-hot-type / --moe-bucket-cold-type; do not combine them\n");
            return 2;
        }
        if (moe_bucket_auto) {
            fprintf(stderr, "ERROR: --m5-plan cannot be combined with --moe-bucket-auto (the plan fixes the hot/cold split)\n");
            return 2;
        }
        if (shard_worker_m > 0 && !m5_report_path.empty()) {   // a worker writes shards only; the assembling pass replays the report rows stored in them
            fprintf(stderr, "ERROR: --m5-report cannot be combined with --shard-worker (the assembling pass writes the report from the shards)\n");
            return 2;
        }
        if (!plan_file_path.empty()) {
            // The M5 plan owns every routed-expert tensor and its byte count; an ordinary plan-file would rebuild the budget from the unsplit types.
            fprintf(stderr, "ERROR: --m5-plan cannot be combined with --plan-file (the plan owns the routed experts and their bytes; override tiers by editing the M5 plan, or use --plan-file alone for an all-one-tier control)\n");
            return 2;
        }
        // Forced (overwrites an inherited =0) and part of the YAQA cache key, so an old dense-approximation result is never reused.
#ifdef _WIN32
        _putenv_s("AMP_YAQA_REQUIRE_MASK", "1");
        _putenv_s("AMP_YAQA_M5_OPS", "1");
#else
        setenv("AMP_YAQA_REQUIRE_MASK", "1", 1);
        setenv("AMP_YAQA_M5_OPS", "1", 1);
#endif
        if (m5_shift_str == "pow2")      m5_shift = amp::AMP_M5_SHIFT_POW2;
        else if (m5_shift_str == "none") m5_shift = amp::AMP_M5_SHIFT_NONE;
        else { fprintf(stderr, "ERROR: --m5-nvfp4-shift must be none or pow2 (got '%s')\n", m5_shift_str.c_str()); return 2; }
        if (m5_inexact_str == "flush")       m5_allow_inexact = true;
        else if (m5_inexact_str == "refuse") m5_allow_inexact = false;
        else { fprintf(stderr, "ERROR: --m5-nvfp4-inexact must be refuse or flush (got '%s')\n", m5_inexact_str.c_str()); return 2; }
        int64_t m5_lat = 0, m5_ff = 0;
        if (!amp::amp_m5_read_plan(m5_plan_path, m5_plan, &m5_lat, &m5_ff, &m5err)) {
            fprintf(stderr, "ERROR: %s\n", m5err.c_str());
            return 2;
        }
        m5_shape.latent   = m5_lat;
        m5_shape.ff       = m5_ff;
        m5_shape.n_expert = m5_plan.layers.empty() ? 0 : m5_plan.layers[0].n_expert;
        if (!amp::amp_m5_find_tier(m5_plan.tier_hot, m5_hot, &m5err) || !amp::amp_m5_find_tier(m5_plan.tier_cold, m5_cold, &m5err) ||
            !amp::amp_m5_validate_tier(m5_hot, m5_shape, &m5err) || !amp::amp_m5_validate_tier(m5_cold, m5_shape, &m5err)) {
            fprintf(stderr, "ERROR: %s\n", m5err.c_str());
            return 2;
        }
        if (!amp::amp_m5_check_tier_policy(m5_hot, m5_shape, std::string(), allow_exp_formats, allow_aif35_experts, &m5err) ||
            !amp::amp_m5_check_tier_policy(m5_cold, m5_shape, std::string(), allow_exp_formats, allow_aif35_experts, &m5err)) {
            fprintf(stderr, "ERROR: --m5-plan '%s': %s\n", m5_plan_path.c_str(), m5err.c_str());
            return 2;
        }
        if (!amp::amp_m5_plan_verify_bytes(m5_plan, amp::amp_m5_tier_expert_bytes(m5_hot, m5_shape), amp::amp_m5_tier_expert_bytes(m5_cold, m5_shape), &m5err)) {
            fprintf(stderr, "ERROR: --m5-plan '%s': %s\n", m5_plan_path.c_str(), m5err.c_str());
            return 2;
        }
        for (size_t i = 0; i < m5_plan.layers.size(); ++i) {
            if (!m5_layer_pos.emplace(m5_plan.layers[i].layer_idx, i).second) {
                fprintf(stderr, "ERROR: --m5-plan lists layer %d twice\n", (int) m5_plan.layers[i].layer_idx);
                return 2;
            }
        }
        printf("[llama-amp-quantize] [M5] PLAN LOADED (not yet applied): per-expert plan '%s' hot=%s cold=%s, %zu layers, %lld hot + %lld cold experts, nvfp4 shift=%s inexact=%s\n",
               m5_plan_path.c_str(), m5_hot.name.c_str(), m5_cold.name.c_str(), m5_plan.layers.size(),
               (long long) m5_plan.n_hot_total, (long long) m5_plan.n_cold_total, m5_shift_str.c_str(), m5_inexact_str.c_str());
    }
    ggml_type moe_bucket_hot_override  = GGML_TYPE_COUNT;
    ggml_type moe_bucket_cold_override = GGML_TYPE_COUNT;
    if (!moe_bucket_hot_str.empty()) {
        moe_bucket_hot_override = ai4_v3_parse_type(moe_bucket_hot_str.c_str());
        if (moe_bucket_hot_override == GGML_TYPE_COUNT) {
            fprintf(stderr, "ERROR: unknown --moe-bucket-hot-type '%s'\n", moe_bucket_hot_str.c_str());
            return 2;
        }
    }
    if (!moe_bucket_cold_str.empty()) {
        moe_bucket_cold_override = ai4_v3_parse_type(moe_bucket_cold_str.c_str());
        if (moe_bucket_cold_override == GGML_TYPE_COUNT) {
            fprintf(stderr, "ERROR: unknown --moe-bucket-cold-type '%s'\n", moe_bucket_cold_str.c_str());
            return 2;
        }
    }
    if (use_tui) {
        progress_cb = [&](const std::string & stg, double frac, const std::string & detail) {
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            amp::amp_tui_print_progress(stg, frac, el, detail);
        };
    }

    if (tmask) { // EXTREV-MTOKLOSS: say which stages the flag reaches; never a silent no-op
        if (calib_file.empty() && polish_calib_file.empty()) {
            fprintf(stderr, "ERROR: --tmask needs a masked -f / --polish-calib-file (tools/amp-quant/tmask_build.py)\n");
            return 1;
        }
        if (self_gen) {
            fprintf(stderr, "ERROR: --tmask cannot be combined with --self-gen\n");
            return 1;
        }
        if (!cal_path.empty()) {
            printf("NOTE: --tmask does not change the given --cal file; re-run its probe with llama-amp-cal --reuse-hess --tmask\n");
        }
        if (!yaqa_path.empty()) {
            printf("NOTE: --tmask does not change the given --yaqa-file; omit it to collect a masked output Fisher\n");
        }
    }
    auto paths_alias = [](const std::string & a, const std::string & b) -> bool {
        if (a.empty() || b.empty()) return false;
        std::error_code ec1, ec2, ec3;
        const fs::path pa = fs::weakly_canonical(fs::path(a), ec1);
        const fs::path pb = fs::weakly_canonical(fs::path(b), ec2);
        if (!ec1 && !ec2 && pa == pb) return true;
        if (fs::exists(a, ec1) && fs::exists(b, ec2) && fs::equivalent(a, b, ec3)) return true;
        return fs::path(a).lexically_normal() == fs::path(b).lexically_normal();
    };
    if (!dump_plan_path.empty()) {
        if (paths_alias(dump_plan_path, model_path) || paths_alias(dump_plan_path, out_path) ||
            paths_alias(dump_plan_path, ple_path) || paths_alias(dump_plan_path, plan_file_path) ||
            paths_alias(dump_plan_path, cal_path) || paths_alias(dump_plan_path, calib_file) ||
            paths_alias(dump_plan_path, probe_file) || paths_alias(dump_plan_path, yaqa_path) ||
            paths_alias(dump_plan_path, polish_calib_file) || paths_alias(dump_plan_path, polish_only_in)) {
            fprintf(stderr, "ERROR: --dump-plan '%s' cannot alias any active input, calibration, YAQA, or output file\n",
                    dump_plan_path.c_str());
            return 2;
        }
        for (const auto & dp : reuse_gguf_paths) {
            if (paths_alias(dump_plan_path, dp)) {
                fprintf(stderr, "ERROR: --dump-plan '%s' cannot alias --reuse-gguf donor '%s'\n",
                        dump_plan_path.c_str(), dp.c_str());
                return 2;
            }
        }
    }
    // [M5] --m5-report is truncated on open: it must not alias ANY input or other output (symlinks and hard links included,
    // paths_alias uses weakly_canonical + fs::equivalent). Same rule for the plan file, which is only read.
    if (!m5_report_path.empty()) {
        const std::string * others[] = { &model_path, &out_path, &ple_path, &plan_file_path, &cal_path, &calib_file, &probe_file, &yaqa_path,
                                         &polish_calib_file, &polish_only_in, &dump_plan_path, &m5_plan_path };
        for (const std::string * o : others) {
            if (paths_alias(m5_report_path, *o)) {
                fprintf(stderr, "ERROR: --m5-report '%s' cannot alias an input or another output file ('%s')\n", m5_report_path.c_str(), o->c_str());
                return 2;
            }
        }
    }
    if (m5_budget_only) {
        if (!m5_plan_path.empty() || target_bytes == 0) {
            fprintf(stderr, "ERROR: --m5-budget-only needs --target-bytes and no --m5-plan (it computes the expert budget the plan must fit)\n");
            return 2;
        }
        dry_run = true; // reads metadata only, writes nothing but --m5-budget-out
    }
    { // reverse-mode policy comes from the SOURCE TENSORS, not from --m5-plan (uniform arms and polish-only use --plan-file / no plan)
        std::string peek_arch;
        int64_t peek_ff = 0, peek_used = 0;
        bool has_indexer = false;
        std::set<int32_t> up_exps_layers, gated_exps_layers;
        if (!model_path.empty()) {
            gguf_init_params gp{}; gp.no_alloc = true; gp.ctx = nullptr;
            if (gguf_context * g = gguf_init_from_file(model_path.c_str(), gp)) {
                auto get_i = [&](const std::string & k) -> int64_t {
                    const int64_t id = gguf_find_key(g, k.c_str());
                    if (id < 0) return 0;
                    switch (gguf_get_kv_type(g, id)) {
                        case GGUF_TYPE_UINT32: return (int64_t) gguf_get_val_u32(g, id);
                        case GGUF_TYPE_INT32:  return (int64_t) gguf_get_val_i32(g, id);
                        case GGUF_TYPE_UINT64: return (int64_t) gguf_get_val_u64(g, id);
                        default: return 0;
                    }
                };
                const int64_t kid = gguf_find_key(g, "general.architecture");
                if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_STRING) peek_arch = gguf_get_val_str(g, kid);
                peek_ff   = get_i(peek_arch + ".expert_feed_forward_length");
                peek_used = get_i(peek_arch + ".expert_used_count");
                for (int64_t ti = 0; ti < gguf_get_n_tensors(g); ++ti) {
                    const std::string tn = gguf_get_tensor_name(g, ti);
                    if (amp::amp_is_indexer_name(tn)) has_indexer = true;
                    int il = -1;
                    if (std::sscanf(tn.c_str(), "blk.%d.", &il) != 1 || il < 0) continue;
                    if (tn.find(".ffn_up_exps.") != std::string::npos) up_exps_layers.insert(il);
                    if (tn.find(".ffn_gate_exps.") != std::string::npos || tn.find(".ffn_gate_up_exps.") != std::string::npos) gated_exps_layers.insert(il);
                }
                gguf_free(g);
            }
        }
        bool ungated_experts = false;
        for (int32_t il : up_exps_layers) ungated_experts |= (gated_exps_layers.count(il) == 0);
        if (has_indexer) {
            // sparse-attention gradients must never silently turn dense (see amp_yaqa.cpp, AMP_YAQA_REQUIRE_MASK); the indexer norms need LayerNorm backward
#ifdef _WIN32
            _putenv_s("AMP_YAQA_REQUIRE_MASK", "1");
            _putenv_s("AMP_YAQA_M5_OPS", "1");
#else
            setenv("AMP_YAQA_REQUIRE_MASK", "1", 1);
            setenv("AMP_YAQA_M5_OPS", "1", 1);
#endif
            printf("[llama-amp-quantize] sparse-attention indexer tensors found: reverse-mode policy ON (AMP_YAQA_REQUIRE_MASK=1, AMP_YAQA_M5_OPS=1) for every mode\n");
        }
        if (ungated_experts) {
            // ungated routed experts keep their whole activation on the reverse tape
            const int32_t max_seq = (peek_ff > 0 && peek_used > 0) ? amp::amp_expert_tape_max_polish_seq(peek_ff, peek_used) : 256;
            if (!has_kl_seq_len) {
                kl_seq_len = (peek_ff > 0 && peek_used > 0) ? amp::amp_expert_tape_default_polish_seq(peek_ff, peek_used) : 256;
                printf("[llama-amp-quantize] ungated routed experts: --polish-seq-len defaults to %d (reverse-tape capture limit allows %d)\n", kl_seq_len, max_seq);
            } else if (kl_seq_len > max_seq) {
                fprintf(stderr, "ERROR: --polish-seq-len %d needs an expert activation of %lld x %lld x %d elements, above the reverse-tape capture limit (16,777,216); this model allows at most %d\n",
                        kl_seq_len, (long long) peek_ff, (long long) peek_used, kl_seq_len, max_seq);
                return 2;
            }
        }
    }
    if (dry_run && !polish_only_in.empty()) {   // --polish-only copies, polishes and publishes before the dry-run exit; there is no non-writing polish dry-run
        fprintf(stderr, "ERROR: --dry-run cannot be combined with --polish-only (the polish-only path writes and publishes the output); drop --dry-run\n");
        return 2;
    }
    { // every output vs every input and vs each other, before anything is opened or replaced
        std::vector<amp::AmpPathRole> inputs =
            { { "--model", model_path }, { "--ple", ple_path }, { "--plan-file", plan_file_path }, { "--cal", cal_path }, { "--calib-file", calib_file },
              { "--probe-file", probe_file }, { "--yaqa", yaqa_path }, { "--polish-calib-file", polish_calib_file }, { "--m5-plan", m5_plan_path },
              { "--polish-only", polish_only_in } };
        for (const auto & path : hess_down_full_paths) inputs.push_back({ "--hess-down-full", path });
        for (const auto & path : reuse_gguf_paths)     inputs.push_back({ "--reuse-gguf", path }); // Review-D F3
        const std::string clash = amp::amp_find_path_alias(
            { { "--out", dry_run ? std::string() : out_path }, { "--dump-plan", dump_plan_path }, { "--m5-report", m5_report_path },
              { "--m5-budget-out", m5_budget_out }, { "--manifest-out", manifest_out_path },                      // replaced atomically
              { "--dump-plan (derived .split manifest)", dump_plan_path.empty() ? std::string() : dump_plan_path + ".split" } }, // written next to --dump-plan
            inputs);
        if (!clash.empty()) { fprintf(stderr, "ERROR: %s\n", clash.c_str()); return 2; }
    }
    if (model_path.empty() || (!dry_run && yaqa_only_out.empty() && out_path.empty())) {
        fprintf(stderr, "ERROR: -m/--model and -o/--out (or --dry-run / --yaqa-only) are required\n");
        print_usage(argv[0]);
        return 1;
    }
    if (flip_margin_gate.p_lo > flip_margin_gate.p_hi) {
        fprintf(stderr, "ERROR: --flip-cal-p-lo (%.4f) must be <= --flip-cal-p-hi (%.4f)\n",
                flip_margin_gate.p_lo, flip_margin_gate.p_hi);
        return 2;
    }
    {
        amp::AmpYaqaOptions chk_yo;
        chk_yo.flip_aware_cal       = flip_aware_cal;
        chk_yo.flip_aware_force_off = flip_aware_force_off;
        chk_yo.flip_sigma_cli_set   = flip_sigma_cli_set;
        chk_yo.flip_nu_cli_set      = flip_nu_cli_set;
        chk_yo.margin_gate          = flip_margin_gate;
        bool eff_fl = false;
        amp::AmpMarginGate eff_fg{};
        amp::amp_yaqa_effective_flip_cfg(chk_yo, eff_fl, eff_fg);
        if (eff_fl && yaqa_level == amp::AMP_YAQA_SEQ) {
            fprintf(stderr, "ERROR: --flip-aware-cal requires --yaqa-level token (seq-level trace normalization is incompatible with per-token margin draws)\n");
            return 2;
        }
        if (has_flip_cal_param && (!eff_fl || !yaqa_path.empty())) {
            fprintf(stderr, "[llama-amp-quantize] WARNING: --flip-cal-* parameters are ignored (%s)\n",
                    !yaqa_path.empty() ? "reusing precomputed --yaqa-file" : "--flip-aware-cal is OFF");
        }
    }
    if (n_threads <= 0 && !dry_run) n_threads = amp::amp_default_threads("llama-amp-quantize");   // physical cores in the affinity mask , not a fixed 4 / hw/2
    g_slice_threads = std::max(1, n_threads);
#ifdef _OPENMP
    if (n_threads > 0) {
        omp_set_num_threads(n_threads);
    }
#endif
    if (shard_worker_m > 0 && work_dir.empty()) {
        fprintf(stderr, "ERROR: --shard-worker requires an explicit --work-dir (the assembling pass reads the shards from there)\n");
        return 2;
    }
    if (shard_worker_m > 0 && cal_path.empty() && !no_cal) {
        fprintf(stderr, "ERROR: --shard-worker requires an explicit --cal <file.ampcal> or --no-cal so all workers share identical calibration hashes\n");
        return 2;
    }
    if (shard_worker_m > 0 && enable_yaqa && yaqa_path.empty()) {
        fprintf(stderr, "ERROR: --shard-worker with --yaqa requires an explicit --yaqa-file <file.ampyaqa> so all workers share identical YAQA hashes\n");
        return 2;
    }
    if (no_cal && !allow_unwt) {
        fprintf(stderr, "ERROR: --no-cal skips Hessian calibration and degrades quality severely; pass --allow-unweighted to confirm\n");
        return 2;
    }
    if (quality_str != "fast" && quality_str != "standard" && quality_str != "ultra") {
        fprintf(stderr, "ERROR: --quality must be 'fast', 'standard', or 'ultra' (got '%s')\n", quality_str.c_str());
        return 2;
    }
    // Production encodes run the full-quality path or fail: never a silent fast / no-YAQA / no-polish / no-cal fallback.
    // A file that needs any of those is a draft and must say so with --draft-encode (recorded in its metadata).
    if (!draft_encode && !dry_run && polish_only_in.empty() && shard_worker_m == 0 && !out_path.empty()) {
        std::string miss;
        if (quality_str == "fast")           miss += " --quality fast;";
        if (no_yaqa_flag)                    miss += " --no-yaqa;";
        if (!enable_yaqa && !no_yaqa_flag)   miss += " YAQA not enabled (pass --yaqa);";
        if (!enable_kl_pol)                  miss += " KL polish not enabled (pass --kl-polish);";
        if (no_cal)                          miss += " --no-cal;";
        if (!miss.empty()) {
            fprintf(stderr, "ERROR: this is not a full-quality production encode:%s\n"
                            "       Run with --yaqa --kl-polish --quality standard|ultra and a calibration, or pass --draft-encode to produce a draft file\n"
                            "       (a draft is marked in the GGUF and can never pass --check-release).\n", miss.c_str());
            return 2;
        }
    }
    if ((ai4_refine_passes != -1 && (ai4_refine_passes < 1 || ai4_refine_passes > 2)) ||
        (ai4_mm_iters != -1 && (ai4_mm_iters < 0 || ai4_mm_iters > 4)) || ai4_cta_cap < 0 || ai4_cta_cap > 1024) {
        fprintf(stderr, "ERROR: --ai4-refine-passes must be 1..2, --ai4-mm-iters 0..4 and --ai4-cta-cap 0..1024\n");
        return 2;
    }
    if (embd_fmt != "q8_0" && embd_fmt != "q6_k" && embd_fmt != "bf16" && embd_fmt != "keep") {
        fprintf(stderr, "ERROR: --embd-fmt must be 'q8_0', 'q6_k', 'bf16', or 'keep' (got '%s')\n", embd_fmt.c_str());
        return 2;
    }

    // Nothing above touches CUDA, so CUDA_VISIBLE_DEVICES can still be set for this process.
    if (multi_gpu && dry_run) {
        printf("[llama-amp-quantize] --gpus / --auto-multi-gpu has no effect on a run that only plans\n");
    } else if (multi_gpu) {
        const bool sharded = yaqa_only_out.empty() && polish_only_in.empty();
        // Before the GPU check: with several GPUs every worker must read the same calibration.
        auto check_shared_cal = [&]() {
            if (!no_cal && cal_paths.empty()) {
                fprintf(stderr, "ERROR: a multi-GPU encode needs --cal <file.ampcal> (or --no-cal) so that all workers share one calibration.\n"
                                "       Run llama-amp-cal once first: llama-amp-cal -m <model.gguf> -o <model.ampcal>\n");
                return false;
            }
            return true;
        };
        {
            bool is_auto = false;
            std::vector<std::string> listed;
            std::string gerr;
            const bool ok = amp::parse_gpu_spec(gpus_spec.empty() ? "auto" : gpus_spec, is_auto, listed, gerr);
            if (sharded && ok && !is_auto && std::set<std::string>(listed.begin(), listed.end()).size() > 1 && !check_shared_cal()) return 2;
        }

        std::error_code ec;
        const fs::path self = amp::amp_self_executable_path(ec);
        if (ec) {
            fprintf(stderr, "ERROR: cannot find the path of this executable: %s\n", ec.message().c_str());
            return 2;
        }
        const char * cvd_env = std::getenv("CUDA_VISIBLE_DEVICES");
        const int n_detected = cvd_env ? -1 : amp::detect_cuda_device_count_isolated(self, nullptr);
        const amp::GpuSelection sel = amp::resolve_gpu_selection(gpus_spec, auto_multi_gpu, cvd_env, n_detected);
        for (const auto & w : sel.warnings) fprintf(stderr, "%s\n", w.c_str());
        if (!sel.ok) {
            fprintf(stderr, "ERROR: %s\n", sel.error.c_str());
            return 2;
        }
        const std::string all_gpus = amp::join_gpu_tokens(sel.resolved_gpu_tokens);
        if (n_detected < 0) {   // an inherited list may name GPUs that do not exist
            const int n_usable = amp::detect_cuda_device_count_isolated(self, &all_gpus);
            if (n_usable != (int) sel.resolved_gpu_tokens.size()) {
                fprintf(stderr, "ERROR: CUDA can use %d of the %zu selected GPU(s) [%s]\n", std::max(0, n_usable), sel.resolved_gpu_tokens.size(), all_gpus.c_str());
                return 2;
            }
        }

        if (!sharded || sel.resolved_gpu_tokens.size() == 1) {
            if (!amp::set_cuda_visible_devices(all_gpus)) {
                fprintf(stderr, "ERROR: cannot set CUDA_VISIBLE_DEVICES\n");
                return 2;
            }
            printf("[llama-amp-quantize] Running as a single process on GPU(s) [%s]\n", all_gpus.c_str());
        } else {
            if (!check_shared_cal()) return 2;
            std::vector<std::string> need = cal_paths;
            need.push_back(model_path);
            for (const auto & p : need) {
                if (!fs::is_regular_file(p, ec)) {
                    fprintf(stderr, "ERROR: cannot read '%s'\n", p.c_str());
                    return 2;
                }
            }
            MultiGpuEncode mg;
            mg.gpus         = sel;
            mg.exe          = self;
            mg.args.assign(argv + 1, argv + argc);
            mg.out_path     = out_path;
            mg.work_dir     = work_dir;
            mg.cal_paths    = no_cal ? std::vector<std::string>() : cal_paths;
            mg.collect_yaqa = enable_yaqa && !no_cal && yaqa_path.empty();
            mg.do_resume    = do_resume;
            mg.keep_work    = keep_work;
            mg.n_threads    = n_threads;
            if (enable_yaqa && no_cal) mg.args.push_back("--no-yaqa");   // YAQA needs a calibration; a worker would ask for --yaqa-file
            return run_multi_gpu_encode(mg);
        }
    }

    // Fast path: --polish-only <existing-quant.gguf> copies existing quant to temp, polishes atomically, smoke-checks, renames to -o!
    if (!polish_only_in.empty()) {
        std::array<uint8_t, 32> m_sha{}, p_sha{}, q_sha{};
        uint64_t m_sz = 0, p_sz = 0, q_sz = 0;
        if (!amp::compute_model_source_fingerprint(model_path, ple_path, m_sha, m_sz, p_sha, p_sz) ||
            !amp::fingerprint_gguf_header(polish_only_in, q_sha, q_sz)) {
            fprintf(stderr, "ERROR: --polish-only cannot read teacher '%s'%s or student '%s'\n",
                    model_path.c_str(), ple_path.empty() ? "" : (" + --ple '" + ple_path + "'").c_str(),
                    polish_only_in.c_str());
            return 2;
        }
        const fs::path tmp_pol_p = amp::make_unique_tmp_path(fs::path(out_path));
        std::error_code ec;
        fs::copy_file(fs::path(polish_only_in), tmp_pol_p, fs::copy_options::overwrite_existing, ec);
        if (ec) {
            fprintf(stderr, "ERROR: --polish-only copy failed: %s\n", ec.message().c_str());
            return 3;
        }
        amp::AmpKlPolishOptions kopts;
        kopts.teacher_model_path = model_path;
        kopts.ple_path           = ple_path;
        kopts.student_gguf_path  = tmp_pol_p.string();
        kopts.calib_text_path    = !polish_calib_file.empty() ? polish_calib_file : calib_file;
        kopts.tmask              = tmask;
        kopts.loss_type          = polish_loss;
        kopts.sampler_top_k      = sampler_top_k;
        kopts.sampler_temp       = sampler_temp;
        kopts.sampler_top_p      = sampler_top_p;
        kopts.sampler_min_p      = sampler_min_p;
        kopts.n_steps            = kl_steps;
        kopts.warmup_steps       = kl_warmup;
        kopts.min_layer          = kl_min_layer;
        kopts.seqs_per_step      = kl_sps;
        kopts.val_every          = kl_val_every;
        kopts.seq_len            = kl_seq_len;
        kopts.deep_frac          = kl_deep_frac;
        kopts.deep_ctx           = (kl_recipe == "nov" && !has_kl_deep_ctx) ? 12288 : kl_deep_ctx;
        kopts.loss_start         = (kl_recipe == "nov" && !has_kl_loss_start) ? 8192 : kl_loss_start;
        kopts.recipe             = kl_recipe;
        kopts.freeze_output      = kl_freeze_out_w;
        if (depth_polish) kopts.depth_sched = depth_sched;
        kopts.train_tokens       = (kl_recipe == "nov" && !has_kl_tokens) ? 262144 : kl_tokens;
        if (kl_recipe == "nov" && !has_kl_steps) kopts.n_steps = 128;
        kopts.val_tokens         = kl_val_tokens;
        amp_set_val_reject_se_if_present(kopts, kl_val_reject_se, has_kl_val_reject_se);
        kopts.lr_norms           = kl_lr * 1.2;
        kopts.lr_scales          = kl_lr;
        kopts.warmup_steps       = kl_warmup;
        kopts.l2_anchor          = kl_l2;
        kopts.max_scale_delta    = kl_max_delta;
        kopts.hybrid_ear_w       = kl_hybrid_w;
        kopts.rev_kl_w           = kl_rev_kl_w;
        kopts.calib_chat_path    = kl_calib_chat;
        kopts.chat_mix_frac      = kl_chat_mix;
        kopts.kl_topk            = kl_topk;
        kopts.kl_mass            = kl_mass;
        kopts.margin_w           = kl_margin_w;
        kopts.norm_mode          = kl_norm_mode;
        kopts.polish_norms       = true;
        kopts.polish_row_scales  = !kl_norms_only;
        kopts.polish_biases      = kl_biases;
        kopts.polish_bias_pattern = kl_bias_pattern;
        kopts.skip_ssm_layers    = kl_skip_ssm;
        kopts.ffn_only           = kl_ffn_only;
        kopts.freeze_output_norm = kl_freeze_out;
        kopts.guard_val_kl       = kl_guard_kl;
        kopts.guard_val_kl_tol   = kl_guard_kl_tol;
        kopts.guard_text_path    = kl_guard_text;
        if (kl_guard_builtin) kopts.guard_text = amp::build_default_guard_text();
        kopts.guard_max_regress_pct = kl_guard_max_regress_pct;
        kopts.guard_tokens       = kl_guard_tokens;
        kopts.polish_vram_cap_gib = kl_vram_cap_gib;
        kopts.enable_gdn_grad    = yaqa_gdn_grad;
        kopts.strict_tape        = strict_tape;
        kopts.n_gpu_layers       = ngl;
        kopts.vram_budget_gib    = vram_budget;
        kopts.n_threads          = n_threads;
        kopts.cpu_only           = cpu_only;
        kopts.verbose            = verbose;
        kopts.progress_cb        = progress_cb;
        kopts.lr_scales_moe      = kl_lr_moe;
        kopts.ckpt_path          = !kl_ckpt_path.empty() ? kl_ckpt_path : (out_path + ".polish.ckpt");
        kopts.ckpt_student_key   = polish_only_in;
        kopts.ckpt_resume        = kl_ckpt_resume;
        kopts.safe_full_copy     = kl_safe_copy;
        const amp::AmpKlPolishSummary ksum = amp::amp_run_kl_polish(kopts);
        if (!ksum.ok) {
            fs::remove(tmp_pol_p, ec);
            fprintf(stderr, "ERROR: --polish-only failed: %s\n", ksum.error_msg.c_str());
            return 3;
        }
        if (verify && smoke_toks > 0) {
            std::string serr;
            const SmokeStatus st = run_live_smoke_check(
                tmp_pol_p.string(), model_path, ple_path, q_sz, m_sz, smoke_toks, smoke_gen, ngl, n_threads, cpu_only, serr);
            if (st == SmokeStatus::CORRUPT) {
                fs::remove(tmp_pol_p, ec);
                fprintf(stderr, "ERROR: %s (deleted broken polished output)\n", serr.c_str());
                return 4;
            }
            if (st == SmokeStatus::LOAD_FAILED) {
                if (amp::amp_step_verdict(true, false, allow_unverified) == amp::AMP_STEP_FAIL) {
                    fs::remove(tmp_pol_p, ec);
                    fprintf(stderr, "ERROR: %s; the requested verification did not complete, so the polished output is not published. Pass --allow-unverified to publish it unverified, or --no-verify to skip the check\n", serr.c_str());
                    return 4;
                }
                fprintf(stderr, "WARNING: --allow-unverified: %s; publishing the polished output UNVERIFIED\n", serr.c_str());
            }
        }
        const int pu = amp::amp_provenance_update_polish(tmp_pol_p.string(), ksum.applied ? amp::AMP_POLISH_STATE_APPLIED : amp::AMP_POLISH_STATE_REVERTED, draft_encode, !verify);
        if (pu < 0) {
            fs::remove(tmp_pol_p, ec);
            fprintf(stderr, "ERROR: --polish-only: the input has encode provenance keys that are malformed or could not be updated; not publishing a file with stale release metadata\n");
            return 4;
        }
        if (pu == 0) {
            fprintf(stderr, "WARNING: --polish-only input has no encode provenance keys; the polished file is not release-eligible\n");
        }
        std::string rerr;
        if (target_bytes > 0) {   // the polish-only publication honours --target-bytes too (and fails closed when the size cannot be read)
            std::error_code ec_pz;
            const uint64_t pol_bytes = (uint64_t) fs::file_size(tmp_pol_p, ec_pz);
            if (ec_pz || pol_bytes > target_bytes) {
                std::error_code ec_rm; fs::remove(tmp_pol_p, ec_rm);
                fprintf(stderr, "ERROR: --polish-only output %s (%llu B vs --target-bytes %llu B); not published\n", ec_pz ? "size cannot be read" : "is above --target-bytes", (unsigned long long) pol_bytes, (unsigned long long) target_bytes);
                return 4;
            }
        }
        if (!amp::atomic_replace_file(tmp_pol_p, fs::path(out_path), &rerr)) {
            fs::remove(tmp_pol_p, ec);
            fprintf(stderr, "ERROR: failed renaming polished output: %s\n", rerr.c_str());
            return 5;
        }
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        printf("[llama-amp-quantize] POLISH-ONLY DONE in %.1f s | applied=%d | %.2f GiB -> %s\n",
               elapsed, ksum.applied ? 1 : 0, (double) q_sz / (1024.0 * 1024.0 * 1024.0), out_path.c_str());
        return 0;
    }

    // 1. Fingerprint input GGUF (+ external --ple if provided) and open GGUF header metadata.
    std::array<uint8_t, 32> model_sha{}, ple_sha{};
    uint64_t model_file_size = 0, ple_file_size = 0;
    if (!amp::compute_model_source_fingerprint(model_path, ple_path, model_sha, model_file_size, ple_sha, ple_file_size)) {
        fprintf(stderr, "ERROR: cannot read/fingerprint input GGUF '%s'%s\n",
                model_path.c_str(), ple_path.empty() ? "" : (" or --ple '" + ple_path + "'").c_str());
        return 2;
    }
    const std::string fp_hex = amp::Sha256::to_hex(model_sha).substr(0, 16);

    struct ggml_context * ggml_in = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&ggml_in };
    struct gguf_context * gf_in = gguf_init_from_file(model_path.c_str(), gp);
    if (!gf_in || !ggml_in) {
        fprintf(stderr, "ERROR: failed to open input GGUF '%s'\n", model_path.c_str());
        if (gf_in) gguf_free(gf_in);
        if (ggml_in) ggml_free(ggml_in);
        return 2;
    }
    auto cleanup_in = [&]() {
        if (gf_in) gguf_free(gf_in);
        if (ggml_in) ggml_free(ggml_in);
    };

    amp::AmpGgufShardMap shard_map;
    const int64_t split_no = read_gguf_kv_i64(gf_in, "split.no", 0);
    const int64_t split_count = read_gguf_kv_i64(gf_in, "split.count", 1);
    const int64_t split_tensors = read_gguf_kv_i64(gf_in, "split.tensors.count", gguf_get_n_tensors(gf_in));
    if (split_count > 1 || split_tensors > gguf_get_n_tensors(gf_in)) {
        if (split_no != 0 || split_count < 2 || split_count > 1024) {
            fprintf(stderr, "ERROR: invalid multi-shard GGUF entry '%s' (split.no=%lld, split.count=%lld); pass shard 00001-of-%05lld\n",
                    model_path.c_str(), (long long) split_no, (long long) split_count, (long long) std::max<int64_t>(1, split_count));
            cleanup_in();
            return 2;
        }
        std::vector<char> pbuf(model_path.size() + 64, '\0');
        const int plen = llama_split_prefix(pbuf.data(), pbuf.size(), model_path.c_str(), (int32_t) split_no, (int32_t) split_count);
        if (plen <= 0) {
            fprintf(stderr, "ERROR: cannot parse split GGUF prefix from '%s'\n", model_path.c_str());
            cleanup_in();
            return 2;
        }
        const std::string split_prefix(pbuf.data(), (size_t) plen);
        std::vector<struct gguf_context *> gfs((size_t) split_count, nullptr);
        std::vector<struct ggml_context *> ctxs((size_t) split_count, nullptr);
        auto free_shards = [&]() {
            for (size_t s = 0; s < gfs.size(); ++s) {
                if (gfs[s]) gguf_free(gfs[s]);
                if (ctxs[s]) ggml_free(ctxs[s]);
            }
        };
        gfs[0] = gf_in;
        ctxs[0] = ggml_in;
        gf_in = nullptr;
        ggml_in = nullptr;
        shard_map.shard_paths.resize((size_t) split_count);
        shard_map.shard_paths[0] = model_path;
        std::error_code sz_ec;
        shard_map.total_file_bytes = (uint64_t) fs::file_size(fs::path(model_path), sz_ec);
        int64_t total_t = gguf_get_n_tensors(gfs[0]);
        for (int32_t s = 1; s < (int32_t) split_count; ++s) {
            std::vector<char> sbuf(split_prefix.size() + 64, '\0');
            const int slen = llama_split_path(sbuf.data(), sbuf.size(), split_prefix.c_str(), s, (int32_t) split_count);
            if (slen <= 0) {
                fprintf(stderr, "ERROR: cannot format split shard path %d/%lld\n", s + 1, (long long) split_count);
                free_shards();
                return 2;
            }
            const std::string sp(sbuf.data(), (size_t) slen);
            struct gguf_init_params gp_s = { /*no_alloc=*/true, /*ctx=*/&ctxs[(size_t) s] };
            gfs[(size_t) s] = gguf_init_from_file(sp.c_str(), gp_s);
            if (!gfs[(size_t) s] || !ctxs[(size_t) s]) {
                fprintf(stderr, "ERROR: failed to open split GGUF shard %d/%lld: '%s'\n", s + 1, (long long) split_count, sp.c_str());
                free_shards();
                return 2;
            }
            shard_map.shard_paths[(size_t) s] = sp;
            shard_map.total_file_bytes += (uint64_t) fs::file_size(fs::path(sp), sz_ec);
            total_t += gguf_get_n_tensors(gfs[(size_t) s]);
        }
        if (split_tensors > 0 && total_t != split_tensors) {
            fprintf(stderr, "ERROR: split GGUF tensor count mismatch (found %lld across %lld shards, expected %lld)\n",
                    (long long) total_t, (long long) split_count, (long long) split_tensors);
            free_shards();
            return 2;
        }
        struct ggml_init_params mip = { (size_t) (total_t + 32) * ggml_tensor_overhead(), nullptr, true };
        ggml_in = ggml_init(mip);
        gf_in = gguf_init_empty();
        if (!ggml_in || !gf_in) {
            fprintf(stderr, "ERROR: failed allocating merged metadata for %lld-shard split GGUF\n", (long long) split_count);
            free_shards();
            cleanup_in();
            return 2;
        }
        gguf_set_kv(gf_in, gfs[0]);
        gguf_remove_key(gf_in, "split.no");
        gguf_remove_key(gf_in, "split.count");
        gguf_remove_key(gf_in, "split.tensors.count");
        for (int32_t s = 0; s < (int32_t) split_count; ++s) {
            const uint64_t doff = (uint64_t) gguf_get_data_offset(gfs[(size_t) s]);
            const int64_t nt_s = gguf_get_n_tensors(gfs[(size_t) s]);
            for (int64_t ti = 0; ti < nt_s; ++ti) {
                const char * name = gguf_get_tensor_name(gfs[(size_t) s], ti);
                const ggml_tensor * st = ggml_get_tensor(ctxs[(size_t) s], name);
                if (!st) {
                    fprintf(stderr, "ERROR: missing tensor '%s' in shard %d\n", name ? name : "<null>", s + 1);
                    free_shards();
                    cleanup_in();
                    return 2;
                }
                ggml_tensor * dt = ggml_new_tensor(ggml_in, st->type, GGML_MAX_DIMS, st->ne);
                ggml_set_name(dt, name);
                gguf_add_tensor(gf_in, dt);
                shard_map.tensor_loc[name] = { s, doff + (uint64_t) gguf_get_tensor_offset(gfs[(size_t) s], ti) };
            }
        }
        free_shards();
        if (shard_map.total_file_bytes > 0) {
            model_file_size = shard_map.total_file_bytes;
        }
        printf("[llama-amp-quantize] Loaded %lld-shard split GGUF natively (%lld tensors, %.2f GiB total)\n",
               (long long) split_count, (long long) total_t, (double) model_file_size / 1073741824.0);
    } else {
        shard_map.shard_paths.push_back(model_path);
        shard_map.total_file_bytes = model_file_size;
        const uint64_t doff = (uint64_t) gguf_get_data_offset(gf_in);
        const int64_t nt_0 = gguf_get_n_tensors(gf_in);
        for (int64_t ti = 0; ti < nt_0; ++ti) {
            const char * name = gguf_get_tensor_name(gf_in, ti);
            shard_map.tensor_loc[name] = { 0, doff + (uint64_t) gguf_get_tensor_offset(gf_in, ti) };
        }
    }
    const int64_t n_in = gguf_get_n_tensors(gf_in);

    std::string arch = "unknown";
    {
        const int64_t kid = gguf_find_key(gf_in, "general.architecture");
        if (kid >= 0 && gguf_get_kv_type(gf_in, kid) == GGUF_TYPE_STRING) {
            arch = gguf_get_val_str(gf_in, kid);
        }
    }
    // local expert index -> original expert index for every per-expert calibration signal of the CURRENT tensor
    std::map<int, std::vector<int64_t>> expert_id_maps;
    if (!expert_id_map_path.empty()) {
        std::ifstream mf(expert_id_map_path);
        if (!mf) { fprintf(stderr, "ERROR: cannot read --expert-id-map '%s'\n", expert_id_map_path.c_str()); cleanup_in(); return 2; }
        std::string line;
        while (std::getline(mf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            std::string lay; ls >> lay;
            int key = -1;
            if (lay != "*") { char * endp = nullptr; const long lv = std::strtol(lay.c_str(), &endp, 10); if (endp == lay.c_str() || *endp) { fprintf(stderr, "ERROR: bad --expert-id-map line '%s'\n", line.c_str()); cleanup_in(); return 2; } key = (int) lv; }
            std::vector<int64_t> ids; long long v;
            while (ls >> v) ids.push_back((int64_t) v);
            if (ids.empty() || expert_id_maps.count(key)) { fprintf(stderr, "ERROR: --expert-id-map line for layer '%s' is empty or repeated\n", lay.c_str()); cleanup_in(); return 2; }
            expert_id_maps[key] = std::move(ids);
        }
        if (expert_id_maps.empty()) { fprintf(stderr, "ERROR: --expert-id-map '%s' has no lines\n", expert_id_map_path.c_str()); cleanup_in(); return 2; }
        printf("[llama-amp-quantize] --expert-id-map: %zu layer line(s); local experts are looked up in the calibration by ORIGINAL id\n", expert_id_maps.size());
        g_expert_map_canon = amp::amp_expert_map_canon(expert_id_maps);   // canonical contents: part of both shard config hashes
    }
    if (m5_active || m5_budget_only) {
        // the plan lays out ungated routed experts (ffn_up_exps + ffn_down_exps per layer, no gate)
        std::set<int32_t> up_l, gate_l;
        for (int64_t ti = 0; ti < gguf_get_n_tensors(gf_in); ++ti) {
            const std::string tn = gguf_get_tensor_name(gf_in, ti);
            int il = -1;
            if (std::sscanf(tn.c_str(), "blk.%d.", &il) != 1 || il < 0) continue;
            if (tn.find(".ffn_up_exps.") != std::string::npos) up_l.insert(il);
            if (tn.find(".ffn_gate_exps.") != std::string::npos || tn.find(".ffn_gate_up_exps.") != std::string::npos) gate_l.insert(il);
        }
        if (up_l.empty() || !gate_l.empty()) {
            fprintf(stderr, "ERROR: --m5-plan / --m5-budget-only need ungated routed experts (ffn_up_exps + ffn_down_exps, no gate); this model has %zu routed up layers and %zu gated layers\n",
                    up_l.size(), gate_l.size());
            cleanup_in();
            return 2;
        }
    }
    if (m5_active) {
        // the plan's expert count must be the model's: the runtime loader validates every perm against the model-wide count
        const std::string ec_name = arch + ".expert_count";
        const int64_t ec_key = gguf_find_key(gf_in, ec_name.c_str());
        if (ec_key < 0) {
            fprintf(stderr, "ERROR: the model has no '%s' metadata; cannot check the plan's expert count\n", ec_name.c_str());
            cleanup_in();
            return 2;
        }
        int64_t model_e = -1;
        switch (gguf_get_kv_type(gf_in, ec_key)) { // a scalar integer of any width; the getter aborts on a wrong type, so ask first
            case GGUF_TYPE_UINT8:  model_e = gguf_get_val_u8(gf_in, ec_key);  break;
            case GGUF_TYPE_INT8:   model_e = gguf_get_val_i8(gf_in, ec_key);  break;
            case GGUF_TYPE_UINT16: model_e = gguf_get_val_u16(gf_in, ec_key); break;
            case GGUF_TYPE_INT16:  model_e = gguf_get_val_i16(gf_in, ec_key); break;
            case GGUF_TYPE_UINT32: model_e = gguf_get_val_u32(gf_in, ec_key); break;
            case GGUF_TYPE_INT32:  model_e = gguf_get_val_i32(gf_in, ec_key); break;
            case GGUF_TYPE_UINT64: { const uint64_t v = gguf_get_val_u64(gf_in, ec_key); model_e = v > (uint64_t) INT64_MAX ? -1 : (int64_t) v; } break;
            case GGUF_TYPE_INT64:  model_e = gguf_get_val_i64(gf_in, ec_key); break;
            default: break;
        }
        if (model_e < 2 || model_e > 32767) {
            fprintf(stderr, "ERROR: '%s' is not a scalar integer in 2..32767 (type %d)\n", ec_name.c_str(), (int) gguf_get_kv_type(gf_in, ec_key));
            cleanup_in();
            return 2;
        }
        if (model_e != m5_shape.n_expert) {
            fprintf(stderr, "ERROR: --m5-plan has %lld experts per layer but the model says %s = %lld\n",
                    (long long) m5_shape.n_expert, ec_name.c_str(), (long long) model_e);
            cleanup_in();
            return 2;
        }
    }
    if (moe_bucket_split > 0.0 || moe_bucket_auto) {
        // any model with splittable 3D routed-expert tensors (E > 1); the runtime loader itself is probed once the tensors are known
        bool any_split = false;
        for (int64_t ti = 0; ti < gguf_get_n_tensors(gf_in) && !any_split; ++ti) {
            const std::string tn = gguf_get_tensor_name(gf_in, ti);
            const ggml_tensor * t = ggml_get_tensor(ggml_in, tn.c_str());
            std::string hn, cn, pn;
            any_split = t != nullptr && t->ne[2] > 1 && amp::amp_bucket_split_tensor_names(tn, hn, cn, pn);
        }
        if (!any_split) {
            fprintf(stderr, "ERROR: --moe-bucket-split / --moe-bucket-auto: '%s' has no splittable 3D routed-expert tensors (*_exps.weight with more than one expert); nothing would be split\n", model_path.c_str());
            cleanup_in();
            return 2;
        }
    }
    // Derive exact hybrid/GDN, per-layer head_count_kv, SWA, and MLA KV profile from GGUF metadata!
    const amp::AmpKvCacheProfile kv_prof = amp::amp_inspect_gguf_kv_profile(gf_in, target_ctx);
    const uint32_t n_layers  = kv_prof.n_layers_total;
    const uint32_t n_head_kv = kv_prof.n_head_kv_rep;
    const uint32_t head_dim  = kv_prof.key_dim;

    // Auto-default routed MoE models to moe4m (4M cal / 1M YAQA) unless user explicitly set --cal-tier, --cal-tokens, or --yaqa-tokens.
    bool is_routed_moe = read_gguf_kv_i64(gf_in, (arch + ".expert_count").c_str(), 0) > 0;
    if (!is_routed_moe) {
        for (int64_t ti = 0; ti < gguf_get_n_tensors(gf_in) && !is_routed_moe; ++ti) {
            const std::string tn = gguf_get_tensor_name(gf_in, ti);
            if (tn.find("_exps.") == std::string::npos) continue;
            const ggml_tensor * t = ggml_get_tensor(ggml_in, tn.c_str());
            if (t && ggml_n_dims(t) >= 3 && t->ne[2] > 1) {
                is_routed_moe = true;
            }
        }
    }
    if (is_routed_moe && !has_cal_tier && !has_cal_tokens && !has_yaqa_tokens) {
        cal_tier    = "moe4m";
        cal_tokens  = 4194304;
        yaqa_tokens = 1048576;
        printf("[llama-amp-quantize] Auto-selected MoE calibration tier 'moe4m' "
               "(cal_tokens=%lld, yaqa_tokens=%lld; override with --cal-tier standard, --cal-tokens <N>, or --yaqa-tokens <N>)\n",
               (long long) cal_tokens, (long long) yaqa_tokens);
    }

    // NEVER delete a user-supplied --work-dir! Isolate our managed subdir (<work>/<fp_hex>/shards)
    // and keep cached auto.ampcal unless --clean-cal is explicitly passed.
    const bool user_supplied_work_dir = !work_dir.empty();
    if (work_dir.empty() && !out_path.empty()) {
        work_dir = out_path + ".work";
    }
    amp::FileLock work_lock;
    fs::path model_work_dir;
    fs::path shard_dir;
    fs::path lock_path;
    if (!dry_run) {
        model_work_dir = fs::path(work_dir) / fp_hex;
        shard_dir      = model_work_dir / "shards";
        lock_path      = model_work_dir / (shard_worker_m > 0 ? ("amp_quant.worker" + std::to_string(shard_worker_r) + "of" + std::to_string(shard_worker_m) + ".lock") : std::string("amp_quant.lock"));   // workers share one work dir (disjoint shard names), each with its own lock; the assembling pass takes amp_quant.lock
        for (const auto & path : hess_down_full_paths) {
            std::error_code ec;
            const auto rel = fs::relative(path, model_work_dir, ec);
            if (!ec && !rel.empty() && *rel.begin() != "..") {
                fprintf(stderr, "ERROR: --hess-down-full must be outside the managed work directory '%s'\n", model_work_dir.string().c_str());
                cleanup_in();
                return 2;
            }
        }
        if (!m5_report_path.empty()) { // the managed work directory (auto.ampcal, auto.ampyaqa, shards, lock) is not a place for the report
            std::error_code e1, e2;
            const fs::path rp = fs::weakly_canonical(fs::path(m5_report_path), e1);
            const fs::path wd = fs::weakly_canonical(model_work_dir, e2);
            bool inside = false;
            if (!e1 && !e2) {
                const fs::path rel = rp.lexically_relative(wd);
                inside = !rel.empty() && *rel.begin() != "..";
            }
            if (inside || paths_alias(m5_report_path, lock_path.string())) {
                fprintf(stderr, "ERROR: --m5-report '%s' is inside the managed work directory '%s' (calibration, YAQA and shard files live there and are cleaned up)\n",
                        m5_report_path.c_str(), model_work_dir.string().c_str());
                return 2;
            }
        }
        if (!dump_plan_path.empty() &&
            (paths_alias(dump_plan_path, lock_path.string()) ||
             paths_alias(dump_plan_path, (model_work_dir / "auto.ampcal").string()) ||
             paths_alias(dump_plan_path, (model_work_dir / "auto.ampcal.cfg").string()) ||
             paths_alias(dump_plan_path, (model_work_dir / "self_gen.txt").string()) ||
             paths_alias(dump_plan_path, (model_work_dir / "auto.ampyaqa").string()) ||
             paths_alias(dump_plan_path, (model_work_dir / "auto.ampyaqa.cfg").string()))) {
            fprintf(stderr, "ERROR: --dump-plan '%s' cannot alias resolved work-dir calibration/cache files\n",
                    dump_plan_path.c_str());
            cleanup_in();
            return 2;
        }
        std::error_code ec;
        fs::create_directories(shard_dir, ec);
        if (!work_lock.try_lock(lock_path)) {
            fprintf(stderr, "ERROR: another llama-amp-quantize process holds lock on '%s'\n", model_work_dir.string().c_str());
            cleanup_in();
            return 2;
        }
    }

    // Several --cal shards (disjoint layer ranges of one calibration run): merge them once into the work dir so every
    // consumer (fixed-cal-B YAQA, encoders, polish) sees a full Hessian for every tensor. The merged file is keyed by
    // the shard paths, sizes and mtimes, so a rerun with the same shards reuses it.
    if (cal_paths.size() > 1) {
        const fs::path merge_dir = !model_work_dir.empty() ? model_work_dir
                                 : (work_dir.empty() ? fs::temp_directory_path() : fs::path(work_dir)) / fp_hex;
        if (!merge_cal_shards(cal_paths, merge_dir, cal_path)) {
            cleanup_in();
            return 2;
        }
    }

    // 2. Load or Auto-Run Calibration (.ampcal) — bind auto.ampcal reuse to exact cal options!
    amp::AmpCalReader cal_reader;
    bool have_cal = false;
    std::string final_cal_path = cal_path;
    fs::path auto_cal_path;
    fs::path auto_cal_cfg_path;
    if (!no_cal) {
        std::string eff_cal_path = cal_path;
        if (eff_cal_path.empty() && !dry_run) {
            auto_cal_path     = model_work_dir / "auto.ampcal";
            auto_cal_cfg_path = model_work_dir / "auto.ampcal.cfg";
            eff_cal_path      = auto_cal_path.string();

            amp::AmpCalOptions copts;
            copts.model_path              = model_path;
            copts.ple_path                = ple_path;
            copts.out_path                = eff_cal_path;
            copts.calib_text_path         = calib_file;
            copts.probe_text_path         = probe_file;
            copts.tmask                   = tmask;
            copts.n_tokens                = cal_tokens;
            copts.chunk_size              = cal_ub;
            copts.legacy_mix              = legacy_mix;
            copts.deep_frac               = deep_frac;
            copts.deep_ctx_len            = deep_ctx;
            copts.depth_sched             = depth_sched;
            copts.depth_win               = depth_win;
            copts.depth_probe             = depth_probe;
            copts.self_gen                = self_gen;
            copts.self_gen_tokens         = self_gen_toks;
            copts.self_gen_out_path       = (model_work_dir / "self_gen.txt").string();
            copts.self_gen_allow_reuse    = do_resume;
            copts.ckpt_auto_resume        = do_resume;
            copts.n_gpu_layers            = ngl;
            copts.vram_budget_gib         = vram_budget;
            copts.n_threads               = n_threads;
            copts.cpu_only                = cpu_only;
            copts.compact_cal             = compact_cal;
            copts.moe_pool_aligned        = moe_pool_aligned;
            copts.max_acc_ram_gib         = max_acc_ram;
            copts.run_probe               = cal_probe;
            copts.probe_metric            = probe_metric;
            copts.probe_raw_mean          = probe_raw_mean;
            {
                amp::AmpYaqaOptions tmp_yo;
                tmp_yo.flip_aware_cal       = flip_aware_cal;
                tmp_yo.flip_aware_force_off = flip_aware_force_off;
                tmp_yo.flip_sigma_cli_set   = flip_sigma_cli_set;
                tmp_yo.flip_nu_cli_set      = flip_nu_cli_set;
                tmp_yo.margin_gate          = flip_margin_gate;
                bool eff_fl = false;
                amp::AmpMarginGate eff_fg{};
                amp::amp_yaqa_effective_flip_cfg(tmp_yo, eff_fl, eff_fg);
                copts.compute_q_flip   = eff_fl;
                copts.flip_margin_gate = eff_fg;
            }
            copts.sampler_top_k           = sampler_top_k;
            copts.sampler_temp            = sampler_temp;
            copts.sampler_top_p           = sampler_top_p;
            copts.sampler_min_p           = sampler_min_p;
            copts.structural_token_weight = cal_struct_w;
            copts.high_entropy_weight     = cal_entropy_w;
            copts.high_entropy_nats       = cal_entropy_nats;
            copts.verbose                 = verbose;
            copts.allow_incomplete_routed_cal = allow_incomplete_routed_cal;
            copts.allow_degraded_cal      = allow_degraded_cal;
            copts.cal_all_outputs         = cal_all_outputs;
            copts.progress_cb             = progress_cb;

            const std::string want_cfg_hex = amp::amp_compute_cal_cache_hex(model_sha, copts);

            bool cfg_matches = false;
            if (!want_cfg_hex.empty() && do_resume && fs::exists(auto_cal_cfg_path)) {
                std::ifstream cifs(auto_cal_cfg_path, std::ios::binary);
                std::string got_hex;
                if (cifs && std::getline(cifs, got_hex)) {
                    while (!got_hex.empty() && (got_hex.back() == '\r' || got_hex.back() == '\n')) got_hex.pop_back();
                    cfg_matches = (got_hex == want_cfg_hex);
                }
            }

            std::string rerr;
            auto cal_ple_ok = [&]() {
                const bool eq = (cal_reader.meta().ple_sha256 == ple_sha && cal_reader.meta().ple_file_size == ple_file_size);
                return !ple_path.empty() ? eq : (cal_reader.version() < amp::AMPCAL_VERSION_V3 || eq);
            };
            const bool qflip_sidecar_ok = !(copts.compute_q_flip && copts.run_probe && copts.probe_tokens > 0) || fs::exists(eff_cal_path + ".qflip.tsv");
            if (!want_cfg_hex.empty() && do_resume && cfg_matches && qflip_sidecar_ok && fs::exists(auto_cal_path) && cal_reader.open(eff_cal_path, &rerr) &&
                cal_reader.meta().model_sha256 == model_sha && cal_reader.meta().model_file_size == model_file_size &&
                cal_ple_ok()) {
                printf("[llama-amp-quantize] Reusing existing calibration '%s' (%llu tokens, %zu probes)\n",
                       eff_cal_path.c_str(), (unsigned long long) cal_reader.meta().n_tokens_cal,
                       cal_reader.meta().probes.size());
                have_cal = true;
            } else {
                cal_reader.close();
                printf("[llama-amp-quantize] No matching --cal supplied; running automatic calibration into '%s'...\n", eff_cal_path.c_str());
                {
                    std::error_code ec;
                    fs::remove(auto_cal_cfg_path, ec);
                }
                const amp::AmpCalSummary csum = amp::amp_run_calibration(copts);
                if (!csum.ok) {
                    fprintf(stderr, "ERROR: auto-calibration failed: %s\n", csum.error_msg.c_str());
                    cleanup_in();
                    return 2;
                }
                if (!want_cfg_hex.empty()) {
                    const fs::path tmp_cfg = amp::make_unique_tmp_path(auto_cal_cfg_path);
                    std::ofstream cofs(tmp_cfg, std::ios::binary | std::ios::trunc);
                    if (cofs) {
                        cofs << want_cfg_hex << "\n";
                        cofs.flush();
                        const bool cfg_ok = cofs.good();
                        cofs.close();
                        if (cfg_ok) {
                            (void) amp::atomic_replace_file(tmp_cfg, auto_cal_cfg_path);
                        } else {
                            std::error_code ec;
                            fs::remove(tmp_cfg, ec);
                        }
                    }
                }
            }
        }
        if (!have_cal && !eff_cal_path.empty()) {
            std::string rerr;
            if (!cal_reader.open(eff_cal_path, &rerr)) {
                fprintf(stderr, "ERROR: failed opening calibration '%s': %s\n", eff_cal_path.c_str(), rerr.c_str());
                cleanup_in();
                return 2;
            }
            if (!allow_partial_cal &&
                (cal_reader.meta().model_sha256 != model_sha || cal_reader.meta().model_file_size != model_file_size)) {
                std::string xnote, xerr;
                if (!allow_cross_prec_cal) {
                    xerr = "cross-precision reuse needs explicit --allow-cross-precision-cal (the cal carries no content hash of the exact weights)";
                }
                if (!allow_cross_prec_cal || !amp::amp_cal_accepts_cross_precision(cal_reader.meta(), model_path, ple_path, &xnote, &xerr)) {
                    fprintf(stderr, "ERROR: calibration file '%s' was built for a different GGUF model (fingerprint mismatch: %s)\n",
                            eff_cal_path.c_str(), xerr.c_str());
                    cleanup_in();
                    return 2;
                }
                printf("[llama-amp-quantize] calibration '%s' accepted across precisions: %s\n", eff_cal_path.c_str(), xnote.c_str());
            }
            if (!allow_partial_cal &&
                (!ple_path.empty() || cal_reader.version() >= amp::AMPCAL_VERSION_V3) &&
                (cal_reader.meta().ple_sha256 != ple_sha || cal_reader.meta().ple_file_size != ple_file_size)) {
                fprintf(stderr, "ERROR: calibration file '%s' has a different external --ple fingerprint (recalibrate with current --ple)\n",
                        eff_cal_path.c_str());
                cleanup_in();
                return 2;
            }
            if (allow_partial_cal &&
                (cal_reader.meta().model_sha256 != model_sha || cal_reader.meta().model_file_size != model_file_size)) {
                printf("[llama-amp-quantize] --allow-partial-cal: matching '%s' by tensor name & shape on partial GGUF\n",
                       eff_cal_path.c_str());
            }
            have_cal = true;
        }
        if (have_cal && cal_reader.has_subset_groups()) {
            fprintf(stderr, "ERROR: --cal requires the main calibration. Pass HESSDOWN overlays via --hess-down-full\n");
            cleanup_in();
            return 2;
        }
        if (have_cal) {
            std::string derr;
            if (!amp::amp_check_degraded_cal(cal_reader.meta(), eff_cal_path, "calibration", allow_degraded_cal, &derr)) {
                fprintf(stderr, "ERROR: %s\n", derr.c_str());
                cleanup_in();
                return 2;
            }
        }
        final_cal_path = eff_cal_path;
    }

    // 2B. Optional Native C++/CUDA YAQA Kronecker Fisher Factor Collection (--yaqa)
    amp::AmpYaqaReader yaqa_reader;
    bool have_yaqa = false;
    uint64_t yaqa_tensors_used = 0; // tensors whose encode actually consumed a YAQA factor (also counts resumed shards)
    uint64_t yaqa_tensors_eligible = 0; // V3 tensors with a YAQA factor available
    uint64_t yaqa_tensors_resumed_used = 0;
    uint64_t yaqa_slices_eligible = 0; // fresh V3 slices with a YAQA factor available
    uint64_t yaqa_slices_diag_noop = 0; // fresh non-AITk slices where diag-A row_w was a no-op (no full A, no B)
    if (enable_yaqa && (!yaqa_path.empty() ? (have_cal || dry_run) : (have_cal && !dry_run))) {
        if (!yaqa_path.empty()) {
            // Explicit --yaqa-file always opens regardless of --no-resume (mirrors --cal).
            std::string yerr;
            if (!yaqa_reader.open(yaqa_path, &yerr)) {
                fprintf(stderr, "ERROR: failed opening --yaqa-file '%s': %s\n", yaqa_path.c_str(), yerr.c_str());
                cleanup_in();
                return 2;
            }
            if (yaqa_reader.model_sha256() != model_sha || yaqa_reader.model_file_size() != model_file_size) {
                if (!allow_partial_cal) {
                    fprintf(stderr, "ERROR: --yaqa-file '%s' was built for a different GGUF model (fingerprint mismatch)\n",
                            yaqa_path.c_str());
                    cleanup_in();
                    return 2;
                }
                // Same rule as --cal: a partial/per-layer mini-GGUF cut from the model the factors were built on.
                // Factors are looked up by tensor name; the shape check below each load still applies.
                printf("[llama-amp-quantize] --allow-partial-cal: matching --yaqa-file '%s' by tensor name on partial GGUF\n",
                       yaqa_path.c_str());
            }
            if (allow_partial_cal && (yaqa_reader.model_sha256() != model_sha || yaqa_reader.model_file_size() != model_file_size)) {
                printf("[llama-amp-quantize] --allow-partial-cal: matching --yaqa-file '%s' by tensor name & shape on partial GGUF\n",
                       yaqa_path.c_str());
            }
            if ((!ple_path.empty() || yaqa_reader.version() >= amp::AMPYAQ_VERSION_V4) &&
                (yaqa_reader.ple_sha256() != ple_sha || yaqa_reader.ple_file_size() != ple_file_size)) {
                fprintf(stderr, "ERROR: --yaqa-file '%s' has a different external --ple fingerprint (recollect with current --ple)\n",
                        yaqa_path.c_str());
                cleanup_in();
                return 2;
            }
            printf("[llama-amp-quantize] Loaded --yaqa-file '%s' (keep_cal_b=%s; note: --yaqa-gdn-grad applies only when generating .ampyaqa)\n",
                   yaqa_path.c_str(), yaqa_keep_cal_b ? "ON" : "OFF");
            have_yaqa = true;
        } else {
            const fs::path auto_yaqa_p     = yaqa_only_out.empty() ? (model_work_dir / "auto.ampyaqa") : fs::path(yaqa_only_out);
            const fs::path auto_yaqa_cfg_p = yaqa_only_out.empty() ? (model_work_dir / "auto.ampyaqa.cfg") : fs::path(yaqa_only_out + ".cfg");
            amp::AmpYaqaOptions yopts;
            yopts.model_path      = model_path;
            yopts.ple_path        = ple_path;
            yopts.cal_path        = final_cal_path;
            yopts.allow_cross_precision_cal = allow_cross_prec_cal;
            yopts.out_path        = auto_yaqa_p.string();
            yopts.calib_text_path = calib_file;
            if (depth_yaqa) yopts.depth_sched = depth_sched;
            yopts.tmask           = tmask;
            yopts.level           = yaqa_level;
            yopts.target          = yaqa_target;
            yopts.sampler_top_k   = sampler_top_k;
            yopts.sampler_temp    = sampler_temp;
            yopts.sampler_top_p   = sampler_top_p;
            yopts.sampler_min_p   = sampler_min_p;
            yopts.iters           = yaqa_iters;
            yopts.n_tokens        = yaqa_tokens;
            yopts.yaqa_draws      = yaqa_draws;
            yopts.include_moe_diag = yaqa_moe_diag;
            yopts.n_gpu_layers    = ngl;
            yopts.vram_budget_gib = vram_budget;
            yopts.max_acc_ram_gib = max_acc_ram;
            yopts.max_yaqa_m      = (yaqa_max_m > 0) ? yaqa_max_m : amp::amp_auto_max_yaqa_m(amp::get_available_host_ram_bytes());
            yopts.n_threads       = n_threads;
            yopts.cpu_only        = cpu_only;
            yopts.keep_cal_b      = yaqa_keep_cal_b;
            yopts.enable_gdn_grad = yaqa_gdn_grad;
            yopts.strict_tape     = strict_tape;
            yopts.spike_cap_mult  = yaqa_spike_cap;
            if (yaqa_spike_cap_set) yopts.tok_cap_mult = yaqa_spike_cap;
            yopts.sens_out_path   = yaqa_sens_out;
            yopts.auto_resume          = do_resume;
            yopts.ckpt_every_min       = yaqa_ckpt_every_min;
            yopts.flip_aware_cal       = flip_aware_cal;
            yopts.flip_aware_force_off = flip_aware_force_off;
            yopts.flip_sigma_cli_set   = flip_sigma_cli_set;
            yopts.flip_nu_cli_set      = flip_nu_cli_set;
            yopts.margin_gate          = flip_margin_gate;
            yopts.verbose              = verbose;
            yopts.progress_cb     = progress_cb;
            const std::string want_ycfg = amp::amp_compute_yaqa_cache_hex(model_sha, cal_reader.meta_toc_sha256(), yopts);

            bool ycfg_ok = false;
            if (!want_ycfg.empty() && do_resume && fs::exists(auto_yaqa_cfg_p)) {
                std::ifstream cifs(auto_yaqa_cfg_p, std::ios::binary);
                std::string got_hex;
                if (cifs && std::getline(cifs, got_hex)) {
                    while (!got_hex.empty() && (got_hex.back() == '\r' || got_hex.back() == '\n')) got_hex.pop_back();
                    ycfg_ok = (got_hex == want_ycfg);
                }
            }

            std::string yerr;
            auto yple_ok = [&]() {
                const bool eq = (yaqa_reader.ple_sha256() == ple_sha && yaqa_reader.ple_file_size() == ple_file_size);
                return !ple_path.empty() ? eq : (yaqa_reader.version() < amp::AMPYAQ_VERSION_V5 || eq);
            };
            if (!want_ycfg.empty() && do_resume && ycfg_ok && fs::exists(auto_yaqa_p) && yaqa_reader.open(auto_yaqa_p.string(), &yerr) &&
                yaqa_reader.model_sha256() == model_sha && yaqa_reader.model_file_size() == model_file_size &&
                yple_ok()) {
                printf("[llama-amp-quantize] Reusing existing YAQA Kronecker Fisher '%s'\n", auto_yaqa_p.string().c_str());
                have_yaqa = true;
            } else {
                {
                    std::error_code ec;
                    fs::remove(auto_yaqa_cfg_p, ec);
                }
                const amp::AmpYaqaSummary ysum = amp::amp_run_yaqa_collection(yopts);
                if (!ysum.ok) {
                    fprintf(stderr, "ERROR: YAQA Kronecker Fisher collection failed: %s\n", ysum.error_msg.c_str());
                    cleanup_in();
                    return 2;
                }
                if (!yaqa_reader.open(auto_yaqa_p.string(), &yerr)) {
                    fprintf(stderr, "ERROR: failed opening generated YAQA file '%s': %s\n", auto_yaqa_p.string().c_str(), yerr.c_str());
                    cleanup_in();
                    return 2;
                }
                const fs::path tmp_ycfg = amp::make_unique_tmp_path(auto_yaqa_cfg_p);
                std::ofstream cofs(tmp_ycfg, std::ios::binary | std::ios::trunc);
                if (cofs) {
                    cofs << want_ycfg << "\n";
                    cofs.flush();
                    const bool okc = cofs.good();
                    cofs.close();
                    if (okc) (void) amp::atomic_replace_file(tmp_ycfg, auto_yaqa_cfg_p);
                    else { std::error_code ec; fs::remove(tmp_ycfg, ec); }
                }
                have_yaqa = true;
                printf("[llama-amp-quantize] YAQA Kronecker Fisher ready: %u tensors (%u full-A, %u diag-A, %u moe-diag-A, %u zero-grad, draws=%d, keep_cal_b=%s, gdn_grad=%s) in %.1f s\n",
                       ysum.n_tensors, ysum.n_full_a, ysum.n_diag_a, ysum.n_moe_diag_a, ysum.n_zero_grad,
                       yaqa_draws, yaqa_keep_cal_b ? "ON" : "OFF", yaqa_gdn_grad ? "ON" : "OFF", ysum.elapsed_sec);
            }
            if (!yaqa_only_out.empty()) {
                cleanup_in();
                return 0;
            }
        }
    }

    // 3. Build tensor inventory & run C++ MCKP mixed-precision allocator with all guardrails!
    std::unordered_map<std::string, amp::AmpTensorRecord> cal_topo_map;
    if (have_cal) {
        for (const auto & tr : cal_reader.meta().topology.tensors) {
            cal_topo_map[tr.name] = tr;
        }
    }

    std::vector<amp::AmpAllocTensorInfo> alloc_inputs;
    alloc_inputs.reserve((size_t) n_in);
    for (int64_t tid = 0; tid < n_in; ++tid) {
        const char * cname = gguf_get_tensor_name(gf_in, tid);
        const ggml_tensor * t = ggml_get_tensor(ggml_in, cname);
        amp::AmpAllocTensorInfo info;
        info.name       = cname;
        info.ne[0]      = t->ne[0];
        info.ne[1]      = t->ne[1];
        info.ne[2]      = t->ne[2];
        info.ne[3]      = t->ne[3];
        info.src_type   = t->type;
        info.src_nbytes = ggml_nbytes(t);
        info.layer_idx  = amp::amp_parse_layer_idx(info.name);
        info.is_moe_3d = (t->ne[2] > 1 && info.name.find("_exps") != std::string::npos);

        auto cit = cal_topo_map.find(info.name);
        if (cit != cal_topo_map.end() && t->ne[3] == 1) {
            info.role_flags = cit->second.role_flags |
                              (amp::amp_classify_tensor_role(info.name, t->ne[0], t->ne[1], t->ne[2]) & amp::AMP_ROLE_MOE_BOTTLENECK);
            if (cit->second.is_moe_3d != 0u) info.is_moe_3d = true;
            info.is_linear  = true;
        } else {
            info.role_flags = amp::amp_classify_tensor_role(info.name, t->ne[0], t->ne[1], t->ne[2]);
            if (t->ne[3] != 1) {
                info.is_linear = false; // 4D tensors always KEEP verbatim
            } else if (have_cal) {
                // When .ampcal topology is present, non-observed tensors stay KEEP except token_embd (GET_ROWS -> Q8_0).
                // With --always-on-ai8h or --quant-unobserved, non-observed 2D/3D weights (e.g. the MTP layer) are encoded too (no Hessian).
                info.observed  = false;
                const bool explicit_latent_pin =
                    (info.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK) != 0u && t->ne[1] > 1 && t->ne[2] == 1 &&
                    (latent_fmt == amp::AMP_LATENT_FMT_AI65NL || latent_fmt == amp::AMP_LATENT_FMT_AI8H ||
                     latent_fmt == amp::AMP_LATENT_FMT_BF16);
                info.is_linear = ((info.role_flags & amp::AMP_ROLE_EMBED) != 0u) ||
                                 explicit_latent_pin ||
                                 ((always_on_ai8h || quant_unobserved) && t->ne[1] > 1 &&
                                  info.name.find(".weight") != std::string::npos &&
                                  amp::amp_unobserved_encodable_name(info.name));
            } else {
                // Fallback eligibility when --dry-run / --no-cal (any 2D/3D .weight that isn't 1D/conv)
                info.is_linear = (t->ne[1] > 1 && info.name.find(".weight") != std::string::npos);
            }
        }
        alloc_inputs.push_back(std::move(info));
    }

    // [M5] Routed experts under --m5-plan are laid out by the per-expert plan, not by the MCKP ladder.
    // Each ffn_{up,down}_exps tensor is fixed at the exact padded bytes of its hot + cold buckets (+ perm + repack scales).
    auto m5_expert_kind = [](const std::string & n) -> int { // 1 up, 2 down, -1 gate / gate_up, 0 other
        if (n.find(".ffn_up_exps.weight")   != std::string::npos) return 1;
        if (n.find(".ffn_down_exps.weight") != std::string::npos) return 2;
        if (n.find(".ffn_gate_exps.weight") != std::string::npos || n.find(".ffn_gate_up_exps.weight") != std::string::npos) return -1;
        return 0;
    };
    // trunk-only evidence vs a file that also holds MTP routed experts: hard error unless the named flag keeps them native.
    // Applies under --m5-plan and whenever the MTP routed experts are native MXFP4 (their calibration evidence is trunk-only).
    std::unordered_set<std::string> m5_mtp_native;
    uint32_t n_nextn_g = 0;
    {
        const int64_t nid_g = gguf_find_key(gf_in, (arch + ".nextn_predict_layers").c_str());
        if (nid_g >= 0) {
            const gguf_type nt = gguf_get_kv_type(gf_in, nid_g);
            if (nt == GGUF_TYPE_UINT32) n_nextn_g = gguf_get_val_u32(gf_in, nid_g);
            else if (nt == GGUF_TYPE_INT32 && gguf_get_val_i32(gf_in, nid_g) > 0) n_nextn_g = (uint32_t) gguf_get_val_i32(gf_in, nid_g);
        }
    }
    std::vector<std::string> mtp_ex;
    {
        std::vector<std::pair<std::string, int32_t>> nm;
        for (const auto & info : alloc_inputs) nm.emplace_back(info.name, (int32_t) info.layer_idx);
        mtp_ex = amp::amp_mtp_routed_expert_tensors(nm, n_layers, n_nextn_g);
    }
    bool mtp_ex_native_fp4 = false;
    for (const auto & info : alloc_inputs) {
        if (info.src_type == GGML_TYPE_MXFP4 && std::find(mtp_ex.begin(), mtp_ex.end(), info.name) != mtp_ex.end()) mtp_ex_native_fp4 = true;
    }
    if (m5_active || mtp_ex_native_fp4) {
        if (!mtp_ex.empty()) {
            if (!mtp_experts_native) {
                fprintf(stderr, "ERROR: %s\n", amp::amp_mtp_mismatch_message(mtp_ex, n_layers, n_nextn_g).c_str());
                cleanup_in();
                return 2;
            }
            for (const auto & n : mtp_ex) m5_mtp_native.insert(n);
            fprintf(stderr, "[llama-amp-quantize] WARNING: --mtp-experts-native: %zu MTP routed-expert tensors are kept verbatim (native MXFP4, unobserved); the plan covers the trunk only\n", mtp_ex.size());
        }
        // kept verbatim in EVERY mode (also uniform --plan-file arms, and whatever --quant-unobserved says)
        for (auto & info : alloc_inputs) {
            if (!m5_mtp_native.count(info.name)) continue;
            if (info.src_type != GGML_TYPE_MXFP4) {
                fprintf(stderr, "ERROR: MTP expert tensor '%s' is %s, not MXFP4: --mtp-experts-native needs the native converter output\n", info.name.c_str(), ggml_type_name(info.src_type));
                cleanup_in();
                return 2;
            }
            info.is_linear = false;
            info.observed  = false;
        }
    } else if (mtp_experts_native) {
        fprintf(stderr, "ERROR: --mtp-experts-native only applies with --m5-plan or to native MXFP4 MTP routed experts (this model has %zu MTP routed-expert tensors, none MXFP4)\n", mtp_ex.size());
        cleanup_in();
        return 2;
    }
    if (m5_active) {
        // the plan must have been made from THIS model and THIS calibration (M5PLAN 2 records both fingerprints, and a body checksum)
        const std::string mhex = amp::Sha256::to_hex(model_sha);
        std::string why;
        if (m5_plan.version < 2) why = "it is an old unbound M5PLAN 1 file";
        else if (m5_plan.ev_model != mhex) why = "it was made from model fingerprint " + (m5_plan.ev_model.empty() ? std::string("none") : m5_plan.ev_model) + ", this model is " + mhex;
        else if (!have_cal) why = "it is bound to a calibration but no --cal is loaded here";
        else if (m5_plan.ev_cal != amp::Sha256::to_hex(cal_reader.meta_toc_sha256()))
            why = "it was made from calibration " + m5_plan.ev_cal + ", this one is " + amp::Sha256::to_hex(cal_reader.meta_toc_sha256());
        if (!why.empty()) {
            if (!allow_unbound_m5_plan) {
                fprintf(stderr, "ERROR: --m5-plan '%s' is not bound to this model/calibration: %s. Re-run llama-m5-plan with the current --cal (or pass --allow-unbound-m5-plan to accept it, loudly)\n", m5_plan_path.c_str(), why.c_str());
                cleanup_in();
                return 2;
            }
            printf("[llama-amp-quantize] WARNING: --allow-unbound-m5-plan: accepting a plan that is not bound to this model/calibration (%s)\n", why.c_str());
        } else {
            printf("[llama-amp-quantize] [M5] plan bound to this model %s and calibration %s (counts %s, err table %s, policy: %s)\n", mhex.substr(0, 12).c_str(),
                   m5_plan.ev_cal.substr(0, 12).c_str(), m5_plan.ev_counts.empty() ? "none" : m5_plan.ev_counts.substr(0, 12).c_str(),
                   m5_plan.ev_err.empty() ? "none" : m5_plan.ev_err.substr(0, 12).c_str(), m5_plan.ev_policy.c_str());
        }
    }
    if (m5_active) {
        const size_t m5_align = gguf_get_alignment(gf_in);
        size_t m5_seen = 0;
        for (auto & info : alloc_inputs) {
            if (info.layer_idx < 0 || info.ne[2] < 2 || info.name.find("_exps") == std::string::npos) continue;
            const int kind = m5_expert_kind(info.name);
            if (kind == 0) continue;
            if (m5_mtp_native.count(info.name)) {
                if (info.src_type != GGML_TYPE_MXFP4) {
                    fprintf(stderr, "ERROR: MTP expert tensor '%s' is %s, not MXFP4: --mtp-experts-native needs the native converter output\n", info.name.c_str(), ggml_type_name(info.src_type));
                    cleanup_in();
                    return 2;
                }
                info.is_linear = false; // kept verbatim
                continue;
            }
            if (kind < 0) {
                fprintf(stderr, "ERROR: '%s': --m5-plan lays out ungated routed experts (up + down only); a gate matrix means this is not the expected layout\n", info.name.c_str());
                cleanup_in();
                return 2;
            }
            const auto lit = m5_layer_pos.find(info.layer_idx);
            if (lit == m5_layer_pos.end()) {
                fprintf(stderr, "ERROR: '%s' has routed experts but --m5-plan has no entry for layer %d\n", info.name.c_str(), (int) info.layer_idx);
                cleanup_in();
                return 2;
            }
            const amp::AmpM5LayerPlan & lp = m5_plan.layers[lit->second];
            const int64_t want_k = (kind == 1) ? m5_shape.latent : m5_shape.ff;
            const int64_t want_m = (kind == 1) ? m5_shape.ff     : m5_shape.latent;
            if (info.ne[0] != want_k || info.ne[1] != want_m || info.ne[2] != lp.n_expert || info.ne[3] != 1) {
                fprintf(stderr, "ERROR: '%s' is [%lld x %lld x %lld] but the plan says [%lld x %lld x %lld]\n", info.name.c_str(),
                        (long long) info.ne[0], (long long) info.ne[1], (long long) info.ne[2],
                        (long long) want_k, (long long) want_m, (long long) lp.n_expert);
                cleanup_in();
                return 2;
            }
            if ((m5_hot.native || m5_hot.repack || m5_cold.native || m5_cold.repack) && info.src_type != GGML_TYPE_MXFP4) {
                fprintf(stderr, "ERROR: '%s' is %s but a native/NVFP4 tier needs MXFP4 source experts (use the native converter output, never a re-encoded file)\n",
                        info.name.c_str(), ggml_type_name(info.src_type));
                cleanup_in();
                return 2;
            }
            const ggml_type th = (kind == 1) ? m5_hot.t_up  : m5_hot.t_down;
            const ggml_type tc = (kind == 1) ? m5_cold.t_up : m5_cold.t_down;
            uint64_t ext = (uint64_t) GGML_PAD(amp::amp_exact_tensor_nbytes(th, info.ne[0], info.ne[1], lp.n_hot),  m5_align) +
                           (uint64_t) GGML_PAD(amp::amp_exact_tensor_nbytes(tc, info.ne[0], info.ne[1], lp.n_cold), m5_align);
            if (kind == 1) ext += (uint64_t) GGML_PAD((size_t) lp.n_expert * sizeof(uint16_t), m5_align);
            if (m5_hot.repack)  ext += (uint64_t) GGML_PAD((size_t) lp.n_hot  * sizeof(float), m5_align);
            if (m5_cold.repack) ext += (uint64_t) GGML_PAD((size_t) lp.n_cold * sizeof(float), m5_align);
            info.external_fixed_bytes = ext;
            info.is_linear            = true;
            ++m5_seen;
        }
        if (m5_seen != 2 * m5_plan.layers.size()) {
            fprintf(stderr, "ERROR: --m5-plan covers %zu layers but the model has %zu routed expert tensors (expected 2 per layer: up and down)\n",
                    m5_plan.layers.size(), m5_seen);
            cleanup_in();
            return 2;
        }
    }

    // A --plan-file that names routed-expert tensors (the all-one-tier control arm) fixes those tensors BEFORE the allocator runs, exactly like
    // --m5-plan does, so the remaining budget is spent on the non-expert tensors with the same protection policy as the split arms. Previously the allocator
    // optimised a complete allocation first and the plan-file replaced the experts afterwards (different floors, unused or missing bytes).
    auto amp_ieq = [](const char * x, const char * y) {
        while (*x && *y) { if (std::tolower((unsigned char) *x) != std::tolower((unsigned char) *y)) return false; ++x; ++y; }
        return *x == *y;
    };
    std::unordered_set<std::string> plan_pinned;
    bool ungated_routed = false;   // routed experts with up and down projections only (the expert-tier layout)
    {
        std::set<int32_t> up_l, gate_l;
        for (const auto & info : alloc_inputs) {
            if (info.layer_idx < 0 || info.ne[2] < 2) continue;
            const int kind = m5_expert_kind(info.name);
            if (kind == 1) up_l.insert(info.layer_idx);
            if (kind < 0)  gate_l.insert(info.layer_idx);
        }
        for (int32_t il : up_l) ungated_routed |= gate_l.count(il) == 0;
    }
    if (!plan_file_path.empty() && ungated_routed) {
        std::ifstream pre(plan_file_path);
        std::unordered_map<std::string, ggml_type> named;
        std::string pl;
        while (pre && std::getline(pre, pl)) {
            const size_t h = pl.find('#'); if (h != std::string::npos) pl.resize(h);
            std::istringstream ls(pl); std::string tn, ty;
            if (!(ls >> tn >> ty)) continue;
            ggml_type dt = GGML_TYPE_COUNT;
            for (int ti = 0; ti < (int) GGML_TYPE_COUNT && dt == GGML_TYPE_COUNT; ++ti) {
                const char * nm = ggml_type_name((ggml_type) ti);
                if (nm && amp_ieq(nm, ty.c_str())) dt = (ggml_type) ti;
            }
            if (dt != GGML_TYPE_COUNT) named[tn] = dt;
        }
        const size_t pf_align = gguf_get_alignment(gf_in);
        size_t n_routed = 0, n_named = 0;
        for (auto & info : alloc_inputs) {
            if (info.layer_idx < 0 || info.ne[2] < 2 || info.name.find("_exps") == std::string::npos || m5_expert_kind(info.name) <= 0) continue;
            if (m5_mtp_native.count(info.name)) {   // native MTP experts are outside the trunk inventory: never required, never overridable
                if (named.count(info.name)) {
                    fprintf(stderr, "ERROR: --plan-file names '%s', a native MTP expert tensor kept verbatim by --mtp-experts-native; a plan covers the trunk only\n", info.name.c_str());
                    cleanup_in();
                    return 2;
                }
                continue;
            }
            ++n_routed;
            const auto it = named.find(info.name);
            if (it == named.end()) continue;
            const size_t nb = amp::amp_exact_tensor_nbytes(it->second, info.ne[0], info.ne[1], info.ne[2]);
            if (nb == 0) continue; // the override loop below reports the incompatibility with the tensor name
            info.external_fixed_bytes = (uint64_t) GGML_PAD(nb, pf_align);
            info.is_linear = true;
            plan_pinned.insert(info.name);
            ++n_named;
        }
        if (n_named > 0 && n_named != n_routed) {
            fprintf(stderr, "ERROR: --plan-file names %zu of the %zu routed-expert tensors: the unnamed ones would keep an allocator-chosen format and the arms would differ in more than the expert tier. Name every routed-expert tensor (llama-m5-plan --uniform-plan-out and --dump-plan do)\n",
                    n_named, n_routed);
            cleanup_in();
            return 2;
        }
        if (n_named > 0) printf("[llama-amp-quantize] --plan-file pins %zu routed-expert tensors before the allocation (their bytes come off the budget first)\n", n_named);
    }

    if ((moe_bucket_split > 0.0 || moe_bucket_auto) && !m5_active) {
        std::set<int32_t> split_layers;
        for (const auto & info : alloc_inputs) {
            std::string hn, cn, pn;
            if (info.is_moe_3d && info.layer_idx >= 0 && info.ne[2] >= 2 && info.observed && (info.role_flags & amp::AMP_ROLE_MTP) == 0u &&
                amp::amp_bucket_split_tensor_names(info.name, hn, cn, pn)) split_layers.insert(info.layer_idx);
        }
        const int rt = amp_probe_bucket_runtime(gf_in, ggml_in, model_path, ple_path, split_layers);
        if (rt == 0) {
            fprintf(stderr, "ERROR: --moe-bucket-split / --moe-bucket-auto: the runtime loader for arch '%s' does not accept hot/cold expert banks (the unchanged model loads, the split layout does not)\n", arch.c_str());
            cleanup_in();
            return 2;
        }
        if (rt < 0) fprintf(stderr, "WARNING: could not check that the runtime loads hot/cold expert banks for arch '%s'; the split goes ahead as requested\n", arch.c_str());
    }

    amp::AmpAllocOptions aopts;
    aopts.keep_structural_full = keep_structural_full;
    {   // a layer that owns ssm_* tensors and separate attn_q / attn_k / attn_v carries its linear-attention mixer as attn_*
        std::set<int32_t> ssm_l, qkv_l;
        for (const auto & info : alloc_inputs) {
            if (info.layer_idx < 0) continue;
            if (info.name.find(".ssm_") != std::string::npos) ssm_l.insert(info.layer_idx);
            if (info.name.find(".attn_q.") != std::string::npos || info.name.find(".attn_k.") != std::string::npos ||
                info.name.find(".attn_v.") != std::string::npos) qkv_l.insert(info.layer_idx);
        }
        for (int32_t il : ssm_l) aopts.m5_ssm_attn_mixer |= (qkv_l.count(il) != 0);
    }
    {   // the 16 MiB header reserve is only a floor: the real input metadata plus the descriptors a split adds must fit
        uint64_t n_new_desc = 0;
        if (m5_active || m5_budget_only || moe_bucket_split > 0.0 || moe_bucket_auto || (use_global_alloc && max_expert_codes != 1 && plan_file_path.empty())) {
            for (const auto & info : alloc_inputs) if (info.layer_idx >= 0 && info.ne[2] >= 2 && info.name.find("_exps") != std::string::npos && !m5_mtp_native.count(info.name)) n_new_desc += 3;   // hot + cold + share of the perm
        }
        if (enable_hilo) n_new_desc += 2u * (uint64_t) alloc_inputs.size();   // a HiLo split stores .lo and .row_perm beside .hi
        const uint64_t n_desc_all = (uint64_t) gguf_get_n_tensors(gf_in) + n_new_desc;   // every tensor's data starts 32-byte aligned
        const uint64_t in_meta_bytes = std::max<uint64_t>((uint64_t) gguf_get_data_offset(gf_in), (uint64_t) gguf_get_meta_size(gf_in));
        aopts.header_reserve_bytes = std::max<uint64_t>(16ULL * 1024ULL * 1024ULL, in_meta_bytes + n_new_desc * 192ULL + n_desc_all * 32ULL);
        if (aopts.header_reserve_bytes > 16ULL * 1024ULL * 1024ULL) printf("[llama-amp-quantize] header reserve raised to %llu B (input metadata %llu B + %llu new tensor descriptors)\n",
            (unsigned long long) aopts.header_reserve_bytes, (unsigned long long) in_meta_bytes, (unsigned long long) n_new_desc);
    }
    aopts.target_bpw           = target_bpw;
    aopts.vram_target_mib      = vram_mib;
    aopts.target_ctx           = target_ctx;
    aopts.headed               = headed;
    aopts.embd_bf16            = (embd_fmt == "bf16");
    aopts.host_embd            = host_embd || (aopts.embd_bf16 && vram_mib >= 12 * 1024);
    aopts.embd_q8              = (embd_fmt != "keep");
    aopts.embd_q6k             = (embd_fmt == "q6_k");
    aopts.unpair_swiglu_hi     = unpair_swiglu_hi;
    aopts.preserve_native_fp4  = preserve_fp4;
    aopts.mckp_allow_passthrough_fp4 = mckp_passthrough_fp4;
    aopts.always_on_ai8h       = always_on_ai8h;
    aopts.experts_ai8h         = experts_ai8h;
    aopts.allow_ait3           = allow_ait3;
    aopts.allow_ait4v          = allow_ait4v;
    aopts.quant_unobserved     = quant_unobserved;
    aopts.protect_agentic      = protect_agentic;
    aopts.keep_routers_f32     = keep_routers_f32;
    aopts.keep_indexers_bf16   = keep_indexers_bf16;
    aopts.keep_hc_shexp_q8     = keep_hc_shexp_q8;
    aopts.pin_bottlenecks      = pin_bottlenecks;
    aopts.pin_shexp_bf16       = pin_shexp_bf16;
    aopts.pin_hc_bf16          = pin_hc_bf16;
    aopts.pin_head_ai8h        = pin_head_ai8h;
    aopts.pin_attn_tier        = pin_attn_tier;
    aopts.tensor_type_overrides = cli_tensor_types;
    aopts.protect_early_moe    = protect_early_moe;
    aopts.flip_lambda_90       = flip_lambda_90;
    aopts.flip_require_mode_a_rho = !allow_unverified_flip_lambda;
    {
        if (flip_lambda_90 > 0.0) {
            if (!have_yaqa || !yaqa_reader.has_flip_aware()) {
                fprintf(stderr, "ERROR: --flip-lambda=%.4g requires an AMPYAQ v6 file collected with --flip-aware-cal (none loaded)\n",
                        flip_lambda_90);
                cleanup_in();
                return 2;
            }
            // Populate per-layer Mode-A Q_flip vs Mode-B flip-trace Spearman guard when probe Q_flip data is available.
            std::string qf_src = flip_qflip_probes_path;
            if (qf_src.empty() && !final_cal_path.empty()) {
                if (fs::exists(final_cal_path + ".qflip.tsv")) {
                    qf_src = final_cal_path + ".qflip.tsv";
                } else if (fs::exists(final_cal_path + ".probes")) {
                    qf_src = final_cal_path + ".probes";
                }
            }
            if (!qf_src.empty()) {
                std::unordered_map<std::string, double> qf_map;
                std::string qerr;
                const auto * expect_qf_sha = have_cal ? &cal_reader.meta().model_sha256 : &model_sha;
                if (!amp::amp_cal_read_probe_qflip_file(qf_src, qf_map, &qerr, expect_qf_sha, &yaqa_reader.margin_gate())) {
                    if (!flip_qflip_probes_path.empty()) {
                        fprintf(stderr, "ERROR: failed reading --flip-qflip-probes '%s': %s\n", qf_src.c_str(), qerr.c_str());
                        cleanup_in();
                        return 2;
                    }
                    fprintf(stderr, "[llama-amp-quantize] WARNING: ignoring Q_flip sidecar '%s': %s\n", qf_src.c_str(), qerr.c_str());
                } else {
                    std::vector<amp::AmpDklEdge> ma_edges, mb_edges, ma_pp_edges, mb_pp_edges;
                    for (const auto & info : alloc_inputs) {
                        auto qit = qf_map.find(info.name);
                        const double rft = yaqa_reader.tensor_raw_flip_trace(info.name);
                        const double mw2 = yaqa_reader.tensor_mean_w2(info.name);
                        if (qit == qf_map.end() || !(rft > 0.0) || !std::isfinite(rft)) continue;
                        if (!(mw2 > 0.0) || !std::isfinite(mw2)) continue; // skip unitless entries rather than mixing scales
                        const double n_params = (double) info.ne[0] * (double) std::max<int64_t>(1, info.ne[1]) * (double) std::max<int64_t>(1, info.ne[2]);
                        const double scale_nw2 = n_params * mw2;
                        if (!(scale_nw2 > 0.0) || !std::isfinite(scale_nw2)) continue;
                        amp::AmpDklEdge ea, eb;
                        ea.unit_id = eb.unit_id = info.name;
                        ea.format_cur = eb.format_cur = "ait4v_u2_512";
                        ea.format_next = eb.format_next = "ait3v2";
                        ea.bytes_cur = eb.bytes_cur = 2;
                        ea.bytes_next = eb.bytes_next = 1;
                        ea.layer_idx = eb.layer_idx = info.layer_idx;
                        ea.delta_kl_by_domain[""] = qit->second;
                        eb.delta_kl_by_domain[""] = rft * scale_nw2;
                        ma_edges.push_back(ea);
                        mb_edges.push_back(eb);
                        // Also track size-normalized per-parameter diagnostic correlation (Q_flip / (N*mean_w2) vs raw_flip_trace).
                        ea.delta_kl_by_domain[""] = qit->second / scale_nw2;
                        eb.delta_kl_by_domain[""] = rft;
                        ma_pp_edges.push_back(std::move(ea));
                        mb_pp_edges.push_back(std::move(eb));
                    }
                    const auto fguard = amp::amp_dkl_gate_flip_lambda_by_mode_a(ma_edges, mb_edges, flip_lambda_90, 0.6, {}, 8u, 4);
                    const auto pp_diag = amp::amp_dkl_gate_flip_lambda_by_mode_a(ma_pp_edges, mb_pp_edges, flip_lambda_90, 0.6, {}, 8u, 4);
                    if (fguard.ok) {
                        size_t n_pooled = 0, n_pp_pass = 0;
                        for (const auto & kv : fguard.layer_spearman) {
                            aopts.flip_layer_rho[kv.first] = kv.second;
                            auto pit = fguard.layer_band_pooled.find(kv.first);
                            if (pit != fguard.layer_band_pooled.end() && pit->second) ++n_pooled;
                        }
                        if (pp_diag.ok) {
                            for (const auto & kv : pp_diag.layer_spearman) {
                                if (std::isfinite(kv.second) && kv.second >= 0.6) ++n_pp_pass;
                            }
                        }
                        printf("[llama-amp-quantize] Flip-aware Mode-A Q_flip Spearman guard (%s): %zu layer(s) checked (%zu band-pooled), %llu zeroed (< 0.6 or < 8 pairs) | size-normalized diag: %zu/%zu >= 0.6\n",
                               qf_src.c_str(), fguard.layer_spearman.size(), n_pooled, (unsigned long long) fguard.n_layers_zeroed,
                               n_pp_pass, pp_diag.layer_spearman.size());
                        for (const auto & w : fguard.warnings) {
                            fprintf(stderr, "[llama-amp-quantize] WARNING: %s\n", w.c_str());
                        }
                    }
                }
            }
            size_t n_passing_layers = 0;
            for (const auto & kv : aopts.flip_layer_rho) {
                if (std::isfinite(kv.second) && kv.second >= 0.6) ++n_passing_layers;
            }
            if (aopts.flip_require_mode_a_rho && n_passing_layers == 0) {
                fprintf(stderr, "ERROR: --flip-lambda=%.4g has 0 layers passing Mode-A Q_flip Spearman >= 0.6 verification "
                                "(checked=%zu, source='%s'); refusing to silently run KL-only. "
                                "Pass --flip-qflip-probes <cal.qflip.tsv> (produced by --compute-q-flip / --flip-aware-cal) "
                                "or --allow-unverified-flip-lambda only for controlled ablations\n",
                        flip_lambda_90, aopts.flip_layer_rho.size(), qf_src.empty() ? "<none>" : qf_src.c_str());
                cleanup_in();
                return 2;
            }
            if (allow_unverified_flip_lambda && n_passing_layers == 0) {
                fprintf(stderr, "[llama-amp-quantize] WARNING: --allow-unverified-flip-lambda active: applying flip_lambda=%.4g without passing Mode-A Q_flip Spearman guard (checked=%zu)\n",
                        flip_lambda_90, aopts.flip_layer_rho.size());
            }
        }
    }
    if (target_bytes > 0 && vram_mib > 0) {
        fprintf(stderr, "ERROR: --target-bytes and --target-vram are mutually exclusive\n");
        cleanup_in();
        return 2;
    }
    if (target_bytes > 0) aopts.target_total_bytes = target_bytes;
    aopts.n_layers_total       = n_layers;
    {
        uint32_t n_nextn = 0;
        const int64_t nid = gguf_find_key(gf_in, (arch + ".nextn_predict_layers").c_str());
        if (nid >= 0) {
            const gguf_type nt = gguf_get_kv_type(gf_in, nid);
            if (nt == GGUF_TYPE_UINT32) n_nextn = gguf_get_val_u32(gf_in, nid);
            else if (nt == GGUF_TYPE_INT32 && gguf_get_val_i32(gf_in, nid) > 0) n_nextn = (uint32_t) gguf_get_val_i32(gf_in, nid);
        }
        aopts.n_layers_trunk = (n_nextn > 0 && n_layers > n_nextn) ? (n_layers - n_nextn) : 0u;
    }
    aopts.n_layers_kv          = kv_prof.n_layers_kv;
    aopts.n_head_kv            = n_head_kv;
    aopts.head_dim             = head_dim;
    aopts.kv_cache_bytes_exact = kv_prof.kv_cache_bytes;
    aopts.moe_bucket_auto      = moe_bucket_auto;
    aopts.allow_positional_split = allow_unranked_experts;
    aopts.latent_fmt           = latent_fmt;
    aopts.arch                 = arch;
    aopts.allow_exp_formats    = allow_exp_formats;
    aopts.expert_cache_target  = expert_cache_target || m5_active || m5_budget_only || (vram_mib > 0 && vram_mib <= 16384u);
    aopts.allow_aif35_experts  = allow_aif35_experts;
    {
        std::string pol_err;
        auto is_aif35_t = [](ggml_type dt) { return dt == GGML_TYPE_AIF35_V3 || dt == GGML_TYPE_AIF35_V3_128; };
        if (moe_bucket_hot_override != GGML_TYPE_COUNT) {
            if (!amp::amp_fmt_is_allowed(moe_bucket_hot_override, arch, 0, allow_exp_formats, &pol_err)) {
                fprintf(stderr, "ERROR: --moe-bucket-hot-type: %s\n", pol_err.c_str());
                cleanup_in();
                return 2;
            }
            if (aopts.expert_cache_target && !aopts.allow_aif35_experts && is_aif35_t(moe_bucket_hot_override)) {
                fprintf(stderr, "ERROR: --moe-bucket-hot-type %s is guarded off routed MoE experts when expert caching is active; pass --allow-aif35-experts to override\n",
                        ggml_type_name(moe_bucket_hot_override));
                cleanup_in();
                return 2;
            }
        }
        if (moe_bucket_cold_override != GGML_TYPE_COUNT) {
            if (!amp::amp_fmt_is_allowed(moe_bucket_cold_override, arch, 0, allow_exp_formats, &pol_err)) {
                fprintf(stderr, "ERROR: --moe-bucket-cold-type: %s\n", pol_err.c_str());
                cleanup_in();
                return 2;
            }
            if (aopts.expert_cache_target && !aopts.allow_aif35_experts && is_aif35_t(moe_bucket_cold_override)) {
                fprintf(stderr, "ERROR: --moe-bucket-cold-type %s is guarded off routed MoE experts when expert caching is active; pass --allow-aif35-experts to override\n",
                        ggml_type_name(moe_bucket_cold_override));
                cleanup_in();
                return 2;
            }
        }
    }
    aopts.require_measured_probes = (have_cal && !m5_budget_only && !no_cal);
    aopts.allow_flat_sens      = allow_flat_sens;
    if (!alloc_sens_path.empty()) {
        std::string serr;
        if (!amp::amp_floor_load_sens(alloc_sens_path, aopts.sens_override, &serr)) {
            fprintf(stderr, "ERROR: --sens-file: %s\n", serr.c_str());
            cleanup_in();
            return 2;
        }
        printf("[llama-amp-quantize] Loaded %zu sensitivity override(s) from '%s' (applied to MCKP allocator + floor meter)\n",
               aopts.sens_override.size(), alloc_sens_path.c_str());
    }
    if (aopts.require_measured_probes && aopts.allow_flat_sens) {
        fprintf(stderr, "WARNING: *** --allow-flat-sens GIVEN *** missing/partial measured calibration probes will fall back to flat sensitivity\n");
    }
    {
        size_t n_bn = 0;
        for (const auto & info : alloc_inputs) {
            if ((info.role_flags & amp::AMP_ROLE_MOE_BOTTLENECK) != 0u) ++n_bn;
        }
        if (n_bn > 0) {
            printf("[llama-amp-quantize] shared MoE bottlenecks detected: %zu tensor(s), policy --latent-fmt=%s\n",
                   n_bn, latent_fmt_str.c_str());
        }
    }
    if (moe_bucket_auto) {
        std::set<int32_t> auto_moe_layers;
        for (const auto & info : alloc_inputs) {
            if (!info.is_moe_3d || info.layer_idx < 0 || info.ne[2] < 2) continue;
            // Skip unobserved / MTP MoE layers (leave unsplit so valid calibrated models never abort on MTP).
            if (!info.observed || (info.role_flags & amp::AMP_ROLE_MTP) != 0u) continue;
            std::string hn, cn, pn;
            if (!amp::amp_bucket_split_tensor_names(info.name, hn, cn, pn)) continue;
            auto_moe_layers.insert(info.layer_idx);
            if (!have_cal || aopts.moe_layer_expert_scores.count(info.layer_idx) != 0) continue;
            const uint32_t gid = cal_reader.find_group_for_tensor(info.name);
            if (gid == UINT32_MAX) continue;
            amp::AmpHessGroupData hg;
            std::string herr;
            if (!cal_reader.load_hess_group_counts(gid, hg, &herr)) {
                fprintf(stderr, "ERROR: failed loading calibration counts for '%s' (group %u): %s\n",
                        info.name.c_str(), gid, herr.c_str());
                cleanup_in();
                return 2;
            }
            if (hg.n_experts == info.ne[2]) {
                const auto & pop_counts = !hg.raw_expert_counts.empty() ? hg.raw_expert_counts : hg.expert_counts;
                if ((int64_t) pop_counts.size() == info.ne[2]) {
                    std::vector<double> sc((size_t) info.ne[2], 0.0);
                    double sum_sc = 0.0;
                    for (int64_t e = 0; e < info.ne[2]; ++e) {
                        sc[(size_t) e] = (double) pop_counts[(size_t) e];
                        if (std::isfinite(sc[(size_t) e]) && sc[(size_t) e] > 0.0) sum_sc += sc[(size_t) e];
                    }
                    if (sum_sc > 0.0) {
                        // When AMPYAQ v6 flip traces and --flip-lambda > 0 are active, combine per-expert KL + flip risk
                        // via amp_dkl_compute_expert_role_costs (honoring the exact fail-closed Mode-A Spearman guard).
                        if (have_yaqa && yaqa_reader.has_flip_aware() && flip_lambda_90 > 0.0 &&
                            yaqa_reader.has_tensor(info.name)) {
                            auto rit = aopts.flip_layer_rho.find(info.layer_idx);
                            const bool has_finite_rho = (rit != aopts.flip_layer_rho.end() && std::isfinite(rit->second));
                            const bool allow_layer = has_finite_rho
                                ? (rit->second >= 0.6)
                                : !aopts.flip_require_mode_a_rho;
                            amp::AmpYaqaFactor yfac;
                            if (allow_layer && yaqa_reader.load_factor(info.name, yfac) &&
                                (int64_t) yfac.expert_margin_trace_f32.size() == info.ne[2] &&
                                yfac.raw_trace > 0.0 && yfac.raw_flip_trace > 0.0) {
                                amp::AmpDklExpertRoleInput er_in;
                                er_in.layer_idx      = info.layer_idx;
                                er_in.role           = (info.name.find("ffn_down") != std::string::npos) ? "down" : "up";
                                er_in.raw_trace      = yfac.raw_trace;
                                er_in.raw_flip_trace = yfac.raw_flip_trace;
                                er_in.lambda_90      = flip_lambda_90;
                                er_in.has_mode_a_flip_spearman = has_finite_rho;
                                er_in.mode_a_flip_spearman     = has_finite_rho ? rit->second : 1.0;
                                er_in.hits           = sc;
                                er_in.tr_h.assign((size_t) info.ne[2], 1.0);
                                if ((int64_t) yfac.expert_trace_f32.size() == info.ne[2]) {
                                    er_in.tr_a.assign(yfac.expert_trace_f32.begin(), yfac.expert_trace_f32.end());
                                }
                                er_in.tr_flip.assign(yfac.expert_margin_trace_f32.begin(), yfac.expert_margin_trace_f32.end());
                                const auto er_cost = amp::amp_dkl_compute_expert_role_costs(er_in);
                                if (er_cost.ok && er_cost.weights.size() == (size_t) info.ne[2]) {
                                    sc = er_cost.weights;
                                }
                            }
                        }
                        aopts.moe_layer_expert_scores[info.layer_idx] = std::move(sc);
                    }
                }
            }
        }
        size_t n_missing_scores = 0;
        int32_t first_missing = -1;
        for (int32_t l : auto_moe_layers) {
            if (aopts.moe_layer_expert_scores.count(l) == 0) {
                if (first_missing < 0) first_missing = l;
                ++n_missing_scores;
            }
        }
        // flat / all-zero / non-finite score vectors cannot rank experts either (our 74e583686 rule applied to the auto path too)
        for (int32_t l : auto_moe_layers) {
            auto sit = aopts.moe_layer_expert_scores.find(l);
            if (sit == aopts.moe_layer_expert_scores.end()) continue;
            std::string why;
            if (!amp::amp_expert_scores_rank(sit->second, (int64_t) sit->second.size(), &why)) {
                if (!allow_unranked_experts) {
                    fprintf(stderr, "ERROR: --moe-bucket-auto layer %d has no usable per-expert scores (%s). Refusing expert-ID order; only --allow-unranked-experts overrides (not --allow-unweighted).\n", l, why.c_str());
                    cleanup_in();
                    return 2;
                }
                fprintf(stderr, "WARNING: *** UNRANKED EXPERTS *** layer %d: %s; --allow-unranked-experts given\n", l, why.c_str());
            }
        }
        if (n_missing_scores > 0) {
            if (!allow_unranked_experts) {
                fprintf(stderr, "ERROR: --moe-bucket-auto requires per-expert calibration scores on all MoE layers; missing routed-expert counts on %zu/%zu layer(s) (first=blk.%d). Refusing silent fallback to raw expert ID order (recalibrate with routed experts; only --allow-unranked-experts overrides, --allow-unweighted does not).\n",
                        n_missing_scores, auto_moe_layers.size(), first_missing);
                cleanup_in();
                return 2;
            }
            fprintf(stderr, "WARNING: --moe-bucket-auto missing routed-expert scores on %zu/%zu layer(s) (first=blk.%d); proceeding with uniform fallback due to --allow-unranked-experts\n",
                    n_missing_scores, auto_moe_layers.size(), first_missing);
        }
    }

    if (vram_mib > 0) {
        printf("[llama-amp-quantize] KV profile (%u ctx): %u/%u attn layers (%u full, %u SWA, %u recurrent) -> %.2f GiB SJ-KVaRN 4/4\n",
               target_ctx, kv_prof.n_layers_kv, kv_prof.n_layers_total,
               kv_prof.n_layers_full_kv, kv_prof.n_layers_swa_kv, kv_prof.n_layers_recr,
               (double) kv_prof.kv_cache_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    if (m5_budget_only) {
        // The Nano budget is decided by the protected NON-expert tensors, not by the expert recipe: pin them at their
        // protection floors (6.5-bit always-used weights, q8_0 token_embd, source-precision routers/structural) and find how many
        // expert bytes are left. The largest uniform hot count per layer is found by running the real allocator (binary search),
        // so padding, perm and every floor are counted exactly as the encode will count them.
        amp::AmpM5Tier bh, bc; std::string berr;
        amp::AmpM5ExpertShape bs;
        std::set<int32_t> blayers;
        for (const auto & info : alloc_inputs) {
            if (m5_mtp_native.count(info.name)) continue;   // --mtp-experts-native: the MTP block is not planned; its native bytes stay fixed (counted below as non-expert fixed)
            if (info.layer_idx >= 0 && info.ne[2] >= 2 && info.name.find(".ffn_up_exps.weight") != std::string::npos) {
                if (blayers.empty()) { bs.latent = info.ne[0]; bs.ff = info.ne[1]; bs.n_expert = info.ne[2]; }
                blayers.insert(info.layer_idx);
            }
        }
        if (blayers.empty() || !amp::amp_m5_find_tier(m5_budget_hot, bh, &berr) || !amp::amp_m5_find_tier(m5_budget_cold, bc, &berr) ||
            !amp::amp_m5_validate_tier(bh, bs, &berr) || !amp::amp_m5_validate_tier(bc, bs, &berr)) {
            fprintf(stderr, "ERROR: --m5-budget-only: %s\n", blayers.empty() ? "no routed expert tensors found" : berr.c_str());
            cleanup_in();
            return 2;
        }
        if (!amp::amp_m5_check_tier_policy(bh, bs, arch, allow_exp_formats, allow_aif35_experts, &berr) ||
            !amp::amp_m5_check_tier_policy(bc, bs, arch, allow_exp_formats, allow_aif35_experts, &berr)) {
            fprintf(stderr, "ERROR: --m5-budget-only: %s\n", berr.c_str());
            cleanup_in();
            return 2;
        }
        {   // the search needs hot > cold > 0 bytes per expert: equal tiers divide by zero, reversed tiers underflow and break the monotonic search
            const uint64_t hb = amp::amp_m5_tier_expert_bytes(bh, bs), cb = amp::amp_m5_tier_expert_bytes(bc, bs);
            if (!(cb > 0 && hb > cb)) {
                fprintf(stderr, "ERROR: --m5-budget-only: the hot tier '%s' (%llu B/expert) must cost more than the cold tier '%s' (%llu B/expert), and both must be non-zero\n",
                        bh.name.c_str(), (unsigned long long) hb, bc.name.c_str(), (unsigned long long) cb);
                cleanup_in();
                return 2;
            }
        }
        const size_t b_align = gguf_get_alignment(gf_in);
        const int64_t b_step = 32, b_E = bs.n_expert, b_max_steps = (b_E - 32) / b_step;
        auto b_apply = [&](int64_t n_hot) {
            for (auto & info : alloc_inputs) {
                const int kind = m5_expert_kind(info.name);
                if (info.layer_idx < 0 || info.ne[2] < 2 || kind <= 0 || m5_mtp_native.count(info.name)) continue;   // MTP native experts stay fixed KEEP bytes
                const ggml_type th = (kind == 1) ? bh.t_up : bh.t_down, tc = (kind == 1) ? bc.t_up : bc.t_down;
                uint64_t ext = (uint64_t) GGML_PAD(amp::amp_exact_tensor_nbytes(th, info.ne[0], info.ne[1], n_hot), b_align) +
                               (uint64_t) GGML_PAD(amp::amp_exact_tensor_nbytes(tc, info.ne[0], info.ne[1], b_E - n_hot), b_align);
                if (kind == 1) ext += (uint64_t) GGML_PAD((size_t) b_E * sizeof(uint16_t), b_align);
                if (bh.repack) ext += (uint64_t) GGML_PAD((size_t) n_hot * sizeof(float), b_align);
                if (bc.repack) ext += (uint64_t) GGML_PAD((size_t) (b_E - n_hot) * sizeof(float), b_align);
                info.external_fixed_bytes = ext;
                info.is_linear = true;
            }
        };
        const double GiB = 1024.0 * 1024.0 * 1024.0;
        // Non-expert protection floors can step down as residual est_target_bpw drops with larger
        // external_fixed_bytes, making feasibility non-monotonic across discrete BPW thresholds (5.2/4.5/4.0/3.8/3.7/3.2/3.0).
        // Scan downward for b_max_steps <= 256 (exact global max up to E=8,192 experts, stopping at the first
        // feasible step!), or compute exact BPW-threshold transition intervals and binary-search each monotonic
        // interval from highest mid down when b_max_steps > 256.
        auto eval_m5_step = [&](int64_t mid) -> amp::AmpAllocResult {
            b_apply(mid * b_step);
            return amp::amp_allocate_mixed_precision(
                alloc_inputs, have_cal ? &cal_reader.meta().topology : nullptr,
                have_cal ? &cal_reader.meta().probes : nullptr, aopts, have_yaqa ? &yaqa_reader : nullptr);
        };
        int64_t best = 0;
        amp::AmpAllocResult best_res;
        if (b_max_steps <= 256) {
            for (int64_t mid = b_max_steps; mid >= 1; --mid) {
                amp::AmpAllocResult cand_res = eval_m5_step(mid);
                if (cand_res.ok) { best = mid; best_res = std::move(cand_res); break; }
            }
        } else {
            // Compute exact step indices where residual est_target_bpw crosses each discrete protection threshold.
            const uint64_t hdr_est = std::max<uint64_t>(16ULL * 1024ULL * 1024ULL, aopts.header_reserve_bytes);
            std::vector<int64_t> cuts = { 1, b_max_steps };
            b_apply(b_step);
            const uint64_t ext_1 = [&]() {
                uint64_t s = 0; for (const auto & info : alloc_inputs) s += info.external_fixed_bytes; return s;
            }();
            b_apply(2 * b_step);
            const uint64_t ext_2 = [&]() {
                uint64_t s = 0; for (const auto & info : alloc_inputs) s += info.external_fixed_bytes; return s;
            }();
            const double d_ext_per_step = (ext_2 > ext_1) ? (double) (ext_2 - ext_1) : 1.0;
            const amp::AmpAllocResult probe1 = eval_m5_step(1);
            const double nonexp_fixed_est = (double) (probe1.fixed_bytes >= probe1.external_fixed_bytes
                ? (probe1.fixed_bytes - probe1.external_fixed_bytes) : 0u);
            const double alloc_params_est = probe1.alloc_param_count;
            if (alloc_params_est > 0.0 && d_ext_per_step > 0.0 && target_bytes > hdr_est) {
                const double base_avail = (double) (target_bytes - hdr_est) - nonexp_fixed_est - (double) ext_1;
                for (double thr_bpw : { 5.2, 4.5, 4.0, 3.8, 3.7, 3.2, 3.0 }) {
                    const double need_alloc_b = alloc_params_est * thr_bpw / 8.0;
                    const double step_f = 1.0 + (base_avail - need_alloc_b) / d_ext_per_step;
                    if (std::isfinite(step_f)) {
                        const int64_t s0 = (int64_t) std::floor(step_f);
                        for (int64_t off = -4; off <= 4; ++off) {
                            const int64_t c = std::clamp<int64_t>(s0 + off, 1, b_max_steps);
                            cuts.push_back(c);
                        }
                    }
                }
            }
            std::sort(cuts.begin(), cuts.end());
            cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
            for (size_t ci = cuts.size(); ci > 0 && best == 0; --ci) {
                const int64_t hi_s = cuts[ci - 1];
                // Explicitly evaluate every transition endpoint (including b_max_steps) before searching the
                // monotonic open interior (cuts[ci-2], hi_s), so an upper-endpoint jump (FAIL -> PASS) is never missed!
                {
                    amp::AmpAllocResult hi_res = eval_m5_step(hi_s);
                    if (hi_res.ok) {
                        best = hi_s;
                        best_res = std::move(hi_res);
                        break;
                    }
                }
                if (ci < 2) break;
                const int64_t lo_s = cuts[ci - 2] + 1;
                int64_t lo = lo_s, hi = hi_s - 1;
                while (lo <= hi) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    amp::AmpAllocResult cand_res = eval_m5_step(mid);
                    if (cand_res.ok) {
                        if (mid > best) { best = mid; best_res = std::move(cand_res); }
                        lo = mid + 1;
                    } else {
                        hi = mid - 1;
                    }
                }
            }
        }
        printf("[llama-amp-quantize] M5 budget: target %.3f GiB (%llu B), hot=%s cold=%s, %zu MoE layers x %lld experts\n", (double) target_bytes / GiB,
               (unsigned long long) target_bytes, bh.name.c_str(), bc.name.c_str(), blayers.size(), (long long) b_E);
        if (best == 0) {
            amp::AmpAllocResult r1 = eval_m5_step(1);
            fprintf(stderr, "ERROR: INFEASIBLE: with the protected non-expert tensors pinned, not even %lld hot experts per layer fit: %s\n",
                    (long long) b_step, r1.error_msg.c_str());
            cleanup_in();
            return 2;
        }
        // Revalidate the chosen uniform ceiling plan cleanly before exporting.
        best_res = eval_m5_step(best);
        if (!best_res.ok) {
            fprintf(stderr, "ERROR: --m5-budget-only revalidation failed at %lld hot experts/layer: %s\n",
                    (long long) (best * b_step), best_res.error_msg.c_str());
            cleanup_in();
            return 2;
        }
        const uint64_t hdr = std::max<uint64_t>(16ULL * 1024ULL * 1024ULL, aopts.header_reserve_bytes);
        const uint64_t nonexp_fixed = best_res.fixed_bytes >= best_res.external_fixed_bytes
            ? (best_res.fixed_bytes - best_res.external_fixed_bytes) : 0u;
        const uint64_t used_floor = hdr + best_res.fixed_bytes + best_res.min_alloc_bytes;
        const uint64_t slack_bytes = (best_res.budget_bytes >= used_floor) ? (best_res.budget_bytes - used_floor) : 0u;
        const uint64_t exp_room_raw = best_res.external_fixed_bytes + slack_bytes;
        // the planner charges only the up/down payload bytes; the allocation also pays the permutation tensors, the NVFP4 scale tensors and the
        // alignment padding of every bucket tensor. Charge them here (exactly, at the uniform hot count the search settled on) so the exported allowance is payload-only.
        uint64_t payload_best = 0;
        for (size_t li = 0; li < blayers.size(); ++li)
            payload_best += (uint64_t) (best * b_step) * amp::amp_m5_tier_expert_bytes(bh, bs) + (uint64_t) (b_E - best * b_step) * amp::amp_m5_tier_expert_bytes(bc, bs);
        const uint64_t overhead_bytes = best_res.external_fixed_bytes > payload_best ? best_res.external_fixed_bytes - payload_best : 0;
        const uint64_t exp_room     = exp_room_raw > overhead_bytes ? exp_room_raw - overhead_bytes : 0;
        printf("[llama-amp-quantize] M5 budget: allocation overhead charged against the payload allowance: %llu B (permutations, scales, alignment padding); header reserve %llu B\n",
               (unsigned long long) overhead_bytes, (unsigned long long) hdr);
        const uint64_t cold_all     = (uint64_t) blayers.size() * (uint64_t) b_E * amp::amp_m5_tier_expert_bytes(bc, bs);
        const uint64_t d_bytes      = amp::amp_m5_tier_expert_bytes(bh, bs) - amp::amp_m5_tier_expert_bytes(bc, bs);
        // attainable at the planner's granularity: whole 32-expert steps (any layer may take any number of steps), capped by its minimum of 32 cold experts per layer
        const int64_t hot_raw       = std::min<int64_t>((int64_t) blayers.size() * (b_E - 32), exp_room > cold_all ? (int64_t) ((exp_room - cold_all) / d_bytes) : 0);
        const int64_t hot_total     = (hot_raw / b_step) * b_step;
        const int64_t hot_stepped   = (hot_total / ((int64_t) blayers.size() * b_step)) * ((int64_t) blayers.size() * b_step);
        printf("[llama-amp-quantize] M5 budget: non-expert fixed tensors %.3f GiB | allocatable non-expert tensors at their protection floors %.3f GiB | header %.3f GiB\n",
               (double) nonexp_fixed / GiB, (double) best_res.min_alloc_bytes / GiB, (double) hdr / GiB);
        printf("[llama-amp-quantize] M5 budget: EXPERT BYTES LEFT %.3f GiB (%llu B) = %.4f bits/expert weight | all-cold floor %.3f GiB | hot experts that fit: %lld (%.1f%% of %lld; %lld per layer on average; %lld at whole %lld-expert steps per layer)\n",
               (double) exp_room / GiB, (unsigned long long) exp_room,
               8.0 * (double) exp_room / (2.0 * (double) bs.latent * (double) bs.ff * (double) blayers.size() * (double) b_E),
               (double) cold_all / GiB, (long long) hot_total, 100.0 * (double) hot_total / ((double) blayers.size() * (double) b_E),
               (long long) b_E, (long long) (hot_total / (int64_t) blayers.size()), (long long) hot_stepped, (long long) b_step);
        printf("[llama-amp-quantize] M5 budget: pass --expert-bytes <= %llu to llama-m5-plan (or --budget-file %s)\n",
               (unsigned long long) exp_room, m5_budget_out.empty() ? "<this report>" : m5_budget_out.c_str());
        if (!m5_budget_out.empty()) {
            const fs::path tmp = amp::make_unique_tmp_path(fs::path(m5_budget_out));
            {
                std::ofstream o(tmp, std::ios::trunc);
                o << "M5BUDGET 1\ntarget_bytes " << target_bytes << "\nexpert_bytes_max " << exp_room << "\nnonexpert_fixed_bytes " << nonexp_fixed
                  << "\nnonexpert_floor_bytes " << best_res.min_alloc_bytes << "\nhot_total_max " << hot_total << "\nmoe_layers " << blayers.size()
                  << "\nn_expert " << b_E << "\nhot " << bh.name << "\ncold " << bc.name << "\n";
                if (!o) { fprintf(stderr, "ERROR: cannot write %s\n", tmp.string().c_str()); cleanup_in(); return 2; }
            }
            if (!amp::atomic_replace_file(tmp, fs::path(m5_budget_out))) { fprintf(stderr, "ERROR: cannot replace %s\n", m5_budget_out.c_str()); cleanup_in(); return 2; }
        }
        cleanup_in();
        return 0;
    }

    amp::AmpAllocResult alloc = amp::amp_allocate_mixed_precision(
        alloc_inputs,
        have_cal ? &cal_reader.meta().topology : nullptr,
        have_cal ? &cal_reader.meta().probes : nullptr,
        aopts,
        have_yaqa ? &yaqa_reader : nullptr);
    if (!alloc.ok) {
        fprintf(stderr, "ERROR: mixed-precision allocation failed: %s\n", alloc.error_msg.c_str());
        cleanup_in();
        return 2;
    }
    const bool any_pin_cli = pin_bottlenecks ||
        pin_shexp_bf16 == amp::AMP_PIN_ON || pin_hc_bf16 == amp::AMP_PIN_ON ||
        pin_head_ai8h == amp::AMP_PIN_ON  || pin_attn_tier == amp::AMP_PIN_ON;
    if (any_pin_cli || !alloc.bottleneck_pinned_tensors.empty()) {
        static const char * kTierNames[] = { "none", "10G", "12G", "16-24G", "32G+" };
        const char * tname = ((size_t) alloc.bottleneck_tier < 5u) ? kTierNames[(size_t) alloc.bottleneck_tier] : "?";
        printf("[llama-amp-quantize] Bottleneck pins (tier=%s): pinned %zu always-active tensor(s), auto-demotions=%zu\n",
               tname, alloc.bottleneck_pinned_tensors.size(), alloc.bottleneck_demotions.size());
    }
    if (plan_file_path.empty() && m5_plan_path.empty() && !alloc.explicit_budget && alloc.alloc_param_count > 0.0 &&
        alloc.budget_bytes >= alloc.fixed_bytes &&
        alloc.min_alloc_bytes > alloc.budget_bytes - alloc.fixed_bytes) {
        // --bpw (no byte budget): the protection floors alone exceed the requested rate, so every allocatable tensor
        // sits at its floor and the file comes out larger than asked. Say so instead of overshooting quietly.
        fprintf(stderr, "WARNING: --bpw %.3f is below what the protection floors allow on this model: the floors alone need %.3f bpw "
                        "on the %.0f allocatable weights, so the plan uses %.3f bpw (%.2f GiB vs %.2f GiB asked). Raise --bpw, or pass "
                        "--target-bytes to get a hard error with the per-group floor breakdown.\n",
                target_bpw, 8.0 * (double) alloc.min_alloc_bytes / alloc.alloc_param_count, alloc.alloc_param_count,
                alloc.effective_bpw, (double) alloc.total_bytes / 1073741824.0, (double) alloc.budget_bytes / 1073741824.0);
    }

    // [HILO] tensors written as <base>.hi / <base>.lo / <base>.row_perm; alloc.target_types holds their .hi type
    struct HiloPlan {
        ggml_type type_hi    = GGML_TYPE_COUNT;
        ggml_type type_lo    = GGML_TYPE_COUNT;
        int64_t   m_hi       = 0;
        bool      per_expert = false;
    };
    std::unordered_map<std::string, HiloPlan> hilo_plans;
    std::unordered_map<std::string, std::vector<double>> row_sens_by_tensor;
    if (!row_sens_file.empty()) {
        std::string rerr;
        if (!amp::amp_hilo_load_row_sens(row_sens_file, row_sens_by_tensor, &rerr)) {
            fprintf(stderr, "ERROR: --row-sens-file: %s\n", rerr.c_str());
            cleanup_in();
            return 2;
        }
    }
    std::unordered_map<std::string, size_t> hilo_info_idx;
    for (size_t idx = 0; idx < alloc_inputs.size(); ++idx) {
        hilo_info_idx[alloc_inputs[idx].name] = idx;
    }
    // file bytes of the plan, counted like the allocator: 32-byte aligned tensors, host tables only under --target-bytes,
    // HiLo parts and hot/cold expert banks (plus one expert map per split layer) at their exact sizes
    auto plan_recount = [&]() {
        alloc.format_counts.clear();
        alloc.total_bytes = 0;
        alloc.alloc_bytes = 0;
        alloc.host_bytes  = 0;
        std::unordered_set<int32_t> perm_counted;
        for (const auto & info : alloc_inputs) {
            const ggml_type dt = alloc.target_types.at(info.name);
            const bool fixed = alloc.fixed_tensors.count(info.name) != 0u;
            auto count = [&](ggml_type t) { if (!fixed) alloc.format_counts[ggml_type_name(t)]++; };
            const int64_t K = info.ne[0], M = std::max<int64_t>(1, info.ne[1]);
            const int64_t E = std::max<int64_t>(1, info.ne[2]), D3 = std::max<int64_t>(1, info.ne[3]);
            uint64_t nb32 = 0;
            const auto bpit = alloc.auto_bucket_plans.find(info.layer_idx);
            const auto hp   = hilo_plans.find(info.name);
            if (bpit != alloc.auto_bucket_plans.end() && bpit->second.per_tensor_types.count(info.name)) {
                const auto & bp = bpit->second;
                const auto & tt = bp.per_tensor_types.at(info.name);
                count(tt.first);
                count(tt.second);
                nb32 = (((uint64_t) amp::amp_exact_tensor_nbytes(tt.first,  K, M, bp.n_hot)  + 31u) & ~uint64_t(31)) +
                       (((uint64_t) amp::amp_exact_tensor_nbytes(tt.second, K, M, bp.n_cold) + 31u) & ~uint64_t(31));
                if (perm_counted.insert(info.layer_idx).second) nb32 += ((uint64_t) bp.n_expert * sizeof(uint16_t) + 31u) & ~uint64_t(31);
            } else if (hp != hilo_plans.end()) {
                count(hp->second.type_hi);
                count(hp->second.type_lo);
                nb32 = amp::amp_hilo_exact_bytes(hp->second.type_hi, hp->second.type_lo, K, M, hp->second.m_hi, E, hp->second.per_expert);
            } else {
                count(dt);
                const uint64_t nb = (D3 > 1 && dt == info.src_type && info.src_nbytes > 0u)
                    ? info.src_nbytes : (uint64_t) amp::amp_exact_tensor_nbytes(dt, K, M, E * D3);
                nb32 = (nb + 31u) & ~uint64_t(31);
            }
            if (amp::amp_is_host_table(info.name, aopts.host_embd)) {
                alloc.host_bytes += nb32;
                if (!target_bytes) continue;
            }
            alloc.total_bytes += nb32;
            if (!fixed) alloc.alloc_bytes += nb32;
        }
        if (alloc.alloc_param_count > 0.0) alloc.effective_bpw = 8.0 * (double) alloc.alloc_bytes / alloc.alloc_param_count;
    };
    // a HiLo split asked for by name (--hilo-spec, or a hilo: line of --plan-file)
    auto apply_hilo_spec = [&](const std::string & tname, const std::string & spec_str, std::string & err) -> bool {
        const auto iit = hilo_info_idx.find(tname);
        if (iit == hilo_info_idx.end()) {
            err = "unknown tensor '" + tname + "'";
            return false;
        }
        const auto & info = alloc_inputs[iit->second];
        amp::AmpHiloSpec spec;
        if (!amp::amp_hilo_parse_spec(spec_str, spec, &err)) {
            return false;
        }
        const int64_t K = info.ne[0], M = std::max<int64_t>(1, info.ne[1]), E = std::max<int64_t>(1, info.ne[2]);
        if (info.ne[3] > 1 || (info.role_flags & amp::AMP_ROLE_EMBED) != 0u || tname.find("token_embd") != std::string::npos) {
            err = "'" + tname + "' cannot be row-split (4D tensors and embedding tables are read by row lookups)";
            return false;
        }
        for (ggml_type ty : { spec.type_hi, spec.type_lo }) {
            if (!amp::amp_hilo_gpu_supported(ty)) {
                err = "'" + tname + "': " + ggml_type_name(ty) + " has no CUDA HiLo kernel (supported: ait2/ait3/ait4/ait4v/ait5v_u2_512 and ai65nl)";
                return false;
            }
        }
        if (const auto bpit = alloc.auto_bucket_plans.find(info.layer_idx); bpit != alloc.auto_bucket_plans.end() && bpit->second.per_tensor_types.count(tname)) {
            err = "'" + tname + "' is already split into hot/cold expert banks";
            return false;
        }
        const int64_t m_hi = amp::amp_hilo_spec_rows(spec, M);
        const int64_t m_lo = amp::amp_hilo_packed_rows(M) - m_hi;
        if (m_hi <= 0) {
            err = "'" + tname + "' has " + std::to_string((long long) M) + " rows, too few for two 16-row tiers";
            return false;
        }
        const int64_t eff_E = (info.is_moe_3d && E < 2) ? 2 : E;
        for (const auto & [ty, rows] : { std::make_pair(spec.type_hi, m_hi), std::make_pair(spec.type_lo, m_lo) }) {
            std::string cerr;
            if (!amp::amp_is_type_compatible_for_shape(ty, K, rows, eff_E, &cerr) || !llama_hilo_type_fits(ty, K)) {
                err = std::string(ggml_type_name(ty)) + " cannot hold " + std::to_string((long long) rows) + " rows of '" + tname + "': " + cerr;
                return false;
            }
            if (!amp::amp_fmt_is_allowed(ty, arch, K, allow_exp_formats, &cerr)) {
                err = "'" + tname + "': " + cerr;
                return false;
            }
        }
        alloc.target_types[tname] = spec.type_hi;
        hilo_plans[tname] = { spec.type_hi, spec.type_lo, m_hi, hilo_per_expert_perm && E > 1 };
        return true;
    };
    if (m5_active && alloc.explicit_budget) {
        const uint64_t hdr_res = std::max<uint64_t>(16ULL * 1024ULL * 1024ULL, aopts.header_reserve_bytes);
        printf("[llama-amp-quantize] M5 budget: target %.3f GiB = routed experts (plan) %.3f GiB + other fixed %.3f GiB + allocated non-expert %.3f GiB (floors %.3f GiB) + header %.3f GiB (reserve %llu B); slack %.3f GiB\n",
               (double) alloc.budget_bytes / 1073741824.0, (double) alloc.external_fixed_bytes / 1073741824.0,
               (double) (alloc.fixed_bytes - alloc.external_fixed_bytes) / 1073741824.0, (double) alloc.alloc_bytes / 1073741824.0,
               (double) alloc.min_alloc_bytes / 1073741824.0, (double) hdr_res / 1073741824.0, (unsigned long long) hdr_res,
               ((double) alloc.budget_bytes - (double) alloc.total_bytes - (double) hdr_res) / 1073741824.0);
    }

    // [HILO] row scores for the allocator and the encoder: a_r * sum_j W_rj^2 h_j, with the output curvature a from YAQA and the
    // input Hessian diagonal h from the calibration (whichever exists; neither: the squared row norm). [M], or [E * M] expert-major.
    uint32_t hdiag_gid = UINT32_MAX;
    std::vector<double> hdiag_cached;
    auto hilo_row_scores = [&](const amp::AmpAllocTensorInfo & info, std::vector<double> & out, amp::AmpHiloRankSource & src) -> bool {
        const int64_t tid = gguf_find_tensor(gf_in, info.name.c_str());
        const ggml_tensor * t = ggml_get_tensor(ggml_in, info.name.c_str());
        if (tid < 0 || t == nullptr) {
            return false;
        }
        const int64_t K = t->ne[0], M = std::max<int64_t>(1, t->ne[1]), E = std::max<int64_t>(1, t->ne[2]);
        if (have_cal) {
            const uint32_t gid = cal_reader.find_group_for_tensor(info.name);
            if (gid != hdiag_gid) {
                hdiag_gid = gid;
                hdiag_cached.clear();
                amp::AmpHessGroupData hg;
                if (gid != UINT32_MAX && cal_reader.load_hess_group(gid, hg) && hg.K == K) hdiag_cached = std::move(hg.diag_f64);
            }
        }
        const std::vector<double> & hd = hdiag_cached;
        std::vector<double> ad;
        if (have_yaqa && yaqa_reader.has_tensor(info.name)) {
            amp::AmpYaqaFactor f;
            if (yaqa_reader.load_factor(info.name, f) && f.M == M) {
                const auto & A = f.A_triu_f32;
                if (f.a_is_moe_diag && f.E == E && (int64_t) A.size() >= E * M) {
                    ad.assign(A.begin(), A.begin() + E * M);
                } else if (f.a_is_diag && !f.a_is_moe_diag && (int64_t) A.size() >= M) {
                    ad.assign(A.begin(), A.begin() + M);
                } else if (!f.a_is_diag && !f.a_is_moe_diag && A.size() >= (size_t) M * (size_t) (M + 1) / 2u) {
                    size_t pos = 0;
                    for (int64_t r = 0; r < M; ++r) { ad.push_back(A[pos]); pos += (size_t) (M - r); }
                }
            }
        }
        const size_t slice = (size_t) M * ggml_row_size(t->type, K);
        const auto loc_it = shard_map.tensor_loc.find(info.name);
        if (loc_it == shard_map.tensor_loc.end()) return false;
        std::ifstream f(fs::path(shard_map.shard_paths[(size_t) loc_it->second.shard_idx]), std::ios::binary);
        f.seekg((std::streamoff) loc_it->second.file_off, std::ios::beg);
        std::vector<uint8_t> raw(slice);
        std::vector<float> w;
        out.assign((size_t) (E * M), 0.0);
        for (int64_t e = 0; e < E; ++e) {
            f.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) slice);
            if (!f || !convert_raw_slice_to_f32(t->type, raw.data(), M, K, w)) {
                return false;
            }
            const double * hp = hd.size() == (size_t) K ? hd.data() : (hd.size() == (size_t) (E * K) ? hd.data() + (size_t) (e * K) : nullptr);
            const double * ap = ad.size() == (size_t) M ? ad.data() : (ad.size() == (size_t) (E * M) ? ad.data() + (size_t) (e * M) : nullptr);
            const std::vector<double> s = amp::amp_hilo_rank_rows_curvature(w.data(), K, M, hp, ap, &src);
            std::copy(s.begin(), s.end(), out.begin() + (size_t) (e * M));
        }
        return true;
    };

    // Global allocator (default): re-solves the MCKP items jointly under the same byte budget, with the same candidates (floors,
    // source caps, shape and policy checks already applied), HiLo row splits and, on ranked routed-expert layers whose runtime
    // loader takes them, per-expert hot/cold layer splits. --no-global-alloc keeps the MCKP plan.
    if (use_global_alloc && plan_file_path.empty() && !m5_active && !alloc.items.empty()) {
        std::unordered_map<std::string, std::vector<double>> sens_domains;
        std::unordered_map<std::string, std::map<int32_t, double>> sens_experts;
        if (!global_sens_file.empty()) {
            std::vector<amp::AmpSensRecord> srecs;
            std::string serr;
            if (!amp::amp_load_sens_file(global_sens_file, srecs, &serr)) {
                fprintf(stderr, "ERROR: --global-sens-file: %s\n", serr.c_str());
                cleanup_in();
                return 2;
            }
            for (const auto & r : srecs) {
                if (!std::isfinite(r.sensitivity) || r.sensitivity < 0.0) continue;
                if (r.expert_idx < 0) sens_domains[r.tensor_name].push_back(r.sensitivity);
                else                  sens_experts[r.tensor_name][r.expert_idx] += r.sensitivity;
            }
        }
        std::unordered_map<std::string, std::pair<size_t, size_t>> item_of; // tensor -> (item, slot)
        uint64_t chosen_total = 0, bucket_item_bytes = 0;
        for (size_t ii = 0; ii < alloc.items.size(); ++ii) {
            const auto & it = alloc.items[ii];
            chosen_total += it.chosen_bytes;
            if (it.bucket_split || it.types.empty()) { bucket_item_bytes += it.chosen_bytes; continue; }
            for (size_t k = 0; k < it.names.size(); ++k) item_of[it.names[k]] = { ii, k };
        }
        // the file's whole-tensor scores are put on the allocator's scale (median ratio over the tensors both cover)
        double file_scale = 1.0;
        {
            std::vector<double> ratios;
            for (const auto & [n, v] : sens_domains) {
                const auto io = item_of.find(n);
                if (io == item_of.end() || v.empty()) continue;
                double fm = 0.0;
                for (double x : v) fm += x;
                fm /= (double) v.size();
                const double b = alloc.items[io->second.first].base_sens[io->second.second];
                if (fm > 0.0 && b > 0.0) ratios.push_back(b / fm);
            }
            if (!ratios.empty()) {
                std::nth_element(ratios.begin(), ratios.begin() + ratios.size() / 2, ratios.end());
                file_scale = ratios[ratios.size() / 2];
            }
        }

        // per-expert units: layers whose every splittable routed tensor is an allocatable observed trunk tensor with ranked experts
        const bool per_expert_ok = max_expert_codes != 1 && moe_bucket_split == 0.0 && !moe_bucket_auto;   // shard workers plan the same banks as the assembling pass
        std::map<int32_t, std::vector<size_t>> layer_tensors;
        std::set<int32_t> pe_layers;
        std::unordered_map<std::string, std::vector<double>> expert_w;
        if (per_expert_ok) {
            std::set<int32_t> bad_layers;
            for (size_t idx = 0; idx < alloc_inputs.size(); ++idx) {
                const auto & info = alloc_inputs[idx];
                std::string hn, cn, pn;
                if (!info.is_moe_3d || info.layer_idx < 0 || info.ne[2] < 2 || !amp::amp_bucket_split_tensor_names(info.name, hn, cn, pn)) continue;
                layer_tensors[info.layer_idx].push_back(idx);
                if (!info.observed || (info.role_flags & amp::AMP_ROLE_MTP) != 0u || alloc.fixed_tensors.count(info.name) != 0u ||
                    item_of.count(info.name) == 0u || info.ne[3] > 1 || alloc.bucket_layers.count(info.layer_idx) == 0u) {
                    bad_layers.insert(info.layer_idx);
                }
            }
            auto normalized = [](std::vector<double> & w) -> bool {
                double sum = 0.0, mn = std::numeric_limits<double>::infinity(), mx = 0.0;
                for (double & x : w) {
                    if (!std::isfinite(x) || x < 0.0) x = 0.0;
                    sum += x; mn = std::min(mn, x); mx = std::max(mx, x);
                }
                if (!(sum > 0.0) || !(mx > mn * (1.0 + 1e-9))) return false;   // all zero, or flat: nothing to rank
                for (double & x : w) x /= sum;
                return true;
            };
            for (const auto & [l, idxs] : layer_tensors) {
                if (bad_layers.count(l)) continue;
                const int64_t E = alloc_inputs[idxs[0]].ne[2];
                std::vector<double> route;   // routing mass of the layer from the calibration (gate mass, else measured hit counts)
                for (size_t idx : idxs) {
                    if (!have_cal || !route.empty()) break;
                    const uint32_t gid = cal_reader.find_group_for_tensor(alloc_inputs[idx].name);
                    amp::AmpHessGroupData hg;
                    if (gid == UINT32_MAX || !cal_reader.load_hess_group_counts(gid, hg) || hg.n_experts != E) continue;
                    if (hg.has_gate_mass && (int64_t) hg.gate_sum.size() == E) route = hg.gate_sum;
                    else if (!hg.raw_counts_substituted && (int64_t) hg.raw_expert_counts.size() == E) route.assign(hg.raw_expert_counts.begin(), hg.raw_expert_counts.end());
                }
                bool all_ok = true;
                std::vector<std::pair<std::string, std::vector<double>>> lw;
                for (size_t idx : idxs) {
                    const std::string & name = alloc_inputs[idx].name;
                    std::vector<double> w;
                    const auto sx = sens_experts.find(name);
                    if (sx != sens_experts.end() && (int64_t) sx->second.size() == E && sx->second.begin()->first == 0 && sx->second.rbegin()->first == E - 1) {
                        for (const auto & kv : sx->second) w.push_back(kv.second);
                    } else {
                        w = route;
                        if (have_yaqa && yaqa_reader.tensor_n_experts(name) == E) {
                            amp::AmpYaqaFactor f;
                            if (yaqa_reader.load_factor(name, f)) {
                                if (w.empty() && (int64_t) f.expert_freq_f32.size() == E) w.assign(f.expert_freq_f32.begin(), f.expert_freq_f32.end());
                                if (!w.empty() && (int64_t) f.expert_trace_f32.size() == E) {
                                    for (int64_t e = 0; e < E; ++e) w[(size_t) e] *= (double) f.expert_trace_f32[(size_t) e];
                                }
                            }
                        }
                    }
                    if ((int64_t) w.size() != E || !normalized(w)) { all_ok = false; break; }
                    lw.emplace_back(name, std::move(w));
                }
                if (!all_ok) continue;
                pe_layers.insert(l);
                for (auto & kv : lw) expert_w[kv.first] = std::move(kv.second);
            }
            if (!pe_layers.empty()) {
                const int rt = amp_probe_bucket_runtime(gf_in, ggml_in, model_path, ple_path, pe_layers);
                if (rt == 0 && max_expert_codes == 2) {
                    fprintf(stderr, "ERROR: --max-expert-codes 2: the runtime loader of '%s' (arch '%s') does not take hot/cold routed-expert layers\n", model_path.c_str(), arch.c_str());
                    cleanup_in();
                    return 2;
                }
                if (rt == 0 || (rt < 0 && max_expert_codes != 2)) {
                    printf("[global-alloc] per-expert hot/cold layers off: %s; one format per routed-expert tensor\n",
                           rt == 0 ? "the runtime loader of this architecture does not take them" : "the runtime loader could not be probed here");
                    pe_layers.clear();
                } else if (rt < 0) {
                    fprintf(stderr, "[global-alloc] WARNING: --max-expert-codes 2: the runtime loader could not be probed here; the live smoke check is the only load test\n");
                }
            } else if (max_expert_codes == 2 && !layer_tensors.empty()) {
                printf("[global-alloc] --max-expert-codes 2: no routed-expert layer has ranked per-expert weights (calibration routing, YAQA expert trace or --global-sens-file expert records); one format per tensor\n");
            }
        }

        const uint64_t map_bytes_per_expert = vram_mib > 0 ? 2u * sizeof(float) : 0u;
        auto a32 = [](uint64_t b) { return (b + 31u) & ~uint64_t(31); };
        std::vector<amp::AmpGlobalUnit> gunits;
        std::vector<size_t> g_to_info;
        size_t n_hilo_units = 0, n_hilo_ranked = 0, n_hilo_uniform = 0;
        for (size_t ii = 0; ii < alloc.items.size(); ++ii) {
            const auto & it = alloc.items[ii];
            if (it.bucket_split || it.types.empty()) continue;
            const std::string tie = it.names.size() > 1 ? it.names[0] : std::string();
            for (size_t k = 0; k < it.names.size(); ++k) {
                const std::string & name = it.names[k];
                const size_t idx = hilo_info_idx.at(name);
                const auto & info = alloc_inputs[idx];
                const int64_t K = info.ne[0], M = std::max<int64_t>(1, info.ne[1]), E = std::max<int64_t>(1, info.ne[2]);
                const double base = it.base_sens[k];
                std::vector<amp::AmpGlobalRung> rungs;
                for (size_t c = 0; c < it.types.size(); ++c) {
                    const ggml_type ty = it.types[c][k];
                    amp::AmpGlobalRung rg;
                    rg.type    = ty;
                    rg.bpw     = amp::amp_format_eff_bpw(ty);
                    rg.rel_mse = base > 0.0 ? it.kld[c][k] / base : amp::amp_floor_rel_mse(ty);
                    rungs.push_back(rg);
                }
                double sens = base > 0.0 ? base : 1e-30;
                std::vector<double> doms;
                const auto sd = sens_domains.find(name);
                if (sd != sens_domains.end() && !sd->second.empty()) {
                    double m = 0.0;
                    for (double v : sd->second) { doms.push_back(v * file_scale); m += v * file_scale; }
                    m /= (double) doms.size();
                    if (m > 0.0) sens = m;
                }
                if (pe_layers.count(info.layer_idx) && expert_w.count(name)) {
                    const auto & w = expert_w.at(name);
                    for (int64_t e = 0; e < E; ++e) {
                        amp::AmpGlobalUnit u;
                        u.name          = name;
                        u.layer_idx     = info.layer_idx;
                        u.expert_idx    = (int32_t) e;
                        u.is_routed_moe = true;
                        u.K             = K;
                        u.M             = M;
                        u.n_params      = (uint64_t) K * (uint64_t) M;
                        u.sens          = std::max(1e-30, sens * w[(size_t) e]);
                        u.allowed_rungs = rungs;
                        for (const auto & rg : rungs) u.rung_bytes.push_back(a32((uint64_t) amp::amp_exact_tensor_nbytes(rg.type, K, M, 1)));
                        u.allow_hilo    = false;
                        u.tie_key       = tie;
                        u.bucket_key    = "blk." + std::to_string(info.layer_idx);
                        u.bucket_overhead_bytes = a32((uint64_t) E * sizeof(uint16_t)) + (uint64_t) E * map_bytes_per_expert;
                        gunits.push_back(std::move(u));
                        g_to_info.push_back(idx);
                    }
                    continue;
                }
                amp::AmpGlobalUnit u;
                u.name          = name;
                u.layer_idx     = info.layer_idx;
                u.expert_idx    = -1;
                u.is_routed_moe = info.is_moe_3d && E > 1;
                u.K             = K;
                u.M             = M;
                u.n_params      = (uint64_t) K * (uint64_t) M * (uint64_t) E;
                u.sens          = sens;
                u.domain_scores = std::move(doms);
                u.allowed_rungs = rungs;
                for (const auto & rg : rungs) u.rung_bytes.push_back(a32((uint64_t) amp::amp_exact_tensor_nbytes(rg.type, K, M, E)));
                u.tie_key       = tie;
                bool hilo_ok = enable_hilo && info.ne[3] <= 1 && (info.role_flags & amp::AMP_ROLE_EMBED) == 0u &&
                               name.find("token_embd") == std::string::npos && !amp::amp_is_host_table(name, aopts.host_embd);
                if (hilo_ok && moe_bucket_split > 0.0 && u.is_routed_moe) {   // the static split below turns it into hot/cold banks
                    std::string hn, cn, pn;
                    hilo_ok = !amp::amp_bucket_split_tensor_names(name, hn, cn, pn);
                }
                bool any_gpu = false;
                for (const auto & rg : rungs) {
                    if (!amp::amp_hilo_gpu_supported(rg.type)) continue;
                    any_gpu = true;
                    if (!llama_hilo_type_fits(rg.type, K)) hilo_ok = false;
                }
                u.allow_hilo = hilo_ok && any_gpu;
                if (u.allow_hilo) {
                    ++n_hilo_units;
                    const auto rit = row_sens_by_tensor.find(name);
                    if (rit != row_sens_by_tensor.end() && (rit->second.size() == (size_t) M || rit->second.size() == (size_t) (M * E))) {
                        u.row_sens = rit->second;
                        ++n_hilo_ranked;
                    } else if (!dry_run) {
                        amp::AmpHiloRankSource rsrc = amp::AMP_HILO_RANK_ROW_NORM;
                        if (hilo_row_scores(info, u.row_sens, rsrc)) {
                            if (E > 1 && !hilo_per_expert_perm) {   // one shared row map: each expert's scores at unit total, summed
                                std::vector<double> shared((size_t) M, 0.0);
                                for (int64_t e = 0; e < E; ++e) {
                                    double tot = 0.0;
                                    for (int64_t r = 0; r < M; ++r) tot += u.row_sens[(size_t) (e * M + r)];
                                    if (tot > 0.0) for (int64_t r = 0; r < M; ++r) shared[(size_t) r] += u.row_sens[(size_t) (e * M + r)] / tot;
                                }
                                u.row_sens = std::move(shared);
                            }
                            ++n_hilo_ranked;
                        } else {
                            u.row_sens.clear();
                            ++n_hilo_uniform;
                        }
                    } else {
                        ++n_hilo_uniform;
                    }
                }
                gunits.push_back(std::move(u));
                g_to_info.push_back(idx);
            }
        }
        if (n_hilo_units > 0) {
            printf("[global-alloc] HiLo candidates: %zu tensors, %zu with ranked rows, %zu uniform%s\n", n_hilo_units, n_hilo_ranked, n_hilo_uniform,
                   dry_run ? " (--dry-run reads no weights: uniform rows)" : "");
        }
        const uint64_t budget_all = std::max<uint64_t>(alloc.alloc_budget_bytes, chosen_total);
        amp::AmpGlobalAllocOptions gopts;
        gopts.budget_bytes               = budget_all > bucket_item_bytes ? budget_all - bucket_item_bytes : 0u;
        gopts.domain_outlier_cap         = domain_outlier_cap;
        gopts.depth_rebalance_beta       = depth_rebalance_beta;
        gopts.max_expert_codes_per_layer = pe_layers.empty() ? 1 : 2;
        gopts.allow_sub4                 = aopts.allow_ait3;
        gopts.allow_ait4v                = aopts.allow_ait4v;
        gopts.enable_hilo                = enable_hilo;
        gopts.hilo_grid_steps            = hilo_grid_steps;
        gopts.hilo_per_expert_perm       = hilo_per_expert_perm;
        gopts.hilo_non_adjacent_pairs    = hilo_non_adjacent;
        const amp::AmpGlobalAllocResult gres = gunits.empty() ? amp::AmpGlobalAllocResult{} : amp::amp_solve_global_lagrangian(gunits, gopts);
        if (!gres.ok) {
            fprintf(stderr, "[global-alloc] WARNING: %s (keeping the MCKP plan)\n", gunits.empty() ? "no allocatable units" : gres.error_msg.c_str());
        } else {
            std::map<int32_t, std::vector<size_t>> pe_units;   // layer -> unit indices of its per-expert units
            for (size_t gi = 0; gi < gunits.size(); ++gi) {
                const auto & ch = gres.choices[gi];
                const std::string & gname = alloc_inputs[g_to_info[gi]].name;
                if (gunits[gi].expert_idx >= 0) {
                    pe_units[gunits[gi].layer_idx].push_back(gi);
                    continue;
                }
                hilo_plans.erase(gname);
                alloc.target_types[gname] = ch.is_hilo ? ch.type_hi : ch.type;
                if (ch.is_hilo) {
                    hilo_plans[gname] = { ch.type_hi, ch.type_lo, ch.m_hi, ch.per_expert_perm };
                    if (!gunits[gi].row_sens.empty() && row_sens_by_tensor.count(gname) == 0) {
                        row_sens_by_tensor[gname] = gunits[gi].row_sens;   // the encoder partitions rows by the ranking the plan assumed
                    }
                }
            }
            size_t n_split_layers = 0;
            for (const auto & [l, uis] : pe_units) {
                const auto & c0 = gres.choices[uis[0]];
                if (!c0.bucket_split) {
                    for (size_t gi : uis) alloc.target_types[gunits[gi].name] = gres.choices[gi].type;
                    continue;
                }
                const int64_t E = alloc_inputs[g_to_info[uis[0]]].ne[2];
                amp::AmpMoeBucketPlan bp;
                bp.layer_idx    = l;
                bp.n_expert     = E;
                bp.n_hot        = c0.bucket_n_hot;
                bp.n_cold       = E - c0.bucket_n_hot;
                bp.t_hot        = c0.bucket_t_hot;
                bp.t_cold       = c0.bucket_t_cold;
                bp.order_source = "global allocator per-expert sensitivity";
                bp.perm.assign((size_t) E, 0u);
                std::vector<uint8_t> is_hot((size_t) E, 0u);
                for (size_t gi : uis) {
                    if (gunits[gi].name == gunits[uis[0]].name && gres.choices[gi].bucket_is_hot) is_hot[(size_t) gunits[gi].expert_idx] = 1u;
                    bp.per_tensor_types[gunits[gi].name] = { gres.choices[gi].bucket_t_hot, gres.choices[gi].bucket_t_cold };
                    alloc.target_types[gunits[gi].name]  = gres.choices[gi].bucket_t_hot;
                }
                uint16_t hot_slot = 0, cold_slot = 0;
                for (int64_t e = 0; e < E; ++e) bp.perm[(size_t) e] = is_hot[(size_t) e] ? hot_slot++ : (uint16_t) (0x8000u | cold_slot++);
                if ((int64_t) hot_slot != bp.n_hot) {
                    fprintf(stderr, "ERROR: global allocator layer %d: %u hot experts marked, %lld planned\n", l, (unsigned) hot_slot, (long long) bp.n_hot);
                    cleanup_in();
                    return 2;
                }
                alloc.auto_bucket_plans[l] = std::move(bp);
                ++n_split_layers;
            }
            plan_recount();
            printf("[global-alloc] Joint Lagrangian plan: %zu units | %.3f GiB allocated (avg %.4f bpw) | HiLo %zu tensors | hot/cold expert layers %zu of %zu ranked | domain_caps=%llu | depth_rebal=%s (beta=%.2f, layers=%d)\n",
                   gunits.size(), (double) gres.used_bytes / 1073741824.0, gres.avg_bpw, hilo_plans.size(), n_split_layers, pe_layers.size(),
                   (unsigned long long) gres.domain_audit.n_values_capped, gres.depth_audit.applied ? "ON" : "OFF",
                   depth_rebalance_beta, gres.depth_audit.n_moe_layers);
        }
    }

    // tensors that must be Hessian-weighted: explicit --plan-file / --tensor-type V3 overrides (excluding verbatim passthrough), M5-planned and B2-split experts
    std::unordered_set<std::string> weighted_required_names;
    for (const auto & info : alloc_inputs) {
        auto tt_it = cli_tensor_types.find(info.name);
        if (tt_it != cli_tensor_types.end() && tt_it->second != info.src_type && ai4_v3_is_v3_type(tt_it->second)) {
            weighted_required_names.insert(info.name);
        }
    }
    if (!plan_file_path.empty()) {
        std::ifstream pifs(plan_file_path);
        if (!pifs) {
            fprintf(stderr, "ERROR: cannot open --plan-file '%s'\n", plan_file_path.c_str());
            cleanup_in();
            return 2;
        }
        auto parse_ggml_type_name = [](const std::string & s) -> ggml_type {
            auto eq_icase = [](const char * a, const char * b) {
                while (*a && *b) {
                    if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) return false;
                    ++a;
                    ++b;
                }
                return *a == '\0' && *b == '\0';
            };
            for (int ti = 0; ti < (int) GGML_TYPE_COUNT; ++ti) {
                const char * tn = ggml_type_name((ggml_type) ti);
                if (tn && eq_icase(s.c_str(), tn)) return (ggml_type) ti;
            }
            return GGML_TYPE_COUNT;
        };
        std::unordered_map<std::string, size_t> alloc_name_to_idx;
        alloc_name_to_idx.reserve(alloc_inputs.size());
        for (size_t idx = 0; idx < alloc_inputs.size(); ++idx) {
            alloc_name_to_idx[alloc_inputs[idx].name] = idx;
        }

        std::unordered_map<std::string, ggml_type> overrides;
        std::map<std::string, std::string> plan_hilo_lines;
        std::string line;
        uint32_t line_no = 0;
        while (std::getline(pifs, line)) {
            ++line_no;
            const size_t first_ns = line.find_first_not_of(" \t\r\n");
            if (first_ns == std::string::npos || line[first_ns] == '#') continue;
            const size_t hash_pos = line.find('#', first_ns);
            if (hash_pos != std::string::npos) line.resize(hash_pos);
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
                line.pop_back();
            }
            if (first_ns >= line.size()) continue;
            const size_t sp = line.find_first_of(" \t", first_ns);
            if (sp == std::string::npos) {
                fprintf(stderr, "ERROR: malformed line %u in --plan-file '%s'\n", line_no, plan_file_path.c_str());
                cleanup_in();
                return 2;
            }
            const std::string tname = line.substr(first_ns, sp - first_ns);
            const size_t t2 = line.find_first_not_of(" \t", sp);
            if (t2 == std::string::npos) {
                fprintf(stderr, "ERROR: missing ggml type on line %u in --plan-file '%s'\n", line_no, plan_file_path.c_str());
                cleanup_in();
                return 2;
            }
            const size_t sp2 = line.find_first_of(" \t", t2);
            if (sp2 != std::string::npos) {
                fprintf(stderr, "ERROR: unexpected extra tokens on line %u in --plan-file '%s'\n", line_no, plan_file_path.c_str());
                cleanup_in();
                return 2;
            }
            const std::string dt_str = line.substr(t2);
            if (dt_str.rfind("hilo:", 0) == 0) {
                if (overrides.count(tname) || plan_hilo_lines.count(tname)) {
                    fprintf(stderr, "ERROR: duplicate tensor '%s' on line %u in --plan-file '%s'\n", tname.c_str(), line_no, plan_file_path.c_str());
                    cleanup_in();
                    return 2;
                }
                if (!alloc_name_to_idx.count(tname) && allow_partial_cal) {
                    continue;
                }
                plan_hilo_lines[tname] = dt_str;
                continue;
            }
            const ggml_type dt = parse_ggml_type_name(dt_str);
            if (dt == GGML_TYPE_COUNT) {
                fprintf(stderr, "ERROR: unknown ggml type '%s' in --plan-file for '%s'\n", dt_str.c_str(), tname.c_str());
                cleanup_in();
                return 2;
            }
            if (overrides.count(tname) || plan_hilo_lines.count(tname)) {
                fprintf(stderr, "ERROR: duplicate tensor '%s' on line %u in --plan-file '%s'\n",
                        tname.c_str(), line_no, plan_file_path.c_str());
                cleanup_in();
                return 2;
            }
            if (!alloc_name_to_idx.count(tname)) {
                if (allow_partial_cal) {
                    continue; // Global plan file applied to a partial/single-layer mini-GGUF
                }
                fprintf(stderr, "ERROR: unknown tensor '%s' on line %u in --plan-file '%s'\n",
                        tname.c_str(), line_no, plan_file_path.c_str());
                cleanup_in();
                return 2;
            }
            overrides[tname] = dt;
        }
        uint32_t n_applied = 0;
        uint32_t n_changed = 0;
        if (overrides.empty() && plan_hilo_lines.empty() && !allow_partial_cal) {
            fprintf(stderr, "ERROR: --plan-file '%s' names no tensor of this model (empty or all lines skipped): a plan that changes nothing is not accepted\n", plan_file_path.c_str());
            cleanup_in();
            return 2;
        }
        alloc.format_counts.clear();
        alloc.total_bytes = 0;
        alloc.host_bytes = 0;
        uint64_t plan_alloc_bytes = 0;
        for (const auto & info : alloc_inputs) {
            auto oit = overrides.find(info.name);
            ggml_type dt = alloc.target_types.at(info.name);
            const int64_t K = info.ne[0], M = std::max<int64_t>(1, info.ne[1]), E = std::max<int64_t>(1, info.ne[2]);
            if (oit != overrides.end()) {
                const ggml_type req_dt = oit->second;
                if (aopts.embd_bf16 && info.name == "token_embd.weight" && req_dt != GGML_TYPE_BF16) {
                    fprintf(stderr, "ERROR: --plan-file conflicts with --embd-fmt bf16\n");
                    cleanup_in();
                    return 2;
                }
                if (info.ne[3] > 1 && req_dt != info.src_type) {
                    fprintf(stderr, "ERROR: --plan-file cannot requantize 4D tensor '%s' (expected %s, got %s)\n",
                            info.name.c_str(), ggml_type_name(info.src_type), ggml_type_name(req_dt));
                    cleanup_in();
                    return 2;
                }
                const bool supported_dt = (req_dt == info.src_type) || ai4_v3_is_v3_type(req_dt) ||
                                          (req_dt == GGML_TYPE_Q8_0) || (req_dt == GGML_TYPE_Q6_K) || (req_dt == GGML_TYPE_AIF175_U2);
                const int64_t D3 = std::max<int64_t>(1, info.ne[3]);
                const size_t chk_nb = (D3 > 1 && req_dt == info.src_type && info.src_nbytes > 0u)
                    ? (size_t) info.src_nbytes
                    : amp::amp_exact_tensor_nbytes(req_dt, K, M, E * D3);
                if (!supported_dt || chk_nb == 0) {
                    fprintf(stderr, "ERROR: --plan-file format '%s' unsupported or incompatible with tensor '%s' [%lld x %lld x %lld]\n",
                            ggml_type_name(req_dt), info.name.c_str(), (long long) K, (long long) M, (long long) E);
                    cleanup_in();
                    return 2;
                }
                if (M == 1 && E == 1 && D3 == 1 && req_dt != info.src_type) {
                    fprintf(stderr, "ERROR: --plan-file cannot requantize 1D tensor '%s' from %s to %s\n",
                            info.name.c_str(), ggml_type_name(info.src_type), ggml_type_name(req_dt));
                    cleanup_in();
                    return 2;
                }
                {
                    std::string pol_err;
                    if (!amp::amp_fmt_is_allowed(req_dt, arch, K, allow_exp_formats, &pol_err)) {
                        fprintf(stderr, "ERROR: --plan-file tensor '%s': %s\n", info.name.c_str(), pol_err.c_str());
                        cleanup_in();
                        return 2;
                    }
                }
                if (req_dt != info.src_type) {
                    std::string compat_err;
                    const int64_t eff_E = (info.is_moe_3d && E < 2) ? 2 : E;
                    if (!amp::amp_is_type_compatible_for_shape(req_dt, K, M, eff_E, &compat_err)) {
                        fprintf(stderr, "ERROR: --plan-file format '%s' invalid for tensor '%s' [%lld x %lld x %lld]: %s\n",
                                ggml_type_name(req_dt), info.name.c_str(), (long long) K, (long long) M, (long long) E,
                                compat_err.c_str());
                        cleanup_in();
                        return 2;
                    }
                }
                if ((info.role_flags & amp::AMP_ROLE_EMBED) != 0u &&
                    req_dt != GGML_TYPE_Q8_0 && req_dt != GGML_TYPE_Q6_K && req_dt != info.src_type) {
                    fprintf(stderr, "ERROR: --plan-file embedding '%s' only supports q8_0, q6_k, or source %s (got '%s')\n",
                            info.name.c_str(), ggml_type_name(info.src_type), ggml_type_name(req_dt));
                    cleanup_in();
                    return 2;
                }
                {
                    auto tt_it = cli_tensor_types.find(info.name);
                    if (tt_it != cli_tensor_types.end() && tt_it->second != req_dt) {
                        fprintf(stderr, "ERROR: --plan-file '%s' (%s) conflicts with explicit --tensor-type (%s) on '%s'\n",
                                plan_file_path.c_str(), ggml_type_name(req_dt), ggml_type_name(tt_it->second), info.name.c_str());
                        cleanup_in();
                        return 2;
                    }
                }
                if (!force_plan && req_dt != dt) {
                    const bool is_embed = (info.role_flags & amp::AMP_ROLE_EMBED) != 0u;
                    const bool is_auto_bn_pin = alloc.bottleneck_pinned_tensors.count(info.name) != 0u;
                    // P2-8: allow --plan-file to override auto-pinned bottlenecks without --force-plan,
                    // while still protecting originally structural tensors (hc_*, <2M shexp) from dropping below Q8_0.
                    const bool drops_structural_below_q8 = is_auto_bn_pin &&
                        ((info.role_flags & amp::AMP_ROLE_STRUCTURAL) != 0u) &&
                        req_dt != info.src_type &&
                        amp::amp_format_eff_bpw(req_dt) + 1e-6 < 8.0;
                    if ((!is_embed && !is_auto_bn_pin && alloc.fixed_tensors.count(info.name) && !plan_pinned.count(info.name)) ||
                        drops_structural_below_q8) {
                        fprintf(stderr, "ERROR: --plan-file cannot override protected/fixed tensor '%s' (%s -> %s; pass --force-plan to override)\n",
                                info.name.c_str(), ggml_type_name(dt), ggml_type_name(req_dt));
                        cleanup_in();
                        return 2;
                    }
                    auto fl_it = alloc.min_bpw_floors.find(info.name);
                    if (fl_it != alloc.min_bpw_floors.end() && req_dt != info.src_type &&
                        amp::amp_format_eff_bpw(req_dt) + 1e-6 < fl_it->second) {
                        fprintf(stderr, "ERROR: --plan-file override '%s' for '%s' (%.2f bpw) violates guardrail floor (>= %.2f bpw; pass --force-plan to override)\n",
                                ggml_type_name(req_dt), info.name.c_str(),
                                amp::amp_format_eff_bpw(req_dt), fl_it->second);
                        cleanup_in();
                        return 2;
                    }
                }
                if (req_dt != dt || hilo_plans.count(info.name)) ++n_changed;
                dt = req_dt;
                alloc.target_types[info.name] = dt;
                hilo_plans.erase(info.name);
                if (ai4_v3_is_v3_type(req_dt)) weighted_required_names.insert(info.name);   // asked for by name: no silent unweighted encode
                ++n_applied;
            }
            alloc.format_counts[ggml_type_name(dt)]++;
            const int64_t D3 = std::max<int64_t>(1, info.ne[3]);
            const uint64_t nb = (D3 > 1 && dt == info.src_type && info.src_nbytes > 0u)
                ? info.src_nbytes
                : (uint64_t) amp::amp_exact_tensor_nbytes(dt, K, M, E * D3);
            const uint64_t nb32 = (nb + 31u) & ~uint64_t(31);
            if (amp::amp_is_host_table(info.name, aopts.host_embd)) {
                alloc.host_bytes += nb32;
                if (!target_bytes) continue;
            }
            alloc.total_bytes += nb32;
            if (!alloc.fixed_tensors.count(info.name)) {
                plan_alloc_bytes += nb32;
            }
        }
        alloc.alloc_bytes = plan_alloc_bytes;
        if (alloc.alloc_param_count > 0.0) {
            alloc.effective_bpw = 8.0 * (double) plan_alloc_bytes / alloc.alloc_param_count;
        }
        const uint64_t hdr_headroom = std::max<uint64_t>(16ULL * 1024ULL * 1024ULL, aopts.header_reserve_bytes);
        if (!force_plan && alloc.explicit_budget &&
            (alloc.budget_bytes <= hdr_headroom || alloc.total_bytes > alloc.budget_bytes - hdr_headroom)) {
            fprintf(stderr, "ERROR: --plan-file total %.2f MiB (+%.1f MiB header) exceeds explicit budget %.2f MiB (pass --force-plan to override)\n",
                    (double) alloc.total_bytes / (1024.0 * 1024.0),
                    (double) hdr_headroom / (1024.0 * 1024.0),
                    (double) alloc.budget_bytes / (1024.0 * 1024.0));
            cleanup_in();
            return 2;
        }
        for (const auto & [hname, hspec] : plan_hilo_lines) {
            std::string herr;
            if (!apply_hilo_spec(hname, hspec, herr)) {
                fprintf(stderr, "ERROR: --plan-file: %s\n", herr.c_str());
                cleanup_in();
                return 2;
            }
            if (ai4_v3_is_v3_type(hilo_plans.at(hname).type_hi) || ai4_v3_is_v3_type(hilo_plans.at(hname).type_lo)) {
                weighted_required_names.insert(hname);
            }
            ++n_applied;
            ++n_changed;
        }
        if (!plan_hilo_lines.empty()) {
            plan_recount();
        }
        printf("[llama-amp-quantize] Plan overrides: requested=%u changed=%u rejected=0 force_plan=%s (file='%s')\n",
               n_applied, n_changed, force_plan ? "ON" : "OFF", plan_file_path.c_str());
    }

    if (!hilo_spec_args.empty()) {
        for (const auto & [hname, hspec] : hilo_spec_args) {
            std::string herr;
            if (!apply_hilo_spec(hname, hspec, herr)) {
                fprintf(stderr, "ERROR: --hilo-spec: %s\n", herr.c_str());
                cleanup_in();
                return 2;
            }
            if (ai4_v3_is_v3_type(hilo_plans.at(hname).type_hi) || ai4_v3_is_v3_type(hilo_plans.at(hname).type_lo)) {
                weighted_required_names.insert(hname);
            }
        }
        plan_recount();
        printf("[llama-amp-quantize] --hilo-spec: %zu tensors row-split\n", hilo_spec_args.size());
    }

    if (!dump_plan_path.empty()) {
        const fs::path dump_p(dump_plan_path);
        const fs::path tmp_dump_p = amp::make_unique_tmp_path(dump_p);
        std::ofstream pofs(tmp_dump_p, std::ios::binary | std::ios::trunc);
        if (!pofs) {
            fprintf(stderr, "ERROR: cannot write temp --dump-plan '%s'\n", tmp_dump_p.string().c_str());
            cleanup_in();
            return 2;
        }
        for (const auto & info : alloc_inputs) {
            const ggml_type dt = alloc.target_types.at(info.name);
            const auto hp = hilo_plans.find(info.name);
            pofs << info.name << " " << (hp != hilo_plans.end() ? amp::amp_hilo_spec_str(hp->second.type_hi, hp->second.m_hi, hp->second.type_lo)
                                                                 : std::string(ggml_type_name(dt))) << "\n";
        }
        pofs.flush();
        const bool dump_ok = pofs.good();
        pofs.close();
        std::string derr;
        if (!dump_ok || !amp::atomic_replace_file(tmp_dump_p, dump_p, &derr)) {
            std::error_code ec;
            fs::remove(tmp_dump_p, ec);
            fprintf(stderr, "ERROR: cannot finalize --dump-plan '%s': %s\n",
                    dump_plan_path.c_str(), derr.empty() ? "write error" : derr.c_str());
            cleanup_in();
            return 2;
        }
        printf("[llama-amp-quantize] Wrote %zu-tensor plan to '%s'\n", alloc_inputs.size(), dump_plan_path.c_str());
    }

    // [B2] Plan optional static 2-bucket hot/cold expert split BEFORE --dry-run and budget enforcement.
    struct BucketTensorMeta {
        int32_t     layer_idx = -1;
        std::string hot_name;
        std::string cold_name;
        std::string perm_name;
        ggml_type   t_hot     = GGML_TYPE_COUNT;
        ggml_type   t_cold    = GGML_TYPE_COUNT;
        bool        emit_perm = false;
        bool        m5        = false; // [M5] per-expert plan tensor (hot/cold types come from the tiers, never resolved)
        int         m5_kind   = 0;     // 1 up, 2 down
        std::string scale_hot_name;    // [M5] F32 [n_hot]  per-expert 2^-t for an NVFP4 hot tier ("" = none)
        std::string scale_cold_name;   // [M5] F32 [n_cold] likewise for an NVFP4 cold tier
    };
    std::unordered_map<int32_t, amp::AmpMoeBucketPlan> bucket_plans_by_layer;
    std::unordered_map<std::string, BucketTensorMeta>  bucket_meta_by_tensor;
    size_t n_extra_bucket_tensors = 0;

    uint64_t final_total_bytes         = alloc.total_bytes;
    uint64_t final_alloc_bytes         = alloc.alloc_bytes;
    uint64_t split_vram_overhead_bytes = 0;
    auto     final_format_counts       = alloc.format_counts;
    double   final_effective_bpw       = alloc.effective_bpw;

    if (!alloc.auto_bucket_plans.empty()) {
        std::unordered_set<std::string> emitted_names;
        for (const auto & info : alloc_inputs) {
            if (alloc.auto_bucket_plans.count(info.layer_idx) == 0 || !info.is_moe_3d || info.ne[2] < 2) {
                emitted_names.insert(info.name);
            }
        }
        std::unordered_set<int32_t> perm_emitted;
        bucket_plans_by_layer = alloc.auto_bucket_plans;
        for (const auto & kv : bucket_plans_by_layer) printf("[llama-amp-quantize] [B2] layer %d: hot/cold buckets ordered by %s (%lld hot / %lld cold)\n", kv.first, kv.second.order_source.c_str(), (long long) kv.second.n_hot, (long long) kv.second.n_cold);
        for (const auto & info : alloc_inputs) {
            if (!info.is_moe_3d || info.layer_idx < 0 || info.ne[2] < 2) continue;
            if (!info.observed || (info.role_flags & amp::AMP_ROLE_MTP) != 0u) continue;
            if (alloc.fixed_tensors.count(info.name) != 0u) continue;
            auto bpit = bucket_plans_by_layer.find(info.layer_idx);
            if (bpit == bucket_plans_by_layer.end()) continue;
            std::string hn, cn, pn;
            if (!amp::amp_bucket_split_tensor_names(info.name, hn, cn, pn)) continue;
            const auto & bp = bpit->second;
            BucketTensorMeta bm;
            bm.layer_idx = info.layer_idx;
            bm.hot_name  = hn;
            bm.cold_name = cn;
            bm.perm_name = pn;
            auto ptt = bp.per_tensor_types.find(info.name);
            if (ptt != bp.per_tensor_types.end()) {
                bm.t_hot  = ptt->second.first;
                bm.t_cold = ptt->second.second;
            } else {
                bm.t_hot  = amp::amp_resolve_compatible_type(bp.t_hot,  info.ne[0], info.ne[1], info.ne[2], info.src_type, allow_exp_formats, arch);
                bm.t_cold = amp::amp_resolve_compatible_type(bp.t_cold, info.ne[0], info.ne[1], info.ne[2], info.src_type, allow_exp_formats, arch);
            }
            bm.emit_perm = perm_emitted.insert(info.layer_idx).second;
            {
                auto fail_auto = [&](const std::string & m) { fprintf(stderr, "ERROR: B2 auto '%s': %s\n", info.name.c_str(), m.c_str()); cleanup_in(); return 2; };
                if (bm.t_hot == GGML_TYPE_COUNT || bm.t_cold == GGML_TYPE_COUNT) {
                    return fail_auto("requested bucket format is disallowed or incompatible for K=" + std::to_string((long long) info.ne[0]));
                }
                for (ggml_type ft : { bm.t_hot, bm.t_cold }) {
                    std::string pol_err;
                    if (!amp::amp_fmt_is_allowed(ft, arch, info.ne[0], allow_exp_formats, &pol_err)) {
                        return fail_auto(pol_err);
                    }
                }
                if (bm.t_hot == bm.t_cold)
                    return fail_auto(std::string("hot and cold resolve to the same type ") + ggml_type_name(bm.t_hot) + ": the split would add a perm and a tensor for nothing");
                if (amp::amp_format_eff_bpw(bm.t_hot) + 1e-6 < amp::amp_format_eff_bpw(bm.t_cold))
                    return fail_auto(std::string("reversed precision: hot ") + ggml_type_name(bm.t_hot) + " (" + std::to_string(amp::amp_format_eff_bpw(bm.t_hot)) + " bpw) is lower than cold " +
                                     ggml_type_name(bm.t_cold) + " (" + std::to_string(amp::amp_format_eff_bpw(bm.t_cold)) + " bpw)");
                if (!allow_ait3) {
                    for (ggml_type ft : { bm.t_hot, bm.t_cold }) {
                        if (ft == GGML_TYPE_AIT2_U2_512 || ft == GGML_TYPE_AIT2_U || ft == GGML_TYPE_AIF25_V3 || ft == GGML_TYPE_AIF25_V3_128 ||
                            ft == GGML_TYPE_AIT3_U2_512 || ft == GGML_TYPE_AIT3_U || ft == GGML_TYPE_AIF35_V3 || ft == GGML_TYPE_AIF35_V3_128)
                            return fail_auto(std::string("--no-ait3 excludes <4-bit rungs but the auto split resolved to ") + ggml_type_name(ft));
                    }
                }
                if (preserve_fp4 && (info.src_type == GGML_TYPE_NVFP4 || info.src_type == GGML_TYPE_MXFP4) && (bm.t_hot != info.src_type && bm.t_cold != info.src_type))
                    return fail_auto(std::string("--preserve-nvfp4 keeps native FP4 experts verbatim but the auto split re-encodes both buckets (") + ggml_type_name(bm.t_hot) + " / " + ggml_type_name(bm.t_cold) + ")");
            }
            if (!emitted_names.insert(bm.hot_name).second ||
                !emitted_names.insert(bm.cold_name).second ||
                (bm.emit_perm && !emitted_names.insert(bm.perm_name).second)) {
                fprintf(stderr, "ERROR: B2 auto duplicate emitted tensor name for '%s'\n", info.name.c_str());
                cleanup_in();
                return 2;
            }
            if (bm.emit_perm) {
                split_vram_overhead_bytes += (uint64_t) bp.n_expert * 2u * sizeof(float);
            }
            n_extra_bucket_tensors += 2 + (bm.emit_perm ? 1 : 0);
            bucket_meta_by_tensor[info.name] = std::move(bm);
        }
    } else if (moe_bucket_split > 0.0 || m5_active) {
        auto step_up_type = [&](ggml_type t, int64_t K) -> ggml_type {
            const bool k512 = (K % 512) == 0;
            const bool ok_aif35 = !(aopts.expert_cache_target && !allow_aif35_experts);
            auto pick = [&](std::initializer_list<ggml_type> cands) -> ggml_type {
                for (ggml_type c : cands) {
                    if (!ok_aif35 && (c == GGML_TYPE_AIF35_V3 || c == GGML_TYPE_AIF35_V3_128)) continue;
                    if (amp::amp_fmt_is_allowed(c, arch, K, allow_exp_formats)) return c;
                }
                return t;
            };
            switch (t) {
                case GGML_TYPE_AIT2_U2_512:  return pick({ GGML_TYPE_AIT3_U2_512, GGML_TYPE_AIF35_V3, GGML_TYPE_AI65NL });
                case GGML_TYPE_AIT2_U:       return pick({ GGML_TYPE_AIT3_U, GGML_TYPE_AIF35_V3, GGML_TYPE_AI65NL });
                case GGML_TYPE_AIF25_V3:
                case GGML_TYPE_AIF25_V3_128: return k512 ? pick({ GGML_TYPE_AIT3_U2_512, GGML_TYPE_AIF35_V3, GGML_TYPE_AIT4_U2_512, GGML_TYPE_AI65NL })
                                                         : pick({ GGML_TYPE_AIF35_V3, GGML_TYPE_AI65NL });
                case GGML_TYPE_AIT3_U2_512:
                case GGML_TYPE_AIT3_U:       return k512 ? pick({ GGML_TYPE_AIF35_V3, GGML_TYPE_AIT4_U2_512, GGML_TYPE_AI65NL })
                                                         : pick({ GGML_TYPE_AIF35_V3, GGML_TYPE_AI65NL });
                case GGML_TYPE_AIF35_V3:
                case GGML_TYPE_AIF35_V3_128: return k512 ? pick({ GGML_TYPE_AIT4V_U2_512, GGML_TYPE_AIT4_U2_512, GGML_TYPE_AI65NL })
                                                         : pick({ GGML_TYPE_AIT4_U, GGML_TYPE_AIT5_U, GGML_TYPE_AI65NL });
                case GGML_TYPE_AIT4_U2_512:
                case GGML_TYPE_AIT4V_U2_512:
                case GGML_TYPE_AIT4_U:       return k512 ? pick({ GGML_TYPE_AIT5V_U2_512, GGML_TYPE_AIT5_U, GGML_TYPE_AI65NL })
                                                         : pick({ GGML_TYPE_AIT5_U, GGML_TYPE_AI65NL });
                case GGML_TYPE_AIT5V_U2_512:
                case GGML_TYPE_AIT5_U:       return GGML_TYPE_AI65NL;
                case GGML_TYPE_AI65NL:       return GGML_TYPE_AI8H;
                default:                     return t;
            }
        };
        auto step_down_type = [&](ggml_type t, int64_t K) -> ggml_type {
            const bool k512 = (K % 512) == 0;
            const bool ok_aif35 = !(aopts.expert_cache_target && !allow_aif35_experts);
            auto pick = [&](std::initializer_list<ggml_type> cands) -> ggml_type {
                for (ggml_type c : cands) {
                    if (!ok_aif35 && (c == GGML_TYPE_AIF35_V3 || c == GGML_TYPE_AIF35_V3_128)) continue;
                    if (amp::amp_fmt_is_allowed(c, arch, K, allow_exp_formats)) return c;
                }
                return t;
            };
            switch (t) {
                case GGML_TYPE_AI8H:         return GGML_TYPE_AI65NL;
                case GGML_TYPE_AI65NL:       return k512 ? pick({ GGML_TYPE_AIT5V_U2_512, GGML_TYPE_AIT5_U, GGML_TYPE_AIT4_U2_512, GGML_TYPE_AIF35_V3, GGML_TYPE_AIT3_U2_512, GGML_TYPE_AIF25_V3 })
                                                         : pick({ GGML_TYPE_AIT5_U, GGML_TYPE_AIF35_V3, GGML_TYPE_AIF25_V3 });
                case GGML_TYPE_AIT5V_U2_512:
                case GGML_TYPE_AIT5_U:       return k512 ? pick({ GGML_TYPE_AIT4V_U2_512, GGML_TYPE_AIT4_U2_512, GGML_TYPE_AIF35_V3, GGML_TYPE_AIF25_V3 })
                                                         : pick({ GGML_TYPE_AIT4_U, GGML_TYPE_AIF35_V3, GGML_TYPE_AIF25_V3 });
                case GGML_TYPE_AIT4_U2_512:
                case GGML_TYPE_AIT4V_U2_512:
                case GGML_TYPE_AIT4_U:       return k512 ? pick({ GGML_TYPE_AIF35_V3, GGML_TYPE_AIT3_U2_512, GGML_TYPE_AIF25_V3 })
                                                         : pick({ GGML_TYPE_AIF35_V3, GGML_TYPE_AIF25_V3 });
                case GGML_TYPE_AIF35_V3:
                case GGML_TYPE_AIF35_V3_128: return k512 ? pick({ GGML_TYPE_AIT3_U2_512, GGML_TYPE_AIF25_V3 })
                                                         : pick({ GGML_TYPE_AIF25_V3 });
                case GGML_TYPE_AIT3_U2_512:
                case GGML_TYPE_AIT3_U:       return GGML_TYPE_AIF25_V3;
                case GGML_TYPE_AIF25_V3:
                case GGML_TYPE_AIF25_V3_128: return k512 ? pick({ GGML_TYPE_AIT2_U2_512 }) : t;
                default:                     return t;
            }
        };
        struct LayerFfnPreflight {
            int64_t n_exp    = -1;
            int64_t k_in     = -1;
            int64_t m_ffn    = -1;
            int     n_gate   = 0;
            int     n_up     = 0;
            int     n_gu     = 0;
            int     n_down   = 0;
        };
        std::unordered_map<int32_t, LayerFfnPreflight> layer_preflight;
        std::unordered_map<int32_t, std::vector<double>> layer_scores;
        std::unordered_map<int32_t, std::string> layer_scores_src; // tensor whose group supplied the ranking counts
        std::unordered_map<int32_t, double> layer_event_total;
        for (const auto & info : alloc_inputs) {
            if (!info.is_moe_3d || info.layer_idx < 0 || info.ne[2] < 2) continue;
            // Skip unobserved / MTP MoE layers in explicit B2 planning & missing-score guard.
            if (m5_mtp_native.count(info.name)) continue;   // --mtp-experts-native tensors are never split or planned; they are copied verbatim
            if ((!info.observed && !m5_active) || (info.role_flags & amp::AMP_ROLE_MTP) != 0u) continue;   // [M5] a plan names its experts even when the .ampcal has no group for them: the weighted-encode guard (missing Hessian) must see them, not skip them
            if (!m5_active && alloc.fixed_tensors.count(info.name) != 0u) continue; // [M5] the plan fixes its expert tensors on purpose; they must still be split
            std::string hn, cn, pn;
            if (!amp::amp_bucket_split_tensor_names(info.name, hn, cn, pn)) continue;
            auto & pf = layer_preflight[info.layer_idx];
            if (pf.n_exp < 0) {
                pf.n_exp = info.ne[2];
            } else if (pf.n_exp != info.ne[2]) {
                fprintf(stderr, "ERROR: B2 preflight failed on layer %d: mismatched expert counts (%lld vs %lld on '%s')\n",
                        info.layer_idx, (long long) pf.n_exp, (long long) info.ne[2], info.name.c_str());
                cleanup_in();
                return 2;
            }
            if (info.name.find(".ffn_gate_up_exps.weight") != std::string::npos) {
                ++pf.n_gu;
                if ((info.ne[1] % 2) != 0) {
                    fprintf(stderr, "ERROR: B2 preflight failed on layer %d: merged gate_up '%s' has odd M=%lld\n",
                            info.layer_idx, info.name.c_str(), (long long) info.ne[1]);
                    cleanup_in();
                    return 2;
                }
                pf.k_in  = info.ne[0];
                pf.m_ffn = info.ne[1] / 2;
            } else if (info.name.find(".ffn_gate_exps.weight") != std::string::npos) {
                ++pf.n_gate;
                if (pf.k_in >= 0 && (pf.k_in != info.ne[0] || pf.m_ffn != info.ne[1])) {
                    fprintf(stderr, "ERROR: B2 preflight failed on layer %d: gate/up shape mismatch on '%s'\n",
                            info.layer_idx, info.name.c_str());
                    cleanup_in();
                    return 2;
                }
                pf.k_in  = info.ne[0];
                pf.m_ffn = info.ne[1];
            } else if (info.name.find(".ffn_up_exps.weight") != std::string::npos) {
                ++pf.n_up;
                if (pf.k_in >= 0 && (pf.k_in != info.ne[0] || pf.m_ffn != info.ne[1])) {
                    fprintf(stderr, "ERROR: B2 preflight failed on layer %d: gate/up shape mismatch on '%s'\n",
                            info.layer_idx, info.name.c_str());
                    cleanup_in();
                    return 2;
                }
                pf.k_in  = info.ne[0];
                pf.m_ffn = info.ne[1];
            } else if (info.name.find(".ffn_down_exps.weight") != std::string::npos) {
                ++pf.n_down;
            } else {
                fprintf(stderr, "ERROR: B2 preflight failed on layer %d: unsupported routed expert tensor '%s'\n",
                        info.layer_idx, info.name.c_str());
                cleanup_in();
                return 2;
            }
            // every projection group of a layer must carry the same raw routing counts as the group used for ranking
            if (have_cal && layer_scores.count(info.layer_idx) != 0 && layer_scores_src.count(info.layer_idx) && layer_scores_src[info.layer_idx] != info.name) {
                const uint32_t gid2 = cal_reader.find_group_for_tensor(info.name);
                if (gid2 != UINT32_MAX) {
                    amp::AmpHessGroupData hg2;
                    auto mit2 = expert_id_maps.find(info.layer_idx);
                    if (mit2 == expert_id_maps.end()) mit2 = expert_id_maps.find(-1);
                    const bool has_map2 = (mit2 != expert_id_maps.end());
                    std::string herr2;
                    if (!cal_reader.load_hess_group_counts(gid2, hg2, &herr2)) {
                        fprintf(stderr, "ERROR: B2 layer %d: failed loading calibration counts for '%s' (group %u): %s\n",
                                info.layer_idx, info.name.c_str(), gid2, herr2.c_str());
                        cleanup_in();
                        return 2;
                    }
                    if (hg2.n_experts == info.ne[2] || (has_map2 && (int64_t) mit2->second.size() == info.ne[2])) {
                        // the ranking scores were gathered through --expert-id-map ; compare the same gathered view
                        const auto & pc2 = !hg2.raw_expert_counts.empty() ? hg2.raw_expert_counts : hg2.expert_counts;
                        const auto & ls  = layer_scores[info.layer_idx];
                        std::vector<double> sc2; std::string gerr2;
                        bool same = (int64_t) pc2.size() == hg2.n_experts &&
                                    amp::amp_gather_expert_scores(pc2, has_map2 ? &mit2->second : nullptr, info.ne[2], sc2, &gerr2) &&
                                    sc2.size() == ls.size();
                        for (size_t e = 0; same && e < ls.size(); ++e) same = sc2[e] == ls[e];
                        if (!same) {
                            fprintf(stderr, "ERROR: B2 layer %d: the routing counts of '%s' differ from those of '%s' used for the hot ranking; the calibration groups of one layer disagree on how often each expert was routed (mixed or partial calibration)\n",
                                    info.layer_idx, info.name.c_str(), layer_scores_src[info.layer_idx].c_str());
                            cleanup_in();
                            return 2;
                        }
                    }
                }
            }
            // [P1-13] Use RAW routing counts (stored separately from Kish n_eff in .ampcal v3) for B2 hot-expert popularity ranking!
            if (have_cal && !m5_active && layer_scores.count(info.layer_idx) == 0) {   // M5 takes membership from the plan, never from popularity
                const uint32_t gid = cal_reader.find_group_for_tensor(info.name);
                if (gid != UINT32_MAX) {
                    amp::AmpHessGroupData hg;
                    auto mit = expert_id_maps.find(info.layer_idx);
                    if (mit == expert_id_maps.end()) mit = expert_id_maps.find(-1);
                    const bool has_map = (mit != expert_id_maps.end());
                    std::string herr;
                    if (!cal_reader.load_hess_group_counts(gid, hg, &herr)) {
                        fprintf(stderr, "ERROR: B2 layer %d: failed loading calibration counts for '%s' (group %u): %s\n",
                                info.layer_idx, info.name.c_str(), gid, herr.c_str());
                        cleanup_in();
                        return 2;
                    }
                    if (hg.n_experts == info.ne[2] || (has_map && (int64_t) mit->second.size() == info.ne[2])) {
                        if (hg.raw_counts_substituted) {
                            if (!allow_low_conf_rank) {
                                fprintf(stderr, "ERROR: B2 layer %d: the .ampcal has no measured raw routing counts (only Kish n_eff copies); hot/cold ranking from it is not routing popularity. Recalibrate, or pass --allow-low-confidence-ranking.\n", info.layer_idx);
                                cleanup_in();
                                return 2;
                            }
                            fprintf(stderr, "WARNING: *** LOW CONFIDENCE RANKING *** layer %d ranked by Kish n_eff copies, not raw routing counts; --allow-low-confidence-ranking given\n", info.layer_idx);
                        }
                        const auto & pop_counts = !hg.raw_expert_counts.empty() ? hg.raw_expert_counts : hg.expert_counts;
                        if ((int64_t) pop_counts.size() == hg.n_experts) {
                            double full_total = 0.0;
                            for (uint64_t c : pop_counts) full_total += (double) c;
                            layer_event_total[info.layer_idx] = full_total;   // events of the WHOLE calibrated layer, before any subset is taken
                            std::vector<double> sc; std::string gerr;
                            if (!amp::amp_gather_expert_scores(pop_counts, has_map ? &mit->second : nullptr, info.ne[2], sc, &gerr)) {
                                fprintf(stderr, "ERROR: B2 layer %d: %s\n", info.layer_idx, gerr.c_str());
                                cleanup_in();
                                return 2;
                            }
                            layer_scores[info.layer_idx] = std::move(sc);
                            layer_scores_src[info.layer_idx] = info.name;
                        }
                    }
                }
            }
        }
        size_t n_b2_missing_scores = 0;
        int32_t first_b2_missing = -1;
        for (const auto & kv : layer_preflight) {
            if (layer_scores.count(kv.first) == 0 && moe_pick.layers.count(kv.first) == 0) {
                if (first_b2_missing < 0) first_b2_missing = kv.first;
                ++n_b2_missing_scores;
            }
        }
        if (n_b2_missing_scores > 0 && !m5_active) { // [M5] the plan carries its own per-expert hot sets; no calibration scores are used
            if (!allow_unranked_experts) {
                fprintf(stderr, "ERROR: --moe-bucket-split requires per-expert calibration scores on all MoE layers; missing routed-expert counts on %zu/%zu layer(s) (first=blk.%d). Refusing silent fallback to raw expert ID order 0..E-1 (recalibrate with routed experts; only --allow-unranked-experts overrides, --allow-unweighted does not).\n",
                        n_b2_missing_scores, layer_preflight.size(), first_b2_missing);
                cleanup_in();
                return 2;
            }
            fprintf(stderr, "WARNING: --moe-bucket-split missing routed-expert scores on %zu/%zu layer(s) (first=blk.%d); falling back to raw expert ID order 0..E-1 due to --allow-unranked-experts\n",
                    n_b2_missing_scores, layer_preflight.size(), first_b2_missing);
        }
        for (const auto & kv : layer_preflight) {
            const auto & pf = kv.second;
            const bool sep_ok = (pf.n_gate == 1 && pf.n_up == 1 && pf.n_gu == 0 && pf.n_down == 1);
            const bool mrg_ok = (pf.n_gate == 0 && pf.n_up == 0 && pf.n_gu == 1 && pf.n_down == 1);
            const bool upo_ok = m5_active && (pf.n_gate == 0 && pf.n_up == 1 && pf.n_gu == 0 && pf.n_down == 1); // squared-ReLU: no gate
            if (!sep_ok && !mrg_ok && !upo_ok) {
                fprintf(stderr, "ERROR: B2 preflight failed on layer %d: incomplete/ambiguous FFN layout (gate=%d up=%d gate_up=%d down=%d)\n",
                        kv.first, pf.n_gate, pf.n_up, pf.n_gu, pf.n_down);
                cleanup_in();
                return 2;
            }
        }
        const size_t align_est = gguf_get_alignment(gf_in);
        std::set<int32_t> perm_emitted;
        std::set<std::string> emitted_names;
        int64_t alloc_bytes_delta = 0;
        int64_t total_bytes_delta = 0;
        for (const auto & info : alloc_inputs) {
            if (!info.is_moe_3d || info.layer_idx < 0 || info.ne[2] < 2 ||
                m5_mtp_native.count(info.name) != 0u ||   // copied verbatim, no plan entry
                (!info.observed && !m5_active) || (info.role_flags & amp::AMP_ROLE_MTP) != 0u ||
                (!m5_active && alloc.fixed_tensors.count(info.name) != 0u)) {
                if (!emitted_names.insert(info.name).second) {
                    fprintf(stderr, "ERROR: duplicate output tensor name '%s'\n", info.name.c_str());
                    cleanup_in();
                    return 2;
                }
                continue;
            }
            std::string hn, cn, pn;
            if (!amp::amp_bucket_split_tensor_names(info.name, hn, cn, pn)) {
                if (!emitted_names.insert(info.name).second) {
                    fprintf(stderr, "ERROR: duplicate output tensor name '%s'\n", info.name.c_str());
                    cleanup_in();
                    return 2;
                }
                continue;
            }
            if (m5_active && bucket_plans_by_layer.count(info.layer_idx) == 0) {
                const amp::AmpM5LayerPlan & lp = m5_plan.layers[m5_layer_pos.at(info.layer_idx)];
                amp::AmpMoeBucketPlan bp;
                bp.layer_idx = lp.layer_idx;
                bp.n_expert  = lp.n_expert;
                bp.n_hot     = lp.n_hot;
                bp.n_cold    = lp.n_cold;
                bp.perm      = lp.perm;
                bucket_plans_by_layer[info.layer_idx] = std::move(bp);
            }
            if (bucket_plans_by_layer.count(info.layer_idx) == 0) {
                amp::AmpMoeBucketPlan bp;
                std::string berr;
                const std::vector<double> empty_scores;
                const auto & sc = layer_scores.count(info.layer_idx) ? layer_scores[info.layer_idx] : empty_scores;
                const auto pick_it = moe_pick.layers.find(info.layer_idx);
                const bool have_pick = (pick_it != moe_pick.layers.end());
                amp::AmpMoeSplitOrder split_order;
                split_order.allow_positional = allow_unranked_experts;
                if (have_pick) { split_order.pick = &pick_it->second; split_order.pick_is_hot = moe_pick.is_hot; }
                if (!have_pick) {
                    std::string why;
                    if (!amp::amp_expert_scores_rank(sc, info.ne[2], &why)) {
                        if (!allow_unranked_experts) {
                            fprintf(stderr, "ERROR: B2 bucket split on layer %d has no usable per-expert scores (%s). Refusing to fall back to expert-ID order "
                                            "(hot = lowest numbers, cold = highest numbers, by number not importance). Recalibrate with routed-expert groups; "
                                            "--allow-unweighted does not override this, only --allow-unranked-experts does.\n", info.layer_idx, why.c_str());
                            cleanup_in();
                            return 2;
                        }
                        fprintf(stderr, "WARNING: *** UNRANKED EXPERTS *** layer %d: %s; --allow-unranked-experts given, hot/cold split by expert ID ORDER, not importance. "
                                        "This is a quality bug unless you meant it.\n", info.layer_idx, why.c_str());
                    }
                }
                if (!amp::amp_plan_moe_2bucket_split(info.layer_idx, info.ne[2], sc, moe_bucket_split,
                                                     GGML_TYPE_COUNT, GGML_TYPE_COUNT, bp, &berr, &split_order)) {
                    fprintf(stderr, "ERROR: B2 bucket plan failed on layer %d: %s\n", info.layer_idx, berr.c_str());
                    cleanup_in();
                    return 2;
                }
                printf("[llama-amp-quantize] [B2] layer %d: hot/cold buckets ordered by %s (%lld hot / %lld cold)\n", info.layer_idx, bp.order_source.c_str(), (long long) bp.n_hot, (long long) bp.n_cold);
                if (!have_pick) {   // is the evidence enough at THIS cutoff? equal-score experts straddling it would be split by expert ID
                    std::string ewhy;
                    amp::AmpRankEvidence ev;
                    bool ev_ok = amp::amp_expert_ranking_evidence(sc, bp.n_hot, ev, &ewhy);
                    if (ev_ok && !allow_unranked_experts) {
                        int64_t topk = 0;
                        const int64_t uk = gguf_find_key(gf_in, (arch + ".expert_used_count").c_str());
                        if (uk >= 0) {
                            switch (gguf_get_kv_type(gf_in, uk)) {
                                case GGUF_TYPE_UINT32: topk = (int64_t) gguf_get_val_u32(gf_in, uk); break;
                                case GGUF_TYPE_INT32:  topk = (int64_t) gguf_get_val_i32(gf_in, uk); break;
                                case GGUF_TYPE_UINT16: topk = (int64_t) gguf_get_val_u16(gf_in, uk); break;
                                default: break;
                            }
                        }
                        ev_ok = amp::amp_routed_events_match(layer_event_total.count(info.layer_idx) ? layer_event_total[info.layer_idx] : ev.events, (double) topk * (double) cal_reader.meta().n_tokens_cal, 0.01, &ewhy);
                    }
                    printf("[llama-amp-quantize] B2 layer %d ranking evidence: %lld zero-hit experts, %lld tied across the hot/cold cutoff (%lld hot / %lld cold by ID), %.0f routed events%s%s\n",
                           info.layer_idx, (long long) ev.n_zero, (long long) ev.tie_size, (long long) ev.tie_in_hot, (long long) ev.tie_in_cold, ev.events, ev_ok ? "" : "  INSUFFICIENT: ", ev_ok ? "" : ewhy.c_str());
                    if (!ev_ok && !allow_unranked_experts) {
                        if (!allow_low_conf_rank) {
                            fprintf(stderr, "ERROR: B2 bucket split on layer %d: insufficient ranking evidence (%s). Calibrate more tokens; --allow-low-confidence-ranking overrides.\n", info.layer_idx, ewhy.c_str());
                            cleanup_in();
                            return 2;
                        }
                        fprintf(stderr, "WARNING: *** LOW CONFIDENCE RANKING *** layer %d: %s; --allow-low-confidence-ranking given\n", info.layer_idx, ewhy.c_str());
                    }
                }
                bucket_plans_by_layer[info.layer_idx] = std::move(bp);
            }
            const auto & bp = bucket_plans_by_layer[info.layer_idx];
            const ggml_type base_dt = alloc.target_types.at(info.name);
            const ggml_type req_hot  = (moe_bucket_hot_override  != GGML_TYPE_COUNT) ? moe_bucket_hot_override  : step_up_type(base_dt, info.ne[0]);
            const ggml_type req_cold = (moe_bucket_cold_override != GGML_TYPE_COUNT) ? moe_bucket_cold_override : step_down_type(base_dt, info.ne[0]);
            BucketTensorMeta bm;
            bm.layer_idx = info.layer_idx;
            bm.hot_name  = hn;
            bm.cold_name = cn;
            bm.perm_name = pn;
            if (m5_active) {
                // Tier types are taken as written: a shape that does not fit was already refused with a plain message.
                bm.m5      = true;
                bm.m5_kind = m5_expert_kind(info.name);
                bm.t_hot   = (bm.m5_kind == 1) ? m5_hot.t_up  : m5_hot.t_down;
                bm.t_cold  = (bm.m5_kind == 1) ? m5_cold.t_up : m5_cold.t_down;
                bm.emit_perm = (bm.m5_kind == 1);
                perm_emitted.insert(info.layer_idx);
                if (m5_hot.repack)  bm.scale_hot_name  = hn.substr(0, hn.size() - std::string(".weight").size()) + ".scale";
                if (m5_cold.repack) bm.scale_cold_name = cn.substr(0, cn.size() - std::string(".weight").size()) + ".scale";
            } else {
            bm.t_hot     = amp::amp_resolve_compatible_type(req_hot,  info.ne[0], info.ne[1], info.ne[2], info.src_type, allow_exp_formats, arch);
            bm.t_cold    = amp::amp_resolve_compatible_type(req_cold, info.ne[0], info.ne[1], info.ne[2], info.src_type, allow_exp_formats, arch);
            bm.emit_perm = perm_emitted.insert(info.layer_idx).second;
            {
                auto fail_b2 = [&](const std::string & m) { fprintf(stderr, "ERROR: B2 '%s': %s\n", info.name.c_str(), m.c_str()); cleanup_in(); return 2; };
                if (bm.t_hot == GGML_TYPE_COUNT || bm.t_cold == GGML_TYPE_COUNT) {
                    return fail_b2("requested hot/cold format (" + std::string(ggml_type_name(req_hot)) + " / " + std::string(ggml_type_name(req_cold)) +
                                   ") is disallowed or incompatible for K=" + std::to_string((long long) info.ne[0]));
                }
                for (ggml_type ft : { bm.t_hot, bm.t_cold }) {
                    std::string pol_err;
                    if (!amp::amp_fmt_is_allowed(ft, arch, info.ne[0], allow_exp_formats, &pol_err)) {
                        return fail_b2(pol_err);
                    }
                }
                if (moe_bucket_hot_override != GGML_TYPE_COUNT && bm.t_hot != moe_bucket_hot_override)
                    return fail_b2(std::string("--moe-bucket-hot-type ") + ggml_type_name(moe_bucket_hot_override) + " does not fit this tensor [" + std::to_string(info.ne[0]) + " x " + std::to_string(info.ne[1]) +
                                   "] and would be silently re-typed to " + ggml_type_name(bm.t_hot) + "; choose a type that fits");
                if (moe_bucket_cold_override != GGML_TYPE_COUNT && bm.t_cold != moe_bucket_cold_override)
                    return fail_b2(std::string("--moe-bucket-cold-type ") + ggml_type_name(moe_bucket_cold_override) + " does not fit this tensor [" + std::to_string(info.ne[0]) + " x " + std::to_string(info.ne[1]) +
                                   "] and would be silently re-typed to " + ggml_type_name(bm.t_cold) + "; choose a type that fits");
                if (bm.t_hot == bm.t_cold)
                    return fail_b2(std::string("hot and cold resolve to the same type ") + ggml_type_name(bm.t_hot) + " (base " + ggml_type_name(base_dt) + " has no distinct step up/down, or the overrides coincide): the split would buy nothing");
                if (amp::amp_format_eff_bpw(bm.t_hot) + 1e-6 < amp::amp_format_eff_bpw(bm.t_cold))
                    return fail_b2(std::string("reversed precision: hot ") + ggml_type_name(bm.t_hot) + " (" + std::to_string(amp::amp_format_eff_bpw(bm.t_hot)) + " bpw) is lower than cold " +
                                   ggml_type_name(bm.t_cold) + " (" + std::to_string(amp::amp_format_eff_bpw(bm.t_cold)) + " bpw)");
                if (!allow_ait3) {
                    for (ggml_type ft : { bm.t_hot, bm.t_cold }) {
                        if (ft == GGML_TYPE_AIT2_U2_512 || ft == GGML_TYPE_AIT2_U || ft == GGML_TYPE_AIF25_V3 || ft == GGML_TYPE_AIF25_V3_128 ||
                            ft == GGML_TYPE_AIT3_U2_512 || ft == GGML_TYPE_AIT3_U || ft == GGML_TYPE_AIF35_V3 || ft == GGML_TYPE_AIF35_V3_128)
                            return fail_b2(std::string("--no-ait3 excludes <4-bit rungs but the split resolved to ") + ggml_type_name(ft));
                    }
                }
                if (preserve_fp4 && (info.src_type == GGML_TYPE_NVFP4 || info.src_type == GGML_TYPE_MXFP4) && (bm.t_hot != info.src_type && bm.t_cold != info.src_type))
                    return fail_b2(std::string("--preserve-nvfp4 keeps native FP4 experts verbatim but the split re-encodes both buckets (") + ggml_type_name(bm.t_hot) + " / " + ggml_type_name(bm.t_cold) + ")");
            }
            }
            if (!emitted_names.insert(bm.hot_name).second ||
                !emitted_names.insert(bm.cold_name).second ||
                (bm.emit_perm && !emitted_names.insert(bm.perm_name).second) ||
                (!bm.scale_hot_name.empty() && !emitted_names.insert(bm.scale_hot_name).second) ||
                (!bm.scale_cold_name.empty() && !emitted_names.insert(bm.scale_cold_name).second)) {
                fprintf(stderr, "ERROR: B2 duplicate emitted tensor name for '%s'\n", info.name.c_str());
                cleanup_in();
                return 2;
            }

            const uint64_t orig_b = m5_active ? 0u : (uint64_t) amp::amp_exact_tensor_nbytes(base_dt, info.ne[0], info.ne[1], info.ne[2]);
            const uint64_t hot_b  = (uint64_t) amp::amp_exact_tensor_nbytes(bm.t_hot,  info.ne[0], info.ne[1], bp.n_hot);
            const uint64_t cold_b = (uint64_t) amp::amp_exact_tensor_nbytes(bm.t_cold, info.ne[0], info.ne[1], bp.n_cold);
            const uint64_t perm_b = bm.emit_perm ? (uint64_t) GGML_PAD((size_t) bp.n_expert * sizeof(uint16_t), align_est) : 0u;
            const uint64_t orig_padded  = (uint64_t) GGML_PAD(orig_b, align_est);
            const uint64_t split_padded = (uint64_t) GGML_PAD(hot_b, align_est) + (uint64_t) GGML_PAD(cold_b, align_est) + perm_b;
            if (!m5_active) { // [M5] the plan's bytes are already inside the allocation as external_fixed_bytes
                total_bytes_delta += (int64_t) split_padded - (int64_t) orig_padded;
                alloc_bytes_delta += (int64_t) (hot_b + cold_b + perm_b) - (int64_t) orig_b;
            }
            if (bm.emit_perm) {
                split_vram_overhead_bytes += (uint64_t) bp.n_expert * 2u * sizeof(float);
            }
            const std::string base_name = ggml_type_name(base_dt);
            auto fit = final_format_counts.find(base_name);
            if (fit != final_format_counts.end() && fit->second > 0) {
                if (--fit->second == 0) final_format_counts.erase(fit);
            }
            final_format_counts[ggml_type_name(bm.t_hot)]  += 1u;
            final_format_counts[ggml_type_name(bm.t_cold)] += 1u;

            n_extra_bucket_tensors += 2 + (bm.emit_perm ? 1 : 0) + (bm.scale_hot_name.empty() ? 0 : 1) + (bm.scale_cold_name.empty() ? 0 : 1);
            bucket_meta_by_tensor[info.name] = std::move(bm);
        }
        if (bucket_plans_by_layer.empty()) {
            fprintf(stderr, "ERROR: a bucket split was requested (%s) but this model has no routed-expert tensors it can split (already bucketed, or an unsupported expert layout); nothing would be split. Refusing to report success\n",
                    m5_active ? "--m5-plan" : "--moe-bucket-split");
            cleanup_in();
            return 2;
        }
        if (!dump_plan_path.empty()) {
            // --dump-plan above is written before the split; this companion file is the FINAL resolved manifest (membership, actual types)
            const fs::path mp = fs::path(dump_plan_path + ".split");
            const fs::path mtmp = amp::make_unique_tmp_path(mp);
            bool mok = true;
            {
                std::ofstream mo(mtmp, std::ios::trunc);
                mo << "# resolved bucket split (after planning): layer lines give hot/cold membership by original expert id (H hot, C cold) and slot permutation; tensor lines give the final types\n";
                mo << "# policy: " << (m5_active ? "m5-plan " + m5_plan_path : "moe-bucket-split " + std::to_string(moe_bucket_split)) << " nvfp4_shift=" << m5_shift_str << " inexact=" << m5_inexact_str << " no_ait3=" << (allow_ait3 ? 0 : 1) << "\n";
                std::set<int32_t> ls_;
                for (const auto & kv : bucket_plans_by_layer) ls_.insert(kv.first);
                for (int32_t li : ls_) {
                    const auto & bp = bucket_plans_by_layer.at(li);
                    std::string hc((size_t) bp.n_expert, 'H');
                    for (int64_t e = 0; e < bp.n_expert && (size_t) e < bp.perm.size(); ++e) if (bp.perm[(size_t) e] & 0x8000u) hc[(size_t) e] = 'C';
                    mo << "layer " << li << " n_expert " << bp.n_expert << " n_hot " << bp.n_hot << " n_cold " << bp.n_cold << " " << hc << "\n";
                }
                for (const auto & info : alloc_inputs) {
                    auto bit = bucket_meta_by_tensor.find(info.name);
                    if (bit == bucket_meta_by_tensor.end()) continue;
                    mo << "tensor " << info.name << " hot " << bit->second.hot_name << " " << ggml_type_name(bit->second.t_hot) << " cold " << bit->second.cold_name << " " << ggml_type_name(bit->second.t_cold) << "\n";
                }
                mok = (bool) mo;
            }
            if (!mok || !amp::atomic_replace_file(mtmp, mp)) {
                std::error_code mec; fs::remove(mtmp, mec);
                fprintf(stderr, "ERROR: cannot write the resolved split manifest '%s'\n", mp.string().c_str());
                cleanup_in();
                return 2;
            }
            printf("[llama-amp-quantize] Wrote the resolved split manifest to '%s'\n", mp.string().c_str());
        }
        if (n_extra_bucket_tensors > 0) {
            final_total_bytes = (uint64_t) std::max<int64_t>(0, (int64_t) final_total_bytes + total_bytes_delta);
            final_alloc_bytes = (uint64_t) std::max<int64_t>(0, (int64_t) final_alloc_bytes + alloc_bytes_delta);
            if (alloc.alloc_param_count > 0.0) {
                final_effective_bpw = 8.0 * (double) final_alloc_bytes / alloc.alloc_param_count;
            }
        }
    }

    if (alloc.host_bytes) {
        printf("[llama-amp-quantize] Host tables %.2f GiB (%s in plan total, token_embd %s)\n",
               (double) alloc.host_bytes / 1073741824.0, target_bytes ? "included" : "excluded",
               aopts.host_embd ? "host" : "device");
    }
    printf("[llama-amp-quantize] Plan for arch='%s' (%lld tensors): effective=%.3f bpw | total=%.2f GiB (budget=%.2f GiB)\n",
           arch.c_str(), (long long) n_in, final_effective_bpw,
           (double) final_total_bytes / (1024.0 * 1024.0 * 1024.0),
           (double) alloc.budget_bytes / (1024.0 * 1024.0 * 1024.0));
    if (!bucket_plans_by_layer.empty()) {
        if (m5_active) {
            printf("[llama-amp-quantize] [B2] Static 2-bucket split active on %zu MoE layers (per-expert M5 plan, hot count varies by layer, +%llu B runtime maps)\n",
                   bucket_plans_by_layer.size(), (unsigned long long) split_vram_overhead_bytes);
        } else if (moe_bucket_auto) {
            printf("[llama-amp-quantize] [B2] Joint MCKP --moe-bucket-auto split active on %zu MoE layers (+%llu B runtime maps)\n",
                   bucket_plans_by_layer.size(), (unsigned long long) split_vram_overhead_bytes);
        } else if (moe_bucket_split == 0.0) {
            printf("[llama-amp-quantize] [B2] Global allocator per-expert split active on %zu MoE layers (+%llu B runtime maps)\n",
                   bucket_plans_by_layer.size(), (unsigned long long) split_vram_overhead_bytes);
        } else {
            printf("[llama-amp-quantize] [B2] Static 2-bucket split active on %zu MoE layers (hot_frac=%.2f, +%llu B runtime maps)\n",
                   bucket_plans_by_layer.size(), moe_bucket_split, (unsigned long long) split_vram_overhead_bytes);
        }
    }
    printf("[llama-amp-quantize] Format mix:");
    for (const auto & kv : final_format_counts) {
        printf(" %s=%u", kv.first.c_str(), kv.second);
    }
    printf("\n");

    // [P1-14] Enforce explicit byte AND VRAM budgets post-split (including alignment + perm payload; runtime maps in VRAM).
    if (!bucket_plans_by_layer.empty() && alloc.budget_bytes > 0) {
        const uint64_t total_with_maps = final_total_bytes + split_vram_overhead_bytes;
        const uint64_t hdr_headroom = (vram_mib > 0 || target_bytes > 0) ? aopts.header_reserve_bytes : 0ULL;
        const uint64_t usable_budget = (alloc.budget_bytes > hdr_headroom) ? (alloc.budget_bytes - hdr_headroom) : 0ULL;
        if (vram_mib > 0 && total_with_maps > usable_budget) {
            fprintf(stderr, "ERROR: B2 bucket split total (%.2f GiB including runtime maps) exceeds usable VRAM weight budget (%.2f GiB after %.1f MiB header reserve); adjust --moe-bucket-split or bucket types\n",
                    (double) total_with_maps / (1024.0 * 1024.0 * 1024.0),
                    (double) usable_budget / (1024.0 * 1024.0 * 1024.0),
                    (double) hdr_headroom / (1024.0 * 1024.0));
            cleanup_in();
            return 2;
        }
        if (vram_mib == 0 && target_bytes > 0 && final_total_bytes > usable_budget) {
            fprintf(stderr, "ERROR: B2 bucket split total (%.2f MiB) exceeds explicit --target-bytes usable budget (%.2f MiB after %.1f MiB header reserve); adjust --moe-bucket-split or bucket types\n",
                    (double) final_total_bytes / (1024.0 * 1024.0),
                    (double) usable_budget / (1024.0 * 1024.0),
                    (double) hdr_headroom / (1024.0 * 1024.0));
            cleanup_in();
            return 2;
        }
        if (vram_mib == 0 && target_bytes == 0 && total_with_maps > alloc.budget_bytes) {
            fprintf(stderr, "WARNING: B2 bucket split total (%.2f GiB, %.3f bpw) exceeds target budget (%.2f GiB, %.3f bpw); adjust --moe-bucket-split or bucket types if strict size is required\n",
                    (double) total_with_maps / (1024.0 * 1024.0 * 1024.0), final_effective_bpw,
                    (double) alloc.budget_bytes / (1024.0 * 1024.0 * 1024.0), target_bpw);
        }
    }

    // Rate-distortion floor meter + phase 1 of the two-phase scalar-sketch -> trellis encode. Runs on the final plan
    // (after --plan-file, budget and bucket checks), before anything slow starts.
    {
        bool any_slow = false;
        for (const auto & info : alloc_inputs) {
            const auto hp = hilo_plans.find(info.name);
            for (const ggml_type dt : { alloc.target_types.at(info.name), hp != hilo_plans.end() ? hp->second.type_lo : GGML_TYPE_COUNT }) {
                if (ai4_v3_is_aitk_type(dt) || ggml_is_aif25_v3(dt) || ggml_is_aif35_v3(dt)) { any_slow = true; }
            }
        }
        std::vector<amp::AmpFloorTensor> fm;
        std::vector<int64_t> fm_k;
        size_t fm_skipped_buckets = 0;
        for (const auto & info : alloc_inputs) {
            if (info.ne[1] <= 1) continue;   // 1D norms / biases
            const ggml_type dt = alloc.target_types.at(info.name);
            const int64_t E3 = std::max<int64_t>(1, info.ne[2]) * std::max<int64_t>(1, info.ne[3]);
            amp::AmpFloorTensor ft;
            ft.name   = info.name;
            ft.params = (double) info.ne[0] * (double) info.ne[1] * (double) E3;
            ft.type   = dt;
            ft.bytes  = (double) amp::amp_exact_tensor_nbytes(dt, info.ne[0], info.ne[1], E3);
            if (const auto bit = bucket_meta_by_tensor.find(info.name); bit != bucket_meta_by_tensor.end()) {
                // a hot/cold expert split is metered as a two-format mix over uniform experts: the floor model has no per-expert sensitivity
                const auto & bm  = bit->second;
                const auto   bpl = bucket_plans_by_layer.find(bm.layer_idx);
                if (bpl == bucket_plans_by_layer.end() || bpl->second.n_expert != info.ne[2] || bpl->second.n_hot < 0 || bpl->second.n_hot > bpl->second.n_expert ||
                    bm.t_hot == GGML_TYPE_COUNT || bm.t_cold == GGML_TYPE_COUNT) {
                    ++fm_skipped_buckets;
                    continue;
                }
                const int64_t n_hot = bpl->second.n_hot;
                ft.type         = bm.t_hot;
                ft.type_lo      = bm.t_cold;
                ft.hi_frac      = (double) n_hot / (double) info.ne[2];
                ft.expert_split = true;
                ft.bytes        = (double) (amp::amp_exact_tensor_nbytes(bm.t_hot, info.ne[0], info.ne[1], n_hot) +
                                            amp::amp_exact_tensor_nbytes(bm.t_cold, info.ne[0], info.ne[1], info.ne[2] - n_hot));
            } else if (const auto hp = hilo_plans.find(info.name); hp != hilo_plans.end()) {
                ft.type_lo = hp->second.type_lo;
                ft.hi_frac = (double) hp->second.m_hi / (double) amp::amp_hilo_packed_rows(info.ne[1]);
                ft.bytes   = (double) amp::amp_hilo_exact_bytes(hp->second.type_hi, hp->second.type_lo, info.ne[0], info.ne[1],
                                                                 hp->second.m_hi, E3, hp->second.per_expert);
                const auto rit = row_sens_by_tensor.find(info.name);
                if (rit != row_sens_by_tensor.end() && rit->second.size() == (size_t) info.ne[1]) {
                    ft.hi_sens_share = amp::amp_hilo_sens_share(rit->second, info.ne[1], hp->second.m_hi);
                }
            }
            fm.push_back(ft);
            fm_k.push_back(info.ne[0]);
        }
        amp::AmpFloorOptions fopt;
        fopt.measured_total = floor_measured_kld;
        if (!alloc_sens_path.empty()) {
            fopt.sens_override = aopts.sens_override;
        }
        if (!floor_sens_path.empty()) {
            std::string ferr;
            if (!amp::amp_floor_load_sens(floor_sens_path, fopt.sens_override, &ferr)) {
                fprintf(stderr, "ERROR: --floor-sens: %s\n", ferr.c_str());
                cleanup_in();
                return 2;
            }
        }
        if (floor_sens_path.empty() && have_cal && !cal_reader.meta().probes.empty()) {
            // Stage 1 handoff: the --cal probes are measured per-tensor sensitivities; use them instead of the group priors.
            std::unordered_map<std::string, double> fm_params;
            for (const auto & ft : fm) fm_params[ft.name] = ft.params;
            std::vector<amp::AmpFloorProbe> fpr;
            for (const auto & p : cal_reader.meta().probes) {
                if (p.is_measured_ok()) fpr.push_back(amp::amp_floor_probe(p));
            }
            std::vector<amp::AmpFloorProbeSens> fsens;
            std::string ferr;
            if (amp::amp_floor_sens_from_probes(fpr, fm_params, fsens, &ferr)) {
                for (const auto & x : fsens) fopt.sens_override[x.name] = x.sens;
                printf("[floor-meter] sensitivities: %zu/%zu metered tensors from measured --cal probes (rest: group priors)\n",
                       fsens.size(), fm.size());
            } else {
                printf("[floor-meter] sensitivities: group priors (--cal probes unusable: %s)\n", ferr.c_str());
            }
        }
        const bool show_meter = floor_meter_mode > 0 || (floor_meter_mode == 0 && (any_slow || dry_run || scalar_sketch));
        if (show_meter && !fm.empty()) {
            const amp::AmpFloorReport frep = amp::amp_floor_meter(fm, fopt);
            amp::amp_floor_print(frep, stdout, floor_meter_tensors);
            if (fm_skipped_buckets) printf("[floor-meter] %zu hot/cold bucketed expert tensors not metered\n", fm_skipped_buckets);
            fflush(stdout);
        }
        if (scalar_sketch) {
            if (out_path.empty()) {
                fprintf(stderr, "ERROR: --scalar-sketch needs --out (it writes <out>.trellis-plan.txt next to the sketch)\n");
                cleanup_in();
                return 2;
            }
            // Exact trellis plan for phase 2, written before any type is swapped.
            const fs::path tp_p(out_path + ".trellis-plan.txt");
            const fs::path tp_tmp = amp::make_unique_tmp_path(tp_p);
            {
                std::ofstream tofs(tp_tmp, std::ios::binary | std::ios::trunc);
                for (const auto & info : alloc_inputs) {
                    const auto hp = hilo_plans.find(info.name);
                    tofs << info.name << " " << (hp != hilo_plans.end() ? amp::amp_hilo_spec_str(hp->second.type_hi, hp->second.m_hi, hp->second.type_lo)
                                                                         : std::string(ggml_type_name(alloc.target_types.at(info.name)))) << "\n";
                }
                tofs.flush();
                std::string terr;
                if (!tofs.good() || (tofs.close(), !amp::atomic_replace_file(tp_tmp, tp_p, &terr))) {
                    std::error_code ec; fs::remove(tp_tmp, ec);
                    fprintf(stderr, "ERROR: --scalar-sketch: cannot write '%s'\n", tp_p.string().c_str());
                    cleanup_in();
                    return 2;
                }
            }
            std::vector<amp::AmpFloorTensor> fm_sk = fm;
            std::unordered_map<std::string, size_t> fm_idx;
            for (size_t i = 0; i < fm.size(); ++i) fm_idx[fm[i].name] = i;
            uint32_t n_sw = 0, n_keep = 0;
            uint64_t bytes_tr = 0, bytes_sk = 0;
            for (const auto & info : alloc_inputs) {
                const ggml_type dt = alloc.target_types.at(info.name);
                const auto fit = fm_idx.find(info.name);
                amp::AmpFloorTensor * fsk = fit != fm_idx.end() ? &fm_sk[fit->second] : nullptr;
                const bool slow = ai4_v3_is_aitk_type(dt) || ggml_is_aif25_v3(dt) || ggml_is_aif35_v3(dt);
                const int64_t E3 = std::max<int64_t>(1, info.ne[2]) * std::max<int64_t>(1, info.ne[3]);
                if (const auto hp = hilo_plans.find(info.name); hp != hilo_plans.end()) {
                    // a sketch has no HiLo tensors: the bulk rows' twin covers the whole tensor (the trellis plan above keeps the split)
                    const HiloPlan h = hp->second;
                    ggml_type tw_hi = GGML_TYPE_COUNT, tw_lo = GGML_TYPE_COUNT, mono = GGML_TYPE_COUNT;
                    amp::amp_hilo_sketch_twins(h.type_hi, h.type_lo, info.ne[0], tw_hi, tw_lo, mono);
                    ggml_type one = tw_lo;
                    if (amp::amp_exact_tensor_nbytes(one, info.ne[0], info.ne[1], E3) > 0) {
                        ++n_sw;
                    } else {
                        ++n_keep;
                        one = amp::amp_exact_tensor_nbytes(h.type_lo, info.ne[0], info.ne[1], E3) > 0 ? h.type_lo : h.type_hi;
                    }
                    bytes_tr += amp::amp_hilo_exact_bytes(h.type_hi, h.type_lo, info.ne[0], info.ne[1], h.m_hi, E3, h.per_expert);
                    bytes_sk += amp::amp_exact_tensor_nbytes(one, info.ne[0], info.ne[1], E3);
                    alloc.target_types[info.name] = one;
                    if (fsk) { fsk->type = one; fsk->type_lo = GGML_TYPE_COUNT; fsk->bytes = 0.0; }
                    hilo_plans.erase(hp);
                    continue;
                }
                if (slow && !bucket_meta_by_tensor.count(info.name)) {
                    const ggml_type tw = amp::amp_scalar_sketch_twin(dt, info.ne[0]);
                    if (tw != GGML_TYPE_COUNT && amp::amp_exact_tensor_nbytes(tw, info.ne[0], info.ne[1], E3) > 0) {
                        bytes_tr += amp::amp_exact_tensor_nbytes(dt, info.ne[0], info.ne[1], E3);
                        bytes_sk += amp::amp_exact_tensor_nbytes(tw, info.ne[0], info.ne[1], E3);
                        alloc.target_types[info.name] = tw;
                        if (fsk) { fsk->type = tw; fsk->bytes = 0.0; }
                        ++n_sw;
                    } else {
                        ++n_keep;
                    }
                }
            }
            const double ratio = amp::amp_floor_plan_ratio(fm_sk, fm, fopt);
            printf("[scalar-sketch] PHASE 1: %u trellis/lattice tensors -> k-quant twins (%.3f GiB trellis -> %.3f GiB sketch), "
                   "%u kept (no twin fits K). Output marked DRAFT.\n",
                   n_sw, bytes_tr / 1073741824.0, bytes_sk / 1073741824.0, n_keep);
            printf("[scalar-sketch] Projected trellis/sketch error ratio %.3f (Gaussian SQNR; LDLQ gains are not modeled, so "
                   "calibrate once per model: one trellis + one sketch KLD of the same plan).\n", ratio);
            printf("[scalar-sketch] PHASE 2 (exact trellis plan): rerun the same command with --plan-file %s and without --scalar-sketch\n",
                   tp_p.string().c_str());
            fflush(stdout);
        }
    }

    // Defense-in-depth final emission gate: enforce centralized amp_fmt_is_allowed across ALL output tensors
    // (ordinary tensors including verbatim passthrough, --plan-file overrides, auto/static B2 buckets, and M5 tiers).
    for (const auto & info : alloc_inputs) {
        auto bit = bucket_meta_by_tensor.find(info.name);
        if (bit != bucket_meta_by_tensor.end()) {
            const auto & bm = bit->second;
            for (ggml_type ft : { bm.t_hot, bm.t_cold }) {
                if (ft == (ggml_type) 145) {
                    fprintf(stderr, "ERROR: final emission blocked on bucketed tensor '%s': %s (type 145) does not have a native Vernier encoder yet\n",
                            info.name.c_str(), ggml_type_name(ft));
                    cleanup_in();
                    return 2;
                }
                std::string pol_err;
                if (!amp::amp_fmt_is_allowed(ft, arch, info.ne[0], allow_exp_formats, &pol_err)) {
                    fprintf(stderr, "ERROR: final emission blocked on bucketed tensor '%s': %s\n",
                            info.name.c_str(), pol_err.c_str());
                    cleanup_in();
                    return 2;
                }
            }
        } else {
            const auto hp = hilo_plans.find(info.name);
            for (const ggml_type dt : { alloc.target_types.at(info.name), hp != hilo_plans.end() ? hp->second.type_lo : GGML_TYPE_COUNT }) {
                if (dt == GGML_TYPE_COUNT) {
                    continue;
                }
                if (dt == (ggml_type) 145) {
                    fprintf(stderr, "ERROR: final emission blocked on tensor '%s': %s (type 145) does not have a native Vernier encoder yet\n",
                            info.name.c_str(), ggml_type_name(dt));
                    cleanup_in();
                    return 2;
                }
                std::string pol_err;
                if (!amp::amp_fmt_is_allowed(dt, arch, info.ne[0], allow_exp_formats, &pol_err)) {
                    fprintf(stderr, "ERROR: final emission blocked on tensor '%s': %s\n",
                            info.name.c_str(), pol_err.c_str());
                    cleanup_in();
                    return 2;
                }
            }
        }
        if (bit != bucket_meta_by_tensor.end() && hilo_plans.count(info.name)) {
            fprintf(stderr, "ERROR: '%s' is both a hot/cold expert bucket and a HiLo row split\n", info.name.c_str());
            cleanup_in();
            return 2;
        }
    }

    bool yaqa_noop_overridden = false;
    // Fail-fast YAQA startup coverage check (runs on --dry-run too, before any GGUF creation or GPU encode spend).
    // Evaluates planned formats against .ampyaqa TOC metadata so silent no-ops cannot burn multi-hour encodes.
    if (have_yaqa) {
        struct AmpYaqaCoveragePlan {
            uint64_t eligible_tensors       = 0;
            uint64_t eligible_slices        = 0;
            uint64_t dense_eligible_slices  = 0;
            uint64_t full_a_slices          = 0;
            uint64_t moe_shared_full_slices = 0;
            uint64_t diag_rw_eff_slices     = 0;
            uint64_t b_fallback_slices      = 0;
            uint64_t row_w_invariant_slices = 0;
            uint64_t noop_slices            = 0;
            uint64_t moe_diag_noop_slices   = 0;
            uint64_t dense_diag_noop_slices = 0;
        };
        auto is_row_w_invariant_fmt = [](ggml_type t) -> bool {
            return ggml_is_aitvl(t) ||
                   t == GGML_TYPE_AIT4V_U2_512 ||
                   t == GGML_TYPE_AIT5V_U2_512 ||
                   t == GGML_TYPE_AI65NL ||
                   t == GGML_TYPE_AI8H;
        };
        AmpYaqaCoveragePlan cov;
        auto tally_slice_cov = [&](const std::string & tname, ggml_type stype, int64_t n_sl, bool is_moe, bool has_full_a, bool has_moe_shared_full_a, bool has_diag_a, bool has_cal_b_for_slice) -> bool {
            if (n_sl <= 0 || !ai4_v3_is_v3_type(stype)) return false;
            if (has_full_a) {
                cov.full_a_slices += (uint64_t) n_sl;
                if (has_moe_shared_full_a) cov.moe_shared_full_slices += (uint64_t) n_sl;
            } else if (has_diag_a && ai4_v3_supports_row_w(stype)) {
                cov.diag_rw_eff_slices += (uint64_t) n_sl;
            } else if (!has_cal_b_for_slice && !amp::amp_is_unaligned_moe_name(tname) && yaqa_reader.tensor_has_b(tname)) {
                cov.b_fallback_slices += (uint64_t) n_sl;
            } else if (has_diag_a && is_row_w_invariant_fmt(stype)) {
                if (is_moe) {
                    cov.row_w_invariant_slices += (uint64_t) n_sl;
                } else {
                    // Dense tensor downgraded to diag-only A (e.g., M > max_yaqa_m) on a row_w-invariant format:
                    // treat as a silent YAQA skip so oversized dense tensors fail closed unless --allow-yaqa-noop.
                    cov.noop_slices += (uint64_t) n_sl;
                    cov.dense_diag_noop_slices += (uint64_t) n_sl;
                }
            } else {
                cov.noop_slices += (uint64_t) n_sl;
                if (is_moe) cov.moe_diag_noop_slices += (uint64_t) n_sl;
                else        cov.dense_diag_noop_slices += (uint64_t) n_sl;
            }
            cov.eligible_slices += (uint64_t) n_sl;
            if (!is_moe) cov.dense_eligible_slices += (uint64_t) n_sl;
            return true;
        };
        for (const auto & info : alloc_inputs) {
            if (!yaqa_reader.has_tensor(info.name)) continue;
            const bool is_moe = (info.is_moe_3d || info.ne[2] > 1);
            const bool has_full_a = yaqa_reader.tensor_has_full_a(info.name);
            const bool has_moe_shared_full_a = yaqa_reader.tensor_has_moe_shared_full_a(info.name);
            const bool has_diag_a = yaqa_reader.tensor_has_diag_a(info.name);
            const bool has_cal_b = have_cal && (cal_reader.find_group_for_tensor(info.name) != UINT32_MAX);
            bool any_elig = false;
            auto bit = bucket_meta_by_tensor.find(info.name);
            if (bit != bucket_meta_by_tensor.end()) {
                const auto & bm = bit->second;
                const auto & bp = bucket_plans_by_layer.at(bm.layer_idx);
                const bool hot_m5_src  = bm.m5 && (m5_hot.native  || m5_hot.repack);
                const bool cold_m5_src = bm.m5 && (m5_cold.native || m5_cold.repack);
                if (!hot_m5_src)  any_elig |= tally_slice_cov(info.name, bm.t_hot,  bp.n_hot,  is_moe, has_full_a, has_moe_shared_full_a, has_diag_a, has_cal_b);
                if (!cold_m5_src) any_elig |= tally_slice_cov(info.name, bm.t_cold, bp.n_cold, is_moe, has_full_a, has_moe_shared_full_a, has_diag_a, has_cal_b);
            } else {
                const auto hpit = hilo_plans.find(info.name);
                if (hpit != hilo_plans.end()) {
                    const auto & hp = hpit->second;
                    const int64_t n_sl = std::max<int64_t>(1, info.ne[2]);
                    any_elig |= tally_slice_cov(info.name, hp.type_hi, n_sl, is_moe, has_full_a, has_moe_shared_full_a, has_diag_a, has_cal_b);
                    any_elig |= tally_slice_cov(info.name, hp.type_lo, n_sl, is_moe, has_full_a, has_moe_shared_full_a, has_diag_a, has_cal_b);
                } else {
                    const ggml_type dt = alloc.target_types.at(info.name);
                    const int64_t n_sl = std::max<int64_t>(1, info.ne[2]);
                    any_elig |= tally_slice_cov(info.name, dt, n_sl, is_moe, has_full_a, has_moe_shared_full_a, has_diag_a, has_cal_b);
                }
            }
            if (any_elig) ++cov.eligible_tensors;
        }
        if (cov.eligible_slices > 0) {
            const double noop_pct = 100.0 * (double) cov.noop_slices / (double) cov.eligible_slices;
            printf("[llama-amp-quantize] YAQA startup coverage check: eligible=%llu slices (%llu tensors) | full_A=%llu (moe_shared_A=%llu) | diag_row_w=%llu | B_fallback=%llu | row_w_invariant=%llu | silent_noop=%llu (%.1f%%) [moe_diag=%llu, dense_diag=%llu]\n",
                   (unsigned long long) cov.eligible_slices, (unsigned long long) cov.eligible_tensors,
                   (unsigned long long) cov.full_a_slices, (unsigned long long) cov.moe_shared_full_slices,
                   (unsigned long long) cov.diag_rw_eff_slices, (unsigned long long) cov.b_fallback_slices,
                   (unsigned long long) cov.row_w_invariant_slices,
                   (unsigned long long) cov.noop_slices, noop_pct,
                   (unsigned long long) cov.moe_diag_noop_slices, (unsigned long long) cov.dense_diag_noop_slices);
            fflush(stdout);
            const bool overall_noop_bad = ((double) cov.noop_slices / (double) cov.eligible_slices > 0.05);
            // P2-2: Check dense-slice no-op ratio independently so tens of thousands of MoE slices cannot dilute dense skips.
            const bool dense_noop_bad = (cov.dense_eligible_slices > 0 &&
                                         (double) cov.dense_diag_noop_slices / (double) cov.dense_eligible_slices > 0.05);
            if (overall_noop_bad || dense_noop_bad) {
                if (!allow_yaqa_noop) {
                    fprintf(stderr,
                            "ERROR: --yaqa-file would be a silent no-op on %llu/%llu eligible slices (%.1f%%; dense=%llu/%llu, moe_diag=%llu; > 5.0%% threshold).\n"
                            "       Either provide a v5 .ampyaqa with shared full A for MoE / full A for dense tensors, use row_w-capable shared-scale formats (AITk), or pass --allow-yaqa-noop to override (marks output non-release).\n",
                            (unsigned long long) cov.noop_slices, (unsigned long long) cov.eligible_slices, noop_pct,
                            (unsigned long long) cov.dense_diag_noop_slices, (unsigned long long) cov.dense_eligible_slices,
                            (unsigned long long) cov.moe_diag_noop_slices);
                    cleanup_in();
                    return 2;
                }
                yaqa_noop_overridden = true;
                fprintf(stderr,
                        "[llama-amp-quantize] WARNING: --allow-yaqa-noop: proceeding with %llu/%llu silent no-op slices (%.1f%%; dense=%llu/%llu; output marked non-release)\n",
                        (unsigned long long) cov.noop_slices, (unsigned long long) cov.eligible_slices, noop_pct,
                        (unsigned long long) cov.dense_diag_noop_slices, (unsigned long long) cov.dense_eligible_slices);
            }
        }
    }

    if (dry_run) {
        if (verbose) {
            for (const auto & info : alloc_inputs) {
                auto bit = bucket_meta_by_tensor.find(info.name);
                if (bit != bucket_meta_by_tensor.end()) {
                    const auto & bm = bit->second;
                    const auto & bp = bucket_plans_by_layer.at(bm.layer_idx);
                    printf("  %-44s [%5lld x %5lld x %3lld] %-6s -> %-11s (hot)\n",
                           bm.hot_name.c_str(), (long long) info.ne[0], (long long) info.ne[1], (long long) bp.n_hot,
                           ggml_type_name(info.src_type), ggml_type_name(bm.t_hot));
                    printf("  %-44s [%5lld x %5lld x %3lld] %-6s -> %-11s (cold)\n",
                           bm.cold_name.c_str(), (long long) info.ne[0], (long long) info.ne[1], (long long) bp.n_cold,
                           ggml_type_name(info.src_type), ggml_type_name(bm.t_cold));
                    if (bm.emit_perm) {
                        printf("  %-44s [%5lld]               %-6s -> %-11s (perm)\n",
                               bm.perm_name.c_str(), (long long) bp.n_expert, "I16", "I16");
                    }
                    continue;
                }
                const ggml_type dt = alloc.target_types.at(info.name);
                if (dt != info.src_type) {
                    printf("  %-44s [%5lld x %5lld x %3lld] %-6s -> %-11s\n",
                           info.name.c_str(), (long long) info.ne[0], (long long) info.ne[1], (long long) info.ne[2],
                           ggml_type_name(info.src_type), ggml_type_name(dt));
                }
            }
        }
        cleanup_in();
        return 0;
    }

    // 4. Compute On-the-Fly Algebraic Fold Plan (zero duplicate 60 GB GGUF copies!)
    amp::AmpFoldPlan fold_plan;
    if (enable_fold && have_cal) {
        amp::AmpFoldOptions fopts;
        fopts.expert_id_maps = expert_id_maps;
        std::string ferr;
        if (!amp::amp_compute_fold_plan(model_path, gf_in, ggml_in, &cal_reader,
                                        cal_reader.meta().topology, alloc.target_types, fopts, fold_plan, &ferr,
                                        have_yaqa ? &yaqa_reader : nullptr, &shard_map)) {
            fprintf(stderr, "ERROR: algebraic folding failed: %s\n", ferr.c_str());
            cleanup_in();
            return 2;
        }
        printf("[llama-amp-quantize] Folded in-memory: %u PIS norms, %u SwiGLU pairs, %u head-norms (max invariance err=%.2e)\n",
               fold_plan.n_pis_folded, fold_plan.n_swiglu_folded, fold_plan.n_head_norm_folded,
               fold_plan.max_invariance_err);
    }

    // 5. Prepare Output GGUF Metadata (including exact AIT format-2 metadata contract!)
    std::unordered_map<std::string, ggml_type> auto_promoted_types;
    uint64_t auto_promote_extra_bytes = 0;
    const size_t auto_promote_limit = std::max<size_t>(4u, (size_t) (alloc_inputs.size() / 20u));
    bool promo_reassembly = false;
    auto is_lt4_promotable_type = [](ggml_type dt) -> bool {
        AMP_PUSH_W_SWITCH
        switch (dt) {
            case GGML_TYPE_AIT1V:
            AMP_CASE_AIT1V_T2B
            case GGML_TYPE_AIT175V:
            case GGML_TYPE_AIT2V:
            case GGML_TYPE_AIT25V:
            case GGML_TYPE_AIT25V2:
            case GGML_TYPE_AIT3V:
            case GGML_TYPE_AIT3V2:
            case GGML_TYPE_AIT35V:
            case GGML_TYPE_AIT35V2:
            case GGML_TYPE_AIF175_U2:
            case GGML_TYPE_AIT2_U:
            case GGML_TYPE_AIT2_U2:
            case GGML_TYPE_AIT2_U2_512:
            case GGML_TYPE_AIF25_V3:
            case GGML_TYPE_AIF25_V3_128:
            case GGML_TYPE_AIT3_U:
            case GGML_TYPE_AIT3_U2:
            case GGML_TYPE_AIT3_U2_512:
            case GGML_TYPE_AIF35_V3:
            case GGML_TYPE_AIF35_V3_128:
                return true;
            default:
                return false;
        }
        AMP_POP_W_SWITCH
    };
    auto auto_promote_target_type = [&](ggml_type src_dt, int64_t K_d, int64_t M_d, int64_t E_d) -> ggml_type {
        if (!is_lt4_promotable_type(src_dt)) return src_dt;
        const ggml_type cands[2] = {
            (ggml_is_aitvl(src_dt) && (K_d % 512) == 0) ? GGML_TYPE_AIT4V_U2_512 : GGML_TYPE_AIT4_U,
            (ggml_is_aitvl(src_dt) && (K_d % 512) == 0) ? GGML_TYPE_AIT4_U       : GGML_TYPE_AIT4V_U2_512
        };
        for (ggml_type cand : cands) {
            if (amp::amp_is_type_compatible_for_shape(cand, K_d, M_d, E_d) &&
                amp::amp_fmt_is_allowed(cand, arch, K_d, allow_exp_formats)) {
                return cand;
            }
        }
        return src_dt;
    };

auto_promote_retry:
    bool new_promotions_this_pass = false;
    const bool eff_do_resume = do_resume || promo_reassembly;
    struct gguf_context * gf_out = gguf_init_empty();
    gguf_set_kv(gf_out, gf_in);
    const size_t align_out = gguf_get_alignment(gf_out);
    if (gguf_find_key(gf_out, "general.alignment") >= 0) {
        gguf_set_val_u32(gf_out, "general.alignment", (uint32_t) align_out);
    }
    gguf_set_val_u32(gf_out, "general.quantization_version", GGML_QNT_VERSION);
    {
        auto hash_file_if = [](const std::string & p) -> std::string {
            if (p.empty()) return std::string();
            std::array<uint8_t, 32> d{}; uint64_t sz = 0;
            return amp::fingerprint_file_sha256(p, d, sz) ? amp::Sha256::to_hex(d) : std::string();
        };
        amp::AmpEncodeProvenance prov;
        prov.quality       = quality_str;
        prov.yaqa          = have_yaqa;
        prov.polish        = enable_kl_pol ? amp::AMP_POLISH_STATE_PENDING : amp::AMP_POLISH_STATE_OFF;
        prov.draft         = draft_encode;
        prov.commit        = (LLAMA_COMMIT && LLAMA_COMMIT[0]) ? LLAMA_COMMIT : "unknown";
        prov.cal_sha256    = have_cal ? amp::Sha256::to_hex(cal_reader.meta_toc_sha256()) : std::string();
        prov.plan_sha256   = !m5_plan_path.empty() ? hash_file_if(m5_plan_path) : hash_file_if(plan_file_path);
        prov.yaqa_sha256   = have_yaqa ? amp::Sha256::to_hex(yaqa_reader.toc_sha256()) : std::string();
        prov.polish_sha256 = (enable_kl_pol && !polish_calib_file.empty()) ? hash_file_if(polish_calib_file) : std::string();
        prov.fallback_count   = 0u;
        prov.degraded_cal     = have_cal && cal_reader.meta().degraded;
        prov.unverified       = !verify;
        prov.allow_unweighted = allow_unwt;
        amp::amp_provenance_write(gf_out, prov);
        // R2 P0-1 (B2): canonical fold hash written into EVERY output GGUF ("none" when unfolded).
        const std::string fold_sha_hex = amp_compute_fold_sha256_hex(fold_plan, enable_fold, have_cal);
        gguf_set_val_str(gf_out, "amp.encode.source_model_sha256", amp::Sha256::to_hex(model_sha).c_str());
        gguf_set_val_str(gf_out, "amp.encode.fold_sha256", fold_sha_hex.c_str());
        gguf_set_val_str(gf_out, "amp.encode.aitvl_v2_search", g_aitvl_v2_search_tag.c_str());
        gguf_set_val_u32(gf_out, "amp.encode.reused_tensors", 0u);
    }
    gguf_remove_key(gf_out, "split.no");
    gguf_remove_key(gf_out, "split.count");
    gguf_remove_key(gf_out, "split.tensors.count");

    bool any_ait_110_117 = false;
    std::set<int> used_ait_types;
    std::unordered_map<ggml_type, uint64_t> bytes_by_type;

    // Allocate metadata-only ggml context for B2 emitted tensors if any.
    struct ggml_context * ggml_bucket_meta = nullptr;
    if (n_extra_bucket_tensors > 0) {
        struct ggml_init_params bmp = { (n_extra_bucket_tensors + 8) * ggml_tensor_overhead(), nullptr, true };
        ggml_bucket_meta = ggml_init(bmp);
    }

    auto note_ait_type = [&](ggml_type dt, int64_t K_d, int64_t M_d, int64_t E_d, uint64_t explicit_nb) {
        if ((int) dt >= 110 && (int) dt <= 117) {
            any_ait_110_117 = true;
            used_ait_types.insert((int) dt);
        }
        bytes_by_type[dt] += (explicit_nb > 0u) ? explicit_nb : (uint64_t) amp::amp_exact_tensor_nbytes(dt, K_d, M_d, E_d);
    };

    std::unique_ptr<ggml_context, decltype(&ggml_free)> ggml_hilo_meta(nullptr, ggml_free);
    if (!hilo_plans.empty()) {
        struct ggml_init_params hmp = { (3 * hilo_plans.size() + 8) * ggml_tensor_overhead(), nullptr, true };
        ggml_hilo_meta.reset(ggml_init(hmp));
    }

    for (const auto & info : alloc_inputs) {
        const ggml_tensor * t = ggml_get_tensor(ggml_in, info.name.c_str());
        if (const auto hp = hilo_plans.find(info.name); hp != hilo_plans.end()) {
            // GGUF order is fixed here: hi, lo, row_perm
            const int64_t E3 = std::max<int64_t>(1, t->ne[2]) * std::max<int64_t>(1, t->ne[3]);
            const int64_t m_packed = amp::amp_hilo_packed_rows(t->ne[1]);
            const int64_t m_lo = m_packed - hp->second.m_hi;
            ggml_tensor * th = ggml_new_tensor_3d(ggml_hilo_meta.get(), hp->second.type_hi, t->ne[0], hp->second.m_hi, E3);
            ggml_set_name(th, llama_hilo_name(info.name, "hi").c_str());
            gguf_add_tensor(gf_out, th);
            note_ait_type(hp->second.type_hi, t->ne[0], hp->second.m_hi, E3, 0u);
            ggml_tensor * tl = ggml_new_tensor_3d(ggml_hilo_meta.get(), hp->second.type_lo, t->ne[0], m_lo, E3);
            ggml_set_name(tl, llama_hilo_name(info.name, "lo").c_str());
            gguf_add_tensor(gf_out, tl);
            note_ait_type(hp->second.type_lo, t->ne[0], m_lo, E3, 0u);
            ggml_tensor * tp = hp->second.per_expert ? ggml_new_tensor_2d(ggml_hilo_meta.get(), GGML_TYPE_I32, m_packed, E3)
                                                     : ggml_new_tensor_1d(ggml_hilo_meta.get(), GGML_TYPE_I32, m_packed);
            ggml_set_name(tp, llama_hilo_name(info.name, "row_perm").c_str());
            gguf_add_tensor(gf_out, tp);
            if (m_packed != t->ne[1]) {
                gguf_set_val_u32(gf_out, llama_hilo_logical_rows_key(info.name).c_str(), (uint32_t) t->ne[1]);
            }
            continue;
        }
        auto bit = bucket_meta_by_tensor.find(info.name);
        if (bit != bucket_meta_by_tensor.end()) {
            const auto & bm = bit->second;
            const auto & bp = bucket_plans_by_layer.at(bm.layer_idx);
            ggml_tensor * th = ggml_new_tensor_3d(ggml_bucket_meta, bm.t_hot,  t->ne[0], t->ne[1], bp.n_hot);
            ggml_set_name(th, bm.hot_name.c_str());
            gguf_add_tensor(gf_out, th);
            note_ait_type(bm.t_hot, t->ne[0], t->ne[1], bp.n_hot, 0u);

            ggml_tensor * tc = ggml_new_tensor_3d(ggml_bucket_meta, bm.t_cold, t->ne[0], t->ne[1], bp.n_cold);
            ggml_set_name(tc, bm.cold_name.c_str());
            gguf_add_tensor(gf_out, tc);
            note_ait_type(bm.t_cold, t->ne[0], t->ne[1], bp.n_cold, 0u);

            if (bm.emit_perm) {
                ggml_tensor * tp = ggml_new_tensor_1d(ggml_bucket_meta, GGML_TYPE_I16, bp.n_expert);
                ggml_set_name(tp, bm.perm_name.c_str());
                gguf_add_tensor(gf_out, tp);
            }
            if (!bm.scale_hot_name.empty()) {
                ggml_tensor * tsh = ggml_new_tensor_1d(ggml_bucket_meta, GGML_TYPE_F32, bp.n_hot);
                ggml_set_name(tsh, bm.scale_hot_name.c_str());
                gguf_add_tensor(gf_out, tsh);
            }
            if (!bm.scale_cold_name.empty()) {
                ggml_tensor * tsc = ggml_new_tensor_1d(ggml_bucket_meta, GGML_TYPE_F32, bp.n_cold);
                ggml_set_name(tsc, bm.scale_cold_name.c_str());
                gguf_add_tensor(gf_out, tsc);
            }
            continue;
        }
        const ggml_type dt = alloc.target_types.at(info.name);
        gguf_add_tensor(gf_out, t);
        if (dt != t->type) {
            gguf_set_tensor_type(gf_out, info.name.c_str(), dt);
        }
        const uint64_t exp_nb = (t->ne[3] > 1 && dt == t->type) ? (uint64_t) ggml_nbytes(t) : 0u;
        note_ait_type(dt, t->ne[0], std::max<int64_t>(1, t->ne[1]),
                      std::max<int64_t>(1, t->ne[2]) * std::max<int64_t>(1, t->ne[3]), exp_nb);
    }

    if (!hilo_plans.empty()) {
        gguf_set_val_u32(gf_out, "amp.hilo.version", 1u);
        gguf_set_val_u32(gf_out, "amp.hilo.count", (uint32_t) hilo_plans.size());
    }

    if (bytes_by_type.count(GGML_TYPE_AIF175_U2)) {
        gguf_set_val_str(gf_out, "ait.fractional.175.contract", AIF175_CONTRACT);
    }

    if (any_ait_110_117) {
        gguf_set_val_u32(gf_out, "ait.format_version", 2u);
        for (int tt : used_ait_types) {
            const uint32_t mul = ai4_v3_aitk_mul((ggml_type) tt);
            if (mul != 0u) {
                const std::string k = "ait.multiplier." + std::to_string(tt);
                gguf_set_val_u32(gf_out, k.c_str(), mul);
            }
        }
    }

    // Set representative general.file_type based on dominant quantized byte share.
    {
        ggml_type dom = GGML_TYPE_Q8_0;
        uint64_t best = 0;
        for (const auto & kv : bytes_by_type) {
            const bool is_vote_type = ai4_v3_is_v3_type(kv.first) ||
                                      kv.first == GGML_TYPE_MXFP4 || kv.first == GGML_TYPE_NVFP4;
            if (is_vote_type && kv.second > best) {
                best = kv.second;
                dom  = kv.first;
            }
        }
        uint32_t ftype_u32 = (uint32_t) LLAMA_FTYPE_MOSTLY_Q8_0;
        if (dom == GGML_TYPE_AI8H) ftype_u32 = (uint32_t) LLAMA_FTYPE_MOSTLY_AI8H;
        else if (dom == GGML_TYPE_AI65NL) ftype_u32 = (uint32_t) LLAMA_FTYPE_MOSTLY_AI65NL;
        else if (dom == GGML_TYPE_AIF25_V3 || dom == GGML_TYPE_AIF25_V3_128) ftype_u32 = (uint32_t) LLAMA_FTYPE_MOSTLY_AIF25_V3;
        else if (dom == GGML_TYPE_AIF35_V3 || dom == GGML_TYPE_AIF35_V3_128) ftype_u32 = (uint32_t) LLAMA_FTYPE_MOSTLY_AIF35_V3;
        else if (dom == GGML_TYPE_MXFP4) ftype_u32 = (uint32_t) LLAMA_FTYPE_MOSTLY_MXFP4_MOE;
        else if (dom == GGML_TYPE_NVFP4) ftype_u32 = (uint32_t) LLAMA_FTYPE_MOSTLY_NVFP4;
        else if (ai4_v3_is_aitk_type(dom)) ftype_u32 = (uint32_t) LLAMA_FTYPE_MOSTLY_AI4;
        gguf_set_val_u32(gf_out, "general.file_type", ftype_u32);
    }

    const size_t meta_size = gguf_get_meta_size(gf_out);
    const fs::path tmp_out_p = amp::make_unique_tmp_path(fs::path(out_path));
    const std::string tmp_out_path = tmp_out_p.string();

    std::vector<std::ifstream> shard_fins(shard_map.shard_paths.size());
    bool fins_ok = !shard_fins.empty();
    for (size_t s = 0; s < shard_fins.size(); ++s) {
        shard_fins[s].open(fs::path(shard_map.shard_paths[s]), std::ios::binary);
        if (!shard_fins[s]) fins_ok = false;
    }
    std::ofstream fout;
    if (shard_worker_m == 0) {
        fout.open(tmp_out_p, std::ios::binary | std::ios::trunc);
    }
    if (!fins_ok || (shard_worker_m == 0 && !fout)) {
        fprintf(stderr, "ERROR: cannot open '%s' / '%s'\n", model_path.c_str(), tmp_out_path.c_str());
        if (ggml_bucket_meta) ggml_free(ggml_bucket_meta);
        gguf_free(gf_out);
        cleanup_in();
        return 2;
    }
    std::mutex io_mu;
    auto read_in_tensor_bytes = [&](const std::string & tname, std::vector<uint8_t> & dst, size_t nbytes) -> bool {
        std::lock_guard<std::mutex> lk(io_mu);
        const auto it = shard_map.tensor_loc.find(tname);
        if (it == shard_map.tensor_loc.end()) return false;
        std::ifstream & sf = shard_fins[(size_t) it->second.shard_idx];
        dst.resize(nbytes);
        sf.seekg((std::streamoff) it->second.file_off, std::ios::beg);
        sf.read(reinterpret_cast<char *>(dst.data()), (std::streamsize) nbytes);
        return (bool) sf && (size_t) sf.gcount() == nbytes;
    };

    // 1-deep background checkpoint shard writer (overlaps SHA-256 + disk write with next tensor's GPU encode).
    // Strictly bounded to 1 swapped payload buffer; errors propagate on the next enqueue or flush().
    struct AsyncShardWriter {
        struct Task {
            fs::path                shard_p;
            ggml_type               dst_type = GGML_TYPE_COUNT;
            int64_t                 K = 0, M = 0, E = 0;
            std::array<uint8_t, 32> cfg_bound{};
            std::vector<uint8_t>    payload;
            bool                    write_yadrop = false;
            bool                    write_hd = false;
            std::vector<int32_t>    hd_ids;
            bool                    touch_yaqa = false;
            bool                    require_save = false;
            std::string             tname;
        };
        std::thread          worker;
        bool                 active = false;
        bool                 save_failed = false;
        std::string          fatal_err;
        std::vector<uint8_t> spare_buf;

        bool flush(uint32_t & save_failures_out, std::string & err_out) {
            if (active && worker.joinable()) {
                worker.join();
                active = false;
                if (save_failed) {
                    ++save_failures_out;
                    save_failed = false;
                }
                if (!fatal_err.empty()) {
                    err_out = std::move(fatal_err);
                    fatal_err.clear();
                    return false;
                }
            }
            return true;
        }

        void flush_quiet() {
            if (active && worker.joinable()) {
                worker.join();
                active = false;
            }
        }

        bool submit(Task && task, std::vector<uint8_t> & caller_payload,
                    uint32_t & save_failures_out, std::string & err_out) {
            if (!flush(save_failures_out, err_out)) return false;
            task.payload.swap(caller_payload);
            // Reuse prior buffer if spare_buf was kept (avoids repeated multi-MiB mmap/free churn).
            caller_payload.swap(spare_buf);
            active = true;
            save_failed = false;
            fatal_err.clear();
            worker = std::thread([this, t = std::move(task)]() mutable {
                if (t.write_yadrop) {
                    std::ofstream f(t.shard_p.string() + ".yadrop", std::ios::trunc);
                    f.put('1'); f.flush();
                    if (!f) {
                        fatal_err = "could not write .yadrop marker for '" + t.tname + "'";
                        spare_buf = std::move(t.payload);
                        return;
                    }
                }
                if (t.write_hd) {
                    std::vector<int32_t> ids = t.hd_ids;
                    std::sort(ids.begin(), ids.end());
                    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
                    std::string body = "AMPHD01\t" + t.tname + "\n";
                    for (int32_t id : ids) body += std::to_string(id) + "\n";
                    const fs::path p = t.shard_p.string() + ".hdapplied";
                    const fs::path tmp = amp::make_unique_tmp_path(p);
                    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
                    f.write(body.data(), (std::streamsize) body.size());
                    f.flush();
                    const bool ok = (bool) f;
                    f.close();
                    if (!ok || !amp::atomic_replace_file(tmp, p)) {
                        std::error_code ec; fs::remove(tmp, ec);
                        fatal_err = "could not write .hdapplied ledger for '" + t.tname + "'";
                        spare_buf = std::move(t.payload);
                        return;
                    }
                }
                if (!save_shard_atomic(t.shard_p, t.dst_type, t.K, t.M, t.E, t.cfg_bound, t.payload)) {
                    save_failed = true;
                    if (t.require_save) {
                        fatal_err = "could not save resume shard for '" + t.tname + "' (disk full or I/O error)";
                    } else {
                        fprintf(stderr, "WARNING: failed saving resume shard for '%s'\n", t.tname.c_str());
                    }
                } else if (t.touch_yaqa) {
                    std::ofstream(t.shard_p.string() + ".yaqa", std::ios::trunc).put('1');
                }
                spare_buf = std::move(t.payload);
            });
            return true;
        }

        ~AsyncShardWriter() {
            flush_quiet();
        }
    } bg_shard_writer;

    auto fail_write = [&](const std::string & msg) -> int {
        bg_shard_writer.flush_quiet();
        fprintf(stderr, "ERROR: %s\n", msg.c_str());
        if (fout.is_open()) fout.close();
        if (shard_worker_m == 0) {
            std::error_code ec;
            fs::remove(tmp_out_path, ec);
        }
        if (!m5_report_tmp.empty()) {
            if (m5_report.is_open()) m5_report.close();
            std::error_code ec;
            fs::remove(m5_report_tmp, ec);
        }
        if (ggml_bucket_meta) ggml_free(ggml_bucket_meta);
        gguf_free(gf_out);
        cleanup_in();
        return 3;
    };

    if (shard_worker_m == 0 && !write_padding_zeros(fout, meta_size)) {
        return fail_write("failed writing GGUF header placeholder");
    }

    // 6. Streaming Encode + Verify Loop (with per-tensor resumable shards)
    ai4_v3_encode_opts enc_opts;
    // Note: AI4_V3_LDLQ_BLK8 enforces BLK8 on AITk and dispatches AUTO_BLK8 (auto_sub16 / MM-Viterbi) on AIF25_V3 / AIF35_V3.
    enc_opts.ldlq_mode     = (quality_str == "ultra") ? AI4_V3_LDLQ_BLK8
                           : (quality_str == "fast")  ? AI4_V3_LDLQ_AUTO
                                                      : AI4_V3_LDLQ_AUTO_BLK8;
    enc_opts.mm_iters      = (ai4_mm_iters >= 0) ? ai4_mm_iters : ((quality_str == "fast") ? 0 : 2);
    enc_opts.refine_passes = (ai4_refine_passes >= 1) ? ai4_refine_passes : ((quality_str == "fast") ? 1 : 2);
    enc_opts.use_psp       = use_psp;
    if (vernier_br > 0) {
        char br_buf[16];
        std::snprintf(br_buf, sizeof(br_buf), "%d", vernier_br);
#ifdef _WIN32
        _putenv_s("AMP_AITVL_MAX_BR", br_buf);
#else
        setenv("AMP_AITVL_MAX_BR", br_buf, 1);
#endif
        printf("[llama-amp-quantize] Vernier tile-size setting: --vernier-br=%d (AMP_AITVL_MAX_BR=%s%s)\n",
               vernier_br, br_buf, allow_coarse_vernier_br && vernier_br > 16 ? "; --allow-coarse-vernier-br override" : "");
    }
    enc_opts.aitk_cta_cap  = ai4_cta_cap;
    enc_opts.hess_scale    = true;
    enc_opts.verify_cpu    = verify;
    enc_opts.n_threads     = (n_threads > 0) ? n_threads : std::max(1, (int) std::thread::hardware_concurrency() / 2);

    size_t out_cursor = 0;
    uint32_t n_encoded = 0, n_resumed = 0, n_copied = 0, n_reused_gguf = 0;
    amp::AmpReuseGgufSet reuse_set;
    if (splice_only && reuse_gguf_paths.empty()) {
        return fail_write("--splice-only requires at least one --reuse-gguf <donor.gguf>");
    }
    const std::string target_model_sha_hex = amp::Sha256::to_hex(model_sha);
    const std::string target_cal_sha_hex   = have_cal ? amp::Sha256::to_hex(cal_reader.meta_toc_sha256()) : std::string();
    const std::string target_fold_sha_hex  = amp_compute_fold_sha256_hex(fold_plan, enable_fold, have_cal);
    bool donor_any_draft = false;
    bool donor_any_degraded_cal = false;
    bool donor_any_unweighted = false;
    bool donor_any_unverified = false;
    bool donor_any_yaqa_off = false;
    bool donor_any_source_unverified = false;
    uint32_t donor_total_fallbacks = 0;
    bool donor_any_beam = false;
    for (const std::string & dp : reuse_gguf_paths) {
        std::string rerr;
        if (!reuse_set.add_donor(dp, allow_reuse_polished, &rerr, target_model_sha_hex, allow_unverified_donor,
                                 target_cal_sha_hex, target_fold_sha_hex)) {
            return fail_write(rerr);
        }
        const auto & dr = reuse_set.donor(reuse_set.n_donors() - 1);
        donor_any_draft             |= dr.donor_is_draft();
        donor_any_degraded_cal      |= dr.donor_degraded_cal();
        donor_any_unweighted        |= dr.donor_allow_unweighted();
        donor_any_unverified        |= dr.donor_unverified();
        donor_any_yaqa_off          |= dr.donor_yaqa_off();
        donor_any_source_unverified |= dr.donor_source_unverified();
        donor_total_fallbacks       += dr.donor_fallback_count();
        if (dr.donor_v2_search().rfind("beam-", 0) == 0) donor_any_beam = true;
        printf("[llama-amp-quantize] --reuse-gguf[%zu]: opened donor '%s' (%zu tensors, fb=%u%s%s%s%s)\n",
               reuse_set.n_donors() - 1, dp.c_str(), dr.n_tensors(), dr.donor_fallback_count(),
               dr.donor_is_polished() ? ", POLISHED-OVERRIDE" : "",
               dr.donor_is_draft() ? ", DRAFT-DONOR" : "",
               dr.donor_source_unverified() ? ", UNVERIFIED-SOURCE" : "",
               dr.donor_v2_search().rfind("beam-", 0) == 0 ? ", BEAM-DONOR" : "");
    }
    // Fail-closed preflight in --splice-only mode: verify EVERY non-verbatim tensor in the target plan
    // is supplied by donor GGUF(s) before writing any output bytes or touching a GPU.
    if (splice_only) {
        std::vector<std::string> missing_list;
        for (int64_t tid = 0; tid < n_in; ++tid) {
            const auto & info = alloc_inputs[(size_t) tid];
            const ggml_tensor * t = ggml_get_tensor(ggml_in, info.name.c_str());
            if (!t) continue;
            const ggml_type dst_type = alloc.target_types.at(info.name);
            const bool has_norm_ov = (fold_plan.norm_overrides_f32.count(info.name) > 0);
            const bool has_col_div = (fold_plan.col_div_by_tensor.count(info.name) > 0);
            const bool has_row_mul = (fold_plan.row_mul_by_tensor.count(info.name) > 0);
            if (dst_type == t->type && !has_norm_ov && !has_col_div && !has_row_mul &&
                bucket_meta_by_tensor.count(info.name) == 0 && hilo_plans.count(info.name) == 0) {
                continue; // verbatim copy from source GGUF
            }
            if (has_norm_ov) continue; // folded 1D norm written directly on CPU
            // Review-D N1: --splice-only only copies unsplit tensors; reject hilo / hot-cold split plans explicitly.
            if (bucket_meta_by_tensor.count(info.name) > 0 || hilo_plans.count(info.name) > 0) {
                return fail_write("--splice-only: split (hilo or hot/cold bucket) tensor '" + info.name +
                                  "' is not supported for raw donor splicing");
            }
            // Review-D B2: Already verified full donor fold_sha256 == target_fold_sha_hex at open().
            // If --allow-unverified-donor waived a missing fold hash, refuse active col_div/row_mul/norm folds.
            if (donor_any_source_unverified && (has_col_div || has_row_mul || !fold_plan.norm_overrides_f32.empty())) {
                return fail_write("--splice-only: tensor '" + info.name +
                                  "' has an active algebraic fold and donor lacks a verified fold_sha256; re-encode donor and target cleanly");
            }
            size_t di = 0;
            const amp::AmpDonorTensor * dt = nullptr;
            std::string rerr;
            const amp::AmpReuseLookupResult rl = reuse_set.lookup_and_check(
                info.name, t->ne, ggml_n_dims(t), dst_type, &di, &dt, &rerr);
            if (rl == amp::AMP_REUSE_SHAPE_MISMATCH) {
                return fail_write(rerr);
            }
            if (rl != amp::AMP_REUSE_MATCH) {
                char line[512];
                std::snprintf(line, sizeof(line), "%s [%lld,%lld,%lld,%lld] -> %s (%s)",
                              info.name.c_str(),
                              (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                              ggml_type_name(dst_type),
                              (rl == amp::AMP_REUSE_TYPE_MISMATCH) ? rerr.c_str() : "not found in any donor");
                missing_list.emplace_back(line);
            }
        }
        if (!missing_list.empty()) {
            std::string msg = "--splice-only: " + std::to_string(missing_list.size()) +
                              " required tensor(s) missing from donor GGUF(s):";
            for (const auto & m : missing_list) msg += "\n  - " + m;
            return fail_write(msg);
        }
        printf("[llama-amp-quantize] --splice-only: preflight PASS (all target tensors satisfied across %zu donor(s), zero GPU)\n",
               reuse_set.n_donors());
    }
    bool warned_a_only_yaqa_b = false;
    struct DampTelemetry {
        uint64_t dense_slices       = 0;
        uint64_t dense_rung0        = 0;
        uint64_t dense_escalated    = 0;
        size_t   dense_max_rung     = 0;
        uint64_t moe_slices         = 0;
        uint64_t moe_rung0          = 0;
        uint64_t moe_escalated      = 0;
        uint64_t moe_rare_adapted   = 0;
        uint64_t moe_rare_escalated = 0;
        size_t   moe_max_rung       = 0;
    } damp_tel;
    std::vector<uint8_t> raw_in, encoded_all;
    std::vector<float>   W_slice;

    // Cache last loaded Hessian group in memory (reused seamlessly by shared-input siblings e.g. q/k/v or gate/up!)
    uint32_t cached_gid = UINT32_MAX;
    amp::AmpHessGroupData cached_hess;
    std::array<uint8_t, 32> cached_group_triu_sha{};
    uint64_t n_slices_full_h = 0, n_slices_diag_h = 0, n_slices_unwt = 0;
    // [HESSDOWN] overlay of full Hessians for selected ffn_down_exps experts (off unless --hess-down-full)
    amp::HdOverlay hd_overlay;
    std::string    hd_cfg_tag;   // folded into the shard config of ffn_down_exps tensors only, so diag-encoded shards never resume into a HESSDOWN run
    std::set<std::pair<std::string, int32_t>> hd_expected, hd_applied, hd_skipped_hot_or_native;
    if (!hess_down_full_paths.empty()) {
        if (!have_cal) return fail_write("--hess-down-full needs --cal (the main calibration supplies counts, damping and every other slice)");
        std::string herr;
        if (!hd_overlay.open(hess_down_full_paths, cal_reader.meta().model_sha256, &herr, allow_degraded_cal, cal_reader.meta().model_file_size)) return fail_write(herr);
        if (!hd_overlay.expected_targets(hd_expected, &herr)) return fail_write(herr);
        char sb[64]; std::snprintf(sb, sizeof(sb), "%.17g", hess_down_shrink);
        hd_cfg_tag = std::string(hess_down_allow_hot ? "|hessdown-v4-hot|" : "|hessdown-v3|") + hd_overlay.identity() + "|" + sb;
        printf("[llama-amp-quantize] HESSDOWN: %zu overlay file(s), %zu target slice(s), shrink alpha %s, hot_tier=%s: selected ffn_down_exps experts get their full Hessian\n",
               hess_down_full_paths.size(), hd_expected.size(), sb, hess_down_allow_hot ? "ON" : "OFF");
    }
    auto hd_tag_for = [&](const std::string & tname) -> std::string {
        return (!hd_cfg_tag.empty() && amp::hd_is_down_weight(tname)) ? hd_cfg_tag : std::string();
    };
    auto hd_applied_clear = [](const fs::path & shard) { std::error_code ec; fs::remove(shard.string() + ".hdapplied", ec); };
    auto hd_applied_write = [](const fs::path & shard, const std::vector<int32_t> & ids) -> bool {
        const fs::path dst = fs::path(shard.string() + ".hdapplied");
        const fs::path tmp = amp::make_unique_tmp_path(dst);
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) return false;
        for (int32_t id : ids) f << id << '\n';
        f.flush();
        const bool ok = f.good();
        f.close();
        if (!ok || !amp::atomic_replace_file(tmp, dst)) {
            std::error_code ec;
            fs::remove(tmp, ec);
            return false;
        }
        return true;
    };
    auto hd_applied_read = [](const fs::path & shard, const std::string & tname, std::set<std::pair<std::string, int32_t>> & dst_set) -> bool {
        std::ifstream f(shard.string() + ".hdapplied");
        if (!f) return false;
        std::string line;
        std::vector<int32_t> ids;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            errno = 0;
            char * endp = nullptr;
            const long v = std::strtol(line.c_str(), &endp, 10);
            if (!endp || endp == line.c_str() || *endp != '\0' || errno == ERANGE || v < 0 || v > INT32_MAX) return false;
            ids.push_back((int32_t) v);
        }
        for (int32_t id : ids) dst_set.emplace(tname, id);
        return true;
    };
    uint64_t n_slices_hessdown = 0;
    uint64_t n_slice_prov[amp::AMP_PROV_COUNT] = { 0, 0, 0, 0 };   // measured / shrunk / pooled / isotropic (per-expert slices that had a Hessian)

    // Tensors the plan / bucket split selected for Hessian-weighted encoding. Not being in the calibration topology
    // ("observed == false") exempts a tensor only when nobody asked for it to be weighted (e.g. an unobserved MTP block under
    // --quant-unobserved); a planned expert tensor whose group is missing is an error unless --allow-unweighted.
    const std::vector<int64_t> * cur_expert_map = nullptr;   // map of the CURRENT tensor (set by load_group_hess)
    auto load_group_hess = [&](const std::string & tname, int64_t K_dim, int64_t E_tensor, bool require_v3_hess, bool observed,
                               bool & has_group_h_out, std::string & err_out) -> bool {
        has_group_h_out = false;
        cur_expert_map = nullptr;
        const uint32_t gid = have_cal ? cal_reader.find_group_for_tensor(tname) : UINT32_MAX;
        if (gid != UINT32_MAX) {
            if (gid != cached_gid) {
                std::string herr;
                if (!cal_reader.load_hess_group(gid, cached_hess, &herr)) {
                    err_out = "failed loading Hessian group for " + tname + ": " + herr;
                    return false;
                }
                cached_gid = gid;
                if (cached_hess.kind == amp::AMP_HESS_FULL_TRIU && !cached_hess.shared_triu_f32.empty()) {
                    amp::Sha256 gs;
                    gs.update_str("group-triu-v1");
                    gs.update_pod((uint64_t) cached_hess.K);
                    gs.update(cached_hess.shared_triu_f32.data(), cached_hess.shared_triu_f32.size() * sizeof(float));
                    cached_group_triu_sha = gs.finish();
                } else {
                    cached_group_triu_sha.fill(0);
                }
            }
            has_group_h_out = (cached_hess.K == K_dim);
            if (has_group_h_out && cached_hess.n_experts > 1) {   // any routed tensor, singleton subsets included
                // The group's expert axis is the ORIGINAL model's. A tensor with another expert count (or an explicitly permuted one)
                // must say which original expert each local expert is, or local expert 0 would silently get original expert 0's Hessian.
                const int lay = amp::amp_parse_layer_idx(tname);
                auto mit = expert_id_maps.find(lay);
                if (mit == expert_id_maps.end()) mit = expert_id_maps.find(-1);
                if (mit != expert_id_maps.end()) {
                    const auto & ids = mit->second;
                    if (!amp::amp_validate_expert_map(ids, E_tensor, cached_hess.n_experts, &err_out)) { err_out += " (tensor '" + tname + "')"; return false; }
                    cur_expert_map = &ids;
                } else if (amp::amp_expert_map_required(E_tensor, cached_hess.n_experts)) {
                    err_out = "calibration group for '" + tname + "' has " + std::to_string(cached_hess.n_experts) + " experts but the tensor has " + std::to_string(E_tensor) +
                              ": matching by name and shape would give local expert i the Hessian of ORIGINAL expert i. Pass --expert-id-map with the original expert id of each local expert";
                    return false;
                }
            }
        }
        if (require_v3_hess && have_cal && !has_group_h_out && !allow_unwt && observed) {
            err_out = "missing Hessian in .ampcal for '" + tname +
                      "' (refusing silent unweighted fallback; pass --allow-unweighted to override)";
            return false;
        }
        return true;
    };

    // [P0-I3] Shared expert-slice preparation & encoding routine used by BOTH ordinary and B2 paths.
    // Always indexes calibration Hessians, folds, YAQA [M] row_w, and adaptive rare-expert damping by original expert index `e`.
    uint64_t yaqa_slices_applied = 0; // slices whose SUCCESSFUL encode rung actually used a YAQA row plan / row weights / B factor
    double run_sum_sqnr = 0.0, run_min_cos_all = 1.0;
    double run_sum_w_sqnr = 0.0, run_min_w_cos_all = 1.0;
    uint64_t verify_slices_total = 0, weighted_verify_slices = 0;
    struct TensorTimerTotals {
        double wall_sec   = 0.0;
        double plan_sec   = 0.0;
        double encode_sec = 0.0;
        double verify_sec = 0.0;
    } timer_totals;
    std::string damp_floor_shard_tag;
    if (has_damp_floor && std::abs(damp_floor - 0.025) > 1e-12) {
        char dfb[64];
        std::snprintf(dfb, sizeof(dfb), "|df=%.17g", damp_floor);
        damp_floor_shard_tag = dfb;
    }
    const amp::AmpRowWShrink rw_shrink_cfg = amp::amp_row_w_shrink_cfg();
    const std::string rw_pr_shard_tag = amp::amp_row_w_shrink_tag(rw_shrink_cfg) + amp::amp_pr_damp_tag() + (diag_h_only ? "|diagH" : "");
    amp::AmpFallbackCounter fb_cnt;
    if (yaqa_noop_overridden) ++fb_cnt.other_fallbacks;
    if (allow_coarse_vernier_br) {
        const char * ev_br = std::getenv("AMP_AITVL_MAX_BR");
        const bool env_coarse = (ev_br && ev_br[0] && std::strtol(ev_br, nullptr, 10) > 16);
        if (vernier_br > 16 || yaqa_row_blk > 16 || env_coarse) {
            ++fb_cnt.other_fallbacks;
            fprintf(stderr, "[llama-amp-quantize] WARNING: --allow-coarse-vernier-br active (vernier_br=%d, yaqa_row_blk=%d, AMP_AITVL_MAX_BR=%s; output marked non-release)\n",
                    vernier_br, yaqa_row_blk, ev_br ? ev_br : "");
        }
    }
    auto yaqa_marker_touch = [](const fs::path & shard) { std::ofstream(shard.string() + ".yaqa", std::ios::trunc).put('1'); };
    auto yaqa_marker_clear = [](const fs::path & shard) { std::error_code ec; fs::remove(shard.string() + ".yaqa", ec); };
    auto yaqa_marker_has   = [](const fs::path & shard) { std::error_code ec; return fs::exists(shard.string() + ".yaqa", ec); };
    auto yadrop_marker_touch = [](const fs::path & shard) -> bool { std::ofstream f(shard.string() + ".yadrop", std::ios::trunc); f.put('1'); f.flush(); return (bool) f; };
    auto yadrop_marker_clear = [](const fs::path & shard) { std::error_code ec; fs::remove(shard.string() + ".yadrop", ec); };
    auto yadrop_marker_has   = [](const fs::path & shard) { std::error_code ec; return fs::exists(shard.string() + ".yadrop", ec); };
    std::mutex cal_mu;
    std::mutex yaqa_mu;
    std::mutex hd_mu;
    // Shared lock during concurrent dense lane encodes; exclusive lock during full-H GPU plan builds,
    // non-ctx GPU encodes (e.g., auto-promote), arena registry teardown, and trim-all passes.
    // Never hold encode_rw_mu across a call into prepare_and_encode_slice() or hess_plan_cache wait.
    std::shared_mutex encode_rw_mu;
    struct LaneCtxEntry {
#ifdef GGML_USE_CUDA
        AitvlEncCtx * ctx = nullptr;
#endif
        uint64_t      last_arena_bytes = 0;
    };
    struct LaneCtxRegistry {
        std::mutex                  mu;
        std::vector<LaneCtxEntry *> entries;
        std::atomic<uint64_t>       arena_bytes_total{0};
    } lane_ctx_reg;
    auto update_lane_arena_bytes_locked = [&](LaneCtxEntry * st, uint64_t cur_b) {
        if (!st) return;
        if (cur_b >= st->last_arena_bytes) {
            lane_ctx_reg.arena_bytes_total.fetch_add(cur_b - st->last_arena_bytes, std::memory_order_relaxed);
        } else {
            const uint64_t diff = st->last_arena_bytes - cur_b;
            uint64_t prev = lane_ctx_reg.arena_bytes_total.load(std::memory_order_relaxed);
            while (prev > 0) {
                const uint64_t next = (prev > diff) ? (prev - diff) : 0ULL;
                if (lane_ctx_reg.arena_bytes_total.compare_exchange_weak(prev, next, std::memory_order_relaxed)) break;
            }
        }
        st->last_arena_bytes = cur_b;
    };
    auto sync_lane_arena_bytes = [&](LaneCtxEntry * st) {
        if (!st) return;
        std::lock_guard<std::mutex> lk(lane_ctx_reg.mu);
        uint64_t cur_b = 0;
#ifdef GGML_USE_CUDA
        if (st->ctx) {
            AitvlEncCtxStats cst{};
            aitvl_enc_ctx_get_stats(st->ctx, &cst);
            cur_b = (uint64_t) cst.arena_bytes;
        }
#endif
        update_lane_arena_bytes_locked(st, cur_b);
    };
    // MUST only be called while the calling thread holds std::unique_lock<std::shared_mutex>(encode_rw_mu).
    auto trim_all_lane_arenas_exclusive = [&](uint64_t need_free_bytes, bool force_trim) {
#ifdef GGML_USE_CUDA
        if (cpu_only) return;
        size_t f = 0, tot = 0;
        if (!force_trim && need_free_bytes > 0 && cudaMemGetInfo(&f, &tot) == cudaSuccess) {
            if ((uint64_t) f >= need_free_bytes) return;
        }
        {
            std::lock_guard<std::mutex> lk(lane_ctx_reg.mu);
            for (LaneCtxEntry * st : lane_ctx_reg.entries) {
                if (st && st->ctx) {
                    aitvl_enc_ctx_trim(st->ctx);
                    AitvlEncCtxStats cst{};
                    aitvl_enc_ctx_get_stats(st->ctx, &cst);
                    update_lane_arena_bytes_locked(st, (uint64_t) cst.arena_bytes);
                }
            }
        }
        aitvl_enc_plan_cache_clear();
#else
        (void) need_free_bytes;
        (void) force_trim;
#endif
    };
#ifndef GGML_USE_CUDA
    (void) sync_lane_arena_bytes;
    (void) trim_all_lane_arenas_exclusive;
#endif

    struct CachedCalGroup {
        uint32_t                gid = UINT32_MAX;
        amp::AmpHessGroupData   data;
        std::array<uint8_t, 32> full_triu_sha256{};
        size_t                  bytes = 0;
    };
    struct CalGroupCache {
        std::mutex                                          mu;
        size_t                                              max_bytes = 2ULL << 30;
        size_t                                              max_entries = 4;
        size_t                                              cur_bytes = 0;
        std::list<std::shared_ptr<const CachedCalGroup>>    lru;
        std::unordered_map<uint32_t, std::list<std::shared_ptr<const CachedCalGroup>>::iterator> map;

        std::shared_ptr<const CachedCalGroup> get(uint32_t gid) {
            std::lock_guard<std::mutex> lk(mu);
            auto it = map.find(gid);
            if (it == map.end()) return nullptr;
            lru.splice(lru.begin(), lru, it->second);
            return *it->second;
        }
        void put(std::shared_ptr<const CachedCalGroup> entry) {
            if (!entry) return;
            std::lock_guard<std::mutex> lk(mu);
            if (entry->bytes > max_bytes) return;
            auto it = map.find(entry->gid);
            if (it != map.end()) {
                cur_bytes -= (*it->second)->bytes;
                lru.erase(it->second);
                map.erase(it);
            }
            while (!lru.empty() && (lru.size() >= max_entries || cur_bytes + entry->bytes > max_bytes)) {
                cur_bytes -= lru.back()->bytes;
                map.erase(lru.back()->gid);
                lru.pop_back();
            }
            cur_bytes += entry->bytes;
            lru.push_front(entry);
            map[entry->gid] = lru.begin();
        }
        void clear() {
            std::lock_guard<std::mutex> lk(mu);
            lru.clear();
            map.clear();
            cur_bytes = 0;
        }
    } cal_group_cache;

    auto resolve_hess_plan_cache_budget_bytes = []() -> size_t {
        if (const char * ev = std::getenv("AMP_HESS_PLAN_CACHE_MB"); ev && ev[0]) {
            char * endp = nullptr;
            errno = 0;
            const long mb = std::strtol(ev, &endp, 10);
            if (endp && endp != ev && *endp == '\0' && errno == 0 && mb > 0) {
                return (size_t) mb << 20;
            }
        }
        const uint64_t avail = amp::get_available_host_ram_bytes();
        if (avail == 0) return 2ULL << 30;
        const uint64_t quarter = avail / 4ULL;
        const uint64_t lo = 512ULL << 20;
        const uint64_t hi = 16ULL << 30;
        return (size_t) std::max<uint64_t>(lo, std::min<uint64_t>(hi, quarter));
    };

    enum class HessPlanSide : uint8_t { Col = 0, Row = 1 };
    struct HessPlanCacheKey {
        HessPlanSide            side = HessPlanSide::Col;
        std::array<uint8_t, 32> hess_sha256{};
        int64_t                 dim = 0;
        int64_t                 blk = 0;
        ggml_type               dst_type = GGML_TYPE_COUNT;
        uint64_t                damp_bits = 0;
        uint64_t                rho_bits = 0;

        bool operator==(const HessPlanCacheKey & o) const {
            return side == o.side && dim == o.dim && blk == o.blk &&
                   dst_type == o.dst_type && damp_bits == o.damp_bits &&
                   rho_bits == o.rho_bits && hess_sha256 == o.hess_sha256;
        }
    };
    struct HessPlanCacheKeyHash {
        size_t operator()(const HessPlanCacheKey & k) const noexcept {
            size_t h = 0;
            auto mix = [&](uint64_t v) {
                v ^= v >> 30; v *= 0xbf58476d1ce4e5b9ULL;
                v ^= v >> 27; v *= 0x94d049bb133111ebULL;
                v ^= v >> 31;
                h ^= (size_t) v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            };
            mix((uint64_t) k.side);
            mix((uint64_t) k.dim);
            mix((uint64_t) k.blk);
            mix((uint64_t) k.dst_type);
            mix(k.damp_bits);
            mix(k.rho_bits);
            uint64_t w = 0;
            std::memcpy(&w, k.hess_sha256.data(), 8); mix(w);
            std::memcpy(&w, k.hess_sha256.data() + 8, 8); mix(w);
            std::memcpy(&w, k.hess_sha256.data() + 16, 8); mix(w);
            std::memcpy(&w, k.hess_sha256.data() + 24, 8); mix(w);
            return h;
        }
    };
    auto canonical_double_bits = [](double d) -> uint64_t {
        if (d == 0.0) return 0ULL;
        uint64_t b = 0;
        std::memcpy(&b, &d, sizeof(b));
        return b;
    };
    auto hash_col_hess_key = [](const std::array<uint8_t, 32> * group_triu_sha,
                                const std::vector<double> & H_full,
                                const std::vector<float> * col_div) -> std::array<uint8_t, 32> {
        amp::Sha256 s;
        if (group_triu_sha) {
            s.update_str("cal-col-v1");
            s.update(group_triu_sha->data(), 32);
            if (col_div && !col_div->empty()) {
                s.update_pod((uint64_t) col_div->size());
                s.update(col_div->data(), col_div->size() * sizeof(float));
            } else {
                s.update_pod((uint64_t) 0);
            }
        } else {
            s.update_str("raw-col-v1");
            s.update_pod((uint64_t) H_full.size());
            if (!H_full.empty()) s.update(H_full.data(), H_full.size() * sizeof(double));
        }
        return s.finish();
    };
    auto hash_row_hess_key = [](const std::vector<double> & A_src) -> std::array<uint8_t, 32> {
        amp::Sha256 s;
        s.update_str("raw-row-v1");
        s.update_pod((uint64_t) A_src.size());
        if (!A_src.empty()) s.update(A_src.data(), A_src.size() * sizeof(double));
        return s.finish();
    };
    auto estimate_hess_plan_bytes = [](const ai4_v3_hess_plan & p) -> size_t {
        return (p.U_rot.size() + p.S_ch.size() + p.S_lam_max.size() + p.intra_gain_db.size() +
                p.G_sub8.size() + p.G_sub16.size() + p.G_sub32.size() +
                p.U_tile8.size() + p.D_tile8.size() + p.U_tile8_blk8.size() + p.D_tile8_blk8.size() +
                p.U_tile8_sub8.size() + p.D_tile8_sub8.size() +
                p.G_pair2.size() + p.D_pair2.size() + p.G_scalar1.size() + p.D_scalar1.size()) * sizeof(float) +
               p.S_512.size() * sizeof(double);
    };
    auto estimate_row_plan_bytes = [](const ai4_v3_row_hess_plan & p) -> size_t {
        return (p.U_O.size() + p.S_O_diag.size() + p.S_O.size()) * sizeof(float);
    };

    struct HessPlanCache {
        struct Entry {
            HessPlanCacheKey                                key;
            std::shared_ptr<const ai4_v3_hess_plan>         col_plan;
            std::shared_ptr<const ai4_v3_row_hess_plan>     row_plan;
            size_t                                          bytes = 0;
        };
        std::mutex                                          mu;
        std::condition_variable                             cv;
        size_t                                              max_bytes = 0;
        size_t                                              cur_bytes = 0;
        size_t                                              peak_bytes = 0;
        uint64_t                                            hits = 0;
        uint64_t                                            misses = 0;
        uint64_t                                            evictions = 0;
        std::list<Entry>                                    lru;
        std::unordered_map<HessPlanCacheKey, std::list<Entry>::iterator, HessPlanCacheKeyHash> map;
        std::unordered_set<HessPlanCacheKey, HessPlanCacheKeyHash> in_flight;

        struct InFlightGuard {
            HessPlanCache & self;
            const HessPlanCacheKey & key;
            bool active = true;
            ~InFlightGuard() {
                if (active) {
                    std::lock_guard<std::mutex> lk(self.mu);
                    self.in_flight.erase(key);
                    self.cv.notify_all();
                }
            }
        };

        void evict_for_locked(size_t need_bytes) {
            while (!lru.empty() && cur_bytes + need_bytes > max_bytes) {
                cur_bytes -= lru.back().bytes;
                map.erase(lru.back().key);
                lru.pop_back();
                ++evictions;
            }
        }

        std::shared_ptr<const ai4_v3_hess_plan> get_or_build_col(
                const HessPlanCacheKey & key,
                const std::function<std::shared_ptr<const ai4_v3_hess_plan>(size_t &)> & build_fn) {
            {
                std::unique_lock<std::mutex> lk(mu);
                for (;;) {
                    auto it = map.find(key);
                    if (it != map.end() && it->second->col_plan) {
                        lru.splice(lru.begin(), lru, it->second);
                        ++hits;
                        return it->second->col_plan;
                    }
                    if (in_flight.count(key) == 0) {
                        in_flight.insert(key);
                        break;
                    }
                    cv.wait(lk);
                }
            }
            InFlightGuard guard{ *this, key, true };
            size_t est_b = 0;
            std::shared_ptr<const ai4_v3_hess_plan> built = build_fn(est_b);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (built) {
                    ++misses;
                    if (est_b <= max_bytes) {
                        auto old = map.find(key);
                        if (old != map.end()) {
                            cur_bytes -= old->second->bytes;
                            lru.erase(old->second);
                            map.erase(old);
                        }
                        evict_for_locked(est_b);
                        Entry e;
                        e.key = key;
                        e.col_plan = built;
                        e.bytes = est_b;
                        lru.push_front(std::move(e));
                        map[key] = lru.begin();
                        cur_bytes += est_b;
                        if (cur_bytes > peak_bytes) peak_bytes = cur_bytes;
                    }
                    // Oversized entries (> max_bytes) are returned to the caller without evicting or caching.
                }
                in_flight.erase(key);
                guard.active = false;
                cv.notify_all();
            }
            return built;
        }

        std::shared_ptr<const ai4_v3_row_hess_plan> get_or_build_row(
                const HessPlanCacheKey & key,
                const std::function<std::shared_ptr<const ai4_v3_row_hess_plan>(size_t &)> & build_fn) {
            {
                std::unique_lock<std::mutex> lk(mu);
                for (;;) {
                    auto it = map.find(key);
                    if (it != map.end() && it->second->row_plan) {
                        lru.splice(lru.begin(), lru, it->second);
                        ++hits;
                        return it->second->row_plan;
                    }
                    if (in_flight.count(key) == 0) {
                        in_flight.insert(key);
                        break;
                    }
                    cv.wait(lk);
                }
            }
            InFlightGuard guard{ *this, key, true };
            size_t est_b = 0;
            std::shared_ptr<const ai4_v3_row_hess_plan> built = build_fn(est_b);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (built) {
                    ++misses;
                    if (est_b <= max_bytes) {
                        auto old = map.find(key);
                        if (old != map.end()) {
                            cur_bytes -= old->second->bytes;
                            lru.erase(old->second);
                            map.erase(old);
                        }
                        evict_for_locked(est_b);
                        Entry e;
                        e.key = key;
                        e.row_plan = built;
                        e.bytes = est_b;
                        lru.push_front(std::move(e));
                        map[key] = lru.begin();
                        cur_bytes += est_b;
                        if (cur_bytes > peak_bytes) peak_bytes = cur_bytes;
                    }
                    // Oversized entries (> max_bytes) are returned without evicting or caching.
                }
                in_flight.erase(key);
                guard.active = false;
                cv.notify_all();
            }
            return built;
        }

        void clear() {
            std::lock_guard<std::mutex> lk(mu);
            lru.clear();
            map.clear();
            cur_bytes = 0;
        }
    } hess_plan_cache;
    hess_plan_cache.max_bytes = resolve_hess_plan_cache_budget_bytes();
    cal_group_cache.max_bytes = std::min<size_t>(hess_plan_cache.max_bytes, 4ULL << 30);

    struct DenseSliceStatsDelta {
        uint64_t n_slices_full_h = 0;
        uint64_t n_slices_diag_h = 0;
        uint64_t n_slices_unwt   = 0;
        uint64_t n_slice_prov[amp::AMP_PROV_COUNT] = { 0, 0, 0, 0 };
        uint64_t n_slices_hessdown = 0;
        uint64_t yaqa_row_plan_drops = 0;
        uint64_t yaqa_slices_eligible = 0;
        uint64_t yaqa_slices_diag_noop = 0;
        uint64_t yaqa_slices_applied = 0;
        uint64_t dense_slices = 0;
        uint64_t dense_rung0 = 0;
        uint64_t dense_escalated = 0;
        size_t   dense_max_rung = 0;
        double   sum_sqnr = 0.0;
        double   min_cos = 1.0;
        uint64_t verify_slices = 0;
        double   sum_w_sqnr = 0.0;
        double   min_w_cos = 1.0;
        uint64_t weighted_verify_slices = 0;
        TensorTimerTotals timers;
    };
    enum class SliceEncStatus {
        Ok = 0,
        Oom,
        ExecError,
        InputError,
        VerifyFail,
    };
    struct DenseLaneCtx {
        std::vector<float>                    W_slice;
        std::shared_ptr<const CachedCalGroup> cal_group;
        const std::vector<int64_t> *          cur_expert_map = nullptr;
        DenseSliceStatsDelta                  stats;
        int                                   last_cuda_rc = 0;
        SliceEncStatus                        status = SliceEncStatus::Ok;
        bool                                  oom_error = false;
        bool                                  verify_failed_zero_nans = false;
#ifdef GGML_USE_CUDA
        AitvlEncCtx *                         enc_ctx = nullptr;
#endif
    };

    auto prepare_and_encode_slice = [&](
            const amp::AmpAllocTensorInfo & sinfo,
            const ggml_tensor * st,
            const uint8_t * raw_slice_ptr,
            int64_t e,
            int64_t E_total,
            int64_t M_dim,
            int64_t K_dim,
            ggml_type slice_dst_type,
            uint8_t * dst_slice,
            size_t slice_out_bytes,
            bool has_group_h,
            bool allow_overlay,
            bool has_col_div_f,
            bool has_row_mul_f,
            const std::vector<float> * row_mul_p,
            bool have_yf,
            const amp::AmpYaqaFactor & yf,
            const std::vector<double> & yaqa_A_full,
            const std::vector<double> & yaqa_A_raw_norm,
            double yaqa_rho,
            ai4_v3_row_hess_plan & yaqa_row_plan,
            const ai4_v3_row_hess_plan * & yaqa_row_ptr,
            double & built_row_damp,
            double & built_row_rho,
            double & sum_sqnr_acc,
            double & min_cos_acc,
            uint64_t & tensor_esc_acc,
            uint64_t & tensor_rare_acc,
            size_t & tensor_max_rung_acc,
            bool & tensor_yaqa_a_dropped_acc,
            std::vector<int32_t> * tensor_hd_applied_acc,
            std::string & err_out,
            double yaqa_pr_damp_in = -1.0,
            TensorTimerTotals * tensor_timers_out = nullptr,
            DenseLaneCtx * lane = nullptr,
            std::shared_ptr<const ai4_v3_row_hess_plan> * row_plan_sp_holder = nullptr,
            SliceEncStatus * status_out = nullptr,
            bool * verify_zero_nans_out = nullptr) -> bool {
        static const amp::AmpHessGroupData kEmptyHessGroup;
        (void) yaqa_row_plan;
        auto set_status = [&](SliceEncStatus st_val, bool v_zero_nans = false) {
            if (status_out) *status_out = st_val;
            if (verify_zero_nans_out) *verify_zero_nans_out = v_zero_nans;
            if (lane) {
                lane->status = st_val;
                lane->oom_error = (st_val == SliceEncStatus::Oom);
                lane->verify_failed_zero_nans = (st_val == SliceEncStatus::VerifyFail && v_zero_nans);
            }
        };
        set_status(SliceEncStatus::Ok, false);
        TensorTimerTotals * extra_timers = (tensor_timers_out && (!lane || tensor_timers_out != &lane->stats.timers))
            ? tensor_timers_out : nullptr;
        std::vector<float> & w_buf = lane ? lane->W_slice : W_slice;
        const amp::AmpHessGroupData & active_hess = lane ? (lane->cal_group ? lane->cal_group->data : kEmptyHessGroup) : cached_hess;
        const uint32_t active_gid = lane ? (lane->cal_group ? lane->cal_group->gid : UINT32_MAX) : cached_gid;
        const std::vector<int64_t> * active_expert_map = lane ? lane->cur_expert_map : cur_expert_map;
        const double active_yaqa_pr_damp = yaqa_pr_damp_in;
        const std::array<uint8_t, 32> * active_group_triu_sha =
            lane
                ? ((lane->cal_group && lane->cal_group->data.kind == amp::AMP_HESS_FULL_TRIU)
                       ? &lane->cal_group->full_triu_sha256
                       : nullptr)
                : ((cached_hess.kind == amp::AMP_HESS_FULL_TRIU && !cached_hess.shared_triu_f32.empty())
                       ? &cached_group_triu_sha
                       : nullptr);
        if (!convert_raw_slice_to_f32(st->type, raw_slice_ptr, M_dim, K_dim, w_buf)) {
            err_out = "dequant to FP32 failed on " + sinfo.name;
            return false;
        }
        const bool slice_is_v3 = ai4_v3_is_v3_type(slice_dst_type);
        const int64_t he = active_expert_map ? (*active_expert_map)[(size_t) e] : e; // original expert id for every calibration lookup
        std::vector<double> H_full, h_diag;
        // --diag-h-only replaces a full input Hessian by its diagonal right after it is read (below).
        auto apply_diag_h_only = [&]() {
            if (!g_diag_h_only || H_full.empty()) return;
            h_diag.resize((size_t) K_dim);
            for (int64_t c = 0; c < K_dim; ++c) h_diag[(size_t) c] = H_full[(size_t) c * (size_t) K_dim + (size_t) c];
            std::vector<double>().swap(H_full);
        };
        if (has_group_h) {
            const bool h_ok = amp::AmpCalReader::reconstruct_slice_hess(
                active_hess, ((E_total > 1 || active_expert_map) ? he : -1), H_full, h_diag);
            if (!h_ok) {
                H_full.clear();
                h_diag.clear();
                // Strict finite positive-energy diagonal recovery ONLY when exact expert index is in bounds & observed.
                const bool diag_e_valid = (E_total > 1 || active_expert_map) ? (he >= 0 && he < active_hess.n_experts) : (active_hess.n_experts >= 1);
                const int64_t diag_e = (E_total > 1 || active_expert_map) ? he : 0;
                const bool obs_ok = active_hess.expert_counts.empty() ||
                                    (diag_e_valid && (size_t) diag_e < active_hess.expert_counts.size() && active_hess.expert_counts[(size_t) diag_e] > 0);
                if (diag_e_valid && obs_ok && (size_t) (diag_e + 1) * (size_t) K_dim <= active_hess.diag_f64.size()) {
                    bool all_fin = true;
                    double diag_sum = 0.0;
                    h_diag.resize((size_t) K_dim);
                    for (int64_t c = 0; c < K_dim; ++c) {
                        const double v = active_hess.diag_f64[(size_t) diag_e * (size_t) K_dim + (size_t) c];
                        if (!std::isfinite(v) || v < 0.0) { all_fin = false; break; }
                        h_diag[(size_t) c] = v;
                        diag_sum += v;
                    }
                    if (!all_fin || !std::isfinite(diag_sum) || !(diag_sum > 0.0)) h_diag.clear();
                }
                if (!h_diag.empty()) {
                    fprintf(stderr, "WARNING: non-finite full Hessian on '%s' slice %lld; falling back to diagonal-only\n",
                            sinfo.name.c_str(), (long long) e);
                } else if (slice_is_v3 && !allow_unwt && (sinfo.observed || weighted_required_names.count(sinfo.name))) {
                    err_out = "missing/zero-energy/corrupt Hessian on '" + sinfo.name + "' slice " + std::to_string(e) +
                              " (refusing silent unweighted fallback; pass --allow-unweighted to override)";
                    return false;
                }
            }
        }

        // [HESSDOWN] a selected ffn_down_exps expert takes its full Hessian from the overlay (the diagonal path stays for every other one)
        bool used_hd_overlay = false;
        uint64_t hd_overlay_eff_cnt = 0;
        if (!hd_overlay.empty() && allow_overlay && slice_is_v3 && (E_total > 1 || active_expert_map) && amp::hd_is_down_weight(sinfo.name)) {
            std::vector<double> Hf, hdg;
            std::string herr;
            if (!has_group_h) {
                err_out = "--hess-down-full needs the main calibration group for '" + sinfo.name + "' to resolve original ids and damping";
                return false;
            }
            int hr = 0;
            {
                std::lock_guard<std::mutex> lk(hd_mu);
                hr = hd_overlay.lookup(sinfo.name, K_dim, active_hess.n_experts, he, hess_down_shrink, Hf, hdg, &herr, &active_hess.raw_expert_counts, &hd_overlay_eff_cnt);
            }
            if (hr < 0) { err_out = herr; return false; }
            if (hr == 1) {
                H_full = std::move(Hf);
                h_diag = std::move(hdg);
                used_hd_overlay = true;
                if (lane) ++lane->stats.n_slices_hessdown;
                else {
                    ++n_slices_hessdown;
                    hd_applied.emplace(sinfo.name, (int32_t) he);
                }
                if (tensor_hd_applied_acc) tensor_hd_applied_acc->push_back((int32_t) he);
            }
        }

        bool yaqa_b_used = false;
        if (have_yf && !yf.B_triu_f32.empty() && !amp::amp_is_unaligned_moe_name(sinfo.name) &&
            ((E_total == 1 && (!yaqa_keep_cal_b || H_full.empty())) ||
             (E_total > 1 && H_full.empty() && h_diag.empty()))) {
            std::vector<double> B_full;
            if (amp::AmpCalReader::unpack_triu_to_f64(yf.B_triu_f32.data(), K_dim, B_full)) {
                yaqa_b_used = true;
                H_full = std::move(B_full);
                h_diag.resize((size_t) K_dim);
                for (int64_t c = 0; c < K_dim; ++c) h_diag[(size_t) c] = std::max(0.0, H_full[(size_t) c * (size_t) K_dim + (size_t) c]);
            }
        }

        apply_diag_h_only();
        if (lane) {
            if (!H_full.empty())      ++lane->stats.n_slices_full_h;
            else if (!h_diag.empty()) ++lane->stats.n_slices_diag_h;
            else                      ++lane->stats.n_slices_unwt;
            if (has_group_h && (!H_full.empty() || !h_diag.empty())) {
                ++lane->stats.n_slice_prov[amp::AmpCalReader::slice_provenance(active_hess, (E_total > 1 || active_expert_map) ? he : -1)];
            }
        } else {
            if (!H_full.empty())      ++n_slices_full_h;
            else if (!h_diag.empty()) ++n_slices_diag_h;
            else                      ++n_slices_unwt;
            if (has_group_h && (!H_full.empty() || !h_diag.empty())) {
                ++n_slice_prov[amp::AmpCalReader::slice_provenance(active_hess, (E_total > 1 || active_expert_map) ? he : -1)];
            }
        }

        // SwiGLU fold row multiplier slice for this expert (W_r <- p_r W_r), if any.
        const float * rm_slice = nullptr;
        if (row_mul_p) {
            const size_t rm_off = (E_total > 1 && row_mul_p->size() >= (size_t) (e + 1) * (size_t) M_dim)
                ? ((size_t) e * (size_t) M_dim) : 0u;
            if (rm_off + (size_t) M_dim <= row_mul_p->size()) rm_slice = row_mul_p->data() + rm_off;
        }
        // Fold-only row weights 1 / p_r^2, independent of YAQA, so a rung without YAQA weights keeps the fold metric.
        // Kill switch: AMP_FOLD_ROW_W=0.
        static const bool fold_row_w_on = [] { const char * v = getenv("AMP_FOLD_ROW_W"); return !(v && v[0] == '0'); }();
        std::vector<float> fold_row_w;
        if (fold_row_w_on && has_row_mul_f && rm_slice) fold_row_w = amp::amp_fold_row_weights(rm_slice, M_dim);

        // Build per-row diag(H_out) weights for BOTH 3D MoE experts and wide 2D diag-A tensors using convex shrinkage
        // (or bounded sqrt-compressed Fisher shrinkage fallback when AMP_OUTPUT_SHRINK=0).
        std::vector<float> yaqa_row_w;
        const amp::AmpOutputShrinkCfg shrink_cfg = amp::amp_output_shrink_cfg_from_env();
        if (have_yf && !yaqa_row_ptr) {
            const float * diag_src = nullptr;
            if (yf.a_is_moe_diag && (int64_t) yf.A_triu_f32.size() >= (e + 1) * M_dim) {
                diag_src = yf.A_triu_f32.data() + (size_t) e * (size_t) M_dim;
            } else if (E_total == 1 && yf.a_is_diag && (int64_t) yf.A_triu_f32.size() >= M_dim) {
                diag_src = yf.A_triu_f32.data();
            }
            if (diag_src && shrink_cfg.on) {
                // Convex shrink toward 1 (diag cap first), then the fold factor 1 / p_r^2, mean 1.
                std::vector<double> fis((size_t) M_dim);
                for (int64_t r = 0; r < M_dim; ++r) fis[(size_t) r] = (double) diag_src[r];
                if (amp::amp_shrink_output_diag_weights(fis.data(), M_dim, rm_slice, shrink_cfg)) {
                    yaqa_row_w.resize((size_t) M_dim);
                    for (int64_t r = 0; r < M_dim; ++r) yaqa_row_w[(size_t) r] = (float) fis[(size_t) r];
                }
            } else if (diag_src) {
                std::vector<double> fis_d((size_t) M_dim, 0.0);
                for (int64_t r = 0; r < M_dim; ++r) {
                    fis_d[(size_t) r] = std::isfinite(diag_src[r]) ? std::max(0.0, (double) diag_src[r]) : 0.0;
                }
                yaqa_row_w = amp::amp_row_weights_shrunk(fis_d.data(), M_dim, rm_slice, rw_shrink_cfg);
            }
        }

        // Apply on-the-fly in-memory algebraic folds (updates w_buf AND H_full/h_diag consistently!)
        if (has_col_div_f || has_row_mul_f) {
            amp::amp_apply_fold_to_slice(
                fold_plan, sinfo.name, (E_total > 1 ? e : -1), M_dim, K_dim,
                w_buf.data(),
                H_full.empty() ? nullptr : H_full.data(),
                h_diag.empty() ? nullptr : h_diag.data());
        }

        if (!slice_is_v3) {
            std::vector<float> imat_f32;
            if (!h_diag.empty()) {
                imat_f32.resize((size_t) K_dim);
                for (int64_t c = 0; c < K_dim; ++c) imat_f32[(size_t) c] = (float) std::max(0.0, h_diag[(size_t) c]);
            }
            std::vector<uint8_t> tmp_std;
            if (!encode_f32_to_raw_type(w_buf.data(), M_dim, K_dim, slice_dst_type,
                                        imat_f32.empty() ? nullptr : imat_f32.data(), tmp_std) ||
                tmp_std.size() != slice_out_bytes) {
                err_out = "standard encode failed on " + sinfo.name;
                return false;
            }
            std::memcpy(dst_slice, tmp_std.data(), slice_out_bytes);
            return true;
        }

        const int rb = ai4_v3_rot_size(slice_dst_type, K_dim);
        const bool has_any_h = !H_full.empty() || !h_diag.empty();
        const double floor_cos = min_cos_floor_for_type(slice_dst_type, has_any_h);

        struct DampStep {
            double col_damp = -1.0;
            double row_damp = -1.0;  // < 0: no row plan
            bool   use_rw   = true;
            double row_rho  = -1.0;  // convex shrink of the output factor for this rung's row plan (< 0: unshrunk A)
        };
        std::vector<DampStep> damp_ladder;
        bool is_rare_adapted = false;
        const bool have_rw = !yaqa_row_w.empty();
        // Shrunk A_rho already has min eigenvalue >= 1 - rho, so its row plan only needs a numerical floor.
        const bool shrink_rows = shrink_cfg.on && yaqa_rho >= 0.0 && yaqa_rho < 1.0 && !yaqa_A_raw_norm.empty();
        auto row_damp_for = [&](double rho) { return (shrink_rows && rho < 1.0) ? 1e-3 : yaqa_damp_out; };
        const double row0_rho  = shrink_rows ? yaqa_rho : -1.0;
        const double row0_damp = row_damp_for(row0_rho);
        if (!has_any_h) {
            damp_ladder.push_back({ -1.0, yaqa_row_ptr ? row0_damp : -1.0, have_rw, row0_rho });
            if (yaqa_row_ptr && shrink_rows && yaqa_rho > 0.0) {
                damp_ladder.push_back({ -1.0, row_damp_for(0.5 * yaqa_rho), have_rw, 0.5 * yaqa_rho });
            }
            if (yaqa_row_ptr || have_rw) damp_ladder.push_back({ -1.0, -1.0, false });
        } else {
            double init_d = amp::amp_initial_damp(h_diag);
            if (has_damp_floor && damp_floor > init_d) init_d = damp_floor;
            const bool have_eff_cnt = used_hd_overlay || (has_group_h && (size_t) he < active_hess.expert_counts.size());
            const uint64_t damp_eff_cnt = used_hd_overlay ? hd_overlay_eff_cnt
                                        : (have_eff_cnt ? active_hess.expert_counts[(size_t) he] : 0u);
            if (amp::amp_moe_damp_applies(E_total, active_expert_map != nullptr) && have_eff_cnt) {
                const double adapted = amp::amp_moe_expert_init_damp(init_d, damp_eff_cnt, K_dim, moe_rare_damp);
                if (adapted > init_d + 1e-12) {
                    init_d = adapted;
                    is_rare_adapted = true;
                    ++tensor_rare_acc;
                }
            }
            const double ydo = (active_yaqa_pr_damp > 0.0) ? active_yaqa_pr_damp : yaqa_damp_out;
            if (yaqa_row_ptr && shrink_rows) {
                // Output regularization falls monotonically (rho, rho/2, one-sided) at the same input damping; only a
                // failed one-sided rung raises the input damping.
                damp_ladder.push_back({ init_d, row0_damp, false, yaqa_rho });
                if (yaqa_rho > 0.0) damp_ladder.push_back({ init_d, row_damp_for(0.5 * yaqa_rho), false, 0.5 * yaqa_rho });
                damp_ladder.push_back({ init_d, -1.0, false });
                if (init_d < 0.099) damp_ladder.push_back({ 0.10, -1.0, false });
                if (init_d < 0.249) damp_ladder.push_back({ 0.25, -1.0, false });
                if (init_d < 0.499) damp_ladder.push_back({ 0.50, -1.0, false });
                if (init_d < 0.999) damp_ladder.push_back({ 1.00, -1.0, false });
            } else if (yaqa_row_ptr) {
                damp_ladder.push_back({ init_d, ydo, false });
                if (init_d < 0.099) damp_ladder.push_back({ 0.10, std::max(0.15, ydo * 3.0), false });
                if (init_d < 0.249) damp_ladder.push_back({ 0.25, 0.50, false });
                damp_ladder.push_back({ init_d, -1.0, false });
                if (init_d < 0.099) damp_ladder.push_back({ 0.10, -1.0, false });
                if (init_d < 0.249) damp_ladder.push_back({ 0.25, -1.0, false });
                if (init_d < 0.499) damp_ladder.push_back({ 0.50, -1.0, false });
                if (init_d < 0.999) damp_ladder.push_back({ 1.00, -1.0, false });
            } else {
                damp_ladder.push_back({ init_d, -1.0, have_rw });
                if (init_d < 0.099) damp_ladder.push_back({ 0.10, -1.0, have_rw });
                if (init_d < 0.249) damp_ladder.push_back({ 0.25, -1.0, have_rw });
                if (init_d < 0.499) damp_ladder.push_back({ 0.50, -1.0, have_rw });
                if (init_d < 0.999) damp_ladder.push_back({ 1.00, -1.0, have_rw });
                if (have_rw) {
                    damp_ladder.push_back({ init_d, -1.0, false });
                    if (init_d < 0.099) damp_ladder.push_back({ 0.10, -1.0, false });
                    if (init_d < 0.249) damp_ladder.push_back({ 0.25, -1.0, false });
                    if (init_d < 0.499) damp_ladder.push_back({ 0.50, -1.0, false });
                    if (init_d < 0.999) damp_ladder.push_back({ 1.00, -1.0, false });
                }
            }
        }

        bool slice_ok = false;
        bool any_verified = false;
        std::string rung_trace;
        bool rung_yaqa = false;
        bool rung_used_row_ptr = false;
        bool rung_used_eff_rw  = false;
        size_t used_rung = 0;
        ai4_v3_verify_stats vstat;
        // Compute automated dead-neuron mask (AMPENC-AUTO-ERRSINK) before plan build so both
        // ai4_v3_build_hess_plan_diag_fp64 (live_only_ridge) and encoder (sink_cap) share it.
        amp::AmpDeadNeuronResult dead_res;
        uint64_t slice_obs_u_for_dead = 0;
        if (auto_errsink && !h_diag.empty()) {
            const bool have_slice_cnt = has_group_h && (E_total > 1 || active_expert_map) &&
                                        he >= 0 && (size_t) he < active_hess.expert_counts.size();
            slice_obs_u_for_dead = have_slice_cnt
                ? active_hess.expert_counts[(size_t) he]
                : (has_group_h ? (uint64_t) std::max<double>(0.0, active_hess.shared_ntok) : 0u);
            const bool is_zero_hit = have_slice_cnt && (slice_obs_u_for_dead == 0u);
            if (is_zero_hit) {
                static std::atomic<uint64_t> zh_warn_cnt{ 0 };
                const uint64_t wn = zh_warn_cnt.fetch_add(1, std::memory_order_relaxed);
                if (wn < 16) {
                    fprintf(stderr, "[llama-amp-quantize] INFO: zero-hit expert slice '%s' e=%lld uses prior floor (%.4f) and skips dead-neuron sinking\n",
                            sinfo.name.c_str(), (long long) he, zero_hit_prior_floor);
                }
            }
            amp::AmpDeadNeuronConfig dcfg;
            dcfg.enabled       = auto_errsink;
            dcfg.min_obs       = auto_errsink_min_obs;
            dcfg.rel_eps       = 0.0; // conservative: exact-zero diagonal only to protect rare-fact neurons
            dcfg.max_dead_frac = 0.25;
            dcfg.sink_cap      = sink_cap;
            dead_res = amp::amp_detect_dead_cols(h_diag.data(), K_dim, (int64_t) slice_obs_u_for_dead, is_zero_hit, dcfg);
        }

        std::shared_ptr<const ai4_v3_row_hess_plan> local_row_plan_sp;
        for (size_t di = 0; di < damp_ladder.size(); ++di) {
            const double cur_damp     = damp_ladder[di].col_damp;
            const double cur_row_damp = damp_ladder[di].row_damp;
            ai4_v3_hess_plan plan;
            std::shared_ptr<const ai4_v3_hess_plan> cached_col_sp;
            const ai4_v3_hess_plan * plan_ptr = nullptr;

            if (cur_damp >= 0.0) {
                const auto tp0 = std::chrono::steady_clock::now();
                bool plan_ok = false;
                if (!H_full.empty()) {
                    // Cache full-Hessian plans in thread-safe free-RAM-sized HessPlanCache keyed by
                    // (side=Col, Hessian content SHA-256 [+ col_div], K, rb, dst_type, damp) -- never raw pointers.
                    const bool can_cache_plan = (has_group_h && !used_hd_overlay && !yaqa_b_used && !g_diag_h_only &&
                                                 active_gid != UINT32_MAX && active_hess.kind == amp::AMP_HESS_FULL_TRIU);
                    const std::vector<float> * col_div_for_hash = nullptr;
                    bool use_group_hash = can_cache_plan;
                    if (use_group_hash && has_col_div_f) {
                        auto cit = fold_plan.col_div_by_tensor.find(sinfo.name);
                        if (cit != fold_plan.col_div_by_tensor.end() && cit->second.size() == (size_t) K_dim) {
                            col_div_for_hash = &cit->second;
                        } else {
                            use_group_hash = false; // Per-expert col_div modifies H_full directly
                        }
                    }
                    HessPlanCacheKey ckey;
                    ckey.side = HessPlanSide::Col;
                    ckey.hess_sha256 = hash_col_hess_key(
                        (use_group_hash ? active_group_triu_sha : nullptr), H_full, col_div_for_hash);
                    ckey.dim = K_dim;
                    ckey.blk = (int64_t) rb;
                    ckey.dst_type = slice_dst_type;
                    ckey.damp_bits = canonical_double_bits(cur_damp);
                    ckey.rho_bits = 0ULL;

                    cached_col_sp = hess_plan_cache.get_or_build_col(ckey, [&](size_t & est_bytes_out) -> std::shared_ptr<const ai4_v3_hess_plan> {
                        auto np = std::make_shared<ai4_v3_hess_plan>();
                        bool ok = false;
#ifdef GGML_USE_CUDA
                        if (!cpu_only) {
                            // Exclusive lock + headroom check trims idle lane arenas if needed and releases
                            // FP64 solver scratch (d_A) immediately after build so it never accumulates across lanes.
                            std::unique_lock<std::shared_mutex> plan_lk(encode_rw_mu);
                            const uint64_t need_plan_b = 2ULL * (uint64_t) K_dim * (uint64_t) K_dim * sizeof(double) + (512ULL << 20);
                            trim_all_lane_arenas_exclusive(need_plan_b, /*force_trim=*/false);
                            ok = ai4_v3_build_hess_plan_gpu_fp64(H_full.data(), K_dim, rb, slice_dst_type, cur_damp, nullptr, *np);
                            ai4_v3_cuda_release_thread_cache();
                        } else
#endif
                        {
                            ok = ai4_v3_build_hess_plan_fp64(H_full.data(), K_dim, rb, slice_dst_type, cur_damp, nullptr, *np);
                        }
                        if (!ok) return nullptr;
                        est_bytes_out = estimate_hess_plan_bytes(*np);
                        return np;
                    });
                    if (cached_col_sp) {
                        plan_ptr = cached_col_sp.get();
                        plan_ok = true;
                    }
                } else if (!h_diag.empty()) {
                    plan_ok = ai4_v3_build_hess_plan_diag_fp64(
                        h_diag.data(), K_dim, rb, slice_dst_type, cur_damp, nullptr, plan,
                        dead_res.active ? dead_res.mask.data() : nullptr,
                        dead_res.active);
                    if (plan_ok) plan_ptr = &plan;
                }
                const double p_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
                if (lane) lane->stats.timers.plan_sec += p_s;
                else timer_totals.plan_sec += p_s;
                if (extra_timers) extra_timers->plan_sec += p_s;
                if (!plan_ok) continue;
            }

            const ai4_v3_row_hess_plan * cur_row_ptr = nullptr;
            const double cur_row_rho = damp_ladder[di].row_rho;
            if (cur_row_damp >= 0.0 && !yaqa_A_full.empty()) {
                if (yaqa_row_ptr && std::abs(cur_row_damp - built_row_damp) < 1e-12 && std::abs(cur_row_rho - built_row_rho) < 1e-12) {
                    cur_row_ptr = yaqa_row_ptr;
                } else {
                    const auto trp0 = std::chrono::steady_clock::now();
                    // A different shrink weight rebuilds A_rho from the unshrunk pre-fold copy, then folds it.
                    std::vector<double> A_rung;
                    const std::vector<double> * A_src = &yaqa_A_full;
                    if (cur_row_rho >= 0.0 && !yaqa_A_raw_norm.empty() && std::abs(cur_row_rho - yaqa_rho) > 1e-12) {
                        make_shrunk_folded_output_factor(yaqa_A_raw_norm, M_dim, cur_row_rho, row_mul_p, A_rung);
                        A_src = &A_rung;
                    }
                    const int64_t retry_row_blk = (yaqa_row_ptr && yaqa_row_ptr->br > 0)
                        ? yaqa_row_ptr->br
                        : (int64_t) amp_effective_yaqa_row_blk(slice_dst_type, M_dim, yaqa_row_blk, yaqa_row_blk_set);
                    HessPlanCacheKey rkey;
                    rkey.side = HessPlanSide::Row;
                    rkey.hess_sha256 = hash_row_hess_key(*A_src);
                    rkey.dim = M_dim;
                    rkey.blk = retry_row_blk;
                    rkey.dst_type = GGML_TYPE_COUNT;
                    rkey.damp_bits = canonical_double_bits(cur_row_damp);
                    rkey.rho_bits = canonical_double_bits(cur_row_rho);
                    std::shared_ptr<const ai4_v3_row_hess_plan> built_row_sp =
                        hess_plan_cache.get_or_build_row(rkey, [&](size_t & est_bytes_out) -> std::shared_ptr<const ai4_v3_row_hess_plan> {
                            auto nrp = std::make_shared<ai4_v3_row_hess_plan>();
                            bool rp_ok = false;
#ifdef GGML_USE_CUDA
                            if (!cpu_only) {
                                std::unique_lock<std::shared_mutex> plan_lk(encode_rw_mu);
                                const uint64_t need_plan_b = 2ULL * (uint64_t) M_dim * (uint64_t) M_dim * sizeof(double) + (512ULL << 20);
                                trim_all_lane_arenas_exclusive(need_plan_b, /*force_trim=*/false);
                                rp_ok = ai4_v3_build_row_hess_plan_gpu_fp64(A_src->data(), M_dim, retry_row_blk, cur_row_damp, *nrp);
                                ai4_v3_cuda_release_thread_cache();
                            } else
#endif
                            {
                                rp_ok = ai4_v3_build_row_hess_plan_fp64(A_src->data(), M_dim, retry_row_blk, cur_row_damp, *nrp);
                            }
                            if (!rp_ok) return nullptr;
                            est_bytes_out = estimate_row_plan_bytes(*nrp);
                            return nrp;
                        });
                    const double rp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - trp0).count();
                    if (lane) lane->stats.timers.plan_sec += rp_s;
                    else timer_totals.plan_sec += rp_s;
                    if (extra_timers) extra_timers->plan_sec += rp_s;
                    if (!built_row_sp) {
                        fprintf(stderr, "[llama-amp-quantize] WARNING: YAQA A-factor row Hessian plan rebuild failed on '%s' (rung %zu, damp=%.4g)\n",
                                sinfo.name.c_str(), di, cur_row_damp);
                        continue;
                    }
                    if (row_plan_sp_holder) *row_plan_sp_holder = built_row_sp;
                    local_row_plan_sp = std::move(built_row_sp);
                    yaqa_row_ptr      = local_row_plan_sp.get();
                    built_row_damp    = cur_row_damp;
                    built_row_rho     = cur_row_rho;
                    cur_row_ptr       = yaqa_row_ptr;
                }
            }

            ai4_v3_encode_opts o = enc_opts;
            o.ldlq_damp = std::max(0.0, cur_damp);
            o.min_cos   = floor_cos;
            const bool use_yaqa_rw = damp_ladder[di].use_rw && !yaqa_row_w.empty();
            // Two-sided row plans: U_O carries the cross-block feedback but not the metric inside a row block, so AITk
            // gets per-row weights from the plan's conditional block diagonal S_O (already fold-corrected, since A_full
            // is divided by p_r p_c). Without this every row inside a block counted the same, whatever its Fisher.
            // Kill switch: AMP_ROW_PLAN_W=0.
            static const bool row_plan_w_on = [] { const char * v = getenv("AMP_ROW_PLAN_W"); return !(v && v[0] == '0'); }();
            std::vector<float> row_plan_w;
            if (cur_row_ptr && row_plan_w_on && ai4_v3_supports_row_w(slice_dst_type)) {
                const float * rmp = (row_mul_p && row_mul_p->size() >= (size_t) M_dim && E_total == 1) ? row_mul_p->data() : nullptr;
                if (rw_shrink_cfg.on && (int64_t) cur_row_ptr->S_O_diag.size() == M_dim) {
                    std::vector<double> fis((size_t) M_dim);
                    for (int64_t r = 0; r < M_dim; ++r) {
                        const double pr = (rmp && std::isfinite(rmp[r]) && std::abs(rmp[r]) > 1e-12f) ? (double) rmp[r] : 1.0;
                        fis[(size_t) r] = (double) cur_row_ptr->S_O_diag[(size_t) r] * pr * pr;
                    }
                    row_plan_w = amp::amp_row_weights_shrunk(fis.data(), M_dim, rmp, rw_shrink_cfg);
                } else {
                    (void) ai4_v3_row_plan_row_weights(*cur_row_ptr, row_plan_w);
                }
            }
            if (!row_plan_w.empty())       o.row_w = row_plan_w.data();
            else if (use_yaqa_rw)          o.row_w = yaqa_row_w.data();
            else if (!fold_row_w.empty())  o.row_w = fold_row_w.data();
            else                           o.row_w = nullptr;
            o.row_w_len = o.row_w ? M_dim : 0;
            // Count YAQA row weights as applied only for AITk types (row_w is a no-op on per-row-scale formats incl. Vernier);
            // fold-only weights are not YAQA. Two-sided row plans count through cur_row_ptr.
            const bool rw_effective = use_yaqa_rw && row_plan_w.empty() && ai4_v3_supports_row_w(slice_dst_type);
            rung_yaqa = (cur_row_ptr != nullptr) || rw_effective || yaqa_b_used;

            // Wire verified dead-neuron mask (computed above): dead_col_mask with sink_cap==0 is valid
            // for live_only_ridge / default --auto-errsink; sink_cap > 0 requires format support (P1 contract).
            uint64_t slice_sink_cnt = 0;
            if (dead_res.active) {
                const bool want_sink = (sink_cap > 0.0f);
                const bool allow_sink = want_sink && amp_ai4_v3_format_supports_sink_safe(slice_dst_type);
                o.dead_col_mask   = dead_res.mask.data();
                o.live_only_ridge = true;
                o.sink_cap        = allow_sink ? sink_cap : 0.0f;
                o.sink_n_obs      = (int64_t) slice_obs_u_for_dead;
                o.sink_min_obs    = auto_errsink_min_obs;
                o.sink_count_out  = &slice_sink_cnt;
                if (want_sink && !allow_sink) {
                    static std::atomic<uint64_t> dc_skip_cnt{ 0 };
                    if (dc_skip_cnt.fetch_add(1, std::memory_order_relaxed) < 8) {
                        fprintf(stderr, "[llama-amp-quantize] INFO: skipping sink_cap=%.3g on '%s' (%s does not support sink_cap; keeping live_only_ridge)\n",
                                (double) sink_cap, sinfo.name.c_str(), ggml_type_name(slice_dst_type));
                    }
                } else {
                    static std::atomic<uint64_t> dc_log_cnt{ 0 };
                    const uint64_t ln = dc_log_cnt.fetch_add(1, std::memory_order_relaxed);
                    if (ln < 16) {
                        printf("[llama-amp-quantize] AUTO-ERRSINK: '%s' e=%lld masked %lld/%lld exact-zero col(s) (n_obs=%llu, live_only_ridge=1, sink_cap=%.3g)\n",
                               sinfo.name.c_str(), (long long) he, (long long) dead_res.n_dead, (long long) K_dim,
                               (unsigned long long) slice_obs_u_for_dead, (double) o.sink_cap);
                    }
                }
            }

            const auto te0 = std::chrono::steady_clock::now();
            bool enc_ok = false;
            bool enc_oom = false;
            int erc = 0;
#ifdef GGML_USE_CUDA
            if (!cpu_only) {
                float gpu_ms = 0.0f;
                if (lane && lane->enc_ctx && ggml_is_aitvl(slice_dst_type)) {
                    std::shared_lock<std::shared_mutex> enc_lk(encode_rw_mu);
                    if (cur_row_ptr) {
                        erc = aitvl_cuda_encode_twosided_ctx(lane->enc_ctx, slice_dst_type, w_buf.data(), M_dim, K_dim, plan_ptr, cur_row_ptr, nullptr, o, dst_slice, slice_out_bytes, &gpu_ms);
                    } else {
                        erc = aitvl_cuda_encode_tensor_ex_ctx(lane->enc_ctx, slice_dst_type, w_buf.data(), M_dim, K_dim, plan_ptr, nullptr, o, dst_slice, slice_out_bytes, &gpu_ms);
                    }
                    lane->last_cuda_rc = erc;
                    enc_oom = (erc == -10 || erc == -20 || erc == 10);
                } else {
#ifdef GGML_USE_CUDA
                    // Non-ctx path (serial or auto-promote): acquire exclusive lock so active lane arenas
                    // cannot starve VRAM or double-lock on recursive plan builds (encode_rw_mu is never held by caller).
                    std::unique_lock<std::shared_mutex> enc_lk(encode_rw_mu);
                    const uint64_t need_enc_b = 4ULL * (uint64_t) M_dim * (uint64_t) K_dim * sizeof(float) +
                                                (uint64_t) K_dim * (uint64_t) K_dim * sizeof(float) +
                                                (cur_row_ptr ? ((uint64_t) M_dim * (uint64_t) M_dim * sizeof(float)) : 0ULL) +
                                                (512ULL << 20);
                    trim_all_lane_arenas_exclusive(need_enc_b, /*force_trim=*/false);
                    if (cur_row_ptr) {
                        erc = ai4_v3_cuda_encode_tensor_twosided(slice_dst_type, w_buf.data(), M_dim, K_dim, plan_ptr, cur_row_ptr, nullptr, o, dst_slice, slice_out_bytes, &gpu_ms);
                    } else {
                        erc = ai4_v3_cuda_encode_tensor_ex(slice_dst_type, w_buf.data(), M_dim, K_dim, plan_ptr, nullptr, o, dst_slice, slice_out_bytes, &gpu_ms);
                    }
                    if (slice_dst_type == GGML_TYPE_AIT4V_U2_512 || slice_dst_type == GGML_TYPE_AIT5V_U2_512) {
                        // -3 = device alloc/OOM in ait5v_encode.cu; 10 = malloc OOM in aitv_cuda_encode_twosided.
                        // -4 (transfer), -5 (kernel/cuBLAS), -6 (memcpy2D), -1/-2 (input), 11/12/13 are NOT OOM.
                        enc_oom = (erc == -3 || erc == 10);
                    } else if (ggml_is_aitvl(slice_dst_type)) {
                        // -10/-20 = alloc/workspace OOM in aitvl_encode.cu; 10 = alloc OOM. -11 is non-OOM transfer/sync/kernel.
                        enc_oom = (erc == -10 || erc == -20 || erc == 10);
                    } else {
                        // Generic V3 path: -10 (V3_CU_CHECK OOM) or 10 (TS_CU_GOTO OOM).
                        // -1 (non-OOM CUDA), -2 (cuBLAS), 11 (cuBLAS), 13 (non-OOM CUDA/transfer) are NOT OOM.
                        enc_oom = (erc == -10 || erc == 10);
                    }
#endif
                }
                enc_ok = (erc == 0);
            } else
#endif
            {
                if (cur_row_ptr) {
                    enc_ok = ai4_v3_cpu_encode_tensor_twosided(slice_dst_type, w_buf.data(), M_dim, K_dim, plan_ptr, cur_row_ptr, nullptr, o, dst_slice, slice_out_bytes);
                } else {
                    enc_ok = ai4_v3_cpu_encode_tensor_ex(slice_dst_type, w_buf.data(), M_dim, K_dim, plan_ptr, nullptr, o, dst_slice, slice_out_bytes);
                }
            }
            const double e_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
            if (lane) lane->stats.timers.encode_sec += e_s;
            else timer_totals.encode_sec += e_s;
            if (extra_timers) extra_timers->encode_sec += e_s;
            if (enc_oom) {
                // Never escalate damping rung or auto-promote on CUDA OOM / allocation failure.
                set_status(SliceEncStatus::Oom, false);
                err_out = "CUDA OOM/alloc failure (rc=" + std::to_string(erc) + ") on '" + sinfo.name +
                          "' slice " + std::to_string(e) + " (rung " + std::to_string(di) + ")";
                return false;
            }
            if (!enc_ok) {
                // Never climb the damping ladder or emit "NaNs=0," on an encoder execution/input error.
                const bool is_aitvl_or_ait5v = ggml_is_aitvl(slice_dst_type) ||
                                               slice_dst_type == GGML_TYPE_AIT4V_U2_512 ||
                                               slice_dst_type == GGML_TYPE_AIT5V_U2_512;
                const bool is_input_err = !cpu_only && (erc == 1 || erc == 2 || erc == 3 ||
                                                        (is_aitvl_or_ait5v && (erc == -1 || erc == -2)));
                set_status(is_input_err ? SliceEncStatus::InputError : SliceEncStatus::ExecError, false);
                err_out = std::string(cpu_only ? "CPU" : "CUDA") + " encoder " +
                          (is_input_err ? "input/format" : "execution") + " failure (rc=" + std::to_string(erc) +
                          ") on '" + sinfo.name + "' slice " + std::to_string(e) + " (rung " + std::to_string(di) + ")";
                return false;
            }

            if (!verify) {
                used_rung = di;
                rung_used_row_ptr = (cur_row_ptr != nullptr);
                rung_used_eff_rw  = rw_effective;
                slice_ok = true;
                break;
            }
            const auto tv0 = std::chrono::steady_clock::now();
            const double * h_diag_ptr = (h_diag.size() == (size_t) K_dim) ? h_diag.data() : nullptr;
            vstat = ai4_v3_verify_dequant_cpu(slice_dst_type, w_buf.data(), dst_slice, slice_out_bytes, M_dim, K_dim, floor_cos, /*check_all_slabs=*/true,
                                              h_diag_ptr, /*tiny_row_norm_eps=*/1e-7, /*unwt_cos_floor=*/0.90);
            any_verified = true;
            const double v_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();
            if (lane) lane->stats.timers.verify_sec += v_s;
            else timer_totals.verify_sec += v_s;
            if (extra_timers) extra_timers->verify_sec += v_s;
            {
                char rb[160];
                snprintf(rb, sizeof(rb), "%zu:d=%.3g%s cos=%.4f wcos=%.4f", di, cur_damp,
                         cur_row_damp >= 0.0 ? "+row" : "", vstat.min_cos, vstat.w_min_cos);
                if (!rung_trace.empty()) rung_trace += "; ";
                rung_trace += rb;
                static const bool verify_trace = [] { const char * v = getenv("AMP_VERIFY_TRACE"); return v && v[0] == '1'; }();
                if (verify_trace) {
                    fprintf(stderr, "[verify-trace] %s slice %lld rung %s ok=%d (%s; worst row %lld cos=%.4f, worst w-row %lld wcos=%.4f)\n",
                            sinfo.name.c_str(), (long long) e, rb, (int) vstat.ok, vstat.fail_reason,
                            (long long) vstat.worst_row, vstat.worst_row_cos, (long long) vstat.worst_wrow, vstat.worst_wrow_cos);
                }
            }
            if (vstat.ok && vstat.nan_count == 0) {
                used_rung = di;
                rung_used_row_ptr = (cur_row_ptr != nullptr);
                rung_used_eff_rw  = rw_effective;
                slice_ok = true;
                break;
            }
        }

        const bool rp_dropped = slice_ok && yaqa_row_ptr != nullptr && !rung_used_row_ptr;
        const bool rw_dropped = slice_ok && have_rw && ai4_v3_supports_row_w(slice_dst_type) && !rung_used_eff_rw;
        if (rp_dropped || rw_dropped) {
            const char * what_drop = rp_dropped ? "YAQA A-factor row Hessian plan" : "YAQA diagonal row-weight vector";
            if (!allow_yaqa_a_drop) {
                err_out = std::string(what_drop) + " dropped during damping escalation on '" + sinfo.name +
                          "' (rung " + std::to_string(used_rung) + "); pass --allow-yaqa-a-drop to override";
                return false;
            }
            if (!tensor_yaqa_a_dropped_acc) {
                if (lane) ++lane->stats.yaqa_row_plan_drops;
                else ++fb_cnt.yaqa_row_plan_drops;
                tensor_yaqa_a_dropped_acc = true;
                fprintf(stderr, "[llama-amp-quantize] WARNING: --allow-yaqa-a-drop: %s dropped on damping rung %zu for '%s' (output marked non-release)\n",
                        what_drop, used_rung, sinfo.name.c_str());
            }
        }
        if (have_yf && slice_is_v3) {
            if (lane) ++lane->stats.yaqa_slices_eligible;
            else ++yaqa_slices_eligible;
            if (slice_ok && !rung_yaqa && have_rw && !ai4_v3_supports_row_w(slice_dst_type) && yaqa_row_ptr == nullptr && !yaqa_b_used) {
                if (lane) ++lane->stats.yaqa_slices_diag_noop;
                else ++yaqa_slices_diag_noop;
            }
        }
        if (slice_ok && rung_yaqa) {
            if (lane) ++lane->stats.yaqa_slices_applied;
            else ++yaqa_slices_applied;
        }
        if (!slice_ok) {
            if (!any_verified) {
                set_status(SliceEncStatus::ExecError, false);
                err_out = "Hessian plan build failed across all " + std::to_string(damp_ladder.size()) +
                          " damping rung(s) on '" + sinfo.name + "' slice " + std::to_string(e) +
                          " (verification never ran)";
                return false;
            }
            const bool v_zero_nans = (vstat.nan_count == 0 && verify && !rung_trace.empty());
            set_status(SliceEncStatus::VerifyFail, v_zero_nans);
            char diag[384];
            snprintf(diag, sizeof(diag),
                     " (min_cos=%.6f, NaNs=%lld, floor=%.4f, %zu damping rung(s) tried; last rung: %s; worst row %lld cos=%.4f norm=%.3gx median"
                     ", worst H-weighted row %lld wcos=%.4f, w_min_cos=%.4f)",
                     vstat.min_cos, (long long) vstat.nan_count, floor_cos, damp_ladder.size(), vstat.fail_reason,
                     (long long) vstat.worst_row, vstat.worst_row_cos, vstat.worst_row_rel_norm,
                     (long long) vstat.worst_wrow, vstat.worst_wrow_cos, vstat.w_min_cos);
            err_out = "encode/verification failed on '" + sinfo.name + "' slice " + std::to_string(e) + diag +
                      " [rungs: " + rung_trace + "]";
            return false;
        }
        if (used_rung > 0) ++tensor_esc_acc;
        tensor_max_rung_acc = std::max(tensor_max_rung_acc, used_rung);
        if (E_total > 1) {
            ++damp_tel.moe_slices;
            if (used_rung == 0) ++damp_tel.moe_rung0;
            else ++damp_tel.moe_escalated;
            if (is_rare_adapted) {
                ++damp_tel.moe_rare_adapted;
                if (used_rung > 0) ++damp_tel.moe_rare_escalated;
            }
            damp_tel.moe_max_rung = std::max(damp_tel.moe_max_rung, used_rung);
        } else if (lane) {
            ++lane->stats.dense_slices;
            if (used_rung == 0) ++lane->stats.dense_rung0;
            else ++lane->stats.dense_escalated;
            lane->stats.dense_max_rung = std::max(lane->stats.dense_max_rung, used_rung);
        } else {
            ++damp_tel.dense_slices;
            if (used_rung == 0) ++damp_tel.dense_rung0;
            else ++damp_tel.dense_escalated;
            damp_tel.dense_max_rung = std::max(damp_tel.dense_max_rung, used_rung);
        }
        if (verify) {
            sum_sqnr_acc += vstat.sqnr_db;
            min_cos_acc   = std::min(min_cos_acc, vstat.min_cos);
            if (lane) {
                lane->stats.sum_sqnr += vstat.sqnr_db;
                lane->stats.min_cos   = std::min(lane->stats.min_cos, vstat.min_cos);
                ++lane->stats.verify_slices;
                if (vstat.used_weighted_verify) {
                    lane->stats.sum_w_sqnr += vstat.w_sqnr_db;
                    lane->stats.min_w_cos   = std::min(lane->stats.min_w_cos, vstat.w_min_cos);
                    ++lane->stats.weighted_verify_slices;
                }
            } else {
                run_sum_sqnr     += vstat.sqnr_db;
                run_min_cos_all   = std::min(run_min_cos_all, vstat.min_cos);
                ++verify_slices_total;
                if (vstat.used_weighted_verify) {
                    run_sum_w_sqnr   += vstat.w_sqnr_db;
                    run_min_w_cos_all = std::min(run_min_w_cos_all, vstat.w_min_cos);
                    ++weighted_verify_slices;
                }
            }
        }
        return true;
    };

    // Output side of a YAQA factor for one encoded matrix (a whole tensor, or one tier of a HiLo split).
    struct YaqaOutputPlan {
        std::vector<double>                        A_full;                // in: unpacked, unfolded A [M, M]; out: shrunk and folded
        std::vector<double>                        A_raw_norm;            // unshrunk, pre-fold, mean diagonal 1 (convex shrink on)
        int64_t                                    row_blk        = 0;    // in: row block of the plan (0: the default for the type)
        double                                     rho            = -1.0;
        double                                     pr_damp        = -1.0;
        ai4_v3_row_hess_plan                       row_plan;
        std::shared_ptr<const ai4_v3_row_hess_plan> row_plan_sp;
        const ai4_v3_row_hess_plan *               row_ptr        = nullptr; // &row_plan or row_plan_sp.get() once built
        double                                     built_row_damp = -1.0;
        double                                     built_row_rho  = -1.0;
    };
    auto yaqa_factor_has_full_a = [](const amp::AmpYaqaFactor & yf) {
        return !yf.a_is_diag && !yf.a_is_moe_diag && !yf.A_triu_f32.empty() &&
               (yf.E == 1 || yf.a_is_moe_shared_full);
    };
    auto load_yaqa_factor = [&](const std::string & name, int64_t K, int64_t M, int64_t E, amp::AmpYaqaFactor & yf, std::string & err_out,
                                const std::vector<int64_t> * expert_map_override = nullptr, bool has_expert_map_override = false) -> bool {
        std::string yerr;
        const std::vector<int64_t> * emap = has_expert_map_override ? expert_map_override : cur_expert_map;
        if (emap) {
            err_out = "--expert-id-map cannot be combined with YAQA factors (they are indexed by local expert): '" + name + "'";
            return false;
        }
        std::lock_guard<std::mutex> lk(yaqa_mu);
        if (!yaqa_reader.load_factor(name, yf, &yerr)) {
            err_out = "failed loading YAQA factor for '" + name + "': " + yerr;
            return false;
        }
        if (yf.M != M || yf.K != K || yf.E != E) {
            err_out = "YAQA factor shape mismatch on '" + name + "' (got [" +
                      std::to_string(yf.K) + "x" + std::to_string(yf.M) + "x" + std::to_string(yf.E) +
                      "], expected [" + std::to_string(K) + "x" + std::to_string(M) + "x" + std::to_string(E) + "])";
            return false;
        }
        if (!yaqa_keep_cal_b && yf.B_triu_f32.empty() && !warned_a_only_yaqa_b) {
            warned_a_only_yaqa_b = true;
            fprintf(stderr, "[llama-amp-quantize] WARNING: --yaqa-keep-cal-b=0 requested, but YAQA file contains A-only factors (no B); keeping .ampcal B\n");
        }
        return true;
    };
    // Shrinks and folds op.A_full (empty: the triangle did not unpack) and builds its row plan. row_mul is the fold already in, or
    // applied with, the encoded rows. A failure is an error unless --allow-yaqa-a-drop, which leaves op.row_ptr null.
    auto build_yaqa_output_plan = [&](const std::string & label, int64_t M, ggml_type type, const std::vector<float> * row_mul,
                                      YaqaOutputPlan & op, bool & a_dropped, std::string & err_out,
                                      uint64_t * yaqa_drops_out = nullptr) -> bool {
        const amp::AmpOutputShrinkCfg shrink_cfg = amp::amp_output_shrink_cfg_from_env();
        double row_damp = yaqa_damp_out;
        bool a_ok = !op.A_full.empty();
        if (a_ok && shrink_cfg.on) {
            // A_rho = (1 - rho) I + rho A_hat from the normalized unshrunk copy, then the SwiGLU fold.
            op.A_raw_norm = std::move(op.A_full);
            amp::AmpOutputShrinkCfg norm_only = shrink_cfg;
            norm_only.on = false;
            double pr_raw = 0.0;
            a_ok = amp::amp_shrink_output_hessian_full(op.A_raw_norm.data(), M, norm_only, &pr_raw) > 0.0;
            if (a_ok) {
                op.rho = amp::amp_compute_convex_rho(pr_raw, M, shrink_cfg);
                row_damp = (op.rho < 1.0) ? 1e-3 : yaqa_damp_out;
                make_shrunk_folded_output_factor(op.A_raw_norm, M, op.rho, row_mul, op.A_full);
                const double inv_m = 1.0 / (double) M;
                const double pr_shr = 1.0 / (inv_m + op.rho * op.rho * (1.0 / pr_raw - inv_m));
                printf("[yaqa-shrink] %s M=%lld PR=%.1f->%.1f rho=%.3f br=%lld\n",
                       label.c_str(), (long long) M, pr_raw, std::min(pr_shr, (double) M), op.rho,
                       (long long) (op.row_blk > 0 ? op.row_blk : amp_effective_yaqa_row_blk(type, M, yaqa_row_blk, yaqa_row_blk_set)));
            } else {
                op.A_raw_norm.clear();
            }
        } else if (a_ok) {
            // Consistent with SwiGLU row_mul folding: if W_r <- p_r * W_r, then H_O[i,j] <- H_O[i,j] / (p_i * p_j)!
            if (row_mul && (int64_t) row_mul->size() >= M) {
                for (int64_t r = 0; r < M; ++r) {
                    const double inv_pr = ((*row_mul)[(size_t) r] != 0.0f) ? (1.0 / (double) (*row_mul)[(size_t) r]) : 1.0;
                    for (int64_t c = 0; c < M; ++c) {
                        const double inv_pc = ((*row_mul)[(size_t) c] != 0.0f) ? (1.0 / (double) (*row_mul)[(size_t) c]) : 1.0;
                        op.A_full[(size_t) r * (size_t) M + (size_t) c] *= inv_pr * inv_pc;
                    }
                }
            }
        }
        if (!a_ok) {
            if (!allow_yaqa_a_drop) {
                err_out = "YAQA A-factor triangle unpack failed on '" + label + "' (M=" +
                          std::to_string((long long) M) + "); refusing silent A-factor drop (pass --allow-yaqa-a-drop to override)";
                return false;
            }
            if (yaqa_drops_out) ++(*yaqa_drops_out);
            else ++fb_cnt.yaqa_row_plan_drops;
            a_dropped = true;
            fprintf(stderr, "[llama-amp-quantize] WARNING: --allow-yaqa-a-drop: YAQA A-factor triangle unpack failed on '%s' (M=%lld); dropping A factor (output marked non-release)\n",
                    label.c_str(), (long long) M);
            return true;
        }
        {
            const double pr = amp::amp_matrix_participation_ratio(op.A_full.data(), M);
            op.pr_damp = amp::amp_pr_damp_out(pr, M, yaqa_damp_out);
            fprintf(stderr, "[yaqa-pr] %s M=%lld eff_rank=%.1f (%.2f%%) damp_out=%.3f\n",
                    label.c_str(), (long long) M, pr, 100.0 * pr / (double) M, op.pr_damp);
        }
        const double eff_row_damp = !op.A_raw_norm.empty() ? row_damp : ((op.pr_damp > 0.0) ? op.pr_damp : row_damp);
        const int64_t eff_row_blk = op.row_blk > 0
            ? op.row_blk
            : (int64_t) amp_effective_yaqa_row_blk(type, M, yaqa_row_blk, yaqa_row_blk_set);
        const double built_rho_val = (!op.A_raw_norm.empty() && op.rho < 1.0) ? op.rho : -1.0;
        HessPlanCacheKey rkey;
        rkey.side = HessPlanSide::Row;
        rkey.hess_sha256 = hash_row_hess_key(op.A_full);
        rkey.dim = M;
        rkey.blk = eff_row_blk;
        rkey.dst_type = GGML_TYPE_COUNT;
        rkey.damp_bits = canonical_double_bits(eff_row_damp);
        rkey.rho_bits = canonical_double_bits(built_rho_val);
        op.row_plan_sp = hess_plan_cache.get_or_build_row(rkey, [&](size_t & est_bytes_out) -> std::shared_ptr<const ai4_v3_row_hess_plan> {
            auto nrp = std::make_shared<ai4_v3_row_hess_plan>();
            bool rp_ok = false;
#ifdef GGML_USE_CUDA
            if (!cpu_only) {
                std::unique_lock<std::shared_mutex> plan_lk(encode_rw_mu);
                const uint64_t need_plan_b = 2ULL * (uint64_t) M * (uint64_t) M * sizeof(double) + (512ULL << 20);
                trim_all_lane_arenas_exclusive(need_plan_b, /*force_trim=*/false);
                rp_ok = ai4_v3_build_row_hess_plan_gpu_fp64(op.A_full.data(), M, eff_row_blk, eff_row_damp, *nrp);
                ai4_v3_cuda_release_thread_cache();
            } else
#endif
            {
                rp_ok = ai4_v3_build_row_hess_plan_fp64(op.A_full.data(), M, eff_row_blk, eff_row_damp, *nrp);
            }
            if (!rp_ok) return nullptr;
            est_bytes_out = estimate_row_plan_bytes(*nrp);
            return nrp;
        });
        if (op.row_plan_sp) {
            op.row_ptr        = op.row_plan_sp.get();
            op.built_row_damp = eff_row_damp;
            op.built_row_rho  = built_rho_val;
            return true;
        }
        if (!allow_yaqa_a_drop) {
            err_out = "YAQA A-factor row Hessian plan failed on '" + label + "' (M=" +
                      std::to_string((long long) M) + ", damp=" + std::to_string(row_damp) +
                      "); refusing silent A-factor drop (pass --allow-yaqa-a-drop to override)";
            return false;
        }
        if (yaqa_drops_out) ++(*yaqa_drops_out);
        else ++fb_cnt.yaqa_row_plan_drops;
        a_dropped = true;
        fprintf(stderr, "[llama-amp-quantize] WARNING: --allow-yaqa-a-drop: YAQA A-factor row Hessian plan failed on '%s' (M=%lld, damp=%.4g); dropping A factor (output marked non-release)\n",
                label.c_str(), (long long) M, row_damp);
        return true;
    };

    // [M5] per-expert-matrix report (one row each): what tier it got and, for MXFP4 sources, whether the move was exact.
    uint64_t m5_rows_native = 0, m5_rows_nv_exact = 0, m5_rows_nv_inexact = 0, m5_rows_ai = 0;
    uint64_t m5_rows_written = 0, m5_tensors_fresh = 0, m5_tensors_resumed = 0;
    if (m5_active && !m5_report_path.empty()) {
        m5_report_tmp = amp::make_unique_tmp_path(fs::path(m5_report_path));
        m5_report.open(m5_report_tmp, std::ios::trunc);
        if (!m5_report) return fail_write("cannot open the --m5-report temp file '" + m5_report_tmp.string() + "'");
        m5_report << "tensor\tlayer\texpert\tgroup\tslot\ttier\texact\tshift_pow2\tscale_spread\tflushed_blocks\tsaturated_blocks\tenergy_lost_rel\n";
    }

    // (fb_cnt declared above prepare_and_encode_slice)
    // Longest-Processing-Time-first (LPT) shard assignment across workers (assembly still walks tid 0..n_in-1 in exact order -> bit-identical bytes).
    // HiLo splits cost nothing here: they have no shard format, so the assembling pass encodes them.
    std::vector<int> lpt_worker_of_tid;
    if (new_promotions_this_pass && shard_worker_m == 0) {
        printf("[llama-amp-quantize] AUTO-PROMOTE: rebuilding GGUF header and reassembling from shards (%zu tensor(s), +%.2f MiB total)...\n",
               auto_promoted_types.size(), (double) auto_promote_extra_bytes / (1024.0 * 1024.0));
        fflush(stdout);
        if (fout.is_open()) fout.close();
        { std::error_code ec; fs::remove(tmp_out_path, ec); }
        for (auto & sf : shard_fins) if (sf.is_open()) sf.close();
        if (ggml_bucket_meta) ggml_free(ggml_bucket_meta);
        gguf_free(gf_out);
        for (const auto & kv : auto_promoted_types) {
            alloc.target_types[kv.first] = kv.second;
        }
        promo_reassembly = true;
        goto auto_promote_retry;
    }
    if (!auto_promoted_types.empty()) {
        printf("[llama-amp-quantize] AUTO-PROMOTE summary: promoted %zu outlier tensor(s) (+%.2f MiB total)\n",
               auto_promoted_types.size(), (double) auto_promote_extra_bytes / (1024.0 * 1024.0));
    }

    if (shard_worker_m > 0) {
        auto type_cost_weight = [&](ggml_type tt, const std::string & tname) -> uint64_t {
            uint64_t w = 1ULL;
            if (ggml_is_aitvl(tt)) w = 10ULL;
            else if (ai4_v3_is_v3_type(tt) || bucket_meta_by_tensor.count(tname)) w = 4ULL;
            if (have_yaqa && ai4_v3_is_v3_type(tt)) w += 2ULL;
            return w;
        };
        std::vector<uint64_t> costs((size_t) n_in, 0u);
        for (int64_t j = 0; j < n_in; ++j) {
            const auto & jinfo = alloc_inputs[(size_t) j];
            const uint64_t elems = (uint64_t) std::max<int64_t>(1, jinfo.ne[0]) *
                                   (uint64_t) std::max<int64_t>(1, jinfo.ne[1]) *
                                   (uint64_t) std::max<int64_t>(1, jinfo.ne[2]);
            uint64_t weight = 1ULL;
            if (const auto hpit = hilo_plans.find(jinfo.name); hpit != hilo_plans.end()) {
                // HiLo splits are fully atomic/resumable via .hshard files, so distribute them across all GPU workers.
                weight = std::max(type_cost_weight(hpit->second.type_hi, jinfo.name),
                                  type_cost_weight(hpit->second.type_lo, jinfo.name));
            } else {
                const ggml_type jdt = alloc.target_types.at(jinfo.name);
                weight = type_cost_weight(jdt, jinfo.name);
            }
            costs[(size_t) j] = elems * weight;
        }
        lpt_worker_of_tid = amp::assign_shards_lpt(costs, shard_worker_m);
    }

    // S8: Route dense Vernier (E == 1, ggml_is_aitvl) runs through S4 LaneScheduler (with S6 AitvlEncCtx).
    // Interleaved verbatim copies and 1D norm overrides stay in the same run so norms never fragment batches;
    // all GGUF writes, shard submits, counter updates, and auto-promote global-budget checks stay strictly serial
    // in original tensor order inside callbacks.commit. Kill switch: AMP_ENC_LANES=1.
    struct DenseLaneAggregateStats {
        size_t   runs               = 0;
        size_t   total_jobs         = 0;
        size_t   dense_jobs         = 0;
        size_t   max_eff_lanes      = 0;
        size_t   max_in_flight      = 0;
        uint64_t peak_vram_reserved = 0;
        size_t   oom_requeues       = 0;
        size_t   oversized          = 0;
    } dense_lane_agg;

    auto load_group_hess_for_lane = [&](const std::string & tname, int64_t K_dim, int64_t E_tensor,
                                        bool require_v3_hess, bool observed,
                                        std::shared_ptr<const CachedCalGroup> & group_out,
                                        const std::vector<int64_t> * & expert_map_out,
                                        bool & has_group_h_out,
                                        std::string & err_out) -> bool {
        has_group_h_out = false;
        expert_map_out = nullptr;
        group_out.reset();
        uint32_t gid = UINT32_MAX;
        if (have_cal) {
            std::lock_guard<std::mutex> lk(cal_mu);
            gid = cal_reader.find_group_for_tensor(tname);
        }
        if (gid != UINT32_MAX) {
            group_out = cal_group_cache.get(gid);
            if (!group_out) {
                std::lock_guard<std::mutex> lk(cal_mu);
                group_out = cal_group_cache.get(gid);
                if (!group_out) {
                    auto ng = std::make_shared<CachedCalGroup>();
                    ng->gid = gid;
                    std::string herr;
                    if (!cal_reader.load_hess_group(gid, ng->data, &herr)) {
                        err_out = "failed loading Hessian group for " + tname + ": " + herr;
                        return false;
                    }
                    if (ng->data.kind == amp::AMP_HESS_FULL_TRIU && !ng->data.shared_triu_f32.empty()) {
                        amp::Sha256 gs;
                        gs.update_str("group-triu-v1");
                        gs.update_pod((uint64_t) ng->data.K);
                        gs.update(ng->data.shared_triu_f32.data(), ng->data.shared_triu_f32.size() * sizeof(float));
                        ng->full_triu_sha256 = gs.finish();
                    }
                    ng->bytes = (ng->data.shared_triu_f32.size() + ng->data.expert_triu_f32.size()) * sizeof(float) +
                                ng->data.diag_f64.size() * sizeof(double);
                    cal_group_cache.put(ng);
                    group_out = std::move(ng);
                }
            }
            has_group_h_out = (group_out->data.K == K_dim);
            if (has_group_h_out && group_out->data.n_experts > 1) {
                const int lay = amp::amp_parse_layer_idx(tname);
                auto mit = expert_id_maps.find(lay);
                if (mit == expert_id_maps.end()) mit = expert_id_maps.find(-1);
                if (mit != expert_id_maps.end()) {
                    const auto & ids = mit->second;
                    if (!amp::amp_validate_expert_map(ids, E_tensor, group_out->data.n_experts, &err_out)) {
                        err_out += " (tensor '" + tname + "')";
                        return false;
                    }
                    expert_map_out = &ids;
                } else if (amp::amp_expert_map_required(E_tensor, group_out->data.n_experts)) {
                    err_out = "calibration group for '" + tname + "' has " + std::to_string(group_out->data.n_experts) +
                              " experts but the tensor has " + std::to_string(E_tensor) +
                              ": matching by name and shape would give local expert i the Hessian of ORIGINAL expert i. Pass --expert-id-map with the original expert id of each local expert";
                    return false;
                }
            }
        }
        if (require_v3_hess && have_cal && !has_group_h_out && !allow_unwt && observed) {
            err_out = "missing Hessian in .ampcal for '" + tname +
                      "' (refusing silent unweighted fallback; pass --allow-unweighted to override)";
            return false;
        }
        return true;
    };

    auto merge_dense_lane_stats = [&](const DenseSliceStatsDelta & ds) {
        n_slices_full_h += ds.n_slices_full_h;
        n_slices_diag_h += ds.n_slices_diag_h;
        n_slices_unwt   += ds.n_slices_unwt;
        for (int pi = 0; pi < (int) amp::AMP_PROV_COUNT; ++pi) n_slice_prov[pi] += ds.n_slice_prov[pi];
        n_slices_hessdown        += ds.n_slices_hessdown;
        fb_cnt.yaqa_row_plan_drops += (uint32_t) std::min<uint64_t>(ds.yaqa_row_plan_drops, UINT32_MAX);
        yaqa_slices_eligible     += ds.yaqa_slices_eligible;
        yaqa_slices_diag_noop    += ds.yaqa_slices_diag_noop;
        yaqa_slices_applied      += ds.yaqa_slices_applied;
        damp_tel.dense_slices    += ds.dense_slices;
        damp_tel.dense_rung0     += ds.dense_rung0;
        damp_tel.dense_escalated += ds.dense_escalated;
        damp_tel.dense_max_rung   = std::max(damp_tel.dense_max_rung, ds.dense_max_rung);
        if (ds.verify_slices > 0) {
            run_sum_sqnr        += ds.sum_sqnr;
            run_min_cos_all      = std::min(run_min_cos_all, ds.min_cos);
            verify_slices_total += ds.verify_slices;
        }
        if (ds.weighted_verify_slices > 0) {
            run_sum_w_sqnr         += ds.sum_w_sqnr;
            run_min_w_cos_all       = std::min(run_min_w_cos_all, ds.min_w_cos);
            weighted_verify_slices += ds.weighted_verify_slices;
        }
        timer_totals.plan_sec   += ds.timers.plan_sec;
        timer_totals.encode_sec += ds.timers.encode_sec;
        timer_totals.verify_sec += ds.timers.verify_sec;
    };

    auto is_dense_lane_verbatim = [&](const amp::AmpAllocTensorInfo & info, const ggml_tensor * t, ggml_type dst_type,
                                      bool has_norm_ov, bool has_col_div, bool has_row_mul) -> bool {
        return dst_type == t->type && !has_norm_ov && !has_col_div && !has_row_mul &&
               bucket_meta_by_tensor.count(info.name) == 0 && hilo_plans.count(info.name) == 0;
    };
    auto is_dense_lane_norm_ov = [&](const amp::AmpAllocTensorInfo & info, bool has_norm_ov) -> bool {
        return has_norm_ov && bucket_meta_by_tensor.count(info.name) == 0 && hilo_plans.count(info.name) == 0;
    };
    auto is_dense_lane_aitvl = [&](const amp::AmpAllocTensorInfo & info, const ggml_tensor * t, ggml_type dst_type,
                                   bool has_norm_ov, bool has_col_div, bool has_row_mul) -> bool {
        const int64_t E = std::max<int64_t>(1, t->ne[2]);
        return E == 1 && ggml_is_aitvl(dst_type) &&
               !is_dense_lane_verbatim(info, t, dst_type, has_norm_ov, has_col_div, has_row_mul) &&
               !has_norm_ov && bucket_meta_by_tensor.count(info.name) == 0 && hilo_plans.count(info.name) == 0;
    };

    auto run_dense_lane_batch = [&](std::vector<int64_t> & batch_tids, std::string & fail_msg_out) -> bool {
        if (batch_tids.empty()) return true;
        enum class DenseKind : uint8_t { Verbatim = 0, NormOv = 1, Aitvl = 2 };
        enum class DenseResultKind : uint8_t { Verbatim = 0, NormOv = 1, Resumed = 2, Reused = 3, Encoded = 4, NeedAutoPromote = 5 };
        struct DenseItemMeta {
            int64_t   tid = -1;
            DenseKind kind = DenseKind::Verbatim;
            ggml_type dst_type = GGML_TYPE_COUNT;
            int64_t   K = 0, M = 0, E = 1;
            size_t    raw_bytes = 0;
            bool      has_col_div = false;
            bool      has_row_mul = false;
            bool      is_v3 = false;
            bool      use_yaqa_tensor = false;
            bool      std_need_hd = false;
        };
        struct DenseJobPayload {
            DenseResultKind         rkind = DenseResultKind::Verbatim;
            std::vector<uint8_t>    encoded_all;
            std::vector<uint8_t>    raw_in_for_promo;
            amp::AmpYaqaFactor      yf_for_promo;
            bool                    has_group_h = false;
            bool                    moe_rare_damp_active = false;
            bool                    yaqa_marker = false;
            bool                    yadrop_marker = false;
            bool                    tensor_yaqa_used = false;
            bool                    tensor_yaqa_a_dropped = false;
            bool                    reuse_skip_unverified_fold = false;
            bool                    reuse_skip_type_mismatch = false;
            std::string             reuse_skip_reason;
            size_t                  reuse_donor_idx = 0;
            std::array<uint8_t, 32> src_t_sha{};
            std::array<uint8_t, 32> eff_cfg_bound{};
            std::vector<int32_t>    hd_ids;
            std::set<std::pair<std::string, int32_t>> resumed_hd;
            double                  sum_sqnr = 0.0;
            double                  min_cos = 1.0;
            uint64_t                tensor_esc = 0;
            uint64_t                tensor_rare = 0;
            size_t                  tensor_max_rung = 0;
            std::string             orig_serr;
            bool                    verify_failed_zero_nans = false;
            DenseSliceStatsDelta    stats;
        };

        std::vector<DenseItemMeta> metas;
        metas.reserve(batch_tids.size());
        size_t n_dense_aitvl = 0;
        for (int64_t btid : batch_tids) {
            const auto & info = alloc_inputs[(size_t) btid];
            const ggml_tensor * t = ggml_get_tensor(ggml_in, info.name.c_str());
            DenseItemMeta m;
            m.tid         = btid;
            m.dst_type    = alloc.target_types.at(info.name);
            m.K           = t->ne[0];
            m.M           = std::max<int64_t>(1, t->ne[1]);
            m.E           = std::max<int64_t>(1, t->ne[2]);
            m.raw_bytes   = ggml_nbytes(t);
            m.has_col_div = (fold_plan.col_div_by_tensor.count(info.name) > 0);
            m.has_row_mul = (fold_plan.row_mul_by_tensor.count(info.name) > 0);
            m.is_v3       = ai4_v3_is_v3_type(m.dst_type);
            const bool has_norm_ov = (fold_plan.norm_overrides_f32.count(info.name) > 0);
            if (is_dense_lane_verbatim(info, t, m.dst_type, has_norm_ov, m.has_col_div, m.has_row_mul)) {
                m.kind = DenseKind::Verbatim;
            } else if (is_dense_lane_norm_ov(info, has_norm_ov)) {
                m.kind = DenseKind::NormOv;
            } else {
                m.kind = DenseKind::Aitvl;
                m.use_yaqa_tensor = (have_yaqa && m.is_v3 && yaqa_reader.has_tensor(info.name));
                m.std_need_hd     = (!hd_overlay.empty() && amp::hd_is_down_weight(info.name));
                ++n_dense_aitvl;
            }
            metas.push_back(m);
        }

        // S4 executes jobs on worker thread(s) and commits strictly in original index order on the caller thread.
        amp::enc_lanes::LaneConfig lcfg;
#ifdef GGML_USE_CUDA
        lcfg.max_lanes = (!cpu_only && n_dense_aitvl > 1) ? 8u : 1u;
        lcfg.ignore_env = cpu_only;
#else
        lcfg.max_lanes = 1u;
        lcfg.ignore_env = true;
#endif
        lcfg.stop_on_failure = true;
        lcfg.max_oom_retries = 1u;
        lcfg.allow_oversized_alone = true;
        std::atomic<bool> commit_failed{false};
#ifdef GGML_USE_CUDA
        if (!cpu_only && n_dense_aitvl > 1) {
            lcfg.query_free_vram_bytes = [&lane_ctx_reg](uint64_t * out_free, uint64_t * out_total) -> bool {
                size_t f = 0, tot = 0;
                if (cudaMemGetInfo(&f, &tot) != cudaSuccess) return false;
                // Add back reusable grow-only arena bytes so lanes do not deadlock against their own arenas.
                const uint64_t arena = lane_ctx_reg.arena_bytes_total.load(std::memory_order_relaxed);
                const uint64_t eff_free = std::min<uint64_t>((uint64_t) tot, (uint64_t) f + arena);
                if (out_free) *out_free = eff_free;
                if (out_total) *out_total = (uint64_t) tot;
                return true;
            };
        }
#endif

        std::vector<amp::enc_lanes::LaneJob> ljobs;
        ljobs.reserve(metas.size());
        for (size_t i = 0; i < metas.size(); ++i) {
            const DenseItemMeta & m = metas[i];
            const auto & info = alloc_inputs[(size_t) m.tid];
            amp::enc_lanes::LaneJob job;
            job.index = i;
            job.name  = info.name;
            if (m.kind == DenseKind::Aitvl) {
                uint32_t gid = UINT32_MAX;
                if (have_cal) {
                    std::lock_guard<std::mutex> lk(cal_mu);
                    gid = cal_reader.find_group_for_tensor(info.name);
                }
                // Non-zero co-scheduling key groups tensors sharing an input Hessian (e.g. q/k/v, gate/up).
                job.hessian_key = (gid != UINT32_MAX) ? (uint64_t(gid) + 1ULL) : 0ULL;
                job.work_estimate = (uint64_t) m.K * (uint64_t) m.M;
                const uint64_t mat_b = (uint64_t) m.M * (uint64_t) m.K * sizeof(float);
                uint64_t ws_b = 256ULL << 20;
                const bool is_v2_exact = (m.dst_type == GGML_TYPE_AIT25V2 || m.dst_type == GGML_TYPE_AIT3V2 || m.dst_type == GGML_TYPE_AIT35V2) &&
                                         (g_aitvl_v2_search_tag == "fast-exact");
                if (is_v2_exact) {
                    const uint64_t ring_k = (uint64_t) std::max<int64_t>(256, ggml_aitvl_ring_k(m.K));
                    const uint64_t steps  = ring_k / 2ULL;
                    const uint64_t job_b  = steps * (1ULL << 15) + 2ULL * (1ULL << 15) * sizeof(uint16_t);
                    const uint64_t blks   = std::max<uint64_t>(1ULL, (uint64_t) m.K / ring_k);
                    const uint64_t rows_w = m.use_yaqa_tensor
                        ? (uint64_t) std::min<int64_t>(m.M, amp_effective_yaqa_row_blk(m.dst_type, m.M, yaqa_row_blk, yaqa_row_blk_set))
                        : (uint64_t) m.M;
                    const uint64_t wave_jobs = std::min<uint64_t>(128ULL, std::max<uint64_t>(1ULL, rows_w * blks));
                    ws_b = std::max<uint64_t>(ws_b, wave_jobs * job_b + (64ULL << 20));
                }
                uint64_t est_vram = 4ULL * mat_b + ws_b;
                if (m.use_yaqa_tensor) est_vram += (uint64_t) m.M * (uint64_t) m.M * sizeof(float);
                if (gid != UINT32_MAX) est_vram += std::min<uint64_t>(256ULL << 20, ((uint64_t) m.K * (uint64_t) m.K * sizeof(float)) / 4ULL);
                job.vram_bytes = est_vram;
            }
            job.execute = [&, m](const amp::enc_lanes::LaneSlot & slot, bool ran_alone, uint32_t attempt) -> amp::enc_lanes::LaneJobResult {
                amp::enc_lanes::LaneJobResult jr;
                if (commit_failed.load(std::memory_order_relaxed)) {
                    jr.status = amp::enc_lanes::LaneStatus::Failed;
                    jr.error_message = "aborted after prior commit error";
                    return jr;
                }
                auto * slot_st = static_cast<LaneCtxEntry *>(slot.user_ctx);
#ifdef GGML_USE_CUDA
                if (!cpu_only && ran_alone && attempt > 0) {
                    // On OOM retry-alone, S4 has drained all other lanes to 0 in flight.
                    // Exclusively trim every registered lane arena + encoder plan cache before retrying.
                    std::unique_lock<std::shared_mutex> trim_lk(encode_rw_mu);
                    trim_all_lane_arenas_exclusive(0, /*force_trim=*/true);
                }
#else
                (void) slot_st;
                (void) attempt;
#endif
                auto payload = std::make_shared<DenseJobPayload>();
                if (m.kind == DenseKind::Verbatim) {
                    payload->rkind = DenseResultKind::Verbatim;
                    jr.payload = std::move(payload);
                    return jr;
                }
                if (m.kind == DenseKind::NormOv) {
                    payload->rkind = DenseResultKind::NormOv;
                    jr.payload = std::move(payload);
                    return jr;
                }

                const auto & sinfo = alloc_inputs[(size_t) m.tid];
                const ggml_tensor * t = ggml_get_tensor(ggml_in, sinfo.name.c_str());
                const size_t expected_out_bytes = amp::amp_exact_tensor_nbytes(m.dst_type, m.K, m.M, m.E);
                const fs::path shard_p = shard_dir / (amp::sanitize_tensor_filename(sinfo.name) + ".shard");
                const std::vector<float> * col_div_ptr = m.has_col_div ? &fold_plan.col_div_by_tensor.at(sinfo.name) : nullptr;
                const std::vector<float> * row_mul_ptr = m.has_row_mul ? &fold_plan.row_mul_by_tensor.at(sinfo.name) : nullptr;
                const std::array<uint8_t, 32> zero_sha{};

                std::shared_ptr<const CachedCalGroup> grp;
                const std::vector<int64_t> * local_expert_map = nullptr;
                bool has_group_h = false;
                std::string g_err;
                if (!load_group_hess_for_lane(sinfo.name, m.K, m.E, m.is_v3,
                                              sinfo.observed || weighted_required_names.count(sinfo.name) != 0,
                                              grp, local_expert_map, has_group_h, g_err)) {
                    jr.status = amp::enc_lanes::LaneStatus::Failed;
                    jr.error_message = g_err;
                    return jr;
                }
                payload->has_group_h = has_group_h;

                const bool moe_rare_damp_active = (amp::amp_moe_damp_applies(m.E, local_expert_map != nullptr) && m.is_v3 && moe_rare_damp);
                payload->moe_rare_damp_active = moe_rare_damp_active;
                const int32_t std_eff_row_blk = amp_effective_yaqa_row_blk(m.dst_type, m.M, yaqa_row_blk, yaqa_row_blk_set);
                const std::array<uint8_t, 32> shard_cfg_sha = compute_shard_config_sha256(
                    model_sha, have_cal, have_cal ? cal_reader.meta_toc_sha256() : zero_sha,
                    m.use_yaqa_tensor, m.use_yaqa_tensor ? yaqa_reader.toc_sha256() : zero_sha,
                    yaqa_damp_out, std_eff_row_blk, yaqa_keep_cal_b, moe_rare_damp_active,
                    enable_fold, col_div_ptr, row_mul_ptr,
                    quality_str + hd_tag_for(sinfo.name) + damp_floor_shard_tag + ((m.use_yaqa_tensor || diag_h_only) ? rw_pr_shard_tag : std::string()),
                    enc_opts, allow_unwt, m.dst_type);

                std::vector<uint8_t> raw_in_local;
                {
                    const auto loc_it = shard_map.tensor_loc.find(sinfo.name);
                    if (loc_it == shard_map.tensor_loc.end()) {
                        jr.status = amp::enc_lanes::LaneStatus::Failed;
                        jr.error_message = "cannot digest source tensor " + sinfo.name;
                        return jr;
                    }
                    if (!read_in_tensor_bytes(sinfo.name, raw_in_local, m.raw_bytes)) {
                        jr.status = amp::enc_lanes::LaneStatus::Failed;
                        jr.error_message = "short read on " + sinfo.name;
                        return jr;
                    }
                }
                amp::Sha256 sha_in;
                sha_in.update(raw_in_local.data(), m.raw_bytes);
                payload->src_t_sha = sha_in.finish();
                const std::array<uint8_t, 32> shard_cfg_bound = amp::amp_bind_shard_identity(shard_cfg_sha, sinfo.name, payload->src_t_sha);

                if (eff_do_resume && try_load_shard(shard_p, m.dst_type, m.K, m.M, m.E, expected_out_bytes, shard_cfg_bound, payload->encoded_all)) {
                    std::set<std::pair<std::string, int32_t>> std_resumed_hd;
                    const bool std_resume_hd_ok = !m.std_need_hd || hd_applied_read(shard_p, sinfo.name, std_resumed_hd);
                    if (std_resume_hd_ok) {
                        payload->rkind = DenseResultKind::Resumed;
                        payload->resumed_hd = std::move(std_resumed_hd);
                        payload->yaqa_marker = m.use_yaqa_tensor && yaqa_marker_has(shard_p);
                        payload->yadrop_marker = m.use_yaqa_tensor && yadrop_marker_has(shard_p);
                        jr.payload = std::move(payload);
                        return jr;
                    }
                }

                if (!reuse_set.empty()) {
                    size_t donor_idx = 0;
                    const amp::AmpDonorTensor * donor_t = nullptr;
                    std::string rerr;
                    amp::AmpReuseLookupResult rl = amp::AMP_REUSE_NOT_FOUND;
                    {
                        std::lock_guard<std::mutex> lk(io_mu);
                        rl = reuse_set.lookup_and_check(sinfo.name, t->ne, ggml_n_dims(t), m.dst_type, &donor_idx, &donor_t, &rerr);
                    }
                    if (rl == amp::AMP_REUSE_SHAPE_MISMATCH) {
                        jr.status = amp::enc_lanes::LaneStatus::Failed;
                        jr.error_message = rerr;
                        return jr;
                    }
                    if (rl == amp::AMP_REUSE_TYPE_MISMATCH) {
                        if (splice_only) {
                            jr.status = amp::enc_lanes::LaneStatus::Failed;
                            jr.error_message = "--splice-only: missing matching tensor '" + sinfo.name + "' (" + rerr + ")";
                            return jr;
                        }
                        payload->reuse_skip_type_mismatch = true;
                        payload->reuse_skip_reason = rerr;
                    } else if (rl == amp::AMP_REUSE_NOT_FOUND && splice_only) {
                        jr.status = amp::enc_lanes::LaneStatus::Failed;
                        jr.error_message = "--splice-only: tensor '" + sinfo.name + "' not found in any donor GGUF";
                        return jr;
                    } else if (rl == amp::AMP_REUSE_MATCH && donor_t) {
                        const bool target_has_fold = (m.has_col_div || m.has_row_mul || !fold_plan.norm_overrides_f32.empty());
                        if (donor_any_source_unverified && target_has_fold) {
                            if (splice_only) {
                                jr.status = amp::enc_lanes::LaneStatus::Failed;
                                jr.error_message = "--splice-only: refusing unverified donor on folded tensor '" + sinfo.name +
                                                   "'; re-encode donor and target cleanly";
                                return jr;
                            }
                            payload->reuse_skip_unverified_fold = true;
                        } else {
                            bool rok = false;
                            {
                                std::lock_guard<std::mutex> lk(io_mu);
                                rok = reuse_set.read_tensor_bytes(donor_idx, *donor_t, payload->encoded_all, (uint64_t) expected_out_bytes, &rerr);
                            }
                            if (!rok) {
                                jr.status = amp::enc_lanes::LaneStatus::Failed;
                                jr.error_message = rerr;
                                return jr;
                            }
                            payload->rkind = DenseResultKind::Reused;
                            payload->reuse_donor_idx = donor_idx;
                            jr.payload = std::move(payload);
                            return jr;
                        }
                    }
                }

                // Fresh dense aitvl encode (all damping rung retries happen strictly inside this lane).
                DenseLaneCtx lctx;
                lctx.cal_group = grp;
                lctx.cur_expert_map = local_expert_map;
#ifdef GGML_USE_CUDA
                lctx.enc_ctx = slot_st ? slot_st->ctx : nullptr;
#endif
                amp::AmpYaqaFactor yf;
                YaqaOutputPlan yop;
                if (m.use_yaqa_tensor) {
                    std::string yerr;
                    if (!load_yaqa_factor(sinfo.name, m.K, m.M, m.E, yf, yerr, local_expert_map, true)) {
                        jr.status = amp::enc_lanes::LaneStatus::Failed;
                        jr.error_message = yerr;
                        return jr;
                    }
                    if (yaqa_factor_has_full_a(yf)) {
                        if (!amp::AmpCalReader::unpack_triu_to_f64(yf.A_triu_f32.data(), m.M, yop.A_full)) yop.A_full.clear();
                        if (!build_yaqa_output_plan(sinfo.name, m.M, m.dst_type, row_mul_ptr, yop,
                                                    payload->tensor_yaqa_a_dropped, yerr,
                                                    &lctx.stats.yaqa_row_plan_drops)) {
                            jr.status = amp::enc_lanes::LaneStatus::Failed;
                            jr.error_message = yerr;
                            return jr;
                        }
                    }
                }

                payload->encoded_all.resize(expected_out_bytes);
                payload->eff_cfg_bound = shard_cfg_bound;
                const uint64_t y0_std = lctx.stats.yaqa_slices_applied;
                const auto t_std_0 = std::chrono::steady_clock::now();
                std::string serr;
                const bool ok = prepare_and_encode_slice(
                    sinfo, t, raw_in_local.data(), 0, m.E, m.M, m.K, m.dst_type,
                    payload->encoded_all.data(), expected_out_bytes,
                    has_group_h, true, m.has_col_div, m.has_row_mul, row_mul_ptr,
                    m.use_yaqa_tensor, yf, yop.A_full, yop.A_raw_norm, yop.rho,
                    yop.row_plan, yop.row_ptr, yop.built_row_damp, yop.built_row_rho,
                    payload->sum_sqnr, payload->min_cos, payload->tensor_esc, payload->tensor_rare,
                    payload->tensor_max_rung, payload->tensor_yaqa_a_dropped,
                    m.std_need_hd ? &payload->hd_ids : nullptr, serr, yop.pr_damp, nullptr, &lctx,
                    &yop.row_plan_sp);
                lctx.stats.timers.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_std_0).count();
                payload->tensor_yaqa_used = (lctx.stats.yaqa_slices_applied > y0_std);
                payload->stats = lctx.stats;
#ifdef GGML_USE_CUDA
                {
                    std::shared_lock<std::shared_mutex> stat_lk(encode_rw_mu);
                    sync_lane_arena_bytes(slot_st);
                }
#endif

                if (!ok) {
                    if (lctx.oom_error) {
#ifdef GGML_USE_CUDA
                        if (slot_st && slot_st->ctx) {
                            std::shared_lock<std::shared_mutex> trim_lk(encode_rw_mu);
                            aitvl_enc_ctx_trim(slot_st->ctx);
                            sync_lane_arena_bytes(slot_st);
                        }
#endif
                        if (!cpu_only && !ran_alone) {
                            jr.status = amp::enc_lanes::LaneStatus::Oom;
                        } else {
                            jr.status = amp::enc_lanes::LaneStatus::Failed;
                        }
                        jr.error_message = serr;
                        return jr;
                    }
                    const bool zero_nans = lctx.verify_failed_zero_nans;
                    const ggml_type promo_type = (auto_promote_outliers && zero_nans && is_lt4_promotable_type(m.dst_type))
                                                 ? auto_promote_target_type(m.dst_type, m.K, m.M, m.E)
                                                 : m.dst_type;
                    if (promo_type != m.dst_type) {
                        // Defer the global-budget auto-promote check & re-encode strictly to serial commit order.
                        payload->rkind = DenseResultKind::NeedAutoPromote;
                        payload->orig_serr = std::move(serr);
                        payload->verify_failed_zero_nans = zero_nans;
                        payload->raw_in_for_promo = std::move(raw_in_local);
                        if (m.use_yaqa_tensor) payload->yf_for_promo = std::move(yf);
                        jr.payload = std::move(payload);
                        return jr;
                    }
                    jr.status = amp::enc_lanes::LaneStatus::Failed;
                    jr.error_message = serr;
                    return jr;
                }
                payload->rkind = DenseResultKind::Encoded;
                jr.payload = std::move(payload);
                return jr;
            };
            ljobs.push_back(std::move(job));
        }

        amp::enc_lanes::LaneCallbacks lcb;
#ifdef GGML_USE_CUDA
        if (!cpu_only && n_dense_aitvl > 0) {
            lcb.create_slot = [&lane_ctx_reg](size_t /*lane_id*/, void ** out_ctx, std::string * out_err) -> bool {
                AitvlEncCtx * ctx = aitvl_enc_ctx_create();
                if (!ctx) {
                    if (out_err) *out_err = "aitvl_enc_ctx_create() failed";
                    return false;
                }
                auto * st = new LaneCtxEntry();
                st->ctx = ctx;
                {
                    std::lock_guard<std::mutex> lk(lane_ctx_reg.mu);
                    lane_ctx_reg.entries.push_back(st);
                }
                *out_ctx = st;
                return true;
            };
            lcb.destroy_slot = [&encode_rw_mu, &lane_ctx_reg, &update_lane_arena_bytes_locked](size_t /*lane_id*/, void * user_ctx) {
                auto * st = static_cast<LaneCtxEntry *>(user_ctx);
                if (st) {
                    std::unique_lock<std::shared_mutex> excl_lk(encode_rw_mu);
                    {
                        std::lock_guard<std::mutex> lk(lane_ctx_reg.mu);
                        auto & v = lane_ctx_reg.entries;
                        v.erase(std::remove(v.begin(), v.end(), st), v.end());
                        update_lane_arena_bytes_locked(st, 0);
                    }
                    if (st->ctx) aitvl_enc_ctx_destroy(st->ctx);
                    delete st;
                }
                ai4_v3_cuda_release_thread_cache();
            };
        }
#endif
        auto commit_body = [&](const amp::enc_lanes::LaneCommit & c) {
            if (!fail_msg_out.empty()) return;
            const DenseItemMeta & m = metas[c.index];
            const auto & info = alloc_inputs[(size_t) m.tid];
            const ggml_tensor * t = ggml_get_tensor(ggml_in, info.name.c_str());

            if (c.status != amp::enc_lanes::LaneStatus::Ok || !c.payload) {
                fail_msg_out = c.error_message.empty()
                    ? ("dense lane failed on '" + info.name + "'")
                    : c.error_message;
                commit_failed.store(true, std::memory_order_release);
                return;
            }
            auto & p = *static_cast<DenseJobPayload *>(c.payload.get());
            if (m.kind == DenseKind::Verbatim) {
                std::string pol_err;
                if (!amp::amp_fmt_is_allowed(m.dst_type, arch, info.ne[0], allow_exp_formats, &pol_err)) {
                    fail_msg_out = "refused verbatim emission on " + info.name + ": " + pol_err;
                    return;
                }
                if (shard_worker_m > 0 || new_promotions_this_pass) return;
                if (!read_in_tensor_bytes(info.name, raw_in, m.raw_bytes)) {
                    fail_msg_out = "short read on " + info.name;
                    return;
                }
                const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
                if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                    fail_msg_out = "offset mismatch on verbatim tensor " + info.name;
                    return;
                }
                const size_t pad = GGML_PAD(m.raw_bytes, align_out) - m.raw_bytes;
                fout.write(reinterpret_cast<const char *>(raw_in.data()), (std::streamsize) m.raw_bytes);
                if (!fout || !write_padding_zeros(fout, pad)) {
                    fail_msg_out = "write failed on " + info.name;
                    return;
                }
                out_cursor += m.raw_bytes + pad;
                ++n_copied;
                return;
            }
            if (m.kind == DenseKind::NormOv) {
                if (shard_worker_m > 0 || new_promotions_this_pass) return;
                const auto & nf = fold_plan.norm_overrides_f32.at(info.name);
                std::vector<uint8_t> norm_bytes;
                if (!encode_f32_to_raw_type(nf.data(), 1, m.K, m.dst_type, nullptr, norm_bytes)) {
                    fail_msg_out = "failed encoding folded norm " + info.name;
                    return;
                }
                const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
                if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                    fail_msg_out = "offset mismatch on folded norm " + info.name;
                    return;
                }
                const size_t pad = GGML_PAD(norm_bytes.size(), align_out) - norm_bytes.size();
                fout.write(reinterpret_cast<const char *>(norm_bytes.data()), (std::streamsize) norm_bytes.size());
                if (!fout || !write_padding_zeros(fout, pad)) {
                    fail_msg_out = "write failed on norm " + info.name;
                    return;
                }
                out_cursor += norm_bytes.size() + pad;
                ++n_encoded;
                return;
            }

            // Dense aitvl commit (strictly serialized in original tid order).
            if (m.use_yaqa_tensor) ++yaqa_tensors_eligible;
            const fs::path shard_p = shard_dir / (amp::sanitize_tensor_filename(info.name) + ".shard");

            if (p.rkind == DenseResultKind::Resumed) {
                hd_applied.insert(p.resumed_hd.begin(), p.resumed_hd.end());
                if (shard_worker_m == 0 && !new_promotions_this_pass) {
                    const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
                    if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                        fail_msg_out = "offset mismatch on resumed tensor " + info.name;
                        return;
                    }
                    const size_t pad = GGML_PAD(p.encoded_all.size(), align_out) - p.encoded_all.size();
                    fout.write(reinterpret_cast<const char *>(p.encoded_all.data()), (std::streamsize) p.encoded_all.size());
                    if (!fout || !write_padding_zeros(fout, pad)) {
                        fail_msg_out = "write failed on resumed " + info.name;
                        return;
                    }
                    out_cursor += p.encoded_all.size() + pad;
                }
                ++n_resumed;
                if (p.yaqa_marker) { ++yaqa_tensors_used; ++yaqa_tensors_resumed_used; }
                if (p.yadrop_marker) ++fb_cnt.yaqa_row_plan_drops;
                if (verbose) {
                    printf("  [RESUME] %-42s [%5lld x %5lld x %3lld] -> %s\n",
                           info.name.c_str(), (long long) m.K, (long long) m.M, (long long) m.E, ggml_type_name(m.dst_type));
                }
                return;
            }
            if (p.rkind == DenseResultKind::Reused) {
                if (shard_worker_m == 0 && !new_promotions_this_pass) {
                    const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
                    if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                        fail_msg_out = "offset mismatch on reused tensor " + info.name;
                        return;
                    }
                    const size_t pad = GGML_PAD(p.encoded_all.size(), align_out) - p.encoded_all.size();
                    fout.write(reinterpret_cast<const char *>(p.encoded_all.data()), (std::streamsize) p.encoded_all.size());
                    if (!fout || !write_padding_zeros(fout, pad)) {
                        fail_msg_out = "write failed on reused " + info.name;
                        return;
                    }
                    out_cursor += p.encoded_all.size() + pad;
                }
                ++n_reused_gguf;
                if (verbose) {
                    printf("  [SPLICE#%zu] %-40s [%5lld x %5lld x %3lld] -> %s (%.2f MiB)\n",
                           p.reuse_donor_idx, info.name.c_str(), (long long) m.K, (long long) m.M, (long long) m.E,
                           ggml_type_name(m.dst_type), (double) p.encoded_all.size() / (1024.0 * 1024.0));
                }
                return;
            }

            if (p.reuse_skip_type_mismatch && verbose) {
                printf("  [REUSE-SKIP] %-38s (%s) -> encoding fresh\n", info.name.c_str(), p.reuse_skip_reason.c_str());
            }
            if (p.reuse_skip_unverified_fold) {
                fprintf(stderr, "[llama-amp-quantize] WARNING: skipping unverified donor reuse on folded tensor '%s'; encoding fresh\n",
                        info.name.c_str());
            }

            merge_dense_lane_stats(p.stats);
            timer_totals.wall_sec += p.stats.timers.wall_sec;
            yaqa_marker_clear(shard_p);
            yadrop_marker_clear(shard_p);
            hd_applied_clear(shard_p);

            ggml_type eff_dst_type = m.dst_type;
            std::array<uint8_t, 32> eff_cfg_bound = p.eff_cfg_bound;
            std::vector<uint8_t> encoded_out = std::move(p.encoded_all);
            double sum_sqnr = p.sum_sqnr;
            double min_cos_all = p.min_cos;
            uint64_t tensor_escalated = p.tensor_esc;
            uint64_t tensor_rare_adapted = p.tensor_rare;
            size_t tensor_max_rung = p.tensor_max_rung;
            bool tensor_yaqa_a_dropped = p.tensor_yaqa_a_dropped;
            bool tensor_yaqa_used = p.tensor_yaqa_used;
            std::vector<int32_t> std_hd_applied_ids = std::move(p.hd_ids);
            TensorTimerTotals std_timers = p.stats.timers;

            if (p.rkind == DenseResultKind::NeedAutoPromote) {
                // Global byte-budget decision executed strictly serially in original tensor order.
                const bool zero_nans = p.verify_failed_zero_nans;
                const ggml_type promo_type = (auto_promote_outliers && zero_nans &&
                                              auto_promoted_types.count(info.name) == 0 &&
                                              auto_promoted_types.size() < auto_promote_limit)
                                             ? auto_promote_target_type(m.dst_type, m.K, m.M, m.E)
                                             : m.dst_type;
                if (promo_type == m.dst_type) {
                    std::string serr = p.orig_serr;
                    if (auto_promote_outliers && zero_nans && is_lt4_promotable_type(m.dst_type) &&
                        auto_promoted_types.size() >= auto_promote_limit) {
                        serr += " [auto-promote limit reached: " + std::to_string(auto_promoted_types.size()) + "/" + std::to_string(auto_promote_limit) + "]";
                    }
                    fail_msg_out = serr;
                    return;
                }
                std::string g_err;
                bool g_ok = false;
                if (!load_group_hess(info.name, m.K, m.E, m.is_v3,
                                     info.observed || weighted_required_names.count(info.name) != 0, g_ok, g_err)) {
                    fail_msg_out = g_err;
                    return;
                }
                const size_t expected_out_bytes = amp::amp_exact_tensor_nbytes(m.dst_type, m.K, m.M, m.E);
                const size_t promo_total_bytes = amp::amp_exact_tensor_nbytes(promo_type, m.K, m.M, m.E);
                const std::vector<float> * col_div_ptr = m.has_col_div ? &fold_plan.col_div_by_tensor.at(info.name) : nullptr;
                const std::vector<float> * row_mul_ptr = m.has_row_mul ? &fold_plan.row_mul_by_tensor.at(info.name) : nullptr;
                std::vector<uint8_t> promo_all(promo_total_bytes);
                YaqaOutputPlan promo_yop;
                bool promo_yaqa_dropped = false;
                if (m.use_yaqa_tensor && yaqa_factor_has_full_a(p.yf_for_promo)) {
                    std::string pyerr;
                    if (!amp::AmpCalReader::unpack_triu_to_f64(p.yf_for_promo.A_triu_f32.data(), m.M, promo_yop.A_full)) promo_yop.A_full.clear();
                    if (!build_yaqa_output_plan(info.name, m.M, promo_type, row_mul_ptr, promo_yop, promo_yaqa_dropped, pyerr)) {
                        fail_msg_out = pyerr;
                        return;
                    }
                }
                const uint64_t y0_promo = yaqa_slices_applied;
                double promo_sum_sqnr = 0.0, promo_min_cos = 1.0;
                uint64_t promo_esc = 0, promo_rare = 0;
                size_t promo_max_rung = 0;
                std::vector<int32_t> promo_hd_ids;
                std::string perr;
                // Do NOT hold encode_rw_mu here: prepare_and_encode_slice acquires unique_lock internally
                // around full-H GPU plan builds and the non-ctx GPU encode call (prevents double-lock).
                const bool promo_ok = prepare_and_encode_slice(
                    info, t, p.raw_in_for_promo.data(), 0, m.E, m.M, m.K,
                    promo_type, promo_all.data(), promo_total_bytes,
                    g_ok, true, m.has_col_div, m.has_row_mul, row_mul_ptr,
                    m.use_yaqa_tensor, p.yf_for_promo, promo_yop.A_full, promo_yop.A_raw_norm, promo_yop.rho,
                    promo_yop.row_plan, promo_yop.row_ptr, promo_yop.built_row_damp, promo_yop.built_row_rho,
                    promo_sum_sqnr, promo_min_cos, promo_esc, promo_rare, promo_max_rung, promo_yaqa_dropped,
                    m.std_need_hd ? &promo_hd_ids : nullptr, perr, promo_yop.pr_damp, &std_timers, nullptr, &promo_yop.row_plan_sp);
                if (!promo_ok) {
                    fail_msg_out = p.orig_serr + " | AUTO-PROMOTE to " + ggml_type_name(promo_type) + " also failed: " + perr;
                    return;
                }
                const std::array<uint8_t, 32> zero_sha{};
                const int32_t promo_eff_row_blk = amp_effective_yaqa_row_blk(promo_type, m.M, yaqa_row_blk, yaqa_row_blk_set);
                const std::array<uint8_t, 32> promo_cfg_sha = compute_shard_config_sha256(
                    model_sha, have_cal, have_cal ? cal_reader.meta_toc_sha256() : zero_sha,
                    m.use_yaqa_tensor, m.use_yaqa_tensor ? yaqa_reader.toc_sha256() : zero_sha,
                    yaqa_damp_out, promo_eff_row_blk, yaqa_keep_cal_b, p.moe_rare_damp_active,
                    enable_fold, col_div_ptr, row_mul_ptr,
                    quality_str + hd_tag_for(info.name) + damp_floor_shard_tag + ((m.use_yaqa_tensor || diag_h_only) ? rw_pr_shard_tag : std::string()),
                    enc_opts, allow_unwt, promo_type);
                eff_cfg_bound = amp::amp_bind_shard_identity(promo_cfg_sha, info.name, p.src_t_sha);
                const uint64_t delta_b = (promo_total_bytes > expected_out_bytes) ? (uint64_t) (promo_total_bytes - expected_out_bytes) : 0u;
                fprintf(stderr,
                        "[llama-amp-quantize] AUTO-PROMOTE: '%s' [%lld x %lld x %lld] %s -> %s (outlier failed cosine verification with NaNs=0; +%.2f MiB; promoted cos=%.4f; pass --no-auto-promote to disable)\n",
                        info.name.c_str(), (long long) m.K, (long long) m.M, (long long) m.E,
                        ggml_type_name(m.dst_type), ggml_type_name(promo_type),
                        (double) delta_b / (1024.0 * 1024.0), promo_min_cos);
                fflush(stderr);
                auto_promoted_types[info.name] = promo_type;
                auto_promote_extra_bytes += delta_b;
                new_promotions_this_pass = true;
                encoded_out = std::move(promo_all);
                eff_dst_type = promo_type;
                sum_sqnr = promo_sum_sqnr;
                min_cos_all = promo_min_cos;
                tensor_escalated = promo_esc;
                tensor_rare_adapted = promo_rare;
                tensor_max_rung = promo_max_rung;
                tensor_yaqa_a_dropped = promo_yaqa_dropped;
                tensor_yaqa_used = (yaqa_slices_applied > y0_promo);
                std_hd_applied_ids = std::move(promo_hd_ids);
            }
            (void) sum_sqnr;
            (void) tensor_rare_adapted;
            (void) tensor_max_rung;

            if (tensor_yaqa_used) ++yaqa_tensors_used;
            if (m.std_need_hd) {
                for (int32_t hid : std_hd_applied_ids) hd_applied.emplace(info.name, hid);
            }

            if (shard_worker_m == 0 && !new_promotions_this_pass) {
                const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
                if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                    fail_msg_out = "GGUF payload offset mismatch on " + info.name;
                    return;
                }
                const size_t pad = GGML_PAD(encoded_out.size(), align_out) - encoded_out.size();
                fout.write(reinterpret_cast<const char *>(encoded_out.data()), (std::streamsize) encoded_out.size());
                if (!fout || !write_padding_zeros(fout, pad)) {
                    fail_msg_out = "write failed on " + info.name;
                    return;
                }
                out_cursor += encoded_out.size() + pad;
            }
            const size_t encoded_out_bytes = encoded_out.size();

            {
                AsyncShardWriter::Task stask;
                stask.shard_p      = shard_p;
                stask.dst_type     = eff_dst_type;
                stask.K            = m.K;
                stask.M            = m.M;
                stask.E            = m.E;
                stask.cfg_bound    = eff_cfg_bound;
                stask.write_yadrop = tensor_yaqa_a_dropped;
                stask.write_hd     = m.std_need_hd;
                if (m.std_need_hd) stask.hd_ids = std::move(std_hd_applied_ids);
                stask.touch_yaqa   = tensor_yaqa_used;
                stask.require_save = (shard_worker_m > 0 || eff_do_resume);
                stask.tname        = info.name;
                std::string bg_err;
                if (!bg_shard_writer.submit(std::move(stask), encoded_out, fb_cnt.shard_save_failures, bg_err)) {
                    fail_msg_out = bg_err;
                    return;
                }
            }
            ++n_encoded;
            if (progress_cb) {
                progress_cb("encode", (double) (m.tid + 1) / (double) std::max<int64_t>(1, n_in), info.name);
            }
            if (verbose || m.is_v3) {
                printf("  [%3lld/%3lld] %-40s [%5lld x %5lld x %3lld] %-5s -> %-11s | cos=%.4f | %.2f -> %.2f MiB%s",
                       (long long) (m.tid + 1), (long long) n_in, info.name.c_str(),
                       (long long) m.K, (long long) m.M, (long long) m.E,
                       ggml_type_name(t->type), ggml_type_name(eff_dst_type),
                       verify ? min_cos_all : 0.0,
                       (double) m.raw_bytes / (1024.0 * 1024.0),
                       (double) encoded_out_bytes / (1024.0 * 1024.0),
                       (tensor_escalated > 0 ? " [damp_esc]" : ""));
                if (log_tensor_timers) {
                    printf(" | t=%.3fs (plan=%.3fs enc=%.3fs ver=%.3fs)",
                           std_timers.wall_sec, std_timers.plan_sec, std_timers.encode_sec, std_timers.verify_sec);
                }
                printf("\n");
                fflush(stdout);
            }
        };
        lcb.commit = [&](const amp::enc_lanes::LaneCommit & c) {
            commit_body(c);
            if (!fail_msg_out.empty()) {
                commit_failed.store(true, std::memory_order_release);
            }
        };

        amp::enc_lanes::LaneScheduler sched;
        amp::enc_lanes::RunSummary rsum;
        try {
            rsum = sched.run(std::move(ljobs), lcfg, lcb);
        } catch (const std::exception & e) {
            fail_msg_out = std::string("dense lane scheduler threw: ") + e.what();
            batch_tids.clear();
            return false;
        } catch (...) {
            fail_msg_out = "dense lane scheduler threw unknown exception";
            batch_tids.clear();
            return false;
        }
        if (!rsum.warning.empty()) {
            fprintf(stderr, "[llama-amp-quantize] NOTE: dense lanes: %s\n", rsum.warning.c_str());
        }
        if (n_dense_aitvl > 0) {
            ++dense_lane_agg.runs;
            dense_lane_agg.total_jobs         += rsum.total_jobs;
            dense_lane_agg.dense_jobs         += n_dense_aitvl;
            dense_lane_agg.max_eff_lanes       = std::max(dense_lane_agg.max_eff_lanes, rsum.effective_lanes);
            dense_lane_agg.max_in_flight       = std::max(dense_lane_agg.max_in_flight, rsum.max_in_flight_observed);
            dense_lane_agg.peak_vram_reserved  = std::max(dense_lane_agg.peak_vram_reserved, rsum.peak_vram_reserved_bytes);
            dense_lane_agg.oom_requeues       += rsum.oom_requeues;
            dense_lane_agg.oversized          += rsum.oversized_dispatches;
        }
        batch_tids.clear();
        if (!fail_msg_out.empty()) return false;
        if (rsum.aborted) {
            fail_msg_out = rsum.has_first_error ? rsum.first_error_message : "dense lane scheduler aborted";
            return false;
        }
        return true;
    };

    std::vector<int64_t> pending_dense_tids;

    for (int64_t tid = 0; tid < n_in; ++tid) {
        cur_expert_map = nullptr; // never leak the previous tensor's expert-id map across iterations (e.g. m5_src_only)
        const auto & info = alloc_inputs[(size_t) tid];
        const ggml_tensor * t = ggml_get_tensor(ggml_in, info.name.c_str());
        const ggml_type dst_type = alloc.target_types.at(info.name);
        const int64_t K = t->ne[0];
        const int64_t M = std::max<int64_t>(1, t->ne[1]);
        const int64_t E = std::max<int64_t>(1, t->ne[2]);
        const size_t raw_bytes = ggml_nbytes(t);

        const bool has_norm_ov = (fold_plan.norm_overrides_f32.count(info.name) > 0);
        const bool has_col_div = (fold_plan.col_div_by_tensor.count(info.name) > 0);
        const bool has_row_mul = (fold_plan.row_mul_by_tensor.count(info.name) > 0);
        const bool is_v3       = ai4_v3_is_v3_type(dst_type);

        // --shard-worker: workers only encode their LPT-assigned tensors into .shard files (assembly keeps tid order)
        if (shard_worker_m > 0 && lpt_worker_of_tid[(size_t) tid] != shard_worker_r) {
            continue;
        }

        // Batch contiguous runs of verbatim copies, 1D norm overrides, and dense (E == 1) Vernier (aitvl) tensors
        // through S4 LaneScheduler so concurrent GPU lanes stay saturated without breaking GGUF order.
        if (is_dense_lane_verbatim(info, t, dst_type, has_norm_ov, has_col_div, has_row_mul) ||
            is_dense_lane_norm_ov(info, has_norm_ov) ||
            is_dense_lane_aitvl(info, t, dst_type, has_norm_ov, has_col_div, has_row_mul)) {
            pending_dense_tids.push_back(tid);
            continue;
        }

        if (!pending_dense_tids.empty()) {
            std::string lerr;
            if (!run_dense_lane_batch(pending_dense_tids, lerr)) {
                return fail_write(lerr);
            }
        }

        if (const auto hp_it = hilo_plans.find(info.name); hp_it != hilo_plans.end()) {
            const HiloPlan & hp = hp_it->second;
            const int64_t m_packed = amp::amp_hilo_packed_rows(M);
            const int64_t m_lo     = m_packed - hp.m_hi;
            const size_t hi_bytes = amp::amp_exact_tensor_nbytes(hp.type_hi, K, hp.m_hi, E);
            const size_t lo_bytes = amp::amp_exact_tensor_nbytes(hp.type_lo, K, m_lo, E);
            if (m_lo <= 0 || hi_bytes == 0 || lo_bytes == 0 || hi_bytes % (size_t) E || lo_bytes % (size_t) E) {
                return fail_write("HiLo tier sizes are invalid on '" + info.name + "'");
            }
            const bool hilo_v3 = ai4_v3_is_v3_type(hp.type_hi) || ai4_v3_is_v3_type(hp.type_lo);
            bool has_group_h = false;
            {
                std::string herr;
                if (!load_group_hess(info.name, K, E, hilo_v3, info.observed || weighted_required_names.count(info.name) != 0, has_group_h, herr)) return fail_write(herr);
            }
            const bool use_yaqa_tensor = have_yaqa && hilo_v3 && yaqa_reader.has_tensor(info.name);
            if (use_yaqa_tensor) ++yaqa_tensors_eligible;
            const bool hilo_moe_rare = (amp::amp_moe_damp_applies(E, cur_expert_map != nullptr) && hilo_v3 && moe_rare_damp);
            const auto rs_it = row_sens_by_tensor.find(info.name);
            const std::vector<double> * rs = rs_it != row_sens_by_tensor.end() ? &rs_it->second : nullptr;
            if (rs && rs->size() != (size_t) M && rs->size() != (size_t) (E * M)) {
                return fail_write("--row-sens-file: '" + info.name + "' has " + std::to_string(rs->size()) + " rows, expected " +
                                  std::to_string((long long) M) + " or " + std::to_string((long long) (E * M)));
            }
            const std::vector<float> * col_div_hl = has_col_div ? &fold_plan.col_div_by_tensor.at(info.name) : nullptr;
            const std::vector<float> * row_mul_hl = has_row_mul ? &fold_plan.row_mul_by_tensor.at(info.name) : nullptr;
            const std::array<uint8_t, 32> zero_sha_hl{};
            const fs::path hilo_shard_p = shard_dir / (amp::sanitize_tensor_filename(info.name) + ".hshard");
            const int32_t hilo_eff_row_blk = std::max(
                amp_effective_yaqa_row_blk(hp.type_hi, hp.m_hi, yaqa_row_blk, yaqa_row_blk_set),
                amp_effective_yaqa_row_blk(hp.type_lo, m_lo, yaqa_row_blk, yaqa_row_blk_set));
            const std::array<uint8_t, 32> hilo_cfg_sha = compute_hilo_shard_config_sha256(
                model_sha, have_cal, have_cal ? cal_reader.meta_toc_sha256() : zero_sha_hl,
                use_yaqa_tensor, use_yaqa_tensor ? yaqa_reader.toc_sha256() : zero_sha_hl,
                yaqa_damp_out, hilo_eff_row_blk, yaqa_row_blk_set, yaqa_keep_cal_b, hilo_moe_rare,
                enable_fold, col_div_hl, row_mul_hl, rs,
                quality_str + damp_floor_shard_tag + ((use_yaqa_tensor || diag_h_only) ? rw_pr_shard_tag : std::string()),
                enc_opts, allow_unwt,
                hp.type_hi, hp.type_lo, hp.m_hi, m_lo, m_packed, hp.per_expert);
            std::array<uint8_t, 32> hilo_src_sha{};
            {
                const auto loc_it = shard_map.tensor_loc.find(info.name);
                if (loc_it == shard_map.tensor_loc.end() ||
                    !amp::amp_source_tensor_sha256(fs::path(shard_map.shard_paths[(size_t) loc_it->second.shard_idx]),
                                                   loc_it->second.file_off, (uint64_t) raw_bytes, hilo_src_sha)) {
                    return fail_write("cannot digest source tensor " + info.name);
                }
            }
            const std::array<uint8_t, 32> hilo_cfg_bound = amp::amp_bind_shard_identity(hilo_cfg_sha, info.name, hilo_src_sha);

            auto write_hilo_blob = [&](const char * part_name, const void * ptr, size_t nbytes) -> bool {
                const std::string nm = llama_hilo_name(info.name, part_name);
                const int64_t out_tid = gguf_find_tensor(gf_out, nm.c_str());
                if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor || gguf_get_tensor_size(gf_out, out_tid) != nbytes) return false;
                const size_t pad = GGML_PAD(nbytes, align_out) - nbytes;
                fout.write(reinterpret_cast<const char *>(ptr), (std::streamsize) nbytes);
                if (!fout || !write_padding_zeros(fout, pad)) return false;
                out_cursor += nbytes + pad;
                return true;
            };

            if (eff_do_resume) {
                HiloShardMeta hmeta{};
                std::vector<int32_t> resumed_perm;
                std::vector<uint8_t> resumed_hi, resumed_lo;
                if (try_load_hilo_shard(hilo_shard_p, hp.type_hi, hp.type_lo, K, M, E, hp.m_hi, m_packed, hp.per_expert,
                                        hi_bytes, lo_bytes, hilo_cfg_bound, hmeta, resumed_perm, resumed_hi, resumed_lo)) {
                    if (shard_worker_m == 0 && !new_promotions_this_pass) {
                        if (!write_hilo_blob("hi", resumed_hi.data(), resumed_hi.size()) ||
                            !write_hilo_blob("lo", resumed_lo.data(), resumed_lo.size()) ||
                            !write_hilo_blob("row_perm", resumed_perm.data(), resumed_perm.size() * sizeof(int32_t))) {
                            return fail_write("HiLo resumed GGUF write/offset mismatch on " + info.name);
                        }
                    }
                    ++n_resumed;
                    if (use_yaqa_tensor && hmeta.yaqa_used) { ++yaqa_tensors_used; ++yaqa_tensors_resumed_used; }
                    if (use_yaqa_tensor && hmeta.yaqa_dropped) ++fb_cnt.yaqa_row_plan_drops;
                    if (progress_cb) {
                        progress_cb("encode", (double) (tid + 1) / (double) std::max<int64_t>(1, n_in), info.name);
                    }
                    printf("  [%3lld/%3lld] %-40s [%5lld x %5lld x %3lld] %-5s -> hilo %s:%lld + %s:%lld (%s map, ranked by %s, hi share %.3f) | cos=%.4f | yaqa slices hi=%llu lo=%llu | %.2f -> %.2f MiB [RESUME-HILO]\n",
                           (long long) (tid + 1), (long long) n_in, info.name.c_str(), (long long) K, (long long) M, (long long) E,
                           ggml_type_name(t->type), ggml_type_name(hp.type_hi), (long long) hp.m_hi, ggml_type_name(hp.type_lo), (long long) m_lo,
                           hp.per_expert ? "per-expert" : "shared",
                           amp::amp_hilo_rank_source_name((amp::AmpHiloRankSource) hmeta.rank_source), hmeta.hi_share,
                           hmeta.verified ? hmeta.min_cos : 0.0,
                           (unsigned long long) hmeta.yaqa_hi, (unsigned long long) hmeta.yaqa_lo,
                           (double) raw_bytes / (1024.0 * 1024.0),
                           (double) (resumed_hi.size() + resumed_lo.size() + resumed_perm.size() * sizeof(int32_t)) / (1024.0 * 1024.0));
                    fflush(stdout);
                    continue;
                }
            }

            if (!read_in_tensor_bytes(info.name, raw_in, raw_bytes)) return fail_write("short read on " + info.name);
            amp::AmpYaqaFactor yf;
            if (use_yaqa_tensor) {
                std::string yerr;
                if (!load_yaqa_factor(info.name, K, M, E, yf, yerr)) return fail_write(yerr);
            }

            const size_t slice_in_bytes = (size_t) M * ggml_row_size(t->type, K);
            std::vector<float> W_src((size_t) E * (size_t) M * (size_t) K);
            {
                std::vector<float> tmp;
                for (int64_t e = 0; e < E; ++e) {
                    if (!convert_raw_slice_to_f32(t->type, raw_in.data() + (size_t) e * slice_in_bytes, M, K, tmp)) {
                        return fail_write("dequant to FP32 failed on " + info.name);
                    }
                    std::memcpy(W_src.data() + (size_t) e * (size_t) M * (size_t) K, tmp.data(), tmp.size() * sizeof(float));
                }
            }

            // rank on the unfolded weights: measured row sensitivity > w^T H w > row L2 norm
            std::vector<double> H_rank, hd_rank;
            if (!rs && has_group_h) {
                auto diag_of = [&](int64_t he, double * out) -> bool {
                    if (he < 0 || (size_t) (he + 1) * (size_t) K > cached_hess.diag_f64.size()) return false;
                    for (int64_t c = 0; c < K; ++c) {
                        const double v = cached_hess.diag_f64[(size_t) he * (size_t) K + (size_t) c];
                        if (!std::isfinite(v) || v < 0.0) return false;
                        out[c] = v;
                    }
                    return true;
                };
                if (E == 1) {
                    const int64_t he = cur_expert_map ? (*cur_expert_map)[0] : -1;
                    if (!amp::AmpCalReader::reconstruct_slice_hess(cached_hess, he, H_rank, hd_rank)) {
                        H_rank.clear();
                        hd_rank.assign((size_t) K, 0.0);
                        if (!diag_of(std::max<int64_t>(0, he), hd_rank.data())) hd_rank.clear();
                    }
                } else {
                    hd_rank.assign((size_t) E * (size_t) K, 0.0);
                    for (int64_t e = 0; e < E; ++e) {
                        if (!diag_of(cur_expert_map ? (*cur_expert_map)[(size_t) e] : e, hd_rank.data() + (size_t) e * (size_t) K)) {
                            hd_rank.clear();
                            break;
                        }
                    }
                }
            }
            amp::AmpHiloRankSource rsrc = amp::AMP_HILO_RANK_ROW_NORM;
            const std::vector<double> scores = E == 1
                ? amp::amp_hilo_rank_rows_2d(W_src.data(), K, M, rs ? rs->data() : nullptr, H_rank.empty() ? nullptr : H_rank.data(),
                                             hd_rank.empty() ? nullptr : hd_rank.data(), &rsrc, enc_opts.n_threads)
                : amp::amp_hilo_rank_rows_3d(W_src.data(), K, M, E, hp.per_expert, rs ? rs->data() : nullptr, rs ? rs->size() : 0u,
                                             nullptr, hd_rank.empty() ? nullptr : hd_rank.data(), true, &rsrc, enc_opts.n_threads);
            H_rank.clear();
            H_rank.shrink_to_fit();
            amp::AmpHiloPartition part;
            {
                std::string perr;
                if (!amp::amp_hilo_build_partition(scores, K, M, E, hp.per_expert, hp.m_hi, part, &perr)) {
                    return fail_write("HiLo partition failed on '" + info.name + "': " + perr);
                }
            }

            // row folds are applied to the logical rows before packing; column folds stay with the encoder so the Hessian follows them
            if (has_row_mul) {
                const auto & pv = fold_plan.row_mul_by_tensor.at(info.name);
                for (int64_t e = 0; e < E; ++e) {
                    const size_t off = (E > 1 && pv.size() >= (size_t) (e + 1) * (size_t) M) ? (size_t) e * (size_t) M : 0u;
                    if (off + (size_t) M > pv.size()) continue;
                    for (int64_t r = 0; r < M; ++r) {
                        float * wr = W_src.data() + ((size_t) e * (size_t) M + (size_t) r) * (size_t) K;
                        for (int64_t c = 0; c < K; ++c) wr[c] *= pv[off + (size_t) r];
                    }
                }
            }
            std::vector<float> row_mul_saved;
            if (has_row_mul) {
                row_mul_saved = std::move(fold_plan.row_mul_by_tensor.at(info.name));
                fold_plan.row_mul_by_tensor.erase(info.name);
            }

            if (part.m_hi != hp.m_hi || part.m_lo != m_lo) {
                return fail_write("HiLo partition size mismatch on '" + info.name + "'");
            }
            std::vector<uint8_t> enc_hi(hi_bytes), enc_lo(lo_bytes);
            std::vector<float> W_hi((size_t) part.m_hi * (size_t) K), W_lo((size_t) part.m_lo * (size_t) K);
            ggml_tensor st_f32 = *t;
            st_f32.type = GGML_TYPE_F32;
            double sum_sqnr = 0.0, min_cos_all = 1.0;
            uint64_t tensor_escalated = 0, tensor_rare_adapted = 0;
            size_t tensor_max_rung = 0;
            bool a_dropped = false;

            // Each tier is its own encode problem over the packed rows, so it gets the YAQA factor restricted to its rows. The rows
            // already carry the row fold p: the tier's factor is divided by p once and the fold plan entry stays erased.
            struct HiloTier {
                ggml_type           type    = GGML_TYPE_COUNT;
                int64_t             m       = 0;
                bool                have_yf = false;
                amp::AmpYaqaFactor  yf;
                YaqaOutputPlan      yop;
                std::vector<float>  row_mul;
                uint64_t            n_yaqa  = 0;
            } tiers[2];
            tiers[0].type = hp.type_hi;
            tiers[0].m    = part.m_hi;
            tiers[1].type = hp.type_lo;
            tiers[1].m    = part.m_lo;
            for (HiloTier & tr : tiers) tr.have_yf = use_yaqa_tensor && ai4_v3_is_v3_type(tr.type);
            auto pack_tier_row_mul = [&](int64_t e) {
                const size_t off = (E > 1 && row_mul_saved.size() >= (size_t) (e + 1) * (size_t) M) ? (size_t) e * (size_t) M : 0u;
                if (!use_yaqa_tensor || off + (size_t) M > row_mul_saved.size()) return;
                for (HiloTier & tr : tiers) tr.row_mul.resize((size_t) tr.m);
                amp::amp_hilo_pack_row_values(part, e, row_mul_saved.data() + off, 1.0f, tiers[0].row_mul.data(), tiers[1].row_mul.data());
            };
            if (use_yaqa_tensor) {
                const bool full_a = yaqa_factor_has_full_a(yf);
                bool sliced = false;
                if (full_a) {
                    std::vector<double> A;
                    sliced = amp::AmpCalReader::unpack_triu_to_f64(yf.A_triu_f32.data(), M, A) &&
                             amp::amp_hilo_slice_output_full(part, A, tiers[0].yop.A_full, tiers[1].yop.A_full);
                } else {
                    sliced = amp::amp_hilo_slice_output_diag(part, yf.A_triu_f32, yf.a_is_moe_diag ? E : 1, tiers[0].yf.A_triu_f32, tiers[1].yf.A_triu_f32);
                }
                if (!sliced) return fail_write("could not split the YAQA factor of '" + info.name + "' into HiLo tiers");
                pack_tier_row_mul(0);
                for (HiloTier & tr : tiers) {
                    if (!tr.have_yf) continue;
                    const std::string label = info.name + (&tr == &tiers[0] ? ".hi" : ".lo");
                    tr.yf.tensor_name   = label;
                    tr.yf.M             = tr.m;
                    tr.yf.K             = K;
                    tr.yf.E             = E;
                    tr.yf.a_is_diag     = yf.a_is_diag;
                    tr.yf.a_is_moe_diag = yf.a_is_moe_diag;
                    tr.yf.B_triu_f32    = yf.B_triu_f32;
                    if (!full_a) continue;
                    double trace = 0.0;
                    for (int64_t r = 0; r < tr.m; ++r) trace += tr.yop.A_full[(size_t) r * (size_t) (tr.m + 1)];
                    if (trace == 0.0) {
                        // no output sensitivity was measured on any row of this tier: there is no row metric to use
                        fprintf(stderr, "WARNING: the YAQA factor of '%s' is zero; encoding this tier with the input Hessian only\n", label.c_str());
                        tr.yop.A_full.clear();
                        continue;
                    }
                    // Cross-block feedback formats (AITk, AIT4V, AIT5V) see A only through feedback between row blocks,
                    // and a tier fitting one default 512-row block has none: use four blocks there.
                    const bool cross_blk = ai4_v3_is_aitk_type(tr.type) ||
                                           tr.type == GGML_TYPE_AIT5V_U2_512 ||
                                           tr.type == GGML_TYPE_AIT4V_U2_512;
                    if (cross_blk && !yaqa_row_blk_set && tr.m <= std::max<int64_t>(yaqa_row_blk, 512)) {
                        tr.yop.row_blk = std::max<int64_t>(16, (tr.m / 64) * 16);
                    }
                    std::string yerr;
                    if (!build_yaqa_output_plan(label, tr.m, tr.type, tr.row_mul.empty() ? nullptr : &tr.row_mul, tr.yop, a_dropped, yerr)) return fail_write(yerr);
                }
            }
            const uint64_t y0_hilo = yaqa_slices_applied;
            TensorTimerTotals hl_timers;
            const auto t_hl_0 = std::chrono::steady_clock::now();
            expert_progress progress{info.name, E, E};
            for (int64_t e = 0; e < E; ++e) {
                amp::amp_hilo_pack_slice(part, e, W_src.data() + (size_t) e * (size_t) M * (size_t) K, W_hi.data(), W_lo.data());
                if (e > 0) pack_tier_row_mul(e);
                for (int tier = 0; tier < 2; ++tier) {
                    HiloTier & tr = tiers[tier];
                    const bool tier_fold = tr.have_yf && !tr.row_mul.empty();
                    const uint64_t y0_tier = yaqa_slices_applied;
                    const bool is_hi = tier == 0;
                    const size_t sl_bytes = (is_hi ? hi_bytes : lo_bytes) / (size_t) E;
                    std::string serr;
                    if (!prepare_and_encode_slice(
                            info, &st_f32, reinterpret_cast<const uint8_t *>(is_hi ? W_hi.data() : W_lo.data()), e, E,
                            is_hi ? part.m_hi : part.m_lo, K, is_hi ? hp.type_hi : hp.type_lo,
                            (is_hi ? enc_hi.data() : enc_lo.data()) + (size_t) e * sl_bytes, sl_bytes,
                            has_group_h, true, has_col_div, tier_fold, tier_fold ? &tr.row_mul : nullptr,
                            tr.have_yf, tr.yf, tr.yop.A_full, tr.yop.A_raw_norm, tr.yop.rho, tr.yop.row_plan, tr.yop.row_ptr,
                            tr.yop.built_row_damp, tr.yop.built_row_rho,
                            sum_sqnr, min_cos_all, tensor_escalated, tensor_rare_adapted, tensor_max_rung, a_dropped,
                            nullptr, serr, tr.yop.pr_damp, &hl_timers, nullptr, &tr.yop.row_plan_sp)) {
                        if (has_row_mul) fold_plan.row_mul_by_tensor[info.name] = std::move(row_mul_saved);
                        return fail_write(serr);
                    }
                    tr.n_yaqa += yaqa_slices_applied - y0_tier;
                }
                progress.finish(true);
            }
            const bool hi_yaqa_used = (yaqa_slices_applied > y0_hilo);
            if (hi_yaqa_used) ++yaqa_tensors_used;
            if (has_row_mul) fold_plan.row_mul_by_tensor[info.name] = std::move(row_mul_saved);
            hl_timers.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_hl_0).count();
            timer_totals.wall_sec += hl_timers.wall_sec;

            const double hi_share = amp::amp_hilo_partition_share(part, scores);
            HiloShardMeta hmeta{};
            hmeta.yaqa_hi      = tiers[0].n_yaqa;
            hmeta.yaqa_lo      = tiers[1].n_yaqa;
            hmeta.hi_share     = hi_share;
            hmeta.min_cos      = verify ? min_cos_all : 0.0;
            hmeta.rank_source  = (uint32_t) rsrc;
            hmeta.yaqa_used    = hi_yaqa_used ? 1u : 0u;
            hmeta.yaqa_dropped = a_dropped ? 1u : 0u;
            hmeta.verified     = verify ? 1u : 0u;
            hmeta.reserved     = 0u;
            if (!save_hilo_shard_atomic(hilo_shard_p, hp.type_hi, hp.type_lo, K, M, E, hilo_cfg_bound,
                                        hmeta, part.row_perm, enc_hi, enc_lo)) {
                ++fb_cnt.shard_save_failures;
                if (shard_worker_m > 0 || do_resume) {
                    return fail_write("could not save HiLo resume shard for '" + info.name + "' (disk full or I/O error)");
                }
                fprintf(stderr, "WARNING: failed saving HiLo resume shard for '%s'\n", info.name.c_str());
            }

            if (shard_worker_m == 0 && !new_promotions_this_pass) {
                if (!write_hilo_blob("hi", enc_hi.data(), enc_hi.size()) ||
                    !write_hilo_blob("lo", enc_lo.data(), enc_lo.size()) ||
                    !write_hilo_blob("row_perm", part.row_perm.data(), part.row_perm.size() * sizeof(int32_t))) {
                    return fail_write("HiLo GGUF write/offset mismatch on " + info.name);
                }
            }
            ++n_encoded;
            if (progress_cb) {
                progress_cb("encode", (double) (tid + 1) / (double) std::max<int64_t>(1, n_in), info.name);
            }
            printf("  [%3lld/%3lld] %-40s [%5lld x %5lld x %3lld] %-5s -> hilo %s:%lld + %s:%lld (%s map, ranked by %s, hi share %.3f) | cos=%.4f | yaqa slices hi=%llu lo=%llu | %.2f -> %.2f MiB\n",
                   (long long) (tid + 1), (long long) n_in, info.name.c_str(), (long long) K, (long long) M, (long long) E,
                   ggml_type_name(t->type), ggml_type_name(hp.type_hi), (long long) part.m_hi, ggml_type_name(hp.type_lo), (long long) part.m_lo,
                   hp.per_expert ? "per-expert" : "shared", amp::amp_hilo_rank_source_name(rsrc), hi_share,
                   verify ? min_cos_all : 0.0, (unsigned long long) tiers[0].n_yaqa, (unsigned long long) tiers[1].n_yaqa,
                   (double) raw_bytes / (1024.0 * 1024.0),
                   (double) (enc_hi.size() + enc_lo.size() + part.row_perm.size() * sizeof(int32_t)) / (1024.0 * 1024.0));
            fflush(stdout);
            continue;
        }

        // Fast path: untouched non-split tensor copied verbatim byte-for-byte
        if (dst_type == t->type && !has_norm_ov && !has_col_div && !has_row_mul &&
            bucket_meta_by_tensor.count(info.name) == 0) {
            std::string pol_err;
            if (!amp::amp_fmt_is_allowed(dst_type, arch, info.ne[0], allow_exp_formats, &pol_err)) {
                return fail_write("refused verbatim emission on " + info.name + ": " + pol_err);
            }
            if (shard_worker_m > 0 || new_promotions_this_pass) continue;
            if (!read_in_tensor_bytes(info.name, raw_in, raw_bytes)) return fail_write("short read on " + info.name);

            const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
            if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                return fail_write("offset mismatch on verbatim tensor " + info.name);
            }
            const size_t pad = GGML_PAD(raw_bytes, align_out) - raw_bytes;
            fout.write(reinterpret_cast<const char *>(raw_in.data()), (std::streamsize) raw_bytes);
            if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on " + info.name);
            out_cursor += raw_bytes + pad;
            ++n_copied;
            continue;
        }

        // Folded 1D norm override (written in exact source dtype)
        if (has_norm_ov) {
            if (shard_worker_m > 0 || new_promotions_this_pass) continue;
            const auto & nf = fold_plan.norm_overrides_f32.at(info.name);
            std::vector<uint8_t> norm_bytes;
            if (!encode_f32_to_raw_type(nf.data(), 1, K, dst_type, nullptr, norm_bytes)) {
                return fail_write("failed encoding folded norm " + info.name);
            }
            const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
            if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                return fail_write("offset mismatch on folded norm " + info.name);
            }
            const size_t pad = GGML_PAD(norm_bytes.size(), align_out) - norm_bytes.size();
            fout.write(reinterpret_cast<const char *>(norm_bytes.data()), (std::streamsize) norm_bytes.size());
            if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on norm " + info.name);
            out_cursor += norm_bytes.size() + pad;
            ++n_encoded;
            continue;
        }

        const auto bucket_it = bucket_meta_by_tensor.find(info.name);
        if (bucket_it != bucket_meta_by_tensor.end()) {
            // [B2] Static 2-bucket fixed-stride hot/cold expert split encode, checkpoint resume, & GGUF emission
            const auto & bm = bucket_it->second;
            const auto & bp = bucket_plans_by_layer.at(bm.layer_idx);
            if (shard_worker_m > 0 && bm.m5 && (m5_hot.native || m5_hot.repack) && (m5_cold.native || m5_cold.repack)) continue;   // source-only tensors have no shard; the assembling pass copies/repacks them
            const size_t hot_total_bytes  = amp::amp_exact_tensor_nbytes(bm.t_hot,  K, M, bp.n_hot);
            const size_t cold_total_bytes = amp::amp_exact_tensor_nbytes(bm.t_cold, K, M, bp.n_cold);
            const size_t slice_hot_bytes  = hot_total_bytes  / (size_t) bp.n_hot;
            const size_t slice_cold_bytes = cold_total_bytes / (size_t) bp.n_cold;
            std::vector<uint8_t> encoded_hot(hot_total_bytes);
            std::vector<uint8_t> encoded_cold(cold_total_bytes);
            std::vector<float>   m5_scale_hot, m5_scale_cold; // [M5] 2^-t per expert for an NVFP4 tier, 1.0 when no shift was needed
            if (!bm.scale_hot_name.empty())  m5_scale_hot.assign((size_t) bp.n_hot,  1.0f);
            if (!bm.scale_cold_name.empty()) m5_scale_cold.assign((size_t) bp.n_cold, 1.0f);

            auto write_bucket_blob = [&](const std::string & nm, const void * ptr, size_t nbytes) -> bool {
                const int64_t out_tid = gguf_find_tensor(gf_out, nm.c_str());
                if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) return false;
                const size_t pad = GGML_PAD(nbytes, align_out) - nbytes;
                fout.write(reinterpret_cast<const char *>(ptr), (std::streamsize) nbytes);
                if (!fout || !write_padding_zeros(fout, pad)) return false;
                out_cursor += nbytes + pad;
                return true;
            };

            // GGUF tensor order is fixed at declaration time: hot, cold, perm, hot scale, cold scale.
            auto write_b2_payload = [&]() -> bool {
                return write_bucket_blob(bm.hot_name,  encoded_hot.data(),  encoded_hot.size()) &&
                       write_bucket_blob(bm.cold_name, encoded_cold.data(), encoded_cold.size()) &&
                       (!bm.emit_perm || write_bucket_blob(bm.perm_name, bp.perm.data(), bp.perm.size() * sizeof(uint16_t))) &&
                       (bm.scale_hot_name.empty()  || write_bucket_blob(bm.scale_hot_name,  m5_scale_hot.data(),  m5_scale_hot.size()  * sizeof(float))) &&
                       (bm.scale_cold_name.empty() || write_bucket_blob(bm.scale_cold_name, m5_scale_cold.data(), m5_scale_cold.size() * sizeof(float)));
            };
            const bool b2_any_v3 = ai4_v3_is_v3_type(bm.t_hot) || ai4_v3_is_v3_type(bm.t_cold);
            const bool b2_use_yaqa = (have_yaqa && b2_any_v3 && yaqa_reader.has_tensor(info.name));
            const bool b2_moe_rare = (amp::amp_moe_damp_applies(E, cur_expert_map != nullptr) && b2_any_v3 && moe_rare_damp);   // a mapped singleton is damped too
            const fs::path b2_shard_p = shard_dir / (amp::sanitize_tensor_filename(info.name) + ".b2shard");
            const std::vector<float> * col_div_b2 = has_col_div ? &fold_plan.col_div_by_tensor.at(info.name) : nullptr;
            const std::vector<float> * row_mul_b2 = has_row_mul ? &fold_plan.row_mul_by_tensor.at(info.name) : nullptr;
            const std::array<uint8_t, 32> zero_sha_b2{};
            const int32_t b2_eff_row_blk = std::max(
                amp_effective_yaqa_row_blk(bm.t_hot, M, yaqa_row_blk, yaqa_row_blk_set),
                amp_effective_yaqa_row_blk(bm.t_cold, M, yaqa_row_blk, yaqa_row_blk_set));
            const std::array<uint8_t, 32> b2_cfg_sha = compute_bucket_shard_config_sha256(
                model_sha, have_cal, have_cal ? cal_reader.meta_toc_sha256() : zero_sha_b2,
                b2_use_yaqa, b2_use_yaqa ? yaqa_reader.toc_sha256() : zero_sha_b2,
                yaqa_damp_out, b2_eff_row_blk, yaqa_keep_cal_b, b2_moe_rare,
                enable_fold, col_div_b2, row_mul_b2,
                (bm.m5 ? (quality_str + "|m5|" + m5_plan.tier_hot + "|" + m5_plan.tier_cold + "|" + m5_shift_str + "|" + m5_inexact_str) : quality_str) + hd_tag_for(info.name) + damp_floor_shard_tag + ((b2_use_yaqa || diag_h_only) ? rw_pr_shard_tag : std::string()),
                enc_opts, allow_unwt,
                bm.t_hot, bm.t_cold, bp.n_hot, bp.n_cold, bp.perm);
            // bind the shard to THIS tensor: canonical name + content digest of its source bytes
            std::array<uint8_t, 32> b2_src_sha{};
            {
                const auto loc_it = shard_map.tensor_loc.find(info.name);
                if (loc_it == shard_map.tensor_loc.end() ||
                    !amp::amp_source_tensor_sha256(fs::path(shard_map.shard_paths[(size_t) loc_it->second.shard_idx]),
                                                   loc_it->second.file_off, (uint64_t) raw_bytes, b2_src_sha)) {
                    return fail_write("cannot digest source tensor " + info.name);
                }
            }
            const std::array<uint8_t, 32> b2_cfg_bound = amp::amp_bind_shard_identity(b2_cfg_sha, info.name, b2_src_sha);

            // [M5] Both groups keep source bytes (native copy / NVFP4 repack): nothing expensive to resume, so no shard is read or
            // written (a shard would copy the whole 40+ GiB of experts to disk a second time).
            const bool m5_src_only = bm.m5 && (m5_hot.native || m5_hot.repack) && (m5_cold.native || m5_cold.repack);
            std::string m5_rows_txt;   // this tensor's report rows (also stored in the shard, replayed on resume)
            const bool m5_shard = bm.m5 && !m5_src_only;
            // resolve + validate the calibration group and --expert-id-map BEFORE any shard lookup, so a resumed shard can never skip them
            bool has_group_h = false;
            std::string herr;
            if (!m5_src_only) weighted_required_names.insert(info.name);
            if (!m5_src_only && !load_group_hess(info.name, K, E, b2_any_v3, info.observed || weighted_required_names.count(info.name) != 0, has_group_h, herr)) {
                return fail_write(herr);
            }
            const bool b2_need_hd = (!hd_overlay.empty() && amp::hd_is_down_weight(info.name));
            if (b2_need_hd && m5_src_only && !cur_expert_map && !expert_id_maps.empty()) {
                const int lay = amp::amp_parse_layer_idx(info.name);
                auto mit = expert_id_maps.find(lay);
                if (mit == expert_id_maps.end()) mit = expert_id_maps.find(-1);
                if (mit != expert_id_maps.end() && (int64_t) mit->second.size() == E) {
                    cur_expert_map = &mit->second;
                }
            }
            if (b2_need_hd) {
                size_t n_b2_hot_v3_skipped = 0;
                for (int64_t e = 0; e < E; ++e) {
                    const uint16_t p = bp.perm[(size_t) e];
                    const bool is_cld = (p & 0x8000u) != 0u;
                    const ggml_type etype = is_cld ? bm.t_cold : bm.t_hot;
                    const int64_t he = cur_expert_map ? (*cur_expert_map)[(size_t) e] : e;
                    const bool tier_allowed = is_cld || hess_down_allow_hot;
                    if ((!tier_allowed || !ai4_v3_is_v3_type(etype)) && hd_expected.count({ info.name, (int32_t) he })) {
                        hd_skipped_hot_or_native.emplace(info.name, (int32_t) he);
                        if (!is_cld && ai4_v3_is_v3_type(etype)) ++n_b2_hot_v3_skipped;
                    }
                }
                if (n_b2_hot_v3_skipped > 0) {
                    fprintf(stderr, "[llama-amp-quantize] WARNING: HESSDOWN skipped %zu hot v3-encoded expert(s) on '%s' (pass --hess-down-allow-hot to apply full Hessians to hot v3 experts too)\n",
                            n_b2_hot_v3_skipped, info.name.c_str());
                }
            }
            if (b2_use_yaqa) ++yaqa_tensors_eligible;
            bool b2_resume_hd_ok = true;
            std::set<std::pair<std::string, int32_t>> b2_resumed_hd;
            if (eff_do_resume && !m5_src_only &&
                (m5_shard ? try_load_m5_shard(b2_shard_p, bm.t_hot, bm.t_cold, K, M, E, b2_cfg_bound, encoded_hot, encoded_cold,
                                              m5_scale_hot, m5_scale_cold, m5_rows_txt)
                          : try_load_bucket_shard(b2_shard_p, bm.t_hot, bm.t_cold, K, M, E, hot_total_bytes, cold_total_bytes, b2_cfg_bound,
                                                  encoded_hot, encoded_cold))) {
                if (b2_need_hd) b2_resume_hd_ok = hd_applied_read(b2_shard_p, info.name, b2_resumed_hd);
                if (b2_resume_hd_ok) {
                    hd_applied.insert(b2_resumed_hd.begin(), b2_resumed_hd.end());
                    if (shard_worker_m == 0 && !new_promotions_this_pass && !write_b2_payload()) {   // a worker has no output file
                        return fail_write("B2 resumed GGUF write/offset mismatch on " + info.name);
                    }
                    ++n_resumed;
                    if (b2_use_yaqa && yaqa_marker_has(b2_shard_p)) { ++yaqa_tensors_used; ++yaqa_tensors_resumed_used; } // resumed: counted only with evidence from the run that encoded it
                    if (b2_use_yaqa && yadrop_marker_has(b2_shard_p)) ++fb_cnt.yaqa_row_plan_drops;
                    if (m5_shard) {
                        ++m5_tensors_resumed;
                        m5_rows_written += (uint64_t) std::count(m5_rows_txt.begin(), m5_rows_txt.end(), '\n');
                        if (m5_report) m5_report << m5_rows_txt;
                    }
                    if (verbose) {
                        printf("  [RESUME-B2] %-39s [%5lld x %5lld x %3lld] -> hot=%s(%lld) cold=%s(%lld)\n",
                               info.name.c_str(), (long long) K, (long long) M, (long long) E,
                               ggml_type_name(bm.t_hot), (long long) bp.n_hot,
                               ggml_type_name(bm.t_cold), (long long) bp.n_cold);
                    }
                    continue;
                }
            }

            // A shard that failed validation (or was never there) must leave no rows or scales behind in this fresh encode.
            m5_rows_txt.clear();
            std::fill(m5_scale_hot.begin(),  m5_scale_hot.end(),  1.0f);
            std::fill(m5_scale_cold.begin(), m5_scale_cold.end(), 1.0f);

            if (!read_in_tensor_bytes(info.name, raw_in, raw_bytes)) return fail_write("short read on " + info.name);

            // [M5] when both groups keep source bytes (native / NVFP4 repack) no Hessian is read: it would be 1 GiB+ of unused data per tensor.

            amp::AmpYaqaFactor yf;
            bool have_yf = false;
            YaqaOutputPlan yop_hot, yop_cold;
            bool b2_yaqa_a_dropped = false;
            if (b2_use_yaqa) {
                std::string yerr;
                if (cur_expert_map) return fail_write("--expert-id-map cannot be combined with YAQA factors (they are indexed by local expert): '" + info.name + "'");
                if (!yaqa_reader.load_factor(info.name, yf, &yerr)) {
                    return fail_write("failed loading YAQA factor for B2 '" + info.name + "': " + yerr);
                }
                if (yf.M != M || yf.K != K || yf.E != E) {
                    return fail_write("YAQA factor shape mismatch on B2 '" + info.name + "'");
                }
                have_yf = true;
                if (yaqa_factor_has_full_a(yf)) {
                    if (has_row_mul && row_mul_b2 && !row_mul_b2->empty()) {
                        return fail_write("v5 MoE shared full A on '" + info.name + "' cannot be combined with per-expert row_mul folding");
                    }
                    const bool hot_needs_yop  = !(bm.m5 && (m5_hot.native  || m5_hot.repack))  && bp.n_hot  > 0 && ai4_v3_is_v3_type(bm.t_hot);
                    const bool cold_needs_yop = !(bm.m5 && (m5_cold.native || m5_cold.repack)) && bp.n_cold > 0 && ai4_v3_is_v3_type(bm.t_cold);
                    if (hot_needs_yop) {
                        if (!amp::AmpCalReader::unpack_triu_to_f64(yf.A_triu_f32.data(), M, yop_hot.A_full)) yop_hot.A_full.clear();
                        if (!build_yaqa_output_plan(info.name + " [hot]", M, bm.t_hot, nullptr, yop_hot, b2_yaqa_a_dropped, yerr)) {
                            return fail_write("B2 " + yerr);
                        }
                    }
                    if (cold_needs_yop) {
                        if (hot_needs_yop && bm.t_cold == bm.t_hot) {
                            yop_cold = yop_hot;
                            if (yop_hot.row_ptr) yop_cold.row_ptr = &yop_cold.row_plan;
                        } else {
                            if (!amp::AmpCalReader::unpack_triu_to_f64(yf.A_triu_f32.data(), M, yop_cold.A_full)) yop_cold.A_full.clear();
                            if (!build_yaqa_output_plan(info.name + " [cold]", M, bm.t_cold, nullptr, yop_cold, b2_yaqa_a_dropped, yerr)) {
                                return fail_write("B2 " + yerr);
                            }
                        }
                    }
                }
            }

            double b2_sum_sqnr = 0.0, b2_min_cos = 1.0;
            const uint64_t y0_b2 = yaqa_slices_applied;
            yaqa_marker_clear(b2_shard_p);
            yadrop_marker_clear(b2_shard_p);
            hd_applied_clear(b2_shard_p);
            std::vector<int32_t> b2_hd_applied_ids;
            uint64_t b2_esc = 0, b2_rare = 0;
            size_t b2_max_rung = 0;
            const size_t slice_in_bytes = (size_t) M * ggml_row_size(t->type, K);
            const int64_t copies = !bm.m5 ? 0 : ((m5_hot.native || m5_hot.repack) ? bp.n_hot : 0) +
                                                ((m5_cold.native || m5_cold.repack) ? bp.n_cold : 0);
            expert_progress progress{info.name, E, E - copies};
            TensorTimerTotals b2_timers;
            const auto t_b2_0 = std::chrono::steady_clock::now();
            for (int64_t e = 0; e < E; ++e) {
                const uint16_t p      = bp.perm[(size_t) e];
                const bool     is_cld = (p & 0x8000u) != 0u;
                const uint16_t slot   = (uint16_t) (p & 0x7FFFu);
                const ggml_type etype = is_cld ? bm.t_cold : bm.t_hot;
                const size_t    ebyt  = is_cld ? slice_cold_bytes : slice_hot_bytes;
                uint8_t *       edst  = is_cld ? (encoded_cold.data() + (size_t) slot * slice_cold_bytes)
                                               : (encoded_hot.data()  + (size_t) slot * slice_hot_bytes);
                std::string serr;
                const amp::AmpM5Tier * m5_tier = bm.m5 ? (is_cld ? &m5_cold : &m5_hot) : nullptr;
                if (m5_tier != nullptr && (m5_tier->native || m5_tier->repack)) {
                    // [M5] MXFP4 source bytes: copy exactly, or repack to NVFP4 with a per-expert exactness report. Never re-encoded.
                    const uint8_t * ep = raw_in.data() + (size_t) e * slice_in_bytes;
                    if (has_col_div || has_row_mul) {
                        return fail_write("M5: a fold is planned for '" + info.name + "' but the " + m5_tier->name +
                                          " tier keeps source bytes; disable the fold for routed experts (--no-fold) or choose an AI+ tier");
                    }
                    const char * grp = is_cld ? "cold" : "hot";
                    if (m5_tier->native) {
                        if (slice_in_bytes != ebyt) return fail_write("M5: native copy size mismatch on " + info.name);
                        std::memcpy(edst, ep, ebyt);
                        ++m5_rows_native;
                        m5_rows_txt += info.name + '\t' + std::to_string(info.layer_idx) + '\t' + std::to_string(e) + '\t' + grp + '\t' +
                                       std::to_string(slot) + '\t' + m5_tier->name + "\t1\t0\t0\t0\t0\t0\n";
                    } else {
                        amp::AmpM5RepackReport rr;
                        std::string rerr;
                        if (!amp::amp_m5_mxfp4_to_nvfp4(ep, K, M, m5_shift, true, edst, rr, &rerr)) {
                            return fail_write("M5 repack of '" + info.name + "' expert " + std::to_string(e) + ": " + rerr);
                        }
                        if (!amp::amp_nvfp4_shift_allowed(rr.shift_pow2, m5_allow_shifted)) {
                            return fail_write("M5: '" + info.name + "' expert " + std::to_string(e) + " needs an NVFP4 scale shift of 2^" + std::to_string(rr.shift_pow2) +
                                              ", and the runtime does not apply the compensating per-expert scale yet: the output would be numerically wrong. "
                                              "Use the native mx4 tier for this expert (debug override: AMP_M5_ALLOW_SHIFTED_NVFP4=1)");
                        }
                        if (rr.shift_pow2 != 0) fprintf(stderr, "[llama-amp-quantize] WARNING: AMP_M5_ALLOW_SHIFTED_NVFP4=1: '%s' expert %lld shifted by 2^%d; the runtime ignores the compensating scale, this file is NOT valid for inference\n", info.name.c_str(), (long long) e, rr.shift_pow2);
                        if (!rr.exact && !m5_allow_inexact) {
                            return fail_write("M5: '" + info.name + "' expert " + std::to_string(e) + " does not repack to NVFP4 exactly (" +
                                              std::to_string(rr.n_flushed) + " blocks below the scale window, " + std::to_string(rr.n_saturated) +
                                              " above, scale spread " + std::to_string(rr.spread) + " binades, lost energy " +
                                              amp::amp_fmt_g9(rr.energy_lost_rel) + "). Not re-encoding silently: put this expert in another tier, "
                                              "or pass --m5-nvfp4-inexact flush to accept the loss (it stays in --m5-report)");
                        }
                        (rr.exact ? m5_rows_nv_exact : m5_rows_nv_inexact) += 1;
                        std::vector<float> & sv = is_cld ? m5_scale_cold : m5_scale_hot;
                        if (!sv.empty()) sv[(size_t) slot] = (float) std::ldexp(1.0, -rr.shift_pow2);
                        m5_rows_txt += info.name + '\t' + std::to_string(info.layer_idx) + '\t' + std::to_string(e) + '\t' + grp + '\t' +
                                       std::to_string(slot) + '\t' + m5_tier->name + '\t' + (rr.exact ? "1" : "0") + '\t' + std::to_string(rr.shift_pow2) +
                                       '\t' + std::to_string(rr.spread) + '\t' + std::to_string(rr.n_flushed) + '\t' + std::to_string(rr.n_saturated) +
                                       '\t' + amp::amp_fmt_g9(rr.energy_lost_rel) + '\n';
                    }
                    progress.finish(false);
                    continue;
                }
                if (m5_tier != nullptr) {
                    ++m5_rows_ai;
                    // AI+ encode: exactness and block-scale metrics do not exist for it ("-"); the row still records tier and slot
                    m5_rows_txt += info.name + '\t' + std::to_string(info.layer_idx) + '\t' + std::to_string(e) + '\t' + (is_cld ? "cold" : "hot") + '\t' +
                                   std::to_string(slot) + '\t' + m5_tier->name + "\t-\t-\t-\t-\t-\t-\n";
                }
                YaqaOutputPlan & yop = is_cld ? yop_cold : yop_hot;
                if (!prepare_and_encode_slice(
                        info, t, raw_in.data() + (size_t) e * slice_in_bytes, e, E, M, K,
                        etype, edst, ebyt,
                        has_group_h, (is_cld || hess_down_allow_hot), has_col_div, has_row_mul, row_mul_b2,
                        have_yf, yf, yop.A_full, yop.A_raw_norm, yop.rho, yop.row_plan, yop.row_ptr, yop.built_row_damp, yop.built_row_rho,
                        b2_sum_sqnr, b2_min_cos, b2_esc, b2_rare, b2_max_rung, b2_yaqa_a_dropped,
                        b2_need_hd ? &b2_hd_applied_ids : nullptr, serr, yop.pr_damp, &b2_timers, nullptr, &yop.row_plan_sp)) {
                    return fail_write("B2 " + serr);
                }
                progress.finish(true);
            }

            if (!m5_src_only && b2_yaqa_a_dropped && !yadrop_marker_touch(b2_shard_p)) {
                return fail_write("could not write .yadrop marker for B2 '" + info.name + "'");
            }
            if (!m5_src_only && b2_need_hd && !hd_applied_write(b2_shard_p, b2_hd_applied_ids)) {
                return fail_write("could not write .hdapplied ledger for B2 '" + info.name + "'");
            }
            if (!m5_src_only &&
                !(m5_shard ? save_m5_shard_atomic(b2_shard_p, bm.t_hot, bm.t_cold, K, M, E, b2_cfg_bound, encoded_hot, encoded_cold,
                                                  m5_scale_hot, m5_scale_cold, m5_rows_txt)
                           : save_bucket_shard_atomic(b2_shard_p, bm.t_hot, bm.t_cold, K, M, E, b2_cfg_bound, encoded_hot, encoded_cold))) {
                ++fb_cnt.shard_save_failures;
                if (shard_worker_m > 0 || do_resume) {
                    return fail_write("could not save B2 resume shard for '" + info.name + "' (disk full or I/O error)");
                }
                fprintf(stderr, "WARNING: failed saving B2 resume shard for '%s'\n", info.name.c_str());
            }
            if (yaqa_slices_applied > y0_b2) {
                ++yaqa_tensors_used;
                if (!m5_src_only) yaqa_marker_touch(b2_shard_p);
            }
            if (bm.m5) {
                ++m5_tensors_fresh;
                m5_rows_written += (uint64_t) std::count(m5_rows_txt.begin(), m5_rows_txt.end(), '\n');
                if (m5_report) m5_report << m5_rows_txt;
            }
            if (shard_worker_m == 0 && !new_promotions_this_pass && !write_b2_payload()) {   // a worker has no output file: its result is the shard saved above
                return fail_write("B2 GGUF write/offset mismatch on " + info.name);
            }
            ++n_encoded;
            b2_timers.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_b2_0).count();
            timer_totals.wall_sec += b2_timers.wall_sec;
            if (verbose || b2_any_v3) {
                printf("  [%3lld/%3lld] %-40s [%5lld x %5lld x %3lld] B2 -> hot=%s(%lld) cold=%s(%lld) | cos=%.4f",
                       (long long) (tid + 1), (long long) n_in, info.name.c_str(),
                       (long long) K, (long long) M, (long long) E,
                       ggml_type_name(bm.t_hot), (long long) bp.n_hot,
                       ggml_type_name(bm.t_cold), (long long) bp.n_cold,
                       verify ? b2_min_cos : 0.0);
                if (log_tensor_timers) {
                    printf(" | t=%.3fs (plan=%.3fs enc=%.3fs ver=%.3fs)",
                           b2_timers.wall_sec, b2_timers.plan_sec, b2_timers.encode_sec, b2_timers.verify_sec);
                }
                printf("\n");
                fflush(stdout);
            }
            continue;
        }

        const size_t expected_out_bytes = amp::amp_exact_tensor_nbytes(dst_type, K, M, E);
        const fs::path shard_p = shard_dir / (amp::sanitize_tensor_filename(info.name) + ".shard");
        const std::vector<float> * col_div_ptr = has_col_div ? &fold_plan.col_div_by_tensor.at(info.name) : nullptr;
        const std::vector<float> * row_mul_ptr = has_row_mul ? &fold_plan.row_mul_by_tensor.at(info.name) : nullptr;
        const std::array<uint8_t, 32> zero_sha{};
        const bool use_yaqa_tensor = (have_yaqa && is_v3 && yaqa_reader.has_tensor(info.name));
        if (use_yaqa_tensor) ++yaqa_tensors_eligible;
        const bool std_need_hd = (!hd_overlay.empty() && amp::hd_is_down_weight(info.name));
        {   // resolve the calibration group + --expert-id-map first: the shard hash below depends on it, and a shard must never skip its validation
            bool g_ok = false; std::string g_err;
            if (!load_group_hess(info.name, K, E, is_v3, info.observed || weighted_required_names.count(info.name) != 0, g_ok, g_err)) return fail_write(g_err);
        }
        const bool moe_rare_damp_active = (amp::amp_moe_damp_applies(E, cur_expert_map != nullptr) && is_v3 && moe_rare_damp);
        const int32_t std_eff_row_blk = amp_effective_yaqa_row_blk(dst_type, M, yaqa_row_blk, yaqa_row_blk_set);
        const std::array<uint8_t, 32> shard_cfg_sha = compute_shard_config_sha256(
            model_sha, have_cal, have_cal ? cal_reader.meta_toc_sha256() : zero_sha,
            use_yaqa_tensor, use_yaqa_tensor ? yaqa_reader.toc_sha256() : zero_sha,
            yaqa_damp_out, std_eff_row_blk, yaqa_keep_cal_b, moe_rare_damp_active,
            enable_fold, col_div_ptr, row_mul_ptr, quality_str + hd_tag_for(info.name) + damp_floor_shard_tag + ((use_yaqa_tensor || diag_h_only) ? rw_pr_shard_tag : std::string()), enc_opts, allow_unwt, dst_type);
        // Single disk read: read source tensor payload once into raw_in and hash in memory
        // (eliminates reading every tensor off disk twice for SHA-256 + encode).
        std::array<uint8_t, 32> src_t_sha{};
        {
            const auto loc_it = shard_map.tensor_loc.find(info.name);
            if (loc_it == shard_map.tensor_loc.end()) {
                return fail_write("cannot digest source tensor " + info.name);
            }
            if (!read_in_tensor_bytes(info.name, raw_in, raw_bytes)) {
                return fail_write("short read on " + info.name);
            }
            amp::Sha256 sha_in;
            sha_in.update(raw_in.data(), raw_bytes);
            src_t_sha = sha_in.finish();
        }
        const std::array<uint8_t, 32> shard_cfg_bound = amp::amp_bind_shard_identity(shard_cfg_sha, info.name, src_t_sha);

        if (eff_do_resume && try_load_shard(shard_p, dst_type, K, M, E, expected_out_bytes, shard_cfg_bound, encoded_all)) {
            std::set<std::pair<std::string, int32_t>> std_resumed_hd;
            const bool std_resume_hd_ok = !std_need_hd || hd_applied_read(shard_p, info.name, std_resumed_hd);
            if (std_resume_hd_ok) {
                hd_applied.insert(std_resumed_hd.begin(), std_resumed_hd.end());
                if (shard_worker_m == 0 && !new_promotions_this_pass) {
                    const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
                    if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                        return fail_write("offset mismatch on resumed tensor " + info.name);
                    }
                    const size_t pad = GGML_PAD(encoded_all.size(), align_out) - encoded_all.size();
                    fout.write(reinterpret_cast<const char *>(encoded_all.data()), (std::streamsize) encoded_all.size());
                    if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on resumed " + info.name);
                    out_cursor += encoded_all.size() + pad;
                }
                ++n_resumed;
                if (use_yaqa_tensor && yaqa_marker_has(shard_p)) { ++yaqa_tensors_used; ++yaqa_tensors_resumed_used; }
                if (use_yaqa_tensor && yadrop_marker_has(shard_p)) ++fb_cnt.yaqa_row_plan_drops;
                if (verbose) {
                    printf("  [RESUME] %-42s [%5lld x %5lld x %3lld] -> %s\n",
                           info.name.c_str(), (long long) K, (long long) M, (long long) E, ggml_type_name(dst_type));
                }
                continue;
            }
        }

        // Cross-build tensor reuse (--reuse-gguf, repeatable): copy raw bytes verbatim from the first donor
        // with matching name+shape+type; fail-closed on shape mismatch; skip and encode fresh on type mismatch.
        if (!reuse_set.empty()) {
            size_t donor_idx = 0;
            const amp::AmpDonorTensor * donor_t = nullptr;
            std::string rerr;
            const amp::AmpReuseLookupResult rl = reuse_set.lookup_and_check(
                info.name, t->ne, ggml_n_dims(t), dst_type, &donor_idx, &donor_t, &rerr);
            if (rl == amp::AMP_REUSE_SHAPE_MISMATCH) {
                return fail_write(rerr);
            }
            if (rl == amp::AMP_REUSE_TYPE_MISMATCH) {
                if (splice_only) {
                    return fail_write("--splice-only: missing matching tensor '" + info.name + "' (" + rerr + ")");
                }
                if (verbose) {
                    printf("  [REUSE-SKIP] %-38s (%s) -> encoding fresh\n", info.name.c_str(), rerr.c_str());
                }
            } else if (rl == amp::AMP_REUSE_NOT_FOUND && splice_only) {
                return fail_write("--splice-only: tensor '" + info.name + "' not found in any donor GGUF");
            } else if (rl == amp::AMP_REUSE_MATCH && donor_t) {
                // Review-D B2: Fold hashes already matched at open(). If --allow-unverified-donor waived a missing
                // donor fold hash and this target run is folded, encode fresh in non-splice mode (fail closed in --splice-only).
                const bool target_has_fold = (has_col_div || has_row_mul || !fold_plan.norm_overrides_f32.empty());
                if (donor_any_source_unverified && target_has_fold) {
                    if (splice_only) {
                        return fail_write("--splice-only: refusing unverified donor on folded tensor '" + info.name +
                                          "'; re-encode donor and target cleanly");
                    }
                    fprintf(stderr, "[llama-amp-quantize] WARNING: skipping unverified donor reuse on folded tensor '%s'; encoding fresh\n",
                            info.name.c_str());
                } else {
                if (!reuse_set.read_tensor_bytes(donor_idx, *donor_t, encoded_all, (uint64_t) expected_out_bytes, &rerr)) {
                    return fail_write(rerr);
                }
                if (shard_worker_m == 0 && !new_promotions_this_pass) {
                    const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
                    if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                        return fail_write("offset mismatch on reused tensor " + info.name);
                    }
                    const size_t pad = GGML_PAD(encoded_all.size(), align_out) - encoded_all.size();
                    fout.write(reinterpret_cast<const char *>(encoded_all.data()), (std::streamsize) encoded_all.size());
                    if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on reused " + info.name);
                    out_cursor += encoded_all.size() + pad;
                }
                // Review-D F2: Do NOT write donor bytes into the shard cache under the fresh-encode shard key,
                // so a later run without --reuse-gguf can never load donor bytes as [RESUME].
                ++n_reused_gguf;
                if (verbose) {
                    printf("  [SPLICE#%zu] %-40s [%5lld x %5lld x %3lld] -> %s (%.2f MiB)\n",
                           donor_idx, info.name.c_str(), (long long) K, (long long) M, (long long) E,
                           ggml_type_name(dst_type), (double) encoded_all.size() / (1024.0 * 1024.0));
                }
                continue;
                }
            }
        }

        // Source tensor payload is already in raw_in (single-read SHA above).

        // Load Hessian group from .ampcal (with 1-group cache for shared-input siblings!)
        bool has_group_h = false;
        {
            std::string herr;
            if (!load_group_hess(info.name, K, E, is_v3, info.observed || weighted_required_names.count(info.name) != 0, has_group_h, herr)) {
                return fail_write(herr);
            }
        }

        const size_t slice_in_bytes  = (size_t) M * ggml_row_size(t->type, K);
        const size_t slice_out_bytes = expected_out_bytes / (size_t) E;
        encoded_all.resize(expected_out_bytes);

        double sum_sqnr = 0.0;
        const uint64_t y0_std = yaqa_slices_applied;
        yaqa_marker_clear(shard_p);
        yadrop_marker_clear(shard_p);
        hd_applied_clear(shard_p);
        std::vector<int32_t> std_hd_applied_ids;
        bool tensor_yaqa_a_dropped = false;
        double min_cos_all = 1.0;
        uint64_t tensor_escalated = 0;
        uint64_t tensor_rare_adapted = 0;
        size_t   tensor_max_rung = 0;

        // Optional YAQA Kronecker Fisher per-tensor refined B + two-sided output row plan U_O
        // (hoisted across experts so MoE [E, K, M] slices share one load & B unpack).
        amp::AmpYaqaFactor yf;
        YaqaOutputPlan yop;
        if (use_yaqa_tensor) {
            std::string yerr;
            if (!load_yaqa_factor(info.name, K, M, E, yf, yerr)) return fail_write(yerr);
            if (yaqa_factor_has_full_a(yf)) {
                if (!amp::AmpCalReader::unpack_triu_to_f64(yf.A_triu_f32.data(), M, yop.A_full)) yop.A_full.clear();
                if (!build_yaqa_output_plan(info.name, M, dst_type, row_mul_ptr, yop, tensor_yaqa_a_dropped, yerr)) return fail_write(yerr);
            }
        }
        TensorTimerTotals std_timers;
        const auto t_std_0 = std::chrono::steady_clock::now();
        ggml_type eff_dst_type = dst_type;
        size_t eff_out_bytes = expected_out_bytes;
        std::array<uint8_t, 32> eff_cfg_bound = shard_cfg_bound;
        expert_progress progress{info.name, E, E};
        for (int64_t e = 0; e < E; ++e) {
            uint8_t * dst_slice = encoded_all.data() + (size_t) e * slice_out_bytes;
            std::string serr;
            SliceEncStatus sl_status = SliceEncStatus::Ok;
            bool sl_verify_zero_nans = false;
            if (!prepare_and_encode_slice(
                    info, t, raw_in.data() + (size_t) e * slice_in_bytes, e, E, M, K,
                    dst_type, dst_slice, slice_out_bytes,
                    has_group_h, true, has_col_div, has_row_mul, row_mul_ptr,
                    use_yaqa_tensor, yf, yop.A_full, yop.A_raw_norm, yop.rho, yop.row_plan, yop.row_ptr, yop.built_row_damp, yop.built_row_rho,
                    sum_sqnr, min_cos_all, tensor_escalated, tensor_rare_adapted, tensor_max_rung, tensor_yaqa_a_dropped,
                    std_need_hd ? &std_hd_applied_ids : nullptr, serr, yop.pr_damp, &std_timers, nullptr, &yop.row_plan_sp,
                    &sl_status, &sl_verify_zero_nans)) {
                const bool zero_nans = (sl_status == SliceEncStatus::VerifyFail && sl_verify_zero_nans);
                const ggml_type promo_type = (auto_promote_outliers && zero_nans &&
                                              auto_promoted_types.count(info.name) == 0 &&
                                              auto_promoted_types.size() < auto_promote_limit)
                                             ? auto_promote_target_type(dst_type, K, M, E)
                                             : dst_type;
                if (promo_type == dst_type) {
                    if (auto_promote_outliers && zero_nans && is_lt4_promotable_type(dst_type) &&
                        auto_promoted_types.size() >= auto_promote_limit) {
                        serr += " [auto-promote limit reached: " + std::to_string(auto_promoted_types.size()) + "/" + std::to_string(auto_promote_limit) + "]";
                    }
                    return fail_write(serr);
                }
                const size_t promo_total_bytes = amp::amp_exact_tensor_nbytes(promo_type, K, M, E);
                const size_t promo_slice_bytes = promo_total_bytes / (size_t) E;
                std::vector<uint8_t> promo_all(promo_total_bytes);
                YaqaOutputPlan promo_yop;
                bool promo_yaqa_dropped = false;
                if (use_yaqa_tensor && yaqa_factor_has_full_a(yf)) {
                    std::string pyerr;
                    if (!amp::AmpCalReader::unpack_triu_to_f64(yf.A_triu_f32.data(), M, promo_yop.A_full)) promo_yop.A_full.clear();
                    if (!build_yaqa_output_plan(info.name, M, promo_type, row_mul_ptr, promo_yop, promo_yaqa_dropped, pyerr)) {
                        return fail_write(pyerr);
                    }
                }
                double promo_sum_sqnr = 0.0, promo_min_cos = 1.0;
                uint64_t promo_esc = 0, promo_rare = 0;
                size_t promo_max_rung = 0;
                std::vector<int32_t> promo_hd_ids;
                std::string perr;
                bool promo_ok = true;
                for (int64_t pe = 0; pe < E && promo_ok; ++pe) {
                    promo_ok = prepare_and_encode_slice(
                        info, t, raw_in.data() + (size_t) pe * slice_in_bytes, pe, E, M, K,
                        promo_type, promo_all.data() + (size_t) pe * promo_slice_bytes, promo_slice_bytes,
                        has_group_h, true, has_col_div, has_row_mul, row_mul_ptr,
                        use_yaqa_tensor, yf, promo_yop.A_full, promo_yop.A_raw_norm, promo_yop.rho,
                        promo_yop.row_plan, promo_yop.row_ptr, promo_yop.built_row_damp, promo_yop.built_row_rho,
                        promo_sum_sqnr, promo_min_cos, promo_esc, promo_rare, promo_max_rung, promo_yaqa_dropped,
                        std_need_hd ? &promo_hd_ids : nullptr, perr, promo_yop.pr_damp, &std_timers, nullptr, &promo_yop.row_plan_sp);
                }
                if (!promo_ok) {
                    return fail_write(serr + " | AUTO-PROMOTE to " + ggml_type_name(promo_type) + " also failed: " + perr);
                }
                const int32_t promo_eff_row_blk = amp_effective_yaqa_row_blk(promo_type, M, yaqa_row_blk, yaqa_row_blk_set);
                const std::array<uint8_t, 32> promo_cfg_sha = compute_shard_config_sha256(
                    model_sha, have_cal, have_cal ? cal_reader.meta_toc_sha256() : zero_sha,
                    use_yaqa_tensor, use_yaqa_tensor ? yaqa_reader.toc_sha256() : zero_sha,
                    yaqa_damp_out, promo_eff_row_blk, yaqa_keep_cal_b, moe_rare_damp_active,
                    enable_fold, col_div_ptr, row_mul_ptr,
                    quality_str + hd_tag_for(info.name) + damp_floor_shard_tag + ((use_yaqa_tensor || diag_h_only) ? rw_pr_shard_tag : std::string()),
                    enc_opts, allow_unwt, promo_type);
                eff_cfg_bound = amp::amp_bind_shard_identity(promo_cfg_sha, info.name, src_t_sha);
                const uint64_t delta_b = (promo_total_bytes > expected_out_bytes) ? (uint64_t) (promo_total_bytes - expected_out_bytes) : 0u;
                fprintf(stderr,
                        "[llama-amp-quantize] AUTO-PROMOTE: '%s' [%lld x %lld x %lld] %s -> %s (outlier failed cosine verification with NaNs=0; +%.2f MiB; promoted cos=%.4f; pass --no-auto-promote to disable)\n",
                        info.name.c_str(), (long long) K, (long long) M, (long long) E,
                        ggml_type_name(dst_type), ggml_type_name(promo_type),
                        (double) delta_b / (1024.0 * 1024.0), promo_min_cos);
                fflush(stderr);
                auto_promoted_types[info.name] = promo_type;
                auto_promote_extra_bytes += delta_b;
                new_promotions_this_pass = true;
                encoded_all = std::move(promo_all);
                eff_dst_type = promo_type;
                eff_out_bytes = promo_total_bytes;
                sum_sqnr = promo_sum_sqnr;
                min_cos_all = promo_min_cos;
                tensor_escalated = promo_esc;
                tensor_rare_adapted = promo_rare;
                tensor_max_rung = promo_max_rung;
                tensor_yaqa_a_dropped = promo_yaqa_dropped;
                std_hd_applied_ids = std::move(promo_hd_ids);
                progress.finish(true);
                break;
            }
            progress.finish(true);
        }
        std_timers.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_std_0).count();
        timer_totals.wall_sec += std_timers.wall_sec;

        const bool tensor_yaqa_used = (yaqa_slices_applied > y0_std);
        if (tensor_yaqa_used) ++yaqa_tensors_used;

        if (shard_worker_m == 0 && !new_promotions_this_pass) {
            const int64_t out_tid = gguf_find_tensor(gf_out, info.name.c_str());
            if (out_tid < 0 || gguf_get_tensor_offset(gf_out, out_tid) != out_cursor) {
                return fail_write("GGUF payload offset mismatch on " + info.name);
            }
            const size_t pad = GGML_PAD(encoded_all.size(), align_out) - encoded_all.size();
            fout.write(reinterpret_cast<const char *>(encoded_all.data()), (std::streamsize) encoded_all.size());
            if (!fout || !write_padding_zeros(fout, pad)) return fail_write("write failed on " + info.name);
            out_cursor += encoded_all.size() + pad;
        }
        const size_t encoded_out_bytes = encoded_all.size();
        (void) eff_out_bytes;

        // Overlap .yadrop/.hdapplied marker writes + SHA-256 + atomic .shard write with the next tensor's GPU encode.
        {
            AsyncShardWriter::Task stask;
            stask.shard_p      = shard_p;
            stask.dst_type     = eff_dst_type;
            stask.K            = K;
            stask.M            = M;
            stask.E            = E;
            stask.cfg_bound    = eff_cfg_bound;
            stask.write_yadrop = tensor_yaqa_a_dropped;
            stask.write_hd     = std_need_hd;
            if (std_need_hd) stask.hd_ids = std::move(std_hd_applied_ids);
            stask.touch_yaqa   = tensor_yaqa_used;
            stask.require_save = (shard_worker_m > 0 || eff_do_resume);
            stask.tname        = info.name;
            std::string bg_err;
            if (!bg_shard_writer.submit(std::move(stask), encoded_all, fb_cnt.shard_save_failures, bg_err)) {
                return fail_write(bg_err);
            }
        }
        ++n_encoded;

        if (progress_cb) {
            progress_cb("encode", (double) (tid + 1) / (double) std::max<int64_t>(1, n_in), info.name);
        }
        if (verbose || is_v3) {
            if (E > 1 && is_v3 && (tensor_escalated > 0 || tensor_rare_adapted > 0 || verbose)) {
                printf("  [%3lld/%3lld] %-40s [%5lld x %5lld x %3lld] %-5s -> %-11s | cos=%.4f | %.2f -> %.2f MiB | damp_esc=%llu/%lld (max_rung=%zu, rare_ad=%llu)",
                       (long long) (tid + 1), (long long) n_in, info.name.c_str(),
                       (long long) K, (long long) M, (long long) E,
                       ggml_type_name(t->type), ggml_type_name(eff_dst_type),
                       verify ? min_cos_all : 0.0,
                       (double) raw_bytes / (1024.0 * 1024.0),
                       (double) encoded_out_bytes / (1024.0 * 1024.0),
                       (unsigned long long) tensor_escalated, (long long) E, tensor_max_rung,
                       (unsigned long long) tensor_rare_adapted);
            } else {
                printf("  [%3lld/%3lld] %-40s [%5lld x %5lld x %3lld] %-5s -> %-11s | cos=%.4f | %.2f -> %.2f MiB%s",
                       (long long) (tid + 1), (long long) n_in, info.name.c_str(),
                       (long long) K, (long long) M, (long long) E,
                       ggml_type_name(t->type), ggml_type_name(eff_dst_type),
                       verify ? min_cos_all : 0.0,
                       (double) raw_bytes / (1024.0 * 1024.0),
                       (double) encoded_out_bytes / (1024.0 * 1024.0),
                       (tensor_escalated > 0 ? " [damp_esc]" : ""));
            }
            if (log_tensor_timers) {
                printf(" | t=%.3fs (plan=%.3fs enc=%.3fs ver=%.3fs)",
                       std_timers.wall_sec, std_timers.plan_sec, std_timers.encode_sec, std_timers.verify_sec);
            }
            printf("\n");
            fflush(stdout);
        }
    }

    if (!pending_dense_tids.empty()) {
        std::string lerr;
        if (!run_dense_lane_batch(pending_dense_tids, lerr)) {
            return fail_write(lerr);
        }
    }

    // Flush the final 1-deep background .shard write before auto-promote retry, worker exit, or header finalization.
    {
        std::string bg_err;
        if (!bg_shard_writer.flush(fb_cnt.shard_save_failures, bg_err)) {
            return fail_write(bg_err);
        }
    }
    if (dense_lane_agg.runs > 0) {
        printf("[llama-amp-quantize] Dense lanes: runs=%zu dense_jobs=%zu/%zu effective=%zu max_in_flight=%zu peak_reserved=%.1f MiB oom_requeues=%zu oversized=%zu\n",
               dense_lane_agg.runs, dense_lane_agg.dense_jobs, dense_lane_agg.total_jobs,
               dense_lane_agg.max_eff_lanes, dense_lane_agg.max_in_flight,
               (double) dense_lane_agg.peak_vram_reserved / (1024.0 * 1024.0),
               dense_lane_agg.oom_requeues, dense_lane_agg.oversized);
        fflush(stdout);
    }
    if (hess_plan_cache.hits > 0 || hess_plan_cache.misses > 0) {
        const uint64_t total_q = hess_plan_cache.hits + hess_plan_cache.misses;
        printf("[llama-amp-quantize] HessPlanCache (side+sha256+damp, budget=%.0f MiB): hits=%llu/%llu (%.1f%%), misses=%llu, evictions=%llu, peak=%.1f MiB\n",
               (double) hess_plan_cache.max_bytes / (1024.0 * 1024.0),
               (unsigned long long) hess_plan_cache.hits, (unsigned long long) total_q,
               total_q ? (100.0 * (double) hess_plan_cache.hits / (double) total_q) : 0.0,
               (unsigned long long) hess_plan_cache.misses,
               (unsigned long long) hess_plan_cache.evictions,
               (double) hess_plan_cache.peak_bytes / (1024.0 * 1024.0));
        fflush(stdout);
    }

    if (damp_tel.dense_slices > 0 || damp_tel.moe_slices > 0) {
        const double d_pct = damp_tel.dense_slices > 0 ? 100.0 * (double) damp_tel.dense_escalated / (double) damp_tel.dense_slices : 0.0;
        const double m_pct = damp_tel.moe_slices   > 0 ? 100.0 * (double) damp_tel.moe_escalated   / (double) damp_tel.moe_slices   : 0.0;
        printf("[llama-amp-quantize] Damping rung telemetry (moe_rare_damp=%s): dense=%llu slices (rung0=%llu, escalated=%llu [%.1f%%], max_rung=%zu) | moe=%llu slices (rung0=%llu, escalated=%llu [%.1f%%], rare_adapted=%llu, rare_esc=%llu, max_rung=%zu)\n",
               moe_rare_damp ? "ON" : "OFF",
               (unsigned long long) damp_tel.dense_slices, (unsigned long long) damp_tel.dense_rung0,
               (unsigned long long) damp_tel.dense_escalated, d_pct, damp_tel.dense_max_rung,
               (unsigned long long) damp_tel.moe_slices, (unsigned long long) damp_tel.moe_rung0,
               (unsigned long long) damp_tel.moe_escalated, m_pct,
               (unsigned long long) damp_tel.moe_rare_adapted, (unsigned long long) damp_tel.moe_rare_escalated,
               damp_tel.moe_max_rung);
        fflush(stdout);
    }

    if (new_promotions_this_pass && shard_worker_m == 0) {
        printf("[llama-amp-quantize] AUTO-PROMOTE: rebuilding GGUF header and reassembling from shards (%zu tensor(s), +%.2f MiB total)...\n",
               auto_promoted_types.size(), (double) auto_promote_extra_bytes / (1024.0 * 1024.0));
        fflush(stdout);
        if (fout.is_open()) fout.close();
        { std::error_code ec; fs::remove(tmp_out_path, ec); }
        for (auto & sf : shard_fins) if (sf.is_open()) sf.close();
        if (ggml_bucket_meta) ggml_free(ggml_bucket_meta);
        gguf_free(gf_out);
        for (const auto & kv : auto_promoted_types) {
            alloc.target_types[kv.first] = kv.second;
        }
        promo_reassembly = true;
        goto auto_promote_retry;
    }
    if (!auto_promoted_types.empty()) {
        printf("[llama-amp-quantize] AUTO-PROMOTE summary: promoted %zu outlier tensor(s) (+%.2f MiB total)\n",
               auto_promoted_types.size(), (double) auto_promote_extra_bytes / (1024.0 * 1024.0));
    }

    if (shard_worker_m > 0) {
        printf("[llama-amp-quantize] shard worker %d/%d finished: shards are in the work dir; run a normal pass to assemble\n", shard_worker_r, shard_worker_m);
        if (ggml_bucket_meta) ggml_free(ggml_bucket_meta);
        gguf_free(gf_out);
        cleanup_in();
        work_lock.unlock();
        if (!keep_work) {   // otherwise the assembling pass finds the work dir not empty and leaves it behind
            std::error_code ec;
            fs::remove(lock_path, ec);
        }
        return 0;
    }

    // 7. Backpatch Final GGUF Header Metadata & Close
    // Finalize deterministic fallback count & provenance flags BEFORE writing header metadata back to disk
    // (polish state is still patched in-place afterward by amp_provenance_finalize).
    fb_cnt.missing_hess_unwt = (uint32_t) std::min<uint64_t>(n_slices_unwt, UINT32_MAX);
    fb_cnt.damp_escalations  = (uint32_t) std::min<uint64_t>(damp_tel.moe_escalated + damp_tel.dense_escalated, UINT32_MAX);
    // Review-D B4 + R2 P1-1: Propagate donor provenance flags AND fallback_count across multiple hops
    // so draft / degraded / unweighted / unverified / fallback-tainted donors can NEVER become release_eligible=1.
    if (n_reused_gguf > 0) {
        fb_cnt.other_fallbacks += donor_total_fallbacks;
        if (donor_any_source_unverified || allow_reuse_polished) {
            ++fb_cnt.other_fallbacks;
        }
        if (donor_any_beam && g_aitvl_v2_search_tag.rfind("beam-", 0) != 0) {
            fprintf(stderr, "[llama-amp-quantize] WARNING: donor GGUF contained approximate beam-search tensors; marking output fallback_count\n");
            ++fb_cnt.other_fallbacks;
        }
    }
    amp::AmpEncodeProvenance final_prov;
    final_prov.quality        = quality_str;
    final_prov.yaqa           = (have_yaqa && yaqa_tensors_used > 0) && !(n_reused_gguf > 0 && donor_any_yaqa_off);
    final_prov.draft          = draft_encode || (n_reused_gguf > 0 && donor_any_draft);
    final_prov.polish         = enable_kl_pol ? amp::AMP_POLISH_STATE_PENDING : amp::AMP_POLISH_STATE_OFF;
    final_prov.fallback_count   = fb_cnt.provenance_total();
    final_prov.degraded_cal     = (have_cal && cal_reader.meta().degraded) || hd_overlay.any_degraded() ||
                                  (n_reused_gguf > 0 && donor_any_degraded_cal);
    final_prov.unverified       = !verify || (n_reused_gguf > 0 && donor_any_unverified);
    final_prov.allow_unweighted = allow_unwt || (n_reused_gguf > 0 && donor_any_unweighted);
    gguf_set_val_u32(gf_out, amp::AMP_PROV_YAQA, final_prov.yaqa ? 1u : 0u);
    gguf_set_val_u32(gf_out, amp::AMP_PROV_DRAFT, final_prov.draft ? 1u : 0u);
    gguf_set_val_u32(gf_out, amp::AMP_PROV_FALLBACK_COUNT, final_prov.fallback_count);
    gguf_set_val_u32(gf_out, amp::AMP_PROV_DEGRADED_CAL, final_prov.degraded_cal ? 1u : 0u);
    gguf_set_val_u32(gf_out, amp::AMP_PROV_UNVERIFIED, final_prov.unverified ? 1u : 0u);
    gguf_set_val_u32(gf_out, amp::AMP_PROV_UNWEIGHTED, final_prov.allow_unweighted ? 1u : 0u);
    gguf_set_val_u32(gf_out, "amp.encode.reused_tensors", n_reused_gguf);
    gguf_set_val_u32(gf_out, amp::AMP_PROV_RELEASE, amp::amp_provenance_release_ok(final_prov) ? 1u : 0u);

    std::vector<uint8_t> meta_buf(meta_size);
    if (gguf_get_meta_size(gf_out) != meta_size) {
        return fail_write("GGUF metadata size changed unexpectedly");
    }
    gguf_get_meta_data(gf_out, meta_buf.data());
    fout.seekp(0, std::ios::beg);
    fout.write(reinterpret_cast<const char *>(meta_buf.data()), (std::streamsize) meta_size);
    fout.flush();
    const bool write_ok = fout.good();
    fout.close();

    if (ggml_bucket_meta) ggml_free(ggml_bucket_meta);
    gguf_free(gf_out);
    cleanup_in();

    hess_plan_cache.clear();
    cal_group_cache.clear();
#ifdef GGML_USE_CUDA
    if (!cpu_only) {
        ai4_v3_cuda_release_thread_cache();
        ait5v_cuda_release_caches();
        aitvl_cuda_release_caches();
    }
#endif

    if (!write_ok) {
        std::error_code ec;
        fs::remove(tmp_out_path, ec);
        fprintf(stderr, "ERROR: failed flushing output GGUF header\n");
        return 3;
    }

    // 7B. Optional Post-Encode Whole-Model Polishing (0 extra bytes, strict val guard!)
    // YAQA counts as used only if at least one tensor consumed a factor (opening a factor file is not enough).
    fb_cnt.print_summary("llama-amp-quantize");
    final_prov.polish = amp::AMP_POLISH_STATE_OFF;
    printf("[llama-amp-quantize] YAQA factors consumed by %llu tensor(s) (eligible=%llu, fresh_slices=%llu/%llu, resumed_with_yaqa=%llu, diag_a_non_aitk_noop=%llu)%s\n",
           (unsigned long long) yaqa_tensors_used, (unsigned long long) yaqa_tensors_eligible,
           (unsigned long long) yaqa_slices_applied, (unsigned long long) yaqa_slices_eligible,
           (unsigned long long) yaqa_tensors_resumed_used, (unsigned long long) yaqa_slices_diag_noop,
           (have_yaqa && yaqa_tensors_used == 0) ? " - YAQA recorded as NOT applied (file not release-eligible)" : "");
    if (have_yaqa && yaqa_tensors_eligible > 0 && yaqa_tensors_used < yaqa_tensors_eligible) {
        fprintf(stderr, "[llama-amp-quantize] WARNING: partial YAQA coverage (%llu/%llu eligible tensors applied; %llu fresh slice(s) applied out of %llu)\n",
                (unsigned long long) yaqa_tensors_used, (unsigned long long) yaqa_tensors_eligible,
                (unsigned long long) yaqa_slices_applied, (unsigned long long) yaqa_slices_eligible);
    }
    if (enable_kl_pol) {
        amp::AmpKlPolishOptions kopts;
        kopts.teacher_model_path = model_path;
        kopts.ple_path           = ple_path;
        kopts.student_gguf_path  = tmp_out_path;
        kopts.calib_text_path    = !polish_calib_file.empty() ? polish_calib_file : calib_file;
        kopts.tmask              = tmask;
        kopts.loss_type          = polish_loss;
        kopts.sampler_top_k      = sampler_top_k;
        kopts.sampler_temp       = sampler_temp;
        kopts.sampler_top_p      = sampler_top_p;
        kopts.sampler_min_p      = sampler_min_p;
        kopts.n_steps            = kl_steps;
        kopts.warmup_steps       = kl_warmup;
        kopts.min_layer          = kl_min_layer;
        kopts.seqs_per_step      = kl_sps;
        kopts.val_every          = kl_val_every;
        kopts.seq_len            = kl_seq_len;
        kopts.deep_frac          = kl_deep_frac;
        kopts.deep_ctx           = (kl_recipe == "nov" && !has_kl_deep_ctx) ? 12288 : kl_deep_ctx;
        kopts.loss_start         = (kl_recipe == "nov" && !has_kl_loss_start) ? 8192 : kl_loss_start;
        kopts.recipe             = kl_recipe;
        kopts.freeze_output      = kl_freeze_out_w;
        if (depth_polish) kopts.depth_sched = depth_sched;
        kopts.train_tokens       = (kl_recipe == "nov" && !has_kl_tokens) ? 262144 : kl_tokens;
        if (kl_recipe == "nov" && !has_kl_steps) kopts.n_steps = 128;
        kopts.val_tokens         = kl_val_tokens;
        amp_set_val_reject_se_if_present(kopts, kl_val_reject_se, has_kl_val_reject_se);
        kopts.lr_norms           = kl_lr * 1.2;
        kopts.lr_scales          = kl_lr;
        kopts.warmup_steps       = kl_warmup;
        kopts.l2_anchor          = kl_l2;
        kopts.max_scale_delta    = kl_max_delta;
        kopts.hybrid_ear_w       = kl_hybrid_w;
        kopts.rev_kl_w           = kl_rev_kl_w;
        kopts.calib_chat_path    = kl_calib_chat;
        kopts.chat_mix_frac      = kl_chat_mix;
        kopts.kl_topk            = kl_topk;
        kopts.kl_mass            = kl_mass;
        kopts.margin_w           = kl_margin_w;
        kopts.norm_mode          = kl_norm_mode;
        kopts.polish_norms       = true;
        kopts.polish_row_scales  = !kl_norms_only;
        kopts.polish_biases      = kl_biases;
        kopts.polish_bias_pattern = kl_bias_pattern;
        kopts.skip_ssm_layers    = kl_skip_ssm;
        kopts.ffn_only           = kl_ffn_only;
        kopts.freeze_output_norm = kl_freeze_out;
        kopts.guard_val_kl       = kl_guard_kl;
        kopts.guard_val_kl_tol   = kl_guard_kl_tol;
        kopts.guard_text_path    = kl_guard_text;
        if (kl_guard_builtin) kopts.guard_text = amp::build_default_guard_text();
        kopts.guard_max_regress_pct = kl_guard_max_regress_pct;
        kopts.guard_tokens       = kl_guard_tokens;
        kopts.polish_vram_cap_gib = kl_vram_cap_gib;
        kopts.enable_gdn_grad    = yaqa_gdn_grad;
        kopts.strict_tape        = strict_tape;
        kopts.n_gpu_layers       = ngl;
        kopts.vram_budget_gib    = vram_budget;
        kopts.n_threads          = n_threads;
        kopts.cpu_only           = cpu_only;
        kopts.verbose            = verbose;
        kopts.progress_cb        = progress_cb;
        kopts.lr_scales_moe      = kl_lr_moe;
        kopts.ckpt_path          = !kl_ckpt_path.empty() ? kl_ckpt_path : (out_path + ".polish.ckpt");
        kopts.ckpt_student_key   = out_path;
        kopts.ckpt_resume        = kl_ckpt_resume;
        kopts.safe_full_copy     = kl_safe_copy;
        const amp::AmpKlPolishSummary ksum = amp::amp_run_kl_polish(kopts);
        amp::AmpEncodeProvenance & prov = final_prov;
        prov.polish  = !ksum.ok ? amp::AMP_POLISH_STATE_FAILED : (ksum.applied ? amp::AMP_POLISH_STATE_APPLIED : amp::AMP_POLISH_STATE_REVERTED);
        if (!ksum.ok) {
            if (!draft_encode && amp::amp_step_verdict(true, false, allow_unpolished) == amp::AMP_STEP_FAIL) {   // --draft-encode is the other explicit opt-out; the output is then marked draft + polish FAILED
                std::error_code ec_p;
                fs::remove(tmp_out_path, ec_p);
                fprintf(stderr, "ERROR: requested post-encode KL polish failed (%s); no GGUF published (work dir and shards kept for resume). Pass --allow-unpolished (or --draft-encode for a draft) to publish the unpolished output instead\n",
                        ksum.error_msg.c_str());
                return 3;
            }
            fprintf(stderr, "WARNING: --allow-unpolished: post-encode KL polish FAILED (%s); publishing the UNPOLISHED quantized output\n",
                    ksum.error_msg.c_str());
        } else if (!ksum.applied && !draft_encode) {
            fprintf(stderr, "WARNING: KL polish ran but the validation guard rejected it; output keeps unpolished bytes and is NOT release-eligible (polish state 4)\n");
        }
        std::string perr;
        if (!amp::amp_provenance_finalize(tmp_out_path, prov, &perr)) {
            std::error_code ec;
            fs::remove(tmp_out_path, ec);
            fprintf(stderr, "ERROR: cannot record polish result in the output metadata (%s); deleted temporary output\n", perr.c_str());
            return 4;
        }
    } else {
        std::string perr;
        if (!amp::amp_provenance_finalize(tmp_out_path, final_prov, &perr)) {
            std::error_code ec;
            fs::remove(tmp_out_path, ec);
            fprintf(stderr, "ERROR: cannot record encode provenance in the output metadata (%s); deleted temporary output\n", perr.c_str());
            return 4;
        }
    }

    // 8. Live 64-Token Forward-Pass Smoke Verification BEFORE Atomic Rename!
    // Delete temporary output ONLY on verified corruption (NaN/Inf/degenerate PPL/KLD);
    // preserve output and warn if host VRAM/RAM cannot load the model for smoke testing.
    if (verify && smoke_toks > 0) {
        std::string serr;
        const uint64_t quant_bytes = (uint64_t) (meta_size + out_cursor);
        const SmokeStatus st = run_live_smoke_check(
            tmp_out_path, model_path, ple_path, quant_bytes, model_file_size, smoke_toks, smoke_gen, ngl, n_threads, cpu_only, serr);
        if (st == SmokeStatus::CORRUPT) {
            std::error_code ec;
            fs::remove(tmp_out_path, ec);
            fprintf(stderr, "ERROR: %s (deleted broken temporary output)\n", serr.c_str());
            return 4;
        }
        if (st == SmokeStatus::LOAD_FAILED) {
            if (amp::amp_step_verdict(true, false, allow_unverified) == amp::AMP_STEP_FAIL) {
                std::error_code ec_v;
                fs::remove(tmp_out_path, ec_v);
                fprintf(stderr, "ERROR: %s; the requested verification did not complete, so no GGUF is published. Pass --allow-unverified to publish it unverified, or --no-verify to skip the check\n", serr.c_str());
                return 4;
            }
            fprintf(stderr, "WARNING: --allow-unverified: %s; publishing '%s' UNVERIFIED (verify on target GPU)\n",
                    serr.c_str(), out_path.c_str());
        }
    }

    // the request is for the FINAL file: header, tensor directory, permutations, scales and padding included. Checked on the finished temporary
    // file BEFORE the report or the GGUF is published; a size that cannot be read fails closed. Never publish a larger file.
    if (target_bytes > 0) {
        std::error_code ec_sz;
        const uint64_t actual_bytes = (uint64_t) fs::file_size(tmp_out_path, ec_sz);
        if (ec_sz) {
            std::error_code ec_rm; fs::remove(tmp_out_path, ec_rm);
            fprintf(stderr, "ERROR: cannot read the size of the finished file '%s' (%s); not published (--target-bytes %llu cannot be verified)\n", tmp_out_path.c_str(), ec_sz.message().c_str(), (unsigned long long) target_bytes);
            return 4;
        }
        if (actual_bytes > target_bytes) {
            std::error_code ec_rm;
            fs::remove(tmp_out_path, ec_rm);
            fprintf(stderr, "ERROR: the finished file is %llu B, above --target-bytes %llu B (+%llu B); not published (the allocator's header/descriptor/permutation estimate was too small)\n",
                    (unsigned long long) actual_bytes, (unsigned long long) target_bytes, (unsigned long long) (actual_bytes - target_bytes));
            return 4;
        }
        printf("[llama-amp-quantize] final file %llu B <= --target-bytes %llu B (%.4f%% of it)\n", (unsigned long long) actual_bytes, (unsigned long long) target_bytes, 100.0 * (double) actual_bytes / (double) target_bytes);
    }

    // the report is validated and published BEFORE the GGUF is renamed into place and before any resume data is deleted,
    // so a failed report never leaves a production-looking GGUF without its audit record.
    if (m5_active) {
        // one row per expert matrix: 2 matrices per layer, E experts each
        uint64_t m5_rows_expected = 0;
        for (const auto & lp : m5_plan.layers) m5_rows_expected += 2u * (uint64_t) lp.n_expert;
        if (m5_rows_written != m5_rows_expected) {
            fprintf(stderr, "ERROR: [M5] report has %llu rows, expected %llu (2 matrices x experts x layers)\n",
                    (unsigned long long) m5_rows_written, (unsigned long long) m5_rows_expected);
            return 3;
        }
        if (m5_report.is_open()) {
            m5_report.close();
            if (!m5_report) { fprintf(stderr, "ERROR: writing --m5-report '%s' failed\n", m5_report_path.c_str()); return 3; }
            if (!amp::atomic_replace_file(m5_report_tmp, fs::path(m5_report_path))) { fprintf(stderr, "ERROR: could not publish --m5-report '%s'\n", m5_report_path.c_str()); return 3; }
            m5_report_tmp.clear();
        }
    }

    // [HESSDOWN] Verify expected-vs-applied coverage ledger and persist JSON record before publishing the GGUF.
    if (!hd_overlay.empty() && shard_worker_m == 0) {
        std::vector<std::pair<std::string, int32_t>> hd_missing;
        for (const auto & tgt : hd_expected) {
            if (!hd_applied.count(tgt) && !hd_skipped_hot_or_native.count(tgt)) {
                hd_missing.push_back(tgt);
            }
        }
        auto json_esc = [](const std::string & s) -> std::string {
            std::string o; o.reserve(s.size() + 4);
            for (unsigned char c : s) {
                if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back((char) c); }
                else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
                else o.push_back((char) c);
            }
            return o;
        };
        const fs::path ledger_p(out_path + ".hessdown_ledger.json");
        const fs::path ledger_tmp = amp::make_unique_tmp_path(ledger_p);
        {
            std::ofstream lf(ledger_tmp, std::ios::trunc);
            if (!lf) {
                std::error_code ec_hd; fs::remove(tmp_out_path, ec_hd);
                fprintf(stderr, "ERROR: cannot write HESSDOWN ledger '%s'\n", ledger_tmp.string().c_str());
                return 3;
            }
            auto write_pairs = [&](const char * key, const auto & cont, bool comma) {
                lf << "  \"" << key << "\": [";
                bool first = true;
                for (const auto & p : cont) {
                    if (!first) lf << ", ";
                    first = false;
                    lf << "{\"tensor\": \"" << json_esc(p.first) << "\", \"original_expert_id\": " << p.second << "}";
                }
                lf << "]" << (comma ? "," : "") << "\n";
            };
            lf << "{\n";
            lf << "  \"schema\": \"hessdown-coverage-ledger-v1\",\n";
            lf << "  \"output\": \"" << json_esc(out_path) << "\",\n";
            lf << "  \"expected_count\": " << hd_expected.size() << ",\n";
            lf << "  \"applied_count\": " << hd_applied.size() << ",\n";
            lf << "  \"skipped_hot_or_native_count\": " << hd_skipped_hot_or_native.size() << ",\n";
            lf << "  \"missing_count\": " << hd_missing.size() << ",\n";
            lf << "  \"allow_partial_hessdown\": " << (allow_partial_hessdown ? "true" : "false") << ",\n";
            lf << "  \"hess_down_allow_hot\": " << (hess_down_allow_hot ? "true" : "false") << ",\n";
            lf << "  \"count_mismatches\": " << hd_overlay.n_count_mismatches() << ",\n";
            write_pairs("applied", hd_applied, true);
            write_pairs("skipped_hot_or_native", hd_skipped_hot_or_native, true);
            write_pairs("missing", hd_missing, false);
            lf << "}\n";
            lf.flush();
            if (!lf.good()) {
                lf.close();
                std::error_code ec_hd; fs::remove(ledger_tmp, ec_hd); fs::remove(tmp_out_path, ec_hd);
                fprintf(stderr, "ERROR: failed flushing HESSDOWN ledger '%s'\n", ledger_tmp.string().c_str());
                return 3;
            }
        }
        if (!amp::atomic_replace_file(ledger_tmp, ledger_p)) {
            std::error_code ec_hd; fs::remove(ledger_tmp, ec_hd); fs::remove(tmp_out_path, ec_hd);
            fprintf(stderr, "ERROR: could not publish HESSDOWN ledger '%s'\n", ledger_p.string().c_str());
            return 3;
        }
        if (!hd_missing.empty()) {
            std::string sample;
            const size_t n_show = std::min<size_t>(hd_missing.size(), 8u);
            for (size_t i = 0; i < n_show; ++i) {
                if (i > 0) sample += ", ";
                sample += hd_missing[i].first + "[" + std::to_string(hd_missing[i].second) + "]";
            }
            if (!allow_partial_hessdown) {
                std::error_code ec_hd; fs::remove(tmp_out_path, ec_hd);
                fprintf(stderr, "ERROR: HESSDOWN coverage incomplete: %zu/%zu expected overlay target(s) were not applied (%zu skipped as hot/native, %zu missing: %s%s); no GGUF published (ledger: %s). Pass --allow-partial-hessdown to override\n",
                        hd_missing.size(), hd_expected.size(), hd_skipped_hot_or_native.size(), hd_missing.size(),
                        sample.c_str(), hd_missing.size() > n_show ? ", ..." : "", ledger_p.string().c_str());
                return 4;
            }
            fprintf(stderr, "WARNING: --allow-partial-hessdown: %zu/%zu expected HESSDOWN target(s) missing (%s%s); ledger written to %s\n",
                    hd_missing.size(), hd_expected.size(), sample.c_str(), hd_missing.size() > n_show ? ", ..." : "", ledger_p.string().c_str());
        }
    }

    if (!hilo_plans.empty()) {
        std::vector<amp::AmpHiloGgufTensor> hv;
        std::string verr;
        if (!amp::amp_hilo_validate_gguf(tmp_out_path, &hv, &verr) || hv.size() != hilo_plans.size()) {
            std::error_code ec; fs::remove(tmp_out_path, ec);
            fprintf(stderr, "ERROR: HiLo validation of the output failed (%zu/%zu splits): %s; no GGUF published\n",
                    hv.size(), hilo_plans.size(), verr.c_str());
            return 3;
        }
        printf("[llama-amp-quantize] HiLo: %zu row splits validated\n", hv.size());
    }

    // 9. Atomic Final Rename & Safe Cleanup (NEVER delete user's --work-dir or auto.ampcal unless --clean-cal!)
    std::string rerr;
    if (!amp::atomic_replace_file(tmp_out_path, out_path, &rerr)) {
        fprintf(stderr, "ERROR: failed renaming '%s' -> '%s': %s\n", tmp_out_path.c_str(), out_path.c_str(), rerr.c_str());
        return 5;
    }

    // Clean up managed shards while STILL holding work_lock to avoid unlock-then-unlink races.
    if (!keep_work && !shard_dir.empty()) {
        std::error_code ec;
        fs::remove_all(shard_dir, ec);
        if (clean_cal && !auto_cal_path.empty()) {
            fs::remove(auto_cal_path, ec);
            fs::remove(auto_cal_cfg_path, ec);
        }
    }
    work_lock.unlock();
    if (!keep_work && !shard_dir.empty()) {
        std::error_code ec;
        fs::remove(lock_path, ec);
        if (fs::exists(model_work_dir, ec) && fs::is_empty(model_work_dir, ec)) {
            fs::remove(model_work_dir, ec);
        }
        // Only remove top-level work_dir if WE created the default <out>.work AND it is completely empty!
        if (!user_supplied_work_dir && fs::exists(work_dir, ec) && fs::is_empty(work_dir, ec)) {
            fs::remove(work_dir, ec);
        }
    }

    if (m5_active) {
        // Printed only now: the buckets were really processed.
        printf("[llama-amp-quantize] [M5] ENGAGED: %llu tensors encoded fresh, %llu resumed from shards | expert matrices this run: native-copied=%llu nvfp4-exact=%llu nvfp4-inexact=%llu ai-encoded=%llu | report rows %llu%s%s\n",
               (unsigned long long) m5_tensors_fresh, (unsigned long long) m5_tensors_resumed, (unsigned long long) m5_rows_native,
               (unsigned long long) m5_rows_nv_exact, (unsigned long long) m5_rows_nv_inexact, (unsigned long long) m5_rows_ai,
               (unsigned long long) m5_rows_written, m5_report_path.empty() ? "" : " -> ", m5_report_path.c_str());
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    printf("[llama-amp-quantize] Hessian provenance of the weighted slices: measured=%llu shrunk(few samples)=%llu pooled(0 samples)=%llu isotropic(0 samples, unaligned)=%llu | unweighted=%llu\n",
           (unsigned long long) n_slice_prov[amp::AMP_PROV_MEASURED], (unsigned long long) n_slice_prov[amp::AMP_PROV_SHRUNK],
           (unsigned long long) n_slice_prov[amp::AMP_PROV_POOLED], (unsigned long long) n_slice_prov[amp::AMP_PROV_ISOTROPIC], (unsigned long long) n_slices_unwt);
    if (n_slice_prov[amp::AMP_PROV_POOLED] + n_slice_prov[amp::AMP_PROV_ISOTROPIC] > 0) {
        printf("[llama-amp-quantize] NOTE: %llu expert slice(s) had zero calibration samples; their \"Hessian\" is imputed (pooled / constant), not measured\n",
               (unsigned long long) (n_slice_prov[amp::AMP_PROV_POOLED] + n_slice_prov[amp::AMP_PROV_ISOTROPIC]));
    }
    if (!hd_overlay.empty()) {
        printf("[llama-amp-quantize] HESSDOWN: %llu ffn_down_exps slice(s) encoded with an overlay full Hessian (ledger: expected=%zu applied=%zu skipped_hot_or_native=%zu)",
               (unsigned long long) n_slices_hessdown, hd_expected.size(), hd_applied.size(), hd_skipped_hot_or_native.size());
        if (hd_overlay.n_count_mismatches() > 0) {
            printf(" (WARNING: %llu slice(s) had overlay/main raw routing count mismatches)", (unsigned long long) hd_overlay.n_count_mismatches());
        }
        printf("\n");
    }
    if (!verify) {
        fprintf(stderr, "[llama-amp-quantize] WARNING *** --no-verify: output '%s' is UNVERIFIED and NOT release-eligible ***\n", out_path.c_str());
    }
    if (final_prov.degraded_cal) {
        fprintf(stderr, "[llama-amp-quantize] WARNING *** --allow-degraded-cal: output '%s' used a DEGRADED calibration and is NOT release-eligible ***\n", out_path.c_str());
    }
    if (n_slices_unwt > 0 && allow_unwt) {
        fprintf(stderr, "[llama-amp-quantize] WARNING *** --allow-unweighted: %llu slice(s) were encoded WITHOUT a Hessian ***\n", (unsigned long long) n_slices_unwt);
    }
    if (log_tensor_timers) {
        printf("[llama-amp-quantize] Slice timers: wall=%.3fs plan=%.3fs encode=%.3fs verify=%.3fs\n",
               timer_totals.wall_sec, timer_totals.plan_sec, timer_totals.encode_sec, timer_totals.verify_sec);
    }
    if (!manifest_out_path.empty()) {
        auto json_esc = [](const std::string & s) -> std::string {
            std::string o; o.reserve(s.size() + 4);
            for (unsigned char c : s) {
                switch (c) {
                    case '\\': o += "\\\\"; break;
                    case '"':  o += "\\\""; break;
                    case '\n': o += "\\n";  break;
                    case '\r': o += "\\r";  break;
                    case '\t': o += "\\t";  break;
                    default:
                        if (c < 0x20u) {
                            char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", (unsigned) c); o += b;
                        } else {
                            o.push_back((char) c);
                        }
                }
            }
            return o;
        };
        auto hash_file_hex = [](const std::string & p) -> std::string {
            if (p.empty()) return std::string();
            std::array<uint8_t, 32> d{}; uint64_t sz = 0;
            return amp::fingerprint_file_sha256(p, d, sz) ? amp::Sha256::to_hex(d) : std::string();
        };
        const std::string timestamp_end_utc = utc_now_iso();
        const std::string commit_str = (LLAMA_COMMIT && LLAMA_COMMIT[0]) ? LLAMA_COMMIT : "unknown";
        const std::string cal_hex    = have_cal ? amp::Sha256::to_hex(cal_reader.meta_toc_sha256()) : std::string();
        const std::string plan_hex   = hash_file_hex(plan_file_path);
        const std::string m5_hex     = hash_file_hex(m5_plan_path);
        const std::string yaqa_hex   = have_yaqa ? amp::Sha256::to_hex(yaqa_reader.toc_sha256()) : std::string();
        const std::string pol_hex    = (enable_kl_pol && !polish_calib_file.empty()) ? hash_file_hex(polish_calib_file) : std::string();
        std::error_code ec_out;
        const uint64_t final_out_bytes = (uint64_t) fs::file_size(out_path, ec_out);
        const double avg_sqnr_db   = (verify_slices_total > 0) ? (run_sum_sqnr / (double) verify_slices_total) : 0.0;
        const double avg_w_sqnr_db = (weighted_verify_slices > 0) ? (run_sum_w_sqnr / (double) weighted_verify_slices) : 0.0;
        std::ostringstream mj;
        mj.setf(std::ios::fixed);
        mj.precision(6);
        mj << "{\n"
           << "  \"schema\": \"amp-quant-manifest-v1\",\n"
           << "  \"timestamp_start_utc\": \"" << json_esc(timestamp_start_utc) << "\",\n"
           << "  \"timestamp_end_utc\": \"" << json_esc(timestamp_end_utc) << "\",\n"
           << "  \"elapsed_sec\": " << elapsed << ",\n"
           << "  \"commit\": \"" << json_esc(commit_str) << "\",\n"
           << "  \"arch\": \"" << json_esc(arch) << "\",\n"
           << "  \"quality\": \"" << json_esc(quality_str) << "\",\n"
           << "  \"draft_encode\": " << (draft_encode ? "true" : "false") << ",\n"
           << "  \"degraded_cal\": " << (final_prov.degraded_cal ? "true" : "false") << ",\n"
           << "  \"unverified\": " << (!verify ? "true" : "false") << ",\n"
           << "  \"allow_unweighted\": " << (allow_unwt ? "true" : "false") << ",\n"
           << "  \"tmask\": " << (tmask ? "true" : "false") << ",\n"
           << "  \"inputs\": {\n"
           << "    \"model_path\": \"" << json_esc(model_path) << "\",\n"
           << "    \"model_sha256\": \"" << amp::Sha256::to_hex(model_sha) << "\",\n"
           << "    \"model_bytes\": " << (unsigned long long) model_file_size << ",\n"
           << "    \"ple_path\": \"" << json_esc(ple_path) << "\",\n"
           << "    \"ple_sha256\": \"" << (ple_path.empty() ? "" : amp::Sha256::to_hex(ple_sha)) << "\",\n"
           << "    \"cal_path\": \"" << json_esc(cal_path) << "\",\n"
           << "    \"cal_sha256\": \"" << cal_hex << "\",\n"
           << "    \"plan_path\": \"" << json_esc(plan_file_path) << "\",\n"
           << "    \"plan_sha256\": \"" << plan_hex << "\",\n"
           << "    \"m5_plan_path\": \"" << json_esc(m5_plan_path) << "\",\n"
           << "    \"m5_plan_sha256\": \"" << m5_hex << "\",\n"
           << "    \"yaqa_path\": \"" << json_esc(yaqa_path) << "\",\n"
           << "    \"yaqa_sha256\": \"" << yaqa_hex << "\",\n"
           << "    \"polish_calib_path\": \"" << json_esc(polish_calib_file) << "\",\n"
           << "    \"polish_sha256\": \"" << pol_hex << "\",\n"
           << "    \"hess_down_full_count\": " << hess_down_full_paths.size() << "\n"
           << "  },\n"
           << "  \"output\": {\n"
           << "    \"path\": \"" << json_esc(out_path) << "\",\n"
           << "    \"bytes\": " << (unsigned long long) (ec_out ? (meta_size + out_cursor) : final_out_bytes) << ",\n"
           << "    \"target_bytes\": " << (unsigned long long) target_bytes << ",\n"
           << "    \"encoded_tensors\": " << n_encoded << ",\n"
           << "    \"resumed_tensors\": " << n_resumed << ",\n"
           << "    \"copied_tensors\": " << n_copied << ",\n"
           << "    \"reused_from_gguf\": " << n_reused_gguf << ",\n"
           << "    \"spliced_from_gguf\": " << n_reused_gguf << ",\n"
           << "    \"encoded_fresh\": " << n_encoded << ",\n"
           << "    \"bytes_by_type\": {";
        std::vector<std::pair<std::string, uint64_t>> sorted_bt;
        sorted_bt.reserve(bytes_by_type.size());
        for (const auto & kv : bytes_by_type) sorted_bt.emplace_back(ggml_type_name(kv.first), kv.second);
        std::sort(sorted_bt.begin(), sorted_bt.end());
        for (size_t i = 0; i < sorted_bt.size(); ++i) {
            if (i > 0) mj << ", ";
            mj << "\"" << json_esc(sorted_bt[i].first) << "\": " << (unsigned long long) sorted_bt[i].second;
        }
        mj << "}\n"
           << "  },\n"
           << "  \"damping\": {\n"
           << "    \"damp_floor\": " << damp_floor << ",\n"
           << "    \"damp_floor_explicit\": " << (has_damp_floor ? "true" : "false") << ",\n"
           << "    \"moe_rare_damp\": " << (moe_rare_damp ? "true" : "false") << ",\n"
           << "    \"yaqa_damp_out\": " << yaqa_damp_out << ",\n"
           << "    \"dense_slices\": " << (unsigned long long) damp_tel.dense_slices << ",\n"
           << "    \"dense_rung0\": " << (unsigned long long) damp_tel.dense_rung0 << ",\n"
           << "    \"dense_escalated\": " << (unsigned long long) damp_tel.dense_escalated << ",\n"
           << "    \"dense_max_rung\": " << damp_tel.dense_max_rung << ",\n"
           << "    \"moe_slices\": " << (unsigned long long) damp_tel.moe_slices << ",\n"
           << "    \"moe_rung0\": " << (unsigned long long) damp_tel.moe_rung0 << ",\n"
           << "    \"moe_escalated\": " << (unsigned long long) damp_tel.moe_escalated << ",\n"
           << "    \"moe_rare_adapted\": " << (unsigned long long) damp_tel.moe_rare_adapted << ",\n"
           << "    \"moe_rare_escalated\": " << (unsigned long long) damp_tel.moe_rare_escalated << ",\n"
           << "    \"moe_max_rung\": " << damp_tel.moe_max_rung << "\n"
           << "  },\n"
           << "  \"verify\": {\n"
           << "    \"enabled\": " << (verify ? "true" : "false") << ",\n"
           << "    \"weighted_h_diag_enabled\": true,\n"
           << "    \"tiny_row_norm_eps\": 1e-7,\n"
           << "    \"unwt_cos_floor\": 0.90,\n"
           << "    \"slices_verified\": " << (unsigned long long) verify_slices_total << ",\n"
           << "    \"avg_sqnr_db\": " << avg_sqnr_db << ",\n"
           << "    \"min_cos\": " << (verify_slices_total > 0 ? run_min_cos_all : 0.0) << ",\n"
           << "    \"weighted_slices\": " << (unsigned long long) weighted_verify_slices << ",\n"
           << "    \"avg_w_sqnr_db\": " << avg_w_sqnr_db << ",\n"
           << "    \"min_w_cos\": " << (weighted_verify_slices > 0 ? run_min_w_cos_all : 0.0) << ",\n"
           << "    \"slices_full_h\": " << (unsigned long long) n_slices_full_h << ",\n"
           << "    \"slices_diag_h\": " << (unsigned long long) n_slices_diag_h << ",\n"
           << "    \"slices_unwt\": " << (unsigned long long) n_slices_unwt << ",\n"
           << "    \"slices_hessdown\": " << (unsigned long long) n_slices_hessdown << "\n"
           << "  },\n"
           << "  \"timers\": {\n"
           << "    \"per_tensor_log_enabled\": " << (log_tensor_timers ? "true" : "false") << ",\n"
           << "    \"wall_sec\": " << timer_totals.wall_sec << ",\n"
           << "    \"plan_sec\": " << timer_totals.plan_sec << ",\n"
           << "    \"encode_sec\": " << timer_totals.encode_sec << ",\n"
           << "    \"verify_sec\": " << timer_totals.verify_sec << "\n"
           << "  }\n"
           << "}\n";
        const fs::path man_p(manifest_out_path);
        const fs::path man_tmp = amp::make_unique_tmp_path(man_p);
        std::ofstream mf(man_tmp, std::ios::trunc);
        mf << mj.str();
        mf.flush();
        const bool m_ok = mf.good();
        mf.close();
        if (!m_ok || !amp::atomic_replace_file(man_tmp, man_p)) {
            std::error_code ec_m; fs::remove(man_tmp, ec_m);
            fprintf(stderr, "ERROR: failed writing --manifest-out '%s'\n", manifest_out_path.c_str());
            return 5;
        }
        printf("[llama-amp-quantize] Manifest written -> %s\n", manifest_out_path.c_str());
    }
    printf("[llama-amp-quantize] DONE in %.1f s | encoded=%u resumed=%u copied=%u | spliced_from_gguf=%u encoded_fresh=%u | slices(fullH=%llu diagH=%llu unwt=%llu) | %.2f GiB -> %s\n",
           elapsed, n_encoded, n_resumed, n_copied, n_reused_gguf, n_encoded,
           (unsigned long long) n_slices_full_h, (unsigned long long) n_slices_diag_h, (unsigned long long) n_slices_unwt,
           (double) (meta_size + out_cursor) / (1024.0 * 1024.0 * 1024.0),
           out_path.c_str());
    return 0;
}
