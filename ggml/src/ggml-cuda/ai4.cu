// AI+ unit types (AITk_U) CUDA backend entry: reference and fast-path matmul dispatch.
#include "ai4-mm.cuh"
#include "../ggml-nano-mmid2.h"
#include "path-log.cuh"
#include "wstable.cuh"
#include "inksituq.cuh"
#include "ai4.cuh"
#include "inkpreq.cuh"
#include "prefill-glue.cuh"
#include "pf-wave1-cache.cuh"
#include "ai4-kern.cuh"
#include "ai4-ampere.cuh"
#include "ai4-prefill-v2.cuh"
#include "ai4-fuse.cuh"
#include "ai4-turbo.cuh"
#include "ai4-exp-turbo.cuh"
#include "ai4-decode-fast.cuh"
#include "ai4-qwen4-fast.cuh"
#include "ait2-fast-dense.cuh"
#include "q4fast-v10-moe.cuh"
#include "ai4-turbo-ids.cuh"
#include "ai4-swiglu-epi.cuh"
#include "ait5a16.cuh"
#include "ai5-coop128.cuh"
#include "ai5-verify-fast.cuh"
#include "magic2-v2.cuh"
#include "aif25-mmq.cuh"
#include "aif25v3.cuh"
#include "aif-async-mmv.cuh"
#include "aif-staged-gemm.cuh"
#include "../ggml-aif25.h"
#include "ggml-aif25v3.h"
#include "../ggml-aif175.h"
#include "rpb-knobs.h"
#include "quantize.cuh"
#include "moe-weighted-reduction.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "ai4-split-decl.inc" // BUILDFAST: gemm/mmv/ampere_mmv/mmvr(DIRECT=false) instances live in ai4-split-NN.cu
#include "ai4-u2-512-moe.cuh" // [B1] 3D MoE MUL_MAT_ID kernels for AIT{2,3,4}_U2_512

// ai4-coop128.cu (own TU): opt-in BN=128 cooperative AIT4_U prefill GEMM, GGML_CUDA_AI4_COOP128=1 (MoE expert tiles),
// GGML_CUDA_AI4_COOP128_DENSE=1 (dense MUL_MAT at the gemm<128> width)
namespace ai4_coop {
bool env_coop128_enabled();
bool env_coop128_dense_enabled();
void dispatch_coop128_ait4(
        const uint8_t * W, const int8_t * Xq, const float * Xs,
        float * Y, int64_t ldy, int M, int N, int K, int xsh, bool is_id,
        const ai4k::idmap & idm, int max_tiles, cudaStream_t stream);
} // namespace ai4_coop

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <array>
#include <atomic>
#include <mutex>
#include <cstring>
#include <vector>
#include <cstdio>
#include <map>
#include "split-waves.cuh"

// Kernel selection (read once per process), for A/B runs:
//   GGML_CUDA_AI4_REF=1        reference path: reconstruct to f32 + cuBLAS SGEMM
//   GGML_CUDA_AI4_REF_SLAB_MIB=n   cap in MiB of that f32 buffer (default 256). Rows are reconstructed and multiplied
//                             in slabs of a multiple of 16. 0 or negative: one slab, the whole matrix (the old buffer).
//   GGML_CUDA_AI4_REF_SLAB_ROWS=n  test only. Slab height in rows; a positive value overrides the MiB cap. Rounded
//                             down to a multiple of 16 (the storage unit). Not a runtime tuning knob.
//   GGML_CUDA_AI4_BN128_MIN=n  N at which the GEMM switches from 64- to 128-wide token tiles (default 512)
//   GGML_CUDA_AI_PARW=1       32-column GEMM tiles for row-scale rate-2/3/4 verify widths 9..32 (default off)
//   GGML_CUDA_AI4_MMV_STAGES=2|3|4  cp.async ring depth of the N <= 8 kernel (default 2: fastest of 2/3/4 at verify
//                             widths 5-8)
//   GGML_CUDA_AI4_MMV_XSMEM=1  N <= 8 kernel stages the activations in shared memory (first version, 3 stages) instead
//                             of reading them into registers
//   GGML_CUDA_AI4_MMV_WARPS=2|4|8   warps per block of the stages-2 register kernel (default 4)
//   GGML_CUDA_AI4_MMV_MINB=2|4|6|8  launch_bounds min blocks of that kernel (default 6).
//                             8 warps with min blocks 8 does not fit sm_86 and uses 4 and 6.
//                             Stages 3/4 and XSMEM ignore both and keep 4 warps.
//   GGML_CUDA_AI4_AMPERE_MMV=1   rate-4 width 9-32 family on sm_80/sm_86 for dense AIT4_U (default off; =0 also turns
//                             off the MUL_MAT_ID default below)
//   GGML_CUDA_AI4_AMPERE_MMV_ID=0  kill switch: AIT4_U MUL_MAT_ID (experts) at 9-32 tokens back to the grouped table path
//                             (default on, sm_80/sm_86; AIPLUSBENCH e2e gate, 4-user DSpark verify)
//   GGML_CUDA_AI4_AMPERE_MMV_MIN_N/MAX_N   inclusive per-card tuning range within 1-64 (defaults 9/32)
//   GGML_CUDA_AI4_AMPERE_GEMM    retired; keeps baseline prefill after measured regressions
//   GGML_CUDA_AI4_PREFILL_V2=1  experimental rate-4 decode-once dense prefill, N >= 512 (default off)
//   GGML_CUDA_AI23_MMVR=1    rate-2/3 decode with fixed stage offsets (default: on for dense U2 row-scale layouts, off for
//                            the others; GGML_CUDA_AI23_MMVR=0 is the kill switch for U2 too)
//   GGML_CUDA_AI23_MMVR_ID=1 rate-2/3 mmvr for expert stacks (MUL_MAT_ID) only (default: follows GGML_CUDA_AI23_MMVR)
//   GGML_CUDA_AI23_ID_REF=0  AIT2_U/AIT3_U MUL_MAT_ID run the device-routed IMMA kernels (default 1 = reference path)
//   GGML_CUDA_AI_ID_SKIP_ZERO=1  zero the outputs of skipped (out-of-stack) expert ids even without an expert bank
//                            (default: only when a model with hot-bank tensors is loaded)
//   GGML_CUDA_AI23_DIRECT=N  MUL_MAT_ID widths up to N (max 8) skip the routing helper (default 4 with
//                            GGML_CUDA_AI23_TUNED=1, else 0; lane measurement used 6)
//   GGML_CUDA_AI23_TUNED=1   select measured rate-2/3 decode and tile defaults (default off)
//   GGML_CUDA_AI23_MMVR_STAGES=4|8  deeper dense fixed-K four-warp weight prefetch (default 2)
//   GGML_CUDA_AI23_MIXED_STAGES=2|4|8  hot-route weight prefetch depth of the banked mixed MoE GEMV (default 4)
//   GGML_CUDA_AI23_MMVR_UNROLL=1|2|4|8  dense fixed-K loop unroll (tuned 8 at long K, 4 otherwise)
//   GGML_CUDA_AI23_MMVR_SINGLE_N=1  omit unused odd-column accumulators for dense N=1 (default off)
//   GGML_CUDA_AI23_MMVR_SINGLE_ID=1  omit unused odd-column accumulators for direct experts (default off)
//   GGML_CUDA_AI23_SMALL_SPLIT=2|4  split small-width fixed-K dense products (default off)
//   GGML_CUDA_AI23_FUSED_X=1  quantize activations inside direct one-token expert blocks (default off)
//   GGML_CUDA_AI23_DIRECT=1..8  skip expert grouping through this token width in MMVR (default off)
//   GGML_CUDA_AI23_ID_BN=32|64|128  override rate-2/3 routed prompt GEMM tile width (default automatic)
//   GGML_CUDA_AI23_ID_BN64_MAXR=R  automatic tiles: use the 64-route tile when routes < R x experts (default 64, 0 = off)
//   GGML_CUDA_AI23_ID_STAGES=2|3  routed rate-2/3 prompt staging depth (default 3)
//   GGML_CUDA_AI23_ID_SLABS=4|8  routed rate-2/3 prompt row slabs per block (default 8)
//   GGML_CUDA_AI23_ID_THREADS=256  smaller routed prompt helper for <=1024 experts (default 1024)
//   GGML_CUDA_AI23_ID_TIGHT_GRID=1  bound routed prompt tiles after each active expert's first pair (default off)
//   GGML_CUDA_AI23_ID_ROUTE_AGG=1  combine routed prompt counter updates within each warp (default off)
//   GGML_CUDA_AI23_ID_FIXED_LOAD=1  unroll fixed-size routed prompt staging copies (default off)
//   GGML_CUDA_AI23_ID_ZERO=1  zero skipped prompt columns in the routing helper (default off)
//   GGML_CUDA_AI23_DENSE_TILE=1..29  dense shared-activation tile controls for 9..64 tokens (default off)
//                             22/23 swap quantized activation halves to avoid LDS64 bank conflicts
//   GGML_CUDA_AI23_XPERM=1  vector activation loads for whole-row dense rate-2 kernels (default off)
//   GGML_CUDA_AI23_RESOURCE=1   print CUDA kernel resource and occupancy queries once (diagnostics only)
//   GGML_CUDA_AI23_SPLIT_K=2|4|8|16  split dense K chunks into partial tiles for 9..64 tokens (default off)
//   GGML_CUDA_AI23_NARROW_WARPS=2|4|8  override narrow dense K parallelism (default automatic)
//   GGML_CUDA_AI23_NARROW=1|2|3   one-slab dense tiles for 9..64 tokens at rates 2 and 3 (default off)
//                             2 fixes K/loop slots; 3 also uses whole-row rate-2 decode
//   GGML_CUDA_AI5_REF=1        AIT5_U takes the rate-k reference path (reconstruct + SGEMM) instead of its rate-5 IMMA
//                             kernels (an A/B check of those kernels)
//   GGML_CUDA_AI23_FAST=1      rates 2 and 3 run their IMMA kernels (default: rate-k reference path)
//   GGML_CUDA_AI5_MIDT_SPLIT=1|n|-1  AIT5_U dense GEMM at 9..64 tokens on Ampere: token tile 16/32/64 that just covers N,
//                             and K split over blockIdx.z with fixed-order fp32 partials (default 1 = on; 0 = off)
//                             1 = splits from the SM count, n >= 2 = n splits (both clamped to [1, min(8, K/512)]),
//                             -1 = token tile only (no split)
//   GGML_CUDA_AI4_MMV_CG=1     FEWPORT port 2 (default 0 = off): dense 9..24 tokens of the unit layouts (not AIT2P_U, not the *_U2_512 types), H256
//                             activations, default dense policy: the mmv kernel with 2 or 3 column groups of 8 tokens
//                             (ai4k::mmv_cg), instead of the gemm / AI5 MIDT launch. fp32 sum order differs, no atomics.
//                             GGML_CUDA_AI4_MMV_CG_MINB=2|4 (default 4) sets its launch_bounds min blocks.
//   GGML_CUDA_AI4_MIDT_U=1     FEWPORT port 3 (default 0 = off): dense 9..24 tokens of AIT4_U, AIT4_U2, AIT2_U, AIT3_U (H256,
//                             default dense policy) take the AI5 MIDT launch (token tile 16/32 + K split over blockIdx.z +
//                             split_k_reduce in split order) instead of the 64-token tile. Port 2 wins when both are on.
static int ai4_env_int(const char * name, const char * /*unused*/, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

// [OPT9] AI+ drop-in fusions and an Ampere auto policy. Every switch is off by default; unset, each knob below returns
// the value it had before (legacy default), so dispatch, numerics and allocations are unchanged.
//   GGML_CUDA_AI_AUTO=1            measured Ampere defaults: GGML_CUDA_AI4_AMPERE_MMV (dense 9..32), GGML_CUDA_AI4_PREFILL_V2
//                                  (M*K <= 512 Mi), GGML_CUDA_AI23_TUNED=1, GGML_CUDA_AI23_ID_REF=0, GGML_CUDA_AI23_FAST=1
//                                  (also over GGML_CUDA_AIKERN=0) and the three switches below; an explicit env var of any
//                                  of these still wins. Taken only when every CUDA device is Ampere (sm_80..sm_87); on any
//                                  other device it logs and stays off
//   GGML_CUDA_AI_FUSE_ACT=1        RMS_NORM+MUL and GLU also write their AI+ consumer's int8 activation (ai_prep_cache) at
//                                  N <= 32 rows; the f32 output is always written too, so a consumer that misses still reads it
//   GGML_CUDA_AI_FUSE_GLU=1        dense AI+ gate + up + GLU in one launch at N <= 32 (with FUSE_ACT: also the down's activation)
//   GGML_CUDA_AI_MMV_GROUP_SPEC=1  the INKDENSE grouped mmv also at 9..32 tokens, all 11 AI+ unit layouts
bool ggml_cuda_ai_auto_enabled() {
    static const bool v = [] {
        if (ai4_env_int("GGML_CUDA_AI_AUTO", nullptr, 0) == 0) {
            return false;
        }
        const auto & info = ggml_cuda_info();
        for (int d = 0; d < info.device_count; ++d) {
            const int cc = info.devices[d].cc;
            if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                GGML_LOG_INFO("[ai4-auto] GGML_CUDA_AI_AUTO=1 ignored: device %d (cc %d) is not Ampere\n", d, cc);
                return false;
            }
        }
        return true;
    }();
    // [ENGAGEPATH] the first call can come from a fit probe, whose log guard mutes INFO: say it once per log epoch
    static std::atomic<int> logged{-1};
    if (v && ggml_log_once(logged)) {
        GGML_LOG_INFO("[ai4-auto] GGML_CUDA_AI_AUTO=1: Ampere AI+ auto defaults on (explicit per-flag env vars win)\n");
    }
    return v;
}
static bool ai4_env_auto_bool(const char * name, bool auto_val, bool legacy_def) {
    const char * e = getenv(name);
    if (e != nullptr) {
        return atoi(e) != 0;
    }
    return ggml_cuda_ai_auto_enabled() ? auto_val : legacy_def;
}
bool ggml_cuda_ai_fuse_act_enabled() {
    static const bool v = ai4_env_auto_bool("GGML_CUDA_AI_FUSE_ACT", true, false);
    return v;
}
bool ggml_cuda_ai_fuse_glu_enabled() {
    static const bool v = ai4_env_auto_bool("GGML_CUDA_AI_FUSE_GLU", true, false);
    return v;
}
bool ggml_cuda_ai_mmv_group_spec_enabled() {
    static const bool v = ai4_env_auto_bool("GGML_CUDA_AI_MMV_GROUP_SPEC", true, false);
    return v;
}

// fork: routed AI+ unit kernels; set GGML_CUDA_AIKERN=0 for the prior path.
static bool ai4_aikern() {
    static const bool v = ai4_env_int("GGML_CUDA_AIKERN", nullptr, 1) != 0;
    return v;
}
static bool ai4_ai23_tuned() {
    static const bool v = ai4_env_auto_bool("GGML_CUDA_AI23_TUNED", true, false);
    return v;
}
static bool ai4_ref() {
    static const bool v = ai4_env_int("GGML_CUDA_AI4_REF", nullptr, 0) != 0;
    return v;
}
static bool ai4_parw(int n) {
    static const bool v = ai4_env_int("GGML_CUDA_AI_PARW", nullptr, 0) == 1;
    return v && n > 8 && n <= 32;
}
// [UNLOCK1] engage lines for opt-in routes that had none: printed where the route is taken (not at the flag read),
// once per log epoch so a fit probe that muted INFO does not use them up
static void ai4_parw_engaged(bool moe, int n, int M, int K) {
    static std::atomic<int> logged[2] = {{-1}, {-1}};   // one guard per site, so the dense line cannot use up the MoE one
    if (ggml_log_once(logged[moe ? 1 : 0])) {
        const char * where = moe ? "MoE ID" : "dense";
        GGML_LOG_INFO("[PARW] engaged: 32-column AI+ GEMM tile (%s), width %d, M=%d K=%d\n", where, n, M, K);
    }
}
static void ai4_id_shape_engaged(int s4, int bn, int M, int K) {
    static std::atomic<int> logged{-1};
    if (ggml_log_once(logged)) {
        GGML_LOG_INFO("[AI4_ID_SHAPE] engaged: AIT4_U expert prefill shape %d (%s), BN=%d M=%d K=%d\n", s4,
                      s4 == 1 ? "slabs4" : s4 == 2 ? "stages2" : "slabs4+stages2", bn, M, K);
    }
}
static bool ai4_ampere_mmv(int n) {
    static const bool v = ai4_env_auto_bool("GGML_CUDA_AI4_AMPERE_MMV", true, false);
    static const rpb_ai4_ampere_range range = [] {
        const auto r = rpb_ai4_ampere_resolve(getenv("GGML_CUDA_AI4_AMPERE_MMV_MIN_N"), getenv("GGML_CUDA_AI4_AMPERE_MMV_MAX_N"));
        if (r.rejected) {
            GGML_LOG_WARN("invalid GGML_CUDA_AI4_AMPERE_MMV_MIN_N/MAX_N; using 9/32 (expected 1 <= min <= max <= 64)\n");
        }
        return r;
    }();
    return v && range.contains(n);
}
// MUL_MAT_ID (experts): default on in the same 9..32 range; GGML_CUDA_AI4_AMPERE_MMV_ID=0, or an explicit
// GGML_CUDA_AI4_AMPERE_MMV=0, restores the grouped table path
static bool ai4_ampere_mmv_id(int n) {
    static const bool v = ai4_env_int("GGML_CUDA_AI4_AMPERE_MMV_ID", nullptr, 1) != 0 &&
                          ai4_env_int("GGML_CUDA_AI4_AMPERE_MMV", nullptr, 1) != 0;
    static const rpb_ai4_ampere_range range =
        rpb_ai4_ampere_resolve(getenv("GGML_CUDA_AI4_AMPERE_MMV_MIN_N"), getenv("GGML_CUDA_AI4_AMPERE_MMV_MAX_N"));
    return v && range.contains(n);
}
// [OPT9] under GGML_CUDA_AI_AUTO=1 (no explicit env) only where the decoded weight buffer stays <= 512 MiB
static bool ai4_prefill_v2(int64_t M, int64_t K) {
    static const char * e = getenv("GGML_CUDA_AI4_PREFILL_V2");
    if (e != nullptr) {
        static const bool v = atoi(e) != 0;
        return v;
    }
    return ggml_cuda_ai_auto_enabled() && M*K <= ((int64_t) 512 << 20);
}
static int ai4_ampere_sms(const ggml_backend_cuda_context & ctx) {
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    return (dev.cc == 800 || dev.cc == 860) && ampere_mma_available(dev.cc) ? dev.nsm : 0;
}
// Keep explicit development controls exact. Automatic choices share one resolver so the
// activation scratch layout and its consumer always agree.
struct ai23_dense_policy {
    int tile;
    int narrow;
    int splits;
};
// [WREAD08] GGML_CUDA_AI23_DENSE: the measured rate-2/3 dense policy below (narrow / tile / split at 9..64 rows, K = 5120
// or 17408) on its own, without the rest of GGML_CUDA_AI23_TUNED (N <= 8 MMVR config and unroll, MoE routing).
// Opt-in: =1 turns it on, =0 turns it off (also under GGML_CUDA_AI23_TUNED=1). Unset = follow GGML_CUDA_AI23_TUNED
// (the base rule, off by default). On a Taichi 3090 AIT2_U2 M = 17408 K = 5120 goes 130 -> 72 us at 9 rows and
// 139 -> 95 us at 32 rows. Different kernels sum in a different order: rounding-level, not bitwise, against the
// release launch.
static bool ai4_ai23_tuned();
static bool ai23_dense_on() {
    static const bool v = getenv("GGML_CUDA_AI23_DENSE") ? ai4_env_int("GGML_CUDA_AI23_DENSE", nullptr, 0) != 0
                                                         : ai4_ai23_tuned();
    return v;
}
static ai23_dense_policy ai23_dense_config(int M, int N, int K, int sms, int rate) {
    static const int tile = ai4_env_int("GGML_CUDA_AI23_DENSE_TILE", nullptr, 0);
    static const int narrow = ai4_env_int("GGML_CUDA_AI23_NARROW", nullptr, 0);
    static const int splits = ai4_env_int("GGML_CUDA_AI23_SPLIT_K", nullptr, 0);
    static const bool explicit_wide = getenv("GGML_CUDA_AI23_DENSE_TILE") ||
                                      getenv("GGML_CUDA_AI23_NARROW") ||
                                      getenv("GGML_CUDA_AI23_SPLIT_K");
    ai23_dense_policy p{tile, narrow, splits};
    if (!ai23_dense_on() || explicit_wide || !sms || (rate != 2 && rate != 3) ||
            N <= 8 || N > 64 || (K != 5120 && K != 17408)) {
        return p;
    }
    // Eight-slab fixed-copy tiles cover 128 rows. The longest reduction needs
    // additional K blocks; small short-K grids use one-slab decode through BN32.
    const int blocks = (M + 127)/128;
    p.tile = 24;
    if (N > 32 || K == 17408) {
        if (4*blocks < 3*sms) p.splits = 4;
    } else if (N <= 16 || 4*blocks < 3*sms) {
        p.tile = 0;
        p.narrow = 2;
        if (N <= 16 && rate == 3 && 4*blocks >= 3*sms) {
            p.tile = 28;
            p.narrow = 0;
        }
    }
    return p;
}
static int ai4_ampere_bn(int N) {
    return N <= 8 ? 8 : N <= 16 ? 16 : N <= 32 ? 32 : 64;
}

// Only whole-row dense kernels consume the permuted activation scratch.
template <int BN, int STAGES = 3, int NTB = 4, int LAY = ai4k::LAY_AIT4_U, int XSH = 1, bool ID = false, int N_WARPS = 1, int M_SLABS = ai4k::GEMM_SLABS, bool PREDECODED = false, int MINB = 1, bool STREAM_A = false, bool J_MAJOR = false, bool X8 = false, bool WHOLE = false, bool SPLIT = false, bool SWAP8 = false, bool FIXED_LOAD = false, bool XOR_X = false>
static void ai23_launch_gemm(const uint8_t * W, const int8_t * Xq, const float * Xs, float * Y, int64_t ldy,
                             int M, int N, int K, cudaStream_t stream, const ai4k::idmap & idm = ai4k::idmap{}, int max_experts = 0,
                             const int8_t * decoded_weights = nullptr, int split_k = 1) {
    if constexpr (WHOLE && !ID) {
        if (ai4_env_int("GGML_CUDA_AI23_XPERM", nullptr, 0)) {
            ai4k::launch_gemm<BN, STAGES, NTB, LAY, XSH, ID, N_WARPS, M_SLABS, PREDECODED, MINB, STREAM_A, J_MAJOR, X8, WHOLE, SPLIT, SWAP8, FIXED_LOAD, true, XOR_X>(W, Xq, Xs, Y, ldy, M, N, K, stream, idm, max_experts, decoded_weights, split_k);
            return;
        }
    }
    ai4k::launch_gemm<BN, STAGES, NTB, LAY, XSH, ID, N_WARPS, M_SLABS, PREDECODED, MINB, STREAM_A, J_MAJOR, X8, WHOLE, SPLIT, SWAP8, FIXED_LOAD, false, XOR_X>(W, Xq, Xs, Y, ldy, M, N, K, stream, idm, max_experts, decoded_weights, split_k);
}

template <int BN, int LAY, int XSH, bool ID, int WARPS, int KT>
static void ai23_launch_narrow_kt(const uint8_t * W, const int8_t * q, const float * s, float * Y,
                                 int M, int N, int K, cudaStream_t stream, const ai4k::idmap & idm, int max_tiles, bool perm) {
    if constexpr (ai4k::lay_rate<LAY>() == 2) {
        if (perm) {
            if constexpr (!ID) {
                if (ai4_env_int("GGML_CUDA_AI23_XPERM", nullptr, 0)) {
                    ai4k::launch_ampere_mmv<BN, LAY, XSH, ID, WARPS, KT, true, true>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
                    return;
                }
            }
            ai4k::launch_ampere_mmv<BN, LAY, XSH, ID, WARPS, KT, true>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
            return;
        }
    }
    ai4k::launch_ampere_mmv<BN, LAY, XSH, ID, WARPS, KT>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
}

template <int BN, int LAY, int XSH, bool ID, int WARPS>
static void ai4_launch_ampere_w(const uint8_t * W, const int8_t * q, const float * s, float * Y,
                               int M, int N, int K, cudaStream_t stream, const ai4k::idmap & idm, int max_tiles, int narrow) {
    if constexpr (ai4k::lay_rate<LAY>() == 2 || ai4k::lay_rate<LAY>() == 3) {
        if (narrow >= 2 && K == 5120) {
            ai23_launch_narrow_kt<BN, LAY, XSH, ID, WARPS, 5120>(W, q, s, Y, M, N, K, stream, idm, max_tiles, narrow >= 3);
            return;
        }
        if (narrow >= 2 && K == 17408) {
            ai23_launch_narrow_kt<BN, LAY, XSH, ID, WARPS, 17408>(W, q, s, Y, M, N, K, stream, idm, max_tiles, narrow >= 3);
            return;
        }
    }
    ai4k::launch_ampere_mmv<BN, LAY, XSH, ID, WARPS>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
}

template <int BN, int LAY, int XSH, bool ID>
static void ai4_launch_ampere_mmv(const uint8_t * W, const int8_t * q, const float * s, float * Y,
                                  int M, int N, int K, int sms, cudaStream_t stream,
                                  const ai4k::idmap & idm, int max_tiles) {
    const int narrow = ID ? ai4_env_int("GGML_CUDA_AI23_NARROW", nullptr, 0) :
                            ai23_dense_config(M, N, K, sms, ai4k::lay_rate<LAY>()).narrow;
    if constexpr (ai4k::lay_rate<LAY>() == 2 || ai4k::lay_rate<LAY>() == 3) {
        static const int warps = ai4_env_int("GGML_CUDA_AI23_NARROW_WARPS", nullptr, 0);
        if (warps == 8) {
            ai4_launch_ampere_w<BN, LAY, XSH, ID, 8>(W, q, s, Y, M, N, K, stream, idm, max_tiles, narrow);
            return;
        }
        if (warps == 4) {
            ai4_launch_ampere_w<BN, LAY, XSH, ID, 4>(W, q, s, Y, M, N, K, stream, idm, max_tiles, narrow);
            return;
        }
        if (warps == 2) {
            ai4_launch_ampere_w<BN, LAY, XSH, ID, 2>(W, q, s, Y, M, N, K, stream, idm, max_tiles, narrow);
            return;
        }
    }
    if (sms >= 80 && BN == 8 && K >= 1024) {
        ai4_launch_ampere_w<BN, LAY, XSH, ID, 8>(W, q, s, Y, M, N, K, stream, idm, max_tiles, narrow);
    } else if (sms > 28 && BN <= 32) {
        ai4_launch_ampere_w<BN, LAY, XSH, ID, 4>(W, q, s, Y, M, N, K, stream, idm, max_tiles, narrow);
    } else {
        ai4_launch_ampere_w<BN, LAY, XSH, ID, 2>(W, q, s, Y, M, N, K, stream, idm, max_tiles, narrow);
    }
}

template <int LAY, int XSH, bool ID>
static void ai4_ampere_width(const uint8_t * W, const int8_t * q, const float * s, float * Y,
                             int M, int N, int K, int bn, int sms, cudaStream_t stream,
                             const ai4k::idmap & idm = ai4k::idmap{}, int max_tiles = 1) {
    switch (bn) {
        case 8:  ai4_launch_ampere_mmv<8,  LAY, XSH, ID>(W, q, s, Y, M, N, K, sms, stream, idm, max_tiles); break;
        case 16: ai4_launch_ampere_mmv<16, LAY, XSH, ID>(W, q, s, Y, M, N, K, sms, stream, idm, max_tiles); break;
        case 32: ai4_launch_ampere_mmv<32, LAY, XSH, ID>(W, q, s, Y, M, N, K, sms, stream, idm, max_tiles); break;
        default: ai4_launch_ampere_mmv<64, LAY, XSH, ID>(W, q, s, Y, M, N, K, sms, stream, idm, max_tiles); break;
    }
}

// AI+ Turbo v3 gemm_s8_lowreg (ID=true: 128 regs, 2 CTAs/SM, bitwise = rc ai23 ID GEMM) for AIT4_U & AIT3_U expert prefill,
// GGML_CUDA_AI4_LOWREG_ID_MIN_N (64) <= n_tok <= GGML_CUDA_AI4_LOWREG_ID_MAX_N (1024). Kill switches: GGML_CUDA_AI4_LOWREG_ID=0 (all),
// GGML_CUDA_AI3_LOWREG_ID=0 (AIT3_U only). Needs 64-route tiles (forces bn 64).
static bool ai4_lowreg_id(int n_tok) {
    static const bool v = ai4_env_int("GGML_CUDA_AI4_LOWREG_ID", nullptr, 1) != 0;
    static const int mn = ai4_env_int("GGML_CUDA_AI4_LOWREG_ID_MIN_N", nullptr, 64);
    // in-graph Taichi 3090 (tail_skip on), Inkling gate_up+down per visit: N=512 1481.8 -> 1057.6 us (-28.6%),
    // N=2048 2874.0 -> 2845.2 (-1.0%), N=4096 5325.1 -> 5505.3 (+3.4%); end-to-end 3090 Ti ub 2048 = tie (+0.2% / -0.3%),
    // ub 1024 +1.13%: cap 1024 (never slower by default; UBDEFAULT Inkling ceiling is 1024)
    static const int mx = ai4_env_int("GGML_CUDA_AI4_LOWREG_ID_MAX_N", nullptr, 1024);
    return v && n_tok >= mn && n_tok <= mx;
}
// Opt-in AIT5_U expert prefill lowreg, GGML_CUDA_AI5_LOWREG_ID=1 (default 0); same int sums and order as the AIT5_U gemm<64> ID
static std::atomic<uint64_t> g_ai5_lowreg_id_fires{0};
static bool ai5_lowreg_id(int n_tok) {
    static const bool v = ai4_env_int("GGML_CUDA_AI5_LOWREG_ID", nullptr, 0) != 0;
    static const int mn = ai4_env_int("GGML_CUDA_AI5_LOWREG_ID_MIN_N", nullptr, 64);
    static const int mx = ai4_env_int("GGML_CUDA_AI5_LOWREG_ID_MAX_N", nullptr, 1024);
    return v && n_tok >= mn && n_tok <= mx;
}
extern "C" {
GGML_BACKEND_API uint64_t ggml_cuda_ai5_lowreg_id_fire_count(void);
GGML_BACKEND_API void     ggml_cuda_ai5_lowreg_id_reset_fire_count(void);
}
uint64_t ggml_cuda_ai5_lowreg_id_fire_count(void) {
    return g_ai5_lowreg_id_fires.load(std::memory_order_relaxed);
}
void ggml_cuda_ai5_lowreg_id_reset_fire_count(void) {
    g_ai5_lowreg_id_fires.store(0, std::memory_order_relaxed);
}
// Opt-in AIT3_U expert prefill lowreg, GGML_CUDA_AI3_LOWREG_ID=1 (default 0); follows the AIT4_U lowreg token range
static bool ai3_lowreg_id(int n_tok) {
    static const bool v = ai4_env_int("GGML_CUDA_AI3_LOWREG_ID", nullptr, 0) != 0;
    return v && ai4_lowreg_id(n_tok);
}
static int ai4_bn128_min() {
    static const int v = ai4_env_int("GGML_CUDA_AI4_BN128_MIN", nullptr, 512);
    return v;
}
static int ai4_mmv_stages() {
    static const int v = ai4_env_int("GGML_CUDA_AI4_MMV_STAGES", nullptr, 2);
    return v;
}
static bool ai4_mmv_xsmem() {
    static const bool v = ai4_env_int("GGML_CUDA_AI4_MMV_XSMEM", nullptr, 0) != 0;
    return v;
}

static_assert(ai4k::mmv_stage_bytes<true, ai4k::LAY_AIT4_U>() == rpb_ai4_stage_bytes(true, false), "ai4 stage bytes");
static_assert(ai4k::mmv_stage_bytes<true, ai4k::LAY_AIT5_U>() == rpb_ai4_stage_bytes(true, true), "ai4 k5 stage bytes");
static_assert(ai4k::mmv_stage_bytes<false, ai4k::LAY_AIT5_U>() == rpb_ai4_stage_bytes(false, true), "ai4 xsmem k5 stage bytes");
static_assert(ai4k::mmv_smem_bytes<2, true, ai4k::LAY_AIT4_U, 4>() == rpb_ai4_dynamic_smem(4, 2, true, false), "ai4 default dynamic smem");

// Read once. A value outside the set warns once and uses the default. Unset is 4 and 6.
static rpb_ai4_mmv ai4_mmv_knobs() {
    static const rpb_ai4_mmv v = [] {
        const char * we = getenv("GGML_CUDA_AI4_MMV_WARPS");
        const char * me = getenv("GGML_CUDA_AI4_MMV_MINB");
        char wb[64];
        char mb[64];
        wb[0] = '\0';
        mb[0] = '\0';
        const char * wt = nullptr;
        const char * mt = nullptr;
        if (we != nullptr) {
            std::strncpy(wb, we, sizeof(wb) - 1);
            wb[sizeof(wb) - 1] = '\0';
            wt = wb;
        }
        if (me != nullptr) {
            std::strncpy(mb, me, sizeof(mb) - 1);
            mb[sizeof(mb) - 1] = '\0';
            mt = mb;
        }
        rpb_ai4_mmv r = rpb_ai4_resolve(wt, mt);
        if (r.rejected_warps) {
            GGML_LOG_WARN("GGML_CUDA_AI4_MMV_WARPS='%s' is not one of 2, 4, 8; using %d\n",
                          wb, rpb_ai4_warps_default);
        }
        if (r.rejected_minb) {
            GGML_LOG_WARN("GGML_CUDA_AI4_MMV_MINB='%s' is not one of 2, 4, 6, 8; using %d\n",
                          mb, rpb_ai4_minb_default);
        }
        // k5 is the larger stage. A pair that fails there fails every layout.
        if (!r.rejected_warps && !r.rejected_minb && !rpb_ai4_mmv_ok(r.warps, r.minb, 2, true, true)) {
            GGML_LOG_WARN("GGML_CUDA_AI4_MMV_WARPS=%d MINB=%d exceeds sm_86 launch_bounds (48 warps, 1536 threads per SM); using %d and %d\n",
                          r.warps, r.minb, rpb_ai4_warps_default, rpb_ai4_minb_default);
            r.warps = rpb_ai4_warps_default;
            r.minb  = rpb_ai4_minb_default;
        }
        return r;
    }();
    return v;
}

// Stages 3/4 and the shared-memory activation kernel are not in the sweep. One warning.
static void ai4_mmv_warn_ignored() {
    const rpb_ai4_mmv k = ai4_mmv_knobs();
    if (k.warps == rpb_ai4_warps_default && k.minb == rpb_ai4_minb_default) {
        return;
    }
    static bool warned = false;
    if (!warned) {
        warned = true;
        GGML_LOG_WARN("GGML_CUDA_AI4_MMV_WARPS/MINB apply only to the stages-2 register kernel; this launch keeps warps %d min blocks %d\n",
                      rpb_ai4_warps_default, rpb_ai4_minb_default);
    }
}

// Pre-instantiated (warps, min blocks) pairs of launch_mmv<2, MINB, XREG=true, ..., WARPS>.
// The 4/6 pair is not in this list: callers use the historical launch_mmv<2, 6, ...> for it.
template <int LAY, int XSH, bool ID>
static void ai4_launch_mmv_tuned(const uint8_t * W, const int8_t * q, const float * s, float * Y,
                                int M, int N, int K, cudaStream_t stream, int warps, int minb,
                                const ai4k::idmap & idm = ai4k::idmap{}, int max_tiles = 1) {
#define AI4_MMV_GO(WV, MB) \
    do { ai4k::launch_mmv<2, MB, true, LAY, XSH, ID, WV>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles); return; } while (0)
    if (warps == 2 && minb == 2) AI4_MMV_GO(2, 2);
    if (warps == 2 && minb == 4) AI4_MMV_GO(2, 4);
    if (warps == 2 && minb == 6) AI4_MMV_GO(2, 6);
    if (warps == 2 && minb == 8) AI4_MMV_GO(2, 8);
    if (warps == 4 && minb == 2) AI4_MMV_GO(4, 2);
    if (warps == 4 && minb == 4) AI4_MMV_GO(4, 4);
    if (warps == 4 && minb == 8) AI4_MMV_GO(4, 8);
    if (warps == 8 && minb == 2) AI4_MMV_GO(8, 2);
    if (warps == 8 && minb == 4) AI4_MMV_GO(8, 4);
    if (warps == 8 && minb == 6) AI4_MMV_GO(8, 6);
#undef AI4_MMV_GO
    ai4k::launch_mmv<2, 6, true, LAY, XSH, ID>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
}

// Activations: rotate + int8-quantize X [N rows of K] once. XSH = 1: H256 and one scale per 256 (track B's kernel, used
// when K % 256 == 0); XSH = 0: H128 and one scale per 128 (K % 256 != 0).
// gridDim.y carries the rows (<= 65535), so longer inputs run in pieces.
template <bool SWAP8 = false, bool XPERM = false, bool LINEAR = false>
static void ai4_quantize_x(const float * X, int64_t N, int K, int xsh, int8_t * q, float * s, cudaStream_t stream) {
    const int64_t ns = K >> (7 + xsh);
    for (int64_t r0 = 0; r0 < N; r0 += 65535) {
        const int nr = (int) std::min<int64_t>(65535, N - r0);
        if (xsh) {
            rq4::launch_quantize_act<SWAP8, XPERM, LINEAR>(X + r0*K, K, q + r0*K, s + r0*ns, K, nr, stream);
        } else {
            ai4k::launch_quantize_act128<SWAP8, XPERM, LINEAR>(X + r0*K, K, q + r0*K, s + r0*ns, K, nr, stream);
        }
    }
}

// GGML_CUDA_AI23_MMVR=1: rates 2 and 3 run the mmvr decode kernel (loop overhead hoisted, rate-2 whole-row windows) in
// place of mmv for N <= 8 and mmv-ID. GGML_CUDA_AI23_MMVR_CFG=WxB picks warps x min blocks (4x6 default, 2x12, 4x8, 8x3, 8x4, 16x2 dense unit long-K),
// GGML_CUDA_AI23_MMVR_KT=0 keeps K a runtime value (default: K in {640, 2048, 2560, 5120, 17408} is a template constant).
static bool ai4_mmvr_on() {
    static const bool v = ai4_env_int("GGML_CUDA_AI23_MMVR", nullptr, ai4_ai23_tuned() ? 1 : 0) != 0;
    return v;
}
// Dense U2 row-scale layouts (lay_v2: AIT2/3_U2 and their _512 siblings) take mmvr by default: on a 3090 the generic mmv path
// was 6-12% slower than the AIT tile kernels at N = 1 (SPV2 zero-weight proxies, 2026-11-15). GGML_CUDA_AI23_MMVR set (0 or 1)
// overrides; unset, GGML_CUDA_AIKERN=0 (the prior path) also turns it off. MUL_MAT_ID keeps ai4_mmvr_on_id().
static bool ai4_mmvr_dense_v2() {
    static const bool v = getenv("GGML_CUDA_AI23_MMVR") ? ai4_mmvr_on() : ai4_aikern();
    return v;
}
// GGML_CUDA_AI23_MMVR_ID=1 (opt-in): expert stacks (MUL_MAT_ID) take mmvr. Lane note: on a 3090 the rate-2/3 mmvr
// direct path was 28-42% faster than the mmv-ID kernel at widths 1-6 for 640x2560 / 2560x640 experts (kernel-only,
// no end-to-end speed test yet). Unset: follows GGML_CUDA_AI23_MMVR, as before.
static bool ai4_mmvr_on_id() {
    static const bool v = getenv("GGML_CUDA_AI23_MMVR_ID") ? ai4_env_int("GGML_CUDA_AI23_MMVR_ID", nullptr, 0) != 0 : (ai4_mmvr_on() || ai4_aikern());
    return v;
}
static int ai4_mmvr_cfg() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_AI23_MMVR_CFG");
        if (!e) return ai4_ai23_tuned() ? 0 : 46;
        if (!strcmp(e, "auto")) return 0;
        if (!strcmp(e, "4x6")) return 46;
        if (!strcmp(e, "2x12")) return 212;
        if (!strcmp(e, "4x8")) return 48;
        if (!strcmp(e, "8x3")) return 83;
        if (!strcmp(e, "8x4")) return 84;
        if (!strcmp(e, "16x2")) return 162;
        GGML_LOG_WARN("GGML_CUDA_AI23_MMVR_CFG='%s' is not one of auto, 4x6, 2x12, 4x8, 8x3, 8x4, 16x2; using 4x6\n", e);
        return 46;
    }();
    return v;
}
static bool ai4_mmvr_kt() {
    static const bool v = ai4_env_int("GGML_CUDA_AI23_MMVR_KT", nullptr, 1) != 0;
    return v;
}

template <int LAY, int XSH, int KT>
constexpr bool ai4_mmvr_kt_ok() {
    if constexpr (KT == 0) { return true; }
    else { return XSH == 1 ? KT % 256 == 0 : KT % 256 != 0; }
}

// GGML_CUDA_AI4_FD=1 (opt-in, default off): 4-bit (rate-4) direct and slab-per-warp expert launches decode whole tile rows
// (mmvr_body FD8): 2 LDS + 1 PRMT per 8 states instead of 4 LDS + 2 SHF; same integer dot per chunk, so bitwise equal.
// =2 also runs the plain kernel into a scratch copy and prints the bitwise mismatch count per launch (synchronous; skipped
// for GLU epilogues and paired tables, whose side outputs a second run would disturb). Level 2 is for test-backend-ops
// only: it synchronizes the stream and allocates in the launch path, so it must never run in llama-server under CUDA graph
// capture; ai4_fd_check refuses the check while the stream is capturing (the launch then behaves as level 1).
static int ai4_fd_mode() {
    static const int v = ai4_env_int("GGML_CUDA_AI4_FD", nullptr, 0);
    return v;
}
// GGML_CUDA_AI4_FD_MAX_N=n (default 6; 0 = no limit): with GGML_CUDA_AI4_FD on, only launches of at most n routed tokens
// take the FD kernel; wider ones keep today's kernel (the 11-12 microbench had FD slower at 7-8 tokens on gate/up).
// Counters: launches that took FD / that the limit sent back to the plain kernel.
static std::atomic<uint64_t> g_ai4_fd_fires{0};
static std::atomic<uint64_t> g_ai4_fd_wide_skips{0};
static int ai4_fd_max_n() {
    static const int v = ai4_env_int("GGML_CUDA_AI4_FD_MAX_N", nullptr, 6);
    return v;
}
static bool ai4_fd_take(const ai4k::idmap & idm, int max_tiles, int N) {
    if (ai4_fd_mode() == 0) {
        return false;
    }
    const int max_n = ai4_fd_max_n();
    const int n_tok = idm.direct_n_used > 0 ? max_tiles/idm.direct_n_used : N;
    const bool wide = max_n > 0 && n_tok > max_n;
    // one line per routed-token width (1-32) at its first real launch: the proof of where the limit cut
    static std::atomic<uint32_t> seen{0};
    if (n_tok >= 1 && n_tok <= 32 && (seen.fetch_or(1u << (n_tok - 1), std::memory_order_relaxed) >> (n_tok - 1) & 1u) == 0) {
        fprintf(stderr, "AI4FD width n_tok=%d %s max_n=%d\n", n_tok, wide ? "skipped" : "taken", max_n);
    }
    if (wide) {
        g_ai4_fd_wide_skips.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (g_ai4_fd_fires.fetch_add(1, std::memory_order_relaxed) == 0) {
        // printed at the first real FD kernel launch (never at graph build or reserve)
        fprintf(stderr, "AI4FD ENGAGED first launch n_tok=%d max_n=%d mode=%d\n", n_tok, max_n, ai4_fd_mode());
    }
    return true;
}
// FD first: with GGML_CUDA_AI4_FD on, rate-4 expert launches within GGML_CUDA_AI4_FD_MAX_N skip the default-ON Ampere
// routes that run ahead of the FD kernel (turbo-ids, exp-turbo, decode-fast, table grouped), so FD=1 is
// measured against them. Flag off: false, routes unchanged.
static bool ai4_fd_first(ggml_type type, int n_tok) {
    // never in the Ampere grouped width range: ai4_mm_id_kernels re-checks ai4_ampere_mmv_id and needs grouped routing
    if (ai4_fd_mode() == 0 || ggml_ai4_rate(type) != 4 || ai4_ampere_mmv_id(n_tok)) {
        return false;
    }
    const int max_n = ai4_fd_max_n();
    const bool on = max_n <= 0 || n_tok <= max_n;
    static std::atomic<bool> said{false};
    if (on && !said.exchange(true)) {
        fprintf(stderr, "AI4FD route-first: turbo-ids, exp-turbo, decode-fast and grouped routes yield to FD at n_tok <= %d\n", max_n);
    }
    return on;
}

// GGML_CUDA_AI4_FD=2 bitwise check: test-backend-ops only, refused while the stream is under CUDA graph capture.
static bool ai4_fd_check(const ai4k::idmap & idm, cudaStream_t stream) {
    if (ai4_fd_mode() != 2 || idm.glu != nullptr || idm.table2 != nullptr) {
        return false;
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone;
}
extern "C" GGML_BACKEND_API uint64_t ggml_cuda_ai4_fd_fire_count(void) {
    return g_ai4_fd_fires.load(std::memory_order_relaxed);
}
extern "C" GGML_BACKEND_API uint64_t ggml_cuda_ai4_fd_wide_skip_count(void) {
    return g_ai4_fd_wide_skips.load(std::memory_order_relaxed);
}
static __global__ void ai4_fd_cmp(const float * a, const float * b, int64_t n, unsigned int * bad) {
    unsigned int c = 0;
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        c += __float_as_uint(a[i]) != __float_as_uint(b[i]);
    }
    if (c) atomicAdd(bad, c);
}
template <typename FR, typename FN>
static void ai4_fd_run(bool check, float * Y, int64_t n, cudaStream_t stream, FR ref_launch, FN fd_launch,
                       const char * tag, int LAY, int M, int K, int cols) {
    if (!check) {
        fd_launch(Y);
        return;
    }
    float * ref = nullptr;
    unsigned int * bad = nullptr;
    CUDA_CHECK(cudaMallocAsync((void **) &ref, n*sizeof(float), stream));
    CUDA_CHECK(cudaMallocAsync((void **) &bad, sizeof(unsigned int), stream));
    CUDA_CHECK(cudaMemcpyAsync(ref, Y, n*sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(bad, 0, sizeof(unsigned int), stream));
    ref_launch(ref);
    fd_launch(Y);
    ai4_fd_cmp<<<(unsigned) std::min<int64_t>((n + 255)/256, 1024), 256, 0, stream>>>(Y, ref, n, bad);
    unsigned int h = 0;
    CUDA_CHECK(cudaMemcpyAsync(&h, bad, sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFreeAsync(ref, stream));
    CUDA_CHECK(cudaFreeAsync(bad, stream));
    fprintf(stderr, "AI4FD check %s LAY=%d M=%d K=%d cols=%d mismatches=%u\n", tag, LAY, M, K, cols, h);
}

template <int LAY, int XSH, bool ID, int KT, int STAGES = 2, int WARPS = 4, int MINB = 6, bool DIRECT = false, bool FUSED_X = false, bool SINGLE_N = false>
static void ai23_launch_mmvr(const uint8_t * W, const int8_t * q, const float * s, float * Y, int64_t ldy,
                             int M, int N, int K, cudaStream_t stream, const ai4k::idmap & idm, int max_tiles) {
    static_assert(!SINGLE_N || !ID || DIRECT, "single-column dense or direct scope");
    if constexpr (!ID && !SINGLE_N) {
        static const bool single_n = ai4_env_int("GGML_CUDA_AI23_MMVR_SINGLE_N", nullptr, 0) != 0;
        if (single_n && N == 1) {
            ai23_launch_mmvr<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, true>(W, q, s, Y, ldy, M, N, K, stream, idm, max_tiles);
            return;
        }
    }
    if constexpr (ID && DIRECT && !SINGLE_N) {
        static const bool single_id = ai4_env_int("GGML_CUDA_AI23_MMVR_SINGLE_ID", nullptr, 0) != 0;
        if (single_id || idm.direct_zero) {
            ai23_launch_mmvr<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, true>(W, q, s, Y, ldy, M, N, K, stream, idm, max_tiles);
            return;
        }
    }
    if constexpr (SINGLE_N && !DIRECT) GGML_ASSERT(N == 1);
    if constexpr (ID && DIRECT && !FUSED_X && ai4k::lay_rate<LAY>() == 4 && !ai4k::lay_pair<LAY>()) {
        if (ai4_fd_take(idm, max_tiles, N)) {
            const bool check = ai4_fd_check(idm, stream);
            ai4_fd_run(check, Y, (int64_t) max_tiles*ldy, stream,
                [&](float * y) { ai4k::launch_mmvr<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, 1, 1, SINGLE_N>(W, q, s, y, ldy, M, N, K, stream, idm, max_tiles); },
                [&](float * y) { ai4k::launch_mmvr<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, 1, 1, SINGLE_N, false, true>(W, q, s, y, ldy, M, N, K, stream, idm, max_tiles); },
                "direct", LAY, M, K, max_tiles);
            return;
        }
    }
    if constexpr (!ID && WARPS == 4 && (KT == 5120 || KT == 17408)) {
        static const int stages = ai4_env_int("GGML_CUDA_AI23_MMVR_STAGES", nullptr, 2);
        if (stages == 4) {
            ai4k::launch_mmvr<LAY, XSH, ID, KT, 4, WARPS, MINB, DIRECT, FUSED_X, 1, 1, SINGLE_N>(W, q, s, Y, ldy, M, N, K, stream, idm, max_tiles);
            return;
        }
        if (stages == 8) {
            ai4k::launch_mmvr<LAY, XSH, ID, KT, 8, WARPS, MINB, DIRECT, FUSED_X, 1, 1, SINGLE_N>(W, q, s, Y, ldy, M, N, K, stream, idm, max_tiles);
            return;
        }
    }
    if constexpr (!ID && ((WARPS == 4 && (KT == 5120 || KT == 17408)) ||
                          ((WARPS == 8 || WARPS == 16) && KT == 17408))) {
        static const int unroll = ai4_env_int("GGML_CUDA_AI23_MMVR_UNROLL", nullptr, ai4_ai23_tuned() ? (KT == 17408 ? 8 : 4) : 1);
        if (unroll == 2) {
            ai4k::launch_mmvr<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, 1, 2, SINGLE_N>(W, q, s, Y, ldy, M, N, K, stream, idm, max_tiles);
            return;
        }
        if (unroll == 4) {
            ai4k::launch_mmvr<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, 1, 4, SINGLE_N>(W, q, s, Y, ldy, M, N, K, stream, idm, max_tiles);
            return;
        }
        if (unroll == 8) {
            ai4k::launch_mmvr<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, 1, 8, SINGLE_N>(W, q, s, Y, ldy, M, N, K, stream, idm, max_tiles);
            return;
        }
    }
    ai4k::launch_mmvr<LAY, XSH, ID, KT, STAGES, WARPS, MINB, DIRECT, FUSED_X, 1, 1, SINGLE_N>(W, q, s, Y, ldy, M, N, K, stream, idm, max_tiles);
}

static bool ai4_spw_enabled(int M, int K, const ai4k::idmap & idm, int max_tiles) {
    static const int mode = ai4_env_int("GGML_CUDA_AIKERN_SPW", nullptr, 2);
    if (!ai4_aikern() || mode == 0 || idm.direct_ids == nullptr || idm.direct_x != nullptr || M % 16 != 0) {
        return false;
    }
    const int n_tok = max_tiles/idm.direct_n_used;
    return mode != 2 || K == 640 || n_tok >= 4;
}

// fork AIPFIX D7 (defined after moe_mixed_group): cached AI+ experts, routes of one expert share a weight read
template <int LAY, int XSH, int KT>
static bool ai4_table_grouped_try(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int K, cudaStream_t stream,
                                  const ai4k::idmap & idm, int max_tiles);

// fork: each warp owns 16 rows and scans K without a cross-warp sum.
template <int LAY, int XSH, bool ID, int KT>
static bool ai4_spw_try(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int K,
                        cudaStream_t stream, const ai4k::idmap & idm, int max_tiles) {
    if constexpr (!ID) {
        return false;
    } else {
        if (!ai4_spw_enabled(M, K, idm, max_tiles)) {
            return false;
        }
        // FD before the grouped table (which has no FD8 variant); ai4_fd_take is false with the flag off
        if constexpr (ai4k::lay_rate<LAY>() == 4 && !ai4k::lay_pair<LAY>()) {
            if (ai4_fd_take(idm, max_tiles, 1)) {
                const bool check = ai4_fd_check(idm, stream);
                ai4_fd_run(check, Y, (int64_t) max_tiles*M, stream,
                    [&](float * y) { ai4k::launch_mmvr<LAY, XSH, ID, KT, 2, 4, 6, true, false, 1, 1, false, true>(W, q, s, y, M, M, 1, K, stream, idm, max_tiles); },
                    [&](float * y) { ai4k::launch_mmvr<LAY, XSH, ID, KT, 2, 4, 6, true, false, 1, 1, false, true, true>(W, q, s, y, M, M, 1, K, stream, idm, max_tiles); },
                    "spw", LAY, M, K, max_tiles);
                return true;
            }
        }
        if (ai4_table_grouped_try<LAY, XSH, KT>(W, q, s, Y, M, K, stream, idm, max_tiles)) {
            return true;
        }
        ai4k::launch_mmvr<LAY, XSH, ID, KT, 2, 4, 6, true, false, 1, 1, false, true>(W, q, s, Y, M, M, 1, K, stream, idm, max_tiles);
        return true;
    }
}

template <int LAY, int XSH, bool ID, int KT>
static bool ai4_mmvr_go(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int N, int K,
                        cudaStream_t stream, const ai4k::idmap & idm, int max_tiles) {
    if constexpr (!ai4_mmvr_kt_ok<LAY, XSH, KT>()) {
        return false;
    } else {
        if (KT != 0 && K != KT) {
            return false;
        }
        int cfg = ai4_mmvr_cfg();
        if constexpr (!ID && (KT == 5120 || KT == 17408)) {
            // Small dense grids need the four-block register limit at long K;
            // shorter K keeps four warps and a larger block count.
            if (cfg == 0 && ai4_ai23_tuned()) cfg = KT == 17408 ? 84 : 48;
        }
        if constexpr (!ID && KT == 17408) {
            if (cfg == 162) {
                ai23_launch_mmvr<LAY, XSH, ID, KT, 2, 16, 2>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
                return true;
            }
        }
        const bool two_warps = cfg == 212 || (cfg == 0 && ID && N > 1 && K >= 1024);
        if constexpr (ID) {
            if (ai4_spw_try<LAY, XSH, ID, KT>(W, q, s, Y, M, K, stream, idm, max_tiles)) {
                return true;
            }
            if (idm.direct_ids != nullptr) {
                if (idm.direct_x != nullptr) {
                    ai23_launch_mmvr<LAY, XSH, ID, KT, 2, 4, 6, true, true>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
                    return true;
                }
                if (two_warps) {
                    ai23_launch_mmvr<LAY, XSH, ID, KT, 2, 2, 12, true>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
                } else {
                    ai23_launch_mmvr<LAY, XSH, ID, KT, 2, 4, 6, true>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
                }
                return true;
            }
        }
        if (two_warps) {
            ai23_launch_mmvr<LAY, XSH, ID, KT, 2, 2, 12>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
            return true;
        }
        if constexpr (KT != 0) {
            if constexpr (!ID && (KT == 5120 || KT == 17408)) {
                if (cfg == 48) {
                    ai23_launch_mmvr<LAY, XSH, ID, KT, 2, 4, 8>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
                    return true;
                }
                if (cfg == 83) {
                    ai23_launch_mmvr<LAY, XSH, ID, KT, 2, 8, 3>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
                    return true;
                }
                if (cfg == 84) {
                    ai23_launch_mmvr<LAY, XSH, ID, KT, 2, 8, 4>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
                    return true;
                }
            }
            ai23_launch_mmvr<LAY, XSH, ID, KT>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles);
        } else {
            switch (ai4_mmvr_cfg()) {
                case 48: ai23_launch_mmvr<LAY, XSH, ID, KT, 2, 4, 8>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles); break;
                case 83: ai23_launch_mmvr<LAY, XSH, ID, KT, 2, 8, 3>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles); break;
                case 84: ai23_launch_mmvr<LAY, XSH, ID, KT, 2, 8, 4>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles); break;
                default: ai23_launch_mmvr<LAY, XSH, ID, KT>(W, q, s, Y, M, M, N, K, stream, idm, max_tiles); break;
            }
        }
        return true;
    }
}

// true when mmvr ran (rate 2 / 3 layouts with GGML_CUDA_AI23_MMVR=1; dense U2 row-scale layouts unless GGML_CUDA_AI23_MMVR=0)
template <int LAY, int XSH, bool ID>
static bool ai4_mmvr_try(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int N, int K,
                         cudaStream_t stream, const ai4k::idmap & idm = ai4k::idmap{}, int max_tiles = 1) {
    constexpr int rate = ai4k::lay_rate<LAY>();
    constexpr bool r4 = (LAY == ai4k::LAY_AIT4_U || LAY == ai4k::LAY_AIT4_U2 || LAY == ai4k::LAY_AIT4_U2_512) && ID;
    if constexpr (rate != 2 && rate != 3 && !r4) {
        return false;
    } else {
        if (r4 ? !ai4_aikern() : !(ID ? ai4_mmvr_on_id() : (ai4k::lay_v2<LAY>() ? ai4_mmvr_dense_v2() : ai4_mmvr_on()))) {
            return false;
        }
        const int cfg = ai4_mmvr_cfg();
        const bool dense_forced = !ID && (K == 5120 || K == 17408) && (cfg == 48 || cfg == 83 || cfg == 84 || cfg == 162);
        if (ai4_mmvr_kt() && (cfg == 0 || cfg == 46 || cfg == 212 || dense_forced)) {
            if (ai4_mmvr_go<LAY, XSH, ID,   640>(W, q, s, Y, M, N, K, stream, idm, max_tiles)) return true;
            if (ai4_mmvr_go<LAY, XSH, ID,  2048>(W, q, s, Y, M, N, K, stream, idm, max_tiles)) return true;
            if (ai4_mmvr_go<LAY, XSH, ID,  2560>(W, q, s, Y, M, N, K, stream, idm, max_tiles)) return true;
            if (ai4_mmvr_go<LAY, XSH, ID,  5120>(W, q, s, Y, M, N, K, stream, idm, max_tiles)) return true;
            if (ai4_mmvr_go<LAY, XSH, ID, 17408>(W, q, s, Y, M, N, K, stream, idm, max_tiles)) return true;
        }
        return ai4_mmvr_go<LAY, XSH, ID, 0>(W, q, s, Y, M, N, K, stream, idm, max_tiles);
    }
}

// Dense controls keep the existing shared activation tile while varying live columns and cooperative N warps.
template <int BN, int LAY, int XSH>
static void ai23_dense_tile(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int N, int K,
                            cudaStream_t stream, int cfg) {
    switch (cfg) {
        case 2: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 4>(W, q, s, Y, M, M, N, K, stream); break;
        case 3: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 2, 4>(W, q, s, Y, M, M, N, K, stream); break;
        case 4: ai23_launch_gemm<BN, 2, (BN <= 16 ? 1 : 2), LAY, XSH, false, 2, 4>(W, q, s, Y, M, M, N, K, stream); break;
        case 5:
            if constexpr (BN >= 32) { ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 4, 2>(W, q, s, Y, M, M, N, K, stream); }
            else { ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 2, 4>(W, q, s, Y, M, M, N, K, stream); }
            break;
        case 6:
            if constexpr (BN >= 32) { ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 4, 4, false, 2>(W, q, s, Y, M, M, N, K, stream); }
            else { ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 2, 4>(W, q, s, Y, M, M, N, K, stream); }
            break;
        case 8: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 2, 4, false, 1, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 9:
            if constexpr (BN >= 32) { ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 4, 4, false, 2, true>(W, q, s, Y, M, M, N, K, stream); }
            else { ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 2, 4, false, 1, true>(W, q, s, Y, M, M, N, K, stream); }
            break;
        case 10:
            if constexpr (BN >= 32) { ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 4, 2, false, 1, true>(W, q, s, Y, M, M, N, K, stream); }
            else { ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 2, 4, false, 1, true>(W, q, s, Y, M, M, N, K, stream); }
            break;
        case 11: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 12: ai23_launch_gemm<BN, 3, 1, LAY, XSH, false, 1, 8, false, 2, false, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 13: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 4, false, 4, false, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 14: ai23_launch_gemm<BN, 3, (BN <= 16 ? 2 : 4), LAY, XSH, false, 1, 8, false, 2>(W, q, s, Y, M, M, N, K, stream); break;
        case 15: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2>(W, q, s, Y, M, M, N, K, stream); break;
        case 16: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 17: ai23_launch_gemm<BN, 3, 1, LAY, XSH, false, 1, 8, false, 2, false, true, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 18:
            if constexpr (ai4k::lay_rate<LAY>() == 2) {
                ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true, true, true>(W, q, s, Y, M, M, N, K, stream);
            } else {
                ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true, true>(W, q, s, Y, M, M, N, K, stream);
            }
            break;
        case 19:
            if constexpr (ai4k::lay_rate<LAY>() == 2) {
                ai23_launch_gemm<BN, 3, 1, LAY, XSH, false, 1, 8, false, 2, false, true, true, true>(W, q, s, Y, M, M, N, K, stream);
            } else {
                ai23_launch_gemm<BN, 3, 1, LAY, XSH, false, 1, 8, false, 2, false, true, true>(W, q, s, Y, M, M, N, K, stream);
            }
            break;
        case 20: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 4, false, 4, false, true, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 21:
            if constexpr (ai4k::lay_rate<LAY>() == 2) {
                ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 4, false, 4, false, true, true, true>(W, q, s, Y, M, M, N, K, stream);
            } else {
                ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 4, false, 4, false, true, true>(W, q, s, Y, M, M, N, K, stream);
            }
            break;
        case 22: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true, false, false, false, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 23: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 4, false, 4, false, true, false, false, false, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 24: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true, false, false, false, false, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 25: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true, false, false, false, true, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 26: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 4, false, 4, false, true, false, false, false, false, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 27: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 4, false, 4, false, true, false, false, false, true, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 28: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 4, false, 4, false, true, false, false, false, false, true, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 29: ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true, false, false, false, false, true, true>(W, q, s, Y, M, M, N, K, stream); break;
        case 7: ai23_launch_gemm<BN, 2, 1, LAY, XSH>(W, q, s, Y, M, M, N, K, stream); break;
        default: ai23_launch_gemm<BN, 3, (BN <= 16 ? 2 : 4), LAY, XSH>(W, q, s, Y, M, M, N, K, stream); break;
    }
}

template <int LAY, int XSH, int KT>
static void ai23_small_split(const uint8_t * W, const int8_t * q, const float * s, float * partial,
                              int M, int N, int K, int splits, cudaStream_t stream) {
    if (splits == 4) {
        ai4k::launch_mmvr<LAY, XSH, false, KT, 2, 4, 8, false, false, 4>(W, q, s, partial, M, M, N, K, stream);
    } else {
        ai4k::launch_mmvr<LAY, XSH, false, KT, 2, 4, 8, false, false, 2>(W, q, s, partial, M, M, N, K, stream);
    }
}

template <int LAY, int XSH>
static void ai4_mm_kernels(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int N, int K, cudaStream_t stream, int sms,
                           ggml_type pft /* KLM-TYPECOV log only */) {
    if constexpr (LAY == ai4k::LAY_AIT4_U) {
        if (sms && ai4_ampere_mmv(N)) {
            ai4_ampere_width<LAY, XSH, false>(W, q, s, Y, M, N, K, ai4_ampere_bn(N), sms, stream);
            GGML_CUDA_PATH_FAM_RAW("ai4-ampere-width", "mul_mat", pft, N, K, M, 1, nullptr);
            return;
        }
    }
    if constexpr (ai4k::lay_rate<LAY>() == 2 || ai4k::lay_rate<LAY>() == 3) {
        const ai23_dense_policy policy = ai23_dense_config(M, N, K, sms, ai4k::lay_rate<LAY>());
        const int dense_tile = policy.tile;
        if (dense_tile && N > 8 && N <= 64) {
            if (N <= 16) { ai23_dense_tile<16, LAY, XSH>(W, q, s, Y, M, N, K, stream, dense_tile); }
            else if (N <= 32) { ai23_dense_tile<32, LAY, XSH>(W, q, s, Y, M, N, K, stream, dense_tile); }
            else { ai23_dense_tile<64, LAY, XSH>(W, q, s, Y, M, N, K, stream, dense_tile); }
            GGML_CUDA_PATH_FAM_RAW("ai23-dense-tile", "mul_mat", pft, N, K, M, 1, nullptr);
            return;
        }
        const bool narrow = policy.narrow != 0;
        if (sms && narrow && N > 8 && N <= 64) {
            ai4_ampere_width<LAY, XSH, false>(W, q, s, Y, M, N, K, ai4_ampere_bn(N), sms, stream);
            GGML_CUDA_PATH_FAM_RAW("ai4-ampere-width", "mul_mat", pft, N, K, M, 1, nullptr);
            return;
        }
    }
    if (N <= 8) {
        if (ai4_mmvr_try<LAY, XSH, false>(W, q, s, Y, M, N, K, stream)) {
            GGML_CUDA_PATH_FAM_RAW("ai4-mmvr", "mul_mat", pft, N, K, M, 1, nullptr);
            return;
        }
        // the generic layout mmv: decode-fast / mmvr declined this (type, shape) -- for a U2 type this is the KLM-U2DEC candidate
        GGML_CUDA_PATH_FAM_RAW("ai4-mmv-default", "mul_mat", pft, N, K, M, 1, nullptr);
        if (ai4_mmv_xsmem()) {
            ai4_mmv_warn_ignored();
            ai4k::launch_mmv<3, 3, false, LAY, XSH>(W, q, s, Y, M, M, N, K, stream);
        } else {
            switch (ai4_mmv_stages()) {
                case 3:
                    ai4_mmv_warn_ignored();
                    ai4k::launch_mmv<3, 6, true, LAY, XSH>(W, q, s, Y, M, M, N, K, stream);
                    break;
                case 4:
                    ai4_mmv_warn_ignored();
                    ai4k::launch_mmv<4, 6, true, LAY, XSH>(W, q, s, Y, M, M, N, K, stream);
                    break;
                default: {
                    const rpb_ai4_mmv k = ai4_mmv_knobs();
                    if (k.warps == rpb_ai4_warps_default && k.minb == rpb_ai4_minb_default) {
                        ai4k::launch_mmv<2, 6, true, LAY, XSH>(W, q, s, Y, M, M, N, K, stream);
                    } else {
                        ai4_launch_mmv_tuned<LAY, XSH, false>(W, q, s, Y, M, N, K, stream, k.warps, k.minb);
                    }
                    break;
                }
            }
        }
    } else if (ai4k::lay_v2<LAY>() && ai4_parw(N)) {
        ai4_parw_engaged(false, N, M, K);
        GGML_CUDA_PATH_FAM_RAW("ai4-parw-gemm", "mul_mat", pft, N, K, M, 1, nullptr);
        ai23_launch_gemm<32, 3, 4, LAY, XSH>(W, q, s, Y, M, M, N, K, stream);
    } else if (N >= ai4_bn128_min()) {
        if constexpr (LAY == ai4k::LAY_AIT4_U) {
            // opt-in GGML_CUDA_AI4_COOP128_DENSE=1 (default off): same int sums and accumulation order as gemm<128>.
            // Rate 4 only ever gets the PLAIN prep here (SWAP8 is rate 2/3, XPERM rate 2), the layout the kernel reads.
            static_assert(ai4k::lay_rate<LAY>() == 4, "coop128 dense reads the PLAIN activation prep");
            if (sms && ai4_coop::env_coop128_dense_enabled()) {
                ai4_coop::dispatch_coop128_ait4(W, q, s, Y, M, M, N, K, XSH, false, ai4k::idmap{}, 0, stream);
                GGML_CUDA_PATH_FAM_RAW("ai4-coop128-dense", "mul_mat", pft, N, K, M, 1, nullptr);
                return;
            }
        } else if constexpr (LAY == ai4k::LAY_AIT5_U) {
            // GGML_CUDA_AI5_COOP128_DENSE (default ON, kill switch =0): BM=64 2-warp cooperative decode
            // halves k=5 unpack ALU and doubles M-wave occupancy on wave-starved prefill shapes
            // (M <= 3072, K >= 2048, N in 256..512 or N <= 1024 with K <= 3072). Larger M/N stay on gemm<128>
            // which achieves 2x better activation reuse once SMs are saturated.
            static_assert(ai4k::lay_rate<LAY>() == 5, "coop128 dense reads the PLAIN activation prep");
            const bool coop128_dense_shape = (M <= 3072 && K >= 2048 && N >= 256 &&
                                              (N <= 512 || (N <= 1024 && K <= 3072)));
            if (sms && coop128_dense_shape && ai5_coop::env_coop128_dense_enabled()) {
                ai5_coop::dispatch_coop128_ait5_dense(W, q, s, Y, M, M, N, K, XSH, stream);
                GGML_CUDA_PATH_FAM_RAW("ai5-coop128-dense", "mul_mat", pft, N, K, M, 1, nullptr);
                return;
            }
        }
        GGML_CUDA_PATH_FAM_RAW("ai4-gemm128", "mul_mat", pft, N, K, M, 1, nullptr);
        ai23_launch_gemm<128, 3, 4, LAY, XSH>(W, q, s, Y, M, M, N, K, stream);
    } else {
        GGML_CUDA_PATH_FAM_RAW("ai4-gemm64", "mul_mat", pft, N, K, M, 1, nullptr);
        ai23_launch_gemm<64, 3, 4, LAY, XSH>(W, q, s, Y, M, M, N, K, stream);
    }
}

// GGML_CUDA_AI5_MIDT_SPLIT: K splits for the AIT5_U dense GEMM at 9..64 tokens (default 1); 0 = the old launch.
// One CTA covers 128 rows, so M = 1024 uses 8 CTAs and M = 5120 uses 40 on an 82-SM card; the split fills the idle SMs.
// The count depends on the SM count: results are fixed per card model, not across models.
static int ai5_midt_splits(int M, int N, int K, int sms) {
    static const int v = ai4_env_int("GGML_CUDA_AI5_MIDT_SPLIT", nullptr, 1);
    if (!v || !sms || N <= 8 || N > 64 || N >= ai4_bn128_min()) {
        return 0;
    }
    const int ctas = (M/16 + ai4k::GEMM_SLABS - 1)/ai4k::GEMM_SLABS;
    const int want = v < 0 ? 1 : v > 1 ? v : ggml_cuda_midt_splits(ctas, sms, std::min(8, K/512));
    // at most one split per four 128-column chunks; ceil-sized slices can leave a tail split empty (K = 4224, 8 splits):
    // the kernel then writes a zero plane
    return std::max(1, std::min(want, std::min(8, K/512)));
}

// splits > 1: Y is the partial buffer [splits][N][M]; the caller reduces it in split order.
template <int BN, int XSH>
static void ai5_midt_launch(const uint8_t * W, const int8_t * q, const float * s, float * Y,
                            int M, int N, int K, int splits, cudaStream_t stream) {
    constexpr int L = ai4k::LAY_AIT5_U;
    constexpr int NTB = BN <= 16 ? 2 : 4;
    if (splits > 1) {
        ai23_launch_gemm<BN, 3, NTB, L, XSH, false, 1, ai4k::GEMM_SLABS, false, 1, false, false, false, false, true>(
            W, q, s, Y, M, M, N, K, stream, ai4k::idmap{}, 0, nullptr, splits);
    } else {
        ai23_launch_gemm<BN, 3, NTB, L, XSH>(W, q, s, Y, M, M, N, K, stream);
    }
}

template <int XSH>
static void ai5_midt_width(const uint8_t * W, const int8_t * q, const float * s, float * Y,
                           int M, int N, int K, int splits, cudaStream_t stream) {
    if (N <= 16) { ai5_midt_launch<16, XSH>(W, q, s, Y, M, N, K, splits, stream); }
    else if (N <= 32) { ai5_midt_launch<32, XSH>(W, q, s, Y, M, N, K, splits, stream); }
    else { ai5_midt_launch<64, XSH>(W, q, s, Y, M, N, K, splits, stream); }
}

// FEWPORT switches: exactly 0 or 1 (unset = 0); anything else aborts so a typo cannot pass as a measured arm
static bool ai4_fewport_flag(const char * name, bool def_on = false) {
    const char * e = getenv(name);
    if (e == nullptr || *e == '\0') {
        return def_on;
    }
    if (strcmp(e, "0") == 0) {
        return false;
    }
    if (strcmp(e, "1") != 0) {
        GGML_ABORT("%s must be 0 or 1", name);
    }
    return true;
}
static bool ai4_mmv_cg_on() {
    static const bool v = ai4_fewport_flag("GGML_CUDA_AI4_MMV_CG", true);
    return v;
}
static bool ai4_midt_u_on() {
    static const bool v = ai4_fewport_flag("GGML_CUDA_AI4_MIDT_U");
    return v;
}

// GGML_CUDA_AI4_FEWPORT_LOG=1: one stderr line per distinct (port, type, M, N, K) that a FEWPORT path ran (engagement proof)
static void ai4_fewport_log(int port, ggml_type t, int M, int N, int K, int sp) {
    static const bool on = ai4_env_int("GGML_CUDA_AI4_FEWPORT_LOG", nullptr, 0) != 0;
    if (!on) {
        return;
    }
    static std::mutex mu;
    static std::vector<std::array<int, 5>> seen;
    std::lock_guard<std::mutex> lock(mu);
    const std::array<int, 5> key{ port, (int) t, M, N, K };
    if (std::find(seen.begin(), seen.end(), key) != seen.end()) {
        return;
    }
    seen.push_back(key);
    fprintf(stderr, "[ai4-fewport] port %d %s M=%d N=%d K=%d splits=%d\n", port, ggml_type_name(t), M, N, K, sp);
}

// port 2: N 9..16 -> 2 column groups, 17..24 -> 3
template <int LAY>
static void ai4_mmv_cg_width(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int N, int K, cudaStream_t stream) {
    static const int minb = ai4_env_int("GGML_CUDA_AI4_MMV_CG_MINB", nullptr, 4) == 2 ? 2 : 4;
    if (N <= 16) {
        if (minb == 2) { ai4k::launch_mmv_cg<2, 2, 2, LAY, 1>(W, q, s, Y, M, M, N, K, stream); }
        else           { ai4k::launch_mmv_cg<2, 2, 4, LAY, 1>(W, q, s, Y, M, M, N, K, stream); }
    } else {
        if (minb == 2) { ai4k::launch_mmv_cg<3, 2, 2, LAY, 1>(W, q, s, Y, M, M, N, K, stream); }
        else           { ai4k::launch_mmv_cg<3, 2, 4, LAY, 1>(W, q, s, Y, M, M, N, K, stream); }
    }
}

// port 3: the AI5 MIDT launch for another unit layout (token tile 16 / 32; splits > 1: Y = partial [splits][N][M])
template <int BN, int LAY>
static void ai4_midt_u_launch(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int N, int K, int splits,
                              cudaStream_t stream) {
    constexpr int NTB = BN <= 16 ? 2 : 4;
    if (splits > 1) {
        ai23_launch_gemm<BN, 3, NTB, LAY, 1, false, 1, ai4k::GEMM_SLABS, false, 1, false, false, false, false, true>(
            W, q, s, Y, M, M, N, K, stream, ai4k::idmap{}, 0, nullptr, splits);
    } else {
        ai23_launch_gemm<BN, 3, NTB, LAY, 1>(W, q, s, Y, M, M, N, K, stream);
    }
}

// splits as ai5_midt_splits with its default (1 = from the SM count), clamped to [1, min(8, K/512)]
static int ai4_midt_u_splits(int M, int K, int sms) {
    const int ctas = (M/16 + ai4k::GEMM_SLABS - 1)/ai4k::GEMM_SLABS;
    return std::max(1, std::min(ggml_cuda_midt_splits(ctas, sms, std::min(8, K/512)), std::min(8, K/512)));
}

// ai4-kern LAY of an AI+ unit type; xsh = 1 unless K % 256 != 0.
static int ai4_lay_of(ggml_type t) {
    switch (t) {
        case GGML_TYPE_AIT2_U: return ai4k::LAY_AIT2_U;
        case GGML_TYPE_AIT2P_U: return ai4k::LAY_AIT2P_U;
        case GGML_TYPE_AIT3_U: return ai4k::LAY_AIT3_U;
        case GGML_TYPE_AIT2_U2: return ai4k::LAY_AIT2_U2;
        case GGML_TYPE_AIT3_U2: return ai4k::LAY_AIT3_U2;
        case GGML_TYPE_AIT4_U2: return ai4k::LAY_AIT4_U2;
        case GGML_TYPE_AIT2_U2_512: return ai4k::LAY_AIT2_U2_512;
        case GGML_TYPE_AIT3_U2_512: return ai4k::LAY_AIT3_U2_512;
        case GGML_TYPE_AIT4_U2_512: return ai4k::LAY_AIT4_U2_512;
        case GGML_TYPE_AIT4_U: return ai4k::LAY_AIT4_U;
        case GGML_TYPE_AIT5_U: return ai4k::LAY_AIT5_U;
        default: GGML_ABORT("not an AI+ unit type");
    }
}

// Rate-2 / rate-3 IMMA kernels; GGML_CUDA_AI23_FAST overrides the routed AI+ default.
static bool ai4_ai23_fast() {
    static const bool v = ai4_env_auto_bool("GGML_CUDA_AI23_FAST", true, ai4_aikern());
    return v;
}

template <int BN, int LAY, int XSH>
static void ai23_split_tile(const uint8_t * W, const int8_t * q, const float * s, float * partial,
                             int M, int N, int K, int splits, int tile, cudaStream_t stream) {
    constexpr bool RATE2 = ai4k::lay_rate<LAY>() == 2;
    if (tile >= 24 && tile <= 27) {
        if (tile == 25 || tile == 27) {
            ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true, false, false, true, true, true>(W, q, s, partial, M, M, N, K, stream, ai4k::idmap{}, 0, nullptr, splits);
        } else {
            ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true, false, false, true, false, true>(W, q, s, partial, M, M, N, K, stream, ai4k::idmap{}, 0, nullptr, splits);
        }
        return;
    }
    if (tile == 22 || tile == 23) {
        ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true, false, false, true, true>(W, q, s, partial, M, M, N, K, stream, ai4k::idmap{}, 0, nullptr, splits);
        return;
    }
    if constexpr (RATE2) {
        if (tile != 16 && tile != 17) {
            ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true, true, true, true>(W, q, s, partial, M, M, N, K, stream, ai4k::idmap{}, 0, nullptr, splits);
            return;
        }
    }
    ai23_launch_gemm<BN, 2, 1, LAY, XSH, false, 1, 8, false, 2, false, true, true, false, true>(W, q, s, partial, M, M, N, K, stream, ai4k::idmap{}, 0, nullptr, splits);
}

template <int LAY, int XSH>
static void ai23_split_width(const uint8_t * W, const int8_t * q, const float * s, float * partial,
                              int M, int N, int K, int splits, int tile, cudaStream_t stream) {
    if (N <= 16) { ai23_split_tile<16, LAY, XSH>(W, q, s, partial, M, N, K, splits, tile, stream); }
    else if (N <= 32) { ai23_split_tile<32, LAY, XSH>(W, q, s, partial, M, N, K, splits, tile, stream); }
    else { ai23_split_tile<64, LAY, XSH>(W, q, s, partial, M, N, K, splits, tile, stream); }
}

// AIT2P_U dense: mmvr (N <= 8) or the default GEMM; the other rate-2 variants decode the trellis only.
template <int XSH>
static void ai2p_mm_kernels(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int N, int K, cudaStream_t stream) {
    constexpr int L = ai4k::LAY_AIT2P_U;
    if (N <= 8) {
        const ai4k::idmap idm{};
        if (ai4_mmvr_kt()) {
            if (ai4_mmvr_go<L, XSH, false,  640>(W, q, s, Y, M, N, K, stream, idm, 1)) return;
            if (ai4_mmvr_go<L, XSH, false, 2560>(W, q, s, Y, M, N, K, stream, idm, 1)) return;
        }
        ai4_mmvr_go<L, XSH, false, 0>(W, q, s, Y, M, N, K, stream, idm, 1);
    } else if (N >= ai4_bn128_min()) {
        ai23_launch_gemm<128, 3, 4, L, XSH>(W, q, s, Y, M, M, N, K, stream);
    } else {
        ai23_launch_gemm<64, 3, 4, L, XSH>(W, q, s, Y, M, M, N, K, stream);
    }
}

// [KAIFUSE R1] Shared AI+ activation prep. Every dense AI+ / AIF matmul rotates and int8-quantizes its activation
// (ai4_quantize_x) before the weight kernel, and the matmuls of one input group (GDN qkv + z, attention q/k/v, FFN
// gate + up) quantized the same activation once each. The prep of (src1, layout) is kept for the rest of the graph eval
// in a persistent buffer (ai_prep_cache in common.cuh, the q8_cache discipline), so the group runs one prep. A hit
// returns the bytes the skipped launch would have written: the weight kernels see identical inputs, so the output is
// bit-identical. LLAMA_KAIFUSE=0 (or GGML_CUDA_AI_PREP_CACHE=0) is the kill switch.
enum ai4_prep_variant { AI4_PREP_PLAIN = 0, AI4_PREP_SWAP8 = 1, AI4_PREP_XPERM = 2, AI4_PREP_LINEAR = 3, AI4_PREP_M30 = 5 };

static bool ai4_fast_m30_enabled() {
    static const bool v = ai4_env_int("GGML_CUDA_AI4_FAST_M30", nullptr, 0) != 0;
    return v;
}

static bool ai4_prep_cache_on() {
    static const bool v = ai4_env_int("LLAMA_KAIFUSE", nullptr, 1) != 0 && ai4_env_int("GGML_CUDA_AI_PREP_CACHE", nullptr, 1) != 0;
    return v;
}

static void ai4_quantize_variant(int variant, const float * X, int64_t N, int K, int xsh, int8_t * q, float * s, cudaStream_t stream) {
    switch (variant) {
        case AI4_PREP_SWAP8:  ai4_quantize_x<true>(X, N, K, xsh, q, s, stream); break;
        case AI4_PREP_XPERM:  ai4_quantize_x<false, true>(X, N, K, xsh, q, s, stream); break;
        case AI4_PREP_LINEAR: ai4_quantize_x<false, false, true>(X, N, K, xsh, q, s, stream); break;
        case AI4_PREP_M30:    ggml_cuda_ai4_quantize_m30(X, N, K, q, s, stream); break;
        default:              ai4_quantize_x(X, N, K, xsh, q, s, stream); break;
    }
}

// Activation prep of X [N rows of K] for one AI+ matmul. key: the graph src1 tensor X belongs to (nullptr = not
// cacheable: a 65535-row piece of a longer batch, or a temporary tensor such as a MUL_MAT_ID expert slice on the stack,
// whose address and data pointer may repeat with other contents). Returns the prep in q / s: the cached buffer, or the pool buffers qa / sa
// (allocated here) after a fresh launch.
// per-entry buffer: decode and MTP verify widths (N <= 8) at every K of the 27B fit easily (8 x 17,408 x 1 B + scales);
// larger preps (prefill ubatches) keep their own pool buffers. 3 entries = 768 KiB per device, allocated on first use.
static constexpr size_t AI4_PREP_CACHE_BYTES = 256u << 10;

// [OPT9] GGML_CUDA_AI_FUSE_ACT / _GLU: a fused producer writes its consumer's prep straight into an ai_prep_cache entry,
// keyed by the producer's output tensor. Only at decode / verify widths (<= 32 rows, <= 1 MiB: 32 x 17,408 + scales);
// prefill widths keep the unfused path. An entry that has to grow past its buffer retires the old one (a captured CUDA
// graph may still replay kernels that use it; freed at teardown). Unused while both switches are off.
static constexpr size_t  AI4_PREP_FUSED_MAX_BYTES = 1u << 20;
static constexpr int64_t AI4_PREP_FUSED_MAX_ROWS  = 32;

static bool ai4_prep_reserve(ggml_backend_cuda_context & ctx, const ggml_tensor * key, int64_t N, int K, int xsh,
                             int variant, int8_t * & q, float * & s) {
    if (key == nullptr || !ai4_prep_cache_on() || ctx.scratch_borrowed || ctx.curr_stream_no != 0 ||
            N <= 0 || N > AI4_PREP_FUSED_MAX_ROWS || K <= 0 || (K & 127) != 0) {
        return false;
    }
    const size_t ns    = (size_t) N*(K >> (7 + xsh));
    const size_t q_off = GGML_PAD(ns*sizeof(float), 256);
    const size_t bytes = q_off + (size_t) N*K;
    if (bytes > AI4_PREP_FUSED_MAX_BYTES) {
        return false;
    }
    const int layout = xsh | variant << 1;
    auto & pc = ctx.ai_prep_cache;
    ggml_backend_cuda_context::ai_prep_entry * e = nullptr;
    for (auto & c : pc.entries) {
        if (c.epoch == ctx.graph_epoch && c.src1 == key && c.data == key->data && c.n_rows == N && c.k == K &&
                c.layout == layout && c.dev == ctx.device) {
            e = &c;
            break;
        }
    }
    if (e == nullptr) {
        // an entry from an older graph eval first, else the least recently used one (as ai4_prep)
        e = &pc.entries[0];
        for (auto & c : pc.entries) {
            if (c.epoch != ctx.graph_epoch) {
                e = &c;
                break;
            }
            if (c.last_use < e->last_use) {
                e = &c;
            }
        }
    }
    if (e->ptr == nullptr || e->dev != ctx.device || e->cap < bytes) {
        if (e->ptr != nullptr) {
            pc.retired.push_back({ e->ptr, e->cap, e->dev });
        }
        const size_t alloc_sz = std::max(AI4_PREP_CACHE_BYTES, bytes);
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &e->ptr, alloc_sz, ctx.device));
        e->cap = alloc_sz;
        e->dev = ctx.device;
    }
    e->src1     = key;
    e->data     = key->data;
    e->epoch    = ctx.graph_epoch;
    e->n_rows   = N;
    e->k        = K;
    e->layout   = layout;
    e->last_use = ++pc.tick;
    s = (float *) e->ptr;
    q = (int8_t *) (e->ptr + q_off);
    return true;
}

// [OPT9] a hit on an entry a fused producer wrote: key itself, or a contiguous zero-offset RESHAPE / VIEW whose direct
// parent is the entry's tensor (the [K, n_tok] -> [K, 1, n_tok] view a MUL_MAT_ID reads). The parent test (not view_src)
// keeps a view of a later in-place rewrite of that tensor from matching. Only with GGML_CUDA_AI_FUSE_ACT on.
static bool ai4_prep_lookup_fused(ggml_backend_cuda_context & ctx, const ggml_tensor * key, const void * X, int64_t N,
                                  int K, int xsh, int variant, int8_t * & q, float * & s) {
    if (key == nullptr || !ggml_cuda_ai_fuse_act_enabled() || !ai4_prep_cache_on() || ctx.scratch_borrowed ||
            ctx.curr_stream_no != 0 || key->data != X || N <= 0 || N > AI4_PREP_FUSED_MAX_ROWS) {
        return false;
    }
    const size_t ns     = (variant == AI4_PREP_M30 ? (size_t) 8 : (size_t) N)*(K >> (7 + xsh));
    const size_t q_off  = GGML_PAD(ns*sizeof(float), 256);
    const size_t bytes  = q_off + (size_t) N*K;
    const int    layout = xsh | variant << 1;
    const bool   alias  = (key->op == GGML_OP_RESHAPE || key->op == GGML_OP_VIEW) && key->src[0] != nullptr &&
                          key->src[0]->data == key->data && ggml_is_contiguous(key) && ggml_is_contiguous(key->src[0]);
    auto & pc = ctx.ai_prep_cache;
    for (auto & c : pc.entries) {
        const bool key_match = c.src1 == key || (alias && c.src1 == key->src[0]);
        if (c.epoch == ctx.graph_epoch && key_match && c.data == key->data && c.n_rows == N && c.k == K &&
                c.layout == layout && c.dev == ctx.device && c.ptr != nullptr && c.cap >= bytes) {
            c.last_use = ++pc.tick;
            ctx.fusion_stats.ai_prep_hits++;
            s = (float *) c.ptr;
            q = (int8_t *) (c.ptr + q_off);
            return true;
        }
    }
    return false;
}

static void ai4_prep(ggml_backend_cuda_context & ctx, const ggml_tensor * key, const float * X, int64_t N, int K, int xsh,
                     int variant, ggml_cuda_pool_alloc<int8_t> & qa, ggml_cuda_pool_alloc<float> & sa,
                     int8_t * & q, float * & s) {
    cudaStream_t stream = ctx.stream();
    // [PREFILL-GLUE] a fused producer (GLU / RMS_NORM, opt-in) already wrote this exact activation in this layout
    const int8_t * pre_q = nullptr;
    const float  * pre_s = nullptr;
    if (key != nullptr && key->data == (const void *) X &&
            ggml_cuda_prefill_ai4_take(ctx, key, N, K, xsh, variant, pre_q, pre_s)) {
        q = const_cast<int8_t *>(pre_q);
        s = const_cast<float *>(pre_s);
        ctx.fusion_stats.ai_prep_hits++;
        return;
    }
    const size_t ns     = (variant == AI4_PREP_M30 ? (size_t) 8 : (size_t) N)*(K >> (7 + xsh));
    const size_t q_off  = GGML_PAD(ns*sizeof(float), 256);
    const size_t bytes  = q_off + (size_t) N*K;
    const int    layout = xsh | variant << 1;
    auto & pc = ctx.ai_prep_cache;
    if (ai4_prep_lookup_fused(ctx, key, X, N, K, xsh, variant, q, s)) {
        return;   // [OPT9] written by a fused producer (GGML_CUDA_AI_FUSE_ACT; false at once while it is off)
    }
    // main stream only (a sibling stream could read the buffer with no ordering), never inside a borrowed scratch plan
    const bool cacheable = key != nullptr && ai4_prep_cache_on() && !ctx.scratch_borrowed && ctx.curr_stream_no == 0 &&
                           bytes <= AI4_PREP_CACHE_BYTES && key->data == (const void *) X;
    if (cacheable) {
        ggml_backend_cuda_context::ai_prep_entry * e = nullptr;
        for (auto & c : pc.entries) {
            if (c.epoch == ctx.graph_epoch && c.src1 == key && c.data == key->data && c.n_rows == N && c.k == K &&
                    c.layout == layout && c.dev == ctx.device) {
                e = &c;
                break;
            }
        }
        if (e != nullptr) {
            e->last_use = ++pc.tick;
            ctx.fusion_stats.ai_prep_hits++;
        } else {
            // an entry from an older graph eval first, else the least recently used one
            e = &pc.entries[0];
            for (auto & c : pc.entries) {
                if (c.epoch != ctx.graph_epoch) {
                    e = &c;
                    break;
                }
                if (c.last_use < e->last_use) {
                    e = &c;
                }
            }
            if (e->ptr == nullptr) {
                // one fixed-size buffer per entry, allocated on first use and freed only at teardown: a captured CUDA
                // graph may still replay kernels that use it (see q8_cache). Fixed size, so it never has to grow.
                CUDA_CHECK(ggml_cuda_device_malloc((void **) &e->ptr, AI4_PREP_CACHE_BYTES, ctx.device));
                e->cap = AI4_PREP_CACHE_BYTES;
                e->dev = ctx.device;
            }
            e->src1     = key;
            e->data     = key->data;
            e->epoch    = ctx.graph_epoch;
            e->n_rows   = N;
            e->k        = K;
            e->layout   = layout;
            e->last_use = ++pc.tick;
            ai4_quantize_variant(variant, X, N, K, xsh, (int8_t *) (e->ptr + q_off), (float *) e->ptr, stream);
            ctx.fusion_stats.ai_prep_runs++;
        }
        s = (float *) e->ptr;
        q = (int8_t *) (e->ptr + q_off);
        return;
    }
    // [PF-WAVE1] Per-tensor prefill activation rotation/quantization cache (N >= 64, shared across dense & MoE ne11==1).
    if (key != nullptr && key->data == (const void *) X && key->type == GGML_TYPE_F32 && ggml_is_contiguous(key) && N >= 64) {
        char * pf_ptr = nullptr;
        const int pf_rc = ggml_cuda_pf_act_acquire(
                ctx, GGML_CUDA_PF_ACT_AI4, layout,
                key->data, (size_t) N * (size_t) K * sizeof(float),
                N, K, K, bytes, q_off, pf_ptr);
        if (pf_rc >= 0) {
            s = (float *) pf_ptr;
            q = (int8_t *) (pf_ptr + q_off);
            if (pf_rc == 0) {
                ai4_quantize_variant(variant, X, N, K, xsh, q, s, stream);
                ctx.fusion_stats.ai_prep_runs++;
            } else {
                ctx.fusion_stats.ai_prep_hits++;
            }
            return;
        }
    }
    qa.alloc((size_t) N*K);
    sa.alloc(ns);
    ai4_quantize_variant(variant, X, N, K, xsh, qa.get(), sa.get(), stream);
    ctx.fusion_stats.ai_prep_runs++;
    q = qa.get();
    s = sa.get();
}

// [TOKFIRST] per-context token-first bookkeeping (last writer per prep entry + OOM epoch for wide alloc backoff)
struct ai4_tf_ctx_state {
    const void *        ctx       = nullptr;
    const ggml_tensor * writer[3] = {};
    uint64_t            epoch[3]  = {};
    uint64_t            oom_epoch = 0;
    uint64_t            tick      = 0;
};
static std::mutex       ai4_tf_state_mu;
static ai4_tf_ctx_state ai4_tf_states[16];
static uint64_t         ai4_tf_state_tick = 0;

static ai4_tf_ctx_state & ai4_tf_state_locked(const void * ctx) {
    ai4_tf_ctx_state * victim = &ai4_tf_states[0];
    for (auto & s : ai4_tf_states) {
        if (s.ctx == ctx) {
            s.tick = ++ai4_tf_state_tick;
            return s;
        }
        if (s.ctx == nullptr || s.tick < victim->tick) {
            victim = &s;
        }
    }
    *victim = {};
    victim->ctx  = ctx;
    victim->tick = ++ai4_tf_state_tick;
    return *victim;
}

// [TOKFIRST-WIDE] ai4_prep (PLAIN layout, cacheable key) for preps past AI4_PREP_CACHE_BYTES and up to max_bytes: a hit
// on this graph eval's entry, else the entry ai4_prep would take, grown to max_bytes when it is smaller than the prep.
// Never allocates during CUDA stream capture; on OOM or capture, reuses an existing wide entry if one fits, else returns false.
static bool ai4_prep_tf_wide(ggml_backend_cuda_context & ctx, const ggml_tensor * key, const float * X, int64_t N, int K, int xsh,
                             size_t max_bytes, int8_t * & q, float * & s) {
    const size_t ns     = (size_t) N*(K >> (7 + xsh));
    const size_t q_off  = GGML_PAD(ns*sizeof(float), 256);
    const size_t bytes  = q_off + (size_t) N*K;
    const int    layout = xsh | AI4_PREP_PLAIN << 1;
    auto & pc = ctx.ai_prep_cache;
    ggml_backend_cuda_context::ai_prep_entry * e = nullptr;
    for (auto & c : pc.entries) {
        if (c.epoch == ctx.graph_epoch && c.src1 == key && c.data == key->data && c.n_rows == N && c.k == K &&
                c.layout == layout && c.dev == ctx.device && c.ptr != nullptr && c.cap >= bytes) {
            e = &c;
            break;
        }
    }
    if (e != nullptr) {
        e->last_use = ++pc.tick;
        ctx.fusion_stats.ai_prep_hits++;
    } else {
        // prefer an older-epoch entry that already fits, then any older-epoch entry, else LRU
        for (auto & c : pc.entries) {
            if (c.epoch != ctx.graph_epoch && c.ptr != nullptr && c.dev == ctx.device && c.cap >= bytes) {
                e = &c;
                break;
            }
        }
        if (e == nullptr) {
            e = &pc.entries[0];
            for (auto & c : pc.entries) {
                if (c.epoch != ctx.graph_epoch) {
                    e = &c;
                    break;
                }
                if (c.last_use < e->last_use) {
                    e = &c;
                }
            }
        }
        if (e->ptr == nullptr || e->dev != ctx.device || e->cap < bytes) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            const cudaError_t cap_err = cudaStreamIsCapturing(ctx.stream(), &cap_st);
            if (cap_err != cudaSuccess) {
                (void) cudaGetLastError();
            }
            bool can_alloc = cap_err == cudaSuccess && cap_st == cudaStreamCaptureStatusNone;
            if (can_alloc) {
                std::lock_guard<std::mutex> lock(ai4_tf_state_mu);
                can_alloc = ai4_tf_state_locked(&ctx).oom_epoch != ctx.graph_epoch;
            }
            const size_t alloc_sz = std::max(std::max(AI4_PREP_CACHE_BYTES, bytes), max_bytes);
            char * nptr = nullptr;
            if (can_alloc && ggml_cuda_device_malloc((void **) &nptr, alloc_sz, ctx.device) == cudaSuccess) {
                if (e->ptr != nullptr) {
                    pc.retired.push_back({ e->ptr, e->cap, e->dev });
                }
                e->ptr = nptr;
                e->cap = alloc_sz;
                e->dev = ctx.device;
            } else {
                if (can_alloc) {
                    (void) cudaGetLastError();
                    {
                        std::lock_guard<std::mutex> lock(ai4_tf_state_mu);
                        ai4_tf_state_locked(&ctx).oom_epoch = ctx.graph_epoch;
                    }
                    static std::atomic<bool> warned{false};
                    if (!warned.exchange(true)) {
                        GGML_LOG_WARN("[TOKFIRST-WIDE] could not allocate %.1f MiB: reusing existing wide entry or quantizing per matmul\n",
                                      alloc_sz / 1048576.0);
                    }
                }
                ggml_backend_cuda_context::ai_prep_entry * r = nullptr;
                for (auto & c : pc.entries) {
                    if (c.ptr != nullptr && c.dev == ctx.device && c.cap >= bytes &&
                            (r == nullptr || c.last_use < r->last_use)) {
                        r = &c;
                    }
                }
                if (r == nullptr) {
                    return false;
                }
                e = r;
            }
        }
        e->src1     = key;
        e->data     = key->data;
        e->epoch    = ctx.graph_epoch;
        e->n_rows   = N;
        e->k        = K;
        e->layout   = layout;
        e->last_use = ++pc.tick;
        ai4_quantize_variant(AI4_PREP_PLAIN, X, N, K, xsh, (int8_t *) (e->ptr + q_off), (float *) e->ptr, ctx.stream());
        ctx.fusion_stats.ai_prep_runs++;
    }
    s = (float *) e->ptr;
    q = (int8_t *) (e->ptr + q_off);
    return true;
}

// [PREFILL-GLUE] the prep variant ai4_mul_mat_fast picks (same policy); a wrong guess only means the cache is not taken
int ggml_cuda_ai4_prefill_variant(const ggml_backend_cuda_context & ctx, ggml_type w_type, int M, int N, int K, bool is_id) {
    if (is_id || w_type == GGML_TYPE_AIT2P_U) {
        return AI4_PREP_PLAIN;
    }
    const ai23_dense_policy policy = ai23_dense_config(M, N, K, ai4_ampere_sms(const_cast<ggml_backend_cuda_context &>(ctx)), ggml_ai4_rate(w_type));
    const int  tile         = policy.tile;
    const bool swap8        = (ggml_ai4_rate(w_type) == 2 || ggml_ai4_rate(w_type) == 3) && N > 8 && N <= 64 &&
                              (tile == 22 || tile == 23 || tile == 25 || tile == 27);
    const int  splits       = policy.splits;
    const bool split_active = splits == 2 || splits == 4 || splits == 8 || splits == 16;
    const bool whole        = split_active ? (tile != 16 && tile != 17 && !(tile >= 22 && tile <= 27)) :
                              (tile == 18 || tile == 19 || tile == 21 || (!tile && policy.narrow >= 3 && (K == 5120 || K == 17408) && ai4_ampere_sms(const_cast<ggml_backend_cuda_context &>(ctx))));
    const bool xperm        = ggml_ai4_rate(w_type) == 2 && N > 8 && N <= 64 && whole &&
                              ai4_env_int("GGML_CUDA_AI23_XPERM", nullptr, 0);
    return swap8 ? AI4_PREP_SWAP8 : xperm ? AI4_PREP_XPERM : AI4_PREP_PLAIN;
}

// The activation layout ai4_mul_mat_fast picks for a dense non-AIT2P_U product (one resolver: [OPT9] fused producers use
// it to write the layout their consumer reads)
struct ai4_dense_prep_sel {
    bool swap8;
    bool xperm;
};
static ai4_dense_prep_sel ai4_dense_prep_select(ggml_type t, int M, int N, int K, int sms) {
    const ai23_dense_policy policy = ai23_dense_config(M, N, K, sms, ggml_ai4_rate(t));
    const int tile = policy.tile;
    const bool swap8 = (ggml_ai4_rate(t) == 2 || ggml_ai4_rate(t) == 3) && N > 8 && N <= 64 && (tile == 22 || tile == 23 || tile == 25 || tile == 27);
    const int splits = policy.splits;
    const int narrow = policy.narrow;
    const bool split_active = splits == 2 || splits == 4 || splits == 8 || splits == 16;
    const bool whole = split_active ? (tile != 16 && tile != 17 && !(tile >= 22 && tile <= 27)) :
                       (tile == 18 || tile == 19 || tile == 21 || (!tile && narrow >= 3 && (K == 5120 || K == 17408) && sms));
    const bool xperm = ggml_ai4_rate(t) == 2 && N > 8 && N <= 64 && whole &&
                       ai4_env_int("GGML_CUDA_AI23_XPERM", nullptr, 0);
    return { swap8, xperm };
}

// [L2HINT] bit 1 for a split_k_reduce launch: on, and counted, only when the kernel's discard condition can hold
// (partials 128 B aligned, size % 32 == 0); otherwise the kernel would discard nothing
static bool ai4_l2_discard(const float * partial, int64_t size, int site, int64_t n_tokens) {
    if (!ggml_cuda_l2_discard_on() || ((uintptr_t) partial & 127) != 0 || (size & 31) != 0) {
        return false;
    }
    ggml_cuda_l2_count(site, n_tokens);
    return true;
}

// W4A8 fast path: rotate+quantize the activations, then the AI+ decode-to-IMMA kernels
static void ai4_mul_mat_fast(ggml_backend_cuda_context & ctx, ggml_type t, const uint8_t * W, const float * X, float * Y,
                            int M, int N, int K, const ggml_tensor * key = nullptr) {
    cudaStream_t stream = ctx.stream();
    const int xsh = K % 256 == 0 ? 1 : 0;
    ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
    ggml_cuda_pool_alloc<float>  sa(ctx.pool());
    int8_t * xq_p = nullptr;   // the prep (cached or in qa / sa); the weight kernels only read it
    float  * xs_p = nullptr;
    if (t == GGML_TYPE_AIT2P_U) {
        ai4_prep(ctx, key, X, N, K, xsh, AI4_PREP_PLAIN, qa, sa, xq_p, xs_p);
        if (N <= 8 && ggml_cuda_ai4_decode_fast_unit_try(ctx, t, W, 0, nullptr, xq_p, xs_p, Y, M, N, K, 1, 1, 1, xsh, false)) {
            GGML_CUDA_PATH_FAM_RAW("ai4-decode-fast", "mul_mat", t, N, K, M, 1, nullptr);
            return;
        }
        GGML_CUDA_PATH_FAM_RAW("ai2p-mm", "mul_mat", t, N, K, M, 1, nullptr);
        if (xsh) { ai2p_mm_kernels<1>(W, xq_p, xs_p, Y, M, N, K, stream); }
        else     { ai2p_mm_kernels<0>(W, xq_p, xs_p, Y, M, N, K, stream); }
        return;
    }
    const ai23_dense_policy policy = ai23_dense_config(M, N, K, ai4_ampere_sms(ctx), ggml_ai4_rate(t));
    const int tile = policy.tile;
    const int splits = policy.splits;
    const int narrow = policy.narrow;
    const bool split_active = splits == 2 || splits == 4 || splits == 8 || splits == 16;
    const ai4_dense_prep_sel sel = ai4_dense_prep_select(t, M, N, K, ai4_ampere_sms(ctx));
    const bool swap8 = sel.swap8;
    const bool xperm = sel.xperm;
    const int rate = ggml_ai4_rate(t);
    static const int small_splits = ai4_env_int("GGML_CUDA_AI23_SMALL_SPLIT", nullptr, 0);
    const bool small_split_active = (rate == 2 || rate == 3) && !ggml_ai4v2_rate(t) && N <= 8 &&
            (K == 5120 || K == 17408) && (small_splits == 2 || small_splits == 4);
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const bool m30_arch_ok = GGML_CUDA_CC_IS_NVIDIA(dev.cc) && ampere_mma_available(dev.cc);
    const bool use_m30 = ai4_fast_m30_enabled() && ggml_cuda_ai4_decode_fast_enabled() &&
            m30_arch_ok && xsh == 1 && N >= 1 && N <= 8 && M > 0 && M % 16 == 0 &&
            K >= 2560 && K % 256 == 0 && !swap8 && !xperm && !small_split_active &&
            (t == GGML_TYPE_AIT4_U || t == GGML_TYPE_AIT2_U);
    ai4_prep(ctx, key, X, N, K, xsh,
             use_m30 ? AI4_PREP_M30 : swap8 ? AI4_PREP_SWAP8 : xperm ? AI4_PREP_XPERM : AI4_PREP_PLAIN,
             qa, sa, xq_p, xs_p);
    if (use_m30) {
        const bool ok = ggml_cuda_ai4_decode_fast_unit_try(
                ctx, t, W, 0, nullptr, xq_p, xs_p, Y, M, N, K, 1, 1, 1, xsh, false, true);
        GGML_ASSERT(ok && "ai4_fast_m30 precondition mismatch");
        GGML_CUDA_PATH_FAM_RAW("ai4-decode-fast-m30", "mul_mat", t, N, K, M, 1, nullptr);
        return;
    }
    // This optional launch expects a scale header for every 128-column chunk.
    if (small_split_active) {
        ggml_cuda_pool_alloc<float> partial(ctx.pool(), (size_t) M*N*small_splits);
        // All valid two/three-bit layouts use H256 at these fixed K values.
        switch (ai4_lay_of(t)) {
            case ai4k::LAY_AIT2_U:
                if (K == 5120) ai23_small_split<ai4k::LAY_AIT2_U, 1, 5120>(W, xq_p, xs_p, partial.get(), M, N, K, small_splits, stream);
                else ai23_small_split<ai4k::LAY_AIT2_U, 1, 17408>(W, xq_p, xs_p, partial.get(), M, N, K, small_splits, stream);
                break;
            case ai4k::LAY_AIT3_U:
                if (K == 5120) ai23_small_split<ai4k::LAY_AIT3_U, 1, 5120>(W, xq_p, xs_p, partial.get(), M, N, K, small_splits, stream);
                else ai23_small_split<ai4k::LAY_AIT3_U, 1, 17408>(W, xq_p, xs_p, partial.get(), M, N, K, small_splits, stream);
                break;
            default: GGML_ABORT("invalid small split layout");
        }
        ai4k::split_k_reduce<<<((int64_t) M*N + 255)/256, 256, 0, stream>>>(partial.get(), Y, (int64_t) M*N, small_splits, ai4_l2_discard(partial.get(), (int64_t) M*N, GGML_CUDA_L2S_SPLITK_SMALL, N));
        CUDA_CHECK(cudaGetLastError());
        GGML_CUDA_PATH_FAM_RAW("ai23-small-split", "mul_mat", t, N, K, M, 1, nullptr);
        return;
    }
    if ((rate == 2 || rate == 3) && N > 8 && N <= 64 &&
            (splits == 2 || splits == 4 || splits == 8 || splits == 16)) {
        ggml_cuda_pool_alloc<float> partial(ctx.pool(), (size_t) M*N*splits);
        switch (ai4_lay_of(t)) {
#define AI23_SPLIT_U(L) \
            case L: \
                if (xsh) { ai23_split_width<L, 1>(W, xq_p, xs_p, partial.get(), M, N, K, splits, tile, stream); } \
                else { ai23_split_width<L, 0>(W, xq_p, xs_p, partial.get(), M, N, K, splits, tile, stream); } \
                break;
            AI23_SPLIT_U(ai4k::LAY_AIT2_U)
            AI23_SPLIT_U(ai4k::LAY_AIT3_U)
            AI23_SPLIT_U(ai4k::LAY_AIT2_U2)
            AI23_SPLIT_U(ai4k::LAY_AIT3_U2)
            AI23_SPLIT_U(ai4k::LAY_AIT2_U2_512)
            AI23_SPLIT_U(ai4k::LAY_AIT3_U2_512)
#undef AI23_SPLIT_U
            default: GGML_ABORT("unsupported AI23 split layout");
        }
        ai4k::split_k_reduce<<<((int64_t) M*N + 255)/256, 256, 0, stream>>>(partial.get(), Y, (int64_t) M*N, splits, ai4_l2_discard(partial.get(), (int64_t) M*N, GGML_CUDA_L2S_SPLITK_AI23, N));
        GGML_CUDA_PATH_FAM_RAW("ai23-split", "mul_mat", t, N, K, M, 1, nullptr);
        return;
    }
    if (N >= 512 && ai4_ampere_sms(ctx) && ai4_prefill_v2(M, K) && t == GGML_TYPE_AIT4_U) {
        GGML_ASSERT(M > 0 && K > 0 && (size_t) M <= SIZE_MAX / (size_t) K);
        ggml_cuda_pool_alloc<int8_t> decoded(ctx.pool(), (size_t) M*K);
        if (xsh) {
            ai4k::launch_prefill_v2<ai4k::LAY_AIT4_U, 1>(W, xq_p, xs_p, decoded.get(), Y, M, M, N, K, stream);
        } else {
            ai4k::launch_prefill_v2<ai4k::LAY_AIT4_U, 0>(W, xq_p, xs_p, decoded.get(), Y, M, M, N, K, stream);
        }
        GGML_CUDA_PATH_FAM_RAW("ai4-prefill-v2", "mul_mat", t, N, K, M, 1, nullptr);
        return;
    }
    if (N >= 512 && !swap8 && !xperm && ai4_ampere_sms(ctx) &&
            ggml_cuda_ai4_prefill_v2_ext_try(ctx, t, W, xq_p, xs_p, Y, M, N, K, xsh, stream)) {
        GGML_CUDA_PATH_FAM_RAW("ai4-prefill-v2-ext", "mul_mat", t, N, K, M, 1, nullptr);
        return;
    }
    // Dense 9..16 verify for AIT4_U2_512 (e.g., 4-bit attention gates under tree verify): mmv_cg avoids the 64-wide GEMM cliff.
    if (t == GGML_TYPE_AIT4_U2_512 && N >= 9 && N <= 16 && xsh && !tile && !narrow && !split_active &&
            ai4_env_int("GGML_CUDA_AI4_U2_512_MMV_CG", nullptr, 1) != 0) {
        ai4k::launch_mmv_cg<2, 2, 4, ai4k::LAY_AIT4_U2_512, 1>(W, xq_p, xs_p, Y, M, M, N, K, stream);
        CUDA_CHECK(cudaGetLastError());
        GGML_CUDA_PATH_FAM_RAW("ai4-mmv-cg-512", "mul_mat", t, N, K, M, 1, nullptr);
        return;
    }
    // FEWPORT ports 2 and 3 (both default off): dense 9..24 tokens, H256 activations, only where the default dense policy
    // holds (no rate-2/3 tile / narrow / split controls, no AMPERE_MMV / PARW route), so the activations are the plain
    // quantize_act layout that mmv reads
    // INTEG3: the 512-K U2 layouts (types 128-130, smallcard) have no port-2/3 kernel, so they stay on the default path
    if (N >= 9 && N <= 24 && xsh && !tile && !narrow && !split_active && t != GGML_TYPE_AIT2P_U && ggml_ai4v2_chunks(t) != 4 &&
            !(t == GGML_TYPE_AIT4_U && ai4_ampere_sms(ctx) && ai4_ampere_mmv(N)) && !(ggml_ai4v2_rate(t) && ai4_parw(N))) {
        if (ai4_mmv_cg_on()) {
            switch (ai4_lay_of(t)) {
#define AI4_CG_U(L) case L: ai4_mmv_cg_width<L>(W, xq_p, xs_p, Y, M, N, K, stream); break;
                AI4_CG_U(ai4k::LAY_AIT2_U)
                AI4_CG_U(ai4k::LAY_AIT3_U)
                AI4_CG_U(ai4k::LAY_AIT2_U2)
                AI4_CG_U(ai4k::LAY_AIT3_U2)
                AI4_CG_U(ai4k::LAY_AIT4_U2)
                AI4_CG_U(ai4k::LAY_AIT4_U)
                AI4_CG_U(ai4k::LAY_AIT5_U)
#undef AI4_CG_U
                default: GGML_ABORT("not an AI+ unit type");
            }
            CUDA_CHECK(cudaGetLastError());
            ai4_fewport_log(2, t, M, N, K, 1);
            GGML_CUDA_PATH_FAM_RAW("ai4-mmv-cg", "mul_mat", t, N, K, M, 1, nullptr);
            return;
        }
        const int lay = ai4_lay_of(t);
        const int sms = ai4_ampere_sms(ctx);
        if (ai4_midt_u_on() && sms && (lay == ai4k::LAY_AIT4_U || lay == ai4k::LAY_AIT4_U2 || lay == ai4k::LAY_AIT2_U || lay == ai4k::LAY_AIT3_U)) {
            const int sp = ai4_midt_u_splits(M, K, sms);
            ggml_cuda_pool_alloc<float> partial(ctx.pool());
            float * out = sp > 1 ? partial.alloc((size_t) M*N*sp) : Y;
            switch (lay * 2 + (N <= 16 ? 0 : 1)) {
#define AI4_MIDT_U(L) \
                case L * 2:     ai4_midt_u_launch<16, L>(W, xq_p, xs_p, out, M, N, K, sp, stream); break; \
                case L * 2 + 1: ai4_midt_u_launch<32, L>(W, xq_p, xs_p, out, M, N, K, sp, stream); break;
                AI4_MIDT_U(ai4k::LAY_AIT4_U)
                AI4_MIDT_U(ai4k::LAY_AIT4_U2)
                AI4_MIDT_U(ai4k::LAY_AIT2_U)
                AI4_MIDT_U(ai4k::LAY_AIT3_U)
#undef AI4_MIDT_U
                default: GGML_ABORT("port 3 layout");
            }
            if (sp > 1) {
                ai4k::split_k_reduce<<<((int64_t) M*N + 255)/256, 256, 0, stream>>>(out, Y, (int64_t) M*N, sp, ai4_l2_discard(out, (int64_t) M*N, GGML_CUDA_L2S_SPLITK_PORT3, N));
            }
            CUDA_CHECK(cudaGetLastError());
            ai4_fewport_log(3, t, M, N, K, sp);
            GGML_CUDA_PATH_FAM_RAW("ai4-midt-u", "mul_mat", t, N, K, M, 1, nullptr);
            return;
        }
    }
    if (t == GGML_TYPE_AIT5_U) {
        // Off (0) falls through to the default launch below. On vs off differs by fp32 summation order only when
        // splits > 1; repeats are bitwise equal (no atomics, the reduce adds the planes in split order).
        const int midt = ai5_midt_splits(M, N, K, ai4_ampere_sms(ctx));
        if (midt > 0) {
            ggml_cuda_pool_alloc<float> partial(ctx.pool());
            float * out = Y;
            if (midt > 1) {
                out = partial.alloc((size_t) M*N*midt);
            }
            if (xsh) { ai5_midt_width<1>(W, xq_p, xs_p, out, M, N, K, midt, stream); }
            else     { ai5_midt_width<0>(W, xq_p, xs_p, out, M, N, K, midt, stream); }
            if (midt > 1) {
                ai4k::split_k_reduce<<<((int64_t) M*N + 255)/256, 256, 0, stream>>>(out, Y, (int64_t) M*N, midt, ai4_l2_discard(out, (int64_t) M*N, GGML_CUDA_L2S_SPLITK_MIDT, N));
                CUDA_CHECK(cudaGetLastError());
            }
            GGML_CUDA_PATH_FAM_RAW("ai5-midt", "mul_mat", t, N, K, M, 1, nullptr);
            return;
        }
    }
    if (t == GGML_TYPE_AIT5_U && N <= 8 && !swap8 && !xperm &&
            ggml_cuda_ai5_verify_fast_try(ctx, W, xq_p, xs_p, Y, M, N, K, xsh)) {
        GGML_CUDA_PATH_FAM_RAW("ai5-verify-fast", "mul_mat", t, N, K, M, 1, nullptr);
        return;
    }
    if (t == GGML_TYPE_AIT2_U2_512 && N == 1 && !swap8 && !xperm &&
            ggml_cuda_ait2_fast_dense_try(ctx, t, W, xq_p, xs_p, Y, M, N, K, xsh)) {
        GGML_CUDA_PATH_FAM_RAW("ait2-fast-dense", "mul_mat", t, N, K, M, 1, nullptr);
        return;
    }
    if (N <= 8 && !swap8 && !xperm &&
            ggml_cuda_ai4_qwen4_fast_try(ctx, t, W, xq_p, xs_p, Y, M, N, K, xsh)) {
        GGML_CUDA_PATH_FAM_RAW("ai4-qwen4-fast", "mul_mat", t, N, K, M, 1, nullptr);
        return;
    }
    if (N <= 8 && !swap8 && !xperm &&
            ggml_cuda_ai4_decode_fast_unit_try(ctx, t, W, 0, nullptr, xq_p, xs_p, Y, M, N, K, 1, 1, 1, xsh, false)) {
        GGML_CUDA_PATH_FAM_RAW("ai4-decode-fast", "mul_mat", t, N, K, M, 1, nullptr);
        return;
    }
    // everything that reaches this switch runs ai4_mm_kernels, which logs its own leaf family (KLM-TYPECOV)
    switch (ai4_lay_of(t)) {
#define AI4_MM_U(L) \
        case L: \
            if (xsh) { ai4_mm_kernels<L, 1>(W, xq_p, xs_p, Y, M, N, K, stream, ai4_ampere_sms(ctx), t); } \
            else     { ai4_mm_kernels<L, 0>(W, xq_p, xs_p, Y, M, N, K, stream, ai4_ampere_sms(ctx), t); } \
            break;
        AI4_MM_U(ai4k::LAY_AIT2_U)
        AI4_MM_U(ai4k::LAY_AIT3_U)
        AI4_MM_U(ai4k::LAY_AIT2_U2)
        AI4_MM_U(ai4k::LAY_AIT3_U2)
        AI4_MM_U(ai4k::LAY_AIT4_U2)
        AI4_MM_U(ai4k::LAY_AIT2_U2_512)
        AI4_MM_U(ai4k::LAY_AIT3_U2_512)
        AI4_MM_U(ai4k::LAY_AIT4_U2_512)
        AI4_MM_U(ai4k::LAY_AIT4_U)
        AI4_MM_U(ai4k::LAY_AIT5_U)
#undef AI4_MM_U
        default: GGML_ABORT("not an AI+ unit type");
    }
}

static bool ai4_is_type(ggml_type t) {
    return ggml_ai4_rate(t) != 0;
}

// Types that take the rate-k reference path (rotated-basis reconstruct x int8-emulated activations + SGEMM): AIT5_U only
// under GGML_CUDA_AI5_REF=1 (an A/B check of its rate-5 kernels); AIT2_U / AIT3_U unless GGML_CUDA_AI23_FAST=1.
static bool ai4_ref_only_type(ggml_type t) {
    static const bool v = ai4_env_int("GGML_CUDA_AI5_REF", nullptr, 0) != 0;
    if (ggml_ai4v2_rate(t) != 0) {
        return false;   // row-scale layouts use fast kernels unless the global reference override is set
    }
    if (t == GGML_TYPE_AIT5_U) {
        return v;
    }
    if (t == GGML_TYPE_AIT2_U || t == GGML_TYPE_AIT2P_U || t == GGML_TYPE_AIT3_U) {
        return !ai4_ai23_fast();
    }
    return false;
}

// GGML_CUDA_AI23_ID_REF=0 (opt-in): MUL_MAT_ID over AIT2_U / AIT3_U expert stacks runs the device-routed IMMA kernels (mmv-ID / GEMM-ID):
// the reference path routes on the host (stream sync, no CUDA graphs) and runs one f32 SGEMV per (slot, token) pair,
// which made a prompt batch over an AI+ expert bank several times slower than the IQ expert stack it replaces.
// Default (unset or 1) keeps the reference path for MUL_MAT_ID; dense MUL_MAT keeps ai4_ref_only_type.
static bool ai4_id_ref_only_type(ggml_type t) {
    static const bool id_ref = ai4_env_auto_bool("GGML_CUDA_AI23_ID_REF", false, true);
    if (ggml_ai4v2_rate(t) != 0) {
        return false;
    }
    if (t == GGML_TYPE_AIT2_U || t == GGML_TYPE_AIT2P_U || t == GGML_TYPE_AIT3_U) {
        return id_ref && ai4_ref_only_type(t);
    }
    return ai4_ref_only_type(t);
}

// Pairs whose expert id is outside [0, n_expert) are skipped by the routing (an expert bank marks the slots another bank
// serves with -1); their dst columns are written as zeros so the routing-weight product downstream stays finite.
// grid (n_tok), block 256: one block per token checks its n_used ids and zeroes the skipped columns.
static __global__ void __launch_bounds__(256) k_ai4_zero_skipped(const char * __restrict__ ids, int64_t nb0, int64_t nb1,
                                                                   int n_used, int n_expert, int M, float * __restrict__ Y) {
    const int t = blockIdx.x;
    for (int u = 0; u < n_used; ++u) {
        const int e = *(const int *) (ids + u*nb0 + t*nb1);
        if (e >= 0 && e < n_expert) {
            continue;
        }
        float * y = Y + ((int64_t) t*n_used + u)*M;
        for (int i = threadIdx.x; i < M; i += blockDim.x) {
            y[i] = 0.0f;
        }
    }
}

// Skipped ids only come from an expert bank; without one the zeroing launch is left out (no change to other models).
static bool ai4_id_skip_on() {
    static const bool forced = ai4_env_int("GGML_CUDA_AI_ID_SKIP_ZERO", nullptr, 0) != 0;
    return forced || ggml_moe_bank_any() || ggml_moe_bucket_split_any();
}

static void ai4_zero_skipped(const ggml_tensor * ids, int n_used, int n_tok, int n_expert, int M, float * Y, cudaStream_t stream, bool force = false) {
    if (!force && !ai4_id_skip_on()) {
        return;
    }
    for (int t0 = 0; t0 < n_tok; t0 += 65535) {
        const int nt = std::min(65535, n_tok - t0);
        k_ai4_zero_skipped<<<nt, 256, 0, stream>>>((const char *) ids->data + (int64_t) t0*ids->nb[1], ids->nb[0], ids->nb[1],
                                                   n_used, n_expert, M, Y + (int64_t) t0*n_used*M);
    }
}

static void ai4_reconstruct_any(const void * src, float * W, int64_t K, int64_t M, cudaStream_t stream, ggml_type t) {
    GGML_ASSERT(aik_reconstruct_rate<float>(ggml_ai4_rate(t), src, W, K, M, true, stream,
                                          ggml_ai4_trellis_mul(t), ggml_ai4v2_chunks(t)));
}

// fork AIPFIX ONEPATH check: the f32 image [M][K] of an AI+ unit matrix in the original basis (reference only)
void ggml_cuda_moe_ai_reconstruct(const void * src, ggml_type type, float * W, int64_t K, int64_t M, cudaStream_t stream) {
    ai4_reconstruct_any(src, W, K, M, stream, type);
}

static bool ai4_fast_ok(const ggml_backend_cuda_context & ctx) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    return !ai4_ref() && GGML_CUDA_CC_IS_NVIDIA(cc) && ampere_mma_available(cc);
}

// Largest multiple of 16 rows whose f32 image fits in the cap, in [16, M]. SLAB_ROWS wins over the MiB cap.
// SLAB_MIB <= 0 (or K == 0) is the old whole-tensor buffer. A reconstruct launch puts one 16-row group on
// gridDim.y, so a slab is also clamped to 65535 groups; the whole-tensor A/B path is not.
static int64_t ai4_ref_slab_rows(int64_t M, int64_t K) {
    static const int rows = ai4_env_int("GGML_CUDA_AI4_REF_SLAB_ROWS", nullptr, 0);
    static const int mib  = ai4_env_int("GGML_CUDA_AI4_REF_SLAB_MIB", nullptr, 256);
    const int64_t grid_max = (int64_t) 65535 * 16;
    if (rows > 0) {
        const int64_t r = ((int64_t) rows / 16) * 16;
        if (r >= 16) {
            return std::min<int64_t>(r, std::min<int64_t>(M, grid_max));
        }
    }
    if (mib <= 0 || K <= 0 || K > INT64_MAX / (int64_t) sizeof(float)) {
        return M;
    }
    const int64_t cap = (int64_t) mib << 20;
    const int64_t nb  = K * (int64_t) sizeof(float);
    int64_t n = (cap / nb) / 16 * 16;
    if (n < 16) {
        n = 16;
    }
    return std::min<int64_t>(n, std::min<int64_t>(M, grid_max));
}

// Reference SGEMM in row slabs so the f32 reconstruct buffer is one slab, not M*K. The pool keeps its high-water
// mark, and a whole output head (M ~ 2.5e5, K = 5120) was ~4.8 GiB. xe (T x K), when used, is built once.
// Weights are consecutive 16-row slabs (ggml-ai4.h); rotation is along K inside a row, so it does not cross a
// slab boundary. Byte offset m0 * ggml_row_size is therefore exactly rows [m0, m0+mm). dst is column-major
// M x T: ldc stays M and the C pointer moves by m0 elements. use_any: the final fallback's original-basis reconstruct
// (ai4_reconstruct_any); otherwise aik_reconstruct_rate in the basis emul selects.
static void ai4_ref_gemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                         const float * X, float * Y, int64_t M, int64_t T, int64_t K, bool emul, bool use_any) {
    if (M == 0 || T == 0) {
        return;
    }
    GGML_ASSERT(M > 0 && T > 0 && K >= 0);
    GGML_ASSERT(M <= (int64_t) INT32_MAX && T <= (int64_t) INT32_MAX && K <= (int64_t) INT32_MAX);   // cuBLAS takes int
    GGML_ASSERT(!(use_any && emul));
    const int64_t rows = ai4_ref_slab_rows(M, K);
    GGML_ASSERT(rows >= 16 && rows % 16 == 0 && K <= INT64_MAX / rows);
    GGML_ASSERT(!emul || K <= 0 || T <= INT64_MAX / K);
    const int id = ggml_cuda_get_device();
    cudaStream_t stream = ctx.stream();
    // One buffer, live for the whole loop. Same stream: slab i's SGEMM is queued before slab i+1 overwrites it.
    const int64_t nw = rows * K > 0 ? rows * K : (int64_t) 1;   // K == 0: keep the pool off a zero-byte alloc
    const int64_t nx = emul && K > 0 ? T * K : (int64_t) 1;
    GGML_ASSERT((uint64_t) nw <= SIZE_MAX / sizeof(float) && (uint64_t) nx <= SIZE_MAX / sizeof(float));
    ggml_cuda_pool_alloc<float> w(ctx.pool(id), (size_t) nw);
    ggml_cuda_pool_alloc<float> xe(ctx.pool(id), (size_t) nx);
    if (emul) {
        aik_act_emul_launch(X, xe.get(), K, T, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    const float * B = emul ? xe.get() : X;
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
    const int64_t row_bytes = (int64_t) ggml_row_size(src0->type, K);
    GGML_ASSERT(row_bytes == (int64_t) src0->nb[1]);   // contiguous: nominal row size is the slab stride / 16
    GGML_ASSERT(row_bytes <= 0 || M <= INT64_MAX / row_bytes);
    const uint8_t * base = (const uint8_t *) src0->data;
    for (int64_t m0 = 0; m0 < M; ) {
        const int64_t mm = std::min<int64_t>(rows, M - m0);
        GGML_ASSERT(mm > 0 && mm % 16 == 0);   // last slab may be shorter than rows, still a whole number of groups
        const void * src = base + (size_t) (m0 * row_bytes);
        if (use_any) {
            ai4_reconstruct_any(src, w.get(), K, mm, stream, src0->type);
        } else {
            GGML_ASSERT(aik_reconstruct_rate<float>(ggml_ai4_rate(src0->type), src, w.get(), K, mm, !emul, stream,
                                                    ggml_ai4_trellis_mul(src0->type), ggml_ai4v2_chunks(src0->type)));
        }
        // C(mm x T) at row m0 of the M x T result. ldc = M, so column t lands at Y[t*M + m0].
        CUBLAS_CHECK(cublasSgemm(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                                 (int) mm, (int) T, (int) K,
                                 &alpha, w.get(), (int) K,
                                         B, (int) K,
                                 &beta,  Y + m0, (int) M));
        m0 += mm;
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_ai4_id_needs_sync(int cc, ggml_type t) {
    return ai4_ref() || ai4_id_ref_only_type(t) || !GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc);
}

bool ggml_cuda_ai4_supported(const ggml_tensor * op) {
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    // MUL_MAT_ID: each expert's rows must be dense, but experts may sit nb[2] apart (the host expert arena interleaves
    // one expert's up/gate/down, so nb[2] spans all three). Every ID kernel addresses experts as W + e*nb[2]. Rejecting
    // that stride sent prompt-size AI+ MUL_MAT_IDs from the arena to the CPU backend while 3XS ones were offloaded.
    const bool a_rows_dense = a->nb[0] == ggml_type_size(a->type) && a->nb[1] == ggml_row_size(a->type, a->ne[0]) &&
        a->nb[2] >= a->nb[1]*a->ne[1] && a->nb[2] % 16 == 0 && a->nb[3] == a->nb[2]*a->ne[2];
    const bool a_ok = op->op == GGML_OP_MUL_MAT_ID ? a_rows_dense : ggml_is_contiguous(a);
    if (b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || a->ne[0] % 128 != 0 || a->ne[1] % 16 != 0 ||
            (ggml_ai4v2_rate(a->type) != 0 && a->ne[0] % (128*ggml_ai4v2_chunks(a->type)) != 0) || a->ne[3] != 1 || !a_ok || !ggml_is_contiguous(b) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        return a->ne[2] == 1;
    }
    if (op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = op->src[2];
        return ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) && a->ne[2] <= ai4k::IDS_MAX_EXPERT &&
               b->ne[2] == ids->ne[1] && (b->ne[1] == 1 || b->ne[1] == ids->ne[0]) && b->ne[3] == 1;
    }
    return false;
}

void ggml_cuda_mul_mat_ai4(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ai4_is_type(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst));
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);

    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    GGML_ASSERT(K % 128 == 0 && M % 16 == 0);
    GGML_ASSERT(src1->ne[0] == K && dst->ne[0] == M);
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];

    if (ai4_ref_only_type(src0->type)) {
        ggml_cuda_path_log("ai4-ref", src0, T);   // KLM-TYPECOV (GGML_CUDA_PATH_LOG=1)
        // rate-k reference: rotated-basis reconstruct x int8-emulated rotated activations (the W4A8 path's arithmetic up to
        // summation order); GGML_CUDA_AI4_REF=1: original basis x f32 activations. Slabbed so the f32 buffer stays bounded.
        ai4_ref_gemm(ctx, src0, (const float *) src1->data, (float *) dst->data, M, T, K, !ai4_ref(), false);
        return;
    }

    if (ai4_fast_ok(ctx)) {
        if (src0->type == GGML_TYPE_AIT5_U && ggml_cuda_ait5a16_mul_mat(ctx, src0, src1, dst)) {
            GGML_CUDA_PATH_FAM("ait5a16", "mul_mat", src0, T);
            return;
        }
        const int rate = ggml_ai4_rate(src0->type);
        // With very few outputs, activation quantization can dominate the output norm.
        // Keep these small products in f32 without changing the normal matrix kernels.
        if ((rate == 2 || rate == 3) && M > 0 && M <= 128 && T > 0 && T <= 128/M) {
            // reconstruct + cuBLAS SGEMM on purpose (activation quantization would dominate the output norm): a reference path, allow-listed in tests/typecov-allow.txt
            GGML_CUDA_PATH_FAM("ai4-smallm-ref", "mul_mat", src0, T);
            ai4_ref_gemm(ctx, src0, (const float *) src1->data, (float *) dst->data, M, T, K, false, false);
            return;
        }
        // quantize_act's float4 loads need 16-B aligned rows (K % 128 == 0 keeps every row aligned)
        GGML_ASSERT(((uintptr_t) src1->data & 15) == 0);
        // the GEMM puts token tiles on gridDim.y: run longer batches in 65535-token pieces
        for (int64_t t0 = 0; t0 < T; t0 += 65535) {
            const int nt = (int) std::min<int64_t>(65535, T - t0);
            ai4_mul_mat_fast(ctx, src0->type, (const uint8_t *) src0->data, (const float *) src1->data + t0*K,
                            (float *) dst->data + t0*M, (int) M, nt, (int) K, T <= 65535 && dst->src[1] == src1 ? src1 : nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // pre-Ampere, or GGML_CUDA_AI4_REF=1 on a type that has kernels: original-basis reconstruct + SGEMM, same slabs
    ggml_cuda_path_log("ai4-ref", src0, T);   // KLM-TYPECOV: this final fallback was not logged before
    ai4_ref_gemm(ctx, src0, (const float *) src1->data, (float *) dst->data, M, T, K, false, true);
}

// [INKDENSE] GGML_CUDA_AI_MMV_GROUP: dense decode products (N <= 8) of one unit layout and K that share their activations run
// as one grouped mmv launch with one activation quantize (ai4k::mmv_grp). Taken only where each member alone would run the
// default mmv kernel (stages 2, register activations, 4 warps x 6 blocks): the outputs are then bitwise equal to the
// ungrouped launches. Returns false (nothing launched) when any member would take another path.
static_assert(GGML_CUDA_AI4_GRP_MAX == ai4k::MMV_GRP_MAX, "group size");

// [OPT9] GGML_CUDA_AI_MMV_GROUP_SPEC=1: the same groups at 9..32 tokens (MTP / DSpark verify widths), any of the 11 AI+
// unit layouts: one shared PLAIN prep (ai_prep_cache, so a fused RMS_NORM+MUL prep is reused) and one
// ai4fuse::launch_mmv_grp_spec_ai4 launch. fp32 sums in another order than the single-product kernels (gemm / MIDT /
// Ampere width), so not bitwise equal to them. Returns -1 when the width is not 9..32 (the INKDENSE path decides),
// else whether it launched.
static int ai4_mmv_group_spec(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n) {
    const ggml_tensor * src1 = dsts[0]->src[1];
    const int64_t N = src1->ne[1]*src1->ne[2]*src1->ne[3];
    if (N < 9 || N > 32) {
        return -1;
    }
    if (ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_DENSE_AI)) {
        return 0;   // W-WSTABLE-AI: single products, which wstable-ai.cu slices like a <= 8-token verify
    }
    const ggml_type t = dsts[0]->src[0]->type;
    const int64_t K = dsts[0]->src[0]->ne[0];
    if (!ai4_is_type(t) || ai4_ref_only_type(t)) {
        return 0;
    }
    if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || src1->ne[0] != K || K % 128 != 0 || K > INT32_MAX ||
            (ggml_ai4v2_rate(t) != 0 && K % (128*ggml_ai4v2_chunks(t)) != 0) || ((uintptr_t) src1->data & 15) != 0) {
        return 0;
    }
    ai4k::mmv_group grp = {};
    grp.n = n;
    int blocks = 0;
    for (int j = 0; j < n; ++j) {
        const ggml_tensor * d = dsts[j];
        const ggml_tensor * w = d->src[0];
        if (d->src[1] != src1 || w->type != t || w->ne[0] != K || w->ne[2] != 1 || w->ne[3] != 1 ||
                !ggml_is_contiguous(w) || !ggml_is_contiguous(d) || d->type != GGML_TYPE_F32 ||
                w->ne[1] % 16 != 0 || w->ne[1] <= 128 || d->ne[0] != w->ne[1] || ggml_nelements(d) != w->ne[1]*N) {
            return 0;
        }
        grp.W[j]  = (const uint8_t *) w->data;
        grp.Y[j]  = (float *) d->data;
        grp.M[j]  = (int) w->ne[1];
        grp.s0[j] = blocks;
        blocks += (int) (w->ne[1]/16);
    }
    grp.s0[n] = blocks;
    for (int j = n + 1; j <= ai4k::MMV_GRP_MAX; ++j) {
        grp.s0[j] = blocks;
    }
    const int xsh = K % 256 == 0 ? 1 : 0;
    ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
    ggml_cuda_pool_alloc<float>  sa(ctx.pool());
    int8_t * qp = nullptr;
    float  * sp = nullptr;
    ai4_prep(ctx, src1, (const float *) src1->data, N, (int) K, xsh, AI4_PREP_PLAIN, qa, sa, qp, sp);
    ai4fuse::launch_mmv_grp_spec_ai4(ai4_lay_of(t), xsh, grp, qp, sp, (int) N, (int) K, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    ctx.fusion_stats.ai_mmv_group_spec++;
    return 1;
}

bool ggml_cuda_mul_mat_ai4_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n) {
    if (n < 2 || n > ai4k::MMV_GRP_MAX || !ai4_fast_ok(ctx)) {
        return false;
    }
    if (ggml_cuda_ai_mmv_group_spec_enabled()) {
        const int r = ai4_mmv_group_spec(ctx, dsts, n);
        if (r >= 0) {
            return r != 0;
        }
    }
    const ggml_tensor * src1 = dsts[0]->src[1];
    const ggml_type t = dsts[0]->src[0]->type;
    const int64_t K = dsts[0]->src[0]->ne[0];
    if (t != GGML_TYPE_AIT4_U && t != GGML_TYPE_AIT5_U && t != GGML_TYPE_AIT2_U && t != GGML_TYPE_AIT3_U) {
        return false;
    }
    if (t == GGML_TYPE_AIT5_U && !ggml_cuda_ait5a16_enabled() && ggml_cuda_ai5_verify_fast_enabled() && !ai4_ref_only_type(t)) {
        const int64_t N = src1->ne[1]*src1->ne[2]*src1->ne[3];
        if (n >= 2 && n <= 8 && N >= 1 && N <= 8 && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) &&
                src1->ne[0] == K && K % 128 == 0 && K <= INT32_MAX && ((uintptr_t) src1->data & 15) == 0) {
            bool ok = true;
            for (int j = 0; j < n; ++j) {
                const ggml_tensor * d = dsts[j];
                const ggml_tensor * w = d->src[0];
                if (d->src[1] != src1 || w->type != t || w->ne[0] != K || w->ne[2] != 1 || w->ne[3] != 1 ||
                        !ggml_is_contiguous(w) || !ggml_is_contiguous(d) || d->type != GGML_TYPE_F32 ||
                        w->ne[1] <= 0 || w->ne[1] % 16 != 0 || d->ne[0] != w->ne[1] || ggml_nelements(d) != w->ne[1]*N) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                const int xsh = K % 256 == 0 ? 1 : 0;
                ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
                ggml_cuda_pool_alloc<float>  sa(ctx.pool());
                int8_t * qp = nullptr;
                float  * sp = nullptr;
                ai4_prep(ctx, src1, (const float *) src1->data, N, (int) K, xsh, AI4_PREP_PLAIN, qa, sa, qp, sp);
                if (ggml_cuda_ai5_verify_fast_group_try(ctx, dsts, n, qp, sp, (int) N, (int) K, xsh)) {
                    return true;
                }
            }
        }
    }
    // decode-fast (default ON) takes every member of a group on Ampere (same N <= 8, M % 16, K % 128 guards):
    // leave them to the single path so grouped layers get decode-fast too (GGML_CUDA_AI4_DECODE_FAST=0 restores grouping;
    // GGML_CUDA_AI4_DF_GROUP_BAIL=0 keeps the rc7 grouped launch with decode-fast on elsewhere, for A/B)
    static const bool df_bail = ai4_env_int("GGML_CUDA_AI4_DF_GROUP_BAIL", nullptr, 1) != 0;
    if ((df_bail && ggml_cuda_ai4_decode_fast_enabled()) || (t == GGML_TYPE_AIT5_U && ggml_cuda_ait5a16_enabled())) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE) {
            return false;
        }
    }
    if (ai4_ref_only_type(t) || ai4_mmv_stages() != 2 || ai4_mmv_xsmem()) {
        return false;
    }
    const rpb_ai4_mmv knobs = ai4_mmv_knobs();
    if (knobs.warps != rpb_ai4_warps_default || knobs.minb != rpb_ai4_minb_default) {
        return false;
    }
    if ((t == GGML_TYPE_AIT2_U || t == GGML_TYPE_AIT3_U) && ai4_mmvr_on()) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || src1->ne[0] != K || K % 128 != 0 ||
            ((uintptr_t) src1->data & 15) != 0) {
        return false;
    }
    const int64_t N = src1->ne[1]*src1->ne[2]*src1->ne[3];
    if (N < 1 || N > 8) {
        return false;
    }
    if (t == GGML_TYPE_AIT4_U && ai4_ampere_sms(ctx) && ai4_ampere_mmv((int) N)) {
        return false;   // AMPERE_MMV_MIN_N <= 8: the single path takes ai4_ampere_width
    }
    static const int small_splits = ai4_env_int("GGML_CUDA_AI23_SMALL_SPLIT", nullptr, 0);
    if ((t == GGML_TYPE_AIT2_U || t == GGML_TYPE_AIT3_U) && (K == 5120 || K == 17408) && (small_splits == 2 || small_splits == 4)) {
        return false;   // the single path takes ai23_small_split
    }
    ai4k::mmv_group grp = {};
    grp.n = n;
    int blocks = 0;
    for (int j = 0; j < n; ++j) {
        const ggml_tensor * d = dsts[j];
        const ggml_tensor * w = d->src[0];
        if (d->src[1] != src1 || w->type != t || w->ne[0] != K || w->ne[2] != 1 || w->ne[3] != 1 ||
                !ggml_is_contiguous(w) || !ggml_is_contiguous(d) || d->type != GGML_TYPE_F32 ||
                w->ne[1] % 16 != 0 || w->ne[1] <= 128 || d->ne[0] != w->ne[1] || ggml_nelements(d) != w->ne[1]*N) {
            return false;
        }
        grp.W[j]  = (const uint8_t *) w->data;
        grp.Y[j]  = (float *) d->data;
        grp.M[j]  = (int) w->ne[1];
        grp.s0[j] = blocks;
        blocks += (int) (w->ne[1]/16);
    }
    grp.s0[n] = blocks;
    for (int j = n + 1; j <= ai4k::MMV_GRP_MAX; ++j) {
        grp.s0[j] = blocks;
    }
    cudaStream_t stream = ctx.stream();
    const int xsh = K % 256 == 0 ? 1 : 0;
    ggml_cuda_pool_alloc<int8_t> q(ctx.pool(), (size_t) N*K);
    ggml_cuda_pool_alloc<float>  s(ctx.pool(), (size_t) N*(K >> (7 + xsh)));
    ai4_quantize_x((const float *) src1->data, N, (int) K, xsh, q.get(), s.get(), stream);
    switch (ai4_lay_of(t)*2 + xsh) {
#define AI4_GRP(L) \
        case L*2:     ai4k::launch_mmv_grp<2, 6, true, L, 0>(grp, q.get(), s.get(), (int) N, (int) K, stream); break; \
        case L*2 + 1: ai4k::launch_mmv_grp<2, 6, true, L, 1>(grp, q.get(), s.get(), (int) N, (int) K, stream); break;
        AI4_GRP(ai4k::LAY_AIT4_U)
        AI4_GRP(ai4k::LAY_AIT5_U)
        AI4_GRP(ai4k::LAY_AIT2_U)
        AI4_GRP(ai4k::LAY_AIT3_U)
#undef AI4_GRP
        default: GGML_ABORT("ai4 mmv group layout");
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// -------------------------------------------------------------------------------------------------
// [OPT9] fused activation preps and the dense gate + up + GLU (kernels in ai4-fuse.cu)
// -------------------------------------------------------------------------------------------------

static int ai4_glu_op_tag(ggml_glu_op op) {
    switch (op) {
        case GGML_GLU_OP_SWIGLU:       return ai4fuse::GLU_SWIGLU;
        case GGML_GLU_OP_GEGLU:        return ai4fuse::GLU_GEGLU;
        case GGML_GLU_OP_SWIGLU_OAI:   return ai4fuse::GLU_SWIGLU_OAI;
        case GGML_GLU_OP_SWIGLU_CLAMP: return ai4fuse::GLU_SWIGLU_CLAMP;
        default:                       return -1;
    }
}
static_assert(ai4fuse::PREP_PLAIN == AI4_PREP_PLAIN && ai4fuse::PREP_SWAP8 == AI4_PREP_SWAP8 &&
              ai4fuse::PREP_XPERM == AI4_PREP_XPERM && ai4fuse::PREP_LINEAR == AI4_PREP_LINEAR, "prep variants");

int ggml_cuda_ai_prep_variant_for(const ggml_backend_cuda_context & ctx, const ggml_tensor * op) {
    if (op == nullptr || (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) ||
            op->src[0] == nullptr || op->src[1] == nullptr) {
        return -1;
    }
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return -1;
    }
    if (op->op == GGML_OP_MUL_MAT && ggml_cuda_aif25_supported(op)) {
        return AI4_PREP_LINEAR;
    }
    if (!ai4_is_type(w->type) || !ggml_cuda_ai4_supported(op) || !ai4_fast_ok(ctx)) {
        return -1;
    }
    if (op->op == GGML_OP_MUL_MAT_ID) {
        if (ai4_id_ref_only_type(w->type)) {
            return -1;
        }
        static const bool fused_x = ai4_env_int("GGML_CUDA_AI23_FUSED_X", nullptr, 0) != 0;
        if (fused_x && op->src[2] != nullptr && op->src[2]->ne[1] == 1) {
            return -1;   // FUSED_X reads the f32 activation directly at n_tok == 1
        }
        return AI4_PREP_PLAIN;
    }
    if (ai4_ref_only_type(w->type)) {
        return -1;
    }
    const int64_t K = w->ne[0];
    const int64_t M = w->ne[1];
    const int64_t N = x->ne[1]*x->ne[2]*x->ne[3];
    if (N <= 0 || N > AI4_PREP_FUSED_MAX_ROWS || M <= 0 || K <= 0) {
        return -1;
    }
    const int rate = ggml_ai4_rate(w->type);
    if ((rate == 2 || rate == 3) && M <= 128 && N <= 128/M) {
        return -1;   // the small-M f32 reference product
    }
    if (w->type == GGML_TYPE_AIT2P_U) {
        return AI4_PREP_PLAIN;
    }
    const ai4_dense_prep_sel sel = ai4_dense_prep_select(w->type, (int) M, (int) N, (int) K, ai4_ampere_sms(ctx));
    return sel.swap8 ? AI4_PREP_SWAP8 : sel.xperm ? AI4_PREP_XPERM : AI4_PREP_PLAIN;
}

bool ggml_cuda_ai_rms_norm_mul_prep(ggml_backend_cuda_context & ctx, const ggml_tensor * norm, const ggml_tensor * mul,
                                    int variant) {
    if (norm == nullptr || mul == nullptr || norm->src[0] == nullptr) {
        return false;
    }
    if (ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_DENSE_AI)) {
        return false;   // W-WSTABLE-AI: a sliced consumer quantizes its own activations, so no fused prep at any width
    }
    const ggml_tensor * x     = norm->src[0];
    const ggml_tensor * gamma = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    if (gamma == nullptr || gamma == norm || x->type != GGML_TYPE_F32 || gamma->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            norm->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = mul->ne[0];
    const int64_t N = ggml_nrows(mul);
    if (K <= 0 || K > INT32_MAX || (K & 127) != 0 || N <= 0 || N > AI4_PREP_FUSED_MAX_ROWS ||
            x->ne[0] != K || ggml_nrows(x) != N || gamma->ne[0] != K || ggml_nrows(gamma) != 1 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(gamma) || !ggml_is_contiguous(mul)) {
        return false;
    }
    if (((uintptr_t) x->data & 15) != 0 || ((uintptr_t) gamma->data & 15) != 0 || ((uintptr_t) mul->data & 15) != 0) {
        return false;
    }
    const int xsh = K % 256 == 0 ? 1 : 0;
    int8_t * qp = nullptr;
    float  * sp = nullptr;
    if (!ai4_prep_reserve(ctx, mul, N, (int) K, xsh, variant, qp, sp)) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));
    ai4fuse::launch_rms_norm_mul_quantize_act_ai4((const float *) x->data, K, (const float *) gamma->data,
        (float *) mul->data, qp, sp, (int) K, (int) N, eps, xsh, variant, true, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    ctx.fusion_stats.ai_prep_runs++;
    ctx.fusion_stats.ai_fuse_norm_q++;
    return true;
}

bool ggml_cuda_ai_glu_prep(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, int variant) {
    if (glu == nullptr || glu->op != GGML_OP_GLU || glu->src[0] == nullptr || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_DENSE_AI)) {
        return false;   // W-WSTABLE-AI: as ggml_cuda_ai_rms_norm_mul_prep
    }
    const int glu_tag = ai4_glu_op_tag(ggml_get_glu_op(glu));
    if (glu_tag < 0) {
        return false;
    }
    const ggml_tensor * src0 = glu->src[0];
    const ggml_tensor * src1 = glu->src[1];
    if (src0->type != GGML_TYPE_F32 || !ggml_is_contiguous_1(src0) || src0->nb[0] != sizeof(float) ||
            !ggml_is_contiguous(glu)) {
        return false;
    }
    const int64_t K = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int64_t N = ggml_nrows(glu);
    if (K <= 0 || K > INT32_MAX || (K & 127) != 0 || N <= 0 || N > AI4_PREP_FUSED_MAX_ROWS ||
            glu->ne[0] != K || ggml_nrows(src0) != N) {
        return false;
    }
    if (src1 != nullptr && (src1->type != GGML_TYPE_F32 || !ggml_is_contiguous_1(src1) || src1->nb[0] != sizeof(float) ||
            src1->ne[0] != K || ggml_nrows(src1) != N)) {
        return false;
    }
    // the kernel walks rows by one stride: dims 1..3 of each source must be one run of rows
    for (const ggml_tensor * t : { src0, src1 }) {
        if (t != nullptr && (t->nb[2] != t->nb[1]*t->ne[1] || t->nb[3] != t->nb[2]*t->ne[2])) {
            return false;
        }
    }
    const int xsh = K % 256 == 0 ? 1 : 0;
    const int32_t swapped = ggml_get_op_params_i32(glu, 1);
    const float alpha = ggml_get_op_params_f32(glu, 2);
    const float limit = ggml_get_op_params_f32(glu, 3);
    const float * gate_p = (const float *) src0->data;
    const float * up_p   = (const float *) (src1 ? src1->data : src0->data);
    if ((src0->nb[1] & 15) != 0 || (src1 != nullptr && (src1->nb[1] & 15) != 0)) {
        return false;
    }
    const int64_t s_gate = (int64_t) (src0->nb[1] / sizeof(float));
    const int64_t s_up   = (int64_t) ((src1 ? src1->nb[1] : src0->nb[1]) / sizeof(float));
    if (src1 == nullptr) {
        gate_p += swapped ? K : 0;
        up_p   += swapped ? 0 : K;
    } else if (swapped) {
        return false;   // the split form with swapped operands: leave it to the unfused GLU
    }
    if (((uintptr_t) gate_p & 15) != 0 || ((uintptr_t) up_p & 15) != 0 || ((uintptr_t) glu->data & 15) != 0) {
        return false;
    }
    int8_t * qp = nullptr;
    float  * sp = nullptr;
    if (!ai4_prep_reserve(ctx, glu, N, (int) K, xsh, variant, qp, sp)) {
        return false;
    }
    ai4fuse::launch_swiglu_quantize_act_ai4(gate_p, s_gate, up_p, s_up, (float *) glu->data, qp, sp, (int) K, (int) N,
        xsh, variant, true, glu_tag, alpha, limit, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    ctx.fusion_stats.ai_prep_runs++;
    ctx.fusion_stats.ai_fuse_glu_q++;
    return true;
}

bool ggml_cuda_mul_mat_ai4_dense_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                                     ggml_tensor * glu, const ggml_tensor * down_next) {
    if (gate == nullptr || up == nullptr || glu == nullptr || !ai4_fast_ok(ctx)) {
        return false;
    }
    if (ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_DENSE_AI)) {
        return false;   // W-WSTABLE-AI: gate / up stay single products at every width (sliced at 9..64 tokens)
    }
    if (gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (glu->src[0] != gate || glu->src[1] != up || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const int glu_tag = ai4_glu_op_tag(ggml_get_glu_op(glu));
    if (glu_tag < 0) {
        return false;
    }
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * src1 = gate->src[1];
    if (wg == nullptr || wu == nullptr || src1 == nullptr || up->src[1] != src1) {
        return false;
    }
    const ggml_type t = wg->type;
    if (wu->type == t && ggml_is_aif25_v3(t)) {
        return ggml_cuda_aif25_v3_dense_glu_try(ctx, gate, up, glu);
    }
    if (wu->type != t || !ai4_is_type(t) || ai4_ref_only_type(t)) {
        return false;
    }
    const int64_t K = wg->ne[0];
    const int64_t M = wg->ne[1];
    const int64_t N = src1->ne[1]*src1->ne[2]*src1->ne[3];
    if (N < 1 || N > AI4_PREP_FUSED_MAX_ROWS || K <= 0 || K > INT32_MAX || (K & 127) != 0 || M <= 128 || M > INT32_MAX ||
            (M & 15) != 0 || (ggml_ai4v2_rate(t) != 0 && K % (128*ggml_ai4v2_chunks(t)) != 0) ||
            wu->ne[0] != K || wu->ne[1] != M || wg->ne[2] != 1 || wg->ne[3] != 1 ||
            wu->ne[2] != 1 || wu->ne[3] != 1 || src1->ne[0] != K ||
            gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
            glu->ne[0] != M || ggml_nelements(glu) != M*N ||
            src1->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(wg) || !ggml_is_contiguous(wu) ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(glu) ||
            ((uintptr_t) src1->data & 15) != 0) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int xsh_in = K % 256 == 0 ? 1 : 0;
    const int lay    = ai4_lay_of(t);
    const float alpha = ggml_get_op_params_f32(glu, 2);
    const float limit = ggml_get_op_params_f32(glu, 3);

    ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
    ggml_cuda_pool_alloc<float>  sa(ctx.pool());
    int8_t * xq_in = nullptr;
    float  * xs_in = nullptr;
    ai4_prep(ctx, src1, (const float *) src1->data, N, (int) K, xsh_in, AI4_PREP_PLAIN, qa, sa, xq_in, xs_in);

    // with GGML_CUDA_AI_FUSE_ACT: the same launch also writes the down product's PLAIN activation (H256 / H128 + int8)
    // into ai_prep_cache. The f32 GLU output is always written as well.
    if (down_next != nullptr && (M & 127) == 0 && ggml_cuda_ai_fuse_act_enabled()) {
        const int xsh_out = M % 256 == 0 ? 1 : 0;
        const int min_m   = xsh_out ? 4096 : 2048;   // >= 16 CTAs along M
        int8_t * xq_out = nullptr;
        float  * xs_out = nullptr;
        if (M >= min_m && ggml_cuda_ai_prep_variant_for(ctx, down_next) == AI4_PREP_PLAIN &&
                ai4_prep_reserve(ctx, glu, N, (int) M, xsh_out, AI4_PREP_PLAIN, xq_out, xs_out)) {
            ai4fuse::launch_dense_gate_up_glu_q8_ai4(lay, xsh_in, xsh_out, glu_tag, true,
                (const uint8_t *) wg->data, (const uint8_t *) wu->data, xq_in, xs_in, (float *) glu->data, xq_out, xs_out,
                (int) M, (int) N, (int) K, alpha, limit, stream);
            CUDA_CHECK(cudaGetLastError());
            ctx.fusion_stats.ai_prep_runs++;
            ctx.fusion_stats.ai_fuse_dense_glu_q8++;
            return true;
        }
    }
    ai4fuse::launch_dense_gate_up_glu_ai4(lay, xsh_in, glu_tag, (const uint8_t *) wg->data, (const uint8_t *) wu->data,
        xq_in, xs_in, (float *) glu->data, (int) M, (int) N, (int) K, alpha, limit, stream);
    CUDA_CHECK(cudaGetLastError());
    ctx.fusion_stats.ai_fuse_dense_glu++;
    return true;
}

// GGML_CUDA_AI4_MMVID_PAIRS = P > 0: MUL_MAT_ID also takes the mmv-ID kernel (tiles of <= 8 pairs) past n_tok = 8 while the
// expected pairs per active expert (uniform top-k routing estimate from the shapes, no host sync) is <= P. Sparse MoE batches
// (512 experts top-10: about 1.05 pairs per active expert at 16 tokens) then read each active expert once at the decode kernel's
// bandwidth instead of running a 64-wide GEMM tile that is 1/64 full. 0 (default) = the n_tok <= 8 rule.
static int ai4_mmvid_pairs() {
    static const int v = ai4_env_int("GGML_CUDA_AI4_MMVID_PAIRS", nullptr, 0);
    return v;
}
static int ai23_id_bn() {
    static const int bn = [] {
        const int v = ai4_env_int("GGML_CUDA_AI23_ID_BN", nullptr, 0);
        if (v == 0 || v == 32 || v == 64 || v == 128) {
            return v;
        }
        GGML_LOG_WARN("invalid GGML_CUDA_AI23_ID_BN; using automatic tile width (expected 32, 64 or 128)\n");
        return 0;
    }();
    return bn;
}
static bool ai4_mmvid_route(int n_tok, int n_used, int n_expert, int rate) {
    if (n_tok <= 8) {
        return true;
    }
    const int p = getenv("GGML_CUDA_AI4_MMVID_PAIRS") ? ai4_mmvid_pairs() :
        (((ai4_ai23_tuned() && (rate == 2 || rate == 3)) || (ai4_aikern() && rate >= 2 && rate <= 4)) ? 4 : 0);
    if (p <= 0 || n_expert <= 0) {
        return false;
    }
    const double act = n_expert*(1.0 - std::pow(1.0 - (double) n_used/n_expert, (double) n_tok));
    return (double) n_used*n_tok <= p*act;
}

// fork: reuse dense staging and fragment schedules without changing routed rows or K order.
template <int BN, int STAGES, int LAY, int XSH, int SLABS = ai4k::GEMM_SLABS>
static void ai23_launch_id_shape(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int K,
                                  cudaStream_t stream, const ai4k::idmap & idm, int max_tiles) {
    static const bool fixed_load = ai4_env_int("GGML_CUDA_AI23_ID_FIXED_LOAD", nullptr, 0) != 0;
    static const bool j_major = ai4_env_int("GGML_CUDA_AI23_ID_J_MAJOR", nullptr, 0) != 0;
    if (j_major) {
        if (fixed_load) {
            ai23_launch_gemm<BN, STAGES, 4, LAY, XSH, true, 1, SLABS,
                            false, 1, false, true, false, false, false, false, true>(
                    W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
        } else {
            ai23_launch_gemm<BN, STAGES, 4, LAY, XSH, true, 1, SLABS,
                            false, 1, false, true>(
                    W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
        }
        return;
    }
    if (fixed_load) {
        ai23_launch_gemm<BN, STAGES, 4, LAY, XSH, true, 1, SLABS,
                        false, 1, false, false, false, false, false, false, true>(
                W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
    } else {
        ai23_launch_gemm<BN, STAGES, 4, LAY, XSH, true, 1, SLABS>(
                W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
    }
}

template <int BN, int LAY, int XSH>
static void ai23_launch_id_gemm(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int K,
                                 cudaStream_t stream, const ai4k::idmap & idm, int max_tiles) {
    if constexpr (ai4k::lay_rate<LAY>() == 2 || ai4k::lay_rate<LAY>() == 3) {
        static const int stages = [] {
            const int v = ai4_env_int("GGML_CUDA_AI23_ID_STAGES", nullptr, 3);
            if (v == 2 || v == 3) {
                return v;
            }
            GGML_LOG_WARN("invalid GGML_CUDA_AI23_ID_STAGES; using 3 (expected 2 or 3)\n");
            return 3;
        }();
        static const int slabs = [] {
            const int v = ai4_env_int("GGML_CUDA_AI23_ID_SLABS", nullptr, 8);
            if (v == 4 || v == 8) {
                return v;
            }
            GGML_LOG_WARN("invalid GGML_CUDA_AI23_ID_SLABS; using 8 (expected 4 or 8)\n");
            return 8;
        }();
        if (slabs == 4) {
            if (stages == 2) {
                ai23_launch_id_shape<BN, 2, LAY, XSH, 4>(W, q, s, Y, M, K, stream, idm, max_tiles);
            } else {
                ai23_launch_id_shape<BN, 3, LAY, XSH, 4>(W, q, s, Y, M, K, stream, idm, max_tiles);
            }
            return;
        }
        if (stages == 2) {
            ai23_launch_id_shape<BN, 2, LAY, XSH>(W, q, s, Y, M, K, stream, idm, max_tiles);
            return;
        }
    }
    if constexpr (ai4k::lay_rate<LAY>() == 2 || ai4k::lay_rate<LAY>() == 3) {
        ai23_launch_id_shape<BN, 3, LAY, XSH>(W, q, s, Y, M, K, stream, idm, max_tiles);
    } else if constexpr (ai4k::lay_rate<LAY>() == 4 && BN >= 64) {
        // INKPF3: opt-in rate-4 (AIT4_U) expert prefill shapes for a perf sweep; unset = the default launch below
        static const int s4 = ai4_env_int("GGML_CUDA_AI4_ID_SHAPE", nullptr, 0);   // 0 default, 1 slabs4, 2 stages2, 3 both
        if (s4 >= 1 && s4 <= 3) {
            ai4_id_shape_engaged(s4, BN, M, K);
        }
        if (s4 == 1) {
            ai23_launch_gemm<BN, 3, 4, LAY, XSH, true, 1, 4>(W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
        } else if (s4 == 2) {
            ai23_launch_gemm<BN, 2, 4, LAY, XSH, true>(W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
        } else if (s4 == 3) {
            ai23_launch_gemm<BN, 2, 4, LAY, XSH, true, 1, 4>(W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
        } else {
            ai23_launch_gemm<BN, 3, 4, LAY, XSH, true>(W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
        }
    } else {
        ai23_launch_gemm<BN, 3, 4, LAY, XSH, true>(W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
    }
}

template <int LAY, int XSH>
static void ai4_mm_id_kernels(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int K, int n_tok,
                              int n_expert, int64_t n_pairs, const ai4k::idmap & idm, int bn, int max_tiles, cudaStream_t stream, int sms) {
    if constexpr (LAY == ai4k::LAY_AIT4_U) {
        if (sms && ai4_ampere_mmv_id(n_tok)) {
            ai4_ampere_width<LAY, XSH, true>(W, q, s, Y, M, 0, K, bn, sms, stream, idm, max_tiles);
            return;
        }
    }
    if (bn == ai4k::MMV_ID_BN) {
        // one mmv block row per token tile of <= 8 pairs (= per active expert unless ids repeat within a token, or past
        // n_tok = 8 under GGML_CUDA_AI4_MMVID_PAIRS: an expert with more pairs gets further tiles)
        GGML_UNUSED(n_tok);
        GGML_UNUSED(n_expert);
        GGML_UNUSED(n_pairs);
        if (ai4_mmvr_try<LAY, XSH, true>(W, q, s, Y, M, n_tok, K, stream, idm, max_tiles)) {
            return;
        }
        const rpb_ai4_mmv k = ai4_mmv_knobs();
        if (k.warps == rpb_ai4_warps_default && k.minb == rpb_ai4_minb_default) {
            ai4k::launch_mmv<2, 6, true, LAY, XSH, true>(W, q, s, Y, M, M, 0, K, stream, idm, max_tiles);
        } else {
            ai4_launch_mmv_tuned<LAY, XSH, true>(W, q, s, Y, M, 0, K, stream, k.warps, k.minb, idm, max_tiles);
        }
    } else if (bn == 32) {
        if constexpr (ai4k::lay_v2<LAY>() || ai4k::lay_rate<LAY>() == 2 || ai4k::lay_rate<LAY>() == 3) {
            ai23_launch_id_gemm<32, LAY, XSH>(W, q, s, Y, M, K, stream, idm, max_tiles);
        } else {
            GGML_ABORT("unsupported 32-column expert layout");
        }
    } else if (bn == 128) {
        if constexpr (LAY == ai4k::LAY_AIT4_U) {
            // opt-in (default off): only where gemm<128> would run, and not under the INKPF3 shape sweep override
            static const int s4_override = ai4_env_int("GGML_CUDA_AI4_ID_SHAPE", nullptr, 0);
            if (sms && s4_override == 0 && ai4_coop::env_coop128_enabled()) {
                ai4_coop::dispatch_coop128_ait4(W, q, s, Y, M, M, 0, K, XSH, true, idm, max_tiles, stream);
                return;
            }
        } else if constexpr (LAY == ai4k::LAY_AIT5_U) {
            // opt-in GGML_CUDA_AI5_COOP128=1 (default off), same placement rule as the AIT4_U coop128 above
            static const int s4_override = ai4_env_int("GGML_CUDA_AI4_ID_SHAPE", nullptr, 0);
            if (sms && s4_override == 0 && ai5_coop::env_coop128_enabled()) {
                ai5_coop::dispatch_coop128_ait5_id(W, q, s, Y, M, M, 0, K, XSH, idm, max_tiles, stream);
                return;
            }
        }
        ai23_launch_id_gemm<128, LAY, XSH>(W, q, s, Y, M, K, stream, idm, max_tiles);
    } else {
        if constexpr (LAY == ai4k::LAY_AIT4_U || LAY == ai4k::LAY_AIT3_U) {
            // AIT3_U: an explicit GGML_CUDA_AI23_ID_BN wins here too (same rule as the host tile choice below)
            const bool use_lowreg = (LAY == ai4k::LAY_AIT4_U) ? ai4_lowreg_id(n_tok) : (ai23_id_bn() == 0 && ai3_lowreg_id(n_tok));
            if (sms && use_lowreg) {
                if constexpr (LAY == ai4k::LAY_AIT3_U) {
                    static std::atomic<bool> said{false};
                    if (!said.exchange(true)) {
                        fprintf(stderr, "[ai3-lowreg-id] first launch: tokens=%d M=%d K=%d\n", n_tok, M, K);
                    }
                }
                ai4_turbo::launch_gemm_s8_lowreg<LAY, XSH, true>(W, q, s, Y, M, M, 0, K, stream, idm, max_tiles, sms);
                return;
            }
        } else if constexpr (LAY == ai4k::LAY_AIT5_U) {
            if (sms && ai5_lowreg_id(n_tok)) {
                g_ai5_lowreg_id_fires.fetch_add(1, std::memory_order_relaxed);
                ai4_turbo::launch_gemm_s8_lowreg<LAY, XSH, true>(W, q, s, Y, M, M, 0, K, stream, idm, max_tiles, sms);
                return;
            }
        }
        ai23_launch_id_gemm<64, LAY, XSH>(W, q, s, Y, M, K, stream, idm, max_tiles);
    }
}

// [MOE DISTINCT] GGML_CUDA_MOE_DISTINCT_STATS=1 (diagnostic, default off; batches run eagerly, no CUDA graph, see ai4-mm.cuh): per MoE
// layer visit of at most 64 rows, how many distinct experts the routed ids [n_used, n_tok] name. One visit = one ids
// tensor in one graph eval (gate_up and down share it and count once). Host only: the ids are read back after a stream
// sync. Cumulative lines per (rows, n_expert, n_used) every GGML_CUDA_MOE_DISTINCT_STATS_EVERY visits (default 4096)
// and at context free. Rows are not mapped to sequences here (the backend does not see sequence ids).
namespace {
struct moe_distinct_row {
    int64_t calls = 0, slots = 0, distinct = 0;
    int     max = 0;
    std::vector<int64_t> hist;   // hist[d] = visits with d distinct experts
};
struct moe_distinct_state {
    std::mutex mu;
    std::map<std::array<int, 3>, moe_distinct_row> rows;   // key: n_tok, n_expert, n_used
    int64_t calls = 0, printed_at = 0;
    const void * last_ctx = nullptr;
    const void * last_ids = nullptr;
    uint64_t     last_epoch = 0;
};
moe_distinct_state & moe_distinct() {
    static moe_distinct_state st;
    return st;
}
// caller holds st.mu
void moe_distinct_print(moe_distinct_state & st) {
    if (st.calls == st.printed_at) {
        return;
    }
    st.printed_at = st.calls;
    for (const auto & kv : st.rows) {
        const moe_distinct_row & r = kv.second;
        if (r.calls == 0) {
            continue;
        }
        int p50 = 0;
        int64_t seen = 0;
        for (size_t d = 0; d < r.hist.size(); ++d) {
            seen += r.hist[d];
            if (2*seen >= r.calls) {
                p50 = (int) d;
                break;
            }
        }
        fprintf(stderr, "MOE_DISTINCT rows=%d calls=%lld slots_mean=%.2f distinct_mean=%.2f distinct_p50=%d distinct_max=%d "
                        "dup_frac=%.4f n_expert=%d n_used=%d graphs=off\n",
                kv.first[0], (long long) r.calls, (double) r.slots / (double) r.calls, (double) r.distinct / (double) r.calls,
                p50, r.max, r.slots > 0 ? 1.0 - (double) r.distinct / (double) r.slots : 0.0, kv.first[1], kv.first[2]);
    }
    fflush(stderr);
}
void moe_distinct_record(ggml_backend_cuda_context & ctx, const ggml_tensor * ids, int n_used, int n_tok, int n_expert) {
    static const int64_t every = [] {
        const char * e = getenv("GGML_CUDA_MOE_DISTINCT_STATS_EVERY");
        const int64_t v = e ? atoll(e) : 4096;
        return v > 0 ? v : (int64_t) 4096;
    }();
    if (n_tok < 1 || n_tok > 64 || n_used < 1 || n_expert < 1 || ids->type != GGML_TYPE_I32 || ids->data == nullptr) {
        return;
    }
    moe_distinct_state & st = moe_distinct();
    std::lock_guard<std::mutex> lock(st.mu);
    if (st.last_ctx == (const void *) &ctx && st.last_ids == (const void *) ids && st.last_epoch == ctx.graph_epoch) {
        return;   // the second matmul of the same visit
    }
    st.last_ctx   = &ctx;
    st.last_ids   = ids;
    st.last_epoch = ctx.graph_epoch;

    cudaStream_t stream = ctx.stream();
    std::vector<int32_t> h((size_t) n_used*n_tok);
    CUDA_CHECK(cudaMemcpy2DAsync(h.data(), n_used*sizeof(int32_t), ids->data, ids->nb[1], n_used*sizeof(int32_t), n_tok,
                                 cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> used((size_t) n_expert, 0);
    int slots = 0, distinct = 0;
    for (const int32_t id : h) {
        if (id < 0 || id >= n_expert) {
            continue;   // skipped pair
        }
        slots++;
        if (!used[(size_t) id]) {
            used[(size_t) id] = 1;
            distinct++;
        }
    }
    moe_distinct_row & r = st.rows[std::array<int, 3>{ n_tok, n_expert, n_used }];
    if (r.hist.empty()) {
        r.hist.assign((size_t) n_used*n_tok + 1, 0);
    }
    r.calls++;
    r.slots    += slots;
    r.distinct += distinct;
    r.max       = std::max(r.max, distinct);
    r.hist[(size_t) distinct]++;
    st.calls++;
    if (st.calls % every == 0) {
        moe_distinct_print(st);
    }
}
} // namespace

void ggml_cuda_moe_distinct_stats_flush() {
    if (!ggml_cuda_moe_distinct_stats_on()) {
        return;
    }
    moe_distinct_state & st = moe_distinct();
    std::lock_guard<std::mutex> lock(st.mu);
    moe_distinct_print(st);
}

// [TOKFIRST] GGML_CUDA_AI4_ID_TOKEN_FIRST=1 (default off; unset or 0 = the code below is never reached). See the use in
// ggml_cuda_mul_mat_id_ai4. The log line prints only when a second expert matmul took the shared activation (a launch
// was saved): at the 1st, 64th, 4,096th, ... take of the process, so a muted first take (memory-fit pass) is not the
// only one. Counts are graph builds / captures, not CUDA graph replays.
static bool ai4_id_token_first() {
    static const bool v = ai4_env_int("GGML_CUDA_AI4_ID_TOKEN_FIRST", nullptr, 0) != 0;
    return v;
}

// [TOKFIRST-VIEW] GGML_CUDA_AI4_ID_TOKEN_FIRST_VIEW=1 (default off, only with the flag above): the shared activation is
// keyed on the parent of a zero-offset contiguous RESHAPE / VIEW of the same size (the [K, n_tok] -> [K, 1, n_tok] view a
// MUL_MAT_ID reads), so expert matmuls reading different views of one tensor, and a plain AI+ matmul of the parent at the
// same rows and layout, take one quantize. Same floats, same quantize call.
static const ggml_tensor * ai4_id_token_first_key(const ggml_tensor * src1) {
    static const bool v = ai4_env_int("GGML_CUDA_AI4_ID_TOKEN_FIRST_VIEW", nullptr, 0) != 0;
    const ggml_tensor * p = src1->src[0];
    const bool alias = v && (src1->op == GGML_OP_RESHAPE || src1->op == GGML_OP_VIEW) && p != nullptr && p->data == src1->data &&
                       p->type == src1->type && ggml_nelements(p) == ggml_nelements(src1) && ggml_is_contiguous(src1) && ggml_is_contiguous(p);
    return alias ? p : src1;
}

// [TOKFIRST-WIDE] GGML_CUDA_AI4_ID_TOKEN_FIRST_WIDE=1 (default off, only with GGML_CUDA_AI4_ID_TOKEN_FIRST=1): past the
// 256 KiB prep entry (prefill widths) the shared activation goes into a grown prep-cache entry instead of each matmul
// quantizing it again. Bound: GGML_CUDA_AI4_ID_TOKEN_FIRST_WIDE_MIB (default 16, clamped to 1..256) per entry: a prep is
// rows x (K + K/32 B of scales), so 16 MiB holds ub 4096 at K 2560 (10.16 MiB) and ub 2048 up to K 7680. An entry that grows
// is allocated at that bound at once (the old buffer is retired: a captured graph may still read it), so at most 3 grown
// entries + 3 retired 256 KiB buffers per device. A failed allocation falls back to the old path. Returns 0 when off.
static size_t ai4_id_token_first_wide_bytes() {
    static const size_t v = ai4_env_int("GGML_CUDA_AI4_ID_TOKEN_FIRST_WIDE", nullptr, 0) != 0 ?
        (size_t) std::min(256, std::max(1, ai4_env_int("GGML_CUDA_AI4_ID_TOKEN_FIRST_WIDE_MIB", nullptr, 16))) << 20 : 0;
    return v;
}

// [TOKFIRST-VIEW] / [TOKFIRST-WIDE] engage proof, one counter per extension. A line prints when the extension saved a
// quantize launch, at the 1st, 2nd, 4th, 8th, ... save (powers of two, so a take muted by the fit pass is never the only
// line). VIEW saves only: a hit through the parent key on an entry another tensor wrote (the base rule would have missed).
// WIDE: a hit on a prep past 256 KiB (the base rule quantizes those per matmul); the rows printed are the batch.
// WIDE SKIP prints once when a prep is past the bound (size the bound to the ubatch).
static void ai4_id_token_first_ext_note(const char * tag, int64_t n_rows, int K, size_t bytes) {
    static std::atomic<uint64_t> n_view{0}, n_wide{0};
    const bool view = tag[0] == 'V';
    const uint64_t n = ++(view ? n_view : n_wide);
    if ((n & (n - 1)) == 0) {
        GGML_LOG_INFO("[TOKFIRST-%s] ENGAGED: %llu quantize launches saved (last: %lld rows, K %d, %.2f MiB)\n", tag,
                      (unsigned long long) n, (long long) n_rows, K, bytes / 1048576.0);
    }
}

static void ai4_id_token_first_note(bool shared, int64_t n_rows, int K) {
    static std::atomic<uint64_t> n_first{0}, n_shared{0};
    if (!shared) {
        n_first++;
        return;
    }
    const uint64_t n = ++n_shared;
    if (n == 1 || n == 64 || n == 4096 || n == 262144 || n == 16777216) {
        GGML_LOG_INFO("[TOKFIRST] ENGAGED: expert matmul took a shared token activation: %llu shared, %llu quantized "
                      "(last: %lld rows, K %d)\n", (unsigned long long) n, (unsigned long long) n_first.load(),
                      (long long) n_rows, K);
    }
}

// MUL_MAT_ID: src0 [K, M, n_expert] AI+ unit expert stack, src1 [K, ne11 (1 or n_used), n_tok] f32, ids [n_used, n_tok],
// dst [M, n_used, n_tok]. Fast path: all src1 rows quantized once, one routing CTA (ai4k::ids_helper) builds the per-expert
// token lists on the device (no host sync, graph-capturable), then mmv-ID (n_tok <= 8) or GEMM-ID over (active expert, token
// tile) blocks. Only the selected experts' bytes are read, so a stack whose unused experts are not resident (the scheduler
// copies only the used experts of a host-resident stack) works.
void ggml_cuda_mul_mat_id_ai4(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, float * y_into) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    GGML_ASSERT(ggml_cuda_ai4_supported(dst));

    const int  K        = (int) src0->ne[0];
    const int  M        = (int) src0->ne[1];
    const int  n_expert = (int) src0->ne[2];
    const int  ne11     = (int) src1->ne[1];
    const int  n_used   = (int) ids->ne[0];
    const int  n_tok    = (int) ids->ne[1];
    const int64_t n_pairs = (int64_t) n_used*n_tok;
    const int64_t n_rows  = (int64_t) ne11*n_tok;
    cudaStream_t stream = ctx.stream();
    // fork AIPFIX ONECHAIN: y_into keeps whatever the skipped pairs hold there (the caller's regular-route values)
    float * const y_out = y_into ? y_into : (float *) dst->data;

    if (ggml_cuda_moe_distinct_stats_on()) {
        moe_distinct_record(ctx, ids, n_used, n_tok, n_expert);
    }

    // skipped pairs (id outside [0, n_expert)) get zero columns; the kernels below never write them. Small batches on the
    // routed fast path zero them inside the routing helper (no extra launch per decode step).
    const bool is_u2_512 = (ggml_ai4v2_chunks(src0->type) == 4);
    const bool ref_path = !ai4_fast_ok(ctx) || ai4_id_ref_only_type(src0->type);

    if (ref_path) {
        ggml_cuda_path_log("ai4-id-ref", src0, n_tok);   // KLM-TYPECOV (GGML_CUDA_PATH_LOG=1)
        if (!y_into) {
            ai4_zero_skipped(ids, n_used, n_tok, n_expert, M, y_out, stream, /*force=*/is_u2_512);
        }
        // reference: reconstruct each selected expert to f32, one SGEMV per (slot, token) pair (host-side routing)
        std::vector<int32_t> h((size_t) n_pairs);
        CUDA_CHECK(cudaMemcpy2DAsync(h.data(), n_used*sizeof(int32_t), ids->data, ids->nb[1], n_used*sizeof(int32_t), n_tok,
                                     cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        ggml_cuda_pool_alloc<float> w(ctx.pool(), (size_t) M*K);
        CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
        const float alpha = 1.0f, beta = 0.0f;
        for (int e = 0; e < n_expert; ++e) {
            bool used = false;
            for (int64_t p = 0; p < n_pairs && !used; ++p) {
                used = h[p] == e;
            }
            if (!used) {
                continue;
            }
            ai4_reconstruct_any((const uint8_t *) src0->data + (int64_t) e*src0->nb[2], w.get(), K, M, stream, src0->type);
            for (int64_t p = 0; p < n_pairs; ++p) {
                if (h[p] != e) {
                    continue;
                }
                const int u = (int) (p % n_used), t = (int) (p / n_used);
                const float * x = (const float *) src1->data + ((int64_t) t*ne11 + u % ne11)*K;
                float * y = y_out + ((int64_t) t*n_used + u)*M;
                CUBLAS_CHECK(cublasSgemv(ctx.cublas_handle(), CUBLAS_OP_T, K, M, &alpha, w.get(), K, x, 1, &beta, y, 1));
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (src0->type == GGML_TYPE_AIT5_U && ggml_cuda_ait5a16_mul_mat_id(ctx, dst, y_into)) {
        GGML_CUDA_PATH_FAM("ait5a16", "mul_mat_id", src0, n_tok);
        return;
    }

    GGML_ASSERT(((uintptr_t) src1->data & 15) == 0);
    // direct: one block per (slot, token) pair reads its expert id itself, no routing helper; measured to width 6
    static const int direct_max = std::min(8, ai4_env_int("GGML_CUDA_AI23_DIRECT", nullptr, ai4_ai23_tuned() ? 4 : 0));
    static const bool fused_x = ai4_env_int("GGML_CUDA_AI23_FUSED_X", nullptr, 0) != 0;
    const int rate = ggml_ai4_rate(src0->type);
    const int sms = ai4_ampere_sms(ctx);
    // The Ampere kernel consumes grouped routing, including when sparse IDs qualify for direct routing.
    // [MU-GROUPS] a 9..32-row batch that the expert turbo call below will run as 2..8-row groups skips the Ampere kernel
    // (false unless GGML_CUDA_MU_GROUPS is set; only when that call is sure to accept, so nothing falls through)
    const bool fd_first = ai4_fd_first(src0->type, n_tok); // GGML_CUDA_AI4_FD only; false = routes below unchanged
    const bool ampere_grouped = !fd_first && sms && src0->type == GGML_TYPE_AIT4_U && ai4_ampere_mmv_id(n_tok) &&
                                !ggml_cuda_ai4_exp_turbo_mu_groups(ctx, src0->type, M, K, n_tok, n_used, ne11, n_expert);
    static const int aikern_direct_max = ai4_env_int("GGML_CUDA_AIKERN_DIRECT", nullptr, 64);
    const bool u2_512 = ggml_ai4v2_chunks(src0->type) == 4;
    const int  n_exp_heur = ggml_mmid_heur_n_exp(dst, n_expert);
    const bool aikern_direct = !u2_512 && !ampere_grouped && ai4_aikern() && rate >= 2 && rate <= 4 && (rate == 4 || ai4_mmvr_on_id());
    const bool direct = aikern_direct ?
        (n_tok <= aikern_direct_max && ai4_mmvid_route(n_tok, n_used, n_exp_heur, rate)) :
        (!u2_512 && ai4_mmvr_on_id() && (rate == 2 || rate == 3) && n_tok <= direct_max);
    // fork: one output column per direct block; zero skipped slots in that same kernel.
    const bool verify_compact = ai4_env_int("GGML_CUDA_AI23_VERIFY_COMPACT", nullptr, 1) != 0;
    const bool direct_zero = direct && verify_compact && !y_into;
    const bool fused = direct && fused_x && n_tok == 1;
    const int xsh = K % 256 == 0 ? 1 : 0;
    // [INKSITUQ] the SITU producer already wrote this activation in quantize_act128's layout (one-shot, inksituq.cu)
    const int8_t * pre_q = nullptr;
    const float  * pre_s = nullptr;
    bool pre = !fused && xsh == 0 && ggml_cuda_ink_situq_take(ctx, dst, n_rows, K, &pre_q, &pre_s);
    // [INKGLUE MIXQ] or by the depth-mix + norm producer (inkpreq.cu): same bytes, no launch
    if (!fused && !pre && ctx.curr_stream_no == 0) {
        pre = ggml_cuda_ink_ai4_preq_take(dst, src1->data, n_rows, K, xsh, &pre_q, &pre_s);
    }
    // [PREFILL-GLUE] or by an opt-in fused GLU / RMS_NORM producer (same bytes as ai4_quantize_x, no launch)
    if (!fused && !pre && ctx.curr_stream_no == 0) {
        pre = ggml_cuda_prefill_ai4_take(ctx, src1, n_rows, K, xsh, 0, pre_q, pre_s);
    }
    // [OPT9] or by a fused RMS_NORM+MUL / GLU producer (GGML_CUDA_AI_FUSE_ACT; false at once while it is off)
    if (!fused && !pre) {
        int8_t * fq = nullptr;
        float  * fs = nullptr;
        if (ai4_prep_lookup_fused(ctx, src1, src1->data, n_rows, K, xsh, AI4_PREP_PLAIN, fq, fs)) {
            pre   = true;
            pre_q = fq;
            pre_s = fs;
        }
    }
    ggml_cuda_pool_alloc<int8_t> q_buf(ctx.pool());
    ggml_cuda_pool_alloc<float>  s_buf(ctx.pool());
    // [TOKFIRST] opt-in GGML_CUDA_AI4_ID_TOKEN_FIRST=1 (default off): the activation is quantized per token before any
    // routing, so the expert matmuls that read one activation tensor (separate gate and up stacks) can share one quantize.
    // The first of them writes it into the [KAIFUSE R1] prep cache keyed on src1; the next takes it and launches nothing.
    // Same ai4_quantize_x call on the same floats, so the kernels read the same bytes. Only where the cache holds it
    // (main stream, <= 256 KiB: decode and verify widths); anything else quantizes below as before.
    const size_t tf_bytes = GGML_PAD((size_t) n_rows*(K >> (7 + xsh))*sizeof(float), 256) + (size_t) n_rows*K;
    if (!pre && !fused && ai4_id_token_first() && ai4_prep_cache_on() && !ctx.scratch_borrowed && ctx.curr_stream_no == 0 &&
            src1->data != nullptr && (tf_bytes <= AI4_PREP_CACHE_BYTES || tf_bytes <= ai4_id_token_first_wide_bytes())) {
        int8_t * tq = nullptr;
        float  * ts = nullptr;
        const int64_t hits0 = ctx.fusion_stats.ai_prep_hits;
        const ggml_tensor * tf_key = ai4_id_token_first_key(src1); // src1 unless [TOKFIRST-VIEW]
        const bool wide = tf_bytes > AI4_PREP_CACHE_BYTES;
        bool ok = true;
        if (!wide) {
            ai4_prep(ctx, tf_key, (const float *) src1->data, n_rows, K, xsh, AI4_PREP_PLAIN, q_buf, s_buf, tq, ts);
        } else {
            ok = ai4_prep_tf_wide(ctx, tf_key, (const float *) src1->data, n_rows, K, xsh, ai4_id_token_first_wide_bytes(), tq, ts);
        }
        if (ok) {
            const bool shared = ctx.fusion_stats.ai_prep_hits != hits0;
            ai4_id_token_first_note(shared, n_rows, K);
            int ie = -1;   // the entry the prep sits in (always one: both calls above use the cache for these keys)
            for (int i = 0; i < 3; ++i) {
                if (ctx.ai_prep_cache.entries[i].ptr == (char *) ts) {
                    ie = i;
                }
            }
            if (ie >= 0) {
                bool view_saved = false;
                {
                    std::lock_guard<std::mutex> lock(ai4_tf_state_mu);
                    auto & st = ai4_tf_state_locked(&ctx);
                    if (!shared) {
                        st.writer[ie] = src1;
                        st.epoch[ie]  = ctx.graph_epoch;
                    } else if (tf_key != src1 && !(st.writer[ie] == src1 && st.epoch[ie] == ctx.graph_epoch)) {
                        view_saved = true;
                    }
                }
                if (view_saved) {
                    ai4_id_token_first_ext_note("VIEW", n_rows, K, tf_bytes);
                }
            }
            if (shared && wide) {
                ai4_id_token_first_ext_note("WIDE", n_rows, K, tf_bytes);
            }
            pre   = true;
            pre_q = tq;
            pre_s = ts;
        }
    } else if (!pre && !fused && ai4_id_token_first() && ai4_prep_cache_on() && !ctx.scratch_borrowed && ctx.curr_stream_no == 0 &&
            src1->data != nullptr && ai4_id_token_first_wide_bytes() > 0 && tf_bytes > ai4_id_token_first_wide_bytes()) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            GGML_LOG_INFO("[TOKFIRST-WIDE] SKIP: %lld rows at K %d need %.2f MiB > GGML_CUDA_AI4_ID_TOKEN_FIRST_WIDE_MIB %zu "
                          "(this and larger batches quantize per matmul)\n", (long long) n_rows, K, tf_bytes / 1048576.0,
                          ai4_id_token_first_wide_bytes() >> 20);
        }
    }
    // [PF-WAVE1] Share prefill H256-rotated int8 activations across gate_exps / up_exps / dense projections (ne11 == 1).
    if (!pre && !fused && ne11 == 1 && n_rows >= 64 &&
            src1->data != nullptr && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1)) {
        const size_t ns    = (size_t) n_rows * (K >> (7 + xsh));
        const size_t q_off = GGML_PAD(ns * sizeof(float), 256);
        const size_t bytes = q_off + (size_t) n_rows * K;
        char * pf_ptr = nullptr;
        const int pf_rc = ggml_cuda_pf_act_acquire(
                ctx, GGML_CUDA_PF_ACT_AI4, xsh | (AI4_PREP_PLAIN << 1),
                src1->data, (size_t) n_rows * (size_t) K * sizeof(float),
                n_rows, K, K, bytes, q_off, pf_ptr);
        if (pf_rc >= 0) {
            float  * fs = (float *) pf_ptr;
            int8_t * fq = (int8_t *) (pf_ptr + q_off);
            if (pf_rc == 0) {
                ai4_quantize_x((const float *) src1->data, n_rows, K, xsh, fq, fs, stream);
                ctx.fusion_stats.ai_prep_runs++;
            } else {
                ctx.fusion_stats.ai_prep_hits++;
            }
            pre   = true;
            pre_q = fq;
            pre_s = fs;
        }
    }
    if (!pre) {
        q_buf.alloc((size_t) n_rows*K);
        s_buf.alloc((size_t) n_rows*(K >> (7 + xsh)));
        if (!fused) ai4_quantize_x((const float *) src1->data, n_rows, K, xsh, q_buf.get(), s_buf.get(), stream);
    }
    const int8_t * const xq = pre ? pre_q : q_buf.get();
    const float  * const xs = pre ? pre_s : s_buf.get();

    // [B1] Ampere SM 8.0+ fast 4-warp 3D MoE decode for AIT{2,3,4}_U2_512 (N = 1..8, or 1..32 with Q4_V10_U2_DGROUP).
    if (!fd_first && !fused && sms && u2_512 &&
            (n_tok <= 8 || (ggml_cuda_q4_v10_u2_dgroup_enabled() && n_tok <= 32)) &&
            ggml_cuda_ai4_u2_512_decode_id_try(ctx, src0, ids, xq, xs, y_out, M, K, n_tok, n_used, ne11, n_expert, y_into != nullptr)) {
        CUDA_CHECK(cudaGetLastError());
        GGML_CUDA_PATH_FAM("ai4-u2-512-moe", "mul_mat_id", src0, n_tok);
        return;
    }

    // [TURBO-IDS] opt-in GGML_CUDA_AI4_TURBO_IDS=n (default 0 = never taken): AIT4_U / AIT3_U at n_tok 1..n on the turbo
    // split-K matvec with direct routing ids (ai4-turbo-ids.cu), ahead of T1 and decode-fast.
    if (!fd_first && !ampere_grouped && !fused && sms &&
            ggml_cuda_ai4_turbo_ids_try(src0->type, (const uint8_t *) src0->data, (int64_t) src0->nb[2], ids, xq, xs, y_out,
                                        M, K, n_tok, n_used, ne11, n_expert, xsh, y_into != nullptr, stream)) {
        CUDA_CHECK(cudaGetLastError());
        GGML_CUDA_PATH_FAM("ai4-turbo-ids", "mul_mat_id", src0, n_tok);
        return;
    }
    // [INK200 T1] Ampere SM 8.0+ SpecDecode grouped expert turbo (M = 2..32; M = 1 stays untouched on mmvr).
    // M = 2..8 (n_pairs <= 64): zero-ids_helper direct-grouped Split-K; M = 9..32: zero-static-SMEM grouped Split-K
    // with per-visit ids_helper cache shared across gate_up & down. Kill switch: GGML_CUDA_AI4_EXP_TURBO=0.
    if (!fd_first && !ampere_grouped && !fused && sms &&
            ggml_cuda_ai4_exp_turbo_try(ctx, src0, ids, xq, xs, y_out, M, K, n_tok, n_used, ne11,
                                        n_expert, xsh, y_into != nullptr, ai4_id_skip_on())) {
        CUDA_CHECK(cudaGetLastError());
        GGML_CUDA_PATH_FAM("ai4-exp-turbo", "mul_mat_id", src0, n_tok);
        return;
    }
    // AI+ decode-fast (6-rate, N <= 8, plus 2-slice AIT5_U MoE N = 9..16) for what T1 declines: N == 1, AIT5_U/AIT2P_U at N 2..8, everything when EXP_TURBO=0.
    // Rejects unsupported shapes and non-Ampere itself. Kill switch GGML_CUDA_AI4_DECODE_FAST=0.
    if (!fd_first && !fused && (n_tok <= 8 || (src0->type == GGML_TYPE_AIT5_U && n_tok <= 16)) &&
            ggml_cuda_ai4_decode_fast_unit_try(
            ctx, src0->type, (const uint8_t *) src0->data, (int64_t) src0->nb[2], ids,
            xq, xs, y_out, M, n_tok, K, n_used, ne11, n_expert, xsh, y_into != nullptr)) {
        GGML_CUDA_PATH_FAM("ai4-decode-fast", "mul_mat_id", src0, n_tok);
        return;
    }

    // mmv-ID (n_tok <= 8) takes tiles of MMV_ID_BN pairs, so an expert repeated within a token still fits
    int bn = ai4_mmvid_route(n_tok, n_used, n_exp_heur, ggml_ai4_rate(src0->type)) ? ai4k::MMV_ID_BN : (n_tok >= ai4_bn128_min() ? 128 : 64);
    // fork: keep decode and sparse MMV routing unchanged; size the helper and GEMM from the same tile width.
    if ((rate == 2 || rate == 3) && bn != ai4k::MMV_ID_BN && ai23_id_bn() != 0) {
        bn = ai23_id_bn();
    }
    // fork: routing storage and its consumer must use the same tile width; sparse MMV routes stay unchanged.
    bool parw_bn32 = false;
    if (ggml_ai4v2_rate(src0->type) != 0 &&
            bn != ai4k::MMV_ID_BN && ai23_id_bn() == 0 && ai4_parw(n_tok) &&
            ai4k::ids_max_tiles(n_expert, n_pairs, 32) <= 65535) {
        bn = 32;
        parw_bn32 = true;
    }
    // [AIPFAST] pfx3 (Taichi, U2 gate/up K2560, 512 experts top-10, uniform routes): at 2048 tokens (40 routes per
    // expert) the 64-route tile takes 1,218 vs 1,790 us for the 128 tile (down 1,421 vs 1,870); at 4096 (80 routes) 128 wins
    // (1,902 vs 2,348). The n_tok rule (GGML_CUDA_AI4_BN128_MIN) ignores the expert count, so take the 64 tile while the
    // mean expert has < R routes (R = 64 splits the two measured points). bn64b: 10 GB route 2 prompt 1.043x (quiet runs, p .0004), writing 1.000x. Logs once at INFO.
    static const int bn64_maxr = ai4_env_int("GGML_CUDA_AI23_ID_BN64_MAXR", nullptr, 64);
    if ((rate == 2 || rate == 3) && bn == 128 && ai23_id_bn() == 0 && bn64_maxr > 0) {
        const bool take64 = n_pairs < (int64_t) bn64_maxr*n_exp_heur;
        static std::atomic<bool> logged[2];
        if (!logged[take64].exchange(true)) {
            GGML_LOG_INFO("%s: 64-route tile rule (R = %d): first %s tile: %lld routes, %d experts, %d tokens\n", __func__, bn64_maxr,
                take64 ? "64-route" : "128-route", (long long) n_pairs, (int) n_expert, (int) n_tok);
        }
        if (take64) {
            bn = 64;
        }
    }
    if (ampere_grouped) {
        bn = ai4_ampere_bn(n_tok);
    } else if (sms && bn != ai4k::MMV_ID_BN && !direct &&
            ((src0->type == GGML_TYPE_AIT4_U && ai4_lowreg_id(n_tok)) ||
             (src0->type == GGML_TYPE_AIT3_U && ai23_id_bn() == 0 && ai3_lowreg_id(n_tok)))) {
        bn = 64;   // gemm_s8_lowreg consumes 64-route tiles
    } else if (sms && src0->type == GGML_TYPE_AIT5_U && bn != ai4k::MMV_ID_BN && !direct && ai5_lowreg_id(n_tok)) {
        bn = 64;   // opt-in GGML_CUDA_AI5_LOWREG_ID=1: gemm_s8_lowreg for AIT5_U, same 64-route tiles
    }
    if (parw_bn32 && bn == 32) {
        ai4_parw_engaged(true, n_tok, (int) src0->ne[1], (int) src0->ne[0]);   // [UNLOCK1] the 32 tile survived the overrides above
    }
    static const bool tight_grid = ai4_env_int("GGML_CUDA_AI23_ID_TIGHT_GRID", nullptr, 0) != 0;
    const bool tight = tight_grid && (rate == 2 || rate == 3) && bn != ai4k::MMV_ID_BN;
    const int max_tiles = direct ? (int) n_pairs : ai4k::ids_max_tiles(n_expert, n_pairs, bn, tight);
    static const bool prompt_zero = ai4_env_int("GGML_CUDA_AI23_ID_ZERO", nullptr, 0) != 0;
    const bool need_skip_zero = ai4_id_skip_on() || is_u2_512;
    const bool zero_in_helper = !direct && !y_into && (n_tok <= 8 ||
        (prompt_zero && (rate == 2 || rate == 3) && bn != ai4k::MMV_ID_BN));
    if (!zero_in_helper && !direct_zero && !y_into) {
        ai4_zero_skipped(ids, n_used, n_tok, n_expert, M, y_out, stream, /*force=*/is_u2_512);
    }
    GGML_ASSERT(max_tiles <= 65535);
    ggml_cuda_pool_alloc<int> routing(ctx.pool());
    ai4k::idmap idm{};
    if (direct) {
        idm.nb02 = src0->nb[2];
        idm.direct_ids = (const char *) ids->data;
        idm.direct_nb0 = ids->nb[0];
        idm.direct_nb1 = ids->nb[1];
        idm.direct_n_used = n_used;
        idm.direct_ne11 = ne11;
        idm.direct_n_expert = n_expert;
        idm.direct_x = fused ? (const float *) src1->data : nullptr;
        idm.direct_zero = direct_zero;
    } else {
        static const bool route_agg = ai4_env_int("GGML_CUDA_AI23_ID_ROUTE_AGG", nullptr, 0) != 0;
        const bool aggregate = route_agg && (rate == 2 || rate == 3) && bn != ai4k::MMV_ID_BN;
        static const int route_threads = ai4_env_int("GGML_CUDA_AI23_ID_THREADS", nullptr, 1024);
        const bool compact = route_threads == 256 && (rate == 2 || rate == 3) && bn != ai4k::MMV_ID_BN;
        if (zero_in_helper || !ggml_cuda_pf_ai4_ids_cache_get(
                ctx, ids, n_used, n_tok, ne11, n_expert, bn, max_tiles, src0->nb[2], aggregate, compact, idm)) {
            routing.alloc((size_t) ai4k::ids_helper_ints(n_expert, n_pairs, max_tiles));
            idm = ai4k::launch_ids_helper(ids->data, ids->nb[0], ids->nb[1], n_used, n_tok, ne11, n_expert, bn,
                                        max_tiles, src0->nb[2], routing.get(), stream,
                                        zero_in_helper && need_skip_zero ? y_out : nullptr, M, aggregate, compact);
        }
        static const bool tail_skip = ai4_env_int("GGML_CUDA_AI4_TAIL_SKIP", nullptr, 1) != 0;   // INKPF3, exact
        idm.tail_skip = tail_skip;
    }
    const uint8_t * W = (const uint8_t *) src0->data;
    float * Y = y_out;
    switch (ai4_lay_of(src0->type)) {
#define AI4_MMID_U(L) \
        case L: \
            if (xsh) { ai4_mm_id_kernels<L, 1>(W, xq, xs, Y, M, K, n_tok, n_expert, n_pairs, idm, bn, max_tiles, stream, sms); } \
            else     { ai4_mm_id_kernels<L, 0>(W, xq, xs, Y, M, K, n_tok, n_expert, n_pairs, idm, bn, max_tiles, stream, sms); } \
            break;
        AI4_MMID_U(ai4k::LAY_AIT2_U)
        AI4_MMID_U(ai4k::LAY_AIT2P_U)
        AI4_MMID_U(ai4k::LAY_AIT3_U)
        AI4_MMID_U(ai4k::LAY_AIT2_U2)
        AI4_MMID_U(ai4k::LAY_AIT3_U2)
        AI4_MMID_U(ai4k::LAY_AIT4_U2)
        AI4_MMID_U(ai4k::LAY_AIT4_U)
        AI4_MMID_U(ai4k::LAY_AIT5_U)
        case ai4k::LAY_AIT2_U2_512:
        case ai4k::LAY_AIT3_U2_512:
        case ai4k::LAY_AIT4_U2_512:
            ggml_cuda_ai4_u2_512_mm_id(src0->type, W, xq, xs, Y, M, K, bn, idm, max_tiles, stream);
            break;
#undef AI4_MMID_U
        default: GGML_ABORT("not an AI+ unit type");
    }
    CUDA_CHECK(cudaGetLastError());
    GGML_CUDA_PATH_FAM("ai4-mm-id", "mul_mat_id", src0, n_tok);   // KLM-TYPECOV: the routed tile kernels (ai4_mm_id_kernels)
}

// Opt-in fused gate_up MUL_MAT_ID -> SwiGLU -> act128 epilogue (GGML_CUDA_AI4_SWIGLU_EPI=1, default off).
// Declines cleanly (returns false, leaving all caches untouched) whenever any guard differs from the
// stock AIT4_U2 ID GEMM + prefill-glue act128 path.
bool ggml_cuda_mul_mat_id_ai4_swiglu_epi(ggml_backend_cuda_context & ctx, const ggml_tensor * gu,
        ggml_tensor * glu, const ggml_cgraph * cgraph, int last_idx) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(ctx); GGML_UNUSED(gu); GGML_UNUSED(glu); GGML_UNUSED(cgraph); GGML_UNUSED(last_idx);
    return false;
#else
    if (!ggml_cuda_ai4_swiglu_epi_enabled() || !ggml_cuda_prefill_fuse_glu_actq_on() ||
            gu == nullptr || glu == nullptr || cgraph == nullptr ||
            !ai4_fast_ok(ctx) || !ggml_cuda_ai4_supported(gu)) {
        return false;
    }
    const ggml_tensor * src0 = gu->src[0];
    const ggml_tensor * src1 = gu->src[1];
    const ggml_tensor * ids  = gu->src[2];
    if (src0->type != GGML_TYPE_AIT4_U2 || ai4_id_ref_only_type(src0->type)) {
        return false;
    }
    const int64_t K_64     = src0->ne[0];
    const int64_t M_64     = src0->ne[1];
    const int64_t n_exp_64 = src0->ne[2];
    const int64_t ne11_64  = src1->ne[1];
    const int64_t n_u_64   = ids->ne[0];
    const int64_t n_t_64   = ids->ne[1];
    if (K_64 <= 0 || K_64 > INT32_MAX || M_64 < 256 || M_64 > INT32_MAX || (M_64 % 256) != 0 ||
            n_exp_64 <= 0 || n_exp_64 > ai4k::IDS_MAX_EXPERT || n_t_64 < 64 || n_t_64 > INT32_MAX) {
        return false;
    }
    const int K        = (int) K_64;
    const int M        = (int) M_64;
    const int F        = M / 2;
    const int n_expert = (int) n_exp_64;
    const int ne11     = (int) ne11_64;
    const int n_used   = (int) n_u_64;
    const int n_tok    = (int) n_t_64;
    if ((F % 128) != 0 || (F % 256) == 0 ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            glu->ne[0] != F || glu->ne[1] != n_used || glu->ne[2] != n_tok || glu->ne[3] != 1) {
        return false;
    }
    const int n_exp_heur = ggml_mmid_heur_n_exp(gu, n_expert);
    if (ai4_mmvid_route(n_tok, n_used, n_exp_heur, 4) || ai4_env_int("GGML_CUDA_AI4_ID_SHAPE", nullptr, 0) != 0) {
        return false;
    }
    if (((uintptr_t) src0->data & 15) != 0 || ((uintptr_t) src1->data & 15) != 0 || ((uintptr_t) glu->data & 15) != 0) {
        return false;
    }
    const int64_t n_pairs = (int64_t) n_used * n_tok;
    const int64_t n_rows  = (int64_t) ne11 * n_tok;
    if (n_pairs <= 0 || n_pairs > INT32_MAX || n_rows <= 0 || n_rows > INT32_MAX) {
        return false;
    }
    const int bn = n_tok >= ai4_bn128_min() ? 128 : 64;
    const int max_tiles = ai4k::ids_max_tiles(n_expert, n_pairs, bn, false);
    if (max_tiles <= 0 || max_tiles > 65535) {
        return false;
    }

    // Reserve the downstream prefill cache entry BEFORE touching any upstream one-shot activation cache.
    int8_t * xq_out = nullptr;
    float  * xs_out = nullptr;
    if (!ggml_cuda_prefill_ai4_swiglu_epi_reserve(ctx, cgraph, last_idx, glu, xq_out, xs_out)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int xsh_in = (K % 256 == 0) ? 1 : 0;
    const int8_t * pre_q = nullptr;
    const float  * pre_s = nullptr;
    bool pre = xsh_in == 0 && ggml_cuda_ink_situq_take(ctx, gu, n_rows, K, &pre_q, &pre_s);
    if (!pre && ctx.curr_stream_no == 0) {
        pre = ggml_cuda_ink_ai4_preq_take(gu, src1->data, n_rows, K, xsh_in, &pre_q, &pre_s);
    }
    if (!pre && ctx.curr_stream_no == 0) {
        pre = ggml_cuda_prefill_ai4_take(ctx, src1, n_rows, K, xsh_in, 0, pre_q, pre_s);
    }
    if (!pre) {
        int8_t * fq = nullptr;
        float  * fs = nullptr;
        if (ai4_prep_lookup_fused(ctx, src1, src1->data, n_rows, K, xsh_in, AI4_PREP_PLAIN, fq, fs)) {
            pre   = true;
            pre_q = fq;
            pre_s = fs;
        }
    }
    ggml_cuda_pool_alloc<int8_t> q_buf(ctx.pool());
    ggml_cuda_pool_alloc<float>  s_buf(ctx.pool());
    if (!pre) {
        q_buf.alloc((size_t) n_rows * K);
        s_buf.alloc((size_t) n_rows * (K >> (7 + xsh_in)));
        ai4_quantize_x((const float *) src1->data, n_rows, K, xsh_in, q_buf.get(), s_buf.get(), stream);
    }
    const int8_t * const xq = pre ? pre_q : q_buf.get();
    const float  * const xs = pre ? pre_s : s_buf.get();

    ggml_cuda_pool_alloc<int> routing(ctx.pool());
    routing.alloc((size_t) ai4k::ids_helper_ints(n_expert, n_pairs, max_tiles));
    ai4k::idmap idm = ai4k::launch_ids_helper(
            ids->data, ids->nb[0], ids->nb[1], n_used, n_tok, ne11, n_expert, bn,
            max_tiles, src0->nb[2], routing.get(), stream, nullptr, M, false, false);
    static const bool tail_skip = ai4_env_int("GGML_CUDA_AI4_TAIL_SKIP", nullptr, 1) != 0;
    idm.tail_skip = tail_skip;

    const bool launched = ggml_cuda_ai4_swiglu_epi_launch(
            ai4k::LAY_AIT4_U2, bn, xsh_in,
            (const uint8_t *) src0->data, xq, xs,
            (float *) glu->data, xq_out, xs_out,
            M, K, idm, max_tiles,
            ai4_id_skip_on(), ids->data, ids->nb[0], ids->nb[1],
            n_used, n_tok, n_expert, stream);
    GGML_ASSERT(launched);
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}

// fork: each route owns one slab and chooses its weight format before reading either stack.
#define MOE_MIXED_TYPES(X) \
    X(GGML_TYPE_Q2_0,    vec_dot_q2_0_q8_1,    VDR_Q2_0_Q8_1_MMVQ) \
    X(GGML_TYPE_Q4_0,    vec_dot_q4_0_q8_1,    VDR_Q4_0_Q8_1_MMVQ) \
    X(GGML_TYPE_Q2_K,    vec_dot_q2_K_q8_1,    VDR_Q2_K_Q8_1_MMVQ) \
    X(GGML_TYPE_Q3_K,    vec_dot_q3_K_q8_1,    VDR_Q3_K_Q8_1_MMVQ) \
    X(GGML_TYPE_Q4_K,    vec_dot_q4_K_q8_1,    VDR_Q4_K_Q8_1_MMVQ) \
    X(GGML_TYPE_Q5_K,    vec_dot_q5_K_q8_1,    VDR_Q5_K_Q8_1_MMVQ) \
    X(GGML_TYPE_Q6_K,    vec_dot_q6_K_q8_1,    VDR_Q6_K_Q8_1_MMVQ) \
    X(GGML_TYPE_IQ2_XXS, vec_dot_iq2_xxs_q8_1, VDR_IQ2_XXS_Q8_1_MMVQ) \
    X(GGML_TYPE_IQ2_XS,  vec_dot_iq2_xs_q8_1,  VDR_IQ2_XS_Q8_1_MMVQ) \
    X(GGML_TYPE_IQ2_S,   vec_dot_iq2_s_q8_1,   VDR_IQ2_S_Q8_1_MMVQ) \
    X(GGML_TYPE_IQ3_XXS, vec_dot_iq3_xxs_q8_1, VDR_IQ3_XXS_Q8_1_MMVQ) \
    X(GGML_TYPE_IQ3_S,   vec_dot_iq3_s_q8_1,   VDR_IQ3_S_Q8_1_MMVQ) \
    X(GGML_TYPE_IQ4_NL,  vec_dot_iq4_nl_q8_1,  VDR_IQ4_NL_Q8_1_MMVQ) \
    X(GGML_TYPE_IQ4_XS,  vec_dot_iq4_xs_q8_1,  VDR_IQ4_XS_Q8_1_MMVQ)

template <ggml_type T> struct moe_mixed_dot;
#define MOE_MIXED_DOT(T, F, V) \
    template <> struct moe_mixed_dot<T> { \
        static constexpr int vdr = V; \
        static __device__ __forceinline__ float dot(const void * w, const block_q8_1 * x, int k, int i) { return F(w, x, k, i); } \
    };
MOE_MIXED_TYPES(MOE_MIXED_DOT)
#undef MOE_MIXED_DOT

// NC routes of one expert (cold rows grouped by expert) share each weight read; every column keeps the
// one-route k order and reduction, so each column's sums are those of the NC = 1 call.
template <ggml_type T, int WARPS, int NC = 1>
static __device__ __forceinline__ void moe_mixed_base_rows(const char * w, const block_q8_1 * const * xs, float * const * ys, int K) {
    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    constexpr int qi = ggml_cuda_type_traits<T>::qi;
    constexpr int vdr = moe_mixed_dot<T>::vdr;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    constexpr int rows = 16/WARPS;
    float sum[NC][rows] = {};
    for (int k = lane / (qi/vdr); k < K/qk; k += 32*vdr/qi) {
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            const int row = warp + r*WARPS;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                sum[c][r] += moe_mixed_dot<T>::dot(w, xs[c] + k*(qk/QK8_1), row*(K/qk) + k, vdr*(lane % (qi/vdr)));
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            sum[c][r] = warp_reduce_sum<32>(sum[c][r]);
            if (lane == 0) {
                ys[c][warp + r*WARPS] = sum[c][r];
            }
        }
    }
}

// Each register set keeps one original MMVQ lane; the butterfly order is unchanged (per column for NC > 1).
template <ggml_type T, int WARPS, int NC = 1>
static __device__ __forceinline__ void moe_mixed_down_rows(const char * w, const block_q8_1 * const * xs, float * const * ys, int K) {
    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    constexpr int qi = ggml_cuda_type_traits<T>::qi;
    constexpr int vdr = moe_mixed_dot<T>::vdr;
    constexpr int rows = 4/WARPS;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int p = lane & 7;
    const int row0 = (warp*4 + lane/8)*rows;
    float sum[NC][4][rows] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int v = p + 8*j;
        for (int k = v/(qi/vdr); k < K/qk; k += 32*vdr/qi) {
#pragma unroll
            for (int r = 0; r < rows; ++r) {
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    sum[c][j][r] += moe_mixed_dot<T>::dot(w, xs[c] + k*(qk/QK8_1), (row0 + r)*(K/qk) + k, vdr*(v%(qi/vdr)));
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int d = 2; d > 0; d >>= 1) {
            float next[4][rows];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    next[j][r] = sum[c][j][r] + sum[c][j ^ d][r];
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int r = 0; r < rows; ++r) { sum[c][j][r] = next[j][r]; }
            }
        }
#pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                sum[c][0][r] += __shfl_xor_sync(0xffffffffu, sum[c][0][r], d);
            }
        }
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            if (p == 0) { ys[c][row0 + r] = sum[c][0][r]; }
        }
    }
}

// One-token native MMVQ splits K across four warps (small_k only changes rows per block):
// merge the four K partitions before the lane butterfly. Used for IQ4_NL banks and cold rows.
template <ggml_type T>
static __device__ __forceinline__ void moe_mixed_rows_single(
        const char * w, const block_q8_1 * x, float * y, int K) {
    constexpr int qk = ggml_cuda_type_traits<T>::qk;
    constexpr int qi = ggml_cuda_type_traits<T>::qi;
    constexpr int vdr = moe_mixed_dot<T>::vdr;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float sum[16] = {};
    for (int k = tid/(qi/vdr); k < K/qk; k += 128*vdr/qi) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            sum[r] += moe_mixed_dot<T>::dot(w, x + k*(qk/QK8_1), r*(K/qk) + k, vdr*(tid%(qi/vdr)));
        }
    }
    extern __shared__ __align__(16) uint8_t smem[];
    float (*partial)[16][32] = (float (*)[16][32]) smem;
    if (warp > 0) {
#pragma unroll
        for (int r = 0; r < 16; ++r) { partial[warp - 1][r][lane] = sum[r]; }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
#pragma unroll
            for (int p = 0; p < 3; ++p) { sum[r] += partial[p][r][lane]; }
            sum[r] = warp_reduce_sum<32>(sum[r]);
            if (lane == 0) { y[r] = sum[r]; }
        }
    }
    __syncthreads(); // another slab may reuse partial in this block
}

// Each eighth occurrence owns the following <=8 matching routes. Scan immutable inputs,
// including the native-ID map on the first projection, never another CTA's route_ids stores.
static __device__ __forceinline__ void moe_mixed_group(const ai4k::idmap & idm, int h, ai4k::mmvr_group & group) {
    if (gridDim.z == 1) {
        // Decode top-k IDs are normally unique; duplicates remain independent, as before.
        if (threadIdx.x == 0) {
            group.n = 1;
            group.rows[0] = blockIdx.y % idm.direct_ne11;
            group.cols[0] = blockIdx.y;
        }
        __syncthreads();
        return;
    }
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        const int own = (int) blockIdx.z*idm.direct_n_used + blockIdx.y;
        const int routes = (int) gridDim.z*idm.direct_n_used;
        const unsigned lower_lanes = (1u << lane) - 1u;
        int before = 0, count = 0;
        for (int first = 0; first < routes; first += 32) {
            const int route = first + lane;
            int slot = -1;
            if (route < routes) {
                const int u = route % idm.direct_n_used, t = route / idm.direct_n_used;
                const int native = *(const int *) (idm.direct_ids + u*idm.direct_nb0 + t*idm.direct_nb1);
                slot = idm.direct_map ?
                        (native >= 0 && native < idm.direct_map_size ? (int) idm.direct_map[native] : -1) : native;
            }
            const unsigned matches = __ballot_sync(0xffffffffu, slot == h);
            const unsigned prior = __ballot_sync(0xffffffffu, slot == h && route < own);
            before += __popc(prior);
            if (first + 32 <= own) {
                continue;
            }
            if (before % ai4k::MMV_ID_BN != 0) {
                break;
            }
            const unsigned following = matches & ~prior;
            const int index = count + __popc(following & lower_lanes);
            if ((following & (1u << lane)) && index < ai4k::MMV_ID_BN) {
                const int u = route % idm.direct_n_used, t = route / idm.direct_n_used;
                group.rows[index] = t*idm.direct_ne11 + u % idm.direct_ne11;
                group.cols[index] = route;
            }
            count += __popc(following);
            if (count >= ai4k::MMV_ID_BN) {
                break;
            }
        }
        if (lane == 0) {
            group.n = min(count, ai4k::MMV_ID_BN);
        }
    }
    __syncthreads();
}

// fork AIPFIX D7: the slab-per-warp direct GEMV over cached AI+ experts (slot table), with the routes that picked the
// same expert in one block (up to MMV_ID_BN columns per weight read, as the bank's grouped hot path). Every column
// keeps the direct SPW K order, so the outputs are the ungrouped launch's bits. Filters, the paired second projection
// (upper half of x) and the fused SwiGLU work as in mmvr. GGML_MOE_CACHE_AI_GROUP=0 opts out.
template <int LAY, int XSH, int KT>
static __global__ void __launch_bounds__(128, 6) ai4_table_grouped(const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xs, float * Y, int M, int K, const ai4k::idmap idm) {
    constexpr int WARPS = 4;
    const bool second = idm.table2 && (int) blockIdx.x >= (int) gridDim.x/2;
    const int bx = (int) blockIdx.x - (second ? (int) gridDim.x/2 : 0);
    ai4k::idmap m = idm;
    float * y = Y;
    if (idm.table2) {
        m.table = second ? idm.table2 : idm.table;
        m.filter = second ? idm.filter2 : idm.filter;
        m.glu_pfilter = second ? idm.filter : idm.filter2;
        m.glu_prev = second ? idm.glu_prev : idm.glu_prev2;
        y = second ? idm.y2 : Y;
    }
    const int lane = threadIdx.x & 31;
    const int slab = bx*WARPS + (int) (threadIdx.x >> 5);
    const int u = blockIdx.y, t = blockIdx.z;
    const int64_t col = (int64_t) t*idm.direct_n_used + u;
    // every route clears its own tile in the other bank, filtered or not (mmvr does the same before its filter)
    if (m.glu && lane == 0 && slab < M/16) {
        ai4k::g_ai4k_glu_count[(m.filter_val ? ai4k::GLU_PAIR_TILES : 0) + col*(M/16) + slab] = 0;
    }
    const int e = *(const int *) (idm.direct_ids + u*idm.direct_nb0 + t*idm.direct_nb1);
    if (e < 0 || e >= idm.direct_n_expert) {
        if (idm.direct_zero && lane < 16 && slab < M/16) {
            y[col*M + slab*16 + lane] = 0.0f;
        }
        return;
    }
    if (m.filter && m.filter[e] != m.filter_val) {
        return;
    }
    __shared__ ai4k::mmvr_group group;
    moe_mixed_group(m, e, group);
    if (group.n == 0) {
        return;
    }
    // W: the resident expert stack (expert e at W + e*nb02) when there is no slot table (INKSPEC resident grouping)
    ai4k::mmvr_body<LAY, XSH, true, KT, 2, WARPS, 6, true, false, 1, 1, false, true, true>(m.table ? nullptr : W, Xq, Xs, y, M, M, 1,
            K, m, &group, bx);
}

static bool ai4_table_grouped_on() {
    static const bool on = ai4_env_int("GGML_MOE_CACHE_AI_GROUP", nullptr, 1) != 0;
    return on;
}

// INKSPEC: the same grouped launch for resident expert stacks (no slot table): in a multi-token MUL_MAT_ID (speculative
// verify) the routes that picked one expert share one weight read. Same per-column K order as the ungrouped SPW launch,
// so the outputs are its bits (cost1, Taichi 3090, Inkling AI4 fold: 512 greedy DSpark tokens, ids + logprobs identical;
// verify decode 4/6/8 rows 22.89/29.29/35.30 -> 20.81/24.79/28.05 ms). Default on; GGML_CUDA_AI_RES_GROUP=0 opts out.
static bool ai4_res_grouped_on() {
    static const bool on = ai4_env_int("GGML_CUDA_AI_RES_GROUP", nullptr, 1) != 0;
    return on;
}

template <int LAY, int XSH, int KT>
static bool ai4_table_grouped_try(const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int K, cudaStream_t stream,
                                  const ai4k::idmap & idm, int max_tiles) {
    // one token has nothing to share; the native-id map (bank) and fused activations keep their own launches.
    // Paired launches (table2) stay ungrouped: the grouped second projection gives wrong output (f3q/f3r 11-02:
    // every bank route of that half off from element 0, unpaired grouped clean), and the paired ungrouped launch
    // was the faster one anyway (f3v2). This is what broke P1PLAIN-GU at >= 4 tokens (11-03 'incomplete output').
    if (!ai4_table_grouped_on() || (!idm.table && (!ai4_res_grouped_on() || W == nullptr || idm.lean)) || idm.table2 || idm.no_group || idm.direct_map || idm.direct_x ||
            idm.direct_n_used <= 0 || max_tiles/idm.direct_n_used < 2 || M % 16 != 0) {
        return false;
    }
    constexpr int WARPS = 4;
    constexpr int smem = WARPS*2*ai4k::mmv_stage_bytes<true, LAY>();
    static bool attr_set[64] = {};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (!attr_set[dev & 63]) {
        CUDA_CHECK(cudaFuncSetAttribute(ai4_table_grouped<LAY, XSH, KT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_set[dev & 63] = true;
    }
    const dim3 grid(((M/16 + WARPS - 1)/WARPS)*(idm.table2 ? 2 : 1), idm.direct_n_used, max_tiles/idm.direct_n_used);
    ai4_table_grouped<LAY, XSH, KT><<<grid, WARPS*32, smem, stream>>>(W, q, s, Y, M, K, idm);
    static bool logged = false;
    if (!logged) {
        logged = true;
        fprintf(stderr, "[ai4] grouped cached AI+ GEMV first launch: M=%d K=%d tokens=%d paired=%d\n", M, K,
                max_tiles/idm.direct_n_used, idm.table2 ? 1 : 0);
    }
    return true;
}

// Paired launch: blocks at x >= gridDim.x/2 compute this second projection (W == nullptr: unpaired).
struct moe_mixed_second {
    const uint8_t * W;
    float * Y;
    const char * base;
    const void * const * table;
    const uint8_t * skip;
    const uint8_t * resident;
    const float * glu_gate; // fused SwiGLU (glu == nullptr: none)
    const float * glu_up;
    float * glu;
    const float * red_w;    // fused routed sum of an unpaired launch (red_dst == nullptr: none)
    const int32_t * red_bank;
    int64_t red_bank_stride;
    float * red_dst;
    bool red_tree;
    bool pair_warp;         // hot SPW routes: warp pairs compute gate and up of one slab (see moe_mixed_mmv)
    bool cold_group;        // cold routes of one expert share a weight read (see moe_mixed_cold)
    bool res_both;          // paired: a cached route is resident only when both projections are (see P2LIST)
    bool hot_only;          // phase 1 skips cached routes too (P1HITG: the 3XS fused hit kernel computed them)
    bool splitk;            // hot routes: one block per (16-row slab, unique expert), warps split K (see moe_mixed_mmv)
};

// Epilogue tiles are 16-row slices of one route's output, so launches that tile the rows differently (the SPW
// hit-first launch and the 16-row phase-2 launch) count into the same tiles. A block covers rows rows from row
// bx*rows (at most four slices).
static __device__ __forceinline__ int moe_mixed_slices(int bx, int rows, int M, int & first) {
    first = bx*rows/16;
    return min(rows/16, M/16 - first);
}

// Fused SwiGLU: each projection's store of a slice counts in once; the second one (in either phase launch)
// writes silu(gate)*up for that slice and resets the count for the next launch.
static constexpr int MOE_MIXED_GLU_TILES = 40*64*8;
static __device__ unsigned int g_moe_mixed_glu_count[MOE_MIXED_GLU_TILES];

static __device__ __forceinline__ void moe_mixed_glu(const moe_mixed_second & second, int bx, int rows, int M,
        const int * cols, int n, int own) {
    if (!second.glu) {
        return;
    }
    __threadfence();
    __syncthreads();
    int first;
    const int slices = moe_mixed_slices(bx, rows, M, first);
    for (int i = threadIdx.x; i < n*slices; i += blockDim.x) {
        const int col = cols ? cols[i / slices] : own;
        const int slice = first + i % slices;
        unsigned int * count = &g_moe_mixed_glu_count[col*(M/16) + slice];
        if (atomicAdd(count, 1u) != 1u) {
            continue;
        }
        *count = 0;
        const int64_t o = (int64_t) col*M + slice*16;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            second.glu[o + r] = ggml_cuda_op_silu_single(__ldcg(second.glu_gate + o + r)) * __ldcg(second.glu_up + o + r);
        }
    }
}

// Fused routed sum (unpaired launches): each stored route slice counts in once per (token, slice); the block that
// completes a token's n_used routes (in either phase launch) writes that token's slice of the sum and resets the
// count. Same expression and order as moe_mixed_reduction_f32: products rounded alone, then serial or warp-tree
// hot and cold buckets, then hot + cold.
static constexpr int MOE_MIXED_RED_TILES = 4096*8;
static __device__ unsigned int g_moe_mixed_red_count[MOE_MIXED_RED_TILES];

static __device__ __forceinline__ void moe_mixed_reduce(const moe_mixed_second & second, const float * Y, int bx,
        int rows, int M, const int * cols, int n, int own, int n_used) {
    if (!second.red_dst) {
        return;
    }
    __shared__ unsigned int done;   // bit 4*token + slice - first
    __threadfence();
    if (threadIdx.x == 0) {
        done = 0;
    }
    __syncthreads();
    int first;
    const int slices = moe_mixed_slices(bx, rows, M, first);
    for (int i = threadIdx.x; i < n*slices; i += blockDim.x) {
        const int tok = (cols ? cols[i / slices] : own) / n_used;
        const int j = i % slices;
        unsigned int * count = &g_moe_mixed_red_count[tok*(M/16) + first + j];
        if (atomicAdd(count, 1u) == (unsigned int) n_used - 1) {
            *count = 0;
            atomicOr(&done, 1u << (4*tok + j));
        }
    }
    __syncthreads();
    if (done == 0) {
        return;
    }
    const bool tree = second.red_tree;
    const int lane = threadIdx.x & 31;
    const int step = tree ? blockDim.x >> 5 : blockDim.x;
    for (int i = tree ? threadIdx.x >> 5 : threadIdx.x; i < 32*16; i += step) {
        const int bit = i / 16;
        if (!(done >> bit & 1u)) {
            continue;
        }
        const int tok = bit / 4;
        const int r = (first + bit % 4)*16 + i % 16;
        const float * w = second.red_w + (int64_t) tok*n_used;
        const int32_t * bank = second.red_bank + tok*second.red_bank_stride;
        const float * y = Y + (int64_t) tok*n_used*M + r;
        float hot = 0.0f, cold = 0.0f;
        if (tree) {
            if (lane < n_used) {
                const float value = __fmul_rn(__ldcg(y + (int64_t) lane*M), w[lane]);
                if (bank[lane] >= 0) { hot = value; }
                else { cold = value; }
            }
            hot = warp_reduce_sum(hot);
            cold = warp_reduce_sum(cold);
        } else {
            for (int e = 0; e < n_used; ++e) {
                const float value = __fmul_rn(__ldcg(y + (int64_t) e*M), w[e]);
                if (bank[e] >= 0) { hot = __fadd_rn(hot, value); }
                else { cold = __fadd_rn(cold, value); }
            }
        }
        if (!tree || lane == 0) {
            second.red_dst[(int64_t) tok*M + r] = __fadd_rn(hot, cold);
        }
    }
}

// Epilogues of one block's stores: rows rows from tile bx of the routes cols[0..n) (cols == nullptr: route own).
static __device__ __forceinline__ void moe_mixed_done(const moe_mixed_second & second, const float * Y, int bx, int rows,
        int M, const int * cols, int n, int own, int n_used) {
    moe_mixed_glu(second, bx, rows, M, cols, n, own);
    moe_mixed_reduce(second, Y, bx, rows, M, cols, n, own, n_used);
}

// Bank slot of a route: the native expert through the optional native->bank map (-1: cold).
static __device__ __forceinline__ int moe_mixed_slot(const ai4k::idmap & idm, int u, int t) {
    const int native = *(const int32_t *) (idm.direct_ids + u*idm.direct_nb0 + t*idm.direct_nb1);
    return idm.direct_map ?
            (native >= 0 && native < idm.direct_map_size ? (int) idm.direct_map[native] : -1) : native;
}

// Cold rows of NC grouped routes: one weight read per k step serves every column (per-column sums unchanged).
template <ggml_type BASE, int WARPS, int NC>
static __device__ __forceinline__ void moe_mixed_cold_rows(const char * w, const block_q8_1 * const * xs,
        float * const * ys, int K) {
    if constexpr (BASE == GGML_TYPE_Q2_0 || BASE == GGML_TYPE_IQ4_NL) {
        moe_mixed_down_rows<BASE, WARPS, NC>(w, xs, ys, K);
    } else {
        moe_mixed_base_rows<BASE, WARPS, NC>(w, xs, ys, K);
    }
}

// The cold (base-weight) rows of route (u, t), plus one-token IQ4_NL bank rows; zero-fills skipped routes.
// With group (multi-token launches, specialized base type), the first cold route of an expert also computes the
// later routes of that expert (at most MMV_ID_BN), so their blocks exit and the expert's weights are read once.
template <ggml_type BASE, bool IQ4_BANK, int WARPS, bool SPW>
static __device__ __forceinline__ void moe_mixed_cold(
        const uint8_t * W, float * Y, int M, int K, const ai4k::idmap & idm, const char * base,
        const void * const * table, ggml_type type, size_t expert_stride, size_t row_stride, int n_expert,
        const block_q8_1 * x, const uint8_t * skip, const uint8_t * resident, const moe_mixed_second & second,
        int u, int t, int n_tok, int bx, int h, bool hot, int e, const int32_t * ids = nullptr, int64_t ids_stride = 0) {
    const int own = t*idm.direct_n_used + u;
    constexpr int slabs = SPW ? WARPS : 1;
    const int row0 = bx*16*slabs;
    float * out = Y + ((int64_t) t*idm.direct_n_used + u)*M + row0;
    if (!hot && (h >= 0 || e < 0 || e >= n_expert || (skip && skip[e] && (!resident || !resident[e])))) {
        if (threadIdx.x < 16*slabs && row0 + threadIdx.x < M) {
            out[threadIdx.x] = 0.0f;
        }
        moe_mixed_done(second, Y, bx, 16*slabs, M, nullptr, 1, own, idm.direct_n_used);
        return;
    }
    const char * w = hot ? (const char *) W + (size_t) h*idm.nb02 :
            table ? (const char *) table[e] : base + (size_t) e*expert_stride;
    w += (size_t) row0*row_stride;
    const int pad = GGML_PAD(K, MATRIX_ROW_PADDING)/QK8_1;
    if constexpr (BASE != GGML_TYPE_COUNT && !IQ4_BANK) {
        if (ids && second.cold_group && n_tok > 1 && !hot) {
            __shared__ int gcols[ai4k::MMV_ID_BN];
            __shared__ int gn;
            if (threadIdx.x < 32) {
                // Same expert = same classification (bank map, skip and resident flags are per expert).
                const int lane = threadIdx.x, routes = n_tok*idm.direct_n_used;
                int before = 0, n = 0;
                for (int first = 0; first < routes; first += 32) {
                    const int route = first + lane;
                    bool m = false;
                    if (route < routes) {
                        const int uu = route % idm.direct_n_used, tt = route / idm.direct_n_used;
                        m = ids[tt*ids_stride + uu] == e && moe_mixed_slot(idm, uu, tt) < 0;
                    }
                    before += __popc(__ballot_sync(0xffffffffu, m && route < own));
                    const unsigned after = __ballot_sync(0xffffffffu, m && route >= own);
                    const int i = n + __popc(after & ((1u << lane) - 1u));
                    if (m && route >= own && i < ai4k::MMV_ID_BN) {
                        gcols[i] = route;
                    }
                    n += __popc(after);
                }
                if (lane == 0) {
                    gn = before % ai4k::MMV_ID_BN == 0 ? min(n, ai4k::MMV_ID_BN) : 0;
                }
            }
            __syncthreads();
            const int n = gn;
            if (n == 0) {
                return; // an earlier route of this expert computes this one
            }
            const block_q8_1 * xs[ai4k::MMV_ID_BN];
            float * ys[ai4k::MMV_ID_BN];
            for (int c = 0; c < n; ++c) {
                const int uu = gcols[c] % idm.direct_n_used, tt = gcols[c] / idm.direct_n_used;
                xs[c] = x + ((int64_t) tt*idm.direct_ne11 + uu % idm.direct_ne11)*pad;
                ys[c] = Y + (int64_t) gcols[c]*M + row0;
            }
            for (int slab = 0; slab < slabs && row0 + slab*16 < M; ++slab) {
                const char * sw = w + (size_t) slab*16*row_stride;
                float * yo[ai4k::MMV_ID_BN];
                for (int c = 0; c < n; ++c) {
                    yo[c] = ys[c] + slab*16;
                }
                int c = 0;
                for (; c + 4 <= n; c += 4) {
                    moe_mixed_cold_rows<BASE, WARPS, 4>(sw, xs + c, yo + c, K);
                }
                if (c + 2 <= n) {
                    moe_mixed_cold_rows<BASE, WARPS, 2>(sw, xs + c, yo + c, K);
                    c += 2;
                }
                if (c < n) {
                    moe_mixed_cold_rows<BASE, WARPS, 1>(sw, xs + c, yo + c, K);
                }
            }
            moe_mixed_done(second, Y, bx, 16*slabs, M, gcols, n, own, idm.direct_n_used);
            return;
        }
    }
    const int64_t act_row = (int64_t) t*idm.direct_ne11 + u % idm.direct_ne11;
    x += act_row*pad;
    // SPW covers four slabs; retain each cold row's original MMVQ reduction.
    for (int slab = 0; slab < slabs && row0 + slab*16 < M; ++slab) {
        const char * sw = w + (size_t) slab*16*row_stride;
        float * sy = out + slab*16;
        if constexpr (IQ4_BANK && WARPS == 4) {
            if (hot && n_tok == 1) {
                moe_mixed_rows_single<GGML_TYPE_IQ4_NL>(sw, x, sy, K);
                continue;
            }
        }
        // Cold rows keep the one-warp order at every width: with the expert cache the unmixed
        // one-token path matches it bit for bit (native four-warp MMVQ does not).
        if constexpr (BASE == GGML_TYPE_COUNT) {
            switch (type) {
#define MOE_MIXED_CASE(T, F, V) case T: moe_mixed_cold_rows<T, WARPS, 1>(sw, &x, &sy, K); break;
            MOE_MIXED_TYPES(MOE_MIXED_CASE)
#undef MOE_MIXED_CASE
                default: __trap();
            }
        } else {
            moe_mixed_cold_rows<BASE, WARPS, 1>(sw, &x, &sy, K);
        }
    }
    moe_mixed_done(second, Y, bx, 16*slabs, M, nullptr, 1, own, idm.direct_n_used);
}

template <ggml_type BASE, bool IQ4_BANK, int LAY, int XSH, int KT, int WARPS, bool SINGLE_N, bool SPW, int STAGES>
static __global__ void __launch_bounds__(WARPS*32, 24/WARPS) moe_mixed_mmv(
        const uint8_t * W, const int8_t * q, const float * s, float * Y, int M, int K, ai4k::idmap idm,
        const char * base, const void * const * table, ggml_type type, size_t expert_stride, size_t row_stride,
        const int32_t * ids, int64_t ids_stride, int n_expert, const block_q8_1 * x,
        const uint8_t * skip, const uint8_t * resident, char * route_ids, size_t route_ids_stride,
        float * route_mask, int phase, int p2_n_tok, const moe_mixed_second second) {
    int bx = blockIdx.x;
    const uint8_t * const W0 = W;
    float * const Y0 = Y;
    // fork AIPFIX P2LIST: the other projection's resident flags (null: this projection's alone decide)
    const uint8_t * other = second.res_both ? second.resident : nullptr;
    if (second.W && bx >= (int) gridDim.x/2) {
        bx -= gridDim.x/2;
        other = second.res_both ? resident : nullptr;
        W = second.W; Y = second.Y; base = second.base; table = second.table;
        skip = second.skip; resident = second.resident; route_ids = nullptr;
    }
    if (p2_n_tok > 0) {
        // Compact phase 2: gridDim.y blocks per row tile split the routes this phase owns (copied, skipped
        // or invalid ones; at most 64), so a layer without misses costs a few hundred blocks, not one per route.
        __shared__ int list[64];
        __shared__ int n_list;
        if (threadIdx.x < 32) {
            const int n_routes = idm.direct_n_used*p2_n_tok;
            int n = 0;
            for (int c = 0; c < n_routes; c += 32) {
                const int i = c + (int) threadIdx.x;
                bool mine = false;
                if (i < n_routes) {
                    const int u = i % idm.direct_n_used, t = i / idm.direct_n_used;
                    const int h = moe_mixed_slot(idm, u, t);
                    const int e = ids[t*ids_stride + u];
                    const bool hot = h >= 0 && h < idm.direct_n_expert;
                    mine = !hot && !(h < 0 && e >= 0 && e < n_expert && resident[e] && (!other || other[e]));
                }
                const unsigned int b = __ballot_sync(0xffffffffu, mine);
                if (mine) {
                    list[n + __popc(b & ((1u << threadIdx.x) - 1))] = i;
                }
                n += __popc(b);
            }
            if (threadIdx.x == 0) {
                n_list = n;
            }
        }
        __syncthreads();
        for (int k = blockIdx.y; k < n_list; k += gridDim.y) {
            const int u = list[k] % idm.direct_n_used, t = list[k] / idm.direct_n_used;
            moe_mixed_cold<BASE, IQ4_BANK, WARPS, SPW>(W, Y, M, K, idm, base, table, type, expert_stride, row_stride,
                    n_expert, x, skip, resident, second, u, t, p2_n_tok, bx, moe_mixed_slot(idm, u, t), false,
                    ids[t*ids_stride + u]);
        }
        return;
    }
    const int u = blockIdx.y, t = blockIdx.z;
    const int h = moe_mixed_slot(idm, u, t);
    // Other slabs resolve the map themselves; these stores serve later projections.
    if (route_ids && bx == 0 && threadIdx.x == 0) {
        *(int32_t *) (route_ids + t*route_ids_stride + u*sizeof(int32_t)) = h;
        route_mask[t*idm.direct_n_used + u] = h < 0 ? 1.0f : 0.0f;
    }
    const bool hot = h >= 0 && h < idm.direct_n_expert;
    // Hit-first split: phase 1 runs before the copy wait (bank and resident routes),
    // phase 2 after it (all other routes); each route is written by exactly one phase.
    const int e = ids[t*ids_stride + u];
    const bool res = phase != 0 && !hot && h < 0 && e >= 0 && e < n_expert && resident[e] && (!other || other[e]);
    if ((phase == 1 && !hot && (!res || second.hot_only)) || (phase == 2 && (hot || res))) {
        return;
    }
    if constexpr (!IQ4_BANK) {
        if (hot) {
            if constexpr (SPW) {
                __shared__ ai4k::mmvr_group group;
                moe_mixed_group(idm, h, group);
                if (group.n == 0) {
                    return;
                }
                if (second.pair_warp) {
                    // Paired warps (as the fused 3XS hit kernel): block x owns WARPS/2 slabs of both projections,
                    // even warps the first, odd warps the second, so SwiGLU needs no cross-block count. The grid
                    // is the same size (2*ceil(slabs/WARPS) >= ceil(slabs/(WARPS/2))); each row keeps its
                    // one-warp k order and the epilogue expression, so the stores are unchanged.
                    const int warp = threadIdx.x >> 5;
                    const int slab = (int) blockIdx.x*(WARPS/2) + (warp >> 1);
                    float * Yw = warp & 1 ? second.Y : Y0;
                    ai4k::mmvr_body<LAY, XSH, true, KT, STAGES, WARPS, 24/WARPS, true, false, 1, 1, false, true, true>(
                            warp & 1 ? second.W : W0, q, s, Yw, M, M, 1, K, idm, &group, (int) blockIdx.x, slab);
                    if (second.glu) {
                        __syncthreads();
                        const int first = (int) blockIdx.x*(WARPS/2);
                        const int rows = 16*max(0, min(WARPS/2, M/16 - first));
                        for (int i = threadIdx.x; i < group.n*rows; i += blockDim.x) {
                            const int64_t o = (int64_t) group.cols[i / rows]*M + first*16 + i % rows;
                            second.glu[o] = ggml_cuda_op_silu_single(second.glu_gate[o]) * second.glu_up[o];
                        }
                    }
                    return;
                }
                ai4k::mmvr_body<LAY, XSH, true, KT, STAGES, WARPS, 24/WARPS, true, false, 1, 1, false, true, true>(W, q, s, Y, M, M, 1, K, idm, &group, bx);
                moe_mixed_done(second, Y, bx, 16*WARPS, M, group.cols, group.n, 0, idm.direct_n_used);
            } else {
                if constexpr (!SINGLE_N) {
                    // fork AIPTAB SK1 (opt-in GGML_MOE_BANK_MIXED_SPLITK=1): the first route of each expert owns the
                    // later routes that picked it (<= MMV_ID_BN columns); the block's warps split K of one 16-row
                    // slab, so a warp walks 5 of the 20 K units instead of all 20, and each weight byte is read once.
                    if (second.splitk && gridDim.z > 1) {
                        __shared__ ai4k::mmvr_group group;
                        moe_mixed_group(idm, h, group);
                        if (group.n == 0) {
                            return;
                        }
                        ai4k::mmvr_body<LAY, XSH, true, KT, 2, WARPS, 24/WARPS, true, false, 1, 1, false, false, true>(
                                W, q, s, Y, M, M, 1, K, idm, &group, bx);
                        moe_mixed_done(second, Y, bx, 16, M, group.cols, group.n, 0, idm.direct_n_used);
                        return;
                    }
                }
                ai4k::mmvr_body<LAY, XSH, true, KT, 2, WARPS, 24/WARPS, true, false, 1, 1, SINGLE_N, false>(W, q, s, Y, M, M, 1, K, idm, nullptr, bx);
                moe_mixed_done(second, Y, bx, 16, M, nullptr, 1, t*idm.direct_n_used + u, idm.direct_n_used);
            }
            return;
        }
    }
    moe_mixed_cold<BASE, IQ4_BANK, WARPS, SPW>(W, Y, M, K, idm, base, table, type, expert_stride, row_stride,
            n_expert, x, skip, resident, second, u, t, gridDim.z, bx, h, hot, e, ids, ids_stride);
}

bool ggml_cuda_moe_mixed_supported(const ggml_tensor * bank, const ggml_tensor * base) {
    if (!bank || !base || bank->op != GGML_OP_MUL_MAT_ID || base->op != GGML_OP_MUL_MAT_ID ||
            !bank->src[0] || !bank->src[1] || !bank->src[2] || !base->src[0] || !base->src[2] ||
            ggml_get_op_params_i32(base, 3) == GGML_PREC_F32 ||
            base->src[1] != bank->src[1] || bank->type != GGML_TYPE_F32 || base->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(bank, base) ||
            !ggml_is_contiguous(bank) || !ggml_is_contiguous(base)) {
        return false;
    }
    const ggml_tensor * w = bank->src[0], * x = bank->src[1], * ids = bank->src[2], * cw = base->src[0], * ci = base->src[2];
    // AIT4_U banks: the K = 640 down projection only (a banked expert is AI+ in all three matrices).
    if ((w->type != GGML_TYPE_AIT2_U && w->type != GGML_TYPE_AIT2P_U && w->type != GGML_TYPE_AIT3_U && w->type != GGML_TYPE_AIT2_U2 &&
            w->type != GGML_TYPE_AIT3_U2 && w->type != GGML_TYPE_IQ4_NL &&
            ((w->type != GGML_TYPE_AIT4_U && w->type != GGML_TYPE_AIT4_U2) || w->ne[0] != 640)) ||
            (w->type == GGML_TYPE_IQ4_NL ? cw->type != GGML_TYPE_IQ4_NL : (!ggml_cuda_ai4_supported(bank) || !ggml_is_contiguous(w))) ||
            w->ne[3] != 1 || !ggml_is_contiguous(w) ||
            x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] <= 0 || x->ne[0] > 65536 || x->ne[0] % 128 ||
            w->ne[1] <= 0 || w->ne[1] > 65536 || w->ne[1] % 16 || w->ne[2] <= 0 || w->ne[2] > INT32_MAX ||
            cw->ne[0] != w->ne[0] || cw->ne[1] != w->ne[1] || cw->ne[2] <= 0 || cw->ne[2] > INT32_MAX ||
            cw->ne[3] != 1 || !ggml_is_contiguous_2(cw) || cw->nb[1] != ggml_row_size(cw->type, cw->ne[0]) ||
            ids->type != GGML_TYPE_I32 || ci->type != GGML_TYPE_I32 || !ggml_are_same_shape(ids, ci) ||
            ids->ne[0] < 1 || ids->ne[0] > 64 || ids->ne[1] < 1 || ids->ne[1] > 8 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ids->nb[0] != sizeof(int32_t) || ci->nb[0] != sizeof(int32_t) || ci->nb[1] % sizeof(int32_t) ||
            (x->ne[1] != 1 && x->ne[1] != ids->ne[0]) || x->ne[2] != ids->ne[1] || x->ne[3] != 1) {
        return false;
    }
    switch (cw->type) {
#define MOE_MIXED_SUPPORT(T, F, V) case T: return true;
        MOE_MIXED_TYPES(MOE_MIXED_SUPPORT)
#undef MOE_MIXED_SUPPORT
        default: return false;
    }
}

bool ggml_cuda_moe_mixed_pair_enabled() {
    static const bool v = ai4_env_int("GGML_MOE_BANK_MIXED_PAIR", nullptr, 1) != 0;
    return v;
}

bool ggml_cuda_moe_mixed_pair_supported(const ggml_tensor * bank, const ggml_tensor * base,
        const ggml_tensor * bank2, const ggml_tensor * base2) {
    if (!ggml_cuda_moe_mixed_supported(bank, base) || !ggml_cuda_moe_mixed_supported(bank2, base2)) {
        return false;
    }
    const ggml_tensor * w = bank->src[0], * w2 = bank2->src[0], * cw = base->src[0], * cw2 = base2->src[0];
    return w->type != GGML_TYPE_IQ4_NL && w2->type == w->type && cw2->type == cw->type &&
            ggml_are_same_shape(w, w2) && ggml_are_same_stride(w, w2) &&
            ggml_are_same_shape(cw, cw2) && ggml_are_same_stride(cw, cw2) &&
            bank2->src[1] == bank->src[1] && bank2->src[2] == bank->src[2] && base2->src[2] == base->src[2] &&
            ggml_are_same_shape(bank, bank2);
}

bool ggml_cuda_moe_mixed_reduce_enabled() {
    static const bool v = ai4_env_int("GGML_MOE_BANK_MIXED_REDUCE", nullptr, 1) != 0;
    return v;
}

bool ggml_cuda_moe_mixed_reduce_supported(const ggml_tensor * experts, const ggml_cuda_moe_mixed_reduce & red) {
    const ggml_tensor * w = red.weights, * b = red.bank_ids, * d = red.dst;
    const int64_t n_used = experts->ne[1], tokens = experts->ne[2];
    return w && b && d && experts->type == GGML_TYPE_F32 && ggml_is_contiguous(experts) && experts->ne[3] == 1 &&
            n_used >= 1 && n_used <= 32 && tokens >= 1 && tokens <= 8 && experts->ne[0] % 16 == 0 &&
            experts->ne[0]/16*tokens <= MOE_MIXED_RED_TILES &&
            w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && w->ne[0] == 1 && w->ne[1] == n_used &&
            w->ne[2] == tokens && w->ne[3] == 1 &&
            b->type == GGML_TYPE_I32 && b->nb[0] == sizeof(int32_t) && b->nb[1] % sizeof(int32_t) == 0 &&
            b->ne[0] == n_used && b->ne[1] == tokens && b->ne[2] == 1 && b->ne[3] == 1 &&
            d->type == GGML_TYPE_F32 && ggml_is_contiguous(d) && ggml_nelements(d) == experts->ne[0]*tokens &&
            d->data != experts->data && d->data != w->data && d->data != b->data;
}

bool ggml_cuda_moe_mixed_glu_enabled() {
    static const bool v = ai4_env_int("GGML_MOE_BANK_MIXED_GLU", nullptr, 1) != 0;
    return v;
}

bool ggml_cuda_moe_mixed_glu_supported(const ggml_tensor * dst, const ggml_tensor * dst2, const ggml_tensor * glu) {
    return glu && glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
            ggml_get_op_params_i32(glu, 1) == 0 && glu != dst && glu != dst2 &&
            ((glu->src[0] == dst && glu->src[1] == dst2) || (glu->src[0] == dst2 && glu->src[1] == dst)) &&
            glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) && ggml_are_same_shape(glu, dst) &&
            dst->ne[0] % 16 == 0 && dst->ne[0]/16*dst->ne[1]*dst->ne[2] <= MOE_MIXED_GLU_TILES;
}

const ggml_tensor * ggml_cuda_moe_mixed_base(const ggml_tensor * joined) {
    if (!joined || joined->op != GGML_OP_ADD || !joined->src[0] || !joined->src[1]) { return nullptr; }
    const ggml_tensor * hot = joined->src[0], * mul = joined->src[1];
    if (mul->op != GGML_OP_MUL || !mul->src[0] || !mul->src[1] ||
            !ggml_cuda_moe_mixed_supported(hot, mul->src[0]) || !ggml_are_same_shape(joined, hot) ||
            !ggml_are_same_shape(mul, hot) || !ggml_is_contiguous(joined) || !ggml_is_contiguous(mul)) { return nullptr; }
    const ggml_tensor * mask = mul->src[1];
    if (mask->type != GGML_TYPE_F32 || !ggml_is_contiguous(mask) || mask->op != GGML_OP_RESHAPE ||
            mask->ne[0] != 1 || mask->ne[1] != hot->ne[1] || mask->ne[2] != hot->ne[2] || mask->ne[3] != 1) { return nullptr; }
    const ggml_tensor * step = mask->src[0];
    if (!step || step->op != GGML_OP_UNARY || ggml_get_unary_op(step) != GGML_UNARY_OP_STEP) { return nullptr; }
    const ggml_tensor * scale = step->src[0];
    if (!scale || scale->op != GGML_OP_SCALE || ggml_get_op_params_f32(scale, 0) != -1.0f ||
            ggml_get_op_params_f32(scale, 1) != -0.5f) { return nullptr; }
    const ggml_tensor * cast = scale->src[0];
    if (!cast || cast->op != GGML_OP_CPY || cast->type != GGML_TYPE_F32 || cast->src[0] != hot->src[2]) { return nullptr; }
    return mul->src[0];
}

void ggml_cuda_moe_mixed_quantize_x(ggml_backend_cuda_context & ctx, const ggml_tensor * bank,
        ggml_cuda_pool_alloc<int8_t> & q, ggml_cuda_pool_alloc<float> & s) {
    if (bank->src[0]->type == GGML_TYPE_IQ4_NL) {
        return;
    }
    const ggml_tensor * x = bank->src[1];
    const int K = (int) x->ne[0];
    const int xsh = K % 256 == 0 ? 1 : 0;
    const size_t rows = (size_t) x->ne[1]*x->ne[2];
    q.alloc(rows*K);
    s.alloc(rows*(K >> (7 + xsh)));
    ai4_quantize_x((const float *) x->data, rows, K, xsh, q.get(), s.get(), ctx.stream());
}

// fork AIPFIX D: AI+ unit experts in the expert cache (see ai4-mm.cuh).
size_t ggml_cuda_moe_ai_act_scales(int64_t rows, int64_t K) {
    return GGML_PAD((size_t) (rows*K), 16);
}

size_t ggml_cuda_moe_ai_act_bytes(int64_t rows, int64_t K) {
    const int xsh = K % 256 == 0 ? 1 : 0;
    return ggml_cuda_moe_ai_act_scales(rows, K) + (size_t) rows*(K >> (7 + xsh))*sizeof(float);
}

void ggml_cuda_moe_ai_quantize(const float * x, int64_t rows, int64_t K, char * out, cudaStream_t stream) {
    const int xsh = K % 256 == 0 ? 1 : 0;
    ai4_quantize_x(x, rows, (int) K, xsh, (int8_t *) out, (float *) (out + ggml_cuda_moe_ai_act_scales(rows, K)), stream);
}

bool ggml_cuda_moe_ai_table_supported(ggml_type type, int64_t K, int64_t M, int64_t n_tok, int cc) {
    const int rate = ggml_ai4_rate(type);
    if (ggml_ai4v2_chunks(type) == 4) {
        const int dev_cc = cc >= 0 ? cc : ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (!GGML_CUDA_CC_IS_NVIDIA(dev_cc) || dev_cc < GGML_CUDA_CC_AMPERE) {
            return false;
        }
    }
    return ggml_ai4_is_unit(type) && rate >= 2 && rate <= 4 && (rate == 4 ? ai4_aikern() : ai4_mmvr_on_id()) &&
        K % 128 == 0 && (ggml_ai4v2_rate(type) == 0 || (ggml_ai4v2_chunks(type) == 5 && K % 640 == 0) ||
                (ggml_ai4v2_chunks(type) == 4 && K % 512 == 0)) && M % 16 == 0 && n_tok >= 1 && n_tok <= 64;
}

bool ggml_cuda_moe_ai_table_mmv(const void * const * table, ggml_type type, const char * act, const int32_t * ids,
        float * dst, int64_t K, int64_t M, int64_t n_used, int64_t n_tok, int64_t ne11, int64_t ids_stride,
        int n_expert, const uint8_t * filter, int filter_val, cudaStream_t stream,
        const void * const * table2, float * dst2, const uint8_t * filter2,
        float * glu, const uint8_t * prev, const uint8_t * prev2, bool group) {
    if (!table || !ggml_cuda_moe_ai_table_supported(type, K, M, n_tok) || (table2 && !dst2) || (glu && !table2) ||
            (glu && M/16*n_used*n_tok > ai4k::GLU_PAIR_TILES)) {
        return false;
    }
    const int xsh = K % 256 == 0 ? 1 : 0;
    const int8_t * q = (const int8_t *) act;
    const float * s = (const float *) (act + ggml_cuda_moe_ai_act_scales(n_tok*ne11, K));
    ai4k::idmap idm{};
    idm.direct_ids = (const char *) ids;
    idm.direct_nb0 = sizeof(int32_t);
    idm.direct_nb1 = ids_stride*sizeof(int32_t);
    idm.direct_n_used = (int) n_used;
    idm.direct_ne11 = (int) ne11;
    idm.direct_n_expert = n_expert;
    idm.table = table;
    idm.filter = filter;
    idm.filter_val = filter_val;
    idm.table2 = table2;
    idm.filter2 = filter2;
    idm.y2 = dst2;
    idm.glu = glu;
    idm.glu_up = dst;
    idm.glu_gate = dst2;
    idm.glu_prev = prev;
    idm.glu_prev2 = prev2;
    idm.no_group = !group;
    {
        static const bool lean_env = ai4_env_int("GGML_MOE_BANK_LEAN", nullptr, 0) != 0;
        idm.lean = lean_env;
    }
    const int max_tiles = (int) (n_used*n_tok);
    bool ok = false;
    switch (ai4_lay_of(type)) {
#define AI4_TABLE_U(L) \
        case L: \
            ok = xsh ? ai4_mmvr_try<L, 1, true>(nullptr, q, s, dst, (int) M, (int) n_tok, (int) K, stream, idm, max_tiles) \
                     : ai4_mmvr_try<L, 0, true>(nullptr, q, s, dst, (int) M, (int) n_tok, (int) K, stream, idm, max_tiles); \
            break;
        AI4_TABLE_U(ai4k::LAY_AIT2_U)
        AI4_TABLE_U(ai4k::LAY_AIT2P_U)
        AI4_TABLE_U(ai4k::LAY_AIT3_U)
        AI4_TABLE_U(ai4k::LAY_AIT2_U2)
        AI4_TABLE_U(ai4k::LAY_AIT3_U2)
        AI4_TABLE_U(ai4k::LAY_AIT4_U2)
        AI4_TABLE_U(ai4k::LAY_AIT2_U2_512)
        AI4_TABLE_U(ai4k::LAY_AIT3_U2_512)
        AI4_TABLE_U(ai4k::LAY_AIT4_U2_512)
        AI4_TABLE_U(ai4k::LAY_AIT4_U)
#undef AI4_TABLE_U
        default: break;
    }
    if (ok) {
        CUDA_CHECK(cudaGetLastError());
    }
    return ok;
}

// fork AIPFIX: the first nai blocks along x run the AI activation quantizer's CTAs, the rest quantize_q8_1's
// elements with 128 threads per block. Each part runs the same per-CTA / per-warp code as its own kernel.
template <bool XSH, bool SWZ>
static __global__ void __launch_bounds__(128) moe_mixed_quantize_dual(const float * __restrict__ x, int K,
        int8_t * __restrict__ q, float * __restrict__ s, void * __restrict__ q8, int padded, int nai) {
    const int tok = blockIdx.y;
    if ((int) blockIdx.x < nai) {
        if constexpr (XSH) {
            rq4::quantize_act_body(x, K, q, s, K, gridDim.y, blockIdx.x, tok);
        } else {
            ai4k::quantize_act128_body(x, K, q, s, K, gridDim.y, blockIdx.x, tok);
        }
        return;
    }
    const int i0 = ((int) blockIdx.x - nai)*128 + threadIdx.x;
    if (i0 >= padded) {
        return;
    }
    quantize_q8_1_elem<SWZ>(x, q8, (int64_t) tok*padded + i0, i0 < K ? (int64_t) tok*K + i0 : -1);
}

static bool moe_mixed_dualq_enabled() {
    static const bool v = ai4_env_int("GGML_MOE_BANK_MIXED_DUALQ", nullptr, 1) != 0;
    return v;
}

bool ggml_cuda_moe_mixed_quantize_dual(ggml_backend_cuda_context & ctx, const ggml_tensor * bank, const ggml_tensor * x,
        char * q8, ggml_type q8_type, ggml_cuda_pool_alloc<int8_t> & q, ggml_cuda_pool_alloc<float> & s) {
    const ggml_tensor * bx = bank->src[1];
    if (!moe_mixed_dualq_enabled() || bank->src[0]->type == GGML_TYPE_IQ4_NL || x->data != bx->data ||
            !ggml_are_same_shape(x, bx) || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            !ggml_is_contiguous(bx) || x->ne[3] != 1) {
        return false;
    }
    const int K = (int) x->ne[0];
    const int64_t rows = x->ne[1]*x->ne[2];
    const int padded = GGML_PAD(K, MATRIX_ROW_PADDING);
    if (rows > 65535 || K % 128 != 0 || padded % 128 != 0) {
        return false;
    }
    const int xsh = K % 256 == 0 ? 1 : 0;
    q.alloc(rows*K);
    s.alloc(rows*(K >> (7 + xsh)));
    const int nai = xsh ? (K/RQ4_HB + 3)/4 : (K/128 + 7)/8;
    const dim3 grid(nai + padded/128, (unsigned) rows);
    const bool swz = q8_type == GGML_TYPE_IQ4_XS;
    const float * xd = (const float *) x->data;
    if (xsh) {
        if (swz) { moe_mixed_quantize_dual<true, true><<<grid, 128, 0, ctx.stream()>>>(xd, K, q.get(), s.get(), q8, padded, nai); }
        else { moe_mixed_quantize_dual<true, false><<<grid, 128, 0, ctx.stream()>>>(xd, K, q.get(), s.get(), q8, padded, nai); }
    } else {
        if (swz) { moe_mixed_quantize_dual<false, true><<<grid, 128, 0, ctx.stream()>>>(xd, K, q.get(), s.get(), q8, padded, nai); }
        else { moe_mixed_quantize_dual<false, false><<<grid, 128, 0, ctx.stream()>>>(xd, K, q.get(), s.get(), q8, padded, nai); }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// fork AIPFIX P1PLAIN-GU prep: per route, the bank slot of its expert into ids and the cold mask (what the mixed
// phase 1 stores for later projections); per bank slot, its weight address for each projection.
static __global__ void moe_p1_plain_prep(const char * ci, size_t ci_nb0, size_t ci_nb1, const float * map,
        int map_size, char * ids, size_t ids_nb0, size_t ids_nb1, float * mask, int n_used, int n_routes,
        int n_slots, const uint8_t * w1, size_t nb1, const uint8_t * w2, size_t nb2, const void ** tab) {
    for (int i = threadIdx.x; i < n_routes; i += blockDim.x) {
        const int u = i % n_used, t = i / n_used;
        const int native = *(const int32_t *) (ci + u*ci_nb0 + t*ci_nb1);
        const int h = native >= 0 && native < map_size ? (int) map[native] : -1;
        *(int32_t *) (ids + u*ids_nb0 + t*ids_nb1) = h;
        mask[i] = h < 0 ? 1.0f : 0.0f;
    }
    for (int j = threadIdx.x; j < n_slots; j += blockDim.x) {
        tab[j] = w1 + (size_t) j*nb1;
        tab[n_slots + j] = w2 + (size_t) j*nb2;
    }
}

void ggml_cuda_mul_mat_id_mixed(ggml_backend_cuda_context & ctx, const ggml_tensor * bank,
        const ggml_tensor * base, ggml_tensor * dst, const char * act_q8,
        const void * const * table, const uint8_t * skip, const uint8_t * resident,
        const ggml_tensor * route_map, ggml_tensor * route_mask,
        const int8_t * act_ai_q, const float * act_ai_s, int phase, const ggml_cuda_moe_mixed_pair * pair,
        const ggml_cuda_moe_mixed_reduce * red) {
    GGML_ASSERT(ggml_cuda_moe_mixed_supported(bank, base));
    // phase 3 = phase 1 over the bank routes only (fork AIPFIX P1HITG down: the 3XS hit kernel ran the cached ones)
    const bool p1_hot_only = phase == 3;
    phase = p1_hot_only ? 1 : phase;
    GGML_ASSERT(phase >= 0 && phase <= 2 && (phase == 0 || resident));
    GGML_ASSERT(!pair || (ggml_cuda_moe_mixed_pair_supported(bank, base, pair->bank, pair->base) &&
            (table == nullptr) == (pair->table == nullptr) && (phase == 0 || pair->resident) &&
            pair->dst->type == GGML_TYPE_F32 && ggml_is_contiguous(pair->dst) && ggml_are_same_shape(pair->dst, dst)));
    const ggml_tensor * w = bank->src[0], * x = bank->src[1], * ids = bank->src[2], * cw = base->src[0], * ci = base->src[2];
    const int K = (int) x->ne[0], M = (int) w->ne[1];
    GGML_ASSERT(!pair || !pair->glu || (pair->glu->type == GGML_TYPE_F32 && ggml_is_contiguous(pair->glu) &&
            ggml_are_same_shape(pair->glu, dst) && M/16*ids->ne[0]*ids->ne[1] <= MOE_MIXED_GLU_TILES &&
            (pair->glu->src[0]->data == dst->data) != (pair->glu->src[0]->data == pair->dst->data)));
    const int xsh = K % 256 == 0 ? 1 : 0;
    const size_t rows = (size_t) x->ne[1]*x->ne[2];
    // q8 is taken from the pool before q and s on every path: the pool frees in reverse order of allocation.
    ggml_cuda_pool_alloc<char> q8(ctx.pool());
    ggml_cuda_pool_alloc<int8_t> q(ctx.pool());
    ggml_cuda_pool_alloc<float> s(ctx.pool());
    GGML_ASSERT((act_ai_q == nullptr) == (act_ai_s == nullptr));
    if (!act_q8) {
        q8.alloc(rows*(GGML_PAD(K, MATRIX_ROW_PADDING)/QK8_1)*sizeof(block_q8_1));
    }
    if (!act_ai_q && !act_q8) {
        char * p = q8.get();
        if (ggml_cuda_moe_mixed_quantize_dual(ctx, bank, x, p, cw->type, q, s)) {
            act_ai_q = q.get();
            act_ai_s = s.get();
            act_q8 = p;
        }
    }
    if (!act_ai_q) {
        ggml_cuda_moe_mixed_quantize_x(ctx, bank, q, s);
        act_ai_q = q.get();
        act_ai_s = s.get();
    }
    if (!act_q8) {
        const int padded = GGML_PAD(K, MATRIX_ROW_PADDING);
        char * p = q8.get();
        quantize_row_q8_1_cuda((const float *) x->data, nullptr, p, cw->type, K,
                x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), x->nb[3]/sizeof(float),
                padded, x->ne[1], x->ne[2], 1, ctx.stream());
        act_q8 = p;
    }
    ai4k::idmap idm{};
    idm.nb02 = w->nb[2]; idm.direct_ids = (const char *) ids->data;
    idm.direct_nb0 = ids->nb[0]; idm.direct_nb1 = ids->nb[1];
    idm.direct_n_used = (int) ids->ne[0]; idm.direct_ne11 = (int) x->ne[1]; idm.direct_n_expert = (int) w->ne[2];
    GGML_ASSERT((route_map == nullptr) == (route_mask == nullptr));
    if (route_map) {
        GGML_ASSERT(route_map->type == GGML_TYPE_F32 && ggml_is_contiguous(route_map));
        GGML_ASSERT(ggml_nelements(route_map) == cw->ne[2]);
        GGML_ASSERT(route_mask->type == GGML_TYPE_F32 && ggml_is_contiguous(route_mask));
        GGML_ASSERT(ggml_nelements(route_mask) == ggml_nelements(ids));
        idm.direct_ids = (const char *) ci->data;
        idm.direct_nb0 = ci->nb[0]; idm.direct_nb1 = ci->nb[1];
        idm.direct_map = (const float *) route_map->data;
        idm.direct_map_size = (int) cw->ne[2];
    }
    // The phase-2 launch holds no bank or resident routes: 16-row blocks of four warps spread its few copied
    // routes over four times the blocks of an SPW grid (each row's arithmetic is the same; the epilogues count
    // 16-row slices either way). GGML_MOE_BANK_MIXED_P2_FINE=0 keeps the SPW grid.
    static const bool p2_fine = ai4_env_int("GGML_MOE_BANK_MIXED_P2_FINE", nullptr, 1) != 0;
    const bool fine = p2_fine && phase == 2;
    // Hot K=640 downs: the slab-per-warp grid gives one warp 16 rows and all of K (2.5 units per warp, so the
    // 4-stage prefetch never fills; d9 traces: AIT2_U down 35.7 us vs Q2_0 sw 27.9, AIT4_U 55-105 vs IQ4_NL 35-44).
    // Default: the 16-row split-K blocks (M/16 x routes x tokens) that gate/up used before SPW. The k order changes
    // (KLD-gated, not identity). GGML_CUDA_AI23_DOWN_SPW=1 keeps the SPW grid for K=640.
    static const bool down_spw = ai4_env_int("GGML_CUDA_AI23_DOWN_SPW", nullptr, 0) != 0;
    // Opt-in split-K grouped hot launch (GGML_MOE_BANK_MIXED_SPLITK=1): multi-token, AI+ bank types.
    static const bool splitk_env = ai4_env_int("GGML_MOE_BANK_MIXED_SPLITK", nullptr, 0) != 0;
    const bool splitk = splitk_env && !fine && w->type != GGML_TYPE_IQ4_NL && ids->ne[1] > 1;
    const bool spw = !fine && !splitk && w->type != GGML_TYPE_IQ4_NL && (K != 640 || down_spw) &&
            ai4_spw_enabled(M, K, idm, (int) ggml_nelements(ids));
    // Compact phase 2 (as the native miss list): four blocks per 16-row tile walk only the routes phase 2 owns,
    // instead of one block per route and tile that mostly exits. GGML_MOE_BANK_MIXED_P2_COMPACT=0 opts out.
    static const bool p2_compact_env = ai4_env_int("GGML_MOE_BANK_MIXED_P2_COMPACT", nullptr, 1) != 0;
    const bool p2_compact = p2_compact_env && fine && ggml_nelements(ids) <= 64;
    const int p2_n_tok = p2_compact ? (int) ids->ne[1] : 0;
    // Blocks per 16-row tile in compact phase 2: each block takes every gridDim.y-th miss route, so with four blocks
    // a layer's 1-3 misses run one route per block, serially per tile (d9: 12.2 us gate+up pair / 6.8 down mean,
    // 2.8 / 3.1 min, vs the native list kernel 4.3). Default 8 spreads misses over twice the blocks; the per-route
    // arithmetic and k order are unchanged (identity). GGML_MOE_BANK_MIXED_P2_Y=4 restores the old grid.
    static const int p2_y = std::min(64, std::max(1, ai4_env_int("GGML_MOE_BANK_MIXED_P2_Y", nullptr, 8)));
    // Slabs per hit-first block: 4 warps x 16 rows is 20 blocks per route for a 640-row projection (the fused 3XS
    // hit kernel runs 80); 2 warps doubles the block count at the same warps per SM and keeps each row's k order.
    // GGML_CUDA_AI23_MIXED_SPW_WARPS=2|4 (default 4).
    static const int spw_warps = ai4_env_int("GGML_CUDA_AI23_MIXED_SPW_WARPS", nullptr, 4) == 2 ? 2 : 4;
    const int slabs_per_block = spw ? spw_warps : 1;
    // fork AIPFIX P1PLAIN: phase 3 of a down projection (bank routes only; the 3XS hit kernel ran the cached ones,
    // and the down ids already hold bank slots) runs the plain AI+ direct GEMV, the MUL_MAT_ID kernel that isolated
    // ncu measured at 63-79% of DRAM speed, instead of the mixed kernel (22% occupancy). Routes without a bank slot
    // exit unwritten, as in phase 3. The k order may differ (KLD-close class). Default 1 (down only): paired Taichi
    // coding 100K 11-04, 6 pairs, width-matched ms/round -2.4% (p=.008), writing tok/s +2.5% (p=.032).
    // GGML_MOE_BANK_P1_PLAIN=0 keeps the mixed kernel; =2 takes the bank gate/up instead (P1PLAIN-GU below,
    // measured slower), =3 both.
    static const int p1_plain_mode = ai4_env_int("GGML_MOE_BANK_P1_PLAIN", nullptr, 1);
    const bool p1_plain = (p1_plain_mode & 1) != 0;
    if (p1_plain && p1_hot_only && !pair && !red && !route_map && w->type != GGML_TYPE_IQ4_NL) {
        const int n_tok = (int) ids->ne[1], n_pairs = (int) ggml_nelements(ids);
        const uint8_t * W = (const uint8_t *) w->data;
        float * Y = (float *) dst->data;
        bool ok = false;
        switch (ai4_lay_of(w->type)) {
#define AI4_P1_PLAIN(L) \
            case L: ok = xsh ? ai4_mmvr_try<L, 1, true>(W, act_ai_q, act_ai_s, Y, M, n_tok, K, ctx.stream(), idm, n_pairs) \
                             : ai4_mmvr_try<L, 0, true>(W, act_ai_q, act_ai_s, Y, M, n_tok, K, ctx.stream(), idm, n_pairs); break;
            AI4_P1_PLAIN(ai4k::LAY_AIT2_U)
            AI4_P1_PLAIN(ai4k::LAY_AIT2P_U)
            AI4_P1_PLAIN(ai4k::LAY_AIT3_U)
            AI4_P1_PLAIN(ai4k::LAY_AIT4_U)
            AI4_P1_PLAIN(ai4k::LAY_AIT2_U2)
            AI4_P1_PLAIN(ai4k::LAY_AIT3_U2)
            AI4_P1_PLAIN(ai4k::LAY_AIT4_U2)
            AI4_P1_PLAIN(ai4k::LAY_AIT2_U2_512)
            AI4_P1_PLAIN(ai4k::LAY_AIT3_U2_512)
            AI4_P1_PLAIN(ai4k::LAY_AIT4_U2_512)
#undef AI4_P1_PLAIN
            default: break;
        }
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            fprintf(stderr, "[moe-bank] P1PLAIN first phase-3 down: type=%d K=%d M=%d plain=%d\n", (int) w->type, K, M, (int) ok);
        }
        if (ok) {
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    // fork AIPFIX P1PLAIN-GU: phase 1 of the bank gate/up under P1HITG (bank routes only) runs the plain AI+ table
    // GEMV (gate and up in one launch, fused SwiGLU; routes of one expert share a weight read at >= 4 tokens)
    // instead of the mixed kernel. A prep kernel writes what phase 1 wrote for later projections (bank slot ids,
    // route mask) and a slot -> weight table per projection. The k order may differ (KLD-close class).
    if ((p1_plain_mode & 2) && phase == 1 && pair && pair->hot_only && pair->glu && route_map && !red &&
            ids->ne[2] == 1 && w->type != GGML_TYPE_IQ4_NL && pair->bank->src[0]->type == w->type &&
            pair->bank->src[0]->ne[2] == w->ne[2] && M % 16 == 0 &&
            (int64_t) (M/16)*ids->ne[0]*ids->ne[1] <= ai4k::GLU_PAIR_TILES) {
        const int n_used = (int) ids->ne[0], n_tok = (int) ids->ne[1], n_slots = (int) w->ne[2];
        ggml_cuda_pool_alloc<const void *> tab(ctx.pool(), 2*(size_t) n_slots);
        const ggml_tensor * w2 = pair->bank->src[0];
        moe_p1_plain_prep<<<1, 256, 0, ctx.stream()>>>((const char *) ci->data, ci->nb[0], ci->nb[1],
                (const float *) route_map->data, (int) ggml_nelements(route_map), (char *) ids->data, ids->nb[0],
                ids->nb[1], (float *) route_mask->data, n_used, n_used*n_tok, n_slots,
                (const uint8_t *) w->data, w->nb[2], (const uint8_t *) w2->data, w2->nb[2], tab.get());
        CUDA_CHECK(cudaGetLastError());
        ai4k::idmap pm{};
        pm.nb02 = w->nb[2];
        pm.direct_ids = (const char *) ids->data;
        pm.direct_nb0 = ids->nb[0]; pm.direct_nb1 = ids->nb[1];
        pm.direct_n_used = n_used; pm.direct_ne11 = (int) x->ne[1]; pm.direct_n_expert = n_slots;
        pm.table = tab.get();
        pm.table2 = tab.get() + n_slots;
        pm.y2 = (float *) pair->dst->data;
        const bool gate_first = pair->glu->src[0]->data == dst->data;
        pm.glu = (float *) pair->glu->data;
        pm.glu_gate = (const float *) (gate_first ? dst : pair->dst)->data;
        pm.glu_up = (const float *) (gate_first ? pair->dst : dst)->data;
        float * Y = (float *) dst->data;
        bool ok = false;
        switch (ai4_lay_of(w->type)) {
#define AI4_P1_PLAIN_GU(L) \
            case L: ok = xsh ? ai4_mmvr_try<L, 1, true>(nullptr, act_ai_q, act_ai_s, Y, M, n_tok, K, ctx.stream(), pm, n_used*n_tok) \
                             : ai4_mmvr_try<L, 0, true>(nullptr, act_ai_q, act_ai_s, Y, M, n_tok, K, ctx.stream(), pm, n_used*n_tok); break;
            AI4_P1_PLAIN_GU(ai4k::LAY_AIT2_U)
            AI4_P1_PLAIN_GU(ai4k::LAY_AIT2P_U)
            AI4_P1_PLAIN_GU(ai4k::LAY_AIT3_U)
            AI4_P1_PLAIN_GU(ai4k::LAY_AIT4_U)
            AI4_P1_PLAIN_GU(ai4k::LAY_AIT2_U2)
            AI4_P1_PLAIN_GU(ai4k::LAY_AIT3_U2)
            AI4_P1_PLAIN_GU(ai4k::LAY_AIT4_U2)
            AI4_P1_PLAIN_GU(ai4k::LAY_AIT2_U2_512)
            AI4_P1_PLAIN_GU(ai4k::LAY_AIT3_U2_512)
            AI4_P1_PLAIN_GU(ai4k::LAY_AIT4_U2_512)
#undef AI4_P1_PLAIN_GU
            default: break;
        }
        static std::atomic<bool> logged_gu{false};
        if (!logged_gu.exchange(true)) {
            fprintf(stderr, "[moe-bank] P1PLAIN-GU first bank gate/up: type=%d K=%d M=%d slots=%d tokens=%d plain=%d\n",
                    (int) w->type, K, M, n_slots, n_tok, (int) ok);
        }
        if (ok) {
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        // declined: the mixed phase 1 below rewrites the same slot ids and mask
    }
    const dim3 grid((M/16 + slabs_per_block - 1)/slabs_per_block*(pair ? 2 : 1), p2_compact ? p2_y : ids->ne[0], p2_compact ? 1 : ids->ne[1]);
    moe_mixed_second second{};
    if (pair) {
        second = { (const uint8_t *) pair->bank->src[0]->data, (float *) pair->dst->data,
                   (const char *) pair->base->src[0]->data, pair->table, pair->skip, pair->resident,
                   nullptr, nullptr, nullptr };
        if (pair->glu) {
            const bool gate_first = pair->glu->src[0]->data == dst->data;
            second.glu_gate = (const float *) (gate_first ? dst : pair->dst)->data;
            second.glu_up = (const float *) (gate_first ? pair->dst : dst)->data;
            second.glu = (float *) pair->glu->data;
        }
    }
    // Hot gate+up of a paired SPW launch in one block (warp pairs, block-local SwiGLU); cold routes keep the
    // two-half grid. Default on; GGML_CUDA_AI23_MIXED_PAIR_WARP=0 opts out.
    static const bool pair_warp = ai4_env_int("GGML_CUDA_AI23_MIXED_PAIR_WARP", nullptr, 1) != 0;
    second.pair_warp = pair && spw && pair_warp;
    // Cold (base-type) routes grouped by expert in multi-token launches. Off by default: the paired coding-100K run
    // (f3b-speed) measured it 0.65 ms/round slower than ungrouped (p = 0.049). GGML_MOE_BANK_MIXED_COLD_GROUP=1 opts in.
    static const bool cold_group = ai4_env_int("GGML_MOE_BANK_MIXED_COLD_GROUP", nullptr, 0) != 0;
    second.cold_group = cold_group;
    second.res_both = pair && pair->res_both;
    second.hot_only = phase == 1 && (p1_hot_only || (pair && pair->hot_only));
    second.splitk = splitk;
    GGML_ASSERT(!red || (!pair && ggml_cuda_moe_mixed_reduce_supported(dst, *red)));
    if (red) {
        second.red_w = (const float *) red->weights->data;
        second.red_bank = (const int32_t *) red->bank_ids->data;
        second.red_bank_stride = red->bank_ids->nb[1]/sizeof(int32_t);
        second.red_dst = (float *) red->dst->data;
        second.red_tree = ggml_cuda_moe_mixed_reduction_tree(dst);
    }
    static const int trace = getenv("GGML_MOE_BANK_MIXED_TRACE") ? atoi(getenv("GGML_MOE_BANK_MIXED_TRACE")) : 0;
    const int cfg = ai4_mmvr_cfg();
    const bool iq4_hot_single = w->type == GGML_TYPE_IQ4_NL && ids->ne[1] == 1;
    // moe_mixed_rows_single partials (IQ4 hot and one-token cold rows).
    const size_t iq4_smem = ids->ne[1] == 1 ? 3*16*32*sizeof(float) : 0;
    const bool two_warps = !fine && !iq4_hot_single && (cfg == 212 || (cfg == 0 && ids->ne[1] > 1 && K >= 1024));
    static const bool single = ai4_env_int("GGML_CUDA_AI23_MMVR_SINGLE_ID", nullptr, 0) != 0 ||
                               ai4_env_int("GGML_CUDA_AI23_VERIFY_COMPACT", nullptr, 0) != 0;
    // Deeper hot-route weight prefetch; the K order and arithmetic are unchanged.
    static const int spw_stages_all = [] {
        const int v = ai4_env_int("GGML_CUDA_AI23_MIXED_STAGES", nullptr, 4);
        return v == 2 || v == 8 ? v : 4;
    }();
    // Phase 1 runs while the layer's miss copy streams from host memory (same as the native hit pass): a shallower
    // pipeline (smaller shared-memory stages, fewer loads in flight) leaves the copy kernel room. Same K order and
    // arithmetic. Default 0 keeps the common depth (no measured gain, AIPTAB r52); =2|4|8 opts in.
    static const int p1_stages = [] {
        const int v = ai4_env_int("GGML_MOE_BANK_MIXED_P1_STAGES", nullptr, 0);
        return v == 2 || v == 4 || v == 8 ? v : 0;
    }();
    const int spw_stages = phase == 1 && p1_stages ? p1_stages : spw_stages_all;
#define MOE_MIXED_LAUNCH(T, IQ4, L, XSH, KT, WARPS, SINGLE, SPW, ST) \
    moe_mixed_mmv<T, IQ4, L, XSH, KT, WARPS, SINGLE, SPW, ST><<<grid, WARPS*32, std::max((size_t) (WARPS*ST*ai4k::mmv_stage_bytes<true, L>()), iq4_smem), ctx.stream()>>>( \
            (const uint8_t *) w->data, act_ai_q, act_ai_s, (float *) dst->data, M, K, idm, \
            (const char *) cw->data, table, cw->type, cw->nb[2], cw->nb[1], (const int32_t *) ci->data, \
            ci->nb[1]/sizeof(int32_t), (int) cw->ne[2], (const block_q8_1 *) act_q8, skip, resident, \
            route_map && phase != 2 ? (char *) ids->data : nullptr, ids->nb[1], route_mask ? (float *) route_mask->data : nullptr, phase, p2_n_tok, second)
#define MOE_MIXED_SINGLE(T, L, XSH, KT, WARPS) \
    if (single) { MOE_MIXED_LAUNCH(T, false, L, XSH, KT, WARPS, true, false, 2); } \
    else        { MOE_MIXED_LAUNCH(T, false, L, XSH, KT, WARPS, false, false, 2); }
#define MOE_MIXED_WARPS(T, L, XSH, KT) \
    if (spw && spw_warps == 2)       { MOE_MIXED_LAUNCH(T, false, L, XSH, KT, 2, false, true, 4); } \
    else if (spw && spw_stages == 8) { MOE_MIXED_LAUNCH(T, false, L, XSH, KT, 4, false, true, 8); } \
    else if (spw && spw_stages == 4) { MOE_MIXED_LAUNCH(T, false, L, XSH, KT, 4, false, true, 4); } \
    else if (spw)       { MOE_MIXED_LAUNCH(T, false, L, XSH, KT, 4, false, true, 2); } \
    else if (splitk)    { MOE_MIXED_LAUNCH(T, false, L, XSH, KT, 4, false, false, 2); } \
    else if (two_warps) { MOE_MIXED_SINGLE(T, L, XSH, KT, 2); } \
    else                { MOE_MIXED_SINGLE(T, L, XSH, KT, 4); }
#define MOE_MIXED_SHAPE(L) \
    if (K == 640 && ai4_mmvr_kt())       { MOE_MIXED_WARPS(GGML_TYPE_COUNT, L, 0, 640); } \
    else if (K == 2560 && ai4_mmvr_kt()) { MOE_MIXED_WARPS(GGML_TYPE_COUNT, L, 1, 2560); } \
    else if (xsh)                      { MOE_MIXED_WARPS(GGML_TYPE_COUNT, L, 1, 0); } \
    else                               { MOE_MIXED_WARPS(GGML_TYPE_COUNT, L, 0, 0); }
    // IQ4 banks have no AI arithmetic; their unused layout, K and SINGLE choices need no variants.
    if (w->type == GGML_TYPE_IQ4_NL) {
        if (two_warps) { MOE_MIXED_LAUNCH(GGML_TYPE_IQ4_NL, true, ai4k::LAY_AIT2_U, 0, 0, 2, false, false, 2); }
        else           { MOE_MIXED_LAUNCH(GGML_TYPE_IQ4_NL, true, ai4k::LAY_AIT2_U, 0, 0, 4, false, false, 2); }
    // Limit format specializations to production pairs; other shapes retain the generic dispatch.
    } else if (ai4_mmvr_kt() && K == 2560 && M == 640 && w->type == GGML_TYPE_AIT2_U && cw->type == GGML_TYPE_IQ2_XXS) {
        MOE_MIXED_WARPS(GGML_TYPE_IQ2_XXS, ai4k::LAY_AIT2_U, 1, 2560);
    } else if (ai4_mmvr_kt() && K == 2560 && M == 640 && w->type == GGML_TYPE_AIT2_U && cw->type == GGML_TYPE_IQ2_XS) {
        MOE_MIXED_WARPS(GGML_TYPE_IQ2_XS, ai4k::LAY_AIT2_U, 1, 2560);
    } else if (ai4_mmvr_kt() && K == 2560 && M == 640 && w->type == GGML_TYPE_AIT2_U && cw->type == GGML_TYPE_IQ2_S) {
        MOE_MIXED_WARPS(GGML_TYPE_IQ2_S, ai4k::LAY_AIT2_U, 1, 2560);
    } else if (ai4_mmvr_kt() && K == 2560 && M == 640 && w->type == GGML_TYPE_AIT3_U && cw->type == GGML_TYPE_IQ3_XXS) {
        MOE_MIXED_WARPS(GGML_TYPE_IQ3_XXS, ai4k::LAY_AIT3_U, 1, 2560);
    } else if (ai4_mmvr_kt() && K == 2560 && M == 640 && w->type == GGML_TYPE_AIT3_U && cw->type == GGML_TYPE_IQ3_S) {
        MOE_MIXED_WARPS(GGML_TYPE_IQ3_S, ai4k::LAY_AIT3_U, 1, 2560);
    } else if (ai4_mmvr_kt() && K == 640 && M == 2560 && w->type == GGML_TYPE_AIT2_U && cw->type == GGML_TYPE_Q2_0) {
        MOE_MIXED_WARPS(GGML_TYPE_Q2_0, ai4k::LAY_AIT2_U, 0, 640);
    } else if (ai4_mmvr_kt() && K == 640 && M == 2560 && w->type == GGML_TYPE_AIT4_U && cw->type == GGML_TYPE_IQ4_NL) {
        MOE_MIXED_WARPS(GGML_TYPE_IQ4_NL, ai4k::LAY_AIT4_U, 0, 640);
    } else if (w->type == GGML_TYPE_AIT4_U) {
        if (ai4_mmvr_kt()) { MOE_MIXED_WARPS(GGML_TYPE_COUNT, ai4k::LAY_AIT4_U, 0, 640); }
        else               { MOE_MIXED_WARPS(GGML_TYPE_COUNT, ai4k::LAY_AIT4_U, 0, 0); }
    } else if (w->type == GGML_TYPE_AIT2_U) {
        MOE_MIXED_SHAPE(ai4k::LAY_AIT2_U);
    } else if (ai4_mmvr_kt() && K == 2560 && M == 640 && w->type == GGML_TYPE_AIT2P_U && cw->type == GGML_TYPE_IQ2_XXS) {
        MOE_MIXED_WARPS(GGML_TYPE_IQ2_XXS, ai4k::LAY_AIT2P_U, 1, 2560);
    } else if (ai4_mmvr_kt() && K == 2560 && M == 640 && w->type == GGML_TYPE_AIT2P_U && cw->type == GGML_TYPE_IQ2_XS) {
        MOE_MIXED_WARPS(GGML_TYPE_IQ2_XS, ai4k::LAY_AIT2P_U, 1, 2560);
    } else if (ai4_mmvr_kt() && K == 2560 && M == 640 && w->type == GGML_TYPE_AIT2P_U && cw->type == GGML_TYPE_IQ2_S) {
        MOE_MIXED_WARPS(GGML_TYPE_IQ2_S, ai4k::LAY_AIT2P_U, 1, 2560);
    } else if (ai4_mmvr_kt() && K == 640 && M == 2560 && w->type == GGML_TYPE_AIT2P_U && cw->type == GGML_TYPE_Q2_0) {
        MOE_MIXED_WARPS(GGML_TYPE_Q2_0, ai4k::LAY_AIT2P_U, 0, 640);
    } else if (w->type == GGML_TYPE_AIT2P_U) {
        MOE_MIXED_SHAPE(ai4k::LAY_AIT2P_U);
    } else if (w->type == GGML_TYPE_AIT2_U2) {
        MOE_MIXED_SHAPE(ai4k::LAY_AIT2_U2);
    } else if (w->type == GGML_TYPE_AIT3_U2) {
        MOE_MIXED_SHAPE(ai4k::LAY_AIT3_U2);
    } else if (w->type == GGML_TYPE_AIT4_U2) {
        MOE_MIXED_SHAPE(ai4k::LAY_AIT4_U2);
    } else {
        MOE_MIXED_SHAPE(ai4k::LAY_AIT3_U);
    }
#undef MOE_MIXED_SHAPE
#undef MOE_MIXED_WARPS
#undef MOE_MIXED_SINGLE
#undef MOE_MIXED_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    if (trace) {
        fprintf(stderr, "[moe-bank-mixed] launch K=%d M=%d routes=%lld width=%lld bank=%s base=%s table=%d routing=%d spw=%d phase=%d pair=%d glu=%d reduce=%d pw=%d\n",
                K, M, (long long) ids->ne[0], (long long) ids->ne[1], ggml_type_name(w->type), ggml_type_name(cw->type), table != nullptr, route_map != nullptr, spw, phase, pair != nullptr, pair && pair->glu, red != nullptr, (int) second.pair_warp);
    }
}
#undef MOE_MIXED_TYPES
// Fractional pair path. Reuse the numerically checked pair decoder and existing
// activation rotation; keep the fractional rate separate from integer AI+ dispatch.
bool ggml_cuda_aif25_supported(const ggml_tensor * op) {
    const auto * w = op->src[0]; const auto * x = op->src[1];
    return op->op == GGML_OP_MUL_MAT && (w->type == GGML_TYPE_AIF25_U || w->type == GGML_TYPE_AIF25_U2 || w->type == GGML_TYPE_AIF175_U2 ||
         w->type == GGML_TYPE_AIF25_U2_512) &&
        x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        w->ne[0] > 0 && w->ne[0] <= INT32_MAX && w->ne[1] > 0 && w->ne[1] <= INT32_MAX &&
        w->ne[2] == 1 && w->ne[3] == 1 &&
        w->ne[0] % 128 == 0 && w->ne[1] % 16 == 0 &&
        (w->type != GGML_TYPE_AIF25_U2 || w->ne[0] % 640 == 0) &&
        (w->type != GGML_TYPE_AIF175_U2 || w->ne[0] % 512 == 0) &&
        (w->type != GGML_TYPE_AIF25_U2_512 || w->ne[0] % 512 == 0) &&
        ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(op);
}

// [PP27] Exact prompt path for AIF25_U. GGML_CUDA_AIF25_MMQ = token tile of magic2::mmq (64, the default; 32 or 128;
// 0 = off, the old mmv loop), used at N >= GGML_CUDA_AIF25_MMQ_MIN tokens (default 64; 33 closes the 33..63
// gap where aif_narrow stops at 32, opt-in until gated); GGML_CUDA_AIF25_MMQ_STRIPS =
// 16-row strips per block (1, the default, or 2; tile 128 takes 1). The output is bit-identical to magic2::mmv, which
// decodes the weights once per 8 tokens. GGML_CUDA_AIF25_MMQ_CHECK=1 (debug; synchronizes, so run it with CUDA graphs
// off) also runs mmv into a scratch buffer and aborts on the first call whose outputs differ in any bit (logs calls 1-4
// and every power of two; =2 logs every call).
static int aif25_mmq_tile() {
    static const int v = ai4_env_int("GGML_CUDA_AIF25_MMQ", nullptr, 64);
    return v;
}

static int aif25_mmq_min() {
    static const int v = std::max(9, ai4_env_int("GGML_CUDA_AIF25_MMQ_MIN", nullptr, 64));
    return v;
}

static int aif25_mmq_strips() {
    static const int v = ai4_env_int("GGML_CUDA_AIF25_MMQ_STRIPS", nullptr, 1);
    return v;
}

// [K126] GGML_CUDA_AIF_RS_MMQ=0: keep the row-scale types (AIF25_U2, AIF25_U2_512, AIF175_U2) on the mmv loop at prompt
// widths (the pre-K126 path; kill switch). Default 1: they take magic2::mmq like AIF25_U, bit-identical to mmv.
static int aif_rs_mmq() {
    static const int v = ai4_env_int("GGML_CUDA_AIF_RS_MMQ", nullptr, 1);
    return v;
}

// [KAIMULTI] GGML_CUDA_AIF_NARROW=0: widths 9..32 run the mmv loop (one weight decode per 8 tokens; kill switch). Default 1:
// magic2::mmq with all N tokens in one tile, one decode per weight unit, bit-identical to mmv.
// GGML_CUDA_AIF_NARROW_MIN / _MAX: the inclusive width range (defaults 9 / 32; clamped to 9..32).
static bool aif_narrow(int64_t n) {
    static const int on = ai4_env_int("GGML_CUDA_AIF_NARROW", nullptr, 1);
    static const int lo = std::min(32, std::max(9, ai4_env_int("GGML_CUDA_AIF_NARROW_MIN", nullptr, 9)));
    static const int hi = std::min(32, std::max(9, ai4_env_int("GGML_CUDA_AIF_NARROW_MAX", nullptr, 32)));
    return on != 0 && n >= lo && n <= hi;
}

static int aif25_mmq_check() {
    static const int v = ai4_env_int("GGML_CUDA_AIF25_MMQ_CHECK", nullptr, 0);
    return v;
}

// [K126] GGML_CUDA_AIF_MMV_PF=0: the mmv weight loads without the one-unit register prefetch (pre-K126; A/B and kill
// switch). Default 1. Bit-identical either way.
static int aif_mmv_pf() {
    static const int v = ai4_env_int("GGML_CUDA_AIF_MMV_PF", nullptr, 1);
    return v;
}

// [WREAD08] GGML_CUDA_AIF_MMVX: decode widths (N <= 8) at small M take magic2::mmvx, G groups of four warps per 16-row
// strip (bit-identical to mmv, see magic2-v2.cuh). Unset or 0 = off (release mmv everywhere; measured neutral on the
// 8 GB f100 gate, 50.60 -> 50.56). -1 = auto: G = 2 when mmv would keep fewer than L warps
// per SM in flight ((M / 16) * 4 < L * SMs), else mmv. L = 30 for AIF175_U2 (its decode is the most latency-bound: on a
// Taichi 3090 G = 2 is +42-55% at M = 5120 and +5-18% at M = 6144, N 2-8), 17 for AIF25_U / AIF25_U2 (+17-24% at
// M = 5120; slower at M >= 10240).
// 2, 3 or 4 = force that G wherever K / 128 is a multiple of 4 G.
static int aif_mmvx_env() {
    static const int v = ai4_env_int("GGML_CUDA_AIF_MMVX", nullptr, 0);
    return v;
}

static int aif_mmvx_groups(ggml_type type, int M, int K, int64_t N, int nsm) {
    const int e = aif_mmvx_env();
    if (e == 0 || N < 1 || N > 8 || nsm <= 0) {
        return 0;
    }
    if (e > 0) {
        // a forced G runs only where it qualifies (2..4 groups, K / 128 a multiple of 4 G); elsewhere mmv
        return e >= 2 && e <= 4 && (K / 128) % (4 * e) == 0 ? e : 0;
    }
    const int64_t warps = int64_t(M / 16) * 4;
    const int64_t limit = type == GGML_TYPE_AIF175_U2 ? 30 : 17;
    return warps < limit * nsm && (K / 128) % 8 == 0 ? 2 : 0;
}

template <int XSH, bool ROW_SCALE = false, int B = 5, int V = 2, uint32_t C = AIF25_MUL, int SCALE_CHUNKS = 5>
static void aif25_mmv(const uint8_t * w, const int8_t * q, const float * scales, float * y, int M, int K, int64_t N,
                      cudaStream_t stream, const uint8_t * group_mask = nullptr, int groups = 0) {
    if (groups >= 2 && group_mask == nullptr && N <= 8 &&
            magic2::mmvx_launch<B,V,C,XSH,ROW_SCALE,SCALE_CHUNKS>(groups, w, q, scales, y, M, K, (int) N, stream)) {
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // CUDA grid.y is limited to 65535; each block handles eight activation rows.
    for (int64_t n0 = 0; n0 < N; n0 += 8*65535) {
        const int nr = (int) std::min<int64_t>(N-n0, 8*65535);
        const dim3 grid(M/16, (nr+7)/8);
        const float * xs = scales + (size_t)n0*(K >> (7+XSH));
        if (group_mask != nullptr) {
            // [KAIFUSE R2] row-group subset (draft shortlist); the PF kernel, bit-identical to the plain one
            magic2::mmv<B,V,C,XSH,ROW_SCALE,SCALE_CHUNKS,true,true><<<grid,128,0,stream>>>(w, q+(size_t)n0*K, xs, y+(size_t)n0*M, M,K,nr, group_mask);
        } else if (aif_mmv_pf()) {
            magic2::mmv<B,V,C,XSH,ROW_SCALE,SCALE_CHUNKS,true><<<grid,128,0,stream>>>(w, q+(size_t)n0*K, xs, y+(size_t)n0*M, M,K,nr);
        } else {
            magic2::mmv<B,V,C,XSH,ROW_SCALE,SCALE_CHUNKS><<<grid,128,0,stream>>>(w, q+(size_t)n0*K, xs, y+(size_t)n0*M, M,K,nr);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

// The mmv call for each fractional type (also the reference of GGML_CUDA_AIF25_MMQ_CHECK).
// groups >= 2: magic2::mmvx where the shape qualifies ([WREAD08]); 0 = magic2::mmv.
static void aif25_mmv_type(ggml_type type, int xsh, const uint8_t * w, const int8_t * q, const float * scales, float * y,
                           int M, int K, int64_t N, cudaStream_t stream, const uint8_t * group_mask = nullptr, int groups = 0) {
    if (type == GGML_TYPE_AIF175_U2) {
        aif25_mmv<1, true, 7, 4, AIF175_MUL, 4>(w, q, scales, y, M, K, N, stream, group_mask, groups);
    } else if (type == GGML_TYPE_AIF25_U2_512) {
        // K % 512 == 0, so activation scales always cover 256 columns (xsh == 1); four chunks share the row scales.
        aif25_mmv<1, true, 5, 2, AIF25_MUL, 4>(w, q, scales, y, M, K, N, stream, group_mask, groups);
    } else if (type == GGML_TYPE_AIF25_U2 && xsh) {
        aif25_mmv<1, true>(w, q, scales, y, M, K, N, stream, group_mask, groups);
    } else if (type == GGML_TYPE_AIF25_U2) {
        aif25_mmv<0, true>(w, q, scales, y, M, K, N, stream, group_mask, groups);
    } else if (xsh) {
        aif25_mmv<1>(w, q, scales, y, M, K, N, stream, group_mask, groups);
    } else {
        aif25_mmv<0>(w, q, scales, y, M, K, N, stream, group_mask, groups);
    }
}

static __global__ void k_aif25_bits_differ(const float * __restrict__ a, const float * __restrict__ b, const int64_t n,
                                           unsigned long long * __restrict__ count) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && __float_as_uint(a[i]) != __float_as_uint(b[i])) {
        atomicAdd(count, 1ULL);
    }
}

void ggml_cuda_mul_mat_aif25(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
                            const ggml_tensor * x, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_aif25_supported(dst));
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    GGML_ASSERT(GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE);
    const int K = w->ne[0], M = w->ne[1];
    const int64_t N = ggml_nrows(x);
    const int xsh = K % 256 == 0 ? 1 : 0;
    auto stream = ctx.stream();
    ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
    ggml_cuda_pool_alloc<float> sa(ctx.pool());
    int8_t * qp = nullptr;
    float  * sp = nullptr;
    // quantize_act's float4 loads need 16-B aligned rows (K % 128 == 0 keeps every row aligned; as ggml_cuda_mul_mat_ai4)
    GGML_ASSERT(((uintptr_t) x->data & 15) == 0);
    // The pair kernel reads rotated columns in their original order. [KAIFUSE R1] shared per input group.
    ai4_prep(ctx, dst->src[1] == x ? x : nullptr, (const float *) x->data, N, K, xsh, AI4_PREP_LINEAR, qa, sa, qp, sp);
    const uint8_t * wd = (const uint8_t *) w->data;
    float * y = (float *) dst->data;
    const int tile = aif25_mmq_tile();
    // [K126] the row-scale types (AIF25_U2, AIF175_U2, AIF25_U2_512) take mmq too, unless GGML_CUDA_AIF_RS_MMQ=0
    const bool row_scale = w->type != GGML_TYPE_AIF25_U;
    // [KAIMULTI] the narrow kernel obeys the same kill switches (GGML_CUDA_AIF25_MMQ=0, GGML_CUDA_AIF_RS_MMQ=0) plus its own
    const bool mmq_ok = (!row_scale || aif_rs_mmq()) && tile > 0;
    const bool wide = mmq_ok && N >= aif25_mmq_min();
    if (wide && N < 64) {   // only reachable with GGML_CUDA_AIF25_MMQ_MIN below the default 64: one line as engagement proof
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            fprintf(stderr, "[aif-mmq-min] first wide prompt launch below 64 tokens: N=%d\n", (int) N);
        }
    }
    // [OPT10] GGML_CUDA_AIF_ASYNC=1 (default off): the verify-width tile and the mmv tiling of the widths between 8 and
    // the prompt threshold take the cp.async kernel of aif-async-mmv.cu (bit-identical to mmv; also covered by
    // GGML_CUDA_AIF25_MMQ_CHECK). The mmq kill switches (GGML_CUDA_AIF25_MMQ=0, GGML_CUDA_AIF_RS_MMQ=0) still give mmv.
    // [K126-4] GGML_CUDA_AIF_STAGED_GEMM=1 (default off): prompt widths try the cp.async-staged GEMM first (bit-identical)
    const bool aif_async = ggml_cuda_aif_async_enabled();
    // KLM-TYPECOV: AIFL(x) logs the leaf family after the launch that returned true and itself returns true, so the condition's value is unchanged
    const auto AIFL = [&](const char * fam) { GGML_CUDA_PATH_FAM(fam, "mul_mat", w, N); return true; };
    (void) AIFL;
    if ((wide && ((ggml_cuda_aif_staged_gemm_enabled() && ggml_cuda_aif_staged_gemm(w->type, xsh, wd, qp, sp, y, M, K, N, stream) && AIFL("aif-staged")) ||
                  (ggml_cuda_aif25_mmq(w->type, xsh, tile, aif25_mmq_strips(), wd, qp, sp, y, M, K, N, stream) && AIFL("aif-mmq")))) ||
            (mmq_ok && aif_narrow(N) && (aif_async
                ? (ggml_cuda_aif_async_mm(w->type, xsh, (int) ((N + 7)/8), wd, qp, sp, y, M, K, N, stream) && AIFL("aif-async"))
                : (ggml_cuda_aif25_mmq_narrow(w->type, xsh, wd, qp, sp, y, M, K, N, stream) && AIFL("aif-narrow")))) ||
            (aif_async && mmq_ok && N > 8 && N < aif25_mmq_min() &&
                ggml_cuda_aif_async_mm(w->type, xsh, 1, wd, qp, sp, y, M, K, N, stream) && AIFL("aif-async"))) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (aif25_mmq_check()) {
            CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
            if (capture != cudaStreamCaptureStatusNone) {
                static std::atomic<bool> warned{false};
                if (!warned.exchange(true)) {
                    GGML_LOG_WARN("[AIF25_MMQ] check skipped during CUDA graph capture; set GGML_CUDA_DISABLE_GRAPHS=1\n");
                }
            }
        }
        if (aif25_mmq_check() && capture == cudaStreamCaptureStatusNone) {
            const int64_t n_out = N*M;
            ggml_cuda_pool_alloc<float> ref(ctx.pool(), (size_t) n_out);
            ggml_cuda_pool_alloc<unsigned long long> count(ctx.pool(), 1);
            CUDA_CHECK(cudaMemsetAsync(count.get(), 0, sizeof(unsigned long long), stream));
            aif25_mmv_type(w->type, xsh, wd, qp, sp, ref.get(), M, K, N, stream);
            k_aif25_bits_differ<<<(unsigned) ((n_out + 255)/256), 256, 0, stream>>>(y, ref.get(), n_out, count.get());
            CUDA_CHECK(cudaGetLastError());
            unsigned long long differ = 0;
            CUDA_CHECK(cudaMemcpyAsync(&differ, count.get(), sizeof(differ), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            static std::atomic<long long> checked{0};
            const long long n_checked = ++checked;
            if (differ != 0 || aif25_mmq_check() >= 2 || n_checked <= 4 || (n_checked & (n_checked - 1)) == 0) {
                GGML_LOG_INFO("[AIF25_MMQ] check %lld: %s M=%d K=%d N=%lld tile=%d strips=%d: %llu of %lld outputs differ from mmv\n",
                        n_checked, dst->name, M, K, (long long) N, tile, aif25_mmq_strips(), differ, (long long) n_out);
            }
            if (differ != 0) {
                GGML_ABORT("AIF25_MMQ check failed");
            }
        }
        return;
    }
    if (ggml_cuda_ai4_decode_fast_frac_try(ctx, w->type, xsh, wd, qp, sp, y, M, K, N)) {
        GGML_CUDA_PATH_FAM("aif-decode-frac", "mul_mat", w, N);
        return;
    }
    const int groups = aif_mmvx_groups(w->type, M, K, N, ggml_cuda_info().devices[ctx.device].nsm);
    // the decode mmv / mmvx kernel: the tuned path at N <= 8 (+ verify widths), a generic kernel for a prompt (the tool judges it by n)
    GGML_CUDA_PATH_FAM(groups >= 2 ? "aif-mmvx" : "aif-mmv", "mul_mat", w, N);
    aif25_mmv_type(w->type, xsh, wd, qp, sp, y, M, K, N, stream, nullptr, groups);
    // [WREAD08] GGML_CUDA_AIF25_MMQ_CHECK=1 also checks every mmvx call bitwise against mmv (graphs off) and aborts on a difference
    if (groups >= 2 && aif25_mmq_check()) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture == cudaStreamCaptureStatusNone) {
            const int64_t n_out = N*M;
            ggml_cuda_pool_alloc<float> ref(ctx.pool(), (size_t) n_out);
            ggml_cuda_pool_alloc<unsigned long long> count(ctx.pool(), 1);
            CUDA_CHECK(cudaMemsetAsync(count.get(), 0, sizeof(unsigned long long), stream));
            aif25_mmv_type(w->type, xsh, wd, qp, sp, ref.get(), M, K, N, stream);
            k_aif25_bits_differ<<<(unsigned) ((n_out + 255)/256), 256, 0, stream>>>(y, ref.get(), n_out, count.get());
            CUDA_CHECK(cudaGetLastError());
            unsigned long long differ = 0;
            CUDA_CHECK(cudaMemcpyAsync(&differ, count.get(), sizeof(differ), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            static std::atomic<long long> checked{0};
            const long long n_checked = ++checked;
            if (differ != 0 || aif25_mmq_check() >= 2 || n_checked <= 4 || (n_checked & (n_checked - 1)) == 0) {
                GGML_LOG_INFO("[AIF_MMVX] check %lld: %s M=%d K=%d N=%lld G=%d: %llu of %lld outputs differ from mmv\n",
                        n_checked, dst->name, M, K, (long long) N, groups, differ, (long long) n_out);
            }
            if (differ != 0) {
                GGML_ABORT("AIF_MMVX check failed");
            }
        }
    }
}

// [KAIFUSE R2] Draft vocabulary shortlist on a fractional AI+ head (AIF25_U / AIF25_U2 / AIF175_U2 / AIF25_U2_512).
// The graph scores the shortlisted rows as one-row experts: dst [1, n_sel, n_out] = MUL_MAT_ID(head viewed as
// [K, 1, n_vocab], x [K, 1, n_out], ids [n_sel, n_out], ids row stride 0 when one list serves every output). The head
// is stored in 16-row units, so the rows cannot be read one by one: mark the 16-row groups that hold a shortlisted id,
// run the head's own mmv on those groups only (the others exit at once), and gather the shortlisted logits. Every
// computed row is the full-head kernel's arithmetic on the same inputs, so the shortlisted logits are bit-identical to
// scoring the full head and gathering (the reference path, LLAMA_RM24H_AIHEAD=2). Out-of-range ids read 0.0f here
// (the graph only passes vocab ids < n_rows). The x prep goes through the R1 cache like any other AI+ consumer.
static __global__ void k_aif_rows_mark(const int32_t * __restrict__ ids, int64_t ids_nb1, int n_sel, int n_out,
                                       int n_rows, uint8_t * __restrict__ group_mask) {
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= n_sel || t >= n_out) {
        return;
    }
    const int32_t id = *(const int32_t *) ((const char *) ids + t*ids_nb1 + (int64_t) j*sizeof(int32_t));
    if (id >= 0 && id < n_rows) {
        group_mask[id >> 4] = 1;
    }
}

static __global__ void k_aif_rows_gather(const float * __restrict__ y, const int32_t * __restrict__ ids, int64_t ids_nb1,
                                         int n_sel, int n_rows, float * __restrict__ dst, int64_t dst_nb2) {
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= n_sel) {
        return;
    }
    const int32_t id = *(const int32_t *) ((const char *) ids + t*ids_nb1 + (int64_t) j*sizeof(int32_t));
    float * d = (float *) ((char *) dst + t*dst_nb2) + j;
    *d = id >= 0 && id < n_rows ? y[(int64_t) t*n_rows + id] : 0.0f;
}

bool ggml_cuda_aif_rows_supported(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * w = op->src[0], * x = op->src[1], * ids = op->src[2];
    const ggml_type t = w->type;
    if (!(t == GGML_TYPE_AIF25_U || t == GGML_TYPE_AIF25_U2 || t == GGML_TYPE_AIF175_U2 || t == GGML_TYPE_AIF25_U2_512)) {
        return false;
    }
    const int64_t K = w->ne[0], n_rows = w->ne[2];
    return w->ne[1] == 1 && w->ne[3] == 1 && K % 128 == 0 && K <= INT32_MAX && n_rows % 16 == 0 && n_rows <= INT32_MAX &&
        (t != GGML_TYPE_AIF25_U2 || K % 640 == 0) && (t != GGML_TYPE_AIF175_U2 || K % 512 == 0) &&
        (t != GGML_TYPE_AIF25_U2_512 || K % 512 == 0) &&
        ggml_is_contiguous(w) &&
        x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
        x->ne[0] == K && x->ne[1] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x) &&
        ids->ne[1] == x->ne[2] && ids->ne[2] == 1 && ids->nb[0] == sizeof(int32_t) &&
        op->ne[0] == 1 && op->ne[1] == ids->ne[0] && op->ne[2] == x->ne[2] && op->nb[1] == sizeof(float) &&
        x->ne[2] <= 8;
}

void ggml_cuda_mul_mat_id_aif_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_aif_rows_supported(dst));
    const ggml_tensor * w = dst->src[0], * x = dst->src[1], * ids = dst->src[2];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    GGML_ASSERT(GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE);
    cudaStream_t stream = ctx.stream();
    const int K = (int) w->ne[0], n_rows = (int) w->ne[2];
    const int n_out = (int) x->ne[2], n_sel = (int) ids->ne[0];
    const int xsh = K % 256 == 0 ? 1 : 0;

    ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
    ggml_cuda_pool_alloc<float>  sa(ctx.pool());
    int8_t * qp = nullptr;
    float  * sp = nullptr;
    // the same prep the full-head MUL_MAT runs (aif25: linear layout), keyed like any other AI+ consumer
    ai4_prep(ctx, dst->src[1] == x ? x : nullptr, (const float *) x->data, n_out, K, xsh, AI4_PREP_LINEAR, qa, sa, qp, sp);

    ggml_cuda_pool_alloc<uint8_t> mask(ctx.pool(), (size_t) n_rows/16);
    ggml_cuda_pool_alloc<float>   y(ctx.pool(), (size_t) n_out*n_rows);
    CUDA_CHECK(cudaMemsetAsync(mask.get(), 0, (size_t) n_rows/16, stream));
    const dim3 gs((n_sel + 255)/256, n_out);
    k_aif_rows_mark<<<gs, 256, 0, stream>>>((const int32_t *) ids->data, ids->nb[1], n_sel, n_out, n_rows, mask.get());
    CUDA_CHECK(cudaGetLastError());
    if (ggml_cuda_ai4_decode_fast_frac_try(ctx, w->type, xsh, (const uint8_t *) w->data, qp, sp, y.get(), n_rows, K, n_out, mask.get())) {
        GGML_CUDA_PATH_FAM("aif-decode-frac", "mul_mat_id", w, n_out);
    } else {
        GGML_CUDA_PATH_FAM("aif-mmv", "mul_mat_id", w, n_out);
        aif25_mmv_type(w->type, xsh, (const uint8_t *) w->data, qp, sp, y.get(), n_rows, K, n_out, stream, mask.get());
    }
    k_aif_rows_gather<<<gs, 256, 0, stream>>>(y.get(), (const int32_t *) ids->data, ids->nb[1], n_sel, n_rows,
                                              (float *) dst->data, dst->nb[2]);
    CUDA_CHECK(cudaGetLastError());
}
