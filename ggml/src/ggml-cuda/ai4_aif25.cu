// Fractional-rate AI+ (AIF25/AIF175) kernels and host dispatch split from ai4.cu.

#include "ai4_internal.cuh"
#include "path-log.cuh"
#include "ai4-decode-fast.cuh"
#include "ai4-mm.cuh"
#include "ai4-kern.cuh"
#include "magic2-v2.cuh"
#include "aif25-mmq.cuh"
#include "aif25v3.cuh"
#include "aif-async-mmv.cuh"
#include "aif-staged-gemm.cuh"
#include "../ggml-aif25.h"
#include "ggml-aif25v3.h"
#include "../ggml-aif175.h"
#include "quantize.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static inline int ai4_env_int(const char * name, const char * /*unused*/, int def) {
    return ai4_detail::env_int(name, def);
}
static inline void ai4_prep(ggml_backend_cuda_context & ctx, const ggml_tensor * key, const float * X,
                            int64_t N, int K, int xsh, int variant,
                            ggml_cuda_pool_alloc<int8_t> & qa, ggml_cuda_pool_alloc<float> & sa,
                            int8_t * & q, float * & s) {
    ai4_detail::prep(ctx, key, X, N, K, xsh, variant, qa, sa, q, s);
}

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
