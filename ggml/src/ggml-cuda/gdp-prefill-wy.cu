// Clean-room 2-stage Chunk-Parallel Householder WY prefill kernel for GGML_OP_GDP_NET (D=128, DV=64, R=3).
//
// Exploits the exact algebraic factorization of 3-step Gated Delta Product over chunks of CT=16 tokens
// (M = 3 * 16 = 48 micro-steps, with decay applied only on micro-step 0 and query read only on micro-step 2):
//   Stage 1 (chunk-parallel across all chunks x heads x seqs):
//     Computes lower-triangular Gram A[48, 48], solves (I + A) W = diag(beta * exp(G)) K and
//     (I + A) U = diag(beta) V via column-parallel forward substitution, plus K_tilde, Q_tilde, M_qk.
//   Stage 2 (inter-chunk recurrence across n_chunks = T/16 instead of T tokens):
//     Pure FP32 exact register-tiled GEMMs:
//       Delta   = U - W @ S                      ([48, 128] x [128, 16])
//       O_base  = Q_tilde @ S                    ([16, 128] x [128, 16], fused with W @ S!)
//       O       = O_base + M_qk @ Delta          ([16, 48]  x [48, 16])
//       S_new   = exp(G_end) * S + K_tilde^T @ Delta ([128, 48] x [48, 16])
//   Wave-bounded pool workspace keeps peak scratch <= ~28 MiB regardless of T or n_seqs.
//
// Toggle: GGML_CUDA_GDP_WY_PREFILL (default ON unless LLAMA_DEFAULTS=legacy; =0 disables).

#include "gdp-prefill-wy.cuh"
#include "gdp-prefill-wy-bf16.cuh"
#include "ggml-defaults.h"

#include <atomic>

static std::atomic<int> g_gdp_wy_override_prefill{-1};
static std::atomic<int> g_gdp_wy_override_tf32{-1};
static std::atomic<int> g_gdp_wy_override_bf16{-1};

void ggml_cuda_gdp_wy_set_override(int prefill, int tf32, int bf16) {
    g_gdp_wy_override_prefill.store(prefill < 0 ? -1 : prefill, std::memory_order_relaxed);
    g_gdp_wy_override_tf32.store(tf32 < 0 ? -1 : tf32, std::memory_order_relaxed);
    g_gdp_wy_override_bf16.store(bf16 < 0 ? -1 : bf16, std::memory_order_relaxed);
}

static std::atomic<int64_t> g_gdp_wy_launches[2];

int64_t ggml_cuda_gdp_wy_launches(int path) {
    return path == 0 || path == 1 ? g_gdp_wy_launches[path].load(std::memory_order_relaxed) : -1;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_gdp_prefill_wy_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}

void ggml_cuda_gdp_wy_launch_tail(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const float * state_in, int64_t t_start) {
    GGML_UNUSED_VARS(ctx, dst, state_in, t_start);
    GGML_ABORT("GDP WY tail is CUDA-only");
}

#else // NVIDIA CUDA

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

static constexpr int WY_D    = 128;
static constexpr int WY_DV   = 64;
static constexpr int WY_R    = 3;
static constexpr int WY_CT   = 16;          // tokens per chunk
static constexpr int WY_M    = WY_CT * WY_R; // 48 micro-steps per chunk

// Per-chunk workspace element offsets (all FP32, 16-byte aligned).
static constexpr int64_t WY_OFF_W    = 0;                                    // [48, 128] = 6144
static constexpr int64_t WY_OFF_KT   = WY_OFF_W   + WY_M  * WY_D;            // [48, 128] = 6144
static constexpr int64_t WY_OFF_QT   = WY_OFF_KT  + WY_M  * WY_D;            // [16, 128] = 2048
static constexpr int64_t WY_OFF_U    = WY_OFF_QT  + WY_CT * WY_D;            // [48,  64] = 3072
static constexpr int64_t WY_OFF_MQK  = WY_OFF_U   + WY_M  * WY_DV;           // [16,  48] =  768
static constexpr int64_t WY_OFF_GEND = WY_OFF_MQK + WY_CT * WY_M;            // [4]       =    4 (padded)
static constexpr int64_t WY_CHUNK_EL = WY_OFF_GEND + 4;                      // 18180 floats = 72,720 B

static bool gdp_wy_prefill_enabled() {
    if (const int o = g_gdp_wy_override_prefill.load(std::memory_order_relaxed); o >= 0) {
        return o != 0;
    }
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_GDP_WY_PREFILL");
        if (e != nullptr && e[0] != '\0') {
            return std::atoi(e) != 0;
        }
        return !ggml_defaults_legacy();
    }();
    return on;
}

// 0 = exact scalar FP32, 1 = 2-slice 21-bit TF32 Tensor Core (default on sm_80+, NMSE ~ 1e-12),
// 2 = opt-in single-pass 10-bit TF32 Tensor Core.
static int gdp_wy_tf32_mode() {
    if (const int o = g_gdp_wy_override_tf32.load(std::memory_order_relaxed); o >= 0) {
        return o;
    }
    static const int mode = [] {
        const char * e = std::getenv("GGML_CUDA_GDP_WY_TF32");
        if (e != nullptr && e[0] != '\0') {
            return std::atoi(e);
        }
        return ggml_defaults_legacy() ? 0 : 1;
    }();
    return mode;
}

// Split-BF16 Tensor Core path (gdp-prefill-wy-bf16.cu): 0 = off (TF32/FP32 path above), 1 = 3-product
// compensated (default on sm_80+), 2 = 4-product. Takes precedence over the TF32 path where it applies.
static int gdp_wy_bf16_mode() {
    if (const int o = g_gdp_wy_override_bf16.load(std::memory_order_relaxed); o >= 0) {
        return o;
    }
    static const int mode = [] {
        const char * e = std::getenv("GGML_CUDA_GDP_WY_BF16");
        if (e != nullptr && e[0] != '\0') {
            return std::atoi(e);
        }
        return ggml_defaults_legacy() ? 0 : 1;
    }();
    return mode;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t wy_f32_to_tf32(const float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ void wy_f32_split_tf32(const float x, uint32_t & hi, uint32_t & lo) {
    hi = wy_f32_to_tf32(x);
    const float fhi = __uint_as_float(hi);
    lo = isfinite(fhi) ? wy_f32_to_tf32(x - fhi) : 0u;
}

static __device__ __forceinline__ void wy_mma_m16n8k8_tf32(
        float & d0, float & d1, float & d2, float & d3,
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
        const uint32_t b0, const uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

template <int N>
static __device__ __forceinline__ void wy_warp_reduce_sum(float (&x)[N]) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            x[i] += __shfl_xor_sync(0xffffffffu, x[i], off, 32);
        }
    }
}

static __device__ __forceinline__ float wy_safe_exp_neg(const float x) {
    return x < -88.0f ? 0.0f : expf(x);
}

// ---------------------------------------------------------------------------------------------------------------------
// Stage 1: Chunk-parallel WY factorization (grid = (n_chunks_wave, H, S), block = 128 threads = 4 warps).
// Static SMEM: ~42.6 KiB -> 2 CTAs/SM on RTX 3090.
// ---------------------------------------------------------------------------------------------------------------------
static __global__ void __launch_bounds__(128, 2) k_gdp_wy_stage1(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ beta,
        const float * __restrict__ decay,
        float       * __restrict__ ws,
        const int64_t H, const int64_t T, const int64_t t_wave_base, const int n_chunks_wave,
        const int64_t sq1, const int64_t sq2,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const float scale) {
    const int ch   = blockIdx.x;
    const int h    = blockIdx.y;
    const int seq  = blockIdx.z;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t t0 = t_wave_base + (int64_t) ch * WY_CT;
    const int64_t n0 = (int64_t) seq * T + t0;

    // Workspace slice for (seq, h, ch).
    float * ws_c = ws + (((int64_t) seq * H + h) * n_chunks_wave + ch) * WY_CHUNK_EL;
    float * ws_W   = ws_c + WY_OFF_W;
    float * ws_Kt  = ws_c + WY_OFF_KT;
    float * ws_Qt  = ws_c + WY_OFF_QT;
    float * ws_U   = ws_c + WY_OFF_U;
    float * ws_Mqk = ws_c + WY_OFF_MQK;

    __shared__ __align__(16) float s_k[WY_M][WY_D + 4];   // 48 x 132 = 25,344 B (0-way bank conflict)
    __shared__ __align__(16) float s_q[WY_CT][WY_D + 4];  // 16 x 132 =  8,448 B
    __shared__ float s_A[WY_M][WY_M + 1];   // 48 x  49 =  9,408 B
    __shared__ float s_G[WY_CT];            // cumulative log-decay per token
    __shared__ float s_expG[WY_CT];         // exp(G[dt])
    __shared__ float s_beta[WY_M];

    // 1. Load decay (prefix sum), beta, K[48, 128], and Q[16, 128].
    if (tid == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int dt = 0; dt < WY_CT; ++dt) {
            acc += decay[(n0 + dt) * H + h];
            s_G[dt]    = acc;
            s_expG[dt] = wy_safe_exp_neg(acc);
        }
        ws_c[WY_OFF_GEND] = s_expG[WY_CT - 1];
    }
    if (tid < WY_M) {
        const int dt = tid / WY_R;
        const int a  = tid - dt * WY_R;
        s_beta[tid] = beta[((n0 + dt) * WY_R + a) * H + h];
    }
    // Each thread loads 1 column (tid in 0..127) across all 48 K rows and 16 Q rows (100% coalesced).
    for (int m = 0; m < WY_M; ++m) {
        const int dt = m / WY_R;
        const int a  = m - dt * WY_R;
        s_k[m][tid] = k[(n0 + dt) * sk3 + a * sk2 + h * sk1 + tid];
    }
    for (int dt = 0; dt < WY_CT; ++dt) {
        s_q[dt][tid] = q[(n0 + dt) * sq2 + h * sq1 + tid];
    }
    __syncthreads();

    // 2. Compute strictly lower-triangular A[48][48] in 4x4 blocks across 4 warps (78 blocks total).
    //    Each warp processes ~20 blocks; each lane owns 4 channels of D=128.
    {
        int blk_id = 0;
        for (int mb = 0; mb < WY_M / 4; ++mb) {
            for (int jb = 0; jb <= mb; ++jb) {
                if ((blk_id++ & 3) != warp) {
                    continue;
                }
                const int m0 = mb * 4;
                const int j0 = jb * 4;
                float km[4][4], kj[4][4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float4 vk = *(const float4 *) &s_k[m0 + r][lane * 4];
                    km[r][0] = vk.x; km[r][1] = vk.y; km[r][2] = vk.z; km[r][3] = vk.w;
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 vk = *(const float4 *) &s_k[j0 + c][lane * 4];
                    kj[c][0] = vk.x; kj[c][1] = vk.y; kj[c][2] = vk.z; kj[c][3] = vk.w;
                }
                float acc[16];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        acc[r * 4 + c] = km[r][0] * kj[c][0] + km[r][1] * kj[c][1] +
                                         km[r][2] * kj[c][2] + km[r][3] * kj[c][3];
                    }
                }
                wy_warp_reduce_sum<16>(acc);
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int m = m0 + r;
                        const float gm = s_G[m / WY_R];
                        const float bm = s_beta[m];
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            const int j = j0 + c;
                            if (j < m) {
                                s_A[m][j] = bm * wy_safe_exp_neg(gm - s_G[j / WY_R]) * acc[r * 4 + c];
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Compute M_qk[16][48] in 4x4 blocks (4 x 12 = 48 blocks -> 12 blocks/warp) and store directly to ws_Mqk.
    {
        for (int blk = warp; blk < (WY_CT / 4) * (WY_M / 4); blk += 4) {
            const int qb = blk / (WY_M / 4);
            const int jb = blk % (WY_M / 4);
            const int q0 = qb * 4;
            const int j0 = jb * 4;
            // Causal block skip: max active j for row q0+3 is 3*(q0+3)+2 = 3*q0+11.
            if (j0 > 3 * q0 + 11) {
                if (lane < 16) {
                    const int r = lane >> 2, c = lane & 3;
                    ws_Mqk[(q0 + r) * WY_M + (j0 + c)] = 0.0f;
                }
                continue;
            }
            float qv[4][4], kj[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float4 vq = *(const float4 *) &s_q[q0 + r][lane * 4];
                qv[r][0] = vq.x; qv[r][1] = vq.y; qv[r][2] = vq.z; qv[r][3] = vq.w;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 vk = *(const float4 *) &s_k[j0 + c][lane * 4];
                kj[c][0] = vk.x; kj[c][1] = vk.y; kj[c][2] = vk.z; kj[c][3] = vk.w;
            }
            float acc[16];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[r * 4 + c] = qv[r][0] * kj[c][0] + qv[r][1] * kj[c][1] +
                                     qv[r][2] * kj[c][2] + qv[r][3] * kj[c][3];
                }
            }
            wy_warp_reduce_sum<16>(acc);
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int dt = q0 + r;
                    const int j_max = dt * WY_R + (WY_R - 1);
                    const float gq = s_G[dt];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int j = j0 + c;
                        ws_Mqk[dt * WY_M + j] = (j <= j_max)
                            ? (wy_safe_exp_neg(gq - s_G[j / WY_R]) * scale * acc[r * 4 + c])
                            : 0.0f;
                    }
                }
            }
        }
    }
    __syncthreads();

    // 4. Column-parallel Q_tilde[16, 128], K_tilde[48, 128], and forward-substituted W[48, 128] (1 thread/col).
    const float g_end = s_G[WY_CT - 1];
    for (int dt = 0; dt < WY_CT; ++dt) {
        ws_Qt[dt * WY_D + tid] = (s_expG[dt] * scale) * s_q[dt][tid];
    }
    for (int m = 0; m < WY_M; ++m) {
        const float km = s_k[m][tid];
        ws_Kt[m * WY_D + tid] = wy_safe_exp_neg(g_end - s_G[m / WY_R]) * km;
        float acc = (s_beta[m] * s_expG[m / WY_R]) * km;
        for (int j = 0; j < m; ++j) {
            acc -= s_A[m][j] * s_k[j][tid];
        }
        s_k[m][tid] = acc; // overwrite s_k in-place with W[m][tid]
        ws_W[m * WY_D + tid] = acc;
    }
    __syncthreads();

    // 5. Column-parallel forward substitution for U[48, 64] (reusing s_k[0..47][0..63] in-place).
    if (tid < WY_DV) {
        for (int m = 0; m < WY_M; ++m) {
            const int dt = m / WY_R;
            const int a  = m - dt * WY_R;
            float acc = s_beta[m] * v[(n0 + dt) * sv3 + a * sv2 + h * sv1 + tid];
            for (int j = 0; j < m; ++j) {
                acc -= s_A[m][j] * s_k[j][tid];
            }
            s_k[m][tid] = acc;
            ws_U[m * WY_DV + tid] = acc;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Stage 2: Inter-chunk FP32 exact register-tiled GEMM recurrence.
// Grid: (4 col-groups of 16 DV cols, H, S) -> 96 CTAs for Nano (24 heads); block = 128 threads.
// Static SMEM: ~24.3 KiB -> 4 CTAs/SM capacity on RTX 3090.
// ---------------------------------------------------------------------------------------------------------------------
static __global__ void __launch_bounds__(128, 3) k_gdp_wy_stage2(
        const float * __restrict__ ws,
        const float * __restrict__ state_in,
        float       * __restrict__ state_out,
        float       * __restrict__ attn,
        const int64_t H, const int64_t T, const int64_t t_wave_base, const int n_chunks_wave) {
    const int cg   = blockIdx.x; // 0..3 -> 16 columns of DV=64
    const int h    = blockIdx.y;
    const int seq  = blockIdx.z;
    const int tid  = threadIdx.x;

    const int col0 = cg * 16;
    const int64_t head = (int64_t) seq * H + h;

    // Persistent state S_reg[4][4] in registers: thread (sr = tid>>2, sc = tid&3) owns D rows 4*sr..4*sr+3, cols 4*sc..4*sc+3.
    const int sr = tid >> 2; // 0..31
    const int sc = tid & 3;  // 0..3

    float S_reg[4][4];
    {
        const float * sp = state_in + head * WY_D * WY_DV + (int64_t) (col0 + 4 * sc) * WY_D + 4 * sr;
#pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
            const float4 v = *(const float4 *) (sp + dc * WY_D);
            S_reg[0][dc] = v.x;
            S_reg[1][dc] = v.y;
            S_reg[2][dc] = v.z;
            S_reg[3][dc] = v.w;
        }
    }

    __shared__ float s_S[WY_D][17];          //  8,704 B
    __shared__ float s_D[WY_M][17];          //  3,264 B (Delta[48, 16])
    __shared__ float s_O[WY_CT][17];         //  1,088 B (O_base[16, 16])
    __shared__ float s_Mqk[WY_CT][WY_M + 1]; //  3,136 B (M_qk[16, 48])
    __shared__ float s_tile[64 * 33];        //  8,448 B (reused as [64][33] for [W; Q_tilde] and [16][129] for K_tilde)

    const float * ws_head = ws + head * n_chunks_wave * WY_CHUNK_EL;

    for (int ch = 0; ch < n_chunks_wave; ++ch) {
        const float * ws_c   = ws_head + (int64_t) ch * WY_CHUNK_EL;
        const float * ws_W   = ws_c + WY_OFF_W;
        const float * ws_Kt  = ws_c + WY_OFF_KT;
        const float * ws_Qt  = ws_c + WY_OFF_QT;
        const float * ws_U   = ws_c + WY_OFF_U;
        const float * ws_Mqk = ws_c + WY_OFF_MQK;
        const float   e_end  = ws_c[WY_OFF_GEND];

        // 1. Publish S_reg[4][4] -> s_S[128][17].
#pragma unroll
        for (int dr = 0; dr < 4; ++dr) {
#pragma unroll
            for (int dc = 0; dc < 4; ++dc) {
                s_S[4 * sr + dr][4 * sc + dc] = S_reg[dr][dc];
            }
        }
        __syncthreads();

        // 2. Fused [64, 128] x [128, 16] GEMM: rows 0..47 = W @ S, rows 48..63 = Q_tilde @ S.
        //    Thread (sr in 0..31, sc in 0..3) owns rows (2*sr, 2*sr+1) x cols (4*sc..4*sc+3).
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (int k0 = 0; k0 < WY_D; k0 += 32) {
            // Load 64 x 32 tile (4 x float4 per thread = 16 floats/thread, 100% coalesced).
            const int lr0 = (tid >> 3) * 4; // 0, 4, ..., 60 (16 groups of 4 rows)
            const int lc  = (tid & 7) * 4;  // 0, 4, ..., 28 (8 float4 cols = 32 floats)
#pragma unroll
            for (int dr = 0; dr < 4; ++dr) {
                const int row = lr0 + dr;
                const float * src_row = (row < WY_M) ? (ws_W + row * WY_D + k0) : (ws_Qt + (row - WY_M) * WY_D + k0);
                const float4 v = *(const float4 *) (src_row + lc);
                float * dst_s = s_tile + row * 33 + lc;
                dst_s[0] = v.x; dst_s[1] = v.y; dst_s[2] = v.z; dst_s[3] = v.w;
            }
            __syncthreads();

            const float * a0p = s_tile + (2 * sr + 0) * 33;
            const float * a1p = s_tile + (2 * sr + 1) * 33;
#pragma unroll 8
            for (int k = 0; k < 32; ++k) {
                const float a0 = a0p[k];
                const float a1 = a1p[k];
                const float * bp = &s_S[k0 + k][4 * sc];
                const float b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];
                acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
                acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            }
            __syncthreads();
        }

        // Write Delta = U - W @ S into s_D[48][17], and O_base = Q_tilde @ S into s_O[16][17].
        if (2 * sr < WY_M) {
#pragma unroll
            for (int dr = 0; dr < 2; ++dr) {
                const int m = 2 * sr + dr;
                const float4 u4 = *(const float4 *) (ws_U + m * WY_DV + col0 + 4 * sc);
                s_D[m][4 * sc + 0] = u4.x - acc[dr][0];
                s_D[m][4 * sc + 1] = u4.y - acc[dr][1];
                s_D[m][4 * sc + 2] = u4.z - acc[dr][2];
                s_D[m][4 * sc + 3] = u4.w - acc[dr][3];
            }
        } else {
#pragma unroll
            for (int dr = 0; dr < 2; ++dr) {
                const int dt = 2 * sr - WY_M + dr;
                s_O[dt][4 * sc + 0] = acc[dr][0];
                s_O[dt][4 * sc + 1] = acc[dr][1];
                s_O[dt][4 * sc + 2] = acc[dr][2];
                s_O[dt][4 * sc + 3] = acc[dr][3];
            }
        }

        // Cooperatively load M_qk[16][48] (6 floats/thread).
        for (int idx = tid; idx < WY_CT * WY_M; idx += 128) {
            const int r = idx / WY_M;
            const int c = idx - r * WY_M;
            s_Mqk[r][c] = ws_Mqk[idx];
        }
        __syncthreads();

        // 3. Complete O[16][16] = O_base + M_qk @ Delta and write directly to global attn.
        {
            const int dt = tid >> 3;        // 0..15
            const int c2 = (tid & 7) * 2;   // 0, 2, ..., 14
            float o0 = s_O[dt][c2 + 0];
            float o1 = s_O[dt][c2 + 1];
            const int j_end = dt * WY_R + WY_R;
            const float * mq = s_Mqk[dt];
            for (int m = 0; m < j_end; ++m) {
                const float w = mq[m];
                o0 += w * s_D[m][c2 + 0];
                o1 += w * s_D[m][c2 + 1];
            }
            const int64_t n = (int64_t) seq * T + t_wave_base + (int64_t) ch * WY_CT + dt;
            float * dst_o = attn + n * H * WY_DV + (int64_t) h * WY_DV + col0 + c2;
            dst_o[0] = o0;
            dst_o[1] = o1;
        }

        // 4. State update: S_reg[4][4] = e_end * S_reg[4][4] + K_tilde^T[128, 48] @ Delta[48, 16].
#pragma unroll
        for (int dr = 0; dr < 4; ++dr) {
#pragma unroll
            for (int dc = 0; dc < 4; ++dc) {
                S_reg[dr][dc] *= e_end;
            }
        }

        for (int m0 = 0; m0 < WY_M; m0 += 16) {
            // Load K_tilde[m0..m0+15][0..127] into s_tile as [16][129] (4 x float4 per thread = 100% coalesced).
            const int lr0 = (tid >> 5) * 4;  // 0, 4, 8, 12
            const int lc  = (tid & 31) * 4;  // 0, 4, ..., 124
#pragma unroll
            for (int dr = 0; dr < 4; ++dr) {
                const float4 vk = *(const float4 *) (ws_Kt + (m0 + lr0 + dr) * WY_D + lc);
                float * dst_s = s_tile + (lr0 + dr) * (WY_D + 1) + lc;
                dst_s[0] = vk.x; dst_s[1] = vk.y; dst_s[2] = vk.z; dst_s[3] = vk.w;
            }
            __syncthreads();

#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const float * kp = s_tile + m * (WY_D + 1) + 4 * sr;
                const float k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
                const float * dp = &s_D[m0 + m][4 * sc];
                const float d0 = dp[0], d1 = dp[1], d2 = dp[2], d3 = dp[3];
                S_reg[0][0] += k0 * d0; S_reg[0][1] += k0 * d1; S_reg[0][2] += k0 * d2; S_reg[0][3] += k0 * d3;
                S_reg[1][0] += k1 * d0; S_reg[1][1] += k1 * d1; S_reg[1][2] += k1 * d2; S_reg[1][3] += k1 * d3;
                S_reg[2][0] += k2 * d0; S_reg[2][1] += k2 * d1; S_reg[2][2] += k2 * d2; S_reg[2][3] += k2 * d3;
                S_reg[3][0] += k3 * d0; S_reg[3][1] += k3 * d1; S_reg[3][2] += k3 * d2; S_reg[3][3] += k3 * d3;
            }
            __syncthreads();
        }
    }

    // Write final state of this wave back to state_out.
    {
        float * sp = state_out + head * WY_D * WY_DV + (int64_t) (col0 + 4 * sc) * WY_D + 4 * sr;
#pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
            *(float4 *) (sp + dc * WY_D) = make_float4(S_reg[0][dc], S_reg[1][dc], S_reg[2][dc], S_reg[3][dc]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Ampere sm_80+ TF32 Tensor-Core Stage 1 & Stage 2 (TWO_SLICE=true -> 21-bit precision, NMSE ~ 1e-12 < 1e-8).
// ---------------------------------------------------------------------------------------------------------------------
template <bool TWO_SLICE>
static __global__ void __launch_bounds__(128, 2) k_gdp_wy_stage1_tf32(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ beta,
        const float * __restrict__ decay,
        float       * __restrict__ ws,
        const int64_t H, const int64_t T, const int64_t t_wave_base, const int n_chunks_wave,
        const int64_t sq1, const int64_t sq2,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ch   = blockIdx.x;
    const int h    = blockIdx.y;
    const int seq  = blockIdx.z;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid  = lane >> 2; // 0..7
    const int t4   = lane & 3;  // 0..3

    const int64_t t0 = t_wave_base + (int64_t) ch * WY_CT;
    const int64_t n0 = (int64_t) seq * T + t0;

    float * ws_c   = ws + (((int64_t) seq * H + h) * n_chunks_wave + ch) * WY_CHUNK_EL;
    float * ws_W   = ws_c + WY_OFF_W;
    float * ws_Kt  = ws_c + WY_OFF_KT;
    float * ws_Qt  = ws_c + WY_OFF_QT;
    float * ws_U   = ws_c + WY_OFF_U;
    float * ws_Mqk = ws_c + WY_OFF_MQK;

    __shared__ __align__(16) float s_k[WY_M][WY_D + 4]; // 48 x 132 = 25,344 B (reused for B_V[48][68])
    __shared__ float s_A[WY_M][WY_M + 1];               // 48 x  49 =  9,408 B
    __shared__ union {
        float q[WY_CT][WY_D + 4];                       // 16 x 132 =  8,448 B
        float Tinv[WY_M][WY_M + 1];                     // 48 x  49 =  9,408 B
    } u_qt;
    __shared__ float s_G[WY_CT];
    __shared__ float s_expG[WY_CT];
    __shared__ float s_beta[WY_M];

    // 1. Load decay, beta, K[48, 128], and Q[16, 128].
    if (tid == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int dt = 0; dt < WY_CT; ++dt) {
            acc += decay[(n0 + dt) * H + h];
            s_G[dt]    = acc;
            s_expG[dt] = wy_safe_exp_neg(acc);
        }
        ws_c[WY_OFF_GEND] = s_expG[WY_CT - 1];
    }
    if (tid < WY_M) {
        const int dt = tid / WY_R;
        const int a  = tid - dt * WY_R;
        s_beta[tid] = beta[((n0 + dt) * WY_R + a) * H + h];
    }
    for (int m = 0; m < WY_M; ++m) {
        const int dt = m / WY_R;
        const int a  = m - dt * WY_R;
        s_k[m][tid] = k[(n0 + dt) * sk3 + a * sk2 + h * sk1 + tid];
    }
    for (int dt = 0; dt < WY_CT; ++dt) {
        u_qt.q[dt][tid] = q[(n0 + dt) * sq2 + h * sq1 + tid];
    }
    __syncthreads();

    // Write Q_tilde[16, 128] and K_tilde[48, 128] before overwriting s_q / s_k.
    const float g_end = s_G[WY_CT - 1];
    for (int dt = 0; dt < WY_CT; ++dt) {
        ws_Qt[dt * WY_D + tid] = (s_expG[dt] * scale) * u_qt.q[dt][tid];
    }
    for (int m = 0; m < WY_M; ++m) {
        ws_Kt[m * WY_D + tid] = wy_safe_exp_neg(g_end - s_G[m / WY_R]) * s_k[m][tid];
    }

    // 2. Compute strictly lower-triangular A[48][48] via TF32 MMA (12 active 16x8 tiles -> 3 tiles/warp).
    {
        static constexpr int tile_m[12] = { 0, 0, 16, 16, 16, 16, 32, 32, 32, 32, 32, 32 };
        static constexpr int tile_j[12] = { 0, 8,  0,  8, 16, 24,  0,  8, 16, 24, 32, 40 };
        for (int idx = warp; idx < 12; idx += 4) {
            const int m0 = tile_m[idx];
            const int j0 = tile_j[idx];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k0 = 0; k0 < WY_D; k0 += 8) {
                if constexpr (TWO_SLICE) {
                    uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3, bh0, bl0, bh1, bl1;
                    wy_f32_split_tf32(s_k[m0 + gid    ][k0 + t4    ], ah0, al0);
                    wy_f32_split_tf32(s_k[m0 + gid + 8][k0 + t4    ], ah1, al1);
                    wy_f32_split_tf32(s_k[m0 + gid    ][k0 + t4 + 4], ah2, al2);
                    wy_f32_split_tf32(s_k[m0 + gid + 8][k0 + t4 + 4], ah3, al3);
                    wy_f32_split_tf32(s_k[j0 + gid    ][k0 + t4    ], bh0, bl0);
                    wy_f32_split_tf32(s_k[j0 + gid    ][k0 + t4 + 4], bh1, bl1);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
                } else {
                    const uint32_t a0 = wy_f32_to_tf32(s_k[m0 + gid    ][k0 + t4    ]);
                    const uint32_t a1 = wy_f32_to_tf32(s_k[m0 + gid + 8][k0 + t4    ]);
                    const uint32_t a2 = wy_f32_to_tf32(s_k[m0 + gid    ][k0 + t4 + 4]);
                    const uint32_t a3 = wy_f32_to_tf32(s_k[m0 + gid + 8][k0 + t4 + 4]);
                    const uint32_t b0 = wy_f32_to_tf32(s_k[j0 + gid    ][k0 + t4    ]);
                    const uint32_t b1 = wy_f32_to_tf32(s_k[j0 + gid    ][k0 + t4 + 4]);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            const int r0 = m0 + gid, r1 = m0 + gid + 8;
            const int c0 = j0 + 2 * t4, c1 = j0 + 2 * t4 + 1;
            const float bm0 = s_beta[r0], gm0 = s_G[r0 / WY_R];
            const float bm1 = s_beta[r1], gm1 = s_G[r1 / WY_R];
            const float gj0 = s_G[c0 / WY_R], gj1 = s_G[c1 / WY_R];
            s_A[r0][c0] = (c0 < r0) ? (bm0 * wy_safe_exp_neg(gm0 - gj0) * d0) : 0.0f;
            s_A[r0][c1] = (c1 < r0) ? (bm0 * wy_safe_exp_neg(gm0 - gj1) * d1) : 0.0f;
            s_A[r1][c0] = (c0 < r1) ? (bm1 * wy_safe_exp_neg(gm1 - gj0) * d2) : 0.0f;
            s_A[r1][c1] = (c1 < r1) ? (bm1 * wy_safe_exp_neg(gm1 - gj1) * d3) : 0.0f;
        }
    }

    // 3. Compute M_qk[16][48] via TF32 MMA (6 tiles of 16x8 across 4 warps).
    {
        for (int nt = warp; nt < WY_M / 8; nt += 4) {
            const int j0 = nt * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k0 = 0; k0 < WY_D; k0 += 8) {
                if constexpr (TWO_SLICE) {
                    uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3, bh0, bl0, bh1, bl1;
                    wy_f32_split_tf32(u_qt.q[gid    ][k0 + t4    ], ah0, al0);
                    wy_f32_split_tf32(u_qt.q[gid + 8][k0 + t4    ], ah1, al1);
                    wy_f32_split_tf32(u_qt.q[gid    ][k0 + t4 + 4], ah2, al2);
                    wy_f32_split_tf32(u_qt.q[gid + 8][k0 + t4 + 4], ah3, al3);
                    wy_f32_split_tf32(s_k[j0 + gid  ][k0 + t4    ], bh0, bl0);
                    wy_f32_split_tf32(s_k[j0 + gid  ][k0 + t4 + 4], bh1, bl1);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
                } else {
                    const uint32_t a0 = wy_f32_to_tf32(u_qt.q[gid    ][k0 + t4    ]);
                    const uint32_t a1 = wy_f32_to_tf32(u_qt.q[gid + 8][k0 + t4    ]);
                    const uint32_t a2 = wy_f32_to_tf32(u_qt.q[gid    ][k0 + t4 + 4]);
                    const uint32_t a3 = wy_f32_to_tf32(u_qt.q[gid + 8][k0 + t4 + 4]);
                    const uint32_t b0 = wy_f32_to_tf32(s_k[j0 + gid  ][k0 + t4    ]);
                    const uint32_t b1 = wy_f32_to_tf32(s_k[j0 + gid  ][k0 + t4 + 4]);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            const int r0 = gid, r1 = gid + 8;
            const int c0 = j0 + 2 * t4, c1 = j0 + 2 * t4 + 1;
            const float gq0 = s_G[r0], gq1 = s_G[r1];
            const float gj0 = s_G[c0 / WY_R], gj1 = s_G[c1 / WY_R];
            ws_Mqk[r0 * WY_M + c0] = (c0 <= r0 * WY_R + WY_R - 1) ? (wy_safe_exp_neg(gq0 - gj0) * scale * d0) : 0.0f;
            ws_Mqk[r0 * WY_M + c1] = (c1 <= r0 * WY_R + WY_R - 1) ? (wy_safe_exp_neg(gq0 - gj1) * scale * d1) : 0.0f;
            ws_Mqk[r1 * WY_M + c0] = (c0 <= r1 * WY_R + WY_R - 1) ? (wy_safe_exp_neg(gq1 - gj0) * scale * d2) : 0.0f;
            ws_Mqk[r1 * WY_M + c1] = (c1 <= r1 * WY_R + WY_R - 1) ? (wy_safe_exp_neg(gq1 - gj1) * scale * d3) : 0.0f;
        }
    }
    __syncthreads(); // u_qt.q is now dead -> reuse as u_qt.Tinv[48][49]

    // 4. Scale s_k -> B_K = diag(beta * exp(G)) K in-place, and invert (I + A)^{-1} -> u_qt.Tinv in exact FP32.
    for (int m = 0; m < WY_M; ++m) {
        s_k[m][tid] *= (s_beta[m] * s_expG[m / WY_R]);
    }
    if (tid < WY_M) {
        const int c = tid;
        for (int m = 0; m < c; ++m) {
            u_qt.Tinv[m][c] = 0.0f;
        }
        u_qt.Tinv[c][c] = 1.0f;
        for (int m = c + 1; m < WY_M; ++m) {
            float acc = -s_A[m][c];
            for (int j = c + 1; j < m; ++j) {
                acc -= s_A[m][j] * u_qt.Tinv[j][c];
            }
            u_qt.Tinv[m][c] = acc;
        }
    }
    __syncthreads();

    // 5. W[48, 128] = Tinv[48, 48] @ B_K[48, 128] via TF32 MMA (48 tiles of 16x8 -> 12 tiles/warp).
    {
        for (int tile = warp; tile < (WY_M / 16) * (WY_D / 8); tile += 4) {
            const int mt = tile / (WY_D / 8);
            const int nt = tile % (WY_D / 8);
            const int m0 = mt * 16;
            const int n0_col = nt * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int k_lim = m0 + 16; // Tinv is lower triangular
            for (int k0 = 0; k0 < k_lim; k0 += 8) {
                if constexpr (TWO_SLICE) {
                    uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3, bh0, bl0, bh1, bl1;
                    wy_f32_split_tf32(u_qt.Tinv[m0 + gid    ][k0 + t4    ], ah0, al0);
                    wy_f32_split_tf32(u_qt.Tinv[m0 + gid + 8][k0 + t4    ], ah1, al1);
                    wy_f32_split_tf32(u_qt.Tinv[m0 + gid    ][k0 + t4 + 4], ah2, al2);
                    wy_f32_split_tf32(u_qt.Tinv[m0 + gid + 8][k0 + t4 + 4], ah3, al3);
                    wy_f32_split_tf32(s_k[k0 + t4    ][n0_col + gid], bh0, bl0);
                    wy_f32_split_tf32(s_k[k0 + t4 + 4][n0_col + gid], bh1, bl1);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
                } else {
                    const uint32_t a0 = wy_f32_to_tf32(u_qt.Tinv[m0 + gid    ][k0 + t4    ]);
                    const uint32_t a1 = wy_f32_to_tf32(u_qt.Tinv[m0 + gid + 8][k0 + t4    ]);
                    const uint32_t a2 = wy_f32_to_tf32(u_qt.Tinv[m0 + gid    ][k0 + t4 + 4]);
                    const uint32_t a3 = wy_f32_to_tf32(u_qt.Tinv[m0 + gid + 8][k0 + t4 + 4]);
                    const uint32_t b0 = wy_f32_to_tf32(s_k[k0 + t4    ][n0_col + gid]);
                    const uint32_t b1 = wy_f32_to_tf32(s_k[k0 + t4 + 4][n0_col + gid]);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            const int r0 = m0 + gid, r1 = m0 + gid + 8;
            const int c0 = n0_col + 2 * t4, c1 = n0_col + 2 * t4 + 1;
            ws_W[r0 * WY_D + c0] = d0;
            ws_W[r0 * WY_D + c1] = d1;
            ws_W[r1 * WY_D + c0] = d2;
            ws_W[r1 * WY_D + c1] = d3;
        }
    }
    __syncthreads();

    // 6. Coalesced preload of B_V = diag(beta) V[48, 64] into s_k[48][0..63] using all 128 threads.
    {
        const int vc   = tid & 63;
        const int half = tid >> 6; // 0 or 1
        for (int m = half; m < WY_M; m += 2) {
            const int dt = m / WY_R;
            const int a  = m - dt * WY_R;
            s_k[m][vc] = s_beta[m] * v[(n0 + dt) * sv3 + a * sv2 + h * sv1 + vc];
        }
    }
    __syncthreads();

    // 7. U[48, 64] = Tinv[48, 48] @ B_V[48, 64] via TF32 MMA (24 tiles of 16x8 -> 6 tiles/warp).
    {
        for (int tile = warp; tile < (WY_M / 16) * (WY_DV / 8); tile += 4) {
            const int mt = tile / (WY_DV / 8);
            const int nt = tile % (WY_DV / 8);
            const int m0 = mt * 16;
            const int n0_col = nt * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int k_lim = m0 + 16;
            for (int k0 = 0; k0 < k_lim; k0 += 8) {
                if constexpr (TWO_SLICE) {
                    uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3, bh0, bl0, bh1, bl1;
                    wy_f32_split_tf32(u_qt.Tinv[m0 + gid    ][k0 + t4    ], ah0, al0);
                    wy_f32_split_tf32(u_qt.Tinv[m0 + gid + 8][k0 + t4    ], ah1, al1);
                    wy_f32_split_tf32(u_qt.Tinv[m0 + gid    ][k0 + t4 + 4], ah2, al2);
                    wy_f32_split_tf32(u_qt.Tinv[m0 + gid + 8][k0 + t4 + 4], ah3, al3);
                    wy_f32_split_tf32(s_k[k0 + t4    ][n0_col + gid], bh0, bl0);
                    wy_f32_split_tf32(s_k[k0 + t4 + 4][n0_col + gid], bh1, bl1);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bh0, bh1);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, ah0, ah1, ah2, ah3, bl0, bl1);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, al0, al1, al2, al3, bh0, bh1);
                } else {
                    const uint32_t a0 = wy_f32_to_tf32(u_qt.Tinv[m0 + gid    ][k0 + t4    ]);
                    const uint32_t a1 = wy_f32_to_tf32(u_qt.Tinv[m0 + gid + 8][k0 + t4    ]);
                    const uint32_t a2 = wy_f32_to_tf32(u_qt.Tinv[m0 + gid    ][k0 + t4 + 4]);
                    const uint32_t a3 = wy_f32_to_tf32(u_qt.Tinv[m0 + gid + 8][k0 + t4 + 4]);
                    const uint32_t b0 = wy_f32_to_tf32(s_k[k0 + t4    ][n0_col + gid]);
                    const uint32_t b1 = wy_f32_to_tf32(s_k[k0 + t4 + 4][n0_col + gid]);
                    wy_mma_m16n8k8_tf32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            const int r0 = m0 + gid, r1 = m0 + gid + 8;
            const int c0 = n0_col + 2 * t4, c1 = n0_col + 2 * t4 + 1;
            ws_U[r0 * WY_DV + c0] = d0;
            ws_U[r0 * WY_DV + c1] = d1;
            ws_U[r1 * WY_DV + c0] = d2;
            ws_U[r1 * WY_DV + c1] = d3;
        }
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(q, k, v, beta, decay, ws, H, T, t_wave_base, n_chunks_wave,
                     sq1, sq2, sk1, sk2, sk3, sv1, sv2, sv3, scale);
#endif
}

template <bool TWO_SLICE>
static __global__ void __launch_bounds__(128, 3) k_gdp_wy_stage2_tf32(
        const float * __restrict__ ws,
        const float * __restrict__ state_in,
        float       * __restrict__ state_out,
        float       * __restrict__ attn,
        const int64_t H, const int64_t T, const int64_t t_wave_base, const int n_chunks_wave) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int cg   = blockIdx.x; // 0..3 -> 16 columns of DV=64
    const int h    = blockIdx.y;
    const int seq  = blockIdx.z;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid  = lane >> 2;  // 0..7
    const int t4   = lane & 3;   // 0..3
    const int col0 = cg * 16;
    const int64_t head = (int64_t) seq * H + h;

    // Persistent S[128, 16] in exact m16n8k8 fragment layout: warp owns 32 rows (mt=0,1) x 16 cols (nt=0,1).
    float S_frag[2][2][4];
    {
        const float * sb = state_in + head * WY_D * WY_DV;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = warp * 32 + mt * 16 + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = col0 + nt * 8 + 2 * t4;
                const int c1 = c0 + 1;
                S_frag[mt][nt][0] = sb[(int64_t) c0 * WY_D + r0];
                S_frag[mt][nt][1] = sb[(int64_t) c1 * WY_D + r0];
                S_frag[mt][nt][2] = sb[(int64_t) c0 * WY_D + r1];
                S_frag[mt][nt][3] = sb[(int64_t) c1 * WY_D + r1];
            }
        }
    }

    __shared__ float s_S[WY_D][17];          //  8,704 B
    __shared__ float s_D[WY_M][17];          //  3,264 B
    __shared__ float s_O[WY_CT][17];         //  1,088 B
    __shared__ float s_Mqk[WY_CT][WY_M + 1]; //  3,136 B
    __shared__ float s_tile[64 * 33];        //  8,448 B

    const float * ws_head = ws + head * n_chunks_wave * WY_CHUNK_EL;

    for (int ch = 0; ch < n_chunks_wave; ++ch) {
        const float * ws_c   = ws_head + (int64_t) ch * WY_CHUNK_EL;
        const float * ws_W   = ws_c + WY_OFF_W;
        const float * ws_Kt  = ws_c + WY_OFF_KT;
        const float * ws_Qt  = ws_c + WY_OFF_QT;
        const float * ws_U   = ws_c + WY_OFF_U;
        const float * ws_Mqk = ws_c + WY_OFF_MQK;
        const float   e_end  = ws_c[WY_OFF_GEND];

        // 1. Publish S_frag -> s_S[128][17].
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = warp * 32 + mt * 16 + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = nt * 8 + 2 * t4;
                s_S[r0][c0 + 0] = S_frag[mt][nt][0];
                s_S[r0][c0 + 1] = S_frag[mt][nt][1];
                s_S[r1][c0 + 0] = S_frag[mt][nt][2];
                s_S[r1][c0 + 1] = S_frag[mt][nt][3];
            }
        }
        __syncthreads();

        // 2. Fused [64, 128] x [128, 16]: warp owns 16 rows (w=0..2 -> W, w=3 -> Q_tilde) x 16 cols.
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const int row0 = warp * 16;

        for (int k0 = 0; k0 < WY_D; k0 += 32) {
            const int lr0 = (tid >> 3) * 4;
            const int lc  = (tid & 7) * 4;
#pragma unroll
            for (int dr = 0; dr < 4; ++dr) {
                const int row = lr0 + dr;
                const float * src_row = (row < WY_M) ? (ws_W + row * WY_D + k0) : (ws_Qt + (row - WY_M) * WY_D + k0);
                const float4 v = *(const float4 *) (src_row + lc);
                float * dst_s = s_tile + row * 33 + lc;
                dst_s[0] = v.x; dst_s[1] = v.y; dst_s[2] = v.z; dst_s[3] = v.w;
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 32; ks += 8) {
                const float * ar0 = s_tile + (row0 + gid    ) * 33 + ks;
                const float * ar1 = s_tile + (row0 + gid + 8) * 33 + ks;
                if constexpr (TWO_SLICE) {
                    uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
                    wy_f32_split_tf32(ar0[t4    ], ah0, al0);
                    wy_f32_split_tf32(ar1[t4    ], ah1, al1);
                    wy_f32_split_tf32(ar0[t4 + 4], ah2, al2);
                    wy_f32_split_tf32(ar1[t4 + 4], ah3, al3);
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        uint32_t bh0, bl0, bh1, bl1;
                        wy_f32_split_tf32(s_S[k0 + ks + t4    ][nt * 8 + gid], bh0, bl0);
                        wy_f32_split_tf32(s_S[k0 + ks + t4 + 4][nt * 8 + gid], bh1, bl1);
                        wy_mma_m16n8k8_tf32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], ah0, ah1, ah2, ah3, bh0, bh1);
                        wy_mma_m16n8k8_tf32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], ah0, ah1, ah2, ah3, bl0, bl1);
                        wy_mma_m16n8k8_tf32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], al0, al1, al2, al3, bh0, bh1);
                    }
                } else {
                    const uint32_t a0 = wy_f32_to_tf32(ar0[t4    ]);
                    const uint32_t a1 = wy_f32_to_tf32(ar1[t4    ]);
                    const uint32_t a2 = wy_f32_to_tf32(ar0[t4 + 4]);
                    const uint32_t a3 = wy_f32_to_tf32(ar1[t4 + 4]);
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const uint32_t b0 = wy_f32_to_tf32(s_S[k0 + ks + t4    ][nt * 8 + gid]);
                        const uint32_t b1 = wy_f32_to_tf32(s_S[k0 + ks + t4 + 4][nt * 8 + gid]);
                        wy_mma_m16n8k8_tf32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncthreads();
        }

        // Write Delta = U - W @ S into s_D[48][17], and O_base = Q_tilde @ S into s_O[16][17].
        if (warp < 3) {
            const int r0 = row0 + gid, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = nt * 8 + 2 * t4;
                s_D[r0][c0 + 0] = ws_U[r0 * WY_DV + col0 + c0 + 0] - acc[nt][0];
                s_D[r0][c0 + 1] = ws_U[r0 * WY_DV + col0 + c0 + 1] - acc[nt][1];
                s_D[r1][c0 + 0] = ws_U[r1 * WY_DV + col0 + c0 + 0] - acc[nt][2];
                s_D[r1][c0 + 1] = ws_U[r1 * WY_DV + col0 + c0 + 1] - acc[nt][3];
            }
        } else {
            const int dt0 = gid, dt1 = gid + 8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = nt * 8 + 2 * t4;
                s_O[dt0][c0 + 0] = acc[nt][0];
                s_O[dt0][c0 + 1] = acc[nt][1];
                s_O[dt1][c0 + 0] = acc[nt][2];
                s_O[dt1][c0 + 1] = acc[nt][3];
            }
        }

        for (int idx = tid; idx < WY_CT * WY_M; idx += 128) {
            const int r = idx / WY_M;
            const int c = idx - r * WY_M;
            s_Mqk[r][c] = ws_Mqk[idx];
        }
        __syncthreads();

        // 3. O[16][16] = O_base + M_qk @ Delta -> global attn.
        {
            const int dt = tid >> 3;
            const int c2 = (tid & 7) * 2;
            float o0 = s_O[dt][c2 + 0];
            float o1 = s_O[dt][c2 + 1];
            const int j_end = dt * WY_R + WY_R;
            const float * mq = s_Mqk[dt];
            for (int m = 0; m < j_end; ++m) {
                const float w = mq[m];
                o0 += w * s_D[m][c2 + 0];
                o1 += w * s_D[m][c2 + 1];
            }
            const int64_t n = (int64_t) seq * T + t_wave_base + (int64_t) ch * WY_CT + dt;
            float * dst_o = attn + n * H * WY_DV + (int64_t) h * WY_DV + col0 + c2;
            dst_o[0] = o0;
            dst_o[1] = o1;
        }

        // 4. State update: S_frag = e_end * S_frag + K_tilde^T[128, 48] @ s_D[48, 16].
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    S_frag[mt][nt][r] *= e_end;
                }
            }
        }

        for (int m0 = 0; m0 < WY_M; m0 += 16) {
            const int lr0 = (tid >> 5) * 4;
            const int lc  = (tid & 31) * 4;
#pragma unroll
            for (int dr = 0; dr < 4; ++dr) {
                const float4 vk = *(const float4 *) (ws_Kt + (m0 + lr0 + dr) * WY_D + lc);
                float * dst_s = s_tile + (lr0 + dr) * (WY_D + 1) + lc;
                dst_s[0] = vk.x; dst_s[1] = vk.y; dst_s[2] = vk.z; dst_s[3] = vk.w;
            }
            __syncthreads();

#pragma unroll
            for (int ms = 0; ms < 16; ms += 8) {
                const float * kt0 = s_tile + (ms + t4    ) * (WY_D + 1);
                const float * kt1 = s_tile + (ms + t4 + 4) * (WY_D + 1);
                if constexpr (TWO_SLICE) {
                    uint32_t bh[2][2], bl[2][2];
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        wy_f32_split_tf32(s_D[m0 + ms + t4    ][nt * 8 + gid], bh[nt][0], bl[nt][0]);
                        wy_f32_split_tf32(s_D[m0 + ms + t4 + 4][nt * 8 + gid], bh[nt][1], bl[nt][1]);
                    }
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int r0 = warp * 32 + mt * 16 + gid;
                        uint32_t ah0, al0, ah1, al1, ah2, al2, ah3, al3;
                        wy_f32_split_tf32(kt0[r0    ], ah0, al0);
                        wy_f32_split_tf32(kt0[r0 + 8], ah1, al1);
                        wy_f32_split_tf32(kt1[r0    ], ah2, al2);
                        wy_f32_split_tf32(kt1[r0 + 8], ah3, al3);
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            wy_mma_m16n8k8_tf32(S_frag[mt][nt][0], S_frag[mt][nt][1], S_frag[mt][nt][2], S_frag[mt][nt][3],
                                                ah0, ah1, ah2, ah3, bh[nt][0], bh[nt][1]);
                            wy_mma_m16n8k8_tf32(S_frag[mt][nt][0], S_frag[mt][nt][1], S_frag[mt][nt][2], S_frag[mt][nt][3],
                                                ah0, ah1, ah2, ah3, bl[nt][0], bl[nt][1]);
                            wy_mma_m16n8k8_tf32(S_frag[mt][nt][0], S_frag[mt][nt][1], S_frag[mt][nt][2], S_frag[mt][nt][3],
                                                al0, al1, al2, al3, bh[nt][0], bh[nt][1]);
                        }
                    }
                } else {
                    uint32_t b[2][2];
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        b[nt][0] = wy_f32_to_tf32(s_D[m0 + ms + t4    ][nt * 8 + gid]);
                        b[nt][1] = wy_f32_to_tf32(s_D[m0 + ms + t4 + 4][nt * 8 + gid]);
                    }
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int r0 = warp * 32 + mt * 16 + gid;
                        const uint32_t a0 = wy_f32_to_tf32(kt0[r0    ]);
                        const uint32_t a1 = wy_f32_to_tf32(kt0[r0 + 8]);
                        const uint32_t a2 = wy_f32_to_tf32(kt1[r0    ]);
                        const uint32_t a3 = wy_f32_to_tf32(kt1[r0 + 8]);
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            wy_mma_m16n8k8_tf32(S_frag[mt][nt][0], S_frag[mt][nt][1], S_frag[mt][nt][2], S_frag[mt][nt][3],
                                                a0, a1, a2, a3, b[nt][0], b[nt][1]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // Write final state back to state_out.
    {
        float * sb = state_out + head * WY_D * WY_DV;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = warp * 32 + mt * 16 + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = col0 + nt * 8 + 2 * t4;
                const int c1 = c0 + 1;
                sb[(int64_t) c0 * WY_D + r0] = S_frag[mt][nt][0];
                sb[(int64_t) c1 * WY_D + r0] = S_frag[mt][nt][1];
                sb[(int64_t) c0 * WY_D + r1] = S_frag[mt][nt][2];
                sb[(int64_t) c1 * WY_D + r1] = S_frag[mt][nt][3];
            }
        }
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED_VARS(ws, state_in, state_out, attn, H, T, t_wave_base, n_chunks_wave);
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// Tail kernel: exact sequential continuation for T_rem = T - T_wy tokens when T % 16 != 0 or n_snap > 1.
// ---------------------------------------------------------------------------------------------------------------------
static __global__ void __launch_bounds__(128) k_gdp_wy_tail(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ beta,
        const float * __restrict__ decay,
        const float * __restrict__ state_in,
        float       * __restrict__ dst,
        const int64_t H, const int64_t N, const int64_t T, const int64_t n_seqs,
        const int64_t t_start, const int n_snap,
        const int64_t sq1, const int64_t sq2,
        const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t sv1, const int64_t sv2, const int64_t sv3,
        const float scale) {
    constexpr int NW   = 4;
    constexpr int NC   = 4;
    constexpr int COLS = NW * NC; // 16
    constexpr int RPL  = WY_D / 32;

    const int h     = blockIdx.x;
    const int seq   = blockIdx.y;
    const int lane  = threadIdx.x;
    const int w     = threadIdx.y;
    const int cbase = blockIdx.z * COLS;
    const int col0  = cbase + w * NC;
    const int64_t head = (int64_t) seq * H + h;

    float * attn  = dst;
    float * snaps = dst + WY_DV * H * N;
    const int64_t slot_stride = (int64_t) WY_D * WY_DV * H * n_seqs;

    float s[NC][RPL];
    {
        const float * sp = state_in + head * WY_D * WY_DV + (int64_t) col0 * WY_D;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                s[c][r] = sp[c * WY_D + r * 32 + lane];
            }
        }
    }

    for (int64_t t = t_start; t < T; ++t) {
        const int64_t n = (int64_t) seq * T + t;
        const float dg = expf(decay[n * H + h]);
        float qr[RPL];
#pragma unroll
        for (int r = 0; r < RPL; ++r) {
            qr[r] = q[n * sq2 + h * sq1 + r * 32 + lane];
        }
        float attn_c[NC] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int a = 0; a < WY_R; ++a) {
            const float g_val = (a == 0) ? dg : 1.0f;
            float kr[RPL];
#pragma unroll
            for (int r = 0; r < RPL; ++r) {
                kr[r] = k[n * sk3 + a * sk2 + h * sk1 + r * 32 + lane];
            }
            float kv[NC] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < NC; ++c) {
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    kv[c] += s[c][r] * kr[r];
                }
            }
            wy_warp_reduce_sum<NC>(kv);
            const float b = beta[(n * WY_R + a) * H + h];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v_val = v[n * sv3 + a * sv2 + h * sv1 + col0 + c];
                const float delta = (v_val - g_val * kv[c]) * b;
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    s[c][r] = g_val * s[c][r] + kr[r] * delta;
                    if (a == WY_R - 1) {
                        attn_c[c] += s[c][r] * qr[r];
                    }
                }
            }
        }
        wy_warp_reduce_sum<NC>(attn_c);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                attn[n * H * WY_DV + (int64_t) h * WY_DV + col0 + c] = attn_c[c] * scale;
            }
        }
        const int slot = (int) (T - 1 - t);
        if (slot < n_snap) {
            float * sp = snaps + (int64_t) slot * slot_stride + head * WY_D * WY_DV + (int64_t) col0 * WY_D;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
#pragma unroll
                for (int r = 0; r < RPL; ++r) {
                    sp[c * WY_D + r * 32 + lane] = s[c][r];
                }
            }
        }
    }
}

} // namespace

bool ggml_cuda_gdp_prefill_wy_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!gdp_wy_prefill_enabled()) {
        return false;
    }

    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * beta  = dst->src[3];
    const ggml_tensor * decay = dst->src[4];
    const ggml_tensor * st_in = dst->src[5];
    const ggml_tensor * lens  = dst->src[6];

    // Ragged per-sequence lengths fall back to gdp_net_cuda.
    if (lens != nullptr) {
        return false;
    }

    if (const int bf16 = gdp_wy_bf16_mode(); bf16 != 0 && ggml_cuda_gdp_prefill_wy_bf16_try(ctx, dst, bf16)) {
        g_gdp_wy_launches[1].fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    const int64_t H      = q->ne[1];
    const int64_t N      = q->ne[2];
    const int64_t S      = st_in->ne[3];
    const int64_t T      = N / S;
    const int     n_snap = ggml_get_op_params_i32(dst, 0);

    // Require at least 2 full chunks (T >= 32) before snapshot window.
    const int64_t n_wy_avail = (n_snap <= 1) ? T : (T - (int64_t) n_snap);
    if (n_wy_avail < 2 * WY_CT) {
        return false;
    }

    // Check 16-byte alignment for vectorized float4 loads/stores in Stage 2.
    if (((uintptr_t) st_in->data & 15u) != 0u || ((uintptr_t) dst->data & 15u) != 0u) {
        return false;
    }

    const int64_t n_chunks_total = n_wy_avail / WY_CT;
    const int64_t T_wy           = n_chunks_total * WY_CT;
    const bool    has_tail       = (T_wy < T);

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int tf32_mode = (ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE) ? gdp_wy_tf32_mode() : 0;

    // Bound wave workspace: for TF32 TC path, keep workspace near L2 (~6.9 MiB at 96 CTAs -> wave=4)
    // to avoid HBM spill between Stage 1 and Stage 2; override via GGML_CUDA_GDP_WY_WAVE.
    const int64_t target_ctas = (tf32_mode != 0) ? 96 : 384;
    const int64_t max_wave_chunks = std::max<int64_t>(1, target_ctas / std::max<int64_t>(1, H * S));
    int wave_chunks = (int) std::min<int64_t>(n_chunks_total, std::min<int64_t>(16, max_wave_chunks));
    if (const char * we = std::getenv("GGML_CUDA_GDP_WY_WAVE"); we != nullptr && we[0] != '\0') {
        const int wv = std::atoi(we);
        if (wv > 0) {
            wave_chunks = (int) std::min<int64_t>(n_chunks_total, wv);
        }
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[GDP-WY-PREFILL] chunk-parallel WY GDP prefill engaged (H=%lld, T=%lld, S=%lld, n_snap=%d, chunks=%lld, wave=%d, tail=%lld, tf32=%d)\n",
                (long long) H, (long long) T, (long long) S, n_snap,
                (long long) n_chunks_total, wave_chunks, (long long) (T - T_wy), tf32_mode);
    }

    cudaStream_t stream = ctx.stream();
    constexpr int es = sizeof(float);
    const int64_t sq1 = q->nb[1] / es, sq2 = q->nb[2] / es;
    const int64_t sk1 = k->nb[1] / es, sk2 = k->nb[2] / es, sk3 = k->nb[3] / es;
    const int64_t sv1 = v->nb[1] / es, sv2 = v->nb[2] / es, sv3 = v->nb[3] / es;
    const float   scale = 1.0f / sqrtf((float) WY_D);

    ggml_cuda_pool_alloc<float> ws(ctx.pool(), (size_t) S * H * wave_chunks * WY_CHUNK_EL);

    // Intermediate state buffer (needed when >1 wave or when a tail follows WY).
    const int64_t n_waves = (n_chunks_total + wave_chunks - 1) / wave_chunks;
    const size_t  state_el = (size_t) WY_D * WY_DV * H * S;
    ggml_cuda_pool_alloc<float> st_buf(ctx.pool());
    if (n_waves > 1 || has_tail || n_snap < 1) {
        st_buf.alloc(state_el);
    }

    float * dst_f    = (float *) dst->data;
    float * snap0_d  = dst_f + (size_t) WY_DV * H * N;
    const float * cur_st_in = (const float *) st_in->data;

    for (int64_t c0 = 0; c0 < n_chunks_total; c0 += wave_chunks) {
        const int n_ch    = (int) std::min<int64_t>(wave_chunks, n_chunks_total - c0);
        const bool last_w = (c0 + n_ch >= n_chunks_total);
        const int64_t t_wave_base = c0 * WY_CT;

        float * cur_st_out = (last_w && !has_tail && n_snap >= 1) ? snap0_d : st_buf.get();

        if (tf32_mode == 2) {
            k_gdp_wy_stage1_tf32<false><<<dim3(n_ch, (unsigned) H, (unsigned) S), 128, 0, stream>>>(
                    (const float *) q->data, (const float *) k->data, (const float *) v->data,
                    (const float *) beta->data, (const float *) decay->data,
                    ws.get(), H, T, t_wave_base, n_ch,
                    sq1, sq2, sk1, sk2, sk3, sv1, sv2, sv3, scale);
            CUDA_CHECK(cudaGetLastError());

            k_gdp_wy_stage2_tf32<false><<<dim3(WY_DV / 16, (unsigned) H, (unsigned) S), 128, 0, stream>>>(
                    ws.get(), cur_st_in, cur_st_out, dst_f,
                    H, T, t_wave_base, n_ch);
            CUDA_CHECK(cudaGetLastError());
        } else if (tf32_mode == 1) {
            k_gdp_wy_stage1_tf32<true><<<dim3(n_ch, (unsigned) H, (unsigned) S), 128, 0, stream>>>(
                    (const float *) q->data, (const float *) k->data, (const float *) v->data,
                    (const float *) beta->data, (const float *) decay->data,
                    ws.get(), H, T, t_wave_base, n_ch,
                    sq1, sq2, sk1, sk2, sk3, sv1, sv2, sv3, scale);
            CUDA_CHECK(cudaGetLastError());

            k_gdp_wy_stage2_tf32<true><<<dim3(WY_DV / 16, (unsigned) H, (unsigned) S), 128, 0, stream>>>(
                    ws.get(), cur_st_in, cur_st_out, dst_f,
                    H, T, t_wave_base, n_ch);
            CUDA_CHECK(cudaGetLastError());
        } else {
            k_gdp_wy_stage1<<<dim3(n_ch, (unsigned) H, (unsigned) S), 128, 0, stream>>>(
                    (const float *) q->data, (const float *) k->data, (const float *) v->data,
                    (const float *) beta->data, (const float *) decay->data,
                    ws.get(), H, T, t_wave_base, n_ch,
                    sq1, sq2, sk1, sk2, sk3, sv1, sv2, sv3, scale);
            CUDA_CHECK(cudaGetLastError());

            k_gdp_wy_stage2<<<dim3(WY_DV / 16, (unsigned) H, (unsigned) S), 128, 0, stream>>>(
                    ws.get(), cur_st_in, cur_st_out, dst_f,
                    H, T, t_wave_base, n_ch);
            CUDA_CHECK(cudaGetLastError());
        }

        cur_st_in = cur_st_out;
    }

    if (has_tail) {
        ggml_cuda_gdp_wy_launch_tail(ctx, dst, cur_st_in, T_wy);
    }

    g_gdp_wy_launches[0].fetch_add(1, std::memory_order_relaxed);
    return true;
}

void ggml_cuda_gdp_wy_launch_tail(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const float * state_in, const int64_t t_start) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * beta  = dst->src[3];
    const ggml_tensor * decay = dst->src[4];

    GGML_ASSERT(v->ne[0] == WY_DV);

    const int64_t H      = q->ne[1];
    const int64_t N      = q->ne[2];
    const int64_t S      = dst->src[5]->ne[3];
    const int64_t T      = N / S;
    const int     n_snap = ggml_get_op_params_i32(dst, 0);

    constexpr int es = sizeof(float);
    k_gdp_wy_tail<<<dim3((unsigned) H, (unsigned) S, WY_DV / 16), dim3(32, 4), 0, ctx.stream()>>>(
            (const float *) q->data, (const float *) k->data, (const float *) v->data,
            (const float *) beta->data, (const float *) decay->data,
            state_in, (float *) dst->data,
            H, N, T, S, t_start, n_snap,
            q->nb[1] / es, q->nb[2] / es,
            k->nb[1] / es, k->nb[2] / es, k->nb[3] / es,
            v->nb[1] / es, v->nb[2] / es, v->nb[3] / es,
            1.0f / sqrtf((float) WY_D));
    CUDA_CHECK(cudaGetLastError());
}

#endif // NVIDIA CUDA
